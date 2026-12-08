#!/usr/bin/env bash
# Runs inside the trainer job (Halo's training image):
#   trainer.sh <recipe> <nproc> [trainer overrides...]
# Points the recipe's rollout_server_configs at the `vllm` alias of the network group, gives a recording recipe a
# snapshot_dir of its own under /tmp, stops when the recipe's search key is missing, downloads its frozen boards, waits
# for every server's /health, then runs Halo's environmental GRPO entry point on <nproc> GPUs. Checkpoints go to the
# runs bucket at /outputs/runs/$GTM_RUN_NAME, and train.log, metrics.log and trainer_gpu.csv every 3 minutes and at exit.
# The heartbeat on port 8099 tells the server job when this job is gone.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=job_setup.sh
source "$here/job_setup.sh"

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <recipe> <nproc> [overrides...]" >&2
  exit 2
fi
recipe="$1"
nproc="$2"
shift 2

python3 "$GTM_TOOLS" alive &

run_dir="/outputs/runs/${GTM_RUN_NAME:?}"
mkdir -p "$run_dir" /tmp/halo
config="/tmp/halo/$(basename "$recipe")"
mapfile -t urls < <(python3 "$GTM_TOOLS" make-config "$GTM_CHECKOUT/$recipe" "$config")

# GTM_INIT_ONLY=1 (train_smoke.sh --init-only): Halo's weight-sync transport preflight against each server, then exit.
# It forms the NCCL group with the trainer's own client, pushes the served checkpoint's input embedding unchanged and
# checks the served model still answers the same, so a broken group fails here without the recipe's model load.
if [[ "${GTM_INIT_ONLY:-0}" == 1 ]]; then
  cd "$GTM_CHECKOUT"
  status=0
  for i in "${!urls[@]}"; do
    python3 "$GTM_TOOLS" wait-http "${urls[$i]}/health" --timeout-s "${GTM_SERVER_WAIT_S:-2400}"
    group_port=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["rollout_server_configs"][int(sys.argv[2])]["group_port"])' "$config" "$i")
    python3 scripts/profiling/weight_sync_transport.py --server_url "${urls[$i]}" --group_port "$group_port" \
      --device cuda:0 --rounds 1 2>&1 | tee -a /tmp/halo/init_check.log || status=$?
  done
  cp /tmp/halo/init_check.log "$run_dir/init_check.log" || true
  echo "init-only check: exit $status; log at hf://buckets/${GTM_RUNS_BUCKET:-?}/runs/$GTM_RUN_NAME/init_check.log"
  exit "$status"
fi
# A recipe that records (replay-or-live) gets a snapshot_dir of its own on this job's local disk, shared by every
# rollout actor of the run as a cache; the line printed is the search key the recipe's provider needs, or nothing.
search_key=$(python3 - "$config" "/tmp/halo/gtm-research-snapshot-cache/${GTM_RUN_NAME:?}" <<'PY'
import os, sys, yaml
path, cache = sys.argv[1:]
config = yaml.safe_load(open(path))
kwargs = config.get("environment_kwargs") or {}
mode = kwargs.get("tool_mode", "replay")
if mode in ("record", "replay-or-live") and kwargs.get("snapshot_dir"):
    kwargs["snapshot_dir"] = cache
    os.makedirs(cache, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(config, fh, sort_keys=False)
keys = {"tavily": "TAVILY_API_KEY", "firecrawl": "FIRECRAWL_API_KEY", "linkup": "LINKUP_API_KEY",
        "linkup_pause": "LINKUP_PAUSE_API_KEY", "linkup_rewind": "LINKUP_REWIND_API_KEY"}
print(keys[kwargs.get("search_provider", "tavily")] if mode != "replay" else "")
PY
)
if [[ -n "$search_key" && -z "${!search_key:-}" ]]; then
  echo "error: the recipe searches the web and $search_key is not set in this job (pass it with --secrets)" >&2
  exit 2
fi
cp "$config" "$run_dir/config.yaml"
# A recipe that names frozen boards downloads them once here, before the ranks and actors each reach for them.
frozen_repo=$(python3 -c 'import sys, yaml; print((yaml.safe_load(open(sys.argv[1])).get("environment_kwargs") or {}).get("frozen_boards_repo") or "")' "$config")
if [[ -n "$frozen_repo" ]]; then
  copy_started=$(date +%s)
  python3 -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(repo_id=sys.argv[1], repo_type="dataset", max_workers=16))' "$frozen_repo"
  echo "frozen boards: $frozen_repo in the HuggingFace cache in $(( $(date +%s) - copy_started )) s"
fi
for url in "${urls[@]}"; do
  python3 "$GTM_TOOLS" wait-http "$url/health" --timeout-s "${GTM_SERVER_WAIT_S:-2400}"
done

# The bucket mount may upload a file only once it is closed, and a tee that fails on it would kill torchrun with
# SIGPIPE, so the log is written to local disk and copied whole to the run folder every GTM_LOG_SYNC_S seconds and on
# exit. metrics.log holds the log's per-step metric dicts: a training step's dict carries reward, phase_time/*,
# peak_allocated_gb and async/* on one line, an eval's eval_reward. TRL's profiling/* timings go only to wandb, mlflow
# or trackio, so with --report_to=none phase_time/rollout_s is the rollout wait. trainer_gpu.csv is nvidia-smi's
# memory and utilization of every GPU once a second.
local_log=/tmp/halo/train.log
gpu_csv=/tmp/halo/trainer_gpu.csv
: >"$local_log"
sync_logs() {
  cp "$local_log" "$run_dir/train.log" 2>/dev/null || echo "warning: could not copy train.log to $run_dir" >&2
  { grep -aE "\{.*'(reward|eval_reward|phase_time/[a-z_]+|peak_allocated_gb|async/[a-z_]+)'" "$local_log" \
    >"$run_dir/metrics.log"; } 2>/dev/null || true
  if [[ -f "$gpu_csv" ]]; then cp "$gpu_csv" "$run_dir/trainer_gpu.csv" 2>/dev/null || true; fi
}
gpu_logger=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 1 >"$gpu_csv" &
  gpu_logger=$!
fi
(while sleep "${GTM_LOG_SYNC_S:-180}"; do sync_logs; done) &
log_syncer=$!
trap 'kill "$log_syncer" ${gpu_logger:+"$gpu_logger"} 2>/dev/null || true; sync_logs' EXIT
trap 'exit 143' TERM

started=$(date +%s)
cd "$GTM_CHECKOUT"
status=0
torchrun --nproc_per_node="$nproc" scripts/training/grpo/environmental.py "$config" \
  --output_dir="$run_dir/checkpoints" --report_to=none "$@" 2>&1 | tee "$local_log" || status=$?
echo "wall time $(( ($(date +%s) - started) / 60 )) min; outputs in hf://buckets/${GTM_RUNS_BUCKET:-?}/runs/$GTM_RUN_NAME"
exit "$status"
