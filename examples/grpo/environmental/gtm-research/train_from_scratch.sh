#!/usr/bin/env bash
# Retrains the shipped gtm_research adapter for gpt-oss-20b on one node with 5 GPUs, without Modal:
#   stage 1  gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml from the base model, 150 steps
#   stage 2  gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml warm-started from stage 1's checkpoint-150, 45 steps
# The adapter to ship is <output dir>/mixed/checkpoint-45.
#
#   bash examples/grpo/environmental/gtm-research/train_from_scratch.sh [--output-dir DIR] [--dry-run]
#
# --output-dir defaults to $HALO_SCRATCH/gtm-research-from-scratch, else /tmp/halo/gtm-research-from-scratch.
# --dry-run prints every command it would run and runs none.
#
# Hardware: 5 Blackwell GPUs (the runs used B300), the vLLM rollout server on GPU 0 and 4 trainer ranks on GPUs 1-4.
# The two stages took about 770 minutes on 5 B300s through the Modal launcher.
#
# It runs the commands modal/gtm_grpo_onebox.py runs inside its container, with the same server flags, trainer
# environment, FlashAttention-4 override and warm start (--init_adapter_from), and a fresh server for each stage, as
# each Modal run gets its own container. It has been checked by --dry-run only, never run on GPUs.
#
# Images. The server comes from public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (entrypoint `vllm serve`) and the
# trainer from public.ecr.aws/whitecircle/halo:blackwell-1.3.0. The Modal launcher does not run them side by side:
# it builds one image, the trainer image plus the vLLM image's packages copied into /opt/vllm-env, its patches, NCCL
# shim and gpt-oss parser plugins under /opt, and a `vllm-serve` wrapper that starts vLLM with the vLLM image's own
# environment. This script assumes that kind of environment: the trainer's python and torchrun, plus a server
# command that has the plugins under /opt. It uses `vllm-serve` when that is on PATH, else `vllm serve`; set
# VLLM_SERVE to override. Another way, untested: run it in the trainer image with
#   VLLM_SERVE="docker run --rm --gpus device=0 --network host -v $PWD:$PWD public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# from the repo root, which starts the server image beside it with the checkout at the same path.
#
# Needs LINKUP_PAUSE_API_KEY: the recipes search Linkup Pause, and the trainer process gets the key while the server
# does not. It reads no other key. The model, dataset and frozen boards download from the Hub, so a private dataset
# needs a Hub login in the environment.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../../../.." && pwd)"
recipes="examples/grpo/environmental/gptoss/vllm"
stage1_recipe="$recipes/gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml"
stage2_recipe="$recipes/gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml"
model="unsloth/gpt-oss-20b-BF16"
port=8000
group_port=51216
max_model_len=65536
output_dir="${HALO_SCRATCH:-/tmp/halo}/gtm-research-from-scratch"
dry_run=0

while [ $# -gt 0 ]; do
  case "$1" in
    --output-dir) output_dir="${2:?--output-dir needs a directory}"; shift 2 ;;
    --output-dir=*) output_dir="${1#*=}"; shift ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [ "$dry_run" = 0 ]; then
  if [ -z "${LINKUP_PAUSE_API_KEY:-}" ]; then
    echo "LINKUP_PAUSE_API_KEY is not set; the recipes search Linkup Pause and the trainer stops without it" >&2
    exit 2
  fi
  gpus="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
  if [ "${gpus:-0}" -lt 5 ]; then
    echo "found ${gpus:-0} GPUs; this script needs 5 (server on GPU 0, trainer on GPUs 1-4)" >&2
    exit 2
  fi
fi

if [ -n "${VLLM_SERVE:-}" ]; then
  read -r -a serve <<< "$VLLM_SERVE"
elif command -v vllm-serve >/dev/null 2>&1; then
  serve=(vllm-serve)
else
  serve=(vllm serve)
fi

# gtm_grpo_onebox.py's server_command.
server_cmd=(
  "${serve[@]}" "$model"
  --host 127.0.0.1 --port "$port"
  --tensor-parallel-size 1
  --gpu-memory-utilization 0.85
  --dtype auto
  --weight-transfer-config '{"backend": "nccl"}'
  --moe-backend triton
  --return-tokens-as-token-ids
  --logprobs-mode processed_logprobs
  --enable-prefix-caching
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py
  --enable-auto-tool-choice --tool-call-parser gpt_oss_text
  --chat-template "$repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
  --max-model-len "$max_model_len"
  --enable-return-routed-experts
)

# gtm_grpo_onebox.py's build_config: the recipe with its server on 127.0.0.1 and a snapshot cache of the run's own.
config_py='
import sys, pathlib, yaml
recipe, config, cache, url, group_port = sys.argv[1:]
data = yaml.safe_load(pathlib.Path(recipe).read_text(encoding="utf-8"))
data["rollout_server_configs"] = [{"url": url, "group_port": int(group_port)}]
data["environment_kwargs"]["snapshot_dir"] = cache
pathlib.Path(cache).mkdir(parents=True, exist_ok=True)
pathlib.Path(config).write_text(yaml.safe_dump(data, sort_keys=False))
'
# gtm_grpo_onebox.py's download_frozen_boards, run while the server loads.
boards_py='
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[1], repo_type="dataset", max_workers=16))
'
health_py='
import os, sys, time, urllib.request
url, pid = sys.argv[1], int(sys.argv[2])
deadline = time.monotonic() + 40 * 60
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(f"the vLLM server exited before {url}/health answered")
    try:
        if urllib.request.urlopen(f"{url}/health", timeout=5).status == 200:
            sys.exit(0)
    except OSError:
        pass
    time.sleep(5)
sys.exit(f"{url}/health did not answer within 40 min")
'

show() { printf '%q ' "$@" | sed 's/ $//'; printf '\n'; }

server_pid=""
stop_server() {
  [ -n "$server_pid" ] || return 0
  kill -TERM -- "-$server_pid" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  server_pid=""
}
trap stop_server EXIT

# One stage: write its config, start a fresh server on GPU 0, train on GPUs 1-4, stop the server.
run_stage() {
  local name="$1" recipe="$2"; shift 2
  local dir="$output_dir/$name"
  local config="$dir/config.yaml" cache="$output_dir/snapshot-cache/$name"
  local url="http://127.0.0.1:$port"
  local server_env=(env -u LINKUP_PAUSE_API_KEY CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_MAX_CONNECTIONS=1)
  local trainer_env=(env CUDA_VISIBLE_DEVICES=1,2,3,4 CUDA_DEVICE_MAX_CONNECTIONS=1
    "PYTHONPATH=$repo${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
  local trainer_cmd=(torchrun --nproc_per_node=4 scripts/training/grpo/environmental.py "$config"
    "--output_dir=$dir" --report_to=none --attn_implementation=flash_attention_4 "$@")
  local boards
  boards="$(sed -n 's/^  frozen_boards_repo: *\([^ #]*\).*/\1/p' "$repo/$recipe")"

  if [ "$dry_run" = 1 ]; then
    echo "# stage $name"
    show mkdir -p "$dir"
    show python3 -c "$config_py" "$recipe" "$config" "$cache" "$url" "$group_port"
    echo "(cd / && setsid $(show "${server_env[@]}" "${server_cmd[@]}") > $(printf '%q' "$dir/server.log") 2>&1) &"
    show python3 -c "$boards_py" "$boards"
    show python3 -c "$health_py" "$url" '<server pid>'
    echo "$(show "${trainer_env[@]}" "${trainer_cmd[@]}") 2>&1 | tee -a $(printf '%q' "$dir/train.log")"
    echo "kill -TERM -- -<server pid>"
    return
  fi
  mkdir -p "$dir"
  (cd "$repo" && python3 -c "$config_py" "$recipe" "$config" "$cache" "$url" "$group_port")
  echo "stage $name: server on GPU 0, log $dir/server.log"
  (cd / && exec setsid "${server_env[@]}" "${server_cmd[@]}") > "$dir/server.log" 2>&1 &
  server_pid=$!
  (cd "$repo" && python3 -c "$boards_py" "$boards")
  python3 -c "$health_py" "$url" "$server_pid"
  echo "stage $name: trainer on GPUs 1-4, log $dir/train.log"
  (cd "$repo" && "${trainer_env[@]}" "${trainer_cmd[@]}") 2>&1 | tee -a "$dir/train.log"
  stop_server
}

run_stage ttfs "$stage1_recipe" --max_steps=150
stage1_checkpoint="$output_dir/ttfs/checkpoint-150"
if [ "$dry_run" = 0 ] && [ ! -f "$stage1_checkpoint/trainer_state.json" ]; then
  echo "$stage1_checkpoint has no trainer_state.json: stage 1 did not finish its step-150 save" >&2
  exit 1
fi
run_stage mixed "$stage2_recipe" "--init_adapter_from=$stage1_checkpoint" --max_steps=45
[ "$dry_run" = 1 ] || echo "done: the adapter is $output_dir/mixed/checkpoint-45"
