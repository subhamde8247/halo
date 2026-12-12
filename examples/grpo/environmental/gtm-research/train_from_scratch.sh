#!/usr/bin/env bash
# Retrains the shipped gtm_research adapter for gpt-oss-20b on one node with 5 GPUs, without Modal, in three stages:
#   stage 1  gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml from the base model: team tech and funding tasks
#            (dataset config tt_fs_v3), 150 steps
#   stage 2  gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml warm-started from stage 1's checkpoint-150: all task
#            families but M&A (config mixed_v1), 45 steps, with the mixed recipe (no discovery reward term)
#   stage 3  gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml warm-started from stage 2's checkpoint-45: config
#            discovery_v1 with M&A tasks and the discovery2 recipe's training-only penalties, 80 steps
# The adapter to ship is <output dir>/discovery2/checkpoints/checkpoint-80. Each warm start loads only the adapters:
# step 0, a fresh optimizer and the next recipe's dataset, as the Modal launcher's --warm-start does.
#
#   bash examples/grpo/environmental/gtm-research/train_from_scratch.sh [--output-dir DIR]
#       [--stage1-steps 150] [--stage2-steps 45] [--stage3-steps 80] [--dry-run]
#
# --output-dir defaults to $HALO_SCRATCH/gtm-research-from-scratch, else /tmp/halo/gtm-research-from-scratch.
# --stageN-steps sets a stage's optimizer steps; --stage3-steps 0 skips stage 3 and ends at stage 2's adapter. A stage
# shorter than its recipe's save interval saves every step instead, so checkpoint-N exists for the next stage's warm
# start. The three recipes hold a constant learning rate after a 3-step warmup, so a stage that --max_steps stops
# early trains as the first steps of the full recipe do. The mixed recipe runs 50 steps and discovery2 runs 100;
# the shipped stage 3 run went on to step 100, and its checkpoint-80 ships.
# --dry-run prints every command it would run and runs none.
#
# Hardware: 5 Blackwell GPUs (the runs used B300), the vLLM rollout server on GPU 0 and 4 trainer ranks on GPUs 1-4.
# The three stages took about 1,280 minutes on 5 B300s through the Modal launcher: about 510, 260 and 506.
#
# It runs the commands modal/gtm_grpo_onebox.py runs inside its container, with the same server flags, trainer
# environment, FlashAttention-4 override and warm start (--init_adapter_from), and a fresh server for each stage, as
# each Modal run gets its own container. On GPUs it has run one optimizer step a stage, all three stages, on 5 B300s
# on Modal through modal/train_from_scratch_onebox.py (2026-12-12): each server came up and stopped, each step trained
# on 64 rollouts and saved checkpoint-1, and stages 2 and 3 loaded the last stage's adapters. That step ran at learning
# rate 0 (the recipes warm up for 3 steps), so it checked the pipeline, not that training moves the adapter. The full
# 150 + 45 + 80 step retrain has not run from this script; the shipped adapter came from the Modal launcher.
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
stage3_recipe="$recipes/gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml"
stage1_steps=150
stage2_steps=45
stage3_steps=80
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
    --stage1-steps) stage1_steps="${2:?--stage1-steps needs a number}"; shift 2 ;;
    --stage1-steps=*) stage1_steps="${1#*=}"; shift ;;
    --stage2-steps) stage2_steps="${2:?--stage2-steps needs a number}"; shift 2 ;;
    --stage2-steps=*) stage2_steps="${1#*=}"; shift ;;
    --stage3-steps) stage3_steps="${2:?--stage3-steps needs a number}"; shift 2 ;;
    --stage3-steps=*) stage3_steps="${1#*=}"; shift ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

for n in "$stage1_steps" "$stage2_steps" "$stage3_steps"; do
  case "$n" in ''|*[!0-9]*) echo "step counts are whole numbers, got '$n'" >&2; exit 2 ;; esac
done
if [ "$stage1_steps" -lt 1 ] || [ "$stage2_steps" -lt 1 ]; then
  echo "stages 1 and 2 need at least one step each" >&2
  exit 2
fi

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

# Sets $steps_args to the trainer overrides for a stage of $1 steps from recipe $2: --max_steps, and --save_steps
# when the recipe's save interval is longer than the stage, so the stage still ends with checkpoint-<steps>.
step_overrides() {
  local every
  every="$(sed -n 's/^save_steps: *\([0-9]*\).*/\1/p' "$repo/$2")"
  steps_args=("--max_steps=$1")
  if [ -n "$every" ] && [ "$1" -lt "$every" ]; then steps_args+=("--save_steps=$1"); fi
}

# Stops the script when stage $1's run left no finished checkpoint-$2 for the next stage or the ship.
require_checkpoint() {
  local checkpoint="$output_dir/$1/checkpoints/checkpoint-$2"
  if [ "$dry_run" = 0 ] && [ ! -f "$checkpoint/trainer_state.json" ]; then
    echo "$checkpoint has no trainer_state.json: stage $1 did not finish its step-$2 save" >&2
    exit 1
  fi
}

# One stage: write its config, start a fresh server on GPU 0, train on GPUs 1-4, stop the server. The trainer gets
# <stage>/checkpoints as its output dir because it refuses a non-empty one, and the stage folder holds the config
# and logs, as the launcher's run folder does.
run_stage() {
  local name="$1" recipe="$2"; shift 2
  local started="$SECONDS"
  local dir="$output_dir/$name"
  local config="$dir/config.yaml" cache="$output_dir/snapshot-cache/$name"
  local url="http://127.0.0.1:$port"
  local server_env=(env -u LINKUP_PAUSE_API_KEY CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_MAX_CONNECTIONS=1)
  local trainer_env=(env CUDA_VISIBLE_DEVICES=1,2,3,4 CUDA_DEVICE_MAX_CONNECTIONS=1
    "PYTHONPATH=$repo${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
  local trainer_cmd=(torchrun --nproc_per_node=4 scripts/training/grpo/environmental.py "$config"
    "--output_dir=$dir/checkpoints" --report_to=none --attn_implementation=flash_attention_4 "$@")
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
  echo "stage $name: server stopped; the stage took $(( (SECONDS - started) / 60 )) min"
}

step_overrides "$stage1_steps" "$stage1_recipe"
run_stage ttfs "$stage1_recipe" "${steps_args[@]}"
require_checkpoint ttfs "$stage1_steps"
step_overrides "$stage2_steps" "$stage2_recipe"
run_stage mixed "$stage2_recipe" "--init_adapter_from=$output_dir/ttfs/checkpoints/checkpoint-$stage1_steps" "${steps_args[@]}"
require_checkpoint mixed "$stage2_steps"
last="mixed/checkpoints/checkpoint-$stage2_steps"
if [ "$stage3_steps" -gt 0 ]; then
  step_overrides "$stage3_steps" "$stage3_recipe"
  run_stage discovery2 "$stage3_recipe" "--init_adapter_from=$output_dir/$last" "${steps_args[@]}"
  require_checkpoint discovery2 "$stage3_steps"
  last="discovery2/checkpoints/checkpoint-$stage3_steps"
fi
if [ "$dry_run" = 1 ]; then
  echo "# the adapter to ship: $output_dir/$last"
else
  echo "done: the adapter to ship is $output_dir/$last"
fi
