#!/usr/bin/env bash
# Runs inside the rollout-server job (Halo's vLLM image): GTM_SERVERS vLLM servers, one GPU each, on ports 8000,
# 8001, ... with the gpt-oss flags of the gtm-research docs page (Evaluation) and docker-compose.vllm.yml. A training
# server (GTM_SERVER_MODE=train) adds R3 (--enable-return-routed-experts), which routing_replay: rollout needs.
# GTM_MAX_MODEL_LEN sets --max-model-len (default 16384, the recipes' window).
# The job ends when the partner job (alias `client`) stops answering its heartbeat, when it never answers within
# GTM_PARTNER_GRACE_S, or when a server exits; the job's --timeout caps it in any case. "Stops answering" means
# GTM_PARTNER_GONE_S seconds without a reply (default 60).
# nvidia-smi's memory and utilization of every GPU, once a second, go to server_gpu.csv in the run's folder of the
# runs bucket (/outputs/runs/$GTM_RUN_NAME, the trainer's) every GTM_LOG_SYNC_S seconds and at exit.
# The server runs with the image's own PYTHONPATH, as the official recipe (human-docs/huggingface-jobs.md, "Online
# GRPO in a network group") and docker-compose.vllm.yml do: it reads only the chat template from the checkout, and the
# parser plugins come from /opt. job_setup.sh says why the checkout must stay off it.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export GTM_CHECKOUT_ON_PYTHONPATH=0
# shellcheck source=job_setup.sh
source "$here/job_setup.sh"

servers="${GTM_SERVERS:-1}"
mode="${GTM_SERVER_MODE:-eval}"
model="${GTM_MODEL:-unsloth/gpt-oss-20b-BF16}"
case "$mode" in
  eval|train) ;;
  *) echo "GTM_SERVER_MODE must be eval or train, got $mode" >&2; exit 2 ;;
esac

# Weight sync unpickles the trainer's ncclUniqueId through the image's shim; a second class there fails only at
# /init_weight_transfer_engine, minutes later. This is verify_image.py's check_unique_id_pickle_shim, run before the
# model load.
if [[ "$mode" == train ]]; then
  python3 - <<'PY'
import halo.weight_sync.transport.nccl_library as shim
from vllm.distributed.device_communicators.pynccl_wrapper import ncclUniqueId

assert shim.ncclUniqueId is ncclUniqueId, f"{shim.__file__} defines its own ncclUniqueId, not vLLM's"
print(f"ncclUniqueId pickle shim: OK ({shim.__file__})")
PY
fi

# Written to local disk and copied whole, since the bucket mount may upload a file only once it is closed.
run_dir="/outputs/runs/${GTM_RUN_NAME:?}"
mkdir -p "$run_dir" /tmp/halo
gpu_csv=/tmp/halo/server_gpu.csv
sync_gpu_log() {
  if [[ -f "$gpu_csv" ]]; then cp "$gpu_csv" "$run_dir/server_gpu.csv" 2>/dev/null || true; fi
}
gpu_logger=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 1 >"$gpu_csv" &
  gpu_logger=$!
fi
(while sleep "${GTM_LOG_SYNC_S:-180}"; do sync_gpu_log; done) &
gpu_syncer=$!
trap 'kill "$gpu_syncer" ${gpu_logger:+"$gpu_logger"} 2>/dev/null || true; sync_gpu_log' EXIT

pids=()
for ((i = 0; i < servers; i++)); do
  args=(
    serve "$model"
    --host "${GTM_VLLM_HOST:-0.0.0.0}" --port $((8000 + i))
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
    --chat-template "$GTM_CHECKOUT/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
    --max-model-len "${GTM_MAX_MODEL_LEN:-16384}"
  )
  if [[ "$mode" == train ]]; then
    args+=(--enable-return-routed-experts)
  fi
  CUDA_VISIBLE_DEVICES="$i" VLLM_ENFORCE_STRICT_TOOL_CALLING=0 vllm "${args[@]}" &
  pids+=($!)
done

python3 "$GTM_TOOLS" watch --alias client --grace-s "${GTM_PARTNER_GRACE_S:-2700}" \
  --gone-s "${GTM_PARTNER_GONE_S:-60}" &
watcher=$!

status=0
wait -n "${pids[@]}" "$watcher" || status=$?
if kill -0 "$watcher" 2>/dev/null; then
  echo "a vLLM server exited (status $status) while the partner was running" >&2
  [[ "$status" -eq 0 ]] && status=1
fi
# The bare wait below would otherwise wait on the GPU logger and its syncer for ever.
kill "${pids[@]}" "$watcher" "$gpu_syncer" ${gpu_logger:+"$gpu_logger"} 2>/dev/null || true
wait || true
exit "$status"
