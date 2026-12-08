#!/usr/bin/env bash
# Runs inside the eval client job (Halo's training image, CPU):
#   eval_client.sh <seed> <num_examples> <search_provider> <config>
# Copies the frozen job boards to local disk (a download of GTM_FROZEN_BOARDS_REPO, else a parallel copy from the
# /mnt/frozen-boards mount), waits for the `vllm` alias's /health, then runs eval.sh replay-or-live on them, with
# GTM_EVAL_ARGS (eval.sh's environment overrides) appended and the run name as the variant tag. Scores and
# trajectories go to the runs bucket under /outputs/eval/gtm-research, the snapshot's writable copy beside them.
# Prints the wall time and generated tokens per second.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=job_setup.sh
source "$here/job_setup.sh"

if [[ $# -ne 4 ]]; then
  echo "usage: $0 <seed> <num_examples> <search_provider> <config>" >&2
  exit 2
fi
seed="$1"
num_examples="$2"
search_provider="$3"
config="$4"

python3 "$GTM_TOOLS" alive &

# Reading the boards straight off the hf:// mount costs one round trip per file inside the first job-board call.
frozen=/tmp/frozen-boards
mkdir -p "$frozen"
copy_started=$(date +%s)
if [[ -n "${GTM_FROZEN_BOARDS_REPO:-}" ]] && python3 -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=["*.json.gz"], max_workers=16)' \
    "$GTM_FROZEN_BOARDS_REPO" "$frozen"; then
  source_text="downloaded $GTM_FROZEN_BOARDS_REPO"
else
  (cd /mnt/frozen-boards && find . -maxdepth 1 -name '*.json.gz' -print0 | xargs -0 -P 32 -I{} cp {} "$frozen/")
  source_text="copied from /mnt/frozen-boards"
fi
echo "frozen boards: $(find "$frozen" -maxdepth 1 -name '*.json.gz' | wc -l | tr -d ' ') files $source_text to $frozen in $(( $(date +%s) - copy_started )) s"

# Word-split on purpose: GTM_EVAL_ARGS holds eval.sh flags and values without spaces.
read -r -a eval_args <<<"${GTM_EVAL_ARGS:-}"

server="http://${HF_NETWORK_GROUP_PREFIX:?}vllm:8000"
python3 "$GTM_TOOLS" wait-http "$server/health" --timeout-s "${GTM_SERVER_WAIT_S:-2400}"

export VLLM_SERVER_URL="$server"
export HALO_DATA_ROOT=/outputs
tokens_before=$(python3 "$GTM_TOOLS" metric "$server" vllm:generation_tokens_total)
started=$(date +%s)
status=0
bash "$GTM_CHECKOUT/examples/grpo/environmental/gtm-research/eval.sh" \
  --model "${GTM_MODEL:-unsloth/gpt-oss-20b-BF16}" --seed "$seed" \
  --tool_mode replay-or-live --frozen_boards_dir "$frozen" \
  --search_provider "$search_provider" --num_examples "$num_examples" --config "$config" \
  --variant "${GTM_RUN_NAME:?}" ${eval_args[@]+"${eval_args[@]}"} || status=$?
wall=$(( $(date +%s) - started ))
tokens_after=$(python3 "$GTM_TOOLS" metric "$server" vllm:generation_tokens_total || echo "$tokens_before")
python3 -c 'import sys; w, a, b = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); sys.stdout.write(f"wall time {w / 60:.1f} min; {a - b:.0f} generated tokens, {(a - b) / max(w, 1):.0f} tokens/s\n")' \
  "$wall" "$tokens_after" "$tokens_before"
echo "results: hf://buckets/${GTM_RUNS_BUCKET:-?}/eval/gtm-research"
exit "$status"
