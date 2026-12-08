#!/usr/bin/env bash
# Train smoke: 5 steps of gptoss-20b-gtm-research-lora-ep1.yaml, a save at step 5, no eval (eval_strategy no and
# eval_on_start false: the recipe's eval_on_start runs an eval pass even when eval_strategy is no).
#   bash train_smoke.sh [--dry-run] [--init-only]
# Jobs: 1 x h200 rollout server + 1 x h200 trainer ($10.00/h together), 75 min hard cap each.
# Estimated cost: about $8 (45 min: image pulls, two model loads, 5 steps); cap $12.50.
# Search: the recipe's Linkup Pause, so LINKUP_PAUSE_API_KEY must be set in this shell (the launch stops before
# submitting anything otherwise); 80 episodes at up to about 6 Pause calls each, so at most about 500 credits.
# --init-only: the same server, and a trainer that runs only Halo's weight-sync preflight against it
# (scripts/profiling/weight_sync_transport.py: form the NCCL group, push one tensor unchanged, exit). No recipe model
# load, no rollouts, no search key. About 12 min, about $2; 25 min cap, $4.17.
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
parse_common "$@"
INIT_ONLY=0
for arg in ${REST_ARGS[@]+"${REST_ARGS[@]}"}; do
  if [[ "$arg" == --init-only ]]; then INIT_ONLY=1; else die "usage: $0 [--dry-run] [--init-only]"; fi
done
recipe=examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1.yaml
if [[ "$INIT_ONLY" -eq 1 ]]; then
  echo "estimated cost: about \$2, cap \$4.17 (2 x h200, 25 min)"
  train_pair gtm-train-init 25m "$recipe" 1 "${GTM_TRAINER_FLAVOR:-h200}"
else
  # GTM_SMOKE_ROW_CAP (default 16384) sets max_train_row_tokens for the smoke only, so a row the trainer cannot hold
  # is counted (sampling/rows_over_cap_frac) and not an out-of-memory stop; 0 leaves the cap off.
  cap=()
  if [[ "${GTM_SMOKE_ROW_CAP:-16384}" != 0 ]]; then cap=(--max_train_row_tokens="${GTM_SMOKE_ROW_CAP:-16384}"); fi
  # GTM_SMOKE_ATTN overrides the recipe's attn_implementation for the smoke (e.g. flex_attention).
  attn=()
  if [[ -n "${GTM_SMOKE_ATTN:-}" ]]; then attn=(--attn_implementation="$GTM_SMOKE_ATTN"); fi
  echo "estimated cost: about \$10, cap \$20 (2 x h200, 120 min)"
  train_pair gtm-train-smoke 120m "$recipe" 1 "${GTM_TRAINER_FLAVOR:-h200}" --max_steps=5 --save_steps=5 --eval_strategy=no --eval_on_start=false \
    ${cap[@]+"${cap[@]}"} ${attn[@]+"${attn[@]}"}
fi
