#!/usr/bin/env bash
# One ablation pass: the jobs of eval_full.sh (whole test split, default config, replay-or-live, one seed) under a
# named variant of the environment and server settings. Results carry the run name, which names the variant, so
# passes never overwrite each other or eval_full.sh's.
#   bash eval_ablate.sh --variant <name> --seed <int> [--search-provider linkup_pause|tavily] [--dry-run]
# Search as in eval_full.sh: Linkup Pause by default, tool_view v2, no Jina render fallback, frozen job boards.
# Variants, each adding to the one before (README.md, Ablations, gives the context lengths' arithmetic):
#   fixes           the environment's defaults: tool-less answer turns with one retry, leaked calls nudged, frozen
#                   boards read from local disk; --max-model-len 16384
#   effort_medium   + research turns at reasoning effort medium (answer turns keep the recipe's low)
#   keep_reasoning  + every tool-calling turn's reasoning kept in later prompts; --max-model-len 24576
#   harness_parity  + gtm_bench's budget and result sizes: --max-turns 11, 6000-character pages, 400-character search
#                   snippets, 25 jobs with 200-character snippets, a 12000-character result backstop;
#                   --max-model-len 49152
# Jobs: 1 rollout server on GTM_SERVER_FLAVOR + 1 client on GTM_CLIENT_FLAVOR (default: the server's); 2 h 30 min hard
# cap each, 3 h 30 min for harness_parity. The cost line prints the flavors' prices.
set -euo pipefail
# Both jobs default to a100-large (a same-flavor pair, $5.00/h together); GTM_SERVER_FLAVOR=h200 doubles the price.
export GTM_SERVER_FLAVOR="${GTM_SERVER_FLAVOR:-a100-large}"
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
parse_common "$@"
variant=""
seed=""
provider=linkup_pause
usage="usage: $0 --variant fixes|effort_medium|keep_reasoning|harness_parity --seed <int> [--search-provider <name>] [--dry-run]"
set -- ${REST_ARGS[@]+"${REST_ARGS[@]}"}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) variant="${2:-}"; shift 2 ;;
    --seed) seed="${2:-}"; shift 2 ;;
    --search-provider) provider="${2:-}"; shift 2 ;;
    *) die "$usage" ;;
  esac
done
[[ "$seed" =~ ^[0-9]+$ ]] || die "--seed <int> is required; $usage"

medium=(--reasoning-effort-research medium)
keep=(--keep-reasoning-across-turns true)
parity=(--max-turns 11 --fetch-page-chars 6000 --search-snippet-chars 400 --job-board-jobs 25 --job-snippet-chars 200
  --max-observation-chars 12000)
expected=95
cap=150
case "$variant" in
  fixes) knobs=(--max-model-len 16384) ;;
  effort_medium) knobs=(--max-model-len 16384 "${medium[@]}") ;;
  keep_reasoning) knobs=(--max-model-len 24576 "${medium[@]}" "${keep[@]}") ;;
  harness_parity)
    knobs=(--max-model-len 49152 "${medium[@]}" "${keep[@]}" "${parity[@]}")
    expected=150
    cap=210
    ;;
  *) die "$usage" ;;
esac
parse_eval_knobs "${knobs[@]}"
echo "variant $variant: --max-model-len $MAX_MODEL_LEN; eval.sh ${EVAL_ARGS[*]-}"
print_cost "$expected" "$cap" "$SERVER_FLAVOR" "$CLIENT_FLAVOR"
eval_pair "gtm-ablate-$(printf '%s' "$variant" | tr '_' '-')" "${cap}m" "$seed" 0 "$provider" default
