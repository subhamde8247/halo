#!/usr/bin/env bash
# Eval full: the base model on the whole test split of the default config, replay-or-live, one seed.
#   bash eval_full.sh --seed <int> [--dry-run] [--search-provider linkup_pause|tavily] [--config default] [overrides...]
# Search: Linkup Pause by default (LINKUP_PAUSE_API_KEY), tool_view v2, no Jina render fallback, frozen job boards.
# Overrides: --max-model-len <n> for the server, and eval.sh's environment overrides spelled with dashes
# (--max-turns, --answer-turn-tools, --answer-retries, --reasoning-effort-research, --reasoning-effort-answer,
# --keep-reasoning-across-turns, --fetch-page-chars, --search-snippet-chars, --job-board-jobs, --job-snippet-chars,
# --max-observation-chars, --tool-view, --render-fallback true). Results carry the provider and the run name, so a
# rerun never overwrites a result.
# Jobs: 1 rollout server on GTM_SERVER_FLAVOR + 1 client on GTM_CLIENT_FLAVOR (default: the server's), 2 h 30 min hard
# cap each (the judges' 2-hour limit plus image pull and model load); the cost line prints the flavors' prices.
set -euo pipefail
# Both jobs default to a100-large (a same-flavor pair, $5.00/h together); GTM_SERVER_FLAVOR=h200 doubles the price.
export GTM_SERVER_FLAVOR="${GTM_SERVER_FLAVOR:-a100-large}"
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
parse_common "$@"
parse_eval_knobs ${REST_ARGS[@]+"${REST_ARGS[@]}"}
seed=""
provider=linkup_pause
config=default
set -- ${REST_ARGS[@]+"${REST_ARGS[@]}"}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) seed="$2"; shift 2 ;;
    --search-provider) provider="$2"; shift 2 ;;
    --config) config="$2"; shift 2 ;;
    *) die "usage: $0 --seed <int> [--dry-run] [--search-provider <name>] [--config default|<GTM_EXT_TASK_SET>] [overrides...]" ;;
  esac
done
[[ "$seed" =~ ^[0-9]+$ ]] || die "--seed <int> is required"
print_cost 95 150 "$SERVER_FLAVOR" "$CLIENT_FLAVOR"
eval_pair gtm-eval-full 150m "$seed" 0 "$provider" "$config"
