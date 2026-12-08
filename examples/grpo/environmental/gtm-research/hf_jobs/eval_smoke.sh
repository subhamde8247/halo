#!/usr/bin/env bash
# Eval smoke: the base model on the first 5 test tasks of the default config, replay-or-live.
#   bash eval_smoke.sh [--dry-run] [--search-provider linkup_pause|tavily] [--config default] [overrides...]
# Search and overrides as in eval_full.sh.
# Jobs: 1 rollout server on GTM_SERVER_FLAVOR + 1 client on GTM_CLIENT_FLAVOR (default: the server's), 45 min hard cap
# each; the cost line prints the flavors' prices.
set -euo pipefail
# Both jobs default to a100-large (a same-flavor pair, $5.00/h together); GTM_SERVER_FLAVOR=h200 doubles the price.
export GTM_SERVER_FLAVOR="${GTM_SERVER_FLAVOR:-a100-large}"
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
parse_common "$@"
parse_eval_knobs ${REST_ARGS[@]+"${REST_ARGS[@]}"}
provider=linkup_pause
config=default
set -- ${REST_ARGS[@]+"${REST_ARGS[@]}"}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --search-provider) provider="$2"; shift 2 ;;
    --config) config="$2"; shift 2 ;;
    *) die "usage: $0 [--dry-run] [--search-provider <name>] [--config default|<GTM_EXT_TASK_SET>] [overrides...]" ;;
  esac
done
print_cost 30 45 "$SERVER_FLAVOR" "$CLIENT_FLAVOR"
eval_pair gtm-eval-smoke 45m 0 5 "$provider" "$config"
