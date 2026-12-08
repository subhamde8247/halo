#!/usr/bin/env bash
# One tier-2 harness-sweep run: the jobs of eval_ablate.sh (a vLLM server and an eval client, replay-or-live, frozen
# boards) on the dataset's dev config (gtm_bench's runs_sweep/tasks_dev_v3_5.csv, the dev tasks with v3.5 / ext v4
# rows, published by gtm_bench's publish_dev_hf.sh) under ONE named config of gtm_bench's runs_sweep/configs_tier2.json. Results carry the run name
# gtm-sweep-<config>-<date>-<id>, so runs never overwrite each other or the eval and ablation files.
#   bash eval_sweep.sh --config-name <name> --seed <int> [knob flags] [--configs-file <path>] [--dry-run]
# Knob flags override the config, each as `--set key=value` to gtm_bench.sweep_tier2:
#   --max-turns <n>  --max-model-len <n>  --max-tokens <n>  --max-episode-tokens <n>
#   --reasoning-effort-research low|medium|high  --reasoning-effort-answer low|medium|high  --keep-reasoning true|false
#   --temperature <x>  --top-p <x>  --search-provider <name>  --num-examples <n> (0 = all 150; 60 = the small set)
#   --tool-view v1|v2  --render-fallback true|false
#   --set <key>=<value>  any other key of gtm_bench/sweep_tier2.py EVAL_FLAGS
# Jobs: GTM_SERVER_FLAVOR and GTM_CLIENT_FLAVOR default to a100-large here (a same-flavor pair), no client fallback.
# The hard timeout is the config's estimated cap; the cost line prints the expected and capped price.
# Replay-or-live writes the bucket's snapshot copy, so run one sweep or ablation pair at a time.
set -euo pipefail
export GTM_SERVER_FLAVOR="${GTM_SERVER_FLAVOR:-a100-large}"
export GTM_CLIENT_FLAVOR="${GTM_CLIENT_FLAVOR:-$GTM_SERVER_FLAVOR}"
export GTM_CLIENT_FALLBACK_FLAVORS="${GTM_CLIENT_FALLBACK_FLAVORS:-}"
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
parse_common "$@"
name=""
seed=""
configs_file="$GTM_BENCH/runs_sweep/configs_tier2.json"
sets=()
usage="usage: $0 --config-name <name> --seed <int> [--tool-view v1|v2] [--render-fallback true|false] [--max-turns n] [--max-model-len n] [--max-tokens n] [--max-episode-tokens n] [--reasoning-effort-research l] [--reasoning-effort-answer l] [--keep-reasoning true|false] [--temperature x] [--top-p x] [--search-provider p] [--num-examples n] [--set k=v] [--configs-file f] [--dry-run]"
set -- ${REST_ARGS[@]+"${REST_ARGS[@]}"}
while [[ $# -gt 0 ]]; do
  [[ $# -ge 2 ]] || die "$1 takes a value; $usage"
  case "$1" in
    --config-name) name="$2" ;;
    --seed) seed="$2" ;;
    --configs-file) configs_file="$2" ;;
    --set) sets+=(--set "$2") ;;
    --max-turns|--max-model-len|--max-tokens|--max-episode-tokens|--reasoning-effort-research|\
    --reasoning-effort-answer|--keep-reasoning|--temperature|--top-p|--search-provider|--num-examples|--tool-view|\
    --render-fallback)
      key="$(printf '%s' "${1#--}" | tr '-' '_')"
      [[ "$key" == keep_reasoning ]] || [[ "$2" =~ ^[A-Za-z0-9._]+$ ]] || die "$1 takes a plain value, got $2"
      case "$key" in
        reasoning_effort_*|search_provider|tool_view) sets+=(--set "$key=\"$2\"") ;;
        *) sets+=(--set "$key=$2") ;;
      esac ;;
    *) die "$usage" ;;
  esac
  shift 2
done
[[ -n "$name" ]] || die "--config-name is required; $usage"
[[ "$seed" =~ ^[0-9]+$ ]] || die "--seed <int> is required; $usage"
[[ -f "$configs_file" ]] || die "no configs file $configs_file (set GTM_BENCH or --configs-file)"

resolved="$(cd "$GTM_BENCH" && .venv/bin/python -W ignore -m gtm_bench.sweep_tier2 args --file "$configs_file" \
  --name "$name" ${sets[@]+"${sets[@]}"})" || die "config $name did not resolve (message above)"
field() { printf '%s\n' "$resolved" | awk -F'\t' -v k="$1" '$1 == k { print $2 }'; }
config="$(field dataset_config)"
provider="$(field search_provider)"
num_examples="$(field num_examples)"
read -r -a EVAL_ARGS <<<"$(field eval_args)"
MAX_MODEL_LEN="$(field max_model_len)"
[[ "$config" == dev ]] || echo "note: dataset config $config, not dev" >&2
echo "config $name: dataset config $config, $provider, num_examples $num_examples, --max-model-len ${MAX_MODEL_LEN:-recipe}"
echo "eval.sh ${EVAL_ARGS[*]-}"
print_cost "$(field expected_min)" "$(field cap_min)" "$SERVER_FLAVOR" "$CLIENT_FLAVOR"
eval_pair "gtm-sweep-$(printf '%s' "$name" | tr '_' '-')" "$(field cap_min)m" "$seed" "$num_examples" "$provider" "$config"
