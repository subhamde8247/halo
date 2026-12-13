#!/usr/bin/env bash
# Evaluate one served model on a gtm_research test split under the training recipe's rollout contract:
#   VLLM_SERVER_URL=http://localhost:8000 bash examples/grpo/environmental/gtm-research/eval.sh --model <served name> --seed <int>
# Start the server first (launch line: agent-docs/training-methods/async-grpo/environments/tasks/gtm-research.md#evaluation).
# Options:
#   --config <name>              dataset config: discovery_v1 (default, the reported test split), fresh_v1 (the held-back
#                                pool scripts/before_training/generate_gtm_research_tasks.py serves first), default
#                                (GTM_TASK_SET in task_set.env), that file's GTM_EXT_TASK_SET, or
#                                dev (the harness sweep's dev split of train tasks; needs frozen boards like the ext set).
#                                discovery_v1 and fresh_v1 are in the published dataset; the other three fail to load from it.
#   --tasks_file <path>          score a .parquet or .csv that generate_gtm_research_tasks.py wrote instead of a dataset
#                                config, under the same recipe, sampling and context fields as discovery_v1; a relative
#                                path is read from the current directory. Not with --config or --no_frozen_boards.
#   --tool_mode <mode>           replay-or-live (default: the recording when present, the web otherwise, recording
#                                what it fetches), or replay (the recording only; no API key, no web)
#   --frozen_boards_dir <dir>    gtm_bench's frozen job boards on local disk; default: the dataset FROZEN_BOARDS_REPO
#                                names (subham8247/gtm-research-frozen-boards when unset)
#   --no_frozen_boards           read job boards live; the ext and dev configs refuse it
#   --search_provider <name>     linkup_pause (default), tavily, firecrawl, linkup or linkup_rewind
#   --render_fallback true|false Jina Reader for blocked or empty pages; default false (Jina is not a competition
#                                partner; under Pause, Pause's copy of the page stands in)
#   --rewind_as_of <YYYY-MM-DD>  linkup_rewind's day; default task_set.env's day for the config
#   --num_examples <n>           the first n test rows; 0 (default) runs them all
#   --variant <tag>              appended to the result file names, so runs under different settings never overwrite
# Overrides of the recipe's environment, each left to the recipe when not given (docs page, Configuration):
#   --max_turns <n>  --answer_turn_tools true|false  --answer_retries <n>  --keep_reasoning_across_turns true|false
#   --reasoning_effort_research low|medium|high  --reasoning_effort_answer low|medium|high
#   --fetch_page_chars <n>  --search_snippet_chars <n>  --job_board_jobs <n>  --job_snippet_chars <n>
#   --tool_view v1|v2       (v1: the tool outputs of runs before the switch; default v2, the recipe's)
#   --max_observation_chars <n>
#   --keep_tool_results <n>  --elided_result_chars <n>  --elided_job_urls <n>  --context_budget_tokens <n>
#   --budget_wrap_up_frac <x>
#                           (context shaping; docs page, Context budget)
# Sweep settings, each left to the recipe when not given:
#   --wrap_up_turns <n>  --max_tool_calls_per_turn <n>  --reasoning_effort low|medium|high
#   --system_prompt_file <path, absolute or from the repo root>   replaces the environment's system prompt
#   --temperature <x>  --top_p <x>  --max_tokens <n>              eval_env.py's sampling flags
#   --max_episode_tokens <n>     the recipe's rollout_max_episode_tokens, in a copy of the recipe under /tmp
# replay-or-live records into a writable snapshot under the output directory, one per provider: web-snapshot (Tavily)
# starts as a download of the published Tavily snapshot, web-snapshot-<provider> (any other) starts empty, since a
# web_search key names its provider and a Tavily recording replays none of its searches. The search pacer is the
# provider's default (Pause 50 a second, Tavily 30 a minute), not the recipe's training setting.
# replay-or-live needs the provider's key (LINKUP_PAUSE_API_KEY by default) and outbound network.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# task_set.env is a local file that git does not track. Without it, these are the sets the published dataset was
# built from.
# shellcheck source=/dev/null
if [[ -f "$here/task_set.env" ]]; then source "$here/task_set.env"; fi
: "${GTM_TASK_SET:=v3_5}" "${GTM_EXT_TASK_SET:=ext_v4}"
: "${GTM_REWIND_AS_OF:=2026-12-03}" "${GTM_EXT_REWIND_AS_OF:=2026-12-05}"
usage="usage: $0 --model <served model name> --seed <int> [--config discovery_v1 (default)|fresh_v1|default|${GTM_EXT_TASK_SET}|dev | --tasks_file <generated .parquet or .csv>] [--tool_mode replay-or-live|replay] [--frozen_boards_dir <dir>|--no_frozen_boards] [--search_provider <name>] [--render_fallback true|false] [--rewind_as_of <day>] [--num_examples <n>] [--variant <tag>] [environment overrides, see the header]"
model=""
seed=""
config="discovery_v1"
config_given=0
tasks_file=""
tool_mode="replay-or-live"
frozen_boards_dir=""
no_frozen_boards=0
search_provider="linkup_pause"
render_fallback=false
rewind_as_of=""
num_examples=0
variant=""
max_turns=""
sampling=()
max_episode_tokens=""
# Environment overrides as JSON members, appended to --env_kwargs.
overrides=""
add_override() {
  overrides="${overrides}, \"$1\": $2"
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --config) config="$2"; config_given=1; shift 2 ;;
    --tasks_file) tasks_file="$2"; shift 2 ;;
    --tool_mode) tool_mode="$2"; shift 2 ;;
    --frozen_boards_dir) frozen_boards_dir="$2"; shift 2 ;;
    --no_frozen_boards) no_frozen_boards=1; shift ;;
    --render_fallback)
      [[ "$2" == true || "$2" == false ]] || { echo "$1 takes true or false, got $2" >&2; exit 2; }
      render_fallback="$2"; shift 2 ;;
    --search_provider) search_provider="$2"; shift 2 ;;
    --rewind_as_of) rewind_as_of="$2"; shift 2 ;;
    --num_examples) num_examples="$2"; shift 2 ;;
    --variant) variant="$2"; shift 2 ;;
    --max_turns) max_turns="$2"; shift 2 ;;
    --answer_turn_tools|--keep_reasoning_across_turns)
      [[ "$2" == true || "$2" == false ]] || { echo "$1 takes true or false, got $2" >&2; exit 2; }
      add_override "${1#--}" "$2"; shift 2 ;;
    --answer_retries|--fetch_page_chars|--search_snippet_chars|--job_board_jobs|--job_snippet_chars|--max_observation_chars)
      [[ "$2" =~ ^[0-9]+$ ]] || { echo "$1 takes a whole number, got $2" >&2; exit 2; }
      add_override "${1#--}" "$2"; shift 2 ;;
    --tool_view)
      case "$2" in v1|v2) ;; *) echo "$1 takes v1 or v2, got $2" >&2; exit 2 ;; esac
      add_override tool_view "\"$2\""; shift 2 ;;
    --reasoning_effort_research|--reasoning_effort_answer|--reasoning_effort)
      case "$2" in low|medium|high) ;; *) echo "$1 takes low, medium or high, got $2" >&2; exit 2 ;; esac
      add_override "${1#--}" "\"$2\""; shift 2 ;;
    --wrap_up_turns|--max_tool_calls_per_turn|--keep_tool_results|--elided_result_chars|--elided_job_urls|--context_budget_tokens)
      [[ "$2" =~ ^[0-9]+$ ]] || { echo "$1 takes a whole number, got $2" >&2; exit 2; }
      add_override "${1#--}" "$2"; shift 2 ;;
    --budget_wrap_up_frac)
      [[ "$2" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || { echo "$1 takes a number from 0 to 1, got $2" >&2; exit 2; }
      add_override "${1#--}" "$2"; shift 2 ;;
    --system_prompt_file)
      prompt_file="$2"
      [[ "$prompt_file" == /* ]] || prompt_file="$here/../../../../$prompt_file"
      [[ -s "$prompt_file" ]] || { echo "$1: no such non-empty file $2" >&2; exit 2; }
      add_override system_prompt "$(python3 -c 'import json, sys; print(json.dumps(open(sys.argv[1], encoding="utf-8").read().strip()))' "$prompt_file")"
      shift 2 ;;
    --temperature|--top_p)
      [[ "$2" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "$1 takes a number, got $2" >&2; exit 2; }
      sampling+=("$1" "$2"); shift 2 ;;
    --max_tokens)
      [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "$1 takes a whole number, got $2" >&2; exit 2; }
      sampling+=("$1" "$2"); shift 2 ;;
    --max_episode_tokens)
      [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "$1 takes a whole number, got $2" >&2; exit 2; }
      max_episode_tokens="$2"; shift 2 ;;
    *) echo "$usage" >&2; exit 2 ;;
  esac
done
if [[ -z "$model" || -z "$seed" ]]; then
  echo "$usage" >&2
  exit 2
fi
if [[ -n "$max_turns" && ! "$max_turns" =~ ^[1-9][0-9]*$ ]]; then
  echo "--max_turns takes a whole number of at least 1, got $max_turns" >&2
  exit 2
fi
if [[ -n "$variant" && ! "$variant" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "--variant takes letters, digits, '.', '_' and '-' only, got $variant" >&2
  exit 2
fi
case "$tool_mode" in
  replay|replay-or-live) ;;
  *) echo "--tool_mode must be replay or replay-or-live, got $tool_mode" >&2; exit 2 ;;
esac

case "$search_provider" in
  tavily|firecrawl|linkup|linkup_pause|linkup_rewind) ;;
  *) echo "--search_provider must be tavily, firecrawl, linkup, linkup_pause or linkup_rewind, got $search_provider" >&2; exit 2 ;;
esac
case "$config" in
  discovery_v1|fresh_v1|default|"$GTM_EXT_TASK_SET"|dev) ;;
  *) echo "--config must be discovery_v1, fresh_v1, default, $GTM_EXT_TASK_SET (task_set.env) or dev, or pass --tasks_file <path>, got $config" >&2; exit 2 ;;
esac
if [[ -n "$tasks_file" ]]; then
  if [[ "$config_given" -eq 1 ]]; then echo "--tasks_file and --config are exclusive" >&2; exit 2; fi
  case "$tasks_file" in
    *.parquet|*.csv) ;;
    *) echo "--tasks_file takes a .parquet or .csv file, got $tasks_file" >&2; exit 2 ;;
  esac
  [[ -s "$tasks_file" ]] || { echo "--tasks_file: no such non-empty file $tasks_file" >&2; exit 2; }
  # eval.sh cds to the repo root below, so pin the path the caller meant.
  tasks_file="$(cd "$(dirname "$tasks_file")" && pwd)/$(basename "$tasks_file")"
  tasks_name="$(basename "$tasks_file")"
  config="tasks-${tasks_name%.*}"
fi
if [[ -z "$rewind_as_of" ]]; then
  if [[ "$config" == "$GTM_EXT_TASK_SET" ]]; then rewind_as_of="$GTM_EXT_REWIND_AS_OF"; else rewind_as_of="$GTM_REWIND_AS_OF"; fi
fi

server_url="${VLLM_SERVER_URL:-http://localhost:8000}"
dataset="subham8247/gtm-research-rl"
snapshot_repo="subham8247/gtm-research-web-snapshot"
frozen_boards_repo="${FROZEN_BOARDS_REPO:-subham8247/gtm-research-frozen-boards}"
# The discovery_eval recipe: the environment, turn cap, token budgets and sampling the reported numbers ran under.
recipe="examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-discovery-eval-onebox.yaml"
# discovery_v1, fresh_v1 and generated rows carry job_board_function_filter, which the recipe's per_task function
# filter reads.
context_fields=(family task_id grading_rule answer_format_block)
if [[ "$config" == discovery_v1 || "$config" == fresh_v1 || -n "$tasks_file" ]]; then
  context_fields+=(job_board_function_filter)
fi
# eval_env.py reads a local data file as its one split, so a tasks file needs no --config.
data_args=(--dataset "$dataset" --config "$config" --split test)
if [[ -n "$tasks_file" ]]; then data_args=(--dataset "$tasks_file" --split test); fi
out_dir="${HALO_DATA_ROOT:-/tmp/halo}/eval/gtm-research"
if [[ "$search_provider" == tavily ]]; then
  snapshot_dir="${out_dir}/web-snapshot"
else
  snapshot_dir="${out_dir}/web-snapshot-${search_provider}"
fi
run_name="$(printf '%s' "$model" | tr '/:' '__')__${config}__${search_provider}__seed${seed}${variant:+__${variant}}"
mkdir -p "$out_dir"
if [[ "$search_provider" != tavily ]]; then mkdir -p "$snapshot_dir"; fi

# The recipe names a frozen-boards repo; each branch sets both keys, since the environment refuses both set.
if [[ "$no_frozen_boards" -eq 1 ]]; then
  if [[ -n "$tasks_file" ]]; then
    echo "--tasks_file needs the frozen job boards its gold was built from; drop --no_frozen_boards" >&2
    exit 2
  fi
  if [[ "$config" == "$GTM_EXT_TASK_SET" || "$config" == dev ]]; then
    echo "--config $config needs the frozen job boards its gold was built from; drop --no_frozen_boards" >&2
    exit 2
  fi
  frozen=", \"frozen_boards_dir\": null, \"frozen_boards_repo\": null"
elif [[ -n "$frozen_boards_dir" ]]; then
  frozen=", \"frozen_boards_dir\": \"${frozen_boards_dir}\", \"frozen_boards_repo\": null"
else
  frozen=", \"frozen_boards_dir\": null, \"frozen_boards_repo\": \"${frozen_boards_repo}\""
fi

turns=()
if [[ -n "$max_turns" ]]; then turns=(--max_turns "$max_turns"); fi

cd "$(dirname "$0")/../../../.."
if [[ -n "$max_episode_tokens" ]]; then
  # A copy of the recipe with only rollout_max_episode_tokens changed; eval_env.py has no flag for it.
  copy="${TMPDIR:-/tmp}/gtm-eval-recipe-${run_name}.yaml"
  grep -q '^rollout_max_episode_tokens: ' "$recipe" || { echo "$recipe has no rollout_max_episode_tokens line" >&2; exit 2; }
  sed "s/^rollout_max_episode_tokens: .*/rollout_max_episode_tokens: ${max_episode_tokens}/" "$recipe" >"$copy"
  recipe="$copy"
fi
if [[ "$search_provider" == tavily && ! -d "$snapshot_dir" ]]; then
  python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], repo_type='dataset', local_dir=sys.argv[2])" \
    "$snapshot_repo" "$snapshot_dir"
fi
python scripts/environments/inference/eval_env.py \
  --env_type gtm_research \
  --training_config "$recipe" \
  "${data_args[@]}" \
  --base_url "${server_url%/}/v1" --model "$model" \
  --seed "$seed" ${turns[@]+"${turns[@]}"} ${sampling[@]+"${sampling[@]}"} \
  --num_examples "$num_examples" --max_workers 16 \
  --context_fields "${context_fields[@]}" \
  --group_by family --id_field task_id \
  --env_kwargs "{\"tool_mode\": \"${tool_mode}\", \"snapshot_repo\": null, \"snapshot_dir\": \"${snapshot_dir}\", \"search_provider\": \"${search_provider}\", \"search_requests_per_minute\": null, \"render_fallback\": ${render_fallback}, \"rewind_as_of\": \"${rewind_as_of}\"${frozen}${overrides}}" \
  --output_path "${out_dir}/${run_name}.json" \
  --save_trajectories "${out_dir}/${run_name}.trajectories.jsonl"
# The plain grader score beside the report's mean_reward, which also carries the tool and turn prices and the signed
# rules' negatives: reward/objective, max(0, score) per episode, averaged as eval_sh_onebox.py's mean_objective is.
python - "${out_dir}/${run_name}.trajectories.jsonl" <<'PY'
import json
import sys

objectives = []
with open(sys.argv[1], encoding="utf-8") as trajectories:
    for line in trajectories:
        rec = json.loads(line)
        if rec.get("type") != "episode" or rec.get("generation_error"):
            continue
        score = float(((rec.get("info") or {}).get("gtm_grade") or {}).get("score", 0.0))
        objectives.append(max(0.0, score))
mean = sum(objectives) / len(objectives) if objectives else float("nan")
print(f"overall: n={len(objectives)}  mean_score={mean:.3f}  (mean reward/objective: the grader's score, floored at 0)")
PY
