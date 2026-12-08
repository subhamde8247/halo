# shellcheck shell=bash
# Shared by the launchers in this folder (probe.sh, eval_smoke.sh, eval_full.sh, eval_ablate.sh, train_smoke.sh,
# overfit32.sh). It
# follows "Online GRPO in a network group" in human-docs/huggingface-jobs.md: the rollout server on Halo's vLLM image
# and the client or trainer on Halo's training image run as two jobs in one network group, the server claiming the
# alias `vllm`. Our checkout reaches both jobs as a local-directory volume, which `hf jobs run` syncs to the private
# `<namespace>/jobs-artifacts` bucket and mounts read-only; it is staged first from git's file list and secret-scanned.
set -euo pipefail

HF_JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HF_JOBS_DIR/../../../../.." && pwd)"
HF="${HF_CLI:-/Users/subhamde/Documents/halo-gtm/.venv/bin/hf}"
GTM_BENCH="${GTM_BENCH:-/Users/subhamde/Documents/halo-gtm}"
HALO_TAG="1.3.0"
TRAIN_IMAGE="public.ecr.aws/whitecircle/halo:hopper-${HALO_TAG}"
VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-${HALO_TAG}"
# Private Storage Bucket for scores, trajectories, logs and checkpoints (`hf buckets create gtm-research-runs --private`).
RUNS_BUCKET="${GTM_RUNS_BUCKET:-subham8247/gtm-research-runs}"
FROZEN_BOARDS_REPO="subham8247/gtm-research-frozen-boards"
NAMESPACE="${HF_JOBS_NAMESPACE:-}"
SERVER_FLAVOR="${GTM_SERVER_FLAVOR:-h200}"
# An eval client defaults to the server's flavor: a network group cannot mix hardware families.
CLIENT_FLAVOR="${GTM_CLIENT_FLAVOR:-$SERVER_FLAVOR}"
# A job that waits longer than this for hardware fails, so one half of a pair never runs alone for long.
SCHEDULING_TIMEOUT="${GTM_SCHEDULING_TIMEOUT:-30m}"
STAGE="${GTM_STAGE_DIR:-${TMPDIR:-/tmp}/halo-gtm-hf-jobs-checkout}"
CHECKOUT_MOUNT="/mnt/checkout"
JOB_SCRIPTS="$CHECKOUT_MOUNT/examples/grpo/environmental/gtm-research/hf_jobs"
# Staged files larger than this many KiB stop the launch; the code and configs the jobs need are far smaller.
MAX_STAGED_KIB=2048
DRY_RUN=0
EVAL_ARGS=()
MAX_MODEL_LEN=""

die() {
  echo "error: $*" >&2
  exit 1
}

# HuggingFace's list price of a flavor in dollars an hour (https://huggingface.co/docs/hub/jobs-pricing), or "" for
# one this table lacks.
flavor_price() {
  case "$1" in
    cpu-basic) echo 0.01 ;;
    cpu-upgrade) echo 0.03 ;;
    cpu-xl) echo 1.00 ;;
    cpu-performance) echo 1.90 ;;
    a100-large) echo 2.50 ;;
    rtx-pro-6000) echo 2.75 ;;
    h200) echo 5.00 ;;
    h200x2) echo 10.00 ;;
    *) echo "" ;;
  esac
}

# Prints the cost of a server and a client job running <expected> minutes, and of both running to <cap> minutes.
#   print_cost <expected minutes> <cap minutes> <server flavor> <client flavor>
print_cost() {
  local server_price client_price
  server_price=$(flavor_price "$3")
  client_price=$(flavor_price "$4")
  if [[ -z "$server_price" || -z "$client_price" ]]; then
    echo "estimated cost: unknown (no list price here for $3 or $4); ${2} min cap on each job"
    return 0
  fi
  awk -v e="$1" -v c="$2" -v s="$server_price" -v k="$client_price" -v sf="$3" -v cf="$4" 'BEGIN {
    printf "estimated cost: about $%.2f (%d min), cap $%.2f (%d min); %s $%.2f/h + %s $%.2f/h\n",
      (s + k) * e / 60, e, (s + k) * c / 60, c, sf, s, cf, k }'
}

# Consumes the eval launchers' environment overrides: --max-model-len sets MAX_MODEL_LEN for the server, and the
# eval.sh overrides (--max-turns, --answer-turn-tools, --tool-view, --render-fallback, ...; dashes for eval.sh's
# underscores) land in EVAL_ARGS for the client. The rest land in REST_ARGS.
parse_eval_knobs() {
  local rest=()
  EVAL_ARGS=()
  MAX_MODEL_LEN=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --max-model-len)
        [[ "${2:-}" =~ ^[0-9]+$ ]] || die "--max-model-len takes a whole number"
        MAX_MODEL_LEN="$2"; shift 2 ;;
      --max-turns|--answer-turn-tools|--answer-retries|--keep-reasoning-across-turns|--reasoning-effort-research|\
      --reasoning-effort-answer|--fetch-page-chars|--search-snippet-chars|--job-board-jobs|--job-snippet-chars|\
      --max-observation-chars|--tool-view|--render-fallback)
        [[ $# -ge 2 && "$2" =~ ^[A-Za-z0-9]+$ ]] || die "$1 takes a value"
        EVAL_ARGS+=("--$(printf '%s' "${1#--}" | tr '-' '_')" "$2"); shift 2 ;;
      *) rest+=("$1"); shift ;;
    esac
  done
  REST_ARGS=(${rest[@]+"${rest[@]}"})
}

# Consumes --dry-run from the arguments; the rest land in REST_ARGS. Written for macOS's bash 3.2: no mapfile, and
# an array that can be empty expands as ${a[@]+"${a[@]}"} under `set -u`.
parse_common() {
  REST_ARGS=()
  local arg
  for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then DRY_RUN=1; else REST_ARGS+=("$arg"); fi
  done
  NS=()
  if [[ -n "$NAMESPACE" ]]; then NS=(--namespace "$NAMESPACE"); fi
}

run_name() {
  printf '%s-%s-%s' "$1" "$(date +%m%d-%H%M)" "$(LC_ALL=C tr -dc 'a-z0-9' </dev/urandom | head -c 4)"
}

# Appends `--secrets NAME` to SECRETS for each name set in the caller's environment; the CLI reads the value from
# there, so no value is ever on a command line. HF_TOKEN is always passed: the CLI falls back to the saved login token.
secret_flags() {
  SECRETS=(--secrets HF_TOKEN)
  local name
  for name in "$@"; do
    if [[ -n "${!name:-}" ]]; then SECRETS+=(--secrets "$name"); fi
  done
}

# Writes the checkout the jobs need to $STAGE: git's tracked and untracked-but-not-ignored files under halo/,
# scripts/, examples/ and jinja-templates/, plus pyproject.toml and task_set.env (ignored by .git/info/exclude),
# without any .env-style or secrets file, then scans it with gtm_bench's publish scan.
stage_checkout() {
  rm -rf "$STAGE"
  mkdir -p "$STAGE"
  local list="$STAGE.files"
  (
    cd "$REPO_ROOT"
    git ls-files -z --cached --others --exclude-standard -- halo scripts examples jinja-templates pyproject.toml \
      | tr '\0' '\n' \
      | grep -Ev '(^|/)(\.env(\..*)?|[^/]*\.env|\.secrets[^/]*|[^/]*\.pem|id_[a-z0-9]+|credentials[^/]*\.json)$' \
      | grep -Ev '(^|/)(__pycache__|\.venv|checkpoints)/' || true
    echo "examples/grpo/environmental/gtm-research/task_set.env"
  ) >"$list"
  while IFS= read -r path; do
    [[ -f "$REPO_ROOT/$path" ]] || continue
    local kib
    kib=$(du -k "$REPO_ROOT/$path" | cut -f1)
    if (( kib > MAX_STAGED_KIB )); then die "$path is ${kib} KiB, over MAX_STAGED_KIB; leave it out of the stage"; fi
    mkdir -p "$STAGE/$(dirname "$path")"
    cp -p "$REPO_ROOT/$path" "$STAGE/$path"
  done <"$list"
  rm -f "$list"
  echo "staged $(find "$STAGE" -type f | wc -l | tr -d ' ') files, $(du -sh "$STAGE" | cut -f1), in $STAGE"
  # The scan also looks for the values of key-like variables in this environment (HF_TOKEN, TAVILY_API_KEY, ...).
  (cd "$GTM_BENCH" && .venv/bin/python -m gtm_bench.publish scan "$STAGE") \
    || die "the secret scan flagged the staged checkout (findings above, values redacted); nothing was uploaded"
}

# Prints one command, quoted so it can be pasted.
show() {
  local quoted
  printf -v quoted '%q ' "$@"
  echo "  ${quoted% }"
}

# Submits a command built as `hf jobs run --detach --quiet ...` and prints its job id (the last 24-hex line).
submit() {
  local out
  out=$("$@") || return 1
  printf '%s\n' "$out" | grep -E '^[0-9a-f]{24}$' | tail -n 1
}

# Submits SERVER_CMD, then CLIENT_CMD; a failed client submission cancels the server.
launch_pair() {
  echo "hf jobs commands:"
  show "${SERVER_CMD[@]}"
  show "${CLIENT_CMD[@]}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "dry run: nothing staged, uploaded or submitted"
    return 0
  fi
  [[ -x "$HF" ]] || die "no hf CLI at $HF (set HF_CLI)"
  stage_checkout
  local server_id client_id
  server_id=$(submit "${SERVER_CMD[@]}") || die "the server job was not submitted"
  [[ -n "$server_id" ]] || die "could not read the server job id"
  echo "server job $server_id"
  client_id=$(submit "${CLIENT_CMD[@]}") || client_id=""
  # A flavor may not exist where the server's hardware runs, and a network group lives in one place. For the eval
  # client, which needs no particular hardware, try the next flavor before giving up.
  local fallback i
  for fallback in ${CLIENT_FALLBACK_FLAVORS:-}; do
    [[ -n "$client_id" ]] && break
    for ((i = 0; i < ${#CLIENT_CMD[@]}; i++)); do
      if [[ "${CLIENT_CMD[$i]}" == "--flavor" ]]; then CLIENT_CMD[$((i + 1))]="$fallback"; fi
    done
    echo "client flavor not accepted; trying $fallback" >&2
    client_id=$(submit "${CLIENT_CMD[@]}") || client_id=""
  done
  if [[ -z "$client_id" ]]; then
    echo "client job not submitted; cancelling the server" >&2
    "$HF" jobs cancel "$server_id" ${NS[@]+"${NS[@]}"} || true
    exit 1
  fi
  echo "client job $client_id"
  echo
  local ns_text="${NAMESPACE:+ --namespace $NAMESPACE}"
  echo "watch:   $HF jobs logs -f $client_id$ns_text    (server: $server_id)"
  echo "cancel:  $HF jobs cancel $client_id$ns_text && $HF jobs cancel $server_id$ns_text"
  echo "results: hf://buckets/$RUNS_BUCKET (README.md, Results)"
}

# Sets JOB_FLAGS to the flags both jobs of a pair share: the network group, the staged checkout, the runs bucket,
# NCCL's socket transport over IPv4 (the no-fabric recipe of docker-compose.vllm.yml), and a local model cache.
common_job_flags() {
  local group="$1" run="$2" timeout="$3"
  JOB_FLAGS=(
    --detach --quiet
    --timeout "$timeout"
    --scheduling-timeout "$SCHEDULING_TIMEOUT"
    --network-group "$group"
    --label project=gtm-research --label "run=$run"
    -v "$STAGE:$CHECKOUT_MOUNT:ro"
    -v "hf://buckets/$RUNS_BUCKET:/outputs"
    -e "GTM_CHECKOUT_MOUNT=$CHECKOUT_MOUNT"
    -e "GTM_RUN_NAME=$run"
    -e "GTM_RUNS_BUCKET=$RUNS_BUCKET"
    -e HF_HOME=/tmp/hf
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    -e CUDA_DEVICE_MAX_CONNECTIONS=1
    -e HALO_IN_CONTAINER=1
    -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_SOCKET_FAMILY=AF_INET
    -e NCCL_SOCKET_IFNAME=^lo,docker,veth -e NCCL_DEBUG=WARN
    ${NS[@]+"${NS[@]}"}
  )
}

# Builds and launches an eval: the server job (1 GPU, development routes off) and a client running eval.sh, on
# CLIENT_FLAVOR. EVAL_ARGS reach eval.sh and MAX_MODEL_LEN the server, when parse_eval_knobs set them.
#   eval_pair <kind> <timeout> <seed> <num_examples> <search_provider> <config>
eval_pair() {
  local kind="$1" timeout="$2" seed="$3" num_examples="$4" provider="$5" config="$6"
  case "$provider" in
    tavily|firecrawl|linkup|linkup_pause|linkup_rewind) ;;
    *) die "--search-provider must be tavily, firecrawl, linkup, linkup_pause or linkup_rewind, got $provider" ;;
  esac
  local run
  run=$(run_name "$kind")
  common_job_flags "$run" "$run" "$timeout"
  secret_flags
  local server_env=()
  if [[ -n "${MAX_MODEL_LEN:-}" ]]; then server_env=(-e "GTM_MAX_MODEL_LEN=$MAX_MODEL_LEN"); fi
  SERVER_CMD=("$HF" jobs run "${JOB_FLAGS[@]}" "${SECRETS[@]}" --name "$run-vllm" --flavor "$SERVER_FLAVOR"
    --network-alias vllm -e VLLM_SERVER_DEV_MODE=0 -e GTM_SERVERS=1 -e GTM_SERVER_MODE=eval
    ${server_env[@]+"${server_env[@]}"} "$VLLM_IMAGE" -- bash "$JOB_SCRIPTS/server.sh")
  secret_flags TAVILY_API_KEY LINKUP_PAUSE_API_KEY LINKUP_REWIND_API_KEY FIRECRAWL_API_KEY LINKUP_API_KEY
  # Only what GTM_CLIENT_FALLBACK_FLAVORS names, since another family than the server's cannot join its group.
  CLIENT_FALLBACK_FLAVORS="${GTM_CLIENT_FALLBACK_FLAVORS:-}"
  local client_env=(-e "GTM_FROZEN_BOARDS_REPO=$FROZEN_BOARDS_REPO")
  if [[ ${#EVAL_ARGS[@]} -gt 0 ]]; then client_env+=(-e "GTM_EVAL_ARGS=${EVAL_ARGS[*]}"); fi
  CLIENT_CMD=("$HF" jobs run "${JOB_FLAGS[@]}" "${SECRETS[@]}" --name "$run-client" --flavor "$CLIENT_FLAVOR"
    --network-alias client -v "hf://datasets/$FROZEN_BOARDS_REPO:/mnt/frozen-boards" "${client_env[@]}"
    "$TRAIN_IMAGE" -- bash "$JOB_SCRIPTS/eval_client.sh" "$seed" "$num_examples" "$provider" "$config")
  local key
  case "$provider" in
    tavily) key=TAVILY_API_KEY ;;
    firecrawl) key=FIRECRAWL_API_KEY ;;
    linkup) key=LINKUP_API_KEY ;;
    linkup_pause) key=LINKUP_PAUSE_API_KEY ;;
    linkup_rewind) key=LINKUP_REWIND_API_KEY ;;
  esac
  if [[ -z "${!key:-}" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "warning: $key is not set here; a real launch stops at this point" >&2
    else
      die "$key is not set in this shell, so every search the snapshot lacks would fail; export it (or source gtm_bench's .secrets) and launch again. Nothing was submitted."
    fi
  fi
  launch_pair
}

# Prints the variable holding the search key a training recipe's tools need: its search_provider's key when its
# tool_mode reaches the web, nothing for a replay-only recipe.
#   recipe_search_key <recipe path from the repo root>
recipe_search_key() {
  local python="$GTM_BENCH/.venv/bin/python"
  [[ -x "$python" ]] || python=python3
  "$python" - "$REPO_ROOT/$1" <<'PY'
import sys

import yaml

kwargs = yaml.safe_load(open(sys.argv[1], encoding="utf-8")).get("environment_kwargs") or {}
keys = {"tavily": "TAVILY_API_KEY", "firecrawl": "FIRECRAWL_API_KEY", "linkup": "LINKUP_API_KEY",
        "linkup_pause": "LINKUP_PAUSE_API_KEY", "linkup_rewind": "LINKUP_REWIND_API_KEY"}
if kwargs.get("tool_mode", "replay") != "replay":
    print(keys[kwargs.get("search_provider", "tavily")])
PY
}

# Builds and launches a training run: <gpus> rollout servers on one job (development routes and R3 on) and a trainer
# job with GTM_TRAINER_GPUS ranks (default <gpus>) on <trainer flavor>, which must have that many GPUs. A recipe whose tools reach the web (the shipped ones search Linkup Pause) gets its search key
# as a secret on the trainer job only; the launch stops before submitting anything when that key is not set here.
# INIT_ONLY=1 makes the trainer run only the weight-sync preflight (trainer.sh, GTM_INIT_ONLY), which needs no key.
#   train_pair <kind> <timeout> <recipe> <gpus> <trainer flavor> [trainer overrides...]
train_pair() {
  local kind="$1" timeout="$2" recipe="$3" gpus="$4" trainer_flavor="$5"
  shift 5
  local key
  key=$(recipe_search_key "$recipe") || die "could not read environment_kwargs from $recipe"
  local trainer_env=()
  if [[ "${INIT_ONLY:-0}" -eq 1 ]]; then key=""; trainer_env=(-e GTM_INIT_ONLY=1); fi
  if [[ -n "$key" ]]; then
    if [[ -z "${!key:-}" ]]; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "warning: $recipe searches the web and $key is not set here; a real launch stops at this point" >&2
      else
        die "$recipe searches the web and $key is not set in this shell; export it (or source gtm_bench's .secrets) and launch again. Nothing was submitted."
      fi
    fi
    echo "search key for the trainer: $key"
  fi
  local server_flavor="$SERVER_FLAVOR"
  if [[ "$gpus" -gt 1 ]]; then server_flavor="${SERVER_FLAVOR}x${gpus}"; fi
  # Each trainer rank drives its own rollout pool over every server the recipe lists, so the counts need not match.
  local trainer_gpus="${GTM_TRAINER_GPUS:-$gpus}"
  [[ "$trainer_gpus" =~ ^[1-9][0-9]*$ ]] || die "GTM_TRAINER_GPUS must be a whole number above 0, got $trainer_gpus"
  if [[ "$trainer_gpus" -gt 1 && "$trainer_flavor" != *x"$trainer_gpus" ]]; then
    die "$trainer_gpus trainer GPUs need a ${trainer_gpus}-GPU trainer flavor (e.g. GTM_TRAINER_FLAVOR=h200x$trainer_gpus), got $trainer_flavor"
  fi
  local run
  run=$(run_name "$kind")
  common_job_flags "$run" "$run" "$timeout"
  secret_flags
  SERVER_CMD=("$HF" jobs run "${JOB_FLAGS[@]}" "${SECRETS[@]}" --name "$run-vllm" --flavor "$server_flavor"
    --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 -e "GTM_SERVERS=$gpus" -e GTM_SERVER_MODE=train
    -e "GTM_MAX_MODEL_LEN=${GTM_MAX_MODEL_LEN:-65536}"
    "$VLLM_IMAGE" -- bash "$JOB_SCRIPTS/server.sh")
  if [[ -n "$key" ]]; then secret_flags "$key"; fi
  CLIENT_CMD=("$HF" jobs run "${JOB_FLAGS[@]}" "${SECRETS[@]}" --name "$run-trainer" --flavor "$trainer_flavor"
    --network-alias client ${trainer_env[@]+"${trainer_env[@]}"}
    "$TRAIN_IMAGE" -- bash "$JOB_SCRIPTS/trainer.sh" "$recipe" "$trainer_gpus" "$@")
  launch_pair
}
