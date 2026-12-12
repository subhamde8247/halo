# Sourced by run.sh and run_eval_sh.sh after they set $here. Sets PY (the Modal client's python), owner_setup, and
# exports GTM_RUNS_BUCKET for the launcher.
# The owner's setup is a halo-gtm checkout at GTM_BENCH (default ../../../../../../halo-gtm): its .venv-modal holds
# the Modal client, gtm_bench.publish scans the staged checkout before an upload, and the log sync goes to the owner's
# HF bucket. Without that checkout the client is `python -m modal` from PATH (MODAL_PYTHON names another python), the
# scan is skipped, and the logs stay on the Volume unless GTM_RUNS_BUCKET names a bucket.
default_bench="$here/../../../../../../halo-gtm"
if [ -z "${GTM_BENCH:-}" ] && [ -d "$default_bench" ]; then
  GTM_BENCH="$(cd "$default_bench" && pwd)"
fi
if [ -n "${GTM_BENCH:-}" ] && [ -d "$GTM_BENCH" ]; then
  owner_setup=1
  PY="${MODAL_PYTHON:-$GTM_BENCH/.venv-modal/bin/python}"
  export GTM_RUNS_BUCKET="${GTM_RUNS_BUCKET-subham8247/gtm-research-runs}"
else
  owner_setup=0
  PY="${MODAL_PYTHON:-python}"
  export GTM_RUNS_BUCKET="${GTM_RUNS_BUCKET:-}"
fi

# gtm_bench's publish scan over the staged copy in $1; exits when it flags anything.
secret_scan() {
  (set -a; [ -f "$GTM_BENCH/.secrets" ] && source "$GTM_BENCH/.secrets"; set +a
   cd "$GTM_BENCH" && .venv/bin/python -W ignore -m gtm_bench.publish scan "$1") \
    || { echo "the secret scan flagged the staged checkout; nothing was uploaded" >&2; exit 1; }
}

skip_scan_notice() {
  echo "no halo-gtm checkout at GTM_BENCH: using $PY -m modal and skipping the gtm_bench secret scan" >&2
}
