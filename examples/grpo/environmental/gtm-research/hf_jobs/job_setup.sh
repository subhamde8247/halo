# shellcheck shell=bash
# Sourced by server.sh, trainer.sh and eval_client.sh inside a job. The launcher mounts the staged checkout read-only
# at GTM_CHECKOUT_MOUNT; a writable copy goes to GTM_CHECKOUT so nothing in it fails on a read-only file system.
# The training image's own Halo 1.3.0 has no gtm_research, so on the trainer and eval client PYTHONPATH puts the copy
# first. server.sh sets GTM_CHECKOUT_ON_PYTHONPATH=0: in the vLLM image the copy's real `halo` package would shadow the
# image's /opt/nccl_compat pickle shim (halo.weight_sync.transport.nccl_library re-exporting vLLM's ncclUniqueId), so
# the server would unpickle the trainer's NCCL unique id as a second ncclUniqueId class and ncclCommInitRank would
# refuse it ("expected ncclUniqueId instance instead of ncclUniqueId").
set -euo pipefail

: "${GTM_CHECKOUT_MOUNT:?GTM_CHECKOUT_MOUNT is unset: start this through a launcher in this folder}"
GTM_CHECKOUT="${GTM_CHECKOUT:-/tmp/halo-gtm}"
mkdir -p "$GTM_CHECKOUT"
cp -a "$GTM_CHECKOUT_MOUNT/." "$GTM_CHECKOUT/"
export GTM_CHECKOUT
if [[ "${GTM_CHECKOUT_ON_PYTHONPATH:-1}" == 1 ]]; then
  export PYTHONPATH="$GTM_CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
fi
export GTM_TOOLS="$GTM_CHECKOUT/examples/grpo/environmental/gtm-research/hf_jobs/job_tools.py"

# eval.sh calls `python`; Halo's images may carry only `python3`.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p /tmp/halo-bin
  ln -sf "$(command -v python3)" /tmp/halo-bin/python
  export PATH="/tmp/halo-bin:$PATH"
fi

echo "job ${HF_JOB_ID:-?} on ${HF_JOB_FLAVOR:-?} (${HF_JOB_GPU_COUNT:-0} GPUs), run ${GTM_RUN_NAME:-?}, checkout at $GTM_CHECKOUT"
echo "PYTHONPATH=${PYTHONPATH:-}"
