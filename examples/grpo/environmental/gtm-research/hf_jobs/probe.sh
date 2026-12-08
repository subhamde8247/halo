#!/usr/bin/env bash
# Network probe: two cpu-basic jobs in one network group check, the way Halo's weight sync connects, that a
# "trainer" reaches a "server" on its HTTP port over IPv4 and that the server dials the trainer back on the group port
# (51216) and on an ephemeral port (NCCL's socket transport), both at the IPv4 address Halo would advertise.
#   bash probe.sh [--dry-run]
# Cost: 2 x cpu-basic at $0.01/h, 10 min cap each: under $0.01. Uses python:3.12-slim, so no Halo image is pulled;
# only this folder is synced to the jobs-artifacts bucket. PROBE PASSED in the trainer's log clears the GPU jobs.
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
parse_common "$@"
[[ ${#REST_ARGS[@]} -eq 0 ]] || die "usage: $0 [--dry-run]"

run=$(run_name gtm-probe)
probe_flags=(
  --detach --quiet --flavor cpu-basic --timeout 10m --scheduling-timeout 10m
  --network-group "$run" --label project=gtm-research --label "run=$run"
  -v "$HF_JOBS_DIR:/probe:ro"
  ${NS[@]+"${NS[@]}"}
)
SERVER_CMD=("$HF" jobs run "${probe_flags[@]}" --name "$run-server" --network-alias server
  python:3.12-slim -- python3 /probe/job_tools.py probe-server)
CLIENT_CMD=("$HF" jobs run "${probe_flags[@]}" --name "$run-trainer" --network-alias trainer
  python:3.12-slim -- python3 /probe/job_tools.py probe-trainer)

echo "estimated cost: under \$0.01 (2 x cpu-basic, 10 min cap)"
echo "hf jobs commands:"
show "${SERVER_CMD[@]}"
show "${CLIENT_CMD[@]}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run: nothing uploaded or submitted"
  exit 0
fi
[[ -x "$HF" ]] || die "no hf CLI at $HF (set HF_CLI)"
server_id=$(submit "${SERVER_CMD[@]}") || die "the server probe was not submitted"
echo "server probe $server_id"
client_id=$(submit "${CLIENT_CMD[@]}") || { "$HF" jobs cancel "$server_id" ${NS[@]+"${NS[@]}"} || true; die "the trainer probe was not submitted"; }
echo "trainer probe $client_id; waiting for it"
"$HF" jobs wait "$client_id" ${NS[@]+"${NS[@]}"} || true
echo "--- trainer probe log"
"$HF" jobs logs "$client_id" ${NS[@]+"${NS[@]}"} || true
echo "--- server probe log"
"$HF" jobs logs "$server_id" ${NS[@]+"${NS[@]}"} || true
