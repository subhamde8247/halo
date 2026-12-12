#!/usr/bin/env bash
# Launches one gtm_grpo_onebox.py entrypoint on Modal after scanning the files it uploads for secrets, the way
# hf_jobs/common.sh scans its stage: gtm_bench's publish scan over a copy of the staged checkout.
#   bash run.sh <check|tests|init|smoke|overfit|overfit8|overfit8h|overfit8e|overfit1h|overfit8m|main|ttfs_eval|main_eval|ttfs|mixed|mixed_eval|discovery|discovery2|discovery_eval> [entrypoint flags...]
# GTM_BENCH is the gtm_bench checkout (default ../../../../../../halo-gtm); its .venv-modal holds the Modal client.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GTM_BENCH="${GTM_BENCH:-$(cd "$here/../../../../../../halo-gtm" && pwd)}"
PY="$GTM_BENCH/.venv-modal/bin/python"
kind="${1:?usage: run.sh <check|tests|init|smoke|overfit|overfit8|overfit8h|overfit8e|overfit1h|overfit8m|main|ttfs_eval|main_eval|ttfs|mixed|mixed_eval|discovery|discovery2|discovery_eval> [flags]}"
shift
stage="$(mktemp -d "${TMPDIR:-/tmp}/gtm-modal-stage.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
(cd "$here" && "$PY" - "$stage" "$kind" <<'PY'
import shutil
import sys
from pathlib import Path

import gtm_grpo_onebox as box

out = Path(sys.argv[1])
# The tests entrypoint uploads the whole checkout, so its scan covers that stage.
tests = sys.argv[2] == "tests"
count = 0
for path in box.CHECKOUT.rglob("*"):
    rel = path.relative_to(box.CHECKOUT)
    # task_set.env names the task set and holds no key; the scan skips it.
    if not path.is_file() or box.any_ignored(rel, tests=tests) or rel.as_posix() == box.TASK_SET_PATH:
        continue
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / rel)
    count += 1
sys.stdout.write(f"staged {count} files for the scan\n")
PY
)
(set -a; [ -f "$GTM_BENCH/.secrets" ] && source "$GTM_BENCH/.secrets"; set +a
 cd "$GTM_BENCH" && .venv/bin/python -W ignore -m gtm_bench.publish scan "$stage") \
  || { echo "the secret scan flagged the staged checkout; nothing was uploaded" >&2; exit 1; }
export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
# GPUs and Modal's timeout are fixed when gtm_grpo_onebox.py is imported, so the overfit layout (1 server + 2 trainer
# ranks) and its 240 min cap plus STOP_GRACE_MIN are set here; a value already in the shell wins.
if [ "$kind" = overfit ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:3}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-250}"
fi
# overfit8, overfit8h and overfit8e: 1 server + 4 trainer ranks (all 8 tasks x 8 samples a step), their 105 min cap
# plus STOP_GRACE_MIN; the launcher's KIND_GPUS names the same GPUs for --print-plan.
if [ "$kind" = overfit8 ] || [ "$kind" = overfit8h ] || [ "$kind" = overfit8e ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:5}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-115}"
fi
# overfit1h: overfit8e's layout (one task in 8 rows x 8 samples a step), its 40 min cap plus STOP_GRACE_MIN.
if [ "$kind" = overfit1h ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:5}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-50}"
fi
# overfit8m: overfit8e's layout on overfit8_main with 30 turns, its 90 min cap plus STOP_GRACE_MIN.
if [ "$kind" = overfit8m ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:5}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-100}"
fi
# tests: defines the CPU tests function and its image, which other kinds leave out.
if [ "$kind" = tests ]; then
  export GTM_MODAL_TESTS=1
fi
# main: overfit8e's layout on main_arm, 150 steps, its 600 min cap plus STOP_GRACE_MIN.
if [ "$kind" = main ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:5}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-610}"
fi
# ttfs_eval: 1 server + 1 trainer rank, the tt_fs_v3 eval at step 0 and no training step, its 90 min cap plus
# STOP_GRACE_MIN, and 64 CPU cores for the start of its 96 environment actors (16 for every other kind).
if [ "$kind" = ttfs_eval ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:2}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-100}"
  export GTM_MODAL_CPUS="${GTM_MODAL_CPUS:-64}"
fi
# main_eval: ttfs_eval's layout on the main_arm test split (411 episodes, about twice ttfs_eval's 198), its 120 min
# cap plus STOP_GRACE_MIN, and 64 CPU cores like ttfs_eval.
if [ "$kind" = main_eval ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:2}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-130}"
  export GTM_MODAL_CPUS="${GTM_MODAL_CPUS:-64}"
fi
# ttfs: the main arm's layout on tt_fs_v3, sized for stage 1 (--extra=--max_steps=20): its 100 min cap plus
# STOP_GRACE_MIN. Steps 20 to 50 need GTM_MODAL_TIMEOUT_MIN=150 with --wall-cap-min=140.
if [ "$kind" = ttfs ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:5}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-110}"
fi
# mixed: ttfs's layout on mixed_v1, 50 steps at 30 turns, about 300 s a step plus startup: its 280 min cap plus
# STOP_GRACE_MIN.
if [ "$kind" = mixed ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:5}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-290}"
fi
# mixed_eval: main_eval's layout on the mixed_v1 test split (507 episodes at 30 turns, three rounds), its 150 min cap
# plus STOP_GRACE_MIN, and 64 CPU cores like the other eval kinds.
if [ "$kind" = mixed_eval ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:2}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-160}"
  export GTM_MODAL_CPUS="${GTM_MODAL_CPUS:-64}"
fi
# discovery: mixed's layout on discovery_v1, 150 steps at 30 turns, about 300 s a step plus startup: its 780 min cap
# plus STOP_GRACE_MIN. discovery2 runs 100 of those steps under the same caps.
if [ "$kind" = discovery ] || [ "$kind" = discovery2 ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:5}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-790}"
fi
# discovery_eval: mixed_eval's layout on the discovery_v1 test split (223 tasks x 3 = 669 episodes, four rounds), its
# 200 min cap plus STOP_GRACE_MIN, and 64 CPU cores like the other eval kinds.
if [ "$kind" = discovery_eval ]; then
  export GTM_MODAL_GPUS="${GTM_MODAL_GPUS:-B300:2}"
  export GTM_MODAL_TIMEOUT_MIN="${GTM_MODAL_TIMEOUT_MIN:-210}"
  export GTM_MODAL_CPUS="${GTM_MODAL_CPUS:-64}"
fi
cd "$here" && exec "$PY" -m modal run "gtm_grpo_onebox.py::$kind" "$@"
