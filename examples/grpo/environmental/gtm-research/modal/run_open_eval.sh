#!/usr/bin/env bash
# Launches open_ended_eval_modal.py on Modal after scanning every file it uploads for secrets, as run.sh does: the
# halo-private checkout gtm_grpo_onebox stages and the halo-gtm files open_ended_eval_modal stages, copied to a temporary
# directory and scanned by gtm_bench's publish scan (--load-secrets reads halo-gtm's .secrets in process).
#   bash run_open_eval.sh --run <run> [--steps 0,25,50,100,150] [--tasks <csv>] [--samples 1|2] [--limit N] [--seed S]
# GTM_EVAL_GPU (default H100), GTM_EVAL_TIMEOUT_MIN (120) and GTM_EVAL_MAX_CONTAINERS (1) come from the shell.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GTM_BENCH="${GTM_BENCH:-$(cd "$here/../../../../../../halo-gtm" && pwd)}"
export GTM_BENCH
PY="$GTM_BENCH/.venv-modal/bin/python"
stage="$(mktemp -d "${TMPDIR:-/tmp}/gtm-open-eval-stage.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
(cd "$here" && "$PY" - "$stage" <<'PY'
import shutil
import sys
from pathlib import Path

import gtm_grpo_onebox as box
import open_ended_eval_modal as ev

out = Path(sys.argv[1])
count = 0
for path in box.CHECKOUT.rglob("*"):
    rel = path.relative_to(box.CHECKOUT)
    if not path.is_file() or box.any_ignored(rel) or rel.as_posix() == box.TASK_SET_PATH:
        continue
    (out / "halo-private" / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / "halo-private" / rel)
    count += 1
for rel in ev.staged_gtm_bench():
    (out / "halo-gtm" / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ev.GTM_BENCH / rel, out / "halo-gtm" / rel)
    count += 1
sys.stdout.write(f"staged {count} files for the scan\n")
PY
)
(cd "$GTM_BENCH" && .venv/bin/python -W ignore -m gtm_bench.publish scan --load-secrets "$stage") \
  || { echo "the secret scan flagged the staged files; nothing was uploaded" >&2; exit 1; }
export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
cd "$here" && exec "$PY" -m modal run open_ended_eval_modal.py::main "$@"
