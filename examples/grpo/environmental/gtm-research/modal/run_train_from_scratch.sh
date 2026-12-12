#!/usr/bin/env bash
# Launches one train_from_scratch_onebox.py entrypoint on Modal, after the secret scan run.sh runs in the owner's setup.
#   bash run_train_from_scratch.sh smoke                        # one step for each of the three stages, 75 min cap
#   bash run_train_from_scratch.sh full [--stage3-steps 80]     # the shipped retrain, three stages, 23 h cap
# GTM_BENCH, MODAL_PYTHON and GTM_RUNS_BUCKET: see modal_client.sh. A clean checkout needs only `pip install modal`.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=modal_client.sh
source "$here/modal_client.sh"
kind="${1:?usage: run_train_from_scratch.sh <smoke|full> [flags]}"
shift
case "$kind" in smoke|full) ;; *) echo "kind must be smoke or full, got $kind" >&2; exit 2 ;; esac
if [ "$owner_setup" = 1 ]; then
  stage="$(mktemp -d "${TMPDIR:-/tmp}/gtm-modal-stage.XXXXXX")"
  trap 'rm -rf "$stage"' EXIT
  (cd "$here" && "$PY" - "$stage" <<'PY'
import shutil
import sys
from pathlib import Path

import gtm_grpo_onebox as box

out = Path(sys.argv[1])
count = 0
for path in box.CHECKOUT.rglob("*"):
    rel = path.relative_to(box.CHECKOUT)
    if not path.is_file() or box.any_ignored(rel) or rel.as_posix() == box.TASK_SET_PATH:
        continue
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / rel)
    count += 1
sys.stdout.write(f"staged {count} files for the scan\n")
PY
  )
  secret_scan "$stage"
else
  skip_scan_notice
fi
# run.sh's builder version, so the image hash matches the launcher's cached build.
export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
cd "$here" && exec "$PY" -m modal run "train_from_scratch_onebox.py::$kind" "$@"
