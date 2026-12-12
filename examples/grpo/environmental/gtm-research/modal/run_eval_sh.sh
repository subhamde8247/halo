#!/usr/bin/env bash
# Launches one eval_sh_onebox.py entrypoint on Modal after the same secret scan run.sh runs over the uploaded checkout.
#   bash run_eval_sh.sh <smoke|full> [--seeds 0,1,2] [--num-examples 10] [--adapter-run <run> --adapter-checkpoint checkpoint-N]
#                       [--extra "<more eval.sh flags>"] [--max-model-len 65536]
# GTM_BENCH is the gtm_bench checkout (default ../../../../../../halo-gtm); its .venv-modal holds the Modal client.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GTM_BENCH="${GTM_BENCH:-$(cd "$here/../../../../../../halo-gtm" && pwd)}"
PY="$GTM_BENCH/.venv-modal/bin/python"
kind="${1:?usage: run_eval_sh.sh <smoke|full> [flags]}"
shift
case "$kind" in smoke|full) ;; *) echo "kind must be smoke or full, got $kind" >&2; exit 2 ;; esac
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
(set -a; [ -f "$GTM_BENCH/.secrets" ] && source "$GTM_BENCH/.secrets"; set +a
 cd "$GTM_BENCH" && .venv/bin/python -W ignore -m gtm_bench.publish scan "$stage") \
  || { echo "the secret scan flagged the staged checkout; nothing was uploaded" >&2; exit 1; }
# run.sh's builder version, so the image hash matches the launcher's cached build.
export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
cd "$here" && exec "$PY" -m modal run "eval_sh_onebox.py::$kind" "$@"
