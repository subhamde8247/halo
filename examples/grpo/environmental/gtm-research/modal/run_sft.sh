#!/usr/bin/env bash
# Launches gtm_sft_onebox.py::sft on Modal after scanning the files it uploads for secrets, as run.sh does: the
# halo-private checkout gtm_grpo_onebox stages, copied to a temporary directory and scanned by gtm_bench's publish scan.
#   bash run_sft.sh [--wall-cap-min N] [--extra "--key=value ..."] [--skip-prefetch]
#                   [--resume-run <run> [--resume-checkpoint checkpoint-N] --warm-start]
# --resume-run starts the SFT from that run's adapters (init_adapter_from) and needs --warm-start.
# GTM_SFT_GPU (default B300) and GTM_SFT_TIMEOUT_MIN (100) come from the shell.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GTM_BENCH="${GTM_BENCH:-$(cd "$here/../../../../../../halo-gtm" && pwd)}"
PY="$GTM_BENCH/.venv-modal/bin/python"
stage="$(mktemp -d "${TMPDIR:-/tmp}/gtm-sft-stage.XXXXXX")"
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
    # task_set.env names the task set and holds no key; the scan skips it.
    if not path.is_file() or box.any_ignored(rel) or rel.as_posix() == box.TASK_SET_PATH:
        continue
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / rel)
    count += 1
sys.stdout.write(f"staged {count} files for the scan\n")
PY
)
(cd "$GTM_BENCH" && .venv/bin/python -W ignore -m gtm_bench.publish scan --load-secrets "$stage") \
  || { echo "the secret scan flagged the staged checkout; nothing was uploaded" >&2; exit 1; }
export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
cd "$here" && exec "$PY" -m modal run gtm_sft_onebox.py::sft "$@"
