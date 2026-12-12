"""The Modal launchers outside the owner's setup: run.sh, run_eval_sh.sh and run_train_from_scratch.sh fall back to `python -m modal`, skip the
halo-gtm secret scan and leave the HF bucket log sync off, while the owner's halo-gtm checkout keeps its client, scan
and bucket; secret and Volume names come from the shell, a missing secret names the keys it needs, and the ttfs kind's
default cap fits its 150-step schedule."""

import json
import os
import subprocess
import sys

import pytest

from tests.common.repo import REPO_ROOT, load_script_module

MODAL_DIR = REPO_ROOT / "examples/grpo/environmental/gtm-research/modal"
LAUNCHER = "examples/grpo/environmental/gtm-research/modal/gtm_grpo_onebox.py"
OWNER_BUCKET = "subham8247/gtm-research-runs"
# Records each call and the launcher settings it saw, and drains the staging heredoc.
STUB = """#!/usr/bin/env bash
echo "CALL $0 $*" >> "$STUB_LOG"
echo "BUCKET=${GTM_RUNS_BUCKET-unset} TIMEOUT=${GTM_MODAL_TIMEOUT_MIN-unset}" >> "$STUB_LOG"
cat > /dev/null
"""


def stub(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STUB)
    path.chmod(0o755)
    return path


def launch(script, args, tmp_path, **env):
    log = tmp_path / "calls.log"
    base = {k: v for k, v in os.environ.items() if k not in {"GTM_BENCH", "MODAL_PYTHON", "GTM_RUNS_BUCKET"}}
    base = {k: v for k, v in base.items() if not k.startswith("GTM_MODAL_")}
    result = subprocess.run(
        ["bash", str(MODAL_DIR / script), *args],
        env={**base, "STUB_LOG": str(log), **env},
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result, log.read_text().splitlines()


@pytest.mark.parametrize(
    ("script", "args", "entrypoint"),
    [
        ("run.sh", ["ttfs"], "gtm_grpo_onebox.py::ttfs"),
        ("run_eval_sh.sh", ["smoke"], "eval_sh_onebox.py::smoke"),
        ("run_train_from_scratch.sh", ["smoke"], "train_from_scratch_onebox.py::smoke"),
    ],
)
def test_a_clean_checkout_uses_python_m_modal_and_no_scan_or_bucket(tmp_path, script, args, entrypoint):
    client = stub(tmp_path / "bin/python")
    result, calls = launch(script, args, tmp_path, GTM_BENCH=str(tmp_path / "absent"), MODAL_PYTHON=str(client))
    assert "skipping the gtm_bench secret scan" in result.stderr
    assert calls[0] == f"CALL {client} -m modal run {entrypoint}" and len(calls) == 2
    assert calls[1].startswith("BUCKET= ")


def test_the_owner_checkout_keeps_its_client_scan_and_bucket(tmp_path):
    bench = tmp_path / "halo-gtm"
    client = stub(bench / ".venv-modal/bin/python")
    stub(bench / ".venv/bin/python")
    result, calls = launch("run.sh", ["ttfs"], tmp_path, GTM_BENCH=str(bench))
    assert "skipping" not in result.stderr
    made = [line for line in calls if line.startswith("CALL")]
    assert made[0].startswith(f"CALL {client} - ")
    assert made[1].startswith("CALL .venv/bin/python -W ignore -m gtm_bench.publish scan ")
    assert made[2] == f"CALL {client} -m modal run gtm_grpo_onebox.py::ttfs"
    assert calls[-1] == f"BUCKET={OWNER_BUCKET} TIMEOUT=610"


def test_the_owner_bucket_can_be_turned_off(tmp_path):
    bench = tmp_path / "halo-gtm"
    stub(bench / ".venv-modal/bin/python")
    stub(bench / ".venv/bin/python")
    _, calls = launch("run.sh", ["ttfs"], tmp_path, GTM_BENCH=str(bench), GTM_RUNS_BUCKET="")
    assert calls[-1].startswith("BUCKET= ")


def test_names_and_bucket_come_from_the_launching_shell():
    pytest.importorskip("modal")
    probe = (
        "import json, sys; from tests.common.repo import load_script_module; "
        f"box = load_script_module({LAUNCHER!r}); "
        "plan = box.build_plan('ttfs', 600, box.DEFAULT_MAX_MODEL_LEN, '', ''); "
        "print(json.dumps([box.VOLUME_NAME, box.HF_SECRET, box.SEARCH_SECRET, plan['runs_bucket'], "
        "box.logs_location(plan)]))"
    )
    env = {
        **os.environ,
        "GTM_MODAL_VOLUME": "org-runs",
        "GTM_MODAL_HF_SECRET": "org-hf",
        "GTM_MODAL_SEARCH_SECRET": "org-search",
        "GTM_RUNS_BUCKET": "",
    }
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=REPO_ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    volume, hf, search, bucket, where = json.loads(out.stdout.strip().splitlines()[-1])
    assert (volume, hf, search, bucket) == ("org-runs", "org-hf", "org-search", "")
    assert where.startswith("Volume org-runs /runs/gtm-modal-ttfs-") and "no HF bucket" in where


def test_a_missing_secret_names_the_keys_it_must_hold():
    pytest.importorskip("modal")
    box = load_script_module(LAUNCHER)
    assert "LINKUP_PAUSE_API_KEY" in box.missing_secret_message(box.SEARCH_SECRET)
    hf = box.missing_secret_message(box.HF_SECRET)
    assert "HF_TOKEN" in hf and "private" in hf and repr(box.HF_SECRET) in hf


def test_the_ttfs_default_cap_fits_the_whole_schedule():
    pytest.importorskip("modal")
    box = load_script_module(LAUNCHER)
    # The shipped stage 1 ran 150 steps in about 510 min.
    assert box.DEFAULT_CAPS["ttfs"] >= 510
    assert box.DEFAULT_CAPS["ttfs"] + box.STOP_GRACE_MIN <= box.KIND_TIMEOUT_MIN["ttfs"] <= box.MODAL_MAX_TIMEOUT_MIN


def test_the_train_from_scratch_smoke_runs_one_step_a_stage_into_the_volume():
    pytest.importorskip("modal")
    wrapper = load_script_module("examples/grpo/environmental/gtm-research/modal/train_from_scratch_onebox.py")
    plan = wrapper.build_plan("smoke")
    cmd = wrapper.script_command(plan)
    assert cmd[:2] == ["bash", "examples/grpo/environmental/gtm-research/train_from_scratch.sh"]
    for flag in ("--stage1-steps", "--stage2-steps", "--stage3-steps"):
        assert cmd[cmd.index(flag) + 1] == "1"
    assert cmd[cmd.index("--output-dir") + 1] == f"/mnt/halo/runs/{plan['run_name']}"
    assert wrapper.build_plan("full")["steps"] == [150, 45, 80]
    assert wrapper.build_plan("full", 0)["steps"] == [150, 45, 0]
    assert wrapper.DROPPED_KEYS.isdisjoint({"LINKUP_PAUSE_API_KEY", "HF_TOKEN"})
    assert "TAVILY_API_KEY" in wrapper.DROPPED_KEYS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
