"""gtm_sft_onebox.py's --resume-run: an SFT run starts only from another run's adapters (``init_adapter_from``), so
the launcher refuses an exact resume, and a plan without the flags stays the plan it was before they existed."""

import sys
from pathlib import Path

import pytest

from tests.common.repo import REPO_ROOT

pytest.importorskip("modal")
sys.path.insert(0, str(REPO_ROOT / "examples/grpo/environmental/gtm-research/modal"))
import gtm_grpo_onebox as box  # noqa: E402
import gtm_sft_onebox as sft  # noqa: E402

RL_RUN = "gtm-modal-ttfs-1210-2029-7b41"


def test_a_plan_without_the_flags_is_unchanged():
    plan = sft.build_plan(sft.DEFAULT_WALL_CAP_MIN, "--learning_rate=5e-6")
    assert set(plan) == {"run_name", "recipe", "overrides", "wall_cap_min"}
    assert plan["overrides"] == ["--learning_rate=5e-6"]


def test_a_warm_start_names_the_run_and_checkpoint():
    plan = sft.build_plan(sft.DEFAULT_WALL_CAP_MIN, "", RL_RUN, "checkpoint-150", warm_start=True)
    assert plan["resume"] == {"run": RL_RUN, "checkpoint": "checkpoint-150", "mode": "warm"}
    assert plan["overrides"] == []
    checkpoint = Path("/runs") / RL_RUN / "checkpoints/checkpoint-150"
    assert box.resume_overrides(plan["resume"], checkpoint) == [f"--init_adapter_from={checkpoint}"]


def test_the_newest_checkpoint_is_the_default():
    plan = sft.build_plan(sft.DEFAULT_WALL_CAP_MIN, "", RL_RUN, warm_start=True)
    assert plan["resume"]["checkpoint"] == ""


@pytest.mark.parametrize(
    ("run", "checkpoint", "warm_start", "extra", "message"),
    [
        (RL_RUN, "", False, "", "add --warm-start"),
        ("", "", True, "", "need --resume-run"),
        ("", "checkpoint-150", False, "", "need --resume-run"),
        (RL_RUN, "step-150", True, "", "takes checkpoint-N"),
        (RL_RUN, "", True, "--init_adapter_from=/elsewhere", "drop it from --extra"),
    ],
)
def test_refused_flag_combinations(run, checkpoint, warm_start, extra, message):
    with pytest.raises(SystemExit, match=message):
        sft.build_plan(sft.DEFAULT_WALL_CAP_MIN, extra, run, checkpoint, warm_start)
