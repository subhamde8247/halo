"""train_from_scratch.sh's --dry-run: stage 1 trains the ttfs recipe to step 150, stage 2 the mixed recipe for 45 steps
from stage 1's checkpoint-150 adapters, the optional stage 3 is off by default, a one-step run of all three stages
saves every step and warm-starts each stage from the last one's checkpoint-1, the server takes the Modal launcher's
flags, and a real run refuses to start without LINKUP_PAUSE_API_KEY."""

import os
import shlex
import subprocess

import pytest

from tests.common.repo import REPO_ROOT, load_script_module

SCRIPT = REPO_ROOT / "examples/grpo/environmental/gtm-research/train_from_scratch.sh"
TTFS = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml"
MIXED = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml"
DISCOVERY2 = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml"


def run_script(*args, env=None):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, check=False)


def dry_run_lines(out, *args):
    result = run_script("--dry-run", "--output-dir", str(out), *args, env={**os.environ, "VLLM_SERVE": "vllm serve"})
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def stage_lines(lines, name):
    start = lines.index(f"# stage {name}")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("# stage ")), len(lines))
    return lines[start:end]


def trainer_args(stage):
    (line,) = [line for line in stage if "torchrun" in line]
    return shlex.split(line.split(" 2>&1 | tee ")[0])


def test_the_two_stages_name_the_shipped_recipes_and_steps(tmp_path):
    lines = dry_run_lines(tmp_path)
    ttfs, mixed = stage_lines(lines, "ttfs"), stage_lines(lines, "mixed")
    assert lines.index("# stage ttfs") < lines.index("# stage mixed")
    assert any(TTFS in line for line in ttfs) and not any(MIXED in line for line in ttfs)
    assert any(MIXED in line for line in mixed) and not any(TTFS in line for line in mixed)
    first, second = trainer_args(ttfs), trainer_args(mixed)
    assert "--max_steps=150" in first and not any(a.startswith("--init_adapter_from=") for a in first)
    assert f"--init_adapter_from={tmp_path}/ttfs/checkpoints/checkpoint-150" in second
    assert "--max_steps=45" in second and "--max_steps=150" not in second
    for args in (first, second):
        assert "--nproc_per_node=4" in args and "--attn_implementation=flash_attention_4" in args
        assert "CUDA_VISIBLE_DEVICES=1,2,3,4" in args
        assert not any(a.startswith("--save_steps=") for a in args)
    # The trainer refuses a non-empty output dir, and the stage folder holds the config and logs.
    assert f"--output_dir={tmp_path}/ttfs/checkpoints" in first
    assert f"--output_dir={tmp_path}/mixed/checkpoints" in second
    # A fresh server for each stage, stopped after it.
    for stage in (ttfs, mixed):
        assert sum("setsid" in line for line in stage) == 1 and stage[-1].startswith("kill -TERM")
    assert "# stage discovery2" not in lines and not any(DISCOVERY2 in line for line in lines)


def test_a_one_step_run_of_three_stages_saves_every_step_and_chains_the_warm_starts(tmp_path):
    lines = dry_run_lines(tmp_path, "--stage1-steps", "1", "--stage2-steps", "1", "--stage3-steps", "1")
    stages = [stage_lines(lines, name) for name in ("ttfs", "mixed", "discovery2")]
    for stage, recipe in zip(stages, (TTFS, MIXED, DISCOVERY2), strict=True):
        assert any(recipe in line for line in stage)
        assert sum("setsid" in line for line in stage) == 1 and stage[-1].startswith("kill -TERM")
    first, second, third = (trainer_args(stage) for stage in stages)
    for args in (first, second, third):
        assert "--max_steps=1" in args and "--save_steps=1" in args
    assert not any(a.startswith("--init_adapter_from=") for a in first)
    assert f"--init_adapter_from={tmp_path}/ttfs/checkpoints/checkpoint-1" in second
    assert f"--init_adapter_from={tmp_path}/mixed/checkpoints/checkpoint-1" in third


def test_a_stage_longer_than_the_save_interval_keeps_the_recipes_saves(tmp_path):
    lines = dry_run_lines(tmp_path, "--stage1-steps", "7", "--stage2-steps", "5", "--stage3-steps", "4")
    first, second, third = (trainer_args(stage_lines(lines, n)) for n in ("ttfs", "mixed", "discovery2"))
    assert "--max_steps=7" in first and not any(a.startswith("--save_steps=") for a in first)
    assert "--max_steps=5" in second and not any(a.startswith("--save_steps=") for a in second)
    assert "--max_steps=4" in third and "--save_steps=4" in third
    assert f"--init_adapter_from={tmp_path}/mixed/checkpoints/checkpoint-5" in third


@pytest.mark.parametrize("args", [("--stage1-steps", "0"), ("--stage2-steps", "x"), ("--stage3-steps", "-1")])
def test_bad_step_counts_stop_before_anything_starts(tmp_path, args):
    result = run_script("--dry-run", "--output-dir", str(tmp_path / "out"), *args)
    assert result.returncode == 2 and not (tmp_path / "out").exists()


def test_the_server_takes_the_launchers_flags(tmp_path):
    pytest.importorskip("modal")
    box = load_script_module("examples/grpo/environmental/gtm-research/modal/gtm_grpo_onebox.py")
    (line,) = [line for line in stage_lines(dry_run_lines(tmp_path), "ttfs") if "setsid" in line]
    args = shlex.split(line.split("setsid ", 1)[1].split(" > ", 1)[0])
    assert "-u" in args and args[args.index("-u") + 1] == "LINKUP_PAUSE_API_KEY" and "CUDA_VISIBLE_DEVICES=0" in args
    served = args[args.index("serve") + 1 :]
    expected = box.server_command("unsloth/gpt-oss-20b-BF16", box.HTTP_PORT, box.DEFAULT_MAX_MODEL_LEN)[1:]
    template = expected.index("--chat-template") + 1
    assert served[template] == str(REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    assert served[:template] + served[template + 1 :] == expected[:template] + expected[template + 1 :]


def test_a_run_without_the_linkup_key_stops_before_anything_starts(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "LINKUP_PAUSE_API_KEY"}
    result = run_script("--output-dir", str(tmp_path / "out"), env=env)
    assert result.returncode == 2 and "LINKUP_PAUSE_API_KEY is not set" in result.stderr
    assert not (tmp_path / "out").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
