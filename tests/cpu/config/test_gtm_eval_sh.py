"""eval.sh's dataset arguments: discovery_v1 (the default) and fresh_v1 read the published dataset with the function
filter column, --tasks_file scores a generated parquet or CSV as eval_env.py's local data file under the same recipe
and context fields, and a bad pairing or path stops before any Python runs. A stub `python` on PATH records each call,
so nothing reaches a server or the network."""

import os
import subprocess

import pytest

from tests.common.repo import REPO_ROOT

EVAL_SH = REPO_ROOT / "examples/grpo/environmental/gtm-research/eval.sh"
DATASET = "subham8247/gtm-research-rl"
RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-discovery-eval-onebox.yaml"
# One line per argument, a CALL line before each call; drains eval.sh's scoring heredoc.
STUB = """#!/usr/bin/env bash
echo CALL >> "$STUB_LOG"
printf '%s\\n' "$@" >> "$STUB_LOG"
cat > /dev/null
"""


def run_eval(tmp_path, *args, cwd=None):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "python").write_text(STUB)
    (bin_dir / "python").chmod(0o755)
    log = tmp_path / "calls.log"
    log.unlink(missing_ok=True)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_LOG": str(log),
        "HALO_DATA_ROOT": str(tmp_path / "data"),
    }
    result = subprocess.run(
        ["bash", str(EVAL_SH), "--model", "m", "--seed", "0", *args],
        env=env,
        cwd=cwd or tmp_path,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    calls = log.read_text().split("CALL\n")[1:] if log.exists() else []
    return result, [call.splitlines() for call in calls]


def eval_args(tmp_path, *args, cwd=None):
    result, calls = run_eval(tmp_path, *args, cwd=cwd)
    assert result.returncode == 0, result.stderr
    (argv,) = [call for call in calls if call[:1] == ["scripts/environments/inference/eval_env.py"]]
    return argv


def value(argv, flag):
    return argv[argv.index(flag) + 1]


def context_fields(argv):
    start = argv.index("--context_fields") + 1
    end = next(i for i in range(start, len(argv)) if argv[i].startswith("--"))
    return argv[start:end]


def test_the_default_reads_discovery_v1_with_the_function_filter_column(tmp_path):
    argv = eval_args(tmp_path)
    i = argv.index("--dataset")
    assert argv[i : i + 6] == ["--dataset", DATASET, "--config", "discovery_v1", "--split", "test"]
    assert value(argv, "--training_config") == RECIPE
    assert context_fields(argv) == [
        "family",
        "task_id",
        "grading_rule",
        "answer_format_block",
        "job_board_function_filter",
    ]
    assert value(argv, "--output_path").endswith("/m__discovery_v1__linkup_pause__seed0.json")


def test_fresh_v1_reads_the_published_pool_like_discovery_v1(tmp_path):
    default, fresh = eval_args(tmp_path), eval_args(tmp_path, "--config", "fresh_v1")
    assert value(fresh, "--dataset") == DATASET and value(fresh, "--config") == "fresh_v1"
    assert context_fields(fresh) == context_fields(default)
    assert value(fresh, "--env_kwargs") == value(default, "--env_kwargs")


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_a_tasks_file_is_the_dataset_with_the_same_recipe_and_context(tmp_path, suffix):
    tasks = tmp_path / "work" / f"generated{suffix}"
    tasks.parent.mkdir()
    tasks.write_bytes(b"rows")
    default = eval_args(tmp_path)
    argv = eval_args(tmp_path, "--tasks_file", f"generated{suffix}", cwd=tasks.parent)
    assert value(argv, "--dataset") == str(tasks.resolve())
    assert "--config" not in argv and value(argv, "--split") == "test"
    assert value(argv, "--training_config") == RECIPE
    assert context_fields(argv) == context_fields(default)
    assert value(argv, "--env_kwargs") == value(default, "--env_kwargs")
    assert value(argv, "--output_path").endswith("/m__tasks-generated__linkup_pause__seed0.json")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--config", "fresh_v2"], "--config must be discovery_v1, fresh_v1"),
        (["--tasks_file", "absent.parquet"], "no such non-empty file"),
        (["--tasks_file", "rows.json"], "takes a .parquet or .csv file"),
        (["--tasks_file", "rows.parquet", "--config", "discovery_v1"], "exclusive"),
        (["--tasks_file", "rows.parquet", "--no_frozen_boards"], "needs the frozen job boards"),
    ],
)
def test_a_bad_dataset_choice_stops_before_python(tmp_path, args, message):
    (tmp_path / "rows.parquet").write_bytes(b"rows")
    (tmp_path / "rows.json").write_text("{}")
    result, calls = run_eval(tmp_path, *args)
    assert result.returncode == 2 and message in result.stderr
    assert calls == []
