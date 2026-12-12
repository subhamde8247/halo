"""../train_from_scratch.sh on Modal: one container with gtm_grpo_onebox.py's image and 5 B300s runs the script itself,
with its output on the Volume. The script starts and stops its own vLLM server for each stage, as it would on a
5-GPU node.

    python train_from_scratch_onebox.py --print-plan smoke    # the plan, offline, no Modal login
    bash run_train_from_scratch.sh smoke                      # one optimizer step for each of the three stages
    bash run_train_from_scratch.sh full                       # the shipped retrain: 150 + 45 steps, no stage 3
    bash run_train_from_scratch.sh full --stage3-steps 100    # and stage 3, only if the write-up names it

smoke checks that the script trains: each stage's server comes up, one step trains and saves checkpoint-1, and the
next stage warm-starts from it. full is for organisers who want the retrain in one container; nothing here has run it.
Only LINKUP_PAUSE_API_KEY and HF_TOKEN reach the script: every other search or render key is dropped, so a run that
needed one fails instead of quietly using it.
Results: Volume halo-runs /runs/<run name>/ (the script's output dir: one folder a stage with config.yaml,
server.log, train.log and checkpoints/checkpoint-N; train_from_scratch.log; status.json).
"""

import argparse
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

import modal

# gtm_grpo_onebox.py holds the image, the Volume, the secrets and the process helpers; in the container this file is
# alone, and the checkout copy of that module is in the image.
_IN_IMAGE = Path("/opt/halo-gtm-src/examples/grpo/environmental/gtm-research/modal")
sys.path.insert(0, str(Path(__file__).resolve().parent if modal.is_local() else _IN_IMAGE))
import gtm_grpo_onebox as box  # noqa: E402

SCRIPT = "examples/grpo/environmental/gtm-research/train_from_scratch.sh"
GPU = "B300:5"
SMOKE_TIMEOUT_MIN = 75
# The two shipped stages took about 770 min; stage 3's 100 steps add several hours. Modal's limit is 24 h.
FULL_TIMEOUT_MIN = 23 * 60
# The script's own stop time before Modal's timeout, so status.json is written and the Volume committed.
STATUS_GRACE_MIN = 5
STAGES = ("ttfs", "mixed", "discovery2")
STEPS = {"smoke": (1, 1, 1), "full": (150, 45, 0)}
# The keys the script may see; the search secret also carries Tavily and Rewind keys, which this path must not need.
KEPT_KEYS = {"LINKUP_PAUSE_API_KEY", "HF_TOKEN"}
DROPPED_KEYS = {
    *box.SEARCH_KEYS.values(),
    "JINA_API_KEY",
    "FIRECRAWL_API_KEY",
    "LINKUP_API_KEY",
    "OPENROUTER_API_KEY",
    "WHITECIRCLE_API_KEY",
} - KEPT_KEYS
STEP_LINE = re.compile(r"\{.*'loss'")
STAGE_MINUTES = re.compile(r"^stage (\w+): server stopped; the stage took (\d+) min")

app = modal.App("halo-gtm-train-from-scratch-onebox")


def build_plan(kind: str, stage3_steps: int | None = None) -> dict:
    steps = list(STEPS[kind])
    if stage3_steps is not None:
        if stage3_steps < 0:
            raise SystemExit(f"--stage3-steps takes 0 or more, got {stage3_steps}")
        steps[2] = stage3_steps
    name = box.run_name(f"trainfs-{kind}")
    return {"kind": kind, "run_name": name, "steps": steps, "output_dir": f"{box.DATA_ROOT}/runs/{name}"}


def script_command(plan: dict) -> list[str]:
    s1, s2, s3 = plan["steps"]
    return [
        "bash", SCRIPT,
        "--stage1-steps", str(s1), "--stage2-steps", str(s2), "--stage3-steps", str(s3),
        "--output-dir", plan["output_dir"],
    ]  # fmt: skip


def log_plan(plan: dict) -> None:
    timeout = SMOKE_TIMEOUT_MIN if plan["kind"] == "smoke" else FULL_TIMEOUT_MIN
    lines = [
        f"run {plan['run_name']}: {GPU}, {timeout} min cap, image {box.TRAINER_IMAGE} + {box.VLLM_IMAGE} pieces",
        f"in {box.CHECKOUT_COPY}: {shlex.join(script_command(plan))}",
        f"keys passed to the script: {', '.join(sorted(KEPT_KEYS))}; dropped: {', '.join(sorted(DROPPED_KEYS))}",
        f"results: Volume {box.VOLUME_NAME} /runs/{plan['run_name']}/",
    ]
    box.logger.info("\n".join(lines))


def tail(path: Path, n: int) -> list[str]:
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]


def stage_report(out_dir: Path, name: str, minutes: dict[str, int]) -> dict | None:
    """What stage ``name`` left in ``out_dir``: its checkpoints and their files, its trainer's step log lines and
    last lines, and its server log's last lines; None when the stage never started."""
    stage = out_dir / name
    if not stage.is_dir():
        return None
    train_log = stage / "train.log"
    lines = train_log.read_text(encoding="utf-8", errors="replace").splitlines() if train_log.is_file() else []
    return {
        "minutes": minutes.get(name),
        "checkpoints": {
            ckpt.name: sorted(f"{f.name} {f.stat().st_size}" for f in ckpt.iterdir() if f.is_file())
            for ckpt in sorted(stage.glob("checkpoints/checkpoint-*"))
            if ckpt.is_dir()
        },
        "step_lines": [line for line in lines if STEP_LINE.search(line)][-5:],
        "train_log_tail": lines[-15:],
        "server_log_tail": tail(stage / "server.log", 5),
    }


def run_in_container(plan: dict, timeout_min: int) -> int:
    started = time.monotonic()
    deadline = started + (timeout_min - STATUS_GRACE_MIN) * 60
    out_dir = Path(plan["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "train_from_scratch.log"
    proc = None
    status: dict = {"exit": 1, "reason": "did not start"}
    try:
        box.stage_checkout()
        if not os.environ.get("LINKUP_PAUSE_API_KEY"):
            raise RuntimeError(f"LINKUP_PAUSE_API_KEY is not in the {box.SEARCH_SECRET} secret")
        env = {k: v for k, v in os.environ.items() if k not in DROPPED_KEYS}
        cmd = script_command(plan)
        box.logger.info(f"in {box.CHECKOUT_COPY}: {shlex.join(cmd)}")
        proc = box.start(cmd, env, box.CHECKOUT_COPY, log, echo=True)
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(10)
        if proc.poll() is None:
            box.stop(proc)
            status = {"exit": box.WALL_CAP_EXIT, "reason": f"stopped {STATUS_GRACE_MIN} min before the timeout"}
        else:
            status = {"exit": proc.returncode, "reason": f"the script exited with {proc.returncode}"}
    except Exception as exc:
        status = {"exit": 1, "reason": f"{type(exc).__name__}: {exc}"}
        box.logger.exception("run failed")
    finally:
        box.stop(proc)
        status["wall_min"] = round((time.monotonic() - started) / 60, 1)
        status["steps"] = plan["steps"]
        minutes = {m.group(1): int(m.group(2)) for line in tail(log, 100_000) if (m := STAGE_MINUTES.match(line))}
        status["stages"] = {name: stage_report(out_dir, name, minutes) for name in STAGES}
        status["script_log_tail"] = tail(log, 10)
        (out_dir / "status.json").write_text(json.dumps(status, indent=2))
        box.volume.commit()
        box.logger.info(json.dumps(status, indent=2))
        box.logger.info(
            f"{plan['run_name']}: exit {status['exit']}; results in Volume {box.VOLUME_NAME} /runs/{plan['run_name']}/"
        )
    return int(status["exit"])


_FUNCTION = {
    "image": box.image,
    "gpu": GPU,
    "cpu": 16,
    "memory": 131072,
    "volumes": {box.DATA_ROOT: box.volume},
    "secrets": [box.hf_secret, box.search_secret],
}


@app.function(timeout=SMOKE_TIMEOUT_MIN * 60, **_FUNCTION)
def run_smoke(plan: dict) -> int:
    return run_in_container(plan, SMOKE_TIMEOUT_MIN)


@app.function(timeout=FULL_TIMEOUT_MIN * 60, **_FUNCTION)
def run_full(plan: dict) -> int:
    return run_in_container(plan, FULL_TIMEOUT_MIN)


@app.local_entrypoint()
def smoke() -> None:
    plan = build_plan("smoke")
    log_plan(plan)
    box.require_secrets([box.HF_SECRET, box.SEARCH_SECRET])
    if code := run_smoke.remote(plan):
        raise SystemExit(code)


@app.local_entrypoint()
def full(stage3_steps: int = 0) -> None:
    plan = build_plan("full", stage3_steps)
    log_plan(plan)
    box.require_secrets([box.HF_SECRET, box.SEARCH_SECRET])
    if code := run_full.remote(plan):
        raise SystemExit(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print a run's plan offline; launch with run_train_from_scratch.sh.")
    parser.add_argument("--print-plan", choices=tuple(STEPS), required=True)
    parser.add_argument("--stage3-steps", type=int, default=None)
    a = parser.parse_args()
    log_plan(build_plan(a.print_plan, a.stage3_steps))
