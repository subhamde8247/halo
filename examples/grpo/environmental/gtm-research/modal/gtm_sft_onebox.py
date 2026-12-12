"""Teacher-trace LoRA SFT of gpt-oss-20b in one Modal container on one B300, saving where gtm_grpo_onebox.py's
--warm-start reads, so the GRPO main arm starts from the adapter.

    python gtm_sft_onebox.py --print-plan            # offline: image, GPU, command, output folder
    bash run_sft.sh                                  # secret scan of the stage, then modal run gtm_sft_onebox.py::sft
    bash run_sft.sh --resume-run <run> --resume-checkpoint checkpoint-N --warm-start   # SFT from <run>'s adapters
    bash run.sh main --resume-run <sft run> --warm-start   # afterwards: the GRPO main arm from the newest SFT save

The run is examples/sft/gptoss/gptoss-20b-gtm-research-teacher-lora.yaml under torchrun on one GPU, with FA4 (the
sinks stay live, as in the GRPO recipe). Checkpoints go to Volume halo-runs /runs/<run>/checkpoints/checkpoint-N, the
folder gtm_grpo_onebox.resume_checkpoint_dir reads; logs go there and to the runs bucket in RunLogs' layout.

One GPU is enough: the bf16 model is about 42 GB, the adapters and their optimizer state about 2 GB, and Liger's fused
loss never builds the logits of a long row. B300 because the rows run past 30k tokens with live sinks, which
on Hopper only eager or uncompiled flex attention carry, each holding the full score matrix, and because the image's
FA4 backward has no B200 kernel (gtm_grpo_onebox.GPUS).
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import gtm_grpo_onebox as box
import modal

RECIPE = "examples/sft/gptoss/gptoss-20b-gtm-research-teacher-lora.yaml"
# Fixed when the app is defined, so they come from the shell, as GTM_MODAL_GPUS does for the GRPO launcher.
GPUS = [g.strip() for g in os.environ.get("GTM_SFT_GPU", "B300").split(",") if g.strip()]
TIMEOUT_MIN = int(os.environ.get("GTM_SFT_TIMEOUT_MIN", "100"))
DEFAULT_WALL_CAP_MIN = 90
ADAPTER_FILE = "adapter_model.safetensors"

# The trainer image, the bucket uploader RunLogs runs and the checkout; SFT starts no vLLM server.
image = (
    modal.Image.from_registry(box.TRAINER_IMAGE)
    .entrypoint([])
    .run_commands(box.ENSURE_PYTHON, f"mkdir -p {box.LOCAL_ROOT}")
    .run_commands(
        f"python3 -m venv --without-pip {box.HF_SYNC_ENV}",
        f"uv pip install --python {box.HF_SYNC_ENV}/bin/python --no-cache '{box.HF_HUB_PIN}'",
    )
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": f"{box.DATA_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{box.DATA_ROOT}/hf/datasets",
            "TMPDIR": box.LOCAL_ROOT,
            "HALO_DATA_ROOT": box.DATA_ROOT,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_python_source("gtm_grpo_onebox")
    .add_local_dir(box.CHECKOUT, box.CHECKOUT_MOUNT, ignore=box.is_unstaged)
)

app = modal.App("halo-gtm-sft")
logger = box.logger

# The trainer image carries both; the machine running `modal run` needs nothing but Modal.
with image.imports():
    import yaml
    from huggingface_hub import snapshot_download


def sft_command(config: str, output_dir: str, overrides: list[str]) -> list[str]:
    return [
        "torchrun", "--nproc_per_node=1", "scripts/training/sft.py", config,
        f"--output_dir={output_dir}", "--report_to=none", box.BLACKWELL_ATTN, *overrides,
    ]  # fmt: skip


def finished_adapters(checkpoints: Path) -> list[str]:
    """The checkpoint-N folders whose save finished and that hold an adapter file, oldest first."""
    found = []
    for path in sorted(checkpoints.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])):
        if (path / box.TRAINER_STATE_FILE).is_file() and (path / ADAPTER_FILE).is_file():
            found.append(path.name)
    return found


@app.function(
    image=image,
    gpu=GPUS,
    cpu=16,
    memory=131072,
    volumes={box.DATA_ROOT: box.volume},
    secrets=[box.hf_secret],
    timeout=TIMEOUT_MIN * 60,
)
def train(plan: dict) -> int:
    """Run ``plan`` (build_plan's) on the container's one GPU. Returns the exit code; box.WALL_CAP_EXIT when the
    wall-clock cap stopped the run."""
    started = time.monotonic()
    deadline = started + plan["wall_cap_min"] * 60
    logs = box.RunLogs(plan["run_name"], servers=0)
    gpu_logger = trainer = None
    status, reason = 1, "did not start"
    try:
        box.stage_checkout()
        box.write_preflight(logs)
        gpus = box.visible_gpus()
        gpu_logger = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={box.GPU_QUERY}", "--format=csv", "-l", "1"],
            stdout=logs.path("gpu.csv").open("w"),
            start_new_session=True,
        )
        logs.start()
        config = yaml.safe_load((Path(box.CHECKOUT_COPY) / plan["recipe"]).read_text(encoding="utf-8"))
        logs.path("config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        env = {
            **os.environ,
            "PYTHONPATH": ":".join(filter(None, [box.CHECKOUT_COPY, os.environ.get("PYTHONPATH")])),
            "CUDA_VISIBLE_DEVICES": gpus[0],
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        checkpoints = logs.on_volume / "checkpoints"
        overrides = list(plan["overrides"])
        if resume := plan.get("resume"):
            checkpoint = box.resume_checkpoint_dir(resume)
            logger.info(f"warm start from {checkpoint}")
            overrides += box.resume_overrides(resume, checkpoint)
        cmd = sft_command(str(logs.path("config.yaml")), str(checkpoints), overrides)
        logger.info(f"trainer on GPU {gpus[0]}: {shlex.join(cmd)}")
        trainer = box.start(cmd, env, box.CHECKOUT_COPY, logs.path("train.log"), echo=True)
        status, reason = box.supervise(trainer, [], deadline)
        reason = f"trainer {reason}"
        saved = finished_adapters(checkpoints)
        if status == 0 and not saved:
            status, reason = 1, f"the trainer exited 0 and {checkpoints} holds no checkpoint-N with {ADAPTER_FILE}"
        logs.path("adapters.json").write_text(json.dumps({"checkpoints": saved}))
    except Exception as exc:
        status = box.WALL_CAP_EXIT if time.monotonic() > deadline else 1
        reason = f"{type(exc).__name__}: {exc}"
        logger.exception("run failed")
    finally:
        box.stop(trainer)
        box.stop(gpu_logger, grace_s=5)
        wall_min = (time.monotonic() - started) / 60
        logs.path("status.json").write_text(json.dumps({"exit": status, "reason": reason, "wall_min": wall_min}))
        logs.close()
        box.volume.commit()
        logger.info(f"{plan['run_name']}: exit {status} ({reason}) after {wall_min:.1f} min")
        logger.info(
            f"logs: hf://buckets/{box.RUNS_BUCKET}/runs/{plan['run_name']}; checkpoints: Volume halo-runs "
            f"/runs/{plan['run_name']}/checkpoints"
        )
    return status


@app.function(
    image=image,
    volumes={box.DATA_ROOT: box.volume},
    secrets=[box.hf_secret],
    cpu=8,
    memory=32768,
    timeout=60 * 60,
    env={"HF_HOME": f"{box.DATA_ROOT}/hf"},
)
def prefetch(recipe_text: str) -> None:
    """The recipe's model and datasets into the Volume's HF cache on CPU, so the GPU waits on neither."""
    config = yaml.safe_load(recipe_text)
    snapshot_download(config["model_name_or_path"], max_workers=16)
    for dataset in config.get("dataset") or []:
        snapshot_download(dataset.split(":", 1)[0].split("@", 1)[0], repo_type="dataset", max_workers=16)
    box.volume.commit()


# ---------------------------------------------------------------------------------------------------------------------
# On the launching machine


def parse_resume(run: str, checkpoint: str, warm_start: bool, extra: str) -> dict | None:
    """build_plan's ``resume``, as gtm_grpo_onebox.parse_resume reads the flags, for a warm start only: an exact
    resume would continue another run's step count, optimizer and data position, which an SFT run from an RL
    checkpoint has no use for."""
    if run and not warm_start:
        raise SystemExit("--resume-run on an SFT run loads only that run's adapters: add --warm-start")
    return box.parse_resume("sft", run, checkpoint, warm_start, extra)


def build_plan(
    wall_cap_min: int, extra: str, resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False
) -> dict:
    resume = parse_resume(resume_run, resume_checkpoint, warm_start, extra)
    overrides = []
    for item in shlex.split(extra):
        if not re.fullmatch(r"--[a-z0-9_.]+=\S+", item) or item.startswith(("--output_dir=", "--report_to=")):
            raise SystemExit(
                f"--extra takes trainer overrides as --key=value (not output_dir or report_to), got {item!r}"
            )
        overrides.append(item)
    if wall_cap_min + box.STOP_GRACE_MIN > TIMEOUT_MIN:
        raise SystemExit(
            f"--wall-cap-min {wall_cap_min} needs GTM_SFT_TIMEOUT_MIN >= {wall_cap_min + box.STOP_GRACE_MIN} "
            f"(now {TIMEOUT_MIN}), so the last log sync runs before Modal stops the container"
        )
    if any(box.gpu_count(option) != 1 for option in GPUS):
        raise SystemExit(f"GTM_SFT_GPU={','.join(GPUS)}: the run is one torchrun process on one GPU")
    plan = {"run_name": box.run_name("sft"), "recipe": RECIPE, "overrides": overrides, "wall_cap_min": wall_cap_min}
    # Only when set, so a plan without a warm start is the dict it was before the option existed.
    if resume is not None:
        plan["resume"] = resume
    return plan


def log_plan(plan: dict) -> None:
    output = f"{box.DATA_ROOT}/runs/{plan['run_name']}/checkpoints"
    warm = []
    if resume := plan.get("resume"):
        step = resume["checkpoint"] or "<newest finished checkpoint-N>"
        warm = [
            f"warm start: --init_adapter_from={box.DATA_ROOT}/runs/{resume['run']}/checkpoints/{step} (adapters "
            "only; step count, optimizer and schedule start fresh)"
        ]
    lines = [
        f"run {plan['run_name']}, recipe {plan['recipe']}",
        *warm,
        f"image: {box.TRAINER_IMAGE} + bucket uploader {box.HF_HUB_PIN} in {box.HF_SYNC_ENV}; no vLLM",
        f"GPU options in order (GTM_SFT_GPU): {GPUS}; Modal timeout {TIMEOUT_MIN} min (GTM_SFT_TIMEOUT_MIN); "
        f"wall-clock cap {plan['wall_cap_min']} min, then exit {box.WALL_CAP_EXIT}",
        f"secrets: {box.HF_SECRET} (HF_TOKEN: the private dataset, and the runs bucket upload)",
        f"checkout: {box.CHECKOUT} -> {box.CHECKOUT_MOUNT} -> copy at {box.CHECKOUT_COPY} ({box.staged_summary()})",
        f"  CUDA_VISIBLE_DEVICES=0 PYTHONPATH={box.CHECKOUT_COPY} "
        f"{shlex.join(sft_command('<run>/config.yaml', output, plan['overrides']))}",
        f"checkpoints: Volume halo-runs {output}/checkpoint-N; logs also at hf://buckets/{box.RUNS_BUCKET}/runs/"
        f"{plan['run_name']}/",
        f"then: bash run.sh main --resume-run {plan['run_name']} --warm-start   (newest finished checkpoint-N; "
        "--resume-checkpoint checkpoint-N picks another)",
    ]
    logger.info("\n".join(lines))


@app.local_entrypoint()
def sft(
    wall_cap_min: int = DEFAULT_WALL_CAP_MIN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False,
) -> None:  # fmt: skip
    """The teacher SFT recipe on one GPU; checkpoints where gtm_grpo_onebox.py --warm-start reads. ``resume_run`` with
    ``warm_start`` starts from that run's adapters (``resume_checkpoint``, else its newest finished checkpoint-N)."""
    plan = build_plan(wall_cap_min, extra, resume_run, resume_checkpoint, warm_start)
    log_plan(plan)
    if not skip_prefetch:
        prefetch.remote((box.CHECKOUT / plan["recipe"]).read_text(encoding="utf-8"))
    status = train.remote(plan)
    if status != 0:
        raise SystemExit(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print the SFT run's plan offline; launch with run_sft.sh.")
    parser.add_argument("--print-plan", action="store_true", required=True)
    parser.add_argument("--wall-cap-min", type=int, default=DEFAULT_WALL_CAP_MIN)
    parser.add_argument("--extra", default="", help="trainer overrides, as --extra on sft")
    parser.add_argument("--resume-run", default="", help="start from this run's adapters on the Volume")
    parser.add_argument("--resume-checkpoint", default="", help="checkpoint-N of --resume-run (default: newest)")
    parser.add_argument("--warm-start", action="store_true", help="load only --resume-run's adapters (required)")
    args = parser.parse_args()
    log_plan(build_plan(args.wall_cap_min, args.extra, args.resume_run, args.resume_checkpoint, args.warm_start))
    sys.exit(0)
