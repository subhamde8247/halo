"""Checkpoint eval of a gtm_research GRPO run on the open-ended study tasks (halo-gtm data/proposed_open_ended_v1), one
GPU per checkpoint, nothing but Modal, HuggingFace and the Linkup Pause key.

    python open_ended_eval_modal.py --print-plan --run <run> --steps 0,25,50,100,150     # offline
    bash run_open_eval.sh --run <run> --steps 0 --limit 1                                 # smoke: base model, 1 task
    bash run_open_eval.sh --run <run> --steps 0,25,50,100,150                             # every checkpoint

For each step N, in its own container:
  1. the model: step 0 is the base (unsloth/gpt-oss-20b-BF16 from the Volume's HF cache); step N folds the adapter in
     Volume halo-runs /runs/<run>/checkpoints/checkpoint-N into the base with Halo's
     scripts/after_training/merge_peft_adapters.py --streaming (the run trains native expert LoRA, which vLLM cannot
     serve as an adapter; agent-docs/reference/checkpoints.md "LoRA adapters on vLLM", agent-docs/optimization/peft.md
     "Streaming merge"). A checkpoint that already holds merged weights (merge_expert_lora_on_save) is served as is.
  2. vLLM on GPU 0 with gtm_grpo_onebox.server_command: the rollout server's image and flags (harmony template, gpt-oss
     tool and reasoning parsers, max-model-len 65536), plus --served-model-name.
  3. gtm_bench.run from halo-gtm against http://127.0.0.1:8000/v1 with a dummy key, with the settings in EVAL_FLAGS for
     every checkpoint: Linkup Pause search, replay-or-live on a snapshot directory of its own on the Volume, the frozen
     boards from subham8247/gtm-research-frozen-boards, 15 research turns, fixed temperature and seed, concurrency 16,
     and the main recipe's tool view and context budgets. --samples 2 runs a second seed into a second folder.
  4. gtm_bench.open_ended score (layers 1 and 2, no judge), then traces, scores and status.json go to
     hf://buckets/subham8247/gtm-research-runs/runs/<run>/open_eval/step-N/ and Volume /runs/<run>/open_eval/step-N/.

gtm_bench.open_ended_compare in halo-gtm compares the downloaded step folders against step 0.
"""

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import gtm_grpo_onebox as box
import modal

# The gtm_bench checkout, as run.sh finds it; only the files GTM_BENCH_FILES matches are uploaded.
GTM_BENCH = (
    Path(os.environ.get("GTM_BENCH") or Path(__file__).resolve().parents[6] / "halo-gtm").resolve()
    if modal.is_local()
    else Path("/opt/halo-gtm-bench")
)
GTM_BENCH_MOUNT = "/opt/halo-gtm-bench"
GTM_BENCH_ENV = "/opt/gtm-bench-env"
# halo-gtm pyproject.toml's dependencies at the versions its .venv runs.
GTM_BENCH_PINS = (
    "openai==3.63.0",
    "httpx==0.29.0",
    "ddgs==9.16.1",
    "trafilatura==2.4.0",
    "pyyaml==6.0.4",
    "pypdf==7.2.0",
)
GTM_BENCH_FILES = re.compile(
    r"^(gtm_bench/[A-Za-z0-9_]+\.py|models\.yaml|pyproject\.toml|data/proposed_open_ended[^/]*/tasks_open_[a-z0-9]+\.csv)$"
)
DEFAULT_TASKS = "data/proposed_open_ended_v1/tasks_open_v1.csv"

BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
FROZEN_BOARDS_REPO = "subham8247/gtm-research-frozen-boards"
SERVED_NAME = "gtm-open-eval"
DUMMY_KEY_ENV = "GTM_OPEN_EVAL_KEY"  # vLLM runs without --api-key; the OpenAI client only needs some value
OPEN_EVAL_ROOT = f"{box.DATA_ROOT}/open_eval"
SNAPSHOT_DIR = f"{OPEN_EVAL_ROOT}/snapshot_linkup_pause"  # shared by every checkpoint of every run
TOOL_CACHE_DIR = f"{OPEN_EVAL_ROOT}/tool_cache"
MERGED_DIR = f"{box.LOCAL_ROOT}/merged"
# Fixed for every checkpoint. Research turns, concurrency and the provider are the plan's; the tool view, output cuts
# and budgets are the main recipe's environment_kwargs (gptoss-20b-gtm-research-lora-ep1-main-onebox.yaml), so the
# model sees tool output shaped as in training. Max tokens is its rollout_max_tokens.
EVAL_FLAGS = (
    "--tool-mode", "replay-or-live", "--snapshot-dir", SNAPSHOT_DIR, "--cache-dir", TOOL_CACHE_DIR,
    "--search-provider", "linkup_pause", "--no-render-fallback",
    "--tool-view", "v2", "--page-chars", "6000", "--search-snippet-chars", "400", "--jobs-per-page", "25",
    "--job-snippet-chars", "200", "--max-tool-calls-per-turn", "3", "--max-observation-chars", "12000",
    "--keep-tool-results", "16", "--context-budget-tokens", "42000", "--budget-wrap-up-frac", "0.85",
    "--max-output-tokens", "4096", "--answer-output-tokens", "4096", "--top-p", "1.0",
    "--wall-clock", "900", "--interleave-families",
    # A cold Volume read of the frozen boards ran past the 120 s tool-call timeout in the smoke run, turning its first
    # three search_job_board calls into timeouts; loading them before the first episode keeps step 0 and later steps
    # on the same tool results.
    "--wait-frozen-boards",
)  # fmt: skip
MAX_RESEARCH_TURNS = 15
CONCURRENCY = 16
DEFAULT_SEED = 1
DEFAULT_TEMPERATURE = 1.0  # the recipe's rollout_temperature, so step 0 samples as rollouts do
# One GPU per checkpoint. H100 (80 GB) holds the ~42 GB bf16 merged model plus KV cache for 16 sequences; a list is
# tried in order. Fixed when the app is defined, so it comes from the shell like GTM_MODAL_GPUS.
GPUS = [g.strip() for g in os.environ.get("GTM_EVAL_GPU", "H100").split(",") if g.strip()]
TIMEOUT_MIN = int(os.environ.get("GTM_EVAL_TIMEOUT_MIN", "120"))
MAX_CONTAINERS = int(os.environ.get("GTM_EVAL_MAX_CONTAINERS", "1"))
H100_USD_PER_HOUR = 3.95  # README.md's estimate rate
STEP = re.compile(r"\d+")


def gtm_bench_ignored(path: Path) -> bool:
    """Modal's ignore callable for the halo-gtm upload (``path`` relative to it): keep GTM_BENCH_FILES and the
    directories that lead to them."""
    rel = path.as_posix()
    keep_dir = rel in ("gtm_bench", "data") or re.fullmatch(r"data/proposed_open_ended[^/]*", rel)
    return not (keep_dir or GTM_BENCH_FILES.match(rel))


def staged_gtm_bench() -> list[Path]:
    return sorted(
        p.relative_to(GTM_BENCH)
        for p in GTM_BENCH.rglob("*")
        if p.is_file() and GTM_BENCH_FILES.match(p.relative_to(GTM_BENCH).as_posix())
    )


# gtm_grpo_onebox's image, step for step (so Modal reuses its layers), plus gtm_bench's own environment, then both
# checkouts. Nothing may follow an add_local_dir, so the onebox image object itself cannot be extended.
image = (
    modal.Image.from_registry(box.TRAINER_IMAGE)
    .entrypoint([])
    .run_commands(box.ENSURE_PYTHON, f"python3 -m venv --without-pip {box.VLLM_ENV}", f"mkdir -p {box.LOCAL_ROOT}")
    .dockerfile_commands(
        [
            f"COPY --from={box.VLLM_IMAGE} {box.VLLM_IMAGE_SITE} {box.VLLM_SITE}",
            f"COPY --from={box.VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={box.VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
            f"COPY --from={box.VLLM_IMAGE} /opt/gpt_oss_text_tool_parser.py /opt/gpt_oss_text_tool_parser.py",
            f"COPY --from={box.VLLM_IMAGE} /opt/gpt_oss_reasoning_parser.py /opt/gpt_oss_reasoning_parser.py",
        ]
    )
    .run_commands(
        box.VLLM_PYTHON,
        box.VLLM_SERVE,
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
    .run_commands(
        f"python3 -m venv --without-pip {GTM_BENCH_ENV}",
        f"uv pip install --python {GTM_BENCH_ENV}/bin/python --no-cache {' '.join(GTM_BENCH_PINS)}",
    )
    .add_local_python_source("gtm_grpo_onebox")
    .add_local_dir(box.CHECKOUT, box.CHECKOUT_MOUNT, ignore=box.is_unstaged)
    .add_local_dir(GTM_BENCH, GTM_BENCH_MOUNT, ignore=gtm_bench_ignored)
)

app = modal.App("halo-gtm-open-eval")
logger = box.logger

# The trainer image carries huggingface_hub; the machine running `modal run` needs nothing but Modal.
with image.imports():
    from huggingface_hub import snapshot_download


def gtm_bench_command(plan: dict, run_dir: str, seed: int) -> list[str]:
    cmd = [
        f"{GTM_BENCH_ENV}/bin/python", "-W", "ignore", "-m", "gtm_bench.run",
        "--model", SERVED_NAME, "--base-url", "http://127.0.0.1:8000/v1", "--api-key-env", DUMMY_KEY_ENV,
        "--tasks", plan["tasks"], "--run-dir", run_dir, "--seed", str(seed), "--temperature", str(plan["temperature"]),
        "--max-research-turns", str(MAX_RESEARCH_TURNS), "--concurrency", str(CONCURRENCY),
        "--frozen-boards", "<frozen boards snapshot>", *EVAL_FLAGS,
    ]  # fmt: skip
    return cmd + (["--limit", str(plan["limit"])] if plan["limit"] else [])


def merge_command(adapter_dir: str, output_dir: str) -> list[str]:
    return ["python3", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter_dir,
            "--output_dir", output_dir, "--streaming"]  # fmt: skip


def seeds(plan: dict) -> list[int]:
    return [plan["seed"] + i for i in range(plan["samples"])]


def step_paths(plan: dict, step: int) -> tuple[str, str]:
    """(checkpoint directory on the Volume, results folder name)."""
    return f"{box.DATA_ROOT}/runs/{plan['run']}/checkpoints/checkpoint-{step}", f"step-{step}"


# ---------------------------------------------------------------------------------------------------------------------
# Inside the container


def resolve_model(plan: dict, step: int, log: Path) -> tuple[str, str]:
    """(path vLLM serves, what it is). Step 0 is the base; else the merged checkpoint."""
    if step == 0:
        return snapshot_download(plan["base_model"]), f"base {plan['base_model']}"
    ckpt, _ = step_paths(plan, step)
    path = Path(ckpt)
    if not (path / box.TRAINER_STATE_FILE).exists():
        raise SystemExit(
            f"{ckpt} has no {box.TRAINER_STATE_FILE}: the save never finished, or the run or step is wrong"
        )
    if any(path.glob("model*.safetensors")) and not (path / "adapter_config.json").exists():
        return str(path), f"merged weights saved by the run at {ckpt}"
    out = f"{MERGED_DIR}/checkpoint-{step}"
    shutil.rmtree(out, ignore_errors=True)
    started = time.monotonic()
    env = {**os.environ, "PYTHONPATH": box.CHECKOUT_COPY}
    with log.open("ab") as fh:
        subprocess.run(
            merge_command(ckpt, out), cwd=box.CHECKOUT_COPY, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True
        )
    return out, f"{ckpt} merged with --streaming in {(time.monotonic() - started) / 60:.1f} min"


def metric(url: str, name: str) -> float:
    try:
        text = urllib.request.urlopen(f"{url}/metrics", timeout=10).read().decode()
    except OSError:
        return 0.0
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith(name) and not line.startswith("#")
    )


def upload(plan: dict, step_name: str, out: Path) -> str:
    """Copy ``out`` to the Volume and the runs bucket. Returns '' or the upload error."""
    vol = Path(f"{box.DATA_ROOT}/runs/{plan['run']}/open_eval/{step_name}")
    shutil.rmtree(vol, ignore_errors=True)
    shutil.copytree(out, vol)
    pairs = []
    for p in sorted(out.rglob("*")):
        if p.is_file():
            pairs += [str(p), f"runs/{plan['run']}/open_eval/{step_name}/{p.relative_to(out).as_posix()}"]
    cmd = [f"{box.HF_SYNC_ENV}/bin/python", "-c", box.BUCKET_UPLOAD, box.RUNS_BUCKET, *pairs]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return "" if result.returncode == 0 else result.stderr.strip()[-500:]


@app.function(
    image=image,
    gpu=GPUS,
    cpu=8,
    memory=65536,
    volumes={box.DATA_ROOT: box.volume},
    secrets=[box.hf_secret, box.search_secret],
    timeout=TIMEOUT_MIN * 60,
    max_containers=MAX_CONTAINERS,
)
def eval_step(plan: dict, step: int) -> dict:
    """One checkpoint: model, server, gtm_bench episodes, layers 1-2, upload. Returns status.json's contents."""
    started = time.monotonic()
    _, step_name = step_paths(plan, step)
    out = Path(f"{box.LOCAL_ROOT}/open_eval/{step_name}")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    status: dict = {"run": plan["run"], "step": step, "plan": plan, "exit": 1, "reason": "did not start"}
    server = None
    try:
        box.stage_checkout()
        frozen = snapshot_download(
            FROZEN_BOARDS_REPO, repo_type="dataset", allow_patterns=["*.json.gz"], max_workers=16
        )
        model, status["model"] = resolve_model(plan, step, out / "merge.log")
        url = f"http://127.0.0.1:{box.HTTP_PORT}"
        # The rollout server's environment: no search key and no HF token.
        env = {k: v for k, v in os.environ.items() if k not in box.SEARCH_KEYS.values() and k != "HF_TOKEN"}
        cmd = [
            *box.server_command(model, box.HTTP_PORT, box.DEFAULT_MAX_MODEL_LEN),
            "--served-model-name",
            SERVED_NAME,
        ]
        status["server_command"] = shlex.join(cmd)
        server = box.start(
            cmd, {**env, "CUDA_VISIBLE_DEVICES": "0"}, box.CHECKOUT_COPY, out / "server.log", echo=False
        )
        if why := box.wait_healthy(url, server, time.monotonic() + box.SERVER_WAIT_MIN * 60):
            raise RuntimeError(why)
        status["server_ready_min"] = round((time.monotonic() - started) / 60, 1)
        Path(SNAPSHOT_DIR).mkdir(parents=True, exist_ok=True)
        tokens0, eval_started = metric(url, "vllm:generation_tokens_total"), time.monotonic()
        bench_env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        bench_env |= {DUMMY_KEY_ENV: "EMPTY", "PYTHONPATH": GTM_BENCH_MOUNT}
        bench_env.pop("OPENROUTER_API_KEY", None)
        codes = []
        for seed in seeds(plan):
            cmd = [
                frozen if a == "<frozen boards snapshot>" else a
                for a in gtm_bench_command(plan, str(out / f"s{seed}"), seed)
            ]
            with (out / f"bench_s{seed}.log").open("ab") as fh:
                codes.append(
                    subprocess.run(
                        cmd, cwd=GTM_BENCH_MOUNT, env=bench_env, stdout=fh, stderr=subprocess.STDOUT
                    ).returncode
                )
        status["eval_min"] = round((time.monotonic() - eval_started) / 60, 1)
        status["generated_tokens"] = metric(url, "vllm:generation_tokens_total") - tokens0
        score = [f"{GTM_BENCH_ENV}/bin/python", "-W", "ignore", "-m", "gtm_bench.open_ended", "score", "--tasks",
                 plan["tasks"], *(str(out / f"s{s}") for s in seeds(plan))]  # fmt: skip
        with (out / "score.log").open("ab") as fh:
            codes.append(
                subprocess.run(
                    score, cwd=GTM_BENCH_MOUNT, env=bench_env, stdout=fh, stderr=subprocess.STDOUT
                ).returncode
            )
        status["exit"] = max(codes)
        status["reason"] = "ok" if status["exit"] == 0 else f"gtm_bench exit codes {codes}"
    except Exception as exc:  # noqa: BLE001 - status.json and the upload still record what happened
        status["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        box.stop(server)
        shutil.rmtree(MERGED_DIR, ignore_errors=True)
        status["wall_min"] = round((time.monotonic() - started) / 60, 1)
        (out / "status.json").write_text(json.dumps(status, indent=1))
        status["upload_error"] = upload(plan, step_name, out)
        box.volume.commit()
    logger.info(json.dumps({k: v for k, v in status.items() if k != "plan"}, indent=1))
    return status


# ---------------------------------------------------------------------------------------------------------------------
# On the launching machine


def build_plan(run: str, steps: str, tasks: str, samples: int, limit: int, seed: int, temperature: float) -> dict:
    if not box.RESUME_RUN_NAME.fullmatch(run or ""):
        raise SystemExit(f"--run {run!r} is not a run folder name under the Volume's /runs")
    step_list = [int(s) for s in steps.split(",") if s.strip()]
    if not step_list or any(not STEP.fullmatch(s.strip()) for s in steps.split(",") if s.strip()):
        raise SystemExit(f"--steps {steps!r}: comma-separated step numbers, 0 for the base model")
    if not GTM_BENCH_FILES.match(tasks) or not (GTM_BENCH / tasks).is_file():
        raise SystemExit(
            f"--tasks {tasks}: must be an existing data/proposed_open_ended*/tasks_open_*.csv in {GTM_BENCH}"
        )
    if samples not in (1, 2):
        raise SystemExit("--samples is 1 or 2")
    return {
        "run": run, "steps": sorted(set(step_list)), "tasks": tasks, "samples": samples, "limit": limit,
        "seed": seed, "temperature": temperature, "base_model": BASE_MODEL,
    }  # fmt: skip


def print_plan(plan: dict) -> None:
    with open(GTM_BENCH / plan["tasks"], newline="", encoding="utf-8") as fh:
        n_tasks = sum(1 for _ in csv.DictReader(fh))
    staged = staged_gtm_bench()
    limited = (
        f", the first {plan['limit']} (gtm_bench --limit takes file order: briefs first)" if plan["limit"] else ""
    )
    lines = [
        f"app halo-gtm-open-eval, function eval_step: GPU options {GPUS} (GTM_EVAL_GPU), cpu 8, 64 GiB, timeout "
        f"{TIMEOUT_MIN} min (GTM_EVAL_TIMEOUT_MIN), at most {MAX_CONTAINERS} container(s) at once (GTM_EVAL_MAX_CONTAINERS)",
        f"image: gtm_grpo_onebox's ({box.TRAINER_IMAGE} + {box.VLLM_IMAGE} pieces) + {GTM_BENCH_ENV} ({', '.join(GTM_BENCH_PINS)})",
        f"secrets: {box.HF_SECRET} (HF_TOKEN), {box.SEARCH_SECRET} (LINKUP_PAUSE_API_KEY used); no OpenRouter, Sumble or Claude key",
        f"halo-private checkout: {box.CHECKOUT} -> {box.CHECKOUT_MOUNT} ({box.staged_summary()})",
        f"halo-gtm: {GTM_BENCH} -> {GTM_BENCH_MOUNT} ({len(staged)} files: gtm_bench/*.py, models.yaml, pyproject.toml, "
        f"{', '.join(p.as_posix() for p in staged if p.suffix == '.csv')})",
        f"tasks {plan['tasks']} ({n_tasks} rows{limited}), "
        f"samples {plan['samples']} (seeds {seeds(plan)}), temperature {plan['temperature']}",
        f"frozen boards: {FROZEN_BOARDS_REPO} (HF cache on Volume halo-runs); web snapshot {SNAPSHOT_DIR}, tool cache {TOOL_CACHE_DIR}",
    ]
    for step in plan["steps"]:
        ckpt, name = step_paths(plan, step)
        lines.append(f"step {step}:")
        if step == 0:
            lines.append(f"  model: base {plan['base_model']} (no adapter)")
        else:
            lines.append(f"  model: {ckpt} (needs {box.TRAINER_STATE_FILE}); adapter-only save ->")
            lines.append(
                f"    cd {box.CHECKOUT_COPY} && PYTHONPATH={box.CHECKOUT_COPY} {shlex.join(merge_command(ckpt, f'{MERGED_DIR}/checkpoint-{step}'))}"
            )
        model = plan["base_model"] if step == 0 else f"{MERGED_DIR}/checkpoint-{step}"
        server = [
            *box.server_command(model, box.HTTP_PORT, box.DEFAULT_MAX_MODEL_LEN),
            "--served-model-name",
            SERVED_NAME,
        ]
        lines.append(f"  CUDA_VISIBLE_DEVICES=0 {shlex.join(server)}")
        for seed in seeds(plan):
            run_dir = f"{box.LOCAL_ROOT}/open_eval/{name}/s{seed}"
            lines.append(
                f"  cd {GTM_BENCH_MOUNT} && {DUMMY_KEY_ENV}=EMPTY {shlex.join(gtm_bench_command(plan, run_dir, seed))}"
            )
        lines.append(
            f"  {GTM_BENCH_ENV}/bin/python -m gtm_bench.open_ended score --tasks {plan['tasks']} <the run dirs>"
        )
        lines.append(
            f"  -> hf://buckets/{box.RUNS_BUCKET}/runs/{plan['run']}/open_eval/{name}/ and Volume /runs/{plan['run']}/open_eval/{name}/"
        )
    episodes = (plan["limit"] or n_tasks) * plan["samples"]
    lo, hi = (12, 18) if plan["limit"] else (25 + 15 * plan["samples"], 35 + 25 * plan["samples"])
    lines.append(
        f"estimate per checkpoint: {episodes} episodes, about {lo}-{hi} min on one H100, about "
        f"${lo / 60 * H100_USD_PER_HOUR:.2f}-${hi / 60 * H100_USD_PER_HOUR:.2f} GPU at ${H100_USD_PER_HOUR}/h, "
        "plus CPU and memory; Linkup Pause searches go live only on a snapshot miss"
    )
    logger.info("\n".join(lines))


@app.local_entrypoint()
def main(
    run: str,
    steps: str = "0,25,50,100,150",
    tasks: str = DEFAULT_TASKS,
    samples: int = 1,
    limit: int = 0,
    seed: int = DEFAULT_SEED,
    temperature: float = DEFAULT_TEMPERATURE,
) -> None:
    plan = build_plan(run, steps, tasks, samples, limit, seed, temperature)
    print_plan(plan)
    failed = []
    for status in eval_step.map([plan] * len(plan["steps"]), plan["steps"], return_exceptions=True):
        if isinstance(status, BaseException) or status.get("exit") != 0 or status.get("upload_error"):
            failed.append(
                status
                if isinstance(status, BaseException)
                else {k: status.get(k) for k in ("step", "reason", "upload_error")}
            )
    if failed:
        logger.error(f"failed steps: {failed}")
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Print the checkpoint eval plan offline; launch with run_open_eval.sh."
    )
    parser.add_argument("--print-plan", action="store_true", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--steps", default="0,25,50,100,150")
    parser.add_argument("--tasks", default=DEFAULT_TASKS)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    a = parser.parse_args()
    print_plan(build_plan(a.run, a.steps, a.tasks, a.samples, a.limit, a.seed, a.temperature))
    sys.exit(0)
