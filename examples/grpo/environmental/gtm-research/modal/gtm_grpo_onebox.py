"""gtm_research environmental GRPO for gpt-oss-20b in one Modal container on Blackwell: vLLM on the first GPU(s), the
trainer on the rest, weight sync over NCCL on localhost.

    python gtm_grpo_onebox.py --print-plan smoke                  # the plan, offline, no Modal login needed
    modal run gtm_grpo_onebox.py::check                           # CPU: build the image, import and pin checks
    modal run gtm_grpo_onebox.py::tests                           # CPU: pytest on the tests macOS cannot run
    modal run gtm_grpo_onebox.py::init                            # GPUs: weight-sync preflight only
    modal run gtm_grpo_onebox.py::smoke                           # GPUs: 5 steps, save at 5, no eval
    GTM_MODAL_GPUS=B300:3 GTM_MODAL_TIMEOUT_MIN=250 modal run gtm_grpo_onebox.py::overfit   # overfit32_v2, 1 server
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 modal run gtm_grpo_onebox.py::overfit8  # all 8 tasks every step
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 modal run gtm_grpo_onebox.py::overfit8h # 8 hiring tasks, near gate
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 modal run gtm_grpo_onebox.py::overfit8e # overfit8, evidence credit
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=50 modal run gtm_grpo_onebox.py::overfit1h  # 1 hiring task x 8 rows
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=100 modal run gtm_grpo_onebox.py::overfit8m # overfit8_main, 30 turns
    modal run gtm_grpo_onebox.py::overfit8m --resume-run <run>               # continue <run> at its newest checkpoint
    modal run gtm_grpo_onebox.py::overfit8m --resume-run <run> --warm-start  # a new run from <run>'s adapters only
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=610 modal run gtm_grpo_onebox.py::main     # main arm, 150 steps, 20 turns
    GTM_MODAL_GPUS=B300:2 GTM_MODAL_TIMEOUT_MIN=100 modal run gtm_grpo_onebox.py::ttfs_eval  # tt_fs_v3 eval x 3, no step
    GTM_MODAL_GPUS=B300:2 GTM_MODAL_TIMEOUT_MIN=130 modal run gtm_grpo_onebox.py::main_eval  # main_arm eval x 3, no step
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=110 modal run gtm_grpo_onebox.py::ttfs --extra=--max_steps=20  # stage 1
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=290 modal run gtm_grpo_onebox.py::mixed     # mixed_v1, 50 steps, 30 turns
    GTM_MODAL_GPUS=B300:2 GTM_MODAL_TIMEOUT_MIN=160 modal run gtm_grpo_onebox.py::mixed_eval  # mixed_v1 eval x 3
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=790 modal run gtm_grpo_onebox.py::discovery  # discovery_v1, 150 steps
    GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=790 modal run gtm_grpo_onebox.py::discovery2  # discovery_v1, 100 steps
    GTM_MODAL_GPUS=B300:2 GTM_MODAL_TIMEOUT_MIN=210 modal run gtm_grpo_onebox.py::discovery_eval  # discovery_v1 eval x 3
    modal run gtm_grpo_onebox.py::ttfs_eval --env-set clean_replayed_reasoning=true  # recipe env kwargs, patched

The image is the PR #447 recipe of human-docs/modal.md ("Online and environmental GRPO"): Halo's Blackwell trainer
image plus the vLLM image's packages in /opt/vllm-env and its patches, shim and gpt-oss parsers under /opt, started
through `vllm-serve` with the vLLM image's own environment. The rollout server flags are hf_jobs/server.sh's and the
trainer's run is hf_jobs/trainer.sh's, so logs land in the runs bucket in the layout HF runs use. README.md has the
prerequisites and what is untested.
"""

import argparse
import ast
import csv
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import modal

HALO_TAG = "1.3.0"
TRAINER_IMAGE = f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_TAG}"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_TAG}"
VLLM_ENV = "/opt/vllm-env"
VLLM_SITE = f"{VLLM_ENV}/lib/python3.12/site-packages"
# The vLLM image installs vLLM into the system interpreter's dist-packages (Dockerfile.vllm's VLLM_NCCL_SO_PATH).
VLLM_IMAGE_SITE = "/usr/local/lib/python3.12/dist-packages"
# Its own environment (Dockerfile.vllm ENV lines), which `vllm-python` restores for every vLLM process.
VLLM_PROCESS_ENV = {
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "PYTHONSAFEPATH": "1",
    "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
}
# The bucket uploader lives in its own environment: the trainer image's huggingface_hub predates bucket uploads.
HF_SYNC_ENV = "/opt/hf-sync"
HF_HUB_PIN = "huggingface_hub==2.6.0"

# Modal secret names, as gtm_research_modal.py and README.md name them.
HF_SECRET = "huggingface"  # HF_TOKEN, with write access to RUNS_BUCKET
SEARCH_SECRET = "gtm-search"  # LINKUP_PAUSE_API_KEY (the recipes' provider), TAVILY_API_KEY, LINKUP_REWIND_API_KEY
SEARCH_KEYS = {
    "tavily": "TAVILY_API_KEY",
    "firecrawl": "FIRECRAWL_API_KEY",
    "linkup": "LINKUP_API_KEY",
    "linkup_pause": "LINKUP_PAUSE_API_KEY",
    "linkup_rewind": "LINKUP_REWIND_API_KEY",
}
RUNS_BUCKET = "subham8247/gtm-research-runs"
# GTM_MODAL_WHITECIRCLE=1 attaches this secret (WHITECIRCLE_API_KEY) to the trainer, for a recipe with a whitecircle
# reward term. Off by default, so launches without the secret in the Modal workspace are unchanged.
WHITECIRCLE_SECRET = "whitecircle"
WHITECIRCLE_KEY = "WHITECIRCLE_API_KEY"
WHITECIRCLE = os.environ.get("GTM_MODAL_WHITECIRCLE") == "1"
TESTS = os.environ.get("GTM_MODAL_TESTS") == "1"

# A Modal function's GPUs and timeout are fixed when the app is defined, before any CLI argument is parsed, so they
# come from the environment of the `modal run` shell. Modal tries each GPU option in order.
# B300 only: on a B200 the image's FlashAttention-4 backward has no kernel (cudaErrorNoKernelImageForDevice), so
# training stops at the first backward; the forward, vLLM and weight sync do run there.
GPUS = [g.strip() for g in os.environ.get("GTM_MODAL_GPUS", "B300:2").split(",") if g.strip()]
TIMEOUT_MIN = int(os.environ.get("GTM_MODAL_TIMEOUT_MIN", "240"))
# The training container's CPU cores, fixed at import the same way. Ray starts the environment actors on these cores,
# each importing Halo and building its environment, so their start is CPU-bound: run.sh gives the eval kinds more.
CPUS = int(os.environ.get("GTM_MODAL_CPUS", "16"))
# Modal's hard limit on a function's timeout.
MODAL_MAX_TIMEOUT_MIN = 24 * 60
# Minutes between the wall-clock cap and Modal's timeout, for stopping the processes and the last log sync.
STOP_GRACE_MIN = 10

CHECKOUT_MOUNT = "/opt/halo-gtm-src"
# Inside a container this file is not in the checkout, which is mounted at CHECKOUT_MOUNT instead.
CHECKOUT = Path(__file__).resolve().parents[5] if modal.is_local() else Path(CHECKOUT_MOUNT)
# A writable copy, as hf_jobs/job_setup.sh makes; the trainer puts it first on PYTHONPATH, the server never does.
CHECKOUT_COPY = "/tmp/halo-gtm"
TASK_SET_PATH = "examples/grpo/environmental/gtm-research/task_set.env"
STAGED_TOP = {"halo", "scripts", "examples", "jinja-templates", "pyproject.toml"}
# hf_jobs/common.sh's stage filter: no .env-style, secrets, key or credentials file, no caches or checkpoints.
UNSTAGED_NAME = re.compile(
    r"^(\.env(\..*)?|[^/]*\.env|\.secrets[^/]*|[^/]*\.pem|id_[a-z0-9]+|credentials[^/]*\.json)$"
)
UNSTAGED_DIRS = {"__pycache__", ".venv", "checkpoints", ".git"}
# A staged file over this many bytes stops the launch; the code and configs the run needs are far smaller.
MAX_STAGED_BYTES = 2 * 1024 * 1024
TESTS_UNSTAGED_TOP = {".git", ".claude", ".agents", ".pytest_cache", ".ruff_cache", ".venv", "checkpoints"}
# The CPU tests that need Linux (triton, or Ray's /tmp/ray session directory), which the tests entrypoint runs in the
# trainer image with no GPU. A path ending in "*" is expanded on the launching machine.
LINUX_TESTS = (
    "tests/cpu/config",
    "tests/cpu/environments/test_registry_defaults.py",
    "tests/cpu/environments/test_ray_actors.py",
    "tests/cpu/environments/test_gtm_research*.py",
    "tests/cpu/checkpoint/test_warm_start_adapters.py",
    "tests/cpu/checkpoint/test_warm_start_adapter_dir.py",
    "tests/cpu/grpo/test_token_id_training.py",
    "tests/cpu/grpo/test_trajectory_render_fidelity.py",
    "tests/cpu/grpo/test_env_trainer_row_paths.py",
    "tests/cpu/rewards/test_whitecircle.py",
)
TESTS_TIMEOUT_MIN = 20
# uv.lock's versions; the trainer image may not carry pytest.
PYTEST_PINS = ("pytest==9.0.3", "pytest-xdist==3.8.0")

DATA_ROOT = "/mnt/halo"
LOCAL_ROOT = "/tmp/halo"
CHAT_TEMPLATE = f"{CHECKOUT_COPY}/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1.yaml"
OVERFIT_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit32-onebox.yaml"
OVERFIT8_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit8-onebox.yaml"
OVERFIT8_HIRING_RECIPE = (
    "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit8-hiring-onebox.yaml"
)
OVERFIT8_EVIDENCE_RECIPE = (
    "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit8-evidence-onebox.yaml"
)
OVERFIT1_HIRING_RECIPE = (
    "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit1-hiring-onebox.yaml"
)
OVERFIT8_MAIN_RECIPE = (
    "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit8-main-onebox.yaml"
)
MAIN_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-main-onebox.yaml"
TTFS_EVAL_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-ttfs-eval-onebox.yaml"
MAIN_EVAL_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-main-eval-onebox.yaml"
TTFS_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml"
MIXED_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml"
MIXED_EVAL_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-mixed-eval-onebox.yaml"
DISCOVERY_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-discovery-onebox.yaml"
DISCOVERY2_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml"
DISCOVERY_EVAL_RECIPE = (
    "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-discovery-eval-onebox.yaml"
)
# The test split of config discovery_v1 (halo-gtm data/proposed_discovery_v1/eval.csv): mixed_v1's 169 tasks, then the
# added open_stack and mna_screen ones.
DISCOVERY_EVAL_TASKS = 223
KIND_RECIPES = {
    "overfit": OVERFIT_RECIPE,
    "overfit8": OVERFIT8_RECIPE,
    "overfit8h": OVERFIT8_HIRING_RECIPE,
    "overfit8e": OVERFIT8_EVIDENCE_RECIPE,
    "overfit1h": OVERFIT1_HIRING_RECIPE,
    "overfit8m": OVERFIT8_MAIN_RECIPE,
    "main": MAIN_RECIPE,
    "ttfs_eval": TTFS_EVAL_RECIPE,
    "main_eval": MAIN_EVAL_RECIPE,
    "ttfs": TTFS_RECIPE,
    "mixed": MIXED_RECIPE,
    "mixed_eval": MIXED_EVAL_RECIPE,
    "discovery": DISCOVERY_RECIPE,
    "discovery2": DISCOVERY2_RECIPE,
    "discovery_eval": DISCOVERY_EVAL_RECIPE,
}
# Kinds whose recipe runs the step-0 eval and no training step, so a checkpoint reaches them only as a warm start.
EVAL_ONLY_KINDS = {"ttfs_eval", "main_eval", "mixed_eval", "discovery_eval"}
# Kinds whose environment reads the frozen boards from the snapshot this container downloads (frozen_boards_dir),
# so no actor asks the Hub for the repo's newest commit on its first job-board call.
LOCAL_FROZEN_BOARDS_KINDS = {"ttfs_eval", "main_eval", "mixed_eval", "discovery_eval"}
# Training kinds whose recipe runs no eval, and the eval-only kind that scores their checkpoints as a warm start.
SCORED_BY_KIND = {
    "ttfs": "ttfs_eval", "mixed": "mixed_eval", "discovery": "discovery_eval", "discovery2": "discovery_eval",
}  # fmt: skip
# Kinds whose every step must roll out every task of the dataset, by task count. TRL's RepeatSampler keeps only whole
# chunks of per_device_train_batch_size x gradient_accumulation_steps x ranks / num_generations rows per pass, so the
# chunk has to be the whole dataset. overfit1h's dataset is one task in 8 rows, so it counts as 8. main's, ttfs's and
# mixed's chunk is one 8-task round of their step-by-step schedules.
FULL_COVERAGE_TASKS = {
    "overfit8": 8, "overfit8h": 8, "overfit8e": 8, "overfit1h": 8, "overfit8m": 8, "main": 8, "ttfs": 8, "mixed": 8,
    "discovery": 8, "discovery2": 8,
}  # fmt: skip
HTTP_PORT = 8000
GROUP_PORT = 51216
# The recipes pin eager attention for Hopper; Blackwell images carry FA4, which keeps gpt-oss's sinks.
BLACKWELL_ATTN = "--attn_implementation=flash_attention_4"
DEFAULT_MAX_MODEL_LEN = 65536
# hf_jobs/train_smoke.sh's GTM_SMOKE_ROW_CAP: a row the trainer cannot hold is counted, not an out-of-memory stop.
SMOKE_ROW_CAP = 65536
SERVER_WAIT_MIN = 40
LOG_SYNC_S = 180
# The bucket upload the log sync runs in HF_SYNC_ENV: argv is the bucket, then (local file, path in the bucket) pairs.
BUCKET_UPLOAD = (
    "import sys; from huggingface_hub import HfApi; bucket, *pairs = sys.argv[1:]; "
    "HfApi().batch_bucket_files(bucket, add=list(zip(pairs[::2], pairs[1::2])))"
)
WALL_CAP_EXIT = 124
# What --resume-run and --resume-checkpoint accept: a run folder name under the Volume's /runs, and a step directory.
RESUME_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
CHECKPOINT_NAME = re.compile(r"checkpoint-(\d+)")
# --env-set reads the environment's accepted keys from these constructors without importing Halo, which the launching
# machine lacks; EnvironmentBase refuses any other environment_kwargs key, but only inside a Ray actor of a started run.
ENV_KWARG_CLASSES = (
    ("halo/environments/tasks/gtm_research/environment.py", "GtmResearchEnvironment"),
    ("halo/environments/protocols/native_tool_use.py", "NativeToolUseEnvironment"),
    ("halo/environments/environment_base.py", "EnvironmentBase"),
)
# Constructor parameters the environment fills itself, never from a recipe.
ENV_KWARG_INTERNAL = {"self", "tool_registry"}
# These pay training shaping beside the score, so an eval-only kind with one would no longer report the plain score.
EVAL_REFUSED_ENV_KEYS = {
    "progress_credit", "discovery_weight", "padding_penalty", "padding_penalty_by_rule", "repeat_penalty",
    "refetch_penalty", "refetch_penalty_cap",
}  # fmt: skip
ENV_SET_ITEM = re.compile(r"([a-z_][a-z0-9_]*)=(.+)")
# A save publishes trainer_state.json last, so a step directory without it is a save that never finished.
TRAINER_STATE_FILE = "trainer_state.json"
# The per-task slice slice_by_task stamps; its keys are task/<task_id>/<metric>.
TASK_SLICE = "task"
PER_TASK_COLUMNS = ("count", "reward", "solve_rate")
METRIC_LINE = re.compile(r"\{.*'(reward|eval_reward|phase_time/[a-z_]+|peak_allocated_gb|async/[a-z_]+)'")
GPU_QUERY = "timestamp,index,memory.used,memory.total,utilization.gpu"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("gtm_grpo_onebox")


def is_unstaged(path: Path) -> bool:
    """Modal's ignore callable for the checkout upload (``path`` is relative to the repo root); raises on a staged
    file over MAX_STAGED_BYTES, so a large file stops the launch instead of being uploaded."""
    parts = path.parts
    if not parts or parts[0] not in STAGED_TOP or UNSTAGED_DIRS.intersection(parts):
        return True
    if path.as_posix() == TASK_SET_PATH:
        return False
    if UNSTAGED_NAME.match(parts[-1]) or parts[-1].endswith(".log"):
        return True
    full = CHECKOUT / path
    if full.is_file() and full.stat().st_size > MAX_STAGED_BYTES:
        raise ValueError(f"{path} is {full.stat().st_size} bytes, over MAX_STAGED_BYTES; leave it out of the stage")
    return False


def is_unstaged_for_tests(path: Path) -> bool:
    """The tests entrypoint's ignore callable: the whole checkout, since the tests read the docs, Dockerfiles and
    pyproject they pin, less caches, local agent settings and is_unstaged's secret, log and size rules."""
    parts = path.parts
    if not parts or parts[0] in TESTS_UNSTAGED_TOP or UNSTAGED_DIRS.intersection(parts):
        return True
    # whitehalo's own tests hold a fixture private key that the secret scan flags, and no test run here reads them.
    if parts[:3] == ("packages", "whitehalo", "tests"):
        return True
    if UNSTAGED_NAME.match(parts[-1]) or parts[-1].endswith(".log"):
        return True
    full = CHECKOUT / path
    if full.is_file() and full.stat().st_size > MAX_STAGED_BYTES:
        raise ValueError(f"{path} is {full.stat().st_size} bytes, over MAX_STAGED_BYTES; leave it out of the stage")
    return False


def write_script(path: str, lines: list[str]) -> str:
    """A shell command that writes ``lines`` to ``path`` and makes it executable."""
    return f"printf '%s\\n' {' '.join(shlex.quote(line) for line in lines)} > {path} && chmod +x {path}"


# vLLM's processes must not load the trainer image's packages: drop every dist-packages directory the trainer image
# puts on LD_LIBRARY_PATH, so the vLLM env's torch resolves its own libraries.
VLLM_PYTHON = write_script(
    "/usr/local/bin/vllm-python",
    [
        "#!/bin/bash",
        *(f"export {k}={shlex.quote(v)}" for k, v in VLLM_PROCESS_ENV.items()),
        "LD_LIBRARY_PATH=$(printf '%s' \"${LD_LIBRARY_PATH:-}\" | tr ':' '\\n' | grep -v dist-packages | paste -sd: -)",
        "export LD_LIBRARY_PATH",
        f'exec {VLLM_ENV}/bin/python "$@"',
    ],
)
VLLM_SERVE = write_script(
    "/usr/local/bin/vllm-serve",
    ["#!/bin/bash", 'exec vllm-python -m vllm.entrypoints.cli.main serve "$@"'],
)
# Modal reads the image's Python version by running `python`; make sure that name exists.
ENSURE_PYTHON = 'command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python'

image = (
    modal.Image.from_registry(TRAINER_IMAGE)
    .entrypoint([])
    .run_commands(ENSURE_PYTHON, f"python3 -m venv --without-pip {VLLM_ENV}", f"mkdir -p {LOCAL_ROOT}")
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE} {VLLM_IMAGE_SITE} {VLLM_SITE}",
            f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
            f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_text_tool_parser.py /opt/gpt_oss_text_tool_parser.py",
            f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_reasoning_parser.py /opt/gpt_oss_reasoning_parser.py",
        ]
    )
    .run_commands(
        VLLM_PYTHON,
        VLLM_SERVE,
        f"python3 -m venv --without-pip {HF_SYNC_ENV}",
        f"uv pip install --python {HF_SYNC_ENV}/bin/python --no-cache '{HF_HUB_PIN}'",
    )
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": f"{DATA_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{DATA_ROOT}/hf/datasets",
            "TMPDIR": LOCAL_ROOT,
            "HALO_DATA_ROOT": DATA_ROOT,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(CHECKOUT, CHECKOUT_MOUNT, ignore=is_unstaged)
)
prefetch_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(HF_HUB_PIN, "pyyaml")
# The trainer image alone (no vLLM pieces), pytest, and the whole checkout for the tests entrypoint. Defined only
# under GTM_MODAL_TESTS=1 (run.sh tests sets it), so a training launch neither builds it nor uploads that checkout.
tests_image = (
    modal.Image.from_registry(TRAINER_IMAGE)
    .entrypoint([])
    .run_commands(
        ENSURE_PYTHON,
        'uv pip install --python "$(command -v python3)" --break-system-packages --no-cache '
        + " ".join(shlex.quote(p) for p in PYTEST_PINS),
    )
    .env({"HALO_IN_CONTAINER": "1"})
    .add_local_dir(CHECKOUT, CHECKOUT_MOUNT, ignore=is_unstaged_for_tests)
    if TESTS
    else None
)

app = modal.App("halo-gtm-grpo-onebox")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name(HF_SECRET)
search_secret = modal.Secret.from_name(SEARCH_SECRET)
train_secrets = [hf_secret, search_secret, *([modal.Secret.from_name(WHITECIRCLE_SECRET)] if WHITECIRCLE else [])]

# Both images carry PyYAML and huggingface_hub; the machine running `modal run` needs nothing but Modal.
with image.imports():
    import yaml
    from huggingface_hub import snapshot_download


def server_command(model: str, port: int, max_model_len: int) -> list[str]:
    """hf_jobs/server.sh's training server: the gpt-oss parsers, NCCL weight transfer and R3 capture."""
    return [
        "vllm-serve", model,
        "--host", "127.0.0.1", "--port", str(port),
        "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", "0.85",
        "--dtype", "auto",
        "--weight-transfer-config", '{"backend": "nccl"}',
        "--moe-backend", "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
        "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
        "--enable-auto-tool-choice", "--tool-call-parser", "gpt_oss_text",
        "--chat-template", CHAT_TEMPLATE,
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
        "--max-model-len", str(max_model_len),
        "--enable-return-routed-experts",
    ]  # fmt: skip


def init_command(url: str, group_port: int, expect: str) -> list[str]:
    """hf_jobs/trainer.sh's GTM_INIT_ONLY check: form the group, push one tensor unchanged, gate on the transport."""
    cmd = [
        "python3",
        "scripts/profiling/weight_sync_transport.py",
        "--server_url",
        url,
        "--group_port",
        str(group_port),
    ]
    cmd += ["--device", "cuda:0", "--rounds", "1"]
    return cmd + (["--expect", expect] if expect else [])


def trainer_command(nproc: int, config: str, output_dir: str, overrides: list[str]) -> list[str]:
    return [
        "torchrun", f"--nproc_per_node={nproc}", "scripts/training/grpo/environmental.py", config,
        f"--output_dir={output_dir}", "--report_to=none", *overrides,
    ]  # fmt: skip


def server_urls(servers: int) -> list[tuple[str, int]]:
    """(URL, weight-sync group port) of each server, as hf_jobs/job_tools.py make-config numbers them."""
    return [(f"http://127.0.0.1:{HTTP_PORT + i}", GROUP_PORT + i) for i in range(servers)]


def run_name(kind: str) -> str:
    return f"gtm-modal-{kind}-{time.strftime('%m%d-%H%M')}-{secrets.token_hex(2)}"


def recipe_servers(recipe: str) -> int:
    """How many rollout servers ``recipe`` lists; read without PyYAML, which the launching machine may lack."""
    text = (CHECKOUT / recipe).read_text(encoding="utf-8")
    block = text.split("rollout_server_configs:", 1)[1]
    return len(re.findall(r"^- url:", block.split("\n\n", 1)[0], re.M))


def gpu_count(option: str) -> int:
    return int(option.split(":", 1)[1]) if ":" in option else 1


# ---------------------------------------------------------------------------------------------------------------------
# Inside the container


def slice_rows(lines: list[str], slice_name: str) -> list[dict[str, str]]:
    """One row per training log line and slice value: ``step`` (the line's ordinal among lines with a ``loss``, which
    logging_steps 1 makes the optimizer step), the value, and its ``<slice>/<value>/{count,reward,solve_rate}``."""
    rows = []
    step = 0
    prefix = f"{slice_name}/"
    for line in lines:
        start, end = line.find("{"), line.rfind("}")
        if start < 0 or "'loss'" not in line:
            continue
        try:
            logged = ast.literal_eval(line[start : end + 1])
        except (ValueError, SyntaxError):
            continue
        if not isinstance(logged, dict) or "loss" not in logged:
            continue
        step += 1
        values: dict[str, dict[str, str]] = {}
        for key, value in logged.items():
            if not key.startswith(prefix):
                continue
            name, _, metric = key[len(prefix) :].rpartition("/")
            if name and metric in PER_TASK_COLUMNS:
                values.setdefault(name, {})[metric] = str(value)
        for name in sorted(values):
            rows.append(
                {"step": str(step), slice_name: name, **{c: values[name].get(c, "") for c in PER_TASK_COLUMNS}}
            )
    return rows


class RunLogs:
    """The run's log folder on local disk, copied whole to the Volume and the runs bucket every LOG_SYNC_S seconds
    and at exit, in hf_jobs/trainer.sh's layout: train.log, metrics.log, trainer_gpu.csv, server_gpu.csv, config.yaml,
    init_check.log, plus server.log (server<i>.log past the first), gpu.csv (every GPU), preflight.txt, status.json
    and, once a step logs task/<task_id>/* keys (slice_by_task), per_task_rewards.csv. Each sync also uploads the
    per-step completion parquets the trainer wrote under the Volume's checkpoints/completions that are new or changed
    since the last sync, to completions/ in the bucket."""

    def __init__(self, name: str, servers: int) -> None:
        self.name = name
        self.servers = servers
        self.local = Path(LOCAL_ROOT) / "runs" / name
        self.on_volume = Path(DATA_ROOT) / "runs" / name
        self.local.mkdir(parents=True, exist_ok=True)
        self.on_volume.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # (path, size, mtime) of each completion file the bucket already holds.
        self._uploaded: set[tuple[str, int, float]] = set()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def path(self, name: str) -> Path:
        return self.local / name

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=30)
        self.sync()

    def _loop(self) -> None:
        while not self._stop.wait(LOG_SYNC_S):
            self.sync()

    def _derive(self) -> None:
        """metrics.log (trainer.sh's grep) from train.log, and gpu.csv split by role into server_ and trainer_gpu.csv."""
        train_log = self.path("train.log")
        if train_log.exists():
            lines = train_log.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            self.path("metrics.log").write_text("".join(line for line in lines if METRIC_LINE.search(line)))
            if rows := slice_rows(lines, TASK_SLICE):
                with self.path("per_task_rewards.csv").open("w", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=["step", TASK_SLICE, *PER_TASK_COLUMNS])
                    writer.writeheader()
                    writer.writerows(rows)
        gpu_csv = self.path("gpu.csv")
        if gpu_csv.exists():
            header, *rows = gpu_csv.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) or [""]
            parsed = [(row, row.split(",")) for row in rows]
            server_rows = [r for r, f in parsed if len(f) > 1 and f[1].strip().isdigit() and int(f[1]) < self.servers]
            trainer_rows = [
                r for r, f in parsed if len(f) > 1 and f[1].strip().isdigit() and int(f[1]) >= self.servers
            ]
            self.path("server_gpu.csv").write_text(header + "".join(server_rows))
            self.path("trainer_gpu.csv").write_text(header + "".join(trainer_rows))

    def _new_completions(self) -> list[tuple[Path, str, tuple[str, int, float]]]:
        """(file, path in the bucket, upload key) of each completion parquet not yet uploaded as it is now."""
        root = self.on_volume / "checkpoints" / "completions"
        out = []
        for file in sorted(root.glob("completions_*/*.parquet")) if root.is_dir() else []:
            stat = file.stat()
            key = (str(file), stat.st_size, stat.st_mtime)
            if key not in self._uploaded:
                out.append((file, f"runs/{self.name}/completions/{file.parent.name}/{file.name}", key))
        return out

    def sync(self) -> None:
        with self._lock:
            self._derive()
            files = sorted(p for p in self.local.iterdir() if p.is_file())
            for file in files:
                shutil.copy2(file, self.on_volume / file.name)
            completions = self._new_completions()
            pairs = [(str(f), f"runs/{self.name}/{f.name}") for f in files]
            pairs += [(str(f), remote) for f, remote, _ in completions]
            upload = [
                f"{HF_SYNC_ENV}/bin/python",
                "-c",
                BUCKET_UPLOAD,
                RUNS_BUCKET,
                *(x for pair in pairs for x in pair),
            ]
            try:
                result = subprocess.run(upload, capture_output=True, text=True, timeout=300)
                if result.returncode != 0:
                    logger.warning(f"log upload to {RUNS_BUCKET} failed: {result.stderr.strip()[-500:]}")
                else:
                    self._uploaded.update(key for _, _, key in completions)
            except subprocess.TimeoutExpired:
                logger.warning(f"log upload to {RUNS_BUCKET} timed out")


def start(cmd: list[str], env: dict[str, str], cwd: str, log: Path, echo: bool) -> subprocess.Popen:
    """``cmd`` in its own process group, its output appended to ``log`` (and to this container's output when
    ``echo``) by a pump thread."""
    proc = subprocess.Popen(
        cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    )

    def pump() -> None:
        with log.open("ab") as out:
            for line in iter(proc.stdout.readline, b""):
                out.write(line)
                out.flush()
                if echo:
                    sys.stdout.buffer.write(line)
                    sys.stdout.flush()

    threading.Thread(target=pump, daemon=True).start()
    return proc


def stop(proc: subprocess.Popen | None, grace_s: float = 60) -> None:
    """SIGTERM ``proc``'s process group, then SIGKILL after ``grace_s``."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def wait_healthy(url: str, server: subprocess.Popen, deadline: float) -> str:
    """'' once ``url``/health answers 200; otherwise why it never did (the server exited, or a deadline passed)."""
    limit = min(deadline, time.monotonic() + SERVER_WAIT_MIN * 60)
    started = time.monotonic()
    while time.monotonic() < limit:
        if server.poll() is not None:
            return f"the vLLM server at {url} exited with {server.returncode} before it was healthy"
        try:
            if urllib.request.urlopen(f"{url}/health", timeout=5).status == 200:
                logger.info(f"{url} healthy after {(time.monotonic() - started) / 60:.1f} min")
                return ""
        except OSError:
            pass
        time.sleep(5)
    return f"{url} not healthy by {'the wall-clock cap' if limit == deadline else f'{SERVER_WAIT_MIN} min'}"


def supervise(proc: subprocess.Popen, servers: list[subprocess.Popen], deadline: float) -> tuple[int, str]:
    """Wait for ``proc``; stop early when a server exits or the wall-clock cap passes. Returns (exit code, reason)."""
    while True:
        if proc.poll() is not None:
            return proc.returncode, f"exited with {proc.returncode}"
        for i, server in enumerate(servers):
            if server.poll() is not None:
                return 1, f"vLLM server {i} exited with {server.returncode} during the run"
        if time.monotonic() > deadline:
            return WALL_CAP_EXIT, "the wall-clock cap passed"
        time.sleep(5)


def visible_gpus() -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True
    )
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def write_preflight(logs: RunLogs) -> None:
    """GPU health, disk (/dev/shm, local, Volume), host memory and the library path, before anything loads."""
    sections = [
        ["nvidia-smi"],
        ["nvidia-smi", "topo", "-m"],
        ["df", "-h", "/dev/shm", LOCAL_ROOT, DATA_ROOT],
        ["nproc"],
        ["grep", "-E", "MemTotal|MemAvailable", "/proc/meminfo"],
    ]
    with logs.path("preflight.txt").open("w") as out:
        for cmd in sections:
            result = subprocess.run(cmd, capture_output=True, text=True)
            out.write(f"$ {shlex.join(cmd)}\n{result.stdout}{result.stderr}\n")
        out.write(f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '')}\n")
    logger.info(logs.path("preflight.txt").read_text())


SHIM_CHECK = """
import halo.weight_sync.transport.nccl_library as shim
from vllm.distributed.device_communicators.pynccl_wrapper import ncclUniqueId

assert shim.ncclUniqueId is ncclUniqueId, f"{shim.__file__} defines its own ncclUniqueId, not vLLM's"
print(f"ncclUniqueId pickle shim: OK ({shim.__file__})")
"""


def check_shim() -> str:
    """hf_jobs/server.sh's shim identity check, in the vLLM environment: '' when it holds, else the failure."""
    result = subprocess.run(["vllm-python", "-c", SHIM_CHECK], cwd="/", capture_output=True, text=True)
    logger.info(result.stdout.strip())
    return "" if result.returncode == 0 else f"pickle shim check failed: {result.stderr.strip()[-1000:]}"


def stage_checkout() -> None:
    shutil.rmtree(CHECKOUT_COPY, ignore_errors=True)
    shutil.copytree(CHECKOUT_MOUNT, CHECKOUT_COPY)


def resume_checkpoint_dir(resume: dict) -> Path:
    """The checkpoint ``resume`` (build_plan's) names on the Volume: its checkpoint-N, else the newest step directory
    whose save finished. Raises when there is none or the named one never finished."""
    root = Path(DATA_ROOT) / "runs" / resume["run"] / "checkpoints"
    if not root.is_dir():
        raise RuntimeError(f"--resume-run {resume['run']}: no {root} on the Volume")
    if resume["checkpoint"]:
        path = root / resume["checkpoint"]
        if not (path / TRAINER_STATE_FILE).is_file():
            raise RuntimeError(f"{path} has no {TRAINER_STATE_FILE}: it does not exist or its save never finished")
        return path
    finished = [
        (int(found.group(1)), path)
        for path in root.iterdir()
        if (found := CHECKPOINT_NAME.fullmatch(path.name)) and (path / TRAINER_STATE_FILE).is_file()
    ]
    if not finished:
        raise RuntimeError(f"{root} holds no checkpoint-N whose save finished")
    return max(finished)[1]


def resume_overrides(resume: dict, checkpoint: Path) -> list[str]:
    """The trainer override for ``resume``'s mode: an exact resume continues the source run's step count, optimizer,
    schedule and data position; a warm start loads only its adapters into a fresh run."""
    if resume["mode"] == "warm":
        return [f"--init_adapter_from={checkpoint}"]
    return [f"--resume_from_checkpoint={checkpoint}"]


def warn_changed_dataset(resume: dict, config: dict) -> None:
    """An exact resume skips the steps it already trained by position in the dataset, so another dataset would start
    partway through it; the source run's config.yaml sits beside its checkpoints."""
    source = Path(DATA_ROOT) / "runs" / resume["run"] / "config.yaml"
    if resume["mode"] != "exact" or not source.is_file():
        return
    before = (yaml.safe_load(source.read_text(encoding="utf-8")) or {}).get("dataset")
    if before != config.get("dataset"):
        logger.warning(
            f"exact resume of {resume['run']}: its dataset was {before}, this recipe's is {config.get('dataset')}; "
            "the trainer skips the steps already trained by position. Use --warm-start for a new dataset."
        )


def download_frozen_boards(kwargs: dict, env: dict[str, str]) -> str:
    """The local snapshot directory of ``kwargs``' frozen_boards_repo at its frozen_boards_revision (the newest commit
    when unset), downloaded into the Volume's HF cache; the directory's name is the commit."""
    revision = kwargs.get("frozen_boards_revision")
    download = (
        "import sys; from huggingface_hub import snapshot_download; "
        "print(snapshot_download(repo_id=sys.argv[1], repo_type='dataset', revision=sys.argv[2] or None, max_workers=16))"
    )
    result = subprocess.run(
        ["python3", "-c", download, kwargs["frozen_boards_repo"], revision or ""],
        env=env, cwd=CHECKOUT_COPY, check=True, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    snapshot = result.stdout.strip().splitlines()[-1]
    logger.info(snapshot)
    return snapshot


def pin_frozen_boards(config: dict, snapshot: str, logs: RunLogs) -> None:
    """Swap the recipe's frozen_boards_repo for ``snapshot`` as frozen_boards_dir in ``config`` and its config.yaml.
    The environment reads a dir through the same FrozenBoards loader it reads the repo's download with, and this is
    the directory that download returns for the same commit."""
    kwargs = config["environment_kwargs"]
    repo = kwargs.pop("frozen_boards_repo")
    kwargs.pop("frozen_boards_revision", None)
    kwargs["frozen_boards_dir"] = snapshot
    logs.path("config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    logger.info(f"frozen boards: {repo} at commit {Path(snapshot).name} read from {snapshot} (frozen_boards_dir)")


def apply_env_set(config: dict, env_set: dict[str, str]) -> list[str]:
    """Lay ``env_set`` (build_plan's, key -> YAML text) over ``config``'s environment_kwargs, each value read as YAML;
    returns one "key: before -> after" line a key."""
    if not env_set:
        return []
    if config.get("environment_kwargs") is None:
        config["environment_kwargs"] = {}
    kwargs = config["environment_kwargs"]
    lines = []
    for key, raw in env_set.items():
        value = yaml.safe_load(raw)
        lines.append(f"{key}: {kwargs.get(key, '<unset>')!r} -> {value!r}")
        kwargs[key] = value
    return lines


def build_config(
    recipe: str, name: str, servers: int, init_only: bool, logs: RunLogs, env_set: dict[str, str] | None = None
) -> tuple[dict, str]:
    """hf_jobs/trainer.sh's config: the recipe with its servers on localhost, a snapshot cache of the run's own and
    ``env_set``'s environment_kwargs. Returns the config and the search key its tools need ('' for replay or
    init-only)."""
    config = yaml.safe_load((Path(CHECKOUT_COPY) / recipe).read_text(encoding="utf-8"))
    for line in apply_env_set(config, env_set or {}):
        logger.info(f"--env-set {line}")
    listed = len(config["rollout_server_configs"])
    if listed != servers:
        raise ValueError(f"{recipe} lists {listed} rollout servers, the plan has {servers}")
    config["rollout_server_configs"] = [{"url": url, "group_port": port} for url, port in server_urls(servers)]
    kwargs = config.get("environment_kwargs") or {}
    mode = kwargs.get("tool_mode", "replay")
    if mode in ("record", "replay-or-live") and kwargs.get("snapshot_dir"):
        kwargs["snapshot_dir"] = f"{LOCAL_ROOT}/gtm-research-snapshot-cache/{name}"
        Path(kwargs["snapshot_dir"]).mkdir(parents=True, exist_ok=True)
    logs.path("config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    key = "" if init_only or mode == "replay" else SEARCH_KEYS[kwargs.get("search_provider", "tavily")]
    return config, key


@app.function(
    image=image,
    gpu=GPUS,
    cpu=CPUS,
    memory=131072,
    volumes={DATA_ROOT: volume},
    secrets=train_secrets,
    timeout=TIMEOUT_MIN * 60,
)
def train(plan: dict) -> int:
    """Run ``plan`` (built by build_plan): vLLM on the first ``servers`` GPUs, then the init-only check or the trainer
    on the rest. Returns the exit code; WALL_CAP_EXIT when the wall-clock cap stopped the run."""
    started = time.monotonic()
    deadline = started + plan["wall_cap_min"] * 60
    servers_n = plan["servers"]
    logs = RunLogs(plan["run_name"], servers_n)
    procs: list[subprocess.Popen] = []
    gpu_logger = trainer = None
    status, reason = 1, "did not start"
    try:
        stage_checkout()
        write_preflight(logs)
        gpus = visible_gpus()
        trainer_gpus = gpus[servers_n:]
        if not trainer_gpus:
            raise RuntimeError(f"{len(gpus)} GPUs and {servers_n} rollout servers leave no GPU for the trainer")
        gpu_logger = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv", "-l", "1"],
            stdout=logs.path("gpu.csv").open("w"),
            start_new_session=True,
        )
        logs.start()
        config, search_key = build_config(
            plan["recipe"], plan["run_name"], servers_n, plan["init_only"], logs, plan.get("env_set")
        )
        if search_key and not os.environ.get(search_key):
            raise RuntimeError(f"the recipe searches the web and {search_key} is not in the {SEARCH_SECRET} secret")
        if plan.get("whitecircle") and not os.environ.get(WHITECIRCLE_KEY):
            raise RuntimeError(
                f"GTM_MODAL_WHITECIRCLE=1 and {WHITECIRCLE_KEY} is not in the {WHITECIRCLE_SECRET} secret"
            )
        if failure := check_shim():
            raise RuntimeError(failure)

        server_env = {k: v for k, v in os.environ.items() if k not in {*SEARCH_KEYS.values(), WHITECIRCLE_KEY}}
        for i in range(servers_n):
            log = logs.path("server.log" if i == 0 else f"server{i}.log")
            env = {**server_env, "CUDA_VISIBLE_DEVICES": gpus[i]}
            cmd = server_command(config["model_name_or_path"], HTTP_PORT + i, plan["max_model_len"])
            logger.info(f"rollout server {i} on GPU {gpus[i]}: {shlex.join(cmd)}")
            procs.append(start(cmd, env, "/", log, echo=False))
        trainer_env = {
            **os.environ,
            "PYTHONPATH": ":".join(filter(None, [CHECKOUT_COPY, os.environ.get("PYTHONPATH")])),
            "CUDA_VISIBLE_DEVICES": ",".join(trainer_gpus),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        env_kwargs = config.get("environment_kwargs") or {}
        if env_kwargs.get("frozen_boards_repo") and not plan["init_only"]:
            snapshot = download_frozen_boards(env_kwargs, trainer_env)
            if plan["local_frozen_boards"]:
                pin_frozen_boards(config, snapshot, logs)
        for (url, _), server in zip(server_urls(servers_n), procs, strict=True):
            if failure := wait_healthy(url, server, deadline):
                raise RuntimeError(failure)

        if plan["init_only"]:
            status, reason = 0, "init-only check passed"
            for url, port in server_urls(servers_n):
                check_env = {**trainer_env, "CUDA_VISIBLE_DEVICES": trainer_gpus[0]}
                cmd = init_command(url, port, plan["expect_transport"])
                trainer = start(cmd, check_env, CHECKOUT_COPY, logs.path("init_check.log"), echo=True)
                code, why = supervise(trainer, procs, deadline)
                if code != 0:
                    status, reason = code, f"init-only check against {url} {why}"
                    break
        else:
            output_dir = str(logs.on_volume / "checkpoints")
            overrides = list(plan["overrides"])
            if resume := plan.get("resume"):
                checkpoint = resume_checkpoint_dir(resume)
                warn_changed_dataset(resume, config)
                logger.info(f"{resume['mode']} start from {checkpoint}")
                overrides += resume_overrides(resume, checkpoint)
            cmd = trainer_command(len(trainer_gpus), str(logs.path("config.yaml")), output_dir, overrides)
            logger.info(f"trainer on GPUs {trainer_env['CUDA_VISIBLE_DEVICES']}: {shlex.join(cmd)}")
            trainer = start(cmd, trainer_env, CHECKOUT_COPY, logs.path("train.log"), echo=True)
            status, reason = supervise(trainer, procs, deadline)
            reason = f"trainer {reason}"
    except Exception as exc:
        status = WALL_CAP_EXIT if time.monotonic() > deadline else 1
        reason = f"{type(exc).__name__}: {exc}"
        logger.exception("run failed")
    finally:
        stop(trainer)
        for proc in procs:
            stop(proc)
        stop(gpu_logger, grace_s=5)
        if status != 0:
            for server_log in sorted(logs.local.glob("server*.log")):
                tail = server_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                logger.info(f"--- last lines of {server_log.name}\n" + "\n".join(tail))
        wall_min = (time.monotonic() - started) / 60
        logs.path("status.json").write_text(json.dumps({"exit": status, "reason": reason, "wall_min": wall_min}))
        logs.close()
        volume.commit()
        logger.info(f"{plan['run_name']}: exit {status} ({reason}) after {wall_min:.1f} min")
        logger.info(
            f"logs: hf://buckets/{RUNS_BUCKET}/runs/{plan['run_name']} and Volume halo-runs /runs/{plan['run_name']}"
        )
    return status


@app.function(image=image, cpu=4, memory=16384, timeout=30 * 60)
def check_image() -> int:
    """On CPU: the vLLM env imports its own torch and vLLM, the pickle shim is vLLM's class, both sides load the same
    NCCL wheel version, the parser plugins and the pinned libnccl exist, and the checkout's gtm_research imports."""
    stage_checkout()
    version = (
        "import importlib.metadata as m, torch; "
        "print(torch.__version__, torch.__file__); print('NCCL=' + m.version('nvidia-nccl-cu13'))"
    )
    checks = {
        "vllm env": (["vllm-python", "-c", version + "; import vllm; print('vllm', vllm.__version__)"], {}),
        "trainer env": (["python3", "-c", version], {}),
        "gtm_research import": (["python3", "-c", "import halo.environments.tasks.gtm_research"],
                                {"PYTHONPATH": CHECKOUT_COPY}),
    }  # fmt: skip
    failed = []
    outputs = {}
    for name, (cmd, extra_env) in checks.items():
        result = subprocess.run(cmd, cwd="/", capture_output=True, text=True, env={**os.environ, **extra_env})
        outputs[name] = result.stdout.strip()
        logger.info(f"{name}: exit {result.returncode}\n{result.stdout}{result.stderr[-2000:]}")
        if result.returncode != 0:
            failed.append(name)
    if failure := check_shim():
        failed.append(failure)
    nccl = {name: re.findall(r"^NCCL=(\S+)$", outputs[name], re.M) for name in ("vllm env", "trainer env")}
    if not all(nccl.values()) or len({tuple(v) for v in nccl.values()}) != 1:
        failed.append(f"NCCL wheel versions differ or are missing: {nccl}")
    for path in ["/opt/gpt_oss_text_tool_parser.py", "/opt/gpt_oss_reasoning_parser.py",
                 "/opt/vllm_patches/sitecustomize.py", VLLM_PROCESS_ENV["VLLM_NCCL_SO_PATH"]]:  # fmt: skip
        if not Path(path).exists():
            failed.append(f"missing {path}")
    logger.info(f"image check: {'FAILED ' + '; '.join(failed) if failed else 'OK'}")
    return 1 if failed else 0


def run_tests_in_container(command: list[str]) -> int:
    """On CPU, no GPU and no secret: ``command`` (tests_command's) in a copy of the checkout. Returns pytest's exit."""
    stage_checkout()
    return subprocess.run(command, cwd=CHECKOUT_COPY, env={**os.environ, "PYTHONPATH": CHECKOUT_COPY}).returncode


run_tests = (
    app.function(image=tests_image, cpu=8, memory=32768, timeout=TESTS_TIMEOUT_MIN * 60)(run_tests_in_container)
    if TESTS
    else None
)


@app.function(image=prefetch_image, volumes={DATA_ROOT: volume}, secrets=[hf_secret], cpu=8, memory=32768,
              timeout=60 * 60, env={"HF_HOME": f"{DATA_ROOT}/hf"})  # fmt: skip
def prefetch(recipe_text: str) -> None:
    """The recipe's model, datasets and frozen boards into the Volume's HF cache on CPU, so no GPU waits on them."""
    config = yaml.safe_load(recipe_text)
    snapshot_download(config["model_name_or_path"], max_workers=16)
    for dataset in config.get("dataset") or []:
        snapshot_download(dataset.split(":", 1)[0].split("@", 1)[0], repo_type="dataset", max_workers=16)
    if frozen := (config.get("environment_kwargs") or {}).get("frozen_boards_repo"):
        snapshot_download(frozen, repo_type="dataset", max_workers=16)
    volume.commit()


# ---------------------------------------------------------------------------------------------------------------------
# On the launching machine

KINDS = (
    "check", "tests", "init", "smoke", "overfit", "overfit8", "overfit8h", "overfit8e", "overfit1h", "overfit8m", "main",
    "ttfs_eval", "main_eval", "ttfs", "mixed", "mixed_eval", "discovery", "discovery2", "discovery_eval",
)  # fmt: skip


def tests_command(paths: str, pytest_args: str) -> list[str]:
    """The pytest command the tests entrypoint runs: ``paths`` (space-separated, default LINUX_TESTS) with each
    trailing-"*" path expanded here, then ``pytest_args``."""
    chosen = shlex.split(paths) or list(LINUX_TESTS)
    expanded = []
    for path in chosen:
        if path.endswith("*.py"):
            found = sorted(p.relative_to(CHECKOUT).as_posix() for p in CHECKOUT.glob(path))
            if not found:
                raise SystemExit(f"tests: {path} matches no file")
            expanded += found
        else:
            if not (CHECKOUT / path).exists():
                raise SystemExit(f"tests: {path} does not exist in {CHECKOUT}")
            expanded.append(path)
    return [
        "python3",
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        *expanded,
        *shlex.split(pytest_args),
    ]


def build_plan(
    kind: str, wall_cap_min: int, max_model_len: int, expect_transport: str, extra: str,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> dict:  # fmt: skip
    """The run a local entrypoint launches. Overrides are passed through to the trainer as `--key=value`.
    ``resume_run`` starts from that run's checkpoint on the Volume (``resume_checkpoint``, else its newest finished
    one): an exact resume, or with ``warm_start`` a fresh run from its adapters. ``env_set`` (``key=value`` items,
    comma-separated) patches the recipe's environment_kwargs in the run's config.yaml; a plan without it has no
    ``env_set`` key."""
    recipe = KIND_RECIPES.get(kind, RECIPE)
    resume = parse_resume(kind, resume_run, resume_checkpoint, warm_start, extra)
    env = parse_env_set(kind, recipe, env_set)
    overrides = []
    if kind == "smoke":
        overrides = [
            "--max_steps=5",
            "--save_steps=5",
            "--eval_strategy=no",
            # The ep1 recipe sets eval_on_start, which runs an eval pass even with eval_strategy no.
            "--eval_on_start=false",
            f"--max_train_row_tokens={SMOKE_ROW_CAP}",
        ]
    if kind == "smoke" or kind in KIND_RECIPES:
        overrides.append(BLACKWELL_ATTN)
    for item in shlex.split(extra):
        if not re.fullmatch(r"--[a-z0-9_.]+=\S+", item):
            raise SystemExit(f"--extra takes trainer overrides as --key=value, got {item!r}")
        overrides.append(item)
    plan = {
        "kind": kind,
        "run_name": run_name(kind),
        "recipe": recipe,
        "servers": recipe_servers(recipe),
        "init_only": kind == "init",
        "local_frozen_boards": kind in LOCAL_FROZEN_BOARDS_KINDS,
        "overrides": overrides,
        "wall_cap_min": wall_cap_min,
        "max_model_len": max_model_len,
        "expect_transport": expect_transport,
        "whitecircle": WHITECIRCLE,
        "resume": resume,
    }
    if env:
        plan["env_set"] = env
    return plan


def environment_parameters() -> frozenset[str]:
    """The environment_kwargs keys a gtm_research recipe may set: the parameters of ENV_KWARG_CLASSES' constructors,
    read from the checkout's source."""
    names: set[str] = set()
    for path, owner in ENV_KWARG_CLASSES:
        tree = ast.parse((CHECKOUT / path).read_text(encoding="utf-8"))
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner]
        inits = [
            node
            for cls in classes
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        ]
        if len(inits) != 1:
            raise SystemExit(f"--env-set: no single {owner}.__init__ in {path}; update ENV_KWARG_CLASSES")
        names.update(arg.arg for arg in (*inits[0].args.args, *inits[0].args.kwonlyargs))
    return frozenset(names - ENV_KWARG_INTERNAL)


def split_env_set(text: str) -> list[str]:
    """``text``'s items, split at the commas outside brackets and braces, so a YAML list or map stays one value."""
    items, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(text[start:i])
            start = i + 1
        if depth < 0:
            break
    if depth != 0:
        raise SystemExit(f"--env-set {text!r}: unbalanced brackets or braces")
    items.append(text[start:])
    return [item.strip() for item in items if item.strip()]


def parse_env_set(kind: str, recipe: str, text: str) -> dict[str, str]:
    """build_plan's ``env_set``: key -> the value's YAML text, which the container reads. Refuses a kind that runs no
    environment, a recipe of another environment, a key no constructor takes, a key given twice, and on an eval-only
    kind EVAL_REFUSED_ENV_KEYS."""
    if not text.strip():
        return {}
    if kind != "smoke" and kind not in KIND_RECIPES:
        raise SystemExit(f"{kind} runs no environment, so it takes no --env-set")
    recipe_text = (CHECKOUT / recipe).read_text(encoding="utf-8")
    if not re.search(r"^environment_type:\s*gtm_research\b", recipe_text, re.M):
        raise SystemExit(f"--env-set checks keys against gtm_research's environment, and {recipe} runs another")
    accepted = environment_parameters()
    env: dict[str, str] = {}
    for item in split_env_set(text):
        found = ENV_SET_ITEM.fullmatch(item)
        if not found or not found.group(2).strip():
            raise SystemExit(f"--env-set takes key=value items, comma-separated, got {item!r}")
        key, raw = found.group(1), found.group(2).strip()
        if key in env:
            raise SystemExit(f"--env-set gives {key} twice")
        if key not in accepted:
            raise SystemExit(f"--env-set {key}: not an environment_kwargs key gtm_research's environment takes")
        if kind in EVAL_ONLY_KINDS and key in EVAL_REFUSED_ENV_KEYS:
            raise SystemExit(f"--env-set {key}: {kind} reports the plain score, so it takes no {key}")
        env[key] = raw
    return env


def env_set_summary(plan: dict) -> str:
    """The plan line for ``plan``'s env_set: each key's recipe value and its new one, as YAML reads them when PyYAML is
    on the launching machine, else the text the container reads."""
    reads_yaml = "yaml" in globals()
    before = {}
    if reads_yaml:
        before = (yaml.safe_load((CHECKOUT / plan["recipe"]).read_text(encoding="utf-8")) or {}).get(
            "environment_kwargs"
        ) or {}
    items = [
        f"{key}={yaml.safe_load(raw)!r} (recipe: {before.get(key, '<unset>')!r})"
        if reads_yaml
        else f"{key}={raw} (YAML, read in the container)"
        for key, raw in plan["env_set"].items()
    ]
    return "environment_kwargs patched in config.yaml (--env-set): " + "; ".join(items)


def parse_resume(kind: str, run: str, checkpoint: str, warm_start: bool, extra: str) -> dict | None:
    """build_plan's ``resume``: None without --resume-run, else the run, the checkpoint ('' for the newest finished)
    and the mode, 'exact' or 'warm'."""
    if not run:
        if checkpoint or warm_start:
            raise SystemExit("--resume-checkpoint and --warm-start need --resume-run")
        return None
    if kind in ("check", "init"):
        raise SystemExit(f"{kind} trains nothing, so it takes no --resume-run")
    # An exact resume would restore an optimizer the eval never uses, and an SFT checkpoint saves none.
    if kind in EVAL_ONLY_KINDS and not warm_start:
        raise SystemExit(f"{kind} trains nothing; add --warm-start to score --resume-run's adapters")
    if not RESUME_RUN_NAME.fullmatch(run):
        raise SystemExit(f"--resume-run takes a run name under the Volume's /runs, got {run!r}")
    if checkpoint and not CHECKPOINT_NAME.fullmatch(checkpoint):
        raise SystemExit(f"--resume-checkpoint takes checkpoint-N, got {checkpoint!r}")
    if re.search(r"--(resume_from_checkpoint|init_adapter_from)=", extra):
        raise SystemExit(
            "--resume-run sets the trainer's resume_from_checkpoint or init_adapter_from; drop it from --extra"
        )
    return {"run": run, "checkpoint": checkpoint, "mode": "warm" if warm_start else "exact"}


def recipe_int(recipe: str, overrides: list[str], key: str, default: int) -> int:
    """``key``'s value: the last ``--key=value`` override, else the recipe's top-level line, else ``default``. Read
    without PyYAML, which the launching machine may lack."""
    for item in reversed(overrides):
        if item.startswith(f"--{key}="):
            return int(item.split("=", 1)[1])
    found = re.search(rf"^{key}:\s*(\d+)", (CHECKOUT / recipe).read_text(encoding="utf-8"), re.M)
    return int(found.group(1)) if found else default


def episodes_per_step(plan: dict, ranks: int) -> tuple[int, int]:
    """(episodes, num_generations) of one optimizer step on ``ranks`` trainer ranks."""
    per_rank = recipe_int(plan["recipe"], plan["overrides"], "per_device_train_batch_size", 1) * recipe_int(
        plan["recipe"], plan["overrides"], "gradient_accumulation_steps", 1
    )
    return per_rank * ranks, recipe_int(plan["recipe"], plan["overrides"], "num_generations", 8)


def recipe_scores_whitecircle(recipe: str) -> bool:
    """Whether ``recipe`` lists a ``source: whitecircle`` reward term; read without PyYAML, which the launching machine
    may lack."""
    text = (CHECKOUT / recipe).read_text(encoding="utf-8")
    return re.search(r"^\s*-?\s*source:\s*['\"]?whitecircle\b", text, re.M) is not None


def reject_layout(plan: dict) -> None:
    """Stop before anything starts when a GPU option leaves no trainer GPU, a full-coverage kind's step would not roll
    out every task, or the cap outlives Modal's timeout."""
    short = [g for g in GPUS if gpu_count(g) <= plan["servers"]]
    if short:
        raise SystemExit(
            f"{plan['recipe']} runs {plan['servers']} rollout server(s), so {short} leave no trainer GPU; "
            f"set GTM_MODAL_GPUS (e.g. B300:{plan['servers'] + 1})"
        )
    tasks = FULL_COVERAGE_TASKS.get(plan["kind"])
    for option in GPUS if tasks else []:
        episodes, generations = episodes_per_step(plan, gpu_count(option) - plan["servers"])
        if episodes != tasks * generations:
            raise SystemExit(
                f"{plan['kind']} rolls out all {tasks} tasks x {generations} samples = {tasks * generations} episodes "
                f"a step, and {option} gives {episodes} (per_device_train_batch_size x gradient_accumulation_steps x "
                f"{gpu_count(option) - plan['servers']} trainer ranks); TRL's RepeatSampler would drop the tasks past "
                f"{episodes // generations} each step. Use the GPU count the recipe's header names."
            )
    if recipe_scores_whitecircle(plan["recipe"]) and not plan["whitecircle"] and not plan["init_only"]:
        raise SystemExit(
            f"{plan['recipe']} has a whitecircle reward term, which reads {WHITECIRCLE_KEY}; set "
            f"GTM_MODAL_WHITECIRCLE=1 to attach the {WHITECIRCLE_SECRET} Modal secret"
        )
    if TIMEOUT_MIN > MODAL_MAX_TIMEOUT_MIN:
        raise SystemExit(f"GTM_MODAL_TIMEOUT_MIN={TIMEOUT_MIN} is over Modal's {MODAL_MAX_TIMEOUT_MIN} min limit")
    if plan["wall_cap_min"] + STOP_GRACE_MIN > TIMEOUT_MIN:
        raise SystemExit(
            f"--wall-cap-min {plan['wall_cap_min']} needs GTM_MODAL_TIMEOUT_MIN >= {plan['wall_cap_min'] + STOP_GRACE_MIN}"
            f" (now {TIMEOUT_MIN}), so the last log sync runs before Modal stops the container"
        )


def staged_summary() -> str:
    files = [p for p in CHECKOUT.rglob("*") if p.is_file() and not any_ignored(p.relative_to(CHECKOUT))]
    return f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB"


def any_ignored(rel: Path, tests: bool = False) -> bool:
    """Whether Modal's walk drops ``rel`` from the training stage (the tests stage when ``tests``): it prunes a
    directory the callable ignores, so check every prefix."""
    ignore = is_unstaged_for_tests if tests else is_unstaged
    return any(ignore(Path(*rel.parts[:i])) for i in range(1, len(rel.parts) + 1))


def log_plan(plan: dict) -> None:
    lines = [
        f"run {plan['run_name']} ({plan['kind']}), recipe {plan['recipe']}",
        f"image: {TRAINER_IMAGE} + {VLLM_IMAGE}:{VLLM_IMAGE_SITE} -> {VLLM_SITE}, /opt/vllm_patches, "
        "/opt/nccl_compat, /opt/gpt_oss_text_tool_parser.py, /opt/gpt_oss_reasoning_parser.py; "
        f"bucket uploader {HF_HUB_PIN} in {HF_SYNC_ENV}",
        f"vllm-python sets: {', '.join(VLLM_PROCESS_ENV)}; drops dist-packages dirs from LD_LIBRARY_PATH",
        f"GPU options in order (GTM_MODAL_GPUS): {GPUS}; {CPUS} CPU cores (GTM_MODAL_CPUS); Modal timeout "
        f"{TIMEOUT_MIN} min (GTM_MODAL_TIMEOUT_MIN); wall-clock cap {plan['wall_cap_min']} min, then exit {WALL_CAP_EXIT}",
        f"secrets: {HF_SECRET} (HF_TOKEN), {SEARCH_SECRET} ({', '.join(sorted(set(SEARCH_KEYS.values())))})"
        + (f", {WHITECIRCLE_SECRET} ({WHITECIRCLE_KEY}, GTM_MODAL_WHITECIRCLE=1)" if plan["whitecircle"] else "")
        + "; rollout servers get no search or White Circle key",
        f"checkout: {CHECKOUT} -> {CHECKOUT_MOUNT} -> copy at {CHECKOUT_COPY} ({staged_summary()})",
    ]
    if plan.get("env_set"):
        lines.append(env_set_summary(plan))
    for option in GPUS:
        total = gpu_count(option)
        trainer_ids = ",".join(str(i) for i in range(plan["servers"], total))
        episodes, generations = episodes_per_step(plan, total - plan["servers"])
        if plan["kind"] in EVAL_ONLY_KINDS:
            per_round = recipe_int(plan["recipe"], plan["overrides"], "eval_rollout_batch_size", 0)
            samples = recipe_int(plan["recipe"], plan["overrides"], "num_generations_eval", 1)
            work = (
                f"no training step (max_steps 0, num_train_epochs 0), the step-0 eval only: rounds of {per_round} "
                f"rows a trainer rank, {samples} samples a task"
            )
        else:
            max_steps = recipe_int(plan["recipe"], plan["overrides"], "max_steps", 0)
            work = (
                f"{episodes} episodes a step = {episodes // generations} tasks x {generations} samples, "
                f"through global step {max_steps}"
            )
        lines.append(
            f"on {option}: {plan['servers']} server(s) on GPU 0..{plan['servers'] - 1}, trainer on {trainer_ids}; {work}"
        )
    for i, (url, port) in enumerate(server_urls(plan["servers"])):
        lines.append(
            f"  CUDA_VISIBLE_DEVICES={i} {shlex.join(server_command('<recipe model>', HTTP_PORT + i, plan['max_model_len']))}"
        )
        if plan["init_only"]:
            lines.append(
                f"  CUDA_VISIBLE_DEVICES=<first trainer GPU> {shlex.join(init_command(url, port, plan['expect_transport']))}"
            )
    if plan["local_frozen_boards"]:
        lines.append(
            "frozen boards: the container's download of frozen_boards_repo replaces it in config.yaml as "
            "frozen_boards_dir (the snapshot of that commit), so no environment actor calls the Hub for it"
        )
    if not plan["init_only"]:
        nproc = gpu_count(GPUS[0]) - plan["servers"]
        overrides = list(plan["overrides"])
        if resume := plan.get("resume"):
            root = f"{DATA_ROOT}/runs/{resume['run']}/checkpoints"
            checkpoint = Path(root) / (resume["checkpoint"] or "checkpoint-<N>")
            overrides += resume_overrides(resume, checkpoint)
            what = (
                "a warm start: only the adapters load; step 0, a fresh optimizer, LR schedule and data position, "
                "and this recipe's dataset and max_steps"
                if resume["mode"] == "warm"
                else "an exact resume: step count, optimizer, LR schedule, RNG, data position and pending prefetch "
                "rounds continue, and max_steps counts from the source run's step 0"
            )
            which = resume["checkpoint"] or "the newest checkpoint-N with trainer_state.json, picked in the container"
            lines.append(f"resume from Volume halo-runs {root}/ ({which}): {what}")
        cmd = trainer_command(
            nproc, "<run>/config.yaml", f"{DATA_ROOT}/runs/{plan['run_name']}/checkpoints", overrides
        )
        lines.append(f"  CUDA_VISIBLE_DEVICES=<trainer GPUs> PYTHONPATH={CHECKOUT_COPY} {shlex.join(cmd)}")
        if scorer := SCORED_BY_KIND.get(plan["kind"]):
            lines.append(
                f"no eval in this run; score a checkpoint with: bash run.sh {scorer} --resume-run {plan['run_name']} "
                "--resume-checkpoint checkpoint-<N> --warm-start"
            )
    lines.append(f"logs and per-step completions: hf://buckets/{RUNS_BUCKET}/runs/{plan['run_name']}/ every {LOG_SYNC_S} s "
                 f"and at exit; Volume halo-runs /runs/{plan['run_name']}/ (checkpoints there only)")  # fmt: skip
    logger.info("\n".join(lines))


def launch(plan: dict, skip_prefetch: bool) -> None:
    reject_layout(plan)
    log_plan(plan)
    if not skip_prefetch:
        prefetch.remote((CHECKOUT / plan["recipe"]).read_text(encoding="utf-8"))
    status = train.remote(plan)
    if status != 0:
        raise SystemExit(status)


@app.local_entrypoint()
def check() -> None:
    """CPU only: builds the image and runs check_image."""
    status = check_image.remote()
    if status != 0:
        raise SystemExit(status)


@app.local_entrypoint()
def tests(paths: str = "", pytest_args: str = "") -> None:
    """CPU only, no GPU, TESTS_TIMEOUT_MIN cap: pytest on LINUX_TESTS (or --paths) in the trainer image."""
    if run_tests is None:
        raise SystemExit("the tests entrypoint needs GTM_MODAL_TESTS=1 when the app is imported; use run.sh tests")
    command = tests_command(paths, pytest_args)
    logger.info(f"tests: {shlex.join(command)}")
    status = run_tests.remote(command)
    if status != 0:
        raise SystemExit(status)


@app.local_entrypoint()
def init(
    wall_cap_min: int = 25, max_model_len: int = DEFAULT_MAX_MODEL_LEN, expect_transport: str = "p2p",
    skip_prefetch: bool = False,
) -> None:  # fmt: skip
    """Weight-sync preflight against each rollout server; no recipe model load, no rollouts, no search key."""
    launch(build_plan("init", wall_cap_min, max_model_len, expect_transport, ""), skip_prefetch)


@app.local_entrypoint()
def smoke(
    wall_cap_min: int = 120, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """5 steps of the ep1 recipe, a save at step 5, no eval, FA4, rows over SMOKE_ROW_CAP counted."""
    launch(
        build_plan(
            "smoke", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def overfit(
    wall_cap_min: int = 240, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """The one-server overfit32 recipe (config overfit32_v2), FA4: 1 server and 2 trainer ranks, so 3 GPUs a
    container (run.sh overfit sets GTM_MODAL_GPUS=B300:3 and GTM_MODAL_TIMEOUT_MIN=250 unless the shell does)."""
    launch(
        build_plan(
            "overfit", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def overfit8(
    wall_cap_min: int = 105, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """The overfit8 recipe (config overfit8), FA4: 1 server and 4 trainer ranks, all 8 tasks x 8 samples every step,
    30 steps (run.sh overfit8 sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=115 unless the shell does)."""
    launch(
        build_plan(
            "overfit8", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def overfit8h(
    wall_cap_min: int = 105, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """overfit8's layout and schedule on the hiring recipe (config overfit8_hiring, hiring_order_gate near): the 8
    hiring tasks x 8 samples every step (run.sh overfit8h sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=115
    unless the shell does)."""
    launch(
        build_plan(
            "overfit8h", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def overfit8e(
    wall_cap_min: int = 105, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """overfit8's tasks, layout and schedule graded with evidence_credit on and hiring_order_gate near (run.sh
    overfit8e sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=115 unless the shell does)."""
    launch(
        build_plan(
            "overfit8e", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def overfit1h(
    wall_cap_min: int = 40, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """overfit8e's layout and grading on one hiring task (config overfit1_hiring: HR3T-055 in 8 rows) with
    hiring_near_credit 0.25: 8 groups of 8 samples every step, 16 steps (run.sh overfit1h sets GTM_MODAL_GPUS=B300:5
    and GTM_MODAL_TIMEOUT_MIN=50 unless the shell does)."""
    launch(
        build_plan(
            "overfit1h", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def overfit8m(
    wall_cap_min: int = 90, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """overfit8e's layout on config overfit8_main (2 extracted hiring, 2 extracted team tech, funding, M&A, open stack,
    tech presence) with the job-board function filter, hiring_near_credit 0.25 and 30 turns: all 8 tasks x 8 samples
    every step, 25 steps (run.sh overfit8m sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=100 unless the shell
    does)."""
    launch(
        build_plan(
            "overfit8m", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def main(
    wall_cap_min: int = 600, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """The main arm: config main_arm (461 train tasks in a step-by-step schedule, 137 eval tasks), overfit8m's grading
    with the function filter per task and free funding and M&A extras a shown text backs inside the prompt's filters,
    20 turns, 150 steps, eval at 0 and every 50 (run.sh main sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=610
    unless the shell does). The cap allows about 165 s a step plus 4 eval passes and startup; past it, continue with
    --resume-run."""
    launch(
        build_plan("main", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set),
        skip_prefetch,
    )


@app.local_entrypoint()
def ttfs_eval(
    wall_cap_min: int = 90, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """Eval only: the 66 test tasks of config tt_fs_v3 x 3 samples at step 0, the main arm's grading plus
    gold_gated_share, team_unbacked_gold_credit 0.5 and amount_near_company, then no training step. 1 server and 1
    trainer rank, one eval round of 198 (--extra="--eval_rollout_batch_size=105 --max_concurrent_rollouts=105" for the
    two rounds of the 2026-12-09 base evals; run.sh ttfs_eval sets GTM_MODAL_GPUS=B300:2, GTM_MODAL_TIMEOUT_MIN=100 and
    GTM_MODAL_CPUS=64 unless the shell does). The base model without --resume-run; a checkpoint's adapters with --resume-run <run>
    --warm-start."""
    launch(
        build_plan(
            "ttfs_eval", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def main_eval(
    wall_cap_min: int = 120, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """Eval only: the 137 test tasks of config main_arm x 3 samples at step 0, hiring, M&A, open_stack and
    tech_presence graded as main grades them and team_tech and funding_screen as ttfs_eval does, then no training step.
    1 server and 1 trainer rank, two eval rounds (207 and 204) of the 411 episodes (run.sh main_eval sets
    GTM_MODAL_GPUS=B300:2, GTM_MODAL_TIMEOUT_MIN=130 and GTM_MODAL_CPUS=64 unless the shell does). The base model
    without --resume-run; a checkpoint's adapters with --resume-run <run> --warm-start."""
    launch(
        build_plan(
            "main_eval", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def ttfs(
    wall_cap_min: int = 100, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """GRPO on config tt_fs_v3 (a 150-step schedule of 8 tasks a step, read in order) from the base model, the main
    arm's layout and turns at learning rate 1e-5, graded as ttfs_eval grades plus progress_credit. No eval in the run;
    ttfs_eval scores its checkpoints. Stages stop early with --extra=--max_steps=N and continue with --resume-run. The defaults fit stage 1,
    20 steps at about 200 s plus startup (run.sh ttfs sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=110 unless
    the shell does); steps 20 to 50 take --wall-cap-min 140 in GTM_MODAL_TIMEOUT_MIN=150."""
    launch(
        build_plan("ttfs", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set),
        skip_prefetch,
    )


@app.local_entrypoint()
def mixed(
    wall_cap_min: int = 280, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """GRPO on config mixed_v1 (a 50-step schedule of 8 tasks a step, read in order: 3 hiring, 1 open_stack, 1
    tech_presence, 1 team_tech, 2 funding), ttfs's layout, grading and learning rate with 30 turns and count_near_shown
    on hiring. No eval in the run; mixed_eval scores its checkpoints. Meant to start from a ttfs checkpoint's adapters
    with --resume-run <run> --resume-checkpoint checkpoint-N --warm-start. The defaults allow about 300 s a step plus
    startup (run.sh mixed sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=290 unless the shell does)."""
    launch(
        build_plan(
            "mixed", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def mixed_eval(
    wall_cap_min: int = 150, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """Eval only: the 169 test tasks of config mixed_v1 x 3 samples at step 0, graded as mixed grades but without
    progress_credit, 30 turns, then no training step. 1 server and 1 trainer rank, three eval rounds (171, 171 and 165)
    of the 507 episodes (run.sh mixed_eval sets GTM_MODAL_GPUS=B300:2, GTM_MODAL_TIMEOUT_MIN=160 and GTM_MODAL_CPUS=64
    unless the shell does). The base model without --resume-run; a checkpoint's adapters with --resume-run <run>
    --warm-start."""
    launch(
        build_plan(
            "mixed_eval", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def discovery(
    wall_cap_min: int = 780, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """GRPO on config discovery_v1 (a 150-step schedule of 8 tasks a step, read in order), mixed's layout, grading and
    learning rate with clean_replayed_reasoning and fit_job_board_pages on and the training-only discovery, padding
    and repeat terms. No eval in the run; discovery_eval scores its checkpoints. Meant to start from a mixed checkpoint's adapters with
    --resume-run <run> --resume-checkpoint checkpoint-N --warm-start. The defaults allow about 300 s a step plus
    startup (run.sh discovery sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=790 unless the shell does)."""
    launch(
        build_plan(
            "discovery", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def discovery2(
    wall_cap_min: int = 780, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """discovery's run for 100 steps with the stronger training terms: larger repeat penalty, the refetch penalty and
    a larger padding penalty on open_stack. discovery_eval scores its checkpoints. Same layout and caps as discovery
    (run.sh discovery2 sets GTM_MODAL_GPUS=B300:5 and GTM_MODAL_TIMEOUT_MIN=790 unless the shell does)."""
    launch(
        build_plan(
            "discovery2", wall_cap_min, max_model_len, "", extra, resume_run, resume_checkpoint, warm_start, env_set
        ),
        skip_prefetch,
    )


@app.local_entrypoint()
def discovery_eval(
    wall_cap_min: int = 200, max_model_len: int = DEFAULT_MAX_MODEL_LEN, extra: str = "", skip_prefetch: bool = False,
    resume_run: str = "", resume_checkpoint: str = "", warm_start: bool = False, env_set: str = "",
) -> None:  # fmt: skip
    """Eval only: the DISCOVERY_EVAL_TASKS test tasks of config discovery_v1 x 3 samples at step 0, graded as
    mixed_eval grades with clean_replayed_reasoning and fit_job_board_pages on, 30 turns, then no training step. 1 server and 1 trainer rank,
    four eval rounds of at most 171 episodes (run.sh discovery_eval sets GTM_MODAL_GPUS=B300:2,
    GTM_MODAL_TIMEOUT_MIN=210 and GTM_MODAL_CPUS=64 unless the shell does). The base model without --resume-run; a
    checkpoint's adapters with --resume-run <run> --warm-start."""
    launch(
        build_plan(
            "discovery_eval",
            wall_cap_min,
            max_model_len,
            "",
            extra,
            resume_run,
            resume_checkpoint,
            warm_start,
            env_set,
        ),
        skip_prefetch,
    )


DEFAULT_CAPS = {
    "check": 30, "tests": TESTS_TIMEOUT_MIN, "init": 25, "smoke": 120, "overfit": 240, "overfit8": 105, "overfit8h": 105, "overfit8e": 105,
    "overfit1h": 40, "overfit8m": 90, "main": 600, "ttfs_eval": 90, "main_eval": 120, "ttfs": 100, "mixed": 280,
    "mixed_eval": 150, "discovery": 780, "discovery2": 780, "discovery_eval": 200,
}  # fmt: skip
# The GPUs and Modal timeout run.sh gives a kind when the shell sets no GTM_MODAL_GPUS or GTM_MODAL_TIMEOUT_MIN;
# --print-plan uses them the same way.
KIND_GPUS = {
    "overfit": "B300:3",
    "overfit8": "B300:5",
    "overfit8h": "B300:5",
    "overfit8e": "B300:5",
    "overfit1h": "B300:5",
    "overfit8m": "B300:5",
    "main": "B300:5",
    "ttfs_eval": "B300:2",
    "main_eval": "B300:2",
    "ttfs": "B300:5",
    "mixed": "B300:5",
    "mixed_eval": "B300:2",
    "discovery": "B300:5",
    "discovery2": "B300:5",
    "discovery_eval": "B300:2",
}
# The CPU cores run.sh gives a kind when the shell sets no GTM_MODAL_CPUS; the other kinds keep the default 16.
KIND_CPUS = {"ttfs_eval": 64, "main_eval": 64, "mixed_eval": 64, "discovery_eval": 64}
KIND_TIMEOUT_MIN = {
    "overfit": 250,
    "overfit8": 115,
    "overfit8h": 115,
    "overfit8e": 115,
    "overfit1h": 50,
    "overfit8m": 100,
    "main": 610,
    "ttfs_eval": 100,
    "main_eval": 130,
    "ttfs": 110,
    "mixed": 290,
    "mixed_eval": 160,
    "discovery": 790,
    "discovery2": 790,
    "discovery_eval": 210,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print a run's plan offline; launch with `modal run`.")
    parser.add_argument("--print-plan", choices=KINDS, required=True)
    parser.add_argument("--extra", default="", help="trainer overrides, as --extra on smoke and overfit")
    parser.add_argument("--resume-run", default="", help="start from this run's checkpoint on the Volume")
    parser.add_argument("--resume-checkpoint", default="", help="checkpoint-N of --resume-run (default: newest)")
    parser.add_argument("--warm-start", action="store_true", help="load only --resume-run's adapters into a new run")
    parser.add_argument(
        "--env-set",
        action="append",
        default=[],
        help="key=value environment_kwargs patches (repeatable, or comma-separated)",
    )
    parser.add_argument("--wall-cap-min", type=int, default=None, help="the wall-clock cap (default: the kind's)")
    parser.add_argument("--paths", default="", help="tests: test paths, space-separated (default LINUX_TESTS)")
    parser.add_argument("--pytest-args", default="", help="tests: extra pytest arguments")
    args = parser.parse_args()
    if "GTM_MODAL_GPUS" not in os.environ and args.print_plan in KIND_GPUS:
        GPUS = [KIND_GPUS[args.print_plan]]
    if "GTM_MODAL_TIMEOUT_MIN" not in os.environ and args.print_plan in KIND_TIMEOUT_MIN:
        TIMEOUT_MIN = KIND_TIMEOUT_MIN[args.print_plan]
    if "GTM_MODAL_CPUS" not in os.environ and args.print_plan in KIND_CPUS:
        CPUS = KIND_CPUS[args.print_plan]
    if args.print_plan == "check":
        logger.info(f"check: CPU container on {TRAINER_IMAGE} + {VLLM_IMAGE} pieces; runs check_image, no GPU")
    elif args.print_plan == "tests":
        files = [
            p for p in CHECKOUT.rglob("*") if p.is_file() and not any_ignored(p.relative_to(CHECKOUT), tests=True)
        ]
        logger.info(
            f"tests: CPU container (8 CPUs, 32 GiB, no GPU, no secret) on {TRAINER_IMAGE} + {', '.join(PYTEST_PINS)}; "
            f"Modal timeout {TESTS_TIMEOUT_MIN} min\n"
            f"checkout: {CHECKOUT} -> {CHECKOUT_MOUNT} -> copy at {CHECKOUT_COPY} "
            f"({len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB)\n"
            f"  cd {CHECKOUT_COPY} && PYTHONPATH={CHECKOUT_COPY} {shlex.join(tests_command(args.paths, args.pytest_args))}"
        )
    else:
        kind_plan = build_plan(
            args.print_plan, args.wall_cap_min or DEFAULT_CAPS[args.print_plan], DEFAULT_MAX_MODEL_LEN,
            "p2p" if args.print_plan == "init" else "", args.extra,
            args.resume_run, args.resume_checkpoint, args.warm_start, ",".join(args.env_set),
        )  # fmt: skip
        reject_layout(kind_plan)
        log_plan(kind_plan)
