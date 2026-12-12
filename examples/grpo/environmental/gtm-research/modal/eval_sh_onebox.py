"""The judges' path on Modal: one GPU container serves the model with vLLM and runs eval.sh itself, once per seed,
the way a judge reruns a submission (only --model and --seed change). Nothing here replaces eval.sh's settings; any
extra eval.sh flag goes through --extra and is printed in the plan.

    python eval_sh_onebox.py --print-plan smoke                       # the plan, offline, no Modal login
    bash run_eval_sh.sh smoke                                         # base model, first 10 test rows, seed 0
    bash run_eval_sh.sh smoke --adapter-run <run> --adapter-checkpoint checkpoint-80
    bash run_eval_sh.sh full                                          # base model, every test row, seeds 0,1,2
    bash run_eval_sh.sh full --adapter-run <run> --adapter-checkpoint checkpoint-80

An adapter checkpoint on the Volume (GTM_MODAL_VOLUME, default halo-runs; /runs/<run>/checkpoints/checkpoint-N) is merged into the base with
scripts/after_training/merge_peft_adapters.py first, since a gpt-oss expert-LoRA adapter is folded by the streaming
merge and not served by vLLM's --enable-lora; the merged copy is what a judge would download from the Hub.
The seeds run as concurrent eval.sh processes against the one server; their shared snapshot cache is safe to share
(atomic writes). Only LINKUP_PAUSE_API_KEY and HF_TOKEN reach eval.sh: every other search or render key is dropped,
so a run that needed one fails instead of quietly using it.
Results: Volume halo-runs /runs/<run name>/ (eval.sh's JSON and trajectories per seed, server.log, summary.json).
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import modal

# gtm_grpo_onebox.py holds the image (Blackwell trainer image plus the vLLM image's packages), the Volume, the secrets
# and the server flags; in the container this file is alone, and the checkout copy of that module is in the image.
_IN_IMAGE = Path("/opt/halo-gtm-src/examples/grpo/environmental/gtm-research/modal")
sys.path.insert(0, str(Path(__file__).resolve().parent if modal.is_local() else _IN_IMAGE))
import gtm_grpo_onebox as box  # noqa: E402

BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
EVAL_SH = "examples/grpo/environmental/gtm-research/eval.sh"
GPU = os.environ.get("EVAL_SH_GPU", "B300")
SMOKE_TIMEOUT_MIN = 75
FULL_TIMEOUT_MIN = 330
# The keys eval.sh may see; the search secret also carries Tavily and Rewind keys, which this path must not need.
KEPT_KEYS = {"LINKUP_PAUSE_API_KEY", "HF_TOKEN"}
DROPPED_KEYS = {
    *box.SEARCH_KEYS.values(),
    "JINA_API_KEY",
    "FIRECRAWL_API_KEY",
    "LINKUP_API_KEY",
    "OPENROUTER_API_KEY",
    "WHITECIRCLE_API_KEY",
} - KEPT_KEYS
# The flags of the launcher's server that only weight sync and routing replay use; an eval server leaves them out.
TRAINING_ONLY_FLAGS = {"--weight-transfer-config": 1, "--enable-return-routed-experts": 0}

app = modal.App("halo-gtm-eval-sh-onebox")


def eval_server_command(model: str, served_name: str, max_model_len: int) -> list[str]:
    """The launcher's server command without its training-only flags, serving ``model`` as ``served_name``."""
    cmd = box.server_command(model, box.HTTP_PORT, max_model_len)
    out: list[str] = []
    skip = 0
    for arg in cmd:
        if skip:
            skip -= 1
            continue
        if arg in TRAINING_ONLY_FLAGS:
            skip = TRAINING_ONLY_FLAGS[arg]
            continue
        out.append(arg)
    out += ["--served-model-name", served_name]
    if model != BASE_MODEL:
        out += ["--tokenizer", BASE_MODEL]
    return out


def eval_sh_command(served_name: str, seed: int, num_examples: int, extra: list[str]) -> list[str]:
    cmd = ["bash", EVAL_SH, "--model", served_name, "--seed", str(seed)]
    if num_examples:
        cmd += ["--num_examples", str(num_examples)]
    return cmd + extra


def summarize(trajectories: Path) -> dict:
    """Per seed: eval.sh's own headline (mean reward, which carries the tool and turn prices and signed scores) and
    the launcher's objective, max(0, score) averaged, read from each episode's gtm_grade."""
    rewards, objectives, scores, misses, frozen, faults = [], [], [], 0, 0, 0
    for line in trajectories.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("type") != "episode":
            continue
        if rec.get("generation_error"):
            faults += 1
            continue
        info = rec.get("info") or {}
        score = float((info.get("gtm_grade") or {}).get("score", 0.0))
        rewards.append(float(rec.get("reward") or 0.0))
        scores.append(score)
        objectives.append(max(0.0, score))
        misses += int(info.get("snapshot_misses") or 0)
        frozen += int(info.get("frozen_board_answers") or 0)

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "episodes": len(rewards),
        "driver_faults": faults,
        "mean_reward": mean(rewards),
        "mean_objective": mean(objectives),
        "mean_score": mean(scores),
        "snapshot_misses": misses,
        "frozen_board_answers": frozen,
    }


def build_plan(
    kind: str, seeds: str, num_examples: int, adapter_run: str, adapter_checkpoint: str, extra: str, max_model_len: int
) -> dict:
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    if not seed_list:
        raise SystemExit("--seeds names no seed")
    if bool(adapter_run) != bool(adapter_checkpoint):
        raise SystemExit("--adapter-run and --adapter-checkpoint go together")
    if adapter_run and not box.RESUME_RUN_NAME.fullmatch(adapter_run):
        raise SystemExit(f"--adapter-run takes a run name under the Volume's /runs, got {adapter_run!r}")
    if adapter_checkpoint and not box.CHECKPOINT_NAME.fullmatch(adapter_checkpoint):
        raise SystemExit(f"--adapter-checkpoint takes checkpoint-N, got {adapter_checkpoint!r}")
    served = f"{adapter_run}-{adapter_checkpoint}" if adapter_run else BASE_MODEL
    extra_args = shlex.split(extra)
    for owned in ("--model", "--seed"):
        if owned in extra_args:
            raise SystemExit(f"{owned} is set by the plan, not --extra")
    return {
        "kind": kind,
        "run_name": box.run_name(f"evalsh-{kind}"),
        "seeds": seed_list,
        "num_examples": num_examples,
        "adapter": {"run": adapter_run, "checkpoint": adapter_checkpoint} if adapter_run else None,
        "served_name": served,
        "extra": extra_args,
        "max_model_len": max_model_len,
    }


def log_plan(plan: dict) -> None:
    timeout = SMOKE_TIMEOUT_MIN if plan["kind"] == "smoke" else FULL_TIMEOUT_MIN
    model = "<merged copy>" if plan["adapter"] else BASE_MODEL
    lines = [
        f"run {plan['run_name']}: 1 x {GPU}, {timeout} min cap, image {box.TRAINER_IMAGE} + {box.VLLM_IMAGE} pieces",
        f"model: {plan['served_name']}"
        + (
            f" (merge of Volume {box.VOLUME_NAME} /runs/{plan['adapter']['run']}/checkpoints/{plan['adapter']['checkpoint']}"
            f" into {BASE_MODEL})"
            if plan["adapter"]
            else ""
        ),
        f"server: {shlex.join(eval_server_command(model, plan['served_name'], plan['max_model_len']))}",
        *(
            f"seed {s}: VLLM_SERVER_URL=http://127.0.0.1:{box.HTTP_PORT} "
            f"{shlex.join(eval_sh_command(plan['served_name'], s, plan['num_examples'], plan['extra']))}"
            for s in plan["seeds"]
        ),
        f"keys passed to eval.sh: {', '.join(sorted(KEPT_KEYS))}; dropped: {', '.join(sorted(DROPPED_KEYS))}",
        f"results: Volume {box.VOLUME_NAME} /runs/{plan['run_name']}/",
    ]
    box.logger.info("\n".join(lines))


def run_in_container(plan: dict) -> int:
    started = time.monotonic()
    out_dir = Path(box.DATA_ROOT) / "runs" / plan["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    local = Path(box.LOCAL_ROOT) / "evalsh" / plan["run_name"]
    local.mkdir(parents=True, exist_ok=True)
    server = None
    evals: list[subprocess.Popen] = []
    status: dict = {"exit": 1, "reason": "did not start"}
    try:
        box.stage_checkout()
        if not os.environ.get("LINKUP_PAUSE_API_KEY"):
            raise RuntimeError(f"LINKUP_PAUSE_API_KEY is not in the {box.SEARCH_SECRET} secret")
        env = {k: v for k, v in os.environ.items() if k not in DROPPED_KEYS}
        env["PYTHONPATH"] = ":".join(filter(None, [box.CHECKOUT_COPY, os.environ.get("PYTHONPATH")]))
        model = BASE_MODEL
        if plan["adapter"]:
            adapter = (
                Path(box.DATA_ROOT) / "runs" / plan["adapter"]["run"] / "checkpoints" / plan["adapter"]["checkpoint"]
            )
            if not (adapter / box.TRAINER_STATE_FILE).is_file():
                raise RuntimeError(f"{adapter} has no {box.TRAINER_STATE_FILE}: missing or unfinished save")
            merged = Path(box.LOCAL_ROOT) / "merged" / plan["served_name"]
            merge = [
                "python3", "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", str(adapter), "--output_dir", str(merged),
            ]  # fmt: skip
            box.logger.info(f"merging: {shlex.join(merge)}")
            t0 = time.monotonic()
            with (local / "merge.log").open("w") as log:
                subprocess.run(merge, env=env, cwd=box.CHECKOUT_COPY, check=True, stdout=log, stderr=subprocess.STDOUT)
            box.logger.info(f"merged in {(time.monotonic() - t0) / 60:.1f} min")
            model = str(merged)
        cmd = eval_server_command(model, plan["served_name"], plan["max_model_len"])
        box.logger.info(f"server: {shlex.join(cmd)}")
        server_env = {**env, "CUDA_VISIBLE_DEVICES": box.visible_gpus()[0]}
        server_env.pop("LINKUP_PAUSE_API_KEY", None)
        server = box.start(cmd, server_env, "/", local / "server.log", echo=False)
        url = f"http://127.0.0.1:{box.HTTP_PORT}"
        if failure := box.wait_healthy(url, server, time.monotonic() + box.SERVER_WAIT_MIN * 60):
            raise RuntimeError(failure)
        eval_env = {**env, "VLLM_SERVER_URL": url, "HALO_DATA_ROOT": str(local)}
        for seed in plan["seeds"]:
            cmd = eval_sh_command(plan["served_name"], seed, plan["num_examples"], plan["extra"])
            box.logger.info(f"seed {seed}: {shlex.join(cmd)}")
            evals.append(box.start(cmd, eval_env, box.CHECKOUT_COPY, local / f"eval_seed{seed}.log", echo=True))
        codes = []
        for proc in evals:
            while proc.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"the vLLM server exited with {server.returncode} during the eval")
                time.sleep(10)
            codes.append(proc.returncode)
        summary = {}
        for seed in plan["seeds"]:
            found = sorted((local / "eval" / "gtm-research").glob(f"*__seed{seed}*.trajectories.jsonl"))
            summary[str(seed)] = summarize(found[-1]) if found else {"error": "no trajectories file"}
        objectives = [s["mean_objective"] for s in summary.values() if s.get("mean_objective") is not None]
        summary["mean_objective_over_seeds"] = sum(objectives) / len(objectives) if objectives else None
        (local / "summary.json").write_text(json.dumps(summary, indent=2))
        box.logger.info(json.dumps(summary, indent=2))
        status = {"exit": max(codes), "reason": f"eval.sh exit codes {codes}"}
    except Exception as exc:
        status = {"exit": 1, "reason": f"{type(exc).__name__}: {exc}"}
        box.logger.exception("run failed")
    finally:
        for proc in evals:
            box.stop(proc)
        box.stop(server)
        status["wall_min"] = (time.monotonic() - started) / 60
        (local / "status.json").write_text(json.dumps(status))
        subprocess.run(["cp", "-r", f"{local}/.", str(out_dir)], check=False)
        box.volume.commit()
        box.logger.info(f"{plan['run_name']}: {status}; results in Volume {box.VOLUME_NAME} /runs/{plan['run_name']}/")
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
    return run_in_container(plan)


@app.function(timeout=FULL_TIMEOUT_MIN * 60, **_FUNCTION)
def run_full(plan: dict) -> int:
    return run_in_container(plan)


@app.local_entrypoint()
def smoke(
    seeds: str = "0",
    num_examples: int = 10,
    adapter_run: str = "",
    adapter_checkpoint: str = "",
    extra: str = "",
    max_model_len: int = box.DEFAULT_MAX_MODEL_LEN,
) -> None:
    plan = build_plan("smoke", seeds, num_examples, adapter_run, adapter_checkpoint, extra, max_model_len)
    log_plan(plan)
    box.require_secrets([box.HF_SECRET, box.SEARCH_SECRET])
    if code := run_smoke.remote(plan):
        raise SystemExit(code)


@app.local_entrypoint()
def full(
    seeds: str = "0,1,2",
    adapter_run: str = "",
    adapter_checkpoint: str = "",
    extra: str = "",
    max_model_len: int = box.DEFAULT_MAX_MODEL_LEN,
) -> None:
    plan = build_plan("full", seeds, 0, adapter_run, adapter_checkpoint, extra, max_model_len)
    log_plan(plan)
    box.require_secrets([box.HF_SECRET, box.SEARCH_SECRET])
    if code := run_full.remote(plan):
        raise SystemExit(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print a run's plan offline; launch with run_eval_sh.sh.")
    parser.add_argument("--print-plan", choices=("smoke", "full"), required=True)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument("--adapter-run", default="")
    parser.add_argument("--adapter-checkpoint", default="")
    parser.add_argument("--extra", default="")
    parser.add_argument("--max-model-len", type=int, default=box.DEFAULT_MAX_MODEL_LEN)
    a = parser.parse_args()
    seeds = a.seeds or ("0" if a.print_plan == "smoke" else "0,1,2")
    n = a.num_examples if a.print_plan == "smoke" else 0
    log_plan(build_plan(a.print_plan, seeds, n, a.adapter_run, a.adapter_checkpoint, a.extra, a.max_model_len))
