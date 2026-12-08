# gtm_research on Modal

`gtm_research_modal.py` runs the first GPU stage of the gtm_research work on Modal H100s: two evals of the base model and two short training runs. It follows [Running Halo on Modal](../../../../../human-docs/modal.md): Halo's prebuilt images from ECR Public pinned to `1.3.0`, `.entrypoint([])`, the Volume `halo-runs` (v2) at `/mnt/halo`, `volume.commit()` before a function returns, and on the vLLM image Modal's client installed into the image with the image's `PYTHONPATH` kept.

The cookbook has no Modal recipe for environmental GRPO, because the rollout server runs on the vLLM image and the trainer on the training image. This file runs them as two functions that reach each other over Modal's private IPv6 network (`i6pn`), the way the HuggingFace Jobs recipe runs two jobs in one network group. The eval jobs use the same split: a GPU server and a CPU client that runs `eval.sh`. Both images run this checkout's code, mounted at `/opt/halo-gtm`, since the images' own Halo 1.3.0 has no `gtm_research`.

## Networking

Modal's [cluster networking guide](https://modal.com/docs/guide/private-networking) says i6pn traffic stays inside one workspace and that i6pn "is however region-scoped functionality": only i6pn containers in the same region reach each other, and `@modal.clustered` pins both region and cloud to keep its containers connected. Unpinned, our two probe containers resolved their addresses but the connection timed out. So every i6pn function here runs in `I6PN_REGION` (`us-east`) on `I6PN_CLOUD` (`oci`), set once at the top of the script. Region selection is on the Starter plan and bills 1.75x base price for a narrow region like `us-east`, 1.15x for a broad one like `us` ([region selection](https://modal.com/docs/guide/region-selection)); a broad region can still put the two sides in different narrow regions. The cloud pin is our reading of the clustered note, not a documented requirement, and it narrows H100 capacity; drop it if `net_probe` passes without it.

`net_probe` prints both containers' `MODAL_REGION`, `MODAL_CLOUD_PROVIDER`, i6pn IPv6 address and IPv4 addresses, then retries each port for 60 s, so a failing run still shows why. It also tries the listener's IPv4 addresses: Halo's weight-sync client resolves a server to IPv4 and its rendezvous store listens on IPv4 only (`halo/weight_sync/clients/base.py`, `halo/weight_sync/transport/rendezvous.py`), so the training jobs need an IPv4 path between the two containers, which the server's published `http://[ipv6]:8000` URL does not give them yet.

The eval jobs take `--transport tunnel` as a second path. The server exposes port 8000 through [`modal.forward`](https://modal.com/docs/guide/tunnels), a public HTTPS URL at no extra charge, and vLLM requires a random API key made for the run (`--api-key`); the client gets it as `VLLM_API_KEY`, which `eval_env.py` reads as its `--api_key` default. Nothing is pinned, so it runs at base price. The key guards vLLM's OpenAI routes under `/v1`; I have not checked whether it also guards `/health` and `/metrics`, so the script sends it to `/metrics` either way. `tunnel_probe` checks the same path on two CPU containers.

Training cannot use a tunnel: the trainer and each server dial each other for NCCL weight sync on port 51216, and a tunnel only exposes one container's port through Modal's relays. The way around that is one GPU container holding both stacks, with weight sync on localhost: `gtm_grpo_onebox.py`, below.

## Prerequisites

1. Modal installed and logged in, with Image Builder `2025.06` or newer:

   ```bash
   uv tool install modal
   modal setup
   export MODAL_IMAGE_BUILDER_VERSION=2025.06
   ```

2. Two Modal secrets, named by `HF_SECRET` and `SEARCH_SECRET` at the top of `gtm_research_modal.py`. Replace the placeholders with your own values; nothing in this folder holds a key.

   ```bash
   modal secret create huggingface HF_TOKEN=<your HF token, read access to the three datasets>
   modal secret create gtm-search TAVILY_API_KEY=<your Tavily key> LINKUP_PAUSE_API_KEY=<your Linkup Pause key> LINKUP_REWIND_API_KEY=<your Linkup Rewind key>
   ```

   The cookbook names its secret `huggingface-secret`; these jobs read `huggingface`. For an eval only the key of the provider you pick has to be valid; the training recipes search Linkup Pause and need `LINKUP_PAUSE_API_KEY`.

3. The three private HuggingFace datasets, built and uploaded by `publish_hf.sh` in gtm_bench:
   `subham8247/gtm-research-rl`, `subham8247/gtm-research-web-snapshot` and `subham8247/gtm-research-frozen-boards`.

## Commands

Run from this folder. Each job first checks on two CPU containers that its transport works (`net_probe` for i6pn, `tunnel_probe` for a tunnel), then downloads the model and the datasets to the Volume on CPU, then starts the GPUs.

| Command | GPUs | Hard timeout | Estimate at $3.95 per H100-hour |
|---|---|---|---|
| `modal run gtm_research_modal.py::net_probe` | none, 2 CPU containers in `us-east` | 10 min | under $0.01 |
| `modal run gtm_research_modal.py::tunnel_probe` | none, 2 CPU containers | 10 min | under $0.01 |
| `modal run gtm_research_modal.py::eval_smoke --transport tunnel` | 1 H100 (server) + CPU client | 45 min | about $3 |
| `modal run gtm_research_modal.py::eval_smoke` | 1 H100 (server) + CPU client, `us-east` | 45 min | about $5 |
| `modal run gtm_research_modal.py::eval_full --seed 0 --transport tunnel` | 1 H100 (server) + CPU client | 2 h 15 min | about $6 (cap $8.89) |
| `modal run gtm_research_modal.py::eval_full --seed 0` | 1 H100 (server) + CPU client, `us-east` | 2 h 15 min | about $10 (cap $15.55) |
| `modal run gtm_research_modal.py::train_smoke` | 2 H100 (server + trainer), `us-east` | 60 min | about $9 (cap $13.83) |
| `modal run gtm_research_modal.py::overfit32` | 4 H100 (2 servers + 2 trainers), `us-east` | 3 h 30 min | about $83, 12 GPU-hours (cap $97) |

Rows in `us-east` include the 1.75x region multiplier.

The task set comes from `../task_set.env` (`GTM_TASK_SET`, `GTM_EXT_TASK_SET`), which the dataset build, `eval.sh` and these jobs all read. `eval_smoke` runs 5 rows of the default config's test split, `eval_full` all of them, both in `replay-or-live` with the frozen job boards. `--search-provider linkup_pause` (or `linkup_rewind`) searches the Linkup Training platform instead of Tavily; the snapshot holds Tavily searches, so every Linkup search then goes live. `--config <GTM_EXT_TASK_SET>` evaluates the ext tasks instead; any other config name stops before a container starts. `eval_full` measures the wall time against the judges' 2-hour limit. `train_smoke` runs 5 steps of `gptoss-20b-gtm-research-lora-ep1.yaml` and saves at step 5. `overfit32` runs `gptoss-20b-gtm-research-lora-ep1-overfit32.yaml` as written, 60 steps.

## Stopping a run

Ctrl-C in the terminal that started it stops the local entrypoint, which cancels the server. To stop a detached or orphaned run:

```bash
modal app list                       # find halo-gtm-research
modal app stop halo-gtm-research     # stops every container of the app
```

## Reading results

The eval jobs print the wall time and the generated tokens per second (from the server's `vllm:generation_tokens_total`). Scores, per-family means and trajectories are on the Volume:

```bash
modal volume ls halo-runs /eval/gtm-research
modal volume get halo-runs /eval/gtm-research ./gtm-research-eval
```

`<model>__default__<provider>__seed<n>.json` holds the scores bucketed by family and `.trajectories.jsonl` the episodes. The training jobs print their output directory, `/checkpoints/<name>-<run id>`, which `modal volume get` downloads the same way.

## gtm_grpo_onebox.py on Blackwell

`gtm_grpo_onebox.py` runs environmental GRPO for gpt-oss-20b in one Modal container. vLLM gets GPU 0 and the trainer gets the rest (two ranks for the overfit recipe, `gptoss-20b-gtm-research-lora-ep1-overfit32-onebox.yaml`, on 3 GPUs), and weights sync over NCCL on localhost. The image follows "Online and environmental GRPO" in `human-docs/modal.md` from Halo PR #447: the `blackwell-1.3.0` trainer image, plus the `vllm-0.32.0-1.3.0` image's packages copied into `/opt/vllm-env`. The vLLM patches, the NCCL pickle shim and both gpt-oss parser plugins go under `/opt`. A `vllm-python` wrapper restores the vLLM image's own environment (`PYTHONPATH`, `PYTHONSAFEPATH`, `VLLM_NCCL_SO_PATH` and the three `VLLM_*` flags). It also drops the trainer image's `dist-packages` folders from `LD_LIBRARY_PATH`, so vLLM's torch can't load the trainer's libraries.

The server flags are `hf_jobs/server.sh`'s training ones with `--max-model-len 65536`. The run itself is `hf_jobs/trainer.sh`'s.

Launch with the `ner` pyenv interpreter, which has Modal 1.7.0 and your `modal token`. `halo-gtm/.venv` has no Modal. It uses the same two secrets as `gtm_research_modal.py`, and the `HF_TOKEN` in `huggingface` needs write access to the runs bucket.

```bash
cd examples/grpo/environmental/gtm-research/modal
PY=~/.pyenv/versions/ner/bin/python
export MODAL_IMAGE_BUILDER_VERSION=2025.06
$PY gtm_grpo_onebox.py --print-plan smoke          # offline: image, GPU options, commands, secret names
$PY -m modal run gtm_grpo_onebox.py::check         # CPU only
$PY -m modal run gtm_grpo_onebox.py::init
$PY -m modal run gtm_grpo_onebox.py::smoke
GTM_MODAL_GPUS=B300:3 GTM_MODAL_TIMEOUT_MIN=250 $PY -m modal run gtm_grpo_onebox.py::overfit   # bash run.sh overfit sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 $PY -m modal run gtm_grpo_onebox.py::overfit8  # bash run.sh overfit8 sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 $PY -m modal run gtm_grpo_onebox.py::overfit8h # bash run.sh overfit8h sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 $PY -m modal run gtm_grpo_onebox.py::overfit8e # bash run.sh overfit8e sets both
```

`overfit8` runs `gptoss-20b-gtm-research-lora-ep1-overfit8-onebox.yaml`: config `overfit8`, 1 server and 4 trainer ranks on 5 B300s, 30 steps of 64 episodes, every one of the 8 tasks with 8 samples in every step. TRL's `RepeatSampler` keeps only whole chunks of `episodes per step / num_generations` rows per pass over the dataset, so with 8 rows a step covers all 8 only at 64 episodes; the launcher refuses a GPU count that gives anything else, and `--print-plan` prints each option's episodes and tasks per step. The recipe sets `slice_by_task`, so each step logs `task/<task_id>/reward`, `/count` and `/solve_rate`, and the log sync writes them to `per_task_rewards.csv` beside `metrics.log`; `adapter_norm_steps: 1` logs `adapter/*` norms every step. `--print-plan overfit`, `--print-plan overfit8`, `--print-plan overfit8h` and `--print-plan overfit8e` use the GPUs and timeout `run.sh` would set when the shell sets none.

`overfit8h` is `overfit8` with `gptoss-20b-gtm-research-lora-ep1-overfit8-hiring-onebox.yaml`: config `overfit8_hiring` (the 8 hiring tasks of overfit32_v2) and `hiring_order_gate: near`, with the same layout, schedule and coverage check. It logs `family/<family>/hiring_order` and `/hiring_count_credit` beside the per-task rewards.

`overfit8e` is `overfit8` with `gptoss-20b-gtm-research-lora-ep1-overfit8-evidence-onebox.yaml`: the same config `overfit8`, layout, schedule and coverage check, graded with `evidence_credit: on` and `hiring_order_gate: near`. It also logs `family/<family>/supported_items`, `/unsupported_extras` and `/evidence_credit`.

Run the cheap checks in this order, and stop at the first failure:

1. `check` builds the image and runs `check_image` on CPU. It checks that the vLLM env imports its own torch and vLLM, that the pickle shim re-exports vLLM's `ncclUniqueId`, that both sides carry the same `nvidia-nccl-cu13` version, that the parser plugins and the pinned `libnccl.so.2` exist, and that the checkout's `gtm_research` imports in the trainer image. No GPU is billed.
2. `init` starts the server on GPU 0 and runs `scripts/profiling/weight_sync_transport.py --expect p2p` from GPU 1. It forms the group, pushes one tensor unchanged and fails unless NCCL picked P2P. Its cap is 25 min. `--expect-transport ""` drops the gate, and `shm` accepts shared memory.
3. `smoke` runs 5 steps with a save at step 5, no eval (`--eval_strategy=no` and `--eval_on_start=false`, since the recipe's `eval_on_start` runs one even with no strategy), `--max_train_row_tokens=65536` (so no row is dropped) and `--attn_implementation=flash_attention_4` (the recipe pins `eager` for Hopper). Its cap is 120 min.

Every entrypoint first downloads the recipe's model, datasets and frozen boards into the Volume's HF cache on a CPU container (`--skip-prefetch` skips it). `--wall-cap-min` sets the wall-clock cap. When the cap passes, the function stops the trainer and the servers, syncs the logs and exits 124.

`--extra=--key=value` passes trainer overrides through. For example, `--extra=--merge_expert_lora_on_save=false` makes a smoke save a standalone adapter instead of the 42 GB merged checkpoint. Use the `=` form, since a bare `--extra --key=value` is read as a flag.

GPU options and Modal's timeout are fixed when the app is defined, so they come from the shell: `GTM_MODAL_GPUS` (default `B300:2`; a list is tried in order. Training does not run on a B200: the image's FlashAttention-4 backward has no kernel for it) and `GTM_MODAL_TIMEOUT_MIN` (default 240, at least the cap plus 10). `run.sh overfit` defaults them to `B200:3,B300:3` and 250 for the overfit's 240 min cap, unless the shell sets them. The launch refuses a GPU option that leaves no trainer GPU. `modal run` builds images before a local entrypoint runs, so the offline dry run is `--print-plan` and not a flag on the entrypoints.

Logs go to `hf://buckets/subham8247/gtm-research-runs/runs/<run name>/` every 180 s and at exit, in the HF runs' layout: `train.log`, `metrics.log` (`trainer.sh`'s grep), `trainer_gpu.csv`, `server_gpu.csv`, `config.yaml` and `init_check.log`. The two GPU CSVs are one `nvidia-smi -l 1` over every GPU, split by index, so the server's rows are GPU 0 and not a separate machine. The run also writes `server.log`, `gpu.csv`, `preflight.txt` (GPUs, NVLink topology, `/dev/shm` and disk, memory) and `status.json` (exit code, reason, wall minutes). Every file is also copied to the Volume at `/runs/<run name>/`. Each sync also uploads the per-step completion parquets the trainer wrote since the last one to `completions/completions_<step>/rank<r>.parquet` under the same bucket folder. Checkpoints go only to the Volume, at `/runs/<run name>/checkpoints`.

Untested, since nothing here has run on Modal yet:

- The image build: the `COPY --from` of the vLLM image's `dist-packages` into a venv on the Blackwell image, the `LD_LIBRARY_PATH` filter, and the `uv pip install` of `huggingface_hub==2.6.0` (the version with bucket uploads) into `/opt/hf-sync`.
- vLLM's CUDA 13 wheels on the NGC CUDA of the Blackwell image and Modal's driver.
- NCCL picking P2P between two processes that each see one GPU.
- `/dev/shm` size for Ray and NCCL. `preflight.txt` records it.
- FA4 memory on gpt-oss-20b rows of 32k tokens and longer. The smoke caps rows at 16k.
- How fast both processes load the model from the Volume's HF cache, and the Volume's room and speed for 42 GB merged saves (`save_total_limit: 4` keeps up to four).
- The bucket upload with the `HF_TOKEN` from the `huggingface` secret.
