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

Launch with the `ner` pyenv interpreter, which has Modal 1.7.0 and your `modal token`. `halo-gtm/.venv` has no Modal. It uses the same two secrets as `gtm_research_modal.py`, and the `HF_TOKEN` in `huggingface` needs write access to the runs bucket. A recipe with a `source: whitecircle` reward term also needs `GTM_MODAL_WHITECIRCLE=1` in the launching shell, which attaches a third secret, `whitecircle` (`modal secret create whitecircle WHITECIRCLE_API_KEY=<your key>`), to the trainer only; the launcher refuses such a recipe without the switch.

```bash
cd examples/grpo/environmental/gtm-research/modal
PY=~/.pyenv/versions/ner/bin/python
export MODAL_IMAGE_BUILDER_VERSION=2025.06
$PY gtm_grpo_onebox.py --print-plan smoke          # offline: image, GPU options, commands, secret names
$PY -m modal run gtm_grpo_onebox.py::check         # CPU only
GTM_MODAL_TESTS=1 $PY -m modal run gtm_grpo_onebox.py::tests   # CPU only: the Linux-only tests; bash run.sh tests sets it
$PY -m modal run gtm_grpo_onebox.py::init
$PY -m modal run gtm_grpo_onebox.py::smoke
GTM_MODAL_GPUS=B300:3 GTM_MODAL_TIMEOUT_MIN=250 $PY -m modal run gtm_grpo_onebox.py::overfit   # bash run.sh overfit sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 $PY -m modal run gtm_grpo_onebox.py::overfit8  # bash run.sh overfit8 sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 $PY -m modal run gtm_grpo_onebox.py::overfit8h # bash run.sh overfit8h sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=115 $PY -m modal run gtm_grpo_onebox.py::overfit8e # bash run.sh overfit8e sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=50 $PY -m modal run gtm_grpo_onebox.py::overfit1h  # bash run.sh overfit1h sets both
GTM_MODAL_GPUS=B300:5 GTM_MODAL_TIMEOUT_MIN=100 $PY -m modal run gtm_grpo_onebox.py::overfit8m # bash run.sh overfit8m sets both
```

`overfit8` runs `gptoss-20b-gtm-research-lora-ep1-overfit8-onebox.yaml`: config `overfit8`, 1 server and 4 trainer ranks on 5 B300s, 30 steps of 64 episodes, every one of the 8 tasks with 8 samples in every step. TRL's `RepeatSampler` keeps only whole chunks of `episodes per step / num_generations` rows per pass over the dataset, so with 8 rows a step covers all 8 only at 64 episodes; the launcher refuses a GPU count that gives anything else, and `--print-plan` prints each option's episodes and tasks per step. The recipe sets `slice_by_task`, so each step logs `task/<task_id>/reward`, `/count` and `/solve_rate`, and the log sync writes them to `per_task_rewards.csv` beside `metrics.log`; `adapter_norm_steps: 1` logs `adapter/*` norms every step. `--print-plan overfit`, `--print-plan overfit8`, `--print-plan overfit8h`, `--print-plan overfit8e`, `--print-plan overfit1h` and `--print-plan overfit8m`, `--print-plan main`, `--print-plan ttfs_eval`, `--print-plan main_eval`, `--print-plan ttfs`, `--print-plan mixed` and `--print-plan mixed_eval` use the GPUs and timeout `run.sh` would set when the shell sets none.

`overfit8h` is `overfit8` with `gptoss-20b-gtm-research-lora-ep1-overfit8-hiring-onebox.yaml`: config `overfit8_hiring` (the 8 hiring tasks of overfit32_v2) and `hiring_order_gate: near`, with the same layout, schedule and coverage check. It logs `family/<family>/hiring_order` and `/hiring_count_credit` beside the per-task rewards.

`overfit8e` is `overfit8` with `gptoss-20b-gtm-research-lora-ep1-overfit8-evidence-onebox.yaml`: the same config `overfit8`, layout, schedule and coverage check, graded with `evidence_credit: on` and `hiring_order_gate: near`. It also logs `family/<family>/supported_items`, `/unsupported_extras` and `/evidence_credit`.

`overfit1h` is `overfit8e`'s layout and grading on `gptoss-20b-gtm-research-lora-ep1-overfit1-hiring-onebox.yaml`: config `overfit1_hiring`, one hiring_rank task (HR3T-055) in 8 rows with the same `task_id`, so each step rolls it out as 8 groups of 8 and `task/HR3T-055/*` covers all 64 episodes. It sets `hiring_near_credit: 0.25`, runs 16 steps and has a 40 min wall cap in a 50 min Modal timeout.

`overfit8m` is `overfit8e`'s layout on `gptoss-20b-gtm-research-lora-ep1-overfit8-main-onebox.yaml`: config `overfit8_main` (2 extracted hiring, 2 extracted team tech, funding, M&A, open stack, tech presence; halo-gtm `data/proposed_overfit8_main/README.md`), graded as `overfit1h` grades, with `job_board_function_filter: true` and `max_turns: 30`. The recipe keeps the 16 most recent tool results whole and ends research at a 42,000-token prompt so 30 turns fit the 65,536-token window. It runs 25 steps and has a 90 min wall cap in a 100 min Modal timeout.

`main` is `overfit8e`'s layout on `gptoss-20b-gtm-research-lora-ep1-main-onebox.yaml`: config `main_arm` (halo-gtm `data/proposed_main_arm/README.md`), whose train split lays out 8 tasks a step (1 hiring, 3 team tech, 1 each of funding, M&A, open stack, tech presence) and is read in order (`shuffle_dataset: false`). It grades as `overfit8m` does, with `job_board_function_filter: per_task`, `neutral_backed_extras` for funding and M&A under `neutral_extra_backing: prompt_filters` and `max_turns: 20`, runs 150 steps with a checkpoint every step, and evaluates the 137-task test split at step 0 and every 50 steps (4 passes). Its wall cap is 600 min in a 610 min Modal timeout; past the cap, continue with `--resume-run`. `data/proposed_main_arm/build/check_step_mix.py` in halo-gtm checks that every step held one round of the schedule.

`ttfs_eval` scores a model and trains nothing. It runs `gptoss-20b-gtm-research-lora-ep1-ttfs-eval-onebox.yaml` on 2 B300s, 1 server and 1 trainer rank: the 66 test tasks of config `tt_fs_v3` (36 team_tech, 30 funding_screen) with 3 samples each, graded as `main` grades plus `gold_gated_share` on team_tech, team_tech_norm and funding_screen, `team_unbacked_gold_credit: 0.5` and `amount_near_company` on funding_screen. The 198 episodes run in one round of up to 210 at step 0 (`eval_on_start`); the base evals of 2026-12-09 ran two rounds of 105, which `--extra="--eval_rollout_batch_size=105 --max_concurrent_rollouts=105"` repeats. `max_steps: 0` with `num_train_epochs: 0` leaves the Trainer no epoch to run, so it ends after that eval with no rollout, gradient step or save. Without `--resume-run` it scores the base model; `--resume-run <run> --warm-start` scores that run's adapters (a GRPO run or a `gtm_sft_onebox.py` run), and the launcher refuses `--resume-run` without `--warm-start` for this kind. Each episode lands in `completions/completions_00000_eval/rank00.parquet` under the run's bucket folder, with `prompt`, `completion`, `environment_reward`, `reward_components` and `reward_details` but no `task_id`; join on `prompt` against the config's test split for the task and family. The eval line in `train.log` also carries `eval_family/<family>/*` and, since the recipe sets `slice_by_task`, `eval_task/<task_id>/*`. Three settings shorten the run, all for this kind alone. The recipe sets `eval_skip_scoring_forward`, so the trainer scores the round from its rewards and runs no log-prob recompute or loss forward over its turn rows; `eval_loss` then reads 0 and `eval_sampling/*` and `eval_logps/*` drop out of the eval line, while the rewards, slices and completions parquet are as before. `run.sh ttfs_eval` asks Modal for 64 CPU cores (`GTM_MODAL_CPUS`, 16 for every other kind), as the start of the 96 environment actors is CPU-bound. The container's download of `frozen_boards_repo` replaces it in `config.yaml` as `frozen_boards_dir`, the snapshot directory of the commit it fetched, so no actor asks the Hub for the repo on its first job-board call; the boards load through the same reader from the same files.

`main_eval` is `ttfs_eval` on the main arm's test split. It runs `gptoss-20b-gtm-research-lora-ep1-main-eval-onebox.yaml` on the same 2 B300s and 64 CPU cores: the 137 test tasks of config `main_arm` (72 hiring_rank_range, 14 mna_screen, 9 open_stack, 8 tech_presence_v2, 19 team_tech, 15 funding_screen) with 3 samples each, 411 episodes in two rounds of 207 and 204. Hiring, M&A, open_stack and tech_presence grade as `main` grades them, and team_tech and funding_screen as `ttfs_eval` grades them, so a `ttfs` checkpoint scored here shows whether training on those two families moved the other four. No `progress_credit`. Everything else works as for `ttfs_eval`: no training step, `--resume-run <run> --warm-start` to score adapters and the base model without it, the same completions parquet and eval slices. The run has about twice `ttfs_eval`'s episodes, so `run.sh main_eval` gives it a 120 min cap and a 130 min Modal timeout.

```
bash run.sh main_eval
bash run.sh main_eval --resume-run <run> --resume-checkpoint checkpoint-N --warm-start
```

`ttfs` trains on config `tt_fs_v3` with `gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml`: the main arm's layout (5 B300s, 1 server and 4 trainer ranks), model, LoRA, 8 tasks x 8 samples a step, 20 turns and token caps, at learning rate 1e-5, from the base model. The train split is a fixed 150-step schedule read in order (`shuffle_dataset: false`). It grades as `ttfs_eval` does and also pays `progress_credit` (funding_screen 0.15, team_tech_norm 0.10), which the eval recipe leaves out. The recipe's `max_steps` is the schedule's 150; a stage stops earlier with `--extra=--max_steps=N` and the next one continues with `--resume-run`. `constant_with_warmup` reads no `max_steps`, so the staged run's learning rate matches a full run's at every step, and a checkpoint every 5 steps lands on each stage's end. The run holds no eval: with 4 trainer ranks, 3 samples a task fails TRL's check that `per_device_eval_batch_size` x ranks divides by `num_generations_eval`, and `packed_microbatch_tokens` needs `per_device_eval_batch_size: 1`. `ttfs_eval --resume-run <run> --resume-checkpoint checkpoint-N --warm-start` scores a checkpoint in the base eval's setup instead. Each training step's episodes land in `completions/completions_<step>/rank<r>.parquet` (`<step>` five digits, `<r>` 00 to 03) under the run's bucket folder within one 180 s sync, and `per_task_rewards.csv` holds the per-task slices. The defaults (100 min cap, 110 min Modal timeout) fit stage 1:

```bash
bash run.sh ttfs --extra=--max_steps=20                       # stage 1: steps 1 to 20, saves at 5, 10, 15, 20
bash run.sh ttfs_eval --resume-run <stage 1 run> --resume-checkpoint checkpoint-20 --warm-start
GTM_MODAL_TIMEOUT_MIN=150 bash run.sh ttfs --resume-run <stage 1 run> --resume-checkpoint checkpoint-20 \
  --extra=--max_steps=50 --wall-cap-min=140                    # stage 2: steps 21 to 50, in a new run folder
bash run.sh ttfs_eval --resume-run <stage 2 run> --resume-checkpoint checkpoint-40 --warm-start
bash run.sh ttfs_eval --resume-run <stage 2 run> --resume-checkpoint checkpoint-50 --warm-start
```

`mixed` trains on config `mixed_v1` (halo-gtm `data/proposed_mixed_v1/CHANGES.md`) with `gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml`: `ttfs`'s layout, model, LoRA, batch, learning rate 1e-5 and warmup, on a 50-step schedule read in order, each step 3 hiring_rank_range, 1 open_stack, 1 tech_presence_v2, 1 team_tech and 2 funding_screen tasks x 8 samples. It runs 30 turns with `rollout_max_episode_tokens: 22500`, keeps the two context budgets, and grades as `ttfs` grades (`progress_credit` included) plus `count_near_shown` on `hiring_rank_range_tied`. It is meant to start from a `ttfs` checkpoint with `--warm-start`, which loads only the adapters, so the step count, optimizer, warmup and data position start fresh on the new dataset. The run holds no eval, for `ttfs`'s reason; `mixed_eval` scores its checkpoints, saved every 5 steps. Its wall cap is 280 min in a 290 min Modal timeout, about 300 s a step plus startup.

`mixed_eval` is `main_eval` on the `mixed_v1` test split. It runs `gptoss-20b-gtm-research-lora-ep1-mixed-eval-onebox.yaml` on 2 B300s and 64 CPU cores: the 169 test tasks (72 hiring_rank_range, 36 team_tech, 30 funding_screen, 14 mna_screen, 9 open_stack, 8 tech_presence_v2) with 3 samples each, 507 episodes in three rounds of 171, 171 and 165, at 30 turns. It grades as `mixed` grades without `progress_credit`. Its wall cap is 150 min in a 160 min Modal timeout.

`discovery` trains on config `discovery_v1` (halo-gtm `data/proposed_discovery_v1`) with `gptoss-20b-gtm-research-lora-ep1-discovery-onebox.yaml`: `mixed`'s layout, model, LoRA, batch, 30 turns, learning rate and grading as the mixed run trained, `clean_replayed_reasoning` and `fit_job_board_pages` on, on a 150-step schedule read in order that adds `mna_screen` tasks. It also turns on the training-only terms (`discovery_weight: 0.5`, `padding_penalty: 0.02` capped at 0.2, `repeat_penalty: 0.01` capped at 0.1), and `progress_credit` keeps only `team_tech_norm`, since the discovery term already pays funding. It saves every 5 steps and holds no eval; its wall cap is 780 min in a 790 min Modal timeout. Start it from a mixed checkpoint:

```bash
bash run.sh discovery --resume-run gtm-modal-mixed-1211-0044-0ea2 --resume-checkpoint checkpoint-45 --warm-start
```

`discovery2` is `discovery` for 100 steps with stronger training terms (`gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml`): `repeat_penalty: 0.03` capped at 0.3, `refetch_penalty: 0.02` capped at 0.2, and `padding_penalty_by_rule: {open_stack: 0.05}` with `padding_penalty_cap: 0.3`. Same layout, caps, dataset, learning rate and saves as `discovery`, and `discovery_eval` scores its checkpoints the same way.

`discovery_eval` is `mixed_eval` on the `discovery_v1` test split: `mixed_v1`'s 169 eval tasks, then 54 added `open_stack` and `mna_screen` tasks (`DISCOVERY_EVAL_TASKS` in `gtm_grpo_onebox.py`), 3 samples each in rounds of 171, with `clean_replayed_reasoning` and `fit_job_board_pages` on and none of the training-only terms. 669 episodes run in four rounds, so its wall cap is 200 min in a 210 min Modal timeout.

```bash
bash run.sh mixed --resume-run <ttfs run> --resume-checkpoint checkpoint-150 --warm-start
bash run.sh mixed_eval                                           # the base model
bash run.sh mixed_eval --resume-run <run> --resume-checkpoint checkpoint-N --warm-start
```

`--env-set key=value` patches the recipe's `environment_kwargs` in the run's `config.yaml`, which `--extra` cannot do: the trainer CLI refuses dict fields. The container reads each value as YAML, so `true`, `0.5`, `[a, b]` and `{a: 0.1}` work. Give several as one comma-separated flag, since a comma inside brackets or braces stays in its value; `--print-plan` also takes the flag more than once. The launcher refuses a key that the gtm_research environment's constructors do not take, which it reads from their source, and refuses `progress_credit`, `discovery_weight`, `padding_penalty`, `padding_penalty_by_rule`, `repeat_penalty`, `refetch_penalty` and `refetch_penalty_cap` on an eval-only kind, so an eval reports the plain score. `--print-plan` prints each patched key with the recipe's value, and the container logs the same. For example, `clean_replayed_reasoning`:

```bash
bash run.sh ttfs_eval --env-set clean_replayed_reasoning=true
bash run.sh ttfs_eval --resume-run <run> --resume-checkpoint checkpoint-N --warm-start --env-set clean_replayed_reasoning=true
bash run.sh mixed --resume-run <ttfs run> --resume-checkpoint checkpoint-150 --warm-start --env-set clean_replayed_reasoning=true
```

The training-only terms of the [gtm_research settings](../../../../../agent-docs/training-methods/async-grpo/environments/tasks/gtm-research.md) go on a training kind the same way. `padding_penalty` needs `evidence_credit: on`, which the mixed recipe sets:

```bash
bash run.sh mixed --env-set "discovery_weight=0.3, padding_penalty=0.02, padding_penalty_cap=0.2, repeat_penalty=0.02, repeat_penalty_cap=0.1"
```

Run the cheap checks in this order, and stop at the first failure:

1. `check` builds the image and runs `check_image` on CPU. It checks that the vLLM env imports its own torch and vLLM, that the pickle shim re-exports vLLM's `ncclUniqueId`, that both sides carry the same `nvidia-nccl-cu13` version, that the parser plugins and the pinned `libnccl.so.2` exist, and that the checkout's `gtm_research` imports in the trainer image. No GPU is billed.
`tests` runs pytest on CPU in the trainer image (no vLLM pieces, no GPU, no secret, 20 min Modal timeout) over the CPU tests macOS cannot collect, `LINUX_TESTS` in the launcher: `tests/cpu/config`, the Ray lifecycle tests, the warm-start, token-id, render-fidelity and row-path tests, `test_whitecircle` and every `test_gtm_research*.py`. It stages the whole checkout except caches, `.git`, `.claude` and `.agents`, with the same secret, log and size rules, and `run.sh tests` scans that stage. `--paths "<path> ..."` picks other tests and `--pytest-args` adds pytest flags. The function and its image exist only under `GTM_MODAL_TESTS=1`, so a training launch neither builds that image nor uploads that stage.

2. `init` starts the server on GPU 0 and runs `scripts/profiling/weight_sync_transport.py --expect p2p` from GPU 1. It forms the group, pushes one tensor unchanged and fails unless NCCL picked P2P. Its cap is 25 min. `--expect-transport ""` drops the gate, and `shm` accepts shared memory.
3. `smoke` runs 5 steps with a save at step 5, no eval (`--eval_strategy=no` and `--eval_on_start=false`, since the recipe's `eval_on_start` runs one even with no strategy), `--max_train_row_tokens=65536` (so no row is dropped) and `--attn_implementation=flash_attention_4` (the recipe pins `eager` for Hopper). Its cap is 120 min.

Every entrypoint first downloads the recipe's model, datasets and frozen boards into the Volume's HF cache on a CPU container (`--skip-prefetch` skips it). `--wall-cap-min` sets the wall-clock cap. When the cap passes, the function stops the trainer and the servers, syncs the logs and exits 124.

`--extra=--key=value` passes trainer overrides through. For example, `--extra=--merge_expert_lora_on_save=false` makes a smoke save a standalone adapter instead of the 42 GB merged checkpoint. Use the `=` form, since a bare `--extra --key=value` is read as a flag.

GPU options and Modal's timeout are fixed when the app is defined, so they come from the shell: `GTM_MODAL_GPUS` (default `B300:2`; a list is tried in order. Training does not run on a B200: the image's FlashAttention-4 backward has no kernel for it) and `GTM_MODAL_TIMEOUT_MIN` (default 240, at least the cap plus 10), and so does `GTM_MODAL_CPUS` (default 16; `run.sh ttfs_eval`, `run.sh main_eval` and `run.sh mixed_eval` set 64). `run.sh overfit` defaults them to `B200:3,B300:3` and 250 for the overfit's 240 min cap, unless the shell sets them. The launch refuses a GPU option that leaves no trainer GPU. `modal run` builds images before a local entrypoint runs, so the offline dry run is `--print-plan` and not a flag on the entrypoints.

Logs go to `hf://buckets/subham8247/gtm-research-runs/runs/<run name>/` every 180 s and at exit, in the HF runs' layout: `train.log`, `metrics.log` (`trainer.sh`'s grep), `trainer_gpu.csv`, `server_gpu.csv`, `config.yaml` and `init_check.log`. The two GPU CSVs are one `nvidia-smi -l 1` over every GPU, split by index, so the server's rows are GPU 0 and not a separate machine. The run also writes `server.log`, `gpu.csv`, `preflight.txt` (GPUs, NVLink topology, `/dev/shm` and disk, memory) and `status.json` (exit code, reason, wall minutes). Every file is also copied to the Volume at `/runs/<run name>/`. Each sync also uploads the per-step completion parquets the trainer wrote since the last one to `completions/completions_<step>/rank<r>.parquet` under the same bucket folder. Checkpoints go only to the Volume, at `/runs/<run name>/checkpoints`.

Untested, since nothing here has run on Modal yet:

- The image build: the `COPY --from` of the vLLM image's `dist-packages` into a venv on the Blackwell image, the `LD_LIBRARY_PATH` filter, and the `uv pip install` of `huggingface_hub==2.6.0` (the version with bucket uploads) into `/opt/hf-sync`.
- vLLM's CUDA 13 wheels on the NGC CUDA of the Blackwell image and Modal's driver.
- NCCL picking P2P between two processes that each see one GPU.
- `/dev/shm` size for Ray and NCCL. `preflight.txt` records it.
- FA4 memory on gpt-oss-20b rows of 32k tokens and longer. The smoke caps rows at 16k.
- How fast both processes load the model from the Volume's HF cache, and the Volume's room and speed for 42 GB merged saves (`save_total_limit: 4` keeps up to four).
- The bucket upload with the `HF_TOKEN` from the `huggingface` secret.

### Continuing from a saved checkpoint

`--resume-run <run name>` starts the new run from a checkpoint the earlier run saved on the Volume. `--resume-checkpoint checkpoint-N` picks one; without it the container takes the newest `checkpoint-N` whose `trainer_state.json` exists, which a save writes last, so an interrupted save is never picked. The new run gets its own run name and `checkpoints/` folder, so the source run's checkpoints are never rotated away. `--print-plan` takes the same three flags and prints the mode and the trainer override.

- Without `--warm-start` it is an exact resume (`--resume_from_checkpoint=<checkpoint>`): step count, optimizer, LR schedule, RNG, data position and pending prefetch rounds continue. Use it after a preemption or a wall-cap stop, with the same kind and recipe. `max_steps` still counts from the source run's step 0, so a 25-step recipe resumed at 20 trains 5 more. The container warns when the recipe's `dataset` differs from the source run's `config.yaml`.
- With `--warm-start` only the adapters load (`--init_adapter_from=<checkpoint>`), before the first weight push, so the first rollouts sample the loaded policy. The step count, optimizer, LR schedule (warmup included) and data position start fresh, so the kind's recipe may have another dataset, `max_steps` or schedule. The LoRA targets, rank and scaling must match the source run's, or the trainer stops before training.

```bash
# continue the overfit8m run after a stop, from its newest finished checkpoint
bash run.sh overfit8m --resume-run gtm-modal-overfit8m-1208-1009-9592
# start a new run with another recipe from that run's step-20 adapters
bash run.sh overfit8m --resume-run gtm-modal-overfit8m-1208-1009-9592 --resume-checkpoint checkpoint-20 --warm-start
```

The wall-clock cap stops the trainer with SIGTERM and no final save, so a run loses the steps since its last `save_steps` multiple. A save of the overfit8m adapters, optimizer shards and scheduler took about 3 s against 200 to 300 s steps, so `--extra=--save_steps=1` costs about 1% and loses at most one step; `save_total_limit` keeps the newest few.

## gtm_sft_onebox.py: teacher SFT before the main arm

`gtm_sft_onebox.py` runs `examples/sft/gptoss/gptoss-20b-gtm-research-teacher-lora.yaml` (LoRA SFT on teacher traces that halo-gtm's `gtm_bench.teacher_sft` converts) under torchrun on one B300, with FA4 so the sinks stay live as in the GRPO recipes. It starts no vLLM server. Its checkpoints land in Volume halo-runs `/runs/<run>/checkpoints/checkpoint-N`, the folder `--resume-run` reads, so the main arm warm-starts from it:

```bash
cd examples/grpo/environmental/gtm-research/modal
$PY gtm_sft_onebox.py --print-plan        # offline: image, GPU, command, output folder
bash run_sft.sh                           # secret scan of the stage, then modal run gtm_sft_onebox.py::sft
bash run.sh main --resume-run <the SFT run name> --warm-start
```

`run_sft.sh` takes `--wall-cap-min` (default 90), `--extra "--key=value ..."` for trainer overrides and `--skip-prefetch`; `GTM_SFT_GPU` (default `B300`) and `GTM_SFT_TIMEOUT_MIN` (default 100) come from the shell. The recipe saves the adapters at mid-epoch and at the end of its one epoch, and the run fails if no `checkpoint-N` holds an adapter file. The SFT recipe and the GRPO arms (main and ttfs) must keep the same model, sink policy, chat template, expert-parallel width and LoRA targets, rank and scaling; `tests/cpu/config/test_gtm_research_teacher_sft_recipe.py` checks that.

An SFT run can also start from another run's adapters, for example a GRPO checkpoint. `bash run_sft.sh --resume-run <run> --resume-checkpoint checkpoint-N --warm-start` finds the checkpoint on the Volume the way `run.sh` does (the newest finished one when `--resume-checkpoint` is left out) and passes it to the trainer as `--init_adapter_from`. The trainer loads those adapters after it builds the model and before the first step, with the loader the GRPO warm start uses, and refuses to train if any tensor is missing, extra or reshaped. The step count, optimizer and schedule start fresh. The launcher refuses `--resume-run` without `--warm-start`, because continuing an RL run's optimizer and step count inside SFT makes no sense. Point the run at other rows with `--extra "--dataset=<repo>:<config>"`.
