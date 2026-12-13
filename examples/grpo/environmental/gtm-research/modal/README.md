# gtm_research on Modal

This folder runs gtm_research training and evaluation on Modal. Each job is one Blackwell container that holds the vLLM rollout server and the trainer or eval client, so weight sync runs over NCCL on localhost. `gtm_grpo_onebox.py`, launched through `run.sh`, trains a recipe or scores a checkpoint with an eval-only recipe. `eval_sh_onebox.py`, launched through `run_eval_sh.sh`, runs `../eval.sh` against a merged model. Both follow [Running Halo on Modal](../../../../../human-docs/modal.md): Halo's prebuilt images from ECR Public pinned to `1.3.0`, `.entrypoint([])`, the Volume `halo-runs` (v2) at `/mnt/halo`, and `volume.commit()` before a function returns. The images' own Halo 1.3.0 has no `gtm_research`, so the container runs this checkout's code.

`../train_from_scratch.sh` runs the shipped adapter's three training stages on one 5-GPU node without Modal, with the commands `gtm_grpo_onebox.py` runs in its container. `train_from_scratch_onebox.py`, launched through `run_train_from_scratch.sh`, runs that script in one Modal container; see the last section.

## Prerequisites

1. Modal installed and logged in, with Image Builder `2025.06` or newer:

   ```bash
   uv tool install modal
   modal setup
   export MODAL_IMAGE_BUILDER_VERSION=2025.06
   ```

2. Two Modal secrets, named by `HF_SECRET` and `SEARCH_SECRET` at the top of `gtm_grpo_onebox.py`. Replace the placeholders with your own values; nothing in this folder holds a key.

   ```bash
   modal secret create huggingface HF_TOKEN=<your HF token, read access to the three datasets, write access to the runs bucket>
   modal secret create gtm-search TAVILY_API_KEY=<your Tavily key> LINKUP_PAUSE_API_KEY=<your Linkup Pause key> LINKUP_REWIND_API_KEY=<your Linkup Rewind key>
   ```

   The cookbook names its secret `huggingface-secret`; these jobs read `huggingface`. The recipes and `eval.sh` search Linkup Pause and need only `LINKUP_PAUSE_API_KEY`.

3. The three private HuggingFace datasets, built and uploaded by `publish_hf.sh` in gtm_bench:
   `subham8247/gtm-research-rl`, `subham8247/gtm-research-web-snapshot` and `subham8247/gtm-research-frozen-boards`.

## For organisers

The launchers need nothing outside this repo but `pip install modal` and a Modal account. Without the owner's halo-gtm checkout (`GTM_BENCH`), `run.sh` and `run_eval_sh.sh` launch with `python -m modal` from `PATH` (`MODAL_PYTHON` names another python), skip the owner's gtm_bench secret scan with a one-line notice, and keep every log and checkpoint on the Volume. `modal_client.sh` holds that choice.

Prerequisites in your workspace:

- 5 x B300 for each training stage. The three stages behind the shipped adapter took about 1,280 minutes together, about 107 B300-hours.
- A Modal secret holding `LINKUP_PAUSE_API_KEY` (default name `gtm-search`, or set `GTM_MODAL_SEARCH_SECRET`) and one holding `HF_TOKEN` (default `huggingface`, or set `GTM_MODAL_HF_SECRET`). The token needs read access to the three datasets while they are private. The launch stops before any container starts when either secret is missing, naming the keys it must hold.
- The Volume is `halo-runs` unless `GTM_MODAL_VOLUME` names another; it is created when missing.
- `GTM_RUNS_BUCKET=<namespace>/<bucket>` adds the HF bucket log sync, with an `HF_TOKEN` that can write there. It is off unless set.

Retrain the shipped adapter in three commands, each on 5 B300s:

```bash
cd examples/grpo/environmental/gtm-research/modal
bash run.sh ttfs                                     # stage 1: 150 steps from the base model, about 510 min
bash run.sh mixed --resume-run <ttfs run> --resume-checkpoint checkpoint-150 --warm-start \
  --extra=--max_steps=45                             # stage 2: 45 steps from stage 1's adapters, about 260 min
bash run.sh discovery2 --resume-run <mixed run> --resume-checkpoint checkpoint-45 --warm-start \
  --extra=--max_steps=80                             # stage 3: 80 steps from stage 2's adapters, about 506 min
```

The ttfs kind's cap is 600 min in a 610 min Modal timeout, under Modal's 24 h limit. If stage 1 stops early anyway (a preemption or the cap), `bash run.sh ttfs --resume-run <ttfs run>` continues it from its newest finished checkpoint in a new run folder; stage 2 then takes that run's name. Stage 3's checkpoint-80 on the Volume is the shipped adapter. The shipped stage 3 run had no `--max_steps` override and went on to step 100; the recipe's learning rate is constant after warmup, so stopping at 80 trains the same 80 steps. Score it with `bash run_eval_sh.sh full --adapter-run <discovery2 run> --adapter-checkpoint checkpoint-80`.

## Stopping a run

Ctrl-C in the terminal that started it stops the local entrypoint, which cancels the container. To stop a detached or orphaned run:

```bash
modal app list                          # find halo-gtm-grpo-onebox or halo-gtm-eval-sh-onebox
modal app stop halo-gtm-grpo-onebox     # stops every container of the app
```

## gtm_grpo_onebox.py on Blackwell

`gtm_grpo_onebox.py` runs environmental GRPO for gpt-oss-20b in one Modal container. vLLM gets GPU 0 and the trainer gets the rest (four ranks on 5 GPUs for the training kinds, one on 2 GPUs for the eval kinds), and weights sync over NCCL on localhost. The image follows "Online and environmental GRPO" in `human-docs/modal.md` from Halo PR #447: the `blackwell-1.3.0` trainer image, plus the `vllm-0.32.0-1.3.0` image's packages copied into `/opt/vllm-env`. The vLLM patches, the NCCL pickle shim and both gpt-oss parser plugins go under `/opt`. A `vllm-python` wrapper restores the vLLM image's own environment (`PYTHONPATH`, `PYTHONSAFEPATH`, `VLLM_NCCL_SO_PATH` and the three `VLLM_*` flags). It also drops the trainer image's `dist-packages` folders from `LD_LIBRARY_PATH`, so vLLM's torch can't load the trainer's libraries.

Launch with the `ner` pyenv interpreter, which has Modal 1.7.0 and your `modal token`. `halo-gtm/.venv` has no Modal. It uses the two secrets above, and the `HF_TOKEN` in `huggingface` needs write access to the runs bucket when `GTM_RUNS_BUCKET` is set (`run.sh` sets the owner's bucket when it finds the owner's halo-gtm checkout). A recipe with a `source: whitecircle` reward term also needs `GTM_MODAL_WHITECIRCLE=1` in the launching shell, which attaches a third secret, `whitecircle` (`modal secret create whitecircle WHITECIRCLE_API_KEY=<your key>`), to the trainer only; the launcher refuses such a recipe without the switch.

```bash
cd examples/grpo/environmental/gtm-research/modal
PY=~/.pyenv/versions/ner/bin/python
export MODAL_IMAGE_BUILDER_VERSION=2025.06
$PY gtm_grpo_onebox.py --print-plan smoke          # offline: image, GPU options, commands, secret names
$PY -m modal run gtm_grpo_onebox.py::check         # CPU only
GTM_MODAL_TESTS=1 $PY -m modal run gtm_grpo_onebox.py::tests   # CPU only: the Linux-only tests; bash run.sh tests sets it
$PY -m modal run gtm_grpo_onebox.py::init
$PY -m modal run gtm_grpo_onebox.py::smoke
```

The training kinds roll out every task of a step's 8-task round: 1 server and 4 trainer ranks on 5 B300s give 64 episodes a step, 8 tasks x 8 samples. TRL's `RepeatSampler` keeps only whole chunks of `episodes per step / num_generations` rows per pass over the dataset, so the launcher refuses a GPU count that gives anything else, and `--print-plan` prints each option's episodes and tasks per step. A recipe that sets `slice_by_task` logs `task/<task_id>/reward`, `/count` and `/solve_rate` each step, and the log sync writes them to `per_task_rewards.csv` beside `metrics.log`. `--print-plan <kind>` uses the GPUs and timeout `run.sh` would set when the shell sets none.

`main` and `main_eval` belong to an earlier arm: config `main_arm` is no longer published, and the shipped adapter never trained on it. `main` runs `gptoss-20b-gtm-research-lora-ep1-main-onebox.yaml` on that layout: config `main_arm` (halo-gtm `data/proposed_main_arm/README.md`), whose train split lays out 8 tasks a step (1 hiring, 3 team tech, 1 each of funding, M&A, open stack, tech presence) and is read in order (`shuffle_dataset: false`). It grades with `evidence_credit: on`, `hiring_order_gate: near` and `hiring_near_credit: 0.25`, with `job_board_function_filter: per_task`, `neutral_backed_extras` for funding and M&A under `neutral_extra_backing: prompt_filters` and `max_turns: 20`, runs 150 steps with a checkpoint every step, and evaluates the 137-task test split at step 0 and every 50 steps (4 passes). Its wall cap is 600 min in a 610 min Modal timeout; past the cap, continue with `--resume-run`. `data/proposed_main_arm/build/check_step_mix.py` in halo-gtm checks that every step held one round of the schedule.

`ttfs_eval` scores a model and trains nothing. It runs `gptoss-20b-gtm-research-lora-ep1-ttfs-eval-onebox.yaml` on 2 B300s, 1 server and 1 trainer rank: the 66 test tasks of config `tt_fs_v3` (36 team_tech, 30 funding_screen) with 3 samples each, graded as `main` grades plus `gold_gated_share` on team_tech, team_tech_norm and funding_screen, `team_unbacked_gold_credit: 0.5` and `amount_near_company` on funding_screen. The 198 episodes run in one round of up to 210 at step 0 (`eval_on_start`); the base evals of 2026-12-09 ran two rounds of 105, which `--extra="--eval_rollout_batch_size=105 --max_concurrent_rollouts=105"` repeats. `max_steps: 0` with `num_train_epochs: 0` leaves the Trainer no epoch to run, so it ends after that eval with no rollout, gradient step or save. Without `--resume-run` it scores the base model; `--resume-run <run> --warm-start` scores that GRPO run's adapters, and the launcher refuses `--resume-run` without `--warm-start` for this kind. Each episode lands in `completions/completions_00000_eval/rank00.parquet` under the run's bucket folder, with `prompt`, `completion`, `environment_reward`, `reward_components` and `reward_details` but no `task_id`; join on `prompt` against the config's test split for the task and family. The eval line in `train.log` also carries `eval_family/<family>/*` and, since the recipe sets `slice_by_task`, `eval_task/<task_id>/*`. Three settings shorten the run, all for this kind alone. The recipe sets `eval_skip_scoring_forward`, so the trainer scores the round from its rewards and runs no log-prob recompute or loss forward over its turn rows; `eval_loss` then reads 0 and `eval_sampling/*` and `eval_logps/*` drop out of the eval line, while the rewards, slices and completions parquet are as before. `run.sh ttfs_eval` asks Modal for 64 CPU cores (`GTM_MODAL_CPUS`, 16 for every other kind), as the start of the 96 environment actors is CPU-bound. The container's download of `frozen_boards_repo` replaces it in `config.yaml` as `frozen_boards_dir`, the snapshot directory of the commit it fetched, so no actor asks the Hub for the repo on its first job-board call; the boards load through the same reader from the same files.

`main_eval` is `ttfs_eval` on the main arm's test split. It runs `gptoss-20b-gtm-research-lora-ep1-main-eval-onebox.yaml` on the same 2 B300s and 64 CPU cores: the 137 test tasks of config `main_arm` (72 hiring_rank_range, 14 mna_screen, 9 open_stack, 8 tech_presence_v2, 19 team_tech, 15 funding_screen) with 3 samples each, 411 episodes in two rounds of 207 and 204. Hiring, M&A, open_stack and tech_presence grade as `main` grades them, and team_tech and funding_screen as `ttfs_eval` grades them, so a `ttfs` checkpoint scored here shows whether training on those two families moved the other four. No `progress_credit`. Everything else works as for `ttfs_eval`: no training step, `--resume-run <run> --warm-start` to score adapters and the base model without it, the same completions parquet and eval slices. The run has about twice `ttfs_eval`'s episodes, so `run.sh main_eval` gives it a 120 min cap and a 130 min Modal timeout.

```
bash run.sh main_eval
bash run.sh main_eval --resume-run <run> --resume-checkpoint checkpoint-N --warm-start
```

`ttfs` trains on config `tt_fs_v3` with `gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml`: the main arm's layout (5 B300s, 1 server and 4 trainer ranks), model, LoRA, 8 tasks x 8 samples a step, 20 turns and token caps, at learning rate 1e-5, from the base model. The train split is a fixed 150-step schedule read in order (`shuffle_dataset: false`). It grades as `ttfs_eval` does and also pays `progress_credit` (funding_screen 0.15, team_tech_norm 0.10), which the eval recipe leaves out. The recipe's `max_steps` is the schedule's 150; a stage stops earlier with `--extra=--max_steps=N` and the next one continues with `--resume-run`. `constant_with_warmup` reads no `max_steps`, so the staged run's learning rate matches a full run's at every step, and a checkpoint every 5 steps lands on each stage's end. The run holds no eval: with 4 trainer ranks, 3 samples a task fails TRL's check that `per_device_eval_batch_size` x ranks divides by `num_generations_eval`, and `packed_microbatch_tokens` needs `per_device_eval_batch_size: 1`. `ttfs_eval --resume-run <run> --resume-checkpoint checkpoint-N --warm-start` scores a checkpoint in the base eval's setup instead. Each training step's episodes land in `completions/completions_<step>/rank<r>.parquet` (`<step>` five digits, `<r>` 00 to 03) under the run's bucket folder within one 180 s sync, and `per_task_rewards.csv` holds the per-task slices. The defaults (600 min cap, 610 min Modal timeout) fit the whole 150-step schedule, about 510 min; a run stopped early continues with `--resume-run` and no `--warm-start`. Staged, with evals between stages:

```bash
bash run.sh ttfs --extra=--max_steps=20                       # stage 1: steps 1 to 20, saves at 5, 10, 15, 20
bash run.sh ttfs_eval --resume-run <stage 1 run> --resume-checkpoint checkpoint-20 --warm-start
GTM_MODAL_TIMEOUT_MIN=150 bash run.sh ttfs --resume-run <stage 1 run> --resume-checkpoint checkpoint-20 \
  --extra=--max_steps=50 --wall-cap-min=140                    # stage 2: steps 21 to 50, in a new run folder
bash run.sh ttfs_eval --resume-run <stage 2 run> --resume-checkpoint checkpoint-40 --warm-start
bash run.sh ttfs_eval --resume-run <stage 2 run> --resume-checkpoint checkpoint-50 --warm-start
```

`mixed` trains on config `mixed_v1` (halo-gtm `data/proposed_mixed_v1/CHANGES.md`) with `gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml`: `ttfs`'s layout, model, LoRA, batch, learning rate 1e-5 and warmup, on a 50-step schedule read in order, each step 3 hiring_rank_range, 1 open_stack, 1 tech_presence_v2, 1 team_tech and 2 funding_screen tasks x 8 samples. It runs 30 turns with `rollout_max_episode_tokens: 22500`, keeps the two context budgets, and grades as `ttfs` grades (`progress_credit` included) plus `count_near_shown` on `hiring_rank_range_tied`, with `clean_replayed_reasoning` on. It is meant to start from a `ttfs` checkpoint with `--warm-start`, which loads only the adapters, so the step count, optimizer, warmup and data position start fresh on the new dataset. The run holds no eval, for `ttfs`'s reason; `mixed_eval` scores its checkpoints, saved every 5 steps. Its wall cap is 280 min in a 290 min Modal timeout, about 300 s a step plus startup.

`mixed_eval` is `main_eval` on the `mixed_v1` test split. It runs `gptoss-20b-gtm-research-lora-ep1-mixed-eval-onebox.yaml` on 2 B300s and 64 CPU cores: the 169 test tasks (72 hiring_rank_range, 36 team_tech, 30 funding_screen, 14 mna_screen, 9 open_stack, 8 tech_presence_v2) with 3 samples each, 507 episodes in three rounds of 171, 171 and 165, at 30 turns. It grades as `mixed` grades without `progress_credit`. Its wall cap is 150 min in a 160 min Modal timeout.

`discovery` trains on config `discovery_v1` (halo-gtm `data/proposed_discovery_v1`) with `gptoss-20b-gtm-research-lora-ep1-discovery-onebox.yaml`: `mixed`'s layout, model, LoRA, batch, 30 turns, learning rate and grading as the mixed run trained, `clean_replayed_reasoning` and `fit_job_board_pages` on, on a 150-step schedule read in order that adds `mna_screen` tasks. It also turns on the training-only terms (`discovery_weight: 0.5`, `padding_penalty: 0.02` capped at 0.2, `repeat_penalty: 0.01` capped at 0.1), and `progress_credit` keeps only `team_tech_norm`, since the discovery term already pays funding. It saves every 5 steps and holds no eval; its wall cap is 780 min in a 790 min Modal timeout. Start it from a mixed checkpoint:

```bash
bash run.sh discovery --resume-run <mixed run> --resume-checkpoint checkpoint-45 --warm-start
```

`discovery2` is `discovery` for 100 steps with stronger training terms (`gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml`): `repeat_penalty: 0.03` capped at 0.3, `refetch_penalty: 0.02` capped at 0.2, and `padding_penalty_by_rule: {open_stack: 0.05}` with `padding_penalty_cap: 0.3`. Same layout, caps, dataset, learning rate and saves as `discovery`, and `discovery_eval` scores its checkpoints the same way. The shipped adapter is checkpoint-80 of a `discovery2` run warm-started from the shipped stage 2 checkpoint-45, which makes it stage 3.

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

Logs go to the Volume at `/runs/<run name>/` every 180 s and at exit, and to `hf://buckets/<GTM_RUNS_BUCKET>/runs/<run name>/` when `GTM_RUNS_BUCKET` names a bucket: `train.log`, `metrics.log` (the metric lines of `train.log`), `trainer_gpu.csv`, `server_gpu.csv`, `config.yaml` and `init_check.log`. The two GPU CSVs are one `nvidia-smi -l 1` over every GPU, split by index, so the server's rows are GPU 0 and not a separate machine. The run also writes `server.log`, `gpu.csv`, `preflight.txt` (GPUs, NVLink topology, `/dev/shm` and disk, memory) and `status.json` (exit code, reason, wall minutes). With a bucket, each sync also uploads the per-step completion parquets the trainer wrote since the last one to `completions/completions_<step>/rank<r>.parquet` under the same bucket folder. Checkpoints go only to the Volume, at `/runs/<run name>/checkpoints`.

### Continuing from a saved checkpoint

`--resume-run <run name>` starts the new run from a checkpoint the earlier run saved on the Volume. `--resume-checkpoint checkpoint-N` picks one; without it the container takes the newest `checkpoint-N` whose `trainer_state.json` exists, which a save writes last, so an interrupted save is never picked. The new run gets its own run name and `checkpoints/` folder, so the source run's checkpoints are never rotated away. `--print-plan` takes the same three flags and prints the mode and the trainer override.

- Without `--warm-start` it is an exact resume (`--resume_from_checkpoint=<checkpoint>`): step count, optimizer, LR schedule, RNG, data position and pending prefetch rounds continue. Use it after a preemption or a wall-cap stop, with the same kind and recipe. `max_steps` still counts from the source run's step 0, so a 25-step recipe resumed at 20 trains 5 more. The container warns when the recipe's `dataset` differs from the source run's `config.yaml`.
- With `--warm-start` only the adapters load (`--init_adapter_from=<checkpoint>`), before the first weight push, so the first rollouts sample the loaded policy. The step count, optimizer, LR schedule (warmup included) and data position start fresh, so the kind's recipe may have another dataset, `max_steps` or schedule. The LoRA targets, rank and scaling must match the source run's, or the trainer stops before training.

```bash
# continue a mixed run after a stop, from its newest finished checkpoint
bash run.sh mixed --resume-run <mixed run>
# start a new run with another recipe from a ttfs run's step-150 adapters
bash run.sh mixed --resume-run <ttfs run> --resume-checkpoint checkpoint-150 --warm-start
```

The wall-clock cap stops the trainer with SIGTERM and no final save, so a run loses the steps since its last `save_steps` multiple. A save of the adapters, optimizer shards and scheduler took about 3 s against 200 to 300 s steps, so `--extra=--save_steps=1` costs about 1% and loses at most one step; `save_total_limit` keeps the newest few.

## eval_sh_onebox.py: eval.sh on Modal

`eval_sh_onebox.py` runs `../eval.sh` the way a judge reruns it: one B300 container serves the model with vLLM and runs `eval.sh` once per seed against it, changing only `--model` and `--seed`. It reuses `gtm_grpo_onebox.py`'s image, Volume and secrets.

```bash
cd examples/grpo/environmental/gtm-research/modal
$PY eval_sh_onebox.py --print-plan full                    # offline: server and eval.sh commands
bash run_eval_sh.sh smoke                                  # base model, first 10 test rows, seed 0
bash run_eval_sh.sh full                                   # base model, all 223 discovery_v1 test rows, seeds 0,1,2
bash run_eval_sh.sh full --adapter-run <run> --adapter-checkpoint checkpoint-80
```

With `--adapter-run`, the container first merges that checkpoint into `unsloth/gpt-oss-20b-BF16` with `scripts/after_training/merge_peft_adapters.py`, since vLLM's `--enable-lora` does not serve gpt-oss expert LoRA. The server takes the training server's flags without `--weight-transfer-config` and `--enable-return-routed-experts`, with `--max-model-len 65536`, `--served-model-name <run>-<checkpoint>` and, for a merged copy, `--tokenizer unsloth/gpt-oss-20b-BF16`. The seeds run as concurrent `eval.sh` processes. Only `LINKUP_PAUSE_API_KEY` and `HF_TOKEN` reach `eval.sh`; every other search or render key is dropped, so a run that needed one fails. `--extra "<eval.sh flags>"` passes more `eval.sh` flags and the plan prints them. The smoke cap is 75 min and the full cap 330 min. Results land on the Volume at `/runs/<run name>/`: each seed's JSON and trajectories, `server.log` and `summary.json`, whose `mean_objective` per seed is the `mean_score` line `eval.sh` prints.

## train_from_scratch_onebox.py: train_from_scratch.sh on Modal

`train_from_scratch_onebox.py` runs `../train_from_scratch.sh` in one container with `gtm_grpo_onebox.py`'s image, Volume and secrets on 5 B300s. The script starts and stops its own vLLM server for each stage. Only `LINKUP_PAUSE_API_KEY` and `HF_TOKEN` reach it; every other search or render key is dropped.

```bash
cd examples/grpo/environmental/gtm-research/modal
$PY train_from_scratch_onebox.py --print-plan smoke        # offline: the script command and the kept keys
bash run_train_from_scratch.sh smoke                       # one optimizer step a stage, all three stages, 75 min cap
bash run_train_from_scratch.sh full                        # the shipped retrain, 150 + 45 + 80 steps, 23 h cap
bash run_train_from_scratch.sh full --stage3-steps 0       # stages 1 and 2 only
```

Results land on the Volume at `/runs/<run name>/`: one folder a stage (`ttfs`, `mixed`, `discovery2`) with `config.yaml`, `server.log`, `train.log` and `checkpoints/checkpoint-N`, plus `train_from_scratch.log` and `status.json`. The status file holds the exit code, wall minutes, each stage's minutes, checkpoint files, step log lines and log tails.

What has run on GPUs: `smoke` on 2026-12-12 (run `gtm-modal-trainfs-smoke-1211-2149-698b`, 35 min, exit 0). Each stage's server answered `/health` and was stopped after the stage. Each stage trained one step on 64 rollouts with a finite loss and `sampling/update_skipped` 0, and saved `checkpoints/checkpoint-1` with `adapter_model.safetensors`. Stages 2 and 3 logged the warm start from the previous stage's `checkpoint-1`. The stages took 11, 12 and 10 min. That step ran at learning rate 0, because the recipes warm up for 3 steps, so the smoke shows the pipeline runs end to end. It does not show that training moves the adapter. `full` has not run, so the 150 + 45 + 80 step retrain from this script is unverified; the shipped adapter came from `run.sh ttfs`, `run.sh mixed` and `run.sh discovery2`.
