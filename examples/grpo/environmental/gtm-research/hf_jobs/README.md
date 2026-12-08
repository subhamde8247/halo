# gtm_research on HuggingFace Jobs

These scripts run the gtm_research evals and the two training recipes on HuggingFace Jobs, following "Online GRPO in a network group" in [Running Halo on Hugging Face Jobs](../../../../../human-docs/huggingface-jobs.md#online-grpo-in-a-network-group). Each run is two jobs in one network group. The rollout server runs on Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) and claims the alias `vllm`. The eval client or the trainer runs on the training image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) and reaches it at `http://${HF_NETWORK_GROUP_PREFIX}vllm:8000`. HuggingFace documents that jobs in a group "reach each other on every port" ([network groups](https://huggingface.co/docs/hub/jobs-configuration#network-groups)). It does not say whether the addresses are IPv4, and Halo's weight sync needs IPv4 (`halo/weight_sync/clients/base.py`, `halo/weight_sync/transport/rendezvous.py`). So run `probe.sh` first.

The images hold Halo 1.3.0, which has no `gtm_research`. Each launcher copies the code the jobs need into a staging folder: git's tracked and untracked-but-not-ignored files under `halo/`, `scripts/`, `examples/` and `jinja-templates/`, plus `pyproject.toml` and `task_set.env`. It leaves out `.env`-style, `.secrets*`, key and credential files, refuses any file over 2 MiB, and runs gtm_bench's secret scan (`gtm_bench/publish.py scan`) on the result. The scan also looks for the values of `HF_TOKEN` and the search keys in your environment. If it reports anything, nothing is uploaded. The folder goes to the job as a local-directory volume: `hf jobs run` syncs it to your private `<namespace>/jobs-artifacts` bucket and mounts it read-only at `/mnt/checkout` ([local directories](https://huggingface.co/docs/hub/jobs-configuration#local-directories)). Nothing is pushed to a git remote. Inside the job, `job_setup.sh` copies it to a writable `/tmp/halo-gtm` and, on the trainer and eval client, puts that first on `PYTHONPATH`. The rollout server keeps the image's own `PYTHONPATH` and reads only the chat template from the copy: the copy's `halo` package would shadow the image's `ncclUniqueId` pickle shim and break weight sync at `/init_weight_transfer_engine`.

## Prerequisites

1. The `hf` CLI, 1.8.0 or newer. The scripts use `/Users/subhamde/Documents/halo-gtm/.venv/bin/hf` (2.6.0); set `HF_CLI` to use another. Log in with a token that has `job.write` and write access to buckets: `hf auth login`, then `hf auth whoami`.
2. Credits on the namespace that runs the jobs. Jobs bill your user namespace by default. If the credits sit on an organization, `export HF_JOBS_NAMESPACE=<org>`; both jobs of a run must share the namespace, since a network group only spans one.
3. The runs bucket, private: `hf buckets create gtm-research-runs --private`. Set `GTM_RUNS_BUCKET` to use another.
4. The three private datasets, uploaded by gtm_bench's `publish_hf.sh`: `subham8247/gtm-research-rl`, `subham8247/gtm-research-web-snapshot`, `subham8247/gtm-research-frozen-boards`.
5. The keys, exported in the shell that launches. Each launcher passes them as `--secrets NAME`, so the CLI reads the value from your environment and no value is written into a command: `HF_TOKEN` (or the saved login), and for the evals `TAVILY_API_KEY`, `LINKUP_PAUSE_API_KEY`, `LINKUP_REWIND_API_KEY` (whichever are set). The trainer job gets `HF_TOKEN` and the key its recipe's `search_provider` needs, which for both shipped recipes is `LINKUP_PAUSE_API_KEY`; the server job gets only `HF_TOKEN`. A launch whose search key is not set stops before it stages or submits anything (a dry run only warns), and `trainer.sh` checks again inside the job before the GPUs start. `set -a; source /Users/subhamde/Documents/halo-gtm/.secrets; set +a` exports them all.
6. gtm_bench's checkout at `/Users/subhamde/Documents/halo-gtm` for the secret scan (`GTM_BENCH` overrides it).

## Commands, in order

Run from this folder. `--dry-run` on any script prints the exact `hf jobs run` commands and stages, uploads and submits nothing. Prices are HuggingFace's list prices ([pricing](https://huggingface.co/docs/hub/jobs-pricing)): h200 $5.00/h, h200x2 $10.00/h, a100-large $2.50/h, cpu-upgrade $0.03/h, cpu-basic $0.01/h; `flavor_price` in `common.sh` holds them, and the eval launchers print their estimate from the flavors the run uses. Billing is per minute while a job is starting or running, and the `--timeout` counts from the start of the attempt, image pull and mounts included.

An eval's client runs on the server's flavor unless `GTM_CLIENT_FLAVOR` says otherwise, since a network group cannot mix hardware families. The eval launchers default both jobs to a100-large ($5.00/h for the pair), and the table's eval rows are at that price; `GTM_SERVER_FLAVOR=h200` doubles them. The training launchers keep h200.

| Command | Jobs | Hard timeout | Estimate | Cap |
|---|---|---|---|---|
| `bash probe.sh` | 2 x cpu-basic, `python:3.12-slim` | 10 min | under $0.01 | under $0.01 |
| `bash eval_smoke.sh` | a100-large server + client, 5 test tasks | 45 min | about $2.50 | $3.75 |
| `bash eval_full.sh --seed 0` | a100-large server + client, whole test split | 2 h 30 min | about $7.92 | $12.50 |
| `bash eval_ablate.sh --variant <v> --seed 0` | a100-large server + client, whole test split | 2 h 30 min (3 h 30 min for `harness_parity`) | about $7.92 ($12.50 for `harness_parity`) | $12.50 ($17.50) |
| `bash train_smoke.sh --init-only` | h200 server + h200 trainer, weight-sync preflight only | 25 min | about $2 | $4.17 |
| `bash train_smoke.sh` | h200 server + h200 trainer, 5 steps, save at 5 | 75 min | about $8 | $12.50 |
| `bash overfit32.sh` | h200x2 (2 servers) + h200x2 (2 trainer GPUs), 60 steps | 3 h 45 min | about $60 | $75 |

`probe.sh` is the gate. Its trainer job resolves the server's alias the way Halo does, reaches its HTTP port over IPv4, and has the server dial back to the address Halo would advertise on the group port 51216 and on an ephemeral port, as NCCL's socket transport does. It waits for the trainer job and prints both logs. Go on only after `PROBE PASSED`. The log also lists both jobs' IPv4 and IPv6 addresses, which is what to look at if it fails.

The evals take `--search-provider` (default `linkup_pause`, Linkup Pause's frozen index; `tavily` still works and needs `TAVILY_API_KEY`) and `--config` (`default` or the ext set from `../task_set.env`), as in [the Modal README](../modal/README.md#commands). Every eval reads job boards from the frozen copy, sees `tool_view` v2, and never calls Jina Reader unless given `--render-fallback true`. Result file names carry the provider. Each provider records into its own snapshot copy in the bucket: `web-snapshot` for Tavily, seeded from the published Tavily snapshot, and `web-snapshot-linkup_pause`, which starts empty. A Pause eval of the 105 test tasks makes roughly 600 to 900 Pause calls (one credit each) the first time, fewer once the copy holds them. `eval_smoke.sh` and `eval_full.sh` also take `--max-model-len <n>` for the server and eval.sh's environment overrides with dashes for underscores (`--max-turns`, `--answer-turn-tools`, `--answer-retries`, `--reasoning-effort-research`, `--reasoning-effort-answer`, `--keep-reasoning-across-turns`, `--fetch-page-chars`, `--search-snippet-chars`, `--job-board-jobs`, `--job-snippet-chars`, `--max-observation-chars`, `--tool-view`, `--render-fallback`; [the docs page](../../../../../agent-docs/training-methods/async-grpo/environments/tasks/gtm-research.md#configuration) says what each does). The client copies the frozen job boards to its local disk before the eval starts and logs how long that took. `train_smoke.sh` runs `gptoss-20b-gtm-research-lora-ep1.yaml` with `--max_steps=5 --save_steps=5 --eval_strategy=no`. Both recipes search Linkup Pause live and cache every result in a directory of the run's own on the trainer's local disk (`/tmp/halo/gtm-research-snapshot-cache/<run name>`, set by `trainer.sh`), which all rollout actors share; the docs page explains why that is safe. `train_smoke.sh` uses at most about 500 Pause credits, `overfit32.sh` at most about 11,500. `overfit32.sh` runs `gptoss-20b-gtm-research-lora-ep1-overfit32.yaml` as written. Its 2 servers and 2 trainer GPUs map onto Jobs as they are, one h200x2 job each, so no reduced variant is needed.

Running `train_smoke.sh` and then `overfit32.sh` costs about $68, capped at $87.50. Add the probe and `eval_smoke.sh` and the whole sequence stays under $95 at its caps.

### Ablations

`eval_ablate.sh --variant <v> --seed <n> [--search-provider <name>]` runs one pass of `eval_full.sh`'s jobs under a named variant, each adding to the one before:

| Variant | Settings | `--max-model-len` |
|---|---|---|
| `fixes` | the environment's defaults: tool-less answer turns with one retry, leaked calls nudged, frozen boards on local disk | 16384 |
| `effort_medium` | + `--reasoning-effort-research medium` | 16384 |
| `keep_reasoning` | + `--keep-reasoning-across-turns true` | 24576 |
| `harness_parity` | + `--max-turns 11 --fetch-page-chars 6000 --search-snippet-chars 400 --job-board-jobs 25 --job-snippet-chars 200 --max-observation-chars 12000` | 49152 |

The context lengths count tokens at 3.5 characters each, one tool call a research turn (what gtm_bench's runs made), 1,500 tokens of system prompt and tool schemas, 300 tokens of reasoning a turn when kept, and the recipe's 4,096-token answer turn. `keep_reasoning`: 7 research turns of results up to the recipe's 6,000-character backstop (1,700 tokens) plus their reasoning, about 20,000 tokens. `harness_parity`: 10 research turns of results up to the 12,000-character backstop (3,400 tokens) plus their reasoning, about 43,000 tokens; a 6,000-character page or a 25-job page is about 2,300 tokens, so a typical episode needs about 32,000. An episode that outgrows the window ends there and is graded on what it earned.

### Harness sweep (tier 2)

`eval_sweep.sh --config-name <name> --seed <n> [knob flags] [--dry-run]` runs the same pair of jobs on the dataset's `dev` config under one config of gtm_bench's `runs_sweep/configs_tier2.json`, resolved by `gtm_bench.sweep_tier2`; flags such as `--reasoning-effort-research`, `--keep-reasoning`, `--temperature`, `--max-model-len` and `--num-examples` override it. Both jobs default to `a100-large`, and the timeout is the config's estimated cap. gtm_bench's `runs_hf/sweep_tier2.sh` runs a list of configs one at a time under a total budget; `runs_sweep/README.md` there explains the configs and how the `dev` config is published.

Knobs, all optional: `GTM_SERVER_FLAVOR` (default `a100-large` for the evals, `h200` for training; a multi-GPU run appends `x2`), `GTM_TRAINER_FLAVOR`, `GTM_TRAINER_GPUS` (trainer ranks, default the server count; `GTM_TRAINER_GPUS=2 GTM_TRAINER_FLAVOR=h200x2 bash train_smoke.sh` runs 1 server and 2 ranks, which double the episodes a step and the rollouts in flight on that server), `GTM_CLIENT_FLAVOR` (default: the server's flavor), `GTM_CLIENT_FALLBACK_FLAVORS` (flavors to try when the client's is refused; none by default), `GTM_SCHEDULING_TIMEOUT` (default `30m`, so one half of a run never waits a day for hardware while the other bills), `GTM_STAGE_DIR`.

## Watching and stopping

Each launcher prints both job ids and the commands for them.

```bash
hf jobs ps                    # running jobs
hf jobs logs -f <job_id>      # stream a job's log
hf jobs stats <job_id>        # GPU, CPU and memory use
hf jobs cancel <job_id>       # stop a job and its billing
```

Ctrl-C on `hf jobs logs -f` stops the stream, not the job. The server job stops itself a minute after the client or trainer stops answering its heartbeat on port 8099, and after 45 minutes if the partner never comes up. A vLLM server that dies ends its job with an error. The `--timeout` caps everything else. If you cancel one job of a run, cancel the other too.

## Results

Everything lands in the bucket `subham8247/gtm-research-runs`:

- `eval/gtm-research/<model>__<config>__<provider>__seed<n>__<run name>.json`: scores by family; the run name (`gtm-eval-full-<date>-<id>`, `gtm-ablate-<variant>-<date>-<id>`) keeps every run's file apart. `.trajectories.jsonl` beside it holds the episodes. The client's log prints the wall time and generated tokens per second.
- `runs/<run name>/`: `config.yaml` (the recipe as the trainer ran it), `train.log`, `metrics.log` (the per-step metric dicts: reward, `phase_time/*`, `peak_allocated_gb`, `async/*`, `episode/tool_latency_s*`), `trainer_gpu.csv` and `server_gpu.csv` (nvidia-smi's memory and utilization of each GPU once a second, from each job), and `checkpoints/`. The logs and CSVs are copied every 3 minutes (`GTM_LOG_SYNC_S`) and at exit. An eval's server writes its `server_gpu.csv` there too, under the eval's run name.

```bash
hf buckets ls subham8247/gtm-research-runs -R
hf buckets sync hf://buckets/subham8247/gtm-research-runs/eval/gtm-research ./gtm-research-eval
hf buckets sync hf://buckets/subham8247/gtm-research-runs/runs/<run name> ./<run name>
```

## Files

- `common.sh`: what the launchers share; the staging, the secret scan, and the two `hf jobs run` commands of a run.
- `probe.sh`, `eval_smoke.sh`, `eval_full.sh`, `eval_ablate.sh`, `train_smoke.sh`, `overfit32.sh`: the launchers. They run on macOS's bash 3.2.
- `server.sh`, `trainer.sh`, `eval_client.sh`, `job_setup.sh`: what runs inside the jobs.
- `job_tools.py`: the heartbeat, the health wait, the trainer's config, and the probe.

## Not yet checked on HuggingFace

None of this has run on HuggingFace yet. These are the open questions, roughly in the order a run would hit them:

- Whether the group's addresses are IPv4. `probe.sh` answers this for cents.
- Whether the timeouts leave enough room for pulling Halo's images, which are many GB, and whether a cpu-upgrade client's 50 GB disk holds the training image. If it does not, set `GTM_CLIENT_FLAVOR=cpu-xl` ($1.00/h).
- Whether the training image runs `gtm_research` from the copied checkout without extra packages. The Modal script assumed the same and never reached a GPU.
- Whether eval.sh's writable snapshot copy works on the bucket mount, and whether two evals running at once can both record into it.
- Linkup Pause from inside a job: no Pause call has been made from HuggingFace yet, so the first train_smoke.sh is also the check that the key reaches the Ray actors and that the pacer holds under 32 concurrent rollouts.
- The a100-large price, $2.50/h, read from the pricing page, not from `hf jobs hardware`.
- The RTX PRO 6000 flavor ($2.75/h, 96 GB) holds gpt-oss-20b's 40 GB of BF16 weights, but Halo has validated nothing on it, and these scripts pin the Hopper image.
