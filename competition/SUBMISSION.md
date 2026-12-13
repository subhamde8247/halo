# Submission

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter
- Team lead: @subhamde8247
- Final code: https://github.com/subhamde8247/halo/tree/work

## What changed and why

I added a sales research environment, named `gtm_research` in the code, under [`halo/environments/tasks/gtm_research/`](https://github.com/subhamde8247/halo/tree/work/halo/environments/tasks/gtm_research). An agent answers a seller's research questions about a company's funding, hiring, technology and acquisitions, and helps the seller find prospects, by searching the web and reading job boards and news articles. It gives back grounded information backed by links. A grader scores replies against gold data collected either from sumble.com or mined separately from public job boards with larger open-weight models. I then trained a LoRA adapter for gpt-oss-20b on the environment with Halo. Recipes are under [`examples/grpo/environmental/gptoss/vllm/`](https://github.com/subhamde8247/halo/tree/work/examples/grpo/environmental/gptoss/vllm), launchers under [`examples/grpo/environmental/gtm-research/`](https://github.com/subhamde8247/halo/tree/work/examples/grpo/environmental/gtm-research), and tests under [`tests/cpu/environments/`](https://github.com/subhamde8247/halo/tree/work/tests/cpu/environments), in the files named `test_gtm_research*.py`.

## Result

Mean task score on the 223 test tasks of dataset config `discovery_v1`, from `eval.sh` with seeds 0, 1 and 2. Base model 0.361. Trained adapter 0.447.

Conditions. One sample per task per seed, 3 repeats, 30 turns, temperature 1.0, top_p 1.0, 4096 tokens per call and 22,500 per episode, 65536-token window, Linkup Pause search, job boards frozen on 2026-12-05, one B300 GPU. The score is the plain grader score, which `eval.sh` prints as `mean_score`. Per seed it reads 0.364, 0.367 and 0.354 for base and 0.449, 0.447 and 0.444 for the adapter. No interval exists for these numbers. The script also prints `mean_reward`, which includes small tool and turn penalties, and the family rows below are that number.

| Family, mean_reward | Base | Trained |
|---|---|---|
| Team tech, 36 tasks | 0.386 | 0.545 |
| Funding, 30 tasks | 0.218 | 0.275 |
| Hiring, 72 tasks | 0.259 | 0.331 |
| Tech presence, 8 tasks | 0.500 | 0.871 |
| Open stack, 39 tasks | 0.357 | 0.434 |
| M&A, 38 tasks | 0.590 | 0.621 |

The statistical evidence is a paired measurement through the training launcher, 223 tasks with 3 samples each. It gave 0.376 for base and 0.448 for the adapter, a difference of 0.072 with a 95% interval of 0.049 to 0.095.

## How to reproduce

Training from the base model, the command in `run.command`. 5 B300 GPUs on one node, about 1,280 minutes, `LINKUP_PAUSE_API_KEY` on the trainer. The trainer ran in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with `--attn_implementation=flash_attention_4`, which needs that Blackwell image.

```bash
bash examples/grpo/environmental/gtm-research/train_from_scratch.sh
```

It runs three stages, the ttfs recipe for 150 steps, the mixed recipe to step 45 and the discovery2 recipe for 80 steps. It mirrors the Modal launcher's commands and has run only one step of each stage. The Modal launcher produced the adapter and runs from a clean checkout in any Modal workspace with `pip install modal`, a Volume and two secrets, on the same GPUs in about the same time.

```bash
cd examples/grpo/environmental/gtm-research/modal
bash run.sh ttfs
bash run.sh mixed --resume-run <ttfs run> --resume-checkpoint checkpoint-150 --warm-start --extra=--max_steps=45
bash run.sh discovery2 --resume-run <mixed run> --resume-checkpoint checkpoint-45 --warm-start --extra=--max_steps=80
```

I pushed some tool text fixes after stages 1 and 2, after reading the trained model's trajectories. A model trained from scratch with the improved tools might give slightly different results.

Eval, on one node with one GPU. Every command below runs as pasted. The only value to change is the seed.

- Halo image, for the merge and for `eval.sh`, from the repo root: `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
- vLLM image, for serving: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`
- Key: `LINKUP_PAUSE_API_KEY` in the environment of `eval.sh`. No other key, no sandbox and no container start, since the tools are HTTP calls made by the eval process.

```bash
export LINKUP_PAUSE_API_KEY=<your Linkup Pause key>
export WORK=/scratch/sales-research
mkdir -p "$WORK"
```

Step 1, adapter only. Download the adapter at a pinned revision and fold it into the base model. vLLM's `--enable-lora` does not serve gpt-oss expert LoRA, so the merge stays. The script picks its streaming merge by itself for this adapter and loads no model.

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('subham8247/gpt-oss-20b-sales-research-lora', revision='ce04dfa929680159a86e66070a3597673fbe0fbd', local_dir='$WORK/adapter')"

python3 scripts/after_training/merge_peft_adapters.py --adapter_dir "$WORK/adapter" --output_dir "$WORK/merged"
```

Step 2, serve one model at a time on port 8000. The vLLM image's entrypoint is `vllm serve`. The two commands differ only in the model, the served name and the tokenizer flag.

Base model, served as `unsloth/gpt-oss-20b-BF16`:

```bash
docker run --rm --gpus '"device=0"' --network host -v "$PWD:$PWD" \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  unsloth/gpt-oss-20b-BF16 --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --enable-auto-tool-choice --tool-call-parser gpt_oss_text \
  --chat-template "$PWD/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --max-model-len 65536 --served-model-name unsloth/gpt-oss-20b-BF16
```

Trained adapter, served as `sales-research-lora`:

```bash
docker run --rm --gpus '"device=0"' --network host -v "$PWD:$PWD" -v "$WORK:$WORK" \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  "$WORK/merged" --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --enable-auto-tool-choice --tool-call-parser gpt_oss_text \
  --chat-template "$PWD/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --max-model-len 65536 --served-model-name sales-research-lora --tokenizer unsloth/gpt-oss-20b-BF16
```

Step 3, score the model that is being served. Run once per seed, 0, 1 and 2.

```bash
# base model
VLLM_SERVER_URL=http://127.0.0.1:8000 bash examples/grpo/environmental/gtm-research/eval.sh --model unsloth/gpt-oss-20b-BF16 --seed 0

# trained adapter
VLLM_SERVER_URL=http://127.0.0.1:8000 bash examples/grpo/environmental/gtm-research/eval.sh --model sales-research-lora --seed 0
```

The Step 3 line is `finetune.eval_command`. It pins the sampling above through the eval recipe `gptoss-20b-gtm-research-lora-ep1-discovery-eval-onebox.yaml`, so base and adapter sample alike. It reads `subham8247/gtm-research-rl` and `subham8247/gtm-research-frozen-boards` from Hugging Face. The number to compare with the result above is the `mean_score` line it prints.

### Fresh tasks

Dataset config `fresh_v1` holds 127 test tasks that no other published config asks, and the generator serves them before it builds new hiring and team tech tasks from the frozen boards.

```bash
python scripts/before_training/generate_gtm_research_tasks.py --family hiring_rank_range --n 100 --seed 1 --out /tmp/gtm-tasks/hiring.parquet
VLLM_SERVER_URL=http://127.0.0.1:8000 bash examples/grpo/environmental/gtm-research/eval.sh --model sales-research-lora --seed 0 --tasks_file /tmp/gtm-tasks/hiring.parquet
```

## What it builds on

Nothing. I reused no one else's published work, so `builds_on` is empty. The sumble.com data behind four answer keys is listed under third-party materials in the write-up.

## Where the model falls short

Where the model still falls short is search quality. In an analysis of funding episodes, about 70% of the missed answer-key items were never on any page the model opened. When a qualifying round did appear on a page, the model reported it 82 to 90% of the time. The model needs to write better search queries that bring back better results.

Better search is the main thing I would work on next, with training aimed at query choice and a more complete answer key for funding and M&A.

## Acknowledgment

- Rules read and accepted by: @subhamde8247, 2026-12-04

Trajectories. Claude Code session logs through Dec 12, 03:25 UTC. Company-internal tool results are redacted and marked in place, and the last day of work is not included.
