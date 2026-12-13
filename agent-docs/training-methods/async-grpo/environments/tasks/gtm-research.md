# GTM Research

`gtm_research` (`halo/environments/tasks/gtm_research/`) trains an agent to answer company-research questions: which teams at a company use a technology, which of five companies hires most, which startups raised a round. It is a port of the gtm_bench harness. The model gets three tools, `web_search`, `fetch_page` and `search_job_board`, with gtm_bench's schemas and result shapes, and finishes with one JSON object. The reward is the gtm_bench grader's score of that object: `[0, 1]` under most rules, `[-1, 1]` under the two signed rules (see [Grading](#grading)).

Recipes live in `examples/grpo/environmental/gptoss/vllm/`. The shipped adapter trains in three stages: `gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml` for 150 steps from the base model, then `gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml` for 45 steps from stage 1's adapters, then `gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml` for 80 steps from stage 2's adapters. Stage 3 trains on config `discovery_v1`, whose train split adds M&A tasks, with the training-only `padding_penalty_by_rule`, `repeat_penalty` and `refetch_penalty` terms. `gptoss-20b-gtm-research-lora-ep1-discovery-eval-onebox.yaml` is the eval recipe. `gptoss-20b-gtm-research-lora-ep1.yaml` is the base recipe the others started from.

## Dataset

`scripts/before_training/build_gtm_research_dataset.py` turns gtm_bench task CSVs into rows of `prompt`, `answer` (the gold answer as compact JSON), `family`, `task_id`, `grading_rule` and `answer_format_block`. `prompt` becomes the user message and holds only the ask. `answer_format_block` holds the reply shape and label meanings, and the environment appends it to the system prompt after a blank line, as gtm_bench's `agent.system_prompt` does. A row with an empty block gets the plain system prompt, so task sets before v3.2 run as they did. `answer` stays in the episode context. The builder refuses a row whose prompt or block quotes a gold URL or the whole gold answer, and `--overfit_tasks 32` adds a subset drawn round-robin across families. `--heldout` writes rows kept out of both splits as `heldout.jsonl`, pushed as config `heldout` (split `test`). `--variant_train` and `--variant_test` write a second task set, pushed as config `--variant_config` (default: the ext set's name). The builder refuses a task id that appears twice in one config.

[`task_set.env`](../../../../../examples/grpo/environmental/gtm-research/task_set.env) names the current task sets, and the builder's `--gtm_bench`, `eval.sh`, the Modal jobs and gtm_bench's `publish_hf.sh` all read it, so a new set is one edit there. It names `v3_5` (v3.4 with `open_stack` graded by `open_stack_grounded_named_prior` and one `evidence_url` sentence in its answer format block; v3.4 graded `team_tech` by `team_tech_norm`) and `ext_v4` (ext v3, the Workday hiring-rank additions, with `team_tech` graded by `team_tech_norm`), with Linkup Rewind days 2026-12-03 and 2026-12-05. A build stops, naming the files, when the set's CSVs are missing, so nothing falls back to an older set:

| Config | Files under gtm_bench's `data/` |
|---|---|
| default | `tasks_<GTM_TASK_SET>_train.csv` / `tasks_<GTM_TASK_SET>_eval.csv` |
| `overfit32` | 32 rows of the default train file, drawn round-robin across families |
| `heldout` | `tasks_<GTM_TASK_SET>_heldout_people_count.csv` |
| `<GTM_EXT_TASK_SET>` | `tasks_<GTM_EXT_TASK_SET>_train.csv` / `tasks_<GTM_EXT_TASK_SET>_eval.csv` |

The published `subham8247/gtm-research-rl` holds configs `discovery_v1` (its default), `mixed_v1`, `tt_fs_v3` and `fresh_v1` (see [Generate fresh tasks](#generate-fresh-tasks)); the configs in this table are not published, so `eval.sh --config default` and a recipe that names the dataset without a config cannot load them from it. The `*_fresh.csv` files are not built. The ext gold was read from job boards frozen on 2026-12-05, so run that config with `frozen_boards_dir` or `frozen_boards_repo` set (see [Frozen job boards](#frozen-job-boards)). The `main` and `main_eval` recipes and launcher kinds belong to an earlier arm whose config, `main_arm`, is no longer published; the shipped adapter never trained on it.

```bash
python scripts/before_training/build_gtm_research_dataset.py \
    --gtm_bench <gtm_bench checkout> --output_dir <outside the repo>/gtm-research-rl --overfit_tasks 32
```

Pass `family`, `task_id`, `grading_rule` and `answer_format_block` through `context_fields`. Without `answer_format_block` there, an episode of v3.2 or later gets no reply format at all. `grading_rule` picks the rule and falls back to `family`, so a row can move to a new rule without a new family name.

## Grading

`grading.py` is gtm_bench's `grader.py` with the harness-only helpers removed. Each rule is one function plus one `GRADING_RULES` entry naming the answer keys `parse_answer` looks for. The grader reads the gold answer only inside its rule, so a new gold shape changes that rule and nothing else.

v3.2 rows name these rules in `grading_rule`, each matching gtm_bench's grader: `tech_presence_v2_chance`, `list_qualification_v2_chance`, `open_stack_beyond_prior`, `hiring_rank_tied` and `hiring_rank_range_tied`, plus the `hiring_rank_range` family rule. The two `_chance` rules are signed. They score -1 to 1 with chance at 0: a wrong label is -1, "unknown" is 0, and a reply that does not parse is -1, so a broken reply never beats a guess. `team_tech_norm` is `team_tech` with a second pass that gives a listed name the first pass left unmatched a free gold team by normalised name (accents, case, unit words such as "équipe" or "squad", bracketed text, region words, acronyms, contained names; a bracketed part or segment matches only by the same words). Task sets v3.4 and ext v4 grade team_tech rows with it. `open_stack_prior_if_wrong`, `open_stack_grounded` and `open_stack_grounded_prior` are proposals no task file names. The two grounded rules read the URLs the episode showed (`shown_urls` in `grade`), which the environment does not collect yet, so it refuses a row that names one.

`hiring_order_gate` (default `off`) switches how `hiring_rank_tied` and `hiring_rank_range_tied` score; no other rule reads it. `off` is gtm_bench's rule: 70% order agreement rescaled by `2x - 1`, 30% count credit, each company's credit weighted by the share of its pairs ordered right. That paid about 0.8 for the right order with counts 2 to 4 times off. `near` is a training-time variant with no gtm_bench twin. A graded pair earns order credit only when the reply orders it right and both companies' count credit is at least `hiring_near_credit`, 0.5 by default (within about 1.41x of gold, or of the nearer end of the accepted range). Order is the share of such pairs with no rescale, the count term is the plain mean count credit, and the score is `0.7 * order + 0.3 * count term`. A reply giving every company the same count scores 0, and a task with no graded pair scores the mean count credit. Under either gate a tied hiring episode keeps `hiring` in its `gtm_grade` info (gate, order term, graded, agreeing and gated pairs, mean count credit) and logs `episode/hiring_order` and `episode/hiring_count_credit`, which the trainer also slices by family and task.

`EpisodeGrade` takes an objective in `[0, 1]`, so a signed score is split in two. The objective is `max(0, score)`. The `below_chance` shaping component is `weight * min(0, score)`, where `weight` is the environment reward term's weight. Under the default `rewards: [{source: environment}]` the episode reward is the grader's score, -1 to 1, before the protocol's tool and turn penalties. With an `exponent` other than 1 on the environment term, the positive part is raised to it and the negative part stays linear. `outcome/score` logs the signed score, and `outcome/solve_rate` counts episodes that scored 1.

An episode that ends without a text answer scores the rule's floor, 0 or -1, including one whose last answer turn calls a tool. A gold answer the rule cannot read marks the episode invalid, so a dataset fault leaves the group baseline instead of teaching 0.

## Tool modes

| `tool_mode` | Reads the snapshot | Calls the web | Records |
|---|---|---|---|
| `replay` (default) | yes | no; a miss answers `not in snapshot` | no |
| `replay-or-live` | yes | on a miss | the miss |
| `record` | no | yes | everything not transient |
| `live` | no | yes | no |

A snapshot is the tree gtm_bench records, `<tool>/<sha256[:2]>/<sha256>.json`, keyed exactly as gtm_bench keys it, so its recordings replay here and these record there. `snapshot_dir` names a local tree; `snapshot_repo` names a HuggingFace dataset fetched once per process on the first tool call. The recording modes need a writable `snapshot_dir`.

A miss is a JSON answer, not a tool error, so it is not charged `tool_error_penalty`. `episode/snapshot_misses` counts them: when it climbs, the policy has drifted from the recorded queries and the snapshot needs another recording pass.

The live tools need outbound network. Search goes through Tavily (`TAVILY_API_KEY`), Firecrawl (`FIRECRAWL_API_KEY`), Linkup's public API (`LINKUP_API_KEY`, the name the competition guide gives a Linkup key) or the Linkup Training platform's Pause (`LINKUP_PAUSE_API_KEY`) and Rewind (`LINKUP_REWIND_API_KEY`), chosen by `search_provider` (see [Linkup Pause and Rewind](#linkup-pause-and-rewind)). Linkup runs at standard depth with `searchResults` output, so no LLM answer comes back; its HTTP 429 means either out of credit or too many requests, and only the first writes the quota marker. A Linkup 400 that says the query found nothing comes back as zero results. A page that comes back blocked, empty or as a JavaScript shell is rendered through Jina Reader (`JINA_API_KEY` optional), which also reads PDFs. Workday boards are read with the `curl` binary. Every fetch resolves the host, refuses private, loopback and metadata addresses, connects to the address it checked, and checks each redirect again.

### Linkup Pause and Rewind

The competition's Linkup credits are on the Linkup Training platform, two services with their own keys. `linkup_pause` searches a frozen snapshot of the web, so the same query returns the same hits. `linkup_rewind` searches the web as it stood on one day, `rewind_as_of` (default `2026-12-03`; `eval.sh` passes `task_set.env`'s day for the config, `2026-12-05` for the ext set). A row with an `as_of` field in `context_fields` uses its own day. Pause's `search_profile` (`lexical`, `hybrid` or `hybrid-rerank`) is sent only when set; the server otherwise uses the highest the key allows. Both give gtm_bench's result shape, `max_results` maps to Pause's `hits`, and Rewind's full page text is cut to the snippet length. A `web_search` key names the provider, Pause's profile when set and Rewind's day, so a recording replays only under the settings that made it.

`fetch_page` reads from the provider when `provider_fetch` is on (the default) and the URL came back from that provider's search earlier in the same episode. Pause reads the page by the `doc_id` its search returned, and Rewind by the URL exactly as its search spelled it, on the same day. A page the provider has no copy of (404, or a Pause hit without a `doc_id`) falls back to the usual fetch. Frozen job boards still answer first. The point is reproducibility: a judge's rerun reads the same frozen pages, where a live fetch would read whatever the site serves that day. Search rows keep their `doc_id` in the recording, which is how a replay knows where to read, and the model never sees it. A provider page is recorded under its own key (`page_source` in the key), and a "no copy" answer is recorded too, so a replay falls back exactly as the live run did. `episode/page_source_answers` counts provider pages.

A 403 is a spent key quota, or a Rewind key without Rewind, and writes the quota marker like Tavily's 432. 429 and 503/504 (Pause) or 502/503 (Rewind) are retried with backoff. 400, 401 and 415 come back as an error result naming the status. A Rewind day with no data (422) is an error result. Each 200 carries `X-Quota-Remaining`, which lands in `episode/search_quota_remaining`. Both services allow 100 requests a second per key; the pacer allows half that by default, over a one-second window that searches and fetches share. The contract is the competition's participant guide, not a captured reply, so the first live run is the check.

### Frozen job boards

`frozen_boards_dir` names a directory of gtm_bench's frozen boards (`<oid>.json.gz`, written by its `taskgen/snapshot_boards.py`); `frozen_boards_repo` names a HuggingFace dataset holding them, fetched once per process. The first job-board call reads every file, 32 at a time, under a lock the episode's other calls wait on; give it a local directory, since over a network mount such as `hf://` each file costs a round trip. The published dataset uses a neutral schema: `company_name` and `company_domain` for gtm_bench's `sumble_name` and `sumble_domain`, a hashed `record_id` and an `index_order` rank in place of `oid`, and no post count. The reader takes both. When set, `search_job_board` answers from the frozen jobs whenever its company, domain, board URL or slug resolves to a frozen board, and `fetch_page` answers for a posting or listing URL on one. A posting the frozen copy does not hold gets an error instead of the live page. Every other call falls through to the tool mode. Frozen answers come first in every mode, are never recorded, carry `"frozen": true` and `snapshot_date`, and count in `episode/frozen_board_answers`. The model reads them through the same size cuts as any other result.

## Configuration

```yaml
environment_type: gtm_research
max_turns: 8                 # class default 12; counts the answer turn: max_turns - 1 research turns and one to answer
environment_kwargs:
  tool_mode: replay-or-live
  search_provider: linkup_pause
  snapshot_dir: /tmp/halo/gtm-research-snapshot-cache/<run>
  render_fallback: false
  frozen_boards_repo: subham8247/gtm-research-frozen-boards
  wrap_up_turns: 2
  max_tool_calls_per_turn: 3
```

See [Training on Linkup Pause](#training-on-linkup-pause) for the shipped recipes' full tool settings.

| Knob | Default | Effect |
|---|---|---|
| `tool_mode` | `replay` | See [Tool modes](#tool-modes) |
| `snapshot_dir` / `snapshot_repo` / `snapshot_revision` | none | The snapshot; one of the two is required unless `tool_mode: live` |
| `frozen_boards_dir` / `frozen_boards_repo` / `frozen_boards_revision` | none | Frozen job boards answered ahead of the tool mode; the ext config needs one |
| `search_provider` | `tavily` | `tavily`, `firecrawl`, `linkup`, `linkup_pause` or `linkup_rewind`. It is part of a `web_search` key, so it must match the provider the snapshot was recorded with: a Tavily recording replays no Linkup search |
| `search_profile` | none | Linkup Pause's retrieval profile; none leaves it to the server |
| `rewind_as_of` | `2026-12-03` | Linkup Rewind's day; a row's `as_of` field overrides it |
| `provider_fetch` | `true` | Under Pause or Rewind, `fetch_page` reads a URL the episode's search returned from the provider's copy |
| `cache_dir` | `$HALO_DATA_ROOT/gtm_research/cache` | Live-mode page and board cache. The lock and state files that pace Workday and search requests across processes live under the local temp directory (`gtm_pacing/`), one set per `cache_dir` path, since `flock` on a network or FUSE mount is unreliable; processes on one host share them, hosts do not |
| `search_requests_per_minute` | provider's (Tavily 30, Firecrawl 10, Linkup 300, Pause and Rewind 3000) | Search rate limit across processes sharing `cache_dir`; Pause and Rewind pace it per second |
| `job_board_budget_s` | `100` | Wall-clock budget of one live `search_job_board` call; every board download, SmartRecruiters page and resolver request in it gets a timeout cut to what is left |
| `fetch_deadline_s` | `30` | Wall-clock budget of one live `fetch_page`: DNS, every redirect hop, the body read and the render. Past it the call answers `error_class: timeout` |
| `render_fallback` | `true` | `false` never calls Jina Reader, neither after a blocked or empty fetch nor for `render: true`; under Pause or Rewind the provider's copy of the page stands in for a blocked or empty plain fetch. Jina is not a competition partner, so `false` with `linkup_pause` or `linkup_rewind` is the likely competition submission setting. `false` also rewords what the model reads: `fetch_page`'s description and its `render` argument, and the default system prompt's `fetch_page` line, say there is no browser and that a page needing JavaScript, a blocked page or a PDF may come back empty or as an error. `true` keeps gtm_bench's words |
| `tool_call_timeout_s` | `120` | Bound on any one tool call, which runs on the environment's pool of 64 threads; past it the call answers `{"error": "tool call timed out after N s", "error_class": "timeout"}` as a normal result, and the thread is left to finish. Must exceed `job_board_budget_s` and `fetch_deadline_s` |
| `wrap_up_turns` | gtm_bench's scaling | Research turns left when the wrap-up notice goes out; `0` sends none |
| `final_answer_turn` | `true` | The last of `max_turns` is the answer turn: its tool calls are not run, and the episode ends unanswered. `false` runs them as on any turn |
| `answer_turn_tools` | `false` | Whether answer turns' requests carry the tool schema; gtm_bench's carry none ([Answer turn](#answer-turn)) |
| `answer_retries` | `1` | Answer turns past the first that an answer turn without an answer earns (gtm_bench's `max_answer_attempts - 1`); `0` ends the episode at the floor after the first |
| `reasoning_effort_research` / `reasoning_effort_answer` | none | The level research and answer turns state in place of `reasoning_effort`; none keeps it |
| `keep_reasoning_across_turns` | `false` | Keep every tool-calling turn's reasoning in later prompts, written as the analysis text before its call; refused beside `carry_reasoning` |
| `clean_replayed_reasoning` | `false` | The reasoning later prompts replay (under `keep_reasoning_across_turns` or `carry_reasoning`) loses the parser's leftover channel names: one leading `analysis` glued to the next character, and one trailing `assistant`, `assistantanalysis` or `assistantcommentary` at the very end, with the whitespace around them. A bare `assistant` after a space stays, and a marker stays when the text left after the cut would show another. The turn's own reasoning, its tokens and its grade are unchanged. Refused without one of those two settings |
| `fetch_page_chars` | `3000` | Characters of page text one `fetch_page` returns, `1` to `6000` |
| `search_snippet_chars` | `240` | Characters of each search snippet |
| `job_board_jobs` / `job_snippet_chars` | `8` / `150` | Jobs one `search_job_board` result lists, and the characters of each job's snippet |
| `tool_view` | `v2` | Version of the tool outputs the model sees ([Tool view](#tool-view)); `v1` gives every output as it was before the switch, byte for byte |
| `keep_tool_results` | none | Tool results each prompt shows whole, the most recent ones; older ones become a stub ([Context budget](#context-budget)). None or `0` shows every result |
| `fit_job_board_pages` | `false` | A `search_job_board` result longer than `max_observation_chars` is made to fit whole instead of being cut mid-JSON: every listed job's snippet is cut to one length, the longest that fits, and `note` says so; when empty snippets still do not fit, jobs are dropped from the end of the page and `jobs_left_off` and `page_size_that_fits` say how many and which `page_size` lists a whole page. Every other job field and every count stay. `false` cuts as runs before this setting did |
| `elided_result_chars` | `200` | Characters of an old result's text its stub keeps |
| `elided_job_urls` | `25` | Listed jobs whose title and url a shortened `search_job_board` result keeps, so the answer can cite postings without searching the board again ([Context budget](#context-budget)). `0` gives the stub of runs before this setting, which kept none |
| `context_budget_tokens` | none | Prompt tokens past which research ends and the answer turns follow ([Context budget](#context-budget)); needs `final_answer_turn: true` |
| `budget_wrap_up_frac` | `0.75` | Share of `context_budget_tokens` past which the budget's wrap-up notice goes out once |
| `slice_by_task` | `false` | Each episode also carries a `task` slice of its row's `task_id` beside `family`, so the trainer logs `task/<task_id>/reward`, `task/<task_id>/count`, `task/<task_id>/solve_rate` and the rest of the sliced metrics each step. Meant for an overfit set of a few tasks: on a full train set it adds a key set per task. Needs `task_id` in `context_fields` |
| `hiring_order_gate` | `off` | How the tied hiring rules score order: `off` as gtm_bench grades, `near` credits a rightly ordered pair only when both counts are near gold (see Grading). An unknown value is refused at construction |
| `hiring_near_credit` | `0.5` | The count credit both companies of a pair need for order credit wherever hiring order is gated `near`, including under `evidence_credit: on`. 0.25 admits counts within about 2x of gold. A value outside (0, 1] is refused at construction |
| `job_board_function_filter` | `off` | `off`, `on` or `per_task` (`false` and `true` read as `off` and `on`). On, under `tool_view: v2`, `search_job_board` gains a `function` argument (`software_data`, `sales`, `marketing`, `finance`, `hr`, `legal`) and its result gains `matched_function` and `function_rule` (see [Tool view](#tool-view)). `per_task` turns it on only for rows whose `job_board_function_filter` column is true; the other rows' requests, the trainer's re-render and scoring samples carry the schema without `function`, and their calls with it are refused. The column must be in `context_fields`, and hiring rows are also sliced `hiring_filter/on` and `hiring_filter/off`. Off, the schema and results are unchanged byte for byte; under `v1` anything but `off` is refused at construction |
| `neutral_backed_extras` | none | Under `evidence_credit: on`, the rules named (`funding_screen`, `mna_screen`) charge nothing in precision for an extra a shown text backs; unbacked extras and filter breakers keep their cost. Logs `episode/neutral_extras` |
| `neutral_extra_backing` | `named` | Which backed extras `neutral_backed_extras` frees: `named` every one the usual check backs (a text naming the company and an amount within 1.6x, or the target and the acquirer), `dated` only one whose backing text also writes a year the prompt names and, for M&A, names the acquirer other than as `<word> & Co`; `prompt_filters` as `dated`, but the backing text must show, within 300 characters of the item's name, a date in the prompt's window (a month of it with its year, or the year when the window spans whole years), the headquarters place the prompt names (country, adjective or a major city) and the round stage it asks for |
| `amount_near_company` | none | Under `evidence_credit: on`, the rules named (`funding_screen`) back a listed company only with an amount within 1.6x of the stated one written within 150 characters of the company's name, and read the €, £ and ₹ marks of shown pages as EUR, GBP and INR. A rule outside that list is refused at construction |
| `count_near_shown` | none | Under `evidence_credit: on`, the hiring rules named (`hiring_rank_tied`, `hiring_rank_range_tied`) back a stated count only when it is within 1.41x either way of a count a `search_job_board` call for that company returned for its query: a match total (`matched`, `matched_any`, `matched_title`, `matched_function`), one of those summed over the company's distinct queries, or a count of distinct postings listed. Off, a count is backed when it is at most the largest figure shown, so a small guess passes. Board totals and per-department counts never back. A rule outside that list is refused at construction |
| `progress_credit` | none | Training only. Maps rules (`funding_screen`, `team_tech`, `team_tech_norm`) to a weight w in [0, 1] and needs `evidence_credit: on`. An answered episode of a named rule earns the shaping component `progress_credit` = w x progress x (1 - score), logged as `reward/progress_credit` beside the unchanged `reward/objective` and `outcome/score`, with the progress share as `episode/progress`. Progress for `funding_screen` is the share of gold rounds a tool result names with the round's amount (within 1.6x) written within 150 characters of the name, listed or not. For the team rules it is the share of gold teams that a page the reply cites names with the technology and the company, cited by a listed gold team or by a specific listed name that is not a board department label or the cited posting's title. The reward stays at most 1, and listing a gold item always pays more than only finding it. Leave it out of eval recipes, so their reward is the plain score |
| `discovery_weight` | 0 | Training only. A weight w in [0, 1]. An episode of `funding_screen`, `mna_screen` or an open_stack rule whose reply parses earns the shaping component `discovery`, so its reward is (1 - w) x score + w x discovery share, logged as `reward/discovery` beside the unchanged `outcome/score` and `reward/objective`, with the share as `episode/discovery_share`. The share counts gold items that the text of at least one `fetch_page` result names, read whole even after the prompt shortened it to a stub; search and job-board results never count. A funding round counts when a page names the company with an amount within 1.6x of the round's written within 150 characters of the name; an M&A target or open_stack product counts when one page names it (by name, alias, domain or a known alternate spelling) and also the company the prompt asks about (the acquirer, or the company whose stack it is) by name, its first word or its domain. An integration page, or a documentation page on another company's host, never counts, as under `evidence_credit`. A prompt with no company the templates' cues find pays no discovery. Leave it out of eval recipes |
| `padding_penalty`, `padding_penalty_cap`, `padding_penalty_rules`, `padding_penalty_by_rule` | 0, 0.2, the discovery rules, none | Training only, needs `evidence_credit: on`. An episode of a rule in `padding_penalty_rules` (any of `funding_screen`, `mna_screen`, the open_stack rules, `team_tech`, `team_tech_norm`, `subsidiary_tech_v2`) pays `reward/padding_penalty` = -min(cap, penalty x unbacked extras): listed items gold does not hold and no tool result backs. `padding_penalty_by_rule` maps rules of `padding_penalty_rules` to their own per-item penalty in place of `padding_penalty` (`{open_stack: 0.05}`); a rule it names outside `padding_penalty_rules` is refused. It charges at a score of 0 too, where the precision term charges nothing, but never takes the reward below 0. Logs `episode/padded_items`. Leave it out of eval recipes |
| `repeat_penalty`, `repeat_penalty_cap` | 0, 0.1 | Training only, every rule. Pays `reward/repeat_penalty` = -min(cap, penalty x repeats), never taking the reward below 0, and logs `episode/repeat_calls`. A repeat is a call in a later turn to the same tool with the same request as the most recent such call, whose result was not an error or empty and was still whole in the prompt (one of the last `keep_tool_results`). The same request is the same page host and path, offset and query string; the same search query, lowercased and without punctuation; or the same job-board arguments and page. Leave it out of eval recipes |
| `refetch_penalty`, `refetch_penalty_cap` | 0, 0 | Training only, every rule. Pays `reward/refetch_penalty` = -min(cap, penalty x refetches) after the other penalties, never taking the reward below 0, and logs `episode/refetch_calls`. A refetch is a `fetch_page` call with the same page host and path, offset and query string as an earlier `fetch_page` call whose result was not an error or empty, whose page names no gold item that no earlier fetched page named, by the `discovery_weight` rule above. It counts whether or not the earlier result is still whole in the prompt, and in the same turn too; a call `repeat_penalty` charged is not charged again. On a rule outside the discovery rules, or a prompt with no company the cues find, no page names a gold item. A penalty with a cap of 0 is refused. Leave it out of eval recipes |

The snapshot keeps gtm_bench's full results: 6000-character page chunks, 25 jobs a page. The four size knobs cut only what the model reads, so a smaller view still replays. A `fetch_page` view reads from the recorded chunk its offset falls in and stops at that chunk's end, and `next_offset` points past what it returned. Under `tool_view: v1` the job count fields (`matched`, `by_team`, `by_department`) still count every matched job, and a note says when the list is cut; `v2` pages the list instead ([Tool view](#tool-view)).

The defaults keep one tool result near 1,000 tokens, so 7 research turns of up to 3 calls fit the 16,384-token window beside the prompt and the turn's output. `max_observation_chars` stays a backstop above them.

### Tool view

`tool_view: v1` is every tool output as it was before the switch, so recorded runs and the snapshot replay unchanged; `job_board_jobs` applies only there. `v2`, the default, mirrors gtm_bench's `GTM_BENCH_TOOL_VIEW=v2` (`gtm_bench/job_board_view.py` on both sides) and changes what the model sees of `search_job_board`:

- `page_size` (default 8, at most 25) jobs per page, and `page` steps through every match, so no match is out of reach.
- `matched_title` counts jobs with the keyword in the title, `matched_any` jobs with it in the title, a board label or the description; `match: title | any` picks which list is paged, title matches first.
- A keyword of several words matches all of them in any order, then any of them with a note; a quoted phrase matches as given; `keyword_interpreted_as` says which.
- Board labels come as `board_department_label` and `board_team_label`, without cost-centre codes or labels that may name a person.
- `posted_after` also takes unpadded dates, month names and spans such as `12 weeks`; a refused value names the accepted forms, and a short window that matches nothing says it is not an "as of" date.
- With `job_board_function_filter: true`, `function` keeps only jobs whose title the fixed rule in `job_functions.py` puts in that function, after `location` and `posted_after` and before `keyword`. `matched_function` counts them, and the counts, labels and listed jobs cover only them. The rule reads titles only; its patterns are frozen copies from the halo-gtm hiring-tool analysis, so do not tune them against task gold. A board without its whole job list at hand (a replayed Workday result) returns `matched_function: null` and a note. Under `evidence_credit: on` the grader reads `matched_function` as a figure the call showed for the company.

The snapshot still records v1 results: `v2` turns the model's arguments into v1 calls and builds its result from the board's whole job list when the frozen boards or the live cache hold it, else from the recorded v1 pages. `web_search` notes a clamped `max_results`.

Halo has no message slot between turns, so the wrap-up and final-turn notices ride in the last tool result of the turn, under a `notice` key, as in gtm_bench's MCP server.

### Live tool limits

No live call waits without bound. `web_search` finishes within 45 seconds, and its rate limiter waits at most 20 of them; past either it answers `{"error": "search is busy, try again in a moment", "error_class": "busy"}`. A DNS lookup gets at most 10 seconds. Under `tool_view: v2`, `fetch_page` also names three failures it used to hide: a host that does not resolve (`error_class: dns`, where v1 says `refused: cannot resolve host`), a bot challenge page such as Cloudflare's "Just a moment..." (`bot_challenge`, after one render attempt), and a page that answers HTTP 200 but says it does not exist (`soft_404`). Each comes with a `hint`. The check reads the title and heading lines of pages under 6,000 characters, so an article that mentions a missing page is still content.

Every call's wall time, from the model's call to its result, is kept per tool in the episode's `tool_latencies_s`. Replayed, frozen and live answers all count, and a timed-out call counts its whole wait. The episode reports `episode/tool_time_s` (the sum), `episode/tool_latency_s_mean` and `episode/tool_latency_s_max`, and `episode/tool_latency_s/<tool>` for each tool it called. The trainer averages each over the episodes that carry it, so the max is the mean of each episode's slowest call. Nothing marks a call as replayed or live, so a falling mean over a run is the cache filling up.

## Answer turn

`max_turns` counts the first answer turn, as gtm_bench's `max_turns` does: turns 1 to `max_turns - 1` research, and the final-turn notice rides in the last research turn's result. Turn `max_turns` is the first answer turn, and `answer_retries` more may follow it, so an episode runs at most `max_turns + answer_retries` turns. Answer turns follow gtm_bench's `next_step` with `final_answer_turn: true`:

- Their requests carry no tool schema unless `answer_turn_tools: true`. The rollout actor and the eval runner both ask the environment per turn (`uses_tools_next_turn`).
- A text reply is graded like any answer. So is a JSON object written beside tool calls.
- A reply with tool calls and no JSON object, a tool call leaked into the text, an empty reply or a cut one is not an answer. Each call gets gtm_bench's "not run: the research budget is spent" result without running, and the turn is flagged so it never trains on a positive advantage. While retries remain, the next turn opens with gtm_bench's retry message, "Your research budget is spent and tools are no longer available. Reply with only the JSON object ...", and counts in `episode/answer_retries`. After the last one the episode ends at the turn cap: the rule's floor, `turn_overflow_penalty` charged, `episode/dropped_tool_calls` counting the calls.
- An empty or cut last research turn gets the final-turn notice instead of the empty-turn nudge, which asks for a tool call.

A tool-less answer turn's prompt differs from the research turns' in its tool block, and a per-turn level, kept reasoning or shortened old results change the prompt too, so with any of them on the environment declares `rewrites_history_in_view`: training needs `train_on_sampled_tokens: true`, the default, which `routing_replay: rollout` needs anyway.

### Context budget

Both knobs mirror gtm_bench's `gtm_bench/context_budget.py`, stub text and budget rule included, and are off by default. `keep_tool_results: N` shortens, in every prompt, each tool result older than the last `N` to one line: `[earlier result shortened] web_search "acme funding 2026": 8 results. First lines: ...`, naming the tool, the call's query, URL or company and keyword, what the result held, its first `elided_result_chars` characters and any notice it carried. One stub differs from gtm_bench's: a `search_job_board` stub also lists the title (cut at 80 characters) and url of its first `elided_job_urls` listed jobs, one `- title: url` line each under `Listed jobs:`, stopping before the list passes 4,000 characters and saying how many it left out. `elided_job_urls: 0` gives gtm_bench's stub. The trajectory keeps every result whole; only `observation_view` shortens, counting from the end of the messages it is given. So the view of the messages before turn `t` is the prompt turn `t` sampled, and the trainer's per-turn row (the engine's prompt ids, or that view re-rendered when the engine returned none) trains on it; a whole-trajectory render would not, which `rewrites_history_in_view` refuses. `context_budget_tokens: B` checks each research turn's results: when the next prompt passes `B` tokens, the results carry the final-turn notice and the answer turns follow as after the last research turn, with `answer_retries` retries; past `budget_wrap_up_frac * B`, when no wrap-up notice went out yet, they carry "Your research budget is nearly spent. ..." once. The next prompt's size is the engine's token count of the last turn's prompt plus gtm_bench's characters / 3.5 estimate of what the view added or shortened since, or the estimate alone when the engine returned no prompt ids. The episode reports `episode/budget_wrap_up`, `episode/budget_forced_answer` and `episode/elided_results` (results shortened in the last turn's prompt).

## Leaked tool calls

The image's text tool parser can pass a malformed call through as text (`commentary to=functions.search_job_boardjson{...`). A research turn whose text carries harmony call framing (`to=functions.<name>`, `<|call|>`, `<|channel|>commentary`), or is one JSON object shaped like a call to a known tool, is not an answer: it is flagged like a refused call, counted in `episode/leaked_tool_calls`, and followed by gtm_bench's message for a call the provider refused, "The provider rejected your last tool call as invalid. Call one of the tools again ..." (the final-turn notice when the answer turn comes next). The turn counts against the budget; gtm_bench's provider rejected the call before it cost a turn. On an answer turn a leaked call counts as a tool call. The parser plugin lives in the image (`--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py`); `server.sh` could point that flag at the mounted checkout's `docker/vllm/plugins/` copy once the launchers stage `docker/`, but nothing relies on that.

## Reasoning

The harmony template states one level in its system message (`Reasoning: <level>`, `medium` when the request names none) and drops every earlier turn's reasoning. `reasoning_effort` is the episode's level, sent as the request's top-level `reasoning_effort`; the recipe's `low` renders `Reasoning: low` on every turn. `reasoning_effort_research` and `reasoning_effort_answer` change it per turn; gtm_bench left research turns at the provider's default and asked for `low` on answer turns.

`keep_reasoning_across_turns: true` writes each tool-calling turn's reasoning into that turn's text, which the template renders as the analysis message before the call, so every later prompt carries it. The cost is prompt tokens: turn `n`'s prompt holds the reasoning of all `n - 1` turns before it, so an episode's prompt tokens grow with the square of its turns and the answer turn needs room for all of it in the served window. The base `carry_reasoning` carries only the last turn's reasoning and needs a template that renders it on a tool-calling turn, which the harmony template does not.

### Training on Linkup Pause

The three shipped recipes search Linkup Pause live and cache what they read. Their tool settings, all under `environment_kwargs`:

- `tool_mode: replay-or-live` with `snapshot_dir` a local directory: the first call with given arguments goes to the web and is recorded, and every later one replays. The recipes name `/tmp/halo/gtm-research-snapshot-cache/<recipe>`; the Modal launcher (`gtm_grpo_onebox.py`) points it at `/tmp/halo/gtm-research-snapshot-cache/<run name>`, so every run starts empty. The environment creates the directory when it checks its backend. Give a run started some other way a fresh directory too, because pages fetched live (not from Pause) change over time.
- `search_provider: linkup_pause`. Pause searches a frozen index, so a `web_search` with the same query, `max_results` and profile returns the same hits in every rollout and step, and replaying the first answer changes nothing. That is what makes the cache valid across rollouts and steps. Under Tavily a cached search would hide the web's drift; under Pause there is none to hide.
- `search_requests_per_minute: 2400`: 40 requests a second, searches and Pause page reads together, shared by every rollout actor on the host. Pause allows 100 a second per key, so an eval or a harness run on the same key (50 a second each by default) can run beside a training run without hitting 429s. The recipes run 32 rollouts at once with at most 3 tool calls a turn, so the pacer only waits when many actors call at the same moment.
- `provider_fetch: true` (the default): `fetch_page` of a URL a Pause search returned earlier in the episode reads Pause's copy of the page by its `doc_id`; any other URL, or one Pause holds no copy of, is fetched live.
- `render_fallback: false`: no Jina Reader. A blocked or empty plain fetch gets Pause's copy when it has one.
- `tool_view: v2` (the default, stated in the recipes).
- `frozen_boards_repo: subham8247/gtm-research-frozen-boards`: job-board reads come from the boards frozen on 2026-12-05. The Modal launcher downloads the repo into the HuggingFace cache before the trainer starts, so each actor's download is a cache hit.

The cache is safe to share between actors. Each recorded call is one JSON file under `<tool>/<sha256[:2]>/<sha256>.json`, written to a temporary file with a unique name (process id and a random suffix) and moved into place with `os.replace`, which is atomic on one file system. Two actors that miss on the same call both search and both write; the last rename wins, a reader sees either no file or a whole one, and with Pause the two results are the same anyway. A transient failure (429, 5xx, timeout) is never recorded. Actors on different hosts would each keep their own cache, which is still correct but saves less.

The trainer process needs `LINKUP_PAUSE_API_KEY`: the backend check refuses to start without it. The Modal launcher gives it to the trainer only, never to the rollout server, and stops the run before the trainer starts when its secret lacks the key. Each search and each Pause page read costs one Linkup credit, and a cache hit costs none. A commented block in each recipe switches back to Tavily (`TAVILY_API_KEY`, 30 searches a minute, Jina on).

## Evaluation

`eval.sh` scores one served model on config `discovery_v1`'s 223 test tasks by default, under the rollout contract of `gptoss-20b-gtm-research-lora-ep1-discovery-eval-onebox.yaml`. The commands below are the ones `modal/eval_sh_onebox.py` runs in its container.

A trained adapter is first folded into the base model, since vLLM's `--enable-lora` does not serve gpt-oss expert LoRA. Run this in the trainer image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) from the repo root; skip it to score the base model:

```bash
python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir <run>/checkpoint-80 --output_dir /scratch/merged/<name>
```

Serve on the vLLM image, whose entrypoint is `vllm serve` (flags: [Rollout Servers](../../../../infrastructure/rollout-servers.md#vllm), [GPT-OSS](../../../../models/gpt-oss.md#serving-for-grpo-vllm)). These are the training server's flags without weight sync and routed-expert capture. `--served-model-name` is the name `eval.sh --model` asks for, and a merged copy takes the base model's tokenizer:

```bash
docker run --rm --gpus '"device=0"' --network host -v "$PWD:$PWD" -v /scratch:/scratch \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  /scratch/merged/<name> --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --enable-auto-tool-choice --tool-call-parser gpt_oss_text \
  --chat-template "$PWD/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --max-model-len 65536 --served-model-name <name> --tokenizer unsloth/gpt-oss-20b-BF16
```

For the base model, serve `unsloth/gpt-oss-20b-BF16` with `--served-model-name unsloth/gpt-oss-20b-BF16` and no `--tokenizer`. Then run the test split, once per seed (`eval_sh_onebox.py`'s full run uses seeds 0, 1 and 2):

```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 bash examples/grpo/environmental/gtm-research/eval.sh \
    --model <name> --seed 0
```

`eval.sh` also takes `--variant <tag>`, appended to the result file names, and the environment overrides `--max_turns`, `--answer_turn_tools`, `--answer_retries`, `--reasoning_effort_research`, `--reasoning_effort_answer`, `--keep_reasoning_across_turns`, `--fetch_page_chars`, `--search_snippet_chars`, `--job_board_jobs`, `--job_snippet_chars`, `--tool_view`, `--max_observation_chars`, `--keep_tool_results`, `--elided_result_chars`, `--elided_job_urls`, `--context_budget_tokens` and `--budget_wrap_up_frac`, each laid over the recipe's value. A larger view or budget needs a larger `--max-model-len` on the server.

The script runs in `replay-or-live` on Linkup Pause by default: a call the snapshot holds replays, and any other goes to the web and is recorded. It needs `LINKUP_PAUSE_API_KEY` and outbound network. Each provider records into its own writable copy under the output directory: `web-snapshot-linkup_pause` starts empty, and `--search_provider tavily` uses `web-snapshot`, a download of the published Tavily snapshot, and needs `TAVILY_API_KEY`. `--tool_mode replay` replays only and needs neither. `linkup_rewind` searches Rewind, and `--rewind_as_of` sets its day (default: `task_set.env`'s day for the config). The search pacer is the provider's default, not the recipe's training setting. Jina Reader stays off unless `--render_fallback true`. Job boards come from the frozen copy: `--frozen_boards_dir` for a local copy, else the dataset `FROZEN_BOARDS_REPO` names (default `subham8247/gtm-research-frozen-boards`); `--no_frozen_boards` reads them live, which the ext and `dev` configs refuse. `--num_examples <n>` runs the first n rows. `--config <GTM_EXT_TASK_SET>` runs the ext tasks.

Results and trajectories go to `$HALO_DATA_ROOT/eval/gtm-research/`, bucketed by family. Mean reward can be negative on the signed rules. The line after the report prints `mean_score`, the mean of `reward/objective`: each episode's grader score floored at 0, without the tool and turn prices `mean_reward` carries. It is the number `eval_sh_onebox.py` reports as `mean_objective`.

On Modal, `examples/grpo/environmental/gtm-research/modal/` runs this eval (`eval_sh_onebox.py`) and the training recipes (`gtm_grpo_onebox.py`), each in one container that holds the rollout server and the client or trainer ([its README](../../../../../examples/grpo/environmental/gtm-research/modal/README.md)).

To retrain the shipped adapter on one 5-GPU node without Modal, run [`train_from_scratch.sh`](../../../../../examples/grpo/environmental/gtm-research/train_from_scratch.sh); `--dry-run` prints its commands.

## Generate fresh tasks

Config `fresh_v1` of `subham8247/gtm-research-rl` is a held-back pool of 127 test tasks that no other published config asks: 83 hiring_rank_range, 21 team_tech, 15 funding_screen and 8 tech_presence_v2. `scripts/before_training/generate_gtm_research_tasks.py` serves that pool first and then builds new tasks. `eval.sh --tasks_file` scores the file it writes:

```bash
python scripts/before_training/generate_gtm_research_tasks.py --family hiring_rank_range --n 100 --seed 1 \
    --out /tmp/gtm-tasks/hiring.parquet
VLLM_SERVER_URL=http://127.0.0.1:8000 bash examples/grpo/environmental/gtm-research/eval.sh \
    --model <name> --seed 0 --tasks_file /tmp/gtm-tasks/hiring.parquet
```

hiring_rank_range and team_tech go past the pool. The script builds them from the frozen boards in `subham8247/gtm-research-frozen-boards` and the posting labels in that dataset's `labels/` folder, with no model call and no API key. A new task never repeats a company and function, or a company and product, that a published or pool row asks. Team tech picks from 45 products: the 13 of the published team_tech tasks and 32 more whose names mean nothing else in a job posting. Generated hiring tasks set `job_board_function_filter` to true, so `search_job_board` takes a `function` argument in them. funding_screen and tech_presence_v2 stop at the pool, because their keys came from sumble.com. M&A and open stack have no fresh tasks. `eval.sh --config fresh_v1` scores the whole pool. `--tasks_file` takes the script's parquet or CSV and runs it under the discovery_v1 recipe, sampling and context fields; it refuses `--no_frozen_boards`, since the gold came from the frozen boards.

## Differences from gtm_bench

- Unknown tool arguments are refused, where gtm_bench dropped them silently. Arguments that are not valid JSON get Halo's Python-literal repair. Under `tool_view: v2`, a call the engine's parser could not read (it arrives as a lone `_raw` argument) is refused with the tool's expected argument shape and the first 200 characters received, priced as any refused call.
- Halo runs at most `max_tool_calls_per_turn` calls a turn and drops the rest.
- The wrap-up and final-turn notices ride in the last tool result; gtm_bench sends them as user messages. The answer retry message and the nudges are user messages on both sides.
- A malformed call costs a research turn; gtm_bench's provider refused it before it cost one, up to two times an episode ([Leaked tool calls](#leaked-tool-calls)).
- The recipe's budget and views are smaller than gtm_bench's: 8 turns (7 research) against 11, 3000-character pages against 6000, 240-character search snippets against 400, 8 jobs with 150-character snippets against 25 with 200, and `reasoning_effort: low` on every turn. Other differences at equal budgets: the wrap-up notice (2 research turns left in the recipe, 3 in gtm_bench at 10 research turns), the token caps (4096 a turn and 12000 an episode, against gtm_bench's 1500 a research turn and 4000 an answer turn), and research turns' level (`medium`, where gtm_bench left it to the provider).
- The token budget counts the engine's prompt tokens where the engine returned them, tool schema and template included; gtm_bench estimates every request as characters / 3.5 of its messages, without the tool schema.
- A tool name with leaked channel text (`web_searchcommentary`) runs as the tool it names, as in gtm_bench, and counts in `episode/tool_name_repairs`.
- Page text comes from an lxml extractor instead of trafilatura, and PDFs go through the render path, since the image has no PDF reader. Live text can differ from a gtm_bench recording of the same page; replayed text does not.
- Only Tavily, Firecrawl, Linkup and the Linkup Training services search; DuckDuckGo, Serper, Brave and Parallel are gone.
