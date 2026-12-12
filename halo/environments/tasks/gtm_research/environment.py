"""``gtm_research``: company-research questions answered with web search, page fetches and job-board searches,
graded by the gtm_bench rule of the task's family. Tools replay recorded results by default; the record and live modes
reach the web, and frozen job boards can answer job-board reads ahead of every mode."""

import contextvars
import dataclasses
import functools
import json
import math
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from halo.config_validation import require_bool, require_finite, require_int, require_text
from halo.env import data_path, env_str
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    LAST_TURN_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, engine_view
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.rollout_config import VALID_REASONING_EFFORTS
from halo.environments.tasks.gtm_research.call_history import (
    episode_calls,
    fetched_contents,
    refetched_calls,
    repeated_calls,
)
from halo.environments.tasks.gtm_research.context_budget import (
    CHARS_PER_TOKEN,
    DEFAULT_BUDGET_WRAP_UP_FRAC,
    DEFAULT_ELIDED_JOB_URLS,
    DEFAULT_ELIDED_RESULT_CHARS,
    budget_action,
    elide_tool_results,
    elided_indices,
    message_chars,
)
from halo.environments.tasks.gtm_research.disk_cache import DiskCache
from halo.environments.tasks.gtm_research.frozen_boards import FrozenBoards, is_frozen_answer
from halo.environments.tasks.gtm_research.grading import (
    DISCOVERY_RULES,
    EVIDENCE_CREDIT_MODES,
    EVIDENCE_RULES,
    EVIDENCE_UNSUPPORTED_CREDIT,
    GRADING_RULES,
    HIRING_GATED_RULES,
    HIRING_ORDER_GATES,
    HIRING_RANK_NEAR_CREDIT,
    SHOWN_TEXT_RULES,
    SHOWN_URL_RULES,
    EpisodeEvidence,
    check_amount_near_company,
    check_count_near_shown,
    check_gold_gated_share,
    check_neutral_backed_extras,
    check_padding_penalty_by_rule,
    check_padding_rules,
    check_progress_credit,
    check_team_unbacked_gold_credit,
    discovered_gold,
    discovery_share,
    grade,
    parse_answer,
    progress_share,
)
from halo.environments.tasks.gtm_research.job_board_view import BoardJobs, search_job_board_v2
from halo.environments.tasks.gtm_research.live_tools import LiveTools, LiveToolSettings
from halo.environments.tasks.gtm_research.result_views import (
    cut_job_snippets,
    fit_job_board_page,
    max_results_note,
    recording_args,
    view_result,
)
from halo.environments.tasks.gtm_research.search_providers import (
    DEFAULT_REWIND_AS_OF,
    PAGE_SOURCE_PROVIDERS,
    SEARCH_PROVIDER_SPECS,
    check_as_of,
    episode_as_of,
)
from halo.environments.tasks.gtm_research.snapshots import (
    TOOL_MODES,
    EpisodePages,
    RecordedTools,
    SnapshotStore,
    ToolMode,
    is_snapshot_miss,
)
from halo.environments.tasks.gtm_research.task_rows import (
    ANSWER_FORMAT_BLOCK_COLUMN,
    GRADING_RULE_COLUMN,
    JOB_BOARD_FUNCTION_FILTER_COLUMN,
)
from halo.environments.tasks.gtm_research.tool_schemas import (
    DEFAULT_TOOL_VIEW,
    FETCH_PAGE,
    SEARCH_JOB_BOARD,
    TOOL_NAMES,
    TOOL_VIEWS,
    WEB_SEARCH,
    ToolOutputLimits,
    canonical_tool_name,
    is_leaked_tool_call,
    tool_descriptions,
    tool_parameters,
)
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolCall,
    NativeToolRegistry,
    NativeToolResult,
    ToolArgumentError,
    ToolParameter,
)
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

# gtm_bench's SYSTEM_PROMPT (gtm_bench/agent.py), word for word: the snapshots were recorded under it.
SYSTEM_PROMPT = """You are a web research agent. You answer questions about companies using evidence you find on the public web.

You have three tools:
- web_search(query, max_results) returns search results with title, url and snippet.
- fetch_page(url, offset, render) returns the main text of a page, PDF or JSON document; use next_offset to read further. Blocked or empty pages are retried in a browser automatically.
- search_job_board(company, keyword, location, posted_after, page) finds a company's job board (Greenhouse, Lever, Ashby, SmartRecruiters or Workday) from its name or domain and searches its open jobs.

For questions about what a company uses, which teams use it, or how much it hires:
1. Call search_job_board with the company's name or domain and a keyword for the technology or function. If it finds no board, look for the company's careers page and pass that URL, or the job board URL, as company.
2. matched is the number of matching jobs; the jobs list is one page of them. by_team and by_department count the matched jobs. Use posted_after for a time window.
3. Read the post bodies of the matches that decide the answer with fetch_page.
4. Tally from what you read, and cite job post URLs as evidence.

Rules:
- Base every claim on pages you found with these tools. Search snippets are leads; fetch the page before relying on it.
- Prefer primary sources: the company's own site, press releases, filings, job boards, and reputable news.
- If the evidence is thin or conflicting, give your best supported answer rather than guessing wildly.
- Cite the URLs your answer relies on, in the URL field the question's format names.
- Finish with exactly one JSON object, in the format the question asks for, with its URL field filled. Put nothing after the JSON object."""
# The default system prompt under render_fallback false, which never loads a page in a browser.
RENDER_ON_FETCH_LINE = (
    "- fetch_page(url, offset, render) returns the main text of a page, PDF or JSON document; use next_offset to read "
    "further. Blocked or empty pages are retried in a browser automatically."
)
RENDER_OFF_FETCH_LINE = (
    "- fetch_page(url, offset, render) returns the main text of a page or JSON document; use next_offset to read "
    "further. There is no browser: pages that need JavaScript, block automated requests or are PDFs may come back "
    "empty or as an error, and fetching the same url again will not help."
)
RENDER_OFF_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(RENDER_ON_FETCH_LINE, RENDER_OFF_FETCH_LINE)

WRAP_UP_NOTICE = (
    "You have {n} research turns left. Finish the lookups that matter most, then reply with your final answer as one "
    "JSON object in the requested format, with its URL field filled."
)
# gtm_bench's BUDGET_WRAP_UP_NUDGE: the wrap-up notice for the token budget, which counts no turns.
BUDGET_WRAP_UP_NOTICE = (
    "Your research budget is nearly spent. Finish the lookups that matter most, then reply with your final answer as "
    "one JSON object in the requested format, with its URL field filled."
)
FINAL_TURN_NOTICE = (
    "You are out of research turns. Reply now with your final answer as one JSON object in the requested format, "
    "with its URL field filled."
)
# gtm_bench's ANSWER_RETRY_NUDGE: what an answer attempt that gave no answer gets before the next one.
ANSWER_RETRY_NUDGE = (
    "Your research budget is spent and tools are no longer available. Reply with only the JSON object in the "
    "requested format, with its URL field filled. No tool calls and no other text."
)
# gtm_bench's TOOL_VALIDATION_NUDGE: what a research turn whose tool call came back malformed gets.
TOOL_VALIDATION_NUDGE = (
    "The provider rejected your last tool call as invalid. Call one of the tools again with arguments that are a "
    "JSON object matching its schema, or reply with your final answer as one JSON object."
)
# gtm_bench's DROPPED_TOOL_RESULT: what a call made on the answer turn gets instead of running.
DROPPED_CALL_RESULT = json.dumps(
    {"error": "not run: the research budget is spent. Reply with your final answer as one JSON object."}
)
# The key gtm_bench's MCP server adds a notice under, which its snapshot seeding strips.
NOTICE_KEY = "notice"
# Search backends and the environment variable each one's key is read from.
SEARCH_PROVIDER_KEYS = {name: spec.key_variable for name, spec in SEARCH_PROVIDER_SPECS.items()}

SNAPSHOT_MISSES_KEY = "snapshot_misses"
FROZEN_ANSWERS_KEY = "frozen_board_answers"
# The shaping component that carries the negative part of a signed rule's score (EpisodeGrade's objective is [0, 1]).
BELOW_CHANCE_COMPONENT = "below_chance"
# The shaping component progress_credit pays, logged as reward/progress_credit apart from reward/objective.
PROGRESS_CREDIT_COMPONENT = "progress_credit"
# The training-only terms discovery_weight, padding_penalty, repeat_penalty and refetch_penalty pay, each logged as
# reward/<name>.
DISCOVERY_COMPONENT = "discovery"
PADDING_PENALTY_COMPONENT = "padding_penalty"
REPEAT_PENALTY_COMPONENT = "repeat_penalty"
REFETCH_PENALTY_COMPONENT = "refetch_penalty"
TOOL_NAME_REPAIRS_KEY = "tool_name_repairs"
GRADE_KEY = "gtm_grade"
DROPPED_CALLS_KEY = "dropped_tool_calls"
QUOTA_REMAINING_KEY = "search_quota_remaining"
PAGE_SOURCE_ANSWERS_KEY = "page_source_answers"
LEAKED_TOOL_CALLS_KEY = "leaked_tool_calls"
ANSWER_RETRIES_KEY = "answer_retries"
# Each tool call's wall seconds by tool name, replayed and frozen answers included, timeouts at their full wait.
TOOL_LATENCIES_KEY = "tool_latencies_s"
# The turn after which the token budget sent the wrap-up notice, and the turn after which it ended research.
BUDGET_WRAP_UP_KEY = "budget_wrap_up_turn"
BUDGET_ANSWER_KEY = "budget_answer_turn"
NOTICES_KEY = "notices"
# A row's own Rewind day, read from the episode context when a dataset carries the column.
AS_OF_COLUMN = "as_of"
REWIND_AS_OF_KEY = "rewind_as_of"
# What the episode's tool results showed the model (an EpisodeEvidence), kept only under a rule that grades it. The "_"
# prefix keeps it out of every record a driver writes or ships, and grading drops it.
EVIDENCE_KEY = "_gtm_evidence"

_PARAMETER_TYPES = {"string": "string", "integer": "integer", "boolean": "boolean"}
# The one argument the gpt-oss tool parser (docker/vllm/plugins/gpt_oss_text_tool_parser.py) sends when a call's
# arguments are not valid JSON, holding the text as written.
UNPARSED_ARGUMENTS_KEY = "_raw"
# Threads running tool handlers under ``tool_call_timeout_s``; a call that times out keeps its thread until it returns,
# so this also caps how many hung calls an environment can hold.
TOOL_CALL_WORKERS = 64


def hiring_grade_parts(breakdown: dict[str, Any], gate: str) -> dict[str, Any]:
    """The parts of a tied hiring rule's grade kept with the episode: the gate, the order term (0 for a reply with no
    ranking or no graded pair), graded and gated pair counts (gated is None under "off") and the plain mean count
    credit, which "off" does not score but logs for comparison."""
    order = breakdown.get("order") or {}
    credits = [row["credit"] for row in breakdown.get("counts") or []]
    return {
        "gate": gate,
        "order": float(order.get("agreement") or 0.0),
        "pairs": int(order.get("pairs") or 0),
        "agreeing": int(order.get("agreeing") or 0),
        "gated": order.get("gated"),
        "count_credit_mean": sum(credits) / len(credits) if credits else 0.0,
    }


def evidence_grade_parts(breakdown: dict[str, Any]) -> dict[str, float]:
    """The evidence parts of an evidence_credit grade kept with the episode: items listed, items a shown text backs,
    extras gold does not hold that no shown text backs, and the evidence share term."""
    evidence = breakdown.get("evidence") or {}
    return {
        "listed": float(evidence.get("listed") or 0),
        "supported_items": float(evidence.get("supported_items") or 0),
        "unsupported_extras": float(evidence.get("unsupported_extras") or 0),
        "share": float(evidence.get("share") or 0.0),
    }


def tool_latency_metrics(latencies: dict[str, list[float]]) -> dict[str, float]:
    """One episode's tool time: the total always, the mean and slowest call and each tool's mean only when a call
    ran, so an episode without one does not pull the trainer's mean over episodes toward zero."""
    calls = [s for per_tool in latencies.values() for s in per_tool]
    metrics = {"episode/tool_time_s": float(sum(calls))}
    if calls:
        metrics["episode/tool_latency_s_mean"] = sum(calls) / len(calls)
        metrics["episode/tool_latency_s_max"] = max(calls)
    for name, per_tool in latencies.items():
        if per_tool:
            metrics[f"episode/tool_latency_s/{name}"] = sum(per_tool) / len(per_tool)
    return metrics


def default_wrap_up_turns(research_turns: int) -> int:
    """gtm_bench's scaling: a quarter of the research turns rounded up, between 2 and 5."""
    return min(5, max(2, -(-research_turns // 4)))


@functools.cache
def _downloaded_snapshot(repo_id: str, revision: str | None) -> str:
    """One download per process; ``snapshot_download`` reuses the node's HuggingFace cache across processes."""
    return snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision)


def _with_reasoning(thinking: str, content: str) -> str:
    return f"{thinking}\n\n{content}" if content and content.strip() else thinking


# With harmony parsing off, the reasoning parser's text keeps the channel name that opened it and the role and channel
# names of the header after it, because the special tokens between them are dropped: "analysisWe check ...more.assistant"
# or "...more.assistantanalysis". Under clean_replayed_reasoning, strip_reasoning_channel_names cuts them from the
# copy later prompts replay.
REPLAYED_REASONING_HEAD = "analysis"
REPLAYED_REASONING_TAILS = ("assistantanalysis", "assistantcommentary", "assistant")


def _replayed_reasoning_head(text: str) -> bool:
    """Whether ``text`` opens with the parser's leftover channel name: "analysis" glued to a non-space character, and
    not to a second "analysis", which would leave the cut text open to another cut."""
    rest = text[len(REPLAYED_REASONING_HEAD) :]
    return (
        text.startswith(REPLAYED_REASONING_HEAD)
        and rest[:1] != ""
        and not rest[:1].isspace()
        and not rest.startswith(REPLAYED_REASONING_HEAD)
    )


def _replayed_reasoning_tail(text: str) -> str | None:
    """The parser's leftover role and channel names at the very end of ``text``, or None. A bare "assistant" counts
    only glued to the text before it or as the whole text, so reasoning that ends on the word after a space keeps it."""
    for tail in REPLAYED_REASONING_TAILS:
        if not text.endswith(tail):
            continue
        before = text[: -len(tail)]
        if tail == "assistant" and before[-1:].isspace():
            return None
        return tail
    return None


def strip_reasoning_channel_names(text: str) -> str:
    """``text`` without one leading parser "analysis" and one trailing "assistant", "assistantanalysis" or
    "assistantcommentary", and the whitespace around them; unchanged when it has neither. A marker is cut only when
    the text left after the cut has no marker of the same kind, so a second pass changes nothing."""
    cut = text.strip()
    changed = False
    if _replayed_reasoning_head(cut):
        cut = cut[len(REPLAYED_REASONING_HEAD) :].lstrip()
        changed = True
    tail = _replayed_reasoning_tail(cut)
    if tail is not None:
        rest = cut[: -len(tail)].rstrip()
        if _replayed_reasoning_tail(rest) is None:
            cut = rest
            changed = True
    return cut if changed else text


def _expected_argument(parameter: ToolParameter) -> str:
    kind = f"one of {', '.join(parameter.enum)}" if parameter.enum else parameter.type
    return f"{kind} (required)" if parameter.required else kind


def unparsed_arguments_error(tool: NativeTool, raw: Any) -> str:
    """gtm_bench's v2 answer to a call whose arguments were not valid JSON: the expected shape and what was received."""
    payload = {
        "error": "the arguments were not valid JSON, so the call did not run",
        "expected": {parameter.name: _expected_argument(parameter) for parameter in tool.parameters},
        "received": str(raw)[:200],
    }
    return json.dumps(payload, ensure_ascii=False)


# job_board_function_filter's settings: off, on for every episode, or per_task, where a row's
# JOB_BOARD_FUNCTION_FILTER_COLUMN turns it on for that episode only.
FUNCTION_FILTER_MODES = ("off", "on", "per_task")
# The episode's own function-filter switch under per_task, set at reset from the row.
FUNCTION_FILTER_KEY = "job_board_function_filter"


def function_filter_mode(value: Any) -> str:
    """job_board_function_filter as one of :data:`FUNCTION_FILTER_MODES`; a bool is off or on, as the setting was
    first written. Raises ``ValueError`` for anything else."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if value in FUNCTION_FILTER_MODES:
        return value
    raise ValueError(f"job_board_function_filter must be one of {', '.join(FUNCTION_FILTER_MODES)}, got {value!r}")


def row_function_filter(context: dict[str, Any]) -> bool | None:
    """The row's :data:`JOB_BOARD_FUNCTION_FILTER_COLUMN` as a bool; ``None`` when the cell is empty (a family the
    filter was never decided for, which runs without it). Raises ``ValueError`` for a value that is not a boolean."""
    value = context.get(JOB_BOARD_FUNCTION_FILTER_COLUMN)
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("", "none", "nan"):
        return None
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"row {JOB_BOARD_FUNCTION_FILTER_COLUMN} must be true, false or empty, got {value!r}")


def grading_rule(context: dict[str, Any]) -> str:
    return str(context.get(GRADING_RULE_COLUMN) or context.get("family") or "")


def episode_system_prompt(base: str | None, answer_format_block: Any) -> str | None:
    """gtm_bench's ``system_prompt``: the base prompt, plus the row's answer format block after a blank line when it
    has one. A row without the block gets the base prompt unchanged."""
    block = str(answer_format_block or "").strip()
    if not block:
        return base
    return f"{base}\n\n{block}" if base else block


class GtmResearchEnvironment(AsyncNativeToolUseEnvironment):
    """Answer one company-research question per episode with ``web_search``, ``fetch_page`` and ``search_job_board``.
    The reward is the gtm_bench grader's score of the final JSON answer against ``context["answer"]`` under the rule
    named by ``context["grading_rule"]``, else ``context["family"]``."""

    # gtm_bench's Limits.max_turns: max_turns - 1 research turns and one to answer.
    DEFAULT_MAX_TURNS = 12
    SHAPING_COMPONENTS = (
        BELOW_CHANCE_COMPONENT,
        PROGRESS_CREDIT_COMPONENT,
        DISCOVERY_COMPONENT,
        PADDING_PENALTY_COMPONENT,
        REPEAT_PENALTY_COMPONENT,
        REFETCH_PENALTY_COMPONENT,
    )
    requires_answer = True

    # Tool results are JSON strings whatever happened, so a priced success would pay for misses and refusals alike.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0

    # gtm_bench's EMPTY_TURN_NUDGE; neither text names reasoning, so one wording serves runs with and without it.
    EMPTY_TURN_NUDGE = (
        "Your last reply was empty. Call a tool to keep researching, or reply with your final answer as one JSON "
        "object in the requested format, with its URL field filled."
    )
    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before you made a tool call or gave your answer, so nothing was recorded. "
        "Call a tool to keep researching, or reply with your final answer as one JSON object in the requested "
        "format, with its URL field filled."
    )

    def __init__(
        self,
        tool_mode: ToolMode = "replay",
        snapshot_dir: str | None = None,
        snapshot_repo: str | None = None,
        snapshot_revision: str | None = None,
        frozen_boards_dir: str | None = None,
        frozen_boards_repo: str | None = None,
        frozen_boards_revision: str | None = None,
        search_provider: str = "tavily",
        search_profile: str | None = None,
        rewind_as_of: str = DEFAULT_REWIND_AS_OF,
        provider_fetch: bool = True,
        cache_dir: str | None = None,
        search_requests_per_minute: int | None = None,
        job_board_budget_s: float = 100.0,
        wrap_up_turns: int | None = None,
        final_answer_turn: bool = True,
        fetch_page_chars: int = ToolOutputLimits.page_chars,
        search_snippet_chars: int = ToolOutputLimits.search_snippet_chars,
        job_board_jobs: int = ToolOutputLimits.job_board_jobs,
        job_snippet_chars: int = ToolOutputLimits.job_snippet_chars,
        answer_turn_tools: bool = False,
        answer_retries: int = 1,
        reasoning_effort_research: str | None = None,
        reasoning_effort_answer: str | None = None,
        keep_reasoning_across_turns: bool = False,
        system_prompt: str | None = None,
        tool_view: str = DEFAULT_TOOL_VIEW,
        fetch_deadline_s: float = 30.0,
        render_fallback: bool = True,
        tool_call_timeout_s: float = 120.0,
        keep_tool_results: int | None = None,
        elided_result_chars: int = DEFAULT_ELIDED_RESULT_CHARS,
        elided_job_urls: int = DEFAULT_ELIDED_JOB_URLS,
        context_budget_tokens: int | None = None,
        budget_wrap_up_frac: float = DEFAULT_BUDGET_WRAP_UP_FRAC,
        slice_by_task: bool = False,
        hiring_order_gate: str = "off",
        evidence_credit: str = "off",
        hiring_near_credit: float = HIRING_RANK_NEAR_CREDIT,
        job_board_function_filter: bool | str = False,
        neutral_backed_extras: Sequence[str] = (),
        neutral_extra_backing: str = "named",
        gold_gated_share: Sequence[str] = (),
        team_unbacked_gold_credit: float = EVIDENCE_UNSUPPORTED_CREDIT,
        amount_near_company: Sequence[str] = (),
        count_near_shown: Sequence[str] = (),
        progress_credit: Mapping[str, float] | None = None,
        discovery_weight: float = 0.0,
        padding_penalty: float = 0.0,
        padding_penalty_cap: float = 0.2,
        padding_penalty_rules: Sequence[str] = tuple(DISCOVERY_RULES),
        padding_penalty_by_rule: Mapping[str, float] | None = None,
        repeat_penalty: float = 0.0,
        repeat_penalty_cap: float = 0.1,
        refetch_penalty: float = 0.0,
        refetch_penalty_cap: float = 0.0,
        clean_replayed_reasoning: bool = False,
        fit_job_board_pages: bool = False,
        **kwargs,
    ):
        """``tool_mode``: ``replay`` serves only recorded results (a miss answers "not in snapshot"), ``record`` calls
        the web and records, ``replay-or-live`` replays and records what it misses, ``live`` never touches a snapshot.
        The snapshot is ``snapshot_dir`` or the HuggingFace dataset ``snapshot_repo``. ``frozen_boards_dir`` or the
        HuggingFace dataset ``frozen_boards_repo`` holds gtm_bench's frozen job boards: when set, ``search_job_board``
        and job-board ``fetch_page`` calls they resolve are answered from them in every mode and never recorded.
        ``search_profile`` is Linkup Pause's retrieval profile and ``rewind_as_of`` Linkup Rewind's day, which a row's
        ``as_of`` field overrides. ``provider_fetch``: with Pause or Rewind, ``fetch_page`` of a URL the episode's search
        returned reads the provider's copy, falling back to the usual path when it has none.
        ``wrap_up_turns``: research turns
        left when the wrap-up notice goes out (``None`` = gtm_bench's scaling, 0 = none). ``final_answer_turn``: the
        last of ``max_turns`` is gtm_bench's answer turn, whose tool calls are answered "not run" and end the episode
        unanswered; false runs them like any other turn's. ``answer_turn_tools``: whether answer turns' requests carry
        the tool schema (gtm_bench's carry none). ``answer_retries``: answer turns past the first that an answer turn
        without an answer earns, each asked with gtm_bench's retry message (gtm_bench's ``max_answer_attempts - 1``).
        ``reasoning_effort_research`` / ``reasoning_effort_answer``: the level research and answer turns state in
        place of ``reasoning_effort`` (``None`` keeps it). ``keep_reasoning_across_turns``: every earlier tool-calling
        turn's reasoning stays in the prompt, as the analysis text before its call. ``fetch_page_chars``,
        ``search_snippet_chars``, ``job_board_jobs`` and ``job_snippet_chars`` cut what the model reads of each
        result. ``tool_view``: the version of the tool outputs the model sees; ``v1`` replays every output as it was
        before the switch existed, ``v2`` carries the tool fixes (job-board paging, counts and keyword reading, lenient
        dates, clearer errors). ``fetch_deadline_s`` bounds one ``fetch_page``, redirects and the render included.
        ``render_fallback`` false never calls Jina Reader; under Pause or Rewind the provider's page copy then stands in
        for a blocked or empty plain fetch, and fetch_page's description, its ``render`` argument and the default system
        prompt promise no browser load. ``tool_call_timeout_s`` bounds every tool call: past it the call answers a
        timeout error and its thread is abandoned to a pool of ``TOOL_CALL_WORKERS``. ``keep_tool_results``: tool
        results each prompt shows whole, the most recent ones; older ones become gtm_bench's stub with
        ``elided_result_chars`` of their text (``None`` or 0 shows all). ``elided_job_urls``: a shortened
        search_job_board result also keeps the title and url of its first this many listed jobs, so the answer can cite
        postings without searching again (default context_budget's ``DEFAULT_ELIDED_JOB_URLS``, 25, a whole page); 0 is
        gtm_bench's stub without them, as runs before this setting saw. ``context_budget_tokens``: a research turn whose
        next prompt passes it in tokens leads into the answer turns, and one past ``budget_wrap_up_frac`` of it gets
        the wrap-up notice once (``None`` or 0 = no budget). ``slice_by_task``: each episode also carries a ``task``
        slice of its row's ``task_id``, so the trainer logs ``task/<task_id>/reward``, ``/count`` and the other sliced
        metrics per task; for a small overfit set, since a full train set would log a key set per task.
        ``hiring_order_gate``: how the ``hiring_rank_tied`` and ``hiring_rank_range_tied`` rules score order (grading's
        ``HIRING_ORDER_GATES``); ``off`` grades as gtm_bench does, ``near`` credits a rightly ordered pair only when both
        counts are near gold. Under either, a hiring episode logs ``episode/hiring_order`` and
        ``episode/hiring_count_credit``. ``evidence_credit``: ``off`` grades as gtm_bench does; ``on`` grades the rules
        in grading's ``EVIDENCE_RULES`` by what the episode's own tool results back (hiring order gated ``near``), and
        each such episode logs ``episode/supported_items``, ``episode/unsupported_extras`` and
        ``episode/evidence_credit``. ``hiring_near_credit``: the count credit (0 < x <= 1) both companies of a pair
        need for order credit wherever hiring order is gated ``near``; grading's ``HIRING_RANK_NEAR_CREDIT`` when
        unset. ``job_board_function_filter`` (``tool_view`` v2 only): search_job_board gains a ``function`` argument
        that keeps only jobs whose title job_functions' frozen rule puts in that function, and its result gains
        ``matched_function`` and ``function_rule``; off, the schema and results are as before. It is ``off``, ``on``
        (true and false still read as on and off) or ``per_task``: the row's ``job_board_function_filter`` column
        (true, false or empty, which is false) turns it on for that episode, whose requests carry the matching schema
        and whose search_job_board refuses ``function`` when off; the column must be in ``context_fields``, and a
        hiring row is sliced ``hiring_filter/on`` or ``/off``. ``neutral_backed_extras`` (grading's
        ``NEUTRAL_EXTRA_RULES``): under ``evidence_credit`` on, those rules' backed extras cost nothing in precision;
        ``neutral_extra_backing`` (grading's ``NEUTRAL_EXTRA_BACKINGS``) picks which backed extras: ``named`` every one
        the usual check backs, ``dated`` only one whose backing text also writes a year the prompt names,
        ``prompt_filters`` only one whose backing text shows, near the item, the date window, headquarters place and
        round stage the prompt states. Empty grades as before. ``gold_gated_share`` (grading's
        ``GOLD_GATED_SHARE_RULES``): under ``evidence_credit`` on, those rules' share term counts only when the reply
        matches at least one gold item; empty grades as before. ``team_unbacked_gold_credit``: under ``evidence_credit``
        on, the recall credit of a found gold team no shown text backs, for team_tech and team_tech_norm (grading's
        ``EVIDENCE_UNSUPPORTED_CREDIT``, 0.25, when unset). ``amount_near_company`` (grading's
        ``AMOUNT_NEAR_COMPANY_RULES``): under ``evidence_credit`` on, those rules back a company only with an amount
        written near its name, reading the €, £ and ₹ marks of shown pages; empty grades as before.
        ``count_near_shown`` (grading's ``COUNT_NEAR_SHOWN_RULES``): under ``evidence_credit`` on, those hiring rules
        back a stated count only when it is within grading's ``COUNT_NEAR_SHOWN_RATIO`` either way of a count a
        job-board call for that company returned for its query (a match total, such a total summed over the call's
        distinct queries, or a count of distinct postings it listed); empty grades as before.
        ``progress_credit`` (rules of grading's ``PROGRESS_RULES`` -> weight w in [0, 1]), training only: needs
        ``evidence_credit`` on; an answered episode of a named rule earns the shaping component ``progress_credit`` =
        w x grading's ``progress_share`` x (1 - score) beside its score, so the reward stays at most 1 and listing a
        gold item always pays more than only finding it. The score (``outcome/score``, ``reward/objective``) is
        unchanged, and each such episode logs ``episode/progress``. Unset or empty grades as before; an eval recipe
        leaves it unset so its reward is the plain score. ``discovery_weight`` (w in [0, 1]), training only: an episode
        of a rule in grading's ``DISCOVERY_RULES`` (funding_screen, mna_screen, the open_stack rules) whose reply parses
        earns the shaping component ``discovery`` = w x (objective term weight x grading's ``discovery_share`` - the
        priced score), so its reward is (1 - w) x score + w x share; the share reads only fetch_page results.
        ``padding_penalty`` (per item, >= 0) and ``padding_penalty_cap``, training only, need ``evidence_credit`` on:
        an episode of a rule in ``padding_penalty_rules`` (grading's ``PADDING_RULES``) pays the shaping component
        ``padding_penalty`` = -min(cap, penalty x the evidence grade's unsupported extras); ``padding_penalty_by_rule``
        maps rules of ``padding_penalty_rules`` to a per-item penalty that replaces ``padding_penalty`` for them.
        ``repeat_penalty`` and ``repeat_penalty_cap``, training only, every rule: -min(cap, penalty x call_history's
        ``repeated_calls``), a call identical to an earlier one whose good result was still whole in the prompt.
        ``refetch_penalty`` and ``refetch_penalty_cap``, training only, every rule: -min(cap, penalty x call_history's
        ``refetched_calls`` that ``repeat_penalty`` did not already charge), a fetch of a page, offset and query string
        fetched before with a good result whose page names no gold item new to the episode under ``discovery_share``'s
        rule (outside ``DISCOVERY_RULES``, or with nothing measured, no page names one). No penalty takes the grade's
        reward (priced score and grade shaping) below 0. Each logs ``episode/discovery_share``,
        ``episode/padded_items``, ``episode/repeat_calls`` or ``episode/refetch_calls``; ``outcome/score`` stays the
        plain score, and at 0 each is off. ``clean_replayed_reasoning``: the reasoning later prompts
        replay (``keep_reasoning_across_turns`` or ``carry_reasoning``) loses the channel and role names the reasoning
        parser leaves at its ends (:func:`strip_reasoning_channel_names`); the turn's own reasoning, tokens and grade
        are unchanged. Needs one of those two settings; off replays the text as parsed. ``fit_job_board_pages``: a
        search_job_board result longer than ``max_observation_chars`` has its jobs' snippets shortened evenly, then
        jobs dropped from the end, until the whole JSON fits (:func:`result_views.fit_job_board_page`), instead of being
        cut mid-JSON; off cuts it as before."""
        owner = type(self).__name__
        if tool_mode not in TOOL_MODES:
            raise ValueError(f"{owner}: tool_mode must be one of {', '.join(TOOL_MODES)}, got {tool_mode!r}")
        if search_provider not in SEARCH_PROVIDER_KEYS:
            raise ValueError(
                f"{owner}: search_provider must be one of {', '.join(SEARCH_PROVIDER_KEYS)}, got {search_provider!r}"
            )
        if snapshot_dir is not None and snapshot_repo is not None:
            raise ValueError(f"{owner}: set snapshot_dir or snapshot_repo, not both")
        if tool_mode in ("record", "replay-or-live") and snapshot_repo is not None:
            # Recording into the HuggingFace cache would change a download other runs on the node share.
            raise ValueError(
                f"{owner}: tool_mode {tool_mode} records, so it needs a writable snapshot_dir, not a repo"
            )
        if frozen_boards_dir is not None and frozen_boards_repo is not None:
            raise ValueError(f"{owner}: set frozen_boards_dir or frozen_boards_repo, not both")
        for name, value in (
            ("snapshot_dir", snapshot_dir),
            ("snapshot_repo", snapshot_repo),
            ("frozen_boards_dir", frozen_boards_dir),
            ("frozen_boards_repo", frozen_boards_repo),
        ):
            if value is not None:
                require_text(owner, **{name: value})
        if wrap_up_turns is not None:
            require_int(owner, ge=0, why=" (0 = no wrap-up notice)", wrap_up_turns=wrap_up_turns)
        require_bool(
            owner,
            final_answer_turn=final_answer_turn,
            answer_turn_tools=answer_turn_tools,
            keep_reasoning_across_turns=keep_reasoning_across_turns,
            clean_replayed_reasoning=clean_replayed_reasoning,
            fit_job_board_pages=fit_job_board_pages,
        )
        require_int(owner, ge=0, answer_retries=answer_retries)
        if keep_tool_results is not None:
            require_int(owner, ge=0, why=" (0 = every result whole)", keep_tool_results=keep_tool_results)
        if context_budget_tokens is not None:
            require_int(owner, ge=0, why=" (0 = no budget)", context_budget_tokens=context_budget_tokens)
        require_int(owner, ge=0, elided_result_chars=elided_result_chars, elided_job_urls=elided_job_urls)
        require_finite(owner, gt=0, le=1, budget_wrap_up_frac=budget_wrap_up_frac)
        if context_budget_tokens and not final_answer_turn:
            raise ValueError(
                f"{owner}: context_budget_tokens ends research by moving to the answer turn, which "
                "final_answer_turn: false turns off; set final_answer_turn: true or drop the budget"
            )
        for name, level in (
            ("reasoning_effort_research", reasoning_effort_research),
            ("reasoning_effort_answer", reasoning_effort_answer),
        ):
            if level is not None and level not in VALID_REASONING_EFFORTS:
                raise ValueError(f"{owner}: {name} must be one of {', '.join(VALID_REASONING_EFFORTS)}, got {level!r}")
        if keep_reasoning_across_turns and kwargs.get("carry_reasoning"):
            raise ValueError(
                f"{owner}: keep_reasoning_across_turns already carries every tool-calling turn's reasoning; drop "
                "carry_reasoning, which carries only the last turn's through the chat template"
            )
        if clean_replayed_reasoning and not (keep_reasoning_across_turns or kwargs.get("carry_reasoning")):
            raise ValueError(
                f"{owner}: clean_replayed_reasoning cleans reasoning that later prompts replay, and with neither "
                "keep_reasoning_across_turns nor carry_reasoning none is replayed; set one or drop it"
            )
        if tool_view not in TOOL_VIEWS:
            raise ValueError(f"{owner}: tool_view must be one of {', '.join(TOOL_VIEWS)}, got {tool_view!r}")
        if search_requests_per_minute is not None:
            require_int(owner, ge=1, search_requests_per_minute=search_requests_per_minute)
        require_bool(owner, provider_fetch=provider_fetch)
        try:
            check_as_of(rewind_as_of, "rewind_as_of")
        except ValueError as exc:
            raise ValueError(f"{owner}: {exc}") from None
        require_finite(owner, gt=0, job_board_budget_s=job_board_budget_s)
        require_finite(owner, gt=0, fetch_deadline_s=fetch_deadline_s, tool_call_timeout_s=tool_call_timeout_s)
        require_bool(
            owner,
            render_fallback=render_fallback,
            slice_by_task=slice_by_task,
        )
        try:
            function_filter = function_filter_mode(job_board_function_filter)
            neutral_rules = check_neutral_backed_extras(neutral_backed_extras, neutral_extra_backing)
            gated_rules = check_gold_gated_share(gold_gated_share)
            team_unbacked = check_team_unbacked_gold_credit(team_unbacked_gold_credit)
            near_rules = check_amount_near_company(amount_near_company)
            count_rules = check_count_near_shown(count_near_shown)
            progress_weights = check_progress_credit(progress_credit or {})
            padding_rules = check_padding_rules(padding_penalty_rules)
            padding_by_rule = check_padding_penalty_by_rule(padding_penalty_by_rule or {})
        except ValueError as exc:
            raise ValueError(f"{owner}: {exc}") from None
        if function_filter != "off" and tool_view != "v2":
            raise ValueError(f"{owner}: job_board_function_filter needs tool_view v2, got {tool_view!r}")
        if hiring_order_gate not in HIRING_ORDER_GATES:
            raise ValueError(
                f"{owner}: hiring_order_gate must be one of {', '.join(HIRING_ORDER_GATES)}, got {hiring_order_gate!r}"
            )
        if evidence_credit not in EVIDENCE_CREDIT_MODES:
            raise ValueError(
                f"{owner}: evidence_credit must be one of {', '.join(EVIDENCE_CREDIT_MODES)}, got {evidence_credit!r}"
            )
        if progress_weights and evidence_credit != "on":
            raise ValueError(f"{owner}: progress_credit reads the episode's evidence, so it needs evidence_credit: on")
        require_finite(owner, ge=0, le=1, discovery_weight=discovery_weight)
        require_finite(
            owner,
            ge=0,
            padding_penalty=padding_penalty,
            repeat_penalty=repeat_penalty,
            refetch_penalty=refetch_penalty,
        )
        require_finite(
            owner,
            ge=0,
            le=1,
            padding_penalty_cap=padding_penalty_cap,
            repeat_penalty_cap=repeat_penalty_cap,
            refetch_penalty_cap=refetch_penalty_cap,
        )
        if (padding_penalty or any(padding_by_rule.values())) and evidence_credit != "on":
            raise ValueError(
                f"{owner}: padding_penalty counts the evidence grade's unsupported extras, so it needs evidence_credit: on"
            )
        if set(padding_by_rule) - padding_rules:
            raise ValueError(
                f"{owner}: padding_penalty_by_rule names {', '.join(sorted(set(padding_by_rule) - padding_rules))}, "
                "which padding_penalty_rules leaves out; add them there or drop them"
            )
        if refetch_penalty and not refetch_penalty_cap:
            raise ValueError(
                f"{owner}: refetch_penalty charges nothing under refetch_penalty_cap 0; set a cap above 0"
            )
        require_finite(owner, gt=0, le=1, hiring_near_credit=hiring_near_credit)
        if tool_call_timeout_s <= max(job_board_budget_s, fetch_deadline_s):
            raise ValueError(
                f"{owner}: tool_call_timeout_s ({tool_call_timeout_s:g}) must exceed job_board_budget_s "
                f"({job_board_budget_s:g}) and fetch_deadline_s ({fetch_deadline_s:g}), so a tool's own deadline ends a "
                "slow call first; raise tool_call_timeout_s or lower the others"
            )
        require_int(
            owner,
            ge=1,
            fetch_page_chars=fetch_page_chars,
            search_snippet_chars=search_snippet_chars,
            job_board_jobs=job_board_jobs,
            job_snippet_chars=job_snippet_chars,
        )
        self.limits = ToolOutputLimits(
            page_chars=fetch_page_chars,
            search_snippet_chars=search_snippet_chars,
            job_board_jobs=job_board_jobs,
            job_snippet_chars=job_snippet_chars,
        )
        self.tool_mode = tool_mode
        self.snapshot_dir = snapshot_dir
        self.snapshot_repo = snapshot_repo
        self.snapshot_revision = snapshot_revision
        self.frozen_boards_dir = frozen_boards_dir
        self.frozen_boards_repo = frozen_boards_repo
        self.frozen_boards_revision = frozen_boards_revision
        self.live_settings = LiveToolSettings(
            cache_dir=Path(cache_dir) if cache_dir else Path(data_path("gtm_research", "cache")),
            search_provider=search_provider,
            search_requests_per_minute=search_requests_per_minute,
            search_profile=search_profile,
            rewind_as_of=rewind_as_of,
            job_board_budget_s=float(job_board_budget_s),
            tool_view=tool_view,
            fetch_deadline_s=float(fetch_deadline_s),
            render_fallback=render_fallback,
        )
        self.tool_call_timeout_s = float(tool_call_timeout_s)
        # Starts no thread until the first call.
        self._tool_call_pool = ThreadPoolExecutor(TOOL_CALL_WORKERS, thread_name_prefix="gtm-tool-call")
        self.tool_view = tool_view
        self.render_fallback = render_fallback
        self.fit_job_board_pages = fit_job_board_pages
        self.job_board_function_filter = function_filter
        self.neutral_backed_extras = neutral_rules
        self.neutral_extra_backing = neutral_extra_backing
        self.gold_gated_share = gated_rules
        self.team_unbacked_gold_credit = team_unbacked
        self.amount_near_company = near_rules
        self.count_near_shown = count_rules
        self.progress_credit = progress_weights
        self.discovery_weight = float(discovery_weight)
        self.padding_penalty = float(padding_penalty)
        self.padding_penalty_cap = float(padding_penalty_cap)
        self.padding_penalty_rules = padding_rules
        self.padding_penalty_by_rule = padding_by_rule
        self.repeat_penalty = float(repeat_penalty)
        self.repeat_penalty_cap = float(repeat_penalty_cap)
        self.refetch_penalty = float(refetch_penalty)
        self.refetch_penalty_cap = float(refetch_penalty_cap)
        # The live tools' disk cache, where v2 finds the board a live search_job_board call just read.
        self._board_cache = DiskCache(self.live_settings.cache_dir)
        self.provider_fetch = provider_fetch
        self._live: LiveTools | None = None
        # Per-episode pages, keyed by the trajectory's id and dropped when the trajectory is collected.
        self._episode_pages: dict[int, EpisodePages] = {}
        self.wrap_up_turns = wrap_up_turns
        self.final_answer_turn = final_answer_turn
        self.answer_turn_tools = answer_turn_tools
        self.answer_retries = answer_retries
        self.reasoning_effort_research = reasoning_effort_research
        self.reasoning_effort_answer = reasoning_effort_answer
        self.keep_reasoning_across_turns = keep_reasoning_across_turns
        self.clean_replayed_reasoning = clean_replayed_reasoning
        self.keep_tool_results = keep_tool_results or None
        self.elided_result_chars = elided_result_chars
        self.elided_job_urls = elided_job_urls
        self.context_budget_tokens = context_budget_tokens or None
        self.budget_wrap_up_frac = float(budget_wrap_up_frac)
        self.slice_by_task = slice_by_task
        self.hiring_order_gate = hiring_order_gate
        self.evidence_credit = evidence_credit
        self.hiring_near_credit = float(hiring_near_credit)
        self._tools: RecordedTools | None = None
        self._tools_lock = threading.Lock()
        self._info_lock = threading.Lock()
        # Under per_task the registry carries the function argument, and a filter-off episode's requests and argument
        # checks use this one, which does not.
        self._registry_without_function = self._build_registry(False) if function_filter == "per_task" else None
        super().__init__(
            tool_registry=self._build_registry(function_filter != "off"),
            system_prompt=(SYSTEM_PROMPT if render_fallback else RENDER_OFF_SYSTEM_PROMPT)
            if system_prompt is None
            else system_prompt,
            **kwargs,
        )

    def tools_schema_for(self, context: dict[str, Any] | None) -> list[dict[str, Any]]:
        """Under per_task, the schema of the row's function-filter setting; otherwise :meth:`get_tools_schema`."""
        if self._registry_without_function is not None and not row_function_filter(context or {}):
            return self._registry_without_function.to_openai_tools()
        return self.get_tools_schema()

    def _episode_function_filter(self, trajectory: Trajectory | None) -> bool:
        if self.job_board_function_filter != "per_task":
            return self.job_board_function_filter == "on"
        return trajectory is not None and bool(trajectory.info.get(FUNCTION_FILTER_KEY))

    def _build_registry(self, function_filter: bool) -> NativeToolRegistry:
        descriptions = tool_descriptions(self.limits, self.tool_view, function_filter, self.render_fallback)
        schemas = tool_parameters(self.tool_view, function_filter, self.render_fallback)
        handlers = {
            WEB_SEARCH: self._bounded(WEB_SEARCH, self._web_search),
            FETCH_PAGE: self._bounded(FETCH_PAGE, self._fetch_page),
            SEARCH_JOB_BOARD: self._bounded(SEARCH_JOB_BOARD, self._search_job_board),
        }
        registry = NativeToolRegistry()
        for name in TOOL_NAMES:
            schema = schemas[name]
            parameters = [
                ToolParameter(
                    name=param,
                    type=_PARAMETER_TYPES[spec["type"]],
                    description=spec["description"],
                    enum=spec.get("enum"),
                    required=param in schema["required"],
                )
                for param, spec in schema["properties"].items()
            ]
            registry.register(
                NativeTool(
                    name=name,
                    description=descriptions[name],
                    parameters=parameters,
                    handler=handlers[name],
                    input_schema=schema,
                )
            )
        return registry

    def _bounded(self, name: str, handler: Callable[..., str]) -> Callable[..., str]:
        """``handler`` run on the environment's tool-call pool, in the caller's context, for at most
        ``tool_call_timeout_s``; past it the call answers a timeout error result and its thread is left to finish.
        The wait is booked under ``name`` in the episode's :data:`TOOL_LATENCIES_KEY`."""

        @functools.wraps(handler)
        def run(*args: Any, **kwargs: Any) -> str:
            started = time.monotonic()
            future = self._tool_call_pool.submit(
                contextvars.copy_context().run, functools.partial(handler, *args, **kwargs)
            )
            try:
                return future.result(timeout=self.tool_call_timeout_s)
            except TimeoutError:
                future.cancel()
                error = f"tool call timed out after {self.tool_call_timeout_s:g} s"
                return json.dumps({"error": error, "error_class": "timeout"})
            finally:
                self._book_latency(name, time.monotonic() - started)

        return run

    def _book_latency(self, name: str, seconds: float) -> None:
        trajectory = self.active_trajectory()
        if trajectory is None:
            return
        with self._info_lock:
            trajectory.info.setdefault(TOOL_LATENCIES_KEY, {}).setdefault(name, []).append(seconds)

    def _web_search(self, query: str, max_results: int | None = None) -> str:
        return self._call_tool(WEB_SEARCH, {"query": query, "max_results": max_results})

    def _fetch_page(self, url: str, offset: int | None = None, render: bool | None = None) -> str:
        return self._call_tool(FETCH_PAGE, {"url": url, "offset": offset, "render": render})

    def _search_job_board(
        self,
        company: str,
        company_slug: str | None = None,
        provider: str | None = None,
        keyword: str | None = None,
        location: str | None = None,
        posted_after: str | None = None,
        page: int | None = None,
        page_size: int | None = None,
        match: str | None = None,
        function: str | None = None,
    ) -> str:
        args = {
            "company": company,
            "company_slug": company_slug,
            "provider": provider,
            "keyword": keyword,
            "location": location,
            "posted_after": posted_after,
            "page": page,
            "page_size": page_size,
            "match": match,
            "function": function,
        }
        return self._call_tool(SEARCH_JOB_BOARD, args)

    def snapshot_root(self) -> str | None:
        if self.snapshot_dir is not None:
            return self.snapshot_dir
        if self.snapshot_repo is not None:
            return _downloaded_snapshot(self.snapshot_repo, self.snapshot_revision)
        return None

    def frozen_boards_root(self) -> str | None:
        if self.frozen_boards_dir is not None:
            return self.frozen_boards_dir
        if self.frozen_boards_repo is not None:
            return _downloaded_snapshot(self.frozen_boards_repo, self.frozen_boards_revision)
        return None

    def recorded_tools(self) -> RecordedTools:
        """Built on the first call, so constructing the environment downloads and connects nothing."""
        with self._tools_lock:
            if self._tools is None:
                root = None if self.tool_mode == "live" else self.snapshot_root()
                frozen_root = self.frozen_boards_root()
                live = LiveTools(self.live_settings)
                self._live = live
                frozen = FrozenBoards(frozen_root, tool_view=self.tool_view) if frozen_root is not None else None
                if frozen is not None:
                    # The index loads while this first call runs, so the first job-board read waits less for it.
                    frozen.preload()
                self._tools = RecordedTools(
                    self.tool_mode,
                    SnapshotStore(root) if root is not None else None,
                    live,
                    self.live_settings.search_provider,
                    frozen=frozen,
                    search_tags=live.web_search.key_tags,
                    provider_fetch=live.provider_fetch,
                )
            return self._tools

    def episode_pages(self, trajectory: Trajectory | None) -> EpisodePages | None:
        """The episode's ``EpisodePages`` under Pause or Rewind, made on first use; ``None`` for other providers or
        outside an episode."""
        provider = self.live_settings.search_provider
        if trajectory is None or provider not in PAGE_SOURCE_PROVIDERS:
            return None
        with self._info_lock:
            pages = self._episode_pages.get(id(trajectory))
            if pages is None:
                pages = EpisodePages(provider, self.provider_fetch)
                self._episode_pages[id(trajectory)] = pages
                weakref.finalize(trajectory, self._episode_pages.pop, id(trajectory), None)
        return pages

    def _call_tool(self, name: str, args: dict[str, Any]) -> str:
        args = {k: v for k, v in args.items() if v is not None}
        if self.tool_view == "v2" and name == SEARCH_JOB_BOARD:
            tools = self.recorded_tools()
            board_jobs = BoardJobs(tools.frozen if isinstance(tools.frozen, FrozenBoards) else None, self._board_cache)
            result = search_job_board_v2(
                args,
                functools.partial(self._run_tool, name),
                board_jobs,
                self._episode_function_filter(self.active_trajectory()),
            )
            return json.dumps(self._fitted(name, cut_job_snippets(result, self.limits)), ensure_ascii=False)
        view = view_result(name, args, self._run_tool(name, recording_args(name, args)), self.limits)
        if self.tool_view == "v2" and name == WEB_SEARCH:
            view = max_results_note(args, view)
        return json.dumps(self._fitted(name, view), ensure_ascii=False)

    def _fitted(self, name: str, view: dict[str, Any]) -> dict[str, Any]:
        if name != SEARCH_JOB_BOARD or not self.fit_job_board_pages:
            return view
        return fit_job_board_page(view, self.max_observation_chars)

    def _run_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """One call to the recorded tool layer, counted in the episode's info."""
        tools = self.recorded_tools()
        trajectory = self.active_trajectory()
        as_of = trajectory.info.get(REWIND_AS_OF_KEY) if trajectory is not None else None
        with episode_as_of(as_of):
            result = tools(name, args, pages=self.episode_pages(trajectory))
        if is_snapshot_miss(result):
            self._count(SNAPSHOT_MISSES_KEY)
        elif is_frozen_answer(result):
            self._count(FROZEN_ANSWERS_KEY)
        elif result.get("page_source"):
            self._count(PAGE_SOURCE_ANSWERS_KEY)
        quota = self._live.web_search.quota_remaining if self._live is not None else None
        if quota is not None and trajectory is not None:
            trajectory.info[QUOTA_REMAINING_KEY] = quota
        return result

    def _admit_tool_call(
        self, tool: NativeTool, arguments: dict[str, Any], trajectory: Trajectory, *, for_async: bool = False
    ) -> dict[str, Any]:
        """Under ``tool_view`` v2 a call whose arguments were not valid JSON is refused with the shape they should have
        had; the refusal is booked as any other refused call."""
        if self._registry_without_function is not None and not self._episode_function_filter(trajectory):
            # A filter-off episode binds against the schema it was shown, so a function argument is refused.
            tool = self._registry_without_function.get(tool.name) or tool
        if self.tool_view == "v2" and set(arguments) == {UNPARSED_ARGUMENTS_KEY}:
            raise ToolArgumentError(unparsed_arguments_error(tool, arguments[UNPARSED_ARGUMENTS_KEY]))
        return super()._admit_tool_call(tool, arguments, trajectory, for_async=for_async)

    def _count(self, key: str) -> None:
        trajectory = self.active_trajectory()
        if trajectory is None:
            return
        with self._info_lock:
            trajectory.info[key] = trajectory.info.get(key, 0) + 1

    def _repair_tool_names(
        self, tool_calls: list[NativeToolCall], trajectory: Trajectory
    ) -> tuple[list[NativeToolCall], dict[str, str]]:
        """A call whose name carries leaked channel text (``web_searchcommentary``) runs as the tool it names, as in
        gtm_bench; the map from call id to the name the model wrote lets its result keep that name, so the transcript
        pairs call and result."""
        repaired: list[NativeToolCall] = []
        written: dict[str, str] = {}
        for tc in tool_calls:
            name = canonical_tool_name(tc.name)
            if name is not None and name != tc.name:
                written[tc.id] = tc.name
                trajectory.info[TOOL_NAME_REPAIRS_KEY] = trajectory.info.get(TOOL_NAME_REPAIRS_KEY, 0) + 1
                tc = dataclasses.replace(tc, name=name)
            repaired.append(tc)
        return repaired, written

    @staticmethod
    def _restore_written_names(results: list[NativeToolResult], written: dict[str, str]) -> None:
        for result in results:
            if result.tool_call_id in written:
                result.name = written[result.tool_call_id]

    def _dropped_calls(self, tool_calls: list[NativeToolCall], trajectory: Trajectory) -> list[NativeToolResult]:
        """gtm_bench's ``drop_tools``: each call of the answer turn gets a refused "not run" result, so every call keeps
        its result and the turn is flagged ``calls_rejected``. Nothing is booked, since nothing ran."""
        kept = tool_calls[: self.max_tool_calls_per_turn]
        trajectory.info[DROPPED_CALLS_KEY] = trajectory.info.get(DROPPED_CALLS_KEY, 0) + len(kept)
        return [
            NativeToolResult(
                tool_call_id=tc.id, name=tc.name, content=DROPPED_CALL_RESULT, success=False, refused=True
            )
            for tc in kept
        ]

    def _execute_tool_calls(self, tool_calls: list[NativeToolCall], trajectory: Trajectory):
        if self.is_answer_turn(trajectory, trajectory.num_turns):
            return self._dropped_calls(tool_calls, trajectory), 0.0
        repaired, written = self._repair_tool_names(tool_calls, trajectory)
        results, reward = super()._execute_tool_calls(repaired, trajectory)
        self._record_evidence(repaired, results, trajectory)
        self._restore_written_names(results, written)
        return results, reward

    async def _execute_tool_calls_async(self, tool_calls: list[NativeToolCall], trajectory: Trajectory):
        if self.is_answer_turn(trajectory, trajectory.num_turns):
            return self._dropped_calls(tool_calls, trajectory), 0.0
        repaired, written = self._repair_tool_names(tool_calls, trajectory)
        results, reward = await super()._execute_tool_calls_async(repaired, trajectory)
        self._record_evidence(repaired, results, trajectory)
        self._restore_written_names(results, written)
        return results, reward

    def _record_evidence(
        self, tool_calls: list[NativeToolCall], results: list[NativeToolResult], trajectory: Trajectory
    ) -> None:
        """Each result the model receives, as it receives it (the view, cut to the observation limit), into the
        episode's evidence when its rule grades one. Unknown, refused and failed calls showed nothing."""
        evidence = trajectory.info.get(EVIDENCE_KEY)
        if not isinstance(evidence, EpisodeEvidence):
            return
        calls = {tc.id: tc for tc in tool_calls}
        with self._info_lock:
            for result in results:
                call = calls.get(result.tool_call_id)
                if call is not None and result.success and not (result.unknown_tool or result.refused):
                    evidence.add_tool_result(call.name, call.arguments, result.content)

    def research_turns(self) -> int:
        return max(1, self.max_turns - 1)

    def _first_answer_turn(self, trajectory: Trajectory) -> int:
        """The turn after the research turns, or after the one the token budget ended research on."""
        ended = trajectory.info.get(BUDGET_ANSWER_KEY)
        first = self.research_turns() + 1
        return first if ended is None else min(first, ended + 1)

    def is_answer_turn(self, trajectory: Trajectory, turns_used: int) -> bool:
        """Whether assistant turn ``turns_used`` of ``trajectory`` is an answer turn, one of those that follow the
        research turns, under ``final_answer_turn``; a one-turn budget has none."""
        return self.final_answer_turn and turns_used >= self._first_answer_turn(trajectory)

    def has_answer_turn(self) -> bool:
        return self.final_answer_turn and self.max_turns > 1

    @property
    def turn_limit(self) -> int:
        """``max_turns`` and the answer retries: gtm_bench's ``max_turns`` counts only the first answer attempt."""
        return self.max_turns + (self.answer_retries if self.has_answer_turn() else 0)

    def _episode_turn_limit(self, trajectory: Trajectory) -> int:
        """:attr:`turn_limit`, or fewer turns once the token budget ended research early: its first answer turn and
        the retries."""
        if not self.has_answer_turn():
            return self.turn_limit
        return min(self.turn_limit, self._first_answer_turn(trajectory) + self.answer_retries)

    @property
    def rewrites_history_in_view(self) -> bool:
        """A tool-less answer turn, a per-turn level, carried or cleaned reasoning and shortened old results each give a
        turn a prompt that one render of the whole trajectory cannot reproduce."""
        return (
            (self.has_answer_turn() and not self.answer_turn_tools)
            or self.keep_reasoning_across_turns
            or self.clean_replayed_reasoning
            or self.reasoning_effort_research is not None
            or self.reasoning_effort_answer is not None
            or self.keep_tool_results is not None
        )

    def uses_tools_next_turn(self, trajectory: Trajectory) -> bool:
        return self.answer_turn_tools or not self.is_answer_turn(trajectory, trajectory.num_turns + 1)

    def resolve_turn_reasoning_effort(self, trajectory: Trajectory, level: str | None) -> str | None:
        answer = self.is_answer_turn(trajectory, trajectory.num_turns + 1)
        override = self.reasoning_effort_answer if answer else self.reasoning_effort_research
        return level if override is None else override

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Under ``keep_reasoning_across_turns``, each tool-calling turn's reasoning moves into its text, which the
        harmony template writes as the analysis message before the call. Under ``keep_tool_results``, tool results
        older than the last ones of ``messages`` become stubs, so a prefix's view is the prompt its next turn sampled.
        Under ``clean_replayed_reasoning`` the replayed reasoning is :func:`strip_reasoning_channel_names`'s;
        ``messages`` are not changed."""
        if self.clean_replayed_reasoning:
            messages = [
                dataclasses.replace(m, thinking=strip_reasoning_channel_names(m.thinking) or None)
                if m.role == "assistant" and m.thinking
                else m
                for m in messages
            ]
        if self.keep_reasoning_across_turns:
            kept = [
                dataclasses.replace(m, content=_with_reasoning(m.thinking, m.content))
                if m.role == "assistant" and m.tool_calls and m.thinking and m.thinking.strip()
                else m
                for m in messages
            ]
            view = engine_view(kept, carry_reasoning=False)
        else:
            view = super().observation_view(messages)
        if self.keep_tool_results is None:
            return view
        return elide_tool_results(view, self.keep_tool_results, self.elided_result_chars, self.elided_job_urls)

    def next_prompt_tokens(self, messages: Sequence[Message]) -> int:
        """Tokens of the prompt the turn after ``messages`` will see: the engine's count of the last assistant turn's
        prompt plus gtm_bench's character estimate of what the view added or shortened since, or the estimate of the
        whole view when the engine returned no prompt ids. The tool schema and template tokens count only in the
        first."""
        chars = sum(message_chars(m) for m in self.observation_view(messages))
        last = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=None)
        sampled = messages[last].prompt_token_ids if last is not None else None
        if not sampled:
            return math.ceil(chars / CHARS_PER_TOKEN)
        before = sum(message_chars(m) for m in self.observation_view(messages[:last]))
        return len(sampled) + math.ceil((chars - before) / CHARS_PER_TOKEN)

    def reject_settings_without_thinking(self) -> None:
        super().reject_settings_without_thinking()
        if self.keep_reasoning_across_turns:
            raise ValueError(
                "keep_reasoning_across_turns: true with rollout_thinking: false: no turn reasons, so there is no "
                "reasoning to keep. Remove it, or set rollout_thinking: true."
            )

    def _answer_phase_nudge(self, turns_used: int, trajectory: Trajectory) -> str | None:
        """gtm_bench's message after an unanswered turn that leads into the answer turns: the retry message after an
        answer turn, the final-turn notice after the last research turn, ``None`` before that."""
        if self.is_answer_turn(trajectory, turns_used):
            trajectory.info[ANSWER_RETRIES_KEY] = trajectory.info.get(ANSWER_RETRIES_KEY, 0) + 1
            return ANSWER_RETRY_NUDGE
        if self.is_answer_turn(trajectory, turns_used + 1):
            return FINAL_TURN_NOTICE
        return None

    def _turn_outcome(self, trajectory: Trajectory, action: str, ctx: dict[str, Any]) -> StepOutcome | None:
        """The turns gtm_bench's loop handles apart from the protocol's: a JSON object written beside tool calls on an
        answer turn is the answer, and a tool call leaked into the reply's text is never one. ``None`` leaves the turn
        to the protocol."""
        calls = ctx.get("tool_calls")
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return None
        if calls:
            if self.is_answer_turn(trajectory, trajectory.num_turns) and parse_answer(action)[0] is not None:
                trajectory.info[DROPPED_CALLS_KEY] = trajectory.info.get(DROPPED_CALLS_KEY, 0) + len(calls)
                return self._finalize_text_response(trajectory, action, last_turn=bool(ctx.get(LAST_TURN_KEY)))
            return None
        if not is_leaked_tool_call(action):
            return None
        trajectory.info[LEAKED_TOOL_CALLS_KEY] = trajectory.info.get(LEAKED_TOOL_CALLS_KEY, 0) + 1
        trajectory.last_assistant_message().calls_rejected = True
        ended = bool(ctx.get(LAST_TURN_KEY)) or trajectory.num_turns >= self._episode_turn_limit(trajectory)
        if not ended:
            nudge = self._answer_phase_nudge(trajectory.num_turns, trajectory) or TOOL_VALIDATION_NUDGE
            trajectory.add_message(Message.user(nudge))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=ended, truncated=ended, info={})

    def _ended_at_episode_limit(self, trajectory: Trajectory, outcome: StepOutcome) -> StepOutcome:
        """An open episode past its answer turns once the token budget ended research early ends truncated, as one
        past :attr:`turn_limit` does."""
        if outcome.done or trajectory.num_turns < self._episode_turn_limit(trajectory):
            return outcome
        return outcome._replace(done=True, truncated=True)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = self._turn_outcome(trajectory, action, context or {})
        if outcome is None:
            outcome = super()._step_single(trajectory, action, context)
        return self._ended_at_episode_limit(trajectory, outcome)

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        outcome = self._turn_outcome(trajectory, action, context or {})
        if outcome is None:
            outcome = await super()._step_single_async(trajectory, action, context)
        return self._ended_at_episode_limit(trajectory, outcome)

    def _recover_unproductive_turn(
        self, trajectory: Trajectory, kind: str, counter_key: str, nudge_attr: str, *, last_turn: bool
    ) -> StepOutcome:
        """An empty or cut turn that leads into the answer turns is told what gtm_bench tells it instead of the
        nudge, which asks for a tool call the answer turn may not offer."""
        outcome = super()._recover_unproductive_turn(trajectory, kind, counter_key, nudge_attr, last_turn=last_turn)
        if not outcome.done and trajectory.num_turns >= self._episode_turn_limit(trajectory):
            # The token budget ended research early, so this was the last answer turn: no nudge, as at turn_limit.
            trajectory.messages.pop()
            return outcome._replace(done=True, truncated=True, info={**outcome.info, "unrecovered_turn": True})
        if not outcome.done:
            nudge = self._answer_phase_nudge(trajectory.num_turns, trajectory)
            if nudge is not None:
                trajectory.messages[-1].content = nudge
        return outcome

    def notice_after_turn(self, turns_used: int) -> str | None:
        """gtm_bench's notice for the turn after ``turns_used`` assistant turns: the wrap-up notice once, when exactly
        ``wrap_up_turns`` research turns remain, and the final-turn notice when none do."""
        research = self.research_turns()
        if turns_used == research:
            return FINAL_TURN_NOTICE
        n = default_wrap_up_turns(research) if self.wrap_up_turns is None else self.wrap_up_turns
        if n > 0 and research > n and research - turns_used == n:
            return WRAP_UP_NOTICE.format(n=n)
        return None

    def _notice_for_results(self, results: list[NativeToolResult], trajectory: Trajectory) -> str | None:
        """The notice the research turn's results carry: the final-turn notice after the last research turn, else
        the token budget's (the final-turn notice when the next prompt passes ``context_budget_tokens``, booked so the
        next turn answers; the budget wrap-up once past its share), else the turn-count notice."""
        turn_notice = self.notice_after_turn(trajectory.num_turns)
        if turn_notice == FINAL_TURN_NOTICE or self.context_budget_tokens is None:
            return turn_notice
        pending = [*trajectory.messages, *(r.to_message() for r in results)]
        action = budget_action(
            self.next_prompt_tokens(pending),
            self.context_budget_tokens,
            self.budget_wrap_up_frac,
            wrap_up_sent=bool(trajectory.info.get(NOTICES_KEY)),
        )
        if action == "answer":
            trajectory.info[BUDGET_ANSWER_KEY] = trajectory.num_turns
            return FINAL_TURN_NOTICE
        if action == "wrap_up":
            trajectory.info[BUDGET_WRAP_UP_KEY] = trajectory.num_turns
            return BUDGET_WRAP_UP_NOTICE
        return turn_notice

    def _record_tool_interaction(self, results: list[NativeToolResult], trajectory: Trajectory) -> dict[str, Any]:
        answer_turn = self.is_answer_turn(trajectory, trajectory.num_turns)
        notice = self._notice_for_results(results, trajectory) if results and not answer_turn else None
        if notice is not None:
            last = results[-1]
            try:
                payload = json.loads(last.content)
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                last.content = json.dumps({**payload, NOTICE_KEY: notice}, ensure_ascii=False)
            else:
                last.content = f"{last.content}\n\n{NOTICE_KEY}: {notice}"
            trajectory.info.setdefault(NOTICES_KEY, []).append(trajectory.num_turns)
        info = super()._record_tool_interaction(results, trajectory)
        if results and answer_turn and trajectory.num_turns < self._episode_turn_limit(trajectory):
            trajectory.add_message(Message.user(self._answer_phase_nudge(trajectory.num_turns, trajectory)))
        return info

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        context = context or {}
        rule = grading_rule(context)
        if rule not in GRADING_RULES:
            raise ValueError(
                f"gtm_research: the row names no known grading rule (grading_rule or family {rule!r}); known: "
                f"{', '.join(sorted(GRADING_RULES))}. Add family (and grading_rule) to context_fields."
            )
        trajectory = super()._reset_single(prompt, context)
        if rule in SHOWN_TEXT_RULES or rule in SHOWN_URL_RULES or self._grades_evidence(rule):
            trajectory.info[EVIDENCE_KEY] = EpisodeEvidence()
        block = context.get(ANSWER_FORMAT_BLOCK_COLUMN)
        system = episode_system_prompt(self.system_prompt, block)
        if system != self.system_prompt:
            first = trajectory.messages[0] if trajectory.messages else None
            if first is not None and first.role == "system":
                first.content = system
            else:
                trajectory.messages.insert(0, Message.system(system))
        slices = {"family": str(context.get("family") or rule)}
        task_id = str(context.get("task_id") or "")
        if self.slice_by_task and task_id:
            slices["task"] = task_id
        if self.job_board_function_filter == "per_task":
            if JOB_BOARD_FUNCTION_FILTER_COLUMN not in context:
                raise ValueError(
                    f"gtm_research: job_board_function_filter per_task reads the row's {JOB_BOARD_FUNCTION_FILTER_COLUMN}"
                    f" column; add it to context_fields (task {task_id or '?'})"
                )
            row_filter = row_function_filter(context)
            trajectory.info[FUNCTION_FILTER_KEY] = bool(row_filter)
            if row_filter is not None:
                slices["hiring_filter"] = "on" if row_filter else "off"
        trajectory.info[EPISODE_SLICES_KEY] = slices
        trajectory.info[SNAPSHOT_MISSES_KEY] = 0
        trajectory.info[FROZEN_ANSWERS_KEY] = 0
        trajectory.info[TOOL_NAME_REPAIRS_KEY] = 0
        trajectory.info[DROPPED_CALLS_KEY] = 0
        trajectory.info[PAGE_SOURCE_ANSWERS_KEY] = 0
        trajectory.info[LEAKED_TOOL_CALLS_KEY] = 0
        trajectory.info[ANSWER_RETRIES_KEY] = 0
        trajectory.info[TOOL_LATENCIES_KEY] = {}
        row_as_of = context.get(AS_OF_COLUMN)
        if row_as_of is not None and str(row_as_of).strip():
            trajectory.info[REWIND_AS_OF_KEY] = check_as_of(row_as_of, "the row's as_of")
        return trajectory

    def _grades_evidence(self, rule: str) -> bool:
        return self.evidence_credit == "on" and rule in EVIDENCE_RULES

    @staticmethod
    def _task_prompt(trajectory: Trajectory) -> str | None:
        """The row's ask: the first user message."""
        first = next((m for m in trajectory.messages if m.role == "user"), None)
        return None if first is None else str(first.content)

    def _signed_grade(self, score: float) -> EpisodeGrade:
        """``EpisodeGrade`` takes an objective in ``[0, 1]``, so a signed rule's negative score rides in the
        ``below_chance`` shaping component at the objective term's weight: under the default term (weight 1, exponent
        1) the episode's reward is the grader's score, -1 to 1. With no objective term priced it is 0."""
        term = self.objective_term
        weight = term.weight if term is not None else 0.0
        return EpisodeGrade(max(0.0, score), {BELOW_CHANCE_COMPONENT: weight * min(0.0, score)})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """The rule's floor (0, or -1 under a signed rule, as gtm_bench grades a missing reply) for an episode that
        ended without a text answer; invalid for a row whose gold the rule cannot read."""
        # The rollout repeats the row's fields in every step context; the reset context holds them when a driver does not.
        ctx = {**(trajectory.info.get(CONTEXT_KEY) or {}), **(context or {})}
        rule = grading_rule(ctx)
        # Read once here and never shipped: the evidence leaves the trajectory whatever the grade.
        evidence = trajectory.info.pop(EVIDENCE_KEY, None)
        if not trajectory.info.get(COMPLETED_KEY):
            if rule in GRADING_RULES and GRADING_RULES[rule].signed:
                trajectory.info[GRADE_KEY] = {
                    "rule": rule,
                    "score": -1.0,
                    "parse_error": "no text answer",
                    "grade_error": "parse_failure",
                }
                return self._signed_grade(-1.0)
            return self._signed_grade(0.0)
        gold = ctx.get(ANSWER_KEY)
        if gold is None:
            return self._null_answer_grade(trajectory)
        predicted, parse_error = parse_answer(trajectory.info.get("final_response"), rule)
        shown: dict[str, Any] = {}
        if isinstance(evidence, EpisodeEvidence):
            shown = {"shown_texts": evidence.texts, "shown_urls": list(evidence.texts)}
        if self._grades_evidence(rule):
            shown |= {
                "evidence_credit": "on",
                "evidence": evidence if isinstance(evidence, EpisodeEvidence) else EpisodeEvidence(),
                "prompt": self._task_prompt(trajectory),
            }
        try:
            result = grade(
                rule,
                predicted,
                gold,
                **shown,
                hiring_order_gate=self.hiring_order_gate,
                hiring_near_credit=self.hiring_near_credit,
                neutral_backed_extras=self.neutral_backed_extras,
                neutral_extra_backing=self.neutral_extra_backing,
                gold_gated_share=self.gold_gated_share,
                team_unbacked_gold_credit=self.team_unbacked_gold_credit,
                amount_near_company=self.amount_near_company,
                count_near_shown=self.count_near_shown,
            )
        except (ValueError, TypeError, KeyError) as exc:
            return self._invalid_grade(trajectory, f"gold_error: {rule}: {type(exc).__name__}: {exc}"[:300])
        trajectory.info[GRADE_KEY] = {
            "rule": rule,
            "score": result.score,
            "parse_error": parse_error,
            "grade_error": result.error,
        }
        if rule in HIRING_GATED_RULES:
            gate = "near" if self._grades_evidence(rule) else self.hiring_order_gate
            trajectory.info[GRADE_KEY]["hiring"] = hiring_grade_parts(result.breakdown, gate)
        if self._grades_evidence(rule):
            parts = evidence_grade_parts(result.breakdown)
            if rule in self.neutral_backed_extras:
                parts["neutral_extras"] = float((result.breakdown.get("evidence") or {}).get("neutral_extras") or 0)
            trajectory.info[GRADE_KEY]["evidence"] = parts
        episode_grade = self._signed_grade(result.score)
        weight = self.progress_credit.get(rule)
        if weight is not None and self._grades_evidence(rule):
            share = progress_share(rule, predicted, gold, shown["evidence"], shown["prompt"])
            trajectory.info[GRADE_KEY]["progress"] = share
            term = self.objective_term
            credit = (term.weight if term is not None else 0.0) * weight * share * (1.0 - max(0.0, result.score))
            episode_grade = EpisodeGrade(
                episode_grade.objective, {**episode_grade.shaping, PROGRESS_CREDIT_COMPONENT: credit}
            )
        return self._with_training_terms(trajectory, rule, predicted, gold, result.breakdown, episode_grade)

    def _with_training_terms(
        self,
        trajectory: Trajectory,
        rule: str,
        predicted: Any,
        gold: Any,
        breakdown: dict[str, Any],
        episode_grade: EpisodeGrade,
    ) -> EpisodeGrade:
        """``episode_grade`` with the discovery term and the padding, repeat and refetch penalties the settings turn on
        for ``rule``, each recorded in the episode's grade; unchanged when all are off."""
        graded = trajectory.info[GRADE_KEY]
        shaping = dict(episode_grade.shaping)
        term = self.objective_term
        priced = term.price(episode_grade.objective) if term is not None else 0.0
        reads_calls = self.discovery_weight or self.repeat_penalty or self.refetch_penalty
        calls = episode_calls(trajectory.messages, (DROPPED_CALL_RESULT,)) if reads_calls else []
        if self.discovery_weight and rule in DISCOVERY_RULES and isinstance(predicted, dict):
            share = discovery_share(rule, gold, fetched_contents(calls), self._task_prompt(trajectory))
            if share is not None:
                graded["discovery"] = share
                found = (term.weight if term is not None else 0.0) * share
                shaping[DISCOVERY_COMPONENT] = self.discovery_weight * (found - priced)
        reward = priced + sum(shaping.values())
        padding_penalty = self.padding_penalty_by_rule.get(rule, self.padding_penalty)
        if padding_penalty and rule in self.padding_penalty_rules and self._grades_evidence(rule):
            padded = int((breakdown.get("evidence") or {}).get("unsupported_extras") or 0)
            graded["padded_items"] = padded
            cut = min(self.padding_penalty_cap, padding_penalty * padded, max(0.0, reward))
            shaping[PADDING_PENALTY_COMPONENT] = -cut if cut else 0.0
            reward -= cut
        repeats = repeated_calls(trajectory.messages, calls, self.keep_tool_results) if self.repeat_penalty else []
        if self.repeat_penalty:
            graded["repeats"] = len(repeats)
            cut = min(self.repeat_penalty_cap, self.repeat_penalty * len(repeats), max(0.0, reward))
            shaping[REPEAT_PENALTY_COMPONENT] = -cut if cut else 0.0
            reward -= cut
        if self.refetch_penalty:
            fetched = fetched_contents(calls)
            page_gold = None
            if rule in DISCOVERY_RULES:
                page_gold = discovered_gold(rule, gold, fetched, self._task_prompt(trajectory))
            charged = {call.result_index for call in repeats}
            refetches = [
                call
                for call in refetched_calls(calls, page_gold or [frozenset()] * len(fetched))
                if call.result_index not in charged
            ]
            graded["refetches"] = len(refetches)
            cut = min(self.refetch_penalty_cap, self.refetch_penalty * len(refetches), max(0.0, reward))
            shaping[REFETCH_PENALTY_COMPONENT] = -cut if cut else 0.0
        if shaping == episode_grade.shaping:
            return episode_grade
        return EpisodeGrade(episode_grade.objective, shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        graded = trajectory.info.get(GRADE_KEY) or {}
        score = float(graded.get("score", 0.0))
        # Signed rules score -1 to 1, so outcome/score can be negative; a solve is still a full score.
        metrics["outcome/score"] = score
        metrics[SOLVE_RATE_KEY] = 1.0 if score >= 1.0 else 0.0
        metrics["outcome/answer_parsed"] = 1.0 if graded and graded.get("parse_error") is None else 0.0
        metrics["episode/snapshot_misses"] = float(trajectory.info.get(SNAPSHOT_MISSES_KEY, 0))
        metrics["episode/frozen_board_answers"] = float(trajectory.info.get(FROZEN_ANSWERS_KEY, 0))
        metrics["episode/tool_name_repairs"] = float(trajectory.info.get(TOOL_NAME_REPAIRS_KEY, 0))
        metrics["episode/dropped_tool_calls"] = float(trajectory.info.get(DROPPED_CALLS_KEY, 0))
        metrics["episode/page_source_answers"] = float(trajectory.info.get(PAGE_SOURCE_ANSWERS_KEY, 0))
        metrics["episode/leaked_tool_calls"] = float(trajectory.info.get(LEAKED_TOOL_CALLS_KEY, 0))
        metrics["episode/answer_retries"] = float(trajectory.info.get(ANSWER_RETRIES_KEY, 0))
        metrics["episode/budget_wrap_up"] = 1.0 if BUDGET_WRAP_UP_KEY in trajectory.info else 0.0
        metrics["episode/budget_forced_answer"] = 1.0 if BUDGET_ANSWER_KEY in trajectory.info else 0.0
        last = max((i for i, m in enumerate(trajectory.messages) if m.role == "assistant"), default=0)
        metrics["episode/elided_results"] = float(
            len(elided_indices(trajectory.messages[:last], self.keep_tool_results))
        )
        hiring = graded.get("hiring")
        if hiring:
            metrics["episode/hiring_order"] = hiring["order"]
            metrics["episode/hiring_count_credit"] = hiring["count_credit_mean"]
        evidence = graded.get("evidence")
        if evidence:
            metrics["episode/supported_items"] = evidence["supported_items"]
            metrics["episode/unsupported_extras"] = evidence["unsupported_extras"]
            if "neutral_extras" in evidence:
                metrics["episode/neutral_extras"] = evidence["neutral_extras"]
            metrics["episode/evidence_credit"] = evidence["share"]
        if "progress" in graded:
            metrics["episode/progress"] = float(graded["progress"])
        for key, metric in (
            ("discovery", "episode/discovery_share"),
            ("padded_items", "episode/padded_items"),
            ("repeats", "episode/repeat_calls"),
            ("refetches", "episode/refetch_calls"),
        ):
            if key in graded:
                metrics[metric] = float(graded[key])
        if QUOTA_REMAINING_KEY in trajectory.info:
            metrics["episode/search_quota_remaining"] = float(trajectory.info[QUOTA_REMAINING_KEY])
        metrics.update(tool_latency_metrics(trajectory.info.get(TOOL_LATENCIES_KEY) or {}))
        return metrics

    def verify_backend(self) -> None:
        """Before training: a replaying mode has a snapshot to read, and a mode that reaches the web has its search
        key. A recording mode creates its ``snapshot_dir``, so a run can start from an empty cache directory."""
        super().verify_backend()
        if self.tool_mode != "live":
            if self.snapshot_dir is None and self.snapshot_repo is None:
                raise ValueError(f"gtm_research: tool_mode {self.tool_mode} needs snapshot_dir or snapshot_repo")
            if self.snapshot_dir is not None and self.tool_mode in ("record", "replay-or-live"):
                Path(self.snapshot_dir).mkdir(parents=True, exist_ok=True)
            root = self.snapshot_root()
            if root is None or not Path(root).is_dir():
                raise ValueError(f"gtm_research: snapshot {root} is not a directory")
        if self.frozen_boards_dir is not None or self.frozen_boards_repo is not None:
            frozen_root = self.frozen_boards_root()
            if frozen_root is None or not Path(frozen_root).is_dir():
                raise ValueError(f"gtm_research: frozen boards {frozen_root} is not a directory")
        if self.tool_mode != "replay":
            key = SEARCH_PROVIDER_KEYS[self.live_settings.search_provider]
            if not (env_str(key) or "").strip():
                raise ValueError(f"gtm_research: tool_mode {self.tool_mode} calls the web and {key} is not set")
