"""An episode's tool calls read back from its transcript: each call that ran with the result it got, the calls that
repeat an earlier call whose result the model still saw whole, and the page fetches that ask for a page already fetched
and find no new gold item. Every function is pure over the messages."""

import json
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from halo.environments.episodes.messages import Message
from halo.environments.tasks.gtm_research.context_budget import elided_indices
from halo.environments.tasks.gtm_research.tool_schemas import (
    FETCH_PAGE,
    SEARCH_JOB_BOARD,
    WEB_SEARCH,
    canonical_tool_name,
)
from halo.environments.tools.definitions import NativeToolCall

# A fetched page with less text than this read as empty, so fetching it again is a retry, not a repeat.
EMPTY_PAGE_CHARS = 200


@dataclass(frozen=True)
class EpisodeCall:
    """One tool call that ran: the tool (its canonical name), its arguments, its result as the model received it in
    full, the position of the assistant message that made it and of the tool message holding its result."""

    name: str
    arguments: dict[str, Any]
    content: str
    turn_index: int
    result_index: int


def episode_calls(messages: Sequence[Message], not_run: Collection[str] = ()) -> list[EpisodeCall]:
    """Each tool call of ``messages`` that got a result, in order. A turn's results follow its assistant message in
    call order, so calls past the per-turn cap get none; a result whose content is in ``not_run`` (a call refused
    unrun on the answer turn) leaves its call out."""
    calls: list[EpisodeCall] = []
    for turn, message in enumerate(messages):
        if message.role != "assistant" or not message.tool_calls:
            continue
        results = []
        for later in range(turn + 1, len(messages)):
            if messages[later].role != "tool":
                break
            results.append(later)
        for raw, at in zip(message.tool_calls, results, strict=False):
            content = messages[at].content or ""
            if content in not_run:
                continue
            call = NativeToolCall.from_openai_format(raw)
            calls.append(EpisodeCall(canonical_tool_name(call.name) or call.name, call.arguments, content, turn, at))
    return calls


def fetched_contents(calls: Sequence[EpisodeCall]) -> list[tuple[str, str]]:
    """Each fetch_page call's url argument and its result, whole."""
    return [(str(call.arguments.get("url") or ""), call.content) for call in calls if call.name == FETCH_PAGE]


def _url_key(url: str) -> str:
    """Host without "www." and the path without a trailing slash; the query and fragment are compared apart."""
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
    except ValueError:
        return url.split("?")[0].split("#")[0].lower().rstrip("/")
    host = (parts.hostname or "").lower().removeprefix("www.")
    return f"{host}{parts.path.rstrip('/')}"


def _url_query(url: str) -> str:
    try:
        return urlsplit(url).query
    except ValueError:
        return ""


def _normalized_query(query: Any) -> str:
    text = query if isinstance(query, str) else json.dumps(query)
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def call_key(call: EpisodeCall) -> tuple[str, str, str]:
    """What makes two calls the same request: the target (the page's host and path, the search query lowercased with
    punctuation dropped, or the job-board arguments but the page), the part of it (the page offset or the board
    page) and, for a page, the query string. A search's max_results and a fetch's render are not compared."""
    args = call.arguments
    if call.name == FETCH_PAGE:
        url = str(args.get("url") or "")
        return _url_key(url), str(args.get("offset") or 0), _url_query(url)
    if call.name == WEB_SEARCH:
        return _normalized_query(args.get("query") or ""), "", ""
    if call.name == SEARCH_JOB_BOARD:
        target = json.dumps({k: v for k, v in args.items() if k != "page"}, sort_keys=True, default=str)
        return target, str(args.get("page") or 1), ""
    return json.dumps(args, sort_keys=True, default=str), "", ""


def result_state(name: str, content: str) -> str:
    """The result's state: error, empty (a page under EMPTY_PAGE_CHARS, a search or board with nothing listed), trunc
    (a page with more from an offset) or ok."""
    try:
        payload = json.loads(content)
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return "ok" if content.strip() else "empty"
    if payload.get("error"):
        return "error"
    if name == FETCH_PAGE:
        text = payload.get("content") if isinstance(payload.get("content"), str) else ""
        if len(text.strip()) < EMPTY_PAGE_CHARS:
            return "empty"
        return "trunc" if payload.get("next_offset") else "ok"
    if name == WEB_SEARCH:
        return "ok" if payload.get("results") else "empty"
    if name == SEARCH_JOB_BOARD:
        matched = next((payload[k] for k in ("matched", "matched_any", "matched_title") if k in payload), None)
        return "ok" if payload.get("jobs") or (matched or 0) > 0 else "empty"
    return "ok"


def repeated_calls(messages: Sequence[Message], calls: Sequence[EpisodeCall], keep: int | None) -> list[EpisodeCall]:
    """The calls that repeat the most recent earlier call with the same :func:`call_key` target and part, when that
    earlier call ran in an earlier turn, returned a result that was not an error or empty, used the same page query
    string, and its result was still whole in the prompt the repeating turn sampled (one of the last ``keep`` tool
    results; every one when ``keep`` is ``None`` or 0)."""
    repeats: list[EpisodeCall] = []
    for k, call in enumerate(calls):
        target, part, query = call_key(call)
        earlier = next(
            (e for e in reversed(calls[:k]) if e.name == call.name and call_key(e)[:2] == (target, part)), None
        )
        if earlier is None or earlier.result_index > call.turn_index:
            continue
        if result_state(earlier.name, earlier.content) in ("error", "empty") or call_key(earlier)[2] != query:
            continue
        if earlier.result_index in elided_indices(messages[: call.turn_index], keep):
            continue
        repeats.append(call)
    return repeats


def refetched_calls(calls: Sequence[EpisodeCall], page_gold: Sequence[frozenset[int]]) -> list[EpisodeCall]:
    """The fetch_page calls whose :func:`call_key` (page, offset and query string) matches an earlier fetch_page call
    whose result was not an error or empty, and whose page names no gold item that no earlier fetched page named.
    ``page_gold`` holds, for each fetch_page call of ``calls`` in order, the gold items its page names; empty sets when
    nothing is measured. Unlike :func:`repeated_calls`, it does not matter whether the earlier result is still in the
    prompt. Raises ``ValueError`` when ``page_gold`` does not hold one entry per fetch_page call."""
    fetches = [call for call in calls if call.name == FETCH_PAGE]
    if len(page_gold) != len(fetches):
        raise ValueError(f"page_gold holds {len(page_gold)} entries for {len(fetches)} fetch_page calls")
    fetched: set[tuple[str, str, str]] = set()
    found: set[int] = set()
    refetches = []
    for call, gold in zip(fetches, page_gold, strict=True):
        key = call_key(call)
        if key in fetched and gold <= found:
            refetches.append(call)
        if result_state(call.name, call.content) not in ("error", "empty"):
            fetched.add(key)
        found |= gold
    return refetches
