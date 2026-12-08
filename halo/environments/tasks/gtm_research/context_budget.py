"""gtm_bench's context shaping (``gtm_bench/context_budget.py``), stub text and budget rule unchanged: tool results
older than the last ``keep`` become a short stub, and a request's estimated tokens decide the wrap-up notice and the
early answer turn. Every function is pure, so the trainer's re-render of a prefix reproduces the prompt it sampled."""

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

from halo.environments.episodes.messages import Message

ELIDED_RESULT_PREFIX = "[earlier result shortened]"
DEFAULT_ELIDED_RESULT_CHARS = 200
DEFAULT_BUDGET_WRAP_UP_FRAC = 0.75
# gtm_bench's characters per token, for a request no engine has counted.
CHARS_PER_TOKEN = 3.5
# The key the wrap-up and final-turn notices ride under in a tool result; a stub keeps the notice.
NOTICE_KEY = "notice"
# Characters of an error text or of an unknown tool's raw arguments a stub keeps.
STUB_DETAIL_CHARS = 120

BudgetAction = Literal["wrap_up", "answer"]


def _quoted(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False) if isinstance(value, str) else str(value)


def _parsed_arguments(arguments: Any) -> dict[str, Any] | str:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        return str(arguments)
    return parsed if isinstance(parsed, dict) else str(arguments)


def key_argument(name: str, arguments: Any) -> str:
    """The argument that tells one call of ``name`` from another: the query, the URL and offset, or the company and
    keyword; an unknown tool's raw arguments, cut."""
    args = _parsed_arguments(arguments)
    if isinstance(args, str):
        return _quoted(args[:STUB_DETAIL_CHARS])
    if name == "web_search" and "query" in args:
        return _quoted(args["query"])
    if name == "fetch_page" and "url" in args:
        offset = args.get("offset")
        return f"{args['url']}" + (f" (offset {offset})" if offset else "")
    if name == "search_job_board" and "company" in args:
        out = f"company {_quoted(args['company'])}"
        if args.get("keyword"):
            out += f" keyword {_quoted(args['keyword'])}"
        if args.get("page") and args.get("page") != 1:
            out += f" page {args['page']}"
        return out
    return _quoted(json.dumps(args, ensure_ascii=False, sort_keys=True)[:STUB_DETAIL_CHARS])


def _size_and_text(content: str) -> tuple[str, str, str | None]:
    """What the result held, its leading text, and its notice."""
    try:
        payload = json.loads(content)
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return f"{len(content)} chars", content, None
    notice = payload.get(NOTICE_KEY) if isinstance(payload.get(NOTICE_KEY), str) else None
    if payload.get("error"):
        return f"error: {str(payload['error'])[:STUB_DETAIL_CHARS]}", "", notice
    if isinstance(payload.get("results"), list):
        results = payload["results"]
        titles = "; ".join(str(r.get("title") or r.get("url") or "") for r in results if isinstance(r, dict))
        return f"{len(results)} results", titles, notice
    if isinstance(payload.get("jobs"), list):
        jobs = payload["jobs"]
        matched = next((payload[k] for k in ("matched", "matched_any", "matched_title") if k in payload), None)
        size = (f"{matched} matched, " if matched is not None else "") + f"{len(jobs)} listed"
        titles = "; ".join(str(j.get("title") or "") for j in jobs if isinstance(j, dict))
        return size, titles, notice
    if isinstance(payload.get("content"), str):
        text = payload["content"]
        size = f"{len(text)} chars of page text"
        if payload.get("next_offset"):
            size += f", more from offset {payload['next_offset']}"
        title = payload.get("title")
        return size, f"{title}: {text}" if title else text, notice
    return f"{len(content)} chars", content, notice


def elided_result(name: str, arguments: Any, content: str, head_chars: int = DEFAULT_ELIDED_RESULT_CHARS) -> str:
    """The stub an old tool result becomes: tool, key argument, what it held, its first ``head_chars`` characters
    (whitespace collapsed) and any notice it carried."""
    size, text, notice = _size_and_text(content)
    out = f"{ELIDED_RESULT_PREFIX} {name} {key_argument(name, arguments)}: {size}."
    head = " ".join(text.split())
    if head_chars > 0 and head:
        out += f" First lines: {head[:head_chars]}" + ("…" if len(head) > head_chars else "")
    if notice:
        out += f"\n{NOTICE_KEY}: {notice}"
    return out


def elided_indices(messages: Sequence[Message], keep: int | None) -> list[int]:
    """Positions of the tool messages older than the last ``keep``; none when ``keep`` is ``None`` or 0."""
    if not keep:
        return []
    tools = [i for i, m in enumerate(messages) if m.role == "tool"]
    return tools[: max(0, len(tools) - keep)]


def elide_tool_results(
    messages: Sequence[Message], keep: int | None, head_chars: int = DEFAULT_ELIDED_RESULT_CHARS
) -> list[Message]:
    """``messages`` with each tool result older than the last ``keep`` replaced by a copy holding its stub; no input
    message changes, and every other message is passed through as is."""
    old = elided_indices(messages, keep)
    if not old:
        return list(messages)
    calls: dict[str, tuple[str, Any]] = {}
    for m in messages:
        for tc in m.tool_calls or []:
            fn = tc.get("function") or {}
            calls[tc.get("id")] = (fn.get("name") or "", fn.get("arguments"))
    out = list(messages)
    for i in old:
        m = messages[i]
        name, arguments = calls.get(m.tool_call_id, (m.name or "tool", "{}"))
        out[i] = replace(m, content=elided_result(name, arguments, m.content or "", head_chars))
    return out


def message_chars(message: Message) -> int:
    """Characters of one request message: its text, its reasoning when the view carries it, each call's name and
    arguments."""
    chars = len(message.content or "") + len(message.thinking or "")
    for tc in message.tool_calls or []:
        fn = tc.get("function") or {}
        arguments = fn.get("arguments")
        chars += len(fn.get("name") or "") + len(
            arguments if isinstance(arguments, str) else json.dumps(arguments or {})
        )
    return chars


def estimate_tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN) if chars > 0 else 0


def budget_action(
    context_tokens: int, budget: int | None, wrap_up_frac: float, wrap_up_sent: bool
) -> BudgetAction | None:
    """``"answer"`` past ``budget``, ``"wrap_up"`` past ``wrap_up_frac * budget`` while no wrap-up notice went out,
    else ``None``; ``budget`` ``None`` or 0 is off."""
    if not budget:
        return None
    if context_tokens > budget:
        return "answer"
    if not wrap_up_sent and context_tokens > wrap_up_frac * budget:
        return "wrap_up"
    return None
