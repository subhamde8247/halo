"""The web_search tool on Tavily, Firecrawl, Linkup or the Linkup Training platform (Pause and Rewind), as gtm_bench
runs it: rate-limited POSTs with 429 retries inside one bounded wait, an out-of-credits marker file under the cache
directory, provider JSON parsed to ``{"title", "url", "snippet"}`` rows, and non-empty results cached per provider,
settings, count and query. The API key is read from the environment on each call."""

import contextlib
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Literal, get_args

import httpx

from halo.env import env_str
from halo.environments.tasks.gtm_research.disk_cache import DiskCache
from halo.environments.tasks.gtm_research.request_pacing import (
    MIN_REQUEST_S,
    DeadlineExceeded,
    FileWindowLimiter,
    RateLimited,
    RateLimiter,
    SlidingWindowLimiter,
    call_deadline,
    get_call_deadline,
    request_timeout,
)
from halo.environments.tasks.gtm_research.safe_fetch import FETCH_TIMEOUT_S
from halo.environments.tasks.gtm_research.tool_schemas import MAX_SEARCH_RESULTS

SearchProvider = Literal["tavily", "firecrawl", "linkup", "linkup_pause", "linkup_rewind"]
SEARCH_PROVIDERS: tuple[str, ...] = get_args(SearchProvider)
LINKUP_PAUSE = "linkup_pause"
LINKUP_REWIND = "linkup_rewind"
# Backends that keep a frozen copy of the pages they return, which fetch_page reads instead of the live web.
PAGE_SOURCE_PROVIDERS = (LINKUP_PAUSE, LINKUP_REWIND)
PauseProfile = Literal["lexical", "hybrid", "hybrid-rerank"]
PAUSE_PROFILES: tuple[str, ...] = get_args(PauseProfile)
# The default task set asks about the web as of this day (task_set.env's GTM_REWIND_AS_OF); eval.sh passes the ext set's.
DEFAULT_REWIND_AS_OF = "2026-12-03"
MAX_TRAINING_QUERY_CHARS = 8192
QUOTA_REMAINING_HEADER = "X-Quota-Remaining"
# A row's own Rewind day, set around one tool call by ``episode_as_of``.
_EPISODE_AS_OF: ContextVar[str | None] = ContextVar("gtm_research_rewind_as_of", default=None)
MAX_RETRIES = 3
BACKOFF_BASE_S = 2.0
BACKOFF_CAP_S = 60.0
# One web_search, its rate-limiter waits, retries and backoffs included, ends within this; the limiter alone waits at
# most LIMITER_MAX_WAIT_S. Past either, the call answers SEARCH_BUSY_ERROR.
SEARCH_DEADLINE_S = 45.0
LIMITER_MAX_WAIT_S = 20.0
SEARCH_BUSY_ERROR = "search is busy, try again in a moment"
# Tavily's `content` is up to three ~500-character chunks; the cap keeps a snippet near the length Firecrawl returns.
TAVILY_SNIPPET_CHARS = 400
# Linkup's snippets are cut per query and can run to whole paragraphs; the cap matches Tavily's.
LINKUP_SNIPPET_CHARS = TAVILY_SNIPPET_CHARS
# Pause passages and Rewind's full page text are cut to the same cap.
LINKUP_TRAINING_SNIPPET_CHARS = TAVILY_SNIPPET_CHARS
# Linkup answers 429 both for "out of credit" and "too many requests", and 400 for a query with no results. Its docs
# (docs.linkup.so, Errors) name neither error code, so these match the code or message of the documented error body.
_LINKUP_CREDIT_ERROR = re.compile(r"credit|insufficient|fund", re.IGNORECASE)
_LINKUP_NO_RESULT_ERROR = re.compile(r"no[\s_-]*results?", re.IGNORECASE)


def parse_tavily_search(payload: Any, n: int) -> list[dict[str, str]]:
    """Tavily search JSON as web_search results. Raises ``ValueError`` when Tavily reports an error."""
    if not isinstance(payload, dict):
        raise ValueError("Tavily returned a non-object response")
    detail = payload.get("detail")
    if detail is not None and "results" not in payload:
        message = detail.get("error") if isinstance(detail, dict) else detail
        raise ValueError(f"Tavily search failed: {message or 'no error message'}")
    rows = payload.get("results")
    if not isinstance(rows, list):
        rows = []
    return [
        {
            "title": r.get("title") or "",
            "url": r.get("url") or "",
            "snippet": (r.get("content") or "")[:TAVILY_SNIPPET_CHARS],
        }
        for r in rows
        if isinstance(r, dict)
    ][:n]


def parse_firecrawl_search(payload: Any, n: int) -> list[dict[str, str]]:
    """Firecrawl search JSON as web_search results; v2 puts them under ``data.web``, v1 returned ``data`` as a flat
    list. Raises ``ValueError`` when Firecrawl reports a failure."""
    if not isinstance(payload, dict):
        raise ValueError("Firecrawl returned a non-object response")
    if payload.get("success") is False:
        raise ValueError(f"Firecrawl search failed: {payload.get('error') or 'no error message'}")
    data = payload.get("data")
    if isinstance(data, dict):
        rows = data.get("web") or []
    elif isinstance(data, list):
        rows = data
    else:
        rows = []
    return [
        {"title": r.get("title") or "", "url": r.get("url") or "", "snippet": r.get("description") or ""}
        for r in rows
        if isinstance(r, dict)
    ][:n]


def linkup_error_text(payload: Any) -> str:
    """The ``code`` and ``message`` of Linkup's ``{"statusCode", "error": {"code", "message", "details"}}`` error body,
    joined; empty when the body has neither."""
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    if isinstance(error, dict):
        return " ".join(str(error[k]) for k in ("code", "message") if error.get(k))
    return error if isinstance(error, str) else ""


def parse_linkup_search(payload: Any, n: int) -> list[dict[str, str]]:
    """Linkup ``searchResults`` JSON as web_search results, image rows dropped. Raises ``ValueError`` when Linkup
    reports an error."""
    if not isinstance(payload, dict):
        raise ValueError("Linkup returned a non-object response")
    if "results" not in payload and "error" in payload:
        raise ValueError(f"Linkup search failed: {linkup_error_text(payload) or 'no error message'}")
    rows = payload.get("results")
    if not isinstance(rows, list):
        rows = []
    return [
        {
            "title": r.get("name") or "",
            "url": r.get("url") or "",
            "snippet": (r.get("content") or "")[:LINKUP_SNIPPET_CHARS],
        }
        for r in rows
        if isinstance(r, dict) and r.get("type") != "image"
    ][:n]


def check_as_of(day: Any, owner: str = "as_of") -> str:
    """``day`` as a ``YYYY-MM-DD`` string. Raises ``ValueError`` naming ``owner`` for anything else."""
    text = str(day).strip()
    try:
        date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{owner} must be a YYYY-MM-DD day, got {day!r}") from None
    if len(text) != 10:
        raise ValueError(f"{owner} must be a YYYY-MM-DD day, got {day!r}")
    return text


@contextlib.contextmanager
def episode_as_of(day: Any) -> Iterator[None]:
    """Rewind reads ``day`` inside the block, in place of the run's ``rewind_as_of``; a blank day changes nothing."""
    if day is None or not str(day).strip():
        yield
        return
    token = _EPISODE_AS_OF.set(check_as_of(day))
    try:
        yield
    finally:
        _EPISODE_AS_OF.reset(token)


def parse_linkup_training_search(payload: Any, n: int) -> list[dict[str, str]]:
    """Pause or Rewind search JSON as web_search rows. A Pause row keeps its ``doc_id``, which
    ``snapshots.EpisodePages`` takes off before the model reads it. Raises ``ValueError`` for a non-object."""
    if not isinstance(payload, dict):
        raise ValueError("Linkup Training returned a non-object response")
    rows = payload.get("results")
    if not isinstance(rows, list):
        rows = []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        row = {
            "title": r.get("name") or "",
            "url": r.get("url") or "",
            "snippet": (r.get("content") or "")[:LINKUP_TRAINING_SNIPPET_CHARS],
        }
        if r.get("doc_id"):
            row["doc_id"] = str(r["doc_id"])
        out.append(row)
    return out[:n]


def linkup_training_page_record(payload: Any, url: str) -> dict[str, Any]:
    """A Pause or Rewind fetch reply as a fetch_page record. Raises ``ValueError`` when it holds no text."""
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), str):
        raise ValueError("Linkup Training fetch returned no content")
    return {
        "final_url": payload.get("url") or url,
        "status": 200,
        "title": payload.get("name"),
        "text": payload["content"],
    }


def _error_detail(resp: httpx.Response) -> str:
    payload = _response_json(resp)
    if isinstance(payload, dict):
        for k in ("detail", "error", "message"):
            if payload.get(k):
                return json.dumps(payload[k], ensure_ascii=False)[:200]
    return (resp.text or "").strip()[:200]


def _response_json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def is_linkup_quota_reply(resp: httpx.Response) -> bool:
    """True when a Linkup HTTP 429 says the account is out of credit rather than over the rate limit."""
    return resp.status_code == 429 and bool(_LINKUP_CREDIT_ERROR.search(linkup_error_text(_response_json(resp))))


def is_linkup_no_result_reply(resp: httpx.Response) -> bool:
    """True when a Linkup HTTP 400 means the query found nothing, which web_search reports as zero results."""
    return resp.status_code == 400 and bool(_LINKUP_NO_RESULT_ERROR.search(linkup_error_text(_response_json(resp))))


def _never(resp: httpx.Response) -> bool:
    return False


@dataclass(frozen=True)
class SearchOptions:
    """Settings besides the query that change a provider's results: Pause's retrieval ``profile`` (``None`` leaves it
    to the server, which uses the highest the key allows) and Rewind's day."""

    profile: str | None = None
    as_of: str = DEFAULT_REWIND_AS_OF


def _tavily_body(query: str, n: int, options: SearchOptions) -> dict[str, Any]:
    """Basic depth (one credit) and no answer, raw content or images."""
    return {
        "query": query,
        "max_results": n,
        "search_depth": "basic",
        "topic": "general",
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
        "auto_parameters": False,
    }


def _firecrawl_body(query: str, n: int, options: SearchOptions) -> dict[str, Any]:
    # highlights=false returns the provider's plain snippet.
    return {"query": query, "limit": n, "highlights": False}


def _linkup_body(query: str, n: int, options: SearchOptions) -> dict[str, Any]:
    """Standard depth with plain search results: no LLM answer, no images."""
    return {"q": query, "depth": "standard", "outputType": "searchResults", "maxResults": n, "includeImages": False}


def _pause_body(query: str, n: int, options: SearchOptions) -> dict[str, Any]:
    """``max_results`` maps to ``hits``; ``profile`` is sent only when set."""
    body: dict[str, Any] = {"query": query[:MAX_TRAINING_QUERY_CHARS], "hits": n}
    if options.profile:
        body["profile"] = options.profile
    return body


def _rewind_body(query: str, n: int, options: SearchOptions) -> dict[str, Any]:
    """Rewind takes no result count; the rows are cut to ``n`` after parsing."""
    return {"query": query[:MAX_TRAINING_QUERY_CHARS], "as_of": options.as_of}


@dataclass(frozen=True)
class SearchProviderSpec:
    """One search API: where to POST, which variable holds its key, its default request rate, the statuses that mean
    the account is out of credits, and how to build a request and parse a reply. ``is_quota_reply`` marks an
    out-of-credits reply that shares its status with another (Linkup's 429); ``is_no_result_reply`` marks an error
    status that means zero results. The Linkup Training services also set ``fetch_url`` (their own page copies),
    ``retry_statuses`` beyond 429, ``missing_statuses`` (no copy, no data that day), ``named_error_statuses`` (a
    ``ValueError`` naming the status and the server's detail) and ``per_second`` pacing."""

    url: str
    key_variable: str
    requests_per_minute: int
    quota_statuses: frozenset[int]
    quota_message: str
    build_body: Callable[[str, int, SearchOptions], dict[str, Any]]
    parse: Callable[[Any, int], list[dict[str, str]]]
    is_quota_reply: Callable[[httpx.Response], bool] = _never
    is_no_result_reply: Callable[[httpx.Response], bool] = _never
    label: str = ""
    fetch_url: str | None = None
    retry_statuses: frozenset[int] = frozenset({429})
    missing_statuses: frozenset[int] = frozenset()
    named_error_statuses: frozenset[int] = frozenset()
    per_second: bool = False


# Tavily's free plan allows 100 requests a minute per account and the default stays well under it; Firecrawl's allows
# 10. Tavily's 432 is the plan's credit limit and 433 the pay-as-you-go limit. Linkup allows 10 searches a second per
# organization (docs.linkup.so, Rate Limits) and the default is half that. The Linkup Training services (the Halo
# competition's participant guide) allow 100 requests a second per key; the default is half that, paced over one
# second. Their 403 is a spent key quota (or, for Rewind, a key Rewind is not enabled on).
SEARCH_PROVIDER_SPECS: dict[str, SearchProviderSpec] = {
    "tavily": SearchProviderSpec(
        url="https://api.tavily.com/search",
        key_variable="TAVILY_API_KEY",
        requests_per_minute=30,
        quota_statuses=frozenset({432, 433}),
        quota_message="search provider is out of credits (Tavily HTTP 432/433)",
        build_body=_tavily_body,
        parse=parse_tavily_search,
    ),
    "firecrawl": SearchProviderSpec(
        url="https://api.firecrawl.dev/v2/search",
        key_variable="FIRECRAWL_API_KEY",
        requests_per_minute=10,
        quota_statuses=frozenset({402}),
        quota_message="search provider is out of credits (Firecrawl HTTP 402)",
        build_body=_firecrawl_body,
        parse=parse_firecrawl_search,
    ),
    "linkup": SearchProviderSpec(
        url="https://api.linkup.so/v1/search",
        key_variable="LINKUP_API_KEY",
        requests_per_minute=300,
        quota_statuses=frozenset(),
        quota_message="search provider is out of credits (Linkup HTTP 429)",
        build_body=_linkup_body,
        parse=parse_linkup_search,
        is_quota_reply=is_linkup_quota_reply,
        is_no_result_reply=is_linkup_no_result_reply,
    ),
    LINKUP_PAUSE: SearchProviderSpec(
        url="https://whitecircle.rl.linkup.so/v1/search",
        key_variable="LINKUP_PAUSE_API_KEY",
        requests_per_minute=3000,
        quota_statuses=frozenset({403}),
        quota_message="search provider is out of credits (Linkup Pause HTTP 403)",
        build_body=_pause_body,
        parse=parse_linkup_training_search,
        label="Linkup Pause",
        fetch_url="https://whitecircle.rl.linkup.so/v1/fetch",
        retry_statuses=frozenset({429, 503, 504}),
        missing_statuses=frozenset({404}),
        named_error_statuses=frozenset({400, 401, 415}),
        per_second=True,
    ),
    LINKUP_REWIND: SearchProviderSpec(
        url="https://wc-rewind.rl.linkup.so/v1/rewind/search",
        key_variable="LINKUP_REWIND_API_KEY",
        requests_per_minute=3000,
        quota_statuses=frozenset({403}),
        quota_message="search provider is out of credits (Linkup Rewind HTTP 403)",
        build_body=_rewind_body,
        parse=parse_linkup_training_search,
        label="Linkup Rewind",
        fetch_url="https://wc-rewind.rl.linkup.so/v1/rewind/fetch",
        retry_statuses=frozenset({429, 502, 503}),
        missing_statuses=frozenset({404, 422}),
        named_error_statuses=frozenset({400, 401, 415}),
        per_second=True,
    ),
}


def retry_delay_s(attempt: int, retry_after: str | None, now: datetime | None = None) -> float:
    """Seconds to wait before retry number ``attempt`` (0-based) after an HTTP 429: a Retry-After header in seconds or
    as an HTTP date wins, else the delay doubles from ``BACKOFF_BASE_S``; always capped at ``BACKOFF_CAP_S``."""
    if retry_after:
        value = retry_after.strip()
        try:
            return min(BACKOFF_CAP_S, max(0.0, float(value)))
        except ValueError:
            pass
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            when = None
        if when is not None:
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            delta = (when - (now or datetime.now(UTC))).total_seconds()
            return min(BACKOFF_CAP_S, max(0.0, delta))
    return min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**attempt)


def _wait_cap(cap_s: float) -> float:
    """``cap_s``, cut so a wait still leaves ``MIN_REQUEST_S`` before the call's deadline."""
    deadline = get_call_deadline()
    return cap_s if deadline is None else min(cap_s, deadline.remaining() - MIN_REQUEST_S)


class WebSearch:
    """web_search on one provider. With ``cache_dir`` the rate limit is held across every process sharing that
    directory and an out-of-credits reply leaves ``<cache_dir>/<provider>_quota_exhausted``, which stops later calls
    until it is deleted; without it the limit is this instance's own. A Training service's fetches go through the
    same limiter as its searches, since they spend the same key's rate."""

    def __init__(
        self,
        provider: str,
        requests_per_minute: int | None,
        cache: DiskCache,
        cache_dir: Path | None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        options: SearchOptions | None = None,
    ):
        self.provider = provider
        self._spec = SEARCH_PROVIDER_SPECS[provider]
        rate = requests_per_minute or self._spec.requests_per_minute
        permits, window = (max(1, rate // 60), 1.0) if self._spec.per_second else (rate, 60.0)
        self.limiter: RateLimiter = (
            FileWindowLimiter(cache_dir / f"{provider}_rate", permits, window)
            if cache_dir is not None
            else SlidingWindowLimiter(permits, window)
        )
        self._quota_marker = cache_dir / f"{provider}_quota_exhausted" if cache_dir is not None else None
        self._cache = cache
        self._transport = transport
        self._sleep = sleep
        self.options = options or SearchOptions()
        self._quota_lock = threading.Lock()
        self.quota_remaining: int | None = None

    def as_of(self) -> str:
        """Rewind's day: the row's own inside ``episode_as_of``, else the run's."""
        return _EPISODE_AS_OF.get() or self.options.as_of

    def key_tags(self) -> dict[str, str]:
        """The settings besides the query that change this provider's results, for cache and snapshot keys."""
        if self.provider == LINKUP_PAUSE:
            return {"search_profile": self.options.profile} if self.options.profile else {}
        if self.provider == LINKUP_REWIND:
            return {"as_of": self.as_of()}
        return {}

    def __call__(self, query: str, max_results: int = MAX_SEARCH_RESULTS) -> dict[str, Any]:
        """``{"query", "provider", "results": [{"title", "url", "snippet"}], "cached"}`` or ``{"query", "error"}``.
        Raises ``RuntimeError`` when the provider is out of credits."""
        query = (query or "").strip()
        if not query:
            return {"query": query, "error": "empty query"}
        try:
            n = max(1, min(MAX_SEARCH_RESULTS, int(max_results or MAX_SEARCH_RESULTS)))
        except (TypeError, ValueError):
            n = MAX_SEARCH_RESULTS
        options = SearchOptions(profile=self.options.profile, as_of=self.as_of())
        variant = "".join(f"|{k}={v}" for k, v in sorted(self.key_tags().items()))
        key = f"{self.provider}{variant}|{n}|{query}"
        results = self._cache.get("search", key)
        cached = results is not None
        if results is None:
            try:
                with call_deadline(SEARCH_DEADLINE_S):
                    payload = self._post(self._spec.url, self._spec.build_body(query, n, options))
                if payload is None:
                    raise ValueError(f"{self._spec.label} has no data for as_of {options.as_of}")
                results = self._spec.parse(payload, n)
            except (RateLimited, DeadlineExceeded):
                return {"query": query, "error": SEARCH_BUSY_ERROR, "error_class": "busy"}
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                # The model reads provider failures as a tool error and can retry.
                return {"query": query, "error": f"search failed: {type(exc).__name__}: {exc}"[:300]}
            if results:
                self._cache.put("search", key, results)
        return {"query": query, "provider": self.provider, "results": results, "cached": cached}

    def fetch_record(self, url: str, doc_id: str | None) -> dict[str, Any] | None:
        """The provider's copy of ``url`` as a fetch_page record, or ``None`` when it has none: Pause reads by the
        ``doc_id`` its search returned, Rewind by the URL exactly as its search returned it, at ``as_of``. Raises as
        ``_post`` does."""
        if self._spec.fetch_url is None or (self.provider == LINKUP_PAUSE and not doc_id):
            return None
        body = {"doc_id": doc_id} if self.provider == LINKUP_PAUSE else {"url": url, "as_of": self.as_of()}
        payload = self._post(self._spec.fetch_url, body)
        return None if payload is None else linkup_training_page_record(payload, url)

    def _post(self, url: str, body: dict[str, Any]) -> Any:
        """POST ``body`` with the bearer key through the limiter and return the JSON. Raises ``KeyError`` naming the
        key's variable when it is unset, ``RuntimeError`` when out of credits, ``ValueError`` for a named error status,
        ``httpx.HTTPStatusError`` for any other HTTP error or a retry status after the last of ``MAX_RETRIES``
        retries. A reply the provider uses for "no results" comes back as ``{"results": []}``, and a missing status
        (no copy, no data that day) as ``None``. Raises ``RateLimited`` when the limiter or a backoff would wait past
        ``LIMITER_MAX_WAIT_S`` or the call's deadline, and ``DeadlineExceeded`` past the deadline."""
        spec = self._spec
        api_key = env_str(spec.key_variable)
        if not api_key:
            raise KeyError(spec.key_variable)
        if self._quota_marker is not None and self._quota_marker.exists():
            raise RuntimeError(spec.quota_message)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        with httpx.Client(transport=self._transport) as client:
            for attempt in range(MAX_RETRIES + 1):
                self.limiter.acquire(_wait_cap(LIMITER_MAX_WAIT_S))
                resp = client.post(url, json=body, headers=headers, timeout=request_timeout(FETCH_TIMEOUT_S))
                status = resp.status_code
                out_of_credits = status in spec.quota_statuses or spec.is_quota_reply(resp)
                if status in spec.retry_statuses and not out_of_credits and attempt < MAX_RETRIES:
                    delay = retry_delay_s(attempt, resp.headers.get("Retry-After"))
                    if delay > _wait_cap(float("inf")):
                        raise RateLimited(f"HTTP {status}: the retry {delay:.0f}s away would pass the call's deadline")
                    self._sleep(delay)
                    continue
                if out_of_credits:
                    if self._quota_marker is not None:
                        self._quota_marker.parent.mkdir(parents=True, exist_ok=True)
                        self._quota_marker.write_text(datetime.now(UTC).isoformat())
                    raise RuntimeError(spec.quota_message)
                if spec.is_no_result_reply(resp):
                    return {"results": []}
                if status in spec.missing_statuses:
                    return None
                if status in spec.named_error_statuses:
                    if status == 401:
                        raise ValueError(f"{spec.label} rejected the API key (HTTP 401)")
                    raise ValueError(f"{spec.label} HTTP {status}: {_error_detail(resp)}")
                resp.raise_for_status()
                self._note_quota(resp)
                return resp.json()
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _note_quota(self, resp: httpx.Response) -> None:
        try:
            value = int((resp.headers.get(QUOTA_REMAINING_HEADER) or "").strip())
        except ValueError:
            return
        with self._quota_lock:
            self.quota_remaining = value
