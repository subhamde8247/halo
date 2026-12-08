"""The three research tools run live, with gtm_bench's argument filtering and result shapes so their results record
into snapshots interchangeable with gtm_bench's: ``LiveTools`` dispatches web_search, fetch_page (with its Jina
Reader render fallback and the Workday job JSON path) and search_job_board, each within its deadline, and turns no
network or provider failure into an exception."""

import contextlib
import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from halo.env import data_path, env_str
from halo.environments.tasks.gtm_research.disk_cache import DiskCache
from halo.environments.tasks.gtm_research.job_board_parsing import workday_job_api_url, workday_job_text
from halo.environments.tasks.gtm_research.job_board_search import (
    BoardNotFound,
    JobBoardSearch,
    WorkdayClient,
    WorkdayHTTPError,
)
from halo.environments.tasks.gtm_research.page_text import (
    BOT_CHALLENGE,
    PAGE_PROBLEM_ERRORS,
    find_page_problem,
    needs_render,
    page_record,
)
from halo.environments.tasks.gtm_research.request_pacing import (
    DeadlineExceeded,
    RateLimited,
    WorkdayPacer,
    call_deadline,
)
from halo.environments.tasks.gtm_research.safe_fetch import (
    HostResolutionError,
    SafeFetcher,
    UnsafeURLError,
    content_type_of,
    resolve_host,
)
from halo.environments.tasks.gtm_research.search_providers import (
    DEFAULT_REWIND_AS_OF,
    LINKUP_REWIND,
    PAGE_SOURCE_PROVIDERS,
    PAUSE_PROFILES,
    SEARCH_PROVIDERS,
    SearchOptions,
    WebSearch,
    check_as_of,
)
from halo.environments.tasks.gtm_research.tool_schemas import (
    DEFAULT_TOOL_VIEW,
    FETCH_PAGE,
    SEARCH_JOB_BOARD,
    SOURCE_PAGE_CHARS,
    TOOL_NAMES,
    TOOL_PARAMETERS,
    TOOL_VIEWS,
    WEB_SEARCH,
)

JINA_READER_PREFIX = "https://r.jina.ai/"
# Jina renders slowly; it gets longer than a direct fetch.
JINA_TIMEOUT_S = 45.0
# Errors gtm_bench's MCP server turns into an error result instead of a failed call; RuntimeError carries a search
# provider's out-of-credits reply.
_HANDLER_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, httpx.HTTPError)
# gtm_bench's RENDER_OFF_NOTE: what a fetch that would have been rendered says when rendering is off.
RENDER_OFF_NOTE = "browser rendering is off in this run; this is the plain fetch"


def unknown_tool_result(name: str) -> dict[str, Any]:
    return {"error": f"unknown tool {name}; valid tools: {', '.join(TOOL_NAMES)}"}


def _jina_title(text: str) -> str | None:
    match = re.match(r"\s*Title:\s*(.+)", text)
    return match.group(1).strip()[:200] if match else None


@dataclass(frozen=True)
class LiveToolSettings:
    """How the live tools run. ``cache_dir`` roots the disk cache and the cross-process limiter and pacer directories;
    ``None`` disables the cache and keeps the search rate limit in this process. ``search_requests_per_minute``
    ``None`` takes the provider's default (Tavily 30, Firecrawl 10, Linkup 300, Linkup Pause and Rewind 3000, paced per
    second). ``search_profile`` is Pause's retrieval profile (``None`` leaves it to the server) and ``rewind_as_of``
    Rewind's day. ``job_board_budget_s`` caps one search_job_board call, waits included; the Workday intervals space
    requests to any Workday host and to one host. ``tool_view`` is the version of the outputs the model sees.
    ``fetch_deadline_s`` bounds one fetch_page, redirects and the render included. ``render_fallback`` false never calls
    Jina Reader; under a Linkup Training provider its page copy then stands in for a blocked or empty plain fetch."""

    cache_dir: Path | None = None
    search_provider: str = "tavily"
    search_requests_per_minute: int | None = None
    search_profile: str | None = None
    rewind_as_of: str = DEFAULT_REWIND_AS_OF
    job_board_budget_s: float = 100.0
    workday_global_interval_s: float = 1.5
    workday_host_interval_s: float = 3.0
    tool_view: str = DEFAULT_TOOL_VIEW
    fetch_deadline_s: float = 30.0
    render_fallback: bool = True

    def __post_init__(self) -> None:
        if self.tool_view not in TOOL_VIEWS:
            raise ValueError(f"tool_view must be one of {TOOL_VIEWS}, got {self.tool_view!r}")
        if self.search_provider not in SEARCH_PROVIDERS:
            raise ValueError(f"search_provider must be one of {SEARCH_PROVIDERS}, got {self.search_provider!r}")
        rate = self.search_requests_per_minute
        if rate is not None and (not isinstance(rate, int) or isinstance(rate, bool) or rate < 1):
            raise ValueError(f"search_requests_per_minute must be None or an integer >= 1, got {rate!r}")
        if self.search_profile is not None and self.search_profile not in PAUSE_PROFILES:
            raise ValueError(f"search_profile must be None or one of {PAUSE_PROFILES}, got {self.search_profile!r}")
        check_as_of(self.rewind_as_of, "rewind_as_of")
        for name in ("job_board_budget_s", "workday_global_interval_s", "workday_host_interval_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number of seconds, got {value!r}")
        deadline = self.fetch_deadline_s
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not 0 < deadline < float("inf"):
            raise ValueError(f"fetch_deadline_s must be a positive number of seconds, got {deadline!r}")
        if not isinstance(self.render_fallback, bool):
            raise ValueError(f"render_fallback must be a bool, got {self.render_fallback!r}")


def _page_problem(record: dict[str, Any]) -> str | None:
    if "error" in record:
        return None
    return find_page_problem(record.get("title"), record.get("text") or "")


class LiveTools:
    """``tools(name, args)`` runs one research tool live and returns its gtm_bench-shaped result. ``resolve(host,
    port)`` gives a host's addresses for the SSRF check (default: ``socket.getaddrinfo``) and ``transport`` goes into
    every ``httpx.Client``."""

    def __init__(
        self,
        settings: LiveToolSettings,
        *,
        resolve: Callable[[str, int], list[str]] | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.settings = settings
        self._cache = DiskCache(settings.cache_dir)
        self._fetcher = SafeFetcher(resolve=resolve or resolve_host, transport=transport)
        pacer_root = settings.cache_dir if settings.cache_dir is not None else Path(data_path("gtm_research"))
        pacer = WorkdayPacer(
            pacer_root / "workday_pacer", settings.workday_global_interval_s, settings.workday_host_interval_s
        )
        self._workday = WorkdayClient(self._fetcher, pacer, settings.job_board_budget_s)
        web_search = WebSearch(
            settings.search_provider,
            settings.search_requests_per_minute,
            self._cache,
            settings.cache_dir,
            transport,
            options=SearchOptions(profile=settings.search_profile, as_of=settings.rewind_as_of),
        )
        self.web_search = web_search
        job_boards = JobBoardSearch(
            self._fetcher,
            self._cache,
            self._workday,
            web_search,
            settings.job_board_budget_s,
            tool_view=settings.tool_view,
        )
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            WEB_SEARCH: web_search,
            FETCH_PAGE: self.fetch_page,
            SEARCH_JOB_BOARD: job_boards,
        }

    def __call__(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """The tool's result, or an error result for an unknown tool, bad arguments or a failure; never raises for
        one."""
        handler = self._handlers.get(name)
        if handler is None:
            return unknown_tool_result(name)
        if not isinstance(args, dict):
            return {"error": "arguments must be a JSON object"}
        kwargs = {k: v for k, v in args.items() if k in TOOL_PARAMETERS[name]["properties"]}
        missing = [
            p.name
            for p in inspect.signature(handler).parameters.values()
            if p.default is inspect.Parameter.empty and p.name not in kwargs
        ]
        if missing:
            # The message Python gives gtm_bench's handler function, which is named after the tool, for the same call.
            return {"error": f"bad arguments: {name}() missing 1 required positional argument: '{missing[0]}'"}
        budget_s = self.settings.job_board_budget_s
        # fetch_page and web_search bind their own deadlines.
        scope = call_deadline(budget_s) if name == SEARCH_JOB_BOARD else contextlib.nullcontext()
        try:
            with scope:
                return handler(**kwargs)
        except TypeError as exc:
            return {"error": f"bad arguments: {exc}"}
        except DeadlineExceeded:
            return {"error": f"{name} timed out: no complete answer within {budget_s:g} s", "error_class": "timeout"}
        except _HANDLER_ERRORS as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:500]}

    def fetch_page(self, url: str, offset: int = 0, render: bool = False) -> dict[str, Any]:
        """Up to ``SOURCE_PAGE_CHARS`` of ``url``'s main text from ``offset``, within ``fetch_deadline_s``. ``render``
        reads it through Jina Reader, which runs the page's JavaScript; a plain fetch that looks blocked, empty or like
        a JavaScript shell, or is a PDF, is retried once that way and marked ``auto_rendered``. A public Workday posting
        is read from its JSON endpoint instead. Under ``tool_view`` v2 a bot challenge or a "not found" page is an
        error result, and a plain fetch that is a bot challenge is rendered."""
        with call_deadline(self.settings.fetch_deadline_s):
            return self._read_page(url, offset, render)

    def _read_page(self, url: str, offset: Any, render: Any) -> dict[str, Any]:
        try:
            offset = max(0, int(offset or 0))
        except (TypeError, ValueError):
            offset = 0
        render = render is True or str(render).strip().lower() == "true"
        render_off = not self.settings.render_fallback
        asked_render = render
        if render_off:
            render = False
        workday_api = None if render else workday_job_api_url(url)
        if render:
            key = f"render|{url}"
        elif workday_api:
            key = f"workday_job|{url}"
        else:
            key = url

        def fetch() -> dict[str, Any]:
            if workday_api:
                self._fetcher.check_url(url)
                return self._fetch_workday_job(workday_api)
            return self._fetch_record(url, render)

        record, cached, failure = self._cached_record(key, fetch)
        if record is None:
            return {"url": url, **failure}
        auto_rendered = False
        render_error = None
        v2 = self.settings.tool_view == "v2"
        wants_render = needs_render(record) or (v2 and _page_problem(record) == BOT_CHALLENGE)
        if not render and not render_off and wants_render:
            rendered, r_cached, r_failure = self._cached_record(f"render|{url}", lambda: self._fetch_record(url, True))
            if rendered is not None and (rendered.get("text") or "").strip():
                record, cached, auto_rendered = rendered, r_cached, True
            else:
                render_error = (
                    (r_failure or {}).get("error") or (rendered or {}).get("error") or "rendered page is empty"
                )
        elif render_off and wants_render and self.settings.search_provider in PAGE_SOURCE_PROVIDERS:
            page = self.provider_fetch(self.settings.search_provider, url, offset, None)
            if page is not None and "content" in page:
                return page
        out = self._page_result(url, record, offset, cached, render_error)
        if v2 and "error" not in record and (problem := _page_problem(record)) is not None:
            error, hint = PAGE_PROBLEM_ERRORS[problem]
            out = {"url": url, "final_url": record["final_url"], "error": error, "error_class": problem, "hint": hint}
            if render_error:
                out["render_error"] = render_error
            out["cached"] = cached
        if auto_rendered and "error" not in out:
            out["auto_rendered"] = True
        if render_off and (asked_render or wants_render):
            out["note"] = RENDER_OFF_NOTE
        return out

    @staticmethod
    def _page_result(
        url: str, record: dict[str, Any], offset: int, cached: bool, render_error: str | None
    ) -> dict[str, Any]:
        if "error" in record:
            out = {"url": url, "final_url": record.get("final_url"), "error": record["error"], "cached": cached}
            if render_error:
                out["render_error"] = render_error
            return out
        text = record["text"]
        out = {
            "url": url,
            "final_url": record["final_url"],
            "title": record.get("title"),
            "offset": offset,
            "next_offset": offset + SOURCE_PAGE_CHARS if offset + SOURCE_PAGE_CHARS < len(text) else None,
            "total_chars": len(text),
            "content": text[offset : offset + SOURCE_PAGE_CHARS],
            "cached": cached,
        }
        if record.get("rendered"):
            out["rendered"] = True
        return out

    def provider_fetch(self, provider: str, url: str, offset: int, doc_id: str | None) -> dict[str, Any] | None:
        """fetch_page read from the search provider's own copy of ``url`` (``SOURCE_PAGE_CHARS`` from ``offset``,
        marked ``page_source``, and Rewind's ``as_of``), or ``None`` when it has none. A failure that may pass is an
        error result, never a live fetch; an exhausted quota raises ``RuntimeError``."""
        with call_deadline(self.settings.fetch_deadline_s):
            return self._read_provider_copy(provider, url, offset, doc_id)

    def _read_provider_copy(self, provider: str, url: str, offset: int, doc_id: str | None) -> dict[str, Any] | None:
        search = self.web_search
        if provider != search.provider or (provider != LINKUP_REWIND and not doc_id):
            return None
        if provider == LINKUP_REWIND:
            key, extra = f"{provider}|{search.as_of()}|{url}", {"as_of": search.as_of()}
        else:
            key, extra = f"{provider}|{doc_id}", {}
        record = self._cache.get("fetch", key)
        cached = record is not None
        if record is None:
            try:
                record = search.fetch_record(url, doc_id) or {"status": 404}
            except (RateLimited, DeadlineExceeded):
                return {"url": url, "error": "the page source is busy, try again in a moment", "error_class": "busy"}
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                return {"url": url, "error": f"fetch failed: {type(exc).__name__}: {exc}"[:300]}
            self._cache.put("fetch", key, record)
        if record.get("status") == 404:
            return None
        text = record["text"]
        return {
            "url": url,
            "final_url": record["final_url"],
            "title": record.get("title"),
            "offset": offset,
            "next_offset": offset + SOURCE_PAGE_CHARS if offset + SOURCE_PAGE_CHARS < len(text) else None,
            "total_chars": len(text),
            "content": text[offset : offset + SOURCE_PAGE_CHARS],
            "cached": cached,
            "page_source": provider,
            **extra,
        }

    def _cached_record(
        self, key: str, fetch: Callable[[], dict[str, Any]]
    ) -> tuple[dict[str, Any] | None, bool, dict[str, str] | None]:
        """(record, cached, failure) for one cache key, fetching on a miss; ``failure`` is the error result's
        ``error`` (and ``error_class``) when the fetch raised. Transient failures (5xx, 429) are not cached."""
        record = self._cache.get("fetch", key)
        if record is not None:
            return record, True, None
        try:
            record = fetch()
        except HostResolutionError as exc:
            if self.settings.tool_view == "v2":
                return (
                    None,
                    False,
                    {"error": f"cannot resolve host {exc.host} (DNS lookup failed)", "error_class": "dns"},
                )
            return None, False, {"error": f"refused: {exc}"}
        except UnsafeURLError as exc:
            return None, False, {"error": f"refused: {exc}"}
        except DeadlineExceeded:
            error = f"fetch timed out: no complete answer within {self.settings.fetch_deadline_s:g} s"
            return None, False, {"error": error, "error_class": "timeout"}
        except httpx.HTTPError as exc:
            return None, False, {"error": f"fetch failed: {type(exc).__name__}: {exc}"[:300]}
        if record.get("status", 200) < 500 and record.get("status") != 429:
            self._cache.put("fetch", key, record)
        return record, False, None

    def _fetch_record(self, url: str, render: bool) -> dict[str, Any]:
        """Download ``url`` (through Jina Reader when ``render``) and build its page record. With ``render`` the target
        is checked here, before Jina sees it, with the same rules as a direct fetch. Raises ``UnsafeURLError`` or
        ``httpx.HTTPError``."""
        if not render:
            final_url, response, body = self._fetcher.get(url)
            return page_record(
                final_url, response.status_code, content_type_of(response.headers), body, response.encoding
            )
        target = self._fetcher.check_url(url).url
        headers = {"Accept": "text/plain", "X-Return-Format": "markdown"}
        jina_key = env_str("JINA_API_KEY")
        if jina_key:
            headers["Authorization"] = f"Bearer {jina_key}"
        _, response, body = self._fetcher.get(
            JINA_READER_PREFIX + target, timeout=JINA_TIMEOUT_S, extra_headers=headers
        )
        record = page_record(target, response.status_code, "text/plain", body, response.encoding)
        if "text" in record:
            record["title"] = _jina_title(record["text"])
            record["rendered"] = True
        return record

    def _fetch_workday_job(self, api_url: str) -> dict[str, Any]:
        """A Workday posting read from its JSON endpoint, since its public page is a JavaScript shell. A 429 or 5xx
        that outlasts the retries comes back with status 429 or 502, which ``_cached_record`` never caches."""
        try:
            data = self._workday.request(api_url)
        except BoardNotFound:
            return {"final_url": api_url, "status": 404, "error": "HTTP 404"}
        except RateLimited as exc:
            return {"final_url": api_url, "status": 429, "error": f"HTTP 429: {exc}"}
        except WorkdayHTTPError as exc:
            return {"final_url": api_url, "status": 502, "error": str(exc)}
        except ValueError:
            # Usually a bot-wall page; a 5xx status keeps it out of the cache.
            return {"final_url": api_url, "status": 502, "error": "Workday job API returned non-JSON"}
        title, text = workday_job_text(data)
        return {"final_url": api_url, "status": 200, "title": title, "text": text}
