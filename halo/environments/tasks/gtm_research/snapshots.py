"""Record and replay of research-tool results, keyed exactly as gtm_bench's ``snapshot`` module keys them, so a
snapshot either side records replays on the other: one JSON file per call at ``<root>/<tool>/<sha[:2]>/<sha>.json``.
Standard library only."""

import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import urlsplit, urlunsplit

from halo.environments.tasks.gtm_research.tool_schemas import (
    FETCH_PAGE,
    MAX_SEARCH_RESULTS,
    SEARCH_JOB_BOARD,
    TOOL_NAMES,
    TOOL_PARAMETERS,
    WEB_SEARCH,
)

ToolMode = Literal["live", "record", "replay", "replay-or-live"]
TOOL_MODES: tuple[str, ...] = get_args(ToolMode)
# A replay that finds no recording answers with an error that starts with this, as gtm_bench's does.
SNAPSHOT_MISS_PREFIX = "not in snapshot"
# A tool's version is part of its key: gtm_bench bumps it when a result's shape or matching changes.
TOOL_VERSIONS = {WEB_SEARCH: 1, FETCH_PAGE: 1, SEARCH_JOB_BOARD: 3}
# Search backends named in a web_search key. Older gtm_bench backends stay untagged so their snapshots still replay.
TAGGED_SEARCH_PROVIDERS = ("firecrawl", "tavily", "linkup", "linkup_pause", "linkup_rewind")
# Backends with page copies fetch_page reads (``EpisodePages``); Pause reads by doc_id, Rewind by URL.
PAGE_SOURCE_PROVIDERS = ("linkup_pause", "linkup_rewind")
_READS_BY_URL = "linkup_rewind"

# Errors that say "try again later", not "this page or query has no answer": never recorded.
_TRANSIENT = re.compile(
    r"HTTP (?:429|5\d\d)\b|fetch failed|search failed|timed? ?out|Timeout|rate.?limit|RateLimited"
    r"|ConnectError|RemoteProtocolError|ReadError|time budget|ran out of time|not run:",
    re.IGNORECASE,
)

ToolCaller = Callable[[str, dict[str, Any]], dict[str, Any]]
# Answers a call ahead of every mode, or returns None to pass it on (``frozen_boards.FrozenBoards``).
FrozenCaller = Callable[[str, dict[str, Any]], dict[str, Any] | None]
# Reads (provider, url as search returned it, offset, doc_id) from the provider's copy; None when it has none.
ProviderFetch = Callable[[str, str, int, str | None], dict[str, Any] | None]


def normalize_url(url: str) -> str:
    """Lower-case scheme and host, drop a default port and the fragment, ``/`` for an empty path; path and query keep
    their case and order, since a server may tell them apart."""
    raw = str(url or "").strip()
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return raw
    if not parts.scheme or not host:
        return raw
    scheme = parts.scheme.lower()
    if ":" in host:
        host = f"[{host}]"
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        host = f"{host}:{port}"
    return urlunsplit((scheme, host, parts.path or "/", parts.query, ""))


def _text(value: Any) -> str:
    return " ".join(str(value).split()).lower()


def _int(value: Any, default: int) -> Any:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def _bool(value: Any) -> bool:
    return value is True or str(value).strip().lower() == "true"


def canonical_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments that decide a tool's result, in one spelling: schema arguments only, defaults filled in, queries,
    names, keywords and locations trimmed and lower-cased, URLs normalized but keeping their path and query."""
    allowed = set(TOOL_PARAMETERS[name]["properties"]) if name in TOOL_PARAMETERS else set()
    a = {k: v for k, v in args.items() if k in allowed and v is not None and v != ""}
    if name == WEB_SEARCH:
        n = _int(a.get("max_results"), MAX_SEARCH_RESULTS)
        if isinstance(n, int):
            n = max(1, min(MAX_SEARCH_RESULTS, n))
        return {"query": _text(a.get("query", "")), "max_results": n}
    if name == FETCH_PAGE:
        offset = _int(a.get("offset"), 0)
        return {
            "url": normalize_url(a.get("url", "")),
            "offset": max(0, offset) if isinstance(offset, int) else offset,
            "render": _bool(a.get("render", False)),
        }
    if name == SEARCH_JOB_BOARD:
        page = _int(a.get("page"), 1)
        out: dict[str, Any] = {
            "provider": _text(a.get("provider") or "auto"),
            "page": max(1, page) if isinstance(page, int) else page,
        }
        for k in ("company", "company_slug", "keyword", "location", "posted_after"):
            if k in a and _text(a[k]):
                out[k] = _text(a[k])
        return out
    return {k: a[k] for k in sorted(a)}


def snapshot_key(
    name: str,
    args: dict[str, Any],
    search_provider: str,
    search_tags: dict[str, str] | None = None,
    page_source: str | None = None,
) -> str:
    """Stable JSON of the tool, its version and its canonical arguments, as gtm_bench's ``snapshot_key`` writes it. A
    web_search key also names its backend when that backend is in :data:`TAGGED_SEARCH_PROVIDERS`, with
    ``search_tags``, the settings that change its results (Pause's ``search_profile``, Rewind's ``as_of``). A fetch_page
    read from a backend's own copy names it in ``page_source`` (with Rewind's ``as_of``), so it never shares a key with
    the live page."""
    key: dict[str, Any] = {"tool": name, "v": TOOL_VERSIONS.get(name, 1), "args": canonical_args(name, args)}
    tags = search_tags or {}
    if name == WEB_SEARCH and search_provider in TAGGED_SEARCH_PROVIDERS:
        key["search_provider"] = search_provider
        key.update(tags)
    if name == FETCH_PAGE and page_source:
        key["page_source"] = page_source
        key.update({k: v for k, v in tags.items() if k != "search_profile"})
    return json.dumps(key, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def is_freezable(result: dict[str, Any]) -> bool:
    """False for a result that only says "try later" (429, 5xx, a timeout, a provider failure), so a later recording
    run can fill it."""
    return "error" not in result or not _TRANSIENT.search(json.dumps(result, ensure_ascii=False))


def miss_result(name: str, args: dict[str, Any]) -> dict[str, Any]:
    canon = canonical_args(name, args)
    if name == FETCH_PAGE:
        what = f"the page {canon['url']} (offset {canon['offset']}, render {str(canon['render']).lower()})"
    elif name == WEB_SEARCH:
        what = f"the search query '{canon['query']}'"
    else:
        what = f"this {name} query"
    return {"error": f"{SNAPSHOT_MISS_PREFIX}: {what} was not recorded"}


def is_snapshot_miss(result: dict[str, Any]) -> bool:
    return str(result.get("error") or "").startswith(SNAPSHOT_MISS_PREFIX)


class SnapshotStore:
    """One JSON file per key under ``root``; writes go through a unique temporary name and a rename, so processes
    recording the same snapshot never leave half a file."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, name: str, key: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self.root / name / digest[:2] / f"{digest}.json"

    def get(self, name: str, key: str) -> dict[str, Any] | None:
        try:
            entry = json.loads(self.path(name, key).read_text())
        except (OSError, ValueError):
            return None
        return entry if isinstance(entry, dict) and entry.get("key") == key else None

    def put(self, name: str, args: dict[str, Any], key: str, result: dict[str, Any], source: str) -> None:
        path = self.path(name, key)
        entry = {
            "key": key,
            "tool": name,
            "args": canonical_args(name, args),
            "raw_args": args,
            "result": result,
            "recorded_at": time.time(),
            "source": source,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False))
        os.replace(tmp, path)


class EpisodePages:
    """The pages one episode's Pause or Rewind searches returned, so its fetch_page reads the same frozen index, as
    gtm_bench's ``EpisodePages`` does. ``learn`` notes each search result's URLs (with Pause's ``doc_id``) and returns
    the result without the ``doc_id`` values, which the model never reads; with ``route_fetch`` off it only takes them
    off."""

    def __init__(self, provider: str, route_fetch: bool = True):
        self.provider = provider
        self.route_fetch = route_fetch
        # normalized URL -> (the URL as search returned it, its doc_id)
        self._pages: dict[str, tuple[str, str | None]] = {}
        self._lock = threading.Lock()

    def learn(self, result: dict[str, Any]) -> dict[str, Any]:
        rows = result.get("results")
        if not isinstance(rows, list):
            return result
        with self._lock:
            for row in rows:
                if isinstance(row, dict) and row.get("url"):
                    key = normalize_url(row["url"])
                    known = self._pages.get(key)
                    self._pages[key] = (str(row["url"]), row.get("doc_id") or (known[1] if known else None))
        cleaned = [{k: v for k, v in r.items() if k != "doc_id"} if isinstance(r, dict) else r for r in rows]
        return {**result, "results": cleaned}

    def lookup(self, url: str) -> tuple[str, str | None] | None:
        """(the URL as search returned it, its doc_id) when fetch_page should read ``url`` from the provider; Rewind
        fetches only that exact spelling, and Pause only a URL that came with a doc_id."""
        if not self.route_fetch:
            return None
        with self._lock:
            page = self._pages.get(normalize_url(url))
        if page is None:
            return None
        return page if self.provider == _READS_BY_URL or page[1] else None


class RecordedTools:
    """A tool caller that serves, records or bypasses a :class:`SnapshotStore` by ``mode``; thread-safe, counting hits,
    misses, recordings and frozen answers in ``counts``. ``replay`` never calls ``live``. A result ``frozen`` returns
    answers first in every mode and is never recorded, as in gtm_bench's ``ToolSnapshot``."""

    def __init__(
        self,
        mode: ToolMode,
        store: SnapshotStore | None,
        live: ToolCaller,
        search_provider: str,
        source: str = "halo",
        frozen: FrozenCaller | None = None,
        search_tags: Callable[[], dict[str, str]] = dict,
        provider_fetch: ProviderFetch | None = None,
    ):
        """``search_tags`` gives the backend's result-changing settings for the current call (Rewind's day can be the
        row's own); ``provider_fetch`` reads a page from the backend's copy (see ``__call__``)."""
        if mode not in TOOL_MODES:
            raise ValueError(f"tool_mode must be one of {', '.join(TOOL_MODES)}, got {mode!r}")
        if mode != "live" and store is None:
            raise ValueError(f"tool_mode {mode} needs a snapshot (snapshot_dir or snapshot_repo)")
        self.mode = mode
        self.store = store
        self.live = live
        self.search_provider = search_provider
        self.source = source
        self.frozen = frozen
        self.search_tags = search_tags
        self.provider_fetch = provider_fetch
        self.counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def __call__(self, name: str, args: dict[str, Any], pages: EpisodePages | None = None) -> dict[str, Any]:
        """One tool call. With ``pages``, a fetch_page of a URL the episode's Pause or Rewind search returned reads the
        backend's copy, recorded and replayed under its own key, and falls back to the usual path when the backend has
        none; frozen job boards still answer first. web_search results go through ``pages.learn``."""
        if self.frozen is not None:
            answer = self.frozen(name, args)
            if answer is not None:
                self._count("frozen")
                return answer
        if pages is not None and name == FETCH_PAGE and self.provider_fetch is not None:
            page = pages.lookup(str(args.get("url") or ""))
            if page is not None:
                answer = self._from_page_source(args, pages.provider, *page)
                if answer is not None:
                    return answer
        result = self._call(name, args)
        return pages.learn(result) if pages is not None and name == WEB_SEARCH else result

    def _from_page_source(
        self, args: dict[str, Any], provider: str, source_url: str, doc_id: str | None
    ) -> dict[str, Any] | None:
        """A fetch_page from ``provider``'s copy, or ``None`` when it has none (recorded as ``no_copy``) or a replay
        has no entry."""
        records = self.mode != "live" and self.store is not None
        key = snapshot_key(FETCH_PAGE, args, self.search_provider, self.search_tags(), page_source=provider)
        if records and self.mode in ("replay", "replay-or-live"):
            entry = self.store.get(FETCH_PAGE, key)
            if entry is not None:
                self._count("page_source_hits")
                return None if entry["result"].get("no_copy") else entry["result"]
            if self.mode == "replay":
                return None
        fetch = self.provider_fetch
        if fetch is None:
            return None
        offset = canonical_args(FETCH_PAGE, args)["offset"]
        result = fetch(provider, source_url, offset if isinstance(offset, int) else 0, doc_id)
        stored = {"no_copy": True} if result is None else result
        if records and is_freezable(stored):
            self.store.put(FETCH_PAGE, args, key, stored, self.source)
            self._count("page_source_recorded")
        self._count("page_source_no_copy" if result is None else "page_source_answers")
        return result

    def _call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.mode == "live" or self.store is None or name not in TOOL_NAMES:
            return self.live(name, args)
        key = snapshot_key(name, args, self.search_provider, self.search_tags())
        if self.mode in ("replay", "replay-or-live"):
            entry = self.store.get(name, key)
            if entry is not None:
                self._count("hits")
                return entry["result"]
            self._count("misses")
            if self.mode == "replay":
                return miss_result(name, args)
        result = self.live(name, args)
        if is_freezable(result):
            self.store.put(name, args, key, result, self.source)
            self._count("recorded")
        else:
            self._count("not_recorded_transient")
        return result

    def _count(self, what: str) -> None:
        with self._lock:
            self.counts[what] += 1
