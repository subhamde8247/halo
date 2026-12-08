"""Job-board reads answered from gtm_bench's frozen board copies (``<oid>.json.gz`` from its
``taskgen/snapshot_boards.py``, or the published ``<record_id>.json.gz`` copy, which names the company
``company_name`` and ``company_domain``), ported from gtm_bench's ``frozen_boards``: ``search_job_board`` and board
``fetch_page`` calls a frozen board resolves get its jobs in the live tool's shape plus ``"frozen": true``, and every
other call falls through to the normal tool."""

import contextlib
import gzip
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from halo.environments.tasks.gtm_research import job_board_parsing as parsing
from halo.environments.tasks.gtm_research.job_board_parsing import (
    GENERIC_NAME_WORDS,
    JOB_BOARD_PAGE_SIZE,
    SLUG_RE,
    WORKDAY_PAGE_SIZE,
    BoardRef,
)
from halo.environments.tasks.gtm_research.job_board_search import MAX_COMPANY_CHARS, SLUG_BOARD_PROVIDERS
from halo.environments.tasks.gtm_research.tool_schemas import (
    DEFAULT_TOOL_VIEW,
    FETCH_PAGE,
    JOB_BOARD_PROVIDERS,
    SEARCH_JOB_BOARD,
    SOURCE_PAGE_CHARS,
    TOOL_VIEWS,
)

BoardKey = tuple[str, ...]

# Greenhouse serves EU boards on its own host; find_board_refs knows only the main one.
_GREENHOUSE_EU = re.compile(r"((?:job-)?boards)\.eu\.greenhouse\.io", re.IGNORECASE)
_GH_JOB_PATH = re.compile(r"/jobs/(\d+)")
_SR_JOB_ID = re.compile(r"^(\d+)")

# Files read at once when a directory is loaded.
LOAD_WORKERS = 32

NO_DESCRIPTION = "Description: not available. The frozen copy of this board holds no description for this posting."


def canonical_ats_url(url: str) -> str:
    """``url`` with Greenhouse's EU host written as the main host, so ``board_from_url`` reads it."""
    return _GREENHOUSE_EU.sub(r"\1.greenhouse.io", str(url or ""))


def board_key(ref: BoardRef) -> BoardKey:
    """One key per board: (provider, slug) for hosted boards, (workday, host, site) for Workday."""
    if ref.provider == "workday":
        return ("workday", (ref.host or "").lower(), (ref.site or "").lower())
    return (ref.provider, ref.slug.lower())


def name_key(name: str | None) -> str:
    """A company name compared the way ``name_matches`` compares board names."""
    tokens = parsing.name_tokens(str(name or ""))
    kept = [t for t in tokens if t not in GENERIC_NAME_WORDS]
    return "".join(kept or tokens)


def name_key_v2(name: str | None) -> str:
    """``name_key`` over ``name_tokens_v2``, the v2 tool view's reading of a name."""
    tokens = parsing.name_tokens_v2(str(name or ""))
    kept = [t for t in tokens if t not in GENERIC_NAME_WORDS]
    return "".join(kept or tokens)


def domain_key(domain: str | None) -> str:
    d = str(domain or "").strip().lower().rstrip("/")
    for prefix in ("www.", "careers.", "jobs."):
        if d.startswith(prefix) and d.count(".") > 1:
            d = d[len(prefix) :]
    return d


def _url_parts(url: str) -> tuple[str, list[str], dict[str, list[str]]]:
    parts = urlsplit(canonical_ats_url(url).strip())
    host = (parts.hostname or "").lower()
    segments = [s for s in parts.path.split("/") if s]
    return host, segments, parse_qs(parts.query)


def url_key(url: str) -> str:
    """Host and path, lower-cased, without a trailing slash, query or fragment; Greenhouse's gh_jid is kept."""
    host, segments, query = _url_parts(url)
    key = host + "/" + "/".join(s.lower() for s in segments)
    jid = (query.get("gh_jid") or [""])[0]
    return f"{key}?gh_jid={jid}" if jid else key


def job_id_in_url(ref: BoardRef, url: str) -> str | None:
    """The posting id a board URL names, or ``None`` when the URL is the board itself: Greenhouse ``/jobs/<id>`` or
    ``?gh_jid=<id>``, Lever and Ashby ``/<slug>/<id>``, SmartRecruiters ``/<company>/<digits>-<title>``, Workday
    ``/job/.../<title>_<id>``."""
    _host, segments, query = _url_parts(url)
    if ref.provider == "greenhouse":
        m = _GH_JOB_PATH.search("/" + "/".join(segments))
        if m:
            return m.group(1)
        jid = (query.get("gh_jid") or [""])[0]
        return jid or None
    if ref.provider == "workday":
        if "job" in [s.lower() for s in segments]:
            return segments[-1].lower()
        return None
    rest = segments[1:] if segments and segments[0].lower() == ref.slug.lower() else []
    rest = [s for s in rest if s.lower() not in ("application", "apply")]
    if not rest:
        return None
    if ref.provider == "smartrecruiters":
        m = _SR_JOB_ID.match(rest[0])
        return m.group(1) if m else None
    return rest[0].lower()


def _job_id_key(provider: str, job: dict[str, Any]) -> str:
    if provider == "workday":
        return str(job.get("url") or "").rstrip("/").split("/")[-1].lower()
    return str(job.get("id") or "").lower()


def _text(value: Any) -> str:
    return str(value).strip() if value else ""


@dataclass
class FrozenIndex:
    """Lookups from what an agent can pass to the board records of one frozen directory. Name and domain lookups skip
    records whose identity check said the board is another company's; a name or domain that points at two boards
    resolves to neither."""

    boards: dict[BoardKey, dict[str, Any]] = field(default_factory=dict)
    by_name: dict[str, set[BoardKey]] = field(default_factory=dict)
    # The same names under ``name_key_v2``, for the v2 tool view.
    by_name_v2: dict[str, set[BoardKey]] = field(default_factory=dict)
    by_domain: dict[str, set[BoardKey]] = field(default_factory=dict)
    by_slug: dict[str, set[BoardKey]] = field(default_factory=dict)
    jobs: dict[tuple[BoardKey, str], dict[str, Any]] = field(default_factory=dict)
    job_urls: dict[str, tuple[BoardKey, dict[str, Any]]] = field(default_factory=dict)

    @classmethod
    def from_records(cls, records: list[dict[str, Any]]) -> "FrozenIndex":
        idx = cls()
        for rec in sorted(records, key=record_order):
            board = rec.get("board") or {}
            if not board.get("provider") or not board.get("slug"):
                continue
            ref = BoardRef.from_dict(board)
            key = board_key(ref)
            if key in idx.boards:
                # Two companies sharing one board: the first record answers for it.
                first = idx.boards[key]
            else:
                idx.boards[key] = first = rec
                for job in rec.get("jobs") or []:
                    jid = _job_id_key(ref.provider, job)
                    if jid:
                        idx.jobs.setdefault((key, jid), job)
                    if job.get("url"):
                        idx.job_urls.setdefault(url_key(job["url"]), (key, job))
            trusted = (rec.get("identity") or {}).get("status") != "mismatch"
            names = [first.get("board_name")]
            if trusted:
                names.append(record_company_name(rec))
                d = domain_key(record_company_domain(rec))
                if d:
                    idx.by_domain.setdefault(d, set()).add(key)
            for n in names:
                k = name_key(n)
                if k:
                    idx.by_name.setdefault(k, set()).add(key)
                k2 = name_key_v2(n)
                if k2:
                    idx.by_name_v2.setdefault(k2, set()).add(key)
            slug = re.sub(r"[^a-z0-9]", "", ref.slug.lower())
            if slug:
                idx.by_slug.setdefault(slug, set()).add(key)
        return idx

    def _one(self, keys: set[BoardKey] | None, provider: str) -> BoardKey | None:
        found = {k for k in keys or set() if provider == "auto" or k[0] == provider}
        return next(iter(found)) if len(found) == 1 else None

    def resolve(
        self, company: str, company_slug: str = "", provider: str = "auto", tool_view: str = DEFAULT_TOOL_VIEW
    ) -> tuple[BoardKey, str, str] | None:
        """(board key, resolved_by, evidence) for ``search_job_board``'s arguments, or ``None`` when no frozen board
        matches; ``tool_view`` "v2" adds the lookups of ``_resolve_name_v2``."""
        if company_slug:
            providers = SLUG_BOARD_PROVIDERS if provider == "auto" else (provider,)
            for p in providers:
                key = (p, company_slug.lower())
                if key in self.boards:
                    return key, "company_slug", "slug given by the caller"
            return None
        ref = parsing.board_from_url(canonical_ats_url(company))
        if ref is not None:
            key = board_key(ref)
            if key in self.boards and provider in ("auto", ref.provider):
                return key, "board_url", "company is the board's URL"
            return None
        if "://" in company:
            hit = self.job_urls.get(url_key(company))
            if hit and provider in ("auto", hit[0][0]):
                return hit[0], "board_url", "company is a posting URL on this board"
        if tool_view == "v2":
            return self._resolve_name_v2(company, provider)
        name, domain = parsing.normalize_company(company)
        if domain:
            key = self._one(self.by_domain.get(domain_key(domain)), provider)
            if key:
                return key, "domain", f"the company's domain is {domain_key(domain)}"
            return None
        k = name_key(name)
        key = self._one(self.by_name.get(k), provider)
        if key:
            return key, "name", "the company name matches the board's company"
        key = self._one(self.by_slug.get(k), provider)
        if key:
            return key, "name", "the company name spells the board's slug"
        return None

    def _resolve_name_v2(self, company: str, provider: str) -> tuple[BoardKey, str, str] | None:
        """The v2 view's name and domain lookups: the domain (also one in a parenthetical), then its first label as a
        board slug or company name, then the name by ``name_key_v2``, by ``name_key`` and as a board slug. Each lookup
        must point at a single board."""
        name, domain = parsing.normalize_company_v2(company)
        if domain:
            d = domain_key(domain)
            key = self._one(self.by_domain.get(d), provider)
            if key:
                return key, "domain", f"the company's domain is {d}"
            stem = d.split(".")[0]
            for s in dict.fromkeys([stem, stem.replace("-", "")]):
                key = self._one(self.by_slug.get(s), provider)
                if key:
                    return key, "domain", f"the domain's name {stem} spells the board's slug"
            key = self._one(self.by_name_v2.get(name_key_v2(stem)), provider) if len(stem) >= 4 else None
            if key:
                return key, "domain", f"the domain's name {stem} matches the board's company"
            if name == domain.split(".")[0]:
                # A bare domain such as "Safran.AI" may also be the company's name.
                if "/" in company:
                    return None
                k = name_key_v2(company)
                key = self._one(self.by_name_v2.get(k), provider) or self._one(self.by_slug.get(k), provider)
                if key:
                    return key, "name", "the company name matches the board's company"
                return None
        for k, table, evidence in (
            (name_key_v2(name), self.by_name_v2, "the company name matches the board's company"),
            (name_key(name), self.by_name, "the company name matches the board's company"),
            (name_key_v2(name), self.by_slug, "the company name spells the board's slug"),
            (name_key(name), self.by_slug, "the company name spells the board's slug"),
        ):
            key = self._one(table.get(k), provider) if k else None
            if key:
                return key, "name", evidence
        return None

    def lookup_url(self, url: str) -> tuple[BoardKey, dict[str, Any] | None, bool] | None:
        """(board key, job or ``None``, is a posting URL) for a URL on a frozen board, or ``None``."""
        hit = self.job_urls.get(url_key(url))
        if hit:
            return hit[0], hit[1], True
        ref = parsing.board_from_url(canonical_ats_url(url))
        if ref is None:
            return None
        key = board_key(ref)
        if key not in self.boards:
            return None
        jid = job_id_in_url(ref, url)
        if jid is None:
            return key, None, False
        return key, self.jobs.get((key, jid.lower())), True


def record_company_name(rec: dict[str, Any]) -> Any:
    """The company's name in either schema: gtm_bench's ``sumble_name`` or the published ``company_name``."""
    return rec["company_name"] if "company_name" in rec else rec.get("sumble_name")


def record_company_domain(rec: dict[str, Any]) -> Any:
    """The company's domain in either schema: gtm_bench's ``sumble_domain`` or the published ``company_domain``."""
    return rec["company_domain"] if "company_domain" in rec else rec.get("sumble_domain")


def record_order(rec: dict[str, Any]) -> str:
    """The order records are indexed in, which decides the record that answers for a board two companies share: the
    published ``index_order`` rank, else gtm_bench's ``oid`` as text, as gtm_bench's ``record_order`` reads them."""
    if "index_order" in rec:
        return f"{int(rec['index_order']):08d}"
    return str(rec.get("oid"))


def _read_record(path: Path) -> dict[str, Any]:
    return json.loads(gzip.decompress(path.read_bytes()))


def load_records(directory: str | Path, workers: int = LOAD_WORKERS) -> list[dict[str, Any]]:
    """Every record of ``directory`` in file-name order, read ``workers`` files at a time: on a network mount each
    read waits on its own round trip."""
    paths = sorted(Path(directory).glob("*.json.gz"))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(_read_record, paths))


def snapshot_day(rec: dict[str, Any]) -> date:
    return date.fromisoformat(str(rec.get("snapshot_date"))[:10])


def _workday_posted(job: dict[str, Any], today: date) -> tuple[date | None, bool]:
    posted_on = job.get("posted_on")
    if posted_on and "+" in str(posted_on):
        return parsing.parse_posted_on(posted_on, today)
    posted = parsing.iso_date(job.get("published"))
    if posted is not None:
        return posted, True
    return parsing.parse_posted_on(posted_on, today)


def description_coverage(jobs: list[dict[str, Any]]) -> int:
    return sum(1 for j in jobs if _text(j.get("text")))


def search_board(
    rec: dict[str, Any],
    keyword: str | None,
    location: str | None,
    cutoff: date | None,
    page: int,
) -> dict[str, Any]:
    """The body ``search_job_board`` returns for one frozen board, in the live tool's shape for its provider."""
    provider = rec["provider"]
    jobs = list(rec.get("jobs") or [])
    workday = provider == "workday"
    size = WORKDAY_PAGE_SIZE if workday else JOB_BOARD_PAGE_SIZE
    total_jobs = int(rec.get("total") or len(jobs))
    today = snapshot_day(rec)
    described = description_coverage(jobs)
    if described == len(jobs):
        matched_on = "title, team, department and full description"
    elif described == 0:
        matched_on = "title, team and department only: this frozen copy holds no descriptions for this board"
    else:
        matched_on = (
            f"title, team and department, and the description for the {described} of {len(jobs)} posts whose "
            "description this frozen copy holds"
        )
    pattern = parsing.keyword_pattern(keyword) if keyword else None
    loc = location.lower() if location else None
    notes: list[str] = []
    matches: list[tuple[dict[str, Any], re.Match[str] | None]] = []
    undated = uncertain = 0
    for job in jobs:
        if loc and loc not in (job.get("location") or "").lower():
            continue
        if cutoff is not None:
            if workday:
                posted, exact = _workday_posted(job, today)
                verdict = parsing.date_verdict(posted, exact, cutoff)
                if verdict == "drop":
                    continue
                uncertain += verdict == "unknown"
            else:
                posted = parsing.iso_date(job.get("published"))
                if posted is None:
                    undated += 1
                elif posted < cutoff:
                    continue
        hit = None
        if pattern is not None:
            text = _text(job.get("text"))
            haystack = " ".join(x for x in (job.get("title"), job.get("team"), job.get("department")) if x)
            hit = pattern.search(text)
            if hit is None and not pattern.search(haystack):
                continue
        matches.append((job, hit))
    matched = len(matches)
    if rec.get("truncated") or len(jobs) < total_jobs:
        notes.append(
            f"the frozen copy holds {len(jobs)} of the board's {total_jobs} postings; filters and breakdowns cover those"
        )
    if undated:
        notes.append(f"{undated} matches carry no posting date and were kept")
    if uncertain:
        notes.append(
            f"{uncertain} kept matches have uncertain dates because Workday gives only relative dates such as "
            "'Posted 30+ Days Ago'; matched is an upper bound"
        )
    start = (page - 1) * size
    page_items = matches[start : start + size]
    note = parsing.page_note(start, len(page_items), matched)
    if note:
        notes.append(note)
    matched_jobs = [j for j, _ in matches]

    def item(job: dict[str, Any], hit: re.Match[str] | None) -> dict[str, Any]:
        out = {
            "title": job.get("title"),
            "team": job.get("team"),
            "department": job.get("department"),
            "location": job.get("location"),
            "published": job.get("published"),
        }
        if workday:
            out["posted_on"] = job.get("posted_on")
        else:
            out["updated"] = job.get("updated")
        out["url"] = job.get("url")
        out["snippet"] = parsing.job_snippet(_text(job.get("text")), hit)
        return out

    return {
        "keyword_matched_on": matched_on if keyword else None,
        "total_jobs": total_jobs,
        "matched": matched,
        "by_team": parsing.breakdown(matched_jobs, "team"),
        "by_department": parsing.breakdown(matched_jobs, "department"),
        "page": page,
        "page_size": size,
        "next_page": page + 1 if start + size < len(matches) else None,
        "jobs": [item(j, h) for j, h in page_items],
        "note": "; ".join(notes) or None,
        "cached": False,
    }


def frozen_search(
    index: FrozenIndex, args: dict[str, Any], tool_view: str = DEFAULT_TOOL_VIEW
) -> dict[str, Any] | None:
    """``search_job_board``'s result from the frozen boards, or ``None`` to let the normal tool answer. Arguments the
    live tool would refuse fall through, so its own error answers them; ``tool_view`` picks how names resolve."""
    company = " ".join(str(args.get("company") or "").split())
    slug = str(args.get("company_slug") or "").strip()
    provider = str(args.get("provider") or "auto").strip().lower()
    if len(company) > MAX_COMPANY_CHARS or not (company or slug):
        return None
    if slug and not SLUG_RE.match(slug):
        return None
    if provider != "auto" and provider not in JOB_BOARD_PROVIDERS:
        return None
    if slug and provider == "workday":
        return None
    found = index.resolve(company, slug, provider, tool_view)
    if found is None:
        return None
    key, resolved_by, evidence = found
    rec = index.boards[key]
    head: dict[str, Any] = {"company": company or None, "company_slug": slug or None}
    try:
        page = max(1, int(args.get("page") or 1))
    except (TypeError, ValueError):
        page = 1
    try:
        cutoff = parsing.parse_posted_after(args.get("posted_after"), snapshot_day(rec))
    except ValueError as exc:
        return {**head, "error": str(exc), "frozen": True}
    keyword = args.get("keyword")
    keyword = keyword.strip() if isinstance(keyword, str) and keyword.strip() else None
    location = args.get("location")
    location = location.strip() if isinstance(location, str) and location.strip() else None
    ref = BoardRef.from_dict(rec["board"])
    return {
        **head,
        "provider": ref.provider,
        "board": ref.to_dict(),
        "resolved_by": resolved_by,
        "match_evidence": f"{evidence}; frozen copy of the board made on {rec.get('snapshot_date')}",
        "keyword": keyword,
        "location": location,
        "posted_after": cutoff.isoformat() if cutoff else None,
        **search_board(rec, keyword, location, cutoff, page),
        "frozen": True,
        "snapshot_date": rec.get("snapshot_date"),
    }


def posting_text(job: dict[str, Any]) -> str:
    lines = [f"Title: {_text(job.get('title'))}"]
    for label, k in (
        ("Location", "location"),
        ("Department", "department"),
        ("Team", "team"),
        ("Posted", "published"),
        ("Posted (board text)", "posted_on"),
    ):
        if _text(job.get(k)):
            lines.append(f"{label}: {_text(job.get(k))}")
    desc = _text(job.get("text"))
    lines.append("")
    lines.append(f"Description: {desc}" if desc else NO_DESCRIPTION)
    return "\n".join(lines)


def listing_text(rec: dict[str, Any]) -> str:
    jobs = rec.get("jobs") or []
    ref = BoardRef.from_dict(rec["board"])
    total = int(rec.get("total") or len(jobs))
    head = (
        f"{rec.get('board_name') or ref.slug} jobs ({ref.provider} board {ref.url}), frozen copy made on "
        f"{rec.get('snapshot_date')}: {len(jobs)} open postings"
    )
    if len(jobs) < total:
        head += f" of the board's {total}"
    lines = [head + ".", ""]
    for j in jobs:
        unit = " / ".join(x for x in (_text(j.get("department")), _text(j.get("team"))) if x)
        fields = [_text(j.get("title")), _text(j.get("location")), unit, _text(j.get("published"))[:10]]
        lines.append("- " + " | ".join(f for f in fields if f) + f" | {_text(j.get('url'))}")
    return "\n".join(lines)


def frozen_fetch(index: FrozenIndex, args: dict[str, Any]) -> dict[str, Any] | None:
    """``fetch_page``'s result for a posting or board URL of a frozen board, or ``None`` to let the normal tool answer.
    A posting URL the frozen copy does not hold gets an error rather than the live page: the post was not open on the
    snapshot date."""
    url = str(args.get("url") or "").strip()
    if not url:
        return None
    found = index.lookup_url(url)
    if found is None:
        return None
    key, job, is_posting = found
    rec = index.boards[key]
    snap = rec.get("snapshot_date")
    if is_posting and job is None:
        return {
            "url": url,
            "error": f"this posting is not in the frozen copy of the board made on {snap}",
            "cached": False,
            "frozen": True,
            "snapshot_date": snap,
        }
    try:
        offset = max(0, int(args.get("offset") or 0))
    except (TypeError, ValueError):
        offset = 0
    if job is not None:
        text = posting_text(job)
        title = _text(job.get("title")) or None
        final_url = job.get("url") or url
    else:
        text = listing_text(rec)
        title = f"{rec.get('board_name') or key[1]} jobs"
        final_url = BoardRef.from_dict(rec["board"]).url
    chunk = text[offset : offset + SOURCE_PAGE_CHARS]
    next_offset = offset + SOURCE_PAGE_CHARS if offset + SOURCE_PAGE_CHARS < len(text) else None
    return {
        "url": url,
        "final_url": final_url,
        "title": title,
        "offset": offset,
        "next_offset": next_offset,
        "total_chars": len(text),
        "content": chunk,
        "cached": False,
        "frozen": True,
        "snapshot_date": snap,
    }


def is_frozen_answer(result: dict[str, Any]) -> bool:
    return result.get("frozen") is True


class FrozenBoards:
    """(name, args) -> a frozen result, or ``None`` when the normal tool should answer. Loads the directory on first
    use (or from ``preload``), so constructing it reads nothing; only search_job_board and fetch_page wait for the load,
    and web_search never touches it."""

    def __init__(
        self,
        directory: str | Path | None = None,
        index: FrozenIndex | None = None,
        tool_view: str = DEFAULT_TOOL_VIEW,
    ):
        if directory is None and index is None:
            raise ValueError("FrozenBoards needs a directory or an index")
        if tool_view not in TOOL_VIEWS:
            raise ValueError(f"tool_view must be one of {TOOL_VIEWS}, got {tool_view!r}")
        self.directory = Path(directory) if directory is not None else None
        self.tool_view = tool_view
        self._index = index
        self._lock = threading.Lock()
        self._preloading = False

    def preload(self) -> None:
        """Start loading the index on a background thread, once; a load error waits for the first reader to raise
        it."""
        with self._lock:
            if self._index is not None or self._preloading:
                return
            self._preloading = True
        threading.Thread(target=self._load_quietly, name="gtm-frozen-boards-load", daemon=True).start()

    def _load_quietly(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            _ = self.index

    @property
    def index(self) -> FrozenIndex:
        with self._lock:
            if self._index is None:
                assert self.directory is not None
                if not self.directory.is_dir():
                    raise ValueError(f"frozen boards directory {self.directory} does not exist")
                self._index = FrozenIndex.from_records(load_records(self.directory))
            return self._index

    def __call__(self, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(args, dict):
            return None
        if name == SEARCH_JOB_BOARD:
            return frozen_search(self.index, args, self.tool_view)
        if name == FETCH_PAGE:
            return frozen_fetch(self.index, args)
        return None
