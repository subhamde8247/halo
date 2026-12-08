"""The search_job_board tool, as gtm_bench runs it: the Workday API client (curl, paced across processes, with
backoff on 429, 5xx and Cloudflare challenges), downloads of Greenhouse, Lever, Ashby and SmartRecruiters boards,
finding a company's board (careers-page links, slug probes, then a web search for ATS links), and searching one."""

import json
import random
import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from halo.environments.tasks.gtm_research import job_board_parsing as boards
from halo.environments.tasks.gtm_research.disk_cache import DiskCache
from halo.environments.tasks.gtm_research.job_board_parsing import (
    JOB_BOARD_PAGE_SIZE,
    WORKDAY_PAGE_SIZE,
    WORKDAY_TOTAL_CAP,
    BoardRef,
)
from halo.environments.tasks.gtm_research.request_pacing import Deadline, RateLimited, WorkdayPacer, get_call_deadline
from halo.environments.tasks.gtm_research.safe_fetch import (
    MAX_JSON_BYTES,
    CurlResponse,
    SafeFetcher,
    UnsafeURLError,
)
from halo.environments.tasks.gtm_research.tool_schemas import DEFAULT_TOOL_VIEW, JOB_BOARD_PROVIDERS, TOOL_VIEWS

# Providers whose board is found by slug; Workday boards are found by URL.
SLUG_BOARD_PROVIDERS = tuple(p for p in JOB_BOARD_PROVIDERS if p != "workday")
# SmartRecruiters pages its list 100 at a time and some boards hold thousands.
SMARTRECRUITERS_MAX_PAGES = 10
MAX_COMPANY_CHARS = 200
# Cache namespaces, named as gtm_bench names them so either side reads the other's entries.
BOARD_CACHE = "job_board_v2"
RESOLUTION_CACHE = "board_resolution_v2"
# Resolutions under the v2 tool view, which reads names and guesses boards differently, so v1 misses do not hide them.
RESOLUTION_CACHE_V2 = "board_resolution_v3"
WORKDAY_CACHE = "workday_v1"
# Wall-clock budget for finding a board, so one call cannot eat an episode.
RESOLVE_BUDGET_S = 60.0
PROBE_TIMEOUT_S = 20.0
CAREERS_TIMEOUT_S = 10.0
WORKDAY_RETRIES = 3
WORKDAY_BACKOFF_S = 2.0
# Waits before each retry after Cloudflare's browser challenge: bursts from concurrent episodes set it off and single
# requests pass, so waiting helps.
WORKDAY_CHALLENGE_DELAYS_S = (8.0, 20.0, 45.0)
# Each challenge delay varies by up to this fraction either way, so processes challenged together do not all return
# together.
WORKDAY_CHALLENGE_JITTER = 0.2
# Time kept back for the request itself after a wait; a retry that leaves less than this before the deadline is not
# made.
WORKDAY_MIN_REQUEST_S = 5.0
# Pages of 20 read to apply posted_after on Workday, which cannot filter by date.
WORKDAY_DATE_SCAN_PAGES = 25
# Host searched for each provider's boards; slug probes already cover the other four when the slug spells the name,
# so "auto" searches Workday.
ATS_SEARCH_HOSTS = {
    "workday": "myworkdayjobs.com",
    "greenhouse": "greenhouse.io",
    "lever": "jobs.lever.co",
    "ashby": "jobs.ashbyhq.com",
    "smartrecruiters": "jobs.smartrecruiters.com",
}


class BoardNotFound(Exception):
    """The provider has no board or career site under that name."""


class WorkdayHTTPError(httpx.HTTPError):
    """Workday answered with an HTTP error that is neither a missing site nor a rate limit."""


CurlSend = Callable[[str, Any, float], CurlResponse]
WebSearchCall = Callable[[str], dict[str, Any]]


def workday_outcome(status: int, headers: dict[str, str]) -> str:
    """What to do with one Workday answer, from its status and headers alone: "ok", "retry", "challenge",
    "not_found", "redirect" or "error"."""
    if status == 429 and headers.get("cf-mitigated") == "challenge":
        # Cloudflare asks for a browser check; only a long wait helps.
        return "challenge"
    if status == 429 or status >= 500:
        return "retry"
    if status in (400, 404, 410, 422):
        return "not_found"
    if 300 <= status < 400:
        return "redirect"
    if status >= 400:
        return "error"
    return "ok"


def _workday_retry_delay(attempt: int, headers: dict[str, str]) -> float:
    retry_after = headers.get("retry-after", "")
    if retry_after.isdigit():
        return min(float(retry_after), 15.0)
    return WORKDAY_BACKOFF_S * 2**attempt


def parse_workday_json(body: bytes) -> dict[str, Any]:
    """A Workday JSON answer as a dict. Raises ``ValueError`` on anything else, such as an HTML bot page."""
    if len(body) > MAX_JSON_BYTES:
        raise ValueError(f"Workday answer larger than {MAX_JSON_BYTES // 1_000_000} MB")
    data = json.loads(body.decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise ValueError("Workday returned an unexpected JSON shape")
    return data


class WorkdayClient:
    """Workday API calls through curl, whose fingerprint Workday's bot wall answers where httpx's is challenged.
    ``send`` replaces the curl call; ``budget_s`` is a call's wall-clock budget when it brings no deadline."""

    def __init__(
        self,
        fetcher: SafeFetcher,
        pacer: WorkdayPacer,
        budget_s: float,
        send: CurlSend | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._send = send or fetcher.curl_request
        self._pacer = pacer
        self.budget_s = budget_s
        self._sleep = sleep

    def request(self, url: str, json_body: Any = None, deadline: Deadline | None = None) -> dict[str, Any]:
        """One Workday API call, paced across processes, with backoff on 429 and 5xx; returns the JSON object. A
        Cloudflare challenge is retried after each of ``WORKDAY_CHALLENGE_DELAYS_S`` while ``deadline`` leaves room,
        and the pacer marks the host as cooling so other processes wait too; without ``deadline`` the tool call's
        bound deadline applies. Raises ``BoardNotFound``, ``RateLimited``, ``UnsafeURLError``, ``CurlError``,
        ``WorkdayHTTPError`` or ``ValueError``."""
        deadline = deadline or get_call_deadline() or Deadline.after(self.budget_s)
        rng = random.Random()
        host = urlsplit(url).hostname or url
        retries = 0
        challenges = 0
        while True:
            self._pacer.acquire(host, deadline.remaining() - WORKDAY_MIN_REQUEST_S)
            timeout = min(PROBE_TIMEOUT_S, max(WORKDAY_MIN_REQUEST_S, deadline.remaining()))
            response = self._send(url, json_body, timeout)
            outcome = workday_outcome(response.status, response.headers)
            if outcome == "challenge":
                message = f"Workday's Cloudflare front answered HTTP {response.status} with a browser challenge"
                if challenges == len(WORKDAY_CHALLENGE_DELAYS_S):
                    raise RateLimited(f"{message}; gave up after {challenges} retries")
                delay = WORKDAY_CHALLENGE_DELAYS_S[challenges] * (
                    1 + WORKDAY_CHALLENGE_JITTER * rng.uniform(-1.0, 1.0)
                )
                if delay + WORKDAY_MIN_REQUEST_S > deadline.remaining():
                    raise RateLimited(
                        f"{message}; gave up after {challenges} retries, since waiting {delay:.0f}s more would pass "
                        "this call's time budget"
                    )
                challenges += 1
                # The next acquire waits out the marker, as every other process does.
                self._pacer.cool(host, delay)
                continue
            if outcome == "retry":
                retries += 1
                if retries == WORKDAY_RETRIES:
                    raise RateLimited(f"Workday answered HTTP {response.status}")
                delay = _workday_retry_delay(retries - 1, response.headers)
                if delay + WORKDAY_MIN_REQUEST_S > deadline.remaining():
                    raise RateLimited(f"Workday answered HTTP {response.status}")
                self._sleep(delay)
                continue
            if outcome == "not_found":
                raise BoardNotFound(url)
            if outcome in ("redirect", "error"):
                raise WorkdayHTTPError(f"Workday answered HTTP {response.status}")
            return parse_workday_json(response.body)


def _workday_body(search_text: str, applied: dict[str, Any], offset: int) -> dict[str, Any]:
    return {"appliedFacets": applied, "limit": WORKDAY_PAGE_SIZE, "offset": offset, "searchText": search_text}


def workday_cache_key(ref: BoardRef, body: dict[str, Any]) -> str:
    return f"{ref.host}|{ref.slug}|{ref.site}|{json.dumps(body, sort_keys=True)}"


class _Resolver:
    """Finds the board for one company: careers-page links, slug probes, then a web search for ATS links. A board found
    by guessing must pass ``identity_evidence`` (or, for Workday, a tenant that spells the name), since a wrong board is
    worse than none; a board linked from a careers page on a domain the caller gave is trusted. Under the v2 tool view
    it reads names with the ``*_v2`` helpers, tries more slugs and careers pages, skips a careers host that did not
    connect, checks a guessed Workday tenant's name before asking Workday, searches the web before guessing careers
    pages when no domain was given, and returns a name-matching Workday board unconfirmed when Workday rate limits its
    existence check."""

    def __init__(
        self, company: str, provider: str, search: "JobBoardSearch", deadline: float, tool_view: str = "v1"
    ):
        self.is_v2 = tool_view == "v2"
        if self.is_v2:
            self.name, self.domain = boards.normalize_company_v2(company)
            self.tokens = boards.name_tokens_v2(self.name)
        else:
            self.name, self.domain = boards.normalize_company(company)
            self.tokens = boards.name_tokens(self.name)
        self.provider = provider
        self.search = search
        self.deadline = deadline
        self.tried: list[str] = []
        self.transient = False
        # A career site on a system with no reader here, kept for the miss result.
        self.careers_site: dict[str, str] | None = None
        # v2: careers hosts that failed to connect, so their other pages are skipped.
        self.dead_hosts: set[str] = set()
        # v2: (ref, how, evidence) for a Workday board whose existence check was rate limited.
        self.unconfirmed: tuple[BoardRef, str, str] | None = None
        self.returned_unconfirmed = False

    def run(self) -> dict[str, Any]:
        if self.domain:
            steps = [self.from_site, self.from_probes, self.from_search]
        elif self.is_v2:
            steps = [self.from_probes, self.from_search, self.from_site]
        else:
            steps = [self.from_probes, self.from_site, self.from_search]
        for step in steps:
            found = step()
            if found:
                ref, how, evidence = found
                return {"board": ref.to_dict(), "resolved_by": how, "evidence": evidence, "tried": self.tried}
        if self.unconfirmed is not None:
            ref, how, evidence = self.unconfirmed
            # Not cached: the next call checks the site again.
            self.transient = True
            self.returned_unconfirmed = True
            return {"board": ref.to_dict(), "resolved_by": how, "evidence": evidence, "tried": self.tried}
        return {"board": None, "tried": self.tried, "careers_site": self.careers_site}

    def from_site(self) -> tuple[BoardRef, str, str] | None:
        if self.is_v2:
            domain = self.domain or boards.guessed_domain_v2(self.name)
        else:
            domain = self.domain or boards.guessed_domain(self.name)
        if not domain:
            return None
        trusted = self.domain is not None
        how = "careers_page" if trusted else "guessed_careers_page"
        for url in boards.careers_urls_v2(domain) if self.is_v2 else boards.careers_urls(domain):
            if self.is_out_of_time():
                return None
            host = urlsplit(url).hostname or ""
            if self.is_v2 and host in self.dead_hosts:
                continue
            try:
                final_url, response, body = self.search.fetcher.get(url, timeout=CAREERS_TIMEOUT_S)
            except UnsafeURLError as exc:
                self.note(f"{url}: refused: {exc}"[:150])
                if self.is_v2:
                    self.dead_hosts.add(host)
                continue
            except httpx.HTTPError as exc:
                self.note(f"{url}: {type(exc).__name__}"[:150])
                if self.is_v2 and isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                    self.dead_hosts.add(host)
                continue
            if response.status_code >= 400:
                self.note(f"{url}: HTTP {response.status_code}")
                self.note_careers_site(url, final_url, None)
                continue
            text = final_url + "\n" + body.decode(response.encoding or "utf-8", errors="replace")
            refs = self.refs_in(text)
            if not refs:
                if not self.note_careers_site(url, text, final_url):
                    self.note(f"{url}: no job board link")
                continue
            for ref in refs[:3]:
                evidence = self.check_ref(ref, url if trusted else None, how)
                if evidence:
                    return ref, how, evidence
        return None

    def from_probes(self) -> tuple[BoardRef, str, str] | None:
        slugs = (
            boards.candidate_slugs_v2(self.name, self.domain)
            if self.is_v2
            else boards.candidate_slugs(self.name, self.domain)
        )
        for slug in slugs:
            for provider in SLUG_BOARD_PROVIDERS:
                if not self.is_allowed(provider):
                    continue
                if self.is_out_of_time():
                    return None
                ref = BoardRef(provider, slug)
                evidence = self.check_ref(ref, None)
                if evidence:
                    return ref, "slug_probe", evidence
        return None

    def from_search(self) -> tuple[BoardRef, str, str] | None:
        if self.is_out_of_time():
            return None
        host = ATS_SEARCH_HOSTS["workday" if self.provider == "auto" else self.provider]
        result = self.search.web_search(f"{self.name} site:{host}")
        if "error" in result:
            self.note(f"web search: {result['error']}"[:150], transient=True)
            return None
        text = "\n".join(r.get("url") or "" for r in result.get("results") or [])
        refs = self.refs_in(text)
        if not refs:
            self.note("web search: no job board links")
        if self.is_v2:
            # Tenants that spell the name first; the rest are refused by name without a request.
            refs = sorted(
                refs, key=lambda r: r.provider == "workday" and not boards.is_workday_tenant_match_v2(r, self.tokens)
            )
        for ref in refs[:3]:
            if self.is_out_of_time():
                return None
            evidence = self.check_ref(ref, None, "web_search")
            if evidence:
                return ref, "web_search", evidence
        return None

    def is_out_of_time(self) -> bool:
        if time.monotonic() < self.deadline:
            return False
        self.tried.append("stopped: board lookup ran out of time")
        self.transient = True
        return True

    def note(self, line: str, transient: bool = False) -> None:
        self.tried.append(line)
        self.transient = self.transient or transient

    def note_careers_site(self, url: str, text: str, page_url: str | None) -> bool:
        """Note a career site in ``text`` on a system with no reader here and keep the first one; whether one was
        found."""
        site = boards.find_unsupported_careers_site(text, page_url)
        if site is None:
            return False
        self.note(f"{url}: career site on {site['system']} at {site['url']}"[:200])
        if self.careers_site is None:
            self.careers_site = site
        return True

    def is_allowed(self, provider: str) -> bool:
        return self.provider in ("auto", provider)

    def refs_in(self, text: str) -> list[BoardRef]:
        refs = boards.find_board_refs_v2(text) if self.is_v2 else boards.find_board_refs(text)
        return [r for r in refs if self.is_allowed(r.provider)]

    def check_ref(self, ref: BoardRef, trusted_source: str | None, how: str = "") -> str | None:
        """Evidence that ``ref`` is this company's live board, or ``None``."""
        label = f"{ref.provider}/{ref.slug}" + (f"/{ref.site}" if ref.site else "")
        if ref.provider == "workday":
            is_match = False
            if self.is_v2 and not trusted_source:
                is_match = boards.is_workday_tenant_match_v2(ref, self.tokens)
                if not is_match:
                    self.note(f"{label}: tenant does not match the company name")
                    return None
            exists, failure, transient = self.search.workday_exists(ref, Deadline(self.deadline))
            if not exists:
                self.note(f"{label}: {failure}", transient)
                if self.is_v2 and self.unconfirmed is None and (failure or "").startswith("RateLimited"):
                    source = f"linked from {trusted_source}" if trusted_source else self.spelled_by(ref)
                    self.unconfirmed = (
                        ref,
                        how,
                        f"{source}; not confirmed, since Workday rate limited the check that the site exists",
                    )
                return None
            if trusted_source:
                return f"linked from {trusted_source}"
            if is_match:
                return self.spelled_by(ref)
            if boards.slug_matches_name(ref.slug, self.tokens) or boards.slug_matches_name(ref.site or "", self.tokens):
                return f"Workday tenant '{ref.slug}' spells the company name"
            self.note(f"{label}: tenant does not match the company name")
            return None
        record, failure, transient = self.search.probe_board(ref.provider, ref.slug)
        if record is None:
            self.note(f"{label}: {failure}", transient)
            return None
        if trusted_source:
            return f"linked from {trusted_source}"
        evidence, reason = boards.identity_evidence(
            ref, record["jobs"], record.get("board_name"), self.tokens, self.domain, self.is_v2
        )
        if evidence is None:
            self.note(f"{label}: found but {reason}")
        return evidence

    def spelled_by(self, ref: BoardRef) -> str:
        """v2 evidence for a Workday board whose tenant or, failing that, site spells the name."""
        if boards.is_workday_tenant_match_v2(BoardRef(ref.provider, ref.slug, ref.host), self.tokens):
            return f"Workday tenant '{ref.slug}' spells the company name"
        return f"Workday site '{ref.site}' of tenant '{ref.slug}' spells the company name"


class JobBoardSearch:
    """search_job_board: find a company's public ATS board and search its open jobs. ``web_search`` runs the resolver's
    last-resort search for ATS links; ``budget_s`` is one call's wall-clock budget, waits included; ``tool_view`` picks
    the board resolution and no-board hint the model sees."""

    def __init__(
        self,
        fetcher: SafeFetcher,
        cache: DiskCache,
        workday: WorkdayClient,
        web_search: WebSearchCall,
        budget_s: float,
        tool_view: str = DEFAULT_TOOL_VIEW,
    ):
        if tool_view not in TOOL_VIEWS:
            raise ValueError(f"tool_view must be one of {TOOL_VIEWS}, got {tool_view!r}")
        self.fetcher = fetcher
        self.cache = cache
        self.workday = workday
        self.web_search = web_search
        self.budget_s = budget_s
        self.tool_view = tool_view

    def __call__(
        self,
        company: str | None = None,
        company_slug: str | None = None,
        provider: str = "auto",
        keyword: str | None = None,
        location: str | None = None,
        posted_after: str | None = None,
        page: int = 1,
        today: date | None = None,
    ) -> dict[str, Any]:
        """The board found from ``company`` (a name, domain or careers/board URL) or named by ``company_slug``, and one
        page of its jobs that pass every filter. ``today`` fixes the date relative Workday dates and day-count cutoffs
        are read against."""
        today = today or datetime.now(UTC).date()
        company = " ".join(str(company or "").split())
        slug = str(company_slug or "").strip()
        head: dict[str, Any] = {"company": company or None, "company_slug": slug or None}
        if len(company) > MAX_COMPANY_CHARS:
            return {**head, "error": f"company is longer than {MAX_COMPANY_CHARS} characters"}
        if not company and not slug:
            return {**head, "error": "pass company: the company's name, domain or careers page URL"}
        if slug and not boards.SLUG_RE.match(slug):
            return {
                **head,
                "error": "company_slug must be the board's slug: letters, digits, '.', '_' or '-', as in "
                "boards.greenhouse.io/<slug>",
            }
        provider = str(provider or "auto").strip().lower()
        if provider != "auto" and provider not in JOB_BOARD_PROVIDERS:
            return {**head, "error": f"provider must be auto or one of {', '.join(JOB_BOARD_PROVIDERS)}"}
        if slug and provider == "workday":
            return {
                **head,
                "error": "a Workday board has no slug: pass its URL (https://<tenant>.wd<N>.myworkdayjobs.com/<site>) "
                "or the company as company",
            }
        try:
            page = max(1, int(page or 1))
        except (TypeError, ValueError):
            page = 1
        try:
            cutoff = boards.parse_posted_after(posted_after, today)
        except ValueError as exc:
            return {**head, "error": str(exc)}
        keyword = keyword.strip() if isinstance(keyword, str) and keyword.strip() else None
        location = location.strip() if isinstance(location, str) and location.strip() else None
        deadline = Deadline.after(self.budget_s)
        resolution = (
            self._resolve_slug(slug, provider)
            if slug
            else self._resolve_board(company, provider, min(RESOLVE_BUDGET_S, self.budget_s))
        )
        if resolution.get("error"):
            return {**head, "error": resolution["error"]}
        if resolution.get("board") is None:
            site = resolution.get("careers_site")
            if site:
                missed = {
                    **head,
                    "error": "no job board found for this company",
                    "careers_site": site,
                    "hint": f"the careers site runs on {site['system']}, which search_job_board cannot read; read the "
                    "listing with fetch_page(url, render=true)",
                    "tried": resolution.get("tried", [])[:15],
                }
            else:
                missed = {
                    **head,
                    "error": "no job board found for this company",
                    "tried": resolution.get("tried", [])[:15],
                    "hint": "pass the careers page URL or a board URL as company, or company_slug with provider",
                }
            if self.tool_view == "v2" and company:
                missed["hint"] = boards.board_not_found_hint(company, missed)
            return missed
        ref = BoardRef.from_dict(resolution["board"])
        try:
            if ref.provider == "workday":
                body = self._search_workday(ref, keyword, location, cutoff, page, today, deadline)
            else:
                body = self._search_hosted_board(ref, keyword, location, cutoff, page)
        except BoardNotFound:
            return {**head, "board": ref.to_dict(), "error": "the board did not answer as a job board"}
        except UnsafeURLError as exc:
            return {**head, "error": f"refused: {exc}"}
        except RateLimited as exc:
            # A board passed as a URL was never checked, so only a resolved one is said to exist.
            found = "exists" if resolution.get("resolved_by") != "board_url" else "is the board URL given"
            return {
                **head,
                "board": ref.to_dict(),
                "error": f"job board request failed: RateLimited: {exc}"[:400],
                "rate_limited": True,
                "board_url": ref.url,
                "hint": f"the {ref.provider} board at {ref.url} {found}, but its server rate limited these requests, "
                "so no jobs were read; call again later or read the board with fetch_page(url, render=true)",
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                **head,
                "board": ref.to_dict(),
                "error": f"job board request failed: {type(exc).__name__}: {exc}"[:300],
            }
        return {
            **head,
            "provider": ref.provider,
            "board": ref.to_dict(),
            "resolved_by": resolution.get("resolved_by"),
            "match_evidence": resolution.get("evidence"),
            "keyword": keyword,
            "location": location,
            "posted_after": cutoff.isoformat() if cutoff else None,
            **body,
        }

    def probe_board(self, provider: str, slug: str) -> tuple[dict[str, Any] | None, str | None, bool]:
        """(board record, failure, transient) for one provider and slug."""
        try:
            record, _ = self._load_board(provider, slug)
        except UnsafeURLError as exc:
            return None, f"refused: {exc}", False
        except (httpx.HTTPError, ValueError) as exc:
            return None, f"{type(exc).__name__}: {exc}"[:150], True
        if record.get("not_found"):
            return None, "no board", False
        return record, None, False

    def workday_exists(self, ref: BoardRef, deadline: Deadline | None = None) -> tuple[bool, str | None, bool]:
        """(exists, failure, transient) for a Workday career site."""
        try:
            self._workday_post(ref, _workday_body("", {}, 0), deadline)
        except BoardNotFound:
            return False, "no Workday site", False
        except UnsafeURLError as exc:
            return False, f"refused: {exc}", False
        except (RateLimited, httpx.HTTPError, ValueError) as exc:
            return False, f"{type(exc).__name__}: {exc}"[:150], True
        return True, None, False

    def _resolve_slug(self, slug: str, provider: str) -> dict[str, Any]:
        """The first provider with a board at ``slug``. The caller named the slug, so no identity check."""
        tried = []
        for name in SLUG_BOARD_PROVIDERS if provider == "auto" else (provider,):
            record, failure, _ = self.probe_board(name, slug)
            if record is not None:
                return {
                    "board": BoardRef(name, slug).to_dict(),
                    "resolved_by": "company_slug",
                    "evidence": "slug given by the caller",
                    "tried": tried,
                }
            if failure and failure.startswith("refused"):
                return {"error": failure}
            tried.append(f"{name}: {failure}")
        return {"board": None, "tried": tried}

    def _resolve_board(self, company: str, provider: str, budget_s: float) -> dict[str, Any]:
        """``{"board", "resolved_by", "evidence", "tried", "cached"}`` for a company name, domain or board URL.
        Resolutions are cached, except a miss that met a transient failure, so a later call can try again."""
        ref = boards.board_from_url(company)
        if ref is not None:
            if not (provider == "auto" or provider == ref.provider):
                return {"board": None, "tried": [f"{company} is a {ref.provider} board, not {provider}"]}
            return {
                "board": ref.to_dict(),
                "resolved_by": "board_url",
                "evidence": "company is the board's URL",
                "tried": [],
                "cached": False,
            }
        if "://" in company:
            site = boards.find_unsupported_careers_site(company)
            if site is not None:
                return {
                    "board": None,
                    "tried": [f"{company} is a {site['system']} career site"],
                    "careers_site": site,
                    "cached": False,
                }
        if self.tool_view == "v2":
            name, domain = boards.normalize_company_v2(company)
            namespace = RESOLUTION_CACHE_V2
        else:
            name, domain = boards.normalize_company(company)
            namespace = RESOLUTION_CACHE
        key = f"{provider}|{name.lower()}|{domain or ''}"
        hit = self.cache.get(namespace, key)
        # A miss cached before misses carried "careers_site" is looked up again.
        if hit is not None and (hit.get("board") is not None or "careers_site" in hit):
            return {**hit, "cached": True}
        resolver = _Resolver(company, provider, self, time.monotonic() + budget_s, self.tool_view)
        result = resolver.run()
        if (result["board"] is not None and not resolver.returned_unconfirmed) or not resolver.transient:
            self.cache.put(namespace, key, result)
        return {**result, "cached": False}

    def _board_get(self, url: str) -> Any:
        """GET a job-board API URL and parse its JSON. Raises ``BoardNotFound`` on 404."""
        _, response, body = self.fetcher.get(url, timeout=60.0)
        if response.status_code == 404:
            raise BoardNotFound(url)
        if response.status_code >= 400:
            raise httpx.HTTPStatusError(f"HTTP {response.status_code}", request=response.request, response=response)
        if len(body) > MAX_JSON_BYTES:
            raise ValueError(f"board larger than {MAX_JSON_BYTES // 1_000_000} MB")
        return json.loads(body.decode(response.encoding or "utf-8", errors="replace"))

    def _download_board(self, provider: str, slug: str, q: str | None = None) -> dict[str, Any]:
        """``{"jobs", "truncated", "board_name", "total"}`` for one provider. Raises ``BoardNotFound``. ``board_name``
        is the company name the board itself reports (Greenhouse and SmartRecruiters carry one); ``q`` is
        SmartRecruiters' own search over titles and descriptions."""
        if provider == "greenhouse":
            data = self._board_get(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true")
            jobs = boards.parse_greenhouse(data)
            name = next((j.get("company_name") for j in data.get("jobs") or [] if j.get("company_name")), None)
            return {"jobs": jobs, "truncated": False, "board_name": name, "total": len(jobs)}
        if provider == "lever":
            jobs = boards.parse_lever(self._board_get(f"https://api.lever.co/v0/postings/{slug}?mode=json"))
            return {"jobs": jobs, "truncated": False, "board_name": None, "total": len(jobs)}
        if provider == "ashby":
            jobs = boards.parse_ashby(self._board_get(f"https://api.ashbyhq.com/posting-api/job-board/{slug}"))
            return {"jobs": jobs, "truncated": False, "board_name": None, "total": len(jobs)}
        postings: list[dict[str, Any]] = []
        total = 0
        query = f"&q={quote(q)}" if q else ""
        for page in range(SMARTRECRUITERS_MAX_PAGES):
            data = self._board_get(
                f"https://api.smartrecruiters.com/v1/companies/{slug}/postings?limit=100&offset={page * 100}{query}"
            )
            total = int(data.get("totalFound") or 0)
            batch = data.get("content") or []
            postings += batch
            if not batch or len(postings) >= total:
                break
        if not postings and not q:
            # SmartRecruiters answers an unknown company with an empty 200.
            raise BoardNotFound(slug)
        name = next(
            ((p.get("company") or {}).get("name") for p in postings if (p.get("company") or {}).get("name")), None
        )
        return {
            "jobs": boards.parse_smartrecruiters(postings),
            "truncated": len(postings) < total,
            "board_name": name,
            "total": total,
        }

    def _load_board(self, provider: str, slug: str, q: str | None = None) -> tuple[dict[str, Any], bool]:
        """(record, cached) for one board, where record is a ``_download_board`` dict or ``{"not_found": True}``.
        Raises ``UnsafeURLError``, ``httpx.HTTPError`` or ``ValueError``; those are not cached."""
        key = f"{provider}|{slug.lower()}" + (f"|q={' '.join(q.lower().split())}" if q else "")
        record = self.cache.get(BOARD_CACHE, key)
        if record is not None:
            return record, True
        try:
            record = self._download_board(provider, slug, q)
        except BoardNotFound:
            record = {"not_found": True}
        self.cache.put(BOARD_CACHE, key, record)
        return record, False

    def _workday_post(
        self, ref: BoardRef, body: dict[str, Any], deadline: Deadline | None = None
    ) -> tuple[dict[str, Any], bool]:
        """(response JSON, cached) for one Workday jobs query; only an answer is cached. Raises ``BoardNotFound`` or
        ``RateLimited``."""
        key = workday_cache_key(ref, body)
        hit = self.cache.get(WORKDAY_CACHE, key)
        if hit is not None:
            return hit, True
        data = self.workday.request(boards.workday_api_base(ref) + "/jobs", body, deadline)
        self.cache.put(WORKDAY_CACHE, key, data)
        return data, False

    def _search_hosted_board(
        self, ref: BoardRef, keyword: str | None, location: str | None, cutoff: date | None, page: int
    ) -> dict[str, Any]:
        """Search a Greenhouse, Lever, Ashby or SmartRecruiters board. Raises ``BoardNotFound``."""
        record, cached = self._load_board(ref.provider, ref.slug)
        if record.get("not_found"):
            raise BoardNotFound(ref.slug)
        total_jobs = int(record.get("total") or len(record["jobs"]))
        notes: list[str] = []
        server_search = ref.provider == "smartrecruiters" and bool(keyword)
        if server_search:
            searched, q_cached = self._load_board(ref.provider, ref.slug, q=keyword)
            cached = cached and q_cached
            jobs = searched.get("jobs") or []
            truncated = bool(searched.get("truncated"))
            server_matched = int(searched.get("total") or len(jobs))
            matched_on = "SmartRecruiters' own search over title and description"
            pattern = None
        else:
            jobs = record["jobs"]
            truncated = bool(record.get("truncated"))
            server_matched = None
            matched_on = (
                "title and labels only: this board lists no descriptions"
                if ref.provider == "smartrecruiters"
                else "title, team, department and full description"
            )
            pattern = boards.keyword_pattern(keyword) if keyword else None
        loc = location.lower() if location else None
        matches: list[tuple[dict[str, Any], re.Match[str] | None]] = []
        undated = 0
        for job in jobs:
            if loc and loc not in (job.get("location") or "").lower():
                continue
            if cutoff is not None:
                posted = boards.iso_date(job.get("published"))
                if posted is None:
                    undated += 1
                elif posted < cutoff:
                    continue
            hit = None
            if pattern is not None:
                haystack = " ".join(x for x in (job["title"], job.get("team"), job.get("department")) if x)
                hit = pattern.search(job["text"])
                if hit is None and not pattern.search(haystack):
                    continue
            matches.append((job, hit))
        matched = len(matches)
        if truncated:
            if server_matched is not None and not loc and cutoff is None:
                matched = server_matched
            notes.append(
                f"board has more postings than the first {SMARTRECRUITERS_MAX_PAGES * 100} read; filters and "
                "breakdowns cover those"
            )
        if undated:
            notes.append(f"{undated} matches carry no posting date and were kept")
        start = (page - 1) * JOB_BOARD_PAGE_SIZE
        page_items = matches[start : start + JOB_BOARD_PAGE_SIZE]
        note = boards.page_note(start, len(page_items), matched)
        if note:
            notes.append(note)
        matched_jobs = [j for j, _ in matches]
        return {
            "keyword_matched_on": matched_on if keyword else None,
            "total_jobs": total_jobs,
            "matched": matched,
            "by_team": boards.breakdown(matched_jobs, "team"),
            "by_department": boards.breakdown(matched_jobs, "department"),
            "page": page,
            "page_size": JOB_BOARD_PAGE_SIZE,
            "next_page": page + 1 if start + JOB_BOARD_PAGE_SIZE < len(matches) else None,
            "jobs": [
                {
                    "title": job["title"],
                    "team": job.get("team"),
                    "department": job.get("department"),
                    "location": job.get("location"),
                    "published": job.get("published"),
                    "updated": job.get("updated"),
                    "url": job["url"],
                    "snippet": boards.job_snippet(job["text"], hit),
                }
                for job, hit in page_items
            ],
            "note": "; ".join(notes) or None,
            "cached": cached,
        }

    def _search_workday(
        self,
        ref: BoardRef,
        keyword: str | None,
        location: str | None,
        cutoff: date | None,
        page: int,
        today: date,
        deadline: Deadline | None,
    ) -> dict[str, Any]:
        """Search a Workday career site with its own search and paging. Raises ``BoardNotFound`` or
        ``RateLimited``."""
        size = WORKDAY_PAGE_SIZE
        notes: list[str] = []
        # Workday's search ignores case; one spelling keeps one cache entry.
        search_text = " ".join(keyword.lower().split()) if keyword else ""
        everything, cached = self._workday_post(ref, _workday_body("", {}, 0), deadline)
        total_jobs = int(everything.get("total") or 0)
        if total_jobs >= WORKDAY_TOTAL_CAP:
            estimate = boards.workday_total_estimate(everything.get("facets") or [])
            if estimate > total_jobs:
                total_jobs = estimate
                notes.append(
                    f"Workday reports at most {WORKDAY_TOTAL_CAP} jobs; total_jobs is summed from its category counts"
                )
        applied: dict[str, list[str]] = {}
        if location:
            applied = boards.workday_location_facets(everything.get("facets") or [], location)
            if not applied:
                notes.append(f"no Workday location matches '{location}', so location was not applied")

        def fetch(offset: int) -> dict[str, Any]:
            nonlocal cached
            if offset == 0 and not search_text and not applied:
                return everything
            data, hit = self._workday_post(ref, _workday_body(search_text, applied, offset), deadline)
            cached = cached and hit
            return data

        first = fetch(0)
        matched = int(first.get("total") or 0)
        if matched >= WORKDAY_TOTAL_CAP:
            matched = max(matched, boards.workday_total_estimate(first.get("facets") or []))
        if cutoff is None:
            start = (page - 1) * size
            data = first if start == 0 else fetch(start)
            shown = boards.parse_workday_postings(data, ref, today)
            next_page = page + 1 if start + size < matched and shown else None
        else:
            pages = min(-(-matched // size), WORKDAY_DATE_SCAN_PAGES)
            collected: list[dict[str, Any]] = []
            for i in range(pages):
                data = first if i == 0 else fetch(i * size)
                batch = boards.parse_workday_postings(data, ref, today)
                collected += batch
                if not batch:
                    break
            kept, uncertain = [], 0
            for job in collected:
                verdict = boards.date_verdict(job["_posted"], job["_exact"], cutoff)
                if verdict == "drop":
                    continue
                uncertain += verdict == "unknown"
                kept.append(job)
            if len(collected) < matched:
                notes.append(f"posted_after was applied to the first {len(collected)} of {matched} matches only")
            if uncertain:
                notes.append(
                    f"{uncertain} kept matches have uncertain dates because Workday gives only relative dates such as "
                    "'Posted 30+ Days Ago'; matched is an upper bound"
                )
            notes.append("by_department counts are before the posted_after filter")
            matched = len(kept)
            start = (page - 1) * size
            shown = kept[start : start + size]
            next_page = page + 1 if start + size < matched else None
        note = boards.page_note(start, len(shown), matched)
        if note:
            notes.append(note)
        department = boards.workday_department_facet(first.get("facets") or [])
        return {
            "keyword_matched_on": (
                "Workday's own search over the whole posting; it can match any word of a multi-word keyword"
                if keyword
                else None
            ),
            "total_jobs": total_jobs,
            "matched": matched,
            "by_team": [],
            "by_department": department[1] if department else [],
            "page": page,
            "page_size": size,
            "next_page": next_page,
            "jobs": [
                {
                    "title": job["title"],
                    "team": None,
                    "department": None,
                    "location": job.get("location"),
                    "published": job.get("published"),
                    "posted_on": job.get("posted_on"),
                    "url": job["url"],
                    "snippet": "",
                }
                for job in shown
            ],
            "note": "; ".join(notes) or None,
            "cached": cached,
        }
