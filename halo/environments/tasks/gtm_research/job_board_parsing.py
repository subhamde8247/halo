"""The network-free half of search_job_board, ported from gtm_bench's ``job_boards`` and its board parsers: company
names to board slugs, ATS URL patterns, identity checks, provider payloads to job dicts, keyword matching, Workday
parsing and date filters. Standard library only."""

import html as html_lib
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import Any, Self
from urllib.parse import urlsplit

SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")

# Words dropped from a company name before it becomes a slug or is compared with a board's own name.
LEGAL_SUFFIXES = frozenset(
    {
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "company",
        "ltd",
        "limited",
        "llc",
        "llp",
        "lp",
        "plc",
        "group",
        "holdings",
        "holding",
        "gmbh",
        "ag",
        "sa",
        "nv",
        "bv",
        "se",
        "spa",
        "pty",
        "pte",
        "kk",
        "the",
    }
)
MAX_CANDIDATE_SLUGS = 4
# The v2 tool view reads names more loosely than v1 and guesses a few more slugs; v1 keeps its functions unchanged so
# its results stay as recorded. Legal forms the v2 view drops only as a name's last word, since as a first or middle
# word they are often part of the name ("AB InBev").
TRAILING_LEGAL_SUFFIXES_V2 = frozenset(
    {
        "ab",
        "aps",
        "as",
        "asa",
        "bhd",
        "cv",
        "jsc",
        "kg",
        "kgaa",
        "ltda",
        "nl",
        "oy",
        "oyj",
        "pjsc",
        "pllc",
        "pvt",
        "sab",
        "sae",
        "sarl",
        "sas",
        "sau",
        "sdn",
        "sl",
        "srl",
        "ulc",
    }
)
# Words for "group" the v2 view drops anywhere in a name; ``candidate_slugs_v2`` still tries the name with them.
GROUP_WORDS_V2 = frozenset({"groupe", "grupo", "gruppe", "gruppo", "unternehmensgruppe"})
MAX_CANDIDATE_SLUGS_V2 = 6
SUPPORTED_ATS_NAMES = "Greenhouse, Lever, Ashby, SmartRecruiters or Workday"
# Path segments that appear after an ATS host but are not a board slug.
NOT_A_SLUG = frozenset({"embed", "js", "v1", "api", "jobs", "job", "job_board", "login", "wday", "en-us", "assets"})
# Words that a board's own company name may add without naming another company.
GENERIC_NAME_WORDS = frozenset(
    {
        "technologies",
        "technology",
        "tech",
        "labs",
        "platforms",
        "systems",
        "software",
        "solutions",
        "international",
        "global",
        "usa",
        "us",
        "uk",
        "careers",
        "jobs",
        "hq",
    }
)
BREAKDOWN_TOP = 10
JOB_BOARD_PAGE_SIZE = 25
JOB_SNIPPET_CHARS = 200
WORKDAY_PAGE_SIZE = 20
# The jobs endpoint never reports a total above this, however many jobs match.
WORKDAY_TOTAL_CAP = 2000
# Words shorter than this match exactly, so short technology names such as "Go", "R", "C" or "dbt" never pick up an
# ending.
INFLECT_MIN_LETTERS = 4

_DOMAIN_RE = re.compile(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}$")
# Words a name's initials skip ("Bank of America" is "boa").
_INITIALS_SKIP = frozenset({"and", "of", "the", "de", "du", "da", "do", "des", "der", "la", "le", "y", "et", "und"})
_PARENTHETICAL = re.compile(r"\(([^()]*)\)")
# Dotted abbreviations such as "S.A." or "N.V.", read as one word.
_DOTTED_INITIALS = re.compile(r"(?<![a-z0-9])(?:[a-z]\.){2,}")
_APOSTROPHES = re.compile(r"['\u2019\u2018`\u00b4]")
_QUOTES = " \"'\u201c\u201d\u2018\u2019"
# A Workday "site" that is a locale code ("es" in .../es/First_Quantum_Careers), not a career site.
_LOCALE_SITE = re.compile(r"^[a-z]{2}(?:[-_][a-z]{2})?$", re.IGNORECASE)
# A Workday site URL whose locale is a bare language code, which ``_WORKDAY_SITE`` reads as the site.
_WORKDAY_SITE_AFTER_LANG = re.compile(
    r"([a-z0-9-]+)\.(wd\d{1,3})\.myworkdayjobs\.com/[a-z]{2}/([A-Za-z0-9_-]+)", re.IGNORECASE
)
# What a Workday career site's name adds after the company's name.
_WORKDAY_SITE_TAILS = ("", "careers", "career", "jobs", "careersite", "external")
_S = r"([A-Za-z0-9][A-Za-z0-9_.-]{0,79})"
_ATS_PATTERNS = (
    (
        "greenhouse",
        re.compile(r"(?:boards|job-boards)\.greenhouse\.io/(?:embed/job_board(?:/js)?\?for=)?" + _S, re.IGNORECASE),
    ),
    ("greenhouse", re.compile(r"boards-api\.greenhouse\.io/v1/boards/" + _S, re.IGNORECASE)),
    ("lever", re.compile(r"jobs\.lever\.co/" + _S, re.IGNORECASE)),
    ("lever", re.compile(r"api\.lever\.co/v0/postings/" + _S, re.IGNORECASE)),
    ("ashby", re.compile(r"jobs\.ashbyhq\.com/" + _S, re.IGNORECASE)),
    ("ashby", re.compile(r"api\.ashbyhq\.com/posting-api/job-board/" + _S, re.IGNORECASE)),
    ("smartrecruiters", re.compile(r"(?:jobs|careers)\.smartrecruiters\.com/" + _S, re.IGNORECASE)),
    ("smartrecruiters", re.compile(r"api\.smartrecruiters\.com/v1/companies/" + _S)),
)
_WORKDAY_CXS = re.compile(
    r"([a-z0-9-]+\.wd\d{1,3}\.myworkdayjobs\.com|wd\d{1,3}\.myworkdaysite\.com)/wday/cxs/([a-z0-9_-]+)/([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_WORKDAY_SITE = re.compile(
    r"([a-z0-9-]+)\.(wd\d{1,3})\.myworkdayjobs\.com/(?:[a-z]{2}-[A-Za-z]{2}/)?([A-Za-z0-9_-]+)", re.IGNORECASE
)
_WORKDAY_RECRUITING = re.compile(
    r"(wd\d{1,3})\.myworkdaysite\.com/(?:[a-z]{2}-[A-Za-z]{2}/)?recruiting/([a-z0-9_-]+)/([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_WORKDAY_JOB_URL = re.compile(
    r"^https://([a-z0-9-]+)\.(wd\d{1,3})\.myworkdayjobs\.com/(?:[a-z]{2}-[A-Za-z]{2}/)?([A-Za-z0-9_-]+)(/job/[^?#]+)",
    re.IGNORECASE,
)
# Career-site systems that search_job_board has no reader for, matched by the URL of the hosted site. A `www.` host is
# the vendor's own marketing site, such as a "Powered by iCIMS" footer link, and an asset URL is a file the page loads;
# neither is a career site.
_URL_TAIL = r"""(?:[/?#][^\s"'<>\\)]*)?"""
UNSUPPORTED_ATS_URLS = (
    (
        "Oracle Recruiting Cloud",
        re.compile(r"https?://[a-z0-9.-]+\.oraclecloud\.com/hcmUI/CandidateExperience" + _URL_TAIL, re.IGNORECASE),
    ),
    (
        "SAP SuccessFactors",
        re.compile(
            r"https?://[a-z0-9.-]+\.(?:successfactors\.(?:com|eu)|sapsf\.(?:com|eu|cn))" + _URL_TAIL, re.IGNORECASE
        ),
    ),
    ("SAP SuccessFactors", re.compile(r"https?://jobs\.sap\.com" + _URL_TAIL, re.IGNORECASE)),
    ("Avature", re.compile(r"https?://[a-z0-9.-]+\.avature\.net" + _URL_TAIL, re.IGNORECASE)),
    ("iCIMS", re.compile(r"https?://[a-z0-9.-]+\.icims\.com" + _URL_TAIL, re.IGNORECASE)),
    ("Taleo", re.compile(r"https?://[a-z0-9.-]+\.taleo\.net" + _URL_TAIL, re.IGNORECASE)),
    ("Eightfold", re.compile(r"https?://[a-z0-9.-]+\.eightfold\.ai" + _URL_TAIL, re.IGNORECASE)),
    ("Jobvite", re.compile(r"https?://jobs\.jobvite\.com" + _URL_TAIL, re.IGNORECASE)),
)
# Scripts, styles and images a career page loads from a vendor's CDN.
_ASSET_PATH = re.compile(r"\.(?:js|css|png|jpe?g|gif|svg|ico|woff2?)$", re.IGNORECASE)
# Systems that host the career site on the company's own domain, recognised by the assets the page loads; the page's
# own URL is then the career site.
UNSUPPORTED_ATS_MARKERS = (
    ("Phenom", re.compile(r"phenompeople\.com", re.IGNORECASE)),
    ("SAP SuccessFactors", re.compile(r"rmkcdn\.successfactors\.com|jobs2web\.com", re.IGNORECASE)),
)
_FAMILY_WORDS = ("family", "category", "department", "function")


@dataclass(frozen=True)
class BoardRef:
    """One ATS board. For Workday, ``slug`` is the tenant and ``host``/``site`` locate the career site."""

    provider: str
    slug: str
    host: str | None = None
    site: str | None = None

    @property
    def url(self) -> str:
        if self.provider == "greenhouse":
            return f"https://job-boards.greenhouse.io/{self.slug}"
        if self.provider == "lever":
            return f"https://jobs.lever.co/{self.slug}"
        if self.provider == "ashby":
            return f"https://jobs.ashbyhq.com/{self.slug}"
        if self.provider == "smartrecruiters":
            return f"https://jobs.smartrecruiters.com/{self.slug}"
        if self.host and self.host.endswith(".myworkdaysite.com"):
            return f"https://{self.host}/recruiting/{self.slug}/{self.site}"
        return f"https://{self.host}/{self.site}"

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if v is not None}
        out["url"] = self.url
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(d["provider"], d["slug"], d.get("host"), d.get("site"))


def normalize_company(company: str) -> tuple[str, str | None]:
    """(name, domain) from what the caller passed: a name, a bare domain or a URL. For a domain or URL the name is the
    domain's first label without ``www``, ``careers`` or ``jobs``."""
    s = " ".join(str(company or "").split())
    low = s.lower()
    host = None
    if "://" in low:
        host = urlsplit(low).hostname
    elif " " not in low and _DOMAIN_RE.match(low.rstrip("/").split("/")[0]):
        host = low.rstrip("/").split("/")[0]
    if not host:
        return s, None
    labels = host.split(".")
    while len(labels) > 2 and labels[0] in ("www", "careers", "jobs"):
        labels = labels[1:]
    return labels[0], ".".join(labels)


def name_tokens(name: str) -> list[str]:
    """Lower-case alphanumeric words of ``name`` without legal suffixes; '&' reads as 'and'."""
    words = re.findall(r"[a-z0-9]+", name.lower().replace("&", " and "))
    kept = [w for w in words if w not in LEGAL_SUFFIXES]
    return kept or words


def candidate_slugs(name: str, domain: str | None = None) -> list[str]:
    """Board slugs to probe for a company, most likely first, at most ``MAX_CANDIDATE_SLUGS``."""
    tokens = name_tokens(name)
    out: list[str] = []
    if tokens:
        out.append("".join(tokens))
        if len(tokens) > 1:
            out.append("-".join(tokens))
        without_and = [t for t in tokens if t != "and"]
        if without_and != tokens:
            out.append("".join(without_and))
    if domain:
        out.append(domain.split(".")[0])
    seen: list[str] = []
    for s in out:
        if s and s not in seen and SLUG_RE.match(s):
            seen.append(s)
    return seen[:MAX_CANDIDATE_SLUGS]


def guessed_domain(name: str) -> str | None:
    tokens = name_tokens(name)
    return f"{''.join(tokens)}.com" if tokens else None


def careers_urls(domain: str) -> list[str]:
    """Pages on a company's own site that usually link to its ATS board."""
    return [
        f"https://{domain}/careers",
        f"https://careers.{domain}/",
        f"https://{domain}/jobs",
        f"https://jobs.{domain}/",
        f"https://www.{domain}/careers",
    ]


def fold_accents(text: str) -> str:
    """``text`` with accents removed ("Atacadão" -> "Atacadao")."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def normalize_company_v2(company: str) -> tuple[str, str | None]:
    """(name, domain) as ``normalize_company`` gives, after dropping surrounding quotes and parentheticals; a domain in
    a parenthetical ("Medix Technology (medixteam.com)") becomes the domain. The name has accents folded."""
    s = " ".join(str(company or "").split()).strip(_QUOTES)
    found: list[str] = []

    def drop(m: re.Match[str]) -> str:
        _, d = normalize_company(m.group(1).strip())
        if d:
            found.append(d)
        return " "

    outer = " ".join(_PARENTHETICAL.sub(drop, s).split()) or s
    name, domain = normalize_company(outer)
    if domain is None and found:
        domain = found[0]
    return fold_accents(name), domain


def name_tokens_v2(name: str) -> list[str]:
    """``name_tokens`` with accents folded, apostrophes and dotted abbreviations joined, group words dropped and a
    trailing foreign legal form dropped."""
    low = _APOSTROPHES.sub("", fold_accents(str(name or "")).lower())
    low = _DOTTED_INITIALS.sub(lambda m: m.group(0).replace(".", ""), low)
    words = re.findall(r"[a-z0-9]+", low.replace("&", " and "))
    kept = [w for w in words if w not in LEGAL_SUFFIXES and w not in GROUP_WORDS_V2]
    while len(kept) > 1 and kept[-1] in TRAILING_LEGAL_SUFFIXES_V2:
        kept.pop()
    return kept or words


def candidate_slugs_v2(name: str, domain: str | None = None) -> list[str]:
    """Board slugs to probe under the v2 view, most likely first, at most ``MAX_CANDIDATE_SLUGS_V2``: the joined name,
    the domain's first label with and without hyphens, the hyphenated name, the name without "and", the name with its
    group words kept, and the initials of a name of three or more words."""
    tokens = name_tokens_v2(name)
    out: list[str] = []
    if tokens:
        out.append("".join(tokens))
    if domain:
        stem = domain.split(".")[0]
        out += [stem, stem.replace("-", "")]
    if len(tokens) > 1:
        out.append("-".join(tokens))
        out.append("".join(t for t in tokens if t != "and"))
    with_group = [
        w for w in re.findall(r"[a-z0-9]+", _APOSTROPHES.sub("", fold_accents(name).lower())) if w not in LEGAL_SUFFIXES
    ]
    out.append("".join(with_group))
    content = [t for t in tokens if t not in _INITIALS_SKIP]
    if len(content) >= 3:
        out.append("".join(t[0] for t in content))
    seen: list[str] = []
    for s in out:
        if s and s not in seen and SLUG_RE.match(s):
            seen.append(s)
    return seen[:MAX_CANDIDATE_SLUGS_V2]


def guessed_domain_v2(name: str) -> str | None:
    tokens = name_tokens_v2(name)
    return f"{''.join(tokens)}.com" if tokens else None


def careers_urls_v2(domain: str) -> list[str]:
    """``careers_urls`` plus the www host's /jobs page."""
    return [*careers_urls(domain), f"https://www.{domain}/jobs"]


def find_board_refs(text: str) -> list[BoardRef]:
    """Every ATS board linked in ``text`` (HTML, JSON or a URL), most often linked first."""
    text = html_lib.unescape(text or "").replace("\\/", "/")
    counts: Counter[BoardRef] = Counter()
    order: dict[BoardRef, int] = {}

    def add(ref: BoardRef, pos: int) -> None:
        counts[ref] += 1
        order.setdefault(ref, pos)

    for provider, pattern in _ATS_PATTERNS:
        for m in pattern.finditer(text):
            slug = m.group(1).rstrip(".")
            if slug.lower() in NOT_A_SLUG:
                continue
            add(BoardRef(provider, slug.lower()), m.start())
    for m in _WORKDAY_CXS.finditer(text):
        add(BoardRef("workday", m.group(2).lower(), m.group(1).lower(), m.group(3)), m.start())
    for m in _WORKDAY_SITE.finditer(text):
        site = m.group(3)
        if site.lower() in NOT_A_SLUG:
            continue
        tenant = m.group(1).lower()
        add(BoardRef("workday", tenant, f"{tenant}.{m.group(2).lower()}.myworkdayjobs.com", site), m.start())
    for m in _WORKDAY_RECRUITING.finditer(text):
        add(BoardRef("workday", m.group(2).lower(), f"{m.group(1).lower()}.myworkdaysite.com", m.group(3)), m.start())
    return sorted(counts, key=lambda r: (-counts[r], order[r]))


def clean_board_refs_v2(refs: list[BoardRef]) -> list[BoardRef]:
    """``refs`` without Workday "sites" that are locale codes and without repeats that differ only in case."""
    out: list[BoardRef] = []
    seen: set[tuple[str, ...]] = set()
    for r in refs:
        if r.provider == "workday" and _LOCALE_SITE.match(r.site or ""):
            continue
        key = (r.provider, r.slug.lower(), (r.host or "").lower(), (r.site or "").lower())
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def find_board_refs_v2(text: str) -> list[BoardRef]:
    """``find_board_refs`` plus Workday sites behind a bare language code, cleaned by ``clean_board_refs_v2``."""
    refs = find_board_refs(text)
    unescaped = html_lib.unescape(text or "").replace("\\/", "/")
    for m in _WORKDAY_SITE_AFTER_LANG.finditer(unescaped):
        site = m.group(3)
        if site.lower() in NOT_A_SLUG or _LOCALE_SITE.match(site):
            continue
        tenant = m.group(1).lower()
        ref = BoardRef("workday", tenant, f"{tenant}.{m.group(2).lower()}.myworkdayjobs.com", site)
        if ref not in refs:
            refs.append(ref)
    return clean_board_refs_v2(refs)


def find_unsupported_careers_site(text: str, page_url: str | None = None) -> dict[str, str] | None:
    """``{"url", "system"}`` for a career site in ``text`` on a system search_job_board cannot read, or ``None``. A
    link to a hosted site wins, the first in the text; otherwise a page whose assets mark it as vendor-hosted names
    ``page_url``."""
    text = html_lib.unescape(text or "").replace("\\/", "/")
    found: tuple[int, str, str] | None = None
    for system, pattern in UNSUPPORTED_ATS_URLS:
        for m in pattern.finditer(text):
            parts = urlsplit(m.group(0))
            host = (parts.hostname or "").lower()
            if host.startswith(("www.", "rmkcdn.")) or _ASSET_PATH.search(parts.path):
                continue
            if found is None or m.start() < found[0]:
                found = (m.start(), m.group(0).rstrip(".,;:"), system)
            break
    if found is not None:
        return {"url": found[1], "system": found[2]}
    if page_url:
        for system, marker in UNSUPPORTED_ATS_MARKERS:
            if marker.search(text):
                return {"url": page_url, "system": system}
    return None


def board_from_url(value: str) -> BoardRef | None:
    """The board a single URL points at, when ``value`` is an ATS URL."""
    if "://" not in (value or "") and not re.search(
        r"greenhouse\.io|lever\.co|ashbyhq\.com|smartrecruiters\.com|myworkday", value or "", re.IGNORECASE
    ):
        return None
    refs = find_board_refs(value)
    return refs[0] if refs else None


def name_matches(board_name: str, tokens: list[str], v2: bool = False) -> bool:
    """Whether a board's own company name names the same company as ``tokens``: equal after dropping legal suffixes
    and generic words such as "Platforms". Any other extra word means another company ("Apple Leisure Group" is not
    "Apple"). ``v2`` reads the board's name with ``name_tokens_v2``."""

    def core(words: list[str]) -> str:
        kept = [w for w in words if w not in GENERIC_NAME_WORDS]
        return "".join(kept or words)

    other = name_tokens_v2(board_name) if v2 else name_tokens(board_name)
    if not other or not tokens:
        return False
    return core(other) == core(tokens)


def slug_matches_name(slug: str, tokens: list[str]) -> bool:
    """Whether a board slug or Workday tenant spells the company's name: the joined name, the name followed by more
    letters ("nvidia" in "nvidiacorp"), or the initials of a name of three or more letters."""
    s = re.sub(r"[^a-z0-9]", "", slug.lower())
    joined = "".join(tokens)
    if not s or not joined:
        return False
    if s == joined:
        return True
    if len(joined) >= 4 and s.startswith(joined):
        return True
    initials = "".join(t[0] for t in tokens if t != "and")
    return len(tokens) >= 2 and len(initials) >= 3 and s == initials


def is_workday_tenant_match_v2(ref: BoardRef, tokens: list[str]) -> bool:
    """Whether a Workday tenant or site spells the company's name, read more loosely than ``slug_matches_name``: the
    tenant (or the site less a "Careers" or "Jobs" tail) may also equal the name without generic words ("harman" for
    HARMAN International) or without its last word when two or more words remain ("firstquantum")."""
    if slug_matches_name(ref.slug, tokens) or slug_matches_name(ref.site or "", tokens):
        return True
    variants = [[t for t in tokens if t not in GENERIC_NAME_WORDS]]
    if len(tokens) >= 3:
        variants.append(tokens[:-1])
    tenant = re.sub(r"[^a-z0-9]", "", ref.slug.lower())
    site = re.sub(r"[^a-z0-9]", "", (ref.site or "").lower())
    for v in variants:
        joined = "".join(v)
        if len(joined) < 5 or v == tokens:
            continue
        if tenant == joined or any(site == joined + tail for tail in _WORKDAY_SITE_TAILS):
            return True
    return False


def board_not_found_hint(company: str, result: dict) -> str:
    """What to try after search_job_board found no board for ``company``, from that no-board ``result``: the
    supported ATS families, the careers site's own system when the result found one, else how to find a board URL and
    pass it as company. Standard library only, since it also rewrites recorded results."""
    name, domain = normalize_company_v2(company)
    label = " ".join(str(company or "").split())
    site = (result or {}).get("careers_site") or {}
    head = f"No {SUPPORTED_ATS_NAMES} job board was found for '{label}'."
    if site.get("url") and site.get("system"):
        return (
            f"{head} Its careers site runs on {site['system']}, which search_job_board cannot read: "
            f"read the listing with fetch_page(url='{site['url']}', render=true). If the company also has a "
            f"board on a supported system, pass that board's URL as company."
        )
    query = name if domain is None else domain.split(".")[0]
    return (
        f"{head} Find the board's URL and pass it as company: web_search '{query} careers myworkdayjobs' "
        f"or '{query} greenhouse' (or lever, ashby, smartrecruiters), then call search_job_board with "
        "company set to the board URL, such as https://<tenant>.wd<N>.myworkdayjobs.com/<site>, "
        "https://boards.greenhouse.io/<slug>, https://jobs.lever.co/<slug>, https://jobs.ashbyhq.com/<slug> "
        "or https://jobs.smartrecruiters.com/<slug>. Passing the company's careers page URL as company also "
        "works when that page links its board."
    )


def _mention_pattern(tokens: list[str]) -> re.Pattern[str]:
    phrase = r"[\s-]*".join(re.escape(t) for t in tokens)
    return re.compile(r"(?<![a-z0-9])" + phrase + r"(?![a-z0-9])", re.IGNORECASE)


def identity_evidence(
    ref: BoardRef,
    jobs: list[dict[str, Any]],
    board_name: str | None,
    tokens: list[str],
    domain: str | None,
    v2: bool = False,
) -> tuple[str | None, str]:
    """(evidence, reason) that a probed board belongs to the requested company; evidence is ``None`` when the board
    should not be used, and ``reason`` then says why. Checks the board's own name, then job URLs on the company's
    domain, then (only for a slug that spells the name) how many posts name the company. ``v2`` reads names and post
    text with accents folded."""
    if board_name:
        if name_matches(board_name, tokens, v2):
            return f"board's company name is '{board_name}'", ""
        return None, f"board belongs to '{board_name}'"
    if domain:
        for j in jobs:
            host = (urlsplit(j.get("url") or "").hostname or "").lower()
            if host == domain or host.endswith("." + domain):
                return f"job urls are on {domain}", ""
    if not slug_matches_name(ref.slug, tokens):
        # Posts at another company can name this one (a client or partner), so post text only counts on a board
        # whose slug spells the name.
        return None, f"slug '{ref.slug}' does not spell the company name"
    if not jobs:
        return None, "board is empty, so it cannot be matched to the company"
    pattern = _mention_pattern(tokens)
    texts = (f"{j.get('title') or ''} {j.get('text') or ''}" for j in jobs)
    hits = sum(1 for t in texts if pattern.search(fold_accents(t) if v2 else t))
    share = hits / len(jobs)
    exact = re.sub(r"[^a-z0-9]", "", ref.slug.lower()) == "".join(tokens)
    if share >= (0.1 if exact else 0.3):
        return f"{hits} of {len(jobs)} posts name '{' '.join(tokens)}'", ""
    return None, f"only {hits} of {len(jobs)} posts name '{' '.join(tokens)}'"


def parse_posted_after(value: Any, today: date) -> date | None:
    """A cutoff date from 'YYYY-MM-DD' or a number of days back ('90', '90d', '90 days'); raises ``ValueError`` on
    anything else."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    m = re.fullmatch(r"(\d{1,4})\s*(?:d|days?)?", s)
    if m:
        return today - timedelta(days=int(m.group(1)))
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        raise ValueError("posted_after must be a date YYYY-MM-DD or a number of days such as 90") from None


def iso_date(value: Any) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except ValueError:
        return None


def parse_posted_on(text: str | None, today: date) -> tuple[date | None, bool]:
    """(date, exact) from Workday's relative 'Posted N Days Ago' text. 'Posted 30+ Days Ago' gives
    ``(today - 30, False)``: the post is at least that old. Unparseable text gives ``(None, False)``."""
    s = (text or "").strip().lower()
    if "today" in s:
        return today, True
    if "yesterday" in s:
        return today - timedelta(days=1), True
    m = re.search(r"(\d+)\s*\+\s*days?", s)
    if m:
        return today - timedelta(days=int(m.group(1))), False
    m = re.search(r"(\d+)\s*days?", s)
    if m:
        return today - timedelta(days=int(m.group(1))), True
    return None, False


def date_verdict(posted: date | None, exact: bool, cutoff: date) -> str:
    """'keep', 'drop' or 'unknown' for a post against a posted_after cutoff. A post known only to be older than
    ``posted`` is dropped when that bound is already before the cutoff, and is otherwise unknown."""
    if posted is None:
        return "unknown"
    if exact:
        return "keep" if posted >= cutoff else "drop"
    return "drop" if posted < cutoff else "unknown"


def breakdown(jobs: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    """Top ``BREAKDOWN_TOP`` values of ``field`` over ``jobs``, with counts; ``[]`` when no job has one."""
    counts = Counter(j.get(field) for j in jobs if j.get(field))
    return [{"name": k, "count": v} for k, v in counts.most_common(BREAKDOWN_TOP)]


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    text = html_lib.unescape(text)
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()


def _job(
    title: Any, team: Any, department: Any, location: Any, published: Any, updated: Any, url: Any, text: str
) -> dict[str, Any]:
    return {
        "title": str(title or "").strip(),
        "team": str(team).strip() if team else None,
        "department": str(department).strip() if department else None,
        "location": str(location).strip() if location else None,
        "published": str(published) if published else None,
        "updated": str(updated) if updated else None,
        "url": str(url or ""),
        "text": text,
    }


def _ms_to_date(value: Any) -> str | None:
    if not isinstance(value, (int, float)) or value <= 0:
        return None
    return time.strftime("%Y-%m-%d", time.gmtime(value / 1000))


def parse_greenhouse(data: Any) -> list[dict[str, Any]]:
    jobs = []
    for j in data.get("jobs") or []:
        depts = ", ".join(d.get("name", "") for d in j.get("departments") or [])
        jobs.append(
            _job(
                j.get("title"),
                None,
                depts or None,
                (j.get("location") or {}).get("name"),
                j.get("first_published"),
                j.get("updated_at"),
                j.get("absolute_url"),
                _strip_html(j.get("content")),
            )
        )
    return jobs


def parse_lever(data: Any) -> list[dict[str, Any]]:
    jobs = []
    for j in data if isinstance(data, list) else []:
        cats = j.get("categories") or {}
        parts = [j.get("descriptionPlain") or _strip_html(j.get("description"))]
        for lst in j.get("lists") or []:
            parts.append(f"{lst.get('text', '')}: {_strip_html(lst.get('content'))}")
        parts.append(j.get("additionalPlain") or _strip_html(j.get("additional")))
        jobs.append(
            _job(
                j.get("text"),
                cats.get("team"),
                cats.get("department"),
                cats.get("location") or ", ".join(cats.get("allLocations") or []),
                _ms_to_date(j.get("createdAt")),
                None,
                j.get("hostedUrl"),
                re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip(),
            )
        )
    return jobs


def parse_ashby(data: Any) -> list[dict[str, Any]]:
    jobs = []
    for j in data.get("jobs") or []:
        if j.get("isListed") is False:
            continue
        locations = [j.get("location")] + [s.get("location") for s in j.get("secondaryLocations") or []]
        jobs.append(
            _job(
                j.get("title"),
                j.get("team"),
                j.get("department"),
                "; ".join(loc for loc in locations if loc),
                j.get("publishedAt"),
                None,
                j.get("jobUrl"),
                re.sub(r"\s+", " ", j.get("descriptionPlain") or _strip_html(j.get("descriptionHtml"))).strip(),
            )
        )
    return jobs


def parse_smartrecruiters(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The list endpoint carries no description, so only titles and labels are searchable."""
    jobs = []
    for j in postings:
        company = (j.get("company") or {}).get("identifier") or ""
        jobs.append(
            _job(
                j.get("name"),
                (j.get("function") or {}).get("label"),
                (j.get("department") or {}).get("label"),
                (j.get("location") or {}).get("fullLocation") or (j.get("location") or {}).get("city"),
                j.get("releasedDate"),
                None,
                f"https://jobs.smartrecruiters.com/{company}/{j.get('id')}",
                "",
            )
        )
    return jobs


def _word_stem(word: str) -> tuple[str, bool]:
    """(stem, ending unknown) of a lower-case word with a plural, -ing or -ed ending removed. "ending unknown" is true
    after cutting -ing or -ed, where a silent e may have gone too ("managing" from "manage")."""
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3], True
    if len(word) > 5 and word.endswith("ied"):
        return word[:-3] + "y", False
    if len(word) > 4 and word.endswith("ed") and not word.endswith("eed"):
        return word[:-2], True
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y", False
    if len(word) > 4 and re.search(r"(?:s|x|z|ch|sh)es$", word):
        return word[:-2], False
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1], False
    return word, False


def _word_pattern(word: str) -> str:
    """Regex for one keyword word and its simple inflections. Words under ``INFLECT_MIN_LETTERS`` letters, or with a
    digit or symbol, match exactly; a word written in capitals (an acronym such as "CRM") gains only a plural s."""
    if not word.isalpha() or len(word) < INFLECT_MIN_LETTERS:
        if word.isalpha() and word.isupper() and len(word) >= 2:
            return re.escape(word.lower()) + "s?"
        return re.escape(word.lower())
    if word.isupper():
        return re.escape(word.lower()) + "s?"
    stem, unknown = _word_stem(word.lower())
    if len(stem) < INFLECT_MIN_LETTERS - 1:
        return re.escape(word.lower())
    if re.search(r"[^aeiou]y$", stem):
        return re.escape(stem[:-1]) + "(?:y|ies|ied|ying)"
    if stem.endswith("e"):
        return re.escape(stem[:-1]) + "(?:e|es|ed|ing)"
    if unknown:
        return re.escape(stem) + "(?:e|es|ed|ing|s)?"
    return re.escape(stem) + "(?:s|es|ed|ing)?"


def keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Case-insensitive match for a keyword, its simple inflections and its hyphen or space variants: "data engineer"
    also matches "data-engineering". A letter or digit boundary is required only where the keyword starts or ends with
    one, so "Go" does not match "Google" while "C++" and ".NET" still match."""
    words = [w for w in re.split(r"[\s\-_]+", keyword.strip()) if w]
    if not words:
        words = [keyword]
    # Words join on a space, hyphen or underscore, never on nothing, so "data engineer" does not match "dataengineer".
    body = r"[\s\-_]+".join(_word_pattern(w) for w in words)
    first, last = words[0], words[-1]
    before = r"(?<![a-z0-9])" if first[:1].isalnum() else ""
    after = r"(?![a-z0-9])" if last[-1:].isalnum() else ""
    return re.compile(before + body + after, re.IGNORECASE)


def job_snippet(text: str, match: re.Match[str] | None) -> str:
    """``JOB_SNIPPET_CHARS`` of a job's text, centred on ``match`` when there is one."""
    if not text:
        return ""
    if match is None:
        return text[:JOB_SNIPPET_CHARS]
    half = (JOB_SNIPPET_CHARS - (match.end() - match.start())) // 2
    start = max(0, match.start() - half)
    end = min(len(text), start + JOB_SNIPPET_CHARS)
    return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")


def page_note(start: int, shown: int, matched: int) -> str | None:
    if shown >= matched and start == 0:
        return None
    if shown == 0:
        return f"page is past the last match; matched is {matched}"
    return f"showing {start + 1}-{start + shown} of {matched}; matched is the count"


def workday_api_base(ref: BoardRef) -> str:
    return f"https://{ref.host}/wday/cxs/{ref.slug}/{ref.site}"


def parse_workday_postings(data: dict[str, Any], ref: BoardRef, today: date) -> list[dict[str, Any]]:
    """Job dicts in the shape the other parsers produce; ``published`` is the date read from ``postedOn``."""
    jobs = []
    for p in data.get("jobPostings") or []:
        posted, exact = parse_posted_on(p.get("postedOn"), today)
        jobs.append(
            {
                "title": str(p.get("title") or "").strip(),
                "team": None,
                "department": None,
                "location": p.get("locationsText"),
                "published": posted.isoformat() if posted and exact else None,
                "posted_on": p.get("postedOn"),
                "updated": None,
                "url": ref.url + (p.get("externalPath") or ""),
                "text": "",
                "_posted": posted,
                "_exact": exact,
            }
        )
    return jobs


def workday_department_facet(facets: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]] | None:
    """(facet label, top values with counts) for the facet that groups jobs by function, if the site has one."""
    for f in facets or []:
        label = f"{f.get('facetParameter') or ''} {f.get('descriptor') or ''}".lower()
        values = [v for v in f.get("values") or [] if v.get("count") is not None]
        if values and any(w in label for w in _FAMILY_WORDS):
            top = sorted(values, key=lambda v: -int(v["count"]))[:BREAKDOWN_TOP]
            return (
                f.get("descriptor") or f.get("facetParameter") or "category",
                [{"name": v.get("descriptor"), "count": int(v["count"])} for v in top],
            )
    return None


def workday_total_estimate(facets: list[dict[str, Any]]) -> int:
    """Largest sum of counts over one top-level facet; reads past ``WORKDAY_TOTAL_CAP`` since each job has one value
    per facet."""
    best = 0
    for f in facets or []:
        counts = [int(v["count"]) for v in f.get("values") or [] if v.get("count")]
        best = max(best, sum(counts))
    return best


def _walk_facets(facets: list[dict[str, Any]], parent: str | None = None) -> Iterator[tuple[str | None, dict]]:
    for f in facets or []:
        param = f.get("facetParameter") or parent
        for v in f.get("values") or []:
            if "values" in v:
                yield from _walk_facets([v], param)
            else:
                yield param, v


def workday_location_facets(facets: list[dict[str, Any]], location: str) -> dict[str, list[str]]:
    """``appliedFacets`` for a location: the value named exactly ``location``, else every value of one facet whose
    name contains it. Only one facet parameter is applied, so a country and its cities are not both selected; ``{}``
    when nothing matches."""
    needle = location.strip().lower()
    by_param: dict[str, list[str]] = {}
    for param, v in _walk_facets(facets):
        if not param or "location" not in param.lower() or not v.get("id"):
            continue
        name = str(v.get("descriptor") or "").strip().lower()
        if needle and name == needle:
            # A value named exactly as asked (a country or city) covers every site in it.
            return {param: [v["id"]]}
        if needle and needle in name:
            by_param.setdefault(param, []).append(v["id"])
    if not by_param:
        return {}
    param = max(by_param, key=lambda p: len(by_param[p]))
    return {param: by_param[param]}


def workday_job_api_url(url: str) -> str | None:
    """The JSON detail endpoint for a public Workday posting URL, else ``None``."""
    m = _WORKDAY_JOB_URL.match((url or "").strip())
    if not m or m.group(3).lower() in NOT_A_SLUG:
        return None
    tenant = m.group(1).lower()
    host = f"{tenant}.{m.group(2).lower()}.myworkdayjobs.com"
    return f"https://{host}/wday/cxs/{tenant}/{m.group(3)}{m.group(4)}"


def workday_job_text(data: dict[str, Any]) -> tuple[str | None, str]:
    """(title, readable text) of a Workday job detail response."""
    info = data.get("jobPostingInfo") or {}
    title = info.get("title")
    organization = (data.get("hiringOrganization") or {}).get("name")
    head = [
        f"Title: {title}" if title else "",
        f"Location: {info.get('location')}" if info.get("location") else "",
        f"Posted: {info.get('startDate') or info.get('postedOn') or ''}".strip(),
        f"Time type: {info.get('timeType')}" if info.get("timeType") else "",
        f"Requisition: {info.get('jobReqId')}" if info.get("jobReqId") else "",
        f"Organization: {organization}" if organization else "",
    ]
    desc = info.get("jobDescription") or ""
    desc = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n", desc)
    desc = re.sub(r"(?s)<[^>]+>", " ", html_lib.unescape(desc))
    desc = re.sub(r"[ \t]+", " ", desc)
    desc = re.sub(r"\n\s*\n+", "\n\n", desc).strip()
    return title, "\n".join(h for h in head if h) + "\n\n" + desc
