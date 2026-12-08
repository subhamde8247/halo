"""search_job_board as the model sees it under ``tool_view`` v2, as gtm_bench's ``job_board_view`` builds it: the
model's v2 arguments become v1 calls to the recorded tool layer, and the v2 result is built from the board's whole job
list when one is at hand (a frozen copy, or the disk-cached board the live call read), else from the recorded v1
pages."""

import re
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

from halo.environments.tasks.gtm_research import frozen_boards, job_functions
from halo.environments.tasks.gtm_research import job_board_parsing as parsing
from halo.environments.tasks.gtm_research.disk_cache import DiskCache
from halo.environments.tasks.gtm_research.job_board_search import BOARD_CACHE
from halo.environments.tasks.gtm_research.tool_schemas import DEFAULT_PAGE_SIZE, MATCH_MODES, MAX_PAGE_SIZE

# A posted_after window shorter than this that matches nothing gets POSTED_AFTER_NOTE: models used it as an "as of"
# date.
SHORT_WINDOW_DAYS = 14
MAX_DAYS_BACK = 3650
BREAKDOWN_TOP = 10
POSTED_AFTER_FORMS = (
    "a date such as 2026-09-04, 2026-9-4, 'Sep 4 2026' or '4 September 2026', or a number of days back such as 90, "
    "'90d' or '12 weeks'"
)
POSTED_AFTER_NOTE = "posted_after filters by first-posted date; to see roles open on a date, omit it"
# Words a multi-word keyword drops before matching word by word; a keyword made only of them is matched as given.
STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "the",
        "of",
        "for",
        "in",
        "on",
        "to",
        "or",
        "with",
        "at",
        "&",
        "/",
        "-",
        "+",
    }
)
_MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ]
    )
    for m in names
}
_NUMERIC_DATE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[t\s].*)?")
_YEAR_MONTH = re.compile(r"(\d{4})[-/.](\d{1,2})")
_MONTH_FIRST = re.compile(r"([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})")
_DAY_FIRST = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\.?,?\s+(\d{4})")
_SPAN = re.compile(r"(\d{1,5})\s*(d|days?|w|wks?|weeks?|m|mos?|months?|y|yrs?|years?)?(?:\s+ago)?")
_SPAN_DAYS = {"d": 1, "w": 7, "m": 30, "y": 365}
# A cost-centre or org-code label: a number of three digits or more that is not a year, a short number set off by a
# dash or a bar ("Operations - 30", "Retail|201"), or a dotted unit code ("SU5.").
_CODE_NUMBER = re.compile(r"(?<![\d.])(?!(?:19|20)\d\d(?!\d))\d{3,}(?![\d.])")
_CODE_SEGMENT = re.compile(r"(?:^|[-|–]\s*)\d{1,2}\s*(?:$|[-|–])|(?:[-|–]\s*)\d{1,2}\s*$")
_UNIT_CODE = re.compile(r"\b[A-Z]{1,4}\d+\.")
# Labels naming a person: "Securiti_Nitin Ahuja", "Securiti_MohammedMaqsood", "(Rick's Team)", "Dr. Vernon Fanning".
_NAME_AFTER_UNDERSCORE = re.compile(r"_\s*(?:[A-Z][a-z]+[A-Z][a-z]+|[A-Z][a-z]+\s+[A-Z][a-z]+)")
_POSSESSIVE_TEAM = re.compile(r"\b[A-Z][a-z]+['’]s\s+team\b", re.IGNORECASE)
_TITLE_NAME = re.compile(r"\b(?:Dr|Prof)\.?\s+[A-Z][a-z]+")
_QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”")
V1_ARG_NAMES = ("company", "company_slug", "provider", "keyword", "location")
# v1 result keys v2 replaces or drops.
_V1_BODY_KEYS = (
    "keyword_matched_on",
    "total_jobs",
    "matched",
    "by_team",
    "by_department",
    "page",
    "page_size",
    "next_page",
    "jobs",
    "note",
    "cached",
    "frozen",
    "snapshot_date",
)
# Notes of a v1 result that describe v1's own paging and breakdowns.
_V1_ONLY_NOTES = re.compile(
    r"showing \d+-\d+ of \d+; matched is the count|page is past the last match; matched is \d+"
    r"|by_department counts are before the posted_after filter"
)


class PostedAfterError(ValueError):
    """posted_after is in no form v2 reads."""


def read_posted_after(value: Any) -> tuple[str | None, str | None]:
    """(the posted_after the v1 tool reads: YYYY-MM-DD or a day count, a note on how it was read). Raises
    PostedAfterError naming the accepted forms."""
    if value is None:
        return None, None
    raw = str(value).strip()
    s = raw.lower()
    if not s:
        return None, None
    m = _NUMERIC_DATE.fullmatch(s)
    if m:
        return _iso(raw, int(m[1]), int(m[2]), int(m[3])), None
    m = _MONTH_FIRST.fullmatch(s)
    if m and m[1] in _MONTHS:
        return _iso(raw, int(m[3]), _MONTHS[m[1]], int(m[2])), None
    m = _DAY_FIRST.fullmatch(s)
    if m and m[2] in _MONTHS:
        return _iso(raw, int(m[3]), _MONTHS[m[2]], int(m[1])), None
    m = _YEAR_MONTH.fullmatch(s)
    if m:
        day = _iso(raw, int(m[1]), int(m[2]), 1)
        return day, f"posted_after '{raw}' was read as {day}"
    m = _SPAN.fullmatch(s)
    if m:
        unit = (m[2] or "d")[0]
        days = int(m[1]) * _SPAN_DAYS[unit]
        if days > MAX_DAYS_BACK:
            return (
                str(MAX_DAYS_BACK),
                f"posted_after '{raw}' is more than {MAX_DAYS_BACK} days back, so {MAX_DAYS_BACK} days were used",
            )
        note = None if unit == "d" else f"posted_after '{raw}' was read as {days} days"
        return str(days), note
    raise PostedAfterError(f"posted_after '{raw[:40]}' is not a date or a number of days; pass {POSTED_AFTER_FORMS}")


def _iso(raw: str, year: int, month: int, day: int) -> str:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        raise PostedAfterError(f"posted_after '{raw[:40]}' is not a real date; pass {POSTED_AFTER_FORMS}") from None


def read_page_size(value: Any) -> tuple[int, str | None]:
    """(jobs listed per page, a note when the value was clamped or unreadable)."""
    if value is None or value == "":
        return DEFAULT_PAGE_SIZE, None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return (
            DEFAULT_PAGE_SIZE,
            f"page_size '{str(value)[:20]}' is not a number, so {DEFAULT_PAGE_SIZE} was used",
        )
    if n > MAX_PAGE_SIZE:
        return (
            MAX_PAGE_SIZE,
            f"page_size {n} is over the cap of {MAX_PAGE_SIZE}, so {MAX_PAGE_SIZE} were listed",
        )
    if n < 1:
        return 1, f"page_size {n} is under 1, so 1 was used"
    return n, None


def read_match(value: Any) -> tuple[str, str | None]:
    if value is None or value == "":
        return "any", None
    s = str(value).strip().lower()
    if s in MATCH_MODES:
        return s, None
    return (
        "any",
        f"match '{str(value)[:20]}' is not 'title' or 'any', so 'any' was used",
    )


def read_page(value: Any) -> int:
    try:
        return max(1, int(value or 1))
    except (TypeError, ValueError):
        return 1


def keyword_terms(keyword: str) -> list[str]:
    """The keyword's terms: each quoted phrase whole, every other word on its own, stop words dropped unless nothing
    else is left, repeats dropped."""
    phrases = [a or b for a, b in _QUOTED.findall(keyword)]
    rest = _QUOTED.sub(" ", keyword)
    words = [w.strip(",;:()[]") for w in rest.split()]
    words = [w for w in words if w]
    kept = [w for w in words if w.lower() not in STOP_WORDS]
    terms = [p.strip() for p in phrases if p.strip()] + (kept if kept or phrases else words)
    seen: set[str] = set()
    out = []
    for t in terms:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def _quote_all(terms: list[str]) -> str:
    return ", ".join(f'"{t}"' for t in terms)


def is_code_label(label: str) -> bool:
    """A cost-centre or org-code label, such as "4106 - PS Services Delivery Domestic" or "Operations - 30"."""
    if not any(len(w) >= 2 and w.isalpha() for w in re.split(r"[^A-Za-z]+", label)):
        return True
    return bool(_CODE_NUMBER.search(label) or _CODE_SEGMENT.search(label) or _UNIT_CODE.search(label))


def has_personal_name(label: str) -> bool:
    """Whether a label looks like it names a person; errs towards yes, since the label is then left out."""
    return bool(_NAME_AFTER_UNDERSCORE.search(label) or _POSSESSIVE_TEAM.search(label) or _TITLE_NAME.search(label))


def board_label(value: Any) -> str | None:
    """A board's department or team label as v2 shows it: None for a code or a label that may name a person."""
    label = " ".join(str(value or "").split())
    if not label or is_code_label(label) or has_personal_name(label):
        return None
    return label


def label_counts(jobs: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    counts = Counter(board_label(j.get(field)) for j in jobs)
    counts.pop(None, None)
    return [{"name": k, "count": v} for k, v in counts.most_common(BREAKDOWN_TOP)]


def _workday_posted(job: dict[str, Any], today: date) -> tuple[date | None, bool]:
    posted_on = job.get("posted_on")
    if posted_on and "+" in str(posted_on):
        return parsing.parse_posted_on(posted_on, today)
    posted = parsing.iso_date(job.get("published"))
    if posted is not None:
        return posted, True
    return parsing.parse_posted_on(posted_on, today)


def filter_jobs(
    jobs: list[dict[str, Any]],
    workday: bool,
    location: str | None,
    cutoff: date | None,
    today: date,
) -> tuple[list[dict[str, Any]], int, int]:
    """(jobs passing location and posted_after, undated kept, uncertain kept), as the v1 tool filters."""
    loc = location.lower() if location else None
    kept: list[dict[str, Any]] = []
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
            elif parsing.iso_date(job.get("published")) is None:
                undated += 1
            elif parsing.iso_date(job.get("published")) < cutoff:
                continue
        kept.append(job)
    return kept, undated, uncertain


def _text(value: Any) -> str:
    return str(value).strip() if value else ""


def match_jobs(
    jobs: list[dict[str, Any]], keyword: str | None
) -> tuple[list[tuple[dict[str, Any], bool, re.Match[str] | None]], str | None, str | None]:
    """([(job, keyword in title, first description hit)] for the jobs the keyword matches anywhere, how the keyword
    was read, a note when the all-words match fell back to any word)."""
    if not keyword:
        return [(j, True, None) for j in jobs], None, None
    terms = keyword_terms(keyword)
    patterns = [parsing.keyword_pattern(t) for t in terms]

    def scan(require_all: bool):
        found = []
        for job in jobs:
            title = _text(job.get("title"))
            labels = " ".join(_text(job.get(k)) for k in ("team", "department"))
            text = _text(job.get("text"))
            in_title = [bool(p.search(title)) for p in patterns]
            hits = [p.search(text) for p in patterns]
            anywhere = [
                t or h is not None or bool(p.search(labels)) for t, h, p in zip(in_title, hits, patterns, strict=True)
            ]
            ok = all if require_all else any
            if ok(anywhere):
                hit = next((h for h in hits if h is not None), None)
                found.append((job, ok(in_title), hit))
        return found

    if len(terms) == 1:
        quoted = bool(_QUOTED.search(keyword)) or " " in terms[0]
        how = f'"{terms[0]}" as one phrase' if quoted else f'"{terms[0]}" (also its plural and -ing/-ed forms)'
        return scan(True), how, None
    found = scan(True)
    how = f"all of {_quote_all(terms)}, in any order"
    if found:
        return found, how, None
    found = scan(False)
    if not found:
        return found, how, None
    return (
        found,
        f"any of {_quote_all(terms)}",
        (
            f"no job has all of {_quote_all(terms)}, so jobs with any of them are counted and listed; put a phrase "
            "in double quotes to match it exactly"
        ),
    )


def _job_item(job: dict[str, Any], in_title: bool, hit: re.Match[str] | None, workday: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "title": job.get("title"),
        "title_match": in_title,
        "board_department_label": board_label(job.get("department")),
        "board_team_label": board_label(job.get("team")),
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


def _listed_note(start: int, shown: int, total: int, count_name: str) -> str:
    if total == 0:
        return f"no jobs; {count_name} is 0"
    if shown == 0:
        return f"page is past the last job; {count_name} is {total}"
    return f"jobs {start + 1}-{start + shown} of {total} ({count_name})"


def search_jobs(
    jobs: list[dict[str, Any]],
    keyword: str | None,
    match: str,
    page: int,
    page_size: int,
    workday: bool,
) -> dict[str, Any]:
    """The v2 counts, label breakdowns and page for jobs that already passed location and posted_after."""
    found, how, fallback_note = match_jobs(jobs, keyword)
    matched_title = sum(1 for _, t, _ in found if t)
    # Title matches first, then the rest, each in board order.
    ordered = [f for f in found if f[1]] + [f for f in found if not f[1]]
    shown_set = [f for f in ordered if f[1]] if match == "title" else ordered
    start = (page - 1) * page_size
    items = shown_set[start : start + page_size]
    counted = [j for j, _, _ in found]
    count_name = "matched_title" if match == "title" else "matched_any"
    return {
        "keyword_interpreted_as": how,
        "matched_title": matched_title,
        "matched_any": len(found),
        "by_board_department_label": label_counts(counted, "department"),
        "by_board_team_label": label_counts(counted, "team"),
        "page": page,
        "page_size": page_size,
        "next_page": page + 1 if start + page_size < len(shown_set) else None,
        "listed": _listed_note(start, len(items), len(shown_set), count_name)
        + ("; title matches first" if match == "any" and keyword and items else ""),
        "jobs": [_job_item(j, t, h, workday) for j, t, h in items],
        "_notes": [n for n in (fallback_note,) if n],
    }


# ---------------------------------------------------------------------------
# Where the board's whole job list comes from
# ---------------------------------------------------------------------------


class BoardJobs:
    """result -> the board's whole job list behind a v1 search_job_board result, or None. A frozen answer reads its
    frozen copy; a live hosted-board answer reads the disk-cached board the live call itself read, used only when it
    agrees with the result (same total, every listed job in it), so a replayed result never meets another day's
    board."""

    def __init__(
        self,
        frozen: frozen_boards.FrozenBoards | None = None,
        cache: DiskCache | None = None,
    ):
        self.frozen = frozen
        self.cache = cache

    def __call__(self, result: dict[str, Any]) -> dict[str, Any] | None:
        board = result.get("board")
        if not isinstance(board, dict) or not board.get("provider"):
            return None
        ref = parsing.BoardRef.from_dict(board)
        if result.get("frozen"):
            if self.frozen is None:
                return None
            rec = self.frozen.index.boards.get(frozen_boards.board_key(ref))
            if rec is None:
                return None
            return {
                "jobs": list(rec.get("jobs") or []),
                "today": frozen_boards.snapshot_day(rec),
            }
        if self.cache is None or ref.provider == "workday":
            return None
        if ref.provider == "smartrecruiters" and result.get("keyword"):
            # Its keyword search is SmartRecruiters' own over descriptions this copy does not hold.
            return None
        rec = self.cache.get(BOARD_CACHE, f"{ref.provider}|{ref.slug.lower()}")
        if not isinstance(rec, dict) or not isinstance(rec.get("jobs"), list):
            return None
        jobs = rec["jobs"]
        if int(rec.get("total") or len(jobs)) != result.get("total_jobs"):
            return None
        urls = {j.get("url") for j in jobs}
        if any(j.get("url") not in urls for j in result.get("jobs") or []):
            return None
        return {"jobs": jobs, "today": datetime.now(UTC).date()}


# ---------------------------------------------------------------------------
# The v2 call
# ---------------------------------------------------------------------------


def _v1_notes(result: dict[str, Any]) -> list[str]:
    """The v1 result's notes that still hold under v2; its paging and breakdown notes are v1's own."""
    note = _V1_ONLY_NOTES.sub("", str(result.get("note") or ""))
    return [n for n in note.split("; ") if n.strip()]


def _error_view(args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    if str(result.get("error") or "").startswith("no job board found"):
        return {
            **result,
            "hint": parsing.board_not_found_hint(str(args.get("company") or ""), result),
        }
    return result


def search_job_board_v2(
    args: dict[str, Any],
    call: Callable[[dict[str, Any]], dict[str, Any]],
    board_jobs: Callable[[dict[str, Any]], dict[str, Any] | None],
    function_filter: bool = False,
) -> dict[str, Any]:
    """search_job_board under tool_view v2. `call` runs the v1 tool (snapshot, frozen and live layers) on v1
    arguments; `board_jobs` gives a v1 result's whole job list when one is at hand. With `function_filter`, a
    `function` argument keeps only jobs whose title job_functions' rule puts in that function, after location and
    posted_after and before the keyword; without it `function` is ignored and the result is as before."""
    notes: list[str] = []
    head = {
        "company": " ".join(str(args.get("company") or "").split()) or None,
        "company_slug": str(args.get("company_slug") or "").strip() or None,
    }
    try:
        posted_after, note = read_posted_after(args.get("posted_after"))
    except PostedAfterError as exc:
        return {**head, "error": str(exc)}
    function = None
    function_part: dict[str, Any] = {}
    if function_filter and args.get("function") not in (None, ""):
        function = job_functions.read_function(args.get("function"))
        if function is None:
            return {
                **head,
                "error": f"function '{str(args.get('function'))[:40]}' is not one of "
                f"{', '.join(job_functions.JOB_FUNCTIONS)}",
            }
    notes += [note] if note else []
    page_size, note = read_page_size(args.get("page_size"))
    notes += [note] if note else []
    match, note = read_match(args.get("match"))
    notes += [note] if note else []
    page = read_page(args.get("page"))
    v1_args = {k: args[k] for k in V1_ARG_NAMES if args.get(k) is not None}
    if posted_after is not None:
        v1_args["posted_after"] = posted_after
    first = call({**v1_args, "page": 1})
    if "error" in first:
        return _error_view(args, first)
    keyword = first.get("keyword")
    cutoff = parsing.iso_date(first.get("posted_after"))
    source = board_jobs(first)
    workday = first.get("provider") == "workday"
    if source is not None:
        today = source["today"]
        kept, undated, uncertain = filter_jobs(source["jobs"], workday, first.get("location"), cutoff, today)
        if function is not None:
            kept = [j for j in kept if job_functions.title_in_function(function, j.get("title"))]
            function_part = {
                "function": function,
                "matched_function": len(kept),
                "function_rule": job_functions.function_rule(function),
            }
        body = search_jobs(kept, keyword, match, page, page_size, workday)
        notes += body.pop("_notes")
        if undated and cutoff is not None:
            notes.append(f"{undated} jobs carry no posting date and were kept")
        if uncertain:
            notes.append(
                f"{uncertain} kept jobs have uncertain dates because Workday gives only relative dates such as "
                "'Posted 30+ Days Ago'; the counts are upper bounds"
            )
        notes += _v1_notes(first)
        matched_any = body["matched_any"]
    else:
        today = frozen_boards.snapshot_day(first) if first.get("snapshot_date") else datetime.now(UTC).date()
        body, more_notes = _recorded_view(first, v1_args, call, keyword, match, page, page_size)
        notes += more_notes
        matched_any = body["matched_any"]
        if function is not None:
            function_part = {
                "function": function,
                "matched_function": None,
                "function_rule": job_functions.function_rule(function),
            }
            notes.append(
                "function was not applied: this board's whole job list is not at hand, so matched_function is null "
                "and the counts and jobs are unfiltered"
            )
    if cutoff is not None and matched_any == 0 and (today - cutoff) < timedelta(days=SHORT_WINDOW_DAYS):
        notes.append(POSTED_AFTER_NOTE)
    out = {k: v for k, v in first.items() if k not in _V1_BODY_KEYS}
    out.update(
        {
            "keyword_matched_on": first.get("keyword_matched_on"),
            "match": match,
            "total_jobs": first.get("total_jobs"),
            **function_part,
            **body,
            "note": "; ".join(notes) or None,
            "cached": first.get("cached"),
        }
    )
    for k in ("frozen", "snapshot_date"):
        if k in first:
            out[k] = first[k]
    return out


def _recorded_counts(value: Any) -> list[dict[str, Any]]:
    """A v1 breakdown (a list of {name, count}, or a {name: count} map in older recordings) with v2's labels."""
    pairs = (
        value.items()
        if isinstance(value, dict)
        else [(b.get("name"), b.get("count")) for b in value or [] if isinstance(b, dict)]
    )
    return [{"name": board_label(n), "count": c} for n, c in pairs if board_label(n)]


def _recorded_view(
    first: dict[str, Any],
    v1_args: dict[str, Any],
    call: Callable[[dict[str, Any]], dict[str, Any]],
    keyword: str | None,
    match: str,
    page: int,
    page_size: int,
) -> tuple[dict[str, Any], list[str]]:
    """The v2 body from recorded v1 pages, when the board's job list is not at hand (Workday, or a replayed result):
    v2's page steps through the v1 pages, and counts the v1 pages cannot give are None."""
    notes: list[str] = []
    workday = first.get("provider") == "workday"
    size = int(first.get("page_size") or parsing.WORKDAY_PAGE_SIZE)
    matched = int(first.get("matched") or 0)
    start = (page - 1) * page_size
    end = start + page_size
    pages: dict[int, dict[str, Any]] = {1: first}
    window: list[dict[str, Any]] = []
    last = min(end, matched) - 1
    for p in range(start // size + 1, last // size + 2 if start < matched else 0):
        if p not in pages:
            got = call({**v1_args, "page": p})
            if "error" in got:
                notes.append(f"jobs on v1 page {p} could not be read: {str(got['error'])[:120]}")
                break
            pages[p] = got
        jobs = pages[p].get("jobs") or []
        lo = max(0, start - (p - 1) * size)
        hi = min(len(jobs), end - (p - 1) * size)
        window += jobs[lo:hi]
    all_on_first = first.get("next_page") is None and matched <= len(first.get("jobs") or [])
    title_pattern = parsing.keyword_pattern(keyword) if keyword else None
    matched_title: int | None
    if not keyword:
        matched_title = matched
    elif all_on_first and title_pattern is not None:
        matched_title = sum(1 for j in first.get("jobs") or [] if title_pattern.search(_text(j.get("title"))))
    else:
        matched_title = None
        notes.append(
            "matched_title is null: only one page of this board's matches was read; page through or narrow the "
            "keyword to count title matches"
        )
    if match == "title" and title_pattern is not None:
        window = [j for j in window if title_pattern.search(_text(j.get("title")))]
        notes.append("match 'title' filtered this page's jobs only: the board's own search reads whole postings")
    if keyword and len(keyword_terms(keyword)) > 1:
        how = (
            "Workday's own search over the whole posting; it can match any word of a multi-word keyword"
            if workday
            else f'"{keyword}" as one phrase: this board\'s full job list was not at hand to match the words '
            "separately; search each word on its own if this finds nothing"
        )
    elif keyword:
        how = f'"{keyword}" (also its plural and -ing/-ed forms)'
    else:
        how = None
    items = []
    for job in window:
        in_title = bool(title_pattern.search(_text(job.get("title"))) if title_pattern else True)
        item = {
            "title": job.get("title"),
            "title_match": in_title,
            "board_department_label": board_label(job.get("department")),
            "board_team_label": board_label(job.get("team")),
            "location": job.get("location"),
            "published": job.get("published"),
        }
        if workday:
            item["posted_on"] = job.get("posted_on")
        else:
            item["updated"] = job.get("updated")
        item["url"] = job.get("url")
        item["snippet"] = job.get("snippet")
        items.append(item)
    by_department = _recorded_counts(first.get("by_department"))
    by_team = _recorded_counts(first.get("by_team"))
    if workday and first.get("posted_after"):
        notes.append("by_board_department_label counts are Workday's own, before the posted_after filter")
    total = matched
    next_page = page + 1 if end < total and window else None
    body = {
        "keyword_interpreted_as": how,
        "matched_title": matched_title,
        "matched_any": matched,
        "by_board_department_label": by_department,
        "by_board_team_label": by_team,
        "page": page,
        "page_size": page_size,
        "next_page": next_page,
        "listed": _listed_note(start, len(window), total, "matched_any"),
        "jobs": items,
    }
    notes += _v1_notes(first)
    return body, notes
