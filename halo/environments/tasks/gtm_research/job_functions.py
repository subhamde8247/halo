"""search_job_board's opt-in ``function`` filter: a fixed title rule per job function that reads only a job's title.
Standard library only."""

import re

# The ``function`` values the model may pass, and the analysis's key for each.
FUNCTION_KEYS = {
    "software_data": "swd",
    "sales": "sales",
    "marketing": "mkt",
    "finance": "fin",
    "hr": "hr",
    "legal": "legal",
}
JOB_FUNCTIONS = tuple(FUNCTION_KEYS)
# Names this version of the rule in each filtered result, so a recorded trace says which patterns counted its jobs.
FUNCTION_RULE_VERSION = "title_rule_v1"

_I = re.IGNORECASE
# Copied as they stand from the hiring-tool analysis in halo-gtm (runs_modal/analysis_hiring_tool/analyze.py: TITLE_RE,
# TITLE_EXCL and title_fn), where they reproduced the extracted hiring tasks' labels within the count gate for 82% of
# companies against 38% for keyword search. Frozen: tuning them against task gold would leak the labels into the tool.
_TITLE_RE = {
    "swd": re.compile(
        r"\b(software|swe|sde|sdet|backend|back[- ]end|front[- ]?end|full[- ]?stack|web|mobile|ios|android|platform|"
        r"devops|dev ops|site reliability|sre|cloud|infrastructure|data|ml|machine learning|ai|security|application|"
        r"qa|quality assurance|test|automation|systems? software|firmware|embedded software|database|analytics?)\b.*"
        r"\b(engineer|engineering|developer|architect|scientist|analyst|administrator|lead|manager)\b"
        r"|\b(developer|programmer|data scien\w*|data analyst|analytics|machine learning|sre|sdet|dba|"
        r"software engineer\w*|devops)\b"
        r"|\b(engineer|engineering)\b",
        _I,
    ),
    "sales": re.compile(
        r"\b(sales|account executive|\bae\b|account manager|business development|bdr|sdr|presales|pre-sales|"
        r"solutions? engineer|solutions? consultant|sales engineer|partner manager|channel manager|key account|"
        r"inside sales|territory|commercial manager|revenue)\b",
        _I,
    ),
    "mkt": re.compile(
        r"\b(marketing|marketer|brand|content|communications?|comms|pr|public relations|social media|community|"
        r"growth|demand gen\w*|seo|sem|copywriter|events?|product marketing|campaign)\b",
        _I,
    ),
    "fin": re.compile(
        r"\b(accountant|accounting|finance|financial|fp&a|fpa|treasury|tax|audit\w*|controller|billing|"
        r"accounts payable|accounts receivable|bookkeep\w*|revenue accountant|cfo)\b",
        _I,
    ),
    "hr": re.compile(
        r"\b(recruit\w*|talent|hr|hrbp|human resources|people (ops|operations|partner|business partner|team|"
        r"experience)|compensation|benefits|payroll|learning (and|&) development|l&d|hris|total rewards)\b",
        _I,
    ),
    "legal": re.compile(
        r"\b(legal|counsel|attorney|lawyer|paralegal|compliance|regulatory|licensing|privacy|contracts? manager|"
        r"general counsel)\b",
        _I,
    ),
}
# Engineering titles outside software and data: hardware, field, sales-side and trades.
_TITLE_EXCL = {
    "swd": re.compile(
        r"\b(sales|solutions?|presales|pre-sales|field|customer|support|mechanical|electrical|civil|hardware|asic|"
        r"rf|analog|process|manufacturing|chemical|structural|facilities|maintenance|construction|design verification|"
        r"physical design|layout|optical|photonics|mechanic|technician|hvac|quality engineer|validation)\b",
        _I,
    ),
}
# An excluded title still counts when it names software or data outright ("Field Software Engineer"), unless it is a
# sales-side one.
_EXCL_KEEP = re.compile(r"\b(software|data|ml|machine learning|devops|sre|backend|front[- ]?end|full[- ]?stack)\b", _I)
_EXCL_KEEP_UNLESS = re.compile(r"\b(sales|solutions?|presales)\b", _I)


def read_function(value: object) -> str | None:
    """The ``function`` value as one of :data:`JOB_FUNCTIONS`, or None when it is none of them."""
    s = str(value or "").strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_")
    return s if s in FUNCTION_KEYS else None


def title_in_function(function: str, title: str | None) -> bool:
    """Whether a job titled ``title`` is in ``function`` (one of :data:`JOB_FUNCTIONS`) by the frozen title rule."""
    key = FUNCTION_KEYS[function]
    title = title or ""
    if not _TITLE_RE[key].search(title):
        return False
    excluded = _TITLE_EXCL.get(key)
    if excluded is not None and excluded.search(title):
        return bool(_EXCL_KEEP.search(title)) and not _EXCL_KEEP_UNLESS.search(title)
    return True


def function_rule(function: str) -> str:
    """The short name a filtered result gives its rule, e.g. ``title_rule_v1:software_data``."""
    return f"{FUNCTION_RULE_VERSION}:{function}"
