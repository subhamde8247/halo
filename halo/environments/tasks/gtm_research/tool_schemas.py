"""The three research tools' names, JSON-schema parameters and model-facing descriptions, as gtm_bench advertises
them, the repair of a tool name a model wrote with leaked channel text, and the test for a tool call leaked into a
reply's text. Standard library only."""

import json
import re
from dataclasses import dataclass
from typing import Any

from halo.environments.tasks.gtm_research.job_functions import JOB_FUNCTIONS

WEB_SEARCH = "web_search"
FETCH_PAGE = "fetch_page"
SEARCH_JOB_BOARD = "search_job_board"
TOOL_NAMES = (WEB_SEARCH, FETCH_PAGE, SEARCH_JOB_BOARD)

MAX_SEARCH_RESULTS = 8
# What gtm_bench's fetch_page returns per call; recorded snapshots are cut at this grid.
SOURCE_PAGE_CHARS = 6000
MAX_PDF_PAGES = 40
JOB_BOARD_PROVIDERS = ("greenhouse", "lever", "ashby", "smartrecruiters", "workday")
# Which version of the tool outputs the model sees, as gtm_bench's GTM_BENCH_TOOL_VIEW names it. v1 is every output
# before the switch existed, byte for byte, so recorded runs and snapshots replay unchanged.
TOOL_VIEWS = ("v1", "v2")
DEFAULT_TOOL_VIEW = "v2"
# search_job_board under v2: jobs listed per call unless the model passes page_size (the v1 view listed 8), the cap,
# and the match modes.
DEFAULT_PAGE_SIZE = 8
MAX_PAGE_SIZE = 25
MATCH_MODES = ("any", "title")

_LEAKED_TOKEN = re.compile(r"<\|.*$", re.DOTALL)
# Harmony's call framing in a reply's text: the recipient header, the call terminator, or a commentary channel header.
_LEAKED_CALL_MARKERS = re.compile(r"to=functions\.\w|<\|call\|>|<\|channel\|>\s*commentary", re.IGNORECASE)
# The keys a tool call written as a JSON object names its tool and its arguments under.
_CALL_NAME_KEYS = ("name", "tool", "recipient", "function")
_CALL_ARGUMENT_KEYS = ("arguments", "parameters", "args", "input")


@dataclass(frozen=True)
class ToolOutputLimits:
    """How much of each tool result the model reads; the full result is what a snapshot records. ``page_chars`` is the
    text a fetch_page call returns, ``search_snippet_chars`` each search snippet, ``job_board_jobs`` the jobs one
    search_job_board call lists and ``job_snippet_chars`` each listed job's snippet."""

    page_chars: int = 3000
    search_snippet_chars: int = 240
    job_board_jobs: int = 8
    job_snippet_chars: int = 150

    def __post_init__(self) -> None:
        if not 0 < self.page_chars <= SOURCE_PAGE_CHARS:
            raise ValueError(f"page_chars must be in 1..{SOURCE_PAGE_CHARS}, got {self.page_chars!r}")
        for name in ("search_snippet_chars", "job_board_jobs", "job_snippet_chars"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


# fetch_page's offset, worded as gtm_bench's TOOL_SPECS word it; "more from offset" is how a shortened result shows it.
FETCH_PAGE_OFFSET_DESCRIPTION = (
    "Character offset to start reading from. Default 0. To read further into a long page, pass the previous "
    "result's next_offset (a shortened earlier result shows it as 'more from offset N')."
)


# Parameter schemas exactly as gtm_bench's TOOL_SPECS declare them: snapshot keys read their property names.
TOOL_PARAMETERS: dict[str, dict[str, Any]] = {
    WEB_SEARCH: {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_SEARCH_RESULTS,
                "description": f"Number of results, 1 to {MAX_SEARCH_RESULTS}.",
            },
        },
        "required": ["query"],
    },
    FETCH_PAGE: {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Absolute http or https URL."},
            "offset": {
                "type": "integer",
                "minimum": 0,
                "description": FETCH_PAGE_OFFSET_DESCRIPTION,
            },
            "render": {
                "type": "boolean",
                "description": "Load the page in a browser and run its JavaScript before extracting text. Default "
                "false; the tool already does this when a plain fetch comes back blocked or empty.",
            },
        },
        "required": ["url"],
    },
    SEARCH_JOB_BOARD: {
        "type": "object",
        "properties": {
            "company": {
                "type": "string",
                "description": "The company's name or domain, e.g. 'Stripe' or 'stripe.com'. A careers page or job "
                "board URL also works.",
            },
            "company_slug": {
                "type": "string",
                "description": "Optional override: a Greenhouse, Lever, Ashby or SmartRecruiters board slug, e.g. "
                "'stripe' from boards.greenhouse.io/stripe.",
            },
            "provider": {
                "type": "string",
                "enum": ["auto", *JOB_BOARD_PROVIDERS],
                "description": "Optional: only look for a board on this provider. Default 'auto'.",
            },
            "keyword": {
                "type": "string",
                "description": "Word or phrase to match in the title, team, department or description, e.g. "
                "'Snowflake' or 'data engineer'. The result's keyword_matched_on says what was searched.",
            },
            "location": {
                "type": "string",
                "description": "Keep only jobs whose location contains this text, e.g. 'London'.",
            },
            "posted_after": {
                "type": "string",
                "description": "Keep only jobs posted on or after this date: YYYY-MM-DD, or a number of days back "
                "such as 90.",
            },
            "page": {"type": "integer", "minimum": 1, "description": "Results page, starting at 1."},
        },
        "required": ["company"],
    },
}


# search_job_board's v2 description and parameters, word for word as gtm_bench's job_board_view words them.
JOB_BOARD_DESCRIPTION_V2 = (
    "Find a company's public job board (Greenhouse, Lever, Ashby, SmartRecruiters or Workday) and search its open "
    "jobs. Pass the company's name or domain, or its careers page or board URL; the result says which board it used "
    "and how it found it. total_jobs is every open job on the board. matched_title counts jobs whose title has the "
    "keyword: use it for how many X roles are open. matched_any also counts jobs that name the keyword in a board "
    "label or the description: use it for whether the company works with a technology. A keyword of several words "
    "matches jobs that have all of them in any order (any of them when no job has all); put a phrase in double "
    "quotes to match it exactly; keyword_interpreted_as says how it was read. by_board_department_label and "
    "by_board_team_label count the matched_any jobs by the board's own filing labels; these are not team names, and "
    "the hiring team is named in the posting text. Jobs are listed page_size at a time (default 8, at most 25), "
    "title matches first; if next_page is not null, call again with that page. posted_after filters by first-posted "
    "date; to see roles open on a date, omit it. Fetch a job's url to read the whole post."
)
_JOB_BOARD_PARAMETER_DESCRIPTIONS_V2 = {
    "keyword": (
        "Word or words to match in the title, board labels or description, e.g. 'Snowflake' or 'data engineer' "
        "(all words, any order). Put a phrase in double quotes to match it exactly."
    ),
    "posted_after": (
        "Keep only jobs first posted on or after this date, e.g. 2026-09-04 or 'Sep 4 2026', or a number of days "
        "back such as 90. It is not an 'as of' date."
    ),
    "page": "Page of the listed jobs, starting at 1.",
}
_JOB_BOARD_EXTRA_PARAMETERS_V2: dict[str, dict[str, Any]] = {
    "page_size": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_PAGE_SIZE,
        "description": f"Jobs listed per page, 1 to {MAX_PAGE_SIZE}. Default {DEFAULT_PAGE_SIZE}.",
    },
    "match": {
        "type": "string",
        "enum": list(MATCH_MODES),
        "description": (
            "Which jobs to list and page through: 'any' (keyword in the title, a board label or the description; "
            "title matches first) or 'title' (keyword in the title). Both counts are always returned. Default 'any'."
        ),
    },
}


# search_job_board's opt-in ``function`` argument (v2 only), and the sentence it adds to the tool's description.
JOB_BOARD_FUNCTION_PARAMETER: dict[str, Any] = {
    "type": "string",
    "enum": list(JOB_FUNCTIONS),
    "description": (
        "Optional: keep only jobs whose title is in this function, by a fixed title rule: software_data (software, "
        "data, analytics and other engineering roles, not hardware or field engineering), sales, marketing, "
        "finance, hr (recruiting and people roles) or legal. Applied after location and posted_after and before "
        "keyword."
    ),
}
JOB_BOARD_FUNCTION_DESCRIPTION = (
    " With function, matched_function counts the jobs whose title is in that function (function_rule names the "
    "rule), and the counts, labels and listed jobs cover only those."
)


# fetch_page's words with browser rendering off: the property stays, so call shapes and snapshot keys are unchanged, but
# neither the description nor the render argument promises a browser load that never happens.
FETCH_PAGE_RENDER_OFF_RENDER_DESCRIPTION = "Has no effect in this setup: there is no browser, so every fetch is plain."
FETCH_PAGE_RENDER_OFF_SENTENCES = (
    "There is no browser here: a page that needs JavaScript, blocks automated requests or is a PDF may come back "
    "empty or as an error, and fetching the same url again will not help."
)


def _render_off_parameters(parameters: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    page = parameters[FETCH_PAGE]
    render = {**page["properties"]["render"], "description": FETCH_PAGE_RENDER_OFF_RENDER_DESCRIPTION}
    return {**parameters, FETCH_PAGE: {**page, "properties": {**page["properties"], "render": render}}}


def tool_parameters(
    tool_view: str, function_filter: bool = False, render_fallback: bool = True
) -> dict[str, dict[str, Any]]:
    """The parameter schemas the model is shown: ``TOOL_PARAMETERS`` under v1; under v2 search_job_board's reworded
    and joined by ``page_size`` and ``match``, and by ``function`` when ``function_filter``. ``render_fallback`` false
    describes fetch_page's ``render`` as having no effect. Snapshot keys always read ``TOOL_PARAMETERS``."""
    if not render_fallback:
        return _render_off_parameters(tool_parameters(tool_view, function_filter))
    if tool_view == "v1":
        return TOOL_PARAMETERS
    board = TOOL_PARAMETERS[SEARCH_JOB_BOARD]
    props = {
        k: {**spec, "description": _JOB_BOARD_PARAMETER_DESCRIPTIONS_V2[k]}
        if k in _JOB_BOARD_PARAMETER_DESCRIPTIONS_V2
        else spec
        for k, spec in board["properties"].items()
    }
    extra = {**_JOB_BOARD_EXTRA_PARAMETERS_V2}
    if function_filter:
        extra["function"] = JOB_BOARD_FUNCTION_PARAMETER
    v2_board = {**board, "properties": {**props, **extra}}
    return {**TOOL_PARAMETERS, SEARCH_JOB_BOARD: v2_board}


def tool_descriptions(
    limits: ToolOutputLimits, tool_view: str = "v1", function_filter: bool = False, render_fallback: bool = True
) -> dict[str, str]:
    """gtm_bench's descriptions with the sizes the model actually reads; v2 rewords search_job_board's,
    ``function_filter`` adds what its ``function`` argument returns, and ``render_fallback`` false ends fetch_page's
    with :data:`FETCH_PAGE_RENDER_OFF_SENTENCES` in place of the browser load, and names no PDF reading, since a PDF's
    text comes only from a render."""
    reads = (
        f"a web page, PDF or JSON document over http(s) and return its main text (a PDF's first {MAX_PDF_PAGES} "
        "pages; JSON pretty-printed)"
        if render_fallback
        else "a web page or JSON document over http(s) and return its main text (JSON pretty-printed)"
    )
    fetch_head = (
        f"Fetch {reads}, {limits.page_chars} characters at a time from offset. If next_offset is not null, call "
        "again with that offset to read further. It cannot search within a page, and fetching the same url and "
        "offset again returns the same text. "
    )
    fetch_tail = (
        "A page that comes back blocked, empty or as a JavaScript shell is loaded in a browser automatically and "
        "marked auto_rendered; render=true forces the browser load."
        if render_fallback
        else FETCH_PAGE_RENDER_OFF_SENTENCES
    )
    descriptions = {
        WEB_SEARCH: "Search the web. Returns up to max_results results, each with title, url and snippet.",
        FETCH_PAGE: fetch_head + fetch_tail,
        SEARCH_JOB_BOARD: (
            "Find a company's public job board (Greenhouse, Lever, Ashby, SmartRecruiters or Workday) and search its "
            "open jobs. Pass the company's name or domain; the tool finds the board and returns which board it used "
            "and how it found it. Returns total_jobs (all open jobs on the board), matched (jobs that pass every "
            "filter; this is the count), by_team and by_department counts over the matched jobs, and one page of "
            f"matches (25 per page, 20 on Workday; the first {limits.job_board_jobs} of the page are listed) with "
            "title, team, department, location, posting date, url and a snippet. If next_page is not null, call "
            "again with that page. Fetch a job's url to read the whole post."
        ),
    }
    if tool_view == "v2":
        descriptions[SEARCH_JOB_BOARD] = JOB_BOARD_DESCRIPTION_V2 + (
            JOB_BOARD_FUNCTION_DESCRIPTION if function_filter else ""
        )
    return descriptions


def canonical_tool_name(name: str) -> str | None:
    """The tool a model meant when its name carries leaked text (``web_searchcommentary``,
    ``fetch_page<|channel|>commentary``, ``functions.fetch_page``), or ``None`` when no single tool name fits."""
    if name in TOOL_NAMES:
        return name
    cleaned = _LEAKED_TOKEN.sub("", str(name or "")).strip().lower()
    cleaned = cleaned.removeprefix("functions.").removeprefix("to=functions.")
    if cleaned in TOOL_NAMES:
        return cleaned
    candidates = [n for n in TOOL_NAMES if cleaned.startswith(n)]
    return candidates[0] if len(candidates) == 1 else None


def _is_call_object(value: Any) -> bool:
    """A JSON value shaped like a tool call: an object naming a known tool beside its arguments, an OpenAI
    ``{"function": {...}}`` wrapper or ``tool_calls`` list of such, or a list of them."""
    if isinstance(value, list):
        return bool(value) and all(_is_call_object(item) for item in value)
    if not isinstance(value, dict):
        return False
    if isinstance(value.get("tool_calls"), list):
        return _is_call_object(value["tool_calls"])
    if isinstance(value.get("function"), dict):
        return _is_call_object(value["function"])
    named = any(isinstance(value.get(k), str) and canonical_tool_name(value[k]) for k in _CALL_NAME_KEYS)
    return named and any(k in value for k in _CALL_ARGUMENT_KEYS)


def is_leaked_tool_call(text: str | None) -> bool:
    """Whether a reply's text is a tool call the server's parser let through as text: harmony call framing anywhere in
    it, or the whole reply (code fences aside) one JSON tool call."""
    text = str(text or "")
    if _LEAKED_CALL_MARKERS.search(text):
        return True
    body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not body.startswith(("{", "[")):
        return False
    try:
        return _is_call_object(json.loads(body))
    except ValueError:
        return False
