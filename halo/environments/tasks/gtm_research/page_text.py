"""A fetched response as fetch_page's cacheable page record: the main text of an HTML page (an lxml extractor in place
of gtm_bench's trafilatura), pretty-printed JSON, plain text, or an error; and the rule that says a plain fetch's
record looks blocked, empty or like a JavaScript shell, so a browser render may do better; and the rule that names a
page that answered HTTP 200 with a bot challenge or a "not found" page instead of the content."""

import json
import re
from typing import Any

import lxml.html
from lxml import etree

from halo.environments.tasks.gtm_research.safe_fetch import (
    MAX_JSON_BYTES,
    MAX_PDF_BYTES,
    PDF_CONTENT_TYPE,
    is_json_type,
)

TEXT_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
# Statuses that bot protection answers with; a browser render often gets through.
AUTO_RENDER_STATUSES = frozenset({403, 429, 999})
# Main text shorter than this is treated as an empty page.
NEAR_EMPTY_CHARS = 200
# A page this short that asks for JavaScript is a client-rendered shell.
JS_SHELL_MAX_CHARS = 2000
# A landmark (<main>, <article>, [role=main]) is the page's text when it holds more than this share of the body's.
MAIN_TEXT_MIN_SHARE = 0.5

# What ``find_page_problem`` names a page that answered with something other than its content.
BOT_CHALLENGE = "bot_challenge"
SOFT_404 = "soft_404"
# fetch_page's error and hint for each kind.
PAGE_PROBLEM_ERRORS = {
    BOT_CHALLENGE: (
        "blocked: the site answered with a bot challenge page, not the content",
        "this site blocks automated reads; look for the same facts on another site (a news article, a press release, "
        "the company's own pages) or in web_search snippets",
    ),
    SOFT_404: (
        "not found: the page says it does not exist (HTTP 200 soft 404)",
        "the URL is wrong or the page was taken down; find the right URL with web_search instead of guessing one",
    ),
}
# A challenge or "not found" page is short; a longer page that mentions one is content about it.
PROBLEM_PAGE_MAX_CHARS = 6000
# A line this long is prose, not a page's "not found" heading.
PROBLEM_HEADING_MAX_CHARS = 80

_JS_SHELL_RE = re.compile(
    r"enable javascript|javascript is (?:disabled|required|not enabled)|requires javascript|turn on javascript"
    r"|you need to enable",
    re.IGNORECASE,
)
_CHALLENGE_TITLE_RE = re.compile(
    r"^(?:just a moment|attention required|access denied|access to this page has been denied|please wait"
    r"|checking your browser|security check|one more step|are you a robot|verify(?:ing)? (?:that )?you are (?:a )?human"
    r"|human verification|captcha|pardon our interruption|you have been blocked|request blocked|ddos-guard)\b",
    re.IGNORECASE,
)
_CHALLENGE_TEXT_RE = re.compile(
    r"verif(?:y|ies) (?:that )?you are (?:a )?(?:human|not a (?:ro)?bot)|checking (?:if the site connection is secure"
    r"|your browser)|enable javascript and cookies to continue|please complete the security check|press (?:&|and) hold"
    r"|why have i been blocked|performance (?:&|and) security by cloudflare",
    re.IGNORECASE,
)
# Matched against a whole title part or heading line, so prose that mentions a missing page is not one.
_NOT_FOUND_RE = re.compile(
    r"(?:error )?404(?: error)?(?: (?:page )?not found)?|(?:oops,? )?(?:sorry,? )?(?:this |the )?page (?:was )?not found"
    r"|not found|(?:this |the |that )?page (?:you(?:'re| are| were) looking for )?(?:does not|doesn't|did not|could not"
    r"|couldn't|cannot|can't|no longer) (?:exists?|be found)",
    re.IGNORECASE,
)
_TITLE_SEPARATOR_RE = re.compile(r"\s+[-|:\u2013\u2014\u00b7]\s+|\s*\|\s*")
# A part that is only "404" or "not found" says it only in a title or a markdown heading, never in a table cell.
_BARE_NOT_FOUND_RE = re.compile(r"404|not found", re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_DROPPED_TAGS = ("script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe")
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "blockquote",
        "body",
        "caption",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "summary",
        "table",
        "tbody",
        "tfoot",
        "thead",
        "ul",
    }
)


def _fallback_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&nbsp;", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def page_title(html: str) -> str | None:
    match = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    return re.sub(r"\s+", " ", match.group(1)).strip()[:200] if match else None


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _append_text(element: lxml.html.HtmlElement, out: list[str]) -> None:
    """Append ``element``'s text to ``out`` with a newline around each block element and each table row as its cells
    joined by " | "; the element's tail is the caller's."""
    tag = element.tag if isinstance(element.tag, str) else ""
    if tag == "br":
        out.append("\n")
        return
    if tag == "tr":
        cells = [_collapsed(cell.text_content()) for cell in element if cell.tag in ("td", "th")]
        out.append("\n" + " | ".join(cell for cell in cells if cell) + "\n")
        return
    block = tag in _BLOCK_TAGS
    if block:
        out.append("\n")
    # Newlines in the source are layout, not structure: only block boundaries break a line.
    if element.text and tag:
        out.append(_SPACE.sub(" ", element.text))
    for child in element:
        _append_text(child, out)
        if child.tail:
            out.append(_SPACE.sub(" ", child.tail))
    if block:
        out.append("\n")


def _block_text(element: lxml.html.HtmlElement) -> str:
    out: list[str] = []
    _append_text(element, out)
    lines = (_collapsed(line) for line in "".join(out).split("\n"))
    return "\n".join(line for line in lines if line)


def extract_main_text(html: str) -> str:
    """The readable text of an HTML page: chrome (scripts, styles, navigation, headers, footers, asides, forms,
    frames) dropped, the main landmark preferred when it holds most of the body's text, one line per block. Best
    effort: a parser error or an empty result falls back to tag stripping."""
    try:
        document = lxml.html.document_fromstring(html)
        for element in list(document.iter(*_DROPPED_TAGS, etree.Comment, etree.ProcessingInstruction)):
            if element.getparent() is not None:
                element.drop_tree()
        body = document.find("body")
        root = body if body is not None else document
        text = _block_text(root)
        landmarks = document.xpath("//main | //article | //*[@role='main']")
        best = max((_block_text(landmark) for landmark in landmarks), key=len, default="")
        if len(best) > MAIN_TEXT_MIN_SHARE * len(text):
            text = best
    except (ValueError, TypeError, LookupError, RecursionError, etree.LxmlError):
        text = ""
    return text if text.strip() else _fallback_text(html)


def page_record(final_url: str, status: int, content_type: str, body: bytes, encoding: str | None) -> dict[str, Any]:
    """The cacheable record for one fetched response: its title and text, or an error."""
    base = {"final_url": final_url, "status": status}
    if status >= 400:
        return {**base, "error": f"HTTP {status}"}
    if content_type == PDF_CONTENT_TYPE or body.startswith(b"%PDF-"):
        if len(body) > MAX_PDF_BYTES:
            return {**base, "error": f"PDF larger than {MAX_PDF_BYTES // 1_000_000} MB"}
        # No PDF reader ships with these tools: the record asks for a render, and Jina Reader returns the PDF's text.
        return {**base, "error": "no PDF reader here: a PDF's text comes from a render", "pdf": True}
    if is_json_type(content_type):
        if len(body) > MAX_JSON_BYTES:
            return {**base, "error": f"JSON larger than {MAX_JSON_BYTES // 1_000_000} MB"}
        raw = body.decode(encoding or "utf-8", errors="replace")
        try:
            # One space of indent keeps nesting readable at little cost in characters.
            text = json.dumps(json.loads(raw), indent=1, ensure_ascii=False)
        except ValueError:
            text = raw
        return {**base, "title": None, "text": text}
    if content_type and not content_type.startswith(TEXT_CONTENT_TYPES):
        return {**base, "error": f"unsupported content type {content_type}"}
    html = body.decode(encoding or "utf-8", errors="replace")
    text = html if content_type == "text/plain" else extract_main_text(html)
    return {**base, "title": page_title(html), "text": text}


def needs_render(record: dict[str, Any]) -> bool:
    """Whether a plain fetch's record looks blocked, empty, like a JavaScript shell or is a PDF, so a render may do
    better."""
    if record.get("rendered"):
        return False
    if record.get("pdf"):
        return True
    if "error" in record:
        return record.get("status") in AUTO_RENDER_STATUSES
    text = (record.get("text") or "").strip()
    if text[:1] in ("{", "["):
        # A short JSON answer is complete as it is.
        return False
    if len(text) < NEAR_EMPTY_CHARS:
        return True
    return len(text) < JS_SHELL_MAX_CHARS and bool(_JS_SHELL_RE.search(text))


def _says_not_found(text: str, bare: bool) -> bool:
    for part in _TITLE_SEPARATOR_RE.split(text):
        part = _collapsed(part).strip(" .!?'\"")
        if _NOT_FOUND_RE.fullmatch(part) and (bare or not _BARE_NOT_FOUND_RE.fullmatch(part)):
            return True
    return False


def find_page_problem(title: str | None, text: str) -> str | None:
    """``BOT_CHALLENGE`` or ``SOFT_404`` when a short page is a bot challenge or says it does not exist, read off its
    title, its text and its heading lines; ``None`` for content. JSON is never either."""
    text = text.strip()
    if len(text) > PROBLEM_PAGE_MAX_CHARS or text[:1] in ("{", "["):
        return None
    title = _collapsed(title or "")
    if _CHALLENGE_TITLE_RE.search(title) or _CHALLENGE_TEXT_RE.search(text):
        return BOT_CHALLENGE
    if _says_not_found(title, bare=True):
        return SOFT_404
    for line in text.splitlines():
        heading = line.strip().lstrip("#*").strip()
        if (
            heading
            and len(heading) <= PROBLEM_HEADING_MAX_CHARS
            and _says_not_found(heading, line.lstrip()[:1] == "#")
        ):
            return SOFT_404
    return None
