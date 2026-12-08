#!/usr/bin/env python
"""The GTM research task's live tools with no network: an injected resolver and ``httpx.MockTransport`` stand in for
DNS and the web. Pins the SSRF guard (non-public and mixed records refused, the connection pinned to the checked
address, every redirect hop re-checked), the HTML extractor, the PDF-to-render path, gtm_bench's result shapes for
web_search, fetch_page and search_job_board, and the job-board parsers on made-up payloads."""

import json
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import get_args

import httpx
import pytest

from halo.environments.tasks.gtm_research.disk_cache import DiskCache
from halo.environments.tasks.gtm_research.job_board_parsing import (
    BoardRef,
    find_board_refs,
    keyword_pattern,
    parse_ashby,
    parse_greenhouse,
    parse_lever,
    parse_smartrecruiters,
)
from halo.environments.tasks.gtm_research.job_board_search import WorkdayClient
from halo.environments.tasks.gtm_research.live_tools import LiveTools, LiveToolSettings
from halo.environments.tasks.gtm_research.page_text import (
    BOT_CHALLENGE,
    PAGE_PROBLEM_ERRORS,
    SOFT_404,
    extract_main_text,
    find_page_problem,
)
from halo.environments.tasks.gtm_research.request_pacing import (
    MIN_REQUEST_S,
    DeadlineExceeded,
    FileWindowLimiter,
    RateLimited,
    SlidingWindowLimiter,
    WorkdayPacer,
    call_deadline,
    get_call_deadline,
    request_timeout,
    resolve_state_dir,
)
from halo.environments.tasks.gtm_research.safe_fetch import CurlResponse, SafeFetcher, UnsafeURLError, resolve_within
from halo.environments.tasks.gtm_research.search_providers import (
    SEARCH_PROVIDER_SPECS,
    SEARCH_PROVIDERS,
    SearchProvider,
    WebSearch,
    episode_as_of,
)
from halo.environments.tasks.gtm_research.tool_schemas import SOURCE_PAGE_CHARS

PUBLIC_IP = "93.184.216.34"
JINA_IP = "93.184.216.35"
_PROXY_VARIABLES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
_FETCH_KEYS = {"url", "final_url", "title", "offset", "next_offset", "total_chars", "content", "cached"}


@pytest.fixture(autouse=True)
def _direct_connections(monkeypatch):
    """No proxy, so every request is pinned to its checked address, and no real API keys."""
    for name in (*_PROXY_VARIABLES, "TAVILY_API_KEY", "FIRECRAWL_API_KEY", "LINKUP_API_KEY", "JINA_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _resolver(records: dict[str, list[str]]):
    def resolve(host: str, port: int) -> list[str]:
        if host not in records:
            raise socket.gaierror(f"unknown host {host}")
        return records[host]

    return resolve


def _sites(pages: dict[str, httpx.Response], seen: list[httpx.Request] | None = None) -> httpx.MockTransport:
    """A transport answering by Host header and path, recording each request in ``seen``."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        key = f"{request.headers['host']}{request.url.raw_path.decode()}"
        return pages.get(key) or httpx.Response(404, text="not here")

    return httpx.MockTransport(handler)


def _html(body: str, title: str = "Acme Widgets") -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/html; charset=utf-8"},
        text=f"<html><head><title>{title}</title></head><body>{body}</body></html>",
    )


@pytest.mark.parametrize(
    "address", ["10.0.0.7", "127.0.0.1", "169.254.169.254", "::ffff:10.0.0.7", "::1", "100.64.0.1"]
)
def test_check_url_refuses_a_non_public_address(address):
    fetcher = SafeFetcher(resolve=_resolver({"inside.test": [address]}))
    with pytest.raises(UnsafeURLError, match="non-public address"):
        fetcher.check_url("https://inside.test/admin")


def test_check_url_refuses_a_host_with_one_private_record():
    fetcher = SafeFetcher(resolve=_resolver({"mixed.test": [PUBLIC_IP, "192.168.1.4"]}))
    with pytest.raises(UnsafeURLError, match="192.168.1.4"):
        fetcher.check_url("https://mixed.test/")


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("file:///etc/passwd", "scheme not allowed"),
        ("https://user:pw@example.test/", "credentials"),
        ("https://example.test:22/", "port not allowed"),
    ],
)
def test_check_url_refuses_scheme_credentials_and_port(url, reason):
    fetcher = SafeFetcher(resolve=_resolver({"example.test": [PUBLIC_IP]}))
    with pytest.raises(UnsafeURLError, match=reason):
        fetcher.check_url(url)


def test_fetch_page_refuses_a_metadata_host_without_connecting():
    seen: list[httpx.Request] = []
    tools = LiveTools(
        LiveToolSettings(),
        resolve=_resolver({"metadata.test": ["169.254.169.254"]}),
        transport=_sites({}, seen),
    )
    result = tools("fetch_page", {"url": "http://metadata.test/latest/meta-data/"})
    assert result == {
        "url": "http://metadata.test/latest/meta-data/",
        "error": "refused: host metadata.test resolves to non-public address 169.254.169.254",
    }
    assert seen == []


def test_request_goes_to_the_checked_address_with_the_original_host():
    seen: list[httpx.Request] = []
    page = _html("<main><p>" + "Acme makes widgets. " * 20 + "</p></main>")
    tools = LiveTools(
        LiveToolSettings(),
        resolve=_resolver({"acme.test": [PUBLIC_IP]}),
        transport=_sites({"acme.test/about?x=1": page}, seen),
    )
    result = tools("fetch_page", {"url": "https://acme.test/about?x=1"})
    assert "error" not in result, result
    (request,) = seen
    assert request.url.host == PUBLIC_IP
    assert request.url.scheme == "https"
    assert request.headers["host"] == "acme.test"
    assert request.extensions["sni_hostname"] == "acme.test"


def test_redirect_to_a_private_host_is_refused():
    seen: list[httpx.Request] = []
    tools = LiveTools(
        LiveToolSettings(),
        resolve=_resolver({"acme.test": [PUBLIC_IP], "intranet.test": ["10.1.1.1"]}),
        transport=_sites(
            {"acme.test/go": httpx.Response(302, headers={"location": "http://intranet.test/secrets"})}, seen
        ),
    )
    result = tools("fetch_page", {"url": "https://acme.test/go"})
    assert result == {
        "url": "https://acme.test/go",
        "error": "refused: host intranet.test resolves to non-public address 10.1.1.1",
    }
    assert [r.headers["host"] for r in seen] == ["acme.test"]


def test_malformed_redirect_is_a_fetch_error_not_a_crash():
    tools = LiveTools(
        LiveToolSettings(),
        resolve=_resolver({"acme.test": [PUBLIC_IP]}),
        transport=_sites({"acme.test/go": httpx.Response(302, headers={"location": "http://acme.test:abc/"})}),
    )
    result = tools("fetch_page", {"url": "https://acme.test/go"})
    assert set(result) == {"url", "error"}
    # httpx 0.28 raises InvalidURL, which the fetcher turns into "malformed redirect"; later httpx reports the bad
    # Location itself as a RemoteProtocolError.
    assert result["error"].startswith("fetch failed: RemoteProtocolError: "), result
    assert "malformed redirect" in result["error"] or "location header" in result["error"], result


def test_extractor_keeps_the_main_text_and_drops_chrome():
    html = (
        "<html><head><title>T</title><style>.x{color:red}</style></head><body>"
        "<nav><a href='/'>Home</a> <a href='/pricing'>Pricing menu</a></nav>"
        "<header>Site banner</header>"
        "<main><h1>Quarterly update</h1><p>Acme grew   its\n widget line.</p>"
        "<table><tr><th>Region</th><th>Units</th></tr><tr><td>North</td><td>12</td></tr></table>"
        "<script>var tracking = 1;</script></main>"
        "<footer>Copyright Acme</footer></body></html>"
    )
    text = extract_main_text(html)
    assert text.splitlines() == ["Quarterly update", "Acme grew its widget line.", "Region | Units", "North | 12"]


def test_extractor_falls_back_to_tag_stripping_when_nothing_is_left():
    assert extract_main_text("<html><body><nav>Only navigation</nav></body></html>") == "Only navigation"


def test_pdf_response_is_read_through_the_render_path(monkeypatch):
    monkeypatch.setenv("JINA_API_KEY", "jina-test")
    seen: list[httpx.Request] = []
    rendered = "Title: Acme annual report\n\n" + "Revenue rose on widget sales. " * 20
    tools = LiveTools(
        LiveToolSettings(),
        resolve=_resolver({"acme.test": [PUBLIC_IP], "r.jina.ai": [JINA_IP]}),
        transport=_sites(
            {
                "acme.test/report.pdf": httpx.Response(
                    200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.7 binary"
                ),
                "r.jina.ai/https://acme.test/report.pdf": httpx.Response(
                    200, headers={"content-type": "text/plain"}, text=rendered
                ),
            },
            seen,
        ),
    )
    result = tools("fetch_page", {"url": "https://acme.test/report.pdf"})
    assert result == {
        "url": "https://acme.test/report.pdf",
        "final_url": "https://acme.test/report.pdf",
        "title": "Acme annual report",
        "offset": 0,
        "next_offset": None,
        "total_chars": len(rendered),
        "content": rendered,
        "cached": False,
        "rendered": True,
        "auto_rendered": True,
    }
    jina = seen[-1]
    assert jina.url.host == JINA_IP and jina.headers["host"] == "r.jina.ai"
    assert jina.headers["authorization"] == "Bearer jina-test"


def test_pdf_whose_render_fails_reports_both_errors():
    tools = LiveTools(
        LiveToolSettings(),
        resolve=_resolver({"acme.test": [PUBLIC_IP], "r.jina.ai": [JINA_IP]}),
        transport=_sites(
            {
                "acme.test/report.pdf": httpx.Response(200, content=b"%PDF-1.7 binary"),
                "r.jina.ai/https://acme.test/report.pdf": httpx.Response(500, text="busy"),
            }
        ),
    )
    assert tools("fetch_page", {"url": "https://acme.test/report.pdf"}) == {
        "url": "https://acme.test/report.pdf",
        "final_url": "https://acme.test/report.pdf",
        "error": "no PDF reader here: a PDF's text comes from a render",
        "cached": False,
        "render_error": "HTTP 500",
    }


def test_fetch_page_result_matches_the_harness_shape_and_chunk_grid(tmp_path):
    body = (
        "<article>"
        + "".join(f"<p>Paragraph {i} about Acme widgets and gadgets.</p>" for i in range(400))
        + ("</article>")
    )
    tools = LiveTools(
        LiveToolSettings(cache_dir=tmp_path),
        resolve=_resolver({"acme.test": [PUBLIC_IP]}),
        transport=_sites({"acme.test/long": _html(body)}),
    )
    first = tools("fetch_page", {"url": "https://acme.test/long", "ignored": 1})
    assert set(first) == _FETCH_KEYS
    assert first["title"] == "Acme Widgets"
    assert first["offset"] == 0 and first["cached"] is False
    assert len(first["content"]) == SOURCE_PAGE_CHARS
    assert first["next_offset"] == SOURCE_PAGE_CHARS
    total = first["total_chars"]
    assert total > 2 * SOURCE_PAGE_CHARS
    last_offset = (total // SOURCE_PAGE_CHARS) * SOURCE_PAGE_CHARS
    last = tools("fetch_page", {"url": "https://acme.test/long", "offset": last_offset})
    assert last["cached"] is True
    assert last["next_offset"] is None
    assert len(last["content"]) == total - last_offset


def test_tavily_search_gives_harness_shaped_results(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Acme Widgets", "url": "https://acme.test/", "content": "w" * 500},
                    {"title": None, "url": "https://acme.test/jobs", "content": "Careers at Acme"},
                    "not a row",
                ]
            },
        )

    tools = LiveTools(LiveToolSettings(cache_dir=tmp_path), transport=httpx.MockTransport(answer))
    result = tools("web_search", {"query": "  acme widgets ", "max_results": 3})
    assert result == {
        "query": "acme widgets",
        "provider": "tavily",
        "results": [
            {"title": "Acme Widgets", "url": "https://acme.test/", "snippet": "w" * 400},
            {"title": "", "url": "https://acme.test/jobs", "snippet": "Careers at Acme"},
        ],
        "cached": False,
    }
    (request,) = seen
    assert str(request.url) == "https://api.tavily.com/search"
    assert request.headers["authorization"] == "Bearer tvly-test"
    assert json.loads(request.content)["max_results"] == 3
    assert tools("web_search", {"query": "acme widgets", "max_results": 3})["cached"] is True
    assert len(seen) == 1


def test_firecrawl_search_gives_harness_shaped_results(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    payload = {
        "success": True,
        "data": {"web": [{"title": "Acme", "url": "https://acme.test/", "description": "Widgets since 1900."}]},
    }
    tools = LiveTools(
        LiveToolSettings(search_provider="firecrawl"),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )
    assert tools("web_search", {"query": "acme"}) == {
        "query": "acme",
        "provider": "firecrawl",
        "results": [{"title": "Acme", "url": "https://acme.test/", "snippet": "Widgets since 1900."}],
        "cached": False,
    }


def test_missing_search_key_is_an_error_result():
    tools = LiveTools(LiveToolSettings(), transport=httpx.MockTransport(lambda request: httpx.Response(500)))
    assert tools("web_search", {"query": "acme"}) == {
        "query": "acme",
        "error": "search failed: KeyError: 'TAVILY_API_KEY'",
    }


def test_out_of_credits_is_an_error_result_and_leaves_the_marker(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    tools = LiveTools(
        LiveToolSettings(cache_dir=tmp_path),
        transport=httpx.MockTransport(lambda request: httpx.Response(432, json={"detail": "limit"})),
    )
    expected = {"error": "RuntimeError: search provider is out of credits (Tavily HTTP 432/433)"}
    assert tools("web_search", {"query": "acme"}) == expected
    assert (tmp_path / "tavily_quota_exhausted").exists()
    assert tools("web_search", {"query": "other"}) == expected


# Linkup replies in the shapes docs.linkup.so documents: the /search reference's searchResults body and the Errors
# page's {"statusCode", "error": {"code", "message", "details"}}. The docs name no code for "out of credit", "too many
# requests" or "no result", so those codes are made up and detection also reads the message.
LINKUP_RESULTS = {
    "results": [
        {
            "type": "text",
            "name": "Acme Widgets",
            "url": "https://acme.test/",
            "content": "w" * 500,
            "favicon": "https://acme.test/favicon.ico",
            "publishedAt": "2026-11-01",
        },
        {"type": "image", "name": "Acme logo", "url": "https://acme.test/logo.png"},
        {"type": "text", "name": None, "url": "https://acme.test/jobs", "content": "Careers at Acme", "favicon": ""},
        "not a row",
    ]
}


def _linkup_error(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(
        status, json={"statusCode": status, "error": {"code": code, "message": message, "details": []}}
    )


LINKUP_RATE_LIMITED = (429, "TOO_MANY_REQUESTS", "Too many requests.")
LINKUP_NO_CREDIT = (429, "INSUFFICIENT_FUNDS_CREDITS", "You do not have enough credits to perform this request.")
LINKUP_NO_RESULT = (400, "SEARCH_QUERY_NO_RESULT", "The query did not yield any result")
LINKUP_INVALID = (400, "VALIDATION_ERROR", "Validation failed")


def _linkup_search(replies: list[httpx.Response], seen: list[httpx.Request], sleeps: list[float], cache_dir=None):
    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return replies.pop(0)

    return WebSearch(
        "linkup", None, DiskCache(None), cache_dir, transport=httpx.MockTransport(answer), sleep=sleeps.append
    )


def test_linkup_search_gives_harness_shaped_results(monkeypatch, tmp_path):
    monkeypatch.setenv("LINKUP_API_KEY", "lk-test")
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=LINKUP_RESULTS)

    tools = LiveTools(
        LiveToolSettings(search_provider="linkup", cache_dir=tmp_path), transport=httpx.MockTransport(answer)
    )
    result = tools("web_search", {"query": "  acme widgets ", "max_results": 3})
    assert result == {
        "query": "acme widgets",
        "provider": "linkup",
        "results": [
            {"title": "Acme Widgets", "url": "https://acme.test/", "snippet": "w" * 400},
            {"title": "", "url": "https://acme.test/jobs", "snippet": "Careers at Acme"},
        ],
        "cached": False,
    }
    (request,) = seen
    assert str(request.url) == "https://api.linkup.so/v1/search"
    assert request.headers["authorization"] == "Bearer lk-test"
    assert json.loads(request.content) == {
        "q": "acme widgets",
        "depth": "standard",
        "outputType": "searchResults",
        "maxResults": 3,
        "includeImages": False,
    }
    assert tools("web_search", {"query": "acme widgets", "max_results": 3})["cached"] is True
    assert len(seen) == 1


def test_linkup_rate_limit_is_retried_and_leaves_no_marker(monkeypatch, tmp_path):
    monkeypatch.setenv("LINKUP_API_KEY", "lk-test")
    seen: list[httpx.Request] = []
    sleeps: list[float] = []
    replies = [_linkup_error(*LINKUP_RATE_LIMITED), _linkup_error(*LINKUP_RATE_LIMITED)]
    replies.append(httpx.Response(200, json=LINKUP_RESULTS))
    search = _linkup_search(replies, seen, sleeps, tmp_path)
    assert [r["url"] for r in search("acme")["results"]] == ["https://acme.test/", "https://acme.test/jobs"]
    assert len(seen) == 3 and sleeps == [2.0, 4.0]
    assert not (tmp_path / "linkup_quota_exhausted").exists()


def test_linkup_out_of_credit_leaves_the_marker_without_retrying(monkeypatch, tmp_path):
    monkeypatch.setenv("LINKUP_API_KEY", "lk-test")
    seen: list[httpx.Request] = []
    sleeps: list[float] = []
    search = _linkup_search([_linkup_error(*LINKUP_NO_CREDIT)], seen, sleeps, tmp_path)
    with pytest.raises(RuntimeError, match=r"out of credits \(Linkup HTTP 429\)"):
        search("acme")
    assert (tmp_path / "linkup_quota_exhausted").exists()
    with pytest.raises(RuntimeError, match="out of credits"):
        search("other")
    assert len(seen) == 1 and sleeps == []


def test_linkup_no_result_is_zero_results_and_a_bad_request_is_an_error(monkeypatch):
    monkeypatch.setenv("LINKUP_API_KEY", "lk-test")
    seen: list[httpx.Request] = []
    replies = [_linkup_error(*LINKUP_NO_RESULT), _linkup_error(*LINKUP_INVALID)]
    search = _linkup_search(replies, seen, [])
    assert search("zzqx") == {"query": "zzqx", "provider": "linkup", "results": [], "cached": False}
    failed = search("acme")
    assert failed["query"] == "acme"
    assert failed["error"].startswith("search failed: HTTPStatusError: Client error '400 Bad Request'")


def test_linkup_default_rate_is_under_the_documented_ten_a_second():
    assert SEARCH_PROVIDER_SPECS["linkup"].requests_per_minute < 10 * 60
    assert SEARCH_PROVIDER_SPECS["linkup"].key_variable == "LINKUP_API_KEY"
    assert LiveToolSettings(search_provider="linkup", search_requests_per_minute=120).search_requests_per_minute == 120


def test_unknown_tool_and_missing_argument_match_the_harness():
    tools = LiveTools(LiveToolSettings())
    assert tools("browse", {}) == {
        "error": "unknown tool browse; valid tools: web_search, fetch_page, search_job_board"
    }
    assert tools("fetch_page", {"render": True}) == {
        "error": "bad arguments: fetch_page() missing 1 required positional argument: 'url'"
    }


def test_settings_refuse_an_unknown_provider_and_a_negative_budget():
    with pytest.raises(ValueError, match="search_provider"):
        LiveToolSettings(search_provider="ddg")
    with pytest.raises(ValueError, match="job_board_budget_s"):
        LiveToolSettings(job_board_budget_s=-1.0)
    with pytest.raises(ValueError, match="search_requests_per_minute"):
        LiveToolSettings(search_requests_per_minute=0)


def test_search_provider_specs_cover_exactly_the_provider_literal():
    assert set(SEARCH_PROVIDER_SPECS) == set(get_args(SearchProvider)) == set(SEARCH_PROVIDERS)


def test_parse_greenhouse_on_a_made_up_board():
    data = {
        "jobs": [
            {
                "title": " Data Engineer ",
                "departments": [{"name": "Engineering"}, {"name": "Data"}],
                "location": {"name": "Springfield"},
                "first_published": "2026-11-01T10:00:00-05:00",
                "updated_at": "2026-11-20T10:00:00-05:00",
                "absolute_url": "https://job-boards.greenhouse.io/acmewidgets/jobs/1",
                "content": "&lt;p&gt;Build &amp;amp; run pipelines.&lt;/p&gt;",
            }
        ]
    }
    assert parse_greenhouse(data) == [
        {
            "title": "Data Engineer",
            "team": None,
            "department": "Engineering, Data",
            "location": "Springfield",
            "published": "2026-11-01T10:00:00-05:00",
            "updated": "2026-11-20T10:00:00-05:00",
            "url": "https://job-boards.greenhouse.io/acmewidgets/jobs/1",
            "text": "Build & run pipelines.",
        }
    ]


def test_parse_lever_ashby_and_smartrecruiters_on_made_up_boards():
    lever = [
        {
            "text": "Account Executive",
            "categories": {"team": "Sales", "department": "Revenue", "allLocations": ["Shelbyville", "Remote"]},
            "createdAt": 1_764_547_200_000,
            "hostedUrl": "https://jobs.lever.co/acmewidgets/abc",
            "descriptionPlain": "Sell widgets.",
            "lists": [{"text": "You have", "content": "<li>Grit</li>"}],
            "additionalPlain": "",
        }
    ]
    assert parse_lever(lever) == [
        {
            "title": "Account Executive",
            "team": "Sales",
            "department": "Revenue",
            "location": "Shelbyville, Remote",
            "published": "2025-12-01",
            "updated": None,
            "url": "https://jobs.lever.co/acmewidgets/abc",
            "text": "Sell widgets. You have: Grit",
        }
    ]
    ashby = {
        "jobs": [
            {"title": "Hidden", "isListed": False},
            {
                "title": "Designer",
                "team": "Design",
                "location": "Ogdenville",
                "secondaryLocations": [{"location": "Remote"}],
                "publishedAt": "2026-10-02",
                "jobUrl": "https://jobs.ashbyhq.com/acmewidgets/1",
                "descriptionHtml": "<p>Draw   widgets</p>",
            },
        ]
    }
    assert parse_ashby(ashby) == [
        {
            "title": "Designer",
            "team": "Design",
            "department": None,
            "location": "Ogdenville; Remote",
            "published": "2026-10-02",
            "updated": None,
            "url": "https://jobs.ashbyhq.com/acmewidgets/1",
            "text": "Draw widgets",
        }
    ]
    postings = [
        {
            "id": "77",
            "name": "Support Lead",
            "company": {"identifier": "AcmeWidgets", "name": "Acme Widgets"},
            "function": {"label": "Customer Service"},
            "department": {"label": "Support"},
            "location": {"city": "North Haverbrook"},
            "releasedDate": "2026-09-09T00:00:00Z",
        }
    ]
    assert parse_smartrecruiters(postings) == [
        {
            "title": "Support Lead",
            "team": "Customer Service",
            "department": "Support",
            "location": "North Haverbrook",
            "published": "2026-09-09T00:00:00Z",
            "updated": None,
            "url": "https://jobs.smartrecruiters.com/AcmeWidgets/77",
            "text": "",
        }
    ]


@pytest.mark.parametrize(
    ("keyword", "text", "hit"),
    [
        ("data engineer", "Senior Data-Engineering lead", True),
        ("data engineer", "dataengineer", False),
        ("Go", "Google Cloud", False),
        ("Go", "We write Go and Rust", True),
        ("CRM", "our CRMs", True),
        ("C++", "Modern C++ codebase", True),
    ],
)
def test_keyword_pattern_matches_inflections_and_word_edges(keyword, text, hit):
    assert bool(keyword_pattern(keyword).search(text)) is hit


def test_find_board_refs_reads_ats_links():
    text = (
        '<a href="https://boards.greenhouse.io/acmewidgets">Jobs</a> '
        '<a href="https://acmewidgets.wd5.myworkdayjobs.com/en-US/External">Workday</a>'
    )
    assert find_board_refs(text) == [
        BoardRef("greenhouse", "acmewidgets"),
        BoardRef("workday", "acmewidgets", "acmewidgets.wd5.myworkdayjobs.com", "External"),
    ]


def test_search_job_board_by_slug_gives_harness_shaped_results(tmp_path):
    board = {
        "jobs": [
            {
                "title": "Data Engineer",
                "company_name": "Acme Widgets",
                "departments": [{"name": "Data"}],
                "location": {"name": "Springfield"},
                "first_published": "2026-11-01",
                "absolute_url": "https://job-boards.greenhouse.io/acmewidgets/jobs/1",
                "content": "Run Snowflake pipelines for widgets.",
            },
            {
                "title": "Office Manager",
                "company_name": "Acme Widgets",
                "departments": [{"name": "Operations"}],
                "location": {"name": "Shelbyville"},
                "first_published": "2026-11-02",
                "absolute_url": "https://job-boards.greenhouse.io/acmewidgets/jobs/2",
                "content": "Keep the office running.",
            },
        ]
    }
    tools = LiveTools(
        LiveToolSettings(cache_dir=tmp_path),
        resolve=_resolver({"boards-api.greenhouse.io": [PUBLIC_IP]}),
        transport=_sites(
            {"boards-api.greenhouse.io/v1/boards/acmewidgets/jobs?content=true": httpx.Response(200, json=board)}
        ),
    )
    result = tools(
        "search_job_board",
        {"company": "Acme Widgets", "company_slug": "acmewidgets", "provider": "greenhouse", "keyword": "snowflake"},
    )
    assert result == {
        "company": "Acme Widgets",
        "company_slug": "acmewidgets",
        "provider": "greenhouse",
        "board": {
            "provider": "greenhouse",
            "slug": "acmewidgets",
            "url": "https://job-boards.greenhouse.io/acmewidgets",
        },
        "resolved_by": "company_slug",
        "match_evidence": "slug given by the caller",
        "keyword": "snowflake",
        "location": None,
        "posted_after": None,
        "keyword_matched_on": "title, team, department and full description",
        "total_jobs": 2,
        "matched": 1,
        "by_team": [],
        "by_department": [{"name": "Data", "count": 1}],
        "page": 1,
        "page_size": 25,
        "next_page": None,
        "jobs": [
            {
                "title": "Data Engineer",
                "team": None,
                "department": "Data",
                "location": "Springfield",
                "published": "2026-11-01",
                "updated": None,
                "url": "https://job-boards.greenhouse.io/acmewidgets/jobs/1",
                "snippet": "Run Snowflake pipelines for widgets.",
            }
        ],
        "note": None,
        "cached": True,
    }


# Linkup Training platform replies, written from the contract in the Halo competition's participant guide: Pause rows
# {name, url, content, doc_id}, Rewind rows {name, url, content, valid_from, valid_to}, X-Quota-Remaining on every 200.
# The guide gives no error body, so the {"detail"} bodies are made up; the code reads only the status.
PAUSE_RESULTS = {
    "results": [
        {"name": "Acme raises $40M", "url": "https://news.test/acme-b", "content": "r" * 900, "doc_id": "doc-1"},
        {
            "name": "Acme - About",
            "url": "https://acme.test/about",
            "content": "Acme builds robots.",
            "doc_id": "doc-2",
        },
    ]
}
REWIND_RESULTS = {
    "results": [
        {
            "name": "Acme - About",
            "url": "https://acme.test/about",
            "content": "a" * 20000,
            "valid_from": "2025-01-10",
            "valid_to": None,
        }
    ]
}


def _training(provider, replies, seen, sleeps, cache_dir=None, **settings):
    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return replies.pop(0)

    tools = LiveTools(
        LiveToolSettings(search_provider=provider, cache_dir=cache_dir, **settings),
        transport=httpx.MockTransport(answer),
    )
    tools.web_search._sleep = sleeps.append
    return tools


def test_pause_search_maps_max_results_to_hits_and_keeps_doc_ids_for_routing(monkeypatch):
    monkeypatch.setenv("LINKUP_PAUSE_API_KEY", "lp-test")
    seen: list[httpx.Request] = []
    reply = httpx.Response(200, json=PAUSE_RESULTS, headers={"X-Quota-Remaining": "999990"})
    tools = _training("linkup_pause", [reply], seen, [])
    result = tools("web_search", {"query": "acme", "max_results": 1})
    assert str(seen[0].url) == "https://whitecircle.rl.linkup.so/v1/search"
    assert seen[0].headers["Authorization"] == "Bearer lp-test"
    assert seen[0].headers["Content-Type"] == "application/json"
    assert json.loads(seen[0].content) == {"query": "acme", "hits": 1}
    assert result["results"] == [
        {"title": "Acme raises $40M", "url": "https://news.test/acme-b", "snippet": "r" * 400, "doc_id": "doc-1"}
    ]
    assert tools.web_search.quota_remaining == 999990


def test_pause_profile_is_sent_only_when_set_and_tags_the_cache_key(monkeypatch):
    monkeypatch.setenv("LINKUP_PAUSE_API_KEY", "lp-test")
    seen: list[httpx.Request] = []
    tools = _training("linkup_pause", [httpx.Response(200, json=PAUSE_RESULTS)], seen, [], search_profile="lexical")
    tools("web_search", {"query": "acme"})
    assert json.loads(seen[0].content)["profile"] == "lexical"
    assert tools.web_search.key_tags() == {"search_profile": "lexical"}
    with pytest.raises(ValueError, match="search_profile"):
        LiveToolSettings(search_provider="linkup_pause", search_profile="semantic")


def test_rewind_search_sends_as_of_and_a_row_day_overrides_the_run(monkeypatch):
    monkeypatch.setenv("LINKUP_REWIND_API_KEY", "lr-test")
    seen: list[httpx.Request] = []
    replies = [httpx.Response(200, json=REWIND_RESULTS), httpx.Response(200, json=REWIND_RESULTS)]
    tools = _training("linkup_rewind", replies, seen, [])
    first = tools("web_search", {"query": "acme"})
    with episode_as_of("2026-12-05"):
        tools("web_search", {"query": "acme"})
        assert tools.web_search.key_tags() == {"as_of": "2026-12-05"}
    assert str(seen[0].url) == "https://wc-rewind.rl.linkup.so/v1/rewind/search"
    assert [json.loads(r.content) for r in seen] == [
        {"query": "acme", "as_of": "2026-12-03"},
        {"query": "acme", "as_of": "2026-12-05"},
    ]
    assert first["results"] == [{"title": "Acme - About", "url": "https://acme.test/about", "snippet": "a" * 400}]
    with pytest.raises(ValueError, match="rewind_as_of"):
        LiveToolSettings(search_provider="linkup_rewind", rewind_as_of="Dec 3")


def test_rewind_without_data_for_the_day_is_an_error_result(monkeypatch):
    monkeypatch.setenv("LINKUP_REWIND_API_KEY", "lr-test")
    tools = _training("linkup_rewind", [httpx.Response(422, json={"detail": "no data"})], [], [])
    assert "no data for as_of 2026-12-03" in tools("web_search", {"query": "acme"})["error"]


@pytest.mark.parametrize(
    ("status", "needle"),
    [(401, "rejected the API key"), (400, "hits: out of range"), (415, "HTTP 415")],
)
def test_training_client_errors_name_the_status_and_not_the_key(monkeypatch, status, needle):
    monkeypatch.setenv("LINKUP_PAUSE_API_KEY", "lp-secret")
    reply = httpx.Response(status, json={"detail": "hits: out of range"})
    result = _training("linkup_pause", [reply], [], [])("web_search", {"query": "acme"})
    assert needle in result["error"] and "lp-secret" not in result["error"]


@pytest.mark.parametrize(
    ("provider", "status"),
    [
        ("linkup_pause", 429),
        ("linkup_pause", 503),
        ("linkup_pause", 504),
        ("linkup_rewind", 502),
        ("linkup_rewind", 503),
    ],
)
def test_training_retry_statuses_back_off_then_succeed(monkeypatch, provider, status):
    monkeypatch.setenv(SEARCH_PROVIDER_SPECS[provider].key_variable, "k")
    sleeps: list[float] = []
    replies = [httpx.Response(status, headers={"Retry-After": "2"}), httpx.Response(200, json={"results": []})]
    result = _training(provider, replies, [], sleeps)("web_search", {"query": "acme"})
    assert result["results"] == [] and sleeps == [2.0]


def test_pause_does_not_retry_a_502(monkeypatch):
    monkeypatch.setenv("LINKUP_PAUSE_API_KEY", "k")
    sleeps: list[float] = []
    result = _training("linkup_pause", [httpx.Response(502)], [], sleeps)("web_search", {"query": "acme"})
    assert "502" in result["error"] and sleeps == []


@pytest.mark.parametrize("provider", ["linkup_pause", "linkup_rewind"])
def test_training_403_leaves_the_quota_marker_without_retrying(monkeypatch, tmp_path, provider):
    monkeypatch.setenv(SEARCH_PROVIDER_SPECS[provider].key_variable, "k")
    seen: list[httpx.Request] = []
    sleeps: list[float] = []
    tools = _training(provider, [httpx.Response(403, json={"detail": "quota"})], seen, sleeps, cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match=r"out of credits \(Linkup (Pause|Rewind) HTTP 403\)"):
        tools.web_search("acme")
    assert (tmp_path / f"{provider}_quota_exhausted").exists()
    with pytest.raises(RuntimeError):
        tools.web_search("other")
    assert len(seen) == 1 and sleeps == []
    assert "error" in tools("web_search", {"query": "acme"})


def test_training_pacing_is_half_the_documented_100_a_second_per_key(tmp_path):
    assert SEARCH_PROVIDER_SPECS["linkup_pause"].requests_per_minute == 3000
    pause = WebSearch("linkup_pause", None, DiskCache(None), tmp_path)
    assert (pause.limiter.max_calls, pause.limiter.period_s) == (50, 1.0)
    assert pause.limiter.directory == tmp_path / "linkup_pause_rate"
    slower = WebSearch("linkup_rewind", 600, DiskCache(None), None)
    assert (slower.limiter.max_calls, slower.limiter.period_s) == (10, 1.0)
    assert WebSearch("tavily", None, DiskCache(None), None).limiter.period_s == 60.0


def test_pause_fetch_reads_by_doc_id_in_recorded_chunks_and_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("LINKUP_PAUSE_API_KEY", "k")
    seen: list[httpx.Request] = []
    body = {"name": "Acme raises $40M", "url": "https://news.test/acme-b", "content": "x" * 9000, "doc_id": "doc-1"}
    tools = _training("linkup_pause", [httpx.Response(200, json=body)], seen, [], cache_dir=tmp_path)
    page = tools.provider_fetch("linkup_pause", "https://news.test/acme-b", 0, "doc-1")
    assert str(seen[0].url) == "https://whitecircle.rl.linkup.so/v1/fetch"
    assert json.loads(seen[0].content) == {"doc_id": "doc-1"}
    assert set(page) == _FETCH_KEYS | {"page_source"}
    assert (len(page["content"]), page["next_offset"], page["total_chars"]) == (
        SOURCE_PAGE_CHARS,
        SOURCE_PAGE_CHARS,
        9000,
    )
    second = tools.provider_fetch("linkup_pause", "https://news.test/acme-b", SOURCE_PAGE_CHARS, "doc-1")
    assert second["cached"] is True and len(second["content"]) == 3000 and len(seen) == 1
    assert tools.provider_fetch("linkup_pause", "https://news.test/other", 0, None) is None


def test_rewind_fetch_sends_the_url_and_day_and_404_is_no_copy(monkeypatch, tmp_path):
    monkeypatch.setenv("LINKUP_REWIND_API_KEY", "k")
    seen: list[httpx.Request] = []
    replies = [httpx.Response(404, json={"detail": "not found"})]
    tools = _training("linkup_rewind", replies, seen, [], cache_dir=tmp_path, rewind_as_of="2026-12-05")
    assert tools.provider_fetch("linkup_rewind", "https://acme.test/gone", 0, None) is None
    assert tools.provider_fetch("linkup_rewind", "https://acme.test/gone", 0, None) is None
    assert json.loads(seen[0].content) == {"url": "https://acme.test/gone", "as_of": "2026-12-05"}
    assert len(seen) == 1


def test_provider_fetch_failure_is_an_error_not_a_live_fetch(monkeypatch):
    monkeypatch.setenv("LINKUP_REWIND_API_KEY", "k")
    tools = _training("linkup_rewind", [httpx.Response(502)] * 4, [], [])
    page = tools.provider_fetch("linkup_rewind", "https://acme.test/about", 0, None)
    assert page["error"].startswith("fetch failed")


# --- robustness: page problems, deadlines, DNS, wait caps, pacing state, render fallback ---------------------------

CLOUDFLARE_JINA = (
    "Title: Just a moment...\n\nURL Source: https://rocketreach.co/acme-profile\n\nMarkdown Content:\n"
    "## Performing security verification\n\nThis website uses a security service to protect against malicious bots. "
    "This page is displayed while the website verifies you are not a bot.\n\nPerformance and Security by Cloudflare"
)
RIPPLE_404_JINA = (
    "Title: Ripple\n\nURL Source: https://ripple.com/careers/all-jobs/job/8052513/\n\nMarkdown Content:\n"
    "*   Products Products\n*   Company Company\n\n[Contact Sales](https://ripple.com/contact/sales/)\n\n"
    "# 404 - Page Not Found\n\nThe page you are looking for does not exist.\n\n[Go back home](https://ripple.com/)\n"
)


@pytest.mark.parametrize(
    ("title", "text", "problem"),
    [
        ("Just a moment...", CLOUDFLARE_JINA, BOT_CHALLENGE),
        ("Attention Required! | Cloudflare", "Please enable cookies. Why have I been blocked?", BOT_CHALLENGE),
        ("Access to this page has been denied", "Press & Hold to confirm you are a human", BOT_CHALLENGE),
        ("Ripple", RIPPLE_404_JINA, SOFT_404),
        ("Page not found | PR Newswire", "Sorry, we could not find that release.", SOFT_404),
        ("404 Not Found", "nginx", SOFT_404),
        ("Careers", "Search jobs\nThe page you are looking for doesn't exist.\nBack to all jobs", SOFT_404),
        ("Acme raises $40M", "Acme raised $40M in a Series B led by Example Ventures. " * 20, None),
        ("How to fix a 'page not found' error", "Check the URL. A page not found error means the link broke.", None),
        ("404 Media", "Independent journalism about technology.", None),
        ("Acme by the numbers", "Employees | 404\nOffices | 12", None),
        (None, '{"title": "Page not found"}', None),
        ("Just a moment...", "Long article text. " * 400, None),
    ],
)
def test_find_page_problem_names_challenges_and_soft_404s_only(title, text, problem):
    assert find_page_problem(title, text) == problem


def _problem_tools(view: str, pages: dict[str, httpx.Response], seen: list[httpx.Request] | None = None) -> LiveTools:
    return LiveTools(
        LiveToolSettings(tool_view=view),
        resolve=_resolver({"acme.test": [PUBLIC_IP], "r.jina.ai": [JINA_IP]}),
        transport=_sites(pages, seen),
    )


def test_a_soft_404_is_an_error_under_v2_and_unchanged_under_v1():
    body = "<h1>Page not found</h1><p>" + "We could not find the release you asked for. " * 6 + "</p>"
    pages = {"acme.test/news/guessed": _html(body, title="Page not found | PR Newswire")}
    v2 = _problem_tools("v2", pages)("fetch_page", {"url": "https://acme.test/news/guessed"})
    assert v2 == {
        "url": "https://acme.test/news/guessed",
        "final_url": "https://acme.test/news/guessed",
        "error": "not found: the page says it does not exist (HTTP 200 soft 404)",
        "error_class": "soft_404",
        "hint": PAGE_PROBLEM_ERRORS[SOFT_404][1],
        "cached": False,
    }
    v1 = _problem_tools("v1", pages)("fetch_page", {"url": "https://acme.test/news/guessed"})
    assert set(v1) == _FETCH_KEYS and v1["title"] == "Page not found | PR Newswire"


def test_a_plain_bot_challenge_is_rendered_under_v2_and_reported_when_the_render_is_one_too():
    challenge = _html(
        "<p>Checking if the site connection is secure. " + "Please wait. " * 20 + "</p>", "Just a moment..."
    )
    pages = {
        "acme.test/profile": challenge,
        "r.jina.ai/https://acme.test/profile": httpx.Response(
            200, headers={"content-type": "text/plain"}, text=CLOUDFLARE_JINA
        ),
    }
    seen: list[httpx.Request] = []
    v2 = _problem_tools("v2", pages, seen)("fetch_page", {"url": "https://acme.test/profile"})
    assert [r.headers["host"] for r in seen] == ["acme.test", "r.jina.ai"]
    assert v2["error_class"] == "bot_challenge" and v2["error"].startswith("blocked:")
    assert "content" not in v2
    seen.clear()
    v1 = _problem_tools("v1", pages, seen)("fetch_page", {"url": "https://acme.test/profile"})
    assert [r.headers["host"] for r in seen] == ["acme.test"]
    assert v1["title"] == "Just a moment..." and "error" not in v1


def test_dns_failure_names_dns_under_v2_and_keeps_the_refusal_text_under_v1():
    url = "https://nowhere.test/page"
    v2 = LiveTools(LiveToolSettings(tool_view="v2"), resolve=_resolver({}))("fetch_page", {"url": url})
    assert v2 == {"url": url, "error": "cannot resolve host nowhere.test (DNS lookup failed)", "error_class": "dns"}
    v1 = LiveTools(LiveToolSettings(tool_view="v1"), resolve=_resolver({}))("fetch_page", {"url": url})
    assert v1 == {"url": url, "error": "refused: cannot resolve host nowhere.test: unknown host nowhere.test"}


def test_a_dns_lookup_that_hangs_is_abandoned_after_its_timeout():
    release = threading.Event()

    def hang(host: str, port: int) -> list[str]:
        release.wait(5)
        return [PUBLIC_IP]

    started = time.monotonic()
    with pytest.raises(socket.gaierror, match="timed out"):
        resolve_within(hang, "slow.test", 443, 0.1)
    assert time.monotonic() - started < 2
    release.set()


def test_fetch_page_stops_at_its_deadline_across_redirect_hops():
    def answer(request: httpx.Request) -> httpx.Response:
        time.sleep(0.4)
        return httpx.Response(302, headers={"location": f"https://acme.test/hop{len(request.url.path)}"})

    tools = LiveTools(
        LiveToolSettings(fetch_deadline_s=1.3),
        resolve=_resolver({"acme.test": [PUBLIC_IP]}),
        transport=httpx.MockTransport(answer),
    )
    started = time.monotonic()
    result = tools("fetch_page", {"url": "https://acme.test/start"})
    assert result == {
        "url": "https://acme.test/start",
        "error": "fetch timed out: no complete answer within 1.3 s",
        "error_class": "timeout",
    }
    assert time.monotonic() - started < 1.5


def test_a_body_that_trickles_past_the_deadline_is_cut_off():
    def slow_body():
        for _ in range(20):
            time.sleep(0.1)
            yield b"<p>more widgets</p>"

    tools = LiveTools(
        LiveToolSettings(fetch_deadline_s=1.2),
        resolve=_resolver({"acme.test": [PUBLIC_IP]}),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, headers={"content-type": "text/html"}, content=slow_body())
        ),
    )
    started = time.monotonic()
    assert tools("fetch_page", {"url": "https://acme.test/slow"})["error_class"] == "timeout"
    assert time.monotonic() - started < 1.6


def test_no_request_starts_once_too_little_of_the_deadline_is_left():
    seen: list[httpx.Request] = []
    fetcher = SafeFetcher(resolve=_resolver({"acme.test": [PUBLIC_IP]}), transport=_sites({}, seen))
    with call_deadline(MIN_REQUEST_S / 2), pytest.raises(DeadlineExceeded):
        fetcher.get("https://acme.test/board.json", timeout=60.0)
    assert seen == []


def test_an_enclosing_deadline_wins_when_it_is_earlier():
    with call_deadline(5.0) as outer, call_deadline(100.0) as inner:
        assert inner is outer and request_timeout(60.0) <= 5.0
    assert get_call_deadline() is None and request_timeout(60.0) == 60.0


def test_a_workday_request_inside_a_call_takes_the_call_deadline(tmp_path):
    sent: list[float] = []

    def challenge(url: str, json_body, timeout: float) -> CurlResponse:
        sent.append(timeout)
        return CurlResponse(429, {"cf-mitigated": "challenge"}, b"")

    pacer = WorkdayPacer(tmp_path / "pacer", 0.0, 0.0)
    client = WorkdayClient(SafeFetcher(), pacer, budget_s=100.0, send=challenge, sleep=lambda s: None)
    with call_deadline(3.0), pytest.raises(RateLimited, match="time budget"):
        client.request("https://acme.wd1.myworkdayjobs.com/wday/cxs/acme/External/jobs")
    assert len(sent) == 1


def test_rate_limiters_refuse_a_wait_past_their_cap(tmp_path):
    now = [1000.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    for limiter in (
        SlidingWindowLimiter(1, 60.0, clock=lambda: now[0], sleep=sleep),
        FileWindowLimiter(tmp_path / "rate", 1, 60.0, clock=lambda: now[0], sleep=sleep),
    ):
        assert limiter.acquire(max_wait_s=20.0) == 0.0
        with pytest.raises(RateLimited, match="wait cap"):
            limiter.acquire(max_wait_s=20.0)
        now[0] += 45.0
        assert limiter.acquire(max_wait_s=20.0) == pytest.approx(15.0)
        now[0] += 120.0


def test_web_search_answers_busy_instead_of_waiting(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tv-test")
    seen: list[httpx.Request] = []
    sleeps: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, headers={"Retry-After": "60"}, json={"detail": "slow down"})

    search = WebSearch("tavily", None, DiskCache(None), None, httpx.MockTransport(answer), sleep=sleeps.append)
    busy = {"query": "acme", "error": "search is busy, try again in a moment", "error_class": "busy"}
    assert search("acme") == busy
    assert len(seen) == 1 and sleeps == []
    search.limiter = SlidingWindowLimiter(1, 60.0, sleep=sleeps.append)
    search.limiter.acquire()
    assert search("acme") == busy
    assert len(seen) == 1 and sleeps == []


def test_pacing_state_lives_in_the_local_temp_dir_and_survives_an_unusable_one(tmp_path):
    limiter = FileWindowLimiter(tmp_path / "cache" / "tavily_rate", 2, 60.0)
    assert limiter.directory == tmp_path / "cache" / "tavily_rate"
    assert limiter.state_dir == resolve_state_dir(limiter.directory)
    assert limiter.state_dir.parent == Path(tempfile.gettempdir()) / "gtm_pacing"
    assert FileWindowLimiter(limiter.directory, 2, 60.0).state_dir == limiter.state_dir
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    limiter.state_dir = blocker / "sub"
    pacer = WorkdayPacer(tmp_path / "pacer", 0.0, 0.0)
    pacer.state_dir = blocker / "sub"
    assert limiter.acquire() == 0.0
    assert pacer.acquire("acme.wd1.myworkdayjobs.com") == 0.0
    assert pacer.cool("acme.wd1.myworkdayjobs.com", 5.0) > 0


def test_render_off_reads_a_blocked_page_from_the_rewind_copy(monkeypatch):
    monkeypatch.setenv("LINKUP_REWIND_API_KEY", "lr-test")
    seen: list[httpx.Request] = []
    copy = {"url": "https://acme.test/about", "name": "About Acme", "content": "Acme makes widgets. " * 30}
    pages = {
        "acme.test/about": httpx.Response(403, text="blocked"),
        "wc-rewind.rl.linkup.so/v1/rewind/fetch": httpx.Response(200, json=copy),
    }
    tools = LiveTools(
        LiveToolSettings(search_provider="linkup_rewind", render_fallback=False),
        resolve=_resolver({"acme.test": [PUBLIC_IP], "r.jina.ai": [JINA_IP]}),
        transport=_sites(pages, seen),
    )
    result = tools("fetch_page", {"url": "https://acme.test/about"})
    assert result["page_source"] == "linkup_rewind" and result["content"] == copy["content"]
    assert "r.jina.ai" not in [r.headers["host"] for r in seen]


def test_render_off_never_calls_jina_and_says_so():
    seen: list[httpx.Request] = []
    tools = LiveTools(
        LiveToolSettings(render_fallback=False),
        resolve=_resolver({"acme.test": [PUBLIC_IP], "r.jina.ai": [JINA_IP]}),
        transport=_sites({"acme.test/app": _html("<div id=root></div>")}, seen),
    )
    result = tools("fetch_page", {"url": "https://acme.test/app", "render": True})
    assert result["note"] == "browser rendering is off in this run; this is the plain fetch"
    assert [r.headers["host"] for r in seen] == ["acme.test"]


def test_new_live_settings_are_validated():
    with pytest.raises(ValueError, match="fetch_deadline_s"):
        LiveToolSettings(fetch_deadline_s=0)
    with pytest.raises(ValueError, match="render_fallback"):
        LiveToolSettings(render_fallback="no")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
