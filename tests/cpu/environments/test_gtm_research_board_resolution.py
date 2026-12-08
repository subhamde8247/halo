"""search_job_board board resolution under the v2 tool view: name reading, slugs, Workday tenants, careers-page embeds,
the no-board hint and frozen lookups, with v1 unchanged. No network: careers pages, web searches and Workday answers
are fakes, and probes are seeded in the cache."""

import time

import httpx
import pytest

from halo.environments.tasks.gtm_research import job_board_parsing as boards
from halo.environments.tasks.gtm_research import job_board_search as search_mod
from halo.environments.tasks.gtm_research.disk_cache import DiskCache
from halo.environments.tasks.gtm_research.frozen_boards import FrozenIndex
from halo.environments.tasks.gtm_research.job_board_parsing import (
    BoardRef,
    board_not_found_hint,
    candidate_slugs,
    candidate_slugs_v2,
    find_board_refs,
    find_board_refs_v2,
    is_workday_tenant_match_v2,
    name_tokens,
    name_tokens_v2,
    normalize_company,
    normalize_company_v2,
)
from halo.environments.tasks.gtm_research.job_board_search import (
    BOARD_CACHE,
    RESOLUTION_CACHE,
    RESOLUTION_CACHE_V2,
    SLUG_BOARD_PROVIDERS,
    WORKDAY_CACHE,
    JobBoardSearch,
    WorkdayClient,
    _workday_body,
    workday_cache_key,
)
from halo.environments.tasks.gtm_research.request_pacing import WorkdayPacer
from halo.environments.tasks.gtm_research.safe_fetch import CurlResponse

WORKDAY_OK = {"total": 3, "jobPostings": [], "facets": []}


class FakeWeb:
    """Careers pages by URL (``(final_url, html)`` or an exception) and fixed web-search results; records requests."""

    def __init__(self, pages=None, results=None):
        self.pages = pages or {}
        self.results = results or []
        self.asked: list[str] = []
        self.queries: list[str] = []

    def get(self, url, timeout=None):
        self.asked.append(url)
        page = self.pages.get(url)
        if isinstance(page, Exception):
            raise page
        if page is None:
            return url, httpx.Response(404, request=httpx.Request("GET", url)), b""
        final_url, html = page
        return final_url, httpx.Response(200, request=httpx.Request("GET", url)), html.encode()

    def search(self, query):
        self.queries.append(query)
        return {"query": query, "results": [{"url": u} for u in self.results]}


def _challenge(url, json_body, timeout):
    return CurlResponse(429, {"cf-mitigated": "challenge"}, b"")


def _search(tmp_path, web, tool_view="v2"):
    cache = DiskCache(tmp_path)
    workday = WorkdayClient(web, WorkdayPacer(tmp_path / "pacer", 0.0, 0.0), 10.0, send=_challenge)
    return JobBoardSearch(web, cache, workday, web.search, 10.0, tool_view=tool_view)


def _resolver(search, company, budget_s=1e9):
    return search_mod._Resolver(company, "auto", search, time.monotonic() + budget_s, search.tool_view)


def _put_board(cache, provider, slug, jobs, board_name=None):
    cache.put(BOARD_CACHE, f"{provider}|{slug}", {"jobs": jobs, "truncated": False, "board_name": board_name})


def _put_no_boards(cache, slugs):
    for slug in slugs:
        for provider in SLUG_BOARD_PROVIDERS:
            cache.put(BOARD_CACHE, f"{provider}|{slug}", {"not_found": True})


def _put_workday_site(cache, ref):
    cache.put(WORKDAY_CACHE, workday_cache_key(ref, _workday_body("", {}, 0)), WORKDAY_OK)


def _wd(tenant, site, n=3):
    return BoardRef("workday", tenant, f"{tenant}.wd{n}.myworkdayjobs.com", site)


@pytest.mark.parametrize(
    "company, expected",
    [
        ('"Ocean Network Express"', ("Ocean Network Express", None)),
        ("Medix Technology (medixteam.com)", ("Medix Technology", "medixteam.com")),
        ("Atacadão", ("Atacadao", None)),
        ("stripe.com", ("stripe", "stripe.com")),
    ],
)
def test_normalize_company_v2(company, expected):
    assert normalize_company_v2(company) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Atacadão S.A.", ["atacadao"]),
        ("McDonald's", ["mcdonalds"]),
        ("Grupo Moura", ["moura"]),
        ("Deutsche Glasfaser Unternehmensgruppe", ["deutsche", "glasfaser"]),
        ("Volvo AB", ["volvo"]),
        ("AB InBev", ["ab", "inbev"]),
    ],
)
def test_name_tokens_v2(name, expected):
    assert name_tokens_v2(name) == expected


def test_v1_name_reading_is_unchanged():
    assert name_tokens("Atacadão") == ["atacad", "o"]
    assert normalize_company("Medix Technology (medixteam.com)") == ("Medix Technology (medixteam.com)", None)
    assert candidate_slugs("Grupo Moura") == ["grupomoura", "grupo-moura"]
    refs = find_board_refs("https://firstquantum.wd3.myworkdayjobs.com/es/First_Quantum_Careers")
    assert [r.site for r in refs] == ["es"]


def test_candidate_slugs_v2():
    assert candidate_slugs_v2("Grupo Moura") == ["moura", "grupomoura"]
    assert candidate_slugs_v2("keolis-mhi", "keolis-mhi.com") == ["keolismhi", "keolis-mhi"]
    assert candidate_slugs_v2("International Business Machines")[-1] == "ibm"
    assert len(candidate_slugs_v2("Alpha Beta Gamma Delta & Epsilon", "abc-def.com")) == boards.MAX_CANDIDATE_SLUGS_V2


@pytest.mark.parametrize(
    "company, ref, expected",
    [
        ("First Quantum Minerals", _wd("firstquantum", "First_Quantum_Careers"), True),
        ("HARMAN International", _wd("harman", "HARMAN"), True),
        ("Hach", _wd("veralto", "HachJobs"), True),
        ("Toyota Industries", _wd("toyota", "TMNA", 503), False),
        ("Johnson Electric", _wd("jci", "JCI", 5), False),
        ("Southwest Airlines", _wd("southwest", "Careers"), False),
    ],
)
def test_is_workday_tenant_match_v2(company, ref, expected):
    assert is_workday_tenant_match_v2(ref, name_tokens_v2(company)) is expected


def test_board_refs_v2_read_past_a_language_code_and_drop_case_repeats():
    text = (
        "https://firstquantum.wd3.myworkdayjobs.com/es/First_Quantum_Careers\n"
        "https://barclays.wd3.myworkdayjobs.com/en-US/External_Career_Site_Barclays/job/x\n"
        "https://barclays.wd3.myworkdayjobs.com/external_career_site_barclays/job/y\n"
    )
    assert sorted((r.slug, r.site) for r in find_board_refs_v2(text)) == [
        ("barclays", "External_Career_Site_Barclays"),
        ("firstquantum", "First_Quantum_Careers"),
    ]


def test_v2_search_checks_tenant_names_before_asking_workday(tmp_path):
    right = _wd("firstquantum", "First_Quantum_Careers")
    web = FakeWeb(
        results=[
            "https://jci.wd5.myworkdayjobs.com/en-US/JCI/job/Electrician_WD1",
            "https://firstquantum.wd3.myworkdayjobs.com/es/First_Quantum_Careers/job/x_JR1",
        ]
    )
    search = _search(tmp_path, web)
    _put_workday_site(search.cache, right)
    resolver = _resolver(search, "First Quantum Minerals")
    found = resolver.from_search()
    assert found is not None and found[0] == right and found[1] == "web_search"
    assert resolver.check_ref(_wd("jci", "JCI", 5), None) is None
    assert resolver.tried == ["workday/jci/JCI: tenant does not match the company name"]


def test_v1_search_is_unchanged(tmp_path):
    web = FakeWeb(results=["https://jci.wd5.myworkdayjobs.com/en-US/JCI/job/Electrician_WD1"])
    search = _search(tmp_path, web, "v1")
    _put_workday_site(search.cache, _wd("jci", "JCI", 5))
    resolver = _resolver(search, "First Quantum Minerals")
    assert resolver.from_search() is None
    assert resolver.tried == ["workday/jci/JCI: tenant does not match the company name"]
    _put_board(search.cache, "greenhouse", "stripe", [], "Stripe")
    r = search._resolve_board("Stripe, Inc.", "auto", 10.0)
    assert r["board"]["slug"] == "stripe" and r["resolved_by"] == "slug_probe"
    assert search.cache.get(RESOLUTION_CACHE, "auto|stripe, inc.|")["board"]["slug"] == "stripe"
    assert search.cache.get(RESOLUTION_CACHE_V2, "auto|stripe, inc.|") is None


def test_rate_limited_tenant_that_spells_the_name_is_returned_unconfirmed(tmp_path):
    ref = BoardRef("workday", "wf", "wf.wd1.myworkdayjobs.com", "WellsFargoJobs")
    web = FakeWeb(results=["https://wf.wd1.myworkdayjobs.com/en-US/WellsFargoJobs"])
    search = _search(tmp_path, web)
    _put_no_boards(search.cache, candidate_slugs_v2("Wells Fargo"))
    result = search._resolve_board("Wells Fargo", "auto", 10.0)
    assert result["board"] == ref.to_dict() and result["resolved_by"] == "web_search"
    assert "not confirmed" in result["evidence"]
    assert search.cache.get(RESOLUTION_CACHE_V2, "auto|wells fargo|") is None


def test_careers_page_embeds_are_trusted_boards(tmp_path):
    html = '<script src="https://boards.greenhouse.io/embed/job_board/js?for=acmeinc"></script>'
    web = FakeWeb(pages={"https://acme.com/careers": ("https://acme.com/careers", html)})
    search = _search(tmp_path, web)
    _put_board(search.cache, "greenhouse", "acmeinc", [{"title": "Engineer", "url": "https://x/1"}])
    found = _resolver(search, "acme.com").from_site()
    assert found == (BoardRef("greenhouse", "acmeinc"), "careers_page", "linked from https://acme.com/careers")


def test_careers_page_redirect_to_a_workday_tenant_and_dead_hosts_skipped(tmp_path):
    ref = _wd("acmecorp", "Acme_External")
    web = FakeWeb(
        pages={
            "https://acme.com/careers": httpx.ConnectTimeout("timed out"),
            "https://careers.acme.com/": ("https://acmecorp.wd3.myworkdayjobs.com/en-US/Acme_External", "<p>Jobs</p>"),
        }
    )
    search = _search(tmp_path, web)
    _put_workday_site(search.cache, ref)
    found = _resolver(search, "acme.com").from_site()
    assert found is not None and found[0] == ref and found[1] == "careers_page"
    dead = FakeWeb(pages={"https://acme.com/careers": httpx.ConnectTimeout("timed out")})
    _resolver(_search(tmp_path / "dead", dead), "acme.com").from_site()
    assert "https://acme.com/jobs" not in dead.asked and dead.asked[-1] == "https://www.acme.com/jobs"


def test_v2_no_board_result_carries_the_hint(tmp_path):
    search = _search(tmp_path, FakeWeb())
    miss = {"board": None, "tried": ["greenhouse/nobody: no board"], "careers_site": None}
    search.cache.put(RESOLUTION_CACHE_V2, "auto|nobody corp|", miss)
    r = search(company="Nobody Corp")
    assert r["error"] == "no job board found for this company"
    assert r["hint"] == board_not_found_hint("Nobody Corp", r)
    assert "web_search 'Nobody Corp careers myworkdayjobs'" in r["hint"]
    v1 = _search(tmp_path, FakeWeb(), "v1")
    v1.cache.put(RESOLUTION_CACHE, "auto|nobody corp|", miss)
    assert v1(company="Nobody Corp")["hint"] == (
        "pass the careers page URL or a board URL as company, or company_slug with provider"
    )


def test_board_not_found_hint_for_a_careers_site():
    site = {
        "url": "https://x.oraclecloud.com/hcmUI/CandidateExperience/en/sites/CX_1",
        "system": "Oracle Recruiting Cloud",
    }
    hint = board_not_found_hint("Cummins", {"careers_site": site})
    assert hint.startswith(
        "No Greenhouse, Lever, Ashby, SmartRecruiters or Workday job board was found for 'Cummins'."
    )
    assert f"fetch_page(url='{site['url']}', render=true)" in hint


def _frozen(name, domain, provider, slug):
    return {
        "oid": slug,
        "sumble_name": name,
        "sumble_domain": domain,
        "board": {"provider": provider, "slug": slug},
        "board_name": name,
        "identity": {"status": "ok", "reasons": []},
        "snapshot_date": "2026-12-05",
        "jobs": [],
    }


@pytest.mark.parametrize(
    "company, slug",
    [
        ("Atacadão S.A.", "atacadao"),
        ("pivotalhealth.com", "pivotal-health"),
        ("Safran.AI", "safran-ai"),
        ("Medix Technology (medixteam.com)", "medix"),
        ("Deutsche Glasfaser Unternehmensgruppe", "deutscheglasfaser"),
    ],
)
def test_frozen_v2_lookups(company, slug):
    index = FrozenIndex.from_records(
        [
            _frozen("Atacadão", "atacadao.com.br", "greenhouse", "atacadao"),
            _frozen("Pivotal Health", "pivotalhealth.ai", "ashby", "pivotal-health"),
            _frozen("Safran.AI", "preligens.com", "lever", "safran-ai"),
            _frozen("Medix", "medixteam.com", "greenhouse", "medix"),
            _frozen("Deutsche Glasfaser", "deutsche-glasfaser.de", "smartrecruiters", "deutscheglasfaser"),
        ]
    )
    found = index.resolve(company, tool_view="v2")
    assert found is not None and found[0][1] == slug
    assert index.resolve(company, tool_view="v1") is None
    assert index.resolve("unknown.com", tool_view="v2") is None


def test_a_site_that_spells_the_name_is_named_in_the_evidence(tmp_path):
    ref = _wd("veralto", "HachJobs", 1)
    search = _search(tmp_path, FakeWeb())
    _put_workday_site(search.cache, ref)
    evidence = _resolver(search, "Hach").check_ref(ref, None)
    assert evidence == "Workday site 'HachJobs' of tenant 'veralto' spells the company name"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
