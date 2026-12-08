"""search_job_board's opt-in ``function`` filter (``job_board_function_filter``): off leaves the schema and results as
they were, on filters a board by the frozen title rule before the keyword, and evidence_credit reads
``matched_function`` as a figure shown for the company. The board and companies are made up; no test reaches the
network."""

import gzip
import json

import pytest

from halo.environments.tasks.gtm_research import job_board_view as view
from halo.environments.tasks.gtm_research.environment import GtmResearchEnvironment
from halo.environments.tasks.gtm_research.frozen_boards import FrozenBoards
from halo.environments.tasks.gtm_research.grading import EpisodeEvidence, grade
from halo.environments.tasks.gtm_research.job_functions import JOB_FUNCTIONS, title_in_function
from halo.environments.tasks.gtm_research.tool_schemas import JOB_BOARD_DESCRIPTION_V2, tool_parameters
from tests.common.repo import REPO_ROOT

SNAPSHOT_DIR = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
NOT_FOUND = {"error": "no job board found for this company", "tried": []}

# (title, the one function the rule puts it in, or None)
TITLES = [
    ("Senior Software Engineer", "software_data"),
    ("Data Scientist", "software_data"),
    ("Staff Data Engineer", "software_data"),
    ("Field Software Engineer", "software_data"),
    ("Mechanical Engineer", None),
    ("Sales Engineer", "sales"),
    ("Account Executive, Enterprise", "sales"),
    ("Senior Recruiter", "hr"),
    ("Product Marketing Manager", "marketing"),
    ("Senior Accountant", "finance"),
    ("Associate General Counsel", "legal"),
    ("Office Coordinator", None),
]


def _job(i: int, title: str) -> dict:
    return {
        "id": str(2000 + i),
        "title": title,
        "team": None,
        "department": "Engineering" if i < 5 else "Go To Market",
        "location": "London" if i % 2 else "Berlin",
        "published": f"2026-11-{1 + i:02d}",
        "updated": None,
        "url": f"https://job-boards.greenhouse.io/quillworks/jobs/{2000 + i}",
        "text": "Join the data team." if i < 3 else "Join us.",
    }


JOBS = [_job(i, title) for i, (title, _) in enumerate(TITLES)]
RECORD = {
    "record_id": "quillworks",
    "company_name": "Quillworks",
    "company_domain": "quillworks.example",
    "provider": "greenhouse",
    "board": {"provider": "greenhouse", "slug": "quillworks", "url": "https://job-boards.greenhouse.io/quillworks"},
    "board_name": "Quillworks",
    "identity": {"status": "match"},
    "snapshot_date": "2026-12-03",
    "total": len(JOBS),
    "jobs": JOBS,
}


@pytest.fixture
def frozen_dir(tmp_path):
    directory = tmp_path / "frozen"
    directory.mkdir()
    (directory / "quillworks.json.gz").write_bytes(gzip.compress(json.dumps(RECORD).encode()))
    return directory


def _v2(boards: FrozenBoards, function_filter: bool = True, **args) -> dict:
    return view.search_job_board_v2(
        args, lambda a: boards("search_job_board", a) or NOT_FOUND, view.BoardJobs(boards, None), function_filter
    )


def _env(frozen_dir, **kwargs) -> GtmResearchEnvironment:
    return GtmResearchEnvironment(snapshot_dir=SNAPSHOT_DIR, frozen_boards_dir=str(frozen_dir), max_turns=8, **kwargs)


def _board_schema(env: GtmResearchEnvironment) -> dict:
    return next(t["function"] for t in env.get_tools_schema() if t["function"]["name"] == "search_job_board")


@pytest.mark.parametrize(("title", "function"), TITLES)
def test_the_title_rule_puts_each_title_in_at_most_its_function(title, function):
    assert [f for f in JOB_FUNCTIONS if title_in_function(f, title)] == ([function] if function else [])


def test_off_leaves_the_schema_and_results_byte_for_byte(frozen_dir):
    off = _env(frozen_dir)
    on = _env(frozen_dir, job_board_function_filter=True)
    schema = _board_schema(off)
    assert schema["description"] == JOB_BOARD_DESCRIPTION_V2
    assert schema["parameters"] == tool_parameters("v2")["search_job_board"]
    assert "function" not in schema["parameters"]["properties"]
    assert _board_schema(on)["parameters"]["properties"]["function"]["enum"] == list(JOB_FUNCTIONS)
    for args in ({"company": "Quillworks"}, {"company": "Quillworks", "keyword": "data", "location": "London"}):
        assert on._call_tool("search_job_board", args) == off._call_tool("search_job_board", args)
    # Off, the handler never applies a function it is somehow given.
    assert "matched_function" not in json.loads(
        off._call_tool("search_job_board", {"company": "Quillworks", "function": "sales"})
    )
    with pytest.raises(ValueError, match="needs tool_view v2"):
        _env(frozen_dir, job_board_function_filter=True, tool_view="v1")


def test_function_filters_after_location_and_before_keyword(frozen_dir):
    boards = FrozenBoards(frozen_dir)
    swd = _v2(boards, company="Quillworks", function="software_data", page_size=25)
    assert swd["total_jobs"] == len(JOBS)
    assert (swd["matched_function"], swd["function_rule"]) == (4, "title_rule_v1:software_data")
    assert swd["matched_any"] == 4 and len(swd["jobs"]) == 4
    assert {j["title"] for j in swd["jobs"]} == {t for t, f in TITLES if f == "software_data"}
    assert swd["by_board_department_label"] == [{"name": "Engineering", "count": 4}]
    # The keyword counts inside the function's jobs: "data" names 3 of them, in the title or the text.
    data = _v2(boards, company="Quillworks", function="software_data", keyword="data")
    assert (data["matched_function"], data["matched_any"], data["matched_title"]) == (4, 3, 2)
    london = _v2(boards, company="Quillworks", function="sales", location="London")
    assert london["matched_function"] == 1 and london["jobs"][0]["title"] == "Sales Engineer"
    assert _v2(boards, company="Quillworks", function="Software Data")["matched_function"] == 4
    assert "not one of software_data" in _v2(boards, company="Quillworks", function="design")["error"]
    assert "matched_function" not in _v2(boards, False, company="Quillworks", function="sales")


def test_a_replayed_result_without_the_job_list_says_the_function_was_not_applied():
    page = {
        "company": "Quillworks",
        "board": {"provider": "workday", "slug": "quillworks", "url": "https://q.example/wd"},
        "provider": "workday",
        "total_jobs": 30,
        "matched": 30,
        "page_size": 20,
        "next_page": None,
        "jobs": [],
    }
    got = view.search_job_board_v2({"company": "Quillworks", "function": "hr"}, lambda a: page, lambda r: None, True)
    assert got["matched_function"] is None and "function was not applied" in got["note"]


GOLD = {
    "function": "swd",
    "counts": [
        {"name": "Quillworks", "aliases": [], "count": 4, "count_range": [4, 5]},
        {"name": "Tidewell", "aliases": [], "count": 1, "count_range": [1, 1]},
    ],
}


def test_evidence_reads_matched_function_as_a_figure_shown_for_the_company(frozen_dir):
    env = _env(frozen_dir, job_board_function_filter=True)
    shown = env._call_tool("search_job_board", {"company": "Quillworks", "function": "software_data"})
    ev = EpisodeEvidence()
    ev.add_tool_result("search_job_board", {"company": "Quillworks", "function": "software_data"}, shown)
    assert 4 in ev.board_calls[0].figures
    # A result showing only matched_function backs a count equal to it and nothing well above it.
    bare = {"company": "Tidewell", "board": {"provider": "lever", "url": "https://jobs.lever.co/tidewell"}}
    ev.add_tool_result("search_job_board", {"company": "Tidewell"}, json.dumps({**bare, "matched_function": 1}))
    assert ev.board_calls[1].figures == [1]
    reply = {"ranking": [{"company": "Quillworks", "count": 4}, {"company": "Tidewell", "count": 1}]}
    result = grade("hiring_rank_range_tied", reply, GOLD, evidence_credit="on", evidence=ev, hiring_near_credit=0.25)
    assert [c["backed"] for c in result.breakdown["counts"]] == [True, True] and result.score == 1.0
    inflated = {"ranking": [{"company": "Quillworks", "count": 4}, {"company": "Tidewell", "count": 5}]}
    over = grade("hiring_rank_range_tied", inflated, GOLD, evidence_credit="on", evidence=ev)
    assert [c["backed"] for c in over.breakdown["counts"]] == [True, False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
