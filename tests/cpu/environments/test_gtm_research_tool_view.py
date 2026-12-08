"""``gtm_research`` under ``tool_view`` v2: search_job_board's paging, counts, keyword reading, board labels and lenient
dates, the v2 schema, and parity with gtm_bench's ``job_board_view`` on frozen boards and recorded results
(``tests/common/gtm_research_tool_view``, built by gtm_bench from calls in recorded traces). No test reaches the
network."""

import gzip
import json
from datetime import date

import pytest

from halo.environments.tasks.gtm_research import job_board_view as view
from halo.environments.tasks.gtm_research.environment import GtmResearchEnvironment
from halo.environments.tasks.gtm_research.frozen_boards import FrozenBoards
from halo.environments.tasks.gtm_research.tool_schemas import (
    JOB_BOARD_DESCRIPTION_V2,
    TOOL_PARAMETERS,
    ToolOutputLimits,
    tool_descriptions,
    tool_parameters,
)
from tests.common.repo import REPO_ROOT

SNAPSHOT_DIR = REPO_ROOT / "tests/common/gtm_research_snapshot"
PARITY_DIR = REPO_ROOT / "tests/common/gtm_research_tool_view"
NOT_FOUND = {"error": "no job board found for this company", "tried": []}


def _job(i: int, title: str, text: str, department: str | None = "Engineering", team: str | None = None) -> dict:
    return {
        "id": str(1000 + i),
        "title": title,
        "team": team,
        "department": department,
        "location": "London" if i % 2 else "Berlin",
        "published": f"2026-11-{1 + i % 28:02d}",
        "updated": None,
        "url": f"https://job-boards.greenhouse.io/zephyrtools/jobs/{1000 + i}",
        "text": text,
    }


# 23 open jobs: 5 with "data engineer" in the title, 6 more naming it only in the text, labels that are codes or
# name a person, and one job with "legal" and "compliance" apart.
JOBS = (
    [_job(i, f"Data Engineer {i}", "Build pipelines.", "Data Platform") for i in range(5)]
    + [_job(5 + i, f"Account Executive {i}", "Sell to every data engineer team.", "4106 - Sales") for i in range(6)]
    + [_job(11 + i, f"Designer {i}", "Draw.", "Securiti_Nitin Ahuja", "Design (Rick's Team)") for i in range(11)]
    + [_job(22, "Counsel", "Legal work with a compliance focus.", "Legal")]
)
RECORD = {
    "record_id": "zephyr",
    "company_name": "Zephyr Tools",
    "company_domain": "zephyrtools.example",
    "provider": "greenhouse",
    "board": {"provider": "greenhouse", "slug": "zephyrtools", "url": "https://job-boards.greenhouse.io/zephyrtools"},
    "board_name": "Zephyr Tools",
    "identity": {"status": "match"},
    "snapshot_date": "2026-12-03",
    "total": len(JOBS),
    "jobs": JOBS,
}


@pytest.fixture
def frozen_dir(tmp_path):
    directory = tmp_path / "frozen"
    directory.mkdir()
    (directory / "zephyr.json.gz").write_bytes(gzip.compress(json.dumps(RECORD).encode()))
    return directory


def _v2(boards: FrozenBoards, **args) -> dict:
    return view.search_job_board_v2(
        args, lambda a: boards("search_job_board", a) or NOT_FOUND, view.BoardJobs(boards, None)
    )


def test_posted_after_reads_unpadded_dates_month_names_and_spans():
    for raw, read in (
        ("2026-09-4", "2026-09-04"),
        ("2026/9/04", "2026-09-04"),
        ("Sep 4 2026", "2026-09-04"),
        ("September 4th, 2026", "2026-09-04"),
        ("4 Sep 2026", "2026-09-04"),
        ("90", "90"),
        ("90d", "90"),
        ("90 days ago", "90"),
    ):
        assert view.read_posted_after(raw) == (read, None), raw
    assert view.read_posted_after("12 weeks") == ("84", "posted_after '12 weeks' was read as 84 days")
    assert view.read_posted_after("2026-09")[0] == "2026-09-01"
    assert view.read_posted_after("20000")[0] == str(view.MAX_DAYS_BACK)
    for bad in ("2023?", "202....", "2026-02-30"):
        with pytest.raises(view.PostedAfterError, match="Sep 4 2026"):
            view.read_posted_after(bad)


def test_page_size_and_match_are_clamped_with_a_note():
    assert view.read_page_size(None) == (8, None)
    assert view.read_page_size(40) == (25, "page_size 40 is over the cap of 25, so 25 were listed")
    assert view.read_page_size("x")[0] == 8
    assert view.read_match("TITLE") == ("title", None)
    assert view.read_match("titles")[0] == "any" and "not 'title' or 'any'" in view.read_match("titles")[1]


def test_keyword_terms_split_words_keep_quoted_phrases_and_drop_stop_words():
    assert view.keyword_terms("legal and compliance") == ["legal", "compliance"]
    assert view.keyword_terms('"data engineer" Snowflake') == ["data engineer", "Snowflake"]
    assert view.keyword_terms("the of") == ["the", "of"]


@pytest.mark.parametrize(
    ("label", "kept"),
    [
        ("4106 - PS Services Delivery Domestic", False),
        ("Professional Services Engineering - Global 1009486", False),
        ("Food & Beverage - 35", False),
        ("Retail|201", False),
        ("SU5.Chief Product Office", False),
        ("Securiti_Nitin Ahuja 1010018", False),
        ("Securiti_MohammedMaqsood", False),
        ("Development Tooling - Connectors (Rick's Team)", False),
        ("Dr. Vernon Fanning", False),
        ("Software Engineering (6J)", True),
        ("APRN: Women's Health", True),
        ("2026-2027 New Grad", True),
        ("Axon EVG_R&D", True),
        ("Professional Services", True),
    ],
)
def test_board_labels_drop_codes_and_personal_names(label, kept):
    assert (view.board_label(label) == label) is kept


def test_v2_pages_step_through_every_match_with_title_matches_first(frozen_dir):
    boards = FrozenBoards(frozen_dir)
    first = _v2(boards, company="Zephyr Tools", keyword="data engineer")
    assert first["matched_title"] == 5 and first["matched_any"] == 11
    assert [j["title_match"] for j in first["jobs"]] == [True] * 5 + [False] * 3
    assert first["next_page"] == 2 and first["listed"] == "jobs 1-8 of 11 (matched_any); title matches first"
    second = _v2(boards, company="Zephyr Tools", keyword="data engineer", page=2)
    assert len(second["jobs"]) == 3 and second["next_page"] is None
    every = {j["url"] for j in first["jobs"] + second["jobs"]}
    assert len(every) == 11
    titles = _v2(boards, company="Zephyr Tools", keyword="data engineer", match="title", page_size=40)
    assert len(titles["jobs"]) == 5 and "over the cap of 25" in titles["note"]
    assert "matched" not in first and "by_team" not in first and "jobs_listed" not in first


def test_v2_labels_name_what_they_are_and_leave_out_codes_and_people(frozen_dir):
    result = _v2(FrozenBoards(frozen_dir), company="Zephyr Tools", page_size=25)
    assert result["by_board_department_label"] == [
        {"name": "Data Platform", "count": 5},
        {"name": "Legal", "count": 1},
    ]
    assert result["by_board_team_label"] == []
    designer = next(j for j in result["jobs"] if j["title"].startswith("Designer"))
    assert designer["board_department_label"] is None and designer["board_team_label"] is None


def test_multi_word_keywords_match_all_words_then_any_word(frozen_dir):
    boards = FrozenBoards(frozen_dir)
    both = _v2(boards, company="Zephyr Tools", keyword="legal and compliance")
    assert both["matched_any"] == 1 and both["keyword_interpreted_as"] == 'all of "legal", "compliance", in any order'
    either = _v2(boards, company="Zephyr Tools", keyword="legal finance")
    assert either["matched_any"] == 1 and either["keyword_interpreted_as"].startswith("any of")
    assert "no job has all of" in either["note"]
    phrase = _v2(boards, company="Zephyr Tools", keyword='"compliance legal"')
    assert phrase["matched_any"] == 0 and phrase["keyword_interpreted_as"] == '"compliance legal" as one phrase'


def test_a_short_posted_after_window_with_no_match_says_it_is_not_an_as_of_date(frozen_dir):
    boards = FrozenBoards(frozen_dir)
    short = _v2(boards, company="Zephyr Tools", keyword="designer", posted_after="Dec 1 2026")
    assert short["matched_any"] == 0 and view.POSTED_AFTER_NOTE in short["note"]
    bad = _v2(boards, company="Zephyr Tools", posted_after="2023?")
    assert "pass a date such as 2026-09-04" in bad["error"]


def test_v2_environment_pages_a_recorded_result_and_shows_the_v2_schema():
    env = GtmResearchEnvironment(snapshot_dir=str(SNAPSHOT_DIR), max_turns=8)
    schema = {t["function"]["name"]: t["function"] for t in env.get_tools_schema()}
    assert schema["search_job_board"]["description"] == JOB_BOARD_DESCRIPTION_V2
    assert {"page_size", "match"} <= set(schema["search_job_board"]["parameters"]["properties"])
    result = json.loads(env._call_tool("search_job_board", {"company": "ACME FOODS", "keyword": "lookwell bi"}))
    assert result["matched_any"] == 12 and len(result["jobs"]) == 8 and result["next_page"] == 2
    rest = json.loads(
        env._call_tool("search_job_board", {"company": "ACME FOODS", "keyword": "lookwell bi", "page": 2})
    )
    assert len(rest["jobs"]) == 4 and rest["next_page"] is None
    over = json.loads(env._call_tool("web_search", {"query": "acme foods uses lookwell bi", "max_results": 50}))
    assert "over the cap of 8" in over.get("note", "") or "error" in over


def test_v1_keeps_the_schema_and_descriptions_it_had():
    env = GtmResearchEnvironment(snapshot_dir=str(SNAPSHOT_DIR), max_turns=8, tool_view="v1")
    schema = {t["function"]["name"]: t["function"] for t in env.get_tools_schema()}
    assert schema["search_job_board"]["parameters"] == TOOL_PARAMETERS["search_job_board"]
    assert tool_parameters("v1") is TOOL_PARAMETERS
    assert schema["search_job_board"]["description"] == tool_descriptions(ToolOutputLimits())["search_job_board"]
    result = json.loads(env._call_tool("search_job_board", {"company": "ACME FOODS", "keyword": "lookwell bi"}))
    assert result["matched"] == 12 and "jobs_listed" in result and "matched_any" not in result
    with pytest.raises(ValueError, match="tool_view"):
        GtmResearchEnvironment(snapshot_dir=str(SNAPSHOT_DIR), tool_view="v3")


def test_v2_matches_gtm_bench_on_frozen_boards_and_recorded_results():
    calls = json.loads(gzip.decompress((PARITY_DIR / "calls.json.gz").read_bytes()))
    boards = FrozenBoards(PARITY_DIR / "boards")
    jobs = view.BoardJobs(boards, None)
    assert len(calls["frozen"]) == 200 and calls["recorded"]
    for case in calls["frozen"]:
        got = view.search_job_board_v2(case["args"], lambda a: boards("search_job_board", a) or NOT_FOUND, jobs)
        assert json.loads(json.dumps(got)) == case["expected"], case["args"]
    for case in calls["recorded"]:
        pages = case["pages"]
        got = view.search_job_board_v2(
            case["args"],
            lambda a, pages=pages: pages.get(str(a.get("page", 1)), {"error": "not in snapshot"}),
            lambda r: None,
        )
        assert json.loads(json.dumps(got)) == case["expected"], case["args"]


def test_snapshot_day_is_today_for_frozen_job_lists(frozen_dir):
    found = view.BoardJobs(FrozenBoards(frozen_dir), None)(
        FrozenBoards(frozen_dir)("search_job_board", {"company": "Zephyr Tools"})
    )
    assert found["today"] == date(2026, 12, 3) and len(found["jobs"]) == 23


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
