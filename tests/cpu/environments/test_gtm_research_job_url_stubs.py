"""A shortened search_job_board result keeps the title and url of its first ``elided_job_urls`` listed jobs, so a
hiring answer can cite postings it found without searching the board again; the job list stays under
``STUB_JOB_LIST_CHARS``. Other tools' stubs are gtm_bench's, and ``elided_job_urls: 0`` gives gtm_bench's
search_job_board stub too. Boards and postings are made up; the environment test replays the shared test snapshot."""

import json

import pytest

from halo.environments.tasks.gtm_research.context_budget import (
    DEFAULT_ELIDED_JOB_URLS,
    ELIDED_RESULT_PREFIX,
    STUB_JOB_LIST_CHARS,
    elided_result,
)
from halo.environments.tasks.gtm_research.environment import GtmResearchEnvironment
from halo.environments.tasks.gtm_research.tool_schemas import MAX_PAGE_SIZE
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
BOARD_ARGS = {"company": "Alder Robotics", "keyword": "engineer"}


def _board(n: int, url=lambda k: f"https://job-boards.greenhouse.io/alderrobotics/jobs/{4000 + k}") -> str:
    jobs = [{"title": f"Software Engineer {k}", "location": "London", "url": url(k)} for k in range(n)]
    return json.dumps({"company": "Alder Robotics", "matched_any": n + 10, "jobs": jobs})


def _urls(stub: str) -> list[str]:
    return [line.rsplit(": ", 1)[1] for line in stub.splitlines() if line.startswith("- ")]


def test_the_default_keeps_a_whole_page():
    assert DEFAULT_ELIDED_JOB_URLS == MAX_PAGE_SIZE == 25


def test_a_board_stub_keeps_its_listed_urls():
    stub = elided_result("search_job_board", BOARD_ARGS, _board(3))
    assert stub == (
        f'{ELIDED_RESULT_PREFIX} search_job_board company "Alder Robotics" keyword "engineer": 13 matched, 3 listed. '
        "First lines: Software Engineer 0; Software Engineer 1; Software Engineer 2\n"
        "Listed jobs:\n"
        "- Software Engineer 0: https://job-boards.greenhouse.io/alderrobotics/jobs/4000\n"
        "- Software Engineer 1: https://job-boards.greenhouse.io/alderrobotics/jobs/4001\n"
        "- Software Engineer 2: https://job-boards.greenhouse.io/alderrobotics/jobs/4002"
    )


def test_the_cap_keeps_the_first_jobs_and_says_how_many_it_left_out():
    stub = elided_result("search_job_board", BOARD_ARGS, _board(40))
    urls = _urls(stub)
    assert len(urls) == DEFAULT_ELIDED_JOB_URLS
    assert urls[0].endswith("/4000") and urls[-1].endswith("/4024")
    assert stub.endswith("(15 more listed jobs not kept)")
    assert len(_urls(elided_result("search_job_board", BOARD_ARGS, _board(40), job_urls=5))) == 5


def _long_url(k: int) -> str:
    return f"https://acme.wd5.myworkdayjobs.com/en-US/External/job/{'x' * 300}_{k}"


def test_long_urls_and_titles_stay_under_the_size_bound():
    long_url = _long_url
    content = json.dumps({"matched_any": 25, "jobs": [{"title": "T" * 500, "url": long_url(k)} for k in range(25)]})
    stub = elided_result("search_job_board", BOARD_ARGS, content)
    listed = stub.split("\nListed jobs:\n", 1)[1]
    assert len(listed) <= STUB_JOB_LIST_CHARS + len("\n(25 more listed jobs not kept)")
    kept = _urls(stub)
    assert 0 < len(kept) < 25 and all(u == long_url(k) for k, u in enumerate(kept))
    assert stub.endswith(f"({25 - len(kept)} more listed jobs not kept)")
    assert all(len(line.split(": ", 1)[0]) <= len("- ") + 80 + 1 for line in listed.splitlines()[:-1])


def test_jobs_without_a_url_and_errors_add_nothing():
    no_urls = json.dumps({"matched_any": 2, "jobs": [{"title": "Data Engineer"}, {"title": "Analyst"}]})
    assert "Listed jobs" not in elided_result("search_job_board", BOARD_ARGS, no_urls)
    assert "Listed jobs" not in elided_result("search_job_board", BOARD_ARGS, json.dumps({"error": "no board"}))


@pytest.mark.parametrize(
    ("name", "arguments", "content"),
    [
        (
            "web_search",
            {"query": "alder robotics jobs"},
            json.dumps({"results": [{"title": "A", "url": "https://a"}]}),
        ),
        ("fetch_page", {"url": "https://a.example", "offset": 6000}, json.dumps({"content": "x" * 900})),
        # A result shaped like a board's, under another tool's name, keeps gtm_bench's stub.
        ("fetch_page", {"url": "https://a.example"}, _board(3)),
    ],
)
def test_other_tools_stubs_are_unchanged(name, arguments, content):
    assert elided_result(name, arguments, content) == elided_result(name, arguments, content, job_urls=0)
    assert "Listed jobs" not in elided_result(name, arguments, content)


def test_zero_gives_the_old_stub():
    stub = elided_result("search_job_board", BOARD_ARGS, _board(3), job_urls=0)
    assert stub == (
        f'{ELIDED_RESULT_PREFIX} search_job_board company "Alder Robotics" keyword "engineer": 13 matched, 3 listed. '
        "First lines: Software Engineer 0; Software Engineer 1; Software Engineer 2"
    )


def _board_then_search(env) -> list[str]:
    ids, _ = env.reset(["Research question."], [{"answer": json.dumps({"count": 1}), "family": "people_count"}])
    calls = [
        ("search_job_board", {"company": "ACME FOODS", "keyword": "lookwell bi"}),
        ("web_search", {"query": "acme foods uses lookwell bi", "max_results": 5}),
    ]
    step = None
    for n, (name, args) in enumerate(calls):
        call = {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        step = env.step(ids, [""], [{"finish_reason": "stop", "tool_calls": [call]}])[0]
    return [m["content"] for m in step.observation if m["role"] == "tool"]


def test_the_environment_kwarg_sets_the_stub_and_zero_restores_the_old_one():
    common = {"snapshot_dir": SNAPSHOT, "max_turns": 8, "keep_tool_results": 1}
    default = GtmResearchEnvironment(**common)
    old = GtmResearchEnvironment(**common, elided_job_urls=0)
    assert (default.elided_job_urls, old.elided_job_urls) == (DEFAULT_ELIDED_JOB_URLS, 0)
    new_stub, _ = _board_then_search(default)
    old_stub, _ = _board_then_search(old)
    assert new_stub.startswith(f"{ELIDED_RESULT_PREFIX} search_job_board") and old_stub in new_stub
    assert "\nListed jobs:\n- " in new_stub and "Listed jobs" not in old_stub


def test_a_negative_count_is_refused():
    with pytest.raises(ValueError, match="elided_job_urls"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, elided_job_urls=-1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
