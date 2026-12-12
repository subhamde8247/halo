"""count_near_shown: under evidence_credit "on", a hiring count is backed only when it is within COUNT_NEAR_SHOWN_RATIO
either way of a count a search_job_board call for that same company returned for its query (a match total, one summed
over the company's distinct queries, or a count of distinct postings listed). Off, a count at or below the largest
figure shown is backed, so a small guess passes. Companies, boards and postings are made up."""

import json

import pytest
import yaml

from halo.environments.tasks.gtm_research.environment import GRADE_KEY, GtmResearchEnvironment
from halo.environments.tasks.gtm_research.grading import (
    COUNT_NEAR_SHOWN_RATIO,
    HIRING_BACKED_CREDIT,
    EpisodeEvidence,
    grade,
)
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
RECIPES = REPO_ROOT / "examples/grpo/environmental/gptoss/vllm"
RULE = "hiring_rank_range_tied"
PROMPT = (
    "How many open engineering roles do Alder Robotics (alderrobotics.com), Birch Analytics (birchanalytics.com) and "
    "Cedar Labs (cedarlabs.io) each have as of 5 December 2026? Rank them from most to fewest."
)
GOLD = {
    "counts": [
        {"name": "Alder Robotics", "domain": "alderrobotics.com", "count_range": [20, 24]},
        {"name": "Birch Analytics", "domain": "birchanalytics.com", "count_range": [8, 10]},
        {"name": "Cedar Labs", "domain": "cedarlabs.io", "count_range": [2, 3]},
    ]
}
NEAR = {"count_near_shown": [RULE]}


def board(domain, keyword, matched_title, matched_any, total_jobs=200, jobs=0, departments=(), page=None):
    """A search_job_board call and its result, shaped as tool_view v2 writes it."""
    slug = domain.split(".")[0]
    args = {"company": domain, "keyword": keyword, "match": "title"}
    if page is not None:
        args["page"] = page
    result = {
        "company": domain,
        "provider": "greenhouse",
        "board": {"provider": "greenhouse", "slug": slug, "url": f"https://job-boards.greenhouse.io/{slug}"},
        "keyword": keyword,
        "total_jobs": total_jobs,
        "matched_title": matched_title,
        "matched_any": matched_any,
        "by_board_department_label": [{"name": name, "count": count} for name, count in departments],
        "jobs": [
            {
                "title": f"Software Engineer {k}",
                "title_match": True,
                "published": "2026-11-20T09:00:00Z",
                "url": f"https://job-boards.greenhouse.io/{slug}/jobs/{k}",
            }
            for k in range(jobs)
        ],
    }
    return "search_job_board", args, json.dumps(result)


def evidence(*calls):
    ev = EpisodeEvidence()
    for name, args, result in calls:
        ev.add_tool_result(name, args, result)
    return ev


def reply(alder, birch, cedar):
    return {
        "ranking": [
            {"company": "Alder Robotics", "count": alder},
            {"company": "Birch Analytics", "count": birch},
            {"company": "Cedar Labs", "count": cedar},
        ]
    }


SHOWN = evidence(
    board("alderrobotics.com", "engineer", matched_title=22, matched_any=60),
    board("birchanalytics.com", "engineer", matched_title=9, matched_any=30),
    board("cedarlabs.io", "engineer", matched_title=2, matched_any=11),
)


def run(answer, ev=SHOWN, **kw):
    return grade(RULE, answer, GOLD, evidence_credit="on", evidence=ev, prompt=PROMPT, **kw)


def backed(answer, ev=SHOWN, **kw):
    return [row["backed"] for row in run(answer, ev, **kw).breakdown["counts"]]


def test_a_count_near_a_figure_shown_for_its_company_is_backed():
    assert backed(reply(22, 9, 2), **NEAR) == [True, True, True]
    # Within the ratio either way of the shown 22 (or 60), not outside it.
    assert backed(reply(30, 9, 2), **NEAR)[0]
    assert backed(reply(16, 9, 2), **NEAR)[0]
    assert not backed(reply(32, 9, 2), **NEAR)[0]
    assert 22 * COUNT_NEAR_SHOWN_RATIO < 32 and 60 / COUNT_NEAR_SHOWN_RATIO > 32


def test_a_figure_shown_for_a_different_company_does_not_back():
    swapped = evidence(
        board("alderrobotics.com", "engineer", matched_title=9, matched_any=9),
        board("birchanalytics.com", "engineer", matched_title=40, matched_any=40),
    )
    # Birch's 9 was shown only for Alder; under the default it is below Birch's largest figure, so it passes, as does
    # Alder's 22, below its board total.
    assert backed(reply(22, 9, 2), swapped) == [True, True, False]
    assert backed(reply(22, 9, 2), swapped, **NEAR) == [False, False, False]


def test_a_small_guess_below_the_shown_figures_is_not_backed():
    guess = reply(8, 5, 1)
    assert backed(guess) == [True, True, True]
    assert backed(guess, **NEAR) == [False, False, False]
    assert run(guess, **NEAR).score == 0.0
    assert run(guess).score > 0.0


def test_board_totals_and_department_counts_do_not_back():
    ev = evidence(
        board("alderrobotics.com", "engineer", 22, 60, total_jobs=140, departments=[("Engineering", 5), ("Sales", 3)])
    )
    assert backed(reply(140, 9, 2), ev, **NEAR)[0] is False
    assert backed(reply(5, 9, 2), ev, **NEAR)[0] is False
    assert backed(reply(5, 9, 2), ev)[0] is True


def test_a_total_summed_over_distinct_queries_is_backed_and_a_second_page_is_not_a_new_query():
    ev = evidence(
        board("alderrobotics.com", "software engineer", matched_title=12, matched_any=13),
        board("alderrobotics.com", "data engineer", matched_title=10, matched_any=11),
        board("alderrobotics.com", "data engineer", matched_title=10, matched_any=11, page=2),
    )
    assert backed(reply(22, 9, 2), ev, **NEAR)[0]
    assert backed(reply(24, 9, 2), ev, **NEAR)[0]
    # 12 + 10 + 10 would count the paged query twice; 45 is near no shown count or sum.
    assert not backed(reply(45, 9, 2), ev, **NEAR)[0]


def test_a_count_of_distinct_listed_postings_is_backed():
    ev = evidence(
        board("cedarlabs.io", "backend", matched_title=7, matched_any=7, jobs=3),
        board("cedarlabs.io", "frontend", matched_title=7, matched_any=7, jobs=3),
    )
    # Both calls list the same three postings: 3 distinct, not 6.
    assert backed(reply(22, 9, 3), ev, **NEAR)[2]


def test_zero_is_backed_only_by_a_shown_zero():
    ev = evidence(board("cedarlabs.io", "engineer", matched_title=0, matched_any=4))
    assert backed(reply(22, 9, 0), ev, **NEAR)[2]
    ev = evidence(board("cedarlabs.io", "engineer", matched_title=1, matched_any=4))
    assert not backed(reply(22, 9, 0), ev, **NEAR)[2]


@pytest.mark.parametrize(
    "answer",
    [reply(22, 9, 2), reply(8, 5, 1), reply(30, 12, 1), reply(140, 9, 0), reply(22, None, 3), {"ranking": []}],
)
def test_off_grades_as_before(answer):
    default = run(answer)
    for off in ({}, {"count_near_shown": []}, {"count_near_shown": ["hiring_rank_tied"]}):
        result = run(answer, **off)
        assert (result.score, result.breakdown, result.error) == (default.score, default.breakdown, default.error)


def test_off_scores_the_small_guess_as_the_default_rule_does():
    # Every count is backed under the default, so each company earns the backed ladder of its count credit.
    result = run(reply(8, 5, 1))
    ladder = [HIRING_BACKED_CREDIT + (1 - HIRING_BACKED_CREDIT) * row["credit"] for row in result.breakdown["counts"]]
    order = result.breakdown["order"]["agreement"]
    assert result.score == pytest.approx(0.7 * order + 0.3 * sum(ladder) / 3, abs=1e-6)


def test_the_setting_is_refused_outside_its_rules():
    with pytest.raises(ValueError, match="count_near_shown takes only"):
        grade("funding_screen", {}, {}, count_near_shown=["funding_screen"])
    with pytest.raises(ValueError, match="list of rules"):
        grade(RULE, {}, GOLD, count_near_shown=RULE)
    with pytest.raises(ValueError, match="count_near_shown"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, count_near_shown=["hiring_rank_range"])
    assert GtmResearchEnvironment(snapshot_dir=SNAPSHOT).count_near_shown == frozenset()


def test_the_environment_passes_the_setting():
    env = GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=8, evidence_credit="on", **NEAR)
    row = {"answer": json.dumps(GOLD), "family": "hiring_rank_range", "grading_rule": RULE, "task_id": "H-1"}
    ids, _ = env.reset([PROMPT], [row])
    env.step(ids, [json.dumps(reply(22, 9, 2))], [{"finish_reason": "stop"}])
    assert env.count_near_shown == frozenset({RULE})
    # No job-board call ran, so no count is backed.
    assert env.get_trajectories(ids)[0].info[GRADE_KEY]["score"] == 0.0


@pytest.mark.parametrize(
    "recipe",
    [
        "gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml",
        "gptoss-20b-gtm-research-lora-ep1-ttfs-eval-onebox.yaml",
        "gptoss-20b-gtm-research-lora-ep1-main-eval-onebox.yaml",
    ],
)
def test_the_recipes_leave_it_unset(recipe):
    kwargs = yaml.safe_load((RECIPES / recipe).read_text())["environment_kwargs"]
    assert "count_near_shown" not in kwargs


@pytest.mark.parametrize(
    "recipe",
    ["gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml", "gptoss-20b-gtm-research-lora-ep1-mixed-eval-onebox.yaml"],
)
def test_the_mixed_recipes_set_it_on_the_hiring_rule_and_build(recipe):
    kwargs = yaml.safe_load((RECIPES / recipe).read_text())["environment_kwargs"]
    assert kwargs["count_near_shown"] == [RULE]
    env = GtmResearchEnvironment(**{**kwargs, "snapshot_dir": SNAPSHOT, "frozen_boards_repo": None})
    assert env.count_near_shown == frozenset({RULE})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
