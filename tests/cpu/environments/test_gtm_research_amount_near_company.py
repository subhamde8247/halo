"""amount_near_company: under evidence_credit "on", funding_screen backs a listed company only with an amount written
within AMOUNT_NEAR_COMPANY_WINDOW characters of its name, and reads the €, £ and ₹ marks of shown pages. Off, grading
is as before. Companies, URLs and pages are made up."""

import json

import pytest

from halo.environments.tasks.gtm_research.environment import GRADE_KEY, GtmResearchEnvironment
from halo.environments.tasks.gtm_research.grading import (
    AMOUNT_NEAR_COMPANY_WINDOW,
    EpisodeEvidence,
    grade,
)
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
PROMPT = "Which German companies announced a Series B round of at least $10 million in May 2026?"
GOLD = {"rounds": [{"name": "Alder Robotics", "aliases": [], "amount_usd": 32_000_000}]}
REPLY = {"companies": [{"name": "Alder Robotics", "amount_usd": 32e6}]}
NEAR = {"amount_near_company": ["funding_screen"]}


def fetched(text, url="https://news.example/may"):
    ev = EpisodeEvidence()
    ev.add_tool_result("fetch_page", {"url": url}, json.dumps({"url": url, "content": text}))
    return ev


def supported(text, reply=REPLY, **kw):
    result = grade("funding_screen", reply, GOLD, evidence_credit="on", evidence=fetched(text), prompt=PROMPT, **kw)
    return result.breakdown["evidence"]["supported_items"]


@pytest.mark.parametrize(
    "text",
    [
        "Berlin's Alder Robotics raised €30 million in a Series B.",
        "Alder Robotics closes £25m Series B",
        "Alder Robotics raised EUR 30 million.",
        "Alder Robotics raised $32 million.",
    ],
)
def test_an_amount_beside_the_name_backs_in_any_currency_mark(text):
    assert supported(text, **NEAR) == 1


def test_euro_and_pound_marks_back_only_under_the_setting():
    assert supported("Alder Robotics raised €30 million in a Series B.") == 0
    assert supported("Alder Robotics closes £25m Series B") == 0


def test_an_amount_far_from_the_name_does_not_back():
    gap = "x" * (AMOUNT_NEAR_COMPANY_WINDOW + 1)
    far = f"Alder Robotics opened an office. {gap} Cedar Labs raised $32 million."
    assert supported(far) == 1
    assert supported(far, **NEAR) == 0
    # The amount may come before the name, inside the window.
    assert supported("A $32 million Series B for Alder Robotics.", **NEAR) == 1


def test_a_neighbours_amount_in_a_roundup_does_not_back():
    roundup = (
        "Alder Robotics raised $4 million in seed funding to build warehouse arms for logistics companies across Europe "
        "and the Nordics, with customers in Germany. "
        + "Its investors include several regional funds. " * 2
        + "Cedar Labs raised $32 million."
    )
    assert supported(roundup) == 1
    assert supported(roundup, **NEAR) == 0


def test_the_setting_is_refused_outside_its_rules():
    with pytest.raises(ValueError, match="amount_near_company takes only"):
        grade("team_tech", {}, {}, amount_near_company=["team_tech"])
    with pytest.raises(ValueError, match="list of rules"):
        grade("funding_screen", {}, {}, amount_near_company="funding_screen")
    with pytest.raises(ValueError, match="amount_near_company"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, amount_near_company=["mna_screen"])
    assert GtmResearchEnvironment(snapshot_dir=SNAPSHOT).amount_near_company == frozenset()


def test_the_environment_passes_the_setting():
    env = GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=8, evidence_credit="on", **NEAR)
    row = {"answer": json.dumps(GOLD), "family": "funding_screen", "grading_rule": "funding_screen", "task_id": "F-1"}
    ids, _ = env.reset([PROMPT], [row])
    env.step(ids, [json.dumps(REPLY)], [{"finish_reason": "stop"}])
    assert env.amount_near_company == frozenset({"funding_screen"})
    # Nothing was shown: the gold round is unbacked, so it earns EVIDENCE_UNSUPPORTED_CREDIT of the recall term.
    assert env.get_trajectories(ids)[0].info[GRADE_KEY]["score"] == pytest.approx(0.8 * 0.25)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
