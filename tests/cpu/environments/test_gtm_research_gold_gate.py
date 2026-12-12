"""gold_gated_share: under evidence_credit "on", the share term of team_tech, team_tech_norm and funding_screen counts
only when the reply matches at least one gold item. team_unbacked_gold_credit: the recall credit of a found gold team no
shown text backs. Both default to the old grading. text_amounts skips a number it cannot read. Companies, URLs and pages
are made up."""

import json

import pytest

from halo.environments.tasks.gtm_research.environment import GRADE_KEY, GtmResearchEnvironment
from halo.environments.tasks.gtm_research.grading import (
    EVIDENCE_UNSUPPORTED_CREDIT,
    EpisodeEvidence,
    grade,
    prompt_amount_floor,
    text_amounts,
)
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")

TEAM_GOLD = {"company": "Juniper Labs", "tech": "Snowflake", "yes": [{"name": "Payments Risk"}], "grey": []}
TEAM_PAGE = (
    "https://boards.greenhouse.io/juniperlabs/jobs/1",
    "Juniper Labs is hiring a Data Engineer for the Payments Risk team, which runs on Snowflake. "
    "Our Analytics Platform group also builds on Snowflake.",
)
GOLD_TEAM = {"name": "Payments Risk", "evidence_url": TEAM_PAGE[0]}
LABEL_TEAM = {"name": "Analytics Platform", "evidence_url": TEAM_PAGE[0]}

FUNDING_PROMPT = "Which US companies announced a Series C round of at least $100 million in May 2026?"
FUNDING_GOLD = {
    "rounds": [
        {"name": "Alder Robotics", "aliases": [], "amount_usd": 200_000_000},
        {"name": "Birch Bio", "aliases": [], "amount_usd": 150_000_000},
    ]
}
FUNDING_PAGE = ("https://news.example/may", "Alder Robotics raised $200 million. Cedar Labs closed a $120M Series C.")

GATED = {"gold_gated_share": ["team_tech", "team_tech_norm", "funding_screen"]}


def fetched(*pages):
    ev = EpisodeEvidence()
    for url, text in pages:
        ev.add_tool_result("fetch_page", {"url": url}, json.dumps({"url": url, "content": text}))
    return ev


def on(rule, reply, gold, ev, prompt=None, **kw):
    return grade(rule, reply, gold, evidence_credit="on", evidence=ev, prompt=prompt, **kw)


@pytest.mark.parametrize("rule", ["team_tech", "team_tech_norm"])
def test_backed_labels_with_no_gold_team_lose_the_share_term(rule):
    reply = {"teams": [LABEL_TEAM]}
    old = on(rule, reply, TEAM_GOLD, fetched(TEAM_PAGE))
    assert old.breakdown["evidence"]["supported_items"] == 1
    assert old.score == pytest.approx(0.2)
    gated = on(rule, reply, TEAM_GOLD, fetched(TEAM_PAGE), **GATED)
    assert gated.score == 0.0
    assert gated.breakdown["evidence"]["share"] == 0.0


@pytest.mark.parametrize("rule", ["team_tech", "team_tech_norm"])
def test_one_gold_team_restores_the_share_term(rule):
    reply = {"teams": [GOLD_TEAM, LABEL_TEAM]}
    old = on(rule, reply, TEAM_GOLD, fetched(TEAM_PAGE))
    gated = on(rule, reply, TEAM_GOLD, fetched(TEAM_PAGE), **GATED)
    # Both items backed; the label is a backed extra costing a quarter.
    assert gated.score == old.score == pytest.approx(0.2 + 0.8 * 1 / 1.25)


@pytest.mark.parametrize("rule", ["team_tech", "team_tech_norm"])
def test_an_unbacked_gold_team_earns_the_set_credit(rule):
    reply = {"teams": [{"name": "Payments Risk", "evidence_url": "https://never.example/shown"}]}
    old = on(rule, reply, TEAM_GOLD, fetched(TEAM_PAGE))
    assert old.score == pytest.approx(0.8 * 0.25)
    half = on(rule, reply, TEAM_GOLD, fetched(TEAM_PAGE), team_unbacked_gold_credit=0.5)
    assert half.score == pytest.approx(0.8 * 0.5)


def test_team_unbacked_gold_credit_leaves_other_rules_alone():
    reply = {"companies": [{"name": "Alder Robotics", "amount_usd": 200e6}]}
    old = on("funding_screen", reply, FUNDING_GOLD, EpisodeEvidence(), FUNDING_PROMPT)
    new = on("funding_screen", reply, FUNDING_GOLD, EpisodeEvidence(), FUNDING_PROMPT, team_unbacked_gold_credit=0.5)
    assert new.score == old.score == pytest.approx(0.8 * 0.25 / 2)


def test_one_backed_non_gold_company_scores_zero_under_the_gate():
    reply = {"companies": [{"name": "Cedar Labs", "amount_usd": 120e6}]}
    old = on("funding_screen", reply, FUNDING_GOLD, fetched(FUNDING_PAGE), FUNDING_PROMPT)
    assert old.breakdown["evidence"]["supported_extras"] == 1
    assert old.score == pytest.approx(0.2)
    assert on("funding_screen", reply, FUNDING_GOLD, fetched(FUNDING_PAGE), FUNDING_PROMPT, **GATED).score == 0.0
    # One gold round alongside it brings the share back.
    both = {"companies": [{"name": "Alder Robotics", "amount_usd": 200e6}, *reply["companies"]]}
    assert on("funding_screen", both, FUNDING_GOLD, fetched(FUNDING_PAGE), FUNDING_PROMPT, **GATED).score == (
        pytest.approx(0.2 + 0.8 * 0.5 / 1.25)
    )


CASES = [
    ("team_tech_norm", {"teams": [LABEL_TEAM]}, TEAM_GOLD, fetched(TEAM_PAGE), None),
    ("team_tech_norm", {"teams": [GOLD_TEAM, LABEL_TEAM]}, TEAM_GOLD, fetched(TEAM_PAGE), None),
    ("team_tech", {"teams": [{"name": "Payments Risk"}]}, TEAM_GOLD, EpisodeEvidence(), None),
    (
        "funding_screen",
        {"companies": [{"name": "Cedar Labs", "amount_usd": 120e6}]},
        FUNDING_GOLD,
        fetched(FUNDING_PAGE),
        FUNDING_PROMPT,
    ),  # fmt: skip
    (
        "mna_screen",
        {"targets": [{"name": "Granite Soft"}]},
        {"targets": [{"name": "Granite Soft"}]},
        EpisodeEvidence(),
        None,
    ),  # fmt: skip
]


@pytest.mark.parametrize(("rule", "reply", "gold", "ev", "prompt"), CASES)
def test_the_defaults_grade_as_before(rule, reply, gold, ev, prompt):
    default = on(rule, reply, gold, ev, prompt)
    explicit = on(rule, reply, gold, ev, prompt, gold_gated_share=(), team_unbacked_gold_credit=0.25)
    assert EVIDENCE_UNSUPPORTED_CREDIT == 0.25
    assert (explicit.score, explicit.breakdown) == (default.score, default.breakdown)
    # Off, neither setting changes anything.
    off = grade(rule, reply, gold, **GATED, team_unbacked_gold_credit=0.5)
    assert off.score == grade(rule, reply, gold).score


def test_settings_outside_the_rules_are_refused():
    with pytest.raises(ValueError, match="gold_gated_share takes only"):
        grade("mna_screen", {}, {}, gold_gated_share=["mna_screen"])
    with pytest.raises(ValueError, match="list of rules"):
        grade("team_tech", {}, {}, gold_gated_share="team_tech")
    with pytest.raises(ValueError, match="team_unbacked_gold_credit"):
        grade("team_tech", {}, {}, team_unbacked_gold_credit=1.5)
    with pytest.raises(ValueError, match="gold_gated_share"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, gold_gated_share=["open_stack"])
    with pytest.raises(ValueError, match="team_unbacked_gold_credit"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, team_unbacked_gold_credit=-0.1)
    env = GtmResearchEnvironment(snapshot_dir=SNAPSHOT)
    assert (env.gold_gated_share, env.team_unbacked_gold_credit) == (frozenset(), 0.25)


def test_the_environment_passes_both_settings():
    env = GtmResearchEnvironment(
        snapshot_dir=SNAPSHOT, max_turns=8, evidence_credit="on", team_unbacked_gold_credit=0.5, **GATED
    )
    row = {"answer": json.dumps(TEAM_GOLD), "family": "team_tech", "grading_rule": "team_tech_norm", "task_id": "T-1"}
    ids, _ = env.reset(["Which teams inside Juniper Labs use Snowflake?"], [row])
    env.step(ids, [json.dumps({"teams": [{"name": "Payments Risk"}]})], [{"finish_reason": "stop"}])
    trajectory = env.get_trajectories(ids)[0]
    # Nothing was shown: the gold team is unbacked and earns half its credit, and the share is 0 either way.
    assert trajectory.info[GRADE_KEY]["score"] == pytest.approx(0.8 * 0.5)


def test_text_amounts_skips_a_number_it_cannot_read():
    assert text_amounts("The round was $1.51.8 billion") == []
    assert text_amounts("Valued at $1.51.8 billion after a $200 million raise") == [200e6]
    assert prompt_amount_floor("Which rounds of $1.51.8 billion or at least $100 million closed?") == 100e6
    assert text_amounts("€12m seed, CHF 20 million, 12,5 millions d'euros, US$1.2B") == [12e6, 20e6, 12.5e6, 1.2e9]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
