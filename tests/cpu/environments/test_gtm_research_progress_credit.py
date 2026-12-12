"""progress_credit: a training-only reward for how far an episode's research got toward the gold answer, paid as the
shaping component progress_credit = w x progress_share x (1 - score) beside the unchanged score. funding_screen
measures gold rounds a shown text names with the amount near the name; team_tech measures gold teams a page the reply
cites backs, through a listed gold team or a name read from a posting. Unset, grading and reward are as before.
Companies, URLs and pages are made up."""

import json

import pytest
import yaml

from halo.environments.tasks.gtm_research.environment import (
    EVIDENCE_KEY,
    GRADE_KEY,
    PROGRESS_CREDIT_COMPONENT,
    GtmResearchEnvironment,
)
from halo.environments.tasks.gtm_research.grading import EpisodeEvidence, grade, progress_share
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
RECIPES = REPO_ROOT / "examples/grpo/environmental/gptoss/vllm"
COMPONENT = f"reward/{PROGRESS_CREDIT_COMPONENT}"

FUNDING_PROMPT = "Which German companies announced a Series B round of at least $10 million in May 2026?"
FUNDING_GOLD = {
    "rounds": [
        {"name": "Alder Robotics", "aliases": [], "amount_usd": 32_000_000},
        {"name": "Birch Analytics", "aliases": [], "amount_usd": 18_000_000},
    ]
}
ROUNDUP_URL = "https://news.example/may"
ROUNDUP = "Alder Robotics raised $32 million in a Series B. Birch Analytics raised $18 million led by Oak Ventures."
ALDER_ONLY = {"companies": [{"name": "Alder Robotics", "amount_usd": 32e6}]}
BOTH = {"companies": [{"name": "Alder Robotics", "amount_usd": 32e6}, {"name": "Birch Analytics", "amount_usd": 18e6}]}

TEAM_PROMPT = "Which teams inside Juniper Labs use Snowflake?"
TEAM_GOLD = {"company": "Juniper Labs", "tech": "Snowflake", "yes": [{"name": "Payments Risk"}], "grey": []}
POSTING_URL = "https://boards.greenhouse.io/juniperlabs/jobs/1"
POSTING = "Juniper Labs: join the Payments Risk team in Engineering. You will build fraud models on Snowflake."
SETTINGS = {
    "evidence_credit": "on",
    "amount_near_company": ["funding_screen"],
    "gold_gated_share": ["team_tech", "team_tech_norm", "funding_screen"],
    "team_unbacked_gold_credit": 0.5,
}
WEIGHTS = {"funding_screen": 0.15, "team_tech_norm": 0.15}


def fetched(text, url=ROUNDUP_URL):
    ev = EpisodeEvidence()
    ev.add_tool_result("fetch_page", {"url": url}, json.dumps({"url": url, "content": text}))
    return ev


def board(department, title="Senior Data Scientist"):
    """Evidence from one job-board call that listed the posting under a board department label, and its fetched page."""
    ev = EpisodeEvidence()
    result = {
        "company": "Juniper Labs",
        "board": {"provider": "greenhouse", "slug": "juniperlabs", "url": "https://boards.greenhouse.io/juniperlabs"},
        "total_jobs": 1,
        "by_board_department_label": [{"name": department, "count": 1}],
        "jobs": [{"title": title, "board_department_label": department, "url": POSTING_URL, "snippet": "Snowflake"}],
    }
    ev.add_tool_result("search_job_board", {"company": "Juniper Labs", "keyword": "Snowflake"}, json.dumps(result))
    ev.add_tool_result("fetch_page", {"url": POSTING_URL}, json.dumps({"url": POSTING_URL, "content": POSTING}))
    return ev


def teams(*names, url=POSTING_URL):
    return {"teams": [{"name": n, "evidence_url": url} for n in names]}


def env(**kw):
    return GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=8, **SETTINGS, **kw)


def episode(environment, gold, reply, ev, rule, prompt):
    """One episode that answers ``reply`` at once, graded as if its tool results had shown ``ev``."""
    row = {"answer": json.dumps(gold), "family": rule, "grading_rule": rule, "task_id": "T-1"}
    ids, _ = environment.reset([prompt], [row])
    environment.get_trajectories(ids)[0].info[EVIDENCE_KEY] = ev
    environment.step(ids, [json.dumps(reply)], [{"finish_reason": "stop"}])
    return environment.get_trajectories(ids)[0]


def plain_score(rule, reply, gold, ev, prompt):
    return grade(rule, reply, gold, evidence=ev, prompt=prompt, **SETTINGS).score


@pytest.mark.parametrize(
    ("gold", "reply", "text", "rule", "prompt"),
    [
        (FUNDING_GOLD, ALDER_ONLY, ROUNDUP, "funding_screen", FUNDING_PROMPT),
        (TEAM_GOLD, teams("Data Platform"), POSTING, "team_tech_norm", TEAM_PROMPT),
    ],
)
def test_unset_reproduces_the_score_and_the_reward_components(gold, reply, text, rule, prompt):
    url = ROUNDUP_URL if rule == "funding_screen" else POSTING_URL
    off = episode(env(), gold, reply, fetched(text, url), rule, prompt)
    assert off.total_reward == pytest.approx(plain_score(rule, reply, gold, fetched(text, url), prompt))
    assert COMPONENT not in off.info["reward_components"] and "progress" not in off.info[GRADE_KEY]
    empty = episode(env(progress_credit={}), gold, reply, fetched(text, url), rule, prompt)
    assert empty.total_reward == off.total_reward and empty.info["reward_components"] == off.info["reward_components"]


def test_a_found_round_the_reply_does_not_list_earns_credit_and_the_score_stays_plain():
    environment = env(progress_credit=WEIGHTS)
    trajectory = episode(environment, FUNDING_GOLD, ALDER_ONLY, fetched(ROUNDUP), "funding_screen", FUNDING_PROMPT)
    score = plain_score("funding_screen", ALDER_ONLY, FUNDING_GOLD, fetched(ROUNDUP), FUNDING_PROMPT)
    # Both rounds were shown with their amounts; the reply lists one.
    assert trajectory.info[GRADE_KEY]["progress"] == 1.0
    assert trajectory.info[GRADE_KEY]["score"] == score < 1
    credit = 0.15 * 1.0 * (1 - score)
    assert trajectory.info["reward_components"][COMPONENT] == pytest.approx(credit)
    assert trajectory.total_reward == pytest.approx(score + credit)
    metrics = environment.rollout_metrics(trajectory)
    assert metrics["outcome/score"] == score and metrics["reward/objective"] == pytest.approx(score)
    assert metrics["episode/progress"] == 1.0 and metrics[COMPONENT] == pytest.approx(credit)


@pytest.mark.parametrize(
    "text",
    [
        "Alder Robotics and Birch Analytics opened offices in Berlin.",
        "Alder Robotics opened an office. " + "x" * 200 + " Cedar Labs raised $32 million.",
        "Cedar Labs raised $32 million and Elm AI raised $18 million.",
    ],
)
def test_no_page_with_the_name_and_its_amount_near_it_earns_nothing(text):
    assert progress_share("funding_screen", ALDER_ONLY, FUNDING_GOLD, fetched(text), FUNDING_PROMPT) == 0.0
    assert progress_share("funding_screen", ALDER_ONLY, FUNDING_GOLD, EpisodeEvidence(), FUNDING_PROMPT) == 0.0


def test_a_reply_that_is_not_an_object_earns_nothing():
    assert progress_share("funding_screen", None, FUNDING_GOLD, fetched(ROUNDUP), FUNDING_PROMPT) == 0.0
    environment = env(progress_credit=WEIGHTS)
    row = {"answer": json.dumps(FUNDING_GOLD), "family": "funding_screen", "task_id": "T-1"}
    ids, _ = environment.reset([FUNDING_PROMPT], [row])
    environment.get_trajectories(ids)[0].info[EVIDENCE_KEY] = fetched(ROUNDUP)
    environment.step(ids, ["I could not finish."], [{"finish_reason": "stop"}])
    trajectory = environment.get_trajectories(ids)[0]
    assert trajectory.total_reward == 0.0 and trajectory.info["reward_components"][COMPONENT] == 0.0


def test_listing_a_found_round_pays_more_than_only_finding_it():
    environment = env(progress_credit=WEIGHTS)
    found = episode(environment, FUNDING_GOLD, ALDER_ONLY, fetched(ROUNDUP), "funding_screen", FUNDING_PROMPT)
    listed = episode(environment, FUNDING_GOLD, BOTH, fetched(ROUNDUP), "funding_screen", FUNDING_PROMPT)
    unseen = episode(environment, FUNDING_GOLD, ALDER_ONLY, fetched(ROUNDUP.split(". ")[0] + "."), "funding_screen",
                     FUNDING_PROMPT)  # fmt: skip
    assert listed.total_reward > found.total_reward > unseen.total_reward
    # A full score leaves no room: the reward stays at most 1.
    assert listed.info[GRADE_KEY]["score"] == 1.0 and listed.total_reward == 1.0
    assert listed.info["reward_components"][COMPONENT] == 0.0


def test_team_credit_needs_a_read_name_citing_the_gold_teams_posting():
    def share(reply, department="Engineering", title="Senior Data Scientist"):
        return progress_share("team_tech_norm", reply, TEAM_GOLD, board(department, title), TEAM_PROMPT)

    # A specific name read from the posting, though not gold's, cites the page that names the gold team.
    assert share(teams("Fraud Models")) == 1.0
    # The board's department label, a generic name and the posting's own title earn nothing.
    assert share(teams("Engineering")) == 0.0
    assert share(teams("Fraud Models"), department="Fraud Models") == 0.0
    assert share(teams("Data Platform")) == 0.0
    assert share(teams("Senior Data Scientist"), title="Senior Data Scientist") == 0.0
    # A page that does not name the gold team, or no citation, earns nothing.
    assert share(teams("Fraud Models", url="https://boards.greenhouse.io/juniperlabs/jobs/2")) == 0.0
    assert share({"teams": [{"name": "Fraud Models"}]}) == 0.0
    # The gold team itself counts even when the board labels it so.
    assert share(teams("Payments Risk"), department="Payments Risk") == 1.0


def test_naming_the_gold_team_pays_more_than_citing_its_page():
    environment = env(progress_credit=WEIGHTS)
    near = episode(environment, TEAM_GOLD, teams("Fraud Models"), board("Engineering"), "team_tech_norm", TEAM_PROMPT)
    right = episode(
        environment, TEAM_GOLD, teams("Payments Risk"), board("Engineering"), "team_tech_norm", TEAM_PROMPT
    )
    label = episode(environment, TEAM_GOLD, teams("Engineering"), board("Engineering"), "team_tech_norm", TEAM_PROMPT)
    assert near.info[GRADE_KEY]["score"] == label.info[GRADE_KEY]["score"] == 0.0
    assert (right.total_reward, label.total_reward) == (1.0, 0.0)
    assert near.total_reward == pytest.approx(0.15)


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        ({"mna_screen": 0.1}, "progress_credit takes only"),
        ({"funding_screen": 1.5}, "number in \\[0, 1\\]"),
        ({"funding_screen": True}, "number in \\[0, 1\\]"),
        (["funding_screen"], "map rules to weights"),
    ],
)
def test_bad_settings_are_refused(weights, match):
    with pytest.raises(ValueError, match=match):
        env(progress_credit=weights)


def test_it_needs_evidence_credit_and_names_only_its_rules():
    with pytest.raises(ValueError, match="needs evidence_credit: on"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, progress_credit=WEIGHTS)
    with pytest.raises(ValueError, match="measures only"):
        progress_share("mna_screen", {}, {"targets": []}, EpisodeEvidence())
    assert env().progress_credit == {}


EVAL_RECIPES = sorted(path.name for path in RECIPES.glob("gptoss-20b-gtm-research-*-eval-onebox.yaml"))


def test_every_eval_recipe_is_checked():
    assert {
        "gptoss-20b-gtm-research-lora-ep1-ttfs-eval-onebox.yaml",
        "gptoss-20b-gtm-research-lora-ep1-main-eval-onebox.yaml",
        "gptoss-20b-gtm-research-lora-ep1-mixed-eval-onebox.yaml",
    } <= set(EVAL_RECIPES)


@pytest.mark.parametrize("recipe", EVAL_RECIPES)
def test_the_eval_recipe_reports_the_plain_score(recipe):
    kwargs = yaml.safe_load((RECIPES / recipe).read_text())["environment_kwargs"]
    assert "progress_credit" not in kwargs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
