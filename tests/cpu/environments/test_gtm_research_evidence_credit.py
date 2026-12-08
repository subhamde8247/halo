"""evidence_credit: "off" leaves every rule as gtm_bench grades it; "on" pays first for items the episode's own tool
results back and then for closeness to gold, and the environment records the evidence, passes the prompt and logs the
parts. Companies, URLs and pages are made up."""

import json

import pytest

from halo.environments.tasks.gtm_research.environment import GRADE_KEY, GtmResearchEnvironment
from halo.environments.tasks.gtm_research.grading import (
    EVIDENCE_RULES,
    EpisodeEvidence,
    grade,
    is_doc_page,
    prompt_amount_floor,
    prompt_company,
    prompt_tech,
    text_amounts,
)
from tests.common.repo import REPO_ROOT

PARITY = json.loads((REPO_ROOT / "tests/common/gtm_research_grader_parity.json").read_text(encoding="utf-8"))
SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")


def fetched(*pages):
    """Evidence holding each (url, text) as a fetched page."""
    ev = EpisodeEvidence()
    for url, text in pages:
        ev.add_tool_result("fetch_page", {"url": url}, json.dumps({"url": url, "content": text}))
    return ev


def board(ev, company, figures, jobs, cut=False):
    """Add one search_job_board result for `company`: `figures` as its match totals and per-team counts, and `jobs` as
    (url, published, title, snippet). `cut` drops the result's last 40 characters, as an observation limit does."""
    result = {
        "company": company,
        "board": {"provider": "greenhouse", "slug": company.lower().replace(" ", ""), "url": "https://b.example/x"},
        "total_jobs": figures[0],
        "matched_any": figures[1],
        "by_board_team_label": [{"name": "Data", "count": n} for n in figures[2:]],
        "jobs": [
            {
                "title": t,
                "title_match": True,
                "board_team_label": "Data Platform",
                "published": p,
                "url": u,
                "snippet": s,
            }
            for u, p, t, s in jobs
        ],
    }
    text = json.dumps(result)
    ev.add_tool_result("search_job_board", {"company": company}, text[:-40] if cut else text)
    return ev


def on(rule, reply, gold, ev, prompt=None):
    return grade(rule, reply, gold, evidence_credit="on", evidence=ev, prompt=prompt)


@pytest.mark.parametrize("case", PARITY["cases"], ids=lambda c: c["rule"])
def test_off_is_the_default_and_rules_outside_the_table_never_change(case):
    kwargs = {"shown_urls": case.get("shown_urls"), "shown_texts": case.get("shown_texts")}
    default = grade(case["rule"], case["predicted"], case["gold"], **kwargs)
    off = grade(case["rule"], case["predicted"], case["gold"], evidence_credit="off", **kwargs)
    assert (off.score, off.error, off.breakdown) == (case["score"], case["error"], default.breakdown)
    if case["rule"] not in EVIDENCE_RULES:
        result = grade(
            case["rule"], case["predicted"], case["gold"], evidence_credit="on", evidence=EpisodeEvidence(), **kwargs
        )
        assert (result.score, result.error) == (case["score"], case["error"])


def test_on_needs_the_evidence_and_refuses_unknown_modes():
    with pytest.raises(ValueError, match="evidence"):
        grade("mna_screen", {"targets": []}, {"targets": [{"name": "Granite Soft"}]}, evidence_credit="on")
    with pytest.raises(ValueError, match="evidence_credit"):
        grade("mna_screen", {"targets": []}, {"targets": []}, evidence_credit="strict")


FUNDING_PROMPT = "Which US companies announced a Series C round of at least $100 million in May 2026?"
FUNDING_GOLD = {
    "rounds": [
        {"name": "Alder Robotics", "aliases": [], "amount_usd": 200_000_000},
        {"name": "Birch Bio", "aliases": [], "amount_usd": 150_000_000},
    ]
}
FUNDING_PAGE = ("https://news.example/may", "Alder Robotics raised $200 million. Cedar Labs closed a $120M Series C.")


def funding(*companies):
    return {"companies": [{"name": n, "amount_usd": a} for n, a in companies]}


def test_funding_pays_backed_gold_and_charges_extras_by_backing():
    ev = fetched(FUNDING_PAGE)
    # One backed gold round with its amount: recall 1/2, every item backed.
    assert on("funding_screen", funding(("Alder Robotics", 200e6)), FUNDING_GOLD, ev, FUNDING_PROMPT).score == 0.6
    # A backed extra costs a quarter in precision; an unbacked one costs a whole item.
    backed = on("funding_screen", funding(("Alder Robotics", 200e6), ("Cedar Labs", 120e6)), FUNDING_GOLD, ev)
    assert backed.score == pytest.approx(0.2 + 0.8 * 0.5 / 1.25)
    unbacked = on("funding_screen", funding(("Alder Robotics", 200e6), ("Dogwood AI", 300e6)), FUNDING_GOLD, ev)
    assert unbacked.score == pytest.approx(0.2 * 0.5 + 0.8 * 0.5 / 2)
    # The same answer with nothing shown: the gold round earns a quarter of its credit.
    blind = on("funding_screen", funding(("Alder Robotics", 200e6)), FUNDING_GOLD, EpisodeEvidence(), FUNDING_PROMPT)
    assert blind.score == pytest.approx(0.8 * 0.25 / 2)


def test_funding_counts_a_round_under_the_prompts_floor_as_wrong():
    reply = funding(("Alder Robotics", 200e6), ("Birch Bio", 50e6))
    today = grade("funding_screen", reply, FUNDING_GOLD).score
    result = on("funding_screen", reply, FUNDING_GOLD, fetched(FUNDING_PAGE, ("https://b.example", "Birch Bio $50M")),
                FUNDING_PROMPT)  # fmt: skip
    assert today == 0.75
    assert result.breakdown["evidence"]["filter_violations"] == 1
    assert result.score == pytest.approx(0.2 * 0.5 + 0.8 * 0.5 * 0.5)


MNA_PROMPT = "Who has Fjordline Group (fjordline.example) acquired between 1 January and 3 December 2026?"
MNA_GOLD = {"targets": [{"name": "Granite Soft", "aliases": []}, {"name": "Harbor Apps", "aliases": []}]}


def test_mna_backs_a_target_only_on_a_page_that_names_the_acquirer():
    ev = fetched(
        ("https://a.example/1", "Fjordline Group agreed to acquire Granite Soft for an undisclosed sum."),
        ("https://a.example/2", "Fjordson Inc. bought Ionic Data in March."),
    )
    reply = {"targets": [{"name": "Granite Soft"}, {"name": "Ionic Data"}]}
    result = on("mna_screen", reply, MNA_GOLD, ev, MNA_PROMPT)
    assert [it["supported"] for it in result.breakdown["items"]] == [True, False]
    assert result.score == pytest.approx(0.2 * 0.5 + 0.8 * 0.5 * 0.5)
    # Today the extra is free.
    assert grade("mna_screen", reply, MNA_GOLD).score == 0.5


TEAM_GOLD = {
    "company": "Juniper Labs",
    "tech": "Snowflake",
    "yes": [{"name": "Juniper Labs Data Platform"}],
    "grey": [],
}
JOB = "https://boards.greenhouse.io/juniperlabs/jobs/1"


def test_team_needs_a_cited_page_naming_the_team_and_the_tech_and_charges_a_second_name_for_one_team():
    ev = board(EpisodeEvidence(), "Juniper Labs", [40, 3], [(JOB, "2026-11-02", "Data Engineer", "We run Snowflake")])
    one = {"teams": [{"name": "Data Platform", "evidence_url": JOB}]}
    assert on("team_tech_norm", one, TEAM_GOLD, ev).score == 1.0
    two = {"teams": [*one["teams"], {"name": "Data Platform Engineering", "evidence_url": JOB}]}
    result = on("team_tech_norm", two, TEAM_GOLD, ev)
    assert result.breakdown["evidence"]["supported_extras"] == 0
    assert result.breakdown["evidence"]["unsupported_extras"] == 1
    assert result.score == pytest.approx(0.2 * 0.5 + 0.8 / 2)
    assert grade("team_tech_norm", two, TEAM_GOLD).score == 1.0
    uncited = {"teams": [{"name": "Data Platform", "evidence_url": "https://never.example/shown"}]}
    assert on("team_tech_norm", uncited, TEAM_GOLD, ev).score == pytest.approx(0.8 * 0.25)


OS_PROMPT = (
    "What's the CRM stack at Ionic Data (ionicdata.example) as of 3 December 2026? A link for each tool would help."
)
OS_GOLD = {"yes": [{"name": "Salesforce", "aliases": []}], "grey": [], "prior_top2": [{"name": "HubSpot"}]}


@pytest.mark.parametrize(
    ("url", "backs"),
    [
        ("https://jobs.example/ionic/1", True),
        ("https://docs.ionicdata.example/internal/sales-tools", True),
        ("https://vendor.example/integrations/ionic-data", False),
        ("https://docs.vendor.example/guides/ionic-data", False),
        ("https://ionicdata.example/docs/integration/salesforce", False),
    ],
)
def test_open_stack_backs_only_on_a_page_that_is_not_someone_elses_documentation(url, backs):
    ev = fetched((url, "Ionic Data runs its pipeline in Salesforce."))
    reply = {"technologies": [{"name": "Salesforce", "evidence_url": url}]}
    assert on("open_stack_grounded_named_prior", reply, OS_GOLD, ev, OS_PROMPT).score == (1.0 if backs else 0.2)


NAMES = ["Fjord Systems", "Granite Soft", "Harbor Apps", "Ionic Data", "Juniper Labs"]
HIRING_GOLD = {
    "counts": [{"name": n, "aliases": [], "count": c} for n, c in zip(NAMES, [40, 20, 10, 5, 2], strict=True)]
}


def ranking(*counts):
    return {"ranking": [{"company": n, "count": c} for n, c in zip(NAMES, counts, strict=True)]}


def hiring_evidence(cut=False):
    ev = EpisodeEvidence()
    for name, (total, matched) in zip(NAMES, [(90, 45), (60, 25), (30, 12), (20, 6), (9, 3)], strict=True):
        board(ev, name, [total, matched, 2], [], cut=cut)
    return ev


def test_hiring_pays_counts_the_job_board_backs_then_closeness():
    ev = hiring_evidence()
    assert on("hiring_rank_tied", ranking(40, 20, 10, 5, 2), HIRING_GOLD, ev).score == 1.0
    # Backed but 2x to 3x low on every company: the base credit, and no pair passes the near gate.
    far = on("hiring_rank_tied", ranking(13, 7, 3, 2, 1), HIRING_GOLD, ev)
    assert [c["backed"] for c in far.breakdown["counts"]] == [True] * 5
    assert far.score == pytest.approx(0.3 * 0.3)
    # Above every figure a call for that company showed: no credit at all.
    inflated = on("hiring_rank_tied", ranking(100, 70, 40, 25, 12), HIRING_GOLD, ev)
    assert inflated.score == 0.0
    assert grade("hiring_rank_tied", ranking(100, 70, 40, 25, 12), HIRING_GOLD).score >= 0.7
    # No job-board call: right counts earn nothing.
    assert on("hiring_rank_tied", ranking(40, 20, 10, 5, 2), HIRING_GOLD, EpisodeEvidence()).score == 0.0


def test_hiring_near_credit_loosens_the_evidence_gate_too():
    ev = hiring_evidence()
    # Backed and 1.5x low on every company: count credit 0.415, under the default 0.5 gate and over 0.25.
    low = ranking(*(g / 1.5 for g in (40, 20, 10, 5, 2)))
    default = on("hiring_rank_tied", low, HIRING_GOLD, ev)
    loose = grade("hiring_rank_tied", low, HIRING_GOLD, evidence_credit="on", evidence=ev, hiring_near_credit=0.25)
    assert [c["backed"] for c in loose.breakdown["counts"]] == [True] * 5
    assert (default.breakdown["order"]["gated"], loose.breakdown["order"]["gated"]) == (0, 10)
    assert loose.score == pytest.approx(default.score + 0.7, abs=1e-6)
    # Unbacked counts still earn no order credit at 0.25.
    bare = grade("hiring_rank_tied", low, HIRING_GOLD, evidence_credit="on", evidence=EpisodeEvidence(),
                 hiring_near_credit=0.25)  # fmt: skip
    assert bare.score == 0.0


def test_hiring_reads_job_board_results_cut_short():
    assert on("hiring_rank_tied", ranking(40, 20, 10, 5, 2), HIRING_GOLD, hiring_evidence(cut=True)).score == 1.0


TN_PROMPT = "Quick check on Kestrel Air. Is Looker part of their stack as of 3 December 2026, or have they gone with a competing product?"  # noqa: E501


def test_tech_presence_pays_a_right_label_in_full_only_with_a_cited_page_naming_both():
    page = ("https://k.example/job", "Kestrel Air is hiring an analyst to build Looker dashboards.")
    other = ("https://k.example/about", "Kestrel Air flies to 40 cities.")
    ev = fetched(page, other)
    gold = {"label": "yes"}
    assert on("tech_presence_v2_chance", {"answer": "yes", "evidence_urls": [page[0]]}, gold, ev, TN_PROMPT).score == 1
    assert (
        on("tech_presence_v2_chance", {"answer": "yes", "evidence_urls": [other[0]]}, gold, ev, TN_PROMPT).score
        == 0.25
    )
    assert on("tech_presence_v2_chance", {"answer": "unknown"}, gold, ev, TN_PROMPT).score == 0.0
    assert (
        on("tech_presence_v2_chance", {"answer": "no", "evidence_urls": [other[0]]}, gold, ev, TN_PROMPT).score == -1
    )


LQ_GOLD = {
    "tech": "Looker",
    "companies": [
        {"name": "Alder Robotics", "label": "uses"},
        {"name": "Birch Bio", "label": "uses"},
        {"name": "Cedar Labs", "label": "does_not_use"},
        {"name": "Dogwood AI", "label": "does_not_use"},
    ],
}


@pytest.mark.parametrize("label", ["uses", "does_not_use", "unknown"])
@pytest.mark.parametrize("shown", [False, True])
def test_list_qualification_scores_a_constant_answer_at_most_zero(label, shown):
    texts = [(f"https://l.example/{i}", f"{c['name']} uses Looker.") for i, c in enumerate(LQ_GOLD["companies"])]
    ev = fetched(*texts) if shown else EpisodeEvidence()
    reply = {"companies": [{"name": c["name"], "label": label} for c in LQ_GOLD["companies"]]}
    assert on("list_qualification_v2_chance", reply, LQ_GOLD, ev).score <= 0.0


def test_list_qualification_pays_backed_right_labels_more():
    ev = fetched(
        ("https://l.example/a", "Alder Robotics analysts work in Looker."), ("https://l.example/c", "Cedar Labs")
    )
    reply = {"companies": [{"name": c["name"], "label": c["label"]} for c in LQ_GOLD["companies"]]}
    result = on("list_qualification_v2_chance", reply, LQ_GOLD, ev)
    # uses: (1 + 0.75) / 2, does_not_use: (1 + 0.75) / 2, minus chance.
    assert result.score == pytest.approx(0.875 + 0.875 - 1)


def test_prompt_and_page_readers():
    assert prompt_company(MNA_PROMPT) == ("Fjordline Group", "fjordline.example")
    assert prompt_company(TN_PROMPT) == ("Kestrel Air", "")
    assert prompt_tech(TN_PROMPT) == "Looker"
    assert prompt_amount_floor(FUNDING_PROMPT) == 100e6
    assert text_amounts("€12m seed, CHF 20 million, 12,5 millions d'euros, US$1.2B") == [12e6, 20e6, 12.5e6, 1.2e9]
    assert is_doc_page("docs.vendor.example/guide", ["ionicdata"])
    assert not is_doc_page("docs.ionicdata.example/guide", ["ionicdata"])
    assert is_doc_page("ionicdata.example/integrations/vendor", ["ionicdata"])


def _episode(env, gold, text, family, rule, prompt):
    row = {"answer": json.dumps(gold), "family": family, "grading_rule": rule, "task_id": "T-1"}
    ids, _ = env.reset([prompt], [row])
    env.step(ids, [text], [{"finish_reason": "stop"}])
    return env.get_trajectories(ids)[0]


def test_environment_grades_with_evidence_and_logs_the_parts():
    env = GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=8, evidence_credit="on")
    reply = {"targets": [{"name": "Granite Soft"}]}
    trajectory = _episode(env, MNA_GOLD, json.dumps(reply), "mna_screen", "mna_screen", MNA_PROMPT)
    # Nothing was shown, so the right target earns a quarter of its recall credit.
    assert trajectory.total_reward == pytest.approx(0.8 * 0.25 / 2)
    assert trajectory.info[GRADE_KEY]["evidence"] == {
        "listed": 1.0,
        "supported_items": 0.0,
        "unsupported_extras": 0.0,
        "share": 0.0,
    }
    metrics = env.rollout_metrics(trajectory)
    assert (metrics["episode/supported_items"], metrics["episode/evidence_credit"]) == (0.0, 0.0)
    off = GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=8)
    plain = _episode(off, MNA_GOLD, json.dumps(reply), "mna_screen", "mna_screen", MNA_PROMPT)
    assert plain.total_reward == 0.5 and "evidence" not in plain.info[GRADE_KEY]
    assert "episode/supported_items" not in off.rollout_metrics(plain)


def test_environment_gates_hiring_near_under_evidence_and_refuses_unknown_modes():
    env = GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=8, evidence_credit="on")
    trajectory = _episode(env, HIRING_GOLD, json.dumps(ranking(40, 20, 10, 5, 2)), "hiring_rank", "hiring_rank_tied",
                          "Rank these companies.")  # fmt: skip
    assert trajectory.total_reward == 0.0
    assert trajectory.info[GRADE_KEY]["hiring"]["gate"] == "near"
    with pytest.raises(ValueError, match="evidence_credit"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, evidence_credit="yes")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
