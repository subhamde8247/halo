"""hiring_order_gate: "off" leaves the tied hiring rules as gtm_bench grades them, "near" credits a rightly ordered
pair only when both counts are near gold, and the environment passes the gate to the grader and logs its parts.
Companies are made up."""

import json
import math

import pytest

from halo.environments.tasks.gtm_research.environment import GRADE_KEY, GtmResearchEnvironment
from halo.environments.tasks.gtm_research.grading import HIRING_GATED_RULES, grade
from tests.common.repo import REPO_ROOT

PARITY = json.loads((REPO_ROOT / "tests/common/gtm_research_grader_parity.json").read_text(encoding="utf-8"))
NAMES = ["Fjord Systems", "Granite Soft", "Harbor Apps", "Ionic Data", "Juniper Labs"]
GOLD = {"counts": [{"name": n, "aliases": [], "count": c} for n, c in zip(NAMES, [100, 50, 25, 12, 6], strict=True)]}
RANGE_GOLD = {
    "counts": [
        {"name": n, "aliases": [], "count_range": r}
        for n, r in zip(NAMES, [[80, 120], [40, 60], [20, 30], [10, 14], [5, 7]], strict=True)
    ]
}


def reply(*counts):
    return {"ranking": [{"company": n, "count": c} for n, c in zip(NAMES, counts, strict=True)]}


def credit(pred, gold):
    return max(0.0, 1 - abs(math.log2(pred / gold)))


def near(rule, pred, gold):
    return grade(rule, pred, gold, hiring_order_gate="near")


@pytest.mark.parametrize("case", [c for c in PARITY["cases"] if c["rule"] in HIRING_GATED_RULES], ids=str)
def test_off_is_the_default_and_keeps_the_parity_scores(case):
    off = grade(case["rule"], case["predicted"], case["gold"], hiring_order_gate="off")
    default = grade(case["rule"], case["predicted"], case["gold"])
    assert (off.score, off.error, off.breakdown) == (case["score"], case["error"], default.breakdown)


@pytest.mark.parametrize(("rule", "gold"), [("hiring_rank_tied", GOLD), ("hiring_rank_range_tied", RANGE_GOLD)])
def test_near_scores_perfect_counts_one_and_far_counts_zero(rule, gold):
    assert near(rule, reply(100, 50, 25, 12, 6), gold).score == 1.0
    # Right order, every count 3x high: no pair passes the gate and every count credit is 0.
    assert near(rule, reply(300, 150, 75, 36, 18), gold).score == 0.0
    assert grade(rule, reply(300, 150, 75, 36, 18), gold).score > 0.0


def test_near_pays_only_the_count_term_just_outside_the_gate():
    # 1.5x high: count credit 1 - log2 1.5 = 0.415, under the 0.5 gate, so the order term is 0.
    result = near("hiring_rank_tied", reply(150, 75, 37.5, 18, 9), GOLD)
    assert result.score == pytest.approx(0.3 * credit(1.5, 1), abs=1e-6)
    assert result.breakdown["order"] | {"agreement": None} == {
        "gate": "near",
        "agreement": None,
        "pairs": 10,
        "agreeing": 10,
        "gated": 0,
        "count_credit_mean": pytest.approx(credit(1.5, 1)),
    }
    # 1.4x high passes the gate on every pair: full order credit and the mean count credit, untied.
    assert near("hiring_rank_tied", reply(140, 70, 35, 16.8, 8.4), GOLD).score == pytest.approx(
        0.7 + 0.3 * credit(1.4, 1), abs=1e-6
    )


def test_near_gives_a_blind_descending_guess_only_count_credit():
    guess = reply(11, 10, 9, 8, 7)
    counts = [credit(p, g) for p, g in zip([11, 10, 9, 8, 7], [100, 50, 25, 12, 6], strict=True)]
    assert near("hiring_rank_tied", guess, GOLD).score == pytest.approx(0.3 * sum(counts) / 5, abs=1e-6)
    # The default rule pays the right order whatever the counts.
    assert grade("hiring_rank_tied", guess, GOLD).score > 0.7


@pytest.mark.parametrize(("rule", "gold"), [("hiring_rank_tied", GOLD), ("hiring_rank_range_tied", RANGE_GOLD)])
def test_near_scores_one_count_for_every_company_zero(rule, gold):
    assert near(rule, reply(10, 10, 10, 10, 10), gold).score == 0.0
    assert near(rule, reply(0, 0, 0, 0, 0), gold).score == 0.0


def test_near_gates_each_pair_on_its_own_two_counts():
    # The top two are in range; the bottom three are 3x high. Only the top pair passes: order 1/10.
    result = near("hiring_rank_range_tied", reply(100, 50, 90, 36, 18), RANGE_GOLD)
    assert result.breakdown["order"]["gated"] == 1
    assert result.score == pytest.approx(0.7 * 0.1 + 0.3 * 2 / 5, abs=1e-6)


def test_the_gate_leaves_other_rules_alone_and_refuses_unknown_values():
    case = next(c for c in PARITY["cases"] if c["rule"] == "hiring_rank" and 0 < c["score"] < 1)
    assert grade("hiring_rank", case["predicted"], case["gold"], hiring_order_gate="near").score == case["score"]
    with pytest.raises(ValueError, match="hiring_order_gate"):
        grade("hiring_rank_tied", reply(1, 2, 3, 4, 5), GOLD, hiring_order_gate="strict")


@pytest.mark.parametrize(("rule", "gold"), [("hiring_rank_tied", GOLD), ("hiring_rank_range_tied", RANGE_GOLD)])
def test_a_lower_near_credit_admits_pairs_the_default_rejects(rule, gold):
    # 1.5x high (count credit 0.415, or 1.5x the nearer range end under the range rule): under the default 0.5 no pair
    # passes, under 0.25 every graded pair does.
    guess = reply(150, 75, 37.5, 18, 9) if rule == "hiring_rank_tied" else reply(180, 90, 45, 21, 10.5)
    default = near(rule, guess, gold)
    explicit = grade(rule, guess, gold, hiring_order_gate="near", hiring_near_credit=0.5)
    loose = grade(rule, guess, gold, hiring_order_gate="near", hiring_near_credit=0.25)
    assert (default.score, default.breakdown) == (explicit.score, explicit.breakdown)
    assert default.breakdown["order"]["gated"] == 0
    assert loose.breakdown["order"]["gated"] == loose.breakdown["order"]["pairs"] > 0
    assert loose.score == pytest.approx(default.score + 0.7, abs=1e-6)
    # 3x high (count credit 0) stays out even at 0.25.
    assert grade(rule, reply(300, 150, 75, 36, 18), gold, hiring_order_gate="near", hiring_near_credit=0.25).score == 0


def test_near_credit_leaves_the_off_gate_alone_and_refuses_out_of_range_values():
    guess = reply(150, 75, 37.5, 18, 9)
    assert (
        grade("hiring_rank_tied", guess, GOLD, hiring_near_credit=0.25).score
        == grade("hiring_rank_tied", guess, GOLD).score
    )
    for bad in (0, -0.1, 1.01):
        with pytest.raises(ValueError, match="hiring_near_credit"):
            grade("hiring_rank_tied", guess, GOLD, hiring_order_gate="near", hiring_near_credit=bad)


def _episode(env, gold, text):
    row = {"answer": json.dumps(gold), "family": "hiring_rank", "grading_rule": "hiring_rank_tied", "task_id": "T-1"}
    ids, _ = env.reset(["Rank these companies."], [row])
    env.step(ids, [text], [{"finish_reason": "stop"}])
    return env.get_trajectories(ids)[0]


@pytest.mark.parametrize("gate", ["off", "near"])
def test_environment_grades_with_its_gate_and_logs_the_parts(gate):
    env = GtmResearchEnvironment(
        snapshot_dir=str(REPO_ROOT / "tests/common/gtm_research_snapshot"), max_turns=8, hiring_order_gate=gate
    )
    guess = reply(11, 10, 9, 8, 7)
    trajectory = _episode(env, GOLD, json.dumps(guess))
    expected = grade("hiring_rank_tied", guess, GOLD, hiring_order_gate=gate).score
    assert trajectory.total_reward == pytest.approx(expected)
    hiring = trajectory.info[GRADE_KEY]["hiring"]
    assert hiring["gate"] == gate and hiring["pairs"] == 10 and hiring["agreeing"] == 10
    assert hiring["gated"] == (0 if gate == "near" else None)
    metrics = env.rollout_metrics(trajectory)
    assert metrics["episode/hiring_order"] == (0.0 if gate == "near" else 1.0)
    assert metrics["episode/hiring_count_credit"] == pytest.approx(hiring["count_credit_mean"])


def test_environment_passes_its_near_credit_to_the_grader():
    snapshot = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
    guess = reply(150, 75, 37.5, 18, 9)
    default = _episode(GtmResearchEnvironment(snapshot_dir=snapshot, max_turns=8, hiring_order_gate="near"), GOLD,
                       json.dumps(guess))  # fmt: skip
    env = GtmResearchEnvironment(snapshot_dir=snapshot, max_turns=8, hiring_order_gate="near", hiring_near_credit=0.25)
    loose = _episode(env, GOLD, json.dumps(guess))
    assert default.info[GRADE_KEY]["hiring"]["gated"] == 0
    assert loose.info[GRADE_KEY]["hiring"]["gated"] == 10
    assert loose.total_reward == pytest.approx(
        grade("hiring_rank_tied", guess, GOLD, hiring_order_gate="near", hiring_near_credit=0.25).score
    )
    for bad in (0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="hiring_near_credit"):
            GtmResearchEnvironment(snapshot_dir=snapshot, hiring_near_credit=bad)


def test_environment_refuses_an_unknown_gate():
    with pytest.raises(ValueError, match="hiring_order_gate"):
        GtmResearchEnvironment(
            snapshot_dir=str(REPO_ROOT / "tests/common/gtm_research_snapshot"), hiring_order_gate="on"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
