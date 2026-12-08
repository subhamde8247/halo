"""``gtm_research`` on CPU: recorded assistant turns drive whole episodes against a snapshot gtm_bench recorded, the
grader port scores as gtm_bench's grader did on the same answers, and the notices, name repair, truncation and gold
handling hold. No test reaches the network: every tool call replays ``tests/common/gtm_research_snapshot``."""

import asyncio
import contextvars
import gzip
import json
import re
import threading
import time
from types import SimpleNamespace

import pytest

from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_KEY,
    EPISODE_SLICES_KEY,
    REWARD_COMPONENTS_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts import eval_runner, ray_actors
from halo.environments.tasks.gtm_research import grading
from halo.environments.tasks.gtm_research.environment import (
    ANSWER_RETRY_NUDGE,
    BELOW_CHANCE_COMPONENT,
    DROPPED_CALL_RESULT,
    EVIDENCE_KEY,
    FINAL_TURN_NOTICE,
    NOTICE_KEY,
    SYSTEM_PROMPT,
    TOOL_LATENCIES_KEY,
    TOOL_VALIDATION_NUDGE,
    GtmResearchEnvironment,
    default_wrap_up_turns,
    tool_latency_metrics,
)
from halo.environments.tasks.gtm_research.frozen_boards import FrozenBoards, FrozenIndex, load_records, record_order
from halo.environments.tasks.gtm_research.grading import (
    GRADING_RULES,
    SHOWN_TEXT_RULES,
    SHOWN_URL_RULES,
    EpisodeEvidence,
    GradeResult,
    GradingRule,
    grade,
    parse_answer,
)
from halo.environments.tasks.gtm_research.result_views import recording_args
from halo.environments.tasks.gtm_research.search_providers import DEFAULT_REWIND_AS_OF
from halo.environments.tasks.gtm_research.snapshots import (
    EpisodePages,
    RecordedTools,
    SnapshotStore,
    is_snapshot_miss,
    snapshot_key,
)
from halo.environments.tasks.gtm_research.task_rows import TRAINING_COLUMNS, read_task_set, task_row, training_row
from halo.environments.tasks.gtm_research.tool_schemas import canonical_tool_name, is_leaked_tool_call
from halo.rewards.terms import component_key
from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin
from tests.common.fake_chat_client import chat_reply
from tests.common.repo import REPO_ROOT

SNAPSHOT_DIR = REPO_ROOT / "tests/common/gtm_research_snapshot"
PARITY = json.loads((REPO_ROOT / "tests/common/gtm_research_grader_parity.json").read_text(encoding="utf-8"))

# Calls gtm_bench recorded into SNAPSHOT_DIR, spelled differently from the recording where the key normalizes it.
SEARCH_ARGS = {"query": "acme foods uses lookwell bi", "max_results": 5}
PAGE_URL = "https://careers.acme-foods.example/jobs"
BOARD_ARGS = {"company": "ACME FOODS", "keyword": "lookwell bi"}


def _env(**kwargs) -> GtmResearchEnvironment:
    kwargs.setdefault("snapshot_dir", str(SNAPSHOT_DIR))
    kwargs.setdefault("max_turns", 8)
    return GtmResearchEnvironment(**kwargs)


def _call(name: str, args: dict, call_id: str = "c0") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _tool_turn(env, eid, *calls):
    return env.step([eid], [""], [{"finish_reason": "stop", "tool_calls": list(calls)}])[0]


def _answer_turn(env, eid, text):
    return env.step([eid], [text], [{"finish_reason": "stop"}])[0]


def _reset(env, gold, family, prompt="Research question. Reply with JSON only.", **fields):
    ids, _ = env.reset([prompt], [{"answer": json.dumps(gold), "family": family, "task_id": "T-1", **fields}])
    return ids[0]


def _tool_messages(trajectory):
    return [m for m in trajectory.messages if m.role == "tool"]


def _full_score_cases():
    """One gold per family with a prediction gtm_bench's grader scored 1.0. Rules that read what the episode showed are
    left out: their cases cite URLs the replayed episode below never shows."""
    cases = {}
    evidence_rules = SHOWN_URL_RULES.keys() | SHOWN_TEXT_RULES
    for case in PARITY["cases"]:
        if case["score"] == 1.0 and case["rule"] not in cases and case["rule"] not in evidence_rules:
            cases[case["rule"]] = case
    return cases


@pytest.mark.parametrize("case", PARITY["cases"], ids=lambda c: c["rule"])
def test_grade_matches_gtm_bench(case):
    result = grade(
        case["rule"],
        case["predicted"],
        case["gold"],
        shown_urls=case.get("shown_urls"),
        shown_texts=case.get("shown_texts"),
    )
    assert (result.score, result.error) == (case["score"], case["error"])


@pytest.mark.parametrize("case", PARITY["parses"], ids=lambda c: c["rule"])
def test_parse_answer_matches_gtm_bench(case):
    assert parse_answer(case["text"], case["rule"]) == (case["parsed"], case["error"])


def test_parity_fixture_covers_every_rule_with_right_and_wrong_answers():
    scores = {}
    for case in PARITY["cases"]:
        scores.setdefault(case["rule"], set()).add(case["score"])
    assert set(scores) == set(GRADING_RULES)
    assert all(1.0 in s and min(s) < 1.0 for s in scores.values())
    signed = {rule for rule, spec in GRADING_RULES.items() if spec.signed}
    assert signed == {"tech_presence_v2_chance", "list_qualification_v2_chance"}
    assert all(min(scores[rule]) == -1.0 for rule in signed)
    assert all(min(s) >= 0.0 for rule, s in scores.items() if rule not in signed)


def test_signed_rules_score_a_missing_or_broken_reply_as_wrong():
    gold = {"label": "yes"}
    assert grade("tech_presence_v2_chance", None, gold).score == -1.0
    assert grade("tech_presence_v2_chance", {"answer": "unknown"}, gold).score == 0.0
    assert grade("tech_presence_v2", None, gold).score == 0.0


def test_shown_url_rules_need_the_urls():
    case = next(c for c in PARITY["cases"] if c["rule"] == "open_stack_grounded")
    with pytest.raises(ValueError, match="shown_urls"):
        grade("open_stack_grounded", case["predicted"], case["gold"])


def test_open_stack_beyond_prior_pays_nothing_for_the_prior_list():
    case = next(c for c in PARITY["cases"] if c["rule"] == "open_stack_beyond_prior")
    prior = {"technologies": [{"name": t["name"]} for t in case["gold"]["prior_top2"]]}
    assert grade("open_stack_beyond_prior", prior, case["gold"]).score == 0.0
    with pytest.raises(ValueError, match="prior_top2"):
        grade("open_stack_beyond_prior", prior, {k: v for k, v in case["gold"].items() if k != "prior_top2"})


@pytest.mark.parametrize("rule", ["hiring_rank_tied", "hiring_rank_range_tied"])
def test_tied_rules_score_one_count_for_every_company_zero(rule):
    case = next(c for c in PARITY["cases"] if c["rule"] == rule)
    names = [c["name"] for c in case["gold"]["counts"]]
    same = {"ranking": [{"company": n, "count": 10} for n in names]}
    assert grade(rule, same, case["gold"]).score == 0.0


def test_a_bad_gold_raises_not_scores():
    with pytest.raises(ValueError):
        grade("no_such_rule", {}, {})
    with pytest.raises(TypeError):
        grade("people_count", {"count": 1}, [1, 2])


def test_a_new_rule_is_one_function_and_one_entry(monkeypatch):
    def exact_count(pred, gold):
        return GradeResult(1.0 if pred.get("n") == gold.get("n") else 0.0)

    monkeypatch.setitem(GRADING_RULES, "exact_n", GradingRule(answer_keys=frozenset({"n"}), grade=exact_count))
    row = task_row(
        {"task_id": "X-1", "family": "custom", "grading_rule": "exact_n", "prompt": "How many?", "answer": '{"n": 3}'}
    )
    env = _env()
    ids, _ = env.reset([row.prompt], [{**training_row(row)}])
    _answer_turn(env, ids[0], 'Done. {"n": 3}')
    assert env.get_trajectories(ids)[0].total_reward == pytest.approx(1.0)


def test_harness_recorded_snapshot_replays_under_halo_keys():
    store = SnapshotStore(SNAPSHOT_DIR)
    for name, args in (
        ("web_search", {"query": "  ACME Foods uses   Lookwell BI", "max_results": 5}),
        ("fetch_page", {"url": "https://CAREERS.acme-foods.example/jobs", "offset": 0}),
        ("fetch_page", {"url": PAGE_URL, "offset": 6000, "render": False}),
        ("search_job_board", BOARD_ARGS),
    ):
        entry = store.get(name, snapshot_key(name, args, "tavily"))
        assert entry is not None, (name, args)
        assert entry["source"] == "gtm_bench fixture"
    # The search backend is part of a web_search key: a Firecrawl run does not replay Tavily's results.
    assert store.get("web_search", snapshot_key("web_search", SEARCH_ARGS, "firecrawl")) is None
    assert store.get("web_search", snapshot_key("web_search", SEARCH_ARGS, "linkup")) is None


def test_recorded_entries_keep_the_gtm_bench_layout(tmp_path):
    live_calls = []

    def live(name, args):
        live_calls.append(name)
        return {"query": args["query"], "results": [], "provider": "tavily", "cached": False}

    tools = RecordedTools("record", SnapshotStore(tmp_path), live, "tavily")
    tools("web_search", {"query": "Made Up Co"})
    (path,) = list(tmp_path.glob("*/*/*.json"))
    entry = json.loads(path.read_text())
    assert set(entry) == {"key", "tool", "args", "raw_args", "result", "recorded_at", "source"}
    assert path.parent.parent.name == "web_search" and path.parent.name == path.stem[:2]
    replay = RecordedTools("replay", SnapshotStore(tmp_path), live, "tavily")
    assert replay("web_search", {"query": "made up co"})["results"] == []
    assert live_calls == ["web_search"]
    assert is_snapshot_miss(replay("web_search", {"query": "another"}))


def test_transient_failures_are_not_recorded(tmp_path):
    tools = RecordedTools("record", SnapshotStore(tmp_path), lambda n, a: {"error": "HTTP 503"}, "tavily")
    tools("fetch_page", {"url": "https://example.com/"})
    assert not list(tmp_path.rglob("*.json"))
    assert tools.counts["not_recorded_transient"] == 1


@pytest.mark.parametrize("rule", sorted(_full_score_cases()))
def test_replayed_episode_scores_each_family(rule):
    case = _full_score_cases()[rule]
    env = _env()
    eid = _reset(env, case["gold"], rule)
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS), _call("search_job_board", BOARD_ARGS, "c1"))
    _tool_turn(env, eid, _call("fetch_page", {"url": PAGE_URL}))
    step = _answer_turn(env, eid, "Here is the answer.\n" + json.dumps(case["predicted"]))
    trajectory = env.get_trajectories([eid])[0]
    assert step.done
    assert trajectory.total_reward == pytest.approx(1.0)
    assert trajectory.info["snapshot_misses"] == 0
    assert trajectory.info[EPISODE_SLICES_KEY] == {"family": rule}
    metrics = env.rollout_metrics(trajectory)
    assert metrics["outcome/score"] == 1.0 and metrics["outcome/answer_parsed"] == 1.0


def test_wrong_answer_scores_what_gtm_bench_scored():
    case = next(c for c in PARITY["cases"] if c["rule"] == "hiring_rank" and 0 < c["score"] < 1)
    env = _env()
    eid = _reset(env, case["gold"], "hiring_rank")
    _answer_turn(env, eid, json.dumps(case["predicted"]))
    assert env.get_trajectories([eid])[0].total_reward == pytest.approx(case["score"])


def test_slice_by_task_adds_the_task_id_slice_the_trainer_logs_per_task():
    env = _env(slice_by_task=True)
    eid = _reset(env, {"n": 3}, "hiring_rank")
    trajectory = env.get_trajectories([eid])[0]
    assert trajectory.info[EPISODE_SLICES_KEY] == {"family": "hiring_rank", "task": "T-1"}
    # The trainer's slicer turns each stamp into a `<name>/<value>/...` key set: task/T-1/reward and the rest.
    assert RolloutMetricsMixin._episode_slices(trajectory) == {"family": "hiring_rank", "task": "T-1"}
    ids, _ = env.reset(["Research question."], [{"answer": json.dumps({"n": 3}), "family": "hiring_rank"}])
    assert env.get_trajectories(ids)[0].info[EPISODE_SLICES_KEY] == {"family": "hiring_rank"}
    with pytest.raises(ValueError, match="slice_by_task"):
        _env(slice_by_task="yes")


ANSWER_BLOCK = 'Reply with one JSON object: {"answer": "yes" | "no" | "unknown", "evidence_urls": [url]}.'


def test_the_answer_format_block_is_appended_to_the_system_prompt_only():
    env = _env()
    eid = _reset(
        env, {"label": "yes"}, "tech_presence_v2", "Does Acme use Lookwell?", answer_format_block=ANSWER_BLOCK
    )
    system, user = env.get_trajectories([eid])[0].messages[:2]
    assert system.role == "system" and system.content == f"{SYSTEM_PROMPT}\n\n{ANSWER_BLOCK}"
    assert user.role == "user" and user.content == "Does Acme use Lookwell?"
    # The block is per episode: the next row without one gets the plain prompt.
    plain = _reset(env, {"label": "yes"}, "tech_presence_v2", answer_format_block="  ")
    assert env.get_trajectories([plain])[0].messages[0].content == SYSTEM_PROMPT


def _signed_episode(answer: str, **env_kwargs):
    env = _env(**env_kwargs)
    eid = _reset(env, {"label": "yes"}, "tech_presence_v2", grading_rule="tech_presence_v2_chance")
    _answer_turn(env, eid, answer)
    trajectory = env.get_trajectories([eid])[0]
    return trajectory, env.rollout_metrics(trajectory)


@pytest.mark.parametrize(
    ("answer", "score"),
    [('{"answer": "yes"}', 1.0), ('{"answer": "unknown"}', 0.0), ('{"answer": "no"}', -1.0), ("no idea", -1.0)],
)
def test_a_signed_rule_pays_its_score_as_the_reward(answer, score):
    trajectory, metrics = _signed_episode(answer)
    components = trajectory.info[REWARD_COMPONENTS_KEY]
    assert trajectory.total_reward == pytest.approx(score)
    assert components[component_key(BELOW_CHANCE_COMPONENT)] == pytest.approx(min(0.0, score))
    assert metrics["outcome/score"] == score
    assert metrics[SOLVE_RATE_KEY] == (1.0 if score == 1.0 else 0.0)


def test_the_negative_part_follows_the_objective_weight():
    trajectory, _ = _signed_episode('{"answer": "no"}', reward_terms=[{"source": "environment", "weight": 0.5}])
    assert trajectory.total_reward == pytest.approx(-0.5)


def test_a_signed_rule_episode_without_an_answer_scores_minus_one():
    env = _env(max_turns=2, turn_overflow_penalty=0.2, answer_retries=0)
    eid = _reset(env, {"label": "yes"}, "tech_presence_v2", grading_rule="tech_presence_v2_chance")
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    step = _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    trajectory = env.get_trajectories([eid])[0]
    assert step.done and trajectory.total_reward == pytest.approx(-1.2)
    assert env.rollout_metrics(trajectory)["outcome/score"] == -1.0


def test_the_model_sees_the_harness_prompt_and_never_the_gold():
    case = _full_score_cases()["team_tech"]
    env = _env()
    eid = _reset(env, case["gold"], "team_tech")
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    trajectory = env.get_trajectories([eid])[0]
    assert trajectory.messages[0].role == "system" and trajectory.messages[0].content == SYSTEM_PROMPT
    shown = "\n".join(str(m.content) for m in trajectory.messages)
    assert "Risk Analytics" not in shown and "Ember Bank" not in shown


def test_snapshot_miss_is_an_answer_not_a_tool_error():
    env = _env(tool_error_penalty=0.5)
    eid = _reset(env, {"count": 1}, "people_count")
    step = _tool_turn(env, eid, _call("web_search", {"query": "never recorded"}))
    trajectory = env.get_trajectories([eid])[0]
    assert "not in snapshot" in _tool_messages(trajectory)[-1].content
    assert step.reward == 0.0
    assert env.rollout_metrics(trajectory)["episode/snapshot_misses"] == 1.0


def test_episode_ending_on_a_tool_call_scores_zero():
    env = _env(max_turns=2, answer_retries=0)
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    step = _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    assert step.done and step.truncated
    assert env.get_trajectories([eid])[0].info.get("gtm_grade") is None


def test_unreadable_gold_invalidates_the_episode():
    env = _env()
    eid = _reset(env, {"wrong_shape": True}, "hiring_rank")
    _answer_turn(env, eid, '{"ranking": []}')
    trajectory = env.get_trajectories([eid])[0]
    assert trajectory.info[EPISODE_INVALID_KEY] is True


def test_reset_refuses_a_row_without_a_rule():
    with pytest.raises(ValueError, match="grading rule"):
        _env().reset(["q"], [{"answer": "{}"}])


@pytest.mark.parametrize(
    ("written", "meant"),
    [
        ("web_search", "web_search"),
        ("web_searchcommentary", "web_search"),
        ("fetch_page<|channel|>commentary", "fetch_page"),
        ("functions.search_job_board", "search_job_board"),
        ("browse", None),
    ],
)
def test_canonical_tool_name(written, meant):
    assert canonical_tool_name(written) == meant


def test_leaked_tool_name_runs_the_tool_and_keeps_its_written_name():
    env = _env()
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_searchcommentary", SEARCH_ARGS), _call("browse", {"q": "x"}, "c1"))
    trajectory = env.get_trajectories([eid])[0]
    repaired, unknown = _tool_messages(trajectory)
    assert repaired.name == "web_searchcommentary" and json.loads(repaired.content)["results"]
    assert "Unknown tool" in unknown.content
    assert env.rollout_metrics(trajectory)["episode/tool_name_repairs"] == 1.0


def test_unknown_arguments_are_refused():
    env = _env()
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", {"query": "x", "freshness": "week"}))
    assert "unknown argument" in _tool_messages(env.get_trajectories([eid])[0])[-1].content


def _notices(trajectory):
    found = {}
    for turn, message in enumerate(_tool_messages(trajectory), start=1):
        payload = json.loads(message.content)
        if NOTICE_KEY in payload:
            found[turn] = payload[NOTICE_KEY]
    return found


def test_wrap_up_and_final_notices_land_on_gtm_bench_turns():
    env = _env(max_turns=8, wrap_up_turns=2)
    eid = _reset(env, {"count": 1}, "people_count")
    for _ in range(7):
        _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    notices = _notices(env.get_trajectories([eid])[0])
    assert notices == {5: notices[5], 7: FINAL_TURN_NOTICE}
    assert notices[5].startswith("You have 2 research turns left.")
    step = _answer_turn(env, eid, '{"count": 1}')
    assert step.done and env.get_trajectories([eid])[0].total_reward == pytest.approx(1.0)


def _research_then(env, gold, last_calls):
    """Two research turns, then the answer turn (``max_turns=3``) making ``last_calls``."""
    eid = _reset(env, gold, "people_count")
    for _ in range(2):
        _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    return eid, _tool_turn(env, eid, *last_calls)


def test_the_answer_turn_answer_is_graded():
    env = _env(max_turns=3, turn_overflow_penalty=0.2)
    eid = _reset(env, {"count": 1}, "people_count")
    for _ in range(2):
        _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    assert _notices(env.get_trajectories([eid])[0])[2] == FINAL_TURN_NOTICE
    step = _answer_turn(env, eid, '{"count": 1}')
    trajectory = env.get_trajectories([eid])[0]
    assert step.done and not step.truncated
    assert trajectory.info["gtm_grade"]["score"] == 1.0 and trajectory.total_reward == pytest.approx(1.0)


def test_a_tool_call_on_the_answer_turn_is_not_run_and_scores_zero_with_the_overflow_penalty():
    env = _env(max_turns=3, turn_overflow_penalty=0.2, answer_retries=0)
    eid, step = _research_then(env, {"count": 1}, [_call("fetch_page", {"url": PAGE_URL}, "c9")])
    trajectory = env.get_trajectories([eid])[0]
    dropped = _tool_messages(trajectory)[-1]
    assert step.done and step.truncated
    assert (dropped.tool_call_id, dropped.content) == ("c9", DROPPED_CALL_RESULT)
    assert trajectory.last_assistant_message().calls_rejected
    assert trajectory.info.get("gtm_grade") is None and trajectory.total_reward == pytest.approx(-0.2)
    metrics = env.rollout_metrics(trajectory)
    assert (metrics["episode/tool_calls"], metrics["episode/dropped_tool_calls"]) == (2.0, 1.0)


def test_the_async_answer_turn_drops_its_calls_too():
    env = _env(max_turns=2, answer_retries=0)
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    turn = {"finish_reason": "stop", "tool_calls": [_call("web_search", SEARCH_ARGS)]}
    step = asyncio.run(env.step_async([eid], [""], [turn]))[0]
    assert step.done and step.truncated
    assert _tool_messages(env.get_trajectories([eid])[0])[-1].content == DROPPED_CALL_RESULT


def test_final_answer_turn_off_runs_the_last_turns_calls():
    env = _env(max_turns=3, turn_overflow_penalty=0.2, final_answer_turn=False)
    eid, step = _research_then(env, {"count": 1}, [_call("web_search", SEARCH_ARGS)])
    trajectory = env.get_trajectories([eid])[0]
    assert step.done and step.truncated
    assert json.loads(_tool_messages(trajectory)[-1].content)["results"]
    assert trajectory.info.get("gtm_grade") is None and trajectory.total_reward == pytest.approx(-0.2)
    assert env.rollout_metrics(trajectory)["episode/tool_calls"] == 3.0


def test_gold_never_reaches_a_message():
    gold = {"count": 98765, "evidence_url": "https://gold-evidence.example/headcount"}
    env = _env(max_turns=3)
    eid, step = _research_then(env, gold, [_call("web_search", SEARCH_ARGS)])
    shown = json.dumps([m.to_dict(include_thinking=True) for m in env.get_trajectories([eid])[0].messages])
    shown += json.dumps(step.observation)
    assert "98765" not in shown and "gold-evidence.example" not in shown


@pytest.mark.parametrize(("research", "n"), [(30, 5), (11, 3), (10, 3), (8, 2), (3, 2)])
def test_default_wrap_up_scaling(research, n):
    assert default_wrap_up_turns(research) == n


def test_default_wrap_up_follows_the_turn_budget_and_zero_turns_it_off():
    assert _env(max_turns=12).notice_after_turn(8).startswith("You have 3 research turns left.")
    off = _env(max_turns=12, wrap_up_turns=0)
    assert [off.notice_after_turn(t) for t in range(1, 12)] == [None] * 10 + [FINAL_TURN_NOTICE]


def test_empty_turn_nudge_asks_for_the_json_answer():
    env = _env()
    eid = _reset(env, {"count": 1}, "people_count")
    env.step([eid], [""], [{"finish_reason": "stop"}])
    last = env.get_trajectories([eid])[0].messages[-1]
    assert last.role == "user" and "one JSON object" in last.content


def _fetch(env, eid, **args):
    _tool_turn(env, eid, _call("fetch_page", {"url": PAGE_URL, **args}))
    return json.loads(_tool_messages(env.get_trajectories([eid])[0])[-1].content)


def test_fetch_page_reads_the_recorded_6000_character_pages_in_smaller_views():
    env = _env(fetch_page_chars=2500)
    eid = _reset(env, {"count": 1}, "people_count")
    first = _fetch(env, eid)
    assert (first["offset"], len(first["content"]), first["next_offset"], first["total_chars"]) == (
        0,
        2500,
        2500,
        9000,
    )
    middle = _fetch(env, eid, offset=5000)
    assert (len(middle["content"]), middle["next_offset"]) == (1000, 6000)
    last = _fetch(env, eid, offset=6000)
    assert (len(last["content"]), last["next_offset"]) == (2500, 8500)
    assert env.get_trajectories([eid])[0].info["snapshot_misses"] == 0


def test_recording_args_align_offsets_to_the_recorded_grid():
    assert recording_args("fetch_page", {"url": PAGE_URL, "offset": 8999})["offset"] == 6000
    assert recording_args("web_search", SEARCH_ARGS) is SEARCH_ARGS


def test_search_and_job_board_results_are_cut_to_the_limits():
    env = _env(search_snippet_chars=60, job_board_jobs=3, job_snippet_chars=40, tool_view="v1")
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS), _call("search_job_board", BOARD_ARGS, "c1"))
    search, board = (json.loads(m.content) for m in _tool_messages(env.get_trajectories([eid])[0]))
    assert all(len(hit["snippet"]) <= 60 for hit in search["results"]) and len(search["results"]) == 5
    assert len(board["jobs"]) == 3 and all(len(job["snippet"]) <= 40 for job in board["jobs"])
    assert board["matched"] == 12 and "first 3 of this page's 12 jobs" in board["jobs_listed"]


def test_tool_descriptions_state_the_configured_sizes():
    schema = {t["function"]["name"]: t["function"] for t in _env(fetch_page_chars=1234).get_tools_schema()}
    assert "1234 characters at a time" in schema["fetch_page"]["description"]
    assert schema["web_search"]["parameters"]["properties"]["max_results"]["maximum"] == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fetch_page_chars": 0},
        {"fetch_page_chars": 7000},
        {"job_board_jobs": 0},
        {"wrap_up_turns": -1},
        {"final_answer_turn": "no"},
    ],
)
def test_bad_limits_are_refused(kwargs):
    with pytest.raises(ValueError):
        _env(**kwargs)


def test_builds_from_the_registry_with_no_options():
    env = build_environment("gtm_research", {"max_turns": 3})
    assert isinstance(env, GtmResearchEnvironment) and env.tool_mode == "replay"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tool_mode": "offline"}, "tool_mode"),
        ({"search_provider": "ddg"}, "search_provider"),
        ({"tool_mode": "record", "snapshot_repo": "org/snap"}, "writable snapshot_dir"),
        ({"snapshot_dir": "a", "snapshot_repo": "b"}, "not both"),
    ],
)
def test_bad_tool_options_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GtmResearchEnvironment(**kwargs)


def test_verify_backend_refuses_what_cannot_run(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="needs snapshot_dir"):
        GtmResearchEnvironment().verify_backend()
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        GtmResearchEnvironment(tool_mode="record", snapshot_dir=str(tmp_path)).verify_backend()
    _env().verify_backend()
    monkeypatch.delenv("LINKUP_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LINKUP_API_KEY"):
        GtmResearchEnvironment(
            tool_mode="replay-or-live", snapshot_dir=str(tmp_path), search_provider="linkup"
        ).verify_backend()


def test_verify_backend_creates_a_recording_cache_directory(monkeypatch, tmp_path):
    """The training recipes start each run from an empty per-run snapshot_dir that the trainer never creates."""
    monkeypatch.setenv("LINKUP_PAUSE_API_KEY", "test-key")
    cache = tmp_path / "run" / "snapshot-cache"
    GtmResearchEnvironment(
        tool_mode="replay-or-live", snapshot_dir=str(cache), search_provider="linkup_pause"
    ).verify_backend()
    assert cache.is_dir()
    with pytest.raises(ValueError, match="not a directory"):
        GtmResearchEnvironment(tool_mode="replay", snapshot_dir=str(tmp_path / "absent")).verify_backend()


def test_concurrent_recorders_of_one_key_leave_one_whole_entry(tmp_path):
    """Rollout actors share one snapshot_dir as a cache: racing writers of the same call never leave a partial file,
    and every reader replays the entry."""
    key_args = {"query": "Made Up Co", "max_results": 5}
    barrier = threading.Barrier(8)

    def record(i):
        def live(name, args):
            barrier.wait()
            return {
                "query": args["query"],
                "results": [{"url": f"https://example.com/{i}"}],
                "provider": "linkup_pause",
            }

        RecordedTools("replay-or-live", SnapshotStore(tmp_path), live, "linkup_pause")("web_search", key_args)

    threads = [threading.Thread(target=record, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(list(tmp_path.glob("web_search/*/*.json"))) == 1
    assert not list(tmp_path.rglob("*.tmp"))
    replay = RecordedTools("replay", SnapshotStore(tmp_path), lambda n, a: {}, "linkup_pause")
    assert len(replay("web_search", key_args)["results"]) == 1


def test_linkup_web_search_keys_are_tagged():
    linkup = json.loads(snapshot_key("web_search", SEARCH_ARGS, "linkup"))
    assert linkup["search_provider"] == "linkup"
    assert snapshot_key("web_search", SEARCH_ARGS, "linkup") != snapshot_key("web_search", SEARCH_ARGS, "tavily")


FROZEN_RECORD = {
    "oid": 1,
    "provider": "greenhouse",
    "board": {"provider": "greenhouse", "slug": "zephyrtools", "url": "https://job-boards.greenhouse.io/zephyrtools"},
    "board_name": "Zephyr Tools",
    "sumble_name": "Zephyr Tools Inc",
    "sumble_domain": "zephyrtools.example",
    "identity": {"status": "match"},
    "snapshot_date": "2026-12-05",
    "total": 30,
    "jobs": [
        {
            "id": str(1000 + i),
            "title": f"Data Engineer {i}" if i % 3 == 0 else f"Account Executive {i}",
            "team": "Data" if i % 3 == 0 else "Sales",
            "department": "Engineering" if i % 3 == 0 else "Revenue",
            "location": "Remote",
            "published": "2026-11-20",
            "url": f"https://job-boards.greenhouse.io/zephyrtools/jobs/{1000 + i}",
            "text": "We build pipelines in Lookwell BI. " * 20,
        }
        for i in range(30)
    ],
}


@pytest.fixture
def frozen_dir(tmp_path):
    directory = tmp_path / "frozen"
    directory.mkdir()
    (directory / "1.json.gz").write_bytes(gzip.compress(json.dumps(FROZEN_RECORD).encode()))
    return directory


def test_frozen_boards_resolve_names_domains_urls_and_slugs(frozen_dir):
    boards = FrozenBoards(frozen_dir)
    for company in ("Zephyr Tools", "zephyrtools.example", "https://job-boards.greenhouse.io/zephyrtools"):
        found = boards("search_job_board", {"company": company})
        assert found["frozen"] is True and found["matched"] == 30 and found["page_size"] == 25, company
    assert boards("search_job_board", {"company": "x", "company_slug": "zephyrtools"})["total_jobs"] == 30
    narrowed = boards("search_job_board", {"company": "Zephyr Tools", "keyword": "data engineer"})
    assert narrowed["matched"] == 10 and narrowed["by_team"] == [{"name": "Data", "count": 10}]
    posting = boards("fetch_page", {"url": "https://job-boards.greenhouse.io/zephyrtools/jobs/1003"})
    assert posting["content"].startswith("Title: Data Engineer 3") and posting["frozen"] is True
    gone = boards("fetch_page", {"url": "https://job-boards.greenhouse.io/zephyrtools/jobs/9"})
    assert "not in the frozen copy" in gone["error"]
    for name, args in (
        ("search_job_board", {"company": "Other Co"}),
        ("fetch_page", {"url": PAGE_URL}),
        ("web_search", SEARCH_ARGS),
    ):
        assert boards(name, args) is None


def test_frozen_answers_come_first_are_cut_for_the_model_and_never_recorded(frozen_dir, tmp_path):
    snapshot = tmp_path / "snap"
    env = _env(
        tool_mode="record",
        snapshot_dir=str(snapshot),
        frozen_boards_dir=str(frozen_dir),
        job_board_jobs=3,
        tool_view="v1",
    )
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("search_job_board", {"company": "Zephyr Tools", "keyword": "lookwell"}))
    _tool_turn(env, eid, _call("fetch_page", {"url": "https://job-boards.greenhouse.io/zephyrtools", "offset": 100}))
    board, listing = (json.loads(m.content) for m in _tool_messages(env.get_trajectories([eid])[0]))
    assert board["frozen"] is True and board["matched"] == 30 and len(board["jobs"]) == 3
    assert listing["offset"] == 100 and len(listing["content"]) == 3000
    assert not list(snapshot.rglob("*.json"))
    assert env.rollout_metrics(env.get_trajectories([eid])[0])["episode/frozen_board_answers"] == 2.0


def test_a_call_no_frozen_board_answers_falls_through_to_the_snapshot(frozen_dir):
    env = _env(frozen_boards_dir=str(frozen_dir), tool_view="v1")
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("search_job_board", BOARD_ARGS))
    result = json.loads(_tool_messages(env.get_trajectories([eid])[0])[-1].content)
    assert "frozen" not in result and result["matched"] == 12
    assert env.get_trajectories([eid])[0].info["snapshot_misses"] == 0


def test_frozen_board_options_are_checked(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        GtmResearchEnvironment(frozen_boards_dir="a", frozen_boards_repo="b")
    with pytest.raises(ValueError, match="frozen boards"):
        _env(frozen_boards_dir=str(tmp_path / "missing")).verify_backend()


def test_task_rows_keep_gold_out_of_the_prompt():
    raw = {
        "task_id": "T-9",
        "family": "team_tech",
        "prompt": "Which teams use Tableaux?",
        "gold_answer": '{"yes": []}',
    }
    row = training_row(task_row(raw))
    assert row == {
        "prompt": "Which teams use Tableaux?",
        "answer": '{"yes":[]}',
        "family": "team_tech",
        "task_id": "T-9",
        "grading_rule": "team_tech",
        "answer_format_block": "",
    }
    leaky = {**raw, "prompt": "See https://example.com/proof", "gold_answer": '{"url": "https://example.com/proof"}'}
    with pytest.raises(ValueError, match="repeats"):
        task_row(leaky)
    with pytest.raises(ValueError, match="no grading rule"):
        task_row({**raw, "family": "unknown_family"})


def test_v3_2_rows_carry_their_rule_and_answer_format_block():
    raw = {
        "task_id": "TP-1",
        "family": "tech_presence_v2",
        "grading_rule": "tech_presence_v2_chance",
        "prompt": "Does Acme use Lookwell?",
        "answer_format_block": f"  {ANSWER_BLOCK}\n",
        "gold_answer": '{"label": "yes", "evidence_url": "https://acme.example/job"}',
    }
    row = training_row(task_row(raw))
    assert tuple(row) == TRAINING_COLUMNS
    assert (row["grading_rule"], row["answer_format_block"]) == ("tech_presence_v2_chance", ANSWER_BLOCK)
    with pytest.raises(ValueError, match="repeats"):
        task_row({**raw, "answer_format_block": "Cite https://acme.example/job"})


def test_grading_module_has_one_rule_per_family():
    assert all(isinstance(rule, GradingRule) and rule.answer_keys for rule in grading.GRADING_RULES.values())


# --- Linkup Training platform: snapshot keys and fetch_page routing to the provider's page copies ---

PAUSE_URL = "https://news.test/acme-b"
PAUSE_ROWS = [
    {"title": "Acme raises $40M", "url": PAUSE_URL, "snippet": "Acme raised.", "doc_id": "doc-1"},
    {"title": "Acme careers", "url": "https://acme.test/careers", "snippet": "Jobs."},
]


def test_training_keys_match_gtm_bench_byte_for_byte():
    # The same strings are pinned in gtm_bench's Linkup Training tests, so either side's recording replays.
    tags = {"as_of": "2026-12-03"}
    assert snapshot_key("web_search", {"query": "Acme"}, "linkup_rewind", tags) == (
        '{"args":{"max_results":8,"query":"acme"},"as_of":"2026-12-03",'
        '"search_provider":"linkup_rewind","tool":"web_search","v":1}'
    )
    assert snapshot_key(
        "fetch_page", {"url": "https://acme.example/about"}, "linkup_rewind", tags, page_source="linkup_rewind"
    ) == (
        '{"args":{"offset":0,"render":false,"url":"https://acme.example/about"},"as_of":"2026-12-03",'
        '"page_source":"linkup_rewind","tool":"fetch_page","v":1}'
    )
    assert snapshot_key(
        "fetch_page",
        {"url": "https://acme.example/about"},
        "linkup_pause",
        {"search_profile": "hybrid"},
        page_source="linkup_pause",
    ) == (
        '{"args":{"offset":0,"render":false,"url":"https://acme.example/about"},'
        '"page_source":"linkup_pause","tool":"fetch_page","v":1}'
    )
    assert (
        json.loads(snapshot_key("web_search", {"query": "a"}, "linkup_pause", {"search_profile": "hybrid"}))[
            "search_profile"
        ]
        == "hybrid"
    )


class _FakeTraining:
    """Live tools and a provider page reader that record what they were asked."""

    def __init__(self, copies):
        self.copies = copies
        self.live_calls = []
        self.fetches = []

    def live(self, name, args):
        self.live_calls.append(name)
        if name == "web_search":
            return {"query": args["query"], "provider": "linkup_pause", "results": PAUSE_ROWS, "cached": False}
        return {"url": args["url"], "final_url": args["url"], "content": "live", "offset": 0, "next_offset": None}

    def fetch(self, provider, url, offset, doc_id):
        self.fetches.append((provider, url, offset, doc_id))
        text = self.copies.get(url)
        return None if text is None else {"url": url, "content": text, "offset": offset, "page_source": provider}


def _training_tools(mode, store, fake, frozen=None):
    return RecordedTools(mode, store, fake.live, "linkup_pause", frozen=frozen, provider_fetch=fake.fetch)


def test_search_hides_doc_ids_and_fetch_reads_the_provider_copy(tmp_path):
    fake = _FakeTraining({PAUSE_URL: "frozen text"})
    store = SnapshotStore(tmp_path)
    tools, pages = _training_tools("record", store, fake), EpisodePages("linkup_pause")
    seen = tools("web_search", {"query": "acme"}, pages=pages)
    assert all("doc_id" not in row for row in seen["results"])
    recorded = store.get("web_search", snapshot_key("web_search", {"query": "acme"}, "linkup_pause"))
    assert recorded["result"]["results"][0]["doc_id"] == "doc-1"
    page = tools("fetch_page", {"url": "HTTPS://news.test/acme-b#x"}, pages=pages)
    assert page["content"] == "frozen text" and fake.fetches == [("linkup_pause", PAUSE_URL, 0, "doc-1")]
    # A URL the search returned without a doc_id, or never returned, takes the usual path.
    assert tools("fetch_page", {"url": "https://acme.test/careers"}, pages=pages)["content"] == "live"
    assert tools("fetch_page", {"url": "https://other.test/"}, pages=pages)["content"] == "live"


def test_no_copy_falls_back_and_replays_without_the_provider(tmp_path):
    store = SnapshotStore(tmp_path)
    fake = _FakeTraining({})
    tools, pages = _training_tools("replay-or-live", store, fake), EpisodePages("linkup_pause")
    tools("web_search", {"query": "acme"}, pages=pages)
    assert tools("fetch_page", {"url": PAUSE_URL}, pages=pages)["content"] == "live"
    key = snapshot_key("fetch_page", {"url": PAUSE_URL}, "linkup_pause", page_source="linkup_pause")
    assert store.get("fetch_page", key)["result"] == {"no_copy": True}
    replay_fake = _FakeTraining({PAUSE_URL: "not read"})
    replay, replay_pages = _training_tools("replay", store, replay_fake), EpisodePages("linkup_pause")
    replay("web_search", {"query": "acme"}, pages=replay_pages)
    assert replay("fetch_page", {"url": PAUSE_URL}, pages=replay_pages)["content"] == "live"
    assert replay_fake.fetches == [] and replay_fake.live_calls == []


def test_frozen_boards_answer_before_the_provider_copy_and_routing_can_be_off():
    fake = _FakeTraining({PAUSE_URL: "frozen text"})

    def frozen(name, args):
        return {"frozen": True} if name == "fetch_page" else None

    tools, pages = _training_tools("live", None, fake, frozen), EpisodePages("linkup_pause")
    tools("web_search", {"query": "acme"}, pages=pages)
    assert tools("fetch_page", {"url": PAUSE_URL}, pages=pages) == {"frozen": True}
    off_tools, off = _training_tools("live", None, fake), EpisodePages("linkup_pause", route_fetch=False)
    assert all("doc_id" not in r for r in off_tools("web_search", {"query": "acme"}, pages=off)["results"])
    assert off_tools("fetch_page", {"url": PAUSE_URL}, pages=off)["content"] == "live"
    assert fake.fetches == []


def test_rewind_routes_the_url_as_its_search_returned_it():
    pages = EpisodePages("linkup_rewind")
    pages.learn({"results": [{"title": "", "url": "https://acme.test/About", "snippet": ""}]})
    assert pages.lookup("HTTPS://ACME.test/About#top") == ("https://acme.test/About", None)
    assert pages.lookup("https://acme.test/about") is None


def _record_training_snapshot(root, as_of="2026-12-03"):
    """A Pause recording made the way a live run makes it: the search with doc_ids and the provider's page."""
    fake = _FakeTraining({PAUSE_URL: "frozen article text"})
    tools = RecordedTools("record", SnapshotStore(root), fake.live, "linkup_pause", provider_fetch=fake.fetch)
    pages = EpisodePages("linkup_pause")
    tools("web_search", {"query": "acme raises", "max_results": 8}, pages=pages)
    tools("fetch_page", {"url": PAUSE_URL, "offset": 0}, pages=pages)


def test_environment_replays_provider_pages_and_counts_them(tmp_path):
    _record_training_snapshot(tmp_path)
    env = _env(snapshot_dir=str(tmp_path), search_provider="linkup_pause")
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", {"query": "acme raises"}))
    _tool_turn(env, eid, _call("fetch_page", {"url": PAUSE_URL}))
    search, page = (json.loads(m.content) for m in _tool_messages(env.get_trajectories([eid])[0]))
    assert [set(r) for r in search["results"]] == [{"title", "url", "snippet"}] * 2
    assert page["content"] == "frozen article text" and page["page_source"] == "linkup_pause"
    trajectory = env.get_trajectories([eid])[0]
    assert env.rollout_metrics(trajectory)["episode/page_source_answers"] == 1.0
    assert trajectory.info["snapshot_misses"] == 0


def test_environment_with_provider_fetch_off_replays_only_the_live_page(tmp_path):
    _record_training_snapshot(tmp_path)
    env = _env(snapshot_dir=str(tmp_path), search_provider="linkup_pause", provider_fetch=False)
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", {"query": "acme raises"}))
    _tool_turn(env, eid, _call("fetch_page", {"url": PAUSE_URL}))
    page = json.loads(_tool_messages(env.get_trajectories([eid])[0])[-1].content)
    assert "not in snapshot" in page["error"]


def test_training_options_are_checked():
    with pytest.raises(ValueError, match="rewind_as_of"):
        GtmResearchEnvironment(search_provider="linkup_rewind", rewind_as_of="2026/12/03")
    with pytest.raises(ValueError, match="provider_fetch"):
        GtmResearchEnvironment(search_provider="linkup_pause", provider_fetch="yes")
    with pytest.raises(ValueError, match="search_provider"):
        GtmResearchEnvironment(search_provider="linkup_paused")
    env = _env(search_provider="linkup_rewind")
    with pytest.raises(ValueError, match="as_of"):
        _reset(env, {"count": 1}, "people_count", as_of="yesterday")
    eid = _reset(env, {"count": 1}, "people_count", as_of="2026-12-05")
    assert env.get_trajectories([eid])[0].info["rewind_as_of"] == "2026-12-05"


def test_frozen_boards_read_the_published_neutral_schema(tmp_path):
    neutral = {k: v for k, v in FROZEN_RECORD.items() if k not in ("oid", "sumble_name", "sumble_domain")}
    neutral = {
        "record_id": "0f3a9c2b1d4e5f60",
        "index_order": 0,
        **neutral,
        "company_name": "Zephyr Tools Inc",
        "company_domain": "zephyrtools.example",
    }
    (tmp_path / "0f3a9c2b1d4e5f60.json.gz").write_bytes(gzip.compress(json.dumps(neutral).encode()))
    boards = FrozenBoards(tmp_path)
    for company in ("Zephyr Tools Inc", "zephyrtools.example", "Zephyr Tools"):
        assert boards("search_job_board", {"company": company})["matched"] == 30, company


def test_index_order_picks_the_record_that_answers_for_a_shared_board():
    late = {**FROZEN_RECORD, "record_id": "a", "index_order": 1, "board_name": "Late"}
    early = {**FROZEN_RECORD, "record_id": "b", "index_order": 0, "board_name": "Early"}
    (answering,) = FrozenIndex.from_records([late, early]).boards.values()
    assert answering["board_name"] == "Early"
    assert record_order({"oid": 12}) == "12" and record_order({"index_order": 3}) == "00000003"


def test_the_task_set_file_names_the_current_sets_and_their_rewind_days():
    # Follows the file instead of naming a version, so moving to a new task set edits task_set.env only.
    task_set = read_task_set()
    assert re.fullmatch(r"v\d+(_\d+)*", task_set.name), task_set.name
    assert re.fullmatch(r"ext_v\d+", task_set.ext_name), task_set.ext_name
    # The environment's default day is the default set's, which eval.sh reads from the same file.
    assert task_set.rewind_as_of == DEFAULT_REWIND_AS_OF
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", task_set.ext_rewind_as_of)


def test_a_task_set_whose_files_are_missing_stops_the_build(tmp_path):
    task_set = read_task_set()
    data = tmp_path / "data"
    data.mkdir()
    (data / "tasks_v3_2_train.csv").write_text("task_id\n")
    main, ext = task_set.name, task_set.ext_name
    with pytest.raises(FileNotFoundError, match=f"{main} and {ext}") as err:
        task_set.files(tmp_path)
    assert f"tasks_{main}_train.csv" in str(err.value) and f"tasks_{ext}_eval.csv" in str(err.value)
    for name in (f"{main}_train", f"{main}_eval", f"{main}_heldout_people_count", f"{ext}_train", f"{ext}_eval"):
        (data / f"tasks_{name}.csv").write_text("task_id\n")
    assert task_set.files(tmp_path)["variant_test"] == data / f"tasks_{ext}_eval.csv"


def test_read_task_set_names_a_missing_key(tmp_path):
    path = tmp_path / "task_set.env"
    path.write_text("# comment\nGTM_TASK_SET=v9\n")
    with pytest.raises(ValueError, match="GTM_EXT_TASK_SET"):
        read_task_set(path)


# Answer turns, retries and leaked calls: gtm_bench's agent loop (gtm_bench/agent.py next_step).


def _research(env, eid, turns):
    for _ in range(turns):
        _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))


def test_answer_turns_offer_no_tools_and_an_empty_one_is_asked_once_more():
    env = _env(max_turns=3)
    eid = _reset(env, {"count": 1}, "people_count")
    trajectory = env.get_trajectories([eid])[0]
    assert env.turn_limit == 4 and env.rewrites_history_in_view
    assert env.uses_tools_next_turn(trajectory)
    _research(env, eid, 2)
    assert not env.uses_tools_next_turn(trajectory)
    step = env.step([eid], [""], [{"finish_reason": "stop"}])[0]
    assert not step.done and trajectory.messages[-1].content == ANSWER_RETRY_NUDGE
    assert not env.uses_tools_next_turn(trajectory)
    step = _answer_turn(env, eid, '{"count": 1}')
    assert step.done and not step.truncated and trajectory.info["gtm_grade"]["score"] == 1.0
    assert env.rollout_metrics(trajectory)["episode/answer_retries"] == 1.0


def test_answer_turn_tools_on_keeps_the_schema_on_every_turn():
    env = _env(max_turns=3, answer_turn_tools=True)
    eid = _reset(env, {"count": 1}, "people_count")
    _research(env, eid, 2)
    assert env.uses_tools_next_turn(env.get_trajectories([eid])[0])


@pytest.mark.parametrize("retries", [0, 1])
def test_an_answer_turn_without_an_answer_is_retried_then_scores_the_floor(retries):
    env = _env(max_turns=3, answer_turn_tools=True, turn_overflow_penalty=0.2, answer_retries=retries)
    eid = _reset(env, {"count": 1}, "people_count")
    _research(env, eid, 2)
    for attempt in range(retries + 1):
        step = _tool_turn(env, eid, _call("fetch_page", {"url": PAGE_URL}, f"c{attempt}"))
        trajectory = env.get_trajectories([eid])[0]
        assert _tool_messages(trajectory)[-1].content == DROPPED_CALL_RESULT
        if attempt < retries:
            assert not step.done and trajectory.messages[-1].content == ANSWER_RETRY_NUDGE
    assert step.done and step.truncated
    assert trajectory.info.get("gtm_grade") is None and trajectory.total_reward == pytest.approx(-0.2)
    metrics = env.rollout_metrics(trajectory)
    assert (metrics["episode/dropped_tool_calls"], metrics["episode/answer_retries"]) == (retries + 1.0, retries)


def test_a_json_answer_beside_answer_turn_calls_is_graded_but_not_on_a_research_turn():
    env = _env(max_turns=3, answer_turn_tools=True)
    eid = _reset(env, {"count": 1}, "people_count")
    turn = {"finish_reason": "stop", "tool_calls": [_call("web_search", SEARCH_ARGS)]}
    step = env.step([eid], ['{"count": 1}'], [turn])[0]
    assert not step.done and json.loads(_tool_messages(env.get_trajectories([eid])[0])[-1].content)["results"]
    _research(env, eid, 1)
    step = env.step([eid], ['{"count": 1}'], [turn])[0]
    trajectory = env.get_trajectories([eid])[0]
    assert step.done and trajectory.info["gtm_grade"]["score"] == 1.0
    assert env.rollout_metrics(trajectory)["episode/dropped_tool_calls"] == 1.0


LEAKED_CALLS = [
    'commentary to=functions.search_job_boardjson{"company": "Atlys", "keyword": "data"',
    '<|channel|>commentary json{"query": "acme"}<|call|>',
    '{"name": "web_search", "arguments": {"query": "acme"}}',
    '```json\n{"function": {"name": "fetch_page", "arguments": "{}"}}\n```',
]


@pytest.mark.parametrize("text", LEAKED_CALLS)
def test_leaked_tool_calls_are_recognised(text):
    assert is_leaked_tool_call(text)


@pytest.mark.parametrize(
    "text",
    ['{"count": 1}', '{"name": "Acme", "count": 2}', 'Answer: {"company": "web_search"}', "the functions of to=", ""],
)
def test_answers_are_not_leaked_calls(text):
    assert not is_leaked_tool_call(text)


@pytest.mark.parametrize("text", LEAKED_CALLS)
def test_a_leaked_call_on_a_research_turn_is_nudged_not_graded(text):
    env = _env(max_turns=4)
    eid = _reset(env, {"count": 1}, "people_count")
    step = _answer_turn(env, eid, text)
    trajectory = env.get_trajectories([eid])[0]
    assert not step.done and "gtm_grade" not in trajectory.info
    assert trajectory.messages[-1].content == TOOL_VALIDATION_NUDGE
    assert trajectory.messages[-2].calls_rejected
    _research(env, eid, 1)
    step = _answer_turn(env, eid, text)
    assert not step.done and trajectory.messages[-1].content == FINAL_TURN_NOTICE
    assert _answer_turn(env, eid, '{"count": 1}').done and trajectory.info["gtm_grade"]["score"] == 1.0
    assert env.rollout_metrics(trajectory)["episode/leaked_tool_calls"] == 2.0


def test_a_leaked_call_on_the_last_answer_turn_ends_unanswered():
    env = _env(max_turns=2, turn_overflow_penalty=0.2)
    eid = _reset(env, {"count": 1}, "people_count")
    _research(env, eid, 1)
    assert not _answer_turn(env, eid, LEAKED_CALLS[0]).done
    step = asyncio.run(env.step_async([eid], [LEAKED_CALLS[1]], [{"finish_reason": "stop"}]))[0]
    trajectory = env.get_trajectories([eid])[0]
    assert step.done and step.truncated and "gtm_grade" not in trajectory.info
    assert trajectory.total_reward == pytest.approx(-0.2)


def test_an_empty_last_research_turn_gets_the_final_turn_notice():
    env = _env(max_turns=3)
    eid = _reset(env, {"count": 1}, "people_count")
    _research(env, eid, 1)
    env.step([eid], [""], [{"finish_reason": "stop"}])
    assert env.get_trajectories([eid])[0].messages[-1].content == FINAL_TURN_NOTICE


def test_research_and_answer_turns_state_their_own_reasoning_level():
    env = _env(max_turns=3, reasoning_effort_research="medium", reasoning_effort_answer="low")
    eid = _reset(env, {"count": 1}, "people_count")
    trajectory = env.get_trajectories([eid])[0]
    assert env.resolve_turn_reasoning_effort(trajectory, "high") == "medium"
    _research(env, eid, 2)
    assert env.resolve_turn_reasoning_effort(trajectory, "high") == "low"
    plain = _env(max_turns=3, answer_turn_tools=True)
    assert plain.resolve_turn_reasoning_effort(trajectory, "high") == "high" and not plain.rewrites_history_in_view
    with pytest.raises(ValueError, match="reasoning_effort_answer"):
        _env(reasoning_effort_answer="max")


def test_kept_reasoning_reaches_every_later_prompt_as_the_calls_analysis_text():
    env = _env(max_turns=4, keep_reasoning_across_turns=True)
    eid = _reset(env, {"count": 1}, "people_count")
    for n in range(2):
        turn = {
            "finish_reason": "stop",
            "tool_calls": [_call("web_search", SEARCH_ARGS, f"c{n}")],
            "reasoning": f"r{n}",
        }
        step = env.step([eid], [""], [turn])[0]
    calls = [m for m in step.observation if m.get("tool_calls")]
    assert [m["content"] for m in calls] == ["r0", "r1"]
    assert not any("thinking" in m or "reasoning_content" in m for m in step.observation)
    dropped = _env(max_turns=4)
    eid = _reset(dropped, {"count": 1}, "people_count")
    turn = {"finish_reason": "stop", "tool_calls": [_call("web_search", SEARCH_ARGS)], "reasoning": "r0"}
    dropped.step([eid], [""], [turn])
    step = _tool_turn(dropped, eid, _call("web_search", SEARCH_ARGS))
    assert [m["content"] for m in step.observation if m.get("tool_calls")] == ["", ""]
    with pytest.raises(ValueError, match="carry_reasoning"):
        _env(keep_reasoning_across_turns=True, carry_reasoning=True)


def test_parallel_load_reads_the_records_in_file_order(tmp_path):
    records = [{**FROZEN_RECORD, "oid": n, "board_name": f"Board {n}"} for n in range(40)]
    for n, record in enumerate(records):
        (tmp_path / f"{n:03d}.json.gz").write_bytes(gzip.compress(json.dumps(record).encode()))
    assert load_records(tmp_path, workers=8) == load_records(tmp_path, workers=1) == records
    assert FrozenIndex.from_records(load_records(tmp_path, workers=8)) == FrozenIndex.from_records(records)


_KNOB_KWARGS = {"max_turns": 2, "reasoning_effort": "low", "reasoning_effort_research": "medium"}


def test_the_eval_runner_sends_each_turn_its_tools_and_level(monkeypatch):
    env = _env(**_KNOB_KWARGS)
    call = SimpleNamespace(id="c0", function=SimpleNamespace(name="web_search", arguments=json.dumps(SEARCH_ARGS)))
    replies = [chat_reply("", finish_reason="tool_calls", tool_calls=[call]), chat_reply('{"count": 1}')]
    requests = []

    async def fake_chat(client, **request):
        requests.append(request)
        return replies[len(requests) - 1]

    monkeypatch.setattr(eval_runner, "chat_completion", fake_chat)
    context = {"answer": json.dumps({"count": 1}), "family": "people_count"}
    traj = asyncio.run(
        eval_runner.run_episode(env, "q", context, None, rollout=RolloutConfig(max_tokens=64), extra_body={})
    )
    assert traj.info["gtm_grade"]["score"] == 1.0
    assert [r["tools"] is not eval_runner.NOT_GIVEN for r in requests] == [True, False]
    assert [r["extra_body"]["reasoning_effort"] for r in requests] == ["medium", "low"]


def test_the_rollout_actor_sends_each_turn_its_tools_and_level():
    cls = ray_actors.EnvironmentActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    config = {**_KNOB_KWARGS, "snapshot_dir": str(SNAPSHOT_DIR)}
    actor.__init__(actor_id=0, env_type="gtm_research", env_config=config)
    call = {"id": "c0", "type": "function", "function": {"name": "web_search", "arguments": json.dumps(SEARCH_ARGS)}}
    turns = [
        ray_actors.TurnGeneration(text="", tool_calls=[call], reasoning="", tokens=3, finish_reason="tool_calls"),
        ray_actors.TurnGeneration(text='{"count": 1}', tool_calls=[], reasoning="", tokens=3, finish_reason="stop"),
    ]
    payloads = []

    async def fake_generate(client, url, messages, cfg, reasoning_effort=None, uses_tools=True):
        payloads.append(actor._build_payload(messages, cfg, reasoning_effort, uses_tools))
        return turns[len(payloads) - 1]

    actor._http_client = None
    actor._generate = fake_generate
    context = {"answer": json.dumps({"count": 1}), "family": "people_count"}
    result = asyncio.run(actor.run_episode("q", context, "http://x", RolloutConfig(max_tokens=64)))
    assert result.error is None and result.total_reward == pytest.approx(1.0)
    assert ["tools" in p for p in payloads] == [True, False]
    assert [p["reasoning_effort"] for p in payloads] == ["medium", "low"]


def _raw_call(raw: str) -> dict:
    return {
        "id": "c0",
        "type": "function",
        "function": {"name": "search_job_board", "arguments": json.dumps({"_raw": raw})},
    }


@pytest.mark.parametrize("view", ["v1", "v2"])
def test_unparsable_arguments_show_the_expected_shape_under_v2_at_the_same_price(view):
    env = _env(tool_view=view, tool_error_penalty=0.5)
    eid = _reset(env, {"count": 1}, "people_count")
    raw = '{"company":"Wells Fargo","keyword":"ETL","",' + "x" * 300
    step = _tool_turn(env, eid, _raw_call(raw))
    trajectory = env.get_trajectories([eid])[0]
    content = _tool_messages(trajectory)[-1].content
    assert step.reward == pytest.approx(-0.5)
    assert trajectory.last_assistant_message().calls_rejected
    if view == "v1":
        assert "unknown argument '_raw'" in content
        return
    payload = json.loads(content.removeprefix("Error: "))
    assert payload["error"] == "the arguments were not valid JSON, so the call did not run"
    assert payload["expected"]["company"] == "string (required)"
    assert payload["expected"]["keyword"] == "string"
    assert payload["expected"]["provider"].startswith("one of auto, greenhouse")
    assert payload["received"] == raw[:200]


def test_a_hung_tool_call_answers_a_timeout_and_frees_the_caller():
    env = _env(job_board_budget_s=0.05, fetch_deadline_s=0.05, tool_call_timeout_s=0.2)
    release = threading.Event()
    marker = contextvars.ContextVar("marker", default=None)
    seen = []

    def hang(query: str) -> str:
        seen.append(marker.get())
        release.wait(5)
        return "late"

    marker.set("episode")
    started = time.monotonic()
    result = json.loads(env._bounded("web_search", hang)(query="x"))
    assert result == {"error": "tool call timed out after 0.2 s", "error_class": "timeout"}
    assert time.monotonic() - started < 2 and seen == ["episode"]
    release.set()
    assert env._bounded("web_search", lambda query: f"ran {query}")(query="y") == "ran y"


def test_every_tool_call_books_its_wall_time_by_tool_on_both_step_paths():
    env = _env()
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS), _call("search_job_board", BOARD_ARGS, "c1"))
    turn = {
        "finish_reason": "stop",
        "tool_calls": [_call("fetch_page", {"url": PAGE_URL}), _call("web_search", SEARCH_ARGS, "c1")],
    }
    asyncio.run(env.step_async([eid], [""], [turn]))
    trajectory = env.get_trajectories([eid])[0]
    latencies = trajectory.info[TOOL_LATENCIES_KEY]
    assert {name: len(calls) for name, calls in latencies.items()} == {
        "web_search": 2,
        "search_job_board": 1,
        "fetch_page": 1,
    }
    calls = [s for per_tool in latencies.values() for s in per_tool]
    metrics = env.rollout_metrics(trajectory)
    assert metrics["episode/tool_time_s"] == pytest.approx(sum(calls))
    assert metrics["episode/tool_latency_s_max"] == max(calls)
    assert metrics["episode/tool_latency_s/web_search"] == pytest.approx(sum(latencies["web_search"]) / 2)


def test_a_timed_out_call_books_its_whole_wait():
    env = _env(job_board_budget_s=0.05, fetch_deadline_s=0.05, tool_call_timeout_s=0.2)
    eid = _reset(env, {"count": 1}, "people_count")
    trajectory = env.get_trajectories([eid])[0]
    release = threading.Event()
    with env._episode_binding(trajectory):
        env._bounded("fetch_page", lambda url: release.wait(5) and "late")(url="x")
    release.set()
    (waited,) = trajectory.info[TOOL_LATENCIES_KEY]["fetch_page"]
    assert 0.2 <= waited < 2


def test_tool_latency_metrics():
    metrics = tool_latency_metrics({"web_search": [1.0, 3.0], "fetch_page": [0.5], "search_job_board": []})
    assert metrics == {
        "episode/tool_time_s": 4.5,
        "episode/tool_latency_s_mean": 1.5,
        "episode/tool_latency_s_max": 3.0,
        "episode/tool_latency_s/web_search": 2.0,
        "episode/tool_latency_s/fetch_page": 0.5,
    }
    # No call: the total only, so the means over episodes count only episodes that waited on a tool.
    assert tool_latency_metrics({}) == {"episode/tool_time_s": 0.0}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tool_call_timeout_s": 50.0}, "tool_call_timeout_s"),
        ({"fetch_deadline_s": 0}, "fetch_deadline_s"),
        ({"render_fallback": "off"}, "render_fallback"),
    ],
)
def test_bad_robustness_options_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _env(**kwargs)


def test_robustness_options_reach_the_live_tools():
    env = _env(fetch_deadline_s=12.0, render_fallback=False, tool_call_timeout_s=150.0)
    assert env.live_settings.fetch_deadline_s == 12.0 and env.live_settings.render_fallback is False
    assert env.tool_call_timeout_s == 150.0


def test_frozen_boards_load_once_in_the_background_and_web_search_never_waits(tmp_path):
    frozen = FrozenBoards(tmp_path / "missing")
    assert frozen("web_search", {"query": "acme"}) is None
    with pytest.raises(ValueError, match="does not exist"):
        frozen("fetch_page", {"url": "https://boards.greenhouse.io/acme"})
    index = FrozenIndex.from_records([])
    loaded = FrozenBoards(index=index)
    loaded.preload()
    assert loaded.index is index


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# open_stack_grounded_named_prior: the episode's evidence, collected as the model receives each result.

NAMED_RULE = "open_stack_grounded_named_prior"
OPEN_STACK_GOLD = next(c for c in PARITY["cases"] if c["rule"] == NAMED_RULE)["gold"]
# Shown by the recorded web_search (SEARCH_ARGS) with a snippet that names Lookwell BI.
SEARCH_RESULT_URL = "https://example.com/acme/0"


def _open_stack_reply(*items):
    return json.dumps({"technologies": [{"name": n, "evidence_url": u} for n, u in items]})


def _open_stack_episode(env, reply, rule=NAMED_RULE):
    eid = _reset(env, OPEN_STACK_GOLD, "open_stack", grading_rule=rule)
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS), _call("search_job_board", BOARD_ARGS, "c1"))
    _tool_turn(env, eid, _call("fetch_page", {"url": PAGE_URL}, "c2"))
    _answer_turn(env, eid, reply)
    return env.get_trajectories([eid])[0]


def test_shown_text_rules_need_the_texts():
    case = next(c for c in PARITY["cases"] if c["rule"] == NAMED_RULE)
    with pytest.raises(ValueError, match="shown_texts"):
        grade(NAMED_RULE, case["predicted"], case["gold"])


@pytest.mark.parametrize(
    ("items", "score"),
    [
        # The fetched page names Lookwell BI; one of two gold products and no wrong one.
        ((("Lookwell", "http://www.careers.acme-foods.example/jobs/"),), 0.666667),
        # A search result's snippet names it too.
        ((("Lookwell BI", SEARCH_RESULT_URL),), 0.666667),
        # Chartly's cited result was shown but never names it: a false positive, so the prior rescaling applies.
        ((("Lookwell BI", PAGE_URL), ("Chartly", SEARCH_RESULT_URL)), 0.0),
        # A URL no tool showed.
        ((("Lookwell BI", "https://careers.acme-foods.example/jobs/lookwell"),), 0.0),
    ],
)
def test_an_episode_is_graded_from_what_its_tools_showed(items, score):
    trajectory = _open_stack_episode(_env(), _open_stack_reply(*items))
    assert trajectory.info["gtm_grade"]["score"] == score
    assert trajectory.total_reward == pytest.approx(score)


def test_the_evidence_is_the_view_the_model_received_and_leaves_with_the_grade():
    env = _env()
    eid = _reset(env, OPEN_STACK_GOLD, "open_stack", grading_rule=NAMED_RULE)
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS), _call("fetch_page", {"url": PAGE_URL}, "c1"))
    trajectory = env.get_trajectories([eid])[0]
    evidence = trajectory.info[EVIDENCE_KEY]
    received = {m.tool_call_id: m.content for m in _tool_messages(trajectory)}
    expected = EpisodeEvidence()
    expected.add_tool_result("web_search", SEARCH_ARGS, received["c0"])
    expected.add_tool_result("fetch_page", {"url": PAGE_URL}, received["c1"])
    assert evidence.texts == expected.texts and SEARCH_RESULT_URL in evidence.texts and PAGE_URL in evidence.texts
    # Links a search result's text holds are shown with their line; a fetched page's own links are not.
    assert all(not u.startswith("https://example.com/acme/") or u in received["c0"] for u in evidence.texts)
    _answer_turn(env, eid, _open_stack_reply(("Lookwell BI", PAGE_URL)))
    assert EVIDENCE_KEY not in trajectory.info
    assert all(EVIDENCE_KEY not in json.dumps(m.to_dict(include_thinking=True)) for m in trajectory.messages)
    assert EVIDENCE_KEY not in eval_runner.serialize_trajectory(trajectory)["info"]


def test_only_a_rule_that_grades_evidence_keeps_it():
    env = _env()
    eid = _reset(env, {"count": 1}, "people_count")
    _tool_turn(env, eid, _call("web_search", SEARCH_ARGS))
    assert EVIDENCE_KEY not in env.get_trajectories([eid])[0].info


def test_a_shown_url_rule_is_graded_from_the_shown_urls():
    trajectory = _open_stack_episode(
        _env(), _open_stack_reply(("Lookwell BI", SEARCH_RESULT_URL)), rule="open_stack_grounded_prior"
    )
    assert trajectory.info["gtm_grade"]["score"] == 0.666667


def test_evidence_survives_an_answer_retry():
    env = _env(max_turns=2, answer_turn_tools=True, answer_retries=1)
    eid = _reset(env, OPEN_STACK_GOLD, "open_stack", grading_rule=NAMED_RULE)
    _tool_turn(env, eid, _call("fetch_page", {"url": PAGE_URL}))
    step = _tool_turn(env, eid, _call("web_search", SEARCH_ARGS, "c1"))
    assert not step.done
    step = _answer_turn(env, eid, _open_stack_reply(("Lookwell BI", PAGE_URL)))
    trajectory = env.get_trajectories([eid])[0]
    assert step.done and trajectory.info["answer_retries"] == 1
    assert trajectory.info["gtm_grade"]["score"] == 0.666667


def test_the_evidence_text_is_capped_per_episode():
    evidence = EpisodeEvidence(max_chars=10)
    evidence.add_tool_result("fetch_page", {"url": "https://a.example/x"}, json.dumps({"content": "Lookwell BI " * 3}))
    evidence.add_tool_result("fetch_page", {"url": "https://b.example/y"}, json.dumps({"content": "Chartly"}))
    assert evidence.chars == 10 and evidence.texts["https://b.example/y"] == [""]


def test_the_eval_runner_grades_from_the_evidence(monkeypatch):
    env = _env(max_turns=2)
    call = SimpleNamespace(id="c0", function=SimpleNamespace(name="web_search", arguments=json.dumps(SEARCH_ARGS)))
    replies = [
        chat_reply("", finish_reason="tool_calls", tool_calls=[call]),
        chat_reply(_open_stack_reply(("Lookwell BI", SEARCH_RESULT_URL))),
    ]
    calls = []

    async def fake_chat(client, **request):
        calls.append(request)
        return replies[len(calls) - 1]

    monkeypatch.setattr(eval_runner, "chat_completion", fake_chat)
    context = {"answer": json.dumps(OPEN_STACK_GOLD), "family": "open_stack", "grading_rule": NAMED_RULE}
    traj = asyncio.run(
        eval_runner.run_episode(env, "q", context, None, rollout=RolloutConfig(max_tokens=64), extra_body={})
    )
    assert traj.info["gtm_grade"]["score"] == 0.666667
    assert EVIDENCE_KEY not in traj.info


def test_the_rollout_actor_grades_from_the_evidence():
    cls = ray_actors.EnvironmentActor.__ray_metadata__.modified_class
    actor = cls.__new__(cls)
    actor.__init__(actor_id=0, env_type="gtm_research", env_config={"max_turns": 2, "snapshot_dir": str(SNAPSHOT_DIR)})
    call = {"id": "c0", "type": "function", "function": {"name": "web_search", "arguments": json.dumps(SEARCH_ARGS)}}
    answer = _open_stack_reply(("Lookwell BI", SEARCH_RESULT_URL))
    turns = [
        ray_actors.TurnGeneration(text="", tool_calls=[call], reasoning="", tokens=3, finish_reason="tool_calls"),
        ray_actors.TurnGeneration(text=answer, tool_calls=[], reasoning="", tokens=3, finish_reason="stop"),
    ]
    sent = []

    async def fake_generate(client, url, messages, cfg, reasoning_effort=None, uses_tools=True):
        sent.append(messages)
        return turns[len(sent) - 1]

    actor._http_client = None
    actor._generate = fake_generate
    context = {"answer": json.dumps(OPEN_STACK_GOLD), "family": "open_stack", "grading_rule": NAMED_RULE}
    result = asyncio.run(actor.run_episode("q", context, "http://x", RolloutConfig(max_tokens=64)))
    assert result.error is None and result.total_reward == pytest.approx(0.666667)
    assert EVIDENCE_KEY not in result.trajectory.info


def test_gold_with_its_evidence_scores_one_under_every_open_stack_rule():
    reply, texts = grading.gold_reply_with_evidence(OPEN_STACK_GOLD)
    for rule in ("open_stack_prior_if_wrong", "open_stack_grounded", "open_stack_grounded_prior", NAMED_RULE):
        assert grade(rule, reply, OPEN_STACK_GOLD, shown_urls=list(texts), shown_texts=texts).score == 1.0, rule


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
