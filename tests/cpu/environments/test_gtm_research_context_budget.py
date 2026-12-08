"""``gtm_research``'s context shaping: old tool results shortened to gtm_bench's stub in every prompt, each turn's
prompt rebuilt from the trajectory prefix as the trainer rebuilds it, and the token budget's wrap-up notice and early
answer turn. Tools replay ``tests/common/gtm_research_snapshot``; no test reaches the network."""

import importlib.util
import json

import pytest

from halo.environments.tasks.gtm_research import context_budget
from halo.environments.tasks.gtm_research.context_budget import (
    ELIDED_RESULT_PREFIX,
    budget_action,
    elide_tool_results,
    elided_result,
    message_chars,
)
from halo.environments.tasks.gtm_research.environment import (
    BUDGET_ANSWER_KEY,
    BUDGET_WRAP_UP_KEY,
    BUDGET_WRAP_UP_NOTICE,
    DROPPED_CALL_RESULT,
    FINAL_TURN_NOTICE,
    NOTICE_KEY,
    GtmResearchEnvironment,
)
from tests.common.repo import REPO_ROOT

SNAPSHOT_DIR = REPO_ROOT / "tests/common/gtm_research_snapshot"
SEARCH_ARGS = {"query": "acme foods uses lookwell bi", "max_results": 5}
GTM_BENCH_MODULE = REPO_ROOT.parent / "halo-gtm" / "gtm_bench" / "context_budget.py"

SEARCH = json.dumps(
    {
        "query": "acme funding 2026",
        "results": [{"title": f"Acme raises round {i}", "url": f"https://n.example/{i}"} for i in range(8)],
    }
)
PAGE = json.dumps(
    {"url": "https://acme.example/about", "title": "About Acme", "content": "Acme   makes\nwidgets. " + "x" * 5000}
    | {"next_offset": 3000}
)
BOARD = json.dumps({"company": "Acme", "matched_any": 12, "jobs": [{"title": "Data Engineer"}, {"title": "Analyst"}]})
STUB_CASES = [
    ("web_search", json.dumps({"query": "acme funding 2026"}), SEARCH, 200),
    ("fetch_page", {"url": "https://acme.example/about", "offset": 3000}, PAGE, 40),
    ("search_job_board", {"company": "Acme", "keyword": "data", "page": 2}, BOARD, 200),
    ("fetch_page", {"url": "https://x.example"}, json.dumps({"error": "HTTP 403"}), 200),
    ("web_search", {"query": "q"}, json.dumps({"results": [], NOTICE_KEY: "You have 2 research turns left."}), 200),
    ("web_search", "not json", "plain text\n…[truncated 9 chars]", 0),
]


def _env(**kwargs) -> GtmResearchEnvironment:
    kwargs.setdefault("snapshot_dir", str(SNAPSHOT_DIR))
    kwargs.setdefault("max_turns", 8)
    return GtmResearchEnvironment(**kwargs)


def _reset(env):
    ids, steps = env.reset(["Research question."], [{"answer": json.dumps({"count": 1}), "family": "people_count"}])
    return ids[0], steps[0]


def _search_turn(env, eid, n, **ctx):
    call = {
        "id": f"c{n}",
        "type": "function",
        "function": {"name": "web_search", "arguments": json.dumps(SEARCH_ARGS)},
    }
    turn = {"finish_reason": "stop", "tool_calls": [call], "reasoning": f"r{n}", **ctx}
    return env.step([eid], [f"note {n}"], [turn])[0]


def _tool_notices(trajectory):
    return {
        n: json.loads(m.content).get(NOTICE_KEY)
        for n, m in enumerate((m for m in trajectory.messages if m.role == "tool"), start=1)
        if NOTICE_KEY in json.loads(m.content)
    }


def test_stub_text():
    assert elided_result(*STUB_CASES[0]) == (
        f'{ELIDED_RESULT_PREFIX} web_search "acme funding 2026": 8 results. First lines: Acme raises round 0; Acme '
        "raises round 1; Acme raises round 2; Acme raises round 3; Acme raises round 4; Acme raises round 5; Acme "
        "raises round 6; Acme raises round 7"
    )
    assert elided_result(*STUB_CASES[1]) == (
        f"{ELIDED_RESULT_PREFIX} fetch_page https://acme.example/about (offset 3000): 5022 chars of page text, more "
        "from offset 3000. First lines: About Acme: Acme makes widgets. xxxxxxxx…"
    )
    assert elided_result(*STUB_CASES[2]) == (
        f'{ELIDED_RESULT_PREFIX} search_job_board company "Acme" keyword "data" page 2: 12 matched, 2 listed. '
        "First lines: Data Engineer; Analyst"
    )
    assert elided_result(*STUB_CASES[3]) == f"{ELIDED_RESULT_PREFIX} fetch_page https://x.example: error: HTTP 403."
    assert elided_result(*STUB_CASES[4]).endswith("0 results.\nnotice: You have 2 research turns left.")
    assert elided_result(*STUB_CASES[5]) == f'{ELIDED_RESULT_PREFIX} web_search "not json": 31 chars.'


@pytest.mark.skipif(not GTM_BENCH_MODULE.exists(), reason="no halo-gtm checkout beside this one")
def test_stub_and_budget_rule_match_gtm_bench():
    spec = importlib.util.spec_from_file_location("gtm_bench_context_budget", GTM_BENCH_MODULE)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    for case in STUB_CASES:
        assert harness.elided_result(*case) == elided_result(*case)
    for tokens in (0, 700, 751, 1000, 1001):
        for sent in (False, True):
            assert harness.budget_action(tokens, 1000, 0.75, sent) == budget_action(tokens, 1000, 0.75, sent)
    assert (harness.CHARS_PER_TOKEN, harness.ELIDED_RESULT_PREFIX) == (
        context_budget.CHARS_PER_TOKEN,
        context_budget.ELIDED_RESULT_PREFIX,
    )
    assert harness.DEFAULT_ELIDED_RESULT_CHARS == context_budget.DEFAULT_ELIDED_RESULT_CHARS


def test_old_results_become_stubs_in_the_prompt_and_stay_whole_in_the_trajectory():
    env = _env(keep_tool_results=1, keep_reasoning_across_turns=True)
    eid, step = _reset(env)
    for n in range(3):
        step = _search_turn(env, eid, n)
    tools = [m["content"] for m in step.observation if m["role"] == "tool"]
    assert [t.startswith(f'{ELIDED_RESULT_PREFIX} web_search "acme foods uses lookwell bi"') for t in tools] == [
        True,
        True,
        False,
    ]
    assert [m["content"] for m in step.observation if m.get("tool_calls")] == [f"r{n}\n\nnote {n}" for n in range(3)]
    trajectory = env.get_trajectories([eid])[0]
    assert not any(m.content.startswith(ELIDED_RESULT_PREFIX) for m in trajectory.messages)
    assert env.rewrites_history_in_view
    assert env.rollout_metrics(trajectory)["episode/elided_results"] == 1.0


def test_each_turns_prompt_is_the_view_of_the_prefix_before_it():
    """The trainer rebuilds turn ``t``'s row from ``observation_view(messages[:t])`` when the engine returned no prompt
    ids; that must be the prompt the turn was sampled under."""
    env = _env(keep_tool_results=2, max_turns=8)
    eid, step = _reset(env)
    sampled = []
    for n in range(5):
        sampled.append(step.observation)
        step = _search_turn(env, eid, n)
    sampled.append(step.observation)
    step = env.step([eid], ['{"count": 1}'], [{"finish_reason": "stop"}])[0]
    assert step.done
    messages = env.get_trajectories([eid])[0].messages
    turns = [i for i, m in enumerate(messages) if m.role == "assistant"]
    assert len(turns) == len(sampled) == 6
    for idx, observation in zip(turns, sampled, strict=True):
        assert [m.to_dict(include_thinking=True) for m in env.observation_view(messages[:idx])] == observation


def test_no_keep_leaves_the_view_alone():
    env = _env(answer_turn_tools=True)
    eid, _ = _reset(env)
    for n in range(3):
        step = _search_turn(env, eid, n)
    assert not any(m["content"].startswith(ELIDED_RESULT_PREFIX) for m in step.observation)
    assert not env.rewrites_history_in_view
    metrics = env.rollout_metrics(env.get_trajectories([eid])[0])
    assert (metrics["episode/elided_results"], metrics["episode/budget_wrap_up"]) == (0.0, 0.0)


def test_budget_wrap_up_then_an_early_answer_turn_by_the_engines_counts():
    env = _env(max_turns=12, wrap_up_turns=0, context_budget_tokens=100_000, answer_retries=0)
    eid, _ = _reset(env)
    for n, prompt_len in enumerate((80_000, 90_000, 110_000)):
        step = _search_turn(env, eid, n, prompt_token_ids=[0] * prompt_len)
        assert not step.done
    trajectory = env.get_trajectories([eid])[0]
    assert _tool_notices(trajectory) == {1: BUDGET_WRAP_UP_NOTICE, 3: FINAL_TURN_NOTICE}
    assert (trajectory.info[BUDGET_WRAP_UP_KEY], trajectory.info[BUDGET_ANSWER_KEY]) == (1, 3)
    assert not env.uses_tools_next_turn(trajectory)
    step = _search_turn(env, eid, 3)
    assert step.done and step.truncated and trajectory.num_turns == 4 < env.turn_limit
    assert [m for m in trajectory.messages if m.role == "tool"][-1].content == DROPPED_CALL_RESULT
    metrics = env.rollout_metrics(trajectory)
    assert (metrics["episode/budget_wrap_up"], metrics["episode/budget_forced_answer"]) == (1.0, 1.0)


def test_the_budgets_answer_turn_is_graded_and_retried_like_any_answer_turn():
    env = _env(max_turns=12, context_budget_tokens=1000, answer_retries=1)
    eid, _ = _reset(env)
    _search_turn(env, eid, 0, prompt_token_ids=[0] * 2000)
    trajectory = env.get_trajectories([eid])[0]
    assert trajectory.info[BUDGET_ANSWER_KEY] == 1 and BUDGET_WRAP_UP_KEY not in trajectory.info
    step = env.step([eid], [""], [{"finish_reason": "stop"}])[0]
    assert not step.done
    step = env.step([eid], ['{"count": 1}'], [{"finish_reason": "stop"}])[0]
    assert step.done and not step.truncated and trajectory.info["gtm_grade"]["score"] == 1.0


def test_an_empty_last_budget_answer_turn_ends_the_episode():
    env = _env(max_turns=12, context_budget_tokens=1000, answer_retries=0)
    eid, _ = _reset(env)
    _search_turn(env, eid, 0, prompt_token_ids=[0] * 2000)
    step = env.step([eid], [""], [{"finish_reason": "stop"}])[0]
    trajectory = env.get_trajectories([eid])[0]
    assert step.done and step.truncated and trajectory.messages[-1].role == "assistant"


def test_the_estimate_without_engine_counts_is_characters_over_3_5():
    env = _env(keep_tool_results=1)
    eid, _ = _reset(env)
    _search_turn(env, eid, 0)
    _search_turn(env, eid, 1)
    messages = env.get_trajectories([eid])[0].messages
    chars = sum(message_chars(m) for m in env.observation_view(messages))
    assert env.next_prompt_tokens(messages) == -(-chars * 2 // 7)
    shortened = elide_tool_results(messages, 1)
    assert sum(message_chars(m) for m in shortened) < sum(message_chars(m) for m in messages)


def test_no_budget_and_the_turn_notices_stay():
    env = _env(max_turns=8, wrap_up_turns=2)
    eid, _ = _reset(env)
    for n in range(7):
        _search_turn(env, eid, n, prompt_token_ids=[0] * 200_000)
    trajectory = env.get_trajectories([eid])[0]
    assert set(_tool_notices(trajectory)) == {5, 7} and BUDGET_ANSWER_KEY not in trajectory.info


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"keep_tool_results": -1}, "keep_tool_results"),
        ({"elided_result_chars": -1}, "elided_result_chars"),
        ({"context_budget_tokens": -1}, "context_budget_tokens"),
        ({"budget_wrap_up_frac": 0.0}, "budget_wrap_up_frac"),
        ({"budget_wrap_up_frac": 1.5}, "budget_wrap_up_frac"),
        ({"context_budget_tokens": 16000, "final_answer_turn": False}, "final_answer_turn"),
    ],
)
def test_bad_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _env(**kwargs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
