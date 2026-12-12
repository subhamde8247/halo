"""clean_replayed_reasoning: with harmony parsing off, the reasoning parser leaves "analysis" at the front of a turn's
reasoning and "assistant", "assistantanalysis" or "assistantcommentary" at its end. On, the copy later prompts replay
loses one of each; the turn's own reasoning, as the trajectory saves it, and its grade stay as parsed. The search call
and its recorded result are the shared test snapshot's."""

import itertools
import json

import pytest
import yaml

from halo.environments.episodes.messages import Message
from halo.environments.tasks.gtm_research.environment import GtmResearchEnvironment, strip_reasoning_channel_names
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
EXAMPLES = REPO_ROOT / "examples/grpo/environmental"
SEARCH_ARGS = {"query": "acme foods uses lookwell bi", "max_results": 5}
# Reasoning as the parser returned it on two tool-calling turns, and what the next prompts should replay.
PARSED = ["analysisWe confirm the vendor. Search more.assistantanalysis", "analysisNow fetch the page.assistant"]
CLEANED = ["We confirm the vendor. Search more.", "Now fetch the page."]


def _env(**kwargs) -> GtmResearchEnvironment:
    return GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=4, keep_reasoning_across_turns=True, **kwargs)


def _two_tool_turns(env):
    ids, _ = env.reset(
        ["Research question. Reply with JSON only."],
        [{"answer": json.dumps({"count": 1}), "family": "people_count", "task_id": "T-1"}],
    )
    step = None
    for n, reasoning in enumerate(PARSED):
        call = {
            "id": f"c{n}",
            "type": "function",
            "function": {"name": "web_search", "arguments": json.dumps(SEARCH_ARGS)},
        }
        step = env.step(ids, [""], [{"finish_reason": "stop", "tool_calls": [call], "reasoning": reasoning}])[0]
    return ids[0], step


def _replayed(step) -> list[str]:
    return [m["content"] for m in step.observation if m.get("tool_calls")]


@pytest.mark.parametrize(
    ("parsed", "cleaned"),
    [
        ("analysisWe confirm X. Search more.assistantanalysis", "We confirm X. Search more."),
        ("analysisWe confirm X.assistant", "We confirm X."),
        ("analysisWe confirm X.assistantcommentary", "We confirm X."),
        ("analysis**Plan**: search.assistant  ", "**Plan**: search."),
        ("analysisWe confirm X.", "We confirm X."),
        ("We confirm X.assistantanalysis", "We confirm X."),
    ],
)
def test_the_parser_leftovers_are_cut(parsed, cleaned):
    assert strip_reasoning_channel_names(parsed) == cleaned


@pytest.mark.parametrize(
    "text",
    [
        "analysis of the funding pages shows two rounds.",  # the word, followed by a space
        "Analysis first.",  # another case
        "I will ask the assistant",  # the word at the end after a space is reasoning, not a header
        "The assistantanalysis appears mid-text, not at the end.",
        "analysis",
        "",
    ],
)
def test_real_words_are_left_alone(text):
    assert strip_reasoning_channel_names(text) == text


def test_only_one_of_each_is_cut_and_a_doubled_marker_is_left_whole():
    assert strip_reasoning_channel_names("analysisanalysisX") == "analysisanalysisX"
    assert strip_reasoning_channel_names("X.assistantassistant") == "X.assistantassistant"
    assert strip_reasoning_channel_names("Ask my assistantassistant") == "Ask my assistant"


def test_a_second_pass_changes_nothing():
    pieces = ["analysis", "assistant", "assistantanalysis", "assistantcommentary", " ", "We", ".", "X y"]
    for n in range(1, 5):
        for parts in itertools.product(pieces, repeat=n):
            text = "".join(parts)
            once = strip_reasoning_channel_names(text)
            assert strip_reasoning_channel_names(once) == once, text


def test_on_later_prompts_replay_the_cleaned_text_and_the_trajectory_keeps_the_parsed_one():
    env = _env(clean_replayed_reasoning=True)
    _, step = _two_tool_turns(env)
    assert _replayed(step) == CLEANED
    saved = [m.thinking for m in step.trajectory.messages if m.role == "assistant"]
    assert saved == PARSED
    assert env.rewrites_history_in_view


def test_off_later_prompts_replay_the_parsed_text():
    env = _env()
    assert env.clean_replayed_reasoning is False
    _, step = _two_tool_turns(env)
    assert _replayed(step) == PARSED


def test_the_grade_is_the_same_on_and_off():
    rewards = []
    for setting in (False, True):
        env = _env(clean_replayed_reasoning=setting)
        eid, _ = _two_tool_turns(env)
        step = env.step([eid], ['{"count": 1, "url": "https://acme-foods.example"}'], [{"finish_reason": "stop"}])[0]
        assert step.done
        rewards.append(step.trajectory.total_reward)
    assert rewards[0] == rewards[1]


def test_reasoning_that_is_only_markers_replays_nothing():
    env = _env(clean_replayed_reasoning=True)
    call = {"id": "c0", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
    turn = Message.assistant("", thinking="analysisassistant", tool_calls=[call])
    (kept,) = env.observation_view([turn])
    assert kept.content == "" and kept.thinking is None
    assert turn.thinking == "analysisassistant"


def test_it_needs_replayed_reasoning():
    with pytest.raises(ValueError, match="clean_replayed_reasoning"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, clean_replayed_reasoning=True)
    with pytest.raises(ValueError, match="clean_replayed_reasoning"):
        _env(clean_replayed_reasoning="yes")


# The mixed recipe sets it, as the shipped stage 2 ran, and so do the discovery recipes; any other recipe leaves it to
# the launch.
SETS_IT = {
    "gptoss-20b-gtm-research-lora-ep1-mixed-onebox.yaml",
    "gptoss-20b-gtm-research-lora-ep1-discovery-onebox.yaml",
    "gptoss-20b-gtm-research-lora-ep1-discovery2-onebox.yaml",
    "gptoss-20b-gtm-research-lora-ep1-discovery-eval-onebox.yaml",
}


@pytest.mark.parametrize("recipe", sorted(EXAMPLES.rglob("*.yaml")), ids=lambda p: p.name)
def test_only_the_mixed_and_discovery_recipes_set_it(recipe):
    kwargs = (yaml.safe_load(recipe.read_text(encoding="utf-8")) or {}).get("environment_kwargs") or {}
    assert ("clean_replayed_reasoning" in kwargs) == (recipe.name in SETS_IT)
    if recipe.name in SETS_IT:
        assert kwargs["clean_replayed_reasoning"] is True and kwargs["keep_reasoning_across_turns"] is True
