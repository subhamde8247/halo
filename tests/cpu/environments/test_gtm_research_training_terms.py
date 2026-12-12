"""The training-only reward terms: discovery_weight blends the share of gold items the episode's fetched pages name
into the reward, padding_penalty (per rule with padding_penalty_by_rule) charges listed items the evidence grade counts
as unbacked extras, repeat_penalty charges a tool call identical to an earlier one whose good result the model still saw
whole, and refetch_penalty charges a fetch of a page already fetched that finds no new gold item. All default to off,
where the reward and its components are what they were before the terms existed. Companies, URLs and pages are made
up."""

import json

import pytest
import yaml

from halo.environments.episodes.messages import Message
from halo.environments.tasks.gtm_research.call_history import episode_calls, refetched_calls, repeated_calls
from halo.environments.tasks.gtm_research.environment import (
    DISCOVERY_COMPONENT,
    DROPPED_CALL_RESULT,
    EVIDENCE_KEY,
    GRADE_KEY,
    PADDING_PENALTY_COMPONENT,
    REFETCH_PENALTY_COMPONENT,
    REPEAT_PENALTY_COMPONENT,
    GtmResearchEnvironment,
)
from halo.environments.tasks.gtm_research.grading import EpisodeEvidence, discovered_gold, discovery_share, grade
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
DISCOVERY = f"reward/{DISCOVERY_COMPONENT}"
PADDING = f"reward/{PADDING_PENALTY_COMPONENT}"
REPEAT = f"reward/{REPEAT_PENALTY_COMPONENT}"
REFETCH = f"reward/{REFETCH_PENALTY_COMPONENT}"
NEW_KEYS = ("discovery", "padded_items", "repeats", "refetches")
SETTINGS = {"evidence_credit": "on", "amount_near_company": ["funding_screen"]}
OFF = {
    "discovery_weight": 0.0,
    "padding_penalty": 0.0,
    "padding_penalty_cap": 0.2,
    "padding_penalty_by_rule": {},
    "repeat_penalty": 0.0,
    "repeat_penalty_cap": 0.1,
    "refetch_penalty": 0.0,
    "refetch_penalty_cap": 0.0,
}

PROMPT = "Which German companies announced a Series B round of at least $10 million in May 2026?"
GOLD = {
    "rounds": [
        {"name": "Alder Robotics", "aliases": [], "amount_usd": 32_000_000},
        {"name": "Birch Analytics", "aliases": [], "amount_usd": 18_000_000},
    ]
}
# Page text past call_history's EMPTY_PAGE_CHARS, so a fetch of it reads as a page and not an empty result.
FILLER = " The roundup lists the month's German venture deals." * 6
ROUNDUP_URL = "https://news.example/may"
ROUNDUP = "Alder Robotics raised $32 million in a Series B. Birch Analytics raised $18 million." + FILLER
ALDER_ONLY = {"companies": [{"name": "Alder Robotics", "amount_usd": 32e6}]}
PADDED = {
    "companies": [
        {"name": "Cedar Labs", "amount_usd": 20e6},
        {"name": "Elm AI", "amount_usd": 25e6},
        {"name": "Fir Systems", "amount_usd": 30e6},
    ]
}


def page(text, url=ROUNDUP_URL, **extra):
    return json.dumps({"url": url, "content": text, **extra})


def search(snippet, url=ROUNDUP_URL):
    return json.dumps({"results": [{"title": "May deals", "url": url, "snippet": snippet}]})


ERROR = json.dumps({"error": "fetch failed"})


def turn(*calls):
    """One assistant turn: each call as (tool, arguments, result)."""
    return list(calls)


def transcript(turns, start=0):
    """Messages for ``turns``: each turn's assistant message with its calls, then one tool message per result."""
    messages = []
    n = start
    for calls in turns:
        raw = []
        results = []
        for name, args, content in calls:
            raw.append({"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
            results.append(Message.tool(content, f"c{n}", name))
            n += 1
        messages.append(Message.assistant("", tool_calls=raw))
        messages += results
    return messages


def env(**kw):
    return GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=40, **SETTINGS, **kw)


def episode(environment, reply, turns, gold=GOLD, rule="funding_screen", prompt=PROMPT):
    """One episode whose research turns made ``turns``' calls, then answered ``reply``."""
    row = {"answer": json.dumps(gold), "family": rule, "grading_rule": rule, "task_id": "T-1"}
    ids, _ = environment.reset([prompt], [row])
    trajectory = environment.get_trajectories(ids)[0]
    evidence = EpisodeEvidence()
    for message in transcript(turns):
        trajectory.add_message(message)
    for calls in turns:
        for name, args, content in calls:
            evidence.add_tool_result(name, args, content)
    trajectory.info[EVIDENCE_KEY] = evidence
    environment.step(ids, [json.dumps(reply)], [{"finish_reason": "stop"}])
    return environment.get_trajectories(ids)[0]


def plain_score(reply, turns, gold=GOLD, rule="funding_screen", prompt=PROMPT):
    evidence = EpisodeEvidence()
    for calls in turns:
        for name, args, content in calls:
            evidence.add_tool_result(name, args, content)
    return grade(rule, reply, gold, evidence=evidence, prompt=prompt, **SETTINGS).score


FETCH_ROUNDUP = ("fetch_page", {"url": ROUNDUP_URL}, page(ROUNDUP))
SEARCH_ROUNDUP = ("web_search", {"query": "German Series B May 2026"}, search(ROUNDUP))
# A research path with a discovery page, a repeat of it and a padded reply's worth of searches.
BUSY = [turn(FETCH_ROUNDUP), turn(SEARCH_ROUNDUP), turn(FETCH_ROUNDUP)]


@pytest.mark.parametrize("reply", [ALDER_ONLY, PADDED, {"companies": []}])
def test_defaults_leave_the_reward_and_its_components_unchanged(reply):
    default = episode(env(), reply, BUSY)
    zeros = episode(env(**OFF), reply, BUSY)
    assert default.total_reward == pytest.approx(plain_score(reply, BUSY))
    assert zeros.total_reward == default.total_reward
    assert zeros.info["reward_components"] == default.info["reward_components"]
    for trajectory in (default, zeros):
        assert not set(NEW_KEYS) & set(trajectory.info[GRADE_KEY])
        assert {DISCOVERY, PADDING, REPEAT, REFETCH}.isdisjoint(trajectory.info["reward_components"])
    metrics = env().rollout_metrics(default)
    assert not {"episode/discovery_share", "episode/padded_items", "episode/repeat_calls",
                "episode/refetch_calls"} & set(metrics)  # fmt: skip


def test_discovery_blends_the_share_into_the_reward():
    environment = env(discovery_weight=0.4)
    trajectory = episode(environment, ALDER_ONLY, [turn(FETCH_ROUNDUP)])
    score = plain_score(ALDER_ONLY, [turn(FETCH_ROUNDUP)])
    assert 0 < score < 1 and trajectory.info[GRADE_KEY]["discovery"] == 1.0
    assert trajectory.info["reward_components"][DISCOVERY] == pytest.approx(0.4 * (1.0 - score))
    assert trajectory.total_reward == pytest.approx(0.6 * score + 0.4 * 1.0)
    metrics = environment.rollout_metrics(trajectory)
    assert metrics["episode/discovery_share"] == 1.0 and metrics["outcome/score"] == score
    assert metrics["reward/objective"] == pytest.approx(score)


def test_discovery_can_lower_a_reward_whose_score_passes_the_share():
    # The reply lists a round no fetched page named: score > share, so the blend pulls the reward down.
    turns = [turn(("fetch_page", {"url": ROUNDUP_URL}, page("Alder Robotics raised $32 million." + FILLER)))]
    trajectory = episode(env(discovery_weight=0.5), {"companies": GOLD["rounds"]}, turns)
    score = plain_score({"companies": GOLD["rounds"]}, turns)
    assert trajectory.info[GRADE_KEY]["discovery"] == 0.5
    assert trajectory.total_reward == pytest.approx(0.5 * score + 0.5 * 0.5)


def test_discovery_ignores_search_snippets():
    snippet_only = episode(env(discovery_weight=0.5), ALDER_ONLY, [turn(SEARCH_ROUNDUP)])
    assert snippet_only.info[GRADE_KEY]["discovery"] == 0.0
    assert discovery_share("funding_screen", GOLD, [(ROUNDUP_URL, search(ROUNDUP))]) == 0.0
    assert discovery_share("funding_screen", GOLD, [(ROUNDUP_URL, page(ROUNDUP))]) == 1.0


def test_discovery_reads_the_whole_result_not_the_prompt_stub():
    # 20 later results push the page out of the last 16, where the prompt shows it as a stub; the share still counts it.
    later = [turn(("web_search", {"query": f"query {i}"}, search("nothing here"))) for i in range(20)]
    trajectory = episode(
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=40, keep_tool_results=16, discovery_weight=0.5,
                               **SETTINGS),
        ALDER_ONLY,
        [turn(FETCH_ROUNDUP), *later],
    )  # fmt: skip
    assert trajectory.info[GRADE_KEY]["discovery"] == 1.0


def test_discovery_is_paid_only_on_its_families_and_a_parsed_reply():
    team_gold = {"company": "Juniper Labs", "tech": "Snowflake", "yes": [{"name": "Payments Risk"}], "grey": []}
    team = episode(env(discovery_weight=0.5), {"teams": []}, [turn(FETCH_ROUNDUP)], team_gold, "team_tech_norm",
                   "Which teams inside Juniper Labs use Snowflake?")  # fmt: skip
    assert "discovery" not in team.info[GRADE_KEY] and DISCOVERY not in team.info["reward_components"]
    environment = env(discovery_weight=0.5)
    row = {"answer": json.dumps(GOLD), "family": "funding_screen", "task_id": "T-1"}
    ids, _ = environment.reset([PROMPT], [row])
    for message in transcript([turn(FETCH_ROUNDUP)]):
        environment.get_trajectories(ids)[0].add_message(message)
    environment.step(ids, ["I could not finish."], [{"finish_reason": "stop"}])
    unparsed = environment.get_trajectories(ids)[0]
    assert unparsed.total_reward == 0.0 and "discovery" not in unparsed.info[GRADE_KEY]


@pytest.mark.parametrize(
    "text",
    [
        "Alder Robotics and Birch Analytics opened offices in Berlin." + FILLER,
        "Alder Robotics opened an office. " + "x" * 200 + " Cedar Labs raised $32 million." + FILLER,
    ],
)
def test_a_funding_round_counts_only_with_its_amount_near_the_name(text):
    assert discovery_share("funding_screen", GOLD, [(ROUNDUP_URL, page(text))]) == 0.0


MNA_PROMPT = "I'm looking at M&A activity at Acme Holdings (acmeholdings.com). Which acquisitions did they announce?"
MNA_GOLD = {"targets": [{"name": "DyFlex Solutions", "aliases": [], "domain": "dyflex.com.au"}, {"name": "Numo"}]}
STACK_PROMPT = "Account research on Vexa Bank (vexabank.com). Which ETL tools does it run?"
STACK_GOLD = {"yes": [{"name": "Informatica", "aliases": ["IICS"]}, {"name": "Ab Initio"}], "grey": []}


def share(rule, gold, prompt, *pages):
    return discovery_share(rule, gold, [(f"https://site.example/{i}", page(t)) for i, t in enumerate(pages)], prompt)


def test_mna_counts_a_target_on_a_page_that_names_the_acquirer():
    # By the target's domain, with the acquirer by name or by its domain.
    assert share("mna_screen", MNA_GOLD, MNA_PROMPT, "Acme Holdings agreed to buy dyflex.com.au.") == 0.5
    assert share("mna_screen", MNA_GOLD, MNA_PROMPT, "acmeholdings.com buys DyFlex Solutions and Numo.") == 1.0
    # A generic page that names the target but not the acquirer pays nothing, nor does a search snippet.
    assert share("mna_screen", MNA_GOLD, MNA_PROMPT, "DyFlex Solutions and Numo top the list of 2026 deals.") == 0.0
    assert share("mna_screen", MNA_GOLD, MNA_PROMPT, "Acme Holdings had a quiet year.", "Numo was sold.") == 0.0
    snippet = [("https://site.example/s", search("Acme Holdings agreed to buy DyFlex Solutions."))]
    assert discovery_share("mna_screen", MNA_GOLD, snippet, MNA_PROMPT) == 0.0


def test_open_stack_counts_a_product_on_a_page_that_names_the_company():
    assert share("open_stack_grounded_named_prior", STACK_GOLD, STACK_PROMPT, "Vexa Bank runs IICS pipelines.") == 0.5
    # A vendor list naming every ETL product, without the company, pays nothing.
    generic = "The top ETL tools of 2026: Informatica, Ab Initio, Talend, Fivetran, dbt and Airbyte."
    assert share("open_stack_grounded_named_prior", STACK_GOLD, STACK_PROMPT, generic) == 0.0
    # An integration page names both and still does not count, as it backs nothing under evidence_credit.
    integration = [("https://informatica.example/integrations/vexa", page("Vexa Bank on Informatica."))]
    assert discovery_share("open_stack", STACK_GOLD, integration, STACK_PROMPT) == 0.0


def test_discovery_needs_gold_items_a_known_rule_and_a_prompt_company():
    assert share("open_stack", {"yes": []}, STACK_PROMPT, "anything") is None
    assert share("open_stack", STACK_GOLD, "Which ETL tools?", "Vexa Bank runs IICS.") is None
    with pytest.raises(ValueError, match="measures only"):
        discovery_share("team_tech", {"yes": []}, [])


def test_a_generic_mna_page_pays_no_discovery_in_the_reward():
    generic = ("fetch_page", {"url": ROUNDUP_URL}, page("DyFlex Solutions and Numo top the 2026 deal list." + FILLER))
    named = ("fetch_page", {"url": ROUNDUP_URL}, page("Acme Holdings bought DyFlex Solutions and Numo." + FILLER))
    reply = {"targets": []}
    for fetch, found in ((generic, 0.0), (named, 1.0)):
        trajectory = episode(env(discovery_weight=0.5), reply, [turn(fetch)], MNA_GOLD, "mna_screen", MNA_PROMPT)
        assert trajectory.info[GRADE_KEY]["discovery"] == found
        assert trajectory.total_reward == pytest.approx(0.5 * found)


def test_padding_bites_at_zero_answer_score():
    # No gold round listed: the score is 0, and the three unbacked extras are free under the plain grade.
    environment = env(discovery_weight=0.5, padding_penalty=0.05)
    trajectory = episode(environment, PADDED, [turn(FETCH_ROUNDUP)])
    assert trajectory.info[GRADE_KEY]["score"] == 0.0 and trajectory.info[GRADE_KEY]["padded_items"] == 3
    assert trajectory.info["reward_components"][PADDING] == pytest.approx(-0.15)
    assert trajectory.total_reward == pytest.approx(0.5 - 0.15)
    assert environment.rollout_metrics(trajectory)["episode/padded_items"] == 3.0
    # The same reply without padding pays the whole discovery term.
    clean = episode(environment, {"companies": []}, [turn(FETCH_ROUNDUP)])
    assert clean.total_reward == pytest.approx(0.5) and clean.info[GRADE_KEY]["padded_items"] == 0


def test_padding_is_capped_and_never_takes_the_reward_below_zero():
    capped = episode(env(discovery_weight=0.5, padding_penalty=0.1, padding_penalty_cap=0.2), PADDED,
                     [turn(FETCH_ROUNDUP)])  # fmt: skip
    assert capped.info["reward_components"][PADDING] == pytest.approx(-0.2)
    assert capped.total_reward == pytest.approx(0.3)
    floored = episode(env(padding_penalty=0.1), PADDED, [turn(FETCH_ROUNDUP)])
    assert floored.info[GRADE_KEY]["padded_items"] == 3
    assert floored.info["reward_components"][PADDING] == 0.0 and floored.total_reward == 0.0


def test_padding_skips_rules_it_is_not_set_for():
    trajectory = episode(env(discovery_weight=0.5, padding_penalty=0.05, padding_penalty_rules=["mna_screen"]),
                         PADDED, [turn(FETCH_ROUNDUP)])  # fmt: skip
    assert "padded_items" not in trajectory.info[GRADE_KEY] and trajectory.total_reward == pytest.approx(0.5)


def test_repeat_penalty_arithmetic_cap_and_floor():
    one = episode(env(repeat_penalty=0.03), ALDER_ONLY, BUSY)
    score = plain_score(ALDER_ONLY, BUSY)
    assert one.info[GRADE_KEY]["repeats"] == 1
    assert one.info["reward_components"][REPEAT] == pytest.approx(-0.03)
    assert one.total_reward == pytest.approx(score - 0.03)
    assert env().rollout_metrics(one)["episode/repeat_calls"] == 1.0
    many = [turn(FETCH_ROUNDUP)] * 6
    capped = episode(env(repeat_penalty=0.05, repeat_penalty_cap=0.1), ALDER_ONLY, many)
    assert capped.info[GRADE_KEY]["repeats"] == 5 and capped.total_reward == pytest.approx(score - 0.1)
    floored = episode(env(repeat_penalty=0.05), {"companies": []}, many)
    assert floored.info[GRADE_KEY]["repeats"] == 5 and floored.total_reward == 0.0


def repeats(turns, keep=16, not_run=()):
    messages = transcript(turns)
    return len(repeated_calls(messages, episode_calls(messages, not_run), keep))


def other(i):
    return turn(("web_search", {"query": f"filler {i}"}, search("nothing")))


def test_a_visible_repeat_counts_for_every_tool():
    board = json.dumps(
        {"company": "Acme", "matched": 4, "jobs": [{"title": "Engineer", "url": "https://x.example/1"}]}
    )
    assert repeats([turn(FETCH_ROUNDUP), turn(FETCH_ROUNDUP)]) == 1
    # A page that has more from an offset still repeats when asked again at the same offset.
    more = ("fetch_page", {"url": ROUNDUP_URL}, page(ROUNDUP, next_offset=6000))
    assert repeats([turn(more), turn(more)]) == 1
    # Queries match lowercased with punctuation dropped; max_results is not compared.
    first = ("web_search", {"query": "Alder Robotics funding"}, search("Alder"))
    again = ("web_search", {"query": "alder robotics, funding?", "max_results": 10}, search("Alder"))
    assert repeats([turn(first), turn(again)]) == 1
    jobs = ("search_job_board", {"company": "Acme", "keyword": "Snowflake"}, board)
    assert repeats([turn(jobs), turn(jobs)]) == 1
    # The host's www. and a trailing slash do not tell two pages apart.
    www = ("fetch_page", {"url": "https://www.news.example/may/"}, page(ROUNDUP))
    assert repeats([turn(FETCH_ROUNDUP), turn(www)]) == 1


def test_a_repeat_after_the_result_became_a_stub_does_not_count():
    turns = [turn(FETCH_ROUNDUP), other(1), other(2), turn(FETCH_ROUNDUP)]
    assert repeats(turns, keep=2) == 0
    assert repeats(turns, keep=3) == 1
    assert repeats(turns, keep=None) == 1


@pytest.mark.parametrize(
    "earlier",
    [
        ("fetch_page", {"url": ROUNDUP_URL}, ERROR),
        ("fetch_page", {"url": ROUNDUP_URL}, page("Short.")),
        ("fetch_page", {"url": ROUNDUP_URL}, json.dumps({"error": "timed out", "error_class": "timeout"})),
    ],
)
def test_a_repeat_after_an_error_or_empty_result_does_not_count(earlier):
    assert repeats([turn(earlier), turn(FETCH_ROUNDUP)]) == 0


def test_another_offset_or_page_does_not_count():
    later = ("fetch_page", {"url": ROUNDUP_URL, "offset": 6000}, page(ROUNDUP))
    assert repeats([turn(FETCH_ROUNDUP), turn(later)]) == 0
    board = json.dumps(
        {"company": "Acme", "matched": 30, "jobs": [{"title": "Engineer", "url": "https://x.example/1"}]}
    )
    page_one = ("search_job_board", {"company": "Acme", "keyword": "data"}, board)
    page_two = ("search_job_board", {"company": "Acme", "keyword": "data", "page": 2}, board)
    assert repeats([turn(page_one), turn(page_two)]) == 0


def test_the_same_path_with_another_query_string_does_not_count():
    first = ("fetch_page", {"url": "https://boards.example/jobs?gh_jid=1"}, page(ROUNDUP))
    second = ("fetch_page", {"url": "https://boards.example/jobs?gh_jid=2"}, page(ROUNDUP))
    assert repeats([turn(first), turn(second)]) == 0
    assert repeats([turn(first), turn(first)]) == 1


def test_calls_in_the_same_turn_and_calls_that_never_ran_do_not_count():
    assert repeats([turn(FETCH_ROUNDUP, FETCH_ROUNDUP)]) == 0
    dropped = ("fetch_page", {"url": ROUNDUP_URL}, DROPPED_CALL_RESULT)
    assert repeats([turn(FETCH_ROUNDUP), turn(dropped)], not_run=(DROPPED_CALL_RESULT,)) == 0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"discovery_weight": 1.5}, "discovery_weight"),
        ({"padding_penalty": -0.1}, "padding_penalty"),
        ({"repeat_penalty_cap": 2.0}, "repeat_penalty_cap"),
        ({"padding_penalty_rules": ["hiring_rank_tied"]}, "padding_penalty_rules takes only"),
        ({"padding_penalty_rules": "funding_screen"}, "a list of rules"),
        ({"padding_penalty_by_rule": {"hiring_rank_tied": 0.05}}, "padding_penalty_by_rule takes only"),
        ({"padding_penalty_by_rule": ["open_stack"]}, "must map rules to penalties"),
        ({"padding_penalty_by_rule": {"open_stack": -0.05}}, "finite number >= 0"),
        ({"padding_penalty_by_rule": {"open_stack": float("inf")}}, "finite number >= 0"),
        (
            {"padding_penalty_by_rule": {"team_tech": 0.05}, "padding_penalty_rules": ["open_stack"]},
            "padding_penalty_rules leaves out",
        ),
        ({"refetch_penalty": -0.01, "refetch_penalty_cap": 0.1}, "refetch_penalty"),
        ({"refetch_penalty": 0.02, "refetch_penalty_cap": 1.5}, "refetch_penalty_cap"),
        ({"refetch_penalty": 0.02}, "refetch_penalty_cap 0"),
    ],
)
def test_bad_settings_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        env(**kwargs)


def test_padding_needs_evidence_credit():
    with pytest.raises(ValueError, match="needs evidence_credit: on"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, padding_penalty=0.05)
    with pytest.raises(ValueError, match="needs evidence_credit: on"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, padding_penalty_by_rule={"open_stack": 0.05})
    assert (
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, discovery_weight=0.3, repeat_penalty=0.02).repeat_penalty == 0.02
    )


STACK_EXTRAS = {"technologies": [{"name": "Talend"}, {"name": "Fivetran"}]}
STACK_PAGE_URL = "https://news.example/vexa-etl"
FETCH_STACK = ("fetch_page", {"url": STACK_PAGE_URL}, page("Vexa Bank runs IICS pipelines." + FILLER, STACK_PAGE_URL))


def test_padding_penalty_by_rule_overrides_the_flat_penalty_for_its_rules():
    environment = env(discovery_weight=0.5, padding_penalty=0.02, padding_penalty_by_rule={"open_stack": 0.05})
    stack = episode(environment, STACK_EXTRAS, [turn(FETCH_STACK)], STACK_GOLD, "open_stack", STACK_PROMPT)
    # Two unbacked extras at 0.05 on open_stack, after a discovery share of 0.5 at score 0.
    assert stack.info[GRADE_KEY]["score"] == 0.0 and stack.info[GRADE_KEY]["padded_items"] == 2
    assert stack.info["reward_components"][PADDING] == pytest.approx(-0.10)
    assert stack.total_reward == pytest.approx(0.25 - 0.10)
    # funding_screen keeps the flat 0.02 for each of its three unbacked extras.
    funding = episode(environment, PADDED, [turn(FETCH_ROUNDUP)])
    assert funding.info["reward_components"][PADDING] == pytest.approx(-0.06)


def test_padding_penalty_by_rule_alone_charges_only_its_rules():
    environment = env(discovery_weight=0.5, padding_penalty_by_rule={"open_stack": 0.05})
    stack = episode(environment, STACK_EXTRAS, [turn(FETCH_STACK)], STACK_GOLD, "open_stack", STACK_PROMPT)
    assert stack.info["reward_components"][PADDING] == pytest.approx(-0.10)
    funding = episode(environment, PADDED, [turn(FETCH_ROUNDUP)])
    assert "padded_items" not in funding.info[GRADE_KEY] and PADDING not in funding.info["reward_components"]
    # The cap applies to the per-rule penalty as to the flat one.
    capped = env(discovery_weight=0.5, padding_penalty_by_rule={"open_stack": 0.2}, padding_penalty_cap=0.15)
    stack = episode(capped, STACK_EXTRAS, [turn(FETCH_STACK)], STACK_GOLD, "open_stack", STACK_PROMPT)
    assert stack.info["reward_components"][PADDING] == pytest.approx(-0.15)


def refetches(turns, page_gold=None):
    calls = episode_calls(transcript(turns))
    fetches = sum(c.name == "fetch_page" for c in calls)
    return len(refetched_calls(calls, page_gold if page_gold is not None else [frozenset()] * fetches))


def test_a_refetch_is_the_same_page_offset_and_query_after_a_good_result():
    assert refetches([turn(FETCH_ROUNDUP), turn(FETCH_ROUNDUP)]) == 1
    # Far apart, after the first result became a stub, it still counts.
    assert refetches([turn(FETCH_ROUNDUP), other(1), other(2), other(3), turn(FETCH_ROUNDUP)]) == 1
    # Twice in one turn counts too.
    assert refetches([turn(FETCH_ROUNDUP, FETCH_ROUNDUP)]) == 1
    www = ("fetch_page", {"url": "https://www.news.example/may/"}, page(ROUNDUP))
    assert refetches([turn(FETCH_ROUNDUP), turn(www)]) == 1


def test_another_offset_or_query_string_is_not_a_refetch():
    later = ("fetch_page", {"url": ROUNDUP_URL, "offset": 6000}, page(ROUNDUP))
    assert refetches([turn(FETCH_ROUNDUP), turn(later)]) == 0
    assert refetches([turn(FETCH_ROUNDUP), turn(later), turn(later)]) == 1
    first = ("fetch_page", {"url": "https://boards.example/jobs?gh_jid=1"}, page(ROUNDUP))
    second = ("fetch_page", {"url": "https://boards.example/jobs?gh_jid=2"}, page(ROUNDUP))
    assert refetches([turn(first), turn(second)]) == 0


@pytest.mark.parametrize(
    "earlier",
    [
        ("fetch_page", {"url": ROUNDUP_URL}, ERROR),
        ("fetch_page", {"url": ROUNDUP_URL}, page("Short.")),
        ("fetch_page", {"url": ROUNDUP_URL}, json.dumps({"error": "timed out", "error_class": "timeout"})),
    ],
)
def test_a_fetch_after_an_error_or_empty_result_is_not_a_refetch(earlier):
    assert refetches([turn(earlier), turn(FETCH_ROUNDUP)]) == 0
    assert refetches([turn(earlier), turn(earlier)]) == 0


def test_a_refetch_that_finds_a_new_gold_item_is_not_charged():
    # The same URL's first result named only Alder; the second names Birch as well.
    alder = ("fetch_page", {"url": ROUNDUP_URL}, page("Alder Robotics raised $32 million." + FILLER))
    turns = [turn(alder), turn(FETCH_ROUNDUP)]
    gold = discovered_gold("funding_screen", GOLD, [(ROUNDUP_URL, alder[2]), (ROUNDUP_URL, FETCH_ROUNDUP[2])])
    assert gold == [frozenset({0}), frozenset({0, 1})]
    assert refetches(turns, gold) == 0
    # Asked again once more, it finds nothing new.
    assert refetches([*turns, turn(FETCH_ROUNDUP)], [*gold, frozenset({0, 1})]) == 1
    with pytest.raises(ValueError, match="2 fetch_page calls"):
        refetches(turns, [frozenset()])


def test_discovered_gold_is_per_page_and_its_union_is_the_share():
    pages = [(f"https://site.example/{i}", page(t)) for i, t in enumerate(
        ["Acme Holdings agreed to buy dyflex.com.au.", "Numo was sold.", "acmeholdings.com buys Numo."]
    )]  # fmt: skip
    pages.append(("https://site.example/err", ERROR))
    assert discovered_gold("mna_screen", MNA_GOLD, pages, MNA_PROMPT) == [
        frozenset({0}), frozenset(), frozenset({1}), frozenset()
    ]  # fmt: skip
    assert discovery_share("mna_screen", MNA_GOLD, pages, MNA_PROMPT) == 1.0
    assert discovered_gold("open_stack", STACK_GOLD, pages, "Which ETL tools?") is None
    assert discovered_gold("open_stack", {"yes": []}, pages, STACK_PROMPT) is None


def test_refetch_penalty_arithmetic_metrics_and_floor():
    environment = env(refetch_penalty=0.02, refetch_penalty_cap=0.2)
    turns = [turn(FETCH_ROUNDUP), turn(SEARCH_ROUNDUP), turn(FETCH_ROUNDUP)]
    one = episode(environment, ALDER_ONLY, turns)
    score = plain_score(ALDER_ONLY, turns)
    assert one.info[GRADE_KEY]["refetches"] == 1
    assert one.info["reward_components"][REFETCH] == pytest.approx(-0.02)
    assert one.total_reward == pytest.approx(score - 0.02)
    metrics = environment.rollout_metrics(one)
    assert metrics["episode/refetch_calls"] == 1.0 and metrics[REFETCH] == pytest.approx(-0.02)
    assert metrics["outcome/score"] == score
    floored = episode(environment, {"companies": []}, turns)
    assert floored.info[GRADE_KEY]["refetches"] == 1 and floored.total_reward == 0.0


def test_refetch_penalty_is_capped():
    many = [turn(FETCH_ROUNDUP)] * 6
    capped = episode(env(refetch_penalty=0.05, refetch_penalty_cap=0.1), ALDER_ONLY, many)
    assert capped.info[GRADE_KEY]["refetches"] == 5
    assert capped.total_reward == pytest.approx(plain_score(ALDER_ONLY, many) - 0.1)


def test_a_call_repeat_penalty_charges_is_not_charged_again():
    turns = [turn(FETCH_ROUNDUP), turn(FETCH_ROUNDUP)]
    both = episode(env(repeat_penalty=0.03, refetch_penalty=0.02, refetch_penalty_cap=0.2), ALDER_ONLY, turns)
    assert both.info[GRADE_KEY]["repeats"] == 1 and both.info[GRADE_KEY]["refetches"] == 0
    assert both.info["reward_components"][REFETCH] == 0.0
    assert both.total_reward == pytest.approx(plain_score(ALDER_ONLY, turns) - 0.03)
    # Once the first result is a stub, repeat_penalty lets the call go and refetch_penalty charges it.
    stubbed = [turn(FETCH_ROUNDUP), other(1), other(2), turn(FETCH_ROUNDUP)]
    environment = GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=40, keep_tool_results=2, repeat_penalty=0.03,
                                         refetch_penalty=0.02, refetch_penalty_cap=0.2, **SETTINGS)  # fmt: skip
    late = episode(environment, ALDER_ONLY, stubbed)
    assert late.info[GRADE_KEY]["repeats"] == 0 and late.info[GRADE_KEY]["refetches"] == 1
    assert late.total_reward == pytest.approx(plain_score(ALDER_ONLY, stubbed) - 0.02)
    # Without repeat_penalty the refetch is charged.
    alone = episode(env(refetch_penalty=0.02, refetch_penalty_cap=0.2), ALDER_ONLY, turns)
    assert alone.info[GRADE_KEY]["refetches"] == 1 and "repeats" not in alone.info[GRADE_KEY]


def test_refetch_penalty_takes_what_the_other_penalties_left():
    # Discovery 0.5 at score 0, padding 3 x 0.1 capped at 0.2, then two refetches at 0.2 each floor at 0.
    environment = env(discovery_weight=0.5, padding_penalty=0.1, refetch_penalty=0.2, refetch_penalty_cap=1.0)
    trajectory = episode(environment, PADDED, [turn(FETCH_ROUNDUP)] * 3)
    assert trajectory.info[GRADE_KEY]["refetches"] == 2
    assert trajectory.info["reward_components"][PADDING] == pytest.approx(-0.2)
    assert trajectory.info["reward_components"][REFETCH] == pytest.approx(-0.3)
    assert trajectory.total_reward == pytest.approx(0.0)


def test_refetch_penalty_charges_rules_outside_discovery():
    team_gold = {"company": "Juniper Labs", "tech": "Snowflake", "yes": [{"name": "Payments Risk"}], "grey": []}
    team = episode(env(refetch_penalty=0.02, refetch_penalty_cap=0.2, progress_credit={"team_tech_norm": 0.5}),
                   {"teams": []}, [turn(FETCH_ROUNDUP), turn(FETCH_ROUNDUP)], team_gold, "team_tech_norm",
                   "Which teams inside Juniper Labs use Snowflake?")  # fmt: skip
    assert team.info[GRADE_KEY]["refetches"] == 1


RECIPES = REPO_ROOT / "examples/grpo/environmental/gptoss/vllm"


@pytest.mark.parametrize(
    "recipe", sorted(path.name for path in RECIPES.glob("gptoss-20b-gtm-research-*-eval-onebox.yaml"))
)
def test_no_eval_recipe_turns_a_training_term_on(recipe):
    kwargs = yaml.safe_load((RECIPES / recipe).read_text())["environment_kwargs"]
    assert not {
        "discovery_weight", "padding_penalty", "padding_penalty_by_rule", "repeat_penalty", "refetch_penalty",
        "refetch_penalty_cap",
    } & set(kwargs)  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
