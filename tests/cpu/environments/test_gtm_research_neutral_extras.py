"""neutral_backed_extras: under evidence_credit "on", a backed extra on funding_screen or mna_screen costs nothing in
precision when the rule is named, while unbacked extras and filter breakers keep their cost; empty grades as before.
neutral_extra_backing "dated" frees only an extra whose backing text writes a year the prompt names and, for M&A, names
the acquirer other than as "<word> & Co"; "prompt_filters" one whose backing text, near the item's name, also writes a
date in the prompt's window, the headquarters place and the round stage the prompt asks for. Companies, URLs and pages
are made up."""

import json

import pytest

from halo.environments.tasks.gtm_research.environment import GRADE_KEY, GtmResearchEnvironment
from halo.environments.tasks.gtm_research.grading import EpisodeEvidence, _PromptFilters, grade
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")

FUNDING_PROMPT = "Which US companies announced a Series C round of at least $100 million in May 2026?"
FUNDING_GOLD = {
    "rounds": [
        {"name": "Alder Robotics", "aliases": [], "amount_usd": 200_000_000},
        {"name": "Birch Bio", "aliases": [], "amount_usd": 150_000_000},
    ]
}
MNA_PROMPT = "Who has Merck Group (merckgroup.example) acquired between 1 January and 3 December 2026?"
MNA_GOLD = {"targets": [{"name": "Granite Soft", "aliases": []}, {"name": "Harbor Apps", "aliases": []}]}


def fetched(*pages):
    ev = EpisodeEvidence()
    for url, text in pages:
        ev.add_tool_result("fetch_page", {"url": url}, json.dumps({"url": url, "content": text}))
    return ev


def on(rule, reply, gold, ev, prompt, **kwargs):
    return grade(rule, reply, gold, evidence_credit="on", evidence=ev, prompt=prompt, **kwargs)


def funding(*companies):
    return {"companies": [{"name": n, "amount_usd": a} for n, a in companies]}


FUNDING_EV = (
    (
        "https://news.example/may",
        "Alder Robotics raised $200 million. Cedar Labs closed a $120M Series C in May 2026.",
    ),
    ("https://news.example/old", "Elm Health raised $130 million back in 2019."),
)


def test_a_backed_funding_extra_costs_nothing_and_an_unbacked_one_keeps_its_cost():
    ev = fetched(*FUNDING_EV)
    backed = funding(("Alder Robotics", 200e6), ("Cedar Labs", 120e6))
    before = on("funding_screen", backed, FUNDING_GOLD, ev, FUNDING_PROMPT)
    assert before.score == pytest.approx(0.2 + 0.8 * 0.5 / 1.25)
    after = on("funding_screen", backed, FUNDING_GOLD, ev, FUNDING_PROMPT, neutral_backed_extras=["funding_screen"])
    assert after.score == pytest.approx(0.2 + 0.8 * 0.5)
    assert after.breakdown["evidence"]["neutral_extras"] == 1
    unbacked = funding(("Alder Robotics", 200e6), ("Dogwood AI", 300e6))
    kw = {"neutral_backed_extras": ["funding_screen", "mna_screen"]}
    assert on("funding_screen", unbacked, FUNDING_GOLD, ev, FUNDING_PROMPT, **kw).score == pytest.approx(
        0.2 * 0.5 + 0.8 * 0.5 / 2
    )
    # Under the floor still breaks the filter, backed or not.
    low = funding(("Alder Robotics", 200e6), ("Fir Labs", 50e6))
    low_ev = fetched(*FUNDING_EV, ("https://news.example/fir", "Fir Labs raised $50M in May 2026."))
    assert (
        on("funding_screen", low, FUNDING_GOLD, low_ev, FUNDING_PROMPT, **kw).breakdown["evidence"][
            "filter_violations"
        ]
        == 1
    )


def test_dated_backing_frees_only_an_extra_whose_text_writes_the_prompts_year():
    ev = fetched(*FUNDING_EV)
    reply = funding(("Alder Robotics", 200e6), ("Cedar Labs", 120e6), ("Elm Health", 130e6))
    kw = {"neutral_backed_extras": ["funding_screen"], "neutral_extra_backing": "dated"}
    result = on("funding_screen", reply, FUNDING_GOLD, ev, FUNDING_PROMPT, **kw)
    items = {it["name"]: it for it in result.breakdown["items"]}
    assert items["Elm Health"]["supported"] and not items["Elm Health"]["neutral"]
    assert items["Cedar Labs"]["neutral"]
    # Elm Health is backed by its 2019 page only, so it keeps the 0.25 weight.
    assert result.score == pytest.approx(0.2 + 0.8 * 0.5 / 1.25)


def test_mna_dated_backing_does_not_take_merck_and_co_for_merck_group():
    ev = fetched(
        ("https://a.example/1", "Merck Group agreed to acquire Granite Soft in March 2026."),
        ("https://a.example/2", "Merck & Co. to acquire Ionic Data, announced June 2026."),
        ("https://a.example/3", "Merck KGaA completes Juniper Bio deal, 2026."),
    )
    reply = {"targets": [{"name": "Granite Soft"}, {"name": "Ionic Data"}, {"name": "Juniper Bio"}]}
    named = on("mna_screen", reply, MNA_GOLD, ev, MNA_PROMPT, neutral_backed_extras=["mna_screen"])
    # Today's check backs Ionic Data on the bare word "Merck".
    assert [it["supported"] for it in named.breakdown["items"]] == [True, True, True]
    assert named.score == pytest.approx(0.2 + 0.8 * 0.5)
    dated = on(
        "mna_screen",
        reply,
        MNA_GOLD,
        ev,
        MNA_PROMPT,
        neutral_backed_extras=["mna_screen"],
        neutral_extra_backing="dated",
    )
    assert [it["neutral"] for it in dated.breakdown["items"][1:]] == [False, True]
    assert dated.score == pytest.approx(0.2 + 0.8 * 0.5 / 1.25)
    # Without the setting the same reply grades as before.
    assert on("mna_screen", reply, MNA_GOLD, ev, MNA_PROMPT).score == pytest.approx(0.2 + 0.8 * 0.5 / 1.5)


HQ_PROMPT = (
    "Which companies headquartered in the United States announced a Series C round of $100 million or more in "
    "May 2026? Up to 30, with the round size for each."
)
FILTERS = {"neutral_backed_extras": ["funding_screen", "mna_screen"], "neutral_extra_backing": "prompt_filters"}


def neutral_by_name(result):
    return {it["name"]: it["neutral"] for it in result.breakdown["items"] if it["supported"] and not it["gold"]}


def test_prompt_filters_free_an_extra_shown_in_the_window_place_and_stage():
    ev = fetched(
        (
            "https://news.example/a",
            "Cedar Labs, the Austin-based robotics firm, closed a $120M Series C on May 12, 2026.",
        ),
        ("https://news.example/b", "Elm Health (Boston) raised a $130 million Series C in May 2025."),
        ("https://news.example/c", "Fern AI raised a $140 million Series C in May 2026, led by Example Ventures."),
        ("https://news.example/d", "Gorse Bio, based in Toronto, raised a $110 million Series C in May 2026."),
        ("https://news.example/e", "Holly Data, from Seattle, raised a $105 million Series B in May 2026."),
    )
    reply = funding(
        ("Alder Robotics", 200e6),
        ("Cedar Labs", 120e6),
        ("Elm Health", 130e6),
        ("Fern AI", 140e6),
        ("Gorse Bio", 110e6),
        ("Holly Data", 105e6),
    )
    result = on("funding_screen", reply, FUNDING_GOLD, ev, HQ_PROMPT, **FILTERS)
    # Elm Health is a year out, Fern AI's text names no US place, Gorse Bio's a Canadian one, Holly Data's round is a
    # Series B: each stays backed at the 0.25 weight.
    assert neutral_by_name(result) == {
        "Cedar Labs": True,
        "Elm Health": False,
        "Fern AI": False,
        "Gorse Bio": False,
        "Holly Data": False,
    }
    # Alder Robotics is gold that no text backs (0.25 of 1 over 2 rounds); four backed extras at 0.25 each.
    assert result.score == pytest.approx(0.2 * 5 / 6 + 0.8 * (0.25 / 2) * (1 / 2), abs=1e-6)
    # "dated" frees all but the 2025 one: it reads neither the place nor the stage.
    dated = on(
        "funding_screen",
        reply,
        FUNDING_GOLD,
        ev,
        HQ_PROMPT,
        neutral_backed_extras=["funding_screen"],
        neutral_extra_backing="dated",
    )
    assert [n for n, free in neutral_by_name(dated).items() if not free] == ["Elm Health"]


def test_prompt_filters_ignore_the_place_when_the_prompt_names_none():
    ev = fetched(("https://news.example/c", "Fern AI raised a $140 million Series C in May 2026."))
    reply = funding(("Alder Robotics", 200e6), ("Fern AI", 140e6))
    result = on("funding_screen", reply, FUNDING_GOLD, ev, FUNDING_PROMPT, **FILTERS)
    assert neutral_by_name(result) == {"Fern AI": True}


def test_prompt_filters_read_the_date_near_the_name_only():
    filler = " Other news follows." * 30
    ev = fetched(
        ("https://news.example/f", "Cedar Labs of Denver raised a $120M Series C." + filler + " Posted May 2026.")
    )
    reply = funding(("Alder Robotics", 200e6), ("Cedar Labs", 120e6))
    result = on("funding_screen", reply, FUNDING_GOLD, ev, HQ_PROMPT, **FILTERS)
    assert neutral_by_name(result) == {"Cedar Labs": False}


def test_prompt_filters_parse_each_prompt_window_and_stage():
    later = _PromptFilters.parse(
        "every company headquartered in the United Kingdom that announced a Series D or later round of at least "
        "$150 million between 1 December 2025 and 31 January 2026."
    )
    assert later.months == {(2025, 12), (2026, 1)}
    assert later.series == set("defghij")
    assert later.place is not None and later.place.search("a london-based lender")
    equity = _PromptFilters.parse("headquartered in India that raised an equity round (no debt) in June 2026.")
    assert not equity.series and not equity.seed and equity.months == {(2026, 6)}
    mna = _PromptFilters.parse("Who has Acme (acme.example) acquired between 1 January and 3 December 2026?")
    assert mna.place is None and len(mna.months) == 12
    # A window of whole calendar years needs only the year.
    assert mna.dated("closed in 2026") and not mna.dated("closed in 2025")


def test_mna_prompt_filters_need_the_year_and_do_not_take_merck_and_co_for_merck_group():
    ev = fetched(
        ("https://a.example/1", "Merck Group agreed to acquire Granite Soft in March 2026."),
        ("https://a.example/2", "Merck & Co. to acquire Ionic Data, announced June 2026."),
        ("https://a.example/3", "Merck KGaA completes Juniper Bio deal, 2026."),
        ("https://a.example/4", "Merck KGaA bought Kestrel Labs in 2021."),
    )
    reply = {
        "targets": [
            {"name": "Granite Soft"},
            {"name": "Ionic Data"},
            {"name": "Juniper Bio"},
            {"name": "Kestrel Labs"},
        ]
    }
    result = on("mna_screen", reply, MNA_GOLD, ev, MNA_PROMPT, **FILTERS)
    # No place is asked for, so Juniper Bio's text needs only the acquirer and 2026.
    assert neutral_by_name(result) == {"Ionic Data": False, "Juniper Bio": True, "Kestrel Labs": False}
    assert result.score == pytest.approx(0.2 + 0.8 * 0.5 / 1.5)


def test_the_settings_are_checked_and_off_by_default():
    with pytest.raises(ValueError, match="neutral_backed_extras takes only"):
        grade("team_tech", {}, {}, neutral_backed_extras=["team_tech"])
    with pytest.raises(ValueError, match="list of rules"):
        grade("mna_screen", {}, {}, neutral_backed_extras="mna_screen")
    with pytest.raises(ValueError, match="neutral_extra_backing"):
        grade("mna_screen", {}, {}, neutral_extra_backing="loose")
    with pytest.raises(ValueError, match="neutral_backed_extras"):
        GtmResearchEnvironment(snapshot_dir=SNAPSHOT, neutral_backed_extras=["open_stack"])
    assert GtmResearchEnvironment(snapshot_dir=SNAPSHOT).neutral_backed_extras == frozenset()


def test_the_environment_passes_the_setting_and_logs_neutral_extras():
    env = GtmResearchEnvironment(
        snapshot_dir=SNAPSHOT,
        max_turns=8,
        evidence_credit="on",
        neutral_backed_extras=["funding_screen", "mna_screen"],
    )
    row = {"answer": json.dumps(MNA_GOLD), "family": "mna_screen", "task_id": "T-1"}
    ids, _ = env.reset([MNA_PROMPT], [row])
    env.step(ids, [json.dumps({"targets": [{"name": "Granite Soft"}]})], [{"finish_reason": "stop"}])
    trajectory = env.get_trajectories(ids)[0]
    assert trajectory.info[GRADE_KEY]["evidence"]["neutral_extras"] == 0.0
    assert env.rollout_metrics(trajectory)["episode/neutral_extras"] == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
