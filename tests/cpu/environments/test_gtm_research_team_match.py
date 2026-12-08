"""team_tech_norm in the port: the same cases as gtm_bench's ``test_team_match_norm.py`` tests. Names are made up."""

import pytest

from halo.environments.tasks.gtm_research.grading import (
    _team_match,
    grade,
    team_name_norm_forms,
    team_name_norm_tier,
    team_name_norm_tokens,
)


def ent(name, aliases=()):
    return {"name": name, "aliases": list(aliases)}


def tt_gold(*names, company="Quillmark", grey=()):
    return {
        "company": company,
        "tech": "Lookwell",
        "yes": [ent(n) for n in names],
        "grey": [ent(n) for n in grey],
    }


def reply(*names):
    return {"teams": [{"name": n, "evidence_url": ""} for n in names]}


@pytest.mark.parametrize(
    ("name", "company", "tokens"),
    [
        ("équipe AI Platform", "", ("ai", "platform")),
        ("Équipe de la Plateforme Données", "", ("la", "plateforme", "donnee")),
        ("Abteilung für Zahlungsverkehr", "", ("zahlungsverkehr",)),
        ("Equipo de Pagos", "", ("pago",)),
        ("Payments Squad", "", ("payment",)),
        ("Quillmark's Risk Tribe", "Quillmark", ("risk",)),
        ("Quillmark Payments Business Unit", "Quillmark", ("payment",)),
        ("Research & Development", "", ("research", "development")),
        ("Research and Development Dept.", "", ("research", "development")),
        ("Team", "", ("team",)),
        ("ＡＩ Ｐｌａｔｆｏｒｍ", "", ("ai", "platform")),
        ("Straße Logistik Gruppe", "", ("strasse", "logistik")),
    ],
)
def test_norm_tokens(name, company, tokens):
    assert team_name_norm_tokens(name, company) == tokens


def test_brackets_are_another_form_and_unbalanced_ones_close():
    forms = {f for f, _ in team_name_norm_forms("Enterprise Sales (AMER Team)")}
    assert {("enterprise", "sale"), ("amer",), ("enterprise", "sale", "amer")} <= forms
    assert ("orbit",) in {f for f, _ in team_name_norm_forms("Launch Ops (Orbit")}


def test_bracketed_parts_are_fragments_unless_nothing_is_outside():
    forms = team_name_norm_forms("Enterprise Sales (AMER Team)")
    assert (("amer",), False) in forms
    assert (("enterprise", "sale", "amer"), True) in forms
    assert (("ledger", "core"), True) in team_name_norm_forms("(Ledger Core)")


def test_segments_are_forms_but_not_whole():
    forms = team_name_norm_forms("Engineering / Ledger Core - EMEA")
    assert (("ledger", "core"), False) in forms
    assert (("engineering", "ledger", "core", "emea"), True) in forms


@pytest.mark.parametrize(
    ("predicted", "gold", "company"),
    [
        # The two reported cases.
        ("AI Platform", "équipe AI Platform", ""),
        ("Enterprise Sales (AMER Team)", "AMER Sales team", ""),
        # Unit words in other languages, either end.
        ("Zahlungsverkehr", "Abteilung Zahlungsverkehr", ""),
        ("Pagos", "Equipo de Pagos", ""),
        ("Ledger Guild", "Ledger Squad", ""),
        # "&", "and", "+", possessives, accents, plural.
        ("Risk + Fraud", "Risk & Fraud team", ""),
        ("Quillmark's Fulfilment Teams", "Fulfilment team", "Quillmark"),
        ("Fulfillment Ops", "Fulfillment Op", ""),
        ("Telemetrie Données", "Telemetrie Donnees", ""),
        # Company name prefix on one side.
        ("Quillmark Payments team", "Payments", "Quillmark"),
        # Region word on one side only.
        ("Ledger Payments", "Ledger Payments EMEA", ""),
        ("Ledger Payments (APAC)", "Ledger Payments", ""),
        # Acronym and expansion.
        ("GTB", "Global Transaction Banking", ""),
        ("Global Transaction Banking", "GTB", ""),
        # A segment of the listed name, or the gold contained in it.
        ("Engineering / Ledger Core", "Ledger Core team", ""),
        ("Ledger Core Reliability", "Ledger Core", ""),
        ("Firefly Performance Team", "Performance Team", ""),
        # Hyphenated against joined.
        ("E-Commerce Growth Pod", "Ecommerce Growth", ""),
        # Word order.
        ("Payments Ledger", "Ledger Payments", ""),
        # A bracketed part or a segment with the gold's exact words.
        ("Business Systems (Ledger AI / GTM & Revenue)", "Ledger AI team", ""),
        ("Firefly (Performance Team, Data Team, and Product Leadership)", "Performance Team", ""),
        ("Firefly (Data Team/Performance Team)", "Performance Team", ""),
    ],
)
def test_norm_matches(predicted, gold, company):
    assert team_name_norm_tier(predicted, ent(gold), company) is not None
    assert team_name_norm_tier(gold, ent(predicted), company) is not None


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [
        # A generic name never matches a specific team by containment.
        ("Engineering", "Platform Engineering"),
        ("Platform Engineering", "Data Platform"),
        ("Data", "Enterprise Data and Analytics (ED&A) team"),
        ("Sales", "AMER Sales team"),
        ("Sales", "Sales EMEA"),
        ("Data Engineering", "Data Engineering Platform"),
        ("Global Sales", "Global Sales Operations"),
        ("Product Engineering", "Ledger Product"),
        # A region alone or a region swap is not the team.
        ("EMEA", "Ledger Payments EMEA"),
        ("Sales EMEA", "Sales APAC"),
        # Too many extra words.
        ("Ledger Core Reliability Search Billing Ops", "Ledger Core"),
        # Acronyms need 3+ letters and every initial.
        ("RD", "Research and Development"),
        ("GT", "Global Transaction Banking"),
        # A bracketed part or a segment matches only by the same words, never by containment or similarity.
        ("Firefly (Render engine performance / data analysis)", "Performance Team"),
        ("Digital Transformation / Ledger Foundations Team", "Ledger Foundations Project Team"),
        ("Digital Transformation Program (Ledger Foundations)", "Ledger Foundations Project Team"),
        ("Product - Fulfilment", "Fulfilment & Express Team"),
        ("Customer Success PM – Ledger Automation", "Ledger team"),
        # Sharing one word is not enough.
        ("Ledger Payments", "Ledger Risk"),
        ("Analytics Engineering", "Growth Alliance"),
        ("Lending Technology", "Technology organization"),
    ],
)
def test_norm_traps(predicted, gold):
    assert team_name_norm_tier(predicted, ent(gold)) is None
    assert team_name_norm_tier(gold, ent(predicted)) is None


def test_aliases_stay_in_play():
    assert team_name_norm_tier("Ledger Squad", ent("Payments Core", aliases=["Ledger Team"])) is not None


def test_new_rule_fixes_the_reported_cases_and_old_rule_is_unchanged():
    gold = tt_gold("équipe AI Platform", "AMER Sales team")
    ans = reply("AI Platform", "Enterprise Sales (AMER Team)")
    assert grade("team_tech", ans, gold).score == 0.0
    new = grade("team_tech_norm", ans, gold)
    assert new.score == 1.0
    assert new.breakdown["matched_by_normalised_name"] == [
        ["AI Platform", "équipe AI Platform"],
        ["Enterprise Sales (AMER Team)", "AMER Sales team"],
    ]
    assert "matched_by_normalised_name" not in grade("team_tech", ans, gold).breakdown


def test_new_rule_keeps_every_old_pair_and_is_one_to_one():
    gold = tt_gold("Ledger Core", "Ledger Core Reliability")
    # The first pass takes "Ledger Core" exactly; a repeat of it earns no second team.
    ans = reply("Ledger Core", "Ledger Core team")
    assert grade("team_tech", ans, gold).score == 0.5
    assert grade("team_tech_norm", ans, gold).score == 0.5
    # One listed name satisfies one gold team at most.
    assert grade("team_tech_norm", reply("Ledger Core Reliability Ops"), gold).score == 0.5


def test_generic_departments_score_zero_under_both_rules():
    gold = tt_gold("Platform Engineering", "AMER Sales team", "Ledger Data Platform")
    generic = reply(
        "Engineering",
        "Sales",
        "Marketing",
        "Finance",
        "IT",
        "Operations",
        "Data",
        "Product",
    )
    assert grade("team_tech", generic, gold).score == 0.0
    assert grade("team_tech_norm", generic, gold).score == 0.0


def test_unmatched_names_use_the_normalised_matcher_for_grey():
    gold = tt_gold("Ledger Core", grey=["équipe Billing Ops"])
    r = grade("team_tech_norm", reply("Billing Ops", "Moonbase"), gold)
    assert r.breakdown["unmatched_names"] == ["Moonbase"]
    assert grade("team_tech", reply("Billing Ops", "Moonbase"), gold).breakdown["unmatched_names"] == [
        "Billing Ops",
        "Moonbase",
    ]


def test_gold_names_score_one():
    gold = tt_gold("équipe AI Platform", "AMER Sales team", "Global Transaction Banking (GTB)")
    assert grade("team_tech_norm", reply(*(t["name"] for t in gold["yes"])), gold).score == 1.0


def test_old_matcher_untouched():
    assert not _team_match("AI Platform", ent("équipe AI Platform"))
    assert not _team_match("Enterprise Sales (AMER Team)", ent("AMER Sales team"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
