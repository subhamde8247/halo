"""team_tech's backing check reads the shorter names postings write for a gold technology: "Kafka" for Apache Kafka,
"Power BI" (and "PowerBI") for Microsoft Power BI, and, through the shared aliases, "BigQuery" for Google BigQuery. A
bare "BI" names nothing, and other rules match products as before. Companies, URLs and pages are made up."""

import json

import pytest

from halo.environments.tasks.gtm_research.grading import EpisodeEvidence, grade, normalize_name

URL = "https://boards.greenhouse.io/juniperlabs/jobs/1"


def backed(tech, posting, rule="team_tech"):
    """Whether a reply naming the gold team, citing one posting with ``posting``'s text, is backed."""
    ev = EpisodeEvidence()
    ev.add_tool_result("fetch_page", {"url": URL}, json.dumps({"url": URL, "content": posting}))
    gold = {"company": "Juniper Labs", "tech": tech, "yes": [{"name": "Payments Risk"}], "grey": []}
    reply = {"teams": [{"name": "Payments Risk", "evidence_url": URL}]}
    result = grade(rule, reply, gold, evidence_credit="on", evidence=ev)
    return result.breakdown["evidence"]["supported_items"] == 1


@pytest.mark.parametrize("rule", ["team_tech", "team_tech_norm"])
@pytest.mark.parametrize(
    ("tech", "written"),
    [
        ("Apache Kafka", "Kafka"),
        ("Apache Kafka", "Apache Kafka"),
        ("Microsoft Power BI", "Power BI"),
        ("Microsoft Power BI", "PowerBI"),
        ("Microsoft Power BI", "Power-BI"),
        ("Google BigQuery", "BigQuery"),
    ],
)
def test_a_short_name_on_the_posting_backs_the_gold_team(tech, written, rule):
    assert backed(
        tech, f"Juniper Labs is hiring for the Payments Risk team, which streams events with {written}.", rule
    )


@pytest.mark.parametrize(
    ("tech", "written"),
    [
        ("Microsoft Power BI", "BI"),
        ("Microsoft Power BI", "BI tools"),
        ("Apache Kafka", "Kafkaesque"),
        ("Google BigQuery", "Google Cloud"),
    ],
)
def test_a_word_that_is_not_the_product_backs_nothing(tech, written):
    assert not backed(tech, f"Juniper Labs is hiring for the Payments Risk team, which works with {written}.")


def test_the_short_forms_leave_name_matching_and_other_rules_alone():
    assert normalize_name("Kafka") == "kafka"
    assert normalize_name("Power BI") == "power bi"
    prompt = "Quick check on Kestrel Air. Is Apache Kafka part of their stack as of 3 December 2026?"
    page = "https://k.example/job"
    ev = EpisodeEvidence()
    ev.add_tool_result(
        "fetch_page", {"url": page}, json.dumps({"url": page, "content": "Kestrel Air is hiring to run Kafka."})
    )
    reply = {"answer": "yes", "evidence_urls": [page]}
    gold = {"label": "yes", "tech": "Apache Kafka"}
    # tech_presence still reads only the gold name and its shared aliases, so the page does not back the label.
    assert (
        grade("tech_presence_v2_chance", reply, gold, evidence_credit="on", evidence=ev, prompt=prompt).score == 0.25
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
