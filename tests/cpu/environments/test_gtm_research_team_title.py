"""team_tech: a listed team whose name is exactly the job title of a posting it cites, up to case, accents, punctuation
and spacing, is not backed. A team name inside a longer title still backs. Titles come from job-board listings and
from fetched postings. Companies, URLs and pages are made up."""

import json

import pytest

from halo.environments.tasks.gtm_research.grading import EpisodeEvidence, grade

URL = "https://boards.greenhouse.io/juniperlabs/jobs/1"
TEXT = "Juniper Labs is hiring for Marketing Operations. The Marketing Operations Lead owns our Snowflake reporting."


def listed(title, text=TEXT):
    """Evidence from one job-board call that listed one posting with ``title`` and ``text``."""
    ev = EpisodeEvidence()
    result = {
        "company": "Juniper Labs",
        "board": {"provider": "greenhouse", "slug": "juniperlabs", "url": "https://boards.greenhouse.io/juniperlabs"},
        "total_jobs": 1,
        "jobs": [{"title": title, "url": URL, "snippet": text}],
    }
    ev.add_tool_result("search_job_board", {"company": "Juniper Labs", "keyword": "Snowflake"}, json.dumps(result))
    return ev


def fetched(title, content):
    ev = EpisodeEvidence()
    ev.add_tool_result("fetch_page", {"url": URL}, json.dumps({"url": URL, "title": title, "content": content}))
    return ev


def score(name, ev, gold_names=("Payments Risk",)):
    gold = {"company": "Juniper Labs", "tech": "Snowflake", "yes": [{"name": n} for n in gold_names], "grey": []}
    reply = {"teams": [{"name": name, "evidence_url": URL}]}
    return grade("team_tech", reply, gold, evidence_credit="on", evidence=ev)


def supported(name, ev, gold_names=("Payments Risk",)):
    return score(name, ev, gold_names).breakdown["evidence"]["supported_items"] == 1


@pytest.mark.parametrize(
    "name",
    [
        "Marketing Operations Lead",
        "marketing operations lead",
        "Marketing-Operations Lead.",
        "Márketing Operations  Lead",
    ],
)
def test_a_name_equal_to_the_cited_postings_title_is_not_backed(name):
    assert not supported(name, listed("Marketing Operations Lead"))


def test_a_team_name_inside_a_longer_title_still_backs():
    assert supported("Marketing Operations", listed("Marketing Operations Lead"))


def test_a_fetched_postings_title_counts_and_a_plain_pages_title_does_not():
    posting = f"Title: Marketing Operations Lead\nLocation: Remote\n\nDescription: {TEXT}"
    assert not supported("Marketing Operations Lead", fetched("Marketing Operations Lead", posting))
    # A page that is not a posting: its title is not a job title.
    assert supported("Marketing Operations Lead", fetched("Marketing Operations Lead", TEXT))


def test_the_rejected_item_scores_as_an_unbacked_item():
    ev = listed("Marketing Operations Lead")
    # As an extra: the share term is 0 and the item costs a full unbacked extra; no gold matched, so 0 either way.
    extra = score("Marketing Operations Lead", ev).breakdown["evidence"]
    assert (extra["supported_items"], extra["unsupported_extras"]) == (0, 1)
    # As a gold name: no special case, it earns the unbacked gold credit (0.25 by default) of the recall term.
    gold = score("Marketing Operations Lead", ev, gold_names=("Marketing Operations Lead",))
    assert gold.score == pytest.approx(0.8 * 0.25)
    assert score("Marketing Operations", ev, gold_names=("Marketing Operations",)).score == pytest.approx(1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
