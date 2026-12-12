"""``fit_job_board_pages``: a search_job_board page whose JSON passes ``max_observation_chars`` is made to fit whole,
snippets shortened evenly first and jobs dropped from the end only when empty snippets still do not fit, so the result
always parses and its "Listed jobs" stub still lists the page. Off, the page is cut mid-JSON as before. The boards are
made up; no test reaches the network."""

import gzip
import json
import re

import pytest

from halo.environments.episodes.messages import TRUNCATION_MARKER
from halo.environments.tasks.gtm_research.context_budget import elided_result
from halo.environments.tasks.gtm_research.environment import GtmResearchEnvironment
from halo.environments.tasks.gtm_research.result_views import fit_job_board_page
from tests.common.repo import REPO_ROOT

SNAPSHOT_DIR = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
CAP = 12000
# The fields a listed job keeps whatever the fit does; graders read title and url, and counts never move.
KEPT_FIELDS = ("title", "title_match", "board_department_label", "board_team_label", "location", "published", "url")
COUNT_FIELDS = ("total_jobs", "matched_title", "matched_any", "by_board_department_label", "by_board_team_label")


def _job(slug: str, i: int, location: str) -> dict:
    return {
        "id": str(5000 + i),
        "title": f"Senior Platform Engineer, Data Infrastructure and Developer Tooling {i}",
        "team": "Platform Engineering",
        "department": "Engineering",
        "location": location,
        "published": f"2026-11-{1 + i % 28:02d}",
        "updated": None,
        "url": f"https://job-boards.greenhouse.io/{slug}/jobs/{5000 + i}?gh_src=careers-page-listing-{i:04d}",
        "text": f"Posting {i}. " + "You will build the systems our data teams run on, with Snowflake and dbt. " * 6,
    }


def _record(slug: str, location: str) -> dict:
    jobs = [_job(slug, i, location) for i in range(40)]
    return {
        "record_id": slug,
        "company_name": slug.title(),
        "company_domain": f"{slug}.example",
        "provider": "greenhouse",
        "board": {"provider": "greenhouse", "slug": slug, "url": f"https://job-boards.greenhouse.io/{slug}"},
        "board_name": slug.title(),
        "identity": {"status": "match"},
        "snapshot_date": "2026-12-03",
        "total": len(jobs),
        "jobs": jobs,
    }


# Lindenworks' page fits once its snippets are shortened; Marrowfield's long locations need jobs dropped too.
SHORT_LOCATIONS = "London, United Kingdom; Remote"
LONG_LOCATIONS = "; ".join(f"Office {n}, Somewhere Region, Country {n}" for n in range(6))


@pytest.fixture
def frozen_dir(tmp_path):
    directory = tmp_path / "frozen"
    directory.mkdir()
    for slug, location in (("lindenworks", SHORT_LOCATIONS), ("marrowfield", LONG_LOCATIONS)):
        (directory / f"{slug}.json.gz").write_bytes(gzip.compress(json.dumps(_record(slug, location)).encode()))
    return directory


def _env(frozen_dir, **kwargs) -> GtmResearchEnvironment:
    return GtmResearchEnvironment(
        snapshot_dir=SNAPSHOT_DIR, frozen_boards_dir=str(frozen_dir), max_turns=8, max_observation_chars=CAP, **kwargs
    )


def _observation(env: GtmResearchEnvironment, company: str) -> str:
    """What the model reads: the tool's text under the protocol's observation cap."""
    return env._truncate_observation(env._call_tool("search_job_board", {"company": company, "page_size": 25}))


def test_off_cuts_a_long_page_mid_json_as_before(frozen_dir):
    env = _env(frozen_dir)
    whole = env._call_tool("search_job_board", {"company": "Lindenworks", "page_size": 25})
    assert len(whole) > CAP
    seen = _observation(env, "Lindenworks")
    assert seen == whole[:CAP] + TRUNCATION_MARKER.format(dropped=len(whole) - CAP)
    with pytest.raises(ValueError):
        json.loads(seen)
    assert "Listed jobs" not in elided_result("search_job_board", {"company": "Lindenworks"}, seen)


def test_on_shortens_snippets_and_keeps_every_job(frozen_dir):
    off = json.loads(_env(frozen_dir)._call_tool("search_job_board", {"company": "Lindenworks", "page_size": 25}))
    seen = _observation(_env(frozen_dir, fit_job_board_pages=True), "Lindenworks")
    assert len(seen) <= CAP
    fitted = json.loads(seen)
    assert len(fitted["jobs"]) == len(off["jobs"]) == 25
    assert "jobs_left_off" not in fitted
    assert "snippets shortened to" in fitted["note"]
    for kept, before in zip(fitted["jobs"], off["jobs"], strict=True):
        assert {k: kept[k] for k in KEPT_FIELDS} == {k: before[k] for k in KEPT_FIELDS}
        assert 0 < len(kept["snippet"]) < len(before["snippet"])
    # One cap for every snippet, the longest that fits; a cut snippet loses trailing spaces before its ellipsis.
    cap = int(fitted["note"].split("snippets shortened to ")[1].split()[0])
    assert {len(j["snippet"]) for j in fitted["jobs"]} <= {cap - 1, cap} and max(
        len(j["snippet"]) for j in fitted["jobs"]
    ) == cap
    assert {k: fitted[k] for k in COUNT_FIELDS} == {k: off[k] for k in COUNT_FIELDS}
    stub = elided_result("search_job_board", {"company": "Lindenworks"}, seen)
    assert "\nListed jobs:\n" in stub
    lines = [line for line in stub.splitlines() if line.startswith("- ")]
    assert all(line.endswith(job["url"]) for line, job in zip(lines, fitted["jobs"], strict=False))
    # The stub's own list budget may keep fewer lines; it counts the rest.
    rest = re.search(r"\((\d+) more listed jobs not kept\)", stub)
    assert len(lines) + (int(rest.group(1)) if rest else 0) == 25


def test_on_drops_whole_jobs_when_empty_snippets_still_do_not_fit(frozen_dir):
    seen = _observation(_env(frozen_dir, fit_job_board_pages=True), "Marrowfield")
    assert len(seen) <= CAP
    fitted = json.loads(seen)
    listed = len(fitted["jobs"])
    assert 0 < listed < 25
    assert fitted["jobs_left_off"] == 25 - listed and fitted["page_size_that_fits"] == listed
    assert all(job["snippet"] == "" for job in fitted["jobs"])
    assert [j["url"] for j in fitted["jobs"]] == [
        f"https://job-boards.greenhouse.io/marrowfield/jobs/{5000 + i}?gh_src=careers-page-listing-{i:04d}"
        for i in range(listed)
    ]
    assert f"page_size {listed} lists a whole page" in fitted["note"]
    stub = elided_result("search_job_board", {"company": "Marrowfield"}, seen)
    assert "\nListed jobs:\n" in stub and len([line for line in stub.splitlines() if line.startswith("- ")]) > 0


def test_a_page_that_fits_is_unchanged(frozen_dir):
    args = {"company": "Lindenworks", "page_size": 8}
    assert _env(frozen_dir, fit_job_board_pages=True)._call_tool("search_job_board", args) == _env(
        frozen_dir
    )._call_tool("search_job_board", args)


def test_the_fit_keeps_an_earlier_note_and_leaves_errors_and_no_cap_alone():
    page = {"note": "undated jobs were kept", "jobs": [{"title": "A", "url": "u", "snippet": "x" * 500}]}
    fitted = fit_job_board_page(page, 300)
    assert fitted["note"].startswith("undated jobs were kept; snippets shortened to")
    assert len(json.dumps(fitted, ensure_ascii=False)) <= 300
    assert fit_job_board_page(page, 0) is page
    error = {"error": "no job board found for this company", "tried": ["x" * 400]}
    assert fit_job_board_page(error, 100) is error


def test_the_switch_must_be_a_bool(frozen_dir):
    with pytest.raises(ValueError, match="fit_job_board_pages"):
        _env(frozen_dir, fit_job_board_pages="yes")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
