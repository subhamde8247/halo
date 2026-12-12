"""fetch_page's description and offset tell the model how paging works: one call returns the page from its offset a
fixed number of characters at a time, it cannot search within a page, the same url and offset return the same text,
and reading on takes the previous result's next_offset. Property names and types stay gtm_bench's, since snapshot keys
read the names, and gtm_bench's TOOL_SPECS carry the same words."""

import sys

import pytest

from halo.environments.tasks.gtm_research.environment import GtmResearchEnvironment
from halo.environments.tasks.gtm_research.tool_schemas import (
    FETCH_PAGE,
    FETCH_PAGE_OFFSET_DESCRIPTION,
    TOOL_PARAMETERS,
    ToolOutputLimits,
    tool_descriptions,
)
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
GTM_BENCH_ROOT = REPO_ROOT.parent / "halo-gtm"


def _schema(**kwargs) -> dict:
    env = GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=4, **kwargs)
    return {t["function"]["name"]: t["function"] for t in env.get_tools_schema()}[FETCH_PAGE]


@pytest.mark.parametrize("tool_view", ["v1", "v2"])
def test_the_description_says_how_paging_works(tool_view):
    spec = _schema(fetch_page_chars=6000, tool_view=tool_view)
    text = spec["description"]
    assert "6000 characters at a time from offset" in text
    assert "It cannot search within a page" in text
    assert "fetching the same url and offset again returns the same text" in text
    assert "If next_offset is not null, call again with that offset" in text


def test_the_offset_points_at_next_offset_and_the_stubs_wording():
    offset = _schema()["parameters"]["properties"]["offset"]
    assert offset["description"] == FETCH_PAGE_OFFSET_DESCRIPTION
    assert "next_offset" in offset["description"]
    # context_budget's fetch_page stub writes "more from offset N"; the description quotes it.
    assert "'more from offset N'" in offset["description"]


def test_property_names_and_types_are_unchanged():
    props = TOOL_PARAMETERS[FETCH_PAGE]["properties"]
    assert {k: v["type"] for k, v in props.items()} == {"url": "string", "offset": "integer", "render": "boolean"}
    assert props["offset"]["minimum"] == 0
    assert TOOL_PARAMETERS[FETCH_PAGE]["required"] == ["url"]


def _gtm_bench():
    if not GTM_BENCH_ROOT.exists():
        pytest.skip("no halo-gtm checkout beside this one")
    sys.path.insert(0, str(GTM_BENCH_ROOT))
    try:
        tools = pytest.importorskip("gtm_bench.tools", reason="gtm_bench's dependencies are not installed")
        views = pytest.importorskip("gtm_bench.views", reason="gtm_bench's dependencies are not installed")
    finally:
        sys.path.remove(str(GTM_BENCH_ROOT))
    return tools, views


def test_gtm_bench_carries_the_same_fetch_page_words():
    tools, views = _gtm_bench()
    spec = next(s for s in tools.TOOL_SPECS if s["name"] == FETCH_PAGE)
    ours = tool_descriptions(ToolOutputLimits(page_chars=tools.PAGE_CHARS))[FETCH_PAGE]
    assert spec["description"] == ours
    assert spec["parameters"] == TOOL_PARAMETERS[FETCH_PAGE]
    # The sweep's sized specs, which gtm_bench.run sends when a run sets its own output sizes.
    limits = views.OutputLimits(page_chars=3000)
    sized = {s["function"]["name"]: s["function"] for s in views.tool_specs(limits, "v2")}[FETCH_PAGE]
    assert sized["description"] == tool_descriptions(ToolOutputLimits(page_chars=3000))[FETCH_PAGE]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
