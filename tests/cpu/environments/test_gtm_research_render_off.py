"""With ``render_fallback`` false no page is ever loaded in a browser, so fetch_page's description, its ``render``
argument and the default system prompt promise none; with it true they are gtm_bench's words, byte for byte. The
``render`` property stays in the schema either way, so call shapes and snapshot keys do not change."""

import pytest

from halo.environments.tasks.gtm_research.environment import (
    RENDER_OFF_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    GtmResearchEnvironment,
)
from halo.environments.tasks.gtm_research.tool_schemas import (
    FETCH_PAGE,
    FETCH_PAGE_RENDER_OFF_RENDER_DESCRIPTION,
    TOOL_PARAMETERS,
    tool_parameters,
)
from tests.common.repo import REPO_ROOT

SNAPSHOT = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
# fetch_page's description at the default 3000 characters as the snapshots were recorded under it.
RENDER_ON_DESCRIPTION = (
    "Fetch a web page, PDF or JSON document over http(s) and return its main text (a PDF's first 40 pages; JSON "
    "pretty-printed), 3000 characters at a time from offset. If next_offset is not null, call again with that offset "
    "to read further. It cannot search within a page, and fetching the same url and offset again returns the same "
    "text. A page that comes back blocked, empty or as a JavaScript shell is loaded in a browser automatically and "
    "marked auto_rendered; render=true forces the browser load."
)
RENDER_ON_RENDER_DESCRIPTION = (
    "Load the page in a browser and run its JavaScript before extracting text. Default false; the tool already does "
    "this when a plain fetch comes back blocked or empty."
)
RENDER_ON_PROMPT_LINE = (
    "- fetch_page(url, offset, render) returns the main text of a page, PDF or JSON document; use next_offset to read "
    "further. Blocked or empty pages are retried in a browser automatically.\n"
)
BROWSER_PROMISES = ("in a browser automatically", "auto_rendered", "render=true", "browser load", "PDF's first")


def _env(**kwargs) -> GtmResearchEnvironment:
    return GtmResearchEnvironment(snapshot_dir=SNAPSHOT, max_turns=4, **kwargs)


def _fetch_spec(env: GtmResearchEnvironment) -> dict:
    return next(t["function"] for t in env.get_tools_schema() if t["function"]["name"] == FETCH_PAGE)


@pytest.mark.parametrize("tool_view", ["v1", "v2"])
def test_rendering_on_keeps_the_words_byte_for_byte(tool_view):
    env = _env(tool_view=tool_view)
    spec = _fetch_spec(env)
    assert spec["description"] == RENDER_ON_DESCRIPTION
    assert spec["parameters"]["properties"]["render"]["description"] == RENDER_ON_RENDER_DESCRIPTION
    assert spec["parameters"] == TOOL_PARAMETERS[FETCH_PAGE]
    assert env.system_prompt == SYSTEM_PROMPT
    assert RENDER_ON_PROMPT_LINE in SYSTEM_PROMPT


@pytest.mark.parametrize("tool_view", ["v1", "v2"])
def test_rendering_off_promises_no_browser(tool_view):
    env = _env(tool_view=tool_view, render_fallback=False)
    spec = _fetch_spec(env)
    for promise in BROWSER_PROMISES:
        assert promise not in spec["description"]
    assert "fetching the same url again will not help" in spec["description"]
    assert "3000 characters at a time from offset" in spec["description"]
    render = spec["parameters"]["properties"]["render"]
    assert render == {"type": "boolean", "description": FETCH_PAGE_RENDER_OFF_RENDER_DESCRIPTION}
    # Only render's description moves: the names, types and required list stay as snapshot keys read them.
    on = tool_parameters(tool_view)[FETCH_PAGE]
    assert {k: v for k, v in spec["parameters"]["properties"].items() if k != "render"} == {
        k: v for k, v in on["properties"].items() if k != "render"
    }
    assert spec["parameters"]["required"] == on["required"]
    assert env.system_prompt == RENDER_OFF_SYSTEM_PROMPT
    assert "browser automatically" not in env.system_prompt
    assert "PDFs may come back empty or as an error" in env.system_prompt
    assert RENDER_ON_PROMPT_LINE not in env.system_prompt


def test_the_render_off_prompt_changes_only_the_fetch_page_line():
    on_lines, off_lines = SYSTEM_PROMPT.splitlines(), RENDER_OFF_SYSTEM_PROMPT.splitlines()
    assert len(on_lines) == len(off_lines)
    changed = [i for i, (a, b) in enumerate(zip(on_lines, off_lines, strict=True)) if a != b]
    assert [on_lines[i] for i in changed] == [RENDER_ON_PROMPT_LINE.rstrip("\n")]


def test_a_system_prompt_given_is_kept_with_rendering_off():
    assert _env(render_fallback=False, system_prompt="Answer briefly.").system_prompt == "Answer briefly."


def test_the_per_task_registry_follows_rendering_too():
    env = _env(render_fallback=False, job_board_function_filter="per_task")
    for schema in (env.tools_schema_for({}), env.get_tools_schema()):
        spec = next(t["function"] for t in schema if t["function"]["name"] == FETCH_PAGE)
        assert "browser load" not in spec["description"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
