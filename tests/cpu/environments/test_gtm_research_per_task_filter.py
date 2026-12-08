"""job_board_function_filter per_task: the row's job_board_function_filter column decides, per episode, whether
search_job_board takes ``function``. A filter-on row's requests carry the schema with it and a filter-off row's the
schema without it, byte for byte the "off" one; a filter-off episode's call with ``function`` is refused; the rollout
actor and the trainer's re-render use the episode's schema. The board and companies are made up; no test reaches the
network."""

import asyncio
import gzip
import json
from types import SimpleNamespace

import pytest

from halo.environments.episodes.episode_keys import CONTEXT_KEY, EPISODE_SLICES_KEY
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts import ray_actors
from halo.environments.tasks.gtm_research.environment import (
    FUNCTION_FILTER_KEY,
    GtmResearchEnvironment,
    function_filter_mode,
    row_function_filter,
)
from halo.environments.tools.definitions import ToolArgumentError
from halo.trainers.grpo.environmental.trajectory_tokenize import TrajectoryTokenizeMixin
from tests.common.repo import REPO_ROOT

SNAPSHOT_DIR = str(REPO_ROOT / "tests/common/gtm_research_snapshot")
JOBS = [
    {
        "id": str(i),
        "title": title,
        "team": None,
        "department": None,
        "location": "London",
        "published": "2026-11-01",
        "updated": None,
        "url": f"https://job-boards.greenhouse.io/quillworks/jobs/{i}",
        "text": "Join us.",
    }
    for i, title in enumerate(["Senior Software Engineer", "Account Executive", "Senior Recruiter"])
]
RECORD = {
    "record_id": "quillworks",
    "company_name": "Quillworks",
    "company_domain": "quillworks.example",
    "provider": "greenhouse",
    "board": {"provider": "greenhouse", "slug": "quillworks", "url": "https://job-boards.greenhouse.io/quillworks"},
    "board_name": "Quillworks",
    "identity": {"status": "match"},
    "snapshot_date": "2026-12-03",
    "total": len(JOBS),
    "jobs": JOBS,
}
GOLD = json.dumps({"function": "swd", "counts": [{"name": "Quillworks", "aliases": [], "count": 1}]})


@pytest.fixture
def frozen_dir(tmp_path):
    directory = tmp_path / "frozen"
    directory.mkdir()
    (directory / "quillworks.json.gz").write_bytes(gzip.compress(json.dumps(RECORD).encode()))
    return directory


def _env(frozen_dir, **kwargs) -> GtmResearchEnvironment:
    return GtmResearchEnvironment(snapshot_dir=SNAPSHOT_DIR, frozen_boards_dir=str(frozen_dir), max_turns=8, **kwargs)


def _row(flag, family="hiring_rank_range"):
    return {"answer": GOLD, "family": family, "task_id": "T-1", "job_board_function_filter": flag}


def _board(schema: list[dict]) -> dict:
    return next(t["function"] for t in schema if t["function"]["name"] == "search_job_board")


def test_the_mode_reads_old_bools_and_rejects_the_rest():
    assert [function_filter_mode(v) for v in (False, True, "off", "on", "per_task")] == [
        "off",
        "on",
        "off",
        "on",
        "per_task",
    ]
    with pytest.raises(ValueError, match="job_board_function_filter must be one of"):
        function_filter_mode("yes")
    assert [row_function_filter({"job_board_function_filter": v}) for v in ("true", "False", "", None, True)] == [
        True,
        False,
        None,
        None,
        True,
    ]
    assert row_function_filter({}) is None
    with pytest.raises(ValueError, match="true, false or empty"):
        row_function_filter({"job_board_function_filter": "maybe"})


def test_each_row_gets_the_schema_of_its_setting(frozen_dir):
    per_task = _env(frozen_dir, job_board_function_filter="per_task")
    off, on = _env(frozen_dir), _env(frozen_dir, job_board_function_filter="on")
    assert per_task.tools_schema_for(_row("true")) == on.get_tools_schema()
    for flag in ("false", "", None):
        assert per_task.tools_schema_for(_row(flag)) == off.get_tools_schema()
    assert "function" in _board(per_task.tools_schema_for(_row("true")))["parameters"]["properties"]
    assert "function" not in _board(per_task.tools_schema_for(_row("false")))["parameters"]["properties"]
    # Outside per_task the row is never read.
    assert off.tools_schema_for(_row("true")) == off.get_tools_schema()
    assert on.tools_schema_for(_row("false")) == on.get_tools_schema()


def test_reset_needs_the_column_and_slices_hiring_rows(frozen_dir):
    env = _env(frozen_dir, job_board_function_filter="per_task")
    with pytest.raises(ValueError, match="add it to context_fields"):
        env.reset(["q"], [{"answer": GOLD, "family": "hiring_rank_range", "task_id": "T-1"}])
    ids, _ = env.reset(["q", "q", "q"], [_row("true"), _row("false"), _row("", family="team_tech")])
    on, off, team = env.get_trajectories(ids)
    assert (on.info[FUNCTION_FILTER_KEY], off.info[FUNCTION_FILTER_KEY], team.info[FUNCTION_FILTER_KEY]) == (
        True,
        False,
        False,
    )
    assert on.info[EPISODE_SLICES_KEY]["hiring_filter"] == "on"
    assert off.info[EPISODE_SLICES_KEY]["hiring_filter"] == "off"
    assert "hiring_filter" not in team.info[EPISODE_SLICES_KEY]
    # Outside per_task nothing is read or stamped.
    plain = _env(frozen_dir)
    ids, _ = plain.reset(["q"], [{"answer": GOLD, "family": "hiring_rank_range", "task_id": "T-1"}])
    assert FUNCTION_FILTER_KEY not in plain.get_trajectories(ids)[0].info


def test_a_filter_off_episode_refuses_function_and_a_filter_on_one_applies_it(frozen_dir):
    env = _env(frozen_dir, job_board_function_filter="per_task")
    ids, _ = env.reset(["q", "q"], [_row("true"), _row("false")])
    on, off = env.get_trajectories(ids)
    tool = env.registry.get("search_job_board")
    args = {"company": "Quillworks", "function": "sales"}
    with pytest.raises(ToolArgumentError, match="unknown argument 'function'"):
        env._admit_tool_call(tool, args, off)
    assert env._admit_tool_call(tool, args, on) == args
    with env._episode_binding(on):
        shown_on = json.loads(env._call_tool("search_job_board", args))
    with env._episode_binding(off):
        shown_off = json.loads(env._call_tool("search_job_board", {"company": "Quillworks"}))
    assert shown_on["matched_function"] == 1 and shown_on["jobs"][0]["title"] == "Account Executive"
    assert "matched_function" not in shown_off
    assert shown_off == json.loads(_env(frozen_dir)._call_tool("search_job_board", {"company": "Quillworks"}))


def test_the_rollout_actor_sends_the_rows_schema(frozen_dir):
    cls = ray_actors.EnvironmentActor.__ray_metadata__.modified_class
    sent = {}
    for flag in ("true", "false"):
        actor = cls.__new__(cls)
        config = {
            "snapshot_dir": SNAPSHOT_DIR,
            "frozen_boards_dir": str(frozen_dir),
            "max_turns": 2,
            "job_board_function_filter": "per_task",
        }
        actor.__init__(actor_id=0, env_type="gtm_research", env_config=config)
        payloads = []

        async def fake_generate(client, url, messages, cfg, reasoning_effort=None, uses_tools=True, tools=None):
            payloads.append(actor._build_payload(messages, cfg, reasoning_effort, uses_tools, tools))
            text = json.dumps({"ranking": [{"company": "Quillworks", "count": 1}]})
            return ray_actors.TurnGeneration(text=text, tool_calls=[], reasoning="", tokens=3, finish_reason="stop")

        actor._http_client = None
        actor._generate = fake_generate
        result = asyncio.run(actor.run_episode("q", _row(flag), "http://x", RolloutConfig(max_tokens=64)))
        assert result.error is None
        sent[flag] = _board(payloads[0]["tools"])["parameters"]["properties"]
    assert "function" in sent["true"] and "function" not in sent["false"]


def test_the_trainer_rerenders_with_the_episodes_schema(frozen_dir):
    env = _env(frozen_dir, job_board_function_filter="per_task")
    stub = SimpleNamespace(_rollout_env=env, _tools_schema=env.get_tools_schema())
    on = SimpleNamespace(info={CONTEXT_KEY: _row("true")})
    off = SimpleNamespace(info={CONTEXT_KEY: _row("false")})
    assert TrajectoryTokenizeMixin._episode_tools_kwargs(stub, on) == {}
    assert TrajectoryTokenizeMixin._episode_tools_kwargs(stub, off) == {"tools": env.tools_schema_for(_row("false"))}
    assert TrajectoryTokenizeMixin._episode_tools_kwargs(stub, None) == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
