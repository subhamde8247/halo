"""gtm_grpo_onebox.py's --env-set and its mixed kinds: --env-set patches the recipe's environment_kwargs in the run's
config.yaml, refuses a key the environment does not take and progress_credit on an eval-only kind, and a plan without
it stays the plan it was before the flag existed."""

import inspect
import sys

import pytest
import yaml

from halo.environments.tasks.gtm_research.environment import GtmResearchEnvironment
from tests.common.repo import REPO_ROOT

pytest.importorskip("modal")
sys.path.insert(0, str(REPO_ROOT / "examples/grpo/environmental/gtm-research/modal"))
import gtm_grpo_onebox as box  # noqa: E402

TTFS_RUN = "gtm-modal-ttfs-1210-2029-7b41"
PLAN_KEYS = {
    "kind", "run_name", "recipe", "servers", "init_only", "local_frozen_boards", "overrides", "wall_cap_min",
    "max_model_len", "expect_transport", "whitecircle", "resume",
}  # fmt: skip


def plan(kind, env_set="", **resume):
    return box.build_plan(kind, box.DEFAULT_CAPS[kind], box.DEFAULT_MAX_MODEL_LEN, "", "", env_set=env_set, **resume)


@pytest.mark.parametrize(
    "kind",
    ["ttfs_eval", "main_eval", "ttfs", "main", "mixed", "mixed_eval", "discovery", "discovery2", "discovery_eval"],
)
def test_a_plan_without_the_flag_is_unchanged(kind):
    assert set(plan(kind)) == PLAN_KEYS


def test_the_accepted_keys_are_the_constructors_parameters():
    taken = set()
    for owner in GtmResearchEnvironment.__mro__:
        if "__init__" in vars(owner) and owner is not object:
            taken.update(inspect.signature(vars(owner)["__init__"]).parameters)
    taken -= {"self", "args", "kwargs", *box.ENV_KWARG_INTERNAL}
    assert box.environment_parameters() == frozenset(taken)
    assert "clean_replayed_reasoning" in taken


def test_items_split_at_top_level_commas_and_keep_yaml_text():
    found = plan("ttfs", "clean_replayed_reasoning=true, count_near_shown=[hiring_rank_tied, hiring_rank_range_tied]")
    assert found["env_set"] == {
        "clean_replayed_reasoning": "true",
        "count_near_shown": "[hiring_rank_tied, hiring_rank_range_tied]",
    }
    assert found["kind"] == "ttfs" and found["overrides"] == [box.BLACKWELL_ATTN]


def test_a_warm_start_eval_takes_it():
    found = plan(
        "ttfs_eval", "clean_replayed_reasoning=true", resume_run=TTFS_RUN, resume_checkpoint="checkpoint-125",
        warm_start=True,
    )  # fmt: skip
    assert found["env_set"] == {"clean_replayed_reasoning": "true"}
    assert found["resume"] == {"run": TTFS_RUN, "checkpoint": "checkpoint-125", "mode": "warm"}


@pytest.mark.parametrize(
    ("kind", "text", "message"),
    [
        ("ttfs_eval", "bogus_key=1", "not an environment_kwargs key"),
        ("ttfs_eval", "tool_registry=x", "not an environment_kwargs key"),
        ("ttfs_eval", "clean_replayed_reasoning", "key=value"),
        ("ttfs_eval", "clean_replayed_reasoning=true,clean_replayed_reasoning=false", "twice"),
        ("ttfs_eval", "count_near_shown=[a, b", "unbalanced"),
        ("init", "clean_replayed_reasoning=true", "runs no environment"),
        *((kind, "progress_credit={funding_screen: 0.1}", "plain score") for kind in sorted(box.EVAL_ONLY_KINDS)),
        *(
            (kind, f"{key}=0.1", "plain score")
            for kind in sorted(box.EVAL_ONLY_KINDS)
            for key in (
                "discovery_weight",
                "padding_penalty",
                "repeat_penalty",
                "refetch_penalty",
                "refetch_penalty_cap",
            )
        ),
        *((kind, "padding_penalty_by_rule={open_stack: 0.05}", "plain score") for kind in sorted(box.EVAL_ONLY_KINDS)),
    ],
)
def test_refused(kind, text, message):
    with pytest.raises(SystemExit, match=message):
        box.parse_env_set(kind, box.KIND_RECIPES.get(kind, box.RECIPE), text)


def test_progress_credit_is_taken_on_a_training_kind():
    assert plan("mixed", "progress_credit={funding_screen: 0.2}")["env_set"] == {
        "progress_credit": "{funding_screen: 0.2}"
    }


def test_the_training_terms_are_taken_on_a_training_kind():
    text = (
        "discovery_weight=0.3, padding_penalty=0.02, padding_penalty_cap=0.2, repeat_penalty=0.02, "
        "padding_penalty_by_rule={open_stack: 0.05}, refetch_penalty=0.02, refetch_penalty_cap=0.2"
    )
    assert plan("mixed", text)["env_set"] == {
        "discovery_weight": "0.3",
        "padding_penalty": "0.02",
        "padding_penalty_cap": "0.2",
        "repeat_penalty": "0.02",
        "padding_penalty_by_rule": "{open_stack: 0.05}",
        "refetch_penalty": "0.02",
        "refetch_penalty_cap": "0.2",
    }


def test_the_container_lays_yaml_values_over_the_recipe():
    config = yaml.safe_load((REPO_ROOT / box.MIXED_RECIPE).read_text(encoding="utf-8"))
    before = dict(config["environment_kwargs"])
    lines = box.apply_env_set(
        config,
        {"clean_replayed_reasoning": "true", "count_near_shown": "[hiring_rank_tied]", "hiring_near_credit": "0.5"},
    )
    kwargs = config["environment_kwargs"]
    assert kwargs["clean_replayed_reasoning"] is True
    assert kwargs["count_near_shown"] == ["hiring_rank_tied"]
    assert kwargs["hiring_near_credit"] == 0.5
    assert {
        k: v
        for k, v in kwargs.items()
        if k not in {"clean_replayed_reasoning", "count_near_shown", "hiring_near_credit"}
    } == {k: v for k, v in before.items() if k not in {"count_near_shown", "hiring_near_credit"}}
    assert lines[0] == "clean_replayed_reasoning: '<unset>' -> True"
    untouched = {"a": 1}
    assert box.apply_env_set(untouched, {}) == [] and untouched == {"a": 1}


def test_the_mixed_kinds():
    assert box.KIND_RECIPES["mixed"] == box.MIXED_RECIPE and box.KIND_RECIPES["mixed_eval"] == box.MIXED_EVAL_RECIPE
    assert "mixed_eval" in box.EVAL_ONLY_KINDS and "mixed" not in box.EVAL_ONLY_KINDS
    assert box.SCORED_BY_KIND["mixed"] == "mixed_eval"
    assert box.KIND_GPUS["mixed"] == "B300:5" and box.KIND_GPUS["mixed_eval"] == "B300:2"
    assert box.KIND_CPUS["mixed_eval"] == 64
    for kind in ("mixed", "mixed_eval"):
        assert box.DEFAULT_CAPS[kind] + box.STOP_GRACE_MIN <= box.KIND_TIMEOUT_MIN[kind]
    # A step's episodes on 4 trainer ranks: all 8 tasks of a schedule round x 8 samples.
    found = plan("mixed", resume_run=TTFS_RUN, resume_checkpoint="checkpoint-150", warm_start=True)
    assert box.episodes_per_step(found, 4) == (64, 8)
    assert box.recipe_int(found["recipe"], found["overrides"], "max_steps", 0) == 50
    assert found["resume"]["mode"] == "warm"
    with pytest.raises(SystemExit, match="add --warm-start"):
        plan("mixed_eval", resume_run=TTFS_RUN)


def test_the_mixed_eval_rounds_hold_whole_task_groups():
    recipe = box.MIXED_EVAL_RECIPE
    per_round = box.recipe_int(recipe, [], "eval_rollout_batch_size", 0)
    samples = box.recipe_int(recipe, [], "num_generations_eval", 1)
    assert samples == 3 and per_round % samples == 0
    assert -(-169 * samples // per_round) in (2, 3)


MIXED_RUN = "gtm-modal-mixed-1211-0044-0ea2"
TRAINING_TERMS = ("discovery_weight", "padding_penalty", "padding_penalty_cap", "repeat_penalty", "repeat_penalty_cap")


def environment_kwargs(recipe):
    return yaml.safe_load((REPO_ROOT / recipe).read_text(encoding="utf-8"))["environment_kwargs"]


def test_the_discovery_kinds():
    assert box.KIND_RECIPES["discovery"] == box.DISCOVERY_RECIPE
    assert box.KIND_RECIPES["discovery_eval"] == box.DISCOVERY_EVAL_RECIPE
    assert "discovery_eval" in box.EVAL_ONLY_KINDS and "discovery" not in box.EVAL_ONLY_KINDS
    assert box.SCORED_BY_KIND["discovery"] == "discovery_eval"
    assert box.KIND_GPUS["discovery"] == "B300:5" and box.KIND_GPUS["discovery_eval"] == "B300:2"
    assert box.KIND_CPUS["discovery_eval"] == 64
    for kind in ("discovery", "discovery_eval"):
        assert box.DEFAULT_CAPS[kind] + box.STOP_GRACE_MIN <= box.KIND_TIMEOUT_MIN[kind] <= box.MODAL_MAX_TIMEOUT_MIN
    found = plan("discovery", resume_run=MIXED_RUN, resume_checkpoint="checkpoint-45", warm_start=True)
    assert found["resume"] == {"run": MIXED_RUN, "checkpoint": "checkpoint-45", "mode": "warm"}
    assert box.episodes_per_step(found, 4) == (64, 8)
    assert box.recipe_int(found["recipe"], found["overrides"], "max_steps", 0) == 150
    assert box.recipe_int(found["recipe"], found["overrides"], "save_steps", 0) == 5
    assert plan("discovery_eval", resume_run=MIXED_RUN, resume_checkpoint="checkpoint-45", warm_start=True)["resume"]
    with pytest.raises(SystemExit, match="add --warm-start"):
        plan("discovery_eval", resume_run=MIXED_RUN)
    for kind in ("discovery_eval",):
        for key in ("discovery_weight", "padding_penalty", "repeat_penalty", "progress_credit"):
            with pytest.raises(SystemExit, match="plain score"):
                box.parse_env_set(kind, box.KIND_RECIPES[kind], f"{key}=0.1")


def test_the_discovery_recipe_is_the_mixed_run_plus_the_training_terms():
    mixed, found = environment_kwargs(box.MIXED_RECIPE), environment_kwargs(box.DISCOVERY_RECIPE)
    assert found["progress_credit"] == {"team_tech_norm": mixed["progress_credit"]["team_tech_norm"]}
    assert {key: found[key] for key in TRAINING_TERMS} == {
        "discovery_weight": 0.5,
        "padding_penalty": 0.02,
        "padding_penalty_cap": 0.2,
        "repeat_penalty": 0.01,
        "repeat_penalty_cap": 0.1,
    }
    # The mixed run turned clean_replayed_reasoning on with --env-set, and the discovery recipes fit job-board pages
    # under the observation cap; every other setting is the mixed recipe's.
    assert found["clean_replayed_reasoning"] is True
    assert found["fit_job_board_pages"] is True and "fit_job_board_pages" not in mixed
    differ = {"progress_credit", "clean_replayed_reasoning", "fit_job_board_pages", "snapshot_dir", *TRAINING_TERMS}
    assert {k: v for k, v in found.items() if k not in differ} == {k: v for k, v in mixed.items() if k not in differ}
    eval_kwargs = environment_kwargs(box.DISCOVERY_EVAL_RECIPE)
    assert not {"progress_credit", *TRAINING_TERMS} & set(eval_kwargs)
    assert eval_kwargs["clean_replayed_reasoning"] is True
    mixed_eval = environment_kwargs(box.MIXED_EVAL_RECIPE)
    assert eval_kwargs["fit_job_board_pages"] is True and "fit_job_board_pages" not in mixed_eval
    differ = {"clean_replayed_reasoning", "fit_job_board_pages", "snapshot_dir"}
    assert {k: v for k, v in eval_kwargs.items() if k not in differ} == {
        k: v for k, v in mixed_eval.items() if k not in differ
    }


def test_the_discovery_eval_rounds_hold_whole_task_groups():
    recipe = box.DISCOVERY_EVAL_RECIPE
    per_round = box.recipe_int(recipe, [], "eval_rollout_batch_size", 0)
    samples = box.recipe_int(recipe, [], "num_generations_eval", 1)
    assert samples == 3 and per_round % samples == 0
    rounds = -(-box.DISCOVERY_EVAL_TASKS * samples // per_round)
    assert rounds == 4 and box.DEFAULT_CAPS["discovery_eval"] >= box.DEFAULT_CAPS["mixed_eval"] * rounds / 3


DISCOVERY2_TERMS = {
    "repeat_penalty": 0.03,
    "repeat_penalty_cap": 0.3,
    "refetch_penalty": 0.02,
    "refetch_penalty_cap": 0.2,
    "padding_penalty_by_rule": {"open_stack": 0.05},
    "padding_penalty_cap": 0.3,
}


def test_the_discovery2_kind_is_discoverys_launch_scored_by_discovery_eval():
    assert box.KIND_RECIPES["discovery2"] == box.DISCOVERY2_RECIPE and "discovery2" not in box.EVAL_ONLY_KINDS
    assert box.SCORED_BY_KIND["discovery2"] == "discovery_eval"
    for table in (box.KIND_GPUS, box.DEFAULT_CAPS, box.KIND_TIMEOUT_MIN, box.FULL_COVERAGE_TASKS):
        assert table["discovery2"] == table["discovery"]
    assert "discovery2" in box.KINDS and "discovery2" not in box.KIND_CPUS
    found = plan("discovery2", resume_run=MIXED_RUN, resume_checkpoint="checkpoint-45", warm_start=True)
    assert found["resume"] == {"run": MIXED_RUN, "checkpoint": "checkpoint-45", "mode": "warm"}
    assert box.episodes_per_step(found, 4) == (64, 8)
    assert box.recipe_int(found["recipe"], found["overrides"], "max_steps", 0) == 100
    assert box.recipe_int(found["recipe"], found["overrides"], "save_steps", 0) == 5
    # discovery_eval warm-starts from a discovery2 run's checkpoint as from any run's.
    scored = plan("discovery_eval", resume_run="gtm-modal-discovery2-run", resume_checkpoint="checkpoint-50",
                  warm_start=True)  # fmt: skip
    assert scored["resume"] == {"run": "gtm-modal-discovery2-run", "checkpoint": "checkpoint-50", "mode": "warm"}
    assert scored["recipe"] == box.DISCOVERY_EVAL_RECIPE


def test_the_discovery2_recipe_is_the_discovery_recipe_plus_the_named_terms():
    base = yaml.safe_load((REPO_ROOT / box.DISCOVERY_RECIPE).read_text(encoding="utf-8"))
    found = yaml.safe_load((REPO_ROOT / box.DISCOVERY2_RECIPE).read_text(encoding="utf-8"))
    assert found["max_steps"] == 100 and base["max_steps"] == 150
    assert found["output_dir"] == base["output_dir"].replace("-discovery-", "-discovery2-")
    top = {"max_steps", "output_dir", "environment_kwargs"}
    assert {k: v for k, v in found.items() if k not in top} == {k: v for k, v in base.items() if k not in top}
    kwargs, base_kwargs = found["environment_kwargs"], base["environment_kwargs"]
    assert {key: kwargs[key] for key in DISCOVERY2_TERMS} == DISCOVERY2_TERMS
    assert {k: v for k, v in kwargs.items() if k not in DISCOVERY2_TERMS} == {
        k: v for k, v in base_kwargs.items() if k not in DISCOVERY2_TERMS
    }
