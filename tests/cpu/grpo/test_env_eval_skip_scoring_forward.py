#!/usr/bin/env python
"""``eval_skip_scoring_forward`` scores an eval round from its rollouts alone: no recompute, reference or loss forward
runs, while rewards, rollout metrics and the completions record come out as they do with the forwards on. Train rounds
and the option's default keep every forward."""

import contextlib
import dataclasses
import types

import pytest
import torch
from transformers import TrainingArguments

from halo.trainers.grpo.environmental.environmental_rules import reject_unscored_eval_reads
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.objective.logratio import LOGRATIO_MEAN_KEY
from tests.common.env_grpo_batch import batch_host, build, episode, row

_SAMPLED = -1.0
_POLICY = torch.tensor([[_SAMPLED - 0.5, _SAMPLED], [_SAMPLED, _SAMPLED]])


class _Forwards:
    """The trainer's scoring forwards, counted; each returns the stub policy's log-probs."""

    def __init__(self) -> None:
        self.policy = 0
        self.reference = 0

    def score(self, model, ids, mask, keep, compute_entropy):
        self.policy += 1
        return _POLICY, None, None

    def score_reference(self, ids, mask, keep, order, plan=None):
        self.reference += 1
        return _POLICY.clone()


def _round(*, training: bool, skip: bool):
    """A solve and a failure of one group, IS-corrected with a KL reference; returns the host, its batch and the
    forwards it ran."""
    rows = [row([6, 7], sampling=[_SAMPLED, _SAMPLED]), row([8, 9], sampling=[_SAMPLED, _SAMPLED])]
    host = batch_host(rows, _POLICY, training=training, is_correction=True, beta=0.04, save_completions=True)
    host.async_config = dataclasses.replace(host.async_config, eval_skip_scoring_forward=skip)
    forwards = _Forwards()
    host._get_per_token_logps_and_entropies = forwards.score
    host._compute_ref_logps = forwards.score_reference
    host._is_tp_follower = lambda: False
    host._completion_logs_mode = None
    batch = build(host, [episode(1.0), episode(0.0)])
    return host, batch, forwards


def _completion_record(host) -> dict:
    return {
        "rewards": list(host._logs["rewards"]["environment_reward"]),
        "advantages": list(host._logs["advantages"]),
        "extra": {key: list(values) for key, values in host._logs["extra"].items()},
        "prompts": list(host._logs["prompt"]),
    }


def test_by_default_an_eval_round_runs_both_scoring_forwards():
    host, batch, forwards = _round(training=False, skip=False)
    assert (forwards.policy, forwards.reference) == (1, 1)
    assert LOGRATIO_MEAN_KEY in host._metrics["eval"]
    assert batch["ref_per_token_logps"] is not None


def test_the_skip_runs_no_eval_forward_and_keeps_rewards_and_completions():
    scored, _, _ = _round(training=False, skip=False)
    host, batch, forwards = _round(training=False, skip=True)
    assert (forwards.policy, forwards.reference) == (0, 0), "an eval round under the skip ran a scoring forward"
    logged = host._metrics["eval"]
    for key in ("reward", "reward_std", "reward/within_group_std"):
        assert logged[key] == scored._metrics["eval"][key], key
    assert LOGRATIO_MEAN_KEY not in logged
    assert not any(key.startswith("logps/") for key in logged)
    assert _completion_record(host) == _completion_record(scored)
    assert len(host._logs["prompt"]) == 2, "the completions record lost its rows"
    assert host._logs["advantages"][0] > 0 > host._logs["advantages"][1]
    assert batch["ref_per_token_logps"] is None and batch["old_per_token_logps"] is None


def test_the_skip_leaves_a_train_round_scored():
    host, _, forwards = _round(training=True, skip=True)
    assert (forwards.policy, forwards.reference) == (1, 1)
    assert LOGRATIO_MEAN_KEY in host._metrics["train"]


class _PredictionHost(DistributedAsyncEnvironmentalGRPOTrainer):
    """The real ``prediction_step`` over a round build and a loss forward that only count their calls."""

    def __init__(self, skip: bool) -> None:
        self.async_config = types.SimpleNamespace(eval_skip_scoring_forward=skip)
        self.accelerator = types.SimpleNamespace(device=torch.device("cpu"))
        self._pp_runner = None
        self.built = 0
        self.loss_forwards = 0

    def _prepare_inputs(self, generation_batch):
        self.built += 1
        return {"rows": generation_batch}

    def compute_loss_context_manager(self):
        return contextlib.nullcontext()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self.loss_forwards += 1
        return torch.tensor(2.5)


@pytest.mark.parametrize(("skip", "loss", "loss_forwards"), [(False, 2.5, 1), (True, 0.0, 0)], ids=["off", "skip"])
def test_prediction_step_builds_the_round_and_runs_the_loss_forward_only_without_the_skip(skip, loss, loss_forwards):
    host = _PredictionHost(skip)
    out_loss, logits, labels = host.prediction_step(None, ["row"], prediction_loss_only=True)
    assert host.built == 1, "the round must still be rolled out, graded and logged"
    assert host.loss_forwards == loss_forwards
    assert out_loss.item() == loss and out_loss.dim() == 0
    assert logits is None and labels is None


def _args(tmp_path, **overrides) -> TrainingArguments:
    return TrainingArguments(output_dir=str(tmp_path), report_to="none", **overrides)


_SKIP = types.SimpleNamespace(eval_skip_scoring_forward=True)


def test_the_skip_passes_beside_a_rollout_metric_and_off_it_reads_nothing(tmp_path):
    reject_unscored_eval_reads(_args(tmp_path, eval_on_start=True), _SKIP)
    reject_unscored_eval_reads(
        _args(tmp_path, eval_strategy="steps", metric_for_best_model="eval_reward", load_best_model_at_end=True),
        _SKIP,
    )
    reject_unscored_eval_reads(_args(tmp_path), types.SimpleNamespace(eval_skip_scoring_forward=False))


@pytest.mark.parametrize(
    "overrides",
    [
        {"eval_strategy": "steps", "load_best_model_at_end": True},
        {"eval_on_start": True, "metric_for_best_model": "eval_loss"},
        {"eval_on_start": True, "metric_for_best_model": "entropy"},
        {"eval_on_start": True, "metric_for_best_model": "eval_sampling/logratio_mean"},
    ],
    ids=["best-model-defaults-to-loss", "eval-loss", "loss-time-metric", "importance-sampling-metric"],
)
def test_the_skip_is_refused_beside_a_best_model_metric_it_never_measures(tmp_path, overrides):
    with pytest.raises(ValueError, match="metric_for_best_model"):
        reject_unscored_eval_reads(_args(tmp_path, **overrides), _SKIP)


def test_the_skip_is_refused_in_a_run_that_never_evaluates(tmp_path):
    with pytest.raises(ValueError, match="never evaluates"):
        reject_unscored_eval_reads(_args(tmp_path), _SKIP)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
