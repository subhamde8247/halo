#!/usr/bin/env python
"""``init_adapter_from``: another run's adapter checkpoint loads into a fresh PEFT model, on two gloo ranks, from the
checkpoint root or a merged checkpoint's ``resume_adapter/``; a directory without an adapter file is refused on every
rank before any copy, so a typo never trains from fresh adapters."""

import os

import pytest
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.checkpoint.adapters import write_adapter_file
from halo.checkpoint.format import RESUME_ADAPTER_DIR, RESUME_ADAPTER_MARKER_FILE
from halo.checkpoint.parallel.adapters import live_adapter_tensors, warm_start_adapters
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG

WORLD = 2


def _lora_model() -> torch.nn.Module:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))


def _saved_value(index: int, shape) -> torch.Tensor:
    return torch.full(tuple(shape), 0.25 + 0.01 * index)


def _write_adapter(model, adapter_dir: str) -> dict[str, torch.Tensor]:
    live = live_adapter_tensors(model)
    saved = {key: _saved_value(i, live[key].shape) for i, key in enumerate(sorted(live))}
    os.makedirs(adapter_dir, exist_ok=True)
    model.peft_config["default"].save_pretrained(adapter_dir)
    write_adapter_file(saved, adapter_dir)
    return saved


def _warm_start_worker(rank: int, checkpoint: str, merged: bool) -> None:
    model = _lora_model()
    if rank == 0:
        adapter_dir = os.path.join(checkpoint, RESUME_ADAPTER_DIR) if merged else checkpoint
        _write_adapter(model, adapter_dir)
        if merged:
            open(os.path.join(checkpoint, RESUME_ADAPTER_MARKER_FILE), "w").close()
    dist.barrier()
    expected = {
        key: _saved_value(i, tensor.shape)
        for i, (key, tensor) in enumerate(sorted(live_adapter_tensors(model).items()))
    }

    loaded = warm_start_adapters(checkpoint, model, is_cp_mode=False)

    assert os.path.dirname(loaded) == (os.path.join(checkpoint, RESUME_ADAPTER_DIR) if merged else checkpoint)
    live = live_adapter_tensors(model)
    stale = [key for key, value in expected.items() if not torch.equal(live[key].detach(), value)]
    assert not stale, f"{len(stale)} adapters kept their initial values, e.g. {stale[:2]}"


@pytest.mark.parametrize("merged", [False, True], ids=["adapter_checkpoint", "merged_with_resume_adapter"])
def test_warm_start_loads_the_saved_adapters(tmp_path, merged):
    run_gloo_ranks(_warm_start_worker, WORLD, str(tmp_path), merged)


def _refusal_worker(rank: int, checkpoint: str) -> None:
    model = _lora_model()
    before = {key: tensor.detach().clone() for key, tensor in live_adapter_tensors(model).items()}
    with pytest.raises(ValueError, match="holds no adapter weight file"):
        warm_start_adapters(checkpoint, model, is_cp_mode=False)
    after = live_adapter_tensors(model)
    assert all(torch.equal(after[key].detach(), value) for key, value in before.items())


def test_a_checkpoint_without_an_adapter_is_refused_on_every_rank(tmp_path):
    run_gloo_ranks(_refusal_worker, WORLD, str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
