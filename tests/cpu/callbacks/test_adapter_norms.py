#!/usr/bin/env python
"""AdapterNormCallback: which parameters count as LoRA matrices and of which kind, the norms on a real PEFT model,
and the same norms when the matrices are FSDP-style shards, replicas and plain tensors across gloo ranks."""

import math
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from halo.callbacks.adapter_norms import (
    ATTENTION,
    EXPERT,
    OTHER,
    AdapterNormCallback,
    lora_matrix,
    module_kind,
    product_norm,
)
from tests.common.gloo import run_gloo_ranks


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(6, 5, bias=False)


class _Experts(nn.Module):
    """The native grouped expert adapter's names: ``gate_up_proj_lora_A`` ``[E, K, r]``, ``_lora_B`` ``[E, r, N]``."""

    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(2, 6, 4), requires_grad=False)
        self.gate_up_proj_lora_A = nn.Parameter(torch.randn(2, 6, 3))
        self.gate_up_proj_lora_B = nn.Parameter(torch.zeros(2, 3, 4))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = _Experts()


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = _Mlp()


class _Tiny(nn.Module):
    def __init__(self, layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList(_Layer() for _ in range(layers))


def peft_model() -> nn.Module:
    torch.manual_seed(0)
    model = get_peft_model(_Tiny(), LoraConfig(r=3, lora_alpha=6, target_modules=["q_proj"]))
    # The expert adapter is the model's own, not PEFT's; get_peft_model froze it.
    for layer in model.base_model.model.layers:
        layer.mlp.experts.gate_up_proj_lora_A.requires_grad_(True)
        layer.mlp.experts.gate_up_proj_lora_B.requires_grad_(True)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn_like(param))
    return model


def _expected(model: nn.Module) -> dict[str, float]:
    named = dict(model.named_parameters())
    b = {n: p.detach() for n, p in named.items() if "lora_B" in n}
    attention = [p for n, p in b.items() if "self_attn" in n]
    expert = [p for n, p in b.items() if "experts" in n]
    norms = [p.norm().item() for p in b.values()]
    first = "base_model.model.layers.0.self_attn.q_proj"
    pair = named[f"{first}.lora_B.default.weight"].detach() @ named[f"{first}.lora_A.default.weight"].detach()
    return {
        "adapter/lora_B_norm": math.sqrt(sum(p.square().sum().item() for p in b.values())),
        "adapter/lora_B_norm_sum": sum(norms),
        "adapter/lora_B_norm_mean": sum(norms) / len(norms),
        "adapter/lora_B_modules": float(len(norms)),
        "adapter/lora_B_norm/attention": math.sqrt(sum(p.square().sum().item() for p in attention)),
        "adapter/lora_B_norm/expert": math.sqrt(sum(p.square().sum().item() for p in expert)),
        "adapter/lora_BA_norm/layers.0.self_attn.q_proj": pair.norm().item(),
    }


@pytest.mark.parametrize(
    ("name", "matrix", "kind"),
    [
        ("base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight", "lora_B", ATTENTION),
        ("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight", "lora_A", ATTENTION),
        ("model.layers.3.mlp.experts.gate_up_proj_lora_B", "lora_B", EXPERT),
        ("model.layers.3.mlp.experts.lora_A.default.weight", "lora_A", EXPERT),
        # gpt-oss at EP=1: the grouped expert adapters sit on the MLP, with no experts in the path.
        ("base_model.model.model.layers.3.mlp.gate_proj_gmm_lora_B", "lora_B", EXPERT),
        ("base_model.model.model.layers.3.mlp.up_proj_gmm_lora_A", "lora_A", EXPERT),
        ("base_model.model.model.layers.3.mlp.down_proj_lora_B", "lora_B", EXPERT),
        ("base_model.model.model.layers.3.mlp.down_proj_bias", None, OTHER),
        ("model.lm_head.lora_B.default.weight", "lora_B", OTHER),
        ("model.layers.0.self_attn.q_proj.base_layer.weight", None, ATTENTION),
        ("model.layers.0.self_attn.sinks", None, ATTENTION),
    ],
)
def test_lora_matrices_and_their_module_kind_come_from_the_name(name, matrix, kind):
    assert lora_matrix(name) == matrix
    assert module_kind(name) == kind


def test_norms_on_a_peft_model_match_the_matrices():
    model = peft_model()
    metrics = AdapterNormCallback(every_n_steps=1).measure(model)
    for key, value in _expected(model).items():
        assert metrics[key] == pytest.approx(value, rel=1e-5), key
    # The first and last attention modules carry a product; the middle one does not.
    assert {k for k in metrics if k.startswith("adapter/lora_BA_norm/")} == {
        "adapter/lora_BA_norm/layers.0.self_attn.q_proj",
        "adapter/lora_BA_norm/layers.2.self_attn.q_proj",
    }
    assert metrics["adapter/lora_A_norm"] > 0 and metrics["adapter/norm_time_s"] >= 0


def test_zero_initialised_b_reads_zero_and_frozen_matrices_are_left_out():
    torch.manual_seed(0)
    model = get_peft_model(_Tiny(), LoraConfig(r=3, lora_alpha=6, target_modules=["q_proj"]))
    metrics = AdapterNormCallback(every_n_steps=1).measure(model)
    assert metrics["adapter/lora_B_norm"] == 0.0
    assert metrics["adapter/lora_BA_norm/layers.0.self_attn.q_proj"] == 0.0
    # get_peft_model froze the model's own expert adapter, so only the 3 PEFT modules count.
    assert metrics["adapter/lora_B_modules"] == 3.0
    assert "adapter/lora_B_norm/expert" not in metrics


def test_product_norm_is_the_norm_of_the_product():
    a, b = torch.randn(4, 9), torch.randn(7, 4)
    assert product_norm(a, b) == pytest.approx((b @ a).norm().item(), rel=1e-5)


def test_the_callback_measures_every_n_steps_and_hands_the_keys_to_the_next_log():
    model = peft_model()
    callback = AdapterNormCallback(every_n_steps=2)
    logs: dict[str, float] = {}
    callback.on_step_end(None, SimpleNamespace(global_step=1), None, model=model)
    callback.on_log(None, None, None, logs=logs)
    assert logs == {}
    callback.on_step_end(None, SimpleNamespace(global_step=2), None, model=model)
    callback.on_log(None, None, None, logs=logs)
    assert logs["adapter/lora_B_norm"] == pytest.approx(_expected(model)["adapter/lora_B_norm"], rel=1e-5)
    with pytest.raises(ValueError, match="every_n_steps"):
        AdapterNormCallback(every_n_steps=0)


def _sharded_rank(rank: int, b_rows: list[list[float]], a_rows: list[list[float]], expected: dict[str, float]):
    """Rank-local view of one attention pair, B sharded over the mesh (FSDP2's Shard(0)) and A replicated, plus a plain
    expert B every rank holds whole: the norms must match the unsharded ones."""
    mesh = init_device_mesh("cpu", (2,))
    model = nn.Module()
    q_proj = nn.Module()
    attn = nn.Module()
    layer = nn.Module()
    q_proj.lora_B = nn.ParameterDict(
        {"default": nn.Parameter(distribute_tensor(torch.tensor(b_rows), mesh, [Shard(0)]))}
    )
    q_proj.lora_A = nn.ParameterDict(
        {"default": nn.Parameter(distribute_tensor(torch.tensor(a_rows), mesh, [Replicate()]))}
    )
    attn.q_proj = q_proj
    layer.self_attn = attn
    layer.experts = nn.Module()
    layer.experts.gate_up_proj_lora_B = nn.Parameter(torch.full((2, 3), 2.0))
    model.layers = nn.ModuleList([layer])
    metrics = AdapterNormCallback(every_n_steps=1).measure(model)
    for key, value in expected.items():
        assert metrics[key] == pytest.approx(value, rel=1e-5), (rank, key, metrics[key], value)


def test_shards_replicas_and_plain_tensors_count_once_across_ranks():
    b = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    a = torch.arange(15, dtype=torch.float32).reshape(3, 5) / 7
    expert = torch.full((2, 3), 2.0)
    expected = {
        "adapter/lora_B_norm": math.sqrt(b.square().sum().item() + expert.square().sum().item()),
        "adapter/lora_B_norm/attention": b.norm().item(),
        "adapter/lora_B_norm/expert": expert.norm().item(),
        "adapter/lora_A_norm": a.norm().item(),
        "adapter/lora_BA_norm/layers.0.self_attn.q_proj": (b @ a).norm().item(),
    }
    run_gloo_ranks(_sharded_rank, 2, b.tolist(), a.tolist(), expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
