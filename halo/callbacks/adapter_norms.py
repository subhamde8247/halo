"""LoRA adapter movement (``adapter/*``): Frobenius norms of the adapter matrices after the optimizer step. B starts at
zero, so ``||B||`` and ``||B·A||`` say how far the adapter has moved from the base model, by module kind."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from transformers import TrainerCallback

from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import get_global_world_size, has_process_group

logger = logging.getLogger(__name__)

LORA_A = "lora_A"
LORA_B = "lora_B"
# Module kinds the norms split by, read off the parameter name.
ATTENTION = "attention"
EXPERT = "expert"
OTHER = "other"


@dataclass(frozen=True)
class AdapterParam:
    name: str
    matrix: str  # LORA_A or LORA_B
    kind: str  # ATTENTION, EXPERT or OTHER
    param: torch.Tensor


def lora_matrix(name: str) -> str | None:
    """``lora_A`` or ``lora_B`` for a LoRA parameter, PEFT's (``q_proj.lora_B.default.weight``) or the native expert
    adapter's (``experts.gate_up_proj_lora_B``); ``None`` for anything else."""
    for matrix in (LORA_B, LORA_A):
        if f".{matrix}." in f".{name}." or name.endswith(f"_{matrix}"):
            return matrix
    return None


def module_kind(name: str) -> str:
    """The module kind a parameter belongs to. A native grouped expert adapter (``<weight>_lora_A`` / ``_lora_B``) is
    an expert one wherever it hangs: gpt-oss's EP MoE layer registers it on the MLP itself
    (``mlp.gate_proj_gmm_lora_B``, ``mlp.down_proj_lora_A``), with no ``experts`` in the path."""
    parts = name.split(".")
    if parts[-1].endswith((f"_{LORA_A}", f"_{LORA_B}")):
        return EXPERT
    if any(part == "experts" or part.startswith("experts_") for part in parts):
        return EXPERT
    if any("attn" in part or "attention" in part for part in parts):
        return ATTENTION
    return OTHER


def adapter_params(named_parameters: Iterable[tuple[str, torch.Tensor]]) -> list[AdapterParam]:
    """The trainable LoRA matrices, in model order (identical on every rank, which the collectives rely on)."""
    found = []
    for name, param in named_parameters:
        matrix = lora_matrix(name)
        if matrix is not None and param.requires_grad:
            found.append(AdapterParam(name, matrix, module_kind(name), param))
    return found


def replica_count(param: torch.Tensor, world_size: int) -> int:
    """Ranks holding each element of ``param``: a DTensor's replicate dims times the ranks outside its mesh; a plain
    tensor is taken as held whole by every rank, which holds without expert or pipeline parallelism."""
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        replicated = math.prod(mesh.size(dim) for dim, p in enumerate(param.placements) if p.is_replicate())
        return max(1, world_size // mesh.size()) * replicated
    return world_size


def local_square_sums(params: list[AdapterParam], world_size: int) -> torch.Tensor:
    """Each parameter's local sum of squares divided by its replica count, so a SUM all-reduce gives the global sum
    of squares of every parameter."""
    sums = [to_local(p.param.detach()).float().square().sum() / replica_count(p.param, world_size) for p in params]
    return torch.stack(sums)


def product_norm(lora_a: torch.Tensor, lora_b: torch.Tensor) -> float:
    """``||B @ A||_F`` of a 2-D pair (A ``[r, in]``, B ``[out, r]``) through the ``r x r`` Grams, never the full
    product: ``||BA||^2 = sum((B^T B) * (A A^T))``."""
    a = lora_a.float()
    b = lora_b.float()
    return float((b.T @ b * (a @ a.T)).sum().clamp(min=0).sqrt())


def norm_metrics(params: list[AdapterParam], square_sums: torch.Tensor) -> dict[str, float]:
    """``square_sums`` are the global per-parameter sums of squares, aligned with ``params``."""
    values = square_sums.double().cpu().tolist()
    metrics: dict[str, float] = {}
    for matrix in (LORA_B, LORA_A):
        picked = [(p.kind, v) for p, v in zip(params, values, strict=True) if p.matrix == matrix]
        if not picked:
            continue
        norms = [math.sqrt(v) for _, v in picked]
        metrics[f"adapter/{matrix}_norm"] = math.sqrt(sum(v for _, v in picked))
        metrics[f"adapter/{matrix}_norm_sum"] = sum(norms)
        metrics[f"adapter/{matrix}_norm_mean"] = sum(norms) / len(norms)
        if matrix == LORA_B:
            metrics[f"adapter/{matrix}_modules"] = float(len(norms))
        for kind in (ATTENTION, EXPERT, OTHER):
            kind_values = [v for k, v in picked if k == kind]
            if kind_values:
                metrics[f"adapter/{matrix}_norm/{kind}"] = math.sqrt(sum(kind_values))
                metrics[f"adapter/{matrix}_norm_mean/{kind}"] = sum(math.sqrt(v) for v in kind_values) / len(
                    kind_values
                )
    return metrics


def product_pairs(params: list[AdapterParam], limit: int) -> list[tuple[str, AdapterParam, AdapterParam]]:
    """``(module, A, B)`` of the first and last 2-D attention pairs (at most ``limit``), the module named by its path
    from ``layers.`` on."""
    by_name = {p.name: p for p in params}
    pairs = []
    for p in params:
        if p.matrix != LORA_B or p.kind != ATTENTION or p.param.dim() != 2:
            continue
        a = by_name.get(p.name.replace(f".{LORA_B}.", f".{LORA_A}."))
        if a is None or a.param.dim() != 2:
            continue
        module = p.name.split(f".{LORA_B}.")[0]
        module = module[module.index("layers.") :] if "layers." in module else module
        pairs.append((module, a, p))
    if len(pairs) <= limit:
        return pairs
    head = limit // 2 + limit % 2
    return pairs[:head] + pairs[len(pairs) - (limit - head) :]


class AdapterNormCallback(TrainerCallback):
    """Every ``every_n_steps`` optimizer steps, on every rank (one all-reduce, plus a full-tensor gather per matrix of
    the ``product_modules`` products), the ``adapter/*`` norms land in the next ``on_log``. ``adapter/norm_time_s`` is
    what the measurement cost the step."""

    def __init__(self, every_n_steps: int, product_modules: int = 2):
        if every_n_steps < 1:
            raise ValueError(f"AdapterNormCallback needs every_n_steps >= 1, got {every_n_steps}")
        self.every_n_steps = every_n_steps
        self.product_modules = product_modules
        self._pending: dict[str, float] = {}

    @torch.no_grad()
    def measure(self, model: torch.nn.Module) -> dict[str, float]:
        """COLLECTIVE when a process group exists."""
        started = time.perf_counter()
        params = adapter_params(model.named_parameters())
        if not params:
            return {}
        distributed = has_process_group()
        world_size = get_global_world_size() if distributed else 1
        sums = local_square_sums(params, world_size)
        if distributed and world_size > 1:
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        metrics = norm_metrics(params, sums)
        for module, a, b in product_pairs(params, self.product_modules):
            full_a = materialize_dtensor(a.param.detach())
            full_b = materialize_dtensor(b.param.detach())
            metrics[f"adapter/lora_BA_norm/{module}"] = product_norm(full_a, full_b)
        metrics["adapter/norm_time_s"] = time.perf_counter() - started
        return metrics

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or state.global_step % self.every_n_steps != 0:
            return
        self._pending = self.measure(model)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and self._pending:
            logs.update(self._pending)
            self._pending = {}
