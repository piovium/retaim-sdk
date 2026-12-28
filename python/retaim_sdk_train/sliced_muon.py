# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""SlicedMuon optimizer & generic param-group router for both `SlicedMuon` and `SlicedSOAP`.

Standard Muon orthogonalizes fused `qkv [3d, d]` or `cross_kv [2d, d]` weights as a single
matrix, coupling the singular spectra of Q, K, and V projections. `SlicedMuon` splits the
momentum-adjusted gradient along `dim=0` into `slice_dim0` equal chunks, runs quintic
Newton-Schulz-5 independently on each projection (scaled by `0.2 * sqrt(max(rows, cols))`),
and concatenates before applying decoupled weight decay and the step update.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315

_DEFAULT_EXCLUDED_SUBSTRS = (
    "emb",
    "embed",
    "norm",
    "bias",
    "vocab",
    "lm_head",
    "cross_gate",
    "self_gate",
    "attn_gate",
    "token_fc",
    "global_fc",
    "priv_fc",
    "policy_head",
    "value_hl",
    "critic_hl",
    "aux_",
)


def _zeropower_via_newtonschulz5(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate `G -> U V^T` via quintic Newton-Schulz iteration (2D `[R, C]` or 3D `[B, R, C]`)."""
    if g.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for Newton-Schulz-5, got shape {tuple(g.shape)}")
    orig_dtype = g.dtype
    if g.is_cuda:
        work_dtype = torch.bfloat16
    elif orig_dtype in (torch.float16, torch.bfloat16):
        work_dtype = torch.float32
    else:
        work_dtype = orig_dtype

    x = g.to(dtype=work_dtype)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        a = x @ x.mT
        b = _NS_B * a + _NS_C * (a @ a)
        x = _NS_A * x + b @ x
    if transposed:
        x = x.mT
    return x.to(dtype=orig_dtype)


class SlicedMuon(torch.optim.Optimizer):
    """Self-contained Muon optimizer supporting per-projection `dim=0` slicing."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
        slice_dim0: int = 1,
        eps: float = 1e-7,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        if slice_dim0 < 1:
            raise ValueError(f"Invalid slice_dim0 value: {slice_dim0}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps value: {eps}")

        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "slice_dim0": slice_dim0,
            "eps": eps,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            momentum: float = group["momentum"]
            weight_decay: float = group["weight_decay"]
            nesterov: bool = group["nesterov"]
            ns_steps: int = group["ns_steps"]
            slice_dim0: int = group["slice_dim0"]
            eps: float = group["eps"]

            buckets: dict[
                tuple[int, int, torch.dtype, torch.device],
                list[tuple[torch.nn.Parameter, int, torch.Tensor]],
            ] = {}
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"SlicedMuon only supports 2D weight matrices, got shape {tuple(p.shape)}")
                if grad.is_sparse:
                    raise RuntimeError("SlicedMuon does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                buf: torch.Tensor = state["momentum_buffer"]
                buf.lerp_(grad, 1.0 - momentum)
                update = grad.lerp(buf, momentum) if nesterov else buf

                n_slices = slice_dim0 if (slice_dim0 > 1 and p.shape[0] % slice_dim0 == 0) else 1
                sub_rows = p.shape[0] // n_slices
                sub_cols = p.shape[1]
                key = (sub_rows, sub_cols, update.dtype, update.device)
                buckets.setdefault(key, []).append((p, n_slices, update.view(n_slices, sub_rows, sub_cols)))

            for (sub_rows, sub_cols, _dt, _dev), items in buckets.items():
                scale = 0.2 * math.sqrt(max(sub_rows, sub_cols))
                stacked = torch.cat([u for _, _, u in items], dim=0)
                ortho_all = _zeropower_via_newtonschulz5(stacked, steps=ns_steps, eps=eps) * scale
                offset = 0
                for p, n_slices, _ in items:
                    ortho = ortho_all[offset : offset + n_slices].reshape_as(p)
                    offset += n_slices
                    if weight_decay != 0.0:
                        p.mul_(1.0 - lr * weight_decay)
                    p.add_(ortho.to(dtype=p.dtype), alpha=-lr)

        return loss


def classify_param_for_muon(
    name: str,
    p: torch.Tensor,
    *,
    include_qkv: bool = True,
    extra_excluded_substrs: tuple[str, ...] = (),
) -> int:
    """Route a parameter to AdamW (`0`) vs sliced matrix optimizer (`1`, `2`, `3`)."""
    if p.ndim != 2:
        return 0
    rows, cols = p.shape
    if min(rows, cols) < 32:
        return 0
    lname = name.lower()
    if any(tok in lname for tok in _DEFAULT_EXCLUDED_SUBSTRS):
        return 0
    if extra_excluded_substrs and any(tok in lname for tok in extra_excluded_substrs):
        return 0
    if "qkv" in lname and rows == 3 * cols:
        return 3 if include_qkv else 0
    if "kv" in lname and rows == 2 * cols:
        return 2 if include_qkv else 0
    return 1


def _partition_params(
    model: torch.nn.Module,
    *,
    extra_excluded_substrs: tuple[str, ...] = (),
) -> tuple[
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
]:
    slice3: list[torch.nn.Parameter] = []
    slice2: list[torch.nn.Parameter] = []
    slice1: list[torch.nn.Parameter] = []
    adamw_decay: list[torch.nn.Parameter] = []
    adamw_nodecay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        cls = classify_param_for_muon(name, p, include_qkv=True, extra_excluded_substrs=extra_excluded_substrs)
        if cls == 3:
            slice3.append(p)
        elif cls == 2:
            slice2.append(p)
        elif cls == 1:
            slice1.append(p)
        else:
            lname = name.lower()
            if "post_norm" in lname or (
                p.ndim >= 2 and "emb" not in lname and "norm" not in lname and "bias" not in lname
            ):
                adamw_decay.append(p)
            else:
                adamw_nodecay.append(p)
    return slice3, slice2, slice1, adamw_decay, adamw_nodecay


def build_sliced_muon_param_groups(
    model: torch.nn.Module,
    lr: float,
    momentum: float = 0.95,
    weight_decay: float = 0.0,
    adamw_lr: float | None = None,
    adamw_wd: float | None = None,
    extra_excluded_substrs: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition `model.named_parameters()` into `(muon_param_groups, adamw_param_groups)`."""
    eff_adamw_lr = lr if adamw_lr is None else adamw_lr
    eff_adamw_wd = weight_decay if adamw_wd is None else adamw_wd
    slice3, slice2, slice1, adamw_decay, adamw_nodecay = _partition_params(
        model, extra_excluded_substrs=extra_excluded_substrs
    )

    muon_groups: list[dict[str, Any]] = []
    for slice_dim0, params in ((3, slice3), (2, slice2), (1, slice1)):
        if params:
            muon_groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "momentum": momentum,
                    "weight_decay": weight_decay,
                    "nesterov": True,
                    "ns_steps": 5,
                    "slice_dim0": slice_dim0,
                }
            )

    adamw_groups: list[dict[str, Any]] = []
    if adamw_decay:
        adamw_groups.append({"params": adamw_decay, "lr": eff_adamw_lr, "weight_decay": eff_adamw_wd})
    if adamw_nodecay:
        adamw_groups.append({"params": adamw_nodecay, "lr": eff_adamw_lr, "weight_decay": 0.0})

    return muon_groups, adamw_groups


def build_sliced_soap_param_groups(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 1e-2,
    adamw_lr: float | None = None,
    adamw_wd: float | None = None,
    precondition_frequency: int = 10,
    max_precond_dim: int = 2048,
    extra_excluded_substrs: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition `model.named_parameters()` into `(soap_param_groups, adamw_param_groups)`."""
    eff_adamw_lr = lr if adamw_lr is None else adamw_lr
    eff_adamw_wd = weight_decay if adamw_wd is None else adamw_wd
    slice3, slice2, slice1, adamw_decay, adamw_nodecay = _partition_params(
        model, extra_excluded_substrs=extra_excluded_substrs
    )

    soap_groups: list[dict[str, Any]] = []
    for slice_dim0, params in ((3, slice3), (2, slice2), (1, slice1)):
        if params:
            soap_groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "precondition_frequency": precondition_frequency,
                    "max_precond_dim": max_precond_dim,
                    "slice_dim0": slice_dim0,
                }
            )

    adamw_groups: list[dict[str, Any]] = []
    if adamw_decay:
        adamw_groups.append({"params": adamw_decay, "lr": eff_adamw_lr, "weight_decay": eff_adamw_wd})
    if adamw_nodecay:
        adamw_groups.append({"params": adamw_nodecay, "lr": eff_adamw_lr, "weight_decay": 0.0})

    return soap_groups, adamw_groups


def sliced_muon_coverage(
    model: torch.nn.Module,
    matrix_param_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize parameter count and fraction covered by sliced matrix optimizer vs `AdamW`."""
    slice_by_id: dict[int, int] = {}
    for grp in matrix_param_groups:
        s = int(grp.get("slice_dim0", 1))
        for p in grp["params"]:
            slice_by_id[id(p)] = s

    total_params = 0
    matrix_params = 0
    slice_tensor_counts: dict[int, int] = {}
    slice_param_counts: dict[int, int] = {}

    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        total_params += n
        s = slice_by_id.get(id(p))
        if s is not None:
            matrix_params += n
            slice_tensor_counts[s] = slice_tensor_counts.get(s, 0) + 1
            slice_param_counts[s] = slice_param_counts.get(s, 0) + n

    return {
        "total_params": total_params,
        "matrix_params": matrix_params,
        "adamw_params": total_params - matrix_params,
        "coverage_frac": (matrix_params / total_params) if total_params > 0 else 0.0,
        "slice_tensor_counts": dict(sorted(slice_tensor_counts.items())),
        "slice_param_counts": dict(sorted(slice_param_counts.items())),
    }
