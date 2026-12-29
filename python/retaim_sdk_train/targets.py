# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Simultaneous-move zero-sum R-NaD GAE targets and CDF HL-Gauss targets.

Provides both pure-PyTorch reference implementations (used for unit verification) and
zero-copy Rust FFI dispatch via `retaim_sdk_train._native`.
"""

from __future__ import annotations

import math

import torch

from . import _native


def hl_gauss_targets_py(
    targets: torch.Tensor,
    num_bins: int = 31,
    sigma: float | None = None,
) -> torch.Tensor:
    """Pure-PyTorch CDF HL-Gauss distributional target over `[-1.0, 1.0]`."""
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    width = 2.0 / float(num_bins)
    eff_sigma = max(1e-4, (0.75 * width) if sigma is None else float(sigma))
    mu = targets.detach().to(dtype=torch.float32).clamp(-1.0, 1.0).unsqueeze(-1)
    edges = torch.linspace(-1.0, 1.0, num_bins + 1, device=mu.device, dtype=torch.float32)
    denom = eff_sigma * math.sqrt(2.0)
    cdf = 0.5 * (1.0 + torch.erf((edges - mu) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    sums = probs.sum(dim=-1, keepdim=True)
    return torch.where(sums > 0.0, probs / sums.clamp_min(1e-12), torch.full_like(probs, 1.0 / num_bins))


def hl_gauss_targets(
    targets: torch.Tensor,
    num_bins: int = 31,
    sigma: float | None = None,
) -> torch.Tensor:
    """Parallel Rust FFI CDF HL-Gauss bin targets over `[-1.0, 1.0]`."""
    width = 2.0 / float(num_bins)
    eff_sigma = max(1e-4, (0.75 * width) if sigma is None else float(sigma))
    orig_shape = targets.shape
    orig_device = targets.device
    src = targets.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1)
    out = torch.empty((src.numel(), num_bins), dtype=torch.float32, device="cpu")
    _native.hl_gauss_targets_ptrs(
        src.data_ptr(),
        out.data_ptr(),
        int(src.numel()),
        int(num_bins),
        float(eff_sigma),
    )
    return out.view(*orig_shape, num_bins).to(device=orig_device)


def _validate_simultaneous_shapes(
    rewards: torch.Tensor,
    kl: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    acted_mask: torch.Tensor,
    last_values: torch.Tensor,
    last_returns: torch.Tensor,
) -> tuple[int, int]:
    if rewards.ndim != 3 or rewards.shape[2] != 2:
        raise ValueError(f"Expected rewards shape (T, N, 2), got {tuple(rewards.shape)}")
    t_len, n_envs, _ = rewards.shape
    exp_3d = (t_len, n_envs, 2)
    exp_d = (t_len, n_envs)
    exp_last = (n_envs, 2)
    for name, tensor, exp in (
        ("kl", kl, exp_3d),
        ("values", values, exp_3d),
        ("acted_mask", acted_mask, exp_3d),
        ("dones", dones, exp_d),
        ("last_values", last_values, exp_last),
        ("last_returns", last_returns, exp_last),
    ):
        if tuple(tensor.shape) != exp:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != expected {exp}")
    return int(t_len), int(n_envs)


def compute_simultaneous_gae_z_targets_py(
    rewards: torch.Tensor,
    kl: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    acted_mask: torch.Tensor,
    last_values: torch.Tensor,
    last_returns: torch.Tensor,
    *,
    rnad_eta: float,
    gamma: float,
    gae_lambda: float,
) -> dict[str, torch.Tensor]:
    """Pure-PyTorch reference matching `retaim_sdk_core::compute_simultaneous_gae_z_targets`.

    Shapes:
      - `rewards`, `kl`, `values`, `acted_mask`: `[T, N, 2]`
      - `dones`: `[T, N]`
      - `last_values`, `last_returns`: `[N, 2]`
    """
    t_len, n_envs = _validate_simultaneous_shapes(
        rewards, kl, values, dones, acted_mask, last_values, last_returns
    )
    r_t = rewards.detach().to(device="cpu", dtype=torch.float32)
    k_t = kl.detach().to(device="cpu", dtype=torch.float32)
    v_t = values.detach().to(device="cpu", dtype=torch.float32)
    d_t = dones.detach().to(device="cpu", dtype=torch.float32)
    a_t = acted_mask.detach().to(device="cpu", dtype=torch.float32)
    lv_t = last_values.detach().to(device="cpu", dtype=torch.float32)
    lr_t = last_returns.detach().to(device="cpu", dtype=torch.float32)

    shaped = torch.zeros_like(r_t)
    adv = torch.zeros_like(r_t)
    ret = torch.zeros_like(r_t)
    z_out = torch.zeros_like(r_t)
    pol_mask = torch.zeros_like(r_t)
    val_mask = torch.zeros_like(r_t)

    for e in range(n_envs):
        next_val = [float(lv_t[e, 0]), float(lv_t[e, 1])]
        gae = [0.0, 0.0]
        z_acc = [float(lr_t[e, 0]), float(lr_t[e, 1])]
        pending_rew = [0.0, 0.0]

        for t in range(t_len - 1, -1, -1):
            done = float(d_t[t, e]) > 0.5
            k0 = float(k_t[t, e, 0]) if float(a_t[t, e, 0]) > 0.5 else 0.0
            k1 = float(k_t[t, e, 1]) if float(a_t[t, e, 1]) > 0.5 else 0.0
            r_pair = [
                float(r_t[t, e, 0]) - rnad_eta * (k0 - k1),
                float(r_t[t, e, 1]) - rnad_eta * (k1 - k0),
            ]
            for s in (0, 1):
                acted = float(a_t[t, e, s]) > 0.5
                raw_r = float(r_t[t, e, s])
                shaped[t, e, s] = r_pair[s]
                if done:
                    z_acc[s] = raw_r
                    z_out[t, e, s] = max(-1.0, min(1.0, z_acc[s]))
                    if acted:
                        pending_rew[s] = 0.0
                        val = float(v_t[t, e, s])
                        gae[s] = r_pair[s] - val
                        adv[t, e, s] = gae[s]
                        ret[t, e, s] = r_pair[s]
                        pol_mask[t, e, s] = 1.0
                        val_mask[t, e, s] = 1.0
                        next_val[s] = val
                    else:
                        pending_rew[s] = r_pair[s]
                        gae[s] = 0.0
                        adv[t, e, s] = 0.0
                        ret[t, e, s] = r_pair[s]
                        pol_mask[t, e, s] = 0.0
                        val_mask[t, e, s] = 0.0
                        next_val[s] = 0.0
                else:
                    z_acc[s] += raw_r
                    z_out[t, e, s] = max(-1.0, min(1.0, z_acc[s]))
                    if acted:
                        eff_r = r_pair[s] + pending_rew[s]
                        val = float(v_t[t, e, s])
                        delta = eff_r + gamma * next_val[s] - val
                        gae[s] = delta + gamma * gae_lambda * gae[s]
                        adv[t, e, s] = gae[s]
                        ret[t, e, s] = gae[s] + val
                        pol_mask[t, e, s] = 1.0
                        val_mask[t, e, s] = 1.0
                        pending_rew[s] = 0.0
                        next_val[s] = val
                    else:
                        pending_rew[s] += r_pair[s]
                        adv[t, e, s] = 0.0
                        ret[t, e, s] = 0.0
                        pol_mask[t, e, s] = 0.0
                        val_mask[t, e, s] = 0.0

    return {
        "shaped_rewards": shaped,
        "advantages": adv,
        "returns": ret,
        "z_targets": z_out,
        "policy_mask": pol_mask,
        "value_mask": val_mask,
    }


def compute_simultaneous_gae_z_targets(
    rewards: torch.Tensor,
    kl: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    acted_mask: torch.Tensor,
    last_values: torch.Tensor,
    last_returns: torch.Tensor,
    *,
    rnad_eta: float,
    gamma: float,
    gae_lambda: float,
) -> dict[str, torch.Tensor]:
    """Rust FFI simultaneous R-NaD GAE + semi-MDP carry-through + unclamped `z_targets`."""
    t_len, n_envs = _validate_simultaneous_shapes(
        rewards, kl, values, dones, acted_mask, last_values, last_returns
    )
    r_c = rewards.detach().to(device="cpu", dtype=torch.float32).contiguous()
    k_c = kl.detach().to(device="cpu", dtype=torch.float32).contiguous()
    v_c = values.detach().to(device="cpu", dtype=torch.float32).contiguous()
    d_c = dones.detach().to(device="cpu", dtype=torch.float32).contiguous()
    a_c = acted_mask.detach().to(device="cpu", dtype=torch.float32).contiguous()
    lv_c = last_values.detach().to(device="cpu", dtype=torch.float32).contiguous()
    lr_c = last_returns.detach().to(device="cpu", dtype=torch.float32).contiguous()

    shaped = torch.empty_like(r_c)
    adv = torch.empty_like(r_c)
    ret = torch.empty_like(r_c)
    z_out = torch.empty_like(r_c)
    pol_mask = torch.empty_like(r_c)
    val_mask = torch.empty_like(r_c)

    _native.compute_simultaneous_gae_z_targets_ptrs(
        int(t_len),
        int(n_envs),
        r_c.data_ptr(),
        k_c.data_ptr(),
        v_c.data_ptr(),
        d_c.data_ptr(),
        a_c.data_ptr(),
        lv_c.data_ptr(),
        lr_c.data_ptr(),
        float(rnad_eta),
        float(gamma),
        float(gae_lambda),
        shaped.data_ptr(),
        adv.data_ptr(),
        ret.data_ptr(),
        z_out.data_ptr(),
        pol_mask.data_ptr(),
        val_mask.data_ptr(),
    )
    return {
        "shaped_rewards": shaped,
        "advantages": adv,
        "returns": ret,
        "z_targets": z_out,
        "policy_mask": pol_mask,
        "value_mask": val_mask,
    }


def compute_alternating_gae_z_targets(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    actors: torch.Tensor,
    next_values: torch.Tensor,
    next_actors: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> dict[str, torch.Tensor]:
    """Rust FFI alternating-turn / single-player GAE + `gamma=1.0` return targets.

    Shapes:
      - `rewards`, `values`, `dones`, `actors`: `[N, T]` row-major
      - `next_values`, `next_actors`: `[N]`
    """
    if rewards.ndim != 2:
        raise ValueError(f"Expected rewards shape (N, T), got {tuple(rewards.shape)}")
    n_envs, t_len = int(rewards.shape[0]), int(rewards.shape[1])
    for name, tensor, exp in (
        ("values", values, (n_envs, t_len)),
        ("dones", dones, (n_envs, t_len)),
        ("actors", actors, (n_envs, t_len)),
        ("next_values", next_values, (n_envs,)),
        ("next_actors", next_actors, (n_envs,)),
    ):
        if tuple(tensor.shape) != exp:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != expected {exp}")
    if actors.is_floating_point() or next_actors.is_floating_point():
        raise ValueError("actors and next_actors must be integer tensors in {0, 1}")
    if actors.numel() > 0 and (int(actors.min().item()) < 0 or int(actors.max().item()) > 1):
        raise ValueError("actors values must be in {0, 1}")
    if next_actors.numel() > 0 and (int(next_actors.min().item()) < 0 or int(next_actors.max().item()) > 1):
        raise ValueError("next_actors values must be in {0, 1}")
    r_c = rewards.detach().to(device="cpu", dtype=torch.float32).contiguous()
    v_c = values.detach().to(device="cpu", dtype=torch.float32).contiguous()
    d_c = dones.detach().to(device="cpu", dtype=torch.float32).contiguous()
    a_c = actors.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    nv_c = next_values.detach().to(device="cpu", dtype=torch.float32).contiguous()
    na_c = next_actors.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    out_adv = torch.empty_like(r_c)
    out_ret = torch.empty_like(r_c)
    out_z = torch.empty_like(r_c)
    _native.compute_alternating_gae_z_targets_ptrs(
        n_envs,
        t_len,
        r_c.data_ptr(),
        v_c.data_ptr(),
        d_c.data_ptr(),
        a_c.data_ptr(),
        nv_c.data_ptr(),
        na_c.data_ptr(),
        float(gamma),
        float(gae_lambda),
        out_adv.data_ptr(),
        out_ret.data_ptr(),
        out_z.data_ptr(),
    )
    return {"advantages": out_adv, "returns": out_ret, "z_targets": out_z}
