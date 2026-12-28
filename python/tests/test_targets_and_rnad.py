# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Unit tests for simultaneous R-NaD GAE targets, semi-MDP carry-through, and Rust FFI safety."""

from __future__ import annotations

import pytest
import torch
from retaim_sdk_train import _native
from retaim_sdk_train.targets import (
    compute_simultaneous_gae_z_targets,
    compute_simultaneous_gae_z_targets_py,
    hl_gauss_targets,
    hl_gauss_targets_py,
)


def test_rnad_exact_zero_sum_and_ffi_parity() -> None:
    torch.manual_seed(123)
    t_len, n_envs = 12, 5
    raw_r0 = torch.randn((t_len, n_envs))
    rewards = torch.stack([raw_r0, -raw_r0], dim=-1)
    kl = torch.rand((t_len, n_envs, 2)) * 2.0
    values = torch.randn((t_len, n_envs, 2)) * 0.5
    dones = (torch.rand((t_len, n_envs)) < 0.25).float()
    acted = (torch.rand((t_len, n_envs, 2)) > 0.25).float()
    last_v = torch.randn((n_envs, 2)) * 0.5
    last_r = torch.randn((n_envs, 2)) * 0.2

    py_out = compute_simultaneous_gae_z_targets_py(
        rewards, kl, values, dones, acted, last_v, last_r, rnad_eta=0.1, gamma=0.99, gae_lambda=0.95
    )
    rs_out = compute_simultaneous_gae_z_targets(
        rewards, kl, values, dones, acted, last_v, last_r, rnad_eta=0.1, gamma=0.99, gae_lambda=0.95
    )

    for k in py_out:
        assert torch.allclose(py_out[k], rs_out[k], atol=1e-6, rtol=0.0), f"mismatch in {k}"

    pair_sum = rs_out["shaped_rewards"][..., 0] + rs_out["shaped_rewards"][..., 1]
    assert torch.max(pair_sum.abs()).item() < 1e-6


def test_forced_wait_zero_decay_and_terminal_wait_no_double_count() -> None:
    rewards = torch.tensor([[[0.0, 0.0]], [[0.0, 0.0]], [[1.0, -1.0]]])
    kl = torch.zeros_like(rewards)
    values = torch.tensor([[[0.2, -0.2]], [[0.0, 0.0]], [[0.5, -0.5]]])
    dones = torch.tensor([[0.0], [0.0], [1.0]])
    acted = torch.tensor([[[1.0, 1.0]], [[0.0, 1.0]], [[0.0, 1.0]]])
    last_v = torch.zeros((1, 2))
    last_r = torch.zeros((1, 2))

    out = compute_simultaneous_gae_z_targets(
        rewards, kl, values, dones, acted, last_v, last_r, rnad_eta=0.05, gamma=0.9, gae_lambda=0.8
    )
    assert abs(float(out["advantages"][0, 0, 0]) - (1.0 - 0.2)) < 1e-6
    assert abs(float(out["returns"][0, 0, 0]) - 1.0) < 1e-6
    assert float(out["policy_mask"][1, 0, 0]) == 0.0
    assert float(out["policy_mask"][2, 0, 0]) == 0.0
    assert abs(float(out["z_targets"][0, 0, 0]) - 1.0) < 1e-6
    assert abs(float(out["z_targets"][2, 0, 0]) - 1.0) < 1e-6


def test_pbrs_telescoping_z_targets_stay_unclamped_internally() -> None:
    rewards = torch.tensor([[[0.8, -0.8]], [[0.8, -0.8]], [[-0.9, 0.9]]])
    kl = torch.zeros_like(rewards)
    values = torch.zeros_like(rewards)
    dones = torch.tensor([[0.0], [0.0], [1.0]])
    acted = torch.ones_like(rewards)
    last_v = torch.zeros((1, 2))
    last_r = torch.zeros((1, 2))

    out = compute_simultaneous_gae_z_targets(
        rewards, kl, values, dones, acted, last_v, last_r, rnad_eta=0.0, gamma=1.0, gae_lambda=1.0
    )
    assert abs(float(out["z_targets"][0, 0, 0]) - 0.7) < 1e-6
    assert abs(float(out["z_targets"][0, 0, 1]) - (-0.7)) < 1e-6


def test_hl_gauss_rust_ffi_matches_python_reference() -> None:
    targets = torch.linspace(-1.2, 1.2, 65)
    py_p = hl_gauss_targets_py(targets, num_bins=31)
    rs_p = hl_gauss_targets(targets, num_bins=31)
    assert torch.allclose(py_p, rs_p, atol=1e-6, rtol=0.0)
    assert torch.allclose(rs_p.sum(dim=-1), torch.ones(65), atol=1e-6)


def test_mismatched_shapes_and_overlapping_ptrs_rejected() -> None:
    r = torch.zeros((4, 3, 2))
    kl = torch.zeros((4, 3, 2))
    v = torch.zeros((4, 3, 2))
    d = torch.zeros((4, 3))
    a = torch.ones((4, 3, 2))
    lv = torch.zeros((3, 2))
    lr = torch.zeros((3, 2))

    bad_cases = [
        ("kl", r, torch.zeros((4, 3)), v, d, a, lv, lr),
        ("values", r, kl, torch.zeros((3, 3, 2)), d, a, lv, lr),
        ("dones", r, kl, v, torch.zeros((4, 3, 2)), a, lv, lr),
        ("acted_mask", r, kl, v, d, torch.ones((4, 2, 2)), lv, lr),
        ("last_values", r, kl, v, d, a, torch.zeros((3,)), lr),
        ("last_returns", r, kl, v, d, a, lv, torch.zeros((2, 2))),
    ]
    for name, *args in bad_cases:
        with pytest.raises(ValueError, match=name):
            compute_simultaneous_gae_z_targets(*args, rnad_eta=0.05, gamma=0.99, gae_lambda=0.95)
        with pytest.raises(ValueError, match=name):
            compute_simultaneous_gae_z_targets_py(*args, rnad_eta=0.05, gamma=0.99, gae_lambda=0.95)

    # Overlapping src == dst pointer must be rejected by Rust FFI guard.
    buf = torch.zeros((8 * 31,), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlaps"):
        _native.hl_gauss_targets_ptrs(buf.data_ptr(), buf.data_ptr(), 8, 31, 0.05)
