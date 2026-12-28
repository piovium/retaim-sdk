# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""End-to-end `u1..u5` CPU smoke, Gate 5, PFSP zero-KL-tax, and resume regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from retaim_sdk_train.net import load_safetensors
from retaim_sdk_train.targets import compute_simultaneous_gae_z_targets
from retaim_sdk_train.trainer import (
    RetaimTrainer,
    _compute_pure_mc_targets,
    _ema_decay_at,
    _shaping_scale_at,
    evaluate_vs_baseline,
    preset_config,
)


def test_trainer_cpu_smoke_u1_to_u5_and_eval_harness(tmp_path: Path) -> None:
    cfg = preset_config(
        "cpu-smoke",
        num_envs=8,
        rollout_len=16,
        total_updates=5,
        pfsp_frac=0.25,
        ppg_every=2,
        d_model=64,
        n_heads=4,
        n_layers=2,
        optimizer="sliced-soap",
        save_dir=str(tmp_path / "run"),
        save_every=5,
        eval_every=0,
    )
    trainer = RetaimTrainer(cfg)
    history = trainer.train()

    assert len(history) == 5
    assert trainer.gate.zero_grad_checked
    assert trainer.gate.lp_consistency_checked
    assert trainer.gate.last_akl < 1e-4, f"Gate 2 akl too high: {trainer.gate.last_akl}"

    latest_dir = tmp_path / "run" / "checkpoints_gen" / "u000005"
    assert (latest_dir / "model.ema.safetensors").exists()
    assert (latest_dir / "model.actor.safetensors").exists()
    assert (latest_dir / "model.reg.safetensors").exists()
    assert (latest_dir / "pfsp_pool" / "pool.json").exists()
    assert (latest_dir / "optimizer.safetensors").exists()

    ema = load_safetensors(latest_dir / "model.ema.safetensors", require_critic=True)
    ev = evaluate_vs_baseline(ema, "random", num_games=16, seed=123, max_turns=100, device="cpu")
    assert ev["games"] == 16
    assert 0.0 <= ev["score"] <= 1.0
    assert ev["wins"] + ev["losses"] + ev["draws"] == 16


def test_pfsp_zero_kl_tax_and_gate5_and_resume_roundtrip(tmp_path: Path) -> None:
    # 1. Verify PFSP zeroed KL gives identical win return scale (no negative KL tax).
    rew = torch.zeros((10, 2, 2))
    rew[-1, :, 0] = 1.0
    rew[-1, :, 1] = -1.0
    kl = torch.zeros((10, 2, 2))
    kl[:, 0, :] = 0.4  # self-play symmetric KL
    kl[:, 1, 0] = 0.0  # PFSP env zeroed KL (matches trainer.py)
    kl[:, 1, 1] = 0.0
    out = compute_simultaneous_gae_z_targets(
        rew,
        kl,
        torch.zeros_like(rew),
        torch.tensor([[0.0, 0.0]] * 9 + [[1.0, 1.0]]),
        torch.ones_like(rew),
        torch.zeros((2, 2)),
        torch.zeros((2, 2)),
        rnad_eta=0.05,
        gamma=0.995,
        gae_lambda=0.95,
    )
    assert torch.allclose(out["returns"][0, 0, 0], out["returns"][0, 1, 0], atol=1e-6)
    expected_ret = (0.995 * 0.95) ** 9
    assert abs(float(out["returns"][0, 1, 0]) - expected_ret) < 1e-5

    # 2. Run u1..u3 with ppg_every=4 (zero dropped deferred-MC frames), save checkpoint, resume u4..u5.
    run_dir = tmp_path / "resume_run"
    cfg1 = preset_config(
        "cpu-smoke",
        num_envs=8,
        rollout_len=16,
        total_updates=3,
        pfsp_frac=0.25,
        ppg_every=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        optimizer="sliced-soap",
        save_dir=str(run_dir),
        save_every=3,
        eval_every=0,
    )
    t1 = RetaimTrainer(cfg1)
    h1 = t1.train()
    assert len(h1) == 3
    # Non-PPG updates must NOT drain ready frames prematurely.
    assert all(m["mc_deferred_drained"] == 0 for m in h1)
    saved_steps = t1.total_env_steps
    assert saved_steps == 3 * 8 * 16

    cfg2 = preset_config(
        "cpu-smoke",
        num_envs=8,
        rollout_len=16,
        total_updates=5,
        pfsp_frac=0.25,
        ppg_every=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        optimizer="sliced-soap",
        save_dir=str(run_dir),
        save_every=5,
        eval_every=0,
        resume_from=str(run_dir / "checkpoints_gen"),
    )
    t2 = RetaimTrainer(cfg2)
    h2 = t2.train()
    assert [m["update"] for m in h2] == [4, 5]
    assert t2.total_env_steps == 5 * 8 * 16
    assert (run_dir / "checkpoints_gen" / "u000005" / "model.ema.safetensors").exists()

    # 3. Gate 5 must trigger RuntimeError when self-play seat-0 win rate is severely skewed.
    t2.sp_done = 200
    t2.sp_s0_wins = 180.0
    with pytest.raises(RuntimeError, match="Gate 5"):
        t2.run_update(6)


def test_shaping_decay_and_pure_mc_targets_uncontaminated(tmp_path: Path) -> None:
    assert abs(_shaping_scale_at(1, 100, 0.2, 0.25) - 0.2) < 1e-8
    assert 0.0 < _shaping_scale_at(13, 100, 0.2, 0.25) < 0.2
    assert _shaping_scale_at(26, 100, 0.2, 0.25) == 0.0
    assert _shaping_scale_at(100, 100, 0.2, 0.25) == 0.0

    done_s = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ]
    )
    term_s = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, -1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [-1.0, 1.0],
        ]
    )
    pure_z = _compute_pure_mc_targets(done_s, term_s)
    assert torch.equal(pure_z[:, 0], torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0]))
    assert torch.equal(pure_z[:, 1], torch.tensor([-1.0, -1.0, 1.0, 1.0, 1.0]))

    cfg = preset_config(
        "cpu-smoke",
        num_envs=4,
        rollout_len=8,
        total_updates=4,
        shaping_scale_init=0.15,
        shaping_decay_frac=0.5,
        gamma=1.0,
        save_dir=str(tmp_path / "shaping_run"),
        save_every=0,
        eval_every=0,
    )
    trainer = RetaimTrainer(cfg)
    history = trainer.train()
    assert history[0]["shaping_scale"] == pytest.approx(0.15)
    assert history[-1]["shaping_scale"] == 0.0


def test_ema_warmup_and_reset_ema_on_resume(tmp_path: Path) -> None:
    cfg = preset_config("cpu-smoke", total_updates=1200, ema_decay=0.995, ema_taper_end=0.80, wsd_decay_frac=0.20)
    assert _ema_decay_at(1, 1200, cfg) == pytest.approx(2.0 / 11.0)
    assert _ema_decay_at(10, 1200, cfg) == pytest.approx(11.0 / 20.0)
    assert _ema_decay_at(200, 1200, cfg) == pytest.approx(201.0 / 210.0)
    assert _ema_decay_at(900, 1200, cfg) == pytest.approx(901.0 / 910.0)
    assert _ema_decay_at(1200, 1200, cfg) == pytest.approx(0.80)

    run_dir = tmp_path / "ema_reset_run"
    cfg1 = preset_config(
        "cpu-smoke",
        num_envs=4,
        rollout_len=8,
        total_updates=2,
        d_model=64,
        n_heads=4,
        n_layers=2,
        save_dir=str(run_dir),
        save_every=2,
        eval_every=0,
    )
    t1 = RetaimTrainer(cfg1)
    t1.train()

    cfg2 = preset_config(
        "cpu-smoke",
        num_envs=4,
        rollout_len=8,
        total_updates=3,
        d_model=64,
        n_heads=4,
        n_layers=2,
        save_dir=str(run_dir),
        save_every=0,
        eval_every=0,
        resume_from=str(run_dir / "checkpoints_gen" / "u000002"),
        reset_ema_on_resume=True,
    )
    t2 = RetaimTrainer(cfg2)
    t2.load_checkpoint(cfg2.resume_from or "")
    for p_ema, p_raw in zip(t2.ema_net.parameters(), t2.net.parameters(), strict=True):
        assert torch.equal(p_ema, p_raw)
