# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""End-to-end `u1..u5` CPU smoke, Gate 5, PFSP zero-KL-tax, and resume regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from retaim_sdk_train import _native
from retaim_sdk_train.net import PlainCoreCtxConfig, PlainCoreCtxNet, load_safetensors
from retaim_sdk_train.targets import compute_simultaneous_gae_z_targets
from retaim_sdk_train.trainer import (
    RetaimTrainer,
    _bucket_pad_forward,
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


def test_bucket_pad_forward_matches_unpadded_grads() -> None:
    for priv_dim in (8, 0):
        torch.manual_seed(7)
        cfg = PlainCoreCtxConfig(
            global_dim=4,
            core_tokens=2,
            ctx_tokens=1,
            token_feat_dim=2,
            vocab_size=16,
            priv_dim=priv_dim,
            action_dim=4,
            d_model=16,
            n_heads=2,
            n_layers=1,
            peri_ln=True,
        )
        net1 = PlainCoreCtxNet(cfg)
        net2 = PlainCoreCtxNet(cfg)
        net2.load_state_dict(net1.state_dict(), strict=True)
        obs = torch.randn((5, cfg.obs_f32_dim))
        tok = torch.randint(0, 16, (5, cfg.num_tokens), dtype=torch.int32)
        mask = torch.ones((5, cfg.action_dim))
        priv = torch.randn((5, priv_dim)) if priv_dim > 0 else None

        o1 = _bucket_pad_forward(net1, obs, tok, mask, priv, bucket=256, enable=False)
        o2 = _bucket_pad_forward(net2, obs, tok, mask, priv, bucket=256, enable=True)
        assert o2["logits"].shape[0] == 5
        assert torch.allclose(o1["logits"], o2["logits"], atol=1e-5)
        l1 = o1["logits"].sum() + o1["pub_hl_logits"].sum() + o1["crit_hl_logits"].sum()
        l2 = o2["logits"].sum() + o2["pub_hl_logits"].sum() + o2["crit_hl_logits"].sum()
        l1.backward()
        l2.backward()
        for (n1, p1), (_, p2) in zip(net1.named_parameters(), net2.named_parameters(), strict=True):
            assert (p1.grad is None) == (p2.grad is None), n1
            if p1.grad is not None and p2.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n1


def test_ppg_updates_critic_hl_and_multi_mode_trainer_smoke(tmp_path: Path) -> None:
    # 1. Alternating Liar's Dice with priv_dim > 0 verifies PPG updates `critic_hl`.
    def _ld_factory_priv(seed: int, _sh: float):
        return _native.PyLiarsDiceBatchEnv(8, seed, 4, True)

    cfg_ld = preset_config(
        "cpu-smoke",
        num_envs=8,
        rollout_len=12,
        total_updates=3,
        pfsp_frac=0.25,
        ppg_every=2,
        d_model=32,
        n_heads=4,
        n_layers=1,
        save_dir=str(tmp_path / "ld_priv"),
        save_every=0,
        eval_every=0,
    )
    t_ld = RetaimTrainer(cfg_ld, env_factory=_ld_factory_priv)
    assert t_ld.turn_mode == "alternating"
    assert t_ld.net.critic_hl is not None
    # Directly verify `_run_ppg_phase` updates `critic_hl` weights when priv is passed.
    t_ld.run_update(1)
    critic_before = t_ld.net.critic_hl.weight.detach().clone()
    n_g = 6
    obs_g = torch.randn((n_g, t_ld.net_cfg.obs_f32_dim))
    tok_g = torch.randint(0, 16, (n_g, t_ld.net_cfg.num_tokens), dtype=torch.int32)
    mask_g = torch.ones((n_g, t_ld.net_cfg.action_dim))
    priv_g = torch.randn((n_g, t_ld.net_cfg.priv_dim))
    z_g = torch.ones((n_g,))
    t_ld._run_ppg_phase(obs_g, tok_g, mask_g, priv_g, z_g, torch.ones((n_g,)), None, epochs=1)
    assert not torch.equal(t_ld.net.critic_hl.weight.detach(), critic_before)
    h_ld = [t_ld.run_update(2), t_ld.run_update(3)]
    assert len(h_ld) == 2

    # 2. Alternating Liar's Dice with priv_dim == 0.
    cfg_ld0 = preset_config(
        "cpu-smoke",
        num_envs=8,
        rollout_len=12,
        total_updates=3,
        pfsp_frac=0.0,
        ppg_every=2,
        d_model=32,
        n_heads=4,
        n_layers=1,
        save_dir=str(tmp_path / "ld_nopriv"),
        save_every=0,
        eval_every=0,
    )
    t_ld0 = RetaimTrainer(cfg_ld0, env=_native.PyLiarsDiceBatchEnv(8, 99, 4, False))
    assert t_ld0.net_cfg.priv_dim == 0
    assert len(t_ld0.train()) == 3

    # Verify exact NashConv binding is callable and positive on uniform policy.
    n_info = 4 * 9
    n_act = 9
    uni = [0.0] * (n_info * n_act)
    for d in range(4):
        for lb in range(9):
            legal = list(range(lb, 8)) + ([8] if lb > 0 else [])
            for a in legal:
                uni[(d * 9 + lb) * n_act + a] = 1.0 / len(legal)
    assert _native.liars_dice_exact_nash_conv(4, uni, uni) > 0.5

    # 3. Single-player stochastic POMDP Python VectorEnv (priv_dim=0, dense step rewards).
    class _DummySpEnv:
        def __init__(self, n: int = 8) -> None:
            self.n = n
            self.step_cnt = [0] * n

        def layout(self) -> dict[str, int]:
            return {
                "global_dim": 4,
                "core_tokens": 2,
                "ctx_tokens": 2,
                "token_feat_dim": 2,
                "vocab_size": 16,
                "priv_dim": 0,
                "action_dim": 3,
                "belief_dim": 0,
                "obs_f32_dim": 12,
                "num_tokens": 4,
            }

        def turn_mode(self) -> str:
            return "single_player"

        def num_players(self) -> int:
            return 1

        def set_shaping_scale(self, _scale: float) -> None:
            pass

        def _write_obs(self, obs_ptr, tok_ptr, mask_ptr, acted_ptr, active_ptr) -> None:
            import ctypes

            obs = (ctypes.c_float * (self.n * 2 * 12)).from_address(obs_ptr)
            tok = (ctypes.c_int32 * (self.n * 2 * 4)).from_address(tok_ptr)
            mask = (ctypes.c_float * (self.n * 2 * 3)).from_address(mask_ptr)
            acted = (ctypes.c_float * (self.n * 2)).from_address(acted_ptr)
            active = (ctypes.c_float * (self.n * 2)).from_address(active_ptr)
            for i in range(self.n):
                for s in (0, 1):
                    acted[i * 2 + s] = 1.0 if s == 0 else 0.0
                    active[i * 2 + s] = 1.0 if s == 0 else 0.0
                    for j in range(12):
                        obs[(i * 2 + s) * 12 + j] = float(self.step_cnt[i]) * 0.25 if j == 0 else (0.5 if j == 10 else 0.0)
                    for j in range(4):
                        tok[(i * 2 + s) * 4 + j] = j + 1
                        if j < 3:
                            mask[(i * 2 + s) * 3 + j] = 1.0 if s == 0 else 0.0

        def observe_into_ptrs(self, obs_ptr, tok_ptr, mask_ptr, _priv_ptr, acted_ptr, active_ptr) -> None:
            self._write_obs(obs_ptr, tok_ptr, mask_ptr, acted_ptr, active_ptr)

        def step_into_ptrs(
            self, actions_ptr, obs_ptr, tok_ptr, mask_ptr, _priv_ptr, acted_ptr, active_ptr, rew_ptr, done_ptr, trunc_ptr, term_ptr
        ) -> None:
            import ctypes

            acts = (ctypes.c_int64 * (self.n * 2)).from_address(actions_ptr)
            rew = (ctypes.c_float * (self.n * 2)).from_address(rew_ptr)
            done = (ctypes.c_float * self.n).from_address(done_ptr)
            trunc = (ctypes.c_float * self.n).from_address(trunc_ptr)
            term = (ctypes.c_float * (self.n * 2)).from_address(term_ptr)
            for i in range(self.n):
                self.step_cnt[i] += 1
                a0 = int(acts[i * 2])
                rew[i * 2] = 0.25 if a0 == 1 else -0.05
                rew[i * 2 + 1] = 0.0
                if self.step_cnt[i] >= 4:
                    done[i] = 1.0
                    term[i * 2] = 0.5 if a0 == 1 else -0.5
                    self.step_cnt[i] = 0
                else:
                    done[i] = 0.0
                    term[i * 2] = 0.0
                term[i * 2 + 1] = 0.0
                trunc[i] = 0.0
            self._write_obs(obs_ptr, tok_ptr, mask_ptr, acted_ptr, active_ptr)

    cfg_sp = preset_config(
        "cpu-smoke",
        num_envs=8,
        rollout_len=8,
        total_updates=3,
        ppg_every=2,
        d_model=32,
        n_heads=4,
        n_layers=1,
        save_dir=str(tmp_path / "sp_run"),
        save_every=0,
        eval_every=0,
    )
    t_sp = RetaimTrainer(cfg_sp, env=_DummySpEnv(8))
    assert t_sp.turn_mode == "single_player"
    assert len(t_sp.train()) == 3

    # 4. Backward compatibility: existing Slice 3B checkpoint (if present locally) loads cleanly.
    ckpt_3b = Path("runs/slice3b/u001600/model.ema.safetensors")
    if ckpt_3b.exists():
        loaded = load_safetensors(ckpt_3b, require_critic=True)
        assert loaded.cfg.d_model == 256
