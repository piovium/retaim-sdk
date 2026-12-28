# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""End-to-end `u1..u5` CPU smoke test over `PyPokeBatchEnv` and `PyPokeVsBaselineEnv`."""

from __future__ import annotations

from pathlib import Path

from retaim_sdk_train.net import load_safetensors
from retaim_sdk_train.trainer import RetaimTrainer, evaluate_vs_baseline, preset_config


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
    assert (latest_dir / "optimizer.safetensors").exists()

    ema = load_safetensors(latest_dir / "model.ema.safetensors", require_critic=True)
    ev = evaluate_vs_baseline(ema, "random", num_games=16, seed=123, max_turns=100, device="cpu")
    assert ev["games"] == 16
    assert 0.0 <= ev["score"] <= 1.0
    assert ev["wins"] + ev["losses"] + ev["draws"] == 16
