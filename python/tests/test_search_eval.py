# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Tests for wave-batched `PyPokeSmSearchEvalEnv`, `eval_slice3`, and stats edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from retaim_sdk_train import _native
from retaim_sdk_train.eval_slice3 import _paired_stats, evaluate_search_vs_baseline
from retaim_sdk_train.net import PlainCoreCtxConfig, PlainCoreCtxNet, export_safetensors, load_safetensors


def _build_models(tmp_path: Path) -> tuple[PlainCoreCtxNet, PlainCoreCtxNet]:
    env = _native.PyPokeBatchEnv(1, 7, 100, 1.0)
    cfg = PlainCoreCtxConfig.from_layout(env.layout(), d_model=64, n_heads=4, n_layers=2)
    full = PlainCoreCtxNet(cfg)
    full_ckpt = tmp_path / "full.safetensors"
    actor_ckpt = tmp_path / "actor.safetensors"
    export_safetensors(full, full_ckpt, include_critic=True)
    export_safetensors(full, actor_ckpt, include_critic=False)
    loaded_full = load_safetensors(full_ckpt, device="cpu", require_critic=True)
    loaded_actor = load_safetensors(actor_ckpt, device="cpu", require_critic=False)
    assert loaded_full.has_priv_critic
    assert not loaded_actor.has_priv_critic
    return loaded_full, loaded_actor


def test_wave_batched_search_eval_vs_random_and_raw_nn(tmp_path: Path) -> None:
    _full, actor = _build_models(tmp_path)
    for opp in ("random", "raw_nn"):
        res = evaluate_search_vs_baseline(
            actor,
            opp,
            num_games=8,
            search_worlds=2,
            sims_per_world=4,
            seed=99,
            max_turns=80,
            device="cpu",
        )
        assert res["mode"] == "search"
        assert res["games"] == 8
        assert res["wins"] + res["losses"] + res["draws"] == 8
        assert 0.0 <= res["score"] <= 1.0
        lo, hi = res["paired_score_ci_95"]
        assert 0.0 <= lo <= hi <= 1.0
        assert 0.0 <= res["p_value"] <= 1.0


def test_search_eval_det_critic_mode_and_actor_only_rejection(tmp_path: Path) -> None:
    full, actor = _build_models(tmp_path)
    with pytest.raises(ValueError, match="use_det_critic=True"):
        evaluate_search_vs_baseline(actor, "random", num_games=4, use_det_critic=True, search_worlds=1, sims_per_world=2)
    res = evaluate_search_vs_baseline(
        full,
        "random",
        num_games=4,
        use_det_critic=True,
        search_worlds=2,
        sims_per_world=4,
        seed=55,
        max_turns=60,
    )
    assert res["use_det_critic"] is True
    assert res["games"] == 4


def test_search_eval_rejects_overlapping_wave_ptrs_and_bad_state_machine() -> None:
    layout = _native.PyPokeBatchEnv(1, 7, 100, 1.0).layout()
    obs_dim = int(layout["obs_f32_dim"])
    num_tokens = int(layout["num_tokens"])
    action_dim = int(layout["action_dim"])

    env = _native.PyPokeSmSearchEvalEnv(2, "random", 2, 2, 1.5, 2.0, False, 1, 1000, 42, 80)
    env.begin_turn()
    max_rows = env.max_wave_rows()
    big = torch.zeros((max_rows * obs_dim,), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlapping"):
        env.prepare_eval_wave_ptrs(big.data_ptr(), big.data_ptr(), big.data_ptr(), 0)

    # Valid prepare without apply must fail closed on second prepare AND finish_turn.
    obs = torch.zeros((max_rows, obs_dim), dtype=torch.float32)
    tok = torch.zeros((max_rows, num_tokens), dtype=torch.int32)
    mask = torch.zeros((max_rows, action_dim), dtype=torch.float32)
    n_rows = env.prepare_eval_wave_ptrs(obs.data_ptr(), tok.data_ptr(), mask.data_ptr(), 0)
    assert n_rows > 0
    with pytest.raises(ValueError, match="apply_eval_wave_ptrs"):
        env.prepare_eval_wave_ptrs(obs.data_ptr(), tok.data_ptr(), mask.data_ptr(), 0)
    with pytest.raises(ValueError, match="apply_eval_wave_ptrs"):
        env.finish_turn(0)


def test_paired_stats_edge_cases() -> None:
    one_pair = _paired_stats([1.0, 1.0], [20, 22], 0.1, "random")
    assert one_pair["paired_se"] is None
    assert one_pair["p_value"] == 1.0
    assert one_pair["paired_score_ci_95"] == [0.0, 1.0]

    sweep_4 = _paired_stats([1.0] * 8, [20] * 8, 0.2, "random")
    assert sweep_4["paired_se"] == 0.0
    assert abs(sweep_4["p_value"] - 0.125) < 1e-12
    assert sweep_4["paired_score_ci_95"][0] < 1.0
    assert sweep_4["seat_0_score"] == 1.0
    assert sweep_4["seat_1_score"] == 1.0
