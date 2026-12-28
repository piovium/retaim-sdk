# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Tests for wave-batched `PyPokeSmSearchEvalEnv` and `evaluate_search_vs_baseline`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from retaim_sdk_train import _native
from retaim_sdk_train.eval_slice3 import evaluate_search_vs_baseline
from retaim_sdk_train.net import PlainCoreCtxConfig, PlainCoreCtxNet, export_safetensors, load_safetensors


def _build_actor_only(tmp_path: Path) -> PlainCoreCtxNet:
    env = _native.PyPokeBatchEnv(1, 7, 100, 1.0)
    cfg = PlainCoreCtxConfig.from_layout(env.layout(), d_model=64, n_heads=4, n_layers=2)
    full = PlainCoreCtxNet(cfg)
    ckpt = tmp_path / "actor.safetensors"
    export_safetensors(full, ckpt, include_critic=False)
    actor = load_safetensors(ckpt, device="cpu", require_critic=False)
    assert not actor.has_priv_critic
    return actor


def test_wave_batched_search_eval_vs_random_and_raw_nn(tmp_path: Path) -> None:
    actor = _build_actor_only(tmp_path)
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
        assert res["games"] == 8
        assert res["wins"] + res["losses"] + res["draws"] == 8
        assert 0.0 <= res["score"] <= 1.0
        lo, hi = res["paired_score_ci_95"]
        assert 0.0 <= lo <= hi <= 1.0
        assert 0.0 <= res["p_value"] <= 1.0


def test_search_eval_rejects_overlapping_wave_ptrs() -> None:
    env = _native.PyPokeSmSearchEvalEnv(2, "random", 2, 2, 1.5, 1, 1000, 42, 80)
    env.begin_turn()
    big = torch.zeros((env.max_wave_rows() * 2000,), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlapping"):
        env.prepare_eval_wave_ptrs(big.data_ptr(), big.data_ptr(), big.data_ptr())
