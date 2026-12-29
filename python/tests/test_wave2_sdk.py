# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Wave 2 smoke tests: clean module invocation and legacy opp-ability encoder toggle."""

from __future__ import annotations

import subprocess
import sys

import torch
from retaim_sdk_train import _native


def test_eval_slice3_module_has_no_runpy_warning() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "retaim_sdk_train.eval_slice3", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--legacy-no-opp-ability" in res.stdout
    assert "--compile" in res.stdout
    assert "RuntimeWarning" not in res.stderr


def test_poke_batch_env_legacy_no_opp_ability_flag() -> None:
    env_new = _native.PyPokeBatchEnv(2, 42, 150, 1.0, 0.0, True)
    env_leg = _native.PyPokeBatchEnv(2, 42, 150, 1.0, 0.0, False)
    lay = env_new.layout()
    b = 4
    obs_n = torch.empty((b, lay["obs_f32_dim"]), dtype=torch.float32)
    tok_n = torch.empty((b, lay["num_tokens"]), dtype=torch.int32)
    msk_n = torch.empty((b, lay["action_dim"]), dtype=torch.float32)
    prv_n = torch.empty((b, lay["priv_dim"]), dtype=torch.float32)
    act_n = torch.empty((b,), dtype=torch.float32)
    av_n = torch.empty((b,), dtype=torch.float32)
    obs_l = torch.empty_like(obs_n)
    tok_l = torch.empty_like(tok_n)
    msk_l = torch.empty_like(msk_n)
    prv_l = torch.empty_like(prv_n)
    act_l = torch.empty_like(act_n)
    av_l = torch.empty_like(av_n)
    env_new.observe_into_ptrs(
        obs_n.data_ptr(), tok_n.data_ptr(), msk_n.data_ptr(), prv_n.data_ptr(), act_n.data_ptr(), av_n.data_ptr()
    )
    env_leg.observe_into_ptrs(
        obs_l.data_ptr(), tok_l.data_ptr(), msk_l.data_ptr(), prv_l.data_ptr(), act_l.data_ptr(), av_l.data_ptr()
    )
    assert torch.equal(msk_n, msk_l)
    # Ctx [32..38] opp ability slots are zeroed in legacy mode.
    core_n = lay["core_tokens"]
    assert torch.all(tok_l[:, core_n + 32 : core_n + 38] == 0)
