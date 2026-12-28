# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Unit tests for `PlainCoreCtxNet`, checkpoint fail-closed safety, and sliced optimizers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from retaim_sdk_train.net import (
    PlainCoreCtxConfig,
    PlainCoreCtxNet,
    export_safetensors,
    load_safetensors,
)
from retaim_sdk_train.pfsp import PfspPool, SimultaneousRolloutSplit
from retaim_sdk_train.sliced_muon import (
    SlicedMuon,
    build_sliced_muon_param_groups,
    build_sliced_soap_param_groups,
    sliced_muon_coverage,
)
from retaim_sdk_train.sliced_soap import SlicedSOAP
from retaim_sdk_train.spot_ops import load_optimizer_safetensors, save_optimizer_safetensors
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file


def _tiny_cfg() -> PlainCoreCtxConfig:
    return PlainCoreCtxConfig(
        global_dim=16,
        core_tokens=8,
        ctx_tokens=6,
        token_feat_dim=12,
        vocab_size=64,
        priv_dim=10,
        action_dim=7,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_mult=2,
        radial_soft_cap=30.0,
    )


def test_plain_core_ctx_mask_softcap_and_safetensors_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = PlainCoreCtxNet(cfg).eval()
    bsz = 4
    obs = torch.randn(bsz, cfg.obs_f32_dim)
    tok = torch.randint(0, cfg.vocab_size, (bsz, cfg.num_tokens), dtype=torch.int32)
    mask = torch.tensor(
        [
            [1, 0, 1, 0, 0, 1, 0],
            [0, 1, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 1],
            [0, 0, 0, 1, 1, 0, 0],
        ],
        dtype=torch.float32,
    )
    priv = torch.randn(bsz, cfg.priv_dim)

    out = model(obs, tok, mask, priv)
    assert out["raw_logits"].abs().max().item() <= cfg.radial_soft_cap + 1e-5
    illegal = mask < 0.5
    assert (out["logits"][illegal] <= -1e8).all()

    ckpt = tmp_path / "model.safetensors"
    export_safetensors(model, ckpt, include_critic=True)
    reloaded = load_safetensors(ckpt, require_critic=True).eval()
    out2 = reloaded(obs, tok, mask, priv)
    assert torch.allclose(out["logits"], out2["logits"], atol=1e-6)
    assert torch.allclose(out["v_crit"], out2["v_crit"], atol=1e-6)

    # Actor-only export excludes critic keys and fails closed when require_critic=True.
    actor_ckpt = tmp_path / "actor.safetensors"
    export_safetensors(model, actor_ckpt, include_critic=False)
    with pytest.raises(ValueError, match="without privileged critic"):
        load_safetensors(actor_ckpt, require_critic=True)
    actor_only = load_safetensors(actor_ckpt, require_critic=False).eval()
    assert not actor_only.has_priv_critic
    actor_only_2 = load_safetensors(actor_ckpt, require_critic=False).eval()
    ao1 = actor_only(obs, tok, mask, priv)
    ao2 = actor_only_2(obs, tok, mask, priv)
    assert torch.allclose(out["v_pub"], ao1["v_pub"], atol=1e-6)
    assert torch.equal(ao1["v_crit"], ao1["v_pub"])
    assert torch.equal(ao1["v_crit"], ao2["v_crit"])

    # Non-finite checkpoint tensors must fail closed.
    nan_ckpt = tmp_path / "nan.safetensors"
    with safe_open(str(ckpt), framework="pt", device="cpu") as f:
        nan_tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        meta_orig = f.metadata()
    first_key = next(iter(nan_tensors))
    nan_tensors[first_key][0] = float("nan")
    st_save_file(nan_tensors, str(nan_ckpt), metadata=meta_orig)
    with pytest.raises(ValueError, match="Non-finite weights"):
        load_safetensors(nan_ckpt)

    # Corrupted metadata must fail closed.
    bad_ckpt = tmp_path / "bad.safetensors"
    with safe_open(str(ckpt), framework="pt", device="cpu") as f:
        bad_tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    st_save_file(bad_tensors, str(bad_ckpt), metadata={"sdk_format": "unknown"})
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        load_safetensors(bad_ckpt)


def test_sliced_soap_and_muon_routing_step_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = PlainCoreCtxNet(cfg)

    soap_grps, adam_grps = build_sliced_soap_param_groups(model, lr=3e-4, adamw_lr=3e-4)
    cov = sliced_muon_coverage(model, soap_grps)
    assert cov["slice_tensor_counts"].get(3) == cfg.n_layers  # qkv
    assert cov["slice_tensor_counts"].get(2) == cfg.n_layers  # cross_kv
    assert cov["coverage_frac"] > 0.5

    opt_soap = SlicedSOAP(soap_grps)
    opt_adam = torch.optim.AdamW(adam_grps)

    obs = torch.randn(4, cfg.obs_f32_dim)
    tok = torch.randint(0, cfg.vocab_size, (4, cfg.num_tokens), dtype=torch.int32)
    mask = torch.ones(4, cfg.action_dim)
    priv = torch.randn(4, cfg.priv_dim)
    out = model(obs, tok, mask, priv)
    loss = out["raw_logits"].pow(2).mean() + out["v_pub"].pow(2).mean() + out["v_crit"].pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"dead grad: {name}"
    opt_soap.step()
    opt_adam.step()

    opt_ckpt = tmp_path / "opt.safetensors"
    save_optimizer_safetensors(opt_ckpt, [opt_soap, opt_adam])
    opt_soap2 = SlicedSOAP(soap_grps)
    opt_adam2 = torch.optim.AdamW(adam_grps)
    load_optimizer_safetensors(opt_ckpt, [opt_soap2, opt_adam2])
    assert len(opt_soap2.state) == len(opt_soap.state)

    # Also smoke-test SlicedMuon.
    muon_grps, adam_grps2 = build_sliced_muon_param_groups(model, lr=1e-3, adamw_lr=3e-4)
    opt_muon = SlicedMuon(muon_grps)
    opt_adam_m = torch.optim.AdamW(adam_grps2)
    opt_muon.zero_grad(set_to_none=True)
    opt_adam_m.zero_grad(set_to_none=True)
    out2 = model(obs, tok, mask, priv)
    (out2["raw_logits"].pow(2).mean() + out2["v_crit"].pow(2).mean() + out2["v_pub"].pow(2).mean()).backward()
    opt_muon.step()
    opt_adam_m.step()
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_rmsnorm_preserves_bf16_dtype() -> None:
    cfg = _tiny_cfg()
    model = PlainCoreCtxNet(cfg).to(dtype=torch.bfloat16).eval()
    obs = torch.randn(2, cfg.obs_f32_dim, dtype=torch.bfloat16)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.num_tokens), dtype=torch.int32)
    mask = torch.ones(2, cfg.action_dim, dtype=torch.float32)
    priv = torch.randn(2, cfg.priv_dim, dtype=torch.bfloat16)
    out = model(obs, tok, mask, priv)
    assert torch.isfinite(out["logits"]).all()
    assert torch.isfinite(out["v_crit"]).all()

    # Verify RMSNorm itself preserves BF16 (never upcasts q/k to FP32).
    x_bf16 = torch.randn(2, 4, cfg.d_model, dtype=torch.bfloat16)
    assert model.actor_norm(x_bf16).dtype == torch.bfloat16


def test_pfsp_pool_no_duplicate_anchors_and_even_split() -> None:
    cfg = _tiny_cfg()
    model = PlainCoreCtxNet(cfg)
    pool = PfspPool(seed=7, anchor_every=50)
    for upd in range(0, 600, 50):
        pool.add_snapshot(model, update=upd)
    ids = [e.entry_id for e in pool.all_entries()]
    assert len(ids) == len(set(ids)), f"Duplicate PFSP entry IDs detected: {ids}"

    split = SimultaneousRolloutSplit(num_envs=6, pfsp_frac=0.25)
    assert split.n_pfsp % 2 == 0
    if split.n_pfsp > 0:
        pfsp_mask = split.learner_seat_mask[split.n_sp :]
        assert int(pfsp_mask[:, 0].sum().item()) == int(pfsp_mask[:, 1].sum().item())


def test_peri_ln_trunk_rms_bounded_and_post_norm_decay_routing(tmp_path: Path) -> None:
    torch.manual_seed(42)
    for peri_ln in (True, False):
        cfg = PlainCoreCtxConfig(
            global_dim=16,
            core_tokens=8,
            ctx_tokens=6,
            token_feat_dim=12,
            vocab_size=64,
            priv_dim=10,
            action_dim=7,
            d_model=64,
            n_heads=4,
            n_layers=6,
            ffn_mult=2,
            peri_ln=peri_ln,
        )
        model = PlainCoreCtxNet(cfg).eval()
        obs = torch.randn(8, cfg.obs_f32_dim)
        tok = torch.randint(0, cfg.vocab_size, (8, cfg.num_tokens), dtype=torch.int32)
        mask = torch.ones(8, cfg.action_dim)
        out = model(obs, tok, mask, return_trunk_rms=True)
        if peri_ln:
            assert float(out["trunk_rms"].item()) < 3.0
            _soap_grps, adam_grps = build_sliced_soap_param_groups(model, lr=2e-4, adamw_lr=2e-4, adamw_wd=1e-2)
            decay_params = {id(p) for g in adam_grps if g["weight_decay"] > 0.0 for p in g["params"]}
            post_norm_params = [p for name, p in model.named_parameters() if "post_norm" in name]
            assert len(post_norm_params) == 3 * cfg.n_layers
            assert all(id(p) in decay_params for p in post_norm_params)
        ckpt = tmp_path / f"peri_{int(peri_ln)}.safetensors"
        export_safetensors(model, ckpt, include_critic=True)
        reloaded = load_safetensors(ckpt, require_critic=True).eval()
        assert reloaded.cfg.peri_ln is peri_ln
        out2 = reloaded(obs, tok, mask)
        assert torch.allclose(out["logits"], out2["logits"], atol=1e-6)
