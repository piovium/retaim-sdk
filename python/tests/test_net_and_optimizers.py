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
    assert torch.allclose(out["v_pub"], actor_only(obs, tok, mask)["v_pub"], atol=1e-6)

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
