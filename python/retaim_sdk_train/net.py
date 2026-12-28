# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Clean-room MIT `PlainCoreCtxNet` (Core-K / Ctx-M Transformer).

Architecture:
- Public inputs: `obs_f32 [B, global_dim + (core + ctx) * token_feat_dim]`,
  `token_ids [B, core + ctx]`, `action_mask [B, action_dim]`.
- Privileged critic-only input: `priv_f32 [B, priv_dim]` (never fed to actor or public value head).
- Trunk: `n_layers` Pre-RMSNorm blocks of:
  1. Cross-Attention (`core` queries `ctx`, fused `cross_q` / `cross_kv`, optional QK-RMSNorm).
  2. Self-Attention (`core`, fused `qkv`, optional QK-RMSNorm).
  3. `ReLU^2` FFN (`ffn_mult = 2` default).
- Heads:
  - Elementwise logit soft-cap (`cap * tanh(raw / cap)`) masked policy head.
  - Public HL-Gauss distributional value head (`value_hl`, safe for inference/search).
  - Privileged IAAC HL-Gauss critic head (`critic_hl`, training-only).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
from torch import nn

SDK_CHECKPOINT_FORMAT = "retaim-sdk-v1"
ARCH_PLAIN_CORE_CTX = "plain-core-ctx"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, init_scale: float = 1.0) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.full((dim,), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms * self.weight.float()).to(dtype=x.dtype)


@dataclass
class PlainCoreCtxConfig:
    global_dim: int
    core_tokens: int
    ctx_tokens: int
    token_feat_dim: int
    vocab_size: int
    priv_dim: int
    action_dim: int
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: int = 2
    hl_bins: int = 31
    hl_sigma_ratio: float = 0.75
    radial_soft_cap: float = 30.0
    qk_norm: bool = True
    peri_ln: bool = True

    def __post_init__(self) -> None:
        if self.global_dim < 1:
            raise ValueError(f"global_dim must be >= 1, got {self.global_dim}")
        if self.core_tokens < 1:
            raise ValueError(f"core_tokens must be >= 1, got {self.core_tokens}")
        if self.ctx_tokens < 0:
            raise ValueError(f"ctx_tokens must be >= 0, got {self.ctx_tokens}")
        if self.token_feat_dim < 1:
            raise ValueError(f"token_feat_dim must be >= 1, got {self.token_feat_dim}")
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.priv_dim < 0:
            raise ValueError(f"priv_dim must be >= 0, got {self.priv_dim}")
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}")
        if self.d_model < 1 or self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be positive and divisible by n_heads ({self.n_heads})")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.ffn_mult < 1:
            raise ValueError(f"ffn_mult must be >= 1, got {self.ffn_mult}")
        if self.hl_bins < 2:
            raise ValueError(f"hl_bins must be >= 2, got {self.hl_bins}")

    @property
    def num_tokens(self) -> int:
        return self.core_tokens + self.ctx_tokens

    @property
    def obs_f32_dim(self) -> int:
        return self.global_dim + self.num_tokens * self.token_feat_dim

    @property
    def hl_sigma(self) -> float:
        return self.hl_sigma_ratio * (2.0 / float(self.hl_bins))

    @classmethod
    def from_layout(cls, layout: dict[str, int], **overrides: Any) -> PlainCoreCtxConfig:
        return cls(
            global_dim=int(layout["global_dim"]),
            core_tokens=int(layout["core_tokens"]),
            ctx_tokens=int(layout["ctx_tokens"]),
            token_feat_dim=int(layout["token_feat_dim"]),
            vocab_size=int(layout["vocab_size"]),
            priv_dim=int(layout["priv_dim"]),
            action_dim=int(layout["action_dim"]),
            **overrides,
        )


class CoreCtxBlock(nn.Module):
    """Pre-RMSNorm Cross-Attention (core->ctx) + Self-Attention (core) + ReLU^2 FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int,
        qk_norm: bool,
        *,
        peri_ln: bool = True,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qk_norm = qk_norm
        post_scale = 1.0 / math.sqrt(3.0 * max(1, n_layers))

        self.cross_norm_q = RMSNorm(d_model)
        self.cross_norm_kv = RMSNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_o = nn.Linear(d_model, d_model, bias=False)
        self.cross_q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.cross_k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.cross_post_norm = RMSNorm(d_model, init_scale=post_scale) if peri_ln else nn.Identity()

        self.self_norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.self_k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.self_post_norm = RMSNorm(d_model, init_scale=post_scale) if peri_ln else nn.Identity()

        ffn_dim = d_model * ffn_mult
        self.ffn_norm = RMSNorm(d_model)
        self.relu_fc1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.relu_fc2 = nn.Linear(ffn_dim, d_model, bias=False)
        self.ffn_post_norm = RMSNorm(d_model, init_scale=post_scale) if peri_ln else nn.Identity()

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        return x.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, h, s, hd = x.shape
        return x.transpose(1, 2).contiguous().view(b, s, h * hd)

    def forward(self, core: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # 1. Cross-Attention: core attends to ctx.
        if ctx.shape[1] > 0:
            q = self._split_heads(self.cross_q(self.cross_norm_q(core)))
            kv = self.cross_kv(self.cross_norm_kv(ctx))
            k, v = kv.chunk(2, dim=-1)
            k = self.cross_k_norm(self._split_heads(k))
            q = self.cross_q_norm(q)
            v = self._split_heads(v)
            cross_out = F.scaled_dot_product_attention(q, k, v)
            core = core + self.cross_post_norm(self.cross_o(self._merge_heads(cross_out)))

        # 2. Self-Attention over core.
        qkv = self.qkv(self.self_norm(core))
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.self_q_norm(self._split_heads(q))
        k = self.self_k_norm(self._split_heads(k))
        v = self._split_heads(v)
        self_out = F.scaled_dot_product_attention(q, k, v)
        core = core + self.self_post_norm(self.o_proj(self._merge_heads(self_out)))

        # 3. ReLU^2 FFN.
        h = F.relu(self.relu_fc1(self.ffn_norm(core)))
        core = core + self.ffn_post_norm(self.relu_fc2(h * h))
        return core


class PlainCoreCtxNet(nn.Module):
    """Game-agnostic Core-K / Ctx-M Transformer actor + public value + privileged IAAC critic."""

    def __init__(self, cfg: PlainCoreCtxConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.token_emb = nn.Embedding(max(1, cfg.vocab_size), d)
        self.token_fc = nn.Linear(max(1, cfg.token_feat_dim), d, bias=True)
        self.pos_emb = nn.Parameter(torch.randn(1, max(1, cfg.num_tokens), d) * 0.02)
        self.global_fc = nn.Linear(max(1, cfg.global_dim), d, bias=True)
        self.embed_norm = RMSNorm(d)

        self.blocks = nn.ModuleList(
            [
                CoreCtxBlock(
                    d,
                    cfg.n_heads,
                    cfg.ffn_mult,
                    cfg.qk_norm,
                    peri_ln=cfg.peri_ln,
                    n_layers=cfg.n_layers,
                )
                for _ in range(cfg.n_layers)
            ]
        )

        self.actor_norm = RMSNorm(d)
        self.actor_fc1 = nn.Linear(d, d, bias=True)
        self.actor_fc2 = nn.Linear(d, d, bias=True)
        self.policy_head = nn.Linear(d, cfg.action_dim, bias=True)
        self.value_hl = nn.Linear(d, cfg.hl_bins, bias=True)

        self.has_priv_critic = cfg.priv_dim > 0
        if self.has_priv_critic:
            self.priv_fc = nn.Linear(cfg.priv_dim, d, bias=True)
            self.critic_norm = RMSNorm(d)
            self.critic_fc1 = nn.Linear(d, d, bias=True)
            self.critic_fc2 = nn.Linear(d, d, bias=True)
            self.critic_hl = nn.Linear(d, cfg.hl_bins, bias=True)
        else:
            self.priv_fc = None
            self.critic_norm = None
            self.critic_fc1 = None
            self.critic_fc2 = None
            self.critic_hl = None

        centers = torch.linspace(-1.0 + 1.0 / cfg.hl_bins, 1.0 - 1.0 / cfg.hl_bins, cfg.hl_bins)
        self.register_buffer("hl_centers", centers, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=1.0 / math.sqrt(max(1, m.in_features)) * 0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.policy_head.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.value_hl.weight, mean=0.0, std=0.01)
        if self.critic_hl is not None:
            nn.init.normal_(self.critic_hl.weight, mean=0.0, std=0.01)

    def hl_expectation(self, hl_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(hl_logits.float(), dim=-1)
        return (probs * self.hl_centers.float()).sum(dim=-1)

    def forward(
        self,
        obs_f32: torch.Tensor,
        token_ids: torch.Tensor,
        action_mask: torch.Tensor,
        priv_f32: torch.Tensor | None = None,
        *,
        return_trunk_rms: bool = False,
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        bsz = obs_f32.shape[0]
        g_feat = obs_f32[:, : cfg.global_dim]
        tok_feat = obs_f32[:, cfg.global_dim :].view(bsz, cfg.num_tokens, cfg.token_feat_dim)

        clamped_ids = token_ids.long().clamp(0, max(0, cfg.vocab_size - 1))
        x = self.token_emb(clamped_ids) + self.token_fc(tok_feat) + self.pos_emb[:, : cfg.num_tokens, :]
        g_proj = self.global_fc(g_feat)

        core = self.embed_norm(x[:, : cfg.core_tokens, :] + g_proj.unsqueeze(1))
        ctx = self.embed_norm(x[:, cfg.core_tokens :, :])
        for blk in self.blocks:
            core = blk(core, ctx)

        pooled = self.actor_norm(core.mean(dim=1) + g_proj)
        h_a = F.relu(self.actor_fc1(pooled))
        h_a = pooled + self.actor_fc2(h_a * h_a)

        raw_logits = self.policy_head(h_a).float()
        if cfg.radial_soft_cap > 0.0:
            cap = float(cfg.radial_soft_cap)
            raw_logits = cap * torch.tanh(raw_logits / cap)

        mask_bool = action_mask > 0.5
        any_legal = mask_bool.any(dim=-1, keepdim=True)
        safe_mask = torch.where(any_legal, mask_bool, torch.ones_like(mask_bool))
        masked_logits = raw_logits.masked_fill(~safe_mask, -1e9)

        pub_hl = self.value_hl(h_a).float()
        v_pub = self.hl_expectation(pub_hl)

        if self.has_priv_critic and priv_f32 is not None:
            assert self.priv_fc is not None
            assert self.critic_norm is not None
            assert self.critic_fc1 is not None
            assert self.critic_fc2 is not None
            assert self.critic_hl is not None
            c_in = self.critic_norm(pooled + self.priv_fc(priv_f32))
            h_c = F.relu(self.critic_fc1(c_in))
            h_c = c_in + self.critic_fc2(h_c * h_c)
            crit_hl = self.critic_hl(h_c).float()
            v_crit = self.hl_expectation(crit_hl)
        else:
            crit_hl = pub_hl
            v_crit = v_pub

        out: dict[str, torch.Tensor] = {
            "logits": masked_logits,
            "raw_logits": raw_logits,
            "pub_hl_logits": pub_hl,
            "v_pub": v_pub,
            "crit_hl_logits": crit_hl,
            "v_crit": v_crit,
        }
        if return_trunk_rms:
            out["trunk_rms"] = core.float().pow(2).mean().sqrt()
        return out


_CRITIC_PREFIXES = ("priv_fc.", "critic_norm.", "critic_fc1.", "critic_fc2.", "critic_hl.")


def export_safetensors(
    model: PlainCoreCtxNet,
    path: str | Path,
    *,
    include_critic: bool = True,
) -> None:
    """Export FP32 `.safetensors` atomically with fail-closed metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if not include_critic and name.startswith(_CRITIC_PREFIXES):
            continue
        tensors[name] = p.detach().to(device="cpu", dtype=torch.float32).contiguous()
    meta = {
        "sdk_format": SDK_CHECKPOINT_FORMAT,
        "arch": ARCH_PLAIN_CORE_CTX,
        "include_critic": "1" if include_critic else "0",
        "radial_soft_cap": str(float(model.cfg.radial_soft_cap)),
        "config_json": json.dumps(asdict(model.cfg), sort_keys=True),
    }
    tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    st_save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, out_path)


def load_safetensors(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    require_critic: bool = False,
) -> PlainCoreCtxNet:
    """Load and fail-closed verify a `PlainCoreCtxNet` `.safetensors` checkpoint."""
    in_path = Path(path)
    with safe_open(str(in_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if meta.get("sdk_format") != SDK_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint format {meta.get('sdk_format')!r} in {in_path}")
    if meta.get("arch") != ARCH_PLAIN_CORE_CTX:
        raise ValueError(f"Unsupported architecture {meta.get('arch')!r} in {in_path}")
    if "config_json" not in meta:
        raise ValueError(f"Missing config_json metadata in {in_path}")
    cfg = PlainCoreCtxConfig(**json.loads(meta["config_json"]))
    include_critic = meta.get("include_critic", "1") == "1"
    if require_critic and not include_critic:
        raise ValueError(f"Checkpoint {in_path} was exported without privileged critic weights")

    if not include_critic:
        cfg.priv_dim = 0
    model = PlainCoreCtxNet(cfg)
    tensors = st_load_file(str(in_path), device="cpu")
    expected_keys = {name for name, _ in model.named_parameters()}
    actual_keys = set(tensors.keys())
    missing = expected_keys - actual_keys
    extra = actual_keys - expected_keys
    if missing or extra:
        raise ValueError(f"Key mismatch in {in_path}: missing={sorted(missing)}, extra={sorted(extra)}")
    for name, tensor in tensors.items():
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Non-finite weights detected in {in_path}: tensor {name!r}")
    model.load_state_dict(tensors, strict=True)
    return model.to(device=device)
