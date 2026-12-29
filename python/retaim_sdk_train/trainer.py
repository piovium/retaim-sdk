# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Simultaneous-move R-NaD + PPO + Lean-PPG + IAAC + DeferredMcBuffer trainer.

Runs identically on CPU (smoke verification) and CUDA Blackwell (bf16 autocast over FP32
master weights and shadow nets) with zero game-specific code outside the injected env factory.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file

from . import _native
from .deferred_mc import DeferredMcBuffer
from .health_gate import HealthGateConfig, HealthGateState, preflight_ratio_probe
from .net import PlainCoreCtxConfig, PlainCoreCtxNet, export_safetensors, load_safetensors
from .pfsp import PfspEntry, PfspPool, SimultaneousRolloutSplit, snapshot_net_cpu
from .sliced_muon import (
    SlicedMuon,
    build_sliced_muon_param_groups,
    build_sliced_soap_param_groups,
    sliced_muon_coverage,
)
from .sliced_soap import SlicedSOAP
from .spot_ops import (
    AsyncGenerationCheckpointer,
    SpotPreemptionWatcher,
    _pack_optimizer_tensors,
    load_optimizer_safetensors,
    write_json_atomic,
)
from .targets import (
    compute_alternating_gae_z_targets,
    compute_simultaneous_gae_z_targets,
    hl_gauss_targets,
)


@dataclass
class TrainConfig:
    preset: str = "cpu-smoke"
    num_envs: int = 8
    rollout_len: int = 16
    total_updates: int = 5
    max_turns: int = 150
    pfsp_frac: float = 0.25
    pfsp_snapshot_every: int = 2
    optimizer: str = "sliced-soap"
    lr: float = 3e-4
    adamw_lr: float = 3e-4
    weight_decay: float = 1e-2
    soap_freq: int = 20
    gamma: float = 0.995
    gae_lambda: float = 0.95
    rnad_eta: float = 0.05
    rnad_eta_end: float | None = None
    rnad_reg_interval: int = 50
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    ent_coef_end: float | None = None
    vf_coef: float = 0.5
    pub_vf_coef: float = 0.25
    ppo_epochs: int = 2
    minibatches: int = 2
    max_grad_norm: float = 1.0
    ppg_every: int = 2
    ppg_epochs: int = 1
    ppg_lr: float = 1e-4
    ppg_max_steps: int = 8
    ppg_micro_bsz: int = 2048
    ppg_beta_clone: float = 1.0
    shaping_scale_init: float = 0.0
    shaping_decay_frac: float = 0.25
    compile_mode: str = "none"
    reset_ema_on_resume: bool = False
    ema_decay: float = 0.995
    ema_taper_end: float = 0.80
    wsd_decay_frac: float = 0.20
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ffn_mult: int = 2
    peri_ln: bool = True
    device: str = "cpu"
    amp_bf16: bool = False
    seed: int = 42
    save_dir: str = "runs/sdk_train"
    save_every: int = 25
    eval_every: int = 0
    eval_games: int = 64
    eval_baseline: str = "random"
    resume_from: str | None = None
    gcs_prefix: str | None = None


def preset_config(name: str, **overrides: Any) -> TrainConfig:
    if name == "cpu-smoke":
        cfg = TrainConfig(preset=name)
    elif name == "blackwell-poke":
        cfg = TrainConfig(
            preset=name,
            num_envs=512,
            rollout_len=64,
            total_updates=1600,
            pfsp_frac=0.25,
            pfsp_snapshot_every=15,
            optimizer="sliced-soap",
            lr=2e-4,
            adamw_lr=2e-4,
            weight_decay=1e-2,
            soap_freq=20,
            gamma=1.0,
            gae_lambda=0.95,
            rnad_eta=0.025,
            rnad_eta_end=0.008,
            rnad_reg_interval=40,
            ent_coef=0.015,
            ent_coef_end=0.004,
            vf_coef=0.25,
            pub_vf_coef=0.25,
            max_grad_norm=0.5,
            ppo_epochs=1,
            minibatches=8,
            ppg_every=4,
            ppg_epochs=1,
            ppg_lr=1e-4,
            ppg_max_steps=8,
            ppg_micro_bsz=8192,
            shaping_scale_init=0.15,
            shaping_decay_frac=0.20,
            compile_mode="default",
            d_model=256,
            n_heads=8,
            n_layers=6,
            ffn_mult=2,
            peri_ln=True,
            device="cuda",
            amp_bf16=True,
            save_every=100,
            eval_every=100,
            eval_games=256,
            eval_baseline="blind_eval_1ply",
        )
    else:
        raise ValueError(f"Unknown preset: {name}")
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"Unknown TrainConfig field: {k}")
        setattr(cfg, k, v)
    return cfg


def _safe_action_mask(action_mask: torch.Tensor) -> torch.Tensor:
    mask_b = action_mask > 0.5
    any_ok = mask_b.any(dim=-1, keepdim=True)
    return torch.where(any_ok, mask_b, torch.ones_like(mask_b))


def _masked_log_probs_and_entropy(
    logits: torch.Tensor, action_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact masked FP32 `log_probs` and Shannon entropy without illegal-mass NaNs."""
    safe_mask = _safe_action_mask(action_mask)
    clean_logits = logits.float().masked_fill(~safe_mask, -1e9)
    log_p = F.log_softmax(clean_logits, dim=-1)
    probs = log_p.exp().masked_fill(~safe_mask, 0.0)
    safe_lp = log_p.masked_fill(~safe_mask, 0.0)
    ent = -(probs * safe_lp).sum(dim=-1)
    return log_p, ent


def _masked_probs(log_p: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    safe_mask = _safe_action_mask(action_mask)
    probs = log_p.exp().masked_fill(~safe_mask, 0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _masked_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Compute exact `KL(softmax(p_logits) || softmax(q_logits))` over legal actions."""
    safe_mask = _safe_action_mask(action_mask)
    lp_p = F.log_softmax(p_logits.float().masked_fill(~safe_mask, -1e9), dim=-1)
    lp_q = F.log_softmax(q_logits.float().masked_fill(~safe_mask, -1e9), dim=-1)
    p = lp_p.exp().masked_fill(~safe_mask, 0.0)
    diff = (lp_p - lp_q).masked_fill(~safe_mask, 0.0)
    return (p * diff).sum(dim=-1).clamp_min(0.0)


def _hl_ce_loss(hl_logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(hl_logits.float(), dim=-1)
    return -(target_probs.float() * log_p).sum(dim=-1)


def _ema_update(ema_net: PlainCoreCtxNet, src_net: PlainCoreCtxNet, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_src in zip(ema_net.parameters(), src_net.parameters(), strict=True):
            p_ema.mul_(decay).add_(p_src.detach(), alpha=1.0 - decay)


def _lr_schedule_mult(update: int, total_updates: int, decay_frac: float) -> float:
    """WSD (Warmup-Stable-Decay) multiplier."""
    warmup = max(1, min(10, total_updates // 10))
    if update <= warmup:
        return float(update) / float(warmup)
    decay_start = int(total_updates * (1.0 - max(0.0, min(0.9, decay_frac))))
    if update <= decay_start:
        return 1.0
    rem = max(1, total_updates - decay_start)
    prog = min(1.0, float(update - decay_start) / float(rem))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _ema_decay_at(update: int, total_updates: int, cfg: TrainConfig) -> float:
    decay_start = int(total_updates * (1.0 - max(0.0, min(0.9, cfg.wsd_decay_frac))))
    if update <= decay_start:
        target = cfg.ema_decay
    else:
        rem = max(1, total_updates - decay_start)
        prog = min(1.0, float(update - decay_start) / float(rem))
        target = cfg.ema_decay + prog * (cfg.ema_taper_end - cfg.ema_decay)
    return min(target, float(update + 1) / float(update + 10))


def _wsd_taper_value(start: float, end: float | None, update: int, total_updates: int, decay_frac: float) -> float:
    if end is None:
        return float(start)
    decay_start = int(total_updates * (1.0 - max(0.0, min(0.9, decay_frac))))
    if update <= decay_start:
        return float(start)
    rem = max(1, total_updates - decay_start)
    prog = min(1.0, float(update - decay_start) / float(rem))
    cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(end + (start - end) * cos_w)


def _shaping_scale_at(update: int, total_updates: int, init_scale: float, decay_frac: float) -> float:
    if init_scale <= 0.0 or decay_frac <= 0.0:
        return 0.0
    decay_end = max(1, int(total_updates * decay_frac))
    if update > decay_end:
        return 0.0
    return float(max(0.0, init_scale * (1.0 - float(update - 1) / float(decay_end))))


def _compute_pure_mc_targets(done_s: torch.Tensor, term_s: torch.Tensor) -> torch.Tensor:
    """Compute exact unshaped per-episode terminal outcome `z_mc` for every grounded frame."""
    t_len, s_cnt = int(done_s.shape[0]), int(done_s.shape[1])
    pure_z = torch.zeros((t_len, s_cnt), dtype=torch.float32)
    z_cur = torch.zeros((s_cnt,), dtype=torch.float32)
    for t in range(t_len - 1, -1, -1):
        d_row = done_s[t] > 0.5
        z_cur = torch.where(d_row, term_s[t], z_cur)
        pure_z[t] = z_cur
    return pure_z


def _copy_params_inplace_(dst: PlainCoreCtxNet, src: PlainCoreCtxNet) -> None:
    with torch.no_grad():
        for p_d, p_s in zip(dst.parameters(), src.parameters(), strict=True):
            p_d.copy_(p_s.detach())


def _copy_state_dict_inplace_(dst: PlainCoreCtxNet, state_dict: dict[str, torch.Tensor]) -> None:
    dst_params = dict(dst.named_parameters())
    expected = set(dst_params.keys())
    actual = set(state_dict.keys())
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise ValueError(
            f"State dict key mismatch in _copy_state_dict_inplace_: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    with torch.no_grad():
        for name, p_d in dst_params.items():
            p_d.copy_(state_dict[name].to(device=p_d.device, dtype=p_d.dtype))


@torch.no_grad()
def evaluate_vs_baseline(
    net: PlainCoreCtxNet,
    baseline: str,
    *,
    num_games: int = 64,
    worlds: int = 4,
    iters_per_world: int = 1000,
    seed: int = 42,
    max_turns: int = 150,
    device: str | torch.device = "cpu",
    amp_bf16: bool = False,
) -> dict[str, Any]:
    """Paired-mirror evaluation of `net` against a compiled Rust `Baseline`."""
    dev = torch.device(device)
    was_train = net.training
    net.eval()
    env = _native.PyPokeVsBaselineEnv(
        int(num_games), baseline, int(worlds), int(iters_per_world), int(seed), int(max_turns)
    )
    cfg = net.cfg
    obs_cpu = torch.empty((num_games, cfg.obs_f32_dim), dtype=torch.float32, device="cpu")
    tok_cpu = torch.empty((num_games, cfg.num_tokens), dtype=torch.int32, device="cpu")
    mask_cpu = torch.empty((num_games, cfg.action_dim), dtype=torch.float32, device="cpu")
    active_cpu = torch.empty((num_games,), dtype=torch.float32, device="cpu")
    act_cpu = torch.zeros((num_games,), dtype=torch.int64, device="cpu")

    use_amp = amp_bf16 and dev.type == "cuda"
    t0 = time.perf_counter()
    try:
        while True:
            n_active = env.observe_learner_into_ptrs(
                obs_cpu.data_ptr(), tok_cpu.data_ptr(), mask_cpu.data_ptr(), active_cpu.data_ptr()
            )
            if n_active == 0:
                break
            obs_d = obs_cpu.to(device=dev, non_blocking=False)
            tok_d = tok_cpu.to(device=dev, non_blocking=False)
            mask_d = mask_cpu.to(device=dev, non_blocking=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = net(obs_d, tok_d, mask_d)
            acts = out["logits"].argmax(dim=-1).to(device="cpu", dtype=torch.int64)
            act_cpu.copy_(acts)
            rem = env.step_learner_ptrs(act_cpu.data_ptr())
            if rem == 0:
                break
        scores, turns = env.results()
    finally:
        net.train(was_train)

    elapsed_s = time.perf_counter() - t0
    s_t = torch.tensor(scores, dtype=torch.float32)
    win_rate = float(((s_t + 1.0) * 0.5).mean().item())
    wins = int((s_t > 0.5).sum().item())
    losses = int((s_t < -0.5).sum().item())
    draws = int(len(scores) - wins - losses)
    pair_scores = ((s_t.view(-1, 2) + 1.0) * 0.5).mean(dim=1)
    se = (
        float(pair_scores.std(unbiased=True).item() / math.sqrt(max(1, pair_scores.numel())))
        if pair_scores.numel() > 1
        else 0.0
    )
    p_clip = max(1e-4, min(1.0 - 1e-4, win_rate))
    elo = 400.0 * math.log10(p_clip / (1.0 - p_clip))
    return {
        "baseline": baseline,
        "games": len(scores),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score": win_rate,
        "paired_se": se,
        "paired_score_ci_95": [max(0.0, win_rate - 1.96 * se), min(1.0, win_rate + 1.96 * se)],
        "elo": elo,
        "avg_turns": sum(turns) / float(max(1, len(turns))),
        "elapsed_s": elapsed_s,
    }


def _snapshot_pool_state(pool: PfspPool) -> dict[str, Any]:
    entries_snap: list[tuple[str, PfspEntry]] = []
    for tier_name, bucket in (
        ("anchor", pool.anchors),
        ("reservoir", pool.reservoir),
        ("recent", pool.recent),
    ):
        for entry in bucket:
            cloned_entry = PfspEntry(
                entry_id=entry.entry_id,
                update=entry.update,
                cpu_state={k: v.detach().cpu().clone() for k, v in entry.cpu_state.items()},
                ema_wr=entry.ema_wr,
                games=entry.games,
            )
            entries_snap.append((tier_name, cloned_entry))
    return {
        "next_id": pool._next_id,
        "seen_reservoir": pool._seen_reservoir,
        "entries": entries_snap,
    }


def _bucket_pad_forward(
    fn: Any,
    obs: torch.Tensor,
    tok: torch.Tensor,
    mask: torch.Tensor,
    priv: torch.Tensor | None = None,
    *,
    bucket: int = 256,
    enable: bool = False,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    """Pad batch dimension to a multiple of `bucket` (repeating row 0) to prevent Dynamo recompiles.

    Slices all batch-shaped outputs back to `[:actual_b]` so dummy rows contribute zero loss/grad.
    """
    actual_b = int(obs.shape[0])
    if not enable or actual_b == 0:
        return fn(obs, tok, mask, priv, **kwargs) if priv is not None else fn(obs, tok, mask, **kwargs)
    target_b = ((actual_b + bucket - 1) // bucket) * bucket
    if target_b == actual_b:
        return fn(obs, tok, mask, priv, **kwargs) if priv is not None else fn(obs, tok, mask, **kwargs)
    pad = target_b - actual_b
    obs_p = torch.cat((obs, obs[:1].expand(pad, *obs.shape[1:])), dim=0)
    tok_p = torch.cat((tok, tok[:1].expand(pad, *tok.shape[1:])), dim=0)
    mask_p = torch.cat((mask, mask[:1].expand(pad, *mask.shape[1:])), dim=0)
    if priv is not None:
        priv_p = torch.cat((priv, priv[:1].expand(pad, *priv.shape[1:])), dim=0)
        out = fn(obs_p, tok_p, mask_p, priv_p, **kwargs)
    else:
        out = fn(obs_p, tok_p, mask_p, **kwargs)
    return {
        k: (v[:actual_b] if (isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == target_b) else v)
        for k, v in out.items()
    }


class VectorEnv(Protocol):
    """Minimal zero-copy pointer environment protocol accepted by `RetaimTrainer`."""

    def layout(self) -> dict[str, int]: ...
    def turn_mode(self) -> str: ...
    def num_players(self) -> int: ...
    def set_shaping_scale(self, scale: float) -> None: ...
    def observe_into_ptrs(
        self,
        obs_ptr: int,
        tok_ptr: int,
        mask_ptr: int,
        priv_ptr: int,
        acted_ptr: int,
        active_ptr: int,
    ) -> None: ...
    def step_into_ptrs(
        self,
        actions_ptr: int,
        obs_ptr: int,
        tok_ptr: int,
        mask_ptr: int,
        priv_ptr: int,
        acted_ptr: int,
        active_ptr: int,
        rewards_ptr: int,
        dones_ptr: int,
        truncated_ptr: int,
        term_vals_ptr: int,
    ) -> None: ...


class RetaimTrainer:
    """Multi-mode (`simultaneous`, `alternating`, `single_player`) RL trainer."""

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        env: VectorEnv | None = None,
        env_factory: Callable[[int, float], VectorEnv] | None = None,
    ) -> None:
        self.cfg = cfg
        self._env_factory = env_factory
        torch.manual_seed(cfg.seed)
        self.device = torch.device(cfg.device)
        self.use_amp = bool(cfg.amp_bf16 and self.device.type == "cuda")
        self.use_pin = self.device.type == "cuda"
        self.use_bucket_pad = bool(cfg.compile_mode != "none" and self.device.type == "cuda")
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        init_shaping = _shaping_scale_at(
            1, cfg.total_updates, cfg.shaping_scale_init, cfg.shaping_decay_frac
        )
        if env is not None:
            self.env: VectorEnv = env
        elif env_factory is not None:
            self.env = env_factory(cfg.seed, init_shaping)
        else:
            self.env = _native.PyPokeBatchEnv(
                cfg.num_envs, cfg.seed, cfg.max_turns, cfg.gamma, init_shaping
            )
        self.turn_mode = str(self.env.turn_mode()) if hasattr(self.env, "turn_mode") else "simultaneous"
        if self.turn_mode not in ("simultaneous", "alternating", "single_player"):
            raise ValueError(f"Unsupported turn_mode: {self.turn_mode!r}")
        self.num_players = int(self.env.num_players()) if hasattr(self.env, "num_players") else (
            1 if self.turn_mode == "single_player" else 2
        )
        self.layout = self.env.layout()
        self.net_cfg = PlainCoreCtxConfig.from_layout(
            self.layout,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            ffn_mult=cfg.ffn_mult,
            peri_ln=cfg.peri_ln,
        )

        self.net = PlainCoreCtxNet(self.net_cfg).to(self.device)
        self.ema_net = copy.deepcopy(self.net).to(self.device).eval()
        self.reg_net = copy.deepcopy(self.net).to(self.device).eval()
        self.pfsp_opp_net = copy.deepcopy(self.net).to(self.device).eval()
        for m in (self.ema_net, self.reg_net, self.pfsp_opp_net):
            for p in m.parameters():
                p.requires_grad_(False)

        self._net_rollout_fn: Any = self.net
        self._opp_rollout_fn: Any = self.pfsp_opp_net
        self._reg_fn: Any = self.reg_net
        self._net_train_fn: Any = self.net
        self._net_ppg_fn: Any = self.net
        if cfg.compile_mode != "none" and self.device.type == "cuda":
            self._net_rollout_fn = torch.compile(
                self.net,
                mode=cfg.compile_mode,
                dynamic=(self.turn_mode == "alternating"),
            )
            self._opp_rollout_fn = torch.compile(self.pfsp_opp_net, mode=cfg.compile_mode)
            self._reg_fn = torch.compile(self.reg_net, mode=cfg.compile_mode, dynamic=True)
            self._net_train_fn = torch.compile(self.net, mode=cfg.compile_mode, dynamic=True)
            self._net_ppg_fn = torch.compile(self.net, mode=cfg.compile_mode, dynamic=True)

        eff_pfsp_frac = 0.0 if self.turn_mode == "single_player" else cfg.pfsp_frac
        self.split = SimultaneousRolloutSplit(cfg.num_envs, eff_pfsp_frac)
        if self.turn_mode == "single_player":
            self.split.learner_seat_mask[:, 1] = False
            self.split.learner_flat_idx = torch.arange(0, 2 * cfg.num_envs, 2, dtype=torch.long)
            self.split.opp_flat_idx = torch.empty((0,), dtype=torch.long)
            self.split.n_learner_rows = cfg.num_envs
        self._l_idx_dev = self.split.learner_flat_idx.to(self.device)
        self._o_idx_dev = self.split.opp_flat_idx.to(self.device)
        self.pfsp_pool = PfspPool(seed=cfg.seed + 17)
        self.active_opp_entry: PfspEntry | None = self.pfsp_pool.add_snapshot(self.net, update=0)
        _copy_state_dict_inplace_(self.pfsp_opp_net, self.active_opp_entry.cpu_state)

        self.deferred_mc = DeferredMcBuffer(num_streams=2 * cfg.num_envs)
        self.optimizers, self.base_lrs = self._build_optimizers()
        # Dedicated Lean-PPG auxiliary optimizer with mild weight decay on weights & post_norms.
        ppg_decay: list[torch.nn.Parameter] = []
        ppg_nodecay: list[torch.nn.Parameter] = []
        for pname, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            lname = pname.lower()
            if "post_norm" in lname or (
                p.ndim >= 2 and "emb" not in lname and "norm" not in lname and "bias" not in lname
            ):
                ppg_decay.append(p)
            else:
                ppg_nodecay.append(p)
        ppg_groups: list[dict[str, Any]] = []
        if ppg_decay:
            ppg_groups.append({"params": ppg_decay, "lr": cfg.ppg_lr, "weight_decay": 1e-3})
        if ppg_nodecay:
            ppg_groups.append({"params": ppg_nodecay, "lr": cfg.ppg_lr, "weight_decay": 0.0})
        self.ppg_optimizer = torch.optim.AdamW(ppg_groups, betas=(0.9, 0.95))
        self.ppg_base_lr = float(cfg.ppg_lr)
        self.gate = HealthGateState(
            HealthGateConfig(
                ppo_epochs=cfg.ppo_epochs,
                lp_periodic_every=20,
            )
        )

        t_len, n = cfg.rollout_len, cfg.num_envs
        c = self.net_cfg
        pin = self.use_pin
        self._obs_cpu = torch.empty((n, 2, c.obs_f32_dim), dtype=torch.float32, pin_memory=pin)
        self._tok_cpu = torch.empty((n, 2, c.num_tokens), dtype=torch.int32, pin_memory=pin)
        self._mask_cpu = torch.empty((n, 2, c.action_dim), dtype=torch.float32, pin_memory=pin)
        self._priv_cpu = torch.empty((n, 2, c.priv_dim), dtype=torch.float32, pin_memory=pin)
        self._acted_cpu = torch.empty((n, 2), dtype=torch.float32, pin_memory=pin)
        self._active_cpu = torch.empty((n, 2), dtype=torch.float32, pin_memory=pin)
        self._act_cpu = torch.zeros((n, 2), dtype=torch.int64, pin_memory=pin)
        self._rew_cpu = torch.empty((n, 2), dtype=torch.float32, pin_memory=pin)
        self._done_cpu = torch.empty((n,), dtype=torch.float32, pin_memory=pin)
        self._trunc_cpu = torch.empty((n,), dtype=torch.float32, pin_memory=pin)
        self._term_cpu = torch.empty((n, 2), dtype=torch.float32, pin_memory=pin)

        # Pre-allocated reusable rollout buffers (zero per-update host allocation).
        self._rb_obs = torch.empty((t_len, n, 2, c.obs_f32_dim), dtype=torch.float32)
        self._rb_tok = torch.empty((t_len, n, 2, c.num_tokens), dtype=torch.int32)
        self._rb_mask = torch.empty((t_len, n, 2, c.action_dim), dtype=torch.float32)
        self._rb_priv = torch.empty((t_len, n, 2, c.priv_dim), dtype=torch.float32)
        self._rb_acted = torch.empty((t_len, n, 2), dtype=torch.float32)
        self._rb_active = torch.empty((t_len, n, 2), dtype=torch.float32)
        self._rb_act = torch.empty((t_len, n, 2), dtype=torch.int64)
        self._rb_old_lp = torch.empty((t_len, n, 2), dtype=torch.float32)
        self._rb_val = torch.empty((t_len, n, 2), dtype=torch.float32)
        self._rb_logits = torch.empty((t_len, n, 2, c.action_dim), dtype=torch.float32)
        self._rb_kl = torch.empty((t_len, n, 2), dtype=torch.float32)
        self._rb_rew = torch.empty((t_len, n, 2), dtype=torch.float32)
        self._rb_done = torch.empty((t_len, n), dtype=torch.float32)
        self._rb_trunc = torch.empty((t_len, n), dtype=torch.float32)
        self._rb_term = torch.empty((t_len, n, 2), dtype=torch.float32)

        self._dev_act = torch.zeros((t_len, 2 * n), dtype=torch.int64, device=self.device)
        self._dev_old_lp = torch.zeros((t_len, 2 * n), dtype=torch.float32, device=self.device)
        self._dev_val = torch.zeros((t_len, 2 * n), dtype=torch.float32, device=self.device)
        self._dev_logits = torch.zeros((t_len, 2 * n, c.action_dim), dtype=torch.float32, device=self.device)

        self.env.observe_into_ptrs(
            self._obs_cpu.data_ptr(),
            self._tok_cpu.data_ptr(),
            self._mask_cpu.data_ptr(),
            self._priv_cpu.data_ptr(),
            self._acted_cpu.data_ptr(),
            self._active_cpu.data_ptr(),
        )
        self.sp_s0_wins = 0.0
        self.sp_done = 0
        self.total_env_steps = 0

    def _build_optimizers(self) -> tuple[list[torch.optim.Optimizer], list[list[float]]]:
        cfg = self.cfg
        if cfg.optimizer == "sliced-soap":
            s_grps, a_grps = build_sliced_soap_param_groups(
                self.net,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                adamw_lr=cfg.adamw_lr,
                adamw_wd=cfg.weight_decay,
                precondition_frequency=cfg.soap_freq,
            )
            opts: list[torch.optim.Optimizer] = []
            if s_grps:
                opts.append(SlicedSOAP(s_grps))
            if a_grps:
                opts.append(torch.optim.AdamW(a_grps, betas=(0.9, 0.95), eps=1e-8))
        elif cfg.optimizer == "sliced-muon":
            m_grps, a_grps = build_sliced_muon_param_groups(
                self.net,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                adamw_lr=cfg.adamw_lr,
                adamw_wd=cfg.weight_decay,
            )
            opts = []
            if m_grps:
                opts.append(SlicedMuon(m_grps))
            if a_grps:
                opts.append(torch.optim.AdamW(a_grps, betas=(0.9, 0.95), eps=1e-8))
        elif cfg.optimizer == "adamw":
            opts = [torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)]
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")
        base_lrs = [[float(g["lr"]) for g in opt.param_groups] for opt in opts]
        return opts, base_lrs

    def _set_lr_scale(self, scale: float) -> None:
        for opt, lrs in zip(self.optimizers, self.base_lrs, strict=True):
            for g, base in zip(opt.param_groups, lrs, strict=True):
                g["lr"] = base * scale
        for g in self.ppg_optimizer.param_groups:
            g["lr"] = self.ppg_base_lr * scale

    def _sample_rollout_step_into(
        self,
        t: int,
        obs_2: torch.Tensor,
        tok_2: torch.Tensor,
        mask_2: torch.Tensor,
        priv_2: torch.Tensor,
    ) -> None:
        """Run learner (`2*N_sp + N_pfsp`) + frozen PFSP opp (`N_pfsp`) on step `t`.

        Transfers ONLY sampled actions `[N, 2]` to CPU per step; `old_lp`, `v_crit`, and
        `logits` stay resident on device until the rollout finishes.
        """
        n = self.cfg.num_envs
        l_idx = self._l_idx_dev
        o_idx = self._o_idx_dev
        nb = self.use_pin

        obs_d = obs_2.reshape(2 * n, self.net_cfg.obs_f32_dim).to(self.device, non_blocking=nb)
        tok_d = tok_2.reshape(2 * n, self.net_cfg.num_tokens).to(self.device, non_blocking=nb)
        mask_d = mask_2.reshape(2 * n, self.net_cfg.action_dim).to(self.device, non_blocking=nb)
        has_priv = self.net_cfg.priv_dim > 0
        priv_d = (
            priv_2.reshape(2 * n, self.net_cfg.priv_dim).to(self.device, non_blocking=nb)
            if has_priv
            else None
        )

        with torch.no_grad():
            lo = obs_d.index_select(0, l_idx)
            lt = tok_d.index_select(0, l_idx)
            lm = mask_d.index_select(0, l_idx)
            lpv = priv_d.index_select(0, l_idx) if priv_d is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                out_l = (
                    self._net_rollout_fn(lo, lt, lm, lpv)
                    if lpv is not None
                    else self._net_rollout_fn(lo, lt, lm)
                )
            log_p_l, _ = _masked_log_probs_and_entropy(out_l["logits"], lm)
            probs_l = _masked_probs(log_p_l, lm)
            sampled_l = torch.multinomial(probs_l, num_samples=1).squeeze(-1)
            chosen_lp_l = log_p_l.gather(-1, sampled_l.unsqueeze(-1)).squeeze(-1)

            self._dev_act[t].index_copy_(0, l_idx, sampled_l)
            self._dev_old_lp[t].index_copy_(0, l_idx, chosen_lp_l.float())
            self._dev_val[t].index_copy_(0, l_idx, out_l["v_crit"].float())
            self._dev_logits[t].index_copy_(0, l_idx, out_l["logits"].float())

            if o_idx.numel() > 0:
                oo = obs_d.index_select(0, o_idx)
                ot = tok_d.index_select(0, o_idx)
                om = mask_d.index_select(0, o_idx)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    out_o = self._opp_rollout_fn(oo, ot, om)
                log_p_o, _ = _masked_log_probs_and_entropy(out_o["logits"], om)
                probs_o = _masked_probs(log_p_o, om)
                sampled_o = torch.multinomial(probs_o, num_samples=1).squeeze(-1)
                self._dev_act[t].index_copy_(0, o_idx, sampled_o)
                if self.turn_mode == "alternating":
                    # Populate learner-critic values on opponent-turn PFSP rows for exact alternating GAE.
                    opv = priv_d.index_select(0, o_idx) if priv_d is not None else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                        out_ov = (
                            self._net_rollout_fn(oo, ot, om, opv)
                            if opv is not None
                            else self._net_rollout_fn(oo, ot, om)
                        )
                    self._dev_val[t].index_copy_(0, o_idx, out_ov["v_crit"].float())

        self._act_cpu.copy_(self._dev_act[t].view(n, 2).to("cpu"))

    def _collect_rollout(self) -> tuple[torch.Tensor, float]:
        t_len = self.cfg.rollout_len
        n = self.cfg.num_envs
        nb = self.use_pin

        self.net.eval()
        opp_games = 0
        opp_learner_score = 0.0
        done_total = 0.0
        trunc_total = 0.0

        for t in range(t_len):
            self._rb_obs[t].copy_(self._obs_cpu)
            self._rb_tok[t].copy_(self._tok_cpu)
            self._rb_mask[t].copy_(self._mask_cpu)
            self._rb_priv[t].copy_(self._priv_cpu)
            self._rb_acted[t].copy_(self._acted_cpu)
            self._rb_active[t].copy_(self._active_cpu)

            self._sample_rollout_step_into(
                t, self._obs_cpu, self._tok_cpu, self._mask_cpu, self._priv_cpu
            )

            self.env.step_into_ptrs(
                self._act_cpu.data_ptr(),
                self._obs_cpu.data_ptr(),
                self._tok_cpu.data_ptr(),
                self._mask_cpu.data_ptr(),
                self._priv_cpu.data_ptr(),
                self._acted_cpu.data_ptr(),
                self._active_cpu.data_ptr(),
                self._rew_cpu.data_ptr(),
                self._done_cpu.data_ptr(),
                self._trunc_cpu.data_ptr(),
                self._term_cpu.data_ptr(),
            )
            self._rb_rew[t].copy_(self._rew_cpu)
            self._rb_done[t].copy_(self._done_cpu)
            self._rb_trunc[t].copy_(self._trunc_cpu)
            self._rb_term[t].copy_(self._term_cpu)

            done_idx = torch.nonzero(self._done_cpu > 0.5, as_tuple=False).flatten().tolist()
            done_total += float(len(done_idx))
            for e in done_idx:
                if float(self._trunc_cpu[e]) > 0.5:
                    trunc_total += 1.0
                if e < self.split.n_sp:
                    self.sp_done += 1
                    self.sp_s0_wins += 0.5 * (float(self._term_cpu[e, 0]) + 1.0)
                else:
                    l_seat = e % 2
                    opp_games += 1
                    opp_learner_score += 0.5 * (float(self._term_cpu[e, l_seat]) + 1.0)

        self.total_env_steps += t_len * n
        if opp_games > 0 and self.active_opp_entry is not None:
            self.active_opp_entry.record_batch(opp_games, opp_learner_score)

        # Single bulk transfer from device to CPU rollout buffers.
        self._rb_act.copy_(self._dev_act.view(t_len, n, 2).to("cpu"))
        self._rb_old_lp.copy_(self._dev_old_lp.view(t_len, n, 2).to("cpu"))
        self._rb_val.copy_(self._dev_val.view(t_len, n, 2).to("cpu"))
        self._rb_logits.copy_(self._dev_logits.view(t_len, n, 2, -1).to("cpu"))

        # Post-rollout batched `reg_net` KL on self-play envs only (chunked on `t` to avoid huge copy).
        self._rb_kl.zero_()
        n_sp = self.split.n_sp
        if n_sp > 0 and self.turn_mode != "single_player":
            rows_per_t = n_sp * 2
            t_step = max(1, 8192 // max(1, rows_per_t))
            with torch.no_grad():
                for t_s in range(0, t_len, t_step):
                    t_e = min(t_len, t_s + t_step)
                    n_rows = (t_e - t_s) * rows_per_t
                    ro = self._rb_obs[t_s:t_e, :n_sp].reshape(n_rows, self.net_cfg.obs_f32_dim).to(self.device, non_blocking=nb)
                    rt = self._rb_tok[t_s:t_e, :n_sp].reshape(n_rows, self.net_cfg.num_tokens).to(self.device, non_blocking=nb)
                    rm = self._rb_mask[t_s:t_e, :n_sp].reshape(n_rows, self.net_cfg.action_dim).to(self.device, non_blocking=nb)
                    rl = self._rb_logits[t_s:t_e, :n_sp].reshape(n_rows, self.net_cfg.action_dim).to(self.device, non_blocking=nb)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                        reg_out = _bucket_pad_forward(
                            self._reg_fn, ro, rt, rm, enable=self.use_bucket_pad
                        )
                    kl_chunk = _masked_kl(rl, reg_out["logits"], rm).to("cpu", dtype=torch.float32)
                    self._rb_kl[t_s:t_e, :n_sp].copy_(kl_chunk.view(t_e - t_s, n_sp, 2))

        last_vals = torch.zeros((n, 2), dtype=torch.float32)
        with torch.no_grad():
            lo = self._obs_cpu.reshape(2 * n, self.net_cfg.obs_f32_dim).to(self.device, non_blocking=nb)
            lt = self._tok_cpu.reshape(2 * n, self.net_cfg.num_tokens).to(self.device, non_blocking=nb)
            lm = self._mask_cpu.reshape(2 * n, self.net_cfg.action_dim).to(self.device, non_blocking=nb)
            lpv = (
                self._priv_cpu.reshape(2 * n, self.net_cfg.priv_dim).to(self.device, non_blocking=nb)
                if self.net_cfg.priv_dim > 0
                else None
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                out_last = _bucket_pad_forward(
                    self._net_train_fn, lo, lt, lm, lpv, enable=self.use_bucket_pad
                )
            last_vals.copy_(out_last["v_crit"].to("cpu", dtype=torch.float32).view(n, 2))

        trunc_rate = (trunc_total / done_total) if done_total > 0.0 else 0.0
        return last_vals, trunc_rate

    def run_update(self, update: int) -> dict[str, Any]:
        cfg = self.cfg
        self._set_lr_scale(_lr_schedule_mult(update, cfg.total_updates, cfg.wsd_decay_frac))
        cur_ent_coef = _wsd_taper_value(cfg.ent_coef, cfg.ent_coef_end, update, cfg.total_updates, cfg.wsd_decay_frac)
        cur_rnad_eta = _wsd_taper_value(cfg.rnad_eta, cfg.rnad_eta_end, update, cfg.total_updates, cfg.wsd_decay_frac)
        cur_shaping = _shaping_scale_at(update, cfg.total_updates, cfg.shaping_scale_init, cfg.shaping_decay_frac)
        self.env.set_shaping_scale(cur_shaping)

        if update > 1 and cfg.rnad_reg_interval > 0 and (update - 1) % cfg.rnad_reg_interval == 0:
            _copy_params_inplace_(self.reg_net, self.net)
            self.reg_net.eval()

        # Decouple snapshot insertion cadence from opponent resampling (diverse opp every update).
        if self.split.n_opp_rows > 0 and update > 1:
            if update % max(1, cfg.pfsp_snapshot_every) == 0:
                self.pfsp_pool.add_snapshot(self.net, update=update - 1)
            nxt = self.pfsp_pool.sample()
            if nxt is not None:
                self.active_opp_entry = nxt
                _copy_state_dict_inplace_(self.pfsp_opp_net, nxt.cpu_state)
                self.pfsp_opp_net.eval()

        last_vals, trunc_rate = self._collect_rollout()

        t_len, n = cfg.rollout_len, cfg.num_envs
        s_cnt = 2 * n
        learner_mask_2 = self.split.learner_seat_mask.unsqueeze(0).expand(t_len, n, 2).float()
        done_s = self._rb_done.unsqueeze(-1).expand(t_len, n, 2).reshape(t_len, s_cnt)
        term_s = self._rb_term.view(t_len, s_cnt)

        if self.turn_mode == "simultaneous":
            tgt = compute_simultaneous_gae_z_targets(
                self._rb_rew,
                self._rb_kl,
                self._rb_val,
                self._rb_done,
                self._rb_acted,
                last_vals,
                last_vals,
                rnad_eta=cur_rnad_eta,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )
            keep_mask = (tgt["policy_mask"] * learner_mask_2).view(t_len, s_cnt)
            pure_z_s = _compute_pure_mc_targets(done_s, term_s)
        elif self.turn_mode == "single_player":
            cur_rnad_eta = 0.0
            rew_nt = self._rb_rew[:, :, 0].transpose(0, 1).contiguous()
            val_nt = self._rb_val[:, :, 0].transpose(0, 1).contiguous()
            done_nt = self._rb_done.transpose(0, 1).contiguous()
            actors_nt = torch.zeros((n, t_len), dtype=torch.uint8)
            next_vals_n = last_vals[:, 0].contiguous()
            next_actors_n = torch.zeros((n,), dtype=torch.uint8)
            alt = compute_alternating_gae_z_targets(
                rew_nt,
                val_nt,
                done_nt,
                actors_nt,
                next_vals_n,
                next_actors_n,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )
            adv_3 = torch.zeros((t_len, n, 2), dtype=torch.float32)
            ret_3 = torch.zeros((t_len, n, 2), dtype=torch.float32)
            z_3 = torch.zeros((t_len, n, 2), dtype=torch.float32)
            adv_3[:, :, 0] = alt["advantages"].transpose(0, 1)
            ret_3[:, :, 0] = alt["returns"].transpose(0, 1)
            z_3[:, :, 0] = alt["z_targets"].transpose(0, 1)
            tgt = {"advantages": adv_3, "returns": ret_3}
            keep_mask = (self._rb_acted * learner_mask_2).view(t_len, s_cnt)
            # Preserve dense `StepInfo.reward` targets on 1P POMDP.
            pure_z_s = z_3.view(t_len, s_cnt)
        else:
            # Alternating 2-player zero-sum game: extract active-seat sequences `[N, T]`.
            actors_tn = (self._rb_active[:, :, 1] > 0.5).to(torch.uint8)
            a_idx = actors_tn.long().unsqueeze(-1)
            rew_tn = self._rb_rew.gather(-1, a_idx).squeeze(-1)
            val_tn = self._rb_val.gather(-1, a_idx).squeeze(-1)
            if cur_rnad_eta > 0.0:
                kl_tn = self._rb_kl.gather(-1, a_idx).squeeze(-1)
                rew_tn = rew_tn - cur_rnad_eta * kl_tn
            next_actors_n = (self._active_cpu[:, 1] > 0.5).to(torch.uint8)
            next_vals_n = last_vals.gather(-1, next_actors_n.long().unsqueeze(-1)).squeeze(-1)
            alt = compute_alternating_gae_z_targets(
                rew_tn.transpose(0, 1).contiguous(),
                val_tn.transpose(0, 1).contiguous(),
                self._rb_done.transpose(0, 1).contiguous(),
                actors_tn.transpose(0, 1).contiguous(),
                next_vals_n.contiguous(),
                next_actors_n.contiguous(),
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )
            adv_3 = torch.zeros((t_len, n, 2), dtype=torch.float32)
            ret_3 = torch.zeros((t_len, n, 2), dtype=torch.float32)
            adv_3.scatter_(-1, a_idx, alt["advantages"].transpose(0, 1).unsqueeze(-1))
            ret_3.scatter_(-1, a_idx, alt["returns"].transpose(0, 1).unsqueeze(-1))
            tgt = {"advantages": adv_3, "returns": ret_3}
            keep_mask = (self._rb_acted * self._rb_active * learner_mask_2).view(t_len, s_cnt)
            pure_z_s = _compute_pure_mc_targets(done_s, term_s)

        is_ppg_update = cfg.ppg_every > 0 and (update % cfg.ppg_every == 0)
        drain_now = is_ppg_update or (cfg.ppg_every == 0)
        if self.turn_mode == "single_player":
            # Dense 1P rewards use bootstrapped `z_targets` directly rather than terminal-only DeferredMcBuffer.
            in_grounded = keep_mask.clone()
            ready_batch = None
            mc_stats = {
                "in_grounded": int(in_grounded.sum().item()),
                "deferred_drained": 0,
                "pending_steps": 0,
                "ready_steps": 0,
            }
        else:
            mc_payload: dict[str, torch.Tensor] = {
                "obs": self._rb_obs.reshape(t_len, s_cnt, self.net_cfg.obs_f32_dim),
                "tok": self._rb_tok.reshape(t_len, s_cnt, self.net_cfg.num_tokens),
                "mask": self._rb_mask.reshape(t_len, s_cnt, self.net_cfg.action_dim),
            }
            if self.net_cfg.priv_dim > 0:
                mc_payload["priv"] = self._rb_priv.reshape(t_len, s_cnt, self.net_cfg.priv_dim)
            in_grounded, ready_batch, mc_stats = self.deferred_mc.ingest_rollout(
                payload=mc_payload,
                keep_mask=keep_mask,
                done=done_s,
                terminal_values=term_s,
                drain_ready=drain_now,
            )

        keep_idx = torch.nonzero(keep_mask.view(-1) > 0.5, as_tuple=False).flatten()
        if keep_idx.numel() == 0:
            return {"update": update, "skipped": True, "mc_stats": mc_stats}

        obs_l = self._rb_obs.reshape(t_len * s_cnt, self.net_cfg.obs_f32_dim)[keep_idx]
        tok_l = self._rb_tok.reshape(t_len * s_cnt, self.net_cfg.num_tokens)[keep_idx]
        mask_l = self._rb_mask.reshape(t_len * s_cnt, self.net_cfg.action_dim)[keep_idx]
        priv_l = self._rb_priv.reshape(t_len * s_cnt, self.net_cfg.priv_dim)[keep_idx]
        act_l = self._rb_act.view(t_len * s_cnt)[keep_idx]
        old_lp_l = self._rb_old_lp.view(t_len * s_cnt)[keep_idx]
        adv_l = tgt["advantages"].view(t_len * s_cnt)[keep_idx]
        ret_l = tgt["returns"].view(t_len * s_cnt)[keep_idx]
        # Pure unshaped terminal outcomes keep `v_pub` and `DeferredMcBuffer` free of PBRS bias.
        z_l = pure_z_s.view(t_len * s_cnt)[keep_idx]
        grounded_l = in_grounded.view(t_len * s_cnt)[keep_idx]

        # Accumulate non-PPG grounded frames into `deferred_mc` ready queue so zero samples drop.
        if cfg.ppg_every > 0 and not is_ppg_update:
            g_idx_cpu = torch.nonzero(grounded_l > 0.5, as_tuple=False).flatten()
            if g_idx_cpu.numel() > 0:
                enq_batch: dict[str, torch.Tensor] = {
                    "obs": obs_l[g_idx_cpu],
                    "tok": tok_l[g_idx_cpu],
                    "mask": mask_l[g_idx_cpu],
                    "z_mc": z_l[g_idx_cpu],
                }
                if self.net_cfg.priv_dim > 0:
                    enq_batch["priv"] = priv_l[g_idx_cpu]
                self.deferred_mc.enqueue_ready(enq_batch)

        adv_std = adv_l.std(unbiased=False)
        adv_norm = (adv_l - adv_l.mean()) / adv_std.clamp_min(1e-6) if adv_l.numel() > 1 else torch.zeros_like(adv_l)
        ret_hl_l = hl_gauss_targets(ret_l, num_bins=self.net_cfg.hl_bins, sigma=self.net_cfg.hl_sigma)
        z_hl_l = hl_gauss_targets(z_l, num_bins=self.net_cfg.hl_bins, sigma=self.net_cfg.hl_sigma)

        # Stage learner rollout tensors onto the target device once per update.
        nb = self.use_pin
        obs_d = obs_l.to(self.device, non_blocking=nb)
        tok_d = tok_l.to(self.device, non_blocking=nb)
        mask_d = mask_l.to(self.device, non_blocking=nb)
        priv_d = priv_l.to(self.device, non_blocking=nb) if self.net_cfg.priv_dim > 0 else None
        act_d = act_l.to(self.device, non_blocking=nb)
        old_lp_d = old_lp_l.to(self.device, non_blocking=nb)
        adv_d = adv_norm.to(self.device, non_blocking=nb)
        ret_hl_d = ret_hl_l.to(self.device, non_blocking=nb)
        z_hl_d = z_hl_l.to(self.device, non_blocking=nb)
        grounded_d = grounded_l.to(self.device, non_blocking=nb)

        if update == 1:
            probe_batch: dict[str, torch.Tensor] = {
                "obs_f32": obs_d[: min(16, obs_d.shape[0])],
                "token_ids": tok_d[: min(16, tok_d.shape[0])],
                "action_mask": mask_d[: min(16, mask_d.shape[0])],
            }
            if priv_d is not None:
                probe_batch["priv_f32"] = priv_d[: min(16, priv_d.shape[0])]
            preflight_ratio_probe(self.net, probe_batch, is_amp=self.use_amp)

        self.net.eval()
        m = int(keep_idx.numel())
        n_mb = max(1, min(cfg.minibatches, m))
        mb_size = math.ceil(m / n_mb)

        pg_sum = 0.0
        vf_sum = 0.0
        pub_vf_sum = 0.0
        ent_sum = 0.0
        akl_sum = 0.0
        n_steps = 0
        last_trunk_rms = 0.0

        for epoch in range(cfg.ppo_epochs):
            # Always shuffle every epoch so minibatches are never time-stratified.
            perm = torch.randperm(m, device=self.device)
            for mb_i, start in enumerate(range(0, m, mb_size)):
                b = perm[start : start + mb_size]
                bo = obs_d[b]
                bt = tok_d[b]
                bm = mask_d[b]
                bp = priv_d[b] if priv_d is not None else None
                ba = act_d[b]
                bolp = old_lp_d[b]
                badv = adv_d[b]
                bret_hl = ret_hl_d[b]
                bz_hl = z_hl_d[b]
                bg = grounded_d[b]

                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    out = _bucket_pad_forward(
                        self._net_train_fn,
                        bo,
                        bt,
                        bm,
                        bp,
                        enable=self.use_bucket_pad,
                        return_trunk_rms=True,
                    )
                log_p, ent = _masked_log_probs_and_entropy(out["logits"], bm)
                new_lp = log_p.gather(-1, ba.unsqueeze(-1)).squeeze(-1)
                log_ratio = (new_lp - bolp).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                mean_abs_lp = float((new_lp - bolp).abs().mean().item())
                last_trunk_rms = float(out["trunk_rms"].item())

                if update == 1 and epoch == 0 and mb_i == 0:
                    ok, msg = self.gate.check_lp_consistency(
                        mean_abs_lp, is_amp=self.use_amp, approx_kl=approx_kl
                    )
                    if not ok:
                        raise RuntimeError(f"HealthGate Gate 2 failed: {msg}")
                elif epoch == 0 and mb_i == 0:
                    ok, msg = self.gate.check_periodic_lp_consistency(
                        update, approx_kl, is_amp=self.use_amp
                    )
                    if not ok:
                        raise RuntimeError(f"HealthGate Gate 3 failed: {msg}")

                surr1 = ratio * badv
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * badv
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = _hl_ce_loss(out["crit_hl_logits"], bret_hl).mean()
                bg_sum = bg.sum()
                if bg_sum.item() > 0.0:
                    pub_vf_loss = (_hl_ce_loss(out["pub_hl_logits"], bz_hl) * bg).sum() / bg_sum.clamp_min(1.0)
                elif update == 1:
                    # Update-1 liveness only; never leak privileged returns into `v_pub` after u=1.
                    pub_vf_loss = _hl_ce_loss(out["pub_hl_logits"], bret_hl).mean() * 0.25
                else:
                    pub_vf_loss = torch.zeros((), device=self.device)
                ent_loss = ent.mean()
                loss = pg_loss + cfg.vf_coef * vf_loss + cfg.pub_vf_coef * pub_vf_loss - cur_ent_coef * ent_loss
                loss.backward()

                if update == 1 and epoch == 0 and mb_i == 0:
                    dead = self.gate.check_zero_grad(self.net.named_parameters())
                    if dead:
                        raise RuntimeError(f"HealthGate Gate 1 dead params: {dead}")

                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                for opt in self.optimizers:
                    opt.step()

                pg_sum += float(pg_loss.item())
                vf_sum += float(vf_loss.item())
                pub_vf_sum += float(pub_vf_loss.item())
                ent_sum += float(ent_loss.item())
                akl_sum += approx_kl
                n_steps += 1

        # Lean-PPG auxiliary phase (or lightweight deferred-MC drain when `ppg_every == 0`).
        ppg_loss_val = 0.0
        if is_ppg_update:
            ppg_loss_val = self._run_ppg_phase(
                obs_l, tok_l, mask_l, priv_l, z_l, grounded_l, ready_batch, epochs=cfg.ppg_epochs
            )
        elif cfg.ppg_every == 0 and ready_batch is not None:
            ppg_loss_val = self._run_ppg_phase(
                obs_l, tok_l, mask_l, priv_l, z_l, torch.zeros_like(grounded_l), ready_batch, epochs=1
            )

        ema_d = _ema_decay_at(update, cfg.total_updates, cfg)
        _ema_update(self.ema_net, self.net, ema_d)

        metrics = {
            "update": update,
            "env_steps": self.total_env_steps,
            "learner_decisions": m,
            "pg_loss": pg_sum / max(1, n_steps),
            "vf_loss": vf_sum / max(1, n_steps),
            "pub_vf_loss": pub_vf_sum / max(1, n_steps),
            "entropy": ent_sum / max(1, n_steps),
            "approx_kl": akl_sum / max(1, n_steps),
            "ppg_loss": ppg_loss_val,
            "trunk_rms": last_trunk_rms,
            "trunc_rate": trunc_rate,
            "ent_coef": cur_ent_coef,
            "rnad_eta": cur_rnad_eta,
            "shaping_scale": cur_shaping,
            "gate_u1_akl": self.gate.last_akl,
            "gate_u1_abs_lp": self.gate.last_mean_abs_lp_diff,
            "mc_in_grounded": mc_stats["in_grounded"],
            "mc_deferred_drained": mc_stats["deferred_drained"],
            "mc_pending": mc_stats["pending_steps"],
            "mc_ready_queued": mc_stats["ready_steps"],
            "sp_s0_wr": (self.sp_s0_wins / self.sp_done) if self.sp_done > 0 else 0.5,
        }
        ok, msg = self.gate.check_finite(
            {
                "pg_loss": metrics["pg_loss"],
                "vf_loss": metrics["vf_loss"],
                "pub_vf_loss": metrics["pub_vf_loss"],
                "ppg_loss": metrics["ppg_loss"],
                "approx_kl": metrics["approx_kl"],
            }
        )
        if not ok:
            raise RuntimeError(f"HealthGate Gate 6 failed: {msg}")
        ok, msg = self.gate.check_trunk_rms_ratio(last_trunk_rms)
        if not ok:
            raise RuntimeError(f"HealthGate Gate 7 failed: {msg}")
        ok, msg = self.gate.check_pg_loss_window(update, metrics["pg_loss"])
        if not ok:
            raise RuntimeError(f"HealthGate Gate 4 failed: {msg}")
        if self.turn_mode != "single_player":
            ok, msg = self.gate.check_seat_symmetry(self.sp_s0_wins, self.sp_done)
            if not ok:
                raise RuntimeError(f"HealthGate Gate 5 failed: {msg}")
        return metrics

    def _run_ppg_phase(
        self,
        obs_l: torch.Tensor,
        tok_l: torch.Tensor,
        mask_l: torch.Tensor,
        priv_l: torch.Tensor,
        z_l: torch.Tensor,
        grounded_l: torch.Tensor,
        ready_batch: dict[str, torch.Tensor] | None,
        *,
        epochs: int,
    ) -> float:
        use_priv = self.net_cfg.priv_dim > 0 and self.net.has_priv_critic
        g_idx = torch.nonzero(grounded_l > 0.5, as_tuple=False).flatten()
        parts_obs, parts_tok, parts_mask, parts_priv, parts_z = [], [], [], [], []
        if g_idx.numel() > 0:
            parts_obs.append(obs_l[g_idx])
            parts_tok.append(tok_l[g_idx])
            parts_mask.append(mask_l[g_idx])
            parts_z.append(z_l[g_idx])
            if use_priv:
                parts_priv.append(priv_l[g_idx])
        if ready_batch is not None:
            parts_obs.append(ready_batch["obs"])
            parts_tok.append(ready_batch["tok"])
            parts_mask.append(ready_batch["mask"])
            parts_z.append(ready_batch["z_mc"])
            if use_priv:
                if "priv" in ready_batch:
                    parts_priv.append(ready_batch["priv"])
                else:
                    use_priv = False
        if not parts_obs:
            return 0.0

        p_obs = torch.cat(parts_obs, dim=0)
        p_tok = torch.cat(parts_tok, dim=0)
        p_mask = torch.cat(parts_mask, dim=0)
        p_priv = torch.cat(parts_priv, dim=0) if use_priv else None
        p_z = torch.cat(parts_z, dim=0)
        p_z_hl = hl_gauss_targets(p_z, num_bins=self.net_cfg.hl_bins, sigma=self.net_cfg.hl_sigma)

        n_tot = int(p_obs.shape[0])
        n_steps_cap = max(1, min(self.cfg.minibatches, self.cfg.ppg_max_steps))
        mb_sz = max(1, math.ceil(n_tot / n_steps_cap))
        micro_bsz = max(1, int(self.cfg.ppg_micro_bsz))
        nb = self.use_pin

        old_chunk = max(1, min(mb_sz, micro_bsz))
        stage_on_gpu = self.device.type == "cuda" and n_tot <= 262_144
        if stage_on_gpu:
            obs_dtype = torch.bfloat16 if self.use_amp else torch.float32
            p_obs_s = p_obs.to(device=self.device, dtype=obs_dtype, non_blocking=nb)
            p_tok_s = p_tok.to(device=self.device, non_blocking=nb)
            p_mask_s = p_mask.to(device=self.device, non_blocking=nb)
            p_priv_s = p_priv.to(device=self.device, dtype=obs_dtype, non_blocking=nb) if p_priv is not None else None
            p_z_hl_s = p_z_hl.to(device=self.device, non_blocking=nb)
            with torch.no_grad():
                old_logits_list = []
                for s in range(0, n_tot, old_chunk):
                    sp_priv = p_priv_s[s : s + old_chunk] if p_priv_s is not None else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                        o_old = _bucket_pad_forward(
                            self._net_ppg_fn,
                            p_obs_s[s : s + old_chunk],
                            p_tok_s[s : s + old_chunk],
                            p_mask_s[s : s + old_chunk],
                            sp_priv,
                            enable=self.use_bucket_pad,
                        )
                    old_logits_list.append(o_old["logits"].detach().float())
                old_logits_s = torch.cat(old_logits_list, dim=0)

            tot_loss = 0.0
            n_b = 0
            for _ in range(max(1, epochs)):
                perm = torch.randperm(n_tot, device=self.device)
                for s in range(0, n_tot, mb_sz):
                    b = perm[s : s + mb_sz]
                    mb_len = int(b.numel())
                    self.ppg_optimizer.zero_grad(set_to_none=True)
                    mb_loss_val = 0.0
                    for sub_s in range(0, mb_len, micro_bsz):
                        sb = b[sub_s : sub_s + micro_bsz]
                        weight = float(sb.numel()) / float(mb_len)
                        bp = p_priv_s[sb] if p_priv_s is not None else None
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                            out = _bucket_pad_forward(
                                self._net_ppg_fn,
                                p_obs_s[sb],
                                p_tok_s[sb],
                                p_mask_s[sb],
                                bp,
                                enable=self.use_bucket_pad,
                            )
                        v_pub_l = _hl_ce_loss(out["pub_hl_logits"], p_z_hl_s[sb]).mean()
                        v_crit_l = (
                            _hl_ce_loss(out["crit_hl_logits"], p_z_hl_s[sb]).mean()
                            if bp is not None
                            else 0.0
                        )
                        kl_clone = _masked_kl(old_logits_s[sb], out["logits"], p_mask_s[sb]).mean()
                        sub_loss = (v_pub_l + v_crit_l + self.cfg.ppg_beta_clone * kl_clone) * weight
                        sub_loss.backward()
                        mb_loss_val += float(sub_loss.item())
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                    self.ppg_optimizer.step()
                    tot_loss += mb_loss_val
                    n_b += 1
            return tot_loss / max(1, n_b)

        with torch.no_grad():
            old_logits = []
            for s in range(0, n_tot, old_chunk):
                sp_priv = (
                    p_priv[s : s + old_chunk].to(self.device, non_blocking=nb)
                    if p_priv is not None
                    else None
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    o_old = _bucket_pad_forward(
                        self._net_ppg_fn,
                        p_obs[s : s + old_chunk].to(self.device, non_blocking=nb),
                        p_tok[s : s + old_chunk].to(self.device, non_blocking=nb),
                        p_mask[s : s + old_chunk].to(self.device, non_blocking=nb),
                        sp_priv,
                        enable=self.use_bucket_pad,
                    )
                old_logits.append(o_old["logits"].detach().to("cpu", dtype=torch.float32))
            old_logits_all = torch.cat(old_logits, dim=0)

        tot_loss = 0.0
        n_b = 0
        for _ in range(max(1, epochs)):
            perm = torch.randperm(n_tot)
            for s in range(0, n_tot, mb_sz):
                b = perm[s : s + mb_sz]
                mb_len = int(b.numel())
                # Dedicated auxiliary optimizer leaves PPO momentum / SOAP preconditioners untouched.
                self.ppg_optimizer.zero_grad(set_to_none=True)
                mb_loss_val = 0.0
                for sub_s in range(0, mb_len, micro_bsz):
                    sb = b[sub_s : sub_s + micro_bsz]
                    weight = float(sb.numel()) / float(mb_len)
                    bo = p_obs[sb].to(self.device, non_blocking=nb)
                    bt = p_tok[sb].to(self.device, non_blocking=nb)
                    bm = p_mask[sb].to(self.device, non_blocking=nb)
                    bp = p_priv[sb].to(self.device, non_blocking=nb) if p_priv is not None else None
                    bz = p_z_hl[sb].to(self.device, non_blocking=nb)
                    bol = old_logits_all[sb].to(self.device, non_blocking=nb)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                        out = _bucket_pad_forward(
                            self._net_ppg_fn, bo, bt, bm, bp, enable=self.use_bucket_pad
                        )
                    v_pub_l = _hl_ce_loss(out["pub_hl_logits"], bz).mean()
                    v_crit_l = (
                        _hl_ce_loss(out["crit_hl_logits"], bz).mean() if bp is not None else 0.0
                    )
                    kl_clone = _masked_kl(bol, out["logits"], bm).mean()
                    sub_loss = (v_pub_l + v_crit_l + self.cfg.ppg_beta_clone * kl_clone) * weight
                    sub_loss.backward()
                    mb_loss_val += float(sub_loss.item())
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.ppg_optimizer.step()
                tot_loss += mb_loss_val
                n_b += 1
        return tot_loss / max(1, n_b)

    def save_checkpoint(
        self, gen_root: Path, update: int, ckpt_io: AsyncGenerationCheckpointer | None = None
    ) -> None:
        raw_sd = snapshot_net_cpu(self.net)
        ema_sd = snapshot_net_cpu(self.ema_net)
        reg_sd = snapshot_net_cpu(self.reg_net)
        opt_tensors, opt_meta = _pack_optimizer_tensors([*self.optimizers, self.ppg_optimizer])
        pool_snap = _snapshot_pool_state(self.pfsp_pool)
        net_cfg = self.net_cfg
        train_meta = {
            "update": update,
            "total_env_steps": self.total_env_steps,
            "sp_s0_wins": self.sp_s0_wins,
            "sp_done": self.sp_done,
            "baseline_trunk_rms": self.gate.baseline_trunk_rms,
            "cfg": asdict(self.cfg),
            "sp_s0_wr": (self.sp_s0_wins / self.sp_done) if self.sp_done > 0 else 0.5,
        }

        def _write(gen_dir: Path) -> None:
            tmp_net = PlainCoreCtxNet(net_cfg)
            tmp_net.load_state_dict(raw_sd, strict=True)
            export_safetensors(tmp_net, gen_dir / "model.raw.safetensors", include_critic=True)
            tmp_net.load_state_dict(ema_sd, strict=True)
            export_safetensors(tmp_net, gen_dir / "model.ema.safetensors", include_critic=True)
            export_safetensors(tmp_net, gen_dir / "model.actor.safetensors", include_critic=False)
            tmp_net.load_state_dict(reg_sd, strict=True)
            export_safetensors(tmp_net, gen_dir / "model.reg.safetensors", include_critic=True)

            pool_dir = gen_dir / "pfsp_pool"
            pool_dir.mkdir(parents=True, exist_ok=True)
            meta_rows: list[dict[str, Any]] = []
            for tier_name, entry in pool_snap["entries"]:
                ckpt = pool_dir / f"entry_{entry.entry_id:06d}.safetensors"
                tmp_net.load_state_dict(entry.cpu_state, strict=True)
                export_safetensors(tmp_net, ckpt, include_critic=True)
                meta_rows.append(entry.to_meta(tier_name))
            write_json_atomic(
                pool_dir / "pool.json",
                {
                    "next_id": pool_snap["next_id"],
                    "seen_reservoir": pool_snap["seen_reservoir"],
                    "entries": meta_rows,
                },
            )

            tmp_opt = gen_dir / "optimizer.safetensors.tmp"
            st_save_file(opt_tensors, str(tmp_opt), metadata={"opt_meta_json": json.dumps(opt_meta)})
            tmp_opt.replace(gen_dir / "optimizer.safetensors")
            write_json_atomic(gen_dir / "meta.json", train_meta)

        if ckpt_io is not None:
            ckpt_io.submit_generation(gen_root, update, _write)
        else:
            gen_dir = gen_root / f"u{update:06d}"
            gen_dir.mkdir(parents=True, exist_ok=True)
            _write(gen_dir)
            write_json_atomic(gen_root / "LATEST.json", {"update": update, "dir": gen_dir.name})

    def load_checkpoint(self, path: str | Path) -> int:
        ckpt_path = Path(path)
        latest_file = ckpt_path / "LATEST.json"
        if latest_file.exists():
            latest = json.loads(latest_file.read_text(encoding="utf-8"))
            gen_dir = ckpt_path / latest["dir"]
        else:
            gen_dir = ckpt_path
        if not (gen_dir / "model.raw.safetensors").exists():
            raise FileNotFoundError(f"Checkpoint directory incomplete or missing: {gen_dir}")

        raw_m = load_safetensors(gen_dir / "model.raw.safetensors", device=self.device, require_critic=True)
        ema_m = load_safetensors(gen_dir / "model.ema.safetensors", device=self.device, require_critic=True)
        reg_path = gen_dir / "model.reg.safetensors"
        reg_m = load_safetensors(
            reg_path if reg_path.exists() else (gen_dir / "model.raw.safetensors"),
            device=self.device,
            require_critic=True,
        )
        self.net.load_state_dict(raw_m.state_dict(), strict=True)
        if self.cfg.reset_ema_on_resume:
            _copy_params_inplace_(self.ema_net, self.net)
        else:
            self.ema_net.load_state_dict(ema_m.state_dict(), strict=True)
        self.reg_net.load_state_dict(reg_m.state_dict(), strict=True)

        opt_path = gen_dir / "optimizer.safetensors"
        if opt_path.exists():
            load_optimizer_safetensors(opt_path, [*self.optimizers, self.ppg_optimizer])

        pool_dir = gen_dir / "pfsp_pool"
        if (pool_dir / "pool.json").exists():
            self.pfsp_pool.load(pool_dir)
            nxt = self.pfsp_pool.sample()
            if nxt is not None:
                self.active_opp_entry = nxt
                _copy_state_dict_inplace_(self.pfsp_opp_net, nxt.cpu_state)
                self.pfsp_opp_net.eval()

        meta = json.loads((gen_dir / "meta.json").read_text(encoding="utf-8"))
        self.total_env_steps = int(meta.get("total_env_steps", 0))
        self.sp_s0_wins = float(meta.get("sp_s0_wins", 0.0))
        self.sp_done = int(meta.get("sp_done", 0))
        b_rms = meta.get("baseline_trunk_rms")
        self.gate.baseline_trunk_rms = float(b_rms) if b_rms is not None else None
        start_update = int(meta.get("update", 0))
        self.deferred_mc = DeferredMcBuffer(num_streams=2 * self.cfg.num_envs)
        # Resalt RNG & env seed on resume so continued training draws fresh games immediately.
        resume_seed = (self.cfg.seed ^ (start_update * 0x9E37_79B9)) & 0xFFFF_FFFF_FFFF_FFFF
        torch.manual_seed(int(resume_seed & 0x7FFF_FFFF))
        resume_shaping = _shaping_scale_at(
            start_update + 1, self.cfg.total_updates, self.cfg.shaping_scale_init, self.cfg.shaping_decay_frac
        )
        if self._env_factory is not None:
            self.env = self._env_factory(resume_seed, resume_shaping)
        else:
            self.env = _native.PyPokeBatchEnv(
                self.cfg.num_envs,
                resume_seed,
                self.cfg.max_turns,
                self.cfg.gamma,
                resume_shaping,
            )
        self.env.observe_into_ptrs(
            self._obs_cpu.data_ptr(),
            self._tok_cpu.data_ptr(),
            self._mask_cpu.data_ptr(),
            self._priv_cpu.data_ptr(),
            self._acted_cpu.data_ptr(),
            self._active_cpu.data_ptr(),
        )
        return start_update

    def train(self) -> list[dict[str, Any]]:
        cfg = self.cfg
        save_root = Path(cfg.save_dir)
        save_root.mkdir(parents=True, exist_ok=True)
        gen_root = save_root / "checkpoints_gen"
        watcher = SpotPreemptionWatcher(enable_gcp_poll=(self.device.type == "cuda"))
        ckpt_io = AsyncGenerationCheckpointer(gcs_prefix=cfg.gcs_prefix, keep_generations=3)
        watcher.start()

        start_update = self.load_checkpoint(cfg.resume_from) if cfg.resume_from else 0
        last_update = start_update
        last_saved_update = start_update
        history: list[dict[str, Any]] = []
        try:
            for update in range(start_update + 1, cfg.total_updates + 1):
                if watcher.should_stop():
                    if last_update > last_saved_update:
                        self.save_checkpoint(gen_root, last_update, ckpt_io)
                        last_saved_update = last_update
                    break
                m = self.run_update(update)
                history.append(m)
                last_update = update
                if cfg.save_every > 0 and update % cfg.save_every == 0:
                    self.save_checkpoint(gen_root, update, ckpt_io)
                    last_saved_update = update
                if cfg.eval_every > 0 and update % cfg.eval_every == 0:
                    if self.turn_mode != "simultaneous":
                        raise ValueError(
                            f"Built-in evaluate_vs_baseline only supports 'simultaneous' poke-engine; got {self.turn_mode!r}"
                        )
                    ev = evaluate_vs_baseline(
                        self.ema_net,
                        cfg.eval_baseline,
                        num_games=cfg.eval_games,
                        seed=cfg.seed + update,
                        max_turns=cfg.max_turns,
                        device=self.device,
                        amp_bf16=self.use_amp,
                    )
                    m[f"eval_{cfg.eval_baseline}_elo"] = ev["elo"]
                    m[f"eval_{cfg.eval_baseline}_score"] = ev["score"]
                if (
                    update == start_update + 1
                    or update == cfg.total_updates
                    or update % max(1, cfg.total_updates // 10) == 0
                ):
                    print(json.dumps(m), flush=True)
            if last_update > 0 and last_update > last_saved_update:
                self.save_checkpoint(gen_root, last_update, ckpt_io)
        finally:
            ckpt_io.close()
            watcher.close()
        return history


def main() -> None:
    ap = argparse.ArgumentParser(description="Retaim SDK simultaneous RL trainer")
    ap.add_argument("--preset", default="cpu-smoke", choices=["cpu-smoke", "blackwell-poke"])
    ap.add_argument("--total-updates", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--rollout-len", type=int, default=None)
    ap.add_argument("--ppg-every", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--ppg-micro-bsz", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-games", type=int, default=None)
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--optimizer", type=str, default=None, choices=["sliced-soap", "sliced-muon", "adamw"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--adamw-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--rnad-eta", type=float, default=None)
    ap.add_argument("--rnad-eta-end", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--ppo-epochs", type=int, default=None)
    ap.add_argument("--minibatches", type=int, default=None)
    ap.add_argument("--soap-freq", type=int, default=None)
    ap.add_argument("--shaping-scale", type=float, default=None)
    ap.add_argument("--shaping-decay-frac", type=float, default=None)
    ap.add_argument("--no-peri-ln", action="store_true")
    ap.add_argument(
        "--compile-mode",
        type=str,
        default=None,
        choices=["none", "default", "max-autotune-no-cudagraphs"],
    )
    ap.add_argument("--ent-coef", type=float, default=None)
    ap.add_argument("--ent-coef-end", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--eval-baseline", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--reset-ema-on-resume", action="store_true")
    ap.add_argument("--gcs-prefix", type=str, default=None)
    args = ap.parse_args()

    ov: dict[str, Any] = {}
    for flag, field_name in (
        ("total_updates", "total_updates"),
        ("num_envs", "num_envs"),
        ("rollout_len", "rollout_len"),
        ("ppg_every", "ppg_every"),
        ("d_model", "d_model"),
        ("n_heads", "n_heads"),
        ("n_layers", "n_layers"),
        ("ppg_micro_bsz", "ppg_micro_bsz"),
        ("save_every", "save_every"),
        ("eval_every", "eval_every"),
        ("eval_games", "eval_games"),
        ("save_dir", "save_dir"),
        ("optimizer", "optimizer"),
        ("lr", "lr"),
        ("adamw_lr", "adamw_lr"),
        ("weight_decay", "weight_decay"),
        ("rnad_eta", "rnad_eta"),
        ("rnad_eta_end", "rnad_eta_end"),
        ("gamma", "gamma"),
        ("ppo_epochs", "ppo_epochs"),
        ("minibatches", "minibatches"),
        ("soap_freq", "soap_freq"),
        ("shaping_scale", "shaping_scale_init"),
        ("shaping_decay_frac", "shaping_decay_frac"),
        ("compile_mode", "compile_mode"),
        ("ent_coef", "ent_coef"),
        ("ent_coef_end", "ent_coef_end"),
        ("seed", "seed"),
        ("eval_baseline", "eval_baseline"),
        ("resume", "resume_from"),
        ("gcs_prefix", "gcs_prefix"),
    ):
        v = getattr(args, flag)
        if v is not None:
            ov[field_name] = v
    if args.no_peri_ln:
        ov["peri_ln"] = False
    if args.reset_ema_on_resume:
        ov["reset_ema_on_resume"] = True
    # Avoid preset `*_end` accidentally ramping an overridden start coefficient upward.
    if args.rnad_eta is not None and args.rnad_eta_end is None:
        ov["rnad_eta_end"] = None
    if args.ent_coef is not None and args.ent_coef_end is None:
        ov["ent_coef_end"] = None
    cfg = preset_config(args.preset, **ov)
    trainer = RetaimTrainer(cfg)
    if isinstance(trainer.optimizers[0], (SlicedSOAP, SlicedMuon)):
        print("optimizer_coverage:", sliced_muon_coverage(trainer.net, trainer.optimizers[0].param_groups), flush=True)
    trainer.train()


if __name__ == "__main__":
    main()
