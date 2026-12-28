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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file

from . import _native
from .deferred_mc import DeferredMcBuffer
from .health_gate import HealthGateConfig, HealthGateState, preflight_ratio_probe
from .net import PlainCoreCtxConfig, PlainCoreCtxNet, export_safetensors
from .pfsp import PfspPool, SimultaneousRolloutSplit, snapshot_net_cpu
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
    write_json_atomic,
)
from .targets import compute_simultaneous_gae_z_targets, hl_gauss_targets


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
    gamma: float = 0.995
    gae_lambda: float = 0.95
    rnad_eta: float = 0.05
    rnad_reg_interval: int = 50
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    pub_vf_coef: float = 0.25
    ppo_epochs: int = 2
    minibatches: int = 2
    max_grad_norm: float = 1.0
    ppg_every: int = 2
    ppg_epochs: int = 1
    ppg_beta_clone: float = 1.0
    ema_decay: float = 0.995
    ema_taper_end: float = 0.80
    wsd_decay_frac: float = 0.20
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ffn_mult: int = 2
    device: str = "cpu"
    amp_bf16: bool = False
    seed: int = 42
    save_dir: str = "runs/sdk_train"
    save_every: int = 25
    eval_every: int = 0
    eval_games: int = 64


def preset_config(name: str, **overrides: Any) -> TrainConfig:
    if name == "cpu-smoke":
        cfg = TrainConfig(preset=name)
    elif name == "blackwell-poke":
        cfg = TrainConfig(
            preset=name,
            num_envs=256,
            rollout_len=64,
            total_updates=400,
            pfsp_frac=0.25,
            pfsp_snapshot_every=10,
            optimizer="sliced-soap",
            lr=3e-4,
            adamw_lr=3e-4,
            weight_decay=1e-2,
            gamma=0.995,
            gae_lambda=0.95,
            rnad_eta=0.05,
            rnad_reg_interval=40,
            ppo_epochs=2,
            minibatches=8,
            ppg_every=4,
            ppg_epochs=2,
            d_model=256,
            n_heads=8,
            n_layers=6,
            ffn_mult=2,
            device="cuda",
            amp_bf16=True,
            save_every=50,
            eval_every=100,
            eval_games=256,
        )
    else:
        raise ValueError(f"Unknown preset: {name}")
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"Unknown TrainConfig field: {k}")
        setattr(cfg, k, v)
    return cfg


def _masked_log_probs_and_entropy(
    logits: torch.Tensor, action_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact masked FP32 `log_probs` and Shannon entropy without illegal-mass NaNs."""
    mask_b = action_mask > 0.5
    any_ok = mask_b.any(dim=-1, keepdim=True)
    safe_mask = torch.where(any_ok, mask_b, torch.ones_like(mask_b))
    clean_logits = logits.float().masked_fill(~safe_mask, -1e9)
    log_p = F.log_softmax(clean_logits, dim=-1)
    probs = log_p.exp().masked_fill(~safe_mask, 0.0)
    safe_lp = log_p.masked_fill(~safe_mask, 0.0)
    ent = -(probs * safe_lp).sum(dim=-1)
    return log_p, ent


def _masked_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Compute exact `KL(softmax(p_logits) || softmax(q_logits))` over legal actions."""
    mask_b = action_mask > 0.5
    any_ok = mask_b.any(dim=-1, keepdim=True)
    safe_mask = torch.where(any_ok, mask_b, torch.ones_like(mask_b))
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
        return cfg.ema_decay
    rem = max(1, total_updates - decay_start)
    prog = min(1.0, float(update - decay_start) / float(rem))
    return cfg.ema_decay + prog * (cfg.ema_taper_end - cfg.ema_decay)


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
    se = float(pair_scores.std(unbiased=True).item() / math.sqrt(max(1, pair_scores.numel()))) if pair_scores.numel() > 1 else 0.0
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


class RetaimTrainer:
    """Simultaneous-move RL trainer over `PyPokeBatchEnv`."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.device = torch.device(cfg.device)
        self.use_amp = bool(cfg.amp_bf16 and self.device.type == "cuda")

        self.env = _native.PyPokeBatchEnv(cfg.num_envs, cfg.seed, cfg.max_turns, 1.0)
        self.layout = self.env.layout()
        self.net_cfg = PlainCoreCtxConfig.from_layout(
            self.layout,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            ffn_mult=cfg.ffn_mult,
        )

        self.net = PlainCoreCtxNet(self.net_cfg).to(self.device)
        self.ema_net = copy.deepcopy(self.net).to(self.device).eval()
        self.reg_net = copy.deepcopy(self.net).to(self.device).eval()
        self.pfsp_opp_net = copy.deepcopy(self.net).to(self.device).eval()
        for m in (self.ema_net, self.reg_net, self.pfsp_opp_net):
            for p in m.parameters():
                p.requires_grad_(False)

        self.split = SimultaneousRolloutSplit(cfg.num_envs, cfg.pfsp_frac)
        self.pfsp_pool = PfspPool(seed=cfg.seed + 17)
        self.active_opp_entry = self.pfsp_pool.add_snapshot(self.net, update=0)
        self.pfsp_opp_net.load_state_dict(self.active_opp_entry.cpu_state, strict=False)

        self.deferred_mc = DeferredMcBuffer(num_streams=2 * cfg.num_envs)
        self.optimizers, self.base_lrs = self._build_optimizers()
        self.gate = HealthGateState(
            HealthGateConfig(
                ppo_epochs=cfg.ppo_epochs,
                lp_periodic_every=20,
            )
        )

        n = cfg.num_envs
        self._obs_cpu = torch.empty((n, 2, self.net_cfg.obs_f32_dim), dtype=torch.float32)
        self._tok_cpu = torch.empty((n, 2, self.net_cfg.num_tokens), dtype=torch.int32)
        self._mask_cpu = torch.empty((n, 2, self.net_cfg.action_dim), dtype=torch.float32)
        self._priv_cpu = torch.empty((n, 2, self.net_cfg.priv_dim), dtype=torch.float32)
        self._acted_cpu = torch.empty((n, 2), dtype=torch.float32)
        self._active_cpu = torch.empty((n, 2), dtype=torch.float32)
        self._act_cpu = torch.zeros((n, 2), dtype=torch.int64)
        self._rew_cpu = torch.empty((n, 2), dtype=torch.float32)
        self._done_cpu = torch.empty((n,), dtype=torch.float32)
        self._trunc_cpu = torch.empty((n,), dtype=torch.float32)
        self._term_cpu = torch.empty((n, 2), dtype=torch.float32)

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

    def _sample_learner_and_opp(
        self,
        obs_2: torch.Tensor,
        tok_2: torch.Tensor,
        mask_2: torch.Tensor,
        priv_2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run learner (`2*N_sp + N_pfsp`) + frozen PFSP opp (`N_pfsp`) on current `[N, 2, ...]` state."""
        n = self.cfg.num_envs
        l_idx = self.split.learner_flat_idx
        o_idx = self.split.opp_flat_idx

        obs_f = obs_2.view(2 * n, -1)
        tok_f = tok_2.view(2 * n, -1)
        mask_f = mask_2.view(2 * n, -1)
        priv_f = priv_2.view(2 * n, -1)

        actions_f = torch.zeros((2 * n,), dtype=torch.int64)
        old_lp_f = torch.zeros((2 * n,), dtype=torch.float32)
        v_crit_f = torch.zeros((2 * n,), dtype=torch.float32)
        v_pub_f = torch.zeros((2 * n,), dtype=torch.float32)
        kl_reg_f = torch.zeros((2 * n,), dtype=torch.float32)

        with torch.no_grad():
            lo = obs_f[l_idx].to(self.device)
            lt = tok_f[l_idx].to(self.device)
            lm = mask_f[l_idx].to(self.device)
            lpv = priv_f[l_idx].to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                out_l = self.net(lo, lt, lm, lpv)
                out_r = self.reg_net(lo, lt, lm)
            log_p_l, _ = _masked_log_probs_and_entropy(out_l["logits"], lm)
            probs_l = log_p_l.exp().masked_fill(~(lm > 0.5), 0.0)
            probs_l = probs_l / probs_l.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sampled_l = torch.multinomial(probs_l, num_samples=1).squeeze(-1)
            chosen_lp_l = log_p_l.gather(-1, sampled_l.unsqueeze(-1)).squeeze(-1)
            kl_l = _masked_kl(out_l["logits"], out_r["logits"], lm)

            actions_f[l_idx] = sampled_l.to("cpu")
            old_lp_f[l_idx] = chosen_lp_l.to("cpu", dtype=torch.float32)
            v_crit_f[l_idx] = out_l["v_crit"].to("cpu", dtype=torch.float32)
            v_pub_f[l_idx] = out_l["v_pub"].to("cpu", dtype=torch.float32)
            kl_reg_f[l_idx] = kl_l.to("cpu", dtype=torch.float32)

            if o_idx.numel() > 0:
                oo = obs_f[o_idx].to(self.device)
                ot = tok_f[o_idx].to(self.device)
                om = mask_f[o_idx].to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    out_o = self.pfsp_opp_net(oo, ot, om)
                log_p_o, _ = _masked_log_probs_and_entropy(out_o["logits"], om)
                probs_o = log_p_o.exp().masked_fill(~(om > 0.5), 0.0)
                probs_o = probs_o / probs_o.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sampled_o = torch.multinomial(probs_o, num_samples=1).squeeze(-1)
                actions_f[o_idx] = sampled_o.to("cpu")

        return (
            actions_f.view(n, 2),
            old_lp_f.view(n, 2),
            v_crit_f.view(n, 2),
            v_pub_f.view(n, 2),
            kl_reg_f.view(n, 2),
        )

    def _collect_rollout(self) -> dict[str, torch.Tensor]:
        t_len = self.cfg.rollout_len
        n = self.cfg.num_envs
        c = self.net_cfg

        obs_buf = torch.empty((t_len, n, 2, c.obs_f32_dim), dtype=torch.float32)
        tok_buf = torch.empty((t_len, n, 2, c.num_tokens), dtype=torch.int32)
        mask_buf = torch.empty((t_len, n, 2, c.action_dim), dtype=torch.float32)
        priv_buf = torch.empty((t_len, n, 2, c.priv_dim), dtype=torch.float32)
        acted_buf = torch.empty((t_len, n, 2), dtype=torch.float32)
        act_buf = torch.empty((t_len, n, 2), dtype=torch.int64)
        old_lp_buf = torch.empty((t_len, n, 2), dtype=torch.float32)
        val_buf = torch.empty((t_len, n, 2), dtype=torch.float32)
        vpub_buf = torch.empty((t_len, n, 2), dtype=torch.float32)
        kl_buf = torch.empty((t_len, n, 2), dtype=torch.float32)
        rew_buf = torch.empty((t_len, n, 2), dtype=torch.float32)
        done_buf = torch.empty((t_len, n), dtype=torch.float32)
        term_buf = torch.empty((t_len, n, 2), dtype=torch.float32)

        self.net.eval()
        opp_games = 0
        opp_learner_score = 0.0

        for t in range(t_len):
            obs_buf[t].copy_(self._obs_cpu)
            tok_buf[t].copy_(self._tok_cpu)
            mask_buf[t].copy_(self._mask_cpu)
            priv_buf[t].copy_(self._priv_cpu)
            acted_buf[t].copy_(self._acted_cpu)

            actions, old_lp, v_crit, v_pub, kl_reg = self._sample_learner_and_opp(
                self._obs_cpu, self._tok_cpu, self._mask_cpu, self._priv_cpu
            )
            act_buf[t].copy_(actions)
            old_lp_buf[t].copy_(old_lp)
            val_buf[t].copy_(v_crit)
            vpub_buf[t].copy_(v_pub)
            kl_buf[t].copy_(kl_reg)
            self._act_cpu.copy_(actions)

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
            rew_buf[t].copy_(self._rew_cpu)
            done_buf[t].copy_(self._done_cpu)
            term_buf[t].copy_(self._term_cpu)

            done_idx = torch.nonzero(self._done_cpu > 0.5, as_tuple=False).flatten().tolist()
            for e in done_idx:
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

        # Bootstrap value V(s_T).
        last_vals = torch.zeros((n, 2), dtype=torch.float32)
        with torch.no_grad():
            lo = self._obs_cpu.view(2 * n, -1).to(self.device)
            lt = self._tok_cpu.view(2 * n, -1).to(self.device)
            lm = self._mask_cpu.view(2 * n, -1).to(self.device)
            lpv = self._priv_cpu.view(2 * n, -1).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                out_last = self.net(lo, lt, lm, lpv)
            last_vals.copy_(out_last["v_crit"].to("cpu", dtype=torch.float32).view(n, 2))

        return {
            "obs": obs_buf,
            "tok": tok_buf,
            "mask": mask_buf,
            "priv": priv_buf,
            "acted": acted_buf,
            "act": act_buf,
            "old_lp": old_lp_buf,
            "val": val_buf,
            "vpub": vpub_buf,
            "kl": kl_buf,
            "rew": rew_buf,
            "done": done_buf,
            "term": term_buf,
            "last_val": last_vals,
        }

    def run_update(self, update: int) -> dict[str, Any]:
        cfg = self.cfg
        self._set_lr_scale(_lr_schedule_mult(update, cfg.total_updates, cfg.wsd_decay_frac))
        if update > 1 and cfg.rnad_reg_interval > 0 and (update - 1) % cfg.rnad_reg_interval == 0:
            self.reg_net.load_state_dict(snapshot_net_cpu(self.net), strict=False)
            self.reg_net.to(self.device).eval()

        if self.split.n_opp_rows > 0 and update > 1 and update % max(1, cfg.pfsp_snapshot_every) == 0:
            self.pfsp_pool.add_snapshot(self.net, update=update - 1)
            nxt = self.pfsp_pool.sample()
            if nxt is not None:
                self.active_opp_entry = nxt
                self.pfsp_opp_net.load_state_dict(nxt.cpu_state, strict=False)
                self.pfsp_opp_net.to(self.device).eval()

        rb = self._collect_rollout()
        tgt = compute_simultaneous_gae_z_targets(
            rb["rew"],
            rb["kl"],
            rb["val"],
            rb["done"],
            rb["acted"],
            rb["last_val"],
            rb["last_val"],
            rnad_eta=cfg.rnad_eta,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
        )

        t_len, n = cfg.rollout_len, cfg.num_envs
        s_cnt = 2 * n
        learner_mask_2 = self.split.learner_seat_mask.unsqueeze(0).expand(t_len, n, 2).float()
        keep_mask = (tgt["policy_mask"] * learner_mask_2).view(t_len, s_cnt)
        done_s = rb["done"].unsqueeze(-1).expand(t_len, n, 2).reshape(t_len, s_cnt)
        term_s = rb["term"].view(t_len, s_cnt)

        in_grounded, ready_batch, mc_stats = self.deferred_mc.ingest_rollout(
            payload={
                "obs": rb["obs"].view(t_len, s_cnt, -1),
                "tok": rb["tok"].view(t_len, s_cnt, -1),
                "mask": rb["mask"].view(t_len, s_cnt, -1),
                "priv": rb["priv"].view(t_len, s_cnt, -1),
            },
            keep_mask=keep_mask,
            done=done_s,
            terminal_values=term_s,
        )

        # Build flat learner-decision batch for PPO.
        keep_idx = torch.nonzero(keep_mask.view(-1) > 0.5, as_tuple=False).flatten()
        if keep_idx.numel() == 0:
            return {"update": update, "skipped": True, "mc_stats": mc_stats}

        obs_l = rb["obs"].view(t_len * s_cnt, -1)[keep_idx]
        tok_l = rb["tok"].view(t_len * s_cnt, -1)[keep_idx]
        mask_l = rb["mask"].view(t_len * s_cnt, -1)[keep_idx]
        priv_l = rb["priv"].view(t_len * s_cnt, -1)[keep_idx]
        act_l = rb["act"].view(t_len * s_cnt)[keep_idx]
        old_lp_l = rb["old_lp"].view(t_len * s_cnt)[keep_idx]
        adv_l = tgt["advantages"].view(t_len * s_cnt)[keep_idx]
        ret_l = tgt["returns"].view(t_len * s_cnt)[keep_idx]
        z_l = tgt["z_targets"].view(t_len * s_cnt)[keep_idx]
        grounded_l = in_grounded.view(t_len * s_cnt)[keep_idx]

        adv_std = adv_l.std(unbiased=False)
        adv_norm = (adv_l - adv_l.mean()) / adv_std.clamp_min(1e-6) if adv_l.numel() > 1 else torch.zeros_like(adv_l)
        ret_hl_l = hl_gauss_targets(ret_l, num_bins=self.net_cfg.hl_bins, sigma=self.net_cfg.hl_sigma)
        z_hl_l = hl_gauss_targets(z_l, num_bins=self.net_cfg.hl_bins, sigma=self.net_cfg.hl_sigma)

        if update == 1:
            preflight_ratio_probe(
                self.net,
                {
                    "obs_f32": obs_l[: min(16, obs_l.shape[0])].to(self.device),
                    "token_ids": tok_l[: min(16, tok_l.shape[0])].to(self.device),
                    "action_mask": mask_l[: min(16, mask_l.shape[0])].to(self.device),
                    "priv_f32": priv_l[: min(16, priv_l.shape[0])].to(self.device),
                },
                is_amp=self.use_amp,
            )

        # Keep `net` in eval mode (no dropout) matching rollout forward pass.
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
            perm = torch.arange(m) if (epoch == 0) else torch.randperm(m)
            for mb_i, start in enumerate(range(0, m, mb_size)):
                b = perm[start : start + mb_size]
                bo = obs_l[b].to(self.device)
                bt = tok_l[b].to(self.device)
                bm = mask_l[b].to(self.device)
                bp = priv_l[b].to(self.device)
                ba = act_l[b].to(self.device)
                bolp = old_lp_l[b].to(self.device)
                badv = adv_norm[b].to(self.device)
                bret_hl = ret_hl_l[b].to(self.device)
                bz_hl = z_hl_l[b].to(self.device)
                bg = grounded_l[b].to(self.device)

                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    out = self.net(bo, bt, bm, bp, return_trunk_rms=True)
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
                if bg.sum().item() > 0.0:
                    pub_vf_loss = (_hl_ce_loss(out["pub_hl_logits"], bz_hl) * bg).sum() / bg.sum().clamp_min(1.0)
                else:
                    # Keep pub value head live on Update 1 even if zero episodes terminated yet.
                    pub_vf_loss = _hl_ce_loss(out["pub_hl_logits"], bret_hl).mean() * 0.25
                ent_loss = ent.mean()
                loss = pg_loss + cfg.vf_coef * vf_loss + cfg.pub_vf_coef * pub_vf_loss - cfg.ent_coef * ent_loss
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

        # Optional Lean-PPG auxiliary value phase on grounded + deferred MC batch.
        ppg_loss_val = 0.0
        if cfg.ppg_every > 0 and update % cfg.ppg_every == 0:
            ppg_loss_val = self._run_ppg_phase(
                obs_l, tok_l, mask_l, priv_l, z_l, grounded_l, ready_batch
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
            "gate_u1_akl": self.gate.last_akl,
            "gate_u1_abs_lp": self.gate.last_mean_abs_lp_diff,
            "mc_in_grounded": mc_stats["in_grounded"],
            "mc_deferred_drained": mc_stats["deferred_drained"],
            "mc_pending": mc_stats["pending_steps"],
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
    ) -> float:
        g_idx = torch.nonzero(grounded_l > 0.5, as_tuple=False).flatten()
        parts_obs, parts_tok, parts_mask, parts_priv, parts_z = [], [], [], [], []
        if g_idx.numel() > 0:
            parts_obs.append(obs_l[g_idx])
            parts_tok.append(tok_l[g_idx])
            parts_mask.append(mask_l[g_idx])
            parts_priv.append(priv_l[g_idx])
            parts_z.append(z_l[g_idx])
        if ready_batch is not None:
            parts_obs.append(ready_batch["obs"])
            parts_tok.append(ready_batch["tok"])
            parts_mask.append(ready_batch["mask"])
            parts_priv.append(ready_batch["priv"])
            parts_z.append(ready_batch["z_mc"])
        if not parts_obs:
            return 0.0

        p_obs = torch.cat(parts_obs, dim=0)
        p_tok = torch.cat(parts_tok, dim=0)
        p_mask = torch.cat(parts_mask, dim=0)
        p_priv = torch.cat(parts_priv, dim=0)
        p_z = torch.cat(parts_z, dim=0)
        p_z_hl = hl_gauss_targets(p_z, num_bins=self.net_cfg.hl_bins, sigma=self.net_cfg.hl_sigma)

        n_tot = int(p_obs.shape[0])
        mb_sz = max(1, min(1024, math.ceil(n_tot / max(1, self.cfg.minibatches))))
        with torch.no_grad():
            old_logits = []
            for s in range(0, n_tot, mb_sz):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    o_old = self.net(
                        p_obs[s : s + mb_sz].to(self.device),
                        p_tok[s : s + mb_sz].to(self.device),
                        p_mask[s : s + mb_sz].to(self.device),
                    )
                old_logits.append(o_old["logits"].detach().to("cpu", dtype=torch.float32))
            old_logits_all = torch.cat(old_logits, dim=0)

        tot_loss = 0.0
        n_b = 0
        for _ in range(self.cfg.ppg_epochs):
            perm = torch.randperm(n_tot)
            for s in range(0, n_tot, mb_sz):
                b = perm[s : s + mb_sz]
                bo = p_obs[b].to(self.device)
                bt = p_tok[b].to(self.device)
                bm = p_mask[b].to(self.device)
                bp = p_priv[b].to(self.device)
                bz = p_z_hl[b].to(self.device)
                bol = old_logits_all[b].to(self.device)

                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    out = self.net(bo, bt, bm, bp)
                v_pub_l = _hl_ce_loss(out["pub_hl_logits"], bz).mean()
                v_crit_l = _hl_ce_loss(out["crit_hl_logits"], bz).mean()
                kl_clone = _masked_kl(bol, out["logits"], bm).mean()
                loss = 0.5 * (v_pub_l + v_crit_l) + self.cfg.ppg_beta_clone * kl_clone
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                for opt in self.optimizers:
                    opt.step()
                tot_loss += float(loss.item())
                n_b += 1
        return tot_loss / max(1, n_b)

    def save_checkpoint(self, gen_root: Path, update: int, ckpt_io: AsyncGenerationCheckpointer | None = None) -> None:
        raw_sd = snapshot_net_cpu(self.net)
        ema_sd = snapshot_net_cpu(self.ema_net)
        opt_tensors, opt_meta = _pack_optimizer_tensors(self.optimizers)
        net_cfg = self.net_cfg
        train_meta = {
            "update": update,
            "total_env_steps": self.total_env_steps,
            "cfg": asdict(self.cfg),
            "sp_s0_wr": (self.sp_s0_wins / self.sp_done) if self.sp_done > 0 else 0.5,
        }

        def _write(gen_dir: Path) -> None:
            tmp_net = PlainCoreCtxNet(net_cfg)
            tmp_net.load_state_dict(raw_sd, strict=False)
            export_safetensors(tmp_net, gen_dir / "model.raw.safetensors", include_critic=True)
            tmp_net.load_state_dict(ema_sd, strict=False)
            export_safetensors(tmp_net, gen_dir / "model.ema.safetensors", include_critic=True)
            export_safetensors(tmp_net, gen_dir / "model.actor.safetensors", include_critic=False)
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

    def train(self) -> list[dict[str, Any]]:
        cfg = self.cfg
        save_root = Path(cfg.save_dir)
        save_root.mkdir(parents=True, exist_ok=True)
        gen_root = save_root / "checkpoints_gen"
        watcher = SpotPreemptionWatcher(enable_gcp_poll=(self.device.type == "cuda"))
        ckpt_io = AsyncGenerationCheckpointer(keep_generations=3)
        watcher.start()

        history: list[dict[str, Any]] = []
        last_update = 0
        try:
            for update in range(1, cfg.total_updates + 1):
                if watcher.should_stop():
                    self.save_checkpoint(gen_root, last_update, ckpt_io)
                    break
                m = self.run_update(update)
                history.append(m)
                last_update = update
                if cfg.save_every > 0 and update % cfg.save_every == 0:
                    self.save_checkpoint(gen_root, update, ckpt_io)
                if cfg.eval_every > 0 and update % cfg.eval_every == 0:
                    ev = evaluate_vs_baseline(
                        self.ema_net,
                        "random",
                        num_games=cfg.eval_games,
                        seed=cfg.seed + update,
                        max_turns=cfg.max_turns,
                        device=self.device,
                        amp_bf16=self.use_amp,
                    )
                    m["eval_random_elo"] = ev["elo"]
                    m["eval_random_score"] = ev["score"]
                if update == 1 or update == cfg.total_updates or update % max(1, cfg.total_updates // 10) == 0:
                    print(json.dumps(m), flush=True)
            if last_update > 0:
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
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--optimizer", type=str, default=None, choices=["sliced-soap", "sliced-muon", "adamw"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    ov: dict[str, Any] = {}
    for k in ("total_updates", "num_envs", "save_dir", "optimizer", "seed"):
        v = getattr(args, k)
        if v is not None:
            ov[k] = v
    cfg = preset_config(args.preset, **ov)
    trainer = RetaimTrainer(cfg)
    if isinstance(trainer.optimizers[0], (SlicedSOAP, SlicedMuon)):
        print("optimizer_coverage:", sliced_muon_coverage(trainer.net, trainer.optimizers[0].param_groups), flush=True)
    trainer.train()


if __name__ == "__main__":
    main()
