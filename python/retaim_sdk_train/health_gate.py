# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Fail-fast training health gates (7 gates + pre-flight ratio probe)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch


@dataclass
class HealthGateConfig:
    lp_consistency_max: float = 2e-3
    lp_consistency_max_amp: float = 2.5e-2
    lp_consistency_akl_max: float = 2e-3
    lp_periodic_every: int = 20
    lp_periodic_akl_max: float = 5e-4
    pg_loss_window_start: int = 50
    pg_loss_window_end: int = 100
    pg_loss_min_samples: int = 10
    pg_loss_max_mean: float = 5e-4
    pg_loss_max_mean_single_epoch: float = 4e-3
    ppo_epochs: int = 2
    sp_s0_min_done: int = 100
    sp_s0_wr_low: float = 0.35
    sp_s0_wr_high: float = 0.65
    trunk_rms_max_ratio: float = 10.0
    ignored_dead_param_substrings: tuple[str, ...] = ()


@dataclass
class HealthGateState:
    cfg: HealthGateConfig = field(default_factory=HealthGateConfig)
    pg_losses_window: list[float] = field(default_factory=list)
    zero_grad_checked: bool = False
    lp_consistency_checked: bool = False
    pg_window_checked: bool = False
    last_akl: float = 0.0
    last_mean_abs_lp_diff: float = 0.0
    baseline_trunk_rms: float | None = None

    def check_zero_grad(self, named_parameters: Iterable[tuple[str, torch.nn.Parameter]]) -> list[str]:
        """Gate 1: verify 100% of active `requires_grad` parameters received non-zero gradients."""
        missing: list[str] = []
        for name, param in named_parameters:
            if not param.requires_grad:
                continue
            if any(sub in name for sub in self.cfg.ignored_dead_param_substrings):
                continue
            grad = param.grad
            if grad is None or float(grad.abs().sum().item()) <= 0.0:
                missing.append(name)
        self.zero_grad_checked = True
        return missing

    def check_lp_consistency(
        self,
        mean_abs_lp_diff: float,
        *,
        is_amp: bool = False,
        approx_kl: float | None = None,
    ) -> tuple[bool, str]:
        """Gate 2: Update-1 epoch-0 minibatch-0 rollout-vs-train log_prob mismatch check."""
        self.lp_consistency_checked = True
        self.last_mean_abs_lp_diff = float(mean_abs_lp_diff)
        if approx_kl is not None:
            self.last_akl = float(approx_kl)
        if not math.isfinite(mean_abs_lp_diff):
            return False, f"non-finite mean_abs_lp_diff={mean_abs_lp_diff}"
        if approx_kl is not None and not math.isfinite(approx_kl):
            return False, f"non-finite approx_kl={approx_kl}"
        limit = self.cfg.lp_consistency_max_amp if is_amp else self.cfg.lp_consistency_max
        if mean_abs_lp_diff > limit:
            return False, f"mean_abs_lp_diff={mean_abs_lp_diff:.6f} > {limit:.6f} (is_amp={is_amp})"
        if approx_kl is not None and approx_kl > self.cfg.lp_consistency_akl_max:
            return False, f"approx_kl={approx_kl:.6f} > {self.cfg.lp_consistency_akl_max:.6f}"
        return True, ""

    def check_periodic_lp_consistency(
        self,
        update: int,
        approx_kl: float,
        *,
        is_amp: bool = False,
    ) -> tuple[bool, str]:
        """Gate 3: Periodic epoch-0 minibatch-0 drift guard."""
        if self.cfg.lp_periodic_every <= 0 or update <= 1 or update % self.cfg.lp_periodic_every != 0:
            return True, ""
        if not math.isfinite(approx_kl):
            return False, f"u{update}: non-finite periodic approx_kl={approx_kl}"
        limit = self.cfg.lp_periodic_akl_max * (5.0 if is_amp else 1.0)
        if approx_kl > limit:
            return False, f"u{update}: periodic approx_kl={approx_kl:.6f} > {limit:.6f}"
        return True, ""

    def check_pg_loss_window(self, update: int, pg_loss: float) -> tuple[bool, str]:
        """Gate 4: Detect stalled/diverging policy gradient across configured window."""
        if self.cfg.pg_loss_window_start <= update <= self.cfg.pg_loss_window_end:
            self.pg_losses_window.append(float(pg_loss))
        if (
            not self.pg_window_checked
            and update >= self.cfg.pg_loss_window_end
            and len(self.pg_losses_window) >= self.cfg.pg_loss_min_samples
        ):
            self.pg_window_checked = True
            mean_pg = sum(self.pg_losses_window) / float(len(self.pg_losses_window))
            limit = (
                self.cfg.pg_loss_max_mean_single_epoch
                if self.cfg.ppo_epochs <= 1
                else self.cfg.pg_loss_max_mean
            )
            if mean_pg > limit:
                return False, f"u{update}: mean pg_loss={mean_pg:.6f} > {limit:.6f}"
        return True, ""

    def check_seat_symmetry(self, sp_s0_wins: float, sp_done: int) -> tuple[bool, str]:
        """Gate 5: Self-play seat-0 win rate must stay balanced."""
        if sp_done < self.cfg.sp_s0_min_done:
            return True, ""
        wr = sp_s0_wins / float(sp_done)
        if wr < self.cfg.sp_s0_wr_low or wr > self.cfg.sp_s0_wr_high:
            return False, f"self-play seat-0 win rate={wr:.3f} outside [{self.cfg.sp_s0_wr_low}, {self.cfg.sp_s0_wr_high}]"
        return True, ""

    @staticmethod
    def check_finite(values: dict[str, float]) -> tuple[bool, str]:
        """Gate 6: All tracked losses and metrics must be finite."""
        for k, v in values.items():
            if not math.isfinite(float(v)):
                return False, f"non-finite metric {k}={v}"
        return True, ""

    def check_trunk_rms_ratio(self, trunk_rms: float) -> tuple[bool, str]:
        """Gate 7: Detect silent activation norm explosion relative to initial trunk RMS."""
        if not math.isfinite(trunk_rms) or trunk_rms <= 0.0:
            return False, f"invalid trunk_rms={trunk_rms}"
        if self.baseline_trunk_rms is None:
            self.baseline_trunk_rms = float(trunk_rms)
            return True, ""
        ratio = float(trunk_rms) / max(1e-6, self.baseline_trunk_rms)
        if ratio > self.cfg.trunk_rms_max_ratio or ratio < (1.0 / self.cfg.trunk_rms_max_ratio):
            return False, f"trunk_rms ratio={ratio:.2f} outside [1/{self.cfg.trunk_rms_max_ratio}, {self.cfg.trunk_rms_max_ratio}]"
        return True, ""


def preflight_ratio_probe(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    is_amp: bool = False,
) -> dict[str, float]:
    """Run two identical forward passes on `batch` verifying determinism before training."""
    was_training = model.training
    model.eval()
    use_amp = bool(is_amp and batch["obs_f32"].device.type == "cuda")
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            o1 = model(batch["obs_f32"], batch["token_ids"], batch["action_mask"], batch.get("priv_f32"))
            o2 = model(batch["obs_f32"], batch["token_ids"], batch["action_mask"], batch.get("priv_f32"))
        lp1 = torch.log_softmax(o1["logits"].float(), dim=-1)
        lp2 = torch.log_softmax(o2["logits"].float(), dim=-1)
        valid = batch["action_mask"] > 0.5
        diff = (lp1 - lp2).abs().masked_fill(~valid, 0.0)
        denom = valid.float().sum().clamp_min(1.0)
        max_abs = float(diff.max().item())
        mean_abs = float((diff.sum() / denom).item())
        limit = 1e-2 if is_amp else 1e-5
        if mean_abs > limit:
            raise RuntimeError(f"preflight_ratio_probe failed: mean_abs={mean_abs:.6e} > {limit:.6e}")
        return {"mean_abs_lp_diff": mean_abs, "max_abs_lp_diff": max_abs}
    finally:
        model.train(was_training)
