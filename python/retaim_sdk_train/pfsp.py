# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Simultaneous-move PFSP pool and static `2*N_sp + N_pfsp` vs `N_pfsp` batch split."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .net import PlainCoreCtxNet, export_safetensors, load_safetensors
from .spot_ops import write_json_atomic

PFSP_ANCHOR_SLOTS = 4
PFSP_RESERVOIR_SLOTS = 12
PFSP_RECENT_SLOTS = 6


@dataclass
class PfspEntry:
    entry_id: int
    update: int
    cpu_state: dict[str, torch.Tensor]
    ema_wr: float = 0.5
    games: float = 0.0

    def priority(self) -> float:
        x = max(0.0, min(1.0, 1.0 - self.ema_wr))
        return x * x + 0.015

    def record_batch(self, n_games: int, score_sum: float) -> None:
        if n_games <= 0:
            return
        batch_wr = score_sum / float(n_games)
        if self.games < 20.0:
            w = float(n_games) / (self.games + float(n_games))
        else:
            w = min(0.15, 1.0 - (0.95**n_games))
        self.ema_wr = (1.0 - w) * self.ema_wr + w * batch_wr
        self.games += float(n_games)

    def to_meta(self, tier: str) -> dict[str, Any]:
        return {
            "id": self.entry_id,
            "tier": tier,
            "update": self.update,
            "ema_wr": self.ema_wr,
            "games": self.games,
        }


def snapshot_net_cpu(net: PlainCoreCtxNet) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        return {
            name: p.detach().to(device="cpu", dtype=torch.float32, copy=True)
            for name, p in net.named_parameters()
        }


class PfspPool:
    """Three-tier stratified reservoir PFSP pool (anchor + reservoir + recent)."""

    def __init__(self, seed: int = 42, anchor_every: int = 50) -> None:
        self.rng = random.Random(seed)
        self.anchor_every = max(1, anchor_every)
        self.anchors: list[PfspEntry] = []
        self.reservoir: list[PfspEntry] = []
        self.recent: list[PfspEntry] = []
        self._next_id = 1
        self._seen_reservoir = 0

    def all_entries(self) -> list[PfspEntry]:
        return [*self.anchors, *self.reservoir, *self.recent]

    def __len__(self) -> int:
        return len(self.anchors) + len(self.reservoir) + len(self.recent)

    def add_snapshot(self, net: PlainCoreCtxNet, update: int) -> PfspEntry:
        entry = PfspEntry(
            entry_id=self._next_id,
            update=update,
            cpu_state=snapshot_net_cpu(net),
        )
        self._next_id += 1
        if update > 0 and update % self.anchor_every == 0 and len(self.anchors) < PFSP_ANCHOR_SLOTS:
            self.anchors.append(entry)
        else:
            self.recent.append(entry)
            if len(self.recent) > PFSP_RECENT_SLOTS:
                overflow = self.recent.pop(0)
                self._seen_reservoir += 1
                if len(self.reservoir) < PFSP_RESERVOIR_SLOTS:
                    self.reservoir.append(overflow)
                else:
                    j = self.rng.randrange(self._seen_reservoir)
                    if j < PFSP_RESERVOIR_SLOTS:
                        self.reservoir[j] = overflow
        return entry

    def sample(self) -> PfspEntry | None:
        entries = self.all_entries()
        if not entries:
            return None
        weights = [e.priority() for e in entries]
        return self.rng.choices(entries, weights=weights, k=1)[0]

    def save(self, pool_dir: Path, template_net: PlainCoreCtxNet) -> None:
        pool_dir.mkdir(parents=True, exist_ok=True)
        meta_rows: list[dict[str, Any]] = []
        saved_state = {k: v for k, v in template_net.named_parameters()}
        for tier_name, bucket in (
            ("anchor", self.anchors),
            ("reservoir", self.reservoir),
            ("recent", self.recent),
        ):
            for entry in bucket:
                ckpt = pool_dir / f"entry_{entry.entry_id:06d}.safetensors"
                if not ckpt.exists():
                    with torch.no_grad():
                        backup = {k: v.detach().cpu().clone() for k, v in saved_state.items()}
                        template_net.load_state_dict(entry.cpu_state, strict=False)
                        export_safetensors(template_net, ckpt, include_critic=True)
                        template_net.load_state_dict(backup, strict=False)
                meta_rows.append(entry.to_meta(tier_name))
        write_json_atomic(
            pool_dir / "pool.json",
            {"next_id": self._next_id, "seen_reservoir": self._seen_reservoir, "entries": meta_rows},
        )

    def load(self, pool_dir: Path) -> None:
        meta_path = pool_dir / "pool.json"
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._next_id = int(meta.get("next_id", 1))
        self._seen_reservoir = int(meta.get("seen_reservoir", 0))
        self.anchors.clear()
        self.reservoir.clear()
        self.recent.clear()
        for row in meta.get("entries", []):
            ckpt = pool_dir / f"entry_{int(row['id']):06d}.safetensors"
            if not ckpt.exists():
                continue
            loaded = load_safetensors(ckpt, device="cpu")
            entry = PfspEntry(
                entry_id=int(row["id"]),
                update=int(row["update"]),
                cpu_state=snapshot_net_cpu(loaded),
                ema_wr=float(row.get("ema_wr", 0.5)),
                games=float(row.get("games", 0.0)),
            )
            tier = row.get("tier", "recent")
            if tier == "anchor":
                self.anchors.append(entry)
            elif tier == "reservoir":
                self.reservoir.append(entry)
            else:
                self.recent.append(entry)


class SimultaneousRolloutSplit:
    """Static index split mapping `[N, 2]` streams into `2*N_sp + N_pfsp` learner vs `N_pfsp` opp."""

    def __init__(self, num_envs: int, pfsp_frac: float = 0.25) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        pfsp_frac = max(0.0, min(0.5, float(pfsp_frac)))
        self.num_envs = int(num_envs)
        if num_envs < 2:
            self.n_pfsp = 0
        else:
            # Keep `n_pfsp` even so PFSP environments split 50/50 between seat 0 and seat 1.
            self.n_pfsp = (round(num_envs * pfsp_frac) // 2) * 2
        self.n_sp = self.num_envs - self.n_pfsp

        learner_mask = torch.ones((self.num_envs, 2), dtype=torch.bool)
        for e in range(self.n_sp, self.num_envs):
            opp_seat = 1 - (e % 2)
            learner_mask[e, opp_seat] = False
        self.learner_seat_mask = learner_mask  # [N, 2] bool
        flat_learner = learner_mask.view(-1)
        self.learner_flat_idx = torch.nonzero(flat_learner, as_tuple=False).flatten()
        self.opp_flat_idx = torch.nonzero(~flat_learner, as_tuple=False).flatten()
        self.n_learner_rows = int(self.learner_flat_idx.numel())
        self.n_opp_rows = int(self.opp_flat_idx.numel())
        assert self.n_learner_rows == 2 * self.n_sp + self.n_pfsp
        assert self.n_opp_rows == self.n_pfsp
