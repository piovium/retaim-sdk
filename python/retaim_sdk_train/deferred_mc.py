# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Cross-rollout deferred exact-MC buffer for `S = 2 * N` simultaneous `(env, seat)` streams.

Enforces two critical invariants for simultaneous-move games with asymmetric forced waits:
1. **Zero lost pending tails**: when `done[t, s] == 1` and `valid_stream_mask[t, s] == 1`, all
   pending earlier decisions in stream `s` are flushed with `terminal_values[t, s]` *even when*
   `keep_mask[t, s] == 0` (e.g. a seat forced to wait on the terminal step).
2. **Zero double-counting**: frame `(t, s)` itself is included (either in `in_grounded_mask`
   or buffered in `_pending[s]`) strictly iff `keep_mask[t, s] == 1`.
"""

from __future__ import annotations

from collections import deque

import torch


class DeferredMcBuffer:
    """CPU-side ring buffer holding incomplete `(env, seat)` episode tails across rollouts."""

    def __init__(
        self,
        num_streams: int,
        max_pending_per_stream: int = 256,
        max_ready_cap: int = 262_144,
    ) -> None:
        if num_streams < 1:
            raise ValueError("num_streams must be >= 1")
        self.num_streams = int(num_streams)
        self.max_pending_per_stream = int(max_pending_per_stream)
        self.max_ready_cap = int(max_ready_cap)
        self._pending: list[list[dict[str, torch.Tensor]]] = [[] for _ in range(self.num_streams)]
        self._pending_lens: list[int] = [0] * self.num_streams
        self._ready: deque[dict[str, torch.Tensor]] = deque()
        self._ready_steps: int = 0

    def _clear_stream(self, stream_idx: int) -> None:
        self._pending[stream_idx].clear()
        self._pending_lens[stream_idx] = 0

    def _append_pending(self, stream_idx: int, chunk: dict[str, torch.Tensor]) -> None:
        first_key = next(iter(chunk))
        length = int(chunk[first_key].shape[0])
        if length <= 0:
            return
        self._pending[stream_idx].append(chunk)
        self._pending_lens[stream_idx] += length
        while self._pending_lens[stream_idx] > self.max_pending_per_stream and self._pending[stream_idx]:
            dropped = self._pending[stream_idx].pop(0)
            self._pending_lens[stream_idx] -= int(dropped[first_key].shape[0])

    def enqueue_ready(self, batch: dict[str, torch.Tensor]) -> int:
        """Append an already-grounded CPU batch (must include `'z_mc'`) into the ready queue."""
        if "z_mc" not in batch:
            raise ValueError("enqueue_ready batch must contain 'z_mc'")
        n_rows = int(batch["z_mc"].shape[0])
        if n_rows <= 0:
            return 0
        cpu_batch = {k: v.detach().to(device="cpu").contiguous().clone() for k, v in batch.items()}
        self._ready.append(cpu_batch)
        self._ready_steps += n_rows
        while self._ready_steps > self.max_ready_cap and self._ready:
            dropped = self._ready.popleft()
            self._ready_steps -= int(dropped["z_mc"].shape[0])
        return n_rows

    def ingest_rollout(
        self,
        payload: dict[str, torch.Tensor],
        keep_mask: torch.Tensor,
        done: torch.Tensor,
        terminal_values: torch.Tensor,
        valid_stream_mask: torch.Tensor | None = None,
        *,
        drain_ready: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None, dict[str, int]]:
        """Process one `[T, S, ...]` CPU rollout across `S` simultaneous `(env, seat)` streams.

        Args:
            payload: dict of tensors shaped `[T, S, ...]`. All tensors must share `T` and `S`.
            keep_mask: `[T, S]` float/bool mask of learner decision frames to supervise/buffer.
            done: `[T, S]` float/bool episode termination flags (broadcast from `[T, N]`).
            terminal_values: `[T, S]` exact terminal outcome in `[-1, 1]` on done steps.
            valid_stream_mask: optional `[T, S]` mask of whether terminal outcomes on stream `s`
                are valid to resolve pending tails (defaults to all-ones).

        Returns:
            - `in_grounded_mask`: `[T, S]` float32 mask of frames inside THIS rollout whose
              exact episode outcome is already known (no double-count with `ready_batch`).
            - `ready_batch`: dict containing all payload keys plus `"z_mc"` drained from
              prior-rollout pending tails that just resolved, or `None`.
            - `stats`: counts (`in_grounded`, `deferred_drained`, `pending_steps`, `ready_steps`).
        """
        if not payload:
            raise ValueError("payload must be non-empty")
        t_steps, s_cnt = int(done.shape[0]), int(done.shape[1])
        if s_cnt != self.num_streams:
            raise ValueError(f"Expected num_streams={self.num_streams}, got {s_cnt}")
        keys = tuple(payload.keys())
        cpu_payload = {k: v.detach().to(device="cpu") for k, v in payload.items()}
        for k, v in cpu_payload.items():
            if int(v.shape[0]) != t_steps or int(v.shape[1]) != s_cnt:
                raise ValueError(f"payload[{k!r}] shape {tuple(v.shape)} does not match ({t_steps}, {s_cnt}, ...)")

        keep_b = keep_mask.detach().to(device="cpu") > 0.5
        done_b = done.detach().to(device="cpu") > 0.5
        term_f = terminal_values.detach().to(device="cpu", dtype=torch.float32)
        valid_b = (
            torch.ones((t_steps, s_cnt), dtype=torch.bool)
            if valid_stream_mask is None
            else (valid_stream_mask.detach().to(device="cpu") > 0.5)
        )

        in_grounded = torch.zeros((t_steps, s_cnt), dtype=torch.float32)
        for s in range(s_cnt):
            done_steps = torch.nonzero(done_b[:, s], as_tuple=False).flatten().tolist()
            if done_steps:
                first_done = int(done_steps[0])
                last_done = int(done_steps[-1])

                # 1. Flush pending frames from earlier rollouts at `first_done` EVEN IF keep_mask[first_done, s] == 0.
                if self._pending[s]:
                    if bool(valid_b[first_done, s]):
                        z_val = float(term_f[first_done, s])
                        merged: dict[str, torch.Tensor] = {
                            k: torch.cat([c[k] for c in self._pending[s]], dim=0) for k in keys
                        }
                        n_flushed = int(merged[keys[0]].shape[0])
                        merged["z_mc"] = torch.full((n_flushed,), z_val, dtype=torch.float32)
                        self._ready.append(merged)
                        self._ready_steps += n_flushed
                    self._clear_stream(s)

                # 2. Mark in-rollout learner frames at `t <= last_done` as grounded (never double-buffered).
                in_grounded[: last_done + 1, s] = keep_b[: last_done + 1, s].to(dtype=torch.float32)

                # 3. Buffer any learner frames strictly after `last_done` for future rollouts.
                tail_start = last_done + 1
                if tail_start < t_steps:
                    tail_idx = torch.nonzero(keep_b[tail_start:, s], as_tuple=False).flatten() + tail_start
                    if tail_idx.numel() > 0:
                        chunk = {k: cpu_payload[k][tail_idx, s].contiguous().clone() for k in keys}
                        self._append_pending(s, chunk)
            else:
                # No termination in this rollout: buffer every kept frame in stream `s`.
                keep_idx = torch.nonzero(keep_b[:, s], as_tuple=False).flatten()
                if keep_idx.numel() > 0:
                    chunk = {k: cpu_payload[k][keep_idx, s].contiguous().clone() for k in keys}
                    self._append_pending(s, chunk)

        while self._ready_steps > self.max_ready_cap and self._ready:
            dropped = self._ready.popleft()
            self._ready_steps -= int(dropped["z_mc"].shape[0])

        ready_batch: dict[str, torch.Tensor] | None = None
        deferred_drained = 0
        if drain_ready and self._ready:
            all_keys = (*keys, "z_mc")
            chunks = list(self._ready)
            self._ready.clear()
            self._ready_steps = 0
            ready_batch = {k: torch.cat([c[k] for c in chunks], dim=0) for k in all_keys}
            deferred_drained = int(ready_batch["z_mc"].shape[0])

        stats = {
            "in_grounded": int(in_grounded.sum().item()),
            "deferred_drained": deferred_drained,
            "pending_steps": int(sum(self._pending_lens)),
            "ready_steps": int(self._ready_steps),
        }
        return in_grounded, ready_batch, stats

    def pending_steps(self) -> int:
        return int(sum(self._pending_lens))
