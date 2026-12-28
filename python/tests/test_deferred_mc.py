# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Unit tests for simultaneous `2*N` stream `DeferredMcBuffer` invariants."""

from __future__ import annotations

import torch
from retaim_sdk_train.deferred_mc import DeferredMcBuffer


def test_terminal_forced_wait_flushes_pending_without_double_count() -> None:
    buf = DeferredMcBuffer(num_streams=2)

    # Rollout 1: no done yet. Stream 0 acts at t=0,2; Stream 1 acts at t=0,1,2.
    obs1 = torch.arange(6, dtype=torch.float32).view(3, 2, 1)
    keep1 = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
    done1 = torch.zeros((3, 2))
    term1 = torch.zeros((3, 2))
    g1, r1, s1 = buf.ingest_rollout({"obs": obs1}, keep1, done1, term1)
    assert g1.sum().item() == 0.0
    assert r1 is None
    assert s1["pending_steps"] == 5

    # Rollout 2: episode ends at t=1 where stream 0 has keep_mask=0 (forced wait)!
    obs2 = (torch.arange(6, dtype=torch.float32) + 100.0).view(3, 2, 1)
    keep2 = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
    done2 = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    term2 = torch.tensor([[0.0, 0.0], [1.0, -1.0], [0.0, 0.0]])
    g2, r2, s2 = buf.ingest_rollout({"obs": obs2}, keep2, done2, term2)

    # Grounded frames in rollout 2 are strictly t<=1 where keep2==1 (only stream 1 at t=0,1).
    assert g2.sum().item() == 2.0
    assert g2[0, 1] == 1.0 and g2[1, 1] == 1.0
    assert g2[0, 0] == 0.0 and g2[1, 0] == 0.0
    assert g2[2, 0] == 0.0 and g2[2, 1] == 0.0

    # Prior pending frames flushed for BOTH streams (2 from s0 w/ +1.0, 3 from s1 w/ -1.0).
    assert r2 is not None
    assert s2["deferred_drained"] == 5
    s0_obs = r2["obs"][r2["z_mc"] > 0].squeeze(-1).tolist()
    s1_obs = r2["obs"][r2["z_mc"] < 0].squeeze(-1).tolist()
    assert sorted(s0_obs) == [0.0, 4.0]
    assert sorted(s1_obs) == [1.0, 3.0, 5.0]
    # Zero overlap with grounded frames from rollout 2 (101, 103) and tail (104, 105) stays pending.
    assert s2["pending_steps"] == 2


def test_invalid_stream_drops_pending_cleanly() -> None:
    buf = DeferredMcBuffer(num_streams=2)
    obs1 = torch.ones((2, 2, 1))
    buf.ingest_rollout({"obs": obs1}, torch.ones((2, 2)), torch.zeros((2, 2)), torch.zeros((2, 2)))
    assert buf.pending_steps() == 4

    done2 = torch.tensor([[1.0, 1.0]])
    term2 = torch.tensor([[1.0, -1.0]])
    valid2 = torch.tensor([[1.0, 0.0]])
    _g2, r2, s2 = buf.ingest_rollout(
        {"obs": torch.zeros((1, 2, 1))},
        torch.zeros((1, 2)),
        done2,
        term2,
        valid_stream_mask=valid2,
    )
    assert r2 is not None
    assert s2["deferred_drained"] == 2
    assert torch.all(r2["z_mc"] == 1.0)
    assert buf.pending_steps() == 0
