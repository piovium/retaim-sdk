# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Wave-batched paired-mirror benchmark harness for `PlainCoreCtxNet + SM-SO-ISMCTS`.

Evaluates an actor-only public checkpoint (`has_priv_critic == False`) against:
- Tier 1: `"raw_nn"` (ablation: search vs greedy NN) and `"random"`
- Tier 2: `"blind_eval_1ply"` and `"blind_mcts"` (fair imperfect-info search baselines)
- Tier 3: `"oracle_expectiminimax_d2"` and `"oracle_mcts"` (perfect-information ceiling)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from . import _native
from .net import PlainCoreCtxNet, load_safetensors


def _paired_stats(scores: list[float], turns: list[int], elapsed_s: float, baseline: str) -> dict[str, Any]:
    s_t = torch.tensor(scores, dtype=torch.float32)
    win_rate = float(((s_t + 1.0) * 0.5).mean().item())
    wins = int((s_t > 0.5).sum().item())
    losses = int((s_t < -0.5).sum().item())
    draws = int(len(scores) - wins - losses)
    pair_scores = ((s_t.view(-1, 2) + 1.0) * 0.5).mean(dim=1)
    n_pairs = int(pair_scores.numel())
    se = float(pair_scores.std(unbiased=True).item() / math.sqrt(max(1, n_pairs))) if n_pairs > 1 else 0.0
    ci_lo = max(0.0, win_rate - 1.96 * se)
    ci_hi = min(1.0, win_rate + 1.96 * se)

    # Two-sided normal z-test against H0: score = 0.5 using paired-mirror SE.
    if se > 0.0:
        z = abs(win_rate - 0.5) / se
        p_val = math.erfc(z / math.sqrt(2.0))
    else:
        p_val = 1.0 if abs(win_rate - 0.5) < 1e-12 else 0.0

    def _to_elo(p: float) -> float:
        pc = max(1e-4, min(1.0 - 1e-4, p))
        return 400.0 * math.log10(pc / (1.0 - pc))

    return {
        "baseline": baseline,
        "games": len(scores),
        "pairs": n_pairs,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score": win_rate,
        "paired_se": se,
        "paired_score_ci_95": [ci_lo, ci_hi],
        "elo": _to_elo(win_rate),
        "paired_elo_ci_95": [_to_elo(ci_lo), _to_elo(ci_hi)],
        "p_value": p_val,
        "avg_turns": sum(turns) / float(max(1, len(turns))),
        "elapsed_s": elapsed_s,
    }


@torch.no_grad()
def evaluate_search_vs_baseline(
    net: PlainCoreCtxNet,
    baseline: str,
    *,
    num_games: int = 64,
    search_worlds: int = 8,
    sims_per_world: int = 32,
    c_puct: float = 1.5,
    baseline_worlds: int = 4,
    baseline_iters: int = 1000,
    seed: int = 42,
    max_turns: int = 150,
    device: str | torch.device = "cpu",
    amp_bf16: bool = False,
) -> dict[str, Any]:
    """Run wave-batched `SM-SO-ISMCTS` paired-mirror evaluation against `baseline`."""
    dev = torch.device(device)
    was_train = net.training
    net.eval()
    env = _native.PyPokeSmSearchEvalEnv(
        int(num_games),
        baseline,
        int(search_worlds),
        int(sims_per_world),
        float(c_puct),
        int(baseline_worlds),
        int(baseline_iters),
        int(seed),
        int(max_turns),
    )
    cfg = net.cfg
    max_rows = env.max_wave_rows()
    obs_w = torch.empty((max_rows, cfg.obs_f32_dim), dtype=torch.float32, device="cpu")
    tok_w = torch.empty((max_rows, cfg.num_tokens), dtype=torch.int32, device="cpu")
    mask_w = torch.empty((max_rows, cfg.action_dim), dtype=torch.float32, device="cpu")
    logits_w = torch.empty((max_rows, cfg.action_dim), dtype=torch.float32, device="cpu")
    vpub_w = torch.empty((max_rows,), dtype=torch.float32, device="cpu")

    is_raw_opp = baseline == "raw_nn"
    obs_o = torch.empty((num_games, cfg.obs_f32_dim), dtype=torch.float32, device="cpu")
    tok_o = torch.empty((num_games, cfg.num_tokens), dtype=torch.int32, device="cpu")
    mask_o = torch.empty((num_games, cfg.action_dim), dtype=torch.float32, device="cpu")
    act_o = torch.empty((num_games,), dtype=torch.float32, device="cpu")
    opp_actions = torch.zeros((num_games,), dtype=torch.int64, device="cpu")

    use_amp = bool(amp_bf16 and dev.type == "cuda")
    t0 = time.perf_counter()
    try:
        while True:
            n_active = env.begin_turn()
            if n_active == 0:
                break
            while True:
                n_rows = env.prepare_eval_wave_ptrs(obs_w.data_ptr(), tok_w.data_ptr(), mask_w.data_ptr())
                if n_rows == 0:
                    break
                # Evaluate in bounded chunks to keep VRAM flat even for large `num_games * worlds`.
                chunk = 4096
                for s in range(0, n_rows, chunk):
                    e = min(n_rows, s + chunk)
                    od = obs_w[s:e].to(device=dev)
                    td = tok_w[s:e].to(device=dev)
                    md = mask_w[s:e].to(device=dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = net(od, td, md)
                    logits_w[s:e].copy_(out["logits"].to(device="cpu", dtype=torch.float32))
                    vpub_w[s:e].copy_(out["v_pub"].to(device="cpu", dtype=torch.float32))
                env.apply_eval_wave_ptrs(logits_w.data_ptr(), vpub_w.data_ptr())

            if is_raw_opp:
                env.observe_raw_opp_ptrs(obs_o.data_ptr(), tok_o.data_ptr(), mask_o.data_ptr(), act_o.data_ptr())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out_o = net(obs_o.to(device=dev), tok_o.to(device=dev), mask_o.to(device=dev))
                opp_actions.copy_(out_o["logits"].argmax(dim=-1).to(device="cpu", dtype=torch.int64))
                rem = env.finish_turn(opp_actions.data_ptr())
            else:
                rem = env.finish_turn(0)
            if rem == 0:
                break
        scores, turns = env.results()
    finally:
        net.train(was_train)

    res = _paired_stats(scores, turns, time.perf_counter() - t0, baseline)
    res["search_worlds"] = int(search_worlds)
    res["sims_per_world"] = int(sims_per_world)
    res["c_puct"] = float(c_puct)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-tier Slice 3 SM-SO-ISMCTS evaluation")
    ap.add_argument("--checkpoint", required=True, help="Actor-only or full .safetensors checkpoint")
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--search-worlds", type=int, default=8)
    ap.add_argument("--sims-per-world", type=int, default=32)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--baseline-worlds", type=int, default=4)
    ap.add_argument("--baseline-iters", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--tiers", default="1,2,3")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Load strictly actor-only public model (zero privileged critic access).
    net = load_safetensors(args.checkpoint, device=args.device, require_critic=False)
    tiers = {t.strip() for t in args.tiers.split(",") if t.strip()}
    matchups: list[str] = []
    if "1" in tiers:
        matchups.extend(["raw_nn", "random"])
    if "2" in tiers:
        matchups.extend(["blind_eval_1ply", "blind_mcts"])
    if "3" in tiers:
        matchups.extend(["oracle_expectiminimax_d2", "oracle_mcts"])

    results: list[dict[str, Any]] = []
    for i, opp in enumerate(matchups):
        res = evaluate_search_vs_baseline(
            net,
            opp,
            num_games=args.games,
            search_worlds=args.search_worlds,
            sims_per_world=args.sims_per_world,
            c_puct=args.c_puct,
            baseline_worlds=args.baseline_worlds,
            baseline_iters=args.baseline_iters,
            seed=args.seed + i * 1000,
            max_turns=args.max_turns,
            device=args.device,
            amp_bf16=args.amp_bf16,
        )
        results.append(res)
        print(json.dumps(res), flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"checkpoint": args.checkpoint, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
