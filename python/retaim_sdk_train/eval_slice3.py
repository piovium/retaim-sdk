# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Wave-batched paired-mirror benchmark harness for `PlainCoreCtxNet + SM-SO-ISMCTS`.

Evaluates both **Raw Greedy NN** (anchor baselines) and **NN + SM-SO-ISMCTS** against:
- Tier 1: `"raw_nn"` (search vs greedy NN) and `"random"`
- Tier 2: `"blind_eval_1ply"` and `"blind_mcts"` (fair imperfect-info search baselines)
- Tier 3: `"oracle_expectiminimax_d2"` and `"oracle_mcts"` (perfect-information ceiling)

Value evaluation modes for search leaves:
- Default (`use_det_critic=False`): strictly public observer-perspective `v_pub`
  (zero self-revelation phantom gain; works with both actor-only and full checkpoints).
- Optional (`use_det_critic=True`): complete-state `v_crit` evaluated strictly on the
  *determinized particle* sampled from public observations (eliminates revelation jumps
  on both sides while remaining bitwise blind-invariant; requires full checkpoint).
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


def _to_elo(p: float) -> float:
    pc = max(1e-4, min(1.0 - 1e-4, p))
    return 400.0 * math.log10(pc / (1.0 - pc))


def _wilson_ci_95(p: float, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    z2 = z * z
    nf = float(max(1, n))
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _paired_stats(
    scores: list[float],
    turns: list[int],
    elapsed_s: float,
    baseline: str,
    *,
    mode: str = "search",
    trunc_count: int = 0,
) -> dict[str, Any]:
    s_t = torch.tensor(scores, dtype=torch.float32)
    win_rate = float(((s_t + 1.0) * 0.5).mean().item())
    seat_0_score = float(((s_t[0::2] + 1.0) * 0.5).mean().item())
    seat_1_score = float(((s_t[1::2] + 1.0) * 0.5).mean().item())
    wins = int((s_t > 0.5).sum().item())
    losses = int((s_t < -0.5).sum().item())
    draws = int(len(scores) - wins - losses)
    pair_scores = ((s_t.view(-1, 2) + 1.0) * 0.5).mean(dim=1)
    n_pairs = int(pair_scores.numel())

    if n_pairs <= 1:
        se: float | None = None
        ci_lo, ci_hi = 0.0, 1.0
        p_val = 1.0
    else:
        se_val = float(pair_scores.std(unbiased=True).item() / math.sqrt(float(n_pairs)))
        se = se_val
        if se_val <= 1e-12:
            if abs(win_rate - 0.5) < 1e-12:
                p_val = 1.0
            else:
                # Exact two-sided sign/binomial p-value when all pairs share identical score.
                p_val = min(1.0, 2.0 * (0.5**n_pairs))
            ci_lo, ci_hi = _wilson_ci_95(win_rate, n_pairs)
        else:
            ci_lo = max(0.0, win_rate - 1.96 * se_val)
            ci_hi = min(1.0, win_rate + 1.96 * se_val)
            z = abs(win_rate - 0.5) / se_val
            p_val = math.erfc(z / math.sqrt(2.0))

    return {
        "mode": mode,
        "baseline": baseline,
        "games": len(scores),
        "pairs": n_pairs,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "trunc_count": int(trunc_count),
        "score": win_rate,
        "seat_0_score": seat_0_score,
        "seat_1_score": seat_1_score,
        "paired_se": se,
        "paired_score_ci_95": [ci_lo, ci_hi],
        "elo": _to_elo(win_rate),
        "paired_elo_ci_95": [_to_elo(ci_lo), _to_elo(ci_hi)],
        "p_value": p_val,
        "avg_turns": sum(turns) / float(max(1, len(turns))),
        "elapsed_s": elapsed_s,
    }


@torch.no_grad()
def evaluate_raw_nn_vs_baseline(
    net: PlainCoreCtxNet,
    baseline: str,
    *,
    num_games: int = 64,
    baseline_worlds: int = 4,
    baseline_iters: int = 1000,
    seed: int = 42,
    max_turns: int = 150,
    device: str | torch.device = "cpu",
    amp_bf16: bool = False,
    compile_model: bool = False,
    encode_opp_ability: bool = True,
) -> dict[str, Any]:
    """Paired-mirror evaluation of Raw Greedy `net` against a compiled Rust `Baseline`."""
    dev = torch.device(device)
    was_train = net.training
    net.eval()
    eval_net = torch.compile(net) if (compile_model and dev.type == "cuda") else net
    env = _native.PyPokeVsBaselineEnv(
        int(num_games),
        baseline,
        int(baseline_worlds),
        int(baseline_iters),
        int(seed),
        int(max_turns),
        bool(encode_opp_ability),
    )
    cfg = net.cfg
    pin = dev.type == "cuda"
    obs_cpu = torch.empty((num_games, cfg.obs_f32_dim), dtype=torch.float32, pin_memory=pin)
    tok_cpu = torch.empty((num_games, cfg.num_tokens), dtype=torch.int32, pin_memory=pin)
    mask_cpu = torch.empty((num_games, cfg.action_dim), dtype=torch.float32, pin_memory=pin)
    active_cpu = torch.empty((num_games,), dtype=torch.float32, pin_memory=pin)
    act_cpu = torch.zeros((num_games,), dtype=torch.int64, pin_memory=pin)

    use_amp = bool(amp_bf16 and dev.type == "cuda")
    t0 = time.perf_counter()
    try:
        while True:
            n_active = env.observe_learner_into_ptrs(
                obs_cpu.data_ptr(), tok_cpu.data_ptr(), mask_cpu.data_ptr(), active_cpu.data_ptr()
            )
            if n_active == 0:
                break
            od = obs_cpu.to(device=dev, non_blocking=pin)
            td = tok_cpu.to(device=dev, non_blocking=pin)
            md = mask_cpu.to(device=dev, non_blocking=pin)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = eval_net(od, td, md)
            act_cpu.copy_(out["logits"].argmax(dim=-1).to(device="cpu", dtype=torch.int64))
            rem = env.step_learner_ptrs(act_cpu.data_ptr())
            if rem == 0:
                break
        scores, turns = env.results()
        trunc_count = sum(1 for flag in env.truncated_flags() if flag)
    finally:
        net.train(was_train)

    return _paired_stats(scores, turns, time.perf_counter() - t0, baseline, mode="raw_nn", trunc_count=trunc_count)


@torch.no_grad()
def evaluate_search_vs_baseline(
    net: PlainCoreCtxNet,
    baseline: str,
    *,
    num_games: int = 64,
    search_worlds: int = 8,
    sims_per_world: int = 64,
    c_puct: float = 1.5,
    exp3_c: float = 2.0,
    use_det_critic: bool = False,
    baseline_worlds: int = 4,
    baseline_iters: int = 1000,
    seed: int = 42,
    max_turns: int = 150,
    device: str | torch.device = "cpu",
    amp_bf16: bool = False,
    compile_model: bool = False,
    encode_opp_ability: bool = True,
) -> dict[str, Any]:
    """Run wave-batched `SM-SO-ISMCTS` paired-mirror evaluation against `baseline`."""
    if use_det_critic and not net.has_priv_critic:
        raise ValueError("use_det_critic=True requires a checkpoint with critic weights (has_priv_critic=True)")

    dev = torch.device(device)
    was_train = net.training
    net.eval()
    eval_net = torch.compile(net) if (compile_model and dev.type == "cuda") else net
    env = _native.PyPokeSmSearchEvalEnv(
        int(num_games),
        baseline,
        int(search_worlds),
        int(sims_per_world),
        float(c_puct),
        float(exp3_c),
        bool(use_det_critic),
        int(baseline_worlds),
        int(baseline_iters),
        int(seed),
        int(max_turns),
        bool(encode_opp_ability),
    )
    cfg = net.cfg
    pin = dev.type == "cuda"
    max_rows = env.max_wave_rows()
    obs_w = torch.empty((max_rows, cfg.obs_f32_dim), dtype=torch.float32, pin_memory=pin)
    tok_w = torch.empty((max_rows, cfg.num_tokens), dtype=torch.int32, pin_memory=pin)
    mask_w = torch.empty((max_rows, cfg.action_dim), dtype=torch.float32, pin_memory=pin)
    priv_w = (
        torch.empty((max_rows, max(1, cfg.priv_dim)), dtype=torch.float32, pin_memory=pin)
        if use_det_critic
        else None
    )
    logits_w = torch.empty((max_rows, cfg.action_dim), dtype=torch.float32, pin_memory=pin)
    val_w = torch.empty((max_rows,), dtype=torch.float32, pin_memory=pin)

    is_raw_opp = baseline == "raw_nn"
    obs_o = torch.empty((num_games, cfg.obs_f32_dim), dtype=torch.float32, pin_memory=pin)
    tok_o = torch.empty((num_games, cfg.num_tokens), dtype=torch.int32, pin_memory=pin)
    mask_o = torch.empty((num_games, cfg.action_dim), dtype=torch.float32, pin_memory=pin)
    act_o = torch.empty((num_games,), dtype=torch.float32, pin_memory=pin)
    opp_actions = torch.zeros((num_games,), dtype=torch.int64, pin_memory=pin)

    use_amp = bool(amp_bf16 and dev.type == "cuda")
    chunk = 8192
    t0 = time.perf_counter()
    try:
        while True:
            n_active = env.begin_turn()
            if n_active == 0:
                break
            while True:
                p_ptr = priv_w.data_ptr() if priv_w is not None else 0
                n_rows = env.prepare_eval_wave_ptrs(obs_w.data_ptr(), tok_w.data_ptr(), mask_w.data_ptr(), p_ptr)
                if n_rows == 0:
                    break
                for s in range(0, n_rows, chunk):
                    e = min(n_rows, s + chunk)
                    od = obs_w[s:e].to(device=dev, non_blocking=pin)
                    td = tok_w[s:e].to(device=dev, non_blocking=pin)
                    md = mask_w[s:e].to(device=dev, non_blocking=pin)
                    pd = priv_w[s:e, : cfg.priv_dim].to(device=dev, non_blocking=pin) if priv_w is not None else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = eval_net(od, td, md, pd)
                    logits_w[s:e].copy_(out["logits"].to(device="cpu", dtype=torch.float32))
                    val_key = "v_crit" if use_det_critic else "v_pub"
                    val_w[s:e].copy_(out[val_key].to(device="cpu", dtype=torch.float32))
                env.apply_eval_wave_ptrs(logits_w.data_ptr(), val_w.data_ptr())

            if is_raw_opp:
                env.observe_raw_opp_ptrs(obs_o.data_ptr(), tok_o.data_ptr(), mask_o.data_ptr(), act_o.data_ptr())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out_o = eval_net(
                        obs_o.to(device=dev, non_blocking=pin),
                        tok_o.to(device=dev, non_blocking=pin),
                        mask_o.to(device=dev, non_blocking=pin),
                    )
                opp_actions.copy_(out_o["logits"].argmax(dim=-1).to(device="cpu", dtype=torch.int64))
                rem = env.finish_turn(opp_actions.data_ptr())
            else:
                rem = env.finish_turn(0)
            if rem == 0:
                break
        scores, turns = env.results()
        trunc_count = sum(1 for flag in env.truncated_flags() if flag)
    finally:
        net.train(was_train)

    res = _paired_stats(scores, turns, time.perf_counter() - t0, baseline, mode="search", trunc_count=trunc_count)
    res["search_worlds"] = int(search_worlds)
    res["sims_per_world"] = int(sims_per_world)
    res["c_puct"] = float(c_puct)
    res["exp3_c"] = float(exp3_c)
    res["use_det_critic"] = bool(use_det_critic)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-tier Slice 3 Raw-NN + SM-SO-ISMCTS evaluation")
    ap.add_argument("--checkpoint", required=True, help="Actor-only or full .safetensors checkpoint")
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--search-worlds", type=int, default=8)
    ap.add_argument("--sims-per-world", type=int, default=64)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--exp3-c", type=float, default=2.0)
    ap.add_argument("--use-det-critic", action="store_true")
    ap.add_argument("--baseline-worlds", type=int, default=4)
    ap.add_argument("--baseline-iters", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp-bf16", action="store_true")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA eval")
    ap.add_argument(
        "--legacy-no-opp-ability",
        action="store_true",
        help="Mask opponent revealed abilities to avoid OOD shift on legacy u001600 checkpoints",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--tiers", default="1,2,3")
    ap.add_argument("--skip-raw-nn", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Load full critic weights only when `--use-det-critic` is requested; public forward never touches critic.
    net = load_safetensors(args.checkpoint, device=args.device, require_critic=args.use_det_critic)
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
        pair_seed = args.seed + i * 1000
        if not args.skip_raw_nn and opp != "raw_nn":
            raw_res = evaluate_raw_nn_vs_baseline(
                net,
                opp,
                num_games=args.games,
                baseline_worlds=args.baseline_worlds,
                baseline_iters=args.baseline_iters,
                seed=pair_seed,
                max_turns=args.max_turns,
                device=args.device,
                amp_bf16=args.amp_bf16,
                compile_model=args.compile,
                encode_opp_ability=not args.legacy_no_opp_ability,
            )
            results.append(raw_res)
            print(json.dumps(raw_res), flush=True)

        res = evaluate_search_vs_baseline(
            net,
            opp,
            num_games=args.games,
            search_worlds=args.search_worlds,
            sims_per_world=args.sims_per_world,
            c_puct=args.c_puct,
            exp3_c=args.exp3_c,
            use_det_critic=args.use_det_critic,
            baseline_worlds=args.baseline_worlds,
            baseline_iters=args.baseline_iters,
            seed=pair_seed,
            max_turns=args.max_turns,
            device=args.device,
            amp_bf16=args.amp_bf16,
            compile_model=args.compile,
            encode_opp_ability=not args.legacy_no_opp_ability,
        )
        results.append(res)
        print(json.dumps(res), flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"checkpoint": args.checkpoint, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
