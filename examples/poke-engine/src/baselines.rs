// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Baseline players for fair 3-tier `poke-engine` benchmarking:
//! - `Random`
//! - `BlindEval1Ply` / `OracleEval1Ply` (terminal-safe `battle_is_over` scoring)
//! - `OracleExpectiminimaxD2` (properly swaps `side_one`/`side_two` for `seat == 1`)
//! - `BlindMcts` (iteration-matched, normalized per-world visit pooling over `PokeDeterminizer`)
//! - `OracleMcts` (perfect-information ceiling, iteration-matched)

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use poke_engine::engine::evaluate::evaluate;
use poke_engine::engine::generate_instructions::generate_instructions_from_move_pair;
use poke_engine::mcts::perform_mcts;
use poke_engine::search::{expectiminimax_search, pick_safest};
use poke_engine::state::State;
use retaim_sdk_core::{Determinizer, SplitMix64};

use crate::determinizer::PokeDeterminizer;
use crate::kernel::{PokeKernel, PokeState, choice_to_slot};

#[derive(Clone, Copy, Debug)]
pub enum Baseline {
    Random,
    BlindEval1Ply { worlds: usize },
    OracleEval1Ply,
    OracleExpectiminimaxD2,
    BlindMcts { worlds: usize, iters_per_world: u32 },
    OracleMcts { iters_total: u32 },
}

#[inline]
fn eval_leaf(state: &State, seat: u8) -> f32 {
    let over = state.battle_is_over();
    if over != 0.0 {
        let sign = if seat == 0 { over } else { -over };
        return sign * 10_000.0;
    }
    let sc = evaluate(state);
    if seat == 0 { sc } else { -sc }
}

fn score_1ply_on_state(inner: &State, seat: u8, out: &mut HashMap<usize, f64>) {
    let (o1, o2) = inner.get_all_options();
    let own_opts = if seat == 0 { &o1 } else { &o2 };
    let opp_opts = if seat == 0 { &o2 } else { &o1 };
    let mut tmp = inner.clone();
    for &om in own_opts {
        let mut worst = f32::INFINITY;
        for &pm in opp_opts {
            let (m1, m2) = if seat == 0 { (om, pm) } else { (pm, om) };
            let br = generate_instructions_from_move_pair(&mut tmp, &m1, &m2, false);
            let mut exp = 0.0f32;
            for b in &br {
                tmp.apply_instructions(&b.instruction_list);
                let sc = eval_leaf(&tmp, seat);
                tmp.reverse_instructions(&b.instruction_list);
                exp += sc * (b.percentage / 100.0);
            }
            if exp < worst {
                worst = exp;
            }
        }
        *out.entry(choice_to_slot(om)).or_insert(0.0) += worst as f64;
    }
}

pub fn pick_action(
    policy: Baseline,
    kernel: &PokeKernel,
    state: &PokeState,
    seat: u8,
    rng: &mut u64,
) -> usize {
    let (o1, o2) = state.inner.get_all_options();
    let own_opts = if seat == 0 { &o1 } else { &o2 };
    if own_opts.len() <= 1 {
        return own_opts.first().copied().map(choice_to_slot).unwrap_or(14);
    }

    match policy {
        Baseline::Random => {
            let mut r = SplitMix64::new(*rng);
            let idx = r.gen_range(own_opts.len());
            *rng = r.0;
            choice_to_slot(own_opts[idx])
        }
        Baseline::BlindEval1Ply { worlds } => {
            let det = PokeDeterminizer;
            let mut parts = Vec::with_capacity(worlds);
            det.sample_particles(kernel, state, seat, None, worlds, rng, &mut parts);
            let mut sums: HashMap<usize, f64> = HashMap::new();
            let mut counts: HashMap<usize, u32> = HashMap::new();
            let mut per_world: HashMap<usize, f64> = HashMap::new();
            for w in &parts {
                per_world.clear();
                score_1ply_on_state(&w.inner, seat, &mut per_world);
                for (slot, sc) in per_world.drain() {
                    *sums.entry(slot).or_insert(0.0) += sc;
                    *counts.entry(slot).or_insert(0) += 1;
                }
            }
            own_opts
                .iter()
                .map(|&m| choice_to_slot(m))
                .max_by(|a, b| {
                    let mean_a = counts
                        .get(a)
                        .map(|&c| sums.get(a).copied().unwrap_or(0.0) / (c.max(1) as f64))
                        .unwrap_or(f64::NEG_INFINITY);
                    let mean_b = counts
                        .get(b)
                        .map(|&c| sums.get(b).copied().unwrap_or(0.0) / (c.max(1) as f64))
                        .unwrap_or(f64::NEG_INFINITY);
                    mean_a.total_cmp(&mean_b)
                })
                .unwrap_or(14)
        }
        Baseline::OracleEval1Ply => {
            let mut scores: HashMap<usize, f64> = HashMap::new();
            score_1ply_on_state(&state.inner, seat, &mut scores);
            own_opts
                .iter()
                .map(|&m| choice_to_slot(m))
                .max_by(|a, b| {
                    scores
                        .get(a)
                        .copied()
                        .unwrap_or(f64::NEG_INFINITY)
                        .total_cmp(&scores.get(b).copied().unwrap_or(f64::NEG_INFINITY))
                })
                .unwrap_or(14)
        }
        Baseline::OracleExpectiminimaxD2 => {
            let mut tmp = state.inner.clone();
            let mtx = Arc::new(Mutex::new(true));
            let (s1, s2) = if seat == 0 {
                (o1, o2)
            } else {
                // `expectiminimax_search` always evaluates and maximizes `side_one`.
                std::mem::swap(&mut tmp.side_one, &mut tmp.side_two);
                (o2, o1)
            };
            let n1 = s1.len();
            let n2 = s2.len();
            let scores = expectiminimax_search(&mut tmp, 2, s1.clone(), s2, true, &mtx);
            let (best_i, _) = pick_safest(&scores, n1, n2);
            choice_to_slot(s1[best_i.min(n1 - 1)])
        }
        Baseline::BlindMcts {
            worlds,
            iters_per_world,
        } => {
            let det = PokeDeterminizer;
            let mut parts = Vec::with_capacity(worlds);
            det.sample_particles(kernel, state, seat, None, worlds, rng, &mut parts);
            let mut norm_visits: HashMap<usize, f64> = HashMap::new();
            for mut w in parts {
                let (wo1, wo2) = w.inner.get_all_options();
                let res = perform_mcts(
                    &mut w.inner,
                    wo1,
                    wo2,
                    Duration::ZERO,
                    iters_per_world.max(1000),
                );
                let denom = res.iteration_count.max(1) as f64;
                let side_res = if seat == 0 { &res.s1 } else { &res.s2 };
                for entry in side_res {
                    let slot = choice_to_slot(entry.move_choice);
                    *norm_visits.entry(slot).or_insert(0.0) += (entry.visits as f64) / denom;
                }
            }
            own_opts
                .iter()
                .map(|&m| choice_to_slot(m))
                .max_by(|a, b| {
                    norm_visits
                        .get(a)
                        .copied()
                        .unwrap_or(0.0)
                        .total_cmp(&norm_visits.get(b).copied().unwrap_or(0.0))
                })
                .unwrap_or(14)
        }
        Baseline::OracleMcts { iters_total } => {
            let mut tmp = state.inner.clone();
            let res = perform_mcts(&mut tmp, o1, o2, Duration::ZERO, iters_total.max(1000));
            let side_res = if seat == 0 { &res.s1 } else { &res.s2 };
            side_res
                .iter()
                .max_by_key(|e| e.visits)
                .map(|e| choice_to_slot(e.move_choice))
                .unwrap_or(14)
        }
    }
}
