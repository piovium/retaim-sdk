// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Slice 1 hard CPU gate runner for `retaim-poke-adapter`:
//! 1. 10,000-battle random fuzz (0 panics, 0 infinite loops)
//! 2. Zero-hidden-info-leak invariance test (incl. `State::serialize()`) across 220 battles
//! 3. Multi-core `BatchEnv` CPU SPS benchmark (N=256 / N=512)
//! 4. Fair 3-tier paired-mirror baseline arena (swapped teams & RNG seeds)

use std::sync::Arc;
use std::time::Instant;

use retaim_poke_adapter::{
    Baseline, DEFAULT_MAX_TURNS, PokeDeterminizer, PokeEncoder, PokeKernel, PokeSpawner,
    RandbatsData, perturb_hidden_for_test, pick_action,
};
use retaim_sdk_core::{
    BatchEnv, Determinizer, GameKernel, MatchSpawner, SplitMix64, StepBuffers,
    assert_blind_invariance,
};

fn elo_delta(score: f64) -> f64 {
    let s = score.clamp(1e-4, 1.0 - 1e-4);
    -400.0 * ((1.0 / s) - 1.0).log10()
}

fn run_pair_matchup(kernel: &PokeKernel, label: &str, a: Baseline, b: Baseline, pairs: usize) {
    let spawner = PokeSpawner;
    let mut a_pts = 0.0f64;
    let mut w = 0usize;
    let mut l = 0usize;
    let mut d = 0usize;
    let mut total_turns = 0usize;
    let t0 = Instant::now();

    for p in 0..pairs {
        let seed = 0x5EED_0000_0000_u64 ^ (p as u64);
        for swap in [false, true] {
            let mut st = spawner.spawn(kernel, seed, p, 0);
            let mut rng = SplitMix64::mix(seed, if swap { 99 } else { 11 });
            while !kernel.is_terminal(&st) {
                let (p0, p1) = if swap { (b, a) } else { (a, b) };
                let a0 = pick_action(p0, kernel, &st, 0, &mut rng);
                let a1 = pick_action(p1, kernel, &st, 1, &mut rng);
                kernel.step_joint(&mut st, [a0, a1], &mut rng);
            }
            total_turns += st.turn as usize;
            let a_seat = if swap { 1 } else { 0 };
            let tv = kernel.terminal_value(&st, a_seat);
            if tv > 0.5 {
                w += 1;
                a_pts += 1.0;
            } else if tv < -0.5 {
                l += 1;
            } else {
                d += 1;
                a_pts += 0.5;
            }
        }
    }
    let games = (pairs * 2) as f64;
    let score = a_pts / games;
    println!(
        "[arena] {label:44} | W-L-D={w:3}-{l:3}-{d:2} | score={:.3} | Elo={:+6.1} | avg_turns={:.1} | {:.1}s",
        score,
        elo_delta(score),
        total_turns as f64 / games,
        t0.elapsed().as_secs_f64()
    );
}

fn main() {
    let data = Arc::new(RandbatsData::load_default());
    println!(
        "[data] species={} vocab_used={}/2048 remapped_missing_items={}",
        data.species.len(),
        data.vocab_used,
        data.remapped_missing_items
    );
    let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
    let encoder = PokeEncoder::new();
    let spawner = PokeSpawner;
    let det = PokeDeterminizer;

    // Gate 1: 10,000-battle random fuzz
    let t0 = Instant::now();
    let mut turns_sum = 0u64;
    let mut p0_wins = 0u64;
    let mut p1_wins = 0u64;
    let mut draws = 0u64;
    let mut m0 = vec![0.0f32; 15];
    let mut m1 = vec![0.0f32; 15];
    for g in 0..10_000u64 {
        let mut st = spawner.spawn(&kernel, 0xF022_0000_u64 ^ g, 0, g as usize);
        let mut r = SplitMix64::new(0x000A_11CE_0000_u64 ^ g);
        while !kernel.is_terminal(&st) {
            let n0 = kernel.legal_mask_into(&st, 0, &mut m0);
            let n1 = kernel.legal_mask_into(&st, 1, &mut m1);
            let pick = |m: &[f32], cnt: usize, rng: &mut SplitMix64| {
                let mut k = rng.gen_range(cnt);
                for (i, &v) in m.iter().enumerate() {
                    if v > 0.5 {
                        if k == 0 {
                            return i;
                        }
                        k -= 1;
                    }
                }
                14
            };
            let a0 = pick(&m0, n0, &mut r);
            let a1 = pick(&m1, n1, &mut r);
            kernel.step_joint(&mut st, [a0, a1], &mut r.0);
        }
        turns_sum += st.turn as u64;
        let tv = kernel.terminal_value(&st, 0);
        if tv > 0.5 {
            p0_wins += 1;
        } else if tv < -0.5 {
            p1_wins += 1;
        } else {
            draws += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[gate1-fuzz] 10,000 games in {dt:.2}s ({:.0} turns/s single-thread) | avg_turns={:.2} | P0/P1/D={p0_wins}/{p1_wins}/{draws}",
        turns_sum as f64 / dt,
        turns_sum as f64 / 10_000.0
    );

    // Gate 2: Zero-hidden-info-leak test (incl. `State::serialize()`) across 220 battles
    let mut checked = 0usize;
    let mut pa = Vec::new();
    let mut pb = Vec::new();
    for g in 0..220u64 {
        let mut st = spawner.spawn(&kernel, 0xB11D_0000_u64 ^ g, 0, g as usize);
        let mut r = SplitMix64::new(0xC0DE_0000_u64 ^ g);
        let target_turns = 2 + r.gen_range(14);
        for _ in 0..target_turns {
            if kernel.is_terminal(&st) {
                break;
            }
            let a0 = pick_action(Baseline::Random, &kernel, &st, 0, &mut r.0);
            let a1 = pick_action(Baseline::Random, &kernel, &st, 1, &mut r.0);
            kernel.step_joint(&mut st, [a0, a1], &mut r.0);
        }
        for obs in [0u8, 1u8] {
            let sd = 0xBEEF_0000_u64 ^ (g * 2 + obs as u64);
            assert_blind_invariance(
                &kernel,
                &encoder,
                &det,
                &st,
                obs,
                None,
                |k, s, seed| perturb_hidden_for_test(k, s, seed, obs),
                sd,
            );
            let pert = perturb_hidden_for_test(&kernel, &st, sd, obs);
            let (mut ra, mut rb) = (sd, sd);
            det.sample_particles(&kernel, &st, obs, None, 2, &mut ra, &mut pa);
            det.sample_particles(&kernel, &pert, obs, None, 2, &mut rb, &mut pb);
            for (wa, wb) in pa.iter().zip(pb.iter()) {
                assert_eq!(wa.inner.serialize(), wb.inner.serialize());
            }
            checked += 1;
        }
    }
    println!("[gate2-blind] PASS ({checked} mid-battle observer views, serialize-exact, 0 leaks)");

    // Gate 3: Multi-core BatchEnv SPS benchmark
    for n_envs in [256usize, 512] {
        let mut env = BatchEnv::new(
            PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS),
            PokeSpawner,
            PokeEncoder::new(),
            n_envs,
            42,
        );
        let mut buf = StepBuffers::allocate(n_envs, &encoder);
        env.observe_into(&mut buf);
        let mut acts = vec![0usize; n_envs * 2];
        let mut r = SplitMix64::new(77);
        let steps = 200usize;
        let t0 = Instant::now();
        for _ in 0..steps {
            for i in 0..(n_envs * 2) {
                let am = &buf.action_mask[i * 15..(i + 1) * 15];
                let cnt = am.iter().filter(|&&v| v > 0.5).count().max(1);
                let mut k = r.gen_range(cnt);
                acts[i] = am
                    .iter()
                    .position(|&v| {
                        if v > 0.5 {
                            if k == 0 {
                                return true;
                            }
                            k -= 1;
                        }
                        false
                    })
                    .unwrap_or(14);
            }
            env.step_into(&acts, &mut buf);
        }
        let dt = t0.elapsed().as_secs_f64();
        let joint = (n_envs * steps) as f64;
        println!(
            "[gate3-sps] N={n_envs:3} | {:.0} joint-turns/s ({:.0} player-actions/s) | {:.3}s",
            joint / dt,
            (joint * 2.0) / dt,
            dt
        );
    }

    // Gate 4: Fair 3-tier paired-mirror baseline arena (iteration-matched MCTS, seat-symmetric D2)
    run_pair_matchup(
        &kernel,
        "OracleEval1Ply vs Random",
        Baseline::OracleEval1Ply,
        Baseline::Random,
        64,
    );
    run_pair_matchup(
        &kernel,
        "OracleExpectiminimax(d=2) vs OracleEval1Ply",
        Baseline::OracleExpectiminimaxD2,
        Baseline::OracleEval1Ply,
        32,
    );
    run_pair_matchup(
        &kernel,
        "BlindMcts(4x1000) vs BlindEval1Ply(4)",
        Baseline::BlindMcts {
            worlds: 4,
            iters_per_world: 1000,
        },
        Baseline::BlindEval1Ply { worlds: 4 },
        16,
    );
    run_pair_matchup(
        &kernel,
        "OracleMcts(4000) vs BlindMcts(4x1000)",
        Baseline::OracleMcts { iters_total: 4000 },
        Baseline::BlindMcts {
            worlds: 4,
            iters_per_world: 1000,
        },
        16,
    );
}
