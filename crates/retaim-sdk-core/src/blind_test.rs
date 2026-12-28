// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Generic zero-hidden-information-leak property test harness.

use crate::traits::{Determinizer, GameKernel, ObserverEncoder};

/// Asserts that perturbing hidden opponent state leaves:
/// 1. Public `obs_f32` bit-identical
/// 2. Public `token_ids` bit-identical
/// 3. Public `action_mask` bit-identical
/// 4. Optional `public_infoset_hash` identical
/// 5. Sampled `Determinizer` particles bit-identical across public obs, token IDs,
///    `action_mask`, and (when `priv_dim > 0`) `encode_privileged`.
#[allow(clippy::too_many_arguments)]
pub fn assert_blind_invariance<G, E, D, F>(
    game: &G,
    encoder: &E,
    determinizer: &D,
    original: &G::State,
    observer: u8,
    evidence: Option<&D::Evidence>,
    perturb_hidden: F,
    seed: u64,
) where
    G: GameKernel,
    E: ObserverEncoder<G>,
    D: Determinizer<G>,
    F: Fn(&G, &G::State, u64) -> G::State,
{
    let layout = encoder.layout();
    let perturbed = perturb_hidden(game, original, seed);

    let mut obs_a = vec![0.0f32; layout.obs_f32_dim()];
    let mut tok_a = vec![0i32; layout.num_tokens()];
    let mut mask_a = vec![0.0f32; layout.action_dim];
    let n_a = encoder.encode_public(
        game,
        original,
        observer,
        &mut obs_a,
        &mut tok_a,
        &mut mask_a,
    );

    let mut obs_b = vec![0.0f32; layout.obs_f32_dim()];
    let mut tok_b = vec![0i32; layout.num_tokens()];
    let mut mask_b = vec![0.0f32; layout.action_dim];
    let n_b = encoder.encode_public(
        game,
        &perturbed,
        observer,
        &mut obs_b,
        &mut tok_b,
        &mut mask_b,
    );

    assert_eq!(n_a, n_b, "legal action count leaked hidden state");
    for (idx, (a, b)) in obs_a.iter().zip(obs_b.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "obs_f32[{idx}] leaked hidden state: {a} vs {b}"
        );
    }
    assert_eq!(tok_a, tok_b, "token_ids leaked hidden state");
    for (idx, (a, b)) in mask_a.iter().zip(mask_b.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "action_mask[{idx}] leaked hidden state: {a} vs {b}"
        );
    }
    assert_eq!(
        game.public_infoset_hash(original, observer),
        game.public_infoset_hash(&perturbed, observer),
        "public_infoset_hash leaked hidden state"
    );

    let mut r_a = seed;
    let mut r_b = seed;
    let mut parts_a = Vec::new();
    let mut parts_b = Vec::new();
    determinizer.sample_particles(
        game,
        original,
        observer,
        evidence,
        4,
        &mut r_a,
        &mut parts_a,
    );
    determinizer.sample_particles(
        game,
        &perturbed,
        observer,
        evidence,
        4,
        &mut r_b,
        &mut parts_b,
    );
    assert_eq!(
        parts_a.len(),
        parts_b.len(),
        "particle count leaked hidden state"
    );

    let opp = if game.num_players() > 1 {
        1 - observer
    } else {
        observer
    };
    let mut po_a = vec![0.0f32; layout.obs_f32_dim()];
    let mut pt_a = vec![0i32; layout.num_tokens()];
    let mut pm_a = vec![0.0f32; layout.action_dim];
    let mut po_b = vec![0.0f32; layout.obs_f32_dim()];
    let mut pt_b = vec![0i32; layout.num_tokens()];
    let mut pm_b = vec![0.0f32; layout.action_dim];
    let mut pv_a = vec![0.0f32; layout.priv_dim];
    let mut pv_b = vec![0.0f32; layout.priv_dim];
    for (w, (pa, pb)) in parts_a.iter().zip(parts_b.iter()).enumerate() {
        encoder.encode_public(game, pa, opp, &mut po_a, &mut pt_a, &mut pm_a);
        encoder.encode_public(game, pb, opp, &mut po_b, &mut pt_b, &mut pm_b);
        assert_eq!(
            pt_a, pt_b,
            "determinizer particle {w} token_ids leaked ground truth"
        );
        for (idx, (a, b)) in po_a.iter().zip(po_b.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "determinizer particle {w} obs[{idx}] leaked ground truth: {a} vs {b}"
            );
        }
        for (idx, (a, b)) in pm_a.iter().zip(pm_b.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "determinizer particle {w} action_mask[{idx}] leaked ground truth: {a} vs {b}"
            );
        }
        if layout.priv_dim > 0 {
            encoder.encode_privileged(game, pa, observer, &mut pv_a);
            encoder.encode_privileged(game, pb, observer, &mut pv_b);
            for (idx, (a, b)) in pv_a.iter().zip(pv_b.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "determinizer particle {w} priv_f32[{idx}] leaked ground truth: {a} vs {b}"
                );
            }
        }
    }
}
