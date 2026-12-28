// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Clean-room MIT `poke-engine` (`gen9randombattle`) adapter for `retaim-sdk-core`.

pub mod baselines;
pub mod data;
pub mod determinizer;
pub mod encoder;
pub mod kernel;

pub use baselines::{Baseline, pick_action};
pub use data::{MISSING_POKE_ENGINE_ITEMS, RandbatsData, VOCAB_SIZE};
pub use determinizer::PokeDeterminizer;
pub use encoder::{CORE_TOKENS, CTX_TOKENS, GLOBAL_DIM, PRIV_DIM, PokeEncoder, TOKEN_FEAT_DIM};
pub use kernel::{ACTION_SPACE_SIZE, DEFAULT_MAX_TURNS, PokeKernel, PokeSpawner, PokeState};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use retaim_sdk_core::{GameKernel, MatchSpawner, SplitMix64, assert_blind_invariance};

    use super::*;

    #[test]
    fn randbats_data_covers_species_dense_vocab_and_missing_items() {
        let data = RandbatsData::load_default();
        assert!(data.species.len() >= 500, "species={}", data.species.len());
        assert!(
            data.vocab_used < VOCAB_SIZE,
            "vocab_used={}",
            data.vocab_used
        );
        assert!(
            data.remapped_missing_items > 0,
            "expected missing poke-engine items to be remapped cleanly"
        );
    }

    #[test]
    fn poke_encoder_and_determinizer_are_blind_invariant() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let encoder = PokeEncoder;
        let det = PokeDeterminizer;
        let spawner = PokeSpawner;

        for g in 0..24u64 {
            let mut st = spawner.spawn(&kernel, 0x7777_0000_u64 ^ g, 0, g as usize);
            let mut r = SplitMix64::new(0x8888_0000_u64 ^ g);
            for _ in 0..(2 + r.gen_range(8)) {
                if kernel.is_terminal(&st) {
                    break;
                }
                let a0 = pick_action(Baseline::Random, &kernel, &st, 0, &mut r.0);
                let a1 = pick_action(Baseline::Random, &kernel, &st, 1, &mut r.0);
                kernel.step_joint(&mut st, [a0, a1], &mut r.0);
            }
            for obs in [0u8, 1u8] {
                assert_blind_invariance(
                    &kernel,
                    &encoder,
                    &det,
                    &st,
                    obs,
                    None,
                    |k, s, seed| {
                        let mut rng = SplitMix64::new(seed);
                        let mut out = s.clone();
                        let opp = (1 - obs) as usize;
                        let ev = &out.evidence[opp];
                        let side = if opp == 0 {
                            &mut out.inner.side_one
                        } else {
                            &mut out.inner.side_two
                        };
                        for (slot, pkmn) in side.pokemon.pkmn.iter_mut().enumerate() {
                            if (ev.revealed_party_mask & (1 << slot)) == 0 {
                                let spec = &k.data.species[rng.gen_range(k.data.species.len())];
                                *pkmn = k.data.sample_pokemon(spec, &[], &mut rng);
                            } else if let Some(&sp_i) = k.data.by_name.get(&(pkmn.id as i16)) {
                                let hp_frac = ((pkmn.hp.max(0) as f32)
                                    / (pkmn.maxhp.max(1) as f32))
                                    .clamp(0.0, 1.0);
                                let alive = pkmn.hp > 0;
                                let status = pkmn.status;
                                let tera = pkmn.terastallized;
                                let cur_types = pkmn.types;
                                let req = ev.revealed_move_list(slot);
                                let mut rep =
                                    k.data.sample_pokemon(&k.data.species[sp_i], &req, &mut rng);
                                rep.hp = if alive {
                                    ((rep.maxhp as f32) * hp_frac)
                                        .round()
                                        .clamp(1.0, rep.maxhp as f32)
                                        as i16
                                } else {
                                    0
                                };
                                rep.status = status;
                                rep.terastallized = tera;
                                rep.types = cur_types;
                                if let Some(t) = ev.revealed_tera[slot] {
                                    rep.tera_type = t;
                                }
                                *pkmn = rep;
                            }
                        }
                        out
                    },
                    0x9999_0000_u64 ^ (g * 2 + obs as u64),
                );
            }
        }
    }
}
