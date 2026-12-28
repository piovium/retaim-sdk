// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Clean-room zero-leak Bayesian determinizer for `poke-engine` (`gen9randombattle`).

use std::collections::HashSet;

use poke_engine::state::Pokemon;
use retaim_sdk_core::{Determinizer, SplitMix64};

use crate::kernel::{PokeKernel, PokeState, SideEvidence};

pub struct PokeDeterminizer;

impl Determinizer<PokeKernel> for PokeDeterminizer {
    type Evidence = SideEvidence;

    fn sample_particles(
        &self,
        game: &PokeKernel,
        public_state: &PokeState,
        observer: u8,
        evidence: Option<&Self::Evidence>,
        k: usize,
        rng: &mut u64,
        out: &mut Vec<PokeState>,
    ) {
        out.clear();
        let opp_idx = (1 - observer) as usize;
        let opp_ev = evidence.unwrap_or(&public_state.evidence[opp_idx]);
        let mut r = SplitMix64::new(*rng);

        for _ in 0..k {
            let mut world = public_state.clone();
            let opp_side = if opp_idx == 0 {
                &mut world.inner.side_one
            } else {
                &mut world.inner.side_two
            };

            let mut used_dex = HashSet::with_capacity(6);
            // Collect dex nums of publicly revealed species first (Species Clause).
            for (slot, pkmn) in opp_side.pokemon.pkmn.iter().enumerate() {
                if (opp_ev.revealed_party_mask & (1 << slot)) != 0
                    && let Some(&sp_i) = game.data.by_name.get(&(pkmn.id as i16))
                {
                    used_dex.insert(game.data.species[sp_i].dex_num);
                }
            }

            // Re-sample every hidden detail for all 6 opponent slots strictly from public evidence.
            for slot in 0..6 {
                if (opp_ev.revealed_party_mask & (1 << slot)) != 0 {
                    let cur = &opp_side.pokemon.pkmn[slot];
                    let hp_frac =
                        ((cur.hp.max(0) as f32) / (cur.maxhp.max(1) as f32)).clamp(0.0, 1.0);
                    let alive = cur.hp > 0;
                    let status = cur.status;
                    let terastallized = cur.terastallized;
                    let cur_types = cur.types;
                    let req = opp_ev.revealed_move_list(slot);
                    if let Some(&sp_i) = game.data.by_name.get(&(cur.id as i16)) {
                        let mut sampled =
                            game.data
                                .sample_pokemon(&game.data.species[sp_i], &req, &mut r);
                        sampled.hp = if alive {
                            ((sampled.maxhp as f32) * hp_frac)
                                .round()
                                .clamp(1.0, sampled.maxhp as f32) as i16
                        } else {
                            0
                        };
                        sampled.status = status;
                        sampled.terastallized = terastallized;
                        sampled.types = cur_types;
                        if let Some(t) = opp_ev.revealed_tera[slot] {
                            sampled.tera_type = t;
                        }
                        opp_side.pokemon.pkmn[slot] = sampled;
                    }
                } else {
                    // Unrevealed bench slot: replace completely so ZERO ground-truth info survives.
                    let mut chosen: Option<Pokemon> = None;
                    for _ in 0..32 {
                        let spec = &game.data.species[r.gen_range(game.data.species.len())];
                        if used_dex.insert(spec.dex_num) {
                            chosen = Some(game.data.sample_pokemon(spec, &[], &mut r));
                            break;
                        }
                    }
                    opp_side.pokemon.pkmn[slot] = chosen.unwrap_or_else(|| {
                        let spec = &game.data.species[r.gen_range(game.data.species.len())];
                        game.data.sample_pokemon(spec, &[], &mut r)
                    });
                }
            }
            out.push(world);
        }
        *rng = r.0;
    }
}
