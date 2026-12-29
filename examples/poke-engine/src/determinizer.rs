// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Clean-room zero-leak Bayesian determinizer for `poke-engine` (`gen9randombattle`).

use std::collections::HashSet;

use poke_engine::choices::Choices;
use poke_engine::state::{LastUsedMove, Pokemon};
use retaim_sdk_core::{Determinizer, SplitMix64};

use crate::data::{base_randbat_species, forme_has_distinct_base_stats};
use crate::kernel::{
    MOVE_INDICES, PokeKernel, PokeState, PublicLastAction, SideEvidence, pkmn_idx_to_usize,
};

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
            world.inner.use_last_used_move = true;
            world.inner.use_damage_dealt = true;

            let opp_side = if opp_idx == 0 {
                &mut world.inner.side_one
            } else {
                &mut world.inner.side_two
            };

            let mut used_dex = HashSet::with_capacity(6);
            for (slot, pkmn) in opp_side.pokemon.pkmn.iter().enumerate() {
                let base_id = base_randbat_species(pkmn.id);
                if (opp_ev.revealed_party_mask & (1 << slot)) != 0
                    && let Some(&sp_i) = game.data.by_name.get(&(base_id as i16))
                {
                    used_dex.insert(game.data.species[sp_i].dex_num);
                }
            }

            // Re-sample every hidden detail for all 6 opponent slots strictly from public evidence.
            for slot in 0..6 {
                if (opp_ev.revealed_party_mask & (1 << slot)) != 0 {
                    let cur = &opp_side.pokemon.pkmn[slot];
                    let alive = cur.hp > 0;
                    // Quantize HP identically to Showdown's public integer percentage (1..=100%).
                    let hp_frac = if !alive {
                        0.0
                    } else {
                        (((cur.hp.max(0) as f32) / (cur.maxhp.max(1) as f32)).clamp(0.0, 1.0)
                            * 100.0)
                            .round()
                            .clamp(1.0, 100.0)
                            / 100.0
                    };
                    let cur_id = cur.id;
                    let base_id = base_randbat_species(cur_id);
                    let status = cur.status;
                    let sleep_turns = cur.sleep_turns;
                    let rest_turns = cur.rest_turns;
                    let terastallized = cur.terastallized;
                    let cur_types = cur.types;
                    let req = opp_ev.revealed_move_list(slot);
                    let sp_i = game
                        .data
                        .by_name
                        .get(&(base_id as i16))
                        .copied()
                        .unwrap_or_else(|| r.gen_range(game.data.species.len()));
                    let mut sampled = game.data.sample_pokemon_with_evidence(
                        &game.data.species[sp_i],
                        &req,
                        opp_ev.revealed_tera[slot],
                        opp_ev.revealed_ability[slot],
                        opp_ev.revealed_original_item[slot],
                        &mut r,
                    );
                    sampled.id = cur_id;
                    if forme_has_distinct_base_stats(cur_id) {
                        let (_, atk, def, spa, spd, spe) =
                            sampled.calculate_stats_from_base_stats();
                        sampled.attack = atk;
                        sampled.defense = def;
                        sampled.special_attack = spa;
                        sampled.special_defense = spd;
                        sampled.speed = spe;
                    }
                    sampled.hp = if alive {
                        ((sampled.maxhp as f32) * hp_frac)
                            .round()
                            .clamp(1.0, sampled.maxhp as f32) as i16
                    } else {
                        0
                    };
                    sampled.status = status;
                    sampled.sleep_turns = sleep_turns;
                    sampled.rest_turns = rest_turns;
                    sampled.terastallized = terastallized;
                    sampled.types = cur_types;
                    if let Some(t) = opp_ev.revealed_tera[slot] {
                        sampled.tera_type = t;
                    }
                    if let Some(ab) = opp_ev.revealed_ability[slot] {
                        sampled.ability = ab;
                        sampled.base_ability = ab;
                    }
                    if let Some(it) = opp_ev.revealed_item[slot] {
                        sampled.item = it;
                    }
                    opp_side.pokemon.pkmn[slot] = sampled;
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

            // Sanitize hidden volatile durations (`confusion` 2..=5, `lockedmove` 2..=3).
            if opp_side.volatile_status_durations.confusion > 0 {
                opp_side.volatile_status_durations.confusion = (1 + r.gen_range(4)) as i8;
            }
            if opp_side.volatile_status_durations.lockedmove > 0 {
                opp_side.volatile_status_durations.lockedmove = (1 + r.gen_range(2)) as i8;
            }

            // Sanitize slower opponent's hidden queued move when observer is mid-pivot force-switch.
            let act_slot = pkmn_idx_to_usize(opp_side.active_index);
            let act_pkmn = &opp_side.pokemon.pkmn[act_slot];
            if opp_side.switch_out_move_second_saved_move != Choices::NONE {
                let legal: Vec<Choices> = MOVE_INDICES
                    .iter()
                    .map(|mi| act_pkmn.moves[mi].id)
                    .filter(|&c| c != Choices::NONE)
                    .collect();
                opp_side.switch_out_move_second_saved_move = if legal.is_empty() {
                    Choices::NONE
                } else {
                    legal[r.gen_range(legal.len())]
                };
            }

            // Rebuild `last_used_move` strictly from public history mapped to resampled move slots.
            opp_side.last_used_move = match opp_ev.last_public_action {
                PublicLastAction::None => LastUsedMove::None,
                PublicLastAction::Switch(pi) => LastUsedMove::Switch(pi),
                PublicLastAction::Move(ch) => MOVE_INDICES
                    .iter()
                    .find(|mi| act_pkmn.moves[*mi].id == ch)
                    .copied()
                    .map(LastUsedMove::Move)
                    .unwrap_or(LastUsedMove::None),
            };

            out.push(world);
        }
        *rng = r.0;
    }
}
