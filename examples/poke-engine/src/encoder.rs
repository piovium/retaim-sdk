// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Zero-leak `Core-22 / Ctx-32` public observer & privileged critic encoder for `poke-engine`.

use poke_engine::choices::{Choices, MOVES};
use poke_engine::state::{Move, Pokemon, PokemonStatus, Side};
use retaim_sdk_core::{GameKernel, ObsLayout, ObserverEncoder};

use crate::data::{RandbatsData, VOCAB_SIZE};
use crate::kernel::{
    ACTION_SPACE_SIZE, MOVE_INDICES, PokeKernel, PokeState, SideEvidence, pkmn_idx_to_usize,
};

pub const GLOBAL_DIM: usize = 48;
pub const CORE_TOKENS: usize = 22;
pub const CTX_TOKENS: usize = 32;
pub const TOKEN_FEAT_DIM: usize = 24;
pub const PRIV_DIM: usize = 64;

pub struct PokeEncoder;

fn write_status(out: &mut [f32], status: PokemonStatus) {
    let idx = match status {
        PokemonStatus::BURN => Some(0),
        PokemonStatus::SLEEP => Some(1),
        PokemonStatus::FREEZE => Some(2),
        PokemonStatus::PARALYZE => Some(3),
        PokemonStatus::POISON => Some(4),
        PokemonStatus::TOXIC => Some(5),
        PokemonStatus::NONE => None,
    };
    if let Some(i) = idx {
        out[i] = 1.0;
    }
}

fn write_pokemon(
    f: &mut [f32],
    side: &Side,
    slot: usize,
    is_revealed: bool,
    opp_ev: Option<&SideEvidence>,
    data: &RandbatsData,
) -> i32 {
    if !is_revealed {
        return 0;
    }
    let p: &Pokemon = &side.pokemon.pkmn[slot];
    let is_active = pkmn_idx_to_usize(side.active_index) == slot;
    let raw_hp_frac = ((p.hp.max(0) as f32) / (p.maxhp.max(1) as f32)).clamp(0.0, 1.0);
    // Opponent HP on Showdown is revealed only as integer percentage (0..100%).
    let hp_frac = if opp_ev.is_some() {
        if p.hp <= 0 {
            0.0
        } else {
            (raw_hp_frac * 100.0).round().max(1.0) / 100.0
        }
    } else {
        raw_hp_frac
    };
    f[0] = 1.0;
    f[1] = if is_active { 1.0 } else { 0.0 };
    f[2] = hp_frac;
    f[3] = if p.hp > 0 { 1.0 } else { 0.0 };
    f[4] = (p.level as f32) / 100.0;
    f[5] = if p.terastallized { 1.0 } else { 0.0 };
    if is_active {
        f[6] = side.attack_boost as f32 / 6.0;
        f[7] = side.defense_boost as f32 / 6.0;
        f[8] = side.special_attack_boost as f32 / 6.0;
        f[9] = side.special_defense_boost as f32 / 6.0;
        f[10] = side.speed_boost as f32 / 6.0;
        f[11] = side.accuracy_boost as f32 / 6.0;
    }
    write_status(&mut f[12..18], p.status);
    f[18] = (p.types.0 as u8 as f32) / 20.0;
    f[19] = (p.types.1 as u8 as f32) / 20.0;
    // Public Tera type: own mons always visible; opponent only once Terastallized/revealed.
    f[20] = match opp_ev {
        None => (p.tera_type as u8 as f32) / 20.0,
        Some(ev) => {
            if let Some(t) = ev.revealed_tera[slot] {
                (t as u8 as f32) / 20.0
            } else if p.terastallized {
                (p.tera_type as u8 as f32) / 20.0
            } else {
                0.0
            }
        }
    };
    data.species_vocab.get(&(p.id as i16)).copied().unwrap_or(0)
}

fn write_move(f: &mut [f32], mv: &Move, data: &RandbatsData) -> i32 {
    if mv.id == Choices::NONE {
        return 0;
    }
    f[0] = 1.0;
    f[1] = (mv.pp.max(0) as f32) / data.max_pp_of(mv.id);
    f[2] = mv.choice.base_power / 150.0;
    f[3] = mv.choice.accuracy / 100.0;
    f[4] = mv.choice.priority as f32 / 5.0;
    f[5 + RandbatsData::move_cat_idx(&mv.choice.category)] = 1.0;
    f[8] = if mv.disabled { 1.0 } else { 0.0 };
    f[9] = (mv.choice.move_type as u8 as f32) / 20.0;
    data.move_vocab.get(&(mv.id as i16)).copied().unwrap_or(0)
}

fn write_revealed_move(f: &mut [f32], ch: Choices, data: &RandbatsData) -> i32 {
    let Some(c) = MOVES.get(&ch) else {
        return 0;
    };
    f[0] = 1.0;
    f[2] = c.base_power / 150.0;
    f[3] = c.accuracy / 100.0;
    f[4] = c.priority as f32 / 5.0;
    f[5 + RandbatsData::move_cat_idx(&c.category)] = 1.0;
    f[9] = (c.move_type as u8 as f32) / 20.0;
    data.move_vocab.get(&(ch as i16)).copied().unwrap_or(0)
}

impl ObserverEncoder<PokeKernel> for PokeEncoder {
    fn layout(&self) -> ObsLayout {
        ObsLayout {
            global_dim: GLOBAL_DIM,
            core_tokens: CORE_TOKENS,
            ctx_tokens: CTX_TOKENS,
            token_feat_dim: TOKEN_FEAT_DIM,
            vocab_size: VOCAB_SIZE,
            priv_dim: PRIV_DIM,
            action_dim: ACTION_SPACE_SIZE,
            belief_dim: 0,
        }
    }

    fn encode_public(
        &self,
        game: &PokeKernel,
        state: &PokeState,
        observer: u8,
        obs_f32: &mut [f32],
        token_ids: &mut [i32],
        action_mask: &mut [f32],
    ) -> usize {
        obs_f32.fill(0.0);
        token_ids.fill(0);
        let (own, opp) = if observer == 0 {
            (&state.inner.side_one, &state.inner.side_two)
        } else {
            (&state.inner.side_two, &state.inner.side_one)
        };
        let opp_ev = &state.evidence[(1 - observer) as usize];

        // Global features [0..48] (strictly public).
        obs_f32[0] = (state.turn as f32) / (state.max_turns.max(1) as f32);
        let w_idx = state.inner.weather.weather_type as usize;
        if w_idx < 8 {
            obs_f32[1 + w_idx] = 1.0;
        }
        obs_f32[9] = state.inner.weather.turns_remaining.max(0) as f32 / 8.0;
        let t_idx = state.inner.terrain.terrain_type as usize;
        if t_idx < 5 {
            obs_f32[10 + t_idx] = 1.0;
        }
        obs_f32[15] = state.inner.terrain.turns_remaining.max(0) as f32 / 8.0;
        obs_f32[16] = if state.inner.trick_room.active {
            1.0
        } else {
            0.0
        };
        obs_f32[17] = state.inner.trick_room.turns_remaining.max(0) as f32 / 5.0;
        obs_f32[18] = own.side_conditions.stealth_rock as f32;
        obs_f32[19] = own.side_conditions.spikes as f32 / 3.0;
        obs_f32[20] = own.side_conditions.toxic_spikes as f32 / 2.0;
        obs_f32[21] = own.side_conditions.sticky_web as f32;
        obs_f32[22] = own.side_conditions.reflect as f32 / 8.0;
        obs_f32[23] = own.side_conditions.light_screen as f32 / 8.0;
        obs_f32[24] = own.side_conditions.aurora_veil as f32 / 8.0;
        obs_f32[25] = own.side_conditions.tailwind as f32 / 4.0;
        obs_f32[26] = opp.side_conditions.stealth_rock as f32;
        obs_f32[27] = opp.side_conditions.spikes as f32 / 3.0;
        obs_f32[28] = opp.side_conditions.toxic_spikes as f32 / 2.0;
        obs_f32[29] = opp.side_conditions.sticky_web as f32;
        obs_f32[30] = opp.side_conditions.reflect as f32 / 8.0;
        obs_f32[31] = opp.side_conditions.light_screen as f32 / 8.0;
        obs_f32[32] = opp.side_conditions.aurora_veil as f32 / 8.0;
        obs_f32[33] = opp.side_conditions.tailwind as f32 / 4.0;
        obs_f32[34] = own.pokemon.pkmn.iter().filter(|p| p.hp > 0).count() as f32 / 6.0;
        obs_f32[35] = opp_ev.revealed_party_mask.count_ones() as f32 / 6.0;
        obs_f32[36] = if own.force_switch { 1.0 } else { 0.0 };
        obs_f32[37] = if opp.force_switch { 1.0 } else { 0.0 };
        obs_f32[38] = if own.pokemon.pkmn.iter().any(|p| p.terastallized) {
            1.0
        } else {
            0.0
        };
        obs_f32[39] = if opp
            .pokemon
            .pkmn
            .iter()
            .enumerate()
            .any(|(i, p)| (opp_ev.revealed_party_mask & (1 << i)) != 0 && p.terastallized)
        {
            1.0
        } else {
            0.0
        };

        let tf = &mut obs_f32[GLOBAL_DIM..];
        fn tok_slice(buf: &mut [f32], slot: usize) -> &mut [f32] {
            &mut buf[slot * TOKEN_FEAT_DIM..(slot + 1) * TOKEN_FEAT_DIM]
        }

        // Core [0..6]: own 6 Pokémon (full public view of own party).
        for (i, tok) in token_ids.iter_mut().enumerate().take(6) {
            *tok = write_pokemon(tok_slice(tf, i), own, i, true, None, &game.data);
        }
        // Core [6..12]: opponent 6 Pokémon (STRICTLY revealed only).
        for i in 0..6 {
            let rev = (opp_ev.revealed_party_mask & (1 << i)) != 0;
            token_ids[6 + i] =
                write_pokemon(tok_slice(tf, 6 + i), opp, i, rev, Some(opp_ev), &game.data);
        }
        // Core [12..16]: own active 4 moves.
        let own_act = own.get_active_immutable();
        for (mi, &m_idx) in MOVE_INDICES.iter().enumerate() {
            token_ids[12 + mi] =
                write_move(tok_slice(tf, 12 + mi), &own_act.moves[&m_idx], &game.data);
        }
        // Core [16..20]: opp active revealed moves only.
        let opp_slot = pkmn_idx_to_usize(opp.active_index);
        for mi in 0..4 {
            if let Some(ch) = opp_ev.revealed_moves[opp_slot][mi] {
                token_ids[16 + mi] = write_revealed_move(tok_slice(tf, 16 + mi), ch, &game.data);
            }
        }
        // Core [20] CLS, [21] REG.
        tok_slice(tf, 20)[0] = 1.0;

        // Ctx [0..20]: own 5 bench mons × 4 moves.
        let own_slot = pkmn_idx_to_usize(own.active_index);
        let mut ctx_i = 0usize;
        for (slot, pkmn) in own.pokemon.pkmn.iter().enumerate() {
            if slot == own_slot {
                continue;
            }
            for &m_idx in &MOVE_INDICES {
                token_ids[CORE_TOKENS + ctx_i] = write_move(
                    tok_slice(tf, CORE_TOKENS + ctx_i),
                    &pkmn.moves[&m_idx],
                    &game.data,
                );
                ctx_i += 1;
            }
        }

        game.legal_mask_into(state, observer, action_mask)
    }

    fn encode_privileged(
        &self,
        _game: &PokeKernel,
        state: &PokeState,
        observer: u8,
        priv_f32: &mut [f32],
    ) {
        priv_f32.fill(0.0);
        let opp = if observer == 0 {
            &state.inner.side_two
        } else {
            &state.inner.side_one
        };
        for (i, p) in opp.pokemon.pkmn.iter().enumerate() {
            let base = i * 8;
            priv_f32[base] = (p.hp.max(0) as f32) / (p.maxhp.max(1) as f32);
            priv_f32[base + 1] = if p.hp > 0 { 1.0 } else { 0.0 };
            priv_f32[base + 2] = p.level as f32 / 100.0;
            priv_f32[base + 3] = if p.terastallized { 1.0 } else { 0.0 };
            priv_f32[base + 4] = p.speed as f32 / 400.0;
            priv_f32[base + 5] = p.attack as f32 / 400.0;
            priv_f32[base + 6] = p.special_attack as f32 / 400.0;
            priv_f32[base + 7] = p.status as u8 as f32 / 6.0;
        }
    }
}
