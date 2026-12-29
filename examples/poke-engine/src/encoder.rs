// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Zero-leak `Core-22 / Ctx-48` public observer & privileged critic encoder for `poke-engine`.

use poke_engine::choices::{Choices, MOVES, MoveCategory};
use poke_engine::engine::damage_calc::type_effectiveness_modifier;
use poke_engine::engine::items::Items;
use poke_engine::engine::state::PokemonVolatileStatus;
use poke_engine::state::{Move, Pokemon, PokemonNature, PokemonStatus, PokemonType, Side};
use retaim_sdk_core::{GameKernel, ObsLayout, ObserverEncoder};

use crate::data::{RandbatsData, VOCAB_SIZE, base_randbat_species, forme_has_distinct_base_stats};
use crate::kernel::{
    ACTION_SPACE_SIZE, MOVE_INDICES, PokeKernel, PokeState, SideEvidence, pkmn_idx_to_usize,
};

pub const GLOBAL_DIM: usize = 64;
pub const CORE_TOKENS: usize = 22;
pub const CTX_TOKENS: usize = 48;
pub const TOKEN_FEAT_DIM: usize = 48;
pub const PRIV_DIM: usize = 96;

const VOLATILE_FLAGS: [PokemonVolatileStatus; 8] = [
    PokemonVolatileStatus::SUBSTITUTE,
    PokemonVolatileStatus::LEECHSEED,
    PokemonVolatileStatus::CONFUSION,
    PokemonVolatileStatus::TAUNT,
    PokemonVolatileStatus::ENCORE,
    PokemonVolatileStatus::PROTECT,
    PokemonVolatileStatus::LOCKEDMOVE,
    PokemonVolatileStatus::YAWN,
];

#[inline]
fn type_to_idx(t: PokemonType) -> Option<usize> {
    match t {
        PokemonType::NORMAL => Some(0),
        PokemonType::FIRE => Some(1),
        PokemonType::WATER => Some(2),
        PokemonType::ELECTRIC => Some(3),
        PokemonType::GRASS => Some(4),
        PokemonType::ICE => Some(5),
        PokemonType::FIGHTING => Some(6),
        PokemonType::POISON => Some(7),
        PokemonType::GROUND => Some(8),
        PokemonType::FLYING => Some(9),
        PokemonType::PSYCHIC => Some(10),
        PokemonType::BUG => Some(11),
        PokemonType::ROCK => Some(12),
        PokemonType::GHOST => Some(13),
        PokemonType::DRAGON => Some(14),
        PokemonType::DARK => Some(15),
        PokemonType::STEEL => Some(16),
        PokemonType::FAIRY => Some(17),
        PokemonType::STELLAR | PokemonType::TYPELESS => None,
    }
}

#[inline]
fn boost_mult(stage: i8) -> f32 {
    let s = stage.clamp(-6, 6) as f32;
    if s >= 0.0 {
        (2.0 + s) / 2.0
    } else {
        2.0 / (2.0 - s)
    }
}

#[inline]
fn public_hp_frac(p: &Pokemon, is_opp: bool) -> f32 {
    let raw = ((p.hp.max(0) as f32) / (p.maxhp.max(1) as f32)).clamp(0.0, 1.0);
    if is_opp {
        if p.hp <= 0 {
            0.0
        } else {
            (raw * 100.0).round().max(1.0) / 100.0
        }
    } else {
        raw
    }
}

#[inline]
fn public_def_types(p: &Pokemon) -> (PokemonType, PokemonType) {
    if p.terastallized {
        (p.tera_type, PokemonType::TYPELESS)
    } else {
        p.types
    }
}

#[inline]
fn type_eff(attacking: PokemonType, defender: &Pokemon) -> f32 {
    type_effectiveness_modifier(&attacking, defender)
}

#[inline]
fn type_eff_vs_types(attacking: PokemonType, def_types: (PokemonType, PokemonType)) -> f32 {
    let tmp = Pokemon {
        types: def_types,
        terastallized: false,
        ..Default::default()
    };
    type_effectiveness_modifier(&attacking, &tmp)
}

#[inline]
fn calc_hp_pub(base: i16, iv: u8, ev: u8, level: i8) -> f32 {
    if base == 1 {
        return 1.0;
    }
    let l = level as i32;
    (((2 * base as i32 + iv as i32 + ev as i32 / 4) * l) / 100 + l + 10) as f32
}

#[inline]
fn calc_stat_pub(base: i16, iv: u8, ev: u8, level: i8) -> f32 {
    let l = level as i32;
    (((2 * base as i32 + iv as i32 + ev as i32 / 4) * l) / 100 + 5) as f32
}

/// Strictly public estimated stats from species base stats (`EV=84, IV=31`) at public `level`.
/// Never touches hidden opponent `maxhp`, `attack`, `defense`, `special_attack`, `special_defense`, or `speed`.
fn pub_est_stats(p: &Pokemon, data: &RandbatsData) -> [f32; 6] {
    let base_id = base_randbat_species(p.id);
    let Some(&sp_i) = data.by_name.get(&(base_id as i16)) else {
        return [0.0; 6];
    };
    let (bh, ba, bd, bsa, bsd, bsp) = data.species[sp_i].base_stats;
    let hp_est = calc_hp_pub(bh, 31, 84, p.level) / 500.0;
    if forme_has_distinct_base_stats(p.id) {
        let tmp = Pokemon {
            id: p.id,
            level: p.level,
            evs: (84, 84, 84, 84, 84, 84),
            nature: PokemonNature::SERIOUS,
            ..Default::default()
        };
        let (_, atk, def, spa, spd, spe) = tmp.calculate_stats_from_base_stats();
        return [
            hp_est,
            atk as f32 / 400.0,
            def as f32 / 400.0,
            spa as f32 / 400.0,
            spd as f32 / 400.0,
            spe as f32 / 400.0,
        ];
    }
    [
        hp_est,
        calc_stat_pub(ba, 31, 84, p.level) / 400.0,
        calc_stat_pub(bd, 31, 84, p.level) / 400.0,
        calc_stat_pub(bsa, 31, 84, p.level) / 400.0,
        calc_stat_pub(bsd, 31, 84, p.level) / 400.0,
        calc_stat_pub(bsp, 31, 84, p.level) / 400.0,
    ]
}

fn max_type_pair_eff(atk_types: (PokemonType, PokemonType), defender: &Pokemon) -> f32 {
    let mut best = 0.0f32;
    for t in [atk_types.0, atk_types.1] {
        if type_to_idx(t).is_some() {
            best = best.max(type_eff(t, defender));
        }
    }
    best
}

fn max_type_pair_eff_vs_types(
    atk_types: (PokemonType, PokemonType),
    def_types: (PokemonType, PokemonType),
) -> f32 {
    let mut best = 0.0f32;
    for t in [atk_types.0, atk_types.1] {
        if type_to_idx(t).is_some() {
            best = best.max(type_eff_vs_types(t, def_types));
        }
    }
    best
}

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

#[allow(clippy::too_many_arguments)]
fn write_pokemon(
    f: &mut [f32],
    side: &Side,
    slot: usize,
    is_revealed: bool,
    opp_ev: Option<&SideEvidence>,
    other_active: &Pokemon,
    own_used_tera: bool,
    encode_opp_ability: bool,
    data: &RandbatsData,
) -> i32 {
    if !is_revealed {
        return 0;
    }
    let p: &Pokemon = &side.pokemon.pkmn[slot];
    let is_active = pkmn_idx_to_usize(side.active_index) == slot;
    let is_opp = opp_ev.is_some();
    let hp_frac = public_hp_frac(p, is_opp);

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

    // [18..36]: 18-dim multi-hot public defensive types.
    let def_types = public_def_types(p);
    if let Some(ti) = type_to_idx(def_types.0) {
        f[18 + ti] = 1.0;
    }
    if let Some(ti) = type_to_idx(def_types.1) {
        f[18 + ti] = 1.0;
    }

    // [36..42]: own exact stats or opp species-estimated public stats (zero hidden EV/IV leak).
    let stats = if is_opp {
        pub_est_stats(p, data)
    } else {
        [
            p.maxhp as f32 / 500.0,
            p.attack as f32 / 400.0,
            p.defense as f32 / 400.0,
            p.special_attack as f32 / 400.0,
            p.special_defense as f32 / 400.0,
            p.speed as f32 / 400.0,
        ]
    };
    f[36..42].copy_from_slice(&stats);

    let other_def_types = public_def_types(other_active);
    match opp_ev {
        None => {
            f[42] = if p.item != Items::NONE { 1.0 } else { 0.0 };
            let mut best_atk_eff = 0.0f32;
            for &mi in &MOVE_INDICES {
                let mv = &p.moves[&mi];
                if mv.id != Choices::NONE && mv.choice.category != MoveCategory::Status {
                    best_atk_eff = best_atk_eff.max(type_eff(mv.choice.move_type, other_active));
                }
            }
            f[43] = best_atk_eff.clamp(0.0, 4.0) / 4.0;
            f[44] = max_type_pair_eff(other_def_types, p).clamp(0.0, 4.0) / 4.0;
            f[45] =
                max_type_pair_eff_vs_types(other_def_types, (p.tera_type, PokemonType::TYPELESS))
                    .clamp(0.0, 4.0)
                    / 4.0;
            f[46] = if !own_used_tera && is_active {
                1.0
            } else {
                0.0
            };
        }
        Some(ev) => {
            f[42] = 0.0;
            f[43] = max_type_pair_eff(other_def_types, p).clamp(0.0, 4.0) / 4.0;
            f[44] = max_type_pair_eff(def_types, other_active).clamp(0.0, 4.0) / 4.0;
            f[45] = if ev.revealed_tera[slot].is_some() || p.terastallized {
                1.0
            } else {
                0.0
            };
            f[46] = if encode_opp_ability && ev.revealed_ability[slot].is_some() {
                1.0
            } else {
                0.0
            };
        }
    }
    f[47] = slot as f32 / 5.0;

    data.species_vocab.get(&(p.id as i16)).copied().unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn write_move_common(
    f: &mut [f32],
    mv_id: Choices,
    pp_frac: f32,
    base_power: f32,
    accuracy: f32,
    priority: i8,
    category: &MoveCategory,
    move_type: PokemonType,
    disabled: bool,
    has_heal: bool,
    has_protect: bool,
    has_pivot: bool,
    has_boost: bool,
    has_status: bool,
    has_side_cond: bool,
    drain_recoil: f32,
    user: &Pokemon,
    user_revealed_tera: Option<PokemonType>,
    target_active: &Pokemon,
    owner_slot: usize,
    data: &RandbatsData,
) -> i32 {
    if mv_id == Choices::NONE {
        return 0;
    }
    let user_types = public_def_types(user);
    let is_stab = move_type != PokemonType::TYPELESS
        && (move_type == user_types.0 || move_type == user_types.1);
    let is_tera_stab = match user_revealed_tera {
        Some(t) => move_type != PokemonType::TYPELESS && move_type == t,
        None => false,
    };
    let is_attacking = !matches!(category, MoveCategory::Status | MoveCategory::Switch);
    let eff = if is_attacking {
        type_eff(move_type, target_active).clamp(0.0, 4.0)
    } else {
        0.0
    };
    let stab_mult = if is_stab { 1.5 } else { 1.0 };

    f[0] = 1.0;
    f[1] = pp_frac;
    f[2] = base_power / 150.0;
    f[3] = accuracy / 100.0;
    f[4] = priority as f32 / 5.0;
    f[5 + RandbatsData::move_cat_idx(category)] = 1.0;
    f[8] = if disabled { 1.0 } else { 0.0 };
    f[9] = if is_stab { 1.0 } else { 0.0 };
    f[10] = if is_tera_stab { 1.0 } else { 0.0 };
    f[11] = eff / 4.0;
    f[12] = if is_attacking && eff == 0.0 { 1.0 } else { 0.0 };
    f[13] = if is_attacking && eff >= 2.0 { 1.0 } else { 0.0 };
    f[14] = if is_attacking && eff > 0.0 && eff < 1.0 {
        1.0
    } else {
        0.0
    };
    f[15] = if is_attacking {
        ((base_power / 150.0) * stab_mult * eff).clamp(0.0, 4.0) / 4.0
    } else {
        0.0
    };
    f[16] = if has_heal { 1.0 } else { 0.0 };
    f[17] = if has_protect { 1.0 } else { 0.0 };
    f[18] = if has_pivot { 1.0 } else { 0.0 };
    f[19] = if has_boost { 1.0 } else { 0.0 };
    f[20] = if has_status { 1.0 } else { 0.0 };
    f[21] = if has_side_cond { 1.0 } else { 0.0 };
    f[22] = drain_recoil;
    f[23] = owner_slot as f32 / 5.0;
    if let Some(ti) = type_to_idx(move_type) {
        f[24 + ti] = 1.0;
    }
    if owner_slot < 6 {
        f[42 + owner_slot] = 1.0;
    }
    data.move_vocab.get(&(mv_id as i16)).copied().unwrap_or(0)
}

fn write_move(
    f: &mut [f32],
    mv: &Move,
    user: &Pokemon,
    target_active: &Pokemon,
    owner_slot: usize,
    data: &RandbatsData,
) -> i32 {
    if mv.id == Choices::NONE {
        return 0;
    }
    let c = &mv.choice;
    let drain_recoil = if c.drain.is_some() {
        1.0
    } else if c.recoil.is_some() {
        -1.0
    } else {
        0.0
    };
    write_move_common(
        f,
        mv.id,
        (mv.pp.max(0) as f32) / data.max_pp_of(mv.id),
        c.base_power,
        c.accuracy,
        c.priority,
        &c.category,
        c.move_type,
        mv.disabled,
        c.flags.heal || c.heal.is_some(),
        c.flags.protect,
        c.flags.pivot,
        c.boost.is_some(),
        c.status.is_some(),
        c.side_condition.is_some(),
        drain_recoil,
        user,
        Some(user.tera_type),
        target_active,
        owner_slot,
        data,
    )
}

fn write_revealed_move(
    f: &mut [f32],
    ch: Choices,
    user: &Pokemon,
    user_revealed_tera: Option<PokemonType>,
    target_active: &Pokemon,
    owner_slot: usize,
    data: &RandbatsData,
) -> i32 {
    let Some(c) = MOVES.get(&ch) else {
        return 0;
    };
    let drain_recoil = if c.drain.is_some() {
        1.0
    } else if c.recoil.is_some() {
        -1.0
    } else {
        0.0
    };
    let pub_tera = if user.terastallized {
        Some(user.tera_type)
    } else {
        user_revealed_tera
    };
    write_move_common(
        f,
        ch,
        1.0,
        c.base_power,
        c.accuracy,
        c.priority,
        &c.category,
        c.move_type,
        false,
        c.flags.heal || c.heal.is_some(),
        c.flags.protect,
        c.flags.pivot,
        c.boost.is_some(),
        c.status.is_some(),
        c.side_condition.is_some(),
        drain_recoil,
        user,
        pub_tera,
        target_active,
        owner_slot,
        data,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_meta_token(
    f: &mut [f32],
    is_active: bool,
    alive: bool,
    is_ability: bool,
    is_item: bool,
    side_sign: f32,
    slot: usize,
    vocab_id: i32,
) -> i32 {
    if vocab_id <= 0 {
        return 0;
    }
    f[0] = 1.0;
    f[1] = if is_active { 1.0 } else { 0.0 };
    f[2] = if alive { 1.0 } else { 0.0 };
    f[3] = if is_ability { 1.0 } else { 0.0 };
    f[4] = if is_item { 1.0 } else { 0.0 };
    f[5] = side_sign;
    f[23] = slot as f32 / 5.0;
    if slot < 6 {
        f[42 + slot] = 1.0;
    }
    vocab_id
}

#[derive(Clone, Copy, Debug)]
pub struct PokeEncoder {
    /// When `false`, masks opponent revealed abilities in `Core [6..12] f[46]` and `Ctx [32..38]`
    /// to prevent OOD shift on legacy checkpoints trained without rich ability-trigger tracking.
    pub encode_opp_ability: bool,
}

impl Default for PokeEncoder {
    fn default() -> Self {
        Self {
            encode_opp_ability: true,
        }
    }
}

impl PokeEncoder {
    pub const fn new() -> Self {
        Self {
            encode_opp_ability: true,
        }
    }

    pub const fn legacy_no_opp_ability() -> Self {
        Self {
            encode_opp_ability: false,
        }
    }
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
        let own_slot = pkmn_idx_to_usize(own.active_index);
        let opp_slot = pkmn_idx_to_usize(opp.active_index);
        let own_act = own.get_active_immutable();
        let opp_act = opp.get_active_immutable();

        let own_used_tera = own.pokemon.pkmn.iter().any(|p| p.terastallized);
        let opp_used_tera = opp
            .pokemon
            .pkmn
            .iter()
            .enumerate()
            .any(|(i, p)| (opp_ev.revealed_party_mask & (1 << i)) != 0 && p.terastallized);

        // Global features [0..64] (strictly public).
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
        obs_f32[38] = if own_used_tera { 1.0 } else { 0.0 };
        obs_f32[39] = if opp_used_tera { 1.0 } else { 0.0 };

        let own_hp_sum: f32 = own
            .pokemon
            .pkmn
            .iter()
            .map(|p| public_hp_frac(p, false))
            .sum();
        let mut opp_fainted_pub = 0usize;
        let mut opp_hp_sum_pub = 0.0f32;
        for (i, p) in opp.pokemon.pkmn.iter().enumerate() {
            if (opp_ev.revealed_party_mask & (1 << i)) != 0 {
                let hp_f = public_hp_frac(p, true);
                opp_hp_sum_pub += hp_f;
                if p.hp <= 0 {
                    opp_fainted_pub += 1;
                }
            } else {
                opp_hp_sum_pub += 1.0;
            }
        }
        obs_f32[40] = (6 - opp_fainted_pub) as f32 / 6.0;
        obs_f32[41] = own_hp_sum / 6.0;
        obs_f32[42] = opp_hp_sum_pub / 6.0;
        obs_f32[43] = (own_hp_sum - opp_hp_sum_pub) / 6.0;

        let own_para = if own_act.status == PokemonStatus::PARALYZE {
            0.5
        } else {
            1.0
        };
        let own_tw = if own.side_conditions.tailwind > 0 {
            2.0
        } else {
            1.0
        };
        let opp_para = if opp_act.status == PokemonStatus::PARALYZE {
            0.5
        } else {
            1.0
        };
        let opp_tw = if opp.side_conditions.tailwind > 0 {
            2.0
        } else {
            1.0
        };
        let own_eff_spe = (own_act.speed as f32) * boost_mult(own.speed_boost) * own_para * own_tw;
        let opp_pub_spe = (pub_est_stats(opp_act, &game.data)[5] * 400.0)
            * boost_mult(opp.speed_boost)
            * opp_para
            * opp_tw;
        let raw_spe_ratio = own_eff_spe / (own_eff_spe + opp_pub_spe + 1.0);
        obs_f32[44] = if state.inner.trick_room.active {
            1.0 - raw_spe_ratio
        } else {
            raw_spe_ratio
        };
        obs_f32[45] = if own.force_trapped { 1.0 } else { 0.0 };
        obs_f32[46] = if own.wish.0 > 0 { 1.0 } else { 0.0 };
        obs_f32[47] = if opp.wish.0 > 0 { 1.0 } else { 0.0 };
        for (vi, &vs) in VOLATILE_FLAGS.iter().enumerate() {
            if own.volatile_statuses.contains(&vs) {
                obs_f32[48 + vi] = 1.0;
            }
            if opp.volatile_statuses.contains(&vs) {
                obs_f32[56 + vi] = 1.0;
            }
        }

        let tf = &mut obs_f32[GLOBAL_DIM..];
        fn tok_slice(buf: &mut [f32], slot: usize) -> &mut [f32] {
            &mut buf[slot * TOKEN_FEAT_DIM..(slot + 1) * TOKEN_FEAT_DIM]
        }

        // Core [0..6]: own 6 Pokémon.
        for (i, tok) in token_ids.iter_mut().enumerate().take(6) {
            *tok = write_pokemon(
                tok_slice(tf, i),
                own,
                i,
                true,
                None,
                opp_act,
                own_used_tera,
                self.encode_opp_ability,
                &game.data,
            );
        }
        // Core [6..12]: opponent 6 Pokémon (strictly revealed only).
        for i in 0..6 {
            let rev = (opp_ev.revealed_party_mask & (1 << i)) != 0;
            token_ids[6 + i] = write_pokemon(
                tok_slice(tf, 6 + i),
                opp,
                i,
                rev,
                Some(opp_ev),
                own_act,
                opp_used_tera,
                self.encode_opp_ability,
                &game.data,
            );
        }
        // Core [12..16]: own active 4 moves.
        for (mi, &m_idx) in MOVE_INDICES.iter().enumerate() {
            token_ids[12 + mi] = write_move(
                tok_slice(tf, 12 + mi),
                &own_act.moves[&m_idx],
                own_act,
                opp_act,
                own_slot,
                &game.data,
            );
        }
        // Core [16..20]: opp active revealed moves only.
        for mi in 0..4 {
            if let Some(ch) = opp_ev.revealed_moves[opp_slot][mi] {
                token_ids[16 + mi] = write_revealed_move(
                    tok_slice(tf, 16 + mi),
                    ch,
                    opp_act,
                    opp_ev.revealed_tera[opp_slot],
                    own_act,
                    opp_slot,
                    &game.data,
                );
            }
        }
        // Core [20] CLS, [21] REG.
        tok_slice(tf, 20)[0] = 1.0;

        // Ctx [0..20]: own 5 bench mons × 4 moves.
        let mut ctx_i = 0usize;
        for (slot, pkmn) in own.pokemon.pkmn.iter().enumerate() {
            if slot == own_slot {
                continue;
            }
            for &m_idx in &MOVE_INDICES {
                token_ids[CORE_TOKENS + ctx_i] = write_move(
                    tok_slice(tf, CORE_TOKENS + ctx_i),
                    &pkmn.moves[&m_idx],
                    pkmn,
                    opp_act,
                    slot,
                    &game.data,
                );
                ctx_i += 1;
            }
        }

        // Ctx [20..26]: own 6 abilities.
        for (slot, pkmn) in own.pokemon.pkmn.iter().enumerate() {
            let vid = game
                .data
                .ability_vocab
                .get(&(pkmn.ability as i16))
                .copied()
                .unwrap_or(0);
            token_ids[CORE_TOKENS + 20 + slot] = write_meta_token(
                tok_slice(tf, CORE_TOKENS + 20 + slot),
                slot == own_slot,
                pkmn.hp > 0,
                true,
                false,
                1.0,
                slot,
                vid,
            );
        }

        // Ctx [26..32]: own 6 items.
        for (slot, pkmn) in own.pokemon.pkmn.iter().enumerate() {
            let vid = game
                .data
                .item_vocab
                .get(&(pkmn.item as i16))
                .copied()
                .unwrap_or(0);
            token_ids[CORE_TOKENS + 26 + slot] = write_meta_token(
                tok_slice(tf, CORE_TOKENS + 26 + slot),
                slot == own_slot,
                pkmn.hp > 0,
                false,
                true,
                1.0,
                slot,
                vid,
            );
        }

        // Ctx [32..38]: opp 6 revealed abilities only (gated for legacy checkpoint compatibility).
        if self.encode_opp_ability {
            for (slot, pkmn) in opp.pokemon.pkmn.iter().enumerate() {
                if (opp_ev.revealed_party_mask & (1 << slot)) == 0 {
                    continue;
                }
                let Some(ab) = opp_ev.revealed_ability[slot] else {
                    continue;
                };
                let vid = game
                    .data
                    .ability_vocab
                    .get(&(ab as i16))
                    .copied()
                    .unwrap_or(0);
                token_ids[CORE_TOKENS + 32 + slot] = write_meta_token(
                    tok_slice(tf, CORE_TOKENS + 32 + slot),
                    slot == opp_slot,
                    pkmn.hp > 0,
                    true,
                    false,
                    -1.0,
                    slot,
                    vid,
                );
            }
        }

        // Ctx [38..48]: up to 10 revealed moves of opponent's revealed bench mons.
        let mut opp_mv_ctx = 0usize;
        'outer: for (slot, pkmn) in opp.pokemon.pkmn.iter().enumerate() {
            if slot == opp_slot || (opp_ev.revealed_party_mask & (1 << slot)) == 0 {
                continue;
            }
            for mi in 0..4 {
                if let Some(ch) = opp_ev.revealed_moves[slot][mi] {
                    if opp_mv_ctx >= 10 {
                        break 'outer;
                    }
                    token_ids[CORE_TOKENS + 38 + opp_mv_ctx] = write_revealed_move(
                        tok_slice(tf, CORE_TOKENS + 38 + opp_mv_ctx),
                        ch,
                        pkmn,
                        opp_ev.revealed_tera[slot],
                        own_act,
                        slot,
                        &game.data,
                    );
                    opp_mv_ctx += 1;
                }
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
        let (own, opp) = if observer == 0 {
            (&state.inner.side_one, &state.inner.side_two)
        } else {
            (&state.inner.side_two, &state.inner.side_one)
        };
        let opp_ev = &state.evidence[(1 - observer) as usize];
        let own_act = own.get_active_immutable();
        let opp_act = opp.get_active_immutable();

        let mut opp_hp_sum = 0.0f32;
        let mut opp_alive = 0.0f32;
        for (i, p) in opp.pokemon.pkmn.iter().enumerate() {
            let hp_f = (p.hp.max(0) as f32) / (p.maxhp.max(1) as f32);
            let alive = if p.hp > 0 { 1.0 } else { 0.0 };
            opp_hp_sum += hp_f;
            opp_alive += alive;

            let mut best_eff = 0.0f32;
            for &mi in &MOVE_INDICES {
                let mv = &p.moves[&mi];
                if mv.id != Choices::NONE
                    && !matches!(
                        mv.choice.category,
                        MoveCategory::Status | MoveCategory::Switch
                    )
                {
                    best_eff = best_eff.max(type_eff(mv.choice.move_type, own_act));
                }
            }

            let base = i * 14;
            priv_f32[base] = hp_f;
            priv_f32[base + 1] = alive;
            priv_f32[base + 2] = p.level as f32 / 100.0;
            priv_f32[base + 3] = if p.terastallized { 1.0 } else { 0.0 };
            priv_f32[base + 4] = p.maxhp as f32 / 500.0;
            priv_f32[base + 5] = p.attack as f32 / 400.0;
            priv_f32[base + 6] = p.defense as f32 / 400.0;
            priv_f32[base + 7] = p.special_attack as f32 / 400.0;
            priv_f32[base + 8] = p.special_defense as f32 / 400.0;
            priv_f32[base + 9] = p.speed as f32 / 400.0;
            priv_f32[base + 10] = p.status as u8 as f32 / 6.0;
            priv_f32[base + 11] = if p.item != Items::NONE { 1.0 } else { 0.0 };
            priv_f32[base + 12] = best_eff.clamp(0.0, 4.0) / 4.0;
            priv_f32[base + 13] = if (opp_ev.revealed_party_mask & (1 << i)) != 0 {
                1.0
            } else {
                0.0
            };
        }

        let own_hp_sum: f32 = own
            .pokemon
            .pkmn
            .iter()
            .map(|p| (p.hp.max(0) as f32) / (p.maxhp.max(1) as f32))
            .sum();
        let own_alive = own.pokemon.pkmn.iter().filter(|p| p.hp > 0).count() as f32;

        let own_para = if own_act.status == PokemonStatus::PARALYZE {
            0.5
        } else {
            1.0
        };
        let own_tw = if own.side_conditions.tailwind > 0 {
            2.0
        } else {
            1.0
        };
        let opp_para = if opp_act.status == PokemonStatus::PARALYZE {
            0.5
        } else {
            1.0
        };
        let opp_tw = if opp.side_conditions.tailwind > 0 {
            2.0
        } else {
            1.0
        };
        let own_spe = (own_act.speed as f32) * boost_mult(own.speed_boost) * own_para * own_tw;
        let opp_spe = (opp_act.speed as f32) * boost_mult(opp.speed_boost) * opp_para * opp_tw;
        let true_spe_ratio = own_spe / (own_spe + opp_spe + 1.0);
        let true_spe_ratio = if state.inner.trick_room.active {
            1.0 - true_spe_ratio
        } else {
            true_spe_ratio
        };

        let best_eff_power = |atk: &Pokemon, def: &Pokemon| -> f32 {
            let atk_types = public_def_types(atk);
            let mut best = 0.0f32;
            for &mi in &MOVE_INDICES {
                let mv = &atk.moves[&mi];
                if mv.id != Choices::NONE && mv.choice.category != MoveCategory::Status {
                    let eff = type_eff(mv.choice.move_type, def).clamp(0.0, 4.0);
                    let stab = if mv.choice.move_type != PokemonType::TYPELESS
                        && (mv.choice.move_type == atk_types.0
                            || mv.choice.move_type == atk_types.1)
                    {
                        1.5
                    } else {
                        1.0
                    };
                    best = best.max((mv.choice.base_power / 150.0) * stab * eff);
                }
            }
            best.clamp(0.0, 4.0) / 4.0
        };

        let opp_can_tera = !opp.pokemon.pkmn.iter().any(|p| p.terastallized);
        priv_f32[84] = own_hp_sum / 6.0;
        priv_f32[85] = opp_hp_sum / 6.0;
        priv_f32[86] = (own_hp_sum - opp_hp_sum) / 6.0;
        priv_f32[87] = own_alive / 6.0;
        priv_f32[88] = opp_alive / 6.0;
        priv_f32[89] = (own_alive - opp_alive) / 6.0;
        priv_f32[90] = true_spe_ratio;
        priv_f32[91] = if opp_can_tera { 1.0 } else { 0.0 };
        priv_f32[92] = best_eff_power(opp_act, own_act);
        priv_f32[93] = best_eff_power(own_act, opp_act);
        priv_f32[94] = type_to_idx(opp_act.tera_type)
            .map(|idx| (idx + 1) as f32 / 18.0)
            .unwrap_or(0.0);
        priv_f32[95] = opp_ev.revealed_party_mask.count_ones() as f32 / 6.0;
    }
}
