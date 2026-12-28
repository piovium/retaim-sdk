// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Native simultaneous-move `GameKernel` and paired-mirror `MatchSpawner` over `poke-engine`.
//!
//! Note on Turn-0 fidelity: `use_last_used_move` and `use_damage_dealt` are enabled
//! unconditionally so conditional moves (Encore, Counter, Mirror Coat, Fake Out, Gigaton
//! Hammer, Blood Moon, etc.) operate without leaking bench contents. Turn-0 lead switch-in
//! abilities (Intimidate, Weather/Terrain Surges, etc.) are intentionally not invoked in this
//! minimal adapter.

use std::sync::Arc;

use poke_engine::choices::Choices;
use poke_engine::engine::abilities::Abilities;
use poke_engine::engine::generate_instructions::generate_instructions_from_move_pair;
use poke_engine::engine::state::{MoveChoice, PokemonVolatileStatus};
use poke_engine::instruction::Instruction;
use poke_engine::state::{
    LastUsedMove, PokemonIndex, PokemonMoveIndex, PokemonStatus, PokemonType, Side, SideReference,
    State,
};
use retaim_sdk_core::{GameKernel, MatchSpawner, SplitMix64, StepInfo, TurnMode};

use crate::data::RandbatsData;

pub const ACTION_SPACE_SIZE: usize = 15;
pub const DEFAULT_MAX_TURNS: u16 = 150;

pub const MOVE_INDICES: [PokemonMoveIndex; 4] = [
    PokemonMoveIndex::M0,
    PokemonMoveIndex::M1,
    PokemonMoveIndex::M2,
    PokemonMoveIndex::M3,
];
pub const PKMN_INDICES: [PokemonIndex; 6] = [
    PokemonIndex::P0,
    PokemonIndex::P1,
    PokemonIndex::P2,
    PokemonIndex::P3,
    PokemonIndex::P4,
    PokemonIndex::P5,
];

#[inline]
pub fn choice_to_slot(mc: MoveChoice) -> usize {
    match mc {
        MoveChoice::Move(i) => move_idx_to_usize(i),
        MoveChoice::MoveTera(i) => 4 + move_idx_to_usize(i),
        MoveChoice::Switch(p) => 8 + pkmn_idx_to_usize(p),
        MoveChoice::None => 14,
        MoveChoice::MoveMega(i) => 4 + move_idx_to_usize(i),
        MoveChoice::TeamPreview(..) => 14,
    }
}

#[inline]
pub fn slot_to_choice(slot: usize) -> MoveChoice {
    match slot {
        0..=3 => MoveChoice::Move(MOVE_INDICES[slot]),
        4..=7 => MoveChoice::MoveTera(MOVE_INDICES[slot - 4]),
        8..=13 => MoveChoice::Switch(PKMN_INDICES[slot - 8]),
        _ => MoveChoice::None,
    }
}

#[inline]
pub fn move_idx_to_usize(i: PokemonMoveIndex) -> usize {
    match i {
        PokemonMoveIndex::M0 => 0,
        PokemonMoveIndex::M1 => 1,
        PokemonMoveIndex::M2 => 2,
        PokemonMoveIndex::M3 => 3,
    }
}

#[inline]
pub fn pkmn_idx_to_usize(p: PokemonIndex) -> usize {
    match p {
        PokemonIndex::P0 => 0,
        PokemonIndex::P1 => 1,
        PokemonIndex::P2 => 2,
        PokemonIndex::P3 => 3,
        PokemonIndex::P4 => 4,
        PokemonIndex::P5 => 5,
    }
}

/// Publicly observed last action for one side, decoupled from private move-slot indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PublicLastAction {
    #[default]
    None,
    Move(Choices),
    Switch(PokemonIndex),
}

/// Strictly public revelations observed from a side during the battle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SideEvidence {
    pub revealed_party_mask: u8,
    pub revealed_moves: [[Option<Choices>; 4]; 6],
    pub revealed_tera: [Option<PokemonType>; 6],
    pub revealed_ability: [Option<Abilities>; 6],
    pub last_public_action: PublicLastAction,
}

impl SideEvidence {
    pub fn new_initial() -> Self {
        Self {
            revealed_party_mask: 1, // Slot P0 is the public lead on Turn 0.
            revealed_moves: [[None; 4]; 6],
            revealed_tera: [None; 6],
            revealed_ability: [None; 6],
            last_public_action: PublicLastAction::None,
        }
    }

    pub fn record_move(&mut self, slot: usize, ch: Choices, tera: Option<PokemonType>) {
        self.revealed_party_mask |= 1 << slot;
        if let Some(t) = tera {
            self.revealed_tera[slot] = Some(t);
        }
        if ch == Choices::NONE {
            return;
        }
        for entry in &mut self.revealed_moves[slot] {
            if *entry == Some(ch) {
                return;
            }
            if entry.is_none() {
                *entry = Some(ch);
                return;
            }
        }
    }

    pub fn revealed_move_list(&self, slot: usize) -> Vec<Choices> {
        self.revealed_moves[slot]
            .iter()
            .filter_map(|&m| m)
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct PokeState {
    pub inner: State,
    pub turn: u16,
    pub max_turns: u16,
    pub evidence: [SideEvidence; 2],
}

impl PokeState {
    pub fn from_teams(
        s1_team: [poke_engine::state::Pokemon; 6],
        s2_team: [poke_engine::state::Pokemon; 6],
        max_turns: u16,
    ) -> Self {
        let mut inner = State {
            side_one: Side::default(),
            side_two: Side::default(),
            use_last_used_move: true,
            use_damage_dealt: true,
            ..Default::default()
        };
        inner.side_one.pokemon.pkmn = s1_team;
        inner.side_two.pokemon.pkmn = s2_team;
        Self {
            inner,
            turn: 0,
            max_turns,
            evidence: [SideEvidence::new_initial(), SideEvidence::new_initial()],
        }
    }
}

pub struct PokeKernel {
    pub data: Arc<RandbatsData>,
    pub max_turns: u16,
}

impl PokeKernel {
    pub fn new(data: Arc<RandbatsData>, max_turns: u16) -> Self {
        Self { data, max_turns }
    }
}

#[inline]
fn side_ref_to_seat(sr: SideReference) -> usize {
    match sr {
        SideReference::SideOne => 0,
        SideReference::SideTwo => 1,
    }
}

fn record_executed_instructions(state: &mut PokeState, instructions: &[Instruction]) {
    let mut cur_active = [
        pkmn_idx_to_usize(state.inner.side_one.active_index),
        pkmn_idx_to_usize(state.inner.side_two.active_index),
    ];
    let mut cur_status = [
        state.inner.side_one.pokemon.pkmn[cur_active[0]].status,
        state.inner.side_two.pokemon.pkmn[cur_active[1]].status,
    ];
    let mut flinched = [false; 2];
    let mut paused_by_pivot = [false; 2];
    for ins in instructions {
        match ins {
            Instruction::ApplyVolatileStatus(a)
                if a.volatile_status == PokemonVolatileStatus::FLINCH =>
            {
                flinched[side_ref_to_seat(a.side_ref)] = true;
            }
            Instruction::SetSideOneMoveSecondSwitchOutMove(_) => paused_by_pivot[0] = true,
            Instruction::SetSideTwoMoveSecondSwitchOutMove(_) => paused_by_pivot[1] = true,
            _ => {}
        }
    }

    // Walk instructions strictly against pre-apply state, suppressing moves cancelled by
    // sleep (except Sleep Talk), freeze, flinch, or faster pivot pauses.
    for ins in instructions {
        match ins {
            Instruction::ChangeStatus(cs) => {
                let seat = side_ref_to_seat(cs.side_ref);
                if pkmn_idx_to_usize(cs.pokemon_index) == cur_active[seat] {
                    cur_status[seat] = cs.new_status;
                }
            }
            Instruction::Switch(s) => {
                let seat = side_ref_to_seat(s.side_ref);
                let next_i = pkmn_idx_to_usize(s.next_index);
                let side = if seat == 0 {
                    &state.inner.side_one
                } else {
                    &state.inner.side_two
                };
                state.evidence[seat].revealed_party_mask |= 1 << next_i;
                state.evidence[seat].last_public_action = PublicLastAction::Switch(s.next_index);
                cur_active[seat] = next_i;
                cur_status[seat] = side.pokemon.pkmn[next_i].status;
                flinched[seat] = false;
            }
            Instruction::ToggleTerastallized(t) => {
                let seat = side_ref_to_seat(t.side_ref);
                let slot = cur_active[seat];
                let side = if seat == 0 {
                    &state.inner.side_one
                } else {
                    &state.inner.side_two
                };
                let tera_t = side.pokemon.pkmn[slot].tera_type;
                state.evidence[seat].revealed_party_mask |= 1 << slot;
                state.evidence[seat].revealed_tera[slot] = Some(tera_t);
            }
            Instruction::SetLastUsedMove(lm) => {
                let seat = side_ref_to_seat(lm.side_ref);
                match lm.last_used_move {
                    LastUsedMove::Move(mi) => {
                        let slot = cur_active[seat];
                        let side = if seat == 0 {
                            &state.inner.side_one
                        } else {
                            &state.inner.side_two
                        };
                        let ch = side.pokemon.pkmn[slot].moves[&mi].id;
                        let blocked_sleep =
                            cur_status[seat] == PokemonStatus::SLEEP && ch != Choices::SLEEPTALK;
                        let blocked_freeze = cur_status[seat] == PokemonStatus::FREEZE;
                        if ch != Choices::NONE
                            && !blocked_sleep
                            && !blocked_freeze
                            && !flinched[seat]
                            && !paused_by_pivot[seat]
                        {
                            state.evidence[seat].record_move(slot, ch, None);
                            state.evidence[seat].last_public_action = PublicLastAction::Move(ch);
                        }
                    }
                    LastUsedMove::Switch(pi) => {
                        state.evidence[seat].last_public_action = PublicLastAction::Switch(pi);
                    }
                    LastUsedMove::None => {
                        state.evidence[seat].last_public_action = PublicLastAction::None;
                    }
                }
            }
            _ => {}
        }
    }
}

impl GameKernel for PokeKernel {
    type State = PokeState;

    fn num_players(&self) -> u8 {
        2
    }

    fn turn_mode(&self) -> TurnMode {
        TurnMode::Simultaneous
    }

    fn action_space_size(&self) -> usize {
        ACTION_SPACE_SIZE
    }

    fn active_actors(&self, state: &Self::State) -> u8 {
        if self.is_terminal(state) { 0 } else { 0b11 }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        state.inner.battle_is_over() != 0.0 || state.turn >= state.max_turns
    }

    fn terminal_value(&self, state: &Self::State, perspective_player: u8) -> f32 {
        let res = state.inner.battle_is_over();
        if res == 0.0 {
            return 0.0;
        }
        if perspective_player == 0 { res } else { -res }
    }

    fn legal_mask_into(&self, state: &Self::State, player: u8, out_mask: &mut [f32]) -> usize {
        out_mask.fill(0.0);
        let (o1, o2) = state.inner.get_all_options();
        let opts = if player == 0 { &o1 } else { &o2 };
        let mut count = 0usize;
        for &mc in opts {
            let slot = choice_to_slot(mc);
            if slot < out_mask.len() && out_mask[slot] < 0.5 {
                out_mask[slot] = 1.0;
                count += 1;
            }
        }
        if count == 0 {
            out_mask[14] = 1.0;
            1
        } else {
            count
        }
    }

    fn step_joint(&self, state: &mut Self::State, actions: [usize; 2], rng: &mut u64) -> StepInfo {
        let mc0 = slot_to_choice(actions[0]);
        let mc1 = slot_to_choice(actions[1]);
        let branches = generate_instructions_from_move_pair(&mut state.inner, &mc0, &mc1, false);
        let stochastic = branches.len() > 1;
        let chosen_opt = if branches.len() <= 1 {
            branches.first()
        } else {
            let mut r = SplitMix64::new(*rng);
            let total: f32 = branches
                .iter()
                .filter(|b| b.percentage > 0.0)
                .map(|b| b.percentage)
                .sum();
            let mut pick = r.next_f32() * total.max(1e-6);
            *rng = r.0;
            branches
                .iter()
                .filter(|b| b.percentage > 0.0)
                .find(|b| {
                    pick -= b.percentage;
                    pick < 0.0
                })
                .or_else(|| branches.iter().rev().find(|b| b.percentage > 0.0))
                .or_else(|| branches.last())
        };
        if let Some(chosen) = chosen_opt {
            record_executed_instructions(state, &chosen.instruction_list);
            state.inner.apply_instructions(&chosen.instruction_list);
        }

        // Reveal active slots and publicly observable Magnet Pull trapping vs Steel active.
        let a0 = pkmn_idx_to_usize(state.inner.side_one.active_index);
        let a1 = pkmn_idx_to_usize(state.inner.side_two.active_index);
        state.evidence[0].revealed_party_mask |= 1 << a0;
        state.evidence[1].revealed_party_mask |= 1 << a1;
        let s1_act = state.inner.side_one.get_active_immutable();
        let s2_act = state.inner.side_two.get_active_immutable();
        if s1_act.ability == Abilities::MAGNETPULL && s2_act.has_type(&PokemonType::STEEL) {
            state.evidence[0].revealed_ability[a0] = Some(Abilities::MAGNETPULL);
        }
        if s2_act.ability == Abilities::MAGNETPULL && s1_act.has_type(&PokemonType::STEEL) {
            state.evidence[1].revealed_ability[a1] = Some(Abilities::MAGNETPULL);
        }

        state.turn = state.turn.saturating_add(1);
        StepInfo {
            stochastic,
            truncated: state.inner.battle_is_over() == 0.0 && state.turn >= state.max_turns,
        }
    }

    fn public_infoset_hash(&self, state: &Self::State, observer: u8) -> Option<u64> {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        let (own, opp) = if observer == 0 {
            (&state.inner.side_one, &state.inner.side_two)
        } else {
            (&state.inner.side_two, &state.inner.side_one)
        };
        let opp_ev = &state.evidence[(1 - observer) as usize];
        mix(state.turn as u64);
        mix(state.inner.weather.weather_type as u64);
        mix(state.inner.weather.turns_remaining as i32 as u64);
        mix(state.inner.terrain.terrain_type as u64);
        mix(state.inner.terrain.turns_remaining as i32 as u64);
        mix(u64::from(state.inner.trick_room.active));
        mix(state.inner.trick_room.turns_remaining as i32 as u64);
        mix(own.active_index as u64);
        mix(opp.active_index as u64);
        mix(u64::from(own.force_switch));
        mix(u64::from(opp.force_switch));
        mix(opp_ev.revealed_party_mask as u64);
        for side in [own, opp] {
            mix(side.attack_boost as i32 as u64);
            mix(side.defense_boost as i32 as u64);
            mix(side.special_attack_boost as i32 as u64);
            mix(side.special_defense_boost as i32 as u64);
            mix(side.speed_boost as i32 as u64);
            mix(side.accuracy_boost as i32 as u64);
            mix(side.side_conditions.stealth_rock as i32 as u64);
            mix(side.side_conditions.spikes as i32 as u64);
            mix(side.side_conditions.toxic_spikes as i32 as u64);
            mix(side.side_conditions.sticky_web as i32 as u64);
            mix(side.side_conditions.reflect as i32 as u64);
            mix(side.side_conditions.light_screen as i32 as u64);
            mix(side.side_conditions.aurora_veil as i32 as u64);
            mix(side.side_conditions.tailwind as i32 as u64);
        }
        for (i, p) in own.pokemon.pkmn.iter().enumerate() {
            mix(i as u64);
            mix(p.id as i32 as u64);
            mix(p.hp as i32 as u64);
            mix(p.status as u64);
            mix(p.sleep_turns as i32 as u64);
            mix(p.rest_turns as i32 as u64);
            for &mi in &MOVE_INDICES {
                mix(p.moves[&mi].id as i32 as u64);
                mix(p.moves[&mi].pp as i32 as u64);
            }
        }
        for (i, p) in opp.pokemon.pkmn.iter().enumerate() {
            if (opp_ev.revealed_party_mask & (1 << i)) != 0 {
                mix(i as u64);
                mix(p.id as i32 as u64);
                let hp_pct = if p.hp <= 0 {
                    0
                } else {
                    (((p.hp.max(0) as f32) / (p.maxhp.max(1) as f32)).clamp(0.0, 1.0) * 100.0)
                        .round()
                        .clamp(1.0, 100.0) as u64
                };
                mix(hp_pct);
                mix(p.status as u64);
                mix(p.sleep_turns as i32 as u64);
                mix(p.rest_turns as i32 as u64);
                mix(u64::from(p.terastallized));
                mix(p.types.0 as u64);
                mix(p.types.1 as u64);
                if let Some(t) = opp_ev.revealed_tera[i] {
                    mix(t as u64);
                }
                if let Some(ab) = opp_ev.revealed_ability[i] {
                    mix(ab as i32 as u64);
                }
                for m in opp_ev.revealed_moves[i].iter().flatten() {
                    mix(*m as i32 as u64);
                }
            }
        }
        Some(h)
    }
}

pub struct PokeSpawner;

impl MatchSpawner<PokeKernel> for PokeSpawner {
    fn spawn(
        &self,
        game: &PokeKernel,
        seed: u64,
        _slot_idx: usize,
        _episode_idx: usize,
    ) -> PokeState {
        let mut r = SplitMix64::new(seed);
        let t0 = game.data.sample_team(&mut r);
        let t1 = game.data.sample_team(&mut r);
        PokeState::from_teams(t0, t1, game.max_turns)
    }
}
