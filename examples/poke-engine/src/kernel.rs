// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Native simultaneous-move `GameKernel` and paired-mirror `MatchSpawner` over `poke-engine`.

use std::sync::Arc;

use poke_engine::choices::Choices;
use poke_engine::engine::generate_instructions::generate_instructions_from_move_pair;
use poke_engine::engine::state::MoveChoice;
use poke_engine::state::{PokemonIndex, PokemonMoveIndex, PokemonType, Side, State};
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

/// Strictly public revelations observed from a side during the battle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SideEvidence {
    pub revealed_party_mask: u8,
    pub revealed_moves: [[Option<Choices>; 4]; 6],
    pub revealed_tera: [Option<PokemonType>; 6],
}

impl SideEvidence {
    pub fn new_initial() -> Self {
        Self {
            revealed_party_mask: 1, // Slot P0 is the public lead on Turn 0.
            revealed_moves: [[None; 4]; 6],
            revealed_tera: [None; 6],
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
        // Record public move/tera revelations before stepping.
        for (seat, mc) in [(0usize, mc0), (1usize, mc1)] {
            let side = if seat == 0 {
                &state.inner.side_one
            } else {
                &state.inner.side_two
            };
            let slot = pkmn_idx_to_usize(side.active_index);
            let active = &side.pokemon[side.active_index];
            match mc {
                MoveChoice::Move(mi) => {
                    let ch = active.moves[&mi].id;
                    state.evidence[seat].record_move(slot, ch, None);
                }
                MoveChoice::MoveTera(mi) => {
                    let ch = active.moves[&mi].id;
                    state.evidence[seat].record_move(slot, ch, Some(active.tera_type));
                }
                MoveChoice::Switch(pi) => {
                    state.evidence[seat].revealed_party_mask |= 1 << pkmn_idx_to_usize(pi);
                }
                _ => {}
            }
        }

        let branches = generate_instructions_from_move_pair(&mut state.inner, &mc0, &mc1, false);
        let stochastic = branches.len() > 1;
        if let Some(chosen) = if branches.len() <= 1 {
            branches.first()
        } else {
            let mut r = SplitMix64::new(*rng);
            let total: f32 = branches.iter().map(|b| b.percentage.max(0.0)).sum();
            let mut pick = r.next_f32() * total.max(1e-6);
            *rng = r.0;
            branches
                .iter()
                .find(|b| {
                    pick -= b.percentage.max(0.0);
                    pick <= 0.0
                })
                .or_else(|| branches.last())
        } {
            state.inner.apply_instructions(&chosen.instruction_list);
        }

        // Reveal newly active Pokémon after switches / post-KO replacements.
        state.evidence[0].revealed_party_mask |=
            1 << pkmn_idx_to_usize(state.inner.side_one.active_index);
        state.evidence[1].revealed_party_mask |=
            1 << pkmn_idx_to_usize(state.inner.side_two.active_index);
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
        mix(state.inner.terrain.terrain_type as u64);
        mix(u64::from(state.inner.trick_room.active));
        mix(own.active_index as u64);
        mix(opp.active_index as u64);
        mix(opp_ev.revealed_party_mask as u64);
        for (i, p) in own.pokemon.pkmn.iter().enumerate() {
            mix(i as u64);
            mix(p.id as i32 as u64);
            mix(p.hp as i32 as u64);
            mix(p.status as u64);
        }
        for (i, p) in opp.pokemon.pkmn.iter().enumerate() {
            if (opp_ev.revealed_party_mask & (1 << i)) != 0 {
                mix(i as u64);
                mix(p.id as i32 as u64);
                let hp_pct = (((p.hp.max(0) as f32) / (p.maxhp.max(1) as f32)).clamp(0.0, 1.0)
                    * 100.0)
                    .round() as u64;
                mix(hp_pct);
                mix(p.status as u64);
                mix(u64::from(p.terastallized));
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
