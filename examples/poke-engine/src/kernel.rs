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

use poke_engine::choices::{Choices, MoveCategory};
use poke_engine::engine::abilities::Abilities;
use poke_engine::engine::generate_instructions::generate_instructions_from_move_pair;
use poke_engine::engine::items::Items;
use poke_engine::engine::state::{MoveChoice, PokemonVolatileStatus, Terrain, Weather};
use poke_engine::instruction::Instruction;
use poke_engine::state::{
    LastUsedMove, PokemonBoostableStat, PokemonIndex, PokemonMoveIndex, PokemonStatus, PokemonType,
    Side, SideReference, State,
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
    /// Current publicly known held item (including `Some(Items::NONE)` if consumed/knocked off).
    pub revealed_item: [Option<Items>; 6],
    /// First publicly observed original held item (latched for `RoleSpec` Bayesian filtering).
    pub revealed_original_item: [Option<Items>; 6],
    /// Whether the slot's starting item has already been observed via `ChangeItem` or entry
    /// announcement (prevents latching a tricked/stolen item as original on a `NONE`-item mon).
    pub original_item_seen: [bool; 6],
    pub last_public_action: PublicLastAction,
}

impl SideEvidence {
    pub fn new_initial() -> Self {
        Self {
            revealed_party_mask: 1, // Slot P0 is the public lead on Turn 0.
            revealed_moves: [[None; 4]; 6],
            revealed_tera: [None; 6],
            revealed_ability: [None; 6],
            revealed_item: [None; 6],
            revealed_original_item: [None; 6],
            original_item_seen: [false; 6],
            last_public_action: PublicLastAction::None,
        }
    }

    #[inline]
    pub fn record_ability(&mut self, slot: usize, ab: Abilities) {
        if ab != Abilities::NONE {
            self.revealed_ability[slot] = Some(ab);
        }
    }

    #[inline]
    pub fn record_item_change(&mut self, slot: usize, current: Items, new_item: Items) {
        if !self.original_item_seen[slot] {
            self.original_item_seen[slot] = true;
            if current != Items::NONE {
                self.revealed_original_item[slot] = Some(current);
            }
        }
        self.revealed_item[slot] = Some(new_item);
    }

    #[inline]
    pub fn record_observed_item(&mut self, slot: usize, item: Items) {
        if item != Items::NONE {
            if !self.original_item_seen[slot] {
                self.original_item_seen[slot] = true;
                self.revealed_original_item[slot] = Some(item);
            }
            self.revealed_item[slot] = Some(item);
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
        let mut evidence = [SideEvidence::new_initial(), SideEvidence::new_initial()];
        // Turn-0 publicly observable Magnet Pull trapping vs Steel lead & Air Balloon entry message.
        let s1_act = inner.side_one.get_active_immutable();
        let s2_act = inner.side_two.get_active_immutable();
        if s1_act.ability == Abilities::MAGNETPULL && s2_act.has_type(&PokemonType::STEEL) {
            evidence[0].record_ability(0, Abilities::MAGNETPULL);
        }
        if s2_act.ability == Abilities::MAGNETPULL && s1_act.has_type(&PokemonType::STEEL) {
            evidence[1].record_ability(0, Abilities::MAGNETPULL);
        }
        if s1_act.item == Items::AIRBALLOON {
            evidence[0].record_observed_item(0, Items::AIRBALLOON);
        }
        if s2_act.item == Items::AIRBALLOON {
            evidence[1].record_observed_item(0, Items::AIRBALLOON);
        }
        Self {
            inner,
            turn: 0,
            max_turns,
            evidence,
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

type SubmittedMove = (PokemonMoveIndex, Choices, MoveCategory, bool, bool);

struct PreStepSnapshot {
    pre_active: [usize; 2],
    pre_status: [PokemonStatus; 2],
    pre_confused: [bool; 2],
    pre_taunted: [bool; 2],
    pre_healblocked: [bool; 2],
    submitted_switch: [bool; 2],
    submitted_move: [Option<SubmittedMove>; 2],
}

fn snapshot_pre_step(state: &PokeState, actions: [MoveChoice; 2]) -> PreStepSnapshot {
    let mut pre_active = [0usize; 2];
    let mut pre_status = [PokemonStatus::NONE; 2];
    let mut pre_confused = [false; 2];
    let mut pre_taunted = [false; 2];
    let mut pre_healblocked = [false; 2];
    let mut submitted_switch = [false; 2];
    let mut submitted_move = [None; 2];
    for seat in 0..2usize {
        let side = if seat == 0 {
            &state.inner.side_one
        } else {
            &state.inner.side_two
        };
        let active_i = pkmn_idx_to_usize(side.active_index);
        let active = &side.pokemon.pkmn[active_i];
        pre_active[seat] = active_i;
        pre_status[seat] = active.status;
        pre_confused[seat] = side
            .volatile_statuses
            .contains(&PokemonVolatileStatus::CONFUSION);
        pre_taunted[seat] = side
            .volatile_statuses
            .contains(&PokemonVolatileStatus::TAUNT);
        pre_healblocked[seat] = side
            .volatile_statuses
            .contains(&PokemonVolatileStatus::HEALBLOCK);
        submitted_switch[seat] = matches!(actions[seat], MoveChoice::Switch(_));
        submitted_move[seat] = match actions[seat] {
            MoveChoice::Move(mi) | MoveChoice::MoveTera(mi) | MoveChoice::MoveMega(mi) => {
                let mv = &active.moves[&mi];
                if mv.id != Choices::NONE {
                    Some((
                        mi,
                        mv.id,
                        mv.choice.category,
                        mv.choice.flags.heal,
                        mv.choice.flags.contact,
                    ))
                } else {
                    None
                }
            }
            _ => None,
        };
    }
    PreStepSnapshot {
        pre_active,
        pre_status,
        pre_confused,
        pre_taunted,
        pre_healblocked,
        submitted_switch,
        submitted_move,
    }
}

struct WalkFlags {
    flinched: [bool; 2],
    paused_by_pivot: [bool; 2],
    woke_up: [bool; 2],
    thawed: [bool; 2],
    taunted_before_act: [bool; 2],
    healblocked_before_act: [bool; 2],
    ko_before_act: [bool; 2],
    phased_before_act: [bool; 2],
    seat_acted_signal: [bool; 2],
    saw_last_used_move: [bool; 2],
}

fn scan_instructions_pre_apply(
    state: &mut PokeState,
    snap: &PreStepSnapshot,
    instructions: &[Instruction],
) -> WalkFlags {
    let mut cur_active = snap.pre_active;
    let mut cur_ability = [
        state.inner.side_one.pokemon.pkmn[cur_active[0]].ability,
        state.inner.side_two.pokemon.pkmn[cur_active[1]].ability,
    ];
    let mut cur_hp = [
        state.inner.side_one.pokemon.pkmn[cur_active[0]].hp,
        state.inner.side_two.pokemon.pkmn[cur_active[1]].hp,
    ];
    let mut cur_dd = [
        state.inner.side_one.damage_dealt.damage,
        state.inner.side_two.damage_dealt.damage,
    ];
    let mut last_switched_in: Option<usize> = None;
    let mut flags = WalkFlags {
        flinched: [false; 2],
        paused_by_pivot: [false; 2],
        woke_up: [false; 2],
        thawed: [false; 2],
        taunted_before_act: snap.pre_taunted,
        healblocked_before_act: snap.pre_healblocked,
        ko_before_act: [false; 2],
        phased_before_act: [false; 2],
        seat_acted_signal: [false; 2],
        saw_last_used_move: [false; 2],
    };

    for ins in instructions {
        match ins {
            Instruction::SetSideOneMoveSecondSwitchOutMove(s) => {
                if s.new_choice != Choices::NONE {
                    flags.paused_by_pivot[0] = true;
                }
                if snap.submitted_move[1].is_some() {
                    flags.seat_acted_signal[1] = true;
                }
            }
            Instruction::SetSideTwoMoveSecondSwitchOutMove(s) => {
                if s.new_choice != Choices::NONE {
                    flags.paused_by_pivot[1] = true;
                }
                if snap.submitted_move[0].is_some() {
                    flags.seat_acted_signal[0] = true;
                }
            }
            Instruction::Switch(s) => {
                let seat = side_ref_to_seat(s.side_ref);
                let prev_i = cur_active[seat];
                let next_i = pkmn_idx_to_usize(s.next_index);
                let (next_hp, next_item, next_ab) = {
                    let side = if seat == 0 {
                        &state.inner.side_one
                    } else {
                        &state.inner.side_two
                    };
                    let pk = &side.pokemon.pkmn[next_i];
                    (pk.hp, pk.item, pk.ability)
                };
                state.evidence[seat].revealed_party_mask |= 1 << next_i;
                state.evidence[seat].last_public_action = PublicLastAction::Switch(s.next_index);
                if next_item == Items::AIRBALLOON {
                    state.evidence[seat].record_observed_item(next_i, Items::AIRBALLOON);
                }
                if !snap.submitted_switch[seat]
                    && !flags.saw_last_used_move[seat]
                    && !flags.seat_acted_signal[seat]
                {
                    flags.phased_before_act[seat] = true;
                }
                let _ = prev_i;
                cur_active[seat] = next_i;
                cur_ability[seat] = next_ab;
                cur_hp[seat] = next_hp;
                last_switched_in = Some(seat);
                flags.flinched[seat] = false;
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
            Instruction::ChangeStatus(cs) => {
                let seat = side_ref_to_seat(cs.side_ref);
                if pkmn_idx_to_usize(cs.pokemon_index) == cur_active[seat] {
                    if cs.old_status == PokemonStatus::SLEEP && cs.new_status == PokemonStatus::NONE
                    {
                        flags.woke_up[seat] = true;
                    }
                    if cs.old_status == PokemonStatus::FREEZE
                        && cs.new_status == PokemonStatus::NONE
                    {
                        flags.thawed[seat] = true;
                    }
                }
                if cs.new_status == PokemonStatus::SLEEP
                    && matches!(snap.submitted_move[seat], Some((_, Choices::REST, _, _, _)))
                {
                    flags.seat_acted_signal[seat] = true;
                } else if cs.new_status != PokemonStatus::NONE
                    && snap.submitted_move[1 - seat].is_some()
                {
                    flags.seat_acted_signal[1 - seat] = true;
                }
                // Natural Cure strictly on switch-out (never on Heal Bell / Aromatherapy bench clears).
                let slot = pkmn_idx_to_usize(cs.pokemon_index);
                let pk_ab = {
                    let side = if seat == 0 {
                        &state.inner.side_one
                    } else {
                        &state.inner.side_two
                    };
                    side.pokemon.pkmn[slot].base_ability
                };
                if cs.old_status != PokemonStatus::NONE
                    && cs.new_status == PokemonStatus::NONE
                    && pk_ab == Abilities::NATURALCURE
                    && snap.submitted_switch[seat]
                    && slot == snap.pre_active[seat]
                {
                    state.evidence[seat].record_ability(slot, Abilities::NATURALCURE);
                }
            }
            Instruction::ApplyVolatileStatus(a) => {
                let target = side_ref_to_seat(a.side_ref);
                if a.volatile_status == PokemonVolatileStatus::FLINCH {
                    flags.flinched[target] = true;
                }
                if a.volatile_status == PokemonVolatileStatus::TAUNT
                    && !flags.saw_last_used_move[target]
                    && !flags.seat_acted_signal[target]
                {
                    flags.taunted_before_act[target] = true;
                }
                if a.volatile_status == PokemonVolatileStatus::HEALBLOCK
                    && !flags.saw_last_used_move[target]
                    && !flags.seat_acted_signal[target]
                {
                    flags.healblocked_before_act[target] = true;
                }
                if matches!(
                    a.volatile_status,
                    PokemonVolatileStatus::SUBSTITUTE | PokemonVolatileStatus::PROTECT
                ) && snap.submitted_move[target].is_some()
                {
                    flags.seat_acted_signal[target] = true;
                } else if a.volatile_status != PokemonVolatileStatus::CONFUSION
                    && snap.submitted_move[1 - target].is_some()
                {
                    flags.seat_acted_signal[1 - target] = true;
                }
                let t_slot = cur_active[target];
                let t_ab = {
                    let side = if target == 0 {
                        &state.inner.side_one
                    } else {
                        &state.inner.side_two
                    };
                    side.pokemon.pkmn[t_slot].base_ability
                };
                if a.volatile_status == PokemonVolatileStatus::SLOWSTART
                    && t_ab == Abilities::SLOWSTART
                {
                    state.evidence[target].record_ability(t_slot, Abilities::SLOWSTART);
                } else if matches!(
                    a.volatile_status,
                    PokemonVolatileStatus::PROTOSYNTHESISATK
                        | PokemonVolatileStatus::PROTOSYNTHESISDEF
                        | PokemonVolatileStatus::PROTOSYNTHESISSPA
                        | PokemonVolatileStatus::PROTOSYNTHESISSPD
                        | PokemonVolatileStatus::PROTOSYNTHESISSPE
                ) && t_ab == Abilities::PROTOSYNTHESIS
                {
                    state.evidence[target].record_ability(t_slot, Abilities::PROTOSYNTHESIS);
                } else if matches!(
                    a.volatile_status,
                    PokemonVolatileStatus::QUARKDRIVEATK
                        | PokemonVolatileStatus::QUARKDRIVEDEF
                        | PokemonVolatileStatus::QUARKDRIVESPA
                        | PokemonVolatileStatus::QUARKDRIVESPD
                        | PokemonVolatileStatus::QUARKDRIVESPE
                ) && t_ab == Abilities::QUARKDRIVE
                {
                    state.evidence[target].record_ability(t_slot, Abilities::QUARKDRIVE);
                }
            }
            Instruction::ChangeDamageDealtDamage(cd) => {
                last_switched_in = None;
                let seat = side_ref_to_seat(cd.side_ref);
                cur_dd[seat] = cur_dd[seat].saturating_add(cd.damage_change);
                if cur_dd[seat] > 0 && snap.submitted_move[seat].is_some() {
                    flags.seat_acted_signal[seat] = true;
                }
            }
            Instruction::DamageSubstitute(d) => {
                last_switched_in = None;
                let target = side_ref_to_seat(d.side_ref);
                if snap.submitted_move[1 - target].is_some() {
                    flags.seat_acted_signal[1 - target] = true;
                }
            }
            Instruction::Damage(d) => {
                last_switched_in = None;
                let target = side_ref_to_seat(d.side_ref);
                cur_hp[target] = cur_hp[target].saturating_sub(d.damage_amount);
                if cur_hp[target] <= 0
                    && !flags.saw_last_used_move[target]
                    && !flags.seat_acted_signal[target]
                    && snap.submitted_move[1 - target].is_some()
                {
                    flags.ko_before_act[target] = true;
                }
            }
            Instruction::Boost(b) => {
                let seat = side_ref_to_seat(b.side_ref);
                if b.amount > 0 && snap.submitted_move[seat].is_some() {
                    flags.seat_acted_signal[seat] = true;
                }
                let s_slot = cur_active[seat];
                let o_slot = cur_active[1 - seat];
                let (s_ab, o_ab) = {
                    let (ss, os) = if seat == 0 {
                        (&state.inner.side_one, &state.inner.side_two)
                    } else {
                        (&state.inner.side_two, &state.inner.side_one)
                    };
                    (
                        ss.pokemon.pkmn[s_slot].base_ability,
                        os.pokemon.pkmn[o_slot].base_ability,
                    )
                };
                if last_switched_in == Some(1 - seat)
                    && b.stat == PokemonBoostableStat::Attack
                    && b.amount == -1
                    && o_ab == Abilities::INTIMIDATE
                {
                    state.evidence[1 - seat].record_ability(o_slot, Abilities::INTIMIDATE);
                } else if last_switched_in == Some(seat) && b.amount == 1 {
                    match (b.stat, s_ab) {
                        (PokemonBoostableStat::Attack, Abilities::INTREPIDSWORD) => {
                            state.evidence[seat].record_ability(s_slot, Abilities::INTREPIDSWORD);
                        }
                        (PokemonBoostableStat::Defense, Abilities::DAUNTLESSSHIELD) => {
                            state.evidence[seat].record_ability(s_slot, Abilities::DAUNTLESSSHIELD);
                        }
                        (
                            PokemonBoostableStat::Attack | PokemonBoostableStat::SpecialAttack,
                            Abilities::DOWNLOAD,
                        ) => {
                            state.evidence[seat].record_ability(s_slot, Abilities::DOWNLOAD);
                        }
                        (PokemonBoostableStat::Speed, Abilities::EMBODYASPECTTEAL) => {
                            state.evidence[seat]
                                .record_ability(s_slot, Abilities::EMBODYASPECTTEAL);
                        }
                        (
                            PokemonBoostableStat::SpecialDefense,
                            Abilities::EMBODYASPECTWELLSPRING,
                        ) => {
                            state.evidence[seat]
                                .record_ability(s_slot, Abilities::EMBODYASPECTWELLSPRING);
                        }
                        (PokemonBoostableStat::Defense, Abilities::EMBODYASPECTCORNERSTONE) => {
                            state.evidence[seat]
                                .record_ability(s_slot, Abilities::EMBODYASPECTCORNERSTONE);
                        }
                        (PokemonBoostableStat::Attack, Abilities::EMBODYASPECTHEARTHFLAME) => {
                            state.evidence[seat]
                                .record_ability(s_slot, Abilities::EMBODYASPECTHEARTHFLAME);
                        }
                        _ => {}
                    }
                }
            }
            Instruction::Heal(h) => {
                let seat = side_ref_to_seat(h.side_ref);
                let is_move_heal = matches!(snap.submitted_move[seat], Some((_, _, _, true, _)));
                if is_move_heal {
                    flags.seat_acted_signal[seat] = true;
                }
                let slot = cur_active[seat];
                let (pk_ab, pk_maxhp) = {
                    let side = if seat == 0 {
                        &state.inner.side_one
                    } else {
                        &state.inner.side_two
                    };
                    let p = &side.pokemon.pkmn[slot];
                    (p.base_ability, p.maxhp)
                };
                if h.heal_amount > 0 && pk_maxhp > 0 && !is_move_heal {
                    let pre_missing = pk_maxhp.saturating_sub(cur_hp[seat]).max(0);
                    if pk_ab == Abilities::REGENERATOR
                        && snap.submitted_switch[seat]
                        && slot == snap.pre_active[seat]
                        && h.heal_amount == (pk_maxhp / 3).min(pre_missing)
                    {
                        state.evidence[seat].record_ability(slot, Abilities::REGENERATOR);
                    }
                }
                if pk_maxhp > 0 {
                    cur_hp[seat] = cur_hp[seat]
                        .saturating_add(h.heal_amount)
                        .clamp(0, pk_maxhp);
                }
                if is_move_heal {
                    last_switched_in = None;
                }
            }
            Instruction::ChangeSideCondition(sc) => {
                let target = side_ref_to_seat(sc.side_ref);
                if snap.submitted_move[target].is_some() && sc.amount < 0 {
                    flags.seat_acted_signal[target] = true;
                } else if snap.submitted_move[1 - target].is_some() && sc.amount > 0 {
                    flags.seat_acted_signal[1 - target] = true;
                } else if snap.submitted_move[target].is_some() {
                    flags.seat_acted_signal[target] = true;
                }
            }
            Instruction::ChangeWeather(cw) => {
                // Attribute field changes to any acting seat submitting a Status move.
                for seat in 0..2usize {
                    if let Some((_, _, MoveCategory::Status, _, _)) = snap.submitted_move[seat] {
                        flags.seat_acted_signal[seat] = true;
                    }
                }
                if let Some(sw_seat) = last_switched_in {
                    let s_slot = cur_active[sw_seat];
                    let s_ab = {
                        let side = if sw_seat == 0 {
                            &state.inner.side_one
                        } else {
                            &state.inner.side_two
                        };
                        side.pokemon.pkmn[s_slot].base_ability
                    };
                    let matches_setter = matches!(
                        (cw.new_weather, s_ab),
                        (
                            Weather::SUN,
                            Abilities::DROUGHT | Abilities::ORICHALCUMPULSE
                        ) | (Weather::HARSHSUN, Abilities::DESOLATELAND)
                            | (Weather::RAIN, Abilities::DRIZZLE)
                            | (Weather::HEAVYRAIN, Abilities::PRIMORDIALSEA)
                            | (Weather::SAND, Abilities::SANDSTREAM)
                            | (Weather::SNOW | Weather::HAIL, Abilities::SNOWWARNING)
                    );
                    if matches_setter {
                        state.evidence[sw_seat].record_ability(s_slot, s_ab);
                    }
                }
            }
            Instruction::ChangeTerrain(ct) => {
                for seat in 0..2usize {
                    if let Some((_, _, MoveCategory::Status, _, _)) = snap.submitted_move[seat] {
                        flags.seat_acted_signal[seat] = true;
                    }
                }
                if let Some(sw_seat) = last_switched_in {
                    let s_slot = cur_active[sw_seat];
                    let s_ab = {
                        let side = if sw_seat == 0 {
                            &state.inner.side_one
                        } else {
                            &state.inner.side_two
                        };
                        side.pokemon.pkmn[s_slot].base_ability
                    };
                    let matches_setter = matches!(
                        (ct.new_terrain, s_ab),
                        (
                            Terrain::ELECTRICTERRAIN,
                            Abilities::ELECTRICSURGE | Abilities::HADRONENGINE
                        ) | (Terrain::GRASSYTERRAIN, Abilities::GRASSYSURGE)
                            | (Terrain::MISTYTERRAIN, Abilities::MISTYSURGE)
                            | (Terrain::PSYCHICTERRAIN, Abilities::PSYCHICSURGE)
                    );
                    if matches_setter {
                        state.evidence[sw_seat].record_ability(s_slot, s_ab);
                    }
                }
            }
            Instruction::ToggleTrickRoom(_) => {
                for seat in 0..2usize {
                    if let Some((_, _, MoveCategory::Status, _, _)) = snap.submitted_move[seat] {
                        flags.seat_acted_signal[seat] = true;
                    }
                }
            }
            Instruction::ToggleBatonPassing(t) => {
                let seat = side_ref_to_seat(t.side_ref);
                if snap.submitted_move[seat].is_some() {
                    flags.seat_acted_signal[seat] = true;
                }
            }
            Instruction::ToggleShedTailing(t) => {
                let seat = side_ref_to_seat(t.side_ref);
                if snap.submitted_move[seat].is_some() {
                    flags.seat_acted_signal[seat] = true;
                }
            }
            Instruction::SetFutureSight(fs) => {
                let seat = side_ref_to_seat(fs.side_ref);
                if snap.submitted_move[seat].is_some() {
                    flags.seat_acted_signal[seat] = true;
                }
            }
            Instruction::ChangeAbility(ca) => {
                let seat = side_ref_to_seat(ca.side_ref);
                let s_slot = cur_active[seat];
                let o_slot = cur_active[1 - seat];
                let prev_s_ab = cur_ability[seat];
                let o_base = {
                    let os = if seat == 0 {
                        &state.inner.side_two
                    } else {
                        &state.inner.side_one
                    };
                    os.pokemon.pkmn[o_slot].base_ability
                };
                // Only attribute Trace during its switch-in window when Trace copies the current
                // opponent ability (never on switch-out ability revert!).
                if last_switched_in == Some(seat) && prev_s_ab == Abilities::TRACE {
                    state.evidence[seat].record_ability(s_slot, Abilities::TRACE);
                    if cur_ability[1 - seat] == o_base {
                        state.evidence[1 - seat].record_ability(o_slot, o_base);
                    }
                }
                let next_i16 = (prev_s_ab as i16).wrapping_add(ca.ability_change);
                cur_ability[seat] = if next_i16 == cur_ability[1 - seat] as i16 {
                    cur_ability[1 - seat]
                } else {
                    let ss = if seat == 0 {
                        &state.inner.side_one
                    } else {
                        &state.inner.side_two
                    };
                    let base = ss.pokemon.pkmn[s_slot].base_ability;
                    if next_i16 == base as i16 {
                        base
                    } else {
                        Abilities::NONE
                    }
                };
            }
            Instruction::FormeChange(fc) => {
                let seat = side_ref_to_seat(fc.side_ref);
                let slot = cur_active[seat];
                let s_ab = {
                    let side = if seat == 0 {
                        &state.inner.side_one
                    } else {
                        &state.inner.side_two
                    };
                    side.pokemon.pkmn[slot].base_ability
                };
                if matches!(
                    s_ab,
                    Abilities::DISGUISE
                        | Abilities::ICEFACE
                        | Abilities::ZEROTOHERO
                        | Abilities::SCHOOLING
                        | Abilities::HUNGERSWITCH
                        | Abilities::GULPMISSILE
                ) {
                    state.evidence[seat].record_ability(slot, s_ab);
                }
            }
            Instruction::ChangeItem(ci) => {
                let target = side_ref_to_seat(ci.side_ref);
                let slot = cur_active[target];
                state.evidence[target].record_item_change(slot, ci.current_item, ci.new_item);
                if snap.submitted_move[1 - target].is_some() {
                    flags.seat_acted_signal[1 - target] = true;
                }
            }
            Instruction::SetLastUsedMove(lm) => {
                last_switched_in = None;
                let seat = side_ref_to_seat(lm.side_ref);
                match lm.last_used_move {
                    LastUsedMove::Move(_) => {
                        flags.saw_last_used_move[seat] = true;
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
    flags
}

fn reveal_submitted_moves_post_apply(
    state: &mut PokeState,
    snap: &PreStepSnapshot,
    flags: &WalkFlags,
) {
    for seat in 0..2usize {
        let Some((_mi, ch, cat, is_heal, _contact)) = snap.submitted_move[seat] else {
            continue;
        };
        let post_hp = {
            let side = if seat == 0 {
                &state.inner.side_one
            } else {
                &state.inner.side_two
            };
            side.pokemon.pkmn[snap.pre_active[seat]].hp
        };
        let ko_unacted = flags.ko_before_act[seat]
            || (post_hp <= 0 && !flags.saw_last_used_move[seat] && !flags.seat_acted_signal[seat]);
        let blocked_sleep = snap.pre_status[seat] == PokemonStatus::SLEEP
            && !flags.woke_up[seat]
            && ch != Choices::SLEEPTALK;
        let blocked_freeze = snap.pre_status[seat] == PokemonStatus::FREEZE && !flags.thawed[seat];
        let blocked_taunt = flags.taunted_before_act[seat] && cat == MoveCategory::Status;
        let blocked_heal = flags.healblocked_before_act[seat] && is_heal;
        let blocked_para_or_conf = (snap.pre_status[seat] == PokemonStatus::PARALYZE
            || snap.pre_confused[seat])
            && !flags.seat_acted_signal[seat];

        if !flags.paused_by_pivot[seat]
            && !flags.flinched[seat]
            && !flags.phased_before_act[seat]
            && !ko_unacted
            && !blocked_sleep
            && !blocked_freeze
            && !blocked_taunt
            && !blocked_heal
            && !blocked_para_or_conf
        {
            state.evidence[seat].record_move(snap.pre_active[seat], ch, None);
            state.evidence[seat].last_public_action = PublicLastAction::Move(ch);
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
            let snap = snapshot_pre_step(state, [mc0, mc1]);
            let flags = scan_instructions_pre_apply(state, &snap, &chosen.instruction_list);
            state.inner.apply_instructions(&chosen.instruction_list);
            reveal_submitted_moves_post_apply(state, &snap, &flags);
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
            reward: [0.0; 2],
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
                if let Some(it) = opp_ev.revealed_item[i] {
                    mix(it as i32 as u64 ^ 0x51A7);
                }
                if let Some(oit) = opp_ev.revealed_original_item[i] {
                    mix(oit as i32 as u64 ^ 0x7A15);
                }
                mix(u64::from(opp_ev.original_item_seen[i]) ^ 0x091A);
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

    fn potential(&self, _game: &PokeKernel, state: &PokeState, perspective_player: u8) -> f32 {
        let s0_hp: f32 = state
            .inner
            .side_one
            .pokemon
            .pkmn
            .iter()
            .map(|p| (p.hp.max(0) as f32) / (p.maxhp.max(1) as f32))
            .sum::<f32>()
            / 6.0;
        let s1_hp: f32 = state
            .inner
            .side_two
            .pokemon
            .pkmn
            .iter()
            .map(|p| (p.hp.max(0) as f32) / (p.maxhp.max(1) as f32))
            .sum::<f32>()
            / 6.0;
        let diff = if perspective_player == 0 {
            s0_hp - s1_hp
        } else {
            s1_hp - s0_hp
        };
        diff.clamp(-1.0, 1.0)
    }
}
