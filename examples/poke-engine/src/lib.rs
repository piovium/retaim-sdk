// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Clean-room MIT `poke-engine` (`gen9randombattle`) adapter for `retaim-sdk-core`.

pub mod baselines;
pub mod data;
pub mod determinizer;
pub mod encoder;
pub mod kernel;

pub use baselines::{Baseline, pick_action};
pub use data::{
    EXPECTED_RANDBATS_SPECIES, MISSING_POKE_ENGINE_ITEMS, RandbatsData, VOCAB_SIZE,
    base_randbat_species, forme_has_distinct_base_stats,
};
pub use determinizer::PokeDeterminizer;
pub use encoder::{CORE_TOKENS, CTX_TOKENS, GLOBAL_DIM, PRIV_DIM, PokeEncoder, TOKEN_FEAT_DIM};
pub use kernel::{
    ACTION_SPACE_SIZE, DEFAULT_MAX_TURNS, PokeKernel, PokeSpawner, PokeState, PublicLastAction,
    SideEvidence,
};

/// Shared test helper perturbing ALL opponent hidden state (unrevealed bench, EVs/roles,
/// `FormeChange` mons, `volatile_status_durations`, `switch_out_move_second_saved_move`,
/// and `last_used_move`) while preserving strictly public information.
pub fn perturb_hidden_for_test(
    game: &PokeKernel,
    st: &PokeState,
    seed: u64,
    observer: u8,
) -> PokeState {
    use poke_engine::choices::Choices;
    use poke_engine::state::LastUsedMove;
    use retaim_sdk_core::SplitMix64;

    let mut r = SplitMix64::new(seed);
    let mut out = st.clone();
    let opp = (1 - observer) as usize;
    let ev = &out.evidence[opp];
    let side = if opp == 0 {
        &mut out.inner.side_one
    } else {
        &mut out.inner.side_two
    };
    for (slot, pkmn) in side.pokemon.pkmn.iter_mut().enumerate() {
        if (ev.revealed_party_mask & (1 << slot)) == 0 {
            let spec = &game.data.species[r.gen_range(game.data.species.len())];
            *pkmn = game.data.sample_pokemon(spec, &[], &mut r);
        } else {
            let alive = pkmn.hp > 0;
            let hp_frac = if !alive {
                0.0
            } else {
                (((pkmn.hp.max(0) as f32) / (pkmn.maxhp.max(1) as f32)).clamp(0.0, 1.0) * 100.0)
                    .round()
                    .clamp(1.0, 100.0)
                    / 100.0
            };
            let cur_id = pkmn.id;
            let base_id = base_randbat_species(cur_id);
            let status = pkmn.status;
            let sleep_turns = pkmn.sleep_turns;
            let rest_turns = pkmn.rest_turns;
            let tera = pkmn.terastallized;
            let cur_types = pkmn.types;
            let req = ev.revealed_move_list(slot);
            let sp_i = game
                .data
                .by_name
                .get(&(base_id as i16))
                .copied()
                .unwrap_or_else(|| r.gen_range(game.data.species.len()));
            let mut rep = game.data.sample_pokemon_with_evidence(
                &game.data.species[sp_i],
                &req,
                ev.revealed_tera[slot],
                ev.revealed_ability[slot],
                ev.revealed_original_item[slot],
                &mut r,
            );
            rep.id = cur_id;
            if forme_has_distinct_base_stats(cur_id) {
                let (_, atk, def, spa, spd, spe) = rep.calculate_stats_from_base_stats();
                rep.attack = atk;
                rep.defense = def;
                rep.special_attack = spa;
                rep.special_defense = spd;
                rep.speed = spe;
            }
            rep.hp = if alive {
                ((rep.maxhp as f32) * hp_frac)
                    .round()
                    .clamp(1.0, rep.maxhp as f32) as i16
            } else {
                0
            };
            rep.status = status;
            rep.sleep_turns = sleep_turns;
            rep.rest_turns = rest_turns;
            rep.terastallized = tera;
            rep.types = cur_types;
            if let Some(t) = ev.revealed_tera[slot] {
                rep.tera_type = t;
            }
            if let Some(ab) = ev.revealed_ability[slot] {
                rep.ability = ab;
                rep.base_ability = ab;
            }
            if let Some(it) = ev.revealed_item[slot] {
                rep.item = it;
            }
            *pkmn = rep;
        }
    }
    if side.volatile_status_durations.confusion > 0 {
        side.volatile_status_durations.confusion = (1 + r.gen_range(4)) as i8;
    }
    if side.volatile_status_durations.lockedmove > 0 {
        side.volatile_status_durations.lockedmove = (1 + r.gen_range(2)) as i8;
    }
    if side.switch_out_move_second_saved_move != Choices::NONE {
        side.switch_out_move_second_saved_move = Choices::SPLASH;
    }
    side.last_used_move = LastUsedMove::None;
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use poke_engine::choices::Choices;
    use poke_engine::pokemon::PokemonName;
    use poke_engine::state::{LastUsedMove, PokemonStatus};
    use retaim_sdk_core::{
        Determinizer, GameKernel, MatchSpawner, ObserverEncoder, SplitMix64,
        assert_blind_invariance,
    };

    use super::*;

    fn assert_particles_serialize_equal(
        kernel: &PokeKernel,
        det: &PokeDeterminizer,
        st: &PokeState,
        observer: u8,
        seed: u64,
    ) {
        let pert = perturb_hidden_for_test(kernel, st, seed, observer);
        let (mut r_a, mut r_b) = (seed, seed);
        let (mut pa, mut pb) = (Vec::new(), Vec::new());
        det.sample_particles(kernel, st, observer, None, 4, &mut r_a, &mut pa);
        det.sample_particles(kernel, &pert, observer, None, 4, &mut r_b, &mut pb);
        for (w, (wa, wb)) in pa.iter().zip(pb.iter()).enumerate() {
            assert_eq!(
                wa.inner.serialize(),
                wb.inner.serialize(),
                "particle {w} serialized state leaked hidden info (observer={observer})"
            );
        }
    }

    #[test]
    fn randbats_data_covers_species_dense_vocab_and_missing_items() {
        let data = RandbatsData::load_default();
        assert_eq!(data.species.len(), EXPECTED_RANDBATS_SPECIES);
        assert!(
            data.vocab_used < VOCAB_SIZE,
            "vocab_used={}",
            data.vocab_used
        );
        assert_eq!(data.remapped_missing_items, 7);
    }

    #[test]
    fn poke_encoder_and_determinizer_serialize_blind_invariant() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let encoder = PokeEncoder::new();
        let det = PokeDeterminizer;
        let spawner = PokeSpawner;

        for g in 0..24u64 {
            let mut st = spawner.spawn(&kernel, 0x7777_0000_u64 ^ g, 0, g as usize);
            let mut r = SplitMix64::new(0x8888_0000_u64 ^ g);
            for _ in 0..(2 + r.gen_range(10)) {
                if kernel.is_terminal(&st) {
                    break;
                }
                let a0 = pick_action(Baseline::Random, &kernel, &st, 0, &mut r.0);
                let a1 = pick_action(Baseline::Random, &kernel, &st, 1, &mut r.0);
                kernel.step_joint(&mut st, [a0, a1], &mut r.0);
            }
            for obs in [0u8, 1u8] {
                let seed = 0x9999_0000_u64 ^ (g * 2 + obs as u64);
                assert_blind_invariance(
                    &kernel,
                    &encoder,
                    &det,
                    &st,
                    obs,
                    None,
                    |k, s, sd| perturb_hidden_for_test(k, s, sd, obs),
                    seed,
                );
                assert_particles_serialize_equal(&kernel, &det, &st, obs, seed);
            }
        }
    }

    #[test]
    fn determinizer_sanitizes_forme_change_pivot_saved_move_and_durations() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let det = PokeDeterminizer;
        let mut r = SplitMix64::new(42);
        let t0 = data.sample_team(&mut r);
        let mut t1 = data.sample_team(&mut r);
        // Force a FormeChange mon + distinct secret move/duration/saved move on side_two.
        t1[0].id = PokemonName::PALAFINHERO;
        let (_, atk, def, spa, spd, spe) = t1[0].calculate_stats_from_base_stats();
        t1[0].attack = atk;
        t1[0].defense = def;
        t1[0].special_attack = spa;
        t1[0].special_defense = spd;
        t1[0].speed = spe;
        let mut st = PokeState::from_teams(t0, t1, DEFAULT_MAX_TURNS);
        st.inner.side_two.switch_out_move_second_saved_move = Choices::EARTHQUAKE;
        st.inner.side_two.volatile_status_durations.confusion = 4;
        st.inner.side_two.volatile_status_durations.lockedmove = 3;
        st.inner.side_two.last_used_move =
            LastUsedMove::Move(poke_engine::state::PokemonMoveIndex::M2);
        assert_particles_serialize_equal(&kernel, &det, &st, 0, 12345);
    }

    #[test]
    fn expectiminimax_d2_is_seat_symmetric_on_mirrored_state() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let mut r = SplitMix64::new(2026);
        let t0 = data.sample_team(&mut r);
        let t1 = data.sample_team(&mut r);
        let st_a = PokeState::from_teams(t0.clone(), t1.clone(), DEFAULT_MAX_TURNS);
        let st_b = PokeState::from_teams(t1, t0, DEFAULT_MAX_TURNS);
        let mut rng_a = 1u64;
        let mut rng_b = 1u64;
        let a0 = pick_action(
            Baseline::OracleExpectiminimaxD2,
            &kernel,
            &st_a,
            0,
            &mut rng_a,
        );
        let a1 = pick_action(
            Baseline::OracleExpectiminimaxD2,
            &kernel,
            &st_b,
            1,
            &mut rng_b,
        );
        assert_eq!(
            a0, a1,
            "OracleExpectiminimaxD2 broke seat symmetry: {a0} vs {a1}"
        );
    }

    #[test]
    fn sleeping_pokemon_does_not_reveal_unexecuted_move() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let mut r = SplitMix64::new(7);
        let t0 = data.sample_team(&mut r);
        let mut t1 = data.sample_team(&mut r);
        t1[0].status = PokemonStatus::SLEEP;
        t1[0].sleep_turns = 0;
        let mut st = PokeState::from_teams(t0, t1, DEFAULT_MAX_TURNS);
        st.inner.side_two.pokemon.pkmn[0].moves.m0 = data.make_move(Choices::EARTHQUAKE);
        // Move 0 on sleeping side_two (sleep_turns=0 cannot wake on first turn) must not leak!
        kernel.step_joint(&mut st, [0, 0], &mut r.0);
        if st.inner.side_two.pokemon.pkmn[0].status == PokemonStatus::SLEEP {
            assert!(
                !st.evidence[1]
                    .revealed_move_list(0)
                    .contains(&Choices::EARTHQUAKE),
                "unexecuted move leaked while asleep"
            );
        }
    }

    #[test]
    fn item_and_ability_triggers_narrow_evidence_and_legacy_encoder_masks_opp_ability() {
        use poke_engine::engine::abilities::Abilities;
        use poke_engine::engine::items::Items;

        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let det = PokeDeterminizer;
        let mut r = SplitMix64::new(777);

        let mut t0 = data.sample_team(&mut r);
        let mut t1 = data.sample_team(&mut r);
        t1[0].item = Items::AIRBALLOON;
        t0[0].moves.m0 = data.make_move(Choices::KNOCKOFF);
        let mut st = PokeState::from_teams(t0, t1, DEFAULT_MAX_TURNS);
        assert_eq!(st.evidence[1].revealed_item[0], Some(Items::AIRBALLOON));
        assert_eq!(
            st.evidence[1].revealed_original_item[0],
            Some(Items::AIRBALLOON)
        );

        let mut rng = 42u64;
        kernel.step_joint(&mut st, [0, 14], &mut rng);
        if st.inner.side_two.pokemon.pkmn[0].hp > 0
            && st.inner.side_two.pokemon.pkmn[0].item == Items::NONE
        {
            assert_eq!(st.evidence[1].revealed_item[0], Some(Items::NONE));
            assert_eq!(
                st.evidence[1].revealed_original_item[0],
                Some(Items::AIRBALLOON)
            );
            let mut parts = Vec::new();
            det.sample_particles(&kernel, &st, 0, None, 4, &mut rng, &mut parts);
            for w in &parts {
                assert_eq!(
                    w.inner.side_two.pokemon.pkmn[0].item,
                    Items::NONE,
                    "determinizer must preserve knocked-off Items::NONE"
                );
            }
        }

        let mut t2 = data.sample_team(&mut r);
        let mut t3 = data.sample_team(&mut r);
        t2[0].moves.m0 = data.make_move(Choices::PROTECT);
        t3[0].item = Items::LEFTOVERS;
        t3[0].hp = (t3[0].maxhp / 2).max(1);
        t3[0].ability = Abilities::INTIMIDATE;
        t3[0].base_ability = Abilities::INTIMIDATE;
        t3[0].moves.m0 = data.make_move(Choices::SPLASH);
        let mut st_trig = PokeState::from_teams(t2, t3, DEFAULT_MAX_TURNS);
        st_trig.evidence[1].record_ability(0, Abilities::INTIMIDATE);
        st_trig.evidence[1].record_observed_item(0, Items::LEFTOVERS);

        // Regression guard (m3): a NONE-item mon tricked an item later must not latch the
        // tricked item as its original item.
        let mut ev_none = SideEvidence::new_initial();
        ev_none.record_item_change(0, Items::NONE, Items::LEFTOVERS);
        ev_none.record_observed_item(0, Items::LEFTOVERS);
        assert_eq!(ev_none.revealed_item[0], Some(Items::LEFTOVERS));
        assert_eq!(ev_none.revealed_original_item[0], None);
        assert!(ev_none.original_item_seen[0]);

        let enc_new = PokeEncoder::new();
        let enc_leg = PokeEncoder::legacy_no_opp_ability();
        let layout = enc_new.layout();
        let mut obs_n = vec![0.0f32; layout.obs_f32_dim()];
        let mut tok_n = vec![0i32; layout.num_tokens()];
        let mut msk_n = vec![0.0f32; layout.action_dim];
        let mut obs_l = vec![0.0f32; layout.obs_f32_dim()];
        let mut tok_l = vec![0i32; layout.num_tokens()];
        let mut msk_l = vec![0.0f32; layout.action_dim];
        enc_new.encode_public(&kernel, &st_trig, 0, &mut obs_n, &mut tok_n, &mut msk_n);
        enc_leg.encode_public(&kernel, &st_trig, 0, &mut obs_l, &mut tok_l, &mut msk_l);

        assert_eq!(obs_n[GLOBAL_DIM + 6 * TOKEN_FEAT_DIM + 46], 1.0);
        assert_eq!(obs_l[GLOBAL_DIM + 6 * TOKEN_FEAT_DIM + 46], 0.0);
        assert!(tok_n[CORE_TOKENS + 32] > 0);
        assert_eq!(tok_l[CORE_TOKENS + 32], 0);
    }

    #[test]
    fn poke_blind_invariance_stress_200_mid_battle_views() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let encoder = PokeEncoder::new();
        let det = PokeDeterminizer;
        let spawner = PokeSpawner;

        let mut checks = 0usize;
        for g in 0..100u64 {
            let mut st = spawner.spawn(&kernel, 0xBEEF_0000_u64 ^ g, 0, g as usize);
            let mut r = SplitMix64::new(0xCAFE_0000_u64 ^ g);
            for _ in 0..(1 + r.gen_range(12)) {
                if kernel.is_terminal(&st) {
                    break;
                }
                let a0 = pick_action(Baseline::Random, &kernel, &st, 0, &mut r.0);
                let a1 = pick_action(Baseline::Random, &kernel, &st, 1, &mut r.0);
                kernel.step_joint(&mut st, [a0, a1], &mut r.0);
            }
            for obs in [0u8, 1u8] {
                let seed = 0xD00D_0000_u64 ^ (g * 2 + obs as u64);
                assert_blind_invariance(
                    &kernel,
                    &encoder,
                    &det,
                    &st,
                    obs,
                    None,
                    |k, s, sd| perturb_hidden_for_test(k, s, sd, obs),
                    seed,
                );
                assert_particles_serialize_equal(&kernel, &det, &st, obs, seed);
                checks += 1;
            }
        }
        assert_eq!(checks, 200);
    }

    #[test]
    fn sleep_wakeup_and_repeated_move_reveal_cleanly() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let mut r = SplitMix64::new(101);
        let mut t0 = data.sample_team(&mut r);
        let mut t1 = data.sample_team(&mut r);
        // Make t0 tanky using Splash and slower so it cannot KO or flinch t1.
        t0[0].hp = 999;
        t0[0].maxhp = 999;
        t0[0].speed = 10;
        t0[0].moves.m0 = data.make_move(Choices::SPLASH);
        t1[0].hp = 999;
        t1[0].maxhp = 999;
        t1[0].speed = 200;
        t1[0].status = PokemonStatus::SLEEP;
        t1[0].sleep_turns = 4; // Guaranteed wake in Gen 9 (MAX_SLEEP_TURNS = 4).
        t1[0].rest_turns = 0;
        t1[0].moves.m0 = data.make_move(Choices::EARTHQUAKE);
        let mut st = PokeState::from_teams(t0, t1, DEFAULT_MAX_TURNS);
        kernel.step_joint(&mut st, [0, 0], &mut r.0);
        assert_eq!(
            st.inner.side_two.pokemon.pkmn[0].status,
            PokemonStatus::NONE
        );
        assert!(
            st.evidence[1]
                .revealed_move_list(0)
                .contains(&Choices::EARTHQUAKE),
            "waking up and executing Earthquake must reveal it"
        );
        assert_eq!(
            st.evidence[1].last_public_action,
            PublicLastAction::Move(Choices::EARTHQUAKE)
        );
        // Second consecutive identical move (poke-engine omits SetLastUsedMove).
        st.evidence[1].last_public_action = PublicLastAction::None;
        kernel.step_joint(&mut st, [0, 0], &mut r.0);
        assert_eq!(
            st.evidence[1].last_public_action,
            PublicLastAction::Move(Choices::EARTHQUAKE),
            "repeated Earthquake must continue updating last_public_action"
        );
    }

    #[test]
    fn fast_vs_slow_pivot_revelation() {
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), DEFAULT_MAX_TURNS);
        let mut r = SplitMix64::new(202);
        let mut t0 = data.sample_team(&mut r);
        let mut t1 = data.sample_team(&mut r);
        t0[0].hp = 999;
        t0[0].maxhp = 999;
        t0[0].moves.m0 = data.make_move(Choices::UTURN);
        t0[1].hp = 500;
        t0[1].maxhp = 500;
        t1[0].hp = 999;
        t1[0].maxhp = 999;
        t1[0].status = PokemonStatus::NONE;
        t1[0].moves.m0 = data.make_move(Choices::EARTHQUAKE);
        t0[0].ability = poke_engine::engine::abilities::Abilities::NONE;
        t1[0].ability = poke_engine::engine::abilities::Abilities::NONE;

        // Fast U-turn pauses slower opponent's queued move.
        t0[0].speed = 400;
        t1[0].speed = 50;
        let mut st_fast = PokeState::from_teams(t0.clone(), t1.clone(), DEFAULT_MAX_TURNS);
        kernel.step_joint(&mut st_fast, [0, 0], &mut r.0);
        assert!(st_fast.inner.side_one.force_switch);
        assert!(
            !st_fast.evidence[1]
                .revealed_move_list(0)
                .contains(&Choices::EARTHQUAKE),
            "fast pivot must suppress slower opponent's paused move"
        );

        // Slow U-turn must NOT suppress faster opponent's executed move.
        t0[0].speed = 50;
        t1[0].speed = 400;
        let mut st_slow = PokeState::from_teams(t0, t1, DEFAULT_MAX_TURNS);
        kernel.step_joint(&mut st_slow, [0, 0], &mut r.0);
        assert!(st_slow.inner.side_one.force_switch);
        assert!(
            st_slow.evidence[1]
                .revealed_move_list(0)
                .contains(&Choices::EARTHQUAKE),
            "slow pivot must NOT suppress faster opponent's executed move"
        );
    }

    #[test]
    fn sm_so_ismcts_is_blind_invariant_on_poke_engine() {
        use retaim_sdk_core::ObserverEncoder;
        use retaim_sdk_search::{EvalOutput, SearchEvaluator, SmMctsConfig, SmSoIsmcts};

        struct DummyPublicEval;
        impl SearchEvaluator<PokeKernel> for DummyPublicEval {
            fn evaluate(&self, game: &PokeKernel, state: &PokeState) -> EvalOutput {
                let enc = PokeEncoder::new();
                let lay = enc.layout();
                let mut ob0 = vec![0.0f32; lay.obs_f32_dim()];
                let mut tk0 = vec![0i32; lay.num_tokens()];
                let mut mk0 = vec![0.0f32; lay.action_dim];
                let mut ob1 = vec![0.0f32; lay.obs_f32_dim()];
                let mut tk1 = vec![0i32; lay.num_tokens()];
                let mut mk1 = vec![0.0f32; lay.action_dim];
                enc.encode_public(game, state, 0, &mut ob0, &mut tk0, &mut mk0);
                enc.encode_public(game, state, 1, &mut ob1, &mut tk1, &mut mk1);
                let s0: f32 = ob0.iter().sum::<f32>() * 0.001;
                let s1: f32 = ob1.iter().sum::<f32>() * 0.001;
                EvalOutput {
                    p0_logits: (0..lay.action_dim).map(|i| s0 + i as f32 * 0.01).collect(),
                    p1_logits: (0..lay.action_dim).map(|i| s1 + i as f32 * 0.01).collect(),
                    v0: (s0 - s1).clamp(-1.0, 1.0),
                }
            }
        }

        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data, DEFAULT_MAX_TURNS);
        let det = PokeDeterminizer;
        let spawner = PokeSpawner;
        let ev = DummyPublicEval;
        let cfg = SmMctsConfig::default();

        let mut st = spawner.spawn(&kernel, 0xABCD_1234, 0, 0);
        let mut r = SplitMix64::new(55);
        for _ in 0..4 {
            if kernel.is_terminal(&st) {
                break;
            }
            let a0 = pick_action(Baseline::Random, &kernel, &st, 0, &mut r.0);
            let a1 = pick_action(Baseline::Random, &kernel, &st, 1, &mut r.0);
            kernel.step_joint(&mut st, [a0, a1], &mut r.0);
        }
        for obs in [0u8, 1u8] {
            let pert = perturb_hidden_for_test(&kernel, &st, 777 + obs as u64, obs);
            let mut rng_a = 999u64;
            let mut rng_b = 999u64;
            let res_a =
                SmSoIsmcts::search(&kernel, &det, &ev, &st, obs, None, 3, 4, &cfg, &mut rng_a);
            let res_b =
                SmSoIsmcts::search(&kernel, &det, &ev, &pert, obs, None, 3, 4, &cfg, &mut rng_b);
            assert_eq!(res_a.0, res_b.0, "best_action leaked (obs={obs})");
            assert_eq!(res_a.1, res_b.1, "pooled_probs leaked (obs={obs})");
            assert_eq!(
                res_a.2.to_bits(),
                res_b.2.to_bits(),
                "root_v leaked (obs={obs})"
            );
        }
    }
}
