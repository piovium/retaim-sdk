// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Single-player stochastic POMDP adapter for *Slay the Spire* via `sts_lightspeed` (C++17 FFI).
//!
//! Demonstrates:
//! - `TurnMode::SinglePlayer` with dense step rewards (`hp_delta / max_hp`),
//! - Strictly order-invariant public draw-pile multiset encoding (zero hidden-order leak),
//! - Privileged critic features exposing top-8 upcoming draw-pile cards,
//! - Safe C++17 FFI ownership (`Drop` + `Clone` + race-free vendored `BattleContext`),
//! - Full compatibility with `BatchEnv`, `SmSoIsmcts`, `assert_blind_invariance`,
//!   and `retaim-sdk-infer`'s `PlainCoreCtxEvaluator`.

use std::ptr::NonNull;

use retaim_sdk_core::{
    Determinizer, GameKernel, MatchSpawner, ObsLayout, ObserverEncoder, SplitMix64, StepInfo,
    TurnMode,
};
use retaim_sdk_search::{EvalOutput, SearchEvaluator};

pub const STS_GLOBAL_DIM: usize = 32;
pub const STS_CORE_TOKENS: usize = 16;
pub const STS_CTX_TOKENS: usize = 24;
pub const STS_TOKEN_FEAT_DIM: usize = 16;
pub const STS_VOCAB_SIZE: usize = 768;
pub const STS_PRIV_DIM: usize = 16;
pub const STS_ACTION_DIM: usize = 76;
pub const STS_NUM_ENCOUNTERS: i32 = 7;

#[repr(C)]
struct StsBattle {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn sts_bc_create(seed: u64, encounter_idx: i32, ascension: i32) -> *mut StsBattle;
    fn sts_bc_clone(src: *const StsBattle) -> *mut StsBattle;
    fn sts_bc_destroy(bc: *mut StsBattle);
    fn sts_bc_is_terminal(bc: *const StsBattle) -> i32;
    fn sts_bc_outcome(bc: *const StsBattle) -> i32;
    fn sts_bc_player_hp_frac(bc: *const StsBattle) -> f32;
    fn sts_bc_enemy_hp_frac(bc: *const StsBattle) -> f32;
    fn sts_bc_player_max_hp(bc: *const StsBattle) -> i32;
    fn sts_bc_player_block(bc: *const StsBattle) -> i32;
    fn sts_bc_player_energy(bc: *const StsBattle) -> i32;
    fn sts_bc_incoming_damage(bc: *const StsBattle) -> i32;
    fn sts_bc_legal_mask(bc: *const StsBattle, out_mask: *mut f32) -> i32;
    fn sts_bc_step(bc: *mut StsBattle, action: i32, step_seed: u64, out_hp_delta: *mut f32) -> i32;
    fn sts_bc_encode_public(
        bc: *const StsBattle,
        out_obs_f32: *mut f32,
        out_token_ids: *mut i32,
        out_action_mask: *mut f32,
    ) -> i32;
    fn sts_bc_encode_privileged(bc: *const StsBattle, out_priv_f32: *mut f32);
    fn sts_bc_public_hash(bc: *const StsBattle) -> u64;
    fn sts_bc_determinize_hidden(bc: *mut StsBattle, seed: u64);
}

/// Safe owning handle around a heap-allocated `sts::BattleContext`.
///
/// Thread safety: our vendored `sts_lightspeed` patches out the only non-atomic global
/// write (`BattleContext::sum`), and `g_debug_bc` is `thread_local`. Every `StsState`
/// owns an exclusive `sts::BattleContext`.
pub struct StsState {
    ptr: NonNull<StsBattle>,
}

unsafe impl Send for StsState {}
unsafe impl Sync for StsState {}

impl StsState {
    pub fn new(seed: u64, encounter_idx: i32, ascension: i32) -> Self {
        let raw = unsafe { sts_bc_create(seed, encounter_idx, ascension) };
        let ptr = NonNull::new(raw).expect("sts_bc_create returned null");
        Self { ptr }
    }

    pub fn outcome(&self) -> i32 {
        unsafe { sts_bc_outcome(self.ptr.as_ptr()) }
    }

    pub fn player_hp_frac(&self) -> f32 {
        unsafe { sts_bc_player_hp_frac(self.ptr.as_ptr()) }
    }

    pub fn enemy_hp_frac(&self) -> f32 {
        unsafe { sts_bc_enemy_hp_frac(self.ptr.as_ptr()) }
    }

    pub fn player_max_hp(&self) -> i32 {
        unsafe { sts_bc_player_max_hp(self.ptr.as_ptr()) }
    }

    pub fn player_block(&self) -> i32 {
        unsafe { sts_bc_player_block(self.ptr.as_ptr()) }
    }

    pub fn player_energy(&self) -> i32 {
        unsafe { sts_bc_player_energy(self.ptr.as_ptr()) }
    }

    pub fn incoming_damage(&self) -> i32 {
        unsafe { sts_bc_incoming_damage(self.ptr.as_ptr()) }
    }

    pub fn determinize_hidden(&mut self, seed: u64) {
        unsafe { sts_bc_determinize_hidden(self.ptr.as_ptr(), seed) };
    }
}

impl Clone for StsState {
    fn clone(&self) -> Self {
        let raw = unsafe { sts_bc_clone(self.ptr.as_ptr()) };
        let ptr = NonNull::new(raw).expect("sts_bc_clone returned null");
        Self { ptr }
    }

    fn clone_from(&mut self, source: &Self) {
        let raw = unsafe { sts_bc_clone(source.ptr.as_ptr()) };
        let new_ptr = NonNull::new(raw).expect("sts_bc_clone returned null");
        let old_ptr = std::mem::replace(&mut self.ptr, new_ptr);
        unsafe { sts_bc_destroy(old_ptr.as_ptr()) };
    }
}

impl Drop for StsState {
    fn drop(&mut self) {
        unsafe { sts_bc_destroy(self.ptr.as_ptr()) };
    }
}

/// Single-player *Slay the Spire* combat kernel.
#[derive(Clone, Copy, Debug, Default)]
pub struct StsKernel {
    pub ascension: i32,
}

impl GameKernel for StsKernel {
    type State = StsState;

    fn num_players(&self) -> u8 {
        1
    }

    fn turn_mode(&self) -> TurnMode {
        TurnMode::SinglePlayer
    }

    fn action_space_size(&self) -> usize {
        STS_ACTION_DIM
    }

    fn active_actors(&self, state: &Self::State) -> u8 {
        if self.is_terminal(state) { 0 } else { 0b01 }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        unsafe { sts_bc_is_terminal(state.ptr.as_ptr()) != 0 }
    }

    fn terminal_value(&self, state: &Self::State, _perspective_player: u8) -> f32 {
        match state.outcome() {
            1 => 0.2 + 0.8 * state.player_hp_frac().clamp(0.0, 1.0),
            2 => -1.0,
            _ => 0.0,
        }
    }

    fn legal_mask_into(&self, state: &Self::State, player: u8, out_mask: &mut [f32]) -> usize {
        assert!(out_mask.len() >= STS_ACTION_DIM);
        if player != 0 {
            out_mask[..STS_ACTION_DIM].fill(0.0);
            return 0;
        }
        unsafe { sts_bc_legal_mask(state.ptr.as_ptr(), out_mask.as_mut_ptr()) as usize }
    }

    fn step_joint(&self, state: &mut Self::State, actions: [usize; 2], rng: &mut u64) -> StepInfo {
        let mut s = SplitMix64::new(*rng);
        let step_seed = s.next_u64();
        *rng = s.next_u64();
        let mut hp_delta = 0.0f32;
        let max_hp = state.player_max_hp().max(1) as f32;
        let _outcome = unsafe {
            sts_bc_step(
                state.ptr.as_ptr(),
                actions[0] as i32,
                step_seed,
                &mut hp_delta,
            )
        };
        // Dense step reward ONLY — BatchEnv and SmSoIsmcts add `gamma * auto_disc * terminal_value`.
        let dense = (hp_delta / max_hp).clamp(-0.5, 0.5) * 0.25;
        StepInfo {
            stochastic: true,
            truncated: false,
            reward: [dense, 0.0],
        }
    }

    fn public_infoset_hash(&self, state: &Self::State, _observer: u8) -> Option<u64> {
        Some(unsafe { sts_bc_public_hash(state.ptr.as_ptr()) })
    }
}

/// Strictly order-invariant public encoder + top-8 privileged draw-pile critic encoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct StsEncoder;

impl StsEncoder {
    pub const fn obs_layout() -> ObsLayout {
        ObsLayout {
            global_dim: STS_GLOBAL_DIM,
            core_tokens: STS_CORE_TOKENS,
            ctx_tokens: STS_CTX_TOKENS,
            token_feat_dim: STS_TOKEN_FEAT_DIM,
            vocab_size: STS_VOCAB_SIZE,
            priv_dim: STS_PRIV_DIM,
            action_dim: STS_ACTION_DIM,
            belief_dim: 0,
        }
    }
}

impl ObserverEncoder<StsKernel> for StsEncoder {
    fn layout(&self) -> ObsLayout {
        Self::obs_layout()
    }

    fn encode_public(
        &self,
        _game: &StsKernel,
        state: &StsState,
        _observer: u8,
        obs_f32: &mut [f32],
        token_ids: &mut [i32],
        action_mask: &mut [f32],
    ) -> usize {
        let lay = Self::obs_layout();
        assert!(obs_f32.len() >= lay.obs_f32_dim());
        assert!(token_ids.len() >= lay.num_tokens());
        assert!(action_mask.len() >= lay.action_dim);
        unsafe {
            sts_bc_encode_public(
                state.ptr.as_ptr(),
                obs_f32.as_mut_ptr(),
                token_ids.as_mut_ptr(),
                action_mask.as_mut_ptr(),
            ) as usize
        }
    }

    fn encode_privileged(
        &self,
        _game: &StsKernel,
        state: &StsState,
        _observer: u8,
        priv_f32: &mut [f32],
    ) {
        assert!(priv_f32.len() >= STS_PRIV_DIM);
        unsafe { sts_bc_encode_privileged(state.ptr.as_ptr(), priv_f32.as_mut_ptr()) };
    }
}

/// Spawns diverse Act-1 Ironclad encounters across seeds.
#[derive(Clone, Copy, Debug, Default)]
pub struct StsSpawner {
    pub ascension: i32,
}

impl MatchSpawner<StsKernel> for StsSpawner {
    fn spawn(&self, _game: &StsKernel, seed: u64, slot_idx: usize, episode_idx: usize) -> StsState {
        let mut s = SplitMix64::new(seed ^ (slot_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let combat_seed = s.next_u64() ^ (episode_idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let enc_idx = ((slot_idx + episode_idx) % (STS_NUM_ENCOUNTERS as usize)) as i32;
        StsState::new(combat_seed, enc_idx, self.ascension)
    }
}

/// Hidden draw-pile-order & future-RNG determinizer preserving the exact public card multiset.
#[derive(Clone, Copy, Debug, Default)]
pub struct StsDeterminizer;

impl Determinizer<StsKernel> for StsDeterminizer {
    type Evidence = ();

    fn sample_particles(
        &self,
        _game: &StsKernel,
        public_state: &StsState,
        _observer: u8,
        _evidence: Option<&Self::Evidence>,
        k: usize,
        rng: &mut u64,
        out: &mut Vec<StsState>,
    ) {
        out.clear();
        let mut s = SplitMix64::new(*rng);
        for _ in 0..k {
            let mut w = public_state.clone();
            w.determinize_hidden(s.next_u64());
            out.push(w);
        }
        *rng = s.next_u64();
    }
}

/// Zero-cheat leaf evaluator combining player/enemy HP balance, block vs incoming damage, and energy.
#[derive(Clone, Copy, Debug, Default)]
pub struct StsHeuristicEvaluator;

impl SearchEvaluator<StsKernel> for StsHeuristicEvaluator {
    fn evaluate(&self, game: &StsKernel, state: &StsState) -> EvalOutput {
        let mut mask = [0.0f32; STS_ACTION_DIM];
        game.legal_mask_into(state, 0, &mut mask);
        let mut logits = vec![-1e9f32; STS_ACTION_DIM];
        let need_block = (state.incoming_damage() - state.player_block()).max(0);
        for (a, &m) in mask.iter().enumerate() {
            if m > 0.5 {
                logits[a] = if a == 75 {
                    if state.player_energy() == 0 {
                        0.5
                    } else {
                        -1.5
                    }
                } else if a < 50 {
                    // Slight preference for spending energy actively and blocking when threatened.
                    if need_block > 0 { 0.4 } else { 0.3 }
                } else if a < 60 {
                    0.2
                } else {
                    -0.3 // conserve potions unless needed
                };
            }
        }
        let v0 = if game.is_terminal(state) {
            game.terminal_value(state, 0)
        } else {
            let hp_adv = state.player_hp_frac() - state.enemy_hp_frac();
            let danger = (need_block as f32 / 40.0).min(0.6);
            (hp_adv * 0.7 - danger * 0.4).clamp(-0.95, 0.95)
        };
        EvalOutput {
            p0_logits: logits,
            p1_logits: Vec::new(),
            v0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_sdk_core::{BatchEnv, StepBuffers, assert_blind_invariance};
    use retaim_sdk_infer::{
        ARCH_PLAIN_CORE_CTX, PlainCoreCtxConfig, PlainCoreCtxEvaluator, PlainCoreCtxNet,
        SDK_CHECKPOINT_FORMAT,
    };
    use retaim_sdk_search::{SmMctsConfig, SmSoIsmcts};
    use safetensors::Dtype;
    use safetensors::tensor::{TensorView, serialize};
    use std::collections::HashMap;

    fn synthetic_safetensors(lay: ObsLayout) -> Vec<u8> {
        let cfg = PlainCoreCtxConfig {
            global_dim: lay.global_dim,
            core_tokens: lay.core_tokens,
            ctx_tokens: lay.ctx_tokens,
            token_feat_dim: lay.token_feat_dim,
            vocab_size: lay.vocab_size,
            priv_dim: lay.priv_dim,
            action_dim: lay.action_dim,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            ffn_mult: 2,
            hl_bins: 31,
            hl_sigma_ratio: 0.75,
            radial_soft_cap: 0.0,
            qk_norm: true,
            peri_ln: true,
        };
        let d = cfg.d_model;
        let hd = d / cfg.n_heads;
        let ffn = d * cfg.ffn_mult;
        let num_tok = cfg.num_tokens();
        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut add = |name: &str, shape: Vec<usize>, val: f32| {
            let n: usize = shape.iter().product();
            owned.push((name.to_string(), shape, vec![val; n]));
        };
        add("token_emb.weight", vec![cfg.vocab_size, d], 0.01);
        add("token_fc.weight", vec![d, cfg.token_feat_dim], 0.01);
        add("token_fc.bias", vec![d], 0.0);
        add("pos_emb", vec![1, num_tok, d], 0.0);
        add("global_fc.weight", vec![d, cfg.global_dim], 0.01);
        add("global_fc.bias", vec![d], 0.0);
        add("embed_norm.weight", vec![d], 1.0);
        add("blocks.0.cross_norm_q.weight", vec![d], 1.0);
        add("blocks.0.cross_norm_kv.weight", vec![d], 1.0);
        add("blocks.0.cross_q.weight", vec![d, d], 0.01);
        add("blocks.0.cross_kv.weight", vec![2 * d, d], 0.01);
        add("blocks.0.cross_o.weight", vec![d, d], 0.01);
        add("blocks.0.cross_q_norm.weight", vec![hd], 1.0);
        add("blocks.0.cross_k_norm.weight", vec![hd], 1.0);
        add("blocks.0.cross_post_norm.weight", vec![d], 0.5);
        add("blocks.0.self_norm.weight", vec![d], 1.0);
        add("blocks.0.qkv.weight", vec![3 * d, d], 0.01);
        add("blocks.0.o_proj.weight", vec![d, d], 0.01);
        add("blocks.0.self_q_norm.weight", vec![hd], 1.0);
        add("blocks.0.self_k_norm.weight", vec![hd], 1.0);
        add("blocks.0.self_post_norm.weight", vec![d], 0.5);
        add("blocks.0.ffn_norm.weight", vec![d], 1.0);
        add("blocks.0.relu_fc1.weight", vec![ffn, d], 0.01);
        add("blocks.0.relu_fc2.weight", vec![d, ffn], 0.01);
        add("blocks.0.ffn_post_norm.weight", vec![d], 0.5);
        add("actor_norm.weight", vec![d], 1.0);
        add("actor_fc1.weight", vec![d, d], 0.01);
        add("actor_fc1.bias", vec![d], 0.0);
        add("actor_fc2.weight", vec![d, d], 0.01);
        add("actor_fc2.bias", vec![d], 0.0);
        add("policy_head.weight", vec![cfg.action_dim, d], 0.01);
        add("policy_head.bias", vec![cfg.action_dim], 0.0);
        add("value_hl.weight", vec![cfg.hl_bins, d], 0.01);
        add("value_hl.bias", vec![cfg.hl_bins], 0.0);
        add("priv_fc.weight", vec![d, cfg.priv_dim], 0.01);
        add("priv_fc.bias", vec![d], 0.0);
        add("critic_norm.weight", vec![d], 1.0);
        add("critic_fc1.weight", vec![d, d], 0.01);
        add("critic_fc1.bias", vec![d], 0.0);
        add("critic_fc2.weight", vec![d, d], 0.01);
        add("critic_fc2.bias", vec![d], 0.0);
        add("critic_hl.weight", vec![cfg.hl_bins, d], 0.01);
        add("critic_hl.bias", vec![cfg.hl_bins], 0.0);

        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(name, shape, data)| {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
                };
                (
                    name.as_str(),
                    TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let cfg_json = serde_json::json!({
            "global_dim": cfg.global_dim,
            "core_tokens": cfg.core_tokens,
            "ctx_tokens": cfg.ctx_tokens,
            "token_feat_dim": cfg.token_feat_dim,
            "vocab_size": cfg.vocab_size,
            "priv_dim": cfg.priv_dim,
            "action_dim": cfg.action_dim,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
            "ffn_mult": cfg.ffn_mult,
            "hl_bins": cfg.hl_bins,
            "hl_sigma_ratio": cfg.hl_sigma_ratio,
            "radial_soft_cap": cfg.radial_soft_cap,
            "qk_norm": cfg.qk_norm,
            "peri_ln": cfg.peri_ln,
        });
        let mut meta = HashMap::new();
        meta.insert("sdk_format".into(), SDK_CHECKPOINT_FORMAT.into());
        meta.insert("arch".into(), ARCH_PLAIN_CORE_CTX.into());
        meta.insert("config_json".into(), cfg_json.to_string());
        serialize(views, Some(meta)).expect("serialize synthetic safetensors")
    }

    #[test]
    fn test_sts_blind_invariance() {
        let game = StsKernel::default();
        let enc = StsEncoder;
        let det = StsDeterminizer;
        let spawner = StsSpawner::default();
        let mut rng = 0x1234_5678_9abc_def0u64;
        for i in 0..100 {
            let mut st = spawner.spawn(&game, 42 + i as u64, i, i / 7);
            let mut mask = [0.0f32; STS_ACTION_DIM];
            for _ in 0..(i % 4) {
                if game.is_terminal(&st) {
                    break;
                }
                game.legal_mask_into(&st, 0, &mut mask);
                let legal: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(a, &v)| (v > 0.5).then_some(a))
                    .collect();
                let a = legal[(rng as usize) % legal.len()];
                game.step_joint(&mut st, [a, 0], &mut rng);
            }
            if game.is_terminal(&st) {
                continue;
            }
            assert_blind_invariance(
                &game,
                &enc,
                &det,
                &st,
                0,
                None,
                |_g, s, seed| {
                    let mut p = s.clone();
                    p.determinize_hidden(seed ^ 0xDEAD_BEEF_CAFE_BABE);
                    p
                },
                rng ^ (i as u64),
            );
        }
    }

    #[test]
    fn test_sts_batch_env_and_1p_rollout() {
        let game = StsKernel::default();
        let enc = StsEncoder;
        let spawner = StsSpawner::default();
        let n_envs = 8;
        let mut env = BatchEnv::new(game, spawner, enc, n_envs, 2026);
        let mut bufs = StepBuffers::allocate(n_envs, &enc);
        env.observe_into(&mut bufs);
        let lay = enc.layout();
        let mut rng = SplitMix64::new(777);
        let mut saw_nonzero_reward = false;
        let mut saw_done = false;
        let mut actions = vec![0usize; n_envs * 2];

        for _ in 0..96 {
            assert_eq!(bufs.obs_f32.len(), n_envs * 2 * lay.obs_f32_dim());
            assert!(bufs.obs_f32.iter().all(|v| v.is_finite()));
            for e in 0..n_envs {
                let base = e * 2 * lay.action_dim;
                let row = &bufs.action_mask[base..base + lay.action_dim];
                let legal: Vec<usize> = row
                    .iter()
                    .enumerate()
                    .filter_map(|(a, &v)| (v > 0.5).then_some(a))
                    .collect();
                assert!(
                    !legal.is_empty(),
                    "non-terminal env {e} has 0 legal actions"
                );
                actions[e * 2] = legal[(rng.next_u64() as usize) % legal.len()];
                actions[e * 2 + 1] = 0;
            }
            env.step_into(&actions, &mut bufs);
            for e in 0..n_envs {
                let r = bufs.rewards[e * 2];
                // Bound check ensures terminal value is never double-counted (max dense 0.125 + terminal 1.0).
                assert!(
                    (-1.2..=1.2).contains(&r),
                    "unexpected 1P reward magnitude {r} on env {e}"
                );
            }
            if bufs.rewards.iter().any(|&r| r.abs() > 1e-6) {
                saw_nonzero_reward = true;
            }
            if bufs.dones.iter().any(|&d| d > 0.5) {
                saw_done = true;
            }
        }
        assert!(saw_nonzero_reward, "expected dense step rewards in 1P STS");
        assert!(saw_done, "expected at least one completed combat");
    }

    #[test]
    fn test_sts_sm_so_ismcts_beats_random() {
        let game = StsKernel::default();
        let det = StsDeterminizer;
        let spawner = StsSpawner::default();
        let eval = StsHeuristicEvaluator;
        let cfg = SmMctsConfig {
            gamma: 0.99,
            max_depth: 16,
            max_auto_steps: 4,
            ..SmMctsConfig::default()
        };
        let n_games = 24;
        let mut mcts_score = 0.0f32;
        let mut rand_score = 0.0f32;
        let mut mask = [0.0f32; STS_ACTION_DIM];

        for i in 0..n_games {
            let enc_idx = i % (STS_NUM_ENCOUNTERS as usize);
            let seed = 10_000 + i as u64;

            let mut st_r = spawner.spawn(&game, seed, enc_idx, 0);
            let mut rng_r = seed ^ 0xAAAA;
            for _ in 0..120 {
                if game.is_terminal(&st_r) {
                    break;
                }
                game.legal_mask_into(&st_r, 0, &mut mask);
                let legal: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(a, &v)| (v > 0.5).then_some(a))
                    .collect();
                let a = legal[(rng_r as usize) % legal.len()];
                game.step_joint(&mut st_r, [a, 0], &mut rng_r);
            }
            rand_score += game.terminal_value(&st_r, 0);

            let mut st_m = spawner.spawn(&game, seed, enc_idx, 0);
            let mut rng_m = seed ^ 0xBBBB;
            for _ in 0..120 {
                if game.is_terminal(&st_m) {
                    break;
                }
                let (best_a, _probs, _val) =
                    SmSoIsmcts::search(&game, &det, &eval, &st_m, 0, None, 4, 16, &cfg, &mut rng_m);
                game.step_joint(&mut st_m, [best_a, 0], &mut rng_m);
            }
            mcts_score += game.terminal_value(&st_m, 0);
        }

        let m_avg = mcts_score / (n_games as f32);
        let r_avg = rand_score / (n_games as f32);
        eprintln!(
            "sts_lightspeed 24g Act-1: SM-SO-ISMCTS(4w×16s) mean_val={m_avg:+.3} vs random={r_avg:+.3} (delta={:+.3})",
            m_avg - r_avg
        );
        assert!(
            m_avg > r_avg + 0.25,
            "expected SM-SO-ISMCTS ({m_avg:.3}) to beat random ({r_avg:.3}) by > 0.25"
        );
    }

    #[test]
    fn test_sts_plain_core_ctx_evaluator_smoke() {
        let game = StsKernel::default();
        let enc = StsEncoder;
        let det = StsDeterminizer;
        let spawner = StsSpawner::default();
        let lay = enc.layout();
        let bytes = synthetic_safetensors(lay);
        let net = PlainCoreCtxNet::from_safetensors_bytes(&bytes, false)
            .expect("load synthetic PlainCoreCtxNet");
        let eval = PlainCoreCtxEvaluator::new(&net, enc, 0, false).expect("evaluator");
        let st = spawner.spawn(&game, 999, 0, 0);
        let mut rng = 555u64;
        let cfg = SmMctsConfig {
            gamma: 0.99,
            max_depth: 8,
            ..SmMctsConfig::default()
        };
        let (best_a, _probs, root_val) =
            SmSoIsmcts::search(&game, &det, &eval, &st, 0, None, 2, 8, &cfg, &mut rng);
        let mut mask = [0.0f32; STS_ACTION_DIM];
        game.legal_mask_into(&st, 0, &mut mask);
        assert!(mask[best_a] > 0.5);
        assert!(root_val.is_finite());
    }
}
