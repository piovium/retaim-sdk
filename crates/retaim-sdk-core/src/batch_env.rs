// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Generic Rayon-parallel vectorized environment supporting alternating, simultaneous,
//! and single-player turn modes with explicit `acted_mask` emission.

use rayon::prelude::*;

use crate::rng::SplitMix64;
use crate::traits::{GameKernel, MatchSpawner, ObserverEncoder};

/// Flat host-owned buffers for one vector step over `num_envs` environments and `2` seats.
#[derive(Clone, Debug)]
pub struct StepBuffers {
    pub num_envs: usize,
    pub obs_dim: usize,
    pub num_tokens: usize,
    pub priv_dim: usize,
    pub action_dim: usize,
    /// Shape `[num_envs, 2, obs_dim]` flattened.
    pub obs_f32: Vec<f32>,
    /// Shape `[num_envs, 2, num_tokens]` flattened.
    pub token_ids: Vec<i32>,
    /// Shape `[num_envs, 2, action_dim]` flattened.
    pub action_mask: Vec<f32>,
    /// Shape `[num_envs, 2, priv_dim]` flattened (may be empty if `priv_dim == 0`).
    pub priv_f32: Vec<f32>,
    /// Shape `[num_envs, 2]`: `1.0` iff seat is active AND has `> 1` legal actions.
    pub acted_mask: Vec<f32>,
    /// Shape `[num_envs, 2]`: `1.0` iff seat is allowed to act (active bit set).
    pub active_mask: Vec<f32>,
    /// Shape `[num_envs, 2]`: step reward (PBRS shaping + terminal outcome on episode end).
    pub rewards: Vec<f32>,
    /// Shape `[num_envs]`: `1.0` iff episode terminated on this step (auto-reset applied).
    pub dones: Vec<f32>,
    /// Shape `[num_envs, 2]`: terminal value in `[-1.0, 1.0]` when `dones[env] == 1.0`.
    pub terminal_values: Vec<f32>,
}

impl StepBuffers {
    pub fn allocate<G: GameKernel>(num_envs: usize, encoder: &impl ObserverEncoder<G>) -> Self {
        let layout = encoder.layout();
        let obs_dim = layout.obs_f32_dim();
        let num_tokens = layout.num_tokens();
        let priv_dim = layout.priv_dim;
        let action_dim = layout.action_dim;
        Self {
            num_envs,
            obs_dim,
            num_tokens,
            priv_dim,
            action_dim,
            obs_f32: vec![0.0; num_envs * 2 * obs_dim],
            token_ids: vec![0; num_envs * 2 * num_tokens],
            action_mask: vec![0.0; num_envs * 2 * action_dim],
            priv_f32: vec![0.0; num_envs * 2 * priv_dim],
            acted_mask: vec![0.0; num_envs * 2],
            active_mask: vec![0.0; num_envs * 2],
            rewards: vec![0.0; num_envs * 2],
            dones: vec![0.0; num_envs],
            terminal_values: vec![0.0; num_envs * 2],
        }
    }
}

struct EnvSlot<S> {
    state: S,
    rng: u64,
    episode_idx: usize,
    prev_pot: [f32; 2],
}

/// Vectorized environment runner that avoids heap allocations inside `step_into`.
pub struct BatchEnv<G: GameKernel, S: MatchSpawner<G>, E: ObserverEncoder<G>> {
    pub game: G,
    pub spawner: S,
    pub encoder: E,
    slots: Vec<EnvSlot<G::State>>,
    base_seed: u64,
    max_auto_steps: usize,
    shaping_gamma: f32,
}

impl<G: GameKernel, S: MatchSpawner<G>, E: ObserverEncoder<G>> BatchEnv<G, S, E> {
    pub fn new(game: G, spawner: S, encoder: E, num_envs: usize, base_seed: u64) -> Self {
        let mut slots = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let rng = SplitMix64::mix(base_seed, i as u64);
            let mut state = spawner.spawn(&game, rng, i, 0);
            let mut r = rng;
            Self::auto_advance_forced(&game, &mut state, &mut r, 32, encoder.layout().action_dim);
            let p0 = spawner.potential(&game, &state, 0);
            let p1 = if game.num_players() > 1 {
                spawner.potential(&game, &state, 1)
            } else {
                0.0
            };
            slots.push(EnvSlot {
                state,
                rng: r,
                episode_idx: 0,
                prev_pot: [p0, p1],
            });
        }
        Self {
            game,
            spawner,
            encoder,
            slots,
            base_seed,
            max_auto_steps: 32,
            shaping_gamma: 1.0,
        }
    }

    pub fn with_shaping_gamma(mut self, gamma: f32) -> Self {
        self.shaping_gamma = gamma;
        self
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    pub fn state(&self, idx: usize) -> &G::State {
        &self.slots[idx].state
    }

    /// Auto-step states where every active actor has at most one legal choice.
    /// Asymmetric waits (one actor has `n_legal > 1`, the other has `1`) are NOT stepped here;
    /// instead `acted_mask` marks the waiting seat `0.0` so GAE collapses it cleanly.
    fn auto_advance_forced(
        game: &G,
        state: &mut G::State,
        rng: &mut u64,
        max_steps: usize,
        action_dim: usize,
    ) {
        let mut mask = vec![0.0f32; action_dim];
        for _ in 0..max_steps {
            if game.is_terminal(state) {
                return;
            }
            let active = game.active_actors(state);
            if active == 0 {
                return;
            }
            let mut chosen = [0usize; 2];
            let mut any_choice = false;
            for seat in 0..2u8 {
                if (active & (1 << seat)) == 0 {
                    continue;
                }
                let n_legal = game.legal_mask_into(state, seat, &mut mask);
                if n_legal > 1 {
                    any_choice = true;
                    break;
                }
                chosen[seat as usize] = mask.iter().position(|&v| v > 0.5).unwrap_or(0);
            }
            if any_choice {
                return;
            }
            game.step_joint(state, chosen, rng);
        }
    }

    /// Write current observations for all slots into `buf` without advancing state.
    pub fn observe_into(&self, buf: &mut StepBuffers) {
        let n = self.slots.len();
        assert_eq!(buf.num_envs, n);
        let obs_dim = buf.obs_dim;
        let tok_dim = buf.num_tokens;
        let priv_dim = buf.priv_dim;
        let act_dim = buf.action_dim;
        let n_players = self.game.num_players() as usize;

        buf.obs_f32
            .par_chunks_mut(2 * obs_dim)
            .zip(buf.token_ids.par_chunks_mut(2 * tok_dim))
            .zip(buf.action_mask.par_chunks_mut(2 * act_dim))
            .zip(buf.priv_f32.par_chunks_mut(2 * priv_dim.max(1)))
            .zip(buf.acted_mask.par_chunks_mut(2))
            .zip(buf.active_mask.par_chunks_mut(2))
            .enumerate()
            .for_each(
                |(i, (((((obs_s, tok_s), mask_s), priv_s), acted_s), active_s))| {
                    let slot = &self.slots[i];
                    let active_bits = self.game.active_actors(&slot.state);
                    for seat in 0..2usize {
                        let am = &mut mask_s[seat * act_dim..(seat + 1) * act_dim];
                        let ob = &mut obs_s[seat * obs_dim..(seat + 1) * obs_dim];
                        let tk = &mut tok_s[seat * tok_dim..(seat + 1) * tok_dim];
                        if seat < n_players && (active_bits & (1 << seat)) != 0 {
                            let n_legal = self.encoder.encode_public(
                                &self.game,
                                &slot.state,
                                seat as u8,
                                ob,
                                tk,
                                am,
                            );
                            if priv_dim > 0 {
                                let pv = &mut priv_s[seat * priv_dim..(seat + 1) * priv_dim];
                                self.encoder.encode_privileged(
                                    &self.game,
                                    &slot.state,
                                    seat as u8,
                                    pv,
                                );
                            }
                            active_s[seat] = 1.0;
                            acted_s[seat] = if n_legal > 1 { 1.0 } else { 0.0 };
                        } else {
                            am.fill(0.0);
                            active_s[seat] = 0.0;
                            acted_s[seat] = 0.0;
                        }
                    }
                },
            );
    }

    /// Advance every slot by `actions` (length `2 * num_envs`, row-major `[env, seat]`),
    /// auto-resetting finished episodes and writing next observations into `buf`.
    pub fn step_into(&mut self, actions: &[usize], buf: &mut StepBuffers) {
        let n = self.slots.len();
        assert_eq!(actions.len(), 2 * n);
        assert_eq!(buf.num_envs, n);
        let obs_dim = buf.obs_dim;
        let tok_dim = buf.num_tokens;
        let priv_dim = buf.priv_dim;
        let act_dim = buf.action_dim;
        let n_players = self.game.num_players() as usize;
        let base_seed = self.base_seed;
        let max_auto = self.max_auto_steps;
        let gamma = self.shaping_gamma;
        let game = &self.game;
        let spawner = &self.spawner;
        let encoder = &self.encoder;

        self.slots
            .par_iter_mut()
            .zip(actions.par_chunks_exact(2))
            .zip(buf.obs_f32.par_chunks_mut(2 * obs_dim))
            .zip(buf.token_ids.par_chunks_mut(2 * tok_dim))
            .zip(buf.action_mask.par_chunks_mut(2 * act_dim))
            .zip(buf.priv_f32.par_chunks_mut(2 * priv_dim.max(1)))
            .zip(buf.acted_mask.par_chunks_mut(2))
            .zip(buf.active_mask.par_chunks_mut(2))
            .zip(buf.rewards.par_chunks_mut(2))
            .zip(buf.dones.par_iter_mut())
            .zip(buf.terminal_values.par_chunks_mut(2))
            .enumerate()
            .for_each(
                |(
                    i,
                    (
                        (
                            (
                                (
                                    (
                                        (((((slot, act_pair), obs_s), tok_s), mask_s), priv_s),
                                        acted_s,
                                    ),
                                    active_s,
                                ),
                                rew_s,
                            ),
                            done_s,
                        ),
                        term_s,
                    ),
                )| {
                    let a0 = act_pair[0];
                    let a1 = if n_players > 1 { act_pair[1] } else { 0 };
                    let _info = game.step_joint(&mut slot.state, [a0, a1], &mut slot.rng);
                    Self::auto_advance_forced(
                        game,
                        &mut slot.state,
                        &mut slot.rng,
                        max_auto,
                        act_dim,
                    );

                    if game.is_terminal(&slot.state) {
                        *done_s = 1.0;
                        for seat in 0..2usize {
                            if seat < n_players {
                                let tv = game.terminal_value(&slot.state, seat as u8);
                                term_s[seat] = tv;
                                rew_s[seat] = tv - slot.prev_pot[seat];
                            } else {
                                term_s[seat] = 0.0;
                                rew_s[seat] = 0.0;
                            }
                        }
                        slot.episode_idx += 1;
                        let new_seed = SplitMix64::mix(
                            base_seed,
                            (i as u64).wrapping_mul(0x9E37_79B9) ^ (slot.episode_idx as u64),
                        );
                        slot.state = spawner.spawn(game, new_seed, i, slot.episode_idx);
                        slot.rng = new_seed;
                        Self::auto_advance_forced(
                            game,
                            &mut slot.state,
                            &mut slot.rng,
                            max_auto,
                            act_dim,
                        );
                        slot.prev_pot[0] = spawner.potential(game, &slot.state, 0);
                        slot.prev_pot[1] = if n_players > 1 {
                            spawner.potential(game, &slot.state, 1)
                        } else {
                            0.0
                        };
                    } else {
                        *done_s = 0.0;
                        for seat in 0..2usize {
                            term_s[seat] = 0.0;
                            if seat < n_players {
                                let np = spawner.potential(game, &slot.state, seat as u8);
                                rew_s[seat] = gamma * np - slot.prev_pot[seat];
                                slot.prev_pot[seat] = np;
                            } else {
                                rew_s[seat] = 0.0;
                            }
                        }
                    }

                    let active_bits = game.active_actors(&slot.state);
                    for seat in 0..2usize {
                        let am = &mut mask_s[seat * act_dim..(seat + 1) * act_dim];
                        let ob = &mut obs_s[seat * obs_dim..(seat + 1) * obs_dim];
                        let tk = &mut tok_s[seat * tok_dim..(seat + 1) * tok_dim];
                        if seat < n_players && (active_bits & (1 << seat)) != 0 {
                            let n_legal =
                                encoder.encode_public(game, &slot.state, seat as u8, ob, tk, am);
                            if priv_dim > 0 {
                                let pv = &mut priv_s[seat * priv_dim..(seat + 1) * priv_dim];
                                encoder.encode_privileged(game, &slot.state, seat as u8, pv);
                            }
                            active_s[seat] = 1.0;
                            acted_s[seat] = if n_legal > 1 { 1.0 } else { 0.0 };
                        } else {
                            am.fill(0.0);
                            active_s[seat] = 0.0;
                            acted_s[seat] = 0.0;
                        }
                    }
                },
            );
    }
}
