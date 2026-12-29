// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Generic Rayon-parallel vectorized environment supporting alternating, simultaneous,
//! and single-player turn modes with explicit `acted_mask` and `truncated` emission.

use rayon::prelude::*;

use crate::rng::SplitMix64;
use crate::traits::{GameKernel, MatchSpawner, ObserverEncoder};

/// Flat host-owned buffers for one vector step over `num_envs` environments and `2` seats.
///
/// **Temporal alignment contract**: callers MUST copy/consume `obs_f32`, `token_ids`,
/// `action_mask`, `priv_f32`, `acted_mask`, and `active_mask` *before* calling `step_into`.
/// After `step_into` returns, `rewards`, `dones`, `truncated`, and `terminal_values` belong
/// to transition `s_t -> s_{t+1}`, while observation and mask buffers already contain `s_{t+1}`
/// (or step 0 of the auto-reset episode).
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
    /// Shape `[num_envs, 2, priv_dim]` flattened (empty when `priv_dim == 0`).
    pub priv_f32: Vec<f32>,
    /// Shape `[num_envs, 2]`: `1.0` iff seat is active AND has `> 1` legal actions.
    pub acted_mask: Vec<f32>,
    /// Shape `[num_envs, 2]`: `1.0` iff seat is allowed to act (active bit set).
    pub active_mask: Vec<f32>,
    /// Shape `[num_envs, 2]`: step reward (PBRS shaping + terminal outcome on episode end).
    pub rewards: Vec<f32>,
    /// Shape `[num_envs]`: `1.0` iff episode terminated on this step (auto-reset applied).
    pub dones: Vec<f32>,
    /// Shape `[num_envs]`: `1.0` iff termination came from `StepInfo::truncated`.
    pub truncated: Vec<f32>,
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
        assert!(action_dim >= 1, "action_dim must be >= 1");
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
            truncated: vec![0.0; num_envs],
            terminal_values: vec![0.0; num_envs * 2],
        }
    }
}

struct EnvSlot<S> {
    state: S,
    rng: u64,
    episode_idx: usize,
    prev_pot: [f32; 2],
    shaping_scale: f32,
}

#[inline]
fn slot_seed(base_seed: u64, slot_idx: usize, ep_idx: usize) -> u64 {
    SplitMix64::mix(SplitMix64::mix(base_seed, slot_idx as u64), ep_idx as u64)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_slot<G: GameKernel, E: ObserverEncoder<G>>(
    game: &G,
    encoder: &E,
    state: &G::State,
    obs_dim: usize,
    tok_dim: usize,
    priv_dim: usize,
    act_dim: usize,
    obs_s: &mut [f32],
    tok_s: &mut [i32],
    mask_s: &mut [f32],
    priv_s: &mut [f32],
    acted_s: &mut [f32],
    active_s: &mut [f32],
) {
    let n_players = game.num_players() as usize;
    let active_bits = game.active_actors(state);
    for seat in 0..2usize {
        let am = &mut mask_s[seat * act_dim..(seat + 1) * act_dim];
        let ob = if obs_dim > 0 {
            &mut obs_s[seat * obs_dim..(seat + 1) * obs_dim]
        } else {
            &mut []
        };
        let tk = if tok_dim > 0 {
            &mut tok_s[seat * tok_dim..(seat + 1) * tok_dim]
        } else {
            &mut []
        };
        let pv = if priv_dim > 0 {
            &mut priv_s[seat * priv_dim..(seat + 1) * priv_dim]
        } else {
            &mut []
        };

        if seat < n_players && (active_bits & (1 << seat)) != 0 {
            let n_legal = encoder.encode_public(game, state, seat as u8, ob, tk, am);
            if priv_dim > 0 {
                encoder.encode_privileged(game, state, seat as u8, pv);
            }
            active_s[seat] = 1.0;
            acted_s[seat] = if n_legal > 1 { 1.0 } else { 0.0 };
        } else {
            ob.fill(0.0);
            tk.fill(0);
            am.fill(0.0);
            pv.fill(0.0);
            active_s[seat] = 0.0;
            acted_s[seat] = 0.0;
        }
    }
}

/// Vectorized environment runner with zero heap allocations inside `step_into`.
pub struct BatchEnv<G: GameKernel, S: MatchSpawner<G>, E: ObserverEncoder<G>> {
    pub game: G,
    pub spawner: S,
    pub encoder: E,
    slots: Vec<EnvSlot<G::State>>,
    base_seed: u64,
    max_auto_steps: usize,
    shaping_gamma: f32,
    shaping_scale: f32,
}

impl<G: GameKernel, S: MatchSpawner<G>, E: ObserverEncoder<G>> BatchEnv<G, S, E> {
    pub fn new(game: G, spawner: S, encoder: E, num_envs: usize, base_seed: u64) -> Self {
        let mut slots = Vec::with_capacity(num_envs);
        let mut scratch = vec![0.0f32; encoder.layout().action_dim];
        for i in 0..num_envs {
            let rng = slot_seed(base_seed, i, 0);
            let mut state = spawner.spawn(&game, rng, i, 0);
            let mut r = rng;
            Self::auto_advance_forced(&game, &mut state, &mut r, 32, 1.0, &mut scratch);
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
                shaping_scale: 0.0,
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
            shaping_scale: 0.0,
        }
    }

    pub fn with_shaping_gamma(mut self, gamma: f32) -> Self {
        self.shaping_gamma = gamma;
        self
    }

    pub fn with_shaping_scale(mut self, scale: f32) -> Self {
        assert!(scale.is_finite(), "shaping_scale must be finite");
        self.shaping_scale = scale;
        for slot in &mut self.slots {
            slot.shaping_scale = scale;
        }
        self
    }

    pub fn set_shaping_scale(&mut self, scale: f32) {
        assert!(scale.is_finite(), "shaping_scale must be finite");
        self.shaping_scale = scale;
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    pub fn state(&self, idx: usize) -> &G::State {
        &self.slots[idx].state
    }

    /// Auto-step states where every active actor has at most one legal choice,
    /// reusing caller-provided `scratch_mask` (zero heap allocation).
    /// Returns `(truncated, discounted_auto_reward, auto_discount)` for 1P parity with search.
    fn auto_advance_forced(
        game: &G,
        state: &mut G::State,
        rng: &mut u64,
        max_steps: usize,
        gamma: f32,
        scratch_mask: &mut [f32],
    ) -> (bool, [f32; 2], f32) {
        let mut truncated = false;
        let is_sp = game.num_players() == 1;
        let mut rew_acc = [0.0f32; 2];
        let mut disc = 1.0f32;
        for _ in 0..max_steps {
            if game.is_terminal(state) {
                return (truncated, rew_acc, disc);
            }
            let active = game.active_actors(state);
            if active == 0 {
                return (truncated, rew_acc, disc);
            }
            let mut chosen = [0usize; 2];
            let mut any_choice = false;
            for seat in 0..2u8 {
                if (active & (1 << seat)) == 0 {
                    continue;
                }
                let n_legal = game.legal_mask_into(state, seat, scratch_mask);
                if n_legal > 1 {
                    any_choice = true;
                    break;
                }
                chosen[seat as usize] = scratch_mask.iter().position(|&v| v > 0.5).unwrap_or(0);
            }
            if any_choice {
                return (truncated, rew_acc, disc);
            }
            let info = game.step_joint(state, chosen, rng);
            truncated |= info.truncated;
            if is_sp {
                rew_acc[0] += disc * info.reward[0];
                disc *= gamma;
            } else {
                rew_acc[0] += info.reward[0];
                rew_acc[1] += info.reward[1];
            }
        }
        (truncated, rew_acc, disc)
    }

    /// Write current observations for all slots into `buf` without advancing state.
    pub fn observe_into(&self, buf: &mut StepBuffers) {
        let n = self.slots.len();
        assert_eq!(buf.num_envs, n);
        let obs_dim = buf.obs_dim;
        let tok_dim = buf.num_tokens;
        let priv_dim = buf.priv_dim;
        let act_dim = buf.action_dim;

        if obs_dim > 0 && tok_dim > 0 && act_dim > 0 && priv_dim > 0 {
            buf.obs_f32
                .par_chunks_exact_mut(2 * obs_dim)
                .zip(buf.token_ids.par_chunks_exact_mut(2 * tok_dim))
                .zip(buf.action_mask.par_chunks_exact_mut(2 * act_dim))
                .zip(buf.priv_f32.par_chunks_exact_mut(2 * priv_dim))
                .zip(buf.acted_mask.par_chunks_exact_mut(2))
                .zip(buf.active_mask.par_chunks_exact_mut(2))
                .enumerate()
                .for_each(
                    |(i, (((((obs_s, tok_s), mask_s), priv_s), acted_s), active_s))| {
                        encode_slot(
                            &self.game,
                            &self.encoder,
                            &self.slots[i].state,
                            obs_dim,
                            tok_dim,
                            priv_dim,
                            act_dim,
                            obs_s,
                            tok_s,
                            mask_s,
                            priv_s,
                            acted_s,
                            active_s,
                        );
                    },
                );
        } else if obs_dim > 0 && tok_dim > 0 && act_dim > 0 {
            // Keep full Rayon parallelism when `priv_dim == 0` (avoiding `par_chunks_exact_mut(0)`).
            buf.obs_f32
                .par_chunks_exact_mut(2 * obs_dim)
                .zip(buf.token_ids.par_chunks_exact_mut(2 * tok_dim))
                .zip(buf.action_mask.par_chunks_exact_mut(2 * act_dim))
                .zip(buf.acted_mask.par_chunks_exact_mut(2))
                .zip(buf.active_mask.par_chunks_exact_mut(2))
                .enumerate()
                .for_each(|(i, ((((obs_s, tok_s), mask_s), acted_s), active_s))| {
                    encode_slot(
                        &self.game,
                        &self.encoder,
                        &self.slots[i].state,
                        obs_dim,
                        tok_dim,
                        0,
                        act_dim,
                        obs_s,
                        tok_s,
                        mask_s,
                        &mut [],
                        acted_s,
                        active_s,
                    );
                });
        } else {
            // Safe zero-dim fallback (`obs_dim == 0`, `tok_dim == 0`, or `act_dim == 0`).
            for i in 0..n {
                let obs_s = if obs_dim > 0 {
                    &mut buf.obs_f32[i * 2 * obs_dim..(i + 1) * 2 * obs_dim]
                } else {
                    &mut []
                };
                let tok_s = if tok_dim > 0 {
                    &mut buf.token_ids[i * 2 * tok_dim..(i + 1) * 2 * tok_dim]
                } else {
                    &mut []
                };
                let priv_s = if priv_dim > 0 {
                    &mut buf.priv_f32[i * 2 * priv_dim..(i + 1) * 2 * priv_dim]
                } else {
                    &mut []
                };
                encode_slot(
                    &self.game,
                    &self.encoder,
                    &self.slots[i].state,
                    obs_dim,
                    tok_dim,
                    priv_dim,
                    act_dim,
                    obs_s,
                    tok_s,
                    &mut buf.action_mask[i * 2 * act_dim..(i + 1) * 2 * act_dim],
                    priv_s,
                    &mut buf.acted_mask[i * 2..(i + 1) * 2],
                    &mut buf.active_mask[i * 2..(i + 1) * 2],
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_one_slot(
        i: usize,
        slot: &mut EnvSlot<G::State>,
        act_pair: &[usize],
        game: &G,
        spawner: &S,
        encoder: &E,
        base_seed: u64,
        max_auto: usize,
        gamma: f32,
        next_shaping_scale: f32,
        obs_dim: usize,
        tok_dim: usize,
        priv_dim: usize,
        act_dim: usize,
        obs_s: &mut [f32],
        tok_s: &mut [i32],
        mask_s: &mut [f32],
        priv_s: &mut [f32],
        acted_s: &mut [f32],
        active_s: &mut [f32],
        rew_s: &mut [f32],
        done_s: &mut f32,
        trunc_s: &mut f32,
        term_s: &mut [f32],
    ) {
        let n_players = game.num_players() as usize;
        let a0 = act_pair[0];
        let a1 = if n_players > 1 { act_pair[1] } else { 0 };
        let info = game.step_joint(&mut slot.state, [a0, a1], &mut slot.rng);
        let mut was_truncated = info.truncated;

        // Reuse `mask_s[..act_dim]` as scratch before `encode_slot` overwrites all of `mask_s`.
        let (auto_trunc, auto_rew, auto_disc) = Self::auto_advance_forced(
            game,
            &mut slot.state,
            &mut slot.rng,
            max_auto,
            gamma,
            &mut mask_s[..act_dim],
        );
        was_truncated |= auto_trunc;

        let step_rew0 = if n_players == 1 {
            info.reward[0] + gamma * auto_rew[0]
        } else {
            info.reward[0] + auto_rew[0]
        };
        let step_rew1 = info.reward[1] + auto_rew[1];
        let step_rew = [step_rew0, step_rew1];

        if game.is_terminal(&slot.state) {
            *done_s = 1.0;
            *trunc_s = if was_truncated { 1.0 } else { 0.0 };
            for seat in 0..2usize {
                if seat < n_players {
                    let tv = game.terminal_value(&slot.state, seat as u8);
                    term_s[seat] = tv;
                    // Match `SmWorldSearch` 1P discounting (`r + gamma*auto_rew + gamma*auto_disc*tv`).
                    let tv_eff = if n_players == 1 {
                        gamma * auto_disc * tv
                    } else {
                        tv
                    };
                    rew_s[seat] =
                        step_rew[seat] + tv_eff - slot.shaping_scale * slot.prev_pot[seat];
                } else {
                    term_s[seat] = 0.0;
                    rew_s[seat] = 0.0;
                }
            }
            slot.episode_idx += 1;
            let new_seed = slot_seed(base_seed, i, slot.episode_idx);
            slot.state = spawner.spawn(game, new_seed, i, slot.episode_idx);
            slot.rng = new_seed;
            Self::auto_advance_forced(
                game,
                &mut slot.state,
                &mut slot.rng,
                max_auto,
                gamma,
                &mut mask_s[..act_dim],
            );
            slot.shaping_scale = next_shaping_scale;
            slot.prev_pot[0] = spawner.potential(game, &slot.state, 0);
            slot.prev_pot[1] = if n_players > 1 {
                spawner.potential(game, &slot.state, 1)
            } else {
                0.0
            };
        } else {
            was_truncated = false;
            *done_s = 0.0;
            *trunc_s = if was_truncated { 1.0 } else { 0.0 };
            for seat in 0..2usize {
                term_s[seat] = 0.0;
                if seat < n_players {
                    let np = spawner.potential(game, &slot.state, seat as u8);
                    rew_s[seat] =
                        step_rew[seat] + slot.shaping_scale * (gamma * np - slot.prev_pot[seat]);
                    slot.prev_pot[seat] = np;
                } else {
                    rew_s[seat] = 0.0;
                }
            }
        }

        encode_slot(
            game,
            encoder,
            &slot.state,
            obs_dim,
            tok_dim,
            priv_dim,
            act_dim,
            obs_s,
            tok_s,
            mask_s,
            priv_s,
            acted_s,
            active_s,
        );
    }

    /// Advance every slot by `actions` (length `2 * num_envs`, row-major `[env, seat]`),
    /// auto-resetting finished episodes and overwriting observation/mask buffers with `s_{t+1}`.
    pub fn step_into(&mut self, actions: &[usize], buf: &mut StepBuffers) {
        let n = self.slots.len();
        assert_eq!(actions.len(), 2 * n);
        assert_eq!(buf.num_envs, n);
        let obs_dim = buf.obs_dim;
        let tok_dim = buf.num_tokens;
        let priv_dim = buf.priv_dim;
        let act_dim = buf.action_dim;

        if obs_dim > 0 && tok_dim > 0 && act_dim > 0 && priv_dim > 0 {
            let game = &self.game;
            let spawner = &self.spawner;
            let encoder = &self.encoder;
            let base_seed = self.base_seed;
            let max_auto = self.max_auto_steps;
            let gamma = self.shaping_gamma;
            let shaping_scale = self.shaping_scale;

            self.slots
                .par_iter_mut()
                .zip(actions.par_chunks_exact(2))
                .zip(buf.obs_f32.par_chunks_exact_mut(2 * obs_dim))
                .zip(buf.token_ids.par_chunks_exact_mut(2 * tok_dim))
                .zip(buf.action_mask.par_chunks_exact_mut(2 * act_dim))
                .zip(buf.priv_f32.par_chunks_exact_mut(2 * priv_dim))
                .zip(buf.acted_mask.par_chunks_exact_mut(2))
                .zip(buf.active_mask.par_chunks_exact_mut(2))
                .zip(buf.rewards.par_chunks_exact_mut(2))
                .zip(buf.dones.par_iter_mut())
                .zip(buf.truncated.par_iter_mut())
                .zip(buf.terminal_values.par_chunks_exact_mut(2))
                .enumerate()
                .for_each(
                    |(
                        i,
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    ((((slot, act_pair), obs_s), tok_s), mask_s),
                                                    priv_s,
                                                ),
                                                acted_s,
                                            ),
                                            active_s,
                                        ),
                                        rew_s,
                                    ),
                                    done_s,
                                ),
                                trunc_s,
                            ),
                            term_s,
                        ),
                    )| {
                        Self::step_one_slot(
                            i,
                            slot,
                            act_pair,
                            game,
                            spawner,
                            encoder,
                            base_seed,
                            max_auto,
                            gamma,
                            shaping_scale,
                            obs_dim,
                            tok_dim,
                            priv_dim,
                            act_dim,
                            obs_s,
                            tok_s,
                            mask_s,
                            priv_s,
                            acted_s,
                            active_s,
                            rew_s,
                            done_s,
                            trunc_s,
                            term_s,
                        );
                    },
                );
        } else if obs_dim > 0 && tok_dim > 0 && act_dim > 0 {
            let game = &self.game;
            let spawner = &self.spawner;
            let encoder = &self.encoder;
            let base_seed = self.base_seed;
            let max_auto = self.max_auto_steps;
            let gamma = self.shaping_gamma;
            let shaping_scale = self.shaping_scale;

            // Keep full Rayon parallelism when `priv_dim == 0`.
            self.slots
                .par_iter_mut()
                .zip(actions.par_chunks_exact(2))
                .zip(buf.obs_f32.par_chunks_exact_mut(2 * obs_dim))
                .zip(buf.token_ids.par_chunks_exact_mut(2 * tok_dim))
                .zip(buf.action_mask.par_chunks_exact_mut(2 * act_dim))
                .zip(buf.acted_mask.par_chunks_exact_mut(2))
                .zip(buf.active_mask.par_chunks_exact_mut(2))
                .zip(buf.rewards.par_chunks_exact_mut(2))
                .zip(buf.dones.par_iter_mut())
                .zip(buf.truncated.par_iter_mut())
                .zip(buf.terminal_values.par_chunks_exact_mut(2))
                .enumerate()
                .for_each(
                    |(
                        i,
                        (
                            (
                                (
                                    (
                                        (
                                            (((((slot, act_pair), obs_s), tok_s), mask_s), acted_s),
                                            active_s,
                                        ),
                                        rew_s,
                                    ),
                                    done_s,
                                ),
                                trunc_s,
                            ),
                            term_s,
                        ),
                    )| {
                        Self::step_one_slot(
                            i,
                            slot,
                            act_pair,
                            game,
                            spawner,
                            encoder,
                            base_seed,
                            max_auto,
                            gamma,
                            shaping_scale,
                            obs_dim,
                            tok_dim,
                            0,
                            act_dim,
                            obs_s,
                            tok_s,
                            mask_s,
                            &mut [],
                            acted_s,
                            active_s,
                            rew_s,
                            done_s,
                            trunc_s,
                            term_s,
                        );
                    },
                );
        } else {
            // Safe zero-dim fallback ensuring all `n` envs execute.
            for i in 0..n {
                let obs_s = if obs_dim > 0 {
                    &mut buf.obs_f32[i * 2 * obs_dim..(i + 1) * 2 * obs_dim]
                } else {
                    &mut []
                };
                let tok_s = if tok_dim > 0 {
                    &mut buf.token_ids[i * 2 * tok_dim..(i + 1) * 2 * tok_dim]
                } else {
                    &mut []
                };
                let priv_s = if priv_dim > 0 {
                    &mut buf.priv_f32[i * 2 * priv_dim..(i + 1) * 2 * priv_dim]
                } else {
                    &mut []
                };
                Self::step_one_slot(
                    i,
                    &mut self.slots[i],
                    &actions[i * 2..(i + 1) * 2],
                    &self.game,
                    &self.spawner,
                    &self.encoder,
                    self.base_seed,
                    self.max_auto_steps,
                    self.shaping_gamma,
                    self.shaping_scale,
                    obs_dim,
                    tok_dim,
                    priv_dim,
                    act_dim,
                    obs_s,
                    tok_s,
                    &mut buf.action_mask[i * 2 * act_dim..(i + 1) * 2 * act_dim],
                    priv_s,
                    &mut buf.acted_mask[i * 2..(i + 1) * 2],
                    &mut buf.active_mask[i * 2..(i + 1) * 2],
                    &mut buf.rewards[i * 2..(i + 1) * 2],
                    &mut buf.dones[i],
                    &mut buf.truncated[i],
                    &mut buf.terminal_values[i * 2..(i + 1) * 2],
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{ObsLayout, StepInfo, TurnMode};

    #[derive(Clone)]
    struct ToyState {
        step: u8,
        done: bool,
    }

    struct ToyKernel {
        mode: TurnMode,
        players: u8,
        truncate_at: u8,
    }

    impl GameKernel for ToyKernel {
        type State = ToyState;
        fn num_players(&self) -> u8 {
            self.players
        }
        fn turn_mode(&self) -> TurnMode {
            self.mode
        }
        fn action_space_size(&self) -> usize {
            3
        }
        fn active_actors(&self, s: &Self::State) -> u8 {
            if s.done {
                0
            } else if self.players == 1 {
                0b01
            } else if self.mode == TurnMode::Alternating {
                if s.step % 2 == 0 { 0b01 } else { 0b10 }
            } else {
                0b11
            }
        }
        fn is_terminal(&self, s: &Self::State) -> bool {
            s.done
        }
        fn terminal_value(&self, _s: &Self::State, p: u8) -> f32 {
            if p == 0 { 1.0 } else { -1.0 }
        }
        fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
            out.fill(0.0);
            out[0] = 1.0;
            out[1] = 1.0;
            2
        }
        fn step_joint(&self, s: &mut Self::State, _a: [usize; 2], _rng: &mut u64) -> StepInfo {
            s.step += 1;
            let trunc = s.step >= self.truncate_at;
            s.done = trunc;
            StepInfo {
                stochastic: false,
                truncated: trunc,
                reward: [0.0; 2],
            }
        }
    }

    struct ToySpawner;
    impl MatchSpawner<ToyKernel> for ToySpawner {
        fn spawn(&self, _g: &ToyKernel, _seed: u64, _slot: usize, _ep: usize) -> ToyState {
            ToyState {
                step: 0,
                done: false,
            }
        }
    }

    struct ToyEncoder {
        layout: ObsLayout,
    }
    impl ObserverEncoder<ToyKernel> for ToyEncoder {
        fn layout(&self) -> ObsLayout {
            self.layout
        }
        fn encode_public(
            &self,
            g: &ToyKernel,
            s: &ToyState,
            p: u8,
            obs: &mut [f32],
            tok: &mut [i32],
            mask: &mut [f32],
        ) -> usize {
            obs.fill(s.step as f32 + 1.0 + p as f32 * 0.1);
            tok.fill((s.step as i32) + 10);
            g.legal_mask_into(s, p, mask)
        }
    }

    #[test]
    fn zero_priv_and_zero_tokens_never_skip_or_panic() {
        let enc = ToyEncoder {
            layout: ObsLayout {
                global_dim: 0,
                core_tokens: 0,
                ctx_tokens: 0,
                token_feat_dim: 0,
                vocab_size: 0,
                priv_dim: 0,
                action_dim: 3,
                belief_dim: 0,
            },
        };
        let mut env = BatchEnv::new(
            ToyKernel {
                mode: TurnMode::SinglePlayer,
                players: 1,
                truncate_at: 2,
            },
            ToySpawner,
            enc,
            4,
            123,
        );
        let mut buf = StepBuffers::allocate(4, &env.encoder);
        env.observe_into(&mut buf);
        assert_eq!(
            buf.active_mask,
            vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(buf.acted_mask, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);

        env.step_into(&[0; 8], &mut buf);
        assert_eq!(env.state(0).step, 1);
        assert_eq!(buf.dones, vec![0.0; 4]);
        env.step_into(&[0; 8], &mut buf);
        assert_eq!(buf.dones, vec![1.0; 4]);
        assert_eq!(buf.truncated, vec![1.0; 4]);
        assert_eq!(env.state(0).step, 0);
    }

    #[test]
    fn inactive_seats_zeroed_and_reset_seeds_do_not_collide() {
        let enc = ToyEncoder {
            layout: ObsLayout {
                global_dim: 4,
                core_tokens: 2,
                ctx_tokens: 0,
                token_feat_dim: 2,
                vocab_size: 32,
                priv_dim: 4,
                action_dim: 3,
                belief_dim: 0,
            },
        };
        let mut env = BatchEnv::new(
            ToyKernel {
                mode: TurnMode::Alternating,
                players: 2,
                truncate_at: 2,
            },
            ToySpawner,
            enc,
            4,
            999,
        );
        let mut buf = StepBuffers::allocate(4, &env.encoder);
        env.observe_into(&mut buf);
        // Step 0: seat 0 active, seat 1 inactive & zeroed.
        assert_eq!(buf.active_mask[0], 1.0);
        assert_eq!(buf.active_mask[1], 0.0);
        assert!(buf.obs_f32[8..16].iter().all(|&v| v == 0.0));
        assert!(buf.token_ids[2..4].iter().all(|&v| v == 0));

        // Step 1: seat 1 active, seat 0 inactive & zeroed (must NOT retain stale step-0 obs!).
        env.step_into(&[0; 8], &mut buf);
        assert_eq!(buf.active_mask[0], 0.0);
        assert_eq!(buf.active_mask[1], 1.0);
        assert!(buf.obs_f32[0..8].iter().all(|&v| v == 0.0));
        assert!(buf.token_ids[0..2].iter().all(|&v| v == 0));

        // Reset seed uniqueness: (slot=0, ep=1) != (slot=1, ep=0)
        assert_ne!(slot_seed(42, 0, 1), slot_seed(42, 1, 0));
        assert_ne!(slot_seed(42, 0, 2), slot_seed(42, 2, 0));
    }

    #[test]
    fn shaping_scale_zero_and_telescoping() {
        struct PotSpawner;
        impl MatchSpawner<ToyKernel> for PotSpawner {
            fn spawn(&self, _g: &ToyKernel, _seed: u64, _slot: usize, _ep: usize) -> ToyState {
                ToyState {
                    step: 0,
                    done: false,
                }
            }
            fn potential(&self, _g: &ToyKernel, s: &ToyState, _p: u8) -> f32 {
                (s.step as f32) * 0.5
            }
        }
        let mk_enc = || ToyEncoder {
            layout: ObsLayout {
                global_dim: 0,
                core_tokens: 0,
                ctx_tokens: 0,
                token_feat_dim: 0,
                vocab_size: 0,
                priv_dim: 0,
                action_dim: 3,
                belief_dim: 0,
            },
        };
        let mut env0 = BatchEnv::new(
            ToyKernel {
                mode: TurnMode::SinglePlayer,
                players: 1,
                truncate_at: 2,
            },
            PotSpawner,
            mk_enc(),
            1,
            1,
        )
        .with_shaping_gamma(1.0);
        let mut buf0 = StepBuffers::allocate(1, &env0.encoder);
        env0.step_into(&[0; 2], &mut buf0);
        assert_eq!(buf0.rewards[0], 0.0);
        env0.step_into(&[0; 2], &mut buf0);
        assert_eq!(buf0.rewards[0], 1.0);

        let mut env1 = BatchEnv::new(
            ToyKernel {
                mode: TurnMode::SinglePlayer,
                players: 1,
                truncate_at: 2,
            },
            PotSpawner,
            mk_enc(),
            1,
            1,
        )
        .with_shaping_gamma(1.0)
        .with_shaping_scale(0.3);
        let mut buf1 = StepBuffers::allocate(1, &env1.encoder);
        env1.step_into(&[0; 2], &mut buf1);
        let r0 = buf1.rewards[0];
        assert!((r0 - 0.15).abs() < 1e-6, "r0={r0}");
        // Mutating scale mid-episode must NOT break telescoping of the in-flight episode.
        env1.set_shaping_scale(0.0);
        env1.step_into(&[0; 2], &mut buf1);
        let r1 = buf1.rewards[0];
        assert!(
            ((r0 + r1) - 1.0).abs() < 1e-6,
            "mid-episode sum={}",
            r0 + r1
        );
        // Next episode spawned after reset uses latched scale 0.0.
        env1.step_into(&[0; 2], &mut buf1);
        assert_eq!(buf1.rewards[0], 0.0);
    }

    #[test]
    fn priv_dim_zero_parallel_matches_sequential_and_propagates_step_reward() {
        struct RewardKernel;
        impl GameKernel for RewardKernel {
            type State = ToyState;
            fn num_players(&self) -> u8 {
                1
            }
            fn turn_mode(&self) -> TurnMode {
                TurnMode::SinglePlayer
            }
            fn action_space_size(&self) -> usize {
                2
            }
            fn active_actors(&self, s: &Self::State) -> u8 {
                if s.done { 0 } else { 0b01 }
            }
            fn is_terminal(&self, s: &Self::State) -> bool {
                s.done
            }
            fn terminal_value(&self, _s: &Self::State, _p: u8) -> f32 {
                0.25
            }
            fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
                out.fill(1.0);
                2
            }
            fn step_joint(&self, s: &mut Self::State, _a: [usize; 2], _rng: &mut u64) -> StepInfo {
                s.step += 1;
                if s.step >= 2 {
                    s.done = true;
                }
                StepInfo {
                    stochastic: false,
                    truncated: false,
                    reward: [0.5, 0.0],
                }
            }
        }
        struct RSpawner;
        impl MatchSpawner<RewardKernel> for RSpawner {
            fn spawn(&self, _g: &RewardKernel, _seed: u64, _s: usize, _e: usize) -> ToyState {
                ToyState {
                    step: 0,
                    done: false,
                }
            }
        }
        struct REncoder(ObsLayout);
        impl ObserverEncoder<RewardKernel> for REncoder {
            fn layout(&self) -> ObsLayout {
                self.0
            }
            fn encode_public(
                &self,
                _g: &RewardKernel,
                s: &ToyState,
                _obs: u8,
                out_obs: &mut [f32],
                out_tok: &mut [i32],
                action_mask: &mut [f32],
            ) -> usize {
                out_obs.fill(s.step as f32);
                out_tok.fill(1);
                action_mask.fill(1.0);
                action_mask.len()
            }
            fn encode_privileged(
                &self,
                _g: &RewardKernel,
                _s: &ToyState,
                _obs: u8,
                out_priv: &mut [f32],
            ) {
                out_priv.fill(0.0);
            }
        }
        let enc = REncoder(ObsLayout {
            global_dim: 4,
            core_tokens: 2,
            ctx_tokens: 0,
            token_feat_dim: 2,
            vocab_size: 32,
            priv_dim: 0,
            action_dim: 2,
            belief_dim: 0,
        });
        let mut env = BatchEnv::new(RewardKernel, RSpawner, enc, 8, 77);
        let mut buf = StepBuffers::allocate(8, &env.encoder);
        env.observe_into(&mut buf);
        assert_eq!(buf.priv_f32.len(), 0);
        // Step 1: non-terminal step reward 0.5.
        env.step_into(&[0; 16], &mut buf);
        for i in 0..8 {
            assert!((buf.rewards[i * 2] - 0.5).abs() < 1e-6);
            assert_eq!(buf.rewards[i * 2 + 1], 0.0);
            assert_eq!(buf.dones[i], 0.0);
        }
        // Step 2: terminal step reward 0.5 + terminal_value 0.25 = 0.75.
        env.step_into(&[0; 16], &mut buf);
        for i in 0..8 {
            assert!((buf.rewards[i * 2] - 0.75).abs() < 1e-6);
            assert_eq!(buf.dones[i], 1.0);
        }
    }
}
