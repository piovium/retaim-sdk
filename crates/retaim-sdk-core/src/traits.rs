// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Game-agnostic multi-actor environment, observation, and determinization traits.

/// Native turn structure supported without fake half-step buffering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnMode {
    /// Strict two-player alternating turns (active bitmask is `0b01` or `0b10`).
    Alternating,
    /// Two-player simultaneous moves (active bitmask is `0b11`, or `0b01`/`0b10` on asymmetric waits).
    Simultaneous,
    /// Single-player stochastic POMDP (active bitmask is `0b01`).
    SinglePlayer,
}

/// Metadata returned from advancing a state by one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepInfo {
    /// True iff the transition consumed stochasticity (RNG roll, draw, crit, etc.).
    pub stochastic: bool,
    /// True iff the episode ended via truncation (e.g. turn limit) rather than natural outcome.
    pub truncated: bool,
    /// Optional native per-seat step reward (additive with terminal value / PBRS shaping).
    pub reward: [f32; 2],
}

/// Runtime tensor layout shared between encoders, rollout buffers, and neural models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObsLayout {
    pub global_dim: usize,
    pub core_tokens: usize,
    pub ctx_tokens: usize,
    pub token_feat_dim: usize,
    pub vocab_size: usize,
    pub priv_dim: usize,
    pub action_dim: usize,
    pub belief_dim: usize,
}

impl ObsLayout {
    #[inline]
    pub const fn num_tokens(&self) -> usize {
        self.core_tokens + self.ctx_tokens
    }

    #[inline]
    pub const fn obs_f32_dim(&self) -> usize {
        self.global_dim + self.num_tokens() * self.token_feat_dim
    }
}

/// Core rules interface implemented by each game adapter.
///
/// Supports up to two players natively via `active_actors` bitmasks (`bit 0` = seat 0,
/// `bit 1` = seat 1) and `step_joint([a0, a1])`.
pub trait GameKernel: Sync {
    type State: Clone + Send + Sync;

    fn num_players(&self) -> u8;
    fn turn_mode(&self) -> TurnMode;
    fn action_space_size(&self) -> usize;

    /// Bitmask of seats allowed to submit an action (`0b01`, `0b10`, `0b11`, or `0` if terminal).
    fn active_actors(&self, state: &Self::State) -> u8;

    fn is_terminal(&self, state: &Self::State) -> bool;

    /// Terminal scalar outcome in `[-1.0, 1.0]` from `perspective_player`'s viewpoint.
    fn terminal_value(&self, state: &Self::State, perspective_player: u8) -> f32;

    /// Fill `out_mask[0..action_space_size()]` with `1.0` for legal and `0.0` for illegal actions.
    /// Returns the number of legal actions (`>= 1` for active players in non-terminal states).
    fn legal_mask_into(&self, state: &Self::State, player: u8, out_mask: &mut [f32]) -> usize;

    /// Advance `state` in place using the selected action indices for seats 0 and 1.
    /// For inactive seats (or single-player seat 1), callers pass `0`.
    fn step_joint(&self, state: &mut Self::State, actions: [usize; 2], rng: &mut u64) -> StepInfo;

    /// Optional zero-alloc state clone override.
    #[inline]
    fn clone_into(&self, src: &Self::State, dst: &mut Self::State) {
        dst.clone_from(src);
    }

    /// Optional deterministic public board hash for infoset caching / anti-leak tests.
    #[inline]
    fn public_infoset_hash(&self, _state: &Self::State, _observer: u8) -> Option<u64> {
        None
    }
}

/// Zero-alloc encoder mapping a game state into flat public and privileged tensors.
pub trait ObserverEncoder<G: GameKernel>: Sync {
    fn layout(&self) -> ObsLayout;

    /// Write strictly public features for `observer` into caller-owned slices:
    /// - `obs_f32`: len `layout().obs_f32_dim()` (global + core + ctx token features)
    /// - `token_ids`: len `layout().num_tokens()` (integer vocab IDs in `0..vocab_size`)
    /// - `action_mask`: len `layout().action_dim` (`1.0` legal / `0.0` illegal)
    ///
    /// Returns the count of legal actions for `observer`.
    fn encode_public(
        &self,
        game: &G,
        state: &G::State,
        observer: u8,
        obs_f32: &mut [f32],
        token_ids: &mut [i32],
        action_mask: &mut [f32],
    ) -> usize;

    /// Optional privileged critic features (never exposed to actor or search).
    fn encode_privileged(
        &self,
        _game: &G,
        _state: &G::State,
        _observer: u8,
        _priv_f32: &mut [f32],
    ) {
    }
}

/// Episode initializer and optional potential-based reward shaping hook.
pub trait MatchSpawner<G: GameKernel>: Sync {
    fn spawn(&self, game: &G, seed: u64, slot_idx: usize, episode_idx: usize) -> G::State;

    #[inline]
    fn potential(&self, _game: &G, _state: &G::State, _player: u8) -> f32 {
        0.0
    }
}

/// Imperfect-information particle sampler consistent strictly with public observations.
pub trait Determinizer<G: GameKernel>: Sync {
    type Evidence: Clone + Send + Sync;

    /// Sample `k` concrete worlds consistent with `observer`'s public view and optional `evidence`.
    /// Must NEVER inspect ground-truth hidden state owned by the opponent.
    #[allow(clippy::too_many_arguments)]
    fn sample_particles(
        &self,
        game: &G,
        public_state: &G::State,
        observer: u8,
        evidence: Option<&Self::Evidence>,
        k: usize,
        rng: &mut u64,
        out: &mut Vec<G::State>,
    );
}
