// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Pure-Rust two-player alternating imperfect-information 1-die Liar's Dice adapter
//! with an exact tabular best-response `exact_nash_conv` exploitability oracle.
//!
//! Bids are ordered lexicographically by `(qty in 1..=2, face in 1..=num_faces)`:
//! action `0..2*num_faces` places bid `(action / num_faces + 1, action % num_faces + 1)`,
//! and action `2*num_faces` challenges (`LIAR`) the opponent's last bid.

use retaim_sdk_core::{
    Determinizer, GameKernel, MatchSpawner, ObsLayout, ObserverEncoder, SplitMix64, StepInfo,
    TurnMode,
};

pub const DEFAULT_FACES: u8 = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiarsDiceState {
    pub dice: [u8; 2],
    /// `0` means no bid has been placed yet; `1..=2*num_faces` encodes `last_action + 1`.
    pub last_bid: u8,
    pub turn: u8,
    pub done: bool,
    pub winner: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct LiarsDiceKernel {
    pub num_faces: u8,
}

impl Default for LiarsDiceKernel {
    fn default() -> Self {
        Self {
            num_faces: DEFAULT_FACES,
        }
    }
}

impl LiarsDiceKernel {
    pub const fn new(num_faces: u8) -> Self {
        assert!(num_faces >= 2 && num_faces <= 6);
        Self { num_faces }
    }

    #[inline]
    pub const fn num_bids(&self) -> usize {
        2 * (self.num_faces as usize)
    }

    #[inline]
    pub const fn liar_action(&self) -> usize {
        self.num_bids()
    }

    #[inline]
    pub const fn num_infosets_per_player(&self) -> usize {
        (self.num_faces as usize) * (self.num_bids() + 1)
    }

    #[inline]
    pub fn infoset_index(&self, die: u8, last_bid: u8) -> usize {
        (die as usize) * (self.num_bids() + 1) + (last_bid as usize)
    }

    #[inline]
    pub fn bid_holds(&self, d0: u8, d1: u8, bid_code: u8) -> bool {
        let b = (bid_code - 1) as usize;
        let nf = self.num_faces as usize;
        let qty = (b / nf) + 1;
        let face = (b % nf) as u8;
        let count = usize::from(d0 == face) + usize::from(d1 == face);
        count >= qty
    }
}

impl GameKernel for LiarsDiceKernel {
    type State = LiarsDiceState;

    fn num_players(&self) -> u8 {
        2
    }

    fn turn_mode(&self) -> TurnMode {
        TurnMode::Alternating
    }

    fn action_space_size(&self) -> usize {
        self.num_bids() + 1
    }

    fn active_actors(&self, state: &Self::State) -> u8 {
        if state.done { 0 } else { 1 << state.turn }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        state.done
    }

    fn terminal_value(&self, state: &Self::State, player: u8) -> f32 {
        if !state.done || state.winner == 255 {
            0.0
        } else if state.winner == player {
            1.0
        } else {
            -1.0
        }
    }

    fn legal_mask_into(&self, state: &Self::State, player: u8, out: &mut [f32]) -> usize {
        out.fill(0.0);
        if state.done || state.turn != player {
            return 0;
        }
        let n_bids = self.num_bids();
        let start = state.last_bid as usize;
        let mut cnt = 0usize;
        for slot in out.iter_mut().take(n_bids).skip(start) {
            *slot = 1.0;
            cnt += 1;
        }
        if state.last_bid > 0 {
            out[self.liar_action()] = 1.0;
            cnt += 1;
        }
        cnt
    }

    fn step_joint(&self, state: &mut Self::State, actions: [usize; 2], _rng: &mut u64) -> StepInfo {
        if state.done {
            return StepInfo::default();
        }
        let actor = state.turn as usize;
        let a = actions[actor];
        let n_bids = self.num_bids();
        if a == self.liar_action() {
            assert!(state.last_bid > 0, "cannot call LIAR before any bid");
            let bid_valid = self.bid_holds(state.dice[0], state.dice[1], state.last_bid);
            // If the bid holds, the challenger (actor) loses; otherwise the previous bidder loses.
            state.winner = if bid_valid {
                1 - state.turn
            } else {
                state.turn
            };
            state.done = true;
        } else {
            assert!(
                a >= state.last_bid as usize && a < n_bids,
                "illegal bid {a} after last_bid={}",
                state.last_bid
            );
            state.last_bid = (a as u8) + 1;
            state.turn = 1 - state.turn;
        }
        StepInfo::default()
    }

    fn public_infoset_hash(&self, state: &Self::State, observer: u8) -> Option<u64> {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(state.dice[(observer as usize).min(1)] as u64);
        mix(state.last_bid as u64);
        mix(state.turn as u64);
        mix(u64::from(state.done));
        Some(h)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LiarsDiceSpawner;

impl MatchSpawner<LiarsDiceKernel> for LiarsDiceSpawner {
    fn spawn(
        &self,
        game: &LiarsDiceKernel,
        seed: u64,
        _slot_idx: usize,
        _episode_idx: usize,
    ) -> LiarsDiceState {
        let mut r = SplitMix64::new(seed);
        let d0 = (r.next_u64() % (game.num_faces as u64)) as u8;
        let d1 = (r.next_u64() % (game.num_faces as u64)) as u8;
        LiarsDiceState {
            dice: [d0, d1],
            last_bid: 0,
            turn: 0,
            done: false,
            winner: 255,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LiarsDiceEncoder {
    layout: ObsLayout,
}

impl LiarsDiceEncoder {
    pub fn new(game: &LiarsDiceKernel, with_priv: bool) -> Self {
        let nf = game.num_faces as usize;
        let n_bids = game.num_bids();
        // Global features: own_die one-hot (nf) + last_bid one-hot (n_bids + 1) + is_p0 (1)
        let global_dim = nf + (n_bids + 1) + 1;
        let priv_dim = if with_priv { nf } else { 0 };
        Self {
            layout: ObsLayout {
                global_dim,
                core_tokens: 2,
                ctx_tokens: 2,
                token_feat_dim: 4,
                vocab_size: 32,
                priv_dim,
                action_dim: n_bids + 1,
                belief_dim: 0,
            },
        }
    }
}

impl ObserverEncoder<LiarsDiceKernel> for LiarsDiceEncoder {
    fn layout(&self) -> ObsLayout {
        self.layout
    }

    fn encode_public(
        &self,
        game: &LiarsDiceKernel,
        state: &LiarsDiceState,
        observer: u8,
        out_obs_f32: &mut [f32],
        out_token_ids: &mut [i32],
        action_mask: &mut [f32],
    ) -> usize {
        out_obs_f32.fill(0.0);
        out_token_ids.fill(0);
        let nf = game.num_faces as usize;
        let n_bids = game.num_bids();
        let obs_s = (observer as usize).min(1);
        let own_die = state.dice[obs_s] as usize;
        if own_die < nf {
            out_obs_f32[own_die] = 1.0;
        }
        let lb = (state.last_bid as usize).min(n_bids);
        out_obs_f32[nf + lb] = 1.0;
        out_obs_f32[nf + n_bids + 1] = if obs_s == 0 { 1.0 } else { 0.0 };

        // Core tokens: [own die token, current bid token]; Ctx tokens: [turn token, seat token].
        out_token_ids[0] = 1 + (own_die as i32);
        out_token_ids[1] = 10 + (lb as i32);
        out_token_ids[2] = 24 + i32::from(state.turn == observer);
        out_token_ids[3] = 26 + (obs_s as i32);

        let base = self.layout.global_dim;
        out_obs_f32[base] = 1.0;
        out_obs_f32[base + 1] = (own_die as f32) / (nf as f32);
        out_obs_f32[base + 4] = 1.0;
        out_obs_f32[base + 5] = (lb as f32) / (n_bids as f32);
        out_obs_f32[base + 8] = 1.0;
        out_obs_f32[base + 9] = if state.turn == observer { 1.0 } else { 0.0 };
        out_obs_f32[base + 12] = 1.0;
        out_obs_f32[base + 13] = if obs_s == 0 { 1.0 } else { 0.0 };
        game.legal_mask_into(state, observer, action_mask)
    }

    fn encode_privileged(
        &self,
        game: &LiarsDiceKernel,
        state: &LiarsDiceState,
        observer: u8,
        out_priv_f32: &mut [f32],
    ) {
        if out_priv_f32.is_empty() {
            return;
        }
        out_priv_f32.fill(0.0);
        let opp = (observer ^ 1) as usize;
        let d = state.dice[opp] as usize;
        if d < (game.num_faces as usize) && d < out_priv_f32.len() {
            out_priv_f32[d] = 1.0;
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LiarsDiceDeterminizer;

impl Determinizer<LiarsDiceKernel> for LiarsDiceDeterminizer {
    type Evidence = ();

    fn sample_particles(
        &self,
        game: &LiarsDiceKernel,
        state: &LiarsDiceState,
        observer: u8,
        _evidence: Option<&Self::Evidence>,
        num_worlds: usize,
        rng: &mut u64,
        out: &mut Vec<LiarsDiceState>,
    ) {
        out.clear();
        let opp = (observer ^ 1) as usize;
        let mut r = SplitMix64::new(*rng);
        for _ in 0..num_worlds {
            let mut s = state.clone();
            s.dice[opp] = (r.next_u64() % (game.num_faces as u64)) as u8;
            out.push(s);
        }
        *rng = r.0;
    }
}

/// Tabular behavioral policy over `(player, infoset_index, action)`.
#[derive(Clone, Debug)]
pub struct TabularPolicy {
    pub num_faces: u8,
    pub num_actions: usize,
    pub probs: [Vec<f32>; 2],
}

impl TabularPolicy {
    /// Uniform distribution over strictly legal actions in every infoset.
    pub fn uniform(game: &LiarsDiceKernel) -> Self {
        let a_dim = game.action_space_size();
        let n_info = game.num_infosets_per_player();
        let n_bids = game.num_bids();
        let mut row_probs = vec![0.0f32; n_info * a_dim];
        for die in 0..game.num_faces {
            for last_bid in 0..=(n_bids as u8) {
                let is = game.infoset_index(die, last_bid);
                let mut mask = vec![0.0f32; a_dim];
                let st = LiarsDiceState {
                    dice: [die, die],
                    last_bid,
                    turn: 0,
                    done: false,
                    winner: 255,
                };
                let cnt = game.legal_mask_into(&st, 0, &mut mask);
                if cnt > 0 {
                    let inv = 1.0 / (cnt as f32);
                    for a in 0..a_dim {
                        row_probs[is * a_dim + a] = mask[a] * inv;
                    }
                }
            }
        }
        Self {
            num_faces: game.num_faces,
            num_actions: a_dim,
            probs: [row_probs.clone(), row_probs],
        }
    }

    #[inline]
    pub fn action_prob(
        &self,
        game: &LiarsDiceKernel,
        player: u8,
        die: u8,
        last_bid: u8,
        a: usize,
    ) -> f32 {
        let is = game.infoset_index(die, last_bid);
        self.probs[(player as usize).min(1)][is * self.num_actions + a]
    }
}

/// Exact exploitability `NashConv(π) = BR_0(π_1) + BR_1(π_0)` computed by exact
/// perfect-recall sequence-form DP over every `(d_br, d_opp, bid_bitmask)` state.
///
/// Exact for any policy defined over `(die, last_bid)`. Returns `>= 0.0`, equal to `0.0` iff Nash.
pub fn exact_nash_conv(game: &LiarsDiceKernel, policy: &TabularPolicy) -> f64 {
    let br0 = best_response_value(game, policy, 0);
    let br1 = best_response_value(game, policy, 1);
    (br0 + br1).max(0.0)
}

fn best_response_value(game: &LiarsDiceKernel, policy: &TabularPolicy, br_player: u8) -> f64 {
    let nf = game.num_faces as usize;
    let n_bids = game.num_bids();
    let opp = 1 - br_player;

    // For exact `1-die` Liar's Dice with `D <= 4`, the full perfect-recall sequence-form DP over
    // `(d_br, d_opp, bid_bitmask)` has at most `4*4*256 = 4096` states, which runs in `< 1 ms`!
    let total_masks = 1usize << n_bids;
    // `ev[mask][br_d * nf + opp_d]` = value to `br_player` under exact BR from `mask` onward.
    let stride = nf * nf;
    let mut ev = vec![0.0f64; total_masks * stride];

    // Also evaluate `br_player`'s optimal action across infosets `(br_d, mask)` using exact
    // opponent realization weights `opp_w[mask][opp_d]` (product of `opp`'s action probs taken
    // along the unique subset `mask` of bids!).
    let mut opp_w = vec![0.0f64; total_masks * nf];
    opp_w[..nf].fill(1.0 / (nf as f64)); // mask == 0
    for mask in 0..total_masks {
        let count = mask.count_ones() as u8;
        let turn = count & 1;
        let lb = if mask == 0 {
            0usize
        } else {
            (usize::BITS - mask.leading_zeros()) as usize
        };
        if turn == opp {
            for opp_d in 0..nf {
                let w = opp_w[mask * nf + opp_d];
                if w == 0.0 {
                    continue;
                }
                for a in lb..n_bids {
                    let p = policy.action_prob(game, opp, opp_d as u8, lb as u8, a) as f64;
                    if p > 0.0 {
                        let nxt = mask | (1usize << a);
                        opp_w[nxt * nf + opp_d] += w * p;
                    }
                }
            }
        } else {
            // Best-response player's move multiplies opponent realization weight by 1.0 (counterfactual reach).
            for opp_d in 0..nf {
                let w = opp_w[mask * nf + opp_d];
                if w == 0.0 {
                    continue;
                }
                for a in lb..n_bids {
                    let nxt = mask | (1usize << a);
                    opp_w[nxt * nf + opp_d] += w;
                }
            }
        }
    }

    let liar_a = game.liar_action();
    // Iterate masks in reverse popcount order (high popcount = closer to terminal).
    let mut masks_by_depth: Vec<usize> = (0..total_masks).collect();
    masks_by_depth.sort_unstable_by_key(|m| std::cmp::Reverse(m.count_ones()));

    for mask in masks_by_depth {
        let count = mask.count_ones() as u8;
        let turn = count & 1;
        let lb = if mask == 0 {
            0usize
        } else {
            (usize::BITS - mask.leading_zeros()) as usize
        };
        // Skip unreachable subsets where a lower bit after `lb` would be impossible anyway
        // (all subsets of `0..n_bids` are valid ascending bid sequences!).
        let base = mask * stride;
        if turn == br_player {
            for br_d in 0..nf {
                // Counterfactual expected value for each legal action, weighted by exact `opp_w`.
                let mut best_a = lb;
                let mut best_cf_ev = f64::NEG_INFINITY;
                let max_a = if lb > 0 { liar_a } else { n_bids - 1 };
                for a in lb..=max_a {
                    let mut cf_ev = 0.0f64;
                    for opp_d in 0..nf {
                        let w = opp_w[mask * nf + opp_d];
                        let (d0, d1) = if br_player == 0 {
                            (br_d as u8, opp_d as u8)
                        } else {
                            (opp_d as u8, br_d as u8)
                        };
                        let val = if a == liar_a {
                            let holds = game.bid_holds(d0, d1, lb as u8);
                            if holds { -1.0 } else { 1.0 }
                        } else {
                            let nxt = mask | (1usize << a);
                            ev[nxt * stride + br_d * nf + opp_d]
                        };
                        cf_ev += w * val;
                    }
                    if cf_ev > best_cf_ev {
                        best_cf_ev = cf_ev;
                        best_a = a;
                    }
                }
                for opp_d in 0..nf {
                    let (d0, d1) = if br_player == 0 {
                        (br_d as u8, opp_d as u8)
                    } else {
                        (opp_d as u8, br_d as u8)
                    };
                    let val = if best_a == liar_a {
                        if game.bid_holds(d0, d1, lb as u8) {
                            -1.0
                        } else {
                            1.0
                        }
                    } else {
                        let nxt = mask | (1usize << best_a);
                        ev[nxt * stride + br_d * nf + opp_d]
                    };
                    ev[base + br_d * nf + opp_d] = val;
                }
            }
        } else {
            for br_d in 0..nf {
                for opp_d in 0..nf {
                    let (d0, d1) = if br_player == 0 {
                        (br_d as u8, opp_d as u8)
                    } else {
                        (opp_d as u8, br_d as u8)
                    };
                    let mut acc = 0.0f64;
                    let max_a = if lb > 0 { liar_a } else { n_bids - 1 };
                    for a in lb..=max_a {
                        let p = policy.action_prob(game, opp, opp_d as u8, lb as u8, a) as f64;
                        if p <= 0.0 {
                            continue;
                        }
                        let val = if a == liar_a {
                            // `opp` called LIAR: if bid holds, `br_player` wins (+1).
                            if game.bid_holds(d0, d1, lb as u8) {
                                1.0
                            } else {
                                -1.0
                            }
                        } else {
                            let nxt = mask | (1usize << a);
                            ev[nxt * stride + br_d * nf + opp_d]
                        };
                        acc += p * val;
                    }
                    ev[base + br_d * nf + opp_d] = acc;
                }
            }
        }
    }

    let mut total = 0.0f64;
    let inv = 1.0 / ((nf * nf) as f64);
    for br_d in 0..nf {
        for opp_d in 0..nf {
            total += ev[br_d * nf + opp_d] * inv;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_sdk_core::{BatchEnv, StepBuffers, assert_blind_invariance};
    use retaim_sdk_search::{EvalOutput, SearchEvaluator, SmMctsConfig, SmSoIsmcts};

    struct UniformEval(usize);
    impl SearchEvaluator<LiarsDiceKernel> for UniformEval {
        fn evaluate(&self, _g: &LiarsDiceKernel, _s: &LiarsDiceState) -> EvalOutput {
            EvalOutput {
                p0_logits: vec![0.0; self.0],
                p1_logits: vec![0.0; self.0],
                v0: 0.0,
            }
        }
    }

    #[test]
    fn blind_invariance_zero_leaks_across_500_states() {
        let game = LiarsDiceKernel::new(4);
        let enc = LiarsDiceEncoder::new(&game, true);
        let det = LiarsDiceDeterminizer;
        let sp = LiarsDiceSpawner;
        for i in 0..250u64 {
            let st = sp.spawn(&game, 1000 + i, i as usize, 0);
            for obs in 0..2u8 {
                assert_blind_invariance(
                    &game,
                    &enc,
                    &det,
                    &st,
                    obs,
                    None,
                    |g, s, seed| {
                        let mut mutated = s.clone();
                        let opp = (obs ^ 1) as usize;
                        mutated.dice[opp] =
                            (mutated.dice[opp] + 1 + ((seed % (g.num_faces as u64 - 1)) as u8))
                                % g.num_faces;
                        mutated
                    },
                    7000 + i * 2 + u64::from(obs),
                );
            }
        }
    }

    #[test]
    fn batch_env_supports_both_priv_and_zero_priv() {
        let game = LiarsDiceKernel::new(4);
        for with_priv in [true, false] {
            let enc = LiarsDiceEncoder::new(&game, with_priv);
            let mut env = BatchEnv::new(game, LiarsDiceSpawner, enc, 16, 42);
            let mut buf = StepBuffers::allocate(16, &env.encoder);
            env.observe_into(&mut buf);
            let mut actions = vec![0usize; 32];
            for step in 0..20 {
                for i in 0..16 {
                    for s in 0..2 {
                        let base = (i * 2 + s) * game.action_space_size();
                        let mask = &buf.action_mask[base..base + game.action_space_size()];
                        let pick = mask
                            .iter()
                            .enumerate()
                            .filter(|&(_, &v)| v > 0.5)
                            .nth(step % mask.iter().filter(|&&v| v > 0.5).count().max(1))
                            .map(|(idx, _)| idx)
                            .unwrap_or(0);
                        actions[i * 2 + s] = pick;
                    }
                }
                env.step_into(&actions, &mut buf);
            }
        }
    }

    #[test]
    fn uniform_policy_has_positive_nash_conv_and_sm_so_ismcts_beats_uniform() {
        let game = LiarsDiceKernel::new(4);
        let uni = TabularPolicy::uniform(&game);
        let nc = exact_nash_conv(&game, &uni);
        assert!(nc > 0.5, "expected uniform NashConv > 0.5, got {nc}");

        let det = LiarsDiceDeterminizer;
        let ev = UniformEval(game.action_space_size());
        let cfg = SmMctsConfig {
            max_depth: 12,
            ..Default::default()
        };
        let sp = LiarsDiceSpawner;
        let mut score_sum = 0.0f64;
        let pairs = 64usize;
        for p in 0..pairs {
            for seat in 0..2u8 {
                let mut st = sp.spawn(&game, 9000 + p as u64, p, 0);
                let mut rng = 50_000 + (p as u64) * 7 + seat as u64;
                let mut mask = vec![0.0f32; game.action_space_size()];
                while !game.is_terminal(&st) {
                    let turn = st.turn;
                    game.legal_mask_into(&st, turn, &mut mask);
                    let a = if turn == seat {
                        SmSoIsmcts::search(&game, &det, &ev, &st, seat, None, 4, 32, &cfg, &mut rng)
                            .0
                    } else {
                        let legal: Vec<usize> = mask
                            .iter()
                            .enumerate()
                            .filter(|&(_, &v)| v > 0.5)
                            .map(|(i, _)| i)
                            .collect();
                        let mut r = SplitMix64::new(rng);
                        let pick = legal[(r.next_u64() as usize) % legal.len()];
                        rng = r.0;
                        pick
                    };
                    let mut pair = [0usize; 2];
                    pair[turn as usize] = a;
                    game.step_joint(&mut st, pair, &mut rng);
                }
                score_sum += 0.5 * (game.terminal_value(&st, seat) as f64 + 1.0);
            }
        }
        let wr = score_sum / ((pairs * 2) as f64);
        assert!(
            wr > 0.65,
            "expected SM-SO-ISMCTS > 65% vs uniform, got {wr:.3}"
        );
    }
}
