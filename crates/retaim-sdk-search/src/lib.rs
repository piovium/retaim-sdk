// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Game-agnostic simultaneous-move Single-Observer ISMCTS (`SM-SO-ISMCTS`) with
//! Hybrid Prior-Anchored Exp3-IX selection (branching-scaled `eta`, linear visit
//! weighting) at simultaneous nodes, PUCT at single-actor/alternating nodes,
//! stochastic outcome-keyed child edges (preventing state-aliasing illegal moves),
//! and wave-batchable `begin_sim` / `finish_eval` execution.

use std::collections::HashMap;

use rayon::prelude::*;
use retaim_sdk_core::{Determinizer, GameKernel, SplitMix64};

/// Hyperparameters for Hybrid Prior-Anchored Exp3-IX / PUCT `SM-SO-ISMCTS`.
#[derive(Clone, Copy, Debug)]
pub struct SmMctsConfig {
    pub c_puct: f32,
    pub fpu_reduction: f32,
    pub exp3_c: f32,
    pub max_depth: u16,
    pub max_auto_steps: usize,
    /// Discount factor used at single-player (`num_players() == 1`) backups.
    pub gamma: f32,
}

impl Default for SmMctsConfig {
    fn default() -> Self {
        Self {
            c_puct: 1.5,
            fpu_reduction: 0.25,
            exp3_c: 2.0,
            max_depth: 32,
            max_auto_steps: 32,
            gamma: 1.0,
        }
    }
}

/// Public policy logits for both seats and zero-sum value from seat 0's perspective.
#[derive(Clone, Debug)]
pub struct EvalOutput {
    pub p0_logits: Vec<f32>,
    pub p1_logits: Vec<f32>,
    pub v0: f32,
}

/// Evaluator trait backing synchronous `SmSoIsmcts`.
pub trait SearchEvaluator<G: GameKernel>: Sync {
    fn evaluate(&self, game: &G, state: &G::State) -> EvalOutput;

    fn evaluate_batch(&self, game: &G, states: &[&G::State]) -> Vec<EvalOutput> {
        states.par_iter().map(|s| self.evaluate(game, s)).collect()
    }
}

fn masked_softmax(legal: &[usize], logits: &[f32]) -> Vec<f32> {
    let k = legal.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![1.0];
    }
    let mut max_l = f32::NEG_INFINITY;
    for &a in legal {
        let l = logits.get(a).copied().unwrap_or(0.0);
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() {
        return vec![1.0 / (k as f32); k];
    }
    let mut out = Vec::with_capacity(k);
    let mut sum = 0.0f32;
    for &a in legal {
        let l = logits.get(a).copied().unwrap_or(0.0);
        let e = if l.is_finite() {
            (l - max_l).exp()
        } else {
            0.0
        };
        out.push(e);
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for p in &mut out {
            *p *= inv;
        }
        out
    } else {
        vec![1.0 / (k as f32); k]
    }
}

#[inline]
fn fnv_mix(h: &mut u64, v: u64) {
    *h ^= v;
    *h = h.wrapping_mul(0x0100_0000_01b3);
}

fn compute_outcome_key<G: GameKernel>(game: &G, state: &G::State, scratch: &mut [f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let active = game.active_actors(state);
    fnv_mix(&mut h, active as u64);
    let n_players = game.num_players().min(2);
    for seat in 0..n_players {
        fnv_mix(&mut h, game.public_infoset_hash(state, seat).unwrap_or(0));
    }
    for seat in 0..n_players {
        fnv_mix(&mut h, 0xA0 + seat as u64);
        if (active & (1 << seat)) != 0 {
            game.legal_mask_into(state, seat, scratch);
            for (idx, &v) in scratch.iter().enumerate() {
                if v > 0.5 {
                    fnv_mix(&mut h, idx as u64);
                }
            }
        }
    }
    h
}

fn collect_legal<G: GameKernel>(
    game: &G,
    state: &G::State,
    seat: u8,
    scratch: &mut [f32],
) -> Vec<usize> {
    let active = game.active_actors(state);
    if seat >= game.num_players() || (active & (1 << seat)) == 0 {
        return vec![0];
    }
    game.legal_mask_into(state, seat, scratch);
    let mut legal = Vec::new();
    for (idx, &v) in scratch.iter().enumerate() {
        if v > 0.5 {
            legal.push(idx);
        }
    }
    if legal.is_empty() {
        legal.push(0);
    }
    legal
}

fn legal_matches<G: GameKernel>(
    game: &G,
    state: &G::State,
    node: &SmNode,
    scratch: &mut [f32],
) -> bool {
    let active = game.active_actors(state);
    let n_players = game.num_players().min(2);
    for seat in 0..2u8 {
        if seat >= n_players || (active & (1 << seat)) == 0 {
            if node.legal_actions[seat as usize].len() != 1
                || node.legal_actions[seat as usize][0] != 0
            {
                return false;
            }
            continue;
        }
        let n_legal = game.legal_mask_into(state, seat, scratch);
        let expected = &node.legal_actions[seat as usize];
        if expected.len() != n_legal.max(1) {
            return false;
        }
        if n_legal == 0 {
            if expected[0] != 0 {
                return false;
            }
            continue;
        }
        for &a in expected {
            if a >= scratch.len() || scratch[a] <= 0.5 {
                return false;
            }
        }
    }
    true
}

fn auto_advance_forced<G: GameKernel>(
    game: &G,
    state: &mut G::State,
    rng: &mut u64,
    max_auto_steps: usize,
    gamma: f32,
    scratch: &mut [f32],
) -> (f32, f32) {
    let n_players = game.num_players();
    let is_sp = n_players == 1;
    let mut rew_acc = 0.0f32;
    let mut disc = 1.0f32;
    for _ in 0..max_auto_steps {
        if game.is_terminal(state) {
            return (rew_acc, disc);
        }
        let active = game.active_actors(state);
        if active == 0 {
            return (rew_acc, disc);
        }
        let mut chosen = [0usize; 2];
        let mut any_choice = false;
        for seat in 0..n_players.min(2) {
            if (active & (1 << seat)) == 0 {
                continue;
            }
            let n_legal = game.legal_mask_into(state, seat, scratch);
            if n_legal > 1 {
                any_choice = true;
                break;
            }
            chosen[seat as usize] = scratch.iter().position(|&v| v > 0.5).unwrap_or(0);
        }
        if any_choice {
            return (rew_acc, disc);
        }
        let info = game.step_joint(state, chosen, rng);
        if is_sp {
            rew_acc += disc * info.reward[0];
            disc *= gamma;
        }
    }
    (rew_acc, disc)
}

#[derive(Clone, Copy, Debug)]
struct PathStep {
    node_idx: usize,
    i0: usize,
    i1: usize,
    p0: f32,
    p1: f32,
    gamma0: f32,
    gamma1: f32,
    step_rew: f32,
    step_disc: f32,
}

/// One arena node maintaining independent edge statistics for seat 0 and seat 1.
#[derive(Clone, Debug)]
pub struct SmNode {
    pub visits: u32,
    pub total_w: [f32; 2],
    pub legal_actions: [Vec<usize>; 2],
    pub priors: [Vec<f32>; 2],
    pub edge_n: [Vec<u32>; 2],
    pub edge_w: [Vec<f32>; 2],
    pub edge_lin_w: [Vec<f64>; 2],
    pub cum_loss: [Vec<f32>; 2],
    pub children: HashMap<(u32, u32, u64), usize>,
}

impl SmNode {
    fn new(
        legal0: Vec<usize>,
        prior0: Vec<f32>,
        legal1: Vec<usize>,
        prior1: Vec<f32>,
        v0: f32,
    ) -> Self {
        let n0 = legal0.len();
        let n1 = legal1.len();
        Self {
            visits: 1,
            total_w: [v0, -v0],
            legal_actions: [legal0, legal1],
            priors: [prior0, prior1],
            edge_n: [vec![0; n0], vec![0; n1]],
            edge_w: [vec![0.0; n0], vec![0.0; n1]],
            edge_lin_w: [vec![0.0; n0], vec![0.0; n1]],
            cum_loss: [vec![0.0; n0], vec![0.0; n1]],
            children: HashMap::new(),
        }
    }

    /// Select local action indices `(i0, i1)` using branching-scaled Prior-Anchored Exp3-IX
    /// when both seats have `>= 2` choices (`gamma > 0.0`) and PUCT otherwise (`gamma == 0.0`).
    #[inline]
    pub fn select_joint_local(
        &self,
        cfg: &SmMctsConfig,
        rng: &mut u64,
    ) -> (usize, usize, f32, f32, f32, f32) {
        let k0 = self.legal_actions[0].len();
        let k1 = self.legal_actions[1].len();
        if k0 >= 2 && k1 >= 2 {
            let visits_f = self.visits.max(1) as f32;
            let mut chosen = [0usize; 2];
            let mut probs = [1.0f32; 2];
            let mut gammas = [0.0f32; 2];
            let mut r = SplitMix64::new(*rng);
            for seat in 0..2usize {
                let k = self.legal_actions[seat].len();
                let kf = k as f32;
                let eta = (cfg.exp3_c * (kf.ln() / (kf * visits_f)).sqrt()).min(0.5);
                let gamma_ix = 0.5 * eta;
                gammas[seat] = gamma_ix;

                let mut stack_logits = [0.0f32; 32];
                let mut heap_logits: Vec<f32>;
                let logits: &mut [f32] = if k <= stack_logits.len() {
                    &mut stack_logits[..k]
                } else {
                    heap_logits = vec![0.0f32; k];
                    &mut heap_logits[..]
                };
                let mut max_l = f32::NEG_INFINITY;
                for i in 0..k {
                    let l = self.priors[seat][i].max(1e-6).ln() - eta * self.cum_loss[seat][i];
                    logits[i] = l;
                    if l > max_l {
                        max_l = l;
                    }
                }
                let mut sum_e = 0.0f32;
                for l in logits.iter_mut() {
                    let e = (*l - max_l).exp();
                    *l = e;
                    sum_e += e;
                }
                let inv = if sum_e > 0.0 && sum_e.is_finite() {
                    1.0 / sum_e
                } else {
                    1.0 / kf
                };
                for p in logits.iter_mut() {
                    *p = if sum_e > 0.0 && sum_e.is_finite() {
                        *p * inv
                    } else {
                        inv
                    };
                }
                let mut pick = r.next_f32();
                let mut idx = k - 1;
                for (i, &p) in logits.iter().enumerate() {
                    if pick < p {
                        idx = i;
                        break;
                    }
                    pick -= p;
                }
                chosen[seat] = idx;
                probs[seat] = logits[idx];
            }
            *rng = r.0;
            return (
                chosen[0], chosen[1], probs[0], probs[1], gammas[0], gammas[1],
            );
        }

        let mut chosen = [0usize; 2];
        let parent_n = self.visits.max(1) as f32;
        let sqrt_n = parent_n.sqrt();
        for (seat, out_idx) in chosen.iter_mut().enumerate() {
            let k = self.legal_actions[seat].len();
            if k <= 1 {
                *out_idx = 0;
                continue;
            }
            let parent_q = self.total_w[seat] / parent_n;
            let fpu = parent_q - cfg.fpu_reduction;
            let mut best_i = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for i in 0..k {
                let ni = self.edge_n[seat][i];
                let q = if ni > 0 {
                    self.edge_w[seat][i] / (ni as f32)
                } else {
                    fpu
                };
                let u = cfg.c_puct * self.priors[seat][i] * sqrt_n / (1.0 + ni as f32);
                let score = q + u;
                if score > best_score {
                    best_score = score;
                    best_i = i;
                }
            }
            *out_idx = best_i;
        }
        (chosen[0], chosen[1], 0.0, 0.0, 0.0, 0.0)
    }
}

/// Result of advancing one simulation down a determinized world tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimStep {
    Terminal(f32),
    NeedsEval,
}

/// Wave-batchable single-world Hybrid Prior-Anchored Exp3-IX / PUCT tree.
#[derive(Clone, Debug)]
pub struct SmWorldSearch<S> {
    pub nodes: Vec<SmNode>,
    pub root_state: S,
    pub rng: u64,
    pending_path: Vec<PathStep>,
    pending_parent: Option<(usize, u32, u32, u64)>,
    pending_leaf: Option<S>,
    pending_expand_node: bool,
    scratch_mask: Vec<f32>,
}

impl<S: Clone> SmWorldSearch<S> {
    pub fn new(root_state: S, action_dim: usize, seed: u64) -> Self {
        Self {
            nodes: Vec::new(),
            root_state,
            rng: seed,
            pending_path: Vec::new(),
            pending_parent: None,
            pending_leaf: None,
            pending_expand_node: false,
            scratch_mask: vec![0.0f32; action_dim.max(1)],
        }
    }

    pub fn pending_leaf_state(&self) -> Option<&S> {
        self.pending_leaf.as_ref()
    }

    fn backup(&mut self, v0: f32) {
        let mut acc0 = v0;
        let loss0 = (0.5 * (1.0 - v0)).clamp(0.0, 1.0);
        let loss1 = (0.5 * (1.0 + v0)).clamp(0.0, 1.0);
        for step in self.pending_path.drain(..).rev() {
            acc0 = step.step_rew + step.step_disc * acc0;
            let w = [acc0, -acc0];
            let n = &mut self.nodes[step.node_idx];
            n.visits = n.visits.saturating_add(1);
            let w_lin = n.visits as f64;
            n.total_w[0] += w[0];
            n.total_w[1] += w[1];
            n.edge_n[0][step.i0] = n.edge_n[0][step.i0].saturating_add(1);
            n.edge_w[0][step.i0] += w[0];
            n.edge_lin_w[0][step.i0] += w_lin;
            n.edge_n[1][step.i1] = n.edge_n[1][step.i1].saturating_add(1);
            n.edge_w[1][step.i1] += w[1];
            n.edge_lin_w[1][step.i1] += w_lin;
            if step.gamma0 > 0.0 {
                n.cum_loss[0][step.i0] += loss0 / (step.p0 + step.gamma0);
            }
            if step.gamma1 > 0.0 {
                n.cum_loss[1][step.i1] += loss1 / (step.p1 + step.gamma1);
            }
        }
    }

    /// Descend the tree until reaching a terminal state or an unevaluated leaf.
    pub fn begin_sim<G: GameKernel<State = S>>(&mut self, game: &G, cfg: &SmMctsConfig) -> SimStep {
        debug_assert!(
            self.pending_leaf.is_none(),
            "finish_eval must be called first"
        );
        self.pending_path.clear();
        self.pending_parent = None;
        self.pending_expand_node = false;

        if self.nodes.is_empty() {
            if game.is_terminal(&self.root_state) {
                return SimStep::Terminal(game.terminal_value(&self.root_state, 0));
            }
            self.pending_leaf = Some(self.root_state.clone());
            self.pending_expand_node = true;
            return SimStep::NeedsEval;
        }

        let is_sp = game.num_players() == 1;
        let mut cur = self.root_state.clone();
        let mut node_idx = 0usize;
        for depth in 0..cfg.max_depth {
            let (i0, i1, p0, p1, gamma0, gamma1) =
                self.nodes[node_idx].select_joint_local(cfg, &mut self.rng);
            let a0 = self.nodes[node_idx].legal_actions[0][i0];
            let a1 = self.nodes[node_idx].legal_actions[1][i1];

            let info = game.step_joint(&mut cur, [a0, a1], &mut self.rng);
            let (auto_rew, auto_disc) = auto_advance_forced(
                game,
                &mut cur,
                &mut self.rng,
                cfg.max_auto_steps,
                cfg.gamma,
                &mut self.scratch_mask,
            );
            let (step_rew, step_disc) = if is_sp {
                (info.reward[0] + cfg.gamma * auto_rew, cfg.gamma * auto_disc)
            } else {
                (0.0, 1.0)
            };
            self.pending_path.push(PathStep {
                node_idx,
                i0,
                i1,
                p0,
                p1,
                gamma0,
                gamma1,
                step_rew,
                step_disc,
            });

            if game.is_terminal(&cur) {
                let v0 = game.terminal_value(&cur, 0);
                self.backup(v0);
                return SimStep::Terminal(v0);
            }

            let outcome_key = compute_outcome_key(game, &cur, &mut self.scratch_mask);
            let key = (a0 as u32, a1 as u32, outcome_key);
            if let Some(&child_idx) = self.nodes[node_idx].children.get(&key)
                && legal_matches(game, &cur, &self.nodes[child_idx], &mut self.scratch_mask)
            {
                node_idx = child_idx;
            } else {
                self.pending_parent = Some((node_idx, key.0, key.1, key.2));
                self.pending_expand_node = depth + 1 < cfg.max_depth;
                self.pending_leaf = Some(cur);
                return SimStep::NeedsEval;
            }
        }

        // Depth cap reached on an existing node.
        self.pending_parent = None;
        self.pending_expand_node = false;
        self.pending_leaf = Some(cur);
        SimStep::NeedsEval
    }

    /// Complete the pending leaf evaluation, optionally expanding a node, and backpropagate.
    pub fn finish_eval<G: GameKernel<State = S>>(
        &mut self,
        game: &G,
        p0_logits: &[f32],
        p1_logits: &[f32],
        v0: f32,
    ) {
        let Some(leaf) = self.pending_leaf.take() else {
            return;
        };
        let eff_v0 = if v0.is_finite() {
            v0.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if self.pending_expand_node {
            let l0 = collect_legal(game, &leaf, 0, &mut self.scratch_mask);
            let l1 = collect_legal(game, &leaf, 1, &mut self.scratch_mask);
            let pr0 = masked_softmax(&l0, p0_logits);
            let pr1 = masked_softmax(&l1, p1_logits);
            let child_idx = self.nodes.len();
            self.nodes.push(SmNode::new(l0, pr0, l1, pr1, eff_v0));
            if let Some((parent_idx, k0, k1, outcome_key)) = self.pending_parent.take() {
                self.nodes[parent_idx]
                    .children
                    .insert((k0, k1, outcome_key), child_idx);
            }
        }
        self.pending_expand_node = false;
        self.pending_parent = None;
        self.backup(eff_v0);
    }

    /// Write linearly weighted normalized root visit distribution for `observer` into `out`.
    pub fn root_visit_probs(&self, observer: u8, action_dim: usize, out: &mut [f32]) {
        out[..action_dim].fill(0.0);
        let Some(root) = self.nodes.first() else {
            return;
        };
        let s = (observer as usize).min(1);
        let total_w: f64 = root.edge_lin_w[s].iter().sum();
        if total_w > 0.0 {
            let inv = 1.0 / total_w;
            for (&a, &wl) in root.legal_actions[s].iter().zip(root.edge_lin_w[s].iter()) {
                if a < action_dim {
                    out[a] = (wl * inv) as f32;
                }
            }
        } else {
            for (&a, &p) in root.legal_actions[s].iter().zip(root.priors[s].iter()) {
                if a < action_dim {
                    out[a] = p;
                }
            }
        }
    }

    pub fn root_value(&self, observer: u8) -> f32 {
        let Some(root) = self.nodes.first() else {
            return 0.0;
        };
        let s = (observer as usize).min(1);
        root.total_w[s] / (root.visits.max(1) as f32)
    }

    pub fn root_edge_q(&self, observer: u8, action_idx: usize) -> f32 {
        let Some(root) = self.nodes.first() else {
            return f32::NEG_INFINITY;
        };
        let s = (observer as usize).min(1);
        if let Some(pos) = root.legal_actions[s].iter().position(|&a| a == action_idx) {
            let ni = root.edge_n[s][pos];
            if ni > 0 {
                return root.edge_w[s][pos] / (ni as f32);
            }
        }
        f32::NEG_INFINITY
    }
}

/// Multi-world Hybrid Prior-Anchored Exp3-IX / PUCT `SM-SO-ISMCTS` coordinator.
pub struct SmSoIsmcts;

impl SmSoIsmcts {
    /// Pool normalized root distributions across determinized worlds and pick best legal action.
    pub fn select_from_roots<S: Clone>(
        trees: &[SmWorldSearch<S>],
        observer: u8,
        legal_mask: &[f32],
    ) -> (usize, Vec<f32>, f32) {
        let action_dim = legal_mask.len();
        let n_legal = legal_mask.iter().filter(|&&v| v > 0.5).count();
        let first_legal = legal_mask.iter().position(|&v| v > 0.5).unwrap_or(0);
        if trees.is_empty() || n_legal <= 1 {
            let mut probs = vec![0.0f32; action_dim];
            if first_legal < action_dim {
                probs[first_legal] = 1.0;
            }
            return (first_legal, probs, 0.0);
        }

        let mut pooled = vec![0.0f32; action_dim];
        let mut wp = vec![0.0f32; action_dim];
        let mut q_sum = vec![0.0f32; action_dim];
        let mut q_cnt = vec![0u32; action_dim];
        let mut v_sum = 0.0f32;

        for tree in trees {
            tree.root_visit_probs(observer, action_dim, &mut wp);
            for a in 0..action_dim {
                pooled[a] += wp[a];
                let q = tree.root_edge_q(observer, a);
                if q.is_finite() {
                    q_sum[a] += q;
                    q_cnt[a] += 1;
                }
            }
            v_sum += tree.root_value(observer);
        }

        let inv_w = 1.0 / (trees.len() as f32);
        let mut sum_p = 0.0f32;
        for (a, p) in pooled.iter_mut().enumerate() {
            if legal_mask[a] > 0.5 {
                *p *= inv_w;
                sum_p += *p;
            } else {
                *p = 0.0;
            }
        }
        if sum_p > 0.0 {
            let inv_s = 1.0 / sum_p;
            for p in &mut pooled {
                *p *= inv_s;
            }
        } else {
            let uni = 1.0 / (n_legal.max(1) as f32);
            for (a, p) in pooled.iter_mut().enumerate() {
                *p = if legal_mask[a] > 0.5 { uni } else { 0.0 };
            }
        }

        let mut best_a = first_legal;
        let mut best_p = f32::NEG_INFINITY;
        let mut best_q = f32::NEG_INFINITY;
        for (a, &p) in pooled.iter().enumerate() {
            if legal_mask[a] <= 0.5 {
                continue;
            }
            let mean_q = if q_cnt[a] > 0 {
                q_sum[a] / (q_cnt[a] as f32)
            } else {
                f32::NEG_INFINITY
            };
            if p > best_p + 1e-6 || ((p - best_p).abs() <= 1e-6 && mean_q > best_q) {
                best_p = p;
                best_q = mean_q;
                best_a = a;
            }
        }
        (best_a, pooled, v_sum * inv_w)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search<G, D, E>(
        game: &G,
        determinizer: &D,
        evaluator: &E,
        state: &G::State,
        observer: u8,
        evidence: Option<&D::Evidence>,
        worlds: usize,
        sims_per_world: usize,
        cfg: &SmMctsConfig,
        rng: &mut u64,
    ) -> (usize, Vec<f32>, f32)
    where
        G: GameKernel,
        D: Determinizer<G>,
        E: SearchEvaluator<G>,
    {
        let action_dim = game.action_space_size();
        let mut mask = vec![0.0f32; action_dim];
        let n_legal = game.legal_mask_into(state, observer, &mut mask);
        if n_legal <= 1 {
            let only = mask.iter().position(|&v| v > 0.5).unwrap_or(0);
            let mut probs = vec![0.0f32; action_dim];
            if only < action_dim {
                probs[only] = 1.0;
            }
            return (only, probs, 0.0);
        }

        let k_worlds = worlds.max(1);
        let mut particles = Vec::with_capacity(k_worlds);
        determinizer.sample_particles(
            game,
            state,
            observer,
            evidence,
            k_worlds,
            rng,
            &mut particles,
        );
        *rng = SplitMix64::mix(*rng, 0x9E37_79B9_7F4A_7C15);
        let base_tree_seed = *rng;

        let total_iters = 1usize.saturating_add(sims_per_world);
        let mut trees = Vec::with_capacity(particles.len());
        for (wi, particle) in particles.into_iter().enumerate() {
            let seed = SplitMix64::mix(base_tree_seed, wi as u64);
            let mut tree = SmWorldSearch::new(particle, action_dim, seed);
            for _ in 0..total_iters {
                if let SimStep::NeedsEval = tree.begin_sim(game, cfg)
                    && let Some(leaf) = tree.pending_leaf_state()
                {
                    let ev = evaluator.evaluate(game, leaf);
                    tree.finish_eval(game, &ev.p0_logits, &ev.p1_logits, ev.v0);
                }
            }
            trees.push(tree);
        }
        Self::select_from_roots(&trees, observer, &mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_sdk_core::{StepInfo, TurnMode};

    #[derive(Clone)]
    struct MatrixState {
        done: bool,
        winner_v0: f32,
        stage: u8,
        branch: u8,
    }

    struct UniformEval(usize);
    impl<G: GameKernel> SearchEvaluator<G> for UniformEval {
        fn evaluate(&self, _game: &G, _state: &G::State) -> EvalOutput {
            EvalOutput {
                p0_logits: vec![0.0; self.0],
                p1_logits: vec![0.0; self.0],
                v0: 0.0,
            }
        }
    }

    struct IdentityDet;
    impl<G: GameKernel> Determinizer<G> for IdentityDet {
        type Evidence = ();
        fn sample_particles(
            &self,
            _game: &G,
            public_state: &G::State,
            _observer: u8,
            _evidence: Option<&()>,
            k: usize,
            _rng: &mut u64,
            out: &mut Vec<G::State>,
        ) {
            out.clear();
            for _ in 0..k {
                out.push(public_state.clone());
            }
        }
    }

    struct MatchingPennies;
    impl GameKernel for MatchingPennies {
        type State = MatrixState;
        fn num_players(&self) -> u8 {
            2
        }
        fn turn_mode(&self) -> TurnMode {
            TurnMode::Simultaneous
        }
        fn action_space_size(&self) -> usize {
            2
        }
        fn active_actors(&self, s: &Self::State) -> u8 {
            if s.done { 0 } else { 0b11 }
        }
        fn is_terminal(&self, s: &Self::State) -> bool {
            s.done
        }
        fn terminal_value(&self, s: &Self::State, p: u8) -> f32 {
            if p == 0 { s.winner_v0 } else { -s.winner_v0 }
        }
        fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
            out.fill(1.0);
            2
        }
        fn step_joint(&self, s: &mut Self::State, a: [usize; 2], _rng: &mut u64) -> StepInfo {
            s.done = true;
            s.winner_v0 = if a[0] == a[1] { 1.0 } else { -1.0 };
            StepInfo::default()
        }
    }

    struct DominantGame;
    impl GameKernel for DominantGame {
        type State = MatrixState;
        fn num_players(&self) -> u8 {
            2
        }
        fn turn_mode(&self) -> TurnMode {
            TurnMode::Simultaneous
        }
        fn action_space_size(&self) -> usize {
            2
        }
        fn active_actors(&self, s: &Self::State) -> u8 {
            if s.done { 0 } else { 0b11 }
        }
        fn is_terminal(&self, s: &Self::State) -> bool {
            s.done
        }
        fn terminal_value(&self, s: &Self::State, p: u8) -> f32 {
            if p == 0 { s.winner_v0 } else { -s.winner_v0 }
        }
        fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
            out.fill(1.0);
            2
        }
        fn step_joint(&self, s: &mut Self::State, a: [usize; 2], _rng: &mut u64) -> StepInfo {
            s.done = true;
            s.winner_v0 = match (a[0], a[1]) {
                (0, 0) => 1.0,
                (0, 1) => 0.2,
                (1, 0) => -0.2,
                _ => -1.0,
            };
            StepInfo::default()
        }
    }

    struct TwoStepTrap;
    impl GameKernel for TwoStepTrap {
        type State = MatrixState;
        fn num_players(&self) -> u8 {
            2
        }
        fn turn_mode(&self) -> TurnMode {
            TurnMode::Simultaneous
        }
        fn action_space_size(&self) -> usize {
            2
        }
        fn active_actors(&self, s: &Self::State) -> u8 {
            if s.done { 0 } else { 0b11 }
        }
        fn is_terminal(&self, s: &Self::State) -> bool {
            s.done
        }
        fn terminal_value(&self, s: &Self::State, p: u8) -> f32 {
            if p == 0 { s.winner_v0 } else { -s.winner_v0 }
        }
        fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
            out.fill(1.0);
            2
        }
        fn step_joint(&self, s: &mut Self::State, a: [usize; 2], _rng: &mut u64) -> StepInfo {
            if s.stage == 0 {
                if a[0] == 0 {
                    s.done = true;
                    s.winner_v0 = -0.5;
                } else {
                    s.stage = 1;
                }
            } else {
                s.done = true;
                s.winner_v0 = if a[0] == 0 { 1.0 } else { -1.0 };
            }
            StepInfo::default()
        }
    }

    struct StochasticDisjointGame;
    impl GameKernel for StochasticDisjointGame {
        type State = MatrixState;
        fn num_players(&self) -> u8 {
            2
        }
        fn turn_mode(&self) -> TurnMode {
            TurnMode::Simultaneous
        }
        fn action_space_size(&self) -> usize {
            4
        }
        fn active_actors(&self, s: &Self::State) -> u8 {
            if s.done { 0 } else { 0b11 }
        }
        fn is_terminal(&self, s: &Self::State) -> bool {
            s.done
        }
        fn terminal_value(&self, s: &Self::State, p: u8) -> f32 {
            if p == 0 { s.winner_v0 } else { -s.winner_v0 }
        }
        fn legal_mask_into(&self, s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
            out.fill(0.0);
            if s.stage == 0 || s.branch == 0 {
                out[0] = 1.0;
                out[1] = 1.0;
            } else {
                out[2] = 1.0;
                out[3] = 1.0;
            }
            2
        }
        fn step_joint(&self, s: &mut Self::State, a: [usize; 2], rng: &mut u64) -> StepInfo {
            let mut mask = [0.0f32; 4];
            self.legal_mask_into(s, 0, &mut mask);
            assert!(
                mask[a[0]] > 0.5 && mask[a[1]] > 0.5,
                "illegal action executed on stage={} branch={}: {a:?}",
                s.stage,
                s.branch
            );
            if s.stage == 0 {
                s.stage = 1;
                let mut r = SplitMix64::new(*rng);
                s.branch = if r.next_f32() < 0.5 { 0 } else { 1 };
                *rng = r.0;
                StepInfo {
                    stochastic: true,
                    truncated: false,
                    reward: [0.0; 2],
                }
            } else {
                s.done = true;
                s.winner_v0 = if a[0] == if s.branch == 0 { 0 } else { 2 } {
                    1.0
                } else {
                    -1.0
                };
                StepInfo::default()
            }
        }
    }

    struct AlternatingTwoStep;
    impl GameKernel for AlternatingTwoStep {
        type State = MatrixState;
        fn num_players(&self) -> u8 {
            2
        }
        fn turn_mode(&self) -> TurnMode {
            TurnMode::Alternating
        }
        fn action_space_size(&self) -> usize {
            2
        }
        fn active_actors(&self, s: &Self::State) -> u8 {
            if s.done {
                0
            } else if s.stage == 0 {
                0b01
            } else {
                0b10
            }
        }
        fn is_terminal(&self, s: &Self::State) -> bool {
            s.done
        }
        fn terminal_value(&self, s: &Self::State, p: u8) -> f32 {
            if p == 0 { s.winner_v0 } else { -s.winner_v0 }
        }
        fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
            out.fill(1.0);
            2
        }
        fn step_joint(&self, s: &mut Self::State, a: [usize; 2], _rng: &mut u64) -> StepInfo {
            if s.stage == 0 {
                s.stage = 1;
                s.branch = a[0] as u8;
            } else {
                s.done = true;
                // P0 action 0 allows P1 to win (+1 for P1 -> -1 for P0); P0 action 1 guarantees +0.5 for P0.
                s.winner_v0 = if s.branch == 0 {
                    if a[1] == 0 { -1.0 } else { 1.0 }
                } else {
                    0.5
                };
            }
            StepInfo::default()
        }
    }

    struct SinglePlayerTwoStep;
    impl GameKernel for SinglePlayerTwoStep {
        type State = MatrixState;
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
        fn terminal_value(&self, s: &Self::State, _p: u8) -> f32 {
            s.winner_v0
        }
        fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
            out.fill(1.0);
            2
        }
        fn step_joint(&self, s: &mut Self::State, a: [usize; 2], _rng: &mut u64) -> StepInfo {
            if s.stage == 0 {
                s.stage = 1;
                s.branch = a[0] as u8;
            } else {
                s.done = true;
                s.winner_v0 = if s.branch == 1 && a[0] == 1 {
                    1.0
                } else {
                    -0.5
                };
            }
            StepInfo::default()
        }
    }

    #[test]
    fn matching_pennies_exp3ix_avoids_stackelberg_cheat() {
        let g = MatchingPennies;
        let det = IdentityDet;
        let ev = UniformEval(2);
        let cfg = SmMctsConfig::default();
        let st = MatrixState {
            done: false,
            winner_v0: 0.0,
            stage: 0,
            branch: 0,
        };
        let mut r0 = 1u64;
        let mut r1 = 2u64;
        let (_, p0, v0) = SmSoIsmcts::search(&g, &det, &ev, &st, 0, None, 1, 400, &cfg, &mut r0);
        let (_, p1, v1) = SmSoIsmcts::search(&g, &det, &ev, &st, 1, None, 1, 400, &cfg, &mut r1);
        assert!((p0[0] - 0.5).abs() < 0.15, "p0={p0:?}");
        assert!((p1[0] - 0.5).abs() < 0.15, "p1={p1:?}");
        assert!(v0.abs() < 0.15, "v0={v0}");
        assert!(v1.abs() < 0.15, "v1={v1}");
    }

    #[test]
    fn strictly_dominant_simultaneous_game_converges_to_nash() {
        let g = DominantGame;
        let det = IdentityDet;
        let ev = UniformEval(2);
        let cfg = SmMctsConfig::default();
        let st = MatrixState {
            done: false,
            winner_v0: 0.0,
            stage: 0,
            branch: 0,
        };
        let mut r0 = 7u64;
        let mut r1 = 8u64;
        let (a0, p0, _) = SmSoIsmcts::search(&g, &det, &ev, &st, 0, None, 1, 500, &cfg, &mut r0);
        let (a1, p1, _) = SmSoIsmcts::search(&g, &det, &ev, &st, 1, None, 1, 500, &cfg, &mut r1);
        assert_eq!(a0, 0);
        assert_eq!(a1, 1);
        assert!(p0[0] > 0.85, "p0={p0:?}");
        assert!(p1[1] > 0.80, "p1={p1:?}");
    }

    #[test]
    fn two_step_simultaneous_tree_finds_winning_line() {
        let g = TwoStepTrap;
        let det = IdentityDet;
        let ev = UniformEval(2);
        let cfg = SmMctsConfig::default();
        let st = MatrixState {
            done: false,
            winner_v0: 0.0,
            stage: 0,
            branch: 0,
        };
        let mut r = 99u64;
        let (best, probs, v0) =
            SmSoIsmcts::search(&g, &det, &ev, &st, 0, None, 1, 200, &cfg, &mut r);
        assert_eq!(best, 1, "probs={probs:?}");
        assert!(probs[1] > 0.80, "probs={probs:?}");
        assert!(v0 > 0.50, "v0={v0}");
    }

    #[test]
    fn stochastic_disjoint_legality_never_executes_illegal_action() {
        let g = StochasticDisjointGame;
        let det = IdentityDet;
        let ev = UniformEval(4);
        let cfg = SmMctsConfig::default();
        let st = MatrixState {
            done: false,
            winner_v0: 0.0,
            stage: 0,
            branch: 0,
        };
        let mut r = 2026u64;
        let (best, probs, _) =
            SmSoIsmcts::search(&g, &det, &ev, &st, 0, None, 1, 200, &cfg, &mut r);
        assert!(best <= 1, "root illegal: {best}");
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn alternating_and_single_player_search_soundness() {
        let det = IdentityDet;
        let ev = UniformEval(2);
        let cfg = SmMctsConfig::default();
        let st = MatrixState {
            done: false,
            winner_v0: 0.0,
            stage: 0,
            branch: 0,
        };
        let mut r_alt = 31u64;
        let (a_alt, p_alt, _) = SmSoIsmcts::search(
            &AlternatingTwoStep,
            &det,
            &ev,
            &st,
            0,
            None,
            1,
            120,
            &cfg,
            &mut r_alt,
        );
        assert_eq!(a_alt, 1, "alternating p={p_alt:?}");

        let mut r_sp = 32u64;
        let (a_sp, p_sp, v_sp) = SmSoIsmcts::search(
            &SinglePlayerTwoStep,
            &det,
            &ev,
            &st,
            0,
            None,
            1,
            120,
            &cfg,
            &mut r_sp,
        );
        assert_eq!(a_sp, 1, "single-player p={p_sp:?}");
        assert!(v_sp > 0.3, "v_sp={v_sp}");
    }

    #[test]
    fn stack_logits_and_heap_logits_and_sp_discounted_reward_backup() {
        // Test k > 32 fallback in select_joint_local (uniform priors -> valid probabilities).
        let big_l: Vec<usize> = (0..40).collect();
        let big_p: Vec<f32> = vec![1.0 / 40.0; 40];
        let node = SmNode::new(big_l.clone(), big_p.clone(), big_l, big_p, 0.0);
        let mut r = 99u64;
        let (i0, i1, p0, p1, g0, g1) = node.select_joint_local(&SmMctsConfig::default(), &mut r);
        assert!(i0 < 40 && i1 < 40);
        assert!((p0 - 1.0 / 40.0).abs() < 1e-4 && (p1 - 1.0 / 40.0).abs() < 1e-4);
        assert!(g0 > 0.0 && g1 > 0.0);

        // Single-player dense step reward + gamma discount picks higher-discounted trajectory.
        struct DenseSpGame;
        impl GameKernel for DenseSpGame {
            type State = MatrixState;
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
                0.0
            }
            fn legal_mask_into(&self, _s: &Self::State, _p: u8, out: &mut [f32]) -> usize {
                out.fill(1.0);
                2
            }
            fn step_joint(&self, s: &mut Self::State, a: [usize; 2], _rng: &mut u64) -> StepInfo {
                if s.stage == 0 {
                    s.stage = 1;
                    s.branch = a[0] as u8;
                    StepInfo {
                        reward: [if a[0] == 0 { 0.8 } else { 0.0 }, 0.0],
                        ..Default::default()
                    }
                } else {
                    s.done = true;
                    // Action 0 yields 0.8 + 0.5*0.0 = 0.8; Action 1 yields 0.0 + 0.5*1.0 = 0.5.
                    StepInfo {
                        reward: [if s.branch == 1 { 1.0 } else { 0.0 }, 0.0],
                        ..Default::default()
                    }
                }
            }
        }
        let cfg = SmMctsConfig {
            gamma: 0.5,
            ..Default::default()
        };
        let st = MatrixState {
            done: false,
            winner_v0: 0.0,
            stage: 0,
            branch: 0,
        };
        let mut r2 = 123u64;
        let (best, probs, v) = SmSoIsmcts::search(
            &DenseSpGame,
            &IdentityDet,
            &UniformEval(2),
            &st,
            0,
            None,
            1,
            160,
            &cfg,
            &mut r2,
        );
        assert_eq!(
            best, 0,
            "discounted reward should prefer immediate 0.8: {probs:?} v={v}"
        );
        assert!(v > 0.55, "expected discounted value > 0.55, got {v}");
    }
}
