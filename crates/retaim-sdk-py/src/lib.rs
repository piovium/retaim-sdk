// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Clean-room MIT PyO3 (`abi3-py311`) bridge exposing zero-copy pointer-based
//! `PyPokeBatchEnv`, paired-mirror `PyPokeVsBaselineEnv`, simultaneous R-NaD GAE
//! target computation, and CDF HL-Gauss target generation with GIL release.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use retaim_liars_dice_adapter::{
    LiarsDiceEncoder, LiarsDiceKernel, LiarsDiceSpawner, TabularPolicy, exact_nash_conv,
};
use retaim_poke_adapter::PokeDeterminizer;
use retaim_poke_adapter::{
    Baseline, PokeEncoder, PokeKernel, PokeSpawner, PokeState, RandbatsData, pick_action,
};
use retaim_sdk_core::{
    BatchEnv, Determinizer, GameKernel, ObserverEncoder, SimTargetInputs, SimTargetOutputs,
    SplitMix64, StepBuffers, compute_alternating_gae_z_targets, compute_simultaneous_gae_z_targets,
    hl_gauss_targets_into,
};
use retaim_sdk_search::{SimStep, SmMctsConfig, SmSoIsmcts, SmWorldSearch};

#[inline]
fn checked_mul_usize(a: usize, b: usize, name: &str) -> PyResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| PyValueError::new_err(format!("{name} size overflows usize")))
}

#[inline]
fn checked_byte_range<T>(
    ptr: usize,
    len: usize,
    name: &str,
) -> PyResult<(usize, Option<(usize, usize)>)> {
    if len == 0 {
        return Ok((std::ptr::NonNull::<T>::dangling().as_ptr() as usize, None));
    }
    if ptr == 0 {
        return Err(PyValueError::new_err(format!("{name} pointer is null")));
    }
    if !ptr.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(PyValueError::new_err(format!(
            "{name} pointer is misaligned"
        )));
    }
    let bytes = checked_mul_usize(len, std::mem::size_of::<T>(), name)?;
    let end = ptr
        .checked_add(bytes)
        .ok_or_else(|| PyValueError::new_err(format!("{name} buffer range overflows usize")))?;
    Ok((ptr, Some((ptr, end))))
}

#[inline]
fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn check_disjoint_ranges(
    mut_ranges: &[(&str, Option<(usize, usize)>)],
    ro_ranges: &[(&str, Option<(usize, usize)>)],
) -> PyResult<()> {
    for (i, (na, ra)) in mut_ranges.iter().enumerate() {
        let Some(a) = *ra else { continue };
        for (nb, rb) in &mut_ranges[i + 1..] {
            if let Some(b) = *rb
                && ranges_overlap(a, b)
            {
                return Err(PyValueError::new_err(format!(
                    "overlapping mutable buffers: {na} and {nb}"
                )));
            }
        }
        for (nb, rb) in ro_ranges {
            if let Some(b) = *rb
                && ranges_overlap(a, b)
            {
                return Err(PyValueError::new_err(format!(
                    "mutable buffer {na} overlaps read-only buffer {nb}"
                )));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn copy_obs_buffers(
    buf: &StepBuffers,
    obs_addr: usize,
    tok_addr: usize,
    mask_addr: usize,
    priv_addr: usize,
    acted_addr: usize,
    active_addr: usize,
) {
    // SAFETY: Caller verified non-null, aligned, disjoint pointers for all non-zero slices.
    unsafe {
        if !buf.obs_f32.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.obs_f32.as_ptr(),
                obs_addr as *mut f32,
                buf.obs_f32.len(),
            );
        }
        if !buf.token_ids.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.token_ids.as_ptr(),
                tok_addr as *mut i32,
                buf.token_ids.len(),
            );
        }
        if !buf.action_mask.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.action_mask.as_ptr(),
                mask_addr as *mut f32,
                buf.action_mask.len(),
            );
        }
        if !buf.priv_f32.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.priv_f32.as_ptr(),
                priv_addr as *mut f32,
                buf.priv_f32.len(),
            );
        }
        if !buf.acted_mask.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.acted_mask.as_ptr(),
                acted_addr as *mut f32,
                buf.acted_mask.len(),
            );
        }
        if !buf.active_mask.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.active_mask.as_ptr(),
                active_addr as *mut f32,
                buf.active_mask.len(),
            );
        }
    }
}

/// Vectorized simultaneous-move `poke-engine` (`gen9randombattle`) environment.
#[pyclass]
pub struct PyPokeBatchEnv {
    env: BatchEnv<PokeKernel, PokeSpawner, PokeEncoder>,
    buf: StepBuffers,
    action_scratch: Vec<usize>,
}

#[pymethods]
impl PyPokeBatchEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=42, max_turns=150, shaping_gamma=1.0, shaping_scale=0.0, encode_opp_ability=true))]
    pub fn new(
        num_envs: usize,
        seed: u64,
        max_turns: u16,
        shaping_gamma: f32,
        shaping_scale: f32,
        encode_opp_ability: bool,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        if !shaping_scale.is_finite() {
            return Err(PyValueError::new_err("shaping_scale must be finite"));
        }
        let n_act = checked_mul_usize(2, num_envs, "action_scratch")?;
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data, max_turns);
        let env = BatchEnv::new(
            kernel,
            PokeSpawner,
            PokeEncoder { encode_opp_ability },
            num_envs,
            seed,
        )
        .with_shaping_gamma(shaping_gamma)
        .with_shaping_scale(shaping_scale);
        let buf = StepBuffers::allocate(num_envs, &env.encoder);
        let action_scratch = vec![0usize; n_act];
        Ok(Self {
            env,
            buf,
            action_scratch,
        })
    }

    pub fn set_shaping_scale(&mut self, scale: f32) -> PyResult<()> {
        if !scale.is_finite() {
            return Err(PyValueError::new_err("shaping_scale must be finite"));
        }
        self.env.set_shaping_scale(scale);
        Ok(())
    }

    pub fn num_envs(&self) -> usize {
        self.env.num_envs()
    }

    pub fn turn_mode(&self) -> &'static str {
        "simultaneous"
    }

    pub fn num_players(&self) -> u8 {
        2
    }

    pub fn layout(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let l = self.env.encoder.layout();
        let d = PyDict::new(py);
        d.set_item("global_dim", l.global_dim)?;
        d.set_item("core_tokens", l.core_tokens)?;
        d.set_item("ctx_tokens", l.ctx_tokens)?;
        d.set_item("token_feat_dim", l.token_feat_dim)?;
        d.set_item("vocab_size", l.vocab_size)?;
        d.set_item("priv_dim", l.priv_dim)?;
        d.set_item("action_dim", l.action_dim)?;
        d.set_item("belief_dim", l.belief_dim)?;
        d.set_item("obs_f32_dim", l.obs_f32_dim())?;
        d.set_item("num_tokens", l.num_tokens())?;
        Ok(d.unbind())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_into_ptrs(
        &mut self,
        py: Python<'_>,
        obs_ptr: usize,
        tok_ptr: usize,
        mask_ptr: usize,
        priv_ptr: usize,
        acted_ptr: usize,
        active_ptr: usize,
    ) -> PyResult<()> {
        let (obs_addr, obs_r) = checked_byte_range::<f32>(obs_ptr, self.buf.obs_f32.len(), "obs")?;
        let (tok_addr, tok_r) =
            checked_byte_range::<i32>(tok_ptr, self.buf.token_ids.len(), "tok")?;
        let (mask_addr, mask_r) =
            checked_byte_range::<f32>(mask_ptr, self.buf.action_mask.len(), "mask")?;
        let (priv_addr, priv_r) =
            checked_byte_range::<f32>(priv_ptr, self.buf.priv_f32.len(), "priv")?;
        let (acted_addr, acted_r) =
            checked_byte_range::<f32>(acted_ptr, self.buf.acted_mask.len(), "acted")?;
        let (active_addr, active_r) =
            checked_byte_range::<f32>(active_ptr, self.buf.active_mask.len(), "active")?;

        check_disjoint_ranges(
            &[
                ("obs", obs_r),
                ("tok", tok_r),
                ("mask", mask_r),
                ("priv", priv_r),
                ("acted", acted_r),
                ("active", active_r),
            ],
            &[],
        )?;

        py.detach(|| {
            self.env.observe_into(&mut self.buf);
            copy_obs_buffers(
                &self.buf,
                obs_addr,
                tok_addr,
                mask_addr,
                priv_addr,
                acted_addr,
                active_addr,
            );
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_into_ptrs(
        &mut self,
        py: Python<'_>,
        actions_ptr: usize,
        obs_ptr: usize,
        tok_ptr: usize,
        mask_ptr: usize,
        priv_ptr: usize,
        acted_ptr: usize,
        active_ptr: usize,
        rewards_ptr: usize,
        dones_ptr: usize,
        truncated_ptr: usize,
        term_vals_ptr: usize,
    ) -> PyResult<()> {
        let n_act = self.action_scratch.len();
        let (a_addr, a_r) = checked_byte_range::<i64>(actions_ptr, n_act, "actions")?;
        let (obs_addr, obs_r) = checked_byte_range::<f32>(obs_ptr, self.buf.obs_f32.len(), "obs")?;
        let (tok_addr, tok_r) =
            checked_byte_range::<i32>(tok_ptr, self.buf.token_ids.len(), "tok")?;
        let (mask_addr, mask_r) =
            checked_byte_range::<f32>(mask_ptr, self.buf.action_mask.len(), "mask")?;
        let (priv_addr, priv_r) =
            checked_byte_range::<f32>(priv_ptr, self.buf.priv_f32.len(), "priv")?;
        let (acted_addr, acted_r) =
            checked_byte_range::<f32>(acted_ptr, self.buf.acted_mask.len(), "acted")?;
        let (active_addr, active_r) =
            checked_byte_range::<f32>(active_ptr, self.buf.active_mask.len(), "active")?;
        let (rew_addr, rew_r) =
            checked_byte_range::<f32>(rewards_ptr, self.buf.rewards.len(), "rewards")?;
        let (done_addr, done_r) =
            checked_byte_range::<f32>(dones_ptr, self.buf.dones.len(), "dones")?;
        let (trunc_addr, trunc_r) =
            checked_byte_range::<f32>(truncated_ptr, self.buf.truncated.len(), "truncated")?;
        let (term_addr, term_r) =
            checked_byte_range::<f32>(term_vals_ptr, self.buf.terminal_values.len(), "term_vals")?;

        check_disjoint_ranges(
            &[
                ("obs", obs_r),
                ("tok", tok_r),
                ("mask", mask_r),
                ("priv", priv_r),
                ("acted", acted_r),
                ("active", active_r),
                ("rewards", rew_r),
                ("dones", done_r),
                ("truncated", trunc_r),
                ("term_vals", term_r),
            ],
            &[("actions", a_r)],
        )?;

        let max_slot = self.buf.action_dim.saturating_sub(1);

        py.detach(|| {
            // SAFETY: Caller guarantees contiguous `n_act` int64 values remain alive and disjoint.
            let act_in = unsafe { std::slice::from_raw_parts(a_addr as *const i64, n_act) };
            for (dst, &src) in self.action_scratch.iter_mut().zip(act_in.iter()) {
                *dst = if src < 0 {
                    0
                } else {
                    usize::try_from(src).unwrap_or(usize::MAX).min(max_slot)
                };
            }
            self.env.step_into(&self.action_scratch, &mut self.buf);
            copy_obs_buffers(
                &self.buf,
                obs_addr,
                tok_addr,
                mask_addr,
                priv_addr,
                acted_addr,
                active_addr,
            );
            // SAFETY: Verified non-null, aligned, disjoint output buffers of matching length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.buf.rewards.as_ptr(),
                    rew_addr as *mut f32,
                    self.buf.rewards.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.dones.as_ptr(),
                    done_addr as *mut f32,
                    self.buf.dones.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.truncated.as_ptr(),
                    trunc_addr as *mut f32,
                    self.buf.truncated.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.terminal_values.as_ptr(),
                    term_addr as *mut f32,
                    self.buf.terminal_values.len(),
                );
            }
        });
        Ok(())
    }
}

fn parse_baseline(name: &str, worlds: usize, iters_per_world: u32) -> PyResult<Baseline> {
    match name {
        "random" => Ok(Baseline::Random),
        "blind_eval_1ply" => Ok(Baseline::BlindEval1Ply {
            worlds: worlds.max(1),
        }),
        "oracle_eval_1ply" => Ok(Baseline::OracleEval1Ply),
        "oracle_expectiminimax_d2" => Ok(Baseline::OracleExpectiminimaxD2),
        "blind_mcts" => Ok(Baseline::BlindMcts {
            worlds: worlds.max(1),
            iters_per_world: iters_per_world.max(1000),
        }),
        "oracle_mcts" => Ok(Baseline::OracleMcts {
            iters_total: iters_per_world.max(1000),
        }),
        other => Err(PyValueError::new_err(format!("unknown baseline: {other}"))),
    }
}

struct EvalSlot {
    state: PokeState,
    learner_seat: u8,
    rng: u64,
    done: bool,
    truncated: bool,
    score: f32,
}

fn auto_advance_eval_slot(kernel: &PokeKernel, slot: &mut EvalSlot, scratch: &mut [f32]) {
    for _ in 0..32 {
        if kernel.is_terminal(&slot.state) {
            slot.done = true;
            slot.truncated =
                slot.state.inner.battle_is_over() == 0.0 && slot.state.turn >= slot.state.max_turns;
            slot.score = kernel.terminal_value(&slot.state, slot.learner_seat);
            return;
        }
        let mut chosen = [0usize; 2];
        let mut any_choice = false;
        for seat in 0..2u8 {
            let n = kernel.legal_mask_into(&slot.state, seat, scratch);
            if n > 1 {
                any_choice = true;
                break;
            }
            chosen[seat as usize] = scratch.iter().position(|&v| v > 0.5).unwrap_or(0);
        }
        if any_choice {
            return;
        }
        kernel.step_joint(&mut slot.state, chosen, &mut slot.rng);
    }
    if kernel.is_terminal(&slot.state) {
        slot.done = true;
        slot.truncated =
            slot.state.inner.battle_is_over() == 0.0 && slot.state.turn >= slot.state.max_turns;
        slot.score = kernel.terminal_value(&slot.state, slot.learner_seat);
    }
}

/// Paired-mirror evaluation harness running learner actions (batched in Python/GPU)
/// against any compiled Rust `Baseline` in parallel via Rayon.
#[pyclass]
pub struct PyPokeVsBaselineEnv {
    kernel: PokeKernel,
    encoder: PokeEncoder,
    baseline: Baseline,
    slots: Vec<EvalSlot>,
    obs_dim: usize,
    num_tokens: usize,
    action_dim: usize,
}

#[pymethods]
impl PyPokeVsBaselineEnv {
    #[new]
    #[pyo3(signature = (num_games, baseline, worlds=4, iters_per_world=1000, seed=42, max_turns=150, encode_opp_ability=true))]
    pub fn new(
        num_games: usize,
        baseline: &str,
        worlds: usize,
        iters_per_world: u32,
        seed: u64,
        max_turns: u16,
        encode_opp_ability: bool,
    ) -> PyResult<Self> {
        if num_games == 0 || !num_games.is_multiple_of(2) {
            return Err(PyValueError::new_err(
                "num_games must be positive and even for paired mirror evaluation",
            ));
        }
        let baseline_enum = parse_baseline(baseline, worlds, iters_per_world)?;
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), max_turns);
        let encoder = PokeEncoder { encode_opp_ability };
        let layout = encoder.layout();
        let mut scratch = vec![0.0f32; layout.action_dim];
        let mut slots = Vec::with_capacity(num_games);
        let pairs = num_games / 2;
        for pair in 0..pairs {
            let team_seed = SplitMix64::mix(seed, pair as u64);
            let mut tr = SplitMix64::new(team_seed);
            let t0 = data.sample_team(&mut tr);
            let t1 = data.sample_team(&mut tr);
            for mirror in 0..2usize {
                let slot_idx = pair * 2 + mirror;
                let mut s = EvalSlot {
                    state: PokeState::from_teams(t0.clone(), t1.clone(), max_turns),
                    learner_seat: mirror as u8,
                    rng: SplitMix64::mix(team_seed ^ 0xA5A5_5A5A_u64, slot_idx as u64),
                    done: false,
                    truncated: false,
                    score: 0.0,
                };
                auto_advance_eval_slot(&kernel, &mut s, &mut scratch);
                slots.push(s);
            }
        }
        Ok(Self {
            kernel,
            encoder,
            baseline: baseline_enum,
            slots,
            obs_dim: layout.obs_f32_dim(),
            num_tokens: layout.num_tokens(),
            action_dim: layout.action_dim,
        })
    }

    pub fn num_games(&self) -> usize {
        self.slots.len()
    }

    pub fn observe_learner_into_ptrs(
        &self,
        py: Python<'_>,
        obs_ptr: usize,
        tok_ptr: usize,
        mask_ptr: usize,
        active_ptr: usize,
    ) -> PyResult<usize> {
        let n = self.slots.len();
        let obs_len = checked_mul_usize(n, self.obs_dim, "obs")?;
        let tok_len = checked_mul_usize(n, self.num_tokens, "tok")?;
        let mask_len = checked_mul_usize(n, self.action_dim, "mask")?;
        let (obs_addr, obs_r) = checked_byte_range::<f32>(obs_ptr, obs_len, "obs")?;
        let (tok_addr, tok_r) = checked_byte_range::<i32>(tok_ptr, tok_len, "tok")?;
        let (mask_addr, mask_r) = checked_byte_range::<f32>(mask_ptr, mask_len, "mask")?;
        let (active_addr, active_r) = checked_byte_range::<f32>(active_ptr, n, "active")?;

        check_disjoint_ranges(
            &[
                ("obs", obs_r),
                ("tok", tok_r),
                ("mask", mask_r),
                ("active", active_r),
            ],
            &[],
        )?;

        let obs_dim = self.obs_dim;
        let tok_dim = self.num_tokens;
        let act_dim = self.action_dim;

        let active_count = py.detach(|| {
            // SAFETY: Pointers validated using `checked_byte_range` (returns dangling for len==0) and disjoint.
            let obs_all = unsafe { std::slice::from_raw_parts_mut(obs_addr as *mut f32, obs_len) };
            let tok_all = unsafe { std::slice::from_raw_parts_mut(tok_addr as *mut i32, tok_len) };
            let mask_all =
                unsafe { std::slice::from_raw_parts_mut(mask_addr as *mut f32, mask_len) };
            let active_all = unsafe { std::slice::from_raw_parts_mut(active_addr as *mut f32, n) };

            self.slots
                .par_iter()
                .zip(obs_all.par_chunks_exact_mut(obs_dim))
                .zip(tok_all.par_chunks_exact_mut(tok_dim))
                .zip(mask_all.par_chunks_exact_mut(act_dim))
                .zip(active_all.par_iter_mut())
                .map(|((((slot, ob), tk), mk), act)| {
                    if slot.done {
                        ob.fill(0.0);
                        tk.fill(0);
                        mk.fill(0.0);
                        if !mk.is_empty() {
                            mk[0] = 1.0;
                        }
                        *act = 0.0;
                        0usize
                    } else {
                        self.encoder.encode_public(
                            &self.kernel,
                            &slot.state,
                            slot.learner_seat,
                            ob,
                            tk,
                            mk,
                        );
                        *act = 1.0;
                        1usize
                    }
                })
                .sum()
        });
        Ok(active_count)
    }

    pub fn step_learner_ptrs(&mut self, py: Python<'_>, actions_ptr: usize) -> PyResult<usize> {
        let n = self.slots.len();
        let (a_addr, _) = checked_byte_range::<i64>(actions_ptr, n, "actions")?;
        let max_slot = self.action_dim.saturating_sub(1);
        let kernel = &self.kernel;
        let baseline = self.baseline;
        let act_dim = self.action_dim;

        let remaining = py.detach(|| {
            // SAFETY: Caller keeps contiguous `n` int64 learner actions alive for this call.
            let acts = unsafe { std::slice::from_raw_parts(a_addr as *const i64, n) };
            self.slots
                .par_iter_mut()
                .zip(acts.par_iter())
                .map(|(slot, &raw_a)| {
                    if slot.done {
                        return 0usize;
                    }
                    let la = if raw_a < 0 {
                        0
                    } else {
                        (raw_a as usize).min(max_slot)
                    };
                    let opp_seat = 1 - slot.learner_seat;
                    let oa = pick_action(baseline, kernel, &slot.state, opp_seat, &mut slot.rng);
                    let pair = if slot.learner_seat == 0 {
                        [la, oa]
                    } else {
                        [oa, la]
                    };
                    kernel.step_joint(&mut slot.state, pair, &mut slot.rng);
                    if act_dim <= 32 {
                        let mut scratch = [0.0f32; 32];
                        auto_advance_eval_slot(kernel, slot, &mut scratch[..act_dim]);
                    } else {
                        let mut scratch = vec![0.0f32; act_dim];
                        auto_advance_eval_slot(kernel, slot, &mut scratch);
                    }
                    usize::from(!slot.done)
                })
                .sum()
        });
        Ok(remaining)
    }

    pub fn results(&self) -> (Vec<f32>, Vec<u16>) {
        let scores = self.slots.iter().map(|s| s.score).collect();
        let turns = self.slots.iter().map(|s| s.state.turn).collect();
        (scores, turns)
    }

    pub fn truncated_flags(&self) -> Vec<bool> {
        self.slots.iter().map(|s| s.truncated).collect()
    }
}

struct SearchSlot {
    eval: EvalSlot,
    search_rng: u64,
    forced_learner_action: Option<usize>,
    trees: Vec<SmWorldSearch<PokeState>>,
    completed_sims: Vec<usize>,
    pending_worlds: Vec<(usize, usize)>,
}

/// Wave-batched paired-mirror evaluation harness for `NN + SM-SO-ISMCTS`
/// against any compiled Rust `Baseline` or raw greedy `NN` (`"raw_nn"`).
#[pyclass]
pub struct PyPokeSmSearchEvalEnv {
    kernel: PokeKernel,
    encoder: PokeEncoder,
    baseline: Option<Baseline>, // `None` means `"raw_nn"`.
    search_worlds: usize,
    sims_per_world: usize,
    use_det_critic: bool,
    mcts_cfg: SmMctsConfig,
    slots: Vec<SearchSlot>,
    pending_eval_count: usize,
    obs_dim: usize,
    num_tokens: usize,
    priv_dim: usize,
    action_dim: usize,
}

#[pymethods]
impl PyPokeSmSearchEvalEnv {
    #[new]
    #[pyo3(signature = (
        num_games,
        baseline,
        search_worlds=8,
        sims_per_world=64,
        c_puct=1.5,
        exp3_c=2.0,
        use_det_critic=false,
        baseline_worlds=4,
        baseline_iters=1000,
        seed=42,
        max_turns=150,
        encode_opp_ability=true
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_games: usize,
        baseline: &str,
        search_worlds: usize,
        sims_per_world: usize,
        c_puct: f32,
        exp3_c: f32,
        use_det_critic: bool,
        baseline_worlds: usize,
        baseline_iters: u32,
        seed: u64,
        max_turns: u16,
        encode_opp_ability: bool,
    ) -> PyResult<Self> {
        if num_games == 0 || !num_games.is_multiple_of(2) {
            return Err(PyValueError::new_err(
                "num_games must be positive and even for paired mirror evaluation",
            ));
        }
        let baseline_opt = if baseline == "raw_nn" {
            None
        } else {
            Some(parse_baseline(baseline, baseline_worlds, baseline_iters)?)
        };
        let sw = search_worlds.max(1);
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), max_turns);
        let encoder = PokeEncoder { encode_opp_ability };
        let layout = encoder.layout();
        let mut scratch = vec![0.0f32; layout.action_dim];
        let mut slots = Vec::with_capacity(num_games);
        let pairs = num_games / 2;
        for pair in 0..pairs {
            let team_seed = SplitMix64::mix(seed, pair as u64);
            let mut tr = SplitMix64::new(team_seed);
            let t0 = data.sample_team(&mut tr);
            let t1 = data.sample_team(&mut tr);
            for mirror in 0..2usize {
                let slot_idx = pair * 2 + mirror;
                let mut eval = EvalSlot {
                    state: PokeState::from_teams(t0.clone(), t1.clone(), max_turns),
                    learner_seat: mirror as u8,
                    rng: SplitMix64::mix(team_seed ^ 0xA5A5_5A5A_u64, slot_idx as u64),
                    done: false,
                    truncated: false,
                    score: 0.0,
                };
                auto_advance_eval_slot(&kernel, &mut eval, &mut scratch);
                slots.push(SearchSlot {
                    eval,
                    search_rng: SplitMix64::mix(team_seed ^ 0x55AA_AA55_u64, slot_idx as u64),
                    forced_learner_action: None,
                    trees: Vec::new(),
                    completed_sims: Vec::new(),
                    pending_worlds: Vec::new(),
                });
            }
        }
        Ok(Self {
            kernel,
            encoder,
            baseline: baseline_opt,
            search_worlds: sw,
            sims_per_world,
            use_det_critic,
            mcts_cfg: SmMctsConfig {
                c_puct,
                exp3_c,
                ..Default::default()
            },
            slots,
            pending_eval_count: 0,
            obs_dim: layout.obs_f32_dim(),
            num_tokens: layout.num_tokens(),
            priv_dim: layout.priv_dim,
            action_dim: layout.action_dim,
        })
    }

    pub fn num_games(&self) -> usize {
        self.slots.len()
    }

    pub fn max_wave_rows(&self) -> PyResult<usize> {
        let gw = checked_mul_usize(self.slots.len(), self.search_worlds, "games * worlds")?;
        checked_mul_usize(gw, 2, "2 * games * worlds")
    }

    pub fn begin_turn(&mut self, py: Python<'_>) -> usize {
        self.pending_eval_count = 0;
        let kernel = &self.kernel;
        let sw = self.search_worlds;
        let act_dim = self.action_dim;
        py.detach(|| {
            self.slots
                .par_iter_mut()
                .map(|slot| {
                    slot.trees.clear();
                    slot.completed_sims.clear();
                    slot.pending_worlds.clear();
                    slot.forced_learner_action = None;
                    if slot.eval.done {
                        return 0usize;
                    }
                    let mut mask = vec![0.0f32; act_dim];
                    let n_legal =
                        kernel.legal_mask_into(&slot.eval.state, slot.eval.learner_seat, &mut mask);
                    if n_legal <= 1 {
                        slot.forced_learner_action =
                            Some(mask.iter().position(|&v| v > 0.5).unwrap_or(0));
                        return 1usize;
                    }
                    let det = PokeDeterminizer;
                    let mut particles = Vec::with_capacity(sw);
                    // Separate `search_rng` preserves battle RNG CRN across `search_worlds`.
                    det.sample_particles(
                        kernel,
                        &slot.eval.state,
                        slot.eval.learner_seat,
                        None,
                        sw,
                        &mut slot.search_rng,
                        &mut particles,
                    );
                    slot.search_rng = SplitMix64::mix(slot.search_rng, 0x9E37_79B9_7F4A_7C15);
                    let base_tree_seed = slot.search_rng;
                    slot.trees.reserve(particles.len());
                    slot.completed_sims.reserve(particles.len());
                    for (wi, p) in particles.into_iter().enumerate() {
                        let seed = SplitMix64::mix(base_tree_seed, wi as u64);
                        slot.trees.push(SmWorldSearch::new(p, act_dim, seed));
                        slot.completed_sims.push(0);
                    }
                    1usize
                })
                .sum()
        })
    }

    pub fn prepare_eval_wave_ptrs(
        &mut self,
        py: Python<'_>,
        obs_ptr: usize,
        tok_ptr: usize,
        mask_ptr: usize,
        priv_ptr: usize,
    ) -> PyResult<usize> {
        if self.pending_eval_count > 0 {
            return Err(PyValueError::new_err(
                "apply_eval_wave_ptrs must be called before preparing the next wave",
            ));
        }
        let max_rows = self.max_wave_rows()?;
        let obs_len = checked_mul_usize(max_rows, self.obs_dim, "wave obs")?;
        let tok_len = checked_mul_usize(max_rows, self.num_tokens, "wave tok")?;
        let mask_len = checked_mul_usize(max_rows, self.action_dim, "wave mask")?;
        let priv_len = if self.use_det_critic && self.priv_dim > 0 {
            checked_mul_usize(max_rows, self.priv_dim, "wave priv")?
        } else {
            0
        };
        let (obs_addr, obs_r) = checked_byte_range::<f32>(obs_ptr, obs_len, "obs")?;
        let (tok_addr, tok_r) = checked_byte_range::<i32>(tok_ptr, tok_len, "tok")?;
        let (mask_addr, mask_r) = checked_byte_range::<f32>(mask_ptr, mask_len, "mask")?;
        let (priv_addr, priv_r) = checked_byte_range::<f32>(priv_ptr, priv_len, "priv")?;
        check_disjoint_ranges(
            &[
                ("obs", obs_r),
                ("tok", tok_r),
                ("mask", mask_r),
                ("priv", priv_r),
            ],
            &[],
        )?;

        let total_iters = 1usize.saturating_add(self.sims_per_world);
        let kernel = &self.kernel;
        let encoder = &self.encoder;
        let mcts_cfg = self.mcts_cfg;
        let obs_dim = self.obs_dim;
        let tok_dim = self.num_tokens;
        let priv_dim = self.priv_dim;
        let act_dim = self.action_dim;
        let encode_priv = self.use_det_critic && priv_dim > 0;

        let mut eval_count = 0usize;
        py.detach(|| {
            // Step 1: Run `begin_sim` across all trees in parallel via Rayon.
            let per_slot_pending: Vec<Vec<usize>> = self
                .slots
                .par_iter_mut()
                .map(|slot| {
                    slot.pending_worlds.clear();
                    if slot.eval.done || slot.forced_learner_action.is_some() {
                        return Vec::new();
                    }
                    let mut local = Vec::new();
                    for wi in 0..slot.trees.len() {
                        while slot.completed_sims[wi] < total_iters {
                            match slot.trees[wi].begin_sim(kernel, &mcts_cfg) {
                                SimStep::Terminal(_) => {
                                    slot.completed_sims[wi] += 1;
                                }
                                SimStep::NeedsEval => {
                                    local.push(wi);
                                    break;
                                }
                            }
                        }
                    }
                    local
                })
                .collect();

            let mut flat_pending: Vec<(usize, usize)> = Vec::new();
            for (gi, wis) in per_slot_pending.into_iter().enumerate() {
                for wi in wis {
                    let eval_idx = flat_pending.len();
                    self.slots[gi].pending_worlds.push((wi, eval_idx));
                    flat_pending.push((gi, wi));
                }
            }
            eval_count = flat_pending.len();
            let n_rows = eval_count * 2;
            if n_rows > 0 {
                // SAFETY: Validated non-null, aligned, disjoint pointers covering `max_rows >= n_rows`.
                let obs_all = unsafe {
                    std::slice::from_raw_parts_mut(obs_addr as *mut f32, n_rows * obs_dim)
                };
                let tok_all = unsafe {
                    std::slice::from_raw_parts_mut(tok_addr as *mut i32, n_rows * tok_dim)
                };
                let mask_all = unsafe {
                    std::slice::from_raw_parts_mut(mask_addr as *mut f32, n_rows * act_dim)
                };
                let slots_ref = &self.slots;
                if encode_priv {
                    let priv_all = unsafe {
                        std::slice::from_raw_parts_mut(priv_addr as *mut f32, n_rows * priv_dim)
                    };
                    flat_pending
                        .par_iter()
                        .zip(obs_all.par_chunks_exact_mut(2 * obs_dim))
                        .zip(tok_all.par_chunks_exact_mut(2 * tok_dim))
                        .zip(mask_all.par_chunks_exact_mut(2 * act_dim))
                        .zip(priv_all.par_chunks_exact_mut(2 * priv_dim))
                        .for_each(|(((((gi, wi), ob_pair), tk_pair), mk_pair), pv_pair)| {
                            let leaf = slots_ref[*gi].trees[*wi]
                                .pending_leaf_state()
                                .expect("pending_leaf must be present");
                            for seat in 0..2usize {
                                encoder.encode_public(
                                    kernel,
                                    leaf,
                                    seat as u8,
                                    &mut ob_pair[seat * obs_dim..(seat + 1) * obs_dim],
                                    &mut tk_pair[seat * tok_dim..(seat + 1) * tok_dim],
                                    &mut mk_pair[seat * act_dim..(seat + 1) * act_dim],
                                );
                                encoder.encode_privileged(
                                    kernel,
                                    leaf,
                                    seat as u8,
                                    &mut pv_pair[seat * priv_dim..(seat + 1) * priv_dim],
                                );
                            }
                        });
                } else {
                    flat_pending
                        .par_iter()
                        .zip(obs_all.par_chunks_exact_mut(2 * obs_dim))
                        .zip(tok_all.par_chunks_exact_mut(2 * tok_dim))
                        .zip(mask_all.par_chunks_exact_mut(2 * act_dim))
                        .for_each(|((((gi, wi), ob_pair), tk_pair), mk_pair)| {
                            let leaf = slots_ref[*gi].trees[*wi]
                                .pending_leaf_state()
                                .expect("pending_leaf must be present");
                            for seat in 0..2usize {
                                encoder.encode_public(
                                    kernel,
                                    leaf,
                                    seat as u8,
                                    &mut ob_pair[seat * obs_dim..(seat + 1) * obs_dim],
                                    &mut tk_pair[seat * tok_dim..(seat + 1) * tok_dim],
                                    &mut mk_pair[seat * act_dim..(seat + 1) * act_dim],
                                );
                            }
                        });
                }
            }
        });
        self.pending_eval_count = eval_count;
        Ok(eval_count * 2)
    }

    pub fn apply_eval_wave_ptrs(
        &mut self,
        py: Python<'_>,
        logits_ptr: usize,
        values_ptr: usize,
    ) -> PyResult<()> {
        let k = self.pending_eval_count;
        if k == 0 {
            return Ok(());
        }
        let n_rows = checked_mul_usize(k, 2, "2 * pending_eval_count")?;
        let logits_len = checked_mul_usize(n_rows, self.action_dim, "wave logits")?;
        let (logits_addr, _) = checked_byte_range::<f32>(logits_ptr, logits_len, "logits")?;
        let (v_addr, _) = checked_byte_range::<f32>(values_ptr, n_rows, "values")?;
        let act_dim = self.action_dim;
        let use_det_critic = self.use_det_critic;
        let kernel = &self.kernel;

        py.detach(|| {
            // SAFETY: Validated non-null, aligned read-only buffers live for this call.
            let logits =
                unsafe { std::slice::from_raw_parts(logits_addr as *const f32, logits_len) };
            let values = unsafe { std::slice::from_raw_parts(v_addr as *const f32, n_rows) };
            // Expand and backprop all pending world leaves in parallel across Rayon cores.
            self.slots.par_iter_mut().for_each(|slot| {
                for (wi, eval_idx) in slot.pending_worlds.drain(..) {
                    let r0 = eval_idx * 2;
                    let r1 = r0 + 1;
                    let p0 = &logits[r0 * act_dim..(r0 + 1) * act_dim];
                    let p1 = &logits[r1 * act_dim..(r1 + 1) * act_dim];
                    let v0 = if use_det_critic {
                        // Both views observe the complete concrete particle (zero revelation jump).
                        0.5 * (values[r0] - values[r1])
                    } else if slot.eval.learner_seat == 0 {
                        // Strictly observer-perspective public value (zero learner self-revelation bias).
                        values[r0]
                    } else {
                        -values[r1]
                    };
                    slot.trees[wi].finish_eval(kernel, p0, p1, v0);
                    slot.completed_sims[wi] += 1;
                }
            });
        });
        self.pending_eval_count = 0;
        Ok(())
    }

    pub fn observe_raw_opp_ptrs(
        &self,
        py: Python<'_>,
        obs_ptr: usize,
        tok_ptr: usize,
        mask_ptr: usize,
        active_ptr: usize,
    ) -> PyResult<usize> {
        let n = self.slots.len();
        let obs_len = checked_mul_usize(n, self.obs_dim, "obs")?;
        let tok_len = checked_mul_usize(n, self.num_tokens, "tok")?;
        let mask_len = checked_mul_usize(n, self.action_dim, "mask")?;
        let (obs_addr, obs_r) = checked_byte_range::<f32>(obs_ptr, obs_len, "obs")?;
        let (tok_addr, tok_r) = checked_byte_range::<i32>(tok_ptr, tok_len, "tok")?;
        let (mask_addr, mask_r) = checked_byte_range::<f32>(mask_ptr, mask_len, "mask")?;
        let (active_addr, active_r) = checked_byte_range::<f32>(active_ptr, n, "active")?;
        check_disjoint_ranges(
            &[
                ("obs", obs_r),
                ("tok", tok_r),
                ("mask", mask_r),
                ("active", active_r),
            ],
            &[],
        )?;

        let obs_dim = self.obs_dim;
        let tok_dim = self.num_tokens;
        let act_dim = self.action_dim;
        let active_count = py.detach(|| {
            // SAFETY: Validated non-null, aligned, disjoint output buffers.
            let obs_all = unsafe { std::slice::from_raw_parts_mut(obs_addr as *mut f32, obs_len) };
            let tok_all = unsafe { std::slice::from_raw_parts_mut(tok_addr as *mut i32, tok_len) };
            let mask_all =
                unsafe { std::slice::from_raw_parts_mut(mask_addr as *mut f32, mask_len) };
            let active_all = unsafe { std::slice::from_raw_parts_mut(active_addr as *mut f32, n) };
            self.slots
                .par_iter()
                .zip(obs_all.par_chunks_exact_mut(obs_dim))
                .zip(tok_all.par_chunks_exact_mut(tok_dim))
                .zip(mask_all.par_chunks_exact_mut(act_dim))
                .zip(active_all.par_iter_mut())
                .map(|((((slot, ob), tk), mk), act)| {
                    if slot.eval.done {
                        ob.fill(0.0);
                        tk.fill(0);
                        mk.fill(0.0);
                        if !mk.is_empty() {
                            mk[0] = 1.0;
                        }
                        *act = 0.0;
                        0usize
                    } else {
                        let opp_seat = 1 - slot.eval.learner_seat;
                        self.encoder.encode_public(
                            &self.kernel,
                            &slot.eval.state,
                            opp_seat,
                            ob,
                            tk,
                            mk,
                        );
                        *act = 1.0;
                        1usize
                    }
                })
                .sum()
        });
        Ok(active_count)
    }

    pub fn finish_turn(&mut self, py: Python<'_>, opp_actions_ptr: usize) -> PyResult<usize> {
        if self.pending_eval_count > 0 {
            return Err(PyValueError::new_err(
                "apply_eval_wave_ptrs must be called before finish_turn",
            ));
        }
        let n = self.slots.len();
        let raw_opp_addr = if self.baseline.is_none() {
            let (addr, _) = checked_byte_range::<i64>(opp_actions_ptr, n, "opp_actions")?;
            Some(addr)
        } else {
            None
        };
        let kernel = &self.kernel;
        let baseline = self.baseline;
        let act_dim = self.action_dim;
        let max_slot = act_dim.saturating_sub(1);

        let remaining = py.detach(|| {
            // SAFETY: Validated non-null, aligned `n` int64 values when `baseline.is_none()`.
            let raw_opp = raw_opp_addr
                .map(|addr| unsafe { std::slice::from_raw_parts(addr as *const i64, n) });
            self.slots
                .par_iter_mut()
                .enumerate()
                .map(|(gi, slot)| {
                    if slot.eval.done {
                        slot.trees.clear();
                        slot.completed_sims.clear();
                        return 0usize;
                    }
                    let la = if let Some(forced) = slot.forced_learner_action.take() {
                        forced
                    } else {
                        let mut mask = vec![0.0f32; act_dim];
                        kernel.legal_mask_into(&slot.eval.state, slot.eval.learner_seat, &mut mask);
                        let (best_a, _, _) = SmSoIsmcts::select_from_roots(
                            &slot.trees,
                            slot.eval.learner_seat,
                            &mask,
                        );
                        best_a
                    };
                    slot.trees.clear();
                    slot.completed_sims.clear();

                    let opp_seat = 1 - slot.eval.learner_seat;
                    let oa = match (baseline, raw_opp) {
                        (Some(b), _) => {
                            pick_action(b, kernel, &slot.eval.state, opp_seat, &mut slot.eval.rng)
                        }
                        (None, Some(arr)) => {
                            let v = arr[gi];
                            if v < 0 { 0 } else { (v as usize).min(max_slot) }
                        }
                        (None, None) => 0,
                    };
                    let pair = if slot.eval.learner_seat == 0 {
                        [la, oa]
                    } else {
                        [oa, la]
                    };
                    kernel.step_joint(&mut slot.eval.state, pair, &mut slot.eval.rng);
                    if act_dim <= 32 {
                        let mut scratch = [0.0f32; 32];
                        auto_advance_eval_slot(kernel, &mut slot.eval, &mut scratch[..act_dim]);
                    } else {
                        let mut scratch = vec![0.0f32; act_dim];
                        auto_advance_eval_slot(kernel, &mut slot.eval, &mut scratch);
                    }
                    usize::from(!slot.eval.done)
                })
                .sum()
        });
        Ok(remaining)
    }

    pub fn results(&self) -> (Vec<f32>, Vec<u16>) {
        let scores = self.slots.iter().map(|s| s.eval.score).collect();
        let turns = self.slots.iter().map(|s| s.eval.state.turn).collect();
        (scores, turns)
    }

    pub fn truncated_flags(&self) -> Vec<bool> {
        self.slots.iter().map(|s| s.eval.truncated).collect()
    }
}

/// Vectorized alternating-turn Liar's Dice environment (with optional `priv_dim == 0`).
#[pyclass]
pub struct PyLiarsDiceBatchEnv {
    env: BatchEnv<LiarsDiceKernel, LiarsDiceSpawner, LiarsDiceEncoder>,
    buf: StepBuffers,
    action_scratch: Vec<usize>,
}

#[pymethods]
impl PyLiarsDiceBatchEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=42, num_faces=4, with_priv=true))]
    pub fn new(num_envs: usize, seed: u64, num_faces: u8, with_priv: bool) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        if !(2..=6).contains(&num_faces) {
            return Err(PyValueError::new_err("num_faces must be in 2..=6"));
        }
        let n_act = checked_mul_usize(2, num_envs, "action_scratch")?;
        let kernel = LiarsDiceKernel::new(num_faces);
        let encoder = LiarsDiceEncoder::new(&kernel, with_priv);
        let env = BatchEnv::new(kernel, LiarsDiceSpawner, encoder, num_envs, seed);
        let buf = StepBuffers::allocate(num_envs, &env.encoder);
        Ok(Self {
            env,
            buf,
            action_scratch: vec![0usize; n_act],
        })
    }

    pub fn set_shaping_scale(&mut self, scale: f32) -> PyResult<()> {
        if !scale.is_finite() {
            return Err(PyValueError::new_err("shaping_scale must be finite"));
        }
        self.env.set_shaping_scale(scale);
        Ok(())
    }

    pub fn num_envs(&self) -> usize {
        self.env.num_envs()
    }

    pub fn turn_mode(&self) -> &'static str {
        "alternating"
    }

    pub fn num_players(&self) -> u8 {
        2
    }

    pub fn layout(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let l = self.env.encoder.layout();
        let d = PyDict::new(py);
        d.set_item("global_dim", l.global_dim)?;
        d.set_item("core_tokens", l.core_tokens)?;
        d.set_item("ctx_tokens", l.ctx_tokens)?;
        d.set_item("token_feat_dim", l.token_feat_dim)?;
        d.set_item("vocab_size", l.vocab_size)?;
        d.set_item("priv_dim", l.priv_dim)?;
        d.set_item("action_dim", l.action_dim)?;
        d.set_item("belief_dim", l.belief_dim)?;
        d.set_item("obs_f32_dim", l.obs_f32_dim())?;
        d.set_item("num_tokens", l.num_tokens())?;
        Ok(d.unbind())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_into_ptrs(
        &mut self,
        py: Python<'_>,
        obs_ptr: usize,
        tok_ptr: usize,
        mask_ptr: usize,
        priv_ptr: usize,
        acted_ptr: usize,
        active_ptr: usize,
    ) -> PyResult<()> {
        let (obs_addr, obs_r) = checked_byte_range::<f32>(obs_ptr, self.buf.obs_f32.len(), "obs")?;
        let (tok_addr, tok_r) =
            checked_byte_range::<i32>(tok_ptr, self.buf.token_ids.len(), "tok")?;
        let (mask_addr, mask_r) =
            checked_byte_range::<f32>(mask_ptr, self.buf.action_mask.len(), "mask")?;
        let (priv_addr, priv_r) =
            checked_byte_range::<f32>(priv_ptr, self.buf.priv_f32.len(), "priv")?;
        let (acted_addr, acted_r) =
            checked_byte_range::<f32>(acted_ptr, self.buf.acted_mask.len(), "acted")?;
        let (active_addr, active_r) =
            checked_byte_range::<f32>(active_ptr, self.buf.active_mask.len(), "active")?;

        check_disjoint_ranges(
            &[
                ("obs", obs_r),
                ("tok", tok_r),
                ("mask", mask_r),
                ("priv", priv_r),
                ("acted", acted_r),
                ("active", active_r),
            ],
            &[],
        )?;

        py.detach(|| {
            self.env.observe_into(&mut self.buf);
            copy_obs_buffers(
                &self.buf,
                obs_addr,
                tok_addr,
                mask_addr,
                priv_addr,
                acted_addr,
                active_addr,
            );
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_into_ptrs(
        &mut self,
        py: Python<'_>,
        actions_ptr: usize,
        obs_ptr: usize,
        tok_ptr: usize,
        mask_ptr: usize,
        priv_ptr: usize,
        acted_ptr: usize,
        active_ptr: usize,
        rewards_ptr: usize,
        dones_ptr: usize,
        truncated_ptr: usize,
        term_vals_ptr: usize,
    ) -> PyResult<()> {
        let n_act = self.action_scratch.len();
        let (a_addr, a_r) = checked_byte_range::<i64>(actions_ptr, n_act, "actions")?;
        let (obs_addr, obs_r) = checked_byte_range::<f32>(obs_ptr, self.buf.obs_f32.len(), "obs")?;
        let (tok_addr, tok_r) =
            checked_byte_range::<i32>(tok_ptr, self.buf.token_ids.len(), "tok")?;
        let (mask_addr, mask_r) =
            checked_byte_range::<f32>(mask_ptr, self.buf.action_mask.len(), "mask")?;
        let (priv_addr, priv_r) =
            checked_byte_range::<f32>(priv_ptr, self.buf.priv_f32.len(), "priv")?;
        let (acted_addr, acted_r) =
            checked_byte_range::<f32>(acted_ptr, self.buf.acted_mask.len(), "acted")?;
        let (active_addr, active_r) =
            checked_byte_range::<f32>(active_ptr, self.buf.active_mask.len(), "active")?;
        let (rew_addr, rew_r) =
            checked_byte_range::<f32>(rewards_ptr, self.buf.rewards.len(), "rewards")?;
        let (done_addr, done_r) =
            checked_byte_range::<f32>(dones_ptr, self.buf.dones.len(), "dones")?;
        let (trunc_addr, trunc_r) =
            checked_byte_range::<f32>(truncated_ptr, self.buf.truncated.len(), "truncated")?;
        let (term_addr, term_r) =
            checked_byte_range::<f32>(term_vals_ptr, self.buf.terminal_values.len(), "term_vals")?;

        check_disjoint_ranges(
            &[
                ("obs", obs_r),
                ("tok", tok_r),
                ("mask", mask_r),
                ("priv", priv_r),
                ("acted", acted_r),
                ("active", active_r),
                ("rewards", rew_r),
                ("dones", done_r),
                ("truncated", trunc_r),
                ("term_vals", term_r),
            ],
            &[("actions", a_r)],
        )?;

        let max_slot = self.buf.action_dim.saturating_sub(1);
        py.detach(|| {
            // SAFETY: Caller guarantees contiguous `n_act` int64 values remain alive and disjoint.
            let act_in = unsafe { std::slice::from_raw_parts(a_addr as *const i64, n_act) };
            for (dst, &src) in self.action_scratch.iter_mut().zip(act_in.iter()) {
                *dst = if src < 0 {
                    0
                } else {
                    usize::try_from(src).unwrap_or(usize::MAX).min(max_slot)
                };
            }
            self.env.step_into(&self.action_scratch, &mut self.buf);
            copy_obs_buffers(
                &self.buf,
                obs_addr,
                tok_addr,
                mask_addr,
                priv_addr,
                acted_addr,
                active_addr,
            );
            // SAFETY: Verified non-null, aligned, disjoint output buffers of matching length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.buf.rewards.as_ptr(),
                    rew_addr as *mut f32,
                    self.buf.rewards.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.dones.as_ptr(),
                    done_addr as *mut f32,
                    self.buf.dones.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.truncated.as_ptr(),
                    trunc_addr as *mut f32,
                    self.buf.truncated.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.terminal_values.as_ptr(),
                    term_addr as *mut f32,
                    self.buf.terminal_values.len(),
                );
            }
        });
        Ok(())
    }
}

/// Exact tabular NashConv exploitability for 1-die Liar's Dice policies over `(die, last_bid)`.
#[pyfunction]
#[pyo3(signature = (num_faces, p0_probs, p1_probs))]
pub fn liars_dice_exact_nash_conv(
    num_faces: u8,
    p0_probs: Vec<f32>,
    p1_probs: Vec<f32>,
) -> PyResult<f64> {
    if !(2..=4).contains(&num_faces) {
        return Err(PyValueError::new_err(
            "num_faces must be in 2..=4 for exact NashConv",
        ));
    }
    let game = LiarsDiceKernel::new(num_faces);
    let a_dim = game.action_space_size();
    let n_info = game.num_infosets_per_player();
    let expected = n_info * a_dim;
    if p0_probs.len() != expected || p1_probs.len() != expected {
        return Err(PyValueError::new_err(format!(
            "expected policy length {expected}, got {} and {}",
            p0_probs.len(),
            p1_probs.len()
        )));
    }
    let n_bids = game.num_bids();
    for (p_name, probs) in [("p0_probs", &p0_probs), ("p1_probs", &p1_probs)] {
        for die in 0..game.num_faces {
            for lb in 0..=(n_bids as u8) {
                let base = game.infoset_index(die, lb) * a_dim;
                let mut sum = 0.0f32;
                for a in 0..a_dim {
                    let v = probs[base + a];
                    if !v.is_finite() || v < 0.0 {
                        return Err(PyValueError::new_err(format!(
                            "{p_name}[die={die},lb={lb},a={a}] must be finite and >= 0, got {v}"
                        )));
                    }
                    let legal = if a == game.liar_action() {
                        lb > 0
                    } else {
                        a >= lb as usize && a < n_bids
                    };
                    if legal {
                        sum += v;
                    }
                }
                if (sum - 1.0).abs() > 1e-3 {
                    return Err(PyValueError::new_err(format!(
                        "{p_name}[die={die},lb={lb}] legal probs must sum to 1.0 (+/-1e-3), got {sum}"
                    )));
                }
            }
        }
    }
    let policy = TabularPolicy {
        num_faces,
        num_actions: a_dim,
        probs: [p0_probs, p1_probs],
    };
    Ok(exact_nash_conv(&game, &policy))
}

/// GIL-free alternating-turn / single-player GAE and `gamma = 1.0` return targets.
/// All trajectory buffers are row-major `[num_envs, t_len]`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn compute_alternating_gae_z_targets_ptrs(
    py: Python<'_>,
    num_envs: usize,
    t_len: usize,
    rewards_ptr: usize,
    values_ptr: usize,
    dones_ptr: usize,
    actors_ptr: usize,
    next_values_ptr: usize,
    next_actors_ptr: usize,
    gamma: f32,
    gae_lambda: f32,
    out_adv_ptr: usize,
    out_ret_ptr: usize,
    out_z_ptr: usize,
) -> PyResult<()> {
    let total = checked_mul_usize(num_envs, t_len, "num_envs * t_len")?;
    let (rew_addr, rew_r) = checked_byte_range::<f32>(rewards_ptr, total, "rewards")?;
    let (val_addr, val_r) = checked_byte_range::<f32>(values_ptr, total, "values")?;
    let (done_addr, done_r) = checked_byte_range::<f32>(dones_ptr, total, "dones")?;
    let (act_addr, act_r) = checked_byte_range::<u8>(actors_ptr, total, "actors")?;
    let (nv_addr, nv_r) = checked_byte_range::<f32>(next_values_ptr, num_envs, "next_values")?;
    let (na_addr, na_r) = checked_byte_range::<u8>(next_actors_ptr, num_envs, "next_actors")?;
    let (adv_addr, adv_r) = checked_byte_range::<f32>(out_adv_ptr, total, "out_adv")?;
    let (ret_addr, ret_r) = checked_byte_range::<f32>(out_ret_ptr, total, "out_ret")?;
    let (zt_addr, zt_r) = checked_byte_range::<f32>(out_z_ptr, total, "out_z")?;

    check_disjoint_ranges(
        &[("out_adv", adv_r), ("out_ret", ret_r), ("out_z", zt_r)],
        &[
            ("rewards", rew_r),
            ("values", val_r),
            ("dones", done_r),
            ("actors", act_r),
            ("next_values", nv_r),
            ("next_actors", na_r),
        ],
    )?;

    if total == 0 {
        return Ok(());
    }

    py.detach(|| {
        // SAFETY: All pointers validated non-null, aligned, non-overflowing, and disjoint.
        unsafe {
            let rewards = std::slice::from_raw_parts(rew_addr as *const f32, total);
            let values = std::slice::from_raw_parts(val_addr as *const f32, total);
            let dones = std::slice::from_raw_parts(done_addr as *const f32, total);
            let actors = std::slice::from_raw_parts(act_addr as *const u8, total);
            let next_values = std::slice::from_raw_parts(nv_addr as *const f32, num_envs);
            let next_actors = std::slice::from_raw_parts(na_addr as *const u8, num_envs);
            let out_adv = std::slice::from_raw_parts_mut(adv_addr as *mut f32, total);
            let out_ret = std::slice::from_raw_parts_mut(ret_addr as *mut f32, total);
            let out_z = std::slice::from_raw_parts_mut(zt_addr as *mut f32, total);

            out_adv
                .par_chunks_exact_mut(t_len)
                .zip(out_ret.par_chunks_exact_mut(t_len))
                .zip(out_z.par_chunks_exact_mut(t_len))
                .enumerate()
                .for_each(|(e, ((adv_s, ret_s), z_s))| {
                    let s0 = e * t_len;
                    let s1 = s0 + t_len;
                    compute_alternating_gae_z_targets(
                        &rewards[s0..s1],
                        &values[s0..s1],
                        &dones[s0..s1],
                        &actors[s0..s1],
                        next_values[e],
                        next_actors[e],
                        gamma,
                        gae_lambda,
                        adv_s,
                        ret_s,
                        z_s,
                    );
                });
        }
    });
    Ok(())
}

/// GIL-free exact simultaneous-move R-NaD GAE + semi-MDP carry-through + unclamped `z_targets`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn compute_simultaneous_gae_z_targets_ptrs(
    py: Python<'_>,
    t_len: usize,
    num_envs: usize,
    rewards_ptr: usize,
    kl_ptr: usize,
    values_ptr: usize,
    dones_ptr: usize,
    acted_mask_ptr: usize,
    last_values_ptr: usize,
    last_returns_ptr: usize,
    rnad_eta: f32,
    gamma: f32,
    gae_lambda: f32,
    shaped_rewards_ptr: usize,
    advantages_ptr: usize,
    returns_ptr: usize,
    z_targets_ptr: usize,
    policy_mask_ptr: usize,
    value_mask_ptr: usize,
) -> PyResult<()> {
    let tn = checked_mul_usize(t_len, num_envs, "t_len * num_envs")?;
    let total = checked_mul_usize(tn, 2, "t_len * num_envs * 2")?;
    let n2 = checked_mul_usize(num_envs, 2, "num_envs * 2")?;

    let (rew_addr, rew_r) = checked_byte_range::<f32>(rewards_ptr, total, "rewards")?;
    let (kl_addr, kl_r) = checked_byte_range::<f32>(kl_ptr, total, "kl")?;
    let (val_addr, val_r) = checked_byte_range::<f32>(values_ptr, total, "values")?;
    let (done_addr, done_r) = checked_byte_range::<f32>(dones_ptr, tn, "dones")?;
    let (act_addr, act_r) = checked_byte_range::<f32>(acted_mask_ptr, total, "acted_mask")?;
    let (lv_addr, lv_r) = checked_byte_range::<f32>(last_values_ptr, n2, "last_values")?;
    let (lr_addr, lr_r) = checked_byte_range::<f32>(last_returns_ptr, n2, "last_returns")?;

    let (sr_addr, sr_r) = checked_byte_range::<f32>(shaped_rewards_ptr, total, "shaped_rewards")?;
    let (adv_addr, adv_r) = checked_byte_range::<f32>(advantages_ptr, total, "advantages")?;
    let (ret_addr, ret_r) = checked_byte_range::<f32>(returns_ptr, total, "returns")?;
    let (zt_addr, zt_r) = checked_byte_range::<f32>(z_targets_ptr, total, "z_targets")?;
    let (pm_addr, pm_r) = checked_byte_range::<f32>(policy_mask_ptr, total, "policy_mask")?;
    let (vm_addr, vm_r) = checked_byte_range::<f32>(value_mask_ptr, total, "value_mask")?;

    check_disjoint_ranges(
        &[
            ("shaped_rewards", sr_r),
            ("advantages", adv_r),
            ("returns", ret_r),
            ("z_targets", zt_r),
            ("policy_mask", pm_r),
            ("value_mask", vm_r),
        ],
        &[
            ("rewards", rew_r),
            ("kl", kl_r),
            ("values", val_r),
            ("dones", done_r),
            ("acted_mask", act_r),
            ("last_values", lv_r),
            ("last_returns", lr_r),
        ],
    )?;

    if total == 0 {
        return Ok(());
    }

    py.detach(|| {
        // SAFETY: All pointers checked non-null, aligned, non-overflowing, and pairwise disjoint.
        unsafe {
            let inp = SimTargetInputs {
                t_len,
                num_envs,
                rewards: std::slice::from_raw_parts(rew_addr as *const f32, total),
                kl: std::slice::from_raw_parts(kl_addr as *const f32, total),
                values: std::slice::from_raw_parts(val_addr as *const f32, total),
                dones: std::slice::from_raw_parts(done_addr as *const f32, tn),
                acted_mask: std::slice::from_raw_parts(act_addr as *const f32, total),
                last_values: std::slice::from_raw_parts(lv_addr as *const f32, n2),
                last_returns: std::slice::from_raw_parts(lr_addr as *const f32, n2),
                rnad_eta,
                gamma,
                gae_lambda,
            };
            let mut out = SimTargetOutputs {
                shaped_rewards: std::slice::from_raw_parts_mut(sr_addr as *mut f32, total),
                advantages: std::slice::from_raw_parts_mut(adv_addr as *mut f32, total),
                returns: std::slice::from_raw_parts_mut(ret_addr as *mut f32, total),
                z_targets: std::slice::from_raw_parts_mut(zt_addr as *mut f32, total),
                policy_mask: std::slice::from_raw_parts_mut(pm_addr as *mut f32, total),
                value_mask: std::slice::from_raw_parts_mut(vm_addr as *mut f32, total),
            };
            compute_simultaneous_gae_z_targets(&inp, &mut out);
        }
    });
    Ok(())
}

/// GIL-free parallel CDF HL-Gauss bin target generator over `[-1.0, 1.0]`.
#[pyfunction]
pub fn hl_gauss_targets_ptrs(
    py: Python<'_>,
    targets_ptr: usize,
    out_ptr: usize,
    count: usize,
    num_bins: usize,
    sigma: f32,
) -> PyResult<()> {
    if num_bins < 2 {
        return Err(PyValueError::new_err("num_bins must be >= 2"));
    }
    let out_len = checked_mul_usize(count, num_bins, "count * num_bins")?;
    let (src_addr, src_r) = checked_byte_range::<f32>(targets_ptr, count, "targets")?;
    let (dst_addr, dst_r) = checked_byte_range::<f32>(out_ptr, out_len, "out")?;
    check_disjoint_ranges(&[("out", dst_r)], &[("targets", src_r)])?;
    if count == 0 {
        return Ok(());
    }

    py.detach(|| {
        // SAFETY: Pointers checked non-null, aligned, non-overflowing, and disjoint.
        let src = unsafe { std::slice::from_raw_parts(src_addr as *const f32, count) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut f32, out_len) };
        dst.par_chunks_exact_mut(num_bins)
            .zip(src.par_iter())
            .for_each(|(row, &val)| {
                hl_gauss_targets_into(val, sigma, row);
            });
    });
    Ok(())
}

#[pymodule(gil_used = true)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPokeBatchEnv>()?;
    m.add_class::<PyLiarsDiceBatchEnv>()?;
    m.add_class::<PyPokeVsBaselineEnv>()?;
    m.add_class::<PyPokeSmSearchEvalEnv>()?;
    m.add_function(wrap_pyfunction!(compute_alternating_gae_z_targets_ptrs, m)?)?;
    m.add_function(wrap_pyfunction!(
        compute_simultaneous_gae_z_targets_ptrs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(liars_dice_exact_nash_conv, m)?)?;
    m.add_function(wrap_pyfunction!(hl_gauss_targets_ptrs, m)?)?;
    Ok(())
}
