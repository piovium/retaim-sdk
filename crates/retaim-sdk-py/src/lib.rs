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
use retaim_poke_adapter::{
    Baseline, PokeEncoder, PokeKernel, PokeSpawner, PokeState, RandbatsData, pick_action,
};
use retaim_sdk_core::{
    BatchEnv, GameKernel, ObserverEncoder, SimTargetInputs, SimTargetOutputs, SplitMix64,
    StepBuffers, compute_simultaneous_gae_z_targets, hl_gauss_targets_into,
};

#[inline]
fn check_ptr_mut<T>(ptr: usize, len: usize, name: &str) -> PyResult<*mut T> {
    if len == 0 {
        return Ok(std::ptr::NonNull::<T>::dangling().as_ptr());
    }
    if ptr == 0 {
        return Err(PyValueError::new_err(format!("{name} pointer is null")));
    }
    if !ptr.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(PyValueError::new_err(format!(
            "{name} pointer is misaligned"
        )));
    }
    Ok(ptr as *mut T)
}

#[inline]
fn check_ptr_const<T>(ptr: usize, len: usize, name: &str) -> PyResult<*const T> {
    if len == 0 {
        return Ok(std::ptr::NonNull::<T>::dangling().as_ptr());
    }
    if ptr == 0 {
        return Err(PyValueError::new_err(format!("{name} pointer is null")));
    }
    if !ptr.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(PyValueError::new_err(format!(
            "{name} pointer is misaligned"
        )));
    }
    Ok(ptr as *const T)
}

#[inline]
fn copy_obs_buffers(
    buf: &StepBuffers,
    obs_ptr: usize,
    tok_ptr: usize,
    mask_ptr: usize,
    priv_ptr: usize,
    acted_ptr: usize,
    active_ptr: usize,
) {
    // SAFETY: Caller verified non-null, aligned pointers for all non-zero slices and owns the backing memory.
    unsafe {
        if !buf.obs_f32.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.obs_f32.as_ptr(),
                obs_ptr as *mut f32,
                buf.obs_f32.len(),
            );
        }
        if !buf.token_ids.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.token_ids.as_ptr(),
                tok_ptr as *mut i32,
                buf.token_ids.len(),
            );
        }
        if !buf.action_mask.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.action_mask.as_ptr(),
                mask_ptr as *mut f32,
                buf.action_mask.len(),
            );
        }
        if !buf.priv_f32.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.priv_f32.as_ptr(),
                priv_ptr as *mut f32,
                buf.priv_f32.len(),
            );
        }
        if !buf.acted_mask.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.acted_mask.as_ptr(),
                acted_ptr as *mut f32,
                buf.acted_mask.len(),
            );
        }
        if !buf.active_mask.is_empty() {
            std::ptr::copy_nonoverlapping(
                buf.active_mask.as_ptr(),
                active_ptr as *mut f32,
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
    #[pyo3(signature = (num_envs, seed=42, max_turns=150, shaping_gamma=1.0))]
    pub fn new(num_envs: usize, seed: u64, max_turns: u16, shaping_gamma: f32) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data, max_turns);
        let env = BatchEnv::new(kernel, PokeSpawner, PokeEncoder, num_envs, seed)
            .with_shaping_gamma(shaping_gamma);
        let buf = StepBuffers::allocate(num_envs, &env.encoder);
        let action_scratch = vec![0usize; 2 * num_envs];
        Ok(Self {
            env,
            buf,
            action_scratch,
        })
    }

    pub fn num_envs(&self) -> usize {
        self.env.num_envs()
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
        let _ = check_ptr_mut::<f32>(obs_ptr, self.buf.obs_f32.len(), "obs")?;
        let _ = check_ptr_mut::<i32>(tok_ptr, self.buf.token_ids.len(), "tok")?;
        let _ = check_ptr_mut::<f32>(mask_ptr, self.buf.action_mask.len(), "mask")?;
        let _ = check_ptr_mut::<f32>(priv_ptr, self.buf.priv_f32.len(), "priv")?;
        let _ = check_ptr_mut::<f32>(acted_ptr, self.buf.acted_mask.len(), "acted")?;
        let _ = check_ptr_mut::<f32>(active_ptr, self.buf.active_mask.len(), "active")?;

        py.detach(|| {
            self.env.observe_into(&mut self.buf);
            copy_obs_buffers(
                &self.buf, obs_ptr, tok_ptr, mask_ptr, priv_ptr, acted_ptr, active_ptr,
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
        let a_ptr = check_ptr_const::<i64>(actions_ptr, n_act, "actions")?;
        let _ = check_ptr_mut::<f32>(obs_ptr, self.buf.obs_f32.len(), "obs")?;
        let _ = check_ptr_mut::<i32>(tok_ptr, self.buf.token_ids.len(), "tok")?;
        let _ = check_ptr_mut::<f32>(mask_ptr, self.buf.action_mask.len(), "mask")?;
        let _ = check_ptr_mut::<f32>(priv_ptr, self.buf.priv_f32.len(), "priv")?;
        let _ = check_ptr_mut::<f32>(acted_ptr, self.buf.acted_mask.len(), "acted")?;
        let _ = check_ptr_mut::<f32>(active_ptr, self.buf.active_mask.len(), "active")?;
        let _ = check_ptr_mut::<f32>(rewards_ptr, self.buf.rewards.len(), "rewards")?;
        let _ = check_ptr_mut::<f32>(dones_ptr, self.buf.dones.len(), "dones")?;
        let _ = check_ptr_mut::<f32>(truncated_ptr, self.buf.truncated.len(), "truncated")?;
        let _ = check_ptr_mut::<f32>(term_vals_ptr, self.buf.terminal_values.len(), "term_vals")?;
        let max_slot = self.buf.action_dim.saturating_sub(1);
        let a_addr = a_ptr as usize;

        py.detach(|| {
            // SAFETY: Caller guarantees contiguous `n_act` int64 values remain alive for this call.
            let act_in = unsafe { std::slice::from_raw_parts(a_addr as *const i64, n_act) };
            for (dst, &src) in self.action_scratch.iter_mut().zip(act_in.iter()) {
                *dst = if src < 0 {
                    0
                } else {
                    (src as usize).min(max_slot)
                };
            }
            self.env.step_into(&self.action_scratch, &mut self.buf);
            copy_obs_buffers(
                &self.buf, obs_ptr, tok_ptr, mask_ptr, priv_ptr, acted_ptr, active_ptr,
            );
            // SAFETY: Verified non-null, aligned output buffers of matching length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.buf.rewards.as_ptr(),
                    rewards_ptr as *mut f32,
                    self.buf.rewards.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.dones.as_ptr(),
                    dones_ptr as *mut f32,
                    self.buf.dones.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.truncated.as_ptr(),
                    truncated_ptr as *mut f32,
                    self.buf.truncated.len(),
                );
                std::ptr::copy_nonoverlapping(
                    self.buf.terminal_values.as_ptr(),
                    term_vals_ptr as *mut f32,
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
    score: f32,
}

fn auto_advance_eval_slot(kernel: &PokeKernel, slot: &mut EvalSlot, scratch: &mut [f32]) {
    for _ in 0..32 {
        if kernel.is_terminal(&slot.state) {
            slot.done = true;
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
    #[pyo3(signature = (num_games, baseline, worlds=4, iters_per_world=1000, seed=42, max_turns=150))]
    pub fn new(
        num_games: usize,
        baseline: &str,
        worlds: usize,
        iters_per_world: u32,
        seed: u64,
        max_turns: u16,
    ) -> PyResult<Self> {
        if num_games == 0 || !num_games.is_multiple_of(2) {
            return Err(PyValueError::new_err(
                "num_games must be positive and even for paired mirror evaluation",
            ));
        }
        let baseline_enum = parse_baseline(baseline, worlds, iters_per_world)?;
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data.clone(), max_turns);
        let encoder = PokeEncoder;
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
        let _ = check_ptr_mut::<f32>(obs_ptr, n * self.obs_dim, "obs")?;
        let _ = check_ptr_mut::<i32>(tok_ptr, n * self.num_tokens, "tok")?;
        let _ = check_ptr_mut::<f32>(mask_ptr, n * self.action_dim, "mask")?;
        let _ = check_ptr_mut::<f32>(active_ptr, n, "active")?;

        let obs_dim = self.obs_dim;
        let tok_dim = self.num_tokens;
        let act_dim = self.action_dim;

        let active_count = py.detach(|| {
            // SAFETY: Pointers validated for length and alignment above; disjoint per-slot writes.
            let obs_all =
                unsafe { std::slice::from_raw_parts_mut(obs_ptr as *mut f32, n * obs_dim) };
            let tok_all =
                unsafe { std::slice::from_raw_parts_mut(tok_ptr as *mut i32, n * tok_dim) };
            let mask_all =
                unsafe { std::slice::from_raw_parts_mut(mask_ptr as *mut f32, n * act_dim) };
            let active_all = unsafe { std::slice::from_raw_parts_mut(active_ptr as *mut f32, n) };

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
                        mk[0] = 1.0;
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
        let a_ptr = check_ptr_const::<i64>(actions_ptr, n, "actions")?;
        let a_addr = a_ptr as usize;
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
                    let mut scratch = [0.0f32; 32];
                    let buf = if act_dim <= 32 {
                        &mut scratch[..act_dim]
                    } else {
                        &mut scratch[..]
                    };
                    auto_advance_eval_slot(kernel, slot, buf);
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
    let total = t_len * num_envs * 2;
    let tn = t_len * num_envs;
    let n2 = num_envs * 2;
    let _ = check_ptr_const::<f32>(rewards_ptr, total, "rewards")?;
    let _ = check_ptr_const::<f32>(kl_ptr, total, "kl")?;
    let _ = check_ptr_const::<f32>(values_ptr, total, "values")?;
    let _ = check_ptr_const::<f32>(dones_ptr, tn, "dones")?;
    let _ = check_ptr_const::<f32>(acted_mask_ptr, total, "acted_mask")?;
    let _ = check_ptr_const::<f32>(last_values_ptr, n2, "last_values")?;
    let _ = check_ptr_const::<f32>(last_returns_ptr, n2, "last_returns")?;
    let _ = check_ptr_mut::<f32>(shaped_rewards_ptr, total, "shaped_rewards")?;
    let _ = check_ptr_mut::<f32>(advantages_ptr, total, "advantages")?;
    let _ = check_ptr_mut::<f32>(returns_ptr, total, "returns")?;
    let _ = check_ptr_mut::<f32>(z_targets_ptr, total, "z_targets")?;
    let _ = check_ptr_mut::<f32>(policy_mask_ptr, total, "policy_mask")?;
    let _ = check_ptr_mut::<f32>(value_mask_ptr, total, "value_mask")?;

    if total == 0 {
        return Ok(());
    }

    py.detach(|| {
        // SAFETY: All pointers checked non-null and aligned for exact element counts.
        unsafe {
            let inp = SimTargetInputs {
                t_len,
                num_envs,
                rewards: std::slice::from_raw_parts(rewards_ptr as *const f32, total),
                kl: std::slice::from_raw_parts(kl_ptr as *const f32, total),
                values: std::slice::from_raw_parts(values_ptr as *const f32, total),
                dones: std::slice::from_raw_parts(dones_ptr as *const f32, tn),
                acted_mask: std::slice::from_raw_parts(acted_mask_ptr as *const f32, total),
                last_values: std::slice::from_raw_parts(last_values_ptr as *const f32, n2),
                last_returns: std::slice::from_raw_parts(last_returns_ptr as *const f32, n2),
                rnad_eta,
                gamma,
                gae_lambda,
            };
            let mut out = SimTargetOutputs {
                shaped_rewards: std::slice::from_raw_parts_mut(
                    shaped_rewards_ptr as *mut f32,
                    total,
                ),
                advantages: std::slice::from_raw_parts_mut(advantages_ptr as *mut f32, total),
                returns: std::slice::from_raw_parts_mut(returns_ptr as *mut f32, total),
                z_targets: std::slice::from_raw_parts_mut(z_targets_ptr as *mut f32, total),
                policy_mask: std::slice::from_raw_parts_mut(policy_mask_ptr as *mut f32, total),
                value_mask: std::slice::from_raw_parts_mut(value_mask_ptr as *mut f32, total),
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
    let _ = check_ptr_const::<f32>(targets_ptr, count, "targets")?;
    let _ = check_ptr_mut::<f32>(out_ptr, count * num_bins, "out")?;
    if count == 0 {
        return Ok(());
    }

    py.detach(|| {
        // SAFETY: Pointers checked non-null, aligned, and disjoint for `count` and `count * num_bins`.
        let src = unsafe { std::slice::from_raw_parts(targets_ptr as *const f32, count) };
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, count * num_bins) };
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
    m.add_class::<PyPokeVsBaselineEnv>()?;
    m.add_function(wrap_pyfunction!(
        compute_simultaneous_gae_z_targets_ptrs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(hl_gauss_targets_ptrs, m)?)?;
    Ok(())
}
