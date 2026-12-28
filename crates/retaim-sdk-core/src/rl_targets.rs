// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Game-agnostic RL target computation: CDF HL-Gauss 31-bin value targets,
//! alternating / single-player GAE, and exact simultaneous-move R-NaD GAE
//! with zero-decay semi-MDP carry-through for asymmetric forced waits.

pub const HL_NUM_BINS: usize = 31;

/// Error function approximation (Abramowitz & Stegun 7.1.26, max abs error `< 1.5e-7`).
#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-a * a).exp();
    sign * y
}

/// Write normalized CDF HL-Gauss distributional target over `[-1.0, 1.0]` into `out`.
#[inline]
pub fn hl_gauss_targets_into(target: f32, sigma: f32, out: &mut [f32]) {
    let k = out.len();
    assert!(k >= 2, "HL-Gauss requires >= 2 bins");
    let v_min = -1.0f32;
    let v_max = 1.0f32;
    let width = (v_max - v_min) / (k as f32);
    let mu = target.clamp(v_min, v_max);
    let denom = (sigma.max(1e-4) * core::f32::consts::SQRT_2).recip();

    let mut cdf_prev = 0.5 * (1.0 + erf_f32((v_min - mu) * denom));
    let mut sum = 0.0f32;
    for (i, slot) in out.iter_mut().enumerate() {
        let right = if i + 1 == k {
            v_max
        } else {
            v_min + ((i + 1) as f32) * width
        };
        let cdf_next = 0.5 * (1.0 + erf_f32((right - mu) * denom));
        let p = (cdf_next - cdf_prev).max(0.0);
        *slot = p;
        sum += p;
        cdf_prev = cdf_next;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for slot in out.iter_mut() {
            *slot *= inv;
        }
    } else {
        let uni = 1.0 / (k as f32);
        out.fill(uni);
    }
}

/// Recover scalar expectation from a normalized HL-Gauss bin distribution over `[-1.0, 1.0]`.
#[inline]
pub fn hl_gauss_expectation(probs: &[f32]) -> f32 {
    let k = probs.len() as f32;
    let width = 2.0 / k;
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        let center = -1.0 + ((i as f32) + 0.5) * width;
        acc += p * center;
    }
    acc
}

/// Alternating-turn / single-player GAE and `gamma = 1.0` return targets.
///
/// Sign flip occurs strictly when `actor[t+1] != actor[t]` (never flips for 1P POMDP).
/// `out_z` is clamped to `[-1.0, 1.0]` only on output (assuming bounded game outcomes
/// consistent with `GameKernel::terminal_value`); `z_acc` stays unclamped during recursion
/// so PBRS shaping potentials telescope cleanly.
#[allow(clippy::too_many_arguments)]
pub fn compute_alternating_gae_z_targets(
    rewards: &[f32],
    values: &[f32],
    dones: &[f32],
    actors: &[u8],
    next_value: f32,
    next_actor: u8,
    gamma: f32,
    gae_lambda: f32,
    out_adv: &mut [f32],
    out_ret: &mut [f32],
    out_z: &mut [f32],
) {
    let t_len = rewards.len();
    assert_eq!(values.len(), t_len);
    assert_eq!(dones.len(), t_len);
    assert_eq!(actors.len(), t_len);
    assert_eq!(out_adv.len(), t_len);
    assert_eq!(out_ret.len(), t_len);
    assert_eq!(out_z.len(), t_len);

    let mut gae = 0.0f32;
    let mut z_acc = next_value;
    let mut nxt_v = next_value;
    let mut nxt_actor = next_actor;

    for t in (0..t_len).rev() {
        let not_done = 1.0 - dones[t];
        let same_actor = actors[t] == nxt_actor;
        let sign = if same_actor { 1.0 } else { -1.0 };
        let delta = rewards[t] + gamma * not_done * sign * nxt_v - values[t];
        gae = delta + gamma * gae_lambda * not_done * sign * gae;
        out_adv[t] = gae;
        out_ret[t] = gae + values[t];
        z_acc = rewards[t] + not_done * sign * z_acc;
        out_z[t] = z_acc.clamp(-1.0, 1.0);
        nxt_v = values[t];
        nxt_actor = actors[t];
    }
}

/// Inputs for simultaneous-move 2-player exact zero-sum R-NaD GAE targets.
/// All buffers have shape `[T, N, 2]` (row-major flattened).
pub struct SimTargetInputs<'a> {
    pub t_len: usize,
    pub num_envs: usize,
    /// Raw environment reward per seat `[T, N, 2]`.
    pub rewards: &'a [f32],
    /// Policy KL penalty `KL(pi_i || pi_reg_i)` per seat `[T, N, 2]` (0 when `acted_mask == 0`).
    pub kl: &'a [f32],
    /// Critic value predictions `V_i(s_t)` `[T, N, 2]`.
    pub values: &'a [f32],
    /// Episode done flags `[T, N]`.
    pub dones: &'a [f32],
    /// `1.0` iff seat had a genuine choice (`active && n_legal > 1`) `[T, N, 2]`.
    pub acted_mask: &'a [f32],
    /// Bootstrap value `V_i(s_T)` `[N, 2]`.
    pub last_values: &'a [f32],
    /// Unregularized trailing return bootstrap for `z_targets` `[N, 2]`.
    pub last_returns: &'a [f32],
    pub rnad_eta: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
}

/// Outputs for simultaneous-move targets, shape `[T, N, 2]`.
pub struct SimTargetOutputs<'a> {
    /// Zero-sum shaped reward `r_i' = r_i - eta*KL_i + eta*KL_{1-i}`.
    pub shaped_rewards: &'a mut [f32],
    pub advantages: &'a mut [f32],
    pub returns: &'a mut [f32],
    /// Unregularized MC outcome target accumulated from raw `rewards` (clamped only on output).
    pub z_targets: &'a mut [f32],
    pub policy_mask: &'a mut [f32],
    pub value_mask: &'a mut [f32],
}

/// Exact simultaneous-move R-NaD GAE target calculation honoring three invariants:
/// 1. **Zero-sum R-NaD symmetry**: `r_i' = r_i - eta * KL_i + eta * KL_{1-i}`, ensuring
///    `r_0' + r_1' == r_0 + r_1` on every turn.
/// 2. **Semi-MDP carry-through for asymmetric forced waits**: when `acted_mask[t, e, s] == 0`
///    and the episode did NOT terminate, the seat had no decision (`policy_mask = 0`,
///    `value_mask = 0`), and GAE propagates across step `t` with `gamma_eff = 1.0`,
///    `lambda_eff = 1.0` so the prior decision suffers zero spurious discount decay.
/// 3. **Exact unclamped `z_targets` recursion**: `z_acc` accumulates raw unregularized
///    `inp.rewards` independently of `pending_rew`, never double-counting terminal waits
///    and never breaking PBRS telescoping via in-loop clamping.
pub fn compute_simultaneous_gae_z_targets(
    inp: &SimTargetInputs<'_>,
    out: &mut SimTargetOutputs<'_>,
) {
    let t_len = inp.t_len;
    let n = inp.num_envs;
    let expected = t_len * n * 2;
    assert_eq!(inp.rewards.len(), expected);
    assert_eq!(inp.kl.len(), expected);
    assert_eq!(inp.values.len(), expected);
    assert_eq!(inp.acted_mask.len(), expected);
    assert_eq!(inp.dones.len(), t_len * n);
    assert_eq!(inp.last_values.len(), n * 2);
    assert_eq!(inp.last_returns.len(), n * 2);
    assert_eq!(out.shaped_rewards.len(), expected);
    assert_eq!(out.advantages.len(), expected);
    assert_eq!(out.returns.len(), expected);
    assert_eq!(out.z_targets.len(), expected);
    assert_eq!(out.policy_mask.len(), expected);
    assert_eq!(out.value_mask.len(), expected);

    let idx = |t: usize, e: usize, s: usize| ((t * n) + e) * 2 + s;

    for e in 0..n {
        let mut next_val = [inp.last_values[e * 2], inp.last_values[e * 2 + 1]];
        let mut gae = [0.0f32; 2];
        let mut z_acc = [inp.last_returns[e * 2], inp.last_returns[e * 2 + 1]];
        let mut pending_rew = [0.0f32; 2];

        for t in (0..t_len).rev() {
            let done = inp.dones[t * n + e] > 0.5;

            let k0 = if inp.acted_mask[idx(t, e, 0)] > 0.5 {
                inp.kl[idx(t, e, 0)]
            } else {
                0.0
            };
            let k1 = if inp.acted_mask[idx(t, e, 1)] > 0.5 {
                inp.kl[idx(t, e, 1)]
            } else {
                0.0
            };
            let r0 = inp.rewards[idx(t, e, 0)] - inp.rnad_eta * (k0 - k1);
            let r1 = inp.rewards[idx(t, e, 1)] - inp.rnad_eta * (k1 - k0);
            let r_pair = [r0, r1];

            for s in 0..2usize {
                let k = idx(t, e, s);
                let acted = inp.acted_mask[k] > 0.5;
                let raw_r = inp.rewards[k];
                out.shaped_rewards[k] = r_pair[s];

                if done {
                    z_acc[s] = raw_r;
                    out.z_targets[k] = z_acc[s].clamp(-1.0, 1.0);
                    if acted {
                        pending_rew[s] = 0.0;
                        let delta = r_pair[s] - inp.values[k];
                        gae[s] = delta;
                        out.advantages[k] = gae[s];
                        out.returns[k] = r_pair[s];
                        out.policy_mask[k] = 1.0;
                        out.value_mask[k] = 1.0;
                        next_val[s] = inp.values[k];
                    } else {
                        pending_rew[s] = r_pair[s];
                        gae[s] = 0.0;
                        out.advantages[k] = 0.0;
                        out.returns[k] = r_pair[s];
                        out.policy_mask[k] = 0.0;
                        out.value_mask[k] = 0.0;
                        next_val[s] = 0.0;
                    }
                } else {
                    z_acc[s] += raw_r;
                    out.z_targets[k] = z_acc[s].clamp(-1.0, 1.0);
                    if acted {
                        let eff_r = r_pair[s] + pending_rew[s];
                        let delta = eff_r + inp.gamma * next_val[s] - inp.values[k];
                        gae[s] = delta + inp.gamma * inp.gae_lambda * gae[s];
                        out.advantages[k] = gae[s];
                        out.returns[k] = gae[s] + inp.values[k];
                        out.policy_mask[k] = 1.0;
                        out.value_mask[k] = 1.0;
                        next_val[s] = inp.values[k];
                        pending_rew[s] = 0.0;
                    } else {
                        pending_rew[s] += r_pair[s];
                        out.advantages[k] = 0.0;
                        out.returns[k] = 0.0;
                        out.policy_mask[k] = 0.0;
                        out.value_mask[k] = 0.0;
                        // `gae[s]` and `next_val[s]` intentionally pass straight through untouched.
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hl_gauss_sums_to_one_and_recovers_mean() {
        let mut bins = [0.0f32; HL_NUM_BINS];
        for target in [-0.8f32, -0.3, 0.0, 0.45, 0.85] {
            hl_gauss_targets_into(target, 0.08, &mut bins);
            let s: f32 = bins.iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "sum={s}");
            let mu = hl_gauss_expectation(&bins);
            assert!((mu - target).abs() < 0.03, "target={target} mu={mu}");
        }
    }

    #[test]
    fn simultaneous_rnad_preserves_exact_zero_sum_and_clean_z_targets() {
        let t_len = 3;
        let num_envs = 1;
        let rewards = [0.0, 0.0, 0.0, 0.0, 1.0, -1.0];
        let kl = [0.35, 0.12, 0.05, 0.81, 0.22, 0.0];
        let values = [0.1, -0.1, 0.2, -0.2, 0.3, -0.3];
        let dones = [0.0, 0.0, 1.0];
        let acted_mask = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

        let mut sr = [0.0; 6];
        let mut adv = [0.0; 6];
        let mut ret = [0.0; 6];
        let mut z = [0.0; 6];
        let mut pm = [0.0; 6];
        let mut vm = [0.0; 6];

        compute_simultaneous_gae_z_targets(
            &SimTargetInputs {
                t_len,
                num_envs,
                rewards: &rewards,
                kl: &kl,
                values: &values,
                dones: &dones,
                acted_mask: &acted_mask,
                last_values: &[0.0, 0.0],
                last_returns: &[0.0, 0.0],
                rnad_eta: 0.025,
                gamma: 0.99,
                gae_lambda: 0.95,
            },
            &mut SimTargetOutputs {
                shaped_rewards: &mut sr,
                advantages: &mut adv,
                returns: &mut ret,
                z_targets: &mut z,
                policy_mask: &mut pm,
                value_mask: &mut vm,
            },
        );
        for t in 0..t_len {
            let sum_r = sr[t * 2] + sr[t * 2 + 1];
            assert!(sum_r.abs() < 1e-6, "t={t} zero-sum violated: {sum_r}");
            // `z_targets` must remain pure raw outcomes (uncontaminated by R-NaD KL).
            assert!((z[t * 2] - 1.0).abs() < 1e-6, "t={t} s0 z={}", z[t * 2]);
            assert!(
                (z[t * 2 + 1] - (-1.0)).abs() < 1e-6,
                "t={t} s1 z={}",
                z[t * 2 + 1]
            );
        }
    }

    #[test]
    fn simultaneous_done_wait_does_not_double_count_or_break_pbrs_telescoping() {
        let mut sr = [0.0; 4];
        let mut adv = [0.0; 4];
        let mut ret = [0.0; 4];
        let mut z = [0.0; 4];
        let mut pm = [0.0; 4];
        let mut vm = [0.0; 4];

        // Case 1: Draw with PBRS (r_1=+0.4, r_0=-0.4) and seat 1 waiting at terminal step.
        compute_simultaneous_gae_z_targets(
            &SimTargetInputs {
                t_len: 2,
                num_envs: 1,
                rewards: &[0.4, -0.4, -0.4, 0.4],
                kl: &[0.0; 4],
                values: &[0.0; 4],
                dones: &[0.0, 1.0],
                acted_mask: &[1.0, 1.0, 1.0, 0.0],
                last_values: &[0.0, 0.0],
                last_returns: &[0.0, 0.0],
                rnad_eta: 0.0,
                gamma: 0.99,
                gae_lambda: 0.95,
            },
            &mut SimTargetOutputs {
                shaped_rewards: &mut sr,
                advantages: &mut adv,
                returns: &mut ret,
                z_targets: &mut z,
                policy_mask: &mut pm,
                value_mask: &mut vm,
            },
        );
        assert!(
            z[1].abs() < 1e-6,
            "double-count in draw PBRS: z[0,1]={}",
            z[1]
        );
        assert!(ret[1].abs() < 1e-6, "ret[0,1]={}", ret[1]);

        // Case 2: Fractional terminal reward -0.5 with seat 1 waiting at terminal step.
        compute_simultaneous_gae_z_targets(
            &SimTargetInputs {
                t_len: 2,
                num_envs: 1,
                rewards: &[0.0, 0.0, 0.5, -0.5],
                kl: &[0.0; 4],
                values: &[0.0; 4],
                dones: &[0.0, 1.0],
                acted_mask: &[1.0, 1.0, 1.0, 0.0],
                last_values: &[0.0, 0.0],
                last_returns: &[0.0, 0.0],
                rnad_eta: 0.0,
                gamma: 0.99,
                gae_lambda: 0.95,
            },
            &mut SimTargetOutputs {
                shaped_rewards: &mut sr,
                advantages: &mut adv,
                returns: &mut ret,
                z_targets: &mut z,
                policy_mask: &mut pm,
                value_mask: &mut vm,
            },
        );
        assert!((z[1] - (-0.5)).abs() < 1e-6, "expected -0.5, got {}", z[1]);

        // Case 3: Win +1.0 with PBRS step exceeding 1.0 (r_1=+1.2, r_0=-0.2) must telescope to 1.0.
        compute_simultaneous_gae_z_targets(
            &SimTargetInputs {
                t_len: 2,
                num_envs: 1,
                rewards: &[-0.2, 0.2, 1.2, -1.2],
                kl: &[0.0; 4],
                values: &[0.0; 4],
                dones: &[0.0, 1.0],
                acted_mask: &[1.0, 1.0, 1.0, 1.0],
                last_values: &[0.0, 0.0],
                last_returns: &[0.0, 0.0],
                rnad_eta: 0.0,
                gamma: 0.99,
                gae_lambda: 0.95,
            },
            &mut SimTargetOutputs {
                shaped_rewards: &mut sr,
                advantages: &mut adv,
                returns: &mut ret,
                z_targets: &mut z,
                policy_mask: &mut pm,
                value_mask: &mut vm,
            },
        );
        assert!(
            (z[0] - 1.0).abs() < 1e-6,
            "PBRS broke clamp: z[0,0]={}",
            z[0]
        );
        assert!(
            (z[1] - (-1.0)).abs() < 1e-6,
            "PBRS broke clamp: z[0,1]={}",
            z[1]
        );
    }

    #[test]
    fn forced_wait_has_zero_extra_gae_decay() {
        let rewards_full = [0.0, 0.0, 0.0, 0.0, -1.0, 1.0];
        let kl = [0.0; 6];
        let values_full = [0.0, 0.2, 0.5, 0.99, 0.0, 0.6];
        let dones_full = [0.0, 0.0, 1.0];
        let acted_full = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0];

        let mut sr = [0.0; 6];
        let mut adv = [0.0; 6];
        let mut ret = [0.0; 6];
        let mut z = [0.0; 6];
        let mut pm = [0.0; 6];
        let mut vm = [0.0; 6];
        compute_simultaneous_gae_z_targets(
            &SimTargetInputs {
                t_len: 3,
                num_envs: 1,
                rewards: &rewards_full,
                kl: &kl,
                values: &values_full,
                dones: &dones_full,
                acted_mask: &acted_full,
                last_values: &[0.0, 0.0],
                last_returns: &[0.0, 0.0],
                rnad_eta: 0.0,
                gamma: 0.99,
                gae_lambda: 0.95,
            },
            &mut SimTargetOutputs {
                shaped_rewards: &mut sr,
                advantages: &mut adv,
                returns: &mut ret,
                z_targets: &mut z,
                policy_mask: &mut pm,
                value_mask: &mut vm,
            },
        );
        assert_eq!(pm[2 + 1], 0.0);
        assert_eq!(vm[2 + 1], 0.0);
        assert_eq!(adv[2 + 1], 0.0);

        let mut adv_ref = [0.0; 4];
        let mut sr_ref = [0.0; 4];
        let mut ret_ref = [0.0; 4];
        let mut z_ref = [0.0; 4];
        let mut pm_ref = [0.0; 4];
        let mut vm_ref = [0.0; 4];
        compute_simultaneous_gae_z_targets(
            &SimTargetInputs {
                t_len: 2,
                num_envs: 1,
                rewards: &[0.0, 0.0, -1.0, 1.0],
                kl: &[0.0; 4],
                values: &[0.0, 0.2, 0.0, 0.6],
                dones: &[0.0, 1.0],
                acted_mask: &[1.0; 4],
                last_values: &[0.0, 0.0],
                last_returns: &[0.0, 0.0],
                rnad_eta: 0.0,
                gamma: 0.99,
                gae_lambda: 0.95,
            },
            &mut SimTargetOutputs {
                shaped_rewards: &mut sr_ref,
                advantages: &mut adv_ref,
                returns: &mut ret_ref,
                z_targets: &mut z_ref,
                policy_mask: &mut pm_ref,
                value_mask: &mut vm_ref,
            },
        );
        assert!(
            (adv[1] - adv_ref[1]).abs() < 1e-6,
            "seat 1 t=0 adv mismatch: {} vs {}",
            adv[1],
            adv_ref[1]
        );
    }

    #[test]
    fn alternating_and_single_player_sign_rules() {
        let mut adv = [0.0; 2];
        let mut ret = [0.0; 2];
        let mut z = [0.0; 2];
        compute_alternating_gae_z_targets(
            &[0.0, 1.0],
            &[0.2, 0.4],
            &[0.0, 1.0],
            &[0, 1],
            0.0,
            1,
            0.99,
            0.95,
            &mut adv,
            &mut ret,
            &mut z,
        );
        assert!((z[0] - (-1.0)).abs() < 1e-6);
        assert!((z[1] - 1.0).abs() < 1e-6);

        compute_alternating_gae_z_targets(
            &[0.1, 0.9],
            &[0.2, 0.4],
            &[0.0, 1.0],
            &[0, 0],
            0.0,
            0,
            0.99,
            0.95,
            &mut adv,
            &mut ret,
            &mut z,
        );
        assert!((z[0] - 1.0).abs() < 1e-6);
        assert!((z[1] - 0.9).abs() < 1e-6);
    }
}
