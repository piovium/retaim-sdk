// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Pure-Rust, zero-Python FP32 inference engine for `PlainCoreCtxNet` checkpoints
//! exported by `retaim-sdk-train`, implementing [`SearchEvaluator`] for standalone
//! Rust `SM-SO-ISMCTS` serving without Burn or a Python runtime.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;

use rayon::prelude::*;
use retaim_sdk_core::{GameKernel, ObserverEncoder};
use retaim_sdk_search::{EvalOutput, SearchEvaluator};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

/// Required `.safetensors` `__metadata__["sdk_format"]` value.
pub const SDK_CHECKPOINT_FORMAT: &str = "retaim-sdk-v1";
/// Required `.safetensors` `__metadata__["arch"]` value.
pub const ARCH_PLAIN_CORE_CTX: &str = "plain-core-ctx";

const RMS_NORM_EPS: f32 = 1e-6;
const MASK_FILL_NEG: f32 = -1e9;

/// Errors returned by fail-closed `.safetensors` loading or inference shape checks.
#[derive(Debug)]
pub enum InferError {
    Io(std::io::Error),
    Safetensors(safetensors::SafeTensorError),
    Json(serde_json::Error),
    Metadata(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    DtypeMismatch {
        tensor: String,
        actual: Dtype,
    },
    NonFiniteWeight(String),
    InvalidInput(String),
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Safetensors(e) => write!(f, "safetensors error: {e}"),
            Self::Json(e) => write!(f, "config_json parse error: {e}"),
            Self::Metadata(msg) => write!(f, "metadata validation error: {msg}"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor `{tensor}` shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::DtypeMismatch { tensor, actual } => {
                write!(
                    f,
                    "tensor `{tensor}` dtype mismatch: expected F32, got {actual:?}"
                )
            }
            Self::NonFiniteWeight(tensor) => {
                write!(f, "tensor `{tensor}` contains NaN or Inf weights")
            }
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
        }
    }
}

impl std::error::Error for InferError {}

impl From<std::io::Error> for InferError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<safetensors::SafeTensorError> for InferError {
    fn from(e: safetensors::SafeTensorError) -> Self {
        Self::Safetensors(e)
    }
}

impl From<serde_json::Error> for InferError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

/// Configuration mirroring `python/retaim_sdk_train/net.py::PlainCoreCtxConfig`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct PlainCoreCtxConfig {
    pub global_dim: usize,
    pub core_tokens: usize,
    pub ctx_tokens: usize,
    pub token_feat_dim: usize,
    pub vocab_size: usize,
    pub priv_dim: usize,
    pub action_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub ffn_mult: usize,
    pub hl_bins: usize,
    pub hl_sigma_ratio: f32,
    pub radial_soft_cap: f32,
    pub qk_norm: bool,
    pub peri_ln: bool,
}

impl PlainCoreCtxConfig {
    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.core_tokens + self.ctx_tokens
    }

    #[inline]
    pub fn obs_f32_dim(&self) -> usize {
        self.global_dim + self.num_tokens() * self.token_feat_dim
    }

    pub fn validate(&self) -> Result<(), InferError> {
        if self.global_dim < 1
            || self.core_tokens < 1
            || self.token_feat_dim < 1
            || self.vocab_size < 1
            || self.action_dim < 1
            || self.d_model < 1
            || self.n_heads < 1
            || !self.d_model.is_multiple_of(self.n_heads)
            || self.n_layers < 1
            || self.ffn_mult < 1
            || self.hl_bins < 2
            || !self.radial_soft_cap.is_finite()
        {
            return Err(InferError::Metadata(format!(
                "invalid PlainCoreCtxConfig: {self:?}"
            )));
        }
        Ok(())
    }
}

/// Output of a single `PlainCoreCtxNet` forward pass.
#[derive(Clone, Debug)]
pub struct ForwardOutput {
    pub logits: Vec<f32>,
    pub raw_logits: Vec<f32>,
    pub v_pub: f32,
    pub v_crit: f32,
}

struct Linear {
    weight: Vec<f32>, // [out_dim, in_dim] row-major
    bias: Option<Vec<f32>>,
    in_dim: usize,
    out_dim: usize,
}

impl Linear {
    /// Computes `Y[m, out_dim] = X[m, in_dim] @ W[out_dim, in_dim]^T (+ b)`.
    fn forward(&self, x: &[f32], m: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), m * self.in_dim);
        debug_assert_eq!(out.len(), m * self.out_dim);
        if m == 0 {
            return;
        }
        // SAFETY: slice lengths verified above; matrixmultiply reads `[m, k]` and `[n, k]^T`
        // and writes disjoint `[m, n]` row-major output.
        unsafe {
            matrixmultiply::sgemm(
                m,
                self.in_dim,
                self.out_dim,
                1.0,
                x.as_ptr(),
                self.in_dim as isize,
                1,
                self.weight.as_ptr(),
                1,
                self.in_dim as isize,
                0.0,
                out.as_mut_ptr(),
                self.out_dim as isize,
                1,
            );
        }
        if let Some(ref bias) = self.bias {
            for row in out.chunks_exact_mut(self.out_dim) {
                for (y, &b) in row.iter_mut().zip(bias.iter()) {
                    *y += b;
                }
            }
        }
    }
}

struct BlockWeights {
    cross_norm_q: Vec<f32>,
    cross_norm_kv: Vec<f32>,
    cross_q: Linear,
    cross_kv: Linear,
    cross_o: Linear,
    cross_q_norm: Option<Vec<f32>>,
    cross_k_norm: Option<Vec<f32>>,
    cross_post_norm: Option<Vec<f32>>,

    self_norm: Vec<f32>,
    qkv: Linear,
    o_proj: Linear,
    self_q_norm: Option<Vec<f32>>,
    self_k_norm: Option<Vec<f32>>,
    self_post_norm: Option<Vec<f32>>,

    ffn_norm: Vec<f32>,
    relu_fc1: Linear,
    relu_fc2: Linear,
    ffn_post_norm: Option<Vec<f32>>,
}

struct CriticWeights {
    priv_fc: Linear,
    critic_norm: Vec<f32>,
    critic_fc1: Linear,
    critic_fc2: Linear,
    critic_hl: Linear,
}

/// Pure-Rust FP32 `PlainCoreCtxNet` loaded from a `retaim-sdk-v1` `.safetensors` file.
pub struct PlainCoreCtxNet {
    cfg: PlainCoreCtxConfig,
    has_priv_critic: bool,
    hl_centers: Vec<f32>,

    token_emb: Vec<f32>, // [vocab_size, d_model]
    token_fc: Linear,
    pos_emb: Vec<f32>, // [num_tokens, d_model]
    global_fc: Linear,
    embed_norm: Vec<f32>,

    blocks: Vec<BlockWeights>,

    actor_norm: Vec<f32>,
    actor_fc1: Linear,
    actor_fc2: Linear,
    policy_head: Linear,
    value_hl: Linear,

    critic: Option<CriticWeights>,
}

fn read_f32_tensor(
    st: &SafeTensors<'_>,
    seen: &mut HashSet<String>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, InferError> {
    let view = st
        .tensor(name)
        .map_err(|_| InferError::Metadata(format!("missing required tensor `{name}`")))?;
    if view.dtype() != Dtype::F32 {
        return Err(InferError::DtypeMismatch {
            tensor: name.to_string(),
            actual: view.dtype(),
        });
    }
    if view.shape() != expected_shape {
        return Err(InferError::ShapeMismatch {
            tensor: name.to_string(),
            expected: expected_shape.to_vec(),
            actual: view.shape().to_vec(),
        });
    }
    let bytes = view.data();
    let n_elem: usize = expected_shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| InferError::Metadata(format!("tensor `{name}` shape overflows usize")))?;
    let expected_bytes = n_elem.checked_mul(4).ok_or_else(|| {
        InferError::Metadata(format!("tensor `{name}` byte size overflows usize"))
    })?;
    if bytes.len() != expected_bytes {
        return Err(InferError::Metadata(format!(
            "tensor `{name}` byte length {} != expected {expected_bytes}",
            bytes.len(),
        )));
    }
    let mut out = Vec::with_capacity(n_elem);
    for &chunk in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(InferError::NonFiniteWeight(name.to_string()));
        }
        out.push(v);
    }
    seen.insert(name.to_string());
    Ok(out)
}

fn load_linear(
    st: &SafeTensors<'_>,
    seen: &mut HashSet<String>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    with_bias: bool,
) -> Result<Linear, InferError> {
    let weight = read_f32_tensor(st, seen, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
    let bias = if with_bias {
        Some(read_f32_tensor(
            st,
            seen,
            &format!("{prefix}.bias"),
            &[out_dim],
        )?)
    } else {
        None
    };
    Ok(Linear {
        weight,
        bias,
        in_dim,
        out_dim,
    })
}

#[inline]
fn rms_norm_rows(x: &[f32], weight: &[f32], rows: usize, dim: usize, out: &mut [f32]) {
    let inv_dim = 1.0 / (dim as f32);
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f32;
        for &v in src {
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv_rms = (sum_sq * inv_dim + RMS_NORM_EPS).sqrt().recip();
        for ((d, &s), &w) in dst.iter_mut().zip(src.iter()).zip(weight.iter()) {
            *d = s * inv_rms * w;
        }
    }
}

#[inline]
fn rms_norm_head_inplace(x: &mut [f32], weight: &[f32], seq: usize, n_heads: usize, hd: usize) {
    let inv_hd = 1.0 / (hd as f32);
    let d = n_heads * hd;
    for t in 0..seq {
        for h in 0..n_heads {
            let base = t * d + h * hd;
            let slice = &mut x[base..base + hd];
            let mut sum_sq = 0.0f32;
            for &v in slice.iter() {
                sum_sq = v.mul_add(v, sum_sq);
            }
            let inv_rms = (sum_sq * inv_hd + RMS_NORM_EPS).sqrt().recip();
            for (v, &w) in slice.iter_mut().zip(weight.iter()) {
                *v *= inv_rms * w;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sdpa_single(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_stride: usize,
    kv_stride: usize,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    seq_q: usize,
    seq_k: usize,
    n_heads: usize,
    hd: usize,
    out: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) {
    let scale = (hd as f32).sqrt().recip();
    let d = n_heads * hd;
    scores_scratch.resize(seq_k, 0.0);
    for h in 0..n_heads {
        let h_off = h * hd;
        for qi in 0..seq_q {
            let q_row = &q[qi * q_stride + q_off + h_off..qi * q_stride + q_off + h_off + hd];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq_k {
                let k_row = &k[ki * kv_stride + k_off + h_off..ki * kv_stride + k_off + h_off + hd];
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot = q_row[i].mul_add(k_row[i], dot);
                }
                let s = dot * scale;
                scores_scratch[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in scores_scratch.iter_mut() {
                let e = (*s - max_s).exp();
                *s = e;
                sum_e += e;
            }
            let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            let o_row = &mut out[qi * d + h_off..qi * d + h_off + hd];
            o_row.fill(0.0);
            for (ki, &sw) in scores_scratch.iter().enumerate() {
                let w = sw * inv_sum;
                let v_row = &v[ki * kv_stride + v_off + h_off..ki * kv_stride + v_off + h_off + hd];
                for (od, &vv) in o_row.iter_mut().zip(v_row.iter()) {
                    *od = w.mul_add(vv, *od);
                }
            }
        }
    }
}

fn hl_expectation(logits: &[f32], centers: &[f32]) -> f32 {
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l > max_l {
            max_l = l;
        }
    }
    let mut sum_e = 0.0f32;
    let mut acc = 0.0f32;
    for (&l, &c) in logits.iter().zip(centers.iter()) {
        let e = (l - max_l).exp();
        sum_e += e;
        acc = e.mul_add(c, acc);
    }
    if sum_e > 0.0 { acc / sum_e } else { 0.0 }
}

impl PlainCoreCtxNet {
    /// Load and fail-closed verify a `retaim-sdk-v1` `.safetensors` file.
    pub fn load_safetensors(
        path: impl AsRef<Path>,
        require_critic: bool,
    ) -> Result<Self, InferError> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_safetensors_bytes(&bytes, require_critic)
    }

    /// Load and fail-closed verify a `retaim-sdk-v1` `.safetensors` byte buffer.
    pub fn from_safetensors_bytes(bytes: &[u8], require_critic: bool) -> Result<Self, InferError> {
        let (_, meta_hdr) = SafeTensors::read_metadata(bytes)?;
        let meta = meta_hdr
            .metadata()
            .as_ref()
            .ok_or_else(|| InferError::Metadata("missing __metadata__ header".into()))?;
        let fmt_v = meta.get("sdk_format").map(String::as_str);
        if fmt_v != Some(SDK_CHECKPOINT_FORMAT) {
            return Err(InferError::Metadata(format!(
                "unsupported sdk_format {fmt_v:?} (expected {SDK_CHECKPOINT_FORMAT:?})"
            )));
        }
        let arch_v = meta.get("arch").map(String::as_str);
        if arch_v != Some(ARCH_PLAIN_CORE_CTX) {
            return Err(InferError::Metadata(format!(
                "unsupported arch {arch_v:?} (expected {ARCH_PLAIN_CORE_CTX:?})"
            )));
        }
        let cfg_json = meta
            .get("config_json")
            .ok_or_else(|| InferError::Metadata("missing config_json metadata".into()))?;
        let mut cfg: PlainCoreCtxConfig = serde_json::from_str(cfg_json)?;
        cfg.validate()?;
        if let Some(raw_cap) = meta.get("radial_soft_cap") {
            let cap: f32 = raw_cap.parse().map_err(|_| {
                InferError::Metadata(format!("invalid radial_soft_cap metadata `{raw_cap}`"))
            })?;
            if !cap.is_finite() || (cap - cfg.radial_soft_cap).abs() > 1e-6 {
                return Err(InferError::Metadata(format!(
                    "radial_soft_cap metadata mismatch: meta={cap} vs config_json={}",
                    cfg.radial_soft_cap
                )));
            }
        }

        let include_critic = match meta.get("include_critic").map(String::as_str) {
            None | Some("1") => true,
            Some("0") => false,
            Some(other) => {
                return Err(InferError::Metadata(format!(
                    "invalid include_critic metadata value `{other}`"
                )));
            }
        };
        if require_critic && !include_critic {
            return Err(InferError::Metadata(
                "checkpoint exported without privileged critic weights".into(),
            ));
        }
        if !include_critic {
            cfg.priv_dim = 0;
        }
        let has_priv_critic = include_critic && cfg.priv_dim > 0;
        if require_critic && !has_priv_critic {
            return Err(InferError::Metadata(
                "checkpoint has priv_dim == 0 (no privileged critic)".into(),
            ));
        }

        let st = SafeTensors::deserialize(bytes)?;
        let mut seen = HashSet::new();
        let d = cfg.d_model;
        let hd = d / cfg.n_heads;
        let num_tok = cfg.num_tokens();
        let ffn_dim = d * cfg.ffn_mult;

        let token_emb = read_f32_tensor(&st, &mut seen, "token_emb.weight", &[cfg.vocab_size, d])?;
        let token_fc = load_linear(&st, &mut seen, "token_fc", cfg.token_feat_dim, d, true)?;
        let pos_emb = read_f32_tensor(&st, &mut seen, "pos_emb", &[1, num_tok.max(1), d])?;
        let global_fc = load_linear(&st, &mut seen, "global_fc", cfg.global_dim, d, true)?;
        let embed_norm = read_f32_tensor(&st, &mut seen, "embed_norm.weight", &[d])?;

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let pfx = format!("blocks.{i}");
            let cross_norm_q =
                read_f32_tensor(&st, &mut seen, &format!("{pfx}.cross_norm_q.weight"), &[d])?;
            let cross_norm_kv =
                read_f32_tensor(&st, &mut seen, &format!("{pfx}.cross_norm_kv.weight"), &[d])?;
            let cross_q = load_linear(&st, &mut seen, &format!("{pfx}.cross_q"), d, d, false)?;
            let cross_kv =
                load_linear(&st, &mut seen, &format!("{pfx}.cross_kv"), d, 2 * d, false)?;
            let cross_o = load_linear(&st, &mut seen, &format!("{pfx}.cross_o"), d, d, false)?;
            let cross_q_norm = if cfg.qk_norm {
                Some(read_f32_tensor(
                    &st,
                    &mut seen,
                    &format!("{pfx}.cross_q_norm.weight"),
                    &[hd],
                )?)
            } else {
                None
            };
            let cross_k_norm = if cfg.qk_norm {
                Some(read_f32_tensor(
                    &st,
                    &mut seen,
                    &format!("{pfx}.cross_k_norm.weight"),
                    &[hd],
                )?)
            } else {
                None
            };
            let cross_post_norm = if cfg.peri_ln {
                Some(read_f32_tensor(
                    &st,
                    &mut seen,
                    &format!("{pfx}.cross_post_norm.weight"),
                    &[d],
                )?)
            } else {
                None
            };

            let self_norm =
                read_f32_tensor(&st, &mut seen, &format!("{pfx}.self_norm.weight"), &[d])?;
            let qkv = load_linear(&st, &mut seen, &format!("{pfx}.qkv"), d, 3 * d, false)?;
            let o_proj = load_linear(&st, &mut seen, &format!("{pfx}.o_proj"), d, d, false)?;
            let self_q_norm = if cfg.qk_norm {
                Some(read_f32_tensor(
                    &st,
                    &mut seen,
                    &format!("{pfx}.self_q_norm.weight"),
                    &[hd],
                )?)
            } else {
                None
            };
            let self_k_norm = if cfg.qk_norm {
                Some(read_f32_tensor(
                    &st,
                    &mut seen,
                    &format!("{pfx}.self_k_norm.weight"),
                    &[hd],
                )?)
            } else {
                None
            };
            let self_post_norm = if cfg.peri_ln {
                Some(read_f32_tensor(
                    &st,
                    &mut seen,
                    &format!("{pfx}.self_post_norm.weight"),
                    &[d],
                )?)
            } else {
                None
            };

            let ffn_norm =
                read_f32_tensor(&st, &mut seen, &format!("{pfx}.ffn_norm.weight"), &[d])?;
            let relu_fc1 = load_linear(
                &st,
                &mut seen,
                &format!("{pfx}.relu_fc1"),
                d,
                ffn_dim,
                false,
            )?;
            let relu_fc2 = load_linear(
                &st,
                &mut seen,
                &format!("{pfx}.relu_fc2"),
                ffn_dim,
                d,
                false,
            )?;
            let ffn_post_norm = if cfg.peri_ln {
                Some(read_f32_tensor(
                    &st,
                    &mut seen,
                    &format!("{pfx}.ffn_post_norm.weight"),
                    &[d],
                )?)
            } else {
                None
            };

            blocks.push(BlockWeights {
                cross_norm_q,
                cross_norm_kv,
                cross_q,
                cross_kv,
                cross_o,
                cross_q_norm,
                cross_k_norm,
                cross_post_norm,
                self_norm,
                qkv,
                o_proj,
                self_q_norm,
                self_k_norm,
                self_post_norm,
                ffn_norm,
                relu_fc1,
                relu_fc2,
                ffn_post_norm,
            });
        }

        let actor_norm = read_f32_tensor(&st, &mut seen, "actor_norm.weight", &[d])?;
        let actor_fc1 = load_linear(&st, &mut seen, "actor_fc1", d, d, true)?;
        let actor_fc2 = load_linear(&st, &mut seen, "actor_fc2", d, d, true)?;
        let policy_head = load_linear(&st, &mut seen, "policy_head", d, cfg.action_dim, true)?;
        let value_hl = load_linear(&st, &mut seen, "value_hl", d, cfg.hl_bins, true)?;

        let critic = if has_priv_critic {
            let priv_fc = load_linear(&st, &mut seen, "priv_fc", cfg.priv_dim, d, true)?;
            let critic_norm = read_f32_tensor(&st, &mut seen, "critic_norm.weight", &[d])?;
            let critic_fc1 = load_linear(&st, &mut seen, "critic_fc1", d, d, true)?;
            let critic_fc2 = load_linear(&st, &mut seen, "critic_fc2", d, d, true)?;
            let critic_hl = load_linear(&st, &mut seen, "critic_hl", d, cfg.hl_bins, true)?;
            Some(CriticWeights {
                priv_fc,
                critic_norm,
                critic_fc1,
                critic_fc2,
                critic_hl,
            })
        } else {
            None
        };

        // Fail closed on any unexpected extra tensors (matches Python net.py).
        let mut extra: Vec<String> = st
            .names()
            .into_iter()
            .filter(|n| !seen.contains(*n))
            .map(str::to_string)
            .collect();
        if !extra.is_empty() {
            extra.sort_unstable();
            return Err(InferError::Metadata(format!(
                "unexpected extra tensors in checkpoint: {extra:?}"
            )));
        }

        let bins = cfg.hl_bins as f32;
        let hl_centers = (0..cfg.hl_bins)
            .map(|i| -1.0 + (2.0 * (i as f32) + 1.0) / bins)
            .collect();

        Ok(Self {
            cfg,
            has_priv_critic,
            hl_centers,
            token_emb,
            token_fc,
            pos_emb,
            global_fc,
            embed_norm,
            blocks,
            actor_norm,
            actor_fc1,
            actor_fc2,
            policy_head,
            value_hl,
            critic,
        })
    }

    #[inline]
    pub fn config(&self) -> &PlainCoreCtxConfig {
        &self.cfg
    }

    #[inline]
    pub fn has_priv_critic(&self) -> bool {
        self.has_priv_critic
    }

    /// Run FP32 forward inference on a single state observation.
    pub fn forward_single(
        &self,
        obs_f32: &[f32],
        token_ids: &[i32],
        action_mask: &[f32],
        priv_f32: Option<&[f32]>,
    ) -> Result<ForwardOutput, InferError> {
        let c = &self.cfg;
        if obs_f32.len() != c.obs_f32_dim() {
            return Err(InferError::InvalidInput(format!(
                "obs_f32 len {} != {}",
                obs_f32.len(),
                c.obs_f32_dim()
            )));
        }
        if token_ids.len() != c.num_tokens() {
            return Err(InferError::InvalidInput(format!(
                "token_ids len {} != {}",
                token_ids.len(),
                c.num_tokens()
            )));
        }
        if action_mask.len() != c.action_dim {
            return Err(InferError::InvalidInput(format!(
                "action_mask len {} != {}",
                action_mask.len(),
                c.action_dim
            )));
        }
        if let Some(pv) = priv_f32
            && pv.len() != c.priv_dim
        {
            return Err(InferError::InvalidInput(format!(
                "priv_f32 len {} != {}",
                pv.len(),
                c.priv_dim
            )));
        }

        let d = c.d_model;
        let hd = d / c.n_heads;
        let n_core = c.core_tokens;
        let n_ctx = c.ctx_tokens;
        let n_tok = c.num_tokens();
        let ffn_dim = d * c.ffn_mult;

        let g_feat = &obs_f32[..c.global_dim];
        let tok_feat = &obs_f32[c.global_dim..];

        let mut g_proj = vec![0.0f32; d];
        self.global_fc.forward(g_feat, 1, &mut g_proj);

        let mut x = vec![0.0f32; n_tok * d];
        self.token_fc.forward(tok_feat, n_tok, &mut x);
        let max_vid = c.vocab_size.saturating_sub(1) as i32;
        for (t, &raw_id) in token_ids.iter().enumerate() {
            let vid = raw_id.clamp(0, max_vid) as usize;
            let emb = &self.token_emb[vid * d..(vid + 1) * d];
            let pos = &self.pos_emb[t * d..(t + 1) * d];
            let row = &mut x[t * d..(t + 1) * d];
            for j in 0..d {
                row[j] += emb[j] + pos[j];
            }
        }

        for t in 0..n_core {
            let row = &mut x[t * d..(t + 1) * d];
            for (v, &g) in row.iter_mut().zip(g_proj.iter()) {
                *v += g;
            }
        }

        let mut core = vec![0.0f32; n_core * d];
        rms_norm_rows(&x[..n_core * d], &self.embed_norm, n_core, d, &mut core);

        let mut ctx = vec![0.0f32; n_ctx * d];
        if n_ctx > 0 {
            rms_norm_rows(&x[n_core * d..], &self.embed_norm, n_ctx, d, &mut ctx);
        }

        let mut core_norm = vec![0.0f32; n_core * d];
        let mut ctx_norm = vec![0.0f32; n_ctx * d];
        let mut q_buf = vec![0.0f32; n_core * d];
        let mut kv_buf = vec![0.0f32; n_ctx * 2 * d];
        let mut qkv_buf = vec![0.0f32; n_core * 3 * d];
        let mut attn_buf = vec![0.0f32; n_core * d];
        let mut proj_buf = vec![0.0f32; n_core * d];
        let mut post_buf = vec![0.0f32; n_core * d];
        let mut ffn_buf = vec![0.0f32; n_core * ffn_dim];
        let mut scores_scratch = Vec::with_capacity(n_ctx.max(n_core));

        for blk in &self.blocks {
            // 1. Cross-Attention: core -> ctx
            if n_ctx > 0 {
                rms_norm_rows(&core, &blk.cross_norm_q, n_core, d, &mut core_norm);
                rms_norm_rows(&ctx, &blk.cross_norm_kv, n_ctx, d, &mut ctx_norm);
                blk.cross_q.forward(&core_norm, n_core, &mut q_buf);
                blk.cross_kv.forward(&ctx_norm, n_ctx, &mut kv_buf);
                if let Some(ref qn) = blk.cross_q_norm {
                    rms_norm_head_inplace(&mut q_buf, qn, n_core, c.n_heads, hd);
                }
                if let Some(ref kn) = blk.cross_k_norm {
                    // K occupies the first `d` elements of each `2*d` row in `kv_buf`.
                    for t in 0..n_ctx {
                        rms_norm_head_inplace(
                            &mut kv_buf[t * 2 * d..t * 2 * d + d],
                            kn,
                            1,
                            c.n_heads,
                            hd,
                        );
                    }
                }
                sdpa_single(
                    &q_buf,
                    &kv_buf,
                    &kv_buf,
                    d,
                    2 * d,
                    0,
                    0,
                    d,
                    n_core,
                    n_ctx,
                    c.n_heads,
                    hd,
                    &mut attn_buf,
                    &mut scores_scratch,
                );
                blk.cross_o.forward(&attn_buf, n_core, &mut proj_buf);
                let upd = if let Some(ref pn) = blk.cross_post_norm {
                    rms_norm_rows(&proj_buf, pn, n_core, d, &mut post_buf);
                    &post_buf
                } else {
                    &proj_buf
                };
                for (cv, &u) in core.iter_mut().zip(upd.iter()) {
                    *cv += u;
                }
            }

            // 2. Self-Attention over core
            rms_norm_rows(&core, &blk.self_norm, n_core, d, &mut core_norm);
            blk.qkv.forward(&core_norm, n_core, &mut qkv_buf);
            if let Some(ref qn) = blk.self_q_norm {
                for t in 0..n_core {
                    rms_norm_head_inplace(
                        &mut qkv_buf[t * 3 * d..t * 3 * d + d],
                        qn,
                        1,
                        c.n_heads,
                        hd,
                    );
                }
            }
            if let Some(ref kn) = blk.self_k_norm {
                for t in 0..n_core {
                    rms_norm_head_inplace(
                        &mut qkv_buf[t * 3 * d + d..t * 3 * d + 2 * d],
                        kn,
                        1,
                        c.n_heads,
                        hd,
                    );
                }
            }
            sdpa_single(
                &qkv_buf,
                &qkv_buf,
                &qkv_buf,
                3 * d,
                3 * d,
                0,
                d,
                2 * d,
                n_core,
                n_core,
                c.n_heads,
                hd,
                &mut attn_buf,
                &mut scores_scratch,
            );
            blk.o_proj.forward(&attn_buf, n_core, &mut proj_buf);
            let upd = if let Some(ref pn) = blk.self_post_norm {
                rms_norm_rows(&proj_buf, pn, n_core, d, &mut post_buf);
                &post_buf
            } else {
                &proj_buf
            };
            for (cv, &u) in core.iter_mut().zip(upd.iter()) {
                *cv += u;
            }

            // 3. ReLU^2 FFN
            rms_norm_rows(&core, &blk.ffn_norm, n_core, d, &mut core_norm);
            blk.relu_fc1.forward(&core_norm, n_core, &mut ffn_buf);
            for v in &mut ffn_buf {
                let r = v.max(0.0);
                *v = r * r;
            }
            blk.relu_fc2.forward(&ffn_buf, n_core, &mut proj_buf);
            let upd = if let Some(ref pn) = blk.ffn_post_norm {
                rms_norm_rows(&proj_buf, pn, n_core, d, &mut post_buf);
                &post_buf
            } else {
                &proj_buf
            };
            for (cv, &u) in core.iter_mut().zip(upd.iter()) {
                *cv += u;
            }
        }

        // Mean-pool core + g_proj -> actor_norm -> ReLU^2 residual -> policy + value_hl.
        let mut mean_plus_g = g_proj;
        let inv_core = 1.0 / (n_core as f32);
        for t in 0..n_core {
            let row = &core[t * d..(t + 1) * d];
            for (acc, &v) in mean_plus_g.iter_mut().zip(row.iter()) {
                *acc += v * inv_core;
            }
        }
        let mut pooled = vec![0.0f32; d];
        rms_norm_rows(&mean_plus_g, &self.actor_norm, 1, d, &mut pooled);

        let mut h_a = vec![0.0f32; d];
        self.actor_fc1.forward(&pooled, 1, &mut h_a);
        for v in &mut h_a {
            let r = v.max(0.0);
            *v = r * r;
        }
        let mut h_a2 = vec![0.0f32; d];
        self.actor_fc2.forward(&h_a, 1, &mut h_a2);
        for (dst, &p) in h_a2.iter_mut().zip(pooled.iter()) {
            *dst += p;
        }

        let mut raw_logits = vec![0.0f32; c.action_dim];
        self.policy_head.forward(&h_a2, 1, &mut raw_logits);
        if c.radial_soft_cap > 0.0 {
            let cap = c.radial_soft_cap;
            for v in &mut raw_logits {
                *v = cap * (*v / cap).tanh();
            }
        }

        let any_legal = action_mask.iter().any(|&m| m > 0.5);
        let logits: Vec<f32> = if any_legal {
            raw_logits
                .iter()
                .zip(action_mask.iter())
                .map(|(&l, &m)| if m > 0.5 { l } else { MASK_FILL_NEG })
                .collect()
        } else {
            raw_logits.clone()
        };

        let mut pub_hl = vec![0.0f32; c.hl_bins];
        self.value_hl.forward(&h_a2, 1, &mut pub_hl);
        let v_pub = hl_expectation(&pub_hl, &self.hl_centers);

        let v_crit = if let (Some(crit), Some(pv)) = (&self.critic, priv_f32) {
            let mut p_proj = vec![0.0f32; d];
            crit.priv_fc.forward(pv, 1, &mut p_proj);
            for (dst, &p) in p_proj.iter_mut().zip(pooled.iter()) {
                *dst += p;
            }
            let mut c_in = vec![0.0f32; d];
            rms_norm_rows(&p_proj, &crit.critic_norm, 1, d, &mut c_in);

            let mut h_c = vec![0.0f32; d];
            crit.critic_fc1.forward(&c_in, 1, &mut h_c);
            for v in &mut h_c {
                let r = v.max(0.0);
                *v = r * r;
            }
            let mut h_c2 = vec![0.0f32; d];
            crit.critic_fc2.forward(&h_c, 1, &mut h_c2);
            for (dst, &base) in h_c2.iter_mut().zip(c_in.iter()) {
                *dst += base;
            }
            let mut crit_hl = vec![0.0f32; c.hl_bins];
            crit.critic_hl.forward(&h_c2, 1, &mut crit_hl);
            hl_expectation(&crit_hl, &self.hl_centers)
        } else {
            v_pub
        };

        Ok(ForwardOutput {
            logits,
            raw_logits,
            v_pub,
            v_crit,
        })
    }

    /// Run FP32 forward inference over a batch, parallelizing via Rayon for `bsz >= 4`.
    pub fn forward_batch(
        &self,
        obs_f32: &[f32],
        token_ids: &[i32],
        action_mask: &[f32],
        priv_f32: Option<&[f32]>,
        bsz: usize,
    ) -> Result<Vec<ForwardOutput>, InferError> {
        let c = &self.cfg;
        let od = c.obs_f32_dim();
        let td = c.num_tokens();
        let ad = c.action_dim;
        let pd = c.priv_dim;
        if obs_f32.len() != bsz * od
            || token_ids.len() != bsz * td
            || action_mask.len() != bsz * ad
            || priv_f32.is_some_and(|p| p.len() != bsz * pd)
        {
            return Err(InferError::InvalidInput(format!(
                "batch slice mismatch for bsz={bsz}"
            )));
        }
        let run_row = |i: usize| {
            self.forward_single(
                &obs_f32[i * od..(i + 1) * od],
                &token_ids[i * td..(i + 1) * td],
                &action_mask[i * ad..(i + 1) * ad],
                priv_f32.map(|p| &p[i * pd..(i + 1) * pd]),
            )
        };
        if bsz >= 4 {
            (0..bsz).into_par_iter().map(run_row).collect()
        } else {
            (0..bsz).map(run_row).collect()
        }
    }
}

/// Zero-Python [`SearchEvaluator`] backed by [`PlainCoreCtxNet`] and an [`ObserverEncoder`].
pub struct PlainCoreCtxEvaluator<'a, E> {
    pub net: &'a PlainCoreCtxNet,
    pub encoder: E,
    pub observer: u8,
    pub use_det_critic: bool,
}

impl<'a, E> PlainCoreCtxEvaluator<'a, E> {
    pub fn new(
        net: &'a PlainCoreCtxNet,
        encoder: E,
        observer: u8,
        use_det_critic: bool,
    ) -> Result<Self, InferError> {
        if observer > 1 {
            return Err(InferError::InvalidInput(format!(
                "observer must be 0 or 1, got {observer}"
            )));
        }
        if use_det_critic && !net.has_priv_critic() {
            return Err(InferError::Metadata(
                "use_det_critic=true requires a checkpoint loaded with privileged critic weights"
                    .into(),
            ));
        }
        Ok(Self {
            net,
            encoder,
            observer,
            use_det_critic,
        })
    }
}

impl<G: GameKernel, E: ObserverEncoder<G> + Sync> SearchEvaluator<G>
    for PlainCoreCtxEvaluator<'_, E>
{
    fn evaluate(&self, game: &G, state: &G::State) -> EvalOutput {
        let layout = self.encoder.layout();
        let od = layout.obs_f32_dim();
        let td = layout.num_tokens();
        let ad = layout.action_dim;
        let pd = layout.priv_dim;

        let mut obs = vec![0.0f32; od];
        let mut tok = vec![0i32; td];
        let mut mask = vec![0.0f32; ad];
        let mut priv_v = if self.use_det_critic && pd > 0 {
            vec![0.0f32; pd]
        } else {
            Vec::new()
        };

        self.encoder
            .encode_public(game, state, 0, &mut obs, &mut tok, &mut mask);
        let pv0 = if self.use_det_critic && pd > 0 {
            self.encoder.encode_privileged(game, state, 0, &mut priv_v);
            Some(priv_v.as_slice())
        } else {
            None
        };
        let out0 = self
            .net
            .forward_single(&obs, &tok, &mask, pv0)
            .expect("PlainCoreCtxEvaluator seat 0 forward failed");

        if game.num_players() == 1 {
            return EvalOutput {
                p0_logits: out0.logits,
                p1_logits: vec![0.0; ad],
                v0: if self.use_det_critic {
                    out0.v_crit
                } else {
                    out0.v_pub
                },
            };
        }

        self.encoder
            .encode_public(game, state, 1, &mut obs, &mut tok, &mut mask);
        let pv1 = if self.use_det_critic && pd > 0 {
            self.encoder.encode_privileged(game, state, 1, &mut priv_v);
            Some(priv_v.as_slice())
        } else {
            None
        };
        let out1 = self
            .net
            .forward_single(&obs, &tok, &mask, pv1)
            .expect("PlainCoreCtxEvaluator seat 1 forward failed");

        let v0 = if self.use_det_critic {
            0.5 * (out0.v_crit - out1.v_crit)
        } else if self.observer == 0 {
            out0.v_pub
        } else {
            -out1.v_pub
        };

        EvalOutput {
            p0_logits: out0.logits,
            p1_logits: out1.logits,
            v0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use retaim_liars_dice_adapter::{LiarsDiceEncoder, LiarsDiceKernel, LiarsDiceSpawner};
    use retaim_poke_adapter::{
        DEFAULT_MAX_TURNS, PokeDeterminizer, PokeEncoder, PokeKernel, PokeSpawner, RandbatsData,
    };
    use retaim_sdk_core::MatchSpawner;
    use retaim_sdk_search::{SmMctsConfig, SmSoIsmcts};
    use safetensors::tensor::{TensorView, serialize};

    use super::*;

    fn build_dummy_safetensors(
        cfg: &PlainCoreCtxConfig,
        include_critic: bool,
        corrupt_nan: bool,
        extra_key: bool,
        bad_format: bool,
    ) -> Vec<u8> {
        let d = cfg.d_model;
        let hd = d / cfg.n_heads;
        let ffn = d * cfg.ffn_mult;
        let num_tok = cfg.num_tokens().max(1);
        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, val: f32| {
            let n: usize = shape.iter().product();
            owned.push((name, shape, vec![val; n]));
        };

        add("token_emb.weight".into(), vec![cfg.vocab_size, d], 0.01);
        add("token_fc.weight".into(), vec![d, cfg.token_feat_dim], 0.01);
        add("token_fc.bias".into(), vec![d], 0.0);
        add("pos_emb".into(), vec![1, num_tok, d], 0.0);
        add("global_fc.weight".into(), vec![d, cfg.global_dim], 0.01);
        add("global_fc.bias".into(), vec![d], 0.0);
        add("embed_norm.weight".into(), vec![d], 1.0);
        for i in 0..cfg.n_layers {
            let p = format!("blocks.{i}");
            add(format!("{p}.cross_norm_q.weight"), vec![d], 1.0);
            add(format!("{p}.cross_norm_kv.weight"), vec![d], 1.0);
            add(format!("{p}.cross_q.weight"), vec![d, d], 0.01);
            add(format!("{p}.cross_kv.weight"), vec![2 * d, d], 0.01);
            add(format!("{p}.cross_o.weight"), vec![d, d], 0.01);
            if cfg.qk_norm {
                add(format!("{p}.cross_q_norm.weight"), vec![hd], 1.0);
                add(format!("{p}.cross_k_norm.weight"), vec![hd], 1.0);
            }
            if cfg.peri_ln {
                add(format!("{p}.cross_post_norm.weight"), vec![d], 0.5);
            }
            add(format!("{p}.self_norm.weight"), vec![d], 1.0);
            add(format!("{p}.qkv.weight"), vec![3 * d, d], 0.01);
            add(format!("{p}.o_proj.weight"), vec![d, d], 0.01);
            if cfg.qk_norm {
                add(format!("{p}.self_q_norm.weight"), vec![hd], 1.0);
                add(format!("{p}.self_k_norm.weight"), vec![hd], 1.0);
            }
            if cfg.peri_ln {
                add(format!("{p}.self_post_norm.weight"), vec![d], 0.5);
            }
            add(format!("{p}.ffn_norm.weight"), vec![d], 1.0);
            add(format!("{p}.relu_fc1.weight"), vec![ffn, d], 0.01);
            add(format!("{p}.relu_fc2.weight"), vec![d, ffn], 0.01);
            if cfg.peri_ln {
                add(format!("{p}.ffn_post_norm.weight"), vec![d], 0.5);
            }
        }
        add("actor_norm.weight".into(), vec![d], 1.0);
        add("actor_fc1.weight".into(), vec![d, d], 0.01);
        add("actor_fc1.bias".into(), vec![d], 0.0);
        add("actor_fc2.weight".into(), vec![d, d], 0.01);
        add("actor_fc2.bias".into(), vec![d], 0.0);
        add("policy_head.weight".into(), vec![cfg.action_dim, d], 0.01);
        add("policy_head.bias".into(), vec![cfg.action_dim], 0.0);
        add("value_hl.weight".into(), vec![cfg.hl_bins, d], 0.01);
        add("value_hl.bias".into(), vec![cfg.hl_bins], 0.0);

        if include_critic && cfg.priv_dim > 0 {
            add("priv_fc.weight".into(), vec![d, cfg.priv_dim], 0.01);
            add("priv_fc.bias".into(), vec![d], 0.0);
            add("critic_norm.weight".into(), vec![d], 1.0);
            add("critic_fc1.weight".into(), vec![d, d], 0.01);
            add("critic_fc1.bias".into(), vec![d], 0.0);
            add("critic_fc2.weight".into(), vec![d, d], 0.01);
            add("critic_fc2.bias".into(), vec![d], 0.0);
            add("critic_hl.weight".into(), vec![cfg.hl_bins, d], 0.01);
            add("critic_hl.bias".into(), vec![cfg.hl_bins], 0.0);
        }
        if extra_key {
            add("bogus.extra".into(), vec![2], 0.0);
        }
        if corrupt_nan {
            owned[0].2[0] = f32::NAN;
        }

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
        })
        .to_string();
        let meta = std::collections::HashMap::from([
            (
                "sdk_format".to_string(),
                if bad_format {
                    "bad-format"
                } else {
                    SDK_CHECKPOINT_FORMAT
                }
                .to_string(),
            ),
            ("arch".to_string(), ARCH_PLAIN_CORE_CTX.to_string()),
            (
                "include_critic".to_string(),
                if include_critic { "1" } else { "0" }.to_string(),
            ),
            ("config_json".to_string(), cfg_json),
        ]);
        serialize(views, Some(meta)).unwrap()
    }

    #[test]
    fn fail_closed_loader_rejects_invalid_checkpoints() {
        let cfg = PlainCoreCtxConfig {
            global_dim: 4,
            core_tokens: 2,
            ctx_tokens: 2,
            token_feat_dim: 4,
            vocab_size: 8,
            priv_dim: 4,
            action_dim: 3,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            ffn_mult: 2,
            hl_bins: 5,
            hl_sigma_ratio: 0.75,
            radial_soft_cap: 30.0,
            qk_norm: true,
            peri_ln: true,
        };
        let ok = build_dummy_safetensors(&cfg, true, false, false, false);
        assert!(PlainCoreCtxNet::from_safetensors_bytes(&ok, true).is_ok());

        let actor_only = build_dummy_safetensors(&cfg, false, false, false, false);
        assert!(PlainCoreCtxNet::from_safetensors_bytes(&actor_only, false).is_ok());
        assert!(PlainCoreCtxNet::from_safetensors_bytes(&actor_only, true).is_err());

        let nan_bytes = build_dummy_safetensors(&cfg, true, true, false, false);
        assert!(PlainCoreCtxNet::from_safetensors_bytes(&nan_bytes, false).is_err());

        let extra_bytes = build_dummy_safetensors(&cfg, true, false, true, false);
        assert!(PlainCoreCtxNet::from_safetensors_bytes(&extra_bytes, false).is_err());

        let bad_fmt = build_dummy_safetensors(&cfg, true, false, false, true);
        assert!(PlainCoreCtxNet::from_safetensors_bytes(&bad_fmt, false).is_err());
    }

    #[test]
    fn zero_python_sm_so_ismcts_runs_on_liars_dice() {
        let game = LiarsDiceKernel::new(3);
        let encoder = LiarsDiceEncoder::new(&game, true);
        let l = encoder.layout();
        let cfg = PlainCoreCtxConfig {
            global_dim: l.global_dim,
            core_tokens: l.core_tokens,
            ctx_tokens: l.ctx_tokens,
            token_feat_dim: l.token_feat_dim,
            vocab_size: l.vocab_size,
            priv_dim: l.priv_dim,
            action_dim: l.action_dim,
            d_model: 16,
            n_heads: 2,
            n_layers: 2,
            ffn_mult: 2,
            hl_bins: 7,
            hl_sigma_ratio: 0.75,
            radial_soft_cap: 30.0,
            qk_norm: true,
            peri_ln: true,
        };
        let bytes = build_dummy_safetensors(&cfg, true, false, false, false);
        let net = PlainCoreCtxNet::from_safetensors_bytes(&bytes, true).unwrap();
        let eval = PlainCoreCtxEvaluator::new(&net, encoder, 0, true).unwrap();
        let state = LiarsDiceSpawner.spawn(&game, 7, 0, 0);
        let cfg_mcts = SmMctsConfig::default();
        let mut rng = 123u64;
        let (act, probs, _v) = SmSoIsmcts::search(
            &game,
            &retaim_liars_dice_adapter::LiarsDiceDeterminizer,
            &eval,
            &state,
            0,
            None,
            2,
            8,
            &cfg_mcts,
            &mut rng,
        );
        assert!(act < l.action_dim);
        assert_eq!(probs.len(), l.action_dim);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "visit probs sum={sum}");
    }

    #[test]
    fn real_slice3b_checkpoint_drives_zero_python_poke_search() {
        let ckpt = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../runs/slice3b/model.actor.safetensors");
        if !ckpt.exists() {
            return;
        }
        let net = PlainCoreCtxNet::load_safetensors(&ckpt, false).expect("load slice3b actor");
        let data = Arc::new(RandbatsData::load_default());
        let kernel = PokeKernel::new(data, DEFAULT_MAX_TURNS);
        let state = PokeSpawner.spawn(&kernel, 42, 0, 0);
        let eval = PlainCoreCtxEvaluator::new(&net, PokeEncoder::new(), 0, false).unwrap();
        let mut rng = 99u64;
        let cfg_mcts = SmMctsConfig::default();
        let (act, probs, _v) = SmSoIsmcts::search(
            &kernel,
            &PokeDeterminizer,
            &eval,
            &state,
            0,
            None,
            2,
            4,
            &cfg_mcts,
            &mut rng,
        );
        let mut mask = vec![0.0f32; kernel.action_space_size()];
        kernel.legal_mask_into(&state, 0, &mut mask);
        assert!(mask[act] > 0.5, "chosen action {act} must be legal");
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn python_golden_parity_from_env() {
        let Ok(spec_path) = std::env::var("RETAIM_SDK_GOLDEN_JSON") else {
            return;
        };
        #[derive(Deserialize)]
        struct GoldenFile {
            checkpoint: String,
            require_critic: bool,
            tol: f32,
            obs_f32: Vec<f32>,
            token_ids: Vec<i32>,
            action_mask: Vec<f32>,
            priv_f32: Option<Vec<f32>>,
            logits: Vec<f32>,
            v_pub: Vec<f32>,
            v_crit: Vec<f32>,
        }
        let raw = fs::read_to_string(&spec_path).expect("read golden json");
        let g: GoldenFile = serde_json::from_str(&raw).expect("parse golden json");
        let net = PlainCoreCtxNet::load_safetensors(&g.checkpoint, g.require_critic)
            .expect("load golden checkpoint");
        let bsz = g.v_pub.len();
        let outs = net
            .forward_batch(
                &g.obs_f32,
                &g.token_ids,
                &g.action_mask,
                g.priv_f32.as_deref(),
                bsz,
            )
            .expect("forward_batch");
        let ad = net.config().action_dim;
        let mut max_l = 0.0f32;
        let mut max_vp = 0.0f32;
        let mut max_vc = 0.0f32;
        for (i, o) in outs.iter().enumerate() {
            let ref_row = &g.logits[i * ad..(i + 1) * ad];
            let mut best_rust = 0usize;
            let mut best_ref = 0usize;
            for j in 0..ad {
                let dl = (o.logits[j] - ref_row[j]).abs();
                if dl > max_l {
                    max_l = dl;
                }
                if o.logits[j] > o.logits[best_rust] {
                    best_rust = j;
                }
                if ref_row[j] > ref_row[best_ref] {
                    best_ref = j;
                }
            }
            assert_eq!(best_rust, best_ref, "argmax mismatch at row {i}");
            max_vp = max_vp.max((o.v_pub - g.v_pub[i]).abs());
            max_vc = max_vc.max((o.v_crit - g.v_crit[i]).abs());
        }
        eprintln!(
            "[golden-parity] ckpt={} B={bsz} max_logits={max_l:.2e} max_vpub={max_vp:.2e} max_vcrit={max_vc:.2e} tol={:.1e}",
            g.checkpoint, g.tol
        );
        assert!(max_l <= g.tol, "logits diff {max_l} > tol {}", g.tol);
        assert!(max_vp <= g.tol, "v_pub diff {max_vp} > tol {}", g.tol);
        assert!(max_vc <= g.tol, "v_crit diff {max_vc} > tol {}", g.tol);
    }
}
