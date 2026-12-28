// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Clean-room MIT core primitives for multi-actor imperfect-information RL and search.

pub mod batch_env;
pub mod blind_test;
pub mod rl_targets;
pub mod rng;
pub mod traits;

pub use batch_env::{BatchEnv, StepBuffers};
pub use blind_test::assert_blind_invariance;
pub use rl_targets::{
    HL_NUM_BINS, SimTargetInputs, SimTargetOutputs, compute_alternating_gae_z_targets,
    compute_simultaneous_gae_z_targets, hl_gauss_targets_into,
};
pub use rng::SplitMix64;
pub use traits::{
    Determinizer, GameKernel, MatchSpawner, ObsLayout, ObserverEncoder, StepInfo, TurnMode,
};
