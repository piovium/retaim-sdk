# Retaim SDK

Clean-room **MIT-licensed** Bitter-Lesson RL, SO-ISMCTS, and cross-game AI SDK by **Piovium Labs**.

## Design Principles

- **Zero game-specific logic in core crates**: All domain knowledge lives behind explicit `GameKernel`, `ObserverEncoder`, `MatchSpawner`, and `Determinizer` traits.
- **Native multi-actor turn semantics**: Supports `Alternating`, `Simultaneous`, and `SinglePlayer` turn modes cleanly without fake half-step buffering or Stackelberg tree leakage.
- **Zero-allocation hot paths**: Pre-allocated reusable buffers for legal masks, encoded observations, and Rayon-parallel `BatchEnv` rollouts.
- **Exact RL target math**: CDF HL-Gauss 31-bin distributional targets, symmetric zero-sum R-NaD KL reward shaping, and semi-MDP `acted_mask` carry-through for asymmetric forced waits.
- **Strict clean-room provenance**: Written fresh under MIT; zero copyleft (AGPL/GPL) source code included.

## Workspace Layout

- `crates/retaim-sdk-core`: `GameKernel`, `ObsLayout`, `ObserverEncoder`, `MatchSpawner`, `Determinizer`, `BatchEnv`, `rl_targets`, and `assert_blind_invariance`.
- `crates/retaim-sdk-search`: Game-agnostic Hybrid Prior-Anchored Exp3-IX / PUCT `SM-SO-ISMCTS` search with stochastic outcome-keyed trees and wave-batchable `begin_sim` / `finish_eval` execution.
- `crates/retaim-sdk-py`: Clean-room MIT PyO3 (`abi3-py311`) bridge exposing zero-copy pointer-based `PyPokeBatchEnv`, paired-mirror `PyPokeVsBaselineEnv`, wave-batched `PyPokeSmSearchEvalEnv`, simultaneous R-NaD GAE targets, and HL-Gauss bin targets (excluded from pure-Rust workspace).
- `python/retaim_sdk_train`: Minimal clean-room MIT PyTorch trainer & Slice 3 benchmark harness (`PlainCoreCtxNet`, `SlicedSOAP`, `SlicedMuon`, `DeferredMcBuffer`, `PfspPool`, `HealthGateState`, `SpotPreemptionWatcher`, `RetaimTrainer`, `eval_slice3`).
- `examples/poke-engine`: Clean-room MIT adapter over `pmariglia/poke-engine` (`gen9randombattle`, simultaneous-move imperfect-info benchmark, kernel/data/encoder/determinizer/baselines + Gate 1–4 harness).

## Quick Verification

```bash
# Pure-Rust core & poke-engine adapter
cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace

# PyO3 bridge & Python trainer
cargo fmt --manifest-path crates/retaim-sdk-py/Cargo.toml --check
cargo clippy --manifest-path crates/retaim-sdk-py/Cargo.toml --lib -- -D warnings
uv sync
uv run ruff check python
uv run pytest -v python/tests
```

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) (DCO `Signed-off-by` + MIT licensing required).

## License

MIT — Copyright (c) 2026 Piovium Labs.
