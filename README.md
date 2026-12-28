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
- `examples/poke-engine`: Clean-room MIT adapter over `pmariglia/poke-engine` (`gen9randombattle`, simultaneous-move imperfect-info benchmark, ~1.4k LoC across kernel/data/encoder/determinizer/baselines + Gate 1–4 harness).

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) (DCO `Signed-off-by` + MIT licensing required).

## License

MIT — Copyright (c) 2026 Piovium Labs.
