# Changelog

All notable changes to `retaim-sdk` are documented in this file.

## Unreleased

### Added
- **Example `examples/sts-lightspeed` (`TurnMode::SinglePlayer`)**: Minimal vendored MIT C++17 FFI adapter over `gamerpuppy/sts_lightspeed` (*Slay the Spire*, pinned commit `7476a81954020087da31d41d16fddf475746ec2d`, race-free `BattleContext::sum` patch, no `nlohmann/json`). Implements strictly order-invariant public pile multiset encoding, top-8 privileged draw-pile critic features, canonicalized Fisher-Yates determinization preserving exact multisets and current-turn intents, 100-state zero-leak `assert_blind_invariance`, 8-env dense-reward `BatchEnv` rollout, zero-Python `PlainCoreCtxEvaluator` smoke, and `SmSoIsmcts(4w×16s)` (`+0.886` vs random `+0.479`, `Δ=+0.407` across 24 Act-1 combats).

## v0.1.0 — 2026-12-29

Initial MIT open-source release of Retaim SDK.

### Added
- **Core (`retaim-sdk-core`)**: Generic `GameKernel`, `MatchSpawner`, `ObserverEncoder`, `Determinizer`, `BatchEnv` (parallel Rayon stepping even when `priv_dim == 0`), `assert_blind_invariance`, `compute_simultaneous_gae_z_targets` (R-NaD + semi-MDP carry-through), `compute_alternating_gae_z_targets` (alternating 2P and discounted 1P), and CDF `hl_gauss_targets_into`.
- **Search (`retaim-sdk-search`)**: Game-agnostic wave-batched `SmSoIsmcts` / `SmWorldSearch` with Hybrid Prior-Anchored Exp3-IX at simultaneous nodes, PUCT at alternating/single-player nodes, stochastic outcome-keyed edges, stack-allocated logits fast path, and `gamma`-discounted 1P backups.
- **Pure-Rust Inference (`retaim-sdk-infer`)**: Zero-Python, zero-Burn FP32 `PlainCoreCtxNet` (`safetensors` + `matrixmultiply` + `rayon`) with fail-closed `retaim-sdk-v1` metadata/shape/finiteness validation and `PlainCoreCtxEvaluator` implementing `SearchEvaluator<G>`. Verified parity against PyTorch: `<= 3.4e-8` (synthetic) and `1.10e-5` logits / `1.06e-6` value (real 6-layer `d=256` `poke-engine` checkpoint, `100%` argmax).
- **Examples**:
  - `examples/poke-engine` (`TurnMode::Simultaneous`): Gen 9 Random Battle adapter with strictly unambiguous public `SideEvidence` item/ability trigger tracking (`Air Balloon` entry, `ChangeItem`, switch-in-window ability triggers, `FormeChange`, `Magnet Pull`), joint Bayesian `RoleSpec` determinizer with priority-ordered relaxation, `PokeEncoder::legacy_no_opp_ability()` compatibility toggle, and 200-view zero-leak `assert_blind_invariance` stress test.
  - `examples/liars-dice` (`TurnMode::Alternating`): 1-die Liar's Dice adapter with exact sequence-form `exact_nash_conv` verifier and 500-state blind-invariance test.
- **PyTorch Trainer (`python/retaim_sdk_train/`)**: `PlainCoreCtxNet` (`Peri-LN`, QK-Norm, `ReLU²`, HL-Gauss, IAAC critic), `SlicedSOAP` / `SlicedMuon`, PFSP pool, `DeferredMcBuffer` (1P dense-reward bypass), GPU-staged PPG, bucket-padded `torch.compile` helper, `HealthGate`, and `eval_slice3` (`--compile`, `--legacy-no-opp-ability`, lazy `__init__` exports).
- **PyO3 Bridge (`crates/retaim-sdk-py`)**: GIL-free pointer-based `PyPokeBatchEnv`, `PyLiarsDiceBatchEnv`, `PyPokeVsBaselineEnv`, `PyPokeSmSearchEvalEnv`, `liars_dice_exact_nash_conv`, and GAE/HL-Gauss kernels.
- **Docs**: `docs/ARCHITECTURE.md` and updated `README.md`.
