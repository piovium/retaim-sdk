# Retaim SDK Architecture

Retaim SDK is a clean-room, MIT-licensed Rust + Python framework for imperfect-information multi-agent and single-player decision-making games. It separates game rules, Bayesian determinization, search, neural training, and pure-Rust inference behind minimal, zero-leak traits.

## Workspace Crates

| Crate | Purpose | Key Types / Functions |
| --- | --- | --- |
| `crates/retaim-sdk-core` | Zero-dependency core traits, vectorized Rayon environment, blind-invariance property harness, and RL target kernels | `GameKernel`, `TurnMode` (`Simultaneous`, `Alternating`, `SinglePlayer`), `MatchSpawner`, `ObserverEncoder`, `Determinizer`, `BatchEnv`, `assert_blind_invariance`, `compute_simultaneous_gae_z_targets`, `compute_alternating_gae_z_targets`, `hl_gauss_targets_into` |
| `crates/retaim-sdk-search` | Game-agnostic wave-batched search engine | `SmSoIsmcts`, `SmWorldSearch`, `SmMctsConfig`, `SearchEvaluator` (Hybrid Prior-Anchored Exp3-IX for simultaneous nodes, PUCT for alternating/single-player nodes, outcome-keyed stochastic edges, 1P `gamma` backup) |
| `crates/retaim-sdk-infer` | Zero-Python, zero-Burn pure-Rust FP32 inference and search evaluator (`safetensors` + `matrixmultiply` + `rayon`) | `PlainCoreCtxNet`, `PlainCoreCtxConfig`, `PlainCoreCtxEvaluator`, `InferError` |
| `crates/retaim-sdk-py` | Excluded PyO3 (`abi3-py311`) bridge exposing GIL-free pointer-based vectorized envs and target kernels | `PyPokeBatchEnv`, `PyLiarsDiceBatchEnv`, `PyPokeVsBaselineEnv`, `PyPokeSmSearchEvalEnv`, `liars_dice_exact_nash_conv` |
| `examples/poke-engine` | Simultaneous-move `gen9randombattle` adapter (`poke-engine` 0.0.48 + MIT `pkmn/randbats` data) | `PokeKernel`, `PokeEncoder` (with `legacy_no_opp_ability()` compatibility), `PokeDeterminizer` (joint `RoleSpec` Bayesian filtering on moves, tera, ability, original item), `SideEvidence` |
| `examples/liars-dice` | Alternating-turn 1-die Liar's Dice adapter with exact sequence-form NashConv | `LiarsDiceKernel`, `LiarsDiceEncoder`, `LiarsDiceDeterminizer`, `exact_nash_conv` |
| `examples/sts-lightspeed` | Single-player stochastic POMDP adapter over vendored MIT `gamerpuppy/sts_lightspeed` (*Slay the Spire* C++17 FFI, race-patched) | `StsKernel`, `StsEncoder` (order-invariant pile multisets + top-8 privileged draw pile), `StsDeterminizer`, `StsHeuristicEvaluator` |

## Information-Set Soundness & Zero-Leak Contract

Every adapter (`ObserverEncoder` + `Determinizer`) is verified by `assert_blind_invariance`:

1. Perturbing all hidden opponent state (unrevealed bench, hidden move slots, roles, items, EVs/IVs, durations) leaves `obs_f32`, `token_ids`, and `action_mask` **bit-identical**.
2. `public_infoset_hash` depends strictly on public game state and `SideEvidence`.
3. Every determinized particle preserves public state and `SideEvidence` constraints while replacing hidden details strictly via Bayesian sampling (`sample_pokemon_with_evidence` with priority-ordered relaxation).
4. In `poke-engine`, `SideEvidence` tracks only strictly unambiguous, instruction-triggered revelations (`ChangeItem`, Air Balloon entry, switch-in-window `Intimidate`/Weather/Terrain setters/`Download`/`Intrepid Sword`/`Dauntless Shield`/`Embody Aspect`/`Protosynthesis`/`Quark Drive`/`Slow Start`/`Trace`, switch-out `Regenerator`/`Natural Cure`, `FormeChange` abilities, and `Magnet Pull`). Ambiguous passive item heuristics (`Leftovers`/`Black Sludge`/`Flame Orb`/`Toxic Orb`/`Life Orb`/`Rocky Helmet`) are intentionally omitted until `poke-engine` provides instruction source tags.

## Training vs Serving Architecture

- **Training (`python/retaim_sdk_train/`)**: PyTorch `PlainCoreCtxNet` (`Core-K` / `Ctx-M` Transformer with `RMSNorm`, optional QK-Norm, `Peri-LN`, `ReLU²` FFN, elementwise logit soft-cap, public HL-Gauss value head, and training-only privileged IAAC critic head). Supports `SlicedSOAP` / `SlicedMuon`, PFSP pools, `DeferredMcBuffer` (bypassed automatically for dense-reward 1P environments), GPU-staged PPG, and `HealthGate` (including `trunk_rms` monitoring).
- **Export (`retaim-sdk-v1`)**: Atomic FP32 `.safetensors` with fail-closed `__metadata__` (`sdk_format`, `arch`, `include_critic`, `radial_soft_cap`, `config_json`).
- **Serving (`crates/retaim-sdk-infer`)**: Pure-Rust FP32 inference verified against PyTorch (`<= 3.4e-8` on synthetic configs, `1.10e-5` logits / `1.06e-6` value on real 6-layer `d=256` `poke-engine` weights, `100%` argmax match), directly implementing `SearchEvaluator<G>` for standalone zero-Python `SmSoIsmcts`.
