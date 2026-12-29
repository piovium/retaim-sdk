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
- `crates/retaim-sdk-search`: Game-agnostic Hybrid Prior-Anchored Exp3-IX / PUCT `SM-SO-ISMCTS` search with stochastic outcome-keyed trees, 1P `gamma`-discounted backup, and wave-batchable `begin_sim` / `finish_eval` execution.
- `crates/retaim-sdk-infer`: Zero-Python, zero-Burn pure-Rust FP32 `PlainCoreCtxNet` (`safetensors` + `matrixmultiply` + `rayon`) with fail-closed `retaim-sdk-v1` validation and `PlainCoreCtxEvaluator` (`SearchEvaluator<G>`).
- `crates/retaim-sdk-py`: Clean-room MIT PyO3 (`abi3-py311`) bridge exposing zero-copy pointer-based `PyPokeBatchEnv`, `PyLiarsDiceBatchEnv`, paired-mirror `PyPokeVsBaselineEnv`, wave-batched `PyPokeSmSearchEvalEnv`, `liars_dice_exact_nash_conv`, simultaneous/alternating GAE targets, and HL-Gauss bin targets (excluded from pure-Rust workspace).
- `python/retaim_sdk_train`: Minimal clean-room MIT PyTorch trainer & Slice 3 benchmark harness (`PlainCoreCtxNet`, `SlicedSOAP`, `SlicedMuon`, `DeferredMcBuffer`, `PfspPool`, `HealthGateState`, `SpotPreemptionWatcher`, `RetaimTrainer`, `eval_slice3` with `--compile` and `--legacy-no-opp-ability`).
- `examples/poke-engine`: Clean-room MIT adapter over `pmariglia/poke-engine` (`gen9randombattle`, simultaneous-move imperfect-info benchmark, instruction-triggered `SideEvidence` item/ability tracking, joint Bayesian `RoleSpec` determinizer, `PokeEncoder::legacy_no_opp_ability()`, baselines + Gate 1–4 harness).
- `examples/liars-dice`: Alternating-turn 1-die Liar's Dice adapter with exact sequence-form `exact_nash_conv` verifier and zero-leak `assert_blind_invariance` tests.
- `examples/sts-lightspeed`: Single-player stochastic POMDP adapter over vendored MIT `gamerpuppy/sts_lightspeed` (*Slay the Spire*, C++17 FFI, `cc` build), with canonical order-invariant draw-pile multiset encoding, top-8 privileged critic features, draw-pile-order/RNG determinization, 100-state zero-leak `assert_blind_invariance`, `BatchEnv` dense-reward rollout, `PlainCoreCtxEvaluator` smoke, and `SmSoIsmcts(4w×16s)` (`+0.886` vs random `+0.479`, `Δ=+0.407` across 24 Act-1 combats).

See [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) and [CHANGELOG.md](./CHANGELOG.md).

## Supported Turn Modes

| `TurnMode` | Example / Support | Search Selection | RL Targets / Value |
| --- | --- | --- | --- |
| `Simultaneous` | `examples/poke-engine` (`gen9randombattle`) | Hybrid Prior-Anchored Exp3-IX | R-NaD KL shaping + semi-MDP `acted_mask` + HL-Gauss |
| `Alternating` | `examples/liars-dice` (1-die, exact `NashConv`) | PUCT | `compute_alternating_gae_z_targets` + HL-Gauss |
| `SinglePlayer` | `examples/sts-lightspeed` (`sts_lightspeed` C++17 FFI) | PUCT (`gamma`-discounted) | Dense-reward bypass of `DeferredMcBuffer` + `compute_alternating_gae_z_targets` |

## Pure-Rust Zero-Python Inference (`retaim-sdk-infer`)

`PlainCoreCtxNet::load_safetensors(path, require_critic)` loads `retaim-sdk-v1` FP32 checkpoints directly in Rust with fail-closed metadata, key-set, shape, dtype, and finiteness checks — zero Python or Burn dependencies.

| Checkpoint | Config | `B` | Max `logits` diff | Max `v_pub` diff | Max `v_crit` diff | Argmax |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic `syn_0` | `peri_ln=True, qk_norm=True, critic=True, ctx=4` | 5 | `3.35e-8` | `4.30e-8` | `3.25e-8` | `100%` |
| Synthetic `syn_1` | `peri_ln=False, qk_norm=False, critic=True, ctx=4` | 5 | `1.49e-8` | `1.80e-8` | `3.77e-8` | `100%` |
| Synthetic `syn_2` | `peri_ln=True, qk_norm=False, critic=False, ctx=0` | 5 | `1.49e-8` | `2.42e-8` | `2.42e-8` | `100%` |
| Real `poke-engine` `u001600` actor | `d=256, h=8, L=6, peri_ln=True, qk_norm=True` | 16 | `1.10e-5` | `1.06e-6` | `1.06e-6` | `100%` |

## Verified `poke-engine` (`gen9randombattle`) Benchmarks (Slices 1–3)

Model: `PlainCoreCtxNet` (`d_model=256, n_heads=8, n_layers=6, ffn_mult=2, Peri-LN`, `5.61M` params, `88.8%` `SlicedSOAP` coverage, `Core-22 / Ctx-48`, `global_dim=64, token_feat_dim=48, priv_dim=96, obs_f32_dim=3424`). Trained from scratch via simultaneous-move self-play + PFSP (`512×64`, `1,600` updates = `52.4M` env steps, `ppg_every=4`, `rnad_eta: 0.025 → 0.008`, `ent_coef: 0.015 → 0.004`, per-slot latched PBRS `shaping_scale: 0.15 → 0.0` over the first 20%, WSD cooldown starting at `u1280`) on 1× `NVIDIA RTX PRO 6000 Blackwell` (`u001600/model.ema.safetensors`, final `trunk_rms=1.516` = `1.09×` baseline, `sp_s0_wr=0.4967`).

**Training trajectory vs `blind_eval_1ply(4)` (256g paired-mirror, zero search):**
`u100` (old un-warmed EMA): `5.7% (-488.6 Elo)` → `u200`: `raw 24.2% (-198.2)` → `u400`: `raw 43.2% (-47.8) / ema 40.0% (-70.2)` → `u500`: `raw 50.6% (+4.1) / ema 54.9% (+34.0)` → `u900`: `raw 67.6% (+127.6) / ema 62.5% (+88.7)` → `u1300`: `ema 69.7% (+144.9)` → `u1600`: `raw 76.2% (+201.9) / ema 73.2% (+174.9)` (`512g` holdout `seed=7777`: `raw 70.2% (+149.0) / ema 69.9% (+146.5)`).

**Paired-mirror 3-tier evaluation (`u001600/model.ema.safetensors`, `SM-SO-ISMCTS` Hybrid Prior-Anchored Exp3-IX / PUCT):**

| Tier | Opponent | Agent | Games | W-L-D | Score | Elo (95% CI) | p-value | Seat 0 / Seat 1 |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | --- |
| 1 | `random` | `raw_nn` | 512 | 509-0-3 | 99.71% | +1012.8 (+881.1, +1600.0) | 0.0 | 99.6% / 99.8% |
| 1 | `random` | `search 8w×64s (v_pub)` | 512 | 510-0-2 | 99.80% | +1083.4 (+932.0, +1600.0) | 0.0 | 99.8% / 99.8% |
| 1 | `raw_nn` | `search 8w×64s (v_pub)` | 512 | 271-234-7 | 53.61% | +25.2 (+0.6, +49.9) | 0.0445 | 53.7% / 53.5% |
| 2 | `blind_eval_1ply(4)` | `raw_nn` | 512 | 349-159-4 | 68.55% | +135.4 (+104.6, +168.4) | 3.0e-20 | 73.0% / 64.1% |
| 2 | `blind_eval_1ply(4)` | `search 8w×64s (v_pub)` | 512 | 374-134-4 | 73.44% | **+176.7** (+146.2, +209.8) | 2.9e-38 | 77.0% / 69.9% |
| 2 | `blind_eval_1ply(4)` | `search 8w×64s (det-critic)` | 256 | 180-73-3 | 70.90% | +154.7 (+113.5, +200.4) | 1.3e-15 | 74.2% / 67.6% |
| 2 | `blind_mcts(4×1000)` | `raw_nn` | 512 | 269-238-5 | 53.03% | +21.1 (-8.7, +51.1) | 0.165 | 51.8% / 54.3% |
| 2 | `blind_mcts(4×1000)` | `search 8w×64s (v_pub)` | 512 | 287-220-5 | 56.54% | +45.7 (+16.7, +75.4) | 0.00198 | 57.2% / 55.9% |
| 2 | `blind_mcts(4×1000)` | `search 8w×64s (det-critic)` | 256 | 146-109-1 | 57.23% | +50.6 (+9.0, +93.6) | 0.0170 | 53.5% / 60.9% |
| 2 | `blind_mcts(4×1000)` | `search 16w×128s (det-critic)` | 256 | 157-99-0 | 61.33% | **+80.1** (+35.3, +127.7) | 0.000394 | 60.9% / 61.7% |
| 3 | `oracle_expectiminimax_d2` | `raw_nn` | 512 | 195-298-19 | 39.94% | -70.9 (-101.9, -40.9) | 2.7e-6 | 38.1% / 41.8% |
| 3 | `oracle_expectiminimax_d2` | `search 8w×64s (v_pub)` | 512 | 206-286-20 | 42.19% | -54.7 (-84.8, -25.5) | 0.000227 | 40.4% / 43.9% |
| 3 | `oracle_mcts(1000)` | `raw_nn` | 512 | 257-247-8 | 50.98% | +6.8 (-21.2, +34.8) | 0.634 | 51.0% / 51.0% |
| 3 | `oracle_mcts(1000)` | `search 8w×64s (v_pub)` | 512 | 265-243-4 | 52.15% | +14.9 (-14.1, +44.2) | 0.313 | 50.2% / 54.1% |

Notes:
- **Search scaling**: against `blind_mcts(4×1000)` on the exact same `5.61M`-param checkpoint, test-time compute scales cleanly: `0 sims` (`+21.1`) → `8w×64s = 512 sims` (`+45.7` `v_pub` / `+50.6` `det-critic`) → `16w×128s = 2,048 sims` (`+80.1 Elo`, `p=0.000394`, `+29.5 Elo` per `4×` sims).
- **Honest ceiling & gate note**: `parse_baseline("oracle_mcts")` passes `iters_total = 1000` (not `4000`). Against `blind_eval_1ply(4)`, `SM-SO-ISMCTS` easily clears `+100 Elo` (`+176.7`, `p=2.9e-38`). Against `blind_mcts(4×1000)`, it wins statistically at `p=0.00198` (`8w×64s`, `+45.7 Elo`) and `p=0.000394` (`16w×128s`, `+80.1 Elo`), remaining short of the `+100 Elo` stretch target at `5.61M` params / `52.4M` env steps — scaling to `d=384 / 200M+ steps / 32w×256s` is left as a larger-compute experiment.
- **Seat symmetry note**: `raw_nn`/`search` vs `blind_eval_1ply(4)` showed a ~7–9 pp `seat_0 > seat_1` split (attributed to tie-breaking/RNG order in `poke-engine` baseline), while `vs random`, `vs raw_nn`, `vs blind_mcts (16w×128s)`, and `vs oracle_mcts(1000)` remained balanced within ~1–4 pp.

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
