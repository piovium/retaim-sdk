# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: MIT

"""Clean-room MIT simultaneous-move RL trainer package for Retaim SDK."""

from .deferred_mc import DeferredMcBuffer
from .health_gate import HealthGateConfig, HealthGateState, preflight_ratio_probe
from .net import PlainCoreCtxConfig, PlainCoreCtxNet, export_safetensors, load_safetensors
from .pfsp import PfspEntry, PfspPool, SimultaneousRolloutSplit
from .sliced_muon import (
    SlicedMuon,
    build_sliced_muon_param_groups,
    build_sliced_soap_param_groups,
    classify_param_for_muon,
    sliced_muon_coverage,
)
from .sliced_soap import SlicedSOAP
from .spot_ops import (
    AsyncGenerationCheckpointer,
    SpotPreemptionWatcher,
    load_optimizer_safetensors,
    save_optimizer_safetensors,
    write_json_atomic,
)
from .targets import (
    compute_alternating_gae_z_targets,
    compute_simultaneous_gae_z_targets,
    compute_simultaneous_gae_z_targets_py,
    hl_gauss_targets,
    hl_gauss_targets_py,
)
from .trainer import RetaimTrainer, TrainConfig, evaluate_vs_baseline, preset_config

__all__ = [
    "AsyncGenerationCheckpointer",
    "DeferredMcBuffer",
    "HealthGateConfig",
    "HealthGateState",
    "PfspEntry",
    "PfspPool",
    "PlainCoreCtxConfig",
    "PlainCoreCtxNet",
    "RetaimTrainer",
    "SimultaneousRolloutSplit",
    "SlicedMuon",
    "SlicedSOAP",
    "SpotPreemptionWatcher",
    "TrainConfig",
    "build_sliced_muon_param_groups",
    "build_sliced_soap_param_groups",
    "classify_param_for_muon",
    "compute_alternating_gae_z_targets",
    "compute_simultaneous_gae_z_targets",
    "compute_simultaneous_gae_z_targets_py",
    "evaluate_raw_nn_vs_baseline",
    "evaluate_search_vs_baseline",
    "evaluate_vs_baseline",
    "export_safetensors",
    "hl_gauss_targets",
    "hl_gauss_targets_py",
    "load_optimizer_safetensors",
    "load_safetensors",
    "preflight_ratio_probe",
    "preset_config",
    "save_optimizer_safetensors",
    "sliced_muon_coverage",
    "write_json_atomic",
]


def __getattr__(name: str):
    if name in ("evaluate_raw_nn_vs_baseline", "evaluate_search_vs_baseline"):
        from . import eval_slice3

        return getattr(eval_slice3, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
