"""
Model Loading Configuration Compatibility Matrix, Failure Recovery, and Benchmark Runner CLI.

Provides command-line diagnostics and automated cluster verification for Week 3 & Week 4 deliverables.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from dmg.core.interfaces import WorkerShardTarget
from dmg.model_loader.benchmarks import ModelLoadingProfiler
from dmg.model_loader.config import ConfigValidator, LLMModelConfig
from dmg.model_loader.corruption_handler import CorruptedWeightHandler
from dmg.model_loader.loader import LLMWeightLoader
from dmg.model_loader.mmap_loader import MemoryMappedWeightStore
from dmg.model_loader.workflow import DistributedWorkflowCoordinator


@dataclass
class ClusterReadinessCheck:
    """Pre-flight cluster readiness report."""

    model_name: str
    target_world_size: int
    is_ready: bool
    config_valid: bool
    corruption_free: bool
    all_layers_compatible: bool
    benchmark_throughput_gbps: float
    issues_detected: List[str]


class ClusterPreflightRunner:
    """Automated CLI runner to verify model compatibility across worker nodes before deployment."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()

    def run_preflight(self, world_size: int = 2) -> ClusterReadinessCheck:
        """Run complete pre-flight check across config, corruption, workflow, and benchmarks."""
        issues: List[str] = []
        config_valid = False
        corruption_free = False
        layers_compat = False
        throughput_gbps = 0.0

        try:
            config = LLMModelConfig.from_json(self.checkpoint_dir)
            ConfigValidator.validate(config, world_size=world_size)
            config_valid = True
        except Exception as e:
            issues.append(f"Configuration validation error: {e}")
            config = LLMModelConfig()

        try:
            with MemoryMappedWeightStore(self.checkpoint_dir) as store:
                handler = CorruptedWeightHandler(store)
                faults = handler.scan_for_corruptions()
                if faults:
                    issues.append(f"Detected {len(faults)} corrupted/incompatible tensor(s).")
                else:
                    corruption_free = True
        except Exception as e:
            issues.append(f"Memory-mapped scan error: {e}")

        try:
            with LLMWeightLoader(self.checkpoint_dir, config=config) as loader:
                profiler = ModelLoadingProfiler(loader)
                bench = profiler.run_full_benchmark()
                throughput_gbps = bench.effective_bandwidth_gb_per_sec

                workers = [
                    WorkerShardTarget(node_id=f"worker-{r}", rank=r, world_size=world_size)
                    for r in range(world_size)
                ]
                coordinator = DistributedWorkflowCoordinator(loader)
                res = coordinator.execute_cluster_workflow(workers)
                layers_compat = bool(res.get("all_compatible", False))
        except Exception as e:
            issues.append(f"Workflow & compatibility error: {e}")

        is_ready = config_valid and corruption_free and layers_compat
        return ClusterReadinessCheck(
            model_name=config.model_name_or_path,
            target_world_size=world_size,
            is_ready=is_ready,
            config_valid=config_valid,
            corruption_free=corruption_free,
            all_layers_compatible=layers_compat,
            benchmark_throughput_gbps=throughput_gbps,
            issues_detected=issues,
        )
