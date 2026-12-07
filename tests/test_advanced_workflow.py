"""
Comprehensive Unit & Integration Tests for Week 3 & Week 4 Deliverables:
- CorruptedWeightHandler & quarantine healing (`corruption_handler.py`)
- ModelLoadingProfiler & latency benchmarks (`benchmarks.py`)
- DistributedWorkflowCoordinator & Attention/FFN compatibility (`workflow.py`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from dmg.core.interfaces import WorkerShardTarget
from dmg.model_loader.benchmarks import ModelLoadingProfiler
from dmg.model_loader.config import LLMModelConfig
from dmg.model_loader.corruption_handler import CorruptedWeightHandler, FailureSeverity
from dmg.model_loader.loader import LLMWeightLoader
from dmg.model_loader.mmap_loader import MemoryMappedWeightStore
from dmg.model_loader.workflow import DistributedWorkflowCoordinator


def test_corrupted_weight_detection_and_quarantine(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint

    with MemoryMappedWeightStore(ckpt_dir) as store:
        handler = CorruptedWeightHandler(store)

        # 1. Clean scan
        clean_faults = handler.scan_for_corruptions()
        assert len(clean_faults) == 0

        # 2. Simulate checksum mismatch
        bad_checksums = {"model.embed_tokens.weight": "invalid_hash_0000"}
        faults = handler.scan_for_corruptions(expected_checksums=bad_checksums)
        assert len(faults) == 1
        assert faults[0].severity == FailureSeverity.FATAL

        # 3. Quarantine report
        report = handler.quarantine_and_heal(faults)
        assert report.total_faults == 1
        assert "model.embed_tokens.weight" in report.unresolved_tensors


def test_loading_profiler_and_latency_benchmarks(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint

    with LLMWeightLoader(ckpt_dir) as loader:
        profiler = ModelLoadingProfiler(loader)
        report = profiler.run_full_benchmark()

        assert report.total_tensors == len(weights)
        assert report.total_model_mb > 0
        assert report.total_cold_load_time_ms > 0
        assert report.effective_bandwidth_gb_per_sec > 0
        assert len(report.layer_load_latencies_ms) == config.num_hidden_layers


def test_distributed_workflow_and_layer_compatibility(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint

    workers = [
        WorkerShardTarget(node_id=f"worker-{r}", rank=r, world_size=2)
        for r in range(2)
    ]

    with LLMWeightLoader(ckpt_dir) as loader:
        coordinator = DistributedWorkflowCoordinator(loader)

        # Test single layer compatibility check
        report = coordinator.verify_layer_compatibility(layer_idx=0, rank=0, world_size=2)
        assert report.is_compatible
        assert report.attention_heads_valid
        assert report.ffn_dimensions_valid

        # Test full cluster workflow
        cluster_summary = coordinator.execute_cluster_workflow(workers)
        assert cluster_summary["status"] == "READY"
        assert cluster_summary["all_compatible"]
        assert cluster_summary["packages_prepared"] == 2
