"""
Unit tests for ClusterPreflightRunner and CLI readiness diagnostics (`cli.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from dmg.model_loader.cli import ClusterPreflightRunner
from dmg.model_loader.config import LLMModelConfig


def test_cluster_preflight_runner_success(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint

    runner = ClusterPreflightRunner(ckpt_dir)
    report = runner.run_preflight(world_size=2)

    assert report.is_ready
    assert report.config_valid
    assert report.corruption_free
    assert report.all_layers_compatible
    assert report.benchmark_throughput_gbps > 0.0
    assert len(report.issues_detected) == 0


def test_cluster_preflight_runner_bad_world_size(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint

    runner = ClusterPreflightRunner(ckpt_dir)
    # Tiny model has num_key_value_heads=4; world_size=3 is indivisible
    report = runner.run_preflight(world_size=3)

    assert not report.is_ready
    assert not report.config_valid
    assert len(report.issues_detected) > 0
