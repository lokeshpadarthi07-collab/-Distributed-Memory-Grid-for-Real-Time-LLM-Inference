"""
Unit tests for MemoryGridTelemetryCollector and live diagnostic health probes (`telemetry.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from dmg.model_loader.config import LLMModelConfig
from dmg.model_loader.loader import LLMWeightLoader
from dmg.model_loader.telemetry import MemoryGridTelemetryCollector


def test_telemetry_collector_metrics(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]]
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint

    with LLMWeightLoader(ckpt_dir, cache_capacity_tensors=10) as loader:
        collector = MemoryGridTelemetryCollector(loader, node_id="worker-node-test")

        # Initial metrics
        metrics = collector.collect_node_metrics()
        assert metrics.node_id == "worker-node-test"
        assert metrics.is_healthy
        assert metrics.open_mapped_files == 1
        assert metrics.mapped_virtual_bytes > 0
        assert metrics.total_tensors_indexed == len(weights)

        # Trigger tensor loads to check cache telemetry
        _ = loader.load_tensor("model.embed_tokens.weight")
        _ = loader.load_tensor("model.embed_tokens.weight")

        updated_metrics = collector.collect_node_metrics()
        assert updated_metrics.cache_hits == 1
        assert updated_metrics.cache_misses == 1
        assert updated_metrics.cache_hit_ratio == 0.5

        # Check export payload format
        payload = collector.export_health_check_payload()
        assert payload["status"] == "UP"
        assert payload["model"] == config.model_name_or_path
        assert "metrics" in payload
