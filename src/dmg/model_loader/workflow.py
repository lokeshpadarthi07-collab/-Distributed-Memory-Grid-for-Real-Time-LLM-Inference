"""
Distributed Weight Loading Workflow and Attention / FFN Compatibility Engine.

Integrates model loading with Member 3 (Attention Parallelism) and Member 4 (FFN Parallelism)
with strict runtime shape, dimension, and device compatibility verifications.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dmg.core.exceptions import ShapeMismatchError, ShardDistributionError
from dmg.core.interfaces import WorkerShardTarget
from dmg.model_loader.config import ConfigValidator, LLMModelConfig
from dmg.model_loader.loader import LLMWeightLoader
from dmg.model_loader.sharding import PartitionStrategy, WeightDistributor


@dataclass(frozen=True)
class LayerCompatibilityReport:
    """Verifies that partitioned attention and FFN weights conform to distributed compute schemas."""

    layer_idx: int
    rank: int
    world_size: int
    is_compatible: bool
    attention_heads_valid: bool
    ffn_dimensions_valid: bool
    validation_errors: List[str] = field(default_factory=list)


class DistributedWorkflowCoordinator:
    """
    Manages end-to-end distributed weight distribution workflows across worker nodes
    and verifies strict compatibility with attention and feed-forward computation graphs.
    """

    def __init__(self, loader: LLMWeightLoader) -> None:
        self.loader = loader
        self.config = loader.config

    def verify_layer_compatibility(
        self,
        layer_idx: int,
        rank: int,
        world_size: int,
    ) -> LayerCompatibilityReport:
        """
        Verify that attention and FFN slices for `rank` conform to Member 3 and Member 4 specifications.
        """
        errors: List[str] = []
        attn_valid = True
        ffn_valid = True

        try:
            attn_spec = self.loader.get_attention_shard_spec(layer_idx, rank, world_size)
            q_shape = attn_spec["weights"]["q_proj.weight"].shape
            expected_q = (self.config.hidden_size // world_size, self.config.hidden_size)
            if q_shape != expected_q:
                errors.append(f"Attention q_proj shape mismatch: expected {expected_q}, got {q_shape}")
                attn_valid = False

            o_shape = attn_spec["weights"]["o_proj.weight"].shape
            expected_o = (self.config.hidden_size, self.config.hidden_size // world_size)
            if o_shape != expected_o:
                errors.append(f"Attention o_proj shape mismatch: expected {expected_o}, got {o_shape}")
                attn_valid = False

        except Exception as e:
            errors.append(f"Attention sharding failure: {e}")
            attn_valid = False

        try:
            ffn_spec = self.loader.get_ffn_shard_spec(layer_idx, rank, world_size)
            gate_shape = ffn_spec["weights"]["gate_proj.weight"].shape
            expected_gate = (self.config.intermediate_size // world_size, self.config.hidden_size)
            if gate_shape != expected_gate:
                errors.append(f"FFN gate_proj shape mismatch: expected {expected_gate}, got {gate_shape}")
                ffn_valid = False

            down_shape = ffn_spec["weights"]["down_proj.weight"].shape
            expected_down = (self.config.hidden_size, self.config.intermediate_size // world_size)
            if down_shape != expected_down:
                errors.append(f"FFN down_proj shape mismatch: expected {expected_down}, got {down_shape}")
                ffn_valid = False

        except Exception as e:
            errors.append(f"FFN sharding failure: {e}")
            ffn_valid = False

        is_compat = attn_valid and ffn_valid and len(errors) == 0
        return LayerCompatibilityReport(
            layer_idx=layer_idx,
            rank=rank,
            world_size=world_size,
            is_compatible=is_compat,
            attention_heads_valid=attn_valid,
            ffn_dimensions_valid=ffn_valid,
            validation_errors=errors,
        )

    def execute_cluster_workflow(
        self,
        workers: List[WorkerShardTarget],
    ) -> Dict[str, Any]:
        """
        Orchestrate complete loading, validation, sharding, and compatibility verification workflow.
        """
        world_size = len(workers)
        ConfigValidator.validate_parallelism(self.config, world_size)

        layer_reports: List[LayerCompatibilityReport] = []
        for rank in range(world_size):
            for layer_idx in range(self.config.num_hidden_layers):
                rep = self.verify_layer_compatibility(layer_idx, rank, world_size)
                if not rep.is_compatible:
                    raise ShapeMismatchError(
                        f"Layer {layer_idx} rank {rank} failed compatibility: {rep.validation_errors}"
                    )
                layer_reports.append(rep)

        node_packages = self.loader.prepare_distributed_shards(workers, validate=True)

        return {
            "status": "READY",
            "world_size": world_size,
            "total_layers_verified": len(layer_reports),
            "packages_prepared": len(node_packages),
            "all_compatible": True,
        }
