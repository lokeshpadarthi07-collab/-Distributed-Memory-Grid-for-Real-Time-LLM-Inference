"""
Tensor distribution module for attention inputs across worker nodes.
Handles input broadcasting for Megatron-LM tensor parallelism and sequence-parallel chunking.
"""

from __future__ import annotations

import copy
from typing import Any, List, Optional, Tuple

from dmg.tensor_parallel.config import ParallelAttentionConfig
from dmg.tensor_parallel.exceptions import ParallelShapeMismatchError
from dmg.tensor_parallel.splitting import TensorSplitter, _get_shape
from dmg.tensor_parallel.validator import TensorShapeValidator


class AttentionInputDistributor:
    """
    Distributes and aligns input activation tensors across participating worker nodes.
    Supports input replication for standard Tensor Parallelism and sequence chunking
    for hybrid Context/Sequence Parallelism.
    """

    def __init__(self, config: ParallelAttentionConfig):
        self.config = config
        self.validator = TensorShapeValidator(config)

    def prepare_replicated_input(self, hidden_states: Any) -> Any:
        """
        Validate and prepare input activations for standard Tensor Parallelism.
        In Megatron-LM, the identical input tensor is provided to each rank so each
        node can independently compute local Q, K, V projections without communication.
        """
        self.validator.validate_input_tensor(hidden_states)
        return copy.deepcopy(hidden_states)

    def distribute_sequence_parallel(
        self,
        hidden_states: Any,
        world_size: int,
        rank: int,
    ) -> Any:
        """
        Partition input along the sequence dimension (dim 1 or dim 0 for 2D).
        Used when combining Tensor Parallelism with Sequence Parallelism.
        """
        self.validator.validate_input_tensor(hidden_states)
        shape = _get_shape(hidden_states)

        if len(shape) == 2:
            # [seq_len, hidden_size] -> split along dim 0
            seq_dim = 0
        else:
            # [batch, seq_len, hidden_size] -> split along dim 1
            seq_dim = 1

        return TensorSplitter.split_along_dim(
            hidden_states, dim=seq_dim, world_size=world_size, rank=rank
        )
