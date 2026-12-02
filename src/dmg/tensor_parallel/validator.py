"""
Tensor shape and alignment validator for Distributed Attention.
Verifies dimension consistency, head divisibility, and batch sizing across worker ranks.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from dmg.tensor_parallel.config import ParallelAttentionConfig
from dmg.tensor_parallel.exceptions import (
    AttentionHeadSplitError,
    ParallelShapeMismatchError,
)
from dmg.tensor_parallel.splitting import _get_shape


class TensorShapeValidator:
    """
    Validates tensor dimensions, hidden sizes, and head assignments
    before distributed attention projection and execution.
    """

    def __init__(self, config: ParallelAttentionConfig):
        self.config = config

    def validate_input_tensor(self, x: Any) -> Tuple[int, int, int]:
        """
        Validate input activation tensor shape: [batch_size, seq_len, hidden_size]
        or 2D collapsed [seq_len, hidden_size].
        Returns (batch_size, seq_len, hidden_size).
        """
        shape = _get_shape(x)
        if len(shape) == 2:
            batch_size, seq_len, hidden_dim = 1, shape[0], shape[1]
        elif len(shape) == 3:
            batch_size, seq_len, hidden_dim = shape[0], shape[1], shape[2]
        else:
            raise ParallelShapeMismatchError(
                f"Input tensor must have rank 2 or 3, got shape {shape} (rank {len(shape)})"
            )

        if hidden_dim != self.config.hidden_size:
            raise ParallelShapeMismatchError(
                f"Input hidden_dim {hidden_dim} does not match model config hidden_size {self.config.hidden_size}"
            )

        if seq_len <= 0:
            raise ParallelShapeMismatchError(f"Sequence length must be > 0, got {seq_len}")

        return batch_size, seq_len, hidden_dim

    def validate_weight_shards(
        self,
        q_shard: Any,
        k_shard: Any,
        v_shard: Any,
        o_shard: Any,
    ) -> None:
        """
        Verify that weight shards match the rank-local expected dimensions.
        """
        head_dim = self.config.head_dim
        assert head_dim is not None
        local_q_dim = self.config.local_num_heads * head_dim
        local_kv_dim = self.config.local_num_kv_heads * head_dim
        hidden_size = self.config.hidden_size

        q_shape = _get_shape(q_shard)
        if q_shape[0] != local_q_dim or q_shape[1] != hidden_size:
            raise ParallelShapeMismatchError(
                f"Q weight shard shape {q_shape} does not match expected ({local_q_dim}, {hidden_size})"
            )

        k_shape = _get_shape(k_shard)
        if k_shape[0] != local_kv_dim or k_shape[1] != hidden_size:
            raise ParallelShapeMismatchError(
                f"K weight shard shape {k_shape} does not match expected ({local_kv_dim}, {hidden_size})"
            )

        v_shape = _get_shape(v_shard)
        if v_shape[0] != local_kv_dim or v_shape[1] != hidden_size:
            raise ParallelShapeMismatchError(
                f"V weight shard shape {v_shape} does not match expected ({local_kv_dim}, {hidden_size})"
            )

        o_shape = _get_shape(o_shard)
        if o_shape[0] != hidden_size or o_shape[1] != local_q_dim:
            raise ParallelShapeMismatchError(
                f"O weight shard shape {o_shape} does not match expected ({hidden_size}, {local_q_dim})"
            )

    def validate_attention_output(self, out: Any, expected_batch: int, expected_seq: int) -> None:
        """Verify that synchronized output tensor matches expected dimensions."""
        shape = _get_shape(out)
        if len(shape) == 2:
            b, s, h = 1, shape[0], shape[1]
        else:
            b, s, h = shape[0], shape[1], shape[2]

        if b != expected_batch or s != expected_seq or h != self.config.hidden_size:
            raise ParallelShapeMismatchError(
                f"Output shape {shape} mismatch with expected ({expected_batch}, {expected_seq}, {self.config.hidden_size})"
            )
