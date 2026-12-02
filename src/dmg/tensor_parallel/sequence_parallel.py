"""
Megatron-LM Sequence Parallelism (All-Gather / Reduce-Scatter) for Distributed Attention.
Partitions activations along the sequence dimension outside the attention block, cutting
activation, residual, and normalization memory footprint by world_size across worker ranks.
"""

from __future__ import annotations

import copy
from typing import Any, List, Optional

from dmg.tensor_parallel.attention import ParallelSelfAttention
from dmg.tensor_parallel.config import ParallelAttentionConfig
from dmg.tensor_parallel.exceptions import ParallelShapeMismatchError
from dmg.tensor_parallel.interfaces import CommunicatorProtocol
from dmg.tensor_parallel.splitting import TensorSplitter, _get_shape


class SequenceParallelCoordinator:
    """
    Coordinates sequence-dimension partitioning, All-Gather reconstruction before QKV,
    and Reduce-Scatter synchronization after Row-Parallel output projection.
    """

    def __init__(self, config: ParallelAttentionConfig, communicator: CommunicatorProtocol):
        self.config = config
        self.communicator = communicator

    @property
    def rank(self) -> int:
        return self.communicator.rank

    @property
    def world_size(self) -> int:
        return self.communicator.world_size

    def scatter_sequence(self, hidden_states: Any, seq_dim: int = 0) -> Any:
        """Partition a full sequence tensor into rank-local sequence shard [S/P, H]."""
        shape = _get_shape(hidden_states)
        seq_len = shape[seq_dim]
        if seq_len % self.world_size != 0:
            raise ParallelShapeMismatchError(
                f"Sequence length {seq_len} must be divisible by world_size {self.world_size} "
                f"for Sequence Parallelism"
            )
        return TensorSplitter.split_along_dim(
            hidden_states, dim=seq_dim, world_size=self.world_size, rank=self.rank
        )

    def gather_sequence(
        self,
        local_seq_shard: Optional[Any],
        seq_dim: int = 0,
        op_id: Optional[str] = None,
    ) -> Any:
        """All-Gather sequence shards [S/P, H] from all ranks into full [S, H]."""
        if hasattr(self.communicator, "submit_tensor") and op_id:
            if local_seq_shard is not None:
                self.communicator.submit_tensor(op_id, local_seq_shard)
            return self.communicator.all_gather(dim=seq_dim, op_id=op_id)
        return self.communicator.all_gather(local_seq_shard, dim=seq_dim)

    def reduce_scatter_output(
        self,
        local_partial_output: Optional[Any],
        seq_dim: int = 0,
        op_id: Optional[str] = None,
    ) -> Any:
        """
        Sum partial Row-Parallel attention outputs across ranks and scatter
        disjoint sequence slices [S/P, H] to each rank.
        """
        if hasattr(self.communicator, "submit_tensor") and op_id:
            if local_partial_output is not None:
                self.communicator.submit_tensor(op_id, local_partial_output)
            return self.communicator.reduce_scatter_sum(dim=seq_dim, op_id=op_id)
        return self.communicator.reduce_scatter_sum(local_partial_output, dim=seq_dim)


class SequenceParallelAttentionBlock:
    """
    End-to-end Megatron-LM Sequence-Parallel + Tensor-Parallel Attention Block.
    Input: sequence shard [S/P, H]
    1. All-Gather along sequence dim -> [S, H]
    2. Local head-parallel self-attention + row-parallel projection -> partial [S, H]
    3. Reduce-Scatter along sequence dim -> reduced shard [S/P, H]
    4. Local bias & residual addition strictly on [S/P, H]
    """

    def __init__(
        self,
        attention: ParallelSelfAttention,
        coordinator: SequenceParallelCoordinator,
        bias: Optional[List[float]] = None,
    ):
        self.attention = attention
        self.coordinator = coordinator
        self.bias = bias

    def add_bias_and_residual(
        self,
        reduced_shard: Any,
        residual_shard: Optional[Any] = None,
    ) -> Any:
        """Apply output bias and residual connection strictly on rank's local sequence shard."""
        if hasattr(reduced_shard, "__class__") and (
            "Tensor" in reduced_shard.__class__.__name__
            or "ndarray" in reduced_shard.__class__.__name__
        ):
            out = reduced_shard
            if self.bias is not None:
                out = out + self.bias
            if residual_shard is not None:
                out = out + residual_shard
            return out

        if isinstance(reduced_shard, list):
            out = copy.deepcopy(reduced_shard)
            seq_len = len(out)
            dim = len(out[0]) if seq_len > 0 else 0
            if self.bias is not None:
                for i in range(seq_len):
                    for j in range(dim):
                        out[i][j] += self.bias[j]
            if residual_shard is not None:
                for i in range(seq_len):
                    for j in range(dim):
                        out[i][j] += residual_shard[i][j]
            return out

        return reduced_shard

    def forward_single_rank_stage(
        self,
        local_seq_shard: Any,
        residual_shard: Optional[Any] = None,
        causal_mask: bool = True,
        gather_op_id: Optional[str] = None,
        scatter_op_id: Optional[str] = None,
    ) -> Any:
        """
        Execute single-process/sequentially-staged forward when all ranks have
        already submitted their gather shards or when running standalone.
        """
        full_seq = self.coordinator.gather_sequence(
            local_seq_shard, seq_dim=0, op_id=gather_op_id
        )
        local_partial = self.attention.forward_local(full_seq, causal_mask=causal_mask)
        reduced_shard = self.coordinator.reduce_scatter_output(
            local_partial, seq_dim=0, op_id=scatter_op_id
        )
        return self.add_bias_and_residual(reduced_shard, residual_shard=residual_shard)
