"""
Orchestration and cross-module integration layer for Distributed Attention.
Connects Member 2 (Model Loader) and Member 1 (Master-Worker Network) with Member 3.
Provides automated mathematical parity comparison against single-node monolithic attention.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

from dmg.core.interfaces import AttentionParallelismProvider, WorkerShardTarget
from dmg.tensor_parallel.attention import (
    ColumnParallelLinear,
    ParallelSelfAttention,
    RowParallelLinear,
    _matmul_2d,
    _softmax_1d,
    _transpose_2d,
)
from dmg.tensor_parallel.communicator import MockCommunicator, MockCommunicatorGroup
from dmg.tensor_parallel.config import (
    AttentionType,
    CommBackend,
    ParallelAttentionConfig,
    TensorParallelConfig,
)
from dmg.tensor_parallel.sharding import AttentionHeadSharder
from dmg.tensor_parallel.synchronizer import (
    AttentionOutputSynchronizer,
    TensorParallelAttentionBlock,
)


class SingleNodeReferenceAttention:
    """Monolithic single-node Multi-Head Attention for ground-truth parity comparison."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        w_q: List[List[float]],
        w_k: List[List[float]],
        w_v: List[List[float]],
        w_o: List[List[float]],
        b_o: Optional[List[float]] = None,
    ):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.w_q = w_q
        self.w_k = w_k
        self.w_v = w_v
        self.w_o = w_o
        self.b_o = b_o

    def forward(
        self,
        hidden_states: List[List[float]],
        causal_mask: bool = True,
    ) -> List[List[float]]:
        """Compute monolithic multi-head attention on a single node."""
        seq_len = len(hidden_states)
        # 1. Projections
        q = _matmul_2d(hidden_states, _transpose_2d(self.w_q))
        k = _matmul_2d(hidden_states, _transpose_2d(self.w_k))
        v = _matmul_2d(hidden_states, _transpose_2d(self.w_v))

        scale = 1.0 / math.sqrt(self.head_dim)
        head_outputs = []

        # 2. Attention per head
        for h in range(self.num_heads):
            start = h * self.head_dim
            end = start + self.head_dim
            q_h = [row[start:end] for row in q]
            k_h = [row[start:end] for row in k]
            v_h = [row[start:end] for row in v]

            scores = _matmul_2d(q_h, _transpose_2d(k_h))
            for i in range(seq_len):
                for j in range(seq_len):
                    scores[i][j] *= scale
                    if causal_mask and j > i:
                        scores[i][j] = -1e9

            weights = [_softmax_1d(row) for row in scores]
            context_h = _matmul_2d(weights, v_h)
            head_outputs.append(context_h)

        # 3. Concatenate heads
        concat_out = []
        for t in range(seq_len):
            row = []
            for h in range(self.num_heads):
                row.extend(head_outputs[h][t])
            concat_out.append(row)

        # 4. Output projection
        out = _matmul_2d(concat_out, _transpose_2d(self.w_o))
        if self.b_o:
            for i in range(seq_len):
                for j in range(self.hidden_size):
                    out[i][j] += self.b_o[j]

        return out


class MasterWorkerAttentionCoordinator:
    """
    Coordinates distributed attention deployment across master and worker nodes.
    Integrates weight sharding, worker rank placement, execution, and verification.
    """

    def __init__(
        self,
        config: ParallelAttentionConfig,
        workers: Optional[List[WorkerShardTarget]] = None,
    ):
        self.config = config
        self.world_size = config.tp_config.world_size
        self.workers = workers or [
            WorkerShardTarget(
                node_id=f"worker-{r}",
                rank=r,
                world_size=self.world_size,
                port=50050 + r,
            )
            for r in range(self.world_size)
        ]
        self.sharder = AttentionHeadSharder(config)
        self.comm_group = MockCommunicatorGroup(world_size=self.world_size)

    def build_distributed_pipeline(
        self,
        w_q: List[List[float]],
        w_k: List[List[float]],
        w_v: List[List[float]],
        w_o: List[List[float]],
        b_o: Optional[List[float]] = None,
    ) -> Tuple[List[TensorParallelAttentionBlock], SingleNodeReferenceAttention]:
        """
        Deploy monolithic weights to simulated worker ranks and construct reference model.
        Returns (worker_blocks, reference_model).
        """
        blocks = []
        for r in range(self.world_size):
            tp_cfg = TensorParallelConfig(world_size=self.world_size, rank=r)
            att_cfg = ParallelAttentionConfig(
                hidden_size=self.config.hidden_size,
                num_attention_heads=self.config.num_attention_heads,
                num_key_value_heads=self.config.num_key_value_heads,
                head_dim=self.config.head_dim,
                tp_config=tp_cfg,
            )

            manifest = self.sharder.shard_layer_weights(
                layer_idx=0,
                rank=r,
                world_size=self.world_size,
                q_weight=w_q,
                k_weight=w_k,
                v_weight=w_v,
                o_weight=w_o,
            )

            comm = MockCommunicator(tp_cfg, shared_group=self.comm_group)
            q_p = ColumnParallelLinear(manifest.q_weight_shard)
            k_p = ColumnParallelLinear(manifest.k_weight_shard)
            v_p = ColumnParallelLinear(manifest.v_weight_shard)
            o_p = RowParallelLinear(manifest.o_weight_shard)

            attn = ParallelSelfAttention(att_cfg, q_p, k_p, v_p, o_p)
            sync = AttentionOutputSynchronizer(comm, bias=b_o)
            blocks.append(TensorParallelAttentionBlock(attn, sync))

        ref = SingleNodeReferenceAttention(
            hidden_size=self.config.hidden_size,
            num_heads=self.config.num_attention_heads,
            head_dim=self.config.head_dim or (self.config.hidden_size // self.config.num_attention_heads),
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            w_o=w_o,
            b_o=b_o,
        )

        return blocks, ref

    def compare_single_vs_multi_node(
        self,
        input_tensor: List[List[float]],
        w_q: List[List[float]],
        w_k: List[List[float]],
        w_v: List[List[float]],
        w_o: List[List[float]],
        b_o: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Execute both single-node reference and distributed pipeline.
        Compute max absolute error, MSE, and assert numerical parity.
        """
        blocks, ref = self.build_distributed_pipeline(w_q, w_k, w_v, w_o, b_o)

        # 1. Single-node reference forward
        ref_out = ref.forward(input_tensor, causal_mask=True)

        # 2. Distributed forward across all ranks
        op_id = "parity_check_step"
        for r in range(self.world_size):
            local_out = blocks[r].attention.forward_local(input_tensor, causal_mask=True)
            blocks[r].synchronizer.communicator.submit_tensor(op_id, local_out)

        dist_outputs = [
            blocks[r].synchronizer.synchronize(op_id=op_id, local_output=None)
            for r in range(self.world_size)
        ]
        dist_out = dist_outputs[0]

        # 3. Calculate error metrics
        seq_len = len(input_tensor)
        hidden_dim = self.config.hidden_size
        max_abs_err = 0.0
        sum_sq_err = 0.0

        for t in range(seq_len):
            for d in range(hidden_dim):
                err = abs(dist_out[t][d] - ref_out[t][d])
                if err > max_abs_err:
                    max_abs_err = err
                sum_sq_err += err * err

        mse = sum_sq_err / (seq_len * hidden_dim)

        return {
            "world_size": self.world_size,
            "max_abs_error": max_abs_err,
            "mse": mse,
            "is_parity_verified": max_abs_err < 1e-5,
            "single_node_output": ref_out,
            "distributed_output": dist_out,
        }
