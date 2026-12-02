"""
Unit and multi-rank parity tests for Parallel ALiBi (Attention with Linear Biases).
Verifies geometric slope calculation, rank-based head slope partitioning,
single-node vs distributed parity, and chunked kernel consistency.
"""

import math
import unittest

from dmg.tensor_parallel.alibi import AlibiSlopeCalculator, ParallelAlibiBias
from dmg.tensor_parallel.attention import (
    ColumnParallelLinear,
    ParallelSelfAttention,
    RowParallelLinear,
)
from dmg.tensor_parallel.communicator import MockCommunicator, MockCommunicatorGroup
from dmg.tensor_parallel.config import ParallelAttentionConfig, TensorParallelConfig
from dmg.tensor_parallel.exceptions import (
    AttentionHeadSplitError,
    InvalidParallelConfigError,
)
from dmg.tensor_parallel.sharding import AttentionHeadSharder
from dmg.tensor_parallel.synchronizer import (
    AttentionOutputSynchronizer,
    TensorParallelAttentionBlock,
)


class TestParallelAlibi(unittest.TestCase):
    """Test suite for head-partitioned ALiBi slope and bias computation."""

    def test_power_of_two_slopes(self):
        slopes = AlibiSlopeCalculator.compute_global_slopes(num_heads=8)
        self.assertEqual(len(slopes), 8)
        # Expected geometric sequence: 2^(-1), 2^(-2), ..., 2^(-8)
        for idx, s in enumerate(slopes):
            self.assertAlmostEqual(s, 2.0 ** (-(idx + 1)), places=7)

    def test_non_power_of_two_slopes(self):
        slopes_6 = AlibiSlopeCalculator.compute_global_slopes(num_heads=6)
        self.assertEqual(len(slopes_6), 6)
        # Base 4 slopes [2^-2, 2^-4, 2^-6, 2^-8] + 2 extra even slopes [2^-1, 2^-3]
        expected_6 = [2.0 ** -2, 2.0 ** -4, 2.0 ** -6, 2.0 ** -8, 2.0 ** -1, 2.0 ** -3]
        for actual, expected in zip(slopes_6, expected_6):
            self.assertAlmostEqual(actual, expected, places=7)

    def test_rank_partitioned_slopes_match_global(self):
        global_slopes = AlibiSlopeCalculator.compute_global_slopes(num_heads=12)
        world_size = 4
        reconstructed = []
        for rank in range(world_size):
            local = AlibiSlopeCalculator.get_local_slopes(
                num_heads=12, world_size=world_size, rank=rank
            )
            self.assertEqual(len(local), 3)
            reconstructed.extend(local)
        self.assertEqual(reconstructed, global_slopes)

    def test_invalid_slope_partition_raises(self):
        with self.assertRaises(AttentionHeadSplitError):
            AlibiSlopeCalculator.get_local_slopes(num_heads=6, world_size=4, rank=0)
        with self.assertRaises(InvalidParallelConfigError):
            ParallelAttentionConfig(
                hidden_size=16,
                num_attention_heads=4,
                use_rope=True,
                use_alibi=True,
            )

    def test_alibi_bias_matrix_values(self):
        bias_engine = ParallelAlibiBias(num_heads=4, world_size=2, rank=1)
        # Rank 1 owns heads 2 and 3 -> slopes 2^(-6)=0.015625 and 2^(-8)=0.00390625
        self.assertAlmostEqual(bias_engine.local_slopes[0], 0.015625, places=7)
        mat = bias_engine.build_bias_matrix(local_head_idx=0, seq_q=3, seq_k=3)
        # Row 2, Col 0 -> 0.015625 * (0 - 2) = -0.03125
        self.assertAlmostEqual(mat[2][0], -0.03125, places=7)
        # Diagonal -> 0.0
        self.assertAlmostEqual(mat[1][1], 0.0, places=7)

    def test_distributed_vs_single_node_alibi_parity(self):
        hidden_size = 8
        num_heads = 4
        head_dim = 2
        w_q = [[0.1 * ((i + j) % 5) for j in range(hidden_size)] for i in range(hidden_size)]
        w_k = [[0.1 * ((i * 2 + j) % 7) for j in range(hidden_size)] for i in range(hidden_size)]
        w_v = [[0.1 * ((i + j * 3) % 6) for j in range(hidden_size)] for i in range(hidden_size)]
        w_o = [[0.05 * ((i * j + 1) % 4) for j in range(hidden_size)] for i in range(hidden_size)]
        b_o = [0.02 * i for i in range(hidden_size)]

        x = [
            [1.0, 0.5, 0.2, 0.1, 0.0, 0.4, 0.3, 0.2],
            [0.3, 0.8, 0.4, 0.2, 0.1, 0.5, 0.0, 0.1],
            [0.0, 0.2, 0.6, 0.9, 0.4, 0.3, 0.2, 0.1],
        ]

        # Single-node reference (world_size=1)
        single_cfg = ParallelAttentionConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            head_dim=head_dim,
            use_alibi=True,
            tp_config=TensorParallelConfig(world_size=1, rank=0),
        )
        single_attn = ParallelSelfAttention(
            single_cfg,
            ColumnParallelLinear(w_q),
            ColumnParallelLinear(w_k),
            ColumnParallelLinear(w_v),
            RowParallelLinear(w_o),
        )
        single_local = single_attn.forward_local(x, causal_mask=True)
        single_out = [
            [single_local[t][d] + b_o[d] for d in range(hidden_size)]
            for t in range(len(x))
        ]

        # Distributed 4-rank ALiBi execution
        world_size = 4
        group = MockCommunicatorGroup(world_size=world_size)
        blocks = []
        for r in range(world_size):
            tp_cfg = TensorParallelConfig(world_size=world_size, rank=r)
            att_cfg = ParallelAttentionConfig(
                hidden_size=hidden_size,
                num_attention_heads=num_heads,
                head_dim=head_dim,
                use_alibi=True,
                tp_config=tp_cfg,
            )
            sharder = AttentionHeadSharder(att_cfg)
            manifest = sharder.shard_layer_weights(
                layer_idx=0,
                rank=r,
                world_size=world_size,
                q_weight=w_q,
                k_weight=w_k,
                v_weight=w_v,
                o_weight=w_o,
            )
            attn = ParallelSelfAttention(
                att_cfg,
                ColumnParallelLinear(manifest.q_weight_shard),
                ColumnParallelLinear(manifest.k_weight_shard),
                ColumnParallelLinear(manifest.v_weight_shard),
                RowParallelLinear(manifest.o_weight_shard),
            )
            comm = MockCommunicator(tp_cfg, shared_group=group)
            sync = AttentionOutputSynchronizer(comm, bias=b_o)
            blocks.append(TensorParallelAttentionBlock(attn, sync))

        for r in range(world_size):
            local_out = blocks[r].attention.forward_local(x, causal_mask=True)
            blocks[r].synchronizer.communicator.submit_tensor("alibi_parity", local_out)

        dist_out = blocks[0].synchronizer.synchronize(
            local_output=None, op_id="alibi_parity"
        )

        for t in range(len(x)):
            for d in range(hidden_size):
                self.assertAlmostEqual(dist_out[t][d], single_out[t][d], places=6)

    def test_alibi_chunked_attention_parity(self):
        cfg_std = ParallelAttentionConfig(
            hidden_size=4,
            num_attention_heads=2,
            head_dim=2,
            use_alibi=True,
            use_chunked_attention=False,
            tp_config=TensorParallelConfig(world_size=2, rank=1),
        )
        cfg_chunked = ParallelAttentionConfig(
            hidden_size=4,
            num_attention_heads=2,
            head_dim=2,
            use_alibi=True,
            use_chunked_attention=True,
            chunk_size=2,
            tp_config=TensorParallelConfig(world_size=2, rank=1),
        )

        w_q = [[0.2, 0.1, 0.0, 0.3], [0.1, 0.4, 0.2, 0.0]]
        w_k = [[0.3, 0.0, 0.2, 0.1], [0.0, 0.2, 0.4, 0.1]]
        w_v = [[1.0, 0.2, 0.3, 0.1], [0.2, 1.0, 0.1, 0.4]]
        w_o = [[0.5, 0.1], [0.1, 0.5], [0.2, 0.3], [0.3, 0.2]]

        attn_std = ParallelSelfAttention(
            cfg_std,
            ColumnParallelLinear(w_q),
            ColumnParallelLinear(w_k),
            ColumnParallelLinear(w_v),
            RowParallelLinear(w_o),
        )
        attn_chunked = ParallelSelfAttention(
            cfg_chunked,
            ColumnParallelLinear(w_q),
            ColumnParallelLinear(w_k),
            ColumnParallelLinear(w_v),
            RowParallelLinear(w_o),
        )

        x = [
            [1.0, 0.2, 0.5, 0.1],
            [0.3, 0.9, 0.2, 0.4],
            [0.6, 0.1, 0.8, 0.2],
            [0.2, 0.7, 0.3, 0.9],
        ]
        out_std = attn_std.forward_local(x, causal_mask=True)
        out_chunked = attn_chunked.forward_local(x, causal_mask=True)

        for t in range(len(x)):
            for d in range(4):
                self.assertAlmostEqual(out_std[t][d], out_chunked[t][d], places=6)


if __name__ == "__main__":
    unittest.main()
