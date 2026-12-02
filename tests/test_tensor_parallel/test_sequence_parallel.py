"""
Unit and multi-rank equivalence tests for Sequence Parallelism (All-Gather + Reduce-Scatter).
Verifies exact parity between Sequence-Parallel Attention (sharded sequence activations),
standard Tensor-Parallel Attention (All-Reduce), and single-node reference attention.
"""

import unittest

from dmg.tensor_parallel.attention import (
    ColumnParallelLinear,
    ParallelSelfAttention,
    RowParallelLinear,
)
from dmg.tensor_parallel.communicator import MockCommunicator, MockCommunicatorGroup
from dmg.tensor_parallel.config import ParallelAttentionConfig, TensorParallelConfig
from dmg.tensor_parallel.exceptions import ParallelShapeMismatchError
from dmg.tensor_parallel.interfaces import CommunicatorProtocol
from dmg.tensor_parallel.orchestrator import SingleNodeReferenceAttention
from dmg.tensor_parallel.sequence_parallel import (
    SequenceParallelAttentionBlock,
    SequenceParallelCoordinator,
)
from dmg.tensor_parallel.sharding import AttentionHeadSharder


class TestSequenceParallelAttention(unittest.TestCase):
    """Test suite for Megatron-LM style Sequence Parallelism."""

    def test_reduce_scatter_sum_collective(self):
        world_size = 2
        group = MockCommunicatorGroup(world_size=world_size)
        comm0 = MockCommunicator(
            TensorParallelConfig(world_size=world_size, rank=0), shared_group=group
        )
        comm1 = MockCommunicator(
            TensorParallelConfig(world_size=world_size, rank=1), shared_group=group
        )
        self.assertTrue(isinstance(comm0, CommunicatorProtocol))

        # Each rank has a 4x2 partial tensor
        t0 = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        t1 = [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]]

        comm0.submit_tensor("rs_op", t0)
        comm1.submit_tensor("rs_op", t1)

        s0 = comm0.reduce_scatter_sum(dim=0, op_id="rs_op")
        s1 = comm1.reduce_scatter_sum(dim=0, op_id="rs_op")

        # Rank 0 gets first 2 summed rows; Rank 1 gets last 2 summed rows
        self.assertEqual(s0, [[11.0, 22.0], [33.0, 44.0]])
        self.assertEqual(s1, [[55.0, 66.0], [77.0, 88.0]])

    def test_scatter_sequence_indivisible_raises(self):
        tp_cfg = TensorParallelConfig(world_size=4, rank=0)
        att_cfg = ParallelAttentionConfig(
            hidden_size=8, num_attention_heads=4, head_dim=2, tp_config=tp_cfg
        )
        comm = MockCommunicator(tp_cfg)
        coord = SequenceParallelCoordinator(att_cfg, comm)

        # 5 tokens cannot be split evenly across 4 ranks
        x_bad = [[1.0] * 8 for _ in range(5)]
        with self.assertRaises(ParallelShapeMismatchError):
            coord.scatter_sequence(x_bad, seq_dim=0)

    def test_sequence_parallel_parity_with_single_node(self):
        hidden_size = 8
        num_heads = 4
        head_dim = 2
        world_size = 4
        seq_len = 4  # 1 token shard per rank

        w_q = [[0.1 * ((i + j) % 5) for j in range(hidden_size)] for i in range(hidden_size)]
        w_k = [[0.1 * ((i * 2 + j) % 7) for j in range(hidden_size)] for i in range(hidden_size)]
        w_v = [[0.1 * ((i + j * 3) % 6) for j in range(hidden_size)] for i in range(hidden_size)]
        w_o = [[0.05 * ((i * j + 1) % 4) for j in range(hidden_size)] for i in range(hidden_size)]
        b_o = [0.02 * i for i in range(hidden_size)]

        x = [
            [1.0, 0.5, 0.2, 0.1, 0.0, 0.4, 0.3, 0.2],
            [0.3, 0.8, 0.4, 0.2, 0.1, 0.5, 0.0, 0.1],
            [0.0, 0.2, 0.6, 0.9, 0.4, 0.3, 0.2, 0.1],
            [0.4, 0.1, 0.3, 0.2, 0.7, 0.6, 0.1, 0.5],
        ]

        # Single-node reference + residual
        ref = SingleNodeReferenceAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            w_o=w_o,
            b_o=b_o,
        )
        ref_out = ref.forward(x, causal_mask=True)
        ref_with_residual = [
            [ref_out[t][d] + x[t][d] for d in range(hidden_size)]
            for t in range(seq_len)
        ]

        # Distributed 4-rank Sequence Parallel execution
        group = MockCommunicatorGroup(world_size=world_size)
        sp_blocks = []
        seq_shards = []
        for r in range(world_size):
            tp_cfg = TensorParallelConfig(world_size=world_size, rank=r)
            att_cfg = ParallelAttentionConfig(
                hidden_size=hidden_size,
                num_attention_heads=num_heads,
                head_dim=head_dim,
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
            coord = SequenceParallelCoordinator(att_cfg, comm)
            sp_block = SequenceParallelAttentionBlock(attn, coord, bias=b_o)
            sp_blocks.append(sp_block)

            shard = coord.scatter_sequence(x, seq_dim=0)
            self.assertEqual(len(shard), 1)  # 4 / 4 = 1 token per rank
            seq_shards.append(shard)

        # Stage 1: Submit sequence shards for All-Gather
        for r in range(world_size):
            sp_blocks[r].coordinator.communicator.submit_tensor(
                "sp_all_gather", seq_shards[r]
            )

        # Stage 2: Each rank gathers full sequence & computes partial attention output
        for r in range(world_size):
            full_seq = sp_blocks[r].coordinator.gather_sequence(
                local_seq_shard=None, seq_dim=0, op_id="sp_all_gather"
            )
            partial_out = sp_blocks[r].attention.forward_local(full_seq, causal_mask=True)
            sp_blocks[r].coordinator.communicator.submit_tensor(
                "sp_reduce_scatter", partial_out
            )

        # Stage 3: Reduce-Scatter + local shard bias/residual
        out_shards = []
        for r in range(world_size):
            reduced_shard = sp_blocks[r].coordinator.reduce_scatter_output(
                local_partial_output=None, seq_dim=0, op_id="sp_reduce_scatter"
            )
            shard_out = sp_blocks[r].add_bias_and_residual(
                reduced_shard, residual_shard=seq_shards[r]
            )
            self.assertEqual(len(shard_out), 1)  # Remains sequence-sharded!
            out_shards.append(shard_out)

        # Gather final shards to compare with monolithic reference
        for r in range(world_size):
            sp_blocks[r].coordinator.communicator.submit_tensor(
                "sp_final_gather", out_shards[r]
            )
        reconstructed = sp_blocks[0].coordinator.gather_sequence(
            local_seq_shard=None, seq_dim=0, op_id="sp_final_gather"
        )

        for t in range(seq_len):
            for d in range(hidden_size):
                self.assertAlmostEqual(
                    reconstructed[t][d], ref_with_residual[t][d], places=6
                )


if __name__ == "__main__":
    unittest.main()
