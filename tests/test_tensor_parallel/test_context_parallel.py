"""
Unit tests for RingAttentionCommunicator and RingSelfAttention (Context Parallelism).
Verifies P2P circular buffer communication and causal sequence chunking.
"""

import unittest

from dmg.tensor_parallel.context_parallel import (
    RingAttentionCommunicator,
    RingSelfAttention,
)


class TestContextParallel(unittest.TestCase):
    """Test suite for Ring Attention / Context Parallelism."""

    def test_ring_communicator_p2p(self):
        comm0 = RingAttentionCommunicator(rank=0, world_size=2)
        comm1 = RingAttentionCommunicator(rank=1, world_size=2)

        # Share the bus for simulated P2P transfers
        comm1._shared_ring_bus = comm0._shared_ring_bus

        k0 = [[1.0, 2.0]]
        v0 = [[0.1, 0.2]]
        k1 = [[3.0, 4.0]]
        v1 = [[0.3, 0.4]]

        comm0.register_step_buffer(step=0, k_chunk=k0, v_chunk=v0)
        comm1.register_step_buffer(step=0, k_chunk=k1, v_chunk=v1)

        # Rank 0 receives from rank 1 (prev_rank for rank 0 in world_size=2 is rank 1)
        k_recv0, v_recv0 = comm0.receive_from_prev(step=0)
        self.assertEqual(k_recv0, k1)
        self.assertEqual(v_recv0, v1)

        # Rank 1 receives from rank 0
        k_recv1, v_recv1 = comm1.receive_from_prev(step=0)
        self.assertEqual(k_recv1, k0)
        self.assertEqual(v_recv1, v0)

    def test_ring_self_attention_causal_execution(self):
        # 2 ranks, each handles 2 tokens of a 4-token sequence
        # Head dimension = 2
        comm0 = RingAttentionCommunicator(rank=0, world_size=2)
        comm1 = RingAttentionCommunicator(rank=1, world_size=2)
        comm1._shared_ring_bus = comm0._shared_ring_bus

        ring_attn0 = RingSelfAttention(rank=0, world_size=2, head_dim=2, communicator=comm0)
        ring_attn1 = RingSelfAttention(rank=1, world_size=2, head_dim=2, communicator=comm1)

        # Rank 0 tokens (indices 0, 1)
        q0 = [[1.0, 0.0], [0.5, 0.5]]
        k0 = [[1.0, 0.0], [0.5, 0.5]]
        v0 = [[1.0, 0.0], [2.0, 0.0]]

        # Rank 1 tokens (indices 2, 3)
        q1 = [[0.0, 1.0], [0.2, 0.8]]
        k1 = [[0.0, 1.0], [0.2, 0.8]]
        v1 = [[3.0, 0.0], [4.0, 0.0]]

        # Pre-register for step 0 & 1 so both ranks can fetch
        comm0.register_step_buffer(step=0, k_chunk=k0, v_chunk=v0)
        comm1.register_step_buffer(step=0, k_chunk=k1, v_chunk=v1)

        out0 = ring_attn0.forward_ring(q0, k0, v0, causal_mask=True)
        out1 = ring_attn1.forward_ring(q1, k1, v1, causal_mask=True)

        self.assertEqual(len(out0), 2)
        self.assertEqual(len(out1), 2)
        self.assertEqual(len(out0[0]), 2)
        self.assertEqual(len(out1[0]), 2)


if __name__ == "__main__":
    unittest.main()
