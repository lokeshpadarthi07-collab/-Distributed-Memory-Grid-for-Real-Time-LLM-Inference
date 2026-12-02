"""
Unit tests for MasterWorkerAttentionCoordinator and single-node vs distributed parity.
"""

import unittest

from dmg.tensor_parallel.config import (
    AttentionType,
    ParallelAttentionConfig,
    TensorParallelConfig,
)
from dmg.tensor_parallel.orchestrator import (
    MasterWorkerAttentionCoordinator,
    SingleNodeReferenceAttention,
)


class TestOrchestrator(unittest.TestCase):
    """Test suite for master-worker coordination and parity comparison."""

    def test_single_node_vs_distributed_parity(self):
        # 4 heads, head_dim 2 -> hidden_size 8, distributed across 2 ranks
        hidden_size = 8
        num_heads = 4
        head_dim = 2
        world_size = 2

        tp_cfg = TensorParallelConfig(world_size=world_size, rank=0)
        att_cfg = ParallelAttentionConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            head_dim=head_dim,
            tp_config=tp_cfg,
        )

        coordinator = MasterWorkerAttentionCoordinator(att_cfg)

        # Arbitrary non-trivial weights (8 x 8)
        w_q = [[0.1 * ((i + j) % 5) for j in range(hidden_size)] for i in range(hidden_size)]
        w_k = [[0.1 * ((i * 2 + j) % 7) for j in range(hidden_size)] for i in range(hidden_size)]
        w_v = [[0.1 * ((i + j * 3) % 6) for j in range(hidden_size)] for i in range(hidden_size)]
        w_o = [[0.05 * ((i * j + 1) % 4) for j in range(hidden_size)] for i in range(hidden_size)]
        b_o = [0.01 * i for i in range(hidden_size)]

        # Input: 3 tokens x 8 dimensions
        x = [
            [1.0, 0.5, 0.2, 0.1, 0.0, 0.0, 0.3, 0.4],
            [0.2, 0.8, 0.4, 0.3, 0.1, 0.5, 0.0, 0.0],
            [0.0, 0.2, 0.1, 0.9, 0.4, 0.3, 0.2, 0.1],
        ]

        report = coordinator.compare_single_vs_multi_node(
            input_tensor=x,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            w_o=w_o,
            b_o=b_o,
        )

        self.assertTrue(report["is_parity_verified"])
        self.assertLess(report["max_abs_error"], 1e-5)
        self.assertLess(report["mse"], 1e-10)


if __name__ == "__main__":
    unittest.main()
