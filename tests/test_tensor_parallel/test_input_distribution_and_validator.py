"""
Unit tests for TensorShapeValidator and AttentionInputDistributor.
"""

import unittest

from dmg.tensor_parallel.config import ParallelAttentionConfig, TensorParallelConfig
from dmg.tensor_parallel.exceptions import ParallelShapeMismatchError
from dmg.tensor_parallel.input_distribution import AttentionInputDistributor
from dmg.tensor_parallel.validator import TensorShapeValidator


class TestInputDistributionAndValidator(unittest.TestCase):
    """Test suite for tensor validation and input distribution."""

    def setUp(self):
        self.tp_cfg = TensorParallelConfig(world_size=2, rank=0)
        self.att_cfg = ParallelAttentionConfig(
            hidden_size=8,
            num_attention_heads=4,
            head_dim=2,
            tp_config=self.tp_cfg,
        )
        self.validator = TensorShapeValidator(self.att_cfg)
        self.distributor = AttentionInputDistributor(self.att_cfg)

    def test_validate_input_tensor_2d_and_3d(self):
        # 2D input: [seq_len=3, hidden_size=8]
        x_2d = [[1.0] * 8 for _ in range(3)]
        b, s, h = self.validator.validate_input_tensor(x_2d)
        self.assertEqual(b, 1)
        self.assertEqual(s, 3)
        self.assertEqual(h, 8)

        # 3D input: [batch=2, seq_len=4, hidden_size=8]
        x_3d = [[[1.0] * 8 for _ in range(4)] for _ in range(2)]
        b, s, h = self.validator.validate_input_tensor(x_3d)
        self.assertEqual(b, 2)
        self.assertEqual(s, 4)
        self.assertEqual(h, 8)

    def test_validate_input_invalid_hidden_size(self):
        # Input with hidden_size=6 instead of 8
        bad_x = [[1.0] * 6 for _ in range(3)]
        with self.assertRaises(ParallelShapeMismatchError):
            self.validator.validate_input_tensor(bad_x)

    def test_validate_weight_shards(self):
        # Local Q, K, V: (local_heads * head_dim, hidden_size) = (4, 8)
        # Local O: (hidden_size, local_heads * head_dim) = (8, 4)
        w_q = [[0.1] * 8 for _ in range(4)]
        w_k = [[0.1] * 8 for _ in range(4)]
        w_v = [[0.1] * 8 for _ in range(4)]
        w_o = [[0.1] * 4 for _ in range(8)]

        self.validator.validate_weight_shards(w_q, w_k, w_v, w_o)

        # Corrupt Q shape
        bad_w_q = [[0.1] * 8 for _ in range(3)]
        with self.assertRaises(ParallelShapeMismatchError):
            self.validator.validate_weight_shards(bad_w_q, w_k, w_v, w_o)

    def test_sequence_parallel_distribution(self):
        # 4 tokens x 8 hidden dims split across 2 ranks -> 2 tokens each
        x = [[float(i)] * 8 for i in range(4)]
        s0 = self.distributor.distribute_sequence_parallel(x, world_size=2, rank=0)
        s1 = self.distributor.distribute_sequence_parallel(x, world_size=2, rank=1)

        self.assertEqual(len(s0), 2)
        self.assertEqual(len(s1), 2)
        self.assertEqual(s0[0][0], 0.0)
        self.assertEqual(s1[0][0], 2.0)


if __name__ == "__main__":
    unittest.main()
