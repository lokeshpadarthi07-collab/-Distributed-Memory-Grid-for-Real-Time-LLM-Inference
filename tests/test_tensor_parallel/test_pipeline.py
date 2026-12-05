"""
Unit tests for EndToEndInferencePipeline and autoregressive generation.
"""

import unittest

from dmg.tensor_parallel.config import (
    AttentionType,
    ParallelAttentionConfig,
    TensorParallelConfig,
)
from dmg.tensor_parallel.orchestrator import MasterWorkerAttentionCoordinator
from dmg.tensor_parallel.pipeline import EndToEndInferencePipeline


class TestPipeline(unittest.TestCase):
    """Test suite for full inference pipeline integration."""

    def test_pipeline_forward_and_token_generation(self):
        hidden_size = 4
        num_heads = 2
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
        w_q = [[0.1 * (i + j) for j in range(hidden_size)] for i in range(hidden_size)]
        w_k = [[0.1 * (i + j) for j in range(hidden_size)] for i in range(hidden_size)]
        w_v = [[0.1 * (i + j) for j in range(hidden_size)] for i in range(hidden_size)]
        w_o = [[0.1 * (i + j) for j in range(hidden_size)] for i in range(hidden_size)]
        blocks, _ = coordinator.build_distributed_pipeline(w_q, w_k, w_v, w_o)

        pipeline = EndToEndInferencePipeline(
            config=att_cfg,
            attention_blocks=[blocks[0]],
            vocab_size=8,
        )

        # Forward pass on prompt [1, 3]
        acts = pipeline.forward_step([1, 3], step_id="test_step")
        self.assertEqual(len(acts), 2)
        self.assertEqual(len(acts[0]), 4)

        # Next token generation
        next_tok = pipeline.generate_next_token([1, 3], step_idx=0)
        self.assertIsInstance(next_tok, int)
        self.assertTrue(0 <= next_tok < 8)


if __name__ == "__main__":
    unittest.main()
