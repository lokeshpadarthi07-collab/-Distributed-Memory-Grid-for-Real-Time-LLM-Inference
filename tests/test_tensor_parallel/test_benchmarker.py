"""
Unit tests for DistributedAttentionBenchmarker and performance reporting.
"""

import unittest

from dmg.tensor_parallel.benchmarking import (
    BenchmarkResult,
    DistributedAttentionBenchmarker,
)


class TestBenchmarker(unittest.TestCase):
    """Test suite for distributed attention benchmarker."""

    def test_benchmark_trial_and_report_generation(self):
        # Hidden size 4, 2 heads, head_dim 2
        benchmarker = DistributedAttentionBenchmarker(hidden_size=4, num_heads=2, head_dim=2)

        res1 = benchmarker.run_benchmark_trial(
            world_size=1, seq_len=4, num_warmup=1, num_iterations=2
        )
        self.assertEqual(res1.world_size, 1)
        self.assertGreater(res1.tokens_per_second, 0.0)

        res2 = benchmarker.run_benchmark_trial(
            world_size=2, seq_len=4, num_warmup=1, num_iterations=2
        )
        self.assertEqual(res2.world_size, 2)

        md = benchmarker.generate_markdown_report()
        self.assertIn("Distributed Attention Multi-Node Performance Sweep", md)
        self.assertIn("| **1** |", md)
        self.assertIn("| **2** |", md)


if __name__ == "__main__":
    unittest.main()
