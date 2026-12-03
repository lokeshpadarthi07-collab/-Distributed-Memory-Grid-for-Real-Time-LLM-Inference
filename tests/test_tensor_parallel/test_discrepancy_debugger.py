"""
Unit tests for AttentionDiscrepancyDebugger and multi-worker numerical validation.
"""

import unittest

from dmg.tensor_parallel.debugger import (
    AttentionDiscrepancyDebugger,
    DiscrepancyReport,
)


class TestDiscrepancyDebugger(unittest.TestCase):
    """Test suite for numerical discrepancy debugger."""

    def test_identical_tensors(self):
        debugger = AttentionDiscrepancyDebugger(atol=1e-5)
        a = [[1.0, 2.0], [3.0, 4.0]]
        b = [[1.0, 2.0], [3.0, 4.0]]

        report = debugger.analyze(a, b)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.max_absolute_error, 0.0)
        self.assertEqual(report.mean_squared_error, 0.0)
        self.assertAlmostEqual(report.cosine_similarity, 1.0)
        self.assertEqual(report.snr_db, 100.0)

    def test_small_divergence(self):
        debugger = AttentionDiscrepancyDebugger(atol=1e-3)
        # Small floating point drift
        a = [[1.0001, 2.0], [3.0, 4.0]]
        b = [[1.0, 2.0], [3.0, 4.0]]

        report = debugger.analyze(a, b)
        self.assertTrue(report.is_valid)
        self.assertAlmostEqual(report.max_absolute_error, 0.0001, places=5)
        self.assertEqual(report.worst_token_idx, 0)
        self.assertEqual(report.worst_dim_idx, 0)

    def test_large_discrepancy_rejection(self):
        debugger = AttentionDiscrepancyDebugger(atol=1e-4)
        a = [[1.5, 2.0], [3.0, 4.0]]
        b = [[1.0, 2.0], [3.0, 4.0]]

        report = debugger.analyze(a, b)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.max_absolute_error, 0.5)


if __name__ == "__main__":
    unittest.main()
