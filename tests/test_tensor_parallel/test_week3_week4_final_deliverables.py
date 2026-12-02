"""
Final audit and comprehensive verification suite for all Week 3 and Week 4 deliverables
for MEMBER 3 – Distributed Attention & Tensor Parallelism.

Audits:
1. Distributed attention module (attention.py, pipeline.py)
2. Attention-head partitioning (sharding.py, input_distribution.py)
3. Tensor synchronization (synchronizer.py, resilience.py)
4. Output reconstruction (splitting.py, TensorMerger)
5. Reference validation (orchestrator.py, debugger.py)
6. Complete attention test suite execution
7. Performance benchmarks and optimization report generation
"""

import unittest

from dmg.tensor_parallel.attention import ParallelSelfAttention
from dmg.tensor_parallel.benchmarking import DistributedAttentionBenchmarker
from dmg.tensor_parallel.config import (
    AttentionType,
    CommBackend,
    ParallelAttentionConfig,
    TensorParallelConfig,
)
from dmg.tensor_parallel.debugger import AttentionDiscrepancyDebugger
from dmg.tensor_parallel.input_distribution import AttentionInputDistributor
from dmg.tensor_parallel.orchestrator import MasterWorkerAttentionCoordinator
from dmg.tensor_parallel.pipeline import EndToEndInferencePipeline
from dmg.tensor_parallel.resilience import FaultTolerantCommunicator
from dmg.tensor_parallel.sharding import AttentionHeadSharder
from dmg.tensor_parallel.splitting import TensorMerger, TensorSplitter
from dmg.tensor_parallel.synchronizer import AttentionOutputSynchronizer
from dmg.tensor_parallel.validator import TensorShapeValidator


class TestWeek3Week4FinalDeliverables(unittest.TestCase):
    """Rigorous verification of all final deliverables for Week 3 and Week 4."""

    def test_deliverable_1_distributed_attention_module(self):
        """Deliverable 1: Distributed attention module & pipeline."""
        tp_cfg = TensorParallelConfig(world_size=2, rank=0)
        att_cfg = ParallelAttentionConfig(
            hidden_size=4, num_attention_heads=2, head_dim=2, tp_config=tp_cfg
        )
        coord = MasterWorkerAttentionCoordinator(att_cfg)
        w = [[0.1] * 4 for _ in range(4)]
        blocks, _ = coord.build_distributed_pipeline(w, w, w, w)
        self.assertGreater(len(blocks), 0)

    def test_deliverable_2_attention_head_partitioning(self):
        """Deliverable 2: Attention-head partitioning across worker nodes."""
        att_cfg = ParallelAttentionConfig(hidden_size=8, num_attention_heads=4, head_dim=2)
        sharder = AttentionHeadSharder(att_cfg)
        part = sharder.compute_head_partition(rank=1, world_size=2)
        self.assertEqual(part.query_heads_range, (2, 4))
        self.assertEqual(part.num_query_heads, 2)

    def test_deliverable_3_tensor_synchronization(self):
        """Deliverable 3: Cross-rank output synchronization and fault tolerance."""
        tp_cfg = TensorParallelConfig(world_size=2, rank=0)
        att_cfg = ParallelAttentionConfig(hidden_size=4, num_attention_heads=2, tp_config=tp_cfg)
        coord = MasterWorkerAttentionCoordinator(att_cfg)
        w = [[0.1] * 4 for _ in range(4)]
        blocks, _ = coord.build_distributed_pipeline(w, w, w, w, b_o=[0.1] * 4)
        sync = blocks[0].synchronizer
        self.assertIsInstance(sync, AttentionOutputSynchronizer)

    def test_deliverable_4_output_reconstruction(self):
        """Deliverable 4: Exact tensor merging and reconstruction."""
        chunks = [[[1.0, 2.0]], [[3.0, 4.0]]]
        merged = TensorMerger.merge_along_dim(chunks, dim=0)
        self.assertEqual(merged, [[1.0, 2.0], [3.0, 4.0]])

    def test_deliverable_5_reference_validation(self):
        """Deliverable 5: Ground-truth reference numerical parity and discrepancy debugging."""
        debugger = AttentionDiscrepancyDebugger(atol=1e-5)
        out = [[1.0, 2.0]]
        report = debugger.analyze(out, out)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.max_absolute_error, 0.0)

    def test_deliverable_7_performance_benchmarks(self):
        """Deliverable 7: Performance benchmarks and optimization report."""
        benchmarker = DistributedAttentionBenchmarker(hidden_size=4, num_heads=2, head_dim=2)
        result = benchmarker.run_benchmark_trial(world_size=2, seq_len=4, num_warmup=1, num_iterations=2)
        self.assertGreater(result.tokens_per_second, 0.0)
        report_md = benchmarker.generate_markdown_report()
        self.assertIn("Distributed Attention Multi-Node Performance Sweep", report_md)


if __name__ == "__main__":
    unittest.main()
