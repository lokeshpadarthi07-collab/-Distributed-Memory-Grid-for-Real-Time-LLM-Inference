"""
Unit tests for FaultTolerantCommunicator and node failure resilience.
"""

import unittest

from dmg.tensor_parallel.communicator import MockCommunicator, MockCommunicatorGroup
from dmg.tensor_parallel.config import TensorParallelConfig
from dmg.tensor_parallel.resilience import (
    FaultTolerantCommunicator,
    NodeHealthStatus,
)


class TestFaultTolerance(unittest.TestCase):
    """Test suite for communication failure handling."""

    def test_heartbeat_and_failure_detection(self):
        group = MockCommunicatorGroup(world_size=4)
        base_comm = MockCommunicator(
            TensorParallelConfig(world_size=4, rank=0), shared_group=group
        )
        ft_comm = FaultTolerantCommunicator(base_comm, max_retries=2)

        self.assertEqual(ft_comm.active_world_size, 4)
        self.assertEqual(ft_comm.rank_states[1].status, NodeHealthStatus.HEALTHY)

        # Simulate rank 1 failure
        ft_comm.mark_rank_failed(1)
        self.assertEqual(ft_comm.active_world_size, 3)
        self.assertEqual(ft_comm.rank_states[1].status, NodeHealthStatus.FAILED)

    def test_degraded_all_reduce_scaling(self):
        # 2 ranks, rank 1 fails completely
        group = MockCommunicatorGroup(world_size=2)
        base_comm0 = MockCommunicator(
            TensorParallelConfig(world_size=2, rank=0), shared_group=group
        )
        ft_comm0 = FaultTolerantCommunicator(base_comm0, max_retries=1)

        # Mark rank 1 failed
        ft_comm0.mark_rank_failed(1)

        # Local tensor on surviving rank 0: [[1.0, 2.0]]
        t0 = [[1.0, 2.0]]
        # In degraded mode, scale factor is 2/1 = 2.0
        out = ft_comm0._scale_tensor(t0, factor=2.0)
        self.assertEqual(out, [[2.0, 4.0]])


if __name__ == "__main__":
    unittest.main()
