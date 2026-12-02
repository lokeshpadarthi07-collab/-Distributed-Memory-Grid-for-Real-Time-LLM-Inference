import asyncio
import unittest

import grpc

from dmg.network.generated import grid_pb2, grid_pb2_grpc
from dmg.network.master_server import ControlPlaneServicer, MasterRegistry
from dmg.network.sync_manager import ClusterSyncManager
from dmg.network.worker_server import WorkerConfig, WorkerNodeClient


class TestNetworkArchitecture(unittest.IsolatedAsyncioTestCase):
    async def test_registration_sync_and_timeout_failover(self) -> None:
        registry = MasterRegistry()
        sync_manager = ClusterSyncManager(registry=registry, heartbeat_timeout_sec=0.3)

        server = grpc.aio.server()
        grid_pb2_grpc.add_ControlPlaneServicer_to_server(
            ControlPlaneServicer(registry, sync_manager),
            server,
        )
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        w0 = WorkerNodeClient(
            WorkerConfig(
                worker_id="worker-0",
                port=50051,
                master_port=port,
                heartbeat_interval_sec=0.1,
            )
        )
        w1 = WorkerNodeClient(
            WorkerConfig(
                worker_id="worker-1",
                port=50052,
                master_port=port,
                heartbeat_interval_sec=0.1,
            )
        )

        try:
            r0 = await w0.connect_and_register()
            r1 = await w1.connect_and_register()
            self.assertTrue(r0.accepted)
            self.assertTrue(r1.accepted)
            self.assertEqual(r0.assigned_rank, 0)
            self.assertEqual(r1.assigned_rank, 1)

            s0 = await w0._stub.SyncCluster(
                grid_pb2.SyncRequest(requester_id="worker-0", barrier_id="step-1")
            )
            self.assertEqual(list(s0.active_worker_ids), ["worker-0", "worker-1"])
            self.assertFalse(s0.synchronized)

            s1 = await w1._stub.SyncCluster(
                grid_pb2.SyncRequest(requester_id="worker-1", barrier_id="step-1")
            )
            self.assertTrue(s1.synchronized)

            await w0.start_heartbeats()
            await w1.start_heartbeats()
            await asyncio.sleep(0.15)
            await w1.stop()
            await asyncio.sleep(0.45)

            report = await sync_manager.check_worker_health()
            self.assertIn("worker-1", report.newly_timed_out_ids)
            self.assertEqual(report.active_worker_ids, ["worker-0"])
        finally:
            await w0.stop()
            await w1.stop()
            await server.stop(grace=1.0)


if __name__ == "__main__":
    unittest.main()