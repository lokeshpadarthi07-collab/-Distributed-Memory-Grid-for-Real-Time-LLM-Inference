import asyncio
import unittest

import grpc

from dmg.network.generated import grid_pb2, grid_pb2_grpc
from dmg.network.master_server import ControlPlaneServicer, MasterRegistry, WorkerRecord
from dmg.network.sync_manager import ClusterSyncManager
from dmg.network.task_scheduler import TaskScheduler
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
            self.assertIn("worker-1", report.newly_failed_ids)
            self.assertEqual(report.active_worker_ids, ["worker-0"])
        finally:
            await w0.stop()
            await w1.stop()
            await server.stop(grace=1.0)

    async def test_task_scheduling_and_reassignment_on_failure(self) -> None:
        registry = MasterRegistry()
        await registry.register_worker(
            WorkerRecord(
                worker_id="worker-a",
                host="127.0.0.1",
                port=50061,
                available_memory_bytes=8_000_000_000,
                rank=0,
                world_size=2,
            )
        )
        await registry.register_worker(
            WorkerRecord(
                worker_id="worker-b",
                host="127.0.0.1",
                port=50062,
                available_memory_bytes=4_000_000_000,
                rank=1,
                world_size=2,
            )
        )

        scheduler = TaskScheduler(registry=registry)
        task = await scheduler.submit_task(payload={"prompt": "hello grid"}, task_id="req-1")
        self.assertEqual(task.assigned_worker_id, "worker-a")
        self.assertEqual(task.status, "RUNNING")

        worker_a = await registry.get_worker("worker-a")
        assert worker_a is not None
        self.assertEqual(worker_a.state, "BUSY")

        reassigned_tasks = await scheduler.reassign_worker_tasks("worker-a")
        self.assertEqual(len(reassigned_tasks), 1)
        self.assertEqual(reassigned_tasks[0].task_id, "req-1")
        self.assertEqual(reassigned_tasks[0].assigned_worker_id, "worker-b")
        self.assertEqual(reassigned_tasks[0].attempts, 2)

        completed = await scheduler.complete_task("req-1")
        self.assertTrue(completed)
        worker_b = await registry.get_worker("worker-b")
        assert worker_b is not None
        self.assertEqual(worker_b.state, "ACTIVE")

    async def test_reconnection_recovery_and_concurrent_scheduling(self) -> None:
        registry = MasterRegistry()
        sync_manager = ClusterSyncManager(registry=registry, heartbeat_timeout_sec=1.0)
        scheduler = TaskScheduler(registry=registry)

        for idx, mem in enumerate([8_000_000_000, 6_000_000_000, 4_000_000_000]):
            await registry.register_worker(
                WorkerRecord(
                    worker_id=f"node-{idx}",
                    host="127.0.0.1",
                    port=50100 + idx,
                    available_memory_bytes=mem,
                    rank=idx,
                    world_size=3,
                )
            )

        # Simulate clean disconnect and reconnection recovery on node-2
        disconnected = await sync_manager.mark_worker_disconnected("node-2")
        self.assertTrue(disconnected)
        node2_before = await registry.get_worker("node-2")
        assert node2_before is not None
        self.assertEqual(node2_before.state, "DISCONNECTED")

        re_rank = await registry.register_worker(
            WorkerRecord(
                worker_id="node-2",
                host="127.0.0.1",
                port=50102,
                available_memory_bytes=7_500_000_000,
                rank=2,
                world_size=3,
            )
        )
        self.assertEqual(re_rank, 2)
        node2_after = await registry.get_worker("node-2")
        assert node2_after is not None
        self.assertEqual(node2_after.state, "ACTIVE")
        self.assertEqual(node2_after.reconnect_count, 1)

        # Submit multiple tasks concurrently
        tasks = await asyncio.gather(
            *[
                scheduler.submit_task(payload={"seq": i}, task_id=f"conc-{i}")
                for i in range(3)
            ]
        )
        assigned_ids = {t.assigned_worker_id for t in tasks}
        self.assertEqual(assigned_ids, {"node-0", "node-1", "node-2"})
        self.assertTrue(all(t.status == "RUNNING" for t in tasks))

        targets = await registry.get_active_shard_targets()
        self.assertEqual(len(targets), 3)

        for t in tasks:
            self.assertTrue(await scheduler.complete_task(t.task_id))


if __name__ == "__main__":
    unittest.main()
