"""
Unit & Integration Tests for Member 1 – Master-Worker Network Architecture,
Worker Registration, Heartbeat Monitoring, Barrier Synchronization,
Worker Failure Detection, Task Reassignment, and Reconnection.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from dmg.core.exceptions import WorkerUnavailableError
from dmg.network import (
    DistributedTask,
    MasterServer,
    WorkerServer,
    WorkerStatus,
)


def test_master_worker_registration_heartbeat_and_barrier() -> None:
    async def _run() -> None:
        master = MasterServer(
            host="127.0.0.1",
            port=0,
            heartbeat_timeout_seconds=3.0,
            health_check_interval_seconds=0.5,
        )
        port = await master.start()

        w0 = WorkerServer(
            node_id="worker-0",
            rank=0,
            world_size=2,
            master_host="127.0.0.1",
            master_port=port,
            heartbeat_interval_seconds=0.2,
        )
        w1 = WorkerServer(
            node_id="worker-1",
            rank=1,
            world_size=2,
            master_host="127.0.0.1",
            master_port=port,
            heartbeat_interval_seconds=0.2,
        )

        try:
            await w0.start()
            await w1.start()

            workers = await master.registry.list_workers(only_healthy=True)
            assert len(workers) == 2
            assert [w.node_id for w in workers] == ["worker-0", "worker-1"]
            assert all(w.status == WorkerStatus.ACTIVE for w in workers)

            # Distributed barrier synchronization across both workers
            b0, b1 = await asyncio.gather(
                w0.barrier_sync("step-1-barrier"),
                w1.barrier_sync("step-1-barrier"),
            )
            assert b0 is True and b1 is True

            # Verify tensor roundtrip over Asyncio binary RPC
            arr = np.arange(16, dtype=np.float32).reshape(4, 4)
            results = await master.broadcast_and_gather(
                request_id="req-sync",
                operation="ECHO",
                layer_idx=0,
                per_rank_payloads={0: {"tensor": arr}, 1: {"tensor": arr * 2}},
            )
            assert np.array_equal(results[0].outputs["echo"]["tensor"], arr)
            assert np.array_equal(results[1].outputs["echo"]["tensor"], arr * 2)
        finally:
            await w0.stop()
            await w1.stop()
            await master.stop()

    asyncio.run(_run())


def test_worker_failure_detection_reassignment_and_reconnection() -> None:
    async def _run() -> None:
        master = MasterServer(
            host="127.0.0.1",
            port=0,
            heartbeat_timeout_seconds=0.4,
            health_check_interval_seconds=0.15,
            rpc_timeout_seconds=2.0,
        )
        port = await master.start()

        w0 = WorkerServer(
            node_id="worker-0",
            rank=0,
            world_size=2,
            master_host="127.0.0.1",
            master_port=port,
            heartbeat_interval_seconds=0.15,
        )
        w1 = WorkerServer(
            node_id="worker-1",
            rank=1,
            world_size=2,
            master_host="127.0.0.1",
            master_port=port,
            heartbeat_interval_seconds=0.15,
        )

        try:
            await w0.start()
            await w1.start()

            # Simulate sudden failure of worker-0
            await w0.stop()

            # Dispatch task targeting rank 0 -> Master detects failure & reassigns to healthy worker-1
            task = DistributedTask(
                task_id="failover-task-1",
                request_id="req-failover",
                operation="PING",
                target_rank=0,
            )
            result = await master.dispatch_task(task)
            assert result.success is True
            assert result.node_id == "worker-1"
            assert master.scheduler.state.reassigned_count >= 1

            failed_rec = await master.registry.get_worker("worker-0")
            assert failed_rec is not None
            assert failed_rec.status == WorkerStatus.FAILED

            # Simulate worker-0 recovery / reconnection
            await w0.start()
            recovered_rec = await master.registry.get_worker("worker-0")
            assert recovered_rec is not None
            assert recovered_rec.status == WorkerStatus.ACTIVE

            # Verify heartbeat timeout detection directly
            recovered_rec.last_heartbeat = time.time() - 5.0
            timed_out = await master.registry.check_health()
            assert "worker-0" in timed_out
        finally:
            await w0.stop()
            await w1.stop()
            await master.stop()

    asyncio.run(_run())


def test_no_healthy_workers_raises_unavailable() -> None:
    async def _run() -> None:
        master = MasterServer(host="127.0.0.1", port=0)
        await master.start()
        try:
            task = DistributedTask(task_id="t-1", request_id="r-1", operation="PING")
            with pytest.raises(WorkerUnavailableError):
                await master.dispatch_task(task)
        finally:
            await master.stop()

    asyncio.run(_run())
