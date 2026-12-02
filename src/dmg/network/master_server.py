from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List

import grpc

from dmg.network.generated import grid_pb2, grid_pb2_grpc

try:
    from dmg.core.interfaces import WorkerShardTarget
except ImportError:  # pragma: no cover - fallback when core interfaces are absent
    @dataclass
    class WorkerShardTarget:  # type: ignore[no-redef]
        node_id: str
        rank: int
        world_size: int
        host: str
        port: int
        metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkerRecord:
    """Stores runtime state for a registered worker node."""

    worker_id: str
    host: str
    port: int
    available_memory_bytes: int
    rank: int
    world_size: int
    state: str = "READY"
    last_seen: float = field(default_factory=time.monotonic)

    def to_shard_target(self) -> WorkerShardTarget:
        """Converts this worker record into a WorkerShardTarget for downstream consumers."""
        effective_world_size = max(self.world_size, self.rank + 1, 1)
        return WorkerShardTarget(
            node_id=self.worker_id,
            rank=self.rank,
            world_size=effective_world_size,
            host=self.host,
            port=self.port,
            metadata={
                "available_memory_bytes": self.available_memory_bytes,
                "state": self.state,
            },
        )


class MasterRegistry:
    """Task-safe in-memory registry of worker nodes."""

    def __init__(self) -> None:
        self._workers: Dict[str, WorkerRecord] = {}
        self._lock = asyncio.Lock()
        self.cluster_epoch: str = str(uuid.uuid4())

    async def register_worker(self, record: WorkerRecord) -> int:
        async with self._lock:
            assigned_rank = record.rank if record.rank >= 0 else len(self._workers)
            record.rank = assigned_rank
            record.last_seen = time.monotonic()
            self._workers[record.worker_id] = record
            return assigned_rank

    async def record_heartbeat(self, worker_id: str, state: str) -> bool:
        async with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                return False
            worker.state = state or "READY"
            worker.last_seen = time.monotonic()
            return True

    async def get_active_worker_ids(self) -> List[str]:
        async with self._lock:
            return [
                worker_id
                for worker_id, worker in self._workers.items()
                if worker.state != "OFFLINE"
            ]

    async def get_active_shard_targets(self) -> List[WorkerShardTarget]:
        """Returns WorkerShardTarget entries for all non-offline workers."""
        async with self._lock:
            return [
                worker.to_shard_target()
                for worker in self._workers.values()
                if worker.state != "OFFLINE"
            ]


class ControlPlaneServicer(grid_pb2_grpc.ControlPlaneServicer):
    """Asyncio gRPC service implementation for master-worker coordination."""

    def __init__(self, registry: MasterRegistry, sync_manager: "ClusterSyncManager") -> None:
        self._registry = registry
        self._sync_manager = sync_manager

    async def RegisterWorker(
        self,
        request: grid_pb2.RegisterRequest,
        context: grpc.aio.ServicerContext,
    ) -> grid_pb2.RegisterResponse:
        if not request.worker_id or request.port <= 0:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "worker_id and a valid positive port are required",
            )

        record = WorkerRecord(
            worker_id=request.worker_id,
            host=request.host or "127.0.0.1",
            port=request.port,
            available_memory_bytes=request.available_memory_bytes,
            rank=request.rank,
            world_size=request.world_size,
            state="READY",
        )
        assigned_rank = await self._registry.register_worker(record)
        print(f"[Master] Registered {request.worker_id} (rank={assigned_rank})")
        return grid_pb2.RegisterResponse(
            accepted=True,
            cluster_epoch=self._registry.cluster_epoch,
            assigned_rank=assigned_rank,
        )

    async def Heartbeat(
        self,
        request: grid_pb2.HeartbeatRequest,
        context: grpc.aio.ServicerContext,
    ) -> grid_pb2.HeartbeatResponse:
        ok = await self._registry.record_heartbeat(request.worker_id, request.state)
        now_ms = int(time.time() * 1000)
        return grid_pb2.HeartbeatResponse(ok=ok, server_timestamp_ms=now_ms)

    async def SyncCluster(
        self,
        request: grid_pb2.SyncRequest,
        context: grpc.aio.ServicerContext,
    ) -> grid_pb2.SyncResponse:
        synced, active_ids = await self._sync_manager.record_barrier_checkin(
            barrier_id=request.barrier_id or "default",
            requester_id=request.requester_id,
        )
        return grid_pb2.SyncResponse(
            synchronized=synced,
            active_worker_ids=active_ids,
        )


async def _monitor_worker_health(
    sync_manager: "ClusterSyncManager",
    interval_sec: float = 2.0,
) -> None:
    """Periodically checks worker heartbeats and flags unresponsive workers."""
    while True:
        await asyncio.sleep(interval_sec)
        report = await sync_manager.check_worker_health()
        for dead_id in report.newly_timed_out_ids:
            print(f"[Master] Worker timed out and marked OFFLINE: {dead_id}")


async def serve_master(host: str = "127.0.0.1", port: int = 50050) -> None:
    """Starts the asyncio gRPC master server and background health monitor."""
    from dmg.network.sync_manager import ClusterSyncManager

    registry = MasterRegistry()
    sync_manager = ClusterSyncManager(registry=registry, heartbeat_timeout_sec=5.0)
    server = grpc.aio.server()
    grid_pb2_grpc.add_ControlPlaneServicer_to_server(
        ControlPlaneServicer(registry, sync_manager),
        server,
    )
    listen_addr = f"{host}:{port}"
    server.add_insecure_port(listen_addr)
    await server.start()
    monitor_task = asyncio.create_task(_monitor_worker_health(sync_manager))
    print(f"Master server listening on {listen_addr}")
    try:
        await server.wait_for_termination()
    finally:
        monitor_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor_task
        await server.stop(grace=2.0)


if __name__ == "__main__":
    asyncio.run(serve_master())