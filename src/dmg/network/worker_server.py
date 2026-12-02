from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass

import grpc

from dmg.network.generated import grid_pb2, grid_pb2_grpc


@dataclass
class WorkerConfig:
    """Configuration for a single worker node."""

    worker_id: str
    host: str = "127.0.0.1"
    port: int = 50051
    master_host: str = "127.0.0.1"
    master_port: int = 50050
    available_memory_bytes: int = 1024 * 1024 * 1024
    rank: int = -1
    world_size: int = 1
    heartbeat_interval_sec: float = 2.0


class WorkerNodeClient:
    """Asyncio gRPC client that registers a worker with the master and sends heartbeats."""

    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self._channel: grpc.aio.Channel | None = None
        self._stub: grid_pb2_grpc.ControlPlaneStub | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._running = False
        self.cluster_epoch: str = ""
        self.assigned_rank: int = config.rank

    @property
    def master_address(self) -> str:
        return f"{self.config.master_host}:{self.config.master_port}"

    async def connect_and_register(self) -> grid_pb2.RegisterResponse:
        self._channel = grpc.aio.insecure_channel(self.master_address)
        self._stub = grid_pb2_grpc.ControlPlaneStub(self._channel)

        request = grid_pb2.RegisterRequest(
            worker_id=self.config.worker_id,
            host=self.config.host,
            port=self.config.port,
            available_memory_bytes=self.config.available_memory_bytes,
            rank=self.config.rank,
            world_size=self.config.world_size,
        )
        response = await self._stub.RegisterWorker(request, timeout=5.0)
        if response.accepted:
            self.cluster_epoch = response.cluster_epoch
            self.assigned_rank = response.assigned_rank
        return response

    async def send_heartbeat(self, state: str = "READY") -> grid_pb2.HeartbeatResponse:
        if self._stub is None:
            raise RuntimeError("Worker is not connected to master")
        request = grid_pb2.HeartbeatRequest(
            worker_id=self.config.worker_id,
            state=state,
        )
        return await self._stub.Heartbeat(request, timeout=5.0)

    async def _heartbeat_loop(self) -> None:
        while self._running:
            try:
                await self.send_heartbeat(state="READY")
            except grpc.RpcError as exc:
                print(f"[{self.config.worker_id}] Heartbeat RPC error: {exc.code()}")
            await asyncio.sleep(self.config.heartbeat_interval_sec)

    async def start_heartbeats(self) -> None:
        if self._running:
            return
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def stop(self) -> None:
        self._running = False
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._heartbeat_task
            self._heartbeat_task = None
        if self._channel is not None:
            await self._channel.close()
            self._channel = None
            self._stub = None


async def run_worker_demo() -> None:
    """Connects a demo worker to the master, sends two heartbeats, and disconnects cleanly."""
    worker = WorkerNodeClient(
        WorkerConfig(worker_id="worker-0", port=50051, heartbeat_interval_sec=1.0)
    )
    reg = await worker.connect_and_register()
    print(
        f"Registered {worker.config.worker_id}: accepted={reg.accepted}, "
        f"rank={reg.assigned_rank}, epoch={reg.cluster_epoch}"
    )
    await worker.start_heartbeats()
    await asyncio.sleep(2.2)
    await worker.stop()
    print("Worker stopped cleanly.")


if __name__ == "__main__":
    asyncio.run(run_worker_demo())