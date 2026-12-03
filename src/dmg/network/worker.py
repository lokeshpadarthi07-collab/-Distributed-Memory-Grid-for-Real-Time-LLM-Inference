"""
Asyncio Worker Server Node with Auto-Registration, Periodic Heartbeats,
Barrier Synchronization, and Automatic Reconnection (Member 1).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Dict, Optional

from dmg.core.exceptions import NetworkError
from dmg.core.logging_config import get_logger
from dmg.network.grpc_transport import AsyncRPCClient, AsyncRPCServer
from dmg.network.protocol import RPCMethod, WorkerStatus

logger = get_logger("dmg.network.worker")

OperationHandler = Callable[[int, Dict[str, Any]], Awaitable[Dict[str, Any]]]


class WorkerServer:
    """
    Distributed Worker Node server that:
    1. Exposes an Asyncio RPC endpoint for Master-dispatched tasks.
    2. Registers with `MasterServer` and sends periodic liveness heartbeats.
    3. Automatically reconnects if the Master requests reconnection or restarts.
    4. Executes registered Attention (Member 3), FFN (Member 4), or custom operations.
    """

    def __init__(
        self,
        node_id: str,
        rank: int,
        world_size: int,
        master_host: str,
        master_port: int,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        heartbeat_interval_seconds: float = 1.0,
        memory_capacity_bytes: int = 4 * 1024 * 1024 * 1024,
    ) -> None:
        self.node_id = node_id
        self.rank = rank
        self.world_size = world_size
        self.master_host = master_host
        self.master_port = master_port
        self.host = host
        self.port = port
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.memory_capacity_bytes = memory_capacity_bytes

        self.rpc_server = AsyncRPCServer(host=host, port=port)
        self.rpc_client = AsyncRPCClient(timeout_seconds=10.0)
        self._operation_handlers: Dict[str, OperationHandler] = {}
        self._active_tasks = 0
        self._heartbeat_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self.session_token: str = ""

        # Default built-in operations
        self.register_operation("PING", self._op_ping)
        self.register_operation("ECHO", self._op_echo)

        self.rpc_server.register_method(
            RPCMethod.EXECUTE_TASK.value, self._rpc_execute_task
        )

    @property
    def bound_port(self) -> int:
        return self.rpc_server.bound_port

    def register_operation(self, operation: str, handler: OperationHandler) -> None:
        """Register an async computation handler (e.g., ATTENTION_FORWARD, FFN_FORWARD)."""
        self._operation_handlers[operation] = handler

    async def start(self) -> int:
        """Start the worker RPC server, register with Master, and begin heartbeats."""
        port = await self.rpc_server.start()
        self._running = True
        await self.register_with_master()
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        return port

    async def stop(self) -> None:
        """Stop heartbeats and shut down the worker RPC server."""
        self._running = False
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None
        await self.rpc_server.stop()

    async def register_with_master(self) -> Dict[str, Any]:
        """Perform registration handshake with `MasterServer`."""
        resp = await self.rpc_client.call(
            self.master_host,
            self.master_port,
            RPCMethod.REGISTER_WORKER.value,
            {
                "node_id": self.node_id,
                "host": self.host,
                "port": self.bound_port,
                "rank": self.rank,
                "world_size": self.world_size,
                "memory_capacity_bytes": self.memory_capacity_bytes,
                "capabilities": {"operations": sorted(self._operation_handlers.keys())},
            },
        )
        self.session_token = str(resp.get("session_token", ""))
        return resp

    async def barrier_sync(self, barrier_id: str, timeout: float = 10.0) -> bool:
        """Synchronize this worker with all peer workers via Master's barrier RPC."""
        resp = await self.rpc_client.call(
            self.master_host,
            self.master_port,
            RPCMethod.BARRIER_SYNC.value,
            {
                "barrier_id": barrier_id,
                "node_id": self.node_id,
                "rank": self.rank,
                "expected_participants": self.world_size,
                "timeout": timeout,
            },
            timeout=timeout + 2.0,
        )
        return bool(resp.get("released", False))

    async def _heartbeat_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self.heartbeat_interval_seconds)
                status = (
                    WorkerStatus.BUSY if self._active_tasks > 0 else WorkerStatus.ACTIVE
                )
                resp = await self.rpc_client.call(
                    self.master_host,
                    self.master_port,
                    RPCMethod.HEARTBEAT.value,
                    {
                        "node_id": self.node_id,
                        "status": status.value,
                        "active_tasks": self._active_tasks,
                        "memory_utilization": 0.25,
                        "timestamp": time.time(),
                    },
                )
                if resp.get("directive") == "RECONNECT":
                    await self.register_with_master()
            except asyncio.CancelledError:
                break
            except NetworkError:
                # Master temporarily unreachable; attempt reconnection on next tick
                try:
                    await self.register_with_master()
                except Exception:
                    pass
            except Exception as exc:
                logger.error("Worker heartbeat error on %s: %s", self.node_id, exc)

    async def _rpc_execute_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        task_id = str(payload["task_id"])
        operation = str(payload["operation"])
        layer_idx = int(payload.get("layer_idx", 0))
        task_payload = payload.get("payload", {})

        handler = self._operation_handlers.get(operation)
        if handler is None:
            raise NetworkError(
                f"Worker '{self.node_id}' does not support operation '{operation}'"
            )

        self._active_tasks += 1
        t0 = time.perf_counter()
        try:
            outputs = await handler(layer_idx, task_payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "task_id": task_id,
                "success": True,
                "outputs": outputs,
                "execution_time_ms": elapsed_ms,
                "error_message": "",
            }
        finally:
            self._active_tasks = max(0, self._active_tasks - 1)

    async def _op_ping(self, layer_idx: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {"pong": True, "node_id": self.node_id, "rank": self.rank}

    async def _op_echo(self, layer_idx: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {"node_id": self.node_id, "rank": self.rank, "echo": payload}
