"""
Asyncio Master Server & Distributed Cluster Coordinator (Member 1).

Manages worker registration, heartbeat monitoring, distributed barrier synchronization,
task scheduling, failure detection, and automatic task reassignment/recovery.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from dmg.core.exceptions import NetworkError, TaskExecutionError, WorkerUnavailableError
from dmg.core.logging_config import get_logger
from dmg.network.grpc_transport import AsyncRPCClient, AsyncRPCServer
from dmg.network.protocol import (
    DistributedTask,
    HeartbeatMessage,
    RPCMethod,
    TaskResult,
    WorkerStatus,
)
from dmg.network.registry import WorkerRegistry
from dmg.network.scheduler import TaskScheduler

logger = get_logger("dmg.network.master")


@dataclass
class _BarrierState:
    expected: int
    arrived: Set[str] = field(default_factory=set)
    event: asyncio.Event = field(default_factory=asyncio.Event)


class MasterServer:
    """
    Asyncio Master Coordinator Server for the Distributed Memory Grid.
    Provides gRPC-compatible endpoints for workers and dispatches distributed
    attention/FFN compute tasks with fault tolerance and automatic failover.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        heartbeat_timeout_seconds: float = 5.0,
        health_check_interval_seconds: float = 1.0,
        rpc_timeout_seconds: float = 10.0,
    ) -> None:
        self.host = host
        self.port = port
        self.registry = WorkerRegistry(heartbeat_timeout_seconds=heartbeat_timeout_seconds)
        self.scheduler = TaskScheduler(self.registry)
        self.rpc_server = AsyncRPCServer(host=host, port=port)
        self.rpc_client = AsyncRPCClient(timeout_seconds=rpc_timeout_seconds)
        self.health_check_interval_seconds = health_check_interval_seconds

        self._barriers: Dict[str, _BarrierState] = {}
        self._barrier_lock = asyncio.Lock()
        self._health_task: Optional[asyncio.Task[None]] = None
        self._running = False

        # Bind RPC handlers
        self.rpc_server.register_method(
            RPCMethod.REGISTER_WORKER.value, self._rpc_register_worker
        )
        self.rpc_server.register_method(
            RPCMethod.HEARTBEAT.value, self._rpc_heartbeat
        )
        self.rpc_server.register_method(
            RPCMethod.BARRIER_SYNC.value, self._rpc_barrier_sync
        )

    @property
    def bound_port(self) -> int:
        return self.rpc_server.bound_port

    async def start(self) -> int:
        """Start the Master RPC server and background worker health monitor."""
        port = await self.rpc_server.start()
        self._running = True
        self._health_task = asyncio.create_task(self._health_monitor_loop())
        logger.info(
            "MasterServer started",
            extra={"extra_fields": {"host": self.host, "port": port}},
        )
        return port

    async def stop(self) -> None:
        """Stop the health monitor and Master RPC server."""
        self._running = False
        if self._health_task is not None:
            self._health_task.cancel()
            try:
                await self._health_task
            except asyncio.CancelledError:
                pass
            self._health_task = None
        await self.rpc_server.stop()
        logger.info("MasterServer stopped")

    async def _health_monitor_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self.health_check_interval_seconds)
                await self.registry.check_health()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Health monitor error: %s", exc)

    async def _rpc_register_worker(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        record = await self.registry.register(
            node_id=str(payload["node_id"]),
            host=str(payload["host"]),
            port=int(payload["port"]),
            rank=int(payload["rank"]),
            world_size=int(payload["world_size"]),
            memory_capacity_bytes=int(payload.get("memory_capacity_bytes", 0)),
            capabilities=payload.get("capabilities"),
        )
        return {
            "accepted": True,
            "session_token": record.session_token,
            "assigned_rank": record.rank,
            "message": "Registered successfully",
        }

    async def _rpc_heartbeat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        status_str = payload.get("status", WorkerStatus.ACTIVE.value)
        status = WorkerStatus(status_str)
        hb = HeartbeatMessage(
            node_id=str(payload["node_id"]),
            status=status,
            active_tasks=int(payload.get("active_tasks", 0)),
            memory_utilization=float(payload.get("memory_utilization", 0.0)),
            timestamp=float(payload.get("timestamp", time.time())),
        )
        ack = await self.registry.record_heartbeat(hb)
        return {
            "acknowledged": ack,
            "master_timestamp": time.time(),
            "directive": "CONTINUE" if ack else "RECONNECT",
        }

    async def _rpc_barrier_sync(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        barrier_id = str(payload["barrier_id"])
        node_id = str(payload["node_id"])
        expected = int(payload["expected_participants"])
        timeout = float(payload.get("timeout", 10.0))

        async with self._barrier_lock:
            state = self._barriers.get(barrier_id)
            if state is None:
                state = _BarrierState(expected=expected)
                self._barriers[barrier_id] = state
            state.arrived.add(node_id)
            if len(state.arrived) >= state.expected:
                state.event.set()

        try:
            await asyncio.wait_for(state.event.wait(), timeout=timeout)
            return {
                "barrier_id": barrier_id,
                "released": True,
                "participants_arrived": len(state.arrived),
            }
        except asyncio.TimeoutError:
            return {
                "barrier_id": barrier_id,
                "released": False,
                "participants_arrived": len(state.arrived),
            }

    async def dispatch_task(self, task: DistributedTask) -> TaskResult:
        """
        Dispatch a `DistributedTask` to a healthy worker node with automatic
        failure detection and task reassignment on connection or worker failure.
        """
        excluded_nodes: Set[str] = set()
        last_error = ""

        for attempt in range(task.max_retries + 1):
            task.attempts = attempt + 1
            worker = await self.scheduler.select_worker(task, exclude_nodes=excluded_nodes)
            task.assigned_node_id = worker.node_id
            self.scheduler.track_dispatch(
                task.task_id, worker.node_id, is_retry=(attempt > 0)
            )
            await self.registry.mark_task_started(worker.node_id)

            try:
                resp = await self.rpc_client.call(
                    worker.host,
                    worker.port,
                    RPCMethod.EXECUTE_TASK.value,
                    {
                        "task_id": task.task_id,
                        "request_id": task.request_id,
                        "operation": task.operation,
                        "layer_idx": task.layer_idx,
                        "payload": task.payload,
                    },
                )
                await self.registry.mark_task_finished(worker.node_id, success=True)
                self.scheduler.track_completion(task.task_id, success=True)
                return TaskResult(
                    task_id=task.task_id,
                    node_id=worker.node_id,
                    success=bool(resp.get("success", True)),
                    outputs=resp.get("outputs", {}),
                    execution_time_ms=float(resp.get("execution_time_ms", 0.0)),
                    error_message=str(resp.get("error_message", "")),
                )
            except NetworkError as exc:
                last_error = str(exc)
                await self.registry.mark_task_finished(worker.node_id, success=False)
                await self.registry.mark_status(worker.node_id, WorkerStatus.FAILED)
                excluded_nodes.add(worker.node_id)
                logger.warning(
                    "Worker failed during task execution; reassigning task",
                    extra={
                        "extra_fields": {
                            "task_id": task.task_id,
                            "failed_node": worker.node_id,
                            "attempt": attempt + 1,
                        }
                    },
                )

        self.scheduler.track_completion(task.task_id, success=False)
        raise TaskExecutionError(
            f"Task '{task.task_id}' failed after {task.max_retries + 1} attempts: {last_error}"
        )

    async def broadcast_and_gather(
        self,
        request_id: str,
        operation: str,
        layer_idx: int,
        per_rank_payloads: Dict[int, Dict[str, Any]],
    ) -> Dict[int, TaskResult]:
        """
        Concurrently dispatch rank-specific tasks (e.g. Attention or FFN layer
        across worker ranks `0..world_size-1`) and synchronize all outputs.
        """
        tasks = [
            DistributedTask(
                task_id=f"{request_id}-{operation}-L{layer_idx}-R{rank}-{uuid.uuid4().hex[:6]}",
                request_id=request_id,
                operation=operation,
                layer_idx=layer_idx,
                target_rank=rank,
                payload=payload,
            )
            for rank, payload in per_rank_payloads.items()
        ]
        results = await asyncio.gather(*(self.dispatch_task(t) for t in tasks))
        return {
            rank: res for rank, res in zip(per_rank_payloads.keys(), results)
        }

    async def get_cluster_status(self) -> Dict[str, Any]:
        """Return a structured cluster overview for Member 6's `/status` endpoint."""
        workers = await self.registry.list_workers(only_healthy=False)
        healthy_count = sum(
            1 for w in workers if w.status in (WorkerStatus.ACTIVE, WorkerStatus.BUSY)
        )
        return {
            "master_host": self.host,
            "master_port": self.bound_port,
            "total_workers": len(workers),
            "healthy_workers": healthy_count,
            "tasks_in_flight": len(self.scheduler.state.in_flight),
            "tasks_completed": self.scheduler.state.completed_count,
            "tasks_reassigned": self.scheduler.state.reassigned_count,
            "tasks_failed": self.scheduler.state.failed_count,
            "workers": [w.to_dict() for w in workers],
        }
