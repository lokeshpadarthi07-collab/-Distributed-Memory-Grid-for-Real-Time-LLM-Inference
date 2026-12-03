"""
Worker Discovery, Registration Registry, and Heartbeat Health Monitoring (Member 1).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Dict, List, Optional

from dmg.core.exceptions import WorkerRegistrationError
from dmg.core.logging_config import get_logger
from dmg.network.protocol import HeartbeatMessage, WorkerRecord, WorkerStatus

logger = get_logger("dmg.network.registry")


class WorkerRegistry:
    """
    Maintains authoritative state for all worker nodes in the Distributed Memory Grid:
    - Discovery & registration (including transparent reconnection with session renewal)
    - Status lifecycle (`Active`, `Busy`, `Failed`, `Disconnected`)
    - Heartbeat TTL health monitoring & automatic timeout detection
    """

    def __init__(self, heartbeat_timeout_seconds: float = 5.0) -> None:
        self.heartbeat_timeout_seconds = heartbeat_timeout_seconds
        self._workers: Dict[str, WorkerRecord] = {}
        self._lock = asyncio.Lock()

    async def register(
        self,
        node_id: str,
        host: str,
        port: int,
        rank: int,
        world_size: int,
        *,
        memory_capacity_bytes: int = 0,
        capabilities: Optional[Dict[str, Any]] = None,
    ) -> WorkerRecord:
        """Register a new worker or recover/reconnect an existing worker node."""
        if not node_id or port <= 0 or rank < 0 or world_size <= 0 or rank >= world_size:
            raise WorkerRegistrationError(
                f"Invalid registration parameters: node_id={node_id}, port={port}, "
                f"rank={rank}, world_size={world_size}"
            )

        async with self._lock:
            now = time.time()
            token = uuid.uuid4().hex
            existing = self._workers.get(node_id)
            if existing is not None:
                # Reconnection / recovery path
                existing.host = host
                existing.port = port
                existing.rank = rank
                existing.world_size = world_size
                existing.status = WorkerStatus.ACTIVE
                existing.last_heartbeat = now
                existing.session_token = token
                existing.active_tasks = 0
                if memory_capacity_bytes > 0:
                    existing.memory_capacity_bytes = memory_capacity_bytes
                if capabilities:
                    existing.capabilities.update(capabilities)
                logger.info(
                    "Worker reconnected",
                    extra={"extra_fields": {"node_id": node_id, "rank": rank, "port": port}},
                )
                return existing

            record = WorkerRecord(
                node_id=node_id,
                host=host,
                port=port,
                rank=rank,
                world_size=world_size,
                status=WorkerStatus.ACTIVE,
                memory_capacity_bytes=memory_capacity_bytes,
                registered_at=now,
                last_heartbeat=now,
                session_token=token,
                capabilities=dict(capabilities or {}),
            )
            self._workers[node_id] = record
            logger.info(
                "Worker registered",
                extra={"extra_fields": {"node_id": node_id, "rank": rank, "port": port}},
            )
            return record

    async def record_heartbeat(self, hb: HeartbeatMessage) -> bool:
        """Update liveness timestamp and resource metrics for a registered worker."""
        async with self._lock:
            record = self._workers.get(hb.node_id)
            if record is None:
                return False
            record.last_heartbeat = hb.timestamp or time.time()
            record.active_tasks = hb.active_tasks
            record.memory_utilization = hb.memory_utilization
            # Recover worker if it was previously disconnected/failed and sends a healthy heartbeat
            if record.status in (WorkerStatus.DISCONNECTED, WorkerStatus.FAILED):
                record.status = WorkerStatus.ACTIVE
            elif hb.status in (WorkerStatus.ACTIVE, WorkerStatus.BUSY):
                record.status = hb.status
            return True

    async def mark_status(self, node_id: str, status: WorkerStatus) -> None:
        """Explicitly transition a worker's lifecycle status."""
        async with self._lock:
            record = self._workers.get(node_id)
            if record is not None:
                record.status = status

    async def mark_task_started(self, node_id: str) -> None:
        async with self._lock:
            record = self._workers.get(node_id)
            if record is not None:
                record.active_tasks += 1
                if record.status == WorkerStatus.ACTIVE:
                    record.status = WorkerStatus.BUSY

    async def mark_task_finished(self, node_id: str, *, success: bool) -> None:
        async with self._lock:
            record = self._workers.get(node_id)
            if record is not None:
                record.active_tasks = max(0, record.active_tasks - 1)
                if success:
                    record.completed_tasks += 1
                else:
                    record.failed_tasks += 1
                if record.active_tasks == 0 and record.status == WorkerStatus.BUSY:
                    record.status = WorkerStatus.ACTIVE

    async def check_health(self, now: Optional[float] = None) -> List[str]:
        """
        Sweep all registered workers and transition any worker whose heartbeat
        exceeded `heartbeat_timeout_seconds` to `WorkerStatus.DISCONNECTED`.
        Returns the list of newly timed-out `node_id`s.
        """
        check_time = now if now is not None else time.time()
        timed_out: List[str] = []
        async with self._lock:
            for node_id, record in self._workers.items():
                if record.status in (WorkerStatus.ACTIVE, WorkerStatus.BUSY):
                    if (check_time - record.last_heartbeat) > self.heartbeat_timeout_seconds:
                        record.status = WorkerStatus.DISCONNECTED
                        timed_out.append(node_id)
                        logger.warning(
                            "Worker heartbeat timed out",
                            extra={"extra_fields": {"node_id": node_id, "rank": record.rank}},
                        )
        return timed_out

    async def get_worker(self, node_id: str) -> Optional[WorkerRecord]:
        async with self._lock:
            return self._workers.get(node_id)

    async def list_workers(
        self, *, only_healthy: bool = False
    ) -> List[WorkerRecord]:
        """Return registered workers sorted by rank."""
        async with self._lock:
            workers = list(self._workers.values())
            if only_healthy:
                workers = [
                    w for w in workers if w.status in (WorkerStatus.ACTIVE, WorkerStatus.BUSY)
                ]
            return sorted(workers, key=lambda w: (w.rank, w.node_id))

    async def find_by_rank(
        self, rank: int, *, exclude_nodes: Optional[set[str]] = None
    ) -> Optional[WorkerRecord]:
        """Find a healthy worker assigned to `rank`, optionally excluding failed nodes."""
        excluded = exclude_nodes or set()
        async with self._lock:
            candidates = [
                w
                for w in self._workers.values()
                if w.rank == rank
                and w.node_id not in excluded
                and w.status in (WorkerStatus.ACTIVE, WorkerStatus.BUSY)
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda w: (w.active_tasks, w.memory_utilization))
            return candidates[0]

    async def deregister(self, node_id: str) -> bool:
        async with self._lock:
            return self._workers.pop(node_id, None) is not None
