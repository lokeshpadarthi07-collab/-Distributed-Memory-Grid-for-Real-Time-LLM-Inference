from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Dict, List, Set

from dmg.network.master_server import MasterRegistry, WorkerRecord


@dataclass
class ClusterHealthReport:
    """Snapshot of active and offline workers after a health check."""

    active_worker_ids: List[str]
    newly_timed_out_ids: List[str]


class ClusterSyncManager:
    """Coordinates worker heartbeats, failure detection, and cluster sync barriers."""

    def __init__(
        self,
        registry: MasterRegistry,
        heartbeat_timeout_sec: float = 6.0,
    ) -> None:
        self._registry = registry
        self._heartbeat_timeout_sec = heartbeat_timeout_sec
        self._barrier_checkins: Dict[str, Set[str]] = {}
        self._lock = asyncio.Lock()

    async def check_worker_health(self) -> ClusterHealthReport:
        """Marks workers as OFFLINE if their last heartbeat exceeded timeout."""
        now = time.monotonic()
        newly_timed_out: List[str] = []
        active: List[str] = []

        async with self._registry._lock:
            for worker_id, worker in self._registry._workers.items():
                elapsed = now - worker.last_seen
                if worker.state != "OFFLINE" and elapsed > self._heartbeat_timeout_sec:
                    worker.state = "OFFLINE"
                    newly_timed_out.append(worker_id)
                elif worker.state != "OFFLINE":
                    active.append(worker_id)

        return ClusterHealthReport(
            active_worker_ids=active,
            newly_timed_out_ids=newly_timed_out,
        )

    async def mark_worker_offline(self, worker_id: str) -> bool:
        """Explicitly marks a worker node as OFFLINE (e.g., on disconnect/error)."""
        async with self._registry._lock:
            worker: WorkerRecord | None = self._registry._workers.get(worker_id)
            if worker is None:
                return False
            worker.state = "OFFLINE"
            return True

    async def record_barrier_checkin(
        self,
        barrier_id: str,
        requester_id: str,
    ) -> tuple[bool, List[str]]:
        """Records a worker check-in for a named sync barrier and returns active peers."""
        async with self._lock:
            members = self._barrier_checkins.setdefault(barrier_id, set())
            if requester_id:
                members.add(requester_id)

        report = await self.check_worker_health()
        all_checked_in = len(report.active_worker_ids) > 0 and set(
            report.active_worker_ids
        ).issubset(members)
        return all_checked_in, report.active_worker_ids