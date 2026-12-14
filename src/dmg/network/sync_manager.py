from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from dmg.network.master_server import MasterRegistry, WorkerRecord

VALID_WORKER_STATES = {"ACTIVE", "BUSY", "FAILED", "DISCONNECTED"}


def normalize_worker_state(raw_state: str | None) -> str:
    """Maps incoming heartbeat/status strings onto canonical Member 1 states."""
    if not raw_state:
        return "ACTIVE"
    upper = raw_state.strip().upper()
    if upper in {"READY", "ONLINE", "HEALTHY", "ACTIVE"}:
        return "ACTIVE"
    if upper in {"RUNNING", "IN_PROGRESS", "BUSY"}:
        return "BUSY"
    if upper in {"OFFLINE", "TIMEOUT", "UNHEALTHY", "FAILED"}:
        return "FAILED"
    if upper in {"DISCONNECTED", "STOPPED", "DRAINED"}:
        return "DISCONNECTED"
    return "ACTIVE"


@dataclass
class HealthCheckReport:
    """Summary of worker health and failover transitions during a check."""

    active_worker_ids: List[str] = field(default_factory=list)
    available_worker_ids: List[str] = field(default_factory=list)
    newly_failed_ids: List[str] = field(default_factory=list)

    @property
    def newly_timed_out_ids(self) -> List[str]:
        """Backward-compatible alias for newly failed/timed-out workers."""
        return self.newly_failed_ids


class ClusterSyncManager:
    """Tracks worker liveness, status transitions, and named cluster barriers."""

    def __init__(
        self,
        registry: MasterRegistry,
        heartbeat_timeout_sec: float = 5.0,
    ) -> None:
        self._registry = registry
        self._heartbeat_timeout_sec = heartbeat_timeout_sec
        self._barriers: Dict[str, Set[str]] = {}
        self._lock = asyncio.Lock()

    async def check_worker_health(self, now: float | None = None) -> HealthCheckReport:
        """Marks unresponsive workers as FAILED and returns current cluster health."""
        current_time = time.monotonic() if now is None else now
        newly_failed: List[str] = []
        active_ids: List[str] = []
        available_ids: List[str] = []

        async with self._registry._lock:
            for worker_id, worker in self._registry._workers.items():
                elapsed = current_time - worker.last_seen
                if (
                    worker.state in {"ACTIVE", "BUSY"}
                    and elapsed > self._heartbeat_timeout_sec
                ):
                    worker.state = "FAILED"
                    newly_failed.append(worker_id)

                if worker.state in {"ACTIVE", "BUSY"}:
                    active_ids.append(worker_id)
                if worker.state == "ACTIVE":
                    available_ids.append(worker_id)

        return HealthCheckReport(
            active_worker_ids=active_ids,
            available_worker_ids=available_ids,
            newly_failed_ids=newly_failed,
        )

    async def mark_worker_disconnected(self, worker_id: str) -> bool:
        """Marks a worker as cleanly DISCONNECTED."""
        async with self._registry._lock:
            worker: WorkerRecord | None = self._registry._workers.get(worker_id)
            if worker is None:
                return False
            worker.state = "DISCONNECTED"
            return True

    async def record_barrier_checkin(
        self,
        barrier_id: str,
        requester_id: str,
    ) -> Tuple[bool, List[str]]:
        """Records a barrier check-in and reports whether all active workers arrived."""
        async with self._lock:
            participants = self._barriers.setdefault(barrier_id, set())
            if requester_id:
                participants.add(requester_id)

            active_ids = await self._registry.get_active_worker_ids()
            if not active_ids:
                return False, []

            synchronized = set(active_ids).issubset(participants)
            if synchronized:
                self._barriers.pop(barrier_id, None)
            return synchronized, active_ids

    async def reset_barrier(self, barrier_id: str) -> None:
        """Clears an in-progress barrier."""
        async with self._lock:
            self._barriers.pop(barrier_id, None)