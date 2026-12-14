from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from dmg.network.master_server import MasterRegistry, WorkerRecord


@dataclass
class ScheduledTask:
    """Tracks lifecycle and worker assignment for a distributed task."""

    task_id: str
    payload: Dict[str, Any] = field(default_factory=dict)
    assigned_worker_id: Optional[str] = None
    status: str = "PENDING"  # PENDING | RUNNING | COMPLETED | FAILED | REASSIGNED
    attempts: int = 0
    history: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)


class TaskScheduler:
    """Schedules tasks across ACTIVE workers and reassigns on failure/disconnect."""

    def __init__(self, registry: MasterRegistry, max_retries: int = 3) -> None:
        self._registry = registry
        self._max_retries = max_retries
        self._tasks: Dict[str, ScheduledTask] = {}
        self._lock = asyncio.Lock()

    async def submit_task(
        self,
        payload: Optional[Dict[str, Any]] = None,
        task_id: Optional[str] = None,
    ) -> ScheduledTask:
        """Creates a task and immediately schedules it if an ACTIVE worker is available."""
        async with self._lock:
            tid = task_id or f"task-{uuid.uuid4().hex[:8]}"
            task = ScheduledTask(task_id=tid, payload=payload or {})
            self._tasks[tid] = task
            await self._assign_locked(task, is_reassign=False)
            return task

    async def complete_task(self, task_id: str) -> bool:
        """Marks a task COMPLETED and returns its worker to ACTIVE state."""
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            worker_id = task.assigned_worker_id
            task.status = "COMPLETED"
            task.assigned_worker_id = None
            task.updated_at = time.monotonic()

            if worker_id:
                await self._release_worker_if_no_other_tasks_locked(worker_id, exclude_task_id=task_id)
            return True

    async def reassign_worker_tasks(self, failed_worker_id: str) -> List[ScheduledTask]:
        """Reassigns all active/running tasks from a FAILED or DISCONNECTED worker."""
        reassigned: List[ScheduledTask] = []
        async with self._lock:
            async with self._registry._lock:
                worker: Optional[WorkerRecord] = self._registry._workers.get(failed_worker_id)
                if worker is not None and worker.state in {"ACTIVE", "BUSY"}:
                    worker.state = "FAILED"
                if worker is not None:
                    worker.active_task_id = None

            for task in self._tasks.values():
                if task.assigned_worker_id == failed_worker_id and task.status in {
                    "RUNNING",
                    "REASSIGNED",
                    "PENDING",
                }:
                    moved = await self._assign_locked(task, is_reassign=True)
                    if moved:
                        reassigned.append(task)
        return reassigned

    async def dispatch_pending_tasks(self) -> List[ScheduledTask]:
        """Attempts to schedule any tasks currently waiting for a worker."""
        assigned_now: List[ScheduledTask] = []
        async with self._lock:
            for task in self._tasks.values():
                if task.status in {"PENDING", "REASSIGNED"} and task.assigned_worker_id is None:
                    if await self._assign_locked(task, is_reassign=task.attempts > 0):
                        assigned_now.append(task)
        return assigned_now

    async def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        async with self._lock:
            return self._tasks.get(task_id)

    async def list_tasks(self) -> List[ScheduledTask]:
        async with self._lock:
            return list(self._tasks.values())

    async def _assign_locked(self, task: ScheduledTask, is_reassign: bool) -> bool:
        if task.attempts >= self._max_retries:
            task.status = "FAILED"
            task.assigned_worker_id = None
            task.updated_at = time.monotonic()
            return False

        async with self._registry._lock:
            candidates = [
                w for w in self._registry._workers.values() if w.state == "ACTIVE"
            ]
            if not candidates:
                task.status = "REASSIGNED" if is_reassign else "PENDING"
                task.assigned_worker_id = None
                task.updated_at = time.monotonic()
                return False

            # Pick worker with highest available memory, breaking ties by rank
            candidates.sort(key=lambda w: (-w.available_memory_bytes, w.rank))
            chosen = candidates[0]
            chosen.state = "BUSY"
            chosen.active_task_id = task.task_id

            task.assigned_worker_id = chosen.worker_id
            task.attempts += 1
            task.status = "RUNNING"
            task.updated_at = time.monotonic()
            action = "reassign" if is_reassign else "assign"
            task.history.append(f"{action}->{chosen.worker_id}(attempt={task.attempts})")
            return True

    async def _release_worker_if_no_other_tasks_locked(
        self,
        worker_id: str,
        exclude_task_id: str,
    ) -> None:
        has_other = any(
            t.task_id != exclude_task_id
            and t.assigned_worker_id == worker_id
            and t.status in {"RUNNING", "REASSIGNED"}
            for t in self._tasks.values()
        )
        if not has_other:
            async with self._registry._lock:
                worker = self._registry._workers.get(worker_id)
                if worker is not None and worker.state == "BUSY":
                    worker.state = "ACTIVE"
                    worker.active_task_id = None