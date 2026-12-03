"""
Task Scheduler with Rank-Aware Assignment, Least-Loaded Selection,
and Automatic Failure Reassignment / Recovery (Member 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from dmg.core.exceptions import WorkerUnavailableError
from dmg.network.protocol import DistributedTask, WorkerRecord, WorkerStatus
from dmg.network.registry import WorkerRegistry


@dataclass
class ExecutionStateSnapshot:
    """Tracks in-flight, completed, reassigned, and failed distributed tasks."""

    in_flight: Dict[str, str] = field(default_factory=dict)  # task_id -> node_id
    completed_count: int = 0
    failed_count: int = 0
    reassigned_count: int = 0


class TaskScheduler:
    """
    Assigns inference computation tasks to healthy worker nodes based on target
    tensor-parallel rank or least-loaded capacity, and handles automatic task
    reassignment when a worker becomes unavailable.
    """

    def __init__(self, registry: WorkerRegistry) -> None:
        self.registry = registry
        self.state = ExecutionStateSnapshot()

    async def select_worker(
        self,
        task: DistributedTask,
        *,
        exclude_nodes: Optional[Set[str]] = None,
    ) -> WorkerRecord:
        """Select the optimal healthy worker for `task`."""
        excluded = exclude_nodes or set()

        # 1. Rank-pinned tasks (e.g., Attention / FFN rank shard)
        if task.target_rank is not None:
            exact = await self.registry.find_by_rank(
                task.target_rank, exclude_nodes=excluded
            )
            if exact is not None:
                return exact

        # 2. Fallback to least-loaded healthy worker (for failover / replica or rank-agnostic tasks)
        healthy = await self.registry.list_workers(only_healthy=True)
        candidates = [w for w in healthy if w.node_id not in excluded]
        if not candidates:
            raise WorkerUnavailableError(
                f"No healthy worker available for task '{task.task_id}' "
                f"(operation={task.operation}, target_rank={task.target_rank})"
            )

        candidates.sort(
            key=lambda w: (
                0 if w.status == WorkerStatus.ACTIVE else 1,
                w.active_tasks,
                w.memory_utilization,
            )
        )
        return candidates[0]

    def track_dispatch(self, task_id: str, node_id: str, *, is_retry: bool = False) -> None:
        self.state.in_flight[task_id] = node_id
        if is_retry:
            self.state.reassigned_count += 1

    def track_completion(self, task_id: str, *, success: bool) -> None:
        self.state.in_flight.pop(task_id, None)
        if success:
            self.state.completed_count += 1
        else:
            self.state.failed_count += 1

    def get_tasks_for_node(self, node_id: str) -> List[str]:
        return [tid for tid, nid in self.state.in_flight.items() if nid == node_id]
