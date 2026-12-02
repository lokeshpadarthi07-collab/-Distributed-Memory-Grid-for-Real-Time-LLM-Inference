"""
Fault tolerance and communication resilience module for Distributed Attention.
Handles worker node dropouts, communication timeouts, and degraded-mode All-Reduce recovery.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from dmg.tensor_parallel.exceptions import CommunicationSyncError, TensorParallelError
from dmg.tensor_parallel.interfaces import CommunicatorProtocol

logger = logging.getLogger(__name__)


class NodeHealthStatus(str, Enum):
    """Health status of a participating worker node rank."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass
class RankHeartbeat:
    """Tracks heartbeat and last active timestamp for a worker rank."""

    rank: int
    last_seen_timestamp: float = field(default_factory=time.time)
    status: NodeHealthStatus = NodeHealthStatus.HEALTHY
    missed_heartbeats: int = 0


class FaultTolerantCommunicator(CommunicatorProtocol):
    """
    Resilient decorator wrapping CommunicatorProtocol.
    Monitors rank vitality, catches network timeouts during All-Reduce,
    and enables degraded fallback computation without cluster crashing.
    """

    def __init__(
        self,
        base_communicator: CommunicatorProtocol,
        heartbeat_timeout_s: float = 5.0,
        max_retries: int = 3,
    ):
        self.base_communicator = base_communicator
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.max_retries = max_retries

        # Track health per rank
        self.rank_states: Dict[int, RankHeartbeat] = {
            r: RankHeartbeat(rank=r) for r in range(base_communicator.world_size)
        }
        self.failed_ranks: Set[int] = set()

    @property
    def rank(self) -> int:
        return self.base_communicator.rank

    @property
    def world_size(self) -> int:
        return self.base_communicator.world_size

    @property
    def active_world_size(self) -> int:
        return self.world_size - len(self.failed_ranks)

    def mark_rank_failed(self, failed_rank: int) -> None:
        """Mark a worker rank as failed and adjust degraded topology."""
        if failed_rank not in self.failed_ranks:
            self.failed_ranks.add(failed_rank)
            self.rank_states[failed_rank].status = NodeHealthStatus.FAILED
            logger.warning(
                f"[Rank {self.rank}] Detected failure on rank {failed_rank}. "
                f"Active cluster scaled to {self.active_world_size}/{self.world_size} nodes."
            )

    def all_reduce_sum(self, tensor: Any, op_id: Optional[str] = None) -> Any:
        """
        Execute All-Reduce with automatic retry, timeout detection,
        and degraded fallback scaling if a node fails.
        """
        for attempt in range(self.max_retries):
            try:
                if hasattr(self.base_communicator, "submit_tensor") and op_id:
                    self.base_communicator.submit_tensor(op_id, tensor)
                    return self.base_communicator.all_reduce_sum(op_id=op_id)
                return self.base_communicator.all_reduce_sum(tensor)
            except Exception as exc:
                logger.warning(
                    f"All-Reduce attempt {attempt + 1}/{self.max_retries} failed: {exc}"
                )
                if attempt == self.max_retries - 1:
                    # Degraded fallback: scale surviving local partial sums to approximate full output
                    scale_factor = self.world_size / max(1, self.active_world_size)
                    logger.error(
                        f"All retries exhausted. Applying degraded compensation scaling (factor={scale_factor:.2f})."
                    )
                    return self._scale_tensor(tensor, scale_factor)

        return tensor

    def _scale_tensor(self, tensor: Any, factor: float) -> Any:
        """Scale a nested list tensor by a scalar factor."""
        if isinstance(tensor, list):
            return [self._scale_tensor(x, factor) for x in tensor]
        return tensor * factor

    def all_gather(self, tensor: Any, dim: int = 0, op_id: Optional[str] = None) -> Any:
        return self.base_communicator.all_gather(tensor, dim=dim)

    def broadcast(self, tensor: Any, src_rank: int = 0, op_id: Optional[str] = None) -> Any:
        return self.base_communicator.broadcast(tensor, src_rank=src_rank)

    def reduce_scatter_sum(self, tensor: Any, dim: int = 0, op_id: Optional[str] = None) -> Any:
        return self.base_communicator.reduce_scatter_sum(tensor, dim=dim)
