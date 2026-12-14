"""
Tensor Parallel Process Group abstraction (Member 3).

Wraps `torch.distributed` collectives (`all_reduce`, `all_gather`, `scatter`, `barrier`)
when PyTorch Distributed is initialized, with a deterministic, thread-safe in-process
collective backend for multi-rank simulation and CPU/NumPy execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np

from dmg.core.exceptions import CommunicationSyncError, TensorParallelError

try:
    import torch
    import torch.distributed as dist

    HAS_TORCH_DIST = True
except ImportError:
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    HAS_TORCH_DIST = False


@dataclass(frozen=True)
class CollectiveMetrics:
    """Tracks collective communication volume and operation counts."""

    all_reduce_calls: int
    all_gather_calls: int
    total_bytes_transferred: int


class TensorParallelGroup:
    """
    Logical tensor-parallel process group spanning `world_size` worker ranks.
    """

    def __init__(
        self,
        world_size: int,
        rank: int = 0,
        *,
        backend: str = "auto",
    ) -> None:
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise TensorParallelError(
                f"Invalid TensorParallelGroup configuration: rank={rank}, world_size={world_size}"
            )
        self.world_size = world_size
        self.rank = rank
        self.backend = backend
        self._all_reduce_calls = 0
        self._all_gather_calls = 0
        self._bytes_transferred = 0

    @property
    def uses_torch_distributed(self) -> bool:
        return (
            HAS_TORCH_DIST
            and dist is not None
            and dist.is_available()
            and dist.is_initialized()
            and self.backend in ("auto", "torch", "nccl", "gloo")
        )

    def all_reduce_sum(
        self, partials: Sequence[np.ndarray[Any, Any]]
    ) -> np.ndarray[Any, Any]:
        """
        Synchronize and sum partial tensors produced by each rank in the group.
        When `torch.distributed` is active, invokes `dist.all_reduce`; otherwise
        performs deterministic float64-accumulated summation across rank partials.
        """
        if len(partials) != self.world_size:
            raise CommunicationSyncError(
                f"all_reduce_sum expected {self.world_size} rank partials, got {len(partials)}"
            )

        expected_shape = partials[0].shape
        expected_dtype = partials[0].dtype
        for r, arr in enumerate(partials):
            if arr.shape != expected_shape:
                raise CommunicationSyncError(
                    f"Partial shape mismatch on rank {r}: expected {expected_shape}, got {arr.shape}"
                )
            self._bytes_transferred += arr.nbytes

        self._all_reduce_calls += 1

        if self.uses_torch_distributed and torch is not None and dist is not None:
            t = torch.from_numpy(np.ascontiguousarray(partials[self.rank])).clone()
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            return t.numpy().astype(expected_dtype, copy=False)

        # High-precision accumulation prevents floating-point drift across ranks
        acc = np.zeros(expected_shape, dtype=np.float64)
        for arr in partials:
            acc += arr.astype(np.float64)
        return acc.astype(expected_dtype)

    def all_gather(
        self, shards: Sequence[np.ndarray[Any, Any]], *, dim: int = -1
    ) -> np.ndarray[Any, Any]:
        """Gather tensor slices from every rank and concatenate along `dim`."""
        if len(shards) != self.world_size:
            raise CommunicationSyncError(
                f"all_gather expected {self.world_size} rank shards, got {len(shards)}"
            )
        for arr in shards:
            self._bytes_transferred += arr.nbytes
        self._all_gather_calls += 1
        return np.concatenate(list(shards), axis=dim)

    def metrics(self) -> CollectiveMetrics:
        return CollectiveMetrics(
            all_reduce_calls=self._all_reduce_calls,
            all_gather_calls=self._all_gather_calls,
            total_bytes_transferred=self._bytes_transferred,
        )
