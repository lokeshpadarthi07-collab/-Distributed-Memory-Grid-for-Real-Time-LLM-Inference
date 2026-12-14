"""
Paged KV-Cache Fixed-Size Block Pool for Zero External Memory Fragmentation
(Member 5).

Inspired by PagedAttention: pre-allocates fixed-size physical KV blocks
`(num_kv_heads, block_size, head_dim)` in a unified memory slab and maps
logical sequence positions via per-request block tables, eliminating external
fragmentation during variable-length and long-context generation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from dmg.core.exceptions import KVCacheOutOfMemoryError


@dataclass
class PhysicalKVBlock:
    """One fixed-size physical KV cache page storing up to `block_size` tokens."""

    block_id: int
    key_buffer: np.ndarray[Any, Any]    # [num_kv_heads, block_size, head_dim]
    value_buffer: np.ndarray[Any, Any]  # [num_kv_heads, block_size, head_dim]
    filled_tokens: int = 0
    owner_request_id: Optional[str] = None
    layer_idx: int = -1

    @property
    def block_size(self) -> int:
        return int(self.key_buffer.shape[1])

    @property
    def num_bytes(self) -> int:
        return int(self.key_buffer.nbytes + self.value_buffer.nbytes)

    def reset(self) -> None:
        """Reset metadata for O(1) zero-allocation block reuse."""
        self.filled_tokens = 0
        self.owner_request_id = None
        self.layer_idx = -1


class PagedBlockPool:
    """
    Pre-allocated physical KV block allocator with O(1) free-list acquisition
    and release, tracking reuse counts and internal slack fragmentation.
    """

    def __init__(
        self,
        num_blocks: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        *,
        dtype: np.dtype[Any] = np.dtype(np.float32),
    ) -> None:
        if num_blocks <= 0 or block_size <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError(
                f"Invalid PagedBlockPool dimensions: num_blocks={num_blocks}, "
                f"num_kv_heads={num_kv_heads}, block_size={block_size}, head_dim={head_dim}"
            )
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.dtype = dtype

        # Pre-allocate contiguous slab for K and V to guarantee zero external fragmentation
        self._k_slab = np.zeros(
            (num_blocks, num_kv_heads, block_size, head_dim), dtype=dtype
        )
        self._v_slab = np.zeros(
            (num_blocks, num_kv_heads, block_size, head_dim), dtype=dtype
        )

        self._blocks: List[PhysicalKVBlock] = [
            PhysicalKVBlock(
                block_id=i,
                key_buffer=self._k_slab[i],
                value_buffer=self._v_slab[i],
            )
            for i in range(num_blocks)
        ]
        self._free_ids: Deque[int] = deque(range(num_blocks))
        self._ever_used: set[int] = set()
        self.total_allocations: int = 0
        self.total_reuses: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_ids)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free_ids)

    @property
    def total_capacity_bytes(self) -> int:
        return int(self._k_slab.nbytes + self._v_slab.nbytes)

    @property
    def used_bytes(self) -> int:
        bytes_per_block = self.total_capacity_bytes // self.num_blocks
        return self.num_used_blocks * bytes_per_block

    def acquire_block(self, request_id: str, layer_idx: int) -> PhysicalKVBlock:
        """Acquire a physical block from the free list in O(1) time."""
        if not self._free_ids:
            raise KVCacheOutOfMemoryError(
                f"PagedBlockPool exhausted ({self.num_blocks}/{self.num_blocks} blocks in use)."
            )
        block_id = self._free_ids.popleft()
        self.total_allocations += 1
        if block_id in self._ever_used:
            self.total_reuses += 1
        else:
            self._ever_used.add(block_id)

        block = self._blocks[block_id]
        block.filled_tokens = 0
        block.owner_request_id = request_id
        block.layer_idx = layer_idx
        return block

    def release_block(self, block_id: int) -> None:
        """Return a physical block to the free list for instant reuse."""
        block = self._blocks[block_id]
        if block.owner_request_id is not None:
            block.reset()
            self._free_ids.append(block_id)

    def get_block(self, block_id: int) -> PhysicalKVBlock:
        return self._blocks[block_id]

    def internal_fragmentation_ratio(self) -> float:
        """
        Compute internal slack ratio (unused token slots inside allocated blocks).
        External fragmentation is guaranteed to be 0.0 due to fixed-size paging.
        """
        allocated_slots = 0
        used_slots = 0
        for block in self._blocks:
            if block.owner_request_id is not None:
                allocated_slots += self.block_size
                used_slots += block.filled_tokens
        if allocated_slots == 0:
            return 0.0
        return (allocated_slots - used_slots) / float(allocated_slots)
