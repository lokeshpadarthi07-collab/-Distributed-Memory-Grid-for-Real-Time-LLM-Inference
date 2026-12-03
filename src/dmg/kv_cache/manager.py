"""
Asynchronous KV-Cache Manager with Request Isolation, Lifecycle Tracking,
LRU Eviction, Cancellation Cleanup, and Fragmentation Profiling (Member 5).
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dmg.core.exceptions import KVCacheError, KVCacheOutOfMemoryError
from dmg.core.logging_config import get_logger
from dmg.kv_cache.blocks import PagedBlockPool

logger = get_logger("dmg.kv_cache.manager")


@dataclass
class RequestCacheSession:
    """Isolated KV-cache block table owned by a single inference request."""

    request_id: str
    num_layers: int
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    pinned: bool = False
    # layer_idx -> ordered list of physical block IDs
    layer_blocks: Dict[int, List[int]] = field(default_factory=dict)
    seq_len: int = 0

    def total_blocks(self) -> int:
        return sum(len(b) for b in self.layer_blocks.values())


@dataclass(frozen=True)
class KVCacheMemoryProfile:
    """Memory consumption, reuse, and fragmentation snapshot for profiling reports."""

    total_blocks: int
    used_blocks: int
    free_blocks: int
    utilization_ratio: float
    total_capacity_bytes: int
    used_bytes: int
    external_fragmentation_ratio: float  # Always 0.0 with fixed-size PagedBlockPool
    internal_fragmentation_ratio: float
    active_requests: int
    total_allocations: int
    total_block_reuses: int
    total_evictions: int
    total_cancellations_cleaned: int


class AsyncKVCacheManager:
    """
    Production asynchronous KV-cache manager supporting:
    - Request-isolated paged KV-cache sessions across all Transformer layers
    - Concurrent inference requests protected by fine-grained async locking
    - Automatic LRU eviction of unpinned sessions when block pool nears saturation
    - Guaranteed zero-leak cleanup on request completion or cancellation
    - Real-time memory and fragmentation profiling
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        num_blocks: int = 256,
        block_size: int = 16,
        max_context_length: int = 4096,
        dtype: np.dtype[Any] = np.dtype(np.float32),
        enable_lru_eviction: bool = True,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_context_length = max_context_length
        self.enable_lru_eviction = enable_lru_eviction

        self.pool = PagedBlockPool(
            num_blocks=num_blocks,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
            head_dim=head_dim,
            dtype=dtype,
        )
        self._sessions: OrderedDict[str, RequestCacheSession] = OrderedDict()
        self._lock = asyncio.Lock()
        self._total_evictions = 0
        self._total_cancellations = 0

    async def allocate_request(
        self, request_id: str, *, pinned: bool = False
    ) -> RequestCacheSession:
        """Create an isolated KV-cache session for `request_id`."""
        async with self._lock:
            if request_id in self._sessions:
                session = self._sessions[request_id]
                session.last_accessed = time.time()
                self._sessions.move_to_end(request_id)
                return session

            session = RequestCacheSession(
                request_id=request_id,
                num_layers=self.num_layers,
                pinned=pinned,
                layer_blocks={layer_idx: [] for layer_idx in range(self.num_layers)},
            )
            self._sessions[request_id] = session
            return session

    async def append_kv(
        self,
        request_id: str,
        layer_idx: int,
        new_k: np.ndarray[Any, Any],
        new_v: np.ndarray[Any, Any],
    ) -> int:
        """
        Append new Key/Value tensors of shape `[1, num_kv_heads, new_tokens, head_dim]`
        or `[num_kv_heads, new_tokens, head_dim]` into `request_id`'s paged blocks.
        Returns updated sequence length for `layer_idx`.
        """
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise KVCacheError(
                f"layer_idx {layer_idx} out of range [0, {self.num_layers})"
            )

        k_arr = new_k[0] if new_k.ndim == 4 else new_k
        v_arr = new_v[0] if new_v.ndim == 4 else new_v
        if k_arr.shape != v_arr.shape or k_arr.ndim != 3:
            raise KVCacheError(
                f"Expected matching 3D/4D K,V tensors, got K={new_k.shape}, V={new_v.shape}"
            )
        if k_arr.shape[0] != self.num_kv_heads or k_arr.shape[2] != self.head_dim:
            raise KVCacheError(
                f"KV head/dim mismatch: expected ({self.num_kv_heads}, *, {self.head_dim}), "
                f"got {k_arr.shape}"
            )

        num_new_tokens = int(k_arr.shape[1])

        async with self._lock:
            if request_id not in self._sessions:
                self._sessions[request_id] = RequestCacheSession(
                    request_id=request_id,
                    num_layers=self.num_layers,
                    layer_blocks={i: [] for i in range(self.num_layers)},
                )
            session = self._sessions[request_id]
            session.last_accessed = time.time()
            self._sessions.move_to_end(request_id)

            block_list = session.layer_blocks[layer_idx]
            current_layer_len = sum(
                self.pool.get_block(bid).filled_tokens for bid in block_list
            )
            if current_layer_len + num_new_tokens > self.max_context_length:
                raise KVCacheError(
                    f"Request '{request_id}' exceeds max_context_length ({self.max_context_length})"
                )

            token_cursor = 0
            while token_cursor < num_new_tokens:
                # Reuse tail block if it has remaining slots
                if block_list:
                    tail = self.pool.get_block(block_list[-1])
                else:
                    tail = None

                if tail is None or tail.filled_tokens >= self.block_size:
                    tail = self._acquire_block_with_eviction_locked(request_id, layer_idx)
                    block_list.append(tail.block_id)

                space = self.block_size - tail.filled_tokens
                take = min(space, num_new_tokens - token_cursor)
                slot_start = tail.filled_tokens
                slot_end = slot_start + take

                tail.key_buffer[:, slot_start:slot_end, :] = k_arr[
                    :, token_cursor : token_cursor + take, :
                ]
                tail.value_buffer[:, slot_start:slot_end, :] = v_arr[
                    :, token_cursor : token_cursor + take, :
                ]
                tail.filled_tokens = slot_end
                token_cursor += take

            updated_len = current_layer_len + num_new_tokens
            if updated_len > session.seq_len:
                session.seq_len = updated_len
            return updated_len

    async def get_kv(
        self, request_id: str, layer_idx: int
    ) -> Optional[Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
        """
        Reconstruct contiguous `[1, num_kv_heads, seq_len, head_dim]` K and V
        tensors for `(request_id, layer_idx)` from its paged physical blocks.
        """
        async with self._lock:
            session = self._sessions.get(request_id)
            if session is None:
                return None
            session.last_accessed = time.time()
            self._sessions.move_to_end(request_id)

            block_ids = session.layer_blocks.get(layer_idx, [])
            if not block_ids:
                return None

            k_slices = []
            v_slices = []
            for bid in block_ids:
                blk = self.pool.get_block(bid)
                if blk.filled_tokens > 0:
                    k_slices.append(blk.key_buffer[:, : blk.filled_tokens, :])
                    v_slices.append(blk.value_buffer[:, : blk.filled_tokens, :])

            if not k_slices:
                return None

            k_cat = np.concatenate(k_slices, axis=1)[None, ...]
            v_cat = np.concatenate(v_slices, axis=1)[None, ...]
            return k_cat, v_cat

    async def release_request(self, request_id: str) -> int:
        """Free all physical blocks owned by `request_id` and return count freed."""
        async with self._lock:
            return self._release_request_locked(request_id)

    async def cancel_request(self, request_id: str) -> int:
        """Handle inference cancellation with immediate zero-leak block reclamation."""
        async with self._lock:
            freed = self._release_request_locked(request_id)
            if freed > 0:
                self._total_cancellations += 1
            return freed

    def _release_request_locked(self, request_id: str) -> int:
        session = self._sessions.pop(request_id, None)
        if session is None:
            return 0
        freed = 0
        for block_ids in session.layer_blocks.values():
            for bid in block_ids:
                self.pool.release_block(bid)
                freed += 1
        return freed

    def _acquire_block_with_eviction_locked(
        self, requesting_id: str, layer_idx: int
    ) -> Any:
        while self.pool.num_free_blocks == 0:
            if not self.enable_lru_eviction:
                raise KVCacheOutOfMemoryError(
                    f"KV-cache OOM for request '{requesting_id}' (eviction disabled)."
                )
            evict_target: Optional[str] = None
            for cand_id, cand_session in self._sessions.items():
                if cand_id != requesting_id and not cand_session.pinned and cand_session.total_blocks() > 0:
                    evict_target = cand_id
                    break
            if evict_target is None:
                raise KVCacheOutOfMemoryError(
                    f"KV-cache OOM for request '{requesting_id}': no evictable sessions available."
                )
            self._release_request_locked(evict_target)
            self._total_evictions += 1
            logger.info(
                "Evicted LRU KV-cache session",
                extra={"extra_fields": {"evicted_request": evict_target, "for_request": requesting_id}},
            )
        return self.pool.acquire_block(requesting_id, layer_idx)

    async def has_request(self, request_id: str) -> bool:
        async with self._lock:
            return request_id in self._sessions

    async def profile_memory(self) -> KVCacheMemoryProfile:
        """Return a live memory utilization & fragmentation telemetry profile."""
        async with self._lock:
            used = self.pool.num_used_blocks
            total = self.pool.num_blocks
            return KVCacheMemoryProfile(
                total_blocks=total,
                used_blocks=used,
                free_blocks=self.pool.num_free_blocks,
                utilization_ratio=used / float(total) if total else 0.0,
                total_capacity_bytes=self.pool.total_capacity_bytes,
                used_bytes=self.pool.used_bytes,
                external_fragmentation_ratio=0.0,
                internal_fragmentation_ratio=self.pool.internal_fragmentation_ratio(),
                active_requests=len(self._sessions),
                total_allocations=self.pool.total_allocations,
                total_block_reuses=self.pool.total_reuses,
                total_evictions=self._total_evictions,
                total_cancellations_cleaned=self._total_cancellations,
            )
