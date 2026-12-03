"""
Unit & Stress Tests for Member 5 – Asynchronous Paged KV-Cache & Memory Management.

Verifies:
- Fixed-size block allocation & zero external fragmentation
- Strict isolation between concurrent requests
- Block reuse across completed requests and zero memory leaks
- Request cancellation cleanup
- LRU eviction under memory pressure
- Long-context appending across multiple physical KV blocks
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from dmg.core.exceptions import KVCacheError
from dmg.kv_cache import AsyncKVCacheManager


def test_kv_cache_allocation_isolation_reuse_and_cleanup() -> None:
    async def _run() -> None:
        mgr = AsyncKVCacheManager(
            num_layers=2,
            num_kv_heads=4,
            head_dim=8,
            num_blocks=32,
            block_size=4,
            max_context_length=128,
        )

        # Two concurrent requests with distinct payloads
        k_a = np.full((1, 4, 6, 8), 1.0, dtype=np.float32)
        v_a = np.full((1, 4, 6, 8), 2.0, dtype=np.float32)
        k_b = np.full((1, 4, 5, 8), 7.0, dtype=np.float32)
        v_b = np.full((1, 4, 5, 8), 9.0, dtype=np.float32)

        await asyncio.gather(
            mgr.append_kv("req-A", 0, k_a, v_a),
            mgr.append_kv("req-B", 0, k_b, v_b),
        )

        # Verify strict request isolation
        res_a = await mgr.get_kv("req-A", 0)
        res_b = await mgr.get_kv("req-B", 0)
        assert res_a is not None and res_b is not None
        assert np.array_equal(res_a[0], k_a)
        assert np.array_equal(res_b[0], k_b)

        # Release req-A -> blocks return to pool for reuse
        freed_a = await mgr.release_request("req-A")
        assert freed_a == 2  # 6 tokens / block_size 4 = 2 blocks
        assert not await mgr.has_request("req-A")

        # Allocate req-C -> reuses freed blocks
        k_c = np.full((1, 4, 4, 8), 3.0, dtype=np.float32)
        v_c = np.full((1, 4, 4, 8), 4.0, dtype=np.float32)
        await mgr.append_kv("req-C", 0, k_c, v_c)

        # Cancel req-B -> guaranteed cleanup
        freed_b = await mgr.cancel_request("req-B")
        assert freed_b == 2

        await mgr.release_request("req-C")
        profile = await mgr.profile_memory()
        assert profile.used_blocks == 0
        assert profile.active_requests == 0
        assert profile.external_fragmentation_ratio == 0.0
        assert profile.total_cancellations_cleaned == 1

    asyncio.run(_run())


def test_kv_cache_lru_eviction_and_long_context() -> None:
    async def _run() -> None:
        # Tight pool: only 4 blocks of size 4 tokens (= 16 token-blocks total)
        mgr = AsyncKVCacheManager(
            num_layers=1,
            num_kv_heads=2,
            head_dim=8,
            num_blocks=4,
            block_size=4,
            max_context_length=16,
            enable_lru_eviction=True,
        )

        # Fill 2 blocks with req-old
        k1 = np.ones((1, 2, 8, 8), dtype=np.float32)
        await mgr.append_kv("req-old", 0, k1, k1)

        # Fill 2 more blocks with req-mid (pool now 4/4 full)
        await mgr.append_kv("req-mid", 0, k1, k1)

        # New request req-new triggers LRU eviction of req-old
        await mgr.append_kv("req-new", 0, k1, k1)
        assert not await mgr.has_request("req-old")
        assert await mgr.has_request("req-new")

        profile = await mgr.profile_memory()
        assert profile.total_evictions >= 1
        assert profile.total_block_reuses >= 2

        # Exceeding max_context_length raises KVCacheError
        too_long = np.ones((1, 2, 20, 8), dtype=np.float32)
        with pytest.raises(KVCacheError, match="max_context_length"):
            await mgr.append_kv("req-too-long", 0, too_long, too_long)

    asyncio.run(_run())
