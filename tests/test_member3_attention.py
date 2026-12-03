"""
Unit & Integration Tests for Member 3 – Distributed Attention & Tensor Parallelism.

Verifies:
- Tensor splitting and merging along arbitrary dimensions
- Head-aligned MHA and GQA attention partitioning across world_size=2 and world_size=4
- Exact numerical equivalence between DistributedAttentionExecutor and ReferenceSingleNodeAttention
- Incremental decoding with KV-cache injection
- Latency and numerical precision benchmarking
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from dmg.attention import (
    DistributedAttentionExecutor,
    ReferenceSingleNodeAttention,
    benchmark_attention,
    merge_attention_heads,
    merge_tensors_along_dim,
    split_attention_heads,
    split_tensor_along_dim,
)
from dmg.core.exceptions import ShapeMismatchError
from dmg.model_loader.config import LLMModelConfig
from dmg.model_loader.loader import LLMWeightLoader


def test_tensor_splitting_and_head_reshaping() -> None:
    arr = np.arange(2 * 6 * 32, dtype=np.float32).reshape(2, 6, 32)
    chunks = split_tensor_along_dim(arr, 4, dim=-1)
    assert len(chunks) == 4
    assert all(c.shape == (2, 6, 8) for c in chunks)
    assert np.array_equal(merge_tensors_along_dim(chunks, dim=-1), arr)

    heads = split_attention_heads(arr, num_heads=4, head_dim=8)
    assert heads.shape == (2, 4, 6, 8)
    assert np.array_equal(merge_attention_heads(heads), arr)


@pytest.mark.parametrize("world_size", [2, 4])
def test_distributed_attention_matches_reference_single_node(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
    world_size: int,
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint
    rng = np.random.default_rng(7)
    hidden = rng.standard_normal((2, 6, config.hidden_size)).astype(np.float32)

    ref = ReferenceSingleNodeAttention(
        config=config,
        q_weight=weights["model.layers.0.self_attn.q_proj.weight"],
        k_weight=weights["model.layers.0.self_attn.k_proj.weight"],
        v_weight=weights["model.layers.0.self_attn.v_proj.weight"],
        o_weight=weights["model.layers.0.self_attn.o_proj.weight"],
    )

    with LLMWeightLoader(ckpt_dir) as loader:
        dist_attn = DistributedAttentionExecutor.from_provider(
            config=config, provider=loader, layer_idx=0, world_size=world_size
        )
        report = benchmark_attention(config, ref, dist_attn, hidden, atol=1e-4)
        assert report.numerically_equivalent
        assert report.max_abs_diff < 1e-4
        assert dist_attn.group.metrics().all_reduce_calls == 1


def test_distributed_attention_incremental_kv_matches_full_prefill(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
) -> None:
    ckpt_dir, config, _ = single_shard_checkpoint
    rng = np.random.default_rng(19)
    full_hidden = rng.standard_normal((1, 5, config.hidden_size)).astype(np.float32)

    with LLMWeightLoader(ckpt_dir) as loader:
        dist_attn = DistributedAttentionExecutor.from_provider(
            config=config, provider=loader, layer_idx=0, world_size=2
        )
        full_out, _ = dist_attn.forward(full_hidden, position_offset=0, is_causal=True)

        # Prefill tokens [0..3), then decode token [3..5) incrementally with KV cache
        _, kv_cache = dist_attn.forward(full_hidden[:, :3, :], position_offset=0, is_causal=True)
        step_out, _ = dist_attn.forward(
            full_hidden[:, 3:, :],
            past_kv_by_rank=kv_cache,
            position_offset=3,
            is_causal=True,
        )
        assert np.allclose(full_out[:, 3:, :], step_out, atol=1e-4)

        # Shape validation guard
        bad_hidden = np.zeros((1, 2, config.hidden_size + 1), dtype=np.float32)
        with pytest.raises(ShapeMismatchError):
            dist_attn.forward(bad_hidden)
