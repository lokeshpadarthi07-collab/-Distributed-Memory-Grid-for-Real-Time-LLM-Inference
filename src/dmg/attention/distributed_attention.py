"""
Distributed Multi-Head / Grouped-Query Attention with Tensor Parallelism (Member 3).

Integrates directly with:
- Member 2 (`AttentionParallelismProvider` / `LLMWeightLoader.get_attention_shard_spec`)
- Member 1 (`MasterServer` / `WorkerServer` for remote distributed execution)
- Member 5 (optional per-rank KV-cache injection & updates for incremental decoding)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dmg.attention.parallel_group import TensorParallelGroup
from dmg.attention.rotary import apply_rotary_pos_emb, stable_softmax
from dmg.attention.tensor_ops import (
    merge_attention_heads,
    split_attention_heads,
    validate_tensor_shape,
)
from dmg.core.exceptions import TensorParallelError
from dmg.core.interfaces import AttentionParallelismProvider
from dmg.model_loader.config import LLMModelConfig


def _repeat_kv(
    x: np.ndarray[Any, Any], num_repeats: int
) -> np.ndarray[Any, Any]:
    """Repeat KV heads along axis 1 to match Query head count in Grouped-Query Attention."""
    if num_repeats == 1:
        return x
    return np.repeat(x, num_repeats, axis=1)


def _scaled_dot_product_attention(
    q: np.ndarray[Any, Any],
    k: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    *,
    is_causal: bool = True,
    position_offset: int = 0,
) -> np.ndarray[Any, Any]:
    """
    Compute causal scaled dot-product attention for
    `q: [B, H, S_q, D]`, `k, v: [B, H, S_kv, D]`.
    """
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(float(head_dim))
    scores = np.matmul(q.astype(np.float32), k.astype(np.float32).transpose(0, 1, 3, 2)) * scale

    if is_causal and q.shape[2] > 1:
        seq_q = q.shape[2]
        seq_kv = k.shape[2]
        q_pos = np.arange(position_offset, position_offset + seq_q)[:, None]
        k_pos = np.arange(0, seq_kv)[None, :]
        mask = k_pos > q_pos
        scores = np.where(mask[None, None, :, :], -1e9, scores)

    attn_weights = stable_softmax(scores, axis=-1)
    out = np.matmul(attn_weights, v.astype(np.float32))
    return out.astype(q.dtype, copy=False)


class AttentionWorkerShard:
    """
    Rank-local tensor-parallel attention shard executed on worker `rank` out of `world_size`.
    Holds `num_attention_heads / world_size` query heads and `num_key_value_heads / world_size`
    KV heads, plus the matching row-parallel slice of `o_proj`.
    """

    def __init__(
        self,
        layer_idx: int,
        rank: int,
        world_size: int,
        num_local_heads: int,
        num_local_kv_heads: int,
        head_dim: int,
        q_weight: np.ndarray[Any, Any],
        k_weight: np.ndarray[Any, Any],
        v_weight: np.ndarray[Any, Any],
        o_weight: np.ndarray[Any, Any],
        *,
        rope_theta: float = 10000.0,
    ) -> None:
        self.layer_idx = layer_idx
        self.rank = rank
        self.world_size = world_size
        self.num_local_heads = num_local_heads
        self.num_local_kv_heads = num_local_kv_heads
        self.head_dim = head_dim
        self.q_weight = q_weight
        self.k_weight = k_weight
        self.v_weight = v_weight
        self.o_weight = o_weight
        self.rope_theta = rope_theta
        self.num_queries_per_kv = num_local_heads // num_local_kv_heads

    @classmethod
    def from_provider(
        cls,
        provider: AttentionParallelismProvider,
        layer_idx: int,
        rank: int,
        world_size: int,
        *,
        rope_theta: float = 10000.0,
    ) -> "AttentionWorkerShard":
        """Build an `AttentionWorkerShard` directly from Member 2's sharding provider."""
        spec = provider.get_attention_shard_spec(layer_idx, rank, world_size)
        weights = spec["weights"]
        return cls(
            layer_idx=layer_idx,
            rank=rank,
            world_size=world_size,
            num_local_heads=spec["num_local_attention_heads"],
            num_local_kv_heads=spec["num_local_key_value_heads"],
            head_dim=spec["head_dim"],
            q_weight=weights["q_proj.weight"],
            k_weight=weights["k_proj.weight"],
            v_weight=weights["v_proj.weight"],
            o_weight=weights["o_proj.weight"],
            rope_theta=rope_theta,
        )

    def forward_partial(
        self,
        hidden_states: np.ndarray[Any, Any],
        *,
        past_k: Optional[np.ndarray[Any, Any]] = None,
        past_v: Optional[np.ndarray[Any, Any]] = None,
        position_offset: int = 0,
        is_causal: bool = True,
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """
        Compute rank-local attention and return `(partial_output, new_k, new_v)`.
        Summing `partial_output` across all ranks (`all_reduce_sum`) yields the exact
        full multi-head attention output without an intermediate all-gather.
        """
        hidden_size = self.q_weight.shape[1]
        validate_tensor_shape(hidden_states, (None, None, hidden_size), name="hidden_states")

        x = hidden_states.astype(np.float32, copy=False)
        q = np.matmul(x, self.q_weight.astype(np.float32).T)
        k = np.matmul(x, self.k_weight.astype(np.float32).T)
        v = np.matmul(x, self.v_weight.astype(np.float32).T)

        q = split_attention_heads(q, self.num_local_heads, self.head_dim)
        k = split_attention_heads(k, self.num_local_kv_heads, self.head_dim)
        v = split_attention_heads(v, self.num_local_kv_heads, self.head_dim)

        q, k = apply_rotary_pos_emb(
            q, k, position_offset=position_offset, rope_theta=self.rope_theta
        )

        # Concatenate cached KV states from Member 5 when performing incremental decoding
        if past_k is not None and past_v is not None:
            k_full = np.concatenate([past_k.astype(np.float32), k], axis=2)
            v_full = np.concatenate([past_v.astype(np.float32), v], axis=2)
        else:
            k_full = k
            v_full = v

        k_rep = _repeat_kv(k_full, self.num_queries_per_kv)
        v_rep = _repeat_kv(v_full, self.num_queries_per_kv)

        attn_out = _scaled_dot_product_attention(
            q, k_rep, v_rep, is_causal=is_causal, position_offset=position_offset
        )
        merged = merge_attention_heads(attn_out)

        # Row-parallel projection: [B, S, local_hidden] @ [local_hidden, hidden] -> partial [B, S, hidden]
        partial_output = np.matmul(merged, self.o_weight.astype(np.float32).T).astype(
            hidden_states.dtype, copy=False
        )
        return partial_output, k.astype(hidden_states.dtype), v.astype(hidden_states.dtype)


class DistributedAttentionExecutor:
    """
    Coordinates tensor-parallel attention across `world_size` worker shards and
    synchronizes partial projections using `TensorParallelGroup.all_reduce_sum`.
    """

    def __init__(
        self,
        config: LLMModelConfig,
        shards: List[AttentionWorkerShard],
        group: Optional[TensorParallelGroup] = None,
    ) -> None:
        if not shards:
            raise TensorParallelError("DistributedAttentionExecutor requires at least one shard.")
        self.config = config
        self.shards = sorted(shards, key=lambda s: s.rank)
        self.world_size = len(self.shards)
        self.group = group or TensorParallelGroup(world_size=self.world_size)

    @classmethod
    def from_provider(
        cls,
        config: LLMModelConfig,
        provider: AttentionParallelismProvider,
        layer_idx: int,
        world_size: int,
    ) -> "DistributedAttentionExecutor":
        shards = [
            AttentionWorkerShard.from_provider(
                provider, layer_idx, rank, world_size, rope_theta=config.rope_theta
            )
            for rank in range(world_size)
        ]
        return cls(config=config, shards=shards)

    def forward(
        self,
        hidden_states: np.ndarray[Any, Any],
        *,
        past_kv_by_rank: Optional[Dict[int, Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]] = None,
        position_offset: int = 0,
        is_causal: bool = True,
    ) -> Tuple[np.ndarray[Any, Any], Dict[int, Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]]:
        """Execute distributed attention across all ranks and synchronize via all-reduce."""
        partials: List[np.ndarray[Any, Any]] = []
        new_kv_by_rank: Dict[int, Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}

        for shard in self.shards:
            past_k, past_v = (None, None)
            if past_kv_by_rank and shard.rank in past_kv_by_rank:
                past_k, past_v = past_kv_by_rank[shard.rank]
            partial_out, new_k, new_v = shard.forward_partial(
                hidden_states,
                past_k=past_k,
                past_v=past_v,
                position_offset=position_offset,
                is_causal=is_causal,
            )
            partials.append(partial_out)
            new_kv_by_rank[shard.rank] = (new_k, new_v)

        synchronized_output = self.group.all_reduce_sum(partials)
        return synchronized_output, new_kv_by_rank


class ReferenceSingleNodeAttention:
    """
    Unsharded single-node reference attention implementation used in Week 3 & Week 4
    validation to verify exact numerical equivalence with distributed attention.
    """

    def __init__(
        self,
        config: LLMModelConfig,
        q_weight: np.ndarray[Any, Any],
        k_weight: np.ndarray[Any, Any],
        v_weight: np.ndarray[Any, Any],
        o_weight: np.ndarray[Any, Any],
    ) -> None:
        self._shard = AttentionWorkerShard(
            layer_idx=0,
            rank=0,
            world_size=1,
            num_local_heads=config.num_attention_heads,
            num_local_kv_heads=config.num_key_value_heads or config.num_attention_heads,
            head_dim=config.head_dim,
            q_weight=q_weight,
            k_weight=k_weight,
            v_weight=v_weight,
            o_weight=o_weight,
            rope_theta=config.rope_theta,
        )

    def forward(
        self,
        hidden_states: np.ndarray[Any, Any],
        *,
        position_offset: int = 0,
        is_causal: bool = True,
    ) -> np.ndarray[Any, Any]:
        out, _, _ = self._shard.forward_partial(
            hidden_states, position_offset=position_offset, is_causal=is_causal
        )
        return out


@dataclass(frozen=True)
class AttentionBenchmarkReport:
    """Comparison benchmark between single-node reference and multi-node distributed attention."""

    world_size: int
    batch_size: int
    seq_len: int
    single_node_ms: float
    distributed_ms: float
    max_abs_diff: float
    numerically_equivalent: bool


def benchmark_attention(
    config: LLMModelConfig,
    reference: ReferenceSingleNodeAttention,
    distributed: DistributedAttentionExecutor,
    hidden_states: np.ndarray[Any, Any],
    *,
    atol: float = 1e-4,
) -> AttentionBenchmarkReport:
    """Measure latency and numerical precision delta between reference and distributed attention."""
    t0 = time.perf_counter()
    ref_out = reference.forward(hidden_states)
    single_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dist_out, _ = distributed.forward(hidden_states)
    dist_ms = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(ref_out.astype(np.float64) - dist_out.astype(np.float64))))
    return AttentionBenchmarkReport(
        world_size=distributed.world_size,
        batch_size=hidden_states.shape[0],
        seq_len=hidden_states.shape[1],
        single_node_ms=single_ms,
        distributed_ms=dist_ms,
        max_abs_diff=max_diff,
        numerically_equivalent=bool(max_diff <= atol),
    )
