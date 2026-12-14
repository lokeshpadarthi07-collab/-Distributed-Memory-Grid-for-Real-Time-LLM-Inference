"""
Distributed SwiGLU Feed-Forward Network (FFN) with Megatron-style Tensor Parallelism
(Member 4).

Partitioning geometry:
- `gate_proj` and `up_proj` are Column-Parallel: `[intermediate_size / world_size, hidden_size]`
- `SiLU(x @ W_gate^T) * (x @ W_up^T)` executes purely locally with zero communication!
- `down_proj` is Row-Parallel: `[hidden_size, intermediate_size / world_size]`
- Partial outputs `[B, S, hidden_size]` are packed via `TensorCommunicator` and
  all-reduced across workers to reconstruct the exact FFN output without data loss.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np

from dmg.attention.tensor_ops import validate_tensor_shape
from dmg.core.exceptions import TensorParallelError
from dmg.core.interfaces import FFNParallelismProvider
from dmg.ffn.tensor_comm import TensorCommunicator, TensorPacket
from dmg.model_loader.config import LLMModelConfig


def silu(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Swish / SiLU activation: `x * sigmoid(x)` computed stably in float32."""
    x_f32 = x.astype(np.float32, copy=False)
    # Numerically stable sigmoid avoiding overflow for large negative values
    sig = np.where(
        x_f32 >= 0,
        1.0 / (1.0 + np.exp(-np.clip(x_f32, -80.0, 80.0))),
        np.exp(np.clip(x_f32, -80.0, 80.0)) / (1.0 + np.exp(np.clip(x_f32, -80.0, 80.0))),
    )
    return (x_f32 * sig).astype(x.dtype, copy=False)


class FFNWorkerShard:
    """Rank-local SwiGLU Feed-Forward shard executed on worker `rank`."""

    def __init__(
        self,
        layer_idx: int,
        rank: int,
        world_size: int,
        gate_weight: np.ndarray[Any, Any],
        up_weight: np.ndarray[Any, Any],
        down_weight: np.ndarray[Any, Any],
    ) -> None:
        self.layer_idx = layer_idx
        self.rank = rank
        self.world_size = world_size
        self.gate_weight = gate_weight
        self.up_weight = up_weight
        self.down_weight = down_weight

    @classmethod
    def from_provider(
        cls,
        provider: FFNParallelismProvider,
        layer_idx: int,
        rank: int,
        world_size: int,
    ) -> "FFNWorkerShard":
        """Build an `FFNWorkerShard` directly from Member 2's sharding provider."""
        spec = provider.get_ffn_shard_spec(layer_idx, rank, world_size)
        weights = spec["weights"]
        return cls(
            layer_idx=layer_idx,
            rank=rank,
            world_size=world_size,
            gate_weight=weights["gate_proj.weight"],
            up_weight=weights["up_proj.weight"],
            down_weight=weights["down_proj.weight"],
        )

    def forward_partial(self, hidden_states: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """
        Compute rank-local SwiGLU intermediate activation and row-parallel down projection.
        Returns partial output `[B, S, hidden_size]` ready for all-reduce reconstruction.
        """
        hidden_size = self.gate_weight.shape[1]
        local_intermediate = self.gate_weight.shape[0]
        validate_tensor_shape(hidden_states, (None, None, hidden_size), name="ffn_input")

        x = hidden_states.astype(np.float32, copy=False)
        gate = np.matmul(x, self.gate_weight.astype(np.float32).T)
        up = np.matmul(x, self.up_weight.astype(np.float32).T)
        activated = silu(gate) * up
        validate_tensor_shape(
            activated, (None, None, local_intermediate), name="ffn_intermediate"
        )

        partial_out = np.matmul(activated, self.down_weight.astype(np.float32).T)
        return partial_out.astype(hidden_states.dtype, copy=False)


class DistributedFFNExecutor:
    """
    Orchestrates distributed SwiGLU FFN execution across `world_size` worker shards,
    transmitting partial activations via `TensorCommunicator` and reconstructing
    the exact final FFN output.
    """

    def __init__(
        self,
        config: LLMModelConfig,
        shards: List[FFNWorkerShard],
        communicator: Optional[TensorCommunicator] = None,
    ) -> None:
        if not shards:
            raise TensorParallelError("DistributedFFNExecutor requires at least one shard.")
        self.config = config
        self.shards = sorted(shards, key=lambda s: s.rank)
        self.world_size = len(self.shards)
        self.communicator = communicator or TensorCommunicator(world_size=self.world_size)

    @classmethod
    def from_provider(
        cls,
        config: LLMModelConfig,
        provider: FFNParallelismProvider,
        layer_idx: int,
        world_size: int,
        *,
        compress_fp16: bool = False,
    ) -> "DistributedFFNExecutor":
        shards = [
            FFNWorkerShard.from_provider(provider, layer_idx, rank, world_size)
            for rank in range(world_size)
        ]
        comm = TensorCommunicator(world_size=world_size, compress_fp16=compress_fp16)
        return cls(config=config, shards=shards, communicator=comm)

    def forward(self, hidden_states: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Run distributed FFN computation across all ranks and reconstruct output."""
        packets: List[TensorPacket] = []
        for shard in self.shards:
            partial = shard.forward_partial(hidden_states)
            pkt = self.communicator.pack_tensor(
                name=f"layer.{shard.layer_idx}.ffn.partial",
                sender_rank=shard.rank,
                tensor=partial,
            )
            packets.append(pkt)
        return self.communicator.all_reduce_packets(
            packets, output_dtype=hidden_states.dtype
        )


class ReferenceSingleNodeFFN:
    """Unsharded single-node SwiGLU FFN for numerical correctness verification."""

    def __init__(
        self,
        gate_weight: np.ndarray[Any, Any],
        up_weight: np.ndarray[Any, Any],
        down_weight: np.ndarray[Any, Any],
    ) -> None:
        self._shard = FFNWorkerShard(
            layer_idx=0,
            rank=0,
            world_size=1,
            gate_weight=gate_weight,
            up_weight=up_weight,
            down_weight=down_weight,
        )

    def forward(self, hidden_states: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return self._shard.forward_partial(hidden_states)


@dataclass(frozen=True)
class FFNBenchmarkReport:
    """Performance and numerical accuracy comparison between reference and distributed FFN."""

    world_size: int
    single_node_ms: float
    distributed_ms: float
    comm_bytes: int
    max_abs_diff: float
    numerically_equivalent: bool


def benchmark_ffn(
    reference: ReferenceSingleNodeFFN,
    distributed: DistributedFFNExecutor,
    hidden_states: np.ndarray[Any, Any],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-3,
) -> FFNBenchmarkReport:
    """Benchmark FFN execution latency, communication bytes, and numerical fidelity."""
    t0 = time.perf_counter()
    ref_out = reference.forward(hidden_states)
    single_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dist_out = distributed.forward(hidden_states)
    dist_ms = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(ref_out.astype(np.float64) - dist_out.astype(np.float64))))
    equiv = bool(np.allclose(ref_out, dist_out, rtol=rtol, atol=atol))
    return FFNBenchmarkReport(
        world_size=distributed.world_size,
        single_node_ms=single_ms,
        distributed_ms=dist_ms,
        comm_bytes=distributed.communicator.stats().bytes_transferred,
        max_abs_diff=max_diff,
        numerically_equivalent=equiv,
    )
