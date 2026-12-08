"""
Context Parallelism (Ring Attention / DeepSpeed Ulysses style) for ultra-long context windows.
Partitions the sequence dimension across worker nodes and circulates Key-Value blocks
around a logical communication ring while overlapping computation with P2P transfers.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

from dmg.tensor_parallel.memory_efficient_attention import OnlineSoftmaxAccumulator


class RingAttentionCommunicator:
    """
    Manages circular point-to-point (P2P) Key-Value block circulation among ranks.
    Rank r sends its current KV chunk to (r + 1) % P and receives from (r - 1) % P.
    """

    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        self.next_rank = (rank + 1) % world_size
        self.prev_rank = (rank - 1 + world_size) % world_size
        # In-memory simulated message buffers: step -> rank -> (k, v)
        self._shared_ring_bus: Dict[Tuple[int, int], Tuple[List[List[float]], List[List[float]]]] = {}

    def register_step_buffer(
        self,
        step: int,
        k_chunk: List[List[float]],
        v_chunk: List[List[float]],
    ) -> None:
        """Register the outgoing KV chunk for this rank at a specific ring step."""
        self._shared_ring_bus[(step, self.rank)] = (
            copy.deepcopy(k_chunk),
            copy.deepcopy(v_chunk),
        )

    def receive_from_prev(
        self,
        step: int,
    ) -> Tuple[List[List[float]], List[List[float]]]:
        """Fetch the incoming KV chunk originating from prev_rank at this ring step."""
        key = (step, self.prev_rank)
        if key in self._shared_ring_bus:
            return self._shared_ring_bus[key]
        return [], []


class RingSelfAttention:
    """
    Computes Scaled Dot-Product Attention across sequence chunks using Ring Attention.
    Enables infinite-length context scaling by combining Tensor Parallelism with Context Parallelism.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        head_dim: int,
        communicator: RingAttentionCommunicator,
    ):
        self.rank = rank
        self.world_size = world_size
        self.head_dim = head_dim
        self.communicator = communicator
        self.scale = 1.0 / math.sqrt(head_dim)

    def forward_ring(
        self,
        local_q: List[List[float]],
        local_k: List[List[float]],
        local_v: List[List[float]],
        causal_mask: bool = True,
    ) -> List[List[float]]:
        """
        Execute ring attention over world_size steps.
        local_q: [chunk_seq_len, head_dim]
        local_k, local_v: [chunk_seq_len, head_dim]
        """
        chunk_len = len(local_q)
        accumulators = [OnlineSoftmaxAccumulator(self.head_dim) for _ in range(chunk_len)]

        curr_k = copy.deepcopy(local_k)
        curr_v = copy.deepcopy(local_v)

        for step in range(self.world_size):
            # Key/value block currently on this rank belongs to rank:
            kv_rank = (self.rank - step + self.world_size) % self.world_size

            # Register current KV for the next rank in the ring
            self.communicator.register_step_buffer(step, curr_k, curr_v)

            # Compute local chunk scores against current KV chunk
            for i in range(chunk_len):
                global_q_idx = self.rank * chunk_len + i
                scores = []
                for j in range(chunk_len):
                    global_kv_idx = kv_rank * chunk_len + j

                    # Causal masking: attend only if global_kv_idx <= global_q_idx
                    if causal_mask and global_kv_idx > global_q_idx:
                        scores.append(-float("inf"))
                    else:
                        dot = sum(local_q[i][d] * curr_k[j][d] for d in range(self.head_dim)) * self.scale
                        scores.append(dot)

                accumulators[i].update(scores, curr_v)

            # Circulate: fetch incoming KV from previous rank
            next_k, next_v = self.communicator.receive_from_prev(step)
            if next_k and next_v:
                curr_k, curr_v = next_k, next_v

        # Finalize normalized output vectors
        return [acc.finalize() for acc in accumulators]
