"""
Parallel Attention with Linear Biases (ALiBi) for Distributed Attention.
Computes head-specific geometric slopes and relative token distance biases
partitioned cleanly across tensor-parallel worker ranks.
"""

from __future__ import annotations

import math
from typing import List, Optional

from dmg.tensor_parallel.exceptions import (
    AttentionHeadSplitError,
    InvalidParallelConfigError,
)


class AlibiSlopeCalculator:
    """
    Computes Press et al. (ALiBi) geometric slopes per attention head.
    Supports both power-of-2 head counts and arbitrary head counts via
    standard ALiBi two-tier geometric interpolation.
    """

    @staticmethod
    def _slopes_power_of_2(n: int) -> List[float]:
        """Compute geometric slopes 2^(-8/n * k) for k in 1..n."""
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    @classmethod
    def compute_global_slopes(cls, num_heads: int) -> List[float]:
        """
        Return the complete ordered list of ALiBi slopes for all `num_heads` heads.
        """
        if num_heads <= 0:
            raise InvalidParallelConfigError(
                f"num_heads must be > 0 for ALiBi slopes, got {num_heads}"
            )

        if math.log2(num_heads).is_integer():
            return cls._slopes_power_of_2(num_heads)

        closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
        base_slopes = cls._slopes_power_of_2(closest_power_of_2)
        extra_slopes = cls._slopes_power_of_2(2 * closest_power_of_2)
        # Interleave extra even-indexed slopes to fill remaining heads
        return base_slopes + extra_slopes[0::2][: num_heads - closest_power_of_2]

    @classmethod
    def get_local_slopes(
        cls,
        num_heads: int,
        world_size: int,
        rank: int,
    ) -> List[float]:
        """
        Return only the ALiBi slopes assigned to `rank` under head-parallel partitioning.
        Ensures distributed ranks use global head offsets rather than duplicated local slopes.
        """
        if world_size < 1:
            raise InvalidParallelConfigError(
                f"world_size must be >= 1, got {world_size}"
            )
        if not (0 <= rank < world_size):
            raise InvalidParallelConfigError(
                f"rank must be in [0, {world_size - 1}], got {rank}"
            )
        if num_heads % world_size != 0:
            raise AttentionHeadSplitError(
                f"num_heads ({num_heads}) must be divisible by world_size ({world_size})"
            )

        global_slopes = cls.compute_global_slopes(num_heads)
        heads_per_rank = num_heads // world_size
        start = rank * heads_per_rank
        return global_slopes[start : start + heads_per_rank]


class ParallelAlibiBias:
    """
    Applies rank-local ALiBi relative distance biases to attention score matrices.
    For query position i and key position j, adds slope_h * (j - i).
    """

    def __init__(self, num_heads: int, world_size: int, rank: int):
        self.num_heads = num_heads
        self.world_size = world_size
        self.rank = rank
        self.local_slopes: List[float] = AlibiSlopeCalculator.get_local_slopes(
            num_heads=num_heads,
            world_size=world_size,
            rank=rank,
        )

    @property
    def num_local_heads(self) -> int:
        return len(self.local_slopes)

    def build_bias_matrix(
        self,
        local_head_idx: int,
        seq_q: int,
        seq_k: int,
        past_len: int = 0,
    ) -> List[List[float]]:
        """
        Construct the 2D ALiBi bias matrix [seq_q, seq_k] for a rank-local head.
        Query token at index i corresponds to global position (past_len + i).
        """
        if not (0 <= local_head_idx < len(self.local_slopes)):
            raise AttentionHeadSplitError(
                f"local_head_idx {local_head_idx} out of bounds for {len(self.local_slopes)} local heads"
            )

        slope = self.local_slopes[local_head_idx]
        return [
            [slope * (j - (past_len + i)) for j in range(seq_k)]
            for i in range(seq_q)
        ]

    def apply_bias_to_scores(
        self,
        scores: List[List[float]],
        local_head_idx: int,
        past_len: int = 0,
    ) -> List[List[float]]:
        """Add head-specific ALiBi distance bias in-place-safe to a 2D score matrix."""
        if not scores:
            return []
        seq_q = len(scores)
        seq_k = len(scores[0])
        slope = self.local_slopes[local_head_idx]
        return [
            [scores[i][j] + slope * (j - (past_len + i)) for j in range(seq_k)]
            for i in range(seq_q)
        ]
