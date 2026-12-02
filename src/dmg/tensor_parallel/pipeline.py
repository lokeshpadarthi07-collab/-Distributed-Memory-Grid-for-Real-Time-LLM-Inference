"""
End-to-end distributed autoregressive inference pipeline.
Integrates RMSNorm, multi-layer ParallelSelfAttention, KV-caching, and greedy sampling across ranks.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

from dmg.tensor_parallel.config import ParallelAttentionConfig
from dmg.tensor_parallel.kv_cache import DistributedKVCacheManager
from dmg.tensor_parallel.synchronizer import TensorParallelAttentionBlock


def _rmsnorm_1d(x: List[float], weight: List[float], eps: float = 1e-6) -> List[float]:
    """Root Mean Square Normalization (RMSNorm) over a 1D vector."""
    dim = len(x)
    mean_sq = sum(v * v for v in x) / max(1, dim)
    scale = 1.0 / math.sqrt(mean_sq + eps)
    return [x[i] * scale * weight[i] for i in range(dim)]


class EndToEndInferencePipeline:
    """
    Coordinates multi-layer distributed attention inference with RMSNorm and token generation.
    """

    def __init__(
        self,
        config: ParallelAttentionConfig,
        attention_blocks: List[TensorParallelAttentionBlock],
        vocab_size: int = 16,
    ):
        self.config = config
        self.attention_blocks = attention_blocks
        self.vocab_size = vocab_size
        self.hidden_size = config.hidden_size
        self.kv_cache = DistributedKVCacheManager(config)

        # Norm weights initialized to 1.0
        self.norm_weight = [1.0] * self.hidden_size
        # Embedding and language model head weights
        self.embed_table = [
            [0.1 * ((v * 3 + d) % 7) for d in range(self.hidden_size)]
            for v in range(vocab_size)
        ]

    def forward_step(
        self,
        token_ids: List[int],
        step_id: str,
    ) -> List[List[float]]:
        """
        Run forward pass for a sequence of token IDs through the full pipeline.
        Returns final normalized activations: [seq_len, hidden_size].
        """
        # 1. Embedding lookup
        activations = [self.embed_table[tid % self.vocab_size] for tid in token_ids]

        # 2. Sequential multi-layer execution
        curr = activations
        for layer_idx, block in enumerate(self.attention_blocks):
            # Pre-attention RMSNorm
            normed = [_rmsnorm_1d(row, self.norm_weight) for row in curr]

            # Attention forward + All-Reduce sync + residual addition
            op_id = f"{step_id}_l{layer_idx}"
            curr = block.forward(
                hidden_states=normed,
                residual=curr,
                causal_mask=True,
                sync_op_id=op_id,
            )

        # Final RMSNorm
        return [_rmsnorm_1d(row, self.norm_weight) for row in curr]

    def generate_next_token(
        self,
        prompt_tokens: List[int],
        step_idx: int = 0,
    ) -> int:
        """Greedy autoregressive single-token prediction."""
        acts = self.forward_step(prompt_tokens, step_id=f"gen_{step_idx}")
        last_hidden = acts[-1]

        # Compute dot product against embedding table (tied weights LM head)
        logits = [
            sum(last_hidden[d] * self.embed_table[v][d] for d in range(self.hidden_size))
            for v in range(self.vocab_size)
        ]

        # Argmax
        best_token = 0
        best_logit = logits[0]
        for v in range(1, self.vocab_size):
            if logits[v] > best_logit:
                best_logit = logits[v]
                best_token = v

        return best_token
