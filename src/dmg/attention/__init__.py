"""
Member 3 – Distributed Attention & Tensor Parallelism Module.
"""

from dmg.attention.distributed_attention import (
    AttentionBenchmarkReport,
    AttentionWorkerShard,
    DistributedAttentionExecutor,
    ReferenceSingleNodeAttention,
    benchmark_attention,
)
from dmg.attention.parallel_group import (
    HAS_TORCH_DIST,
    CollectiveMetrics,
    TensorParallelGroup,
)
from dmg.attention.rotary import (
    apply_rotary_pos_emb,
    compute_rope_cos_sin,
    rms_norm,
    stable_softmax,
)
from dmg.attention.tensor_ops import (
    merge_attention_heads,
    merge_tensors_along_dim,
    split_attention_heads,
    split_tensor_along_dim,
    validate_tensor_shape,
)

__all__ = [
    "HAS_TORCH_DIST",
    "CollectiveMetrics",
    "TensorParallelGroup",
    "validate_tensor_shape",
    "split_tensor_along_dim",
    "merge_tensors_along_dim",
    "split_attention_heads",
    "merge_attention_heads",
    "rms_norm",
    "stable_softmax",
    "compute_rope_cos_sin",
    "apply_rotary_pos_emb",
    "AttentionWorkerShard",
    "DistributedAttentionExecutor",
    "ReferenceSingleNodeAttention",
    "AttentionBenchmarkReport",
    "benchmark_attention",
]
