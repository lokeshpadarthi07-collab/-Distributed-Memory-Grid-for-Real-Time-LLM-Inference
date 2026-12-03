"""
Member 4 – Distributed Feed-Forward Network & Tensor Communication Module.
"""

from dmg.ffn.distributed_ffn import (
    DistributedFFNExecutor,
    FFNBenchmarkReport,
    FFNWorkerShard,
    ReferenceSingleNodeFFN,
    benchmark_ffn,
    silu,
)
from dmg.ffn.tensor_comm import (
    CommunicationStats,
    TensorCommunicator,
    TensorPacket,
)

__all__ = [
    "CommunicationStats",
    "TensorPacket",
    "TensorCommunicator",
    "silu",
    "FFNWorkerShard",
    "DistributedFFNExecutor",
    "ReferenceSingleNodeFFN",
    "FFNBenchmarkReport",
    "benchmark_ffn",
]
