"""
Distributed Memory Grid - Member 3: Tensor Parallelism (Attention Heads).
"""

from __future__ import annotations

from dmg.tensor_parallel.alibi import (
    AlibiSlopeCalculator,
    ParallelAlibiBias,
)
from dmg.tensor_parallel.attention import (
    ColumnParallelLinear,
    ParallelSelfAttention,
    RowParallelLinear,
)
from dmg.tensor_parallel.benchmarking import (
    BenchmarkResult,
    DistributedAttentionBenchmarker,
)
from dmg.tensor_parallel.communicator import (
    MockCommunicator,
    MockCommunicatorGroup,
    TorchDistributedCommunicator,
    create_communicator,
)
from dmg.tensor_parallel.compression import (
    ActivationCompressor,
    CompressedTensor,
    QuantizationPrecision,
    QuantizedCommunicator,
)
from dmg.tensor_parallel.config import (
    AttentionType,
    CommBackend,
    ParallelAttentionConfig,
    TensorParallelConfig,
)
from dmg.tensor_parallel.context_parallel import (
    RingAttentionCommunicator,
    RingSelfAttention,
)
from dmg.tensor_parallel.debugger import (
    AttentionDiscrepancyDebugger,
    DiscrepancyReport,
)
from dmg.tensor_parallel.input_distribution import AttentionInputDistributor
from dmg.tensor_parallel.validator import TensorShapeValidator
from dmg.tensor_parallel.engine import DistributedInferenceEngine
from dmg.tensor_parallel.exceptions import (
    AttentionHeadSplitError,
    CommunicationSyncError,
    HeadReconstructionError,
    InvalidParallelConfigError,
    ParallelShapeMismatchError,
    TensorParallelError,
)
from dmg.tensor_parallel.interfaces import (
    CommunicatorProtocol,
    ParallelAttentionProtocol,
    TensorSplitterProtocol,
)
from dmg.tensor_parallel.kv_cache import (
    DistributedKVCacheManager,
    RankKVCacheState,
)
from dmg.tensor_parallel.memory_efficient_attention import (
    ChunkedAttentionKernel,
    OnlineSoftmaxAccumulator,
)
from dmg.tensor_parallel.orchestrator import (
    MasterWorkerAttentionCoordinator,
    SingleNodeReferenceAttention,
)
from dmg.tensor_parallel.paged_cache import (
    BlockTable,
    PagedKVCacheManager,
    PhysicalBlock,
)
from dmg.tensor_parallel.pipeline import EndToEndInferencePipeline
from dmg.tensor_parallel.profiler import (
    ProfilingRecord,
    TensorParallelProfiler,
)
from dmg.tensor_parallel.resilience import (
    FaultTolerantCommunicator,
    NodeHealthStatus,
    RankHeartbeat,
)
from dmg.tensor_parallel.rotary import (
    GQAHeadExpander,
    RotaryEmbedding,
)
from dmg.tensor_parallel.sequence_parallel import (
    SequenceParallelAttentionBlock,
    SequenceParallelCoordinator,
)
from dmg.tensor_parallel.sharding import (
    AttentionHeadSharder,
    AttentionShardManifest,
    HeadPartition,
)
from dmg.tensor_parallel.speculative import (
    SpeculativeAttentionVerifier,
    SpeculativeTreeMask,
)
from dmg.tensor_parallel.splitting import TensorMerger, TensorSplitter
from dmg.tensor_parallel.synchronizer import (
    AttentionOutputSynchronizer,
    TensorParallelAttentionBlock,
)

__all__ = [
    "AttentionType",
    "CommBackend",
    "TensorParallelConfig",
    "ParallelAttentionConfig",
    "TensorParallelError",
    "InvalidParallelConfigError",
    "AttentionHeadSplitError",
    "ParallelShapeMismatchError",
    "CommunicationSyncError",
    "HeadReconstructionError",
    "CommunicatorProtocol",
    "TensorSplitterProtocol",
    "ParallelAttentionProtocol",
    "TensorSplitter",
    "TensorMerger",
    "MockCommunicator",
    "MockCommunicatorGroup",
    "TorchDistributedCommunicator",
    "create_communicator",
    "AttentionHeadSharder",
    "HeadPartition",
    "AttentionShardManifest",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "ParallelSelfAttention",
    "AttentionOutputSynchronizer",
    "TensorParallelAttentionBlock",
    "DistributedKVCacheManager",
    "RankKVCacheState",
    "TensorParallelProfiler",
    "ProfilingRecord",
    "DistributedInferenceEngine",
    "RotaryEmbedding",
    "GQAHeadExpander",
    "ChunkedAttentionKernel",
    "OnlineSoftmaxAccumulator",
    "PhysicalBlock",
    "BlockTable",
    "PagedKVCacheManager",
    "QuantizationPrecision",
    "CompressedTensor",
    "ActivationCompressor",
    "QuantizedCommunicator",
    "SpeculativeTreeMask",
    "SpeculativeAttentionVerifier",
    "TensorShapeValidator",
    "AttentionInputDistributor",
    "NodeHealthStatus",
    "RankHeartbeat",
    "FaultTolerantCommunicator",
    "SingleNodeReferenceAttention",
    "MasterWorkerAttentionCoordinator",
    "AttentionDiscrepancyDebugger",
    "DiscrepancyReport",
    "BenchmarkResult",
    "DistributedAttentionBenchmarker",
    "EndToEndInferencePipeline",
    "RingAttentionCommunicator",
    "RingSelfAttention",
    "AlibiSlopeCalculator",
    "ParallelAlibiBias",
    "SequenceParallelCoordinator",
    "SequenceParallelAttentionBlock",
]
