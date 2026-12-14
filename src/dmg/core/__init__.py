"""
Core shared abstractions, interfaces, logging, and exception hierarchy for the
Distributed Memory Grid across all 6 team modules.
"""

from dmg.core.exceptions import (
    CommunicationSyncError,
    ConfigurationError,
    DMGError,
    InferenceRequestError,
    InferenceTimeoutError,
    IntegrityValidationError,
    KVCacheError,
    KVCacheOutOfMemoryError,
    MemoryMapError,
    NetworkError,
    QueueFullError,
    SafetensorsFormatError,
    ShapeMismatchError,
    ShardDistributionError,
    TaskExecutionError,
    TensorParallelError,
    WorkerRegistrationError,
    WorkerUnavailableError,
)
from dmg.core.interfaces import (
    AttentionParallelismProvider,
    FFNParallelismProvider,
    TensorMetadata,
    WeightLoaderProtocol,
    WorkerShardTarget,
)
from dmg.core.logging_config import (
    StructuredJSONFormatter,
    correlation_id_ctx,
    get_logger,
    request_id_ctx,
)

__all__ = [
    "DMGError",
    "NetworkError",
    "WorkerRegistrationError",
    "WorkerUnavailableError",
    "TaskExecutionError",
    "ConfigurationError",
    "SafetensorsFormatError",
    "MemoryMapError",
    "ShapeMismatchError",
    "IntegrityValidationError",
    "ShardDistributionError",
    "TensorParallelError",
    "CommunicationSyncError",
    "KVCacheError",
    "KVCacheOutOfMemoryError",
    "InferenceRequestError",
    "InferenceTimeoutError",
    "QueueFullError",
    "TensorMetadata",
    "WorkerShardTarget",
    "WeightLoaderProtocol",
    "AttentionParallelismProvider",
    "FFNParallelismProvider",
    "StructuredJSONFormatter",
    "get_logger",
    "request_id_ctx",
    "correlation_id_ctx",
]
