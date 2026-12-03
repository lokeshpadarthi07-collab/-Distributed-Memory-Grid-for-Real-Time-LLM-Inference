"""
Enterprise exception hierarchy for the Distributed Memory Grid across all 6 modules.
"""

from __future__ import annotations


class DMGError(Exception):
    """Base exception for all Distributed Memory Grid errors."""


# Member 1 – Network & Orchestration Errors
class NetworkError(DMGError):
    """Raised when master-worker or inter-node communication fails."""


class WorkerRegistrationError(NetworkError):
    """Raised when a worker node fails registration or handshake."""


class WorkerUnavailableError(NetworkError):
    """Raised when no healthy worker is available to execute a scheduled task."""


class TaskExecutionError(NetworkError):
    """Raised when a distributed task fails on a worker node."""


# Member 2 – Model Loading & Weight Management Errors
class ConfigurationError(DMGError):
    """Raised when model or cluster configuration is invalid or inconsistent."""


class SafetensorsFormatError(DMGError):
    """Raised when a Safetensors file or index is malformed or unreadable."""


class MemoryMapError(DMGError):
    """Raised when OS memory mapping or zero-copy slicing fails."""


class ShapeMismatchError(DMGError):
    """Raised when a loaded or computed tensor's shape/dtype violates specification."""


class IntegrityValidationError(DMGError):
    """Raised when tensor weights fail numerical (NaN/Inf) or checksum validation."""


class ShardDistributionError(DMGError):
    """Raised when preparing or partitioning model weights across worker nodes fails."""


# Member 3 & Member 4 – Tensor Parallelism & Distributed Compute Errors
class TensorParallelError(DMGError):
    """Raised when tensor splitting, merging, or collective synchronization fails."""


class CommunicationSyncError(TensorParallelError):
    """Raised when inter-worker collective barrier or tensor transfer fails."""


# Member 5 – KV-Cache & Memory Management Errors
class KVCacheError(DMGError):
    """Base error for KV-cache allocation, lookup, or lifecycle operations."""


class KVCacheOutOfMemoryError(KVCacheError):
    """Raised when KV-cache block pool is exhausted even after eviction."""


# Member 6 – API Gateway & Inference Lifecycle Errors
class InferenceRequestError(DMGError):
    """Raised when an inference request is invalid or rejected by the gateway."""


class InferenceTimeoutError(InferenceRequestError):
    """Raised when an inference request exceeds its configured execution deadline."""


class QueueFullError(InferenceRequestError):
    """Raised when the API gateway request queue is at maximum capacity."""
