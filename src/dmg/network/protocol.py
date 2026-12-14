"""
Wire protocol definitions, worker lifecycle states, heartbeat payloads,
and task dispatch messages for Member 1's Master-Worker Network Architecture.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class WorkerStatus(str, Enum):
    """Operational lifecycle states tracked by Master's WorkerRegistry."""

    ACTIVE = "Active"
    BUSY = "Busy"
    FAILED = "Failed"
    DISCONNECTED = "Disconnected"


class RPCMethod(str, Enum):
    """Canonical RPC methods mirroring `dmg_cluster.proto`."""

    REGISTER_WORKER = "RegisterWorker"
    HEARTBEAT = "SendHeartbeat"
    EXECUTE_TASK = "ExecuteTask"
    BARRIER_SYNC = "BarrierSync"
    PING = "Ping"


@dataclass
class WorkerRecord:
    """Live registration and health record for a worker node in the cluster."""

    node_id: str
    host: str
    port: int
    rank: int
    world_size: int
    status: WorkerStatus = WorkerStatus.ACTIVE
    memory_capacity_bytes: int = 0
    memory_utilization: float = 0.0
    active_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    registered_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    session_token: str = ""
    capabilities: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass(frozen=True)
class HeartbeatMessage:
    """Periodic liveness signal sent from worker to master."""

    node_id: str
    status: WorkerStatus
    active_tasks: int = 0
    memory_utilization: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class DistributedTask:
    """Unit of distributed computation dispatched by Master to a Worker."""

    task_id: str
    request_id: str
    operation: str  # e.g., "ATTENTION_FORWARD", "FFN_FORWARD", "LAYER_FORWARD", "PING"
    layer_idx: int = 0
    target_rank: Optional[int] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    max_retries: int = 2
    assigned_node_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)


@dataclass
class TaskResult:
    """Result envelope returned by a worker node after task execution."""

    task_id: str
    node_id: str
    success: bool
    outputs: Dict[str, Any] = field(default_factory=dict)
    execution_time_ms: float = 0.0
    error_message: str = ""


def encode_ndarray(arr: np.ndarray[Any, Any]) -> Dict[str, Any]:
    """Encode a NumPy array into a compact JSON/wire-safe dictionary."""
    contig = np.ascontiguousarray(arr)
    return {
        "__ndarray__": True,
        "dtype": str(contig.dtype),
        "shape": list(contig.shape),
        "data_b64": base64.b64encode(contig.tobytes()).decode("ascii"),
    }


def decode_ndarray(obj: Dict[str, Any]) -> np.ndarray[Any, Any]:
    """Decode a wire-encoded dictionary back into a NumPy array."""
    raw = base64.b64decode(obj["data_b64"].encode("ascii"))
    return np.frombuffer(raw, dtype=np.dtype(obj["dtype"])).reshape(tuple(obj["shape"])).copy()


def serialize_rpc_payload(data: Any) -> bytes:
    """Serialize arbitrary RPC dictionaries (including embedded NumPy arrays) to UTF-8 JSON bytes."""

    def _transform(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return encode_ndarray(obj)
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, dict):
            return {k: _transform(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_transform(v) for v in obj]
        return obj

    return json.dumps(_transform(data), separators=(",", ":")).encode("utf-8")


def deserialize_rpc_payload(raw: bytes) -> Any:
    """Deserialize wire bytes back into Python objects with restored NumPy arrays."""

    def _restore(obj: Any) -> Any:
        if isinstance(obj, dict):
            if obj.get("__ndarray__") is True:
                return decode_ndarray(obj)
            return {k: _restore(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_restore(v) for v in obj]
        return obj

    return _restore(json.loads(raw.decode("utf-8")))
