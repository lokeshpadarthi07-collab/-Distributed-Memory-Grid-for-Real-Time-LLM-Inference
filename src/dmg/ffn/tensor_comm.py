"""
Tensor Communication, Checksummed Transfer, Stage Synchronization,
and Output Reconstruction Utilities (Member 4).
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dmg.core.exceptions import CommunicationSyncError, IntegrityValidationError


@dataclass(frozen=True)
class TensorPacket:
    """Serialized activation or gradient tensor packet transmitted between workers."""

    name: str
    sender_rank: int
    shape: Tuple[int, ...]
    dtype: str
    payload: bytes
    sha256: str
    compressed_fp16: bool = False


@dataclass(frozen=True)
class CommunicationStats:
    """Telemetry snapshot of tensor communication overhead."""

    packets_sent: int
    packets_received: int
    bytes_transferred: int
    total_comm_ms: float


class TensorCommunicator:
    """
    Handles activation tensor serialization, optional FP16 wire compression,
    integrity verification, async stage synchronization barriers, and
    lossless output reconstruction across FFN and Attention workers.
    """

    def __init__(
        self,
        world_size: int,
        *,
        verify_checksums: bool = True,
        compress_fp16: bool = False,
    ) -> None:
        if world_size <= 0:
            raise CommunicationSyncError(f"world_size must be >= 1, got {world_size}")
        self.world_size = world_size
        self.verify_checksums = verify_checksums
        self.compress_fp16 = compress_fp16
        self._packets_sent = 0
        self._packets_received = 0
        self._bytes_transferred = 0
        self._total_comm_ms = 0.0
        self._stage_events: Dict[str, asyncio.Event] = {}
        self._stage_arrivals: Dict[str, int] = {}

    def pack_tensor(
        self, name: str, sender_rank: int, tensor: np.ndarray[Any, Any]
    ) -> TensorPacket:
        """Serialize a NumPy tensor into a checksummed `TensorPacket`."""
        t0 = time.perf_counter()
        use_fp16 = self.compress_fp16 and tensor.dtype == np.float32
        arr = (
            np.ascontiguousarray(tensor.astype(np.float16))
            if use_fp16
            else np.ascontiguousarray(tensor)
        )
        raw = arr.tobytes()
        digest = hashlib.sha256(raw).hexdigest() if self.verify_checksums else ""

        self._packets_sent += 1
        self._bytes_transferred += len(raw)
        self._total_comm_ms += (time.perf_counter() - t0) * 1000.0

        return TensorPacket(
            name=name,
            sender_rank=sender_rank,
            shape=tuple(arr.shape),
            dtype=str(arr.dtype),
            payload=raw,
            sha256=digest,
            compressed_fp16=use_fp16,
        )

    def unpack_tensor(
        self,
        packet: TensorPacket,
        *,
        target_dtype: Optional[np.dtype[Any]] = None,
    ) -> np.ndarray[Any, Any]:
        """Verify packet integrity and reconstruct the NumPy tensor."""
        t0 = time.perf_counter()
        if self.verify_checksums and packet.sha256:
            actual = hashlib.sha256(packet.payload).hexdigest()
            if actual != packet.sha256:
                raise IntegrityValidationError(
                    f"Corrupted activation packet '{packet.name}' from rank {packet.sender_rank}"
                )

        arr = np.frombuffer(packet.payload, dtype=np.dtype(packet.dtype)).reshape(packet.shape).copy()
        if target_dtype is not None and arr.dtype != target_dtype:
            arr = arr.astype(target_dtype)
        elif packet.compressed_fp16:
            arr = arr.astype(np.float32)

        self._packets_received += 1
        self._total_comm_ms += (time.perf_counter() - t0) * 1000.0
        return arr

    def all_reduce_packets(
        self,
        packets: Sequence[TensorPacket],
        *,
        output_dtype: np.dtype[Any] = np.dtype(np.float32),
    ) -> np.ndarray[Any, Any]:
        """
        Reconstruct final FFN outputs by verifying and summing partial packets
        from every worker rank in float64 precision without data loss.
        """
        if len(packets) != self.world_size:
            raise CommunicationSyncError(
                f"Expected {self.world_size} worker packets for reconstruction, got {len(packets)}"
            )
        ordered = sorted(packets, key=lambda p: p.sender_rank)
        arrays = [self.unpack_tensor(p, target_dtype=output_dtype) for p in ordered]
        expected_shape = arrays[0].shape
        acc = np.zeros(expected_shape, dtype=np.float64)
        for rank_idx, arr in enumerate(arrays):
            if arr.shape != expected_shape:
                raise CommunicationSyncError(
                    f"Activation shape mismatch on rank {rank_idx}: expected {expected_shape}, got {arr.shape}"
                )
            acc += arr.astype(np.float64)
        return acc.astype(output_dtype)

    async def stage_barrier(self, stage_id: str, timeout: float = 5.0) -> None:
        """Async synchronization barrier across all `world_size` worker stages."""
        if stage_id not in self._stage_events:
            self._stage_events[stage_id] = asyncio.Event()
            self._stage_arrivals[stage_id] = 0

        self._stage_arrivals[stage_id] += 1
        if self._stage_arrivals[stage_id] >= self.world_size:
            self._stage_events[stage_id].set()

        try:
            await asyncio.wait_for(self._stage_events[stage_id].wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise CommunicationSyncError(
                f"Stage barrier '{stage_id}' timed out with "
                f"{self._stage_arrivals[stage_id]}/{self.world_size} workers arrived."
            ) from exc

    def stats(self) -> CommunicationStats:
        return CommunicationStats(
            packets_sent=self._packets_sent,
            packets_received=self._packets_received,
            bytes_transferred=self._bytes_transferred,
            total_comm_ms=self._total_comm_ms,
        )
