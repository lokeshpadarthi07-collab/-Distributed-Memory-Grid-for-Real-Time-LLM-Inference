"""
Unit & Integration Tests for Member 4 – Distributed Feed-Forward Network (SwiGLU)
and Tensor Communication / Reconstruction.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from dmg.core.exceptions import CommunicationSyncError, IntegrityValidationError
from dmg.ffn import (
    DistributedFFNExecutor,
    ReferenceSingleNodeFFN,
    TensorCommunicator,
    TensorPacket,
    benchmark_ffn,
)
from dmg.model_loader.config import LLMModelConfig
from dmg.model_loader.loader import LLMWeightLoader


@pytest.mark.parametrize("world_size", [2, 4])
def test_distributed_ffn_matches_reference_without_data_loss(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
    world_size: int,
) -> None:
    ckpt_dir, config, weights = single_shard_checkpoint
    rng = np.random.default_rng(31)
    hidden = rng.standard_normal((2, 5, config.hidden_size)).astype(np.float32)

    ref = ReferenceSingleNodeFFN(
        gate_weight=weights["model.layers.0.mlp.gate_proj.weight"],
        up_weight=weights["model.layers.0.mlp.up_proj.weight"],
        down_weight=weights["model.layers.0.mlp.down_proj.weight"],
    )

    with LLMWeightLoader(ckpt_dir) as loader:
        dist_ffn = DistributedFFNExecutor.from_provider(
            config=config, provider=loader, layer_idx=0, world_size=world_size
        )
        report = benchmark_ffn(ref, dist_ffn, hidden, rtol=1e-4, atol=1e-3)
        assert report.numerically_equivalent
        assert report.max_abs_diff < 1e-3
        assert report.comm_bytes > 0


def test_tensor_communicator_checksum_tamper_and_stage_barrier() -> None:
    comm = TensorCommunicator(world_size=2, verify_checksums=True, compress_fp16=False)
    arr = np.ones((2, 4), dtype=np.float32) * 3.5
    pkt = comm.pack_tensor("act", sender_rank=0, tensor=arr)
    restored = comm.unpack_tensor(pkt)
    assert np.array_equal(arr, restored)

    # Corrupted payload must trigger IntegrityValidationError
    bad_pkt = TensorPacket(
        name=pkt.name,
        sender_rank=pkt.sender_rank,
        shape=pkt.shape,
        dtype=pkt.dtype,
        payload=b"\x00" * len(pkt.payload),
        sha256=pkt.sha256,
    )
    with pytest.raises(IntegrityValidationError, match="Corrupted activation packet"):
        comm.unpack_tensor(bad_pkt)

    # Missing rank packet raises CommunicationSyncError
    with pytest.raises(CommunicationSyncError):
        comm.all_reduce_packets([pkt])

    # Async stage barrier releases once all ranks arrive
    async def _run_barrier() -> None:
        await asyncio.gather(
            comm.stage_barrier("ffn-stage-0"),
            comm.stage_barrier("ffn-stage-0"),
        )

    asyncio.run(_run_barrier())
