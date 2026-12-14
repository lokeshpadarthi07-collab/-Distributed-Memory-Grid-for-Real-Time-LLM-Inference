"""
Multi-Worker Concurrent Weight Loading & Reconstruction Simulator (Week 4).

Simulates concurrent worker nodes loading their assigned `.safetensors` shards
simultaneously, validating per-worker SHA-256 digests, measuring multi-worker
startup latency, and verifying lossless full-model reconstruction.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from dmg.core.exceptions import IntegrityValidationError, ShardDistributionError
from dmg.core.interfaces import WorkerShardTarget
from dmg.model_loader.config import LLMModelConfig
from dmg.model_loader.loader import LLMWeightLoader
from dmg.model_loader.mmap_loader import MemoryMappedWeightStore
from dmg.model_loader.sharding import NodeShardPackage, WeightDistributor
from dmg.model_loader.validator import TensorIntegrityValidator


@dataclass(frozen=True)
class WorkerLoadMetrics:
    """Latency and verification metrics captured for one simulated worker node."""

    node_id: str
    rank: int
    world_size: int
    tensors_loaded: int
    total_bytes_loaded: int
    load_latency_ms: float
    checksums_verified: bool


@dataclass
class MultiWorkerSimulationReport:
    """Aggregate report across all concurrent worker nodes."""

    model_name: str
    world_size: int
    wall_clock_ms: float
    reconstruction_verified: bool
    all_workers_succeeded: bool
    worker_metrics: Dict[int, WorkerLoadMetrics] = field(default_factory=dict)


class MultiWorkerLoadSimulator:
    """
    Exports distributed worker shard files and concurrently loads them across
    simulated worker threads to validate Member 2's multi-node loading pipeline
    end-to-end (distribution -> disk/mmap -> verification -> reconstruction).
    """

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        config: LLMModelConfig | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.config = config

    def _load_single_worker(
        self,
        worker: WorkerShardTarget,
        shard_path: Path,
        expected_package: NodeShardPackage,
    ) -> Tuple[WorkerLoadMetrics, Dict[str, np.ndarray[Any, Any]]]:
        t0 = time.perf_counter()
        loaded_tensors: Dict[str, np.ndarray[Any, Any]] = {}
        total_bytes = 0

        with MemoryMappedWeightStore(shard_path) as worker_store:
            for name in worker_store.list_tensors():
                arr = worker_store.get_tensor(name, copy=True)
                desc = expected_package.descriptors[name]
                if desc.sha256:
                    actual_sha = TensorIntegrityValidator.compute_sha256(arr)
                    if actual_sha != desc.sha256:
                        raise IntegrityValidationError(
                            f"Worker rank {worker.rank} checksum mismatch for '{name}'"
                        )
                loaded_tensors[name] = arr
                total_bytes += arr.nbytes

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = WorkerLoadMetrics(
            node_id=worker.node_id,
            rank=worker.rank,
            world_size=worker.world_size,
            tensors_loaded=len(loaded_tensors),
            total_bytes_loaded=total_bytes,
            load_latency_ms=elapsed_ms,
            checksums_verified=True,
        )
        return metrics, loaded_tensors

    def run_simulation(
        self,
        world_size: int,
        staging_dir: Union[str, Path],
    ) -> MultiWorkerSimulationReport:
        """
        Partition model weights for `world_size` workers, export per-node `.safetensors`
        shards into `staging_dir`, load all nodes concurrently, and verify lossless
        bit-for-bit reconstruction against the source checkpoint.
        """
        if world_size <= 0:
            raise ShardDistributionError(f"world_size must be >= 1, got {world_size}")

        workers = [
            WorkerShardTarget(
                node_id=f"sim-worker-{r}",
                rank=r,
                world_size=world_size,
                port=50051 + r,
            )
            for r in range(world_size)
        ]

        staging = Path(staging_dir)
        staging.mkdir(parents=True, exist_ok=True)

        with LLMWeightLoader(self.checkpoint_dir, config=self.config) as loader:
            packages = loader.prepare_distributed_shards(workers, validate=True)
            shard_paths: Dict[int, Path] = {
                rank: pkg.export_safetensors(staging)
                for rank, pkg in packages.items()
            }

            worker_metrics: Dict[int, WorkerLoadMetrics] = {}
            worker_tensors: Dict[int, Dict[str, np.ndarray[Any, Any]]] = {}

            wall_start = time.perf_counter()
            with ThreadPoolExecutor(
                max_workers=world_size, thread_name_prefix="dmg-sim-worker"
            ) as executor:
                futures = {
                    executor.submit(
                        self._load_single_worker,
                        worker,
                        shard_paths[worker.rank],
                        packages[worker.rank],
                    ): worker.rank
                    for worker in workers
                }
                for fut in as_completed(futures):
                    rank = futures[fut]
                    metrics, tensors = fut.result()
                    worker_metrics[rank] = metrics
                    worker_tensors[rank] = tensors

            wall_clock_ms = (time.perf_counter() - wall_start) * 1000.0

            # Verify bit-for-bit lossless reconstruction against original memory-mapped store
            for tensor_name in loader.list_tensors():
                original = loader.store.get_tensor(tensor_name, copy=False)
                shards = [
                    (packages[r].descriptors[tensor_name], worker_tensors[r][tensor_name])
                    for r in range(world_size)
                ]
                reconstructed = WeightDistributor.reconstruct_sharded_tensor(shards)
                if not np.array_equal(original, reconstructed):
                    raise IntegrityValidationError(
                        f"Lossless reconstruction failed for tensor '{tensor_name}' across {world_size} workers"
                    )

            return MultiWorkerSimulationReport(
                model_name=loader.config.model_name_or_path,
                world_size=world_size,
                wall_clock_ms=wall_clock_ms,
                reconstruction_verified=True,
                all_workers_succeeded=len(worker_metrics) == world_size,
                worker_metrics=worker_metrics,
            )
