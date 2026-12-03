"""
Failure-Scenario & Multi-Worker Stress Tests (Week 4 Deliverables).

Covers:
- Missing/malformed config.json & invalid architectural dimensions
- Truncated Safetensors files, out-of-bounds data offsets, byte-size mismatches,
  duplicate tensors across shards, and missing index shard references
- NaN, Inf, and all-zero tensor weight corruption checks
- Multi-worker concurrent shard loading & bit-for-bit reconstruction (`worker_simulator.py`)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from dmg.core.exceptions import (
    ConfigurationError,
    IntegrityValidationError,
    SafetensorsFormatError,
    ShapeMismatchError,
)
from dmg.model_loader.config import ConfigValidator, LLMModelConfig
from dmg.model_loader.mmap_loader import MemoryMappedWeightStore
from dmg.model_loader.safetensors_io import (
    SafetensorsIndex,
    parse_safetensors_header,
    save_safetensors_file,
)
from dmg.model_loader.validator import TensorIntegrityValidator
from dmg.model_loader.worker_simulator import MultiWorkerLoadSimulator


class TestFailureScenarios:
    """Validates graceful failure handling for corrupted, missing, or incompatible checkpoints."""

    def test_missing_and_invalid_config_json(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="not found"):
            LLMModelConfig.from_json(tmp_path / "does_not_exist.json")

        bad_json = tmp_path / "config.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Invalid JSON"):
            LLMModelConfig.from_json(bad_json)

    def test_odd_rope_head_dim_rejected(self) -> None:
        cfg = LLMModelConfig(
            hidden_size=24, num_attention_heads=8, num_key_value_heads=4
        )
        # head_dim = 3 (odd) violates RoPE requirement
        with pytest.raises(ConfigurationError, match="even integer"):
            ConfigValidator.validate(cfg)

    def test_truncated_header_and_out_of_bounds_offsets(self, tmp_path: Path) -> None:
        # 1. Header declares larger size than actual file
        trunc = tmp_path / "truncated.safetensors"
        trunc.write_bytes(struct.pack("<Q", 4096) + b'{"a": {}}')
        with pytest.raises(SafetensorsFormatError, match="exceeds file size"):
            parse_safetensors_header(trunc)

        # 2. Valid JSON header with out-of-bounds data_offsets
        header_bytes = json.dumps(
            {
                "weight": {
                    "dtype": "F32",
                    "shape": [4, 4],
                    "data_offsets": [0, 9999],
                }
            }
        ).encode("utf-8")
        oob = tmp_path / "oob.safetensors"
        oob.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * 64)
        with pytest.raises(SafetensorsFormatError, match="Out-of-bounds"):
            parse_safetensors_header(oob)

    def test_missing_shard_and_duplicate_tensor_in_multi_shard_dir(
        self, tmp_path: Path
    ) -> None:
        # Missing shard referenced in index.json
        idx_dir = tmp_path / "missing_shard_ckpt"
        idx_dir.mkdir()
        (idx_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}),
            encoding="utf-8",
        )
        with pytest.raises(SafetensorsFormatError, match="does not exist"):
            SafetensorsIndex(idx_dir)

        # Duplicate tensor across two shard files
        dup_dir = tmp_path / "dup_tensor_ckpt"
        dup_dir.mkdir()
        arr = np.ones((4, 4), dtype=np.float32)
        save_safetensors_file({"dup.weight": arr}, dup_dir / "shard1.safetensors")
        save_safetensors_file({"dup.weight": arr}, dup_dir / "shard2.safetensors")
        with pytest.raises(SafetensorsFormatError, match="Duplicate tensor"):
            SafetensorsIndex(dup_dir)

    def test_inf_and_all_zero_weight_detection(
        self, tiny_model_config: LLMModelConfig
    ) -> None:
        validator = TensorIntegrityValidator(tiny_model_config)
        shape = (tiny_model_config.vocab_size, tiny_model_config.hidden_size)

        inf_tensor = np.ones(shape, dtype=np.float32)
        inf_tensor[1, 1] = np.inf
        with pytest.raises(IntegrityValidationError, match="has_inf=True"):
            validator.validate_single_tensor("model.embed_tokens.weight", inf_tensor)

        zero_tensor = np.zeros(shape, dtype=np.float32)
        with pytest.raises(IntegrityValidationError, match="all zeros"):
            validator.validate_single_tensor(
                "model.embed_tokens.weight", zero_tensor, disallow_all_zeros=True
            )

    def test_missing_required_tensors_in_store(
        self, tmp_path: Path, tiny_model_config: LLMModelConfig
    ) -> None:
        incomplete_dir = tmp_path / "incomplete_ckpt"
        incomplete_dir.mkdir()
        save_safetensors_file(
            {"model.norm.weight": np.ones((tiny_model_config.hidden_size,), dtype=np.float32)},
            incomplete_dir / "model.safetensors",
        )
        validator = TensorIntegrityValidator(tiny_model_config)
        with MemoryMappedWeightStore(incomplete_dir) as store:
            with pytest.raises(ShapeMismatchError, match="missing"):
                validator.validate_store(store, strict_coverage=True)


class TestMultiWorkerConcurrentSimulation:
    """Tests concurrent multi-worker loading, checksum verification, and reconstruction."""

    def test_concurrent_four_worker_simulation(
        self,
        tmp_path: Path,
        multi_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
    ) -> None:
        ckpt_dir, config, _ = multi_shard_checkpoint
        simulator = MultiWorkerLoadSimulator(ckpt_dir, config=config)

        report = simulator.run_simulation(
            world_size=4, staging_dir=tmp_path / "worker_shards"
        )
        assert report.all_workers_succeeded
        assert report.reconstruction_verified
        assert report.world_size == 4
        assert report.wall_clock_ms >= 0.0
        assert len(report.worker_metrics) == 4
        for rank, metrics in report.worker_metrics.items():
            assert metrics.rank == rank
            assert metrics.checksums_verified
            assert metrics.total_bytes_loaded > 0
