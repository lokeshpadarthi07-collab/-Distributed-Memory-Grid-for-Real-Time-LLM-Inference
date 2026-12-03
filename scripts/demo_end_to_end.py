"""
End-to-End Runnable Demonstration of the Distributed Memory Grid
(All 6 Team Modules Integrated).

Creates a temporary Hugging Face Safetensors checkpoint, boots the Master Server
and 2 Worker Nodes over Asyncio RPC, partitions & distributes sharded Attention +
FFN weights, runs standard and streaming FastAPI inference requests, and prints
system health, memory profiling, and latency metrics.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from dmg.api import create_app
from dmg.engine import DistributedInferenceEngine
from dmg.model_loader import LLMModelConfig, save_safetensors_file


def create_demo_checkpoint(target_dir: Path) -> LLMModelConfig:
    """Create a compact GQA Transformer checkpoint in Safetensors format."""
    config = LLMModelConfig(
        model_name_or_path="dmg-llama-demo-gqa",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=512,
        torch_dtype="F32",
    )
    config.save_json(target_dir / "config.json")
    rng = np.random.default_rng(42)
    weights = {
        name: rng.standard_normal(shape).astype(np.float32) * 0.05
        for name, shape in config.expected_tensor_shapes().items()
    }
    save_safetensors_file(
        weights,
        target_dir / "model.safetensors",
        metadata={"format": "pt", "project": "distributed-memory-grid"},
    )
    return config


def main() -> None:
    print("=" * 72)
    print("  Distributed Memory Grid for Real-Time LLM Inference - End-to-End Demo")
    print("=" * 72)

    with tempfile.TemporaryDirectory(prefix="dmg_demo_") as tmp:
        ckpt_dir = Path(tmp) / "checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        config = create_demo_checkpoint(ckpt_dir)

        print(f"[Member 2] Created Safetensors checkpoint at: {ckpt_dir}")
        print(
            f"[Member 2] Parameters: {config.estimate_parameter_count():,} | "
            f"Memory: {config.estimate_memory_bytes() / 1024:.1f} KB"
        )

        engine = DistributedInferenceEngine(
            checkpoint_dir=ckpt_dir,
            world_size=2,
            kv_num_blocks=64,
            kv_block_size=8,
            config=config,
        )
        app = create_app(engine, max_queue_size=32, max_concurrency=4)

        with TestClient(app) as client:
            health = client.get("/health").json()
            print(f"[Member 1 & 6] Cluster Health: {json.dumps(health)}")

            resp = client.post(
                "/v1/inference",
                json={
                    "prompt": "Explain distributed tensor parallelism and paged KV cache",
                    "max_new_tokens": 8,
                    "temperature": 0.0,
                    "correlation_id": "demo-run-001",
                },
            )
            result = resp.json()
            print(
                f"[Member 3, 4, 5, 6] Inference Output:\n"
                f"  Request ID : {result['request_id']}\n"
                f"  Generated  : {result['generated_text']}\n"
                f"  Latency    : {result['total_latency_ms']:.2f} ms "
                f"({result['tokens_per_second']:.1f} tok/s)"
            )

            status = client.get("/status").json()
            print(
                f"[Observability] Tasks Completed: {status['cluster']['tasks_completed']} | "
                f"All-Reduces: {status['attention_collectives']['all_reduce_calls']} | "
                f"FFN Bytes Sent: {status['ffn_communication']['bytes_transferred']:,} | "
                f"KV External Frag: {status['kv_cache']['rank-0']['external_fragmentation_ratio']:.1%}"
            )

    print("=" * 72)
    print("  Demo completed successfully across all 6 integrated modules!")
    print("=" * 72)


if __name__ == "__main__":
    main()
