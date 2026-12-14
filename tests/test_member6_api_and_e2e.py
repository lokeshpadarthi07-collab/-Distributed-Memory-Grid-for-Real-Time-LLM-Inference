"""
Unit & Full 6-Module End-to-End Integration Tests for Member 6 (FastAPI Gateway)
and the Unified `DistributedInferenceEngine` (Members 1 + 2 + 3 + 4 + 5 + 6).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from fastapi.testclient import TestClient

from dmg.api import create_app
from dmg.engine import DistributedInferenceEngine
from dmg.model_loader.config import LLMModelConfig


def test_full_six_module_end_to_end_api_and_streaming(
    single_shard_checkpoint: Tuple[Path, LLMModelConfig, Dict[str, np.ndarray[Any, Any]]],
) -> None:
    ckpt_dir, config, _ = single_shard_checkpoint
    engine = DistributedInferenceEngine(
        checkpoint_dir=ckpt_dir,
        world_size=2,
        kv_num_blocks=64,
        kv_block_size=8,
        config=config,
    )
    app = create_app(engine, max_queue_size=16, max_concurrency=4)

    with TestClient(app) as client:
        # 1. Health check endpoint
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "healthy"
        assert health["healthy_workers"] == 2
        assert health["total_workers"] == 2

        # 2. Full distributed inference endpoint (POST /v1/inference)
        infer_resp = client.post(
            "/v1/inference",
            json={
                "prompt": "Distributed memory grid real-time inference",
                "max_new_tokens": 5,
                "temperature": 0.0,
                "correlation_id": "trace-e2e-001",
            },
        )
        assert infer_resp.status_code == 200
        body = infer_resp.json()
        assert body["correlation_id"] == "trace-e2e-001"
        assert body["completion_tokens"] == 5
        assert len(body["generated_token_ids"]) == 5
        assert body["total_latency_ms"] > 0
        assert "X-Request-ID" in infer_resp.headers

        # 3. Lifecycle status lookup for completed request
        req_id = body["request_id"]
        req_status = client.get(f"/v1/requests/{req_id}")
        assert req_status.status_code == 200
        assert req_status.json()["state"] == "completed"

        # 4. Streaming SSE inference endpoint (POST /v1/inference/stream)
        stream_resp = client.post(
            "/v1/inference/stream",
            json={
                "prompt": "Stream tokens across tensor parallel workers",
                "max_new_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]

        data_lines = [
            line[len("data: ") :]
            for line in stream_resp.text.splitlines()
            if line.startswith("data: ")
        ]
        assert data_lines[-1] == "[DONE]"
        chunks = [json.loads(line) for line in data_lines[:-1]]
        assert len(chunks) == 4
        assert chunks[-1]["is_final"] is True

        # 5. Malformed / invalid payload validation (422 structured error)
        bad_resp = client.post(
            "/v1/inference",
            json={"prompt": "   ", "max_new_tokens": 5},
        )
        assert bad_resp.status_code == 422
        assert bad_resp.json()["error_code"] == "VALIDATION_ERROR"

        # 6. Full 6-module system status endpoint (/status)
        status_resp = client.get("/status")
        assert status_resp.status_code == 200
        sys_status = status_resp.json()
        assert sys_status["cluster"]["healthy_workers"] == 2
        assert sys_status["cluster"]["tasks_completed"] > 0
        assert sys_status["attention_collectives"]["all_reduce_calls"] > 0
        assert sys_status["ffn_communication"]["packets_sent"] > 0
        # Verify zero KV-cache leaks after all requests finished
        for rank_profile in sys_status["kv_cache"].values():
            assert rank_profile["used_blocks"] == 0
            assert rank_profile["external_fragmentation_ratio"] == 0.0

        # 7. OpenAPI / Swagger schema generation
        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        assert "/v1/inference" in openapi_resp.json()["paths"]
