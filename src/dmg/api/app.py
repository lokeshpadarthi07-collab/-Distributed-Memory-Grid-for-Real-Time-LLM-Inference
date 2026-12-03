"""
Enterprise FastAPI Inference Gateway (Member 6).

Exposes OpenAPI/Swagger documented endpoints connected directly to the
6-module `DistributedInferenceEngine`:
- `POST /v1/inference`           — Async queued distributed inference
- `POST /v1/inference/stream`    — Server-Sent Events (SSE) token streaming
- `GET  /v1/requests/{id}`       — Request lifecycle status lookup
- `DELETE /v1/requests/{id}`     — Cancel active inference & reclaim KV-cache
- `GET  /health`                 — Liveness & readiness health check
- `GET  /status`                 — Complete 6-module cluster, memory & cache status
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from dmg.api.queue import AsyncInferenceQueue
from dmg.api.schemas import (
    ErrorResponse,
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    RequestStatusResponse,
    StreamChunkResponse,
)
from dmg.core.exceptions import (
    DMGError,
    InferenceRequestError,
    InferenceTimeoutError,
    QueueFullError,
)
from dmg.core.logging_config import correlation_id_ctx, get_logger, request_id_ctx
from dmg.engine.inference_engine import DistributedInferenceEngine

logger = get_logger("dmg.api.gateway")


def create_app(
    engine: DistributedInferenceEngine,
    *,
    max_queue_size: int = 64,
    max_concurrency: int = 4,
) -> FastAPI:
    """Application factory wiring `DistributedInferenceEngine` into FastAPI."""
    started_at = time.time()
    queue = AsyncInferenceQueue(
        max_queue_size=max_queue_size, max_concurrency=max_concurrency
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(
        title="Distributed Memory Grid – Real-Time LLM Inference API",
        version="1.0.0",
        description=(
            "Enterprise FastAPI Gateway for the Distributed Memory Grid (Zaalima Development Project 1). "
            "Integrates Master-Worker Asyncio RPC, Safetensors Memory-Mapped Weight Loading, "
            "Distributed Attention & SwiGLU FFN Tensor Parallelism, and Paged Async KV-Cache."
        ),
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.queue = queue

    @app.middleware("http")
    async def attach_trace_headers(request: Request, call_next: Any) -> Any:
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        corr_id = request.headers.get("X-Correlation-ID") or f"corr-{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        request.state.correlation_id = corr_id

        t_req = request_id_ctx.set(req_id)
        t_corr = correlation_id_ctx.set(corr_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Correlation-ID"] = corr_id
            return response
        finally:
            request_id_ctx.reset(t_req)
            correlation_id_ctx.reset(t_corr)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = jsonable_encoder(
            exc.errors(), custom_encoder={Exception: str}
        )
        err = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Malformed or invalid inference request payload.",
            request_id=getattr(request.state, "request_id", "-"),
            correlation_id=getattr(request.state, "correlation_id", "-"),
            details={"errors": sanitized_errors},
        )
        return JSONResponse(status_code=422, content=err.model_dump())

    @app.exception_handler(InferenceTimeoutError)
    async def timeout_error_handler(
        request: Request, exc: InferenceTimeoutError
    ) -> JSONResponse:
        err = ErrorResponse(
            error_code="INFERENCE_TIMEOUT",
            message=str(exc),
            request_id=getattr(request.state, "request_id", "-"),
            correlation_id=getattr(request.state, "correlation_id", "-"),
        )
        return JSONResponse(status_code=504, content=err.model_dump())

    @app.exception_handler(QueueFullError)
    async def queue_full_handler(
        request: Request, exc: QueueFullError
    ) -> JSONResponse:
        err = ErrorResponse(
            error_code="QUEUE_FULL",
            message=str(exc),
            request_id=getattr(request.state, "request_id", "-"),
            correlation_id=getattr(request.state, "correlation_id", "-"),
        )
        return JSONResponse(status_code=429, content=err.model_dump())

    @app.exception_handler(InferenceRequestError)
    async def bad_request_handler(
        request: Request, exc: InferenceRequestError
    ) -> JSONResponse:
        err = ErrorResponse(
            error_code="INVALID_INFERENCE_REQUEST",
            message=str(exc),
            request_id=getattr(request.state, "request_id", "-"),
            correlation_id=getattr(request.state, "correlation_id", "-"),
        )
        return JSONResponse(status_code=400, content=err.model_dump())

    @app.exception_handler(DMGError)
    async def dmg_error_handler(request: Request, exc: DMGError) -> JSONResponse:
        err = ErrorResponse(
            error_code="DISTRIBUTED_ENGINE_ERROR",
            message=str(exc),
            request_id=getattr(request.state, "request_id", "-"),
            correlation_id=getattr(request.state, "correlation_id", "-"),
        )
        return JSONResponse(status_code=503, content=err.model_dump())

    @app.post(
        "/v1/inference",
        response_model=InferenceResponse,
        tags=["Inference"],
        summary="Execute asynchronous distributed LLM inference",
    )
    async def run_inference(
        payload: InferenceRequest, request: Request
    ) -> InferenceResponse:
        req_id = getattr(request.state, "request_id", f"req-{uuid.uuid4().hex[:12]}")
        corr_id = payload.correlation_id or getattr(
            request.state, "correlation_id", f"corr-{uuid.uuid4().hex[:12]}"
        )

        output = await queue.submit(
            lambda rid: engine.generate(
                payload.prompt,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                request_id=rid,
            ),
            timeout_seconds=payload.timeout_seconds,
            request_id=req_id,
            correlation_id=corr_id,
        )
        return InferenceResponse(
            request_id=output.request_id,
            correlation_id=corr_id,
            model=engine.config.model_name_or_path,
            generated_text=output.generated_text,
            generated_token_ids=output.generated_token_ids,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
            total_latency_ms=output.total_latency_ms,
            tokens_per_second=output.tokens_per_second,
        )

    @app.post(
        "/v1/inference/stream",
        tags=["Inference"],
        summary="Stream generated tokens over Server-Sent Events (SSE)",
    )
    async def stream_inference(
        payload: InferenceRequest, request: Request
    ) -> StreamingResponse:
        req_id = getattr(request.state, "request_id", f"req-{uuid.uuid4().hex[:12]}")
        corr_id = payload.correlation_id or getattr(
            request.state, "correlation_id", f"corr-{uuid.uuid4().hex[:12]}"
        )

        async def _event_generator() -> AsyncIterator[str]:
            async for chunk in engine.generate_stream(
                payload.prompt,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                request_id=req_id,
            ):
                event_obj = StreamChunkResponse(
                    request_id=chunk.request_id,
                    correlation_id=corr_id,
                    token_id=chunk.token_id,
                    token_text=chunk.token_text,
                    step_index=chunk.step_index,
                    is_final=chunk.is_final,
                    step_latency_ms=chunk.step_latency_ms,
                )
                yield f"data: {json.dumps(event_obj.model_dump())}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={"X-Request-ID": req_id, "X-Correlation-ID": corr_id},
        )

    @app.get(
        "/v1/requests/{request_id}",
        response_model=RequestStatusResponse,
        tags=["Requests"],
        summary="Inspect lifecycle status of a submitted inference request",
    )
    async def get_request_status(request_id: str) -> RequestStatusResponse:
        status = queue.get_status(request_id)
        if status is None:
            raise HTTPException(
                status_code=404, detail=f"Request '{request_id}' not found."
            )
        return status

    @app.delete(
        "/v1/requests/{request_id}",
        tags=["Requests"],
        summary="Cancel an active inference request and release KV-cache blocks",
    )
    async def cancel_request(request_id: str) -> Dict[str, Any]:
        cancelled = await queue.cancel(request_id)
        blocks_freed = 0
        for kv in engine.kv_caches.values():
            blocks_freed += await kv.cancel_request(request_id)
        return {
            "request_id": request_id,
            "cancelled": cancelled,
            "kv_blocks_freed": blocks_freed,
        }

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["Observability"],
        summary="Cluster and API gateway health check",
    )
    async def health_check() -> HealthResponse:
        cluster = await engine.master.get_cluster_status()
        healthy = int(cluster["healthy_workers"])
        total = int(cluster["total_workers"])
        status_str = "healthy" if (healthy > 0 and healthy == total) else "degraded"
        return HealthResponse(
            status=status_str,
            model=engine.config.model_name_or_path,
            healthy_workers=healthy,
            total_workers=total,
            uptime_seconds=time.time() - started_at,
        )

    @app.get(
        "/status",
        tags=["Observability"],
        summary="Full 6-module distributed system telemetry and status",
    )
    async def system_status() -> Dict[str, Any]:
        sys_info = await engine.get_system_status()
        sys_info["api_queue"] = queue.stats()
        sys_info["uptime_seconds"] = time.time() - started_at
        return sys_info

    return app
