"""
Pydantic v2 Request, Response, Streaming, Lifecycle, and Health Schemas
for Member 6's FastAPI Inference Gateway.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class RequestLifecycleState(str, Enum):
    """Tracked lifecycle states for every inference request entering the gateway."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class InferenceRequest(BaseModel):
    """Validated LLM inference request payload."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=8192,
        description="Input text prompt for LLM generation.",
        examples=["Explain distributed tensor parallelism for real-time LLM inference."],
    )
    max_new_tokens: int = Field(
        default=16,
        ge=1,
        le=512,
        description="Maximum number of tokens to generate.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (0.0 = deterministic greedy decoding).",
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0.1,
        le=120.0,
        description="Maximum execution deadline for this request.",
    )
    correlation_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional caller-provided trace/correlation ID.",
    )

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty or whitespace only")
        return value


class InferenceResponse(BaseModel):
    """Structured non-streaming inference response."""

    request_id: str
    correlation_id: str
    model: str
    generated_text: str
    generated_token_ids: List[int]
    prompt_tokens: int
    completion_tokens: int
    total_latency_ms: float
    tokens_per_second: float


class StreamChunkResponse(BaseModel):
    """Single Server-Sent Event (SSE) token chunk."""

    request_id: str
    correlation_id: str
    token_id: int
    token_text: str
    step_index: int
    is_final: bool
    step_latency_ms: float


class RequestStatusResponse(BaseModel):
    """Status snapshot for `GET /v1/requests/{request_id}`."""

    request_id: str
    correlation_id: str
    state: RequestLifecycleState
    created_at: float
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error_message: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response for `/health`."""

    status: str
    model: str
    healthy_workers: int
    total_workers: int
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Standardized enterprise API error envelope."""

    error_code: str
    message: str
    request_id: str
    correlation_id: str
    details: Optional[Dict[str, Any]] = None
