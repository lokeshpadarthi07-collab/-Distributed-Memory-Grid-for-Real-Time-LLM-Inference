"""
Asynchronous Inference Request Queue, Lifecycle State Tracker,
and Timeout / Cancellation Manager (Member 6).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional

from dmg.api.schemas import RequestLifecycleState, RequestStatusResponse
from dmg.core.exceptions import InferenceTimeoutError, QueueFullError
from dmg.core.logging_config import correlation_id_ctx, get_logger, request_id_ctx

logger = get_logger("dmg.api.queue")


@dataclass
class _TrackedRequest:
    request_id: str
    correlation_id: str
    state: RequestLifecycleState
    created_at: float
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error_message: Optional[str] = None
    future: Optional[asyncio.Future[Any]] = None
    task: Optional[asyncio.Task[Any]] = None


class AsyncInferenceQueue:
    """
    Bounded asynchronous request queue providing:
    - Controlled concurrency (`max_concurrency`) over the distributed cluster
    - Backpressure rejection (`QueueFullError`) when queue depth hits `max_queue_size`
    - Request ID & correlation ID lifecycle tracking
    - Per-request timeout management and cancellation propagation
    """

    def __init__(
        self,
        *,
        max_queue_size: int = 64,
        max_concurrency: int = 4,
    ) -> None:
        self.max_queue_size = max_queue_size
        self.max_concurrency = max_concurrency
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._records: Dict[str, _TrackedRequest] = {}
        self._in_queue_count = 0
        self._lock = asyncio.Lock()

    async def submit(
        self,
        coro_factory: Callable[[str], Awaitable[Any]],
        *,
        timeout_seconds: float = 30.0,
        request_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> Any:
        """
        Enqueue and execute an async inference coroutine with lifecycle tracking,
        concurrency limiting, and strict timeout enforcement.
        """
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        corr_id = correlation_id or f"corr-{uuid.uuid4().hex[:12]}"

        async with self._lock:
            if self._in_queue_count >= self.max_queue_size:
                raise QueueFullError(
                    f"Inference queue is full ({self.max_queue_size} pending requests)."
                )
            self._in_queue_count += 1
            record = _TrackedRequest(
                request_id=req_id,
                correlation_id=corr_id,
                state=RequestLifecycleState.QUEUED,
                created_at=time.time(),
            )
            self._records[req_id] = record

        tok_req = request_id_ctx.set(req_id)
        tok_corr = correlation_id_ctx.set(corr_id)

        async def _run() -> Any:
            async with self._semaphore:
                record.state = RequestLifecycleState.RUNNING
                record.started_at = time.time()
                return await coro_factory(req_id)

        task = asyncio.create_task(_run())
        record.task = task

        try:
            result = await asyncio.wait_for(task, timeout=timeout_seconds)
            record.state = RequestLifecycleState.COMPLETED
            record.completed_at = time.time()
            return result
        except asyncio.TimeoutError as exc:
            task.cancel()
            record.state = RequestLifecycleState.TIMED_OUT
            record.completed_at = time.time()
            record.error_message = f"Timed out after {timeout_seconds}s"
            raise InferenceTimeoutError(
                f"Inference request '{req_id}' timed out after {timeout_seconds}s"
            ) from exc
        except asyncio.CancelledError:
            record.state = RequestLifecycleState.CANCELLED
            record.completed_at = time.time()
            record.error_message = "Cancelled by client or operator"
            raise
        except Exception as exc:
            record.state = RequestLifecycleState.FAILED
            record.completed_at = time.time()
            record.error_message = str(exc)
            raise
        finally:
            async with self._lock:
                self._in_queue_count = max(0, self._in_queue_count - 1)
            request_id_ctx.reset(tok_req)
            correlation_id_ctx.reset(tok_corr)

    async def cancel(self, request_id: str) -> bool:
        """Cancel a queued or running request."""
        record = self._records.get(request_id)
        if record is None or record.task is None or record.task.done():
            return False
        record.task.cancel()
        record.state = RequestLifecycleState.CANCELLED
        record.completed_at = time.time()
        return True

    def get_status(self, request_id: str) -> Optional[RequestStatusResponse]:
        """Retrieve lifecycle metadata for `request_id`."""
        record = self._records.get(request_id)
        if record is None:
            return None
        return RequestStatusResponse(
            request_id=record.request_id,
            correlation_id=record.correlation_id,
            state=record.state,
            created_at=record.created_at,
            started_at=record.started_at,
            completed_at=record.completed_at,
            error_message=record.error_message,
        )

    def stats(self) -> Dict[str, Any]:
        counts = {state.value: 0 for state in RequestLifecycleState}
        for rec in self._records.values():
            counts[rec.state.value] += 1
        return {
            "max_queue_size": self.max_queue_size,
            "max_concurrency": self.max_concurrency,
            "pending_in_queue": self._in_queue_count,
            "total_tracked_requests": len(self._records),
            "by_state": counts,
        }
