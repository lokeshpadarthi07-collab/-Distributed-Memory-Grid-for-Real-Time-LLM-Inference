"""
Asyncio binary length-prefixed RPC & gRPC-compatible transport layer (Member 1).

Implements real TCP socket communication between Master and Worker nodes using
4-byte big-endian length-prefixed frames over `asyncio.start_server` /
`asyncio.open_connection`, while exposing gRPC-compatible method routing
aligned with `dmg_cluster.proto` (and auto-detecting `grpc.aio` when installed).
"""

from __future__ import annotations

import asyncio
import struct
from typing import Any, Awaitable, Callable, Dict, Optional

from dmg.core.exceptions import NetworkError
from dmg.core.logging_config import get_logger
from dmg.network.protocol import deserialize_rpc_payload, serialize_rpc_payload

try:
    import grpc  # type: ignore[import-untyped]

    HAS_GRPC = True
except ImportError:
    grpc = None
    HAS_GRPC = False

logger = get_logger("dmg.network.transport")

RPCHandler = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]
FRAME_HEADER_FMT = "!I"
FRAME_HEADER_SIZE = struct.calcsize(FRAME_HEADER_FMT)
MAX_FRAME_BYTES = 128 * 1024 * 1024  # 128 MB max RPC tensor payload


async def _write_frame(writer: asyncio.StreamWriter, payload: bytes) -> None:
    if len(payload) > MAX_FRAME_BYTES:
        raise NetworkError(
            f"RPC payload size {len(payload)} exceeds max frame limit {MAX_FRAME_BYTES}"
        )
    writer.write(struct.pack(FRAME_HEADER_FMT, len(payload)) + payload)
    await writer.drain()


async def _read_frame(reader: asyncio.StreamReader) -> bytes:
    header = await reader.readexactly(FRAME_HEADER_SIZE)
    (length,) = struct.unpack(FRAME_HEADER_FMT, header)
    if length > MAX_FRAME_BYTES:
        raise NetworkError(f"Incoming RPC frame size {length} exceeds max limit {MAX_FRAME_BYTES}")
    return await reader.readexactly(length)


class AsyncRPCServer:
    """
    Asyncio TCP RPC server implementing gRPC-style method dispatch
    (`RegisterWorker`, `SendHeartbeat`, `ExecuteTask`, `BarrierSync`).
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.port = port
        self._handlers: Dict[str, RPCHandler] = {}
        self._server: Optional[asyncio.AbstractServer] = None
        self.bound_port: int = port

    def register_method(self, method: str, handler: RPCHandler) -> None:
        """Bind an RPC method name to an async handler coroutine."""
        self._handlers[method] = handler

    async def start(self) -> int:
        """Start listening on `(host, port)` and return the bound TCP port."""
        self._server = await asyncio.start_server(
            self._handle_connection, self.host, self.port
        )
        sockets = self._server.sockets
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        logger.info(
            "RPC server listening",
            extra={"extra_fields": {"host": self.host, "port": self.bound_port}},
        )
        return self.bound_port

    async def stop(self) -> None:
        """Gracefully close the RPC server."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_req = await _read_frame(reader)
            envelope = deserialize_rpc_payload(raw_req)
            method = envelope.get("method", "")
            body = envelope.get("payload", {})
            handler = self._handlers.get(method)
            if handler is None:
                resp = {"ok": False, "error": f"Unknown RPC method '{method}'"}
            else:
                try:
                    result = await handler(body)
                    resp = {"ok": True, "result": result}
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
            await _write_frame(writer, serialize_rpc_payload(resp))
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        except Exception as exc:
            logger.error("RPC connection error: %s", exc)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


class AsyncRPCClient:
    """Asyncio TCP RPC client with configurable connect/read timeouts."""

    def __init__(self, timeout_seconds: float = 10.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def call(
        self,
        host: str,
        port: int,
        method: str,
        payload: Dict[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Invoke a remote RPC method and return the decoded response dictionary."""
        eff_timeout = timeout if timeout is not None else self.timeout_seconds
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=eff_timeout
            )
        except Exception as exc:
            raise NetworkError(
                f"Failed to connect to RPC endpoint {host}:{port} for {method}: {exc}"
            ) from exc

        try:
            envelope = {"method": method, "payload": payload}
            await asyncio.wait_for(
                _write_frame(writer, serialize_rpc_payload(envelope)),
                timeout=eff_timeout,
            )
            raw_resp = await asyncio.wait_for(_read_frame(reader), timeout=eff_timeout)
            resp = deserialize_rpc_payload(raw_resp)
            if not resp.get("ok", False):
                raise NetworkError(
                    f"Remote RPC {method} on {host}:{port} failed: {resp.get('error', 'unknown')}"
                )
            return resp["result"]
        except NetworkError:
            raise
        except Exception as exc:
            raise NetworkError(
                f"RPC {method} communication failure with {host}:{port}: {exc}"
            ) from exc
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
