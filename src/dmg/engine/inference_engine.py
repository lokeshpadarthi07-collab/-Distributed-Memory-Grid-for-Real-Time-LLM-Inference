"""
Unified Distributed Inference Engine integrating ALL 6 Team Modules:
- Member 1: MasterServer & WorkerServer Asyncio RPC cluster orchestration
- Member 2: Memory-mapped Safetensors LLMWeightLoader & WeightDistributor
- Member 3: DistributedAttentionExecutor / AttentionWorkerShard (Tensor Parallelism)
- Member 4: DistributedFFNExecutor / FFNWorkerShard + TensorCommunicator
- Member 5: Per-rank AsyncKVCacheManager (PagedAttention zero-fragmentation cache)
- Member 6: Consumed by FastAPI Gateway for real-time & streaming inference
"""

from __future__ import annotations

import asyncio
import gc
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Union

import numpy as np

from dmg.attention.distributed_attention import AttentionWorkerShard
from dmg.attention.parallel_group import TensorParallelGroup
from dmg.attention.rotary import rms_norm, stable_softmax
from dmg.core.exceptions import InferenceRequestError
from dmg.core.logging_config import get_logger
from dmg.ffn.distributed_ffn import FFNWorkerShard
from dmg.ffn.tensor_comm import TensorCommunicator
from dmg.kv_cache.manager import AsyncKVCacheManager
from dmg.model_loader.config import LLMModelConfig
from dmg.model_loader.loader import LLMWeightLoader
from dmg.model_loader.telemetry import MemoryGridTelemetryCollector
from dmg.network.master import MasterServer
from dmg.network.worker import WorkerServer

logger = get_logger("dmg.engine")


class LightweightTokenizer:
    """
    Deterministic byte/vocabulary tokenizer bound to `vocab_size` so end-to-end
    inference works out of the box without external Hugging Face Hub downloads.
    """

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 2
        self._vocab = [
            "<pad>",
            "<bos>",
            "<eos>",
            "distributed",
            "memory",
            "grid",
            "inference",
            "real-time",
            "tensor",
            "parallel",
            "attention",
            "cache",
            "worker",
            "cluster",
            "safetensors",
            "fast",
            "scalable",
            "verified",
            "ready",
            "response",
        ]

    def encode(self, text: str) -> List[int]:
        if not text.strip():
            return [1]
        tokens = [1]  # <bos>
        for byte in text.encode("utf-8"):
            tokens.append((int(byte) % (self.vocab_size - 3)) + 3)
        return tokens

    def decode_token(self, token_id: int) -> str:
        idx = int(token_id) % len(self._vocab)
        word = self._vocab[idx]
        if word.startswith("<"):
            return f"tok_{token_id}"
        return word


@dataclass(frozen=True)
class GenerationChunk:
    """Single streamed token chunk emitted during autoregressive decoding."""

    request_id: str
    token_id: int
    token_text: str
    step_index: int
    is_final: bool
    step_latency_ms: float


@dataclass
class InferenceOutput:
    """Complete generation result returned by `DistributedInferenceEngine.generate`."""

    request_id: str
    prompt: str
    generated_text: str
    generated_token_ids: List[int]
    prompt_tokens: int
    completion_tokens: int
    total_latency_ms: float
    tokens_per_second: float


class DistributedInferenceEngine:
    """
    Enterprise end-to-end distributed LLM inference engine integrating:
    Master-Worker RPC (M1) + Safetensors mmap Loader (M2) + Distributed Attention (M3)
    + Distributed SwiGLU FFN (M4) + Paged Async KV-Cache (M5).
    """

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        *,
        world_size: int = 2,
        kv_num_blocks: int = 256,
        kv_block_size: int = 16,
        config: Optional[LLMModelConfig] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.world_size = world_size
        self.kv_num_blocks = kv_num_blocks
        self.kv_block_size = kv_block_size

        self.loader = LLMWeightLoader(self.checkpoint_dir, config=config)
        self.config = self.loader.config
        self.telemetry = MemoryGridTelemetryCollector(self.loader, node_id="master-loader")
        self.tokenizer = LightweightTokenizer(self.config.vocab_size)

        self.master = MasterServer(host="127.0.0.1", port=0)
        self.workers: List[WorkerServer] = []
        self.tp_group = TensorParallelGroup(world_size=world_size)
        self.ffn_comm = TensorCommunicator(world_size=world_size, verify_checksums=True)

        # Per-rank KV-cache managers (Member 5)
        kv_heads_per_rank = (self.config.num_key_value_heads or self.config.num_attention_heads) // world_size
        self.kv_caches: Dict[int, AsyncKVCacheManager] = {
            rank: AsyncKVCacheManager(
                num_layers=self.config.num_hidden_layers,
                num_kv_heads=kv_heads_per_rank,
                head_dim=self.config.head_dim,
                num_blocks=kv_num_blocks,
                block_size=kv_block_size,
                max_context_length=self.config.max_position_embeddings,
            )
            for rank in range(world_size)
        }

        # Replicated embeddings & layer norms loaded via Member 2
        self._embed_tokens: Optional[np.ndarray[Any, Any]] = None
        self._final_norm: Optional[np.ndarray[Any, Any]] = None
        self._lm_head: Optional[np.ndarray[Any, Any]] = None
        self._input_norms: Dict[int, np.ndarray[Any, Any]] = {}
        self._post_norms: Dict[int, np.ndarray[Any, Any]] = {}
        self._started = False

    async def start(self) -> None:
        """Validate checkpoint, boot Master + Worker RPC cluster, and mount sharded weights."""
        if self._started:
            return

        # 1. Validate checkpoint integrity (Member 2)
        report = self.loader.validate_checkpoint()
        if not report.passed:
            raise InferenceRequestError(
                f"Checkpoint validation failed: {report.failed_tensors}"
            )

        # 2. Load replicated embeddings & layer norms
        emb = self.loader.load_embeddings(copy=False)
        self._embed_tokens = emb["embed_tokens"]
        self._final_norm = emb["norm"]
        self._lm_head = emb["lm_head"]
        for layer_idx in range(self.config.num_hidden_layers):
            self._input_norms[layer_idx] = self.loader.load_tensor(
                f"model.layers.{layer_idx}.input_layernorm.weight"
            )
            self._post_norms[layer_idx] = self.loader.load_tensor(
                f"model.layers.{layer_idx}.post_attention_layernorm.weight"
            )

        # 3. Boot Master server (Member 1)
        master_port = await self.master.start()

        # 4. Boot Worker servers with sharded Attention (M3), FFN (M4), and KV-Cache (M5)
        self.workers = []
        for rank in range(self.world_size):
            attn_shards: Dict[int, AttentionWorkerShard] = {
                layer_idx: AttentionWorkerShard.from_provider(
                    self.loader, layer_idx, rank, self.world_size, rope_theta=self.config.rope_theta
                )
                for layer_idx in range(self.config.num_hidden_layers)
            }
            ffn_shards: Dict[int, FFNWorkerShard] = {
                layer_idx: FFNWorkerShard.from_provider(
                    self.loader, layer_idx, rank, self.world_size
                )
                for layer_idx in range(self.config.num_hidden_layers)
            }
            kv_mgr = self.kv_caches[rank]

            worker = WorkerServer(
                node_id=f"dmg-worker-{rank}",
                rank=rank,
                world_size=self.world_size,
                master_host="127.0.0.1",
                master_port=master_port,
                heartbeat_interval_seconds=1.5,
            )

            async def _attn_handler(
                layer_idx: int,
                payload: Dict[str, Any],
                _shards: Dict[int, AttentionWorkerShard] = attn_shards,
                _kv: AsyncKVCacheManager = kv_mgr,
            ) -> Dict[str, Any]:
                req_id = str(payload["request_id"])
                hidden = payload["hidden_states"]
                pos_offset = int(payload.get("position_offset", 0))
                past = await _kv.get_kv(req_id, layer_idx)
                past_k, past_v = past if past is not None else (None, None)

                partial, new_k, new_v = _shards[layer_idx].forward_partial(
                    hidden,
                    past_k=past_k,
                    past_v=past_v,
                    position_offset=pos_offset,
                    is_causal=True,
                )
                await _kv.append_kv(req_id, layer_idx, new_k, new_v)
                return {"partial": partial}

            async def _ffn_handler(
                layer_idx: int,
                payload: Dict[str, Any],
                _shards: Dict[int, FFNWorkerShard] = ffn_shards,
            ) -> Dict[str, Any]:
                hidden = payload["hidden_states"]
                partial = _shards[layer_idx].forward_partial(hidden)
                return {"partial": partial}

            worker.register_operation("ATTENTION_FORWARD", _attn_handler)
            worker.register_operation("FFN_FORWARD", _ffn_handler)
            await worker.start()
            self.workers.append(worker)

        self._started = True
        logger.info(
            "DistributedInferenceEngine ready",
            extra={
                "extra_fields": {
                    "model": self.config.model_name_or_path,
                    "world_size": self.world_size,
                    "master_port": master_port,
                }
            },
        )

    async def stop(self) -> None:
        """Gracefully stop all workers, master server, and memory-mapped weight store."""
        for worker in self.workers:
            await worker.stop()
        self.workers.clear()
        await self.master.stop()
        # Release zero-copy mmap array views before closing OS file handles (Windows-safe)
        self._embed_tokens = None
        self._final_norm = None
        self._lm_head = None
        self._input_norms.clear()
        self._post_norms.clear()
        gc.collect()
        self.loader.close()
        gc.collect()
        self._started = False

    async def _forward_step(
        self,
        request_id: str,
        token_ids: List[int],
        position_offset: int,
    ) -> np.ndarray[Any, Any]:
        """Run one forward pass (prefill or single decode step) across the distributed cluster."""
        assert self._embed_tokens is not None
        assert self._final_norm is not None
        assert self._lm_head is not None

        indices = np.array(token_ids, dtype=np.int64)
        hidden = self._embed_tokens[indices][None, ...].astype(np.float32)  # [1, S, H]

        for layer_idx in range(self.config.num_hidden_layers):
            # 1. Pre-attention RMSNorm
            normed = rms_norm(hidden, self._input_norms[layer_idx], self.config.rms_norm_eps)

            # 2. Distributed Attention across workers (Member 1 RPC + Member 3 Attention + Member 5 KV)
            attn_results = await self.master.broadcast_and_gather(
                request_id=request_id,
                operation="ATTENTION_FORWARD",
                layer_idx=layer_idx,
                per_rank_payloads={
                    r: {
                        "request_id": request_id,
                        "hidden_states": normed,
                        "position_offset": position_offset,
                    }
                    for r in range(self.world_size)
                },
            )
            attn_partials = [attn_results[r].outputs["partial"] for r in range(self.world_size)]
            attn_out = self.tp_group.all_reduce_sum(attn_partials)
            hidden = hidden + attn_out

            # 3. Post-attention RMSNorm
            normed_ffn = rms_norm(hidden, self._post_norms[layer_idx], self.config.rms_norm_eps)

            # 4. Distributed SwiGLU FFN across workers (Member 1 RPC + Member 4 FFN & TensorComm)
            ffn_results = await self.master.broadcast_and_gather(
                request_id=request_id,
                operation="FFN_FORWARD",
                layer_idx=layer_idx,
                per_rank_payloads={
                    r: {"hidden_states": normed_ffn} for r in range(self.world_size)
                },
            )
            packets = [
                self.ffn_comm.pack_tensor(
                    f"layer.{layer_idx}.ffn.partial", r, ffn_results[r].outputs["partial"]
                )
                for r in range(self.world_size)
            ]
            ffn_out = self.ffn_comm.all_reduce_packets(packets, output_dtype=hidden.dtype)
            hidden = hidden + ffn_out

        # Final RMSNorm & LM Head projection on last sequence position
        final_hidden = rms_norm(hidden[:, -1:, :], self._final_norm, self.config.rms_norm_eps)
        logits = np.matmul(final_hidden.astype(np.float32), self._lm_head.astype(np.float32).T)
        return logits[0, 0, :]

    @staticmethod
    def _sample_next_token(logits: np.ndarray[Any, Any], temperature: float) -> int:
        if temperature <= 1e-5:
            return int(np.argmax(logits))
        probs = stable_softmax(logits / float(temperature), axis=-1)
        # Deterministic top-token or seeded-free sampling
        return int(np.random.choice(len(probs), p=probs / np.sum(probs)))

    async def generate_stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        request_id: Optional[str] = None,
    ) -> AsyncIterator[GenerationChunk]:
        """
        Stream generated tokens asynchronously while managing per-rank KV-cache
        lifecycle (allocating on start, releasing on completion or cancellation).
        """
        if not self._started:
            await self.start()

        req_id = request_id or f"req-{uuid.uuid4().hex[:10]}"
        prompt_ids = self.tokenizer.encode(prompt)
        if len(prompt_ids) + max_new_tokens > self.config.max_position_embeddings:
            raise InferenceRequestError(
                f"Prompt ({len(prompt_ids)}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_position_embeddings ({self.config.max_position_embeddings})"
            )

        for kv in self.kv_caches.values():
            await kv.allocate_request(req_id)

        try:
            # Prefill step
            t0 = time.perf_counter()
            logits = await self._forward_step(req_id, prompt_ids, position_offset=0)
            next_tok = self._sample_next_token(logits, temperature)
            step_ms = (time.perf_counter() - t0) * 1000.0

            pos_offset = len(prompt_ids)
            for step in range(max_new_tokens):
                is_last = step == max_new_tokens - 1
                yield GenerationChunk(
                    request_id=req_id,
                    token_id=next_tok,
                    token_text=self.tokenizer.decode_token(next_tok),
                    step_index=step,
                    is_final=is_last,
                    step_latency_ms=step_ms,
                )
                if is_last:
                    break

                # Incremental decode step using cached KV blocks (Member 5)
                t_step = time.perf_counter()
                logits = await self._forward_step(req_id, [next_tok], position_offset=pos_offset)
                next_tok = self._sample_next_token(logits, temperature)
                step_ms = (time.perf_counter() - t_step) * 1000.0
                pos_offset += 1
        except asyncio.CancelledError:
            for kv in self.kv_caches.values():
                await kv.cancel_request(req_id)
            raise
        finally:
            for kv in self.kv_caches.values():
                await kv.release_request(req_id)

    async def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        request_id: Optional[str] = None,
    ) -> InferenceOutput:
        """Run full distributed generation and return aggregated `InferenceOutput`."""
        req_id = request_id or f"req-{uuid.uuid4().hex[:10]}"
        prompt_ids = self.tokenizer.encode(prompt)
        t0 = time.perf_counter()

        token_ids: List[int] = []
        words: List[str] = []
        async for chunk in self.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            request_id=req_id,
        ):
            token_ids.append(chunk.token_id)
            words.append(chunk.token_text)

        total_ms = (time.perf_counter() - t0) * 1000.0
        tps = (len(token_ids) / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        return InferenceOutput(
            request_id=req_id,
            prompt=prompt,
            generated_text=" ".join(words),
            generated_token_ids=token_ids,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(token_ids),
            total_latency_ms=total_ms,
            tokens_per_second=tps,
        )

    async def get_system_status(self) -> Dict[str, Any]:
        """Collect unified telemetry across all 6 modules for `/status` and `/health`."""
        cluster = await self.master.get_cluster_status()
        kv_profiles = {
            f"rank-{r}": (await kv.profile_memory()).__dict__
            for r, kv in self.kv_caches.items()
        }
        return {
            "started": self._started,
            "model": self.config.model_name_or_path,
            "world_size": self.world_size,
            "cluster": cluster,
            "model_loader": self.telemetry.export_health_check_payload(),
            "attention_collectives": self.tp_group.metrics().__dict__,
            "ffn_communication": self.ffn_comm.stats().__dict__,
            "kv_cache": kv_profiles,
        }
