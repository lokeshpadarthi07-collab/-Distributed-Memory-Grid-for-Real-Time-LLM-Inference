# System Architecture & Integration Guide

## Distributed Memory Grid for Real-Time LLM Inference

This document describes the enterprise 6-module distributed architecture, wire contracts, tensor-parallel execution flow, fault-tolerance guarantees, and memory management design.

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TB
    Client["Client / Swagger UI"] -->|HTTP / SSE| M6["Member 6: FastAPI Gateway & AsyncInferenceQueue"]
    M6 -->|generate / generate_stream| Engine["Unified DistributedInferenceEngine"]
    Engine --> M2["Member 2: Safetensors mmap Loader & WeightDistributor"]
    Engine --> M1["Member 1: MasterServer & TaskScheduler (Asyncio RPC / gRPC)"]
    M1 <-->|Length-Prefixed Binary RPC| W0["Worker Rank 0"]
    M1 <-->|Length-Prefixed Binary RPC| W1["Worker Rank 1..N-1"]
    W0 --> M3A["Member 3: AttentionWorkerShard (Heads 0..H/N)"]
    W0 --> M4A["Member 4: FFNWorkerShard (SwiGLU Col/Row Split)"]
    W0 --> M5A["Member 5: Paged AsyncKVCacheManager (Rank 0)"]
    W1 --> M3B["Member 3: AttentionWorkerShard (Heads H/N..H)"]
    W1 --> M4B["Member 4: FFNWorkerShard (SwiGLU Col/Row Split)"]
    W1 --> M5B["Member 5: Paged AsyncKVCacheManager (Rank 1)"]
    M3A & M3B -->|All-Reduce Sum| Sync1["TensorParallelGroup Synchronization"]
    M4A & M4B -->|Checksummed TensorPacket All-Reduce| Sync2["TensorCommunicator Reconstruction"]
```

---

## 2. Module Responsibilities & Recovery Guarantees

### Member 1 – Master-Worker Network Architecture (`src/dmg/network/`)
- **gRPC & Asyncio RPC Contract:** Defined in [`dmg_cluster.proto`](../src/dmg/network/protos/dmg_cluster.proto) with a zero-overhead length-prefixed TCP RPC implementation (`AsyncRPCServer` / `AsyncRPCClient`) supporting NumPy tensor framing.
- **Health Monitoring & Fault Tolerance:** `WorkerRegistry` tracks `Active`, `Busy`, `Failed`, and `Disconnected` states with automatic heartbeat TTL expiration. When a worker disconnects during task execution, `MasterServer.dispatch_task()` marks the failed node and seamlessly reassigns the task to a healthy peer via `TaskScheduler`, while workers automatically reconnect upon recovery.

### Member 2 – Distributed Model Loading & Weight Management (`src/dmg/model_loader/`)
- **Zero-Copy Safetensors Loading:** `parse_safetensors_header` and `MemoryMappedWeightStore` map multi-shard `.safetensors` files directly into OS virtual memory (`mmap.ACCESS_READ`).
- **Partitioning & Integrity:** `WeightDistributor` prepares head-aligned Attention and column/row FFN shards; `TensorIntegrityValidator`, `ManifestBuilder`, and `CorruptedWeightHandler` enforce SHA-256/CRC32 integrity, `NaN`/`Inf` detection, and quarantine/healing.

### Member 3 – Distributed Attention & Tensor Parallelism (`src/dmg/attention/`)
- **Head-Aligned Parallelism:** Splits `q_proj`, `k_proj`, `v_proj` column-parallel (supporting MHA and GQA) and `o_proj` row-parallel so partial outputs synchronize via a single `TensorParallelGroup.all_reduce_sum()` per layer (wrapping `torch.distributed` when initialized, with float64-accumulated fallback).
- **Reference Equivalence:** Verified against `ReferenceSingleNodeAttention` with `max_abs_diff < 1e-4` across `world_size=2` and `world_size=4`.

### Member 4 – Distributed Feed-Forward Network & Tensor Communication (`src/dmg/ffn/`)
- **Megatron-Style SwiGLU Parallelism:** `gate_proj` and `up_proj` run column-parallel so `SiLU(x W_gate^T) * (x W_up^T)` executes locally with zero communication; `down_proj` runs row-parallel and synchronizes through `TensorCommunicator` with SHA-256 packet verification and optional FP16 wire compression.

### Member 5 – Asynchronous Paged KV-Cache (`src/dmg/kv_cache/`)
- **Zero External Fragmentation:** `PagedBlockPool` pre-allocates fixed-size physical KV blocks `[num_blocks, num_kv_heads, block_size, head_dim]` in contiguous slabs with O(1) free-list acquisition and reuse.
- **Lifecycle & Eviction:** `AsyncKVCacheManager` isolates sessions per `request_id`, enforces `max_context_length`, performs LRU eviction under memory pressure, and guarantees immediate zero-leak block reclamation on completion or cancellation.

### Member 6 – FastAPI Gateway & Async Request Lifecycle (`src/dmg/api/`)
- **Endpoints:** `POST /v1/inference`, `POST /v1/inference/stream` (SSE), `GET /v1/requests/{id}`, `DELETE /v1/requests/{id}`, `GET /health`, `GET /status`, and Swagger/OpenAPI at `/docs`.
- **Observability:** Structured JSON logging with `X-Request-ID` / `X-Correlation-ID` propagation, bounded concurrency queueing (`AsyncInferenceQueue`), per-request deadlines, and standardized error envelopes.
