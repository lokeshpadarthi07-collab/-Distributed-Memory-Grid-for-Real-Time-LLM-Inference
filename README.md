# Distributed Memory Grid for Real-Time LLM Inference

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![Safetensors](https://img.shields.io/badge/Weights-HuggingFace%20Safetensors-FF6F00.svg)](https://github.com/huggingface/safetensors)
[![Zero-Copy mmap](https://img.shields.io/badge/Memory-Zero--Copy%20mmap%20%2B%20Paged%20KV--Cache-2E7D32.svg)]()
[![Tensor Parallelism](https://img.shields.io/badge/Parallelism-MHA%20%7C%20GQA%20%7C%20SwiGLU%20FFN-6A1B9A.svg)]()

An enterprise-level distributed Python inference engine for real-time Large Language Models (**Zaalima Development – Project 1**, Weeks 1–4 complete). All **6 system modules** are unified into one cohesive, fault-tolerant, tested, and container-ready application.

---

## System Architecture

```text
Client / Swagger UI
        │  HTTP POST /v1/inference  |  SSE /v1/inference/stream
        ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Member 6: FastAPI Gateway (src/dmg/api/)                               │
│  • Pydantic v2 Validation  • AsyncInferenceQueue  • Correlation IDs    │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Unified DistributedInferenceEngine (src/dmg/engine/)                   │
│  • Connects Member 2 (Safetensors mmap) -> Member 1 (Master/Workers)   │
│    -> Member 3 (Attention TP) -> Member 4 (FFN TP) -> Member 5 (KV)    │
└───────┬──────────────────────────┬─────────────────────────────────────┘
        │                          ▼
        │        ┌────────────────────────────────────────────┐
        │        │ Member 1: MasterServer & WorkerRegistry    │
        │        │  • Asyncio Binary RPC & gRPC .proto        │
        │        │  • Heartbeats, Failure Detection, Failover │
        │        └──────────┬────────────────────┬────────────┘
        ▼                   ▼                    ▼
┌─────────────────┐ ┌────────────────────┐ ┌────────────────────┐
│ Member 2:       │ │ Worker Rank 0      │ │ Worker Rank 1..N-1 │
│ Safetensors     │ │ • M3 Attention TP  │ │ • M3 Attention TP  │
│ Zero-Copy mmap  │ │ • M4 SwiGLU FFN TP │ │ • M4 SwiGLU FFN TP │
│ Sharding &      │ │ • M5 Paged KV Pool │ │ • M5 Paged KV Pool │
│ Integrity Check │ └────────────────────┘ └────────────────────┘
└─────────────────┘
```

---

## Complete 6-Module Architecture

| Module | Package | Key Capabilities |
| :--- | :--- | :--- |
| **Member 1 – Master-Worker Network** | [`src/dmg/network/`](src/dmg/network/) | Asyncio Master & Worker servers, `dmg_cluster.proto` gRPC service contract, binary tensor RPC transport, worker registry (`Active`/`Busy`/`Failed`/`Disconnected`), heartbeat TTL monitoring, barrier sync, automatic task failover & reconnection. |
| **Member 2 – Model Loading & Memory Mapping** | [`src/dmg/model_loader/`](src/dmg/model_loader/) | Zero-allocation Safetensors binary header parser, multi-shard index resolver, zero-copy OS `mmap` store, thread-pool layer prefetching & LRU cache, MHA/GQA/FFN weight sharding, SHA-256/CRC32 & `NaN`/`Inf` integrity validation, INT8/INT4 quantization, page warmer, corruption quarantine, benchmarks & compatibility reports. |
| **Member 3 – Distributed Attention Parallelism** | [`src/dmg/attention/`](src/dmg/attention/) | `TensorParallelGroup` (`torch.distributed` + deterministic collective backend), head-aligned MHA & GQA attention partitioning, RoPE & RMSNorm, incremental KV decoding, reference single-node numerical equivalence validation (`max_abs_diff < 1e-4`), latency benchmarks. |
| **Member 4 – Distributed FFN & Tensor Comm** | [`src/dmg/ffn/`](src/dmg/ffn/) | Megatron-style SwiGLU FFN parallelism (column-parallel `gate_proj`/`up_proj` + row-parallel `down_proj`), checksummed `TensorCommunicator` with optional FP16 wire compression, async stage barriers, lossless reconstruction & benchmarks. |
| **Member 5 – Asynchronous Paged KV-Cache** | [`src/dmg/kv_cache/`](src/dmg/kv_cache/) | Fixed-size `PagedBlockPool` guaranteeing **0.0% external memory fragmentation**, O(1) free-list block reuse, per-request isolation, LRU eviction under memory pressure, zero-leak cancellation cleanup, and memory/fragmentation profiler. |
| **Member 6 – FastAPI Inference Gateway** | [`src/dmg/api/`](src/dmg/api/) | Production FastAPI app with OpenAPI/Swagger, `POST /v1/inference`, `POST /v1/inference/stream` (SSE), `GET/DELETE /v1/requests/{id}`, `GET /health`, `GET /status`, bounded `AsyncInferenceQueue`, structured JSON logging & error envelopes. |

---

## Project Structure

```text
Distributed Memory Grid for Real-Time LLM Inference/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── README.md
├── docs/
│   ├── ARCHITECTURE.md
│   └── MODEL_SETUP_AND_COMPATIBILITY.md
├── scripts/
│   └── demo_end_to_end.py
├── src/dmg/
│   ├── core/               # Shared exceptions, protocols, structured JSON logging
│   ├── network/            # Member 1: Master, Worker, Registry, Scheduler, RPC & .proto
│   ├── model_loader/       # Member 2: Safetensors, mmap, Sharding, Validator, Benchmarks
│   ├── attention/          # Member 3: TensorParallelGroup, RoPE, Distributed Attention
│   ├── ffn/                # Member 4: Distributed SwiGLU FFN & TensorCommunicator
│   ├── kv_cache/           # Member 5: PagedBlockPool & AsyncKVCacheManager
│   ├── engine/             # Unified 6-Module DistributedInferenceEngine
│   └── api/                # Member 6: FastAPI Gateway, Schemas, AsyncInferenceQueue
└── tests/                  # Unit, integration, failure-scenario, and E2E test suites
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Run the Full Test Suite (All 6 Modules + E2E)

```bash
pytest -v
```

### 3. Run the End-to-End Live Demonstration

```bash
python scripts/demo_end_to_end.py
```

### 4. Docker Deployment

```bash
docker compose up --build
```

---

## Documentation

- [System Architecture & Integration Guide](docs/ARCHITECTURE.md)
- [Model Setup, Compatibility Matrix & Loading Limitations](docs/MODEL_SETUP_AND_COMPATIBILITY.md)
