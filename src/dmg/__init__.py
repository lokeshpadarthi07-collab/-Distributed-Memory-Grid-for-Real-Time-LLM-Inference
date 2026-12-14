"""
Distributed Memory Grid for Real-Time LLM Inference (DMG).

Enterprise-level Python distributed inference platform integrating all 6 modules:
- Member 1 (`dmg.network`): Master-Worker Asyncio RPC & gRPC Coordination
- Member 2 (`dmg.model_loader`): Safetensors Zero-Copy mmap Weight Loading & Sharding
- Member 3 (`dmg.attention`): Distributed Attention & Tensor Parallelism
- Member 4 (`dmg.ffn`): Distributed SwiGLU Feed-Forward & Tensor Communication
- Member 5 (`dmg.kv_cache`): Asynchronous Paged KV-Cache & Memory Management
- Member 6 (`dmg.api`): FastAPI Gateway, Streaming SSE & Request Lifecycle
- Unified Engine (`dmg.engine`): End-to-End Distributed Inference Pipeline
"""

__version__ = "1.0.0"
