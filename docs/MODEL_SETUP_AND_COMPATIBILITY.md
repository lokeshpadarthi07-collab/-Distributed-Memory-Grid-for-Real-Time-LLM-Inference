# Model Setup, Compatibility Matrix & Loading Limitations (Member 2)

This document details supported Hugging Face LLM architectures, checkpoint setup requirements, distributed tensor-parallelism constraints, and operational limitations for the **Distributed Memory Grid (`dmg.model_loader`)**.

---

## 1. Checkpoint Directory Setup Requirements

Every model checkpoint directory loaded by `LLMWeightLoader` must contain:

1. **`config.json`** — Standard Hugging Face Transformer configuration specifying:
   - `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`
   - `num_attention_heads`, `num_key_value_heads` (defaults to `num_attention_heads` for MHA)
   - `max_position_embeddings`, `rms_norm_eps`, `torch_dtype` (`F32`, `F16`, or `BF16`)
2. **Safetensors Weights** — Either:
   - Single-shard checkpoint: `model.safetensors`, **or**
   - Multi-shard checkpoint: `model.safetensors.index.json` + `model-00001-of-0000N.safetensors`

> **Security Note:** Legacy PyTorch `.bin` / `.pt` pickle files are intentionally not supported to prevent arbitrary code execution during checkpoint deserialization.

---

## 2. Supported Architectures & Parallelism Compatibility

| Preset | Architecture | Dtype | Attention | `world_size=1` | `world_size=2` | `world_size=4` | `world_size=8` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama-7b-mha-fp16` | `LlamaForCausalLM` | `F16` | MHA (32:32) | PASS | PASS | PASS | PASS |
| `mistral-7b-gqa-bf16` | `MistralForCausalLM` | `BF16` | GQA (32:8) | PASS | PASS | PASS | PASS |
| `qwen-1.8b-gqa-fp32` | `Qwen2ForCausalLM` | `F32` | GQA (16:4) | PASS | PASS | PASS | UNSUPPORTED *(KV heads=4 < 8)* |

You can regenerate an up-to-date Markdown or JSON compatibility report programmatically:

```python
from dmg.model_loader import CompatibilityMatrixEvaluator

report = CompatibilityMatrixEvaluator().evaluate(world_sizes=(1, 2, 4, 8))
report.save_markdown("docs/compatibility_report.md")
report.save_json("docs/compatibility_report.json")
```

---

## 3. Documented Loading Limitations & Constraints

1. **Header Ceiling:** Individual `.safetensors` headers are capped at **100 MB** (`MAX_HEADER_SIZE_BYTES`) to prevent memory exhaustion on malformed or adversarial checkpoints.
2. **Even Tensor-Parallel Divisibility:** `num_attention_heads`, `num_key_value_heads`, and `intermediate_size` must each be evenly divisible by `world_size`.
3. **RoPE Head Dimension Constraint:** `head_dim = hidden_size // num_attention_heads` must be an even integer for Rotary Position Embeddings.
4. **Zero-Copy Read-Only Views:** `MemoryMappedWeightStore.get_tensor(..., copy=False)` returns read-only NumPy views backed directly by OS `mmap` pages. Pass `copy=True` (or use `to_framework_tensor(..., copy=True)`) before in-place mutations.
5. **BF16 Representation in NumPy:** Raw `BF16` buffers are surfaced as `uint16` arrays in NumPy; convert with `bf16_words_to_fp32()` or bridge to PyTorch `bfloat16` tensors prior to CPU arithmetic.
6. **Contiguous Worker Ranks:** Cluster shard distribution (`prepare_distributed_shards`) requires contiguous worker ranks `0..world_size-1` with matching `world_size` metadata.
