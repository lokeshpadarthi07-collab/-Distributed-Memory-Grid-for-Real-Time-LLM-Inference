"""
Supported Model Configuration Matrix and Compatibility Report Generator (Week 4).

Validates supported Hugging Face LLM architectures (LLaMA, Mistral, Qwen, GQA/MQA/MHA),
dtype/parallelism combinations, and generates Markdown & JSON compatibility reports
documenting model setup requirements and loading limitations.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from dmg.core.exceptions import ConfigurationError
from dmg.model_loader.config import ConfigValidator, LLMModelConfig
from dmg.model_loader.diagnostics import CheckpointMemoryProfiler


@dataclass(frozen=True)
class ArchitecturePreset:
    """Reference LLM configuration preset used for compatibility matrix validation."""

    preset_name: str
    architecture: str
    config: LLMModelConfig


@dataclass(frozen=True)
class CompatibilityMatrixEntry:
    """Validation outcome for a specific (model preset, world_size) deployment combination."""

    preset_name: str
    architecture: str
    dtype: str
    world_size: int
    supported: bool
    attention_type: str
    total_parameters: int
    unsharded_memory_mb: float
    per_node_memory_mb: float
    memory_savings_pct: float
    limitation_or_reason: str = ""


@dataclass
class CompatibilityReport:
    """Structured compatibility and model-loading limitations report."""

    report_version: str
    total_configurations_tested: int
    supported_count: int
    unsupported_count: int
    entries: List[CompatibilityMatrixEntry] = field(default_factory=list)
    loading_limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        """Render the compatibility matrix and loading limitations as a Markdown document."""
        lines: List[str] = [
            "# Model Loading Compatibility Matrix & Setup Limitations",
            "",
            f"- **Report Version:** `{self.report_version}`",
            f"- **Configurations Evaluated:** {self.total_configurations_tested}",
            f"- **Supported:** {self.supported_count} | **Unsupported:** {self.unsupported_count}",
            "",
            "## Supported Configuration Matrix",
            "",
            "| Preset | Architecture | Dtype | Attention | World Size | Status | Per-Node RAM (MB) | Savings | Notes |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | :--- |",
        ]

        for entry in self.entries:
            status = "PASS" if entry.supported else "UNSUPPORTED"
            notes = entry.limitation_or_reason if entry.limitation_or_reason else "Validated"
            lines.append(
                f"| `{entry.preset_name}` | `{entry.architecture}` | `{entry.dtype}` | "
                f"{entry.attention_type} | {entry.world_size} | **{status}** | "
                f"{entry.per_node_memory_mb:.2f} | {entry.memory_savings_pct:.1f}% | {notes} |"
            )

        lines.extend(
            [
                "",
                "## Model Setup & Loading Limitations",
                "",
            ]
        )
        for idx, limitation in enumerate(self.loading_limitations, start=1):
            lines.append(f"{idx}. {limitation}")

        return "\n".join(lines) + "\n"

    def save_markdown(self, output_path: Union[str, Path]) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_markdown(), encoding="utf-8")
        return out

    def save_json(self, output_path: Union[str, Path]) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


DEFAULT_LOADING_LIMITATIONS: List[str] = [
    "Safetensors header size is strictly bounded to 100 MB per shard to prevent memory exhaustion on malformed files.",
    "Tensor parallelism requires num_attention_heads, num_key_value_heads, and intermediate_size to be evenly divisible by world_size.",
    "Rotary Position Embeddings (RoPE) require an even head_dim (hidden_size // num_attention_heads % 2 == 0).",
    "Zero-copy mmap views are read-only; writable operations or PyTorch contiguous transfers require copy=True.",
    "BF16 weights stored in NumPy use uint16 bit-container views and require bf16_words_to_fp32() or PyTorch bfloat16 casting before CPU math.",
    "Legacy PyTorch pickle checkpoints (.bin / .pt) are intentionally rejected for security; checkpoints must use Hugging Face .safetensors format.",
]


class CompatibilityMatrixEvaluator:
    """
    Evaluates supported LLM architectures and cluster topologies to produce
    auditable compatibility reports for deployment teams.
    """

    @staticmethod
    def default_presets() -> List[ArchitecturePreset]:
        """Return representative reference LLM presets covering MHA, GQA, and MQA."""
        return [
            ArchitecturePreset(
                preset_name="llama-7b-mha-fp16",
                architecture="LlamaForCausalLM",
                config=LLMModelConfig(
                    model_name_or_path="llama-7b",
                    architectures=("LlamaForCausalLM",),
                    vocab_size=32000,
                    hidden_size=4096,
                    intermediate_size=11008,
                    num_hidden_layers=32,
                    num_attention_heads=32,
                    num_key_value_heads=32,
                    torch_dtype="F16",
                ),
            ),
            ArchitecturePreset(
                preset_name="mistral-7b-gqa-bf16",
                architecture="MistralForCausalLM",
                config=LLMModelConfig(
                    model_name_or_path="mistral-7b",
                    architectures=("MistralForCausalLM",),
                    vocab_size=32000,
                    hidden_size=4096,
                    intermediate_size=14336,
                    num_hidden_layers=32,
                    num_attention_heads=32,
                    num_key_value_heads=8,
                    torch_dtype="BF16",
                ),
            ),
            ArchitecturePreset(
                preset_name="qwen-1.8b-gqa-fp32",
                architecture="Qwen2ForCausalLM",
                config=LLMModelConfig(
                    model_name_or_path="qwen-1.8b",
                    architectures=("Qwen2ForCausalLM",),
                    vocab_size=151936,
                    hidden_size=2048,
                    intermediate_size=5504,
                    num_hidden_layers=24,
                    num_attention_heads=16,
                    num_key_value_heads=4,
                    torch_dtype="F32",
                    tie_word_embeddings=True,
                ),
            ),
        ]

    @staticmethod
    def _classify_attention(config: LLMModelConfig) -> str:
        kv = config.num_key_value_heads or config.num_attention_heads
        if kv == 1:
            return "MQA"
        if kv < config.num_attention_heads:
            return f"GQA ({config.num_attention_heads}:{kv})"
        return "MHA"

    def evaluate(
        self,
        presets: Optional[List[ArchitecturePreset]] = None,
        world_sizes: Tuple[int, ...] = (1, 2, 4, 8),
    ) -> CompatibilityReport:
        """Evaluate every preset across `world_sizes` and compile a `CompatibilityReport`."""
        target_presets = presets if presets is not None else self.default_presets()
        entries: List[CompatibilityMatrixEntry] = []

        for preset in target_presets:
            cfg = preset.config
            attn_type = self._classify_attention(cfg)
            total_params = cfg.estimate_parameter_count()
            unsharded_mb = cfg.estimate_memory_bytes() / (1024.0 * 1024.0)
            profiler = CheckpointMemoryProfiler(cfg)

            for ws in world_sizes:
                try:
                    ConfigValidator.validate(cfg, world_size=ws)
                    mem_report = profiler.profile_cluster(world_size=ws)
                    per_node_mb = mem_report.per_node_profiles[0].total_megabytes
                    savings_pct = (1.0 - mem_report.memory_savings_ratio) * 100.0
                    entries.append(
                        CompatibilityMatrixEntry(
                            preset_name=preset.preset_name,
                            architecture=preset.architecture,
                            dtype=cfg.torch_dtype,
                            world_size=ws,
                            supported=True,
                            attention_type=attn_type,
                            total_parameters=total_params,
                            unsharded_memory_mb=unsharded_mb,
                            per_node_memory_mb=per_node_mb,
                            memory_savings_pct=savings_pct,
                        )
                    )
                except ConfigurationError as exc:
                    entries.append(
                        CompatibilityMatrixEntry(
                            preset_name=preset.preset_name,
                            architecture=preset.architecture,
                            dtype=cfg.torch_dtype,
                            world_size=ws,
                            supported=False,
                            attention_type=attn_type,
                            total_parameters=total_params,
                            unsharded_memory_mb=unsharded_mb,
                            per_node_memory_mb=0.0,
                            memory_savings_pct=0.0,
                            limitation_or_reason=str(exc),
                        )
                    )

        supported_count = sum(1 for e in entries if e.supported)
        return CompatibilityReport(
            report_version="1.0.0",
            total_configurations_tested=len(entries),
            supported_count=supported_count,
            unsupported_count=len(entries) - supported_count,
            entries=entries,
            loading_limitations=list(DEFAULT_LOADING_LIMITATIONS),
        )
