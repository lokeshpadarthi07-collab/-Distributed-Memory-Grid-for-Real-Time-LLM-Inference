"""
Unit tests for CompatibilityMatrixEvaluator and CompatibilityReport generation
(`compatibility_report.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

from dmg.model_loader.compatibility_report import (
    ArchitecturePreset,
    CompatibilityMatrixEvaluator,
)
from dmg.model_loader.config import LLMModelConfig


def test_default_compatibility_matrix_evaluation(tmp_path: Path) -> None:
    evaluator = CompatibilityMatrixEvaluator()
    report = evaluator.evaluate(world_sizes=(1, 2, 4, 8))

    assert report.total_configurations_tested == 12
    assert report.supported_count > 0
    # qwen-1.8b has num_key_value_heads=4, so world_size=8 must be flagged unsupported
    qwen_ws8 = [
        e
        for e in report.entries
        if e.preset_name == "qwen-1.8b-gqa-fp32" and e.world_size == 8
    ]
    assert len(qwen_ws8) == 1
    assert not qwen_ws8[0].supported
    assert "num_key_value_heads" in qwen_ws8[0].limitation_or_reason

    md_path = report.save_markdown(tmp_path / "COMPATIBILITY.md")
    json_path = report.save_json(tmp_path / "compatibility.json")

    assert md_path.exists()
    assert json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "## Supported Configuration Matrix" in md_text
    assert "## Model Setup & Loading Limitations" in md_text

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["total_configurations_tested"] == 12
    assert len(parsed["loading_limitations"]) >= 5


def test_custom_preset_memory_savings() -> None:
    preset = ArchitecturePreset(
        preset_name="tiny-test-gqa",
        architecture="LlamaForCausalLM",
        config=LLMModelConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=4,
            torch_dtype="F16",
        ),
    )
    evaluator = CompatibilityMatrixEvaluator()
    report = evaluator.evaluate(presets=[preset], world_sizes=(1, 4))

    assert report.supported_count == 2
    ws1, ws4 = report.entries
    assert ws1.memory_savings_pct == 0.0
    assert ws4.memory_savings_pct > 0.0
    assert ws4.per_node_memory_mb < ws1.per_node_memory_mb
