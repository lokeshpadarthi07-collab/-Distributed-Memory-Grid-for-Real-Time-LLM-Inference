"""
Rotary Position Embeddings (RoPE), RMSNorm, and Numerically Stable Softmax
used by Member 3's Distributed Attention and the unified Transformer engine.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np


def rms_norm(
    x: np.ndarray[Any, Any],
    weight: np.ndarray[Any, Any],
    eps: float = 1e-5,
) -> np.ndarray[Any, Any]:
    """Root Mean Square Layer Normalization (LLaMA/Mistral/Qwen standard)."""
    x_f32 = x.astype(np.float32, copy=False)
    variance = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    normed = x_f32 / np.sqrt(variance + eps)
    return (normed * weight.astype(np.float32, copy=False)).astype(x.dtype, copy=False)


def stable_softmax(x: np.ndarray[Any, Any], axis: int = -1) -> np.ndarray[Any, Any]:
    """Numerically stable softmax computed in float32."""
    x_f32 = x.astype(np.float32, copy=False)
    x_max = np.max(x_f32, axis=axis, keepdims=True)
    exp_x = np.exp(x_f32 - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def compute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    position_offset: int = 0,
    rope_theta: float = 10000.0,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compute cosine and sine RoPE tables of shape `[1, 1, seq_len, head_dim]`."""
    inv_freq = 1.0 / (
        rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim))
    )
    positions = np.arange(position_offset, position_offset + seq_len, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)  # [seq_len, head_dim / 2]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [seq_len, head_dim]
    cos = np.cos(emb)[None, None, :, :]
    sin = np.sin(emb)[None, None, :, :]
    return cos, sin


def _rotate_half(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([-x2, x1], axis=-1)


def apply_rotary_pos_emb(
    q: np.ndarray[Any, Any],
    k: np.ndarray[Any, Any],
    *,
    position_offset: int = 0,
    rope_theta: float = 10000.0,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """
    Apply Rotary Position Embeddings to Query `[B, H_q, S, D]` and Key `[B, H_kv, S, D]`.
    """
    seq_len = q.shape[2]
    head_dim = q.shape[3]
    cos, sin = compute_rope_cos_sin(
        seq_len, head_dim, position_offset=position_offset, rope_theta=rope_theta
    )
    q_rot = (q.astype(np.float32) * cos + _rotate_half(q.astype(np.float32)) * sin).astype(
        q.dtype
    )
    k_rot = (k.astype(np.float32) * cos + _rotate_half(k.astype(np.float32)) * sin).astype(
        k.dtype
    )
    return q_rot, k_rot
