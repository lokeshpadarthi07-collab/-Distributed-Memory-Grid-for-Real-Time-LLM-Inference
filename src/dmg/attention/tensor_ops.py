"""
Tensor Splitting, Merging, Head Partitioning, and Shape Validation Utilities (Member 3).
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from dmg.core.exceptions import ShapeMismatchError, TensorParallelError


def validate_tensor_shape(
    tensor: np.ndarray[Any, Any],
    expected_shape: Tuple[Optional[int], ...],
    *,
    name: str = "tensor",
) -> None:
    """
    Validate `tensor.shape` against `expected_shape` (where `None` acts as a wildcard
    for dynamic batch or sequence dimensions).
    """
    if tensor.ndim != len(expected_shape):
        raise ShapeMismatchError(
            f"Rank mismatch for '{name}': expected {len(expected_shape)}D shape "
            f"{expected_shape}, got {tensor.ndim}D {tensor.shape}"
        )
    for axis, (actual, expected) in enumerate(zip(tensor.shape, expected_shape)):
        if expected is not None and actual != expected:
            raise ShapeMismatchError(
                f"Dimension mismatch for '{name}' on axis {axis}: "
                f"expected {expected} (pattern {expected_shape}), got {actual} ({tensor.shape})"
            )


def split_tensor_along_dim(
    tensor: np.ndarray[Any, Any],
    num_partitions: int,
    *,
    dim: int = -1,
) -> List[np.ndarray[Any, Any]]:
    """Evenly split `tensor` into `num_partitions` contiguous slices along `dim`."""
    if num_partitions <= 0:
        raise TensorParallelError(f"num_partitions must be >= 1, got {num_partitions}")
    actual_dim = dim if dim >= 0 else tensor.ndim + dim
    if actual_dim < 0 or actual_dim >= tensor.ndim:
        raise TensorParallelError(
            f"Invalid split dim {dim} for tensor with shape {tensor.shape}"
        )
    dim_size = tensor.shape[actual_dim]
    if dim_size % num_partitions != 0:
        raise TensorParallelError(
            f"Cannot evenly split dim {actual_dim} (size {dim_size}) into {num_partitions} partitions"
        )
    return [np.ascontiguousarray(chunk) for chunk in np.split(tensor, num_partitions, axis=actual_dim)]


def merge_tensors_along_dim(
    chunks: Sequence[np.ndarray[Any, Any]],
    *,
    dim: int = -1,
) -> np.ndarray[Any, Any]:
    """Merge partitioned tensor chunks back into a unified tensor along `dim`."""
    if not chunks:
        raise TensorParallelError("Cannot merge an empty list of tensor chunks.")
    return np.ascontiguousarray(np.concatenate(list(chunks), axis=dim))


def split_attention_heads(
    tensor: np.ndarray[Any, Any], num_heads: int, head_dim: int
) -> np.ndarray[Any, Any]:
    """
    Reshape `[batch, seq_len, num_heads * head_dim]` into
    `[batch, num_heads, seq_len, head_dim]` for parallel multi-head attention.
    """
    validate_tensor_shape(tensor, (None, None, num_heads * head_dim), name="attn_proj")
    batch, seq_len, _ = tensor.shape
    return tensor.reshape(batch, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)


def merge_attention_heads(tensor: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """
    Merge `[batch, num_heads, seq_len, head_dim]` back into
    `[batch, seq_len, num_heads * head_dim]`.
    """
    if tensor.ndim != 4:
        raise ShapeMismatchError(
            f"Expected 4D attention head tensor [B, H, S, D], got {tensor.shape}"
        )
    batch, num_heads, seq_len, head_dim = tensor.shape
    return np.ascontiguousarray(
        tensor.transpose(0, 2, 1, 3).reshape(batch, seq_len, num_heads * head_dim)
    )
