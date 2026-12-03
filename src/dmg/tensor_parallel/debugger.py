"""
Numerical discrepancy debugger and multi-worker topology validator for Distributed Attention.
Computes fine-grained error metrics (L_inf, MAE, MSE, Cosine Similarity, SNR dB)
and localizes diverging token/head indices across cluster configurations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from dmg.tensor_parallel.exceptions import ParallelShapeMismatchError


@dataclass
class DiscrepancyReport:
    """Detailed numerical error analysis comparing two activation tensors."""

    max_absolute_error: float
    mean_absolute_error: float
    mean_squared_error: float
    cosine_similarity: float
    snr_db: float
    worst_token_idx: int
    worst_dim_idx: int
    is_valid: bool


class AttentionDiscrepancyDebugger:
    """
    Audits distributed attention outputs against reference ground-truth
    to detect precision drift, accumulated floating-point roundoff, or synchronization errors.
    """

    def __init__(self, atol: float = 1e-4, rtol: float = 1e-3):
        self.atol = atol
        self.rtol = rtol

    def analyze(
        self,
        actual: List[List[float]],
        reference: List[List[float]],
    ) -> DiscrepancyReport:
        """Perform comprehensive statistical discrepancy analysis."""
        seq_len = len(actual)
        if seq_len != len(reference):
            raise ParallelShapeMismatchError(
                f"Sequence length mismatch: {seq_len} vs {len(reference)}"
            )

        hidden_dim = len(actual[0]) if seq_len > 0 else 0
        if hidden_dim != len(reference[0]):
            raise ParallelShapeMismatchError(
                f"Hidden dimension mismatch: {hidden_dim} vs {len(reference[0])}"
            )

        max_err = 0.0
        total_abs_err = 0.0
        total_sq_err = 0.0
        signal_energy = 0.0
        worst_t = 0
        worst_d = 0

        dot_product = 0.0
        norm_actual_sq = 0.0
        norm_ref_sq = 0.0

        num_elements = seq_len * hidden_dim
        for t in range(seq_len):
            for d in range(hidden_dim):
                act_val = actual[t][d]
                ref_val = reference[t][d]

                err = abs(act_val - ref_val)
                total_abs_err += err
                sq_err = err * err
                total_sq_err += sq_err
                signal_energy += ref_val * ref_val

                dot_product += act_val * ref_val
                norm_actual_sq += act_val * act_val
                norm_ref_sq += ref_val * ref_val

                if err > max_err:
                    max_err = err
                    worst_t = t
                    worst_d = d

        mae = total_abs_err / max(1, num_elements)
        mse = total_sq_err / max(1, num_elements)

        # Cosine similarity
        denom = math.sqrt(norm_actual_sq) * math.sqrt(norm_ref_sq)
        cosine_sim = dot_product / denom if denom > 0 else 1.0

        # Signal-to-Noise Ratio (dB)
        if total_sq_err == 0.0:
            snr_db = 100.0  # Perfect match
        elif signal_energy == 0.0:
            snr_db = 0.0
        else:
            snr_db = 10.0 * math.log10(signal_energy / total_sq_err)

        is_valid = max_err <= self.atol or (max_err <= self.rtol * max(1.0, math.sqrt(signal_energy / num_elements)))

        return DiscrepancyReport(
            max_absolute_error=round(max_err, 6),
            mean_absolute_error=round(mae, 6),
            mean_squared_error=round(mse, 8),
            cosine_similarity=round(cosine_sim, 6),
            snr_db=round(snr_db, 2),
            worst_token_idx=worst_t,
            worst_dim_idx=worst_d,
            is_valid=is_valid,
        )
