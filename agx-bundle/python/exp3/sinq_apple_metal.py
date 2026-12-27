"""Self-Contained NumPy Port of SINQ Sinkhorn Dual-Scaling (`sinkhorn_log_np`, arXiv:2509.22944).

Used by `agx_pack.py` to fold zero-overhead Sinkhorn row/column pre-conditioning into
native Apple MLX quantized weights (`zsinq_q6`, `zsinq_mix`, `zsinq_q5`).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def sinkhorn_log_np(
    w_f32: np.ndarray,
    order: int = 16,
    clip_min: float = 1e-3,
    clip_max: float = 1e3,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy port of SINQ's `sinkhorn_log` minimizing row/col std imbalance."""
    m = w_f32.astype(np.float32)

    def imbalance(mat: np.ndarray) -> float:
        s1 = mat.std(axis=1)
        s2 = mat.std(axis=0)
        s_min = max(1e-12, float(min(s1.min(), s2.min())))
        s_max = float(max(s1.max(), s2.max()))
        return s_max / s_min

    tgt_small = (
        float(
            min(
                np.clip(m.std(axis=1), clip_min, clip_max).min(),
                np.clip(m.std(axis=0), clip_min, clip_max).min(),
            )
        )
        + eps
    )
    log_mu1 = np.zeros((1, m.shape[1]), dtype=np.float32)  # col scales
    log_mu2 = np.zeros((m.shape[0], 1), dtype=np.float32)  # row scales
    imb_min = imbalance(m)
    mu1_star = np.ones_like(log_mu1)
    mu2_star = np.ones_like(log_mu2)

    for _ in range(order):
        mu1 = np.exp(log_mu1)
        mu2 = np.exp(log_mu2)
        cur = (m / mu1) / mu2
        ib = imbalance(cur)
        if ib <= imb_min:
            imb_min = ib
            mu1_star = mu1.copy()
            mu2_star = mu2.copy()
        else:
            break
        std_r = np.clip(cur.std(axis=1, keepdims=True), clip_min, clip_max)
        std_c = np.clip(cur.std(axis=0, keepdims=True), clip_min, clip_max)
        sal_col = np.log(np.clip(std_c / tgt_small, 0.7, 2.0))
        sal_row = np.log(np.clip(std_r / tgt_small, 0.7, 2.0))
        log_mu1 = np.clip(log_mu1 + sal_col, -0.3, 10.0)
        log_mu2 = np.clip(log_mu2 + sal_row, -0.3, 10.0)

    scaled = (m / mu1_star) / mu2_star
    # Preserve global RMS scale so narrow-exponent formats never underflow.
    g_ratio = float(np.std(m) / max(1e-12, float(np.std(scaled))))
    scaled = scaled * g_ratio
    mu2_star = mu2_star / g_ratio
    return scaled, mu1_star.reshape(-1), mu2_star.reshape(-1)
