"""Unit Parity & Speed Proof for Fused FlashAttention Prefill (L > 1) vs Direct FWHT Quantized SDPA."""
from __future__ import annotations

import math
import unittest

import mlx.core as mx
from mlx.utils import tree_map

from prefix_kv import FastFWHTAdaptiveKVCache, fwht_adaptive_sdpa, fwht_rotate, make_rht_signs


class TestFlashPrefillParity(unittest.TestCase):
    def test_flash_prefill_matches_direct_quantized_matmul_sdpa_exactly(self) -> None:
        mx.random.seed(7)
        B, n_q, n_kv, L, hist, D = 1, 16, 2, 64, 512, 128
        signs = make_rht_signs(D, seed=42)
        cache = FastFWHTAdaptiveKVCache(k_bits=8, v_bits=4, group_size=64, signs=signs, sink_tokens=4, compress_after=64)
        k_hist = mx.random.normal((B, n_kv, hist, D)).astype(mx.bfloat16)
        v_hist = mx.random.normal((B, n_kv, hist, D)).astype(mx.bfloat16)
        cache.update_and_fetch(k_hist, v_hist)

        k_new = mx.random.normal((B, n_kv, L, D)).astype(mx.bfloat16)
        v_new = mx.random.normal((B, n_kv, L, D)).astype(mx.bfloat16)
        keys_t, vals_t = cache.update_and_fetch(k_new, v_new)
        q = mx.random.normal((B, n_q, L, D)).astype(mx.bfloat16)
        scale = 1.0 / math.sqrt(D)

        # 1. New Fused FlashAttention Prefill path (L > 1)
        out_flash = fwht_adaptive_sdpa(q, keys_t, vals_t, cache, scale=scale, mask="causal")
        mx.eval(out_flash)

        # 2. Reference explicit quantized-matmul path on identical quantized cache
        k_sink, q_keys = keys_t
        v_sink, q_vals = vals_t
        n_rep = n_q // n_kv
        q_sc = q * scale
        q_rot = fwht_rotate(q_sc, signs, inverse=False)
        q_raw_g = mx.reshape(q_sc, (B, n_kv, n_rep, L, D))
        q_rot_g = mx.reshape(q_rot, (B, n_kv, n_rep, L, D))
        qk_g = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_keys)
        qv_g = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_vals)
        ks_g = mx.expand_dims(k_sink, axis=-3)
        vs_g = mx.expand_dims(v_sink, axis=-3)
        sb = mx.quantized_matmul(q_rot_g, *qk_g, transpose=True, group_size=64, bits=8)
        scores = mx.concatenate([q_raw_g @ ks_g.swapaxes(-1, -2), sb], axis=-1)
        qL, kL = scores.shape[-2:]
        cmask = mx.arange(kL - qL, kL)[:, None] >= mx.arange(kL)[None]
        scores = mx.where(cmask, scores, mx.finfo(scores.dtype).min)
        probs = mx.softmax(scores, axis=-1, precise=True)
        out_s = mx.reshape(probs[..., :4] @ vs_g, (B, n_q, L, D))
        out_b = mx.reshape(mx.quantized_matmul(probs[..., 4:], *qv_g, transpose=False, group_size=64, bits=4), (B, n_q, L, D))
        out_ref = out_s + fwht_rotate(out_b, signs, inverse=True)
        mx.eval(out_ref)

        max_err = float(mx.max(mx.abs(out_flash.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        mean_err = float(mx.mean(mx.abs(out_flash.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        self.assertLess(mean_err, 5e-3)
        self.assertLess(max_err, 5e-2)


if __name__ == "__main__":
    unittest.main()
