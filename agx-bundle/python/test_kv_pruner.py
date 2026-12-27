"""Standalone Unit & Spoof Tests for Attention-Guided Far-Prefix FWHT KV Pruning (`kv_pruner.py`)."""
from __future__ import annotations

import math
import unittest

import mlx.core as mx

from kv_pruner import prune_fwht_kv_cache
from prefix_kv import FastFWHTAdaptiveKVCache, fwht_adaptive_sdpa, make_rht_signs


class TestKVPruner(unittest.TestCase):
    def test_pruner_shrinks_far_prefix_preserves_sinks_local_window_rope_offset_and_decodes(self) -> None:
        mx.random.seed(11)
        B, n_q, n_kv, D = 1, 16, 2, 128
        signs = make_rht_signs(D, seed=42)
        c = FastFWHTAdaptiveKVCache(8, 4, 64, signs, sink_tokens=4, compress_after=64)

        # Populate 1,024 tokens with a strong high-norm "needle" key planted at body position 120!
        k_all = (mx.random.normal((B, n_kv, 1024, D)) * 0.25).astype(mx.bfloat16)
        v_all = (mx.random.normal((B, n_kv, 1024, D)) * 0.25).astype(mx.bfloat16)
        k_needle = (mx.ones((B, n_kv, 1, D)) * 3.0).astype(mx.bfloat16)
        k_all[:, :, 124:125, :] = k_needle  # 4 sinks + body idx 120
        c.update_and_fetch(k_all, v_all)
        mx.eval(c.k_sink, c.v_sink, c.keys, c.values)

        orig_offset = c.offset
        orig_nbytes = c.nbytes
        orig_sink_k = mx.array(c.k_sink)

        # Prune 1,020 body tokens -> 256 far + 128 local = 384 body tokens!
        meta = prune_fwht_kv_cache([c], keep_far_tokens=256, local_window=128, min_prune_trigger=512)
        self.assertTrue(meta["pruned"])
        self.assertEqual(meta["before_body"], 1020)
        self.assertEqual(meta["after_body"], 384)
        self.assertGreater(meta["ratio_x"], 2.5)
        # RoPE logical offset & attention sinks MUST remain 100% preserved!
        self.assertEqual(c.offset, orig_offset)
        self.assertLess(c.nbytes, orig_nbytes * 0.5)
        self.assertEqual(float(mx.max(mx.abs(c.k_sink - orig_sink_k)).item()), 0.0)

        # Both L=1 decode AND L=8 multi-token append MUST work cleanly after pruning!
        q1 = mx.random.normal((B, n_q, 1, D)).astype(mx.bfloat16)
        k1 = mx.random.normal((B, n_kv, 1, D)).astype(mx.bfloat16)
        v1 = mx.random.normal((B, n_kv, 1, D)).astype(mx.bfloat16)
        kt, vt = c.update_and_fetch(k1, v1)
        out1 = fwht_adaptive_sdpa(q1, kt, vt, c, scale=1.0 / math.sqrt(D), mask=None)
        mx.eval(out1)
        self.assertEqual(out1.shape, (B, n_q, 1, D))
        self.assertTrue(bool(mx.all(mx.isfinite(out1)).item()))

        q8 = mx.random.normal((B, n_q, 8, D)).astype(mx.bfloat16)
        k8 = mx.random.normal((B, n_kv, 8, D)).astype(mx.bfloat16)
        v8 = mx.random.normal((B, n_kv, 8, D)).astype(mx.bfloat16)
        kt8, vt8 = c.update_and_fetch(k8, v8)
        out8 = fwht_adaptive_sdpa(q8, kt8, vt8, c, scale=1.0 / math.sqrt(D), mask="causal")
        mx.eval(out8)
        self.assertEqual(out8.shape, (B, n_q, 8, D))
        self.assertTrue(bool(mx.all(mx.isfinite(out8)).item()))

    def test_short_context_below_trigger_is_never_pruned(self) -> None:
        signs = make_rht_signs(128, seed=42)
        c = FastFWHTAdaptiveKVCache(8, 4, 64, signs, sink_tokens=4, compress_after=64)
        c.update_and_fetch(mx.zeros((1, 2, 256, 128), dtype=mx.bfloat16), mx.zeros((1, 2, 256, 128), dtype=mx.bfloat16))
        meta = prune_fwht_kv_cache([c], keep_far_tokens=256, local_window=128, min_prune_trigger=1024)
        self.assertFalse(meta["pruned"])
        self.assertEqual(c.body_len, 252)


if __name__ == "__main__":
    unittest.main()
