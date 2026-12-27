"""Standalone Unit & Spoof Tests for Wired Metal Pinning (`mx.set_wired_limit`) and L2 SSD Prefix Cache."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx

from agx_telemetry import pin_metal_working_set, unpin_metal_working_set
from prefix_kv import (
    FastFWHTAdaptiveKVCache,
    load_prefix_kv_snapshot,
    make_rht_signs,
    save_prefix_kv_snapshot,
)


class TestWiredAndL2Prefix(unittest.TestCase):
    def test_wired_memory_pin_and_unpin_roundtrip(self) -> None:
        pinned = pin_metal_working_set(0.80)
        try:
            if hasattr(mx, "set_wired_limit"):
                info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
                rec = int(info.get("max_recommended_working_set_size", 0))
                self.assertGreater(pinned, 0)
                self.assertLessEqual(pinned, int(rec * 0.85) + 1)
        finally:
            unpin_metal_working_set()

    def test_l2_ssd_prefix_snapshot_roundtrip_and_tampered_file_refusal(self) -> None:
        signs = make_rht_signs(128, seed=42)
        mx.eval(signs)
        c = FastFWHTAdaptiveKVCache(8, 4, 64, signs, sink_tokens=8, compress_after=128)
        k = mx.random.normal((1, 2, 200, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 200, 128)).astype(mx.bfloat16)
        c.update_and_fetch(k, v)
        mx.eval(c.k_sink, c.v_sink, c.keys, c.values)

        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "l2_test.safetensors"
            nbytes = save_prefix_kv_snapshot([c], snap, "llama8b:adaptive_edge", list(range(200)))
            self.assertGreater(nbytes, 0)
            restored = load_prefix_kv_snapshot(snap, signs, "llama8b:adaptive_edge", list(range(200)))
            self.assertEqual(len(restored), 1)
            self.assertEqual(restored[0].offset, 200)
            self.assertEqual(restored[0].body_len, 192)
            self.assertEqual(restored[0].sink_tokens, 8)
            self.assertEqual(restored[0].compress_after, 128)

            # Spoof: wrong bundle_id or altered prefix tokens MUST fail closed!
            with self.assertRaises(ValueError):
                load_prefix_kv_snapshot(snap, signs, "wrong_bundle", list(range(200)))
            with self.assertRaises(ValueError):
                load_prefix_kv_snapshot(snap, signs, "llama8b:adaptive_edge", list(range(199)) + [9999])


if __name__ == "__main__":
    unittest.main()
