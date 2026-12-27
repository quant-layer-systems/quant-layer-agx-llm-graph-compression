"""Standalone Unit Tests for AGX Bundle (SpecLookup + FWHT Adaptive KV + L2 Disk Prefix Cache)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from agx_config import DEFAULT_REGISTRY, load_registry, resolve_model_config, validate_config_block
from agx_telemetry import fast_snapshot
from agx_tokenizer import FastAGXTokenizer
from prefix_kv import (
    FastFWHTAdaptiveKVCache,
    L1PrefixStore,
    fwht_adaptive_sdpa,
    fwht_rotate,
    load_prefix_kv_snapshot,
    make_fwht_kv_cache,
    make_rht_signs,
    prefix_breakeven_tokens,
    save_prefix_kv_snapshot,
)
from spec_lookup import MultiNGramSuffixIndex


class TestSpecLookup(unittest.TestCase):
    def test_longest_suffix_match_and_no_self_tail_bug(self) -> None:
        idx = MultiNGramSuffixIndex(max_n=4, min_n=2, draft_k=4)
        idx.extend([10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30])
        self.assertEqual(idx.propose(), [40, 50, 60, 70])
        idx2 = MultiNGramSuffixIndex(max_n=4, min_n=2, draft_k=4)
        idx2.extend([1, 2, 3, 4, 5, 6])
        self.assertIsNone(idx2.propose())

    def test_fwht_kv_disk_snapshot_roundtrip_and_tamper_spoof(self) -> None:
        rng = np.random.default_rng(5)
        signs = make_rht_signs(128, seed=42)
        caches = make_fwht_kv_cache(8, signs, kv_mode="adaptive_edge", edge_layers=2, compress_after=64)
        self.assertEqual((caches[0].k_bits, caches[0].v_bits, caches[0].group_size), (8, 4, 64))
        self.assertEqual((caches[3].k_bits, caches[3].v_bits, caches[3].group_size), (6, 3, 128))
        k = mx.array(rng.standard_normal((1, 8, 128, 128)).astype(np.float32)).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((1, 8, 128, 128)).astype(np.float32)).astype(mx.bfloat16)
        for c in caches:
            c.update_and_fetch(k, v)
        self.assertEqual(caches[3].offset, 128)
        self.assertEqual(caches[3].body_len, 124)

        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "prefix.safetensors"
            sz = save_prefix_kv_snapshot(caches, snap, "bundle-v2", [1, 2, 3, 4])
            self.assertGreater(sz, 0)
            restored = load_prefix_kv_snapshot(snap, signs, "bundle-v2", [1, 2, 3, 4])
            self.assertEqual(len(restored), 8)
            self.assertEqual((restored[0].k_bits, restored[0].v_bits, restored[0].group_size), (8, 4, 64))
            self.assertEqual((restored[3].k_bits, restored[3].v_bits, restored[3].group_size), (6, 3, 128))
            self.assertEqual(restored[3].offset, 128)
            self.assertEqual(restored[3].body_len, 124)
            # Spoof: wrong prefix_ids MUST raise SHA-256 mismatch!
            with self.assertRaises(ValueError):
                load_prefix_kv_snapshot(snap, signs, "bundle-v2", [1, 2, 3, 999])

    def test_l1_prefix_store_fork_isolation_and_breakeven(self) -> None:
        self.assertEqual(prefix_breakeven_tokens(0.002, 10000.0, min_floor=1), 20)
        self.assertEqual(prefix_breakeven_tokens(0.002, 500.0, min_floor=64), 64)
        rng = np.random.default_rng(7)
        signs = make_rht_signs(128, seed=42)
        c = FastFWHTAdaptiveKVCache(8, 4, 64, signs=signs, sink_tokens=4, compress_after=256)
        k = mx.array(rng.standard_normal((1, 8, 32, 128)).astype(np.float32)).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((1, 8, 32, 128)).astype(np.float32)).astype(mx.bfloat16)
        c.update_and_fetch(k, v)
        l1 = L1PrefixStore(max_entries=2)
        l1.put("k1", [c])
        fork = l1.get("k1")
        assert fork is not None
        self.assertEqual(fork[0].offset, 32)
        # Appending to fork MUST NOT mutate cached L1 snapshot!
        fork[0].update_and_fetch(k[:, :, :4, :], v[:, :, :4, :])
        self.assertEqual(fork[0].offset, 36)
        fork2 = l1.get("k1")
        assert fork2 is not None
        self.assertEqual(fork2[0].offset, 32)

    def test_config_registry_closed_world_and_model_resolution(self) -> None:
        reg = load_registry(DEFAULT_REGISTRY)
        self.assertEqual(reg["schema"], "agx-profile-registry/v1")
        # Spoof: unknown key MUST fail closed-world validation!
        bad_cfg = dict(reg["defaults"])
        bad_cfg["rogue_knob"] = 999
        with self.assertRaises(ValueError):
            validate_config_block(bad_cfg)

        root = Path(__file__).resolve().parents[2]
        m06 = root / "models" / "Qwen3-0.6B"
        if m06.exists():
            r06 = resolve_model_config(m06, goal="balanced")
            self.assertEqual(r06["calibration_status"], "VERIFIED")
            self.assertEqual(r06["config"]["weight_profile"], "zsinq_q6")
            r06f = resolve_model_config(m06, goal="max_fidelity")
            self.assertEqual(r06f["calibration_status"], "VERIFIED")
            self.assertEqual(r06f["config"]["weight_profile"], "fsinq_q6")
        # Pure config.json read (zero tensors loaded into RAM!):
        m8 = root / "models" / "Qwen3-8B"
        if m8.exists():
            r8 = resolve_model_config(m8, goal="balanced")
            self.assertEqual(r8["calibration_status"], "UNVERIFIED_CANDIDATE")
            self.assertEqual(r8["model_spec"]["family"], "qwen3")
            self.assertGreater(r8["model_spec"]["est_params_b"], 7.0)

    def test_fast_kernel_telemetry_and_rust_tokenizer(self) -> None:
        snap = fast_snapshot()
        self.assertGreater(snap["phys_footprint_mb"], 0.0)
        self.assertGreaterEqual(snap["phys_footprint_peak_mb"], snap["phys_footprint_mb"])
        root = Path(__file__).resolve().parents[2]
        m06 = root / "models" / "Qwen3-0.6B"
        if m06.exists():
            tk = FastAGXTokenizer(m06)
            ids = tk.format_chat_ids("Hello")
            self.assertGreater(len(ids), 5)
            self.assertIn(151645, tk.stop_ids)


if __name__ == "__main__":
    unittest.main()
