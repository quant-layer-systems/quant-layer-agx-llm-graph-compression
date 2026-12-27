"""Standalone Regression Tests for Gate Hardening (Quorum Findings F1, F2, F3, F10)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agx_calibrate import verify_domain_promotion_evidence
from agx_config import DEFAULT_MODEL_CONFIG_DIR, load_model_config_file, resolve_model_config
from agx_domain_eval import _kl_top1
from agx_telemetry import fast_snapshot


class TestGateHardening(unittest.TestCase):
    def test_kl_top1_rejects_shape_mismatch_and_empty(self) -> None:
        a = np.zeros((4, 16), dtype=np.float32)
        b = np.zeros((3, 16), dtype=np.float32)
        with self.assertRaises(ValueError):
            _kl_top1(a, b)
        with self.assertRaises(ValueError):
            _kl_top1(np.zeros((0, 16), dtype=np.float32), np.zeros((0, 16), dtype=np.float32))
        kl, top1 = _kl_top1(a, a)
        self.assertEqual(kl, 0.0)
        self.assertEqual(top1, 1.0)

    def test_promotion_verifier_enforces_full100_kl_unload_and_domain_floor(self) -> None:
        gate = {"max_kl": 0.05, "max_ppl_x": 1.02, "require_needle_2k": True, "max_unload_delta_mb": 0.05}
        base_bf16 = {
            "tier": "full100",
            "total_passed": 34,
            "total_questions": 102,
            "kl_verified": True,
            "mean_kl": 0.0,
            "unload_delta_mb": 0.0,
            "per_domain": {"backend": {"passed": 3, "total": 6}, "applied_math_numerics": {"passed": 3, "total": 6}},
        }
        good_cand = {
            "tier": "full100",
            "total_passed": 34,
            "total_questions": 102,
            "kl_verified": True,
            "mean_kl": 0.0375,
            "unload_delta_mb": 0.0,
            "per_domain": {"backend": {"passed": 4, "total": 6}, "applied_math_numerics": {"passed": 2, "total": 6}},
        }

        with tempfile.TemporaryDirectory() as td:
            p_ref = Path(td) / "ref.json"
            p_cand = Path(td) / "cand.json"
            p_ref.write_text(json.dumps(base_bf16))
            p_cand.write_text(json.dumps(good_cand))
            ev = verify_domain_promotion_evidence(p_cand, p_ref, gate)
            self.assertEqual(ev["mean_kl"], 0.0375)

            # Spoof 1: core50 instead of full100
            p_cand.write_text(json.dumps({**good_cand, "tier": "core50"}))
            with self.assertRaises(ValueError):
                verify_domain_promotion_evidence(p_cand, p_ref, gate)

            # Spoof 2: missing BF16 reference logits (kl_verified=False)
            p_cand.write_text(json.dumps({**good_cand, "kl_verified": False, "mean_kl": None}))
            with self.assertRaises(ValueError):
                verify_domain_promotion_evidence(p_cand, p_ref, gate)

            # Spoof 3: KL > 0.05
            p_cand.write_text(json.dumps({**good_cand, "mean_kl": 0.0841}))
            with self.assertRaises(ValueError):
                verify_domain_promotion_evidence(p_cand, p_ref, gate)

            # Spoof 4: single-domain collapse (dropped 3 -> 1 = 2 questions!)
            p_cand.write_text(json.dumps({
                **good_cand,
                "per_domain": {"backend": {"passed": 5, "total": 6}, "applied_math_numerics": {"passed": 1, "total": 6}},
            }))
            with self.assertRaises(ValueError):
                verify_domain_promotion_evidence(p_cand, p_ref, gate)

    def test_fast_snapshot_exposes_explicit_rusage_ok(self) -> None:
        s = fast_snapshot()
        self.assertIn("rusage_ok", s)
        self.assertTrue(s["rusage_ok"])

    def test_glm4_fused_gate_up_zero_sinq_exact_algebraic_equivalence(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from exp3.sinq_apple_metal import sinkhorn_log_np

        rng = np.random.default_rng(11)
        H, I = 128, 256
        x = rng.standard_normal((2, H)).astype(np.float32)
        ln_w = rng.uniform(0.5, 1.5, size=(H,)).astype(np.float32)
        w_gu = rng.standard_normal((2 * I, H)).astype(np.float32) * 0.1
        w_d = rng.standard_normal((H, I)).astype(np.float32) * 0.1

        # Exact reference SwiGLU MLP: down(silu(gate) * up)
        h0 = x * ln_w
        gu0 = h0 @ w_gu.T
        g0, u0 = gu0[:, :I], gu0[:, I:]
        silu_g0 = g0 / (1.0 + np.exp(-g0))
        y_ref = (silu_g0 * u0) @ w_d.T

        # GLM-4 ZERO-SINQ algebraic fold (unquantized check -> must match to ~1e-5!)
        wd_sc, mc_d, mr_d = sinkhorn_log_np(w_d, order=16)
        gu_mod = w_gu.copy()
        gu_mod[I:, :] *= mc_d[:, None]
        gu_sc, mc_gu, mr_gu = sinkhorn_log_np(gu_mod, order=16)

        h1 = x * (ln_w * mc_gu)
        gu1 = (h1 @ gu_sc.T) * mr_gu[None, :]
        g1, u1 = gu1[:, :I], gu1[:, I:]
        silu_g1 = g1 / (1.0 + np.exp(-g1))
        y_fold = ((silu_g1 * u1) @ wd_sc.T) * mr_d[None, :]
        self.assertLess(float(np.max(np.abs(y_ref - y_fold))), 1e-4)

    def test_model_config_dir_exact_lookup_and_closed_world_spoof(self) -> None:
        p = DEFAULT_MODEL_CONFIG_DIR / "Qwen3-0.6B.json"
        self.assertTrue(p.exists())
        mc = load_model_config_file(p)
        self.assertEqual(mc["calibration_status"], "VERIFIED")
        self.assertEqual(mc["config"]["weight_profile"], "zsinq_q6")
        # Spoof: unknown top-level key MUST fail closed-world schema!
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps({**mc, "rogue_field": 123}))
            with self.assertRaises(ValueError):
                load_model_config_file(bad)
            # Verify exact model-dir priority resolution over registry fallback!
            fake_model = Path(td) / "Qwen3-0.6B"
            fake_model.mkdir()
            (fake_model / "config.json").write_text(json.dumps({
                "model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 1024,
                "intermediate_size": 3072, "vocab_size": 151936, "num_attention_heads": 16,
                "num_key_value_heads": 8, "head_dim": 128, "tie_word_embeddings": True,
            }))
            res = resolve_model_config(fake_model, model_config_dir=DEFAULT_MODEL_CONFIG_DIR)
            self.assertEqual(res["source_config"], str(p))
            self.assertEqual(res["calibration_status"], "VERIFIED")


if __name__ == "__main__":
    unittest.main()
