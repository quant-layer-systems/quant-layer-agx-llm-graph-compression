"""Standalone Release-Hardening & Spoof Unit Tests (H-02 pack status binding & H-03 finite/winner promotion binding)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agx_calibrate import verify_domain_promotion_evidence


class TestReleaseHardening(unittest.TestCase):
    def _write_pair(self, td: Path, cand_over=None, bf16_over=None):
        base = {
            "schema": "skalper-domain-eval-report/v1",
            "model_dir": "models/Qwen3-0.6B",
            "tier": "full100",
            "profile": "zsinq_q6",
            "kv_mode": "adaptive_edge",
            "kl_verified": True,
            "mean_kl": 0.0375,
            "unload_delta_mb": 0.0,
            "total_passed": 34,
            "total_questions": 102,
            "per_domain": {"backend": {"passed": 4, "total": 6}},
        }
        bf16_d = {**base, "profile": "bf16_native", "kv_mode": "none", "mean_kl": 0.0, **(bf16_over or {})}
        cand_d = {**base, **(cand_over or {})}
        cp = td / "cand.json"
        bp = td / "bf16.json"
        cp.write_text(json.dumps(cand_d))
        bp.write_text(json.dumps(bf16_d))
        return cp, bp

    def test_promotion_verifier_rejects_nan_and_mismatched_winner_identity_spoofs(self) -> None:
        gate = {"max_kl": 0.05, "max_unload_delta_mb": 0.05}
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Valid exact match passes
            cp, bp = self._write_pair(td_p)
            got = verify_domain_promotion_evidence(
                cp, bp, gate,
                expected_model_name="Qwen3-0.6B",
                expected_profile="zsinq_q6",
                expected_kv_mode="adaptive_edge",
            )
            self.assertEqual(got["profile"], "zsinq_q6")

            # Spoof 1: NaN mean_kl MUST be refused (NaN > 0.05 is False without math.isfinite!)
            cp_nan, bp_ok = self._write_pair(td_p, cand_over={"mean_kl": float("nan")})
            with self.assertRaises(ValueError):
                verify_domain_promotion_evidence(cp_nan, bp_ok, gate)

            # Spoof 2: Wrong profile/kv_mode receipt bound to a different calibration winner MUST be refused!
            cp_kv, bp_ok = self._write_pair(td_p, cand_over={"kv_mode": "adaptive_edge"})
            with self.assertRaises(ValueError):
                verify_domain_promotion_evidence(
                    cp_kv, bp_ok, gate,
                    expected_model_name="Qwen3-0.6B",
                    expected_profile="zsinq_q6",
                    expected_kv_mode="adaptive_k8v4",
                )

            # Spoof 3: Non-BF16 baseline report disguised as BF16 MUST be refused!
            cp_ok, bp_fake = self._write_pair(td_p, bf16_over={"profile": "zsinq_q5"})
            with self.assertRaises(ValueError):
                verify_domain_promotion_evidence(
                    cp_ok, bp_fake, gate,
                    expected_model_name="Qwen3-0.6B",
                    expected_profile="zsinq_q6",
                    expected_kv_mode="adaptive_edge",
                )


if __name__ == "__main__":
    unittest.main()
