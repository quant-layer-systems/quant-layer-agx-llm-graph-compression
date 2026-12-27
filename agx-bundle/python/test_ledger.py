"""Standalone Unit & Spoof Tests for Cumulative Effectiveness Ledger (`agx_ledger.py`)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agx_ledger import ingest_domain_report, query_domain_winners, query_overall_leaderboard


class TestEffectivenessLedger(unittest.TestCase):
    def test_ingest_ranks_strict_pass_winners_and_rejects_high_kl_spoof(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "effectiveness.sqlite"
            r1 = Path(td) / "m1.json"
            r2 = Path(td) / "m2.json"
            r3 = Path(td) / "m3_spoof_fail.json"
            base = {
                "schema": "skalper-domain-eval-report/v1",
                "tier": "full100",
                "kv_mode": "adaptive_k8v4",
                "disk_mb": 7638.7,
                "am_peak_mb": 8206.4,
                "mlx_peak_mb": 7900.0,
                "median_ttft_ms": 491.7,
                "total_questions": 12,
                "kl_verified": True,
                "top1_match": 0.98,
                "unload_delta_mb": 0.0,
            }
            r1.write_text(json.dumps({
                **base,
                "model_dir": "models/Qwen3-0.6B",
                "profile": "zsinq_q6",
                "median_tok_s": 198.6,
                "total_passed": 8,
                "accuracy": 0.6667,
                "mean_kl": 0.0375,
                "per_domain": {
                    "security_engineering": {"passed": 5, "total": 6, "accuracy": 0.8333},
                    "backend": {"passed": 3, "total": 6, "accuracy": 0.5},
                },
            }))
            r2.write_text(json.dumps({
                **base,
                "model_dir": "models/glm-GLM-Z1-9B-0414-heretic",
                "profile": "apple_q6",
                "median_tok_s": 20.9,
                "total_passed": 10,
                "accuracy": 0.8333,
                "mean_kl": 0.0071,
                "per_domain": {
                    "security_engineering": {"passed": 4, "total": 6, "accuracy": 0.6667},
                    "backend": {"passed": 6, "total": 6, "accuracy": 1.0},
                },
            }))
            # Spoof FAIL run (KL > 0.05) MUST be excluded from strict leaderboard & winners!
            r3.write_text(json.dumps({
                **base,
                "model_dir": "models/BadQuant",
                "profile": "apple_q5",
                "median_tok_s": 250.0,
                "total_passed": 12,
                "accuracy": 1.0,
                "mean_kl": 0.091,
                "per_domain": {
                    "security_engineering": {"passed": 6, "total": 6, "accuracy": 1.0},
                    "backend": {"passed": 6, "total": 6, "accuracy": 1.0},
                },
            }))
            ingest_domain_report(r1, db)
            ingest_domain_report(r2, db)
            ingest_domain_report(r3, db)

            lb = query_overall_leaderboard(db, strict_only=True)
            self.assertEqual(len(lb), 2)
            self.assertEqual(lb[0]["model_name"], "glm-GLM-Z1-9B-0414-heretic")
            win = query_domain_winners(db, strict_only=True, compressed_only=True)
            self.assertEqual(win["security_engineering"]["model_name"], "Qwen3-0.6B")
            self.assertEqual(win["backend"]["model_name"], "glm-GLM-Z1-9B-0414-heretic")


if __name__ == "__main__":
    unittest.main()
