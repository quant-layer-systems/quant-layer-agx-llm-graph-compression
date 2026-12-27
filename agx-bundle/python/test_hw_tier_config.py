"""Standalone Unit Tests for Hardware-Tier Model Config Resolution (`config/model-config/<hw-slug>/`)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agx_config import DEFAULT_MODEL_CONFIG_DIR, detect_hardware_slug, load_model_config_file, resolve_model_config


class TestHardwareTierModelConfig(unittest.TestCase):
    def test_detect_hardware_slug_and_tier_override_priority(self) -> None:
        slug = detect_hardware_slug()
        self.assertRegex(slug, r"^[a-z0-9-]+-\d+gb$")

        base_mc = load_model_config_file(DEFAULT_MODEL_CONFIG_DIR / "Qwen3-0.6B.json")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            m_dir = td_p / "Qwen3-0.6B"
            m_dir.mkdir()
            (m_dir / "config.json").write_text(json.dumps({
                "model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 1024,
                "intermediate_size": 3072, "vocab_size": 151936, "num_attention_heads": 16,
                "num_key_value_heads": 8, "head_dim": 128, "tie_word_embeddings": True,
            }))
            mc_root = td_p / "model-config"
            (mc_root / "apple-m4-max-64gb").mkdir(parents=True)
            # Universal fallback has cache_limit=256
            (mc_root / "Qwen3-0.6B.json").write_text(json.dumps(base_mc))
            # Hardware-specific override for M4 Max 64GB sets cache_limit=2048 & compress_after=2048
            m4_mc = {
                **base_mc,
                "hardware_slug": "apple-m4-max-64gb",
                "config": {**base_mc["config"], "mlx_cache_limit_mb": 2048, "compress_after": 2048},
            }
            (mc_root / "apple-m4-max-64gb" / "Qwen3-0.6B.json").write_text(json.dumps(m4_mc))

            # Resolving for M4 Max 64GB MUST pick the hardware-tier override!
            r_m4 = resolve_model_config(m_dir, model_config_dir=mc_root, hardware_slug="apple-m4-max-64gb")
            self.assertEqual(r_m4["hardware_slug"], "apple-m4-max-64gb")
            self.assertEqual(r_m4["config"]["mlx_cache_limit_mb"], 2048)
            self.assertEqual(r_m4["config"]["compress_after"], 2048)

            # Resolving for an unseen Mac (e.g. apple-m2-air-24gb) MUST fall back cleanly to universal!
            r_m2 = resolve_model_config(m_dir, model_config_dir=mc_root, hardware_slug="apple-m2-air-24gb")
            self.assertEqual(r_m2["hardware_slug"], "apple-m2-air-24gb")
            self.assertEqual(r_m2["source_config"], str(mc_root / "Qwen3-0.6B.json"))


if __name__ == "__main__":
    unittest.main()
