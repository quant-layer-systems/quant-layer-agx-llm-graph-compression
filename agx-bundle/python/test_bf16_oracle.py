"""Unit & Parity Test proving Layer-Streaming BF16 Oracle matches Full BF16 to KL < 1e-4."""
from __future__ import annotations

import gc
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load as mlx_load

from agx_bf16_oracle import compute_exact_bf16_oracle
from agx_domain_eval import _kl_top1, load_domain_suite
from agx_tokenizer import FastAGXTokenizer


class TestBF16Oracle(unittest.TestCase):
    def test_streaming_bf16_oracle_matches_full_bf16_exact(self) -> None:
        root = Path(__file__).resolve().parents[2]
        m = root / "models" / "deepseek-DeepSeek-R1-Distill-Qwen-1.5B-abliterated"
        self.assertTrue(m.exists(), f"Missing {m}")
        tok = FastAGXTokenizer(m)
        qs = load_domain_suite(tier="full100")[:2]
        seqs = [tok.format_chat_ids(q["prompt"]) for q in qs]
        prose = [tok.encode("Apple Silicon unifies CPU and GPU memory cleanly.", add_special_tokens=False)]

        # 1. Exact full in-RAM BF16 forward pass
        full_m, _ = mlx_load(str(m))
        ref_rows = []
        for s in seqs:
            lg = full_m(mx.array([s]))[0, -1].astype(mx.float32); mx.eval(lg)
            ref_rows.append(np.array(lg, dtype=np.float32))
            del lg
        ref_lg = np.stack(ref_rows, axis=0)
        del full_m; gc.collect(); mx.clear_cache()

        # 2. Layer-streamed BF16 oracle (1 layer at a time!)
        got_lg, nll, stats = compute_exact_bf16_oracle(m, seqs, prose)
        kl, top1 = _kl_top1(ref_lg, got_lg)
        self.assertLess(kl, 1e-4)
        self.assertEqual(top1, 1.0)
        self.assertGreater(nll, 0.0)
        self.assertLess(stats["mlx_peak_mb"], 1500.0)


if __name__ == "__main__":
    unittest.main()
