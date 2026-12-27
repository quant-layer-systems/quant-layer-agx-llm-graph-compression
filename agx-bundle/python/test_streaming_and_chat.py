"""Standalone Unit & Spoof Tests for MLX Sampling, Repetition Penalty, and Multi-Role Chat Formatting."""
from __future__ import annotations

import unittest

import mlx.core as mx

from agx_decode import _sample_next_token


class TestStreamingAndSampling(unittest.TestCase):
    def test_sample_next_token_greedy_and_top_p_and_repetition_penalty_spoof(self) -> None:
        # Token 7 is slightly above token 3; applying repetition_penalty to token 7 MUST flip winner to token 3!
        raw = mx.zeros((256,), dtype=mx.float32)
        raw[7] = 5.0
        raw[3] = 4.5
        mx.eval(raw)

        t_greedy = _sample_next_token(raw, [], temperature=0.0, repetition_penalty=1.0)
        mx.eval(t_greedy)
        self.assertEqual(int(t_greedy.item()), 7)

        t_pen = _sample_next_token(raw, [7], temperature=0.0, repetition_penalty=1.5)
        mx.eval(t_pen)
        self.assertEqual(int(t_pen.item()), 3)

        # Nucleus sampling (temperature > 0, top_p < 1.0) must execute cleanly on Apple MLX and stay in bounds!
        t_samp = _sample_next_token(raw, [7], temperature=0.6, top_p=0.95, repetition_penalty=1.12)
        mx.eval(t_samp)
        self.assertEqual(t_samp.shape, (1,))
        self.assertGreaterEqual(int(t_samp.item()), 0)
        self.assertLess(int(t_samp.item()), 256)


if __name__ == "__main__":
    unittest.main()
