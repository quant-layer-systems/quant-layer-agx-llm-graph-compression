"""Standalone Unit & Adversarial Spoof Tests for Public `agx_graph_server.py` (Zero Quorum Dependencies)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agx_graph_server import ThinkStreamSplitter, discover_agx_bundles, is_loopback_host


class TestPublicAGXGraphServer(unittest.TestCase):
    def test_loopback_host_guard_blocks_dns_rebinding_spoofs(self) -> None:
        self.assertTrue(is_loopback_host("127.0.0.1:11435"))
        self.assertTrue(is_loopback_host("localhost:11435"))
        self.assertTrue(is_loopback_host("[::1]:11435"))
        self.assertFalse(is_loopback_host("attacker.evil.com:11435"))
        self.assertFalse(is_loopback_host("10.0.0.5:11435"))
        self.assertFalse(is_loopback_host(""))

    def test_think_stream_splitter_handles_char_split_tags_cleanly(self) -> None:
        sp = ThinkStreamSplitter()
        wire = "<think>Plan step 1 & step 2.</think>Final answer: Release + Acquire."
        reasoning, content = [], []
        for ch in wire:
            for kind, txt in sp.feed(ch):
                (reasoning if kind == "reasoning" else content).append(txt)
        for kind, txt in sp.flush():
            (reasoning if kind == "reasoning" else content).append(txt)
        self.assertEqual("".join(reasoning), "Plan step 1 & step 2.")
        self.assertEqual("".join(content), "Final answer: Release + Acquire.")
        self.assertNotIn("<think>", "".join(content))
        self.assertNotIn("</think>", "".join(content))

    def test_discover_agx_bundles_filters_missing_or_corrupt_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            src = p / "src_model"
            src.mkdir()
            good = p / "packed" / "glm-z1-9b-apple-q6"
            good.mkdir(parents=True)
            (good / "manifest.json").write_text(json.dumps({"source_model": str(src)}))
            bad = p / "packed" / "broken-bundle"
            bad.mkdir(parents=True)
            (bad / "manifest.json").write_text("{corrupt")
            found = discover_agx_bundles(p / "packed")
            self.assertEqual(list(found.keys()), ["glm-z1-9b-apple-q6"])


if __name__ == "__main__":
    unittest.main()
