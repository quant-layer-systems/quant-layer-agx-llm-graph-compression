"""Dedicated Graph Server, Codec Role-Integrity & Closed-World Config Hardening Tests."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agx_config
import agx_graph_server as gs
import agx_graph_server_http as gs_http
from graph_adapter import AdaptiveGraphAdapter, StreamingGraphDecoder


class TestGraphAndConfigHardening(unittest.TestCase):
    def test_om24_server_split_preserves_public_exports_and_line_limits(self) -> None:
        self.assertIs(gs.ThinkStreamSplitter, gs_http.ThinkStreamSplitter)
        self.assertIs(gs.is_loopback_host, gs_http.is_loopback_host)
        self.assertIs(gs.discover_agx_bundles, gs_http.discover_agx_bundles)
        self.assertIs(gs.make_handler, gs_http.make_handler)
        self.assertIs(gs.route_stream_piece, gs_http.route_stream_piece)
        self.assertIs(gs.flush_stream_channels, gs_http.flush_stream_channels)
        self.assertLessEqual(len(Path(gs.__file__).read_text().splitlines()), 400)
        self.assertLessEqual(len(Path(gs_http.__file__).read_text().splitlines()), 350)

    def test_structured_system_content_is_preserved_verbatim_and_production_channel_router_isolates_reasoning(self) -> None:
        ad = AdaptiveGraphAdapter()
        phrase = "agx-bundle/python/agx_graph_server_http.py"
        structured_sys = [{"type": "text", "text": "Literal [[G0]] reserved in structured system prompt."}]
        msgs = [
            {"role": "system", "content": structured_sys},
            {"role": "user", "content": " ".join([phrase] * 12)},
        ]
        enc, table, rep = ad.encode_messages(msgs, mode="auto")
        self.assertEqual(table.mode, "adaptive_symbol")
        # Structured system message MUST stay 100% untouched (never flattened into a string!)
        self.assertIsInstance(enc[0]["content"], list)
        self.assertEqual(enc[0]["content"], structured_sys)
        self.assertNotIn("[[G0]]", table.by_tag())
        tag = table.symbols[0].tag

        # Exercise the REAL production channel router imported by agx_graph_server.py!
        splitter = gs.ThinkStreamSplitter(start_in_think=False)
        dec = StreamingGraphDecoder(table)
        stream = f"<think>Internal note referencing literal {tag}</think>Edit {tag} now."
        reasoning_out: list[str] = []
        answer_out: list[str] = []
        for ch in stream:
            for kind, piece in gs.route_stream_piece(ch, splitter, dec):
                (reasoning_out if kind == "reasoning" else answer_out).append(piece)
        for kind, piece in gs.flush_stream_channels(splitter, dec):
            (reasoning_out if kind == "reasoning" else answer_out).append(piece)

        self.assertEqual("".join(reasoning_out), f"Internal note referencing literal {tag}")
        self.assertEqual("".join(answer_out), f"Edit {phrase} now.")
        self.assertGreater(rep.compression_x, 1.5)

    def test_closed_world_model_config_rejects_unknown_nested_keys_and_validates_all_committed_configs(self) -> None:
        cfg_root = Path(__file__).resolve().parents[2] / "config" / "model-config"
        configs = sorted(cfg_root.rglob("*.json"))
        self.assertGreaterEqual(len(configs), 5)
        for p in configs:
            loaded = agx_config.load_model_config_file(p)
            self.assertEqual(loaded["schema"], "agx-model-config/v1")

        # Spoof: unknown nested keys in model_spec, strict_gate, or verified_on MUST fail closed!
        base = json.loads(configs[0].read_text())
        for section in ("model_spec", "strict_gate", "verified_on"):
            with tempfile.TemporaryDirectory() as td:
                bad = json.loads(json.dumps(base))
                bad[section]["injected_unknown_key"] = 1
                bad_p = Path(td) / f"bad_{section}.json"
                bad_p.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    agx_config.load_model_config_file(bad_p)


if __name__ == "__main__":
    unittest.main()
