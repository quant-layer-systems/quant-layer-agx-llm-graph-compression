"""Standalone Unit & Adversarial Spoof Tests for Universal Editor-Agnostic AGX Adaptive Graph Adapter."""
from __future__ import annotations

import unittest

from graph_adapter import AdaptiveGraphAdapter, AdaptiveSymbol, GraphSessionTable, StreamingGraphDecoder


class TestAdaptiveGraphAdapter(unittest.TestCase):
    def test_short_prompt_auto_bypasses_with_zero_drift(self) -> None:
        ad = AdaptiveGraphAdapter()
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello"}]
        enc, table, rep = ad.encode_messages(msgs, mode="auto")
        self.assertEqual(table.mode, "bypass")
        self.assertEqual(rep.compression_x, 1.0)
        self.assertEqual(enc, msgs)

    def test_repetitive_codebase_prompt_compresses_and_roundtrips_bit_exact(self) -> None:
        ad = AdaptiveGraphAdapter()
        path_a = "agx-bundle/python/graph_adapter/streaming-codec-adapter.py"
        path_b = "agx-bundle/python/agx_bf16_oracle.py"
        rule = "Always verify KL divergence against untouched BF16 logits."
        body = "\n".join(
            f"Check {path_a} against {path_b}. Rule: {rule}" for _ in range(10)
        )
        msgs = [
            {"role": "system", "content": f"Repo focus: {path_a} and {path_b}. {rule}"},
            {"role": "user", "content": body},
        ]
        enc, table, rep = ad.encode_messages(msgs, mode="auto")
        self.assertEqual(table.mode, "adaptive_symbol")
        self.assertGreater(rep.compression_x, 1.5)
        self.assertGreaterEqual(rep.symbol_count, 3)

        # User message contains the prepended legend + compressed body; strip legend header & verify bit-exact recovery!
        self.assertEqual(enc[0], msgs[0])  # System message MUST stay 100% untainted (role integrity!)
        enc_user_body = str(enc[1]["content"]).split("\n\n", 1)[1]
        recovered, n_exp = ad.decode_text(enc_user_body, table)
        self.assertEqual(recovered, body)
        self.assertGreaterEqual(n_exp, 30)

    def test_streaming_decoder_handles_char_split_tags_and_literal_spoof(self) -> None:
        sym = AdaptiveSymbol.build("[[G0]]", "src/services/authentication/jwt_verifier.ts")
        table = GraphSessionTable(mode="adaptive_symbol", symbols=(sym,))
        dec = StreamingGraphDecoder(table)

        # Adversarial SSE spoof: split [[G0]] across 6 separate 1-char chunks + literal non-tag [[not_a_tag!
        wire = "Inspect [[G0]] and ignore [[not_a_tag and [[G99]] plus [[G0]]!"
        out_chunks = [dec.feed(ch) for ch in wire]
        out_chunks.append(dec.flush())
        got = "".join(out_chunks)
        expected = (
            "Inspect src/services/authentication/jwt_verifier.ts "
            "and ignore [[not_a_tag and [[G99]] plus src/services/authentication/jwt_verifier.ts!"
        )
        self.assertEqual(got, expected)
        self.assertEqual(dec.expanded_count, 2)

    def test_adversarial_tag_collision_and_sha256_tamper_spoofs(self) -> None:
        # Spoof 1: user prompt already contains literal "[[G0]]" -> miner MUST allocate non-colliding tag!
        ad = AdaptiveGraphAdapter()
        long_path = "services/billing/reconciliation/daily_settlement_ledger.rs"
        body = "Literal marker [[G0]] stays untouched. " + (" ".join([long_path] * 12))
        enc, table, _ = ad.encode_messages([{"role": "user", "content": body}], mode="auto")
        self.assertEqual(table.mode, "adaptive_symbol")
        self.assertNotIn("[[G0]]", table.by_tag())
        # Decode user message (index 0 — legend stays inside user message, NEVER elevated to system!)
        enc_user_body = str(enc[0]["content"]).split("\n\n", 1)[1]
        recovered, _ = ad.decode_text(enc_user_body, table)
        self.assertEqual(recovered, body)

        # Spoof 1b: system prompt containing literal "[[G0]]" MUST also prevent collision!
        enc_s, table_s, _ = ad.encode_messages(
            [{"role": "system", "content": "Reserved literal [[G0]] in system."}, {"role": "user", "content": " ".join([long_path] * 12)}],
            mode="auto",
        )
        self.assertEqual(table_s.mode, "adaptive_symbol")
        self.assertNotIn("[[G0]]", table_s.by_tag())
        self.assertEqual(enc_s[0]["content"], "Reserved literal [[G0]] in system.")

        # Spoof 1c: token-level non-regression gate MUST auto-bypass if encoded tokens >= raw tokens!
        _, table_tok, rep_tok = ad.encode_messages(
            [{"role": "user", "content": " ".join([long_path] * 12)}],
            mode="auto",
            token_counter=lambda ms: 999 if "[[G" in str(ms) else 100,
        )
        self.assertEqual(table_tok.mode, "bypass")
        self.assertEqual(rep_tok.token_compression_x, 1.0)

        # Spoof 2: tampered SHA-256 digest MUST fail closed!
        bad_sym = AdaptiveSymbol(tag="[[G0]]", phrase="clean/path", sha256="0" * 64)
        bad_table = GraphSessionTable(mode="adaptive_symbol", symbols=(bad_sym,))
        with self.assertRaises(ValueError):
            StreamingGraphDecoder(bad_table)

    def test_large_editor_system_prompt_prefix_is_preserved_for_l1_cache(self) -> None:
        ad = AdaptiveGraphAdapter()
        big_sys = "Static OpenCode system prompt header. " + ("Tool specification block. " * 220)
        p1 = "services/payments/settlement/reconciliation_worker.rs"
        p2 = "libs/crypto/signatures/ed25519_batch_verifier.rs"
        user_msg = "\n".join([
            f"1. Latency spike inside {p1} calling {p2}.",
            f"2. Timeout retry bug in {p1} after malformed payload from {p2}.",
            f"3. Memory pressure in {p1} during batch verification in {p2}.",
            f"4. Dead-letter flush failed for {p1} because {p2} returned InvalidDigest.",
        ])
        enc, table, rep = ad.encode_messages(
            [{"role": "system", "content": big_sys}, {"role": "user", "content": user_msg}],
            mode="auto",
        )
        self.assertEqual(table.mode, "adaptive_symbol")
        self.assertGreaterEqual(rep.symbol_count, 2)
        # Critical L1_ram & role-integrity invariant: system prompt MUST stay 100% byte-identical!
        self.assertEqual(str(enc[0]["content"]), big_sys)
        enc_user_body = str(enc[1]["content"]).split("\n\n", 1)[1]
        recovered, n_exp = ad.decode_text(enc_user_body, table)
        self.assertEqual(recovered, user_msg)
        self.assertEqual(n_exp, 8)


if __name__ == "__main__":
    unittest.main()
