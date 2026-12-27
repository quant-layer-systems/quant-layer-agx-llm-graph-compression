"""Deterministic, SHA-256-verified Human <-> Native 1-Token Node-Graph Protocol Adapter.

Maps repeated domain phrases to Qwen3's unassigned built-in token slots (151669..151674)
with ZERO vocabulary resize and bit-exact round-trip human-text recovery.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class GraphSymbol:
    token_id: int
    tag: str
    phrase: str
    sha256: str


DEFAULT_GRAPH_TABLE: List[GraphSymbol] = [
    GraphSymbol(151669, "G0", "src/services/authentication", hashlib.sha256(b"src/services/authentication").hexdigest()),
    GraphSymbol(151670, "G1", "src/services/authorization", hashlib.sha256(b"src/services/authorization").hexdigest()),
    GraphSymbol(151671, "G2", "run check-auth.sh and record SHA-256", hashlib.sha256(b"run check-auth.sh and record SHA-256").hexdigest()),
    GraphSymbol(151672, "G3", "Never deploy on Fridays", hashlib.sha256(b"Never deploy on Fridays").hexdigest()),
    GraphSymbol(151673, "G4", "staging database port 5472", hashlib.sha256(b"staging database port 5472").hexdigest()),
    GraphSymbol(151674, "G5", "production API port 8443", hashlib.sha256(b"production API port 8443").hexdigest()),
]

SPARSE_BASE = DEFAULT_GRAPH_TABLE[0].token_id
N_NODES = len(DEFAULT_GRAPH_TABLE)


class HumanGraphAdapter:
    """Reversible sidecar adapter: Human <-> Native Token IDs (verified by SHA-256)."""

    def __init__(self, symbols: List[GraphSymbol] | None = None) -> None:
        self.symbols = list(symbols or DEFAULT_GRAPH_TABLE)
        for s in self.symbols:
            if hashlib.sha256(s.phrase.encode("utf-8")).hexdigest() != s.sha256:
                raise ValueError(f"Sidecar SHA-256 mismatch for symbol {s.tag}")
        self.id_to_sym: Dict[int, GraphSymbol] = {s.token_id: s for s in self.symbols}
        self._ordered = sorted(self.symbols, key=lambda s: -len(s.phrase))

    def human_to_tokens(self, tok, text: str) -> Tuple[List[int], Dict[str, object]]:
        """Encode human text replacing exact registered phrases with 1 native token ID each."""
        raw_ids = tok.encode(text, add_special_tokens=False)
        segs: List[Tuple[str, object]] = [("text", text)]
        hits = 0
        for sym in self._ordered:
            nxt: List[Tuple[str, object]] = []
            for kind, val in segs:
                if kind != "text":
                    nxt.append((kind, val))
                    continue
                parts = str(val).split(sym.phrase)
                hits += max(0, len(parts) - 1)
                for i, part in enumerate(parts):
                    if part:
                        nxt.append(("text", part))
                    if i + 1 < len(parts):
                        nxt.append(("id", sym.token_id))
            segs = nxt
        out_ids: List[int] = []
        for kind, val in segs:
            if kind == "id":
                out_ids.append(int(val))
            else:
                out_ids.extend(tok.encode(str(val), add_special_tokens=False))
        meta = {
            "raw_tokens": len(raw_ids),
            "graph_tokens": len(out_ids),
            "compression_x": round(len(raw_ids) / max(1, len(out_ids)), 2),
            "graph_hits": hits,
            "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        }
        return out_ids, meta

    def tokens_to_human(self, tok, ids: List[int]) -> Tuple[str, int]:
        """Expand native model output token IDs (including single-token G0..G5) back to exact human text."""
        parts: List[str] = []
        buf: List[int] = []
        expanded_nodes = 0
        for tid in ids:
            if tid in self.id_to_sym:
                if buf:
                    parts.append(tok.decode(buf))
                    buf = []
                sym = self.id_to_sym[tid]
                if hashlib.sha256(sym.phrase.encode("utf-8")).hexdigest() != sym.sha256:
                    raise ValueError(f"Tampered sidecar detected on {sym.tag}")
                parts.append(sym.phrase)
                expanded_nodes += 1
            else:
                buf.append(tid)
        if buf:
            parts.append(tok.decode(buf))
        return "".join(parts), expanded_nodes
