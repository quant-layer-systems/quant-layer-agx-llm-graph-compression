"""Typed contracts for the Universal Editor-Agnostic AGX Adaptive Graph Adapter."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

GraphMode = Literal["auto", "surgical_native", "adaptive_symbol", "bypass"]


@dataclass(frozen=True)
class AdaptiveSymbol:
    """Single SHA-256-verified reversible graph symbol."""

    tag: str
    phrase: str
    sha256: str
    token_id: Optional[int] = None

    @staticmethod
    def build(tag: str, phrase: str, token_id: Optional[int] = None) -> "AdaptiveSymbol":
        digest = hashlib.sha256(phrase.encode("utf-8")).hexdigest()
        return AdaptiveSymbol(tag=tag, phrase=phrase, sha256=digest, token_id=token_id)

    def verify(self) -> None:
        got = hashlib.sha256(self.phrase.encode("utf-8")).hexdigest()
        if got != self.sha256:
            raise ValueError(f"GraphSymbol SHA-256 mismatch for {self.tag!r}")


@dataclass(frozen=True)
class GraphSessionTable:
    """Immutable per-request symbol table bound by SHA-256."""

    mode: Literal["surgical_native", "adaptive_symbol", "bypass"]
    symbols: Tuple[AdaptiveSymbol, ...]

    def verify_all(self) -> None:
        for sym in self.symbols:
            sym.verify()

    def by_tag(self) -> Dict[str, AdaptiveSymbol]:
        return {s.tag: s for s in self.symbols}


@dataclass(frozen=True)
class EncodeReport:
    """Measured inbound compression telemetry for headers & logs (explicitly separating chars vs tokens!)."""

    mode: Literal["surgical_native", "adaptive_symbol", "bypass"]
    raw_chars: int
    encoded_chars: int
    compression_x: float
    symbol_count: int
    replacements: int
    raw_tokens: Optional[int] = None
    encoded_tokens: Optional[int] = None
    token_compression_x: Optional[float] = None
