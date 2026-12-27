"""Zero-Training Adaptive Motif Miner for Any Editor/Agent Prompt Stream.

Discovers repeated high-savings phrases (long file paths, schemas, repeated policy rules,
tool headers) with collision-free tag allocation and strict net-savings breakeven.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from graph_adapter.types import AdaptiveSymbol

# Candidate structural spans: unix/repo paths, backticked identifiers, or repeated prose rules (no '/' overlap).
_CANDIDATE_RE = re.compile(
    r"(?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){2,})|"
    r"(?:`[^`\n]{20,120}`)|"
    r"(?:[A-Z][A-Za-z0-9_,()'\" -]{22,110}\.)"
)


def _extract_text(messages: Sequence[Dict[str, object]]) -> str:
    parts: List[str] = []
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, list):
            c = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict))
        parts.append(str(c))
    return "\n".join(parts)


def mine_repeated_motifs(
    messages: Sequence[Dict[str, object]],
    min_phrase_chars: int = 24,
    min_occurrences: int = 3,
    max_symbols: int = 16,
    min_net_savings_chars: int = 48,
    collision_corpus_messages: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[AdaptiveSymbol, ...]:
    """Mine non-overlapping repeated motifs whose net compression beats header overhead.

    Collision checking ALWAYS scans `collision_corpus_messages` (the full message list including
    system messages) so allocated `[[Gk]]` tags can never collide with any literal prompt marker.
    """
    corpus = _extract_text(messages)
    full_corpus = _extract_text(collision_corpus_messages) if collision_corpus_messages is not None else corpus
    if len(corpus) < 256:
        return ()

    counts: Counter[str] = Counter()
    for match in _CANDIDATE_RE.finditer(corpus):
        phrase = match.group(0).strip()
        if "/" in phrase:
            phrase = phrase.rstrip(".,;:)")
        if len(phrase) >= min_phrase_chars and "\n" not in phrase:
            counts[phrase] += 1

    # Rank by estimated net savings: occurrences * (len(phrase) - tag_len) - header_entry_cost
    ranked: List[Tuple[int, str]] = []
    for phrase, cnt in counts.items():
        if cnt < min_occurrences:
            continue
        est_saving = cnt * (len(phrase) - 6) - (len(phrase) + 12)  # tag_len = len("[[G0]]") = 6
        if est_saving > 24:
            ranked.append((est_saving, phrase))
    ranked.sort(key=lambda item: (-item[0], -len(item[1])))

    # Select non-overlapping phrases & allocate collision-free tags (never colliding with user text!)
    selected: List[str] = []
    total_saving = 0
    for saving, phrase in ranked:
        if len(selected) >= max_symbols:
            break
        if any((phrase in prev) or (prev in phrase) for prev in selected):
            continue
        selected.append(phrase)
        total_saving += saving

    # Subtract dictionary header preamble cost (~120 chars); bypass cleanly unless strictly profitable!
    if total_saving - 120 < min_net_savings_chars or not selected:
        return ()

    symbols: List[AdaptiveSymbol] = []
    tag_idx = 0
    for phrase in selected:
        while True:
            tag = f"[[G{tag_idx}]]"
            tag_idx += 1
            if tag not in full_corpus:
                break
        symbols.append(AdaptiveSymbol.build(tag=tag, phrase=phrase))
    return tuple(symbols)
