"""Attention-Guided Far-Prefix KV Pruning for Apple Silicon FWHT KV Caches (arXiv:2610.31479 & arXiv:2611.29092).

Preserves three invariant regions in exact temporal order while keeping logical RoPE `offset` untouched:
  1. Exact BF16 attention sinks (`k_sink`, `v_sink`, e.g. first 4 tokens) — never pruned.
  2. Top-K highest-importance far-prefix quantized FWHT rows (`[0 : body_len - local_window]`) gathered
     directly from already-quantized `(w_u32, scales, biases)` slabs with ZERO re-quantization overhead.
  3. Exact untouched recent local window (`[body_len - local_window : body_len]`, e.g. last 512–1024 tokens).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import mlx.core as mx

from prefix_kv import FastFWHTAdaptiveKVCache


def _score_far_prefix_layer(
    c: FastFWHTAdaptiveKVCache,
    far_len: int,
    local_len: int,
    probe_q: Optional[mx.array] = None,
) -> mx.array:
    """Compute per-token importance score `(far_len,)` in orthogonal FWHT space (no inverse rotation needed!)."""
    assert c.keys is not None
    far_k_q = tuple(x[..., :far_len, :] for x in c.keys)
    k_far = mx.dequantize(*far_k_q, group_size=c.group_size, bits=c.k_bits).astype(mx.float32)  # (B, H, far_len, D)
    D = int(k_far.shape[-1])
    inv_sqrt_d = 1.0 / math.sqrt(max(1, D))

    if probe_q is not None:
        # Exact SnapKV / ExpectedAttention scoring against query window (B, H_q, Q, D) in FWHT space
        q_f = probe_q.astype(mx.float32)
        n_kv = int(k_far.shape[1])
        n_q = int(q_f.shape[1])
        if n_q > n_kv and n_q % n_kv == 0:
            q_f = mx.mean(mx.reshape(q_f, (q_f.shape[0], n_kv, n_q // n_kv, q_f.shape[2], D)), axis=2)
        # (B, H, Q, far_len) -> max over probe queries, mean over batch & KV heads
        sim = (q_f @ k_far.swapaxes(-1, -2)) * inv_sqrt_d
        return mx.mean(mx.max(sim, axis=-2), axis=(0, 1))

    # Calibration-free hybrid score: key-energy + alignment with recent local window keys (orthogonal FWHT inner product!)
    loc_start = max(far_len, c.body_len - min(local_len, 128))
    loc_k_q = tuple(x[..., loc_start : c.body_len, :] for x in c.keys)
    k_loc = mx.dequantize(*loc_k_q, group_size=c.group_size, bits=c.k_bits).astype(mx.float32)  # (B, H, L_loc, D)
    # Use mean + max affinity against local window keys + key L2 norm (captures heavy-hitter entity/anchor keys!)
    sim = (k_loc @ k_far.swapaxes(-1, -2)) * inv_sqrt_d
    align_score = mx.mean(mx.max(sim, axis=-2), axis=(0, 1))
    norm_score = mx.mean(mx.sqrt(mx.sum(k_far * k_far, axis=-1) + 1e-8), axis=(0, 1)) * inv_sqrt_d
    return align_score + 0.5 * norm_score


def prune_fwht_kv_cache(
    cache_list: Sequence[FastFWHTAdaptiveKVCache],
    keep_far_tokens: int = 2048,
    local_window: int = 512,
    min_prune_trigger: int = 4096,
    layer_probe_queries: Optional[Sequence[Optional[mx.array]]] = None,
) -> Dict[str, object]:
    """Prune far-prefix quantized KV rows in-place while preserving exact sinks, local window, and RoPE offset."""
    if not cache_list:
        return {"pruned": False, "before_body": 0, "after_body": 0, "ratio_x": 1.0}

    sample = cache_list[0]
    before_body = int(sample.body_len)
    target_body = max(64, int(keep_far_tokens)) + max(64, int(local_window))
    if before_body <= max(int(min_prune_trigger), target_body):
        return {"pruned": False, "before_body": before_body, "after_body": before_body, "ratio_x": 1.0}

    keep_far = max(64, int(keep_far_tokens))
    loc_w = max(64, int(local_window))
    far_len = before_body - loc_w
    if far_len <= keep_far:
        return {"pruned": False, "before_body": before_body, "after_body": before_body, "ratio_x": 1.0}

    for idx, c in enumerate(cache_list):
        if c.keys is None or c.values is None or c.body_len <= target_body:
            continue
        c_far = c.body_len - loc_w
        if c_far <= keep_far:
            continue
        pq = layer_probe_queries[idx] if (layer_probe_queries and idx < len(layer_probe_queries)) else None
        scores = _score_far_prefix_layer(c, c_far, loc_w, probe_q=pq)
        # Select top-keep_far indices & sort ascending to strictly preserve causal temporal order!
        top_raw = mx.argpartition(-scores, keep_far - 1)[:keep_far]
        top_idx = mx.sort(top_raw).astype(mx.int32)
        loc_start = c.body_len - loc_w

        def _compact_tuple(qt):
            out_t = []
            for x in qt:
                far_sel = mx.take(x[..., :c_far, :], top_idx, axis=-2)
                loc_sl = x[..., loc_start : c.body_len, :]
                out_t.append(mx.concatenate([far_sel, loc_sl], axis=-2))
            return tuple(out_t)

        c.keys = _compact_tuple(c.keys)
        c.values = _compact_tuple(c.values)
        c.body_len = keep_far + loc_w
        # CRITICAL: `c.offset` stays untouched so RoPE positions for future tokens remain exact!

    eval_arrs: List[mx.array] = []
    for c in cache_list:
        if c.keys is not None and c.values is not None:
            eval_arrs.extend(c.keys)
            eval_arrs.extend(c.values)
    if eval_arrs:
        mx.eval(*eval_arrs)

    after_body = int(cache_list[0].body_len)
    return {
        "pruned": True,
        "before_body": before_body,
        "after_body": after_body,
        "ratio_x": round(before_body / max(1, after_body), 2),
    }
