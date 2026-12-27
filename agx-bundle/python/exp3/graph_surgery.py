"""Self-Contained Switchable Two-Way Native Graph Overlay Runtime (`0.0000` Drift When Off)."""
from __future__ import annotations

from typing import Dict, List

import mlx.core as mx

from exp3.protocol import N_NODES, SPARSE_BASE

LORA_LAYERS = 4
LORA_RANK = 8
LORA_ALPHA = 16.0


def _causal_mask(seq_len: int, dtype: mx.Dtype) -> mx.array | None:
    if seq_len <= 1:
        return None
    pos = mx.arange(seq_len)
    return mx.where(pos[None, :] <= pos[:, None], mx.array(0.0, dtype=dtype), mx.array(-1e9, dtype=dtype))[None, None, :, :]


def _clamp_rows(w: mx.array, max_norm: float) -> mx.array:
    n = mx.sqrt(mx.sum(w * w, axis=-1, keepdims=True) + 1e-12)
    return w * mx.minimum(mx.array(1.0, dtype=w.dtype), mx.array(max_norm, dtype=w.dtype) / n)


def _forward_q6_surgered(
    model,
    params: Dict[str, mx.array],
    ids: mx.array,
    graph_mode: bool = True,
) -> mx.array:
    """Switchable forward pass on frozen packed `.agx` weights (`0.0000` drift when `graph_mode=False`)."""
    inner = model.model
    emb = inner.embed_tokens
    if not graph_mode:
        h = emb(ids)
        mask = _causal_mask(int(h.shape[1]), h.dtype)
        for layer in inner.layers:
            h = layer(h, mask=mask, cache=None)
        return emb.as_linear(inner.norm(h))

    is_spare = (ids >= SPARSE_BASE) & (ids < SPARSE_BASE + N_NODES)
    safe_ids = mx.where(is_spare, mx.zeros_like(ids), ids)
    h_base = emb(safe_ids)
    dt = h_base.dtype
    spare_idx = mx.clip(ids - SPARSE_BASE, 0, N_NODES - 1)
    h_spare = params["in_spare"].astype(dt)[spare_idx]
    h = mx.where(is_spare[..., None], h_spare, h_base)

    mask = _causal_mask(int(h.shape[1]), dt)
    n_layers = len(inner.layers)
    start_l = n_layers - LORA_LAYERS
    scale = LORA_ALPHA / LORA_RANK

    for idx, layer in enumerate(inner.layers):
        h_out = layer(h, mask=mask, cache=None)
        if idx >= start_l:
            a = params[f"lora_a_{idx}"].astype(dt)
            b = params[f"lora_b_{idx}"].astype(dt)
            h_out = h_out + scale * ((h @ a) @ b)
        h = h_out

    h = inner.norm(h)
    base_logits = emb.as_linear(h)
    spare_logits = h @ params["out_spare"].astype(dt).T
    return mx.concatenate(
        [base_logits[..., :SPARSE_BASE], spare_logits, base_logits[..., SPARSE_BASE + N_NODES :]],
        axis=-1,
    )


def _greedy_q6_surgered(
    model,
    params: Dict[str, mx.array],
    prompt_ids: List[int],
    max_toks: int = 24,
    graph_mode: bool = True,
) -> List[int]:
    ids = list(prompt_ids)
    out: List[int] = []
    for _ in range(max_toks):
        lg = _forward_q6_surgered(model, params, mx.array([ids]), graph_mode=graph_mode)[0, -1]
        mx.eval(lg)
        nxt = int(mx.argmax(lg).item())
        if nxt in (151645, 151643):
            break
        out.append(nxt)
        ids.append(nxt)
    return out
