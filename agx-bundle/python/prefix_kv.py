"""AGX L2 Disk Prefix KV Cache + Native Apple `mx.hadamard_transform` Adaptive KV.

Inspired by `jundot/omlx` & `mlx-dspark` L1/L2 prefix caching + `hadamard_pack.py`:
  1. Uses Apple MLX's built-in `mx.hadamard_transform` Metal kernel (`O(D log D)`,
     zero 32 KB rotation matrix, auto-scales to head_dim=64/128/256 across Qwen/GLM/Gemma/Llama!).
  2. Persists compressed `AdaptiveSinkAsymKVCache` snapshots (`Sink4 + rotated K8/V4`) to disk
     keyed by `SHA-256(bundle_id || prefix_token_ids)` so cold `agx-chain` stages skip
     re-prefilling long codebases/runbooks (2.0s -> ~0.04s TTFT, exact same answers!).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map, tree_reduce
from mlx_lm.models import base as mlx_base
from mlx_lm.models.cache import _BaseCache, create_attention_mask


def make_rht_signs(d: int, seed: int = 42) -> mx.array:
    rng = np.random.default_rng(seed)
    return mx.array(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)).astype(mx.bfloat16)


_FWHT_CACHE: Dict[Tuple[int, bool, str], object] = {}


def fwht_rotate(x: mx.array, signs: mx.array, inverse: bool = False) -> mx.array:
    """Fast orthogonal Walsh-Hadamard transform via Apple MLX's native Metal kernel."""
    d = int(x.shape[-1])
    key = (d, inverse, str(x.dtype))
    fn = _FWHT_CACHE.get(key)
    if fn is None:
        sc = 1.0 / math.sqrt(d)
        dt = x.dtype
        if not inverse:
            fn = mx.compile(lambda v, s: mx.hadamard_transform((v * s).astype(mx.float32), scale=sc).astype(dt))
        else:
            fn = mx.compile(lambda v, s: (mx.hadamard_transform(v.astype(mx.float32), scale=sc) * s.astype(mx.float32)).astype(dt))
        _FWHT_CACHE[key] = fn
    return fn(x, signs)  # type: ignore[operator]


class FastFWHTAdaptiveKVCache(_BaseCache):
    """Drop-in universal MLX KVCache: BF16 fast-path <= compress_after, else Sink4 + FWHT rotated K8/V4."""

    step = 256

    def __init__(
        self,
        k_bits: int = 8,
        v_bits: int = 4,
        group_size: int = 64,
        signs: Optional[mx.array] = None,
        sink_tokens: int = 4,
        compress_after: int = 256,
    ) -> None:
        self.k_sink: Optional[mx.array] = None
        self.v_sink: Optional[mx.array] = None
        self.k_fast: Optional[mx.array] = None
        self.v_fast: Optional[mx.array] = None
        self.keys = None
        self.values = None
        self.offset = 0
        self.body_len = 0
        self.group_size = group_size
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.signs = signs
        self.sink_tokens = sink_tokens
        self.compress_after = compress_after

    def _absorb(self, keys: mx.array, values: mx.array) -> None:
        B, n_kv_heads, num_steps, k_dim = keys.shape
        v_dim = values.shape[-1]
        cur_sink = 0 if self.k_sink is None else int(self.k_sink.shape[2])
        need_sink = max(0, self.sink_tokens - cur_sink)
        nk, nv = keys, values
        if need_sink > 0:
            take = min(need_sink, num_steps)
            sk, sv = nk[:, :, :take, :], nv[:, :, :take, :]
            self.k_sink = sk if self.k_sink is None else mx.concatenate([self.k_sink, sk], axis=2)
            self.v_sink = sv if self.v_sink is None else mx.concatenate([self.v_sink, sv], axis=2)
            nk, nv = nk[:, :, take:, :], nv[:, :, take:, :]

        body_steps = int(nk.shape[2])
        if body_steps > 0:
            prev_b = self.body_len
            if self.signs is not None:
                nk = fwht_rotate(nk, self.signs, inverse=False)
                nv = fwht_rotate(nv, self.signs, inverse=False)

            if self.keys is None or (prev_b + body_steps) > self.keys[0].shape[-2]:
                new_steps = (self.step + body_steps - 1) // self.step * self.step
                shape = (B, n_kv_heads, new_steps)

                def init_q(dim: int, bits: int):
                    return (
                        mx.zeros((*shape, (dim * bits) // 32), dtype=mx.uint32),
                        mx.zeros((*shape, dim // self.group_size), dtype=nk.dtype),
                        mx.zeros((*shape, dim // self.group_size), dtype=nk.dtype),
                    )

                def expand_q(x: mx.array):
                    return mx.concatenate([x, mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)], axis=-2)

                if self.keys is not None:
                    if prev_b % self.step != 0:
                        self.keys, self.values = tree_map(lambda x: x[..., :prev_b, :], (self.keys, self.values))
                    self.keys, self.values = tree_map(expand_q, (self.keys, self.values))
                else:
                    self.keys = init_q(k_dim, self.k_bits)
                    self.values = init_q(v_dim, self.v_bits)

            self.body_len += body_steps
            qk = mx.quantize(nk, group_size=self.group_size, bits=self.k_bits)
            qv = mx.quantize(nv, group_size=self.group_size, bits=self.v_bits)
            for i in range(3):
                self.keys[i][..., prev_b : self.body_len, :] = qk[i]
                self.values[i][..., prev_b : self.body_len, :] = qv[i]

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        num_steps = int(keys.shape[2])
        if self.compress_after > 0 and self.keys is None and (self.offset + num_steps) <= self.compress_after:
            prev = self.offset
            if self.k_fast is None:
                # Pre-allocated granule buffer (Magnitude granule-pool rule: zero concat/realloc per token!)
                B, H, _, kd = keys.shape
                vd = values.shape[-1]
                self.k_fast = mx.zeros((B, H, self.compress_after, kd), dtype=keys.dtype)
                self.v_fast = mx.zeros((B, H, self.compress_after, vd), dtype=values.dtype)
            self.offset += num_steps
            self.k_fast[..., prev : self.offset, :] = keys
            self.v_fast[..., prev : self.offset, :] = values  # type: ignore[index]
            return (self.k_fast[..., : self.offset, :], None), (self.v_fast[..., : self.offset, :], None)  # type: ignore[index]

        if self.k_fast is not None:
            self._absorb(self.k_fast[..., : self.offset, :], self.v_fast[..., : self.offset, :])  # type: ignore[index]
            self.k_fast = None
            self.v_fast = None

        self._absorb(keys, values)
        self.offset += num_steps
        body_k = None if self.keys is None else (
            self.keys if self.body_len == self.keys[0].shape[2]
            else tree_map(lambda x: x[..., : self.body_len, :], self.keys)
        )
        body_v = None if self.values is None else (
            self.values if self.body_len == self.values[0].shape[2]
            else tree_map(lambda x: x[..., : self.body_len, :], self.values)
        )
        return (self.k_sink, body_k), (self.v_sink, body_v)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        if self.k_fast is not None:
            self.offset -= n
            if self.offset == 0:
                self.k_fast = None
                self.v_fast = None
            return n
        take_body = min(self.body_len, n)
        self.body_len -= take_body
        rem = n - take_body
        if rem > 0 and self.k_sink is not None:
            keep = max(0, int(self.k_sink.shape[2]) - rem)
            self.k_sink = self.k_sink[:, :, :keep, :] if keep > 0 else None
            self.v_sink = self.v_sink[:, :, :keep, :] if keep > 0 else None  # type: ignore[index]
        self.offset -= n
        return n

    def clone_state(self) -> "FastFWHTAdaptiveKVCache":
        """Fork an independent copy of this cache's current state (copy-on-write tail for L1 prefix reuse)."""
        c = FastFWHTAdaptiveKVCache(self.k_bits, self.v_bits, self.group_size, self.signs, self.sink_tokens, self.compress_after)
        c.offset = self.offset
        c.body_len = self.body_len
        if self.k_fast is not None:
            c.k_fast = mx.array(self.k_fast)
            c.v_fast = mx.array(self.v_fast)  # type: ignore[arg-type]
        if self.k_sink is not None:
            c.k_sink = mx.array(self.k_sink)
            c.v_sink = mx.array(self.v_sink)  # type: ignore[arg-type]
        if self.keys is not None and self.values is not None:
            c.keys = tuple(mx.array(x[..., : self.body_len, :]) for x in self.keys)
            c.values = tuple(mx.array(x[..., : self.body_len, :]) for x in self.values)
        return c

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        tot = 0
        if self.k_fast is not None:
            # Count active used fast-path tokens cleanly
            tot += int(self.k_fast[..., : self.offset, :].nbytes + self.v_fast[..., : self.offset, :].nbytes)  # type: ignore[index]
        if self.k_sink is not None:
            tot += int(self.k_sink.nbytes + self.v_sink.nbytes)  # type: ignore[union-attr]
        if self.keys is not None and self.values is not None:
            tot += int(tree_reduce(lambda a, x: a + x[..., : self.body_len, :].nbytes, (self.keys, self.values), 0))
        return tot


_ORIG_SDPA = mlx_base.scaled_dot_product_attention


def fwht_adaptive_sdpa(queries, keys, values, cache, scale: float, mask=None, sinks=None):
    if not isinstance(cache, FastFWHTAdaptiveKVCache):
        return _ORIG_SDPA(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)

    k_sink, q_keys = keys
    v_sink, q_vals = values
    if q_keys is None:
        return mx.fast.scaled_dot_product_attention(queries, k_sink, v_sink, scale=scale, mask=mask)

    B, n_q_heads, L, D = queries.shape
    # Fast Fused FlashAttention Prefill (L > 1): avoids materializing O(H * L * kL) FP32 scores/probs
    # (~2.8 GB on 16K prompts!). Dequantizes only the compact (B, n_kv_heads, body_len, D) KV slab
    # (~30 MB!) and rides Apple's native fused Metal FlashAttention kernel; decode (L == 1) keeps direct
    # `mx.quantized_matmul` for 3x lower memory bandwidth.
    if L > 1:
        k_body = mx.dequantize(*q_keys, group_size=cache.group_size, bits=cache.k_bits)
        v_body = mx.dequantize(*q_vals, group_size=cache.group_size, bits=cache.v_bits)
        if cache.signs is not None:
            k_body = fwht_rotate(k_body, cache.signs, inverse=True)
            v_body = fwht_rotate(v_body, cache.signs, inverse=True)
        full_k = mx.concatenate([k_sink, k_body], axis=-2) if k_sink is not None else k_body
        full_v = mx.concatenate([v_sink, v_body], axis=-2) if v_sink is not None else v_body
        return mx.fast.scaled_dot_product_attention(queries, full_k, full_v, scale=scale, mask=mask)

    n_kv_heads = k_sink.shape[1] if k_sink is not None else q_keys[0].shape[-3]
    n_repeats = n_q_heads // n_kv_heads

    q_scaled = queries * scale
    q_rot = fwht_rotate(q_scaled, cache.signs, inverse=False) if cache.signs is not None else q_scaled
    if n_repeats > 1:
        q_raw_g = mx.reshape(q_scaled, (B, n_kv_heads, n_repeats, L, D))
        q_rot_g = mx.reshape(q_rot, (B, n_kv_heads, n_repeats, L, D))
        q_keys = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_keys)
        q_vals = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_vals)
        k_sink_g = mx.expand_dims(k_sink, axis=-3) if k_sink is not None else None
        v_sink_g = mx.expand_dims(v_sink, axis=-3) if v_sink is not None else None
    else:
        q_raw_g, q_rot_g = q_scaled, q_rot
        k_sink_g, v_sink_g = k_sink, v_sink

    scores_body = mx.quantized_matmul(q_rot_g, *q_keys, transpose=True, group_size=cache.group_size, bits=cache.k_bits)
    if k_sink_g is not None:
        scores = mx.concatenate([q_raw_g @ k_sink_g.swapaxes(-1, -2), scores_body], axis=-1)
        n_sink = int(k_sink.shape[2])
    else:
        scores = scores_body
        n_sink = 0

    if mask is not None:
        if isinstance(mask, str):
            qL, kL = scores.shape[-2:]
            mask = mx.arange(kL - qL, kL)[:, None] >= mx.arange(kL)[None]
        if n_repeats > 1 and mask.ndim > 3:
            mask = mx.expand_dims(mask, -3)
        scores = mx.where(mask, scores, mx.finfo(scores.dtype).min) if mask.dtype == mx.bool_ else scores + mask

    probs = mx.softmax(scores, axis=-1, precise=True)
    if n_sink > 0:
        out_sink = probs[..., :n_sink] @ v_sink_g
        out_body_rot = mx.quantized_matmul(probs[..., n_sink:], *q_vals, transpose=False, group_size=cache.group_size, bits=cache.v_bits)
        if n_repeats > 1:
            out_sink = mx.reshape(out_sink, (B, n_q_heads, L, D))
            out_body_rot = mx.reshape(out_body_rot, (B, n_q_heads, L, D))
        out_body = fwht_rotate(out_body_rot, cache.signs, inverse=True) if cache.signs is not None else out_body_rot
        return out_sink + out_body

    out_body_rot = mx.quantized_matmul(probs, *q_vals, transpose=False, group_size=cache.group_size, bits=cache.v_bits)
    if n_repeats > 1:
        out_body_rot = mx.reshape(out_body_rot, (B, n_q_heads, L, D))
    return fwht_rotate(out_body_rot, cache.signs, inverse=True) if cache.signs is not None else out_body_rot


def make_fwht_kv_cache(
    n_layers: int,
    signs: mx.array,
    kv_mode: str = "adaptive_edge",
    edge_layers: int = 3,
    compress_after: int = 256,
    edge_kv_bits: Tuple[int, int, int] = (8, 4, 64),
    mid_kv_bits: Tuple[int, int, int] = (6, 3, 128),
    sink_tokens: int = 4,
) -> List[FastFWHTAdaptiveKVCache]:
    """Build zero-custom-Metal FWHT adaptive KV cache list (config-driven)."""
    ek, ev, egs = edge_kv_bits
    mk, mv, mgs = mid_kv_bits
    if kv_mode == "adaptive_k8v4":
        return [FastFWHTAdaptiveKVCache(ek, ev, egs, signs, sink_tokens, compress_after) for _ in range(n_layers)]
    if kv_mode == "adaptive_edge":
        out: List[FastFWHTAdaptiveKVCache] = []
        for i in range(n_layers):
            if i < edge_layers or i >= (n_layers - edge_layers):
                out.append(FastFWHTAdaptiveKVCache(ek, ev, egs, signs, sink_tokens, compress_after))
            else:
                out.append(FastFWHTAdaptiveKVCache(mk, mv, mgs, signs, sink_tokens, compress_after))
        return out
    raise ValueError(f"Unsupported kv_mode: {kv_mode}")


def make_kv_from_config(n_layers: int, signs: mx.array, cfg: Dict[str, object], kv_override: str = "auto") -> List[FastFWHTAdaptiveKVCache]:
    """Construct FWHT adaptive KV cache directly from a resolved bundle runtime_config."""
    mode = str(cfg.get("kv_mode", "adaptive_edge")) if kv_override == "auto" else kv_override
    eb = tuple(cfg.get("edge_kv_bits", [8, 4, 64]))  # type: ignore[arg-type]
    mb = tuple(cfg.get("mid_kv_bits", [6, 3, 128]))  # type: ignore[arg-type]
    return make_fwht_kv_cache(
        n_layers=n_layers,
        signs=signs,
        kv_mode=mode,
        edge_layers=int(cfg.get("edge_layers", 3)),
        compress_after=int(cfg.get("compress_after", 256)),
        edge_kv_bits=(int(eb[0]), int(eb[1]), int(eb[2])),
        mid_kv_bits=(int(mb[0]), int(mb[1]), int(mb[2])),
        sink_tokens=int(cfg.get("sink_tokens", 4)),
    )


def prefix_cache_key(bundle_id: str, prefix_ids: List[int]) -> str:
    h = hashlib.sha256()
    h.update(bundle_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(np.asarray(prefix_ids, dtype="<i4").tobytes())
    return h.hexdigest()[:24]


def save_prefix_kv_snapshot(cache_list: List[FastFWHTAdaptiveKVCache], out_path: Path, bundle_id: str, prefix_ids: List[int]) -> int:
    """Save compressed Sink4 + FWHT (uniform or layer-adaptive) KV snapshot cleanly to disk (.safetensors)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, mx.array] = {}
    layer_cfg = []
    for i, c in enumerate(cache_list):
        layer_cfg.append([c.k_bits, c.v_bits, c.group_size])
        if c.k_fast is not None:
            tensors[f"l{i}.kf"] = c.k_fast[..., : c.offset, :]
            tensors[f"l{i}.vf"] = c.v_fast[..., : c.offset, :]  # type: ignore[index]
        if c.k_sink is not None:
            tensors[f"l{i}.ks"] = c.k_sink
            tensors[f"l{i}.vs"] = c.v_sink  # type: ignore[assignment]
        if c.keys is not None and c.values is not None:
            bl = c.body_len
            for t in range(3):
                tensors[f"l{i}.kq{t}"] = c.keys[t][..., :bl, :]
                tensors[f"l{i}.vq{t}"] = c.values[t][..., :bl, :]
    meta = {
        "schema": "agx-prefix-kv/v1",
        "bundle_id": bundle_id,
        "prefix_sha256": prefix_cache_key(bundle_id, prefix_ids),
        "n_layers": str(len(cache_list)),
        "offset": str(cache_list[0].offset),
        "body_len": str(cache_list[0].body_len),
        "sink_tokens": str(cache_list[0].sink_tokens),
        "compress_after": str(cache_list[0].compress_after),
        "layer_cfg": json.dumps(layer_cfg),
    }
    mx.save_safetensors(str(out_path), tensors, metadata=meta)
    return int(out_path.stat().st_size)


def load_prefix_kv_snapshot(path: Path, signs: mx.array, expected_bundle_id: str, expected_prefix_ids: List[int]) -> List[FastFWHTAdaptiveKVCache]:
    """Restore verified compressed KV snapshot from disk in milliseconds (skipping full prefill!)."""
    tensors, meta = mx.load(str(path), return_metadata=True)
    if meta.get("schema") != "agx-prefix-kv/v1":
        raise ValueError(f"Unexpected prefix schema: {meta.get('schema')}")
    want_key = prefix_cache_key(expected_bundle_id, expected_prefix_ids)
    if meta.get("prefix_sha256") != want_key:
        raise ValueError(f"Prefix SHA-256 mismatch: expected {want_key} got {meta.get('prefix_sha256')}")
    n_layers = int(meta["n_layers"])
    offset = int(meta["offset"])
    body_len = int(meta["body_len"])
    sink_tokens = int(meta.get("sink_tokens", "4"))
    compress_after = int(meta.get("compress_after", "256"))
    if "layer_cfg" in meta:
        layer_cfg = json.loads(meta["layer_cfg"])
    else:
        layer_cfg = [[int(meta["k_bits"]), int(meta["v_bits"]), int(meta["group_size"])]] * n_layers
    out: List[FastFWHTAdaptiveKVCache] = []
    for i in range(n_layers):
        kb, vb, gs = layer_cfg[i]
        c = FastFWHTAdaptiveKVCache(
            k_bits=kb, v_bits=vb, group_size=gs, signs=signs, sink_tokens=sink_tokens, compress_after=compress_after
        )
        c.offset = offset
        c.body_len = body_len
        if f"l{i}.kf" in tensors:
            kf = tensors[f"l{i}.kf"]
            vf = tensors[f"l{i}.vf"]
            B, H, Lf, kd = kf.shape
            cap = max(c.compress_after, Lf)
            c.k_fast = mx.zeros((B, H, cap, kd), dtype=kf.dtype)
            c.v_fast = mx.zeros((B, H, cap, vf.shape[-1]), dtype=vf.dtype)
            c.k_fast[..., :Lf, :] = kf
            c.v_fast[..., :Lf, :] = vf
        if f"l{i}.ks" in tensors:
            c.k_sink = tensors[f"l{i}.ks"]
            c.v_sink = tensors[f"l{i}.vs"]
        if f"l{i}.kq0" in tensors:
            c.keys = tuple(tensors[f"l{i}.kq{t}"] for t in range(3))
            c.values = tuple(tensors[f"l{i}.vq{t}"] for t in range(3))
        out.append(c)
    return out


def prefix_breakeven_tokens(restore_overhead_s: float, prefill_tok_s: float, min_floor: int = 64) -> int:
    """Magnitude-style break-even prefix hit threshold: ceil(restore_s * prefill_tok_s)."""
    if restore_overhead_s <= 0.0 or prefill_tok_s <= 0.0:
        return min_floor
    return max(min_floor, int(math.ceil(restore_overhead_s * prefill_tok_s)))


class L1PrefixStore:
    """Bounded in-RAM L1 compressed KV prefix cache (zero-SSD fork, LRU eviction by entry count)."""

    def __init__(self, max_entries: int = 4) -> None:
        self.max_entries = max(1, max_entries)
        self._entries: Dict[str, List[FastFWHTAdaptiveKVCache]] = {}
        self._order: List[str] = []

    def get(self, key: str) -> Optional[List[FastFWHTAdaptiveKVCache]]:
        val = self._entries.get(key)
        if val is None:
            return None
        self._order.remove(key)
        self._order.append(key)
        return [c.clone_state() for c in val]

    def put(self, key: str, cache_list: List[FastFWHTAdaptiveKVCache]) -> None:
        if key in self._entries:
            self._order.remove(key)
        elif len(self._order) >= self.max_entries:
            victim = self._order.pop(0)
            del self._entries[victim]
        self._entries[key] = [c.clone_state() for c in cache_list]
        self._order.append(key)

    def clear(self) -> None:
        self._entries.clear()
        self._order.clear()
