"""Experiment 2 Standalone Zero-Custom-Metal Adaptive Rotated Sink4 Asymmetric KV Cache.

Rides 100% Apple's native MLX Metal kernels (`mx.fast.scaled_dot_product_attention`,
`mx.quantize`, and `mx.quantized_matmul`):
  - Context <= `compress_after` (default 256 tokens): stays on Apple's zero-overhead BF16 fast path.
  - Context >  `compress_after`: migrates once into 4 exact BF16 attention sinks + native Apple
    quantized rotated body (`k_bits=8`, `v_bits=4`, shared 32 KB orthogonal RHT matrix `R`),
    keeping K and V packed inside Metal with ZERO BF16 body unpacking in RAM!
"""
from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map, tree_reduce
from mlx_lm.models import base as mlx_base
from mlx_lm.models import qwen3 as mlx_qwen3
from mlx_lm.models.cache import _BaseCache, create_attention_mask


def make_rht_matrix(d: int, seed: int = 42) -> mx.array:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    h /= math.sqrt(d)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)
    return mx.array(h * signs[None, :])


class AdaptiveSinkAsymKVCache(_BaseCache):
    """Drop-in MLX KVCache: fast BF16 <= compress_after, then Sink4 + rotated native K8/V4."""

    step = 256

    def __init__(
        self,
        k_bits: int = 8,
        v_bits: int = 4,
        group_size: int = 64,
        rht: Optional[mx.array] = None,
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
        self.rht = rht
        self.rht_t = rht.T if rht is not None else None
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
            if self.rht is not None:
                r = self.rht.astype(nk.dtype)
                nk = nk @ r
                nv = nv @ r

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
            self.k_fast = keys if self.k_fast is None else mx.concatenate([self.k_fast, keys], axis=2)
            self.v_fast = values if self.v_fast is None else mx.concatenate([self.v_fast, values], axis=2)
            self.offset += num_steps
            return (self.k_fast, None), (self.v_fast, None)

        if self.k_fast is not None:
            self._absorb(self.k_fast, self.v_fast)  # type: ignore[arg-type]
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
            keep = max(0, int(self.k_fast.shape[2]) - n)
            self.k_fast = self.k_fast[:, :, :keep, :] if keep > 0 else None
            self.v_fast = self.v_fast[:, :, :keep, :] if keep > 0 else None  # type: ignore[index]
            self.offset -= n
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

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        tot = 0
        if self.k_fast is not None:
            tot += int(self.k_fast.nbytes + self.v_fast.nbytes)  # type: ignore[union-attr]
        if self.k_sink is not None:
            tot += int(self.k_sink.nbytes + self.v_sink.nbytes)  # type: ignore[union-attr]
        if self.keys is not None and self.values is not None:
            tot += int(tree_reduce(lambda a, x: a + x.nbytes, (self.keys, self.values), 0))
        return tot


_ORIG_SDPA = mlx_base.scaled_dot_product_attention


def adaptive_asym_sdpa(queries, keys, values, cache, scale: float, mask=None, sinks=None):
    if not isinstance(cache, AdaptiveSinkAsymKVCache):
        return _ORIG_SDPA(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)

    k_sink, q_keys = keys
    v_sink, q_vals = values
    if q_keys is None:
        return mx.fast.scaled_dot_product_attention(queries, k_sink, v_sink, scale=scale, mask=mask)

    B, n_q_heads, L, D = queries.shape
    n_kv_heads = k_sink.shape[1] if k_sink is not None else q_keys[0].shape[-3]
    n_repeats = n_q_heads // n_kv_heads

    q_scaled = queries * scale
    q_rot = (q_scaled @ cache.rht.astype(q_scaled.dtype)) if cache.rht is not None else q_scaled
    if n_repeats > 1:
        q_raw_g = mx.reshape(q_scaled, (B, n_kv_heads, n_repeats, L, D))
        q_rot_g = mx.reshape(q_rot, (B, n_kv_heads, n_repeats, L, D))
        q_keys = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_keys)
        q_vals = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_vals)
        if k_sink is not None:
            k_sink_g = mx.expand_dims(k_sink, axis=-3)
            v_sink_g = mx.expand_dims(v_sink, axis=-3)
    else:
        q_raw_g, q_rot_g = q_scaled, q_rot
        k_sink_g, v_sink_g = k_sink, v_sink

    scores_body = mx.quantized_matmul(q_rot_g, *q_keys, transpose=True, group_size=cache.group_size, bits=cache.k_bits)
    if k_sink is not None:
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
        out_body = (out_body_rot @ cache.rht_t.astype(out_body_rot.dtype)) if cache.rht_t is not None else out_body_rot
        return out_sink + out_body

    out_body_rot = mx.quantized_matmul(probs, *q_vals, transpose=False, group_size=cache.group_size, bits=cache.v_bits)
    if n_repeats > 1:
        out_body_rot = mx.reshape(out_body_rot, (B, n_q_heads, L, D))
    return (out_body_rot @ cache.rht_t.astype(out_body_rot.dtype)) if cache.rht_t is not None else out_body_rot


def install_adaptive_sdpa() -> None:
    mlx_base.scaled_dot_product_attention = adaptive_asym_sdpa
    mlx_qwen3.scaled_dot_product_attention = adaptive_asym_sdpa


def make_adaptive_cache(model, k_bits: int = 8, v_bits: int = 4, compress_after: int = 256, sink_tokens: int = 4):
    install_adaptive_sdpa()
    hd = getattr(model.args, "head_dim", model.args.hidden_size // model.args.num_attention_heads)
    rht = make_rht_matrix(hd, seed=42).astype(mx.bfloat16)
    mx.eval(rht)
    return [
        AdaptiveSinkAsymKVCache(
            k_bits=k_bits,
            v_bits=v_bits,
            group_size=64,
            rht=rht,
            sink_tokens=sink_tokens,
            compress_after=compress_after,
        )
        for _ in range(len(model.layers))
    ]
