"""Universal Isolated `.agx` Worker invoked by Rust `agx-chain`.

Loads any `.agx` bundle (`sinq_q6`, `sinq_q5`, `apple_q6`, `sinq_mix_q6_q5`), attaches:
  - Experiment 2's zero-custom-Metal `AdaptiveSinkAsymKVCache` (`Sink4 + rotated K8/V4`)
  - Optional Experiment 3B `152 KB` switchable `HumanGraphAdapter` surgical overlay (0.0000 drift when off!)
  - Real macOS Activity Monitor telemetry (`AM_Mem`, `MLX_pk`, `KV_mb`, `tok/s`, `post_unload_mlx_delta_mb`)
and exits cleanly so macOS reclaims 100% of RAM & GPU before the next stage spawns!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import base as mlx_base
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import _get_classes

ROOT = Path(__file__).resolve().parents[2]
for p in (Path(__file__).resolve().parent, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agx_decode import async_greedy_decode
from agx_telemetry import fast_snapshot
from agx_tokenizer import FastAGXTokenizer
from exp2.adaptive_kv import AdaptiveSinkAsymKVCache, adaptive_asym_sdpa, make_rht_matrix
from exp3.graph_surgery import LORA_ALPHA, LORA_LAYERS, LORA_RANK, _forward_q6_surgered, _greedy_q6_surgered
from exp3.protocol import HumanGraphAdapter
from prefix_kv import (
    FastFWHTAdaptiveKVCache,
    fwht_adaptive_sdpa,
    load_prefix_kv_snapshot,
    make_fwht_kv_cache,
    make_kv_from_config,
    make_rht_signs,
    prefix_cache_key,
    save_prefix_kv_snapshot,
)


def _dispatch_sdpa(queries, keys, values, cache, scale: float, mask=None, sinks=None):
    if isinstance(cache, FastFWHTAdaptiveKVCache):
        return fwht_adaptive_sdpa(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)
    return adaptive_asym_sdpa(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)


def _install_universal_sdpa() -> None:
    """Hook mlx_lm's shared base SDPA AND every loaded model module's reference cleanly."""
    mlx_base.scaled_dot_product_attention = _dispatch_sdpa
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith("mlx_lm.models.") and hasattr(mod, "scaled_dot_product_attention"):
            setattr(mod, "scaled_dot_product_attention", _dispatch_sdpa)


def load_agx_bundle(model_dir: Path, bundle_dir: Path):
    man = json.loads((bundle_dir / "manifest.json").read_text())
    gs = int(man["group_size"])
    cfg = json.loads((model_dir / "config.json").read_text())
    cls_model, cls_args = _get_classes(cfg)[:2]
    model = cls_model(cls_args.from_dict(cfg))
    _install_universal_sdpa()

    store: Dict[str, mx.array] = {}
    for fname in sorted({v["file"] for v in man["tensors"].values()}):
        store.update(mx.load(str(bundle_dir / fname)))
    mx.eval(store)
    tmeta = man["tensors"]

    class AGXLinear(nn.Module):
        def __init__(self, wq, sc, bi, bias, bits: int, mc=None, mr=None) -> None:
            super().__init__()
            self.wq = wq; self.sc = sc; self.bi = bi; self.bias = bias
            self.bits = bits; self.mc = mc; self.mr = mr

        def __call__(self, x: mx.array) -> mx.array:
            xs = (x * self.mc) if self.mc is not None else x
            y = mx.quantized_matmul(xs, self.wq, scales=self.sc, biases=self.bi, transpose=True, group_size=gs, bits=self.bits)
            if self.mr is not None:
                y = y * self.mr
            return y + self.bias if self.bias is not None else y

    class AGXEmbed(nn.Module):
        def __init__(self, wq, sc, bi, bits: int) -> None:
            super().__init__()
            self.wq = wq; self.sc = sc; self.bi = bi; self.bits = bits

        def __call__(self, ids: mx.array) -> mx.array:
            return mx.dequantize(self.wq[ids], self.sc[ids], self.bi[ids], group_size=gs, bits=self.bits)

        def as_linear(self, x: mx.array) -> mx.array:
            return mx.quantized_matmul(x, self.wq, scales=self.sc, biases=self.bi, transpose=True, group_size=gs, bits=self.bits)

    class AGXTwoTierEmbed(nn.Module):
        def __init__(self, wq0, sc0, bi0, wq1, sc1, bi1, split: int = 16384) -> None:
            super().__init__()
            self.wq0 = wq0; self.sc0 = sc0; self.bi0 = bi0
            self.wq1 = wq1; self.sc1 = sc1; self.bi1 = bi1
            self.split = split

        def __call__(self, ids: mx.array) -> mx.array:
            is_lo = ids >= self.split
            i0 = mx.where(is_lo, mx.zeros_like(ids), ids)
            i1 = mx.where(is_lo, ids - self.split, mx.zeros_like(ids))
            e0 = mx.dequantize(self.wq0[i0], self.sc0[i0], self.bi0[i0], group_size=gs, bits=6)
            e1 = mx.dequantize(self.wq1[i1], self.sc1[i1], self.bi1[i1], group_size=gs, bits=4)
            return mx.where(is_lo[..., None], e1, e0)

        def as_linear(self, x: mx.array) -> mx.array:
            y0 = mx.quantized_matmul(x, self.wq0, scales=self.sc0, biases=self.bi0, transpose=True, group_size=gs, bits=6)
            y1 = mx.quantized_matmul(x, self.wq1, scales=self.sc1, biases=self.bi1, transpose=True, group_size=gs, bits=4)
            return mx.concatenate([y0, y1], axis=-1)

    swap, used = [], set()
    for path, mod in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        wk, bk = f"{path}.weight", f"{path}.bias"
        if wk not in tmeta:
            continue
        kind = tmeta[wk]["kind"]
        if type(mod) is nn.Linear and kind.startswith("mlx_q"):
            bits = int(kind.split("_q")[1])
            has_b = bk in tmeta
            ql = nn.QuantizedLinear(mod.weight.shape[1], mod.weight.shape[0], bias=has_b, group_size=gs, bits=bits)
            ql.weight = store[f"{wk}|wq"]
            ql.scales = store[f"{wk}|sc"].view(mx.bfloat16)
            ql.biases = store[f"{wk}|bi"].view(mx.bfloat16)
            if has_b:
                ql.bias = store[f"{bk}|raw"].view(mx.bfloat16)
            swap.append((path, ql))
            used |= {wk, bk} & set(tmeta.keys())
        elif type(mod) is nn.Linear and (kind.startswith("sinq_q") or kind.startswith("fsinq_q")):
            bits = int(kind.split("_q")[1])
            bias = store[f"{bk}|raw"].view(mx.bfloat16) if bk in tmeta else None
            mc = store[f"{wk}|mc"].view(mx.bfloat16)
            mr = store[f"{wk}|mr"].view(mx.bfloat16) if kind.startswith("sinq_q") else None
            swap.append((path, AGXLinear(store[f"{wk}|wq"], store[f"{wk}|sc"].view(mx.bfloat16), store[f"{wk}|bi"].view(mx.bfloat16), bias, bits, mc, mr)))
            used |= {wk, bk} & set(tmeta.keys())
        elif type(mod) is nn.Embedding and kind == "emb_t2_6_4":
            swap.append((
                path,
                AGXTwoTierEmbed(
                    store[f"{wk}|wq0"], store[f"{wk}|sc0"].view(mx.bfloat16), store[f"{wk}|bi0"].view(mx.bfloat16),
                    store[f"{wk}|wq1"], store[f"{wk}|sc1"].view(mx.bfloat16), store[f"{wk}|bi1"].view(mx.bfloat16),
                ),
            ))
            used.add(wk)
        elif type(mod) is nn.Embedding and kind.startswith("mlx_q"):
            bits = int(kind.split("_q")[1])
            qe = nn.QuantizedEmbedding(mod.weight.shape[0], mod.weight.shape[1], group_size=gs, bits=bits)
            qe.weight = store[f"{wk}|wq"]
            qe.scales = store[f"{wk}|sc"].view(mx.bfloat16)
            qe.biases = store[f"{wk}|bi"].view(mx.bfloat16)
            swap.append((path, qe))
            used.add(wk)

    model.update_modules(tree_unflatten(swap))
    rest = [(k, store[f"{k}|raw"].view(mx.bfloat16)) for k in set(tmeta.keys()) - used if not k.endswith("inv_freq")]
    model.load_weights(rest, strict=False)
    mx.eval(model.parameters())
    return model, man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--kv-mode", choices=["auto", "bf16", "adaptive_k8v4", "adaptive_edge", "real_k8v2"], default="auto")
    ap.add_argument("--prefix-cache-dir", default="")
    ap.add_argument("--prefix-block-tokens", type=int, default=256)
    ap.add_argument("--overlay", default="")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mx.reset_peak_memory()
    snap_before = fast_snapshot()
    t_load = time.perf_counter()
    tok = FastAGXTokenizer(Path(args.model))
    model, man = load_agx_bundle(Path(args.model), Path(args.bundle))
    rcfg = dict(man.get("runtime_config") or {})
    mx.set_cache_limit(int(rcfg.get("mlx_cache_limit_mb", 256)) << 20)
    eff_kv = str(rcfg.get("kv_mode", "adaptive_edge")) if args.kv_mode == "auto" else args.kv_mode
    load_s = time.perf_counter() - t_load
    snap_loaded = fast_snapshot()

    graph_meta: Dict[str, object] = {"graph_mode": False}
    dts: List[float] = []
    if args.overlay and Path(args.overlay).exists():
        adapter = HumanGraphAdapter()
        g_ids, g_meta = adapter.human_to_tokens(tok, args.prompt)
        use_graph = (g_meta["graph_hits"] > 0) or ("[GRAPH_OUT]" in args.prompt)  # type: ignore[operator]
        if use_graph:
            ov_params = {k: v.astype(mx.float32) for k, v in mx.load(args.overlay).items()}
            t0 = time.perf_counter()
            gen = _greedy_q6_surgered(model, ov_params, g_ids, max_toks=args.max_tokens, graph_mode=True)
            gen_s = time.perf_counter() - t0
            answer, n_exp = adapter.tokens_to_human(tok, gen)
            answer = answer.strip()
            kv_mb = 0.0
            tok_s = round(len(gen) / max(1e-4, gen_s), 1)
            graph_meta = {"graph_mode": True, **g_meta, "expanded_out_nodes": n_exp}
            del ov_params
        else:
            use_graph = False
    else:
        use_graph = False

    if not use_graph:
        ids = tok.format_chat_ids(args.prompt)
        is_fwht = eff_kv in ("adaptive_k8v4", "adaptive_edge")
        prefix_hit = False
        if is_fwht:
            hd = getattr(model.args, "head_dim", model.args.hidden_size // model.args.num_attention_heads)
            signs = make_rht_signs(hd, seed=42); mx.eval(signs)
            blk = max(64, int(rcfg.get("l2_prefix_block_tokens", args.prefix_block_tokens)))
            prefix_n = (len(ids) // blk) * blk
            bid = f"{Path(args.bundle).name}:{eff_kv}"
            snap_path = (
                Path(args.prefix_cache_dir) / f"{prefix_cache_key(bid, ids[:prefix_n])}.safetensors"
                if (args.prefix_cache_dir and prefix_n >= blk and prefix_n < len(ids))
                else None
            )
            if snap_path is not None and snap_path.exists():
                cache = load_prefix_kv_snapshot(snap_path, signs, bid, ids[:prefix_n])
                prefix_hit = True
                rem_ids = ids[prefix_n:]
            else:
                cache = make_kv_from_config(len(model.layers), signs, rcfg, kv_override=eff_kv)
                rem_ids = ids
                if snap_path is not None:
                    for a in range(0, prefix_n, 128):
                        y = model(mx.array([ids[a : a + 128]]), cache=cache); mx.eval(y)
                    save_prefix_kv_snapshot(cache, snap_path, bid, ids[:prefix_n])
                    rem_ids = ids[prefix_n:]
        else:
            cache = make_prompt_cache(model)
            rem_ids = ids

        out_toks, ttft_s, tok_s = async_greedy_decode(
            model,
            rem_ids,
            cache,
            stop_ids=tok.stop_ids,
            max_tokens=args.max_tokens,
            prefill_chunk=int(rcfg.get("prefill_chunk", 128)) if is_fwht else 4096,
        )
        kv_mb = (
            sum(c.nbytes for c in cache) / 1e6
            if is_fwht
            else sum(int(c.keys[:, :, : c.offset, :].nbytes + c.values[:, :, : c.offset, :].nbytes) for c in cache) / 1e6
        )
        graph_meta["prefix_cache_hit"] = prefix_hit
        graph_meta["ttft_ms"] = round(ttft_s * 1000.0, 2)
        answer = tok.decode(out_toks).strip()
        del cache

    snap_after = fast_snapshot()
    del model; gc.collect(); mx.clear_cache()
    snap_unload = fast_snapshot()
    unload_delta = round(float(snap_unload["mlx_active_mb"]) - float(snap_before["mlx_active_mb"]), 2)

    payload = {
        "profile": man.get("profile", "unknown"),
        "bundle_mb": round(man["packed_bytes"] / 1e6, 2),
        "load_s": round(load_s, 2),
        "decode_tok_s": tok_s,
        "kv_real_mb": round(kv_mb, 2),
        "am_mem_loaded_mb": snap_loaded["phys_footprint_mb"],
        "am_mem_peak_mb": snap_after["phys_footprint_peak_mb"],
        "mlx_peak_mb": snap_after["mlx_peak_mb"],
        "post_unload_mlx_delta_mb": unload_delta,
        "graph_meta": graph_meta,
        "response": answer,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        f"  [worker {payload['profile']}] {payload['bundle_mb']}MB | AM_pk={payload['am_mem_peak_mb']}MB | "
        f"MLX_pk={payload['mlx_peak_mb']}MB | {tok_s} tok/s | graph={graph_meta['graph_mode']} | "
        f"unload_delta={unload_delta:+.2f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
