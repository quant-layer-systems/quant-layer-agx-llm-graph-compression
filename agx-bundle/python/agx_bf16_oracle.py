"""Zero-OOM Layer-Streaming Exact BF16 Reference Oracle (`< 2 GB` RAM for 8B–32B Models!).

Computes 100% bit-exact untouched BF16 next-token logits (for `KL` / `top-1`) and exact
5-window prose NLL (for `ppl_x`) on a 16 GB Apple Silicon Mac WITHOUT ever holding the full
16–30 GB BF16 model in RAM simultaneously:
  1. Loads `embed_tokens` -> embeds all prompts & prose windows -> frees `embed_tokens`.
  2. Streams ONE transformer layer `i` at a time from `.safetensors` (~400–600 MB), advances
     every sequence's hidden states in-place, and frees layer `i` before loading layer `i+1`.
  3. Loads `norm` + `lm_head` -> computes exact BF16 final-token logits + prose NLL -> frees.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import _get_classes

ROOT = Path(__file__).resolve().parents[2]
for p in (Path(__file__).resolve().parent, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agx_calibrate import CALIB_PROMPTS, PROSE_WINDOWS
from agx_domain_eval import load_domain_suite
from agx_telemetry import fast_snapshot
from agx_tokenizer import FastAGXTokenizer
from bench.io_safetensors import SafetensorsBF16


def _load_tensor_bf16(reader: SafetensorsBF16, key: str) -> mx.array:
    u = reader.read_u16(key)
    arr = mx.array(u).view(mx.bfloat16)
    mx.eval(arr)
    return arr


def _extract_layer_weights(reader: SafetensorsBF16, layer_idx: int) -> List[Tuple[str, mx.array]]:
    prefix = f"model.layers.{layer_idx}."
    out: List[Tuple[str, mx.array]] = []
    for k in reader.names():
        if k.startswith(prefix) and not k.endswith("inv_freq"):
            out.append((k[len(prefix) :], _load_tensor_bf16(reader, k)))
    return out


def compute_exact_bf16_oracle(
    model_dir: Path,
    prompt_seqs: List[List[int]],
    prose_seqs: List[List[int]],
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """Stream untouched BF16 weights 1 layer at a time -> returns (logits_f32[N,V], mean_prose_nll, stats)."""
    t0 = time.perf_counter()
    mx.reset_peak_memory()
    mx.set_cache_limit(128 << 20)

    cfg = json.loads((model_dir / "config.json").read_text())
    cls_model, cls_args = _get_classes(cfg)[:2]
    m_args = cls_args.from_dict(cfg)
    reader = SafetensorsBF16(model_dir)
    n_layers = int(m_args.num_hidden_layers)

    # 1. Build a 1-layer shell to reuse exact mlx_lm layer/norm/embed/lm_head math!
    cfg_1 = {**cfg, "num_hidden_layers": 1}
    shell = cls_model(cls_args.from_dict(cfg_1))

    # Embed all prompt & prose sequences, then immediately drop embed_tokens!
    emb_w = _load_tensor_bf16(reader, "model.embed_tokens.weight")
    shell.model.embed_tokens.weight = emb_w
    mx.eval(shell.model.embed_tokens.weight)

    prompt_h: List[mx.array] = []
    for seq in prompt_seqs:
        h = shell.model.embed_tokens(mx.array([seq]))
        mx.eval(h)
        prompt_h.append(h)

    prose_h: List[mx.array] = []
    prose_tgts: List[mx.array] = []
    for seq in prose_seqs:
        if len(seq) < 2:
            continue
        h = shell.model.embed_tokens(mx.array([seq[:-1]]))
        mx.eval(h)
        prose_h.append(h)
        prose_tgts.append(mx.array(seq[1:]))

    del emb_w
    shell.model.embed_tokens.weight = mx.zeros((1, 1), dtype=mx.bfloat16)
    gc.collect(); mx.clear_cache()

    # 2. Stream layers 0 .. n_layers-1 strictly ONE layer at a time!
    layer_mod = shell.model.layers[0]
    for li in range(n_layers):
        lweights = _extract_layer_weights(reader, li)
        layer_mod.load_weights(lweights, strict=False)
        mx.eval(layer_mod.parameters())
        del lweights

        for idx in range(len(prompt_h)):
            h = prompt_h[idx]
            mask = create_attention_mask(h, None)
            h_next = layer_mod(h, mask, cache=None)
            mx.eval(h_next)
            prompt_h[idx] = h_next

        for idx in range(len(prose_h)):
            h = prose_h[idx]
            mask = create_attention_mask(h, None)
            h_next = layer_mod(h, mask, cache=None)
            mx.eval(h_next)
            prose_h[idx] = h_next

        if (li + 1) % 8 == 0 or li == n_layers - 1:
            mx.clear_cache()

    # Drop layer weights before loading final norm + lm_head
    shell.model.layers = []
    gc.collect(); mx.clear_cache()

    # 3. Load final norm + lm_head (tied or untied) -> exact logits & prose NLL!
    norm_w = _load_tensor_bf16(reader, "model.norm.weight")
    shell.model.norm.weight = norm_w
    lm_key = "lm_head.weight" if "lm_head.weight" in reader.meta else "model.embed_tokens.weight"
    lm_w = _load_tensor_bf16(reader, lm_key)
    mx.eval(norm_w, lm_w)

    logits_rows: List[np.ndarray] = []
    for h in prompt_h:
        h_last = shell.model.norm(h[:, -1:, :])
        lg = (h_last @ lm_w.T)[0, 0].astype(mx.float32)
        mx.eval(lg)
        logits_rows.append(np.array(lg, dtype=np.float32))
        del h_last, lg

    nll_sum = 0.0
    nll_cnt = 0
    for h, tgt in zip(prose_h, prose_tgts):
        hn = shell.model.norm(h)
        lg = (hn @ lm_w.T)[0].astype(mx.float32)
        lse = mx.logsumexp(lg, axis=-1)
        picked = mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0]
        nll = mx.sum(lse - picked)
        mx.eval(nll)
        nll_sum += float(nll.item())
        nll_cnt += int(tgt.shape[0])
        del hn, lg, lse, picked, nll

    snap = fast_snapshot()
    del shell, norm_w, lm_w, prompt_h, prose_h, prose_tgts
    gc.collect(); mx.clear_cache()
    dt = round(time.perf_counter() - t0, 2)
    stats = {
        "oracle_seconds": dt,
        "am_peak_mb": float(snap["phys_footprint_peak_mb"]),
        "mlx_peak_mb": float(snap["mlx_peak_mb"]),
    }
    return np.stack(logits_rows, axis=0), (nll_sum / max(1, nll_cnt)), stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute exact layer-streamed untouched BF16 reference logits + prose NLL")
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", choices=["calib16", "core50", "full100", "both"], default="both")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    model_dir = Path(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = FastAGXTokenizer(model_dir)

    calib_seqs = [tok.format_chat_ids(q) for q in CALIB_PROMPTS]
    dom_qs = load_domain_suite(tier="full100") if args.suite in ("full100", "both") else load_domain_suite(tier="core50")
    dom_seqs = [tok.format_chat_ids(q["prompt"]) for q in dom_qs]
    prose_seqs = [tok.encode(t, add_special_tokens=False) for t in PROSE_WINDOWS]

    all_seqs = calib_seqs + dom_seqs if args.suite == "both" else (calib_seqs if args.suite == "calib16" else dom_seqs)
    logits, mean_nll, stats = compute_exact_bf16_oracle(model_dir, all_seqs, prose_seqs)

    meta: Dict[str, object] = {
        "schema": "agx-bf16-oracle/v1",
        "model_dir": str(model_dir),
        "suite": args.suite,
        "mean_prose_nll_5win": mean_nll,
        **stats,
    }
    if args.suite == "both":
        np.save(str(out_dir / "ref_calib16.npy"), logits[: len(calib_seqs)])
        np.save(str(out_dir / "ref_full100.npy"), logits[len(calib_seqs) :])
        meta["calib16_shape"] = list(logits[: len(calib_seqs)].shape)
        meta["full100_shape"] = list(logits[len(calib_seqs) :].shape)
    else:
        np.save(str(out_dir / f"ref_{args.suite}.npy"), logits)
        meta[f"{args.suite}_shape"] = list(logits.shape)

    (out_dir / "oracle_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[bf16-oracle] {model_dir.name} ({args.suite}) | prose_nll={mean_nll:.4f} | "
        f"AM_pk={stats['am_peak_mb']}MB | MLX_pk={stats['mlx_peak_mb']}MB | {stats['oracle_seconds']}s -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
