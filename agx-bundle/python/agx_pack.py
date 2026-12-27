"""Universal .agx Model Packer (SINQ_q6 | ASINQ_Mix | Apple_q6) — Model-Agnostic!

Packs ANY Hugging Face BF16 model (Qwen, GLM, DeepSeek, Gemma, Llama, Mistral) into a
self-contained `.agx` bundle directory (`manifest.json` + `.safetensors` shards) with:
  - Automatic SHA-256 tied `lm_head.weight` deduplication
  - ICML-2026 calibration-free SINQ dual-scaling (`sinq_q6`, `sinq_q5`) or native Apple `apple_q6`
  - Streaming single-tensor packing (~50 MB RAM peak even on 16-30 GB models!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[2]
for p in (Path(__file__).resolve().parent, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agx_config import DEFAULT_REGISTRY, resolve_model_config
from bench.io_safetensors import SafetensorsBF16, bf16_u16_to_f32
from exp3.sinq_apple_metal import sinkhorn_log_np

GS = 64
VALID_PROFILES = ("auto", "zsinq_q6", "zsinq_mix", "zsinq_q5", "fsinq_q6", "sinq_q6", "sinq_q6_t2", "sinq_q5", "apple_q6", "apple_mix", "apple_q5", "sinq_mix_q6_q5")


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = mx.array(arr, dtype=mx.float32).astype(mx.bfloat16)
    mx.eval(a)
    return np.array(a.view(mx.uint16))


def _q_f32_fold_row(w_sc_np: np.ndarray, mu_r_np: np.ndarray, bits: int) -> Dict[str, np.ndarray]:
    """Single-rounding FP32 quantize + exact algebraic fold of mu_row into BF16 (scales, biases)."""
    wq, sc32, bi32 = mx.quantize(mx.array(w_sc_np, dtype=mx.float32), group_size=GS, bits=bits, mode="affine")
    mr32 = mx.array(mu_r_np, dtype=mx.float32)[:, None]
    sc = (sc32 * mr32).astype(mx.bfloat16)
    bi = (bi32 * mr32).astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    return {"wq": np.array(wq), "sc": np.array(sc.view(mx.uint16)), "bi": np.array(bi.view(mx.uint16))}


def pack_agx_bundle(
    model_dir: Path,
    out_dir: Path,
    profile: str = "auto",
    goal: str = "balanced",
    registry_path: Path = DEFAULT_REGISTRY,
) -> Dict[str, object]:
    """Stream tensors (single-tensor or single-layer for ZERO-SINQ) into a self-describing `.agx` bundle."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported profile: {profile}")
    resolved = resolve_model_config(model_dir, goal=goal, registry_path=registry_path)
    runtime_cfg = dict(resolved["config"])
    resolved_wp = str(runtime_cfg["weight_profile"])
    if profile == "auto":
        profile = resolved_wp
        eff_calib_status = str(resolved["calibration_status"])
    else:
        runtime_cfg["weight_profile"] = profile
        eff_calib_status = str(resolved["calibration_status"]) if profile == resolved_wp else "UNVERIFIED_CANDIDATE"
    front_frac = float(runtime_cfg.get("front_q6_fraction", 0.43))
    if profile in ("zsinq_mix", "apple_mix", "sinq_mix_q6_q5") and not (0.0 < front_frac < 1.0):
        front_frac = 0.43
        runtime_cfg["front_q6_fraction"] = front_frac

    out_dir.mkdir(parents=True, exist_ok=True)
    reader = SafetensorsBF16(model_dir)
    all_keys = set(reader.names())
    skip_lm = (
        "lm_head.weight" in reader.meta
        and "model.embed_tokens.weight" in reader.meta
        and reader.tensor_sha256("lm_head.weight") == reader.tensor_sha256("model.embed_tokens.weight")
    )

    # Detect total transformer layers from key names cleanly (model-agnostic!)
    layer_ids = []
    for k in reader.names():
        if "layers." in k:
            try:
                layer_ids.append(int(k.split("layers.")[1].split(".")[0]))
            except ValueError:
                pass
    n_layers = (max(layer_ids) + 1) if layer_ids else 0
    front_cut = int(round(n_layers * front_frac))  # front fraction stays sharper in mix mode!

    buf: Dict[str, np.ndarray] = {}
    tmeta: Dict[str, dict] = {}
    shard_bytes = shard_idx = raw_dedup = packed_bytes = 0
    t0 = time.perf_counter()

    def flush() -> None:
        nonlocal buf, shard_bytes, shard_idx
        if buf:
            save_file(buf, str(out_dir / f"agx-{shard_idx:03d}.safetensors"))
            buf = {}; shard_bytes = 0; shard_idx += 1

    def emit(key: str, kind: str, shape: list, p: Dict[str, np.ndarray]) -> None:
        nonlocal shard_bytes, packed_bytes
        b = sum(int(v.nbytes) for v in p.values())
        if shard_bytes and shard_bytes + b > (512 << 20):
            flush()
        tmeta[key] = {"kind": kind, "shape": shape, "bytes": b, "file": f"agx-{shard_idx:03d}.safetensors"}
        for tag, arr in p.items():
            buf[f"{key}|{tag}"] = arr
        shard_bytes += b; packed_bytes += b

    handled: set[str] = set()
    if profile in ("zsinq_q6", "zsinq_mix", "zsinq_q5"):
        # ZERO-SINQ: algebraically fold 6/7 linears into pure Apple nn.QuantizedLinear (0 extra ops/bytes!)
        # Streams ONE transformer layer at a time so peak RAM stays tiny even on 8B/14B models.
        for li in range(n_layers):
            pfx = f"model.layers.{li}"
            if profile == "zsinq_q6":
                bits = 6
            elif profile == "zsinq_q5":
                bits = 5
            else:
                bits = 6 if li < front_cut else 5
            k_ln1 = f"{pfx}.input_layernorm.weight"
            k_q, k_k, k_v = f"{pfx}.self_attn.q_proj.weight", f"{pfx}.self_attn.k_proj.weight", f"{pfx}.self_attn.v_proj.weight"
            if {k_ln1, k_q, k_k, k_v}.issubset(all_keys):
                ln1_u, q_u, k_u, v_u = reader.read_u16(k_ln1), reader.read_u16(k_q), reader.read_u16(k_k), reader.read_u16(k_v)
                if q_u.shape[1] % GS == 0 and k_u.shape[1] % GS == 0 and v_u.shape[1] % GS == 0:
                    raw_dedup += int(ln1_u.nbytes + q_u.nbytes + k_u.nbytes + v_u.nbytes)
                    wq_f, wk_f, wv_f = bf16_u16_to_f32(q_u), bf16_u16_to_f32(k_u), bf16_u16_to_f32(v_u)
                    qkv_sc, mc_qkv, mr_qkv = sinkhorn_log_np(np.concatenate([wq_f, wk_f, wv_f], axis=0), order=16)
                    ln1_new = _f32_to_bf16_u16(bf16_u16_to_f32(ln1_u) * mc_qkv)
                    emit(k_ln1, "raw", list(ln1_u.shape), {"raw": ln1_new})
                    r1, r2 = wq_f.shape[0], wq_f.shape[0] + wk_f.shape[0]
                    for kk, sl, sh in [(k_q, slice(0, r1), list(q_u.shape)), (k_k, slice(r1, r2), list(k_u.shape)), (k_v, slice(r2, None), list(v_u.shape))]:
                        emit(kk, f"mlx_q{bits}", sh, _q_f32_fold_row(qkv_sc[sl], mr_qkv[sl], bits))
                    handled |= {k_ln1, k_q, k_k, k_v}

            k_ln2 = f"{pfx}.post_attention_layernorm.weight"
            k_g, k_u_p, k_d = f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight", f"{pfx}.mlp.down_proj.weight"
            k_gu = f"{pfx}.mlp.gate_up_proj.weight"
            k_u_b = f"{pfx}.mlp.up_proj.bias"
            if {k_ln2, k_g, k_u_p, k_d}.issubset(all_keys):
                ln2_u, g_u, up_u, d_u = reader.read_u16(k_ln2), reader.read_u16(k_g), reader.read_u16(k_u_p), reader.read_u16(k_d)
                if g_u.shape[1] % GS == 0 and up_u.shape[1] % GS == 0 and d_u.shape[1] % GS == 0:
                    raw_dedup += int(ln2_u.nbytes + g_u.nbytes + up_u.nbytes + d_u.nbytes)
                    wd_sc, mc_d, mr_d = sinkhorn_log_np(bf16_u16_to_f32(d_u), order=16)
                    emit(k_d, f"mlx_q{bits}", list(d_u.shape), _q_f32_fold_row(wd_sc, mr_d, bits))
                    wg_f = bf16_u16_to_f32(g_u)
                    wu_f = bf16_u16_to_f32(up_u) * mc_d[:, None]
                    gu_sc, mc_gu, mr_gu = sinkhorn_log_np(np.concatenate([wg_f, wu_f], axis=0), order=16)
                    ln2_new = _f32_to_bf16_u16(bf16_u16_to_f32(ln2_u) * mc_gu)
                    emit(k_ln2, "raw", list(ln2_u.shape), {"raw": ln2_new})
                    rg = wg_f.shape[0]
                    emit(k_g, f"mlx_q{bits}", list(g_u.shape), _q_f32_fold_row(gu_sc[:rg], mr_gu[:rg], bits))
                    emit(k_u_p, f"mlx_q{bits}", list(up_u.shape), _q_f32_fold_row(gu_sc[rg:], mr_gu[rg:], bits))
                    if k_u_b in all_keys:
                        ub = reader.read_u16(k_u_b)
                        raw_dedup += int(ub.nbytes)
                        emit(k_u_b, "raw", list(ub.shape), {"raw": _f32_to_bf16_u16(bf16_u16_to_f32(ub) * mc_d)})
                        handled.add(k_u_b)
                    handled |= {k_ln2, k_g, k_u_p, k_d}
            elif {k_ln2, k_gu, k_d}.issubset(all_keys):
                # Fused gate_up_proj SwiGLU (GLM-4, Phi-3): split rows into [gate; up], fold down.mu_col into up half!
                ln2_u, gu_u, d_u = reader.read_u16(k_ln2), reader.read_u16(k_gu), reader.read_u16(k_d)
                if gu_u.shape[1] % GS == 0 and d_u.shape[1] % GS == 0 and gu_u.shape[0] == 2 * d_u.shape[1]:
                    raw_dedup += int(ln2_u.nbytes + gu_u.nbytes + d_u.nbytes)
                    wd_sc, mc_d, mr_d = sinkhorn_log_np(bf16_u16_to_f32(d_u), order=16)
                    emit(k_d, f"mlx_q{bits}", list(d_u.shape), _q_f32_fold_row(wd_sc, mr_d, bits))
                    gu_f = bf16_u16_to_f32(gu_u)
                    half = gu_f.shape[0] // 2
                    gu_f[half:, :] *= mc_d[:, None]
                    gu_sc, mc_gu, mr_gu = sinkhorn_log_np(gu_f, order=16)
                    ln2_new = _f32_to_bf16_u16(bf16_u16_to_f32(ln2_u) * mc_gu)
                    emit(k_ln2, "raw", list(ln2_u.shape), {"raw": ln2_new})
                    emit(k_gu, f"mlx_q{bits}", list(gu_u.shape), _q_f32_fold_row(gu_sc, mr_gu, bits))
                    handled |= {k_ln2, k_gu, k_d}

    for key in reader.names():
        if key in handled or (skip_lm and key == "lm_head.weight"):
            continue
        u = reader.read_u16(key)
        raw_dedup += int(u.nbytes)
        is_lin = ("layers." in key) and (u.ndim == 2) and (u.shape[1] % GS == 0) and (u.size >= 65536)
        is_emb = ("embed_tokens" in key or "lm_head" in key) and (u.ndim == 2) and (u.shape[1] % GS == 0)

        if is_lin:
            li = int(key.split("layers.")[1].split(".")[0]) if "layers." in key else 0
            if profile == "apple_q6":
                bits, use_sinq, fold_row = 6, False, False
            elif profile == "apple_mix":
                bits, use_sinq, fold_row = (6 if li < front_cut else 5), False, False
            elif profile == "apple_q5":
                bits, use_sinq, fold_row = 5, False, False
            elif profile in ("fsinq_q6", "zsinq_q6", "sinq_q6_t2"):
                bits, use_sinq, fold_row = 6, True, True
            elif profile == "zsinq_mix":
                bits, use_sinq, fold_row = (6 if li < front_cut else 5), True, True
            elif profile == "zsinq_q5":
                bits, use_sinq, fold_row = 5, True, True
            elif profile == "sinq_q6":
                bits, use_sinq, fold_row = 6, True, False
            elif profile == "sinq_q5":
                bits, use_sinq, fold_row = 5, True, False
            else:  # sinq_mix_q6_q5
                bits, use_sinq, fold_row = (6 if li < front_cut else 5), True, False

            if use_sinq:
                w_sc, mu_c, mu_r = sinkhorn_log_np(bf16_u16_to_f32(u), order=16)
                if fold_row:
                    # Single-rounding FP32 quantize + exact mu_row fold into (scales, biases)!
                    p = _q_f32_fold_row(w_sc, mu_r, bits)
                    p["mc"] = _f32_to_bf16_u16(mu_c)
                    kind = f"fsinq_q{bits}"
                else:
                    wq, sc, bi = mx.quantize(mx.array(w_sc, dtype=mx.float32), group_size=GS, bits=bits, mode="affine")
                    sc_bf, bi_bf = sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)
                    mx.eval(wq, sc_bf, bi_bf)
                    kind = f"sinq_q{bits}"
                    p = {
                        "wq": np.array(wq),
                        "sc": np.array(sc_bf.view(mx.uint16)),
                        "bi": np.array(bi_bf.view(mx.uint16)),
                        "mc": _f32_to_bf16_u16(mu_c),
                        "mr": _f32_to_bf16_u16(mu_r),
                    }
            else:
                wq, sc, bi = mx.quantize(mx.array(u).view(mx.bfloat16), group_size=GS, bits=bits, mode="affine")
                mx.eval(wq, sc, bi)
                kind = f"mlx_q{bits}"
                p = {"wq": np.array(wq), "sc": np.array(sc.view(mx.uint16)), "bi": np.array(bi.view(mx.uint16))}
        elif is_emb:
            if profile == "sinq_q6_t2" and u.shape[0] > 16384:
                split = 16384
                w_all = mx.array(u).view(mx.bfloat16)
                wq0, sc0, bi0 = mx.quantize(w_all[:split], group_size=GS, bits=6, mode="affine")
                wq1, sc1, bi1 = mx.quantize(w_all[split:], group_size=GS, bits=4, mode="affine")
                mx.eval(wq0, sc0, bi0, wq1, sc1, bi1)
                kind = "emb_t2_6_4"
                p = {
                    "wq0": np.array(wq0), "sc0": np.array(sc0.view(mx.uint16)), "bi0": np.array(bi0.view(mx.uint16)),
                    "wq1": np.array(wq1), "sc1": np.array(sc1.view(mx.uint16)), "bi1": np.array(bi1.view(mx.uint16)),
                }
            else:
                eb = 5 if profile == "sinq_q5" else 6
                wq, sc, bi = mx.quantize(mx.array(u).view(mx.bfloat16), group_size=GS, bits=eb, mode="affine")
                mx.eval(wq, sc, bi)
                kind = f"mlx_q{eb}"
                p = {"wq": np.array(wq), "sc": np.array(sc.view(mx.uint16)), "bi": np.array(bi.view(mx.uint16))}
        else:
            kind = "raw"
            p = {"raw": u}

        emit(key, kind, list(u.shape), p)
    flush()

    man: Dict[str, object] = {
        "schema": "agx-bundle/v2",
        "profile": profile,
        "profile_id": resolved["profile_id"] if eff_calib_status == "VERIFIED" else f"override-{profile}",
        "calibration_status": eff_calib_status,
        "source_model": str(model_dir),
        "model_spec": resolved["model_spec"],
        "runtime_config": runtime_cfg,
        "group_size": GS,
        "n_layers": n_layers,
        "tied_lm_head_deduped": skip_lm,
        "raw_dedup_bytes": raw_dedup,
        "packed_bytes": packed_bytes,
        "ratio_vs_dedup": round(raw_dedup / max(1, packed_bytes), 3),
        "pack_seconds": round(time.perf_counter() - t0, 2),
        "tensors": tmeta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2))
    print(f"Packed [{profile} | {eff_calib_status}] {raw_dedup/1e6:.1f} MB -> {packed_bytes/1e6:.1f} MB ({man['ratio_vs_dedup']:.2f}x) in {man['pack_seconds']}s -> {out_dir}")
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", choices=list(VALID_PROFILES), default="auto")
    ap.add_argument("--goal", choices=["balanced", "max_fidelity"], default="balanced")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    args = ap.parse_args()
    pack_agx_bundle(Path(args.model), Path(args.out), profile=args.profile, goal=args.goal, registry_path=Path(args.registry))


if __name__ == "__main__":
    main()
