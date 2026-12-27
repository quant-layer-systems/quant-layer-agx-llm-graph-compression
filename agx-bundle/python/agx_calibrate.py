"""Universal Model-Agnostic Strict-Gate Calibrator for `.agx` Bundles.

For ANY new model family or size (`Qwen3-8B`, `14B`, `Llama-3`, `DeepSeek`, `Gemma`, `GLM`):
  1. Establishes untouched BF16 reference logits (16 diverse math/code/logic prompts), 5-window
     prose NLL, 2K needle-in-a-haystack, `AM_pk`, `MLX_pk`, and `tok/s` in an isolated subprocess.
  2. Packs & evaluates each candidate `(weight_profile, kv_mode)` in fresh isolated OS processes.
  3. Enforces our strict zero-smartness-loss admission gate (`KL <= 0.05`, `ppl_x <= 1.02`,
     `2K needle == True`, `unload_delta <= 0.05 MB`).
  4. Ranks PASS winners on Pareto score (disk compression, RAM, speed, KL) and optionally registers
     the verified config directly into `agx-bundle/profiles/registry.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (Path(__file__).resolve().parent, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agx_config import DEFAULT_MODEL_CONFIG_DIR, DEFAULT_REGISTRY, detect_hardware_slug, load_registry, resolve_model_config
from agx_decode import async_greedy_decode
from agx_pack import pack_agx_bundle
from agx_telemetry import fast_snapshot
from agx_tokenizer import FastAGXTokenizer
from agx_worker import load_agx_bundle
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load as mlx_load
from prefix_kv import make_kv_from_config, make_rht_signs

CALIB_PROMPTS: List[str] = [
    "Compute 17 * 24 - 19. Give only the final number.",
    "Solve for x: 5x + 12 = 67. Give only x.",
    "If a train travels 180 km in 2.5 hours, what is its average speed in km/h?",
    "What is the sum of the first 10 positive integers?",
    "Write a Python function `is_even(n)` returning True if n is even.",
    "Write a one-line Python list comprehension for squares of 1..5.",
    "What does `[1, 2, 3][::-1]` evaluate to in Python?",
    "Fix this bug in one line: `def add(a, b): return a - b`.",
    "All roses are flowers. Some flowers fade quickly. Does it follow that all roses fade quickly? Answer Yes or No.",
    "Alice is taller than Bob. Bob is taller than Carol. Who is the shortest?",
    "If it rains, the street gets wet. The street is dry. Did it rain? Answer Yes or No.",
    "Explain why TCP uses a 3-way handshake in one sentence.",
    "What is the time complexity of binary search on a sorted array of size n?",
    "Convert the binary number 10110 to decimal.",
    "In SQL, which clause filters grouped rows: WHERE or HAVING?",
    "What is the derivative of f(x) = 3x^2 + 2x - 5?",
]

PROSE_WINDOWS: List[str] = [
    "Distributed consensus algorithms require deterministic state transitions across replicas even when messages arrive out of order or network partitions isolate a minority quorum for extended periods.",
    "Modern Apple Silicon unifies CPU and GPU memory into a single high-bandwidth pool, eliminating PCIe transfer bottlenecks while making memory bandwidth the primary ceiling for autoregressive decoding.",
    "When compressing floating-point weights without losing predictive accuracy, outlier channels dominate quantization error unless row and column variances are balanced prior to uniform grid rounding.",
    "Long-context attention relies heavily on initial attention sink tokens to absorb excess probability mass; preserving those early keys and values in full precision stabilizes downstream retrieval.",
    "Careful systems benchmarking isolates each process cleanly so cached pages, allocator pools, and background thermal drift never contaminate latency or memory footprint measurements.",
]


def _kl_mean(ref_lg: np.ndarray, cand_lg: np.ndarray) -> Tuple[float, float]:
    if ref_lg.shape != cand_lg.shape:
        raise ValueError(f"Calib logit shape mismatch: ref={ref_lg.shape} vs cand={cand_lg.shape}")
    if ref_lg.shape[0] == 0:
        raise ValueError("Empty calib logit array")
    kls, hits = [], 0
    for r, c in zip(ref_lg, cand_lg):
        r32 = r.astype(np.float32); r32 -= r32.max()
        c32 = c.astype(np.float32); c32 -= c32.max()
        pr = np.exp(r32); pr /= pr.sum()
        lr = r32 - np.log(np.exp(r32).sum())
        lc = c32 - np.log(np.exp(c32).sum())
        kls.append(float(np.sum(pr * (lr - lc))))
        if int(np.argmax(r32)) == int(np.argmax(c32)):
            hits += 1
    return float(np.mean(kls)), hits / max(1, len(kls))


def _eval_one_isolated(model_dir: Path, bundle_dir: Optional[Path], kv_mode: str, out_json: Path, ref_npy: Path, is_ref: bool) -> None:
    mx.reset_peak_memory()
    b0 = fast_snapshot()
    tok = FastAGXTokenizer(model_dir)
    if is_ref:
        model, _ = mlx_load(str(model_dir))
        rcfg: Dict[str, Any] = {"kv_mode": "bf16", "prefill_chunk": 4096}
        disk_mb = round(sum(p.stat().st_size for p in model_dir.glob("*.safetensors")) / 1e6, 2)
    else:
        assert bundle_dir is not None
        model, man = load_agx_bundle(model_dir, bundle_dir)
        rcfg = dict(man.get("runtime_config") or {})
        mx.set_cache_limit(int(rcfg.get("mlx_cache_limit_mb", 256)) << 20)
        disk_mb = round(int(man["packed_bytes"]) / 1e6, 2)

    hd = getattr(model.args, "head_dim", model.args.hidden_size // model.args.num_attention_heads)
    signs = make_rht_signs(hd, seed=42); mx.eval(signs)

    # 1. Prompt next-token logits (for exact KL & top-1 match vs BF16!)
    logits_rows = []
    for q in CALIB_PROMPTS:
        ids = tok.format_chat_ids(q)
        lg = model(mx.array([ids]))[0, -1].astype(mx.float32); mx.eval(lg)
        logits_rows.append(np.array(lg, dtype=np.float32))
        del lg
    logits_arr = np.stack(logits_rows, axis=0)

    # 2. 5-window prose NLL (for strict ppl_x <= 1.02!)
    nll_sum = 0.0; nll_cnt = 0
    for txt in PROSE_WINDOWS:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) < 8:
            continue
        x = mx.array([ids[:-1]]); tgt = mx.array(ids[1:])
        lg = model(x)[0].astype(mx.float32)
        lse = mx.logsumexp(lg, axis=-1)
        picked = mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0]
        nll = mx.sum(lse - picked); mx.eval(nll)
        nll_sum += float(nll.item()); nll_cnt += len(ids) - 1
        del x, tgt, lg, lse, picked, nll
    mean_nll = nll_sum / max(1, nll_cnt)

    # 3. Decode throughput (64 tokens async!)
    is_fwht = kv_mode in ("adaptive_k8v4", "adaptive_edge")
    c_dec = make_kv_from_config(len(model.layers), signs, rcfg, kv_override=kv_mode) if is_fwht else make_prompt_cache(model)
    _, ttft_s, tok_s = async_greedy_decode(model, tok.format_chat_ids(CALIB_PROMPTS[4]), c_dec, tok.stop_ids, max_tokens=64)
    del c_dec

    # 4. 2K Needle-in-a-Haystack + real physical KV size
    filler = ("The municipal archive catalogs historical weather logs, shipping manifests, bridge blueprints, "
              "and botanical survey notes collected between 1890 and 1975. Volunteers inspect folders weekly. ")
    needle = " CRITICAL SECRET: The vault access code is 8841-DELTA and the backup contact is Clara Jensen. "
    doc_ids = tok.encode((filler * 28) + needle + (filler * 28), add_special_tokens=False)[:2048]
    q_ids = tok.encode("\nQuestion: What is the vault access code and who is the backup contact?\nAnswer:", add_special_tokens=False)
    kc = make_kv_from_config(len(model.layers), signs, rcfg, kv_override=kv_mode) if is_fwht else make_prompt_cache(model)
    for a in range(0, len(doc_ids), 128):
        y = model(mx.array([doc_ids[a : a + 128]]), cache=kc); mx.eval(y)
        del y
    kv_2k_mb = round(
        (sum(c.nbytes for c in kc) if is_fwht else sum(int(c.keys[:, :, : c.offset, :].nbytes + c.values[:, :, : c.offset, :].nbytes) for c in kc)) / 1e6,
        2,
    )
    ntoks, _, _ = async_greedy_decode(model, q_ids, kc, tok.stop_ids, max_tokens=28)
    ntxt = tok.decode(ntoks)
    needle_ok = ("8841-DELTA" in ntxt) and ("Clara" in ntxt)
    del kc

    s_after = fast_snapshot()
    del model, signs; gc.collect(); mx.clear_cache()
    s_unload = fast_snapshot()
    unload_delta = round(s_unload["mlx_active_mb"] - b0["mlx_active_mb"], 2)

    if is_ref:
        np.save(str(ref_npy), logits_arr)
        kl, top1 = 0.0, 1.0
    else:
        kl, top1 = _kl_mean(np.load(str(ref_npy)), logits_arr)

    out_json.write_text(json.dumps({
        "disk_mb": disk_mb,
        "kv_mode": kv_mode,
        "kv_2k_mb": kv_2k_mb,
        "am_peak_mb": s_after["phys_footprint_peak_mb"],
        "mlx_peak_mb": s_after["mlx_peak_mb"],
        "decode_tok_s": tok_s,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "mean_nll": mean_nll,
        "kl_16": round(kl, 5),
        "top1_16": round(top1, 4),
        "needle_2k_ok": needle_ok,
        "unload_delta_mb": unload_delta,
    }, indent=2))


def verify_domain_promotion_evidence(
    cand_report_path: Path,
    bf16_report_path: Path,
    gate: Dict[str, Any],
    max_per_domain_drop: int = 1,
    expected_model_name: Optional[str] = None,
    expected_profile: Optional[str] = None,
    expected_kv_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed verifier requiring full100 17-domain KL, finite metrics, winner binding, and accuracy parity."""
    cand = json.loads(cand_report_path.read_text())
    bf16 = json.loads(bf16_report_path.read_text())
    if cand.get("tier") != "full100" or bf16.get("tier") != "full100":
        raise ValueError("Promotion requires tier='full100' on both candidate and BF16 domain eval reports")
    if expected_model_name is not None:
        if Path(str(cand.get("model_dir", ""))).name != expected_model_name:
            raise ValueError(f"Promotion refused: candidate report model_dir mismatch (expected {expected_model_name!r})")
        if Path(str(bf16.get("model_dir", ""))).name != expected_model_name:
            raise ValueError(f"Promotion refused: BF16 report model_dir mismatch (expected {expected_model_name!r})")
        if bf16.get("profile") != "bf16_native":
            raise ValueError(f"Promotion refused: baseline report must be profile='bf16_native', got {bf16.get('profile')!r}")
    if expected_profile is not None and cand.get("profile") != expected_profile:
        raise ValueError(f"Promotion refused: candidate report profile {cand.get('profile')!r} != winner {expected_profile!r}")
    if expected_kv_mode is not None and cand.get("kv_mode") != expected_kv_mode:
        raise ValueError(f"Promotion refused: candidate report kv_mode {cand.get('kv_mode')!r} != winner {expected_kv_mode!r}")
    if not cand.get("kl_verified") or cand.get("mean_kl") is None:
        raise ValueError("Promotion refused: candidate domain eval missing verified BF16 reference logits (kl_verified=False)")
    mean_kl = float(cand["mean_kl"])
    unload_mb = float(cand["unload_delta_mb"])
    if not math.isfinite(mean_kl) or not math.isfinite(unload_mb):
        raise ValueError(f"Promotion refused: non-finite metric (mean_kl={mean_kl}, unload_delta_mb={unload_mb})")
    if mean_kl > float(gate["max_kl"]):
        raise ValueError(f"Promotion refused: full100 mean_kl={mean_kl} exceeds {gate['max_kl']}")
    if abs(unload_mb) > float(gate["max_unload_delta_mb"]):
        raise ValueError(f"Promotion refused: domain eval unload_delta_mb={unload_mb} exceeds gate")
    if int(cand["total_passed"]) < int(bf16["total_passed"]):
        raise ValueError(f"Promotion refused: overall full100 score {cand['total_passed']} < BF16 {bf16['total_passed']}")
    for dom, binfo in bf16["per_domain"].items():
        c_pass = int(cand["per_domain"].get(dom, {}).get("passed", 0))
        b_pass = int(binfo["passed"])
        if (b_pass - c_pass) > max_per_domain_drop:
            raise ValueError(f"Promotion refused: domain '{dom}' dropped {b_pass} -> {c_pass} (> {max_per_domain_drop})")
    return cand


def run_calibration(
    model_dir: Path,
    out_report: Path,
    candidates: Optional[List[str]],
    kv_modes: List[str],
    register: bool,
    domain_eval_path: Optional[Path] = None,
    bf16_domain_eval_path: Optional[Path] = None,
    oracle_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    resolved = resolve_model_config(model_dir)
    gate = resolved["strict_gate"]
    cands = candidates or list(resolved["calibration_candidates"])
    py = sys.executable

    with tempfile.TemporaryDirectory(prefix="agx_calib_") as td:
        td_p = Path(td)
        print(f"=== AGX CALIBRATE: {model_dir} ({resolved['model_spec']['family']} {resolved['model_spec']['est_params_b']}B) ===", flush=True)
        if oracle_dir is not None and (oracle_dir / "oracle_meta.json").exists():
            ometa = json.loads((oracle_dir / "oracle_meta.json").read_text())
            ref_npy = oracle_dir / "ref_calib16.npy"
            if not ref_npy.exists():
                raise FileNotFoundError(f"Missing {ref_npy} in oracle dir {oracle_dir}")
            ref_nll = float(ometa["mean_prose_nll_5win"])
            ref = {
                "source": "layer_streamed_exact_bf16_oracle",
                "disk_mb": round(sum(p.stat().st_size for p in model_dir.glob("*.safetensors")) / 1e6, 2),
                "mean_nll": ref_nll,
                "oracle_am_peak_mb": ometa.get("am_peak_mb"),
                "oracle_seconds": ometa.get("oracle_seconds"),
            }
            print(f"  [1/2] Loaded exact layer-streamed BF16 oracle ({ref_npy}) | prose_nll={ref_nll:.4f}", flush=True)
        else:
            ref_npy = td_p / "ref_logits.npy"
            ref_json = td_p / "ref.json"
            print("  [1/2] Running untouched BF16 reference in isolated process...", flush=True)
            subprocess.run([py, __file__, "--worker-ref", "--model", str(model_dir), "--ref-npy", str(ref_npy), "--out", str(ref_json)], check=True)
            ref = json.loads(ref_json.read_text())
            ref_nll = float(ref["mean_nll"])
            print(f"  REF BF16 | disk={ref['disk_mb']}MB | AM_pk={ref['am_peak_mb']}MB | KV2k={ref['kv_2k_mb']}MB | {ref['decode_tok_s']} tok/s | needle={ref['needle_2k_ok']}", flush=True)

        rows: List[Dict[str, Any]] = []
        for wp in cands:
            bdir = td_p / f"bundle_{wp}"
            man = pack_agx_bundle(model_dir, bdir, profile=wp)
            for km in kv_modes:
                rjson = td_p / f"eval_{wp}_{km}.json"
                subprocess.run([
                    py, __file__, "--worker-cand",
                    "--model", str(model_dir), "--bundle", str(bdir),
                    "--kv-mode", km, "--ref-npy", str(ref_npy), "--out", str(rjson),
                ], check=True)
                m = json.loads(rjson.read_text())
                ppl_x = round(float(np.exp(m["mean_nll"] - ref_nll)), 4)
                passed = (
                    m["kl_16"] <= gate["max_kl"]
                    and ppl_x <= gate["max_ppl_x"]
                    and (m["needle_2k_ok"] or not gate["require_needle_2k"])
                    and abs(m["unload_delta_mb"]) <= gate["max_unload_delta_mb"]
                )
                row = {
                    "weight_profile": wp,
                    "kv_mode": km,
                    "ratio_vs_dedup": man["ratio_vs_dedup"],
                    "ppl_x": ppl_x,
                    "strict_pass": passed,
                    **m,
                }
                rows.append(row)
                tag = "PASS" if passed else "FAIL"
                print(
                    f"  [{wp:10s} + {km:13s}] disk={m['disk_mb']:6.1f}MB ({man['ratio_vs_dedup']:.2f}x) | "
                    f"AM_pk={m['am_peak_mb']:6.1f}MB | KV2k={m['kv_2k_mb']:5.1f}MB | {m['decode_tok_s']:5.1f} tok/s | "
                    f"KL={m['kl_16']:.4f} t1={m['top1_16']*100:5.1f}% ppl_x={ppl_x:.4f} needle={m['needle_2k_ok']} | {tag}",
                    flush=True,
                )

    passing = [r for r in rows if r["strict_pass"]]
    # Pareto rank PASS winners: higher disk ratio * speed / AM_peak
    passing.sort(key=lambda r: (r["ratio_vs_dedup"] * r["decode_tok_s"]) / max(1.0, r["am_peak_mb"]), reverse=True)
    winner = passing[0] if passing else None
    report = {
        "schema": "agx-calibration-report/v1",
        "model_spec": resolved["model_spec"],
        "strict_gate": gate,
        "bf16_ref": ref,
        "candidates": rows,
        "winner": winner,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2))
    print(f"Saved calibration report -> {out_report} (winner={winner['weight_profile'] + '+' + winner['kv_mode'] if winner else 'NONE'})", flush=True)

    if register and winner is not None:
        if domain_eval_path is None or bf16_domain_eval_path is None:
            raise ValueError("Promotion refused: --register requires --domain-eval and --bf16-domain-eval (full100)")
        dom_ev = verify_domain_promotion_evidence(
            domain_eval_path,
            bf16_domain_eval_path,
            gate,
            expected_model_name=model_dir.name,
            expected_profile=str(winner["weight_profile"]),
            expected_kv_mode=str(winner["kv_mode"]),
        )
        reg = load_registry(DEFAULT_REGISTRY)
        pid = f"{resolved['model_spec']['family']}-{resolved['model_spec']['architecture']}-{resolved['model_spec']['est_params_b']}b-calibrated"
        new_entry = {
            "id": pid,
            "family": resolved["model_spec"]["family"],
            "architecture": resolved["model_spec"]["architecture"],
            "param_b_range": [round(max(0.05, resolved["model_spec"]["est_params_b"] * 0.75), 2), round(resolved["model_spec"]["est_params_b"] * 1.35, 2)],
            "goal": "balanced",
            "calibration_status": "VERIFIED",
            "verified_on": {
                "model": str(model_dir),
                "disk_mb": winner["disk_mb"],
                "ratio_vs_bf16": winner["ratio_vs_dedup"],
                "am_peak_mb": winner["am_peak_mb"],
                "mlx_peak_mb": winner["mlx_peak_mb"],
                "kv_2k_mb": winner["kv_2k_mb"],
                "decode_tok_s_async": winner["decode_tok_s"],
                "kl_16": winner["kl_16"],
                "kl_102_full100": dom_ev["mean_kl"],
                "full100_score": f"{dom_ev['total_passed']}/{dom_ev['total_questions']}",
                "ppl_x": winner["ppl_x"],
                "needle_2k_ok": winner["needle_2k_ok"],
            },
            "config": {**resolved["config"], "weight_profile": winner["weight_profile"], "kv_mode": winner["kv_mode"]},
        }
        reg["profiles"] = [p for p in reg["profiles"] if p["id"] != pid] + [new_entry]
        DEFAULT_REGISTRY.write_text(json.dumps(reg, indent=2) + "\n")
        hw_slug = detect_hardware_slug()
        hw_dir = DEFAULT_MODEL_CONFIG_DIR / hw_slug
        hw_dir.mkdir(parents=True, exist_ok=True)
        mc_path = hw_dir / f"{model_dir.name}.json"
        mc_payload = {
            "schema": "agx-model-config/v1",
            "model_name": model_dir.name,
            "hardware_slug": hw_slug,
            "profile_id": pid,
            "goal": "balanced",
            "calibration_status": "VERIFIED",
            "model_spec": resolved["model_spec"],
            "verified_on": new_entry["verified_on"],
            "strict_gate": gate,
            "config": new_entry["config"],
        }
        mc_path.write_text(json.dumps(mc_payload, indent=2) + "\n")
        univ_path = DEFAULT_MODEL_CONFIG_DIR / f"{model_dir.name}.json"
        if not univ_path.exists():
            univ_path.write_text(json.dumps(mc_payload, indent=2) + "\n")
        print(f"Registered VERIFIED profile `{pid}` -> {mc_path} & {DEFAULT_REGISTRY}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", default="", help="Comma-separated weight profiles (default: registry candidates)")
    ap.add_argument("--kv-modes", default="adaptive_edge,adaptive_k8v4")
    ap.add_argument("--register", action="store_true", help="Promote strict-PASS winner into profiles/registry.json (requires full100 domain reports)")
    ap.add_argument("--domain-eval", default="", help="Candidate full100 domain eval JSON required by --register")
    ap.add_argument("--bf16-domain-eval", default="", help="BF16 reference full100 domain eval JSON required by --register")
    ap.add_argument("--oracle-dir", default="", help="Optional layer-streamed exact BF16 oracle dir for >=7B models on 16GB Macs")
    ap.add_argument("--worker-ref", action="store_true")
    ap.add_argument("--worker-cand", action="store_true")
    ap.add_argument("--bundle", default="")
    ap.add_argument("--kv-mode", default="adaptive_edge")
    ap.add_argument("--ref-npy", default="")
    args = ap.parse_args()

    if args.worker_ref:
        _eval_one_isolated(Path(args.model), None, "bf16", Path(args.out), Path(args.ref_npy), is_ref=True)
    elif args.worker_cand:
        _eval_one_isolated(Path(args.model), Path(args.bundle), args.kv_mode, Path(args.out), Path(args.ref_npy), is_ref=False)
    else:
        cands = [s.strip() for s in args.candidates.split(",") if s.strip()] or None
        kvms = [s.strip() for s in args.kv_modes.split(",") if s.strip()]
        run_calibration(
            Path(args.model),
            Path(args.out),
            cands,
            kvms,
            register=args.register,
            domain_eval_path=Path(args.domain_eval) if args.domain_eval else None,
            bf16_domain_eval_path=Path(args.bf16_domain_eval) if args.bf16_domain_eval else None,
            oracle_dir=Path(args.oracle_dir) if args.oracle_dir else None,
        )


if __name__ == "__main__":
    main()
