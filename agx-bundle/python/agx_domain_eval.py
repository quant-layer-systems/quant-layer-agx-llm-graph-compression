"""Standardized Multi-Domain Evaluator (`core50` = 51 Qs | `full100` = 102 Qs across all 17 domains).

Evaluates ANY HuggingFace BF16 model or `.agx` bundle against `config/eval_suite_domains.json`
(100% aligned with `config/domains.json`), reporting:
  - Per-domain accuracy across all 17 domains + overall score (`score/51` or `score/102`)
  - Exact next-token logit KL divergence & top-1 match vs BF16 reference across ALL domain prompts
  - Real macOS kernel Activity Monitor `AM_pk`, `MLX_pk`, `tok/s`, `ttft_ms`, and `unload_delta_mb`
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (Path(__file__).resolve().parent, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agx_decode import async_greedy_decode
from agx_telemetry import fast_snapshot
from agx_tokenizer import FastAGXTokenizer
from agx_worker import load_agx_bundle
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load as mlx_load
from prefix_kv import make_kv_from_config, make_rht_signs

DEFAULT_DOMAINS = ROOT / "config" / "domains.json"
DEFAULT_SUITE = ROOT / "config" / "eval_suite_domains.json"
VALID_GRADER_TYPES = {"regex_any", "regex_all", "numeric"}


def load_domain_suite(suite_path: Path = DEFAULT_SUITE, domains_path: Path = DEFAULT_DOMAINS, tier: str = "core50") -> List[Dict[str, Any]]:
    if tier not in ("core50", "full100"):
        raise ValueError(f"Unsupported tier: {tier!r} (expected 'core50' or 'full100')")
    dom_data = json.loads(domains_path.read_text())
    valid_domains = {d["id"] for d in dom_data["domains"] if d["id"] != "unclassified"}
    suite = json.loads(suite_path.read_text())
    if suite.get("schema") != "skalper-domain-eval/v1":
        raise ValueError(f"invalid_schema: unexpected eval suite schema {suite.get('schema')!r}")

    seen_ids = set()
    selected: List[Dict[str, Any]] = []
    for q in suite["questions"]:
        qid = q["id"]
        if qid in seen_ids:
            raise ValueError(f"Duplicate question id: {qid}")
        seen_ids.add(qid)
        if q["domain"] not in valid_domains:
            raise ValueError(f"Unknown domain {q['domain']!r} in question {qid}")
        gtype = q["grader"].get("type")
        if gtype not in VALID_GRADER_TYPES:
            raise ValueError(f"Unsupported grader type {gtype!r} in {qid}")
        if tier == "full100" or q["tier"] == "core50":
            selected.append(q)
    return selected


def grade_answer(answer: str, grader: Dict[str, Any]) -> bool:
    """Deterministic, zero-LLM-judge grader supporting regex_any, regex_all, numeric + forbid."""
    text = answer.strip()
    low = text.lower()
    for bad in grader.get("forbid", []):
        if re.search(bad, low, flags=re.IGNORECASE):
            return False
    gtype = grader["type"]
    if gtype == "regex_any":
        return any(re.search(pat, low, flags=re.IGNORECASE) for pat in grader["patterns"])
    if gtype == "regex_all":
        return all(re.search(pat, low, flags=re.IGNORECASE) for pat in grader["patterns"])
    if gtype == "numeric":
        expected = float(grader["expected"])
        tol = float(grader.get("tol", 0.01))
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
        for raw in nums:
            try:
                if abs(float(raw.replace(",", "")) - expected) <= tol:
                    return True
            except ValueError:
                pass
        return False
    raise ValueError(f"Unsupported grader type: {gtype}")


def _kl_top1(ref_lg: np.ndarray, cand_lg: np.ndarray) -> Tuple[float, float]:
    if ref_lg.shape != cand_lg.shape:
        raise ValueError(f"Logit shape mismatch: ref={ref_lg.shape} vs cand={cand_lg.shape}")
    if ref_lg.shape[0] == 0:
        raise ValueError("Empty logit array cannot prove KL")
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
    return round(float(np.mean(kls)), 5), round(hits / len(kls), 4)


def run_domain_eval(
    model_dir: Path,
    bundle_dir: Optional[Path],
    tier: str,
    kv_mode: str,
    max_tokens: int,
    out_json: Path,
    ref_logits_path: Optional[Path] = None,
    save_ref_logits: Optional[Path] = None,
) -> Dict[str, Any]:
    questions = load_domain_suite(tier=tier)
    mx.reset_peak_memory()
    snap_before = fast_snapshot()
    t0 = time.perf_counter()
    tok = FastAGXTokenizer(model_dir)

    if bundle_dir is None:
        model, _ = mlx_load(str(model_dir))
        rcfg: Dict[str, Any] = {"kv_mode": "bf16", "prefill_chunk": 4096}
        profile = "bf16_native"
        disk_mb = round(sum(p.stat().st_size for p in model_dir.glob("*.safetensors")) / 1e6, 2)
    else:
        model, man = load_agx_bundle(model_dir, bundle_dir)
        rcfg = dict(man.get("runtime_config") or {})
        mx.set_cache_limit(int(rcfg.get("mlx_cache_limit_mb", 256)) << 20)
        profile = str(man.get("profile", "agx"))
        disk_mb = round(int(man["packed_bytes"]) / 1e6, 2)

    eff_kv = str(rcfg.get("kv_mode", "adaptive_edge")) if kv_mode == "auto" else kv_mode
    is_fwht = eff_kv in ("adaptive_k8v4", "adaptive_edge")
    hd = getattr(model.args, "head_dim", model.args.hidden_size // model.args.num_attention_heads)
    signs = make_rht_signs(hd, seed=42); mx.eval(signs)
    load_s = round(time.perf_counter() - t0, 2)

    logits_rows: List[np.ndarray] = []
    domain_hits: Dict[str, List[int]] = defaultdict(list)
    records: List[Dict[str, Any]] = []
    tok_s_list: List[float] = []
    ttft_list: List[float] = []

    for q in questions:
        ids = tok.format_chat_ids(q["prompt"])
        # Record exact next-token logits cleanly for KL / top-1 audit
        lg0 = model(mx.array([ids]))[0, -1].astype(mx.float32); mx.eval(lg0)
        logits_rows.append(np.array(lg0, dtype=np.float32))
        del lg0

        cache = make_kv_from_config(len(model.layers), signs, rcfg, kv_override=eff_kv) if is_fwht else make_prompt_cache(model)
        out_ids, ttft_s, tps = async_greedy_decode(model, ids, cache, tok.stop_ids, max_tokens=max_tokens)
        del cache
        ans = tok.decode(out_ids).strip()
        ok = grade_answer(ans, q["grader"])
        domain_hits[q["domain"]].append(1 if ok else 0)
        if tps > 0:
            tok_s_list.append(tps)
        ttft_list.append(ttft_s * 1000.0)
        records.append({
            "id": q["id"],
            "domain": q["domain"],
            "difficulty": q["difficulty"],
            "passed": ok,
            "answer": ans[:240],
        })

    logits_arr = np.stack(logits_rows, axis=0)
    if save_ref_logits is not None:
        save_ref_logits.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(save_ref_logits), logits_arr)

    if bundle_dir is None:
        kl: Optional[float] = 0.0
        top1: Optional[float] = 1.0
        kl_verified = True
    elif ref_logits_path is not None:
        if not ref_logits_path.exists():
            raise FileNotFoundError(f"Missing required BF16 reference logits: {ref_logits_path}")
        kl, top1 = _kl_top1(np.load(str(ref_logits_path)), logits_arr)
        kl_verified = True
    else:
        # Never default compressed bundle KL to 0.0 when BF16 reference logits are absent!
        kl = None
        top1 = None
        kl_verified = False

    snap_after = fast_snapshot()
    del model, signs; gc.collect(); mx.clear_cache()
    snap_unload = fast_snapshot()
    unload_delta = round(snap_unload["mlx_active_mb"] - snap_before["mlx_active_mb"], 2)

    per_domain = {
        d: {"passed": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
        for d, v in sorted(domain_hits.items())
    }
    total_pass = sum(r["passed"] for r in records)
    report = {
        "schema": "skalper-domain-eval-report/v1",
        "tier": tier,
        "profile": profile,
        "kv_mode": eff_kv,
        "model_dir": str(model_dir),
        "bundle_dir": str(bundle_dir) if bundle_dir else None,
        "disk_mb": disk_mb,
        "load_s": load_s,
        "total_passed": total_pass,
        "total_questions": len(records),
        "accuracy": round(total_pass / max(1, len(records)), 4),
        "kl_verified": kl_verified,
        "mean_kl": kl,
        "top1_match": top1,
        "median_tok_s": round(float(np.median(tok_s_list)), 1) if tok_s_list else 0.0,
        "median_ttft_ms": round(float(np.median(ttft_list)), 2) if ttft_list else 0.0,
        "am_peak_mb": snap_after["phys_footprint_peak_mb"],
        "mlx_peak_mb": snap_after["mlx_peak_mb"],
        "unload_delta_mb": unload_delta,
        "per_domain": per_domain,
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    kl_str = f"{kl:.4f}" if kl is not None else "UNVERIFIED"
    t1_str = f"{top1*100:.1f}%" if top1 is not None else "UNVERIFIED"
    print(
        f"[domain-eval {tier} | {profile}+{eff_kv}] score={total_pass}/{len(records)} ({report['accuracy']*100:.1f}%) | "
        f"KL={kl_str} t1={t1_str} | {report['median_tok_s']} tok/s | ttft={report['median_ttft_ms']}ms | "
        f"AM_pk={report['am_peak_mb']}MB | unload={unload_delta:+.2f}MB -> {out_json}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run standardized 51/102-question multi-domain evaluation across all 17 domains")
    ap.add_argument("--model", required=True)
    ap.add_argument("--bundle", default="", help="Optional .agx bundle (omit for untouched BF16 baseline)")
    ap.add_argument("--suite", choices=["core50", "full100"], default="core50")
    ap.add_argument("--kv-mode", choices=["auto", "bf16", "adaptive_k8v4", "adaptive_edge"], default="auto")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--ref-logits", default="", help="Path to BF16 reference .npy logits for exact KL/top-1")
    ap.add_argument("--save-ref-logits", default="", help="Save BF16 logits .npy for future bundle comparisons")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_domain_eval(
        model_dir=Path(args.model),
        bundle_dir=Path(args.bundle) if args.bundle else None,
        tier=args.suite,
        kv_mode=args.kv_mode,
        max_tokens=args.max_tokens,
        out_json=Path(args.out),
        ref_logits_path=Path(args.ref_logits) if args.ref_logits else None,
        save_ref_logits=Path(args.save_ref_logits) if args.save_ref_logits else None,
    )


if __name__ == "__main__":
    main()
