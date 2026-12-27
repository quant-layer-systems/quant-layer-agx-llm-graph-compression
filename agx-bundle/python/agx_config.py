"""Closed-World Research-Calibrated Config Resolver for `.agx` Bundles.

Inspects any HuggingFace `model_dir/config.json` (model_type, layers, hidden_size, vocab,
experts) + host RAM, validates `profiles/registry.json` under strict closed-world schema rules
(unknown keys fail typed `ValueError`), and resolves the optimal runtime & packing profile for
each model family and parameter size — honestly surfacing `VERIFIED` vs `UNVERIFIED_CANDIDATE`.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_REGISTRY = Path(__file__).resolve().parents[1] / "profiles" / "registry.json"
DEFAULT_MODEL_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config" / "model-config"

ALLOWED_TOP_KEYS: Set[str] = {"schema", "strict_gate", "defaults", "profiles"}
ALLOWED_MODEL_FILE_KEYS: Set[str] = {
    "schema", "model_name", "hardware_slug", "profile_id", "goal", "calibration_status",
    "model_spec", "verified_on", "strict_gate", "config",
}
ALLOWED_GATE_KEYS: Set[str] = {"max_kl", "max_ppl_x", "require_needle_2k", "max_unload_delta_mb"}
ALLOWED_MODEL_SPEC_KEYS: Set[str] = {
    "model_dir", "model_type", "family", "architecture", "n_layers",
    "hidden_size", "head_dim", "n_kv_heads", "n_experts", "est_params_b", "disk_safetensors_gb",
}
ALLOWED_VERIFIED_ON_KEYS: Set[str] = {
    "model", "hardware", "bf16_reference", "disk_mb", "ratio_vs_bf16",
    "am_peak_mb", "mlx_peak_mb", "kv_2k_mb", "decode_tok_s_async", "ttft_ms",
    "kl_16_calib", "top1_16_calib", "kl_45_strict", "kl_102_full100",
    "top1_102", "top1_102_full100", "strict50_score", "full100_score",
    "ppl_x_5win", "needle_2k_ok", "unload_delta_mb", "notes",
}
ALLOWED_PROFILE_KEYS: Set[str] = {
    "id", "family", "architecture", "param_b_range", "goal",
    "calibration_status", "verified_on", "calibration_candidates", "config",
}
ALLOWED_CFG_KEYS: Set[str] = {
    "weight_profile", "front_q6_fraction", "group_size", "kv_mode",
    "edge_layers", "edge_kv_bits", "mid_kv_bits", "sink_tokens",
    "compress_after", "prefill_chunk", "async_pipeline", "spec_lookup",
    "l1_prefix_entries", "l2_prefix_block_tokens", "mlx_cache_limit_mb", "evict_file_cache",
}
VALID_WEIGHT_PROFILES: Set[str] = {
    "zsinq_q6", "zsinq_mix", "zsinq_q5", "fsinq_q6", "sinq_q6", "sinq_q5",
    "apple_q6", "apple_mix", "apple_q5", "sinq_mix_q6_q5",
}
VALID_KV_MODES: Set[str] = {"bf16", "adaptive_k8v4", "adaptive_edge"}


def _check_closed(obj: Dict[str, Any], allowed: Set[str], ctx: str) -> None:
    extra = set(obj.keys()) - allowed
    if extra:
        raise ValueError(f"invalid_schema: unknown keys in {ctx}: {sorted(extra)}")


def validate_config_block(cfg: Dict[str, Any], ctx: str = "config") -> Dict[str, Any]:
    _check_closed(cfg, ALLOWED_CFG_KEYS, ctx)
    if cfg.get("weight_profile") not in VALID_WEIGHT_PROFILES:
        raise ValueError(f"invalid_schema: unsupported weight_profile {cfg.get('weight_profile')!r} in {ctx}")
    if cfg.get("kv_mode") not in VALID_KV_MODES:
        raise ValueError(f"invalid_schema: unsupported kv_mode {cfg.get('kv_mode')!r} in {ctx}")
    for key in ("edge_kv_bits", "mid_kv_bits"):
        vals = cfg.get(key)
        if not (isinstance(vals, list) and len(vals) == 3 and all(isinstance(x, int) and x > 0 for x in vals)):
            raise ValueError(f"invalid_schema: {key} must be [k_bits, v_bits, group_size] in {ctx}")
    return cfg


def load_registry(path: Path = DEFAULT_REGISTRY) -> Dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("invalid_schema: registry root must be JSON object")
    _check_closed(data, ALLOWED_TOP_KEYS, "registry")
    if data.get("schema") != "agx-profile-registry/v1":
        raise ValueError(f"invalid_schema: unsupported registry schema {data.get('schema')!r}")
    _check_closed(data["strict_gate"], ALLOWED_GATE_KEYS, "strict_gate")
    validate_config_block(data["defaults"], "defaults")
    for idx, prof in enumerate(data["profiles"]):
        _check_closed(prof, ALLOWED_PROFILE_KEYS, f"profiles[{idx}]")
        if prof.get("calibration_status") not in ("VERIFIED", "UNVERIFIED_CANDIDATE"):
            raise ValueError(f"invalid_schema: bad calibration_status in profiles[{idx}]")
        validate_config_block(prof["config"], f"profiles[{idx}].config")
    return data


def normalize_family(model_type: str) -> str:
    mt = model_type.lower().strip()
    if mt.startswith("qwen3"):
        return "qwen3"
    if mt.startswith("qwen2"):
        return "qwen2"
    if "llama" in mt or "mistral" in mt:
        return "llama"
    if "deepseek" in mt:
        return "deepseek"
    if "gemma" in mt:
        return "gemma"
    if "glm" in mt or "chatglm" in mt:
        return "glm"
    return mt or "unknown"


def inspect_hf_model(model_dir: Path) -> Dict[str, Any]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing HuggingFace config.json in {model_dir}")
    raw = json.loads(cfg_path.read_text())
    tc = raw.get("text_config", raw) if isinstance(raw.get("text_config"), dict) else raw
    mtype = str(raw.get("model_type") or tc.get("model_type") or "unknown")
    family = normalize_family(mtype)
    n_layers = int(tc.get("num_hidden_layers", 0))
    hidden = int(tc.get("hidden_size", 0))
    inter = int(tc.get("intermediate_size", hidden * 3))
    vocab = int(tc.get("vocab_size", 0))
    n_heads = int(tc.get("num_attention_heads", 1))
    n_kv = int(tc.get("num_key_value_heads", n_heads))
    head_dim = int(tc.get("head_dim", hidden // max(1, n_heads)))
    n_experts = int(tc.get("num_local_experts", tc.get("n_routed_experts", 0)) or 0)
    arch = "moe" if n_experts > 1 else "dense"
    tied = bool(tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)))

    # Analytical parameter estimate (billions) without loading a single tensor into RAM!
    attn_p = hidden * (n_heads * head_dim + 2 * n_kv * head_dim + n_heads * head_dim)
    mlp_p = (3 * hidden * inter) * (n_experts if n_experts > 1 else 1)
    emb_p = vocab * hidden * (1 if tied else 2)
    est_params_b = round((n_layers * (attn_p + mlp_p) + emb_p) / 1e9, 3)

    # Also read exact disk safetensors bytes if present
    disk_gb = round(sum(p.stat().st_size for p in model_dir.glob("*.safetensors")) / 1e9, 2)
    return {
        "model_dir": str(model_dir),
        "model_type": mtype,
        "family": family,
        "architecture": arch,
        "n_layers": n_layers,
        "hidden_size": hidden,
        "head_dim": head_dim,
        "n_kv_heads": n_kv,
        "n_experts": n_experts,
        "est_params_b": est_params_b,
        "disk_safetensors_gb": disk_gb,
    }


def host_ram_gb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return round(int(out) / (1024**3), 1)
    except Exception:
        return 16.0


def detect_hardware_slug() -> str:
    """Auto-detect canonical Apple Silicon chip+RAM slug (e.g. 'apple-m1-pro-16gb', 'apple-m4-max-64gb')."""
    ram_i = max(1, int(round(host_ram_gb())))
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip().lower()
        brand_slug = re.sub(r"[^a-z0-9]+", "-", brand).strip("-") or "apple-silicon"
    except Exception:
        brand_slug = "apple-silicon"
    return f"{brand_slug}-{ram_i}gb"


def load_model_config_file(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"invalid_schema: {path} must be a JSON object")
    _check_closed(data, ALLOWED_MODEL_FILE_KEYS, str(path))
    if data.get("schema") != "agx-model-config/v1":
        raise ValueError(f"invalid_schema: unsupported model config schema {data.get('schema')!r}")
    if data.get("calibration_status") not in ("VERIFIED", "UNVERIFIED_CANDIDATE"):
        raise ValueError(f"invalid_schema: bad calibration_status in {path}")
    if isinstance(data.get("model_spec"), dict):
        _check_closed(data["model_spec"], ALLOWED_MODEL_SPEC_KEYS, f"{path}.model_spec")
    if isinstance(data.get("strict_gate"), dict):
        _check_closed(data["strict_gate"], ALLOWED_GATE_KEYS, f"{path}.strict_gate")
    if isinstance(data.get("verified_on"), dict):
        _check_closed(data["verified_on"], ALLOWED_VERIFIED_ON_KEYS, f"{path}.verified_on")
    validate_config_block(data["config"], f"{path}.config")
    return data


def resolve_model_config(
    model_dir: Path,
    goal: str = "balanced",
    registry_path: Path = DEFAULT_REGISTRY,
    model_config_dir: Path = DEFAULT_MODEL_CONFIG_DIR,
    hardware_slug: Optional[str] = None,
) -> Dict[str, Any]:
    reg = load_registry(registry_path)
    spec = inspect_hf_model(model_dir)
    ram_gb = host_ram_gb()
    hw_slug = hardware_slug or detect_hardware_slug()
    est_b = float(spec["est_params_b"])
    fam = str(spec["family"])
    arch = str(spec["architecture"])

    # 1. Hardware-tier exact config (`config/model-config/<hw_slug>/<model>.json`) -> 2. Universal fallback (`config/model-config/<model>.json`)!
    slug = model_dir.name
    hw_dir = model_config_dir / hw_slug
    exact_candidates: List[Path] = []
    if goal != "balanced":
        exact_candidates.extend([hw_dir / f"{slug}.{goal}.json", model_config_dir / f"{slug}.{goal}.json"])
    exact_candidates.extend([hw_dir / f"{slug}.json", model_config_dir / f"{slug}.json"])
    for exact_p in exact_candidates:
        if exact_p.exists():
            mc = load_model_config_file(exact_p)
            if mc.get("goal", "balanced") == goal:
                cfg = dict(mc["config"])
                if int(spec.get("n_kv_heads", 8)) <= 2 and cfg.get("kv_mode") == "adaptive_edge":
                    cfg["kv_mode"] = "adaptive_k8v4"
                est_packed_gb = est_b * 0.72
                # Auto-scale RAM-sensitive knobs if a universal fallback is running on a much bigger/smaller Mac
                if exact_p.parent == model_config_dir and ram_gb >= 48.0:
                    cfg["mlx_cache_limit_mb"] = max(int(cfg.get("mlx_cache_limit_mb", 256)), 1024)
                    cfg["l1_prefix_entries"] = max(int(cfg.get("l1_prefix_entries", 4)), 8)
                return {
                    "schema": "agx-resolved-config/v1",
                    "profile_id": mc["profile_id"],
                    "hardware_slug": hw_slug,
                    "source_config": str(exact_p),
                    "goal": goal,
                    "calibration_status": mc["calibration_status"],
                    "host_ram_gb": ram_gb,
                    "est_packed_gb": round(est_packed_gb, 2),
                    "model_spec": spec,
                    "strict_gate": reg["strict_gate"],
                    "calibration_candidates": [cfg["weight_profile"]],
                    "config": cfg,
                }

    best: Optional[Tuple[int, Dict[str, Any]]] = None
    for prof in reg["profiles"]:
        lo, hi = prof["param_b_range"]
        if not (lo <= est_b <= hi):
            continue
        if prof["architecture"] != arch:
            continue
        pfam = prof["family"]
        if pfam != "*" and pfam != fam:
            continue
        score = 0
        if pfam == fam:
            score += 4
        if prof["goal"] == goal:
            score += 2
        if prof["calibration_status"] == "VERIFIED":
            score += 1
        if best is None or score > best[0]:
            best = (score, prof)

    if best is not None:
        matched = best[1]
        cfg = dict(matched["config"])
        pid = matched["id"]
        status = matched["calibration_status"]
        cands = list(matched.get("calibration_candidates", [cfg["weight_profile"]]))
    else:
        cfg = dict(reg["defaults"])
        pid = "registry-default-fallback"
        status = "UNVERIFIED_CANDIDATE"
        cands = ["zsinq_q6", "zsinq_mix", "apple_q6", "apple_mix", "fsinq_q6"]

    # Empirical Law #2 (Extreme-GQA KV Protection):
    # Models with <= 2 KV heads (e.g. DeepSeek-1.5B, GLM-Z1-9B) rely heavily on every Key bit;
    # keep full 8-bit Keys (`adaptive_k8v4`) instead of middle-layer K6 to preserve 2K needle recall!
    if int(spec.get("n_kv_heads", 8)) <= 2 and cfg.get("kv_mode") == "adaptive_edge":
        cfg["kv_mode"] = "adaptive_k8v4"

    # Hardware-aware safety adjustment: keep MLX cache tight when model > 40% of host RAM
    est_packed_gb = est_b * 0.72  # ~5.75 bpw effective
    if est_packed_gb > (ram_gb * 0.40):
        cfg["mlx_cache_limit_mb"] = min(int(cfg["mlx_cache_limit_mb"]), 128)
        cfg["l1_prefix_entries"] = min(int(cfg["l1_prefix_entries"]), 1)

    return {
        "schema": "agx-resolved-config/v1",
        "profile_id": pid,
        "hardware_slug": hw_slug,
        "goal": goal,
        "calibration_status": status,
        "host_ram_gb": ram_gb,
        "est_packed_gb": round(est_packed_gb, 2),
        "model_spec": spec,
        "strict_gate": reg["strict_gate"],
        "calibration_candidates": cands,
        "config": cfg,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Resolve optimal research-calibrated .agx config for any HF model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--goal", choices=["balanced", "max_fidelity"], default="balanced")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    args = ap.parse_args()
    res = resolve_model_config(Path(args.model), goal=args.goal, registry_path=Path(args.registry))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
