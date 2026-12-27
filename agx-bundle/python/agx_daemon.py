"""Persistent Framed AGX Daemon Worker (Stdio Pipe OR Warm Local Unix Socket).

Ultra-low-latency execution layer combining:
  - Length-prefixed `u32` LE JSON framing over stdio OR `--socket <path>` Unix domain socket
  - Pure-Rust `FastAGXTokenizer` (zero `AutoTokenizer` load penalty)
  - 0.16ms macOS kernel `proc_pid_rusage(V4)` Activity Monitor telemetry (`883x` faster than `footprint -p`)
  - Config-driven runtime (`kv_mode="auto"` reads embedded `runtime_config` from bundle `manifest.json`)
  - Hot same-bundle residency (`load_s = 0.00s`) + verified `+0.00 MB` Metal delta hot-swap (`0.11s`)
  - Tiered L1 RAM + L2 SSD compressed KV prefix cache + device-resident double-buffered async Metal decode
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

ROOT = Path(__file__).resolve().parents[2]
for p in (Path(__file__).resolve().parent, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agx_decode import async_greedy_decode
from agx_telemetry import fast_snapshot, pin_metal_working_set, unpin_metal_working_set
from agx_tokenizer import FastAGXTokenizer
from agx_worker import load_agx_bundle
from exp3.graph_surgery import _greedy_q6_surgered
from exp3.protocol import HumanGraphAdapter
from prefix_kv import (
    L1PrefixStore,
    load_prefix_kv_snapshot,
    make_kv_from_config,
    make_rht_signs,
    prefix_breakeven_tokens,
    prefix_cache_key,
    save_prefix_kv_snapshot,
)

MAX_FRAME_BYTES = 64 << 20


def read_frame(stream) -> Optional[Dict[str, object]]:
    hdr = stream.read(4)
    if not hdr:
        return None
    if len(hdr) < 4:
        raise EOFError("Truncated frame header")
    (length,) = struct.unpack("<I", hdr)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"Frame length {length} exceeds {MAX_FRAME_BYTES}")
    body = stream.read(length)
    if len(body) < length:
        raise EOFError("Truncated frame payload")
    return json.loads(body.decode("utf-8"))


def write_frame(stream, obj: Dict[str, object]) -> None:
    raw = json.dumps(obj).encode("utf-8")
    stream.write(struct.pack("<I", len(raw)))
    stream.write(raw)
    stream.flush()


class AGXDaemonState:
    def __init__(self) -> None:
        self.key: Optional[Tuple[str, str]] = None
        self.model = None
        self.man: Dict[str, object] = {}
        self.rcfg: Dict[str, object] = {}
        self.tok: Optional[FastAGXTokenizer] = None
        self.tok_dir: Optional[str] = None
        self.signs: Optional[mx.array] = None
        self.l1 = L1PrefixStore(max_entries=4)
        self.baseline_mlx_mb = float(mx.get_active_memory()) / 1e6

    def evict(self) -> float:
        self.l1.clear()
        self.model = None
        self.signs = None
        self.key = None
        self.man = {}
        self.rcfg = {}
        gc.collect()
        mx.clear_cache()
        unpin_metal_working_set()
        after_mb = float(mx.get_active_memory()) / 1e6
        return round(after_mb - self.baseline_mlx_mb, 2)

    def ensure_loaded(self, model_dir: str, bundle_dir: str) -> Tuple[float, bool, float]:
        want = (model_dir, bundle_dir)
        if self.key == want and self.model is not None:
            return 0.0, True, 0.0
        unload_delta = self.evict() if self.model is not None else 0.0
        pin_metal_working_set(0.85)
        t0 = time.perf_counter()
        if self.tok is None or self.tok_dir != model_dir:
            self.tok = FastAGXTokenizer(Path(model_dir))
            self.tok_dir = model_dir
        self.model, self.man = load_agx_bundle(Path(model_dir), Path(bundle_dir))
        self.rcfg = dict(self.man.get("runtime_config") or {})
        mx.set_cache_limit(int(self.rcfg.get("mlx_cache_limit_mb", 256)) << 20)
        self.l1.max_entries = max(1, int(self.rcfg.get("l1_prefix_entries", 4)))
        hd = getattr(self.model.args, "head_dim", self.model.args.hidden_size // self.model.args.num_attention_heads)
        self.signs = make_rht_signs(hd, seed=42)
        mx.eval(self.signs)
        self.key = want
        return round(time.perf_counter() - t0, 3), False, unload_delta

    def run_stage(self, req: Dict[str, object]) -> Dict[str, object]:
        model_dir = str(req["model_dir"])
        bundle_dir = str(req["bundle_dir"])
        req_kv = str(req.get("kv_mode", "auto"))
        overlay = str(req.get("overlay") or "")
        prefix_dir = str(req.get("prefix_cache_dir") or "")
        prompt = str(req["prompt"])
        max_tokens = int(req.get("max_tokens", 160))

        mx.reset_peak_memory()
        load_s, hot_hit, prev_unload_delta = self.ensure_loaded(model_dir, bundle_dir)
        assert self.tok is not None and self.signs is not None
        eff_kv = str(self.rcfg.get("kv_mode", "adaptive_edge")) if req_kv == "auto" else req_kv
        snap_loaded = fast_snapshot()

        graph_meta: Dict[str, object] = {"graph_mode": False, "hot_bundle_hit": hot_hit, "kv_mode": eff_kv}
        use_graph = False
        if overlay and Path(overlay).exists():
            adapter = HumanGraphAdapter()
            g_ids, g_meta = adapter.human_to_tokens(self.tok, prompt)
            use_graph = (int(g_meta["graph_hits"]) > 0) or ("[GRAPH_OUT]" in prompt)  # type: ignore[arg-type]
            if use_graph:
                ov_params = {k: v.astype(mx.float32) for k, v in mx.load(overlay).items()}
                t0 = time.perf_counter()
                gen = _greedy_q6_surgered(self.model, ov_params, g_ids, max_toks=max_tokens, graph_mode=True)
                gen_s = time.perf_counter() - t0
                answer, n_exp = adapter.tokens_to_human(self.tok, gen)
                answer = answer.strip()
                kv_mb = 0.0
                tok_s = round(len(gen) / max(1e-4, gen_s), 1)
                graph_meta = {
                    "graph_mode": True,
                    "hot_bundle_hit": hot_hit,
                    "kv_mode": eff_kv,
                    **g_meta,
                    "expanded_out_nodes": n_exp,
                    "ttft_ms": round(gen_s * 1000.0, 2),
                }
                del ov_params

        if not use_graph:
            ids = self.tok.format_chat_ids(prompt)
            is_fwht = eff_kv in ("adaptive_k8v4", "adaptive_edge")
            prefix_tier = "miss"
            if is_fwht:
                blk = max(64, int(self.rcfg.get("l2_prefix_block_tokens", 256)))
                min_hit = prefix_breakeven_tokens(0.002, 1200.0, min_floor=blk)
                prefix_n = (len(ids) // blk) * blk
                bid = f"{Path(bundle_dir).name}:{eff_kv}"
                pkey = prefix_cache_key(bid, ids[:prefix_n]) if (prefix_n >= min_hit and prefix_n < len(ids)) else None
                cache = self.l1.get(pkey) if pkey else None
                if cache is not None:
                    prefix_tier = "L1_ram"
                    rem_ids = ids[prefix_n:]
                elif pkey and prefix_dir and (Path(prefix_dir) / f"{pkey}.safetensors").exists():
                    cache = load_prefix_kv_snapshot(Path(prefix_dir) / f"{pkey}.safetensors", self.signs, bid, ids[:prefix_n])
                    self.l1.put(pkey, cache)
                    prefix_tier = "L2_ssd"
                    rem_ids = ids[prefix_n:]
                else:
                    cache = make_kv_from_config(len(self.model.layers), self.signs, self.rcfg, kv_override=eff_kv)
                    rem_ids = ids
                    if pkey:
                        for a in range(0, prefix_n, 128):
                            y = self.model(mx.array([ids[a : a + 128]]), cache=cache); mx.eval(y)
                        self.l1.put(pkey, cache)
                        if prefix_dir:
                            save_prefix_kv_snapshot(cache, Path(prefix_dir) / f"{pkey}.safetensors", bid, ids[:prefix_n])
                        rem_ids = ids[prefix_n:]
            else:
                cache = make_prompt_cache(self.model)
                rem_ids = ids

            out_toks, ttft_s, tok_s = async_greedy_decode(
                self.model,
                rem_ids,
                cache,
                stop_ids=self.tok.stop_ids,
                max_tokens=max_tokens,
                prefill_chunk=int(self.rcfg.get("prefill_chunk", 128)) if is_fwht else 4096,
            )
            kv_mb = (
                sum(c.nbytes for c in cache) / 1e6
                if is_fwht
                else sum(int(c.keys[:, :, : c.offset, :].nbytes + c.values[:, :, : c.offset, :].nbytes) for c in cache) / 1e6
            )
            graph_meta["prefix_cache_tier"] = prefix_tier
            graph_meta["ttft_ms"] = round(ttft_s * 1000.0, 2)
            answer = self.tok.decode(out_toks).strip()
            del cache

        snap_after = fast_snapshot()
        mx.clear_cache()
        payload = {
            "profile": self.man.get("profile", "unknown"),
            "bundle_mb": round(int(self.man.get("packed_bytes", 0)) / 1e6, 2),
            "load_s": load_s,
            "decode_tok_s": tok_s,
            "kv_real_mb": round(kv_mb, 2),
            "am_mem_loaded_mb": snap_loaded["phys_footprint_mb"],
            "am_mem_peak_mb": snap_after["phys_footprint_peak_mb"],
            "mlx_peak_mb": snap_after["mlx_peak_mb"],
            "post_unload_mlx_delta_mb": prev_unload_delta,
            "graph_meta": graph_meta,
            "response": answer,
        }
        print(
            f"  [daemon {payload['profile']}] {payload['bundle_mb']}MB | hot={hot_hit} | load={load_s:.2f}s | "
            f"AM_pk={payload['am_mem_peak_mb']}MB | MLX_pk={payload['mlx_peak_mb']}MB | {tok_s} tok/s | "
            f"ttft={graph_meta.get('ttft_ms', 0)}ms | graph={graph_meta['graph_mode']} | prev_unload={prev_unload_delta:+.2f}MB",
            file=sys.stderr,
            flush=True,
        )
        return payload


def _handle_stream(state: AGXDaemonState, rstream, wstream) -> bool:
    """Process frames on one connection; returns True if daemon should shut down completely."""
    while True:
        req = read_frame(rstream)
        if req is None:
            return False
        op = req.get("op")
        if op == "run":
            res = state.run_stage(req)
            write_frame(wstream, {"ok": True, "worker": res})
        elif op == "evict":
            delta = state.evict()
            write_frame(wstream, {"ok": True, "post_unload_mlx_delta_mb": delta})
        elif op == "ping":
            write_frame(wstream, {"ok": True, "loaded": state.key is not None, "mlx_active_mb": fast_snapshot()["mlx_active_mb"]})
        elif op == "shutdown":
            delta = state.evict()
            write_frame(wstream, {"ok": True, "post_unload_mlx_delta_mb": delta})
            return True
        else:
            write_frame(wstream, {"ok": False, "error": f"Unknown op: {op}"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", default="", help="Optional Unix domain socket path for warm server mode")
    args = ap.parse_args()

    mx.set_cache_limit(256 << 20)
    state = AGXDaemonState()
    if not args.socket:
        _handle_stream(state, sys.stdin.buffer, sys.stdout.buffer)
        return

    sock_path = Path(args.socket)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(8)
    print(f"[agx-daemon] listening on unix://{sock_path}", file=sys.stderr, flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                rf = conn.makefile("rb")
                wf = conn.makefile("wb")
                stop = _handle_stream(state, rf, wf)
                rf.close(); wf.close()
                if stop:
                    break
    finally:
        srv.close()
        if sock_path.exists():
            sock_path.unlink()


if __name__ == "__main__":
    main()
