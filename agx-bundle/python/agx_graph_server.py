"""Public Standalone OpenAI-Compatible AGX Compression & Universal Adaptive Graph Server.

Drop-in local Apple Silicon MLX server for ANY editor or agent (OpenCode, Cursor, Windsurf,
Continue, Cline, Zed, Python OpenAI SDK) with ZERO external serving dependencies:
  - `GET  /healthz`             -> live macOS `proc_pid_rusage(V4)` + MLX Metal active/peak MB
  - `GET  /v1/models`           -> live discovery of `packed/*/manifest.json` `.agx` bundles
  - `POST /v1/chat/completions` -> JSON & live token-by-token SSE streaming + Universal Adaptive
                                   Graph Adapter (`[[G0]]` compression & streaming expansion)
                                   + `<think>` -> `reasoning_content` split + Fused Flash-Prefill
                                   + L1 RAM & L2 SSD Prefix Cache + optional Far-Prefix KV Pruning
  - `POST /v1/evict`            -> explicit `+0.00 MB` Metal eviction & wired-memory unpin
"""
from __future__ import annotations

import argparse
import hashlib
import queue
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
for p in (Path(__file__).resolve().parent, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agx_daemon import AGXDaemonState
from agx_decode import async_greedy_decode_stream
from agx_graph_server_http import (  # noqa: F401 (re-exported for callers & tests)
    ALLOWED_HOSTS,
    ContextLengthError,
    ThinkStreamSplitter,
    discover_agx_bundles,
    flush_stream_channels,
    is_loopback_host,
    make_handler,
    route_stream_piece,
)
from graph_adapter import AdaptiveGraphAdapter, StreamingGraphDecoder
from kv_pruner import prune_fwht_kv_cache
from prefix_kv import (
    load_prefix_kv_snapshot,
    make_kv_from_config,
    prefix_breakeven_tokens,
    prefix_cache_key,
    save_prefix_kv_snapshot,
)


class AGXGraphServerState:
    def __init__(
        self,
        packed_dir: Path,
        idle_evict_s: float = 120.0,
        max_context_tokens: int = 32768,
        l2_prefix_dir: Optional[Path] = None,
        max_l2_files: int = 6,
        kv_prune_trigger: int = 0,
        kv_prune_keep_far: int = 3072,
        kv_prune_local: int = 1024,
    ) -> None:
        self.packed_dir = packed_dir
        self.idle_evict_s = max(0.0, float(idle_evict_s))
        self.max_context_tokens = max(1024, int(max_context_tokens))
        self.l2_prefix_dir = l2_prefix_dir if l2_prefix_dir is not None else (ROOT / ".scratch" / "prefix_l2")
        self.max_l2_files = max(1, int(max_l2_files))
        self.kv_prune_trigger = max(0, int(kv_prune_trigger))
        self.kv_prune_keep_far = max(256, int(kv_prune_keep_far))
        self.kv_prune_local = max(256, int(kv_prune_local))
        self.daemon = AGXDaemonState()
        self.graph_adapter = AdaptiveGraphAdapter()
        self.last_used = time.monotonic()
        self._gpu_q: "queue.Queue[Tuple[Any, queue.Queue[Any]]]" = queue.Queue()
        self._gpu_thread = threading.Thread(target=self._gpu_loop, daemon=True, name="agx-graph-metal")
        self._gpu_thread.start()

    def _gpu_loop(self) -> None:
        while True:
            fn, reply_q = self._gpu_q.get()
            try:
                fn(reply_q)
            except Exception as e:
                reply_q.put(("error", e))

    def _run_on_gpu(self, fn):
        rq: "queue.Queue[Any]" = queue.Queue()
        self._gpu_q.put((lambda q: q.put(("ok", fn())), rq))
        kind, val = rq.get()
        if kind == "error":
            raise val
        return val

    def bundles(self) -> Dict[str, Tuple[str, str]]:
        return discover_agx_bundles(self.packed_dir)

    def _prune_l2_files(self) -> None:
        if not self.l2_prefix_dir.exists():
            return
        files = sorted(self.l2_prefix_dir.glob("*.safetensors"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[self.max_l2_files :]:
            try:
                old.unlink()
            except OSError:
                pass

    def stream_completion(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.6,
        top_p: float = 0.95,
        graph_mode: str = "auto",
        graph_report_out: Optional[Dict[str, Any]] = None,
    ):
        """Yield `(channel, text)` tuples where `channel` is `'reasoning'` or `'content'` (graph-expanded on answer only)."""
        eff_gmode = "bypass" if str(graph_mode).lower() in ("off", "bypass", "false", "0") else "auto"
        token_q: "queue.Queue[Any]" = queue.Queue()
        cancel_ev = threading.Event()

        def _worker(rq: "queue.Queue[Any]") -> None:
            self.last_used = time.monotonic()
            bmap = self.bundles()
            if model_id not in bmap:
                raise KeyError(f"Unknown local AGX model {model_id!r}; available: {sorted(bmap.keys())}")
            model_dir, bundle_dir = bmap[model_id]
            load_s, _hot, prev_unload = self.daemon.ensure_loaded(model_dir, bundle_dir)
            assert self.daemon.model is not None and self.daemon.tok is not None and self.daemon.signs is not None

            # Gate Adaptive Graph profitability strictly on ACTUAL formatted model tokens (not chars alone!)
            enc_msgs, g_table, g_rep = self.graph_adapter.encode_messages(
                messages,
                mode=eff_gmode,  # type: ignore[arg-type]
                token_counter=lambda ms: len(self.daemon.tok.format_messages(ms, enable_thinking=True)),
            )
            opens_think = (
                "<think>" in self.daemon.tok.chat_template
                or "z1" in self.daemon.tok.model_dir.name.lower()
                or "deepseek" in self.daemon.tok.model_dir.name.lower()
            )
            if graph_report_out is not None:
                graph_report_out.update({
                    "mode": g_rep.mode,
                    "char_compression_x": g_rep.compression_x,
                    "token_compression_x": g_rep.token_compression_x or 1.0,
                    "compression_x": g_rep.token_compression_x or g_rep.compression_x,
                    "raw_tokens": g_rep.raw_tokens,
                    "encoded_tokens": g_rep.encoded_tokens,
                    "symbols": g_rep.symbol_count,
                    "replacements": g_rep.replacements,
                    "opens_think": opens_think,
                })
            splitter = ThinkStreamSplitter(start_in_think=opens_think)
            g_decoder = StreamingGraphDecoder(g_table)

            ids = self.daemon.tok.format_messages(enc_msgs, enable_thinking=True)
            if len(ids) > self.max_context_tokens:
                raise ContextLengthError(
                    f"Prompt length {len(ids)} tokens exceeds AGX context limit {self.max_context_tokens}."
                )

            eff_max = max(1, min(int(max_tokens), 4096))
            eff_kv = str(self.daemon.rcfg.get("kv_mode", "adaptive_edge"))
            p_chunk = 512 if len(ids) > 1024 else int(self.daemon.rcfg.get("prefill_chunk", 128))
            rep_pen = 1.12 if temperature > 1e-4 else 1.05

            blk = max(64, int(self.daemon.rcfg.get("l2_prefix_block_tokens", 256)))
            min_hit = prefix_breakeven_tokens(0.002, 1200.0, min_floor=blk)
            man_p = Path(bundle_dir) / "manifest.json"
            man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest() if man_p.exists() else "noman"
            bid = f"{Path(bundle_dir).name}:{man_sha}:{eff_kv}"
            max_prefix_n = ((len(ids) - 1) // blk) * blk
            prefix_tier = "miss"
            cache = None
            hit_n = 0

            for cand_n in range(max_prefix_n, min_hit - 1, -blk):
                ck = prefix_cache_key(bid, ids[:cand_n])
                got = self.daemon.l1.get(ck)
                if got is not None:
                    cache, hit_n, prefix_tier = got, cand_n, f"L1_ram({cand_n})"
                    break

            if cache is None and self.l2_prefix_dir.exists():
                for cand_n in range(max_prefix_n, min_hit - 1, -blk):
                    ck = prefix_cache_key(bid, ids[:cand_n])
                    snap_p = self.l2_prefix_dir / f"{ck}.safetensors"
                    if snap_p.exists():
                        try:
                            t_l2 = time.perf_counter()
                            got_l2 = load_prefix_kv_snapshot(snap_p, self.daemon.signs, bid, ids[:cand_n])
                            self.daemon.l1.put(ck, got_l2)
                            cache, hit_n = got_l2, cand_n
                            prefix_tier = f"L2_ssd({cand_n},{round((time.perf_counter()-t_l2)*1000,1)}ms)"
                            break
                        except Exception:
                            pass

            store_n = 0
            if max_prefix_n >= min_hit:
                sys_msgs = [m for m in enc_msgs if str(m.get("role", "")).lower() == "system"]
                if sys_msgs:
                    sys_only = self.daemon.tok.format_messages(sys_msgs + [{"role": "user", "content": ""}])
                    store_n = (max(0, len(sys_only) - 16) // blk) * blk
                else:
                    store_n = max_prefix_n
                if store_n < min_hit:
                    store_n = max_prefix_n

            if cache is None:
                cache = make_kv_from_config(len(self.daemon.model.layers), self.daemon.signs, self.daemon.rcfg, kv_override=eff_kv)
                hit_n = 0

            if store_n >= min_hit and hit_n < store_n:
                for a in range(hit_n, store_n, p_chunk):
                    if cancel_ev.is_set():
                        del cache
                        mx.clear_cache()
                        rq.put(("done", None))
                        return
                    y = self.daemon.model(mx.array([ids[a : min(store_n, a + p_chunk)]]), cache=cache)
                    mx.eval(y)
                ck_store = prefix_cache_key(bid, ids[:store_n])
                self.daemon.l1.put(ck_store, cache)
                try:
                    self.l2_prefix_dir.mkdir(parents=True, exist_ok=True)
                    tmp_p = self.l2_prefix_dir / f".{ck_store}.tmp.safetensors"
                    save_prefix_kv_snapshot(cache, tmp_p, bid, ids[:store_n])
                    tmp_p.replace(self.l2_prefix_dir / f"{ck_store}.safetensors")
                    self._prune_l2_files()
                except Exception:
                    pass
                hit_n = store_n

            rem_ids = ids[hit_n:]

            prune_meta: Dict[str, object] = {"pruned": False}
            if self.kv_prune_trigger > 0 and cache and cache[0].body_len > self.kv_prune_trigger:
                prune_meta = prune_fwht_kv_cache(
                    cache,
                    keep_far_tokens=self.kv_prune_keep_far,
                    local_window=self.kv_prune_local,
                    min_prune_trigger=self.kv_prune_trigger,
                )

            print(
                f"[agx-graph-serve] START model={model_id} prompt_tokens={len(ids)} rem={len(rem_ids)} "
                f"prefix={prefix_tier} graph={g_rep.mode}({g_rep.compression_x}x,syms={g_rep.symbol_count}) "
                f"kv_pruned={prune_meta.get('pruned')} load={load_s:.2f}s prev_unload={prev_unload:+.2f}MB",
                file=sys.stderr,
                flush=True,
            )
            emitted_ids: List[int] = []
            prev_text = ""
            ttft_s = 0.0
            t_dec0: Optional[float] = None
            try:
                for tok_id, first_ttft in async_greedy_decode_stream(
                    self.daemon.model,
                    rem_ids,
                    cache,
                    stop_ids=self.daemon.tok.stop_ids,
                    max_tokens=eff_max,
                    prefill_chunk=p_chunk,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=rep_pen,
                ):
                    if cancel_ev.is_set():
                        break
                    if t_dec0 is None:
                        ttft_s = first_ttft
                        t_dec0 = time.perf_counter()
                    emitted_ids.append(tok_id)
                    full_text = self.daemon.tok.decode(emitted_ids)
                    if full_text.endswith("\ufffd"):
                        continue
                    delta = full_text[len(prev_text) :]
                    if delta:
                        prev_text = full_text
                        for event in route_stream_piece(delta, splitter, g_decoder):
                            rq.put(("token", event))
                for event in flush_stream_channels(splitter, g_decoder):
                    rq.put(("token", event))
                rq.put(("done", None))
            finally:
                del cache
                mx.clear_cache()
                dec_s = (time.perf_counter() - t_dec0) if t_dec0 is not None else 0.0
                steady = max(0, len(emitted_ids) - 1)
                tok_s = round(steady / max(1e-5, dec_s), 1) if steady > 0 else 0.0
                self.last_used = time.monotonic()
                print(
                    f"[agx-graph-serve] DONE model={model_id} gen_tokens={len(emitted_ids)} "
                    f"prefix={prefix_tier} graph_expanded={g_decoder.expanded_count} ttft={ttft_s*1000:.1f}ms tok/s={tok_s}",
                    file=sys.stderr,
                    flush=True,
                )

        self._gpu_q.put((_worker, token_q))
        try:
            while True:
                kind, val = token_q.get()
                if kind == "token":
                    yield val
                elif kind == "done":
                    break
                elif kind == "error":
                    raise val
        finally:
            cancel_ev.set()

    def evict_now(self) -> float:
        return float(self._run_on_gpu(self.daemon.evict))

    def maybe_idle_evict(self) -> None:
        if self.idle_evict_s > 0 and self.daemon.model is not None and (time.monotonic() - self.last_used) >= self.idle_evict_s:
            def _do() -> None:
                if self.daemon.model is not None and (time.monotonic() - self.last_used) >= self.idle_evict_s:
                    self.daemon.evict()
            self._run_on_gpu(_do)


class _ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone OpenAI-compatible AGX Compression + Universal Adaptive Graph Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11435)
    ap.add_argument("--packed-dir", default=str(ROOT / "packed"))
    ap.add_argument("--l2-prefix-dir", default=str(ROOT / ".scratch" / "prefix_l2"))
    ap.add_argument("--idle-evict-s", type=float, default=120.0)
    ap.add_argument("--max-context-tokens", type=int, default=32768)
    ap.add_argument("--kv-prune-trigger", type=int, default=0, help="Optional far-prefix KV prune threshold (0=off, e.g. 6144)")
    ap.add_argument("--kv-prune-keep-far", type=int, default=3072)
    ap.add_argument("--kv-prune-local", type=int, default=1024)
    args = ap.parse_args()

    state = AGXGraphServerState(
        Path(args.packed_dir),
        idle_evict_s=args.idle_evict_s,
        max_context_tokens=args.max_context_tokens,
        l2_prefix_dir=Path(args.l2_prefix_dir),
        kv_prune_trigger=args.kv_prune_trigger,
        kv_prune_keep_far=args.kv_prune_keep_far,
        kv_prune_local=args.kv_prune_local,
    )
    srv = _ReusableServer((args.host, args.port), make_handler(state))

    def _watchdog() -> None:
        while True:
            time.sleep(10.0)
            state.maybe_idle_evict()

    threading.Thread(target=_watchdog, daemon=True).start()
    print(f"[agx-graph-serve] listening on http://{args.host}:{args.port}/v1 (bundles={sorted(state.bundles())})", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
