"""HTTP Handler, Loopback Security Guard, Bundle Discovery & `<think>` Splitter for Public AGX Graph Server."""
from __future__ import annotations

import json
import sys
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agx_telemetry import fast_snapshot

ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]", "host.docker.internal"}


def is_loopback_host(host_header: str) -> bool:
    if not host_header:
        return False
    h = host_header.strip().lower()
    if h.startswith("[::1]"):
        return True
    return h.split(":")[0] in ALLOWED_HOSTS


def discover_agx_bundles(packed_dir: Path) -> Dict[str, Tuple[str, str]]:
    """Scan `packed/*/manifest.json` -> map `model_id -> (source_model_dir, bundle_dir)`."""
    out: Dict[str, Tuple[str, str]] = {}
    if not packed_dir.exists():
        return out
    for man_p in sorted(packed_dir.glob("*/manifest.json")):
        try:
            man = json.loads(man_p.read_text())
            src = str(man.get("source_model", ""))
            if src and Path(src).exists():
                out[man_p.parent.name] = (src, str(man_p.parent))
        except Exception:
            continue
    return out


class ThinkStreamSplitter:
    """Chunk-boundary-safe splitter routing `<think>...</think>` into OpenAI `reasoning_content`."""

    def __init__(self, start_in_think: bool = False) -> None:
        self.in_think = start_in_think
        self._buf = ""

    def feed(self, piece: str) -> List[Tuple[str, str]]:
        self._buf += piece
        out: List[Tuple[str, str]] = []
        while self._buf:
            tag = "</think>" if self.in_think else "<think>"
            kind = "reasoning" if self.in_think else "content"
            idx = self._buf.find(tag)
            if idx != -1:
                if idx > 0:
                    out.append((kind, self._buf[:idx]))
                self._buf = self._buf[idx + len(tag) :]
                self.in_think = not self.in_think
                continue
            hold = 0
            for n in range(min(len(tag) - 1, len(self._buf)), 0, -1):
                if tag.startswith(self._buf[-n:]):
                    hold = n
                    break
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                out.append((kind, self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            break
        return out

    def flush(self) -> List[Tuple[str, str]]:
        if not self._buf:
            return []
        kind = "reasoning" if self.in_think else "content"
        rem = self._buf
        self._buf = ""
        return [(kind, rem)]


class ContextLengthError(ValueError):
    """Raised cleanly when prompt exceeds configured local Apple Silicon context budget."""


def route_stream_piece(piece: str, splitter: ThinkStreamSplitter, decoder: Any) -> List[Tuple[str, str]]:
    """Production channel router: split `<think>` FIRST, expand graph aliases on answer channel ONLY."""
    out: List[Tuple[str, str]] = []
    for ch_kind, ch_txt in splitter.feed(piece):
        if ch_kind == "reasoning":
            out.append(("reasoning", ch_txt))
        else:
            exp = decoder.feed(ch_txt)
            if exp:
                out.append(("content", exp))
    return out


def flush_stream_channels(splitter: ThinkStreamSplitter, decoder: Any) -> List[Tuple[str, str]]:
    """Flush remaining splitter and answer-channel graph decoder buffers cleanly at end-of-stream."""
    out: List[Tuple[str, str]] = []
    for ch_kind, ch_txt in splitter.flush():
        if ch_kind == "reasoning":
            out.append(("reasoning", ch_txt))
        else:
            exp = decoder.feed(ch_txt)
            if exp:
                out.append(("content", exp))
    tail = decoder.flush()
    if tail:
        out.append(("content", tail))
    return out


def make_handler(state: Any):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print("[agx-graph-serve] " + (fmt % args), file=sys.stderr, flush=True)

        def _guard_host(self) -> bool:
            if not is_loopback_host(self.headers.get("Host", "")):
                self._send_json(403, {"error": {"message": "Loopback Host header required"}})
                return False
            return True

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._guard_host():
                return
            if self.path == "/healthz":
                self._send_json(200, {
                    "ok": True,
                    "loaded": state.daemon.key[1] if state.daemon.key else None,
                    "models_count": len(state.bundles()),
                    **fast_snapshot(),
                })
                return
            if self.path == "/v1/models":
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": m, "object": "model", "created": now, "owned_by": "agx"} for m in sorted(state.bundles())],
                })
                return
            self._send_json(404, {"error": {"message": f"Unknown route: {self.path}"}})

        def do_POST(self) -> None:
            if not self._guard_host():
                return
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            if self.path == "/v1/evict":
                self._send_json(200, {"ok": True, "post_unload_mlx_delta_mb": state.evict_now()})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown route: {self.path}"}})
                return

            model_id = str(body.get("model", ""))
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
            temp_raw = body.get("temperature")
            temperature = 0.6 if temp_raw is None else max(0.0, float(temp_raw))
            top_p = float(body.get("top_p", 0.95))
            graph_mode = str(body.get("agx_graph_mode", self.headers.get("X-AGX-Graph-Mode", "auto")))
            stream = bool(body.get("stream", False))
            cid = f"chatcmpl-agx-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            g_meta: Dict[str, Any] = {}

            gen = state.stream_completion(
                model_id, messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                graph_mode=graph_mode, graph_report_out=g_meta,
            )
            try:
                first_piece = next(gen, None)
            except KeyError as e:
                self._send_json(404, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return
            except ContextLengthError as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error", "code": "context_length_exceeded"}})
                return
            except Exception as e:
                traceback.print_exc(file=sys.stderr)
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                return

            if not stream:
                c_parts: List[str] = []
                r_parts: List[str] = []
                if first_piece is not None:
                    fk, ftxt = first_piece
                    (r_parts if fk == "reasoning" else c_parts).append(ftxt)
                    for k, txt in gen:
                        (r_parts if k == "reasoning" else c_parts).append(txt)
                msg_obj: Dict[str, Any] = {"role": "assistant", "content": "".join(c_parts).strip()}
                if r_parts:
                    msg_obj["reasoning_content"] = "".join(r_parts).strip()
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                    "agx_graph": g_meta,
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-AGX-Graph-Mode", str(g_meta.get("mode", "bypass")))
            self.send_header("X-AGX-Graph-Compression", str(g_meta.get("compression_x", 1.0)))
            self.end_headers()
            try:
                sent_role = False

                def _emit_one(k: str, txt: str) -> None:
                    nonlocal sent_role
                    if not txt:
                        return
                    d: Dict[str, Any] = {}
                    if not sent_role:
                        d["role"] = "assistant"
                        sent_role = True
                    d["reasoning_content" if k == "reasoning" else "content"] = txt
                    ch = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                          "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if first_piece is not None:
                    _emit_one(first_piece[0], first_piece[1])
                    for k, txt in gen:
                        _emit_one(k, txt)
                if not sent_role:
                    ch = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                          "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                done = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                gen.close()

    return Handler
