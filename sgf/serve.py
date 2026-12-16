"""OpenAI-compatible HTTP server for SGF + Orbital Recall on Nanbeige4.3-3B (FP8 / INT8 / FP16).

    python -m sgf.serve --model DIR --quant fp8 --host 127.0.0.1 --port 8080

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream and non-stream)
  POST /v1/completions        (stream and non-stream)
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    # CPython 3.12 WMI helper can segfault / fail under Win32 services/WMI policies when torch/platform imports.
    sys.modules["_wmi"] = None

import argparse
import gc
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from sgf import orbital, run_ruler
from sgf.caches import SGFField
from sgf.decode import kernels
from sgf.decode.engine import FastNB
from sgf.decode.state import SGFDecode
from sgf.nb_model import NBModel


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Model directory (config.json + safetensors + tokenizer)")
    p.add_argument("--model-name", default="balllvin/Nanbeige4.3-3B-Abliterated")
    p.add_argument("--quant", default="fp8", choices=("fp8", "int8", "fp16"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--G", type=int, default=1024)
    p.add_argument("--W", type=int, default=512)
    p.add_argument("--B", type=int, default=256)
    p.add_argument("--S", type=int, default=4096)
    p.add_argument("--R", type=int, default=256)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--mass-bias", type=float, default=1.0)
    p.add_argument("--pre-tokens", type=int, default=64)
    p.add_argument("--recall-k", type=int, default=12)
    p.add_argument("--orbital", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fast-kernels", action="store_true",
                   help="Enable fused CUDA kernels for prefill/merge/attention in SGFField")
    p.add_argument("--ward-fp16", action="store_true",
                   help="Use 8-padded FP16 Tensor Core Ward distance reduction")
    p.add_argument("--merge-cuda", action="store_true",
                   help="Use fused CUDA centroid merge scatter kernel")
    p.add_argument("--recall-v2", action="store_true",
                   help="Use coverage-aware BM25 v2 orbital selection")
    p.add_argument("--recall-mass-cap", type=float, default=None,
                   help="Optional cap on well mass when recalled tokens are present")
    p.add_argument("--well-mass-cap", type=float, default=None,
                   help="Optional cap on well mass on all reads (>= 1)")
    p.add_argument("--bias-mode", choices=("default", "centered", "sublinear", "recall_sublinear"),
                   default="default", help="Well log-mass bias scaling mode")
    p.add_argument("--merge-metric",
                   choices=("ward", "sqrt_ward", "l2", "cosine", "inv_ward", "cosine_inv"),
                   default="ward", help="Well merge partner-selection geometry (default: ward)")
    return p.parse_args(argv)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def _normalize_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        out.append({"role": m.get("role", "user"), "content": _extract_text(m.get("content", ""))})
    return out


def _sample_token(logits: torch.Tensor, temperature: float, top_p: float, top_k: int,
                  gen: torch.Generator | None) -> int:
    lg = logits.reshape(-1).float()
    if temperature <= 0.0:
        return int(lg.argmax())
    lg = lg / temperature
    if top_k > 0 and top_k < lg.numel():
        v, _ = torch.topk(lg, top_k)
        lg = lg.masked_fill(lg < v[-1], float("-inf"))
    probs = torch.softmax(lg, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep = cdf - sorted_p <= top_p
        keep[0] = True
        masked = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, masked / masked.sum())
    return int(torch.multinomial(probs, 1, generator=gen).item())


def _clean_sgf_stats(stats: dict) -> dict:
    out = {}
    for k, v in stats.items():
        if isinstance(v, torch.Tensor):
            if v.numel() > 0:
                out[k + "_mean"] = round(float(v.float().mean()), 2)
                out[k + "_max"] = round(float(v.float().max()), 2)
        else:
            out[k] = v
    return out


class SGFEngine:
    def __init__(self, args):
        self.args = args
        self.dev = torch.device(args.device)
        if self.dev.type == "cuda":
            torch.cuda.set_device(self.dev)
        self.lock = threading.Lock()
        self.tok = run_ruler.load_tokenizer(args.model)
        self.default_anc = run_ruler.anchor_len(self.tok)
        self.sinks = run_ruler.sink_ids(self.tok)
        self.stops = run_ruler.stop_ids(self.tok)
        load_quant = "fp8" if args.quant == "fp8" else "fp16"
        model = NBModel.from_pretrained(args.model, dtype=torch.float16, devices=(args.device,), quant=load_quant)
        self.fast = FastNB(model, quant=args.quant, t_max=1, free_source=True)
        self.cfg = self.fast.cfg
        del model
        gc.collect()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        self.scaled_mm_mode = kernels.scaled_mm_mode(self.dev) if (self.dev.type == "cuda" and args.quant == "fp8") else "none"
        self.gpu_name = torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else "cpu"

    def health(self) -> dict:
        vram_alloc = round(torch.cuda.memory_allocated(self.dev) / 2 ** 30, 3) if self.dev.type == "cuda" else 0.0
        vram_res = round(torch.cuda.memory_reserved(self.dev) / 2 ** 30, 3) if self.dev.type == "cuda" else 0.0
        return {
            "status": "ok",
            "model": self.args.model_name,
            "quant": self.args.quant,
            "gpu": self.gpu_name,
            "kernels_built": kernels.built(),
            "scaled_mm_mode": self.scaled_mm_mode,
            "vram_allocated_gb": vram_alloc,
            "vram_reserved_gb": vram_res,
            "sgf": {
                "G": self.args.G, "W": self.args.W, "B": self.args.B, "S": self.args.S,
                "R": self.args.R, "chunk": self.args.chunk, "orbital": self.args.orbital, "graph": self.args.graph,
            },
        }

    def _prepare_prompt(self, body: dict, is_chat: bool):
        if is_chat:
            msgs = _normalize_messages(body.get("messages") or [])
            if not msgs:
                raise ValueError("messages must be a non-empty list")
            ctk = body.get("chat_template_kwargs") or {}
            enable_thinking = bool(body.get("enable_thinking", ctk.get("enable_thinking", False)))
            text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=enable_thinking,
                                                tokenize=False)
            last_user = next((m for m in reversed(msgs) if m["role"] == "user"), None)
            body_start, split, query_text = 0, None, ""
            if last_user and last_user["content"]:
                uc = last_user["content"]
                u0 = text.rfind(uc)
                if u0 >= 0:
                    u1 = u0 + len(uc)
                    tail_off = orbital.split_tail(uc)
                    if tail_off < len(uc):
                        split = u0 + tail_off
                        query_text = text[split:u1]
                    elif len(msgs) > 1 and u0 > 0:
                        split = u0
                        query_text = uc
        else:
            raw_prompt = body.get("prompt")
            if isinstance(raw_prompt, list):
                raw_prompt = raw_prompt[0] if raw_prompt else ""
            if not isinstance(raw_prompt, str) or not raw_prompt:
                raise ValueError("prompt must be a non-empty string")
            text = raw_prompt
            body_start, split, query_text = 0, None, ""
            tail_off = orbital.split_tail(text)
            if tail_off < len(text):
                split = tail_off
                query_text = text[split:]

        offs = None
        try:
            enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            offs = enc.get("offset_mapping")
        except Exception:
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError("tokenized prompt is empty")
        t_tail = len(ids)
        if split is not None and offs is not None:
            t_tail = next((i for i, (s, _e) in enumerate(offs) if s >= split), len(ids))
        return text, ids, offs, body_start, split, query_text, t_tail

    @torch.no_grad()
    def stream_generate(self, body: dict, is_chat: bool):
        text, ids, offs, body_start, split, query_text, t_tail = self._prepare_prompt(body, is_chat)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        if max_tokens < 1:
            max_tokens = 1
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        seed = body.get("seed")
        stop_raw = body.get("stop")
        if isinstance(stop_raw, str):
            stop_strs = [stop_raw] if stop_raw else []
        elif isinstance(stop_raw, list):
            stop_strs = [str(s) for s in stop_raw if s]
        else:
            stop_strs = []
        holdback = max((len(s) for s in stop_strs), default=1) - 1

        args = self.args
        anc = max(1, min(self.default_anc, len(ids)))
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.dev).manual_seed(int(seed))

        with self.lock:
            field = SGFField(self.cfg, self.fast, anchor_len=anc, G=args.G, W=args.W, B=args.B, S=args.S,
                             chunk=args.chunk, sink_ids=self.sinks, R=args.R, mass_bias=args.mass_bias,
                             recall_mass_cap=args.recall_mass_cap, well_mass_cap=args.well_mass_cap,
                             fast_kernels=args.fast_kernels, ward_fp16=args.ward_fp16, merge_cuda=args.merge_cuda,
                             bias_mode=args.bias_mode, merge_metric=args.merge_metric, frame_update="absorb")
            dec = None
            try:
                use_orbital = bool(args.orbital and split is not None and offs is not None
                                   and t_tail < len(ids) and len(ids) > args.W)
                prefill_s = 0.0
                recall_s = 0.0
                recall_info = {"records": 0, "selected": 0, "selected_tokens": 0}
                logits = None
                if use_orbital:
                    _sync(self.dev)
                    t0 = time.perf_counter()
                    for i in range(0, t_tail, args.chunk):
                        chunk_ids = torch.tensor(ids[i:min(i + args.chunk, t_tail)], dtype=torch.long)
                        logits = self.fast.forward(chunk_ids, field, logits="last")
                    _sync(self.dev)
                    prefill_s += time.perf_counter() - t0

                    t_r0 = time.perf_counter()
                    recs = orbital.build_store(text, offs, body_start, split)
                    if args.recall_v2:
                        sel = orbital.select_v2(recs, query_text, k=args.recall_k, max_tokens=args.R,
                                                skip_from=max(0, t_tail - args.W))
                    else:
                        sel = orbital.select(recs, query_text, k=args.recall_k, max_tokens=args.R,
                                             skip_from=max(0, t_tail - args.W))
                    ks, vs = orbital.rehydrate(self.fast, torch.tensor(ids), sel, anc, args.pre_tokens, joint=True)
                    if ks is not None:
                        field.set_recalled(ks, vs)
                    _sync(self.dev)
                    recall_s = time.perf_counter() - t_r0
                    recall_info = {
                        "records": len(recs),
                        "selected": len(sel),
                        "selected_tokens": sum(r.tok_end - r.tok_start for r in sel),
                    }

                    t1 = time.perf_counter()
                    for i in range(t_tail, len(ids), args.chunk):
                        chunk_ids = torch.tensor(ids[i:i + args.chunk], dtype=torch.long)
                        logits = self.fast.forward(chunk_ids, field, logits="last")
                    _sync(self.dev)
                    prefill_s += time.perf_counter() - t1
                else:
                    _sync(self.dev)
                    t0 = time.perf_counter()
                    for i in range(0, len(ids), args.chunk):
                        chunk_ids = torch.tensor(ids[i:i + args.chunk], dtype=torch.long)
                        logits = self.fast.forward(chunk_ids, field, logits="last")
                    _sync(self.dev)
                    prefill_s = time.perf_counter() - t0

                # Make sure anchor is full before SGFDecode takes over (only false when prompt < anc, handled above)
                dec = SGFDecode(field, t_max=1)

                gen_ids: list[int] = []
                emitted = 0
                finish_reason = "length"
                decode_t0 = time.perf_counter()
                steady_t0 = None

                cur = _sample_token(logits[-1], temperature, top_p, top_k, gen)
                for step_idx in range(max_tokens):
                    if cur in self.stops:
                        finish_reason = "stop"
                        break
                    gen_ids.append(cur)
                    decoded = self.tok.decode(gen_ids, skip_special_tokens=True)

                    hit_stop = None
                    if stop_strs:
                        for s in stop_strs:
                            idx = decoded.find(s, max(0, emitted - len(s)))
                            if idx >= 0 and (hit_stop is None or idx < hit_stop):
                                hit_stop = idx
                    if hit_stop is not None:
                        if hit_stop > emitted:
                            yield {"delta": decoded[emitted:hit_stop]}
                            emitted = hit_stop
                        finish_reason = "stop"
                        break

                    safe_end = len(decoded)
                    if decoded.endswith("\ufffd"):
                        safe_end -= 1
                    if holdback > 0:
                        safe_end = min(safe_end, max(emitted, len(decoded) - holdback))
                    if safe_end > emitted:
                        yield {"delta": decoded[emitted:safe_end]}
                        emitted = safe_end

                    if step_idx + 1 >= max_tokens:
                        finish_reason = "length"
                        break
                    if step_idx == 0:
                        _sync(self.dev)
                        steady_t0 = time.perf_counter()
                    next_logits = self.fast.step(dec, [cur], graph=args.graph)
                    cur = _sample_token(next_logits[0], temperature, top_p, top_k, gen)

                _sync(self.dev)
                decode_s = time.perf_counter() - decode_t0
                steady_s = (time.perf_counter() - steady_t0) if steady_t0 is not None else 0.0

                if gen_ids and finish_reason != "stop" or (gen_ids and stop_strs):
                    decoded = self.tok.decode(gen_ids, skip_special_tokens=True)
                    end_idx = len(decoded)
                    if stop_strs:
                        for s in stop_strs:
                            idx = decoded.find(s, max(0, emitted - len(s)))
                            if idx >= 0 and idx < end_idx:
                                end_idx = idx
                    if end_idx > emitted:
                        yield {"delta": decoded[emitted:end_idx]}

                n_gen = len(gen_ids)
                n_prompt = len(ids)
                sgf_stats = _clean_sgf_stats(field.stats())
                sgf_stats["orbital"] = recall_info
                vram_alloc = round(torch.cuda.memory_allocated(self.dev) / 2 ** 30, 3) if self.dev.type == "cuda" else 0.0
                yield {
                    "done": True,
                    "finish_reason": finish_reason,
                    "usage": {
                        "prompt_tokens": n_prompt,
                        "completion_tokens": n_gen,
                        "total_tokens": n_prompt + n_gen,
                    },
                    "timings": {
                        "prompt_n": n_prompt,
                        "prompt_ms": round(prefill_s * 1000.0, 2),
                        "prompt_per_second": round(n_prompt / max(prefill_s, 1e-9), 2),
                        "recall_ms": round(recall_s * 1000.0, 2),
                        "predicted_n": n_gen,
                        "predicted_ms": round(decode_s * 1000.0, 2),
                        "predicted_per_second": round(n_gen / max(decode_s, 1e-9), 2) if n_gen else 0.0,
                        "steady_predicted_per_second": (
                            round((n_gen - 1) / max(steady_s, 1e-9), 2) if n_gen > 1 and steady_s > 0 else 0.0
                        ),
                        "vram_allocated_gb": vram_alloc,
                        "sgf_stats": sgf_stats,
                    },
                }
            finally:
                self.fast._graphs.clear()
                if dec is not None:
                    del dec
                del field
                gc.collect()


def make_handler(engine: SGFEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                return self._send_json(200, engine.health())
            if path in ("/v1/models", "/models"):
                return self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": engine.args.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "sgf-nanbeige",
                    }],
                })
            return self._send_json(404, {"error": {"message": f"unknown endpoint {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/v1/completions"):
                return self._send_json(404, {"error": {"message": f"unknown endpoint {path}"}})
            is_chat = path == "/v1/chat/completions"
            try:
                body = self._read_json()
            except Exception as exc:
                return self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})

            stream = bool(body.get("stream", False))
            req_id = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:12]
            created = int(time.time())
            model_name = body.get("model") or engine.args.model_name

            if not stream:
                try:
                    chunks = []
                    final = None
                    for ev in engine.stream_generate(body, is_chat):
                        if "delta" in ev:
                            chunks.append(ev["delta"])
                        if ev.get("done"):
                            final = ev
                    text = "".join(chunks)
                    if is_chat:
                        resp = {
                            "id": req_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": final["finish_reason"],
                            }],
                            "usage": final["usage"],
                            "timings": final["timings"],
                        }
                    else:
                        resp = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "text": text,
                                "finish_reason": final["finish_reason"],
                            }],
                            "usage": final["usage"],
                            "timings": final["timings"],
                        }
                    return self._send_json(200, resp)
                except ValueError as exc:
                    return self._send_json(400, {"error": {"message": str(exc)}})
                except Exception as exc:
                    return self._send_json(500, {"error": {"message": str(exc)}})

            # Streaming SSE
            try:
                it = engine.stream_generate(body, is_chat)
                first_ev = next(it, None)
            except ValueError as exc:
                return self._send_json(400, {"error": {"message": str(exc)}})
            except Exception as exc:
                return self._send_json(500, {"error": {"message": str(exc)}})

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(payload: dict):
                line = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            try:
                if is_chat:
                    emit({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    })

                def handle_ev(ev: dict):
                    if "delta" in ev and ev["delta"]:
                        if is_chat:
                            emit({
                                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}],
                            })
                        else:
                            emit({
                                "id": req_id, "object": "text_completion", "created": created, "model": model_name,
                                "choices": [{"index": 0, "text": ev["delta"], "finish_reason": None}],
                            })
                    if ev.get("done"):
                        if is_chat:
                            emit({
                                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": ev["finish_reason"]}],
                                "usage": ev["usage"], "timings": ev["timings"],
                            })
                        else:
                            emit({
                                "id": req_id, "object": "text_completion", "created": created, "model": model_name,
                                "choices": [{"index": 0, "text": "", "finish_reason": ev["finish_reason"]}],
                                "usage": ev["usage"], "timings": ev["timings"],
                            })

                if first_ev is not None:
                    handle_ev(first_ev)
                for ev in it:
                    handle_ev(ev)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass
            except Exception as exc:
                try:
                    emit({"error": {"message": str(exc)}})
                except Exception:
                    pass

    return Handler


def main(argv=None):
    args = parse_args(argv)
    print(f"[{time.strftime('%H:%M:%S')}] loading {args.model} (quant={args.quant}, device={args.device})...",
          flush=True)
    engine = SGFEngine(args)
    h = engine.health()
    print(f"[{time.strftime('%H:%M:%S')}] ready: gpu={h['gpu']} kernels_built={h['kernels_built']} "
          f"scaled_mm={h['scaled_mm_mode']} vram={h['vram_allocated_gb']}GB", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[{time.strftime('%H:%M:%S')}] listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
