"""Comprehensive Kaggle T4x2 SGF inference profiler and microbenchmark suite."""
from collections import defaultdict
from contextlib import ExitStack
import gc
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sgf import caches, cuda_ops, run_ruler
from sgf.nb_model import NBModel
from sgf.quant import W4Linear, W8Linear


def _measure(model, field, batches, decode):
    """Queue events in the same stream as the model. Synchronize once at the end."""
    ranges = defaultdict(list)

    def instrument(name, fn):
        def timed(*args, **kwargs):
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)
            before.record()
            result = fn(*args, **kwargs)
            after.record()
            ranges[name].append((before, after))
            return result
        return timed

    def run():
        for ids in batches:
            logits = model.forward(ids, field, logits="last" if decode else "none")
            if decode:
                int(logits.argmax().item())

    with ExitStack() as stack:
        for obj, attr in ((F, "linear"), (field, "attend"), (caches, "gqa_attn"), (field, "end"),
                          (field, "_merge_once"), (field, "_merge_layer"), (cuda_ops, "ward_min")):
            stack.enter_context(patch.object(obj, attr, instrument(attr, getattr(obj, attr))))
        instrument("total", run)()
        torch.cuda.synchronize()
    return {name: {"calls": len(events),
                   "ms_per_step": round(sum(a.elapsed_time(b) for a, b in events) / len(batches), 3)}
            for name, events in ranges.items()}


def _time_graph_decode(model, field, token_ids, dev):
    """Time 32 graphed T=1 decode steps on `dev`."""
    field.setup_graph_buffers(dev)
    g_tok = torch.tensor([int(token_ids[0])], dtype=torch.long, device=dev)
    field.prepare_graph_step(dev)
    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    graph = torch.cuda.CUDAGraph()
    field._in_graph = True
    try:
        with torch.cuda.stream(s):
            with torch.cuda.graph(graph, stream=s):
                g_next = model.forward_graphed_step(g_tok, field)
    finally:
        field._in_graph = False
    torch.cuda.current_stream(dev).wait_stream(s)
    # Warmup 2 replays
    for tid in token_ids[:2]:
        g_tok.fill_(int(tid))
        field.prepare_graph_step(dev)
        graph.replay()
        field.commit_graph_step(int(tid))
        int(g_next.item())
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for tid in token_ids[2:]:
        g_tok.fill_(int(tid))
        field.prepare_graph_step(dev)
        graph.replay()
        field.commit_graph_step(int(tid))
        int(g_next.item())
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    n = len(token_ids) - 2
    return {"steps": n, "ms_per_step": round(dt * 1000 / n, 3), "tok_s": round(n / dt, 2)}


def _bench_sdpa_alignment(dev):
    """Check whether 8-alignment speeds up Turing SDPA with 4D float attn_mask."""
    q = torch.randn(8, 6, 512, 128, dtype=torch.float16, device=dev)
    out = {}
    for N in (1803, 1808):
        k = torch.randn(8, 1, N, 128, dtype=torch.float16, device=dev).expand(-1, 6, -1, -1)
        v = torch.randn(8, 1, N, 128, dtype=torch.float16, device=dev).expand(-1, 6, -1, -1)
        m = torch.zeros(8, 1, 512, N, dtype=torch.float16, device=dev)
        for _ in range(3):
            F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(20):
            F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        torch.cuda.synchronize(dev)
        out[f"N={N}_ms"] = round((time.perf_counter() - t0) * 1000 / 20, 3)
    return out


def _bench_quant_gemv(dev):
    """Measure raw FP16 vs W4A16 vs W8A16 GEMV latency & effective bandwidth on Nanbeige shapes."""
    out = {}
    for name, rows, cols in (("gate_up", 21504, 3072), ("down", 3072, 10752), ("lm_head", 166144, 3072)):
        x = torch.randn(1, cols, dtype=torch.float16, device=dev)
        w = torch.randn(rows, cols, dtype=torch.float16, device=dev) * 0.02
        w4 = W4Linear.from_fp16(w)
        scratch = torch.empty(1, dtype=torch.float16, device=dev)
        for _ in range(5):
            F.linear(x, w)
            w4.forward(x, scratch)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(40):
            F.linear(x, w)
        torch.cuda.synchronize(dev)
        fp16_ms = (time.perf_counter() - t0) * 1000 / 40
        t0 = time.perf_counter()
        for _ in range(40):
            w4.forward(x, scratch)
        torch.cuda.synchronize(dev)
        w4_ms = (time.perf_counter() - t0) * 1000 / 40
        entry = {
            "fp16_ms": round(fp16_ms, 3),
            "w4_ms": round(w4_ms, 3),
            "w4_speedup": round(fp16_ms / w4_ms, 2),
            "w4_gb_s": round(w4.nbytes() / (w4_ms * 1e-3) / 1e9, 1),
        }
        if cols <= 4096:
            w8 = W8Linear.from_fp16(w)
            for _ in range(5):
                w8.forward(x, scratch)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(40):
                w8.forward(x, scratch)
            torch.cuda.synchronize(dev)
            w8_ms = (time.perf_counter() - t0) * 1000 / 40
            entry["w8_ms"] = round(w8_ms, 3)
            entry["w8_speedup"] = round(fp16_ms / w8_ms, 2)
            entry["w8_gb_s"] = round(w8.nbytes() / (w8_ms * 1e-3) / 1e9, 1)
            del w8
        out[name] = entry
        del w, w4
    torch.cuda.empty_cache()
    return out


def _bench_loop1_agreement(model, ids):
    """Measure Loop-1 vs Loop-2 top-1 agreement on real prompt tokens (self-speculation diagnostic)."""
    seq = ids[:256]
    cache = caches.FullKV(model.cfg, model, max_len=len(seq) + 8)
    l2, l1 = model.forward_with_loop1(seq, cache, logits="all")
    agree = float((l2.argmax(-1) == l1.argmax(-1)).float().mean().item())
    lp2 = torch.log_softmax(l2.float(), -1)
    lp1 = torch.log_softmax(l1.float(), -1)
    kl = float((lp2.exp() * (lp2 - lp1)).sum(-1).mean().item())
    del cache
    return {"tokens": len(seq), "loop1_vs_loop2_top1_agree": round(agree, 4), "kl_mean": round(kl, 4)}


def _bench_tp2(model_dir, ids, anchor, sinks):
    """Measure 2xT4 Tensor Parallel prefill & decode (FP16, hybrid W4A16, pure W4A16)."""
    from sgf.tp2 import NBModelTP2
    out = {}
    for qmode in ("none", "w4a16_hybrid_lm8", "w4a16_lm8"):
        m = NBModelTP2.from_pretrained(model_dir, dtype=torch.float16, devices=("cuda:0", "cuda:1"))
        m.use_cuda_ops = True
        if qmode != "none":
            m.quantize(qmode)
        field = m.make_sgf_cache(anchor_len=anchor, sink_ids=sinks, R=384, cuda_kernels=True,
                                 fast_kernels=True, ward_fp16=True, merge_cuda=True)
        run_ruler.prefill(m, field, ids[:4608], 512, need_logits=False)
        for d in m.devices:
            torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        for ch in ids[4608:6656].split(512):
            m.forward(ch, field, logits="none")
        for d in m.devices:
            torch.cuda.synchronize(d)
        pre_s = time.perf_counter() - t0
        m.forward(ids[6656:6657], field, logits="argmax")
        for d in m.devices:
            torch.cuda.synchronize(d)
        t1 = time.perf_counter()
        for ch in ids[6657:6689].split(1):
            m.forward(ch, field, logits="argmax")
        for d in m.devices:
            torch.cuda.synchronize(d)
        dec_s = time.perf_counter() - t1
        out[qmode] = {
            "prefill_tok_s": round(2048 / pre_s, 1),
            "prefill_ms_per_512": round(pre_s * 1000 / 4, 2),
            "decode_tok_s": round(32 / dec_s, 2),
            "decode_ms_per_tok": round(dec_s * 1000 / 32, 2),
        }
        del field, m
        gc.collect()
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def profile(model_dir, device="cuda:0"):
    """Comprehensive T4x2 timing & diagnostic profile."""
    dev = torch.device(device)
    result = {}
    with torch.cuda.device(dev):
        result["sdpa_alignment"] = _bench_sdpa_alignment(dev)
        result["quant_gemv"] = _bench_quant_gemv(dev)

        model = NBModel.from_pretrained(model_dir, devices=(device,))
        model.pack_projections()
        tok = run_ruler.load_tokenizer(model_dir)
        sample = run_ruler.ruler_gen.generate("niah_single_1", 8192, 1, tok, "/tmp", 42,
                                               run_ruler.overhead_tokens(tok))[0]
        ids = torch.tensor(run_ruler.prompt_ids(tok, sample))
        anchor, sinks = run_ruler.anchor_len(tok), run_ruler.sink_ids(tok)
        result["loop1_spec"] = _bench_loop1_agreement(model, ids)

        # 1) Portable torch vs Default Astra CUDA vs Fused FP16 (ward32 / ward16+merge_cuda) + Graph decode
        for name, use_cuda, fast_k, ward16, m_cuda in (
            ("torch", False, False, False, False),
            ("cuda_default", True, False, False, False),
            ("cuda_fast_ward32", True, True, False, True),
            ("cuda_fast_ward16", True, True, True, True),
        ):
            model.use_cuda_ops = fast_k
            field = caches.SGFField(model.cfg, model, anchor_len=anchor, sink_ids=sinks, R=384,
                                    cuda_kernels=use_cuda, fast_kernels=fast_k, ward_fp16=ward16, merge_cuda=m_cuda)
            run_ruler.prefill(model, field, ids[:4608], 512, need_logits=False)
            torch.cuda.synchronize()
            pre = _measure(model, field, ids[4608:6656].split(512), decode=False)
            model.forward(ids[6656:6657], field)
            dec = _measure(model, field, ids[6657:6689].split(1), decode=True)
            entry = {"prefill_512": pre, "decode_1": dec}
            if name == "cuda_fast_ward16":
                entry["decode_graph"] = _time_graph_decode(model, field, ids[6689:6723], dev)
            result[name] = entry
            del field
            torch.cuda.empty_cache()

        # 2) Hybrid W4A16_lm8 (FP16 prefill + W4 decode) & pure W4A16_lm8 eager + graph decode
        for qmode in ("w4a16_hybrid_lm8", "w4a16_lm8"):
            if qmode == "w4a16_lm8":
                del model
                gc.collect()
                torch.cuda.empty_cache()
                model = NBModel.from_pretrained(model_dir, devices=(device,))
            model.use_cuda_ops = True
            model.quantize(qmode)
            field = caches.SGFField(model.cfg, model, anchor_len=anchor, sink_ids=sinks, R=384,
                                    cuda_kernels=True, fast_kernels=True, ward_fp16=True, merge_cuda=True)
            run_ruler.prefill(model, field, ids[:4608], 512, need_logits=False)
            torch.cuda.synchronize()
            pre = _measure(model, field, ids[4608:6656].split(512), decode=False)
            model.forward(ids[6656:6657], field)
            dec = _measure(model, field, ids[6657:6689].split(1), decode=True)
            gdec = _time_graph_decode(model, field, ids[6689:6723], dev)
            result[qmode] = {"prefill_512": pre, "decode_1": dec, "decode_graph": gdec}
            del field
            torch.cuda.empty_cache()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 3) 2xT4 Tensor Parallelism (if 2 GPUs available)
    if torch.cuda.device_count() >= 2:
        result["tp2"] = _bench_tp2(model_dir, ids, anchor, sinks)
    return result
