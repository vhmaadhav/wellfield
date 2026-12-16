"""Decode benchmark: FastNB (sgf/decode/engine.py) against the eager NBModel + SGFDecode path. GPU job.

    python -m sgf.decode.bench --model DIR --ctx 8192 --new 256 --quant fp16,int8 --graph 0,1 --out results.json

Flow (one GPU, fp16 NBModel on --device):
  1. prefill --ctx tokens (SGFField, frame_update="absorb", 512-token chunks), then SGFDecode state.
  2. eager reference: NBModel.forward + SGFDecode, greedy, --new tokens. Gives tok/s (after WARM tokens), the reference
     tokens and the reference logits (kept on the GPU).
  3. per (quant, graph) setting, FastNB built once per quant:
       greedy pass   own greedy tokens, timed (tok/s), peak memory during decode;
       teacher pass  the reference tokens fed one by one: top-1 agreement and mean KL(ref || this) per step.
All numbers come from this run; nothing is estimated.

Speculative mode (D4):
    python -m sgf.decode.bench --model DIR --drafter DRAFTER_DIR --spec 0,1 --ctx-window 4096 --prompts niah,story \\
        --data-dir RULER_DIR --ctx 8192 --new 256 --out results.json
  per prompt: tok/s, mean accepted length (tokens per verify step, bonus included), draft and verify time split,
  peak memory, and the lossless check (spec tokens == eager greedy_continue with the same commit points). See the
  comment block above spec_run for the two-phase flow.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time

import torch

from sgf import run_ruler
from sgf.caches import SGFField
from sgf.decode.engine import FastNB
from sgf.decode.state import SGFDecode
from sgf.nb_model import NBConfig, NBModel

WARM = 16
PREFILL_CHUNK = 512


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Nanbeige4.3-3B directory (config.json + safetensors)")
    p.add_argument("--ctx", type=int, default=8192, help="prompt length in tokens")
    p.add_argument("--new", type=int, default=256, help="decoded tokens per setting")
    p.add_argument("--quant", default="fp16,int8", help="comma list of fp16,int8")
    p.add_argument("--graph", default="0,1", help="comma list of 0 (eager) and 1 (CUDA graph)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--G", type=int, default=1024)
    p.add_argument("--W", type=int, default=512)
    p.add_argument("--B", type=int, default=256)
    p.add_argument("--S", type=int, default=4096)
    p.add_argument("--data-dir", default=None,
                   help="RULER data dir: use a niah_single_2 prompt of --ctx tokens; default: random token ids")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spec", default=None,
                   help="D4 speculative mode, comma list of 1 (speculative run, FastNB fp16 + DFlash2 drafter) and "
                        "0 (FastNB greedy baseline replaying the same commit schedule). 1 is required; replaces the "
                        "--quant/--graph sweep. Needs --drafter.")
    p.add_argument("--drafter", default=None, help="DFlash2 drafter directory (config.json + safetensors)")
    p.add_argument("--ctx-window", type=int, default=4096, help="drafter ctx window (rows)")
    p.add_argument("--prompts", default="niah,story",
                   help="spec mode prompts: niah (RULER niah_single_2 of --ctx tokens, needs --data-dir), story")
    return p.parse_args(argv)


def make_prompt(tok, args, vocab):
    if args.data_dir:
        samples = run_ruler.load_samples(tok, args.data_dir, "niah_single_2", args.ctx, 1, args.seed,
                                         run_ruler.overhead_tokens(tok))
        return run_ruler.prompt_ids(tok, samples[0]), "niah_single_2"
    g = torch.Generator().manual_seed(args.seed)
    return torch.randint(1000, vocab, (args.ctx,), generator=g).tolist(), "random"


def prefill(model, cfg, args, ids, anc, sinks):
    field = SGFField(cfg, model, anchor_len=anc, G=args.G, W=args.W, B=args.B, S=args.S, chunk=PREFILL_CHUNK,
                     sink_ids=set(sinks), frame_update="absorb")
    logits = None
    with torch.no_grad():
        for i in range(0, len(ids), PREFILL_CHUNK):
            logits = model.forward(torch.tensor(ids[i:i + PREFILL_CHUNK], dtype=torch.long), field, logits="last")
    return field, logits


def _tok_s(e0, e1, n_timed):
    return n_timed / (e0.elapsed_time(e1) / 1000.0)


def eager_reference(model, field, first_tok, new, V, dev):
    dec = SGFDecode(copy.deepcopy(field), t_max=8)
    ref = torch.empty(new, V, dtype=torch.float32, device=dev)
    toks = []
    cur = first_tok
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        for i in range(new):
            if i == WARM:
                e0.record()
            toks.append(cur)
            lg = model.forward(torch.tensor([cur], dtype=torch.long), dec, logits="last")[-1]
            ref[i] = lg
            cur = int(lg.argmax())
    e1.record()
    torch.cuda.synchronize(dev)
    res = {"tok_s": round(_tok_s(e0, e1, new - WARM), 3), "tokens_timed": new - WARM,
           "decode_peak_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3)}
    return toks, ref, res


def run_setting(fast, field, first_tok, toks, ref, graph, dev, new):
    V = ref.shape[1]
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # greedy pass: own tokens, timed
    dec = SGFDecode(copy.deepcopy(field), t_max=8)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    cur, own = first_tok, []
    with torch.no_grad():
        for i in range(new):
            if i == WARM:
                e0.record()
            own.append(cur)
            lg = fast.step(dec, [cur], graph=graph)
            cur = int(lg[0].argmax())
    e1.record()
    torch.cuda.synchronize(dev)
    peak_gb = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    greedy_same = sum(a == b for a, b in zip(own, toks)) / new
    res = {"tok_s": round(_tok_s(e0, e1, new - WARM), 3), "tokens_timed": new - WARM,
           "decode_peak_gb": round(peak_gb, 3), "greedy_tokens_equal_ref": round(greedy_same, 4)}
    # teacher-forced pass over the reference tokens: agreement and KL per step (metrics after the timing)
    dec = SGFDecode(copy.deepcopy(field), t_max=8)
    got = torch.empty(new, V, dtype=torch.float32, device=dev)
    with torch.no_grad():
        for i in range(new):
            got[i] = fast.step(dec, [toks[i]], graph=graph)[0]
        top1 = (got.argmax(-1) == ref.argmax(-1)).float().mean()
        lp, lr = torch.log_softmax(got, -1), torch.log_softmax(ref, -1)
        kl = (lr.exp() * (lr - lp)).sum(-1).mean()
    res["top1_agree_vs_eager_fp16"] = round(float(top1), 4)
    res["mean_kl_vs_eager_fp16"] = float(kl)
    del got, lp, lr
    return res


def main(argv=None):
    args = parse_args(argv)
    if args.spec is not None:
        return spec_main(args)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    quants = [q.strip() for q in args.quant.split(",") if q.strip()]
    graphs = [bool(int(g)) for g in args.graph.split(",") if g.strip()]
    tok = run_ruler.load_tokenizer(args.model)
    anc, sinks = run_ruler.anchor_len(tok), run_ruler.sink_ids(tok)
    cfg = NBConfig.from_json(os.path.join(args.model, "config.json"))
    model = NBModel.from_pretrained(args.model, dtype=torch.float16, devices=(args.device,))
    ids, source = make_prompt(tok, args, cfg.vocab)
    out = {"args": vars(args), "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__,
           "prompt": {"source": source, "tokens": len(ids)}, "warm": WARM}
    t0 = time.time()
    field, last_logits = prefill(model, cfg, args, ids, anc, sinks)
    out["prefill_s"] = round(time.time() - t0, 2)
    out["state"] = field.stats()
    first_tok = int(last_logits.reshape(-1, cfg.vocab)[-1].argmax())
    toks, ref, out["eager_sgf_decode"] = eager_reference(model, field, first_tok, args.new, cfg.vocab, dev)
    out["settings"] = []
    for quant in quants:
        fast = FastNB(model, quant)
        weights_gb = round(torch.cuda.memory_allocated(dev) / 2 ** 30, 3)
        for graph in graphs:
            r = run_setting(fast, field, first_tok, toks, ref, graph, dev, args.new)
            r.update(quant=quant, graph=int(graph), weights_gb_resident=weights_gb)
            out["settings"].append(r)
            print(json.dumps(r), flush=True)
            _save(args.out, out)
        del fast
        gc.collect()
        torch.cuda.empty_cache()
    _save(args.out, out)
    return out


# D4: speculative mode (--spec) ---------------------------------------------------------------------------------------
# Per prompt, two model loads (the FastNB build frees NBModel's weights, so the eager reference needs a fresh load):
#   phase A  NBModel field prefill (SGFField, PREFILL_CHUNK chunks) with drafter ctx rows, SGFDecode, FastNB(free_source)
#            and fast_spec_generate: tokens, commit points, per-step draft/verify times, peak memory.
#   phase B  the same prefill again, eager greedy_continue with phase A's commit points (the lossless reference), and
#            (with --spec 0) the FastNB greedy baseline on the same commit schedule.

STORY = "Write a detailed story about a lighthouse keeper who finds a message in a bottle."


def spec_prompts(tok, args) -> dict:
    out = {}
    for name in [s.strip() for s in args.prompts.split(",") if s.strip()]:
        if name == "niah":
            if not args.data_dir:
                raise SystemExit("--prompts niah needs --data-dir (RULER data)")
            samples = run_ruler.load_samples(tok, args.data_dir, "niah_single_2", args.ctx, 1, args.seed,
                                             run_ruler.overhead_tokens(tok))
            out[name] = run_ruler.prompt_ids(tok, samples[0])
        elif name == "story":
            out[name] = tok(run_ruler._template(tok, STORY), add_special_tokens=False)["input_ids"]
        else:
            raise SystemExit(f"unknown prompt {name!r}: use niah, story")
    return out


def spec_run(args, cfg, anc, sinks, ids, dev):
    """Phase A. Returns (tokens, stats, record)."""
    from sgf.decode.dflash import DFlash2Config, DFlash2Draft
    from sgf.decode.spec import DEFAULT_CAPTURE, fast_spec_generate, prefill_ctx
    dcfg = DFlash2Config.from_json(args.drafter)
    if tuple(dcfg.target_layer_ids) != tuple(DEFAULT_CAPTURE):
        raise SystemExit(f"drafter target_layer_ids {dcfg.target_layer_ids} != captured layers {DEFAULT_CAPTURE}")
    model = NBModel.from_pretrained(args.model, dtype=torch.float16, devices=(args.device,))
    drafter = DFlash2Draft.from_safetensors(dcfg, args.drafter, dtype=torch.float16, device=args.device)
    drafter.set_window(args.ctx_window)
    field = SGFField(cfg, model, anchor_len=anc, G=args.G, W=args.W, B=args.B, S=args.S, chunk=PREFILL_CHUNK,
                     sink_ids=set(sinks), frame_update="absorb")
    t0 = time.time()
    last = prefill_ctx(model, field, drafter, ids, DEFAULT_CAPTURE, ctx_window=args.ctx_window, chunk=PREFILL_CHUNK)
    prefill_s = time.time() - t0
    first = int(last.reshape(-1, cfg.vocab)[-1].argmax())
    dec = SGFDecode(field, t_max=8)
    fast = FastNB(model, "fp16", free_source=True)
    del model, last
    gc.collect()
    torch.cuda.synchronize(dev)
    build_peak_gb = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    resident_gb = torch.cuda.memory_allocated(dev) / 2 ** 30
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    toks, st = fast_spec_generate(fast, dec, drafter, first, len(ids), args.new, capture_ids=DEFAULT_CAPTURE,
                                  ctx_window=args.ctx_window, graph=True)
    torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    steps = max(st["steps"], 1)
    rec = {"prefill_s": round(prefill_s, 2), "build_peak_gb": round(build_peak_gb, 3),
           "resident_gb": round(resident_gb, 3), "decode_peak_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3),
           "tokens": len(toks), "tok_s": round((len(toks) - 1) / wall, 3), "wall_s_incl_graph_capture": round(wall, 3),
           "steps": st["steps"], "mean_accept_len": round(st["mean_accept_len"], 3),
           "accepted_hist": [st["accepted"].count(k) for k in range(8)], "absorbs": st["absorbs"],
           "draft_s_total": round(sum(st["draft_s"]), 3), "verify_s_total": round(sum(st["verify_s"]), 3),
           "draft_ms_per_step": round(1000 * sum(st["draft_s"]) / steps, 3),
           "verify_ms_per_step": round(1000 * sum(st["verify_s"]) / steps, 3), "graph": st["graph"],
           "drafter_gb": round(sum(p.numel() * p.element_size() for L in drafter.L for p in
                                   [L[k] for k in ("q", "k", "v", "o", "gate", "up", "down")]) / 2 ** 30, 3),
           "first_token": first}
    del fast, dec, drafter, field
    gc.collect()
    torch.cuda.empty_cache()
    return toks, st, rec


def spec_reference(args, cfg, anc, sinks, ids, dev, commit_points, with_fast):
    """Phase B. Returns (eager tokens, record)."""
    from sgf.decode.spec import fast_greedy_continue, greedy_continue
    model = NBModel.from_pretrained(args.model, dtype=torch.float16, devices=(args.device,))
    field, last = prefill(model, cfg, args, ids, anc, sinks)
    first = int(last.reshape(-1, cfg.vocab)[-1].argmax())
    del last
    field_fast = copy.deepcopy(field) if with_fast else None
    dec = SGFDecode(field, t_max=8)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    ref = greedy_continue(model, dec, first, args.new, commit_points=commit_points)
    torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    res = {"eager_fp16": {"tokens": len(ref), "tok_s": round((len(ref) - 1) / wall, 3), "wall_s": round(wall, 3)}}
    if with_fast:
        fast = FastNB(model, "fp16", free_source=True)
        del model
        gc.collect()
        resident_gb = torch.cuda.memory_allocated(dev) / 2 ** 30
        dec_f = SGFDecode(field_fast, t_max=8)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        toks_f = fast_greedy_continue(fast, dec_f, first, args.new, commit_points=commit_points, graph=True)
        torch.cuda.synchronize(dev)
        wall = time.perf_counter() - t0
        res["fast_greedy_fp16"] = {"tok_s": round((len(toks_f) - 1) / wall, 3), "resident_gb": round(resident_gb, 3),
                                   "decode_peak_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3),
                                   "tokens_equal_eager": toks_f == ref}
        del fast, dec_f
    gc.collect()
    torch.cuda.empty_cache()
    return ref, res


def spec_main(args):
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    modes = {int(s) for s in args.spec.split(",") if s.strip()}
    if 1 not in modes:
        raise SystemExit("--spec must include 1 (the speculative run); 0 adds the FastNB greedy baseline")
    if not args.drafter:
        raise SystemExit("--spec needs --drafter DIR")
    tok = run_ruler.load_tokenizer(args.model)
    anc, sinks = run_ruler.anchor_len(tok), run_ruler.sink_ids(tok)
    cfg = NBConfig.from_json(os.path.join(args.model, "config.json"))
    prompts = spec_prompts(tok, args)
    out = {"args": vars(args), "mode": "spec", "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__,
           "runs": []}
    for name, ids in prompts.items():
        run = {"prompt": name, "prompt_tokens": len(ids), "new": args.new, "ctx_window": args.ctx_window}
        out["runs"].append(run)
        toks, st, run["spec"] = spec_run(args, cfg, anc, sinks, ids, dev)
        _save(args.out, out)
        ref, ref_res = spec_reference(args, cfg, anc, sinks, ids, dev, st["commit_points"], with_fast=0 in modes)
        run.update(ref_res)
        run["spec_equals_eager_fp16"] = toks == ref
        run["first_mismatch"] = next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b), None)
        print(json.dumps({"prompt": name, "spec": run["spec"], "lossless": run["spec_equals_eager_fp16"]}), flush=True)
        _save(args.out, out)
    return out


def _save(path, out):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
