"""RULER harness for the SGF experiment: one cache arm (full | stream | sgf | sgf_orb | orb_compact) on Nanbeige4.3-3B.

Per sample: chat prompt -> prefill in --chunk pieces through the arm's cache -> greedy decode -> ruler_gen.score ->
one JSON line. Resumable: (arm, length, task, index) keys already in --out are skipped. Stops cleanly when the
elapsed time passes --budget-s and then writes <out>.summary.json.

Importable: `from sgf import run_ruler`; `run_ruler.main([...])`, `run_ruler.pregenerate(...)`.
CLI:        python -m sgf.run_ruler --help
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
import unicodedata

import torch

from sgf import cuda_ops, orbital, ruler_gen
from sgf.caches import FullKV, SGFField, Streaming
from sgf.nb_model import NBConfig, NBModel

TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
         "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
EOS_ID = 166101
STOP_TEXTS = ("<|im_end|>", "<|endoftext|>")
ANCHOR_CAP = 64
SENTINEL = "SGFSENTINELX"
DTYPES = {"fp16": torch.float16, "fp32": torch.float32}
_PREPARED: set = set()


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- tokenizer / prompt helpers

def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False)


def _template(tok, content: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)


def prompt_ids(tok, sample: dict) -> list:
    text = _template(tok, sample["input"]) + sample["answer_prefix"]
    return tok(text, add_special_tokens=False)["input_ids"]


def overhead_tokens(tok) -> int:
    """Tokens of the chat template around an empty user message (ruler_gen sizes haystacks with this)."""
    return len(tok(_template(tok, ""), add_special_tokens=False)["input_ids"])


def anchor_len(tok) -> int:
    """Prompt tokens before the user content starts (template prefix), capped at ANCHOR_CAP."""
    text = _template(tok, SENTINEL)
    prefix = text[: text.index(SENTINEL)]
    return min(len(tok(prefix, add_special_tokens=False)["input_ids"]), ANCHOR_CAP)


def sink_ids(tok) -> set:
    """Special/added tokens plus every vocabulary token whose text is only punctuation or whitespace."""
    ids = set(tok.all_special_ids)
    ids |= set(tok.get_added_vocab().values())
    for i in range(len(tok)):
        s = tok.decode([i])
        if s and all(c.isspace() or unicodedata.category(c).startswith("P") for c in s):
            ids.add(i)
    return ids


def stop_ids(tok) -> set:
    vocab = tok.get_vocab()
    ids = {EOS_ID}
    ids |= {vocab[t] for t in STOP_TEXTS if t in vocab}
    return ids


# ---------------------------------------------------------------- samples (generated once, cached as jsonl)

def ensure_prepared(data_dir: str) -> None:
    if data_dir not in _PREPARED:
        ruler_gen.prepare_data(data_dir)
        _PREPARED.add(data_dir)


def load_samples(tok, data_dir: str, task: str, length: int, n: int, seed: int, overhead: int) -> list:
    """Samples for (task, length) from the jsonl cache, generating and caching them on the first call.

    Every arm reads the same cached file, so the inputs are identical across arms (sha256 per input is stored).
    """
    d = os.path.join(data_dir, "samples")
    path = os.path.join(d, f"{task}__L{length}__n{n}__s{seed}.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]
    if os.path.isdir(d):
        prefix, suffix = f"{task}__L{length}__n", f"__s{seed}.jsonl"
        for fn in sorted(os.listdir(d)):
            if fn.startswith(prefix) and fn.endswith(suffix):
                mid = fn[len(prefix):-len(suffix)]
                if mid.isdigit() and int(mid) >= n:
                    with open(os.path.join(d, fn), encoding="utf-8") as fh:
                        rows = [json.loads(ln) for ln in fh if ln.strip()]
                    if len(rows) >= n:
                        return rows[:n]
    ensure_prepared(data_dir)
    rows = []
    for i, s in enumerate(ruler_gen.generate(task, length, n, tok, data_dir, seed, overhead)):
        row = dict(s)
        row["index"] = i
        row["input_sha256"] = hashlib.sha256(row["input"].encode("utf-8")).hexdigest()
        rows.append(row)
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)
    return rows


def pregenerate(model_dir: str, data_dir: str, lengths, tasks, n: int, seed: int) -> dict:
    """Prepare the RULER data and cache every (task, length) sample set before any arm starts."""
    ensure_prepared(data_dir)
    tok = load_tokenizer(model_dir)
    overhead = overhead_tokens(tok)
    counts = {}
    for task in tasks:
        for length in lengths:
            counts[f"{task}@{length}"] = len(load_samples(tok, data_dir, task, int(length), n, seed, overhead))
    return counts


# ---------------------------------------------------------------- one sample

def make_cache(arm: str, cfg, model, args, n_prompt: int, max_new: int, anc: int, sinks: set):
    use_cuda = not getattr(args, "no_cuda_kernels", False)
    fast_k = bool(getattr(args, "fast_kernels", False)) and use_cuda
    ward_fp16 = bool(getattr(args, "ward_fp16", False))
    merge_cuda = bool(getattr(args, "merge_cuda", False)) and use_cuda
    well_cap = getattr(args, "well_mass_cap", None)
    rec_boost = float(getattr(args, "recall_boost", 0.0))
    bias_mode = getattr(args, "bias_mode", "default")
    coh_alpha = float(getattr(args, "coherence_alpha", 0.0))
    freq_pow = float(getattr(args, "freq_merge_power", 1.0))
    merge_metric = getattr(args, "merge_metric", "ward")
    if hasattr(model, "make_sgf_cache"):
        if arm in ("full", "orb_compact", "rag"):
            return model.make_full_cache(max_len=n_prompt + max_new + 8, fast_kernels=fast_k)
        if arm in ("sgf", "sgf_orb"):
            return model.make_sgf_cache(anchor_len=anc, G=args.G, W=args.W, B=args.B, S=args.S, chunk=args.chunk,
                                        sink_ids=set(sinks), R=args.R, mass_bias=args.mass_bias,
                                        cuda_kernels=use_cuda, recall_mass_cap=args.recall_mass_cap,
                                        well_mass_cap=well_cap, recall_boost=rec_boost,
                                        fast_kernels=fast_k, ward_fp16=ward_fp16, merge_cuda=merge_cuda,
                                        bias_mode=bias_mode, coherence_alpha=coh_alpha, freq_merge_power=freq_pow,
                                        merge_metric=merge_metric)
        raise ValueError(f"TP2 does not support arm {arm!r}")
    if arm in ("full", "orb_compact", "rag"):
        return FullKV(cfg, model, max_len=n_prompt + max_new + 8, fast_kernels=fast_k)
    if arm in ("sgf", "sgf_orb"):
        return SGFField(cfg, model, anchor_len=anc, G=args.G, W=args.W, B=args.B, S=args.S, chunk=args.chunk,
                        sink_ids=set(sinks), R=args.R, mass_bias=args.mass_bias, cuda_kernels=use_cuda,
                        recall_mass_cap=args.recall_mass_cap, well_mass_cap=well_cap, recall_boost=rec_boost,
                        fast_kernels=fast_k, ward_fp16=ward_fp16, merge_cuda=merge_cuda,
                        bias_mode=bias_mode, coherence_alpha=coh_alpha, freq_merge_power=freq_pow,
                        merge_metric=merge_metric)
    if arm == "stream":
        return Streaming(cfg, model, n_sink=4, window=anc + args.G + args.B + args.W - 4)
    raise ValueError(f"unknown arm {arm!r}")


def orb_split(tok, sample: dict, body_end=None):
    """Prompt text, ids, offsets, user-content span and the token index where the tail (question) starts."""
    text = _template(tok, sample["input"]) + sample["answer_prefix"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    u0 = text.index(sample["input"])
    u1 = u0 + len(sample["input"])
    split = u0 + (orbital.split_tail(sample["input"]) if body_end is None else body_end)
    t_tail = next((i for i, (s, _e) in enumerate(offs) if s >= split), len(ids))
    return text, ids, offs, u0, u1, split, t_tail


def prefill(model, cache, ids, chunk, need_logits=True):
    """Only the last chunk that seeds decoding needs a vocabulary projection."""
    logits = None
    for i in range(0, len(ids), chunk):
        mode = "last" if need_logits and i + chunk >= len(ids) else "none"
        logits = model.forward(ids[i:i + chunk], cache, logits=mode)
    return logits


def _select(args, split_prompt, *, skip_recent: bool = True):
    text, ids, offs, u0, u1, split, t_tail = split_prompt
    recs = orbital.build_store(text, offs, u0, split)
    skip_from = max(0, t_tail - args.W) if skip_recent else None
    if getattr(args, "recall_v2", False):
        sel = orbital.select_v2(
            recs, text[split:u1], k=args.k, max_tokens=args.R,
            min_idf_frac=getattr(args, "recall_min_idf", 0.50),
            rel=getattr(args, "recall_rel", 0.35),
            neighbors=getattr(args, "recall_neighbors", 1),
            skip_from=skip_from,
        )
    else:
        sel = orbital.select(recs, text[split:u1], k=args.k, max_tokens=args.R, skip_from=skip_from)
    info = {"records": len(recs), "selected": len(sel), "selected_tokens": sum(r.tok_end - r.tok_start for r in sel),
            "tail_tokens": len(ids) - t_tail}
    return sel, info


def _orb_prefill(model, args, split_prompt, ids, cache, anc, devices):
    """Read the body into the field, rehydrate selected records and then read the tail."""
    t_tail = split_prompt[-1]
    logits = prefill(model, cache, ids[:t_tail], args.chunk, need_logits=t_tail == len(ids))
    _sync(devices)
    t0 = time.time()
    sel, info = _select(args, split_prompt)
    ks, vs = orbital.rehydrate(model, ids, sel, anc, args.pre_tokens, joint=args.rehydrate == "joint")
    if ks is not None:
        cache.set_recalled(ks, vs)
    _sync(devices)
    recall_s = time.time() - t0
    # Optional diagnostic. Replay just the question and answer from identical field state.
    control = None
    if args.compare_recall_cap and cache.r and t_tail < len(ids):
        control = copy.deepcopy(cache)
        control.recall_mass_cap = None
    if t_tail < len(ids):
        logits = prefill(model, cache, ids[t_tail:], args.chunk)
    info.update(recall_s=round(recall_s, 3), rehydrate=args.rehydrate)
    return logits, info, sel, control


def _sync(devices) -> None:
    for d in devices:
        torch.cuda.synchronize(torch.device(d))


def _decode(model, cache, tok, logits, max_new, stops, devices, use_graph: bool = False):
    tok_id = int(logits) if isinstance(logits, int) else int(torch.argmax(logits.reshape(-1, logits.shape[-1])[-1]).item())
    gen = []
    t1 = time.time()
    is_tp2 = hasattr(model, "shard_cfg")
    dev0 = torch.device(devices[0])
    graph = None
    g_tok = None
    g_next = None
    while tok_id not in stops:
        gen.append(tok_id)
        if len(gen) >= max_new:
            break
        if is_tp2:
            tok_id = int(model.forward(torch.tensor([tok_id], dtype=torch.long), cache, logits="argmax"))
            continue
        if (use_graph and isinstance(cache, (SGFField, FullKV)) and cache.can_graph_decode(dev0)
                and len(gen) >= 2 and max_new - len(gen) >= 2):
            if graph is None:
                cache.setup_graph_buffers(dev0)
                g_tok = torch.tensor([tok_id], dtype=torch.long, device=dev0)
                cache.prepare_graph_step(dev0)
                s = torch.cuda.Stream(dev0)
                s.wait_stream(torch.cuda.current_stream(dev0))
                graph = torch.cuda.CUDAGraph()
                cache._in_graph = True
                try:
                    with torch.cuda.stream(s):
                        with torch.cuda.graph(graph, stream=s):
                            g_next = model.forward_graphed_step(g_tok, cache)
                finally:
                    cache._in_graph = False
                torch.cuda.current_stream(dev0).wait_stream(s)
                graph.replay()
            else:
                g_tok.fill_(tok_id)
                cache.prepare_graph_step(dev0)
                graph.replay()
            need_recap = cache.commit_graph_step(tok_id)
            tok_id = int(g_next.item())
            if need_recap:
                graph = None
            continue
        logits = model.forward(torch.tensor([tok_id], dtype=torch.long), cache)
        tok_id = int(torch.argmax(logits.reshape(-1, logits.shape[-1])[-1]).item())
    _sync(devices)
    decode_s = time.time() - t1
    pred = tok.decode(gen, skip_special_tokens=True)
    return pred, len(gen), decode_s


def generate(model, tok, args, devices, content, answer_prefix, max_new, anc, sinks, stops, *, body_end=None):
    """Run one unlabeled request. An explicit body boundary also supports short or multiline questions."""
    start = time.perf_counter()
    if max_new < 1:
        raise ValueError("max_new must be positive")
    sample = {"input": content, "answer_prefix": answer_prefix}
    split_prompt = orb_split(tok, sample, body_end) if args.arm in ("sgf_orb", "orb_compact", "rag") else None
    ids = torch.tensor(split_prompt[1] if split_prompt else prompt_ids(tok, sample), dtype=torch.long)
    prompt_tokens = len(ids)
    tokenize_s = time.perf_counter() - start
    orb, sel, control = None, [], None
    if args.arm in ("orb_compact", "rag"):
        # Explicitly lossy retrieval-before-read path. Never use outputs or the task name for selection.
        # `rag` is a pure BM25 RAG baseline (prefix + retrieved spans + question tail; no recent W window).
        # `orb_compact` additionally retains the last W body tokens before the tail.
        t_select = time.perf_counter()
        is_rag = (args.arm == "rag")
        sel, orb = _select(args, split_prompt, skip_recent=not is_rag)
        pref_end = getattr(args, "compact_prefix", None)
        pref_end = anc + args.pre_tokens if pref_end is None else anc + pref_end
        tail_from = split_prompt[-1] if is_rag else max(0, split_prompt[-1] - args.W)
        ids = orbital.compact_prompt(ids, sel, pref_end, tail_from, args.compact_context)
        # Drop the full tokenizer offsets and backing token storage before inference.
        split_prompt = None
        orb["context"] = args.compact_context
        orb.update(recall_s=round(time.perf_counter() - t_select, 3), rehydrate="rag" if is_rag else "compact")
    prepare_s = time.perf_counter() - start
    for d in devices:
        torch.cuda.reset_peak_memory_stats(torch.device(d))
    cache = make_cache(args.arm, model.cfg, model, args, len(ids), max_new, anc, sinks)
    try:
        _sync(devices)
        t0 = time.time()
        logits = None
        if args.arm == "sgf_orb":
            logits, orb, sel, control = _orb_prefill(model, args, split_prompt, ids, cache, anc, devices)
        else:
            logits = prefill(model, cache, ids, args.chunk)
        _sync(devices)
        prefill_s = time.time() - t0 + prepare_s

        use_graph = bool(getattr(args, "cuda_graph", False)) and not getattr(args, "no_cuda_kernels", False)
        pred, count, decode_s = _decode(model, cache, tok, logits, max_new, stops, devices, use_graph=use_graph)
        extra = {}
        if control is not None:
            control_logits = prefill(model, control, ids[split_prompt[-1]:], args.chunk)
            plain, _, _ = _decode(model, control, tok, control_logits, max_new, stops, devices, use_graph=use_graph)
            extra["uncapped_pred"] = plain
        if args.recall_mass_cap is not None:
            extra["recall_mass_cap"] = args.recall_mass_cap
        stats = dict(cache.stats())
        mem = {d: int(torch.cuda.max_memory_allocated(torch.device(d))) for d in devices}
    finally:
        del cache
        gc.collect()
    return {
        "arm": args.arm, "prompt_tokens": prompt_tokens, "prefill_tokens": len(ids), "pred": pred,
        "tokenize_s": round(tokenize_s, 4),
        "prefill_s": round(prefill_s, 4),
        "prefill_tok_s": round(len(ids) / prefill_s, 2) if prefill_s > 0 else None,
        **extra, "decode_tokens": count, "decode_s": round(decode_s, 4),
        "decode_tok_s": round(count / decode_s, 2) if decode_s > 0 else None,
        "cache": stats, "orbital": orb, "max_mem_alloc": mem, "wall_s": round(time.perf_counter() - start, 3),
    }, sel


def run_sample(model, cfg, tok, args, devices, sample: dict, length: int, task: str, anc: int, sinks: set,
               stops: set) -> dict:
    row, selected = generate(model, tok, args, devices, sample["input"], sample["answer_prefix"],
                             int(sample["max_new_tokens"]), anc, sinks, stops)
    # Only the benchmark evaluator has access to task labels and reference answers.
    if row["orbital"] is not None:
        text = " ".join(r.text for r in selected).lower()
        refs = [str(o).lower() for o in sample["outputs"]]
        row["orbital"]["ref_in_selected"] = round(sum(o in text for o in refs) / max(len(refs), 1), 3)
    row.update(length=length, task=task, index=sample["index"], input_sha256=sample["input_sha256"],
               outputs=sample["outputs"], score=ruler_gen.score(task, row["pred"], sample["outputs"]))
    if "uncapped_pred" in row:
        row["uncapped_score"] = ruler_gen.score(task, row["uncapped_pred"], sample["outputs"])
    return row


# ---------------------------------------------------------------- resume / output / summary

def _load_done(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue  # a line cut off by a kill
            if "event" in r:
                continue
            done.add((r.get("arm"), r.get("length"), r.get("task"), r.get("index")))
    return done


def _write(fh, rec: dict) -> None:
    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    fh.flush()


def summarize(path: str) -> dict:
    groups: dict = {}
    errors: dict = {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if "event" in r:
                continue
            key = (r.get("arm"), r.get("length"))
            if "error" in r:
                errors[key] = errors.get(key, 0) + 1
                continue
            groups.setdefault(key, []).append(r)

    def med(rs, field):
        vals = [r[field] for r in rs if r.get(field) is not None]
        return round(statistics.median(vals), 3) if vals else None

    out = {}
    for (arm, length), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or 0)):
        per_task: dict = {}
        for r in rs:
            per_task.setdefault(r["task"], []).append(float(r["score"]))
        task_means = {t: round(statistics.mean(v), 4) for t, v in sorted(per_task.items())}
        resident = [r.get("cache", {}).get("resident_bytes") for r in rs]
        resident = [v for v in resident if v is not None]
        out[f"{arm}@{length}"] = {
            "arm": arm, "length": length, "n": len(rs), "errors": errors.get((arm, length), 0),
            "per_task": task_means,
            "overall": round(statistics.mean(task_means.values()), 4) if task_means else None,
            "median_prefill_tok_s": med(rs, "prefill_tok_s"),
            "median_decode_tok_s": med(rs, "decode_tok_s"),
            "median_resident_bytes": int(statistics.median(resident)) if resident else None,
        }
    return out


# ---------------------------------------------------------------- driver

def run(args) -> dict:
    t_start = time.time()
    devices = tuple(x.strip() for x in args.devices.split(",") if x.strip())
    dtype = DTYPES[args.dtype]
    tok = load_tokenizer(args.model)
    overhead = overhead_tokens(tok)
    anc = anchor_len(tok) if getattr(args, "anchor_len", None) is None else int(args.anchor_len)
    sinks = sink_ids(tok) if args.sink_filter and args.arm in ("sgf", "sgf_orb") else set()
    stops = stop_ids(tok)
    cfg = NBConfig.from_json(os.path.join(args.model, "config.json"))
    if args.tp2:
        from sgf.tp2 import NBModelTP2
        model = NBModelTP2.from_pretrained(args.model, dtype=dtype, devices=devices)
    else:
        model = NBModel.from_pretrained(args.model, dtype=dtype, devices=devices)
        model.pack_projections()
    if args.no_cuda_kernels:
        model.use_cuda_ops = False
    elif args.fast_kernels:
        model.use_cuda_ops = True
    if args.quant != "none":
        q0 = time.perf_counter()
        model.quantize(args.quant)
        say(f"quantize={args.quant} setup={time.perf_counter() - q0:.2f}s")
    if not args.no_cuda_kernels:
        start = time.perf_counter()
        enabled = [bool(cuda_ops.kernels(d)) and (not args.fast_kernels or bool(cuda_ops.extra_kernels(d)))
                   for d in model.devices]
        say(f"SGF CUDA kernels={enabled} setup={time.perf_counter() - start:.2f}s")
    say(f"arm={args.arm} devices={devices} tp2={args.tp2} quant={args.quant} fast={args.fast_kernels} "
        f"ward_fp16={args.ward_fp16} merge_cuda={args.merge_cuda} graph={args.cuda_graph} "
        f"recall_v2={args.recall_v2} recall_cap={args.recall_mass_cap} well_cap={args.well_mass_cap} "
        f"rec_boost={args.recall_boost} dtype={args.dtype} anchor_len={anc} sinks={len(sinks)} "
        f"stops={sorted(stops)} overhead={overhead}")

    tasks = list(TASKS) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    lengths = sorted({int(x) for x in args.lengths.split(",") if x.strip()})
    done = _load_done(args.out)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.exists(args.out) and os.path.getsize(args.out) > 0:
        with open(args.out, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":  # previous run was killed mid-line
                with open(args.out, "a", encoding="utf-8") as fo:
                    fo.write("\n")

    stopped = False
    last_wall = {}   # length -> longest sample wall time seen so far
    with open(args.out, "a", encoding="utf-8") as fh:
        for length in lengths:
            for task in tasks:
                samples = load_samples(tok, args.data_dir, task, length, args.n, args.seed, overhead)
                for sample in samples:
                    key = (args.arm, length, task, sample["index"])
                    if key in done:
                        continue
                    elapsed = time.time() - t_start
                    # stop when the next sample would not finish: long samples (1M tokens ~ tens of minutes) must
                    # not start just before the deadline and be killed half way
                    if elapsed + last_wall.get(length, 0.0) > args.budget_s:
                        _write(fh, {"event": "budget_stop", "arm": args.arm, "length": length, "task": task,
                                    "index": sample["index"], "elapsed_s": round(elapsed, 1)})
                        say(f"budget stop at {elapsed:.0f} s")
                        stopped = True
                        break
                    t_s = time.time()
                    try:
                        rec = run_sample(model, cfg, tok, args, devices, sample, length, task, anc, sinks, stops)
                        say(f"{args.arm} L={length} {task} #{sample['index']} score={rec['score']} "
                            f"prefill={rec['prefill_tok_s']} tok/s decode={rec['decode_tok_s']} tok/s")
                    except Exception:
                        rec = {"arm": args.arm, "length": length, "task": task, "index": sample["index"],
                               "error": traceback.format_exc()}
                        say(f"ERROR {args.arm} L={length} {task} #{sample['index']}: see out file")
                        torch.cuda.empty_cache()
                    _write(fh, rec)
                    done.add(key)
                    last_wall[length] = max(last_wall.get(length, 0.0), time.time() - t_s)
                if stopped:
                    break
            if stopped:
                break

    summary = summarize(args.out)
    with open(args.out + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, default=str)
    say(f"summary -> {args.out}.summary.json")
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RULER arms on Nanbeige4.3-3B (full | stream | rag | sgf | sgf_orb | orb_compact)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["full", "stream", "rag", "sgf", "sgf_orb", "orb_compact"])
    ap.add_argument("--lengths", default="4096,8192")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--devices", default="cuda:0")
    ap.add_argument("--dtype", default="fp16", choices=sorted(DTYPES))
    ap.add_argument("--data-dir", default="/tmp/ruler_data")
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--budget-s", type=float, default=36000.0)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--G", type=int, default=1024)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--S", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sink-filter", type=int, default=1)
    ap.add_argument("--R", type=int, default=384)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--pre-tokens", type=int, default=64)
    ap.add_argument("--anchor-len", type=int, default=None,
                    help="Override exact unmerged leading anchor token count in sgf/sgf_orb (default: chat template prefix)")
    ap.add_argument("--mass-bias", type=float, default=1.0)
    ap.add_argument("--recall-mass-cap", type=float,
                    help="Cap well mass for attention only while recalled text is present (sgf_orb)")
    ap.add_argument("--compare-recall-cap", action="store_true",
                    help="Diagnostic only: also generate uncapped from the same snapshot. Wall time includes both.")
    ap.add_argument("--compact-context", type=int, default=0,
                    help="Extra source tokens on either side of each selected span for orb_compact")
    ap.add_argument("--compact-prefix", type=int, default=None,
                    help="Leading body tokens kept after anchor in orb_compact (default: --pre-tokens)")
    ap.add_argument("--no-cuda-kernels", action="store_true", help="Use portable torch Ward and RoPE")
    ap.add_argument("--rehydrate", choices=("joint", "separate"), default="joint")
    ap.add_argument("--fast-kernels", action="store_true",
                    help="Enable fused RMSNorm/SwiGLU, Split-K decode attention, and 8-aligned prefill kernels")
    ap.add_argument("--merge-cuda", action="store_true", help="Enable fused CUDA scatter/compact in _merge_once")
    ap.add_argument("--quant", choices=("none", "w4a16", "w4a16_lm8", "w4a16_lm16",
                                        "w4a16_hybrid", "w4a16_hybrid_lm8"), default="none")
    ap.add_argument("--tp2", action="store_true", help="Tensor-parallel 2-GPU execution across 2 devices")
    ap.add_argument("--ward-fp16", action="store_true", help="Use centered FP16 Tensor Core GEMM in Ward merge")
    ap.add_argument("--cuda-graph", action="store_true", help="Capture CUDA graph for T=1 decode steps")
    ap.add_argument("--well-mass-cap", type=float, help="Cap well mass for attention on all reads (>= 1)")
    ap.add_argument("--bias-mode", choices=("default", "centered", "sublinear", "recall_sublinear"), default="default",
                    help="Well mass attention bias mode (default: log(m); centered: log(m/mean(m)); sublinear: log(1+log(m)))")
    ap.add_argument("--coherence-alpha", type=float, default=0.0,
                    help="Discount well effective mass by intra-well key coherence (1 - disp)^alpha (0 disables)")
    ap.add_argument("--freq-merge-power", type=float, default=1.0,
                    help="Protect higher-mass repeated wells in Ward merge via max(m_i,m_j)^(p-1) (1.0 = standard Ward)")
    ap.add_argument("--merge-metric",
                    choices=("ward", "sqrt_ward", "l2", "cosine", "inv_ward", "cosine_inv"),
                    default="ward",
                    help="Partner-selection geometry for well merging (default: ward; cosine_inv protects rare outliers)")
    ap.add_argument("--recall-boost", type=float, default=0.0, help="Additive logit boost on recalled pool tokens")
    ap.add_argument("--recall-v2", action="store_true", help="Use coverage-aware multi-hop + neighbor retrieval")
    ap.add_argument("--recall-neighbors", type=int, default=1, help="Adjacent sentences to expand in recall-v2")
    ap.add_argument("--recall-rel", type=float, default=0.35, help="Relative raw BM25 threshold in recall-v2")
    ap.add_argument("--recall-min-idf", type=float, default=0.50, help="Min IDF fraction for multi-hop in recall-v2")
    args = ap.parse_args(argv)
    if args.well_mass_cap is not None and not args.well_mass_cap >= 1:
        ap.error("--well-mass-cap must be >= 1")
    if args.cuda_graph and not args.fast_kernels:
        args.fast_kernels = True
    if args.recall_mass_cap is not None and (args.arm != "sgf_orb" or not args.recall_mass_cap >= 1):
        ap.error("--recall-mass-cap requires sgf_orb and a value >= 1")
    if args.compare_recall_cap and args.recall_mass_cap is None:
        ap.error("--compare-recall-cap requires --recall-mass-cap")
    return args


def main(argv=None) -> dict:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
