"""RULER harness for the SGF experiment: one cache arm (full | stream | sgf) on Nanbeige4.3-3B.

Per sample: chat prompt -> prefill in --chunk pieces through the arm's cache -> greedy decode -> ruler_gen.score ->
one JSON line. Resumable: (arm, length, task, index) keys already in --out are skipped. Stops cleanly when the
elapsed time passes --budget-s and then writes <out>.summary.json.

Importable: `from sgf import run_ruler`; `run_ruler.main([...])`, `run_ruler.pregenerate(...)`.
CLI:        python -m sgf.run_ruler --help
"""

from __future__ import annotations

import argparse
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

from sgf import orbital, ruler_gen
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
    if arm == "full":
        return FullKV(cfg, model, max_len=n_prompt + max_new + 8)
    if arm in ("sgf", "sgf_orb"):
        return SGFField(cfg, model, anchor_len=anc, G=args.G, W=args.W, B=args.B, S=args.S, chunk=args.chunk,
                        sink_ids=set(sinks), R=args.R, mass_bias=args.mass_bias)
    if arm == "stream":
        return Streaming(cfg, model, n_sink=4, window=anc + args.G + args.B + args.W - 4)
    raise ValueError(f"unknown arm {arm!r}")


def orb_split(tok, sample: dict):
    """Prompt text, ids, offsets, user-content span and the token index where the tail (question) starts."""
    text = _template(tok, sample["input"]) + sample["answer_prefix"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    u0 = text.index(sample["input"])
    u1 = u0 + len(sample["input"])
    split = u0 + orbital.split_tail(sample["input"])
    t_tail = next((i for i, (s, _e) in enumerate(offs) if s >= split), len(ids))
    return text, ids, offs, u0, u1, split, t_tail


def _orb_prefill(model, tok, args, sample, cache, dev0, anc, devices):
    """Document mode: read the body into the field, write its sentences to orbital memory, recall for the tail,
    rehydrate the selected records into the recalled pool, then read the tail."""
    text, ids, offs, u0, u1, split, t_tail = orb_split(tok, sample)
    logits = None
    for i in range(0, t_tail, args.chunk):
        logits = model.forward(torch.tensor(ids[i:min(i + args.chunk, t_tail)], dtype=torch.long, device=dev0), cache)
    _sync(devices)
    t0 = time.time()
    recs = orbital.build_store(text, offs, u0, split)
    sel = orbital.select(recs, text[split:u1], k=args.k, max_tokens=args.R, skip_from=max(0, t_tail - args.W))
    ks, vs = orbital.rehydrate(model, torch.tensor(ids), sel, anc, args.pre_tokens, joint=args.rehydrate == "joint")
    if ks is not None:
        cache.set_recalled(ks, vs)
    _sync(devices)
    recall_s = time.time() - t0
    for i in range(t_tail, len(ids), args.chunk):
        logits = model.forward(torch.tensor(ids[i:i + args.chunk], dtype=torch.long, device=dev0), cache)
    sel_text = " ".join(r.text for r in sel).lower()
    outs = [str(o).lower() for o in sample["outputs"]]
    info = {"records": len(recs), "selected": len(sel), "selected_tokens": sum(r.tok_end - r.tok_start for r in sel),
            "tail_tokens": len(ids) - t_tail, "recall_s": round(recall_s, 3), "rehydrate": args.rehydrate,
            "ref_in_selected": round(sum(o in sel_text for o in outs) / max(len(outs), 1), 3)}
    return logits, info


def _sync(devices) -> None:
    for d in devices:
        torch.cuda.synchronize(torch.device(d))


def run_sample(model, cfg, tok, args, devices, sample: dict, length: int, task: str, anc: int, sinks: set,
               stops: set) -> dict:
    ids = prompt_ids(tok, sample)
    max_new = int(sample["max_new_tokens"])
    dev0 = torch.device(devices[0])
    for d in devices:
        torch.cuda.reset_peak_memory_stats(torch.device(d))
    t_wall = time.time()
    cache = make_cache(args.arm, cfg, model, args, len(ids), max_new, anc, sinks)
    try:
        _sync(devices)
        t0 = time.time()
        logits = None
        orb = None
        if args.arm == "sgf_orb":
            logits, orb = _orb_prefill(model, tok, args, sample, cache, dev0, anc, devices)
        else:
            for i in range(0, len(ids), args.chunk):
                logits = model.forward(torch.tensor(ids[i:i + args.chunk], dtype=torch.long, device=dev0), cache)
        _sync(devices)
        prefill_s = time.time() - t0

        tok_id = int(torch.argmax(logits.reshape(-1, logits.shape[-1])[-1]).item())
        gen = []
        t1 = time.time()
        while tok_id not in stops:
            gen.append(tok_id)
            if len(gen) >= max_new:
                break
            logits = model.forward(torch.tensor([tok_id], dtype=torch.long, device=dev0), cache)
            tok_id = int(torch.argmax(logits.reshape(-1, logits.shape[-1])[-1]).item())
        _sync(devices)
        decode_s = time.time() - t1

        pred = tok.decode(gen, skip_special_tokens=True)
        score = ruler_gen.score(task, pred, sample["outputs"])
        stats = dict(cache.stats())
        mem = {d: int(torch.cuda.max_memory_allocated(torch.device(d))) for d in devices}
    finally:
        del cache
        gc.collect()
    return {
        "arm": args.arm, "length": length, "task": task, "index": sample["index"],
        "input_sha256": sample["input_sha256"], "prompt_tokens": len(ids), "pred": pred,
        "outputs": sample["outputs"], "score": score,
        "prefill_s": round(prefill_s, 4),
        "prefill_tok_s": round(len(ids) / prefill_s, 2) if prefill_s > 0 else None,
        "decode_tokens": len(gen), "decode_s": round(decode_s, 4),
        "decode_tok_s": round(len(gen) / decode_s, 2) if decode_s > 0 else None,
        "cache": stats, "orbital": orb, "max_mem_alloc": mem, "wall_s": round(time.time() - t_wall, 3),
    }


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
    anc = anchor_len(tok)
    sinks = sink_ids(tok) if args.sink_filter else set()
    stops = stop_ids(tok)
    cfg = NBConfig.from_json(os.path.join(args.model, "config.json"))
    model = NBModel.from_pretrained(args.model, dtype=dtype, devices=devices)
    say(f"arm={args.arm} devices={devices} dtype={args.dtype} anchor_len={anc} sinks={len(sinks)} "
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
    ap = argparse.ArgumentParser(description="RULER arms on Nanbeige4.3-3B (full | stream | sgf)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["full", "stream", "sgf", "sgf_orb"])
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
    ap.add_argument("--mass-bias", type=float, default=1.0)
    ap.add_argument("--rehydrate", choices=("joint", "separate"), default="joint")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
