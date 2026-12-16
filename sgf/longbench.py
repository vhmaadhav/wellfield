"""Whole-document LongBench subset runner for SGF baselines (tasks retrieval cannot fake).

Dataset: THUDM/LongBench (MIT License, Copyright 2023 THU-KEG & Zhipu AI), pinned to HuggingFace
commit `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` (`data.zip`).

Supported tasks (whole-document aggregation / synthesis):
  passage_count  Count unique (non-duplicate) Wikipedia paragraphs across a long sequence (~10K-16K tok).
                 Official LongBench `count_score` metric (scaled 0..100).
  gov_report     Summarize a long US Government Accountability Office report (~6K-24K tok).
                 Official LongBench `rouge_l` F1 metric (scaled 0..100).

Splits are disjoint deterministic index slices into each LongBench test jsonl:
  dev   indices [0, n)
  test  indices [50, 50 + n)

CLI: python -m sgf.longbench --model /tmp/nb43 --arm sgf_orb --tasks passage_count,gov_report --split test --n 10
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import statistics
import sys
import time
import traceback
import urllib.request
import zipfile

import torch

from sgf import cuda_ops, run_ruler
from sgf.nb_model import NBConfig, NBModel

LONGBENCH_SHA = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
LONGBENCH_LICENSE = "MIT (THU-KEG & Zhipu AI, https://github.com/THUDM/LongBench)"
LONGBENCH_ZIP_URL = f"https://huggingface.co/datasets/THUDM/LongBench/resolve/{LONGBENCH_SHA}/data.zip"

TASK_SPECS = {
    "passage_count": {
        "file": "data/passage_count.jsonl",
        "max_new_tokens": 32,
        "metric": "count_score",
        "prefix": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. "
                  "Please carefully read these paragraphs and determine how many unique paragraphs there are "
                  "after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n",
        "question": "\n\nPlease enter the final count of unique paragraphs after removing duplicates. "
                    "The output format should only contain the number, such as 1, 2, 3, and so on.",
        "answer_prefix": " The final answer is: ",
    },
    "gov_report": {
        "file": "data/gov_report.jsonl",
        "max_new_tokens": 256,
        "metric": "rouge_l",
        "prefix": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n",
        "question": "\n\nNow, write a one-page summary of the report.",
        "answer_prefix": "\nSummary:",
    },
}

SPLIT_OFFSETS = {"dev": 0, "test": 50}


# ---------------------------------------------------------------- dataset download / loading

def ensure_longbench(data_dir: str, tasks=None) -> str:
    """Download and extract requested LongBench jsonl files once into `<data_dir>/longbench`."""
    tasks = list(TASK_SPECS) if tasks is None else list(tasks)
    lb_dir = os.path.join(data_dir, "longbench")
    os.makedirs(lb_dir, exist_ok=True)
    needed = [t for t in tasks if not os.path.exists(os.path.join(lb_dir, f"{t}.jsonl"))]
    if not needed:
        return lb_dir
    zip_path = os.path.join(lb_dir, "data.zip")
    if not os.path.exists(zip_path):
        tmp = zip_path + ".tmp"
        urllib.request.urlretrieve(LONGBENCH_ZIP_URL, tmp)
        os.replace(tmp, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for t in needed:
            member = TASK_SPECS[t]["file"]
            out_p = os.path.join(lb_dir, f"{t}.jsonl")
            tmp = out_p + ".tmp"
            with zf.open(member) as src, open(tmp, "wb") as dst:
                dst.write(src.read())
            os.replace(tmp, out_p)
    return lb_dir


def load_longbench_samples(data_dir: str, task: str, n: int, split: str = "test",
                           max_chars: int | None = None) -> list[dict]:
    if task not in TASK_SPECS:
        raise ValueError(f"unknown LongBench task {task!r}")
    if split not in SPLIT_OFFSETS:
        raise ValueError(f"unknown split {split!r}")
    lb_dir = ensure_longbench(data_dir, [task])
    path = os.path.join(lb_dir, f"{task}.jsonl")
    with open(path, encoding="utf-8") as fh:
        raw = [json.loads(ln) for ln in fh if ln.strip()]
    if max_chars is not None:
        raw = [r for r in raw if len(r.get("context", "")) <= max_chars]
    off = SPLIT_OFFSETS[split]
    chosen = raw[off:off + n]
    spec = TASK_SPECS[task]
    samples = []
    for idx, r in enumerate(chosen):
        body = spec["prefix"] + r["context"]
        content = body + spec["question"]
        samples.append({
            "index": off + idx,
            "task": task,
            "split": split,
            "id": r.get("_id", str(off + idx)),
            "input": content,
            "body_end": len(body),
            "answer_prefix": spec["answer_prefix"],
            "outputs": list(r["answers"]),
            "max_new_tokens": spec["max_new_tokens"],
            "metric": spec["metric"],
            "input_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })
    return samples


# ---------------------------------------------------------------- official metrics (pure Python)

def count_score(prediction: str, ground_truth: str) -> float:
    """Official LongBench `count_score` (0..100): 100 / count(numbers) if exact target appears in extracted ints."""
    numbers = re.findall(r"\d+", prediction)
    right_num = sum(1 for num in numbers if str(num) == str(ground_truth).strip())
    return 0.0 if not numbers else 100.0 * (right_num / len(numbers))


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge_l_f1(prediction: str, ground_truth: str) -> float:
    """Exact token-level LCS ROUGE-L F1 (0..100), space-optimized O(min(m, n)) DP."""
    pred = _norm_tokens(prediction)
    ref = _norm_tokens(ground_truth)
    if not pred or not ref:
        return 0.0
    # Cap extremely long sequences to keep CPU DP instant while preserving full summaries
    pred = pred[:1024]
    ref = ref[:2048]
    if len(pred) < len(ref):
        short, long_ = pred, ref
    else:
        short, long_ = ref, pred
    prev = [0] * (len(short) + 1)
    for tok in long_:
        cur = [0] * (len(short) + 1)
        for j, s_tok in enumerate(short, 1):
            if tok == s_tok:
                cur[j] = prev[j - 1] + 1
            else:
                a, b = prev[j], cur[j - 1]
                cur[j] = a if a >= b else b
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(pred)
    rec = lcs / len(ref)
    return 100.0 * (2.0 * prec * rec / (prec + rec))


def score_longbench(task: str, prediction: str, outputs: list[str]) -> float:
    metric = TASK_SPECS[task]["metric"]
    fn = count_score if metric == "count_score" else rouge_l_f1
    if not outputs:
        return 0.0
    return round(max(fn(prediction, str(gt)) for gt in outputs), 4)


# ---------------------------------------------------------------- driver

def summarize_longbench(path: str) -> dict:
    groups: dict = {}
    errors: dict = {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if "event" in r:
                continue
            key = (r.get("arm"), r.get("split"))
            if "error" in r:
                errors[key] = errors.get(key, 0) + 1
                continue
            groups.setdefault(key, []).append(r)

    def med(rs, field):
        vals = [r[field] for r in rs if r.get(field) is not None]
        return round(statistics.median(vals), 3) if vals else None

    out = {"dataset": "THUDM/LongBench", "sha": LONGBENCH_SHA, "license": LONGBENCH_LICENSE}
    for (arm, split), rs in sorted(groups.items()):
        per_task: dict = {}
        for r in rs:
            per_task.setdefault(r["task"], []).append(float(r["score"]))
        task_means = {t: round(statistics.mean(v), 4) for t, v in sorted(per_task.items())}
        resident = [r.get("cache", {}).get("resident_bytes") for r in rs if r.get("cache", {}).get("resident_bytes") is not None]
        out[f"{arm}@{split}"] = {
            "arm": arm, "split": split, "n": len(rs), "errors": errors.get((arm, split), 0),
            "per_task": task_means,
            "overall": round(statistics.mean(task_means.values()), 4) if task_means else None,
            "median_prompt_tokens": med(rs, "prompt_tokens"),
            "median_prefill_tokens": med(rs, "prefill_tokens"),
            "median_wall_s": med(rs, "wall_s"),
            "median_prefill_tok_s": med(rs, "prefill_tok_s"),
            "median_decode_tok_s": med(rs, "decode_tok_s"),
            "median_resident_bytes": int(statistics.median(resident)) if resident else None,
        }
    return out


def run(args) -> dict:
    t_start = time.time()
    devices = tuple(x.strip() for x in args.devices.split(",") if x.strip())
    dtype = run_ruler.DTYPES[args.dtype]
    tok = run_ruler.load_tokenizer(args.model)
    anc = run_ruler.anchor_len(tok) if args.anchor_len is None else int(args.anchor_len)
    sinks = run_ruler.sink_ids(tok) if args.sink_filter and args.arm in ("sgf", "sgf_orb") else set()
    stops = run_ruler.stop_ids(tok)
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
        model.quantize(args.quant)
    if not args.no_cuda_kernels:
        enabled = [bool(cuda_ops.kernels(d)) and (not args.fast_kernels or bool(cuda_ops.extra_kernels(d)))
                   for d in model.devices]
        run_ruler.say(f"LongBench CUDA kernels={enabled}")

    tasks = list(TASK_SPECS) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    ensure_longbench(args.data_dir, tasks)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if "event" not in r:
                    done.add((r.get("arm"), r.get("split"), r.get("task"), r.get("index")))

    last_wall = 0.0
    stopped = False
    with open(args.out, "a", encoding="utf-8") as fh:
        for task in tasks:
            samples = load_longbench_samples(args.data_dir, task, args.n, args.split, max_chars=args.max_chars)
            for sample in samples:
                key = (args.arm, args.split, task, sample["index"])
                if key in done:
                    continue
                elapsed = time.time() - t_start
                if elapsed + last_wall > args.budget_s:
                    run_ruler._write(fh, {"event": "budget_stop", "arm": args.arm, "split": args.split,
                                          "task": task, "index": sample["index"], "elapsed_s": round(elapsed, 1)})
                    stopped = True
                    break
                t_s = time.time()
                try:
                    row, _ = run_ruler.generate(
                        model, tok, args, devices, sample["input"], sample["answer_prefix"],
                        int(sample["max_new_tokens"]), anc, sinks, stops, body_end=sample["body_end"],
                    )
                    row.update(
                        dataset="THUDM/LongBench", dataset_sha=LONGBENCH_SHA, split=args.split,
                        length=row["prompt_tokens"], task=task, index=sample["index"],
                        sample_id=sample["id"], input_sha256=sample["input_sha256"],
                        outputs=sample["outputs"], metric=sample["metric"],
                        score=score_longbench(task, row["pred"], sample["outputs"]),
                    )
                    run_ruler.say(f"LB {args.arm} {args.split} {task} #{sample['index']} "
                                  f"tok={row['prompt_tokens']}->{row['prefill_tokens']} score={row['score']} "
                                  f"wall={row['wall_s']}s")
                except Exception:
                    row = {"arm": args.arm, "split": args.split, "task": task, "index": sample["index"],
                           "error": traceback.format_exc()}
                    run_ruler.say(f"ERROR LB {args.arm} {task} #{sample['index']}")
                    torch.cuda.empty_cache()
                run_ruler._write(fh, row)
                done.add(key)
                last_wall = max(last_wall, time.time() - t_s)
                gc.collect()
            if stopped:
                break

    summary = summarize_longbench(args.out)
    with open(args.out + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, default=str)
    run_ruler.say(f"summary -> {args.out}.summary.json")
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="LongBench whole-document runner (passage_count, gov_report)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["full", "stream", "rag", "sgf", "sgf_orb", "orb_compact"])
    ap.add_argument("--tasks", default="passage_count,gov_report")
    ap.add_argument("--split", default="test", choices=sorted(SPLIT_OFFSETS))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=110000,
                    help="Filter samples above this character count so Full-KV fits on 2xT4 (~28K tok)")
    ap.add_argument("--devices", default="cuda:0")
    ap.add_argument("--dtype", default="fp16", choices=sorted(run_ruler.DTYPES))
    ap.add_argument("--data-dir", default="/tmp/ruler_data")
    ap.add_argument("--out", default="longbench.jsonl")
    ap.add_argument("--budget-s", type=float, default=18000.0)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--G", type=int, default=1024)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--S", type=int, default=4096)
    ap.add_argument("--sink-filter", type=int, default=1)
    ap.add_argument("--R", type=int, default=512)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--pre-tokens", type=int, default=64)
    ap.add_argument("--anchor-len", type=int, default=None)
    ap.add_argument("--mass-bias", type=float, default=1.0)
    ap.add_argument("--recall-mass-cap", type=float, default=None)
    ap.add_argument("--compare-recall-cap", action="store_true")
    ap.add_argument("--compact-context", type=int, default=0)
    ap.add_argument("--compact-prefix", type=int, default=None)
    ap.add_argument("--no-cuda-kernels", action="store_true")
    ap.add_argument("--rehydrate", choices=("joint", "separate"), default="joint")
    ap.add_argument("--fast-kernels", action="store_true")
    ap.add_argument("--merge-cuda", action="store_true")
    ap.add_argument("--quant", choices=("none", "w4a16", "w4a16_lm8", "w4a16_lm16",
                                        "w4a16_hybrid", "w4a16_hybrid_lm8"), default="none")
    ap.add_argument("--tp2", action="store_true")
    ap.add_argument("--ward-fp16", action="store_true")
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--well-mass-cap", type=float, default=None)
    ap.add_argument("--bias-mode", choices=("default", "centered", "sublinear", "recall_sublinear"), default="default")
    ap.add_argument("--coherence-alpha", type=float, default=0.0)
    ap.add_argument("--freq-merge-power", type=float, default=1.0)
    ap.add_argument("--merge-metric",
                    choices=("ward", "sqrt_ward", "l2", "cosine", "inv_ward", "cosine_inv"),
                    default="ward")
    ap.add_argument("--recall-boost", type=float, default=0.0)
    ap.add_argument("--recall-v2", action="store_true")
    ap.add_argument("--recall-neighbors", type=int, default=1)
    ap.add_argument("--recall-rel", type=float, default=0.35)
    ap.add_argument("--recall-min-idf", type=float, default=0.50)
    args = ap.parse_args(argv)
    if args.cuda_graph and not args.fast_kernels:
        args.fast_kernels = True
    return args


def main(argv=None) -> dict:
    return run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
