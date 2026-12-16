"""Summarize matched RULER runs from downloaded Kaggle outputs. Only reads JSON."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median


def load(path):
    groups = defaultdict(dict)
    state = json.loads((path / "state.json").read_text())
    for name, stage in state["stages"].items():
        if stage["status"] != "ok":
            raise ValueError(f"{path} stage {name} failed")
    for job in state["stages"]["ruler"]["result"]:
        if job.get("returncode") != 0:
            raise ValueError(f"{path} failed job {job}")
        rows = (path / "out" / (job["name"] + ".jsonl")).read_text().splitlines()
        if not rows:
            raise ValueError(f"empty job {job}")
        for line in rows:
            row = json.loads(line)
            if "error" in row:
                raise ValueError(row)
            if "event" in row:
                continue
            group = row["arm"], row.get("int8_decode", False), row["length"]
            key = row["task"], row["index"]
            if key in groups[group]:
                raise ValueError(f"{path} duplicate {key}")
            groups[group][key] = row
    return groups


def compare(path, reference):
    for (arm, int8, length), rows in sorted(load(path).items()):
        base = reference.get(("sgf_orb", False, length))
        label = f"{path.name} {arm}" + (" INT8" if int8 else "")
        same, pre, dec, wall = ["–"] * 4
        if base:
            if base.keys() != rows.keys():
                raise ValueError(f"{label} different samples at {length}")
            for key, row in rows.items():
                for field in ("input_sha256", "prompt_tokens", "outputs"):
                    if row[field] != base[key][field]:
                        raise ValueError(f"{label} mismatch {key} {field}")
            same = sum(r["pred"] == base[k]["pred"] for k, r in rows.items())
            pre = f"{median(base[k]['prefill_s'] / r['prefill_s'] for k, r in rows.items()):.2f}×"
            dec = f"{median(r['decode_tok_s'] / base[k]['decode_tok_s'] for k, r in rows.items()):.2f}×"
            wall = f"{median(base[k]['wall_s'] / r['wall_s'] for k, r in rows.items()):.2f}×"
        sample = list(rows.values())
        tokens = median(r.get("prefill_tokens", r["prompt_tokens"]) for r in sample)
        pre_s = median(r["prefill_s"] for r in sample)
        rate = median(r["decode_tok_s"] for r in sample)
        latency = median(r["wall_s"] for r in sample)
        peak = max(max(r["max_mem_alloc"].values()) for r in sample) / 2**30
        score = mean(r["score"] for r in sample)
        print(f"| {label} | {length // 1024}K | {len(rows)} | {tokens:g} | {pre_s:.2f} | {pre} | "
              f"{rate:.2f} | {dec} | {latency:.2f} | {wall} | {score:.1f} | {same} | {peak:.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    ref = load(args.reference)
    print("| Run | Length | n | Prompt tokens fed | Prefill s | Speedup | Decode tok/s | Speedup | "
          "Wall s | Speedup | Score | Same text | Peak GiB |")
    print("|---" * 13 + "|")
    compare(args.reference, {})
    for run in args.runs:
        compare(run, ref)
