"""Tables from run_ruler jsonl files: overall RULER average per arm x length, per-task scores, speed, memory.

    python3 sgf/report.py results/<dir>/*.jsonl  > results/<dir>/TABLES.md
Pure stdlib (safe on the Mac).
"""
import json
import statistics
import sys
from collections import defaultdict

TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
         "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
SHORT = {"niah_single_1": "s1", "niah_single_2": "s2", "niah_single_3": "s3", "niah_multikey_1": "mk1",
         "niah_multikey_2": "mk2", "niah_multikey_3": "mk3", "niah_multivalue": "mv", "niah_multiquery": "mq",
         "vt": "vt", "cwe": "cwe", "fwe": "fwe", "qa_1": "qa1", "qa_2": "qa2"}


def load(paths):
    rows, errors = [], defaultdict(int)
    for p in paths:
        with open(p) as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if "event" in r:
                    continue
                if "error" in r:
                    errors[(r.get("arm"), r.get("length"))] += 1
                    continue
                context = (r.get("orbital") or {}).get("context", 0)
                if r["arm"] == "orb_compact" and context:
                    r["arm"] += f" (±{context})"
                rows.append(r)
    return rows, errors


def main(paths):
    rows, errors = load(paths)
    g = defaultdict(lambda: defaultdict(list))
    meta = defaultdict(list)
    for r in rows:
        g[(r["arm"], r["length"])][r["task"]].append(float(r["score"]))
        meta[(r["arm"], r["length"])].append(r)
    arms = sorted({a for a, _ in g})
    lengths = sorted({L for _, L in g})
    print("## RULER average (mean of task means; n = samples)\n")
    print("| length | " + " | ".join(arms) + " |")
    print("|---" * (len(arms) + 1) + "|")
    for L in lengths:
        cells = []
        for a in arms:
            t = g.get((a, L))
            if not t:
                cells.append("-")
                continue
            means = [statistics.mean(v) for v in t.values()]
            n = sum(len(v) for v in t.values())
            done = len(t)
            cells.append(f"{statistics.mean(means):.1f} (n={n}{'' if done == 13 else f', {done}/13 tasks'})")
        print(f"| {L // 1024}K | " + " | ".join(cells) + " |")
    print("\n## Per task\n")
    print("| arm | length | " + " | ".join(SHORT[t] for t in TASKS) + " |")
    print("|---" * (len(TASKS) + 2) + "|")
    for a in arms:
        for L in lengths:
            t = g.get((a, L))
            if not t:
                continue
            print(f"| {a} | {L // 1024}K | " + " | ".join(
                f"{statistics.mean(t[x]):.0f}" if x in t else "-" for x in TASKS) + " |")
    print("\n## Speed and memory (medians)\n")
    print("| arm | length | source tok | prompt tok fed | prefill s | prefill tok/s | decode tok/s | cache resident MB (fp16 eq) | peak GPU MB | "
          "errors |")
    print("|---" * 10 + "|")
    for a in arms:
        for L in lengths:
            rs = meta.get((a, L))
            if not rs:
                continue

            def med(f):
                v = [f(r) for r in rs if f(r) is not None]
                return statistics.median(v) if v else None
            pre = med(lambda r: r.get("prefill_tok_s"))
            dec = med(lambda r: r.get("decode_tok_s"))
            res = med(lambda r: (r.get("cache") or {}).get("resident_bytes"))
            peak = med(lambda r: max((r.get("max_mem_alloc") or {"x": 0}).values()))
            pt = med(lambda r: r.get("prompt_tokens"))
            fed = med(lambda r: r.get("prefill_tokens", r["prompt_tokens"]))
            sec = med(lambda r: r.get("prefill_s"))
            print(f"| {a} | {L // 1024}K | {pt:.0f} | {fed:.0f} | {sec:.2f} | {pre:.0f} | {dec:.1f} | {res / 2**20:.0f} | {peak / 2**20:.0f} | "
                  f"{errors.get((a, L), 0)} |" if None not in (pre, dec, res, peak, pt, fed, sec) else f"| {a} | {L} | incomplete |")
    orb = [r for r in rows if r.get("orbital")]
    if orb:
        print("\n## Orbital recall: reference text inside the selected records (fraction of refs)\n")
        h = defaultdict(lambda: defaultdict(list))
        for r in orb:
            h[(r["arm"], r["length"])][r["task"]].append(r["orbital"]["ref_in_selected"])
        print("| arm | length | " + " | ".join(SHORT[t] for t in TASKS) + " |")
        print("|---" * (len(TASKS) + 2) + "|")
        for (arm, length), tasks in sorted(h.items()):
            print(f"| {arm} | {length // 1024}K | " + " | ".join(
                f"{statistics.mean(tasks[x]):.2f}" if x in tasks else "-" for x in TASKS) + " |")
    if errors:
        print("\nErrors per (arm, length):", dict(errors))


if __name__ == "__main__":
    main(sys.argv[1:])
