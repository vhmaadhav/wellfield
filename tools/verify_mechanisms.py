#!/usr/bin/env python3
"""Recompute every reported mechanism & cosine_inv table directly from raw .jsonl logs."""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys


def _load(pattern: str) -> list[dict]:
    rows = []
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if ln:
                    rows.append(json.loads(ln))
    return rows


def _mean(xs, nd: int = 3) -> float:
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.mean(xs), nd) if xs else float("nan")


def show_exp1() -> None:
    rows = _load("results/colab_exp1_nodoc/out/exp1_nodoc_cov.jsonl")
    if not rows:
        return
    print("=== EXP 1: No-Doc & Prefix/Window Leakage Controls (Nanbeige4.3-3B, held-out s1234, n=10) ===")
    by_tl: dict = {}
    for r in rows:
        by_tl.setdefault((r["task"], r["length"]), []).append(r)
    for (t, L), rs in sorted(by_tl.items()):
        arms = sorted(rs[0].get("arms", {}).keys())
        s_arms = "  ".join(f"{a}={_mean(r['arms'][a]['score'] for r in rs):5.1f}" for a in arms)
        c_anc = _mean(r["coverage"].get("anchor_cov") for r in rs) * 100
        c_win = _mean(r["coverage"].get("window_cov") for r in rs) * 100
        print(f"  {t:4s} L={L:6d} (n={len(rs):2d}): {s_arms:46s} | ref_cov: anc={c_anc:5.1f}% win={c_win:5.1f}%")
    print()


def show_exp2() -> None:
    rows = _load("results/kaggle_exp2_vtmech/out/exp2_vt_lane*.jsonl")
    if not rows:
        return
    print("=== EXP 2: Nanbeige4.3-3B VT Capacity Sweep & Prose Control (held-out s1234, n=10) ===")
    for L in (32768, 131072):
        rs = [r for r in rows if r["length"] == L]
        if not rs:
            continue
        print(f"  L={L} (n={len(rs)}):")
        for G in sorted(rs[0]["g_sweep"].keys(), key=int):
            sgf = _mean(r["g_sweep"][G]["arms"]["sgf"]["score"] for r in rs)
            orb = _mean(r["g_sweep"][G]["arms"]["sgf_orb_cap4"]["score"] for r in rs)
            fm1 = _mean(r["g_sweep"][G]["well_stats"]["frac_mass_eq_1"] for r in rs)
            vm1 = _mean(r["g_sweep"][G]["well_stats"].get("var_rep_frac_mass_eq_1") for r in rs)
            extra = ""
            if G == "1024":
                msk = _mean(r["g_sweep"][G]["arms"]["masked"]["score"] for r in rs)
                shw = _mean(r["g_sweep"][G]["arms"]["shuffled_wp_sgf"]["score"] for r in rs)
                extra = f" masked={msk:5.1f} shuf_wp={shw:5.1f}"
            print(f"    vt_noise G={int(G):4d}: sgf={sgf:5.1f} orb={orb:5.1f}{extra} | frac(m=1)={fm1:.3f} var_m1={vm1:.3f}")
        sh_sgf = _mean(r["vt_shuffled"]["arms"]["sgf"]["score"] for r in rs)
        es = {a: _mean(r["vt_essay"]["arms"][a]["score"] for r in rs) for a in ("sgf", "sgf_orb_cap4", "masked", "rag")}
        es_fm1 = _mean(r["vt_essay"]["well_stats"]["frac_mass_eq_1"] for r in rs)
        es_vm1 = _mean(r["vt_essay"]["well_stats"].get("var_rep_frac_mass_eq_1") for r in rs)
        es_mm = _mean(r["vt_essay"]["well_stats"]["max_mass"] for r in rs)
        print(f"    vt_shuf  G=1024: sgf={sh_sgf:5.1f}")
        print(f"    vt_essay G=1024: sgf={es['sgf']:5.1f} orb={es['sgf_orb_cap4']:5.1f} masked={es['masked']:5.1f} rag={es['rag']:5.1f} | frac(m=1)={es_fm1:.3f} var_m1={es_vm1:.3f} max_m={es_mm:.0f}")
    print()


def show_exp3() -> None:
    rows = [r for r in _load("results/colab_exp3_qwen25/out/exp3_qwen25_32k.jsonl") if r.get("exp") == "exp3_qwen25"]
    if not rows:
        return
    print("=== EXP 3: Qwen2.5-3B-Instruct 32K Replication & Prose Control (held-out s1234, n=10) ===")
    by_t: dict = {}
    for r in rows:
        by_t.setdefault(r["task"], []).append(r)
    for t in ("vt", "vt_essay", "cwe", "fwe", "qa_1", "qa_2"):
        rs = by_t.get(t, [])
        if not rs:
            continue
        arms = {a: _mean(r["arms"][a]["score"] for r in rs) for a in ("rag", "masked", "sgf", "sgf_orb_cap4", "sgf_orb_recsub")}
        fm1 = _mean(r["well_stats"]["frac_mass_eq_1"] for r in rs)
        mm = _mean(r["well_stats"]["max_mass"] for r in rs)
        print(f"  {t:10s} (n={len(rs):2d}): rag={arms['rag']:5.1f} mask={arms['masked']:5.1f} sgf={arms['sgf']:5.1f} orb_c4={arms['sgf_orb_cap4']:5.1f} orb_rs={arms['sgf_orb_recsub']:5.1f} | frac(m=1)={fm1:.3f} max_m={mm:.0f}")
    print()


def show_exp4() -> None:
    rows = [r for r in _load("results/colab_exp4_merge_dev/out/exp4_qwen25_merge_dev.jsonl") if r.get("exp") == "exp4_merge_metric"]
    if not rows:
        return
    print("=== EXP 4: Dev Seed=42 5-Metric Merge Geometry Sweep (Qwen2.5-3B, 32K, n=5) ===")
    by_t: dict = {}
    for r in rows:
        by_t.setdefault(r["task"], []).append(r)
    metrics = ["ward", "l2", "cosine", "inv_ward", "cosine_inv"]
    print("  " + f"{'task':16s} | " + " ".join(f"{m:>10s}" for m in metrics) + " | fm1(ward->ci)")
    for t in ("vt_essay", "niah_single_2", "cwe"):
        rs = by_t.get(t, [])
        if rs:
            vals = " ".join(f"{_mean(r['metrics'][m]['arms']['sgf']['score'] for r in rs):10.1f}" for m in metrics)
            fw = _mean(r["metrics"]["ward"]["well_stats"]["frac_mass_eq_1"] for r in rs)
            fc = _mean(r["metrics"]["cosine_inv"]["well_stats"]["frac_mass_eq_1"] for r in rs)
            print(f"  {t:16s} | {vals} | {fw:.3f} -> {fc:.3f}")
    print()


def show_exp4b() -> None:
    rows = [r for r in _load("results/colab_exp4b_ci_bias_dev/out/exp4b_qwen25_ci_bias_dev.jsonl") if r.get("exp") == "exp4b_sink_bias"]
    if not rows:
        return
    print("=== EXP 4b: Dev Seed=42 Sink-Bias Softening on cosine_inv (Qwen2.5-3B, 32K, n=5) ===")
    by_t: dict = {}
    for r in rows:
        by_t.setdefault(r["task"], []).append(r)
    arms = ["ward_sgf", "cosine_inv_sgf_def", "cosine_inv_sgf_sub", "cosine_inv_sgf_wcap4",
            "cosine_inv_sgf_bias0", "masked", "ward_orb_cap4", "cosine_inv_orb_wcap4"]
    print("  " + f"{'task':16s} | " + " ".join(f"{a.replace('cosine_inv_','ci_'):>10s}" for a in arms))
    for t in ("vt_essay", "niah_single_2", "niah_multivalue", "vt", "qa_1", "qa_2"):
        rs = by_t.get(t, [])
        if rs:
            print("  " + f"{t:16s} | " + " ".join(f"{_mean(r['arms'][a]['score'] for r in rs):10.1f}" for a in arms))
    print()


def show_exp5(label: str, pattern: str) -> None:
    rows = [r for r in _load(pattern) if r.get("exp") == "exp5_heldout"]
    if not rows:
        return
    print(f"=== EXP 5 ({label}, held-out s1234) ===")
    by_lt: dict = {}
    for r in rows:
        by_lt.setdefault((r["length"], r["task"]), []).append(r)
    arms = ["rag", "masked", "ward_sgf", "cosine_inv_sgf", "cosine_inv_sgf_sub",
            "ward_orb_cap4", "cosine_inv_orb", "cosine_inv_orb_sub"]
    for L in sorted({k[0] for k in by_lt}):
        print(f"  L={L}:")
        present_arms = [a for a in arms if a in next(iter(by_lt.values()))[0]["arms"]]
        print("    " + f"{'task':16s} {'n':>2s} | " + " ".join(f"{a.replace('cosine_inv_','ci_'):>9s}" for a in present_arms) + " | w_m1  ci_m1")
        for (l0, t), rs in sorted(by_lt.items()):
            if l0 != L:
                continue
            vals = " ".join(f"{_mean(r['arms'][a]['score'] for r in rs):9.1f}" for a in present_arms)
            wm1 = _mean(r["well_stats"]["ward"]["frac_mass_eq_1"] for r in rs)
            cm1 = _mean(r["well_stats"]["cosine_inv"]["frac_mass_eq_1"] for r in rs)
            print(f"    {t:16s} {len(rs):2d} | {vals} | {wm1:.2f}  {cm1:.2f}")
    print()


def main() -> int:
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    show_exp1()
    show_exp2()
    show_exp3()
    show_exp4()
    show_exp4b()
    show_exp5("Qwen2.5-3B-Instruct", "results/colab_exp5a_qwen_held/out/exp5a_*.jsonl")
    show_exp5("Nanbeige4.3-3B", "results/kaggle_exp5b_nb_held/out/exp5b_*.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
