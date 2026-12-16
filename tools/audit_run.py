"""Mandatory post-run auditor for Kaggle SGF outputs.

Inspects state.json, stage statuses, pytest.log, all per-arm .log and .jsonl files,
detects errors/warnings/budget stops/OOMs/NaNs/truncation, and prints every sample
with score < 100 along with its actual prediction, expected outputs, and recall stats.

Usage:
    python3 tools/audit_run.py results/<run_dir> [--all]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import mean, median
import sys


_WARN_RE = re.compile(r"(error|exception|traceback|warning|oom|nan|inf|killed|timeout|fallback)", re.I)


def audit(run_dir: Path, show_all: bool = False) -> int:
    issues = 0
    print(f"=== AUDIT: {run_dir} ===")
    state_p = run_dir / "state.json"
    if not state_p.exists():
        print(f"  [FAIL] missing {state_p}")
        return 1
    state = json.loads(state_p.read_text(encoding="utf-8"))
    print(f"  started_utc={state.get('started_utc')} finished_s={state.get('finished_s')} plan_stages={state.get('plan', {}).get('stages')}")

    for name, st in state.get("stages", {}).items():
        status = st.get("status")
        sec = st.get("seconds")
        print(f"  stage {name:10s}: status={status} seconds={sec}")
        if status != "ok":
            issues += 1
            if "error" in st:
                print("    ERROR:", st["error"][-800:])
        if name == "ruler" and isinstance(st.get("result"), list):
            for job in st["result"]:
                rc = job.get("returncode")
                print(f"    job {job.get('name'):18s} arm={job.get('arm')} rc={rc} s={job.get('seconds')} args={job.get('args', '')[:120]}")
                if rc != 0:
                    issues += 1

    out_dir = run_dir / "out"
    if not out_dir.exists():
        print(f"  [FAIL] missing {out_dir}")
        return 1

    pytest_p = out_dir / "pytest.log"
    if pytest_p.exists():
        lines = pytest_p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        print(f"  pytest: {lines[-1] if lines else '(empty)'}")
        if lines and "failed" in lines[-1].lower():
            issues += 1

    # Scan logs for warnings/errors/fallbacks
    for log_p in sorted(out_dir.glob("*.log")):
        if log_p.name == "pytest.log":
            continue
        hits = []
        for idx, ln in enumerate(log_p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if _WARN_RE.search(ln) and "errors=0" not in ln and "0 errors" not in ln:
                hits.append(f"L{idx}: {ln.strip()[:160]}")
        if hits:
            print(f"  [LOG ALERT] {log_p.name} ({len(hits)} matches):")
            for h in hits[:8]:
                print(f"    {h}")

    # Inspect every jsonl
    for jp in sorted(out_dir.glob("*.jsonl")):
        rows, events, errs = [], [], []
        for ln in jp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "event" in r:
                events.append(r)
            elif "error" in r:
                errs.append(r)
                issues += 1
            else:
                rows.append(r)
        print(f"\n  --- {jp.name}: {len(rows)} samples, {len(events)} events, {len(errs)} errors ---")
        for ev in events:
            print(f"    EVENT: {ev}")
        for er in errs:
            print(f"    ERROR {er.get('task')}@{er.get('length')} #{er.get('index')}: {er.get('error', '')[-400:]}")
        if not rows:
            continue
        by_len = {}
        for r in rows:
            by_len.setdefault(r["length"], []).append(r)
        for length, rs in sorted(by_len.items()):
            sc = mean(r["score"] for r in rs)
            pre = median(r["prefill_tok_s"] for r in rs if r.get("prefill_tok_s"))
            dec = median(r["decode_tok_s"] for r in rs if r.get("decode_tok_s"))
            wall = median(r["wall_s"] for r in rs if r.get("wall_s") is not None)
            peak_gb = max(max(r.get("max_mem_alloc", {0: 0}).values()) for r in rs) / 2**30
            res_mb = median(r["cache"]["resident_bytes"] for r in rs if r.get("cache")) / 2**20
            print(f"    L={length} (n={len(rs)}): mean_score={sc:.1f} med_pre={pre:.1f} tok/s "
                  f"med_dec={dec:.2f} tok/s med_wall={wall:.2f}s res={res_mb:.0f}MB peak={peak_gb:.2f}GiB")
            if any("uncapped_score" in r for r in rs):
                usc = mean(r.get("uncapped_score", r["score"]) for r in rs)
                print(f"      paired uncapped mean_score={usc:.1f} vs capped={sc:.1f}")
            for r in rs:
                if show_all or r["score"] < 100 or ("uncapped_score" in r and r["uncapped_score"] != r["score"]):
                    orb = r.get("orbital") or {}
                    extra = ""
                    if "uncapped_score" in r:
                        extra = f" | uncapped={r['uncapped_score']} pred={r.get('uncapped_pred', '')[:80]!r}"
                    print(f"      {r['task']:16s} #{r['index']} score={r['score']:5.1f} "
                          f"ref_sel={orb.get('ref_in_selected')} sel={orb.get('selected')}({orb.get('selected_tokens')}t) "
                          f"wall={r.get('wall_s')}s out={r['outputs']} pred={r['pred'][:100]!r}{extra}")
    print(f"\n=== AUDIT COMPLETE: {issues} hard issue(s) ===")
    return 1 if issues else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--all", action="store_true", help="Print predictions for all samples, not only score < 100")
    args = ap.parse_args()
    rc = 0
    for d in args.run_dirs:
        rc |= audit(d, show_all=args.all)
    return rc


if __name__ == "__main__":
    sys.exit(main())
