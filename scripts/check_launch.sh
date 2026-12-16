#!/usr/bin/env bash
# Checks the launch drafts in launch/. Prints PASS/FAIL per item; exits 1 if anything fails.
# Usage: bash scripts/check_launch.sh            (check only)
#        bash scripts/check_launch.sh --fix-counts   (also rewrite the X character counts after editing posts)
set -uo pipefail
cd "$(dirname "$0")/.."
exec python3 - "$@" <<'PY'
import glob, json, os, re, statistics as st, sys

FAILS = 0
def report(ok, item, detail=""):
    global FAILS
    if not ok:
        FAILS += 1
    print(f"{'PASS' if ok else 'FAIL'}  {item}" + (f"  -- {detail}" if detail else ""))

L = "launch"
DELIV = ["x_thread.md", "linkedin.md", "chart_spec.md", "claims.md", "launch_plan.md"]

# ---------- 1. files ----------
for f in DELIV:
    report(os.path.isfile(f"{L}/{f}"), f"file exists: launch/{f}")
for c in ["cache_flat", "prefill", "decode"]:
    report(os.path.isfile(f"{L}/charts/{c}.svg"), f"chart exists: launch/charts/{c}.svg",
           "" if os.path.isfile(f"{L}/charts/{c}.png") else "(no .png; run python3 launch/charts/make_charts.py)")
md_files = sorted(glob.glob(f"{L}/*.md"))
text = {p: open(p, encoding="utf-8").read() for p in md_files}

# ---------- number extraction ----------
def norm(m):
    whole, frac, suf = m.group(1), m.group(2) or "", m.group(3) or ""
    suf = "x" if suf in ("x", "×") else suf
    return whole.replace(",", "") + frac + suf
NUM2 = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?((?:[KMB](?![A-Za-z]))|[x×](?![A-Za-z]))?")
def numbers(s):
    # drop URLs, chars annotations, inline code (file names, flags), and heading lines
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\[chars: \d+\]", " ", s)
    s = re.sub(r"`[^`\n]*`", " ", s)
    s = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
    return [norm(m) for m in NUM2.finditer(s)]

# ---------- 2. claims ledger ----------
claims_src = text.get(f"{L}/claims.md", "")
allowed, rows_bad = {}, []
section = None
for line in claims_src.splitlines():
    if line.startswith("## "):
        section = line[3:].strip().lower()
        continue
    if not line.startswith("|") or line.startswith("|---"):
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if cells[0] in ("id", "token"):
        continue
    if section and section.startswith("measured"):
        if len(cells) < 9:
            rows_bad.append(cells[0]); continue
        cid, claim, toks, kind, plat, n, src, runs, status = cells[:9]
        if not src or src == "-" or status not in ("sourced", "needs raw file"):
            rows_bad.append(f"{cid} (source/status)")
        if "kaggle" in plat.lower() and "modal" in plat.lower():
            rows_bad.append(f"{cid} (mixes Kaggle and Modal)")
        for t in toks.split(";") + [n]:
            for v in numbers(t):
                allowed.setdefault(v, set()).add(cid)
    elif section and (section.startswith("config") or section.startswith("third")):
        tok, src = cells[0], cells[-1]
        if not src:
            rows_bad.append(f"{tok} (no source)")
        for v in numbers(tok):
            allowed.setdefault(v, set()).add(section.split()[0])
report(not rows_bad, "claims.md: every row has a source and a status of 'sourced' or 'needs raw file', one platform per row",
       ", ".join(rows_bad))

# ---------- 3. every number in launch/*.md is in claims.md ----------
for p in md_files:
    if p.endswith("claims.md"):
        continue
    missing = sorted({v for v in numbers(text[p]) if v not in allowed})
    report(not missing, f"numbers traced to claims.md: {p}", "missing: " + ", ".join(missing))

# computed numbers (C19: full-KV size at 128K and 1M) must be labelled on the same line
unlabelled = []
for p in md_files:
    if p.endswith("claims.md"):
        continue
    for i, line in enumerate(text[p].splitlines(), 1):
        for m in re.finditer(r"(?<![\w.])(176|22)\s*GiB", line):
            if not re.search(r"computed|estimate", line, re.I):
                unlabelled.append(f"{p}:{i}")
report(not unlabelled, "computed numbers (176 GiB, 22 GiB full-KV size) are labelled 'computed' or 'estimate'",
       ", ".join(unlabelled))

# ---------- 4. banned phrases ----------
BANNED = [r"faster than full[ -]?kv", r"beats? (pure )?rag", r"beats? full[ -]?kv", r"break-?through",
          r"state[ -]of[ -]the[ -]art", r"\bsota\b", r"excited to share", r"infinite context", r"infinite[- ]length",
          r"zero retrieval"]
for p in md_files:
    hits = []
    for i, line in enumerate(text[p].splitlines(), 1):
        for b in BANNED:
            if re.search(b, line, re.I):
                hits.append(f"line {i}: /{b}/")
        if re.search(r"full[ -]?kv", line, re.I) and re.search(r"faster|slower|speed-?up|\d(\.\d+)?\s*[x×](?![A-Za-z])", line, re.I):
            hits.append(f"line {i}: speed or ratio next to full KV")
    report(not hits, f"no banned phrases: {p}", "; ".join(hits))

# ---------- 5. no Kaggle+Modal in one sentence; no personal data ----------
PERSONAL = [r"[\w.+-]+@[\w-]+\.[\w.]+", r"\bhf_[A-Za-z0-9]{8,}", r"kaggle\.json", r"ghp_[A-Za-z0-9]{8,}",
            r"sk-[A-Za-z0-9]{16,}"]
# Account names to keep out of the posts: one regex per line in scripts/.private_patterns (git-ignored).
if os.path.isfile("scripts/.private_patterns"):
    PERSONAL += [l.strip() for l in open("scripts/.private_patterns") if l.strip() and not l.startswith("#")]
for p in md_files:
    mixed, pers = [], []
    for i, line in enumerate(text[p].splitlines(), 1):
        for sent in re.split(r"(?<=[.!?;])\s+", line):
            if re.search(r"kaggle", sent, re.I) and re.search(r"modal", sent, re.I) and not p.endswith("claims.md"):
                if not re.search(r"\bnever\b|not mixed|separate|apart", sent, re.I):
                    mixed.append(f"line {i}")
        for pat in PERSONAL:
            if re.search(pat, line, re.I):
                pers.append(f"line {i}: /{pat}/")
    report(not mixed, f"Kaggle and Modal never in one sentence: {p}", ", ".join(sorted(set(mixed))))
    report(not pers, f"no personal data, tokens or account names: {p}", "; ".join(pers))

# ---------- 6. X thread ----------
def x_len(s):
    s = re.sub(r"https?://\S+|\[[A-Z_]+_URL\]", "x" * 23, s)
    n = 0
    for ch in s:
        o = ord(ch)
        n += 1 if (o <= 4351 or 8192 <= o <= 8205 or 8208 <= o <= 8223 or 8242 <= o <= 8247) else 2
    return n
xt = text.get(f"{L}/x_thread.md", "")
if "--fix-counts" in sys.argv:   # rewrite the stated [chars: N] to the X-weighted count, then re-check
    fixed = re.sub(r"(^### (?:Post \d+|Short)[^\n]*?)\[chars: \d+\](\s*\n+```text\n)(.*?)(?=\n```)",
                   lambda m: f"{m.group(1)}[chars: {x_len(m.group(3))}]{m.group(2)}{m.group(3)}", xt, flags=re.S | re.M)
    open(f"{L}/x_thread.md", "w", encoding="utf-8").write(fixed)
    xt = fixed
    print("NOTE  rewrote [chars: N] in launch/x_thread.md")
posts = re.findall(r"^### (Post \d+|Short)[^\n]*\[chars: (\d+)\]\s*\n+```text\n(.*?)\n```", xt, re.S | re.M)
thread = [p for p in posts if p[0].startswith("Post")]
short = [p for p in posts if p[0] == "Short"]
report(6 <= len(thread) <= 8, "x_thread: 6 to 8 posts", f"found {len(thread)}")
report(len(short) == 1, "x_thread: one short version", f"found {len(short)}")
for name, stated, body in posts:
    n = x_len(body)
    report(n <= 280, f"x_thread {name}: within 280 (X-weighted)", f"{n} chars")
    report(int(stated) == n, f"x_thread {name}: stated count matches", f"stated {stated}, actual {n}")
if thread:
    first = thread[0][2]
    report(bool(re.search(r"million|1M", first)) and "free T4" in first, "x_thread post 1 is the hook (1M on a free T4)")
    report(bool(re.search(r"cache_flat\.png", xt.split("### Post 1")[0])), "x_thread post 1 has the chart")
    last = thread[-1][2]
    report("[REPO_URL]" in last or "http" in last, "x_thread last post has the link")
    alltxt = "\n".join(b for _, _, b in thread)
    report(len(re.findall(r"counting", alltxt)) == 1, "x_thread: exactly one honest line (counting/aggregation)")
    report(all(k in alltxt for k in ("2612.17084", "Curtis Siemens", "Independent", "Sachin")),
           "x_thread credits the paper, says independent, credits Sachin")
for name, _, body in posts:
    for sent in re.split(r"(?<=[.!?])\s+", body):
        if re.search(r"11 to 14|11–14|10\.9 s|13\.6 s", sent) and "retrieval" not in sent.lower():
            report(False, f"x_thread {name}: retrieval-path time is labelled retrieval", sent[:60])
if short:
    sb = short[0][2]
    report(len(re.findall(r"counting", sb)) == 1 and "2612.17084" in sb and "Sachin" in sb,
           "x_thread short version: honest line + paper + Sachin")

# ---------- 7. LinkedIn ----------
li = text.get(f"{L}/linkedin.md", "")
m = re.search(r"## Post\s*\n+```text\n(.*?)\n```", li, re.S)
c = re.search(r"## First comment\s*\n+```text\n(.*?)\n```", li, re.S)
report(bool(m), "linkedin: post block found")
report(bool(c) and ("[REPO_URL]" in c.group(1) or "http" in c.group(1)), "linkedin: first comment with the link")
if m:
    body = m.group(1)
    n = len(body)
    report(1200 <= n <= 1800, "linkedin: 1,200 to 1,800 characters", f"{n} chars")
    tags = re.findall(r"(?<!\w)#\w+", body)
    report(len(tags) <= 3, "linkedin: at most 3 hashtags", f"{len(tags)}")
    report(len(re.findall(r"counting", body)) == 1, "linkedin: exactly one honest line")
    report(all(k in body for k in ("2612.17084", "Curtis Siemens", "Sachin")) and re.search(r"independent", body, re.I),
           "linkedin: credits paper, independent, Sachin")
    report(not (re.search(r"kaggle", body, re.I) and re.search(r"modal", body, re.I)),
           "linkedin: one platform only in the post")

# ---------- 8. raw-file recomputation of headline claims ----------
def rows(p):
    out = []
    for f in sorted(glob.glob(p)):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out
def med(rs, k, f=lambda r: True):
    v = [r[k] for r in rs if r.get(k) is not None and f(r)]
    return st.median(v) if v else float("nan"), len(v)
R = "results"
checks = []
v1 = rows(f"{R}/sgf_1m_v1/out/sgf_orb*.jsonl")
checks += [("C1 first 1M prefill ~44 min", med(v1, "prefill_s")[0] / 60, 44.0, 0.5),
           ("C8 first 1M decode 7.1 tok/s", med(v1, "decode_tok_s")[0], 7.1, 0.05)]
g = rows(f"{R}/kaggle_1m_gaps/out/s1234_qa1_qa2.jsonl")
checks += [("C2 Kaggle 1M wall 1,043 s", med(g, "wall_s")[0], 1043, 1),
           ("C2 Kaggle 1M 17.4 min", med(g, "wall_s")[0] / 60, 17.4, 0.05),
           ("C9 Kaggle 1M decode 12.5 tok/s", med(g, "decode_tok_s")[0], 12.5, 0.05),
           ("C13 Kaggle 1M peak 10.3 GiB", max(max(r["max_mem_alloc"].values()) for r in g) / 2**30, 10.3, 0.05)]
tp = rows(f"{R}/kaggle_1m_gaps/out/dev42_s2_tp2.jsonl")
checks += [("C3 2xT4 1M 12.3 min", tp[0]["wall_s"] / 60, 12.3, 0.05)]
mo = rows(f"{R}/modal_proof_1m_s1234/out/proof1m_sgf_*.jsonl")
checks += [("C4 Modal 1M wall 982 s", med(mo, "wall_s")[0], 982, 1)]
checks += [("C5 first 32K prefill 103 tok/s", med(rows(f"{R}/sgf_main_v1/out/sgf_orb.jsonl"), "prefill_tok_s", lambda r: r.get("length") == 32768)[0], 103, 0.5),
           ("C6 Kaggle 32K prefill 855 tok/s", med(rows(f"{R}/kaggle_res1_32klb/out/r32k_sgf_orb.jsonl"), "prefill_tok_s")[0], 855, 0.5),
           ("C7 Modal 32K prefill 1,033 tok/s", med(rows(f"{R}/modal_proof_32k_s1234/out/proof32k_sgf_v2_cap4_fp16.jsonl"), "prefill_tok_s")[0], 1033, 0.5)]
w4 = rows(f"{R}/kaggle_res1_32klb/out/r1m_sgf_w4hyb.jsonl")
checks += [("C10 Kaggle 1M W4A16 decode 21.1 tok/s (n=2)", med(w4, "decode_tok_s")[0], 21.1, 0.05),
           ("C11 Kaggle 128K decode 13.7 tok/s", med(rows(f"{R}/kaggle_res2_128k/out/r128k_sgf_orb.jsonl"), "decode_tok_s")[0], 13.7, 0.05)]
cache = rows(f"{R}/kaggle_res1_32klb/out/r32k_sgf_orb.jsonl") + rows(f"{R}/kaggle_res2_128k/out/r128k_sgf_orb.jsonl") + g
res = {round(r["cache"]["resident_bytes"] / 2**20, 1) for r in cache}
alc = {round(r["cache"]["allocated_bytes"] / 2**20, 1) for r in cache}
lens = {r["length"] for r in cache}
report(res == {400.1} and alc == {933.6} and lens == {32768, 131072, 1048576},
       "C12 cache 400.1 MiB / 933.6 MiB at every doc, 32K/128K/1M (Kaggle)", f"resident {res}, allocated {alc}, lengths {sorted(lens)}")
cf = rows(f"{R}/modal_proof_1m_s1234/out/proof1m_compact_v2_fp16.jsonl")
cw = rows(f"{R}/modal_proof_1m_s1234/out/proof1m_compact_v2_w4hyb.jsonl")
checks += [("C14 retrieval path fp16 13.6 s", med(cf, "wall_s")[0], 13.6, 0.05),
           ("C14 retrieval path W4A16 10.9 s", med(cw, "wall_s")[0], 10.9, 0.05)]
niah = rows(f"{R}/modal_proof_1m_s1234/out/proof1m_sgf_niah_*.jsonl")
report(len(niah) == 15 and all(r["score"] == 100.0 for r in niah) and len({r["task"] for r in niah}) == 8,
       "C15 NIAH at 1M: 15/15 docs over 8 tasks (Modal)", f"{sum(r['score']==100 for r in niah)}/{len(niah)}")
par = json.load(open(f"{R}/sgf_parity_v1/out/parity.json"))
report(par["fp32"]["vs_ref"]["mean"]["max_abs_logit_diff"] == 0.0 and abs(par["fp16"]["vs_ref"]["mean"]["top1_agree"] - 0.9956) < 1e-4,
       "C17 parity: fp32 bit-identical, fp16 top-1 99.56%")
full = rows(f"{R}/sgf_main_v1/out/full.jsonl")
f32 = med([{"x": r["cache"]["resident_bytes"] / 2**20} for r in full if r["length"] == 32768], "x")[0]
checks += [("C18 full KV 32K median 5,615 MiB", f32, 5615, 1),
           ("C19 computed full KV 1M = 176 GiB", 44 * 8 * 128 * 2 * 2 * 1048576 / 2**30, 176, 0.01)]
for name, got, want, tol in checks:
    report(abs(got - want) <= tol, f"raw recompute {name}", f"got {got:.2f}")

print()
print("RESULT:", "PASS" if FAILS == 0 else f"FAIL ({FAILS} item(s))")
sys.exit(1 if FAILS else 0)
PY
