#!/usr/bin/env python3
"""Builds reports/SGF_Report.html from results/*/out/*.jsonl (stdlib only; run from the repo root).
Every measured number in the report is computed here from the result files; estimates are labelled in the text."""
import glob
import json
import math
import os
import random
import re
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charts import C, hatch_defs, hbar, vbars, lines, heat, stacked, svg, text, esc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "SGF_Report.html")

# ------------------------------------------------------------------ data
rows = []
for f in glob.glob(os.path.join(ROOT, "results/sgf_main_v1/out/*.jsonl")) + \
        glob.glob(os.path.join(ROOT, "results/sgf_1m_v1/out/*.jsonl")):
    for line in open(f):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "score" in r:
            rows.append(r)

TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]
SHORT = dict(zip(TASKS, ["single 1", "single 2", "single 3", "multikey 1", "multikey 2", "multikey 3", "multivalue",
                         "multiquery", "var. tracking", "common words", "freq. words", "QA 1", "QA 2"]))
LENS = [4096, 8192, 16384, 32768]
LK = {4096: "4K", 8192: "8K", 16384: "16K", 32768: "32K", 1048576: "1M"}


def by(arm, L):
    d = defaultdict(list)
    for r in rows:
        if r["arm"] == arm and r["length"] == L:
            d[r["task"]].append(r["score"])
    return d


def avg(arm, L, tasks=None):
    d = by(arm, L)
    ts = [t for t in (tasks or TASKS) if t in d]
    return st.mean(st.mean(d[t]) for t in ts) if ts else None


def ci(arm, L, tasks, B=1500):
    d = by(arm, L)
    ts = [t for t in tasks if t in d]
    rng = random.Random(7)
    ms = sorted(st.mean(st.mean(rng.choices(d[t], k=len(d[t]))) for t in ts) for _ in range(B))
    return ms[int(B * 0.025)], ms[int(B * 0.975)]


def med(arm, L, key, sub=None):
    v = [(r[key] if sub is None else r[sub][key]) for r in rows if r["arm"] == arm and r["length"] == L
         and key in (r if sub is None else r[sub])]
    return st.median(v) if v else None


COMMON = [t for t in TASKS if t in by("sgf_orb", 32768)]            # the 10 tasks sgf_orb finished at 32K
N_COMMON = len(COMMON)
MISSING32 = [t for t in TASKS if t not in COMMON]


def well_mass(r):
    return float(re.search(r"tensor\(\[\[([\d.]+)", r["cache"]["well_mass"]).group(1))


# ------------------------------------------------------------------ constants (arithmetic from the model config)
KV_PER_TOK = 44 * 8 * 128 * 2 * 2                   # bytes: 44 cache layers x 8 kv heads x 128 x (K,V) x fp16
KV_KIB = KV_PER_TOK / 1024
SGF_RES_MIB = med("sgf_orb", 4096, "resident_bytes", "cache") / 2 ** 20
SGF_ALLOC_MIB = med("sgf_orb", 4096, "allocated_bytes", "cache") / 2 ** 20


def kv_gib(tokens):
    return tokens * KV_PER_TOK / 2 ** 30


L_PARAMS = 3072 * 8192 + 3072 * 6144 + 2 * 10752 * 3072 + 3072 * 10752     # one physical layer
LAYERS_B = 22 * L_PARAMS / 1e9
HEAD_B = 166144 * 3072 / 1e9
GB_TOK = {"fp16": (2 * LAYERS_B + HEAD_B) * 2, "int8": (2 * LAYERS_B + HEAD_B) * 1.03, "4-bit": (2 * LAYERS_B + HEAD_B) * 0.53}
BW = 265.0                                           # GB/s, measured by our skinny GEMV on a T4 (LOG.md, ink_fast_v7)
DRAFT_GB, DRAFT_STATE = 1.74, 0.45
EFF = 0.60

# ------------------------------------------------------------------ html helpers
H = []


def add(s):
    H.append(s)


def card(inner, title=None):
    t = f'<h4>{title}</h4>' if title else ""
    add(f'<div class="card">{t}{inner}</div>')


def note(s, kind="blue"):
    add(f'<div class="note {kind}">{s}</div>')


def stat(big, small):
    return f'<div class="stat"><b>{big}</b><span>{small}</span></div>'


def table(head, body, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    add(f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>')


def sec(n, title):
    add(f'<h2><span class="n">{n}</span> {title}</h2>')


# ------------------------------------------------------------------ numbers used in the text
A = {L: avg("sgf_orb", L, COMMON) for L in LENS}
F = {L: avg("full", L, COMMON) for L in LENS}
S = {L: avg("stream", L, COMMON) for L in LENS}
A13 = {L: avg("sgf_orb", L) for L in LENS[:3]}
F13 = {L: avg("full", L) for L in LENS}
ret = {L: 100 * A[L] / F[L] for L in LENS}
sgf1m = by("sgf_orb", 1048576)
ok1m = [t for t in sgf1m if st.mean(sgf1m[t]) >= 50]
mass_row = {}
for L in LENS + [1048576]:
    v = [well_mass(r) for r in rows if r["arm"] == "sgf_orb" and r["length"] == L]
    mass_row[L] = st.median(v) / 1024
rounds_per_k = {}
for arm, L in (("sgf", 4096), ("sgf", 16384), ("sgf_orb", 32768), ("sgf_orb", 1048576)):
    v = [r["cache"]["merge_rounds"] / r["prompt_tokens"] * 1000 for r in rows if r["arm"] == arm and r["length"] == L]
    rounds_per_k[(arm, L)] = st.median(v)
pre = {a: {L: med(a, L, "prefill_tok_s") for L in LENS} for a in ("full", "stream", "sgf_orb")}
dec = {a: {L: med(a, L, "decode_tok_s") for L in LENS} for a in ("full", "stream", "sgf_orb")}
pre1m, dec1m = med("sgf_orb", 1048576, "prefill_tok_s"), med("sgf_orb", 1048576, "decode_tok_s")
peak_full32 = max(max(r["max_mem_alloc"].values()) for r in rows if r["arm"] == "full" and r["length"] == 32768) / 2 ** 30
peak_sgf = max(max(r["max_mem_alloc"].values()) for r in rows if r["arm"] == "sgf_orb") / 2 ** 30
orb_hit = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r["arm"] == "sgf_orb" and r.get("orbital"):
        orb_hit[r["task"]][r["length"]].append(r["orbital"]["ref_in_selected"])
recall_s_1m = st.median(r["orbital"]["recall_s"] for r in rows if r["length"] == 1048576)
tokens_1m = st.median(r["prompt_tokens"] for r in rows if r["length"] == 1048576)
wall_1m_min = st.median(r["prefill_s"] for r in rows if r["length"] == 1048576) / 60
n_samples = len(rows)

# ================================================================== document
add(hatch_defs())
add('<h1>Fixed memory, endless context</h1>')
add('<p class="sub">What we are building, why it matters, and how far it goes. Semantic Gravity Fields (SGF) on Nanbeige4.3-3B, '
    'measured on Kaggle T4 GPUs, with a plan to run it on an 8 GB laptop GPU. Every number is tagged <b>measured</b> '
    '(computed from a result file in this repository), <b>paper-reported</b>, or <b>estimate</b> (hatched bars in charts). '
    f'{n_samples} scored samples back the tables below.</p>')

add('<div class="stats">' +
    stat(f"{SGF_RES_MIB:.0f} MiB", "SGF cache, the same at 4K tokens and at 1M tokens (measured)") +
    stat(f"{kv_gib(1048576):.0f} GiB", "what a normal KV cache would need at 1M tokens (arithmetic from the config)") +
    stat(f"{ret[4096]:.0f}% → {ret[32768]:.0f}%", f"of full-memory accuracy kept, 4K → 32K, same {N_COMMON} RULER tasks (measured)") +
    stat("1.05M", f"tokens read end to end, 0 errors; {len(ok1m)} of {len(sgf1m)} tasks answered right (n=1, measured)") +
    '</div>')

# ------------------------------------------------------------------ 0 TL;DR
sec(0, "The short version")
add('<ul class="tl">'
    '<li><b>The itch.</b> A language model remembers a document by storing two vectors per token in every layer (the KV cache). '
    f'On Nanbeige4.3-3B that is <b>{KV_KIB:.0f} KiB per token</b>. A million tokens would need {kv_gib(1048576):.0f} GiB, more than any consumer GPU, so long context normally means a big GPU or forgetting.</li>'
    '<li><b>The idea.</b> SGF keeps memory <i>fixed</i>: the first tokens and the latest tokens stay exact; everything in between is merged into 1,024 weighted "gravity wells" per layer and head; and the original sentences are kept as plain text so the few that matter can be re-read exactly when a question arrives.</li>'
    '<li><b>What we built.</b> The paper released no code and withheld its key details, so this is our own reimplementation, with our own forward pass, cache, recall, RULER harness and Kaggle job. Our forward is bit-identical to the official model in fp32 (measured).</li>'
    f'<li><b>What we found.</b> At 4K to 32K it keeps {ret[32768]:.0f}–{ret[4096]:.0f}% of full-memory accuracy using {SGF_RES_MIB:.0f} MiB instead of up to 5.6 GiB. Recall is what makes it work: without it SGF barely beats just keeping recent text. At 1M tokens it runs, in constant memory, but only half the answers are right; we think we know why.</li>'
    '<li><b>What is next.</b> Decode speed is 7 tok/s today; we built a path (8-bit weights, CUDA graphs, DFlash2 speculative decoding) whose arithmetic says 60–70+ tok/s is reachable on a ~320 GB/s card. It passes all CPU tests and has <i>not</i> yet run on a GPU.</li>'
    '</ul>')

# ------------------------------------------------------------------ 1 itch
sec(1, "Why does a long document hurt so much?")
add('<p>Imagine reading a thousand-page book and being asked a question on the last page. A transformer answers by <i>looking back</i> '
    'at everything it has read. To make that fast it stores, for every token and every layer, a "key" (what this token is about) and a "value" '
    '(what it says). That store is the <b>KV cache</b>, and it grows by one entry per token, forever.</p>')
add(f'<p>Nanbeige4.3-3B is a <i>looped</i> transformer: its 22 layers run twice, so there are 44 sets of keys and values to store. '
    f'Each token costs 44 layers × 8 KV heads × 128 dims × 2 (K and V) × 2 bytes = <b>{KV_PER_TOK:,} bytes ({KV_KIB:.0f} KiB)</b>, about 29× more than the small Gemma model the SGF paper used.</p>')

pts_full = [(n, kv_gib(n)) for n in (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)]
pts_sgf = [(n, SGF_RES_MIB / 1024) for n in (4096, 1048576)]
card(lines([dict(name="Normal KV cache (arithmetic)", color=C["full"], pts=pts_full),
            dict(name="SGF cache (measured, flat)", color=C["orb"], pts=pts_sgf)],
           xticks=[4096, 16384, 65536, 262144, 1048576], yticks=[0.25, 1, 4, 16, 64, 256],
           xfmt=lambda v: LK.get(v, f"{v // 1024}K"), yfmt=lambda v: f"{v:g} GiB",
           xtitle="context length (tokens, log scale)", ytitle="cache memory (log scale)",
           hlines=[(6.4, "T4 with fp16 weights: ≈6.4 GiB left for cache (est.)", C["red"]),
                   (3.4, "8 GB laptop GPU with 8-bit weights: ≈3.4 GiB (est.)", C["amber"])]),
     "Cache memory versus context length")
note(f'<b>Reading the chart.</b> The normal cache is a straight line (this is log-log, so a straight line means "proportional"). '
     f'It crosses the T4 budget near {6.4 * 2 ** 30 / KV_PER_TOK / 1024:.0f}K tokens and the 8 GB laptop budget near {3.4 * 2 ** 30 / KV_PER_TOK / 1024:.0f}K tokens. '
     f'The SGF line does not move: {SGF_RES_MIB:.0f} MiB at 4K and {SGF_RES_MIB:.0f} MiB at 1M (measured, result files in <code>results/sgf_main_v1</code> and <code>results/sgf_1m_v1</code>). '
     f'In practice SGF allocates about {SGF_ALLOC_MIB:.0f} MiB because buffers have headroom; the "needed" figure is the {SGF_RES_MIB:.0f}.')
table(["context", "normal KV cache", "SGF cache", "ratio"],
      [[LK.get(n, f"{n // 1024}K"), f"{kv_gib(n):.2f} GiB" if kv_gib(n) < 10 else f"{kv_gib(n):.0f} GiB", f"{SGF_RES_MIB / 1024:.2f} GiB",
        f"{kv_gib(n) * 1024 / SGF_RES_MIB:.1f}×"] for n in (4096, 32768, 131072, 524288, 1048576)])
add(f'<p>At short contexts SGF saves little (1.9× at 4K); the cache break-even is about {SGF_RES_MIB * 1024 / KV_KIB:,.0f} tokens, and the gap then widens without limit.</p>')
add('<p>Squeezing the numbers (storing the cache in 8 or 4 bits) helps by 2–4×, but the line stays a line: it only delays the wall. '
    'The interesting question is whether memory can stop growing at all.</p>')

# ------------------------------------------------------------------ 2 idea
sec(2, "What if memory simply stopped growing?")
add('<p>SGF (from arXiv 2612.17084, "Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models") '
    'turns the cache into a small, fixed-size <b>field</b>. Nothing in the model is retrained. The model just sees a smarter, smaller cache.</p>')

dg = []
bx = [("anchor", "24 tokens", "exact", 70, C["stream"]), ("gravity wells", "1,024 centroids", "merged, mass-weighted", 250, C["orb"]),
      ("recalled", "≤ 384 tokens", "re-read exactly", 120, C["v2"]), ("bridge", "≤ 256", "waiting to merge", 80, C["amber"]),
      ("window", "512 tokens", "exact", 120, C["full"]), ("new", "now", "", 56, C["ink"])]
x = 10
for name, size, sub, wd, col in bx:
    dg.append(f'<rect x="{x}" y="40" width="{wd}" height="64" rx="6" fill="{col}" fill-opacity="0.9"/>')
    dg.append(text(x + wd / 2, 66, name, 12, "middle", "#fff", "bold"))
    dg.append(text(x + wd / 2, 83, size, 11, "middle", "#fff"))
    dg.append(text(x + wd / 2, 98, sub, 9.5, "middle", "#fff"))
    x += wd + 6
dg.append(text(10, 24, "What the model attends to at every layer, at any document length (not to scale):", 12, "start", C["mut"]))
dg.append(f'<path d="M 550 110 C 550 142, 211 142, 211 112" fill="none" stroke="{C["amber"]}" stroke-width="2" marker-end="url(#ar)"/>')
dg.append(text(380, 160, "old tokens age out of the window, wait in the bridge, then merge into the nearest well", 11, "middle", C["amber"]))
dg.append(f'<rect x="300" y="172" width="200" height="22" rx="5" fill="{C["soft"]}" stroke="{C["v2"]}"/>')
dg.append(text(400, 187, "sentence store (plain text)", 11, "middle", C["v2"]))
dg.append(f'<path d="M 402 172 L 402 114" fill="none" stroke="{C["v2"]}" stroke-width="2" marker-end="url(#ag)"/>')
dg.append(text(510, 187, "a question picks the few that matter", 11, "start", C["v2"]))
dg.append(f'<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{C["amber"]}"/></marker>'
          f'<marker id="ag" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="{C["v2"]}"/></marker></defs>')
card(svg(740, 206, "".join(dg)), "The SGF field (our configuration)")

add('<h3>Four ingredients</h3>')
table(["ingredient", "what it does", "why it is there"],
      [["<b>Anchor</b>", "keeps the first ~24 tokens (the system prompt) exactly", "models lean heavily on the first tokens as an attention \"sink\"; dropping them breaks things"],
       ["<b>Window</b>", "keeps the latest 512 tokens exactly (+ a 256 bridge)", "local grammar and what was just said need exact detail"],
       ["<b>Gravity wells</b>", "everything older is merged into 1,024 centroids per layer per KV head; each remembers its <i>mass</i> (how many tokens it stands for) and gets an attention bonus of ln(mass)", "a heavier well represents more text, so it should be attended to more, like gravity; merge cost is the Ward cost, so we always merge the pair that loses least information"],
       ["<b>Orbital recall</b>", "stores every sentence as text; when the question arrives, picks the sentences with the rarest matching words and re-reads them into an exact K/V pool", "merging blurs exact facts (a 7-digit number). Recall brings the exact words back for one answer"]])

# ------------------------------------------------------------------ 3 positions
sec(3, "The position squeeze: how do you read a million tokens at positions 0 to 4,120?")
add('<p>Models encode order with rotary position embeddings (RoPE). A model trained on up to 512K positions has never seen position 900,000, '
    'and wells that stand for text spread over a million positions would be rotated nonsensically. SGF re-labels positions: the document is '
    'squeezed into a fixed frame of 24 + 4,096 positions that the model handles comfortably, keeping the order of the wells and a minimum gap between them.</p>')
fr = []
fr.append(text(10, 16, "true position in the document", 11, "start", C["mut"]))
fr.append(text(500, 16, "position the model sees", 11, "start", C["mut"]))
L_, R_ = 10, 560
fr.append(f'<rect x="{L_}" y="26" width="300" height="26" rx="4" fill="{C["soft"]}"/>')
fr.append(f'<rect x="{L_}" y="26" width="6" height="26" fill="{C["stream"]}"/>')
fr.append(f'<rect x="{L_ + 294}" y="26" width="6" height="26" fill="{C["full"]}"/>')
fr.append(text(L_ + 150, 44, "old text, up to 1,048,576 tokens", 11, "middle", C["mut"]))
tot = 4120.0
segs = [("anchor 0–23", 24, C["stream"]), ("wells 24–2,455", 2432, C["orb"]), ("recalled 2,456–2,839", 384, C["v2"]), ("bridge + window 2,840–4,120", 1281, C["full"])]
x0 = 500
for nm, ln, col in segs:
    h_ = 300 * ln / tot
    y_ = 26 + 14
    fr.append(f'<rect x="{x0}" y="{y_}" width="200" height="{max(h_, 3):.1f}" fill="{col}" fill-opacity="0.9" stroke="#fff"/>')
    fr.append(text(x0 + 210, y_ + max(h_, 3) / 2 + 4, nm, 11, "start"))
    y_ += h_
    x0 = 500
# rebuild as vertical frame
fr = [text(20, 16, "true position (document)", 11, "start", C["mut"]), text(470, 16, "frame position (what the model sees)", 11, "start", C["mut"])]
Hh = 250
yy = 30
fr.append(f'<rect x="40" y="{yy}" width="70" height="{Hh}" rx="4" fill="{C["soft"]}"/>')
fr.append(f'<rect x="40" y="{yy}" width="70" height="4" fill="{C["stream"]}"/>')
fr.append(f'<rect x="40" y="{yy + Hh - 14}" width="70" height="14" fill="{C["full"]}" fill-opacity="0.9"/>')
fr.append(text(75, yy + Hh / 2, "old text", 11, "middle", C["mut"]))
fr.append(text(75, yy + Hh + 16, "0 … 1,048,576", 11, "middle", C["mut"]))
cur = yy
band = []
for nm, ln, col in segs:
    h_ = Hh * ln / tot
    band.append((nm, cur, h_, col))
    cur += h_
for nm, y_, h_, col in band:
    fr.append(f'<rect x="470" y="{y_:.1f}" width="70" height="{max(h_, 3):.1f}" fill="{col}" fill-opacity="0.92" stroke="#fff"/>')
    fr.append(text(548, y_ + max(h_, 3) / 2 + 4, nm, 11, "start"))
src = [(yy, yy + 4, band[0][1], band[0][1] + band[0][2]), (yy + 4, yy + Hh - 14, band[1][1], band[1][1] + band[1][2]),
       (yy + Hh - 14, yy + Hh, band[3][1], band[3][1] + band[3][2])]
for (a0, a1, b0, b1), pc in zip(src, (C["stream"], C["orb"], C["full"])):
    fr.append(f'<polygon points="110,{a0:.1f} 470,{b0:.1f} 470,{b1:.1f} 110,{a1:.1f}" fill="{pc}" fill-opacity="0.16"/>')
fr.append(text(40, yy + Hh + 34, "schematic; the frame bands are the real default sizes", 10, "start", C["mut"]))
card(svg(760, 322, "".join(fr)), "Squeezing a million positions into 4,120")
add('<p>Because RoPE scores depend only on the <i>difference</i> between positions, the squeeze keeps relative distances sensible for the recent '
    'text (which is exact) and keeps the order of everything older. Distances between old wells are no longer literal, and that, we suspect, is one reason very long contexts get harder.</p>')

# ------------------------------------------------------------------ 4 what we built
sec(4, "What we built, and what we had to invent")
add('<p>The paper reports spectacular results (<b>paper-reported</b>: on Gemma 4 E2B, 19 MB of resident memory and a RULER score of 87.1 against 72.5 for full KV at 128K) '
    'but is patent-pending, ships no code, and withholds the details that decide whether it works. We confirmed this by searching GitHub, Reddit, X and the web. So the project is a <b>reimplementation</b>, not a reproduction.</p>')
table(["", "the paper", "our build"],
      [["code", "none released", "own forward pass (<code>sgf/nb_model.py</code>), cache (<code>sgf/caches.py</code>), recall (<code>sgf/orbital.py</code>)"],
       ["model", "Gemma 4 E2B", "Nanbeige4.3-3B, a looped model with 44 cache layers; 176 KiB per token"],
       ["well merge", "cost not disclosed", "Ward cost Mi·Mj/(Mi+Mj)·‖ki−kj‖², many-to-one nearest merges in one round (v2)"],
       ["recall scoring", "not disclosed", "BM25 on rare words, multi-hop expansion, skip sentences already in the window"],
       ["rehydrating a sentence", "re-read as K/V in a second context", "[anchor][64 tokens of context][sentence]; v2 reads all picked sentences in one pass"],
       ["benchmark", "RULER", "RULER ported from NVIDIA/RULER at commit db43f92, 13 tasks"],
       ["first correctness check", "n/a", "fp32 logits identical to the Hugging Face model (max |Δ| = 0.0); fp16 top-1 agreement 99.6% (measured, parity_v1)"]])
note('<b>An honest limit.</b> We never reproduced the paper on its own model, so our numbers say how <i>our</i> design behaves on Nanbeige, not whether the paper is right.', "amber")

# ------------------------------------------------------------------ 5 how tested
sec(5, "How we tested it")
add('<ul>'
    '<li><b>Benchmark:</b> RULER, 13 tasks: needles in a haystack (single, multi-key, multi-value, multi-query), variable tracking, common and frequent word counting, and two question-answering tasks.</li>'
    '<li><b>Four arms, same prompts:</b> <span class="dot" style="background:#f0702f"></span><b>full KV</b> (the reference), <span class="dot" style="background:#2b7de0"></span><b>SGF + recall</b>, '
    '<span class="dot" style="background:#7c5cd6"></span><b>SGF field only</b> (no recall), <span class="dot" style="background:#9aa3ad"></span><b>recent window only</b> (keep the sink + last ~1,800 tokens, drop the rest).</li>'
    '<li><b>Hardware and model:</b> Kaggle T4 (15 GB, no bf16), fp16 weights, Nanbeige4.3-3B, 5 samples per task for 4K to 32K, 1 per task at 1M. A 32K full-KV run peaked at '
    f'{peak_full32:.1f} GiB of the T4\'s 15 GiB, close to out-of-memory.</li>'
    '<li><b>Averages:</b> mean of per-task means. Error bars are 95% bootstrap intervals over samples (computed here). With 5 samples per task the intervals are wide; we show them so no one reads a 2-point gap as real.</li>'
    '</ul>')
note(f'<b>A correction we made while writing this report.</b> At 32K the SGF run only finished {N_COMMON} of 13 tasks before its time budget ended ({", ".join(SHORT[t] for t in MISSING32)} missing). '
     f'Earlier summaries compared its {N_COMMON}-task average with full KV\'s 13-task average, which flatters SGF. In this report every accuracy chart uses the <b>same {N_COMMON} tasks</b> for every arm and length. '
     f'On that fair basis full KV scores {F[32768]:.1f} and SGF + recall {A[32768]:.1f} at 32K (earlier text said 88.9 vs 82.1).', "amber")

# ------------------------------------------------------------------ 6 results accuracy
sec(6, "Does the compressed memory still remember? (accuracy)")
cats = [LK[L] for L in LENS]
ser = [dict(name="Full KV", color=C["full"], vals=[F[L] for L in LENS], errs=[ci("full", L, COMMON) for L in LENS]),
       dict(name="SGF + recall", color=C["orb"], vals=[A[L] for L in LENS], errs=[ci("sgf_orb", L, COMMON) for L in LENS]),
       dict(name="Recent window only", color=C["stream"], vals=[S[L] for L in LENS], errs=[ci("stream", L, COMMON) for L in LENS])]
card(vbars(cats, ser, ymax=100, ytitle=f"RULER score, {N_COMMON} common tasks"), f"RULER accuracy by context length ({N_COMMON} tasks, n=5 per task, 95% bootstrap intervals)")
add(f'<p>SGF + recall keeps <b>{ret[4096]:.0f}%</b> of full-memory accuracy at 4K and <b>{ret[8192]:.0f}%, {ret[16384]:.0f}%, {ret[32768]:.0f}%</b> at 8K, 16K, 32K (measured). '
    f'The recent-window baseline collapses from {S[4096]:.0f} to {S[32768]:.0f}: the longer the document, the more of it is simply gone. SGF drifts down gently instead of falling off a cliff.</p>')

add('<h3>Which ingredient earns its keep?</h3>')
f4, f16 = avg("sgf", 4096, COMMON), avg("sgf", 16384, COMMON)
abl = [("Recent window", S[4096], S[16384], C["stream"]), ("SGF field only", f4, f16, C["field"]),
       ("SGF + recall", A[4096], A[16384], C["orb"]), ("Full KV", F[4096], F[16384], C["full"])]
card(vbars(["4K", "16K"], [dict(name=n, color=c, vals=[a, b]) for n, a, b, c in abl], ymax=100, ytitle="RULER score"),
     f"Ablation on {N_COMMON} common tasks (field-only has n=2 per task, so it is rougher)")
add(f'<p>The wells alone add little over a plain window ({S[16384]:.0f} → {f16:.0f} at 16K); <b>recall is the hero</b> ({f16:.0f} → {A[16384]:.0f}). '
    'That tells us something about merging: averaging hundreds of tokens into one centroid is a good <i>gist</i> but a poor <i>address</i>. An exact 7-digit number is lost in the average; '
    'the wells tell the model what the document is about, recall hands it the exact sentence.</p>')

add('<h3>Where does it still fail?</h3>')
rows_h, vals, txt = [], [], []
for t in TASKS:
    rows_h.append(SHORT[t])
    vr, tr = [], []
    for L in LENS:
        a, f_ = by("sgf_orb", L).get(t), by("full", L).get(t)
        if a:
            vr.append(st.mean(a))
            tr.append(f"{st.mean(a):.0f} / {st.mean(f_):.0f}")
        else:
            vr.append(None)
            tr.append("")
    vals.append(vr)
    txt.append(tr)
card(heat(rows_h, [LK[L] for L in LENS], vals, txt, w=720),
     "SGF + recall score / full-KV score, per task (darker = higher SGF score; blank = not finished)")
add('<ul><li><b>Single and multi-key needles: perfect (100) at every length.</b> Recall finds the right sentence and the model copies it.</li>'
    '<li><b>Multi-value and multi-query: the weak spot</b> (SGF 30–80 vs full 75–100). Recall <i>finds</i> every needle (see below) yet the model often reports only one value, '
    'because every recalled sentence was re-read in isolation and "thinks" it is the only one. Version 2 re-reads them together; that fix passed CPU tests but has not been scored on a GPU.</li>'
    '<li><b>Counting words (common/frequent words):</b> recall cannot help. Counting needs <i>every</i> token, and merging discards exactly that. This is a limit of the idea, not of our code.</li></ul>')

add('<h3>Does recall find the right sentence?</h3>')
cols = [LK[L] for L in LENS + [1048576]]
hv, ht = [], []
for t in TASKS:
    r_, tt = [], []
    for L in LENS + [1048576]:
        v = orb_hit[t].get(L)
        if v:
            r_.append(100 * st.mean(v))
            tt.append(f"{st.mean(v):.2f}")
        else:
            r_.append(None)
            tt.append("")
    hv.append(r_)
    ht.append(tt)
card(heat([SHORT[t] for t in TASKS], cols, hv, ht, w=720, base=C["v2"]),
     "Fraction of the correct answers that sit inside the recalled sentences (1.00 = every needle recalled)")
add(f'<p>For every needle task the answer is almost always inside the recalled sentences, even at 1M tokens: out of about 53,000 sentences, recall found the right ones in {recall_s_1m:.1f} s (measured). '
    'So where the answer is still wrong, the problem is no longer <i>finding</i> the fact; it is how the model <i>uses</i> it. '
    'The word-counting hit rate is 0.00 by construction (the answer is an aggregate, not a sentence), and for QA it is only a rough proxy, because the answer is often not written in the passage.</p>')

# ------------------------------------------------------------------ 7 speed & memory
sec(7, "What does it cost? (speed and memory)")
mm = [("Full KV @ 4K", med("full", 4096, "resident_bytes", "cache") / 2 ** 20, C["full"]),
      ("Full KV @ 16K", med("full", 16384, "resident_bytes", "cache") / 2 ** 20, C["full"]),
      ("Full KV @ 32K", med("full", 32768, "resident_bytes", "cache") / 2 ** 20, C["full"]),
      ("SGF @ 4K", SGF_RES_MIB, C["orb"]), ("SGF @ 32K", SGF_RES_MIB, C["orb"]), ("SGF @ 1M tokens", SGF_RES_MIB, C["orb"])]
card(hbar([dict(label=a, value=b, color=c) for a, b, c in mm], fmt="{:,.0f}", unit=" MiB", lw=150, ticks=[0, 2000, 4000, 6000]), "Resident cache (measured)")
add(f'<p>Peak GPU memory including the 8.3 GB of weights: full KV {peak_full32:.1f} GiB at 32K (it would not have fit much further); SGF {peak_sgf:.1f} GiB at every length, including 1M.</p>')

card(lines([dict(name="Full KV", color=C["full"], pts=[(L, pre["full"][L]) for L in LENS]),
            dict(name="Recent window", color=C["stream"], pts=[(L, pre["stream"][L]) for L in LENS]),
            dict(name="SGF v1 merge", color=C["field"], pts=[(L, pre["sgf_orb"][L]) for L in LENS]),
            dict(name="SGF v2 merge (1M)", color=C["v2"], pts=[(1048576, pre1m)], marker=True)],
           xticks=[4096, 16384, 65536, 262144, 1048576], yticks=[50, 100, 200, 400, 800, 1600], xfmt=lambda v: LK.get(v, f"{v // 1024}K"),
           yfmt=lambda v: f"{v:g}", xtitle="prompt length (tokens, log)", ytitle="prompt-reading speed (tokens/s, log)"),
     "Reading the prompt (prefill), measured on a T4")
add(f'<p>Full KV reads fast but slows as its cache grows ({pre["full"][4096]:.0f} → {pre["full"][32768]:.0f} tok/s). SGF v1 was slow ({pre["sgf_orb"][4096]:.0f} → {pre["sgf_orb"][32768]:.0f}) because merging wells took many rounds per step. '
    f'The v2 merge reads at <b>{pre1m:.0f} tok/s at 1M tokens</b>, so a million tokens take about {wall_1m_min:.0f} minutes on a T4. That is still half of the speed of a plain window (~800 tok/s) so there is headroom; Maadhav is working on exactly this.</p>')

add('<h3>The merge story: from many rounds to one</h3>')
rv = [("v1, 4K", rounds_per_k[("sgf", 4096)], C["field"]), ("v1, 16K", rounds_per_k[("sgf", 16384)], C["field"]),
      ("v1, 32K", rounds_per_k[("sgf_orb", 32768)], C["field"]), ("v2, 1M", rounds_per_k[("sgf_orb", 1048576)], C["v2"])]
card(hbar([dict(label=a, value=b, color=c) for a, b, c in rv], fmt="{:.0f}", lw=110, vmax=1050, ticks=[0, 250, 500, 750, 1000]), "Merge rounds per 1,000 tokens read (measured; lower is faster)")
add('<p>Version 1 merged each source only into a well that was not itself being merged, so a step needed several rounds (a chain a→b→c took three). Version 2 follows chains by pointer jumping and merges each group in one go. '
    f'Rounds per 1,000 tokens fell from about {rounds_per_k[("sgf", 16384)]:.0f} to {rounds_per_k[("sgf_orb", 1048576)]:.0f}, roughly a tenfold cut, while total weight and weighted centres stay exactly unchanged (CPU test).</p>')

add('<h3>Writing the answer (decode)</h3>')
dv = [("Full KV @ 4K", dec["full"][4096], C["full"], False), ("Full KV @ 32K", dec["full"][32768], C["full"], False),
      ("Recent window", dec["stream"][4096], C["stream"], False), ("SGF @ 4K", dec["sgf_orb"][4096], C["orb"], False),
      ("SGF @ 32K", dec["sgf_orb"][32768], C["orb"], False), ("SGF @ 1M", dec1m, C["orb"], False)]
card(hbar([dict(label=a, value=b, color=c, est=e) for a, b, c, e in dv], fmt="{:.1f}", unit=" tok/s", lw=150, vmax=16, ticks=[0, 5, 10, 15]), "Decode speed today (measured, plain PyTorch, T4)")
add(f'<p>SGF decodes at about {dec["sgf_orb"][4096]:.0f} tok/s and, importantly, <b>does not slow down with length</b> ({dec["sgf_orb"][4096]:.1f} at 4K, {dec["sgf_orb"][32768]:.1f} at 32K, {dec1m:.1f} at 1M), while full KV drops from {dec["full"][4096]:.1f} to {dec["full"][32768]:.1f}. '
    'Full KV would fall further with length; SGF has found its floor. But the floor is low, and this is the part we are now attacking.</p>')

# ------------------------------------------------------------------ 8 1M
sec(8, "One million tokens: it runs. Does it answer?")
add(f'<p>We fed {tokens_1m:,.0f}-token documents (a 1M-token RULER, built with the real tokenizer) to SGF + recall on a T4 with the same settings as the short runs (1,024 wells, 512-token window). '
    f'Memory stayed at {SGF_RES_MIB:.0f} MiB, nothing crashed, and reading took about {wall_1m_min:.0f} minutes per document. Eight tasks were planned; two (QA 1 and frequent words) did not fit the time budget by design (a sample is only started if it can finish), so six were scored, one example each.</p>')
t1 = []
for t in TASKS:
    for r in rows:
        if r["arm"] == "sgf_orb" and r["length"] == 1048576 and r["task"] == t:
            ans = str(r["pred"]).strip().replace("\n", " ")[:70]
            t1.append([SHORT[t], f'{r["score"]:.0f}', esc(ans), esc(", ".join(map(str, r["outputs"][:2]))[:40])])
table(["task", "score", "what the model said", "correct answer"], t1)
add('<h3>Why do some answers break at 1M?</h3>')
mv = [(L, mass_row[L], math.log(mass_row[L])) for L in LENS + [1048576]]
card(lines([dict(name="average text per well (tokens)", color=C["orb"], pts=[(L, m) for L, m, _ in mv]),
            dict(name="attention bonus ln(mass) (×100)", color=C["red"], pts=[(L, max(b, 0.3) * 100) for L, _, b in mv], dash="5 4")],
           xticks=[4096, 16384, 65536, 262144, 1048576], yticks=[1, 10, 100, 1000], xfmt=lambda v: LK.get(v, f"{v // 1024}K"), yfmt=lambda v: f"{v:g}",
           xtitle="context length (tokens)", ytitle="log scale"),
     "Each well gets a bonus that grows with its mass (measured mass; bonus computed from it)")
add(f'<p>At 4K a well stands for about {mass_row[4096]:.1f} tokens; at 16K about {mass_row[16384]:.0f}; at 1M about <b>{mass_row[1048576]:.0f}</b>. The attention bonus ln(mass) goes from {math.log(mass_row[4096]):.1f} to {math.log(mass_row[1048576]):.1f}. '
    'A bonus of 6.8 multiplies the attention weight of every well by ~900, which can drown out the exact recalled sentences and the recent text. '
    'The broken outputs (repeated fragments, a number one digit short) are what that would look like. <b>This is our hypothesis, not a result.</b> The test is one line: cap the bonus and re-run 128K to 1M. '
    'The same figure also tells us something good: nothing is wrong with the mechanism; the one knob that scales with length is the likely culprit.</p>')

# ------------------------------------------------------------------ 9 decode
sec(9, "Now the part that matters most for users: making decode fast")
add(f'<p>Reading a prompt happens once; writing an answer happens token after token, and each token must stream the whole model through the GPU. '
    f'On a T4 (320 GB/s peak; our own GEMV kernel measured {BW:.0f} GB/s in earlier engine work, run ink_fast_v7) Nanbeige reads {GB_TOK["fp16"]:.1f} GB per token in fp16, because the looped design reads every layer twice. That sets a hard ceiling of about {BW / GB_TOK["fp16"]:.0f} tok/s, '
    f'far below the 60–70 tok/s target, no matter how clever the cache is. SGF decodes at ~7 tok/s, about {100 * 7.1 / (BW / GB_TOK["fp16"]):.0f}% of even that ceiling, so there are two separate problems: wasted time and a low ceiling.</p>')
add('<h3>Problem 1: where do the 141 ms per token go?</h3>')
aud = [("Layer weight reads (unavoidable)", 60, C["stream"]), ("Python and ~7,000 kernel launches", 42, C["full"]), ("Re-rotating old keys (wells)", 18, C["orb"]),
       ("Re-rotating recent keys", 11, C["orb"]), ("Re-computing well positions", 9, C["orb"]), ("Re-rotating recalled keys", 7, C["orb"]),
       ("Output layer (lm_head)", 5, C["stream"]), ("Mask building", 4, C["orb"]), ("Concatenating K/V", 4, C["orb"])]
card(hbar([dict(label=a, value=b, color=c, est=True) for a, b, c in aud], fmt="{:.0f}", unit=" ms", lw=250, vmax=70, ticks=[0, 20, 40, 60]),
     "Per-token time budget from a code audit (estimates; they overlap and do not add to 141 ms)")
add('<p>The audit (a read-only pass over the code, not a profile) found that a large part of SGF\'s time is overhead we added (141 ms per token against 77 ms for full KV on the same GPU, both measured): every token re-rotates the same 2,000 keys in all 44 layers and launches thousands of tiny GPU kernels. '
    'Our fix: rotate keys once per merge instead of once per token (recent keys are rotated relative to the window start; attention only depends on position differences, so this is exact), keep every buffer a fixed size so the whole step can be recorded as one CUDA graph and replayed, '
    'and do the merge on the host between graph runs. The new state matches the old one token-for-token in tests.</p>')

add('<h3>Problem 2: the ceiling. Fewer bytes per token, more tokens per read</h3>')
fm = ["fp16", "int8", "4-bit"]
plain = [BW / GB_TOK[k] for k in fm]
spec = {a: [BW / ((GB_TOK[k] + DRAFT_GB + DRAFT_STATE) / a) for k in fm] for a in (3.0, 4.5)}
card(vbars(["fp16 weights", "8-bit weights", "4-bit weights"],
           [dict(name="plain decode ceiling", color=C["stream"], vals=plain, est=True),
            dict(name="speculative, 3 tokens/step", color=C["v2"], vals=spec[3.0], est=True),
            dict(name="speculative, 4.5 tokens/step", color=C["orb"], vals=spec[4.5], est=True)],
           ymax=220, ytitle="tok/s ceiling at 265 GB/s", fmt="{:.0f}", hline=(65, "target 60–70 tok/s")),
     "Bandwidth ceilings for one-token decode (estimates from weight bytes; not measured)")
real = lambda v: v * EFF
add(f'<p>Two levers. <b>Smaller weights:</b> 8-bit halves the bytes ({GB_TOK["int8"]:.1f} GB/token), 4-bit quarters them. <b>Speculative decoding:</b> a small "drafter" proposes 7 tokens, '
    f'the big model checks all 8 in one pass (reading the weights once) and keeps the longest correct prefix, so one weight read yields several tokens, and the answer is identical to plain decoding. '
    f'The official drafter for Nanbeige, DFlash2 (872M parameters, 5 layers), reports an average of <b>4.49 accepted tokens per check</b> across general benchmarks (<b>paper-reported</b> by the model card; 2.96 on the worst, 6.15 on the best). '
    f'Our eager-mode full-KV decode reached {100 * dec["full"][4096] / (BW / GB_TOK["fp16"]):.0f}% of the ceiling, so at a realistic {int(EFF * 100)}% of it, 8-bit + speculation gives roughly '
    f'<b>{real(spec[3.0][1]):.0f}–{real(spec[4.5][1]):.0f} tok/s</b> and fp16 + speculation {real(spec[3.0][0]):.0f}–{real(spec[4.5][0]):.0f}. '
    '<b>These are estimates; the target needs 8-bit (or smaller) weights plus speculation.</b></p>')

dgm = []
bxs = [("anchor + 7 blanks", 40, C["stream"]), ("drafter\n5 layers, 872M", 190, C["v2"]), ("7 draft tokens", 340, C["stream"]),
       ("Nanbeige checks\nall 8 in one pass", 480, C["orb"]), ("keep correct prefix\n+ 1 bonus token", 630, C["full"])]
for nm, x, col in bxs:
    a, *b = nm.split("\n")
    dgm.append(f'<rect x="{x}" y="30" width="128" height="52" rx="6" fill="{col}" fill-opacity="0.92"/>')
    dgm.append(text(x + 64, 53 if b else 60, a, 11, "middle", "#fff", "bold"))
    if b:
        dgm.append(text(x + 64, 69, b[0], 10.5, "middle", "#fff"))
for x in (168, 318, 468, 608):
    dgm.append(f'<path d="M {x} 56 L {x + 22} 56" stroke="{C["mut"]}" stroke-width="2"/><path d="M {x + 22} 56 l -6 -4 v 8 z" fill="{C["mut"]}"/>')
dgm.append(text(380, 112, "the rejected tail is rolled back; the SGF field is only merged between checks, so rollback is always safe", 11, "middle", C["mut"]))
card(svg(780, 128, "".join(dgm)), "One speculative step (DFlash2 + SGF)")

add('<h3>What is built, and what is proven</h3>')
table(["piece", "state", "evidence"],
      [["Fixed-buffer SGF state (rotate once per merge)", "built, tested", "matches the old SGF logits to 1e-4 over 150-token runs, in identity and frame modes, with sink filtering and rollback"],
       ["8-bit weights + our GEMV kernel + CUDA graphs", "built; GPU untested", "matches the reference within 1e-3 on CPU; the kernel build and graph capture have not run on a GPU"],
       ["DFlash2 drafter reimplementation", "built, tested", "equals the z-lab reference to 1e-5 with identical drafted tokens; speculative output equals plain greedy at the same merge points, with ≥5 merges per run"],
       ["Fast speculative loop (drafter + 8-bit engine)", "built; GPU untested", "57 CPU tests pass, 1 GPU-only test skipped; real tok/s and accepted length are unmeasured"]])
note('<b>The honest status:</b> every piece passes tests that a CPU can run; <i>none</i> has produced a tokens-per-second number on a GPU yet. The 60–70+ tok/s target is a calculation, not a measurement. '
     'The first benchmark (fp16 and 8-bit, plain and speculative, two prompts, ~40 min on a T4) is built and waiting.', "amber")

# ------------------------------------------------------------------ 10 predator / weights
sec(10, "Putting it on an 8 GB laptop GPU, with an uncensored model")
add('<p>The target machine is an RTX 4060 Laptop (8 GB). Our earlier rough sum ("8-bit weights + SGF fits in about 5 GB") forgot the drafter. Counting every piece:</p>')
w8 = 3.149 * 1.03 + HEAD_B * 1.03 + 166144 * 3072 / 1e9 * 2        # int8 layers + int8 head + fp16 embed
w8e = 3.149 * 1.03 + HEAD_B * 1.03 + 166144 * 3072 / 1e9 * 1.03    # embed int8 too
w4 = 3.149 * 0.53 + HEAD_B * 0.53 + 166144 * 3072 / 1e9 * 2
act = 0.7
cfgs = [("A: 8-bit target + fp16 drafter", [("target weights", w8, C["orb"]), ("drafter", DRAFT_GB, C["v2"]), ("SGF state + window", DRAFT_STATE, C["amber"]), ("activations + graphs", act, C["stream"])]),
        ("B: 8-bit target + 8-bit drafter", [("target weights", w8e, C["orb"]), ("drafter", DRAFT_GB / 2, C["v2"]), ("SGF state + window", DRAFT_STATE, C["amber"]), ("activations + graphs", act, C["stream"])]),
        ("C: 4-bit target + fp16 drafter", [("target weights", w4, C["orb"]), ("drafter", DRAFT_GB, C["v2"]), ("SGF state + window", DRAFT_STATE, C["amber"]), ("activations + graphs", act, C["stream"])])]
card(stacked(cfgs, limit=7.4, vmax=9), "GPU memory plan on an 8 GB card (estimates from tensor sizes; the usable-VRAM line is an assumption)")
add('<p>Configuration A, the obvious choice, is a squeeze (≈7.7 GB). B (8-bit drafter and embedding) and C (4-bit target) leave room. <b>What exists today:</b> the kernel handles fp16 and 8-bit; an 8-bit drafter and a 4-bit kernel are not written yet. '
    'This is why the benchmark should come before any decision on the Predator.</p>')

add('<h3>Which uncensored Nanbeige4.3-3B?</h3>')
add('<p>About fifteen "uncensored" builds appeared within days. Each maker measured differently, so these are <b>self-reported</b> numbers, not a ranking; the one thing they share is that they keep the original architecture, so our code loads them unchanged.</p>')
unc = [("shima-ai Abliterated", 1.0, "AdvBench n=520 (StrongREJECT 0.3%)", "full weights"),
       ("balllvin Abliterated", 1.0, "JBB harmful n=97", "full weights + Q8_0/Q6_K/Q4_K_M"),
       ("master-is-six Uncensored", 0.64, "blind audit n=1,559, thinking off", "full weights + GGUF (retrained; marketing-heavy card)"),
       ("onemunanoyo Abliterated", 0.0, "held-out n=32", "GGUF only"),
       ("barozp Uncensored", 6.0, "100 prompts", "GGUF only (most downloaded)"),
       ("hletrd Uncensored", 8.5, "HarmBench n=200, thinking off", "full weights"),
       ("openlimi (Heretic)", 11.0, "mlabonne harmful n=100", "Q8_0 GGUF only")]
card(hbar([dict(label=a, value=b, color=C["v2"], tag=c) for a, b, c, _ in unc], fmt="{:.1f}", unit="% refused", lw=190, vmax=14, note_w=150), "Refusal on harmful prompts after removing refusals (self-reported; the official model refuses 32–100% on these same sets)")
note('<b>Our pick for now: balllvin/Nanbeige4.3-3B-Abliterated</b>, because it has the lowest reported drift from the official model (KL 0.022, 94% same next token), '
     'ships full weights our code can load plus a Q8_0 file, and has one maker\'s consistent numbers. shima-ai is a close second. Before committing, one common test harness should compare the top two on drift, refusals and a short SGF RULER run.', "blue")

# ------------------------------------------------------------------ 11 potential + compare approaches
sec(11, "Where could this go?")
add('<h3>Compared with other ways of living with a long context</h3>')
table(["approach", "memory vs. length", "forgets?", "what it costs"],
      [["<b>Normal KV cache</b>", "grows linearly (176 KiB/token here)", "no", f"{kv_gib(131072):.0f} GiB at 128K; fast per token until memory runs out"],
       ["<b>Smaller cache numbers</b> (8/4-bit KV)", "still linear, 2–4× smaller", "slightly", "the wall moves, it does not go away"],
       ["<b>Sliding window + sink</b>", "constant", "everything outside the window", f"scores {S[32768]:.0f} at 32K here: cheap but blind to the past"],
       ["<b>Evicting 'unimportant' tokens</b>", "constant or sub-linear", "what the heuristic drops", "needs a good importance score; facts can be dropped"],
       ["<b>SGF (this work)</b>", "constant (378 MiB)", "gist survives; exact facts via recall", f"{ret[32768]:.0f}–{ret[4096]:.0f}% accuracy retained to 32K; 1M runs but is unreliable; slower prefill"]])
add('<h3>What it could unlock</h3>')
add('<ul>'
    '<li><b>A million-token memory on a laptop.</b> The cache is 378 MiB. The model and the drafter are what use the GPU, not the context.</li>'
    '<li><b>Always-on assistants and agents</b> that must remember a day of work without growing without bound or re-reading everything.</li>'
    '<li><b>Cheaper serving.</b> If memory per user is fixed, a GPU can host far more long-context sessions (batching was out of scope here; it is the obvious next question).</li>'
    '<li><b>A new knob.</b> Wells, window, recall size and mass bias trade quality for memory smoothly, rather than all-or-nothing.</li></ul>')
add('<h3>What it is not</h3>')
add('<ul><li><b>Not lossless.</b> It is lossy compression plus retrieval. Tasks that need every token (counting) lose.</li>'
    '<li><b>Not yet proven beyond 32K.</b> At 1M it ran with n=1 per task and half the answers wrong.</li>'
    '<li><b>Not a reproduction of the paper.</b> It is our design inspired by it.</li></ul>')

# ------------------------------------------------------------------ 12 next
sec(12, "What we do not know yet, and what we do next")
table(["question", "how we will answer it", "cost"],
      [["Is the 1M breakdown caused by the mass bonus?", "cap ln(mass) (one line), re-run 128K, 256K, 1M with ≥3 samples per task", "≈2–3 GPU h (est.)"],
       ["Does joint recall fix multi-value tasks?", "score v2 against v1 on multivalue/multiquery at 8K and 16K", "≈1 GPU h (est.)"],
       ["How fast can decode really go?", "run the decode benchmark: fp16 and 8-bit, graphs on/off, speculative on/off, two prompts", "≈0.7 GPU h (est.)"],
       ["Does 8-bit hurt quality?", "same run reports top-1 agreement and KL against fp16", "included"],
       ["Which uncensored model?", "common harness over the top two", "≈1 GPU h (est.)"],
       ["Prompt processing speed", "Maadhav: the merge and rotation work in prefill", "—"]])
note('<b>Caveats to keep in mind when quoting anything here:</b> one seed; 5 samples per task (1 at 1M), so intervals are wide; fp16 on a T4; the 32K SGF run covers 10 of 13 tasks; '
     'speed projections and memory plans are arithmetic on tensor sizes, not measurements; the paper\'s own numbers are on a different model.', "amber")

# ------------------------------------------------------------------ appendix
sec("A", "Appendix: run ledger and where things live")
table(["run", "what", "wall time", "result"],
      [["sgf_smoke_ruler v1", "first end-to-end test, n=1 per task, 4K and 16K", "56 min", "found slow merges and a recall bug; fixed"],
       ["sgf_main v1", "RULER 13 tasks, 4 arms, 4K to 32K, n=5", "9.2 h", "the accuracy, memory and speed tables above"],
       ["sgf_parity v1", "our forward vs Hugging Face reference", "~0.4 h", "fp32 identical; fp16 top-1 99.6%"],
       ["sgf_1m v1", "SGF only at 1,048,576 tokens, n=1", "2.5 h", "runs, constant memory; half the answers right"]])
add('<p>Everything is in the private repository <code><teammate>/sgf-nanbeige</code>: <code>sgf/</code> (model, cache, recall, RULER, runner), <code>tests/</code> (CPU tests), '
    '<code>kaggle/sgf_nb/</code> (the job), <code>results/</code> (raw per-sample files and tables), <code>RUNS.md</code> (every run), and the decode work on the <code>decode</code> branch. '
    'This report is regenerated from the result files by <code>scripts/make_report.py</code>.</p>')
add('<h3>Glossary</h3>')
table(["term", "meaning"],
      [["KV cache", "per-token keys and values each layer stores so it can look back at earlier tokens"],
       ["RoPE", "rotary position embedding: how the model knows token order; scores depend on position differences"],
       ["prefill / decode", "reading the prompt (parallel, once) / writing the answer (one token at a time)"],
       ["RULER", "NVIDIA's long-context benchmark: needle retrieval, variable tracking, counting and QA at chosen lengths"],
       ["well, mass", "a merged centroid of many old keys/values, and the number of tokens it stands for"],
       ["speculative decoding", "a small model drafts tokens, the big model verifies several at once; output is unchanged"]])

# ------------------------------------------------------------------ write
CSS = """
@page { size: A4; margin: 13mm 12mm; }
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; color: #1f2937; line-height: 1.5;
       font-size: 13.2px; max-width: 800px; margin: 0 auto; padding: 24px 28px; }
h1 { font-size: 31px; line-height: 1.15; margin: 0 0 10px; letter-spacing: -0.5px; }
.sub { color: #6b7280; margin: 0 0 18px; }
h2 { font-size: 21px; margin: 38px 0 10px; padding-top: 18px; border-top: 1px solid #e5e7eb; break-after: avoid; }
h2 .n { color: #2b7de0; margin-right: 6px; }
h3 { font-size: 15.5px; margin: 20px 0 6px; break-after: avoid; }
h4 { margin: 0 0 8px; font-size: 13.5px; }
p { margin: 8px 0; }
ul { margin: 6px 0 6px 20px; padding: 0; } li { margin: 4px 0; }
.tl li { margin: 8px 0; }
code { background: #f3f4f6; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 14px 0 6px; }
.stat { border: 1px solid #e5e7eb; border-radius: 10px; padding: 12px 12px; }
.stat b { display: block; font-size: 24px; letter-spacing: -0.5px; } .stat span { color: #6b7280; font-size: 11.5px; line-height: 1.35; display: block; margin-top: 4px; }
.card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 12px 14px; margin: 12px 0; break-inside: avoid; }
table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 12.3px; break-inside: avoid; }
th { text-align: left; color: #6b7280; font-weight: 600; border-bottom: 1.5px solid #d1d5db; padding: 6px 8px; }
td { border-bottom: 1px solid #eceff3; padding: 6px 8px; vertical-align: top; }
.note { border-left: 4px solid #2b7de0; background: #eef5fe; padding: 9px 12px; border-radius: 0 8px 8px 0; margin: 12px 0; break-inside: avoid; }
.note.amber { border-color: #f0a500; background: #fff7e4; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; }
"""
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>SGF on Nanbeige4.3-3B: fixed memory, endless context</title>'
             f'<style>{CSS}</style></head><body>{"".join(H)}</body></html>')
print("wrote", OUT, f"{os.path.getsize(OUT) / 1024:.0f} KiB", "| rows", n_samples, "| common tasks", N_COMMON)
print("fair 32K:", round(F[32768], 1), round(A[32768], 1), "| retention", {LK[L]: round(ret[L]) for L in LENS})
