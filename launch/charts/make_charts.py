"""Draw the launch charts from the raw result files (stdlib only).

Writes SVG (400 x 300 CSS px) and, if rsvg-convert is present, PNG at 3x (1200 x 900).
Every value is recomputed from results/*/out/*.jsonl; see launch/chart_spec.md and launch/claims.md.

Usage: python3 launch/charts/make_charts.py
"""
import glob, html, json, os, shutil, statistics as st, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.dirname(os.path.abspath(__file__))
W, H = 400, 300
FONT = "Noto Sans, Inter, Helvetica, Arial, sans-serif"
TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, PAST = "#257de0", "#f47230", "#b5b5b5"   # categorical slots 1-2; gray = de-emphasis (past)
BLUE_THIN = "#84b9f3"   # same hue, lighter step: figures from only 1-2 runs


# ---------- data ----------
def rows(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, pat))):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def med(rs, key):
    v = [key(r) for r in rs]
    v = [x for x in v if x is not None]
    return st.median(v), len(v)


R = "results/"
V1_1M = [r for r in rows(R + "sgf_1m_v1/out/sgf_orb*.jsonl") if r.get("prefill_s")]   # 6 docs finished
NOW_1M = rows(R + "kaggle_1m_gaps/out/s1234_qa1_qa2.jsonl")    # fp16, one T4
TP2_1M = rows(R + "kaggle_1m_gaps/out/dev42_s2_tp2.jsonl")     # fp16, two T4s
W4_1M = rows(R + "kaggle_res1_32klb/out/r1m_sgf_w4hyb.jsonl")  # W4A16, one T4
V1_32K = [r for r in rows(R + "sgf_main_v1/out/sgf_orb.jsonl") if r.get("length") == 32768 and r.get("prefill_tok_s")]
NOW_32K = rows(R + "kaggle_res1_32klb/out/r32k_sgf_orb.jsonl")
NOW_128K = rows(R + "kaggle_res2_128k/out/r128k_sgf_orb.jsonl")
FULL = rows(R + "sgf_main_v1/out/full.jsonl")
GIB, MIB = 2**30, 2**20
KV_BYTES_PER_TOKEN = 44 * 8 * 128 * 2 * 2   # cache layers x KV heads x head dim x (K,V) x fp16, from sgf/SPEC.md


# ---------- drawing ----------
def text(x, y, s, size=10, col=TXT, anchor="start", weight=400, halo=False):
    h = f' stroke="{SURF}" stroke-width="3" stroke-linejoin="round" paint-order="stroke"' if halo else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{col}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{h}>{html.escape(str(s))}</text>')


def hbar(x0, y, w, h, fill):
    """Horizontal bar: square at the baseline (left), 4px-rounded data end (right)."""
    w = max(w, 1.5)
    r = min(4.0, w / 2, h / 2)
    return (f'<path d="M{x0:.2f},{y:.2f} h{w - r:.2f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.2f} '
            f'a{r},{r} 0 0 1 {-r},{r} h{-(w - r):.2f} z" fill="{fill}"/>')


HATCH = ('<defs><pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         f'<rect width="4" height="4" fill="#fde3d5"/><rect width="1.6" height="4" fill="{ORANGE}"/></pattern></defs>')


def frame(title, subtitle, body, notes, h=H):
    foot = "".join(text(16, h - 10 - 11 * (len(notes) - 1 - i), n, 7.6, TXT2) for i, n in enumerate(notes))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
            f'font-family="{FONT}">{HATCH}<rect width="{W}" height="{h}" fill="{SURF}"/>'
            + text(16, 27, title, 15, TXT, weight=600) + text(16, 43, subtitle, 9.5, TXT2) + body + foot + "</svg>")


def xaxis(x0, x1, y_top, y_bot, vmax, ticks, fmt):
    out = []
    for v in ticks:
        x = x0 + v / vmax * (x1 - x0)
        out.append(f'<line x1="{x:.2f}" x2="{x:.2f}" y1="{y_top}" y2="{y_bot}" stroke="{GRID}" stroke-width="1"/>')
        out.append(text(x, y_bot + 11, fmt(v), 8, TXT2, "middle"))
    return "".join(out)


def bar_chart(title, subtitle, items, vmax, ticks, tick_fmt, notes, label_w=112):
    """items: [(label, sublabel, value, colour, value_label)], one bar per row."""
    x0, x1 = 16 + label_w, 318
    top, row_h, bar_h = 70, 54, 16
    y_bot = top + row_h * len(items) - 8
    b = [xaxis(x0, x1, top - 6, y_bot, vmax, ticks, tick_fmt)]
    b.append(f'<line x1="{x0}" x2="{x0}" y1="{top - 6}" y2="{y_bot}" stroke="{TXT2}" stroke-width="1"/>')
    for i, (lab, sub, v, col, vlab) in enumerate(items):
        yc = top + row_h * i + row_h / 2 - 8
        w = v / vmax * (x1 - x0)
        b.append(hbar(x0, yc - bar_h / 2, w, bar_h, col))
        b.append(text(x0 + w + 6, yc + 3.8, vlab, 11, TXT, weight=600))
        b.append(text(16, yc - 0.5, lab, 10, TXT))
        b.append(text(16, yc + 11, sub, 8, TXT2))
    h = min(H, int(y_bot + 30 + 11 * len(notes)))
    return frame(title, subtitle, "".join(b), notes, h)


def save(name, svg):
    p = os.path.join(OUT, name + ".svg")
    with open(p, "w") as f:
        f.write(svg)
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-z", "3", p, "-o", p[:-4] + ".png"], check=True)
    print("wrote", p)


# ---------- chart 1: cache size by context length ----------
def chart_cache():
    full32, n_full = med([r for r in FULL if r["length"] == 32768], lambda r: r["cache"]["resident_bytes"] / GIB)
    ours = {L: med(rs, lambda r: r["cache"]["resident_bytes"] / MIB) for L, rs in
            [(32768, NOW_32K), (131072, NOW_128K), (1048576, NOW_1M)]}
    alloc = med(NOW_1M, lambda r: r["cache"]["allocated_bytes"] / MIB)[0]
    comp = {L: L * KV_BYTES_PER_TOKEN / GIB for L in (131072, 1048576)}
    groups = [("32K tokens", ours[32768][0], full32, False),
              ("128K tokens", ours[131072][0], comp[131072], True),
              ("1M tokens", ours[1048576][0], comp[1048576], True)]
    x0, x1, vmax = 86, 290, 180.0
    sx = lambda gib: gib / vmax * (x1 - x0)
    top, grp_h, bh, gap = 94, 56, 13, 2
    y_bot = top + grp_h * len(groups) - 12
    b = []
    lx = 16
    for col, lab in [(BLUE, "wellfield"), (ORANGE, "Full KV, fp16 (measured)"), ("url(#hatch)", "Full KV, computed")]:
        b.append(f'<rect x="{lx}" y="55" width="9" height="9" rx="2" fill="{col}"/>')
        b.append(text(lx + 13, 63, lab, 8.6, TXT))
        lx += 13 + len(lab) * 4.5 + 14
    b.append(xaxis(x0, x1, top - 8, y_bot, vmax, [0, 50, 100, 150], lambda v: f"{v:.0f} GiB"))
    xt4 = x0 + sx(16e9 / GIB)
    b.append(f'<line x1="{xt4:.2f}" x2="{xt4:.2f}" y1="{top - 8}" y2="{y_bot}" stroke="{TXT2}" stroke-width="1"/>')
    b.append(text(xt4 + 3, top - 11, "T4 memory: 16 GB (nominal)", 7.8, TXT2))
    b.append(f'<line x1="{x0}" x2="{x0}" y1="{top - 8}" y2="{y_bot}" stroke="{TXT2}" stroke-width="1"/>')
    for i, (lab, mib, gib_full, computed) in enumerate(groups):
        y = top + grp_h * i
        b.append(text(16, y + bh + 4, lab, 10, TXT))
        w_ours = sx(mib / 1024)
        b.append(hbar(x0, y, w_ours, bh, BLUE))
        b.append(text(x0 + max(w_ours, 1.5) + 5, y + bh - 2.5, f"{mib:.0f} MiB", 10, TXT, weight=600, halo=True))
        b.append(text(x0 + max(w_ours, 1.5) + 50, y + bh - 2.5, f"({alloc:.0f} MiB allocated)", 8.4, TXT2, halo=True))
        y2 = y + bh + gap
        b.append(hbar(x0, y2, sx(gib_full), bh, "url(#hatch)" if computed else ORANGE))
        val = f"{gib_full:,.1f} GiB" if gib_full < 10 else f"{gib_full:,.0f} GiB"
        b.append(text(x0 + sx(gib_full) + 5, y2 + bh - 2.5, val, 10, TXT, weight=400 if computed else 600, halo=True))
    return frame("KV cache memory by context length", "Nanbeige4.3-3B, fp16-equivalent cache size, one Kaggle T4",
                 "".join(b),
                 [f"wellfield: {alloc:.0f} MiB allocated at every length. Measured medians: 32K n={ours[32768][1]}, "
                  f"128K n={ours[131072][1]}, 1M n={ours[1048576][1]}.",
                  f"Full KV at 32K measured (n={n_full}). At 128K and 1M it is computed, not run: 176 KiB per token."])


# ---------- chart 2: time to read a 1M-token document ----------
def chart_prefill_1m():
    a, na = med(V1_1M, lambda r: r["wall_s"] / 60)
    b, nb = med(NOW_1M, lambda r: r["wall_s"] / 60)
    c = TP2_1M[0]["wall_s"] / 60
    return bar_chart("Time to read a 1M-token document", "Prefill wall time, field + recall, fp16, Kaggle T4, median per doc",
                     [("First 1M run", f"one T4, n={na}", a, PAST, f"{a:.0f} min"),
                      ("Now", f"one T4, n={nb}", b, BLUE, f"{b:.1f} min"),
                      ("Now, two T4s", "tensor parallel, n=1", c, BLUE_THIN, f"{c:.1f} min")],
                     50, [0, 10, 20, 30, 40, 50], lambda v: f"{v:.0f} min",
                     ["Field + recall on 1,048,576-token RULER documents. First run: sgf_1m_v1; now: kaggle_1m_gaps.",
                      "Lighter bar: a single run on a dev-seed document. First run used an older build (378 MiB cache)."])


# ---------- chart 2b: 32K prefill speed ----------
def chart_prefill_32k():
    a, na = med(V1_32K, lambda r: r["prefill_tok_s"])
    b, nb = med(NOW_32K, lambda r: r["prefill_tok_s"])
    return bar_chart("Prefill speed on a 32K-token document", "Tokens per second, fp16, Kaggle T4, median per document",
                     [("First run", f"n={na}", a, PAST, f"{a:,.0f} tok/s"),
                      ("Now", f"n={nb}", b, BLUE, f"{b:,.0f} tok/s")],
                     1000, [0, 250, 500, 750, 1000], lambda v: f"{v:,.0f}",
                     ["Field + recall, RULER 32K. First run: sgf_main_v1; now: kaggle_res1_32klb."])


# ---------- chart 3: decode speed at 1M ----------
def chart_decode():
    a, na = med(V1_1M, lambda r: r["decode_tok_s"])
    b, nb = med(NOW_1M, lambda r: r["decode_tok_s"])
    c, nc = med(W4_1M, lambda r: r["decode_tok_s"])
    return bar_chart("Decode speed with a 1M-token context", "Generation tokens/s inside full 1M-token runs, Kaggle T4, median per doc",
                     [("First 1M run", f"fp16, n={na}", a, PAST, f"{a:.1f} tok/s"),
                      ("Now", f"fp16, n={nb}", b, BLUE, f"{b:.1f} tok/s"),
                      ("Now, 4-bit weights", f"W4A16, n={nc}", c, BLUE_THIN, f"{c:.1f} tok/s")],
                     25, [0, 5, 10, 15, 20, 25], lambda v: f"{v:.0f}",
                     ["Lighter bar: W4A16 (4-bit weights, 16-bit activations), only 2 runs, both answers correct.",
                      "First run: sgf_1m_v1; fp16 now: kaggle_1m_gaps; W4A16: kaggle_res1_32klb."])


if __name__ == "__main__":
    save("cache_flat", chart_cache())
    save("prefill", chart_prefill_1m())
    save("prefill_32k", chart_prefill_32k())
    save("decode", chart_decode())
