"""Tiny stdlib SVG chart helpers for the SGF report (no matplotlib; vector output, Redline-report look)."""
import html
import math

C = dict(full="#f0702f", orb="#2b7de0", field="#7c5cd6", stream="#9aa3ad", v2="#1fb596", amber="#f0a500",
         red="#d64550", ink="#1f2937", mut="#6b7280", grid="#e5e7eb", soft="#f3f4f6")
FONT = "-apple-system,BlinkMacSystemFont,Helvetica,Arial,sans-serif"


def esc(s):
    return html.escape(str(s))


def hatch_defs():
    out = ['<svg width="0" height="0" style="position:absolute"><defs>']
    for col in set(C.values()):
        out.append(f'<pattern id="h{col[1:]}" width="6" height="6" patternUnits="userSpaceOnUse" '
                   f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{col}" fill-opacity="0.28"/>'
                   f'<rect width="2.6" height="6" fill="{col}" fill-opacity="0.9"/></pattern>')
    out.append("</defs></svg>")
    return "".join(out)


def fill(col, est=False):
    return f"url(#h{col[1:]})" if est else col


def svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="{FONT}" font-size="12" fill="{C["ink"]}">{body}</svg>')


def text(x, y, s, size=12, anchor="start", color=None, weight="normal", rot=None):
    t = f' transform="rotate({rot} {x} {y})"' if rot is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{color or C["ink"]}"{t}>{esc(s)}</text>')


def legend(items, x, y, gap=18):
    """items: (label, color, est)"""
    out, cx = [], x
    for lab, col, est in items:
        out.append(f'<rect x="{cx}" y="{y - 10}" width="12" height="12" rx="2" fill="{fill(col, est)}"/>')
        out.append(text(cx + 17, y, lab, 12))
        cx += 17 + 7 * len(lab) + gap
    return "".join(out)


def hbar(items, w=720, lw=200, vmax=None, fmt="{:.1f}", rowh=30, unit="", note_w=0, ticks=None):
    """items: dict(label, value, color, est=False, err=None, tag=None)."""
    vmax = vmax or max(i["value"] for i in items) * 1.12
    h = rowh * len(items) + 24
    pw = w - lw - 70 - note_w
    out = []
    if ticks:
        for t in ticks:
            x = lw + pw * t / vmax
            out.append(f'<line x1="{x:.1f}" y1="4" x2="{x:.1f}" y2="{h - 18}" stroke="{C["grid"]}"/>')
            out.append(text(x, h - 4, fmt.format(t), 11, "middle", C["mut"]))
    for k, it in enumerate(items):
        y = 6 + k * rowh
        bw = pw * it["value"] / vmax
        out.append(text(lw - 10, y + rowh * 0.55, it["label"], 12, "end"))
        out.append(f'<rect x="{lw}" y="{y + 3}" width="{max(bw, 1):.1f}" height="{rowh - 9}" rx="3" '
                   f'fill="{fill(it["color"], it.get("est", False))}"/>')
        if it.get("err"):
            lo, hi = it["err"]
            xa, xb = lw + pw * lo / vmax, lw + pw * hi / vmax
            ym = y + rowh / 2 - 1
            out.append(f'<line x1="{xa:.1f}" y1="{ym}" x2="{xb:.1f}" y2="{ym}" stroke="{C["ink"]}" stroke-width="1.2"/>')
            for xx in (xa, xb):
                out.append(f'<line x1="{xx:.1f}" y1="{ym - 4}" x2="{xx:.1f}" y2="{ym + 4}" stroke="{C["ink"]}" stroke-width="1.2"/>')
        lab = fmt.format(it["value"]) + unit + (f'  {it["tag"]}' if it.get("tag") else "")
        xe = lw + bw + 6
        if it.get("err"):
            xe = lw + pw * it["err"][1] / vmax + 6
        out.append(text(xe, y + rowh * 0.55, lab, 12))
    return svg(w, h, "".join(out))


def vbars(cats, series, w=720, h=320, ymax=100, ytitle="", fmt="{:.0f}", yticks=None, label_vals=True, hline=None):
    """series: dict(name,color,vals[list or None],errs[list of (lo,hi) or None],est=False)."""
    ml, mr, mt, mb = 52, 12, 34, 46
    pw, ph = w - ml - mr, h - mt - mb
    out = [legend([(s["name"], s["color"], s.get("est", False)) for s in series], ml, 16)]
    yt = yticks or [0, ymax * 0.25, ymax * 0.5, ymax * 0.75, ymax]
    for t in yt:
        y = mt + ph - ph * t / ymax
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="{C["grid"]}"/>')
        out.append(text(ml - 6, y + 4, fmt.format(t), 11, "end", C["mut"]))
    if ytitle:
        out.append(text(14, mt + ph / 2, ytitle, 11, "middle", C["mut"], rot=-90))
    if hline:
        y = mt + ph - ph * hline[0] / ymax
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="{C["red"]}" stroke-dasharray="5 4"/>')
        out.append(text(ml + 6, y - 5, hline[1], 11, "start", C["red"]))
    gw = pw / len(cats)
    n = len(series)
    bw = min(46, gw * 0.8 / n)
    for ci, cat in enumerate(cats):
        gx = ml + gw * ci + gw / 2 - bw * n / 2
        out.append(text(ml + gw * ci + gw / 2, h - mb + 18, cat, 12, "middle"))
        for si, s in enumerate(series):
            v = s["vals"][ci]
            if v is None:
                continue
            bh = ph * v / ymax
            x, y = gx + si * bw, mt + ph - bh
            out.append(f'<rect x="{x + 1:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" height="{max(bh, 0.5):.1f}" rx="2" '
                       f'fill="{fill(s["color"], s.get("est", False))}"/>')
            top = y
            e = (s.get("errs") or [None] * len(cats))[ci]
            if e:
                ya, yb = mt + ph - ph * e[1] / ymax, mt + ph - ph * e[0] / ymax
                xm = x + bw / 2
                out.append(f'<line x1="{xm:.1f}" y1="{ya:.1f}" x2="{xm:.1f}" y2="{yb:.1f}" stroke="{C["ink"]}" stroke-width="1"/>')
                out.append(f'<line x1="{xm - 3:.1f}" y1="{ya:.1f}" x2="{xm + 3:.1f}" y2="{ya:.1f}" stroke="{C["ink"]}"/>')
                out.append(f'<line x1="{xm - 3:.1f}" y1="{yb:.1f}" x2="{xm + 3:.1f}" y2="{yb:.1f}" stroke="{C["ink"]}"/>')
                top = min(top, ya)
            if label_vals:
                out.append(text(x + bw / 2, top - 4, fmt.format(v), 10.5, "middle"))
    return svg(w, h, "".join(out))


def lines(series, xticks, yticks, w=720, h=340, xlog=True, ylog=True, xfmt=str, yfmt=str, xtitle="", ytitle="",
          hlines=(), vlines=(), annotations=()):
    """series: dict(name,color,pts,dash=None,marker=True,est=False)."""
    ml, mr, mt, mb = 62, 16, 34, 50
    pw, ph = w - ml - mr, h - mt - mb
    f = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    g = (lambda v: math.log10(v)) if ylog else (lambda v: v)
    x0, x1 = f(xticks[0]), f(xticks[-1])
    y0, y1 = g(yticks[0]), g(yticks[-1])
    X = lambda v: ml + pw * (f(v) - x0) / (x1 - x0)
    Y = lambda v: mt + ph - ph * (g(v) - y0) / (y1 - y0)
    out = [legend([(s["name"], s["color"], False) for s in series], ml, 16)]
    for t in yticks:
        out.append(f'<line x1="{ml}" y1="{Y(t):.1f}" x2="{w - mr}" y2="{Y(t):.1f}" stroke="{C["grid"]}"/>')
        out.append(text(ml - 6, Y(t) + 4, yfmt(t), 11, "end", C["mut"]))
    for t in xticks:
        out.append(f'<line x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt + ph}" stroke="{C["grid"]}"/>')
        out.append(text(X(t), mt + ph + 16, xfmt(t), 11, "middle", C["mut"]))
    if xtitle:
        out.append(text(ml + pw / 2, h - 6, xtitle, 11, "middle", C["mut"]))
    if ytitle:
        out.append(text(14, mt + ph / 2, ytitle, 11, "middle", C["mut"], rot=-90))
    for v, lab, col in hlines:
        out.append(f'<line x1="{ml}" y1="{Y(v):.1f}" x2="{w - mr}" y2="{Y(v):.1f}" stroke="{col}" stroke-dasharray="6 4" stroke-width="1.4"/>')
        out.append(text(w - mr - 2, Y(v) - 5, lab, 11, "end", col))
    for v, lab, col in vlines:
        out.append(f'<line x1="{X(v):.1f}" y1="{mt}" x2="{X(v):.1f}" y2="{mt + ph}" stroke="{col}" stroke-dasharray="6 4" stroke-width="1.4"/>')
        out.append(text(X(v) + 4, mt + 12, lab, 11, "start", col))
    for s in series:
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in s["pts"])
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" stroke-width="2.4"{dash}/>')
        if s.get("marker", True):
            for a, b in s["pts"]:
                out.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="3.6" fill="{s["color"]}" stroke="#fff" stroke-width="1.2"/>')
    for ax, ay, lab, col, anchor in annotations:
        out.append(text(X(ax), Y(ay), lab, 11, anchor, col, "bold"))
    return svg(w, h, "".join(out))


def heat(rows, cols, vals, texts=None, w=720, lw=130, cellh=26, base=C["orb"], vmin=0, vmax=100, title_cols=None):
    cw = (w - lw - 6) / len(cols)
    h = 30 + cellh * len(rows)
    out = []
    for ci, c in enumerate(cols):
        out.append(text(lw + cw * ci + cw / 2, 18, c, 12, "middle", C["mut"], "bold"))
    br, bg, bb = int(base[1:3], 16), int(base[3:5], 16), int(base[5:7], 16)
    for ri, r in enumerate(rows):
        y = 26 + ri * cellh
        out.append(text(lw - 8, y + cellh * 0.64, r, 12, "end"))
        for ci in range(len(cols)):
            v = vals[ri][ci]
            x = lw + cw * ci
            if v is None:
                out.append(f'<rect x="{x + 1:.1f}" y="{y + 1}" width="{cw - 2:.1f}" height="{cellh - 2}" rx="3" fill="{C["soft"]}"/>')
                out.append(text(x + cw / 2, y + cellh * 0.64, "–", 11, "middle", C["mut"]))
                continue
            t = max(0.0, min(1.0, (v - vmin) / (vmax - vmin)))
            rr, gg, b2 = (int(255 + (cc - 255) * (0.12 + 0.88 * t)) for cc in (br, bg, bb))
            out.append(f'<rect x="{x + 1:.1f}" y="{y + 1}" width="{cw - 2:.1f}" height="{cellh - 2}" rx="3" fill="rgb({rr},{gg},{b2})"/>')
            lab = texts[ri][ci] if texts else f"{v:.0f}"
            out.append(text(x + cw / 2, y + cellh * 0.64, lab, 11, "middle", "#fff" if t > 0.55 else C["ink"]))
    return svg(w, h, "".join(out))


def stacked(items, w=720, lw=210, vmax=None, limit=None, rowh=34, fmt="{:.1f}"):
    """items: (label, [(seg, value, color)])"""
    tot = [sum(v for _, v, _ in segs) for _, segs in items]
    vmax = vmax or max(tot + [limit or 0]) * 1.08
    pw = w - lw - 60
    h = rowh * len(items) + 40
    out = [legend(_uniq_legend(items), lw, 14, gap=10)]
    for k, (lab, segs) in enumerate(items):
        y = 30 + k * rowh
        out.append(text(lw - 10, y + rowh * 0.55, lab, 12, "end"))
        x = lw
        for seg, v, col in segs:
            bw = pw * v / vmax
            out.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{bw:.1f}" height="{rowh - 10}" fill="{col}" stroke="#fff" stroke-width="1"/>')
            x += bw
        out.append(text(x + 6, y + rowh * 0.55, fmt.format(tot[k]) + " GB", 12, "start", C["red"] if limit and tot[k] > limit else C["ink"], "bold"))
    if limit:
        xl = lw + pw * limit / vmax
        out.append(f'<line x1="{xl:.1f}" y1="26" x2="{xl:.1f}" y2="{h - 6}" stroke="{C["red"]}" stroke-width="1.6" stroke-dasharray="5 4"/>')
        out.append(text(xl + 4, h - 8, f"usable ≈{limit} GB (est.)", 11, "start", C["red"]))
    return svg(w, h, "".join(out))


def _uniq_legend(items):
    seen, out = set(), []
    for _, segs in items:
        for seg, _, col in segs:
            if seg not in seen:
                seen.add(seg)
                out.append((seg, col, False))
    return out
