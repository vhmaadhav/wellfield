"""Orbital memory v0 (our own design; the paper withholds its gates and recall scoring).

Document mode (paper §3.5): the user message is split into a body and a tail (the question at the end). The body
is read into the field; its sentences are stored as text records with their token spans. Before the tail is read,
records are selected by BM25 over content words of the tail, with multi-hop expansion (words of selected records
are added to the query, for chained facts such as RULER variable tracking). Selected records are rehydrated as
K/V: each is re-prefilled from position 0 behind [anchor][the tokens just before it][the record] on the same
weights, and only the record's own pre-RoPE K/V are kept (paper §3.4). They go into SGFField's recalled pool for
this turn only.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import torch

from sgf.caches import gqa_attn, rope

_WORD = re.compile(r"[A-Za-z0-9]+")
_STOP = set("""a an and are as at be but by for from has have he her his i in is it its of on or she that the their
them they this to was were what when where which who will with would you your all any each mentioned provided text
above below following answer question based given documents only give me do not output other words find variables
assigned value special magic numbers number hidden within make sure memorize quiz afterwards about""".split())


def words(s: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(s)]


@dataclass
class Record:
    tok_start: int
    tok_end: int
    text: str


def split_tail(user_text: str, max_tail_chars: int = 1500) -> int:
    """Char offset where the tail (question) starts inside the user message: the last newline whose tail is
    non-trivial (>= 20 chars) and <= max_tail_chars. Returns len(user_text) if no split is found."""
    pos = len(user_text)
    while True:
        j = user_text.rfind("\n", 0, pos)
        if j <= 0:
            return len(user_text)
        tail = user_text[j:].strip()
        if len(tail) >= 20:
            return j if len(user_text) - j <= max_tail_chars else len(user_text)
        pos = j


_SENT = re.compile(r"[^\n.!?]*(?:[.!?]+|\n|$)")


def build_store(text: str, offsets, body_start_char: int, body_end_char: int, min_chars: int = 8,
                max_tokens: int = 96) -> list[Record]:
    """Split text[body_start:body_end] into sentence units and map them to token spans via `offsets`
    (list of (char_start, char_end) per prompt token, from a fast tokenizer)."""
    starts = [o[0] for o in offsets]
    import bisect
    recs = []
    for m in _SENT.finditer(text, body_start_char, body_end_char):
        s, e = m.start(), m.end()
        frag = text[s:e].strip()
        if len(frag) < min_chars:
            continue
        ts = bisect.bisect_right(starts, s) - 1
        te = bisect.bisect_left(starts, e)
        ts = max(ts, 0)
        if te <= ts:
            continue
        te = min(te, ts + max_tokens)
        recs.append(Record(ts, te, frag))
    return recs


class BM25:
    def __init__(self, records: list[Record], k1: float = 1.2, b: float = 0.75):
        self.recs = records
        self.docs = [Counter(w for w in words(r.text)) for r in records]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        N = max(len(self.docs), 1)
        self.idf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b
        self.inv: dict[str, list[int]] = {}
        for i, d in enumerate(self.docs):
            for w in d:
                self.inv.setdefault(w, []).append(i)

    def scores(self, qwords: dict[str, float]) -> dict[int, float]:
        out: dict[int, float] = {}
        for w, qw in qwords.items():
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in self.inv[w]:
                tf = self.docs[i][w]
                denom = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                out[i] = out.get(i, 0.0) + qw * idf * tf * (self.k1 + 1) / denom
        return out


def select(records: list[Record], query: str, k: int = 12, hops: int = 5, max_tokens: int = 384,
           min_idf_frac: float = 0.8, rel: float = 0.75, skip_from: int | None = None) -> list[Record]:
    """BM25 top records for the query (score >= rel * best), then up to `hops` expansions with the rare words
    (idf >= min_idf_frac * max idf) of what was selected. Records starting at or after token `skip_from` are
    still in the exact window and are skipped (paper §3.4)."""
    if skip_from is not None:
        records = [r for r in records if r.tok_start < skip_from]
    if not records:
        return []
    bm = BM25(records)
    max_idf = max(bm.idf.values()) if bm.idf else 1.0
    q = {w: 1.0 for w in words(query) if w not in _STOP}
    chosen: list[int] = []
    seen_words = set(q)
    for hop in range(hops + 1):
        sc = bm.scores(q)
        cand = sorted((i for i in sc if i not in chosen), key=lambda i: -sc[i])
        if not cand:
            break
        top = sc[cand[0]]
        take = [i for i in cand[: (k if hop == 0 else 3)] if sc[i] >= rel * top]
        if not take:
            break
        chosen.extend(take)
        # expansion: rare words of newly selected records
        q = {}
        for i in take:
            for w in bm.docs[i]:
                if w in _STOP or w in seen_words:
                    continue
                if bm.idf.get(w, 0.0) >= min_idf_frac * max_idf:
                    q[w] = 1.0
        seen_words |= set(q)
        if not q:
            break
    out, tot = [], 0
    for i in chosen:
        r = records[i]
        n = r.tok_end - r.tok_start
        if tot + n > max_tokens:
            continue
        out.append(r)
        tot += n
    return sorted(out, key=lambda r: r.tok_start)


class Capture:
    """Exact cache at positions 0.. that keeps pre-RoPE K/V (used to rehydrate records)."""

    def __init__(self, cfg, model):
        self.cfg, self.theta = cfg, cfg.theta
        self.k = [None] * cfg.n_cache_layers
        self.v = [None] * cfg.n_cache_layers
        self.len = 0
        self.T = 0

    def begin(self, ids):
        self.T = int(ids.shape[0])

    def attend(self, cl, q, k, v):
        dev = q.device
        kt, vt = k.transpose(0, 1), v.transpose(0, 1)
        self.k[cl] = kt if self.k[cl] is None else torch.cat([self.k[cl], kt], 1)
        self.v[cl] = vt if self.v[cl] is None else torch.cat([self.v[cl], vt], 1)
        N = self.k[cl].shape[1]
        pos = torch.arange(N, device=dev, dtype=torch.float32)
        mask = None
        if self.T > 1:
            j = torch.arange(N, device=dev)
            mask = (j[None, :] <= (self.len + torch.arange(self.T, device=dev))[:, None])[None]
        return gqa_attn(rope(q.transpose(0, 1), pos[self.len:], self.theta), rope(self.k[cl], pos, self.theta),
                        self.v[cl], mask)

    def end(self):
        self.len += self.T


@torch.no_grad()
def rehydrate(model, prompt_ids: torch.Tensor, records: list[Record], anchor_len: int, pre_tokens: int = 64,
              joint: bool = True):
    """Returns per-cache-layer (ks, vs) lists of [nkv, r, d] pre-RoPE tensors for the records, in order.
    joint=True: one pass over [anchor][pre_1][rec_1][pre_2][rec_2]... in document order (pre text never repeats
    tokens already included), so later records see earlier ones as in the document. joint=False: one pass per
    record over [anchor][pre][rec] (v1; every record is computed as if it were the only one)."""
    cfg = model.cfg
    ids = prompt_ids.reshape(-1).cpu()
    if not records:
        return None, None
    if joint:
        segs, spans, pos, prev_end = [ids[:anchor_len]], [], anchor_len, anchor_len
        for r in sorted(records, key=lambda x: x.tok_start):
            pre_s = min(max(anchor_len, r.tok_start - pre_tokens, prev_end), r.tok_start)
            s0 = max(r.tok_start, prev_end)                       # overlapping records: keep tokens once
            segs.append(ids[pre_s:s0])
            pos += s0 - pre_s
            if r.tok_end > s0:
                segs.append(ids[s0:r.tok_end])
                spans.append((pos, pos + r.tok_end - s0))
                pos += r.tok_end - s0
            prev_end = max(prev_end, r.tok_end)
        cap = Capture(cfg, model)
        model.forward(torch.cat(segs), cap, logits="last")
        sel = torch.cat([torch.arange(a, b) for a, b in spans])
        return ([cap.k[cl][:, sel.to(cap.k[cl].device)] for cl in range(cfg.n_cache_layers)],
                [cap.v[cl][:, sel.to(cap.v[cl].device)] for cl in range(cfg.n_cache_layers)])
    ks = [[] for _ in range(cfg.n_cache_layers)]
    vs = [[] for _ in range(cfg.n_cache_layers)]
    for r in records:
        pre_s = max(anchor_len, r.tok_start - pre_tokens)
        seq = torch.cat([ids[:anchor_len], ids[pre_s:r.tok_start], ids[r.tok_start:r.tok_end]])
        n_rec = r.tok_end - r.tok_start
        cap = Capture(cfg, model)
        model.forward(seq, cap, logits="last")
        for cl in range(cfg.n_cache_layers):
            ks[cl].append(cap.k[cl][:, -n_rec:])
            vs[cl].append(cap.v[cl][:, -n_rec:])
    if not records:
        return None, None
    return [torch.cat(x, 1) for x in ks], [torch.cat(x, 1) for x in vs]
