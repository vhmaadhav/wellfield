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

_STOP_V2 = _STOP | set("""most common frequent frequently appear appeared appears list top coded three ten count many
often explain explanation ignore please tell state name according chain chains variable assignment passage passages
provide using document one two four five six seven eight nine 10""".split())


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
    (list of (char_start, char_end) per prompt token, from a fast tokenizer). Uses an O(N) two-pointer scan."""
    n_tok = len(offsets)
    recs = []
    ti_s = 0
    ti_e = 0
    for m in _SENT.finditer(text, body_start_char, body_end_char):
        s, e = m.start(), m.end()
        frag = text[s:e].strip()
        if len(frag) < min_chars:
            continue
        while ti_s < n_tok and offsets[ti_s][0] <= s:
            ti_s += 1
        ts = max(ti_s - 1, 0)
        if ti_e < ts:
            ti_e = ts
        while ti_e < n_tok and offsets[ti_e][0] < e:
            ti_e += 1
        te = ti_e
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


def select_v2(records: list[Record], query: str, k: int = 12, hops: int = 5, max_tokens: int = 384,
              min_idf_frac: float = 0.50, rel: float = 0.35, neighbors: int = 1,
              min_query_idf: float = 1.5, skip_from: int | None = None) -> list[Record]:
    """Task-agnostic improved orbital retrieval:
    1) Expanded instruction stopwords + minimum IDF specificity gate (avoids pulling junk on corpus-wide queries).
    2) Coverage-aware hop-0 BM25 with exact-text deduplication: ranks candidates by coverage-decayed query weights
       so multi-entity / multi-query prompts cover every distinct query term, skips verbatim duplicates (crucial when
       long documents repeat boilerplate or paragraphs), and gates acceptance by raw BM25 >= rel * raw_top.
    3) Multi-hop expansion using the top-6 rarest non-stopword terms (idf >= min_idf_frac * max_idf) per hit.
    4) Optional ±neighbors adjacent sentence expansion into remaining token budget for pronoun/paragraph context.
    """
    if skip_from is not None:
        records = [r for r in records if r.tok_start < skip_from]
    if not records:
        return []
    bm = BM25(records)
    max_idf = max(bm.idf.values()) if bm.idf else 1.0
    q_terms = [w for w in words(query) if w not in _STOP_V2 and w in bm.idf]
    if not q_terms:
        return []
    # Specificity gate: skip if no query term is rare enough to distinguish specific passages
    if max(bm.idf[w] for w in q_terms) < min_query_idf:
        return []

    raw_q = {w: 1.0 for w in q_terms}
    raw_sc = bm.scores(raw_q)
    if not raw_sc:
        return []
    raw_top = max(raw_sc.values())
    if raw_top <= 0.0:
        return []

    def _norm(idx: int) -> str:
        return " ".join(records[idx].text.lower().split())

    # Hop 0: coverage-aware greedy selection with verbatim deduplication
    chosen: list[int] = []
    chosen_set: set[int] = set()
    chosen_texts: set[str] = set()
    cov_w = dict(raw_q)
    for _ in range(k):
        sc = bm.scores(cov_w)
        best_i = None
        best_s = -1.0
        for i, s in sc.items():
            if i in chosen_set:
                continue
            if raw_sc.get(i, 0.0) < rel * raw_top:
                continue
            if s > best_s and _norm(i) not in chosen_texts:
                best_s = s
                best_i = i
        if best_i is None:
            break
        chosen.append(best_i)
        chosen_set.add(best_i)
        chosen_texts.add(_norm(best_i))
        for w in bm.docs[best_i]:
            if w in cov_w:
                cov_w[w] = max(cov_w[w] * 0.5, 0.15)

    # Hops 1..hops: focused rare-word multi-hop expansion from top-3 hop-0 hits with verbatim deduplication.
    # Hop 1 uses min_idf_frac (captures named bridge entities); deeper hops require stricter IDF (>= max(min_idf_frac, 0.75))
    # so multi-hop chains (e.g. variable tracking) are followed cleanly without drifting into unrelated topics.
    seen_words = set(raw_q)
    frontier = list(chosen[:3])
    hop1_hits: list[int] = []
    deep_hits: list[int] = []
    for hop_idx in range(hops):
        idf_cut = min_idf_frac if hop_idx == 0 else max(min_idf_frac, 0.75)
        q_exp: dict[str, float] = {}
        for i in frontier:
            cands_w = [
                (bm.idf.get(w, 0.0), w)
                for w in bm.docs[i]
                if w not in _STOP_V2 and w not in seen_words and bm.idf.get(w, 0.0) >= idf_cut * max_idf
            ]
            cands_w.sort(reverse=True)
            for _, w in cands_w[:6]:
                q_exp[w] = 1.0
        if not q_exp:
            break
        seen_words |= set(q_exp)
        sc = bm.scores(q_exp)
        cand = sorted((i for i in sc if i not in chosen_set), key=lambda i: -sc[i])
        if not cand:
            break
        hop_top = sc[cand[0]]
        take = []
        for i in cand:
            if sc[i] < 0.55 * hop_top:
                break
            nt = _norm(i)
            if nt in chosen_texts:
                continue
            chosen_texts.add(nt)
            take.append(i)
            if len(take) >= 3:
                break
        if not take:
            break
        if hop_idx == 0:
            hop1_hits.extend(take)
        else:
            deep_hits.extend(take)
        chosen_set.update(take)
        frontier = take

    # Fill token budget: prioritize primary hop-0 hits + hop-1 bridge hits + deeper chain hits
    ordered = chosen[:4] + hop1_hits + deep_hits + chosen[4:]
    selected_idx: list[int] = []
    selected_set: set[int] = set()
    selected_texts: set[str] = set()
    tot = 0
    for i in ordered:
        r = records[i]
        n = r.tok_end - r.tok_start
        if tot + n > max_tokens:
            continue
        selected_idx.append(i)
        selected_set.add(i)
        selected_texts.add(_norm(i))
        tot += n

    # Neighbor sentence expansion into remaining budget (prioritizing hop-1 + top hop-0 hits).
    # Short headings/titles (<= 12 tokens) expand forward up to +2 sentences so the following paragraph is included.
    if neighbors > 0 and tot < max_tokens:
        n_recs = len(records)
        base = [i for i in (hop1_hits + chosen[:4] + chosen[4:] + deep_hits) if i in selected_set]
        for i in base:
            ri = records[i]
            ri_len = ri.tok_end - ri.tok_start
            offsets = []
            for dist in range(1, neighbors + 1):
                offsets.append(dist)
                if ri_len > 12:
                    offsets.append(-dist)
            if ri_len <= 12:
                offsets.append(neighbors + 1)
            for off in offsets:
                nb = i + off
                if nb < 0 or nb >= n_recs or nb in selected_set:
                    continue
                rn = records[nb]
                # Only pull closely adjacent sentences (same paragraph/document neighborhood)
                if abs(rn.tok_start - ri.tok_start) > 160:
                    continue
                nt = _norm(nb)
                if nt in selected_texts:
                    continue
                n = rn.tok_end - rn.tok_start
                if tot + n > max_tokens:
                    continue
                selected_idx.append(nb)
                selected_set.add(nb)
                selected_texts.add(nt)
                tot += n

    return sorted((records[i] for i in selected_idx), key=lambda r: r.tok_start)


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
        is_causal = False
        if self.T > 1:
            if self.len == 0:
                is_causal = True
            else:
                j = torch.arange(N, device=dev)
                mask = (j[None, :] <= (self.len + torch.arange(self.T, device=dev))[:, None])[None]
        return gqa_attn(rope(q.transpose(0, 1), pos[self.len:], self.theta), rope(self.k[cl], pos, self.theta),
                        self.v[cl], mask, is_causal=is_causal)

    def end(self):
        self.len += self.T


@torch.no_grad()
def rehydrate(model, prompt_ids: torch.Tensor, records: list[Record], anchor_len: int, pre_tokens: int = 64,
              joint: bool = True):
    """Returns per-cache-layer (ks, vs) lists of [nkv, r, d] pre-RoPE tensors for the records, in order.
    For NBModelTP2, returns ((ks0, ks1), (vs0, vs1)).
    joint=True: one pass over [anchor][pre_1][rec_1][pre_2][rec_2]... in document order (pre text never repeats
    tokens already included), so later records see earlier ones as in the document. joint=False: one pass per
    record over [anchor][pre][rec] (v1; every record is computed as if it were the only one)."""
    cfg = model.cfg
    is_tp2 = hasattr(model, "shard_cfg")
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
        if not spans:
            return None, None
        seq = torch.cat(segs)
        sel = torch.cat([torch.arange(a, b) for a, b in spans])
        if is_tp2:
            from sgf.tp2 import CacheTP2
            cap0, cap1 = Capture(model.shard_cfg, model), Capture(model.shard_cfg, model)
            model.forward(seq, CacheTP2(cap0, cap1), logits="none")
            ks_pair, vs_pair = [], []
            for cap in (cap0, cap1):
                sel_d = sel.to(cap.k[0].device)
                ks_pair.append([cap.k[cl][:, sel_d] for cl in range(cfg.n_cache_layers)])
                vs_pair.append([cap.v[cl][:, sel_d] for cl in range(cfg.n_cache_layers)])
            return tuple(ks_pair), tuple(vs_pair)
        cap = Capture(cfg, model)
        model.forward(seq, cap, logits="none")
        indices = {dev: sel.to(dev) for dev in {k.device for k in cap.k}}
        return ([cap.k[cl][:, indices[cap.k[cl].device]] for cl in range(cfg.n_cache_layers)],
                [cap.v[cl][:, indices[cap.v[cl].device]] for cl in range(cfg.n_cache_layers)])
    ks = [[] for _ in range(cfg.n_cache_layers)]
    vs = [[] for _ in range(cfg.n_cache_layers)]
    for r in records:
        pre_s = max(anchor_len, r.tok_start - pre_tokens)
        seq = torch.cat([ids[:anchor_len], ids[pre_s:r.tok_start], ids[r.tok_start:r.tok_end]])
        n_rec = r.tok_end - r.tok_start
        cap = Capture(cfg, model)
        model.forward(seq, cap, logits="none")
        for cl in range(cfg.n_cache_layers):
            ks[cl].append(cap.k[cl][:, -n_rec:])
            vs[cl].append(cap.v[cl][:, -n_rec:])
    if not records:
        return None, None
    return [torch.cat(x, 1) for x in ks], [torch.cat(x, 1) for x in vs]


def compact_prompt(ids, records, prefix_end, recent_start, context=0):
    """Keep the instructions, selected spans and recent tail once each, in original order."""
    spans = [(0, prefix_end), (recent_start, len(ids))]
    if context < 0:
        raise ValueError("context must be non-negative")
    spans.extend((r.tok_start - context, r.tok_end + context) for r in records)
    pieces, cursor = [], 0
    for start, end in sorted(spans):
        start = max(cursor, start)
        if end > start:
            pieces.append(ids[start:end])
            cursor = end
    return torch.cat(pieces)
