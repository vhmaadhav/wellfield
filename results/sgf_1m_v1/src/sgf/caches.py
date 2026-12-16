"""KV caches with one interface, used by sgf.nb_model.NBModel.

    FullKV    exact cache at true positions (reference arm)
    Streaming sink tokens + recent window, positions re-packed (llama.cpp context-shift style)
    SGFField  SGF-style fixed-size field (arXiv 2612.17084 §3.1-3.2, our reimplementation):
              [anchor][gist wells][recalled][bridge+window][new tokens], keys stored pre-RoPE, wells merged as
              mass-weighted centroids (Ward cost on pre-RoPE keys), +log(mass) logit bias, read-position frame.

Interface: begin(ids) once per forward; attend(cache_layer, q, k, v) per layer with pre-RoPE q [T,nh,d],
k/v [T,nkv,d], returns [T, nh*d]; end() once per forward; stats() -> dict.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# RoPE (rotate-half convention, same frequencies as the official code) ---------------------------------------------
def inv_freq(d: int, theta: float, device) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.int64, device=device).float() / d))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _cos_sin(pos: torch.Tensor, d: int, theta: float, device):
    f = pos.to(device=device, dtype=torch.float32)[..., None] * inv_freq(d, theta, device)
    emb = torch.cat((f, f), dim=-1)
    return emb.cos(), emb.sin()


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [..., N, d]; pos broadcastable to [..., N] (float ok). Returns x rotated to pos, in x.dtype."""
    cos, sin = _cos_sin(pos, x.shape[-1], theta, x.device)
    xf = x.float()
    return (xf * cos + _rotate_half(xf) * sin).to(x.dtype)


def unrope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    cos, sin = _cos_sin(pos, x.shape[-1], theta, x.device)
    xf = x.float()
    return (xf * cos - _rotate_half(xf) * sin).to(x.dtype)


# attention ---------------------------------------------------------------------------------------------------------
def gqa_attn(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask) -> torch.Tensor:
    """q [nh,T,d] (rotated), K/V [nkv,N,d] (rotated K). The rep = nh/nkv query heads of a group are stacked as
    rep*T query rows against their shared KV head (no K/V copies). mask: None; bool [1,T,N] (True = attend,
    same for every head); or float additive [nkv, rep*T, N] (rows ordered head-in-group major, then t)."""
    nh, T, d = q.shape
    nkv, N = K.shape[0], K.shape[1]
    rep = nh // nkv
    qg = q.reshape(nkv, rep * T, d)
    m = None
    if mask is not None:
        if mask.dtype == torch.bool:
            m = mask.reshape(1, T, N) if rep == 1 else mask.reshape(1, 1, T, N).expand(1, rep, T, N).reshape(1, rep * T, N)
        else:
            m = mask
        m = m[None]
    out = F.scaled_dot_product_attention(qg[None], K[None].to(q.dtype), V[None].to(q.dtype), attn_mask=m)
    return out[0].reshape(nh, T, d).transpose(0, 1).reshape(T, nh * d)


def _neg(dtype) -> float:
    return torch.finfo(dtype).min


def frame_positions(p: torch.Tensor, L: float, g_far: float, g_near: float, wb: float) -> torch.Tensor:
    """Paper §3.2 age map + min-gap spacing. p [H,n] representative true positions -> frame positions [H,n].
    Older wells sit farther from the query (smaller positions), all inside [g_far, g_near]."""
    H, n = p.shape
    if n == 0:
        return p.clone()
    p = p.float()
    a = torch.clamp(L - p, min=wb)
    p_old = p.min(dim=1, keepdim=True).values
    D = torch.clamp(L - p_old - wb, min=1.0)
    u = ((a - wb) / D).clamp(0.0, 1.0)
    x = g_near - u * (g_near - g_far)
    gap = min(1.0, (g_near - g_far) / max(n - 1, 1))
    order = p.argsort(dim=1, stable=True)            # oldest first; x is non-decreasing in p
    xs = x.gather(1, order)
    i = torch.arange(n, device=p.device, dtype=torch.float32)
    lo = g_far + i * gap
    hi = g_near - (n - 1 - i) * gap
    xc = torch.maximum(torch.minimum(xs, hi), lo)
    y = torch.cummax(xc - i * gap, dim=1).values + i * gap
    return torch.empty_like(x).scatter_(1, order, y)


def _grow(t: torch.Tensor, need: int, dim: int) -> torch.Tensor:
    """Return t with capacity >= need along dim (doubling), contents kept."""
    cap = t.shape[dim]
    if need <= cap:
        return t
    new_cap = max(need, 2 * cap, 16)
    shape = list(t.shape)
    shape[dim] = new_cap
    out = torch.zeros(shape, dtype=t.dtype, device=t.device)
    out.narrow(dim, 0, cap).copy_(t)
    return out


# Full KV -----------------------------------------------------------------------------------------------------------
class FullKV:
    def __init__(self, cfg, model, max_len: int):
        self.cfg, self.theta = cfg, cfg.theta
        self.dtype = model.dtype
        self.K, self.V = [], []
        for cl in range(cfg.n_cache_layers):
            dev = model.layer_device(cl)
            self.K.append(torch.empty(cfg.n_kv, max_len, cfg.head_dim, dtype=self.dtype, device=dev))
            self.V.append(torch.empty(cfg.n_kv, max_len, cfg.head_dim, dtype=self.dtype, device=dev))
        self.max_len = max_len
        self.len = 0
        self.T = 0
        self._dev = {}

    def begin(self, ids):
        self.T = int(ids.shape[0])
        assert self.len + self.T <= self.max_len, "FullKV overflow"
        self._dev = {}

    def _per_dev(self, dev):
        if dev not in self._dev:
            L, T = self.len, self.T
            pos = torch.arange(L, L + T, device=dev, dtype=torch.float32)
            mask = None
            if T > 1:
                j = torch.arange(L + T, device=dev)
                mask = (j[None, :] <= (L + torch.arange(T, device=dev))[:, None])[None]  # [1,T,L+T] bool
            self._dev[dev] = (pos, mask)
        return self._dev[dev]

    def attend(self, cl, q, k, v):
        pos, mask = self._per_dev(q.device)
        L, T = self.len, self.T
        qr = rope(q.transpose(0, 1), pos, self.theta)
        self.K[cl][:, L:L + T] = rope(k.transpose(0, 1), pos, self.theta)
        self.V[cl][:, L:L + T] = v.transpose(0, 1)
        return gqa_attn(qr, self.K[cl][:, :L + T], self.V[cl][:, :L + T], mask)

    def end(self):
        self.len += self.T

    def stats(self):
        per_tok = self.cfg.n_cache_layers * self.cfg.n_kv * self.cfg.head_dim * 2 * 2
        return {"tokens_seen": self.len, "slots": self.len, "resident_bytes": self.len * per_tok,
                "allocated_bytes": self.max_len * per_tok}


# Streaming (sinks + recent window) ---------------------------------------------------------------------------------
class Streaming:
    """Keeps the first n_sink tokens and the most recent `window` tokens. Keys stored pre-RoPE and re-packed to
    contiguous positions 0..N-1 at every read (like llama.cpp's context shift)."""

    def __init__(self, cfg, model, n_sink: int = 4, window: int = 1024):
        self.cfg, self.theta, self.dtype = cfg, cfg.theta, model.dtype
        self.n_sink, self.window = n_sink, window
        self.K, self.V = [], []
        for cl in range(cfg.n_cache_layers):
            dev = model.layer_device(cl)
            self.K.append(torch.zeros(cfg.n_kv, n_sink + window + 64, cfg.head_dim, dtype=self.dtype, device=dev))
            self.V.append(torch.zeros_like(self.K[-1]))
        self.n = 0          # stored tokens (sinks + recent)
        self.seen = 0
        self.T = 0
        self._dev = {}

    def begin(self, ids):
        self.T = int(ids.shape[0])
        self._dev = {}

    def _per_dev(self, dev):
        if dev not in self._dev:
            N = self.n + self.T
            pos = torch.arange(N, device=dev, dtype=torch.float32)
            mask = None
            if self.T > 1:
                j = torch.arange(N, device=dev)
                mask = (j[None, :] <= (self.n + torch.arange(self.T, device=dev))[:, None])[None]
            self._dev[dev] = (pos, mask)
        return self._dev[dev]

    def attend(self, cl, q, k, v):
        pos, mask = self._per_dev(q.device)
        n, T = self.n, self.T
        self.K[cl] = _grow(self.K[cl], n + T, 1)
        self.V[cl] = _grow(self.V[cl], n + T, 1)
        self.K[cl][:, n:n + T] = k.transpose(0, 1)
        self.V[cl][:, n:n + T] = v.transpose(0, 1)
        Kr = rope(self.K[cl][:, :n + T], pos, self.theta)
        qr = rope(q.transpose(0, 1), pos[n:n + T], self.theta)
        return gqa_attn(qr, Kr, self.V[cl][:, :n + T], mask)

    def end(self):
        self.n += self.T
        self.seen += self.T
        cap = self.n_sink + self.window
        if self.n > cap:
            drop = self.n - cap
            s = self.n_sink
            for cl in range(len(self.K)):
                self.K[cl][:, s:cap] = self.K[cl][:, s + drop:self.n].clone()
                self.V[cl][:, s:cap] = self.V[cl][:, s + drop:self.n].clone()
            self.n = cap

    def stats(self):
        per_tok = self.cfg.n_cache_layers * self.cfg.n_kv * self.cfg.head_dim * 2 * 2
        cap = self.n_sink + self.window
        return {"tokens_seen": self.seen, "slots": self.n, "resident_bytes": cap * per_tok,
                "allocated_bytes": cap * per_tok}


# SGF field ---------------------------------------------------------------------------------------------------------
class SGFField:
    """Fixed-size field (see module docstring). Per cache layer and KV head: anchor (exact, never merged),
    gist wells (key/value centroids, mass, representative position), recalled pool (orbital recall, optional),
    fifo = bridge + window (exact recent tokens). Tokens leaving the window wait in the bridge; when the bridge
    holds >= B tokens it is absorbed: sink tokens are dropped, the rest become wells of mass 1; if a head holds more
    than G wells, pairs are merged (mutual-nearest-neighbour rounds, Ward cost on pre-RoPE keys) until G remain.
    Read positions: identity while the sequence fits in anchor+S, else the paper's frame [0, A+S]."""

    def __init__(self, cfg, model, anchor_len: int = 64, G: int = 1024, W: int = 512, B: int = 256,
                 S: int = 4096, chunk: int = 512, sink_ids=(), R: int = 256, mass_bias: float = 1.0,
                 lossless_check: bool = False):
        self.cfg, self.theta, self.dtype = cfg, cfg.theta, model.dtype
        self.A, self.G, self.W, self.B, self.S, self.chunk, self.R = anchor_len, G, W, B, S, chunk, R
        self.mass_bias = mass_bias
        nkv, d = cfg.n_kv, cfg.head_dim
        self.devs = [model.layer_device(cl) for cl in range(cfg.n_cache_layers)]
        z = lambda cl, n, dt: torch.zeros(nkv, n, d, dtype=dt, device=self.devs[cl])  # noqa: E731
        ncl = cfg.n_cache_layers
        self.ak = [z(cl, anchor_len, self.dtype) for cl in range(ncl)]
        self.av = [z(cl, anchor_len, self.dtype) for cl in range(ncl)]
        g0 = min(G + B + chunk, 1024)
        self.wk = [z(cl, g0, torch.float32) for cl in range(ncl)]
        self.wv = [z(cl, g0, torch.float32) for cl in range(ncl)]
        self.wm = [torch.zeros(nkv, g0, device=self.devs[cl]) for cl in range(ncl)]
        self.wp = [torch.zeros(nkv, g0, device=self.devs[cl]) for cl in range(ncl)]
        f0 = min(W + B + chunk, 2048)
        self.fk = [z(cl, f0, self.dtype) for cl in range(ncl)]
        self.fv = [z(cl, f0, self.dtype) for cl in range(ncl)]
        self.rk = [None] * ncl
        self.rv = [None] * ncl
        self.r = 0
        self.a = 0            # anchor tokens stored
        self.n = 0            # wells per head (same for every head and layer)
        self.f = 0            # fifo tokens stored (bridge + window)
        self.fpos = torch.zeros(0, dtype=torch.float32)   # true positions of fifo tokens (cpu)
        self.fids = torch.zeros(0, dtype=torch.long)
        self.seen = 0
        self.T = 0
        self.na = 0
        self.ids = None
        sink = torch.zeros(max(cfg.vocab, 1), dtype=torch.bool)
        for t in sink_ids:
            if 0 <= int(t) < cfg.vocab:
                sink[int(t)] = True
        self.is_sink = sink
        self.merge_rounds = 0
        self._dev = {}

    # recalled pool (orbital recall) ------------------------------------------------------------------------------
    def set_recalled(self, ks, vs) -> None:
        """ks/vs: per cache layer tensors [nkv, r, d] pre-RoPE (same r for all layers)."""
        self.rk = [k.to(self.devs[cl], self.dtype) for cl, k in enumerate(ks)]
        self.rv = [v.to(self.devs[cl], self.dtype) for cl, v in enumerate(vs)]
        self.r = int(ks[0].shape[1])

    def clear_recalled(self) -> None:
        self.rk = [None] * len(self.rk)
        self.rv = [None] * len(self.rv)
        self.r = 0

    # per forward ---------------------------------------------------------------------------------------------------
    def begin(self, ids):
        self.T = int(ids.shape[0])
        self.ids = ids.detach().to("cpu")
        self.na = int(max(0, min(self.T, self.A - self.seen)))   # leading new tokens that go to the anchor
        self._dev = {}

    def _frame(self) -> bool:
        return self.seen + self.T > self.A + self.S

    def _per_dev(self, dev):
        """Shared (layer-independent) positions and masks for this forward on one device."""
        if dev in self._dev:
            return self._dev[dev]
        T, na, L0 = self.T, self.na, self.seen
        tf = T - na
        a_tot = self.a + na
        newpos = torch.arange(L0, L0 + T, dtype=torch.float32)
        fifo_true = torch.cat([self.fpos, newpos[na:]])             # [f + tf]
        anc_true = torch.arange(a_tot, dtype=torch.float32)
        nf = self.f + tf
        if self._frame():
            top = float(self.A + self.S)
            fifo_pos = top - (nf - 1 - torch.arange(nf, dtype=torch.float32))
            rec_start = (fifo_pos[0] if nf else top + 1) - self.r
        else:
            fifo_pos = fifo_true.clone()
            rec_start = (fifo_true[0] if nf else float(L0 + T)) - self.r
        rec_pos = rec_start + torch.arange(self.r, dtype=torch.float32)
        q_pos = torch.cat([anc_true[self.a:], fifo_pos[self.f:]])  # positions of the T new tokens, in order
        q_true = newpos
        # exact keys: anchor + fifo (true positions for causality), wells/recalled are always older
        key_true_exact = torch.cat([anc_true, fifo_true])
        is_new = torch.zeros(a_tot + nf, dtype=torch.bool)
        is_new[self.a:a_tot] = True
        is_new[a_tot + self.f:] = True
        out = {
            "anc_pos": anc_true.to(dev), "fifo_pos": fifo_pos.to(dev), "rec_pos": rec_pos.to(dev),
            "q_pos": q_pos.to(dev), "q_true": q_true.to(dev), "key_true_exact": key_true_exact.to(dev),
            "is_new": is_new.to(dev), "a_tot": a_tot, "nf": nf,
        }
        self._dev[dev] = out
        return out

    def _wells_pos(self, cl) -> torch.Tensor:
        p = self.wp[cl][:, :self.n]
        if not self._frame():
            return p
        g_far = float(self.A)
        g_near = float(self.A + self.S - (self.W + self.B + self.chunk) - self.R - 1)
        return frame_positions(p, float(self.seen + self.T), g_far, g_near, float(self.W + self.B))

    def attend(self, cl, q, k, v):
        dev = q.device
        P = self._per_dev(dev)
        T, na = self.T, self.na
        tf = T - na
        nkv = self.cfg.n_kv
        kt, vt = k.transpose(0, 1), v.transpose(0, 1)                # [nkv, T, d] pre-RoPE
        if na:
            self.ak[cl][:, self.a:self.a + na] = kt[:, :na]
            self.av[cl][:, self.a:self.a + na] = vt[:, :na]
        if tf:
            self.fk[cl] = _grow(self.fk[cl], self.f + tf, 1)
            self.fv[cl] = _grow(self.fv[cl], self.f + tf, 1)
            self.fk[cl][:, self.f:self.f + tf] = kt[:, na:]
            self.fv[cl][:, self.f:self.f + tf] = vt[:, na:]
        a_tot, nf, n, r = P["a_tot"], P["nf"], self.n, self.r
        parts_k = [rope(self.ak[cl][:, :a_tot], P["anc_pos"], self.theta)]
        parts_v = [self.av[cl][:, :a_tot]]
        if n:
            parts_k.append(rope(self.wk[cl][:, :n].to(self.dtype), self._wells_pos(cl), self.theta))
            parts_v.append(self.wv[cl][:, :n].to(self.dtype))
        if r:
            parts_k.append(rope(self.rk[cl], P["rec_pos"], self.theta))
            parts_v.append(self.rv[cl])
        parts_k.append(rope(self.fk[cl][:, :nf], P["fifo_pos"], self.theta))
        parts_v.append(self.fv[cl][:, :nf])
        K = torch.cat(parts_k, dim=1)
        V = torch.cat(parts_v, dim=1)
        N = K.shape[1]
        qr = rope(q.transpose(0, 1), P["q_pos"], self.theta)
        # mask: causal among new tokens + mass bias on wells
        neg = _neg(self.dtype)
        mask = None
        need_causal = T > 1
        if n or need_causal:
            exact_idx = torch.cat([torch.arange(a_tot, device=dev), torch.arange(a_tot + n + r, N, device=dev)])
            bias = torch.zeros(nkv, N, device=dev, dtype=torch.float32)
            if n and self.mass_bias:
                bias[:, a_tot:a_tot + n] = self.mass_bias * torch.log(self.wm[cl][:, :n].clamp_min(1.0))
            caus = torch.zeros(T, N, device=dev, dtype=torch.float32)
            if need_causal:
                bad = P["is_new"][None, :] & (P["key_true_exact"][None, :] > P["q_true"][:, None])  # [T, exact]
                caus[:, exact_idx] = torch.where(bad, torch.full_like(bad, neg, dtype=torch.float32),
                                                 torch.zeros_like(bad, dtype=torch.float32))
            rep = self.cfg.n_heads // nkv
            mask = (bias[:, None, :] + caus.repeat(rep, 1)[None]).clamp_min(neg).to(self.dtype)
        return gqa_attn(qr, K, V, mask)

    # commit / absorb / merge ----------------------------------------------------------------------------------------
    def end(self):
        T, na = self.T, self.na
        tf = T - na
        newpos = torch.arange(self.seen, self.seen + T, dtype=torch.float32)
        self.a += na
        self.fpos = torch.cat([self.fpos, newpos[na:]])
        self.fids = torch.cat([self.fids, self.ids[na:]])
        self.f += tf
        self.seen += T
        bridge = self.f - self.W
        if bridge >= self.B:
            self._absorb(bridge)
        self._dev = {}

    def _absorb(self, m: int):
        keep = ~self.is_sink[self.fids[:m]]
        keep_idx = torch.nonzero(keep).flatten()
        k_new = int(keep_idx.numel())
        pos_new = self.fpos[:m][keep_idx]
        for cl in range(len(self.fk)):
            dev = self.devs[cl]
            ki = keep_idx.to(dev)
            if k_new:
                need = self.n + k_new
                self.wk[cl] = _grow(self.wk[cl], need, 1)
                self.wv[cl] = _grow(self.wv[cl], need, 1)
                self.wm[cl] = _grow(self.wm[cl], need, 1)
                self.wp[cl] = _grow(self.wp[cl], need, 1)
                self.wk[cl][:, self.n:need] = self.fk[cl][:, :m][:, ki].float()
                self.wv[cl][:, self.n:need] = self.fv[cl][:, :m][:, ki].float()
                self.wm[cl][:, self.n:need] = 1.0
                self.wp[cl][:, self.n:need] = pos_new.to(dev)[None, :]
            rest = self.f - m
            self.fk[cl][:, :rest] = self.fk[cl][:, m:self.f].clone()
            self.fv[cl][:, :rest] = self.fv[cl][:, m:self.f].clone()
        self.fpos = self.fpos[m:].clone()
        self.fids = self.fids[m:].clone()
        self.f -= m
        self.n += k_new
        if self.n > self.G:
            for cl in range(len(self.wk)):
                self._merge_layer(cl, self.n - self.G)
            self.n = self.G

    @torch.no_grad()
    def _merge_layer(self, cl: int, m: int):
        """Remove m wells per head by merging. Each round: Ward cost  c_ij = Mi*Mj/(Mi+Mj) * ||k_i - k_j||^2  on
        pre-RoPE key centroids; every alive well points at its cheapest partner. In a mutual pair the higher index
        is never a source (it is the pair's target). The (remaining) m cheapest candidates become sources; chains
        (a->b->c with b also a source) are followed to their first non-source well by pointer jumping, and each
        target absorbs its whole group, mass-weighted, in one step. One round normally removes all m (v1 needed
        ~6 rounds per absorb because a source whose target was also a source had to wait)."""
        n = self.n
        # contiguous working copies (buffer slices [:, :n] are not contiguous); written back at the end
        K = self.wk[cl][:, :n].clone()
        Vv = self.wv[cl][:, :n].clone()
        M = self.wm[cl][:, :n].clone()
        Pp = self.wp[cl][:, :n].clone()
        H, _, d = K.shape
        dev = K.device
        alive = torch.ones(H, n, dtype=torch.bool, device=dev)
        rem = torch.full((H,), m, dtype=torch.long, device=dev)
        ar = torch.arange(n, device=dev)
        inf = float("inf")
        rounds = 0
        jumps = max(1, (n - 1).bit_length())                       # 2**jumps >= n: covers any chain length
        while int(rem.max()) > 0:
            rounds += 1
            sq = (K * K).sum(-1)
            C = (sq[:, :, None] + sq[:, None, :] - 2.0 * (K @ K.transpose(1, 2))).clamp_min_(0.0)
            C.mul_((M[:, :, None] * M[:, None, :]) / (M[:, :, None] + M[:, None, :]).clamp_min(1e-9))
            dead = ~alive
            C.masked_fill_(dead[:, :, None] | dead[:, None, :], inf)
            C.diagonal(dim1=1, dim2=2).fill_(inf)
            cmin, nn = C.min(dim=-1)
            del C
            mutual = nn.gather(1, nn) == ar[None, :]
            cand = alive & torch.isfinite(cmin) & ~(mutual & (ar[None, :] > nn))
            srt, order = torch.where(cand, cmin, inf).sort(dim=1)
            ok = (ar[None, :] < rem[:, None]) & torch.isfinite(srt)
            src = torch.zeros(H, n, dtype=torch.bool, device=dev)
            src.scatter_(1, order, ok)
            parent = torch.where(src, nn, ar[None, :].expand(H, n))
            for _ in range(jumps):
                parent = parent.gather(1, parent)
            stuck = src & src.gather(1, parent)                     # only on exact cost ties (cycle of sources)
            src &= ~stuck                                          # those wait; wells pointing into them stop there
            if not bool(src.any()):
                raise RuntimeError("SGF merge made no progress")
            hi, ii = src.nonzero(as_tuple=True)
            flat_t = hi * n + parent[hi, ii]
            flat_s = hi * n + ii
            Mf = M.view(-1)
            ms = Mf[flat_s]
            Mnew = Mf.clone().index_add_(0, flat_t, ms)
            for f in (K.view(H * n, d), Vv.view(H * n, d), Pp.view(H * n, 1)):
                acc = f * Mf[:, None]
                acc.index_add_(0, flat_t, f[flat_s] * ms[:, None])
                f.copy_(acc / Mnew[:, None].clamp_min(1e-9))
            Mf.copy_(Mnew)
            Mf[flat_s] = 0.0
            alive[hi, ii] = False
            rem -= src.sum(dim=1)
        self.merge_rounds += rounds
        keep = n - m
        idx = alive.to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, :keep]   # alive first
        self.wk[cl][:, :keep] = K.gather(1, idx[:, :, None].expand(-1, -1, d))
        self.wv[cl][:, :keep] = Vv.gather(1, idx[:, :, None].expand(-1, -1, d))
        self.wm[cl][:, :keep] = M.gather(1, idx)
        self.wp[cl][:, :keep] = Pp.gather(1, idx)

    def stats(self):
        cfg = self.cfg
        per_slot = cfg.n_cache_layers * cfg.n_kv * cfg.head_dim * 2 * 2          # fp16-equivalent bytes per slot
        cap_slots = self.A + self.G + self.R + self.W + self.B
        alloc = 0
        for lst in (self.ak, self.av, self.wk, self.wv, self.wm, self.wp, self.fk, self.fv):
            alloc += sum(t.numel() * t.element_size() for t in lst)
        mass = torch.stack([self.wm[cl][:, :self.n].sum(-1).cpu() for cl in range(len(self.wm))]) \
            if self.n else torch.zeros(len(self.wm), cfg.n_kv)
        return {"tokens_seen": self.seen, "slots": self.a + self.n + self.r + self.f,
                "resident_bytes": cap_slots * per_slot, "allocated_bytes": alloc,
                "wells": self.n, "well_mass": mass, "window": min(self.f, self.W),
                "bridge": max(self.f - self.W, 0), "anchor": self.a, "recalled": self.r,
                "merge_rounds": self.merge_rounds, "frame": self._frame()}
