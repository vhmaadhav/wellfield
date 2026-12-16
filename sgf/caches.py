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


import torch
import torch.nn.functional as F

from sgf import cuda_ops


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
def gqa_attn(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask, is_causal: bool = False) -> torch.Tensor:
    """q [nh,T,d] (rotated), K/V [nkv,N,d] (rotated K). The rep = nh/nkv query heads of a group are stacked as
    rep*T query rows against their shared KV head (no K/V copies). mask: None; bool [1,T,N] (True = attend,
    same for every head); or float additive [nkv, T, N] or [nkv, rep*T, N] (rows ordered head-in-group major, then t)."""
    nh, T, d = q.shape
    nkv = K.shape[0]
    rep = nh // nkv
    K, V = K.to(q.dtype), V.to(q.dtype)
    if is_causal and mask is None and T > 1:
        out = F.scaled_dot_product_attention(q.reshape(nkv, rep, T, d),
                                             K[:, None].expand(-1, rep, -1, -1),
                                             V[:, None].expand(-1, rep, -1, -1),
                                             is_causal=True)
    elif T == 1 or mask is None or (mask.dtype != torch.bool and mask.shape[-2] != T):
        # Decode keeps all the query heads of a group in one GEMM. Also accept legacy flat masks.
        out = F.scaled_dot_product_attention(q.reshape(1, nkv, rep * T, d), K[None], V[None], attn_mask=mask)
    else:
        # Broadcast across query heads. No repeated K/V or rep*T by N mask allocation.
        out = F.scaled_dot_product_attention(q.reshape(nkv, rep, T, d),
                                             K[:, None].expand(-1, rep, -1, -1),
                                             V[:, None].expand(-1, rep, -1, -1),
                                             attn_mask=mask[:, None])
    return out.reshape(nh, T, d).transpose(0, 1).reshape(T, nh * d)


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
    def __init__(self, cfg, model, max_len: int, fast_kernels: bool = False):
        self.cfg, self.theta = cfg, cfg.theta
        self.dtype = model.dtype
        self.fast_kernels = fast_kernels
        self.K, self.V = [], []
        for cl in range(cfg.n_cache_layers):
            dev = model.layer_device(cl)
            self.K.append(torch.empty(cfg.n_kv, max_len, cfg.head_dim, dtype=self.dtype, device=dev))
            self.V.append(torch.empty(cfg.n_kv, max_len, cfg.head_dim, dtype=self.dtype, device=dev))
        self.max_len = max_len
        self.len = 0
        self.T = 0
        self._dev = {}
        self._inv = {}
        self._qbuf = {}
        self._scratch = {}
        self._in_graph = False

    def can_graph_decode(self, dev: torch.device) -> bool:
        rep = self.cfg.n_heads // self.cfg.n_kv
        devs = {k.device for k in self.K}
        return (self.fast_kernels and len(devs) == 1 and dev in devs and self.dtype == torch.float16
                and dev.type == "cuda" and self.cfg.head_dim <= 128 and rep <= 8
                and self.len < self.max_len and cuda_ops.extra_kernels(dev) is not None)

    def setup_graph_buffers(self, dev: torch.device) -> None:
        if dev not in self._inv:
            self._inv[dev] = inv_freq(self.cfg.head_dim, self.theta, dev)
        if dev not in self._scratch:
            nkv, nh, d = self.cfg.n_kv, self.cfg.n_heads, self.cfg.head_dim
            rep = nh // nkv
            num_splits = 32
            self._scratch[dev] = {
                "num_splits": num_splits,
                "part_o": torch.empty(nkv, num_splits, rep, d, dtype=torch.float32, device=dev),
                "part_ml": torch.empty(nkv, num_splits, rep, 2, dtype=torch.float32, device=dev),
                "dec_out": torch.empty(1, nh * d, dtype=self.dtype, device=dev),
                "meta_i": torch.zeros(1, dtype=torch.int32, device=dev),
            }

    def prepare_graph_step(self, dev: torch.device) -> None:
        self._scratch[dev]["meta_i"][0] = self.len + 1
        self.T = 1

    def commit_graph_step(self, tok_id: int) -> bool:
        self.len += 1
        return self.len >= self.max_len

    def begin(self, ids):
        self.T = int(ids.shape[0])
        assert self.len + self.T <= self.max_len, "FullKV overflow"
        self._dev = {}

    def _per_dev(self, dev):
        if dev not in self._dev:
            L, T = self.len, self.T
            pos = torch.arange(L, L + T, device=dev, dtype=torch.float32)
            mask = None
            is_causal = False
            if T > 1:
                if L == 0:
                    is_causal = True
                else:
                    j = torch.arange(L + T, device=dev)
                    mask = (j[None, :] <= (L + torch.arange(T, device=dev))[:, None])[None]  # [1,T,L+T] bool
            if dev not in self._inv:
                self._inv[dev] = inv_freq(self.cfg.head_dim, self.theta, dev)
            self._dev[dev] = (pos, mask, is_causal)
        return self._dev[dev]

    def attend(self, cl, q, k, v):
        dev = q.device
        if self._in_graph:
            sc = self._scratch[dev]
            return cuda_ops.fullkv_decode_attn(
                q.contiguous(), k.contiguous(), v.contiguous(),
                self.K[cl], self.V[cl], self._inv[dev], sc["meta_i"],
                sc["part_o"], sc["part_ml"], sc["dec_out"],
                self.cfg.n_kv, self.cfg.n_heads // self.cfg.n_kv, self.cfg.head_dim, sc["num_splits"],
            )
        pos, mask, is_causal = self._per_dev(dev)
        L, T = self.len, self.T
        if (self.fast_kernels and self.dtype == torch.float16 and dev.type == "cuda"
                and self.cfg.head_dim <= 128 and cuda_ops.extra_kernels(dev) is not None):
            need_q = self.cfg.n_heads * T * self.cfg.head_dim
            qbuf = self._qbuf.get(dev)
            if qbuf is None or qbuf.numel() < need_q:
                qbuf = torch.empty(max(need_q, self.cfg.n_heads * 512 * self.cfg.head_dim),
                                   dtype=self.dtype, device=dev)
                self._qbuf[dev] = qbuf
            qr = qbuf[:need_q].view(self.cfg.n_heads, T, self.cfg.head_dim)
            cuda_ops.fullkv_rope_write(q, k, v, qr, self.K[cl], self.V[cl], self._inv[dev], L)
            return gqa_attn(qr, self.K[cl][:, :L + T], self.V[cl][:, :L + T], mask, is_causal=is_causal)
        qr = rope(q.transpose(0, 1), pos, self.theta)
        self.K[cl][:, L:L + T] = rope(k.transpose(0, 1), pos, self.theta)
        self.V[cl][:, L:L + T] = v.transpose(0, 1)
        return gqa_attn(qr, self.K[cl][:, :L + T], self.V[cl][:, :L + T], mask, is_causal=is_causal)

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
                 lossless_check: bool = False, cuda_kernels: bool = True, recall_mass_cap: float | None = None,
                 well_mass_cap: float | None = None, recall_boost: float = 0.0,
                 fast_kernels: bool = False, ward_fp16: bool = False, merge_cuda: bool = False,
                 bias_mode: str = "default", coherence_alpha: float = 0.0, freq_merge_power: float = 1.0,
                 frame_update: str = "token", merge_metric: str = "ward"):
        self.cfg, self.theta, self.dtype = cfg, cfg.theta, model.dtype
        self.A, self.G, self.W, self.B, self.S, self.chunk, self.R = anchor_len, G, W, B, S, chunk, R
        self.mass_bias = mass_bias
        # "token": frame positions of wells recomputed every forward (L = seen + T).
        # "absorb": computed once per well-set (L = seen before the first frame forward) and cached until _absorb.
        assert frame_update in ("token", "absorb"), frame_update
        self.frame_update = frame_update
        if merge_metric not in ("ward", "sqrt_ward", "l2", "cosine", "inv_ward", "cosine_inv"):
            raise ValueError(f"unknown merge_metric {merge_metric!r}")
        self.merge_metric = merge_metric
        self.fast_kernels = fast_kernels
        self.ward_fp16 = ward_fp16
        self.merge_cuda = merge_cuda
        self.recall_boost = float(recall_boost)
        if bias_mode not in ("default", "centered", "sublinear", "recall_sublinear"):
            raise ValueError(f"unknown bias_mode {bias_mode!r}")
        if coherence_alpha < 0:
            raise ValueError("coherence_alpha must be >= 0")
        if freq_merge_power < 1.0:
            raise ValueError("freq_merge_power must be >= 1.0")
        self.bias_mode = bias_mode
        self.coherence_alpha = float(coherence_alpha)
        self.freq_merge_power = float(freq_merge_power)
        if recall_mass_cap is not None and not recall_mass_cap >= 1:
            raise ValueError("recall_mass_cap must be at least 1")
        if well_mass_cap is not None and not well_mass_cap >= 1:
            raise ValueError("well_mass_cap must be at least 1")
        self.recall_mass_cap = recall_mass_cap
        self.well_mass_cap = well_mass_cap
        nkv, d = cfg.n_kv, cfg.head_dim
        self.devs = [model.layer_device(cl) for cl in range(cfg.n_cache_layers)]
        z = lambda cl, n, dt: torch.zeros(nkv, n, d, dtype=dt, device=self.devs[cl])  # noqa: E731
        ncl = cfg.n_cache_layers
        self.ak = [z(cl, anchor_len, self.dtype) for cl in range(ncl)]
        self.devs = [k.device for k in self.ak]
        self.layers_by_device = {}
        self.local_idx = {}
        for cl, dev in enumerate(self.devs):
            lst = self.layers_by_device.setdefault(dev, [])
            self.local_idx[cl] = len(lst)
            lst.append(cl)
        self.av = [z(cl, anchor_len, self.dtype) for cl in range(ncl)]
        g0 = min(G + B + chunk, 1024)
        self.wk = [z(cl, g0, torch.float32) for cl in range(ncl)]
        self.wv = [z(cl, g0, torch.float32) for cl in range(ncl)]
        self.wm = [torch.zeros(nkv, g0, dtype=torch.float32, device=self.devs[cl]) for cl in range(ncl)]
        self.wp = [torch.zeros(nkv, g0, dtype=torch.float32, device=self.devs[cl]) for cl in range(ncl)]
        self.wsq = ([torch.zeros(nkv, g0, dtype=torch.float32, device=self.devs[cl]) for cl in range(ncl)]
                    if self.coherence_alpha > 0.0 else None)
        f0 = min(W + B + chunk, 2048)
        self.fk = [z(cl, f0, self.dtype) for cl in range(ncl)]
        self.fv = [z(cl, f0, self.dtype) for cl in range(ncl)]
        self.rk = [None] * ncl
        self.rv = [None] * ncl
        self._wpos = [None] * ncl   # per-layer cached well frame positions (frame_update="absorb")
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
        self.cuda_kernels = cuda_kernels
        self._inv = {}
        self._scratch = {}
        self._in_graph = False
        self._graph_dev = None
        self.merge_rounds = 0
        self._dev = {}

    # reusable per-device GPU scratch -----------------------------------------------------------------------------
    def _use_fused_attn(self, dev: torch.device) -> bool:
        rep = self.cfg.n_heads // self.cfg.n_kv
        return (self.fast_kernels and self.cuda_kernels and self.dtype == torch.float16 and dev.type == "cuda"
                and self.cfg.head_dim <= 128 and rep <= 8 and cuda_ops.extra_kernels(dev) is not None)

    def _effective_mass_cap(self) -> float | None:
        caps = [c for c in (self.well_mass_cap, self.recall_mass_cap if self.r else None) if c is not None]
        return min(caps) if caps else None

    def _get_scratch(self, dev: torch.device) -> dict:
        sc = self._scratch.get(dev)
        if sc is None:
            nkv, nh, d = self.cfg.n_kv, self.cfg.n_heads, self.cfg.head_dim
            rep = nh // nkv
            num_splits = 32
            sc = {
                "num_splits": num_splits,
                "part_o": torch.empty(nkv, num_splits, rep, d, dtype=torch.float32, device=dev),
                "part_ml": torch.empty(nkv, num_splits, rep, 2, dtype=torch.float32, device=dev),
                "dec_out": torch.empty(1, nh * d, dtype=self.dtype, device=dev),
                "meta_i": torch.zeros(1, dtype=torch.int32, device=dev),
                "meta_f": torch.zeros(3, dtype=torch.float32, device=dev),
                "k_buf": None,
                "v_buf": None,
                "q_buf": None,
                "mask_buf": None,
                "fpos_buf": None,
                "wpos_buf": None,
                "wbias_f32_buf": None,
                "merge_bufs": None,
            }
            self._scratch[dev] = sc
        return sc

    def _ensure_prefill_scratch(self, dev: torch.device, T: int, N_pad: int) -> dict:
        sc = self._get_scratch(dev)
        nkv, nh, d = self.cfg.n_kv, self.cfg.n_heads, self.cfg.head_dim
        need_kv = nkv * N_pad * d
        if sc["k_buf"] is None or sc["k_buf"].numel() < need_kv:
            cap_n = max(N_pad, (self.A + self.G + self.R + self.W + self.B + self.chunk + 15) & ~7)
            sc["k_buf"] = torch.empty(nkv * cap_n * d, dtype=self.dtype, device=dev)
            sc["v_buf"] = torch.empty(nkv * cap_n * d, dtype=self.dtype, device=dev)
        need_q = nh * T * d
        if sc["q_buf"] is None or sc["q_buf"].numel() < need_q:
            cap_t = max(T, self.chunk)
            sc["q_buf"] = torch.empty(nh * cap_t * d, dtype=self.dtype, device=dev)
        need_m = nkv * T * N_pad
        if sc["mask_buf"] is None or sc["mask_buf"].numel() < need_m:
            cap_t = max(T, self.chunk)
            cap_n = sc["k_buf"].numel() // (nkv * d)
            sc["mask_buf"] = torch.empty(nkv * cap_t * cap_n, dtype=self.dtype, device=dev)
        return sc

    # CUDA graph decode support -----------------------------------------------------------------------------------
    def can_graph_decode(self, dev: torch.device) -> bool:
        return (len(self.layers_by_device) == 1 and dev in self.layers_by_device
                and self._use_fused_attn(dev) and self.seen >= self.A and self.f < self.W + self.B - 1)

    def setup_graph_buffers(self, dev: torch.device) -> None:
        layers = self.layers_by_device[dev]
        need_f = max(self.W + self.B + 8, self.f + 8)
        for cl in layers:
            self.fk[cl] = _grow(self.fk[cl], need_f, 1)
            self.fv[cl] = _grow(self.fv[cl], need_f, 1)
        sc = self._get_scratch(dev)
        if dev not in self._inv:
            self._inv[dev] = inv_freq(self.cfg.head_dim, self.theta, dev)
        cap_f = int(self.fk[layers[0]].shape[1])
        if sc["fpos_buf"] is None or sc["fpos_buf"].shape[0] < cap_f:
            sc["fpos_buf"] = torch.zeros(cap_f, dtype=torch.float32, device=dev)
        if self.f > 0:
            sc["fpos_buf"][:self.f].copy_(self.fpos.to(dev))
        n = self.n
        if n > 0:
            nkv = self.cfg.n_kv
            sc["wpos_buf"] = torch.empty(len(layers), nkv, n, dtype=torch.float32, device=dev)
            if not self._frame():
                for idx, cl in enumerate(layers):
                    sc["wpos_buf"][idx].copy_(self.wp[cl][:, :n])
            if self.mass_bias:
                sc["wbias_f32_buf"] = self._compute_well_bias(layers).contiguous()
            else:
                sc["wbias_f32_buf"] = None
        else:
            sc["wpos_buf"] = None
            sc["wbias_f32_buf"] = None
        self._graph_dev = dev

    def prepare_graph_step(self, dev: torch.device) -> None:
        """Update static device metadata buffers before replaying the captured T=1 decode graph."""
        sc = self._get_scratch(dev)
        layers = self.layers_by_device[dev]
        nf = self.f + 1
        in_frame = (self.seen + 1 > self.A + self.S)
        if in_frame:
            top = float(self.A + self.S)
            fpos = top - (nf - 1 - torch.arange(nf, dtype=torch.float32, device=dev))
            sc["fpos_buf"][:nf].copy_(fpos)
            rec_start = float(top - (nf - 1) - self.r)
            q_pos = top
            if self.n > 0:
                if self.frame_update == "absorb":
                    p = torch.cat([self._wells_pos(cl) for cl in layers])
                else:
                    p = torch.cat([self.wp[cl][:, :self.n] for cl in layers])
                    near = self.A + self.S - (self.W + self.B + self.chunk) - self.R - 1
                    p = frame_positions(p, float(self.seen + 1), float(self.A), float(near), float(self.W + self.B))
                sc["wpos_buf"].copy_(p.view(len(layers), self.cfg.n_kv, self.n))
        else:
            sc["fpos_buf"][self.f] = float(self.seen)
            rec_start = float((self.fpos[0].item() if self.f else self.seen) - self.r)
            q_pos = float(self.seen)
        sc["meta_i"][0] = nf
        sc["meta_f"][0] = q_pos
        sc["meta_f"][1] = rec_start
        sc["meta_f"][2] = self.recall_boost
        self.T = 1
        self.na = 0

    def commit_graph_step(self, tok_id: int) -> bool:
        """Commit a single graphed decode step. Returns True if an absorb ran (graph needs recapture)."""
        self.fpos = torch.cat([self.fpos, torch.tensor([float(self.seen)], dtype=torch.float32)])
        self.fids = torch.cat([self.fids, torch.tensor([tok_id], dtype=torch.long)])
        self.f += 1
        self.seen += 1
        bridge = self.f - self.W
        if bridge >= self.B:
            self._absorb(bridge)
            return True
        return False

    # recalled pool (orbital recall) ------------------------------------------------------------------------------
    def set_recalled(self, ks, vs) -> None:
        """ks/vs: per cache layer tensors [nkv, r, d] pre-RoPE (same r for all layers)."""
        self.rk = [k.to(self.devs[cl], self.dtype).contiguous() for cl, k in enumerate(ks)]
        self.rv = [v.to(self.devs[cl], self.dtype).contiguous() for cl, v in enumerate(vs)]
        self.r = int(ks[0].shape[1])

    def clear_recalled(self) -> None:
        self.rk = [None] * len(self.rk)
        self.rv = [None] * len(self.rv)
        self.r = 0

    def _compute_well_bias(self, layers) -> torch.Tensor:
        """Compute per-(layer, kv_head, well) attention logit bias in fp32 without mutating stored masses."""
        n = self.n
        masses = torch.stack([self.wm[cl][:, :n] for cl in layers]).clamp_min(1.0)
        if self.coherence_alpha > 0.0 and self.wsq is not None:
            wsq = torch.stack([self.wsq[cl][:, :n] for cl in layers])
            mu_sq = torch.stack([self.wk[cl][:, :n].square().sum(-1) for cl in layers])
            disp = ((wsq - mu_sq).clamp_min_(0.0) / (wsq + 1e-6)).clamp_(0.0, 1.0)
            coherence = (1.0 - disp).clamp_min_(1e-4).pow_(self.coherence_alpha)
            masses = (masses * coherence).clamp_min_(1.0)
        cap = self._effective_mass_cap()
        if cap is not None:
            masses = masses.clamp_max(cap)
        if self.bias_mode == "centered":
            mean_m = masses.mean(dim=-1, keepdim=True).clamp_min(1.0)
            return self.mass_bias * (masses.log() - mean_m.log())
        if self.bias_mode == "sublinear" or (self.bias_mode == "recall_sublinear" and self.r > 0):
            return self.mass_bias * torch.log1p(masses.log())
        return self.mass_bias * masses.log()

    # per forward ---------------------------------------------------------------------------------------------------
    def begin(self, ids):
        self.T = int(ids.shape[0])
        self.ids = ids.detach().to("cpu")
        self.na = int(max(0, min(self.T, self.A - self.seen)))   # leading new tokens that go to the anchor
        self._dev = {}

    def _frame(self) -> bool:
        return self.seen + self.T > self.A + self.S

    def _wells_pos(self, cl) -> torch.Tensor:
        p = self.wp[cl][:, :self.n]
        if not self._frame():
            return p
        if self.frame_update == "absorb" and self._wpos[cl] is not None:
            return self._wpos[cl]
        g_far = float(self.A)
        g_near = float(self.A + self.S - (self.W + self.B + self.chunk) - self.R - 1)
        if self.frame_update == "absorb":
            out = frame_positions(p, float(self.seen), g_far, g_near, float(self.W + self.B))
            self._wpos[cl] = out
            return out
        return frame_positions(p, float(self.seen + self.T), g_far, g_near, float(self.W + self.B))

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
            rec_start = float((fifo_pos[0] if nf else top + 1) - self.r)
        else:
            fifo_pos = fifo_true.clone()
            rec_start = float((fifo_true[0] if nf else float(L0 + T)) - self.r)
        rec_pos = rec_start + torch.arange(self.r, dtype=torch.float32)
        q_pos = torch.cat([anc_true[self.a:], fifo_pos[self.f:]])  # positions of the T new tokens, in order
        n = self.n
        N = a_tot + n + self.r + nf
        fused = self._use_fused_attn(dev)
        out = {
            "q_pos": q_pos.to(dev),
            "fifo_pos": fifo_pos.to(dev),
            "rec_start": rec_start,
            "a_tot": a_tot,
            "nf": nf,
            "N": N,
            "fused": fused,
        }
        if not fused:
            causal = None
            if T > 1:
                causal = torch.zeros(1, T, N, dtype=self.dtype, device=dev)
                future = torch.full((T, T), _neg(self.dtype), device=dev, dtype=self.dtype).triu_(1)
                if na:
                    causal[:, :, self.a:a_tot] = future[:, :na]
                if tf:
                    causal[:, :, -tf:] = future[:, na:]
            pos = torch.cat((anc_true, torch.zeros(n, dtype=torch.float32), rec_pos, fifo_pos)).to(dev)
            out["pos"] = pos
            out["causal"] = causal
        if n:
            # Batch the per-head sorting, prefix max and mass bias across this device's layers.
            layers = self.layers_by_device[dev]
            if self._frame() and self.frame_update == "absorb":
                # Cached per well-set: frame positions do not change between absorb events.
                p = torch.cat([self._wells_pos(i) for i in layers])
            else:
                p = torch.cat([self.wp[i][:, :n] for i in layers])
                if self._frame():
                    near = self.A + self.S - (self.W + self.B + self.chunk) - self.R - 1
                    p = frame_positions(p, float(L0 + T), float(self.A), float(near), float(self.W + self.B))
            out["wells"] = dict(zip(layers, p.split(self.cfg.n_kv)))
            if self.mass_bias:
                bias_f32 = self._compute_well_bias(layers)
                out["bias_f32"] = dict(zip(layers, bias_f32.unbind()))
                out["bias"] = dict(zip(layers, bias_f32.to(self.dtype).unbind()))
        if dev not in self._inv:
            self._inv[dev] = inv_freq(self.cfg.head_dim, self.theta, dev)
        if fused and T == 1:
            sc = self._get_scratch(dev)
            sc["meta_i"][0] = nf
            sc["meta_f"][0] = float(q_pos[0].item())
            sc["meta_f"][1] = rec_start
            sc["meta_f"][2] = self.recall_boost
        self._dev[dev] = out
        return out

    def attend(self, cl, q, k, v):
        dev = q.device
        # Path A: CUDA Graph T=1 decode (100% static pointers, zero host sync)
        if self._in_graph:
            sc = self._scratch[dev]
            idx = self.local_idx[cl]
            cuda_ops.write_fifo_kv(k.contiguous(), v.contiguous(), self.fk[cl], self.fv[cl], sc["meta_i"])
            wpos = sc["wpos_buf"][idx] if self.n else None
            wbias = sc["wbias_f32_buf"][idx] if (self.n and sc["wbias_f32_buf"] is not None) else None
            return cuda_ops.sgf_decode_attn(
                q.contiguous(),
                self.ak[cl], self.av[cl], self.a,
                self.wk[cl], self.wv[cl], wpos, wbias, self.n,
                self.rk[cl], self.rv[cl], self.r,
                self.fk[cl], self.fv[cl], sc["fpos_buf"],
                self._inv[dev], sc["meta_i"], sc["meta_f"],
                sc["part_o"], sc["part_ml"], sc["dec_out"],
                self.cfg.n_kv, self.cfg.n_heads // self.cfg.n_kv, self.cfg.head_dim, sc["num_splits"],
            )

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
        a_tot, nf, n, r, N = P["a_tot"], P["nf"], self.n, self.r, P["N"]

        # Path B: Fused T=1 eager decode (no cat, no fp32->fp16 well cast, no mask, no rotate buffer)
        if P["fused"] and T == 1:
            sc = self._get_scratch(dev)
            num_splits = min(sc["num_splits"], max(1, (N + 31) // 32))
            wpos = P["wells"][cl] if n else None
            wbias = P["bias_f32"][cl] if (n and self.mass_bias) else None
            return cuda_ops.sgf_decode_attn(
                q.contiguous(),
                self.ak[cl], self.av[cl], a_tot,
                self.wk[cl], self.wv[cl], wpos, wbias, n,
                self.rk[cl], self.rv[cl], r,
                self.fk[cl], self.fv[cl], P["fifo_pos"],
                self._inv[dev], sc["meta_i"], sc["meta_f"],
                sc["part_o"], sc["part_ml"], sc["dec_out"],
                nkv, self.cfg.n_heads // nkv, self.cfg.head_dim, num_splits,
            )

        # Path C: Fused T>1 prefill into 8-aligned reusable scratch (enables CUTLASS mem_efficient SDPA on T4!)
        if P["fused"] and T > 1:
            N_pad = (N + 7) & ~7
            d = self.cfg.head_dim
            sc = self._ensure_prefill_scratch(dev, T, N_pad)
            k_out = sc["k_buf"][:nkv * N_pad * d].view(nkv, N_pad, d)
            v_out = sc["v_buf"][:nkv * N_pad * d].view(nkv, N_pad, d)
            q_out = sc["q_buf"][:self.cfg.n_heads * T * d].view(self.cfg.n_heads, T, d)
            wpos = P["wells"][cl] if n else None
            cuda_ops.pack_rope_kv(
                self.ak[cl], self.av[cl], a_tot,
                self.wk[cl], self.wv[cl], wpos, n,
                self.rk[cl], self.rv[cl], r, P["rec_start"],
                self.fk[cl], self.fv[cl], P["fifo_pos"], nf,
                self._inv[dev], k_out, v_out, N, N_pad,
            )
            cuda_ops.rotate_q(q, P["q_pos"], self._inv[dev], q_out)
            mask = sc["mask_buf"][:nkv * T * N_pad].view(nkv, T, N_pad)
            wbias_h = P["bias"][cl] if (n and self.mass_bias) else None
            cuda_ops.fill_sgf_mask(wbias_h, mask, nkv, T, N, N_pad, self.a, a_tot, n, r, tf, self.recall_boost)
            return gqa_attn(q_out, k_out, v_out, mask)

        # Portable PyTorch fallback (CPU / FP32 / --no-cuda-kernels / default path)
        parts_k = [self.ak[cl][:, :a_tot]]
        parts_v = [self.av[cl][:, :a_tot]]
        if n:
            parts_k.append(self.wk[cl][:, :n].to(self.dtype))
            parts_v.append(self.wv[cl][:, :n].to(self.dtype))
        if r:
            parts_k.append(self.rk[cl])
            parts_v.append(self.rv[cl])
        parts_k.append(self.fk[cl][:, :nf])
        parts_v.append(self.fv[cl][:, :nf])
        V = torch.cat(parts_v, dim=1)
        d = V.shape[2]
        pos = P["pos"].expand(nkv, -1)
        if n:
            pos = pos.clone()
            pos[:, a_tot:a_tot + n] = P["wells"][cl]
        if self.cuda_kernels and self.dtype == torch.float16 and cuda_ops.kernels(dev):
            rep = self.cfg.n_heads // nkv
            parts_k.append(q.transpose(0, 1).reshape(nkv, rep * T, d))
            positions = torch.cat([pos, P["q_pos"].repeat(rep).expand(nkv, -1)], dim=1)
            rot = cuda_ops.rotate(torch.cat(parts_k, dim=1), positions, self._inv[dev])
            K, qr = rot[:, :N], rot[:, N:].reshape(-1, T, d)
        else:
            K = rope(torch.cat(parts_k, dim=1), pos, self.theta)
            qr = rope(q.transpose(0, 1), P["q_pos"], self.theta)

        mask = P["causal"]
        need_well_bias = bool(n and self.mass_bias)
        need_rec_bias = bool(r and self.recall_boost != 0.0)
        if need_well_bias or need_rec_bias:
            mask = (torch.zeros(nkv, 1, N, device=dev, dtype=self.dtype) if mask is None
                    else mask.expand(nkv, -1, -1).clone())
            if need_well_bias:
                mask[:, :, a_tot:a_tot + n] = P["bias"][cl][:, None]
            if need_rec_bias:
                mask[:, :, a_tot + n:a_tot + n + r] = self.recall_boost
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
        uploads = {d: (keep_idx.to(d), pos_new.to(d)) for d in set(self.devs)}
        for cl, dev in enumerate(self.devs):
            ki, positions = uploads[dev]
            if k_new:
                need = self.n + k_new
                self.wk[cl] = _grow(self.wk[cl], need, 1)
                self.wv[cl] = _grow(self.wv[cl], need, 1)
                self.wm[cl] = _grow(self.wm[cl], need, 1)
                self.wp[cl] = _grow(self.wp[cl], need, 1)
                self.wk[cl][:, self.n:need] = self.fk[cl][:, :m][:, ki].float()
                self.wv[cl][:, self.n:need] = self.fv[cl][:, :m][:, ki].float()
                self.wm[cl][:, self.n:need] = 1.0
                self.wp[cl][:, self.n:need] = positions[None, :]
                if self.wsq is not None:
                    self.wsq[cl] = _grow(self.wsq[cl], need, 1)
                    self.wsq[cl][:, self.n:need] = self.wk[cl][:, self.n:need].square().sum(-1)
            rest = self.f - m
            self.fk[cl][:, :rest] = self.fk[cl][:, m:self.f].clone()
            self.fv[cl][:, :rest] = self.fv[cl][:, m:self.f].clone()
        self.fpos = self.fpos[m:].clone()
        self.fids = self.fids[m:].clone()
        self.f -= m
        self.n += k_new
        if self.n > self.G:
            m = self.n - self.G
            for dev, layers in self.layers_by_device.items():
                if (m <= self.G and self.cuda_kernels and self.cfg.n_kv * self.n ** 2 < 2**31
                        and cuda_ops.kernels(dev) and self._merge_once(layers, m)):
                    continue
                for cl in layers:
                    self._merge_layer(cl, m)
            self.n = self.G
        if self.frame_update == "absorb":
            self._wpos = [None] * len(self._wpos)

    @staticmethod
    def _parents(cmin, nn, count, alive=None):
        """Pick merge sources and follow selected edges to a surviving root per group."""
        H, n = nn.shape
        dev, inf = nn.device, float("inf")
        ar = torch.arange(n, device=dev)
        jumps = max(1, (n - 1).bit_length())
        mutual = nn.gather(1, nn) == ar[None, :]
        cand = torch.isfinite(cmin) & ~(mutual & (ar[None, :] > nn))
        if alive is not None:
            cand &= alive
        srt, order = torch.where(cand, cmin, inf).sort(dim=1)
        ok = (ar[None, :] < count) & torch.isfinite(srt)
        src = torch.zeros(H, n, dtype=torch.bool, device=dev)
        src.scatter_(1, order, ok)
        parent = torch.where(src, nn, ar[None, :].expand(H, n))
        for _ in range(jumps):
            parent = parent.gather(1, parent)
        stuck = src & src.gather(1, parent)                     # only on exact cost ties (cycle of sources)
        src &= ~stuck                                          # those wait; wells pointing into them stop there
        return src, parent, order

    def _merge_inputs(self, K: torch.Tensor, M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform (K, M) for merge-partner selection without altering true stored centroids/masses."""
        if self.merge_metric == "ward":
            return K, M
        if self.merge_metric == "sqrt_ward":
            return K, M.clamp_min(1.0).sqrt()
        if self.merge_metric == "l2":
            return K, torch.ones_like(M)
        if self.merge_metric == "cosine":
            return K / K.norm(dim=-1, keepdim=True).clamp_min(1e-6), torch.ones_like(M)
        if self.merge_metric == "inv_ward":
            return K, 1000.0 / M.clamp_min(1.0)
        if self.merge_metric == "cosine_inv":
            return K / K.norm(dim=-1, keepdim=True).clamp_min(1e-6), 1000.0 / M.clamp_min(1.0)
        raise ValueError(f"unknown merge_metric {self.merge_metric!r}")

    @torch.no_grad()
    def _merge_once(self, layers, m):
        """Batch source selection across layers. Bound scratch for GEMM and centroid updates separately."""
        n, keep, h = self.n, self.n - m, self.cfg.n_kv
        # Keep just the row minima across layers. The quadratic dot buffer dies after each call.
        minima = [cuda_ops.ward_min(*self._merge_inputs(self.wk[i][:, :n], self.wm[i][:, :n]),
                                    fp16_tc=self.ward_fp16, freq_power=self.freq_merge_power) for i in layers]
        costs, neighbours = (torch.cat(parts) for parts in zip(*minima))
        src, parent, order = self._parents(costs, neighbours, m)
        # One synchronization per device instead of multiple per layer. Don't commit any
        # changes on a cycle or an incomplete round. The general loop handles those cases.
        if not bool((src.sum(1) == m).all()):
            return False
        sources = order[:, :m]
        targets = parent.gather(1, sources)
        survivors = (~src).to(torch.int8).argsort(dim=1, descending=True, stable=True)[:, :keep]
        dev = src.device
        if self.merge_cuda and self.wsq is None and dev.type == "cuda" and cuda_ops.extra_kernels(dev) is not None:
            sc = self._get_scratch(dev)
            d = self.cfg.head_dim
            mb = sc["merge_bufs"]
            if mb is None or mb[0].numel() < h * n * d or mb[4].shape[1] != keep:
                cap_n = max(n, self.G + self.B + self.chunk)
                mb = (
                    torch.empty(h * cap_n * d, dtype=torch.float32, device=dev),
                    torch.empty(h * cap_n * d, dtype=torch.float32, device=dev),
                    torch.empty(h * cap_n, dtype=torch.float32, device=dev),
                    torch.empty(h * cap_n, dtype=torch.float32, device=dev),
                    torch.empty(h, keep, d, dtype=torch.float32, device=dev),
                    torch.empty(h, keep, d, dtype=torch.float32, device=dev),
                    torch.empty(h, keep, dtype=torch.float32, device=dev),
                    torch.empty(h, keep, dtype=torch.float32, device=dev),
                )
                sc["merge_bufs"] = mb
            dk, dv, dp, dm, wk_o, wv_o, wp_o, wm_o = mb
            dk_s = dk[:h * n * d].view(h, n, d)
            dv_s = dv[:h * n * d].view(h, n, d)
            dp_s = dp[:h * n].view(h, n)
            dm_s = dm[:h * n].view(h, n)
            for idx_l, cl in enumerate(layers):
                rows = slice(idx_l * h, (idx_l + 1) * h)
                cuda_ops.merge_apply_layer(
                    self.wk[cl], self.wv[cl], self.wp[cl], self.wm[cl],
                    sources[rows], targets[rows], survivors[rows],
                    dk_s, dv_s, dp_s, dm_s, wk_o, wv_o, wp_o, wm_o, n,
                )
            self.merge_rounds += len(layers)
            return True
        # Several layers per launch, bounded independently of model depth.
        for start in range(0, len(layers), 4):
            group = layers[start:start + 4]
            rows = slice(start * h, (start + len(group)) * h)
            offsets = torch.arange(len(group) * h, device=src.device)[:, None] * n
            ii = (offsets + sources[rows]).flatten()
            jj = (offsets + targets[rows]).flatten()
            live = (offsets + survivors[rows]).flatten()

            def gather(buffers):
                return torch.cat([buffers[i][:, :n] for i in group]).view(len(group) * h * n, -1)

            def commit(buffers, values):
                result = values.index_select(0, live).view(len(group), h, keep, *buffers[group[0]].shape[2:])
                for i, part in zip(group, result.unbind()):
                    buffers[i][:, :keep].copy_(part)

            mass = gather(self.wm)
            weights = mass.index_select(0, ii)
            updated = mass.index_add(0, jj, weights)
            fields = (self.wk, self.wv, self.wp) if self.wsq is None else (self.wk, self.wv, self.wp, self.wsq)
            for buffers in fields:
                field = gather(buffers)
                acc = field * mass
                acc.index_add_(0, jj, field.index_select(0, ii) * weights)
                commit(buffers, acc.div_(updated))
            commit(self.wm, updated)
        self.merge_rounds += len(layers)
        return True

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
        Sq = self.wsq[cl][:, :n].clone() if self.wsq is not None else None
        H, _, d = K.shape
        dev = K.device
        alive = torch.ones(H, n, dtype=torch.bool, device=dev)
        rem = torch.full((H,), m, dtype=torch.long, device=dev)
        inf = float("inf")
        rounds = 0
        freq_exp = self.freq_merge_power - 1.0
        while int(rem.max()) > 0:
            rounds += 1
            Km, Mm = self._merge_inputs(K, M)
            sq = (Km * Km).sum(-1)
            C = (sq[:, :, None] + sq[:, None, :] - 2.0 * (Km @ Km.transpose(1, 2))).clamp_min_(0.0)
            C.mul_((Mm[:, :, None] * Mm[:, None, :]) / (Mm[:, :, None] + Mm[:, None, :]).clamp_min(1e-9))
            if freq_exp != 0.0:
                C.mul_(torch.maximum(M[:, :, None], M[:, None, :]).pow(freq_exp))
            dead = ~alive
            C.masked_fill_(dead[:, :, None] | dead[:, None, :], inf)
            C.diagonal(dim1=1, dim2=2).fill_(inf)
            cmin, nn = C.min(dim=-1)
            del C
            src, parent, _ = self._parents(cmin, nn, rem[:, None], alive)
            if not bool(src.any()):
                raise RuntimeError("SGF merge made no progress")
            hi, ii = src.nonzero(as_tuple=True)
            flat_t = hi * n + parent[hi, ii]
            flat_s = hi * n + ii
            Mf = M.view(-1)
            ms = Mf[flat_s]
            Mnew = Mf.clone().index_add_(0, flat_t, ms)
            vecs = [K.view(H * n, d), Vv.view(H * n, d), Pp.view(H * n, 1)]
            if Sq is not None:
                vecs.append(Sq.view(H * n, 1))
            for f in vecs:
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
        if Sq is not None:
            self.wsq[cl][:, :keep] = Sq.gather(1, idx)

    def stats(self):
        cfg = self.cfg
        per_slot = cfg.n_cache_layers * cfg.n_kv * cfg.head_dim * 2 * 2          # fp16-equivalent bytes per slot
        cap_slots = self.A + self.G + self.R + self.W + self.B
        alloc = 0
        lists = (self.ak, self.av, self.wk, self.wv, self.wm, self.wp, self.fk, self.fv)
        if self.wsq is not None:
            lists = lists + (self.wsq,)
        for lst in lists:
            alloc += sum(t.numel() * t.element_size() for t in lst)
        mass = torch.stack([self.wm[cl][:, :self.n].sum(-1).cpu() for cl in range(len(self.wm))]) \
            if self.n else torch.zeros(len(self.wm), cfg.n_kv)
        return {"tokens_seen": self.seen, "slots": self.a + self.n + self.r + self.f,
                "resident_bytes": cap_slots * per_slot, "allocated_bytes": alloc,
                "wells": self.n, "well_mass": mass, "window": min(self.f, self.W),
                "bridge": max(self.f - self.W, 0), "anchor": self.a, "recalled": self.r,
                "merge_rounds": self.merge_rounds, "frame": self._frame()}
