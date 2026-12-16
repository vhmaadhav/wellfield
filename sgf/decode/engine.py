"""FastNB: batch 1..8 decode engine for NBModel on top of an SGFDecode state (frame_update="absorb").

What is different from NBModel.forward + SGFDecode.attend (same maths):
  - projections fused per layer: qkv rows [8192, 3072], gate_up rows [21504, 3072]; o, down, lm_head used as stored
    (fp16) or quantised to int8 (quant="int8", fp32 scale per 128 inputs; see sgf/decode/kernels.py).
    NBModel is read, never modified: fp16 aliases its o/down/lm_head/embed, fused qkv and gate_up are copies.
    free_source=True (D4): once FastNB holds its own weights, NBModel's per-layer tensors and lm_head are dropped
    (model.layers[i] emptied, model.lm_head = None, model.freed = True; model.forward then fails). The embedding table
    stays (FastNB.embed, also used by the drafter). Only the fp16 aliases survive: o/down are kept by FastNB, so the
    saving is the fused copies' sources (q/k/v, gate/up) plus lm_head for int8.
  - attention is fixed-shape: all static slots (A+G) and all dynamic slots (r + Wcap) are read every step, dead and
    future slots are removed by bias / mask. Per-step varying values (fifo length f0, the query positions of both
    groups, the ids) live in one small long tensor per T (ctl) that the host fills before each step with one copy.
    The visibility mask and the write slots are computed on device from f0. Keys and values stay fp16; scores use
    fp16 matmuls with fp32 softmax. RoPE for new keys and both query sets comes from a cos/sin table indexed on
    device (on-the-fly cos/sin when the table would be too long).
  - CUDA graphs: capture_graph(dec, T) records the whole forward for one T (static ctl, static logits / captured
    residuals). Absorbs, mode switches and static rebuilds stay on the host (SGFDecode.begin / end); the graph is
    recaptured only if SGFDecode reallocated one of its buffers.

Interface: step(dec, ids, capture=(), graph=False, plain=False) -> logits [T, vocab] fp32, or (logits, [residual per
capture id]) when capture is given. plain=True runs the same maths through SGFDecode.attend (tests and reference).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from sgf.caches import _cos_sin, inv_freq
from sgf.decode import kernels
from sgf.nb_model import NBModel, rmsnorm


def _rot(x: torch.Tensor, cs) -> torch.Tensor:
    """x [T, H, d] fp32; cs = (cos, sin) each [T, d]: rotate-half RoPE per token."""
    cos, sin = cs[0][:, None, :], cs[1][:, None, :]
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin


def _cat_i8(mats):
    qs, ss = zip(*(kernels.quant_i8(m) for m in mats))
    return torch.cat(qs, 0), torch.cat(ss, 0)


def _to_fp8(w):
    if isinstance(w, tuple) and w[0].dtype == kernels.FP8_DTYPE:
        return w
    return kernels.quant_fp8(w)


def _cat_fp8(mats):
    qs, ss = zip(*(_to_fp8(m) for m in mats))
    return torch.cat(qs, 0), torch.cat(ss, 0)


class _Graph:
    __slots__ = ("graph", "logits", "caps", "dec", "ptrs", "tab_key")


class FastNB:
    def __init__(self, model: NBModel, quant: str = "fp16", t_max: int = 8, table_max: int = 1 << 17,
                 free_source: bool = False):
        if quant not in ("fp16", "int8", "fp8"):
            raise ValueError(f"quant must be fp16, int8, or fp8, not {quant!r}")
        if getattr(model, "quant", "fp16") == "fp8" and quant != "fp8":
            raise ValueError(f"cannot build {quant!r} FastNB from an fp8 NBModel")
        if len(model.devices) != 1:
            raise NotImplementedError("FastNB runs on one device; build it from an NBModel on a single device")
        self.cfg = cfg = model.cfg
        self.dtype = model.dtype
        self.dev = model.devices[0]
        self.quant = quant
        self.t_max = t_max
        self.table_max = table_max
        self.captured: dict = {}
        if self.dev.type == "cuda":
            kernels.build()
        self.nq = cfg.n_heads * cfg.head_dim
        self.nkv_d = cfg.n_kv * cfg.head_dim
        self.layers = []
        for i in range(cfg.n_layers):
            L = model.layers[i]
            if quant == "fp16":
                w = {"qkv": torch.cat([L["q"], L["k"], L["v"]], 0), "o": L["o"],
                     "gu": torch.cat([L["gate"], L["up"]], 0), "down": L["down"]}
            elif quant == "int8":
                w = {"qkv": _cat_i8([L["q"], L["k"], L["v"]]), "o": kernels.quant_i8(L["o"]),
                     "gu": _cat_i8([L["gate"], L["up"]]), "down": kernels.quant_i8(L["down"])}
            else:
                w = {"qkv": _cat_fp8([L["q"], L["k"], L["v"]]), "o": _to_fp8(L["o"]),
                     "gu": _cat_fp8([L["gate"], L["up"]]), "down": _to_fp8(L["down"])}
            w["in"], w["post"] = L["in"], L["post"]
            self.layers.append(w)
            if free_source:                      # per layer, so the peak stays near one copy of the weights
                L.clear()
        self.norm = model.norm[self.dev]
        self.embed = model.embed
        if quant == "fp16":
            self.lm_head = model.lm_head
        elif quant == "int8":
            self.lm_head = kernels.quant_i8(model.lm_head)
        else:
            self.lm_head = _to_fp8(model.lm_head)
        self._inv = inv_freq(cfg.head_dim, cfg.theta, self.dev)
        self._tab = None
        self._tab_key = None
        self._ctl = {}
        self._ar = {}
        self._idx = {}
        self._graphs = {}
        if free_source:
            model.lm_head = None     # layers were emptied one by one above; FastNB keeps its own lm_head
            model.freed = True

    def lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Target lm_head on hidden rows h [T, hidden] (T <= 8 on the gemv path): fp32 logits [T, vocab]."""
        return self._lin(h.to(self.dtype), self.lm_head).float()

    # host-side preparation -----------------------------------------------------------------------------------------
    def _tables(self, dec) -> None:
        """Cos/sin table covering every position the step can rotate to (static frame positions and fifo slots)."""
        need = max(dec.A + dec.S, dec.W + dec.B + self.t_max) + self.t_max + 2
        if need > self.table_max:
            if self._tab is not None or self._tab_key is not None:
                self._tab, self._tab_key = None, None
                self._graphs.clear()
            return
        if self._tab_key != need:
            self._tab = _cos_sin(torch.arange(need), self.cfg.head_dim, self.cfg.theta, self.dev)
            self._tab_key = need
            self._graphs.clear()

    def _ctl_buf(self, T: int) -> torch.Tensor:
        if T not in self._ctl:
            self._ctl[T] = torch.zeros(1 + 2 * T, dtype=torch.long, device=self.dev)
            self._ar[T] = torch.arange(T, device=self.dev)
        return self._ctl[T]

    def _cs(self, pos: torch.Tensor):
        if self._tab is not None:
            return self._tab[0].index_select(0, pos), self._tab[1].index_select(0, pos)
        f = pos.float()[:, None] * self._inv[None]
        emb = torch.cat((f, f), dim=-1)
        return emb.cos(), emb.sin()

    def _arN(self, N: int) -> torch.Tensor:
        if N not in self._idx:
            self._idx[N] = torch.arange(N, device=self.dev)
        return self._idx[N]

    @staticmethod
    def _ptrs(dec) -> tuple:
        return tuple(t.data_ptr() for name in ("Ks", "Vs", "bs", "Kd", "Vd", "Fk") for t in getattr(dec, name))

    def _lin(self, x, w):
        if isinstance(w, tuple):
            if w[0].dtype == kernels.FP8_DTYPE:
                return kernels.gemv_fp8(x, w[0], w[1])
            return kernels.gemv_i8(x, w[0], w[1])
        return kernels.gemv_f16(x, w)

    def layer_device(self, cache_layer: int) -> torch.device:
        return self.dev

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, cache, logits: str = "last", capture=None) -> torch.Tensor:
        """Full-prompt / chunk prefill forward compatible with SGFField and orbital.Capture."""
        cfg, dt, nl = self.cfg, self.dtype, self.cfg.n_layers
        inter = cfg.inter
        nq, nkvd = self.nq, self.nkv_d
        ids = ids.reshape(-1).to(self.dev)
        T = int(ids.shape[0])
        cache.begin(ids)
        h = self.embed[ids].float()
        for loop in range(cfg.n_loops):
            for i in range(nl):
                cl = loop * nl + i
                L = self.layers[i]
                x = rmsnorm(h, L["in"], cfg.eps).to(dt)
                qkv = self._lin(x, L["qkv"])
                q = qkv[:, :nq].view(T, cfg.n_heads, cfg.head_dim)
                k = qkv[:, nq:nq + nkvd].view(T, cfg.n_kv, cfg.head_dim)
                v = qkv[:, nq + nkvd:].view(T, cfg.n_kv, cfg.head_dim)
                a = cache.attend(cl, q, k, v)
                h = h + self._lin(a, L["o"]).float()
                x = rmsnorm(h, L["post"], cfg.eps).to(dt)
                gu = self._lin(x, L["gu"])
                m = F.silu(gu[:, :inter]) * gu[:, inter:]
                h = h + self._lin(m, L["down"]).float()
                if capture is not None and cl in capture:
                    self.captured[cl] = h
            h = rmsnorm(h, self.norm, cfg.eps)
        cache.end()
        hl = h[-1:] if logits == "last" else h
        return self._lin(hl.to(dt), self.lm_head).float()

    # device-buffer forward (the path graphs record) ----------------------------------------------------------------
    def _attn_dev(self, dec, cl, q, k, v, cs_new, cs_st, pos_new, widx, bias_rows):
        cfg, dt = self.cfg, self.dtype
        T = q.shape[0]
        nkv, nh, d = cfg.n_kv, cfg.n_heads, cfg.head_dim
        rep = nh // nkv
        k = k.reshape(T, nkv, d)
        v = v.reshape(T, nkv, d)
        # write the new keys (pre-RoPE into the fifo copy, rotated into the dynamic group) and values
        dec.Fk[cl].index_copy_(1, pos_new, k.transpose(0, 1))
        dec.Kd[cl].index_copy_(1, widx, _rot(k.float(), cs_new).to(dt).transpose(0, 1))
        dec.Vd[cl].index_copy_(1, widx, v.transpose(0, 1))
        scale = 1.0 / math.sqrt(d)

        def grp(qr):  # [T, nh, d] fp32 rotated -> [nkv, rep*T, d] fp16, rows ordered (head-in-group, t)
            return (qr * scale).to(dt).reshape(T, nkv, rep, d).permute(1, 2, 0, 3).reshape(nkv, rep * T, d)

        qf = q.reshape(T, nh, d).float()
        qd = grp(_rot(qf, cs_new))
        qs = grp(_rot(qf, cs_st))
        s_st = torch.matmul(qs, dec.Ks[cl].transpose(1, 2)).float() + dec.bs[cl][:, None, :]
        s_dy = torch.matmul(qd, dec.Kd[cl].transpose(1, 2)).float() + bias_rows[None]
        p = torch.softmax(torch.cat((s_st, s_dy), dim=-1), dim=-1).to(dt)
        Ns = s_st.shape[-1]
        o = (torch.matmul(p[..., :Ns], dec.Vs[cl]).float()
             + torch.matmul(p[..., Ns:], dec.Vd[cl]).float())
        return o.to(dt).reshape(nkv, rep, T, d).permute(2, 0, 1, 3).reshape(T, nh * d)

    def _body(self, ids, T, attn, capture):
        cfg, dt, nl = self.cfg, self.dtype, self.cfg.n_layers
        inter = cfg.inter
        h = self.embed[ids].float()
        caps = {}
        for loop in range(cfg.n_loops):
            for i in range(nl):
                cl = loop * nl + i
                L = self.layers[i]
                x = rmsnorm(h, L["in"], cfg.eps).to(dt)
                a = attn(cl, self._lin(x, L["qkv"]))
                h = h + self._lin(a, L["o"]).float()
                x = rmsnorm(h, L["post"], cfg.eps).to(dt)
                gu = self._lin(x, L["gu"])
                m = F.silu(gu[:, :inter]) * gu[:, inter:]
                h = h + self._lin(m, L["down"]).float()
                if cl in capture:
                    caps[cl] = h
            h = rmsnorm(h, self.norm, cfg.eps)  # official code: final norm after every loop
        logits = self._lin(h.to(dt), self.lm_head).float()
        return logits, [caps[c] for c in capture]

    def _forward_dev(self, dec, T, ctl, capture):
        pos_new = ctl[0] + self._ar[T]                 # fifo positions of the new tokens (f0 + j)
        pos_st = ctl[1 + T:1 + 2 * T]                  # static-group query positions (identity or frame)
        cs_new, cs_st = self._cs(pos_new), self._cs(pos_st)
        N = dec.Kd[0].shape[1]                         # r + Wcap, fixed
        vis = (self._arN(N)[None, :] - dec.r) <= pos_new[:, None]   # recalled always, fifo slot i iff i <= f0 + j
        bias = torch.zeros(T, N, device=self.dev).masked_fill(~vis, float("-inf"))
        rep = self.cfg.n_heads // self.cfg.n_kv
        bias_rows = bias[None].expand(rep, T, N).reshape(rep * T, N)
        widx = pos_new + dec.r
        nq, nkvd = self.nq, self.nkv_d

        def attn(cl, y):
            return self._attn_dev(dec, cl, y[:, :nq], y[:, nq:nq + nkvd], y[:, nq + nkvd:], cs_new, cs_st,
                                  pos_new, widx, bias_rows)

        return self._body(ctl[1:1 + T], T, attn, capture)

    def _forward_plain(self, dec, ids_list, capture):
        T = len(ids_list)
        cfg = self.cfg
        ids = torch.tensor(ids_list, dtype=torch.long, device=self.dev)
        nq, nkvd = self.nq, self.nkv_d

        def attn(cl, y):
            q = y[:, :nq].reshape(T, cfg.n_heads, cfg.head_dim)
            k = y[:, nq:nq + nkvd].reshape(T, cfg.n_kv, cfg.head_dim)
            v = y[:, nq + nkvd:].reshape(T, cfg.n_kv, cfg.head_dim)
            return dec.attend(cl, q, k, v)

        return self._body(ids, T, attn, capture)

    # graphs --------------------------------------------------------------------------------------------------------
    def capture_graph(self, dec, T: int, capture=()):
        """Record the device forward for T tokens over dec's current buffers (warm-up on a side stream first).
        The warm-up and the capture write K/V into the fifo slots f0..f0+T-1 with dummy ids; the next real step
        overwrites those slots before reading them, and the ctl contents are restored afterwards."""
        if self.dev.type != "cuda":
            raise RuntimeError("CUDA graphs need a CUDA device")
        capture = tuple(int(c) for c in capture)
        self._tables(dec)
        ctl = self._ctl_buf(T)
        saved = ctl.clone()
        f0 = int(dec.f)
        dummy = torch.tensor([f0] + [0] * T + [f0 + j for j in range(T)], dtype=torch.long)
        ctl.copy_(dummy)
        side = torch.cuda.Stream(device=self.dev)
        side.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                self._forward_dev(dec, T, ctl, capture)
        torch.cuda.current_stream(self.dev).wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            logits, caps = self._forward_dev(dec, T, ctl, capture)
        ctl.copy_(saved)
        rec = _Graph()
        rec.graph, rec.logits, rec.caps = g, logits, caps
        rec.dec, rec.ptrs, rec.tab_key = dec, self._ptrs(dec), self._tab_key
        self._graphs[(T, capture)] = rec
        return rec

    def _replay(self, dec, T, capture):
        rec = self._graphs.get((T, capture))
        if (rec is None or rec.dec is not dec or rec.ptrs != self._ptrs(dec) or rec.tab_key != self._tab_key):
            rec = self.capture_graph(dec, T, capture)
        rec.graph.replay()
        return rec.logits, list(rec.caps)

    # public --------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, dec, ids, capture=(), graph: bool = False, plain: bool = False):
        ids_t = torch.as_tensor(ids).reshape(-1).to(dtype=torch.long, device="cpu")
        T = int(ids_t.numel())
        if not 1 <= T <= min(self.t_max, dec.t_max):
            raise ValueError(f"T={T} outside 1..{min(self.t_max, dec.t_max)}")
        capture = tuple(int(c) for c in capture)
        ids_list = ids_t.tolist()
        dec.begin(ids_t)                              # host: fifo/mode bookkeeping, static rebuild if needed
        f0 = int(dec.f)
        if plain:
            logits, caps = self._forward_plain(dec, ids_list, capture)
        else:
            self._tables(dec)
            ctl = self._ctl_buf(T)
            pos_st = [int(p) for p in dec._pos_stat.tolist()]
            ctl.copy_(torch.tensor([f0] + ids_list + pos_st, dtype=torch.long))   # the one host->device copy
            if graph:
                logits, caps = self._replay(dec, T, capture)
            else:
                logits, caps = self._forward_dev(dec, T, ctl, capture)
        dec.end()                                    # host: commit / absorb
        return (logits, caps) if capture else logits
