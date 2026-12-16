"""DFlash2 drafter for speculative decoding (step D3, fixed-shape path for D4).

Own implementation of z-lab's DFlash2DraftModel (dflash/model.py, MIT); tests/test_dflash.py checks it against the
z-lab module on random weights. Conventions follow NBModel: fp32 residual stream, matmuls in `dtype`, one device.

Context: every committed target token contributes one ctx row, the drafter's fc(5 target residuals) -> hidden_norm.
Per drafter layer its K (k_norm, RoPE at the token's position) and V are stored once. Two storage modes:
  growing  set_window() never called: buffers grow with the context; draft() slices them to the live rows.
  window   set_window(cw): buffers are fixed at cw rows (sliding window, newest rows kept); the live row count n
           lives in a device scalar, invisible rows get a -inf bias. draft_fixed() has no host reads and no
           shape that depends on n, so it can be captured as a CUDA graph (DraftRunner).
Draft: an 8-row block [anchor, MASK x7] attends non-causally to all stored ctx rows plus itself. The block's own K/V
are never stored, so nothing is rolled back on the drafter side. The grouped dynamic conv is applied to the block only.
Linears of the block go through kernels.gemv_f16 on CUDA (T = 7 or 8 rows, fp16); everything else is torch.

Not implemented (absent from the Nanbeige drafter config): input_embedding_scale, output_multiplier, logit softcap,
sliding-window layers, temperature sampling.
"""
from __future__ import annotations

import glob
import json
import os
from collections import namedtuple
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sgf.decode import kernels

DraftOut = namedtuple("DraftOut", "tokens candidates scores hidden")


@dataclass
class DFlash2Config:
    hidden: int = 3072
    n_layers: int = 5
    n_heads: int = 48
    n_kv: int = 8
    head_dim: int = 128
    inter: int = 10752
    vocab: int = 166144
    eps: float = 1e-5
    theta: float = 1.2e8
    block: int = 8
    mask_id: int = 166143
    conv_k: int = 2
    conv_group: int = 16
    sel_rank: int = 256
    sel_top_k: int = 16
    target_layer_ids: tuple = (1, 10, 22, 32, 40)

    @property
    def n_feats(self) -> int:
        return len(self.target_layer_ids) * self.hidden

    @classmethod
    def from_json(cls, path: str) -> "DFlash2Config":
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path) as fh:
            c = json.load(fh)
        dc = c["dflash_config"]
        assert dc.get("attention_mode", "gqa") == "gqa", "only gqa attention_mode"
        assert (c.get("rope_parameters") or {}).get("rope_type", "default") == "default", "default RoPE only"
        assert not c.get("attention_bias", False)
        assert not c.get("use_sliding_window", False) and all(t == "full_attention" for t in c["layer_types"])
        return cls(hidden=c["hidden_size"], n_layers=c["num_hidden_layers"], n_heads=c["num_attention_heads"],
                   n_kv=c["num_key_value_heads"], head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
                   inter=c["intermediate_size"], vocab=c["vocab_size"], eps=c["rms_norm_eps"],
                   theta=float(c["rope_theta"]), block=c["block_size"], mask_id=dc["mask_token_id"],
                   conv_k=dc["conv_kernel_size"], conv_group=dc["conv_group_size"],
                   sel_rank=dc["selector_rank"], sel_top_k=dc["selector_top_k"],
                   target_layer_ids=tuple(dc["target_layer_ids"]))


# maths ---------------------------------------------------------------------------------------------------------------
def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim, fp32 out (as NBModel's rmsnorm)."""
    xf = x.float()
    return w.float() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))


def _cos_sin(pos: torch.Tensor, d: int, theta: float, device, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.int64, device=device).float() / d))
    f = pos.to(device=device, dtype=torch.float32)[:, None] * inv[None, :]
    emb = torch.cat([f, f], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [H, N, d]; cos/sin [N, d]; NeoX half rotation (Qwen3 rotate_half)."""
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * cos + rot * sin


def _grouped_conv(x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, g: int) -> torch.Tensor:
    """x [L, H]; dyn [L, K, G] (G = H/g groups); base [K, H].
    y[t] = sum_o (base[o] + dyn[t, o]) * x[t - o], with x[s] = 0 for s < 0 (block-local, zero-padded at the start)."""
    L, H = x.shape
    K, G = base.shape[0], H // g
    xb = x.reshape(L, G, g)
    dy = dyn.reshape(L, K, G, 1)
    out = torch.zeros_like(xb)
    for o in range(min(K, L)):
        vals = xb if o == 0 else F.pad(xb[:-o], (0, 0, 0, 0, o, 0))
        out = out + base[o].reshape(1, G, g) * vals + dy[:, o] * vals
    return out.reshape(L, H)


def _conv_prepare(x: torch.Tensor, conv: dict, cfg: DFlash2Config):
    dyn = F.linear(x, conv["kp"]).reshape(x.shape[0], 2, cfg.conv_k, -1)  # [L, 2, K, G]
    return _grouped_conv(x, dyn[:, 0], conv["base"][0], cfg.conv_group), dyn[:, 1]


def _conv_finish(x: torch.Tensor, dyn1: torch.Tensor, conv: dict, cfg: DFlash2Config) -> torch.Tensor:
    return _grouped_conv(x, dyn1, conv["base"][1], cfg.conv_group)


_CODEBOOKS = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")


def _layer_names(i: int) -> dict:
    p = f"layers.{i}."
    return {"in": p + "input_layernorm.weight", "post": p + "post_attention_layernorm.weight",
            "q": p + "self_attn.q_proj.weight", "k": p + "self_attn.k_proj.weight",
            "v": p + "self_attn.v_proj.weight", "o": p + "self_attn.o_proj.weight",
            "qn": p + "self_attn.q_norm.weight", "kn": p + "self_attn.k_norm.weight",
            "gate": p + "mlp.gate_proj.weight", "up": p + "mlp.up_proj.weight", "down": p + "mlp.down_proj.weight",
            "aconv_base": p + "attention_conv.base_kernel", "aconv_kp": p + "attention_conv.kernel_projection.weight",
            "mconv_base": p + "mlp_conv.base_kernel", "mconv_kp": p + "mlp_conv.kernel_projection.weight"}


_GLOBAL = {"fc": "fc.weight", "hidden_norm": "hidden_norm.weight", "norm": "norm.weight",
           "hproj": "candidate_selector.hidden_projection.weight",
           "pred_cb": "candidate_selector.predecessor_codebook.weight",
           "succ_cb": "candidate_selector.successor_codebook.weight"}


class DFlash2Draft:
    def __init__(self, cfg: DFlash2Config, dtype: torch.dtype = torch.float32, device="cpu"):
        self.cfg = cfg
        self.dtype = dtype
        self.dev = torch.device(device)
        self.W: dict = {}
        self.L: list[dict] = []
        self.ck: list[torch.Tensor] = []   # per layer [nkv, cap, d] ctx keys (post k_norm + RoPE)
        self.cv: list[torch.Tensor] = []   # per layer [nkv, cap, d] ctx values
        self.cap = 0
        self.n = 0      # ctx rows currently stored (<= window in window mode)
        self.seen = 0   # ctx rows ever appended = number of committed tokens the drafter has seen
        self.window: int | None = None     # set_window(): fixed buffer of this many rows
        self._n_t = None                   # window mode: device scalar = self.n (read by draft_fixed)
        self._arW = self._arB = self._mask_ids = None

    # loading -------------------------------------------------------------------------------------------------------
    @staticmethod
    def _norm_key(k: str) -> str:
        return k + ".weight" if k in _CODEBOOKS else k

    @classmethod
    def from_state_dict(cls, cfg: DFlash2Config, sd: dict, dtype=torch.float32, device="cpu") -> "DFlash2Draft":
        m = cls(cfg, dtype, device)
        sd = {cls._norm_key(k): v for k, v in sd.items()}
        want = set(_GLOBAL.values())
        for i in range(cfg.n_layers):
            want |= set(_layer_names(i).values())
        missing, extra = want - set(sd), set(sd) - want
        assert not missing, f"drafter weights missing: {sorted(missing)[:5]}"
        assert not extra, f"unexpected drafter weights: {sorted(extra)[:5]}"
        norm_names = {_GLOBAL["hidden_norm"], _GLOBAL["norm"]}

        def put(name, t):
            is_norm = name in norm_names or name.endswith("layernorm.weight") or name.endswith("_norm.weight")
            return t.to(m.dev, torch.float32 if is_norm else dtype)

        for key, name in _GLOBAL.items():
            m.W[key] = put(name, sd[name])
        for i in range(cfg.n_layers):
            n = _layer_names(i)
            m.L.append({"in": put(n["in"], sd[n["in"]]), "post": put(n["post"], sd[n["post"]]),
                        "q": put(n["q"], sd[n["q"]]), "k": put(n["k"], sd[n["k"]]),
                        "v": put(n["v"], sd[n["v"]]), "o": put(n["o"], sd[n["o"]]),
                        "qn": put(n["qn"], sd[n["qn"]]), "kn": put(n["kn"], sd[n["kn"]]),
                        "gate": put(n["gate"], sd[n["gate"]]), "up": put(n["up"], sd[n["up"]]),
                        "down": put(n["down"], sd[n["down"]]),
                        "aconv": {"base": put(n["aconv_base"], sd[n["aconv_base"]]),
                                  "kp": put(n["aconv_kp"], sd[n["aconv_kp"]])},
                        "mconv": {"base": put(n["mconv_base"], sd[n["mconv_base"]]),
                                  "kp": put(n["mconv_kp"], sd[n["mconv_kp"]])}})
        m.ck = [torch.empty(cfg.n_kv, 0, cfg.head_dim, dtype=dtype, device=m.dev) for _ in range(cfg.n_layers)]
        m.cv = [torch.empty_like(t) for t in m.ck]
        return m

    @classmethod
    def from_safetensors(cls, cfg: DFlash2Config, path: str, dtype=torch.bfloat16, device="cpu") -> "DFlash2Draft":
        """path: a .safetensors file, or a directory of them. Use dtype=torch.float16 on a T4 (no bf16 GEMV)."""
        from safetensors import safe_open
        files = sorted(glob.glob(os.path.join(path, "*.safetensors"))) if os.path.isdir(path) else [path]
        assert files, f"no safetensors at {path}"
        sd = {}
        for f in files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    sd[k] = fh.get_tensor(k)
        return cls.from_state_dict(cfg, sd, dtype, device)

    @staticmethod
    def random_state_dict(cfg: DFlash2Config, seed: int = 0) -> dict:
        g = torch.Generator().manual_seed(seed)

        def rnd(*shape, std=0.1):
            return torch.randn(*shape, generator=g) * std

        H, D, nh, nkv = cfg.hidden, cfg.head_dim, cfg.n_heads, cfg.n_kv
        sd = {"fc.weight": rnd(H, cfg.n_feats, std=0.05), "hidden_norm.weight": 1.0 + rnd(H, std=0.1),
              "norm.weight": 1.0 + rnd(H, std=0.1),
              "candidate_selector.hidden_projection.weight": rnd(cfg.sel_rank, H, std=0.05),
              "candidate_selector.predecessor_codebook.weight": rnd(cfg.vocab, cfg.sel_rank, std=0.3),
              "candidate_selector.successor_codebook.weight": rnd(cfg.vocab, cfg.sel_rank, std=0.3)}
        for i in range(cfg.n_layers):
            n = _layer_names(i)
            sd[n["in"]] = 1.0 + rnd(H, std=0.1)
            sd[n["post"]] = 1.0 + rnd(H, std=0.1)
            sd[n["q"]] = rnd(nh * D, H)
            sd[n["k"]] = rnd(nkv * D, H)
            sd[n["v"]] = rnd(nkv * D, H)
            sd[n["o"]] = rnd(H, nh * D)
            sd[n["qn"]] = 1.0 + rnd(D, std=0.1)
            sd[n["kn"]] = 1.0 + rnd(D, std=0.1)
            sd[n["gate"]] = rnd(cfg.inter, H)
            sd[n["up"]] = rnd(cfg.inter, H)
            sd[n["down"]] = rnd(H, cfg.inter)
            for c in ("aconv", "mconv"):
                sd[n[c + "_base"]] = rnd(2, cfg.conv_k, H, std=0.5)
                sd[n[c + "_kp"]] = rnd(2 * cfg.conv_k * (H // cfg.conv_group), H, std=0.1)
        return sd

    # ctx cache -----------------------------------------------------------------------------------------------------
    def set_window(self, cw: int) -> None:
        """Fixed-shape sliding window of cw ctx rows (before the first append). Buffers never reallocate after this,
        so draft_fixed / DraftRunner can be captured once."""
        cfg = self.cfg
        assert self.seen == 0 and self.window is None, "set_window must come before the first append"
        assert cw >= cfg.block, "window must hold one verify block (cfg.block rows), appends are at most that"
        self.window = self.cap = int(cw)
        self.ck = [torch.zeros(cfg.n_kv, cw, cfg.head_dim, dtype=self.dtype, device=self.dev)
                   for _ in range(cfg.n_layers)]
        self.cv = [torch.zeros_like(t) for t in self.ck]
        self._n_t = torch.zeros((), dtype=torch.long, device=self.dev)
        self._arW = torch.arange(cw, device=self.dev)
        self._arB = torch.arange(cfg.block, device=self.dev)
        self._mask_ids = torch.full((cfg.block - 1,), cfg.mask_id, dtype=torch.long, device=self.dev)

    def _grow(self, need: int) -> None:
        if need <= self.cap:
            return
        cfg = self.cfg
        cap = max(need, 2 * self.cap, 64)
        for store in (self.ck, self.cv):
            for i, buf in enumerate(store):
                new = buf.new_zeros(cfg.n_kv, cap, cfg.head_dim)   # zeros: masked rows must stay finite
                new[:, :self.n] = buf[:, :self.n]
                store[i] = new
        self.cap = cap

    @torch.no_grad()
    def append_ctx(self, features: torch.Tensor, positions: torch.Tensor, ctx_window: int | None = None) -> None:
        """features [T, n_feats] = concat of the target residuals at cfg.target_layer_ids (raw, no norm), one row per
        committed token; positions [T] = their absolute positions.
        growing mode: ctx_window keeps only the newest N rows (None = all).
        window mode: ctx_window must be None or the window; the oldest rows slide out."""
        cfg = self.cfg
        T = features.shape[0]
        assert features.shape == (T, cfg.n_feats) and positions.shape == (T,)
        if self.window is not None:
            assert ctx_window in (None, self.window), "window mode: ctx_window is the set_window size"
            assert T <= self.window
            if self.n + T > self.window:            # slide: keep the newest window - T rows, then append
                drop = self.n + T - self.window
                keep = self.n - drop
                for store in (self.ck, self.cv):
                    for i in range(len(store)):
                        store[i][:, :keep] = store[i][:, drop:self.n].clone()
                self.n = keep
        elif ctx_window is not None:
            assert ctx_window >= 1
        ctx = _rms(F.linear(features.to(self.dev, self.dtype), self.W["fc"]), self.W["hidden_norm"], cfg.eps)
        ctx = ctx.to(self.dtype)
        cos, sin = _cos_sin(positions.to(self.dev), cfg.head_dim, cfg.theta, self.dev, self.dtype)
        if self.window is None:
            self._grow(self.n + T)
        for i, Lw in enumerate(self.L):
            k = _rms(F.linear(ctx, Lw["k"]).reshape(T, cfg.n_kv, cfg.head_dim), Lw["kn"], cfg.eps)
            k = _rope(k.to(self.dtype).transpose(0, 1), cos, sin)
            v = F.linear(ctx, Lw["v"]).reshape(T, cfg.n_kv, cfg.head_dim).transpose(0, 1)
            self.ck[i][:, self.n:self.n + T] = k
            self.cv[i][:, self.n:self.n + T] = v
        self.n += T
        self.seen += T
        if self.window is None:
            if ctx_window is not None and self.n > ctx_window:
                drop = self.n - ctx_window
                for store in (self.ck, self.cv):
                    for i in range(len(store)):
                        store[i][:, :ctx_window] = store[i][:, drop:self.n].clone()
                self.n = ctx_window
        else:
            self._n_t.fill_(self.n)

    # draft ---------------------------------------------------------------------------------------------------------
    def _mm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Block linears: gemv on CUDA (fp16, T <= 8), F.linear elsewhere."""
        return kernels.gemv_f16(x, w) if x.is_cuda else F.linear(x, w)

    def _block_forward(self, h, cos, sin, attend):
        """8-row block through the drafter layers. attend(layer, q [nkv,rep,B,d], kb [nkv,B,d], vb) -> [B, nh*d]."""
        cfg = self.cfg
        B, nkv, nh, d = cfg.block, cfg.n_kv, cfg.n_heads, cfg.head_dim
        rep = nh // nkv
        for i, Lw in enumerate(self.L):
            x = _rms(h, Lw["in"], cfg.eps).to(self.dtype)
            xa, fa = _conv_prepare(x, Lw["aconv"], cfg)
            q = _rms(self._mm(xa, Lw["q"]).reshape(B, nh, d), Lw["qn"], cfg.eps).to(self.dtype)
            q = _rope(q.transpose(0, 1), cos, sin).reshape(nkv, rep, B, d)
            kb = _rms(self._mm(xa, Lw["k"]).reshape(B, nkv, d), Lw["kn"], cfg.eps).to(self.dtype)
            kb = _rope(kb.transpose(0, 1), cos, sin)
            vb = self._mm(xa, Lw["v"]).reshape(B, nkv, d).transpose(0, 1)
            a = attend(i, q, kb, vb)
            h = h + _conv_finish(self._mm(a, Lw["o"]), fa, Lw["aconv"], cfg).float()
            x = _rms(h, Lw["post"], cfg.eps).to(self.dtype)
            xm, fm = _conv_prepare(x, Lw["mconv"], cfg)
            m = self._mm(F.silu(self._mm(xm, Lw["gate"])) * self._mm(xm, Lw["up"]), Lw["down"])
            h = h + _conv_finish(m, fm, Lw["mconv"], cfg).float()
        return h

    def _attend_grow(self, n: int):
        cfg = self.cfg
        B, nh, d = cfg.block, cfg.n_heads, cfg.head_dim
        scale = d ** -0.5

        def attend(i, q, kb, vb):
            K = torch.cat([self.ck[i][:, :n], kb], dim=1)   # [nkv, n+B, d], all visible (non-causal)
            V = torch.cat([self.cv[i][:, :n], vb], dim=1)
            s = torch.matmul(q, K.transpose(-1, -2).unsqueeze(1)) * scale   # [nkv, rep, B, n+B]
            a = torch.matmul(torch.softmax(s, dim=-1), V.unsqueeze(1))      # [nkv, rep, B, d]
            return a.reshape(nh, B, d).transpose(0, 1).reshape(B, nh * d)
        return attend

    def _attend_fixed(self, bias: torch.Tensor):
        cfg = self.cfg
        B, nh, d = cfg.block, cfg.n_heads, cfg.head_dim
        scale = d ** -0.5

        def attend(i, q, kb, vb):
            K = torch.cat([self.ck[i], kb], dim=1)          # [nkv, W+B, d]; rows >= n carry a -inf bias
            V = torch.cat([self.cv[i], vb], dim=1)
            s = torch.matmul(q, K.transpose(-1, -2).unsqueeze(1)) * scale + bias.to(q.dtype)
            a = torch.matmul(torch.softmax(s, dim=-1), V.unsqueeze(1))
            return a.reshape(nh, B, d).transpose(0, 1).reshape(B, nh * d)
        return attend

    def _logits(self, hid: torch.Tensor, lm) -> torch.Tensor:
        """lm: the target lm_head as a tensor [V, H], or a callable hid -> logits (FastNB.lm_logits)."""
        out = lm(hid) if callable(lm) else F.linear(hid.to(lm.device, lm.dtype), lm)
        return out.to(self.dev, torch.float32)

    def _select(self, hid, unary, cand, anchor_t):
        """Greedy selector walk on device (no host reads): the next token is argmax over the candidates of the
        current predecessor. Returns tokens [B-1] long and scores [B-1, top_k]."""
        proj = self._mm(hid, self.W["hproj"]).float()
        pred = anchor_t
        toks, scores = [], []
        for p in range(self.cfg.block - 1):
            e = self.W["pred_cb"][pred].float() * proj[p]
            s_p = unary[p] + self.W["succ_cb"][cand[p]].float() @ e
            idx = torch.argmax(s_p)
            pred = cand[p][idx]
            toks.append(pred)
            scores.append(s_p)
        return torch.stack(toks), torch.stack(scores)

    def _finish(self, h, lm, anchor_t, top_k) -> DraftOut:
        cfg = self.cfg
        hid = _rms(h, self.W["norm"], cfg.eps).to(self.dtype)[1:]   # positions 1..B-1 score the draft tokens
        logits = self._logits(hid, lm)
        unary, cand = torch.topk(logits, cfg.sel_top_k if top_k is None else top_k, dim=-1, sorted=False)
        toks, scores = self._select(hid, unary, cand, anchor_t)
        return DraftOut(toks, cand, scores, hid)

    @torch.no_grad()
    def draft(self, anchor_id: int, start: int, target_embed: torch.Tensor, target_lm_head,
              top_k: int | None = None) -> DraftOut:
        """One draft step (host side, any mode). start = number of committed tokens (must equal the ctx rows appended
        so far). target_lm_head: tensor or callable. Returns the 7 draft tokens (list), the per-position candidate ids
        [7, top_k], the selector scores [7, top_k] and the final drafter hidden states [7, hidden] (for tests)."""
        cfg = self.cfg
        assert start == self.seen, f"drafter has {self.seen} committed rows, draft asked for start={start}"
        B = cfg.block
        ids = torch.tensor([anchor_id] + [cfg.mask_id] * (B - 1), device=target_embed.device)
        h = F.embedding(ids, target_embed).to(self.dev, torch.float32)
        cos, sin = _cos_sin(torch.arange(start, start + B), cfg.head_dim, cfg.theta, self.dev, self.dtype)
        h = self._block_forward(h, cos, sin, self._attend_grow(self.n))
        anchor_t = torch.tensor(int(anchor_id), device=self.dev)
        out = self._finish(h, target_lm_head, anchor_t, top_k)
        return DraftOut(out.tokens.tolist(), out.candidates, out.scores, out.hidden.float())

    @torch.no_grad()
    def draft_fixed(self, anchor_t: torch.Tensor, start_t: torch.Tensor, target_embed: torch.Tensor, target_lm_head,
                    top_k: int | None = None) -> DraftOut:
        """Device-only draft over the fixed window (set_window). anchor_t, start_t: 0-dim long tensors on self.dev.
        No host reads and no shape depends on the live row count, so the call is CUDA-graph capturable. Returns
        tensors (tokens [7] long). Same numbers as draft() while the window is not yet full (up to fp rounding)."""
        cfg = self.cfg
        assert self.window is not None, "draft_fixed needs set_window"
        B = cfg.block
        ids = torch.cat([anchor_t.reshape(1).to(target_embed.device), self._mask_ids.to(target_embed.device)])
        h = F.embedding(ids, target_embed).to(self.dev, torch.float32)
        pos = start_t.reshape(()).to(self.dev) + self._arB
        cos, sin = _cos_sin(pos, cfg.head_dim, cfg.theta, self.dev, self.dtype)
        valid = self._arW < self._n_t
        bias = torch.cat([torch.zeros(self.window, device=self.dev).masked_fill(~valid, float("-inf")),
                          torch.zeros(B, device=self.dev)])
        h = self._block_forward(h, cos, sin, self._attend_fixed(bias))
        return self._finish(h, target_lm_head, anchor_t.reshape(()).to(self.dev), top_k)


class DraftRunner:
    """Fixed-window draft as one callable: runner(anchor, start) -> list of 7 token ids (one host read per call).
    graph=True records draft_fixed once as a CUDA graph (static anchor/start inputs; the ctx buffers and the live row
    count are read from the drafter on device, so no re-capture as the context grows)."""

    def __init__(self, drafter: DFlash2Draft, target_embed, target_lm, graph: bool = False):
        if drafter.window is None:
            raise ValueError("DraftRunner needs DFlash2Draft.set_window")
        self.d, self.emb, self.lm = drafter, target_embed, target_lm
        dev = drafter.dev
        self.anchor = torch.zeros((), dtype=torch.long, device=dev)
        self.start = torch.zeros((), dtype=torch.long, device=dev)
        self.out = None
        self.graph = None
        if graph:
            if dev.type != "cuda":
                raise RuntimeError("the draft CUDA graph needs a CUDA device")
            side = torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(3):
                    self._run()
            torch.cuda.current_stream(dev).wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g):
                self.out = self._run()
            self.graph = g

    def _run(self):
        return self.d.draft_fixed(self.anchor, self.start, self.emb, self.lm).tokens

    def __call__(self, anchor: int, start: int) -> list:
        self.anchor.fill_(int(anchor))
        self.start.fill_(int(start))
        if self.graph is not None:
            self.graph.replay()
            return self.out.tolist()
        return self._run().tolist()
