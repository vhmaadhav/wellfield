"""Own forward pass for Nanbeige4.3-3B (looped decoder), written from the official modeling_nanbeige.py.

The cache object owns RoPE and attention (cache.attend gets pre-RoPE q/k/v), so the same model code serves the
full-KV reference, the streaming baseline and the SGF field. Residual stream is kept in fp32; matmuls run in `dtype`.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sgf import cuda_ops
from sgf.decode import kernels
from sgf.quant import W4Linear, W8Linear


@dataclass
class NBConfig:
    hidden: int = 3072
    n_layers: int = 22
    n_loops: int = 2
    n_heads: int = 48
    n_kv: int = 8
    head_dim: int = 128
    inter: int = 10752
    vocab: int = 166144
    eps: float = 1e-5
    theta: float = 1.2e8
    eos: int = 166101

    @property
    def n_cache_layers(self) -> int:
        return self.n_layers * self.n_loops

    @classmethod
    def from_json(cls, path: str) -> "NBConfig":
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path) as fh:
            c = json.load(fh)
        llw = c.get("loop_loss_weights") or []
        n_loops = len(llw) + 1 if llw else int(c.get("num_loops", 1))
        assert not c.get("skip_loop_final_norm", False), "skip_loop_final_norm=True not supported"
        assert c.get("rope_scaling") in (None, {}), "rope_scaling not supported"
        assert not c.get("attention_bias", False)
        return cls(hidden=c["hidden_size"], n_layers=c["num_hidden_layers"], n_loops=n_loops,
                   n_heads=c["num_attention_heads"], n_kv=c["num_key_value_heads"],
                   head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
                   inter=c["intermediate_size"], vocab=c["vocab_size"], eps=c["rms_norm_eps"],
                   theta=float(c["rope_theta"]), eos=int(c.get("eos_token_id", 166101)))

    @classmethod
    def tiny(cls) -> "NBConfig":
        return cls(hidden=64, n_layers=2, n_loops=2, n_heads=4, n_kv=2, head_dim=16, inter=128, vocab=512,
                   eps=1e-5, theta=1e4, eos=1)


def rmsnorm(h: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 RMSNorm (as the official code), returns fp32."""
    hf = h.float()
    return w.float() * (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps))


_LAYER_KEYS = {
    "in": "input_layernorm.weight", "post": "post_attention_layernorm.weight",
    "q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight", "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight", "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
}


class NBModel:
    def __init__(self, cfg: NBConfig, dtype: torch.dtype, devices, quant: str = "fp16"):
        if quant not in ("fp16", "fp8"):
            raise ValueError(f"quant must be fp16 or fp8, not {quant!r}")
        self.cfg = cfg
        self.dtype = dtype
        self.quant = quant
        self.devices = [torch.device(d) for d in devices]
        self.layers: list[dict] = [dict() for _ in range(cfg.n_layers)]
        self.norm: dict = {}  # device -> final norm weight (used after every loop)
        self.embed = None
        self.lm_head = None
        self.track_max = False
        self.max_abs = 0.0
        self.use_cuda_ops = False
        self.quant_mode = "none"
        self._qscratch: dict[torch.device, torch.Tensor] = {}
        self.captured: dict = {}  # cache-layer id -> fp32 residual after that layer (filled when forward(capture=...))

    # placement -----------------------------------------------------------------------------------------------
    def phys_device(self, layer: int) -> torch.device:
        return self.devices[layer * len(self.devices) // self.cfg.n_layers]

    def layer_device(self, cache_layer: int) -> torch.device:
        return self.phys_device(cache_layer % self.cfg.n_layers)

    def _quant_w(self, t: torch.Tensor, dev: torch.device):
        w = t.to(dev, self.dtype)
        return kernels.quant_fp8(w) if self.quant == "fp8" else w

    def _put(self, name: str, t: torch.Tensor) -> None:
        if name == "model.embed_tokens.weight":
            self.embed = t.to(self.devices[0], self.dtype)
        elif name == "lm_head.weight":
            self.lm_head = self._quant_w(t, self.devices[-1])
        elif name == "model.norm.weight":
            for d in self.devices:
                self.norm[d] = t.to(d, torch.float32)
        elif name.startswith("model.layers."):
            rest = name[len("model.layers."):]
            idx, key = rest.split(".", 1)
            i = int(idx)
            short = {v: k for k, v in _LAYER_KEYS.items()}.get(key)
            if short is None:
                raise KeyError(f"unexpected weight {name}")
            dev = self.phys_device(i)
            if short in ("in", "post"):
                self.layers[i][short] = t.to(dev, torch.float32)
            else:
                self.layers[i][short] = self._quant_w(t, dev)
        else:
            raise KeyError(f"unexpected weight {name}")

    def _check(self) -> None:
        assert self.embed is not None and self.lm_head is not None and self.norm
        for i, L in enumerate(self.layers):
            missing = set(_LAYER_KEYS) - set(L)
            assert not missing, f"layer {i} missing {missing}"

    @classmethod
    def from_pretrained(cls, path: str, dtype=torch.float16, devices=("cuda:0",),
                        quant: str = "fp16") -> "NBModel":
        from safetensors import safe_open
        m = cls(NBConfig.from_json(path), dtype, devices, quant=quant)
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        assert files, f"no safetensors in {path}"
        for f in files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for name in fh.keys():
                    m._put(name, fh.get_tensor(name))
        m._check()
        return m

    @classmethod
    def from_state_dict(cls, cfg: NBConfig, sd: dict, dtype=torch.float32, devices=("cpu",),
                        quant: str = "fp16") -> "NBModel":
        m = cls(cfg, dtype, devices, quant=quant)
        for name, t in sd.items():
            m._put(name, t)
        m._check()
        return m

    @staticmethod
    def random_state_dict(cfg: NBConfig, seed: int = 0) -> dict:
        g = torch.Generator().manual_seed(seed)

        def rnd(*shape, std=0.02):
            return torch.randn(*shape, generator=g) * std

        H, D, nh, nkv = cfg.hidden, cfg.head_dim, cfg.n_heads, cfg.n_kv
        sd = {"model.embed_tokens.weight": rnd(cfg.vocab, H, std=1.0),
              "lm_head.weight": rnd(cfg.vocab, H, std=0.1),
              "model.norm.weight": 1.0 + rnd(H, std=0.1)}
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            sd[p + _LAYER_KEYS["in"]] = 1.0 + rnd(H, std=0.1)
            sd[p + _LAYER_KEYS["post"]] = 1.0 + rnd(H, std=0.1)
            sd[p + _LAYER_KEYS["q"]] = rnd(nh * D, H, std=0.15)
            sd[p + _LAYER_KEYS["k"]] = rnd(nkv * D, H, std=0.15)
            sd[p + _LAYER_KEYS["v"]] = rnd(nkv * D, H, std=0.15)
            sd[p + _LAYER_KEYS["o"]] = rnd(H, nh * D, std=0.05)
            sd[p + _LAYER_KEYS["gate"]] = rnd(cfg.inter, H, std=0.1)
            sd[p + _LAYER_KEYS["up"]] = rnd(cfg.inter, H, std=0.1)
            sd[p + _LAYER_KEYS["down"]] = rnd(H, cfg.inter, std=0.05)
        return sd

    @torch.no_grad()
    def pack_projections(self):
        """Join projections that read the same input. Replace the original weights one layer at a time."""
        if self.quant == "fp8":
            raise ValueError("pack_projections/quantize (w4a16) cannot be combined with quant='fp8'")
        for weights in self.layers:
            if "qkv" not in weights:
                weights["qkv"] = torch.cat([weights.pop(name) for name in ("q", "k", "v")])
                weights["gate_up"] = torch.cat([weights.pop(name) for name in ("gate", "up")])

    @torch.no_grad()
    def quantize(self, mode: str = "w4a16_lm8"):
        """Quantize packed linear projections in-place.
        Modes: 'none', 'w4a16', 'w4a16_lm8', 'w4a16_lm16',
               'w4a16_hybrid' (FP16 prefill + 4-bit decode), 'w4a16_hybrid_lm8'.
        """
        if mode == "none":
            return
        if self.quant == "fp8":
            raise ValueError("quantize (w4a16) cannot be combined with quant='fp8'")
        valid = ("w4a16", "w4a16_lm8", "w4a16_lm16", "w4a16_hybrid", "w4a16_hybrid_lm8")
        if mode not in valid:
            raise ValueError(f"unknown quant mode {mode!r}")
        keep_fp16 = "hybrid" in mode
        self.pack_projections()
        max_elems: dict[torch.device, int] = {}
        for W in self.layers:
            for key in ("qkv", "o", "gate_up", "down"):
                t = W[key]
                if isinstance(t, torch.Tensor):
                    dev = t.device
                    max_elems[dev] = max(max_elems.get(dev, 0), t.numel())
                    W[key] = W4Linear.from_fp16(t, keep_fp16=keep_fp16)
                    if not keep_fp16:
                        del t
        if isinstance(self.lm_head, torch.Tensor):
            dev = self.lm_head.device
            if mode in ("w4a16", "w4a16_hybrid"):
                self.lm_head = W4Linear.from_fp16(self.lm_head, keep_fp16=keep_fp16)
            elif mode in ("w4a16_lm8", "w4a16_hybrid_lm8"):
                self.lm_head = W8Linear.from_fp16(self.lm_head)
            max_elems.setdefault(dev, self.cfg.inter * 2 * self.cfg.hidden)
        self._qscratch = {dev: torch.empty(1 if keep_fp16 else n, dtype=torch.float16, device=dev)
                          for dev, n in max_elems.items()}
        self.quant_mode = mode
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _lin(self, x: torch.Tensor, w) -> torch.Tensor:
        if isinstance(w, tuple):  # FP8: (quantized weight, per-row scale)
            return kernels.linear_fp8(x, w[0], w[1])
        if isinstance(w, (W4Linear, W8Linear)):
            return w.forward(x, self._qscratch[x.device])
        return F.linear(x, w)

    def _can_fuse(self, dev: torch.device) -> bool:
        return (self.use_cuda_ops and not self.track_max and self.dtype == torch.float16
                and dev.type == "cuda" and cuda_ops.extra_kernels(dev) is not None)

    # forward ---------------------------------------------------------------------------------------------------
    def _layer(self, i: int, loop: int, h: torch.Tensor, cache) -> torch.Tensor:
        cfg, W = self.cfg, self.layers[i]
        dev = self.phys_device(i)
        h = h.to(dev)
        T = h.shape[0]
        x = rmsnorm(h, W["in"], cfg.eps).to(self.dtype)
        if "qkv" in W:
            qkv = self._lin(x, W["qkv"]).view(T, -1, cfg.head_dim)
            q, k, v = qkv.split((cfg.n_heads, cfg.n_kv, cfg.n_kv), dim=1)
        else:
            q = self._lin(x, W["q"]).view(T, cfg.n_heads, cfg.head_dim)
            k = self._lin(x, W["k"]).view(T, cfg.n_kv, cfg.head_dim)
            v = self._lin(x, W["v"]).view(T, cfg.n_kv, cfg.head_dim)
        a = cache.attend(loop * cfg.n_layers + i, q, k, v)  # [T, n_heads*head_dim], dtype
        h = h + self._lin(a, W["o"]).float()
        x = rmsnorm(h, W["post"], cfg.eps).to(self.dtype)
        if "gate_up" in W:
            gate, up = self._lin(x, W["gate_up"]).chunk(2, dim=1)
            m = F.silu(gate) * up
        else:
            m = F.silu(self._lin(x, W["gate"])) * self._lin(x, W["up"])
        h = h + self._lin(m, W["down"]).float()
        if self.track_max:
            self.max_abs = max(self.max_abs, float(h.abs().max()), float(m.abs().max()))
        return h

    def _forward_fused(self, h: torch.Tensor, cache, return_loop1: bool = False):
        """Fused CUDA backbone path: combines residual additions, RMSNorm, and SwiGLU."""
        cfg = self.cfg
        T = h.shape[0]
        loop1_h = None
        for loop in range(cfg.n_loops):
            dev0 = self.phys_device(0)
            if h.device != dev0:
                h = h.to(dev0)
            x = cuda_ops.rmsnorm_f16(h, self.layers[0]["in"], cfg.eps)
            for i in range(cfg.n_layers):
                W = self.layers[i]
                dev = self.phys_device(i)
                if "qkv" in W:
                    qkv = self._lin(x, W["qkv"]).view(T, -1, cfg.head_dim)
                    q, k, v = qkv.split((cfg.n_heads, cfg.n_kv, cfg.n_kv), dim=1)
                else:
                    q = self._lin(x, W["q"]).view(T, cfg.n_heads, cfg.head_dim)
                    k = self._lin(x, W["k"]).view(T, cfg.n_kv, cfg.head_dim)
                    v = self._lin(x, W["v"]).view(T, cfg.n_kv, cfg.head_dim)
                a = cache.attend(loop * cfg.n_layers + i, q, k, v)
                o_out = self._lin(a, W["o"])
                x = cuda_ops.add_rmsnorm_f16(h, o_out, W["post"], cfg.eps)
                if "gate_up" in W and (cfg.inter & 1) == 0:
                    m = cuda_ops.silu_mul_packed(self._lin(x, W["gate_up"]))
                elif "gate_up" in W:
                    gate, up = self._lin(x, W["gate_up"]).chunk(2, dim=1)
                    m = F.silu(gate) * up
                else:
                    m = F.silu(self._lin(x, W["gate"])) * self._lin(x, W["up"])
                d_out = self._lin(m, W["down"])
                if i + 1 < cfg.n_layers:
                    next_dev = self.phys_device(i + 1)
                    if next_dev == dev:
                        x = cuda_ops.add_rmsnorm_f16(h, d_out, self.layers[i + 1]["in"], cfg.eps)
                    else:
                        h = (h + d_out.float()).to(next_dev)
                        x = cuda_ops.rmsnorm_f16(h, self.layers[i + 1]["in"], cfg.eps)
                else:
                    h = cuda_ops.add_rmsnorm_f32_inplace(h, d_out, self.norm[dev], cfg.eps)
            if return_loop1 and loop == 0:
                loop1_h = h.clone()
        return (h, loop1_h) if return_loop1 else h

    def _lm_logits(self, h: torch.Tensor, logits: str) -> torch.Tensor:
        hl = h[-1:] if logits == "last" else h
        hl = hl.to(self.devices[-1], self.dtype)
        return self._lin(hl, self.lm_head).float()

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, cache, logits: str = "last",
                capture=None) -> torch.Tensor | None:
        """capture: optional collection of cache-layer ids; the fp32 residual after each of them is stored in
        self.captured (all T rows). Return value is unchanged. Forces the unfused path."""
        cfg = self.cfg
        ids = ids.reshape(-1)
        cache.begin(ids)
        h = self.embed[ids.to(self.devices[0])].float()
        if capture is None and all(self._can_fuse(d) for d in self.devices):
            h = self._forward_fused(h, cache)
        else:
            for loop in range(cfg.n_loops):
                for i in range(cfg.n_layers):
                    h = self._layer(i, loop, h, cache)
                    cl = loop * cfg.n_layers + i
                    if capture is not None and cl in capture:
                        self.captured[cl] = h
                h = rmsnorm(h, self.norm[h.device], cfg.eps)  # official code: final norm after every loop
        cache.end()
        if logits == "none":
            return None
        return self._lm_logits(h, logits)

    @torch.no_grad()
    def forward_with_loop1(self, ids: torch.Tensor, cache, logits: str = "last"):
        """Diagnostic forward returning (loop2_logits, loop1_logits) to measure self-speculation agreement."""
        cfg = self.cfg
        ids = ids.reshape(-1)
        cache.begin(ids)
        if all(self._can_fuse(d) for d in self.devices):
            h = self.embed[ids.to(self.devices[0])].float()
            h, h1 = self._forward_fused(h, cache, return_loop1=True)
        else:
            h = self.embed[ids.to(self.devices[0])].float()
            h1 = None
            for loop in range(cfg.n_loops):
                for i in range(cfg.n_layers):
                    h = self._layer(i, loop, h, cache)
                h = rmsnorm(h, self.norm[h.device], cfg.eps)
                if loop == 0:
                    h1 = h.clone()
        cache.end()
        return self._lm_logits(h, logits), self._lm_logits(h1, logits)

    @torch.no_grad()
    def forward_graphed_step(self, tok_id_gpu: torch.Tensor, cache) -> torch.Tensor:
        """Graph-capturable T=1 body (caller handles cache.prepare_graph_step / commit_graph_step)."""
        h = self.embed[tok_id_gpu].float()
        h = self._forward_fused(h, cache)
        hl = h.to(self.devices[-1], self.dtype)
        return self._lin(hl, self.lm_head).argmax(dim=-1)
