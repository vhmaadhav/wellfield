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
    def __init__(self, cfg: NBConfig, dtype: torch.dtype, devices):
        self.cfg = cfg
        self.dtype = dtype
        self.devices = [torch.device(d) for d in devices]
        self.layers: list[dict] = [dict() for _ in range(cfg.n_layers)]
        self.norm: dict = {}  # device -> final norm weight (used after every loop)
        self.embed = None
        self.lm_head = None
        self.track_max = False
        self.max_abs = 0.0

    # placement -----------------------------------------------------------------------------------------------
    def phys_device(self, layer: int) -> torch.device:
        return self.devices[layer * len(self.devices) // self.cfg.n_layers]

    def layer_device(self, cache_layer: int) -> torch.device:
        return self.phys_device(cache_layer % self.cfg.n_layers)

    def _put(self, name: str, t: torch.Tensor) -> None:
        cfg = self.cfg
        if name == "model.embed_tokens.weight":
            self.embed = t.to(self.devices[0], self.dtype)
        elif name == "lm_head.weight":
            self.lm_head = t.to(self.devices[-1], self.dtype)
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
            dt = torch.float32 if short in ("in", "post") else self.dtype
            self.layers[i][short] = t.to(self.phys_device(i), dt)
        else:
            raise KeyError(f"unexpected weight {name}")
        del cfg

    def _check(self) -> None:
        assert self.embed is not None and self.lm_head is not None and self.norm
        for i, L in enumerate(self.layers):
            missing = set(_LAYER_KEYS) - set(L)
            assert not missing, f"layer {i} missing {missing}"

    @classmethod
    def from_pretrained(cls, path: str, dtype=torch.float16, devices=("cuda:0",)) -> "NBModel":
        from safetensors import safe_open
        m = cls(NBConfig.from_json(path), dtype, devices)
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        assert files, f"no safetensors in {path}"
        for f in files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for name in fh.keys():
                    m._put(name, fh.get_tensor(name))
        m._check()
        return m

    @classmethod
    def from_state_dict(cls, cfg: NBConfig, sd: dict, dtype=torch.float32, devices=("cpu",)) -> "NBModel":
        m = cls(cfg, dtype, devices)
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

    # forward ---------------------------------------------------------------------------------------------------
    def _layer(self, i: int, loop: int, h: torch.Tensor, cache) -> torch.Tensor:
        cfg, W = self.cfg, self.layers[i]
        dev = self.phys_device(i)
        h = h.to(dev)
        T = h.shape[0]
        x = rmsnorm(h, W["in"], cfg.eps).to(self.dtype)
        q = F.linear(x, W["q"]).view(T, cfg.n_heads, cfg.head_dim)
        k = F.linear(x, W["k"]).view(T, cfg.n_kv, cfg.head_dim)
        v = F.linear(x, W["v"]).view(T, cfg.n_kv, cfg.head_dim)
        a = cache.attend(loop * cfg.n_layers + i, q, k, v)  # [T, n_heads*head_dim], dtype
        h = h + F.linear(a, W["o"]).float()
        x = rmsnorm(h, W["post"], cfg.eps).to(self.dtype)
        m = F.silu(F.linear(x, W["gate"])) * F.linear(x, W["up"])
        h = h + F.linear(m, W["down"]).float()
        if self.track_max:
            self.max_abs = max(self.max_abs, float(h.abs().max()), float(m.abs().max()))
        return h

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, cache, logits: str = "last") -> torch.Tensor:
        cfg = self.cfg
        ids = ids.reshape(-1).to(self.devices[0])
        cache.begin(ids)
        h = self.embed[ids].float()
        for loop in range(cfg.n_loops):
            for i in range(cfg.n_layers):
                h = self._layer(i, loop, h, cache)
            h = rmsnorm(h, self.norm[h.device], cfg.eps)  # official code: final norm after every loop
        cache.end()
        hl = h[-1:] if logits == "last" else h
        hl = hl.to(self.devices[-1], self.dtype)
        return F.linear(hl, self.lm_head).float()
