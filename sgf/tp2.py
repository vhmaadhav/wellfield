"""2-GPU Tensor Parallelism (TP=2) for Nanbeige4.3-3B + SGF on Kaggle T4x2.

Shards Q/K/V heads (24Q/4KV per GPU), MLP intermediate (5376 per GPU), and lm_head vocab (half per GPU)
across two CUDA devices. Every SGF cache tier, RoPE, attention, and Ward merge runs 100% shard-locally
with half the heads per GPU. Only two small FP16 all-reduces ([T, 3072]) occur per layer.
"""
from __future__ import annotations

from dataclasses import replace
import glob
import os

import torch
import torch.nn.functional as F

from sgf import cuda_ops
from sgf.caches import FullKV, SGFField
from sgf.nb_model import NBConfig, NBModel, rmsnorm
from sgf.quant import W4Linear, W8Linear


def _all_reduce_sum(t0: torch.Tensor, t1: torch.Tensor, use_nccl: bool = True) -> None:
    """In-place sum across two CUDA devices: t0 = t1 = t0 + t1."""
    if use_nccl and hasattr(torch.cuda, "nccl"):
        try:
            torch.cuda.nccl.all_reduce([t0, t1])
            return
        except Exception:
            pass
    t0.add_(t1.to(t0.device))
    t1.copy_(t0)


class CacheTP2:
    """Pairs two shard-local caches (SGFField or FullKV) across the two TP ranks."""

    def __init__(self, c0, c1):
        self.shards = (c0, c1)

    def begin(self, ids):
        self.shards[0].begin(ids)
        self.shards[1].begin(ids)

    def end(self):
        self.shards[0].end()
        self.shards[1].end()

    @property
    def r(self) -> int:
        return getattr(self.shards[0], "r", 0)

    def set_recalled(self, ks_pair, vs_pair) -> None:
        self.shards[0].set_recalled(ks_pair[0], vs_pair[0])
        self.shards[1].set_recalled(ks_pair[1], vs_pair[1])

    def clear_recalled(self) -> None:
        self.shards[0].clear_recalled()
        self.shards[1].clear_recalled()

    def stats(self) -> dict:
        s0 = self.shards[0].stats()
        s1 = self.shards[1].stats()
        out = dict(s0)
        for k in ("resident_bytes", "allocated_bytes", "merge_rounds"):
            if k in s0 and k in s1:
                out[k] = s0[k] + s1[k]
        if "well_mass" in s0 and "well_mass" in s1:
            out["well_mass"] = torch.cat([s0["well_mass"], s1["well_mass"]], dim=-1)
        return out


class NBModelTP2:
    """Tensor-parallel 2-GPU Nanbeige4.3-3B model sharing the NBModel forward interface."""

    def __init__(self, cfg: NBConfig, dtype: torch.dtype = torch.float16, devices=("cuda:0", "cuda:1")):
        if len(devices) != 2:
            raise ValueError("NBModelTP2 requires exactly 2 CUDA devices")
        if cfg.n_kv % 2 != 0 or cfg.n_heads % 2 != 0 or cfg.inter % 2 != 0 or cfg.vocab % 2 != 0:
            raise ValueError("model dims must be divisible by 2 for TP=2")
        self.cfg = cfg
        self.shard_cfg = replace(cfg, n_heads=cfg.n_heads // 2, n_kv=cfg.n_kv // 2, inter=cfg.inter // 2)
        self.dtype = dtype
        self.devices = [torch.device(d) for d in devices]
        self.layers: list[tuple[dict, dict]] = [(dict(), dict()) for _ in range(cfg.n_layers)]
        self.norm: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)
        self.embed = None
        self.lm_head: tuple = (None, None)
        self.use_cuda_ops = False
        self.use_nccl = True
        self.quant_mode = "none"
        self._qscratch: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)

    def _put(self, name: str, t: torch.Tensor) -> None:
        d0, d1 = self.devices
        if name == "model.embed_tokens.weight":
            self.embed = t.to(d0, self.dtype)
        elif name == "lm_head.weight":
            half_v = self.cfg.vocab // 2
            self.lm_head = (t[:half_v].to(d0, self.dtype).contiguous(),
                            t[half_v:].to(d1, self.dtype).contiguous())
        elif name == "model.norm.weight":
            self.norm = (t.to(d0, torch.float32), t.to(d1, torch.float32))
        elif name.startswith("model.layers."):
            rest = name[len("model.layers."):]
            idx, key = rest.split(".", 1)
            i = int(idx)
            L0, L1 = self.layers[i]
            if key == "input_layernorm.weight":
                L0["in"], L1["in"] = t.to(d0, torch.float32), t.to(d1, torch.float32)
            elif key == "post_attention_layernorm.weight":
                L0["post"], L1["post"] = t.to(d0, torch.float32), t.to(d1, torch.float32)
            elif key in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                         "mlp.gate_proj.weight", "mlp.up_proj.weight"):
                short = key.split(".")[-2].replace("_proj", "")
                mid = t.shape[0] // 2
                L0[short] = t[:mid].to(d0, self.dtype).contiguous()
                L1[short] = t[mid:].to(d1, self.dtype).contiguous()
            elif key in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
                short = key.split(".")[-2].replace("_proj", "")
                mid = t.shape[1] // 2
                L0[short] = t[:, :mid].to(d0, self.dtype).contiguous()
                L1[short] = t[:, mid:].to(d1, self.dtype).contiguous()
            else:
                raise KeyError(f"unexpected weight {name}")
        else:
            raise KeyError(f"unexpected weight {name}")

    @classmethod
    def from_pretrained(cls, path: str, dtype=torch.float16, devices=("cuda:0", "cuda:1")) -> "NBModelTP2":
        from safetensors import safe_open
        m = cls(NBConfig.from_json(path), dtype, devices)
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        assert files, f"no safetensors in {path}"
        for f in files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for name in fh.keys():
                    m._put(name, fh.get_tensor(name))
        m.pack_projections()
        return m

    @classmethod
    def from_state_dict(cls, cfg: NBConfig, sd: dict, dtype=torch.float16, devices=("cuda:0", "cuda:1")) -> "NBModelTP2":
        m = cls(cfg, dtype, devices)
        for name, t in sd.items():
            m._put(name, t)
        m.pack_projections()
        return m

    @torch.no_grad()
    def pack_projections(self):
        for L0, L1 in self.layers:
            for W in (L0, L1):
                if "qkv" not in W:
                    W["qkv"] = torch.cat([W.pop(k) for k in ("q", "k", "v")])
                    W["gate_up"] = torch.cat([W.pop(k) for k in ("gate", "up")])

    @torch.no_grad()
    def quantize(self, mode: str = "w4a16_lm8"):
        if mode == "none":
            return
        valid = ("w4a16", "w4a16_lm8", "w4a16_lm16", "w4a16_hybrid", "w4a16_hybrid_lm8")
        if mode not in valid:
            raise ValueError(f"unknown quant mode {mode!r}")
        keep_fp16 = "hybrid" in mode
        self.pack_projections()
        max_elems = [0, 0]
        for L0, L1 in self.layers:
            for r, W in enumerate((L0, L1)):
                for key in ("qkv", "o", "gate_up", "down"):
                    t = W[key]
                    if isinstance(t, torch.Tensor):
                        max_elems[r] = max(max_elems[r], t.numel())
                        W[key] = W4Linear.from_fp16(t, keep_fp16=keep_fp16)
                        if not keep_fp16:
                            del t
        new_lm = []
        for r, t in enumerate(self.lm_head):
            if isinstance(t, torch.Tensor):
                if mode in ("w4a16", "w4a16_hybrid"):
                    t = W4Linear.from_fp16(t, keep_fp16=keep_fp16)
                elif mode in ("w4a16_lm8", "w4a16_hybrid_lm8"):
                    t = W8Linear.from_fp16(t)
            new_lm.append(t)
            max_elems[r] = max(max_elems[r], self.shard_cfg.inter * 2 * self.cfg.hidden)
        self.lm_head = tuple(new_lm)
        self._qscratch = tuple(torch.empty(1 if keep_fp16 else n, dtype=torch.float16, device=d)
                               for n, d in zip(max_elems, self.devices))
        self.quant_mode = mode
        torch.cuda.empty_cache()

    def make_sgf_cache(self, **kw) -> CacheTP2:
        d0, d1 = self.devices
        class _DevModel:
            def __init__(self, dev, dtype):
                self._dev, self.dtype = dev, dtype
            def layer_device(self, cl):
                return self._dev
        c0 = SGFField(self.shard_cfg, _DevModel(d0, self.dtype), **kw)
        c1 = SGFField(self.shard_cfg, _DevModel(d1, self.dtype), **kw)
        return CacheTP2(c0, c1)

    def make_full_cache(self, max_len: int, fast_kernels: bool = False) -> CacheTP2:
        d0, d1 = self.devices
        class _DevModel:
            def __init__(self, dev, dtype):
                self._dev, self.dtype = dev, dtype
            def layer_device(self, cl):
                return self._dev
        c0 = FullKV(self.shard_cfg, _DevModel(d0, self.dtype), max_len=max_len, fast_kernels=fast_kernels)
        c1 = FullKV(self.shard_cfg, _DevModel(d1, self.dtype), max_len=max_len, fast_kernels=fast_kernels)
        return CacheTP2(c0, c1)

    def _lin(self, r: int, x: torch.Tensor, w) -> torch.Tensor:
        if isinstance(w, (W4Linear, W8Linear)):
            return w.forward(x, self._qscratch[r])
        return F.linear(x, w)

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, cache: CacheTP2, logits: str = "last") -> torch.Tensor | int | None:
        cfg, scfg = self.cfg, self.shard_cfg
        d0, d1 = self.devices
        ids = ids.reshape(-1)
        T = int(ids.shape[0])
        cache.begin(ids)
        c0, c1 = cache.shards
        h0 = self.embed[ids.to(d0)].float()
        h1 = h0.to(d1)
        fused = (self.use_cuda_ops and self.dtype == torch.float16
                 and cuda_ops.extra_kernels(d0) is not None and cuda_ops.extra_kernels(d1) is not None)

        for loop in range(cfg.n_loops):
            if fused:
                x0 = cuda_ops.rmsnorm_f16(h0, self.layers[0][0]["in"], cfg.eps)
                x1 = cuda_ops.rmsnorm_f16(h1, self.layers[0][1]["in"], cfg.eps)
            for i in range(cfg.n_layers):
                W0, W1 = self.layers[i]
                cl = loop * cfg.n_layers + i
                with torch.cuda.device(d0):
                    if not fused:
                        x0 = rmsnorm(h0, W0["in"], cfg.eps).to(self.dtype)
                    qkv0 = self._lin(0, x0, W0["qkv"]).view(T, -1, cfg.head_dim)
                    q0, k0, v0 = qkv0.split((scfg.n_heads, scfg.n_kv, scfg.n_kv), dim=1)
                    a0 = c0.attend(cl, q0, k0, v0)
                    o0 = self._lin(0, a0, W0["o"])

                with torch.cuda.device(d1):
                    if not fused:
                        x1 = rmsnorm(h1, W1["in"], cfg.eps).to(self.dtype)
                    qkv1 = self._lin(1, x1, W1["qkv"]).view(T, -1, cfg.head_dim)
                    q1, k1, v1 = qkv1.split((scfg.n_heads, scfg.n_kv, scfg.n_kv), dim=1)
                    a1 = c1.attend(cl, q1, k1, v1)
                    o1 = self._lin(1, a1, W1["o"])

                _all_reduce_sum(o0, o1, self.use_nccl)

                if fused:
                    with torch.cuda.device(d0):
                        x0 = cuda_ops.add_rmsnorm_f16(h0, o0, W0["post"], cfg.eps)
                        m0 = cuda_ops.silu_mul_packed(self._lin(0, x0, W0["gate_up"]))
                        d0_out = self._lin(0, m0, W0["down"])
                    with torch.cuda.device(d1):
                        x1 = cuda_ops.add_rmsnorm_f16(h1, o1, W1["post"], cfg.eps)
                        m1 = cuda_ops.silu_mul_packed(self._lin(1, x1, W1["gate_up"]))
                        d1_out = self._lin(1, m1, W1["down"])
                else:
                    with torch.cuda.device(d0):
                        h0 = h0 + o0.float()
                        x0 = rmsnorm(h0, W0["post"], cfg.eps).to(self.dtype)
                        g0, u0 = self._lin(0, x0, W0["gate_up"]).chunk(2, dim=1)
                        d0_out = self._lin(0, F.silu(g0) * u0, W0["down"])
                    with torch.cuda.device(d1):
                        h1 = h1 + o1.float()
                        x1 = rmsnorm(h1, W1["post"], cfg.eps).to(self.dtype)
                        g1, u1 = self._lin(1, x1, W1["gate_up"]).chunk(2, dim=1)
                        d1_out = self._lin(1, F.silu(g1) * u1, W1["down"])

                _all_reduce_sum(d0_out, d1_out, self.use_nccl)

                if fused:
                    if i + 1 < cfg.n_layers:
                        x0 = cuda_ops.add_rmsnorm_f16(h0, d0_out, self.layers[i + 1][0]["in"], cfg.eps)
                        x1 = cuda_ops.add_rmsnorm_f16(h1, d1_out, self.layers[i + 1][1]["in"], cfg.eps)
                    else:
                        h0 = cuda_ops.add_rmsnorm_f32_inplace(h0, d0_out, self.norm[0], cfg.eps)
                        h1 = cuda_ops.add_rmsnorm_f32_inplace(h1, d1_out, self.norm[1], cfg.eps)
                else:
                    with torch.cuda.device(d0):
                        h0 = h0 + d0_out.float()
                    with torch.cuda.device(d1):
                        h1 = h1 + d1_out.float()
            if not fused:
                with torch.cuda.device(d0):
                    h0 = rmsnorm(h0, self.norm[0], cfg.eps)
                with torch.cuda.device(d1):
                    h1 = rmsnorm(h1, self.norm[1], cfg.eps)

        cache.end()
        if logits == "none":
            return None
        with torch.cuda.device(d0):
            hl0 = (h0[-1:] if logits in ("last", "argmax") else h0).to(self.dtype)
            lg0 = self._lin(0, hl0, self.lm_head[0])
        with torch.cuda.device(d1):
            hl1 = (h1[-1:] if logits in ("last", "argmax") else h1).to(self.dtype)
            lg1 = self._lin(1, hl1, self.lm_head[1])
        if logits == "argmax":
            v0, i0 = lg0[-1].max(dim=-1)
            v1, i1 = lg1[-1].max(dim=-1)
            if float(v1.item()) > float(v0.item()):
                return int(i1.item()) + self.cfg.vocab // 2
            return int(i0.item())
        return torch.cat([lg0.float(), lg1.to(d0).float()], dim=-1)
