"""Batch 1..8 linear layers for FastNB decode: our skinny GEMV kernels with torch fallbacks.

    gemv_f16(x [T, K] fp16, W [N, K] fp16)                 -> [T, N] (dtype of x)
    gemv_i8(x [T, K] fp16, q [N, K] int8, s [N, K/G] fp32)  -> [T, N] (dtype of x)   W ~= q * s, group G inputs

On CUDA, kernels/skinny_gemm.cu (same file and call conventions as InklingLoop engine/runtime/kernel_engine.py) is
JIT-built once by build(). Everything else (CPU, T > 8, kernel not built) runs torch: dequantise + F.linear, in fp32
on CPU and in x's dtype on GPU. The .cu path: $SGF_SKINNY_CU, else <repo>/kernels/skinny_gemm.cu.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

MAX_T = 8
FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DECL = ("torch::Tensor skinny_linear(torch::Tensor x, torch::Tensor w);\n"
         "torch::Tensor skinny_linear_i8(torch::Tensor x, torch::Tensor q, torch::Tensor s);\n"
         "torch::Tensor skinny_linear_fp8(torch::Tensor x, torch::Tensor q, torch::Tensor s);")
_EXT = None
_SCALED_MM_CACHE: dict[tuple, torch.dtype | None] = {}


def cu_path() -> str:
    return os.environ.get("SGF_SKINNY_CU") or os.path.join(_ROOT, "kernels", "skinny_gemm.cu")


def build(arch: str | None = None):
    """JIT-build the kernel on the current CUDA device (once). Returns the extension, or None without CUDA.
    A build failure raises: a benchmark must not silently measure the torch fallback."""
    global _EXT
    if _EXT is not None or not torch.cuda.is_available():
        return _EXT
    from torch.utils.cpp_extension import load_inline
    src = open(cu_path(), encoding="utf-8").read()
    if arch is None:
        cap = torch.cuda.get_device_capability()
        arch = f"sm_{cap[0]}{cap[1]}"
    cflags = ["-O3", f"-arch={arch}"]
    cpp_cflags = None
    if os.name == "nt":
        cflags.extend(["--allow-unsupported-compiler", "-Xcompiler=/Zc:preprocessor"])
        cpp_cflags = ["/Zc:preprocessor"]
    _EXT = load_inline(name=f"sgf_skinny_ext_{arch}", cpp_sources=[_DECL], cuda_sources=[src],
                       functions=["skinny_linear", "skinny_linear_i8", "skinny_linear_fp8"],
                       extra_cflags=cpp_cflags, extra_cuda_cflags=cflags, verbose=False)
    return _EXT


def built() -> bool:
    return _EXT is not None


# ------------------------------------------------------------------ int8 weights (symmetric, per row and group) ----

def quant_i8(w: torch.Tensor, group: int = 128, chunk_rows: int = 8192):
    """w [N, K] -> (q int8 [N, K], s fp32 [N, K // group]) on w's device, in row chunks (no full fp32 copy)."""
    N, K = w.shape
    g = group if K % group == 0 else K  # as InklingLoop kernel_engine.quant_i8: one group per row if K is short
    q = torch.empty((N, K), dtype=torch.int8, device=w.device)
    s = torch.empty((N, K // g), dtype=torch.float32, device=w.device)
    for r0 in range(0, N, chunk_rows):
        wf = w[r0:r0 + chunk_rows].float().view(-1, K // g, g)
        sc = wf.abs().amax(-1).clamp(min=1e-12) / 127.0
        q[r0:r0 + chunk_rows] = torch.round(wf / sc[..., None]).clamp(-127, 127).to(torch.int8).view(-1, K)
        s[r0:r0 + chunk_rows] = sc
    return q, s


def dequant_i8(q: torch.Tensor, s: torch.Tensor, dtype=torch.float16, chunk_rows: int = 8192) -> torch.Tensor:
    N, K = q.shape
    g = K // s.shape[1]
    out = torch.empty((N, K), dtype=dtype, device=q.device)
    for r0 in range(0, N, chunk_rows):
        out[r0:r0 + chunk_rows] = (q[r0:r0 + chunk_rows].float().view(-1, K // g, g)
                                   * s[r0:r0 + chunk_rows, :, None]).view(-1, K).to(dtype)
    return out


# ------------------------------------------------------------------ fp8 E4M3 weights (per-row or per-group) --------

def quant_fp8(w: torch.Tensor, group: int | None = None, chunk_rows: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """w [N, K] -> (q float8_e4m3fn [N, K], s fp32 [N, K // g]) on w's device, in row chunks."""
    N, K = w.shape
    g = K if group is None else (group if K % group == 0 else K)
    q = torch.empty((N, K), dtype=FP8_DTYPE, device=w.device)
    s = torch.empty((N, K // g), dtype=torch.float32, device=w.device)
    for r0 in range(0, N, chunk_rows):
        wf = w[r0:r0 + chunk_rows].float().view(-1, K // g, g)
        sc = wf.abs().amax(-1).clamp(min=1e-12) / FP8_MAX
        q[r0:r0 + chunk_rows] = (wf / sc[..., None]).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE).view(-1, K)
        s[r0:r0 + chunk_rows] = sc
    return q, s


def dequant_fp8(q: torch.Tensor, s: torch.Tensor, dtype=torch.float16, chunk_rows: int = 8192) -> torch.Tensor:
    N, K = q.shape
    g = K // s.shape[1]
    out = torch.empty((N, K), dtype=dtype, device=q.device)
    for r0 in range(0, N, chunk_rows):
        out[r0:r0 + chunk_rows] = (q[r0:r0 + chunk_rows].float().view(-1, K // g, g)
                                   * s[r0:r0 + chunk_rows, :, None]).view(-1, K).to(dtype)
    return out


def _probe_scaled_mm(device: torch.device) -> torch.dtype | None:
    """Probe whether torch._scaled_mm supports FP8 E4M3 row-wise Tensor Core GEMM on `device`."""
    dev = torch.device(device)
    if dev.type != "cuda" or not hasattr(torch, "_scaled_mm"):
        return None
    key = (dev.type, dev.index if dev.index is not None else torch.cuda.current_device())
    if key in _SCALED_MM_CACHE:
        return _SCALED_MM_CACHE[key]
    found = None
    try:
        g = torch.Generator(device="cpu").manual_seed(0)
        x = (torch.randn(16, 128, generator=g) * 0.5).to(device=dev, dtype=torch.float16)
        w = (torch.randn(128, 128, generator=g) * 0.1).to(device=dev, dtype=torch.float16)
        xq, xs = quant_fp8(x)
        wq, ws = quant_fp8(w)
        ref = F.linear(xq.float() * xs, wq.float() * ws)
        for dt in (torch.float16, torch.bfloat16):
            try:
                y = torch._scaled_mm(xq, wq.t(), scale_a=xs, scale_b=ws.t(), out_dtype=dt, use_fast_accum=True)
                if torch.isfinite(y).all() and (y.float() - ref).abs().max().item() < 0.25:
                    found = dt
                    break
            except Exception:
                continue
    except Exception:
        found = None
    _SCALED_MM_CACHE[key] = found
    return found


def scaled_mm_mode(device: torch.device) -> str:
    dt = _probe_scaled_mm(device)
    return "none" if dt is None else str(dt).replace("torch.", "")


# ------------------------------------------------------------------------------------------------ GEMV / linear ops --

def gemv_f16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    T = x.shape[0]
    if _EXT is not None and x.is_cuda and T <= MAX_T and x.dtype == torch.float16 and w.dtype == torch.float16:
        return _EXT.skinny_linear(x.contiguous(), w.contiguous())
    cdt = x.dtype if x.is_cuda else torch.float32
    return F.linear(x.to(cdt), w.to(cdt)).to(x.dtype)


def gemv_i8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    T = x.shape[0]
    if _EXT is not None and x.is_cuda and T <= MAX_T and x.dtype == torch.float16:
        return _EXT.skinny_linear_i8(x.contiguous(), q.contiguous(), s.contiguous())
    cdt = x.dtype if x.is_cuda else torch.float32
    return F.linear(x.to(cdt), dequant_i8(q, s, dtype=cdt)).to(x.dtype)


def linear_fp8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    T = x.shape[0]
    if _EXT is not None and x.is_cuda and T <= MAX_T and x.dtype == torch.float16:
        return _EXT.skinny_linear_fp8(x.contiguous(), q.contiguous(), s.contiguous())
    if x.is_cuda and s.shape[1] == 1 and T >= 16:
        out_dt = _probe_scaled_mm(x.device)
        if out_dt is not None:
            pad = (-T) % 16
            xp = F.pad(x, (0, 0, 0, pad)) if pad else x
            xf = xp.float()
            xs = xf.abs().amax(-1, keepdim=True).clamp(min=1e-12) / FP8_MAX
            xq = (xf / xs).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            y = torch._scaled_mm(xq, q.t(), scale_a=xs, scale_b=s.t(), out_dtype=out_dt, use_fast_accum=True)
            return y[:T].to(x.dtype)
    cdt = x.dtype if x.is_cuda else torch.float32
    return F.linear(x.to(cdt), dequant_fp8(q, s, dtype=cdt)).to(x.dtype)


def gemv_fp8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return linear_fp8(x, q, s)
