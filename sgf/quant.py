"""High-bandwidth groupwise W4A16 / W8A16 quantization and CUDA GEMV/dequant kernels for Turing+ GPUs."""
from __future__ import annotations

from functools import lru_cache
import torch
import torch.nn.functional as F

GROUP_SIZE = 128

# Interleaved 4-bit nibble layout inside each uint32:
#   bits  0..3 : q0,  bits 16..19: q1
#   bits  4..7 : q2,  bits 20..23: q3
#   bits  8..11: q4,  bits 24..27: q5
#   bits 12..15: q6,  bits 28..31: q7
# So ((w >> shift) & 0x000F000F) | 0x64006400 gives exact IEEE-754 half2(1024 + q_even, 1024 + q_odd).

_W4_GEMV_BODY = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void accum_u32_w4(unsigned int p, const half2* sx2, float& pq, float& px) {
    const half2 bias = __halves2half2(__float2half(1024.f), __float2half(1024.f));
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned int h = ((p >> (k * 4)) & 0x000F000Fu) | 0x64006400u;
        half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&h), bias);
        float2 qf = __half22float2(q2);
        float2 xf = __half22float2(sx2[k]);
        pq = fmaf(qf.x, xf.x, fmaf(qf.y, xf.y, pq));
        px += xf.x + xf.y;
    }
}

__global__ void __NAME__(
    const half* __restrict__ x,
    const uint4* __restrict__ w4,
    const half* __restrict__ scale,
    const half* __restrict__ zero,
    half* __restrict__ y,
    int rows, int cols
) {
    __shared__ half s_x[__MAX_K__];
    int tid = threadIdx.x;
    int half_cols = cols >> 1;
    const half2* x2 = reinterpret_cast<const half2*>(x);
    half2* sx2_all = reinterpret_cast<half2*>(s_x);
    for (int i = tid; i < half_cols; i += 256) {
        sx2_all[i] = x2[i];
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    int u4_per_row = cols >> 5;   // 32 weights per uint4
    int groups = cols >> 7;       // 128 weights per group
    const uint4* wrow = w4 + (long long)row * u4_per_row;
    const half* srow = scale + (long long)row * groups;
    const half* zrow = zero + (long long)row * groups;

    float acc = 0.f;
    for (int u = lane; u < u4_per_row; u += 32) {
        uint4 pack = wrow[u];
        int g = u >> 2;
        const half2* bx = reinterpret_cast<const half2*>(s_x + (u << 5));
        float pq = 0.f, px = 0.f;
        accum_u32_w4(pack.x, bx, pq, px);
        accum_u32_w4(pack.y, bx + 4, pq, px);
        accum_u32_w4(pack.z, bx + 8, pq, px);
        accum_u32_w4(pack.w, bx + 12, pq, px);
        acc = fmaf(__half2float(srow[g]), pq, fmaf(__half2float(zrow[g]), px, acc));
    }
    for (int off = 16; off; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane == 0) y[row] = __float2half(acc);
}
"""

_W4_GEMV_4K = _W4_GEMV_BODY.replace("__NAME__", "gemv_w4_4k").replace("__MAX_K__", "4096")
_W4_GEMV_12K = _W4_GEMV_BODY.replace("__NAME__", "gemv_w4_12k").replace("__MAX_K__", "12288")

_W4_DEQUANT = r"""
#include <cuda_fp16.h>
__global__ void dequant_w4(
    const unsigned int* __restrict__ qw,
    const half* __restrict__ scale,
    const half* __restrict__ zero,
    half* __restrict__ out,
    int rows, int cols
) {
    int u32_per_row = cols >> 3;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)rows * u32_per_row;
    if (idx >= total) return;
    int row = (int)(idx / u32_per_row);
    int u = (int)(idx % u32_per_row);
    int g = u >> 4;  // 16 uint32s = 128 weights
    int groups = cols >> 7;
    half2 s2 = __half2half2(scale[(long long)row * groups + g]);
    half2 z2 = __half2half2(zero[(long long)row * groups + g]);
    const half2 bias = __halves2half2(__float2half(1024.f), __float2half(1024.f));
    unsigned int p = qw[idx];
    half2* dst = reinterpret_cast<half2*>(out + idx * 8);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned int h = ((p >> (k * 4)) & 0x000F000Fu) | 0x64006400u;
        half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&h), bias);
        dst[k] = __hfma2(q2, s2, z2);
    }
}
"""

_W8_GEMV_4K = r"""
#include <cuda_fp16.h>
__global__ void gemv_w8_4k(
    const half* __restrict__ x,
    const int4* __restrict__ w4,
    const half* __restrict__ scale,
    half* __restrict__ y,
    int rows, int cols
) {
    __shared__ half s_x[4096];
    int tid = threadIdx.x;
    int half_cols = cols >> 1;
    const half2* x2 = reinterpret_cast<const half2*>(x);
    half2* sx2_all = reinterpret_cast<half2*>(s_x);
    for (int i = tid; i < half_cols; i += 256) {
        sx2_all[i] = x2[i];
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    int i4_per_row = cols >> 4;   // 16 int8 weights per int4
    int groups = cols >> 7;       // 128 weights per group
    const int4* wrow = w4 + (long long)row * i4_per_row;
    const half* srow = scale + (long long)row * groups;

    float acc = 0.f;
    for (int u = lane; u < i4_per_row; u += 32) {
        int4 pack = wrow[u];
        const char4* b = reinterpret_cast<const char4*>(&pack);
        const half2* bx = reinterpret_cast<const half2*>(s_x + (u << 4));
        float partial = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            char4 v = b[k];
            float2 f0 = __half22float2(bx[k * 2]);
            float2 f1 = __half22float2(bx[k * 2 + 1]);
            partial = fmaf((float)v.x, f0.x, fmaf((float)v.y, f0.y, fmaf((float)v.z, f1.x, fmaf((float)v.w, f1.y, partial))));
        }
        acc = fmaf(__half2float(srow[u >> 3]), partial, acc);
    }
    for (int off = 16; off; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane == 0) y[row] = __float2half(acc);
}
"""

_W8_DEQUANT = r"""
#include <cuda_fp16.h>
__global__ void dequant_w8(
    const signed char* __restrict__ qw,
    const half* __restrict__ scale,
    half* __restrict__ out,
    int rows, int cols
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)rows * cols;
    if (idx >= total) return;
    int row = (int)(idx / cols);
    int col = (int)(idx % cols);
    int g = col >> 7;
    int groups = cols >> 7;
    out[idx] = __float2half((float)qw[idx] * __half2float(scale[(long long)row * groups + g]));
}
"""


@lru_cache(None)
def _quant_kernels(device):
    if device.type != "cuda" or torch.version.hip or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    specs = (
        (_W4_GEMV_4K, "gemv_w4_4k"),
        (_W4_GEMV_12K, "gemv_w4_12k"),
        (_W4_DEQUANT, "dequant_w4"),
        (_W8_GEMV_4K, "gemv_w8_4k"),
        (_W8_DEQUANT, "dequant_w8"),
    )
    with torch.cuda.device(device):
        return {name: torch.cuda._compile_kernel(src, name) for src, name in specs}


def _pack_w4_interleaved(q: torch.Tensor) -> torch.Tensor:
    """Pack uint8/int32 tensor [rows, cols] with values in 0..15 into [rows, cols // 8] int32."""
    rows, cols = q.shape
    q8 = q.view(rows, cols // 8, 8).to(torch.int32)
    packed = (
        q8[:, :, 0]
        | (q8[:, :, 2] << 4)
        | (q8[:, :, 4] << 8)
        | (q8[:, :, 6] << 12)
        | (q8[:, :, 1] << 16)
        | (q8[:, :, 3] << 20)
        | (q8[:, :, 5] << 24)
        | (q8[:, :, 7] << 28)
    )
    return packed.contiguous()


class W4Linear:
    """Asymmetric groupwise 4-bit (group=128) weight-only linear layer."""

    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, rows: int, cols: int,
                 fp16_weight: torch.Tensor | None = None):
        self.qweight = qweight
        self.scale = scale
        self.zero = zero
        self.rows = rows
        self.cols = cols
        self.device = qweight.device
        self.fp16_weight = fp16_weight

    @classmethod
    @torch.no_grad()
    def from_fp16(cls, weight: torch.Tensor, chunk_rows: int = 4096, keep_fp16: bool = False) -> "W4Linear":
        rows, cols = weight.shape
        if cols % GROUP_SIZE != 0:
            raise ValueError(f"W4Linear requires cols % {GROUP_SIZE} == 0, got {cols}")
        dev = weight.device
        groups = cols // GROUP_SIZE
        qweight = torch.empty((rows, cols // 8), dtype=torch.int32, device=dev)
        scale = torch.empty((rows, groups), dtype=torch.float16, device=dev)
        zero = torch.empty((rows, groups), dtype=torch.float16, device=dev)
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            w = weight[start:end].float().view(end - start, groups, GROUP_SIZE)
            w_min = w.amin(dim=-1)
            w_max = w.amax(dim=-1)
            sc = ((w_max - w_min) / 15.0).clamp_min_(1e-8)
            q = ((w - w_min.unsqueeze(-1)) / sc.unsqueeze(-1)).round_().clamp_(0, 15).view(end - start, cols)
            qweight[start:end].copy_(_pack_w4_interleaved(q))
            scale[start:end].copy_(sc.half())
            zero[start:end].copy_(w_min.half())
        return cls(qweight, scale, zero, rows, cols, fp16_weight=weight if keep_fp16 else None)

    def dequant_into(self, buf: torch.Tensor) -> torch.Tensor:
        out = buf[: self.rows * self.cols].view(self.rows, self.cols)
        qk = _quant_kernels(self.device)
        if qk is not None:
            total = self.rows * (self.cols // 8)
            with torch.cuda.device(self.device):
                qk["dequant_w4"](
                    grid=((total + 255) // 256, 1, 1), block=(256, 1, 1),
                    args=[self.qweight, self.scale, self.zero, out, self.rows, self.cols],
                )
            return out
        # Portable fallback
        p = self.qweight
        parts = [
            (p & 0xF), ((p >> 16) & 0xF),
            ((p >> 4) & 0xF), ((p >> 20) & 0xF),
            ((p >> 8) & 0xF), ((p >> 24) & 0xF),
            ((p >> 12) & 0xF), ((p >> 28) & 0xF),
        ]
        q = torch.stack(parts, dim=-1).view(self.rows, self.cols // GROUP_SIZE, GROUP_SIZE).float()
        w = q * self.scale.float().unsqueeze(-1) + self.zero.float().unsqueeze(-1)
        out.copy_(w.view(self.rows, self.cols).half())
        return out

    def forward(self, x: torch.Tensor, scratch: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        T = x.shape[0]
        qk = _quant_kernels(self.device) if (x.is_cuda and x.dtype == torch.float16) else None
        if T == 1 and qk is not None and self.cols <= 12288:
            if out is None:
                out = torch.empty((1, self.rows), dtype=torch.float16, device=self.device)
            kname = "gemv_w4_4k" if self.cols <= 4096 else "gemv_w4_12k"
            with torch.cuda.device(self.device):
                qk[kname](
                    grid=((self.rows + 7) // 8, 1, 1), block=(256, 1, 1),
                    args=[x.contiguous(), self.qweight, self.scale, self.zero, out, self.rows, self.cols],
                )
            return out
        if self.fp16_weight is not None:
            res = F.linear(x, self.fp16_weight)
            if out is not None:
                out.copy_(res)
                return out
            return res
        if T > 1 and self.rows * self.cols > scratch.numel():
            parts = []
            step = max(1, scratch.numel() // self.cols)
            for s in range(0, self.rows, step):
                e = min(s + step, self.rows)
                sub = W4Linear(self.qweight[s:e], self.scale[s:e], self.zero[s:e], e - s, self.cols)
                parts.append(F.linear(x, sub.dequant_into(scratch)))
            res = torch.cat(parts, dim=-1)
            if out is not None:
                out.copy_(res)
                return out
            return res
        w = self.dequant_into(scratch)
        res = F.linear(x, w)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def nbytes(self) -> int:
        return self.qweight.numel() * 4 + self.scale.numel() * 2 + self.zero.numel() * 2


class W8Linear:
    """Symmetric groupwise 8-bit (group=128) weight-only linear layer (for lm_head)."""

    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, rows: int, cols: int):
        self.qweight = qweight
        self.scale = scale
        self.rows = rows
        self.cols = cols
        self.device = qweight.device

    @classmethod
    @torch.no_grad()
    def from_fp16(cls, weight: torch.Tensor, chunk_rows: int = 8192) -> "W8Linear":
        rows, cols = weight.shape
        if cols % GROUP_SIZE != 0:
            raise ValueError(f"W8Linear requires cols % {GROUP_SIZE} == 0, got {cols}")
        dev = weight.device
        groups = cols // GROUP_SIZE
        qweight = torch.empty((rows, cols), dtype=torch.int8, device=dev)
        scale = torch.empty((rows, groups), dtype=torch.float16, device=dev)
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            w = weight[start:end].float().view(end - start, groups, GROUP_SIZE)
            sc = (w.abs().amax(dim=-1) / 127.0).clamp_min_(1e-8)
            q = (w / sc.unsqueeze(-1)).round_().clamp_(-127, 127).to(torch.int8).view(end - start, cols)
            qweight[start:end].copy_(q)
            scale[start:end].copy_(sc.half())
        return cls(qweight, scale, rows, cols)

    def dequant_into(self, buf: torch.Tensor) -> torch.Tensor:
        out = buf[: self.rows * self.cols].view(self.rows, self.cols)
        qk = _quant_kernels(self.device)
        if qk is not None:
            total = self.rows * self.cols
            with torch.cuda.device(self.device):
                qk["dequant_w8"](
                    grid=((total + 255) // 256, 1, 1), block=(256, 1, 1),
                    args=[self.qweight, self.scale, out, self.rows, self.cols],
                )
            return out
        w = self.qweight.view(self.rows, self.cols // GROUP_SIZE, GROUP_SIZE).float() * self.scale.float().unsqueeze(-1)
        out.copy_(w.view(self.rows, self.cols).half())
        return out

    def forward(self, x: torch.Tensor, scratch: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        T = x.shape[0]
        qk = _quant_kernels(self.device) if (x.is_cuda and x.dtype == torch.float16) else None
        if T == 1 and qk is not None and self.cols <= 4096:
            if out is None:
                out = torch.empty((1, self.rows), dtype=torch.float16, device=self.device)
            with torch.cuda.device(self.device):
                qk["gemv_w8_4k"](
                    grid=((self.rows + 7) // 8, 1, 1), block=(256, 1, 1),
                    args=[x.contiguous(), self.qweight, self.scale, out, self.rows, self.cols],
                )
            return out
        # Chunked dequant for huge matrices like lm_head when T > 1
        if T > 1 and self.rows * self.cols > scratch.numel():
            parts = []
            step = max(1, scratch.numel() // self.cols)
            for s in range(0, self.rows, step):
                e = min(s + step, self.rows)
                sub = W8Linear(self.qweight[s:e], self.scale[s:e], e - s, self.cols)
                parts.append(F.linear(x, sub.dequant_into(scratch)))
            res = torch.cat(parts, dim=-1)
            if out is not None:
                out.copy_(res)
                return out
            return res
        w = self.dequant_into(scratch)
        res = F.linear(x, w)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def nbytes(self) -> int:
        return self.qweight.numel() + self.scale.numel() * 2
