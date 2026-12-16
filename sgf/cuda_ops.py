"""Optional NVRTC kernels for Nanbeige and the fixed-size SGF field. The portable path needs only torch."""
from functools import lru_cache
import math
import warnings

import torch


# ---------------------------------------------------------------------------
# Exact FP32 Ward reduction & RoPE (preserve bit-exact compatibility with tests)
# ---------------------------------------------------------------------------

# One warp per row. Preserve fp32 Ward arithmetic, including round-to-nearest division,
# and torch.min's first-index tie break. Avoid all quadratic temporaries except the GEMM.
_WARD = r"""
__global__ void ward(const float* dot, const float* sq, const float* mass,
                     float* cost, long long* nn, int n, int h) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= h * n) return;
    int lane = threadIdx.x % 32, i = row % n, base = row - i;
    float best = __int_as_float(0x7f800000);
    int idx = n;
    for (int j = lane; j < n; j += 32) {
        float d = fmaxf(0.f, (sq[row] + sq[base+j]) - 2.f * dot[row*n+j]);
        float a = mass[row], b = mass[base+j];
        float c = d * ((a*b) / (a+b));
        if (j != i && c < best) { best = c; idx = j; }
    }
    for (int offset = 16; offset; offset /= 2) {
        float c = __shfl_down_sync(0xffffffff, best, offset);
        int j = __shfl_down_sync(0xffffffff, idx, offset);
        if (c < best || (c == best && j < idx)) { best = c; idx = j; }
    }
    if (!lane) { cost[row] = best; nn[row] = idx < n ? idx : i; }
}
"""

# Same warp-reduced Ward min-cost reading FP16 Gram matrix produced by Tensor Cores.
_WARD_FP16 = r"""
#include <cuda_fp16.h>
__global__ void ward_fp16(const half* __restrict__ dot, const float* __restrict__ sq,
                          const float* __restrict__ mass,
                          float* __restrict__ cost, long long* __restrict__ nn,
                          int n, int n_pad, int h, double freq_exp_d) {
    float freq_exp = (float)freq_exp_d;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= h * n) return;
    int lane = threadIdx.x & 31;
    int head = row / n;
    int i = row - head * n;
    int base = head * n;
    float best = __int_as_float(0x7f800000);
    int idx = n;
    float sq_i = sq[row];
    float a = mass[row];
    const half* __restrict__ dot_row = dot + ((long long)head * n_pad + i) * n_pad;
    const float* __restrict__ sq_b = sq + base;
    const float* __restrict__ m_b = mass + base;
    #pragma unroll 4
    for (int j = lane; j < n; j += 32) {
        float d = fmaxf(0.f, (sq_i + sq_b[j]) - 2.f * __half2float(dot_row[j]));
        float b = m_b[j];
        float c = d * (a * b * __fdividef(1.f, a + b));
        if (freq_exp != 0.f) c *= __powf(fmaxf(a, b), freq_exp);
        if (j != i && c < best) { best = c; idx = j; }
    }
    for (int offset = 16; offset; offset >>= 1) {
        float c = __shfl_down_sync(0xffffffff, best, offset);
        int j = __shfl_down_sync(0xffffffff, idx, offset);
        if (c < best || (c == best && j < idx)) { best = c; idx = j; }
    }
    if (!lane) { cost[row] = best; nn[row] = idx < n ? idx : i; }
}
"""

# K followed by Q within each KV group. Each thread rotates a pair of half-vector
# coordinates. Keep angle calculation and products in fp32, just like caches.rope.
_ROPE = r"""
#include <cuda_fp16.h>
__global__ void rotate(const half* x, const float* pos, const float* inv,
                       half* out, int pairs, int half_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int row = i / half_dim, col = i % half_dim, off = i + row * half_dim;
    float s, c;
    sincosf(pos[row] * inv[col], &s, &c);
    float a = __half2float(x[off]), b = __half2float(x[off+half_dim]);
    out[off] = __float2half(a*c - b*s);
    out[off+half_dim] = __float2half(b*c + a*s);
}
"""

# ---------------------------------------------------------------------------
# Fused backbone kernels: RMSNorm, Residual+RMSNorm, SwiGLU (packed gate|up)
# ---------------------------------------------------------------------------

_RMSNORM_F16 = r"""
#include <cuda_fp16.h>
__global__ void rmsnorm_f32_to_f16(const float* __restrict__ h, const float* __restrict__ w,
                                   half* __restrict__ out, int H, double eps_d) {
    float eps = (float)eps_d;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* hr = h + (long long)row * H;
    half* orow = out + (long long)row * H;
    __shared__ float smem[8];

    float sq = 0.f;
    if ((H & 3) == 0 && H <= 4096) {
        int H4 = H >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(hr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4 reg[4];
        int cnt = 0;
        for (int i = tid; i < H4; i += 256) {
            float4 v = h4[i];
            reg[cnt++] = v;
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (int off = 16; off; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float s = smem[tid];
            for (int off = 4; off; off >>= 1) s += __shfl_down_sync(0xff, s, off);
            if (tid == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];
        half2* o2 = reinterpret_cast<half2*>(orow);
        cnt = 0;
        for (int i = tid; i < H4; i += 256) {
            float4 v = reg[cnt++];
            float4 wt = w4[i];
            o2[i * 2] = __floats2half2_rn(wt.x * (v.x * inv), wt.y * (v.y * inv));
            o2[i * 2 + 1] = __floats2half2_rn(wt.z * (v.z * inv), wt.w * (v.w * inv));
        }
    } else {
        for (int i = tid; i < H; i += 256) { float v = hr[i]; sq += v * v; }
        for (int off = 16; off; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float s = smem[tid];
            for (int off = 4; off; off >>= 1) s += __shfl_down_sync(0xff, s, off);
            if (tid == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];
        for (int i = tid; i < H; i += 256) {
            orow[i] = __float2half(w[i] * (hr[i] * inv));
        }
    }
}
"""

_ADD_RMSNORM_F16 = r"""
#include <cuda_fp16.h>
__global__ void add_rmsnorm_f32_to_f16(float* __restrict__ h, const half* __restrict__ delta,
                                       const float* __restrict__ w, half* __restrict__ out,
                                       int H, double eps_d) {
    float eps = (float)eps_d;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float* hr = h + (long long)row * H;
    const half* dr = delta + (long long)row * H;
    half* orow = out + (long long)row * H;
    __shared__ float smem[8];

    float sq = 0.f;
    if ((H & 3) == 0 && H <= 4096) {
        int H4 = H >> 2;
        float4* h4 = reinterpret_cast<float4*>(hr);
        const half2* d2 = reinterpret_cast<const half2*>(dr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4 reg[4];
        int cnt = 0;
        for (int i = tid; i < H4; i += 256) {
            float4 v = h4[i];
            float2 a = __half22float2(d2[i * 2]);
            float2 b = __half22float2(d2[i * 2 + 1]);
            v.x += a.x; v.y += a.y; v.z += b.x; v.w += b.y;
            h4[i] = v;
            reg[cnt++] = v;
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (int off = 16; off; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float s = smem[tid];
            for (int off = 4; off; off >>= 1) s += __shfl_down_sync(0xff, s, off);
            if (tid == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];
        half2* o2 = reinterpret_cast<half2*>(orow);
        cnt = 0;
        for (int i = tid; i < H4; i += 256) {
            float4 v = reg[cnt++];
            float4 wt = w4[i];
            o2[i * 2] = __floats2half2_rn(wt.x * (v.x * inv), wt.y * (v.y * inv));
            o2[i * 2 + 1] = __floats2half2_rn(wt.z * (v.z * inv), wt.w * (v.w * inv));
        }
    } else {
        for (int i = tid; i < H; i += 256) {
            float v = hr[i] + __half2float(dr[i]);
            hr[i] = v;
            sq += v * v;
        }
        for (int off = 16; off; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float s = smem[tid];
            for (int off = 4; off; off >>= 1) s += __shfl_down_sync(0xff, s, off);
            if (tid == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];
        for (int i = tid; i < H; i += 256) {
            orow[i] = __float2half(w[i] * (hr[i] * inv));
        }
    }
}
"""

_ADD_RMSNORM_F32 = r"""
#include <cuda_fp16.h>
__global__ void add_rmsnorm_f32_to_f32(float* __restrict__ h, const half* __restrict__ delta,
                                       const float* __restrict__ w, int H, double eps_d) {
    float eps = (float)eps_d;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float* hr = h + (long long)row * H;
    const half* dr = delta + (long long)row * H;
    __shared__ float smem[8];

    float sq = 0.f;
    if ((H & 3) == 0 && H <= 4096) {
        int H4 = H >> 2;
        float4* h4 = reinterpret_cast<float4*>(hr);
        const half2* d2 = reinterpret_cast<const half2*>(dr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4 reg[4];
        int cnt = 0;
        for (int i = tid; i < H4; i += 256) {
            float4 v = h4[i];
            float2 a = __half22float2(d2[i * 2]);
            float2 b = __half22float2(d2[i * 2 + 1]);
            v.x += a.x; v.y += a.y; v.z += b.x; v.w += b.y;
            reg[cnt++] = v;
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (int off = 16; off; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float s = smem[tid];
            for (int off = 4; off; off >>= 1) s += __shfl_down_sync(0xff, s, off);
            if (tid == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];
        cnt = 0;
        for (int i = tid; i < H4; i += 256) {
            float4 v = reg[cnt++];
            float4 wt = w4[i];
            h4[i] = make_float4(wt.x * (v.x * inv), wt.y * (v.y * inv),
                                wt.z * (v.z * inv), wt.w * (v.w * inv));
        }
    } else {
        for (int i = tid; i < H; i += 256) {
            float v = hr[i] + __half2float(dr[i]);
            hr[i] = v;
            sq += v * v;
        }
        for (int off = 16; off; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float s = smem[tid];
            for (int off = 4; off; off >>= 1) s += __shfl_down_sync(0xff, s, off);
            if (tid == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];
        for (int i = tid; i < H; i += 256) {
            hr[i] = w[i] * (hr[i] * inv);
        }
    }
}
"""

_SILU_MUL = r"""
#include <cuda_fp16.h>
__global__ void silu_mul_packed(const half* __restrict__ gu, half* __restrict__ out,
                                int T, int inter) {
    int half_inter = inter >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * half_inter;
    if (idx >= total) return;
    int row = idx / half_inter;
    int col = idx % half_inter;
    const half2* g2 = reinterpret_cast<const half2*>(gu + (long long)row * (inter * 2));
    const half2* u2 = reinterpret_cast<const half2*>(gu + (long long)row * (inter * 2) + inter);
    half2* o2 = reinterpret_cast<half2*>(out + (long long)row * inter);
    float2 g = __half22float2(g2[col]);
    float2 u = __half22float2(u2[col]);
    float y0 = (g.x / (1.f + expf(-g.x))) * u.x;
    float y1 = (g.y / (1.f + expf(-g.y))) * u.y;
    o2[col] = __floats2half2_rn(y0, y1);
}
"""

# ---------------------------------------------------------------------------
# Fused T=1 SGF Decode Attention (Split-K FlashDecoding directly over tiers)
# Supports CUDA graphs: reads dynamic nf / q_pos / rec_start from device meta!
# ---------------------------------------------------------------------------

_WRITE_FIFO_KV = r"""
#include <cuda_fp16.h>
__global__ void write_fifo_kv(const half* __restrict__ k_in, const half* __restrict__ v_in,
                              half* __restrict__ fk, half* __restrict__ fv,
                              const int* __restrict__ meta_i, int nkv, int cap_f, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nkv * d;
    if (idx >= total) return;
    int h = idx / d;
    int c = idx % d;
    int pos_idx = meta_i[0] - 1;  // meta_i[0] == nf
    long long dst = ((long long)h * cap_f + pos_idx) * d + c;
    fk[dst] = k_in[idx];
    fv[dst] = v_in[idx];
}
"""

_SGF_DECODE_S1 = r"""
#include <cuda_fp16.h>
__global__ void sgf_decode_s1(
    const half* __restrict__ q_pre,
    const half* __restrict__ ak, const half* __restrict__ av, int a_tot, int cap_a,
    const float* __restrict__ wk, const float* __restrict__ wv,
    const float* __restrict__ wpos, const float* __restrict__ wbias, int n, int cap_w, int has_bias,
    const half* __restrict__ rk, const half* __restrict__ rv, int r, int cap_r,
    const half* __restrict__ fk, const half* __restrict__ fv, const float* __restrict__ fpos, int cap_f,
    const float* __restrict__ inv,
    const int* __restrict__ meta_i,    // [0]=nf
    const float* __restrict__ meta_f,  // [0]=q_pos, [1]=rec_start, [2]=recall_boost
    double scale_d,
    float* __restrict__ part_o,        // [nkv, num_splits, rep, d]
    float* __restrict__ part_ml,       // [nkv, num_splits, rep, 2]
    int nkv, int rep, int d, int num_splits
) {
    float scale = (float)scale_d;
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int p = threadIdx.x;  // 0..63
    int half_dim = d >> 1;
    bool active = (p < half_dim);

    int nf = meta_i[0];
    float q_pos = meta_f[0];
    float rec_start = meta_f[1];
    float rec_boost = meta_f[2];
    int N = a_tot + n + r + nf;
    int chunk = (N + num_splits - 1) / num_splits;
    int j0 = sp * chunk;
    int j1 = j0 + chunk;
    if (j1 > N) j1 = N;

    int ml_base = ((h * num_splits + sp) * rep) * 2;
    if (j0 >= j1) {
        if (p < rep) {
            part_ml[ml_base + p * 2] = -3.402823466e38f;
            part_ml[ml_base + p * 2 + 1] = 0.f;
        }
        return;
    }

    float inv_p = active ? inv[p] : 0.f;
    float sq, cq;
    sincosf(q_pos * inv_p, &sq, &cq);

    float qr0[8], qr1[8], o0[8], o1[8], m[8], l[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g < rep && active) {
            int qoff = (h * rep + g) * d + p;
            float qa = __half2float(q_pre[qoff]);
            float qb = __half2float(q_pre[qoff + half_dim]);
            qr0[g] = qa * cq - qb * sq;
            qr1[g] = qb * cq + qa * sq;
        } else {
            qr0[g] = 0.f;
            qr1[g] = 0.f;
        }
        o0[g] = 0.f;
        o1[g] = 0.f;
        m[g] = -3.402823466e38f;
        l[g] = 0.f;
    }

    __shared__ float smem[2][2][8];  // double-buffered [buf][warp][g], only used when blockDim.x > 32
    int warp = p >> 5;
    int lane = p & 31;
    int buf = 0;

    #define FAST_SINCOS(ANG, S_OUT, C_OUT) do { \
        float _x = (ANG); \
        float _k = rintf(_x * 0.15915494309189535f); \
        float _r = fmaf(_k, -6.2831854820251465f, _x); \
        _r = fmaf(_k, 1.7484555314695172e-7f, _r); \
        __sincosf(_r, &(S_OUT), &(C_OUT)); \
    } while (0)

    #define STEP_KEY(K0, K1, V0, V1, POSJ, BIASJ) do { \
        float _sk, _ck; \
        FAST_SINCOS((POSJ) * inv_p, _sk, _ck); \
        float _kr0 = active ? ((K0) * _ck - (K1) * _sk) : 0.f; \
        float _kr1 = active ? ((K1) * _ck + (K0) * _sk) : 0.f; \
        if (blockDim.x == 32) { \
            for (int _g = 0; _g < rep; ++_g) { \
                float _dp = qr0[_g] * _kr0 + qr1[_g] * _kr1; \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 16); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 8); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 4); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 2); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 1); \
                float _s = _dp * scale + (BIASJ); \
                float _mn = fmaxf(m[_g], _s); \
                float _al = __expf(m[_g] - _mn); \
                float _pv = __expf(_s - _mn); \
                l[_g] = l[_g] * _al + _pv; \
                o0[_g] = o0[_g] * _al + _pv * (V0); \
                o1[_g] = o1[_g] * _al + _pv * (V1); \
                m[_g] = _mn; \
            } \
        } else { \
            for (int _g = 0; _g < rep; ++_g) { \
                float _dp = qr0[_g] * _kr0 + qr1[_g] * _kr1; \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 16); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 8); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 4); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 2); \
                _dp += __shfl_xor_sync(0xffffffff, _dp, 1); \
                if (lane == 0) smem[buf][warp][_g] = _dp; \
            } \
            __syncthreads(); \
            for (int _g = 0; _g < rep; ++_g) { \
                float _s = (smem[buf][0][_g] + smem[buf][1][_g]) * scale + (BIASJ); \
                float _mn = fmaxf(m[_g], _s); \
                float _al = __expf(m[_g] - _mn); \
                float _pv = __expf(_s - _mn); \
                l[_g] = l[_g] * _al + _pv; \
                o0[_g] = o0[_g] * _al + _pv * (V0); \
                o1[_g] = o1[_g] * _al + _pv * (V1); \
                m[_g] = _mn; \
            } \
            buf ^= 1; \
        } \
    } while (0)

    // 1) Anchor [0, a_tot)
    int s0 = j0;
    int e0 = j1 < a_tot ? j1 : a_tot;
    if (s0 < e0) {
        const half* ak_h = ak + (long long)h * cap_a * d;
        const half* av_h = av + (long long)h * cap_a * d;
        for (int j = s0; j < e0; ++j) {
            float k0 = 0.f, k1 = 0.f, v0 = 0.f, v1 = 0.f;
            if (active) {
                long long off = (long long)j * d + p;
                k0 = __half2float(ak_h[off]); k1 = __half2float(ak_h[off + half_dim]);
                v0 = __half2float(av_h[off]); v1 = __half2float(av_h[off + half_dim]);
            }
            STEP_KEY(k0, k1, v0, v1, (float)j, 0.f);
        }
    }

    // 2) Gist wells [a_tot, a_tot + n)
    int off1 = a_tot;
    int s1 = (j0 > off1 ? j0 : off1) - off1;
    int e1 = (j1 < off1 + n ? j1 : off1 + n) - off1;
    if (s1 < e1) {
        const float* wk_h = wk + (long long)h * cap_w * d;
        const float* wv_h = wv + (long long)h * cap_w * d;
        const float* wp_h = wpos + (long long)h * n;
        const float* wb_h = has_bias ? (wbias + (long long)h * n) : 0;
        for (int w = s1; w < e1; ++w) {
            float k0 = 0.f, k1 = 0.f, v0 = 0.f, v1 = 0.f;
            if (active) {
                long long off = (long long)w * d + p;
                k0 = wk_h[off]; k1 = wk_h[off + half_dim];
                v0 = wv_h[off]; v1 = wv_h[off + half_dim];
            }
            float b = has_bias ? wb_h[w] : 0.f;
            STEP_KEY(k0, k1, v0, v1, wp_h[w], b);
        }
    }

    // 3) Recalled pool [a_tot + n, a_tot + n + r)
    int off2 = off1 + n;
    int s2 = (j0 > off2 ? j0 : off2) - off2;
    int e2 = (j1 < off2 + r ? j1 : off2 + r) - off2;
    if (s2 < e2) {
        const half* rk_h = rk + (long long)h * cap_r * d;
        const half* rv_h = rv + (long long)h * cap_r * d;
        for (int ri = s2; ri < e2; ++ri) {
            float k0 = 0.f, k1 = 0.f, v0 = 0.f, v1 = 0.f;
            if (active) {
                long long off = (long long)ri * d + p;
                k0 = __half2float(rk_h[off]); k1 = __half2float(rk_h[off + half_dim]);
                v0 = __half2float(rv_h[off]); v1 = __half2float(rv_h[off + half_dim]);
            }
            STEP_KEY(k0, k1, v0, v1, rec_start + (float)ri, rec_boost);
        }
    }

    // 4) FIFO [a_tot + n + r, N)
    int off3 = off2 + r;
    int s3 = (j0 > off3 ? j0 : off3) - off3;
    int e3 = (j1 < N ? j1 : N) - off3;
    if (s3 < e3) {
        const half* fk_h = fk + (long long)h * cap_f * d;
        const half* fv_h = fv + (long long)h * cap_f * d;
        for (int fi = s3; fi < e3; ++fi) {
            float k0 = 0.f, k1 = 0.f, v0 = 0.f, v1 = 0.f;
            if (active) {
                long long off = (long long)fi * d + p;
                k0 = __half2float(fk_h[off]); k1 = __half2float(fk_h[off + half_dim]);
                v0 = __half2float(fv_h[off]); v1 = __half2float(fv_h[off + half_dim]);
            }
            STEP_KEY(k0, k1, v0, v1, fpos[fi], 0.f);
        }
    }

    #undef STEP_KEY
    #undef FAST_SINCOS

    if (active) {
        for (int g = 0; g < rep; ++g) {
            long long o_base = ((long long)(h * num_splits + sp) * rep + g) * d;
            part_o[o_base + p] = o0[g];
            part_o[o_base + p + half_dim] = o1[g];
        }
    }
    if (p == 0) {
        for (int g = 0; g < rep; ++g) {
            part_ml[ml_base + g * 2] = m[g];
            part_ml[ml_base + g * 2 + 1] = l[g];
        }
    }
}
"""

_SGF_DECODE_S2 = r"""
#include <cuda_fp16.h>
__global__ void sgf_decode_s2(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    half* __restrict__ out,
    int rep, int d, int num_splits
) {
    int qh = blockIdx.x;
    int h = qh / rep;
    int g = qh % rep;
    int p = threadIdx.x;
    int half_dim = d >> 1;
    if (p >= half_dim) return;

    float m_max = -3.402823466e38f;
    for (int sp = 0; sp < num_splits; ++sp) {
        int ml_off = ((h * num_splits + sp) * rep + g) * 2;
        if (part_ml[ml_off + 1] > 0.f) {
            m_max = fmaxf(m_max, part_ml[ml_off]);
        }
    }
    float l_tot = 0.f, acc0 = 0.f, acc1 = 0.f;
    for (int sp = 0; sp < num_splits; ++sp) {
        int ml_off = ((h * num_splits + sp) * rep + g) * 2;
        float ls = part_ml[ml_off + 1];
        if (ls > 0.f) {
            float w = expf(part_ml[ml_off] - m_max);
            l_tot += ls * w;
            long long o_base = ((long long)(h * num_splits + sp) * rep + g) * d;
            acc0 += part_o[o_base + p] * w;
            acc1 += part_o[o_base + p + half_dim] * w;
        }
    }
    float inv_l = 1.f / l_tot;
    out[qh * d + p] = __float2half(acc0 * inv_l);
    out[qh * d + p + half_dim] = __float2half(acc1 * inv_l);
}
"""

# ---------------------------------------------------------------------------
# Fused Prefill kernels: pack_rope_kv (8-aligned), rotate_q, fill_sgf_mask
# ---------------------------------------------------------------------------

_PACK_ROPE_KV = r"""
#include <cuda_fp16.h>
__global__ void pack_rope_kv(
    const half* __restrict__ ak, const half* __restrict__ av, int a_tot, int cap_a,
    const float* __restrict__ wk, const float* __restrict__ wv, const float* __restrict__ wpos, int n, int cap_w,
    const half* __restrict__ rk, const half* __restrict__ rv, int r, int cap_r, double rec_start_d,
    const half* __restrict__ fk, const half* __restrict__ fv, const float* __restrict__ fpos, int nf, int cap_f,
    const float* __restrict__ inv,
    half* __restrict__ k_out, half* __restrict__ v_out,
    int N, int N_pad, int d
) {
    float rec_start = (float)rec_start_d;
    int j = blockIdx.x;
    int h = blockIdx.y;
    int p = threadIdx.x;
    int half_dim = d >> 1;
    if (p >= half_dim) return;

    long long dst = ((long long)h * N_pad + j) * d + p;
    if (j >= N) {
        k_out[dst] = __float2half(0.f);
        k_out[dst + half_dim] = __float2half(0.f);
        v_out[dst] = __float2half(0.f);
        v_out[dst + half_dim] = __float2half(0.f);
        return;
    }

    float k0, k1, v0, v1, pos_j;
    if (j < a_tot) {
        long long src = ((long long)h * cap_a + j) * d + p;
        k0 = __half2float(ak[src]); k1 = __half2float(ak[src + half_dim]);
        v0 = __half2float(av[src]); v1 = __half2float(av[src + half_dim]);
        pos_j = (float)j;
    } else if (j < a_tot + n) {
        int w = j - a_tot;
        long long src = ((long long)h * cap_w + w) * d + p;
        k0 = wk[src]; k1 = wk[src + half_dim];
        v0 = wv[src]; v1 = wv[src + half_dim];
        pos_j = wpos[(long long)h * n + w];
    } else if (j < a_tot + n + r) {
        int ri = j - a_tot - n;
        long long src = ((long long)h * cap_r + ri) * d + p;
        k0 = __half2float(rk[src]); k1 = __half2float(rk[src + half_dim]);
        v0 = __half2float(rv[src]); v1 = __half2float(rv[src + half_dim]);
        pos_j = rec_start + (float)ri;
    } else {
        int fi = j - a_tot - n - r;
        long long src = ((long long)h * cap_f + fi) * d + p;
        k0 = __half2float(fk[src]); k1 = __half2float(fk[src + half_dim]);
        v0 = __half2float(fv[src]); v1 = __half2float(fv[src + half_dim]);
        pos_j = fpos[fi];
    }

    float s, c;
    sincosf(pos_j * inv[p], &s, &c);
    k_out[dst] = __float2half(k0 * c - k1 * s);
    k_out[dst + half_dim] = __float2half(k1 * c + k0 * s);
    v_out[dst] = __float2half(v0);
    v_out[dst + half_dim] = __float2half(v1);
}
"""

_ROTATE_Q = r"""
#include <cuda_fp16.h>
__global__ void rotate_q(
    const half* __restrict__ q_in, const float* __restrict__ q_pos, const float* __restrict__ inv,
    half* __restrict__ q_out, int T, int nh, int d, int q_row_stride
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int p = threadIdx.x;
    int half_dim = d >> 1;
    if (p >= half_dim) return;
    long long src = (long long)t * q_row_stride + (long long)h * d + p;
    long long dst = ((long long)h * T + t) * d + p;
    float s, c;
    sincosf(q_pos[t] * inv[p], &s, &c);
    float a = __half2float(q_in[src]), b = __half2float(q_in[src + half_dim]);
    q_out[dst] = __float2half(a * c - b * s);
    q_out[dst + half_dim] = __float2half(b * c + a * s);
}
"""

_FILL_SGF_MASK = r"""
#include <cuda_fp16.h>
__global__ void fill_sgf_mask(
    const half* __restrict__ wbias, half* __restrict__ mask,
    int nkv, int T, int N, int N_pad, int a_old, int a_tot, int n, int r, int tf, int has_bias, double rec_boost_d
) {
    float rec_boost = (float)rec_boost_d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nkv * T * N_pad;
    if (idx >= total) return;
    int j = idx % N_pad;
    int tmp = idx / N_pad;
    int t = tmp % T;
    int h = tmp / T;
    int na = a_tot - a_old;
    int fifo_new_start = N - tf;

    half val;
    if (j >= N) {
        val = __float2half(-65504.f);
    } else if (na > 0 && j >= a_old && j < a_tot && (j - a_old) > t) {
        val = __float2half(-65504.f);
    } else if (tf > 0 && j >= fifo_new_start && (na + (j - fifo_new_start)) > t) {
        val = __float2half(-65504.f);
    } else if (has_bias && j >= a_tot && j < a_tot + n) {
        val = wbias[(long long)h * n + (j - a_tot)];
    } else if (r > 0 && j >= a_tot + n && j < a_tot + n + r) {
        val = __float2half(rec_boost);
    } else {
        val = __float2half(0.f);
    }
    mask[idx] = val;
}
"""

# Fused FullKV decode/prefill RoPE + KV write (speeds up FullKV / orb_compact)
_FULLKV_ROPE_WRITE = r"""
#include <cuda_fp16.h>
__global__ void fullkv_rope_write(
    const half* __restrict__ q_in, const half* __restrict__ k_in, const half* __restrict__ v_in,
    half* __restrict__ q_out, half* __restrict__ k_cache, half* __restrict__ v_cache,
    const float* __restrict__ inv,
    int T, int L, int nh, int nkv, int d, int max_len, int q_stride, int k_stride, int v_stride
) {
    int t = blockIdx.x;
    int h = blockIdx.y;  // 0..nh+nkv-1
    int p = threadIdx.x;
    int half_dim = d >> 1;
    if (p >= half_dim) return;
    float pos = (float)(L + t);
    float s, c;
    sincosf(pos * inv[p], &s, &c);
    if (h < nh) {
        long long src = (long long)t * q_stride + (long long)h * d + p;
        long long dst = ((long long)h * T + t) * d + p;
        float a = __half2float(q_in[src]), b = __half2float(q_in[src + half_dim]);
        q_out[dst] = __float2half(a * c - b * s);
        q_out[dst + half_dim] = __float2half(b * c + a * s);
    } else {
        int kh = h - nh;
        long long ksrc = (long long)t * k_stride + (long long)kh * d + p;
        long long vsrc = (long long)t * v_stride + (long long)kh * d + p;
        long long dst = ((long long)kh * max_len + (L + t)) * d + p;
        float a = __half2float(k_in[ksrc]), b = __half2float(k_in[ksrc + half_dim]);
        k_cache[dst] = __float2half(a * c - b * s);
        k_cache[dst + half_dim] = __float2half(b * c + a * s);
        v_cache[dst] = v_in[vsrc];
        v_cache[dst + half_dim] = v_in[vsrc + half_dim];
    }
}
"""

# Graph-safe FullKV T=1 KV write (reads N = L+1 from meta_i[0], writes rotated k & raw v at slot N-1)
_FULLKV_WRITE_META = r"""
#include <cuda_fp16.h>
__global__ void fullkv_write_meta(
    const half* __restrict__ k_in, const half* __restrict__ v_in,
    half* __restrict__ k_cache, half* __restrict__ v_cache,
    const float* __restrict__ inv, const int* __restrict__ meta_i,
    int nkv, int d, int max_len
) {
    int kh = blockIdx.x;
    int p = threadIdx.x;
    int half_dim = d >> 1;
    if (p >= half_dim) return;
    int L = meta_i[0] - 1;
    float s, c;
    sincosf((float)L * inv[p], &s, &c);
    long long src = (long long)kh * d + p;
    long long dst = ((long long)kh * max_len + L) * d + p;
    float a = __half2float(k_in[src]), b = __half2float(k_in[src + half_dim]);
    k_cache[dst] = __float2half(a * c - b * s);
    k_cache[dst + half_dim] = __float2half(b * c + a * s);
    v_cache[dst] = v_in[src];
    v_cache[dst + half_dim] = v_in[src + half_dim];
}
"""

# Graph-safe FullKV T=1 Split-K FlashDecoding (K is already rotated; rotates Q once per block)
_FULLKV_DECODE_S1 = r"""
#include <cuda_fp16.h>
__global__ void fullkv_decode_s1(
    const half* __restrict__ q_pre,
    const half* __restrict__ k_cache, const half* __restrict__ v_cache,
    const float* __restrict__ inv, const int* __restrict__ meta_i,
    double scale_d,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    int nkv, int rep, int d, int max_len, int num_splits
) {
    float scale = (float)scale_d;
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int p = threadIdx.x;
    int half_dim = d >> 1;
    bool active = (p < half_dim);
    int N = meta_i[0];
    int chunk = (N + num_splits - 1) / num_splits;
    int j0 = sp * chunk;
    int j1 = j0 + chunk;
    if (j1 > N) j1 = N;

    int ml_base = ((h * num_splits + sp) * rep) * 2;
    if (j0 >= j1) {
        if (p < rep) {
            part_ml[ml_base + p * 2] = -3.402823466e38f;
            part_ml[ml_base + p * 2 + 1] = 0.f;
        }
        return;
    }

    float inv_p = active ? inv[p] : 0.f;
    float sq, cq;
    sincosf((float)(N - 1) * inv_p, &sq, &cq);
    float qr0[8], qr1[8], o0[8], o1[8], m[8], l[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g < rep && active) {
            int qoff = (h * rep + g) * d + p;
            float qa = __half2float(q_pre[qoff]);
            float qb = __half2float(q_pre[qoff + half_dim]);
            qr0[g] = qa * cq - qb * sq;
            qr1[g] = qb * cq + qa * sq;
        } else {
            qr0[g] = 0.f; qr1[g] = 0.f;
        }
        o0[g] = 0.f; o1[g] = 0.f; m[g] = -3.402823466e38f; l[g] = 0.f;
    }

    __shared__ float smem[2][2][8];
    int warp = p >> 5;
    int lane = p & 31;
    int buf = 0;
    const half* kh_ptr = k_cache + (long long)h * max_len * d;
    const half* vh_ptr = v_cache + (long long)h * max_len * d;

    for (int j = j0; j < j1; ++j) {
        float kr0 = 0.f, kr1 = 0.f, v0 = 0.f, v1 = 0.f;
        if (active) {
            long long off = (long long)j * d + p;
            kr0 = __half2float(kh_ptr[off]); kr1 = __half2float(kh_ptr[off + half_dim]);
            v0 = __half2float(vh_ptr[off]); v1 = __half2float(vh_ptr[off + half_dim]);
        }
        for (int g = 0; g < rep; ++g) {
            float dp = qr0[g] * kr0 + qr1[g] * kr1;
            dp += __shfl_xor_sync(0xffffffff, dp, 16);
            dp += __shfl_xor_sync(0xffffffff, dp, 8);
            dp += __shfl_xor_sync(0xffffffff, dp, 4);
            dp += __shfl_xor_sync(0xffffffff, dp, 2);
            dp += __shfl_xor_sync(0xffffffff, dp, 1);
            if (lane == 0) smem[buf][warp][g] = dp;
        }
        __syncthreads();
        for (int g = 0; g < rep; ++g) {
            float s = (smem[buf][0][g] + smem[buf][1][g]) * scale;
            float mn = fmaxf(m[g], s);
            float al = expf(m[g] - mn);
            float pv = expf(s - mn);
            l[g] = l[g] * al + pv;
            o0[g] = o0[g] * al + pv * v0;
            o1[g] = o1[g] * al + pv * v1;
            m[g] = mn;
        }
        buf ^= 1;
    }

    if (active) {
        for (int g = 0; g < rep; ++g) {
            long long o_base = ((long long)(h * num_splits + sp) * rep + g) * d;
            part_o[o_base + p] = o0[g];
            part_o[o_base + p + half_dim] = o1[g];
        }
    }
    if (p == 0) {
        for (int g = 0; g < rep; ++g) {
            part_ml[ml_base + g * 2] = m[g];
            part_ml[ml_base + g * 2 + 1] = l[g];
        }
    }
}
"""

# Fused SGF centroid merge scatter + survivor compaction (eliminates 4-layer gather/index_add/copy temporaries)
_MERGE_ACCUM = r"""
__global__ void merge_accum(
    const float* __restrict__ wk, const float* __restrict__ wv,
    const float* __restrict__ wp, const float* __restrict__ wm,
    const long long* __restrict__ sources, const long long* __restrict__ targets,
    float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dp, float* __restrict__ dm,
    int m, int n, int cap_w, int d
) {
    int si = blockIdx.x;
    int head = blockIdx.y;
    int c = threadIdx.x;
    if (c >= d) return;
    long long s = sources[(long long)head * m + si];
    long long t = targets[(long long)head * m + si];
    float ms = wm[(long long)head * cap_w + s];
    long long src_off = ((long long)head * cap_w + s) * d + c;
    long long dst_off = ((long long)head * n + t) * d + c;
    atomicAdd(&dk[dst_off], wk[src_off] * ms);
    atomicAdd(&dv[dst_off], wv[src_off] * ms);
    if (c == 0) {
        long long t_off = (long long)head * n + t;
        atomicAdd(&dm[t_off], ms);
        atomicAdd(&dp[t_off], wp[(long long)head * cap_w + s] * ms);
    }
}
"""

_MERGE_COMPACT = r"""
__global__ void merge_compact(
    const float* __restrict__ wk, const float* __restrict__ wv,
    const float* __restrict__ wp, const float* __restrict__ wm,
    const float* __restrict__ dk, const float* __restrict__ dv,
    const float* __restrict__ dp, const float* __restrict__ dm,
    const long long* __restrict__ survivors,
    float* __restrict__ wk_out, float* __restrict__ wv_out,
    float* __restrict__ wp_out, float* __restrict__ wm_out,
    int keep, int n, int cap_w, int d
) {
    int k = blockIdx.x;
    int head = blockIdx.y;
    int c = threadIdx.x;
    if (c >= d) return;
    long long idx = survivors[(long long)head * keep + k];
    long long t_off = (long long)head * n + idx;
    float m_add = dm[t_off];
    long long src_off = ((long long)head * cap_w + idx) * d + c;
    long long dst_off = ((long long)head * keep + k) * d + c;
    if (m_add == 0.f) {
        wk_out[dst_off] = wk[src_off];
        wv_out[dst_off] = wv[src_off];
        if (c == 0) {
            wp_out[(long long)head * keep + k] = wp[(long long)head * cap_w + idx];
            wm_out[(long long)head * keep + k] = wm[(long long)head * cap_w + idx];
        }
    } else {
        float m0 = wm[(long long)head * cap_w + idx];
        float m_new = m0 + m_add;
        float inv = 1.f / m_new;
        long long d_off = ((long long)head * n + idx) * d + c;
        wk_out[dst_off] = (wk[src_off] * m0 + dk[d_off]) * inv;
        wv_out[dst_off] = (wv[src_off] * m0 + dv[d_off]) * inv;
        if (c == 0) {
            wp_out[(long long)head * keep + k] = (wp[(long long)head * cap_w + idx] * m0 + dp[t_off]) * inv;
            wm_out[(long long)head * keep + k] = m_new;
        }
    }
}
"""


@lru_cache(None)
def kernels(device):
    """Exact ward & rotate kernels (backward-compatible 2-tuple)."""
    if device.type != "cuda" or torch.version.hip or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    try:
        with torch.cuda.device(device):
            return tuple(torch.cuda._compile_kernel(src, name, nvcc_options=["--fmad=false"])
                         for src, name in ((_WARD, "ward"), (_ROPE, "rotate")))
    except (OSError, RuntimeError, ImportError) as exc:
        warnings.warn(f"SGF CUDA compilation failed, using PyTorch: {exc}", RuntimeWarning)
        return None


@lru_cache(None)
def extra_kernels(device):
    """Extended fused kernels for Nanbeige backbone, SGF decode/prefill, and FP16 Ward."""
    if device.type != "cuda" or torch.version.hip or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    specs = (
        (_WARD_FP16, "ward_fp16"),
        (_RMSNORM_F16, "rmsnorm_f32_to_f16"),
        (_ADD_RMSNORM_F16, "add_rmsnorm_f32_to_f16"),
        (_ADD_RMSNORM_F32, "add_rmsnorm_f32_to_f32"),
        (_SILU_MUL, "silu_mul_packed"),
        (_WRITE_FIFO_KV, "write_fifo_kv"),
        (_SGF_DECODE_S1, "sgf_decode_s1"),
        (_SGF_DECODE_S2, "sgf_decode_s2"),
        (_PACK_ROPE_KV, "pack_rope_kv"),
        (_ROTATE_Q, "rotate_q"),
        (_FILL_SGF_MASK, "fill_sgf_mask"),
        (_FULLKV_ROPE_WRITE, "fullkv_rope_write"),
        (_FULLKV_WRITE_META, "fullkv_write_meta"),
        (_FULLKV_DECODE_S1, "fullkv_decode_s1"),
        (_MERGE_ACCUM, "merge_accum"),
        (_MERGE_COMPACT, "merge_compact"),
    )
    try:
        with torch.cuda.device(device):
            return {name: torch.cuda._compile_kernel(src, name) for src, name in specs}
    except (OSError, RuntimeError, ImportError) as exc:
        warnings.warn(f"SGF extended CUDA compilation failed, using PyTorch: {exc}", RuntimeWarning)
        return None


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

def ward_min(K, M, fp16_tc: bool = False, freq_power: float = 1.0):
    """First merge round only, all wells live and masses >= 1."""
    h, n, _ = K.shape
    if K.dtype != torch.float32 or M.dtype != torch.float32 or M.shape != (h, n) or M.device != K.device:
        raise ValueError("invalid Ward buffers")
    freq_exp = float(freq_power) - 1.0
    if fp16_tc or freq_exp != 0.0:
        ek = extra_kernels(K.device)
        if ek is not None:
            # Subtract per-head mean: ||k_i - k_j||^2 is shift-invariant, and centering improves FP16 dynamic range.
            # Pad n to a multiple of 8 so Turing cuBLAS hgemm always takes the 65 TFLOP/s FP16 Tensor Core path.
            Kc_f = K - K.mean(dim=1, keepdim=True)
            sq = Kc_f.square().sum(-1)
            n_pad = (n + 7) & ~7
            if n_pad == n:
                Kc = Kc_f.half()
            else:
                Kc = torch.zeros(h, n_pad, K.shape[2], dtype=torch.float16, device=K.device)
                Kc[:, :n] = Kc_f.half()
            dot = torch.bmm(Kc, Kc.transpose(1, 2))
            cost = torch.empty_like(sq)
            nn = torch.empty_like(sq, dtype=torch.long)
            with torch.cuda.device(K.device):
                ek["ward_fp16"](grid=((h * n + 3) // 4, 1, 1), block=(128, 1, 1),
                                args=[dot, sq, M.contiguous(), cost, nn, n, n_pad, h, float(freq_exp)])
            return cost, nn
    sq = K.square().sum(-1)
    dot = K @ K.transpose(1, 2)
    cost = torch.empty_like(sq)
    nn = torch.empty_like(sq, dtype=torch.long)
    with torch.cuda.device(K.device):
        ward, _ = kernels(K.device)
        ward(grid=((h * n + 3) // 4, 1, 1), block=(128, 1, 1),
             args=[dot, sq, M.contiguous(), cost, nn, n, h])
    return cost, nn


def rotate(x, pos, inv):
    # Raw NVRTC kernels use flat, typed pointers.
    if (x.dtype != torch.float16 or pos.dtype != torch.float32 or inv.dtype != torch.float32
            or not (x.is_contiguous() and pos.is_contiguous() and inv.is_contiguous())
            or pos.shape != x.shape[:-1] or inv.numel() * 2 != x.shape[-1]
            or not (x.device == pos.device == inv.device) or x.numel() >= 2**31):
        raise ValueError("invalid SGF RoPE buffers")
    out = torch.empty_like(x)
    pairs = x.numel() // 2
    with torch.cuda.device(x.device):
        _, kernel = kernels(x.device)
        kernel(grid=((pairs + 255) // 256, 1, 1), block=(256, 1, 1),
               args=[x, pos, inv, out, pairs, x.shape[-1] // 2])
    return out


def rmsnorm_f16(h: torch.Tensor, w: torch.Tensor, eps: float, out: torch.Tensor | None = None) -> torch.Tensor:
    T, H = h.shape
    if out is None:
        out = torch.empty((T, H), dtype=torch.float16, device=h.device)
    ek = extra_kernels(h.device)
    with torch.cuda.device(h.device):
        ek["rmsnorm_f32_to_f16"](grid=(T, 1, 1), block=(256, 1, 1), args=[h, w, out, H, float(eps)])
    return out


def add_rmsnorm_f16(h: torch.Tensor, delta: torch.Tensor, w: torch.Tensor, eps: float,
                    out: torch.Tensor | None = None) -> torch.Tensor:
    """In-place h += delta.float(), returns rmsnorm(h, w, eps).half()."""
    T, H = h.shape
    if out is None:
        out = torch.empty((T, H), dtype=torch.float16, device=h.device)
    ek = extra_kernels(h.device)
    with torch.cuda.device(h.device):
        ek["add_rmsnorm_f32_to_f16"](grid=(T, 1, 1), block=(256, 1, 1), args=[h, delta, w, out, H, float(eps)])
    return out


def add_rmsnorm_f32_inplace(h: torch.Tensor, delta: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """In-place h = rmsnorm(h + delta.float(), w, eps) in fp32."""
    T, H = h.shape
    ek = extra_kernels(h.device)
    with torch.cuda.device(h.device):
        ek["add_rmsnorm_f32_to_f32"](grid=(T, 1, 1), block=(256, 1, 1), args=[h, delta, w, H, float(eps)])
    return h


def silu_mul_packed(gu: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    T, two_inter = gu.shape
    inter = two_inter >> 1
    if out is None:
        out = torch.empty((T, inter), dtype=torch.float16, device=gu.device)
    total = T * (inter >> 1)
    ek = extra_kernels(gu.device)
    with torch.cuda.device(gu.device):
        ek["silu_mul_packed"](grid=((total + 255) // 256, 1, 1), block=(256, 1, 1), args=[gu, out, T, inter])
    return out


def write_fifo_kv(k_in: torch.Tensor, v_in: torch.Tensor, fk: torch.Tensor, fv: torch.Tensor,
                  meta_i: torch.Tensor) -> None:
    nkv, cap_f, d = fk.shape
    total = nkv * d
    ek = extra_kernels(fk.device)
    with torch.cuda.device(fk.device):
        ek["write_fifo_kv"](grid=((total + 255) // 256, 1, 1), block=(256, 1, 1),
                            args=[k_in, v_in, fk, fv, meta_i, nkv, cap_f, d])


def sgf_decode_attn(
    q_pre: torch.Tensor,
    ak: torch.Tensor, av: torch.Tensor, a_tot: int,
    wk: torch.Tensor, wv: torch.Tensor, wpos: torch.Tensor, wbias: torch.Tensor | None, n: int,
    rk: torch.Tensor | None, rv: torch.Tensor | None, r: int,
    fk: torch.Tensor, fv: torch.Tensor, fpos: torch.Tensor,
    inv: torch.Tensor,
    meta_i: torch.Tensor, meta_f: torch.Tensor,
    part_o: torch.Tensor, part_ml: torch.Tensor, out: torch.Tensor,
    nkv: int, rep: int, d: int, num_splits: int,
) -> torch.Tensor:
    dummy_h = fk
    dummy_f = wk if wk.numel() > 0 else inv
    ak_ptr = ak if (a_tot > 0 and ak.numel() > 0) else dummy_h
    av_ptr = av if (a_tot > 0 and av.numel() > 0) else dummy_h
    rk_ptr = rk if (r > 0 and rk is not None) else dummy_h
    rv_ptr = rv if (r > 0 and rv is not None) else dummy_h
    cap_r = int(rk.shape[1]) if (r > 0 and rk is not None) else 1
    wpos_ptr = wpos if (n > 0 and wpos is not None) else dummy_f
    has_bias = 1 if (n > 0 and wbias is not None) else 0
    wbias_ptr = wbias if has_bias else dummy_f
    fpos_ptr = fpos if fpos.numel() > 0 else dummy_f
    scale = 1.0 / math.sqrt(d)
    ek = extra_kernels(q_pre.device)
    blk = 32 if d <= 64 else 64
    with torch.cuda.device(q_pre.device):
        ek["sgf_decode_s1"](
            grid=(nkv, num_splits, 1), block=(blk, 1, 1),
            args=[
                q_pre,
                ak_ptr, av_ptr, a_tot, max(int(ak.shape[1]), 1),
                wk, wv, wpos_ptr, wbias_ptr, n, max(int(wk.shape[1]), 1), has_bias,
                rk_ptr, rv_ptr, r, cap_r,
                fk, fv, fpos_ptr, int(fk.shape[1]),
                inv, meta_i, meta_f, float(scale),
                part_o, part_ml,
                nkv, rep, d, num_splits,
            ],
        )
        ek["sgf_decode_s2"](
            grid=(nkv * rep, 1, 1), block=(blk, 1, 1),
            args=[part_o, part_ml, out, rep, d, num_splits],
        )
    return out


def pack_rope_kv(
    ak: torch.Tensor, av: torch.Tensor, a_tot: int,
    wk: torch.Tensor, wv: torch.Tensor, wpos: torch.Tensor | None, n: int,
    rk: torch.Tensor | None, rv: torch.Tensor | None, r: int, rec_start: float,
    fk: torch.Tensor, fv: torch.Tensor, fpos: torch.Tensor, nf: int,
    inv: torch.Tensor,
    k_out: torch.Tensor, v_out: torch.Tensor,
    N: int, N_pad: int,
) -> None:
    nkv, _, d = fk.shape
    dummy_h = fk
    dummy_f = wk if wk.numel() > 0 else inv
    ak_ptr = ak if (a_tot > 0 and ak.numel() > 0) else dummy_h
    av_ptr = av if (a_tot > 0 and av.numel() > 0) else dummy_h
    rk_ptr = rk if (r > 0 and rk is not None) else dummy_h
    rv_ptr = rv if (r > 0 and rv is not None) else dummy_h
    cap_r = int(rk.shape[1]) if (r > 0 and rk is not None) else 1
    wpos_ptr = wpos if (n > 0 and wpos is not None) else dummy_f
    fpos_ptr = fpos if fpos.numel() > 0 else dummy_f
    ek = extra_kernels(fk.device)
    with torch.cuda.device(fk.device):
        ek["pack_rope_kv"](
            grid=(N_pad, nkv, 1), block=(64, 1, 1),
            args=[
                ak_ptr, av_ptr, a_tot, max(int(ak.shape[1]), 1),
                wk, wv, wpos_ptr, n, max(int(wk.shape[1]), 1),
                rk_ptr, rv_ptr, r, cap_r, float(rec_start),
                fk, fv, fpos_ptr, nf, int(fk.shape[1]),
                inv, k_out, v_out, N, N_pad, d,
            ],
        )


def rotate_q(q_in: torch.Tensor, q_pos: torch.Tensor, inv: torch.Tensor, q_out: torch.Tensor) -> torch.Tensor:
    T, nh, d = q_in.shape
    ek = extra_kernels(q_in.device)
    with torch.cuda.device(q_in.device):
        ek["rotate_q"](
            grid=(T, nh, 1), block=(64, 1, 1),
            args=[q_in, q_pos, inv, q_out, T, nh, d, int(q_in.stride(0))],
        )
    return q_out


def fill_sgf_mask(
    wbias: torch.Tensor | None, mask: torch.Tensor,
    nkv: int, T: int, N: int, N_pad: int, a_old: int, a_tot: int, n: int, r: int, tf: int,
    rec_boost: float = 0.0,
) -> torch.Tensor:
    has_bias = 1 if (n > 0 and wbias is not None) else 0
    wbias_ptr = wbias if has_bias else mask
    total = nkv * T * N_pad
    ek = extra_kernels(mask.device)
    with torch.cuda.device(mask.device):
        ek["fill_sgf_mask"](
            grid=((total + 255) // 256, 1, 1), block=(256, 1, 1),
            args=[wbias_ptr, mask, nkv, T, N, N_pad, a_old, a_tot, n, r, tf, has_bias, float(rec_boost)],
        )
    return mask


def fullkv_rope_write(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
    q_out: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    inv: torch.Tensor, L: int,
) -> torch.Tensor:
    T, nh, d = q_in.shape
    nkv = k_in.shape[1]
    max_len = int(k_cache.shape[1])
    ek = extra_kernels(q_in.device)
    with torch.cuda.device(q_in.device):
        ek["fullkv_rope_write"](
            grid=(T, nh + nkv, 1), block=(64, 1, 1),
            args=[q_in, k_in, v_in, q_out, k_cache, v_cache, inv, T, L, nh, nkv, d, max_len,
                  int(q_in.stride(0)), int(k_in.stride(0)), int(v_in.stride(0))],
        )
    return q_out


def fullkv_decode_attn(
    q_pre: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    inv: torch.Tensor, meta_i: torch.Tensor,
    part_o: torch.Tensor, part_ml: torch.Tensor, out: torch.Tensor,
    nkv: int, rep: int, d: int, num_splits: int,
) -> torch.Tensor:
    max_len = int(k_cache.shape[1])
    scale = 1.0 / math.sqrt(d)
    ek = extra_kernels(q_pre.device)
    with torch.cuda.device(q_pre.device):
        ek["fullkv_write_meta"](
            grid=(nkv, 1, 1), block=(64, 1, 1),
            args=[k_in, v_in, k_cache, v_cache, inv, meta_i, nkv, d, max_len],
        )
        ek["fullkv_decode_s1"](
            grid=(nkv, num_splits, 1), block=(64, 1, 1),
            args=[q_pre, k_cache, v_cache, inv, meta_i, float(scale),
                  part_o, part_ml, nkv, rep, d, max_len, num_splits],
        )
        ek["sgf_decode_s2"](
            grid=(nkv * rep, 1, 1), block=(64, 1, 1),
            args=[part_o, part_ml, out, rep, d, num_splits],
        )
    return out


def merge_apply_layer(
    wk: torch.Tensor, wv: torch.Tensor, wp: torch.Tensor, wm: torch.Tensor,
    sources: torch.Tensor, targets: torch.Tensor, survivors: torch.Tensor,
    dk: torch.Tensor, dv: torch.Tensor, dp: torch.Tensor, dm: torch.Tensor,
    wk_out: torch.Tensor, wv_out: torch.Tensor, wp_out: torch.Tensor, wm_out: torch.Tensor,
    n: int,
) -> None:
    h, cap_w, d = wk.shape
    m = int(sources.shape[1])
    keep = int(survivors.shape[1])
    dk.zero_()
    dv.zero_()
    dp.zero_()
    dm.zero_()
    ek = extra_kernels(wk.device)
    block_d = min(256, max(32, ((d + 31) // 32) * 32))
    with torch.cuda.device(wk.device):
        ek["merge_accum"](
            grid=(m, h, 1), block=(block_d, 1, 1),
            args=[wk, wv, wp, wm, sources.contiguous(), targets.contiguous(),
                  dk, dv, dp, dm, m, n, cap_w, d],
        )
        ek["merge_compact"](
            grid=(keep, h, 1), block=(block_d, 1, 1),
            args=[wk, wv, wp, wm, dk, dv, dp, dm, survivors.contiguous(),
                  wk_out, wv_out, wp_out, wm_out, keep, n, cap_w, d],
        )
    wk[:, :keep].copy_(wk_out)
    wv[:, :keep].copy_(wv_out)
    wp[:, :keep].copy_(wp_out)
    wm[:, :keep].copy_(wm_out)
