// skinny_gemm.cu: y[T, N] = x[T, K] . W[N, K]^T for T <= 8 rows (decode / speculative verify), fp16 in, fp16 out,
// fp32 accumulation. At T <= 8 a linear layer is a weight stream, so the kernel is built to read W once at full
// bandwidth: each warp owns `kRowsPerWarp` output rows, every lane streams 16-byte chunks of those rows (K / 8 chunks
// per row, lanes strided), multiplies them with the T input rows (read through L1: x is tiny and shared by all warps of
// the GPU), and the row sums are reduced with warp shuffles.
//
// Same maths as F.linear under fp16 autocast (cuBLAS: fp32 accumulate, fp16 result), different summation order.
// Entry point: torch::Tensor skinny_linear(x [T, K] fp16 contiguous, w [N, K] fp16 contiguous) -> [T, N] fp16.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;  // 8 warps
constexpr int kMaxT = 8;

template <int T, int RPW>
__global__ void __launch_bounds__(kThreads) skinny_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                                                          __half* __restrict__ y, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * (kThreads / 32) + warp) * RPW;
  if (row0 >= N) return;
  const int nch = K >> 3;  // 16-byte chunks per row
  float acc[RPW][T];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

  const uint4* xv = reinterpret_cast<const uint4*>(x);
  for (int c = lane; c < nch; c += 32) {
    uint4 wq[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const int row = row0 + r;
      wq[r] = row < N ? __ldg(reinterpret_cast<const uint4*>(w + (size_t)row * K) + c) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const uint4 xq = __ldg(xv + (size_t)t * nch + c);
      const __half2* xh = reinterpret_cast<const __half2*>(&xq);
      const float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]);
      const float2 x2 = __half22float2(xh[2]), x3 = __half22float2(xh[3]);
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        const __half2* wh = reinterpret_cast<const __half2*>(&wq[r]);
        const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        const float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        float a = acc[r][t];
        a = fmaf(w0.x, x0.x, a);
        a = fmaf(w0.y, x0.y, a);
        a = fmaf(w1.x, x1.x, a);
        a = fmaf(w1.y, x1.y, a);
        a = fmaf(w2.x, x2.x, a);
        a = fmaf(w2.y, x2.y, a);
        a = fmaf(w3.x, x3.x, a);
        a = fmaf(w3.y, x3.y, a);
        acc[r][t] = a;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      acc[r][t] = v;
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const int row = row0 + r;
      if (row < N) {
#pragma unroll
        for (int t = 0; t < T; ++t) y[(size_t)t * N + row] = __float2half(acc[r][t]);
      }
    }
  }
}

// int8 weights, one fp32 scale per G consecutive inputs of a row (W[n, k] = q[n, k] * s[n, k / G]): a lane streams
// 16-byte chunks (16 weights), converts them once, and applies the chunk's scale to each token's 16-term partial sum.
template <int T, int RPW>
__global__ void __launch_bounds__(kThreads) skinny_i8_kernel(const __half* __restrict__ x,
                                                             const int8_t* __restrict__ q,
                                                             const float* __restrict__ s, __half* __restrict__ y,
                                                             int N, int K, int G) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * (kThreads / 32) + warp) * RPW;
  if (row0 >= N) return;
  const int nch = K >> 4;  // 16-weight chunks per row
  const int ng = K / G;
  float acc[RPW][T];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
  const uint4* xv = reinterpret_cast<const uint4*>(x);  // 8 halves per uint4
  for (int c = lane; c < nch; c += 32) {
    float wf[RPW][16];
    float sc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const int row = row0 + r;
      uint4 wq = make_uint4(0, 0, 0, 0);
      sc[r] = 0.f;
      if (row < N) {
        wq = __ldg(reinterpret_cast<const uint4*>(q + (size_t)row * K) + c);
        sc[r] = __ldg(s + (size_t)row * ng + (c * 16) / G);
      }
      const uint32_t u[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int b = 0; b < 4; ++b) wf[r][i * 4 + b] = static_cast<float>(static_cast<int8_t>(u[i] >> (8 * b)));
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const uint4 x0 = __ldg(xv + ((size_t)t * K >> 3) + 2 * c);
      const uint4 x1 = __ldg(xv + ((size_t)t * K >> 3) + 2 * c + 1);
      const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
      const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
      float xf[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __half22float2(h0[i]);
        const float2 b = __half22float2(h1[i]);
        xf[2 * i] = a.x;
        xf[2 * i + 1] = a.y;
        xf[8 + 2 * i] = b.x;
        xf[8 + 2 * i + 1] = b.y;
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) p = fmaf(wf[r][i], xf[i], p);
        acc[r][t] = fmaf(p, sc[r], acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      acc[r][t] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const int row = row0 + r;
      if (row < N) {
#pragma unroll
        for (int t = 0; t < T; ++t) y[(size_t)t * N + row] = __float2half(acc[r][t]);
      }
    }
  }
}

template <int T>
void launch_i8(const __half* x, const int8_t* q, const float* s, __half* y, int N, int K, int G, cudaStream_t st) {
  constexpr int RPW = T <= 4 ? 2 : 1;
  const int rows_per_cta = (kThreads / 32) * RPW;
  const int grid = (N + rows_per_cta - 1) / rows_per_cta;
  skinny_i8_kernel<T, RPW><<<grid, kThreads, 0, st>>>(x, q, s, y, N, K, G);
}

// FP8 E4M3 weights, one fp32 scale per G consecutive inputs of a row (W[n, k] = q[n, k] * s[n, k / G]).
// Supports both per-row (ng == 1, G == K) and groupwise (e.g. G == 128).
template <int T, int RPW>
__global__ void __launch_bounds__(kThreads) skinny_fp8_kernel(const __half* __restrict__ x,
                                                               const uint8_t* __restrict__ q,
                                                               const float* __restrict__ s, __half* __restrict__ y,
                                                               int N, int K, int G, int ng) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * (kThreads / 32) + warp) * RPW;
  if (row0 >= N) return;
  const int nch = K >> 4;  // 16-weight chunks per row
  float acc[RPW][T];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
  const uint4* xv = reinterpret_cast<const uint4*>(x);  // 8 halves per uint4
  for (int c = lane; c < nch; c += 32) {
    float wf[RPW][16];
    float sc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const int row = row0 + r;
      uint4 wq = make_uint4(0, 0, 0, 0);
      sc[r] = 0.f;
      if (row < N) {
        wq = __ldg(reinterpret_cast<const uint4*>(q + (size_t)row * K) + c);
        sc[r] = ng == 1 ? __ldg(s + row) : __ldg(s + (size_t)row * ng + (c * 16) / G);
      }
      const uint32_t u[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u[i] & 0xFFFFu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u[i] >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(__half2(h0));
        const float2 f1 = __half22float2(__half2(h1));
        wf[r][i * 4 + 0] = f0.x;
        wf[r][i * 4 + 1] = f0.y;
        wf[r][i * 4 + 2] = f1.x;
        wf[r][i * 4 + 3] = f1.y;
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const uint4 x0 = __ldg(xv + ((size_t)t * K >> 3) + 2 * c);
      const uint4 x1 = __ldg(xv + ((size_t)t * K >> 3) + 2 * c + 1);
      const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
      const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
      float xf[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __half22float2(h0[i]);
        const float2 b = __half22float2(h1[i]);
        xf[2 * i] = a.x;
        xf[2 * i + 1] = a.y;
        xf[8 + 2 * i] = b.x;
        xf[8 + 2 * i + 1] = b.y;
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) p = fmaf(wf[r][i], xf[i], p);
        acc[r][t] = fmaf(p, sc[r], acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      acc[r][t] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const int row = row0 + r;
      if (row < N) {
#pragma unroll
        for (int t = 0; t < T; ++t) y[(size_t)t * N + row] = __float2half(acc[r][t]);
      }
    }
  }
}

template <int T>
void launch_fp8(const __half* x, const uint8_t* q, const float* s, __half* y, int N, int K, int G, int ng,
                cudaStream_t st) {
  constexpr int RPW = T <= 4 ? 2 : 1;
  const int rows_per_cta = (kThreads / 32) * RPW;
  const int grid = (N + rows_per_cta - 1) / rows_per_cta;
  skinny_fp8_kernel<T, RPW><<<grid, kThreads, 0, st>>>(x, q, s, y, N, K, G, ng);
}

template <int T>
void launch(const __half* x, const __half* w, __half* y, int N, int K, cudaStream_t st) {
  constexpr int RPW = T <= 2 ? 4 : (T <= 4 ? 2 : 1);  // rows per warp: more independent loads in flight at small T
  const int rows_per_cta = (kThreads / 32) * RPW;
  const int grid = (N + rows_per_cta - 1) / rows_per_cta;
  skinny_kernel<T, RPW><<<grid, kThreads, 0, st>>>(x, w, y, N, K);
}

}  // namespace

torch::Tensor skinny_linear(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "x and w must be on the same GPU");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && w.scalar_type() == torch::kHalf, "fp16 x and w");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "x [T, K], w [N, K]");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "contiguous x and w");
  const int64_t T = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(T >= 1 && T <= kMaxT, "T must be in [1, 8]");
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "16-byte aligned x and w");
  c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({T, N}, x.options());
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* wp = reinterpret_cast<const __half*>(w.data_ptr<at::Half>());
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  switch (T) {
    case 1: launch<1>(xp, wp, yp, N, K, st); break;
    case 2: launch<2>(xp, wp, yp, N, K, st); break;
    case 3: launch<3>(xp, wp, yp, N, K, st); break;
    case 4: launch<4>(xp, wp, yp, N, K, st); break;
    case 5: launch<5>(xp, wp, yp, N, K, st); break;
    case 6: launch<6>(xp, wp, yp, N, K, st); break;
    case 7: launch<7>(xp, wp, yp, N, K, st); break;
    default: launch<8>(xp, wp, yp, N, K, st); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// y[T, N] = x[T, K] . (q[N, K] * s[N, K / G])^T; x fp16, q int8, s fp32; G = group size (multiple of 16, divides K)
torch::Tensor skinny_linear_i8(torch::Tensor x, torch::Tensor q, torch::Tensor s) {
  TORCH_CHECK(x.is_cuda() && q.is_cuda() && s.is_cuda() && x.device() == q.device() && x.device() == s.device(),
              "x, q, s on the same GPU");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && q.scalar_type() == torch::kChar && s.scalar_type() == torch::kFloat,
              "fp16 x, int8 q, fp32 s");
  TORCH_CHECK(x.dim() == 2 && q.dim() == 2 && s.dim() == 2 && x.size(1) == q.size(1) && s.size(0) == q.size(0),
              "x [T, K], q [N, K], s [N, K / G]");
  TORCH_CHECK(x.is_contiguous() && q.is_contiguous() && s.is_contiguous(), "contiguous x, q, s");
  const int64_t T = x.size(0), K = x.size(1), N = q.size(0), ng = s.size(1);
  TORCH_CHECK(T >= 1 && T <= kMaxT, "T must be in [1, 8]");
  TORCH_CHECK(K % 16 == 0 && ng >= 1 && K % ng == 0 && (K / ng) % 16 == 0, "K % 16 == 0 and groups of 16k inputs");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
              "16-byte aligned x and q");
  const int G = static_cast<int>(K / ng);
  c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({T, N}, x.options());
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int8_t* qp = q.data_ptr<int8_t>();
  const float* sp = s.data_ptr<float>();
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  switch (T) {
    case 1: launch_i8<1>(xp, qp, sp, yp, N, K, G, st); break;
    case 2: launch_i8<2>(xp, qp, sp, yp, N, K, G, st); break;
    case 3: launch_i8<3>(xp, qp, sp, yp, N, K, G, st); break;
    case 4: launch_i8<4>(xp, qp, sp, yp, N, K, G, st); break;
    case 5: launch_i8<5>(xp, qp, sp, yp, N, K, G, st); break;
    case 6: launch_i8<6>(xp, qp, sp, yp, N, K, G, st); break;
    case 7: launch_i8<7>(xp, qp, sp, yp, N, K, G, st); break;
    default: launch_i8<8>(xp, qp, sp, yp, N, K, G, st); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// y[T, N] = x[T, K] . (q[N, K] * s[N, K / G])^T; x fp16, q float8_e4m3fn, s fp32; G = group size (16k, divides K)
torch::Tensor skinny_linear_fp8(torch::Tensor x, torch::Tensor q, torch::Tensor s) {
  TORCH_CHECK(x.is_cuda() && q.is_cuda() && s.is_cuda() && x.device() == q.device() && x.device() == s.device(),
              "x, q, s on the same GPU");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && q.scalar_type() == torch::kFloat8_e4m3fn &&
              s.scalar_type() == torch::kFloat, "fp16 x, float8_e4m3fn q, fp32 s");
  TORCH_CHECK(x.dim() == 2 && q.dim() == 2 && s.dim() == 2 && x.size(1) == q.size(1) && s.size(0) == q.size(0),
              "x [T, K], q [N, K], s [N, K / G]");
  TORCH_CHECK(x.is_contiguous() && q.is_contiguous() && s.is_contiguous(), "contiguous x, q, s");
  const int64_t T = x.size(0), K = x.size(1), N = q.size(0), ng = s.size(1);
  TORCH_CHECK(T >= 1 && T <= kMaxT, "T must be in [1, 8]");
  TORCH_CHECK(K % 16 == 0 && ng >= 1 && K % ng == 0 && (K / ng) % 16 == 0, "K % 16 == 0 and groups of 16k inputs");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
              "16-byte aligned x and q");
  const int G = static_cast<int>(K / ng);
  c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({T, N}, x.options());
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* qp = reinterpret_cast<const uint8_t*>(q.data_ptr());
  const float* sp = s.data_ptr<float>();
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  switch (T) {
    case 1: launch_fp8<1>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
    case 2: launch_fp8<2>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
    case 3: launch_fp8<3>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
    case 4: launch_fp8<4>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
    case 5: launch_fp8<5>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
    case 6: launch_fp8<6>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
    case 7: launch_fp8<7>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
    default: launch_fp8<8>(xp, qp, sp, yp, N, K, G, static_cast<int>(ng), st); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
