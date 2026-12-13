#include "litor/kernels/qwen4.h"
#include "litor/kernels/native_mmvq.hpp"
#include "litor/kernels/q8_1_finite.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#define fn auto
#define il inline
#define cx constexpr

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

namespace litor::kernels
{
namespace
{

cx int q4_attn_chunk = 256;
cx int q4_attn_chunk_dec = 64;
cx int q4_attn_hd = 256;
cx int q4_attn_part = q4_attn_hd + 2;
cx int q4_attn_warps = q4_attn_hd / 32;

fn check_cu(const char *what) -> void
{
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

fn check_blas(cublasStatus_t s, const char *what) -> void
{
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS " +
                                 std::to_string(s));
}

__device__ __forceinline__ fn wsum(float v) -> float
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ fn wmax(float v) -> float
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ fn bsum(float v) -> float
{
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = wsum(v);
    if (lane == 0)
        part[warp] = v;
    __syncthreads();
    const float r = wsum(lane < (int)(blockDim.x >> 5) ? part[lane] : 0.0f);
    __syncthreads();
    return r;
}

__device__ __forceinline__ fn bmax(float v) -> float
{
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = wmax(v);
    if (lane == 0)
        part[warp] = v;
    __syncthreads();
    const float r = wmax(lane < (int)(blockDim.x >> 5) ? part[lane] : -FLT_MAX);
    __syncthreads();
    return r;
}

__device__ __forceinline__ fn sigm(float x) -> float
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ fn silu(float x) -> float
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ fn bf16_to_f32(u16 h) -> float
{
    return __uint_as_float((u32)h << 16);
}

__device__ __forceinline__ fn f32_to_bf16_bits(float v) -> u16
{
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const u16 *>(&b);
}

struct alignas(4) q8_blk
{
    __half2 ds;
    i8 qs[32];
};

static_assert(sizeof(q8_blk) == 36);

__device__ __forceinline__ fn q4_dp4a(int a, int b, int c) -> int
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const i8 *pa = reinterpret_cast<const i8 *>(&a);
    const i8 *pb = reinterpret_cast<const i8 *>(&b);
    return c + (int)pa[0] * (int)pb[0] + (int)pa[1] * (int)pb[1] +
           (int)pa[2] * (int)pb[2] + (int)pa[3] * (int)pb[3];
#endif
}

__device__ __forceinline__ fn store_q8_warp(float yv, q8_blk *dst, int lane)
    -> void
{
    const float amax = wmax(fabsf(yv));
    const float sum = wsum(yv);
    const float d = q8_1_finite(amax * (1.0f / 127.0f));
    dst->qs[lane] = q8_1_quant(yv, d, amax);
    if (lane == 0)
        dst->ds = q8_1_ds(d, sum);
}

__global__ fn k_hc_init(const float *__restrict__ embd,
                        float *__restrict__ res_hc, int n, int hc,
                        int n_tokens) -> void
{
    const size_t total = (size_t)n_tokens * hc * n;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const int i = (int)(idx % (size_t)n);
    const int t = (int)(idx / ((size_t)hc * n));
    res_hc[idx] = embd[(size_t)t * n + i];
}

__global__ fn __launch_bounds__(256)
k_hc_norm(const float *__restrict__ res_hc, const float *__restrict__ gamma,
          float *__restrict__ xn, q8_blk *__restrict__ xq_out,
          u16 *__restrict__ bf16_out, int n, int hc, float eps) -> void
{
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t)t * hc + c) * n;
    const float *x = res_hc + base;
    const float *g = gamma + (size_t)c * n;
    float *y = xn + base;
    u16 *yb = bf16_out ? (bf16_out + base) : nullptr;
    float ss = 0.0f;
    if ((n & 3) == 0 && n <= 4096 && !xq_out)
    {
        const int n4 = n >> 2;
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        const float4 *g4 = reinterpret_cast<const float4 *>(g);
        float4 *y4 = reinterpret_cast<float4 *>(y);
        uint2 *yb2 = yb ? reinterpret_cast<uint2 *>(yb) : nullptr;
        float4 xv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int idx4 = k * 256 + tid;
            if (idx4 < n4)
            {
                const float4 v = __ldg(x4 + idx4);
                xv[k] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        const float rs = rsqrtf(bsum(ss) / (float)n + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int idx4 = k * 256 + tid;
            if (idx4 < n4)
            {
                const float4 gv = __ldg(g4 + idx4);
                const float4 yv = make_float4(
                    xv[k].x * rs * gv.x, xv[k].y * rs * gv.y,
                    xv[k].z * rs * gv.z, xv[k].w * rs * gv.w);
                y4[idx4] = yv;
                if (yb2)
                {
                    const u32 p0 = (u32)f32_to_bf16_bits(yv.x) |
                                   ((u32)f32_to_bf16_bits(yv.y) << 16);
                    const u32 p1 = (u32)f32_to_bf16_bits(yv.z) |
                                   ((u32)f32_to_bf16_bits(yv.w) << 16);
                    yb2[idx4] = make_uint2(p0, p1);
                }
            }
        }
        return;
    }
    for (int i = tid; i < n; i += 256)
    {
        const float v = x[i];
        ss += v * v;
    }
    const float rs = rsqrtf(bsum(ss) / (float)n + eps);
    if (xq_out && (n & 31) == 0)
    {
        q8_blk *qb = xq_out + (base >> 5);
        for (int i0 = warp * 32; i0 < n; i0 += 256)
        {
            const int i = i0 + lane;
            const float yv = x[i] * rs * g[i];
            y[i] = yv;
            if (yb)
                yb[i] = f32_to_bf16_bits(yv);
            store_q8_warp(yv, qb + (i0 >> 5), lane);
        }
        return;
    }
    for (int i = tid; i < n; i += 256)
    {
        const float yv = x[i] * rs * g[i];
        y[i] = yv;
        if (yb)
            yb[i] = f32_to_bf16_bits(yv);
    }
}

__global__ fn k_hc_down_silu_fused(const float *__restrict__ lo_inj,
                                   float *__restrict__ lo,
                                   float *__restrict__ inj,
                                   u16 *__restrict__ lo_bf16, int lr, int hc)
    -> void
{
    const int stride = lr + hc;
    const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (r >= stride)
        return;
    const float v = lo_inj[(size_t)t * stride + r] * (1.0f / (float)hc);
    if (r < lr)
    {
        const float sv = silu(v);
        const size_t o = (size_t)t * lr + r;
        lo[o] = sv;
        if (lo_bf16)
            lo_bf16[o] = f32_to_bf16_bits(sv);
    }
    else if (inj)
        inj[(size_t)t * hc + (r - lr)] = v;
}

__global__ fn k_hc_down_silu_sep(float *__restrict__ lo,
                                 float *__restrict__ inj,
                                 u16 *__restrict__ lo_bf16, int lr, int hc)
    -> void
{
    const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    const float inv = 1.0f / (float)hc;
    if (r < lr)
    {
        const size_t o = (size_t)t * lr + r;
        const float sv = silu(lo[o] * inv);
        lo[o] = sv;
        if (lo_bf16)
            lo_bf16[o] = f32_to_bf16_bits(sv);
    }
    if (inj && r < hc)
        inj[(size_t)t * hc + r] *= inv;
}

__global__ fn k_hc_gate_mix_f4(const float4 *__restrict__ xn4,
                               const float4 *__restrict__ gate4,
                               float4 *__restrict__ mixed4, int n4, int hc)
    -> void
{
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i4 >= n4)
        return;
    const int t = (int)blockIdx.y;
    const size_t row4 = (size_t)t * hc * n4 + i4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c = 0; c < hc; ++c)
    {
        const size_t o = row4 + (size_t)c * n4;
        const float4 xv = __ldg(xn4 + o);
        const float4 gv = __ldg(gate4 + o);
        acc.x = fmaf(xv.x, sigm(gv.x), acc.x);
        acc.y = fmaf(xv.y, sigm(gv.y), acc.y);
        acc.z = fmaf(xv.z, sigm(gv.z), acc.z);
        acc.w = fmaf(xv.w, sigm(gv.w), acc.w);
    }
    const float inv = 1.0f / (float)hc;
    mixed4[(size_t)t * n4 + i4] =
        make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

__global__ fn k_hc_gate_mix(const float *__restrict__ xn,
                            const float *__restrict__ gate,
                            float *__restrict__ mixed, int n, int hc,
                            int n_tokens) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tokens * n;
    if (idx >= total)
        return;
    const int t = (int)(idx / (size_t)n);
    const int i = (int)(idx % (size_t)n);
    const size_t row = (size_t)t * hc * n;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c)
    {
        const size_t o = row + (size_t)c * n + i;
        acc += xn[o] * sigm(gate[o]);
    }
    mixed[idx] = acc * (1.0f / (float)hc);
}

__global__ fn k_hc_combine_f4(float4 *__restrict__ res4,
                              const float4 *__restrict__ bo4,
                              const float *__restrict__ inj, int n4, int hc)
    -> void
{
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i4 >= n4)
        return;
    const int c = (int)blockIdx.y;
    const int t = (int)blockIdx.z;
    const float w = 2.0f * sigm(__ldg(inj + (size_t)t * hc + c));
    const float4 bv = __ldg(bo4 + (size_t)t * n4 + i4);
    const size_t o = ((size_t)t * hc + c) * n4 + i4;
    const float4 rv = res4[o];
    res4[o] = make_float4(fmaf(bv.x, w, rv.x), fmaf(bv.y, w, rv.y),
                          fmaf(bv.z, w, rv.z), fmaf(bv.w, w, rv.w));
}

__global__ fn k_hc_combine(float *__restrict__ res_hc,
                           const float *__restrict__ bo,
                           const float *__restrict__ inj, int n, int hc,
                           int n_tokens) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tokens * hc * n;
    if (idx >= total)
        return;
    const int i = (int)(idx % (size_t)n);
    const size_t sc = idx / (size_t)n;
    const int c = (int)(sc % (size_t)hc);
    const int t = (int)(sc / (size_t)hc);
    const float w = 2.0f * sigm(inj[(size_t)t * hc + c]);
    res_hc[idx] = fmaf(bo[(size_t)t * n + i], w, res_hc[idx]);
}

__global__ fn __launch_bounds__(256)
k_hc_combine_norm(float *__restrict__ res_hc, const float *__restrict__ bo,
                  const float *__restrict__ inj,
                  const float *__restrict__ gamma, float *__restrict__ xn,
                  q8_blk *__restrict__ xq_out, u16 *__restrict__ bf16_out,
                  int n, int hc, float eps) -> void
{
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t)t * hc + c) * n;
    float *r = res_hc + base;
    const float *b = bo + (size_t)t * n;
    const float *g = gamma + (size_t)c * n;
    float *y = xn + base;
    u16 *yb = bf16_out ? (bf16_out + base) : nullptr;
    const float w = 2.0f * sigm(inj[(size_t)t * hc + c]);
    float ss = 0.0f;
    if ((n & 3) == 0 && n <= 4096 && !xq_out)
    {
        const int n4 = n >> 2;
        const float4 *b4 = reinterpret_cast<const float4 *>(b);
        float4 *r4 = reinterpret_cast<float4 *>(r);
        const float4 *g4 = reinterpret_cast<const float4 *>(g);
        float4 *y4 = reinterpret_cast<float4 *>(y);
        uint2 *yb2 = yb ? reinterpret_cast<uint2 *>(yb) : nullptr;
        float4 rv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int idx4 = k * 256 + tid;
            if (idx4 < n4)
            {
                const float4 bv = __ldg(b4 + idx4);
                const float4 ov = r4[idx4];
                const float4 nv = make_float4(
                    fmaf(bv.x, w, ov.x), fmaf(bv.y, w, ov.y),
                    fmaf(bv.z, w, ov.z), fmaf(bv.w, w, ov.w));
                r4[idx4] = nv;
                rv[k] = nv;
                ss += nv.x * nv.x + nv.y * nv.y + nv.z * nv.z + nv.w * nv.w;
            }
        }
        const float rs = rsqrtf(bsum(ss) / (float)n + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int idx4 = k * 256 + tid;
            if (idx4 < n4)
            {
                const float4 gv = __ldg(g4 + idx4);
                const float4 yv = make_float4(
                    rv[k].x * rs * gv.x, rv[k].y * rs * gv.y,
                    rv[k].z * rs * gv.z, rv[k].w * rs * gv.w);
                y4[idx4] = yv;
                if (yb2)
                {
                    const u32 p0 = (u32)f32_to_bf16_bits(yv.x) |
                                   ((u32)f32_to_bf16_bits(yv.y) << 16);
                    const u32 p1 = (u32)f32_to_bf16_bits(yv.z) |
                                   ((u32)f32_to_bf16_bits(yv.w) << 16);
                    yb2[idx4] = make_uint2(p0, p1);
                }
            }
        }
        return;
    }
    for (int i = tid; i < n; i += 256)
    {
        const float v = fmaf(b[i], w, r[i]);
        r[i] = v;
        ss += v * v;
    }
    const float rs = rsqrtf(bsum(ss) / (float)n + eps);
    if (xq_out && (n & 31) == 0)
    {
        q8_blk *qb = xq_out + (base >> 5);
        for (int i0 = warp * 32; i0 < n; i0 += 256)
        {
            const int i = i0 + lane;
            const float yv = r[i] * rs * g[i];
            y[i] = yv;
            if (yb)
                yb[i] = f32_to_bf16_bits(yv);
            store_q8_warp(yv, qb + (i0 >> 5), lane);
        }
        return;
    }
    for (int i = tid; i < n; i += 256)
    {
        const float yv = r[i] * rs * g[i];
        y[i] = yv;
        if (yb)
            yb[i] = f32_to_bf16_bits(yv);
    }
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_hc_down_silu_bf16(const u16 *__restrict__ w, const float *__restrict__ xn,
                    float *__restrict__ lo, float *__restrict__ inj,
                    int hc_dim, int lr, int hc) -> void
{
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const u16 *wr = w + (size_t)row * hc_dim;
    float acc[NT] = {};
    for (int c = threadIdx.x * 8; c < hc_dim; c += 2048)
    {
        const uint4 pk = *reinterpret_cast<const uint4 *>(wr + c);
        const u32 p[4] = {pk.x, pk.y, pk.z, pk.w};
        float wf[8];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            wf[2 * k] = bf16_to_f32((u16)(p[k] & 0xffffu));
            wf[2 * k + 1] = bf16_to_f32((u16)(p[k] >> 16));
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const float4 x0 = *reinterpret_cast<const float4 *>(
                xn + (size_t)t * hc_dim + c);
            const float4 x1 = *reinterpret_cast<const float4 *>(
                xn + (size_t)t * hc_dim + c + 4);
            acc[t] = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y,
                     fmaf(wf[2], x0.z, fmaf(wf[3], x0.w, acc[t]))));
            acc[t] = fmaf(wf[4], x1.x, fmaf(wf[5], x1.y,
                     fmaf(wf[6], x1.z, fmaf(wf[7], x1.w, acc[t]))));
        }
    }
    __shared__ float part[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const float v = wsum(acc[t]);
        if (lane == 0)
            part[t][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < NT)
    {
        float s = 0.0f;
#pragma unroll
        for (int w0 = 0; w0 < 8; ++w0)
            s += part[lane][w0];
        const float v = s / (float)hc;
        if (row < lr)
            lo[(size_t)lane * lr + row] = silu(v);
        else if (inj)
            inj[(size_t)lane * hc + (row - lr)] = v;
    }
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_hc_up_gate_mix_bf16(const u16 *__restrict__ w_up,
                      const float *__restrict__ lo,
                      const float *__restrict__ xn,
                      float *__restrict__ mixed, int n, int hc, int lr) -> void
{
    extern __shared__ float slo[];
    const int total_lo = NT * lr;
    for (int k = threadIdx.x; k < total_lo; k += 256)
        slo[k] = lo[k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= n)
        return;
    float mix[NT] = {};
    for (int c = 0; c < hc; ++c)
    {
        const u16 *wr = w_up + ((size_t)c * n + i) * lr;
        float acc[NT] = {};
        for (int k = lane * 8; k < lr; k += 256)
        {
            const uint4 pk = *reinterpret_cast<const uint4 *>(wr + k);
            const u32 p[4] = {pk.x, pk.y, pk.z, pk.w};
            float wf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                wf[2 * j] = bf16_to_f32((u16)(p[j] & 0xffffu));
                wf[2 * j + 1] = bf16_to_f32((u16)(p[j] >> 16));
            }
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const float4 l0 = *reinterpret_cast<const float4 *>(
                    slo + t * lr + k);
                const float4 l1 = *reinterpret_cast<const float4 *>(
                    slo + t * lr + k + 4);
                acc[t] = fmaf(wf[0], l0.x, fmaf(wf[1], l0.y,
                         fmaf(wf[2], l0.z, fmaf(wf[3], l0.w, acc[t]))));
                acc[t] = fmaf(wf[4], l1.x, fmaf(wf[5], l1.y,
                         fmaf(wf[6], l1.z, fmaf(wf[7], l1.w, acc[t]))));
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const float g = wsum(acc[t]);
            if (lane == 0)
                mix[t] += xn[((size_t)t * hc + c) * n + i] * sigm(g);
        }
    }
    if (lane == 0)
    {
        const float inv = 1.0f / (float)hc;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            mixed[(size_t)t * n + i] = mix[t] * inv;
    }
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_hc_down_silu_q8_0(const u8 *__restrict__ w, const q8_blk *__restrict__ xq,
                    float *__restrict__ lo, float *__restrict__ inj, int nb,
                    int lr, int hc, int total_rows) -> void
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= total_rows)
        return;
    const int grp = lane >> 3, sub = lane & 7;
    const u8 *w_row = w + (size_t)row * (size_t)nb * 34u;
    float acc[NT] = {};
    for (int b = grp; b < nb; b += 4)
    {
        const u8 *bp = w_row + (size_t)b * 34u;
        const float dw =
            __half2float(__ushort_as_half(*reinterpret_cast<const u16 *>(bp)));
        const u16 *qp = reinterpret_cast<const u16 *>(bp + 2 + sub * 4);
        const int w4 = (int)((u32)qp[0] | ((u32)qp[1] << 16));
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const q8_blk *xb = xq + (size_t)t * nb + b;
            const int x4 = *reinterpret_cast<const int *>(xb->qs + sub * 4);
            int dp = q4_dp4a(w4, x4, 0);
            dp += __shfl_xor_sync(0xffffffffu, dp, 4);
            dp += __shfl_xor_sync(0xffffffffu, dp, 2);
            dp += __shfl_xor_sync(0xffffffffu, dp, 1);
            if (sub == 0)
                acc[t] = fmaf(dw * __low2float(xb->ds), (float)dp, acc[t]);
        }
    }
    const float inv_hc = 1.0f / (float)hc;
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const float v = wsum(acc[t]) * inv_hc;
        if (lane == 0)
        {
            if (row < lr)
                lo[(size_t)t * lr + row] = silu(v);
            else if (inj)
                inj[(size_t)t * hc + (row - lr)] = v;
        }
    }
}

template <int NT>
__global__ fn __launch_bounds__(128)
k_hc_down_silu_q8p(const int *__restrict__ w_qs, const __half *__restrict__ w_d,
                   const q8_blk *__restrict__ xq, float *__restrict__ lo,
                   float *__restrict__ inj, int nb, int lr, int hc,
                   int total_rows) -> void
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= total_rows)
        return;
    const int grp = lane >> 1, sub = lane & 1;
    const size_t row_b = (size_t)row * (size_t)nb;
    float acc[NT] = {};
    for (int b0 = 0; b0 < nb; b0 += 16)
    {
        const int b = b0 + grp;
        const bool in_b = b < nb;
        const int4 w16 =
            in_b ? __ldg(reinterpret_cast<const int4 *>(
                       w_qs + (row_b + (size_t)b) * 8u + sub * 4))
                 : make_int4(0, 0, 0, 0);
        const float dw =
            in_b ? __half2float(__ldg(w_d + row_b + b)) : 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const q8_blk *xb = xq + (size_t)t * nb + (in_b ? b : 0);
            const int *xp = reinterpret_cast<const int *>(xb->qs + sub * 16);
            int dp = 0;
            if (in_b)
            {
                dp = q4_dp4a(w16.x, __ldg(xp), 0);
                dp = q4_dp4a(w16.y, __ldg(xp + 1), dp);
                dp = q4_dp4a(w16.z, __ldg(xp + 2), dp);
                dp = q4_dp4a(w16.w, __ldg(xp + 3), dp);
            }
            dp += __shfl_xor_sync(0xffffffffu, dp, 1);
            if (in_b && sub == 0)
                acc[t] = fmaf(dw * __low2float(xb->ds), (float)dp, acc[t]);
        }
    }
    const float inv_hc = 1.0f / (float)hc;
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const float v = wsum(acc[t]) * inv_hc;
        if (lane == 0)
        {
            if (row < lr)
                lo[(size_t)t * lr + row] = silu(v);
            else if (inj)
                inj[(size_t)t * hc + (row - lr)] = v;
        }
    }
}

template <int NT>
__global__ fn __launch_bounds__(128)
k_hc_up_gate_mix_q8p(const int *__restrict__ w_qs,
                     const __half *__restrict__ w_d,
                     const float *__restrict__ lo,
                     const float *__restrict__ xn, float *__restrict__ mixed,
                     int n, int hc, int lr) -> void
{
    extern __shared__ int4 up_smem[];
    i8 *sx = reinterpret_cast<i8 *>(up_smem);
    const int nb_lo = lr >> 5;
    float *sd = reinterpret_cast<float *>(sx + (size_t)NT * lr);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int total_b = NT * nb_lo;
    for (int idx = warp; idx < total_b; idx += 4)
    {
        const int t = idx / nb_lo, b = idx % nb_lo;
        const float v = lo[(size_t)t * lr + b * 32 + lane];
        const float amax = wmax(fabsf(v));
        const float d = q8_1_finite(amax * (1.0f / 127.0f));
        sx[(size_t)idx * 32 + lane] = q8_1_quant(v, d, amax);
        if (lane == 0)
            sd[idx] = d;
    }
    __syncthreads();
    const int i = blockIdx.x * 4 + warp;
    if (i >= n)
        return;
    const float inv = 1.0f / (float)hc;
    if (nb_lo == 8 && hc == 4)
    {
        const int half_w = lane >> 4, grp = (lane >> 1) & 7, sub = lane & 1;
        int4 xv[NT];
        float xds[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            xv[t] = *reinterpret_cast<const int4 *>(
                sx + ((size_t)t * 8 + grp) * 32 + sub * 16);
            xds[t] = sd[t * 8 + grp];
        }
        float mix[NT] = {};
#pragma unroll
        for (int cc = 0; cc < 4; cc += 2)
        {
            const int c = cc + half_w;
            const size_t row_b = ((size_t)c * n + i) * 8u + (size_t)grp;
            const int4 w16 = __ldg(reinterpret_cast<const int4 *>(
                w_qs + row_b * 8u + sub * 4));
            const float dw = __half2float(__ldg(w_d + row_b));
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                int dp = q4_dp4a(w16.x, xv[t].x, 0);
                dp = q4_dp4a(w16.y, xv[t].y, dp);
                dp = q4_dp4a(w16.z, xv[t].z, dp);
                dp = q4_dp4a(w16.w, xv[t].w, dp);
                dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                float g = (sub == 0) ? (dw * xds[t] * (float)dp) : 0.0f;
                g += __shfl_xor_sync(0xffffffffu, g, 8);
                g += __shfl_xor_sync(0xffffffffu, g, 4);
                g += __shfl_xor_sync(0xffffffffu, g, 2);
                const float g1 = __shfl_xor_sync(0xffffffffu, g, 16);
                if (lane == 0)
                    mix[t] += xn[((size_t)t * 4 + cc) * n + i] * sigm(g) +
                              xn[((size_t)t * 4 + cc + 1) * n + i] *
                                  sigm(g1);
            }
        }
        if (lane == 0)
        {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                mixed[(size_t)t * n + i] = mix[t] * inv;
        }
        return;
    }
    const int grp = lane >> 1, sub = lane & 1;
    float mix[NT] = {};
    for (int c = 0; c < hc; ++c)
    {
        const size_t row_b = ((size_t)c * n + i) * (size_t)nb_lo;
        const int *qs_row = w_qs + row_b * 8u;
        const __half *d_row = w_d + row_b;
        float acc[NT] = {};
        for (int b0 = 0; b0 < nb_lo; b0 += 16)
        {
            const int b = b0 + grp;
            const bool in_b = b < nb_lo;
            const int4 w16 =
                in_b ? __ldg(reinterpret_cast<const int4 *>(
                           qs_row + (size_t)b * 8u + sub * 4))
                     : make_int4(0, 0, 0, 0);
            const float dw = in_b ? __half2float(__ldg(d_row + b)) : 0.0f;
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const int4 xv =
                    in_b ? *reinterpret_cast<const int4 *>(
                               sx + ((size_t)t * nb_lo + b) * 32 + sub * 16)
                         : make_int4(0, 0, 0, 0);
                int dp = 0;
                if (in_b)
                {
                    dp = q4_dp4a(w16.x, xv.x, 0);
                    dp = q4_dp4a(w16.y, xv.y, dp);
                    dp = q4_dp4a(w16.z, xv.z, dp);
                    dp = q4_dp4a(w16.w, xv.w, dp);
                }
                dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                if (in_b && sub == 0)
                    acc[t] = fmaf(dw * sd[t * nb_lo + b], (float)dp, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const float g = wsum(acc[t]);
            if (lane == 0)
                mix[t] += xn[((size_t)t * hc + c) * n + i] * sigm(g);
        }
    }
    if (lane == 0)
    {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            mixed[(size_t)t * n + i] = mix[t] * inv;
    }
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_hc_up_gate_mix_q8_0(const u8 *__restrict__ w_up,
                      const float *__restrict__ lo,
                      const float *__restrict__ xn,
                      float *__restrict__ mixed, int n, int hc, int lr) -> void
{
    extern __shared__ q8_blk slo_q[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb_lo = lr >> 5;
    const int total_b = NT * nb_lo;
    for (int idx = warp; idx < total_b; idx += 8)
    {
        const int t = idx / nb_lo, b = idx % nb_lo;
        const float v = lo[(size_t)t * lr + b * 32 + lane];
        store_q8_warp(v, slo_q + idx, lane);
    }
    __syncthreads();
    const int i = blockIdx.x * 8 + warp;
    if (i >= n)
        return;
    const int grp = lane >> 3, sub = lane & 7;
    const size_t row_bytes = (size_t)nb_lo * 34u;
    float mix[NT] = {};
    for (int c = 0; c < hc; ++c)
    {
        const u8 *w_row = w_up + ((size_t)c * n + i) * row_bytes;
        float acc[NT] = {};
        for (int b = grp; b < nb_lo; b += 4)
        {
            const u8 *bp = w_row + (size_t)b * 34u;
            const float dw = __half2float(
                __ushort_as_half(*reinterpret_cast<const u16 *>(bp)));
            const u16 *qp = reinterpret_cast<const u16 *>(bp + 2 + sub * 4);
            const int w4 = (int)((u32)qp[0] | ((u32)qp[1] << 16));
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const q8_blk *xb = slo_q + t * nb_lo + b;
                const int x4 =
                    *reinterpret_cast<const int *>(xb->qs + sub * 4);
                int dp = q4_dp4a(w4, x4, 0);
                dp += __shfl_xor_sync(0xffffffffu, dp, 4);
                dp += __shfl_xor_sync(0xffffffffu, dp, 2);
                dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                if (sub == 0)
                    acc[t] = fmaf(dw * __low2float(xb->ds), (float)dp, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const float g = wsum(acc[t]);
            if (lane == 0)
                mix[t] += xn[((size_t)t * hc + c) * n + i] * sigm(g);
        }
    }
    if (lane == 0)
    {
        const float inv = 1.0f / (float)hc;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            mixed[(size_t)t * n + i] = mix[t] * inv;
    }
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_bf16_gemv(const u16 *__restrict__ w, const float *__restrict__ x,
            float *__restrict__ y, int n_in, int n_out) -> void
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= n_out)
        return;
    const u16 *wr = w + (size_t)row * n_in;
    float acc[NT] = {};
    if ((n_in & 7) == 0)
    {
        for (int c = lane * 8; c < n_in; c += 256)
        {
            const uint4 pk = *reinterpret_cast<const uint4 *>(wr + c);
            const u32 p[4] = {pk.x, pk.y, pk.z, pk.w};
            float wf[8];
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                wf[2 * k] = bf16_to_f32((u16)(p[k] & 0xffffu));
                wf[2 * k + 1] = bf16_to_f32((u16)(p[k] >> 16));
            }
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const float4 x0 = *reinterpret_cast<const float4 *>(
                    x + (size_t)t * n_in + c);
                const float4 x1 = *reinterpret_cast<const float4 *>(
                    x + (size_t)t * n_in + c + 4);
                acc[t] = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y,
                         fmaf(wf[2], x0.z, fmaf(wf[3], x0.w, acc[t]))));
                acc[t] = fmaf(wf[4], x1.x, fmaf(wf[5], x1.y,
                         fmaf(wf[6], x1.z, fmaf(wf[7], x1.w, acc[t]))));
            }
        }
    }
    else
    {
        for (int c = lane * 2; c < n_in; c += 64)
        {
            const u32 packed = *reinterpret_cast<const u32 *>(wr + c);
            const float w0 = bf16_to_f32((u16)(packed & 0xffffu));
            const float w1 = bf16_to_f32((u16)(packed >> 16));
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const float2 xv = *reinterpret_cast<const float2 *>(
                    x + (size_t)t * n_in + c);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const float v = wsum(acc[t]);
        if (lane == 0)
            y[(size_t)t * n_out + row] = v;
    }
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_f32_gemv(const float *__restrict__ w, const float *__restrict__ x,
           float *__restrict__ y, int n_in, int n_out) -> void
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= n_out)
        return;
    const float *wr = w + (size_t)row * n_in;
    float acc[NT] = {};
    if ((n_in & 3) == 0)
    {
        for (int c = lane * 4; c < n_in; c += 128)
        {
            const float4 wv = *reinterpret_cast<const float4 *>(wr + c);
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const float4 xv = *reinterpret_cast<const float4 *>(
                    x + (size_t)t * n_in + c);
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y,
                         fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
            }
        }
    }
    else
    {
        for (int c = lane * 2; c < n_in; c += 64)
        {
            const float2 wv = *reinterpret_cast<const float2 *>(wr + c);
#pragma unroll
            for (int t = 0; t < NT; ++t)
            {
                const float2 xv = *reinterpret_cast<const float2 *>(
                    x + (size_t)t * n_in + c);
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, acc[t]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const float v = wsum(acc[t]);
        if (lane == 0)
            y[(size_t)t * n_out + row] = v;
    }
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_f32_gemv_pair(const float *__restrict__ w0, const float *__restrict__ w1,
                const float *__restrict__ x, float *__restrict__ y0,
                float *__restrict__ y1, int n_in, int n_out0, int n_out1)
    -> void
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = blockIdx.x * 8 + warp;
    if (gid >= n_out0 + n_out1)
        return;
    const bool is1 = gid >= n_out0;
    const int row = is1 ? (gid - n_out0) : gid;
    const float *wr = (is1 ? w1 : w0) + (size_t)row * n_in;
    float *yd = is1 ? y1 : y0;
    const int stride = is1 ? n_out1 : n_out0;
    float acc[NT] = {};
    for (int c = lane * 4; c < n_in; c += 128)
    {
        const float4 wv = *reinterpret_cast<const float4 *>(wr + c);
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const float4 xv =
                *reinterpret_cast<const float4 *>(x + (size_t)t * n_in + c);
            acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y,
                     fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const float v = wsum(acc[t]);
        if (lane == 0)
            yd[(size_t)t * stride + row] = v;
    }
}

__global__ fn k_f32_to_bf16(const float *__restrict__ src,
                            u16 *__restrict__ dst, size_t n) -> void
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = f32_to_bf16_bits(src[i]);
}

__global__ fn k_f32_to_f16(const float *__restrict__ src,
                           __half *__restrict__ dst, size_t n) -> void
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2half_rn(src[i]);
}

__global__ fn k_bf16_to_f16(const u16 *__restrict__ src,
                            __half *__restrict__ dst, size_t n) -> void
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2half_rn(bf16_to_f32(src[i]));
}

__global__ fn __launch_bounds__(256)
k_ple_gate_norm(const float *__restrict__ key, const float *__restrict__ val,
                const float *__restrict__ hidden,
                const float *__restrict__ norm_key,
                const float *__restrict__ norm_query,
                const float *__restrict__ norm_conv,
                float *__restrict__ gated_out, float *__restrict__ norm_out,
                int n, int hc, float eps) -> void
{
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t base = ((size_t)t * hc + c) * n;
    const float *kp = key + base;
    const float *hp = hidden + base;
    const float *vp = val + (size_t)t * n;
    const float *nk = norm_key + (size_t)c * n;
    const float *nq = norm_query + (size_t)c * n;
    const float *nc = norm_conv + (size_t)c * n;
    float *go = gated_out + base;
    float *no = norm_out + base;

    float kss = 0.0f, qss = 0.0f;
    for (int i = tid; i < n; i += 256)
    {
        const float kv = kp[i], hv = hp[i];
        kss += kv * kv;
        qss += hv * hv;
    }
    const float rk = rsqrtf(bsum(kss) / (float)n + eps);
    const float rq = rsqrtf(bsum(qss) / (float)n + eps);

    float dot = 0.0f;
    for (int i = tid; i < n; i += 256)
        dot += (kp[i] * rk * nk[i]) * (hp[i] * rq * nq[i]);
    const float s = bsum(dot) * rsqrtf((float)n);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float gate = sigm(sgn * mag);

    float gss = 0.0f;
    for (int i = tid; i < n; i += 256)
    {
        const float gv = vp[i] * gate;
        go[i] = gv;
        gss += gv * gv;
    }
    const float rc = rsqrtf(bsum(gss) / (float)n + eps);
    for (int i = tid; i < n; i += 256)
        no[i] = go[i] * rc * nc[i];
}

__global__ fn __launch_bounds__(256)
k_ple_conv_add(const float *__restrict__ hidden,
               const float *__restrict__ gated,
               const float *__restrict__ norm_in,
               const float *__restrict__ conv_w,
               const float *__restrict__ conv_hist, float *__restrict__ out_hc,
               int hc_dim, int kern, int dil, int hist, int n_tokens) -> void
{
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= hc_dim || t >= n_tokens)
        return;
    const float *w = conv_w + (size_t)ch * kern;
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k)
    {
        const int src_t = t - (kern - 1 - k) * dil;
        const float x = src_t >= 0
                            ? norm_in[(size_t)src_t * hc_dim + ch]
                            : conv_hist[(size_t)(hist + src_t) * hc_dim + ch];
        acc = fmaf(w[k], x, acc);
    }
    const size_t o = (size_t)t * hc_dim + ch;
    out_hc[o] = hidden[o] + gated[o] + silu(acc);
}

__global__ fn k_ple_hist_shift(float *__restrict__ conv_hist,
                               const float *__restrict__ norm_in, int hc_dim,
                               int hist, int n_tokens) -> void
{
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= hc_dim)
        return;
    if (n_tokens >= hist)
    {
        const int src0 = n_tokens - hist;
        for (int h = 0; h < hist; ++h)
            conv_hist[(size_t)h * hc_dim + ch] =
                norm_in[(size_t)(src0 + h) * hc_dim + ch];
        return;
    }
    const int keep = hist - n_tokens;
    for (int h = 0; h < keep; ++h)
        conv_hist[(size_t)h * hc_dim + ch] =
            conv_hist[(size_t)(h + n_tokens) * hc_dim + ch];
    for (int t = 0; t < n_tokens; ++t)
        conv_hist[(size_t)(keep + t) * hc_dim + ch] =
            norm_in[(size_t)t * hc_dim + ch];
}

__global__ fn k_split_qkvz(const float *__restrict__ qkvz,
                           float *__restrict__ qkv, float *__restrict__ z,
                           int c_dim, int v_dim, int n_tokens) -> void
{
    const int stride = c_dim + v_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tokens * stride;
    if (idx >= total)
        return;
    const int t = (int)(idx / (size_t)stride);
    const int r = (int)(idx % (size_t)stride);
    if (r < c_dim)
        qkv[(size_t)t * c_dim + r] = qkvz[idx];
    else
        z[(size_t)t * v_dim + (r - c_dim)] = qkvz[idx];
}

__global__ fn k_split_ba(const float *__restrict__ ba,
                         float *__restrict__ alpha, float *__restrict__ beta,
                         float *__restrict__ ab_out, int n_v,
                         int n_tokens) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tokens * n_v;
    if (idx >= total)
        return;
    const int t = (int)(idx / (size_t)n_v);
    const int h = (int)(idx % (size_t)n_v);
    const float b = ba[(size_t)t * (2 * n_v) + h];
    const float a = ba[(size_t)t * (2 * n_v) + n_v + h];
    if (beta)
        beta[idx] = b;
    if (alpha)
        alpha[idx] = a;
    if (ab_out)
    {
        ab_out[(size_t)t * (2 * n_v) + h] = a;
        ab_out[(size_t)t * (2 * n_v) + n_v + h] = b;
    }
}

__global__ fn k_split_qkvz_ba_save(const float *__restrict__ qkvz,
                                   const float *__restrict__ ba,
                                   float *__restrict__ qkv,
                                   float *__restrict__ z,
                                   float *__restrict__ alpha,
                                   float *__restrict__ beta,
                                   float *__restrict__ qkv_save,
                                   float *__restrict__ alpha_save,
                                   float *__restrict__ beta_save, int c_dim,
                                   int v_dim, int n_v, int n_tokens) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = c_dim + v_dim;
    const size_t total = (size_t)n_tokens * stride;
    if (idx < total)
    {
        const int t = (int)(idx / (size_t)stride);
        const int r = (int)(idx % (size_t)stride);
        const float val = qkvz[idx];
        if (r < c_dim)
        {
            const size_t qo = (size_t)t * c_dim + r;
            qkv[qo] = val;
            if (qkv_save)
                qkv_save[qo] = val;
        }
        else
            z[(size_t)t * v_dim + (r - c_dim)] = val;
    }
    if (ba && idx < (size_t)n_tokens * n_v)
    {
        const int t = (int)(idx / (size_t)n_v);
        const int h = (int)(idx % (size_t)n_v);
        const float b = ba[(size_t)t * (2 * n_v) + h];
        const float a = ba[(size_t)t * (2 * n_v) + n_v + h];
        beta[idx] = b;
        alpha[idx] = a;
        if (beta_save)
            beta_save[idx] = b;
        if (alpha_save)
            alpha_save[idx] = a;
    }
}

__global__ fn __launch_bounds__(128)
k_gdn_norm_sigmoid(const float *__restrict__ o, const float *__restrict__ z,
                   const float *__restrict__ gamma, float *__restrict__ out,
                   int n_v, int hs, float eps, int z_stride) -> void
{
    const int row = blockIdx.x, i = threadIdx.x;
    const size_t off = (size_t)row * hs + i;
    const size_t z_off = z_stride > 0
                             ? (size_t)(row / n_v) * (size_t)z_stride +
                                   (size_t)(row % n_v) * (size_t)hs + i
                             : off;
    const float v = o[off];
    const float rs = rsqrtf(bsum(v * v) / (float)hs + eps);
    out[off] = v * rs * gamma[i] * sigm(z[z_off]);
}

__global__ fn __launch_bounds__(128)
k_gdn_norm_sigmoid_q8_1(const float *__restrict__ o,
                        const float *__restrict__ z,
                        const float *__restrict__ gamma,
                        q8_blk *__restrict__ xq_out, int hs, float eps) -> void
{
    const int row = blockIdx.x, i = threadIdx.x;
    const int warp = i >> 5, lane = i & 31;
    const size_t off = (size_t)row * hs + i;
    const float v = o[off];
    const float rs = rsqrtf(bsum(v * v) / (float)hs + eps);
    const float yv = v * rs * gamma[i] * sigm(z[off]);
    store_q8_warp(yv, xq_out + (size_t)row * (hs >> 5) + warp, lane);
}

__device__ __forceinline__ fn idx_norm_rope(float v, const float *w, int pos,
                                            int idx_dim, int n_rot, float eps,
                                            float rope_base, float *buf)
    -> float
{
    const int i = threadIdx.x;
    const float ms = bsum(v * v) / (float)idx_dim;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < n_rot)
    {
        cx double two_pi = 6.283185307179586476925286766559;
        const int half = n_rot / 2;
        const int k = i % half;
        const double freq = pow((double)rope_base, -2.0 * (double)k / (double)n_rot);
        const float theta = (float)fmod((double)pos * freq, two_pi);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = buf[k], x1 = buf[k + half];
        out = i < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

__global__ fn __launch_bounds__(128)
k_qsa_prep_pool(const float *__restrict__ idx_q_raw,
                const float *__restrict__ idx_k_raw,
                const float *__restrict__ qn, const float *__restrict__ kn,
                float *__restrict__ q_out, __half *__restrict__ k_ring,
                int ring_rows, __half *__restrict__ k_pooled,
                const i32 *__restrict__ pos, int idx_h, int idx_dim, int n_rot,
                int pool, float eps, float rope_base, int part_base) -> void
{
    const int t = blockIdx.x, part = part_base + (int)blockIdx.y,
              i = threadIdx.x;
    if (i >= idx_dim)
        return;
    const int pos0 = pos[0], p = pos[t];
    __shared__ float buf[256];
    if (part < idx_h)
    {
        const float v =
            idx_q_raw[((size_t)t * idx_h + part) * idx_dim + i];
        q_out[((size_t)t * idx_h + part) * idx_dim + i] =
            idx_norm_rope(v, qn, p, idx_dim, n_rot, eps, rope_base, buf);
    }
    else if (part == idx_h)
    {
        k_ring[(size_t)(p % ring_rows) * idx_dim + i] =
            __float2half_rn(idx_k_raw[(size_t)t * idx_dim + i]);
    }
    else
    {
        if ((p + 1) % pool != 0)
            return;
        float sum = 0.0f;
        const int p_first = p - (pool - 1);
        for (int m = 0; m < pool; ++m)
        {
            const int pm = p_first + m;
            const __half kh =
                pm >= pos0
                    ? __float2half_rn(
                          idx_k_raw[(size_t)(pm - pos0) * idx_dim + i])
                    : k_ring[(size_t)(pm % ring_rows) * idx_dim + i];
            sum += __half2float(kh);
        }
        const float mean = sum / (float)pool;
        const int j = (p + 1) / pool - 1;
        k_pooled[(size_t)j * idx_dim + i] = __float2half_rn(
            idx_norm_rope(mean, kn, p_first, idx_dim, n_rot, eps, rope_base,
                          buf));
    }
}

__global__ fn __launch_bounds__(256)
k_qsa_score(const float *__restrict__ q_idx,
            const __half *__restrict__ k_pooled, float *__restrict__ scores,
            const i32 *__restrict__ pos, int max_pools, int idx_h, int idx_dim,
            int pool, int top_p) -> void
{
    const int t = blockIdx.y;
    const int p = pos[t], nv = (p + 1) / pool;
    if (nv <= top_p)
        return;
    __shared__ float qs[1024];
    const int qlen = idx_h * idx_dim;
    for (int k = threadIdx.x; k < qlen; k += 256)
        qs[k] = q_idx[(size_t)t * qlen + k];
    __syncthreads();
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= nv)
        return;
    const __half *kp = k_pooled + (size_t)j * idx_dim;
    const float inv = rsqrtf((float)idx_dim);
    float total = 0.0f;
    for (int h = 0; h < idx_h; ++h)
    {
        float d = 0.0f;
        const float *qh = qs + h * idx_dim;
        for (int c = 0; c < idx_dim; c += 2)
        {
            const float2 kv =
                __half22float2(*reinterpret_cast<const __half2 *>(kp + c));
            d = fmaf(qh[c], kv.x, fmaf(qh[c + 1], kv.y, d));
        }
        total += fmaxf(d, 0.0f) * inv;
    }
    scores[(size_t)t * max_pools + j] = total;
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_qsa_score_decode(const float *__restrict__ q_idx,
                   const __half *__restrict__ k_pooled,
                   float *__restrict__ scores, const i32 *__restrict__ pos,
                   int max_pools, int idx_h, int pool, int top_p) -> void
{
    extern __shared__ float qs[];
    int nv_arr[NT];
    int max_nv = 0;
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const int nv = (pos[t] + 1) / pool;
        nv_arr[t] = nv;
        if (nv > max_nv)
            max_nv = nv;
    }
    if (max_nv <= top_p)
        return;
    const int qlen = idx_h * 128;
    const int qtot = NT * qlen;
    for (int k = threadIdx.x; k < qtot; k += 256)
    {
        const int h_idx = k >> 7;
        const int c = k & 127;
        qs[h_idx * 144 + c + ((c >> 5) << 2)] = q_idx[k];
    }
    __syncthreads();
    const int sw = threadIdx.x >> 4, l = threadIdx.x & 15;
    const u32 sw_mask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;
    const float inv = rsqrtf(128.0f);
    const int c_pad = l * 8 + ((l >> 2) << 2);
    const int j_base = (int)blockIdx.x * 128;
    for (int jp = 0; jp < 8; ++jp)
    {
        const int j = j_base + jp * 16 + sw;
        if (j >= max_nv)
            break;
        const uint4 pk = *reinterpret_cast<const uint4 *>(
            k_pooled + (size_t)j * 128 + l * 8);
        const float2 k0 =
            __half22float2(*reinterpret_cast<const __half2 *>(&pk.x));
        const float2 k1 =
            __half22float2(*reinterpret_cast<const __half2 *>(&pk.y));
        const float2 k2 =
            __half22float2(*reinterpret_cast<const __half2 *>(&pk.z));
        const float2 k3 =
            __half22float2(*reinterpret_cast<const __half2 *>(&pk.w));
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            if (nv_arr[t] <= top_p || j >= nv_arr[t])
                continue;
            float total = 0.0f;
            const float *qt = qs + t * idx_h * 144 + c_pad;
            if (idx_h == 4)
            {
#pragma unroll
                for (int h = 0; h < 4; ++h)
                {
                    const float *qh = qt + h * 144;
                    const float4 q0 = *reinterpret_cast<const float4 *>(qh);
                    const float4 q1 = *reinterpret_cast<const float4 *>(qh + 4);
                    float d = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y,
                              fmaf(q0.z, k1.x, fmaf(q0.w, k1.y, 0.0f))));
                    d = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y,
                        fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, d))));
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1)
                        d += __shfl_xor_sync(sw_mask, d, o);
                    total += fmaxf(d, 0.0f) * inv;
                }
            }
            else
            {
                for (int h = 0; h < idx_h; ++h)
                {
                    const float *qh = qt + h * 144;
                    const float4 q0 = *reinterpret_cast<const float4 *>(qh);
                    const float4 q1 = *reinterpret_cast<const float4 *>(qh + 4);
                    float d = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y,
                              fmaf(q0.z, k1.x, fmaf(q0.w, k1.y, 0.0f))));
                    d = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y,
                        fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, d))));
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1)
                        d += __shfl_xor_sync(sw_mask, d, o);
                    total += fmaxf(d, 0.0f) * inv;
                }
            }
            if (l == 0)
                scores[(size_t)t * max_pools + j] = total;
        }
    }
}

__global__ fn __launch_bounds__(128)
k_qsa_score_prefill_mma(const float *__restrict__ q_idx,
                        const __half *__restrict__ q_f16,
                        const __half *__restrict__ k_pooled,
                        float *__restrict__ scores, const i32 *__restrict__ pos,
                        int n_tokens, int max_pools, int pool, int top_p,
                        int t_span)
    -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int j0 = (int)blockIdx.x * 64;
    const int t_start = (int)blockIdx.y * t_span;
    const int t_end = min(n_tokens, t_start + t_span);
    if (t_start >= t_end)
        return;
    const int max_nv = (pos[t_end - 1] + 1) / pool;
    if (max_nv <= top_p || j0 >= max_nv)
        return;

    __shared__ alignas(16) __half sm_k[64][136];
    __shared__ alignas(16) __half sm_q[64][136];
    __shared__ alignas(16) float sm_acc[4][16][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    for (int idx = tid; idx < 64 * 16; idx += 128)
    {
        const int kj = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const int j = j0 + kj;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (j < max_nv)
            v = *reinterpret_cast<const uint4 *>(k_pooled + (size_t)j * 128 +
                                                 c8);
        *reinterpret_cast<uint4 *>(&sm_k[kj][c8]) = v;
    }
    __syncthreads();

    const float inv = rsqrtf(128.0f);
    for (int t0 = t_start; t0 < t_end; t0 += 16)
    {
        const int nt = min(16, t_end - t0);
        const int n_qrows = nt * 4;
        const int sub_max_nv = (pos[t0 + nt - 1] + 1) / pool;
        if (sub_max_nv > top_p && j0 < sub_max_nv)
        {
            if (q_f16)
            {
                const __half *qb = q_f16 + (size_t)t0 * 512;
                for (int idx = tid; idx < 64 * 16; idx += 128)
                {
                    const int qr = idx >> 4;
                    const int c8 = (idx & 15) * 8;
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (qr < n_qrows)
                        v = *reinterpret_cast<const uint4 *>(
                            qb + (size_t)qr * 128 + c8);
                    *reinterpret_cast<uint4 *>(&sm_q[qr][c8]) = v;
                }
            }
            else
            {
                for (int idx = tid; idx < 64 * 4; idx += 128)
                {
                    const int qr = idx >> 2;
                    const int c32 = (idx & 3) * 32;
                    for (int u = 0; u < 32; u += 4)
                    {
                        __half2 h0 = __float2half2_rn(0.0f);
                        __half2 h1 = __float2half2_rn(0.0f);
                        if (qr < n_qrows)
                        {
                            const float4 qf = *reinterpret_cast<const float4 *>(
                                q_idx + ((size_t)t0 * 4 + qr) * 128 + c32 + u);
                            h0 = __floats2half2_rn(qf.x, qf.y);
                            h1 = __floats2half2_rn(qf.z, qf.w);
                        }
                        *reinterpret_cast<__half2 *>(&sm_q[qr][c32 + u]) = h0;
                        *reinterpret_cast<__half2 *>(&sm_q[qr][c32 + u + 2]) = h1;
                    }
                }
            }
        }
        __syncthreads();
        if (sub_max_nv > top_p && j0 < sub_max_nv)
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
                wmma::fill_fragment(fc[m], 0.0f);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                               wmma::col_major>
                    fb;
                wmma::load_matrix_sync(fb, &sm_k[warp * 16][ks * 16], 136);
#pragma unroll
                for (int m = 0; m < 4; ++m)
                {
                    if (m * 4 >= nt)
                        break;
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                                   wmma::row_major>
                        fa;
                    wmma::load_matrix_sync(fa, &sm_q[m * 16][ks * 16], 136);
                    wmma::mma_sync(fc[m], fa, fb, fc[m]);
                }
            }
            const int t_sub = lane >> 4;
            const int kn = lane & 15;
            const int j = j0 + warp * 16 + kn;
#pragma unroll
            for (int m = 0; m < 4; ++m)
            {
                if (m * 4 >= nt)
                    break;
                wmma::store_matrix_sync(&sm_acc[warp][0][0], fc[m], 16,
                                        wmma::mem_row_major);
                __syncwarp();
#pragma unroll
                for (int tp = 0; tp < 2; ++tp)
                {
                    const int tl = tp * 2 + t_sub;
                    const int tok_l = m * 4 + tl;
                    if (tok_l < nt)
                    {
                        const int nv_t = (pos[t0 + tok_l] + 1) / pool;
                        if (nv_t > top_p && j < nv_t)
                        {
                            float s = 0.0f;
#pragma unroll
                            for (int h = 0; h < 4; ++h)
                                s += fmaxf(sm_acc[warp][tl * 4 + h][kn], 0.0f) *
                                     inv;
                            scores[(size_t)(t0 + tok_l) * max_pools + j] = s;
                        }
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
#else
    (void)q_idx;
    (void)q_f16;
    (void)k_pooled;
    (void)scores;
    (void)pos;
    (void)n_tokens;
    (void)max_pools;
    (void)pool;
    (void)top_p;
    (void)t_span;
#endif
}

__global__ fn __launch_bounds__(256)
k_qsa_relu_sum(const float *__restrict__ dots, float *__restrict__ scores,
               const i32 *__restrict__ pos, int max_pools, int idx_h,
               int idx_dim, int pool, int top_p) -> void
{
    const int tt = blockIdx.y;
    const int p = pos[tt], nv = (p + 1) / pool;
    if (nv <= top_p)
        return;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= nv)
        return;
    const float inv = rsqrtf((float)idx_dim);
    float total = 0.0f;
    const size_t base = (size_t)tt * idx_h * max_pools + j;
    for (int h = 0; h < idx_h; ++h)
        total += fmaxf(dots[base + (size_t)h * max_pools], 0.0f) * inv;
    scores[(size_t)tt * max_pools + j] = total;
}

cx int qsa_sel_threads = 512;

__device__ __forceinline__ fn qsa_warp_scan16(int *s_arr, int warp,
                                              int lane) -> void
{
    if (warp == 0)
    {
        int v = lane < 16 ? s_arr[lane] : 0;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1)
        {
            const int n = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o)
                v += n;
        }
        if (lane < 16)
            s_arr[lane] = v;
    }
}

__device__ __forceinline__ fn qsa_pick_bin(const u32 *hist, u32 *wsum_s,
                                           int nbins, int shift, u32 prefix,
                                           u32 want, int pass, u32 nz_bin0,
                                           int tid, int warp, int lane,
                                           u32 &prefix_s, u32 &want_s,
                                           u32 &done_s, u32 &cand_n_s) -> void
{
    const int span = nbins >> 4;
    u32 lv = 0;
    for (int b = warp * span + lane; b < (warp + 1) * span; b += 32)
        lv += hist[b];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        lv += __shfl_xor_sync(0xffffffffu, lv, o);
    if (lane == 0)
        wsum_s[warp] = lv;
    __syncthreads();
    if (tid == 0)
    {
        u32 acc = 0;
        int win_w = 0;
        for (int w = 15; w >= 0; --w)
        {
            if (w == 0 || acc + wsum_s[w] >= want)
            {
                win_w = w;
                break;
            }
            acc += wsum_s[w];
        }
        int pick = win_w * span;
        for (int b = (win_w + 1) * span - 1; b >= win_w * span; --b)
        {
            if (b == win_w * span || acc + hist[b] >= want)
            {
                pick = b;
                break;
            }
            acc += hist[b];
        }
        prefix_s = prefix | ((u32)pick << shift);
        want_s = want - acc;
        if (pass == 0)
            cand_n_s = acc + hist[pick];
        done_s = (hist[pick] == want_s ||
                  (pass == 0 && pick == 0 && nz_bin0 == 0u))
                     ? 1u
                     : 0u;
    }
    __syncthreads();
}

__global__ fn __launch_bounds__(256)
k_qsa_ring_select(i32 *__restrict__ sel_cells, i32 *__restrict__ sel_counts,
                  const i32 *__restrict__ pos, int max_sel, int ring_mask,
                  int win_cap) -> void
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const int p = pos[t];
    const int cnt = min(p + 1, min(win_cap, max_sel));
    i32 *dst = sel_cells + (size_t)t * max_sel;
    const int start = p - cnt + 1;
    for (int k = tid; k < cnt; k += 256)
        dst[k] = (start + k) & ring_mask;
    if (tid == 0)
        sel_counts[t] = cnt;
}

__global__ fn __launch_bounds__(256)
k_qsa_zero_ghist(i32 *__restrict__ sel_cells, int max_sel) -> void
{
    const int t = blockIdx.x, tid = threadIdx.x;
    u32 *gh = reinterpret_cast<u32 *>(sel_cells + (size_t)t * max_sel);
    for (int b = tid; b < 2049; b += 256)
        gh[b] = 0u;
}

__global__ fn __launch_bounds__(256)
k_qsa_hist_multi(const float *__restrict__ scores, i32 *__restrict__ sel_cells,
                 const i32 *__restrict__ pos, int max_pools, int max_sel,
                 int pool, int top_p) -> void
{
    const int blk = blockIdx.x, n_blks = gridDim.x;
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const int nv = (pos[t] + 1) / pool;
    if (nv <= top_p)
        return;
    __shared__ u32 lhist[2048];
    __shared__ u32 lnz0;
    for (int b = tid; b < 2048; b += 256)
        lhist[b] = 0u;
    if (tid == 0)
        lnz0 = 0u;
    __syncthreads();

    const u32 *key =
        reinterpret_cast<const u32 *>(scores + (size_t)t * max_pools);
    const int nv4 = (((uintptr_t)key & 15u) == 0u) ? (nv & ~3) : 0;
    u32 z_local = 0u, nz0_local = 0u;
    for (int j4 = (blk * 256 + tid) * 4; j4 < nv4; j4 += n_blks * 256 * 4)
    {
        const uint4 v4 = *reinterpret_cast<const uint4 *>(key + j4);
        const u32 raws[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            const u32 k = (raws[u] & 0x80000000u) ? 0u : raws[u];
            const u32 bin = k >> 20;
            if (bin == 0u)
            {
                ++z_local;
                nz0_local |= (k != 0u);
            }
            else
                atomicAdd(&lhist[bin], 1u);
        }
    }
    if (blk == 0)
    {
        for (int j = nv4 + tid; j < nv; j += 256)
        {
            const u32 raw = key[j];
            const u32 k = (raw & 0x80000000u) ? 0u : raw;
            const u32 bin = k >> 20;
            if (bin == 0u)
            {
                ++z_local;
                nz0_local |= (k != 0u);
            }
            else
                atomicAdd(&lhist[bin], 1u);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        z_local += __shfl_xor_sync(0xffffffffu, z_local, o);
    if (lane == 0 && z_local)
        atomicAdd(&lhist[0], z_local);
    if (__any_sync(0xffffffffu, nz0_local != 0u) && lane == 0)
        lnz0 = 1u;
    __syncthreads();

    u32 *gh = reinterpret_cast<u32 *>(sel_cells + (size_t)t * max_sel);
    for (int b = tid; b < 2048; b += 256)
    {
        const u32 c = lhist[b];
        if (c)
            atomicAdd(&gh[b], c);
    }
    if (tid == 0 && lnz0)
        atomicOr(&gh[2048], 1u);
}

template <bool PRE_HIST = false>
__global__ fn __launch_bounds__(qsa_sel_threads, 2)
k_qsa_select(const float *__restrict__ scores, i32 *__restrict__ sel_cells,
             i32 *__restrict__ sel_counts, const i32 *__restrict__ pos,
             int max_pools, int pool, int top_p) -> void
{
    cx int cand_cap = 2048;
    const int t = blockIdx.x, tid = threadIdx.x;
    const int p = pos[t], nv = (p + 1) / pool, n_tail = (p + 1) % pool;
    const int max_sel = top_p * pool + pool - 1;
    if (nv <= top_p)
    {
        if (tid == 0)
            sel_counts[t] = -1;
        return;
    }
    const u32 *key =
        reinterpret_cast<const u32 *>(scores + (size_t)t * max_pools);
    __shared__ u32 hist[2048];
    __shared__ u32 s_ck[cand_cap];
    __shared__ i32 s_cj[cand_cap];
    __shared__ u32 wsum_s[16];
    __shared__ int s_weq[16], s_wtk[16];
    __shared__ u32 prefix_s, want_s, done_s, nz_bin0_s, cand_n_s;
    __shared__ int s_run_eq, s_run_out;

    const int warp = tid >> 5, lane = tid & 31;
    const u32 lane_lt = lane == 0 ? 0u : (0xffffffffu >> (32 - lane));
    i32 *dst = sel_cells + (size_t)t * max_sel;
    const int nv4 = (((uintptr_t)key & 15u) == 0u) ? (nv & ~3) : 0;

    if constexpr (PRE_HIST)
    {
        const u32 *gh = reinterpret_cast<const u32 *>(dst);
        for (int b = tid; b < 2048; b += qsa_sel_threads)
            hist[b] = gh[b];
        if (tid == 0)
            nz_bin0_s = gh[2048];
        __syncthreads();
    }
    else
    {
        for (int b = tid; b < 2048; b += qsa_sel_threads)
            hist[b] = 0;
        if (tid == 0)
            nz_bin0_s = 0u;
        __syncthreads();

        u32 z_local = 0, nz0_local = 0;
        for (int j4 = tid * 4; j4 < nv4; j4 += qsa_sel_threads * 4)
        {
            const uint4 v4 = *reinterpret_cast<const uint4 *>(key + j4);
            const u32 raws[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                const u32 k = (raws[u] & 0x80000000u) ? 0u : raws[u];
                const u32 bin = k >> 20;
                if (bin == 0u)
                {
                    ++z_local;
                    nz0_local |= (k != 0u);
                }
                else
                    atomicAdd(&hist[bin], 1u);
            }
        }
        for (int j = nv4 + tid; j < nv; j += qsa_sel_threads)
        {
            const u32 raw = key[j];
            const u32 k = (raw & 0x80000000u) ? 0u : raw;
            const u32 bin = k >> 20;
            if (bin == 0u)
            {
                ++z_local;
                nz0_local |= (k != 0u);
            }
            else
                atomicAdd(&hist[bin], 1u);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            z_local += __shfl_xor_sync(0xffffffffu, z_local, o);
        if (lane == 0 && z_local)
            atomicAdd(&hist[0], z_local);
        if (__any_sync(0xffffffffu, nz0_local != 0u) && lane == 0)
            nz_bin0_s = 1u;
        __syncthreads();
    }

    u32 prefix = 0, mask = 0, want = (u32)top_p;
    qsa_pick_bin(hist, wsum_s, 2048, 20, 0u, want, 0, nz_bin0_s, tid, warp,
                 lane, prefix_s, want_s, done_s, cand_n_s);
    prefix = prefix_s;
    want = want_s;
    mask = 2047u << 20;

    if (nv > cand_cap && cand_n_s <= (u32)cand_cap)
    {
        const u32 min_k = prefix;
        if (tid == 0)
            s_run_out = 0;
        __syncthreads();
        for (int j0 = 0; j0 < nv4; j0 += qsa_sel_threads * 4)
        {
            const int run_cur = s_run_out;
            const int j4 = j0 + tid * 4;
            uint4 v4 = make_uint4(0, 0, 0, 0);
            if (j4 < nv4)
                v4 = *reinterpret_cast<const uint4 *>(key + j4);
            const u32 raws[4] = {v4.x, v4.y, v4.z, v4.w};
            u32 ks[4];
            bool tk[4];
            int my_c = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                ks[u] = (raws[u] & 0x80000000u) ? 0u : raws[u];
                tk[u] = (j4 < nv4) && (ks[u] >= min_k);
                my_c += tk[u] ? 1 : 0;
            }
            int pref_c = my_c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                const int n = __shfl_up_sync(0xffffffffu, pref_c, o);
                if (lane >= o)
                    pref_c += n;
            }
            if (lane == 31)
                s_wtk[warp] = pref_c;
            __syncthreads();
            qsa_warp_scan16(s_wtk, warp, lane);
            __syncthreads();
            int out_pos =
                run_cur + (warp > 0 ? s_wtk[warp - 1] : 0) + (pref_c - my_c);
#pragma unroll
            for (int u = 0; u < 4; ++u)
                if (tk[u])
                {
                    s_ck[out_pos] = ks[u];
                    s_cj[out_pos] = j4 + u;
                    ++out_pos;
                }
            if (tid == 0)
                s_run_out = run_cur + s_wtk[15];
            __syncthreads();
        }
        for (int j0 = nv4; j0 < nv; j0 += qsa_sel_threads)
        {
            const int run_cur = s_run_out;
            const int j = j0 + tid;
            const bool valid = j < nv;
            const u32 raw = valid ? key[j] : 0u;
            const u32 k = (raw & 0x80000000u) ? 0u : raw;
            const bool take = valid && (k >= min_k);
            const u32 tk_mask = __ballot_sync(0xffffffffu, take);
            if (lane == 0)
                s_wtk[warp] = __popc(tk_mask);
            __syncthreads();
            qsa_warp_scan16(s_wtk, warp, lane);
            __syncthreads();
            if (take)
            {
                const int idx = run_cur + (warp > 0 ? s_wtk[warp - 1] : 0) +
                                __popc(tk_mask & lane_lt);
                s_ck[idx] = k;
                s_cj[idx] = j;
            }
            if (tid == 0)
                s_run_out = run_cur + s_wtk[15];
            __syncthreads();
        }
        const int n_cand = s_run_out;
        cx int shifts[2] = {10, 0};
        for (int pi = 0; pi < 2 && !done_s; ++pi)
        {
            const int shift = shifts[pi];
            for (int b = tid; b < 1024; b += qsa_sel_threads)
                hist[b] = 0;
            __syncthreads();
            for (int i = tid; i < n_cand; i += qsa_sel_threads)
            {
                const u32 k = s_ck[i];
                if ((k & mask) == prefix)
                    atomicAdd(&hist[(k >> shift) & 1023u], 1u);
            }
            __syncthreads();
            qsa_pick_bin(hist, wsum_s, 1024, shift, prefix, want, 1 + pi, 0u,
                         tid, warp, lane, prefix_s, want_s, done_s, cand_n_s);
            prefix = prefix_s;
            want = want_s;
            mask |= 1023u << shift;
        }
        const u32 thr = prefix;
        if (tid == 0)
        {
            s_run_eq = 0;
            s_run_out = 0;
        }
        __syncthreads();
        for (int i0 = 0; i0 < n_cand; i0 += qsa_sel_threads)
        {
            const int run_eq_cur = s_run_eq;
            const int run_out_cur = s_run_out;
            const int i = i0 + tid;
            const bool valid = i < n_cand;
            const u32 k = valid ? s_ck[i] : 0u;
            const bool is_gt = valid && (k > thr);
            const bool is_eq = valid && (k == thr);
            const u32 eq_mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0)
                s_weq[warp] = __popc(eq_mask);
            __syncthreads();
            qsa_warp_scan16(s_weq, warp, lane);
            __syncthreads();
            const int eq_idx = run_eq_cur + (warp > 0 ? s_weq[warp - 1] : 0) +
                               __popc(eq_mask & lane_lt);
            const bool take = is_gt || (is_eq && eq_idx < (int)want);
            const u32 tk_mask = __ballot_sync(0xffffffffu, take);
            if (lane == 0)
                s_wtk[warp] = __popc(tk_mask);
            __syncthreads();
            qsa_warp_scan16(s_wtk, warp, lane);
            __syncthreads();
            if (take)
            {
                const int out_blk =
                    run_out_cur + (warp > 0 ? s_wtk[warp - 1] : 0) +
                    __popc(tk_mask & lane_lt);
                const int base = out_blk * pool;
                const int cell0 = s_cj[i] * pool;
                if (pool == 4 && (((uintptr_t)(dst + base) & 15u) == 0))
                    *reinterpret_cast<int4 *>(dst + base) =
                        make_int4(cell0, cell0 + 1, cell0 + 2, cell0 + 3);
                else
                    for (int m = 0; m < pool; ++m)
                        dst[base + m] = cell0 + m;
            }
            if (tid == 0)
            {
                s_run_eq = run_eq_cur + s_weq[15];
                s_run_out = run_out_cur + s_wtk[15];
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            const int base = s_run_out * pool;
            for (int m = 0; m < n_tail; ++m)
                dst[base + m] = nv * pool + m;
            sel_counts[t] = base + n_tail;
        }
        return;
    }

    cx int shifts[2] = {10, 0};
    for (int pi = 0; pi < 2 && !done_s; ++pi)
    {
        const int shift = shifts[pi];
        for (int b = tid; b < 1024; b += qsa_sel_threads)
            hist[b] = 0;
        __syncthreads();
        for (int j0 = 0; j0 < nv; j0 += qsa_sel_threads)
        {
            const int j = j0 + tid;
            const bool valid = j < nv;
            const u32 raw = valid ? key[j] : 0u;
            const u32 k = (raw & 0x80000000u) ? 0u : raw;
            const bool match = valid && ((k & mask) == prefix);
            const u32 bin = match ? ((k >> shift) & 1023u) : 0xffffffffu;
            const u32 zb = __ballot_sync(0xffffffffu, bin == 0u);
            if (lane == 0 && zb)
                atomicAdd(&hist[0], (u32)__popc(zb));
            if (bin != 0xffffffffu && bin != 0u)
                atomicAdd(&hist[bin], 1u);
        }
        __syncthreads();
        qsa_pick_bin(hist, wsum_s, 1024, shift, prefix, want, 1 + pi, 0u, tid,
                     warp, lane, prefix_s, want_s, done_s, cand_n_s);
        prefix = prefix_s;
        want = want_s;
        mask |= 1023u << shift;
    }

    const u32 thr = prefix;
    if (tid == 0)
    {
        s_run_eq = 0;
        s_run_out = 0;
    }
    __syncthreads();
    for (int j0 = 0; j0 < nv; j0 += qsa_sel_threads)
    {
        const int run_eq_cur = s_run_eq;
        const int run_out_cur = s_run_out;
        const int j = j0 + tid;
        const bool valid = j < nv;
        const u32 raw = valid ? key[j] : 0u;
        const u32 k = (raw & 0x80000000u) ? 0u : raw;
        const bool is_gt = valid && (k > thr);
        const bool is_eq = valid && (k == thr);
        const u32 eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0)
            s_weq[warp] = __popc(eq_mask);
        __syncthreads();
        qsa_warp_scan16(s_weq, warp, lane);
        __syncthreads();
        const int eq_idx = run_eq_cur + (warp > 0 ? s_weq[warp - 1] : 0) +
                           __popc(eq_mask & lane_lt);
        const bool take = is_gt || (is_eq && eq_idx < (int)want);
        const u32 tk_mask = __ballot_sync(0xffffffffu, take);
        if (lane == 0)
            s_wtk[warp] = __popc(tk_mask);
        __syncthreads();
        qsa_warp_scan16(s_wtk, warp, lane);
        __syncthreads();
        if (take)
        {
            const int out_blk = run_out_cur + (warp > 0 ? s_wtk[warp - 1] : 0) +
                                __popc(tk_mask & lane_lt);
            const int base = out_blk * pool;
            const int cell0 = j * pool;
            if (pool == 4 && (((uintptr_t)(dst + base) & 15u) == 0))
                *reinterpret_cast<int4 *>(dst + base) =
                    make_int4(cell0, cell0 + 1, cell0 + 2, cell0 + 3);
            else
                for (int m = 0; m < pool; ++m)
                    dst[base + m] = cell0 + m;
        }
        if (tid == 0)
        {
            s_run_eq = run_eq_cur + s_weq[15];
            s_run_out = run_out_cur + s_wtk[15];
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        const int base = s_run_out * pool;
        for (int m = 0; m < n_tail; ++m)
            dst[base + m] = nv * pool + m;
        sel_counts[t] = base + n_tail;
    }
}

template <int KV>
__device__ __forceinline__ fn kv_load8(const u8 *row, int ch, int kv_dim,
                                       float *out) -> void
{
    if constexpr (KV == 2)
    {
        const u32 w = *reinterpret_cast<const u32 *>(row + (ch >> 1));
        const float d = __half2float(
            reinterpret_cast<const __half *>(row + (kv_dim >> 1))[ch >> 5]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const u32 b = (w >> (8 * j)) & 0xffu;
            out[2 * j] = ((float)(int)(b & 0x0fu) - 8.0f) * d;
            out[2 * j + 1] = ((float)(int)(b >> 4) - 8.0f) * d;
        }
        return;
    }
    if constexpr (KV == 1)
    {
        const uint2 raw = *reinterpret_cast<const uint2 *>(row + ch);
        const i8 *q = reinterpret_cast<const i8 *>(&raw);
        const float d = __half2float(
            reinterpret_cast<const __half *>(row + kv_dim)[ch / 32]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = q[j] * d;
        return;
    }
    const uint4 raw = *reinterpret_cast<const uint4 *>(row + 2 * ch);
    const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

template <int KV, int G, int CHUNK>
__global__ fn __launch_bounds__(q4_attn_hd)
k_sparse_attn_partial(const float *__restrict__ q, const u8 *__restrict__ kc,
                      const u8 *__restrict__ vc,
                      const i32 *__restrict__ sel_cells,
                      const i32 *__restrict__ sel_counts,
                      const i32 *__restrict__ pos, float *__restrict__ part,
                      int max_sel, int n_head, int n_head_kv, int n_chunks,
                      float scale, size_t row_bytes) -> void
{
    const int t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sc = sel_counts[t];
    const bool dense = sc < 0;
    const int total = dense ? (pos[t] + 1) : sc;
    const int first = chunk * CHUNK;
    if (first >= total)
        return;
    const int n = min(CHUNK, total - first);
    const int kv_dim = n_head_kv * q4_attn_hd;
    const i32 *cells = dense ? nullptr : (sel_cells + (size_t)t * max_sel);

    __shared__ float qs[G][q4_attn_hd];
    __shared__ float stat[G][2];
    union sm_wr_t
    {
        float w[G][CHUNK];
        float red[2][q4_attn_warps][32 * 9];
    };
    __shared__ sm_wr_t sm_wr;

#pragma unroll
    for (int g = 0; g < G; ++g)
        qs[g][tid] =
            q[((size_t)t * n_head + kvh * G + g) * q4_attn_hd + tid] * scale;
    __syncthreads();

    for (int c = warp; c < n; c += q4_attn_warps)
    {
        const int cell = dense ? (first + c) : cells[first + c];
        float kf[8];
        kv_load8<KV>(kc + (size_t)cell * row_bytes, kvh * q4_attn_hd + lane * 8,
                     kv_dim, kf);
#pragma unroll
        for (int g = 0; g < G; ++g)
        {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s = fmaf(qs[g][lane * 8 + j], kf[j], s);
            s = wsum(s);
            if (lane == 0)
                sm_wr.w[g][c] = s;
        }
    }
    __syncthreads();

    if (warp < G)
    {
        float m = -FLT_MAX;
        for (int c = lane; c < n; c += 32)
            m = fmaxf(m, sm_wr.w[warp][c]);
        m = wmax(m);
        float l = 0.0f;
        for (int c = lane; c < n; c += 32)
        {
            const float e = expf(sm_wr.w[warp][c] - m);
            sm_wr.w[warp][c] = e;
            l += e;
        }
        l = wsum(l);
        if (lane == 0)
        {
            stat[warp][0] = m;
            stat[warp][1] = l;
        }
    }
    __syncthreads();

    float acc[G][8] = {};
    for (int c = warp; c < n; c += q4_attn_warps)
    {
        const int cell = dense ? (first + c) : cells[first + c];
        float vf[8];
        kv_load8<KV>(vc + (size_t)cell * row_bytes, kvh * q4_attn_hd + lane * 8,
                     kv_dim, vf);
#pragma unroll
        for (int g = 0; g < G; ++g)
        {
            const float e = sm_wr.w[g][c];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[g][j] = fmaf(e, vf[j], acc[g][j]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int g0 = 0; g0 < G; g0 += 2)
    {
#pragma unroll
        for (int s = 0; s < 2; ++s)
            if (g0 + s < G)
            {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    sm_wr.red[s][warp][9 * lane + j] = acc[g0 + s][j];
            }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 2; ++s)
            if (g0 + s < G)
            {
                const int g = g0 + s;
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < q4_attn_warps; ++k)
                    sum += sm_wr.red[s][k][9 * (tid / 8) + tid % 8];
                float *out =
                    part +
                    (((size_t)t * n_head + kvh * G + g) * n_chunks + chunk) *
                        q4_attn_part;
                out[2 + tid] = sum;
                if (tid == 0)
                {
                    out[0] = stat[g][0];
                    out[1] = stat[g][1];
                }
            }
        if (g0 + 2 < G)
            __syncthreads();
    }
}

__device__ __forceinline__ fn q4_cp_async16(void *smem,
                                            const void *gmem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                     (u32)__cvta_generic_to_shared(smem)),
                 "l"(gmem));
#else
    *static_cast<uint4 *>(smem) = *static_cast<const uint4 *>(gmem);
#endif
}

__device__ __forceinline__ fn q4_cp_commit() -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ fn q4_cp_wait0() -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ fn q4_ldmatrix_x2(u32 (&r)[2],
                                             const void *smem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"((u32)__cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = 0u;
    (void)smem;
#endif
}

__device__ __forceinline__ fn q4_ldmatrix_x4(u32 (&r)[4],
                                             const void *smem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((u32)__cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
    (void)smem;
#endif
}

__device__ __forceinline__ fn q4_ldmatrix_x4_tr(u32 (&r)[4],
                                                const void *smem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"((u32)__cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
    (void)smem;
#endif
}

__device__ __forceinline__ fn q4_mma_m16n8k16_f16_f32(float (&c)[4],
                                                      const u32 (&a)[4],
                                                      u32 b0, u32 b1) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

template <int KV>
__global__ fn __launch_bounds__(128, 3)
k_sparse_attn_tc_g8(const float *__restrict__ q, const u8 *__restrict__ kc,
                    const u8 *__restrict__ vc,
                    const i32 *__restrict__ sel_cells,
                    const i32 *__restrict__ sel_counts,
                    const i32 *__restrict__ pos, float *__restrict__ out,
                    int max_sel, int n_head, int n_head_kv, float scale,
                    size_t row_bytes,
                    const float *__restrict__ q_full) -> void
{
    cx int bc = 32;
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int sc = sel_counts[t];
    const bool dense = sc < 0;
    const int total = dense ? (pos[t] + 1) : sc;
    const int kv_dim = n_head_kv * q4_attn_hd;
    const i32 *cells = dense ? nullptr : (sel_cells + (size_t)t * max_sel);

    __shared__ __align__(16) __half sm_q[8][q4_attn_hd];
    __shared__ __align__(16) __half sm_k[bc][q4_attn_hd];
    __shared__ __align__(16) __half sm_v[bc][q4_attn_hd];
    __shared__ float sm_s[8][bc];
    __shared__ u32 sm_p[8][16];
    __shared__ float sm_m[8], sm_l[8], sm_alpha[8];

#pragma unroll
    for (int pass = 0; pass < 2; ++pass)
    {
        const int idx = tid + pass * 128;
        const int r = idx >> 5;
        const int c8 = idx & 31;
        const int c8_sw = c8 ^ (r & 7);
        const float4 *src = reinterpret_cast<const float4 *>(
            q + ((size_t)t * n_head + kvh * 8 + r) * q4_attn_hd + c8 * 8);
        const float4 f0 = __ldg(src);
        const float4 f1 = __ldg(src + 1);
        const __half2 h0 = __floats2half2_rn(f0.x * scale, f0.y * scale);
        const __half2 h1 = __floats2half2_rn(f0.z * scale, f0.w * scale);
        const __half2 h2 = __floats2half2_rn(f1.x * scale, f1.y * scale);
        const __half2 h3 = __floats2half2_rn(f1.z * scale, f1.w * scale);
        *reinterpret_cast<uint4 *>(&sm_q[r][c8_sw * 8]) =
            make_uint4(*reinterpret_cast<const u32 *>(&h0),
                       *reinterpret_cast<const u32 *>(&h1),
                       *reinterpret_cast<const u32 *>(&h2),
                       *reinterpret_cast<const u32 *>(&h3));
    }
    if (tid < 8)
    {
        sm_m[tid] = -FLT_MAX;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 1.0f;
    }

    const __half2 h1152 = __float2half2_rn(1152.0f);
    const __half2 h1032 = __float2half2_rn(1032.0f);

    auto load_kv = [&](const u8 *cache, __half (&dst_kv)[bc][q4_attn_hd],
                       int c0, int nb)
    {
#pragma unroll
        for (int pass = 0; pass < 8; ++pass)
        {
            const int idx = tid + pass * 128;
            const int r = idx >> 5;
            const int c8 = idx & 31;
            const int c8_sw = c8 ^ (r & 7);
            if (r < nb)
            {
                const int cell = dense ? (c0 + r) : cells[c0 + r];
                const u8 *rp = cache + (size_t)cell * row_bytes;
                if constexpr (KV == 0)
                    q4_cp_async16(&dst_kv[r][c8_sw * 8],
                                  reinterpret_cast<const __half *>(rp) +
                                      kvh * q4_attn_hd + c8 * 8);
                else if constexpr (KV == 1)
                {
                    const uint2 raw = __ldg(
                        reinterpret_cast<const uint2 *>(rp + kvh * q4_attn_hd) +
                        c8);
                    const __half2 dh = __half2half2(__ldg(
                        reinterpret_cast<const __half *>(rp + kv_dim) +
                        kvh * 8 + (c8 >> 2)));
                    const u32 w0 = raw.x ^ 0x80808080u;
                    const u32 w1 = raw.y ^ 0x80808080u;
                    const u32 p0 = __byte_perm(w0, 0x64646464u, 0x5140u);
                    const u32 p1 = __byte_perm(w0, 0x64646464u, 0x7362u);
                    const u32 p2 = __byte_perm(w1, 0x64646464u, 0x5140u);
                    const u32 p3 = __byte_perm(w1, 0x64646464u, 0x7362u);
                    const __half2 h0 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p0), h1152),
                        dh);
                    const __half2 h1 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p1), h1152),
                        dh);
                    const __half2 h2 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p2), h1152),
                        dh);
                    const __half2 h3 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p3), h1152),
                        dh);
                    *reinterpret_cast<uint4 *>(&dst_kv[r][c8_sw * 8]) =
                        make_uint4(*reinterpret_cast<const u32 *>(&h0),
                                   *reinterpret_cast<const u32 *>(&h1),
                                   *reinterpret_cast<const u32 *>(&h2),
                                   *reinterpret_cast<const u32 *>(&h3));
                }
                else
                {
                    const u32 w = __ldg(reinterpret_cast<const u32 *>(
                                            rp + kvh * (q4_attn_hd >> 1)) +
                                        c8);
                    const __half2 dh = __half2half2(__ldg(
                        reinterpret_cast<const __half *>(rp + (kv_dim >> 1)) +
                        kvh * 8 + (c8 >> 2)));
                    const u32 lo4 = w & 0x0f0f0f0fu;
                    const u32 hi4 = (w >> 4) & 0x0f0f0f0fu;
                    const u32 t01 = __byte_perm(lo4, hi4, 0x5140u);
                    const u32 t45 = __byte_perm(lo4, hi4, 0x7362u);
                    const u32 p0 = __byte_perm(t01, 0x64646464u, 0x5140u);
                    const u32 p1 = __byte_perm(t01, 0x64646464u, 0x7362u);
                    const u32 p2 = __byte_perm(t45, 0x64646464u, 0x5140u);
                    const u32 p3 = __byte_perm(t45, 0x64646464u, 0x7362u);
                    const __half2 h0 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p0), h1032),
                        dh);
                    const __half2 h1 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p1), h1032),
                        dh);
                    const __half2 h2 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p2), h1032),
                        dh);
                    const __half2 h3 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p3), h1032),
                        dh);
                    *reinterpret_cast<uint4 *>(&dst_kv[r][c8_sw * 8]) =
                        make_uint4(*reinterpret_cast<const u32 *>(&h0),
                                   *reinterpret_cast<const u32 *>(&h1),
                                   *reinterpret_cast<const u32 *>(&h2),
                                   *reinterpret_cast<const u32 *>(&h3));
                }
            }
            else
                *reinterpret_cast<uint4 *>(&dst_kv[r][c8_sw * 8]) =
                    make_uint4(0, 0, 0, 0);
        }
        if constexpr (KV == 0)
            q4_cp_commit();
    };

    if (total > 0)
        load_kv(kc, sm_k, 0, min(bc, total));

    float acc[8][4] = {};
    const int qa_r = lane & 7;
    const int qa_c8_bit = (lane >> 3) & 1;
    const int kb_row = 8 * warp + (lane & 7);
    const int vb_r0 = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int vb_c8_bit = lane >> 4;

    for (int c0 = 0; c0 < total; c0 += bc)
    {
        const int nb = min(bc, total - c0);
        if constexpr (KV == 0)
            q4_cp_wait0();
        __syncthreads();

        load_kv(vc, sm_v, c0, nb);

        float s_tile[4] = {};
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
        {
            u32 af2[2], bf[2];
            const int kc8 = (kk * 2 + qa_c8_bit) ^ qa_r;
            q4_ldmatrix_x2(af2, &sm_q[qa_r][kc8 * 8]);
            const u32 af[4] = {af2[0], 0u, af2[1], 0u};
            q4_ldmatrix_x2(bf, &sm_k[kb_row][kc8 * 8]);
            q4_mma_m16n8k16_f16_f32(s_tile, af, bf[0], bf[1]);
        }
        sm_s[gid][8 * warp + 2 * lid] = s_tile[0];
        sm_s[gid][8 * warp + 2 * lid + 1] = s_tile[1];
        if constexpr (KV == 0)
            q4_cp_wait0();
        __syncthreads();

        if (c0 + bc < total)
            load_kv(kc, sm_k, c0 + bc, min(bc, total - (c0 + bc)));

#pragma unroll
        for (int sub = 0; sub < 2; ++sub)
        {
            const int g = 2 * warp + sub;
            const float sv = (lane < nb) ? sm_s[g][lane] : -FLT_MAX;
            const float rmax = wmax(sv);
            const float m_old = sm_m[g];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha =
                (m_new > m_old && m_old > -FLT_MAX) ? expf(m_old - m_new) : 1.0f;
            const float pv =
                (lane < nb && m_new > -FLT_MAX) ? expf(sv - m_new) : 0.0f;
            const float p_next = __shfl_down_sync(0xffffffffu, pv, 1);
            if ((lane & 1) == 0)
            {
                const __half2 ph = __floats2half2_rn(pv, p_next);
                sm_p[g][lane >> 1] = *reinterpret_cast<const u32 *>(&ph);
            }
            const float psum = wsum(pv);
            if (lane == 0)
            {
                sm_m[g] = m_new;
                sm_l[g] = sm_l[g] * alpha + psum;
                sm_alpha[g] = alpha;
            }
        }
        __syncthreads();

        const float alpha = sm_alpha[gid];
        if (alpha != 1.0f)
        {
#pragma unroll
            for (int id_loc = 0; id_loc < 8; ++id_loc)
            {
                acc[id_loc][0] *= alpha;
                acc[id_loc][1] *= alpha;
            }
        }
        const u32 pf0[4] = {sm_p[gid][lid], 0u, sm_p[gid][4 + lid], 0u};
        const u32 pf1[4] = {sm_p[gid][8 + lid], 0u, sm_p[gid][12 + lid], 0u};
#pragma unroll
        for (int id_loc = 0; id_loc < 4; ++id_loc)
        {
            const int id = 4 * warp + id_loc;
            const int vc8 = (id * 2 + vb_c8_bit) ^ (lane & 7);
            u32 vf0[4], vf1[4];
            q4_ldmatrix_x4_tr(vf0, &sm_v[vb_r0][vc8 * 8]);
            q4_ldmatrix_x4_tr(vf1, &sm_v[16 + vb_r0][vc8 * 8]);
            q4_mma_m16n8k16_f16_f32(acc[2 * id_loc], pf0, vf0[0], vf0[1]);
            q4_mma_m16n8k16_f16_f32(acc[2 * id_loc + 1], pf0, vf0[2], vf0[3]);
            q4_mma_m16n8k16_f16_f32(acc[2 * id_loc], pf1, vf1[0], vf1[1]);
            q4_mma_m16n8k16_f16_f32(acc[2 * id_loc + 1], pf1, vf1[2], vf1[3]);
        }
    }

    const float inv = sm_l[gid] > 0.0f ? (1.0f / sm_l[gid]) : 0.0f;
    const int h = kvh * 8 + gid;
    float *dst = out + ((size_t)t * n_head + h) * q4_attn_hd;
    const float *gh =
        q_full ? (q_full + ((size_t)t * n_head + h) * (2 * q4_attn_hd) +
                  q4_attn_hd)
               : nullptr;
#pragma unroll
    for (int id_loc = 0; id_loc < 8; ++id_loc)
    {
        const int col0 = 64 * warp + 8 * id_loc + 2 * lid;
        float v0 = acc[id_loc][0] * inv;
        float v1 = acc[id_loc][1] * inv;
        if (gh)
        {
            v0 *= sigm(gh[col0]);
            v1 *= sigm(gh[col0 + 1]);
        }
        *reinterpret_cast<float2 *>(dst + col0) = make_float2(v0, v1);
    }
}

__global__ fn __launch_bounds__(256)
k_qsa_build_union4(i32 *__restrict__ sel_cells,
                   const i32 *__restrict__ sel_counts,
                   const i32 *__restrict__ pos, i32 *__restrict__ union_counts,
                   int n_tokens, int max_sel) -> void
{
    const int q = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const u32 lane_lt = lane == 0 ? 0u : (0xffffffffu >> (32 - lane));
    const int t0 = q * 4;
    const int nt_q = min(4, n_tokens - t0);
    if (nt_q <= 0)
        return;

    __shared__ u32 bvec[4][2048];
    __shared__ u32 tail_mk[64];
    __shared__ int wscan[8];
    __shared__ int s_out;

    for (int i = tid; i < 2048; i += 256)
    {
        bvec[0][i] = 0u;
        bvec[1][i] = 0u;
        bvec[2][i] = 0u;
        bvec[3][i] = 0u;
    }
    if (tid < 64)
        tail_mk[tid] = 0u;
    if (tid == 0)
        s_out = 0;
    __syncthreads();

    int min_p = pos[t0];
    int max_p = min_p;
    bool all_sparse = true;
    for (int m = 0; m < nt_q; ++m)
    {
        const int pm = pos[t0 + m];
        min_p = min(min_p, pm);
        max_p = max(max_p, pm);
        if (sel_counts[t0 + m] < 0)
            all_sparse = false;
    }
    const int min_nv = (min_p + 1) >> 2;
    const int base_tail = min_nv * 4;
    if (!all_sparse || min_nv > 65536 || (max_p - base_tail) >= 64)
    {
        if (tid == 0)
            union_counts[t0] = -1;
        return;
    }

    for (int m = 0; m < nt_q; ++m)
    {
        const int sc = sel_counts[t0 + m];
        const i32 *src = sel_cells + (size_t)(t0 + m) * max_sel;
        const u32 mbit = 1u << m;
        for (int i = tid; i < sc; i += 256)
        {
            const int cell = src[i];
            if (cell < base_tail)
            {
                if ((cell & 3) == 0)
                {
                    const int pid = cell >> 2;
                    atomicOr(&bvec[m][pid >> 5], 1u << (pid & 31));
                }
            }
            else
                atomicOr(&tail_mk[cell - base_tail], mbit);
        }
    }
    __syncthreads();

    i32 *dst = sel_cells + (size_t)t0 * max_sel;
    const int n_words = (min_nv + 31) >> 5;
    for (int w0 = 0; w0 < n_words; w0 += 256)
    {
        const int run_cur = s_out;
        const int w = w0 + tid;
        const u32 b0 = w < n_words ? bvec[0][w] : 0u;
        const u32 b1 = w < n_words ? bvec[1][w] : 0u;
        const u32 b2 = w < n_words ? bvec[2][w] : 0u;
        const u32 b3 = w < n_words ? bvec[3][w] : 0u;
        u32 u = b0 | b1 | b2 | b3;
        const int my_p = __popc(u);
        int pref = my_p;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const int n = __shfl_up_sync(0xffffffffu, pref, o);
            if (lane >= o)
                pref += n;
        }
        if (lane == 31)
            wscan[warp] = pref;
        __syncthreads();
        if (warp == 0)
        {
            int v = lane < 8 ? wscan[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1)
            {
                const int n = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o)
                    v += n;
            }
            if (lane < 8)
                wscan[lane] = v;
        }
        __syncthreads();
        int out_p = run_cur + (warp > 0 ? wscan[warp - 1] : 0) + (pref - my_p);
        while (u)
        {
            const int bit = __ffs(u) - 1;
            u &= (u - 1u);
            const int pid = (w << 5) + bit;
            if (pid < min_nv)
            {
                const u32 mk = (((b0 >> bit) & 1u) << 0) |
                               (((b1 >> bit) & 1u) << 1) |
                               (((b2 >> bit) & 1u) << 2) |
                               (((b3 >> bit) & 1u) << 3);
                const i32 hi = (i32)(mk << 24);
                const int c0 = pid * 4;
                *reinterpret_cast<int4 *>(dst + out_p * 4) = make_int4(
                    c0 | hi, (c0 + 1) | hi, (c0 + 2) | hi, (c0 + 3) | hi);
                ++out_p;
            }
        }
        if (tid == 0)
            s_out = run_cur + wscan[7];
        __syncthreads();
    }

    if (warp == 0)
    {
        int cur = s_out * 4;
        for (int step = 0; step < 2; ++step)
        {
            const int off = step * 32 + lane;
            const u32 mk = tail_mk[off];
            const u32 bm = __ballot_sync(0xffffffffu, mk != 0u);
            if (mk != 0u)
            {
                const int idx = cur + __popc(bm & lane_lt);
                dst[idx] = (base_tail + off) | (i32)(mk << 24);
            }
            cur += __popc(bm);
        }
        if (lane == 0)
            union_counts[t0] = cur;
    }
}

template <int KV, int N_SPLITS>
__global__ fn __launch_bounds__(128, 2)
k_sparse_attn_tc_union4_g8(const float *__restrict__ q,
                           const u8 *__restrict__ kc, const u8 *__restrict__ vc,
                           const i32 *__restrict__ sel_cells,
                           const i32 *__restrict__ union_counts,
                           float *__restrict__ out_or_part, int n_tokens,
                           int max_sel, int n_head, int n_head_kv, float scale,
                           size_t row_bytes,
                           const float *__restrict__ q_full) -> void
{
    cx int bc = 32;
    const int kvh = blockIdx.x, q_idx = blockIdx.y;
    const int sp = N_SPLITS > 1 ? (int)blockIdx.z : 0;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int t0 = q_idx * 4;
    const int nt_q = min(4, n_tokens - t0);
    if (nt_q <= 0)
        return;

    const int total = union_counts[t0];
    const int kv_dim = n_head_kv * q4_attn_hd;
    const i32 *cells = sel_cells + (size_t)t0 * max_sel;

    __shared__ __align__(16) __half sm_q[32][q4_attn_hd];
    __shared__ __align__(16) __half sm_kv[bc][q4_attn_hd];
    __shared__ float sm_s[32][bc];
    __shared__ u32 sm_p[32][16];
    __shared__ u32 sm_mask[bc];
    __shared__ float sm_m[32], sm_l[32], sm_alpha[32];

#pragma unroll
    for (int pass = 0; pass < 8; ++pass)
    {
        const int idx = tid + pass * 128;
        const int r = idx >> 5;
        const int c8 = idx & 31;
        const int c8_sw = c8 ^ (r & 7);
        const int tm = r >> 3;
        const int hr = r & 7;
        if (tm < nt_q)
        {
            const float4 *src = reinterpret_cast<const float4 *>(
                q + ((size_t)(t0 + tm) * n_head + kvh * 8 + hr) * q4_attn_hd +
                c8 * 8);
            const float4 f0 = __ldg(src);
            const float4 f1 = __ldg(src + 1);
            const __half2 h0 = __floats2half2_rn(f0.x * scale, f0.y * scale);
            const __half2 h1 = __floats2half2_rn(f0.z * scale, f0.w * scale);
            const __half2 h2 = __floats2half2_rn(f1.x * scale, f1.y * scale);
            const __half2 h3 = __floats2half2_rn(f1.z * scale, f1.w * scale);
            *reinterpret_cast<uint4 *>(&sm_q[r][c8_sw * 8]) =
                make_uint4(*reinterpret_cast<const u32 *>(&h0),
                           *reinterpret_cast<const u32 *>(&h1),
                           *reinterpret_cast<const u32 *>(&h2),
                           *reinterpret_cast<const u32 *>(&h3));
        }
        else
            *reinterpret_cast<uint4 *>(&sm_q[r][c8_sw * 8]) =
                make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 32)
    {
        sm_m[tid] = -FLT_MAX;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 1.0f;
    }

    const __half2 h1152 = __float2half2_rn(1152.0f);
    const __half2 h1032 = __float2half2_rn(1032.0f);

    auto load_kv = [&](const u8 *cache, __half (&dst_kv)[bc][q4_attn_hd],
                       int c0, int nb, bool set_mask)
    {
#pragma unroll
        for (int pass = 0; pass < 8; ++pass)
        {
            const int idx = tid + pass * 128;
            const int r = idx >> 5;
            const int c8 = idx & 31;
            const int c8_sw = c8 ^ (r & 7);
            if (r < nb)
            {
                const u32 pk = (u32)cells[c0 + r];
                const int cell = (int)(pk & 0x00ffffffu);
                if (set_mask && c8 == 0)
                    sm_mask[r] = pk >> 24;
                const u8 *rp = cache + (size_t)cell * row_bytes;
                if constexpr (KV == 0)
                    q4_cp_async16(&dst_kv[r][c8_sw * 8],
                                  reinterpret_cast<const __half *>(rp) +
                                      kvh * q4_attn_hd + c8 * 8);
                else if constexpr (KV == 1)
                {
                    const uint2 raw = __ldg(
                        reinterpret_cast<const uint2 *>(rp + kvh * q4_attn_hd) +
                        c8);
                    const __half2 dh = __half2half2(__ldg(
                        reinterpret_cast<const __half *>(rp + kv_dim) +
                        kvh * 8 + (c8 >> 2)));
                    const u32 w0 = raw.x ^ 0x80808080u;
                    const u32 w1 = raw.y ^ 0x80808080u;
                    const u32 p0 = __byte_perm(w0, 0x64646464u, 0x5140u);
                    const u32 p1 = __byte_perm(w0, 0x64646464u, 0x7362u);
                    const u32 p2 = __byte_perm(w1, 0x64646464u, 0x5140u);
                    const u32 p3 = __byte_perm(w1, 0x64646464u, 0x7362u);
                    const __half2 h0 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p0), h1152),
                        dh);
                    const __half2 h1 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p1), h1152),
                        dh);
                    const __half2 h2 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p2), h1152),
                        dh);
                    const __half2 h3 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p3), h1152),
                        dh);
                    *reinterpret_cast<uint4 *>(&dst_kv[r][c8_sw * 8]) =
                        make_uint4(*reinterpret_cast<const u32 *>(&h0),
                                   *reinterpret_cast<const u32 *>(&h1),
                                   *reinterpret_cast<const u32 *>(&h2),
                                   *reinterpret_cast<const u32 *>(&h3));
                }
                else
                {
                    const u32 w = __ldg(reinterpret_cast<const u32 *>(
                                            rp + kvh * (q4_attn_hd >> 1)) +
                                        c8);
                    const __half2 dh = __half2half2(__ldg(
                        reinterpret_cast<const __half *>(rp + (kv_dim >> 1)) +
                        kvh * 8 + (c8 >> 2)));
                    const u32 lo4 = w & 0x0f0f0f0fu;
                    const u32 hi4 = (w >> 4) & 0x0f0f0f0fu;
                    const u32 t01 = __byte_perm(lo4, hi4, 0x5140u);
                    const u32 t45 = __byte_perm(lo4, hi4, 0x7362u);
                    const u32 p0 = __byte_perm(t01, 0x64646464u, 0x5140u);
                    const u32 p1 = __byte_perm(t01, 0x64646464u, 0x7362u);
                    const u32 p2 = __byte_perm(t45, 0x64646464u, 0x5140u);
                    const u32 p3 = __byte_perm(t45, 0x64646464u, 0x7362u);
                    const __half2 h0 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p0), h1032),
                        dh);
                    const __half2 h1 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p1), h1032),
                        dh);
                    const __half2 h2 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p2), h1032),
                        dh);
                    const __half2 h3 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2 *>(&p3), h1032),
                        dh);
                    *reinterpret_cast<uint4 *>(&dst_kv[r][c8_sw * 8]) =
                        make_uint4(*reinterpret_cast<const u32 *>(&h0),
                                   *reinterpret_cast<const u32 *>(&h1),
                                   *reinterpret_cast<const u32 *>(&h2),
                                   *reinterpret_cast<const u32 *>(&h3));
                }
            }
            else
            {
                if (set_mask && c8 == 0)
                    sm_mask[r] = 0u;
                *reinterpret_cast<uint4 *>(&dst_kv[r][c8_sw * 8]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if constexpr (KV == 0)
            q4_cp_commit();
    };

    const int step_c = N_SPLITS * bc;
    const int first_c = sp * bc;

    float acc0[8][4] = {};
    float acc1[8][4] = {};
    const int qa_r = lane & 7;
    const int qa_c8_bit = (lane >> 3) & 1;
    const int kb_row = 8 * warp + (lane & 7);
    const int vb_r0 = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int vb_c8_bit = lane >> 4;
    const bool has_mt1 = nt_q > 2;
    __syncthreads();

    for (int c0 = first_c; c0 < total; c0 += step_c)
    {
        const int nb = min(bc, total - c0);
        load_kv(kc, sm_kv, c0, nb, true);
        if constexpr (KV == 0)
            q4_cp_wait0();
        __syncthreads();

        float st0[4] = {};
        float st1[4] = {};
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
        {
            u32 a0[2], a1[2], bf[2];
            const int kc8 = (kk * 2 + qa_c8_bit) ^ qa_r;
            q4_ldmatrix_x2(bf, &sm_kv[kb_row][kc8 * 8]);
            q4_ldmatrix_x2(a0, &sm_q[qa_r][kc8 * 8]);
            q4_ldmatrix_x2(a1, &sm_q[8 + qa_r][kc8 * 8]);
            const u32 af0[4] = {a0[0], a1[0], a0[1], a1[1]};
            q4_mma_m16n8k16_f16_f32(st0, af0, bf[0], bf[1]);
            if (has_mt1)
            {
                u32 a2[2], a3[2];
                q4_ldmatrix_x2(a2, &sm_q[16 + qa_r][kc8 * 8]);
                q4_ldmatrix_x2(a3, &sm_q[24 + qa_r][kc8 * 8]);
                const u32 af1[4] = {a2[0], a3[0], a2[1], a3[1]};
                q4_mma_m16n8k16_f16_f32(st1, af1, bf[0], bf[1]);
            }
        }
        sm_s[gid][8 * warp + 2 * lid] = st0[0];
        sm_s[gid][8 * warp + 2 * lid + 1] = st0[1];
        sm_s[8 + gid][8 * warp + 2 * lid] = st0[2];
        sm_s[8 + gid][8 * warp + 2 * lid + 1] = st0[3];
        if (has_mt1)
        {
            sm_s[16 + gid][8 * warp + 2 * lid] = st1[0];
            sm_s[16 + gid][8 * warp + 2 * lid + 1] = st1[1];
            sm_s[24 + gid][8 * warp + 2 * lid] = st1[2];
            sm_s[24 + gid][8 * warp + 2 * lid + 1] = st1[3];
        }
        const u32 lane_mk = lane < nb ? sm_mask[lane] : 0u;
        __syncthreads();

        load_kv(vc, sm_kv, c0, nb, false);

        const int row_lim = nt_q * 8;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub)
        {
            const int g = warp + 4 * sub;
            if (g < row_lim)
            {
                const int tm = g >> 3;
                const bool v_ok = ((lane_mk >> tm) & 1u) != 0u;
                const float sv = v_ok ? sm_s[g][lane] : -FLT_MAX;
                const float rmax = wmax(sv);
                const float m_old = sm_m[g];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_new > m_old && m_old > -FLT_MAX)
                                        ? expf(m_old - m_new)
                                        : 1.0f;
                const float pv =
                    (v_ok && m_new > -FLT_MAX) ? expf(sv - m_new) : 0.0f;
                const float p_next = __shfl_down_sync(0xffffffffu, pv, 1);
                if ((lane & 1) == 0)
                {
                    const __half2 ph = __floats2half2_rn(pv, p_next);
                    sm_p[g][lane >> 1] = *reinterpret_cast<const u32 *>(&ph);
                }
                const float psum = wsum(pv);
                if (lane == 0)
                {
                    sm_m[g] = m_new;
                    sm_l[g] = sm_l[g] * alpha + psum;
                    sm_alpha[g] = alpha;
                }
            }
        }
        if constexpr (KV == 0)
            q4_cp_wait0();
        __syncthreads();

        const float al0 = sm_alpha[gid];
        const float al1 = sm_alpha[8 + gid];
        if (al0 != 1.0f || al1 != 1.0f)
        {
#pragma unroll
            for (int id_loc = 0; id_loc < 8; ++id_loc)
            {
                acc0[id_loc][0] *= al0;
                acc0[id_loc][1] *= al0;
                acc0[id_loc][2] *= al1;
                acc0[id_loc][3] *= al1;
            }
        }
        if (has_mt1)
        {
            const float al2 = sm_alpha[16 + gid];
            const float al3 = sm_alpha[24 + gid];
            if (al2 != 1.0f || al3 != 1.0f)
            {
#pragma unroll
                for (int id_loc = 0; id_loc < 8; ++id_loc)
                {
                    acc1[id_loc][0] *= al2;
                    acc1[id_loc][1] *= al2;
                    acc1[id_loc][2] *= al3;
                    acc1[id_loc][3] *= al3;
                }
            }
        }

        const u32 p0_a[4] = {sm_p[gid][lid], sm_p[8 + gid][lid],
                             sm_p[gid][4 + lid], sm_p[8 + gid][4 + lid]};
        const u32 p0_b[4] = {sm_p[gid][8 + lid], sm_p[8 + gid][8 + lid],
                             sm_p[gid][12 + lid], sm_p[8 + gid][12 + lid]};
        u32 p1_a[4], p1_b[4];
        if (has_mt1)
        {
            p1_a[0] = sm_p[16 + gid][lid];
            p1_a[1] = sm_p[24 + gid][lid];
            p1_a[2] = sm_p[16 + gid][4 + lid];
            p1_a[3] = sm_p[24 + gid][4 + lid];
            p1_b[0] = sm_p[16 + gid][8 + lid];
            p1_b[1] = sm_p[24 + gid][8 + lid];
            p1_b[2] = sm_p[16 + gid][12 + lid];
            p1_b[3] = sm_p[24 + gid][12 + lid];
        }
#pragma unroll
        for (int id_loc = 0; id_loc < 4; ++id_loc)
        {
            const int id = 4 * warp + id_loc;
            const int vc8 = (id * 2 + vb_c8_bit) ^ (lane & 7);
            u32 vf0[4], vf1[4];
            q4_ldmatrix_x4_tr(vf0, &sm_kv[vb_r0][vc8 * 8]);
            q4_ldmatrix_x4_tr(vf1, &sm_kv[16 + vb_r0][vc8 * 8]);
            q4_mma_m16n8k16_f16_f32(acc0[2 * id_loc], p0_a, vf0[0], vf0[1]);
            q4_mma_m16n8k16_f16_f32(acc0[2 * id_loc + 1], p0_a, vf0[2], vf0[3]);
            q4_mma_m16n8k16_f16_f32(acc0[2 * id_loc], p0_b, vf1[0], vf1[1]);
            q4_mma_m16n8k16_f16_f32(acc0[2 * id_loc + 1], p0_b, vf1[2], vf1[3]);
            if (has_mt1)
            {
                q4_mma_m16n8k16_f16_f32(acc1[2 * id_loc], p1_a, vf0[0], vf0[1]);
                q4_mma_m16n8k16_f16_f32(acc1[2 * id_loc + 1], p1_a, vf0[2],
                                        vf0[3]);
                q4_mma_m16n8k16_f16_f32(acc1[2 * id_loc], p1_b, vf1[0], vf1[1]);
                q4_mma_m16n8k16_f16_f32(acc1[2 * id_loc + 1], p1_b, vf1[2],
                                        vf1[3]);
            }
        }
        if (c0 + step_c < total)
            __syncthreads();
    }

    auto write_tok = [&](int tm, const float (&ac)[8][4], int pair_off)
    {
        if (tm >= nt_q)
            return;
        const int g_row = tm * 8 + gid;
        const int h = kvh * 8 + gid;
        if constexpr (N_SPLITS == 1)
        {
            const float inv = sm_l[g_row] > 0.0f ? (1.0f / sm_l[g_row]) : 0.0f;
            float *dst =
                out_or_part + ((size_t)(t0 + tm) * n_head + h) * q4_attn_hd;
            const float *gh =
                q_full ? (q_full +
                          ((size_t)(t0 + tm) * n_head + h) * (2 * q4_attn_hd) +
                          q4_attn_hd)
                       : nullptr;
#pragma unroll
            for (int id_loc = 0; id_loc < 8; ++id_loc)
            {
                const int col0 = 64 * warp + 8 * id_loc + 2 * lid;
                float v0 = ac[id_loc][pair_off] * inv;
                float v1 = ac[id_loc][pair_off + 1] * inv;
                if (gh)
                {
                    v0 *= sigm(gh[col0]);
                    v1 *= sigm(gh[col0 + 1]);
                }
                *reinterpret_cast<float2 *>(dst + col0) = make_float2(v0, v1);
            }
        }
        else
        {
            float *pt = out_or_part +
                        (((size_t)(t0 + tm) * n_head + h) * N_SPLITS + sp) *
                            q4_attn_part;
            if (warp == 0 && lid == 0)
            {
                pt[0] = sm_m[g_row];
                pt[1] = sm_l[g_row];
            }
#pragma unroll
            for (int id_loc = 0; id_loc < 8; ++id_loc)
            {
                const int col0 = 64 * warp + 8 * id_loc + 2 * lid;
                pt[2 + col0] = ac[id_loc][pair_off];
                pt[2 + col0 + 1] = ac[id_loc][pair_off + 1];
            }
        }
    };

    write_tok(0, acc0, 0);
    write_tok(1, acc0, 2);
    if (has_mt1)
    {
        write_tok(2, acc1, 0);
        write_tok(3, acc1, 2);
    }
}

template <int N_SPLITS>
__global__ fn __launch_bounds__(q4_attn_hd)
k_sparse_attn_combine_splits(const float *__restrict__ part,
                             float *__restrict__ out, int n_head,
                             const float *__restrict__ q_full) -> void
{
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float *p = part + ((size_t)t * n_head + h) * N_SPLITS * q4_attn_part;
    float m = -FLT_MAX;
#pragma unroll
    for (int c = 0; c < N_SPLITS; ++c)
    {
        const float *pc = p + (size_t)c * q4_attn_part;
        if (pc[1] > 0.0f)
            m = fmaxf(m, pc[0]);
    }
    float l = 0.0f, a = 0.0f;
#pragma unroll
    for (int c = 0; c < N_SPLITS; ++c)
    {
        const float *pc = p + (size_t)c * q4_attn_part;
        if (pc[1] > 0.0f)
        {
            const float s = expf(pc[0] - m);
            l += s * pc[1];
            a += s * pc[2 + tid];
        }
    }
    float v = l > 0.0f ? (a / l) : 0.0f;
    if (q_full)
        v *= sigm(q_full[((size_t)t * n_head + h) * (2 * q4_attn_hd) +
                         q4_attn_hd + tid]);
    out[((size_t)t * n_head + h) * q4_attn_hd + tid] = v;
}

template <int KV>
__global__ fn __launch_bounds__(256)
k_sparse_attn_online_g8(const float *__restrict__ q,
                        const u8 *__restrict__ kc, const u8 *__restrict__ vc,
                        const i32 *__restrict__ sel_cells,
                        const i32 *__restrict__ sel_counts,
                        const i32 *__restrict__ pos, float *__restrict__ out,
                        int max_sel, int n_head, int n_head_kv, float scale,
                        size_t row_bytes,
                        const float *__restrict__ q_full) -> void
{
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sc = sel_counts[t];
    const bool dense = sc < 0;
    const int total = dense ? (pos[t] + 1) : sc;
    const int kv_dim = n_head_kv * q4_attn_hd;
    const i32 *cells = dense ? nullptr : (sel_cells + (size_t)t * max_sel);
    const int h = kvh * 8 + warp;
    const int d0 = lane * 8;
    const int pad = d0 + ((d0 >> 5) << 2);

    float q_reg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        q_reg[j] = q[((size_t)t * n_head + h) * q4_attn_hd + d0 + j] * scale;

    float vo[8] = {};
    float m = -FLT_MAX;
    float l = 0.0f;

    __shared__ float sm_kv[8][288];

    for (int c0 = 0; c0 < total; c0 += 8)
    {
        const int nb = min(8, total - c0);
        if (warp < nb)
        {
            const int cell = dense ? (c0 + warp) : cells[c0 + warp];
            float kf[8];
            kv_load8<KV>(kc + (size_t)cell * row_bytes, kvh * q4_attn_hd + d0,
                         kv_dim, kf);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sm_kv[warp][pad + j] = kf[j];
        }
        __syncthreads();

        float wk[8];
        float m_new = m;
        float s_arr[8];
        for (int k = 0; k < nb; ++k)
        {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s = fmaf(q_reg[j], sm_kv[k][pad + j], s);
            s = wsum(s);
            s_arr[k] = s;
            m_new = fmaxf(m_new, s);
        }
        const float alpha = m > -FLT_MAX ? expf(m - m_new) : 0.0f;
        l *= alpha;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            vo[j] *= alpha;
        m = m_new;
        for (int k = 0; k < nb; ++k)
        {
            const float e = expf(s_arr[k] - m);
            wk[k] = e;
            l += e;
        }
        __syncthreads();

        if (warp < nb)
        {
            const int cell = dense ? (c0 + warp) : cells[c0 + warp];
            float vf[8];
            kv_load8<KV>(vc + (size_t)cell * row_bytes, kvh * q4_attn_hd + d0,
                         kv_dim, vf);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sm_kv[warp][pad + j] = vf[j];
        }
        __syncthreads();

        for (int k = 0; k < nb; ++k)
        {
            const float e = wk[k];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                vo[j] = fmaf(e, sm_kv[k][pad + j], vo[j]);
        }
        __syncthreads();
    }

    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    float *oh = out + ((size_t)t * n_head + h) * q4_attn_hd + d0;
    const float *gh =
        q_full ? (q_full + ((size_t)t * n_head + h) * (2 * q4_attn_hd) +
                  q4_attn_hd + d0)
               : nullptr;
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        float v = vo[j] * inv_l;
        if (gh)
            v *= sigm(gh[j]);
        oh[j] = v;
    }
}

__global__ fn __launch_bounds__(q4_attn_hd)
k_sparse_attn_combine(const float *__restrict__ part,
                      const i32 *__restrict__ sel_counts,
                      const i32 *__restrict__ pos, float *__restrict__ out,
                      int n_head, int n_chunks, int chunk_sz,
                      const float *__restrict__ q_full) -> void
{
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int sc = sel_counts[t];
    const int total = sc < 0 ? (pos[t] + 1) : sc;
    const int used = (total + chunk_sz - 1) / chunk_sz;
    const float *p = part + ((size_t)t * n_head + h) * n_chunks * q4_attn_part;
    float m = -FLT_MAX;
    for (int c = 0; c < used; ++c)
        m = fmaxf(m, p[(size_t)c * q4_attn_part]);
    float l = 0.0f, a = 0.0f;
    for (int c = 0; c < used; ++c)
    {
        const float *pc = p + (size_t)c * q4_attn_part;
        const float s = expf(pc[0] - m);
        l += s * pc[1];
        a += s * pc[2 + tid];
    }
    float v = a / l;
    if (q_full)
        v *= sigm(q_full[((size_t)t * n_head + h) * (2 * q4_attn_hd) +
                         q4_attn_hd + tid]);
    out[((size_t)t * n_head + h) * q4_attn_hd + tid] = v;
}

__global__ fn __launch_bounds__(256)
k_moe_route(const float *__restrict__ logits, i32 *__restrict__ ids,
            float *__restrict__ weights, int n_expert, int n_used,
            float prune_min, int renorm_l2, int k_train, int alpha_mode,
            float global_alpha, const i32 *__restrict__ vram_slot_of) -> void
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float *row = logits + (size_t)t * n_expert;
    __shared__ float probs[512];
    __shared__ float wv[8];
    __shared__ i32 wi[8];
    __shared__ i32 top_i[16];
    __shared__ float top_w[16];
    const int k_tr =
        k_train > 0 ? min(k_train, min(n_expert, 16)) : n_used;
    const int k_sel =
        (alpha_mode == 2 && !vram_slot_of) ? max(n_used, k_tr) : n_used;
    float mx = -FLT_MAX;
    for (int e = tid; e < n_expert; e += 256)
        mx = fmaxf(mx, row[e]);
    mx = bmax(mx);
    float sum = 0.0f;
    for (int e = tid; e < n_expert; e += 256)
    {
        const float p = expf(row[e] - mx);
        probs[e] = p;
        sum += p;
    }
    const float inv = 1.0f / bsum(sum);
    for (int e = tid; e < n_expert; e += 256)
    {
        float pv = probs[e] * inv;
        if (vram_slot_of && vram_slot_of[e] < 0)
            pv = -1.0f;
        probs[e] = pv;
    }
    __syncthreads();
    for (int k = 0; k < k_sel; ++k)
    {
        float bv = -1.0f;
        i32 bi = n_expert;
        for (int e = tid; e < n_expert; e += 256)
        {
            const float v = probs[e];
            if (v > bv || (v == bv && e < bi))
            {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi))
            {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0)
        {
            wv[warp] = bv;
            wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0)
        {
            float fv = lane < 8 ? wv[lane] : -1.0f;
            i32 fi = lane < 8 ? wi[lane] : n_expert;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1)
            {
                const float ov = __shfl_xor_sync(0xffffffffu, fv, o);
                const i32 oi = __shfl_xor_sync(0xffffffffu, fi, o);
                if (ov > fv || (ov == fv && oi < fi))
                {
                    fv = ov;
                    fi = oi;
                }
            }
            if (lane == 0)
            {
                const i32 best = fi < n_expert ? fi : 0;
                top_i[k] = best;
                top_w[k] = fv;
                probs[best] = -2.0f;
            }
        }
        __syncthreads();
    }
    if (tid != 0)
        return;
    float sum_r = 0.0f;
    for (int k = 0; k < n_used; ++k)
        sum_r += top_w[k];
    float nw = sum_r > 0.0f ? 1.0f / sum_r : 0.0f;
    if (alpha_mode == 2)
    {
        if (vram_slot_of)
            nw = ((float)n_used / (float)max(k_tr, 1)) / fmaxf(sum_r, 1e-8f);
        else
        {
            float sum_tr = 0.0f;
            for (int k = 0; k < k_tr; ++k)
                sum_tr += top_w[k];
            nw = 1.0f / fmaxf(sum_tr, 1e-8f);
        }
    }
    else if (alpha_mode == 1)
        nw = global_alpha / fmaxf(sum_r, 1e-8f);
    float orig_sum = 0.0f, orig_sq = 0.0f, kept_sq = 0.0f, kept_sum = 0.0f;
    for (int k = 0; k < n_used; ++k)
    {
        top_w[k] *= nw;
        orig_sum += top_w[k];
        orig_sq += top_w[k] * top_w[k];
    }
    if (prune_min > 0.0f)
    {
        for (int k = 0; k < n_used; ++k)
        {
            if (k > 0 && top_w[k] < prune_min)
                top_w[k] = 0.0f;
            kept_sq += top_w[k] * top_w[k];
            kept_sum += top_w[k];
        }
        const float scale =
            renorm_l2 ? (kept_sq > 0.0f ? sqrtf(orig_sq / kept_sq) : 1.0f)
                      : (kept_sum > 0.0f ? orig_sum / kept_sum : 1.0f);
        for (int k = 0; k < n_used; ++k)
            top_w[k] *= scale;
    }
    for (int k = 0; k < n_used; ++k)
    {
        ids[(size_t)t * n_used + k] = top_i[k];
        weights[(size_t)t * n_used + k] = top_w[k];
    }
}

__global__ fn k_moe_combine_shared(const float *__restrict__ parts,
                                   const float *__restrict__ weights,
                                   const float *__restrict__ sh_out,
                                   const float *__restrict__ sh_gate_logit,
                                   float *__restrict__ out, int n_embd,
                                   int n_used, int n_tokens) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tokens * n_embd;
    if (idx >= total)
        return;
    const int t = (int)(idx / (size_t)n_embd);
    const int i = (int)(idx % (size_t)n_embd);
    const float *wt = weights + (size_t)t * n_used;
    const float *pt = parts + (size_t)t * n_used * n_embd;
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k)
    {
        const float w = wt[k];
        if (w != 0.0f)
            acc = fmaf(w, pt[(size_t)k * n_embd + i], acc);
    }
    if (sh_out && sh_gate_logit)
        acc = fmaf(sigm(sh_gate_logit[t]), sh_out[idx], acc);
    out[idx] = acc;
}

__global__ fn __launch_bounds__(256)
k_mtp_eh_prep(const float *__restrict__ tok_embd,
              const float *__restrict__ h_hc, const float *__restrict__ enorm,
              const float *__restrict__ hnorm, float *__restrict__ eh_in,
              int n_embd, int hc, float eps) -> void
{
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float *e = tok_embd + (size_t)t * n_embd;
    const float *h = h_hc + ((size_t)t * hc + c) * n_embd;
    const float *hn = hnorm + (size_t)c * n_embd;
    float *dst = eh_in + ((size_t)t * hc + c) * (2 * n_embd);
    float ess = 0.0f, hss = 0.0f;
    for (int i = tid; i < n_embd; i += 256)
    {
        const float ev = e[i], hv = h[i];
        ess += ev * ev;
        hss += hv * hv;
    }
    const float re = rsqrtf(bsum(ess) / (float)n_embd + eps);
    const float rh = rsqrtf(bsum(hss) / (float)n_embd + eps);
    for (int i = tid; i < n_embd; i += 256)
    {
        dst[i] = e[i] * re * enorm[i];
        dst[n_embd + i] = h[i] * rh * hn[i];
    }
}

fn device_major() -> int
{
    static int major = []
    {
        int dev = 0, m = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev);
        return m;
    }();
    return major;
}

fn device_minor() -> int
{
    static int minor = []
    {
        int dev = 0, m = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMinor, dev);
        return m;
    }();
    return minor;
}

__device__ __forceinline__ fn q4_ldsm_x4(int (&r)[4], const void *p) -> void
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"((unsigned)__cvta_generic_to_shared(p)));
#else
    (void)r;
    (void)p;
#endif
}

__device__ __forceinline__ fn q4_mma_s8(int (&d)[4], int a0, int a1, int a2,
                                        int a3, int b0, int b1) -> void
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

__global__ fn __launch_bounds__(256, 2)
k_q4_gemm_q8_0_imma(const u8 *__restrict__ w_raw, const i8 *__restrict__ w_qs,
                    const __half *__restrict__ w_d,
                    const q8_blk *__restrict__ x_q, float *__restrict__ y,
                    int n_in, int n_out, int n_tokens) -> void
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    cx int LD = 36;
    cx int SZ = 64 * LD;
    cx int SZ_D = 64 * 4;
    __shared__ alignas(16) u32 s_w[2 * SZ];
    __shared__ alignas(16) u32 s_a[2 * SZ];
    __shared__ float s_wd[2 * SZ_D];
    __shared__ float s_ad[2 * SZ_D];

    const int row_base = (int)blockIdx.x * 64;
    const int tok_base = (int)blockIdx.y * 64;
    const int nr = min(64, n_out - row_base);
    const int nv = min(64, n_tokens - tok_base);
    if (nr <= 0 || nv <= 0)
        return;

    const int tid = threadIdx.x;
    const int wr = tid >> 2, wp = tid & 3;
    const int nb = n_in >> 5;
    const int ns = n_in >> 7;

    auto load_w = [&](int st, uint4 (&wq)[2], float &wd)
    {
        if (wr < nr)
        {
            if (w_qs && w_d)
            {
                const uint4 *p16 = reinterpret_cast<const uint4 *>(
                    w_qs + (size_t)(row_base + wr) * n_in + st * 128 + wp * 32);
                wq[0] = __ldg(p16);
                wq[1] = __ldg(p16 + 1);
                wd = __half2float(
                    __ldg(w_d + (size_t)(row_base + wr) * nb + st * 4 + wp));
            }
            else
            {
                const size_t bi =
                    (size_t)(row_base + wr) * nb + (size_t)(st * 4 + wp);
                const u8 *bp = w_raw + bi * 34u;
                if ((wp & 1) == 0)
                {
                    const u32 *p4 = reinterpret_cast<const u32 *>(bp);
                    u32 r[9];
#pragma unroll
                    for (int k = 0; k < 9; ++k)
                        r[k] = __ldg(p4 + k);
                    wd = __half2float(__ushort_as_half((u16)(r[0] & 0xffffu)));
                    wq[0] = make_uint4(__funnelshift_r(r[0], r[1], 16),
                                       __funnelshift_r(r[1], r[2], 16),
                                       __funnelshift_r(r[2], r[3], 16),
                                       __funnelshift_r(r[3], r[4], 16));
                    wq[1] = make_uint4(__funnelshift_r(r[4], r[5], 16),
                                       __funnelshift_r(r[5], r[6], 16),
                                       __funnelshift_r(r[6], r[7], 16),
                                       __funnelshift_r(r[7], r[8], 16));
                }
                else
                {
                    const u32 d_word =
                        __ldg(reinterpret_cast<const u32 *>(bp - 2));
                    const u32 *q4 = reinterpret_cast<const u32 *>(bp + 2);
                    wd = __half2float(__ushort_as_half((u16)(d_word >> 16)));
                    wq[0] = make_uint4(__ldg(q4 + 0), __ldg(q4 + 1),
                                       __ldg(q4 + 2), __ldg(q4 + 3));
                    wq[1] = make_uint4(__ldg(q4 + 4), __ldg(q4 + 5),
                                       __ldg(q4 + 6), __ldg(q4 + 7));
                }
            }
        }
        else
        {
            wq[0] = make_uint4(0, 0, 0, 0);
            wq[1] = make_uint4(0, 0, 0, 0);
            wd = 0.0f;
        }
    };
    auto store_w = [&](int b, const uint4 (&wq)[2], float wd)
    {
        uint4 *dst =
            reinterpret_cast<uint4 *>(s_w + b * SZ + wr * LD + wp * 8);
        dst[0] = wq[0];
        dst[1] = wq[1];
        s_wd[b * SZ_D + tid] = wd;
    };
    auto load_a = [&](int st, u32 (&ar)[9])
    {
        if (wr < nv)
        {
            const u32 *ap = reinterpret_cast<const u32 *>(
                x_q + (size_t)(tok_base + wr) * nb + st * 4 + wp);
#pragma unroll
            for (int k = 0; k < 9; ++k)
                ar[k] = __ldg(ap + k);
        }
        else
        {
#pragma unroll
            for (int k = 0; k < 9; ++k)
                ar[k] = 0u;
        }
    };
    auto store_a = [&](int b, const u32 (&ar)[9])
    {
        uint4 *dst =
            reinterpret_cast<uint4 *>(s_a + b * SZ + wr * LD + wp * 8);
        dst[0] = make_uint4(ar[1], ar[2], ar[3], ar[4]);
        dst[1] = make_uint4(ar[5], ar[6], ar[7], ar[8]);
        s_ad[b * SZ_D + tid] =
            __half2float(__ushort_as_half((u16)(ar[0] & 0xffffu)));
    };

    const int warp = tid >> 5, lane = tid & 31;
    const int wr_w = warp & 3, wc_w = warp >> 2;
    const int r0 = 16 * wr_w;
    const int c0 = 32 * wc_w;
    const int g_l = lane >> 2, t_l = lane & 3;
    const int ra = r0 + g_l, rb = ra + 8;
    const int a_row = r0 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col = 4 * (lane >> 4);
    const int b_row_off = (lane & 7) + 8 * (lane >> 4);
    const int b_col = 4 * ((lane >> 3) & 1);
    float acc[4][4] = {};

    uint4 wq[2];
    float wd = 0.0f;
    u32 ar[9];
    load_w(0, wq, wd);
    load_a(0, ar);
    store_w(0, wq, wd);
    store_a(0, ar);
    __syncthreads();

    for (int st = 0; st < ns; ++st)
    {
        const int b = st & 1;
        if (st + 1 < ns)
        {
            load_w(st + 1, wq, wd);
            load_a(st + 1, ar);
        }
        const u32 *const W = s_w + b * SZ;
        const u32 *const Ab = s_a + b * SZ;
        const float *const Wd = s_wd + b * SZ_D;
        const float *const Db = s_ad + b * SZ_D;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk)
        {
            const float ba = Wd[ra * 4 + blk], bb = Wd[rb * 4 + blk];
            int av[4];
            q4_ldsm_x4(av, W + a_row * LD + blk * 8 + a_col);
#pragma unroll
            for (int j = 0; j < 4; j += 2)
            {
                if (c0 + 8 * j >= nv)
                    break;
                int bv[4];
                q4_ldsm_x4(bv, Ab + (c0 + 8 * j + b_row_off) * LD + blk * 8 +
                                   b_col);
                int d0[4], d1[4];
                q4_mma_s8(d0, av[0], av[1], av[2], av[3], bv[0], bv[1]);
                q4_mma_s8(d1, av[0], av[1], av[2], av[3], bv[2], bv[3]);
                const int col0 = c0 + 8 * j + 2 * t_l;
                const float ax0 = Db[col0 * 4 + blk];
                const float ax1 = Db[(col0 + 1) * 4 + blk];
                acc[j][0] = fmaf((float)d0[0], ba * ax0, acc[j][0]);
                acc[j][1] = fmaf((float)d0[1], ba * ax1, acc[j][1]);
                acc[j][2] = fmaf((float)d0[2], bb * ax0, acc[j][2]);
                acc[j][3] = fmaf((float)d0[3], bb * ax1, acc[j][3]);
                if (c0 + 8 * (j + 1) < nv)
                {
                    const int col2 = col0 + 8;
                    const float ax2 = Db[col2 * 4 + blk];
                    const float ax3 = Db[(col2 + 1) * 4 + blk];
                    acc[j + 1][0] =
                        fmaf((float)d1[0], ba * ax2, acc[j + 1][0]);
                    acc[j + 1][1] =
                        fmaf((float)d1[1], ba * ax3, acc[j + 1][1]);
                    acc[j + 1][2] =
                        fmaf((float)d1[2], bb * ax2, acc[j + 1][2]);
                    acc[j + 1][3] =
                        fmaf((float)d1[3], bb * ax3, acc[j + 1][3]);
                }
            }
        }
        if (st + 1 < ns)
        {
            store_w(b ^ 1, wq, wd);
            store_a(b ^ 1, ar);
        }
        __syncthreads();
    }

    float *const F = reinterpret_cast<float *>(s_w);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int col0 = c0 + 8 * j + 2 * t_l;
        if (col0 < nv)
        {
            F[col0 * 65 + ra] = acc[j][0];
            F[col0 * 65 + rb] = acc[j][2];
        }
        if (col0 + 1 < nv)
        {
            F[(col0 + 1) * 65 + ra] = acc[j][1];
            F[(col0 + 1) * 65 + rb] = acc[j][3];
        }
    }
    __syncthreads();
    for (int c = warp; c < nv; c += 8)
        for (int r = lane; r < nr; r += 32)
            y[(size_t)(tok_base + c) * n_out + row_base + r] = F[c * 65 + r];
#else
    (void)w_raw;
    (void)w_qs;
    (void)w_d;
    (void)x_q;
    (void)y;
    (void)n_in;
    (void)n_out;
    (void)n_tokens;
#endif
}

}

fn q4_hc_init(const float *embd, float *res_hc, int n, int hc, int n_tokens,
              void *stream) -> void
{
    const size_t total = (size_t)n_tokens * hc * n;
    k_hc_init<<<(unsigned)((total + 255) / 256), 256, 0,
                (cudaStream_t)stream>>>(embd, res_hc, n, hc, n_tokens);
    check_cu("q4_hc_init");
}

fn q4_hc_norm(const float *res_hc, const float *gamma, float *xn, int n, int hc,
              int n_tokens, float eps, void *stream, void *xq_out,
              void *bf16_out) -> void
{
    k_hc_norm<<<dim3(hc, n_tokens), 256, 0, (cudaStream_t)stream>>>(
        res_hc, gamma, xn, static_cast<q8_blk *>(xq_out),
        static_cast<u16 *>(bf16_out), n, hc, eps);
    check_cu("q4_hc_norm");
}

fn q4_hc_down_silu(const float *lo_inj, float *lo, float *inj, int lr, int hc,
                   int n_tokens, bool fused, void *stream,
                   void *lo_bf16_out) -> void
{
    if (n_tokens <= 0)
        return;
    auto s = (cudaStream_t)stream;
    u16 *lob = static_cast<u16 *>(lo_bf16_out);
    if (fused)
    {
        const unsigned bx = (unsigned)((lr + hc + 255) / 256);
        k_hc_down_silu_fused<<<dim3(bx, (unsigned)n_tokens), 256, 0, s>>>(
            lo_inj, lo, inj, lob, lr, hc);
    }
    else
    {
        const unsigned bx = (unsigned)((std::max(lr, hc) + 255) / 256);
        k_hc_down_silu_sep<<<dim3(bx, (unsigned)n_tokens), 256, 0, s>>>(
            lo, inj, lob, lr, hc);
    }
    check_cu("q4_hc_down_silu");
}

fn q4_hc_gate_mix(const float *xn, const float *gate, float *mixed, int n,
                  int hc, int n_tokens, void *stream) -> void
{
    if (n_tokens <= 0 || n <= 0)
        return;
    auto s = (cudaStream_t)stream;
    if ((n & 3) == 0 &&
        ((((uintptr_t)xn | (uintptr_t)gate | (uintptr_t)mixed) & 15u) == 0))
    {
        const int n4 = n >> 2;
        const unsigned bx = (unsigned)((n4 + 255) / 256);
        k_hc_gate_mix_f4<<<dim3(bx, (unsigned)n_tokens), 256, 0, s>>>(
            reinterpret_cast<const float4 *>(xn),
            reinterpret_cast<const float4 *>(gate),
            reinterpret_cast<float4 *>(mixed), n4, hc);
    }
    else
    {
        const size_t total = (size_t)n_tokens * n;
        k_hc_gate_mix<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(
            xn, gate, mixed, n, hc, n_tokens);
    }
    check_cu("q4_hc_gate_mix");
}

fn q4_hc_combine(float *res_hc, const float *bo, const float *inj, int n,
                 int hc, int n_tokens, void *stream) -> void
{
    if (n_tokens <= 0 || n <= 0)
        return;
    auto s = (cudaStream_t)stream;
    if ((n & 3) == 0 && ((((uintptr_t)res_hc | (uintptr_t)bo) & 15u) == 0))
    {
        const int n4 = n >> 2;
        const unsigned bx = (unsigned)((n4 + 255) / 256);
        k_hc_combine_f4<<<dim3(bx, (unsigned)hc, (unsigned)n_tokens), 256, 0,
                          s>>>(reinterpret_cast<float4 *>(res_hc),
                               reinterpret_cast<const float4 *>(bo), inj, n4,
                               hc);
    }
    else
    {
        const size_t total = (size_t)n_tokens * hc * n;
        k_hc_combine<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(
            res_hc, bo, inj, n, hc, n_tokens);
    }
    check_cu("q4_hc_combine");
}

fn q4_hc_combine_norm(float *res_hc, const float *bo, const float *inj,
                      const float *gamma, float *xn, int n, int hc,
                      int n_tokens, float eps, void *stream, void *xq_out,
                      void *bf16_out) -> void
{
    k_hc_combine_norm<<<dim3(hc, n_tokens), 256, 0, (cudaStream_t)stream>>>(
        res_hc, bo, inj, gamma, xn, static_cast<q8_blk *>(xq_out),
        static_cast<u16 *>(bf16_out), n, hc, eps);
    check_cu("q4_hc_combine_norm");
}

fn q4_bf16_mm(const void *w_bf16, const float *x, float *y, int n_in, int n_out,
              int n_tokens, void *cublas, void *x_bf16_scratch,
              void *stream) -> void
{
    auto s = (cudaStream_t)stream;
    const auto *w = static_cast<const u16 *>(w_bf16);
    if (n_tokens > 8 && cublas && x_bf16_scratch && device_major() >= 8)
    {
        q4_f32_to_bf16(x, x_bf16_scratch, (size_t)n_tokens * n_in, stream);
        q4_gemm_bf16(cublas, w_bf16, x_bf16_scratch, y, n_in, n_out, n_tokens);
        return;
    }
    const unsigned grid = (unsigned)((n_out + 7) / 8);
    for (int t0 = 0; t0 < n_tokens; t0 += 8)
    {
        const int nt = std::min(8, n_tokens - t0);
        const float *xt = x + (size_t)t0 * n_in;
        float *yt = y + (size_t)t0 * n_out;
        switch (nt)
        {
        case 1:
            k_bf16_gemv<1><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 2:
            k_bf16_gemv<2><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 3:
            k_bf16_gemv<3><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 4:
            k_bf16_gemv<4><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 5:
            k_bf16_gemv<5><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 6:
            k_bf16_gemv<6><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 7:
            k_bf16_gemv<7><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        default:
            k_bf16_gemv<8><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        }
    }
    check_cu("q4_bf16_mm");
}

fn q4_f32_mm(const float *w_f32, const float *x, float *y, int n_in, int n_out,
             int n_tokens, void *cublas, void *stream) -> void
{
    auto s = (cudaStream_t)stream;
    if (n_tokens > 8 && cublas)
    {
        const float one = 1.0f, zero = 0.0f;
        check_blas(cublasSgemm((cublasHandle_t)cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                               n_out, n_tokens, n_in, &one, w_f32, n_in, x,
                               n_in, &zero, y, n_out),
                   "q4_f32_mm");
        return;
    }
    const unsigned grid = (unsigned)((n_out + 7) / 8);
    for (int t0 = 0; t0 < n_tokens; t0 += 8)
    {
        const int nt = std::min(8, n_tokens - t0);
        const float *xt = x + (size_t)t0 * n_in;
        float *yt = y + (size_t)t0 * n_out;
        switch (nt)
        {
        case 1:
            k_f32_gemv<1><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        case 2:
            k_f32_gemv<2><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        case 3:
            k_f32_gemv<3><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        case 4:
            k_f32_gemv<4><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        case 5:
            k_f32_gemv<5><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        case 6:
            k_f32_gemv<6><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        case 7:
            k_f32_gemv<7><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        default:
            k_f32_gemv<8><<<grid, 256, 0, s>>>(w_f32, xt, yt, n_in, n_out);
            break;
        }
    }
    check_cu("q4_f32_mm");
}

fn q4_f32_mm_pair(const float *w0, const float *w1, const float *x, float *y0,
                  float *y1, int n_in, int n_out0, int n_out1, int n_tokens,
                  void *cublas, void *stream) -> void
{
    if (n_tokens > 8 || (n_in & 3) != 0)
    {
        q4_f32_mm(w0, x, y0, n_in, n_out0, n_tokens, cublas, stream);
        q4_f32_mm(w1, x, y1, n_in, n_out1, n_tokens, cublas, stream);
        return;
    }
    auto s = (cudaStream_t)stream;
    const unsigned grid = (unsigned)((n_out0 + n_out1 + 7) / 8);
    switch (n_tokens)
    {
    case 1:
        k_f32_gemv_pair<1><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    case 2:
        k_f32_gemv_pair<2><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    case 3:
        k_f32_gemv_pair<3><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    case 4:
        k_f32_gemv_pair<4><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    case 5:
        k_f32_gemv_pair<5><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    case 6:
        k_f32_gemv_pair<6><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    case 7:
        k_f32_gemv_pair<7><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    default:
        k_f32_gemv_pair<8><<<grid, 256, 0, s>>>(w0, w1, x, y0, y1, n_in, n_out0,
                                                n_out1);
        break;
    }
    check_cu("q4_f32_mm_pair");
}

template <int NT>
__global__ fn __launch_bounds__(256)
k_f16_gemv(const __half *__restrict__ w, const float *__restrict__ x,
           float *__restrict__ y, int n_in, int n_out) -> void
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= n_out)
        return;
    const __half *wr = w + (size_t)row * n_in;
    float acc[NT] = {};
    for (int c = lane * 2; c < n_in; c += 64)
    {
        const float2 wf =
            __half22float2(*reinterpret_cast<const __half2 *>(wr + c));
#pragma unroll
        for (int t = 0; t < NT; ++t)
        {
            const float2 xv =
                *reinterpret_cast<const float2 *>(x + (size_t)t * n_in + c);
            acc[t] = fmaf(wf.x, xv.x, fmaf(wf.y, xv.y, acc[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
    {
        const float v = wsum(acc[t]);
        if (lane == 0)
            y[(size_t)t * n_out + row] = v;
    }
}

fn q4_f16_mm(const void *w_f16, const float *x, float *y, int n_in, int n_out,
             int n_tokens, void *cublas, void *x_f16_scratch,
             void *stream) -> void
{
    auto s = (cudaStream_t)stream;
    const auto *w = static_cast<const __half *>(w_f16);
    if (n_tokens > 8 && cublas && x_f16_scratch)
    {
        q4_f32_to_f16(x, x_f16_scratch, (size_t)n_tokens * n_in, stream);
        q4_gemm_f16(cublas, w_f16, x_f16_scratch, y, n_in, n_out, n_tokens);
        return;
    }
    const unsigned grid = (unsigned)((n_out + 7) / 8);
    for (int t0 = 0; t0 < n_tokens; t0 += 8)
    {
        const int nt = std::min(8, n_tokens - t0);
        const float *xt = x + (size_t)t0 * n_in;
        float *yt = y + (size_t)t0 * n_out;
        switch (nt)
        {
        case 1:
            k_f16_gemv<1><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 2:
            k_f16_gemv<2><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 3:
            k_f16_gemv<3><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 4:
            k_f16_gemv<4><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 5:
            k_f16_gemv<5><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 6:
            k_f16_gemv<6><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        case 7:
            k_f16_gemv<7><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        default:
            k_f16_gemv<8><<<grid, 256, 0, s>>>(w, xt, yt, n_in, n_out);
            break;
        }
    }
    check_cu("q4_f16_mm");
}

fn q4_ple_forward(const float *key, const float *val, const float *hidden,
                  const float *norm_key, const float *norm_query,
                  const float *norm_conv, const float *conv_w_f32,
                  float *conv_hist, float *out_hc, float *gated_scratch,
                  float *norm_scratch, int n, int hc, int kern, int dil,
                  int n_tokens, float eps, bool write_hist, void *stream)
    -> void
{
    auto s = (cudaStream_t)stream;
    const int hc_dim = hc * n;
    const int hist = (kern - 1) * dil;
    k_ple_gate_norm<<<dim3(hc, n_tokens), 256, 0, s>>>(
        key, val, hidden, norm_key, norm_query, norm_conv, gated_scratch,
        norm_scratch, n, hc, eps);
    k_ple_conv_add<<<dim3((hc_dim + 255) / 256, n_tokens), 256, 0, s>>>(
        hidden, gated_scratch, norm_scratch, conv_w_f32, conv_hist, out_hc,
        hc_dim, kern, dil, hist, n_tokens);
    if (write_hist)
        k_ple_hist_shift<<<(hc_dim + 255) / 256, 256, 0, s>>>(
            conv_hist, norm_scratch, hc_dim, hist, n_tokens);
    check_cu("q4_ple_forward");
}

fn q4_split_qkvz(const float *qkvz, float *qkv, float *z, int c_dim, int v_dim,
                 int n_tokens, void *stream) -> void
{
    const size_t total = (size_t)n_tokens * (c_dim + v_dim);
    k_split_qkvz<<<(unsigned)((total + 255) / 256), 256, 0,
                   (cudaStream_t)stream>>>(qkvz, qkv, z, c_dim, v_dim,
                                           n_tokens);
    check_cu("q4_split_qkvz");
}

fn q4_split_ba(const float *ba, float *alpha, float *beta, float *ab_out,
               int n_v, int n_tokens, void *stream) -> void
{
    const size_t total = (size_t)n_tokens * n_v;
    k_split_ba<<<(unsigned)((total + 255) / 256), 256, 0,
                 (cudaStream_t)stream>>>(ba, alpha, beta, ab_out, n_v,
                                         n_tokens);
    check_cu("q4_split_ba");
}

fn q4_split_qkvz_ba_save(const float *qkvz, const float *ba, float *qkv,
                         float *z, float *alpha, float *beta, float *qkv_save,
                         float *alpha_save, float *beta_save, int c_dim,
                         int v_dim, int n_v, int n_tokens,
                         void *stream) -> void
{
    const size_t total = (size_t)n_tokens * (c_dim + v_dim);
    k_split_qkvz_ba_save<<<(unsigned)((total + 255) / 256), 256, 0,
                           (cudaStream_t)stream>>>(
        qkvz, ba, qkv, z, alpha, beta, qkv_save, alpha_save, beta_save, c_dim,
        v_dim, n_v, n_tokens);
    check_cu("q4_split_qkvz_ba_save");
}

fn q4_gdn_norm_sigmoid(const float *o, const float *z, const float *gamma,
                       float *out, int n_v, int hs, int n_tokens, float eps,
                       void *stream, int z_stride) -> void
{
    k_gdn_norm_sigmoid<<<n_tokens * n_v, hs, 0, (cudaStream_t)stream>>>(
        o, z, gamma, out, n_v, hs, eps, z_stride);
    check_cu("q4_gdn_norm_sigmoid");
}

fn q4_gdn_norm_sigmoid_q8_1(const float *o, const float *z, const float *gamma,
                            void *xq_out, int n_v, int hs, int n_tokens,
                            float eps, void *stream) -> void
{
    k_gdn_norm_sigmoid_q8_1<<<n_tokens * n_v, hs, 0, (cudaStream_t)stream>>>(
        o, z, gamma, static_cast<q8_blk *>(xq_out), hs, eps);
    check_cu("q4_gdn_norm_sigmoid_q8_1");
}

fn q4_qsa_prep_pool(const float *idx_q_raw, const float *idx_k_raw,
                    const float *qn, const float *kn, float *q_out,
                    void *k_ring_f16, int ring_rows, void *k_pooled_f16,
                    const int32_t *pos, int n_tokens, int idx_h, int idx_dim,
                    int n_rot, int pool, float eps, float rope_base,
                    void *stream) -> void
{
    const bool k_only = (idx_q_raw == nullptr || q_out == nullptr);
    const unsigned ny = (unsigned)(k_only ? 2 : (idx_h + 2));
    const int part_base = k_only ? idx_h : 0;
    k_qsa_prep_pool<<<dim3(n_tokens, ny), idx_dim, 0, (cudaStream_t)stream>>>(
        idx_q_raw, idx_k_raw, qn, kn, q_out,
        static_cast<__half *>(k_ring_f16), ring_rows,
        static_cast<__half *>(k_pooled_f16), pos, idx_h, idx_dim, n_rot, pool,
        eps, rope_base, part_base);
    check_cu("q4_qsa_prep_pool");
}

fn q4_hc_mix_bf16(const void *w_down, const void *w_up, const float *xn,
                  float *lo, float *inj, float *mixed, int n, int hc, int lr,
                  int n_tokens, void *stream) -> void
{
    auto s = (cudaStream_t)stream;
    const auto *wd = static_cast<const u16 *>(w_down);
    const auto *wu = static_cast<const u16 *>(w_up);
    const int hc_dim = hc * n;
    const unsigned g_down = (unsigned)(inj ? (lr + hc) : lr);
    const unsigned g_up = (unsigned)((n + 7) / 8);
    auto run = [&]<int NT>()
    {
        k_hc_down_silu_bf16<NT><<<g_down, 256, 0, s>>>(wd, xn, lo, inj, hc_dim,
                                                       lr, hc);
        const size_t smem = (size_t)NT * lr * sizeof(float);
        k_hc_up_gate_mix_bf16<NT><<<g_up, 256, smem, s>>>(wu, lo, xn, mixed, n,
                                                          hc, lr);
    };
    switch (n_tokens)
    {
    case 1:
        run.template operator()<1>();
        break;
    case 2:
        run.template operator()<2>();
        break;
    case 3:
        run.template operator()<3>();
        break;
    case 4:
        run.template operator()<4>();
        break;
    case 5:
        run.template operator()<5>();
        break;
    case 6:
        run.template operator()<6>();
        break;
    case 7:
        run.template operator()<7>();
        break;
    default:
        run.template operator()<8>();
        break;
    }
    check_cu("q4_hc_mix_bf16");
}

fn q4_hc_mix_q8_0(const void *w_down, const void *w_up, const float *xn,
                  const void *xq_in, float *lo, float *inj, float *mixed, int n,
                  int hc, int lr, int n_tokens, void *stream,
                  const void *wd_qs_in, const void *wd_d_in,
                  const void *wu_qs_in, const void *wu_d_in) -> void
{
    auto s = (cudaStream_t)stream;
    const auto *wd = static_cast<const u8 *>(w_down);
    const auto *wu = static_cast<const u8 *>(w_up);
    const auto *xq = static_cast<const q8_blk *>(xq_in);
    const int nb = (hc * n) >> 5;
    const int total_rows = inj ? (lr + hc) : lr;
    const unsigned g_down_p = (unsigned)((total_rows + 3) / 4);
    const unsigned g_down_u = (unsigned)((total_rows + 7) / 8);
    const unsigned g_up = (unsigned)((n + 7) / 8);
    const unsigned g_up_p = (unsigned)((n + 3) / 4);
    const size_t smem = (size_t)n_tokens * (size_t)(lr >> 5) * sizeof(q8_blk);
    const int8_t *wd_qs = static_cast<const int8_t *>(wd_qs_in);
    const int8_t *wu_qs = static_cast<const int8_t *>(wu_qs_in);
    const void *wd_d = wd_d_in, *wu_d = wu_d_in;
    int pn_in = 0, pn_out = 0;
    const bool pd = (wd_qs && wd_d) ||
                    native_q8_0_packed_lookup(w_down, &wd_qs, &wd_d, &pn_in,
                                              &pn_out);
    const bool pu = (wu_qs && wu_d) ||
                    native_q8_0_packed_lookup(w_up, &wu_qs, &wu_d, &pn_in,
                                              &pn_out);
    auto run = [&]<int NT>()
    {
        if (pd)
            k_hc_down_silu_q8p<NT><<<g_down_p, 128, 0, s>>>(
                reinterpret_cast<const int *>(wd_qs),
                static_cast<const __half *>(wd_d), xq, lo, inj, nb, lr, hc,
                total_rows);
        else
            k_hc_down_silu_q8_0<NT><<<g_down_u, 256, 0, s>>>(
                wd, xq, lo, inj, nb, lr, hc, total_rows);
        if (pu)
            k_hc_up_gate_mix_q8p<NT><<<g_up_p, 128, smem, s>>>(
                reinterpret_cast<const int *>(wu_qs),
                static_cast<const __half *>(wu_d), lo, xn, mixed, n, hc, lr);
        else
            k_hc_up_gate_mix_q8_0<NT><<<g_up, 256, smem, s>>>(wu, lo, xn, mixed,
                                                              n, hc, lr);
    };
    switch (n_tokens)
    {
    case 1:
        run.template operator()<1>();
        break;
    case 2:
        run.template operator()<2>();
        break;
    case 3:
        run.template operator()<3>();
        break;
    case 4:
        run.template operator()<4>();
        break;
    case 5:
        run.template operator()<5>();
        break;
    case 6:
        run.template operator()<6>();
        break;
    case 7:
        run.template operator()<7>();
        break;
    default:
        run.template operator()<8>();
        break;
    }
    check_cu("q4_hc_mix_q8_0");
}

fn q4_qsa_ring_select(int32_t *sel_cells, int32_t *sel_counts,
                      const int32_t *pos, int n_tokens, int max_sel,
                      int ring_mask, int win_cap, void *stream) -> void
{
    if (n_tokens <= 0)
        return;
    k_qsa_ring_select<<<(unsigned)n_tokens, 256, 0, (cudaStream_t)stream>>>(
        sel_cells, sel_counts, pos, max_sel, ring_mask, win_cap);
    check_cu("q4_qsa_ring_select");
}

fn q4_qsa_select(const float *q_idx, const void *k_pooled_f16, float *scores,
                 int32_t *sel_cells, int32_t *sel_counts, const int32_t *pos,
                 int n_tokens, int max_pools, int idx_h, int idx_dim, int pool,
                 int top_k, void *stream, void *cublas, void *q_f16_scratch,
                 float *dots_scratch, size_t dots_elems) -> void
{
    auto s = (cudaStream_t)stream;
    static bool qsa_carved = false;
    if (!qsa_carved)
    {
        cudaFuncSetAttribute(k_qsa_score_prefill_mma,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        cudaFuncSetAttribute(k_qsa_select<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        cudaFuncSetAttribute(k_qsa_select<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        qsa_carved = true;
    }
    const int top_p = top_k / pool;
    if (max_pools > top_p && n_tokens >= 16 && idx_dim == 128 && idx_h == 4 &&
        device_major() >= 7)
    {
        if (q_f16_scratch)
            q4_f32_to_f16(q_idx, q_f16_scratch,
                          (size_t)n_tokens * idx_h * idx_dim, stream);
        const int t_span =
            (max_pools >= 2048 && n_tokens >= 512)
                ? 512
                : ((max_pools >= 2048 && n_tokens >= 256) ? 256 : 64);
        const dim3 grid((unsigned)((max_pools + 63) / 64),
                        (unsigned)((n_tokens + t_span - 1) / t_span));
        k_qsa_score_prefill_mma<<<grid, 128, 0, s>>>(
            q_idx, static_cast<const __half *>(q_f16_scratch),
            static_cast<const __half *>(k_pooled_f16), scores, pos, n_tokens,
            max_pools, pool, top_p, t_span);
    }
    else if (max_pools > top_p && n_tokens >= 16 && cublas && q_f16_scratch &&
             dots_scratch && dots_elems >= (size_t)max_pools * idx_h)
    {
        q4_f32_to_f16(q_idx, q_f16_scratch,
                      (size_t)n_tokens * idx_h * idx_dim, stream);
        const int nt_sub =
            std::min(n_tokens, (int)(dots_elems / ((size_t)max_pools * idx_h)));
        const float one = 1.0f, zero = 0.0f;
        const auto *qf = static_cast<const __half *>(q_f16_scratch);
        for (int t0 = 0; t0 < n_tokens; t0 += nt_sub)
        {
            const int nt = std::min(nt_sub, n_tokens - t0);
            check_blas(cublasGemmEx((cublasHandle_t)cublas, CUBLAS_OP_T,
                                    CUBLAS_OP_N, max_pools, nt * idx_h, idx_dim,
                                    &one, k_pooled_f16, CUDA_R_16F, idx_dim,
                                    qf + (size_t)t0 * idx_h * idx_dim,
                                    CUDA_R_16F, idx_dim, &zero, dots_scratch,
                                    CUDA_R_32F, max_pools, CUBLAS_COMPUTE_32F,
                                    device_major() >= 7
                                        ? CUBLAS_GEMM_DEFAULT_TENSOR_OP
                                        : CUBLAS_GEMM_DEFAULT),
                       "q4_qsa_score_gemm");
            const int n_blk = (max_pools + 255) / 256;
            k_qsa_relu_sum<<<dim3(n_blk, nt), 256, 0, s>>>(
                dots_scratch, scores + (size_t)t0 * max_pools, pos + t0,
                max_pools, idx_h, idx_dim, pool, top_p);
        }
    }
    else if (max_pools > top_p && n_tokens >= 1 && n_tokens <= 8 &&
             idx_dim == 128 && idx_h <= 8)
    {
        const unsigned grid = (unsigned)((max_pools + 127) / 128);
        const size_t smem = (size_t)n_tokens * idx_h * 144 * sizeof(float);
        const auto *kp = static_cast<const __half *>(k_pooled_f16);
        auto run = [&]<int NT>()
        {
            k_qsa_score_decode<NT><<<grid, 256, smem, s>>>(
                q_idx, kp, scores, pos, max_pools, idx_h, pool, top_p);
        };
        switch (n_tokens)
        {
        case 1:
            run.template operator()<1>();
            break;
        case 2:
            run.template operator()<2>();
            break;
        case 3:
            run.template operator()<3>();
            break;
        case 4:
            run.template operator()<4>();
            break;
        case 5:
            run.template operator()<5>();
            break;
        case 6:
            run.template operator()<6>();
            break;
        case 7:
            run.template operator()<7>();
            break;
        default:
            run.template operator()<8>();
            break;
        }
    }
    else if (max_pools > top_p)
    {
        const int n_blocks = (max_pools + 255) / 256;
        if (n_blocks > 0)
            k_qsa_score<<<dim3(n_blocks, n_tokens), 256, 0, s>>>(
                q_idx, static_cast<const __half *>(k_pooled_f16), scores, pos,
                max_pools, idx_h, idx_dim, pool, top_p);
    }
    const int max_sel = top_p * pool + pool - 1;
    if (n_tokens <= 8 && max_pools >= 4096 && max_sel >= 2049)
    {
        k_qsa_zero_ghist<<<(unsigned)n_tokens, 256, 0, s>>>(sel_cells, max_sel);
        k_qsa_hist_multi<<<dim3(14u, (unsigned)n_tokens), 256, 0, s>>>(
            scores, sel_cells, pos, max_pools, max_sel, pool, top_p);
        k_qsa_select<true><<<n_tokens, qsa_sel_threads, 0, s>>>(
            scores, sel_cells, sel_counts, pos, max_pools, pool, top_p);
    }
    else
        k_qsa_select<false><<<n_tokens, qsa_sel_threads, 0, s>>>(
            scores, sel_cells, sel_counts, pos, max_pools, pool, top_p);
    check_cu("q4_qsa_select");
}

fn q4_sparse_attn_scratch_bytes(int n_tokens, int n_head, int max_sel) -> size_t
{
    const int ch = n_tokens <= 8 ? q4_attn_chunk_dec : q4_attn_chunk;
    const int n_chunks = (max_sel + ch - 1) / ch;
    return (size_t)n_tokens * n_head * n_chunks * q4_attn_part * sizeof(float);
}

fn q4_qsa_sparse_attn(const float *q, const void *k_cache, const void *v_cache,
                      const int32_t *sel_cells, const int32_t *sel_counts,
                      const int32_t *pos, float *out, void *scratch,
                      int n_tokens, int max_sel, int n_head, int n_head_kv,
                      int head_dim, float scale, int kv_mode, void *stream,
                      const float *q_full, int32_t *union_cells,
                      int32_t *union_counts) -> void
{
    if (head_dim != q4_attn_hd || n_head % n_head_kv != 0)
        throw std::runtime_error("q4_qsa_sparse_attn: unsupported head layout");
    auto s = (cudaStream_t)stream;
    const bool dec_ch = n_tokens <= 8;
    const int ch = dec_ch ? q4_attn_chunk_dec : q4_attn_chunk;
    const int n_chunks = (max_sel + ch - 1) / ch;
    const int kv_dim = n_head_kv * head_dim;
    const size_t row_bytes =
        kv_mode == 2 ? (size_t)(kv_dim >> 1) + (size_t)(kv_dim >> 5) * sizeof(__half)
                     : (kv_mode == 1 ? (size_t)kv_dim + (size_t)(kv_dim / 32) * sizeof(__half)
                                     : (size_t)kv_dim * sizeof(__half));
    const auto *kc = static_cast<const u8 *>(k_cache);
    const auto *vc = static_cast<const u8 *>(v_cache);
    const int grp = n_head / n_head_kv;
    const char *tc_env = std::getenv("LITOR_Q4_QSA_TC");
    const bool use_tc = device_major() >= 8 && !(tc_env && *tc_env == '0');
    const char *u4_env = std::getenv("LITOR_Q4_QSA_UNION4");
    const bool allow_u4 = !(u4_env && *u4_env == '0');
    if (use_tc && allow_u4 && grp == 8 && union_cells && union_counts &&
        n_tokens >= 1)
    {
        static bool u4_carved = false;
        if (!u4_carved)
        {
            cudaFuncSetAttribute(k_sparse_attn_tc_union4_g8<0, 1>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 100);
            cudaFuncSetAttribute(k_sparse_attn_tc_union4_g8<1, 1>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 100);
            cudaFuncSetAttribute(k_sparse_attn_tc_union4_g8<2, 1>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 100);
            cudaFuncSetAttribute(k_sparse_attn_tc_union4_g8<0, 8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 100);
            cudaFuncSetAttribute(k_sparse_attn_tc_union4_g8<1, 8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 100);
            cudaFuncSetAttribute(k_sparse_attn_tc_union4_g8<2, 8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 100);
            u4_carved = true;
        }
        const int n_quads = (n_tokens + 3) / 4;
        k_qsa_build_union4<<<(unsigned)n_quads, 256, 0, s>>>(
            union_cells, union_counts, pos, union_counts, n_tokens, max_sel);
        if (n_tokens > 8)
        {
            const dim3 ugrid((unsigned)n_head_kv, (unsigned)n_quads);
            if (kv_mode == 0)
                k_sparse_attn_tc_union4_g8<0, 1><<<ugrid, 128, 0, s>>>(
                    q, kc, vc, union_cells, union_counts, out, n_tokens,
                    max_sel, n_head, n_head_kv, scale, row_bytes, q_full);
            else if (kv_mode == 1)
                k_sparse_attn_tc_union4_g8<1, 1><<<ugrid, 128, 0, s>>>(
                    q, kc, vc, union_cells, union_counts, out, n_tokens,
                    max_sel, n_head, n_head_kv, scale, row_bytes, q_full);
            else
                k_sparse_attn_tc_union4_g8<2, 1><<<ugrid, 128, 0, s>>>(
                    q, kc, vc, union_cells, union_counts, out, n_tokens,
                    max_sel, n_head, n_head_kv, scale, row_bytes, q_full);
        }
        else
        {
            auto *part = static_cast<float *>(scratch);
            const dim3 sgrid((unsigned)n_head_kv, (unsigned)n_quads, 8u);
            if (kv_mode == 0)
                k_sparse_attn_tc_union4_g8<0, 8><<<sgrid, 128, 0, s>>>(
                    q, kc, vc, union_cells, union_counts, part, n_tokens,
                    max_sel, n_head, n_head_kv, scale, row_bytes, nullptr);
            else if (kv_mode == 1)
                k_sparse_attn_tc_union4_g8<1, 8><<<sgrid, 128, 0, s>>>(
                    q, kc, vc, union_cells, union_counts, part, n_tokens,
                    max_sel, n_head, n_head_kv, scale, row_bytes, nullptr);
            else
                k_sparse_attn_tc_union4_g8<2, 8><<<sgrid, 128, 0, s>>>(
                    q, kc, vc, union_cells, union_counts, part, n_tokens,
                    max_sel, n_head, n_head_kv, scale, row_bytes, nullptr);
            k_sparse_attn_combine_splits<8>
                <<<dim3((unsigned)n_head, (unsigned)n_tokens), q4_attn_hd, 0,
                   s>>>(part, out, n_head, q_full);
        }
        check_cu("q4_qsa_sparse_attn_union4");
        return;
    }
    if (n_tokens > 8 && grp == 8)
    {
        const dim3 ogrid(n_head_kv, n_tokens);
        if (use_tc)
        {
            static bool tc_carved = false;
            if (!tc_carved)
            {
                cudaFuncSetAttribute(
                    k_sparse_attn_tc_g8<0>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(
                    k_sparse_attn_tc_g8<1>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(
                    k_sparse_attn_tc_g8<2>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                tc_carved = true;
            }
            if (kv_mode == 0)
                k_sparse_attn_tc_g8<0><<<ogrid, 128, 0, s>>>(
                    q, kc, vc, sel_cells, sel_counts, pos, out, max_sel, n_head,
                    n_head_kv, scale, row_bytes, q_full);
            else if (kv_mode == 1)
                k_sparse_attn_tc_g8<1><<<ogrid, 128, 0, s>>>(
                    q, kc, vc, sel_cells, sel_counts, pos, out, max_sel, n_head,
                    n_head_kv, scale, row_bytes, q_full);
            else
                k_sparse_attn_tc_g8<2><<<ogrid, 128, 0, s>>>(
                    q, kc, vc, sel_cells, sel_counts, pos, out, max_sel, n_head,
                    n_head_kv, scale, row_bytes, q_full);
        }
        else if (kv_mode == 0)
            k_sparse_attn_online_g8<0><<<ogrid, 256, 0, s>>>(
                q, kc, vc, sel_cells, sel_counts, pos, out, max_sel, n_head,
                n_head_kv, scale, row_bytes, q_full);
        else if (kv_mode == 1)
            k_sparse_attn_online_g8<1><<<ogrid, 256, 0, s>>>(
                q, kc, vc, sel_cells, sel_counts, pos, out, max_sel, n_head,
                n_head_kv, scale, row_bytes, q_full);
        else
            k_sparse_attn_online_g8<2><<<ogrid, 256, 0, s>>>(
                q, kc, vc, sel_cells, sel_counts, pos, out, max_sel, n_head,
                n_head_kv, scale, row_bytes, q_full);
        check_cu("q4_qsa_sparse_attn_online");
        return;
    }
    auto *part = static_cast<float *>(scratch);
    const dim3 grid(n_tokens, n_head_kv, n_chunks);
    auto dispatch = [&]<int CH>()
    {
        auto launch = [&](auto k)
        {
            k<<<grid, q4_attn_hd, 0, s>>>(q, kc, vc, sel_cells, sel_counts, pos,
                                          part, max_sel, n_head, n_head_kv,
                                          n_chunks, scale, row_bytes);
        };
        const int key = (kv_mode << 4) | grp;
        switch (key)
        {
        case 0x01:
            launch(k_sparse_attn_partial<0, 1, CH>);
            break;
        case 0x02:
            launch(k_sparse_attn_partial<0, 2, CH>);
            break;
        case 0x04:
            launch(k_sparse_attn_partial<0, 4, CH>);
            break;
        case 0x08:
            launch(k_sparse_attn_partial<0, 8, CH>);
            break;
        case 0x11:
            launch(k_sparse_attn_partial<1, 1, CH>);
            break;
        case 0x12:
            launch(k_sparse_attn_partial<1, 2, CH>);
            break;
        case 0x14:
            launch(k_sparse_attn_partial<1, 4, CH>);
            break;
        case 0x18:
            launch(k_sparse_attn_partial<1, 8, CH>);
            break;
        case 0x21:
            launch(k_sparse_attn_partial<2, 1, CH>);
            break;
        case 0x22:
            launch(k_sparse_attn_partial<2, 2, CH>);
            break;
        case 0x24:
            launch(k_sparse_attn_partial<2, 4, CH>);
            break;
        case 0x28:
            launch(k_sparse_attn_partial<2, 8, CH>);
            break;
        default:
            throw std::runtime_error("q4_qsa_sparse_attn: group must be 1,2,4,8");
        }
    };
    if (dec_ch)
        dispatch.template operator()<q4_attn_chunk_dec>();
    else
        dispatch.template operator()<q4_attn_chunk>();
    k_sparse_attn_combine<<<dim3(n_head, n_tokens), q4_attn_hd, 0, s>>>(
        part, sel_counts, pos, out, n_head, n_chunks, ch, q_full);
    check_cu("q4_qsa_sparse_attn");
}

__global__ fn k_interleave_ab(const float *__restrict__ alpha,
                              const float *__restrict__ beta,
                              float *__restrict__ ab_out, int n_v,
                              int n_tokens) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tokens * (size_t)(2 * n_v);
    if (idx >= total)
        return;
    const int t = (int)(idx / (size_t)(2 * n_v));
    const int c = (int)(idx % (size_t)(2 * n_v));
    ab_out[idx] =
        c < n_v ? alpha[(size_t)t * n_v + c] : beta[(size_t)t * n_v + (c - n_v)];
}

__device__ __forceinline__ fn q4_fp8_e4m3_to_f32(u8 v) -> float
{
    const int sign = (v >> 7) & 1;
    const int exp = (v >> 3) & 15;
    const int man = v & 7;
    float r = 0.0f;
    if (exp == 0)
        r = ldexpf((float)man, -9);
    else if (exp == 15 && man == 7)
        r = 0.0f;
    else
        r = ldexpf((float)(8 + man), exp - 10);
    return sign ? -r : r;
}

__global__ fn k_ple_gather(u32 type, const u8 *__restrict__ table,
                           u32 row_bytes, u64 n_rows,
                           const u32 *__restrict__ rows, int total_rows,
                           int dim, float scale, float *__restrict__ out) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)total_rows * (size_t)dim;
    if (idx >= total)
        return;
    const int ri = (int)(idx / (size_t)dim);
    const int d = (int)(idx % (size_t)dim);
    const u32 r = rows ? rows[ri] : (u32)ri;
    if ((u64)r >= n_rows)
    {
        out[idx] = 0.0f;
        return;
    }
    const u8 *src = table + (u64)r * (u64)row_bytes;
    float v = 0.0f;
    if (type == 20)
    {
        cx i8 k_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                             1,    13,   25,  38,  53,  69,  89,  113};
        const u8 *blk = src + (size_t)(d >> 5) * 18;
        const float ds = __half2float(*reinterpret_cast<const __half *>(blk));
        const int ib = d & 31;
        const u8 qb = blk[2 + (ib & 15)];
        const int nib = ib < 16 ? (qb & 0x0f) : (qb >> 4);
        v = ds * (float)k_iq4nl[nib] * scale;
    }
    else if (type == 8)
    {
        const u8 *blk = src + (size_t)(d >> 5) * 34;
        const float ds = __half2float(*reinterpret_cast<const __half *>(blk));
        v = ds * (float)reinterpret_cast<const i8 *>(blk + 2)[d & 31] * scale;
    }
    else if (type == 7)
    {
        const u8 *blk = src + (size_t)(d >> 5) * 24;
        const float ds = __half2float(*reinterpret_cast<const __half *>(blk));
        const float ms =
            __half2float(*reinterpret_cast<const __half *>(blk + 2));
        u32 qh = 0;
        memcpy(&qh, blk + 4, 4);
        const int ib = d & 31;
        const u8 qb = blk[8 + (ib & 15)];
        const int x = (ib < 16 ? (qb & 0x0f) : (qb >> 4)) |
                      ((int)((qh >> ib) & 1u) << 4);
        v = ((float)x * ds + ms) * scale;
    }
    else if (type == 1)
        v = __half2float(reinterpret_cast<const __half *>(src)[d]) * scale;
    else if (type == 30)
    {
        const u32 bits = (u32)reinterpret_cast<const u16 *>(src)[d] << 16;
        v = __uint_as_float(bits) * scale;
    }
    else if (type == 0)
        v = reinterpret_cast<const float *>(src)[d] * scale;
    else if (type == 24)
        v = (float)reinterpret_cast<const i8 *>(src)[d] * scale;
    else if (type == 43)
        v = q4_fp8_e4m3_to_f32(src[d]) * scale;
    out[idx] = v;
}

fn q4_moe_route(const float *logits, int32_t *ids, float *weights, int n_expert,
                int n_used, int n_tokens, float prune_min, bool renorm_l2,
                void *stream, int k_train, int alpha_mode,
                float global_alpha, const int32_t *vram_slot_of) -> void
{
    if (n_expert > 512 || n_used > 16)
        throw std::runtime_error("q4_moe_route: expert count out of bounds");
    k_moe_route<<<n_tokens, 256, 0, (cudaStream_t)stream>>>(
        logits, ids, weights, n_expert, n_used, prune_min, renorm_l2 ? 1 : 0,
        k_train, alpha_mode, global_alpha, vram_slot_of);
    check_cu("q4_moe_route");
}

fn q4_interleave_ab(const float *alpha, const float *beta, float *ab_out,
                    int n_v, int n_tokens, void *stream) -> void
{
    const size_t total = (size_t)n_tokens * (size_t)(2 * n_v);
    if (total == 0)
        return;
    k_interleave_ab<<<(unsigned)((total + 255) / 256), 256, 0,
                      (cudaStream_t)stream>>>(alpha, beta, ab_out, n_v,
                                              n_tokens);
    check_cu("q4_interleave_ab");
}

fn q4_ple_gather(uint32_t type, const void *table, uint32_t row_bytes,
                 uint64_t n_rows, const uint32_t *rows, int total_rows, int dim,
                 float scale, float *out, void *stream) -> void
{
    const size_t total = (size_t)total_rows * (size_t)dim;
    if (total == 0)
        return;
    k_ple_gather<<<(unsigned)((total + 255) / 256), 256, 0,
                   (cudaStream_t)stream>>>(
        type, static_cast<const u8 *>(table), row_bytes, n_rows, rows,
        total_rows, dim, scale, out);
    check_cu("q4_ple_gather");
}

fn q4_moe_combine_shared(const float *parts, const float *weights,
                         const float *sh_out, const float *sh_gate_logit,
                         float *out, int n_embd, int n_used, int n_tokens,
                         void *stream) -> void
{
    const size_t total = (size_t)n_tokens * n_embd;
    k_moe_combine_shared<<<(unsigned)((total + 255) / 256), 256, 0,
                           (cudaStream_t)stream>>>(
        parts, weights, sh_out, sh_gate_logit, out, n_embd, n_used, n_tokens);
    check_cu("q4_moe_combine_shared");
}

fn q4_mtp_eh_prep(const float *tok_embd, const float *h_hc, const float *enorm,
                  const float *hnorm, float *eh_in, int n_embd, int hc,
                  int n_tokens, float eps, void *stream) -> void
{
    k_mtp_eh_prep<<<dim3(hc, n_tokens), 256, 0, (cudaStream_t)stream>>>(
        tok_embd, h_hc, enorm, hnorm, eh_in, n_embd, hc, eps);
    check_cu("q4_mtp_eh_prep");
}

fn q4_has_bf16_tc() -> bool
{
    return device_major() >= 8;
}

fn q4_use_q8_0_imma() -> bool
{
    static bool use = []
    {
        if (const char *e = std::getenv("LITOR_Q4_IMMA"))
            return *e != '0';
        const int maj = device_major();
        const int min = device_minor();
        if (maj < 8)
            return false;
        if ((maj == 8 && min == 0) || (maj == 9 && min == 0))
            return false;
        return true;
    }();
    return use;
}

fn q4_gemm_q8_0(const void *w_raw, const void *w_qs, const void *w_d,
                const void *x_q8_1, float *y_f32, int n_in, int n_out,
                int n_tokens, void *stream) -> void
{
    if (n_tokens <= 0 || n_out <= 0 || n_in <= 0)
        return;
    static bool carved = false;
    if (!carved)
    {
        cudaFuncSetAttribute(k_q4_gemm_q8_0_imma,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        carved = true;
    }
    const dim3 grid((unsigned)((n_out + 63) / 64),
                    (unsigned)((n_tokens + 63) / 64));
    k_q4_gemm_q8_0_imma<<<grid, 256, 0, (cudaStream_t)stream>>>(
        static_cast<const u8 *>(w_raw), static_cast<const i8 *>(w_qs),
        static_cast<const __half *>(w_d), static_cast<const q8_blk *>(x_q8_1),
        y_f32, n_in, n_out, n_tokens);
    check_cu("q4_gemm_q8_0");
}

fn q4_gemm_f16(void *cublas, const void *w_f16, const void *x_f16, float *y_f32,
               int n_in, int n_out, int n_tokens) -> void
{
    const float one = 1.0f, zero = 0.0f;
    check_blas(cublasGemmEx((cublasHandle_t)cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_out, n_tokens, n_in, &one, w_f16, CUDA_R_16F,
                            n_in, x_f16, CUDA_R_16F, n_in, &zero, y_f32,
                            CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F,
                            device_major() >= 7 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP
                                                : CUBLAS_GEMM_DEFAULT),
               "q4_gemm_f16");
}

fn q4_gemm_bf16(void *cublas, const void *w_bf16, const void *x_bf16,
                float *y_f32, int n_in, int n_out, int n_tokens) -> void
{
    const float one = 1.0f, zero = 0.0f;
    check_blas(cublasGemmEx((cublasHandle_t)cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_out, n_tokens, n_in, &one, w_bf16, CUDA_R_16BF,
                            n_in, x_bf16, CUDA_R_16BF, n_in, &zero, y_f32,
                            CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT),
               "q4_gemm_bf16");
}

fn q4_f32_to_f16(const float *src, void *dst_f16, size_t n, void *stream)
    -> void
{
    if (n == 0)
        return;
    k_f32_to_f16<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        src, static_cast<__half *>(dst_f16), n);
    check_cu("q4_f32_to_f16");
}

fn q4_f32_to_bf16(const float *src, void *dst_bf16, size_t n, void *stream)
    -> void
{
    if (n == 0)
        return;
    k_f32_to_bf16<<<(unsigned)((n + 255) / 256), 256, 0,
                    (cudaStream_t)stream>>>(src, static_cast<u16 *>(dst_bf16),
                                            n);
    check_cu("q4_f32_to_bf16");
}

__global__ fn k_scatter_rows(const float *__restrict__ src,
                             const i32 *__restrict__ dst_idx,
                             float *__restrict__ dst, int n_rows, int width)
    -> void
{
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= n_rows || c >= width)
        return;
    const int di = dst_idx[r];
    dst[(size_t)di * width + c] = src[(size_t)r * width + c];
}

fn q4_bf16_to_f16(const void *src_bf16, void *dst_f16, size_t n, void *stream)
    -> void
{
    if (n == 0)
        return;
    k_bf16_to_f16<<<(unsigned)((n + 255) / 256), 256, 0,
                    (cudaStream_t)stream>>>(
        static_cast<const u16 *>(src_bf16), static_cast<__half *>(dst_f16), n);
    check_cu("q4_bf16_to_f16");
}

fn q4_scatter_rows(const float *src, const int32_t *dst_idx, float *dst,
                   int n_rows, int width, void *stream) -> void
{
    if (n_rows <= 0 || width <= 0)
        return;
    k_scatter_rows<<<dim3((unsigned)((width + 255) / 256), (unsigned)n_rows),
                     256, 0, (cudaStream_t)stream>>>(src, dst_idx, dst, n_rows,
                                                     width);
    check_cu("q4_scatter_rows");
}

namespace
{

__global__ fn __launch_bounds__(256)
k_q4_pack_vram_hits(const i32 *__restrict__ ids,
                    const float *__restrict__ weights,
                    const i32 *__restrict__ slot_of, u64 arena_base,
                    u64 exp_bytes, int n_pairs, int n_used, int n_expert,
                    unsigned long long *__restrict__ grp_ptr,
                    i32 *__restrict__ grp_start, i32 *__restrict__ n_groups,
                    i32 *__restrict__ ent_dst, i32 *__restrict__ ent_tok)
    -> void
{
    __shared__ i32 s_cnt[512];
    __shared__ i32 s_slot[512];
    __shared__ i32 s_cur[512];
    __shared__ i32 s_wcnt[8];
    __shared__ i32 s_wgrp[8];
    __shared__ i32 s_run_ent, s_run_grp;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    for (int e = tid; e < 512; e += 256)
    {
        s_cnt[e] = 0;
        s_slot[e] = e < n_expert ? slot_of[e] : -1;
    }
    if (tid == 0)
    {
        s_run_ent = 0;
        s_run_grp = 0;
    }
    __syncthreads();

    for (int p = tid; p < n_pairs; p += 256)
    {
        if (weights[p] != 0.0f)
        {
            const int e = ids[p];
            if ((u32)e < (u32)n_expert && s_slot[e] >= 0)
                atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    for (int base = 0; base < n_expert; base += 256)
    {
        const int run_ent = s_run_ent;
        const int run_grp = s_run_grp;
        const int e = base + tid;
        const int c = e < n_expert ? s_cnt[e] : 0;
        const int g = c > 0 ? 1 : 0;
        int pc = c, pg = g;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const int nc = __shfl_up_sync(0xffffffffu, pc, o);
            const int ng = __shfl_up_sync(0xffffffffu, pg, o);
            if (lane >= o)
            {
                pc += nc;
                pg += ng;
            }
        }
        if (lane == 31)
        {
            s_wcnt[warp] = pc;
            s_wgrp[warp] = pg;
        }
        __syncthreads();
        if (warp == 0)
        {
            int wc = lane < 8 ? s_wcnt[lane] : 0;
            int wg = lane < 8 ? s_wgrp[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1)
            {
                const int nc = __shfl_up_sync(0xffffffffu, wc, o);
                const int ng = __shfl_up_sync(0xffffffffu, wg, o);
                if (lane >= o)
                {
                    wc += nc;
                    wg += ng;
                }
            }
            if (lane < 8)
            {
                s_wcnt[lane] = wc;
                s_wgrp[lane] = wg;
            }
        }
        __syncthreads();
        const int ent_off = run_ent + (warp > 0 ? s_wcnt[warp - 1] : 0) + pc - c;
        const int grp_idx = run_grp + (warp > 0 ? s_wgrp[warp - 1] : 0) + pg - g;
        if (e < n_expert)
        {
            s_cur[e] = ent_off;
            if (c > 0)
            {
                grp_ptr[grp_idx] = (unsigned long long)(
                    arena_base + (u64)(u32)s_slot[e] * exp_bytes);
                grp_start[grp_idx] = ent_off;
            }
        }
        if (tid == 0)
        {
            s_run_ent = run_ent + s_wcnt[7];
            s_run_grp = run_grp + s_wgrp[7];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        grp_start[s_run_grp] = s_run_ent;
        *n_groups = s_run_grp;
    }
    if (s_run_ent == 0)
        return;

    if (n_pairs <= 64)
    {
        if (tid == 0)
        {
            for (int p = 0; p < n_pairs; ++p)
            {
                if (weights[p] == 0.0f)
                    continue;
                const int e = ids[p];
                if ((u32)e < (u32)n_expert && s_slot[e] >= 0)
                {
                    const int pos = s_cur[e]++;
                    ent_dst[pos] = p;
                    ent_tok[pos] = p / n_used;
                }
            }
        }
        return;
    }

    for (int p = tid; p < n_pairs; p += 256)
    {
        if (weights[p] != 0.0f)
        {
            const int e = ids[p];
            if ((u32)e < (u32)n_expert && s_slot[e] >= 0)
            {
                const int pos = atomicAdd(&s_cur[e], 1);
                ent_dst[pos] = p;
                ent_tok[pos] = p / n_used;
            }
        }
    }
}

__global__ fn __launch_bounds__(32)
k_q4_pack_vram_hits_1(const i32 *__restrict__ ids,
                      const float *__restrict__ weights,
                      const i32 *__restrict__ slot_of, u64 arena_base,
                      u64 exp_bytes, int n_used, int n_expert,
                      unsigned long long *__restrict__ grp_ptr,
                      i32 *__restrict__ grp_start, i32 *__restrict__ n_groups,
                      i32 *__restrict__ ent_dst,
                      i32 *__restrict__ ent_tok) -> void
{
    const int tid = threadIdx.x;
    const bool active = tid < n_used && weights[tid] != 0.0f;
    const int e = active ? ids[tid] : -1;
    const int sl = ((u32)e < (u32)n_expert) ? slot_of[e] : -1;
    const bool hit = active && sl >= 0;
    const u32 mask = __ballot_sync(0xffffffffu, hit);
    const int dst = __popc(mask & ((1u << tid) - 1u));
    if (hit)
    {
        grp_ptr[dst] =
            (unsigned long long)(arena_base + (u64)(u32)sl * exp_bytes);
        grp_start[dst] = dst;
        ent_dst[dst] = tid;
        ent_tok[dst] = 0;
    }
    if (tid == 0)
    {
        const int tot = __popc(mask);
        grp_start[tot] = tot;
        *n_groups = tot;
    }
}

__global__ fn __launch_bounds__(256)
k_q4_set_exp_ptrs(unsigned long long *__restrict__ d_exp_ptr,
                  const i32 *__restrict__ slot_of,
                  const unsigned long long *__restrict__ d_ram_ptr,
                  u64 arena_base, u64 exp_bytes, int n_expert) -> void
{
    for (int e = threadIdx.x; e < n_expert; e += 256)
    {
        const int sl = slot_of[e];
        d_exp_ptr[e] = sl >= 0
                           ? (unsigned long long)(arena_base +
                                                  (u64)(u32)sl * exp_bytes)
                           : d_ram_ptr[e];
    }
}

__global__ fn __launch_bounds__(32)
k_q4_pack_uva_1(const i32 *__restrict__ ids,
                const float *__restrict__ weights,
                const i32 *__restrict__ slot_of,
                const unsigned long long *__restrict__ exp_ptr, int n_used,
                int n_expert, unsigned long long *__restrict__ grp_ptr,
                i32 *__restrict__ grp_start, i32 *__restrict__ n_groups,
                i32 *__restrict__ ent_dst, i32 *__restrict__ ent_tok) -> void
{
    const int tid = threadIdx.x;
    const bool active = tid < n_used && weights[tid] != 0.0f;
    const int e = active ? ids[tid] : -1;
    const unsigned long long ptr =
        ((u32)e < (u32)n_expert) ? exp_ptr[e] : 0ull;
    const bool keep = active && ptr != 0ull;
    const bool cold = keep && slot_of[e] < 0;
    const bool hot = keep && !cold;
    const u32 cmask = __ballot_sync(0xffffffffu, cold);
    const u32 hmask = __ballot_sync(0xffffffffu, hot);
    const int n_cold = __popc(cmask);
    const u32 lt = (1u << tid) - 1u;
    if (cold)
    {
        const int dst = __popc(cmask & lt);
        grp_ptr[dst] = ptr;
        grp_start[dst] = dst;
        ent_dst[dst] = tid;
        ent_tok[dst] = 0;
    }
    else if (hot)
    {
        const int dst = n_cold + __popc(hmask & lt);
        grp_ptr[dst] = ptr;
        grp_start[dst] = dst;
        ent_dst[dst] = tid;
        ent_tok[dst] = 0;
    }
    if (tid == 0)
    {
        const int tot = n_cold + __popc(hmask);
        grp_start[tot] = tot;
        *n_groups = tot;
    }
}

__global__ fn __launch_bounds__(256)
k_q4_pack_uva_dec(const i32 *__restrict__ ids, float *__restrict__ weights,
                  const i32 *__restrict__ slot_of,
                  const unsigned long long *__restrict__ exp_ptr, int n_tokens,
                  int n_used, int n_expert, float cold_min, int cold_cap,
                  float cold_mass, int cold_protect,
                  unsigned long long *__restrict__ grp_ptr,
                  i32 *__restrict__ grp_start, i32 *__restrict__ n_groups,
                  i32 *__restrict__ ent_dst, i32 *__restrict__ ent_tok)
    -> void
{
    __shared__ i32 s_cnt[512];
    __shared__ i32 s_slot[512];
    __shared__ i32 s_cur[512];
    __shared__ i32 s_wcnt[8];
    __shared__ i32 s_wgrp[8];
    __shared__ i32 s_run_ent, s_run_grp;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    for (int e = tid; e < 512; e += 256)
    {
        s_cnt[e] = 0;
        s_slot[e] = e < n_expert ? slot_of[e] : -1;
    }
    if (tid == 0)
    {
        s_run_ent = 0;
        s_run_grp = 0;
    }
    __syncthreads();

    if (cold_mass > 0.0f && (cold_min > 0.0f || cold_cap > 0))
    {
        for (int t = tid; t < n_tokens; t += 256)
        {
            const i32 *ti = ids + (size_t)t * n_used;
            float *tw = weights + (size_t)t * n_used;
            float orig_sum = 0.0f, orig_sq = 0.0f;
            for (int r = 0; r < n_used; ++r)
            {
                const float w = tw[r];
                if (w > 0.0f)
                {
                    orig_sum += w;
                    orig_sq += w * w;
                }
            }
            const float thresh = cold_min * orig_sum;
            const float max_single = 0.22f * orig_sum;
            const float max_drop = cold_mass * orig_sum;
            float kept_sq = 0.0f, dropped_sum = 0.0f;
            int cold_kept = 0;
            bool dropped_any = false;
            for (int r = 0; r < n_used; ++r)
            {
                const float w = tw[r];
                if (w <= 0.0f)
                    continue;
                const int e = ti[r];
                const bool hot = (u32)e < (u32)n_expert && s_slot[e] >= 0;
                if (hot)
                {
                    kept_sq += w * w;
                    continue;
                }
                if (r < cold_protect)
                {
                    kept_sq += w * w;
                    ++cold_kept;
                    continue;
                }
                const bool small = w < max_single;
                const bool mass_ok = dropped_sum + w <= max_drop;
                const bool over_cap = cold_cap > 0 && cold_kept >= cold_cap;
                const bool weak = cold_min > 0.0f && w < thresh;
                if (small && mass_ok && (over_cap || weak))
                {
                    tw[r] = 0.0f;
                    dropped_sum += w;
                    dropped_any = true;
                }
                else
                {
                    kept_sq += w * w;
                    ++cold_kept;
                }
            }
            if (dropped_any && kept_sq > 0.0f && kept_sq < orig_sq)
            {
                const float gain = sqrtf(orig_sq / kept_sq);
                for (int r = 0; r < n_used; ++r)
                    if (tw[r] > 0.0f)
                        tw[r] *= gain;
            }
        }
        __syncthreads();
    }

    const int n_pairs = n_tokens * n_used;
    for (int p = tid; p < n_pairs; p += 256)
    {
        if (weights[p] != 0.0f)
        {
            const int e = ids[p];
            if ((u32)e < (u32)n_expert && exp_ptr[e] != 0ull)
                atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass)
    {
        for (int base = 0; base < n_expert; base += 256)
        {
            const int run_ent = s_run_ent;
            const int run_grp = s_run_grp;
            const int e = base + tid;
            const bool match =
                e < n_expert &&
                (pass == 0 ? (s_slot[e] < 0) : (s_slot[e] >= 0));
            const int c = match ? s_cnt[e] : 0;
            const int g = c > 0 ? 1 : 0;
            int pc = c, pg = g;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                const int nc = __shfl_up_sync(0xffffffffu, pc, o);
                const int ng = __shfl_up_sync(0xffffffffu, pg, o);
                if (lane >= o)
                {
                    pc += nc;
                    pg += ng;
                }
            }
            if (lane == 31)
            {
                s_wcnt[warp] = pc;
                s_wgrp[warp] = pg;
            }
            __syncthreads();
            if (warp == 0)
            {
                int wc = lane < 8 ? s_wcnt[lane] : 0;
                int wg = lane < 8 ? s_wgrp[lane] : 0;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1)
                {
                    const int nc = __shfl_up_sync(0xffffffffu, wc, o);
                    const int ng = __shfl_up_sync(0xffffffffu, wg, o);
                    if (lane >= o)
                    {
                        wc += nc;
                        wg += ng;
                    }
                }
                if (lane < 8)
                {
                    s_wcnt[lane] = wc;
                    s_wgrp[lane] = wg;
                }
            }
            __syncthreads();
            const int ent_off =
                run_ent + (warp > 0 ? s_wcnt[warp - 1] : 0) + pc - c;
            const int grp_idx =
                run_grp + (warp > 0 ? s_wgrp[warp - 1] : 0) + pg - g;
            if (match && c > 0)
            {
                s_cur[e] = ent_off;
                grp_ptr[grp_idx] = exp_ptr[e];
                grp_start[grp_idx] = ent_off;
            }
            if (tid == 0)
            {
                s_run_ent = run_ent + s_wcnt[7];
                s_run_grp = run_grp + s_wgrp[7];
            }
            __syncthreads();
        }
    }

    if (tid == 0)
    {
        grp_start[s_run_grp] = s_run_ent;
        *n_groups = s_run_grp;
    }
    if (s_run_ent == 0)
        return;

    if (n_pairs <= 64)
    {
        if (tid == 0)
        {
            for (int p = 0; p < n_pairs; ++p)
            {
                if (weights[p] == 0.0f)
                    continue;
                const int e = ids[p];
                if ((u32)e < (u32)n_expert && exp_ptr[e] != 0ull)
                {
                    const int pos = s_cur[e]++;
                    ent_dst[pos] = p;
                    ent_tok[pos] = p / n_used;
                }
            }
        }
        return;
    }

    for (int p = tid; p < n_pairs; p += 256)
    {
        if (weights[p] != 0.0f)
        {
            const int e = ids[p];
            if ((u32)e < (u32)n_expert && exp_ptr[e] != 0ull)
            {
                const int pos = atomicAdd(&s_cur[e], 1);
                ent_dst[pos] = p;
                ent_tok[pos] = p / n_used;
            }
        }
    }
}

__global__ fn k_q4_update_vram_slot(i32 *__restrict__ slot_of, int old_e,
                                    int new_e, int slot) -> void
{
    if (old_e >= 0)
        slot_of[old_e] = -1;
    if (new_e >= 0)
        slot_of[new_e] = slot;
}

struct q4_slot_upd_batch
{
    int16_t old_e[32];
    int16_t new_e[32];
    int16_t slot[32];
};

__global__ fn k_q4_update_vram_slots(i32 *__restrict__ slot_of,
                                     q4_slot_upd_batch b, int count) -> void
{
    const int i = threadIdx.x;
    if (i < count && b.old_e[i] >= 0)
        slot_of[b.old_e[i]] = -1;
    __syncwarp();
    if (i < count && b.new_e[i] >= 0)
        slot_of[b.new_e[i]] = (i32)b.slot[i];
}

__global__ fn k_q4_accept_spec(const i32 *__restrict__ target_tok,
                               const i32 *__restrict__ win, int k_draft,
                               i32 eos_id, i32 pad_id, int max_rem,
                               i32 *__restrict__ d_n_keep) -> void
{
    int n_acc = 0;
    while (n_acc < k_draft && target_tok[n_acc] == win[1 + n_acc])
    {
        const i32 tk = target_tok[n_acc];
        if (tk == eos_id || tk == pad_id || 1 + n_acc >= max_rem)
            break;
        ++n_acc;
    }
    *d_n_keep = 1 + n_acc;
}

__device__ __forceinline__ fn q4_conv_tap(const float *hist, const float *x,
                                          int j, int c, int channels) -> float
{
    return j < 3 ? hist[c * 3 + j] : x[(size_t)(j - 3) * channels + c];
}

__device__ __forceinline__ fn q4_conv_silu(const float *hist, const float *x,
                                           const float *cw, int t, int c,
                                           int channels) -> float
{
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap)
        sum += q4_conv_tap(hist, x, t + tap, c, channels) * cw[c * 4 + tap];
    sum = __fadd_rn(sum, 0.0f);
    return sum / (1.0f + expf(-sum));
}

__global__ fn __launch_bounds__(128, 4)
k_q4_commit_gdn_state_all(float *const *__restrict__ states,
                          float *const *__restrict__ convs,
                          const float *const *__restrict__ qkv_saves,
                          const float *const *__restrict__ alpha_saves,
                          const float *const *__restrict__ beta_saves,
                          const float *const *__restrict__ conv_ws,
                          const float *const *__restrict__ dt_biases,
                          const float *const *__restrict__ ssm_as,
                          const i32 *__restrict__ d_n_keep, int c_dim, int h_k,
                          int h_v, float eps) -> void
{
    const int h = blockIdx.x, jb = blockIdx.y, g_idx = blockIdx.z;
    const int tid = threadIdx.x, kh = h % h_k;
    const int warp = tid >> 5, lane = tid & 31, j = jb * 32 + lane,
              i0 = warp * 32;
    const int n = d_n_keep[0];
    if (n <= 0)
        return;

    float *state = states[g_idx];
    const float *hist = convs[g_idx];
    const float *qkv_s = qkv_saves[g_idx];
    const float *alpha_s = alpha_saves[g_idx];
    const float *beta_s = beta_saves[g_idx];
    const float *cw = conv_ws[g_idx];
    const float *dt = dt_biases[g_idx];
    const float *ssm_a = ssm_as[g_idx];

    const float inv_sqrt = rsqrtf(128.0f);
    __shared__ float ks[128], red[4][32];
    float s[32];
    const size_t stride_i = (size_t)h_v * 128;
    float *st_base = state + ((size_t)i0 * h_v + h) * 128 + j;
#pragma unroll
    for (int k = 0; k < 32; ++k)
        s[k] = st_base[(size_t)k * stride_i];

    const int k_ch = (h_k + kh) * 128 + tid;
    const int v_ch = (2 * h_k + h) * 128 + j;
    const float dt_h = dt[h];
    const float a_h = ssm_a[h];

    for (int t = 0; t < n; ++t)
    {
        const float k_v = q4_conv_silu(hist, qkv_s, cw, t, k_ch, c_dim);
        const float kn = rsqrtf(bsum(k_v * k_v) / 128.0f + eps / 128.0f);
        ks[tid] = __fmaf_rn(__fmul_rn(kn, k_v), inv_sqrt, 0.0f);
        __syncthreads();

        const float b = 1.0f / (1.0f + expf(-beta_s[t * h_v + h]));
        const float a = __fadd_rn(alpha_s[t * h_v + h], dt_h);
        const float g = expf((a > 20.0f ? a : log1pf(expf(a))) * a_h);

        float kv_p = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k)
            kv_p = fmaf(s[k], ks[i0 + k], kv_p);
        red[warp][lane] = kv_p;
        __syncthreads();

        const float kv =
            (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        const float v_v = q4_conv_silu(hist, qkv_s, cw, t, v_ch, c_dim);
        const float delta = (v_v - g * kv) * b;
#pragma unroll
        for (int k = 0; k < 32; ++k)
            s[k] = fmaf(ks[i0 + k], delta, g * s[k]);
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 32; ++k)
        st_base[(size_t)k * stride_i] = s[k];
}

__global__ fn __launch_bounds__(256)
k_q4_commit_conv_hist_all(float *const *__restrict__ convs,
                          const float *const *__restrict__ qkv_saves,
                          const i32 *__restrict__ d_n_keep, int c_dim) -> void
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int g_idx = blockIdx.y;
    if (c >= c_dim)
        return;
    const int n = d_n_keep[0];
    if (n <= 0)
        return;
    float *hist = convs[g_idx];
    const float *x = qkv_saves[g_idx];
    float last[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
        last[i] = q4_conv_tap(hist, x, n + i, c, c_dim);
#pragma unroll
    for (int i = 0; i < 3; ++i)
        hist[c * 3 + i] = last[i];
}

}

fn q4_pack_vram_hits(const int32_t *ids, const float *weights,
                     const int32_t *slot_of, uint64_t arena_base,
                     uint64_t exp_bytes, int n_pairs, int n_used, int n_expert,
                     unsigned long long *grp_ptr, int32_t *grp_start,
                     int32_t *n_groups, int32_t *ent_dst, int32_t *ent_tok,
                     void *stream) -> void
{
    if (n_expert > 512)
        throw std::runtime_error("q4_pack_vram_hits: n_expert > 512");
    if (n_pairs == n_used && n_used <= 32)
        k_q4_pack_vram_hits_1<<<1, 32, 0, (cudaStream_t)stream>>>(
            ids, weights, slot_of, arena_base, exp_bytes, n_used, n_expert,
            grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    else
        k_q4_pack_vram_hits<<<1, 256, 0, (cudaStream_t)stream>>>(
            ids, weights, slot_of, arena_base, exp_bytes, n_pairs, n_used,
            n_expert, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    check_cu("q4_pack_vram_hits");
}

fn q4_set_exp_ptrs(unsigned long long *d_exp_ptr, const int32_t *slot_of,
                   const unsigned long long *d_ram_ptr, uint64_t arena_base,
                   uint64_t exp_bytes, int n_expert, void *stream) -> void
{
    if (n_expert <= 0)
        return;
    k_q4_set_exp_ptrs<<<1, 256, 0, (cudaStream_t)stream>>>(
        d_exp_ptr, slot_of, d_ram_ptr, arena_base, exp_bytes, n_expert);
    check_cu("q4_set_exp_ptrs");
}

fn q4_pack_uva_experts(const int32_t *ids, float *weights,
                       const int32_t *slot_of,
                       const unsigned long long *exp_ptr, int n_tokens,
                       int n_used, int n_expert, float cold_min, int cold_cap,
                       float cold_mass, int cold_protect,
                       unsigned long long *grp_ptr, int32_t *grp_start,
                       int32_t *n_groups, int32_t *ent_dst, int32_t *ent_tok,
                       void *stream) -> void
{
    if (n_expert > 512)
        throw std::runtime_error("q4_pack_uva_experts: n_expert > 512");
    const bool do_cold = cold_mass > 0.0f && (cold_min > 0.0f || cold_cap > 0);
    if (n_tokens == 1 && !do_cold && n_used <= 32)
        k_q4_pack_uva_1<<<1, 32, 0, (cudaStream_t)stream>>>(
            ids, weights, slot_of, exp_ptr, n_used, n_expert, grp_ptr,
            grp_start, n_groups, ent_dst, ent_tok);
    else
        k_q4_pack_uva_dec<<<1, 256, 0, (cudaStream_t)stream>>>(
            ids, weights, slot_of, exp_ptr, n_tokens, n_used, n_expert,
            cold_min, cold_cap, cold_mass, cold_protect, grp_ptr, grp_start,
            n_groups, ent_dst, ent_tok);
    check_cu("q4_pack_uva_experts");
}

fn q4_update_vram_slot(int32_t *slot_of_layer, int old_e, int new_e, int slot,
                       void *stream) -> void
{
    k_q4_update_vram_slot<<<1, 1, 0, (cudaStream_t)stream>>>(
        slot_of_layer, old_e, new_e, slot);
    check_cu("q4_update_vram_slot");
}

fn q4_update_vram_slots(int32_t *slot_of_layer, const int16_t *old_e,
                        const int16_t *new_e, const int16_t *slots, int count,
                        void *stream) -> void
{
    auto s = (cudaStream_t)stream;
    for (int p = 0; p < count; p += 32)
    {
        const int n = min(32, count - p);
        q4_slot_upd_batch b{};
        for (int i = 0; i < n; ++i)
        {
            b.old_e[i] = old_e[p + i];
            b.new_e[i] = new_e[p + i];
            b.slot[i] = slots[p + i];
        }
        k_q4_update_vram_slots<<<1, 32, 0, s>>>(slot_of_layer, b, n);
    }
    check_cu("q4_update_vram_slots");
}

fn q4_accept_spec(const int32_t *target_tok, const int32_t *win, int k_draft,
                  int32_t eos_id, int32_t pad_id, int max_rem,
                  int32_t *d_n_keep, void *stream) -> void
{
    k_q4_accept_spec<<<1, 1, 0, (cudaStream_t)stream>>>(
        target_tok, win, k_draft, eos_id, pad_id, max_rem, d_n_keep);
    check_cu("q4_accept_spec");
}

fn q4_commit_gdn_all(float *const *states, float *const *convs,
                     const float *const *qkv_saves,
                     const float *const *alpha_saves,
                     const float *const *beta_saves,
                     const float *const *conv_ws,
                     const float *const *dt_biases,
                     const float *const *ssm_as, const int32_t *d_n_keep,
                     int n_gdn, int c_dim, int h_k, int h_v, float eps,
                     void *stream) -> void
{
    if (n_gdn <= 0)
        return;
    auto s = (cudaStream_t)stream;
    k_q4_commit_gdn_state_all<<<dim3((unsigned)h_v, 4u, (unsigned)n_gdn), 128,
                                0, s>>>(
        states, convs, qkv_saves, alpha_saves, beta_saves, conv_ws, dt_biases,
        ssm_as, d_n_keep, c_dim, h_k, h_v, eps);
    k_q4_commit_conv_hist_all<<<dim3((unsigned)((c_dim + 255) / 256),
                                     (unsigned)n_gdn),
                                256, 0, s>>>(convs, qkv_saves, d_n_keep, c_dim);
    check_cu("q4_commit_gdn_all");
}

}
