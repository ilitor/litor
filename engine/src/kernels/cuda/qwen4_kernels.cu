#include "litor/kernels/qwen4.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
    return wsum(lane < (int)(blockDim.x >> 5) ? part[lane] : 0.0f);
}

__device__ __forceinline__ fn bmax(float v) -> float
{
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = wmax(v);
    if (lane == 0)
        part[warp] = v;
    __syncthreads();
    return wmax(lane < (int)(blockDim.x >> 5) ? part[lane] : -FLT_MAX);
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
          float *__restrict__ xn, int n, int hc, float eps) -> void
{
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t base = ((size_t)t * hc + c) * n;
    const float *x = res_hc + base;
    const float *g = gamma + (size_t)c * n;
    float *y = xn + base;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256)
    {
        const float v = x[i];
        ss += v * v;
    }
    const float rs = rsqrtf(bsum(ss) / (float)n + eps);
    for (int i = tid; i < n; i += 256)
        y[i] = x[i] * rs * g[i];
}

__global__ fn k_hc_down_silu_fused(const float *__restrict__ lo_inj,
                                   float *__restrict__ lo,
                                   float *__restrict__ inj, int lr, int hc,
                                   int n_tokens) -> void
{
    const int stride = lr + hc;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_tokens * stride;
    if (idx >= total)
        return;
    const int t = (int)(idx / (size_t)stride);
    const int r = (int)(idx % (size_t)stride);
    const float v = lo_inj[idx] / (float)hc;
    if (r < lr)
        lo[(size_t)t * lr + r] = silu(v);
    else if (inj)
        inj[(size_t)t * hc + (r - lr)] = v;
}

__global__ fn k_hc_down_silu_sep(float *__restrict__ lo,
                                 float *__restrict__ inj, int lr, int hc,
                                 int n_tokens) -> void
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const float inv = 1.0f / (float)hc;
    if (idx < (size_t)n_tokens * lr)
        lo[idx] = silu(lo[idx] * inv);
    if (inj && idx < (size_t)n_tokens * hc)
        inj[idx] *= inv;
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
    mixed[idx] = acc / (float)hc;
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
                  int n, int hc, float eps) -> void
{
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t base = ((size_t)t * hc + c) * n;
    float *r = res_hc + base;
    const float *b = bo + (size_t)t * n;
    const float *g = gamma + (size_t)c * n;
    float *y = xn + base;
    const float w = 2.0f * sigm(inj[(size_t)t * hc + c]);
    float ss = 0.0f;
    if (n <= 4096)
    {
        float rv[16];
        int k = 0;
        for (int i = tid; i < n; i += 256, ++k)
        {
            const float v = fmaf(b[i], w, r[i]);
            r[i] = v;
            rv[k] = v;
            ss += v * v;
        }
        const float rs = rsqrtf(bsum(ss) / (float)n + eps);
        k = 0;
        for (int i = tid; i < n; i += 256, ++k)
            y[i] = rv[k] * rs * g[i];
        return;
    }
    for (int i = tid; i < n; i += 256)
    {
        const float v = fmaf(b[i], w, r[i]);
        r[i] = v;
        ss += v * v;
    }
    const float rs = rsqrtf(bsum(ss) / (float)n + eps);
    for (int i = tid; i < n; i += 256)
        y[i] = r[i] * rs * g[i];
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

__global__ fn __launch_bounds__(128)
k_gdn_norm_sigmoid(const float *__restrict__ o, const float *__restrict__ z,
                   const float *__restrict__ gamma, float *__restrict__ out,
                   int hs, float eps) -> void
{
    const int row = blockIdx.x, i = threadIdx.x;
    const size_t off = (size_t)row * hs + i;
    const float v = o[off];
    const float rs = rsqrtf(bsum(v * v) / (float)hs + eps);
    out[off] = v * rs * gamma[i] * sigm(z[off]);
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
                int pool, float eps, float rope_base) -> void
{
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x;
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

cx int qsa_sel_threads = 512;

__global__ fn __launch_bounds__(qsa_sel_threads)
k_qsa_select(const float *__restrict__ scores, i32 *__restrict__ sel_cells,
             i32 *__restrict__ sel_counts, const i32 *__restrict__ pos,
             int max_pools, int pool, int top_p) -> void
{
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
    __shared__ u32 hist[256];
    __shared__ u32 prefix_s, want_s;
    u32 prefix = 0, mask = 0, want = (u32)top_p;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        for (int b = tid; b < 256; b += qsa_sel_threads)
            hist[b] = 0;
        __syncthreads();
        for (int j0 = 0; j0 < nv; j0 += qsa_sel_threads)
        {
            const int j = j0 + tid;
            const u32 k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            if (in)
                atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0)
        {
            u32 acc = 0;
            int pick = 0;
            for (int b = 255; b >= 0; --b)
            {
                if (b == 0 || acc + hist[b] >= want)
                {
                    pick = b;
                    break;
                }
                acc += hist[b];
            }
            prefix_s = prefix | ((u32)pick << shift);
            want_s = want - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    const u32 thr = prefix;
    const int chunk = (nv + qsa_sel_threads - 1) / qsa_sel_threads;
    const int j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j)
    {
        const u32 k = key[j];
        n_gt += (k > thr);
        n_eq += (k == thr);
    }
    __shared__ int s_gt[qsa_sel_threads], s_eq[qsa_sel_threads];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    for (int o = 1; o < qsa_sel_threads; o <<= 1)
    {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        const int e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    int eq_off = s_eq[tid] - n_eq;
    int kept = 0;
    for (int j = j0; j < j1; ++j)
    {
        const u32 k = key[j];
        if (k > thr)
            ++kept;
        else if (k == thr && eq_off++ < (int)want)
            ++kept;
    }
    s_gt[tid] = kept;
    __syncthreads();
    for (int o = 1; o < qsa_sel_threads; o <<= 1)
    {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    int out_blk = s_gt[tid] - kept;
    int eq_cur = s_eq[tid] - n_eq;
    i32 *dst = sel_cells + (size_t)t * max_sel;
    for (int j = j0; j < j1; ++j)
    {
        const u32 k = key[j];
        bool take = k > thr;
        if (!take && k == thr)
            take = eq_cur++ < (int)want;
        if (take)
        {
            const int base = out_blk++ * pool;
            for (int m = 0; m < pool; ++m)
                dst[base + m] = j * pool + m;
        }
    }
    if (tid == 0)
    {
        const int total_blk = s_gt[qsa_sel_threads - 1];
        const int base = total_blk * pool;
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

template <int KV, int G>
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
    const int first = chunk * q4_attn_chunk;
    if (first >= total)
        return;
    const int n = min(q4_attn_chunk, total - first);
    const int kv_dim = n_head_kv * q4_attn_hd;
    const i32 *cells = dense ? nullptr : (sel_cells + (size_t)t * max_sel);

    __shared__ float qs[G][q4_attn_hd];
    __shared__ float w[G][q4_attn_chunk];
    __shared__ float stat[G][2];
    __shared__ float red[q4_attn_warps][32 * 9];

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
                w[g][c] = s;
        }
    }
    __syncthreads();

    if (warp < G)
    {
        float m = -FLT_MAX;
        for (int c = lane; c < n; c += 32)
            m = fmaxf(m, w[warp][c]);
        m = wmax(m);
        float l = 0.0f;
        for (int c = lane; c < n; c += 32)
        {
            const float e = expf(w[warp][c] - m);
            w[warp][c] = e;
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
            const float e = w[g][c];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[g][j] = fmaf(e, vf[j], acc[g][j]);
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
    {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            red[warp][9 * lane + j] = acc[g][j];
        __syncthreads();
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < q4_attn_warps; ++k)
            sum += red[k][9 * (tid / 8) + tid % 8];
        float *out =
            part + (((size_t)t * n_head + kvh * G + g) * n_chunks + chunk) *
                       q4_attn_part;
        out[2 + tid] = sum;
        if (tid == 0)
        {
            out[0] = stat[g][0];
            out[1] = stat[g][1];
        }
        __syncthreads();
    }
}

__global__ fn __launch_bounds__(q4_attn_hd)
k_sparse_attn_combine(const float *__restrict__ part,
                      const i32 *__restrict__ sel_counts,
                      const i32 *__restrict__ pos, float *__restrict__ out,
                      int n_head, int n_chunks) -> void
{
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int sc = sel_counts[t];
    const int total = sc < 0 ? (pos[t] + 1) : sc;
    const int used = (total + q4_attn_chunk - 1) / q4_attn_chunk;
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
    out[((size_t)t * n_head + h) * q4_attn_hd + tid] = a / l;
}

__global__ fn __launch_bounds__(256)
k_moe_route(const float *__restrict__ logits, i32 *__restrict__ ids,
            float *__restrict__ weights, int n_expert, int n_used,
            float prune_min, int renorm_l2) -> void
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *row = logits + (size_t)t * n_expert;
    __shared__ float probs[512];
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
        probs[e] *= inv;
    __syncthreads();
    if (tid != 0)
        return;
    i32 top_i[16];
    float top_w[16];
    float wsum_val = 0.0f;
    for (int k = 0; k < n_used; ++k)
    {
        int best = 0;
        float bv = -1.0f;
        for (int e = 0; e < n_expert; ++e)
        {
            if (probs[e] > bv)
            {
                bv = probs[e];
                best = e;
            }
        }
        top_i[k] = best;
        top_w[k] = bv;
        probs[best] = -2.0f;
        wsum_val += bv;
    }
    const float nw = wsum_val > 0.0f ? 1.0f / wsum_val : 0.0f;
    float orig_sq = 0.0f, kept_sq = 0.0f, kept_sum = 0.0f;
    for (int k = 0; k < n_used; ++k)
    {
        top_w[k] *= nw;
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
                      : (kept_sum > 0.0f ? 1.0f / kept_sum : 1.0f);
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
              int n_tokens, float eps, void *stream) -> void
{
    k_hc_norm<<<dim3(hc, n_tokens), 256, 0, (cudaStream_t)stream>>>(
        res_hc, gamma, xn, n, hc, eps);
    check_cu("q4_hc_norm");
}

fn q4_hc_down_silu(const float *lo_inj, float *lo, float *inj, int lr, int hc,
                   int n_tokens, bool fused, void *stream) -> void
{
    auto s = (cudaStream_t)stream;
    if (fused)
    {
        const size_t total = (size_t)n_tokens * (lr + hc);
        k_hc_down_silu_fused<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(
            lo_inj, lo, inj, lr, hc, n_tokens);
    }
    else
    {
        const size_t total = (size_t)n_tokens * std::max(lr, hc);
        k_hc_down_silu_sep<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(
            lo, inj, lr, hc, n_tokens);
    }
    check_cu("q4_hc_down_silu");
}

fn q4_hc_gate_mix(const float *xn, const float *gate, float *mixed, int n,
                  int hc, int n_tokens, void *stream) -> void
{
    const size_t total = (size_t)n_tokens * n;
    k_hc_gate_mix<<<(unsigned)((total + 255) / 256), 256, 0,
                    (cudaStream_t)stream>>>(xn, gate, mixed, n, hc, n_tokens);
    check_cu("q4_hc_gate_mix");
}

fn q4_hc_combine(float *res_hc, const float *bo, const float *inj, int n,
                 int hc, int n_tokens, void *stream) -> void
{
    const size_t total = (size_t)n_tokens * hc * n;
    k_hc_combine<<<(unsigned)((total + 255) / 256), 256, 0,
                   (cudaStream_t)stream>>>(res_hc, bo, inj, n, hc, n_tokens);
    check_cu("q4_hc_combine");
}

fn q4_hc_combine_norm(float *res_hc, const float *bo, const float *inj,
                      const float *gamma, float *xn, int n, int hc,
                      int n_tokens, float eps, void *stream) -> void
{
    k_hc_combine_norm<<<dim3(hc, n_tokens), 256, 0, (cudaStream_t)stream>>>(
        res_hc, bo, inj, gamma, xn, n, hc, eps);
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

fn q4_gdn_norm_sigmoid(const float *o, const float *z, const float *gamma,
                       float *out, int n_v, int hs, int n_tokens, float eps,
                       void *stream) -> void
{
    k_gdn_norm_sigmoid<<<n_tokens * n_v, hs, 0, (cudaStream_t)stream>>>(
        o, z, gamma, out, hs, eps);
    check_cu("q4_gdn_norm_sigmoid");
}

fn q4_qsa_prep_pool(const float *idx_q_raw, const float *idx_k_raw,
                    const float *qn, const float *kn, float *q_out,
                    void *k_ring_f16, int ring_rows, void *k_pooled_f16,
                    const int32_t *pos, int n_tokens, int idx_h, int idx_dim,
                    int n_rot, int pool, float eps, float rope_base,
                    void *stream) -> void
{
    k_qsa_prep_pool<<<dim3(n_tokens, idx_h + 2), idx_dim, 0,
                      (cudaStream_t)stream>>>(
        idx_q_raw, idx_k_raw, qn, kn, q_out,
        static_cast<__half *>(k_ring_f16), ring_rows,
        static_cast<__half *>(k_pooled_f16), pos, idx_h, idx_dim, n_rot, pool,
        eps, rope_base);
    check_cu("q4_qsa_prep_pool");
}

fn q4_qsa_select(const float *q_idx, const void *k_pooled_f16, float *scores,
                 int32_t *sel_cells, int32_t *sel_counts, const int32_t *pos,
                 int n_tokens, int max_pools, int idx_h, int idx_dim, int pool,
                 int top_k, void *stream) -> void
{
    auto s = (cudaStream_t)stream;
    const int top_p = top_k / pool;
    const int n_blocks = (max_pools + 255) / 256;
    if (n_blocks > 0)
        k_qsa_score<<<dim3(n_blocks, n_tokens), 256, 0, s>>>(
            q_idx, static_cast<const __half *>(k_pooled_f16), scores, pos,
            max_pools, idx_h, idx_dim, pool, top_p);
    k_qsa_select<<<n_tokens, qsa_sel_threads, 0, s>>>(
        scores, sel_cells, sel_counts, pos, max_pools, pool, top_p);
    check_cu("q4_qsa_select");
}

fn q4_sparse_attn_scratch_bytes(int n_tokens, int n_head, int max_sel) -> size_t
{
    const int n_chunks = (max_sel + q4_attn_chunk - 1) / q4_attn_chunk;
    return (size_t)n_tokens * n_head * n_chunks * q4_attn_part * sizeof(float);
}

fn q4_qsa_sparse_attn(const float *q, const void *k_cache, const void *v_cache,
                      const int32_t *sel_cells, const int32_t *sel_counts,
                      const int32_t *pos, float *out, void *scratch,
                      int n_tokens, int max_sel, int n_head, int n_head_kv,
                      int head_dim, float scale, int kv_mode, void *stream)
    -> void
{
    if (head_dim != q4_attn_hd || n_head % n_head_kv != 0)
        throw std::runtime_error("q4_qsa_sparse_attn: unsupported head layout");
    auto s = (cudaStream_t)stream;
    const int n_chunks = (max_sel + q4_attn_chunk - 1) / q4_attn_chunk;
    const int kv_dim = n_head_kv * head_dim;
    const size_t row_bytes =
        kv_mode == 2 ? (size_t)(kv_dim >> 1) + (size_t)(kv_dim >> 5) * sizeof(__half)
                     : (kv_mode == 1 ? (size_t)kv_dim + (size_t)(kv_dim / 32) * sizeof(__half)
                                     : (size_t)kv_dim * sizeof(__half));
    const auto *kc = static_cast<const u8 *>(k_cache);
    const auto *vc = static_cast<const u8 *>(v_cache);
    auto *part = static_cast<float *>(scratch);
    const dim3 grid(n_tokens, n_head_kv, n_chunks);
    const int grp = n_head / n_head_kv;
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
        launch(k_sparse_attn_partial<0, 1>);
        break;
    case 0x02:
        launch(k_sparse_attn_partial<0, 2>);
        break;
    case 0x04:
        launch(k_sparse_attn_partial<0, 4>);
        break;
    case 0x08:
        launch(k_sparse_attn_partial<0, 8>);
        break;
    case 0x11:
        launch(k_sparse_attn_partial<1, 1>);
        break;
    case 0x12:
        launch(k_sparse_attn_partial<1, 2>);
        break;
    case 0x14:
        launch(k_sparse_attn_partial<1, 4>);
        break;
    case 0x18:
        launch(k_sparse_attn_partial<1, 8>);
        break;
    case 0x21:
        launch(k_sparse_attn_partial<2, 1>);
        break;
    case 0x22:
        launch(k_sparse_attn_partial<2, 2>);
        break;
    case 0x24:
        launch(k_sparse_attn_partial<2, 4>);
        break;
    case 0x28:
        launch(k_sparse_attn_partial<2, 8>);
        break;
    default:
        throw std::runtime_error("q4_qsa_sparse_attn: group must be 1,2,4,8");
    }
    k_sparse_attn_combine<<<dim3(n_head, n_tokens), q4_attn_hd, 0, s>>>(
        part, sel_counts, pos, out, n_head, n_chunks);
    check_cu("q4_qsa_sparse_attn");
}

fn q4_moe_route(const float *logits, int32_t *ids, float *weights, int n_expert,
                int n_used, int n_tokens, float prune_min, bool renorm_l2,
                void *stream) -> void
{
    if (n_expert > 512 || n_used > 16)
        throw std::runtime_error("q4_moe_route: expert count out of bounds");
    k_moe_route<<<n_tokens, 256, 0, (cudaStream_t)stream>>>(
        logits, ids, weights, n_expert, n_used, prune_min, renorm_l2 ? 1 : 0);
    check_cu("q4_moe_route");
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

fn q4_gemm_f16(void *cublas, const void *w_f16, const void *x_f16, float *y_f32,
               int n_in, int n_out, int n_tokens) -> void
{
    const float one = 1.0f, zero = 0.0f;
    check_blas(cublasGemmEx((cublasHandle_t)cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_out, n_tokens, n_in, &one, w_f16, CUDA_R_16F,
                            n_in, x_f16, CUDA_R_16F, n_in, &zero, y_f32,
                            CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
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

}
