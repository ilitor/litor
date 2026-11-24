#include "litor/kernels/lfm2.h"
#include "litor/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace litor::kernels
{
namespace
{

fn check_cuda(const char* what) -> void
{
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": "
                                 + cudaGetErrorString(e));
}

struct q8_1_blk
{
    half2 ds;
    i8 qs[32];
};
struct q8_0_blk
{
    half d;
    i8 qs[32];
};
struct q4_k_blk
{
    half2 dm;
    u8 scales[12];
    u8 qs[128];
};
struct q5_k_blk
{
    half2 dm;
    u8 scales[12];
    u8 qh[32];
    u8 qs[128];
};
struct q6_k_blk
{
    u8 ql[128];
    u8 qh[64];
    i8 scales[16];
    half d;
};

__device__ __forceinline__ fn h2f_u8(const u8* p) -> float
{
    return __half2float(__ushort_as_half((u16) (p[0] | (p[1] << 8))));
}

__device__ __forceinline__ fn scale_min_k4(int j, const u8* q, int& d, int& m)
    -> void
{
    if (j < 4)
    {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    }
    else
    {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ fn warp_sum(float v) -> float
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ fn load_i32_b2(const void* p, int idx) -> int
{
    const u16* h = reinterpret_cast<const u16*>(p) + 2 * idx;
    return (int) h[0] | ((int) h[1] << 16);
}

template <int TYPE>
__global__ fn embed_rows_kernel(const u8* __restrict__ table, size_t row_bytes,
                                const i32* __restrict__ tokens, int n_embd,
                                float* __restrict__ out) -> void
{
    const int t = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g * 32 >= n_embd)
        return;
    const u8* row = table + (size_t) tokens[t] * row_bytes;
    float* dst = out + (size_t) t * n_embd + g * 32;

    if constexpr (TYPE == 0)
    {
        const float* s = reinterpret_cast<const float*>(row) + g * 32;
        for (int i = 0; i < 32; ++i)
            dst[i] = s[i];
    }
    else if constexpr (TYPE == 1)
    {
        const u16* s = reinterpret_cast<const u16*>(row) + g * 32;
        for (int i = 0; i < 32; ++i)
            dst[i] = __half2float(__ushort_as_half(s[i]));
    }
    else if constexpr (TYPE == 30)
    {
        const u16* s = reinterpret_cast<const u16*>(row) + g * 32;
        for (int i = 0; i < 32; ++i)
            dst[i] = __uint_as_float((u32) s[i] << 16);
    }
    else if constexpr (TYPE == 8)
    {
        const u8* b = row + (size_t) g * 34;
        const float d = h2f_u8(b);
        for (int i = 0; i < 32; ++i)
            dst[i] = (float) (i8) b[2 + i] * d;
    }
    else if constexpr (TYPE == 12)
    {
        const u8* b = row + (size_t) (g / 8) * 144;
        const int gi = g % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f_u8(b), dmin = h2f_u8(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const u8* q = b + 16 + 32 * j64;
        for (int i = 0; i < 32; ++i)
            dst[i] = d1 * (float) (hi ? (q[i] >> 4) : (q[i] & 0xF)) - m1;
    }
    else if constexpr (TYPE == 13)
    {
        const u8* b = row + (size_t) (g / 8) * 176;
        const int gi = g % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f_u8(b), dmin = h2f_u8(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const u8* qh = b + 16;
        const u8* ql = b + 48 + 32 * j64;
        const u8 u = (u8) (1u << (2 * j64 + hi));
        for (int i = 0; i < 32; ++i)
        {
            const int nib = hi ? (ql[i] >> 4) : (ql[i] & 0xF);
            dst[i] = d1 * (float) (nib + ((qh[i] & u) ? 16 : 0)) - m1;
        }
    }
    else if constexpr (TYPE == 14)
    {
        const u8* b = row + (size_t) (g / 8) * 210;
        const int gi = g % 8, n = gi / 4, qu = gi % 4;
        const u8* ql = b + 64 * n;
        const u8* qh = b + 128 + 32 * n;
        const i8* sc = reinterpret_cast<const i8*>(b + 192) + 8 * n;
        const float d = h2f_u8(b + 208);
        for (int i = 0; i < 32; ++i)
        {
            const int is = i / 16;
            int q;
            if (qu == 0)
                q = (ql[i] & 0xF) | (((qh[i] >> 0) & 3) << 4);
            else if (qu == 1)
                q = (ql[i + 32] & 0xF) | (((qh[i] >> 2) & 3) << 4);
            else if (qu == 2)
                q = (ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
            else
                q = (ql[i + 32] >> 4) | (((qh[i] >> 6) & 3) << 4);
            dst[i] = d * (float) sc[is + 2 * qu] * (float) (q - 32);
        }
    }
}

__global__ fn shortconv_l3_kernel(const float* __restrict__ bcx,
                                  const float* __restrict__ conv_w,
                                  float* __restrict__ state,
                                  const i32* __restrict__ pos,
                                  float* __restrict__ out, int n_embd,
                                  int n_tok) -> void
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_embd)
        return;
    const int p0 = pos[0];
    const float w0 = conv_w[c * 3 + 0];
    const float w1 = conv_w[c * 3 + 1];
    const float w2 = conv_w[c * 3 + 2];
    float s0 = p0 >= 2 ? state[0 * n_embd + c] : 0.0f;
    float s1 = p0 >= 1 ? state[1 * n_embd + c] : 0.0f;
    for (int t = 0; t < n_tok; ++t)
    {
        const float* row = bcx + (size_t) t * 3 * n_embd;
        const float b = row[c];
        const float cv = row[n_embd + c];
        const float x = row[2 * n_embd + c];
        const float bx = b * x;
        const int p = p0 + t;
        const float y = w0 * (p >= 2 ? s0 : 0.0f) + w1 * (p >= 1 ? s1 : 0.0f)
                        + w2 * bx;
        out[(size_t) t * n_embd + c] = cv * y;
        s0 = s1;
        s1 = bx;
    }
    state[0 * n_embd + c] = s0;
    state[1 * n_embd + c] = s1;
}

__global__ fn shortconv_gen_kernel(const float* __restrict__ bcx,
                                   const float* __restrict__ conv_w,
                                   float* __restrict__ state,
                                   const i32* __restrict__ pos,
                                   float* __restrict__ out, int n_embd,
                                   int l_cache, int n_tok) -> void
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_embd)
        return;
    const int d_conv = l_cache - 1;
    const int p0 = pos[0];
    float s[8];
    for (int k = 0; k < d_conv; ++k)
        s[k] = p0 >= (d_conv - k) ? state[k * n_embd + c] : 0.0f;
    for (int t = 0; t < n_tok; ++t)
    {
        const float* row = bcx + (size_t) t * 3 * n_embd;
        const float bx = row[c] * row[2 * n_embd + c];
        const int p = p0 + t;
        float y = conv_w[c * l_cache + d_conv] * bx;
        for (int k = 0; k < d_conv; ++k)
            if (p >= (d_conv - k))
                y += conv_w[c * l_cache + k] * s[k];
        out[(size_t) t * n_embd + c] = row[n_embd + c] * y;
        for (int k = 0; k + 1 < d_conv; ++k)
            s[k] = s[k + 1];
        s[d_conv - 1] = bx;
    }
    for (int k = 0; k < d_conv; ++k)
        state[k * n_embd + c] = s[k];
}

__global__ fn qk_norm_rope_store_kernel(
    float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, u16* __restrict__ k_cache,
    u16* __restrict__ v_cache, const i32* __restrict__ pos, int n_head,
    int n_head_kv, int head_dim, float eps, float freq_base, int n_tok) -> void
{
    const int total_h = n_head + n_head_kv;
    const int idx = blockIdx.x;
    const int t = idx / total_h;
    const int h = idx % total_h;
    if (t >= n_tok)
        return;
    const int lane = threadIdx.x;
    const int half = head_dim / 2;
    const int p = pos[t];

    const bool is_k = h >= n_head;
    const int hk = h - n_head;
    const float* src = is_k ? (k + ((size_t) t * n_head_kv + hk) * head_dim)
                            : (q + ((size_t) t * n_head + h) * head_dim);
    const float* gamma = is_k ? k_norm : q_norm;

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32)
    {
        const float x = src[i];
        sq += x * x;
    }
    const float inv_rms = rsqrtf(warp_sum(sq) / (float) head_dim + eps);

    u16* kc = is_k ? (k_cache + ((size_t) p * n_head_kv + hk) * head_dim)
                   : nullptr;
    u16* vc = is_k ? (v_cache + ((size_t) p * n_head_kv + hk) * head_dim)
                   : nullptr;
    const float* vs = is_k ? (v + ((size_t) t * n_head_kv + hk) * head_dim)
                           : nullptr;
    float* qd = is_k ? nullptr : (q + ((size_t) t * n_head + h) * head_dim);

    for (int i = lane; i < half; i += 32)
    {
        const float x0 = src[i] * inv_rms * gamma[i];
        const float x1 = src[i + half] * inv_rms * gamma[i + half];
        const double inv_f =
            pow((double) freq_base, -2.0 * (double) i / (double) head_dim);
        const float ang = (float) ((double) p * inv_f);
        float s, c;
        sincosf(ang, &s, &c);
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        if (is_k)
        {
            kc[i] = __half_as_ushort(__float2half_rn(r0));
            kc[i + half] = __half_as_ushort(__float2half_rn(r1));
            vc[i] = __half_as_ushort(__float2half_rn(vs[i]));
            vc[i + half] = __half_as_ushort(__float2half_rn(vs[i + half]));
        }
        else
        {
            qd[i] = r0;
            qd[i + half] = r1;
        }
    }
}

template <int HD>
__global__ fn gqa_attn_kernel(const float* __restrict__ q,
                              const u16* __restrict__ k_cache,
                              const u16* __restrict__ v_cache,
                              const i32* __restrict__ pos,
                              float* __restrict__ out, int n_head,
                              int n_head_kv, int n_tok) -> void
{
    cx int nw = 8;
    cx int elems = HD / 32;
    const int idx = blockIdx.x;
    const int t = idx / n_head;
    const int h = idx % n_head;
    if (t >= n_tok)
        return;
    const int hk = h / (n_head / n_head_kv);
    const int kv_len = pos[t] + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf((float) HD);

    const float* qh = q + ((size_t) t * n_head + h) * HD;
    float qv[elems];
#pragma unroll
    for (int e = 0; e < elems; ++e)
        qv[e] = qh[lane + e * 32] * scale;

    float m = -1e30f;
    float l = 0.0f;
    float acc[elems] = {};

    const size_t kv_stride = (size_t) n_head_kv * HD;
    const size_t hk_off = (size_t) hk * HD;

    for (int p = warp; p < kv_len; p += nw)
    {
        const u16* kr = k_cache + (size_t) p * kv_stride + hk_off;
        const u16* vr = v_cache + (size_t) p * kv_stride + hk_off;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < elems; ++e)
            dot += qv[e] * __half2float(__ushort_as_half(kr[lane + e * 32]));
        dot = warp_sum(dot);
        const float mn = fmaxf(m, dot);
        const float alpha = __expf(m - mn);
        const float w = __expf(dot - mn);
        l = l * alpha + w;
#pragma unroll
        for (int e = 0; e < elems; ++e)
            acc[e] = acc[e] * alpha
                     + w * __half2float(__ushort_as_half(vr[lane + e * 32]));
        m = mn;
    }

    __shared__ float sm_m[nw];
    __shared__ float sm_l[nw];
    __shared__ float sm_o[nw][HD];
    if (lane == 0)
    {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int e = 0; e < elems; ++e)
        sm_o[warp][lane + e * 32] = acc[e];
    __syncthreads();

    if (warp == 0)
    {
        float mg = -1e30f;
        for (int w = 0; w < nw; ++w)
            if (sm_l[w] > 0.0f)
                mg = fmaxf(mg, sm_m[w]);
        float lg = 0.0f;
        float og[elems] = {};
        for (int w = 0; w < nw; ++w)
        {
            if (sm_l[w] <= 0.0f)
                continue;
            const float s = __expf(sm_m[w] - mg);
            lg += sm_l[w] * s;
#pragma unroll
            for (int e = 0; e < elems; ++e)
                og[e] += sm_o[w][lane + e * 32] * s;
        }
        const float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
        float* oh = out + ((size_t) t * n_head + h) * HD;
#pragma unroll
        for (int e = 0; e < elems; ++e)
            oh[lane + e * 32] = og[e] * inv_l;
    }
}

__global__ fn moe_route_kernel(const float* __restrict__ logits,
                               const float* __restrict__ bias,
                               i32* __restrict__ ids,
                               float* __restrict__ weights, int n_expert,
                               int n_used, int n_tok) -> void
{
    const int t = blockIdx.x;
    if (t >= n_tok)
        return;
    const int lane = threadIdx.x;
    const float* lg = logits + (size_t) t * n_expert;

    __shared__ float sm_p[256];
    __shared__ float sm_s[256];
    for (int e = lane; e < n_expert; e += 32)
    {
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        sm_p[e] = p;
        sm_s[e] = bias ? (p + bias[e]) : p;
    }
    __syncthreads();

    if (lane == 0)
    {
        float sum = 0.0f;
        i32 picked[16];
        float pval[16];
        for (int k = 0; k < n_used; ++k)
        {
            int best = -1;
            float best_s = -1e30f;
            for (int e = 0; e < n_expert; ++e)
            {
                bool taken = false;
                for (int j = 0; j < k; ++j)
                    if (picked[j] == e)
                        taken = true;
                if (taken)
                    continue;
                if (sm_s[e] > best_s)
                    best_s = sm_s[e], best = e;
            }
            picked[k] = best;
            pval[k] = sm_p[best];
            sum += pval[k];
        }
        const float denom = fmaxf(sum, 6.103515625e-5f);
        for (int k = 0; k < n_used; ++k)
        {
            ids[(size_t) t * n_used + k] = picked[k];
            weights[(size_t) t * n_used + k] = pval[k] / denom;
        }
    }
}

__device__ __forceinline__ fn dot_q4_k_row(const q4_k_blk* __restrict__ row,
                                           const q8_1_blk* __restrict__ x,
                                           int n_blocks, int lane) -> float
{
    float acc = 0.0f;

    for (int b = lane >> 4; b < n_blocks; b += 2)
    {
        const q4_k_blk* bq4 = row + b;
        const q8_1_blk* bq8 = x + b * 8;
        const int iqs = (lane & 15) * 2;
        const int bq8_off = 2 * ((iqs / 2) / 4);
        const int sub = (iqs / 2) % 4;
        const int* ql =
            reinterpret_cast<const int*>(bq4->qs + 16 * bq8_off + 4 * sub);
        const int v0 = ql[0], v1 = ql[4];
        const u16* scales = reinterpret_cast<const u16*>(bq4->scales);
        const int j = bq8_off / 2, jm = j & 1;
        const u32 s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const u32 hi = (u32) (-(i32) (j >= 2));
        u16 aux[2];
        aux[0] = (u16) (((s0 & 0x3f3f) & ~hi)
                        | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (u16) (((s2 & 0x3f3f) & ~hi)
                        | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const u8* sc = reinterpret_cast<const u8*>(aux);
        const u8* m = sc + 2;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const q8_1_blk* bi = bq8 + bq8_off + i;
            const float d8 = __low2float(bi->ds);
            const int* q8 = reinterpret_cast<const int*>(bi->qs) + sub;
            const int u0 = q8[0], u1 = q8[4];
            const int v0i = (v0 >> (4 * i)) & 0x0f0f0f0f;
            const int v1i = (v1 >> (4 * i)) & 0x0f0f0f0f;
            const int dot1 =
                LITOR_DP4A(v1i, u1, LITOR_DP4A(v0i, u0, 0));
            const int dot2 =
                LITOR_DP4A(0x01010101, u1, LITOR_DP4A(0x01010101, u0, 0));
            sumf_d += d8 * (float) (dot1 * sc[i]);
            sumf_m += d8 * (float) (dot2 * m[i]);
        }
        const float2 dm = __half22float2(bq4->dm);
        acc += dm.x * sumf_d - dm.y * sumf_m;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ fn dot_q5_k_row(const q5_k_blk* __restrict__ row,
                                           const q8_1_blk* __restrict__ x,
                                           int n_blocks, int lane) -> float
{
    float acc = 0.0f;
    for (int b = lane >> 4; b < n_blocks; b += 2)
    {
        const q5_k_blk* bq5 = row + b;
        const q8_1_blk* bq8 = x + b * 8;
        const int iqs = (lane & 15) * 2;
        const int bq8_off = 2 * ((iqs / 2) / 4);
        const int sub = (iqs / 2) % 4;
        const int* ql =
            reinterpret_cast<const int*>(bq5->qs + 16 * bq8_off + 4 * sub);
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * sub);
        const int vl0 = ql[0], vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_off, vh1 = qh[4] >> bq8_off;
        const u16* scales = reinterpret_cast<const u16*>(bq5->scales);
        const int j = bq8_off / 2, jm = j & 1;
        const u32 s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const u32 hi = (u32) (-(i32) (j >= 2));
        u16 aux[2];
        aux[0] = (u16) (((s0 & 0x3f3f) & ~hi)
                        | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (u16) (((s2 & 0x3f3f) & ~hi)
                        | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const u8* sc = reinterpret_cast<const u8*>(aux);
        const u8* m = sc + 2;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const q8_1_blk* bi = bq8 + bq8_off + i;
            const float d8 = __low2float(bi->ds);
            const int* q8 = reinterpret_cast<const int*>(bi->qs) + sub;
            const int v0i = ((vl0 >> (4 * i)) & 0x0f0f0f0f)
                            | (((vh0 >> i) << 4) & 0x10101010);
            const int v1i = ((vl1 >> (4 * i)) & 0x0f0f0f0f)
                            | (((vh1 >> i) << 4) & 0x10101010);
            const int dot1 =
                LITOR_DP4A(v1i, q8[4], LITOR_DP4A(v0i, q8[0], 0));
            const int dot2 = LITOR_DP4A(0x01010101, q8[4],
                                         LITOR_DP4A(0x01010101, q8[0], 0));
            sumf_d += d8 * (float) (dot1 * sc[i]);
            sumf_m += d8 * (float) (dot2 * m[i]);
        }
        const float2 dm = __half22float2(bq5->dm);
        acc += dm.x * sumf_d - dm.y * sumf_m;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ fn dot_q6_k_row(const q6_k_blk* __restrict__ row,
                                           const q8_1_blk* __restrict__ x,
                                           int n_blocks, int lane) -> float
{
    float acc = 0.0f;

    const int iqs = lane;
    const int bq8_off = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int sc_off = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_idx = 8 * (iqs / 16) + (iqs % 8);
    const int q8_sub = iqs % 8;
    for (int b = 0; b < n_blocks; ++b)
    {
        const q6_k_blk* w = row + b;
        const q8_1_blk* bx = x + b * 8;
        const int vl = load_i32_b2(w->ql, iqs);
        const int vh = load_i32_b2(w->qh, qh_idx) >> vh_shift;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int u =
                reinterpret_cast<const int*>(bx[bq8_off + 2 * i].qs)[q8_sub];
            const float d8 = __low2float(bx[bq8_off + 2 * i].ds);
            const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            const int vi = ((vil | vih) + 0x60606060) ^ 0x80808080;
            sumf += d8 * (float) (LITOR_DP4A(vi, u, 0)
                                  * (int) w->scales[sc_off + 4 * i]);
        }
        acc += __half2float(w->d) * sumf;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ fn dot_q8_0_row(const q8_0_blk* __restrict__ row,
                                           const q8_1_blk* __restrict__ x,
                                           int n_blocks, int lane) -> float
{
    float acc = 0.0f;
    for (int b = lane >> 2; b < n_blocks; b += 8)
    {
        const q8_0_blk* w = row + b;
        const q8_1_blk* bx = x + b;
        const int sub = lane & 3;
        const int v0 = load_i32_b2(w->qs, sub * 2);
        const int v1 = load_i32_b2(w->qs, sub * 2 + 1);
        const int* q8 = reinterpret_cast<const int*>(bx->qs) + sub * 2;
        const int dot = LITOR_DP4A(v1, q8[1], LITOR_DP4A(v0, q8[0], 0));
        acc += __half2float(w->d) * __low2float(bx->ds) * (float) dot;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ fn dot_row_any(int type, const u8* row,
                                          const q8_1_blk* x, int n_in, int lane)
    -> float
{
    if (type == 12)
        return dot_q4_k_row(reinterpret_cast<const q4_k_blk*>(row), x,
                            n_in / 256, lane);
    if (type == 14)
        return dot_q6_k_row(reinterpret_cast<const q6_k_blk*>(row), x,
                            n_in / 256, lane);
    if (type == 13)
        return dot_q5_k_row(reinterpret_cast<const q5_k_blk*>(row), x,
                            n_in / 256, lane);
    return dot_q8_0_row(reinterpret_cast<const q8_0_blk*>(row), x, n_in / 32,
                        lane);
}

__device__ __forceinline__ fn row_bytes_dev(int type, int n_in) -> size_t
{
    if (type == 12)
        return (size_t) (n_in / 256) * 144;
    if (type == 14)
        return (size_t) (n_in / 256) * 210;
    if (type == 13)
        return (size_t) (n_in / 256) * 176;
    return (size_t) (n_in / 32) * 34;
}

__global__ fn moe_gate_up_swiglu_kernel(
    int g_type, int u_type, const u8* __restrict__ gate_exps, size_t g_stride,
    const u8* __restrict__ up_exps, size_t u_stride,
    const q8_1_blk* __restrict__ x_q8, const i32* __restrict__ ids,
    float* __restrict__ h_out, int n_in, int n_ff) -> void
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp;
    if (row >= n_ff)
        return;
    const int slot = blockIdx.y;
    const int e = ids[slot];
    const size_t grb = row_bytes_dev(g_type, n_in);
    const size_t urb = row_bytes_dev(u_type, n_in);
    const u8* gr = gate_exps + (size_t) e * g_stride + (size_t) row * grb;
    const u8* ur = up_exps + (size_t) e * u_stride + (size_t) row * urb;
    const float g = dot_row_any(g_type, gr, x_q8, n_in, lane);
    const float u = dot_row_any(u_type, ur, x_q8, n_in, lane);
    if (lane == 0)
        h_out[(size_t) slot * n_ff + row] = (g / (1.0f + __expf(-g))) * u;
}

__global__ fn moe_down_add_kernel(int d_type, const u8* __restrict__ down_exps,
                                  size_t d_stride,
                                  const q8_1_blk* __restrict__ h_q8,
                                  const i32* __restrict__ ids,
                                  const float* __restrict__ weights,
                                  float* __restrict__ residual, int n_ff,
                                  int n_used) -> void
{
    const int row = blockIdx.x;
    const int slot = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float sm[16];
    if (slot < n_used)
    {
        const int e = ids[slot];
        const size_t drb = row_bytes_dev(d_type, n_ff);
        const u8* dr = down_exps + (size_t) e * d_stride + (size_t) row * drb;
        const q8_1_blk* hx = h_q8 + (size_t) slot * (n_ff / 32);
        const float v = dot_row_any(d_type, dr, hx, n_ff, lane);
        if (lane == 0)
            sm[slot] = v * weights[slot];
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k)
            sum += sm[k];
        residual[row] += sum;
    }
}

__global__ fn add_kernel(float* __restrict__ dst, const float* __restrict__ src,
                         size_t n) -> void
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] += src[i];
}

__global__ fn silu_mul_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out, size_t n) -> void
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

__global__ fn gather_rows_kernel(const float* __restrict__ src,
                                 const i32* __restrict__ tok_ids,
                                 float* __restrict__ dst, int n_embd,
                                 int count) -> void
{
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < count && c < n_embd)
        dst[(size_t) r * n_embd + c] = src[(size_t) tok_ids[r] * n_embd + c];
}

__global__ fn scatter_weighted_add_kernel(const float* __restrict__ src,
                                          const i32* __restrict__ tok_ids,
                                          const float* __restrict__ weights,
                                          float* __restrict__ dst, int n_embd,
                                          int count) -> void
{
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < count && c < n_embd)
        atomicAdd(&dst[(size_t) tok_ids[r] * n_embd + c],
                  weights[r] * src[(size_t) r * n_embd + c]);
}

}

fn lfm2_embed_rows(int ggml_type, const void* table, size_t row_bytes,
                   const i32* tokens, int n_tok, int n_embd, float* out,
                   void* stream) -> void
{
    const int groups = n_embd / 32;
    const dim3 grid((groups + 63) / 64, (unsigned) n_tok);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* tbl = static_cast<const u8*>(table);
    switch (ggml_type)
    {
    case 0:
        embed_rows_kernel<0><<<grid, 64, 0, st>>>(tbl, row_bytes, tokens,
                                                  n_embd, out);
        break;
    case 1:
        embed_rows_kernel<1><<<grid, 64, 0, st>>>(tbl, row_bytes, tokens,
                                                  n_embd, out);
        break;
    case 8:
        embed_rows_kernel<8><<<grid, 64, 0, st>>>(tbl, row_bytes, tokens,
                                                  n_embd, out);
        break;
    case 12:
        embed_rows_kernel<12><<<grid, 64, 0, st>>>(tbl, row_bytes, tokens,
                                                   n_embd, out);
        break;
    case 13:
        embed_rows_kernel<13><<<grid, 64, 0, st>>>(tbl, row_bytes, tokens,
                                                   n_embd, out);
        break;
    case 14:
        embed_rows_kernel<14><<<grid, 64, 0, st>>>(tbl, row_bytes, tokens,
                                                   n_embd, out);
        break;
    case 30:
        embed_rows_kernel<30><<<grid, 64, 0, st>>>(tbl, row_bytes, tokens,
                                                   n_embd, out);
        break;
    default:
        throw std::runtime_error("lfm2_embed_rows: unsupported ggml type "
                                 + std::to_string(ggml_type));
    }
    check_cuda("lfm2_embed_rows");
}

fn lfm2_shortconv(const float* bcx, const float* conv_w, float* state,
                  const i32* pos, float* out, int n_embd, int l_cache,
                  int n_tok, void* stream) -> void
{
    const unsigned blocks = (unsigned) ((n_embd + 255) / 256);
    const auto st = static_cast<cudaStream_t>(stream);
    if (l_cache == 3)
        shortconv_l3_kernel<<<blocks, 256, 0, st>>>(bcx, conv_w, state, pos,
                                                    out, n_embd, n_tok);
    else
        shortconv_gen_kernel<<<blocks, 256, 0, st>>>(
            bcx, conv_w, state, pos, out, n_embd, l_cache, n_tok);
    check_cuda("lfm2_shortconv");
}

fn lfm2_qk_norm_rope_store(float* q, const float* k, const float* v,
                           const float* q_norm, const float* k_norm,
                           u16* k_cache, u16* v_cache, const i32* pos,
                           int n_head, int n_head_kv, int head_dim, float eps,
                           float freq_base, int n_tok, void* stream) -> void
{
    const unsigned blocks = (unsigned) (n_tok * (n_head + n_head_kv));
    qk_norm_rope_store_kernel<<<blocks, 32, 0,
                                static_cast<cudaStream_t>(stream)>>>(
        q, k, v, q_norm, k_norm, k_cache, v_cache, pos, n_head, n_head_kv,
        head_dim, eps, freq_base, n_tok);
    check_cuda("lfm2_qk_norm_rope_store");
}

fn lfm2_gqa_attn(const float* q, const u16* k_cache, const u16* v_cache,
                 const i32* pos, float* out, int n_head, int n_head_kv,
                 int head_dim, int n_tok, void* stream) -> void
{
    const unsigned blocks = (unsigned) (n_tok * n_head);
    const auto st = static_cast<cudaStream_t>(stream);
    if (head_dim == 64)
        gqa_attn_kernel<64><<<blocks, 256, 0, st>>>(q, k_cache, v_cache, pos,
                                                    out, n_head, n_head_kv,
                                                    n_tok);
    else if (head_dim == 128)
        gqa_attn_kernel<128><<<blocks, 256, 0, st>>>(q, k_cache, v_cache, pos,
                                                     out, n_head, n_head_kv,
                                                     n_tok);
    else
        throw std::runtime_error("lfm2_gqa_attn: unsupported head_dim "
                                 + std::to_string(head_dim));
    check_cuda("lfm2_gqa_attn");
}

fn lfm2_moe_route(const float* logits, const float* bias, i32* ids,
                  float* weights, int n_expert, int n_used, int n_tok,
                  void* stream) -> void
{
    moe_route_kernel<<<(unsigned) n_tok, 32, 0,
                       static_cast<cudaStream_t>(stream)>>>(
        logits, bias, ids, weights, n_expert, n_used, n_tok);
    check_cuda("lfm2_moe_route");
}

fn lfm2_moe_gate_up_swiglu(int g_type, int u_type, const void* gate_exps,
                           size_t g_stride, const void* up_exps,
                           size_t u_stride, const void* x_q8_1, const i32* ids,
                           float* h_out, int n_in, int n_ff, int n_used,
                           void* stream) -> void
{
    const dim3 grid((unsigned) ((n_ff + 1) / 2), (unsigned) n_used);
    moe_gate_up_swiglu_kernel<<<grid, 64, 0,
                                static_cast<cudaStream_t>(stream)>>>(
        g_type, u_type, static_cast<const u8*>(gate_exps), g_stride,
        static_cast<const u8*>(up_exps), u_stride,
        static_cast<const q8_1_blk*>(x_q8_1), ids, h_out, n_in, n_ff);
    check_cuda("lfm2_moe_gate_up_swiglu");
}

fn lfm2_moe_down_add(int d_type, const void* down_exps, size_t d_stride,
                     const void* h_q8_1, const i32* ids, const float* weights,
                     float* residual, int n_ff, int n_embd, int n_used,
                     void* stream) -> void
{
    moe_down_add_kernel<<<(unsigned) n_embd, (unsigned) (32 * n_used), 0,
                          static_cast<cudaStream_t>(stream)>>>(
        d_type, static_cast<const u8*>(down_exps), d_stride,
        static_cast<const q8_1_blk*>(h_q8_1), ids, weights, residual, n_ff,
        n_used);
    check_cuda("lfm2_moe_down_add");
}

fn lfm2_add(float* dst, const float* src, size_t n, void* stream) -> void
{
    add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0,
                 static_cast<cudaStream_t>(stream)>>>(dst, src, n);
    check_cuda("lfm2_add");
}

fn lfm2_silu_mul(const float* gate, const float* up, float* out, size_t n,
                 void* stream) -> void
{
    silu_mul_kernel<<<(unsigned) ((n + 255) / 256), 256, 0,
                      static_cast<cudaStream_t>(stream)>>>(gate, up, out, n);
    check_cuda("lfm2_silu_mul");
}

fn lfm2_gather_rows(const float* src, const i32* tok_ids, float* dst,
                    int n_embd, int count, void* stream) -> void
{
    if (count <= 0)
        return;
    const dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) count);
    gather_rows_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, tok_ids, dst, n_embd, count);
    check_cuda("lfm2_gather_rows");
}

fn lfm2_scatter_weighted_add(const float* src, const i32* tok_ids,
                             const float* weights, float* dst, int n_embd,
                             int count, void* stream) -> void
{
    if (count <= 0)
        return;
    const dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) count);
    scatter_weighted_add_kernel<<<grid, 256, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
        src, tok_ids, weights, dst, n_embd, count);
    check_cuda("lfm2_scatter_weighted_add");
}

}
