#pragma once

#define LITOR_Q81_FASTMATH_DIV \
    1

#include "litor/kernels/dp4a.hpp"
#include "litor/kernels/native_mmvq.hpp"
#include "litor/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "inkling_conv.h"
#include "litor/kernels/inkling.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace litor::kernels
{
    namespace
    {

        cx int block_threads = 256;
        cx int row_block = 128;

        cx int wide_row = 512;

        cx int attn_block = 128;

        cx int attn_chunks = 64;
        cx int attn_group = 4;
        cx int attn_rel = 32;
        cx int max_queries = 4;

        cx int mix_sums = ink_max_states * (1 + max_queries);

        cx int mix_block = 1024;

        cx int mix_threads = 640;
        cx int control_rank = 128;
        cx float mix_eps = 1e-6f;
        cx float neg_inf = -std::numeric_limits<float>::infinity();

        fn check(const char *what) -> void
        {
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess)
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
        }

        fn blocks(size_t n) -> unsigned
        {
            return (unsigned)((n + block_threads - 1) / block_threads);
        }

        __device__ __forceinline__ fn fast_expf(float x) -> float
        {
            return __expf(x);
        }

        __device__ __forceinline__ fn fast_tanhf(float x) -> float
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            float y;
            asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
            return y;
#else
            return tanhf(x);
#endif
        }

        __device__ __forceinline__ fn sigmoidf(float x) -> float
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            return 0.5f + 0.5f * fast_tanhf(0.5f * x);
#else
            return 1.0f / (1.0f + __expf(-x));
#endif
        }

        __device__ __forceinline__ fn block_fold(float a, float *part, bool max)
            -> float
        {
            for (int o = 16; o > 0; o >>= 1)
            {
                const float b = __shfl_xor_sync(0xffffffffu, a, o);
                a = max ? fmaxf(a, b) : a + b;
            }
            if ((threadIdx.x & 31) == 0)
                part[threadIdx.x >> 5] = a;
            __syncthreads();
            if (threadIdx.x < 32)
            {
                a = threadIdx.x < blockDim.x >> 5 ? part[threadIdx.x]
                                                  : (max ? neg_inf : 0.0f);
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float b = __shfl_xor_sync(0xffffffffu, a, o);
                    a = max ? fmaxf(a, b) : a + b;
                }
                if (threadIdx.x == 0)
                    part[32] = a;
            }
            __syncthreads();
            return part[32];
        }

        __global__ fn gemv_f32_kernel(const float *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ y, int n_in, int n_out,
                                      int n_tokens, int x_stride, int y_stride) -> void
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_out * n_tokens)
                return;
            const int t = i / n_out, o = i % n_out;
            const float *wr = w + (size_t)o * n_in;
            const float *xr = x + (size_t)t * x_stride;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int k = 0;
            for (; k + 4 <= n_in; k += 4)
            {
                a0 += wr[k] * xr[k];
                a1 += wr[k + 1] * xr[k + 1];
                a2 += wr[k + 2] * xr[k + 2];
                a3 += wr[k + 3] * xr[k + 3];
            }
            for (; k < n_in; ++k)
                a0 += wr[k] * xr[k];
            y[(size_t)t * y_stride + o] = (a0 + a1) + (a2 + a3);
        }

        __device__ __forceinline__ fn dot4(float4 a, float4 b) -> float
        {
            return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }

        __device__ __forceinline__ fn dot4_f16(int w0, int w1, float4 x) -> float
        {
            return __half2float(__ushort_as_half((unsigned short)w0)) * x.x + __half2float(__ushort_as_half((unsigned short)((unsigned)w0 >> 16))) * x.y + __half2float(__ushort_as_half((unsigned short)w1)) * x.z + __half2float(__ushort_as_half((unsigned short)((unsigned)w1 >> 16))) * x.w;
        }

        __global__ fn gemv_f32_wide_kernel(const float *__restrict__ w,
                                           const float *__restrict__ x,
                                           float *__restrict__ y, int n_in, int n_out,
                                           int x_stride, int y_stride) -> void
        {
            __shared__ float part[33];
            const int t = blockIdx.x / n_out, o = blockIdx.x % n_out;
            const float4 *wr = (const float4 *)(w + (size_t)o * n_in);
            const float4 *xr = (const float4 *)(x + (size_t)t * x_stride);
            float a = 0;
#pragma unroll 5
            for (int k = threadIdx.x; k < n_in / 4; k += row_block)
                a += dot4(wr[k], xr[k]);
            a = block_fold(a, part, false);
            if (threadIdx.x == 0)
                y[(size_t)t * y_stride + o] = a;
        }

        __global__ fn rms_norm_kernel(const float *__restrict__ x,
                                      const float *__restrict__ gamma, float *out,
                                      int n, int x_stride, int out_stride, float eps)
            -> void
        {
            __shared__ float part[33];
            const float *xr = x + (size_t)blockIdx.x * x_stride;
            float s = 0;
            for (int i = threadIdx.x; i < n; i += block_threads)
                s += xr[i] * xr[i];
            const float inv = 1.0f / sqrtf(block_fold(s, part, false) / n + eps);
            float *o = out + (size_t)blockIdx.x * out_stride;
            for (int i = threadIdx.x; i < n; i += block_threads)
                o[i] = xr[i] * inv * (gamma ? gamma[i] : 1.0f);
        }

        struct q81
        {
            __half2 ds;
            i8 qs[32];
        };

        __global__ fn rms_norm_q8_1_kernel(ink_norms r, int n, float eps,
                                           bool exact_sum) -> void
        {
            __shared__ float part[33];
            const int bi = blockIdx.y;
            const float *xp = bi == 0 ? r.x[0] : bi == 1 ? r.x[1]
                                                         : r.x[2];
            const float *gamma = bi == 0 ? r.gamma[0] : bi == 1 ? r.gamma[1]
                                                                : r.gamma[2];
            float *out = bi == 0 ? r.out[0] : bi == 1 ? r.out[1]
                                                      : r.out[2];
            q81 *q = (q81 *)(bi == 0 ? r.q[0] : bi == 1 ? r.q[1]
                                                        : r.q[2]);
            const float *xr = xp + (size_t)blockIdx.x * n;
            float s = 0;
            for (int i = threadIdx.x; i < n; i += block_threads)
                s += xr[i] * xr[i];
            const float inv = rsqrtf(block_fold(s, part, false) / n + eps);
            q81 *qr = q ? q + (size_t)blockIdx.x * (n / 32) : nullptr;
            for (int i = threadIdx.x; i < n; i += block_threads)
            {
                const float v = xr[i] * inv * (gamma ? gamma[i] : 1.0f);

                if (out)
                    out[(size_t)blockIdx.x * n + i] = v;
                if (!qr)
                    continue;
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float d = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                const i8 c = amax == 0.0f ? 0 : (i8)roundf(v * id);
                float sum = exact_sum ? (float)c : v;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                qr[i / 32].qs[i % 32] = c;
                if (i % 32 == 0)
                    qr[i / 32].ds = __halves2half2(
                        __float2half(d), __float2half(exact_sum ? d * sum : sum));
            }
        }

        __global__ fn rms_norm_q8_1_fast_kernel(ink_norms r, int n, float eps,
                                                bool exact_sum) -> void
        {
            __shared__ float part[32];
            const int tid = threadIdx.x, lane = tid % 32, bi = blockIdx.y;
            const float *xp = bi == 0 ? r.x[0] : bi == 1 ? r.x[1]
                                                         : r.x[2];
            const float *gamma = bi == 0 ? r.gamma[0] : bi == 1 ? r.gamma[1]
                                                                : r.gamma[2];
            float *outp = bi == 0 ? r.out[0] : bi == 1 ? r.out[1]
                                                       : r.out[2];
            void *qp = bi == 0 ? r.q[0] : bi == 1 ? r.q[1]
                                                  : r.q[2];
            const float4 v = ((const float4 *)(xp + (size_t)blockIdx.x * n))[tid];
            const float4 g = gamma ? ((const float4 *)gamma)[tid]
                                   : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            for (int o = 16; o > 0; o >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0)
                part[tid / 32] = s;
            __syncthreads();
            s = 0.0f;
            for (int w = 0; w < (int)blockDim.x / 32; ++w)
                s += part[w];
            const float inv = rsqrtf(s / n + eps);
            const float o[4] = {v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z,
                                v.w * inv * g.w};
            if (outp)
                ((float4 *)(outp + (size_t)blockIdx.x * n))[tid] =
                    make_float4(o[0], o[1], o[2], o[3]);
            if (!qp)
                return;
            float amax =
                fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
            for (int m = 1; m < 8; m <<= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
            i8 c[4];
            float sum = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                c[u] = amax == 0.0f ? 0 : (i8)roundf(o[u] * id);
                sum += exact_sum ? (float)c[u] : o[u];
            }
            for (int m = 1; m < 8; m <<= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, m);
            q81 *q = (q81 *)qp + (size_t)blockIdx.x * (n / 32) + tid / 8;
            *(char4 *)(q->qs + (tid % 8) * 4) = make_char4(c[0], c[1], c[2], c[3]);
            if (tid % 8 == 0)
                q->ds = __halves2half2(__float2half(d),
                                       __float2half(exact_sum ? d * sum : sum));
        }

        template <int nq, int max_s = ink_max_states, bool keep_reg = false>
        __device__ __forceinline__ fn mix_body(const ink_states &st,
                                               const float *__restrict__ query, int n_q,
                                               float *__restrict__ out, int n,
                                               int n_tokens, const ink_residual &res,
                                               int t) -> void
        {
            __shared__ float part[mix_block / 32][max_s * (1 + nq)],
            total[max_s * (1 + nq)], inv[max_s];
            __shared__ float wgt[nq][max_s];

            cx int per = 1 + nq;

            if (res.a)
            {
                const int p0 = res.pos[0];
                for (int i = threadIdx.x; i < n / 4; i += blockDim.x)
                {
                    ink_residual_in in[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        in[u] = ink_residual_load(res, 4 * i + u, n, p0);
                    const float4 a4 = ((const float4 *)res.a)[i];
                    const float av[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        ink_residual_store(res, in[u], av[u], 4 * i + u, n, p0);
                }
            }
            float a[max_s][1 + nq];
#pragma unroll
            for (int s = 0; s < max_s; ++s)
#pragma unroll
                for (int j = 0; j <= nq; ++j)
                    a[s][j] = 0.0f;

            const bool one = keep_reg && n / 4 <= (int)blockDim.x;
            float4 keep[keep_reg ? max_s : 1];
            for (int i = threadIdx.x; i < n / 4; i += blockDim.x)
            {
                float4 q[nq];
#pragma unroll
                for (int j = 0; j < nq; ++j)
                    q[j] = ((const float4 *)(query + (size_t)j * n))[i];
#pragma unroll
                for (int s = 0; s < max_s; ++s)
                {
                    if (s >= st.n)
                        continue;
                    const float4 v = ((const float4 *)(st.p[s] + (size_t)t * n))[i];
                    if cx (keep_reg)
                        if (one)
                            keep[s] = v;
                    a[s][0] += dot4(v, v);
#pragma unroll
                    for (int j = 0; j < nq; ++j)
                        a[s][1 + j] += dot4(v, q[j]);
                }
            }
#pragma unroll
            for (int s = 0; s < max_s; ++s)
#pragma unroll
                for (int j = 0; j <= nq; ++j)
                {
                    if (s >= st.n)
                        continue;
                    float v = a[s][j];
                    for (int o = 16; o > 0; o >>= 1)
                        v += __shfl_xor_sync(0xffffffffu, v, o);
                    if ((threadIdx.x & 31) == 0)
                        part[threadIdx.x >> 5][s * per + j] = v;
                }
            __syncthreads();
            if ((int)threadIdx.x < st.n * per)
            {
                float sum = 0.0f;
                for (int w = 0; w < (int)blockDim.x / 32; ++w)
                    sum += part[w][threadIdx.x];
                total[threadIdx.x] = sum;
                if (threadIdx.x % per == 0)
                    inv[threadIdx.x / per] = rsqrtf(sum / n + mix_eps);
            }
            __syncthreads();
            if ((int)threadIdx.x < nq)
            {
                const int j = threadIdx.x;
                float m = neg_inf, sum = 0.0f;
                const float rsn = rsqrtf((float)n);
                for (int s = 0; s < st.n; ++s)
                {
                    wgt[j][s] = total[s * per + 1 + j] * inv[s] * rsn;
                    m = fmaxf(m, wgt[j][s]);
                }
                for (int s = 0; s < st.n; ++s)
                    sum += wgt[j][s] = fast_expf(wgt[j][s] - m);
                const float isum = 1.0f / sum;

                for (int s = 0; s < st.n; ++s)
                    wgt[j][s] *= inv[s] * isum;
            }
            __syncthreads();
            for (int i = threadIdx.x; i < n / 4; i += blockDim.x)
            {
                float4 o[nq];
#pragma unroll
                for (int j = 0; j < nq; ++j)
                    o[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int s = 0; s < max_s; ++s)
                {
                    if (s >= st.n)
                        continue;
                    float4 v;
                    if cx (keep_reg)
                        v = one ? keep[s]
                                : ((const float4 *)(st.p[s] + (size_t)t * n))[i];
                    else
                        v = ((const float4 *)(st.p[s] + (size_t)t * n))[i];
#pragma unroll
                    for (int j = 0; j < nq; ++j)
                    {
                        const float w = wgt[j][s];
                        o[j].x += w * v.x, o[j].y += w * v.y, o[j].z += w * v.z,
                        o[j].w += w * v.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < nq; ++j)
                    ((float4 *)(out + ((size_t)j * n_tokens + t) * n))[i] = o[j];
            }
        }

        template <int nq, int max_s, bool keep_reg>
        __global__ fn __launch_bounds__(mix_threads)
            mix_kernel(ink_states st, const float *__restrict__ query, int n_q,
                       float *__restrict__ out, int n, int n_tokens, ink_residual res,
                       size_t q_stride, size_t o_stride) -> void
        {
            mix_body<nq, max_s, keep_reg>(st, query + blockIdx.y * q_stride, n_q,
                                          out + blockIdx.y * o_stride, n, n_tokens, res,
                                          blockIdx.x);
        }

        template <int nq, int max_s, bool keep_reg>
        __global__ fn __launch_bounds__(mix_threads)
            mix_norm_q8_1_kernel(ink_states st, const float *__restrict__ query,
                                 ink_norms norms, int n, float eps, bool exact_sum,
                                 ink_residual res) -> void
        {
            __shared__ float part[mix_block / 32][max_s * (1 + nq)],
            total[max_s * (1 + nq)], inv[max_s];
            __shared__ float wgt[nq][max_s];
            __shared__ float npart[mix_block / 32][nq], ninv[nq];
            cx int per = 1 + nq;
            const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
            if (res.a)
            {
                const int p0 = res.pos[0];
                ink_residual_in in[4];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    in[u] = ink_residual_load(res, 4 * tid + u, n, p0);
                const float4 a4 = ((const float4 *)res.a)[tid];
                const float av[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    ink_residual_store(res, in[u], av[u], 4 * tid + u, n, p0);
            }
            float a[max_s][1 + nq];
#pragma unroll
            for (int s = 0; s < max_s; ++s)
#pragma unroll
                for (int j = 0; j <= nq; ++j)
                    a[s][j] = 0.0f;
            float4 keep[keep_reg ? max_s : 1];
            {
                float4 q[nq];
#pragma unroll
                for (int j = 0; j < nq; ++j)
                    q[j] = ((const float4 *)(query + (size_t)j * n))[tid];
#pragma unroll
                for (int s = 0; s < max_s; ++s)
                {
                    if (s >= st.n)
                        continue;
                    const float4 v = ((const float4 *)st.p[s])[tid];
                    if cx (keep_reg)
                        keep[s] = v;
                    a[s][0] = dot4(v, v);
#pragma unroll
                    for (int j = 0; j < nq; ++j)
                        a[s][1 + j] = dot4(v, q[j]);
                }
            }
#pragma unroll
            for (int s = 0; s < max_s; ++s)
#pragma unroll
                for (int j = 0; j <= nq; ++j)
                {
                    if (s >= st.n)
                        continue;
                    float v = a[s][j];
                    for (int o = 16; o > 0; o >>= 1)
                        v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (lane == 0)
                        part[warp][s * per + j] = v;
                }
            __syncthreads();
            if (tid < st.n * per)
            {
                float sum = 0.0f;
                for (int w = 0; w < (int)blockDim.x / 32; ++w)
                    sum += part[w][tid];
                total[tid] = sum;
                if (tid % per == 0)
                    inv[tid / per] = rsqrtf(sum / n + mix_eps);
            }
            __syncthreads();
            if (tid < nq)
            {
                const int j = tid;
                float m = neg_inf, sum = 0.0f;
                const float rsn = rsqrtf((float)n);
                for (int s = 0; s < st.n; ++s)
                {
                    wgt[j][s] = total[s * per + 1 + j] * inv[s] * rsn;
                    m = fmaxf(m, wgt[j][s]);
                }
                for (int s = 0; s < st.n; ++s)
                    sum += wgt[j][s] = fast_expf(wgt[j][s] - m);
                const float isum = 1.0f / sum;
                for (int s = 0; s < st.n; ++s)
                    wgt[j][s] *= inv[s] * isum;
            }
            __syncthreads();
            float4 o[nq];
#pragma unroll
            for (int j = 0; j < nq; ++j)
                o[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < max_s; ++s)
            {
                if (s >= st.n)
                    continue;
                float4 v;
                if cx (keep_reg)
                    v = keep[s];
                else
                    v = ((const float4 *)st.p[s])[tid];
#pragma unroll
                for (int j = 0; j < nq; ++j)
                {
                    const float w = wgt[j][s];
                    o[j].x += w * v.x, o[j].y += w * v.y, o[j].z += w * v.z,
                    o[j].w += w * v.w;
                }
            }
#pragma unroll
            for (int j = 0; j < nq; ++j)
            {
                float ss = dot4(o[j], o[j]);
                for (int off = 16; off > 0; off >>= 1)
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                if (lane == 0)
                    npart[warp][j] = ss;
            }
            __syncthreads();
            if (tid < nq)
            {
                float ss = 0.0f;
                for (int w = 0; w < (int)blockDim.x / 32; ++w)
                    ss += npart[w][tid];
                ninv[tid] = rsqrtf(ss / n + eps);
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < nq; ++j)
            {
                const float4 g = norms.gamma[j] ? ((const float4 *)norms.gamma[j])[tid]
                                                : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float nv = ninv[j];
                const float outv[4] = {o[j].x * nv * g.x, o[j].y * nv * g.y,
                                       o[j].z * nv * g.z, o[j].w * nv * g.w};
                if (norms.out[j])
                    ((float4 *)norms.out[j])[tid] =
                        make_float4(outv[0], outv[1], outv[2], outv[3]);
                if (!norms.q[j])
                    continue;
                float amax = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])),
                                   fmaxf(fabsf(outv[2]), fabsf(outv[3])));
                for (int m = 1; m < 8; m <<= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                const float d = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                i8 c[4];
                float sum = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    c[u] = amax == 0.0f ? 0 : (i8)roundf(outv[u] * id);
                    sum += exact_sum ? (float)c[u] : outv[u];
                }
                for (int m = 1; m < 8; m <<= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, m);
                q81 *q = (q81 *)norms.q[j] + (tid >> 3);
                *(char4 *)(q->qs + (tid & 7) * 4) = make_char4(c[0], c[1], c[2], c[3]);
                if ((tid & 7) == 0)
                    q->ds = __halves2half2(__float2half(d),
                                           __float2half(exact_sum ? d * sum : sum));
            }
        }

        __global__ fn to_f16_kernel(const float *__restrict__ src,
                                    __half *__restrict__ dst, size_t n) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                dst[i] = __float2half(src[i]);
        }

        __global__ fn to_f16_vec4_kernel(const float4 *__restrict__ src,
                                         uint2 *__restrict__ dst, size_t n4) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n4)
                return;
            const float4 v = src[i];
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            dst[i] = make_uint2(*(const u32 *)&h0, *(const u32 *)&h1);
        }

        __global__ fn from_f16_kernel(const __half *__restrict__ src,
                                      float *__restrict__ dst, size_t n) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                dst[i] = __half2float(src[i]);
        }

        __global__ fn from_f16_vec4_kernel(const uint2 *__restrict__ src,
                                           float4 *__restrict__ dst, size_t n4) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n4)
                return;
            const uint2 h = src[i];
            const float2 f0 = __half22float2(*(const __half2 *)&h.x);
            const float2 f1 = __half22float2(*(const __half2 *)&h.y);
            dst[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }

        __global__ fn control_h_kernel(ink_controls c, float *__restrict__ h, int n,
                                       int rank, int n_tokens) -> void
        {
            __shared__ float part[row_block / 32][4];
            const int m = blockIdx.x / (n_tokens * rank),
                      t = blockIdx.x / rank % n_tokens, r = blockIdx.x % rank;
            const float4 *cur = (const float4 *)(c.cur[m] + (size_t)t * n);
            const float4 *msg = (const float4 *)(c.message[m] + (size_t)t * n);

            const int2 *d =
                (const int2 *)((const __half *)c.down[m] + (size_t)r * 2 * n);

            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 5
            for (int i = threadIdx.x; i < n / 4; i += row_block)
            {
                const float4 x = cur[i], y = msg[i];
                const int2 dx = d[i], dy = d[n / 4 + i];
                a[0] += dot4(x, x);
                a[1] += dot4(y, y);
                a[2] += dot4_f16(dx.x, dx.y, x);
                a[3] += dot4_f16(dy.x, dy.y, y);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                for (int o = 16; o > 0; o >>= 1)
                    a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
                if ((threadIdx.x & 31) == 0)
                    part[threadIdx.x >> 5][j] = a[j];
            }
            __syncthreads();
            if (threadIdx.x != 0)
                return;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                a[j] = 0.0f;
                for (int w = 0; w < row_block / 32; ++w)
                    a[j] += part[w][j];
            }
            h[blockIdx.x] =
                a[2] * rsqrtf(a[0] / n + mix_eps) + a[3] * rsqrtf(a[1] / n + mix_eps);
        }

        __device__ __forceinline__ fn dot4_i8(int w, float4 x) -> float
        {
            return (float)(i8)w * x.x + (float)(i8)(w >> 8) * x.y + (float)(i8)(w >> 16) * x.z + (float)(i8)(w >> 24) * x.w;
        }

        cx int ctrl8_tokens = 8;

        __global__ fn control_h8_kernel(ink_controls c, float *__restrict__ h, int n,
                                        int rank, int n_tokens) -> void
        {
            __shared__ float part[row_block / 32][4];
            const int m = blockIdx.x / (n_tokens * rank),
                      t = blockIdx.x / rank % n_tokens, r = blockIdx.x % rank;
            const float4 *cur = (const float4 *)(c.cur[m] + (size_t)t * n);
            const float4 *msg = (const float4 *)(c.message[m] + (size_t)t * n);
            const i8 *q = (const i8 *)c.down8[m];
            const int *d = (const int *)(q + (size_t)r * 2 * n);
            const __half *sc =
                (const __half *)(q + (size_t)rank * 2 * n) + (size_t)r * (2 * n / 32);

            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 5
            for (int i = threadIdx.x; i < n / 4; i += row_block)
            {
                const float4 x = cur[i], y = msg[i];
                const int dx = d[i], dy = d[n / 4 + i];
                a[0] += dot4(x, x);
                a[1] += dot4(y, y);
                a[2] += __half2float(sc[i / 8]) * dot4_i8(dx, x);
                a[3] += __half2float(sc[n / 32 + i / 8]) * dot4_i8(dy, y);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                for (int o = 16; o > 0; o >>= 1)
                    a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
                if ((threadIdx.x & 31) == 0)
                    part[threadIdx.x >> 5][j] = a[j];
            }
            __syncthreads();
            if (threadIdx.x != 0)
                return;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                a[j] = 0.0f;
                for (int w = 0; w < row_block / 32; ++w)
                    a[j] += part[w][j];
            }
            h[blockIdx.x] =
                a[2] * rsqrtf(a[0] / n + mix_eps) + a[3] * rsqrtf(a[1] / n + mix_eps);
        }

        __global__ fn __launch_bounds__(256)
            control_h8_dp4a_kernel(ink_controls c, float *__restrict__ h, int n,
                                   int rank) -> void
        {
            __shared__ int4 s_c0[128], s_c1[128], s_m0[128], s_m1[128];
            __shared__ float s_cd[128], s_md[128], part[33];
            const int blocks_per = rank / 8;
            const int m = blockIdx.x / blocks_per, r0 = (blockIdx.x % blocks_per) * 8;
            const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31,
                      n_grp = n >> 5;
            const float4 *cur4 = (const float4 *)c.cur[m];
            const float4 *msg4 = (const float4 *)c.message[m];
            float ssc = 0.0f, ssm = 0.0f;
            for (int k = tid; k < n / 4; k += 256)
            {
                const float4 x = cur4[k], y = msg4[k];
                ssc += dot4(x, x);
                ssm += dot4(y, y);
            }
            const float ic = rsqrtf(block_fold(ssc, part, false) / n + mix_eps);
            const float im = rsqrtf(block_fold(ssm, part, false) / n + mix_eps);
            const float *cf = c.cur[m];
            const float *mf = c.message[m];
            for (int g = warp; g < n_grp; g += 8)
            {
                const int i = g * 32 + lane;
                const float vc = cf[i], vm = mf[i];
                float ac = fabsf(vc), am = fabsf(vm);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                {
                    ac = fmaxf(ac, __shfl_xor_sync(0xffffffffu, ac, o));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                }
                const i8 qc = ac > 0.0f ? (i8)__float2int_rn(vc * (127.0f / ac)) : 0;
                const i8 qm = am > 0.0f ? (i8)__float2int_rn(vm * (127.0f / am)) : 0;
                ((i8 *)(lane < 16 ? &s_c0[g] : &s_c1[g]))[lane & 15] = qc;
                ((i8 *)(lane < 16 ? &s_m0[g] : &s_m1[g]))[lane & 15] = qm;
                if (lane == 0)
                {
                    s_cd[g] = ac * (1.0f / 127.0f) * ic;
                    s_md[g] = am * (1.0f / 127.0f) * im;
                }
            }
            __syncthreads();
            const int r = r0 + warp;
            const i8 *q = (const i8 *)c.down8[m];
            const int4 *dc = (const int4 *)(q + (size_t)r * 2 * n);
            const int4 *dm = (const int4 *)(q + (size_t)r * 2 * n + n);
            const __half *sc =
                (const __half *)(q + (size_t)rank * 2 * n) + (size_t)r * (2 * n_grp);
            float acc = 0.0f;
            for (int g = lane; g < n_grp; g += 32)
            {
                const int4 w0 = dc[2 * g], w1 = dc[2 * g + 1];
                const int4 c0 = s_c0[g], c1 = s_c1[g];
                int d = LITOR_DP4A(w0.x, c0.x, 0);
                d = LITOR_DP4A(w0.y, c0.y, d);
                d = LITOR_DP4A(w0.z, c0.z, d);
                d = LITOR_DP4A(w0.w, c0.w, d);
                d = LITOR_DP4A(w1.x, c1.x, d);
                d = LITOR_DP4A(w1.y, c1.y, d);
                d = LITOR_DP4A(w1.z, c1.z, d);
                d = LITOR_DP4A(w1.w, c1.w, d);
                acc += (__half2float(sc[g]) * s_cd[g]) * (float)d;

                const int4 u0 = dm[2 * g], u1 = dm[2 * g + 1];
                const int4 m0 = s_m0[g], m1 = s_m1[g];
                int e = LITOR_DP4A(u0.x, m0.x, 0);
                e = LITOR_DP4A(u0.y, m0.y, e);
                e = LITOR_DP4A(u0.z, m0.z, e);
                e = LITOR_DP4A(u0.w, m0.w, e);
                e = LITOR_DP4A(u1.x, m1.x, e);
                e = LITOR_DP4A(u1.y, m1.y, e);
                e = LITOR_DP4A(u1.z, m1.z, e);
                e = LITOR_DP4A(u1.w, m1.w, e);
                acc += (__half2float(sc[n_grp + g]) * s_md[g]) * (float)e;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0)
                h[m * rank + r] = acc;
        }

        cx int apply_lanes = 8;
        __global__ fn control_apply8_kernel(ink_controls c, const float *__restrict__ h,
                                            int n, int rank, int n_tokens) -> void
        {
            __shared__ float4 s_h[ink_max_controls][control_rank / 4];
            for (int k = threadIdx.x; k < c.n * n_tokens * rank / 4; k += blockDim.x)

                s_h[k / (n_tokens * rank / 4)][k % (n_tokens * rank / 4)] =
                    ((const float4 *)h)[k];
            __syncthreads();
            const int o = (blockIdx.x * blockDim.x + threadIdx.x) / apply_lanes,
                      l = threadIdx.x % apply_lanes;
            const bool live = o < c.n * n;
            const int m = live ? o / n : 0, i = live ? o % n : 0;
            float ga = 0.0f, fa = 0.0f;
            if (live)
            {
                const int4 gv =
                    ((const int4 *)((const __half *)c.gain[m] + (size_t)i * rank))[l];
                const int4 fv = ((const int4 *)((const __half *)c.forget[m] + (size_t)i * rank))[l];
                ga = dot4_f16(gv.x, gv.y, s_h[m][2 * l]) + dot4_f16(gv.z, gv.w, s_h[m][2 * l + 1]);
                fa = dot4_f16(fv.x, fv.y, s_h[m][2 * l]) + dot4_f16(fv.z, fv.w, s_h[m][2 * l + 1]);
            }
            for (int s = 1; s < apply_lanes; s <<= 1)
            {
                ga += __shfl_xor_sync(0xffffffffu, ga, s);
                fa += __shfl_xor_sync(0xffffffffu, fa, s);
            }
            if (live && l == 0)
                c.out[m][i] = (1.0f - fast_tanhf(fa)) * c.cur[m][i] + fast_tanhf(ga) * c.message[m][i];
        }

        __global__ fn control_apply8q_kernel(ink_controls c,
                                             const float *__restrict__ h, int n,
                                             int rank, int n_tokens) -> void
        {
            __shared__ float4 s_h[ink_max_controls * ctrl8_tokens][control_rank / 4];
            for (int k = threadIdx.x; k < c.n * n_tokens * rank / 4; k += blockDim.x)
                s_h[k / (rank / 4)][k % (rank / 4)] = ((const float4 *)h)[k];
            __syncthreads();
            const int o = (blockIdx.x * blockDim.x + threadIdx.x) / apply_lanes,
                      l = threadIdx.x % apply_lanes;
            const bool live = o < c.n * n_tokens * n;
            const int m = live ? o / (n_tokens * n) : 0,
                      tt = live ? o / n % n_tokens : 0, i = live ? o % n : 0;
            const int mt = m * n_tokens + tt;
            const size_t at = (size_t)tt * n + i;
            float ga = 0.0f, fa = 0.0f;
            if (live)
            {
                const i8 *g8 = (const i8 *)c.gain8[m];
                const i8 *f8 = (const i8 *)c.forget8[m];
                const int2 gv = ((const int2 *)(g8 + (size_t)i * rank))[l];
                const int2 fv = ((const int2 *)(f8 + (size_t)i * rank))[l];
                const float gs =
                    __half2float(((const __half *)(g8 + (size_t)n * rank))[i]);
                const float fs =
                    __half2float(((const __half *)(f8 + (size_t)n * rank))[i]);
                ga = gs * (dot4_i8(gv.x, s_h[mt][2 * l]) + dot4_i8(gv.y, s_h[mt][2 * l + 1]));
                fa = fs * (dot4_i8(fv.x, s_h[mt][2 * l]) + dot4_i8(fv.y, s_h[mt][2 * l + 1]));
            }
            for (int s = 1; s < apply_lanes; s <<= 1)
            {
                ga += __shfl_xor_sync(0xffffffffu, ga, s);
                fa += __shfl_xor_sync(0xffffffffu, fa, s);
            }
            if (live && l == 0)
                c.out[m][at] = (1.0f - fast_tanhf(fa)) * c.cur[m][at] + fast_tanhf(ga) * c.message[m][at];
        }

        __global__ fn __launch_bounds__(block_threads)
            control_apply8q_dp4a_kernel(ink_controls c, const float *__restrict__ h,
                                        int n) -> void
        {
            __shared__ int2 s_hq[ink_max_controls][8];
            __shared__ float s_hd[ink_max_controls][2];
            const int tid = threadIdx.x, lane = tid & 31;
            if (tid < c.n * 64)
            {
                const int cm = tid >> 6, cg = (tid >> 5) & 1;
                const float hv = h[tid];
                float amax = fabsf(hv);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float d = amax * (1.0f / 127.0f);
                const i8 q = amax > 0.0f ? (i8)__float2int_rn(hv * (127.0f / amax)) : 0;
                ((i8 *)s_hq[cm])[tid & 63] = q;
                if (lane == 0)
                    s_hd[cm][cg] = d;
            }
            __syncthreads();
            const int o = (blockIdx.x * blockDim.x + tid) >> 3, l = tid & 7;
            const bool live = o < c.n * n;
            const int m = live ? o / n : 0, i = live ? o % n : 0;
            float ga = 0.0f, fa = 0.0f;
            if (live)
            {
                const i8 *g8 = (const i8 *)c.gain8[m];
                const i8 *f8 = (const i8 *)c.forget8[m];
                const int2 gv = ((const int2 *)(g8 + (size_t)i * 64))[l];
                const int2 fv = ((const int2 *)(f8 + (size_t)i * 64))[l];
                const int2 hq = s_hq[m][l];
                const float hd = s_hd[m][l >> 2];
                int gd = LITOR_DP4A(gv.x, hq.x, 0);
                gd = LITOR_DP4A(gv.y, hq.y, gd);
                int fd = LITOR_DP4A(fv.x, hq.x, 0);
                fd = LITOR_DP4A(fv.y, hq.y, fd);
                ga = hd * (float)gd;
                fa = hd * (float)fd;
            }
            ga += __shfl_xor_sync(0xffffffffu, ga, 1);
            ga += __shfl_xor_sync(0xffffffffu, ga, 2);
            ga += __shfl_xor_sync(0xffffffffu, ga, 4);
            fa += __shfl_xor_sync(0xffffffffu, fa, 1);
            fa += __shfl_xor_sync(0xffffffffu, fa, 2);
            fa += __shfl_xor_sync(0xffffffffu, fa, 4);
            if (live && l == 0)
            {
                const float gs = __half2float(
                    ((const __half *)((const i8 *)c.gain8[m] + (size_t)n * 64))[i]);
                const float fs = __half2float(
                    ((const __half *)((const i8 *)c.forget8[m] + (size_t)n * 64))[i]);
                c.out[m][i] = (1.0f - fast_tanhf(fa * fs)) * c.cur[m][i] + fast_tanhf(ga * gs) * c.message[m][i];
            }
        }

        __global__ fn quantize_i8_kernel(const __half *__restrict__ x,
                                         i8 *__restrict__ q, __half *__restrict__ sc,
                                         int rows, int cols, int group) -> void
        {
            const int gi = blockIdx.x * blockDim.x + threadIdx.x, per = cols / group;
            if (gi >= rows * per)
                return;
            const __half *v = x + (size_t)gi * group;
            float amax = 0.0f;
            for (int i = 0; i < group; ++i)
                amax = fmaxf(amax, fabsf(__half2float(v[i])));
            const float s = amax / 127.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
            for (int i = 0; i < group; ++i)
                q[(size_t)gi * group + i] =
                    (i8)__float2int_rn(__half2float(v[i]) * is);
            sc[gi] = __float2half(s);
        }

        cx int ct = 16;
        cx int ctrl_tokens = 8;
        cx int ck = 64;

        __global__ fn __launch_bounds__(block_threads)
            control_h_multi_kernel(ink_controls c, float *__restrict__ h, int n,
                                   int rank, int n_tokens) -> void
        {
            __shared__ float s_x[2][ct][ck + 1], s_d[2][64][ck + 1];
            const int tiles = (n_tokens + ct - 1) / ct, m = blockIdx.x / tiles,
                      t0 = blockIdx.x % tiles * ct;
            const int tt = threadIdx.x / 16, rg = threadIdx.x % 16, t = t0 + tt;

            float acc[2][4] = {}, ss = 0.0f;
            for (int k0 = 0; k0 < n; k0 += ck)
            {
                for (int i = threadIdx.x; i < 2 * ct * ck; i += block_threads)
                {
                    const int part = i / (ct * ck), r = i / ck % ct, k = i % ck,
                              tk = t0 + r;
                    const float *src = part ? c.message[m] : c.cur[m];
                    s_x[part][r][k] =
                        tk < n_tokens ? src[(size_t)tk * n + k0 + k] : 0.0f;
                }
                for (int i = threadIdx.x; i < 2 * 64 * ck; i += block_threads)
                {
                    const int part = i / (64 * ck), r = i / ck % 64, k = i % ck;
                    s_d[part][r][k] = __half2float((
                        (const __half *)c
                            .down[m])[(size_t)r * 2 * n + (size_t)part * n + k0 + k]);
                }
                __syncthreads();
#pragma unroll 4
                for (int k = 0; k < ck; ++k)
                {
                    const float x0 = s_x[0][tt][k], x1 = s_x[1][tt][k];
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                    {
                        acc[0][u] += s_d[0][4 * rg + u][k] * x0;
                        acc[1][u] += s_d[1][4 * rg + u][k] * x1;
                    }
                    if (rg < 2)
                        ss += (rg ? x1 : x0) * (rg ? x1 : x0);
                }
                __syncthreads();
            }
            __shared__ float s_ss[ct][2];
            if (rg < 2)
                s_ss[tt][rg] = ss;
            __syncthreads();
            if (t >= n_tokens)
                return;
            const float ic = rsqrtf(s_ss[tt][0] / n + mix_eps),
                        im = rsqrtf(s_ss[tt][1] / n + mix_eps);
#pragma unroll
            for (int u = 0; u < 4; ++u)
                h[((size_t)m * n_tokens + t) * rank + 4 * rg + u] =
                    acc[0][u] * ic + acc[1][u] * im;
        }

        __global__ fn __launch_bounds__(block_threads)
            control_apply_multi_kernel(ink_controls c, const float *__restrict__ h,
                                       int n, int rank, int n_tokens) -> void
        {
            __shared__ float s_g[64][64 + 1], s_f[64][64 + 1], s_hh[ct][64];
            const int tiles = (n_tokens + ct - 1) / ct, per = n / 64;
            const int m = blockIdx.x / (tiles * per),
                      t0 = blockIdx.x / per % tiles * ct, i0 = blockIdx.x % per * 64;
            for (int i = threadIdx.x; i < 64 * 64; i += block_threads)
            {
                const int r = i / 64, k = i % 64;
                s_g[r][k] = __half2float(
                    ((const __half *)c.gain[m])[(size_t)(i0 + r) * rank + k]);
                s_f[r][k] = __half2float(
                    ((const __half *)c.forget[m])[(size_t)(i0 + r) * rank + k]);
            }
            for (int i = threadIdx.x; i < ct * 64; i += block_threads)
            {
                const int r = i / 64, tk = t0 + r;
                s_hh[r][i % 64] = tk < n_tokens
                                      ? h[((size_t)m * n_tokens + tk) * rank + i % 64]
                                      : 0.0f;
            }
            __syncthreads();
            const int o = threadIdx.x % 64, tg = threadIdx.x / 64;
            float ga[4] = {}, fa[4] = {};
#pragma unroll 8
            for (int k = 0; k < 64; ++k)
            {
                const float g = s_g[o][k], f = s_f[o][k];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    ga[u] += g * s_hh[4 * tg + u][k];
                    fa[u] += f * s_hh[4 * tg + u][k];
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                const int t = t0 + 4 * tg + u;
                if (t >= n_tokens)
                    continue;
                const size_t ti = (size_t)t * n + i0 + o;
                c.out[m][ti] = (1.0f - fast_tanhf(fa[u])) * c.cur[m][ti] + fast_tanhf(ga[u]) * c.message[m][ti];
            }
        }

        __global__ fn control_apply_kernel(ink_controls c, const float *__restrict__ h,
                                           int n, int rank, int n_tokens) -> void
        {
            __shared__ float4 s_h[control_rank / 4];

            const int per = (n + block_threads - 1) / block_threads;
            const int mt = blockIdx.x / per, m = mt / n_tokens,
                      i = blockIdx.x % per * block_threads + threadIdx.x;
            if ((int)threadIdx.x < rank / 4)
                s_h[threadIdx.x] =
                    ((const float4 *)(h + (size_t)mt * rank))[threadIdx.x];
            __syncthreads();
            if (i >= n)
                return;
            const int4 *g =
                (const int4 *)((const __half *)c.gain[m] + (size_t)i * rank);
            const int4 *f =
                (const int4 *)((const __half *)c.forget[m] + (size_t)i * rank);
            float ga = 0, fa = 0;
#pragma unroll 8
            for (int r = 0; r < rank / 8; ++r)
            {
                const int4 gv = g[r], fv = f[r];
                ga += dot4_f16(gv.x, gv.y, s_h[2 * r]) + dot4_f16(gv.z, gv.w, s_h[2 * r + 1]);
                fa += dot4_f16(fv.x, fv.y, s_h[2 * r]) + dot4_f16(fv.z, fv.w, s_h[2 * r + 1]);
            }
            const size_t ti = (size_t)(mt % n_tokens) * n + i;
            c.out[m][ti] =
                (1.0f - tanhf(fa)) * c.cur[m][ti] + tanhf(ga) * c.message[m][ti];
        }

        __global__ fn conv_kernel(const float *x, float *__restrict__ ring,
                                  const i32 *__restrict__ pos,
                                  const float *__restrict__ w,
                                  const float *__restrict__ taps, float *out,
                                  int channels, int heads, int n_tokens) -> void
        {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= channels)
                return;
            const float scale = 1.0f / sqrtf((taps ? 2.0f : 1.0f) * 4.0f + 1.0f);
            const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2],
                        w3 = w[4 * c + 3];
            const int h = c / (channels / heads), p0 = pos[0];

            auto before = [&](int back)
            {
                return p0 >= back
                           ? ring[(size_t)((p0 - back) % ink_conv_ring) * channels + c]
                           : 0.0f;
            };
            float s0 = before(3), s1 = before(2), s2 = before(1);
            for (int t = 0; t < n_tokens; ++t)
            {
                const float xt = x[(size_t)t * channels + c];
                float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
                if (taps)
                {
                    const float *tp = taps + ((size_t)t * heads + h) * 4;
                    conv += tp[0] * xt + tp[1] * s2 + tp[2] * s1 + tp[3] * s0;
                }
                out[(size_t)t * channels + c] = (xt + conv) * scale;
                ring[(size_t)((p0 + t) % ink_conv_ring) * channels + c] = xt;
                s0 = s1;
                s1 = s2;
                s2 = xt;
            }
        }

        __global__ fn conv_tokens_kernel(const float *__restrict__ x,
                                         const float *__restrict__ ring,
                                         const i32 *__restrict__ pos,
                                         const float *__restrict__ w,
                                         const float *__restrict__ taps,
                                         float *__restrict__ out, int channels,
                                         int heads, int n_tokens) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= (size_t)n_tokens * channels)
                return;
            const int t = (int)(i / channels), c = (int)(i % channels), p0 = pos[0],
                      h = c / (channels / heads);
            auto in = [&](int back)
            {
                if (back <= t)
                    return x[(size_t)(t - back) * channels + c];
                const int p = p0 + t - back;
                return p >= 0 ? ring[(size_t)(p % ink_conv_ring) * channels + c] : 0.0f;
            };
            const float scale = 1.0f / sqrtf((taps ? 2.0f : 1.0f) * 4.0f + 1.0f);
            const float xt = in(0), s2 = in(1), s1 = in(2), s0 = in(3);
            float conv = w[4 * c] * s0 + w[4 * c + 1] * s1 + w[4 * c + 2] * s2 + w[4 * c + 3] * xt;
            if (taps)
            {
                const float *tp = taps + ((size_t)t * heads + h) * 4;
                conv += tp[0] * xt + tp[1] * s2 + tp[2] * s1 + tp[3] * s0;
            }
            out[i] = (xt + conv) * scale;
        }
        __global__ fn conv_ring_kernel(const float *__restrict__ x,
                                       float *__restrict__ ring,
                                       const i32 *__restrict__ pos, int channels,
                                       int n_tokens) -> void
        {
            const int keep = min(n_tokens, ink_conv_ring);
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= (size_t)keep * channels)
                return;
            const int t = n_tokens - keep + (int)(i / channels),
                      c = (int)(i % channels);
            ring[(size_t)((pos[0] + t) % ink_conv_ring) * channels + c] =
                x[(size_t)t * channels + c];
        }

        __global__ fn tau_kernel(const i32 *__restrict__ pos, float *__restrict__ tau,
                                 int n_tokens, float floor_, float alpha) -> void
        {
            const int t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t < n_tokens)
                tau[t] =
                    1.0f + alpha * logf(fmaxf(1.0f, (float)(pos[t] + 1) / floor_));
        }

        __device__ fn kv_store_row(const ink_kv &a, const i32 *__restrict__ pos,
                                   int n_head_kv, int hd, int ring_rows, float clip,
                                   float eps, int n_tokens, int t, int hk, float *part)
            -> void
        {
            const int kv_dim = n_head_kv * hd;
            const int p0 = pos[0], ch = hk * hd + threadIdx.x;
            const bool live = (int)threadIdx.x < hd;
            auto conv =
                [&](const float *x, float *ring, const float *w, const float *taps)
            {
                if (!live)
                    return 0.0f;
                auto at = [&](int back)
                {
                    if (back <= t)
                        return x[(size_t)(t - back) * kv_dim + ch];
                    return p0 + t >= back ? ring[(size_t)((p0 + t - back) % ink_conv_ring) * kv_dim + ch] : 0.0f;
                };
                const float xt = at(0), s1 = at(1), s2 = at(2), s3 = at(3);
                float c = w[4 * ch] * s3 + w[4 * ch + 1] * s2 + w[4 * ch + 2] * s1 + w[4 * ch + 3] * xt;
                if (taps)
                {
                    const float *tp = taps + ((size_t)t * n_head_kv + hk) * 4;
                    c += tp[0] * xt + tp[1] * s1 + tp[2] * s2 + tp[3] * s3;
                }

                if (t >= n_tokens - 3)
                    ring[(size_t)((p0 + t) % ink_conv_ring) * kv_dim + ch] = xt;
                return (xt + c) / sqrtf((taps ? 2.0f : 1.0f) * 4.0f + 1.0f);
            };
            const float k = conv(a.k, a.k_ring, a.k_w, a.k_taps),
                        v = conv(a.v, a.v_ring, a.v_w, a.v_taps);
            const float kf =
                fminf(1.0f, clip / (sqrtf(block_fold(k * k, part, false)) + 1e-6f));
            const float vf = 1.0f / sqrtf(block_fold(v * v, part, false) / hd + eps);
            if (a.kv_q4)
            {
                if (!live)
                    return;
                const int grp = threadIdx.x >> 5, l = threadIdx.x & 31;
                const float kv = k * kf, vv = v * vf;
                float ka = fabsf(kv), va = fabsf(vv);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                {
                    ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
                    va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
                }
                const float kd = ka * (1.0f / 7.0f), vd = va * (1.0f / 7.0f);
                const float ik = ka > 0.0f ? (7.0f / ka) : 0.0f;
                const float iv = va > 0.0f ? (7.0f / va) : 0.0f;
                const u32 qk = (u32)min(15, max(1, __float2int_rn(kv * ik) + 8));
                const u32 qv = (u32)min(15, max(1, __float2int_rn(vv * iv) + 8));
                const u32 qk_hi = __shfl_xor_sync(0xffffffffu, qk, 16);
                const u32 kb = qk | (qk_hi << 4);
                const u32 kb1 = __shfl_xor_sync(0xffffffffu, kb, 1);
                const u32 kb2 = __shfl_xor_sync(0xffffffffu, kb, 2);
                const u32 kb3 = __shfl_xor_sync(0xffffffffu, kb1, 2);
                const u32 qv1 = __shfl_xor_sync(0xffffffffu, qv, 1);
                const u32 qv2 = __shfl_xor_sync(0xffffffffu, qv, 2);
                const u32 qv3 = __shfl_xor_sync(0xffffffffu, qv1, 2);

                const int rp = pos[t] % ring_rows, tile = rp >> 5, slot = rp & 31;
                const size_t hoff = ((size_t)tile * n_head_kv + hk) * 2304;
                u8 *kt = (u8 *)a.k_cache + hoff;
                u8 *vt = (u8 *)a.v_cache + hoff;
                if (l < 16 && (l & 3) == 0)
                    ((u32 *)kt)[(grp * 4 + (l >> 2)) * 32 + slot] =
                        kb | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                if ((l & 3) == 0)
                    ((u16 *)vt)[slot * 32 + grp * 8 + (l >> 2)] =
                        (u16)(qv | (qv1 << 4) | (qv2 << 8) | (qv3 << 12));
                if (l == 0)
                {
                    ((__half *)(kt + 2048))[grp * 32 + slot] = __float2half(kd);
                    ((__half *)(vt + 2048))[slot * 4 + grp] = __float2half(vd);
                }
                return;
            }
            const float ks = block_fold(fabsf(k), part, true) * kf / 127.0f,
                        vs = block_fold(fabsf(v), part, true) * vf / 127.0f;
            if (!live)
                return;
            if (a.kv_q8t)
            {
                const u32 qk = (u32)(u8)(ks > 0.0f ? (i8)roundf(k * kf / ks) : 0);
                const u32 qv = (u32)(u8)(vs > 0.0f ? (i8)roundf(v * vf / vs) : 0);
                const u32 qk1 = __shfl_xor_sync(0xffffffffu, qk, 1);
                const u32 qk2 = __shfl_xor_sync(0xffffffffu, qk, 2);
                const u32 qk3 = __shfl_xor_sync(0xffffffffu, qk1, 2);
                const u32 qv1 = __shfl_xor_sync(0xffffffffu, qv, 1);
                const u32 qv2 = __shfl_xor_sync(0xffffffffu, qv, 2);
                const u32 qv3 = __shfl_xor_sync(0xffffffffu, qv1, 2);
                const int rp = pos[t] % ring_rows, tile = rp >> 5, slot = rp & 31;
                const size_t hoff = ((size_t)tile * n_head_kv + hk) * 4224;
                u8 *kt = (u8 *)a.k_cache + hoff;
                u8 *vt = (u8 *)a.v_cache + hoff;
                if ((threadIdx.x & 3) == 0)
                {
                    const int c = threadIdx.x >> 2;
                    const int c4 = c >> 2, sub = c & 3;
                    ((u32 *)kt)[(c4 * 32 + slot) * 4 + sub] = qk | (qk1 << 8) | (qk2 << 16) | (qk3 << 24);
                    ((u32 *)vt)[slot * 32 + c] = qv | (qv1 << 8) | (qv2 << 16) | (qv3 << 24);
                }
                if (threadIdx.x == 0)
                {
                    ((float *)(kt + 4096))[slot] = ks;
                    ((float *)(vt + 4096))[slot] = vs;
                }
                return;
            }
            const size_t row =
                (size_t)(pos[t] % ring_rows) * (kv_dim + n_head_kv * sizeof(float));
            i8 *kr = (i8 *)a.k_cache + row;
            i8 *vr = (i8 *)a.v_cache + row;
            kr[ch] = ks > 0.0f ? (i8)roundf(k * kf / ks) : 0;
            vr[ch] = vs > 0.0f ? (i8)roundf(v * vf / vs) : 0;
            if (threadIdx.x != 0)
                return;
            ((float *)(kr + kv_dim))[hk] = ks;
            ((float *)(vr + kv_dim))[hk] = vs;
        }

        __global__ fn kv_store_kernel(ink_kv a, const i32 *__restrict__ pos,
                                      int n_head_kv, int hd, int ring_rows, float clip,
                                      float eps, int n_tokens) -> void
        {
            __shared__ float part[33];
            kv_store_row(a, pos, n_head_kv, hd, ring_rows, clip, eps, n_tokens,
                         blockIdx.x / n_head_kv, blockIdx.x % n_head_kv, part);
        }

        cx int lanes = 32;

        cx int dec_warps = 4;

        __device__ __forceinline__ fn lanes_sum(float a) -> float
        {
            for (int o = 16; o > 0; o >>= 1)
                a += __shfl_xor_sync(0xffffffffu, a, o);
            return a;
        }
        __device__ __forceinline__ fn lanes_max(float a) -> float
        {
            for (int o = 16; o > 0; o >>= 1)
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            return a;
        }

        __device__ __forceinline__ fn warp_dot(const float *__restrict__ w,
                                               const float *__restrict__ x, int n,
                                               int lane) -> float
        {
            float s = 0.0f;
#pragma unroll 6
            for (int k = lane; k < n / 4; k += lanes)
                s += dot4(((const float4 *)w)[k], ((const float4 *)x)[k]);
            return lanes_sum(s);
        }

        __device__ fn kv_pool_build_warp(const void *k_cache, void *k_pool,
                                         int n_head_kv, int ring_rows, int hk,
                                         int sub, int max_pos, int lane) -> void
        {
            const int max_subs = (ring_rows >> 5) * 2;
            if (sub < 0 || sub >= max_subs)
                return;
            const int tile = sub >> 1, slot0 = (sub & 1) * 16;
            const u8 *kt = (const u8 *)k_cache + ((size_t)tile * n_head_kv + hk) * 2304;
            const u32 *kn = (const u32 *)kt;
            const __half *ksc = (const __half *)(kt + 2048);
            const int grp = lane >> 3, hi_shift = ((lane >> 2) & 1) * 4, q4 = lane & 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int cnt = 0;
            for (int s = 0; s < 16; ++s)
            {
                const int slot = slot0 + s, kp = tile * 32 + slot;
                if (kp > max_pos)
                    break;
                const float kd = __half2float(ksc[grp * 32 + slot]);
                const u32 w = kn[(grp * 4 + q4) * 32 + slot] >> hi_shift;
                s0 += kd * (float)((int)(w & 0xFu) - 8);
                s1 += kd * (float)((int)((w >> 8) & 0xFu) - 8);
                s2 += kd * (float)((int)((w >> 16) & 0xFu) - 8);
                s3 += kd * (float)((int)((w >> 24) & 0xFu) - 8);
                ++cnt;
            }
            if (cnt <= 0)
                return;
            const float inv = 1.0f / (float)cnt;
            s0 *= inv, s1 *= inv, s2 *= inv, s3 *= inv;
            float ga = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
            ga = fmaxf(ga, __shfl_xor_sync(0xffffffffu, ga, 1));
            ga = fmaxf(ga, __shfl_xor_sync(0xffffffffu, ga, 2));
            ga = fmaxf(ga, __shfl_xor_sync(0xffffffffu, ga, 4));
            const float kd_p = ga * (1.0f / 7.0f), ik = ga > 0.0f ? (7.0f / ga) : 0.0f;
            const u32 b0 = (u32)min(15, max(1, __float2int_rn(s0 * ik) + 8));
            const u32 b1 = (u32)min(15, max(1, __float2int_rn(s1 * ik) + 8));
            const u32 b2 = (u32)min(15, max(1, __float2int_rn(s2 * ik) + 8));
            const u32 b3 = (u32)min(15, max(1, __float2int_rn(s3 * ik) + 8));
            const u32 lo4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const u32 hi4 = __shfl_xor_sync(0xffffffffu, lo4, 4);
            if ((lane & 7) < 4)
            {
                u32 *dst_q = (u32 *)((u8 *)k_pool + ((size_t)hk * max_subs + sub) * 64);
                dst_q[grp * 4 + q4] = lo4 | (hi4 << 4);
            }
            if ((lane & 7) == 0)
            {
                __half *dst_s = (__half *)((u8 *)k_pool + (size_t)n_head_kv * max_subs * 64 + ((size_t)hk * max_subs + sub) * 8);
                dst_s[grp] = __float2half(kd_p);
            }
        }

        __global__ fn kv_pool_build_kernel(const void *k_cache, void *k_pool,
                                           const i32 *__restrict__ pos,
                                           int n_tokens, int n_head_kv,
                                           int ring_rows) -> void
        {
            const int p0 = pos[0], p1 = pos[n_tokens - 1];
            const int max_subs = (ring_rows >> 5) * 2;
            const int sub_lo = (p0 % ring_rows) >> 4;
            const int sub_cnt = ((p1 - p0 + (p0 & 15)) >> 4) + 1;
            const int idx = blockIdx.x / n_head_kv, hk = blockIdx.x % n_head_kv;
            if (idx < sub_cnt)
                kv_pool_build_warp(k_cache, k_pool, n_head_kv, ring_rows, hk,
                                   (sub_lo + idx) % max_subs, p1, threadIdx.x);
        }

        __device__ fn kv_store_warp(const ink_kv &a, const i32 *__restrict__ pos,
                                    int n_head_kv, int hd, int ring_rows, float clip,
                                    float eps, int hk, int lane) -> void
        {
            const int kv_dim = n_head_kv * hd, p0 = pos[0];

            float tk[4] = {0.0f, 0.0f, 0.0f, 0.0f}, tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool has_k = a.k_taps || a.k_taps_w, has_v = a.v_taps || a.v_taps_w;
#pragma unroll
            for (int lag = 0; lag < 4; ++lag)
            {
                if (a.k_taps_w)
                    tk[lag] = warp_dot(a.k_taps_w + (size_t)(hk * 4 + lag) * a.n_embd,
                                       a.k_taps_x, a.n_embd, lane);
                else if (a.k_taps)
                    tk[lag] = a.k_taps[(size_t)hk * 4 + lag];
                if (a.v_taps_w)
                    tv[lag] = warp_dot(a.v_taps_w + (size_t)(hk * 4 + lag) * a.n_embd,
                                       a.v_taps_x, a.n_embd, lane);
                else if (a.v_taps)
                    tv[lag] = a.v_taps[(size_t)hk * 4 + lag];
            }
            struct in_t
            {
                float xt, s1, s2, s3;
                float4 w;
            };

            auto load = [&](const float *x, const float *ring, const float *w, int ch)
            {

                auto at = [&](int back)
                {
                    return p0 >= back
                               ? ring[(size_t)((p0 - back) % ink_conv_ring) * kv_dim + ch]
                               : 0.0f;
                };
                return in_t{x[ch], at(1), at(2), at(3), ((const float4 *)w)[ch]};
            };
            auto conv =
                [&](const in_t &i, float *ring, bool taps, const float (&tp)[4], int ch)
            {
                float c = i.w.x * i.s3 + i.w.y * i.s2 + i.w.z * i.s1 + i.w.w * i.xt;

                if (taps)
                    c += tp[0] * i.xt + tp[1] * i.s1 + tp[2] * i.s2 + tp[3] * i.s3;

                ring[(size_t)(p0 % ink_conv_ring) * kv_dim + ch] = i.xt;
                return (i.xt + c) / sqrtf((taps ? 2.0f : 1.0f) * 4.0f + 1.0f);
            };
            in_t ik[4], iv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                const int ch = hk * hd + 4 * lane + u;
                ik[u] = load(a.k, a.k_ring, a.k_w, ch);
                iv[u] = load(a.v, a.v_ring, a.v_w, ch);
            }
            float k[4], v[4], kk = 0.0f, vv = 0.0f, ka = 0.0f, va = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                const int ch = hk * hd + 4 * lane + u;
                k[u] = conv(ik[u], a.k_ring, has_k, tk, ch);
                v[u] = conv(iv[u], a.v_ring, has_v, tv, ch);
                kk += k[u] * k[u];
                vv += v[u] * v[u];
                ka = fmaxf(ka, fabsf(k[u]));
                va = fmaxf(va, fabsf(v[u]));
            }
            const float kf = fminf(1.0f, clip / (sqrtf(lanes_sum(kk)) + 1e-6f));
            const float vf = 1.0f / sqrtf(lanes_sum(vv) / hd + eps);
            if (a.kv_q4)
            {
                const int grp = lane >> 3, t = lane & 7;
                float gka = ka, gva = va;
                gka = fmaxf(gka, __shfl_xor_sync(0xffffffffu, gka, 1));
                gka = fmaxf(gka, __shfl_xor_sync(0xffffffffu, gka, 2));
                gka = fmaxf(gka, __shfl_xor_sync(0xffffffffu, gka, 4));
                gva = fmaxf(gva, __shfl_xor_sync(0xffffffffu, gva, 1));
                gva = fmaxf(gva, __shfl_xor_sync(0xffffffffu, gva, 2));
                gva = fmaxf(gva, __shfl_xor_sync(0xffffffffu, gva, 4));
                const float kd = gka * kf * (1.0f / 7.0f),
                            vd = gva * vf * (1.0f / 7.0f);
                const float ik = gka > 0.0f ? (7.0f / gka) : 0.0f;
                const float iv = gva > 0.0f ? (7.0f / gva) : 0.0f;
                u32 qk[4], qv[4];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    qk[u] = (u32)min(15, max(1, __float2int_rn(k[u] * ik) + 8));
                    qv[u] = (u32)min(15, max(1, __float2int_rn(v[u] * iv) + 8));
                }
                const u32 lo4 = qk[0] | (qk[1] << 8) | (qk[2] << 16) | (qk[3] << 24);
                const u32 hi4 = __shfl_xor_sync(0xffffffffu, lo4, 4);

                const int rp = p0 % ring_rows, tile = rp >> 5, slot = rp & 31;
                const size_t hoff = ((size_t)tile * n_head_kv + hk) * 2304;
                u8 *kt = (u8 *)a.k_cache + hoff;
                u8 *vt = (u8 *)a.v_cache + hoff;
                if (t < 4)
                    ((u32 *)kt)[(grp * 4 + t) * 32 + slot] = lo4 | (hi4 << 4);
                ((u16 *)vt)[slot * 32 + lane] =
                    (u16)(qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
                if (t == 0)
                {
                    ((__half *)(kt + 2048))[grp * 32 + slot] = __float2half(kd);
                    ((__half *)(vt + 2048))[slot * 4 + grp] = __float2half(vd);
                }
                if (a.k_pool && (slot & 15) == 15)
                {
                    __threadfence_block();
                    __syncwarp();
                    kv_pool_build_warp(a.k_cache, a.k_pool, n_head_kv, ring_rows, hk,
                                       tile * 2 + (slot >> 4), p0, lane);
                }
                return;
            }
            const float ks = lanes_max(ka) * kf / 127.0f,
                        vs = lanes_max(va) * vf / 127.0f;
            if (a.kv_q8t)
            {
                const float ik = ks > 0.0f ? (kf / ks) : 0.0f;
                const float iv = vs > 0.0f ? (vf / vs) : 0.0f;
                u32 pk = 0u, pv = 0u;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    pk |= (u32)(u8)(i8)roundf(k[u] * ik) << (8 * u);
                    pv |= (u32)(u8)(i8)roundf(v[u] * iv) << (8 * u);
                }
                const int rp = p0 % ring_rows, tile = rp >> 5, slot = rp & 31;
                const size_t hoff = ((size_t)tile * n_head_kv + hk) * 4224;
                u8 *kt = (u8 *)a.k_cache + hoff;
                u8 *vt = (u8 *)a.v_cache + hoff;
                const int c4 = lane >> 2, sub = lane & 3;
                ((u32 *)kt)[(c4 * 32 + slot) * 4 + sub] = pk;
                ((u32 *)vt)[slot * 32 + lane] = pv;
                if (lane == 0)
                {
                    ((float *)(kt + 4096))[slot] = ks;
                    ((float *)(vt + 4096))[slot] = vs;
                }
                return;
            }
            const size_t row =
                (size_t)(p0 % ring_rows) * (kv_dim + n_head_kv * sizeof(float));
            i8 *kr = (i8 *)a.k_cache + row;
            i8 *vr = (i8 *)a.v_cache + row;
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                const int ch = hk * hd + 4 * lane + u;
                kr[ch] = ks > 0.0f ? (i8)roundf(k[u] * kf / ks) : 0;
                vr[ch] = vs > 0.0f ? (i8)roundf(v[u] * vf / vs) : 0;
            }
            if (lane != 0)
                return;
            ((float *)(kr + kv_dim))[hk] = ks;
            ((float *)(vr + kv_dim))[hk] = vs;
        }

        __device__ __forceinline__ fn attn_keys(const ink_attn &a, int p) -> int
        {
            return min(min(p + 1, a.window > 0 ? a.window : p + 1), a.max_keys);
        }

        __device__ __forceinline__ fn merge_out(const ink_attn &a, int row, float o,
                                                float all) -> void
        {
            const size_t at = (size_t)row * a.head_dim + threadIdx.x;
            const float out = o / all * (a.gate ? sigmoidf(a.gate[at]) : 1.0f);
            a.out[at] = out;
            if (!a.out_q)
                return;
            float amax = fabsf(out), sum = out;
            for (int s = 16; s > 0; s >>= 1)
            {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
                sum += __shfl_xor_sync(0xffffffffu, sum, s);
            }
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            q81 *q = (q81 *)a.out_q + at / 32;
            q->qs[at % 32] = q8_1_quant(out, d, amax);
            if (at % 32 == 0)
                q->ds = q8_1_ds(d, sum);
        }

        __device__ fn merge_row(const ink_attn &a, const i32 *__restrict__ pos,
                                int chunk, int n_chunks, int row, float *s_w,
                                float *part) -> void
        {
            const int hd = a.head_dim, tid = threadIdx.x;
            const int used = (attn_keys(a, pos[row / a.n_head]) + chunk - 1) / chunk;
            const float *partial = a.scratch + (size_t)row * n_chunks * (hd + 2);
            const float m =
                tid < used ? __ldcg(partial + (size_t)tid * (hd + 2)) : neg_inf;

            const float top = fmaxf(0.0f, block_fold(m, part, true));
            float w = 0.0f;
            if (tid < used)
            {
                s_w[tid] = expf(m - top);
                w = s_w[tid] * __ldcg(partial + (size_t)tid * (hd + 2) + 1);
            }
            const float all = block_fold(w, part, false) + expf(-top);
            if (tid >= hd)
                return;
            float o = 0.0f;
            for (int c = 0; c < used; ++c)
                o += s_w[c] * __ldcg(partial + (size_t)c * (hd + 2) + 2 + tid);
            merge_out(a, row, o, all);
        }

        template <int group_n>
        __device__ __forceinline__ fn block_fold_n(float (&a)[group_n], float *part,
                                                   bool max) -> void
        {
#pragma unroll
            for (int g = 0; g < group_n; ++g)
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float b = __shfl_xor_sync(0xffffffffu, a[g], o);
                    a[g] = max ? fmaxf(a[g], b) : a[g] + b;
                }
            if ((threadIdx.x & 31) == 0)
#pragma unroll
                for (int g = 0; g < group_n; ++g)
                    part[g * 33 + (threadIdx.x >> 5)] = a[g];
            __syncthreads();
            if (threadIdx.x < 32)
#pragma unroll
                for (int g = 0; g < group_n; ++g)
                {
                    float v = threadIdx.x < blockDim.x >> 5 ? part[g * 33 + threadIdx.x]
                                                            : (max ? neg_inf : 0.0f);
                    for (int o = 16; o > 0; o >>= 1)
                    {
                        const float b = __shfl_xor_sync(0xffffffffu, v, o);
                        v = max ? fmaxf(v, b) : v + b;
                    }
                    if (threadIdx.x == 0)
                        part[g * 33 + 32] = v;
                }
            __syncthreads();
#pragma unroll
            for (int g = 0; g < group_n; ++g)
                a[g] = part[g * 33 + 32];
        }

        __device__ fn merge_heads(const ink_attn &a, const i32 *__restrict__ pos,
                                  int chunk, int n_chunks, int h0, int group,
                                  float (*s_w)[attn_chunks], float *part) -> void
        {
            const int hd = a.head_dim, tid = threadIdx.x;
            const int used = (attn_keys(a, pos[h0 / a.n_head]) + chunk - 1) / chunk;
            const float *partial[attn_group];
            float mine[attn_group], top[attn_group], w[attn_group];
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
            {
                partial[g] =
                    a.scratch + (size_t)(h0 + min(g, group - 1)) * n_chunks * (hd + 2);
                mine[g] = tid < used && g < group
                              ? __ldcg(partial[g] + (size_t)tid * (hd + 2))
                              : neg_inf;
                top[g] = mine[g];
            }
            block_fold_n<attn_group>(top, part, true);
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
            {
                top[g] = fmaxf(0.0f, top[g]);
                w[g] = 0.0f;
                if (tid < used && g < group)
                {
                    s_w[g][tid] = expf(mine[g] - top[g]);
                    w[g] =
                        s_w[g][tid] * __ldcg(partial[g] + (size_t)tid * (hd + 2) + 1);
                }
            }
            block_fold_n<attn_group>(w, part, false);
            float o[attn_group] = {};
            for (int c = 0; c < used; ++c)
#pragma unroll
                for (int g = 0; g < attn_group; ++g)
                    if (g < group)
                        o[g] += s_w[g][c] * __ldcg(partial[g] + (size_t)c * (hd + 2) + 2 + tid);
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
                if (g < group)
                    merge_out(a, h0 + g, o[g], w[g] + expf(-top[g]));
        }

        __global__ fn attn_chunk_kernel(ink_attn a, const i32 *__restrict__ pos,
                                        int chunk, int n_chunks) -> void
        {
            extern __shared__ float s_p[];
            __shared__ float s_q[attn_group][attn_block], s_r[attn_group][attn_rel],
            part[33];

            __shared__ float s_wg[attn_group][attn_chunks], part_g[33 * attn_group];
            __shared__ bool s_last;
            const int group = a.n_head / a.n_head_kv, hd = a.head_dim,
                      kv_dim = a.n_head_kv * hd, tid = threadIdx.x;
            const int ic = blockIdx.x % n_chunks,
                      hk = blockIdx.x / n_chunks % a.n_head_kv;
            const int t = blockIdx.x / (n_chunks * a.n_head_kv), p = pos[t];

            if (a.store && ic == 0)
            {
                kv_store_row(a.kv, pos, a.n_head_kv, hd, a.ring_rows, a.q_clip,
                             a.kv_eps, 1, t, hk, part);
                __syncthreads();
            }
            const int j0 = ic * chunk, count = min(chunk, attn_keys(a, p) - j0);
            if (count <= 0)
                return;
            const size_t kv_half = (size_t)a.n_head_kv * (hd / 2);
            const size_t row_bytes =
                a.kv_q4 ? (kv_half + (size_t)a.n_head_kv * (hd / 32) * sizeof(u16))
                        : (kv_dim + a.n_head_kv * sizeof(float));
            float *s_vs = s_p + group * chunk;

            const int h0 = t * a.n_head + hk * group;
            const float tau = a.tau ? a.tau[t] : 1.0f;
            for (int g = 0; g < group; ++g)
            {
                const int h = hk * group + g;
                const float q = tid < hd
                                    ? a.q[(size_t)(h0 + g) * hd + tid] * (a.q_scale ? a.q_scale[h * hd + tid] : 1.0f)
                                    : 0.0f;
                const float qf =
                    fminf(1.0f,
                          a.q_clip / (sqrtf(block_fold(q * q, part, false)) + 1e-6f)) *
                    tau;
                if (tid < hd)
                    s_q[g][tid] = q * qf;
                const float r =
                    tid < a.n_rel
                        ? a.r[(size_t)(h0 + g) * a.n_rel + tid] * (a.r_scale ? a.r_scale[h * a.n_rel + tid] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f,
                          a.r_clip / (sqrtf(block_fold(r * r, part, false)) + 1e-6f)) *
                    tau;
                if (tid < a.n_rel)
                    s_r[g][tid] = r * rf;
            }
            __syncthreads();
            float mx[attn_group];
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
                mx[g] = neg_inf;
            for (int j = j0 + tid; j < j0 + count; j += attn_block)
            {
                const size_t row = (size_t)((p - j) % a.ring_rows) * row_bytes;
                const i8 *kr = (const i8 *)a.k_cache + row;
                float dot[attn_group];
#pragma unroll
                for (int g = 0; g < attn_group; ++g)
                    dot[g] = 0.0f;
                if (a.kv_q4)
                {
                    s_vs[j - j0] = 1.0f;
                    const int rp = (p - j) % a.ring_rows, tile = rp >> 5,
                              slot = rp & 31;
                    const u8 *kt = (const u8 *)a.k_cache + ((size_t)tile * a.n_head_kv + hk) * 2304;
                    const __half *ksc = (const __half *)(kt + 2048);
                    for (int grp = 0; grp < hd / 32; ++grp)
                    {
                        const float ksd = a.scale * __half2float(ksc[grp * 32 + slot]);
                        for (int q4 = 0; q4 < 4; ++q4)
                        {
                            const u32 w = ((const u32 *)kt)[(grp * 4 + q4) * 32 + slot];
#pragma unroll
                            for (int b = 0; b < 4; ++b)
                            {
                                const u8 v = (u8)(w >> (8 * b));
                                const float lo = (float)((int)(v & 0xFu) - 8) * ksd;
                                const float hi = (float)((int)(v >> 4) - 8) * ksd;
#pragma unroll
                                for (int g = 0; g < attn_group; ++g)
                                    if (g < group)
                                        dot[g] += s_q[g][grp * 32 + q4 * 4 + b] * lo + s_q[g][grp * 32 + 16 + q4 * 4 + b] * hi;
                            }
                        }
                    }
                }
                else if (a.kv_q8t)
                {
                    const int rp = (p - j) % a.ring_rows, tile = rp >> 5,
                              slot = rp & 31;
                    const size_t hoff = ((size_t)tile * a.n_head_kv + hk) * 4224;
                    const u8 *kt = (const u8 *)a.k_cache + hoff;
                    const u8 *vt = (const u8 *)a.v_cache + hoff;
                    const float ks = a.scale * ((const float *)(kt + 4096))[slot];
                    s_vs[j - j0] = ((const float *)(vt + 4096))[slot];
                    for (int c4 = 0; c4 < hd / 16; ++c4)
                    {
                        const int4 w4 = ((const int4 *)kt)[c4 * 32 + slot];
                        const int w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                        for (int u = 0; u < 16; ++u)
                        {
                            const float kb = (float)(i8)(w[u / 4] >> (8 * (u % 4)));
#pragma unroll
                            for (int g = 0; g < attn_group; ++g)
                                if (g < group)
                                    dot[g] += s_q[g][16 * c4 + u] * kb;
                        }
                    }
#pragma unroll
                    for (int g = 0; g < attn_group; ++g)
                        dot[g] *= ks;
                }
                else
                {
                    const float ks = a.scale * ((const float *)(kr + kv_dim))[hk];
                    s_vs[j - j0] =
                        ((const float *)((const i8 *)a.v_cache + row + kv_dim))[hk];
                    for (int c = 0; c < hd / 16; ++c)
                    {
                        const int4 w4 = ((const int4 *)(kr + hk * hd))[c];
                        const int w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                        for (int u = 0; u < 16; ++u)
                        {
                            const float kb = (float)(i8)(w[u / 4] >> (8 * (u % 4)));
#pragma unroll
                            for (int g = 0; g < attn_group; ++g)
                                if (g < group)
                                    dot[g] += s_q[g][16 * c + u] * kb;
                        }
                    }
#pragma unroll
                    for (int g = 0; g < attn_group; ++g)
                        dot[g] *= ks;
                }
#pragma unroll
                for (int g = 0; g < attn_group; ++g)
                {
                    if (g >= group)
                        continue;
                    float bias = 0.0f;
                    if (j < a.extent)
                        for (int r = 0; r < a.n_rel; ++r)
                            bias += s_r[g][r] * a.rel_bias[(size_t)j * a.n_rel + r];
                    const float l = dot[g] + bias - a.sink[h0 + g];
                    s_p[g * chunk + j - j0] = l;
                    mx[g] = fmaxf(mx[g], l);
                }
            }
            float *partial = a.scratch + ((size_t)h0 * n_chunks + ic) * (hd + 2);

            const size_t next = (size_t)n_chunks * (hd + 2);
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
            {
                if (g >= group)
                    continue;
                const float m = block_fold(mx[g], part, true);
                float sum = 0.0f;
                for (int j = tid; j < count; j += attn_block)
                {
                    const float e = expf(s_p[g * chunk + j] - m);
                    sum += e;
                    s_p[g * chunk + j] = e * s_vs[j];
                }
                sum = block_fold(sum, part, false);
                if (tid == 0)
                {
                    partial[g * next] = m;
                    partial[g * next + 1] = sum;
                }
            }
            if (tid >= hd)
                return;
            float o[attn_group];
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
                o[g] = 0.0f;
            if (a.kv_q4)
            {
                const int vgrp = tid >> 5, vlane = tid >> 2, vsub = (tid & 3) * 4;
                for (int j = 0; j < count; ++j)
                {
                    const int rp = (p - j0 - j) % a.ring_rows, tile = rp >> 5,
                              slot = rp & 31;
                    const u8 *vt = (const u8 *)a.v_cache + ((size_t)tile * a.n_head_kv + hk) * 2304;
                    const u16 v16 = ((const u16 *)vt)[slot * 32 + vlane];
                    const float vs =
                        __half2float(((const __half *)(vt + 2048))[slot * 4 + vgrp]);
                    const float v = (float)((int)((v16 >> vsub) & 0xFu) - 8) * vs;
#pragma unroll
                    for (int g = 0; g < attn_group; ++g)
                        if (g < group)
                            o[g] += s_p[g * chunk + j] * v;
                }
            }
            else if (a.kv_q8t)
            {
                const int vc_idx = tid >> 2, vsub = (tid & 3) * 8;
                for (int j = 0; j < count; ++j)
                {
                    const int rp = (p - j0 - j) % a.ring_rows, tile = rp >> 5,
                              slot = rp & 31;
                    const u8 *vt = (const u8 *)a.v_cache + ((size_t)tile * a.n_head_kv + hk) * 4224;
                    const u32 w = ((const u32 *)vt)[slot * 32 + vc_idx];
                    const float v = (float)(i8)(w >> vsub);
#pragma unroll
                    for (int g = 0; g < attn_group; ++g)
                        if (g < group)
                            o[g] += s_p[g * chunk + j] * v;
                }
            }
            else
            {
                const i8 *vc = (const i8 *)a.v_cache + hk * hd + tid;
                for (int j = 0; j < count; ++j)
                {
                    const float v =
                        (float)vc[(size_t)((p - j0 - j) % a.ring_rows) * row_bytes];
#pragma unroll
                    for (int g = 0; g < attn_group; ++g)
                        if (g < group)
                            o[g] += s_p[g * chunk + j] * v;
                }
            }
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
                if (g < group)
                    partial[g * next + 2 + tid] = o[g];

            if (!a.done)
                return;
            __threadfence();
            __syncthreads();
            if (tid == 0)
            {
                const unsigned used =
                    (unsigned)((attn_keys(a, p) + chunk - 1) / chunk);
                s_last = atomicAdd(a.done + t * a.n_head_kv + hk, 1u) == used - 1;
            }
            __syncthreads();
            if (!s_last)
                return;
            merge_heads(a, pos, chunk, n_chunks, h0, group, s_wg, part_g);
            if (tid == 0)
                a.done[t * a.n_head_kv + hk] = 0;
        }

        cx int dec_hd = 4 * lanes;

        cx int dec_min_groups = 1;
        __device__ __forceinline__ fn decode_chunk(int keys, int n_chunks) -> int
        {
            const int groups = (keys + lanes - 1) / lanes;
            return max(dec_min_groups, (groups + n_chunks - 1) / n_chunks) * lanes;
        }

        __global__ fn __launch_bounds__(dec_warps *lanes)
            attn_decode_kernel(ink_attn a, const i32 *__restrict__ pos, int n_chunks,
                               unsigned *done) -> void
        {
            __shared__ __align__(16) float s_q[dec_warps][attn_group][dec_hd];
            __shared__ __align__(16) float s_r[dec_warps][attn_group][attn_rel];
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes,
                      wid = blockIdx.x * dec_warps + warp;

            if (wid >= a.n_head_kv * n_chunks)
                return;
            const int ic = wid % n_chunks, hk = wid / n_chunks;
            const int group = a.n_head / a.n_head_kv, kv_dim = a.n_head_kv * dec_hd,
                      p = pos[0];

            if (a.store && ic == 0)
            {
                kv_store_warp(a.kv, pos, a.n_head_kv, dec_hd, a.ring_rows, a.q_clip,
                              a.kv_eps, hk, lane);
                __syncwarp();
            }
            const int keys = attn_keys(a, p), chunk = decode_chunk(keys, n_chunks),
                      j0 = ic * chunk;
            const int count = min(chunk, keys - j0);
            if (count <= 0)
                return;
            const float tau = a.tau ? a.tau[0] : 1.0f;
#pragma unroll

            for (int g = 0; g < attn_group; ++g)
            {
                if (g >= group)
                    continue;
                const int h = hk * group + g;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                ((float4 *)s_q[warp][g])[lane] =
                    make_float4(q.x * qf, q.y * qf, q.z * qf, q.w * qf);
                const float r =
                    lane < a.n_rel
                        ? a.r[(size_t)h * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                s_r[warp][g][lane] = r * rf;
            }
            __syncwarp();
            const size_t row_bytes = kv_dim + a.n_head_kv * sizeof(float);
            float m[attn_group], l[attn_group], o[attn_group][4];
#pragma unroll
            for (int g = 0; g < attn_group; ++g)
            {
                m[g] = neg_inf, l[g] = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[g][u] = 0.0f;
            }
            for (int base = 0; base < count; base += lanes)
            {
                const int j = j0 + base + lane;
                const bool live = base + lane < count;
                float logit[attn_group], vs = 0.0f;
#pragma unroll
                for (int g = 0; g < attn_group; ++g)
                    logit[g] = neg_inf;
                if (live)
                {
                    const size_t row = (size_t)((p - j) % a.ring_rows) * row_bytes;
                    const i8 *kr = (const i8 *)a.k_cache + row;
                    int4 w4[dec_hd / 16];
#pragma unroll
                    for (int c = 0; c < dec_hd / 16; ++c)
                        w4[c] = ((const int4 *)(kr + hk * dec_hd))[c];
                    const float ks = a.scale * ((const float *)(kr + kv_dim))[hk];
                    vs = ((const float *)((const i8 *)a.v_cache + row + kv_dim))[hk];
                    float4 rb[attn_rel / 4];
                    const bool rel = j < a.extent;
#pragma unroll
                    for (int r = 0; r < attn_rel / 4; ++r)
                        rb[r] = rel && 4 * r < a.n_rel
                                    ? ((const float4 *)(a.rel_bias + (size_t)j * a.n_rel))[r]
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float dot[attn_group] = {};
#pragma unroll
                    for (int c = 0; c < dec_hd / 16; ++c)
                    {
                        const int w[4] = {w4[c].x, w4[c].y, w4[c].z, w4[c].w};
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const float k0 = (float)(i8)w[u],
                                        k1 = (float)(i8)(w[u] >> 8);
                            const float k2 = (float)(i8)(w[u] >> 16),
                                        k3 = (float)(i8)(w[u] >> 24);
#pragma unroll
                            for (int g = 0; g < attn_group; ++g)
                            {
                                if (g >= group)
                                    continue;
                                const float4 q =
                                    ((const float4 *)s_q[warp][g])[4 * c + u];
                                dot[g] += q.x * k0 + q.y * k1 + q.z * k2 + q.w * k3;
                            }
                        }
                    }
#pragma unroll
                    for (int g = 0; g < attn_group; ++g)
                    {
                        if (g >= group)
                            continue;
                        float bias = 0.0f;
#pragma unroll
                        for (int r = 0; r < attn_rel / 4; ++r)
                        {
                            const float4 s = ((const float4 *)s_r[warp][g])[r];
                            bias += s.x * rb[r].x + s.y * rb[r].y + s.z * rb[r].z + s.w * rb[r].w;
                        }
                        logit[g] = ks * dot[g] + bias - a.sink[hk * group + g];
                    }
                }

                float pw[attn_group] = {};
#pragma unroll
                for (int g = 0; g < attn_group; ++g)
                {
                    if (g >= group)
                        continue;
                    const float top = fmaxf(m[g], lanes_max(logit[g]));
                    const float keep = expf(m[g] - top),
                                e = live ? expf(logit[g] - top) : 0.0f;
                    l[g] = l[g] * keep + lanes_sum(e);
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        o[g][u] *= keep;
                    pw[g] = e * vs;
                    m[g] = top;
                }
                const int n = min(lanes, count - base),
                          first = (p - j0 - base) % a.ring_rows;
                const i8 *vc = (const i8 *)a.v_cache + hk * dec_hd + 4 * lane;
                int v4[lanes];
#pragma unroll
                for (int k = 0; k < lanes; ++k)
                {
                    const int at = first - k < 0 ? first - k + a.ring_rows : first - k;
                    v4[k] = k < n ? *(const int *)(vc + (size_t)at * row_bytes) : 0;
                }
#pragma unroll
                for (int k = 0; k < lanes; ++k)
                {
                    const float x0 = (float)(i8)v4[k], x1 = (float)(i8)(v4[k] >> 8);
                    const float x2 = (float)(i8)(v4[k] >> 16),
                                x3 = (float)(i8)(v4[k] >> 24);
#pragma unroll
                    for (int g = 0; g < attn_group; ++g)
                    {
                        if (g >= group)
                            continue;
                        const float pk = __shfl_sync(0xffffffffu, pw[g], k);
                        o[g][0] += pk * x0, o[g][1] += pk * x1, o[g][2] += pk * x2,
                        o[g][3] += pk * x3;
                    }
                }
            }

            if (keys <= chunk)
            {
#pragma unroll
                for (int g = 0; g < attn_group; ++g)
                {
                    if (g >= group)
                        continue;
                    const int h = hk * group + g;
                    const float top = fmaxf(0.0f, m[g]), w = expf(m[g] - top),
                                all = w * l[g] + expf(-top);
                    float out[4], amax = 0.0f, sum = 0.0f;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                    {
                        const size_t at = (size_t)h * dec_hd + 4 * lane + u;
                        out[u] =
                            w * o[g][u] / all * (a.gate ? sigmoidf(a.gate[at]) : 1.0f);
                        a.out[at] = out[u];
                        amax = fmaxf(amax, fabsf(out[u]));
                        sum += out[u];
                    }
                    if (!a.out_q)
                        continue;

                    for (int s = 1; s < 8; s <<= 1)
                    {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
                        sum += __shfl_xor_sync(0xffffffffu, sum, s);
                    }
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    q81 *q = (q81 *)a.out_q + (size_t)h * (dec_hd / 32) + lane / 8;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        q->qs[(lane % 8) * 4 + u] = q8_1_quant(out[u], d, amax);
                    if (lane % 8 == 0)
                        q->ds = q8_1_ds(d, sum);
                }
                return;
            }
            for (int g = 0; g < group; ++g)
            {
                float *partial =
                    a.scratch + ((size_t)(hk * group + g) * n_chunks + ic) * (dec_hd + 2);
                if (lane == 0)
                    partial[0] = m[g], partial[1] = l[g];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    partial[2 + 4 * lane + u] = o[g][u];
            }
            __threadfence();
            unsigned ticket = 0;
            if (lane == 0)
                ticket = atomicAdd(done + hk, 1u);
            const int used = (keys + chunk - 1) / chunk;
            if (__shfl_sync(0xffffffffu, ticket, 0) != (unsigned)used - 1)
                return;
            __threadfence();

            for (int g = 0; g < group; ++g)
            {
                const int h = hk * group + g;
                const float *chunks = a.scratch + (size_t)h * n_chunks * (dec_hd + 2);
                float mc[2], lc[2], wc[2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                {
                    const int c = lane + i * lanes;
                    mc[i] =
                        c < used ? __ldcg(chunks + (size_t)c * (dec_hd + 2)) : neg_inf;
                    lc[i] = c < used ? __ldcg(chunks + (size_t)c * (dec_hd + 2) + 1)
                                     : 0.0f;
                }

                const float top = fmaxf(0.0f, lanes_max(fmaxf(mc[0], mc[1])));
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    wc[i] = expf(mc[i] - top);
                const float all = lanes_sum(wc[0] * lc[0] + wc[1] * lc[1]) + expf(-top);
                float acc[4] = {};
#pragma unroll 8
                for (int c = 0; c < used; ++c)
                {
                    const float w =
                        __shfl_sync(0xffffffffu, c < lanes ? wc[0] : wc[1], c % lanes);
                    const float *oc = chunks + (size_t)c * (dec_hd + 2) + 2 + 4 * lane;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        acc[u] += w * __ldcg(oc + u);
                }
                float out[4], amax = 0.0f, sum = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    const size_t at = (size_t)h * dec_hd + 4 * lane + u;
                    out[u] = acc[u] / all * (a.gate ? sigmoidf(a.gate[at]) : 1.0f);
                    a.out[at] = out[u];
                    amax = fmaxf(amax, fabsf(out[u]));
                    sum += out[u];
                }
                if (!a.out_q)
                    continue;
                for (int s = 1; s < 8; s <<= 1)
                {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
                    sum += __shfl_xor_sync(0xffffffffu, sum, s);
                }
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                q81 *q = (q81 *)a.out_q + (size_t)h * (dec_hd / 32) + lane / 8;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    q->qs[(lane % 8) * 4 + u] = q8_1_quant(out[u], d, amax);
                if (lane % 8 == 0)
                    q->ds = q8_1_ds(d, sum);
            }
            if (lane == 0)
                done[hk] = 0;
        }

        cx int d2_warps = 8;

        cx int d2_chunks = 256;
        cx int d2_blocks = d2_chunks / d2_warps;
        static_assert(d2_blocks <= 32 && d2_blocks <= attn_chunks,
                      "the merge takes a block a lane; the scratch ATTN_CHUNKS");

        __device__ __forceinline__ fn decode_out(const ink_attn &a, int h, int lane,
                                                 float m, float l, const float (&o)[4])
            -> void
        {
            const float top = fmaxf(0.0f, m), w = fast_expf(m - top),
                        inv_all = 1.0f / (w * l + fast_expf(-top));
            float out[4], amax = 0.0f, sum = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                const size_t at = (size_t)h * dec_hd + 4 * lane + u;
                out[u] = w * o[u] * inv_all * (a.gate ? sigmoidf(a.gate[at]) : 1.0f);
                a.out[at] = out[u];
                amax = fmaxf(amax, fabsf(out[u]));
                sum += out[u];
            }
            if (!a.out_q)
                return;
            for (int s = 1; s < 8; s <<= 1)
            {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
                sum += __shfl_xor_sync(0xffffffffu, sum, s);
            }
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            q81 *q = (q81 *)a.out_q + (size_t)h * (dec_hd / 32) + lane / 8;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                q->qs[(lane % 8) * 4 + u] = q8_1_quant(out[u], d, amax);
            if (lane % 8 == 0)
                q->ds = q8_1_ds(d, sum);
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 3)
            attn_decode2_kernel(ink_attn a, const i32 *__restrict__ pos, int max_chunks,
                                unsigned *done) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ __align__(16) i8 s_q8[gr][dec_hd];
            __shared__ __align__(16) float s_r[gr][attn_rel];
            __shared__ float s_qd[gr], s_sink[gr], s_m[d2_warps][gr], s_l[d2_warps][gr];
            __shared__ __align__(16) float s_o[d2_warps][gr][dec_hd];
            __shared__ bool s_last;
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int kv_dim = a.n_head_kv * dec_hd, p = pos[0];
            const int keys = attn_keys(a, p), chunk = decode_chunk(keys, max_chunks);
            const int n_chunk = (keys + chunk - 1) / chunk,
                      n_block = (n_chunk + d2_warps - 1) / d2_warps;
            if (b >= n_block)
                return;
            if (warp < group)
            {
                const int h = hk * group + warp;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float tau = a.tau ? a.tau[0] : 1.0f;
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                 fmaxf(fabsf(q.z), fabsf(q.w))));
                const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                ((char4 *)s_q8[warp])[lane] =
                    make_char4((signed char)__float2int_rn(q.x * iq),
                               (signed char)__float2int_rn(q.y * iq),
                               (signed char)__float2int_rn(q.z * iq),
                               (signed char)__float2int_rn(q.w * iq));
                if (lane == 0)
                    s_qd[warp] = qa * (1.0f / 127.0f);
                const float r =
                    lane < a.n_rel
                        ? a.r[(size_t)h * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                s_r[warp][lane] = r * rf;
                const float sink = a.sink_w ? warp_dot(a.sink_w + (size_t)h * a.n_embd,
                                                       a.sink_x, a.n_embd, lane)
                                            : a.sink[h];
                if (lane == 0)
                    s_sink[warp] = sink;
            }
            else if (a.store && b == 0 && warp == d2_warps - 1)
            {
                kv_store_warp(a.kv, pos, a.n_head_kv, dec_hd, a.ring_rows, a.q_clip,
                              a.kv_eps, hk, lane);
                __threadfence_block();
            }
            __syncthreads();
            const size_t row_bytes = kv_dim + a.n_head_kv * sizeof(float);
            const int j0 = (b * d2_warps + warp) * chunk, count = min(chunk, keys - j0);
            const int nr4 = a.n_rel >> 2;
            float m[gr], l[gr], o[gr][4];
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                m[g] = neg_inf, l[g] = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[g][u] = 0.0f;
            }
            for (int base = 0; base < count; base += lanes)
            {
                const int j = j0 + base + lane;
                const bool live = base + lane < count;
                const int first = (p - j0 - base) % a.ring_rows;
                float logit[gr], vs = 0.0f;
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    logit[g] = neg_inf;
                if (live)
                {
                    const int kat = first - lane < 0 ? first - lane + a.ring_rows
                                                     : first - lane;
                    const size_t row = (size_t)kat * row_bytes;
                    const i8 *kr = (const i8 *)a.k_cache + row;
                    const int4 *k4 = (const int4 *)(kr + hk * dec_hd);
                    const float ks = a.scale * ((const float *)(kr + kv_dim))[hk];
                    vs = ((const float *)((const i8 *)a.v_cache + row + kv_dim))[hk];
                    int dot[gr] = {};
#pragma unroll
                    for (int c = 0; c < dec_hd / 16; ++c)
                    {
                        const int4 w = k4[c];
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            if (group_t == 0 && g >= group)
                                continue;
                            const int4 q4 = ((const int4 *)s_q8[g])[c];
                            dot[g] = LITOR_DP4A(w.x, q4.x, dot[g]);
                            dot[g] = LITOR_DP4A(w.y, q4.y, dot[g]);
                            dot[g] = LITOR_DP4A(w.z, q4.z, dot[g]);
                            dot[g] = LITOR_DP4A(w.w, q4.w, dot[g]);
                        }
                    }
                    float bias[gr] = {};
                    if (j < a.extent)
                    {
                        const float4 *rbp =
                            (const float4 *)(a.rel_bias + (size_t)j * a.n_rel);
                        for (int r = 0; r < nr4; ++r)
                        {
                            const float4 rb = rbp[r];
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                if (group_t == 0 && g >= group)
                                    continue;
                                const float4 s = ((const float4 *)s_r[g])[r];
                                bias[g] += s.x * rb.x + s.y * rb.y + s.z * rb.z + s.w * rb.w;
                            }
                        }
                    }
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        if (group_t == 0 && g >= group)
                            continue;
                        logit[g] = ks * s_qd[g] * (float)dot[g] + bias[g] - s_sink[g];
                    }
                }
                float pw[gr] = {};
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    const float top = fmaxf(m[g], lanes_max(logit[g]));
                    const float keep = fast_expf(m[g] - top),
                                e = live ? fast_expf(logit[g] - top) : 0.0f;
                    l[g] = l[g] * keep + lanes_sum(e);
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        o[g][u] *= keep;
                    pw[g] = e * vs;
                    m[g] = top;
                }
                const int n = min(lanes, count - base);
                const i8 *vc = (const i8 *)a.v_cache + hk * dec_hd + 4 * lane;
#pragma unroll
                for (int b0 = 0; b0 < lanes; b0 += 4)
                {
                    if (b0 >= n)
                        break;
                    int v4[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                    {
                        const int k = b0 + u;
                        const int at =
                            first - k < 0 ? first - k + a.ring_rows : first - k;
                        v4[u] =
                            k < n ? *(const int *)(vc + (size_t)at * row_bytes) : 0;
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                    {
                        const int k = b0 + u;
                        const u32 vu = (u32)v4[u] ^ 0x80808080u;
                        const float x0 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7650u)) - 8388736.0f;
                        const float x1 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7651u)) - 8388736.0f;
                        const float x2 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7652u)) - 8388736.0f;
                        const float x3 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7653u)) - 8388736.0f;
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            if (group_t == 0 && g >= group)
                                continue;
                            const float pk = __shfl_sync(0xffffffffu, pw[g], k);
                            o[g][0] = fmaf(pk, x0, o[g][0]);
                            o[g][1] = fmaf(pk, x1, o[g][1]);
                            o[g][2] = fmaf(pk, x2, o[g][2]);
                            o[g][3] = fmaf(pk, x3, o[g][3]);
                        }
                    }
                }
            }
            if (n_chunk == 1)
            {
                if (warp == 0)
                    for (int g = 0; g < group; ++g)
                        decode_out(a, hk * group + g, lane, m[g], l[g], o[g]);
                return;
            }
            const int active_w = min(d2_warps, n_chunk - b * d2_warps);
            if (warp < active_w)
            {
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    if (lane == 0)
                        s_m[warp][g] = m[g], s_l[warp][g] = l[g];
                    ((float4 *)s_o[warp][g])[lane] =
                        make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
                }
            }
            __syncthreads();

            float bm = neg_inf, bl = 0.0f, bo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp < group)
            {
                for (int w = 0; w < active_w; ++w)
                    bm = fmaxf(bm, s_m[w][warp]);
                for (int w = 0; w < active_w; ++w)
                {
                    const float e = fast_expf(s_m[w][warp] - bm);
                    bl += e * s_l[w][warp];
                    const float4 ow = ((const float4 *)s_o[w][warp])[lane];
                    bo[0] += e * ow.x, bo[1] += e * ow.y, bo[2] += e * ow.z,
                    bo[3] += e * ow.w;
                }
            }
            if (n_block == 1)
            {
                if (warp < group)
                    decode_out(a, hk * group + warp, lane, bm, bl, bo);
                return;
            }
            if (warp < group)
            {
                float *part =
                    a.scratch + ((size_t)(hk * group + warp) * d2_blocks + b) * (dec_hd + 2);
                if (lane == 0)
                    part[0] = bm, part[1] = bl;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    part[2 + 4 * lane + u] = bo[u];
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
                s_last = atomicAdd(done + hk, 1u) == (unsigned)n_block - 1;
            __syncthreads();
            if (!s_last)
                return;
            __threadfence();

            if (warp < group)
            {
                const float *parts =
                    a.scratch + (size_t)(hk * group + warp) * d2_blocks * (dec_hd + 2);
                const float mc = lane < n_block
                                     ? __ldcg(parts + (size_t)lane * (dec_hd + 2))
                                     : neg_inf;
                const float lc = lane < n_block
                                     ? __ldcg(parts + (size_t)lane * (dec_hd + 2) + 1)
                                     : 0.0f;
                const float gm = lanes_max(mc), wc = fast_expf(mc - gm),
                            gl = lanes_sum(wc * lc);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
                for (int c = 0; c < n_block; ++c)
                {
                    const float w = __shfl_sync(0xffffffffu, wc, c);
                    const float *oc = parts + (size_t)c * (dec_hd + 2) + 2 + 4 * lane;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        acc[u] += w * __ldcg(oc + u);
                }
                decode_out(a, hk * group + warp, lane, gm, gl, acc);
            }
            if (threadIdx.x == 0)
                done[hk] = 0;
        }

        template <bool ro>
        struct ro_tag {};

        template <class T>
        __device__ __forceinline__ fn ld_ro(const T *p, ro_tag<true>) -> T
        {
            return __ldg(p);
        }

        template <class T>
        __device__ __forceinline__ fn ld_ro(const T *p, ro_tag<false>) -> T
        {
            return *p;
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 3)
            attn_decode2_q4_kernel(ink_attn a, const i32 *__restrict__ pos,
                                   int max_chunks, unsigned *done) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ __align__(16) i8 s_q8[gr][dec_hd];
            __shared__ __align__(16) float s_r[gr][attn_rel];
            __shared__ int s_qb[gr][4];
            __shared__ float s_qd[gr], s_sink[gr], s_m[d2_warps][gr], s_l[d2_warps][gr];
            __shared__ __align__(16) float s_o[d2_warps][gr][dec_hd];
            __shared__ bool s_last;
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int p = pos[0];
            const int keys = attn_keys(a, p), kp_min = p - keys + 1;
            const int tile_lo = kp_min >> 5, tile_hi = p >> 5;
            const int n_tiles = tile_hi - tile_lo + 1;
            const int t_chunk = max(1, (n_tiles + max_chunks - 1) / max_chunks);
            const int n_chunk = (n_tiles + t_chunk - 1) / t_chunk,
                      n_block = (n_chunk + d2_warps - 1) / d2_warps;
            if (b >= n_block)
                return;
            if (warp < group)
            {
                const int h = hk * group + warp;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float tau = a.tau ? a.tau[0] : 1.0f;
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                 fmaxf(fabsf(q.z), fabsf(q.w))));
                const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                const signed char c0 = (signed char)__float2int_rn(q.x * iq);
                const signed char c1 = (signed char)__float2int_rn(q.y * iq);
                const signed char c2 = (signed char)__float2int_rn(q.z * iq);
                const signed char c3 = (signed char)__float2int_rn(q.w * iq);
                ((char4 *)s_q8[warp])[lane] = make_char4(c0, c1, c2, c3);
                int bs = (int)c0 + (int)c1 + (int)c2 + (int)c3;
                bs += __shfl_xor_sync(0xffffffffu, bs, 1);
                bs += __shfl_xor_sync(0xffffffffu, bs, 2);
                bs += __shfl_xor_sync(0xffffffffu, bs, 4);
                if ((lane & 7) == 0)
                    s_qb[warp][lane >> 3] = bs * 8;
                if (lane == 0)
                    s_qd[warp] = a.scale * qa * (1.0f / 127.0f);
                const float r =
                    lane < a.n_rel
                        ? a.r[(size_t)h * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                s_r[warp][lane] = r * rf;
                const float sink = a.sink_w ? warp_dot(a.sink_w + (size_t)h * a.n_embd,
                                                       a.sink_x, a.n_embd, lane)
                                            : a.sink[h];
                if (lane == 0)
                    s_sink[warp] = sink;
            }
            else if (a.store && b == 0 && warp == d2_warps - 1)
            {
                kv_store_warp(a.kv, pos, a.n_head_kv, dec_hd, a.ring_rows, a.q_clip,
                              a.kv_eps, hk, lane);
                __threadfence_block();
            }
            __syncthreads();
            const int rev0 = (b * d2_warps + warp) * t_chunk;
            const int t_cnt = min(t_chunk, n_tiles - rev0);
            const int nr4 = a.n_rel >> 2, vgrp = lane >> 3,
                      ring_tiles = a.ring_rows >> 5;
            const size_t tile_stride = (size_t)a.n_head_kv * 2304;
            const u8 *kc_hk = (const u8 *)a.k_cache + (size_t)hk * 2304;
            const u8 *vc_hk = (const u8 *)a.v_cache + (size_t)hk * 2304;
            float m[gr], l[gr], o[gr][4];
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                m[g] = neg_inf, l[g] = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[g][u] = 0.0f;
            }
            for (int dt = 0; dt < t_cnt; ++dt)
            {
                const int tile = tile_hi - (rev0 + dt);
                const int rtile = a.window > 0 ? (tile % ring_tiles) : tile;
                const int kp0 = tile * lanes, kp = kp0 + lane;
                const bool full_tile = (kp0 >= kp_min) && ((kp0 + 31) <= p);
                const bool live = full_tile || (kp >= kp_min && kp <= p);
                const bool fresh = a.store && tile == tile_hi;
                const u8 *kt = kc_hk + (size_t)rtile * tile_stride;
                const u32 *kn = (const u32 *)kt;
                const __half *ksc = (const __half *)(kt + 2048);
                float acc[gr] = {};
                auto scan_k = [&](auto ro)
                {
#pragma unroll
                    for (int grp = 0; grp < 4; ++grp)
                    {
                        const float kd = __half2float(ld_ro(ksc + grp * 32 + lane, ro));
                        const u32 w0 = ld_ro(kn + (grp * 4 + 0) * 32 + lane, ro);
                        const u32 w1 = ld_ro(kn + (grp * 4 + 1) * 32 + lane, ro);
                        const u32 w2 = ld_ro(kn + (grp * 4 + 2) * 32 + lane, ro);
                        const u32 w3 = ld_ro(kn + (grp * 4 + 3) * 32 + lane, ro);
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            if (group_t == 0 && g >= group)
                                continue;
                            const int4 ql = ((const int4 *)(s_q8[g] + grp * 32))[0];
                            const int4 qh = ((const int4 *)(s_q8[g] + grp * 32))[1];
                            int d = LITOR_DP4A((int)(w0 & 0x0f0f0f0fu), ql.x, 0);
                            d = LITOR_DP4A((int)(w1 & 0x0f0f0f0fu), ql.y, d);
                            d = LITOR_DP4A((int)(w2 & 0x0f0f0f0fu), ql.z, d);
                            d = LITOR_DP4A((int)(w3 & 0x0f0f0f0fu), ql.w, d);
                            d = LITOR_DP4A((int)((w0 >> 4) & 0x0f0f0f0fu), qh.x, d);
                            d = LITOR_DP4A((int)((w1 >> 4) & 0x0f0f0f0fu), qh.y, d);
                            d = LITOR_DP4A((int)((w2 >> 4) & 0x0f0f0f0fu), qh.z, d);
                            d = LITOR_DP4A((int)((w3 >> 4) & 0x0f0f0f0fu), qh.w, d);
                            acc[g] = fmaf(kd, (float)(d - s_qb[g][grp]), acc[g]);
                        }
                    }
                };
                if (fresh)
                    scan_k(ro_tag<false>{});
                else
                    scan_k(ro_tag<true>{});
                float logit[gr];
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    logit[g] = (live && (group_t || g < group))
                                   ? fmaf(s_qd[g], acc[g], -s_sink[g])
                                   : neg_inf;
                if (p - (kp0 + 31) < a.extent)
                {
                    const int dist = p - kp;
                    if (live && dist >= 0 && dist < a.extent)
                    {
                        const float4 *rbp =
                            (const float4 *)(a.rel_bias + (size_t)dist * a.n_rel);
                        for (int r = 0; r < nr4; ++r)
                        {
                            const float4 rb = __ldg(rbp + r);
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                if (group_t == 0 && g >= group)
                                    continue;
                                const float4 s = ((const float4 *)s_r[g])[r];
                                logit[g] += s.x * rb.x + s.y * rb.y + s.z * rb.z + s.w * rb.w;
                            }
                        }
                    }
                }
                float pw[gr] = {};
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    const float top = fmaxf(m[g], lanes_max(logit[g]));
                    const float keep = fast_expf(m[g] - top);
                    const float e = live ? fast_expf(logit[g] - top) : 0.0f;
                    l[g] = l[g] * keep + lanes_sum(e);
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        o[g][u] *= keep;
                    pw[g] = e;
                    m[g] = top;
                }
                const u8 *vt = vc_hk + (size_t)rtile * tile_stride;
                const uint2 vraw = fresh ? ((const uint2 *)(vt + 2048))[lane] : __ldg((const uint2 *)(vt + 2048) + lane);
                const float2 vf0 = __half22float2(*(const __half2 *)&vraw.x);
                const float2 vf1 = __half22float2(*(const __half2 *)&vraw.y);
                ((float4 *)s_o[warp][0])[lane] =
                    make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
                __syncwarp();
                const u16 *vn = (const u16 *)vt;
                const float *svs = s_o[warp][0];
                const int k_lo = (tile == tile_lo) ? (kp_min & 31) : 0;
                const int k_hi = (tile == tile_hi) ? ((p & 31) + 1) : lanes;
                auto scan_v = [&](auto ro)
                {
#pragma unroll
                    for (int b0 = 0; b0 < lanes; b0 += 4)
                    {
                        if (b0 + 3 < k_lo)
                            continue;
                        if (b0 >= k_hi)
                            break;
                        u32 v16[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            v16[u] = (k >= k_lo && k < k_hi)
                                         ? (u32)ld_ro(vn + k * 32 + lane, ro)
                                         : 0x8888u;
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            const u32 v = v16[u];
                            const float s = (k >= k_lo && k < k_hi) ? svs[k * 4 + vgrp] : 0.0f;
                            const float x0 =
                                __uint_as_float(0x4B000000u | (v & 0xFu)) - 8388616.0f;
                            const float x1 =
                                __uint_as_float(0x4B000000u | ((v >> 4) & 0xFu)) - 8388616.0f;
                            const float x2 =
                                __uint_as_float(0x4B000000u | ((v >> 8) & 0xFu)) - 8388616.0f;
                            const float x3 =
                                __uint_as_float(0x4B000000u | (v >> 12)) - 8388616.0f;
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                if (group_t == 0 && g >= group)
                                    continue;
                                const float pk = __shfl_sync(0xffffffffu, pw[g], k) * s;
                                o[g][0] = fmaf(pk, x0, o[g][0]);
                                o[g][1] = fmaf(pk, x1, o[g][1]);
                                o[g][2] = fmaf(pk, x2, o[g][2]);
                                o[g][3] = fmaf(pk, x3, o[g][3]);
                            }
                        }
                    }
                };
                if (fresh)
                    scan_v(ro_tag<false>{});
                else
                    scan_v(ro_tag<true>{});
            }
            if (n_chunk == 1)
            {
                if (warp == 0)
                    for (int g = 0; g < group; ++g)
                        decode_out(a, hk * group + g, lane, m[g], l[g], o[g]);
                return;
            }
            __syncthreads();
            const int active_w = min(d2_warps, n_chunk - b * d2_warps);
            if (warp < active_w)
            {
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    if (lane == 0)
                        s_m[warp][g] = m[g], s_l[warp][g] = l[g];
                    ((float4 *)s_o[warp][g])[lane] =
                        make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
                }
            }
            __syncthreads();
            float bm = neg_inf, bl = 0.0f, bo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp < group)
            {
                for (int w = 0; w < active_w; ++w)
                    bm = fmaxf(bm, s_m[w][warp]);
                for (int w = 0; w < active_w; ++w)
                {
                    const float e = fast_expf(s_m[w][warp] - bm);
                    bl += e * s_l[w][warp];
                    const float4 ow = ((const float4 *)s_o[w][warp])[lane];
                    bo[0] += e * ow.x, bo[1] += e * ow.y, bo[2] += e * ow.z,
                    bo[3] += e * ow.w;
                }
            }
            if (n_block == 1)
            {
                if (warp < group)
                    decode_out(a, hk * group + warp, lane, bm, bl, bo);
                return;
            }
            if (warp < group)
            {
                float *part =
                    a.scratch + ((size_t)(hk * group + warp) * d2_blocks + b) * (dec_hd + 2);
                if (lane == 0)
                    part[0] = bm, part[1] = bl;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    part[2 + 4 * lane + u] = bo[u];
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
                s_last = atomicAdd(done + hk, 1u) == (unsigned)n_block - 1;
            __syncthreads();
            if (!s_last)
                return;
            __threadfence();
            if (warp < group)
            {
                const float *parts =
                    a.scratch + (size_t)(hk * group + warp) * d2_blocks * (dec_hd + 2);
                const float mc = lane < n_block
                                     ? __ldcg(parts + (size_t)lane * (dec_hd + 2))
                                     : neg_inf;
                const float lc = lane < n_block
                                     ? __ldcg(parts + (size_t)lane * (dec_hd + 2) + 1)
                                     : 0.0f;
                const float gm = lanes_max(mc), wc = fast_expf(mc - gm),
                            gl = lanes_sum(wc * lc);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
                for (int c = 0; c < n_block; ++c)
                {
                    const float w = __shfl_sync(0xffffffffu, wc, c);
                    const float *oc = parts + (size_t)c * (dec_hd + 2) + 2 + 4 * lane;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        acc[u] += w * __ldcg(oc + u);
                }
                decode_out(a, hk * group + warp, lane, gm, gl, acc);
            }
            if (threadIdx.x == 0)
                done[hk] = 0;
        }

        cx int q4v_blocks = 16;

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 2)
            attn_q4_k_kernel(ink_attn a, const i32 *__restrict__ pos,
                             int max_tiles, float vskip, float wskip,
                             int sub_chunks, float sub_sig) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ __align__(16) i8 s_q8[gr][dec_hd];
            __shared__ __align__(16) float s_r[gr][attn_rel];
            __shared__ int s_qb[gr][4];
            __shared__ int s_qbc[gr][16];
            __shared__ int s_perm[16];
            __shared__ float s_rem_rms[gr];
            __shared__ float s_gm_seed[gr];
            __shared__ float s_lse_seed[d2_warps][gr];
            __shared__ float s_sub_thr[gr];
            __shared__ float s_qd[gr], s_sink[gr];
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int max_chunks = (gridDim.x / a.n_head_kv) * d2_warps;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int p = pos[0];
            const int keys = attn_keys(a, p), n_tiles = (keys + lanes - 1) >> 5;
            const int t_chunk = max(1, (n_tiles + max_chunks - 1) / max_chunks);
            const int n_chunk = (n_tiles + t_chunk - 1) / t_chunk,
                      n_block = (n_chunk + d2_warps - 1) / d2_warps;
            if (b >= n_block)
                return;
            if (warp < group)
            {
                const int h = hk * group + warp;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float tau = a.tau ? a.tau[0] : 1.0f;
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                 fmaxf(fabsf(q.z), fabsf(q.w))));
                const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                const signed char c0 = (signed char)__float2int_rn(q.x * iq);
                const signed char c1 = (signed char)__float2int_rn(q.y * iq);
                const signed char c2 = (signed char)__float2int_rn(q.z * iq);
                const signed char c3 = (signed char)__float2int_rn(q.w * iq);
                ((char4 *)s_q8[warp])[lane] = make_char4(c0, c1, c2, c3);
                int bs = (int)c0 + (int)c1 + (int)c2 + (int)c3;
                bs += __shfl_xor_sync(0xffffffffu, bs, 1);
                bs += __shfl_xor_sync(0xffffffffu, bs, 2);
                bs += __shfl_xor_sync(0xffffffffu, bs, 4);
                if ((lane & 7) == 0)
                    s_qb[warp][lane >> 3] = bs * 8;
                if (lane == 0)
                    s_qd[warp] = a.scale * qa * (1.0f / 127.0f);
                const float r =
                    lane < a.n_rel
                        ? a.r[(size_t)h * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                s_r[warp][lane] = r * rf;
                const float sink = a.sink_w ? warp_dot(a.sink_w + (size_t)h * a.n_embd,
                                                       a.sink_x, a.n_embd, lane)
                                            : a.sink[h];
                if (lane == 0)
                    s_sink[warp] = sink;
            }
            else if (a.store && b == 0 && warp == d2_warps - 1)
            {
                kv_store_warp(a.kv, pos, a.n_head_kv, dec_hd, a.ring_rows, a.q_clip,
                              a.kv_eps, hk, lane);
                __threadfence_block();
            }
            __syncthreads();
            if (sub_chunks > 0 && sub_chunks < 16)
            {
                if (warp == 0 && lane < 16)
                {
                    const int c = lane, grp = c >> 2, q4 = c & 3;
                    float ec = 0.0f;
                    int sq_g[gr];
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        if (group_t == 0 && g >= group)
                        {
                            sq_g[g] = 0;
                            s_qbc[g][c] = 0;
                            continue;
                        }
                        const int ql_c = ((const int *)(s_q8[g] + grp * 32))[q4];
                        const int qh_c = ((const int *)(s_q8[g] + grp * 32 + 16))[q4];
                        s_qbc[g][c] =
                            8 * LITOR_DP4A(0x01010101, ql_c,
                                           LITOR_DP4A(0x01010101, qh_c, 0));
                        const int sq =
                            LITOR_DP4A(ql_c, ql_c, LITOR_DP4A(qh_c, qh_c, 0));
                        sq_g[g] = sq;
                        ec += (s_qd[g] * s_qd[g]) * (float)sq;
                    }
                    int rnk = 0;
#pragma unroll
                    for (int o = 0; o < 16; ++o)
                    {
                        const float eo = __shfl_sync(0x0000ffffu, ec, o);
                        if (eo > ec || (eo == ec && o < c))
                            ++rnk;
                    }
                    s_perm[rnk] = c;
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        float rsq = rnk >= sub_chunks ? (float)sq_g[g] : 0.0f;
                        rsq += __shfl_xor_sync(0x0000ffffu, rsq, 8);
                        rsq += __shfl_xor_sync(0x0000ffffu, rsq, 4);
                        rsq += __shfl_xor_sync(0x0000ffffu, rsq, 2);
                        rsq += __shfl_xor_sync(0x0000ffffu, rsq, 1);
                        if (lane == 0)
                            s_rem_rms[g] = 2.15f * s_qd[g] * sqrtf(rsq);
                    }
                }
                __syncthreads();
            }
            const int rev0 = (b * d2_warps + warp) * t_chunk;
            const int t_cnt = min(t_chunk, n_tiles - rev0);
            const int nr4 = a.n_rel >> 2;
            const size_t tile_stride = (size_t)a.n_head_kv * 2304;
            const u8 *kc_hk = (const u8 *)a.k_cache + (size_t)hk * 2304;
            float *tile_ml = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2) + (size_t)hk * max_tiles * (2 * gr);
            __half *lg_hk = (__half *)a.q4_lg16 + (size_t)hk * max_tiles * (gr * 32);
            if (n_tiles > 128)
            {
                if (threadIdx.x < gr)
                {
                    s_gm_seed[threadIdx.x] = 0.0f;
                    s_sub_thr[threadIdx.x] = neg_inf;
                }
                __syncthreads();
                auto seed_tile = [&](int st, bool rec_lse)
                {
                    if (st < 0 || st >= n_tiles || (a.store && st == n_tiles - 1))
                        return;
                    const int skp0 = st * lanes, skp = skp0 + lane;
                    const bool slive = ((skp0 + 31) <= p) || (skp <= p);
                    const u8 *skt = kc_hk + (size_t)st * tile_stride;
                    const u32 *skn = (const u32 *)skt;
                    const __half *sksc = (const __half *)(skt + 2048);
                    float sacc[gr] = {};
#pragma unroll
                    for (int grp = 0; grp < 4; ++grp)
                    {
                        const float kd = __half2float(__ldg(sksc + grp * 32 + lane));
                        const u32 w0 = __ldg(skn + (grp * 4 + 0) * 32 + lane);
                        const u32 w1 = __ldg(skn + (grp * 4 + 1) * 32 + lane);
                        const u32 w2 = __ldg(skn + (grp * 4 + 2) * 32 + lane);
                        const u32 w3 = __ldg(skn + (grp * 4 + 3) * 32 + lane);
                        const int l0 = (int)(w0 & 0x0f0f0f0fu), h0 = (int)((w0 >> 4) & 0x0f0f0f0fu);
                        const int l1 = (int)(w1 & 0x0f0f0f0fu), h1 = (int)((w1 >> 4) & 0x0f0f0f0fu);
                        const int l2 = (int)(w2 & 0x0f0f0f0fu), h2 = (int)((w2 >> 4) & 0x0f0f0f0fu);
                        const int l3 = (int)(w3 & 0x0f0f0f0fu), h3 = (int)((w3 >> 4) & 0x0f0f0f0fu);
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            if (group_t == 0 && g >= group)
                                continue;
                            const int4 ql = ((const int4 *)(s_q8[g] + grp * 32))[0];
                            const int4 qh = ((const int4 *)(s_q8[g] + grp * 32))[1];
                            int d = LITOR_DP4A(l0, ql.x, 0);
                            d = LITOR_DP4A(l1, ql.y, d);
                            d = LITOR_DP4A(l2, ql.z, d);
                            d = LITOR_DP4A(l3, ql.w, d);
                            d = LITOR_DP4A(h0, qh.x, d);
                            d = LITOR_DP4A(h1, qh.y, d);
                            d = LITOR_DP4A(h2, qh.z, d);
                            d = LITOR_DP4A(h3, qh.w, d);
                            sacc[g] = fmaf(kd, (float)(d - s_qb[g][grp]), sacc[g]);
                        }
                    }
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        if (group_t == 0 && g >= group)
                            continue;
                        float sl = slive ? fmaf(s_qd[g], sacc[g], -s_sink[g]) : neg_inf;
                        const int sdist = p - skp;
                        if (slive && sdist >= 0 && sdist < a.extent)
                        {
                            const float4 *rbp = (const float4 *)(a.rel_bias + (size_t)sdist * a.n_rel);
                            for (int r = 0; r < nr4; ++r)
                            {
                                const float4 rb = __ldg(rbp + r);
                                const float4 sr = ((const float4 *)s_r[g])[r];
                                sl += sr.x * rb.x + sr.y * rb.y + sr.z * rb.z + sr.w * rb.w;
                            }
                        }
                        const float sm = lanes_max(sl);
                        const float ssum = lanes_sum(slive ? fast_expf(sl - sm) : 0.0f);
                        if (lane == 0)
                        {
                            if (rec_lse)
                                s_lse_seed[warp][g] = sm + logf(fmaxf(ssum, 1e-20f));
                            if (sm > 0.0f)
                                atomicMax((int *)&s_gm_seed[g], (int)__float_as_uint(sm));
                        }
                    }
                };
                const int st_bg = 4 + ((warp + 1) * (n_tiles - 68)) / (d2_warps + 1);
                seed_tile(st_bg, true);
                if (warp < 4)
                    seed_tile(warp == 0 ? 0 : (n_tiles - 1 - warp), false);
                __syncthreads();
                if (warp == 0 && lane < d2_warps)
                {
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        if (group_t == 0 && g >= group)
                            continue;
                        const float v = s_lse_seed[lane][g];
                        int hi = 0;
#pragma unroll
                        for (int o = 0; o < d2_warps; ++o)
                        {
                            const float vo = __shfl_sync(0x000000ffu, v, o);
                            if (vo > v || (vo == v && o < lane))
                                ++hi;
                        }
                        const float bv = hi >= 2 ? v : neg_inf;
                        float bm = bv;
                        bm = fmaxf(bm, __shfl_xor_sync(0x000000ffu, bm, 4));
                        bm = fmaxf(bm, __shfl_xor_sync(0x000000ffu, bm, 2));
                        bm = fmaxf(bm, __shfl_xor_sync(0x000000ffu, bm, 1));
                        float bs = hi >= 2 ? fast_expf(bv - bm) : 0.0f;
                        bs += __shfl_xor_sync(0x000000ffu, bs, 4);
                        bs += __shfl_xor_sync(0x000000ffu, bs, 2);
                        bs += __shfl_xor_sync(0x000000ffu, bs, 1);
                        if (lane == 0)
                        {
                            const float lz_bg = bm + logf(fmaxf(bs * ((float)n_tiles * (1.0f / 6.0f)), 1e-20f));
                            s_sub_thr[g] = lz_bg - (wskip > 0.0f ? wskip : 7.5f);
                        }
                    }
                }
                __syncthreads();
            }
            float wmax[gr];
            float sub_thr[gr];
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                wmax[g] = n_tiles > 128 ? s_gm_seed[g] : neg_inf;
                sub_thr[g] = n_tiles > 128 ? s_sub_thr[g] : neg_inf;
            }
            for (int dt = 0; dt < t_cnt; ++dt)
            {
                const int tile = (n_tiles - 1) - (rev0 + dt);
                const int kp0 = tile * lanes, kp = kp0 + lane;
                const bool full_tile = (kp0 + 31) <= p;
                const bool live = full_tile || (kp <= p);
                const bool fresh = a.store && tile == n_tiles - 1;
                const bool near_rel = (p - (kp0 + 31)) < a.extent;
                const u8 *kt = kc_hk + (size_t)tile * tile_stride;
                const u32 *kn = (const u32 *)kt;
                const __half *ksc = (const __half *)(kt + 2048);
                float acc[gr] = {};
                float logit[gr];
                bool did_full = true;
                float kd_max = 0.0f;
                if (sub_chunks > 0 && sub_chunks < 16 && n_tiles > 128 && !fresh && !near_rel && tile >= 4 && tile < n_tiles - 64)
                {
                    auto add_chunk = [&](int r)
                    {
                        const int c = s_perm[r], grp = c >> 2, q4 = c & 3;
                        const float kd_c = __half2float(__ldg(ksc + grp * 32 + lane));
                        kd_max = fmaxf(kd_max, kd_c);
                        const u32 wc = __ldg(kn + c * 32 + lane);
                        const int wl = (int)(wc & 0x0f0f0f0fu);
                        const int wh = (int)((wc >> 4) & 0x0f0f0f0fu);
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            if (group_t == 0 && g >= group)
                                continue;
                            const int ql_c = ((const int *)(s_q8[g] + grp * 32))[q4];
                            const int qh_c = ((const int *)(s_q8[g] + grp * 32 + 16))[q4];
                            const int d = LITOR_DP4A(wl, ql_c, LITOR_DP4A(wh, qh_c, 0));
                            acc[g] = fmaf(kd_c, (float)(d - s_qbc[g][c]), acc[g]);
                        }
                    };
                    if (sub_chunks == 2)
                    {
                        add_chunk(0);
                        add_chunk(1);
                    }
                    else if (sub_chunks == 3)
                    {
                        add_chunk(0);
                        add_chunk(1);
                        add_chunk(2);
                    }
                    else
                    {
                        for (int r = 0; r < sub_chunks; ++r)
                            add_chunk(r);
                    }
                    bool need_rest = false;
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        if (group_t == 0 && g >= group)
                            continue;
                        const float est = fmaf(s_qd[g], acc[g], -s_sink[g]);
                        const float thr_g = fmaxf(sub_thr[g], fmaxf(0.0f, wmax[g]) - vskip);
                        if (live && est + sub_sig * kd_max * s_rem_rms[g] >= thr_g)
                            need_rest = true;
                    }
                    if (__any_sync(0xffffffffu, need_rest))
                    {
                        for (int r = sub_chunks; r < 16; ++r)
                            add_chunk(r);
                    }
                    else
                    {
                        did_full = false;
                    }
                }
                else
                {
                    auto scan_k = [&](auto ro)
                    {
#pragma unroll
                        for (int grp = 0; grp < 4; ++grp)
                        {
                            const float kd = __half2float(ld_ro(ksc + grp * 32 + lane, ro));
                            const u32 w0 = ld_ro(kn + (grp * 4 + 0) * 32 + lane, ro);
                            const u32 w1 = ld_ro(kn + (grp * 4 + 1) * 32 + lane, ro);
                            const u32 w2 = ld_ro(kn + (grp * 4 + 2) * 32 + lane, ro);
                            const u32 w3 = ld_ro(kn + (grp * 4 + 3) * 32 + lane, ro);
                            const int l0 = (int)(w0 & 0x0f0f0f0fu), h0 = (int)((w0 >> 4) & 0x0f0f0f0fu);
                            const int l1 = (int)(w1 & 0x0f0f0f0fu), h1 = (int)((w1 >> 4) & 0x0f0f0f0fu);
                            const int l2 = (int)(w2 & 0x0f0f0f0fu), h2 = (int)((w2 >> 4) & 0x0f0f0f0fu);
                            const int l3 = (int)(w3 & 0x0f0f0f0fu), h3 = (int)((w3 >> 4) & 0x0f0f0f0fu);
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                if (group_t == 0 && g >= group)
                                    continue;
                                const int4 ql = ((const int4 *)(s_q8[g] + grp * 32))[0];
                                const int4 qh = ((const int4 *)(s_q8[g] + grp * 32))[1];
                                int d = LITOR_DP4A(l0, ql.x, 0);
                                d = LITOR_DP4A(l1, ql.y, d);
                                d = LITOR_DP4A(l2, ql.z, d);
                                d = LITOR_DP4A(l3, ql.w, d);
                                d = LITOR_DP4A(h0, qh.x, d);
                                d = LITOR_DP4A(h1, qh.y, d);
                                d = LITOR_DP4A(h2, qh.z, d);
                                d = LITOR_DP4A(h3, qh.w, d);
                                acc[g] = fmaf(kd, (float)(d - s_qb[g][grp]), acc[g]);
                            }
                        }
                    };
                    if (fresh)
                        scan_k(ro_tag<false>{});
                    else
                        scan_k(ro_tag<true>{});
                }
                if (did_full)
                {
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                        logit[g] = live ? fmaf(s_qd[g], acc[g], -s_sink[g]) : neg_inf;
                    if (near_rel)
                    {
                        const int dist = p - kp;
                        if (live && dist >= 0 && dist < a.extent)
                        {
                            const float4 *rbp =
                                (const float4 *)(a.rel_bias + (size_t)dist * a.n_rel);
                            for (int r = 0; r < nr4; ++r)
                            {
                                const float4 rb = __ldg(rbp + r);
#pragma unroll
                                for (int g = 0; g < gr; ++g)
                                {
                                    if (group_t == 0 && g >= group)
                                        continue;
                                    const float4 s = ((const float4 *)s_r[g])[r];
                                    logit[g] += s.x * rb.x + s.y * rb.y + s.z * rb.z + s.w * rb.w;
                                }
                            }
                        }
                    }
                }
                else
                {
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        const float sig = kd_max * s_rem_rms[g];
                        const float corr = fminf(0.5f * sig * sig, 0.45f * sub_sig * sig);
                        logit[g] = live ? (fmaf(s_qd[g], acc[g], -s_sink[g]) + corr) : neg_inf;
                    }
                }
                float *ml = tile_ml + (size_t)tile * (2 * gr);
                __half *lg_t = lg_hk + (size_t)tile * (gr * 32);
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    const float tm = lanes_max(logit[g]);
                    const float tl = lanes_sum(live ? fast_expf(logit[g] - tm) : 0.0f);
                    const float nw = did_full ? fmaxf(wmax[g], tm) : wmax[g];
                    if (lane == 0)
                    {
                        ml[g] = did_full ? tm : (tm - 16.0f);
                        ml[gr + g] = did_full ? tl : (tl * 8886110.5f);
                    }
                    wmax[g] = nw;
                    if (did_full && tm >= fmaxf(0.0f, nw) - vskip)
                        lg_t[g * 32 + lane] = __float2half(live ? logit[g] : -65504.0f);
                }
            }
            if (lane == 0)
            {
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    if (wmax[g] > 0.0f)
                        atomicMax(a.q4_gm + hk * 4 + g, (int)__float_as_uint(wmax[g]));
            }
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes)
            attn_q4_prep_kernel(ink_attn a, const i32 *__restrict__ pos, int max_tiles,
                                float vskip, float wskip, float vfloor) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ float s_gm[gr], s_l[d2_warps][gr], s_thr[gr];
            __shared__ int s_cnt;
            const int hk = blockIdx.x, tid = threadIdx.x, warp = tid >> 5,
                      lane = tid & 31;
            const int p = pos[0], keys = attn_keys(a, p),
                      n_tiles = (keys + lanes - 1) >> 5;
            if (tid < gr)
                s_gm[tid] = __uint_as_float((unsigned)a.q4_gm[hk * 4 + tid]);
            if (tid == 0)
                s_cnt = 0;
            __syncthreads();
            const float *ml_base = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2);
            const float *tile_ml = ml_base + (size_t)hk * max_tiles * (2 * gr);
            float *prep = const_cast<float *>(ml_base) + (size_t)a.n_head_kv * max_tiles * (2 * gr);
            float *q4_l = prep;
            float *q4_thr = prep + a.n_head;
            int *q4_cnt = (int *)(prep + 2 * a.n_head);
            int *q4_act = q4_cnt + a.n_head_kv + (size_t)hk * max_tiles;
            float gm[gr], l[gr];
#pragma unroll
            for (int g = 0; g < gr; ++g)
                gm[g] = s_gm[g], l[g] = 0.0f;
            for (int tile = tid; tile < n_tiles; tile += d2_warps * lanes)
            {
                const float *ml = tile_ml + (size_t)tile * (2 * gr);
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    l[g] += ml[gr + g] * fast_expf(ml[g] - gm[g]);
            }
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                const float wl = lanes_sum(l[g]);
                if (lane == 0)
                    s_l[warp][g] = wl;
            }
            __syncthreads();
            if (tid < gr)
            {
                const float gmt = s_gm[tid];
                float lt = 0.0f;
#pragma unroll
                for (int w = 0; w < d2_warps; ++w)
                    lt += s_l[w][tid];
                float thr = gmt - vskip;
                if (wskip > 0.0f)
                {
                    const float log_z = gmt + logf(lt + fast_expf(-gmt));
                    thr = fminf(gmt - vfloor, fmaxf(thr, log_z - wskip));
                }
                s_thr[tid] = thr;
                q4_l[hk * gr + tid] = lt;
                q4_thr[hk * gr + tid] = thr;
            }
            __syncthreads();
            float thr[gr];
#pragma unroll
            for (int g = 0; g < gr; ++g)
                thr[g] = s_thr[g];
            const int n_iter = (n_tiles + d2_warps * lanes - 1) / (d2_warps * lanes);
            for (int it = 0; it < n_iter; ++it)
            {
                const int tile = it * (d2_warps * lanes) + tid;
                int mask = 0;
                if (tile < n_tiles)
                {
                    const float *ml = tile_ml + (size_t)tile * (2 * gr);
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                        if (ml[g] >= thr[g])
                            mask |= (1 << g);
                }
                const unsigned bm = __ballot_sync(0xffffffffu, mask != 0);
                int base = 0;
                if (lane == 0 && bm)
                    base = atomicAdd(&s_cnt, __popc(bm));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (mask)
                    q4_act[base + __popc(bm & ((1u << lane) - 1))] =
                        tile | (mask << 24);
            }
            __syncthreads();
            if (tid == 0)
            {
                q4_cnt[hk] = s_cnt;
                float *pool_base = (float *)( const_cast<int *>( (const int *)(prep + 2 * a.n_head) + a.n_head_kv ) + (size_t)a.n_head_kv * max_tiles );
                pool_base[hk] = 1.0f;
                pool_base[a.n_head_kv + hk] = 0.0f;
            }
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 3)
            attn_q4_pool_kernel(ink_attn a, const i32 *__restrict__ pos,
                                int max_tiles) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ __align__(16) i8 s_q8[gr][dec_hd];
            __shared__ int s_qb[gr][4];
            __shared__ float s_qd[gr];
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int grid_b = gridDim.x / a.n_head_kv;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int p = pos[0], keys = attn_keys(a, p),
                      n_tiles = (keys + lanes - 1) >> 5;
            if (a.store && b == 0 && warp == d2_warps - 1)
            {
                kv_store_warp(a.kv, pos, a.n_head_kv, dec_hd, a.ring_rows, a.q_clip,
                              a.kv_eps, hk, lane);
            }
            const int recent_t = max(64, ((a.extent + 31) >> 5) + 2);
            const int int_hi = n_tiles - recent_t;
            if (n_tiles <= 256 || int_hi <= 4)
                return;
            if (warp < group)
            {
                const int h = hk * group + warp;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float tau = a.tau ? a.tau[0] : 1.0f;
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                 fmaxf(fabsf(q.z), fabsf(q.w))));
                const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                const signed char c0 = (signed char)__float2int_rn(q.x * iq);
                const signed char c1 = (signed char)__float2int_rn(q.y * iq);
                const signed char c2 = (signed char)__float2int_rn(q.z * iq);
                const signed char c3 = (signed char)__float2int_rn(q.w * iq);
                ((char4 *)s_q8[warp])[lane] = make_char4(c0, c1, c2, c3);
                int bs = (int)c0 + (int)c1 + (int)c2 + (int)c3;
                bs += __shfl_xor_sync(0xffffffffu, bs, 1);
                bs += __shfl_xor_sync(0xffffffffu, bs, 2);
                bs += __shfl_xor_sync(0xffffffffu, bs, 4);
                if ((lane & 7) == 0)
                    s_qb[warp][lane >> 3] = bs * 8;
                if (lane == 0)
                    s_qd[warp] = a.scale * qa * (1.0f / 127.0f);
            }
            __syncthreads();
            const int max_subs = (a.ring_rows >> 5) * 2;
            const u8 *kp_q_hk = (const u8 *)a.k_pool + (size_t)hk * max_subs * 64;
            const __half *kp_s_hk = (const __half *)((const u8 *)a.k_pool + (size_t)a.n_head_kv * max_subs * 64 + (size_t)hk * max_subs * 8);
            float *ml_base = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2);
            float *prep = ml_base + (size_t)a.n_head_kv * max_tiles * (2 * gr);
            int *q4_cnt = (int *)(prep + 2 * a.n_head);
            int *q4_act_base = q4_cnt + a.n_head_kv;
            float *pool_base = (float *)(q4_act_base + (size_t)a.n_head_kv * max_tiles);
            int *q4_cand_base = (int *)(pool_base + 2 * a.n_head_kv) + a.n_head_kv;
            float *pool_sc = (float *)(q4_cand_base + (size_t)a.n_head_kv * max_tiles) + (size_t)(hk * gr) * max_tiles;
            const int n_quads = ((int_hi - 4) + 3) >> 2;
            const int h_off = lane >> 2, grp = lane & 3;
            for (int qi = b * d2_warps + warp; qi < n_quads; qi += grid_b * d2_warps)
            {
                const int tile = 4 + qi * 4 + (h_off >> 1);
                const bool valid = tile < int_hi;
                const int sub = valid ? (tile * 2 + (h_off & 1)) : 8;
                const int4 kw = __ldg(((const int4 *)kp_q_hk) + (size_t)sub * 4 + grp);
                const float kd = __half2float(__ldg(kp_s_hk + (size_t)sub * 4 + grp));
                const int l0 = kw.x & 0x0f0f0f0f, h0 = (kw.x >> 4) & 0x0f0f0f0f;
                const int l1 = kw.y & 0x0f0f0f0f, h1 = (kw.y >> 4) & 0x0f0f0f0f;
                const int l2 = kw.z & 0x0f0f0f0f, h2 = (kw.z >> 4) & 0x0f0f0f0f;
                const int l3 = kw.w & 0x0f0f0f0f, h3 = (kw.w >> 4) & 0x0f0f0f0f;
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    const int4 ql = ((const int4 *)(s_q8[g] + grp * 32))[0];
                    const int4 qh = ((const int4 *)(s_q8[g] + grp * 32))[1];
                    int d = LITOR_DP4A(l0, ql.x, 0);
                    d = LITOR_DP4A(l1, ql.y, d);
                    d = LITOR_DP4A(l2, ql.z, d);
                    d = LITOR_DP4A(l3, ql.w, d);
                    d = LITOR_DP4A(h0, qh.x, d);
                    d = LITOR_DP4A(h1, qh.y, d);
                    d = LITOR_DP4A(h2, qh.z, d);
                    d = LITOR_DP4A(h3, qh.w, d);
                    float sc = kd * (float)(d - s_qb[g][grp]);
                    sc += __shfl_xor_sync(0xffffffffu, sc, 1);
                    sc += __shfl_xor_sync(0xffffffffu, sc, 2);
                    const float sc_pair = __shfl_xor_sync(0xffffffffu, sc, 4);
                    const float tsc = fmaxf(sc, sc_pair) * s_qd[g];
                    if (valid && (lane & 7) == 0)
                        pool_sc[(size_t)g * max_tiles + tile] = tsc;
                }
            }
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes)
            attn_q4_select_kernel(ink_attn a, const i32 *__restrict__ pos,
                                  int max_tiles, int top_k) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ u32 s_bmap[256], s_lm[256];
            __shared__ float s_wmn[d2_warps], s_wmx[d2_warps], s_lo, s_hi;
            __shared__ int s_wc[d2_warps], s_take, s_nb_take, s_wsum[d2_warps];
            const int hk = blockIdx.x, tid = threadIdx.x, warp = tid >> 5,
                      lane = tid & 31;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int p = pos[0], keys = attn_keys(a, p),
                      n_tiles = (keys + lanes - 1) >> 5;
            float *ml_base = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2);
            float *prep = ml_base + (size_t)a.n_head_kv * max_tiles * (2 * gr);
            int *q4_cnt = (int *)(prep + 2 * a.n_head);
            int *q4_act_base = q4_cnt + a.n_head_kv;
            float *pool_base = (float *)(q4_act_base + (size_t)a.n_head_kv * max_tiles);
            float *q4_bg_mult = pool_base;
            float *q4_log_bg = pool_base + a.n_head_kv;
            int *q4_cand_cnt = (int *)(pool_base + 2 * a.n_head_kv);
            int *q4_cand_hk = q4_cand_cnt + a.n_head_kv + (size_t)hk * max_tiles;
            const float *pool_sc = (const float *)(q4_cand_cnt + a.n_head_kv + (size_t)a.n_head_kv * max_tiles) + (size_t)(hk * gr) * max_tiles;
            const int recent_t = max(64, ((a.extent + 31) >> 5) + 2);
            const int int_hi = n_tiles - recent_t;
            if (n_tiles <= 256 || int_hi <= 4)
            {
                for (int t = tid; t < n_tiles; t += d2_warps * lanes)
                    q4_cand_hk[t] = t;
                if (tid == 0)
                {
                    q4_cand_cnt[hk] = n_tiles;
                    q4_bg_mult[hk] = 1.0f;
                    q4_log_bg[hk] = 0.0f;
                }
                return;
            }
            s_bmap[tid] = 0u;
            s_lm[tid] = 0u;
            __syncthreads();
            if (tid < 4 && tid < n_tiles)
                atomicOr(&s_bmap[tid >> 5], 1u << (tid & 31));
            for (int t = int_hi + tid; t < n_tiles; t += d2_warps * lanes)
                atomicOr(&s_bmap[t >> 5], 1u << (t & 31));
            __syncthreads();
            const int top_nb = min(20, max(8, top_k / 2));
            for (int g = 0; g < gr; ++g)
            {
                if (group_t == 0 && g >= group)
                    continue;
                const float *scg = pool_sc + (size_t)g * max_tiles;
                float mn = 1e30f, mx = -1e30f;
                for (int t = 4 + tid; t < int_hi; t += d2_warps * lanes)
                {
                    const float v = scg[t];
                    mn = fminf(mn, v);
                    mx = fmaxf(mx, v);
                }
                for (int o = 16; o > 0; o >>= 1)
                {
                    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                }
                if (lane == 0)
                {
                    s_wmn[warp] = mn;
                    s_wmx[warp] = mx;
                }
                __syncthreads();
                if (tid == 0)
                {
                    float gmn = s_wmn[0], gmx = s_wmx[0];
                    for (int w = 1; w < d2_warps; ++w)
                    {
                        gmn = fminf(gmn, s_wmn[w]);
                        gmx = fmaxf(gmx, s_wmx[w]);
                    }
                    s_lo = gmn;
                    s_hi = gmx;
                }
                __syncthreads();
                auto find_thr = [&](int target) -> float
                {
                    float lo = s_lo, hi = s_hi;
                    for (int it = 0; it < 10; ++it)
                    {
                        const float mid = 0.5f * (lo + hi);
                        int c = 0;
                        for (int t = 4 + tid; t < int_hi; t += d2_warps * lanes)
                            c += scg[t] >= mid;
                        for (int o = 16; o > 0; o >>= 1)
                            c += __shfl_xor_sync(0xffffffffu, c, o);
                        if (lane == 0)
                            s_wc[warp] = c;
                        __syncthreads();
                        int tot = 0;
                        for (int w = 0; w < d2_warps; ++w)
                            tot += s_wc[w];
                        if (tot > target)
                            lo = mid;
                        else
                            hi = mid;
                        __syncthreads();
                    }
                    return 0.5f * (lo + hi);
                };
                const float thr_k = find_thr(top_k);
                const float thr_nb = find_thr(top_nb);
                if (tid == 0)
                {
                    s_take = 0;
                    s_nb_take = 0;
                }
                __syncthreads();
                for (int t = 4 + tid; t < int_hi; t += d2_warps * lanes)
                {
                    const float v = scg[t];
                    if (v >= thr_k && atomicAdd(&s_take, 1) < top_k + 16)
                        atomicOr(&s_bmap[t >> 5], 1u << (t & 31));
                    if (v >= thr_nb && atomicAdd(&s_nb_take, 1) < top_nb + 8)
                    {
                        if (t - 1 >= 4)
                            atomicOr(&s_bmap[(t - 1) >> 5], 1u << ((t - 1) & 31));
                        if (t + 1 < int_hi)
                            atomicOr(&s_bmap[(t + 1) >> 5], 1u << ((t + 1) & 31));
                    }
                }
                __syncthreads();
            }
            int my_int = 0;
            {
                const int t0 = tid << 5, t1 = t0 + 32;
                if (t1 > 4 && t0 < int_hi)
                {
                    u32 w = s_bmap[tid];
                    if (t0 < 4)
                        w &= ~((1u << (4 - t0)) - 1u);
                    if (t1 > int_hi)
                        w &= (1u << (int_hi - t0)) - 1u;
                    my_int = __popc(w);
                }
            }
            for (int o = 16; o > 0; o >>= 1)
                my_int += __shfl_xor_sync(0xffffffffu, my_int, o);
            if (lane == 0)
                s_wc[warp] = my_int;
            __syncthreads();
            int marked_int = 0;
            for (int w = 0; w < d2_warps; ++w)
                marked_int += s_wc[w];
            const int unmarked_int = max(0, (int_hi - 4) - marked_int);
            if (tid < 32 && unmarked_int > 0)
            {
                const int span = int_hi - 4;
                const int st0 = 4 + (tid * span) / 32;
                const int st1 = max(st0 + 1, 4 + ((tid + 1) * span) / 32);
                for (int t = st0; t < st1 && t < int_hi; ++t)
                {
                    const u32 bit = 1u << (t & 31);
                    if ((s_bmap[t >> 5] & bit) == 0u)
                    {
                        atomicOr(&s_bmap[t >> 5], bit);
                        atomicOr(&s_lm[t >> 5], bit);
                        break;
                    }
                }
            }
            __syncthreads();
            int lm_pc = __popc(s_lm[tid]);
            for (int o = 16; o > 0; o >>= 1)
                lm_pc += __shfl_xor_sync(0xffffffffu, lm_pc, o);
            if (lane == 0)
                s_wc[warp] = lm_pc;
            __syncthreads();
            if (tid == 0)
            {
                int n_lm = 0;
                for (int w = 0; w < d2_warps; ++w)
                    n_lm += s_wc[w];
                const float mult =
                    n_lm > 0 ? fmaxf(1.0f, (float)unmarked_int / (float)n_lm) : 1.0f;
                q4_bg_mult[hk] = mult;
                q4_log_bg[hk] = logf(mult);
            }
            const u32 bw = (tid << 5) < n_tiles ? s_bmap[tid] : 0u;
            const int pc = __popc(bw);
            int pref = pc;
            for (int o = 1; o < 32; o <<= 1)
            {
                const int v = __shfl_up_sync(0xffffffffu, pref, o);
                if (lane >= o)
                    pref += v;
            }
            if (lane == 31)
                s_wsum[warp] = pref;
            __syncthreads();
            int wbase = 0;
            for (int w = 0; w < warp; ++w)
                wbase += s_wsum[w];
            int out_at = wbase + (pref - pc);
            u32 rem = bw;
            const u32 lmw = s_lm[tid];
            while (rem)
            {
                const int bit = __ffs(rem) - 1;
                rem &= rem - 1u;
                const int tile = (tid << 5) | bit;
                if (tile < n_tiles)
                    q4_cand_hk[out_at++] = tile | (((lmw >> bit) & 1u) << 23);
            }
            if (tid == 255)
                q4_cand_cnt[hk] = out_at;
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 3)
            attn_q4_cand_k_kernel(ink_attn a, const i32 *__restrict__ pos,
                                  int max_tiles) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ __align__(16) i8 s_q8[gr][dec_hd];
            __shared__ __align__(16) float s_r[gr][attn_rel];
            __shared__ int s_qb[gr][4];
            __shared__ float s_qd[gr], s_sink[gr];
            __shared__ int s_n_cand;
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int grid_b = gridDim.x / a.n_head_kv;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int p = pos[0];
            float *ml_base = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2);
            float *tile_ml = ml_base + (size_t)hk * max_tiles * (2 * gr);
            float *prep = ml_base + (size_t)a.n_head_kv * max_tiles * (2 * gr);
            int *q4_cnt = (int *)(prep + 2 * a.n_head);
            int *q4_act_base = q4_cnt + a.n_head_kv;
            float *pool_base = (float *)(q4_act_base + (size_t)a.n_head_kv * max_tiles);
            const int *q4_cand_cnt = (const int *)(pool_base + 2 * a.n_head_kv);
            const int *q4_cand_hk = q4_cand_cnt + a.n_head_kv + (size_t)hk * max_tiles;
            if (threadIdx.x == 0)
                s_n_cand = q4_cand_cnt[hk];
            if (warp < group)
            {
                const int h = hk * group + warp;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float tau = a.tau ? a.tau[0] : 1.0f;
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                 fmaxf(fabsf(q.z), fabsf(q.w))));
                const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                const signed char c0 = (signed char)__float2int_rn(q.x * iq);
                const signed char c1 = (signed char)__float2int_rn(q.y * iq);
                const signed char c2 = (signed char)__float2int_rn(q.z * iq);
                const signed char c3 = (signed char)__float2int_rn(q.w * iq);
                ((char4 *)s_q8[warp])[lane] = make_char4(c0, c1, c2, c3);
                int bs = (int)c0 + (int)c1 + (int)c2 + (int)c3;
                bs += __shfl_xor_sync(0xffffffffu, bs, 1);
                bs += __shfl_xor_sync(0xffffffffu, bs, 2);
                bs += __shfl_xor_sync(0xffffffffu, bs, 4);
                if ((lane & 7) == 0)
                    s_qb[warp][lane >> 3] = bs * 8;
                if (lane == 0)
                    s_qd[warp] = a.scale * qa * (1.0f / 127.0f);
                const float r =
                    lane < a.n_rel
                        ? a.r[(size_t)h * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                s_r[warp][lane] = r * rf;
                const float sink = a.sink_w ? warp_dot(a.sink_w + (size_t)h * a.n_embd,
                                                       a.sink_x, a.n_embd, lane)
                                            : a.sink[h];
                if (lane == 0)
                    s_sink[warp] = sink;
            }
            __syncthreads();
            const int n_cand = s_n_cand;
            const int w_id = b * d2_warps + warp, w_stride = grid_b * d2_warps;
            if (w_id >= n_cand)
                return;
            const int nr4 = a.n_rel >> 2;
            const size_t tile_stride = (size_t)a.n_head_kv * 2304;
            const u8 *kc_hk = (const u8 *)a.k_cache + (size_t)hk * 2304;
            __half *lg_hk = (__half *)a.q4_lg16 + (size_t)hk * max_tiles * (gr * 32);
            float wmax[gr];
#pragma unroll
            for (int g = 0; g < gr; ++g)
                wmax[g] = neg_inf;
            for (int idx = w_id; idx < n_cand; idx += w_stride)
            {
                const int tile = q4_cand_hk[idx] & 0x7FFFFF;
                const int kp0 = tile * lanes, kp = kp0 + lane;
                const bool full_tile = (kp0 + 31) <= p;
                const bool live = full_tile || (kp <= p);
                const u8 *kt = kc_hk + (size_t)tile * tile_stride;
                const u32 *kn = (const u32 *)kt;
                const __half *ksc = (const __half *)(kt + 2048);
                float acc[gr] = {};
#pragma unroll
                for (int grp = 0; grp < 4; ++grp)
                {
                    const float kd = __half2float(__ldg(ksc + grp * 32 + lane));
                    const u32 w0 = __ldg(kn + (grp * 4 + 0) * 32 + lane);
                    const u32 w1 = __ldg(kn + (grp * 4 + 1) * 32 + lane);
                    const u32 w2 = __ldg(kn + (grp * 4 + 2) * 32 + lane);
                    const u32 w3 = __ldg(kn + (grp * 4 + 3) * 32 + lane);
                    const int l0 = (int)(w0 & 0x0f0f0f0fu), h0 = (int)((w0 >> 4) & 0x0f0f0f0fu);
                    const int l1 = (int)(w1 & 0x0f0f0f0fu), h1 = (int)((w1 >> 4) & 0x0f0f0f0fu);
                    const int l2 = (int)(w2 & 0x0f0f0f0fu), h2 = (int)((w2 >> 4) & 0x0f0f0f0fu);
                    const int l3 = (int)(w3 & 0x0f0f0f0fu), h3 = (int)((w3 >> 4) & 0x0f0f0f0fu);
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                    {
                        if (group_t == 0 && g >= group)
                            continue;
                        const int4 ql = ((const int4 *)(s_q8[g] + grp * 32))[0];
                        const int4 qh = ((const int4 *)(s_q8[g] + grp * 32))[1];
                        int d = LITOR_DP4A(l0, ql.x, 0);
                        d = LITOR_DP4A(l1, ql.y, d);
                        d = LITOR_DP4A(l2, ql.z, d);
                        d = LITOR_DP4A(l3, ql.w, d);
                        d = LITOR_DP4A(h0, qh.x, d);
                        d = LITOR_DP4A(h1, qh.y, d);
                        d = LITOR_DP4A(h2, qh.z, d);
                        d = LITOR_DP4A(h3, qh.w, d);
                        acc[g] = fmaf(kd, (float)(d - s_qb[g][grp]), acc[g]);
                    }
                }
                float logit[gr];
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    logit[g] = live ? fmaf(s_qd[g], acc[g], -s_sink[g]) : neg_inf;
                if ((p - (kp0 + 31)) < a.extent)
                {
                    const int dist = p - kp;
                    if (live && dist >= 0 && dist < a.extent)
                    {
                        const float4 *rbp =
                            (const float4 *)(a.rel_bias + (size_t)dist * a.n_rel);
                        for (int r = 0; r < nr4; ++r)
                        {
                            const float4 rb = __ldg(rbp + r);
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                if (group_t == 0 && g >= group)
                                    continue;
                                const float4 s = ((const float4 *)s_r[g])[r];
                                logit[g] += s.x * rb.x + s.y * rb.y + s.z * rb.z + s.w * rb.w;
                            }
                        }
                    }
                }
                float *ml = tile_ml + (size_t)idx * (2 * gr);
                __half *lg_t = lg_hk + (size_t)tile * (gr * 32);
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    const float tm = lanes_max(logit[g]);
                    const float tl = lanes_sum(live ? fast_expf(logit[g] - tm) : 0.0f);
                    if (lane == 0)
                    {
                        ml[g] = tm;
                        ml[gr + g] = tl;
                    }
                    wmax[g] = fmaxf(wmax[g], tm);
                    lg_t[g * 32 + lane] = __float2half(live ? logit[g] : -65504.0f);
                }
            }
            if (lane == 0)
            {
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    if (wmax[g] > 0.0f)
                        atomicMax(a.q4_gm + hk * 4 + g, (int)__float_as_uint(wmax[g]));
            }
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes)
            attn_q4_cand_prep_kernel(ink_attn a, int max_tiles, float vskip,
                                     float wskip, float vfloor) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ float s_gm[gr], s_l[d2_warps][gr], s_thr[gr], s_bg_mult, s_log_bg;
            __shared__ int s_cnt, s_n_cand;
            const int hk = blockIdx.x, tid = threadIdx.x, warp = tid >> 5,
                      lane = tid & 31;
            const float *ml_base = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2);
            const float *tile_ml = ml_base + (size_t)hk * max_tiles * (2 * gr);
            float *prep = const_cast<float *>(ml_base) + (size_t)a.n_head_kv * max_tiles * (2 * gr);
            float *q4_l = prep;
            float *q4_thr = prep + a.n_head;
            int *q4_cnt = (int *)(prep + 2 * a.n_head);
            int *q4_act = q4_cnt + a.n_head_kv + (size_t)hk * max_tiles;
            const float *pool_base = (const float *)(q4_cnt + a.n_head_kv + (size_t)a.n_head_kv * max_tiles);
            const int *q4_cand_cnt = (const int *)(pool_base + 2 * a.n_head_kv);
            const int *q4_cand_hk = q4_cand_cnt + a.n_head_kv + (size_t)hk * max_tiles;
            if (tid < gr)
                s_gm[tid] = __uint_as_float((unsigned)a.q4_gm[hk * 4 + tid]);
            if (tid == 0)
            {
                s_cnt = 0;
                s_n_cand = q4_cand_cnt[hk];
                s_bg_mult = pool_base[hk];
                s_log_bg = pool_base[a.n_head_kv + hk];
            }
            __syncthreads();
            const int n_cand = s_n_cand;
            const float bg_mult = s_bg_mult, log_bg = s_log_bg;
            float gm[gr], l[gr];
#pragma unroll
            for (int g = 0; g < gr; ++g)
                gm[g] = s_gm[g], l[g] = 0.0f;
            for (int idx = tid; idx < n_cand; idx += d2_warps * lanes)
            {
                const bool is_lm = (q4_cand_hk[idx] & 0x800000) != 0;
                const float mult = is_lm ? bg_mult : 1.0f;
                const float *ml = tile_ml + (size_t)idx * (2 * gr);
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    l[g] += mult * ml[gr + g] * fast_expf(ml[g] - gm[g]);
            }
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                const float wl = lanes_sum(l[g]);
                if (lane == 0)
                    s_l[warp][g] = wl;
            }
            __syncthreads();
            if (tid < gr)
            {
                const float gmt = s_gm[tid];
                float lt = 0.0f;
#pragma unroll
                for (int w = 0; w < d2_warps; ++w)
                    lt += s_l[w][tid];
                float thr = gmt - vskip;
                if (wskip > 0.0f)
                {
                    const float log_z = gmt + logf(lt + fast_expf(-gmt));
                    thr = fminf(gmt - vfloor, fmaxf(thr, log_z - wskip));
                }
                s_thr[tid] = thr;
                q4_l[hk * gr + tid] = lt;
                q4_thr[hk * gr + tid] = thr;
            }
            __syncthreads();
            float thr[gr];
#pragma unroll
            for (int g = 0; g < gr; ++g)
                thr[g] = s_thr[g];
            const int n_iter = (n_cand + d2_warps * lanes - 1) / (d2_warps * lanes);
            for (int it = 0; it < n_iter; ++it)
            {
                const int idx = it * (d2_warps * lanes) + tid;
                int mask = 0, cpack = 0;
                if (idx < n_cand)
                {
                    cpack = q4_cand_hk[idx];
                    const float l_add = (cpack & 0x800000) ? log_bg : 0.0f;
                    const float *ml = tile_ml + (size_t)idx * (2 * gr);
#pragma unroll
                    for (int g = 0; g < gr; ++g)
                        if (ml[g] + l_add >= thr[g])
                            mask |= (1 << g);
                }
                const unsigned bm = __ballot_sync(0xffffffffu, mask != 0);
                int base = 0;
                if (lane == 0 && bm)
                    base = atomicAdd(&s_cnt, __popc(bm));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (mask)
                    q4_act[base + __popc(bm & ((1u << lane) - 1))] =
                        (cpack & 0xFFFFFF) | (mask << 24);
            }
            __syncthreads();
            if (tid == 0)
                q4_cnt[hk] = s_cnt;
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 3)
            attn_q4_v_kernel(ink_attn a, const i32 *__restrict__ pos, int max_tiles,
                             unsigned *done) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ float s_gm[gr], s_thr[gr], s_lt[gr], s_bg_mult, s_log_bg;
            __shared__ __align__(16) float s_o[d2_warps][gr][dec_hd];
            __shared__ int s_n_act;
            __shared__ bool s_last;
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int p = pos[0];
            const float *ml_base = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2);
            const float *prep = ml_base + (size_t)a.n_head_kv * max_tiles * (2 * gr);
            const float *q4_l = prep;
            const float *q4_thr = prep + a.n_head;
            const int *q4_cnt = (const int *)(prep + 2 * a.n_head);
            const int *q4_act = q4_cnt + a.n_head_kv + (size_t)hk * max_tiles;
            const float *pool_base = (const float *)(q4_cnt + a.n_head_kv + (size_t)a.n_head_kv * max_tiles);
            if (threadIdx.x == 0)
            {
                s_n_act = q4_cnt[hk];
                s_bg_mult = pool_base[hk];
                s_log_bg = pool_base[a.n_head_kv + hk];
            }
            if (threadIdx.x < gr)
            {
                s_gm[threadIdx.x] =
                    __uint_as_float((unsigned)a.q4_gm[hk * 4 + threadIdx.x]);
                s_thr[threadIdx.x] = q4_thr[hk * gr + threadIdx.x];
                s_lt[threadIdx.x] = q4_l[hk * gr + threadIdx.x];
            }
            __syncthreads();
            const int n_act = s_n_act;
            const int n_block =
                min(q4v_blocks, max(1, (n_act + d2_warps - 1) / d2_warps));
            if (b >= n_block)
                return;
            const int w_idx = b * d2_warps + warp, stride_w = n_block * d2_warps;
            const int vgrp = lane >> 3;
            const size_t tile_stride = (size_t)a.n_head_kv * 2304;
            const u8 *vc_hk = (const u8 *)a.v_cache + (size_t)hk * 2304;
            const __half *lg_hk =
                (const __half *)a.q4_lg16 + (size_t)hk * max_tiles * (gr * 32);
            float gm[gr], thr[gr], o[gr][4];
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                gm[g] = s_gm[g];
                thr[g] = s_thr[g];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[g][u] = 0.0f;
            }
            const float bg_mult = s_bg_mult, log_bg = s_log_bg;
            for (int idx = w_idx; idx < n_act; idx += stride_w)
            {
                const int packed = q4_act[idx];
                const int tile = packed & 0x7FFFFF;
                const bool is_lm = (packed & 0x800000) != 0;
                const int gmask = (int)(((unsigned)packed) >> 24);
                const float mult = is_lm ? bg_mult : 1.0f;
                const float l_add = is_lm ? log_bg : 0.0f;
                const int kp0 = tile * lanes, kp = kp0 + lane;
                const bool full_tile = (kp0 + 31) <= p;
                const bool live = full_tile || (kp <= p);
                const __half *lg_t = lg_hk + (size_t)tile * (gr * 32);
                float pw[gr];
                bool need_v = false;
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if ((gmask & (1 << g)) && live)
                    {
                        const float lv = __half2float(__ldg(lg_t + g * 32 + lane));
                        pw[g] = mult * fast_expf(lv - gm[g]);
                        if (lv + l_add >= thr[g])
                            need_v = true;
                    }
                    else
                        pw[g] = 0.0f;
                }
                unsigned vmask = __ballot_sync(0xffffffffu, need_v);
                if (!vmask)
                    continue;
                const u8 *vt = vc_hk + (size_t)tile * tile_stride;
                const u16 *vn = (const u16 *)vt;
                if (__popc(vmask) <= 12)
                {
                    const __half *vsc = (const __half *)(vt + 2048);
                    while (vmask)
                    {
                        const int k = __ffs(vmask) - 1;
                        vmask &= vmask - 1;
                        const u32 v = (u32)__ldg(vn + k * 32 + lane);
                        const float s = __half2float(__ldg(vsc + k * 4 + vgrp));
                        const float x0 =
                            __uint_as_float(0x4B000000u | (v & 0xFu)) - 8388616.0f;
                        const float x1 =
                            __uint_as_float(0x4B000000u | ((v >> 4) & 0xFu)) - 8388616.0f;
                        const float x2 =
                            __uint_as_float(0x4B000000u | ((v >> 8) & 0xFu)) - 8388616.0f;
                        const float x3 =
                            __uint_as_float(0x4B000000u | (v >> 12)) - 8388616.0f;
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            const float pk = __shfl_sync(0xffffffffu, pw[g], k) * s;
                            o[g][0] = fmaf(pk, x0, o[g][0]);
                            o[g][1] = fmaf(pk, x1, o[g][1]);
                            o[g][2] = fmaf(pk, x2, o[g][2]);
                            o[g][3] = fmaf(pk, x3, o[g][3]);
                        }
                    }
                }
                else
                {
                    const uint2 vraw = __ldg((const uint2 *)(vt + 2048) + lane);
                    const float2 vf0 = __half22float2(*(const __half2 *)&vraw.x);
                    const float2 vf1 = __half22float2(*(const __half2 *)&vraw.y);
                    ((float4 *)s_o[warp][0])[lane] =
                        make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
                    __syncwarp();
                    const float *svs = s_o[warp][0];
                    const int n = full_tile ? lanes : ((p & 31) + 1);
#pragma unroll
                    for (int b0 = 0; b0 < lanes; b0 += 4)
                    {
                        if (b0 >= n)
                            break;
                        u32 v16[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            v16[u] = k < n ? (u32)__ldg(vn + k * 32 + lane) : 0x8888u;
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            const u32 v = v16[u];
                            const float s = k < n ? svs[k * 4 + vgrp] : 0.0f;
                            const float x0 =
                                __uint_as_float(0x4B000000u | (v & 0xFu)) - 8388616.0f;
                            const float x1 =
                                __uint_as_float(0x4B000000u | ((v >> 4) & 0xFu)) - 8388616.0f;
                            const float x2 =
                                __uint_as_float(0x4B000000u | ((v >> 8) & 0xFu)) - 8388616.0f;
                            const float x3 =
                                __uint_as_float(0x4B000000u | (v >> 12)) - 8388616.0f;
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                const float pk = __shfl_sync(0xffffffffu, pw[g], k) * s;
                                o[g][0] = fmaf(pk, x0, o[g][0]);
                                o[g][1] = fmaf(pk, x1, o[g][1]);
                                o[g][2] = fmaf(pk, x2, o[g][2]);
                                o[g][3] = fmaf(pk, x3, o[g][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int g = 0; g < gr; ++g)
                ((float4 *)s_o[warp][g])[lane] =
                    make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
            __syncthreads();
            float bo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp < gr)
            {
                for (int w = 0; w < d2_warps; ++w)
                {
                    const float4 ow = ((const float4 *)s_o[w][warp])[lane];
                    bo[0] += ow.x, bo[1] += ow.y, bo[2] += ow.z, bo[3] += ow.w;
                }
            }
            if (n_block == 1)
            {
                if (warp < gr)
                    decode_out(a, hk * gr + warp, lane, s_gm[warp], s_lt[warp], bo);
                if (threadIdx.x < 4)
                    a.q4_gm[hk * 4 + threadIdx.x] = 0;
                return;
            }
            float *vparts = a.scratch;
            if (warp < gr)
            {
                float *part =
                    vparts + ((size_t)(hk * gr + warp) * q4v_blocks + b) * (dec_hd + 2);
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    part[2 + 4 * lane + u] = bo[u];
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
                s_last = atomicAdd(done + hk, 1u) == (unsigned)n_block - 1;
            __syncthreads();
            if (!s_last)
                return;
            __threadfence();
            if (warp < gr)
            {
                const float *parts =
                    vparts + (size_t)(hk * gr + warp) * q4v_blocks * (dec_hd + 2);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int c = 0; c < n_block; ++c)
                {
                    const float *pc = parts + (size_t)c * (dec_hd + 2);
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        acc[u] += __ldcg(pc + 2 + 4 * lane + u);
                }
                decode_out(a, hk * gr + warp, lane, s_gm[warp], s_lt[warp], acc);
            }
            if (threadIdx.x == 0)
                done[hk] = 0;
            if (threadIdx.x < 4)
                a.q4_gm[hk * 4 + threadIdx.x] = 0;
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 3)
            attn_decode2_q8t_kernel(ink_attn a, const i32 *__restrict__ pos,
                                    int max_chunks, float vskip, unsigned *done) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ __align__(16) i8 s_q8[gr][dec_hd];
            __shared__ __align__(16) float s_r[gr][attn_rel];
            __shared__ float s_qd[gr], s_sink[gr], s_m[d2_warps][gr], s_l[d2_warps][gr];
            __shared__ __align__(16) float s_o[d2_warps][gr][dec_hd];
            __shared__ bool s_last;
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int p = pos[0];
            const int keys = attn_keys(a, p), kp_min = p - keys + 1;
            const int tile_lo = kp_min >> 5, tile_hi = p >> 5;
            const int n_tiles = tile_hi - tile_lo + 1;
            const int t_chunk = max(1, (n_tiles + max_chunks - 1) / max_chunks);
            const int n_chunk = (n_tiles + t_chunk - 1) / t_chunk,
                      n_block = (n_chunk + d2_warps - 1) / d2_warps;
            if (b >= n_block)
                return;
            if (warp < group)
            {
                const int h = hk * group + warp;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float tau = a.tau ? a.tau[0] : 1.0f;
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                 fmaxf(fabsf(q.z), fabsf(q.w))));
                const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                ((char4 *)s_q8[warp])[lane] =
                    make_char4((signed char)__float2int_rn(q.x * iq),
                               (signed char)__float2int_rn(q.y * iq),
                               (signed char)__float2int_rn(q.z * iq),
                               (signed char)__float2int_rn(q.w * iq));
                if (lane == 0)
                    s_qd[warp] = a.scale * qa * (1.0f / 127.0f);
                const float r =
                    lane < a.n_rel
                        ? a.r[(size_t)h * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                s_r[warp][lane] = r * rf;
                const float sink = a.sink_w ? warp_dot(a.sink_w + (size_t)h * a.n_embd,
                                                       a.sink_x, a.n_embd, lane)
                                            : a.sink[h];
                if (lane == 0)
                    s_sink[warp] = sink;
            }
            else if (a.store && b == 0 && warp == d2_warps - 1)
            {
                kv_store_warp(a.kv, pos, a.n_head_kv, dec_hd, a.ring_rows, a.q_clip,
                              a.kv_eps, hk, lane);
                __threadfence_block();
            }
            __syncthreads();
            const int rev0 = (b * d2_warps + warp) * t_chunk;
            const int t_cnt = min(t_chunk, n_tiles - rev0);
            const int nr4 = a.n_rel >> 2, ring_tiles = a.ring_rows >> 5;
            const size_t tile_stride = (size_t)a.n_head_kv * 4224;
            const u8 *kc_hk = (const u8 *)a.k_cache + (size_t)hk * 4224;
            const u8 *vc_hk = (const u8 *)a.v_cache + (size_t)hk * 4224;
            float m[gr], l[gr], o[gr][4];
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                m[g] = neg_inf, l[g] = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[g][u] = 0.0f;
            }
            for (int dt = 0; dt < t_cnt; ++dt)
            {
                const int tile = tile_hi - (rev0 + dt);
                const int rtile = a.window > 0 ? (tile % ring_tiles) : tile;
                const int kp0 = tile * lanes, kp = kp0 + lane;
                const bool full_tile = (kp0 >= kp_min) && ((kp0 + 31) <= p);
                const bool live = full_tile || (kp >= kp_min && kp <= p);
                const bool fresh = a.store && tile == tile_hi;
                const u8 *kt = kc_hk + (size_t)rtile * tile_stride;
                const int4 *kn = (const int4 *)kt;
                const float kd = fresh ? ((const float *)(kt + 4096))[lane] : __ldg((const float *)(kt + 4096) + lane);
                int dot[gr] = {};
                auto scan_k = [&](auto ro)
                {
#pragma unroll
                    for (int c4 = 0; c4 < 8; ++c4)
                    {
                        const int4 w = ld_ro(kn + c4 * 32 + lane, ro);
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            if (group_t == 0 && g >= group)
                                continue;
                            const int4 q4 = ((const int4 *)s_q8[g])[c4];
                            dot[g] = LITOR_DP4A(w.x, q4.x, dot[g]);
                            dot[g] = LITOR_DP4A(w.y, q4.y, dot[g]);
                            dot[g] = LITOR_DP4A(w.z, q4.z, dot[g]);
                            dot[g] = LITOR_DP4A(w.w, q4.w, dot[g]);
                        }
                    }
                };
                if (fresh)
                    scan_k(ro_tag<false>{});
                else
                    scan_k(ro_tag<true>{});
                float logit[gr];
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    logit[g] = (live && (group_t || g < group))
                                   ? fmaf(kd * s_qd[g], (float)dot[g], -s_sink[g])
                                   : neg_inf;
                if (p - (kp0 + 31) < a.extent)
                {
                    const int dist = p - kp;
                    if (live && dist >= 0 && dist < a.extent)
                    {
                        const float4 *rbp =
                            (const float4 *)(a.rel_bias + (size_t)dist * a.n_rel);
                        for (int r = 0; r < nr4; ++r)
                        {
                            const float4 rb = __ldg(rbp + r);
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                if (group_t == 0 && g >= group)
                                    continue;
                                const float4 s = ((const float4 *)s_r[g])[r];
                                logit[g] += s.x * rb.x + s.y * rb.y + s.z * rb.z + s.w * rb.w;
                            }
                        }
                    }
                }
                float pw[gr] = {};
                bool need_v = false;
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    const float top = fmaxf(m[g], lanes_max(logit[g]));
                    const float keep = fast_expf(m[g] - top);
                    const float e = live ? fast_expf(logit[g] - top) : 0.0f;
                    l[g] = l[g] * keep + lanes_sum(e);
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        o[g][u] *= keep;
                    pw[g] = e;
                    m[g] = top;
                    if (live && (vskip <= 0.0f || logit[g] >= fmaxf(0.0f, top) - vskip))
                        need_v = true;
                }
                unsigned vmask = __ballot_sync(0xffffffffu, need_v);
                if (!vmask)
                    continue;
                const u8 *vt = vc_hk + (size_t)rtile * tile_stride;
                const u32 *vn = (const u32 *)vt;
                const float *vsc = (const float *)(vt + 4096);
                if (__popc(vmask) <= 12)
                {
                    while (vmask)
                    {
                        const int k = __ffs(vmask) - 1;
                        vmask &= vmask - 1;
                        const u32 vu = (fresh ? vn[k * 32 + lane] : __ldg(vn + k * 32 + lane)) ^ 0x80808080u;
                        const float vs = fresh ? vsc[k] : __ldg(vsc + k);
                        const float x0 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7650u)) - 8388736.0f;
                        const float x1 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7651u)) - 8388736.0f;
                        const float x2 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7652u)) - 8388736.0f;
                        const float x3 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7653u)) - 8388736.0f;
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            if (group_t == 0 && g >= group)
                                continue;
                            const float pk = __shfl_sync(0xffffffffu, pw[g], k) * vs;
                            o[g][0] = fmaf(pk, x0, o[g][0]);
                            o[g][1] = fmaf(pk, x1, o[g][1]);
                            o[g][2] = fmaf(pk, x2, o[g][2]);
                            o[g][3] = fmaf(pk, x3, o[g][3]);
                        }
                    }
                }
                else
                {
                    const float my_vs = fresh ? vsc[lane] : __ldg(vsc + lane);
                    const int k_lo = (tile == tile_lo) ? (kp_min & 31) : 0;
                    const int k_hi = (tile == tile_hi) ? ((p & 31) + 1) : lanes;
#pragma unroll
                    for (int b0 = 0; b0 < lanes; b0 += 4)
                    {
                        if (b0 + 3 < k_lo)
                            continue;
                        if (b0 >= k_hi)
                            break;
                        u32 v32[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            v32[u] = (k >= k_lo && k < k_hi) ? (fresh ? vn[k * 32 + lane] : __ldg(vn + k * 32 + lane)) : 0u;
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            const u32 vu = v32[u] ^ 0x80808080u;
                            const float vs = (k >= k_lo && k < k_hi) ? __shfl_sync(0xffffffffu, my_vs, k) : 0.0f;
                            const float x0 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7650u)) - 8388736.0f;
                            const float x1 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7651u)) - 8388736.0f;
                            const float x2 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7652u)) - 8388736.0f;
                            const float x3 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7653u)) - 8388736.0f;
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                if (group_t == 0 && g >= group)
                                    continue;
                                const float pk = __shfl_sync(0xffffffffu, pw[g], k) * vs;
                                o[g][0] = fmaf(pk, x0, o[g][0]);
                                o[g][1] = fmaf(pk, x1, o[g][1]);
                                o[g][2] = fmaf(pk, x2, o[g][2]);
                                o[g][3] = fmaf(pk, x3, o[g][3]);
                            }
                        }
                    }
                }
            }
            if (n_chunk == 1)
            {
                if (warp == 0)
                    for (int g = 0; g < group; ++g)
                        decode_out(a, hk * group + g, lane, m[g], l[g], o[g]);
                return;
            }
            __syncthreads();
            const int active_w = min(d2_warps, n_chunk - b * d2_warps);
            if (warp < active_w)
            {
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if (group_t == 0 && g >= group)
                        continue;
                    if (lane == 0)
                        s_m[warp][g] = m[g], s_l[warp][g] = l[g];
                    ((float4 *)s_o[warp][g])[lane] =
                        make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
                }
            }
            __syncthreads();
            float bm = neg_inf, bl = 0.0f, bo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp < group)
            {
                for (int w = 0; w < active_w; ++w)
                    bm = fmaxf(bm, s_m[w][warp]);
                for (int w = 0; w < active_w; ++w)
                {
                    const float e = fast_expf(s_m[w][warp] - bm);
                    bl += e * s_l[w][warp];
                    const float4 ow = ((const float4 *)s_o[w][warp])[lane];
                    bo[0] += e * ow.x, bo[1] += e * ow.y, bo[2] += e * ow.z,
                    bo[3] += e * ow.w;
                }
            }
            if (n_block == 1)
            {
                if (warp < group)
                    decode_out(a, hk * group + warp, lane, bm, bl, bo);
                return;
            }
            if (warp < group)
            {
                float *part =
                    a.scratch + ((size_t)(hk * group + warp) * d2_blocks + b) * (dec_hd + 2);
                if (lane == 0)
                    part[0] = bm, part[1] = bl;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    part[2 + 4 * lane + u] = bo[u];
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
                s_last = atomicAdd(done + hk, 1u) == (unsigned)n_block - 1;
            __syncthreads();
            if (!s_last)
                return;
            __threadfence();
            if (warp < group)
            {
                const float *parts =
                    a.scratch + (size_t)(hk * group + warp) * d2_blocks * (dec_hd + 2);
                const float mc = lane < n_block
                                     ? __ldcg(parts + (size_t)lane * (dec_hd + 2))
                                     : neg_inf;
                const float lc = lane < n_block
                                     ? __ldcg(parts + (size_t)lane * (dec_hd + 2) + 1)
                                     : 0.0f;
                const float gm = lanes_max(mc), wc = fast_expf(mc - gm),
                            gl = lanes_sum(wc * lc);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
                for (int c = 0; c < n_block; ++c)
                {
                    const float w = __shfl_sync(0xffffffffu, wc, c);
                    const float *oc = parts + (size_t)c * (dec_hd + 2) + 2 + 4 * lane;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        acc[u] += w * __ldcg(oc + u);
                }
                decode_out(a, hk * group + warp, lane, gm, gl, acc);
            }
            if (threadIdx.x == 0)
                done[hk] = 0;
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 4)
            attn_q8_k_kernel(ink_attn a, const i32 *__restrict__ pos, int max_chunks,
                             int max_tiles, float vskip) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ __align__(16) i8 s_q8[gr][dec_hd];
            __shared__ __align__(16) float s_r[gr][attn_rel];
            __shared__ float s_qd[gr], s_sink[gr];
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int group = group_t ? group_t : a.n_head / a.n_head_kv;
            const int p = pos[0];
            const int keys = attn_keys(a, p), n_tiles = (keys + lanes - 1) >> 5;
            const int t_chunk = max(1, (n_tiles + max_chunks - 1) / max_chunks);
            const int n_chunk = (n_tiles + t_chunk - 1) / t_chunk,
                      n_block = (n_chunk + d2_warps - 1) / d2_warps;
            if (b >= n_block)
                return;
            if (warp < group)
            {
                const int h = hk * group + warp;
                float4 q = ((const float4 *)(a.q + (size_t)h * dec_hd))[lane];
                if (a.q_scale)
                {
                    const float4 s =
                        ((const float4 *)(a.q_scale + (size_t)h * dec_hd))[lane];
                    q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                }
                const float tau = a.tau ? a.tau[0] : 1.0f;
                const float qf =
                    fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                 fmaxf(fabsf(q.z), fabsf(q.w))));
                const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                ((char4 *)s_q8[warp])[lane] =
                    make_char4((signed char)__float2int_rn(q.x * iq),
                               (signed char)__float2int_rn(q.y * iq),
                               (signed char)__float2int_rn(q.z * iq),
                               (signed char)__float2int_rn(q.w * iq));
                if (lane == 0)
                    s_qd[warp] = a.scale * qa * (1.0f / 127.0f);
                const float r =
                    lane < a.n_rel
                        ? a.r[(size_t)h * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                        : 0.0f;
                const float rf =
                    fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                s_r[warp][lane] = r * rf;
                const float sink = a.sink_w ? warp_dot(a.sink_w + (size_t)h * a.n_embd,
                                                       a.sink_x, a.n_embd, lane)
                                            : a.sink[h];
                if (lane == 0)
                    s_sink[warp] = sink;
            }
            else if (a.store && b == 0 && warp == d2_warps - 1)
            {
                kv_store_warp(a.kv, pos, a.n_head_kv, dec_hd, a.ring_rows, a.q_clip,
                              a.kv_eps, hk, lane);
                __threadfence_block();
            }
            __syncthreads();
            const int w_id = b * d2_warps + warp;
            const int stride_w = n_block * d2_warps;
            const int nr4 = a.n_rel >> 2;
            const size_t tile_stride = (size_t)a.n_head_kv * 4224;
            const u8 *kc_hk = (const u8 *)a.k_cache + (size_t)hk * 4224;
            float *tile_ml = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2) + (size_t)hk * max_tiles * (2 * gr);
            __half *lg_hk = (__half *)a.q4_lg16 + (size_t)hk * max_tiles * (gr * 32);
            float wmax[gr];
            float gpub[gr];
#pragma unroll
            for (int g = 0; g < gr; ++g)
                wmax[g] = neg_inf, gpub[g] = 0.0f;
            for (int tile = (n_tiles - 1) - w_id; tile >= 0; tile -= stride_w)
            {
                const int kp0 = tile * lanes, kp = kp0 + lane;
                const bool full_tile = (kp0 + 31) <= p;
                const bool live = full_tile || (kp <= p);
                const bool fresh = a.store && tile == n_tiles - 1;
                const u8 *kt = kc_hk + (size_t)tile * tile_stride;
                const int4 *kn = (const int4 *)kt;
                const float kd = fresh ? ((const float *)(kt + 4096))[lane] : __ldg((const float *)(kt + 4096) + lane);
                int dot[gr] = {};
                auto scan_k = [&](auto ro)
                {
#pragma unroll
                    for (int c4 = 0; c4 < 8; ++c4)
                    {
                        const int4 w = ld_ro(kn + c4 * 32 + lane, ro);
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            const int4 q4 = ((const int4 *)s_q8[g])[c4];
                            dot[g] = LITOR_DP4A(w.x, q4.x, dot[g]);
                            dot[g] = LITOR_DP4A(w.y, q4.y, dot[g]);
                            dot[g] = LITOR_DP4A(w.z, q4.z, dot[g]);
                            dot[g] = LITOR_DP4A(w.w, q4.w, dot[g]);
                        }
                    }
                };
                if (fresh)
                    scan_k(ro_tag<false>{});
                else
                    scan_k(ro_tag<true>{});
                float logit[gr];
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    logit[g] = live ? fmaf(kd * s_qd[g], (float)dot[g], -s_sink[g]) : neg_inf;
                if (p - (kp0 + 31) < a.extent)
                {
                    const int dist = p - kp;
                    if (live && dist >= 0 && dist < a.extent)
                    {
                        const float4 *rbp =
                            (const float4 *)(a.rel_bias + (size_t)dist * a.n_rel);
                        for (int r = 0; r < nr4; ++r)
                        {
                            const float4 rb = __ldg(rbp + r);
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                const float4 s = ((const float4 *)s_r[g])[r];
                                logit[g] += s.x * rb.x + s.y * rb.y + s.z * rb.z + s.w * rb.w;
                            }
                        }
                    }
                }
                float *ml = tile_ml + (size_t)tile * (2 * gr);
                __half *lg_t = lg_hk + (size_t)tile * (gr * 32);
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    const float tm = lanes_max(logit[g]);
                    const float tl = lanes_sum(live ? fast_expf(logit[g] - tm) : 0.0f);
                    const float nw = fmaxf(wmax[g], tm);
                    if (lane == 0)
                    {
                        ml[g] = tm;
                        ml[gr + g] = tl;
                        if (tm > gpub[g])
                        {
                            atomicMax(a.q4_gm + hk * 4 + g,
                                      (int)__float_as_uint(tm));
                            gpub[g] = tm;
                        }
                    }
                    wmax[g] = nw;
                    float gm_cur = nw;
                    if (lane == 0)
                        gm_cur = fmaxf(
                            nw,
                            __uint_as_float(
                                (unsigned)__ldcg(a.q4_gm + hk * 4 + g)));
                    gm_cur = __shfl_sync(0xffffffffu, gm_cur, 0);
                    if (tm >= fmaxf(0.0f, gm_cur) - vskip)
                        lg_t[g * 32 + lane] = __float2half(live ? (logit[g] - tm) : -65504.0f);
                }
            }
            if (lane == 0)
            {
#pragma unroll
                for (int g = 0; g < gr; ++g)
                    if (wmax[g] > gpub[g])
                        atomicMax(a.q4_gm + hk * 4 + g, (int)__float_as_uint(wmax[g]));
            }
        }

        template <int group_t>
        __global__ fn __launch_bounds__(d2_warps *lanes, 3)
            attn_q8_v_kernel(ink_attn a, const i32 *__restrict__ pos, int max_tiles,
                             unsigned *done) -> void
        {
            cx int gr = group_t ? group_t : attn_group;
            __shared__ float s_gm[gr], s_thr[gr], s_lt[gr];
            __shared__ __align__(16) float s_o[d2_warps][gr][dec_hd];
            __shared__ int s_n_act;
            __shared__ bool s_last;
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes;
            const int hk = blockIdx.x % a.n_head_kv, b = blockIdx.x / a.n_head_kv;
            const int p = pos[0];
            const float *ml_base = a.scratch + (size_t)a.n_head * q4v_blocks * (dec_hd + 2);
            const float *tile_ml = ml_base + (size_t)hk * max_tiles * (2 * gr);
            const float *prep = ml_base + (size_t)a.n_head_kv * max_tiles * (2 * gr);
            const float *q4_l = prep;
            const float *q4_thr = prep + a.n_head;
            const int *q4_cnt = (const int *)(prep + 2 * a.n_head);
            const int *q4_act = q4_cnt + a.n_head_kv + (size_t)hk * max_tiles;
            if (threadIdx.x == 0)
                s_n_act = q4_cnt[hk];
            if (threadIdx.x < gr)
            {
                s_gm[threadIdx.x] =
                    __uint_as_float((unsigned)a.q4_gm[hk * 4 + threadIdx.x]);
                s_thr[threadIdx.x] = q4_thr[hk * gr + threadIdx.x];
                s_lt[threadIdx.x] = q4_l[hk * gr + threadIdx.x];
            }
            __syncthreads();
            const int n_act = s_n_act;
            const int n_block =
                min(q4v_blocks, max(1, (n_act + d2_warps - 1) / d2_warps));
            if (b >= n_block)
                return;
            const int w_idx = b * d2_warps + warp, stride_w = n_block * d2_warps;
            const size_t tile_stride = (size_t)a.n_head_kv * 4224;
            const u8 *vc_hk = (const u8 *)a.v_cache + (size_t)hk * 4224;
            const __half *lg_hk =
                (const __half *)a.q4_lg16 + (size_t)hk * max_tiles * (gr * 32);
            float gm[gr], thr[gr], o[gr][4];
#pragma unroll
            for (int g = 0; g < gr; ++g)
            {
                gm[g] = s_gm[g];
                thr[g] = s_thr[g];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[g][u] = 0.0f;
            }
            for (int idx = w_idx; idx < n_act; idx += stride_w)
            {
                const int packed = q4_act[idx];
                const int tile = packed & 0xFFFFFF, gmask = packed >> 24;
                const int kp0 = tile * lanes, kp = kp0 + lane;
                const bool full_tile = (kp0 + 31) <= p;
                const bool live = full_tile || (kp <= p);
                const float *ml = tile_ml + (size_t)tile * (2 * gr);
                const __half *lg_t = lg_hk + (size_t)tile * (gr * 32);
                float pw[gr];
                bool need_v = false;
#pragma unroll
                for (int g = 0; g < gr; ++g)
                {
                    if ((gmask & (1 << g)) && live)
                    {
                        const float lv = __ldg(ml + g) + __half2float(__ldg(lg_t + g * 32 + lane));
                        pw[g] = fast_expf(lv - gm[g]);
                        if (lv >= thr[g])
                            need_v = true;
                    }
                    else
                        pw[g] = 0.0f;
                }
                unsigned vmask = __ballot_sync(0xffffffffu, need_v);
                if (!vmask)
                    continue;
                const u8 *vt = vc_hk + (size_t)tile * tile_stride;
                const u32 *vn = (const u32 *)vt;
                const float *vsc = (const float *)(vt + 4096);
                if (__popc(vmask) <= 12)
                {
                    while (vmask)
                    {
                        const int k = __ffs(vmask) - 1;
                        vmask &= vmask - 1;
                        const u32 vu = __ldg(vn + k * 32 + lane) ^ 0x80808080u;
                        const float vs = __ldg(vsc + k);
                        const float x0 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7650u)) - 8388736.0f;
                        const float x1 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7651u)) - 8388736.0f;
                        const float x2 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7652u)) - 8388736.0f;
                        const float x3 =
                            __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7653u)) - 8388736.0f;
#pragma unroll
                        for (int g = 0; g < gr; ++g)
                        {
                            const float pk = __shfl_sync(0xffffffffu, pw[g], k) * vs;
                            o[g][0] = fmaf(pk, x0, o[g][0]);
                            o[g][1] = fmaf(pk, x1, o[g][1]);
                            o[g][2] = fmaf(pk, x2, o[g][2]);
                            o[g][3] = fmaf(pk, x3, o[g][3]);
                        }
                    }
                }
                else
                {
                    const float my_vs = __ldg(vsc + lane);
                    const int n = full_tile ? lanes : ((p & 31) + 1);
#pragma unroll
                    for (int b0 = 0; b0 < lanes; b0 += 4)
                    {
                        if (b0 >= n)
                            break;
                        u32 v32[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            v32[u] = k < n ? __ldg(vn + k * 32 + lane) : 0u;
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const int k = b0 + u;
                            const u32 vu = v32[u] ^ 0x80808080u;
                            const float vs = k < n ? __shfl_sync(0xffffffffu, my_vs, k) : 0.0f;
                            const float x0 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7650u)) - 8388736.0f;
                            const float x1 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7651u)) - 8388736.0f;
                            const float x2 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7652u)) - 8388736.0f;
                            const float x3 =
                                __uint_as_float(__byte_perm(vu, 0x4B000000u, 0x7653u)) - 8388736.0f;
#pragma unroll
                            for (int g = 0; g < gr; ++g)
                            {
                                const float pk = __shfl_sync(0xffffffffu, pw[g], k) * vs;
                                o[g][0] = fmaf(pk, x0, o[g][0]);
                                o[g][1] = fmaf(pk, x1, o[g][1]);
                                o[g][2] = fmaf(pk, x2, o[g][2]);
                                o[g][3] = fmaf(pk, x3, o[g][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int g = 0; g < gr; ++g)
                ((float4 *)s_o[warp][g])[lane] =
                    make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
            __syncthreads();
            float bo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp < gr)
            {
                for (int w = 0; w < d2_warps; ++w)
                {
                    const float4 ow = ((const float4 *)s_o[w][warp])[lane];
                    bo[0] += ow.x, bo[1] += ow.y, bo[2] += ow.z, bo[3] += ow.w;
                }
            }
            if (n_block == 1)
            {
                if (warp < gr)
                    decode_out(a, hk * gr + warp, lane, s_gm[warp], s_lt[warp], bo);
                if (threadIdx.x < 4)
                    a.q4_gm[hk * 4 + threadIdx.x] = 0;
                return;
            }
            float *vparts = a.scratch;
            if (warp < gr)
            {
                float *part =
                    vparts + ((size_t)(hk * gr + warp) * q4v_blocks + b) * (dec_hd + 2);
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    part[2 + 4 * lane + u] = bo[u];
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
                s_last = atomicAdd(done + hk, 1u) == (unsigned)n_block - 1;
            __syncthreads();
            if (!s_last)
                return;
            __threadfence();
            if (warp < gr)
            {
                const float *parts =
                    vparts + (size_t)(hk * gr + warp) * q4v_blocks * (dec_hd + 2);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int c = 0; c < n_block; ++c)
                {
                    const float *pc = parts + (size_t)c * (dec_hd + 2);
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        acc[u] += __ldcg(pc + 2 + 4 * lane + u);
                }
                decode_out(a, hk * gr + warp, lane, s_gm[warp], s_lt[warp], acc);
            }
            if (threadIdx.x == 0)
                done[hk] = 0;
            if (threadIdx.x < 4)
                a.q4_gm[hk * 4 + threadIdx.x] = 0;
        }

        __global__ fn attn_merge_kernel(ink_attn a, const i32 *__restrict__ pos,
                                        int chunk, int n_chunks) -> void
        {
            __shared__ float s_w[attn_chunks], part[33];
            merge_row(a, pos, chunk, n_chunks, blockIdx.x, s_w, part);
        }

        cx int pf_keys = 32;
        cx int pf_hd = 128;
        cx int pf_rel = 16;

        cx int pf_kp = pf_hd + 16;

        cx int pf_vp = pf_hd + 8;

        template <int group_t, int wph_t>
        struct pf_shared
        {
            static cx int tokens = 16 * wph_t;
            static cx int rows = group_t * tokens;
            static cx int band = tokens + pf_keys;
            union
            {
                i8 q8[group_t * wph_t][16][pf_kp];
                struct
                {
                    i8 k[pf_keys][pf_kp];
                    __half v[pf_keys][pf_vp];
                } kv;
            };
            float ks[pf_keys], vs[pf_keys];
            float relb[band][pf_rel];
            float r[rows][pf_rel];
            float qd[rows], sink[rows];
        };

        __device__ __forceinline__ fn mma_s8_16832(int (&c)[4], const int (&a)[4],
                                                   int b0, int b1) -> void
        {
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0),
                           "r"(b1));
#endif
        }
        __device__ __forceinline__ fn mma_f16_16816(float (&c)[4], const u32 (&a)[4],
                                                    u32 b0, u32 b1) -> void
        {
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0),
                           "r"(b1));
#endif
        }
        __device__ __forceinline__ fn ldsm_x4_trans(u32 (&d)[4], const void *p) -> void
        {
#if __CUDA_ARCH__ >= 800
            const unsigned s = (unsigned)__cvta_generic_to_shared(p);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(s));
#endif
        }
        __device__ __forceinline__ fn pack_half2(float lo, float hi) -> u32
        {
            const __half2 h = __floats2half2_rn(lo, hi);
            return *(const u32 *)&h;
        }
        __device__ __forceinline__ fn pf_v_q4_h2(u32 p, float sv, __half2 h1032,
                                                 __half2 sv_h) -> u32
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const __half2 h = __hmul2(__hsub2(*(const __half2 *)&p, h1032), sv_h);
            return *(const u32 *)&h;
#else
            (void)h1032;
            (void)sv_h;
            const float2 f = __half22float2(*(const __half2 *)&p);
            return pack_half2((f.x - 1032.0f) * sv, (f.y - 1032.0f) * sv);
#endif
        }
        __device__ __forceinline__ fn pf_v_q8_h2(u32 p, __half2 h1152) -> u32
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const __half2 h = __hsub2(*(const __half2 *)&p, h1152);
            return *(const u32 *)&h;
#else
            (void)h1152;
            const float2 f = __half22float2(*(const __half2 *)&p);
            return pack_half2(f.x - 1152.0f, f.y - 1152.0f);
#endif
        }
        __device__ __forceinline__ fn pf_dot4(int s, const int (&a)[4], int4 b) -> int
        {
            s = LITOR_DP4A(a[0], b.x, s);
            s = LITOR_DP4A(a[1], b.y, s);
            s = LITOR_DP4A(a[2], b.z, s);
            s = LITOR_DP4A(a[3], b.w, s);
            return s;
        }

        template <int group_t, int wph_t, int min_bps>
        __global__ fn __launch_bounds__(group_t * wph_t * lanes, min_bps)
            attn_prefill_kernel(ink_attn a, const i32 *__restrict__ pos, int n_tokens,
                                float pf_vskip)
                -> void
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
            cx int pf_tokens = 16 * wph_t;
            __shared__ __align__(16) pf_shared<group_t, wph_t> sh;
            const int warp = threadIdx.x / lanes, lane = threadIdx.x % lanes,
                      g = lane / 4, tq = lane % 4;
            const int group = a.n_head / a.n_head_kv, hk = blockIdx.y,
                      t0 = blockIdx.x * pf_tokens;
            const int kv_dim = a.n_head_kv * pf_hd;
            const size_t kv_half = (size_t)a.n_head_kv * (pf_hd / 2);
            const size_t row_bytes =
                a.kv_q4 ? (kv_half + (size_t)a.n_head_kv * 4 * sizeof(u16))
                        : (kv_dim + a.n_head_kv * sizeof(float));
            const int head = warp / wph_t, sub = warp % wph_t, h = hk * group + head;
            const bool live_warp = head < group;

            if (live_warp)
            {
                for (int i = 0; i < 16; ++i)
                {
                    const int tt = t0 + 16 * sub + i, row = warp * 16 + i;
                    const bool on = tt < n_tokens;
                    float4 q = on ? ((const float4 *)(a.q + ((size_t)tt * a.n_head + h) * pf_hd))[lane]
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (a.q_scale)
                    {
                        const float4 s =
                            ((const float4 *)(a.q_scale + (size_t)h * pf_hd))[lane];
                        q.x *= s.x, q.y *= s.y, q.z *= s.z, q.w *= s.w;
                    }
                    const float tau = on && a.tau ? a.tau[tt] : 1.0f;
                    const float qf =
                        fminf(1.0f, a.q_clip / (sqrtf(lanes_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)) + 1e-6f)) * tau;
                    q.x *= qf, q.y *= qf, q.z *= qf, q.w *= qf;
                    const float qa = lanes_max(fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)),
                                                     fmaxf(fabsf(q.z), fabsf(q.w))));
                    const float iq = qa > 0.0f ? 127.0f / qa : 0.0f;
                    ((char4 *)sh.q8[warp][i])[lane] =
                        make_char4((signed char)__float2int_rn(q.x * iq),
                                   (signed char)__float2int_rn(q.y * iq),
                                   (signed char)__float2int_rn(q.z * iq),
                                   (signed char)__float2int_rn(q.w * iq));
                    const float r =
                        on && lane < a.n_rel
                            ? a.r[((size_t)tt * a.n_head + h) * a.n_rel + lane] * (a.r_scale ? a.r_scale[h * a.n_rel + lane] : 1.0f)
                            : 0.0f;
                    const float rf =
                        fminf(1.0f, a.r_clip / (sqrtf(lanes_sum(r * r)) + 1e-6f)) * tau;
                    if (lane < pf_rel)
                        sh.r[row][lane] = r * rf;
                    if (lane == 0)
                    {
                        sh.qd[row] = qa / 127.0f;
                        sh.sink[row] = on ? a.sink[(size_t)tt * a.n_head + h] : 0.0f;
                    }
                }
            }
            __syncwarp();
            int qa_frag[4][4];
            if (live_warp)
            {
#pragma unroll
                for (int s4 = 0; s4 < 4; ++s4)
                {
                    qa_frag[s4][0] = *(const int *)&sh.q8[warp][g][32 * s4 + 4 * tq];
                    qa_frag[s4][1] =
                        *(const int *)&sh.q8[warp][g + 8][32 * s4 + 4 * tq];
                    qa_frag[s4][2] =
                        *(const int *)&sh.q8[warp][g][32 * s4 + 16 + 4 * tq];
                    qa_frag[s4][3] =
                        *(const int *)&sh.q8[warp][g + 8][32 * s4 + 16 + 4 * tq];
                }
            }

            int qp[2], kmin[2];
            bool on[2];
            float qd[2], sinkv[2];
#pragma unroll
            for (int ri = 0; ri < 2; ++ri)
            {
                const int tt = t0 + 16 * sub + g + 8 * ri, row = warp * 16 + g + 8 * ri;
                on[ri] = live_warp && tt < n_tokens;
                qp[ri] = pos[min(tt, n_tokens - 1)];
                kmin[ri] = qp[ri] - attn_keys(a, qp[ri]) + 1;
                qd[ri] = sh.qd[row];
                sinkv[ri] = sh.sink[row];
            }
            const int t_last = min(t0 + pf_tokens, n_tokens) - 1;
            const int p_first = pos[t0], p_last = pos[t_last];
            const int k_first = p_first - attn_keys(a, p_first) + 1, k_last = p_last;
            const int k_min_last = p_last - attn_keys(a, p_last) + 1;
            const int k_lo_tile = k_first & ~31, k_hi_tile = k_last & ~31;
            const int ring_tiles = a.ring_rows >> 5;

            float m[2] = {0.0f, 0.0f},
                  l[2] = {tq == 0 ? 1.0f : 0.0f, tq == 0 ? 1.0f : 0.0f};
            float o[pf_hd / 8][4];
#pragma unroll
            for (int j = 0; j < pf_hd / 8; ++j)
                o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
            for (int kp0 = k_hi_tile; kp0 >= k_lo_tile; kp0 -= pf_keys)
            {
                __syncthreads();
                const int tile = kp0 >> 5;
                const int rtile = a.window > 0 ? (tile % ring_tiles) : tile;
                if (a.kv_q4)
                {
                    const size_t hoff = ((size_t)rtile * a.n_head_kv + hk) * 2304;
                    const u8 *kt = (const u8 *)a.k_cache + hoff;
                    const u32 *kn = (const u32 *)kt;
                    const __half *ksc = (const __half *)(kt + 2048);
                    for (int i = threadIdx.x; i < 128; i += blockDim.x)
                    {
                        const int grp = i >> 5, slot = i & 31, kp = kp0 + slot;
                        if (kp >= k_first && kp <= k_last)
                        {
                            const float s0 = __half2float(__ldg(ksc + 0 * 32 + slot));
                            const float s1 = __half2float(__ldg(ksc + 1 * 32 + slot));
                            const float s2 = __half2float(__ldg(ksc + 2 * 32 + slot));
                            const float s3 = __half2float(__ldg(ksc + 3 * 32 + slot));
                            const float kmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                            const float sg = grp == 0 ? s0 : (grp == 1 ? s1 : (grp == 2 ? s2 : s3));
                            if (grp == 0)
                                sh.ks[slot] = a.scale * kmax * (1.0f / 18.0f);
                            const float sk = kmax > 0.0f ? (sg * __frcp_rn(kmax)) * 18.0f : 0.0f;
                            u32 lp[4], hp[4];
#pragma unroll
                            for (int q4 = 0; q4 < 4; ++q4)
                            {
                                const u32 w = __ldg(kn + (grp * 4 + q4) * 32 + slot);
                                u32 lo_w = 0u, hi_w = 0u;
#pragma unroll
                                for (int b = 0; b < 4; ++b)
                                {
                                    const u32 kv = (w >> (8 * b)) & 0xFFu;
                                    const float flo =
                                        __uint_as_float(0x4B000000u | (kv & 0xFu)) - 8388616.0f;
                                    const float fhi =
                                        __uint_as_float(0x4B000000u | (kv >> 4)) - 8388616.0f;
                                    lo_w |= (u32)(u8)(i8)__float2int_rn(flo * sk) << (8 * b);
                                    hi_w |= (u32)(u8)(i8)__float2int_rn(fhi * sk) << (8 * b);
                                }
                                lp[q4] = lo_w;
                                hp[q4] = hi_w;
                            }
                            *(uint4 *)&sh.kv.k[slot][grp * 32] =
                                make_uint4(lp[0], lp[1], lp[2], lp[3]);
                            *(uint4 *)&sh.kv.k[slot][grp * 32 + 16] =
                                make_uint4(hp[0], hp[1], hp[2], hp[3]);
                        }
                        else
                        {
                            if (grp == 0)
                                sh.ks[slot] = 0.0f;
                            *(int4 *)&sh.kv.k[slot][grp * 32] = make_int4(0, 0, 0, 0);
                            *(int4 *)&sh.kv.k[slot][grp * 32 + 16] = make_int4(0, 0, 0, 0);
                        }
                    }
                }
                else if (a.kv_q8t)
                {
                    const size_t hoff = ((size_t)rtile * a.n_head_kv + hk) * 4224;
                    const u8 *kt = (const u8 *)a.k_cache + hoff;
                    const int4 *kn = (const int4 *)kt;
                    for (int i = threadIdx.x; i < 256; i += blockDim.x)
                    {
                        const int c4 = i >> 5, slot_k = i & 31, kp_k = kp0 + slot_k;
                        const int4 kv4 = (kp_k >= k_first && kp_k <= k_last)
                                             ? __ldg(kn + i)
                                             : make_int4(0, 0, 0, 0);
                        *(int4 *)&sh.kv.k[slot_k][16 * c4] = kv4;
                    }
                    if (threadIdx.x < 32)
                    {
                        const int kp = kp0 + threadIdx.x;
                        const bool in = kp >= k_first && kp <= k_last;
                        sh.ks[threadIdx.x] = in ? a.scale * __ldg((const float *)(kt + 4096) + threadIdx.x) : 0.0f;
                    }
                }
                else
                {
                    const int kbase = kp0 % a.ring_rows;
                    for (int i = threadIdx.x; i < pf_keys * (pf_hd / 16); i += blockDim.x)
                    {
                        const int kr = i / (pf_hd / 16), c = i % (pf_hd / 16),
                                  kp = kp0 + kr;
                        int4 kv4 = make_int4(0, 0, 0, 0);
                        if (kp >= k_first && kp <= k_last)
                        {
                            const int kat = kbase + kr >= a.ring_rows
                                                ? kbase + kr - a.ring_rows
                                                : kbase + kr;
                            const size_t off =
                                (size_t)kat * row_bytes + (size_t)hk * pf_hd + 16 * c;
                            kv4 = *(const int4 *)((const i8 *)a.k_cache + off);
                        }
                        *(int4 *)&sh.kv.k[kr][16 * c] = kv4;
                    }
                    for (int i = threadIdx.x; i < pf_keys; i += blockDim.x)
                    {
                        const int kp = kp0 + i;
                        const bool in = kp >= k_first && kp <= k_last;
                        const int kat = kbase + i >= a.ring_rows ? kbase + i - a.ring_rows
                                                                 : kbase + i;
                        const size_t row = (size_t)(in ? kat : 0) * row_bytes;
                        sh.ks[i] = in ? a.scale * ((const float *)((const i8 *)a.k_cache + row + kv_dim))[hk]
                                      : 0.0f;
                    }
                }
                const int dlo = max(0, p_first - (kp0 + pf_keys - 1)),
                          dhi = min(a.extent - 1, p_last - kp0);
                const bool has_rel = dlo <= dhi;
                if (has_rel)
                    for (int i = threadIdx.x; i < (dhi - dlo + 1) * pf_rel;
                         i += blockDim.x)
                    {
                        const int d = dlo + i / pf_rel, r = i % pf_rel;
                        sh.relb[i / pf_rel][r] =
                            r < a.n_rel ? a.rel_bias[(size_t)d * a.n_rel + r] : 0.0f;
                    }
                __syncthreads();

                float lg[pf_keys / 8][4], mx[2] = {neg_inf, neg_inf};
                bool row_need = false;
                if (live_warp)
                {
                    int sacc[pf_keys / 8][4];
#pragma unroll
                    for (int j = 0; j < pf_keys / 8; ++j)
                        sacc[j][0] = sacc[j][1] = sacc[j][2] = sacc[j][3] = 0;
#if __CUDA_ARCH__ >= 800
#pragma unroll
                    for (int j = 0; j < pf_keys / 8; ++j)
                    {
#pragma unroll
                        for (int s4 = 0; s4 < 4; ++s4)
                        {
                            const int b0 =
                                *(const int *)&sh.kv.k[8 * j + g][32 * s4 + 4 * tq];
                            const int b1 =
                                *(const int *)&sh.kv.k[8 * j + g][32 * s4 + 16 + 4 * tq];
                            mma_s8_16832(sacc[j], qa_frag[s4], b0, b1);
                        }
                    }
#else
#pragma unroll
                    for (int s4 = 0; s4 < 4; ++s4)
                    {
                        int qa0[4], qb0[4], qa1[4], qb1[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                        {
                            const int src = 4 * g + p;
                            qa0[p] = __shfl_sync(0xffffffffu, qa_frag[s4][0], src);
                            qb0[p] = __shfl_sync(0xffffffffu, qa_frag[s4][1], src);
                            qa1[p] = __shfl_sync(0xffffffffu, qa_frag[s4][2], src);
                            qb1[p] = __shfl_sync(0xffffffffu, qa_frag[s4][3], src);
                        }
#pragma unroll
                        for (int j = 0; j < pf_keys / 8; ++j)
                        {
                            const int k0 = 8 * j + 2 * tq;
                            const int4 k0a = *(const int4 *)&sh.kv.k[k0][32 * s4];
                            const int4 k0b = *(const int4 *)&sh.kv.k[k0][32 * s4 + 16];
                            const int4 k1a = *(const int4 *)&sh.kv.k[k0 + 1][32 * s4];
                            const int4 k1b = *(const int4 *)&sh.kv.k[k0 + 1][32 * s4 + 16];
                            sacc[j][0] = pf_dot4(pf_dot4(sacc[j][0], qa0, k0a), qa1, k0b);
                            sacc[j][1] = pf_dot4(pf_dot4(sacc[j][1], qa0, k1a), qa1, k1b);
                            sacc[j][2] = pf_dot4(pf_dot4(sacc[j][2], qb0, k0a), qb1, k0b);
                            sacc[j][3] = pf_dot4(pf_dot4(sacc[j][3], qb0, k1a), qb1, k1b);
                        }
                    }
#endif

                    const bool interior = !has_rel && kp0 >= k_min_last && (kp0 + pf_keys - 1) <= p_first;
                    if (interior)
                    {
#pragma unroll
                        for (int ri = 0; ri < 2; ++ri)
                        {
                            const float qdr = qd[ri], skv = sinkv[ri];
                            if (on[ri])
                            {
#pragma unroll
                                for (int j = 0; j < pf_keys / 8; ++j)
#pragma unroll
                                    for (int e = 0; e < 2; ++e)
                                    {
                                        const int col = 8 * j + 2 * tq + e;
                                        const float v = fmaf(sh.ks[col] * qdr, (float)sacc[j][2 * ri + e], -skv);
                                        lg[j][2 * ri + e] = v;
                                        mx[ri] = fmaxf(mx[ri], v);
                                    }
                            }
                            else
                            {
#pragma unroll
                                for (int j = 0; j < pf_keys / 8; ++j)
                                    lg[j][2 * ri] = lg[j][2 * ri + 1] = neg_inf;
                            }
                            mx[ri] = fmaxf(mx[ri], __shfl_xor_sync(0xffffffffu, mx[ri], 1));
                            mx[ri] = fmaxf(mx[ri], __shfl_xor_sync(0xffffffffu, mx[ri], 2));
                            if (on[ri] && (pf_vskip <= 0.0f || mx[ri] >= m[ri] - pf_vskip))
                                row_need = true;
                        }
                    }
                    else
                    {
#pragma unroll
                        for (int ri = 0; ri < 2; ++ri)
                        {
                            const int row = warp * 16 + g + 8 * ri;
                            float rr[pf_rel];
                            if (has_rel)
                            {
#pragma unroll
                                for (int r = 0; r < pf_rel; ++r)
                                    rr[r] = sh.r[row][r];
                            }
#pragma unroll
                            for (int j = 0; j < pf_keys / 8; ++j)
#pragma unroll
                                for (int e = 0; e < 2; ++e)
                                {
                                    const int col = 8 * j + 2 * tq + e, kp = kp0 + col,
                                              d = qp[ri] - kp;
                                    float v = neg_inf;
                                    if (on[ri] && kp <= qp[ri] && kp >= kmin[ri] && kp <= k_last)
                                    {
                                        float bias = 0.0f;
                                        if (has_rel && d < a.extent)
                                        {
                                            const float *rb = sh.relb[d - dlo];
#pragma unroll
                                            for (int r = 0; r < pf_rel; ++r)
                                                bias += rr[r] * rb[r];
                                        }
                                        v = fmaf(sh.ks[col] * qd[ri], (float)sacc[j][2 * ri + e], bias - sinkv[ri]);
                                    }
                                    lg[j][2 * ri + e] = v;
                                    mx[ri] = fmaxf(mx[ri], v);
                                }
                            mx[ri] = fmaxf(mx[ri], __shfl_xor_sync(0xffffffffu, mx[ri], 1));
                            mx[ri] = fmaxf(mx[ri], __shfl_xor_sync(0xffffffffu, mx[ri], 2));
                            if (on[ri] && mx[ri] > -1e30f && (pf_vskip <= 0.0f || mx[ri] >= m[ri] - pf_vskip))
                                row_need = true;
                        }
                    }
                }
                const bool any_need = __syncthreads_or(live_warp && row_need);
                if (pf_vskip > 0.0f && !any_need)
                    continue;
                if (a.kv_q4)
                {
                    const size_t hoff = ((size_t)rtile * a.n_head_kv + hk) * 2304;
                    const u8 *vt = (const u8 *)a.v_cache + hoff;
                    const uint4 *vn4 = (const uint4 *)vt;
                    const uint2 *vsc2 = (const uint2 *)(vt + 2048);
                    const __half2 h1032 = __float2half2_rn(1032.0f);
                    for (int i = threadIdx.x; i < 128; i += blockDim.x)
                    {
                        const int slot = i >> 2, grp = i & 3, kp = kp0 + slot;
                        if (kp >= k_first && kp <= k_last)
                        {
                            const uint2 vraw = __ldg(vsc2 + slot);
                            const float2 vf0 = __half22float2(*(const __half2 *)&vraw.x);
                            const float2 vf1 = __half22float2(*(const __half2 *)&vraw.y);
                            const float vmax = fmaxf(fmaxf(vf0.x, vf0.y), fmaxf(vf1.x, vf1.y));
                            if (grp == 0)
                                sh.vs[slot] = vmax;
                            const float vg = grp == 0 ? vf0.x : (grp == 1 ? vf0.y : (grp == 2 ? vf1.x : vf1.y));
                            const float sv = vmax > 0.0f ? (vg * __frcp_rn(vmax)) : 0.0f;
                            const __half2 sv_h = __float2half2_rn(sv);
                            const uint4 vv4 = __ldg(vn4 + i);
                            const u32 vw[4] = {vv4.x, vv4.y, vv4.z, vv4.w};
#pragma unroll
                            for (int q4 = 0; q4 < 4; ++q4)
                            {
                                const u32 w = vw[q4];
                                const u32 lo4 = w & 0x0F0F0F0Fu;
                                const u32 hi4 = (w >> 4) & 0x0F0F0F0Fu;
                                const u32 t01 = __byte_perm(lo4, hi4, 0x5140u);
                                const u32 t45 = __byte_perm(lo4, hi4, 0x7362u);
                                const u32 p0 = __byte_perm(t01, 0x64646464u, 0x5140u);
                                const u32 p1 = __byte_perm(t01, 0x64646464u, 0x7362u);
                                const u32 p2 = __byte_perm(t45, 0x64646464u, 0x5140u);
                                const u32 p3 = __byte_perm(t45, 0x64646464u, 0x7362u);
                                *(uint4 *)&sh.kv.v[slot][grp * 32 + q4 * 8] = make_uint4(
                                    pf_v_q4_h2(p0, sv, h1032, sv_h),
                                    pf_v_q4_h2(p1, sv, h1032, sv_h),
                                    pf_v_q4_h2(p2, sv, h1032, sv_h),
                                    pf_v_q4_h2(p3, sv, h1032, sv_h));
                            }
                        }
                        else
                        {
                            if (grp == 0)
                                sh.vs[slot] = 0.0f;
                            *(uint4 *)&sh.kv.v[slot][grp * 32] = make_uint4(0u, 0u, 0u, 0u);
                            *(uint4 *)&sh.kv.v[slot][grp * 32 + 8] = make_uint4(0u, 0u, 0u, 0u);
                            *(uint4 *)&sh.kv.v[slot][grp * 32 + 16] = make_uint4(0u, 0u, 0u, 0u);
                            *(uint4 *)&sh.kv.v[slot][grp * 32 + 24] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                else if (a.kv_q8t)
                {
                    const size_t hoff = ((size_t)rtile * a.n_head_kv + hk) * 4224;
                    const u8 *vt = (const u8 *)a.v_cache + hoff;
                    const int4 *vn = (const int4 *)vt;
                    const __half2 h1152 = __float2half2_rn(1152.0f);
                    for (int i = threadIdx.x; i < 256; i += blockDim.x)
                    {
                        const int slot_v = i >> 3, cv = i & 7, kp_v = kp0 + slot_v;
                        const int4 vv4 = (kp_v >= k_first && kp_v <= k_last)
                                             ? __ldg(vn + i)
                                             : make_int4(0, 0, 0, 0);
                        const u32 w[4] = {(u32)vv4.x ^ 0x80808080u,
                                          (u32)vv4.y ^ 0x80808080u,
                                          (u32)vv4.z ^ 0x80808080u,
                                          (u32)vv4.w ^ 0x80808080u};
                        u32 hv[8];
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const u32 p0 = __byte_perm(w[u], 0x64646464u, 0x5140u);
                            const u32 p1 = __byte_perm(w[u], 0x64646464u, 0x7362u);
                            hv[2 * u] = pf_v_q8_h2(p0, h1152);
                            hv[2 * u + 1] = pf_v_q8_h2(p1, h1152);
                        }
                        *(uint4 *)&sh.kv.v[slot_v][16 * cv] =
                            make_uint4(hv[0], hv[1], hv[2], hv[3]);
                        *(uint4 *)&sh.kv.v[slot_v][16 * cv + 8] =
                            make_uint4(hv[4], hv[5], hv[6], hv[7]);
                    }
                    if (threadIdx.x < 32)
                    {
                        const int kp = kp0 + threadIdx.x;
                        const bool in = kp >= k_first && kp <= k_last;
                        sh.vs[threadIdx.x] = in ? __ldg((const float *)(vt + 4096) + threadIdx.x) : 0.0f;
                    }
                }
                else
                {
                    const int kbase = kp0 % a.ring_rows;
                    const __half2 h1152 = __float2half2_rn(1152.0f);
                    for (int i = threadIdx.x; i < pf_keys * (pf_hd / 16); i += blockDim.x)
                    {
                        const int kr = i / (pf_hd / 16), c = i % (pf_hd / 16),
                                  kp = kp0 + kr;
                        int4 vv4 = make_int4(0, 0, 0, 0);
                        if (kp >= k_first && kp <= k_last)
                        {
                            const int kat = kbase + kr >= a.ring_rows
                                                ? kbase + kr - a.ring_rows
                                                : kbase + kr;
                            const size_t off =
                                (size_t)kat * row_bytes + (size_t)hk * pf_hd + 16 * c;
                            vv4 = *(const int4 *)((const i8 *)a.v_cache + off);
                        }
                        const u32 w[4] = {(u32)vv4.x ^ 0x80808080u,
                                          (u32)vv4.y ^ 0x80808080u,
                                          (u32)vv4.z ^ 0x80808080u,
                                          (u32)vv4.w ^ 0x80808080u};
                        u32 hv[8];
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const u32 p0 = __byte_perm(w[u], 0x64646464u, 0x5140u);
                            const u32 p1 = __byte_perm(w[u], 0x64646464u, 0x7362u);
                            hv[2 * u] = pf_v_q8_h2(p0, h1152);
                            hv[2 * u + 1] = pf_v_q8_h2(p1, h1152);
                        }
                        *(uint4 *)&sh.kv.v[kr][16 * c] =
                            make_uint4(hv[0], hv[1], hv[2], hv[3]);
                        *(uint4 *)&sh.kv.v[kr][16 * c + 8] =
                            make_uint4(hv[4], hv[5], hv[6], hv[7]);
                    }
                    for (int i = threadIdx.x; i < pf_keys; i += blockDim.x)
                    {
                        const int kp = kp0 + i;
                        const bool in = kp >= k_first && kp <= k_last;
                        const int kat = kbase + i >= a.ring_rows ? kbase + i - a.ring_rows
                                                                 : kbase + i;
                        const size_t row = (size_t)(in ? kat : 0) * row_bytes;
                        sh.vs[i] =
                            in ? ((const float *)((const i8 *)a.v_cache + row + kv_dim))[hk]
                               : 0.0f;
                    }
                }
                __syncthreads();
                if (!live_warp || !__any_sync(0xffffffffu, row_need))
                    continue;
                float alpha[2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri)
                {
                    const float mn = fmaxf(m[ri], mx[ri]);
                    alpha[ri] = fast_expf(m[ri] - mn);
                    m[ri] = mn;
                    l[ri] *= alpha[ri];
                }
#pragma unroll
                for (int j = 0; j < pf_hd / 8; ++j)
                {
                    o[j][0] *= alpha[0], o[j][1] *= alpha[0], o[j][2] *= alpha[1],
                    o[j][3] *= alpha[1];
                }

#if __CUDA_ARCH__ >= 800
                u32 pa[pf_keys / 16][4];
#pragma unroll
                for (int j = 0; j < pf_keys / 8; ++j)
                {
                    float p[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        p[e] = fast_expf(lg[j][e] - m[e / 2]);
                        l[e / 2] += p[e];
                        p[e] *= sh.vs[8 * j + 2 * tq + (e & 1)];
                    }
                    pa[j / 2][(j % 2) * 2] = pack_half2(p[0], p[1]);
                    pa[j / 2][(j % 2) * 2 + 1] = pack_half2(p[2], p[3]);
                }
#pragma unroll
                for (int kk = 0; kk < pf_keys / 16; ++kk)
                {
                    const u32 af[4] = {pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3]};
#pragma unroll
                    for (int nd = 0; nd < pf_hd / 8; nd += 2)
                    {
                        const int mi = lane / 8, rr = lane % 8;
                        u32 b[4];
                        ldsm_x4_trans(b, &sh.kv.v[16 * kk + (mi & 1) * 8 + rr]
                                                 [8 * nd + (mi >> 1) * 8]);
                        mma_f16_16816(o[nd], af, b[0], b[1]);
                        mma_f16_16816(o[nd + 1], af, b[2], b[3]);
                    }
                }
#else
                float pf[pf_keys / 8][4];
#pragma unroll
                for (int j = 0; j < pf_keys / 8; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        const float pv = fast_expf(lg[j][e] - m[e / 2]);
                        l[e / 2] += pv;
                        pf[j][e] = pv * sh.vs[8 * j + 2 * tq + (e & 1)];
                    }
#pragma unroll
                for (int j = 0; j < pf_keys / 8; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        const int src = 4 * g + q;
#pragma unroll
                        for (int e = 0; e < 2; ++e)
                        {
                            const int kv_row = 8 * j + 2 * q + e;
                            const float pa = __shfl_sync(0xffffffffu, pf[j][e], src);
                            const float pb = __shfl_sync(0xffffffffu, pf[j][2 + e], src);
#pragma unroll
                            for (int nd = 0; nd < pf_hd / 8; ++nd)
                            {
                                const float2 vf = __half22float2(
                                    *(const __half2 *)&sh.kv.v[kv_row][8 * nd + 2 * tq]);
                                o[nd][0] = fmaf(pa, vf.x, o[nd][0]);
                                o[nd][1] = fmaf(pa, vf.y, o[nd][1]);
                                o[nd][2] = fmaf(pb, vf.x, o[nd][2]);
                                o[nd][3] = fmaf(pb, vf.y, o[nd][3]);
                            }
                        }
                    }
#endif
            }
            if (!live_warp)
                return;
#pragma unroll
            for (int ri = 0; ri < 2; ++ri)
            {
                l[ri] += __shfl_xor_sync(0xffffffffu, l[ri], 1);
                l[ri] += __shfl_xor_sync(0xffffffffu, l[ri], 2);
            }
#pragma unroll
            for (int ri = 0; ri < 2; ++ri)
            {
                if (!on[ri])
                    continue;
                const int tt = t0 + 16 * sub + g + 8 * ri;
                const size_t at = ((size_t)tt * a.n_head + h) * pf_hd;
                const float inv_l = 1.0f / l[ri];
#pragma unroll
                for (int j = 0; j < pf_hd / 8; ++j)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                    {
                        const size_t i = at + 8 * j + 2 * tq + e;
                        a.out[i] = o[j][2 * ri + e] * inv_l * (a.gate ? sigmoidf(a.gate[i]) : 1.0f);
                    }
            }
#endif
        }

        __global__ fn gate_mul_kernel(const float *x, const float *__restrict__ gate,
                                      float *out, size_t n) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                out[i] = x[i] * sigmoidf(gate[i]);
        }

        __global__ fn gate_q8_1_kernel(const float *__restrict__ x,
                                       const float *__restrict__ gate,
                                       q81 *__restrict__ q, int n) -> void
        {
            const int t = blockIdx.x * blockDim.x + threadIdx.x;

            const bool live = 4 * t < n;
            float out[4] = {}, amax = 0.0f, sum = 0.0f;
            if (live)
            {
                const float4 v = ((const float4 *)x)[t], g = ((const float4 *)gate)[t];
                out[0] = v.x * sigmoidf(g.x), out[1] = v.y * sigmoidf(g.y),
                out[2] = v.z * sigmoidf(g.z);
                out[3] = v.w * sigmoidf(g.w);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                amax = fmaxf(amax, fabsf(out[u]));
                sum += out[u];
            }
            for (int s = 1; s < 8; s <<= 1)
            {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
                sum += __shfl_xor_sync(0xffffffffu, sum, s);
            }
            if (!live)
                return;
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            q81 *b = q + t / 8;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                b->qs[(t % 8) * 4 + u] = q8_1_quant(out[u], d, amax);
            if (t % 8 == 0)
                b->ds = q8_1_ds(d, sum);
        }

        __constant__ float c_route_min = 0.0f;
        __constant__ float c_route_min_core = 0.0f;
        __constant__ float c_route_max_drop = 1.0f;
        __constant__ int c_route_renorm = 0;
        __constant__ int c_route_k_train = 0;
        __constant__ int c_route_alpha_mode = 0;
        __constant__ float c_route_global_alpha = 1.0f;
        __device__ fn route_token(const float *logits, const float *__restrict__ bias,
                                  i32 *__restrict__ ids, float *__restrict__ weights,
                                  int n_expert, int n_used, float w_scale, int t,
                                  float *part, float *score, bool core = false) -> void
        {
            const int e = threadIdx.x;
            const bool live = e < n_expert;

            const float sig = live ? sigmoidf(__ldcg(logits + e)) : 0.0f;
            if (n_used <= 16)
            {
                const int lane = e & 31, warp = e >> 5, n_warps = (int)blockDim.x >> 5;
                const int k_tr =
                    c_route_k_train > 0 ? min(c_route_k_train, min(n_expert, 16))
                                        : n_used;
                const int k_sel =
                    c_route_alpha_mode == 2 ? max(n_used, k_tr) : n_used;
                float cur = live ? (sig + (bias ? bias[e] : 0.0f)) : neg_inf;
                int *s_bi = (int *)score;
                float *s_ps = score + 32;
                int *s_pe = (int *)(score + 48);
                for (int r = 0; r < k_sel; ++r)
                {
                    float bv = cur;
                    int bi = live ? e : 0x7fffffff;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                    {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (ov > bv || (ov == bv && oi < bi))
                            bv = ov, bi = oi;
                    }
                    if (lane == 0)
                        part[warp] = bv, s_bi[warp] = bi;
                    __syncthreads();
                    if (warp == 0)
                    {
                        bv = lane < n_warps ? part[lane] : neg_inf;
                        bi = lane < n_warps ? s_bi[lane] : 0x7fffffff;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                            if (ov > bv || (ov == bv && oi < bi))
                                bv = ov, bi = oi;
                        }
                        if (lane == 0)
                            s_pe[r] = bi;
                    }
                    __syncthreads();
                    if (e == s_pe[r])
                    {
                        cur = neg_inf;
                        s_ps[r] = sig;
                    }
                }
                __syncthreads();
                if (e < n_used)
                {
                    float sum = 0.0f;
                    for (int r = 0; r < n_used; ++r)
                        sum += s_ps[r];
                    float base_norm = sum;
                    if (c_route_alpha_mode == 2)
                    {
                        float sum_tr = 0.0f;
                        for (int r = 0; r < k_tr; ++r)
                            sum_tr += s_ps[r];
                        base_norm = fmaxf(sum_tr, 1e-8f);
                    }
                    else if (c_route_alpha_mode == 1)
                    {
                        base_norm =
                            fmaxf(sum, 1e-8f) / fmaxf(c_route_global_alpha, 1e-8f);
                    }
                    const float rmin = core ? c_route_min_core : c_route_min;
                    const unsigned full_mask = (1u << n_used) - 1u;
                    unsigned keep_mask = full_mask;
                    float norm = base_norm;
                    if (rmin > 0.0f)
                    {
                        if (e == 0)
                        {
                            const float thr = rmin * sum;
                            const float max_drop = c_route_max_drop * sum;
                            float dropped = 0.0f;
                            unsigned km = full_mask;
                            for (int step = 0; step < n_used; ++step)
                            {
                                int wi = -1;
                                float wv = thr;
                                for (int r = 2; r < n_used; ++r)
                                    if (((km >> r) & 1u) && s_ps[r] < wv)
                                        wv = s_ps[r], wi = r;
                                if (wi < 0 || dropped + wv > max_drop)
                                    break;
                                km &= ~(1u << wi);
                                dropped += wv;
                            }
                            keep_mask = km;
                        }
                        keep_mask = __shfl_sync(full_mask, keep_mask, 0);
                        if (c_route_renorm == 1)
                        {
                            float kept_sum = 0.0f;
                            for (int r = 0; r < n_used; ++r)
                                if ((keep_mask >> r) & 1u)
                                    kept_sum += s_ps[r];
                            norm = sum > 0.0f ? base_norm * (kept_sum / sum)
                                              : base_norm;
                        }
                        else if (c_route_renorm == 2 && keep_mask != full_mask)
                        {
                            float sq_all = 0.0f, sq_kept = 0.0f;
                            for (int r = 0; r < n_used; ++r)
                            {
                                const float s2 = s_ps[r] * s_ps[r];
                                sq_all += s2;
                                if ((keep_mask >> r) & 1u)
                                    sq_kept += s2;
                            }
                            if (sq_kept > 0.0f && sq_all > 0.0f)
                                norm = base_norm * sqrtf(sq_kept / sq_all);
                        }
                    }
                    const bool kept = ((keep_mask >> e) & 1u) != 0;
                    ids[(size_t)t * n_used + e] = s_pe[e];
                    weights[(size_t)t * n_used + e] =
                        kept ? s_ps[e] * w_scale / (norm + 1e-20f) : 0.0f;
                }
                return;
            }
            if (live)
                score[e] = sig + (bias ? bias[e] : 0.0f);
            __syncthreads();
            int rank = 0;
            for (int o = 0; live && o < n_expert; ++o)
                rank += score[o] > score[e] || (score[o] == score[e] && o < e);
            const bool picked = live && rank < n_used;
            const float rmin = core ? c_route_min_core : c_route_min;
            const float sum = block_fold(picked ? sig : 0.0f, part, false);
            const bool kept = picked && (rank < 2 || !(sig < rmin * sum));
            const float norm =
                c_route_renorm == 1
                    ? block_fold(kept ? sig : 0.0f, part, false)
                : c_route_renorm == 2
                    ? sum * sqrtf(block_fold(kept ? sig * sig : 0.0f, part, false) /
                                  (block_fold(picked ? sig * sig : 0.0f, part, false) + 1e-20f))
                    : sum;
            if (!picked)
                return;
            ids[(size_t)t * n_used + rank] = e;
            weights[(size_t)t * n_used + rank] =
                kept ? sig * w_scale / (norm + 1e-20f) : 0.0f;
        }

        __global__ fn route_kernel(const float *__restrict__ logits,
                                   const float *__restrict__ bias,
                                   i32 *__restrict__ ids, float *__restrict__ weights,
                                   int n_expert, int n_used, float w_scale,
                                   bool core) -> void
        {
            __shared__ float part[33];
            __shared__ float score[block_threads];
            route_token(logits + (size_t)blockIdx.x * n_expert, bias, ids, weights,
                        n_expert, n_used, w_scale, blockIdx.x, part, score, core);
        }

        __global__ fn router_kernel(const float *__restrict__ w,
                                    const float *__restrict__ x, float *logits,
                                    const float *__restrict__ bias,
                                    i32 *__restrict__ ids, float *__restrict__ weights,
                                    int n_in, int n_expert, int n_used, float w_scale,
                                    unsigned *done, bool core) -> void
        {
            __shared__ float part[33], score[row_block];
            __shared__ bool last;
            const float4 *wr = (const float4 *)(w + (size_t)blockIdx.x * n_in);
            const float4 *xr = (const float4 *)x;
            float a = 0;
#pragma unroll 5
            for (int k = threadIdx.x; k < n_in / 4; k += row_block)
                a += dot4(wr[k], xr[k]);
            a = block_fold(a, part, false);
            if (threadIdx.x == 0)
            {
                logits[blockIdx.x] = a;
                __threadfence();
                last = atomicAdd(done, 1u) == gridDim.x - 1;
            }
            __syncthreads();
            if (!last)
                return;
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score, core);
            if (threadIdx.x == 0)
                *done = 0;
        }

        __global__ fn router_norm_kernel(
            const float *__restrict__ w, const float *__restrict__ x,
            const float *__restrict__ gamma, float eps, q81 *__restrict__ xq,
            float *logits, const float *__restrict__ bias, i32 *__restrict__ ids,
            float *__restrict__ weights, int n_in, int n_expert, int n_used,
            float w_scale, unsigned *done, bool core) -> void
        {
            __shared__ float part[33], score[row_block];
            __shared__ bool last;
            const float4 *wr = (const float4 *)(w + (size_t)blockIdx.x * n_in);
            const float4 *xr = (const float4 *)x;
            const float4 *gr = (const float4 *)gamma;
            float a = 0.0f, ss = 0.0f;
#pragma unroll 5
            for (int k = threadIdx.x; k < n_in / 4; k += row_block)
            {
                const float4 v = xr[k], g = gr[k];
                ss += dot4(v, v);
                a += dot4(wr[k],
                          make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w));
            }
            const float inv = rsqrtf(block_fold(ss, part, false) / n_in + eps);
            a = block_fold(a, part, false) * inv;
            if ((int)blockIdx.x < n_in / 32 && threadIdx.x < 32)
            {
                const int i = blockIdx.x * 32 + threadIdx.x;
                const float v = x[i] * inv * gamma[i];
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float d = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                const i8 c = amax == 0.0f ? 0 : (i8)roundf(v * id);
                float sum = (float)c;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                xq[blockIdx.x].qs[threadIdx.x] = c;
                if (threadIdx.x == 0)
                    xq[blockIdx.x].ds =
                        __halves2half2(__float2half(d), __float2half(d * sum));
            }
            if (threadIdx.x == 0)
            {
                logits[blockIdx.x] = a;
                __threadfence();
                last = atomicAdd(done, 1u) == gridDim.x - 1;
            }
            __syncthreads();
            if (!last)
                return;
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score, core);
            if (threadIdx.x == 0)
                *done = 0;
        }

        __global__ fn __launch_bounds__(row_block)
            router_norm16_kernel(const __half *__restrict__ w16,
                                 const float *__restrict__ x,
                                 const float *__restrict__ gamma, float eps,
                                 q81 *__restrict__ xq, float *logits,
                                 const float *__restrict__ bias, i32 *__restrict__ ids,
                                 float *__restrict__ weights, int n_in, int n_expert,
                                 int n_used, float w_scale, unsigned *done,
                                 bool core) -> void
        {
            extern __shared__ float4 s_x[];
            __shared__ float part[33], score[row_block], wsum[4];
            __shared__ bool last;
            const int tid = threadIdx.x, n4 = n_in / 4;
            const float4 *xr = (const float4 *)x;
            const float4 *gr = (const float4 *)gamma;
            float ss = 0.0f;
            for (int k = tid; k < n4; k += row_block)
            {
                const float4 v = xr[k], g = gr[k];
                ss += dot4(v, v);
                s_x[k] = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
            }
            const float inv = rsqrtf(block_fold(ss, part, false) / n_in + eps);

            const int qblk = blockIdx.x * 2 + (tid >> 5);
            if (tid < 64 && qblk < n_in / 32)
            {
                const int lane = tid & 31;
                const int i = qblk * 32 + lane;
                const float v = ((const float *)s_x)[i] * inv;
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float d = amax * (1.0f / 127.0f);
                const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                const i8 c = amax == 0.0f ? 0 : (i8)roundf(v * id);
                float sum = (float)c;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                xq[qblk].qs[lane] = c;
                if (lane == 0)
                    xq[qblk].ds =
                        __halves2half2(__float2half(d), __float2half(d * sum));
            }

            const int sub = tid >> 6, lt = tid & 63, e = blockIdx.x * 2 + sub;
            float a = 0.0f;
            if (e < n_expert)
            {
                const int2 *wr = (const int2 *)(w16 + (size_t)e * n_in);
#pragma unroll 5
                for (int k = lt; k < n4; k += 64)
                {
                    const int2 w = wr[k];
                    a += dot4_f16(w.x, w.y, s_x[k]);
                }
                for (int o = 16; o > 0; o >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, o);
                if ((tid & 31) == 0)
                    wsum[tid >> 5] = a;
            }
            __syncthreads();
            if (tid < 2 && blockIdx.x * 2 + tid < n_expert)
                logits[blockIdx.x * 2 + tid] =
                    (wsum[2 * tid] + wsum[2 * tid + 1]) * inv;
            if (tid == 0)
            {
                __threadfence();
                last = atomicAdd(done, 1u) == gridDim.x - 1;
            }
            __syncthreads();
            if (!last)
                return;
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score, core);
            if (tid == 0)
                *done = 0;
        }

        __global__ fn __launch_bounds__(row_block)
            router8_q8_kernel(const i8 *__restrict__ w8, const q81 *__restrict__ xq,
                              float *logits, const float *__restrict__ bias,
                              i32 *__restrict__ ids, float *__restrict__ weights,
                              int n_in, int n_expert, int n_used, float w_scale,
                              unsigned *done, bool core) -> void
        {
            __shared__ int4 sx[256];
            __shared__ float sd[128], part[33], score[row_block];
            __shared__ bool last;
            const int tid = threadIdx.x, nb = n_in >> 5, n16 = n_in >> 4;
            for (int g = tid; g < nb; g += row_block)
            {
                const q81 &b = xq[g];
                sd[g] = __low2float(__ldg(&b.ds));
                const int *qp = (const int *)b.qs;
                sx[2 * g] = make_int4(__ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2),
                                      __ldg(qp + 3));
                sx[2 * g + 1] = make_int4(__ldg(qp + 4), __ldg(qp + 5), __ldg(qp + 6),
                                          __ldg(qp + 7));
            }
            __syncthreads();
            const int warp = tid >> 5, lane = tid & 31, e = blockIdx.x * 4 + warp;
            if (e < n_expert)
            {
                const int4 *wr = (const int4 *)(w8 + (size_t)e * n_in);
                const __half *sc = (const __half *)(w8 + (size_t)n_expert * n_in) + (size_t)e * nb;
                float a = 0.0f;
                for (int idx = lane; idx < n16; idx += 32)
                {
                    const int g = idx >> 1;
                    const int4 w = __ldg(wr + idx);
                    const int4 xv = sx[idx];
                    int d = LITOR_DP4A(w.x, xv.x, 0);
                    d = LITOR_DP4A(w.y, xv.y, d);
                    d = LITOR_DP4A(w.z, xv.z, d);
                    d = LITOR_DP4A(w.w, xv.w, d);
                    a += (__half2float(__ldg(sc + g)) * sd[g]) * (float)d;
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0)
                    logits[e] = a;
            }
            __syncthreads();
            if (tid == 0)
            {
                __threadfence();
                last = atomicAdd(done, 1u) == gridDim.x - 1;
            }
            __syncthreads();
            if (!last)
                return;
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score, core);
            if (tid == 0)
                *done = 0;
        }

        cx int front_group = row_block;

        __device__ __forceinline__ fn grid_sync(unsigned *bar) -> void
        {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
            {
                volatile unsigned *gen = bar + 1;
                const unsigned g = *gen;
                __threadfence();
                if (atomicAdd(bar, 1u) == gridDim.x - 1)
                {
                    atomicExch(bar, 0u);
                    __threadfence();
                    atomicAdd(bar + 1, 1u);
                }
                else
                {
                    while (*gen == g)
                    {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                        __nanosleep(32);
#endif
                    }
                }
                __threadfence();
            }
            __syncthreads();
        }

        __device__ __forceinline__ fn group_bar(int g) -> void
        {
            asm volatile("bar.sync %0, %1;" ::"r"(g + 1), "r"(front_group) : "memory");
        }

        __device__ __forceinline__ fn prefetch_l2(const void *p, size_t bytes, int t,
                                                  int threads) -> void
        {
            for (size_t off = (size_t)t * 128; off < bytes;
                 off += (size_t)threads * 128)
                asm volatile("prefetch.global.L2 [%0];" ::"l"((const char *)p + off));
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define INK_GRID_CONSTANT
#else
#define INK_GRID_CONSTANT __grid_constant__
#endif
        template <int nq>
        __global__ fn __launch_bounds__(mix_threads)
            front_kernel(const INK_GRID_CONSTANT ink_front_t fp, int n) -> void
        {
            __shared__ __align__(16) unsigned char fbuf[sizeof(ink_front_t)];
            for (int i = threadIdx.x; i < (int)(sizeof(ink_front_t) / 4);
                 i += blockDim.x)
                ((int *)fbuf)[i] = ((const int *)&fp)[i];
            __syncthreads();
            const ink_front_t &f = *reinterpret_cast<const ink_front_t *>(fbuf);
            const int tid = threadIdx.x, lane = tid % 32,
                      groups = (int)blockDim.x / front_group;

            const int g = tid / front_group, lt = tid % front_group;

            const int n_rows = f.c.n * f.rank;
            __shared__ float gpart[mix_threads / front_group][front_group / 32][4];
            auto stamp = [&](int k)
            {
                if (f.stamps && blockIdx.x == 0 && tid == 0)
                    f.stamps[k] = clock64();
            };
            stamp(0);

            if cx (nq > 0)
            {
                if (blockIdx.x == 0)
                {
                    mix_body<nq>(f.st, f.query, f.n_q, f.mix_out, n, 1, f.res, 0);
                }
                else if (g < groups)
                {
                    for (int row = blockIdx.x * groups + g; row < n_rows;
                         row += gridDim.x * groups)
                    {
                        const int m = row / f.rank, r = row % f.rank;
                        if (f.c.down8[m])
                            prefetch_l2((const i8 *)f.c.down8[m] + (size_t)r * 2 * n,
                                        (size_t)2 * n, lt, front_group);
                        else
                            prefetch_l2((const __half *)f.c.down[m] + (size_t)r * 2 * n,
                                        (size_t)2 * n * sizeof(__half), lt,
                                        front_group);
                    }
                    if (f.router16)
                        for (int row = blockIdx.x * groups + g; row < f.n_expert;
                             row += gridDim.x * groups)
                            prefetch_l2((const __half *)f.router16 + (size_t)row * n,
                                        (size_t)n * sizeof(__half), lt, front_group);
                    else if (f.router_w)
                        for (int row = blockIdx.x * groups + g; row < f.n_expert;
                             row += gridDim.x * groups)
                            prefetch_l2(f.router_w + (size_t)row * n,
                                        (size_t)n * sizeof(float), lt, front_group);
                }
                grid_sync(f.bar);
            }
            stamp(1);

            if (f.c.n > 0)
            {
                const int rank = f.rank;
                const bool use8 = f.c.down8[0] != nullptr;
                if (use8)
                {
                    for (int m = 0; m < f.c.n; ++m)
                    {
                        prefetch_l2(f.c.gain8[m], (size_t)n * rank,
                                    blockIdx.x * blockDim.x + tid,
                                    gridDim.x * blockDim.x);
                        prefetch_l2(f.c.forget8[m], (size_t)n * rank,
                                    blockIdx.x * blockDim.x + tid,
                                    gridDim.x * blockDim.x);
                    }
                }
                else
                {
                    for (int o = blockIdx.x * blockDim.x + tid; o < f.c.n * n;
                         o += gridDim.x * blockDim.x)
                    {
                        const int m = o / n, i = o % n;
                        prefetch_l2((const __half *)f.c.gain[m] + (size_t)i * rank,
                                    rank * sizeof(__half), 0, 1);
                        prefetch_l2((const __half *)f.c.forget[m] + (size_t)i * rank,
                                    rank * sizeof(__half), 0, 1);
                    }
                }
                if (g < groups)
                    for (int row = blockIdx.x * groups + g; row < n_rows;
                         row += gridDim.x * groups)
                    {
                        const int m = row / rank, r = row % rank;
                        const float4 *cur = (const float4 *)f.c.cur[m];
                        const float4 *msg = (const float4 *)f.c.message[m];
                        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (use8)
                        {
                            const i8 *q = (const i8 *)f.c.down8[m];
                            const int *d = (const int *)(q + (size_t)r * 2 * n);
                            const __half *sc =
                                (const __half *)(q + (size_t)rank * 2 * n) + (size_t)r * (2 * n / 32);
#pragma unroll 5
                            for (int i = lt; i < n / 4; i += front_group)
                            {
                                const float4 x = __ldcg(cur + i), y = __ldcg(msg + i);
                                const int dx = d[i], dy = d[n / 4 + i];
                                a[0] += dot4(x, x);
                                a[1] += dot4(y, y);
                                a[2] += __half2float(sc[i / 8]) * dot4_i8(dx, x);
                                a[3] +=
                                __half2float(sc[n / 32 + i / 8]) * dot4_i8(dy, y);
                            }
                        }
                        else
                        {
                            const int2 *d = (const int2 *)((const __half *)f.c.down[m] + (size_t)r * 2 * n);
#pragma unroll 5
                            for (int i = lt; i < n / 4; i += front_group)
                            {
                                const float4 x = __ldcg(cur + i), y = __ldcg(msg + i);
                                const int2 dx = d[i], dy = d[n / 4 + i];
                                a[0] += dot4(x, x);
                                a[1] += dot4(y, y);
                                a[2] += dot4_f16(dx.x, dx.y, x);
                                a[3] += dot4_f16(dy.x, dy.y, y);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            for (int o = 16; o > 0; o >>= 1)
                                a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
                            if ((lt & 31) == 0)
                                gpart[g][lt >> 5][j] = a[j];
                        }
                        group_bar(g);
                        if (lt == 0)
                        {
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                a[j] = 0.0f;
                                for (int w = 0; w < front_group / 32; ++w)
                                    a[j] += gpart[g][w][j];
                            }
                            f.h[row] = a[2] * rsqrtf(a[0] / n + mix_eps) + a[3] * rsqrtf(a[1] / n + mix_eps);
                        }
                        group_bar(g);
                    }
                grid_sync(f.bar);
                stamp(2);
                __shared__ float4 s_h[ink_max_controls][control_rank / 4];
                for (int k = tid; k < n_rows / 4; k += blockDim.x)
                    s_h[k / (rank / 4)][k % (rank / 4)] =
                        __ldcg((const float4 *)f.h + k);
                __syncthreads();
                if (f.c.gain8[0] && rank == 64)
                {
                    const int total_l = f.c.n * n * apply_lanes;
                    for (int tl = blockIdx.x * blockDim.x + tid; tl < total_l;
                         tl += gridDim.x * blockDim.x)
                    {
                        const int o = tl / apply_lanes, l = tl % apply_lanes;
                        const int m = o / n, i = o % n;
                        const i8 *g8 = (const i8 *)f.c.gain8[m];
                        const i8 *f8 = (const i8 *)f.c.forget8[m];
                        const int2 gv = ((const int2 *)(g8 + (size_t)i * rank))[l];
                        const int2 fv = ((const int2 *)(f8 + (size_t)i * rank))[l];
                        float ga = dot4_i8(gv.x, s_h[m][2 * l]) + dot4_i8(gv.y, s_h[m][2 * l + 1]);
                        float fa = dot4_i8(fv.x, s_h[m][2 * l]) + dot4_i8(fv.y, s_h[m][2 * l + 1]);
#pragma unroll
                        for (int s = 1; s < apply_lanes; s <<= 1)
                        {
                            ga += __shfl_xor_sync(0xffffffffu, ga, s);
                            fa += __shfl_xor_sync(0xffffffffu, fa, s);
                        }
                        if (l == 0)
                        {
                            const float gs = __half2float(
                                ((const __half *)(g8 + (size_t)n * rank))[i]);
                            const float fs = __half2float(
                                ((const __half *)(f8 + (size_t)n * rank))[i]);
                            f.c.out[m][i] =
                                (1.0f - fast_tanhf(fs * fa)) * __ldcg(f.c.cur[m] + i) + fast_tanhf(gs * ga) * __ldcg(f.c.message[m] + i);
                        }
                    }
                }
                else
                {
                    for (int o = blockIdx.x * blockDim.x + tid; o < f.c.n * n;
                         o += gridDim.x * blockDim.x)
                    {
                        const int m = o / n, i = o % n;
                        const int4 *gr = (const int4 *)((const __half *)f.c.gain[m] + (size_t)i * rank);
                        const int4 *fr = (const int4 *)((const __half *)f.c.forget[m] + (size_t)i * rank);
                        float ga = 0, fa = 0;
#pragma unroll 8
                        for (int r = 0; r < rank / 8; ++r)
                        {
                            const int4 gv = gr[r], fv = fr[r];
                            ga += dot4_f16(gv.x, gv.y, s_h[m][2 * r]) + dot4_f16(gv.z, gv.w, s_h[m][2 * r + 1]);
                            fa += dot4_f16(fv.x, fv.y, s_h[m][2 * r]) + dot4_f16(fv.z, fv.w, s_h[m][2 * r + 1]);
                        }
                        f.c.out[m][i] = (1.0f - fast_tanhf(fa)) * __ldcg(f.c.cur[m] + i) + fast_tanhf(ga) * __ldcg(f.c.message[m] + i);
                    }
                }
                grid_sync(f.bar);
            }
            stamp(3);

            const bool has_router = f.router16 || f.router_w;
            __shared__ float npart[32];
            __shared__ float4 s_x[mix_threads];
            const int j0 = has_router ? 0 : (int)blockIdx.x;
            const int j1 = has_router ? f.norms.count
                                      : ((int)blockIdx.x < f.norms.count
                                             ? (int)blockIdx.x + 1
                                             : (int)blockIdx.x);
            for (int j = j0; j < j1; ++j)
            {
                const float *gamma = f.norms.gamma[j];
                const float4 v = __ldcg((const float4 *)f.norms.x[j] + tid);
                const float4 gm = gamma ? ((const float4 *)gamma)[tid]
                                        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                float s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                for (int o = 16; o > 0; o >>= 1)
                    s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0)
                    npart[tid / 32] = s;
                __syncthreads();
                s = 0.0f;
                for (int w = 0; w < (int)blockDim.x / 32; ++w)
                    s += npart[w];
                const float inv = rsqrtf(s / n + f.eps);
                const float o[4] = {v.x * inv * gm.x, v.y * inv * gm.y,
                                    v.z * inv * gm.z, v.w * inv * gm.w};
                if (j == 0 && has_router)
                    s_x[tid] = make_float4(o[0], o[1], o[2], o[3]);
                if (!has_router || blockIdx.x == 0)
                {
                    if (f.norms.out[j])
                        ((float4 *)f.norms.out[j])[tid] =
                            make_float4(o[0], o[1], o[2], o[3]);
                    float amax = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])),
                                       fmaxf(fabsf(o[2]), fabsf(o[3])));
                    for (int m = 1; m < 8; m <<= 1)
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                    const float d = amax * (1.0f / 127.0f);
                    const float id = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
                    i8 c[4];
                    float sum = 0.0f;
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                    {
                        c[u] = (i8)__float2int_rn(o[u] * id);
                        sum += f.exact_sum ? (float)c[u] : o[u];
                    }
                    for (int m = 1; m < 8; m <<= 1)
                        sum += __shfl_xor_sync(0xffffffffu, sum, m);
                    q81 *q = (q81 *)f.norms.q[j] + tid / 8;
                    *(char4 *)(q->qs + (tid % 8) * 4) =
                        make_char4(c[0], c[1], c[2], c[3]);
                    if (tid % 8 == 0)
                        q->ds = __halves2half2(
                            __float2half(d), __float2half(f.exact_sum ? d * sum : sum));
                }
                __syncthreads();
            }
            stamp(4);

            if (has_router)
            {
                if (g < groups)
                    for (int row = blockIdx.x * groups + g; row < f.n_expert;
                         row += gridDim.x * groups)
                    {
                        float a = 0;
                        if (f.router16)
                        {
                            const int2 *wr = (const int2 *)((const __half *)f.router16 + (size_t)row * n);
#pragma unroll 5
                            for (int k = lt; k < n / 4; k += front_group)
                            {
                                const int2 w = wr[k];
                                a += dot4_f16(w.x, w.y, s_x[k]);
                            }
                        }
                        else
                        {
                            const float4 *wr =
                                (const float4 *)(f.router_w + (size_t)row * n);
#pragma unroll 5
                            for (int k = lt; k < n / 4; k += front_group)
                                a += dot4(wr[k], s_x[k]);
                        }

                        for (int o = 16; o > 0; o >>= 1)
                            a += __shfl_xor_sync(0xffffffffu, a, o);
                        if ((lt & 31) == 0)
                            gpart[g][lt >> 5][0] = a;
                        group_bar(g);
                        if (lt < 32)
                        {
                            a = lt < front_group / 32 ? gpart[g][lt][0] : 0.0f;
                            for (int o = 16; o > 0; o >>= 1)
                                a += __shfl_xor_sync(0xffffffffu, a, o);
                            if (lt == 0)
                                f.logits[row] = a;
                        }
                        group_bar(g);
                    }
                __threadfence();
                __syncthreads();
                __shared__ bool last;
                __shared__ float rpart[33], score[mix_threads];
                if (tid == 0)
                    last = atomicAdd(f.done, 1u) == gridDim.x - 1;
                __syncthreads();
                stamp(5);
                if (!last)
                    return;
                route_token(f.logits, f.bias, f.ids, f.weights, f.n_expert, f.n_used,
                            f.w_scale, 0, rpart, score, f.core);
                if (tid == 0)
                    *f.done = 0;
            }
            stamp(5);
        }

        template <int nq>
        fn front_launch(const ink_front_t &f, int n, cudaStream_t stream) -> void
        {
            static const int grid = []
            {
                int dev = 0, sms = 0, per = 0;
                cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, front_kernel<nq>,
                                                              2304 / 4, 0);
                return std::max(1, sms * std::max(per, 1));
            }();
            front_kernel<nq><<<grid, n / 4, 0, stream>>>(f, n);
        }

        __global__ fn situ_kernel(const float *__restrict__ gate_up, float s,
                                  float *__restrict__ out, int n_ff, float beta,
                                  float lb) -> void
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_ff)
                return;
            const float g = gate_up[i] * s, u = gate_up[n_ff + i] * s;
            out[i] = beta * tanhf(g / beta) * sigmoidf(g) * (lb > 0.0f ? lb * tanhf(u / lb) : u);
        }

        __global__ fn axpy_kernel(float *__restrict__ y, const float *__restrict__ x,
                                  float a, size_t n) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                y[i] += a * x[i];
        }

        __global__ fn softcap_kernel(float *__restrict__ logits, int n_padded,
                                     int n_valid, size_t n, float cap) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            logits[i] = (int)(i % n_padded) < n_valid
                            ? (cap > 0.0f ? cap * fast_tanhf(logits[i] / cap)
                                          : logits[i])
                            : neg_inf;
        }

    }

    fn ink_gemv_f32(const float *w, const float *x, float *y, int n_in, int n_out,
                    int n_tokens, int x_stride, int y_stride, void *stream) -> void
    {
        if (n_in >= wide_row && n_in % 4 == 0 && x_stride % 4 == 0)
            gemv_f32_wide_kernel<<<n_out * n_tokens, row_block, 0,
            (cudaStream_t)stream>>>(w, x, y, n_in, n_out,
                                      x_stride, y_stride);
        else
            gemv_f32_kernel<<<blocks((size_t)n_out * n_tokens), block_threads, 0,
            (cudaStream_t)stream>>>(w, x, y, n_in, n_out, n_tokens, x_stride, y_stride);
        check("ink_gemv_f32");
    }

    fn ink_rms_norm(const float *x, const float *gamma, float *out, int n, int rows,
                    int x_stride, int out_stride, float eps, void *stream) -> void
    {
        rms_norm_kernel<<<rows, block_threads, 0, (cudaStream_t)stream>>>(x, gamma, out, n, x_stride, out_stride, eps);
        check("ink_rms_norm");
    }

    fn ink_rms_norm_q8_1(const float *x, const float *gamma, float *out, void *q,
                         int n, int rows, float eps, bool exact_sum, void *stream)
        -> void
    {
        ink_norms r;
        r.x[0] = x;
        r.gamma[0] = gamma;
        r.out[0] = out;
        r.q[0] = q;
        r.count = 1;
        ink_rms_norm_q8_1_multi(r, n, rows, eps, exact_sum, stream);
    }

    fn ink_rms_norm_q8_1_multi(const ink_norms &r, int n, int rows, float eps,
                               bool exact_sum, void *stream) -> void
    {
        if (n % 32 != 0 || r.count < 1 || r.count > 3)
            throw std::runtime_error(
                "ink_rms_norm_q8_1: 1..3 norms of rows of a multiple of 32 values");
        if (n % 128 == 0 && n <= 4096)
            rms_norm_q8_1_fast_kernel<<<dim3(rows, r.count), n / 4, 0,
            (cudaStream_t)stream>>>(r, n, eps,
                                      exact_sum);
        else
            rms_norm_q8_1_kernel<<<dim3(rows, r.count), block_threads, 0,
            (cudaStream_t)stream>>>(r, n, eps, exact_sum);
        check("ink_rms_norm_q8_1");
    }

    fn ink_mix(const ink_states &states, const float *query, int n_q, float *out,
               int n, int n_tokens, void *stream, const ink_residual *first,
               int n_sets, size_t q_stride, size_t o_stride) -> void
    {
        if (first && n_tokens != 1)
            throw std::runtime_error(
                "ink_mix: the residual step first takes one token");
        if (states.n < 1 || states.n > ink_max_states || n_q < 1 || n_q > max_queries || n % 4 != 0)
            throw std::runtime_error("ink_mix: 1.." + std::to_string(ink_max_states) + " states and 1.." + std::to_string(max_queries) + " queries of a multiple of 4 values");
        const int threads = std::min(mix_threads, (n / 4 + 31) / 32 * 32);
        const ink_residual res = first ? *first : ink_residual{};
        const bool small = states.n <= 6;
        auto launch = [&](auto kernel)
        {
            kernel<<<dim3(n_tokens, n_sets), threads, 0, (cudaStream_t)stream>>>(states, query, n_q, out, n, n_tokens, res, q_stride, o_stride);
        };
        switch (n_q)
        {
        case 1:
            if (small)
                launch(mix_kernel<1, 6, true>);
            else
                launch(mix_kernel<1, ink_max_states, false>);
            break;
        case 2:
            if (small)
                launch(mix_kernel<2, 6, false>);
            else
                launch(mix_kernel<2, ink_max_states, false>);
            break;
        case 3:
            if (small)
                launch(mix_kernel<3, 6, true>);
            else
                launch(mix_kernel<3, ink_max_states, false>);
            break;
        default:
            if (small)
                launch(mix_kernel<4, 6, false>);
            else
                launch(mix_kernel<4, ink_max_states, false>);
            break;
        }
        check("ink_mix");
    }

    fn ink_mix_norm_q8_1(const ink_states &states, const float *query, int n_q,
                         const ink_norms &norms, int n, float eps, bool exact_sum,
                         void *stream, const ink_residual *first) -> void
    {
        if (states.n < 1 || states.n > ink_max_states || (n_q != 1 && n_q != 3) || n % 128 != 0 || n / 4 > mix_threads)
            throw std::runtime_error("ink_mix_norm_q8_1: bad geometry");
        const bool small = states.n <= 6;
        const int threads = n / 4;
        const ink_residual res = first ? *first : ink_residual{};
        auto go = [&](auto k)
        {
            k<<<1, threads, 0, (cudaStream_t)stream>>>(states, query, norms, n, eps, exact_sum, res);
        };
        if (n_q == 1)
        {
            if (small)
                go(mix_norm_q8_1_kernel<1, 6, true>);
            else
                go(mix_norm_q8_1_kernel<1, ink_max_states, false>);
        }
        else
        {
            if (small)
                go(mix_norm_q8_1_kernel<3, 6, true>);
            else
                go(mix_norm_q8_1_kernel<3, ink_max_states, false>);
        }
        check("ink_mix_norm_q8_1");
    }

    fn ink_to_f16(const float *src, void *dst, size_t n, void *stream) -> void
    {
        if ((n & 3u) == 0)
            to_f16_vec4_kernel<<<blocks(n >> 2), block_threads, 0,
            (cudaStream_t)stream>>>((const float4 *)src, (uint2 *)dst, n >> 2);
        else
            to_f16_kernel<<<blocks(n), block_threads, 0, (cudaStream_t)stream>>>(src, (__half *)dst, n);
        check("ink_to_f16");
    }

    fn ink_from_f16(const void *src, float *dst, size_t n, void *stream) -> void
    {
        if ((n & 3u) == 0)
            from_f16_vec4_kernel<<<blocks(n >> 2), block_threads, 0,
            (cudaStream_t)stream>>>((const uint2 *)src, (float4 *)dst, n >> 2);
        else
            from_f16_kernel<<<blocks(n), block_threads, 0, (cudaStream_t)stream>>>((const __half *)src, dst, n);
        check("ink_from_f16");
    }

    cx int cm_tokens = 64, cm_k = 32, cm_p = cm_k + 8, cm_threads = 128,
           cm_rank = 64, cm_min = 16;
    __device__ __forceinline__ fn ldsm_x4(u32 (&d)[4], const void *p) -> void
    {
#if __CUDA_ARCH__ >= 800
        const unsigned s = (unsigned)__cvta_generic_to_shared(p);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                     : "r"(s));
#endif
    }
    __global__ fn __launch_bounds__(cm_threads)
        control_h_mma_kernel(ink_controls c, float *__restrict__ h, int n,
                             int n_tokens) -> void
    {
#if __CUDA_ARCH__ >= 800

        __shared__ __align__(16) __half s_x[2 * cm_tokens][cm_p],
        s_d[2 * cm_rank][cm_p];
        __shared__ float s_ss[2 * cm_tokens];
        const int tiles = (n_tokens + cm_tokens - 1) / cm_tokens,
                  m = blockIdx.x / tiles;
        const int t0 = blockIdx.x % tiles * cm_tokens, me = threadIdx.x,
                  warp = me / lanes, lane = me % lanes;

        const int g = lane / 4, t = lane % 4, xc = me % 8, dc = me % 4;
        const float *cur = c.cur[m];
        const float *msg = c.message[m];
        const __half *down_rows = (const __half *)c.down[m];
        const bool active = t0 + 16 * warp < n_tokens;

        const int a_row = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1),
                  a_col = 8 * (lane >> 4);
        const int b_row = (lane & 7) + 8 * (lane >> 4),
                  b_col = 8 * ((lane >> 3) & 1);
        float acc[2][cm_rank / 8][4], ss[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            ss[i] = 0.0f;
            acc[0][i][0] = acc[0][i][1] = acc[0][i][2] = acc[0][i][3] = 0.0f;
            acc[1][i][0] = acc[1][i][1] = acc[1][i][2] = acc[1][i][3] = 0.0f;
        }
        auto f16 = [](float v)
        { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
        for (int k0 = 0; k0 < n; k0 += cm_k)
        {
#pragma unroll

            for (int i = 0; i < 8; ++i)
            {
                const int row = me / 8 + 16 * i, tok = t0 + row % cm_tokens;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (tok < n_tokens)
                    v = *(const float4 *)((row < cm_tokens ? cur : msg) + (size_t)tok * n + k0 + 4 * xc);
                ss[i] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                *(uint2 *)&s_x[row][4 * xc] = make_uint2(
                    pack_half2(f16(v.x), f16(v.y)), pack_half2(f16(v.z), f16(v.w)));
            }
#pragma unroll

            for (int i = 0; i < 4; ++i)
            {
                const int row = me / 4 + 32 * i;
                *(uint4 *)&s_d[row][8 * dc] =
                    *(const uint4 *)(down_rows + (size_t)(row % cm_rank) * 2 * n + (size_t)(row / cm_rank) * n + k0 + 8 * dc);
            }
            __syncthreads();
            if (active)
            {
#pragma unroll
                for (int kk = 0; kk < cm_k; kk += 16)
                {
#pragma unroll
                    for (int part = 0; part < 2; ++part)
                    {
                        u32 a[4];
                        ldsm_x4(a, &s_x[part * cm_tokens + a_row][kk + a_col]);
#pragma unroll
                        for (int j = 0; j < cm_rank / 8; j += 2)
                        {
                            u32 b[4];
                            ldsm_x4(
                                b,
                                &s_d[part * cm_rank + 8 * j + b_row][kk + b_col]);
                            mma_f16_16816(acc[part][j], a, b[0], b[1]);
                            mma_f16_16816(acc[part][j + 1], a, b[2], b[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            float v = ss[i];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            if (xc == 0)
                s_ss[me / 8 + 16 * i] = v;
        }
        __syncthreads();
        if (!active)
            return;
#pragma unroll

        for (int half = 0; half < 2; ++half)
        {
            const int tok = 16 * warp + g + 8 * half;
            if (t0 + tok >= n_tokens)
                continue;
            const float ic = rsqrtf(s_ss[tok] / n + mix_eps),
                        im = rsqrtf(s_ss[cm_tokens + tok] / n + mix_eps);
            float *to = h + ((size_t)m * n_tokens + t0 + tok) * cm_rank + 2 * t;
#pragma unroll
            for (int j = 0; j < cm_rank / 8; ++j)
                *(float2 *)(to + 8 * j) = make_float2(
                    acc[0][j][2 * half] * ic + acc[1][j][2 * half] * im,
                    acc[0][j][2 * half + 1] * ic + acc[1][j][2 * half + 1] * im);
        }
#endif
    }

    fn control_mma(const ink_controls &c, const float *h, int n, int rank,
                   int n_tokens) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_CTRL_MMA");
            int dev = 0, major = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            return major >= 8 && (!v || *v != '0');
        }();
        if (!on || n_tokens < cm_min || rank != cm_rank || n % cm_k != 0 || (uintptr_t)h % 8 != 0)
            return false;
        for (int m = 0; m < c.n; ++m)
            if (((uintptr_t)c.cur[m] | (uintptr_t)c.message[m] | (uintptr_t)c.down[m]) % 16 != 0)
                return false;
        return true;
    }

    cx int ca_tokens = 64, ca_out = 64, ca_p = cm_rank + 8, ca_threads = 128;
    __global__ fn __launch_bounds__(ca_threads, 3)
        control_apply_mma_kernel(ink_controls c, const float *__restrict__ h, int n,
                                 int n_tokens) -> void
    {
#if __CUDA_ARCH__ >= 800

        __shared__ __align__(16) __half s_h[ca_tokens][ca_p],
        s_gf[2 * ca_out][ca_p];
        const int tiles = (n_tokens + ca_tokens - 1) / ca_tokens, per = n / ca_out;
        const int m = blockIdx.x / (tiles * per),
                  t0 = blockIdx.x / per % tiles * ca_tokens,
                  i0 = blockIdx.x % per * ca_out;
        const int me = threadIdx.x, warp = me / lanes, lane = me % lanes,
                  g = lane / 4, t = lane % 4;
        const __half *group_n = (const __half *)c.gain[m] + (size_t)i0 * cm_rank;
        const __half *forget_rows =
            (const __half *)c.forget[m] + (size_t)i0 * cm_rank;
        auto f16 = [](float v)
        { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
#pragma unroll

        for (int i = 0; i < 8; ++i)
        {
            const int at = me + ca_threads * i, row = at / 16, xc = at % 16;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t0 + row < n_tokens)
                v = *(const float4 *)(h + ((size_t)m * n_tokens + t0 + row) * cm_rank + 4 * xc);
            *(uint2 *)&s_h[row][4 * xc] = make_uint2(
                pack_half2(f16(v.x), f16(v.y)), pack_half2(f16(v.z), f16(v.w)));
        }
#pragma unroll

        for (int i = 0; i < 8; ++i)
        {
            const int at = me + ca_threads * i, row = at / 8, dc = at % 8;
            *(uint4 *)&s_gf[row][8 * dc] =
                *(const uint4 *)((row < ca_out ? group_n : forget_rows) + (size_t)(row % ca_out) * cm_rank + 8 * dc);
        }
        __syncthreads();
        if (t0 + 16 * warp >= n_tokens)
            return;

        const int a_row = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1),
                  a_col = 8 * (lane >> 4);
        const int b_row = (lane & 7) + 8 * (lane >> 4),
                  b_col = 8 * ((lane >> 3) & 1);
        float acc[2][ca_out / 8][4];
#pragma unroll
        for (int j = 0; j < ca_out / 8; ++j)
        {
            acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.0f;
            acc[1][j][0] = acc[1][j][1] = acc[1][j][2] = acc[1][j][3] = 0.0f;
        }
#pragma unroll
        for (int kk = 0; kk < cm_rank; kk += 16)
        {
            u32 a[4];
            ldsm_x4(a, &s_h[a_row][kk + a_col]);
#pragma unroll
            for (int part = 0; part < 2; ++part)
            {
#pragma unroll
                for (int j = 0; j < ca_out / 8; j += 2)
                {
                    u32 b[4];
                    ldsm_x4(b, &s_gf[part * ca_out + 8 * j + b_row][kk + b_col]);
                    mma_f16_16816(acc[part][j], a, b[0], b[1]);
                    mma_f16_16816(acc[part][j + 1], a, b[2], b[3]);
                }
            }
        }
#pragma unroll

        for (int half = 0; half < 2; ++half)
        {
            const int tok = t0 + 16 * warp + g + 8 * half;
            if (tok >= n_tokens)
                continue;
            const size_t at = (size_t)tok * n + i0 + 2 * t;
#pragma unroll
            for (int j = 0; j < ca_out / 8; ++j)
            {
                const float2 x = *(const float2 *)(c.cur[m] + at + 8 * j),
                             y = *(const float2 *)(c.message[m] + at + 8 * j);
                *(float2 *)(c.out[m] + at + 8 * j) = make_float2(
                    (1.0f - fast_tanhf(acc[1][j][2 * half])) * x.x + fast_tanhf(acc[0][j][2 * half]) * y.x,
                    (1.0f - fast_tanhf(acc[1][j][2 * half + 1])) * x.y + fast_tanhf(acc[0][j][2 * half + 1]) * y.y);
            }
        }
#endif
    }

    fn control_apply_mma(const ink_controls &c, const float *h, int n, int rank,
                         int n_tokens) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_CTRL_APPLY");
            return !v || *v != '0';
        }();
        if (!on || !control_mma(c, h, n, rank, n_tokens) || n % ca_out != 0 || (uintptr_t)h % 16 != 0)
            return false;
        for (int m = 0; m < c.n; ++m)
            if (((uintptr_t)c.gain[m] | (uintptr_t)c.forget[m]) % 16 != 0 || (uintptr_t)c.out[m] % 8 != 0)
                return false;
        return true;
    }

    fn ink_control_apply(const ink_controls &c, const float *h, int n, int rank,
                         int n_tokens, void *stream, bool tensor) -> void
    {
        if (n_tokens < ctrl_tokens || rank != 64 || n % 64 != 0)
            throw std::runtime_error("ink_control_apply: a prompt pass's");
        if (tensor && control_apply_mma(c, h, n, rank, n_tokens))
        {
            static const bool attr = []
            {
                cudaFuncSetAttribute(control_apply_mma_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                return true;
            }();
            (void)attr;
            control_apply_mma_kernel<<<c.n * ((n_tokens + ca_tokens - 1) / ca_tokens) * (n / ca_out),
            ca_threads, 0, (cudaStream_t)stream>>>(c, h, n, n_tokens);
        }
        else
            control_apply_multi_kernel<<<c.n * ((n_tokens + ct - 1) / ct) * (n / 64),
            block_threads, 0, (cudaStream_t)stream>>>(c, h, n, rank, n_tokens);
        check("ink_control_apply");
    }

    fn ink_control_h(const ink_controls &c, float *h, int n, int rank, int n_tokens,
                     void *stream, bool tensor) -> void
    {
        if (n_tokens < ctrl_tokens || rank != 64 || n % 64 != 0)
            throw std::runtime_error("ink_control_h: a prompt pass's");
        if (tensor && control_mma(c, h, n, rank, n_tokens))
        {
            static const bool attr = []
            {
                cudaFuncSetAttribute(control_h_mma_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                return true;
            }();
            (void)attr;
            control_h_mma_kernel<<<c.n * ((n_tokens + cm_tokens - 1) / cm_tokens),
            cm_threads, 0, (cudaStream_t)stream>>>(c, h, n, n_tokens);
        }
        else
            control_h_multi_kernel<<<c.n * ((n_tokens + ct - 1) / ct), block_threads,
            0, (cudaStream_t)stream>>>(c, h, n, rank, n_tokens);
        check("ink_control_h");
    }

    fn ink_i8_bytes(int rows, int cols, int group) -> size_t
    {
        return (size_t)rows * cols + (size_t)rows * (cols / group) * 2;
    }
    fn ink_quantize_i8(const void *f16, void *out, int rows, int cols, int group,
                       void *stream) -> void
    {
        if (cols % group != 0)
            throw std::runtime_error("ink_quantize_i8: rows of whole groups");
        const int n = rows * (cols / group);
        quantize_i8_kernel<<<blocks((size_t)n), block_threads, 0,
        (cudaStream_t)stream>>>((const __half *)f16, (i8 *)out,
                                  (__half *)((i8 *)out + (size_t)rows * cols), rows, cols, group);
        check("ink_quantize_i8");
    }

    fn ink_control(const ink_controls &c, float *h, int n, int rank, int n_tokens,
                   void *stream) -> void
    {
        if (c.n < 1 || c.n > ink_max_controls || n % 4 != 0 || rank % 8 != 0 || rank > control_rank)
            throw std::runtime_error(
                "ink_control: 1..3 modules, a rank of 8..128 in eights");

        if (n_tokens >= ctrl_tokens && rank == 64 && n % 64 == 0)
        {
            ink_control_h(c, h, n, rank, n_tokens, stream, true);
            ink_control_apply(c, h, n, rank, n_tokens, stream, true);
            return;
        }

        if (n_tokens < ctrl8_tokens && rank == apply_lanes * 8 && n % 32 == 0 && c.down8[0])
        {
            control_h8_kernel<<<c.n * n_tokens * rank, row_block, 0,
            (cudaStream_t)stream>>>(c, h, n, rank, n_tokens);
            if (n_tokens == 1)
                control_apply8q_dp4a_kernel<<<
                    blocks((size_t)c.n * n * apply_lanes),
                block_threads, 0,
                (cudaStream_t)stream>>>(c, h, n);
            else
                control_apply8q_kernel<<<
                    blocks((size_t)c.n * n_tokens * n * apply_lanes),
                block_threads, 0, (cudaStream_t)stream>>>(c, h, n, rank, n_tokens);
            check("ink_control");
            return;
        }
        control_h_kernel<<<c.n * n_tokens * rank, row_block, 0,
        (cudaStream_t)stream>>>(c, h, n, rank, n_tokens);
        if (rank == apply_lanes * 8 && n_tokens == 1)
            control_apply8_kernel<<<blocks((size_t)c.n * n * apply_lanes),
            block_threads, 0, (cudaStream_t)stream>>>(c, h, n, rank, n_tokens);
        else
            control_apply_kernel<<<c.n * n_tokens * blocks(n), block_threads, 0,
            (cudaStream_t)stream>>>(c, h, n, rank,
                                      n_tokens);
        check("ink_control");
    }

    fn ink_conv(const float *x, float *ring, const i32 *pos, const float *w,
                const float *taps, float *out, int channels, int heads,
                int n_tokens, void *stream) -> void
    {
        if (n_tokens >= 32 && out != x)
        {
            const size_t all = (size_t)n_tokens * channels;
            conv_tokens_kernel<<<blocks(all), block_threads, 0,
            (cudaStream_t)stream>>>(x, ring, pos, w, taps, out, channels, heads, n_tokens);
            conv_ring_kernel<<<blocks((size_t)ink_conv_ring * channels),
            block_threads, 0, (cudaStream_t)stream>>>(x, ring, pos, channels, n_tokens);
            check("ink_conv");
            return;
        }
        conv_kernel<<<blocks(channels), block_threads, 0, (cudaStream_t)stream>>>(x, ring, pos, w, taps, out, channels, heads, n_tokens);
        check("ink_conv");
    }

    fn ink_tau(const i32 *pos, float *tau, int n_tokens, float floor, float alpha,
               void *stream) -> void
    {
        tau_kernel<<<blocks((size_t)n_tokens), block_threads, 0,
        (cudaStream_t)stream>>>(pos, tau, n_tokens, floor, alpha);
        check("ink_tau");
    }

    __global__ fn feed_kernel(const i32 *pick, i32 *tokens, i32 *pos) -> void
    {
        tokens[0] = *pick;
        ++pos[0];
    }

    fn ink_feed(const i32 *pick, i32 *tokens, i32 *pos, void *stream) -> void
    {
        feed_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(pick, tokens, pos);
        check("ink_feed");
    }

    fn ink_kv_store(const ink_kv &a, const i32 *pos, int n_tokens, int n_head_kv,
                    int head_dim, int ring_rows, float clip, float eps,
                    void *stream) -> void
    {
        bool clear = head_dim <= attn_block && head_dim % 16 == 0;
        for (int d = std::max(1, n_tokens - 2); d <= n_tokens + 2; ++d)
            clear = clear && d % ink_conv_ring != 0;
        if (!clear)
            throw std::runtime_error("ink_kv_store: heads of at most 128, a window "
                                     "that clears the ring");
        kv_store_kernel<<<n_tokens * n_head_kv, attn_block, 0,
        (cudaStream_t)stream>>>(a, pos, n_head_kv, head_dim,
                                  ring_rows, clip, eps, n_tokens);
        if (a.kv_q4 && a.k_pool && n_tokens > 0 && head_dim == 128)
        {
            const int max_subs = (n_tokens + 15) / 16 + 2;
            kv_pool_build_kernel<<<max_subs * n_head_kv, lanes, 0,
            (cudaStream_t)stream>>>(a.k_cache, a.k_pool, pos, n_tokens, n_head_kv,
                                      ring_rows);
        }
        check("ink_kv_store");
    }

    fn ink_kv_row_bytes(int n_head_kv, int head_dim) -> size_t
    {
        return (size_t)n_head_kv * (head_dim + sizeof(float));
    }

    fn ink_kv_row_bytes_q4(int n_head_kv, int head_dim) -> size_t
    {
        return (size_t)n_head_kv * (head_dim / 2 + (head_dim / 32) * sizeof(u16));
    }

    fn ink_kv_pool_bytes(int n_head_kv, int ring_rows) -> size_t
    {
        const size_t max_subs = (size_t)((ring_rows + 31) >> 5) * 2;
        return (size_t)n_head_kv * max_subs * 72;
    }

    fn ink_attn_scratch_floats(int n_tokens, int n_head, int head_dim) -> size_t
    {
        return std::max(
            (size_t)n_tokens * n_head * attn_chunks * (head_dim + 2),
            (size_t)n_head * (q4v_blocks * (head_dim + 2) + 8192 * 6 + 32));
    }

    fn ink_attention_max_keys(int n_head, int n_head_kv) -> int
    {
        int dev = 0, bytes = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                   dev) != cudaSuccess)
        {
            cudaGetLastError();
            bytes = 48 * 1024;
        }

        cudaFuncAttributes own{};
        if (cudaFuncGetAttributes(&own, attn_chunk_kernel) != cudaSuccess)
            cudaGetLastError();
        const size_t key =
            (size_t)(n_head / std::max(n_head_kv, 1) + 1) * sizeof(float);
        const size_t room =
            (size_t)bytes - std::min((size_t)bytes, own.sharedSizeBytes + 1024);
        return (int)(room / key / attn_block * attn_block) * attn_chunks;
    }

    fn ink_attention(const ink_attn &a, const i32 *pos, int n_tokens, void *stream)
        -> void
    {
        const int group = a.n_head_kv > 0 ? a.n_head / a.n_head_kv : 0;
        if (group < 1 || group > attn_group || a.n_head % a.n_head_kv != 0 || a.head_dim > attn_block || a.head_dim % 16 != 0 || a.n_rel > attn_rel || (a.out_q && a.head_dim % 32 != 0) || (a.store && n_tokens != 1))
            throw std::runtime_error("ink_attention: at most 4 query heads a KV "
                                     "head, even heads of at most 128, 32 "
                                     "relative dims");

        const int keys = a.window > 0 ? std::min(a.window, a.max_keys) : a.max_keys;
        const int chunk = (keys + attn_chunks * attn_block - 1) / (attn_chunks * attn_block) * attn_block;
        const int n_chunks = (keys + chunk - 1) / chunk;
        const size_t smem = (size_t)(group + 1) * chunk * sizeof(float);

        if (a.warp_decode && n_tokens == 1)
        {
            if (a.head_dim != dec_hd || !a.done || a.n_rel % 4 != 0)
                throw std::runtime_error("ink_attention: warp_decode takes heads "
                                         "of 128, done counters, n_rel in fours");
            if (a.store && group >= d2_warps)
                throw std::runtime_error("ink_attention: warp_decode stores with "
                                         "fewer than 4 query heads a KV head");
            const int max_blocks = std::min(
                d2_blocks,
                std::max(1, ((keys + lanes - 1) / lanes + d2_warps - 1) / d2_warps));
            const int max_chunks = max_blocks * d2_warps;
            if (a.kv_q4)
            {
                static const float vskip = []
                {
                    const char *v = std::getenv("LITOR_INK_Q4_VSKIP");
                    return v ? std::strtof(v, nullptr) : 6.5f;
                }();
                static const float wskip = []
                {
                    const char *v = std::getenv("LITOR_INK_Q4_WSKIP");
                    return v ? std::strtof(v, nullptr) : 7.5f;
                }();
                static const float vfloor = []
                {
                    const char *v = std::getenv("LITOR_INK_Q4_VFLOOR");
                    return v ? std::strtof(v, nullptr) : 2.5f;
                }();
                static const bool two_pass = []
                {
                    const char *v = std::getenv("LITOR_INK_Q4_2PASS");
                    return !(v && *v == '0');
                }();
                static const int q4_sub = []
                {
                    const char *v = std::getenv("LITOR_INK_Q4_SUB");
                    return v ? std::clamp(std::atoi(v), 0, 15) : 0;
                }();
                static const float q4_sub_sig = []
                {
                    const char *v = std::getenv("LITOR_INK_Q4_SUB_SIG");
                    return v ? std::strtof(v, nullptr) : 4.0f;
                }();
                const int max_tiles = std::min((keys + lanes - 1) >> 5, 8192);
                if (two_pass && keys > 2048 && a.window == 0 && a.q4_gm && a.q4_lg16 && (group == 3 || group == 4 || group == 2) && vskip > 0.0f)
                {
                    static const int q4k_sms = []
                    {
                        int dev = 0, sms = 0;
                        cudaGetDevice(&dev);
                        cudaDeviceGetAttribute(&sms,
                                               cudaDevAttrMultiProcessorCount, dev);
                        return sms > 0 ? sms : d2_blocks;
                    }();
                    static const int q4k_env = []
                    {
                        const char *v = std::getenv("LITOR_INK_Q4K_BLOCKS");
                        return v ? std::clamp(std::atoi(v), 1, 128) : 0;
                    }();
                    const int q4k_cap =
                        q4k_env > 0
                            ? q4k_env
                            : std::min(64, std::max(1, (q4k_sms * 2) / std::max(a.n_head_kv, 1)));
                    const int q4k_max = std::min(
                        64,
                        std::max(1, ((keys + lanes - 1) / lanes + d2_warps - 1) / d2_warps));
                    const int k_blocks = std::min(q4k_max, q4k_cap);
                    static const int q4_topk = []
                    {
                        const char *v = std::getenv("LITOR_INK_Q4_TOPK");
                        return v ? std::clamp(std::atoi(v), 16, 512) : 64;
                    }();
                    if (a.k_pool)
                    {
                        const int pool_blocks = std::min(
                            64, std::max(1, (q4k_sms * 3) / std::max(a.n_head_kv, 1)));
                        const int cand_blocks = 16;
                        if (group == 3)
                        {
                            attn_q4_pool_kernel<3><<<a.n_head_kv * pool_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles);
                            attn_q4_select_kernel<3><<<a.n_head_kv, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles, q4_topk);
                            attn_q4_cand_k_kernel<3><<<a.n_head_kv * cand_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles);
                            attn_q4_cand_prep_kernel<3><<<a.n_head_kv, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, max_tiles, vskip, wskip, vfloor);
                            attn_q4_v_kernel<3><<<a.n_head_kv * q4v_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles, a.done);
                        }
                        else if (group == 4)
                        {
                            attn_q4_pool_kernel<4><<<a.n_head_kv * pool_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles);
                            attn_q4_select_kernel<4><<<a.n_head_kv, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles, q4_topk);
                            attn_q4_cand_k_kernel<4><<<a.n_head_kv * cand_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles);
                            attn_q4_cand_prep_kernel<4><<<a.n_head_kv, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, max_tiles, vskip, wskip, vfloor);
                            attn_q4_v_kernel<4><<<a.n_head_kv * q4v_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles, a.done);
                        }
                        else
                        {
                            attn_q4_pool_kernel<2><<<a.n_head_kv * pool_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles);
                            attn_q4_select_kernel<2><<<a.n_head_kv, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles, q4_topk);
                            attn_q4_cand_k_kernel<2><<<a.n_head_kv * cand_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles);
                            attn_q4_cand_prep_kernel<2><<<a.n_head_kv, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, max_tiles, vskip, wskip, vfloor);
                            attn_q4_v_kernel<2><<<a.n_head_kv * q4v_blocks, d2_warps * lanes, 0,
                            (cudaStream_t)stream>>>(a, pos, max_tiles, a.done);
                        }
                    }
                    else if (group == 3)
                    {
                        attn_q4_k_kernel<3><<<a.n_head_kv * k_blocks, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, vskip, wskip,
                                                  q4_sub, q4_sub_sig);
                        attn_q4_prep_kernel<3><<<a.n_head_kv, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, vskip, wskip,
                                                  vfloor);
                        attn_q4_v_kernel<3><<<a.n_head_kv * q4v_blocks, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, a.done);
                    }
                    else if (group == 4)
                    {
                        attn_q4_k_kernel<4><<<a.n_head_kv * k_blocks, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, vskip, wskip,
                                                  q4_sub, q4_sub_sig);
                        attn_q4_prep_kernel<4><<<a.n_head_kv, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, vskip, wskip,
                                                  vfloor);
                        attn_q4_v_kernel<4><<<a.n_head_kv * q4v_blocks, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, a.done);
                    }
                    else
                    {
                        attn_q4_k_kernel<2><<<a.n_head_kv * k_blocks, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, vskip, wskip,
                                                  q4_sub, q4_sub_sig);
                        attn_q4_prep_kernel<2><<<a.n_head_kv, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, vskip, wskip,
                                                  vfloor);
                        attn_q4_v_kernel<2><<<a.n_head_kv * q4v_blocks, d2_warps * lanes, 0,
                        (cudaStream_t)stream>>>(a, pos, max_tiles, a.done);
                    }
                }
                else if (group == 3)
                    attn_decode2_q4_kernel<3><<<a.n_head_kv * max_blocks, d2_warps * lanes, 0,
                    (cudaStream_t)stream>>>(a, pos, max_chunks, a.done);
                else
                    attn_decode2_q4_kernel<0><<<a.n_head_kv * max_blocks, d2_warps * lanes, 0,
                    (cudaStream_t)stream>>>(a, pos, max_chunks, a.done);
            }
            else if (a.kv_q8t)
            {
                static const float q8_vskip = []
                {
                    const char *v = std::getenv("LITOR_INK_Q8_VSKIP");
                    return v ? std::strtof(v, nullptr) : 12.0f;
                }();
                static const float q8_wskip = []
                {
                    const char *v = std::getenv("LITOR_INK_Q8_WSKIP");
                    return v ? std::strtof(v, nullptr) : 11.5f;
                }();
                static const float q8_vfloor = []
                {
                    const char *v = std::getenv("LITOR_INK_Q8_VFLOOR");
                    return v ? std::strtof(v, nullptr) : 7.5f;
                }();
                static const bool q8_two_pass = []
                {
                    const char *v = std::getenv("LITOR_INK_Q8_2PASS");
                    return !(v && *v == '0');
                }();
                const int max_tiles = std::min((keys + lanes - 1) >> 5, 8192);
                if (q8_two_pass && keys > 2048 && a.window == 0 && a.q4_gm && a.q4_lg16 && group == 3 && q8_vskip > 0.0f)
                {
                    static const int q8k_cap = []
                    {
                        if (const char *v = std::getenv("LITOR_INK_Q8K_BLOCKS"))
                            return std::clamp(std::atoi(v), 1, d2_blocks);
                        int dev = 0, sms = 0;
                        cudaGetDevice(&dev);
                        cudaDeviceGetAttribute(&sms,
                                               cudaDevAttrMultiProcessorCount, dev);
                        return sms > 0 ? std::min(d2_blocks, sms) : d2_blocks;
                    }();
                    const int k_blocks = std::min(max_blocks, q8k_cap);
                    attn_q8_k_kernel<3><<<a.n_head_kv * k_blocks, d2_warps * lanes, 0,
                    (cudaStream_t)stream>>>(a, pos, k_blocks * d2_warps,
                                              max_tiles, q8_vskip);
                    attn_q4_prep_kernel<3><<<a.n_head_kv, d2_warps * lanes, 0,
                    (cudaStream_t)stream>>>(a, pos, max_tiles, q8_vskip, q8_wskip,
                                              q8_vfloor);
                    attn_q8_v_kernel<3><<<a.n_head_kv * q4v_blocks, d2_warps * lanes, 0,
                    (cudaStream_t)stream>>>(a, pos, max_tiles, a.done);
                }
                else if (group == 3)
                    attn_decode2_q8t_kernel<3><<<a.n_head_kv * max_blocks, d2_warps * lanes, 0,
                    (cudaStream_t)stream>>>(a, pos, max_chunks, q8_vskip, a.done);
                else
                    attn_decode2_q8t_kernel<0><<<a.n_head_kv * max_blocks, d2_warps * lanes, 0,
                    (cudaStream_t)stream>>>(a, pos, max_chunks, q8_vskip, a.done);
            }
            else if (group == 3)
                attn_decode2_kernel<3><<<a.n_head_kv * max_blocks, d2_warps * lanes, 0,
                (cudaStream_t)stream>>>(a, pos, max_chunks, a.done);
            else
                attn_decode2_kernel<0><<<a.n_head_kv * max_blocks, d2_warps * lanes, 0,
                (cudaStream_t)stream>>>(a, pos, max_chunks, a.done);
            check("ink_attention");
            return;
        }

        static size_t smem_set = 40 * 1024;
        if (smem > smem_set)
        {
            if (cudaFuncSetAttribute(attn_chunk_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)smem) != cudaSuccess)
            {
                cudaGetLastError();
                throw std::runtime_error(
                    "ink_attention: too many keys for one chunk");
            }
            smem_set = smem;
        }
        if (a.done)
        {
            if (n_tokens != 1 || a.head_dim != attn_block)
                throw std::runtime_error("ink_attention: the merge in the chunk "
                                         "kernel takes one token and heads of 128");
            attn_chunk_kernel<<<a.n_head_kv * n_chunks, attn_block, smem,
            (cudaStream_t)stream>>>(a, pos, chunk, n_chunks);
            check("ink_attention");
            return;
        }
        attn_chunk_kernel<<<n_tokens * a.n_head_kv * n_chunks, attn_block, smem,
        (cudaStream_t)stream>>>(a, pos, chunk, n_chunks);
        attn_merge_kernel<<<n_tokens * a.n_head, attn_block, 0,
        (cudaStream_t)stream>>>(a, pos, chunk, n_chunks);
        check("ink_attention");
    }

    fn ink_attention_prefill(const ink_attn &a, const i32 *pos, int n_tokens,
                             void *stream) -> bool
    {
        static const int min_tokens = []
        {

            const char *v = std::getenv("LITOR_INK_PF_ATTN");
            int dev = 0, major = 0, minor = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            if (major * 10 + minor < 61)
                return 0;
            return v ? std::atoi(v) : 8;
        }();
        const int group = a.n_head_kv > 0 ? a.n_head / a.n_head_kv : 0;
        if (min_tokens <= 0 || n_tokens < min_tokens || a.head_dim != pf_hd || group < 1 || group > attn_group || a.n_head % a.n_head_kv != 0 || a.n_rel > pf_rel || a.store || a.out_q)
            return false;
        static const float pf_vskip_full = []
        {
            const char *v = std::getenv("LITOR_INK_PF_VSKIP");
            return v ? std::strtof(v, nullptr) : 18.0f;
        }();
        const float pf_vskip = a.window == 0 ? pf_vskip_full : 0.0f;
        const dim3 grid((unsigned)((n_tokens + 31) / 32), (unsigned)a.n_head_kv);
        if (group <= 3)
        {
            static const bool attr32 = []
            {
                if (cudaFuncSetAttribute(attn_prefill_kernel<3, 2, 2>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                    cudaGetLastError();
                return true;
            }();
            (void)attr32;
            attn_prefill_kernel<3, 2, 2><<<grid, group * 2 * lanes, 0, (cudaStream_t)stream>>>(a, pos, n_tokens, pf_vskip);
        }
        else
        {
            attn_prefill_kernel<attn_group, 2, 1><<<grid, group * 2 * lanes, 0, (cudaStream_t)stream>>>(a, pos, n_tokens, pf_vskip);
        }
        check("ink_attention_prefill");
        return true;
    }

    fn ink_gate_q8_1(const float *x, const float *gate, void *q, int n,
                     void *stream) -> void
    {
        if (n % 32 != 0)
            throw std::runtime_error("ink_gate_q8_1: whole blocks of 32");
        gate_q8_1_kernel<<<blocks((size_t)n / 4), block_threads, 0,
        (cudaStream_t)stream>>>(x, gate, (q81 *)q, n);
        check("ink_gate_q8_1");
    }

    fn ink_gate_mul(const float *x, const float *gate, float *out, size_t n,
                    void *stream) -> void
    {
        gate_mul_kernel<<<blocks(n), block_threads, 0, (cudaStream_t)stream>>>(x, gate, out, n);
        check("ink_gate_mul");
    }

    fn ink_route(const float *logits, const float *bias, i32 *ids, float *weights,
                 int n_expert, int n_used, int n_tokens, float w_scale,
                 void *stream, bool core) -> void
    {
        if (n_expert > block_threads || n_used > n_expert)
            throw std::runtime_error("ink_route: at most 256 experts");
        route_kernel<<<n_tokens, (n_expert + 31) / 32 * 32, 0,
        (cudaStream_t)stream>>>(logits, bias, ids, weights,
                                  n_expert, n_used, w_scale, core);
        check("ink_route");
    }

    fn ink_router(const float *w, const float *x, float *logits, const float *bias,
                  i32 *ids, float *weights, int n_in, int n_expert, int n_used,
                  float w_scale, unsigned *done, void *stream, bool core) -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 4 != 0)
            throw std::runtime_error(
                "ink_router: at most 128 experts, rows of a multiple of 4");
        router_kernel<<<n_expert, row_block, 0, (cudaStream_t)stream>>>(w, x, logits, bias, ids, weights, n_in, n_expert, n_used, w_scale, done, core);
        check("ink_router");
    }

    fn ink_router_norm(const float *w, const float *x, const float *gamma,
                       float eps, void *xq, float *logits, const float *bias,
                       i32 *ids, float *weights, int n_in, int n_expert, int n_used,
                       float w_scale, unsigned *done, void *stream,
                       bool core) -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 32 != 0 || n_expert < n_in / 32 || !gamma)
            throw std::runtime_error("ink_router_norm: at most 128 experts, at "
                                     "least a row's q8_1 blocks of them");
        router_norm_kernel<<<n_expert, row_block, 0, (cudaStream_t)stream>>>(w, x, gamma, eps, (q81 *)xq, logits, bias, ids, weights, n_in, n_expert, n_used, w_scale, done, core);
        check("ink_router_norm");
    }

    fn ink_router_norm16(const void *w16, const float *x, const float *gamma,
                         float eps, void *xq, float *logits, const float *bias,
                         i32 *ids, float *weights, int n_in, int n_expert,
                         int n_used, float w_scale, unsigned *done, void *stream,
                         bool core) -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 32 != 0 || n_expert < n_in / 32 || !gamma)
            throw std::runtime_error("ink_router_norm16: at most 128 experts, at "
                                     "least a row's q8_1 blocks of them");
        const int grid = (n_expert + 1) / 2;
        router_norm16_kernel<<<grid, row_block, (size_t)n_in * sizeof(float),
        (cudaStream_t)stream>>>((const __half *)w16, x, gamma, eps, (q81 *)xq, logits, bias, ids,
                                  weights, n_in, n_expert, n_used, w_scale, done, core);
        check("ink_router_norm16");
    }

    fn ink_router8_q8(const void *w8, const void *xq, float *logits,
                      const float *bias, i32 *ids, float *weights, int n_in,
                      int n_expert, int n_used, float w_scale, unsigned *done,
                      void *stream, bool core) -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 32 != 0 || n_in > 4096)
            throw std::runtime_error("ink_router8_q8: at most 128 experts, "
                                     "n_in <= 4096 in 32s");
        router8_q8_kernel<<<(n_expert + 3) / 4, row_block, 0,
        (cudaStream_t)stream>>>((const i8 *)w8, (const q81 *)xq, logits, bias, ids, weights, n_in,
                                  n_expert, n_used, w_scale, done, core);
        check("ink_router8_q8");
    }

    fn ink_set_route_min(float share, int renorm, float core_share,
                         float max_drop) -> void
    {
        const int r = renorm;
        const float cs = core_share >= 0.0f ? core_share : share;
        const float md = max_drop > 0.0f ? max_drop : 1.0f;
        cudaMemcpyToSymbol(c_route_min, &share, sizeof(float));
        cudaMemcpyToSymbol(c_route_min_core, &cs, sizeof(float));
        cudaMemcpyToSymbol(c_route_max_drop, &md, sizeof(float));
        cudaMemcpyToSymbol(c_route_renorm, &r, sizeof(int));
        check("ink_set_route_min");
    }

    fn ink_set_route_alpha(int k_train, int alpha_mode,
                           float global_alpha) -> void
    {
        const int kt = std::max(0, k_train);
        const int am = std::clamp(alpha_mode, 0, 2);
        const float ga = global_alpha > 0.0f ? global_alpha : 1.0f;
        cudaMemcpyToSymbol(c_route_k_train, &kt, sizeof(int));
        cudaMemcpyToSymbol(c_route_alpha_mode, &am, sizeof(int));
        cudaMemcpyToSymbol(c_route_global_alpha, &ga, sizeof(float));
        check("ink_set_route_alpha");
    }

    fn ink_front_ok(int n) noexcept -> bool
    {
        return n % 128 == 0 && n / 4 <= mix_threads && n == 2304;
    }

    fn ink_front(const ink_front_t &f, int n, void *stream) -> void
    {
        if (!ink_front_ok(n) || f.n_q < 0 || f.n_q > max_queries || f.c.n < 0 || f.c.n > ink_max_controls || f.norms.count < 1 || f.norms.count > 3 || (f.c.n && (f.rank % 8 != 0 || f.rank > control_rank)) || (f.router_w && (f.n_expert > mix_threads || f.n_used > f.n_expert)) || !f.bar)
            throw std::runtime_error("ink_front: rows of 2304, 0..4 queries, 0..3 "
                                     "controllers, 1..3 norms");
        const cudaStream_t s = (cudaStream_t)stream;
        switch (f.n_q)
        {
        case 0:
            front_launch<0>(f, n, s);
            break;
        case 1:
            front_launch<1>(f, n, s);
            break;
        case 2:
            front_launch<2>(f, n, s);
            break;
        case 3:
            front_launch<3>(f, n, s);
            break;
        default:
            front_launch<4>(f, n, s);
            break;
        }
        check("ink_front");
    }

    fn ink_situ(const float *gate_up, float s, float *out, int n_ff, float beta,
                float linear_beta, void *stream) -> void
    {
        situ_kernel<<<blocks(n_ff), block_threads, 0, (cudaStream_t)stream>>>(gate_up, s, out, n_ff, beta, linear_beta);
        check("ink_situ");
    }

    fn ink_axpy(float *y, const float *x, float a, size_t n, void *stream) -> void
    {
        axpy_kernel<<<blocks(n), block_threads, 0, (cudaStream_t)stream>>>(y, x, a, n);
        check("ink_axpy");
    }

    fn ink_softcap(float *logits, int n_padded, int n_valid, int n_tokens,
                   float cap, void *stream) -> void
    {
        const size_t n = (size_t)n_tokens * n_padded;
        softcap_kernel<<<blocks(n), block_threads, 0, (cudaStream_t)stream>>>(logits, n_padded, n_valid, n, cap);
        check("ink_softcap");
    }

    namespace
    {

        cx int draft_hd = 128;

        __global__ fn draft_fuse_kernel(const float *__restrict__ feat, size_t k_stride,
                                        size_t t_stride, const float *__restrict__ w,
                                        float *__restrict__ out, int n, int rows)
            -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= (size_t)rows * n)
                return;
            const float *f = feat + i / n * t_stride + i % n;
            out[i] = w[0] * f[0] + w[1] * f[k_stride] + w[2] * f[2 * k_stride] + w[3] * f[3 * k_stride];
        }

        __global__ fn __launch_bounds__(draft_hd / 2)
            draft_norm_rope_kernel(const float *__restrict__ x,
                                   const float *__restrict__ gamma,
                                   float *__restrict__ out, int heads, int pos0,
                                   float eps, double log_theta) -> void
        {
            __shared__ float s_ss[2];
            const int i = threadIdx.x, half = draft_hd / 2;
            const size_t row = (size_t)blockIdx.x * draft_hd;
            const float a = x[row + i], b = x[row + half + i];
            float ss = a * a + b * b;
#pragma unroll
            for (int o = lanes / 2; o > 0; o /= 2)
                ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (i % lanes == 0)
                s_ss[i / lanes] = ss;
            __syncthreads();
            const float scale = 1.0f / sqrtf((s_ss[0] + s_ss[1]) / draft_hd + eps);
            const float na = a * scale * gamma[i], nb = b * scale * gamma[half + i];

            const double angle = (double)(pos0 + (int)(blockIdx.x / heads)) * exp(-log_theta * (2.0 * i / draft_hd));
            const float c = (float)cos(angle), s = (float)sin(angle);
            out[row + i] = na * c - nb * s;
            out[row + half + i] = na * s + nb * c;
        }

        __global__ fn __launch_bounds__(draft_hd)
            draft_attn_kernel(const float *__restrict__ q, const float *__restrict__ k,
                              const float *__restrict__ v,
                              const float *__restrict__ ctx_k,
                              const float *__restrict__ ctx_v, int lo, int hi,
                              float *__restrict__ out, float *__restrict__ scores,
                              int block_n, int n_head, int n_kv) -> void
        {
            __shared__ float s_q[draft_hd], s_red[draft_hd / lanes];
            const int hq = blockIdx.x % n_head, kvh = hq / (n_head / n_kv),
                      n_ctx = hi - lo, n_keys = n_ctx + block_n;
            const int j = threadIdx.x;
            const size_t kv = (size_t)n_kv * draft_hd;
            float *sc = scores + (size_t)blockIdx.x * n_keys;
            s_q[j] = q[(size_t)blockIdx.x * draft_hd + j];
            __syncthreads();

            auto key = [&](const float *ctx, const float *blk, int i)
            {
                return (i < n_ctx ? ctx + (size_t)(lo + i) * kv
                                  : blk + (size_t)(i - n_ctx) * kv) +
                       (size_t)kvh * draft_hd;
            };
            auto reduce = [&](float val, bool is_max)
            {
#pragma unroll
                for (int o = lanes / 2; o > 0; o /= 2)
                {
                    const float other = __shfl_xor_sync(0xffffffffu, val, o);
                    val = is_max ? fmaxf(val, other) : val + other;
                }
                if (j % lanes == 0)
                    s_red[j / lanes] = val;
                __syncthreads();
                float all = s_red[0];
#pragma unroll
                for (int w = 1; w < draft_hd / lanes; ++w)
                    all = is_max ? fmaxf(all, s_red[w]) : all + s_red[w];
                __syncthreads();
                return all;
            };
            float top = -INFINITY;
            for (int i = j; i < n_keys; i += draft_hd)
            {
                const float *kr = key(ctx_k, k, i);
                float dot = 0.0f;
#pragma unroll 8
                for (int d = 0; d < draft_hd; ++d)
                    dot += s_q[d] * kr[d];
                dot *= 0.08838834764831845f;
                sc[i] = dot;
                top = fmaxf(top, dot);
            }
            top = reduce(top, true);
            float sum = 0.0f;
            for (int i = j; i < n_keys; i += draft_hd)
            {
                const float p = expf(sc[i] - top);
                sc[i] = p;
                sum += p;
            }
            sum = reduce(sum, false);
            float acc = 0.0f;
            for (int i = 0; i < n_keys; ++i)
                acc += sc[i] * key(ctx_v, v, i)[j];
            out[(size_t)blockIdx.x * draft_hd + j] = acc / sum;
        }

        __global__ fn draft_swiglu_kernel(const float *__restrict__ g,
                                          const float *__restrict__ u,
                                          float *__restrict__ out, size_t n) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                out[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
        }

        __global__ fn draft_joint_in_kernel(const float *__restrict__ state,
                                            const __half *__restrict__ markov,
                                            const i32 *__restrict__ prev,
                                            const float *__restrict__ hf,
                                            const float *__restrict__ c,
                                            float *__restrict__ in, int rank, int n)
            -> void
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= 2 * rank + 2 * n)
                return;
            in[i] = i < rank ? state[i]
                    : i < 2 * rank
                        ? __half2float(markov[(size_t)prev[0] * rank + i - rank])
                    : i < 2 * rank + n ? hf[i - 2 * rank]
                                       : c[i - 2 * rank - n];
        }

        __global__ fn draft_gates_kernel(const float *__restrict__ z,
                                         const float *__restrict__ bias,
                                         float *__restrict__ state,
                                         float *__restrict__ m, int rank) -> void
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= rank)
                return;
            const float g = 1.0f / (1.0f + expf(-(z[i] + bias[i]))),
                        u = tanhf(z[rank + i] + bias[rank + i]);
            state[i] = g * state[i] + (1.0f - g) * u;
            m[i] = tanhf(z[2 * rank + i] + bias[2 * rank + i]);
        }

        __global__ fn draft_sum3_kernel(const float *__restrict__ a,
                                        const float *__restrict__ b,
                                        const float *__restrict__ c,
                                        float *__restrict__ out, int n) -> void
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                out[i] = a[i] + b[i] + c[i];
        }

    }

    fn ink_draft_fuse(const float *feat, size_t k_stride, size_t t_stride,
                      const float *w, float *out, int n, int rows, void *stream)
        -> void
    {
        draft_fuse_kernel<<<blocks((size_t)rows * n), block_threads, 0,
        (cudaStream_t)stream>>>(feat, k_stride, t_stride, w,
                                  out, n, rows);
        check("ink_draft_fuse");
    }

    fn ink_draft_norm_rope(const float *x, const float *gamma, float *out,
                           int heads, int rows, int head_dim, int pos0, float eps,
                           float theta, void *stream) -> void
    {
        if (head_dim != draft_hd)
            throw std::runtime_error("ink_draft_norm_rope: heads of 128");
        draft_norm_rope_kernel<<<rows * heads, draft_hd / 2, 0,
        (cudaStream_t)stream>>>(x, gamma, out, heads, pos0, eps, std::log((double)theta));
        check("ink_draft_norm_rope");
    }

    fn ink_draft_attn(const float *q, const float *k, const float *v,
                      const float *ctx_k, const float *ctx_v, int lo, int hi,
                      float *out, float *scores, int block_n, int n_head, int n_kv,
                      int head_dim, void *stream) -> void
    {
        if (head_dim != draft_hd || n_head % n_kv != 0)
            throw std::runtime_error("ink_draft_attn: heads of 128");
        draft_attn_kernel<<<block_n * n_head, draft_hd, 0, (cudaStream_t)stream>>>(q, k, v, ctx_k, ctx_v, lo, hi, out, scores, block_n, n_head, n_kv);
        check("ink_draft_attn");
    }

    fn ink_draft_swiglu(const float *g, const float *u, float *out, size_t n,
                        void *stream) -> void
    {
        draft_swiglu_kernel<<<blocks(n), block_threads, 0, (cudaStream_t)stream>>>(g, u, out, n);
        check("ink_draft_swiglu");
    }

    fn ink_draft_joint_in(const float *state, const void *markov_f16,
                          const i32 *prev, const float *hf, const float *c,
                          float *in, int rank, int n, void *stream) -> void
    {
        draft_joint_in_kernel<<<blocks((size_t)2 * rank + 2 * n), block_threads, 0,
        (cudaStream_t)stream>>>(state, (const __half *)markov_f16, prev, hf, c, in, rank, n);
        check("ink_draft_joint_in");
    }

    fn ink_draft_gates(const float *z, const float *bias, float *state, float *m,
                       int rank, void *stream) -> void
    {
        draft_gates_kernel<<<blocks((size_t)rank), block_threads, 0,
        (cudaStream_t)stream>>>(z, bias, state, m, rank);
        check("ink_draft_gates");
    }

    fn ink_draft_sum3(const float *a, const float *b, const float *c, float *out,
                      int n, void *stream) -> void
    {
        draft_sum3_kernel<<<blocks((size_t)n), block_threads, 0,
        (cudaStream_t)stream>>>(a, b, c, out, n);
        check("ink_draft_sum3");
    }

    namespace
    {

        __constant__ i8 k_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                       1, 13, 25, 38, 53, 69, 89, 113};

        __device__ fn iq4nl_index(float x) -> int
        {
            if (x <= k_iq4nl[0])
                return 0;
            if (x >= k_iq4nl[15])
                return 15;
            int lo = 0, hi = 15;
            while (hi - lo > 1)
            {
                const int mid = (lo + hi) / 2;
                if (x < k_iq4nl[mid])
                    hi = mid;
                else
                    lo = mid;
            }
            return x - k_iq4nl[hi - 1] < k_iq4nl[hi] - x ? hi - 1 : hi;
        }

        __global__ fn requant_kernel(int to_type, const float *__restrict__ x,
                                     u8 *__restrict__ out, i64 blocks) -> void
        {
            const i64 ib = (i64)blockIdx.x * blockDim.x + threadIdx.x;
            if (ib >= blocks)
                return;
            float v[32];
            float amax = 0.0f, max = 0.0f;
            for (int j = 0; j < 32; ++j)
            {
                v[j] = x[ib * 32 + j];
                if (fabsf(v[j]) > amax)
                    amax = fabsf(v[j]), max = v[j];
            }
            if (to_type == 6)
            {
                u8 *b = out + ib * 22;
                const float d = max / -16.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                const __half h = __float2half(d);
                memcpy(b, &h, 2);
                u32 qh = 0;
                for (int j = 0; j < 16; ++j)
                {
                    const u8 x0 = (u8)min(31, (int)(i8)(v[j] * id + 16.5f));
                    const u8 x1 = (u8)min(31, (int)(i8)(v[j + 16] * id + 16.5f));
                    b[6 + j] = (x0 & 0x0F) | ((x1 & 0x0F) << 4);
                    qh |= ((x0 & 0x10u) >> 4) << j;
                    qh |= ((x1 & 0x10u) >> 4) << (j + 16);
                }
                memcpy(b + 2, &qh, 4);
                return;
            }
            u8 *b = out + ib * 18;
            u8 levels[32];
            float d = 0.0f;
            if (amax >= 1e-15f)
            {
                float id = -k_iq4nl[0] / max, sumqx = 0.0f, sumq2 = 0.0f;
                for (int j = 0; j < 32; ++j)
                {
                    const float q = k_iq4nl[iq4nl_index(id * v[j])], w = v[j] * v[j];
                    sumqx += w * q * v[j];
                    sumq2 += w * q * q;
                }
                d = sumqx / sumq2;
                float best = d * sumqx;
                for (int t = -7; t <= 7; ++t)
                {
                    id = (t + k_iq4nl[0]) / max;
                    sumqx = sumq2 = 0.0f;
                    for (int j = 0; j < 32; ++j)
                    {
                        const float q = k_iq4nl[iq4nl_index(id * v[j])],
                                    w = v[j] * v[j];
                        sumqx += w * q * v[j];
                        sumq2 += w * q * q;
                    }
                    if (sumq2 > 0.0f && sumqx * sumqx > best * sumq2)
                        d = sumqx / sumq2, best = d * sumqx;
                }
            }
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            for (int j = 0; j < 32; ++j)
                levels[j] = (u8)iq4nl_index(id * v[j]);
            const __half h = __float2half(d);
            memcpy(b, &h, 2);
            for (int j = 0; j < 16; ++j)
                b[2 + j] = levels[j] | (levels[j + 16] << 4);
        }

        __device__ fn qx_quants16(const float *x, i8 *levels) -> float
        {
            float mx = 0.0f, amax = 0.0f;
            for (int i = 0; i < 16; ++i)
                if (fabsf(x[i]) > amax)
                    amax = fabsf(x[i]), mx = x[i];
            if (amax < 1e-15f)
            {
                for (int i = 0; i < 16; ++i)
                    levels[i] = 0;
                return 0.0f;
            }
            float iscale = -32.0f / mx, sumlx = 0.0f, suml2 = 0.0f;
            for (int i = 0; i < 16; ++i)
            {
                const int l = max(-32, min(31, __float2int_rn(iscale * x[i])));
                levels[i] = (i8)(l + 32);
                const float w = x[i] * x[i];
                sumlx += w * x[i] * l;
                suml2 += w * l * l;
            }
            float scale = suml2 != 0.0f ? sumlx / suml2 : 0.0f, best = scale * sumlx;
            for (int is = -9; is <= 9; ++is)
            {
                if (is == 0)
                    continue;
                iscale = -(32 + 0.1f * is) / mx;
                sumlx = suml2 = 0.0f;
                for (int i = 0; i < 16; ++i)
                {
                    const int l = max(-32, min(31, __float2int_rn(iscale * x[i])));
                    const float w = x[i] * x[i];
                    sumlx += w * x[i] * l;
                    suml2 += w * l * l;
                }
                if (suml2 > 0.0f && sumlx * sumlx > best * suml2)
                {
                    for (int i = 0; i < 16; ++i)
                        levels[i] =
                            (i8)(32 + max(-32, min(31, __float2int_rn(iscale * x[i]))));
                    scale = sumlx / suml2;
                    best = scale * sumlx;
                }
            }
            return scale;
        }

        __device__ fn qkx2_quants32(int nmax, const float *x, const float *w,
                                    u8 *levels, float *the_min, float rmin, int nstep)
            -> float
        {
            float mn = x[0], mx = x[0], sum_w = w[0], sum_x = sum_w * x[0];
            for (int i = 1; i < 32; ++i)
            {
                mn = fminf(mn, x[i]), mx = fmaxf(mx, x[i]);
                sum_w += w[i];
                sum_x += w[i] * x[i];
            }
            if (mn > 0.0f)
                mn = 0.0f;
            if (mx == mn)
            {
                for (int i = 0; i < 32; ++i)
                    levels[i] = 0;
                *the_min = -mn;
                return 0.0f;
            }
            float iscale = nmax / (mx - mn), scale = 1.0f / iscale, best_error = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                levels[i] =
                    (u8)max(0, min(nmax, __float2int_rn(iscale * (x[i] - mn))));
                const float diff = scale * levels[i] + mn - x[i];
                best_error += w[i] * diff * diff;
            }
            u8 aux[32];
            for (int is = 0; is <= nstep; ++is)
            {
                iscale = (rmin + 0.1f * is + nmax) / (mx - mn);
                float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
                for (int i = 0; i < 32; ++i)
                {
                    const int l =
                        max(0, min(nmax, __float2int_rn(iscale * (x[i] - mn))));
                    aux[i] = (u8)l;
                    sum_l += w[i] * l;
                    sum_l2 += w[i] * l * l;
                    sum_xl += w[i] * l * x[i];
                }
                const float det = sum_w * sum_l2 - sum_l * sum_l;
                if (det <= 0.0f)
                    continue;
                float this_scale = (sum_w * sum_xl - sum_x * sum_l) / det,
                      this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
                if (this_min > 0.0f)
                    this_min = 0.0f, this_scale = sum_xl / sum_l2;
                float cur = 0.0f;
                for (int i = 0; i < 32; ++i)
                {
                    const float diff = this_scale * aux[i] + this_min - x[i];
                    cur += w[i] * diff * diff;
                }
                if (cur < best_error)
                {
                    for (int i = 0; i < 32; ++i)
                        levels[i] = aux[i];
                    best_error = cur, scale = this_scale, mn = this_min;
                }
            }
            *the_min = -mn;
            return scale;
        }

        __global__ fn requant_q6_k_kernel(const float *__restrict__ x,
                                          u8 *__restrict__ out, i64 blocks) -> void
        {
            const i64 ib = (i64)blockIdx.x * blockDim.x + threadIdx.x;
            if (ib >= blocks)
                return;
            const float *v = x + ib * 256;
            u8 *b = out + ib * 210;
            i8 levels[256];
            float sc[16], max_scale = 0.0f, max_abs = 0.0f;
            for (int j = 0; j < 16; ++j)
            {
                float xs[16];
                for (int i = 0; i < 16; ++i)
                    xs[i] = v[16 * j + i];
                sc[j] = qx_quants16(xs, levels + 16 * j);
                if (fabsf(sc[j]) > max_abs)
                    max_abs = fabsf(sc[j]), max_scale = sc[j];
            }
            if (max_abs < 1e-15f)
            {
                for (int i = 0; i < 210; ++i)
                    b[i] = 0;
                return;
            }
            const float iscale = -128.0f / max_scale;
            const __half dh = __float2half(1.0f / iscale);
            i8 *scales = reinterpret_cast<i8 *>(b + 192);
            for (int j = 0; j < 16; ++j)
                scales[j] = (i8)min(127, __float2int_rn(iscale * sc[j]));
            for (int j = 0; j < 16; ++j)
            {
                const float d = __half2float(dh) * scales[j];
                if (d == 0.0f)
                    continue;
                for (int i = 0; i < 16; ++i)
                    levels[16 * j + i] =
                        (i8)(32 + max(-32, min(31, __float2int_rn(v[16 * j + i] / d))));
            }
            u8 *ql = b, *qh = b + 128;
            for (int j = 0; j < 256; j += 128, ql += 64, qh += 32)
                for (int l = 0; l < 32; ++l)
                {
                    const u8 q1 = levels[j + l] & 0xF, q2 = levels[j + l + 32] & 0xF,
                             q3 = levels[j + l + 64] & 0xF,
                             q4 = levels[j + l + 96] & 0xF;
                    ql[l] = q1 | (q3 << 4);
                    ql[l + 32] = q2 | (q4 << 4);
                    qh[l] = (levels[j + l] >> 4) | ((levels[j + l + 32] >> 4) << 2) | ((levels[j + l + 64] >> 4) << 4) | ((levels[j + l + 96] >> 4) << 6);
                }
            const unsigned short du = __half_as_ushort(dh);
            b[208] = (u8)du, b[209] = (u8)(du >> 8);
        }

        __global__ fn requant_qk_kernel(int nmax, const float *__restrict__ x,
                                        u8 *__restrict__ out, i64 blocks) -> void
        {
            const i64 ib = (i64)blockIdx.x * blockDim.x + threadIdx.x;
            if (ib >= blocks)
                return;
            const bool q5 = nmax == 31;
            const float *v = x + ib * 256;
            u8 *b = out + ib * (q5 ? 176 : 144);
            u8 levels[256];
            float mins[8], scales[8], max_scale = 0.0f, max_min = 0.0f;
            for (int j = 0; j < 8; ++j)
            {
                float xs[32], w[32], sum_x2 = 0.0f;
                for (int l = 0; l < 32; ++l)
                    xs[l] = v[32 * j + l], sum_x2 += xs[l] * xs[l];
                const float av_x = sqrtf(sum_x2 / 32);
                for (int l = 0; l < 32; ++l)
                    w[l] = av_x + fabsf(xs[l]);
                scales[j] = qkx2_quants32(nmax, xs, w, levels + 32 * j, &mins[j],
                                          q5 ? -0.5f : -1.0f, q5 ? 15 : 20);
                max_scale = fmaxf(max_scale, scales[j]);
                max_min = fmaxf(max_min, mins[j]);
            }
            const float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
            const float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
            u8 *sc = b + 4;
            for (int j = 0; j < 12; ++j)
                sc[j] = 0;
            for (int j = 0; j < 8; ++j)
            {
                const u8 ls =
                    (u8)min(63, (int)(u8)__float2int_rn(inv_scale * scales[j]));
                const u8 lm =
                    (u8)min(63, (int)(u8)__float2int_rn(inv_min * mins[j]));
                if (j < 4)
                {
                    sc[j] = ls, sc[j + 4] = lm;
                }
                else
                {
                    sc[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                    sc[j - 4] |= (ls >> 4) << 6;
                    sc[j] |= (lm >> 4) << 6;
                }
            }

            const __half dh = __float2half(max_scale / 63.0f),
                         mh = __float2half(max_min / 63.0f);
            *reinterpret_cast<u32 *>(b) =
                __half_as_ushort(dh) | ((u32)__half_as_ushort(mh) << 16);
            for (int j = 0; j < 8; ++j)
            {
                const int s =
                    j < 4 ? sc[j] & 63 : (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                const int m =
                    j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                const float d = __half2float(dh) * s;
                if (d == 0.0f)
                    continue;
                const float dm = __half2float(mh) * m;
                for (int i = 0; i < 32; ++i)
                    levels[32 * j + i] = (u8)max(
                        0, min(nmax, __float2int_rn((v[32 * j + i] + dm) / d)));
            }
            if (q5)
            {
                u8 *qh = b + 16, *ql = b + 48;
                for (int j = 0; j < 32; ++j)
                    qh[j] = 0;
                u8 m1 = 1, m2 = 2;
                for (int n = 0; n < 256; n += 64, ql += 32, m1 <<= 2, m2 <<= 2)
                    for (int j = 0; j < 32; ++j)
                    {
                        int l1 = levels[n + j], l2 = levels[n + j + 32];
                        if (l1 > 15)
                            l1 -= 16, qh[j] |= m1;
                        if (l2 > 15)
                            l2 -= 16, qh[j] |= m2;
                        ql[j] = (u8)(l1 | (l2 << 4));
                    }
                return;
            }
            u8 *q = b + 16;
            for (int j = 0; j < 256; j += 64, q += 32)
                for (int l = 0; l < 32; ++l)
                    q[l] = levels[j + l] | (levels[j + l + 32] << 4);
        }

    }

    namespace
    {
        cx int hp_group = 10;
        cx int hp_group1 = 6;
        cx int hp_warps = 8;

        cx int hp_bins = 1024;

        cx float hp_range = 128.0f;

        cx int hp_max = 0, hp_count = 1, hp_hist = 2, hp_cand = hp_hist + hp_bins;

        __device__ __forceinline__ fn ordered(float f) -> int
        {
            const int i = __float_as_int(f);
            return i >= 0 ? i : i ^ 0x7fffffff;
        }
        __device__ __forceinline__ fn unordered(int i) -> float
        {
            return __int_as_float(i >= 0 ? i : i ^ 0x7fffffff);
        }

        __global__ fn head_proxy_kernel(const float *__restrict__ w,
                                        u8 *__restrict__ out, int groups, i64 n) -> void
        {
            const i64 gi = (i64)blockIdx.x * blockDim.x + threadIdx.x;
            if (gi >= n)
                return;
            const float *x = w + gi * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
                amax = fmaxf(amax, fabsf(x[i]));
            float d = 0.0f, best = INFINITY;

            for (int t = 0; t < 12 && amax > 0.0f; ++t)
            {
                const float dt = amax * (0.30f + 0.04f * t), it = 1.0f / dt;
                float e = 0.0f;
                for (int i = 0; i < 32; ++i)
                {
                    const float v =
                        ((float)min(3, max(0, (int)floorf(x[i] * it + 2.0f))) - 1.5f) * dt - x[i];
                    e += v * v;
                }
                if (e < best)
                    best = e, d = dt;
            }
            u32 c[2] = {0u, 0u};
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const u32 q = d > 0.0f
                                  ? (u32)min(3, max(0, (int)floorf(x[i] * id + 2.0f)))
                                  : 2u;
                c[(i % 8) / 4] |= q << (8 * (i % 4) + 2 * (i / 8));
            }
            const i64 row = gi / groups;
            const int g = (int)(gi % groups);
            u8 *r = out + row * groups * hp_group;
            *reinterpret_cast<uint2 *>(r + 8 * g) = make_uint2(c[0], c[1]);
            *reinterpret_cast<unsigned short *>(r + 8 * groups + 2 * g) =
                __half_as_ushort(__float2half(d));
        }

        __global__ fn head_proxy1_kernel(const float *__restrict__ w,
                                         u8 *__restrict__ out, int groups, i64 n_groups)
            -> void
        {
            const i64 gi = (i64)blockIdx.x * blockDim.x + threadIdx.x;
            if (gi >= n_groups)
                return;
            const float *x = w + gi * 32;
            u32 c = 0u;
            float sum = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                sum += fabsf(x[i]);
                if (x[i] >= 0.0f)
                    c |= 1u << (8 * (i % 4) + i / 4);
            }
            const i64 row = gi / groups;
            const int g = (int)(gi % groups);
            u8 *r = out + row * groups * hp_group1;
            *reinterpret_cast<u32 *>(r + 4 * g) = c;
            *reinterpret_cast<unsigned short *>(r + 4 * groups + 2 * g) =
                __half_as_ushort(__float2half(sum * (1.0f / 32.0f)));
        }

        __global__ fn head_proxy1_g64_kernel(const float *__restrict__ w,
                                             u8 *__restrict__ out, int groups, i64 n_sg)
            -> void
        {
            const i64 sgi = (i64)blockIdx.x * blockDim.x + threadIdx.x;
            if (sgi >= n_sg)
                return;
            const int n_sg_row = groups >> 1;
            const i64 row = sgi / n_sg_row;
            const int sg = (int)(sgi % n_sg_row);
            const size_t row_b = (size_t)groups * 4 + (size_t)n_sg_row * 2;
            u8 *r = out + row * row_b;
            float sum = 0.0f;
            for (int sub = 0; sub < 2; ++sub)
            {
                const float *x = w + (sgi * 2 + sub) * 32;
                u32 c = 0u;
                for (int i = 0; i < 32; ++i)
                {
                    sum += fabsf(x[i]);
                    if (x[i] >= 0.0f)
                        c |= 1u << (8 * (i % 4) + i / 4);
                }
                *reinterpret_cast<u32 *>(r + 4 * (sg * 2 + sub)) = c;
            }
            *reinterpret_cast<unsigned short *>(r + 4 * groups + 2 * sg) =
                __half_as_ushort(__float2half(sum * (1.0f / 64.0f)));
        }

        cx int hp_rows = 4;
        template <int group_n, int bits_n, int g64 = 0>
        __global__ fn __launch_bounds__(hp_warps * 32)
            head_proxy_gemv_kernel(const u8 *__restrict__ proxy,
                                   const q81 *__restrict__ xq, float *__restrict__ pl,
                                   int *__restrict__ aux, int n_valid, int n_rows)
                -> void
        {
            cx int per_lane = group_n * hp_rows / 32;
            static_assert(group_n * hp_rows % 32 == 0,
                          "a warp's groups of HP_ROWS rows fill its lanes");
            __shared__ int4 s_q0[group_n], s_q1[group_n];
            __shared__ float2 s_ds[group_n];
            __shared__ float part[33];
            for (int i = threadIdx.x; i < group_n * 8; i += blockDim.x)
            {
                const int g = i >> 3, w = i & 7;
                const int v = reinterpret_cast<const int *>(xq[g].qs)[w];
                reinterpret_cast<int *>(w < 4 ? s_q0 : s_q1)[g * 4 + (w & 3)] = v;
            }
            for (int i = threadIdx.x; i < group_n; i += blockDim.x)
                s_ds[i] = __half22float2(xq[i].ds);
            __syncthreads();
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            float best = neg_inf;
            cx int row_b = bits_n == 1
                               ? (g64 ? (group_n * 4 + (group_n >> 1) * 2)
                                      : (group_n * hp_group1))
                               : (group_n * hp_group);
            for (int row0 = (blockIdx.x * hp_warps + warp) * hp_rows; row0 < n_rows;
                 row0 += gridDim.x * hp_warps * hp_rows)
            {
                const u8 *base = proxy + (size_t)row0 * row_b;
                uint2 c[per_lane];
                unsigned short dq[per_lane];
#pragma unroll
                for (int i = 0; i < per_lane; ++i)
                {
                    const int j = lane + 32 * i, r = j / group_n, g = j % group_n;
                    const bool ok = row0 + r < n_rows;
                    const u8 *rb = base + (size_t)r * row_b;
                    if cx (bits_n == 1)
                    {
                        c[i] = make_uint2(
                            ok ? *reinterpret_cast<const u32 *>(rb + 4 * g) : 0u, 0u);
                        dq[i] = ok ? *reinterpret_cast<const unsigned short *>(
                                         rb + 4 * group_n + 2 * (g64 ? (g >> 1) : g))
                                   : (unsigned short)0;
                    }
                    else
                    {
                        c[i] = ok ? *reinterpret_cast<const uint2 *>(rb + 8 * g)
                                  : make_uint2(0u, 0u);
                        dq[i] = ok ? *reinterpret_cast<const unsigned short *>(
                                         rb + 8 * group_n + 2 * g)
                                   : (unsigned short)0;
                    }
                }
                float acc[hp_rows] = {};
#pragma unroll
                for (int i = 0; i < per_lane; ++i)
                {
                    const int j = lane + 32 * i, r = j / group_n, g = j % group_n;
                    const int4 a0 = s_q0[g], a1 = s_q1[g];
                    int s = 0;
                    if cx (bits_n == 1)
                    {
                        const u32 w = c[i].x;
                        s = LITOR_DP4A((int)(w & 0x01010101u), a0.x, s);
                        s = LITOR_DP4A((int)((w >> 1) & 0x01010101u), a0.y, s);
                        s = LITOR_DP4A((int)((w >> 2) & 0x01010101u), a0.z, s);
                        s = LITOR_DP4A((int)((w >> 3) & 0x01010101u), a0.w, s);
                        s = LITOR_DP4A((int)((w >> 4) & 0x01010101u), a1.x, s);
                        s = LITOR_DP4A((int)((w >> 5) & 0x01010101u), a1.y, s);
                        s = LITOR_DP4A((int)((w >> 6) & 0x01010101u), a1.z, s);
                        s = LITOR_DP4A((int)((w >> 7) & 0x01010101u), a1.w, s);
                    }
                    else
                    {
                        const u32 wx = c[i].x, wy = c[i].y;
                        s = LITOR_DP4A((int)(wx & 0x03030303u), a0.x, s);
                        s = LITOR_DP4A((int)(wy & 0x03030303u), a0.y, s);
                        s = LITOR_DP4A((int)((wx >> 2) & 0x03030303u), a0.z, s);
                        s = LITOR_DP4A((int)((wy >> 2) & 0x03030303u), a0.w, s);
                        s = LITOR_DP4A((int)((wx >> 4) & 0x03030303u), a1.x, s);
                        s = LITOR_DP4A((int)((wy >> 4) & 0x03030303u), a1.y, s);
                        s = LITOR_DP4A((int)((wx >> 6) & 0x03030303u), a1.z, s);
                        s = LITOR_DP4A((int)((wy >> 6) & 0x03030303u), a1.w, s);
                    }
                    const float2 ds = s_ds[g];
                    const float v = bits_n == 1
                                        ? __half2float(__ushort_as_half(dq[i])) * (2.0f * ds.x * (float)s - ds.y)
                                        : __half2float(__ushort_as_half(dq[i])) * (ds.x * (float)s - 1.5f * ds.y);
#pragma unroll
                    for (int q = 0; q < hp_rows; ++q)
                        acc[q] += r == q ? v : 0.0f;
                }
#pragma unroll
                for (int q = 0; q < hp_rows; ++q)
                {
                    float a = acc[q];
                    for (int o = 16; o > 0; o >>= 1)
                        a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0 && row0 + q < n_rows)
                    {
                        const float v = row0 + q < n_valid ? a : neg_inf;
                        pl[row0 + q] = v;
                        best = fmaxf(best, v);
                    }
                }
            }
            best = block_fold(best, part, true);
            if (threadIdx.x == 0)
                atomicMax(aux + hp_max, ordered(best));
        }

        __global__ fn head_hist_kernel(const float *__restrict__ pl,
                                       int *__restrict__ aux, int n) -> void
        {
            __shared__ int hist[hp_bins];
            for (int i = threadIdx.x; i < hp_bins; i += blockDim.x)
                hist[i] = 0;
            __syncthreads();
            const float lo = unordered(aux[hp_max]) - hp_range;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += gridDim.x * blockDim.x)
            {
                const float v = pl[i];
                if (v >= lo)
                    atomicAdd(&hist[min(hp_bins - 1,
                                        (int)((v - lo) * (hp_bins / hp_range)))],
                              1);
            }
            __syncthreads();
            for (int i = threadIdx.x; i < hp_bins; i += blockDim.x)
                if (hist[i])
                    atomicAdd(aux + hp_hist + i, hist[i]);
        }

        cx int hp_select_threads = hp_bins / 4;
        __global__ fn __launch_bounds__(hp_select_threads)
            head_select_kernel(const float *__restrict__ pl, int *__restrict__ aux,
                               float *__restrict__ logits, int n, int select) -> void
        {
            __shared__ int warp_sum[hp_select_threads / 32], pick;
            const int t = threadIdx.x, lane = t % 32, w = t / 32,
                      top = hp_bins - 1 - 4 * t;
            int c[4], own = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u)
                own += c[u] = aux[hp_hist + top - u];
            int inc = own;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                const int y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o)
                    inc += y;
            }
            if (lane == 31)
                warp_sum[w] = inc;
            if (t == 0)
                pick = 0;
            __syncthreads();
            int cum = inc - own;
            for (int j = 0; j < w; ++j)
                cum += warp_sum[j];
#pragma unroll
            for (int u = 0; u < 4; ++u)
                if ((cum += c[u]) >= select && top - u > 0)
                {
                    atomicMax(&pick, top - u);
                    break;
                }
            __syncthreads();
            const float lo = unordered(aux[hp_max]) - hp_range;
            const float thr = lo + (float)pick * (hp_range / hp_bins);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += gridDim.x * blockDim.x)
            {
                logits[i] = neg_inf;
                if (pl[i] >= thr)
                {
                    const int k = atomicAdd(aux + hp_count, 1);
                    if (k < ink_head_cap)
                        aux[hp_cand + k] = i;
                }
            }
        }

        template <int qtype>
        __global__ fn __launch_bounds__(hp_warps * 32)
            head_exact_kernel(const u8 *__restrict__ head, const float *__restrict__ h,
                              const int *__restrict__ aux, float *__restrict__ logits,
                              int n_in, float cap) -> void
        {
            cx int block_bytes = qtype == 12 ? 144 : 176,
                   qs_bytes = qtype == 12 ? 16 : 48;
            const int count = min(aux[hp_count], ink_head_cap);
            const int lane = threadIdx.x % 32, nsb = n_in / 256, gi = lane / 4,
                      t0 = 8 * (lane % 4), j64 = gi / 2, hi = gi % 2;
            const int step = gridDim.x * hp_warps;
            for (int k = blockIdx.x * hp_warps + threadIdx.x / 32; k < count; k += step)
            {
                const int row = aux[hp_cand + k];
                const u8 *r = head + (size_t)row * nsb * block_bytes;
                float acc = 0.0f;
                for (int b = 0; b < nsb; ++b)
                {
                    const u8 *sb = r + (size_t)b * block_bytes;
                    const float d = __half2float(
                        __ushort_as_half(*reinterpret_cast<const unsigned short *>(sb)));
                    const float dmin = __half2float(
                        __ushort_as_half(*reinterpret_cast<const unsigned short *>(sb + 2)));
                    const u8 *sc = sb + 4;
                    const int s = gi < 4 ? sc[gi] & 63
                                         : (sc[gi + 4] & 0xF) | ((sc[gi - 4] >> 6) << 4);
                    const int m =
                        gi < 4 ? sc[gi + 4] & 63 : (sc[gi + 4] >> 4) | ((sc[gi] >> 6) << 4);
                    const float d1 = d * (float)s, m1 = dmin * (float)m;
                    const uint2 q =
                        *reinterpret_cast<const uint2 *>(sb + qs_bytes + 32 * j64 + t0);
                    uint2 qh = make_uint2(0u, 0u);
                    if cx (qtype == 13)
                        qh = *reinterpret_cast<const uint2 *>(sb + 16 + t0);
                    const float4 x0 =
                        *reinterpret_cast<const float4 *>(h + 256 * b + 32 * gi + t0);
                    const float4 x1 =
                        *reinterpret_cast<const float4 *>(h + 256 * b + 32 * gi + t0 + 4);
                    const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        const u32 word = i < 4 ? q.x : q.y, hword = i < 4 ? qh.x : qh.y;
                        int v = (int)((word >> (8 * (i % 4) + 4 * hi)) & 0xFu);
                        if cx (qtype == 13)
                            v += (int)((hword >> (8 * (i % 4) + 2 * j64 + hi)) & 1u) << 4;
                        acc += (d1 * (float)v - m1) * xv[i];
                    }
                }
                for (int o = 16; o > 0; o >>= 1)
                    acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (lane == 0)
                    logits[row] = cap > 0.0f ? cap * fast_tanhf(acc / cap) : acc;
            }
        }

        __global__ fn __launch_bounds__(hp_warps * 32)
            head_exact_q8_packed_kernel(const i8 *__restrict__ qs,
                                        const __half *__restrict__ dpl,
                                        const float *__restrict__ h,
                                        const int *__restrict__ aux,
                                        float *__restrict__ logits, int n_in,
                                        float cap) -> void
        {
            const int count = min(aux[hp_count], ink_head_cap);
            const int lane = threadIdx.x % 32, nb = n_in / 32;
            const int step = gridDim.x * hp_warps;
            for (int k = blockIdx.x * hp_warps + threadIdx.x / 32; k < count; k += step)
            {
                const int row = aux[hp_cand + k];
                const i8 *qr = qs + (size_t)row * n_in;
                const __half *dr = dpl + (size_t)row * nb;
                float acc = 0.0f;
                for (int b = 0; b < nb; ++b)
                    acc = fmaf(__half2float(__ldg(dr + b)) * (float)__ldg(qr + 32 * b + lane),
                               h[32 * b + lane], acc);
                for (int o = 16; o > 0; o >>= 1)
                    acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (lane == 0)
                    logits[row] = cap > 0.0f ? cap * fast_tanhf(acc / cap) : acc;
            }
        }

        __global__ fn __launch_bounds__(hp_warps * 32)
            head_exact_q8_0_kernel(const u8 *__restrict__ head,
                                   const float *__restrict__ h,
                                   const int *__restrict__ aux,
                                   float *__restrict__ logits, int n_in, float cap)
                -> void
        {
            const int count = min(aux[hp_count], ink_head_cap);
            const int lane = threadIdx.x % 32, nb = n_in / 32;
            const int step = gridDim.x * hp_warps;
            for (int k = blockIdx.x * hp_warps + threadIdx.x / 32; k < count; k += step)
            {
                const int row = aux[hp_cand + k];
                const u8 *r = head + (size_t)row * nb * 34;
                float acc = 0.0f;
                for (int b = 0; b < nb; ++b)
                {
                    const u8 *blk = r + (size_t)b * 34;
                    const float d = __half2float(
                        __ushort_as_half(*reinterpret_cast<const unsigned short *>(blk)));
                    acc = fmaf(d * (float)static_cast<i8>(blk[2 + lane]),
                               h[32 * b + lane], acc);
                }
                for (int o = 16; o > 0; o >>= 1)
                    acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (lane == 0)
                    logits[row] = cap > 0.0f ? cap * fast_tanhf(acc / cap) : acc;
            }
        }

        __global__ fn __launch_bounds__(hp_warps * 32)
            head_exact_q6_k_kernel(const u8 *__restrict__ head,
                                   const float *__restrict__ h,
                                   const int *__restrict__ aux,
                                   float *__restrict__ logits, int n_in, float cap)
                -> void
        {
            const int count = min(aux[hp_count], ink_head_cap);
            const int lane = threadIdx.x % 32, nsb = n_in / 256, is = lane >> 4;
            const int step = gridDim.x * hp_warps;
            for (int k = blockIdx.x * hp_warps + threadIdx.x / 32; k < count; k += step)
            {
                const int row = aux[hp_cand + k];
                const u8 *r = head + (size_t)row * nsb * 210;
                float acc = 0.0f;
                for (int b = 0; b < nsb; ++b)
                {
                    const u8 *sb = r + (size_t)b * 210;
                    const float d = __half2float(
                        __ushort_as_half(*reinterpret_cast<const unsigned short *>(sb + 208)));
#pragma unroll
                    for (int half = 0; half < 2; ++half)
                    {
                        const u8 *ql = sb + 64 * half;
                        const u8 *qh = sb + 128 + 32 * half;
                        const i8 *sc = reinterpret_cast<const i8 *>(sb + 192 + 8 * half);
                        const float *xp = h + 256 * b + 128 * half;
                        const u8 hq = qh[lane];
                        const u8 l0 = ql[lane], l1 = ql[lane + 32];
                        const int q1 = (int)((l0 & 0xFu) | (((hq >> 0) & 3u) << 4)) - 32;
                        const int q2 = (int)((l1 & 0xFu) | (((hq >> 2) & 3u) << 4)) - 32;
                        const int q3 = (int)((l0 >> 4) | (((hq >> 4) & 3u) << 4)) - 32;
                        const int q4 = (int)((l1 >> 4) | (((hq >> 6) & 3u) << 4)) - 32;
                        acc += d * ((float)sc[is + 0] * (float)q1 * xp[lane + 0] +
                                    (float)sc[is + 2] * (float)q2 * xp[lane + 32] +
                                    (float)sc[is + 4] * (float)q3 * xp[lane + 64] +
                                    (float)sc[is + 6] * (float)q4 * xp[lane + 96]);
                    }
                }
                for (int o = 16; o > 0; o >>= 1)
                    acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (lane == 0)
                    logits[row] = cap > 0.0f ? cap * fast_tanhf(acc / cap) : acc;
            }
        }
    }

    fn head_g64_on() -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_HEAD_G64");
            return v && *v == '1';
        }();
        return on;
    }

    fn ink_head_proxy_bytes(int n_in, int n_rows, int bits) -> size_t
    {
        if (bits == 1 && head_g64_on())
            return (size_t)n_rows * ((size_t)(n_in / 32) * 4 + (size_t)(n_in / 64) * 2);
        return (size_t)n_rows * (n_in / 32) * (bits == 1 ? hp_group1 : hp_group);
    }
    fn ink_head_aux_ints() -> int
    {
        return hp_cand + ink_head_cap;
    }
    fn ink_head2_ok(int head_type, int n_in) -> bool
    {
        return (head_type == 8 || head_type == 12 || head_type == 13 || head_type == 14) &&
               (n_in == 2048 || n_in == 2304 || n_in == 3072);
    }

    fn ink_head_proxy(const float *w, void *proxy, int n_in, int row0, int rows,
                      void *stream, int bits) -> void
    {
        const int groups = n_in / 32;
        const i64 n = (i64)rows * groups;
        if (bits == 1 && head_g64_on())
        {
            const i64 n_sg = (i64)rows * (groups / 2);
            const size_t row_b = (size_t)groups * 4 + (size_t)(groups / 2) * 2;
            head_proxy1_g64_kernel<<<(unsigned)((n_sg + 127) / 128), 128, 0,
            (cudaStream_t)stream>>>(w, (u8 *)proxy + (size_t)row0 * row_b, groups, n_sg);
        }
        else if (bits == 1)
            head_proxy1_kernel<<<(unsigned)((n + 127) / 128), 128, 0,
            (cudaStream_t)stream>>>(w, (u8 *)proxy + (size_t)row0 * groups * hp_group1, groups, n);
        else
            head_proxy_kernel<<<(unsigned)((n + 127) / 128), 128, 0,
            (cudaStream_t)stream>>>(w, (u8 *)proxy + (size_t)row0 * groups * hp_group, groups, n);
        check("ink_head_proxy");
    }

    template <int group_n, int bits_n, int g64 = 0>
    fn proxy_grid(int sms) -> unsigned
    {
        static const int per = []
        {
            int b = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &b, head_proxy_gemv_kernel<group_n, bits_n, g64>, hp_warps * 32, 0);
            if (const char *v = std::getenv("LITOR_INK_HP_BPS"))
                b = std::atoi(v);
            return std::max(1, b);
        }();
        return (unsigned)(sms * per);
    }

    fn ink_head2(const void *proxy, const void *head, int head_type, const void *xq,
                 const float *h, float *proxy_logits, int *aux, float *logits,
                 int n_in, int n_valid, int n_padded, float cap, void *stream,
                 int bits, int select) -> void
    {
        if (!ink_head2_ok(head_type, n_in))
            throw std::runtime_error(
                "ink_head2: a Q4_K or Q5_K head of at most 3072 inputs");
        const cudaStream_t st = (cudaStream_t)stream;
        cudaMemsetAsync(aux, 0, (size_t)hp_cand * sizeof(int), st);

        cudaMemsetAsync(aux + hp_max, 0x80, sizeof(int), st);
        int sms = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        const u8 *pr = (const u8 *)proxy;
        const q81 *xr = (const q81 *)xq;
        cx int proxy_threads = hp_warps * 32;
        const bool g64 = bits == 1 && head_g64_on();
        if (n_in == 2048 && bits == 1 && g64)
            head_proxy_gemv_kernel<64, 1, 1><<<proxy_grid<64, 1, 1>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else if (n_in == 2048 && bits == 1)
            head_proxy_gemv_kernel<64, 1, 0><<<proxy_grid<64, 1, 0>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else if (n_in == 2048)
            head_proxy_gemv_kernel<64, 2, 0><<<proxy_grid<64, 2, 0>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else if (n_in == 2304 && bits == 1 && g64)
            head_proxy_gemv_kernel<72, 1, 1><<<proxy_grid<72, 1, 1>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else if (n_in == 2304 && bits == 1)
            head_proxy_gemv_kernel<72, 1, 0><<<proxy_grid<72, 1, 0>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else if (n_in == 2304)
            head_proxy_gemv_kernel<72, 2, 0><<<proxy_grid<72, 2, 0>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else if (bits == 1 && g64)
            head_proxy_gemv_kernel<96, 1, 1><<<proxy_grid<96, 1, 1>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else if (bits == 1)
            head_proxy_gemv_kernel<96, 1, 0><<<proxy_grid<96, 1, 0>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        else
            head_proxy_gemv_kernel<96, 2, 0><<<proxy_grid<96, 2, 0>(sms), proxy_threads, 0, st>>>(pr, xr, proxy_logits, aux, n_valid, n_padded);
        head_hist_kernel<<<(unsigned)(sms * 4), 256, 0, st>>>(proxy_logits, aux, n_padded);
        head_select_kernel<<<(unsigned)(sms * 4), hp_select_threads, 0, st>>>(proxy_logits, aux, logits, n_padded, std::clamp(select, 1, ink_head_cap));
        const unsigned exact_grid = (unsigned)std::min(ink_head_cap / hp_warps, std::max(sms * 8, 64));
        if (head_type == 8)
        {
            const int8_t *qs = nullptr;
            const void *dpl = nullptr;
            int pn_in = 0, pn_out = 0;
            if (native_q8_0_packed_lookup(head, &qs, &dpl, &pn_in, &pn_out) && pn_in == n_in)
                head_exact_q8_packed_kernel<<<exact_grid, hp_warps * 32, 0, st>>>((const i8 *)qs, (const __half *)dpl, h, aux, logits, n_in, cap);
            else
                head_exact_q8_0_kernel<<<exact_grid, hp_warps * 32, 0, st>>>((const u8 *)head, h, aux, logits, n_in, cap);
        }
        else if (head_type == 12)
            head_exact_kernel<12><<<exact_grid, hp_warps * 32, 0, st>>>((const u8 *)head, h, aux, logits, n_in, cap);
        else if (head_type == 14)
            head_exact_q6_k_kernel<<<exact_grid, hp_warps * 32, 0, st>>>((const u8 *)head, h, aux, logits, n_in, cap);
        else
            head_exact_kernel<13><<<exact_grid, hp_warps * 32, 0, st>>>((const u8 *)head, h, aux, logits, n_in, cap);
        check("ink_head2");
    }

    __global__ fn head_pick_kernel(const int *__restrict__ aux,
                                   const float *__restrict__ logits,
                                   i32 *__restrict__ out) -> void
    {
        __shared__ float sv[32];
        __shared__ int si[32];
        const int count = min(aux[hp_count], ink_head_cap), lane = threadIdx.x % 32,
                  w = threadIdx.x / 32;
        float bv = neg_inf;
        int bi = 0x7fffffff;
        auto take = [&](float v, int i)
        {
            if (v > bv || (v == bv && i < bi))
                bv = v, bi = i;
        };
        for (int k = threadIdx.x; k < count; k += blockDim.x)
        {
            const int i = aux[hp_cand + k];
            take(logits[i], i);
        }
        for (int o = 16; o > 0; o >>= 1)
        {
            const float v = __shfl_xor_sync(0xffffffffu, bv, o);
            const int i = __shfl_xor_sync(0xffffffffu, bi, o);
            take(v, i);
        }
        if (lane == 0)
            sv[w] = bv, si[w] = bi;
        __syncthreads();
        if (w > 0)
            return;
        bv = lane < (int)blockDim.x / 32 ? sv[lane] : neg_inf;
        bi = lane < (int)blockDim.x / 32 ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1)
        {
            const float v = __shfl_xor_sync(0xffffffffu, bv, o);
            const int i = __shfl_xor_sync(0xffffffffu, bi, o);
            take(v, i);
        }
        if (lane == 0)
            *out = bi == 0x7fffffff ? 0 : bi;
    }

    fn ink_head2_pick(const int *aux, const float *logits, i32 *out, void *stream)
        -> void
    {
        head_pick_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(aux, logits, out);
        check("ink_head2_pick");
    }

    namespace
    {
        __device__ __forceinline__ fn philox_u(u64 seed, u64 ctr) -> float
        {
            u32 c0 = (u32)ctr, c1 = (u32)(ctr >> 32);
            u32 c2 = (u32)seed, c3 = (u32)(seed >> 32);
#pragma unroll
            for (int i = 0; i < 10; ++i)
            {
                const u32 hi0 = __umulhi(0x9E3779B9u, c0);
                const u32 hi1 = __umulhi(0xBB67AE85u, c2);
                const u32 lo0 = 0x9E3779B9u * c0;
                const u32 lo1 = 0xBB67AE85u * c2;
                c0 = hi1 ^ c1 ^ (u32)i;
                c1 = lo1;
                c2 = hi0 ^ c3;
                c3 = lo0;
            }
            return (float)(c0 >> 8) * (1.0f / 16777216.0f);
        }

        __global__ fn head_sample_kernel(const int *__restrict__ aux,
                                         const float *__restrict__ logits,
                                         const i32 *__restrict__ hist, int hlen,
                                         float temp, int top_k, float top_p,
                                         float min_p, float pen_rep, float pen_freq,
                                         float pen_pres, u64 seed, u64 ctr,
                                         i32 *__restrict__ out) -> void
        {
            __shared__ float sv[8], top_v[256];
            __shared__ int si[8], top_i[256];
            const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
            const int count = min(aux[hp_count], ink_head_cap);
            if (count <= 0)
            {
                if (tid == 0)
                    *out = 0;
                return;
            }
            const int k_lim = min(count, min(256, top_k > 0 ? top_k : 256));
            const bool has_pen = hist && hlen > 0 && (pen_rep != 1.0f || pen_freq != 0.0f || pen_pres != 0.0f);
            auto score = [&](int id) -> float
            {
                float v = logits[id];
                if (!has_pen)
                    return v;
                int c = 0;
                for (int h = 0; h < hlen; ++h)
                    c += (hist[h] == id);
                if (c > 0)
                {
                    v = v <= 0.0f ? (v * pen_rep) : (v / pen_rep);
                    v -= (float)c * pen_freq + pen_pres;
                }
                return v;
            };
            if (top_k <= 0 && (top_p <= 0.0f || top_p >= 1.0f))
            {
                float bv = neg_inf;
                int bi = 0x7fffffff;
                for (int k = tid; k < count; k += 256)
                {
                    const int id = aux[hp_cand + k];
                    const float v = score(id);
                    if (v > bv || (v == bv && id < bi))
                        bv = v, bi = id;
                }
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float v = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int id = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (v > bv || (v == bv && id < bi))
                        bv = v, bi = id;
                }
                if (lane == 0)
                    sv[w] = bv, si[w] = bi;
                __syncthreads();
                if (w == 0)
                {
                    bv = lane < 8 ? sv[lane] : neg_inf;
                    bi = lane < 8 ? si[lane] : 0x7fffffff;
                    for (int o = 4; o > 0; o >>= 1)
                    {
                        const float v = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int id = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (v > bv || (v == bv && id < bi))
                            bv = v, bi = id;
                    }
                    if (lane == 0)
                        sv[0] = bv, si[0] = bi;
                }
                __syncthreads();
                const float mx = sv[0];
                const int best_id = si[0];
                if (best_id == 0x7fffffff || temp <= 0.0f)
                {
                    if (tid == 0)
                        *out = best_id == 0x7fffffff ? 0 : best_id;
                    return;
                }
                const float inv_t = 1.0f / temp;
                const float thr = min_p > 0.0f ? (mx + logf(min_p)) : neg_inf;
                float gv = neg_inf;
                int gi = 0x7fffffff;
                for (int k = tid; k < count; k += 256)
                {
                    const int id = aux[hp_cand + k];
                    const float v = score(id);
                    if (v < thr)
                        continue;
                    const u64 mix = (ctr * 0xbf58476d1ce4e5b9ULL) ^ ((u64)(u32)id * 0x9e3779b97f4a7c15ULL);
                    const double u = ((double)philox_u(seed, mix) * 16777216.0 + 0.5) * (1.0 / 16777216.0);
                    const float g = (v - mx) * inv_t - (float)log(-log(u));
                    if (g > gv || (g == gv && id < gi))
                        gv = g, gi = id;
                }
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float v = __shfl_xor_sync(0xffffffffu, gv, o);
                    const int id = __shfl_xor_sync(0xffffffffu, gi, o);
                    if (v > gv || (v == gv && id < gi))
                        gv = v, gi = id;
                }
                if (lane == 0)
                    sv[w] = gv, si[w] = gi;
                __syncthreads();
                if (w == 0)
                {
                    gv = lane < 8 ? sv[lane] : neg_inf;
                    gi = lane < 8 ? si[lane] : 0x7fffffff;
                    for (int o = 4; o > 0; o >>= 1)
                    {
                        const float v = __shfl_xor_sync(0xffffffffu, gv, o);
                        const int id = __shfl_xor_sync(0xffffffffu, gi, o);
                        if (v > gv || (v == gv && id < gi))
                            gv = v, gi = id;
                    }
                    if (lane == 0)
                        *out = gi == 0x7fffffff ? best_id : gi;
                }
                return;
            }
            float prev_v = INFINITY;
            int prev_i = -1;
            for (int r = 0; r < k_lim; ++r)
            {
                float bv = neg_inf;
                int bi = 0x7fffffff;
                for (int k = tid; k < count; k += 256)
                {
                    const int id = aux[hp_cand + k];
                    const float v = score(id);
                    if (v > prev_v || (v == prev_v && id <= prev_i))
                        continue;
                    if (v > bv || (v == bv && id < bi))
                        bv = v, bi = id;
                }
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float v = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int id = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (v > bv || (v == bv && id < bi))
                        bv = v, bi = id;
                }
                if (lane == 0)
                    sv[w] = bv, si[w] = bi;
                __syncthreads();
                if (w == 0)
                {
                    bv = lane < 8 ? sv[lane] : neg_inf;
                    bi = lane < 8 ? si[lane] : 0x7fffffff;
                    for (int o = 4; o > 0; o >>= 1)
                    {
                        const float v = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int id = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (v > bv || (v == bv && id < bi))
                            bv = v, bi = id;
                    }
                    if (lane == 0)
                        top_v[r] = bv, top_i[r] = bi;
                }
                __syncthreads();
                prev_v = top_v[r];
                prev_i = top_i[r];
                if (prev_i == 0x7fffffff)
                    break;
            }
            if (tid != 0)
                return;
            int n = 0;
            while (n < k_lim && top_i[n] != 0x7fffffff)
                ++n;
            if (n == 0)
            {
                *out = 0;
                return;
            }
            if (temp <= 0.0f || n == 1)
            {
                *out = top_i[0];
                return;
            }

            if (top_p > 0.0f && top_p < 1.0f)
            {
                const float mx = top_v[0];
                float sum = 0.0f;
                for (int i = 0; i < n; ++i)
                    sum += expf(top_v[i] - mx);
                float cum = 0.0f;
                int keep = 1;
                for (int i = 0; i < n; ++i)
                {
                    cum += expf(top_v[i] - mx) / sum;
                    keep = i + 1;
                    if (cum >= top_p)
                        break;
                }
                n = keep;
            }

            if (min_p > 0.0f)
            {
                const float thr = top_v[0] + logf(min_p);
                int keep = 1;
                for (int i = 1; i < n; ++i)
                    if (top_v[i] >= thr)
                        keep = i + 1;
                    else
                        break;
                n = keep;
            }

            const float inv_t = 1.0f / temp, mx = top_v[0] * inv_t;
            float sum = 0.0f;
            for (int i = 0; i < n; ++i)
            {
                top_v[i] = expf(top_v[i] * inv_t - mx);
                sum += top_v[i];
            }
            const float u = philox_u(seed, ctr) * sum;
            float cum = 0.0f;
            int pick = n - 1;
            for (int i = 0; i < n; ++i)
            {
                cum += top_v[i];
                if (cum >= u)
                {
                    pick = i;
                    break;
                }
            }
            *out = top_i[pick];
        }
    }

    fn ink_head2_sample(const int *aux, const float *logits, const i32 *history,
                        int history_len, float temperature, int top_k, float top_p,
                        float min_p, float penalty_repeat, float penalty_freq,
                        float penalty_present, int penalty_last_n, u64 seed,
                        u64 counter, i32 *out, void *stream) -> void
    {
        const int hlen =
            history && history_len > 0 && penalty_last_n > 0
                ? std::min(history_len, penalty_last_n)
                : 0;
        const i32 *hrow = hlen > 0 ? (history + (history_len - hlen)) : nullptr;
        head_sample_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(aux, logits, hrow, hlen, temperature, top_k, top_p, min_p, penalty_repeat, penalty_freq, penalty_present, seed, counter, out);
        check("ink_head2_sample");
    }

    fn ink_requant(int to_type, const float *x, void *out, int n_in, int n_out,
                   void *stream) -> void
    {
        const bool k = to_type == 12 || to_type == 13 || to_type == 14;
        if (!(k || to_type == 20 || to_type == 6) || n_in % (k ? 256 : 32) != 0)
            throw std::runtime_error("ink_requant: IQ4_NL, Q5_0 (rows of 32s), "
                                     "Q6_K, Q5_K or Q4_K (rows of 256s)");
        const i64 blocks = (i64)n_out * (n_in / (k ? 256 : 32));
        const unsigned grid = (unsigned)((blocks + 127) / 128);
        if (to_type == 14)
            requant_q6_k_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(x, (u8 *)out, blocks);
        else if (k)
            requant_qk_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(to_type == 13 ? 31 : 15, x, (u8 *)out, blocks);
        else
            requant_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(to_type, x, (u8 *)out, blocks);
        check("ink_requant");
    }

}
