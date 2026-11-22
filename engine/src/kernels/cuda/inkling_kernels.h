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
            float s0 = before(3), s1 = before(2), s2 = before(1);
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
            const float scale = 1.0f / sqrtf((taps ? 2.0f : 1.0f) * 4.0f + 1.0f);
            const float xt = in(0), s2 = in(1), s1 = in(2), s0 = in(3);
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
            return lanes_sum(s);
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
                return;
            }
            const float ks = lanes_max(ka) * kf / 127.0f,
                        vs = lanes_max(va) * vf / 127.0f;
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

        cx int dec_min_groups = 1;

        cx int d2_warps = 8;

        cx int d2_chunks = 256;
        cx int d2_blocks = d2_chunks / d2_warps;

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

        cx int q4v_blocks = 16;

        __global__ fn attn_merge_kernel(ink_attn a, const i32 *__restrict__ pos,
                                        int chunk, int n_chunks) -> void
        {
            __shared__ float s_w[attn_chunks], part[33];
            merge_row(a, pos, chunk, n_chunks, blockIdx.x, s_w, part);
        }

        cx int pf_wph = 2;
        cx int pf_tokens = 16 * pf_wph;
        cx int pf_keys = 32;
        cx int pf_hd = 128;
        cx int pf_rel = 16;

        cx int pf_kp = pf_hd + 16;

        cx int pf_vp = pf_hd + 8;
        cx int pf_band = pf_tokens + pf_keys;

        template <int group_t>
        struct pf_shared
        {
            static cx int rows = group_t * pf_tokens;
            union
            {
                i8 q8[group_t * pf_wph][16][pf_kp];
                struct
                {
                    i8 k[pf_keys][pf_kp];
                    __half v[pf_keys][pf_vp];
                } kv;
            };
            float ks[pf_keys], vs[pf_keys];
            float relb[pf_band][pf_rel];
            float r[rows][pf_rel];
            float qd[rows], sink[rows];
        };

        __device__ __forceinline__ fn mma_s8_16832(int (&c)[4], const int (&a)[4],
                                                   int b0, int b1) -> void
        {
#if __CUDA_ARCH__ >= 800
#endif
        }
        __device__ __forceinline__ fn mma_f16_16816(float (&c)[4], const u32 (&a)[4],
                                                    u32 b0, u32 b1) -> void
        {
#if __CUDA_ARCH__ >= 800
#endif
        }
        __device__ __forceinline__ fn ldsm_x4_trans(u32 (&d)[4], const void *p) -> void
        {
#if __CUDA_ARCH__ >= 800
            const unsigned s = (unsigned)__cvta_generic_to_shared(p);
#endif
        }
        __device__ __forceinline__ fn pack_half2(float lo, float hi) -> u32
        {
            const __half2 h = __floats2half2_rn(lo, hi);
            return *(const u32 *)&h;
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
        __constant__ int c_route_renorm = 0;
        __device__ fn route_token(const float *logits, const float *__restrict__ bias,
                                  i32 *__restrict__ ids, float *__restrict__ weights,
                                  int n_expert, int n_used, float w_scale, int t,
                                  float *part, float *score) -> void
        {
            const int e = threadIdx.x;
            const bool live = e < n_expert;

            const float sig = live ? sigmoidf(__ldcg(logits + e)) : 0.0f;
            if (live)
                score[e] = sig + (bias ? bias[e] : 0.0f);
            __syncthreads();
            int rank = 0;
            for (int o = 0; live && o < n_expert; ++o)
                rank += score[o] > score[e] || (score[o] == score[e] && o < e);
            ids[(size_t)t * n_used + rank] = e;
        }

        __global__ fn route_kernel(const float *__restrict__ logits,
                                   const float *__restrict__ bias,
                                   i32 *__restrict__ ids, float *__restrict__ weights,
                                   int n_expert, int n_used, float w_scale) -> void
        {
            __shared__ float part[33];
            __shared__ float score[block_threads];
            route_token(logits + (size_t)blockIdx.x * n_expert, bias, ids, weights,
                        n_expert, n_used, w_scale, blockIdx.x, part, score);
        }

        __global__ fn router_kernel(const float *__restrict__ w,
                                    const float *__restrict__ x, float *logits,
                                    const float *__restrict__ bias,
                                    i32 *__restrict__ ids, float *__restrict__ weights,
                                    int n_in, int n_expert, int n_used, float w_scale,
                                    unsigned *done) -> void
        {
            __shared__ float part[33], score[row_block];
            const float4 *wr = (const float4 *)(w + (size_t)blockIdx.x * n_in);
            const float4 *xr = (const float4 *)x;
            float a = 0;
#pragma unroll 5
            for (int k = threadIdx.x; k < n_in / 4; k += row_block)
                a += dot4(wr[k], xr[k]);
            a = block_fold(a, part, false);
            __syncthreads();
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score);
            if (threadIdx.x == 0)
                *done = 0;
        }

        __global__ fn router_norm_kernel(
            const float *__restrict__ w, const float *__restrict__ x,
            const float *__restrict__ gamma, float eps, q81 *__restrict__ xq,
            float *logits, const float *__restrict__ bias, i32 *__restrict__ ids,
            float *__restrict__ weights, int n_in, int n_expert, int n_used,
            float w_scale, unsigned *done) -> void
        {
            __shared__ float part[33], score[row_block];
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
            __syncthreads();
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score);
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
                                 int n_used, float w_scale, unsigned *done) -> void
        {
            extern __shared__ float4 s_x[];
            __shared__ float part[33], score[row_block], wsum[4];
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
            __syncthreads();
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score);
            if (tid == 0)
                *done = 0;
        }

        __global__ fn __launch_bounds__(row_block)
            router8_q8_kernel(const i8 *__restrict__ w8, const q81 *__restrict__ xq,
                              float *logits, const float *__restrict__ bias,
                              i32 *__restrict__ ids, float *__restrict__ weights,
                              int n_in, int n_expert, int n_used, float w_scale,
                              unsigned *done) -> void
        {
            __shared__ int4 sx[256];
            __shared__ float sd[128], part[33], score[row_block];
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
            __syncthreads();
            route_token(logits, bias, ids, weights, n_expert, n_used, w_scale, 0, part,
                        score);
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
            stamp(5);
        }

        template <int nq>
        fn front_launch(const ink_front_t &f, int n, cudaStream_t stream) -> void
        {
();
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

        const int g = lane / 4, t = lane % 4, xc = me % 8, dc = me % 4;
        const float *cur = c.cur[m];
        const float *msg = c.message[m];
        const __half *down_rows = (const __half *)c.down[m];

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
();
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
        const __half *group_n = (const __half *)c.gain[m] + (size_t)i0 * cm_rank;
        const __half *forget_rows =
            (const __half *)c.forget[m] + (size_t)i0 * cm_rank;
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
                control_apply8q_dp4a_kernel << <
                    blocks((size_t)c.n * n * apply_lanes),
                block_threads, 0,
                (cudaStream_t)stream>>>(c, h, n);
            else
                control_apply8q_kernel << <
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
        kv_store_kernel<<<n_tokens * n_head_kv, attn_block, 0,
        (cudaStream_t)stream>>>(a, pos, n_head_kv, head_dim,
                                  ring_rows, clip, eps, n_tokens);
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

    fn ink_attn_scratch_floats(int n_tokens, int n_head, int head_dim) -> size_t
    {
        return (size_t)n_tokens * n_head * attn_chunks * (head_dim + 2);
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
        const size_t smem = (size_t)(group + 1) * chunk * sizeof(float);

        static size_t smem_set = 40 * 1024;
        attn_chunk_kernel<<<n_tokens * a.n_head_kv * n_chunks, attn_block, smem,
        (cudaStream_t)stream>>>(a, pos, chunk, n_chunks);
        attn_merge_kernel<<<n_tokens * a.n_head, attn_block, 0,
        (cudaStream_t)stream>>>(a, pos, chunk, n_chunks);
        check("ink_attention");
    }

    fn ink_attention_prefill(const ink_attn &a, const i32 *pos, int n_tokens,
                             void *stream) -> bool
    {
();
        const int group = a.n_head_kv > 0 ? a.n_head / a.n_head_kv : 0;
        if (min_tokens <= 0 || n_tokens < min_tokens || a.head_dim != pf_hd || group < 1 || group > attn_group || a.n_head % a.n_head_kv != 0 || a.n_rel > pf_rel || a.store || a.out_q)
            return false;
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
                 void *stream) -> void
    {
        if (n_expert > block_threads || n_used > n_expert)
            throw std::runtime_error("ink_route: at most 256 experts");
        route_kernel<<<n_tokens, (n_expert + 31) / 32 * 32, 0,
        (cudaStream_t)stream>>>(logits, bias, ids, weights,
                                  n_expert, n_used, w_scale);
        check("ink_route");
    }

    fn ink_router(const float *w, const float *x, float *logits, const float *bias,
                  i32 *ids, float *weights, int n_in, int n_expert, int n_used,
                  float w_scale, unsigned *done, void *stream) -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 4 != 0)
            throw std::runtime_error(
                "ink_router: at most 128 experts, rows of a multiple of 4");
        router_kernel<<<n_expert, row_block, 0, (cudaStream_t)stream>>>(w, x, logits, bias, ids, weights, n_in, n_expert, n_used, w_scale, done);
        check("ink_router");
    }

    fn ink_router_norm(const float *w, const float *x, const float *gamma,
                       float eps, void *xq, float *logits, const float *bias,
                       i32 *ids, float *weights, int n_in, int n_expert, int n_used,
                       float w_scale, unsigned *done, void *stream) -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 32 != 0 || n_expert < n_in / 32 || !gamma)
            throw std::runtime_error("ink_router_norm: at most 128 experts, at "
                                     "least a row's q8_1 blocks of them");
        router_norm_kernel<<<n_expert, row_block, 0, (cudaStream_t)stream>>>(w, x, gamma, eps, (q81 *)xq, logits, bias, ids, weights, n_in, n_expert, n_used, w_scale, done);
        check("ink_router_norm");
    }

    fn ink_router_norm16(const void *w16, const float *x, const float *gamma,
                         float eps, void *xq, float *logits, const float *bias,
                         i32 *ids, float *weights, int n_in, int n_expert,
                         int n_used, float w_scale, unsigned *done, void *stream)
        -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 32 != 0 || n_expert < n_in / 32 || !gamma)
            throw std::runtime_error("ink_router_norm16: at most 128 experts, at "
                                     "least a row's q8_1 blocks of them");
        check("ink_router_norm16");
    }

    fn ink_router8_q8(const void *w8, const void *xq, float *logits,
                      const float *bias, i32 *ids, float *weights, int n_in,
                      int n_expert, int n_used, float w_scale, unsigned *done,
                      void *stream) -> void
    {
        if (n_expert > row_block || n_used > n_expert || n_in % 32 != 0 || n_in > 4096)
            throw std::runtime_error("ink_router8_q8: at most 128 experts, "
                                     "n_in <= 4096 in 32s");
        router8_q8_kernel<<<(n_expert + 3) / 4, row_block, 0,
        (cudaStream_t)stream>>>((const i8 *)w8, (const q81 *)xq, logits, bias, ids, weights, n_in,
                                  n_expert, n_used, w_scale, done);
        check("ink_router8_q8");
    }

    fn ink_set_route_min(float share, bool renorm) -> void
    {
        const int r = renorm;
        cudaMemcpyToSymbol(c_route_min, &share, sizeof(float));
        cudaMemcpyToSymbol(c_route_renorm, &r, sizeof(int));
        check("ink_set_route_min");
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

        __global__ fn draft_swiglu_kernel(const float *__restrict__ g,
                                          const float *__restrict__ u,
                                          float *__restrict__ out, size_t n) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                out[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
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
            if (t == 0)
                pick = 0;
            __syncthreads();
            int cum = inc - own;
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

        __global__ fn __launch_bounds__(hp_warps * 32)
            head_exact_q8_packed_kernel(const i8 *__restrict__ qs,
                                        const __half *__restrict__ dpl,
                                        const float *__restrict__ h,
                                        const int *__restrict__ aux,
                                        float *__restrict__ logits, int n_in,
                                        float cap) -> void
        {
            const int k = blockIdx.x * hp_warps + threadIdx.x / 32,
                      lane = threadIdx.x % 32;
            if (k >= min(aux[hp_count], ink_head_cap))
                return;
            const int row = aux[hp_cand + k], nb = n_in / 32;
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
        return (head_type == 8 || head_type == 12 || head_type == 13) && (n_in == 2304 || n_in == 3072);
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
        if (lane == 0)
            sv[w] = bv, si[w] = bi;
        __syncthreads();
        if (w > 0)
            return;
        bv = lane < (int)blockDim.x / 32 ? sv[lane] : neg_inf;
        bi = lane < (int)blockDim.x / 32 ? si[lane] : 0x7fffffff;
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
            float prev_v = INFINITY;
            int prev_i = -1;
            for (int r = 0; r < k_lim; ++r)
            {
                float bv = neg_inf;
                int bi = 0x7fffffff;
                for (int k = tid; k < count; k += 256)
                {
                    const int id = aux[hp_cand + k];
                    float v = logits[id];
                    if (has_pen)
                    {
                        int c = 0;
                        for (int h = 0; h < hlen; ++h)
                            c += (hist[h] == id);
                        if (c > 0)
                        {
                            v = v <= 0.0f ? (v * pen_rep) : (v / pen_rep);
                            v -= (float)c * pen_freq + pen_pres;
                        }
                    }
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
        check("ink_requant");
    }

}
