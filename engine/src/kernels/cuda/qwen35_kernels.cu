#include "litor/kernels/qwen35.h"
#include "litor/kernels/iq_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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

cx int hd_dim = DENSE_HEAD_DIM;
cx int attn_chunk = DENSE_ATTN_CHUNK;
cx int attn_part = hd_dim + 2;
cx int attn_warps = hd_dim / 32;
cx int gemv_warps = 4;
cx int ty_q4_0 = 2;
cx int ty_q2_0 = 42;
cx int ty_pq2_0 = 142;
cx int ty_ptq1_0 = 143;
cx int t128_u32 = 132;
cx int t128_bytes = t128_u32 * 4;

fn check_cu(const char* what) -> void
{
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": "
                                 + cudaGetErrorString(e));
}

fn check_blas(cublasStatus_t s, const char* what) -> void
{
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS "
                                 + std::to_string(s));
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
    const float r = wsum(lane < (int) (blockDim.x >> 5) ? part[lane] : 0.0f);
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
    const float r = wmax(lane < (int) (blockDim.x >> 5) ? part[lane] : 0.0f);
    __syncthreads();
    return r;
}

__device__ __forceinline__ fn dot_nib(uint4 q, int4 a0, int4 a1) -> int
{
    int d = __dp4a((int) (q.x & 0x0f0f0f0fu), a0.x, 0);
    d = __dp4a((int) (q.y & 0x0f0f0f0fu), a0.y, d);
    d = __dp4a((int) (q.z & 0x0f0f0f0fu), a0.z, d);
    d = __dp4a((int) (q.w & 0x0f0f0f0fu), a0.w, d);
    d = __dp4a((int) ((q.x >> 4) & 0x0f0f0f0fu), a1.x, d);
    d = __dp4a((int) ((q.y >> 4) & 0x0f0f0f0fu), a1.y, d);
    d = __dp4a((int) ((q.z >> 4) & 0x0f0f0f0fu), a1.z, d);
    return __dp4a((int) ((q.w >> 4) & 0x0f0f0f0fu), a1.w, d);
}

__device__ __forceinline__ fn split_store(float* y0, int n0, float* y1, int n1,
                                          float* y2, int n_out, int t, int r,
                                          float v) -> void
{
    if (!y1 || r < n0)
        y0[(size_t) t * n0 + r] = v;
    else if (!y2 || r < n0 + n1)
    {
        const int ld = y2 ? n1 : (n_out - n0);
        y1[(size_t) t * ld + (r - n0)] = v;
    }
    else
        y2[(size_t) t * (n_out - n0 - n1) + (r - n0 - n1)] = v;
}

template <bool out_f16>
__device__ __forceinline__ fn split_store_t(void* y0, int n0, void* y1, int n1,
                                            void* y2, int n_out, int t, int r,
                                            float v) -> void
{
    if constexpr (out_f16)
    {
        const __half h = __float2half_rn(v);
        if (!y1 || r < n0)
            static_cast<__half*>(y0)[(size_t) t * n0 + r] = h;
        else if (!y2 || r < n0 + n1)
        {
            const int ld = y2 ? n1 : (n_out - n0);
            static_cast<__half*>(y1)[(size_t) t * ld + (r - n0)] = h;
        }
        else
            static_cast<__half*>(y2)[(size_t) t * (n_out - n0 - n1)
                                     + (r - n0 - n1)] = h;
    }
    else
        split_store(static_cast<float*>(y0), n0, static_cast<float*>(y1), n1,
                    static_cast<float*>(y2), n_out, t, r, v);
}

template <bool sub_bar>
__device__ __forceinline__ fn fwht_1024_impl(float (&v)[4], float* sm, int stid,
                                             int sub) -> void
{
    const int w = stid >> 5, lane = stid & 31;
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = a + b;
        v[1] = a - b;
        v[2] = c + d;
        v[3] = c - d;
    }
    {
        const float a = v[0], b = v[2], c = v[1], d = v[3];
        v[0] = a + b;
        v[2] = a - b;
        v[1] = c + d;
        v[3] = c - d;
    }
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1)
    {
        const float sgn = (lane & off) ? -1.0f : 1.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            v[k] = __shfl_xor_sync(0xffffffffu, v[k], off) + sgn * v[k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
        sm[w * 129 + 4 * lane + k] = v[k];
    if constexpr (sub_bar)
    {
        if (sub == 0)
            asm volatile("bar.sync 1, 256;" ::: "memory");
        else
            asm volatile("bar.sync 2, 256;" ::: "memory");
    }
    else
        __syncthreads();
    const int w2 = stid & 7, g = stid >> 3;
    float u[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        u[k] = sm[w2 * 129 + g + 32 * k];
#pragma unroll
    for (int off = 1; off <= 4; off <<= 1)
    {
        const float sgn = (w2 & off) ? -1.0f : 1.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            u[k] = __shfl_xor_sync(0xffffffffu, u[k], off) + sgn * u[k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
        sm[w2 * 129 + g + 32 * k] = u[k] * 0.03125f;
    if constexpr (sub_bar)
    {
        if (sub == 0)
            asm volatile("bar.sync 1, 256;" ::: "memory");
        else
            asm volatile("bar.sync 2, 256;" ::: "memory");
    }
    else
        __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k)
        v[k] = sm[w * 129 + 4 * lane + k];
}

__device__ __forceinline__ fn fwht_1024(float (&v)[4], float* sm) -> void
{
    fwht_1024_impl<false>(v, sm, threadIdx.x, 0);
}

__device__ __forceinline__ fn t128_unpack_b2(u32 (&a)[4], u32 p, u32 lut0,
                                             u32 lut1) -> void
{
    const u32 p0 = p & 0x33333333u;
    const u32 p1 = (p >> 2) & 0x33333333u;
    a[0] = __byte_perm(lut0, 0, p0);
    a[1] = __byte_perm(lut1, 0, p1);
    a[2] = __byte_perm(lut0, 0, p0 >> 16);
    a[3] = __byte_perm(lut1, 0, p1 >> 16);
}

__device__ __forceinline__ fn cp_async16(void* smem, const void* gmem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                     (u32) __cvta_generic_to_shared(smem)),
                 "l"(gmem));
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ fn cp_commit() -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int n_keep>
__device__ __forceinline__ fn cp_wait() -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(n_keep));
#endif
}

__device__ __forceinline__ fn ldmatrix_x4(u32 (&r)[4], const void* smem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((u32) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
    (void) smem;
#endif
}

__device__ __forceinline__ fn ldmatrix_x4_tr(u32 (&r)[4],
                                             const void* smem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"((u32) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
    (void) smem;
#endif
}

__device__ __forceinline__ fn imma_m16n8k32_s8s8(i32 (&c)[4], const u32* a,
                                                 u32 b0, u32 b1) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ fn mma_m16n8k16_f16_f32(float (&c)[4],
                                                   const u32 (&a)[4], u32 b0,
                                                   u32 b1) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ fn mma_m16n8k16_f16_f16(u32 (&c)[2],
                                                   const u32 (&a)[4], u32 b0,
                                                   u32 b1) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

template <int block_sz>
__global__ fn k_rms_norm(const float* x, const float* __restrict__ g,
                         float* out, int n_cols, float eps) -> void
{
    const int tid = threadIdx.x;
    const size_t off = (size_t) blockIdx.x * n_cols;
    x += off;
    out += off;
    float p = 0.0f;
    const int n4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* g4 = reinterpret_cast<const float4*>(g);
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int c = tid; c < n4; c += block_sz)
    {
        const float4 xv = x4[c];
        p += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    const float sc = rsqrtf(bsum(p) / (float) n_cols + eps);
    for (int c = tid; c < n4; c += block_sz)
    {
        const float4 xv = x4[c], gv = g4[c];
        o4[c] = make_float4(sc * xv.x * gv.x, sc * xv.y * gv.y,
                            sc * xv.z * gv.z, sc * xv.w * gv.w);
    }
}

template <int block_sz, bool a_f16>
__global__ fn k_add_rms_norm(float* x, const void* __restrict__ av_ptr,
                             const float* __restrict__ g, float* out,
                             int n_cols, float eps) -> void
{
    const int tid = threadIdx.x;
    const size_t off = (size_t) blockIdx.x * n_cols;
    const int n4 = n_cols >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + off);
    const float4* g4 = reinterpret_cast<const float4*>(g);
    float4* o4 = reinterpret_cast<float4*>(out + off);
    float p = 0.0f;
    for (int c = tid; c < n4; c += block_sz)
    {
        float4 xv = x4[c];
        if constexpr (a_f16)
        {
            const uint2 raw =
                reinterpret_cast<const uint2*>(
                    static_cast<const __half*>(av_ptr) + off)[c];
            const float2 f0 =
                __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 =
                __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            xv.x += f0.x;
            xv.y += f0.y;
            xv.z += f1.x;
            xv.w += f1.y;
        }
        else
        {
            const float4 av =
                reinterpret_cast<const float4*>(
                    static_cast<const float*>(av_ptr) + off)[c];
            xv.x += av.x;
            xv.y += av.y;
            xv.z += av.z;
            xv.w += av.w;
        }
        x4[c] = xv;
        p += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    const float sc = rsqrtf(bsum(p) / (float) n_cols + eps);
    for (int c = tid; c < n4; c += block_sz)
    {
        const float4 xv = x4[c], gv = g4[c];
        o4[c] = make_float4(sc * xv.x * gv.x, sc * xv.y * gv.y,
                            sc * xv.z * gv.z, sc * xv.w * gv.w);
    }
}

template <bool has_add, bool write_xn, bool io_f16, int n_blk>
__global__ fn __launch_bounds__(256, 4)
k_add_rms_norm_hadamard_quant(float* __restrict__ x,
                              const void* __restrict__ a,
                              const float* __restrict__ g,
                              const float* __restrict__ signs,
                              void* __restrict__ xn, qwen35_prefill_act act,
                              float eps) -> void
{
    __shared__ float sm[8 * 129];
    const int tok = blockIdx.x, tid = threadIdx.x;
    cx int n_embd = n_blk * 1024;
    float* xr = x + (size_t) tok * n_embd;
    float4 xv[n_blk];
    float ss = 0.0f;
#pragma unroll
    for (int b = 0; b < n_blk; ++b)
    {
        const int base = b * 1024 + 4 * tid;
        float4 v = *reinterpret_cast<const float4*>(xr + base);
        if constexpr (has_add)
        {
            if constexpr (io_f16)
            {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                    static_cast<const __half*>(a) + (size_t) tok * n_embd
                    + base));
                const float2 f0 =
                    __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 f1 =
                    __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                v.x += f0.x;
                v.y += f0.y;
                v.z += f1.x;
                v.w += f1.y;
            }
            else
            {
                const float4 av = __ldg(reinterpret_cast<const float4*>(
                    static_cast<const float*>(a) + (size_t) tok * n_embd
                    + base));
                v.x += av.x;
                v.y += av.y;
                v.z += av.z;
                v.w += av.w;
            }
            *reinterpret_cast<float4*>(xr + base) = v;
        }
        xv[b] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float sc = rsqrtf(bsum(ss) * (1.0f / (float) n_embd) + eps);
    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < n_blk; ++b)
    {
        const int base = b * 1024 + 4 * tid;
        const float4 gv = __ldg(reinterpret_cast<const float4*>(g + base));
        float v[4] = {
            sc * xv[b].x * gv.x,
            sc * xv[b].y * gv.y,
            sc * xv[b].z * gv.z,
            sc * xv[b].w * gv.w,
        };
        if constexpr (write_xn)
        {
            if constexpr (io_f16)
            {
                const __half2 h0 = __floats2half2_rn(v[0], v[1]);
                const __half2 h1 = __floats2half2_rn(v[2], v[3]);
                *reinterpret_cast<uint2*>(static_cast<__half*>(xn)
                                          + (size_t) tok * n_embd + base) =
                    make_uint2(*reinterpret_cast<const u32*>(&h0),
                               *reinterpret_cast<const u32*>(&h1));
            }
            else
                *reinterpret_cast<float4*>(static_cast<float*>(xn)
                                           + (size_t) tok * n_embd + base) =
                    make_float4(v[0], v[1], v[2], v[3]);
        }
        if (signs)
        {
            const float4 sg =
                __ldg(reinterpret_cast<const float4*>(signs + base));
            v[0] *= sg.x;
            v[1] *= sg.y;
            v[2] *= sg.z;
            v[3] *= sg.w;
        }
        fwht_1024(v, sm);
        xv[b] = make_float4(v[0], v[1], v[2], v[3]);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                 fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    const float tamax = bmax(amax);
    if (tid == 0)
        act.d[tok] = tamax * (1.0f / 127.0f);
    const float id = tamax > 0.0f ? 127.0f / tamax : 0.0f;
#pragma unroll
    for (int b = 0; b < n_blk; ++b)
    {
        const int base = b * 1024 + 4 * tid;
        *reinterpret_cast<char4*>(act.q + (size_t) tok * n_embd + base) =
            make_char4((i8) __float2int_rn(xv[b].x * id),
                       (i8) __float2int_rn(xv[b].y * id),
                       (i8) __float2int_rn(xv[b].z * id),
                       (i8) __float2int_rn(xv[b].w * id));
    }
}

__device__ __forceinline__ fn rope_sincos_exact(int pos, int pair,
                                                float log2_theta_scale,
                                                float& s, float& c) -> void
{
    cx double two_pi = 6.283185307179586476925286766559;
    const double th =
        (double) pos * exp2((double) pair * (double) log2_theta_scale);
    const float r = (float) fmod(th, two_pi);
    sincosf(r, &s, &c);
}

__global__ fn k_rope(float* x, int rows, int head_dim, int n_rot,
                     float log2_theta_scale, const i32* pos) -> void
{
    const int row = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_rot = n_rot >> 1;
    if (row >= rows || pair >= half_rot)
        return;
    const size_t base = (size_t) row * head_dim;
    float s, c;
    rope_sincos_exact(pos[row], pair, log2_theta_scale, s, c);
    const float a = x[base + pair], b = x[base + pair + half_rot];
    x[base + pair] = a * c - b * s;
    x[base + pair + half_rot] = a * s + b * c;
}

template <int kv_mode, bool in_f16>
__global__ fn __launch_bounds__(hd_dim)
k_attn_prep_append(const void* __restrict__ q_full,
                   const void* __restrict__ k_in,
                   const void* __restrict__ v_in,
                   const float* __restrict__ q_norm,
                   const float* __restrict__ k_norm, float* __restrict__ q_out,
                   u8* __restrict__ kc, u8* __restrict__ vc,
                   const i32* __restrict__ pos, int n_head, int n_head_kv,
                   int n_rot, float eps, float log2_theta_scale,
                   size_t kv_row, int kv_ring_mask = 0) -> void
{
    const int h = (q_out ? 0 : n_head) + blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int p = pos[t];
    const int kv_dim = n_head_kv * hd_dim;
    const int half_rot = n_rot >> 1;
    __shared__ float sm[hd_dim];
    __shared__ float red[8];

    auto do_norm_rope = [&](float xv, const float* gn) -> float
    {
        float ss = wsum(xv * xv);
        if ((i & 31) == 0)
            red[i >> 5] = ss;
        __syncthreads();
        ss = wsum((i & 31) < 8 ? red[i & 31] : 0.0f);
        const float sc = rsqrtf(ss / (float) hd_dim + eps);
        sm[i] = sc * xv * gn[i];
        __syncthreads();
        if (i < half_rot)
        {
            float s, c;
            rope_sincos_exact(p, i, log2_theta_scale, s, c);
            const float a = sm[i], b = sm[i + half_rot];
            sm[i] = a * c - b * s;
            sm[i + half_rot] = a * s + b * c;
        }
        __syncthreads();
        return sm[i];
    };

    if (h < n_head)
    {
        if (!q_out)
            return;
        const size_t off = ((size_t) t * n_head + h) * (2 * hd_dim) + i;
        const float xv =
            in_f16 ? __half2float(static_cast<const __half*>(q_full)[off])
                   : static_cast<const float*>(q_full)[off];
        q_out[((size_t) t * n_head + h) * hd_dim + i] =
            do_norm_rope(xv, q_norm);
        return;
    }
    const bool is_k = h < n_head + n_head_kv;
    const int kh = h - n_head - (is_k ? 0 : n_head_kv);
    const int ch = kh * hd_dim + i;
    float x;
    if (is_k)
    {
        const size_t off = ((size_t) t * n_head_kv + kh) * hd_dim + i;
        const float xv =
            in_f16 ? __half2float(static_cast<const __half*>(k_in)[off])
                   : static_cast<const float*>(k_in)[off];
        x = do_norm_rope(xv, k_norm);
    }
    else
    {
        const size_t off = (size_t) t * kv_dim + ch;
        x = in_f16 ? __half2float(static_cast<const __half*>(v_in)[off])
                   : static_cast<const float*>(v_in)[off];
    }
    const int slot = kv_ring_mask > 0 ? (p & kv_ring_mask) : p;
    u8* dst = (is_k ? kc : vc) + (size_t) slot * kv_row;
    if constexpr (kv_mode == 0)
    {
        reinterpret_cast<__half*>(dst)[ch] = __float2half_rn(x);
        return;
    }
    if constexpr (kv_mode == 2)
    {
        const float amax = wmax(fabsf(x));
        const float d = amax * (1.0f / 7.0f);
        const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
        const u32 q = (u32) min(15, max(1, __float2int_rn(x * id) + 8));
        const u32 q1 = __shfl_xor_sync(0xffffffffu, q, 1);
        if ((i & 1) == 0)
            dst[ch >> 1] = (u8) (q | (q1 << 4));
        if ((ch & 31) == 0)
            reinterpret_cast<__half*>(dst + (kv_dim >> 1))[ch >> 5] =
                __float2half_rn(d);
        return;
    }
    const float d = wmax(fabsf(x)) * (1.0f / 127.0f);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    reinterpret_cast<i8*>(dst)[ch] = (i8) __float2int_rn(x * id);
    if ((ch & 31) == 0)
        reinterpret_cast<__half*>(dst + kv_dim)[ch >> 5] = __float2half_rn(d);
}

__global__ fn k_attn_gate(const float* attn, const float* __restrict__ q_full,
                          float* out, int n_head_rows, int head_dim) -> void
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n_head_rows * head_dim)
        return;
    const size_t h = i / head_dim, ch = i % head_dim;
    const float g = q_full[h * 2 * head_dim + head_dim + ch];
    out[i] = attn[i] / (1.0f + __expf(-g));
}

__global__ fn k_inv_hadamard(float* x, const float* __restrict__ signs,
                             int n_embd) -> void
{
    __shared__ float sm[8 * 129];
    const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int base = blk * 1024 + 4 * tid;
    float* row = x + (size_t) tok * n_embd + base;
    const float4 f = *reinterpret_cast<const float4*>(row);
    float v[4] = {f.x, f.y, f.z, f.w};
    fwht_1024(v, sm);
    if (signs)
    {
        const float4 sg = *reinterpret_cast<const float4*>(signs + base);
        v[0] *= sg.x;
        v[1] *= sg.y;
        v[2] *= sg.z;
        v[3] *= sg.w;
    }
    *reinterpret_cast<float4*>(row) = make_float4(v[0], v[1], v[2], v[3]);
}

__global__ fn __launch_bounds__(256)
k_q128_finish(const __half* __restrict__ tmp, const float* __restrict__ bmax_in,
              qwen35_prefill_act pa, int n_in) -> void
{
    const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int n_blk = n_in >> 10;
    const int lane = tid & 31;
    const float tamax =
        wmax(lane < n_blk ? __ldg(bmax_in + tok * 32 + lane) : 0.0f);
    if (blk == 0 && tid == 0)
        pa.d[tok] = tamax * (1.0f / 127.0f);
    const float id = tamax > 0.0f ? 127.0f / tamax : 0.0f;
    const size_t off = (size_t) tok * n_in + blk * 1024 + 4 * tid;
    const uint2 hr = *reinterpret_cast<const uint2*>(tmp + off);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr.y));
    *reinterpret_cast<char4*>(pa.q + off) = make_char4(
        (i8) __float2int_rn(f0.x * id), (i8) __float2int_rn(f0.y * id),
        (i8) __float2int_rn(f1.x * id), (i8) __float2int_rn(f1.y * id));
}

__global__ fn __launch_bounds__(256)
k_hadamard_pass1(const float* __restrict__ x, const float* __restrict__ signs,
                 int perm_hd, int perm_nk, int perm_rep,
                 __half* __restrict__ tmp, float* __restrict__ bmax_out,
                 int n_in) -> void
{
    __shared__ float sm[8 * 129];
    const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int base = blk * 1024 + 4 * tid;
    const float* row = x + (size_t) tok * n_in;
    float v[4];
    if (perm_rep > 1)
    {
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int dst = base + k;
            const int i = dst % perm_hd;
            const int hg = dst / perm_hd;
            const int kh = hg / perm_rep;
            const int rep = hg % perm_rep;
            const int ht = rep * perm_nk + kh;
            v[k] = row[ht * perm_hd + i];
        }
    }
    else
    {
        const float4 f = *reinterpret_cast<const float4*>(row + base);
        v[0] = f.x;
        v[1] = f.y;
        v[2] = f.z;
        v[3] = f.w;
    }
    if (signs)
    {
        const float4 sg = *reinterpret_cast<const float4*>(signs + base);
        v[0] *= sg.x;
        v[1] *= sg.y;
        v[2] *= sg.z;
        v[3] *= sg.w;
    }
    fwht_1024(v, sm);
    const float am = bmax(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                fmaxf(fabsf(v[2]), fabsf(v[3]))));
    if (tid == 0)
        bmax_out[tok * 32 + blk] = am;
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(tmp + (size_t) tok * n_in + base) =
        make_uint2(*reinterpret_cast<const u32*>(&h0),
                   *reinterpret_cast<const u32*>(&h1));
}

template <bool in_f16>
__global__ fn __launch_bounds__(256)
k_swiglu_pass1(const void* __restrict__ gate, const void* __restrict__ up,
               const float* __restrict__ signs, __half* __restrict__ tmp,
               float* __restrict__ bmax_out, int n_in) -> void
{
    __shared__ float sm[8 * 129];
    const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int base = blk * 1024 + 4 * tid;
    const size_t off = (size_t) tok * n_in + base;
    float4 gf, uf;
    if constexpr (in_f16)
    {
        const uint2 gr = *reinterpret_cast<const uint2*>(
            static_cast<const __half*>(gate) + off);
        const uint2 ur = *reinterpret_cast<const uint2*>(
            static_cast<const __half*>(up) + off);
        const float2 g0 =
            __half22float2(*reinterpret_cast<const __half2*>(&gr.x));
        const float2 g1 =
            __half22float2(*reinterpret_cast<const __half2*>(&gr.y));
        const float2 u0 =
            __half22float2(*reinterpret_cast<const __half2*>(&ur.x));
        const float2 u1 =
            __half22float2(*reinterpret_cast<const __half2*>(&ur.y));
        gf = make_float4(g0.x, g0.y, g1.x, g1.y);
        uf = make_float4(u0.x, u0.y, u1.x, u1.y);
    }
    else
    {
        gf = *reinterpret_cast<const float4*>(static_cast<const float*>(gate)
                                              + off);
        uf = *reinterpret_cast<const float4*>(static_cast<const float*>(up)
                                              + off);
    }
    float v[4] = {
        gf.x / (1.0f + __expf(-gf.x)) * uf.x,
        gf.y / (1.0f + __expf(-gf.y)) * uf.y,
        gf.z / (1.0f + __expf(-gf.z)) * uf.z,
        gf.w / (1.0f + __expf(-gf.w)) * uf.w,
    };
    if (signs)
    {
        const float4 sg = *reinterpret_cast<const float4*>(signs + base);
        v[0] *= sg.x;
        v[1] *= sg.y;
        v[2] *= sg.z;
        v[3] *= sg.w;
    }
    fwht_1024(v, sm);
    const float am = bmax(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                fmaxf(fabsf(v[2]), fabsf(v[3]))));
    if (tid == 0)
        bmax_out[tok * 32 + blk] = am;
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(tmp + off) =
        make_uint2(*reinterpret_cast<const u32*>(&h0),
                   *reinterpret_cast<const u32*>(&h1));
}

template <bool z_f16>
__global__ fn __launch_bounds__(256)
k_gdn_norm_pass1(const float* __restrict__ o, const void* __restrict__ z,
                 const float* __restrict__ gamma,
                 const float* __restrict__ signs, int nk, int nv, int grouped,
                 __half* __restrict__ tmp, float* __restrict__ bmax_out,
                 float eps) -> void
{
    __shared__ float sm[8 * 129];
    const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int rep = nv / nk;
    const int n_in = nv * 128;
    const int hg = blk * 8 + warp;
    const int ht = grouped ? ((hg % rep) * nk + (hg / rep)) : hg;
    const size_t h_off = ((size_t) tok * nv + ht) * 128 + 4 * lane;
    const float4 ov = *reinterpret_cast<const float4*>(o + h_off);
    float4 zv;
    if constexpr (z_f16)
    {
        const uint2 zr = *reinterpret_cast<const uint2*>(
            static_cast<const __half*>(z) + h_off);
        const float2 z0 =
            __half22float2(*reinterpret_cast<const __half2*>(&zr.x));
        const float2 z1 =
            __half22float2(*reinterpret_cast<const __half2*>(&zr.y));
        zv = make_float4(z0.x, z0.y, z1.x, z1.y);
    }
    else
        zv = *reinterpret_cast<const float4*>(static_cast<const float*>(z)
                                              + h_off);
    const float4 gv = *reinterpret_cast<const float4*>(gamma + 4 * lane);
    const float ss =
        wsum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
    const float sc = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float v[4] = {
        sc * ov.x * gv.x * (zv.x / (1.0f + __expf(-zv.x))),
        sc * ov.y * gv.y * (zv.y / (1.0f + __expf(-zv.y))),
        sc * ov.z * gv.z * (zv.z / (1.0f + __expf(-zv.z))),
        sc * ov.w * gv.w * (zv.w / (1.0f + __expf(-zv.w))),
    };
    const int base = blk * 1024 + 4 * tid;
    if (signs)
    {
        const float4 sg = *reinterpret_cast<const float4*>(signs + base);
        v[0] *= sg.x;
        v[1] *= sg.y;
        v[2] *= sg.z;
        v[3] *= sg.w;
    }
    fwht_1024(v, sm);
    const float am = bmax(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                fmaxf(fabsf(v[2]), fabsf(v[3]))));
    if (tid == 0)
        bmax_out[tok * 32 + blk] = am;
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(tmp + (size_t) tok * n_in + base) =
        make_uint2(*reinterpret_cast<const u32*>(&h0),
                   *reinterpret_cast<const u32*>(&h1));
}

template <bool q_f16>
__global__ fn __launch_bounds__(256)
k_attn_gate_pass1(const float* __restrict__ attn,
                  const void* __restrict__ q_full,
                  const float* __restrict__ signs, __half* __restrict__ tmp,
                  float* __restrict__ bmax_out, int n_head,
                  int head_dim) -> void
{
    __shared__ float sm[8 * 129];
    const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int n_in = n_head * head_dim;
    const int base = blk * 1024 + 4 * tid;
    const int h = base / head_dim, ch = base % head_dim;
    const float4 av =
        *reinterpret_cast<const float4*>(attn + (size_t) tok * n_in + base);
    const size_t goff =
        ((size_t) tok * n_head + h) * (2 * head_dim) + head_dim + ch;
    float4 gv;
    if constexpr (q_f16)
    {
        const uint2 gr = *reinterpret_cast<const uint2*>(
            static_cast<const __half*>(q_full) + goff);
        const float2 g0 =
            __half22float2(*reinterpret_cast<const __half2*>(&gr.x));
        const float2 g1 =
            __half22float2(*reinterpret_cast<const __half2*>(&gr.y));
        gv = make_float4(g0.x, g0.y, g1.x, g1.y);
    }
    else
        gv = *reinterpret_cast<const float4*>(static_cast<const float*>(q_full)
                                              + goff);
    float v[4] = {
        av.x / (1.0f + __expf(-gv.x)),
        av.y / (1.0f + __expf(-gv.y)),
        av.z / (1.0f + __expf(-gv.z)),
        av.w / (1.0f + __expf(-gv.w)),
    };
    if (signs)
    {
        const float4 sg = *reinterpret_cast<const float4*>(signs + base);
        v[0] *= sg.x;
        v[1] *= sg.y;
        v[2] *= sg.z;
        v[3] *= sg.w;
    }
    fwht_1024(v, sm);
    const float am = bmax(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                fmaxf(fabsf(v[2]), fabsf(v[3]))));
    if (tid == 0)
        bmax_out[tok * 32 + blk] = am;
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(tmp + (size_t) tok * n_in + base) =
        make_uint2(*reinterpret_cast<const u32*>(&h0),
                   *reinterpret_cast<const u32*>(&h1));
}

struct q128_dec_buf
{
    __half* tmp = nullptr;
    float* bmax = nullptr;
};

il fn q128_dec_scratch() -> q128_dec_buf
{
    static q128_dec_buf bufs[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
        throw std::runtime_error("q128_dec_scratch: cudaGetDevice failed");
    if (!bufs[dev].tmp)
    {
        cx size_t tmp_b = (size_t) 16 * 32768 * sizeof(__half);
        cx size_t bm_b = (size_t) 16 * 32 * sizeof(float);
        u8* p = nullptr;
        if (cudaMalloc(&p, tmp_b + bm_b) != cudaSuccess)
            throw std::runtime_error("q128_dec_scratch: cudaMalloc failed");
        bufs[dev].tmp = reinterpret_cast<__half*>(p);
        bufs[dev].bmax = reinterpret_cast<float*>(p + tmp_b);
    }
    return bufs[dev];
}

__global__ fn __launch_bounds__(256)
k_hadamard_quant_q128(const float* __restrict__ x,
                      const float* __restrict__ signs, int perm_hd, int perm_nk,
                      int perm_rep, qwen35_prefill_act pa, int n_in) -> void
{
    extern __shared__ __align__(16) u8 hq_sm[];
    float* sm = reinterpret_cast<float*>(hq_sm);
    __half* buf = reinterpret_cast<__half*>(sm + 8 * 129);
    const int tok = blockIdx.x, tid = threadIdx.x;
    const int n_blk = n_in >> 10;
    const float* row = x + (size_t) tok * n_in;
    float amax = 0.0f;
    for (int blk = 0; blk < n_blk; ++blk)
    {
        const int base = blk * 1024 + 4 * tid;
        float v[4];
        if (perm_rep > 1)
        {
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int dst = base + k;
                const int i = dst % perm_hd;
                const int hg = dst / perm_hd;
                const int kh = hg / perm_rep;
                const int rep = hg % perm_rep;
                const int ht = rep * perm_nk + kh;
                v[k] = row[ht * perm_hd + i];
            }
        }
        else
        {
            const float4 f = *reinterpret_cast<const float4*>(row + base);
            v[0] = f.x;
            v[1] = f.y;
            v[2] = f.z;
            v[3] = f.w;
        }
        if (signs)
        {
            const float4 sg = *reinterpret_cast<const float4*>(signs + base);
            v[0] *= sg.x;
            v[1] *= sg.y;
            v[2] *= sg.z;
            v[3] *= sg.w;
        }
        fwht_1024(v, sm);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                 fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(buf + base) =
            make_uint2(*reinterpret_cast<const u32*>(&h0),
                       *reinterpret_cast<const u32*>(&h1));
    }
    const float tamax = bmax(amax);
    if (tid == 0)
        pa.d[tok] = tamax * (1.0f / 127.0f);
    const float id = tamax > 0.0f ? 127.0f / tamax : 0.0f;
    for (int blk = 0; blk < n_blk; ++blk)
    {
        const int base = blk * 1024 + 4 * tid;
        const uint2 hr = *reinterpret_cast<const uint2*>(buf + base);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.y));
        *reinterpret_cast<char4*>(pa.q + (size_t) tok * n_in + base) =
            make_char4((i8) __float2int_rn(f0.x * id),
                       (i8) __float2int_rn(f0.y * id),
                       (i8) __float2int_rn(f1.x * id),
                       (i8) __float2int_rn(f1.y * id));
    }
}

template <bool in_f16>
__global__ fn __launch_bounds__(512, 2)
k_swiglu_hadamard_quant_q128(const void* __restrict__ gate,
                             const void* __restrict__ up,
                             const float* __restrict__ signs,
                             qwen35_prefill_act pa, int n_in) -> void
{
    extern __shared__ __align__(16) u8 sw_sm[];
    float* sm_all = reinterpret_cast<float*>(sw_sm);
    __half* buf = reinterpret_cast<__half*>(sm_all + 2 * 8 * 129);
    const int tok = blockIdx.x, tid = threadIdx.x;
    const int sub = tid >> 8, stid = tid & 255;
    float* sm = sm_all + sub * 8 * 129;
    const int n_blk = n_in >> 10;
    float amax = 0.0f;
    for (int blk = sub; blk < n_blk; blk += 2)
    {
        const int base = blk * 1024 + 4 * stid;
        const size_t off = (size_t) tok * n_in + base;
        float4 gf, uf;
        if constexpr (in_f16)
        {
            const uint2 gr = __ldg(reinterpret_cast<const uint2*>(
                static_cast<const __half*>(gate) + off));
            const uint2 ur = __ldg(reinterpret_cast<const uint2*>(
                static_cast<const __half*>(up) + off));
            const float2 g0 =
                __half22float2(*reinterpret_cast<const __half2*>(&gr.x));
            const float2 g1 =
                __half22float2(*reinterpret_cast<const __half2*>(&gr.y));
            const float2 u0 =
                __half22float2(*reinterpret_cast<const __half2*>(&ur.x));
            const float2 u1 =
                __half22float2(*reinterpret_cast<const __half2*>(&ur.y));
            gf = make_float4(g0.x, g0.y, g1.x, g1.y);
            uf = make_float4(u0.x, u0.y, u1.x, u1.y);
        }
        else
        {
            gf = __ldg(reinterpret_cast<const float4*>(
                static_cast<const float*>(gate) + off));
            uf = __ldg(reinterpret_cast<const float4*>(
                static_cast<const float*>(up) + off));
        }
        float v[4] = {
            gf.x / (1.0f + __expf(-gf.x)) * uf.x,
            gf.y / (1.0f + __expf(-gf.y)) * uf.y,
            gf.z / (1.0f + __expf(-gf.z)) * uf.z,
            gf.w / (1.0f + __expf(-gf.w)) * uf.w,
        };
        if (signs)
        {
            const float4 sg =
                __ldg(reinterpret_cast<const float4*>(signs + base));
            v[0] *= sg.x;
            v[1] *= sg.y;
            v[2] *= sg.z;
            v[3] *= sg.w;
        }
        fwht_1024_impl<true>(v, sm, stid, sub);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                 fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(buf + base) =
            make_uint2(*reinterpret_cast<const u32*>(&h0),
                       *reinterpret_cast<const u32*>(&h1));
    }
    const float tamax = bmax(amax);
    if (tid == 0)
        pa.d[tok] = tamax * (1.0f / 127.0f);
    const float id = tamax > 0.0f ? 127.0f / tamax : 0.0f;
    for (int blk = sub; blk < n_blk; blk += 2)
    {
        const int base = blk * 1024 + 4 * stid;
        const uint2 hr = *reinterpret_cast<const uint2*>(buf + base);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.y));
        *reinterpret_cast<char4*>(pa.q + (size_t) tok * n_in + base) =
            make_char4((i8) __float2int_rn(f0.x * id),
                       (i8) __float2int_rn(f0.y * id),
                       (i8) __float2int_rn(f1.x * id),
                       (i8) __float2int_rn(f1.y * id));
    }
}

template <bool z_f16>
__global__ fn __launch_bounds__(256)
k_gdn_norm_hadamard_quant_q128(const float* __restrict__ o,
                               const void* __restrict__ z,
                               const float* __restrict__ gamma,
                               const float* __restrict__ signs, int nk, int nv,
                               int grouped, qwen35_prefill_act pa,
                               float eps) -> void
{
    extern __shared__ __align__(16) u8 gn_sm[];
    float* sm = reinterpret_cast<float*>(gn_sm);
    __half* buf = reinterpret_cast<__half*>(sm + 8 * 129);
    const int tok = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int rep = nv / nk;
    const int n_in = nv * 128;
    const int n_blk = n_in >> 10;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gamma + 4 * lane));
    float amax = 0.0f;
    for (int blk = 0; blk < n_blk; ++blk)
    {
        const int hg = blk * 8 + warp;
        const int ht = grouped ? ((hg % rep) * nk + (hg / rep)) : hg;
        const size_t h_off = ((size_t) tok * nv + ht) * 128 + 4 * lane;
        const float4 ov = __ldg(reinterpret_cast<const float4*>(o + h_off));
        float4 zv;
        if constexpr (z_f16)
        {
            const uint2 zr = __ldg(reinterpret_cast<const uint2*>(
                static_cast<const __half*>(z) + h_off));
            const float2 z0 =
                __half22float2(*reinterpret_cast<const __half2*>(&zr.x));
            const float2 z1 =
                __half22float2(*reinterpret_cast<const __half2*>(&zr.y));
            zv = make_float4(z0.x, z0.y, z1.x, z1.y);
        }
        else
            zv = __ldg(reinterpret_cast<const float4*>(
                static_cast<const float*>(z) + h_off));
        const float ss =
            wsum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
        const float sc = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float v[4] = {
            sc * ov.x * gv.x * (zv.x / (1.0f + __expf(-zv.x))),
            sc * ov.y * gv.y * (zv.y / (1.0f + __expf(-zv.y))),
            sc * ov.z * gv.z * (zv.z / (1.0f + __expf(-zv.z))),
            sc * ov.w * gv.w * (zv.w / (1.0f + __expf(-zv.w))),
        };
        const int base = blk * 1024 + 4 * tid;
        if (signs)
        {
            const float4 sg =
                __ldg(reinterpret_cast<const float4*>(signs + base));
            v[0] *= sg.x;
            v[1] *= sg.y;
            v[2] *= sg.z;
            v[3] *= sg.w;
        }
        fwht_1024(v, sm);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                 fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(buf + base) =
            make_uint2(*reinterpret_cast<const u32*>(&h0),
                       *reinterpret_cast<const u32*>(&h1));
    }
    const float tamax = bmax(amax);
    if (tid == 0)
        pa.d[tok] = tamax * (1.0f / 127.0f);
    const float id = tamax > 0.0f ? 127.0f / tamax : 0.0f;
    for (int blk = 0; blk < n_blk; ++blk)
    {
        const int base = blk * 1024 + 4 * tid;
        const uint2 hr = *reinterpret_cast<const uint2*>(buf + base);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.y));
        *reinterpret_cast<char4*>(pa.q + (size_t) tok * n_in + base) =
            make_char4((i8) __float2int_rn(f0.x * id),
                       (i8) __float2int_rn(f0.y * id),
                       (i8) __float2int_rn(f1.x * id),
                       (i8) __float2int_rn(f1.y * id));
    }
}

template <bool q_f16>
__global__ fn __launch_bounds__(256)
k_attn_gate_hadamard_quant_q128(const float* __restrict__ attn,
                                const void* __restrict__ q_full,
                                const float* __restrict__ signs,
                                qwen35_prefill_act pa, int n_head,
                                int head_dim) -> void
{
    extern __shared__ __align__(16) u8 ag_sm[];
    float* sm = reinterpret_cast<float*>(ag_sm);
    __half* buf = reinterpret_cast<__half*>(sm + 8 * 129);
    const int tok = blockIdx.x, tid = threadIdx.x;
    const int n_in = n_head * head_dim;
    const int n_blk = n_in >> 10;
    float amax = 0.0f;
    for (int blk = 0; blk < n_blk; ++blk)
    {
        const int base = blk * 1024 + 4 * tid;
        const int h = base / head_dim, ch = base % head_dim;
        const float4 av = __ldg(
            reinterpret_cast<const float4*>(attn + (size_t) tok * n_in + base));
        const size_t goff =
            ((size_t) tok * n_head + h) * (2 * head_dim) + head_dim + ch;
        float4 gv;
        if constexpr (q_f16)
        {
            const uint2 gr = __ldg(reinterpret_cast<const uint2*>(
                static_cast<const __half*>(q_full) + goff));
            const float2 g0 =
                __half22float2(*reinterpret_cast<const __half2*>(&gr.x));
            const float2 g1 =
                __half22float2(*reinterpret_cast<const __half2*>(&gr.y));
            gv = make_float4(g0.x, g0.y, g1.x, g1.y);
        }
        else
            gv = __ldg(reinterpret_cast<const float4*>(
                static_cast<const float*>(q_full) + goff));
        float v[4] = {
            av.x / (1.0f + __expf(-gv.x)),
            av.y / (1.0f + __expf(-gv.y)),
            av.z / (1.0f + __expf(-gv.z)),
            av.w / (1.0f + __expf(-gv.w)),
        };
        if (signs)
        {
            const float4 sg =
                __ldg(reinterpret_cast<const float4*>(signs + base));
            v[0] *= sg.x;
            v[1] *= sg.y;
            v[2] *= sg.z;
            v[3] *= sg.w;
        }
        fwht_1024(v, sm);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                 fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(buf + base) =
            make_uint2(*reinterpret_cast<const u32*>(&h0),
                       *reinterpret_cast<const u32*>(&h1));
    }
    const float tamax = bmax(amax);
    if (tid == 0)
        pa.d[tok] = tamax * (1.0f / 127.0f);
    const float id = tamax > 0.0f ? 127.0f / tamax : 0.0f;
    for (int blk = 0; blk < n_blk; ++blk)
    {
        const int base = blk * 1024 + 4 * tid;
        const uint2 hr = *reinterpret_cast<const uint2*>(buf + base);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const __half2*>(&hr.y));
        *reinterpret_cast<char4*>(pa.q + (size_t) tok * n_in + base) =
            make_char4((i8) __float2int_rn(f0.x * id),
                       (i8) __float2int_rn(f0.y * id),
                       (i8) __float2int_rn(f1.x * id),
                       (i8) __float2int_rn(f1.y * id));
    }
}

template <int nc, int sk>
__global__ fn __launch_bounds__(sk * 32)
k_gemv_t128_imma(const u8* __restrict__ w, const i8* __restrict__ xq,
                 const float* __restrict__ xd, float* __restrict__ y0, int n0,
                 float* __restrict__ y1, int n1, float* __restrict__ y2,
                 int n_in, int n_out) -> void
{
    const int m_tile = blockIdx.x;
    const int m0 = m_tile * 16;
    if (m0 >= n_out)
        return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int n_blk = n_in >> 7;
    const int n_strips = n_out >> 4;
    const u32* tiles = reinterpret_cast<const u32*>(w)
                       + (size_t) m_tile * n_blk * t128_u32;
    const float* row_scale = reinterpret_cast<const float*>(
        w + (size_t) n_strips * n_blk * t128_bytes);
    const u32* xq32 = reinterpret_cast<const u32*>(xq);
    const int x_stride32 = n_in >> 2;

    i32 iacc[4] = {0, 0, 0, 0};
    const int t0 = 2 * lid, t1 = t0 + 1;

    if (warp < n_blk)
    {
        const u32* tk = tiles + (size_t) warp * t128_u32;
        uint4 p4 = __ldg(reinterpret_cast<const uint4*>(tk) + lane);
        const u8* qk = reinterpret_cast<const u8*>(tk + 128);
        u32 qd0 = (u32) __ldg(qk + gid);
        u32 qd1 = (u32) __ldg(qk + gid + 8);

        for (int kb = warp; kb < n_blk; kb += sk)
        {
            uint4 n_p4 = make_uint4(0, 0, 0, 0);
            u32 n_qd0 = 0, n_qd1 = 0;
            const int nkb = kb + sk;
            if (nkb < n_blk)
            {
                const u32* ntk = tiles + (size_t) nkb * t128_u32;
                n_p4 = __ldg(reinterpret_cast<const uint4*>(ntk) + lane);
                const u8* nqk = reinterpret_cast<const u8*>(ntk + 128);
                n_qd0 = (u32) __ldg(nqk + gid);
                n_qd1 = (u32) __ldg(nqk + gid + 8);
            }

            u32 b00 = 0, b01 = 0, b10 = 0, b11 = 0, b20 = 0, b21 = 0, b30 = 0,
                b31 = 0;
            if (gid < nc)
            {
                const u32* xk =
                    xq32 + (size_t) gid * x_stride32 + (size_t) kb * 32;
                b00 = __ldg(xk + lid);
                b01 = __ldg(xk + lid + 4);
                b10 = __ldg(xk + lid + 8);
                b11 = __ldg(xk + lid + 12);
                b20 = __ldg(xk + lid + 16);
                b21 = __ldg(xk + lid + 20);
                b30 = __ldg(xk + lid + 24);
                b31 = __ldg(xk + lid + 28);
            }

            const u32 lut0 = ((u32) (u8) (-(int) qd0)) | (qd0 << 16);
            const u32 lut1 = ((u32) (u8) (-(int) qd1)) | (qd1 << 16);
            u32 a[4];
            t128_unpack_b2(a, p4.x, lut0, lut1);
            imma_m16n8k32_s8s8(iacc, a, b00, b01);
            t128_unpack_b2(a, p4.y, lut0, lut1);
            imma_m16n8k32_s8s8(iacc, a, b10, b11);
            t128_unpack_b2(a, p4.z, lut0, lut1);
            imma_m16n8k32_s8s8(iacc, a, b20, b21);
            t128_unpack_b2(a, p4.w, lut0, lut1);
            imma_m16n8k32_s8s8(iacc, a, b30, b31);

            p4 = n_p4;
            qd0 = n_qd0;
            qd1 = n_qd1;
        }
    }

    __shared__ i32 red[sk][32][4];
    red[warp][lane][0] = iacc[0];
    red[warp][lane][1] = iacc[1];
    red[warp][lane][2] = iacc[2];
    red[warp][lane][3] = iacc[3];
    __syncthreads();
    if (warp == 0)
    {
        i32 s0 = red[0][lane][0], s1 = red[0][lane][1], s2 = red[0][lane][2],
            s3 = red[0][lane][3];
#pragma unroll
        for (int w_ = 1; w_ < sk; ++w_)
        {
            s0 += red[w_][lane][0];
            s1 += red[w_][lane][1];
            s2 += red[w_][lane][2];
            s3 += red[w_][lane][3];
        }
        const int r0 = m0 + gid, r1 = r0 + 8;
        const float ws0 = __ldg(row_scale + r0);
        const float ws1 = __ldg(row_scale + r1);
        if (t0 < nc)
        {
            const float xd0 = __ldg(xd + t0);
            split_store(y0, n0, y1, n1, y2, n_out, t0, r0,
                        (float) s0 * (ws0 * xd0));
            split_store(y0, n0, y1, n1, y2, n_out, t0, r1,
                        (float) s2 * (ws1 * xd0));
        }
        if (t1 < nc)
        {
            const float xd1 = __ldg(xd + t1);
            split_store(y0, n0, y1, n1, y2, n_out, t1, r0,
                        (float) s1 * (ws0 * xd1));
            split_store(y0, n0, y1, n1, y2, n_out, t1, r1,
                        (float) s3 * (ws1 * xd1));
        }
    }
}

template <int swiz>
__global__ fn __launch_bounds__(128, 2)
k_imma_t128_f16(const u8* __restrict__ w, const i8* __restrict__ xq,
                const float* __restrict__ xd, __half* __restrict__ y0,
                int n0_split, __half* __restrict__ y1, int n1_split,
                __half* __restrict__ y2, int n_in, int n_out, int n_tokens,
                int grid_m, int grid_n) -> void
{
    cx int bm = 128, bn = 128, stages = 2;
    union smem_u
    {
        struct
        {
            alignas(16) u32 tile[stages][8][t128_u32];
            alignas(16) u32 xq[stages][bn][32];
        } p;
        alignas(16) __half ep[bn][136];
    };
    __shared__ smem_u sm;

    const int tid = threadIdx.x, bid = blockIdx.x;
    int bm_idx, bn_idx;
    if constexpr (swiz < 0)
    {
        cx int gn = -swiz;
        const int per_grp = gn * grid_m;
        const int grp_id = bid / per_grp;
        const int n_start = grp_id * gn;
        const int n_span = min(gn, grid_n - n_start);
        const int rem = bid - grp_id * per_grp;
        bn_idx = n_start + rem % n_span;
        bm_idx = rem / n_span;
    }
    else
    {
        cx int gm = swiz;
        const int per_grp = gm * grid_n;
        const int grp_id = bid / per_grp;
        const int m_start = grp_id * gm;
        const int m_span = min(gm, grid_m - m_start);
        const int rem = bid - grp_id * per_grp;
        bm_idx = m_start + rem % m_span;
        bn_idx = rem / m_span;
    }

    const int n0 = bn_idx * bn, m_strip0 = bm_idx * 8;
    const int n_strips = n_out >> 4, n_blk = n_in >> 7;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int gid = lane >> 2, lid = lane & 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    const int x_stride4 = n_in >> 4;
    const int s_loc = tid >> 5, c4 = tid & 31;
    const uint4* w_p0 =
        w4 + (size_t) (m_strip0 + s_loc) * n_blk * 33 + c4;
    const uint4* w_p1 =
        w4 + (size_t) (m_strip0 + s_loc + 4) * n_blk * 33 + c4;
    const uint4* w_pq = w4 + (size_t) (m_strip0 + tid) * n_blk * 33 + 32;
    const int xc4 = tid & 7, r_base_x = tid >> 3;
    const bool full_n = (n0 + bn <= n_tokens);
    const uint4* xq_base =
        xq4 + (size_t) (n0 + r_base_x) * x_stride4 + xc4;

    auto issue = [&](int st, int kb)
    {
        const size_t w_off = (size_t) kb * 33;
        cp_async16(&sm.p.tile[st][s_loc][c4 * 4], w_p0 + w_off);
        cp_async16(&sm.p.tile[st][s_loc + 4][c4 * 4], w_p1 + w_off);
        if (tid < 8)
            cp_async16(&sm.p.tile[st][tid][128], w_pq + w_off);
        const size_t xk_off = (size_t) kb * 8;
        if (full_n)
        {
#pragma unroll
            for (int pass = 0; pass < 8; ++pass)
            {
                const int tc = r_base_x + pass * 16;
                const int sw_c = xc4 ^ (tc & 7);
                cp_async16(&sm.p.xq[st][tc][4 * sw_c],
                           xq_base + (size_t) (pass * 16) * x_stride4 + xk_off);
            }
        }
        else
        {
#pragma unroll
            for (int pass = 0; pass < 8; ++pass)
            {
                const int tc = r_base_x + pass * 16;
                const int sw_c = xc4 ^ (tc & 7);
                if (n0 + tc < n_tokens)
                    cp_async16(&sm.p.xq[st][tc][4 * sw_c],
                               xq_base + (size_t) (pass * 16) * x_stride4
                                   + xk_off);
                else
                    *reinterpret_cast<uint4*>(&sm.p.xq[st][tc][4 * sw_c]) =
                        make_uint4(0, 0, 0, 0);
            }
        }
        cp_commit();
    };

    if (n_blk > 0)
        issue(0, 0);

    const int ldm_r = wn * 64 + (lane & 7) + ((lane >> 4) ? 8 : 0);
    const int ldm_k_bit = (lane >> 3) & 1;
    const int m0 = bm_idx * bm;
    const float* row_scale = reinterpret_cast<const float*>(
        w + (size_t) n_strips * n_blk * t128_bytes);
    i32 iacc[4][8][4] = {};

    for (int kb = 0; kb < n_blk; ++kb)
    {
        cp_wait<0>();
        __syncthreads();
        if (kb + 1 < n_blk)
            issue((kb + 1) & 1, kb + 1);
        const int cur = kb & 1;

        uint4 p4[4];
        u32 lut0[4], lut1[4];
#pragma unroll
        for (int im = 0; im < 4; ++im)
        {
            const u32* tk = sm.p.tile[cur][wm * 4 + im];
            p4[im] = reinterpret_cast<const uint4*>(tk)[lane];
            const u8* qk = reinterpret_cast<const u8*>(tk + 128);
            const u32 qd0 = (u32) qk[gid], qd1 = (u32) qk[gid + 8];
            lut0[im] = ((u32) (u8) (-(int) qd0)) | (qd0 << 16);
            lut1[im] = ((u32) (u8) (-(int) qd1)) | (qd1 << 16);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const int k_c4 = ks * 2 + ldm_k_bit;
            const int sw_c = k_c4 ^ (ldm_r & 7);
            u32 b0[4], b1[4], b2[4], b3[4];
            ldmatrix_x4(b0, &sm.p.xq[cur][ldm_r][4 * sw_c]);
            ldmatrix_x4(b1, &sm.p.xq[cur][ldm_r + 16][4 * sw_c]);
            ldmatrix_x4(b2, &sm.p.xq[cur][ldm_r + 32][4 * sw_c]);
            ldmatrix_x4(b3, &sm.p.xq[cur][ldm_r + 48][4 * sw_c]);
            u32 a[2][4];
            const u32 p_first =
                ks == 0 ? p4[0].x : (ks == 1 ? p4[0].y : (ks == 2 ? p4[0].z : p4[0].w));
            t128_unpack_b2(a[0], p_first, lut0[0], lut1[0]);
#pragma unroll
            for (int im = 0; im < 4; ++im)
            {
                if (im + 1 < 4)
                {
                    const u32 pn =
                        ks == 0 ? p4[im + 1].x
                                : (ks == 1 ? p4[im + 1].y
                                           : (ks == 2 ? p4[im + 1].z
                                                      : p4[im + 1].w));
                    t128_unpack_b2(a[(im + 1) & 1], pn, lut0[im + 1],
                                   lut1[im + 1]);
                }
                const u32* ac = a[im & 1];
                imma_m16n8k32_s8s8(iacc[im][0], ac, b0[0], b0[1]);
                imma_m16n8k32_s8s8(iacc[im][1], ac, b0[2], b0[3]);
                imma_m16n8k32_s8s8(iacc[im][2], ac, b1[0], b1[1]);
                imma_m16n8k32_s8s8(iacc[im][3], ac, b1[2], b1[3]);
                imma_m16n8k32_s8s8(iacc[im][4], ac, b2[0], b2[1]);
                imma_m16n8k32_s8s8(iacc[im][5], ac, b2[2], b2[3]);
                imma_m16n8k32_s8s8(iacc[im][6], ac, b3[0], b3[1]);
                imma_m16n8k32_s8s8(iacc[im][7], ac, b3[2], b3[3]);
            }
        }
    }
    __syncthreads();
    float xd0_arr[8], xd1_arr[8];
#pragma unroll
    for (int in = 0; in < 8; ++in)
    {
        const int gt0 = n0 + wn * 64 + in * 8 + 2 * lid, gt1 = gt0 + 1;
        xd0_arr[in] = gt0 < n_tokens ? __ldg(xd + gt0) : 0.0f;
        xd1_arr[in] = gt1 < n_tokens ? __ldg(xd + gt1) : 0.0f;
    }
#pragma unroll
    for (int im = 0; im < 4; ++im)
    {
        const int r0 = wm * 64 + im * 16 + gid, r1 = r0 + 8;
        const float ws0 = __ldg(row_scale + m0 + r0);
        const float ws1 = __ldg(row_scale + m0 + r1);
#pragma unroll
        for (int in = 0; in < 8; ++in)
        {
            const int t0 = wn * 64 + in * 8 + 2 * lid;
            const float xd0 = xd0_arr[in], xd1 = xd1_arr[in];
            sm.ep[t0][r0] =
                __float2half_rn((float) iacc[im][in][0] * (ws0 * xd0));
            sm.ep[t0 + 1][r0] =
                __float2half_rn((float) iacc[im][in][1] * (ws0 * xd1));
            sm.ep[t0][r1] =
                __float2half_rn((float) iacc[im][in][2] * (ws1 * xd0));
            sm.ep[t0 + 1][r1] =
                __float2half_rn((float) iacc[im][in][3] * (ws1 * xd1));
        }
    }

    __half* y_dst;
    int y_ld, r_base;
    if (!y1 || m0 < n0_split)
    {
        y_dst = y0;
        y_ld = n0_split;
        r_base = m0;
    }
    else if (!y2 || m0 < n0_split + n1_split)
    {
        y_dst = y1;
        y_ld = y2 ? n1_split : (n_out - n0_split);
        r_base = m0 - n0_split;
    }
    else
    {
        y_dst = y2;
        y_ld = n_out - n0_split - n1_split;
        r_base = m0 - n0_split - n1_split;
    }
    __syncthreads();
    const int c8 = (tid & 15) * 8, r_t = tid >> 4;
#pragma unroll
    for (int pass = 0; pass < 16; ++pass)
    {
        const int tl = r_t + pass * 8;
        const int gt = n0 + tl;
        if (gt < n_tokens)
            __stcs(reinterpret_cast<uint4*>(y_dst + (size_t) gt * y_ld + r_base
                                            + c8),
                   *reinterpret_cast<const uint4*>(&sm.ep[tl][c8]));
    }
}

template <bool out_f16>
__global__ fn __launch_bounds__(256, 2)
k_imma_t128_gen(const u8* __restrict__ w, const i8* __restrict__ xq,
                const float* __restrict__ xd, void* __restrict__ y0,
                int n0_split, void* __restrict__ y1, int n1_split,
                void* __restrict__ y2, int n_in, int n_out, int n_tokens,
                int grid_m, int grid_n) -> void
{
    cx int bm = 128, bn = 64, stages = 3;
    __shared__ alignas(16) u32 sm_tile[stages][8][t128_u32];
    __shared__ alignas(16) u32 sm_xq[stages][bn][36];

    const int tid = threadIdx.x, bid = blockIdx.x;
    cx int gm = 4;
    const int per_grp = gm * grid_n;
    const int grp_id = bid / per_grp;
    const int m_start = grp_id * gm;
    const int m_span = min(gm, grid_m - m_start);
    const int rem = bid - grp_id * per_grp;
    const int bm_idx = m_start + rem % m_span;
    const int bn_idx = rem / m_span;

    const int n0 = bn_idx * bn, m_strip0 = bm_idx * 8;
    const int n_strips = n_out >> 4, n_blk = n_in >> 7;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    const int x_stride4 = n_in >> 4;

    auto issue = [&](int st, int kb)
    {
        const int s_loc = tid >> 5, c4 = tid & 31;
        const int strip = m_strip0 + s_loc;
        if (strip < n_strips)
            cp_async16(&sm_tile[st][s_loc][c4 * 4],
                       w4 + ((size_t) strip * n_blk + kb) * 33 + c4);
        else
            *reinterpret_cast<uint4*>(&sm_tile[st][s_loc][c4 * 4]) =
                make_uint4(0, 0, 0, 0);
        if (tid < 8)
        {
            const int st_q = m_strip0 + tid;
            if (st_q < n_strips)
                cp_async16(&sm_tile[st][tid][128],
                           w4 + ((size_t) st_q * n_blk + kb) * 33 + 32);
            else
                *reinterpret_cast<uint4*>(&sm_tile[st][tid][128]) =
                    make_uint4(0, 0, 0, 0);
        }
        const int xc4 = tid & 7, r_base = tid >> 3;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass)
        {
            const int tc = r_base + pass * 32, t = n0 + tc;
            if (t < n_tokens)
                cp_async16(&sm_xq[st][tc][4 * xc4],
                           xq4 + (size_t) t * x_stride4 + (size_t) kb * 8
                               + xc4);
            else
                *reinterpret_cast<uint4*>(&sm_xq[st][tc][4 * xc4]) =
                    make_uint4(0, 0, 0, 0);
        }
        cp_commit();
    };
    const int preload = n_blk < stages - 1 ? n_blk : stages - 1;
    for (int s = 0; s < preload; ++s)
        issue(s, s);

    i32 iacc[8][4] = {};
    const int ldm_r = (lane & 7) + ((lane >> 4) ? 8 : 0);
    const int ldm_k = ((lane >> 3) & 1) * 4;
    for (int kb = 0; kb < n_blk; ++kb)
    {
        if (kb + preload < n_blk)
            cp_wait<stages - 2>();
        else
            cp_wait<0>();
        __syncthreads();
        if (kb + preload < n_blk)
            issue((kb + preload) % stages, kb + preload);
        const int cur = kb % stages;
        const u32* tk = sm_tile[cur][warp];
        const uint4 p4 = reinterpret_cast<const uint4*>(tk)[lane];
        const u8* qk = reinterpret_cast<const u8*>(tk + 128);
        const u32 qd0 = (u32) qk[gid], qd1 = (u32) qk[gid + 8];
        const u32 lut0 = ((u32) (u8) (-(int) qd0)) | (qd0 << 16);
        const u32 lut1 = ((u32) (u8) (-(int) qd1)) | (qd1 << 16);
        const u32 pw[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            u32 a[4];
            t128_unpack_b2(a, pw[ks], lut0, lut1);
            const int k_off = ks * 8 + ldm_k;
            u32 b0[4], b1[4];
            ldmatrix_x4(b0, &sm_xq[cur][ldm_r][k_off]);
            ldmatrix_x4(b1, &sm_xq[cur][ldm_r + 16][k_off]);
            imma_m16n8k32_s8s8(iacc[0], a, b0[0], b0[1]);
            imma_m16n8k32_s8s8(iacc[1], a, b0[2], b0[3]);
            ldmatrix_x4(b0, &sm_xq[cur][ldm_r + 32][k_off]);
            imma_m16n8k32_s8s8(iacc[2], a, b1[0], b1[1]);
            imma_m16n8k32_s8s8(iacc[3], a, b1[2], b1[3]);
            ldmatrix_x4(b1, &sm_xq[cur][ldm_r + 48][k_off]);
            imma_m16n8k32_s8s8(iacc[4], a, b0[0], b0[1]);
            imma_m16n8k32_s8s8(iacc[5], a, b0[2], b0[3]);
            imma_m16n8k32_s8s8(iacc[6], a, b1[0], b1[1]);
            imma_m16n8k32_s8s8(iacc[7], a, b1[2], b1[3]);
        }
    }
    const int m0 = bm_idx * bm;
    const float* row_scale = reinterpret_cast<const float*>(
        w + (size_t) n_strips * n_blk * t128_bytes);
    const int r0 = m0 + warp * 16 + gid, r1 = r0 + 8;
    const float ws0 = r0 < n_out ? __ldg(row_scale + r0) : 0.0f;
    const float ws1 = r1 < n_out ? __ldg(row_scale + r1) : 0.0f;
    for (int in = 0; in < 8; ++in)
    {
        const int t0 = n0 + in * 8 + 2 * lid, t1 = t0 + 1;
        const float xd0 = t0 < n_tokens ? __ldg(xd + t0) : 0.0f;
        const float xd1 = t1 < n_tokens ? __ldg(xd + t1) : 0.0f;
        if (r0 < n_out)
        {
            if (t0 < n_tokens)
                split_store_t<out_f16>(y0, n0_split, y1, n1_split, y2, n_out,
                                       t0, r0,
                                       (float) iacc[in][0] * (ws0 * xd0));
            if (t1 < n_tokens)
                split_store_t<out_f16>(y0, n0_split, y1, n1_split, y2, n_out,
                                       t1, r0,
                                       (float) iacc[in][1] * (ws0 * xd1));
        }
        if (r1 < n_out)
        {
            if (t0 < n_tokens)
                split_store_t<out_f16>(y0, n0_split, y1, n1_split, y2, n_out,
                                       t0, r1,
                                       (float) iacc[in][2] * (ws1 * xd0));
            if (t1 < n_tokens)
                split_store_t<out_f16>(y0, n0_split, y1, n1_split, y2, n_out,
                                       t1, r1,
                                       (float) iacc[in][3] * (ws1 * xd1));
        }
    }
}

template <int nc>
__global__ fn __launch_bounds__(gemv_warps * 32)
k_gemv_q4_0r(const u8* __restrict__ w, DenseAct a, float* __restrict__ y0,
             int n0, float* __restrict__ y1, int n1, float* __restrict__ y2,
             int n_in, int n_out) -> void
{
    const int out = blockIdx.x * gemv_warps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (out >= n_out)
        return;
    const int n_blk = n_in >> 5;
    const size_t total_blk = (size_t) n_out * n_blk;
    const uint4* qs = reinterpret_cast<const uint4*>(w) + (size_t) out * n_blk;
    const __half* dd = reinterpret_cast<const __half*>(w + total_blk * 16)
                       + (size_t) out * n_blk;
    float acc[nc] = {};
    for (int b = lane; b < n_blk; b += 32)
    {
        const uint4 q = __ldg(qs + b);
        const float dw = __half2float(__ldg(dd + b));
#pragma unroll
        for (int c = 0; c < nc; ++c)
        {
            const int4* ac =
                reinterpret_cast<const int4*>(a.q + (size_t) c * n_in) + 2 * b;
            const i32* as = a.s16 + (size_t) c * (n_in >> 4) + 2 * b;
            const int dot = dot_nib(q, __ldg(ac), __ldg(ac + 1));
            const i32 s = __ldg(as) + __ldg(as + 1);
            acc[c] += __ldg(a.d + (size_t) c * n_blk + b) * dw
                      * (float) (dot - 8 * s);
        }
    }
#pragma unroll
    for (int c = 0; c < nc; ++c)
    {
        const float v = wsum(acc[c]);
        if (lane == 0)
            split_store(y0, n0, y1, n1, y2, n_out, c, out, v);
    }
}

template <int nc, int sk>
__global__ fn __launch_bounds__(sk * 32)
k_gemv_ab_f16(const __half* __restrict__ w, const float* __restrict__ x,
              float* __restrict__ alpha, float* __restrict__ beta, int n_in,
              int nv) -> void
{
    const int out = blockIdx.x;
    if (out >= 2 * nv)
        return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint4* wr =
        reinterpret_cast<const uint4*>(w + (size_t) out * n_in);
    const int n8 = n_in >> 3;
    float acc[nc] = {};
    for (int i = warp * 32 + lane; i < n8; i += sk * 32)
    {
        const uint4 raw = __ldg(wr + i);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        const float2 f2 = __half22float2(h2[2]);
        const float2 f3 = __half22float2(h2[3]);
#pragma unroll
        for (int c = 0; c < nc; ++c)
        {
            const float4* xp =
                reinterpret_cast<const float4*>(x + (size_t) c * n_in) + 2 * i;
            const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            acc[c] += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                      + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
        }
    }
    __shared__ float red[sk][nc];
#pragma unroll
    for (int c = 0; c < nc; ++c)
    {
        const float v = wsum(acc[c]);
        if (lane == 0)
            red[warp][c] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < nc)
    {
        float s = 0.0f;
#pragma unroll
        for (int w_ = 0; w_ < sk; ++w_)
            s += red[w_][lane];
        if (out < nv)
            alpha[(size_t) lane * nv + out] = s;
        else
            beta[(size_t) lane * nv + (out - nv)] = s;
    }
}

__global__ fn __launch_bounds__(192)
k_gemm_ab_f16(const __half* __restrict__ w, const float* __restrict__ x,
              float* __restrict__ ab, int n_in, int nv, int n_tokens) -> void
{
    cx int bm = 48;
    cx int bn = 64;
    cx int bk = 32;
    __shared__ alignas(16) __half sm_w[bm][40];
    __shared__ alignas(16) __half sm_x[bn][40];

    const int n0 = blockIdx.x * bn;
    const int m0 = blockIdx.y * bm;
    const int m_tot = 2 * nv;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int gid = lane >> 2, lid = lane & 3;

    float acc[4][4] = {};
    const int a_row = wm * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col = 8 * (lane >> 4);
    const int b_row = wn * 32 + 8 * (lane >> 4) + (lane & 7);
    const int b_col = 8 * ((lane >> 3) & 1);

    for (int k0 = 0; k0 < n_in; k0 += bk)
    {
        {
            const int r = tid >> 2;
            const int c8 = (tid & 3) * 8;
            const int gm = m0 + r;
            uint4* dst = reinterpret_cast<uint4*>(&sm_w[r][c8]);
            if (gm < m_tot)
                *dst = __ldg(reinterpret_cast<const uint4*>(
                    w + (size_t) gm * n_in + k0 + c8));
            else
                *dst = make_uint4(0, 0, 0, 0);
        }
        for (int idx = tid; idx < bn * (bk / 4); idx += 192)
        {
            const int r = idx >> 3;
            const int c4 = (idx & 7) * 4;
            const int gt = n0 + r;
            if (gt < n_tokens)
            {
                const float4 f = *reinterpret_cast<const float4*>(
                    x + (size_t) gt * n_in + k0 + c4);
                __half2* dst = reinterpret_cast<__half2*>(&sm_x[r][c4]);
                dst[0] = __floats2half2_rn(f.x, f.y);
                dst[1] = __floats2half2_rn(f.z, f.w);
            }
            else
                *reinterpret_cast<uint2*>(&sm_x[r][c4]) = make_uint2(0, 0);
        }
        __syncthreads();
        u32 p[4][2] = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
        {
            u32 af[4], bf0[4], bf1[4];
            ldmatrix_x4(af, &sm_w[a_row][ks * 16 + a_col]);
            ldmatrix_x4(bf0, &sm_x[b_row][ks * 16 + b_col]);
            ldmatrix_x4(bf1, &sm_x[16 + b_row][ks * 16 + b_col]);
            mma_m16n8k16_f16_f16(p[0], af, bf0[0], bf0[1]);
            mma_m16n8k16_f16_f16(p[1], af, bf0[2], bf0[3]);
            mma_m16n8k16_f16_f16(p[2], af, bf1[0], bf1[1]);
            mma_m16n8k16_f16_f16(p[3], af, bf1[2], bf1[3]);
        }
#pragma unroll
        for (int in = 0; in < 4; ++in)
        {
            const float2 f0 =
                __half22float2(*reinterpret_cast<const __half2*>(&p[in][0]));
            const float2 f1 =
                __half22float2(*reinterpret_cast<const __half2*>(&p[in][1]));
            acc[in][0] += f0.x;
            acc[in][1] += f0.y;
            acc[in][2] += f1.x;
            acc[in][3] += f1.y;
        }
        __syncthreads();
    }

    const int r0 = m0 + wm * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int in = 0; in < 4; ++in)
    {
        const int t0 = n0 + wn * 32 + 8 * in + 2 * lid, t1 = t0 + 1;
        if (r0 < m_tot)
        {
            if (t0 < n_tokens)
                ab[(size_t) t0 * m_tot + r0] = acc[in][0];
            if (t1 < n_tokens)
                ab[(size_t) t1 * m_tot + r0] = acc[in][1];
        }
        if (r1 < m_tot)
        {
            if (t0 < n_tokens)
                ab[(size_t) t0 * m_tot + r1] = acc[in][2];
            if (t1 < n_tokens)
                ab[(size_t) t1 * m_tot + r1] = acc[in][3];
        }
    }
}

__global__ fn __launch_bounds__(192, 2)
k_gemm_ab_f16_h(const __half* __restrict__ w, const __half* __restrict__ x,
                float* __restrict__ ab, int n_in, int nv,
                int n_tokens) -> void
{
    cx int bm = 96;
    cx int bn = 64;
    cx int bk = 64;
    cx int sk = 4;
    __shared__ alignas(16) __half sm_w[2][bm][72];
    __shared__ alignas(16) __half sm_x[2][bn][72];

    const int n0 = blockIdx.x * bn;
    const int sp = blockIdx.y;
    const int m_tot = 2 * nv;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;

    const int n_k = n_in / bk;
    const int k_beg = (n_k * sp) / sk;
    const int k_end = (n_k * (sp + 1)) / sk;
    const int k_cnt = k_end - k_beg;

    auto issue = [&](int st, int k0)
    {
        const int c8 = (tid & 7) * 8;
        const int r0 = tid >> 3;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass)
        {
            const int r = r0 + pass * 24;
            if (r < m_tot)
                cp_async16(&sm_w[st][r][c8],
                           w + (size_t) r * n_in + k0 + c8);
            else
                *reinterpret_cast<uint4*>(&sm_w[st][r][c8]) =
                    make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int pass = 0; pass < 3; ++pass)
        {
            const int idx = tid + pass * 192;
            if (idx < 512)
            {
                const int r = idx >> 3;
                const int cx8 = (idx & 7) * 8;
                const int gt = n0 + r;
                if (gt < n_tokens)
                    cp_async16(&sm_x[st][r][cx8],
                               x + (size_t) gt * n_in + k0 + cx8);
                else
                    *reinterpret_cast<uint4*>(&sm_x[st][r][cx8]) =
                        make_uint4(0, 0, 0, 0);
            }
        }
        cp_commit();
    };

    if (k_cnt > 0)
        issue(0, k_beg * bk);

    float acc[8][4] = {};
    const int a_row = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col = 8 * (lane >> 4);
    const int b_row = 8 * (lane >> 4) + (lane & 7);
    const int b_col = 8 * ((lane >> 3) & 1);

    for (int ki = 0; ki < k_cnt; ++ki)
    {
        cp_wait<0>();
        __syncthreads();
        if (ki + 1 < k_cnt)
            issue((ki + 1) & 1, (k_beg + ki + 1) * bk);

        const int cur = ki & 1;
        u32 p[8][2] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            u32 af[4], bf[4];
            ldmatrix_x4(af, &sm_w[cur][a_row][ks * 16 + a_col]);
#pragma unroll
            for (int jb = 0; jb < 4; ++jb)
            {
                ldmatrix_x4(bf, &sm_x[cur][jb * 16 + b_row][ks * 16 + b_col]);
                mma_m16n8k16_f16_f16(p[2 * jb], af, bf[0], bf[1]);
                mma_m16n8k16_f16_f16(p[2 * jb + 1], af, bf[2], bf[3]);
            }
        }
#pragma unroll
        for (int in = 0; in < 8; ++in)
        {
            const float2 f0 =
                __half22float2(*reinterpret_cast<const __half2*>(&p[in][0]));
            const float2 f1 =
                __half22float2(*reinterpret_cast<const __half2*>(&p[in][1]));
            acc[in][0] += f0.x;
            acc[in][1] += f0.y;
            acc[in][2] += f1.x;
            acc[in][3] += f1.y;
        }
    }

    const size_t tot = (size_t) n_tokens * m_tot;
    float* dst = ab + (size_t) sp * tot;
    const int r0 = warp * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int in = 0; in < 8; ++in)
    {
        const int t0 = n0 + 8 * in + 2 * lid, t1 = t0 + 1;
        if (r0 < m_tot)
        {
            if (t0 < n_tokens)
                dst[(size_t) t0 * m_tot + r0] = acc[in][0];
            if (t1 < n_tokens)
                dst[(size_t) t1 * m_tot + r0] = acc[in][1];
        }
        if (r1 < m_tot)
        {
            if (t0 < n_tokens)
                dst[(size_t) t0 * m_tot + r1] = acc[in][2];
            if (t1 < n_tokens)
                dst[(size_t) t1 * m_tot + r1] = acc[in][3];
        }
    }
}

__global__ fn k_ab_reduce_sk4(const float* __restrict__ part,
                              float* __restrict__ ab, size_t tot) -> void
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot)
        return;
    ab[i] = part[i] + part[i + tot] + part[i + 2 * tot] + part[i + 3 * tot];
}

il fn ab_sk_scratch(size_t bytes) -> float*
{
    static float* ptrs[16] = {};
    static size_t caps[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
        throw std::runtime_error("ab_sk_scratch: cudaGetDevice failed");
    if (bytes > caps[dev])
    {
        if (ptrs[dev])
            cudaFree(ptrs[dev]);
        ptrs[dev] = nullptr;
        caps[dev] = 0;
        if (cudaMalloc(&ptrs[dev], bytes) != cudaSuccess)
            throw std::runtime_error("ab_sk_scratch: cudaMalloc failed");
        caps[dev] = bytes;
    }
    return ptrs[dev];
}

template <bool io_f16>
__global__ fn __launch_bounds__(128)
k_conv_prefill(float* __restrict__ hist, const void* __restrict__ qkv,
               const float* __restrict__ w, void* __restrict__ out, int c_dim,
               int in_stride, int n_tokens) -> void
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= c_dim)
        return;
    const float4 wt = *reinterpret_cast<const float4*>(w + (size_t) c * 4);
    float* hc = hist + (size_t) c * 3;
    float h0 = hc[0], h1 = hc[1], h2 = hc[2];
    for (int t = 0; t < n_tokens; ++t)
    {
        const size_t in_idx = (size_t) t * in_stride + c;
        const size_t out_idx = (size_t) t * c_dim + c;
        const float x = io_f16 ? __half2float(static_cast<const __half*>(qkv)[in_idx])
                               : static_cast<const float*>(qkv)[in_idx];
        const float sum = h0 * wt.x + h1 * wt.y + h2 * wt.z + x * wt.w;
        const float y = sum / (1.0f + __expf(-sum));
        if constexpr (io_f16)
            static_cast<__half*>(out)[out_idx] = __float2half_rn(y);
        else
            static_cast<float*>(out)[out_idx] = y;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    hc[0] = h0;
    hc[1] = h1;
    hc[2] = h2;
}

__global__ fn __launch_bounds__(128)
k_conv_prefill_f32_tile4(const float* __restrict__ hist,
                         const float* __restrict__ qkv,
                         const float* __restrict__ w, float* __restrict__ out,
                         int c_dim, int in_stride, int n_tokens) -> void
{
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c0 >= c_dim)
        return;
    const int t0 = blockIdx.y * 64;
    const int t1 = min(n_tokens, t0 + 64);
    float4 wt[4];
    float h0[4], h1[4], h2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wt[j] = __ldg(reinterpret_cast<const float4*>(w + (size_t) (c0 + j) * 4));
    if (t0 == 0)
    {
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float* hc = hist + (size_t) (c0 + j) * 3;
            h0[j] = hc[0];
            h1[j] = hc[1];
            h2[j] = hc[2];
        }
    }
    else
    {
        auto load4 = [&](int t, float (&dst)[4])
        {
            const float4 f = __ldg(reinterpret_cast<const float4*>(
                qkv + (size_t) t * in_stride + c0));
            dst[0] = f.x;
            dst[1] = f.y;
            dst[2] = f.z;
            dst[3] = f.w;
        };
        load4(t0 - 3, h0);
        load4(t0 - 2, h1);
        load4(t0 - 1, h2);
    }
    for (int t = t0; t < t1; ++t)
    {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(
            qkv + (size_t) t * in_stride + c0));
        const float x[4] = {xv.x, xv.y, xv.z, xv.w};
        float y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float s = h0[j] * wt[j].x + h1[j] * wt[j].y + h2[j] * wt[j].z
                            + x[j] * wt[j].w;
            y[j] = s / (1.0f + __expf(-s));
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = x[j];
        }
        *reinterpret_cast<float4*>(out + (size_t) t * c_dim + c0) =
            make_float4(y[0], y[1], y[2], y[3]);
    }
}

__global__ fn __launch_bounds__(128)
k_conv_hist_update_f32(float* __restrict__ hist, const float* __restrict__ qkv,
                       int c_dim, int in_stride, int n_tokens) -> void
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= c_dim)
        return;
    float* hc = hist + (size_t) c * 3;
    if (n_tokens >= 3)
    {
        hc[0] = qkv[(size_t) (n_tokens - 3) * in_stride + c];
        hc[1] = qkv[(size_t) (n_tokens - 2) * in_stride + c];
        hc[2] = qkv[(size_t) (n_tokens - 1) * in_stride + c];
    }
    else
    {
        float h0 = hc[0], h1 = hc[1], h2 = hc[2];
        for (int t = 0; t < n_tokens; ++t)
        {
            h0 = h1;
            h1 = h2;
            h2 = qkv[(size_t) t * in_stride + c];
        }
        hc[0] = h0;
        hc[1] = h1;
        hc[2] = h2;
    }
}

__global__ fn __launch_bounds__(128)
k_conv_prefill_f16_tile4(const float* __restrict__ hist,
                         const __half* __restrict__ qkv,
                         const float* __restrict__ w, __half* __restrict__ out,
                         int c_dim, int n_tokens) -> void
{
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c0 >= c_dim)
        return;
    const int t0 = blockIdx.y * 64;
    const int t1 = min(n_tokens, t0 + 64);
    float4 wt[4];
    float h0[4], h1[4], h2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wt[j] = __ldg(reinterpret_cast<const float4*>(w + (size_t) (c0 + j) * 4));
    if (t0 == 0)
    {
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float* hc = hist + (size_t) (c0 + j) * 3;
            h0[j] = hc[0];
            h1[j] = hc[1];
            h2[j] = hc[2];
        }
    }
    else
    {
        auto load4 = [&](int t, float (&dst)[4])
        {
            const uint2 r = __ldg(reinterpret_cast<const uint2*>(
                qkv + (size_t) t * c_dim + c0));
            const float2 f0 =
                __half22float2(*reinterpret_cast<const __half2*>(&r.x));
            const float2 f1 =
                __half22float2(*reinterpret_cast<const __half2*>(&r.y));
            dst[0] = f0.x;
            dst[1] = f0.y;
            dst[2] = f1.x;
            dst[3] = f1.y;
        };
        load4(t0 - 3, h0);
        load4(t0 - 2, h1);
        load4(t0 - 1, h2);
    }
    for (int t = t0; t < t1; ++t)
    {
        const size_t idx = (size_t) t * c_dim + c0;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(qkv + idx));
        const float2 x01 =
            __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 x23 =
            __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float x[4] = {x01.x, x01.y, x23.x, x23.y};
        float y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float s = h0[j] * wt[j].x + h1[j] * wt[j].y + h2[j] * wt[j].z
                            + x[j] * wt[j].w;
            y[j] = s / (1.0f + __expf(-s));
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = x[j];
        }
        const __half2 o0 = __floats2half2_rn(y[0], y[1]);
        const __half2 o1 = __floats2half2_rn(y[2], y[3]);
        *reinterpret_cast<uint2*>(out + idx) =
            make_uint2(*reinterpret_cast<const u32*>(&o0),
                       *reinterpret_cast<const u32*>(&o1));
    }
}

__global__ fn __launch_bounds__(128)
k_conv_hist_update_f16(float* __restrict__ hist, const __half* __restrict__ qkv,
                       int c_dim, int n_tokens) -> void
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= c_dim)
        return;
    float* hc = hist + (size_t) c * 3;
    if (n_tokens >= 3)
    {
        hc[0] = __half2float(qkv[(size_t) (n_tokens - 3) * c_dim + c]);
        hc[1] = __half2float(qkv[(size_t) (n_tokens - 2) * c_dim + c]);
        hc[2] = __half2float(qkv[(size_t) (n_tokens - 1) * c_dim + c]);
    }
    else
    {
        float h0 = hc[0], h1 = hc[1], h2 = hc[2];
        for (int t = 0; t < n_tokens; ++t)
        {
            h0 = h1;
            h1 = h2;
            h2 = __half2float(qkv[(size_t) t * c_dim + c]);
        }
        hc[0] = h0;
        hc[1] = h1;
        hc[2] = h2;
    }
}

__global__ fn k_dequant_q4_0r_f16(const u8* __restrict__ w, int row0, int rows,
                                  int n_in, int n_all,
                                  __half* __restrict__ out) -> void
{
    const size_t blk = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int n_blk = n_in >> 5;
    const size_t count = (size_t) rows * n_blk;
    if (blk >= count)
        return;
    const size_t gblk = (size_t) row0 * n_blk + blk;
    const size_t total = (size_t) n_all * n_blk;
    const uint4 q = reinterpret_cast<const uint4*>(w)[gblk];
    const float d =
        __half2float(reinterpret_cast<const __half*>(w + total * 16)[gblk]);
    const u32 words[4] = {q.x, q.y, q.z, q.w};
    __half2* o = reinterpret_cast<__half2*>(out + blk * 32);
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        const u32 word = words[k];
        const u32 lo = word & 0x0f0f0f0fu;
        const u32 hi = (word >> 4) & 0x0f0f0f0fu;
        o[2 * k] = __floats2half2_rn(d * ((int) (lo & 0xffu) - 8),
                                     d * ((int) ((lo >> 8) & 0xffu) - 8));
        o[2 * k + 1] = __floats2half2_rn(d * ((int) ((lo >> 16) & 0xffu) - 8),
                                         d * ((int) (lo >> 24) - 8));
        o[8 + 2 * k] = __floats2half2_rn(d * ((int) (hi & 0xffu) - 8),
                                         d * ((int) ((hi >> 8) & 0xffu) - 8));
        o[8 + 2 * k + 1] =
            __floats2half2_rn(d * ((int) ((hi >> 16) & 0xffu) - 8),
                              d * ((int) (hi >> 24) - 8));
    }
}

__global__ fn k_f32_to_f16(const float* __restrict__ src,
                           __half* __restrict__ dst, size_t n) -> void
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2half_rn(src[i]);
}

template <int kv_mode>
__device__ __forceinline__ fn kv_load8(const u8* row, int ch, int kv_dim,
                                       float* out) -> void
{
    if constexpr (kv_mode == 2)
    {
        const u32 w = __ldg(reinterpret_cast<const u32*>(row + (ch >> 1)));
        const float d = __half2float(
            __ldg(reinterpret_cast<const __half*>(row + (kv_dim >> 1))
                  + (ch >> 5)));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = (float) ((int) ((w >> (4 * j)) & 0xfu) - 8) * d;
        return;
    }
    if constexpr (kv_mode == 1)
    {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row + ch));
        const i8* q = reinterpret_cast<const i8*>(&raw);
        const float d = __half2float(
            __ldg(reinterpret_cast<const __half*>(row + kv_dim) + (ch >> 5)));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = q[j] * d;
        return;
    }
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + 2 * ch));
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

template <int kv_mode, int grp>
__global__ fn __launch_bounds__(hd_dim)
k_attn_partial(const float* __restrict__ q, const u8* __restrict__ k_cache,
               const u8* __restrict__ v_cache, const i32* __restrict__ pos,
               float* __restrict__ part, int n_head, int n_head_kv,
               int n_chunks, float scale, size_t row) -> void
{
    const int t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z,
              tid = threadIdx.x;
    const int first = chunk * attn_chunk;
    const int n = min(attn_chunk, pos[t] + 1 - first);
    if (n <= 0)
        return;
    const int kv_dim = n_head_kv * hd_dim;
    __shared__ float qs[grp][hd_dim];
    __shared__ float w[grp][attn_chunk];
    __shared__ float stat[grp][2];
    __shared__ float red[attn_warps][32 * 9];
#pragma unroll
    for (int g = 0; g < grp; ++g)
        qs[g][tid] =
            q[((size_t) t * n_head + kvh * grp + g) * hd_dim + tid] * scale;
    __syncthreads();

    const int lane = tid & 31, warp = tid >> 5;
    for (int c = warp; c < n; c += attn_warps)
    {
        float kf[8];
        kv_load8<kv_mode>(k_cache + (size_t) (first + c) * row,
                          kvh * hd_dim + lane * 8, kv_dim, kf);
#pragma unroll
        for (int g = 0; g < grp; ++g)
        {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s += qs[g][lane * 8 + j] * kf[j];
            s = wsum(s);
            if (lane == 0)
                w[g][c] = s;
        }
    }
    __syncthreads();

    if (warp < grp)
    {
        float m = -FLT_MAX;
        for (int c = lane; c < n; c += 32)
            m = fmaxf(m, w[warp][c]);
        m = wmax(m);
        float l = 0.0f;
        for (int c = lane; c < n; c += 32)
        {
            const float e = __expf(w[warp][c] - m);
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

    float acc[grp][8] = {};
    for (int c = warp; c < n; c += attn_warps)
    {
        float vf[8];
        kv_load8<kv_mode>(v_cache + (size_t) (first + c) * row,
                          kvh * hd_dim + lane * 8, kv_dim, vf);
#pragma unroll
        for (int g = 0; g < grp; ++g)
        {
            const float e = w[g][c];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[g][j] += e * vf[j];
        }
    }
#pragma unroll
    for (int g = 0; g < grp; ++g)
    {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            red[warp][9 * lane + j] = acc[g][j];
        __syncthreads();
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < attn_warps; ++k)
            sum += red[k][9 * (tid >> 3) + (tid & 7)];
        float* out =
            part + (((size_t) t * n_head + kvh * grp + g) * n_chunks + chunk)
                       * attn_part;
        out[2 + tid] = sum;
        if (tid == 0)
        {
            out[0] = stat[g][0];
            out[1] = stat[g][1];
        }
        __syncthreads();
    }
}

__global__ fn __launch_bounds__(hd_dim)
k_attn_combine(const float* __restrict__ part, const i32* __restrict__ pos,
               float* __restrict__ out, int n_head, int n_chunks) -> void
{
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int used = (pos[t] + attn_chunk) / attn_chunk;
    const float* p = part + ((size_t) t * n_head + h) * n_chunks * attn_part;
    float m = -FLT_MAX;
    for (int c = 0; c < used; ++c)
        m = fmaxf(m, p[(size_t) c * attn_part]);
    float l = 0.0f, a = 0.0f;
    for (int c = 0; c < used; ++c)
    {
        const float* pc = p + (size_t) c * attn_part;
        const float s = __expf(pc[0] - m);
        l += s * pc[1];
        a += s * pc[2 + tid];
    }
    out[((size_t) t * n_head + h) * hd_dim + tid] = a / l;
}

cx size_t fa_smem_64x32 = (64 * 256 + 32 * 256) * sizeof(__half);

template <int kv_mode>
__global__ fn __launch_bounds__(128, 2)
k_flash_attn_prefill(const float* __restrict__ q,
                     const u8* __restrict__ k_cache,
                     const u8* __restrict__ v_cache, int first,
                     int n_tokens, int n_head, int n_head_kv, size_t kv_row,
                     float scale, float* __restrict__ out) -> void
{
    cx int br = 64;
    cx int bc = 32;
    extern __shared__ __align__(16) u8 fa_raw[];
    __half (*sm_q)[256] = reinterpret_cast<__half (*)[256]>(fa_raw);
    __half (*sm_kv)[256] =
        reinterpret_cast<__half (*)[256]>(fa_raw + br * 256 * 2);

    const int q_blk = ((int) gridDim.x - 1 - (int) blockIdx.x) * br;
    const int qh = blockIdx.y;
    const int kvh = qh / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * hd_dim;
    const int k_end = min(first + n_tokens, first + q_blk + br);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;

#pragma unroll
    for (int pass = 0; pass < 16; ++pass)
    {
        const int idx = tid + pass * 128;
        const int r = idx >> 5;
        const int c8 = idx & 31;
        const int c8_sw = c8 ^ (r & 7);
        const int gt = q_blk + r;
        if (gt < n_tokens)
        {
            const float4* src = reinterpret_cast<const float4*>(
                q + ((size_t) gt * n_head + qh) * hd_dim + c8 * 8);
            const float4 f0 = __ldg(src);
            const float4 f1 = __ldg(src + 1);
            const __half2 h0 = __floats2half2_rn(f0.x * scale, f0.y * scale);
            const __half2 h1 = __floats2half2_rn(f0.z * scale, f0.w * scale);
            const __half2 h2 = __floats2half2_rn(f1.x * scale, f1.y * scale);
            const __half2 h3 = __floats2half2_rn(f1.z * scale, f1.w * scale);
            *reinterpret_cast<uint4*>(&sm_q[r][c8_sw * 8]) =
                make_uint4(*reinterpret_cast<const u32*>(&h0),
                           *reinterpret_cast<const u32*>(&h1),
                           *reinterpret_cast<const u32*>(&h2),
                           *reinterpret_cast<const u32*>(&h3));
        }
        else
            *reinterpret_cast<uint4*>(&sm_q[r][c8_sw * 8]) =
                make_uint4(0, 0, 0, 0);
    }

    const __half2 h1152 = __float2half2_rn(1152.0f);
    const __half2 h1032 = __float2half2_rn(1032.0f);

    auto load_kv = [&](const u8* cache, int k0)
    {
#pragma unroll
        for (int pass = 0; pass < 8; ++pass)
        {
            const int idx = tid + pass * 128;
            const int r = idx >> 5;
            const int c8 = idx & 31;
            const int c8_sw = c8 ^ (r & 7);
            const int gk = k0 + r;
            if (gk < k_end)
            {
                const u8* rp = cache + (size_t) gk * kv_row;
                if constexpr (kv_mode == 0)
                    cp_async16(&sm_kv[r][c8_sw * 8],
                               reinterpret_cast<const __half*>(rp) + kvh * hd_dim
                                   + c8 * 8);
                else if constexpr (kv_mode == 1)
                {
                    const uint2 raw = __ldg(
                        reinterpret_cast<const uint2*>(rp + kvh * hd_dim) + c8);
                    const __half2 dh = __half2half2(__ldg(
                        reinterpret_cast<const __half*>(rp + kv_dim) + kvh * 8
                        + (c8 >> 2)));
                    const u32 w0 = raw.x ^ 0x80808080u;
                    const u32 w1 = raw.y ^ 0x80808080u;
                    const u32 p0 = __byte_perm(w0, 0x64646464u, 0x5140u);
                    const u32 p1 = __byte_perm(w0, 0x64646464u, 0x7362u);
                    const u32 p2 = __byte_perm(w1, 0x64646464u, 0x5140u);
                    const u32 p3 = __byte_perm(w1, 0x64646464u, 0x7362u);
                    const __half2 h0 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p0), h1152),
                        dh);
                    const __half2 h1 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p1), h1152),
                        dh);
                    const __half2 h2 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p2), h1152),
                        dh);
                    const __half2 h3 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p3), h1152),
                        dh);
                    *reinterpret_cast<uint4*>(&sm_kv[r][c8_sw * 8]) =
                        make_uint4(*reinterpret_cast<const u32*>(&h0),
                                   *reinterpret_cast<const u32*>(&h1),
                                   *reinterpret_cast<const u32*>(&h2),
                                   *reinterpret_cast<const u32*>(&h3));
                }
                else
                {
                    const u32 w = __ldg(
                        reinterpret_cast<const u32*>(rp + kvh * (hd_dim >> 1))
                        + c8);
                    const __half2 dh = __half2half2(__ldg(
                        reinterpret_cast<const __half*>(rp + (kv_dim >> 1))
                        + kvh * 8 + (c8 >> 2)));
                    const u32 lo4 = w & 0x0f0f0f0fu;
                    const u32 hi4 = (w >> 4) & 0x0f0f0f0fu;
                    const u32 t01 = __byte_perm(lo4, hi4, 0x5140u);
                    const u32 t45 = __byte_perm(lo4, hi4, 0x7362u);
                    const u32 p0 = __byte_perm(t01, 0x64646464u, 0x5140u);
                    const u32 p1 = __byte_perm(t01, 0x64646464u, 0x7362u);
                    const u32 p2 = __byte_perm(t45, 0x64646464u, 0x5140u);
                    const u32 p3 = __byte_perm(t45, 0x64646464u, 0x7362u);
                    const __half2 h0 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p0), h1032),
                        dh);
                    const __half2 h1 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p1), h1032),
                        dh);
                    const __half2 h2 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p2), h1032),
                        dh);
                    const __half2 h3 = __hmul2(
                        __hsub2(*reinterpret_cast<const __half2*>(&p3), h1032),
                        dh);
                    *reinterpret_cast<uint4*>(&sm_kv[r][c8_sw * 8]) =
                        make_uint4(*reinterpret_cast<const u32*>(&h0),
                                   *reinterpret_cast<const u32*>(&h1),
                                   *reinterpret_cast<const u32*>(&h2),
                                   *reinterpret_cast<const u32*>(&h3));
                }
            }
            else
                *reinterpret_cast<uint4*>(&sm_kv[r][c8_sw * 8]) =
                    make_uint4(0, 0, 0, 0);
        }
        if constexpr (kv_mode == 0)
            cp_commit();
    };

    if (k_end > 0)
        load_kv(k_cache, 0);

    float acc[32][4] = {};
    float m_row[2] = {-FLT_MAX, -FLT_MAX};
    float l_row[2] = {0.0f, 0.0f};

    const int qa_row = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int qa_c8_bit = lane >> 4;
    const int kb_r0 = 8 * (lane >> 4) + (lane & 7);
    const int kb_c8_bit = (lane >> 3) & 1;
    const int vb_r0 = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int vb_c8_bit = lane >> 4;

    for (int k0 = 0; k0 < k_end; k0 += bc)
    {
        if constexpr (kv_mode == 0)
            cp_wait<0>();
        __syncthreads();

        float s_tile[4][4] = {};
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
        {
            u32 af[4], bf0[4], bf1[4];
            ldmatrix_x4(af,
                        &sm_q[qa_row][((kk * 2 + qa_c8_bit) ^ (qa_row & 7)) * 8]);
            const int kc8 = (kk * 2 + kb_c8_bit) ^ (lane & 7);
            ldmatrix_x4(bf0, &sm_kv[kb_r0][kc8 * 8]);
            ldmatrix_x4(bf1, &sm_kv[16 + kb_r0][kc8 * 8]);
            mma_m16n8k16_f16_f32(s_tile[0], af, bf0[0], bf0[1]);
            mma_m16n8k16_f16_f32(s_tile[1], af, bf0[2], bf0[3]);
            mma_m16n8k16_f16_f32(s_tile[2], af, bf1[0], bf1[1]);
            mma_m16n8k16_f16_f32(s_tile[3], af, bf1[2], bf1[3]);
        }
        __syncthreads();
        load_kv(v_cache, k0);

        const bool full_valid = (k0 + bc <= first + q_blk);
        u32 pf0[4], pf1[4];
#pragma unroll
        for (int sr = 0; sr < 2; ++sr)
        {
            const int r_loc = warp * 16 + gid + 8 * sr;
            const int qp = first + q_blk + r_loc;
            float sc[8];
            float rmax = -FLT_MAX;
            if (full_valid)
            {
#pragma unroll
                for (int jn = 0; jn < 4; ++jn)
                {
                    const float x0 = s_tile[jn][2 * sr];
                    const float x1 = s_tile[jn][2 * sr + 1];
                    sc[2 * jn] = x0;
                    sc[2 * jn + 1] = x1;
                    rmax = fmaxf(rmax, fmaxf(x0, x1));
                }
            }
            else
            {
#pragma unroll
                for (int jn = 0; jn < 4; ++jn)
                {
                    const int c0 = 8 * jn + 2 * lid;
                    const float v0 =
                        (k0 + c0 <= qp) ? s_tile[jn][2 * sr] : -FLT_MAX;
                    const float v1 =
                        (k0 + c0 + 1 <= qp) ? s_tile[jn][2 * sr + 1] : -FLT_MAX;
                    sc[2 * jn] = v0;
                    sc[2 * jn + 1] = v1;
                    rmax = fmaxf(rmax, fmaxf(v0, v1));
                }
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

            const float m_old = m_row[sr];
            const float m_new = fmaxf(m_old, rmax);
            if (m_new > m_old && m_old > -FLT_MAX)
            {
                const float alpha = expf(m_old - m_new);
                l_row[sr] *= alpha;
#pragma unroll
                for (int id = 0; id < 32; ++id)
                {
                    acc[id][2 * sr] *= alpha;
                    acc[id][2 * sr + 1] *= alpha;
                }
            }
            float psum = 0.0f;
            if (full_valid)
            {
                auto pack2 = [&](float a, float b) -> u32
                {
                    const float p0 = expf(a - m_new);
                    const float p1 = expf(b - m_new);
                    psum += p0 + p1;
                    const __half2 ph = __floats2half2_rn(p0, p1);
                    return *reinterpret_cast<const u32*>(&ph);
                };
                pf0[sr] = pack2(sc[0], sc[1]);
                pf0[2 + sr] = pack2(sc[2], sc[3]);
                pf1[sr] = pack2(sc[4], sc[5]);
                pf1[2 + sr] = pack2(sc[6], sc[7]);
            }
            else
            {
                auto pack2m = [&](int jn, float a, float b) -> u32
                {
                    const int c0 = 8 * jn + 2 * lid;
                    const float p0 = (k0 + c0 <= qp && m_new > -FLT_MAX)
                                         ? expf(a - m_new)
                                         : 0.0f;
                    const float p1 = (k0 + c0 + 1 <= qp && m_new > -FLT_MAX)
                                         ? expf(b - m_new)
                                         : 0.0f;
                    psum += p0 + p1;
                    const __half2 ph = __floats2half2_rn(p0, p1);
                    return *reinterpret_cast<const u32*>(&ph);
                };
                pf0[sr] = pack2m(0, sc[0], sc[1]);
                pf0[2 + sr] = pack2m(1, sc[2], sc[3]);
                pf1[sr] = pack2m(2, sc[4], sc[5]);
                pf1[2 + sr] = pack2m(3, sc[6], sc[7]);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            l_row[sr] += psum;
            m_row[sr] = m_new;
        }
        if constexpr (kv_mode == 0)
            cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int id = 0; id < 16; ++id)
        {
            const int vc8 = (id * 2 + vb_c8_bit) ^ (lane & 7);
            u32 vf0[4], vf1[4];
            ldmatrix_x4_tr(vf0, &sm_kv[vb_r0][vc8 * 8]);
            ldmatrix_x4_tr(vf1, &sm_kv[16 + vb_r0][vc8 * 8]);
            mma_m16n8k16_f16_f32(acc[2 * id], pf0, vf0[0], vf0[1]);
            mma_m16n8k16_f16_f32(acc[2 * id + 1], pf0, vf0[2], vf0[3]);
            mma_m16n8k16_f16_f32(acc[2 * id], pf1, vf1[0], vf1[1]);
            mma_m16n8k16_f16_f32(acc[2 * id + 1], pf1, vf1[2], vf1[3]);
        }
        __syncthreads();
        if (k0 + bc < k_end)
            load_kv(k_cache, k0 + bc);
    }

    const int r0 = q_blk + warp * 16 + gid, r1 = r0 + 8;
    const float inv0 = l_row[0] > 0.0f ? 1.0f / l_row[0] : 0.0f;
    const float inv1 = l_row[1] > 0.0f ? 1.0f / l_row[1] : 0.0f;
#pragma unroll
    for (int id = 0; id < 32; ++id)
    {
        const int c0 = 8 * id + 2 * lid, c1 = c0 + 1;
        if (r0 < n_tokens)
        {
            float* dst = out + ((size_t) r0 * n_head + qh) * hd_dim;
            dst[c0] = acc[id][0] * inv0;
            dst[c1] = acc[id][1] * inv0;
        }
        if (r1 < n_tokens)
        {
            float* dst = out + ((size_t) r1 * n_head + qh) * hd_dim;
            dst[c0] = acc[id][2] * inv1;
            dst[c1] = acc[id][3] * inv1;
        }
    }
}

il fn f16_to_f32(u16 h) -> float
{
    const u32 s = (u32) (h & 0x8000u) << 16;
    const u32 e = (h >> 10) & 0x1fu;
    const u32 m = h & 0x03ffu;
    u32 bits;
    if (e == 0)
    {
        if (m == 0)
            bits = s;
        else
        {
            u32 mm = m;
            int ee = -14;
            while ((mm & 0x0400u) == 0)
            {
                mm <<= 1;
                --ee;
            }
            bits = s | ((u32) (ee + 127) << 23) | ((mm & 0x03ffu) << 13);
        }
    }
    else if (e == 31)
        bits = s | 0x7f800000u | (m << 13);
    else
        bits = s | ((e + 112u) << 23) | (m << 13);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

il fn t128_src_row_bytes(int ggml_type, int n_in) -> size_t
{
    if (ggml_type == ty_ptq1_0)
        return (size_t) (n_in / 128) * 28;
    if (ggml_type == ty_pq2_0)
        return (size_t) (n_in / 128) * 34;
    return (size_t) (n_in / 64) * 18;
}

il fn t128_blk_scale(int ggml_type, const u8* row, int kb) -> float
{
    u16 d_bits = 0;
    if (ggml_type == ty_ptq1_0)
        std::memcpy(&d_bits, row + (size_t) kb * 28 + 26, 2);
    else if (ggml_type == ty_pq2_0)
        std::memcpy(&d_bits, row + (size_t) kb * 34, 2);
    else
        std::memcpy(&d_bits, row + (size_t) (2 * kb) * 18, 2);
    return f16_to_f32(d_bits);
}

fn repack_t128_strip(int ggml_type, const u8* const row_ptrs[16], int n_blk128,
                     u32* strip_dst, float* row_scale_dst) -> void
{
    cx u8 pow3[5] = {1, 3, 9, 27, 81};
    float inv_rs[16];
    for (int r = 0; r < 16; ++r)
    {
        float rmax = 0.0f;
        for (int kb = 0; kb < n_blk128; ++kb)
            rmax = std::max(rmax, std::fabs(t128_blk_scale(ggml_type,
                                                           row_ptrs[r], kb)));
        row_scale_dst[r] = rmax * (1.0f / 127.0f);
        inv_rs[r] = rmax > 0.0f ? 127.0f / rmax : 0.0f;
    }

    for (int kb = 0; kb < n_blk128; ++kb)
    {
        u32* tile_dst = strip_dst + (size_t) kb * t128_u32;
        u8 w[16][128];
        u8* qd_dst = reinterpret_cast<u8*>(tile_dst + 128);
        for (int r = 0; r < 16; ++r)
        {
            const float sc = t128_blk_scale(ggml_type, row_ptrs[r], kb);
            const bool neg = sc < 0.0f;
            const int qv = (int) std::lround(std::fabs(sc) * inv_rs[r]);
            qd_dst[r] = (u8) std::clamp(qv, 0, 127);
            if (ggml_type == ty_ptq1_0)
            {
                const u8* b = row_ptrs[r] + (size_t) kb * 28;
                for (int m = 0; m < 16; ++m)
                    for (int n = 0; n < 5; ++n)
                        w[r][n * 16 + m] = (u8) (((u16) (u8) (b[m] * pow3[n])
                                                  * 3u)
                                                 >> 8);
                for (int m = 0; m < 8; ++m)
                    for (int n = 0; n < 5; ++n)
                        w[r][80 + n * 8 + m] =
                            (u8) (((u16) (u8) (b[16 + m] * pow3[n]) * 3u) >> 8);
                for (int h = 0; h < 2; ++h)
                    for (int n = 0; n < 4; ++n)
                        w[r][120 + n * 2 + h] =
                            (u8) (((u16) (u8) (b[24 + h] * pow3[n]) * 3u) >> 8);
            }
            else if (ggml_type == ty_pq2_0)
            {
                const u8* qs = row_ptrs[r] + (size_t) kb * 34 + 2;
                for (int e = 0; e < 128; ++e)
                    w[r][e] = (u8) ((qs[e >> 2] >> ((e & 3) * 2)) & 3u);
            }
            else
            {
                const u8* b0 = row_ptrs[r] + (size_t) (2 * kb) * 18;
                const u8* b1 = b0 + 18;
                for (int e = 0; e < 64; ++e)
                {
                    w[r][e] = (u8) ((b0[2 + (e >> 2)] >> ((e & 3) * 2)) & 3u);
                    w[r][64 + e] =
                        (u8) ((b1[2 + (e >> 2)] >> ((e & 3) * 2)) & 3u);
                }
            }
            if (neg)
                for (int e = 0; e < 128; ++e)
                    w[r][e] = (u8) (2u - w[r][e]);
        }
        for (int lane = 0; lane < 32; ++lane)
        {
            const int gid = lane >> 2, lid = lane & 3;
            for (int s = 0; s < 4; ++s)
            {
                const int k0 = 32 * s + 4 * lid;
                u32 p = 0;
                for (int b = 0; b < 4; ++b)
                {
                    p |= ((u32) w[gid][k0 + b]) << (4 * b);
                    p |= ((u32) w[gid + 8][k0 + b]) << (4 * b + 2);
                    p |= ((u32) w[gid][k0 + 16 + b]) << (16 + 4 * b);
                    p |= ((u32) w[gid + 8][k0 + 16 + b]) << (16 + 4 * b + 2);
                }
                tile_dst[lane * 4 + s] = p;
            }
        }
    }
}

fn repack_q4_0_rows(const u8* src, int n_blk, int r0, int r1, int dst_r0,
                    int n_out_all, u8* dst) -> void
{
    const size_t total_blk = (size_t) n_out_all * n_blk;
    u8* qs = dst;
    u16* dd = reinterpret_cast<u16*>(dst + total_blk * 16);
    for (int r = r0; r < r1; ++r)
    {
        for (int b = 0; b < n_blk; ++b)
        {
            const size_t si = (size_t) r * n_blk + b;
            const size_t di = (size_t) (dst_r0 + r) * n_blk + b;
            const u8* sb = src + si * 18;
            u16 d_bits = 0;
            std::memcpy(&d_bits, sb, 2);
            dd[di] = d_bits;
            std::memcpy(qs + di * 16, sb + 2, 16);
        }
    }
}

template <int nc>
fn launch_t128_imma(const void* w, qwen35_prefill_act a, float* y0, int n0,
                    float* y1, int n1, float* y2, int n_in, int n_out,
                    cudaStream_t s) -> void
{
    const int n_strips = n_out >> 4;
    k_gemv_t128_imma<nc, 4><<<(unsigned) n_strips, 128, 0, s>>>(
        static_cast<const u8*>(w), a.q, a.d, y0, n0, y1, n1, y2, n_in, n_out);
}

template <int nc>
fn launch_q4_0r(const void* w, DenseAct a, float* y0, int n0, float* y1, int n1,
                float* y2, int n_in, int n_out, cudaStream_t s) -> void
{
    k_gemv_q4_0r<nc><<<(n_out + gemv_warps - 1) / gemv_warps, gemv_warps * 32,
                       0, s>>>(static_cast<const u8*>(w), a, y0, n0, y1, n1, y2,
                               n_in, n_out);
}

template <int nc>
fn launch_ab_f16(const void* w, const float* x, float* alpha, float* beta,
                 int n_in, int nv, cudaStream_t s) -> void
{
    k_gemv_ab_f16<nc, 4><<<(unsigned) (2 * nv), 128, 0, s>>>(
        static_cast<const __half*>(w), x, alpha, beta, n_in, nv);
}

}
}

#include "qwen35_gdn_tc.cuh"

namespace litor::kernels
{

fn qwen35_repacked_bytes(int ggml_type, int n_in, int n_out) -> size_t
{
    if (ggml_type == ty_q4_0 && n_in % 32 == 0)
        return (size_t) n_out * (n_in / 32) * 18;
    return 0;
}

fn qwen35_repack(int ggml_type, const void* src, int n_in, int n_out,
                 void* dst) -> void
{
    if (ggml_type != ty_q4_0 || n_in % 32 != 0)
        throw std::invalid_argument("qwen35_repack: unsupported type");
    const void* srcs[1] = {src};
    const int n_outs[1] = {n_out};
    qwen35_repack_q4_concat(srcs, n_outs, 1, n_in, dst);
}

fn qwen35_repack_q4_concat(const void* const* srcs, const int* n_outs,
                           int n_parts, int n_in, void* dst) -> void
{
    int total_out = 0;
    for (int p = 0; p < n_parts; ++p)
        total_out += n_outs[p];
    const int n_blk = n_in / 32;
    const int nt = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u,
                                    8u);
    auto* d = static_cast<u8*>(dst);
    int dst_r0 = 0;
    for (int p = 0; p < n_parts; ++p)
    {
        const auto* s = static_cast<const u8*>(srcs[p]);
        const int nr = n_outs[p];
        std::vector<std::thread> pool;
        const int per = (nr + nt - 1) / nt;
        for (int r0 = 0; r0 < nr; r0 += per)
            pool.emplace_back([=] {
                repack_q4_0_rows(s, n_blk, r0, std::min(nr, r0 + per), dst_r0,
                                 total_out, d);
            });
        for (auto& th : pool)
            th.join();
        dst_r0 += nr;
    }
}

fn qwen35_q2_is_t128(const void* src, int n_in, int n_out) -> bool
{
    if (n_in % 128 != 0 || n_out % 16 != 0)
        return false;
    const auto* s = static_cast<const u8*>(src);
    const int n_blk64 = n_in / 64;
    const int n_blk128 = n_in / 128;
    const int nt = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u,
                                    8u);
    std::atomic<bool> ok{true};
    std::vector<std::thread> pool;
    const int per = (n_out + nt - 1) / nt;
    for (int r0 = 0; r0 < n_out; r0 += per)
    {
        const int r1 = std::min(n_out, r0 + per);
        pool.emplace_back([&, r0, r1]
        {
            for (int r = r0; r < r1 && ok.load(std::memory_order_relaxed); ++r)
            {
                const u8* row = s + (size_t) r * n_blk64 * 18;
                for (int g = 0; g < n_blk128; ++g)
                {
                    const u8* b0 = row + (size_t) (2 * g) * 18;
                    const u8* b1 = b0 + 18;
                    if (b0[0] != b1[0] || b0[1] != b1[1] || (b0[1] & 0x80u))
                    {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    for (int k = 0; k < 16; ++k)
                    {
                        const u8 x0 = b0[2 + k], x1 = b1[2 + k];
                        if (((x0 & (x0 >> 1)) & 0x55u)
                            || ((x1 & (x1 >> 1)) & 0x55u))
                        {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
    }
    for (auto& th : pool)
        th.join();
    return ok.load();
}

fn qwen35_is_t128(int ggml_type, const void* src, int n_in, int n_out) -> bool
{
    if (n_in % 128 != 0 || n_out % 16 != 0)
        return false;
    if (ggml_type == ty_ptq1_0)
        return true;
    if (ggml_type == ty_q2_0)
        return qwen35_q2_is_t128(src, n_in, n_out);
    if (ggml_type != ty_pq2_0)
        return false;
    const auto* s = static_cast<const u8*>(src);
    const int n_blk128 = n_in / 128;
    const int nt = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u,
                                    8u);
    std::atomic<bool> ok{true};
    std::vector<std::thread> pool;
    const int per = (n_out + nt - 1) / nt;
    for (int r0 = 0; r0 < n_out; r0 += per)
    {
        const int r1 = std::min(n_out, r0 + per);
        pool.emplace_back([&, r0, r1]
        {
            for (int r = r0; r < r1 && ok.load(std::memory_order_relaxed); ++r)
            {
                const u8* row = s + (size_t) r * n_blk128 * 34;
                for (int g = 0; g < n_blk128; ++g)
                {
                    const u8* b = row + (size_t) g * 34 + 2;
                    for (int k = 0; k < 32; ++k)
                        if ((b[k] & (b[k] >> 1)) & 0x55u)
                        {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                }
            }
        });
    }
    for (auto& th : pool)
        th.join();
    return ok.load();
}

fn qwen35_t128_bytes(int n_in, int n_out) -> size_t
{
    if (n_in % 128 != 0 || n_out % 16 != 0)
        return 0;
    return (size_t) (n_out / 16) * (n_in / 128) * t128_bytes
           + (size_t) n_out * sizeof(float);
}

fn qwen35_repack_t128(const void* src, int n_in, int n_out, void* dst) -> void
{
    const void* srcs[1] = {src};
    const int n_outs[1] = {n_out};
    qwen35_repack_t128_concat(srcs, n_outs, 1, n_in, dst, ty_q2_0);
}

fn qwen35_repack_t128_concat(const void* const* srcs, const int* n_outs,
                             int n_parts, int n_in, void* dst,
                             int ggml_type) -> void
{
    int total_out = 0;
    for (int p = 0; p < n_parts; ++p)
        total_out += n_outs[p];
    const int n_blk128 = n_in / 128;
    const size_t row_bytes = t128_src_row_bytes(ggml_type, n_in);
    std::vector<const u8*> all_rows((size_t) total_out);
    int idx = 0;
    for (int p = 0; p < n_parts; ++p)
    {
        const auto* base = static_cast<const u8*>(srcs[p]);
        for (int r = 0; r < n_outs[p]; ++r)
            all_rows[idx++] = base + (size_t) r * row_bytes;
    }
    const int n_strips = total_out / 16;
    const int nt = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u,
                                    8u);
    auto* d = static_cast<u32*>(dst);
    auto* rs_all = reinterpret_cast<float*>(
        static_cast<u8*>(dst) + (size_t) n_strips * n_blk128 * t128_bytes);
    std::vector<std::thread> pool;
    const int per = (n_strips + nt - 1) / nt;
    for (int s0 = 0; s0 < n_strips; s0 += per)
    {
        const int s1 = std::min(n_strips, s0 + per);
        pool.emplace_back([&, s0, s1]
        {
            for (int st = s0; st < s1; ++st)
                repack_t128_strip(ggml_type, all_rows.data() + st * 16,
                                  n_blk128,
                                  d + (size_t) st * n_blk128 * t128_u32,
                                  rs_all + (size_t) st * 16);
        });
    }
    for (auto& th : pool)
        th.join();
}

fn qwen35_repack_t128_rows(const void* src, int n_in, const int32_t* rows,
                           int n_rows, void* dst, int ggml_type) -> void
{
    const int n_blk128 = n_in / 128;
    const size_t row_bytes = t128_src_row_bytes(ggml_type, n_in);
    const auto* base = static_cast<const u8*>(src);
    std::vector<const u8*> ptrs((size_t) n_rows);
    for (int i = 0; i < n_rows; ++i)
        ptrs[i] = base + (size_t) rows[i] * row_bytes;
    const int n_strips = n_rows / 16;
    const int nt = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u,
                                    8u);
    auto* d = static_cast<u32*>(dst);
    auto* rs_all = reinterpret_cast<float*>(
        static_cast<u8*>(dst) + (size_t) n_strips * n_blk128 * t128_bytes);
    std::vector<std::thread> pool;
    const int per = (n_strips + nt - 1) / nt;
    for (int s0 = 0; s0 < n_strips; s0 += per)
    {
        const int s1 = std::min(n_strips, s0 + per);
        pool.emplace_back([&, s0, s1]
        {
            for (int st = s0; st < s1; ++st)
                repack_t128_strip(ggml_type, ptrs.data() + st * 16, n_blk128,
                                  d + (size_t) st * n_blk128 * t128_u32,
                                  rs_all + (size_t) st * 16);
        });
    }
    for (auto& th : pool)
        th.join();
}

fn qwen35_rms_norm(const float* x, const float* gamma, float* out, int n_cols,
                   int n_rows, float eps, void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    k_rms_norm<256><<<(unsigned) n_rows, 256, 0, s>>>(x, gamma, out, n_cols,
                                                      eps);
    check_cu("qwen35_rms_norm");
}

fn qwen35_add_rms_norm(float* x, const float* a, const float* gamma, float* out,
                       int n_cols, int n_rows, float eps, void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    k_add_rms_norm<256, false><<<(unsigned) n_rows, 256, 0, s>>>(x, a, gamma,
                                                                 out, n_cols,
                                                                 eps);
    check_cu("qwen35_add_rms_norm");
}

fn qwen35_add_rms_norm_f16(float* x, const void* a_f16, const float* gamma,
                           float* out, int n_cols, int n_rows, float eps,
                           void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    k_add_rms_norm<256, true><<<(unsigned) n_rows, 256, 0, s>>>(
        x, a_f16, gamma, out, n_cols, eps);
    check_cu("qwen35_add_rms_norm_f16");
}

template <bool io_f16>
il fn launch_add_rms_hadamard(float* x, const void* a, const float* gamma,
                              const float* signs, void* xn_opt,
                              qwen35_prefill_act act, int n_embd, int n_tokens,
                              float eps, cudaStream_t s) -> void
{
    if (n_embd == 5120)
    {
        if (a && xn_opt)
            k_add_rms_norm_hadamard_quant<true, true, io_f16, 5>
                <<<(unsigned) n_tokens, 256, 0, s>>>(x, a, gamma, signs, xn_opt,
                                                     act, eps);
        else if (a && !xn_opt)
            k_add_rms_norm_hadamard_quant<true, false, io_f16, 5>
                <<<(unsigned) n_tokens, 256, 0, s>>>(x, a, gamma, signs, xn_opt,
                                                     act, eps);
        else if (!a && xn_opt)
            k_add_rms_norm_hadamard_quant<false, true, io_f16, 5>
                <<<(unsigned) n_tokens, 256, 0, s>>>(x, a, gamma, signs, xn_opt,
                                                     act, eps);
        else
            k_add_rms_norm_hadamard_quant<false, false, io_f16, 5>
                <<<(unsigned) n_tokens, 256, 0, s>>>(x, a, gamma, signs, xn_opt,
                                                     act, eps);
        return;
    }
    if constexpr (!io_f16)
    {
        auto* xf = static_cast<float*>(xn_opt);
        if (a)
            qwen35_add_rms_norm(x, static_cast<const float*>(a), gamma, xf,
                                n_embd, n_tokens, eps, s);
        else
            qwen35_rms_norm(x, gamma, xf, n_embd, n_tokens, eps, s);
        qwen35_hadamard_quant_q128(xf, signs, 0, 0, 0, act, n_embd, n_tokens, s);
    }
}

fn qwen35_add_rms_norm_hadamard_quant(float* x, const float* a,
                                      const float* gamma, const float* signs,
                                      float* xn_opt, qwen35_prefill_act act,
                                      int n_embd, int n_tokens, float eps,
                                      void* stream) -> void
{
    launch_add_rms_hadamard<false>(x, a, gamma, signs, xn_opt, act, n_embd,
                                   n_tokens, eps,
                                   static_cast<cudaStream_t>(stream));
    check_cu("qwen35_add_rms_norm_hadamard_quant");
}

fn qwen35_add_rms_norm_hadamard_quant_f16(float* x, const void* a_f16,
                                          const float* gamma,
                                          const float* signs, void* xn_f16_opt,
                                          qwen35_prefill_act act, int n_embd,
                                          int n_tokens, float eps,
                                          void* stream) -> void
{
    launch_add_rms_hadamard<true>(x, a_f16, gamma, signs, xn_f16_opt, act,
                                  n_embd, n_tokens, eps,
                                  static_cast<cudaStream_t>(stream));
    check_cu("qwen35_add_rms_norm_hadamard_quant_f16");
}

fn qwen35_rope(float* x, int rows, int head_dim, int n_rot, float rope_base,
               const int32_t* pos, void* stream) -> void
{
    const float log2_theta_scale = -2.0f * std::log2(rope_base) / (float) n_rot;
    const int pairs = n_rot / 2;
    const dim3 grid((unsigned) ((pairs + 31) / 32), (unsigned) rows);
    k_rope<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        x, rows, head_dim, n_rot, log2_theta_scale, pos);
    check_cu("qwen35_rope");
}

fn qwen35_kv_row_bytes(int kv_dim, int kv_mode) -> size_t
{
    if (kv_mode == 2)
        return (size_t) (kv_dim >> 1) + (size_t) (kv_dim >> 5) * sizeof(__half);
    return dense_kv_row_bytes(kv_dim, kv_mode != 0);
}

template <bool in_f16>
il fn launch_attn_prep_append(const void* q_full, const void* k_in,
                              const void* v_in, const float* q_norm,
                              const float* k_norm, float* q_out, void* k_cache,
                              void* v_cache, const int32_t* pos, int n_tokens,
                              int n_head, int n_head_kv, int head_dim,
                              int n_rot, float eps, float rope_base,
                              int kv_mode, cudaStream_t s,
                              int kv_ring_mask = 0) -> void
{
    const float log2_theta_scale = -2.0f * std::log2(rope_base) / (float) n_rot;
    const size_t kv_row = qwen35_kv_row_bytes(n_head_kv * head_dim, kv_mode);
    const dim3 grid((unsigned) ((q_out ? n_head : 0) + 2 * n_head_kv),
                    (unsigned) n_tokens);
    auto* kc = static_cast<u8*>(k_cache);
    auto* vc = static_cast<u8*>(v_cache);
    if (kv_mode == 2)
        k_attn_prep_append<2, in_f16><<<grid, hd_dim, 0, s>>>(
            q_full, k_in, v_in, q_norm, k_norm, q_out, kc, vc, pos, n_head,
            n_head_kv, n_rot, eps, log2_theta_scale, kv_row, kv_ring_mask);
    else if (kv_mode == 1)
        k_attn_prep_append<1, in_f16><<<grid, hd_dim, 0, s>>>(
            q_full, k_in, v_in, q_norm, k_norm, q_out, kc, vc, pos, n_head,
            n_head_kv, n_rot, eps, log2_theta_scale, kv_row, kv_ring_mask);
    else
        k_attn_prep_append<0, in_f16><<<grid, hd_dim, 0, s>>>(
            q_full, k_in, v_in, q_norm, k_norm, q_out, kc, vc, pos, n_head,
            n_head_kv, n_rot, eps, log2_theta_scale, kv_row, kv_ring_mask);
}

fn qwen35_attn_prep_append_kv(const float* q_full, const float* k_in,
                              const float* v_in, const float* q_norm,
                              const float* k_norm, float* q_out, void* k_cache,
                              void* v_cache, const int32_t* pos, int n_tokens,
                              int n_head, int n_head_kv, int head_dim,
                              int n_rot, float eps, float rope_base,
                              int kv_mode, void* stream,
                              int kv_ring_mask) -> void
{
    launch_attn_prep_append<false>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, k_cache, v_cache, pos,
        n_tokens, n_head, n_head_kv, head_dim, n_rot, eps, rope_base, kv_mode,
        static_cast<cudaStream_t>(stream), kv_ring_mask);
    check_cu("qwen35_attn_prep_append");
}

fn qwen35_attn_prep_append(const float* q_full, const float* k_in,
                           const float* v_in, const float* q_norm,
                           const float* k_norm, float* q_out, void* k_cache,
                           void* v_cache, const int32_t* pos, int n_tokens,
                           int n_head, int n_head_kv, int head_dim, int n_rot,
                           float eps, float rope_base, bool q8,
                           void* stream) -> void
{
    qwen35_attn_prep_append_kv(q_full, k_in, v_in, q_norm, k_norm, q_out,
                               k_cache, v_cache, pos, n_tokens, n_head,
                               n_head_kv, head_dim, n_rot, eps, rope_base,
                               q8 ? 1 : 0, stream);
}

fn qwen35_attn_prep_append_f16_kv(const void* q_full_f16, const void* k_in_f16,
                                  const void* v_in_f16, const float* q_norm,
                                  const float* k_norm, float* q_out,
                                  void* k_cache, void* v_cache,
                                  const int32_t* pos, int n_tokens, int n_head,
                                  int n_head_kv, int head_dim, int n_rot,
                                  float eps, float rope_base, int kv_mode,
                                  void* stream) -> void
{
    launch_attn_prep_append<true>(
        q_full_f16, k_in_f16, v_in_f16, q_norm, k_norm, q_out, k_cache, v_cache,
        pos, n_tokens, n_head, n_head_kv, head_dim, n_rot, eps, rope_base,
        kv_mode, static_cast<cudaStream_t>(stream));
    check_cu("qwen35_attn_prep_append_f16");
}

fn qwen35_attn_prep_append_f16(const void* q_full_f16, const void* k_in_f16,
                               const void* v_in_f16, const float* q_norm,
                               const float* k_norm, float* q_out, void* k_cache,
                               void* v_cache, const int32_t* pos, int n_tokens,
                               int n_head, int n_head_kv, int head_dim,
                               int n_rot, float eps, float rope_base, bool q8,
                               void* stream) -> void
{
    qwen35_attn_prep_append_f16_kv(q_full_f16, k_in_f16, v_in_f16, q_norm,
                                   k_norm, q_out, k_cache, v_cache, pos,
                                   n_tokens, n_head, n_head_kv, head_dim, n_rot,
                                   eps, rope_base, q8 ? 1 : 0, stream);
}

fn qwen35_attn_gate(const float* attn, const float* q_full, float* out,
                    int n_head_rows, int head_dim, void* stream) -> void
{
    const size_t n = (size_t) n_head_rows * head_dim;
    k_attn_gate<<<(unsigned) ((n + 255) / 256), 256, 0,
                  static_cast<cudaStream_t>(stream)>>>(attn, q_full, out,
                                                       n_head_rows, head_dim);
    check_cu("qwen35_attn_gate");
}

fn qwen35_embed_inv_hadamard(int embd_type, const void* embd_table,
                             size_t row_bytes, const int32_t* tokens,
                             const float* signs, int n_tokens, int n_embd,
                             float* out, void* stream) -> void
{
    iq_embed_rows(embd_type, embd_table, row_bytes, tokens, n_tokens, n_embd,
                  out, stream);
    if (signs)
    {
        const dim3 grid((unsigned) (n_embd / 1024), (unsigned) n_tokens);
        k_inv_hadamard<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            out, signs, n_embd);
        check_cu("qwen35_embed_inv_hadamard");
    }
}

template <class Kern>
il fn set_smem_carveout(Kern kern, size_t smem) -> void
{
    if (smem > 49152)
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) smem);
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                         100);
}

fn qwen35_hadamard_quant_q128(const float* x, const float* signs, int perm_hd,
                              int perm_nk, int perm_rep, qwen35_prefill_act a,
                              int n_in, int n_tokens, void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    if (n_tokens <= 16 && n_in <= 32768)
    {
        const q128_dec_buf db = q128_dec_scratch();
        const dim3 grid((unsigned) (n_in >> 10), (unsigned) n_tokens);
        k_hadamard_pass1<<<grid, 256, 0, s>>>(x, signs, perm_hd, perm_nk,
                                              perm_rep, db.tmp, db.bmax, n_in);
        k_q128_finish<<<grid, 256, 0, s>>>(db.tmp, db.bmax, a, n_in);
        check_cu("qwen35_hadamard_quant_q128");
        return;
    }
    const size_t smem = 8 * 129 * sizeof(float) + (size_t) n_in * sizeof(__half);
    static size_t max_smem = 0;
    if (smem > max_smem)
    {
        set_smem_carveout(k_hadamard_quant_q128, smem);
        max_smem = smem;
    }
    k_hadamard_quant_q128<<<(unsigned) n_tokens, 256, smem, s>>>(
        x, signs, perm_hd, perm_nk, perm_rep, a, n_in);
    check_cu("qwen35_hadamard_quant_q128");
}

template <bool in_f16>
il fn launch_swiglu_q128(const void* gate, const void* up, const float* signs,
                         qwen35_prefill_act a, int n_in, int n_tokens,
                         cudaStream_t s) -> void
{
    if (n_tokens <= 16 && n_in <= 32768)
    {
        const q128_dec_buf db = q128_dec_scratch();
        const dim3 grid((unsigned) (n_in >> 10), (unsigned) n_tokens);
        k_swiglu_pass1<in_f16><<<grid, 256, 0, s>>>(gate, up, signs, db.tmp,
                                                    db.bmax, n_in);
        k_q128_finish<<<grid, 256, 0, s>>>(db.tmp, db.bmax, a, n_in);
        return;
    }
    const size_t smem =
        2 * 8 * 129 * sizeof(float) + (size_t) n_in * sizeof(__half);
    static size_t max_smem = 0;
    if (smem > max_smem)
    {
        set_smem_carveout(k_swiglu_hadamard_quant_q128<in_f16>, smem);
        max_smem = smem;
    }
    k_swiglu_hadamard_quant_q128<in_f16><<<(unsigned) n_tokens, 512, smem, s>>>(
        gate, up, signs, a, n_in);
}

fn qwen35_swiglu_hadamard_quant_q128(const float* gate, const float* up,
                                     const float* signs, qwen35_prefill_act a,
                                     int n_in, int n_tokens,
                                     void* stream) -> void
{
    launch_swiglu_q128<false>(gate, up, signs, a, n_in, n_tokens,
                              static_cast<cudaStream_t>(stream));
    check_cu("qwen35_swiglu_hadamard_quant_q128");
}

fn qwen35_swiglu_hadamard_quant_q128_f16(const void* gate_f16,
                                         const void* up_f16, const float* signs,
                                         qwen35_prefill_act a, int n_in,
                                         int n_tokens, void* stream) -> void
{
    launch_swiglu_q128<true>(gate_f16, up_f16, signs, a, n_in, n_tokens,
                             static_cast<cudaStream_t>(stream));
    check_cu("qwen35_swiglu_hadamard_quant_q128_f16");
}

template <bool z_f16>
il fn launch_gdn_norm_q128(const float* o, const void* z, const float* gamma,
                           const float* signs, int nk, int nv, bool grouped,
                           qwen35_prefill_act a, int n_tokens, float eps,
                           cudaStream_t s) -> void
{
    const int n_in = nv * 128;
    if (n_tokens <= 16 && n_in <= 32768)
    {
        const q128_dec_buf db = q128_dec_scratch();
        const dim3 grid((unsigned) (n_in >> 10), (unsigned) n_tokens);
        k_gdn_norm_pass1<z_f16><<<grid, 256, 0, s>>>(
            o, z, gamma, signs, nk, nv, grouped ? 1 : 0, db.tmp, db.bmax, eps);
        k_q128_finish<<<grid, 256, 0, s>>>(db.tmp, db.bmax, a, n_in);
        return;
    }
    const size_t smem =
        8 * 129 * sizeof(float) + (size_t) n_in * sizeof(__half);
    static size_t max_smem = 0;
    if (smem > max_smem)
    {
        set_smem_carveout(k_gdn_norm_hadamard_quant_q128<z_f16>, smem);
        max_smem = smem;
    }
    k_gdn_norm_hadamard_quant_q128<z_f16>
        <<<(unsigned) n_tokens, 256, smem, s>>>(o, z, gamma, signs, nk, nv,
                                                grouped ? 1 : 0, a, eps);
}

fn qwen35_gdn_norm_hadamard_quant_q128(const float* o, const float* z,
                                       const float* gamma, const float* signs,
                                       int nk, int nv, bool grouped,
                                       qwen35_prefill_act a, int n_tokens,
                                       float eps, void* stream) -> void
{
    launch_gdn_norm_q128<false>(o, z, gamma, signs, nk, nv, grouped, a,
                                n_tokens, eps,
                                static_cast<cudaStream_t>(stream));
    check_cu("qwen35_gdn_norm_hadamard_quant_q128");
}

fn qwen35_gdn_norm_hadamard_quant_q128_f16(const float* o, const void* z_f16,
                                           const float* gamma,
                                           const float* signs, int nk, int nv,
                                           bool grouped, qwen35_prefill_act a,
                                           int n_tokens, float eps,
                                           void* stream) -> void
{
    launch_gdn_norm_q128<true>(o, z_f16, gamma, signs, nk, nv, grouped, a,
                               n_tokens, eps,
                               static_cast<cudaStream_t>(stream));
    check_cu("qwen35_gdn_norm_hadamard_quant_q128_f16");
}

template <bool q_f16>
il fn launch_attn_gate_q128(const float* attn, const void* q_full,
                            const float* signs, qwen35_prefill_act a,
                            int n_head, int head_dim, int n_tokens,
                            cudaStream_t s) -> void
{
    const int n_in = n_head * head_dim;
    if (n_tokens <= 16 && n_in <= 32768)
    {
        const q128_dec_buf db = q128_dec_scratch();
        const dim3 grid((unsigned) (n_in >> 10), (unsigned) n_tokens);
        k_attn_gate_pass1<q_f16><<<grid, 256, 0, s>>>(
            attn, q_full, signs, db.tmp, db.bmax, n_head, head_dim);
        k_q128_finish<<<grid, 256, 0, s>>>(db.tmp, db.bmax, a, n_in);
        return;
    }
    const size_t smem =
        8 * 129 * sizeof(float) + (size_t) n_in * sizeof(__half);
    static size_t max_smem = 0;
    if (smem > max_smem)
    {
        set_smem_carveout(k_attn_gate_hadamard_quant_q128<q_f16>, smem);
        max_smem = smem;
    }
    k_attn_gate_hadamard_quant_q128<q_f16>
        <<<(unsigned) n_tokens, 256, smem, s>>>(attn, q_full, signs, a, n_head,
                                                head_dim);
}

fn qwen35_attn_gate_hadamard_quant_q128(const float* attn, const float* q_full,
                                        const float* signs,
                                        qwen35_prefill_act a, int n_head,
                                        int head_dim, int n_tokens,
                                        void* stream) -> void
{
    launch_attn_gate_q128<false>(attn, q_full, signs, a, n_head, head_dim,
                                 n_tokens, static_cast<cudaStream_t>(stream));
    check_cu("qwen35_attn_gate_hadamard_quant_q128");
}

fn qwen35_attn_gate_hadamard_quant_q128_f16(const float* attn,
                                            const void* q_full_f16,
                                            const float* signs,
                                            qwen35_prefill_act a, int n_head,
                                            int head_dim, int n_tokens,
                                            void* stream) -> void
{
    launch_attn_gate_q128<true>(attn, q_full_f16, signs, a, n_head, head_dim,
                                n_tokens, static_cast<cudaStream_t>(stream));
    check_cu("qwen35_attn_gate_hadamard_quant_q128_f16");
}

fn qwen35_gemv_t128_imma(const void* w, qwen35_prefill_act a, float* y0, int n0,
                         float* y1, int n1, float* y2, int n_in, int n_out,
                         int ncols, void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    switch (ncols)
    {
    case 1: launch_t128_imma<1>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 2: launch_t128_imma<2>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 3: launch_t128_imma<3>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 4: launch_t128_imma<4>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 5: launch_t128_imma<5>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 6: launch_t128_imma<6>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 7: launch_t128_imma<7>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 8: launch_t128_imma<8>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    default: throw std::invalid_argument("qwen35_gemv_t128_imma: ncols 1..8");
    }
    check_cu("qwen35_gemv_t128_imma");
}

template <bool out_f16>
il fn launch_imma_t128(const void* w, qwen35_prefill_act a, void* y0, int n0,
                       void* y1, int n1, void* y2, int n_in, int n_out,
                       int n_tokens, cudaStream_t s) -> void
{
    static bool carved = false;
    if (!carved)
    {
        cudaFuncSetAttribute(k_imma_t128_f16<-4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        cudaFuncSetAttribute(k_imma_t128_f16<4>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        cudaFuncSetAttribute(k_imma_t128_gen<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        cudaFuncSetAttribute(k_imma_t128_gen<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        carved = true;
    }
    const int grid_m = (n_out + 127) / 128;
    if constexpr (out_f16)
    {
        if ((n0 & 127) == 0 && (n1 & 127) == 0 && (n_out & 127) == 0
            && n_tokens >= 96)
        {
            auto* h0 = static_cast<__half*>(y0);
            auto* h1 = static_cast<__half*>(y1);
            auto* h2 = static_cast<__half*>(y2);
            const int grid_n = (n_tokens + 127) / 128;
            if (grid_n >= 4)
                k_imma_t128_f16<-4><<<(unsigned) (grid_m * grid_n), 128, 0, s>>>(
                    static_cast<const u8*>(w), a.q, a.d, h0, n0, h1, n1, h2,
                    n_in, n_out, n_tokens, grid_m, grid_n);
            else
                k_imma_t128_f16<4><<<(unsigned) (grid_m * grid_n), 128, 0, s>>>(
                    static_cast<const u8*>(w), a.q, a.d, h0, n0, h1, n1, h2,
                    n_in, n_out, n_tokens, grid_m, grid_n);
            return;
        }
    }
    const int grid_n = (n_tokens + 63) / 64;
    k_imma_t128_gen<out_f16><<<(unsigned) (grid_m * grid_n), 256, 0, s>>>(
        static_cast<const u8*>(w), a.q, a.d, y0, n0, y1, n1, y2, n_in, n_out,
        n_tokens, grid_m, grid_n);
}

fn qwen35_imma_t128(const void* w, qwen35_prefill_act a, float* y0, int n0,
                    float* y1, int n1, float* y2, int n_in, int n_out,
                    int n_tokens, void* stream) -> void
{
    launch_imma_t128<false>(w, a, y0, n0, y1, n1, y2, n_in, n_out, n_tokens,
                            static_cast<cudaStream_t>(stream));
    check_cu("qwen35_imma_t128");
}

fn qwen35_imma_t128_f16(const void* w, qwen35_prefill_act a, void* y0_f16,
                        int n0, void* y1_f16, int n1, void* y2_f16, int n_in,
                        int n_out, int n_tokens, void* stream) -> void
{
    launch_imma_t128<true>(w, a, y0_f16, n0, y1_f16, n1, y2_f16, n_in, n_out,
                           n_tokens, static_cast<cudaStream_t>(stream));
    check_cu("qwen35_imma_t128_f16");
}

fn qwen35_gemv_q4_0r(const void* w, DenseAct a, float* y0, int n0, float* y1,
                     int n1, float* y2, int n_in, int n_out, int ncols,
                     void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    switch (ncols)
    {
    case 1: launch_q4_0r<1>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 2: launch_q4_0r<2>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 3: launch_q4_0r<3>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 4: launch_q4_0r<4>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 5: launch_q4_0r<5>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 6: launch_q4_0r<6>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 7: launch_q4_0r<7>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    case 8: launch_q4_0r<8>(w, a, y0, n0, y1, n1, y2, n_in, n_out, s); break;
    default: throw std::invalid_argument("qwen35_gemv_q4_0r: ncols 1..8");
    }
    check_cu("qwen35_gemv_q4_0r");
}

fn qwen35_gemv_ab_f16(const void* w_ab_f16, const float* x, float* alpha,
                      float* beta, int n_in, int nv, int ncols,
                      void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    switch (ncols)
    {
    case 1: launch_ab_f16<1>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    case 2: launch_ab_f16<2>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    case 3: launch_ab_f16<3>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    case 4: launch_ab_f16<4>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    case 5: launch_ab_f16<5>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    case 6: launch_ab_f16<6>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    case 7: launch_ab_f16<7>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    case 8: launch_ab_f16<8>(w_ab_f16, x, alpha, beta, n_in, nv, s); break;
    default: throw std::invalid_argument("qwen35_gemv_ab_f16: ncols 1..8");
    }
    check_cu("qwen35_gemv_ab_f16");
}

fn qwen35_gemm_ab_f16(const void* w_ab_f16, const float* x, float* ab, int n_in,
                      int nv, int n_tokens, void* stream) -> void
{
    const dim3 grid((unsigned) ((n_tokens + 63) / 64),
                    (unsigned) ((2 * nv + 47) / 48));
    k_gemm_ab_f16<<<grid, 192, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half*>(w_ab_f16), x, ab, n_in, nv, n_tokens);
    check_cu("qwen35_gemm_ab_f16");
}

fn qwen35_gemm_ab_f16_h(const void* w_ab_f16, const void* x_f16, float* ab,
                        int n_in, int nv, int n_tokens, void* stream) -> void
{
    static bool carved = false;
    if (!carved)
    {
        cudaFuncSetAttribute(k_gemm_ab_f16_h,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        carved = true;
    }
    auto* s = static_cast<cudaStream_t>(stream);
    const size_t tot = (size_t) n_tokens * (size_t) (2 * nv);
    float* part = ab_sk_scratch(4 * tot * sizeof(float));
    const dim3 grid((unsigned) ((n_tokens + 63) / 64), 4u);
    k_gemm_ab_f16_h<<<grid, 192, 0, s>>>(static_cast<const __half*>(w_ab_f16),
                                         static_cast<const __half*>(x_f16),
                                         part, n_in, nv, n_tokens);
    k_ab_reduce_sk4<<<(unsigned) ((tot + 255) / 256), 256, 0, s>>>(part, ab,
                                                                   tot);
    check_cu("qwen35_gemm_ab_f16_h");
}

fn qwen35_conv_prefill(float* hist, const float* qkv, const float* w,
                       float* out, int c_dim, int n_tokens, void* stream,
                       int qkv_stride) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int stride = qkv_stride > 0 ? qkv_stride : c_dim;
    if ((c_dim & 3) == 0 && (stride & 3) == 0 && n_tokens >= 64)
    {
        const dim3 grid((unsigned) (((c_dim >> 2) + 127) / 128),
                        (unsigned) ((n_tokens + 63) / 64));
        k_conv_prefill_f32_tile4<<<grid, 128, 0, s>>>(
            hist, qkv, w, out, c_dim, stride, n_tokens);
        k_conv_hist_update_f32<<<(unsigned) ((c_dim + 127) / 128), 128, 0, s>>>(
            hist, qkv, c_dim, stride, n_tokens);
    }
    else
        k_conv_prefill<false><<<(unsigned) ((c_dim + 127) / 128), 128, 0, s>>>(
            hist, qkv, w, out, c_dim, stride, n_tokens);
    check_cu("qwen35_conv_prefill");
}

fn qwen35_conv_prefill_f16(float* hist, const void* qkv_f16, const float* w,
                           void* out_f16, int c_dim, int n_tokens,
                           void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    if ((c_dim & 3) == 0)
    {
        const dim3 grid((unsigned) (((c_dim >> 2) + 127) / 128),
                        (unsigned) ((n_tokens + 63) / 64));
        k_conv_prefill_f16_tile4<<<grid, 128, 0, s>>>(
            hist, static_cast<const __half*>(qkv_f16), w,
            static_cast<__half*>(out_f16), c_dim, n_tokens);
        k_conv_hist_update_f16<<<(unsigned) ((c_dim + 127) / 128), 128, 0, s>>>(
            hist, static_cast<const __half*>(qkv_f16), c_dim, n_tokens);
    }
    else
        k_conv_prefill<true><<<(unsigned) ((c_dim + 127) / 128), 128, 0, s>>>(
            hist, qkv_f16, w, out_f16, c_dim, c_dim, n_tokens);
    check_cu("qwen35_conv_prefill_f16");
}

fn qwen35_dequant_q4_0r_f16(const void* w, int row0, int rows, int n_in,
                            int n_all, void* out_f16, void* stream) -> void
{
    const size_t n_blk = (size_t) rows * (n_in / 32);
    k_dequant_q4_0r_f16<<<(unsigned) ((n_blk + 255) / 256), 256, 0,
                          static_cast<cudaStream_t>(stream)>>>(
        static_cast<const u8*>(w), row0, rows, n_in, n_all,
        static_cast<__half*>(out_f16));
    check_cu("qwen35_dequant_q4_0r_f16");
}

fn qwen35_f32_to_f16(const float* src, void* dst_f16, size_t n,
                     void* stream) -> void
{
    (void) q128_dec_scratch();
    k_f32_to_f16<<<(unsigned) ((n + 255) / 256), 256, 0,
                   static_cast<cudaStream_t>(stream)>>>(
        src, static_cast<__half*>(dst_f16), n);
    check_cu("qwen35_f32_to_f16");
}

fn qwen35_gemm_f16(void* cublas, const void* w_f16, const void* x_f16,
                   float* y_f32, int n_in, int rows, int n_tokens,
                   int ldy) -> void
{
    const float one = 1.0f, zero = 0.0f;
    check_blas(cublasGemmEx(static_cast<cublasHandle_t>(cublas), CUBLAS_OP_T,
                            CUBLAS_OP_N, rows, n_tokens, n_in, &one, w_f16,
                            CUDA_R_16F, n_in, x_f16, CUDA_R_16F, n_in, &zero,
                            y_f32, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "qwen35_gemm_f16");
}

fn qwen35_attention_decode_kv(const float* q, const void* k_cache,
                              const void* v_cache, const int32_t* pos,
                              float* out, int n_tokens, int n_head,
                              int n_head_kv, int n_ctx, float scale,
                              int kv_mode, void* scratch,
                              void* stream) -> void
{
    const int n_chunks = n_ctx / attn_chunk;
    const int grp = n_head / n_head_kv;
    auto* s = static_cast<cudaStream_t>(stream);
    auto* part = static_cast<float*>(scratch);
    const auto* kc = static_cast<const u8*>(k_cache);
    const auto* vc = static_cast<const u8*>(v_cache);
    const size_t row = qwen35_kv_row_bytes(n_head_kv * hd_dim, kv_mode);
    const dim3 grid((unsigned) n_tokens, (unsigned) n_head_kv,
                    (unsigned) n_chunks);
    auto run_p = [&](auto kern)
    {
        kern<<<grid, hd_dim, 0, s>>>(q, kc, vc, pos, part, n_head, n_head_kv,
                                     n_chunks, scale, row);
    };
    switch (kv_mode * 16 + grp)
    {
    case 1: run_p(k_attn_partial<0, 1>); break;
    case 2: run_p(k_attn_partial<0, 2>); break;
    case 4: run_p(k_attn_partial<0, 4>); break;
    case 6: run_p(k_attn_partial<0, 6>); break;
    case 8: run_p(k_attn_partial<0, 8>); break;
    case 17: run_p(k_attn_partial<1, 1>); break;
    case 18: run_p(k_attn_partial<1, 2>); break;
    case 20: run_p(k_attn_partial<1, 4>); break;
    case 22: run_p(k_attn_partial<1, 6>); break;
    case 24: run_p(k_attn_partial<1, 8>); break;
    case 33: run_p(k_attn_partial<2, 1>); break;
    case 34: run_p(k_attn_partial<2, 2>); break;
    case 36: run_p(k_attn_partial<2, 4>); break;
    case 38: run_p(k_attn_partial<2, 6>); break;
    case 40: run_p(k_attn_partial<2, 8>); break;
    default:
        throw std::invalid_argument("qwen35_attention_decode: unsupported grp");
    }
    k_attn_combine<<<dim3((unsigned) n_head, (unsigned) n_tokens), hd_dim, 0,
                     s>>>(part, pos, out, n_head, n_chunks);
    check_cu("qwen35_attention_decode");
}

fn qwen35_attention_decode(const float* q, const void* k_cache,
                           const void* v_cache, const int32_t* pos, float* out,
                           int n_tokens, int n_head, int n_head_kv, int n_ctx,
                           float scale, bool q8, void* scratch,
                           void* stream) -> void
{
    qwen35_attention_decode_kv(q, k_cache, v_cache, pos, out, n_tokens, n_head,
                               n_head_kv, n_ctx, scale, q8 ? 1 : 0, scratch,
                               stream);
}

fn qwen35_attention_prefill_kv(const float* q, const void* k_cache,
                               const void* v_cache, int first, int n_tokens,
                               int n_head, int n_head_kv, float scale,
                               int kv_mode, float* out, void* stream) -> void
{
    static bool carved[3] = {};
    auto carve = [&](auto kern, int m)
    {
        if (!carved[m])
        {
            set_smem_carveout(kern, fa_smem_64x32);
            carved[m] = true;
        }
    };
    auto* s = static_cast<cudaStream_t>(stream);
    const auto* kc = static_cast<const u8*>(k_cache);
    const auto* vc = static_cast<const u8*>(v_cache);
    const size_t kv_row = qwen35_kv_row_bytes(n_head_kv * hd_dim, kv_mode);
    const dim3 grid((unsigned) ((n_tokens + 63) / 64), (unsigned) n_head);
    if (kv_mode == 2)
    {
        carve(k_flash_attn_prefill<2>, 2);
        k_flash_attn_prefill<2><<<grid, 128, fa_smem_64x32, s>>>(
            q, kc, vc, first, n_tokens, n_head, n_head_kv, kv_row, scale, out);
    }
    else if (kv_mode == 1)
    {
        carve(k_flash_attn_prefill<1>, 1);
        k_flash_attn_prefill<1><<<grid, 128, fa_smem_64x32, s>>>(
            q, kc, vc, first, n_tokens, n_head, n_head_kv, kv_row, scale, out);
    }
    else
    {
        carve(k_flash_attn_prefill<0>, 0);
        k_flash_attn_prefill<0><<<grid, 128, fa_smem_64x32, s>>>(
            q, kc, vc, first, n_tokens, n_head, n_head_kv, kv_row, scale, out);
    }
    check_cu("qwen35_attention_prefill");
}

fn qwen35_attention_prefill(const float* q, const void* k_cache,
                            const void* v_cache, int first, int n_tokens,
                            int n_head, int n_head_kv, float scale, bool q8,
                            float* out, void* stream) -> void
{
    qwen35_attention_prefill_kv(q, k_cache, v_cache, first, n_tokens, n_head,
                                n_head_kv, scale, q8 ? 1 : 0, out, stream);
}

fn qwen35_gdn_prefill(float* state, float* conv, const float* ab,
                      const float* dt, const float* ssm_a, float* out,
                      int n_tokens, int h_k, int h_v, float eps,
                      void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    if (gdn_tc_launch_t<false>(state, conv, ab, dt, ssm_a, out, n_tokens, h_k,
                               h_v, eps, s))
        return;
    throw std::runtime_error("qwen35_gdn_prefill: requires sm_80+ GPU");
}

fn qwen35_gdn_prefill_f16(float* state, void* conv_f16, const float* ab,
                          const float* dt, const float* ssm_a, float* out,
                          int n_tokens, int h_k, int h_v, float eps,
                          void* stream) -> void
{
    auto* s = static_cast<cudaStream_t>(stream);
    if (gdn_tc_launch_t<true>(state, conv_f16, ab, dt, ssm_a, out, n_tokens,
                              h_k, h_v, eps, s))
        return;
    throw std::runtime_error("qwen35_gdn_prefill_f16: requires sm_80+ GPU");
}

}
