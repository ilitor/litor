#pragma once

#include "litor/kernels/dp4a.hpp"
#include "litor/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include "inkling_conv.h"
#include "litor/kernels/inkling.h"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace litor::kernels
{
    namespace
    {

        cx int warp_size = 32;
        cx int quant_rows = 4;

        cx int block_threads = 256, warps = block_threads / warp_size;
        cx int gu_rows = 4;

        cx int unroll_parts = 9;
        cx int max_used = 16;
#ifndef EXPERT_BPS
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
#define EXPERT_BPS 8
#else
#define EXPERT_BPS 6
#endif
#endif
#ifndef MQ_BPS
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
#define MQ_BPS 4
#else
#define MQ_BPS 2
#endif
#endif

        cx int group_pairs = 1024;

        fn check(const char *what) -> void
        {
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess)
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
        }

        __device__ __forceinline__ fn warp_sum(float v) -> float
        {
#pragma unroll
            for (int o = warp_size / 2; o > 0; o >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, o);
            return v;
        }
        __device__ __forceinline__ fn warp_sum(int v) -> int
        {
#pragma unroll
            for (int o = warp_size / 2; o > 0; o >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, o);
            return v;
        }
        __device__ __forceinline__ fn warp_max(float v) -> float
        {
#pragma unroll
            for (int o = warp_size / 2; o > 0; o >>= 1)
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            return v;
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

        __device__ __forceinline__ fn fast_sigmoidf(float x) -> float
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            return 0.5f + 0.5f * fast_tanhf(0.5f * x);
#else
            return 1.0f / (1.0f + __expf(-x));
#endif
        }

        __device__ __forceinline__ fn u32_to_h2(u32 u) -> __half2
        {
            union
            {
                u32 i;
                __half2 h;
            } c{u};
            return c.h;
        }

        __device__ __forceinline__ fn h2_to_u32(__half2 h) -> u32
        {
            union
            {
                __half2 h;
                u32 i;
            } c{h};
            return c.i;
        }

        __device__ __forceinline__ fn get_int_b1(const void *x, int word) -> int
        {
            const u8 *x8 = (const u8 *)x;
            return x8[4 * word] | x8[4 * word + 1] << 8 | x8[4 * word + 2] << 16 | x8[4 * word + 3] << 24;
        }
        __device__ __forceinline__ fn get_int_b2(const void *x, int word) -> int
        {
            const u16 *x16 = (const u16 *)x;
            return x16[2 * word] | x16[2 * word + 1] << 16;
        }
        __device__ __forceinline__ fn get_int_b4(const void *x, int word) -> int
        {
            return ((const int *)x)[word];
        }

        __device__ __forceinline__ fn unpack_ksigns(u8 v) -> u32
        {
            const u32 p = __popc(v) & 1;
            const u32 s = v ^ p << 7;

            return s * 0x01010101u;
        }

        __device__ __forceinline__ fn ksigns8(u8 v) -> u32
        {
            return v ^ (__popc(v) & 1) << 7;
        }

        __device__ __forceinline__ fn signed_grid(uint2 g, u32 s) -> int2
        {
            const u32 lo = ((s & 0x0Fu) * 0x00204081u) & 0x01010101u,
                      hi = ((s >> 4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
            return make_int2((int)((g.x ^ lo * 0xFFu) + lo),
                             (int)((g.y ^ hi * 0xFFu) + hi));
        }

        __device__ __forceinline__ fn table16_dyn(u32 q4, u32 t0, u32 t1, u32 t2,
                                                  u32 t3) -> int2
        {
            const u32 lh = 0x32103210u | ((q4 & 0x88888888u) >> 1);
            const u32 lo0 = __byte_perm(t0, t1, q4);
            const u32 hi0 = __byte_perm(t2, t3, q4);
            const u32 lo1 = __byte_perm(t0, t1, q4 >> 16);
            const u32 hi1 = __byte_perm(t2, t3, q4 >> 16);
            return make_int2((int)__byte_perm(lo0, hi0, lh),
                             (int)__byte_perm(lo1, hi1, lh >> 16));
        }

        template <u32 t0, u32 t1, u32 t2, u32 t3>
        __device__ __forceinline__ fn table16_linear(u32 q4) -> int2
        {
            return table16_dyn(q4, t0, t1, t2, t3);
        }

        __device__ __forceinline__ fn e8m0_half(u8 x) -> float
        {
            return __uint_as_float(x < 2 ? 0x00200000u << x : (u32)(x - 1) << 23);
        }

        __device__ __forceinline__ fn ue4m3_half(u8 x) -> float
        {
            const u32 e = (x >> 3) & 0xFu, m = x & 0x7u;
            if ((x & 0x7Fu) == 0x7Fu)
                return 0.0f;
            return e ? __uint_as_float((e + 119u) << 23 | m << 20)
                     : (float)m * 0x1p-10f;
        }

        struct part_t
        {
            int w[8];
            float s0, s1, bias;
        };

        template <bool same_scale = false, bool has_bias = true>
        __device__ __forceinline__ fn part_dot(const part_t &p, const block_q8_1 &y)
            -> float
        {
            const int *q = (const int *)y.qs;
            int lo = 0, hi = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                lo = LITOR_DP4A(p.w[i], q[i], lo);
                hi = LITOR_DP4A(p.w[4 + i], q[4 + i], hi);
            }
            const float2 ds = __half22float2(y.ds);
            const float v = same_scale
                                ? (ds.x * p.s0) * (float)(lo + hi)
                                : ds.x * (p.s0 * (float)lo + p.s1 * (float)hi);
            if cx (has_bias)
                return v + ds.y * p.bias;
            return v;
        }

        struct sec
        {
            const u8 *a, *b, *c;
        };
        __device__ __forceinline__ fn half_at(const u8 *p) -> float
        {
            return __half2float(*(const __half *)p);
        }

        cx u32 iq2_lut_lo = 0xE719F808u, iq2_lut_hi = 0x0000D52Bu;

        __device__ __forceinline__ fn prmt(u32 a, u32 b, u32 c) -> u32
        {
            u32 d;
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
            return d;
        }
        __device__ __forceinline__ fn grid_codes(u64 g) -> u32
        {
            u32 t = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const u32 b = (u32)(g >> 8 * k) & 0xFF;
                t |= (b > 0x19 ? 2u : b > 0x08 ? 1u
                                               : 0u)
                     << (4 * k + 1);
            }
            return t;
        }
        __device__ __forceinline__ fn coded_weights_lut(u32 t, u32 w, u32 lut_lo,
                                                        u32 lut_hi, int *out) -> void
        {
            const u32 sel = t | (w & 0x11111111u);
            out[0] = (int)prmt(lut_lo, lut_hi, sel);
            out[1] = (int)prmt(lut_lo, lut_hi, sel >> 16);
        }

        __device__ __forceinline__ fn coded_weights(u32 t, u32 w, int *out) -> void
        {
            coded_weights_lut(t, w, iq2_lut_lo, iq2_lut_hi, out);
        }

        cx u32 iq2s_big_lo = 0xB64AE818u, iq2s_big_hi = 0x0000817Fu;

        __device__ __forceinline__ fn iq2_unified_luts(u8 scales, float d, u32 &lo0,
                                                       u32 &hi0, u32 &lo1, u32 &hi1,
                                                       float &out_s) -> void
        {
            const float f0 = (float)(scales & 0x0Fu) + 0.5f;
            const float f1 = (float)(scales >> 4) + 0.5f;
            const float fmax = fmaxf(f0, f1);
            const float r = __fdividef(fminf(f0, f1), fmax);
            const int v0 = __float2int_rn(23.627907f * r);
            const int v1 = __float2int_rn(73.837209f * r);
            const int v2 = __float2int_rn(127.0f * r);
            const u32 sm_lo = ((u32)(u8)v0) | ((u32)(u8)(-v0) << 8) | ((u32)(u8)v1 << 16) | ((u32)(u8)(-v1) << 24);
            const u32 sm_hi = ((u32)(u8)v2) | ((u32)(u8)(-v2) << 8);
            const bool b0 = f0 >= f1;
            lo0 = b0 ? iq2s_big_lo : sm_lo;
            hi0 = b0 ? iq2s_big_hi : sm_hi;
            lo1 = b0 ? sm_lo : iq2s_big_lo;
            hi1 = b0 ? sm_hi : iq2s_big_hi;
            out_s = d * (0.25f * (43.0f / 127.0f)) * fmax;
        }

        __device__ __forceinline__ fn byte_x4(u32 v, int l) -> u32
        {
            return (l == 0 ? v << 2 : v >> (8 * l - 2)) & 0x3FCu;
        }

        __device__ __forceinline__ fn entry(const u32 *g, u32 byte_off) -> u32
        {
            return *(const u32 *)((const u8 *)g + byte_off);
        }
        __device__ __forceinline__ fn with_parity(u32 w) -> u32
        {
            w &= 0x0FFFFFFFu;
            u32 v = w ^ (w >> 16);
            v ^= v >> 8;
            v ^= v >> 4;
            return w | (v & 0xFu) << 28;
        }

        __device__ __forceinline__ fn decode_iq2_xxs(sec s, const u32 *g) -> part_t
        {
            const uint2 q = *(const uint2 *)s.a;
            const u32 w = with_parity(q.y);
            part_t p;
#pragma unroll
            for (int l = 0; l < 4; ++l)
                coded_weights(entry(g, byte_x4(q.x, l)), w >> l, p.w + 2 * l);

            const int ls = q.y >> 27 | 1;
            p.s0 = p.s1 = half_at(s.c) * 0.125f * (float)ls;
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn iq2_scales(part_t &p, float d, u8 scales) -> void
        {
            p.s0 = d * 0.25f * ((scales & 0x0F) + 0.5f);
            p.s1 = d * 0.25f * ((scales >> 4) + 0.5f);
            p.bias = 0.0f;
        }

        __device__ __forceinline__ fn decode_iq2_xs(sec s, const u32 *g) -> part_t
        {
            const uint2 q = *(const uint2 *)s.a;
            const u32 w = with_parity(q.y);
            part_t p;
#pragma unroll

            for (int l = 0; l < 4; ++l)
                coded_weights(
                    entry(g, byte_x4(q.x, l) | (q.y >> (28 + l - 10) & 0x400)), w >> l,
                    p.w + 2 * l);
            iq2_scales(p, half_at(s.c), *s.b);
            return p;
        }

        __device__ __forceinline__ fn decode_iq2_s(sec s, const u32 *g) -> part_t
        {
            const uint2 q = *(const uint2 *)s.a;
            const u32 hs = *(const u16 *)s.b;
            part_t p;
#pragma unroll
            for (int l = 0; l < 4; ++l)
                coded_weights(
                    entry(g, byte_x4(q.x, l) | ((hs << (10 - 2 * l)) & 0xC00)),
                    q.y >> l, p.w + 2 * l);
            iq2_scales(p, half_at(s.c), (u8)(hs >> 8));
            return p;
        }

        __device__ __forceinline__ fn decode_iq3_xxs(sec s, const u32 *g) -> part_t
        {
            const uint2 q = *(const uint2 *)s.a;
            const u32 aux = *(const u32 *)s.b;
            part_t p;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const u32 idx = (k < 2 ? q.x : q.y) >> (16 * (k % 2));
                const u32 sg = ksigns8((u8)((aux >> (7 * k)) & 127u));
                const u32 b0 = ((sg & 0x0Fu) * 0x00204081u) & 0x01010101u;
                const u32 b1 = (((sg >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u;
                const u32 g0 = g[idx & 0xFFu], g1 = g[(idx >> 8) & 0xFFu];
                p.w[2 * k] = (int)((g0 ^ (b0 * 0xFFu)) + b0);
                p.w[2 * k + 1] = (int)((g1 ^ (b1 * 0xFFu)) + b1);
            }
            p.s0 = p.s1 = half_at(s.c) * fmaf(0.5f, (float)(aux >> 28), 0.25f);
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn decode_iq1_s(sec s, const u32 *g) -> part_t
        {
            const u32 qs_packed = *(const u32 *)s.a;
            const u8 *qs = (const u8 *)&qs_packed;
            const int qh = *(const u16 *)s.b;
            part_t p;
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2)
            {
                const int grid =
                    (int)g[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
                p.w[l0] = grid & 0x0F0F0F0F;
                p.w[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
            }
            p.s0 = p.s1 = half_at(s.c) * (((qh >> 11) & 0x0E) + 1);

            p.bias =
                p.s0 * (-1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000));
            return p;
        }

        __device__ __forceinline__ fn decode_q2_0(sec s, const u32 *) -> part_t
        {
            const uint2 packed = *(const uint2 *)s.a;
            const i16 *qs = (const i16 *)&packed;
            part_t p;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int q = qs[j];
                const int qe = __byte_perm(0x020100FF, 0x020100FF, q),
                          qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
                p.w[2 * j] = (int)__byte_perm(qe, qo, 0x5140);
                p.w[2 * j + 1] = (int)__byte_perm(qe, qo, 0x7362);
            }
            p.s0 = p.s1 = half_at(s.c);
            p.bias = 0.0f;
            return p;
        }

        cx u32 fp4_t0 = 0x03020100u, fp4_t1 = 0x0C080604u,
               fp4_t2 = 0xFDFEFF00u, fp4_t3 = 0xF4F8FAFCu;
        cx u32 iq4_t0 = 0xBFAD9881u, iq4_t1 = 0xF6EADDCFu,
               iq4_t2 = 0x26190D01u, iq4_t3 = 0x71594535u;

        __device__ __forceinline__ fn decode_nvfp4(sec s, const u32 *g) -> part_t
        {
            const uint2 lo = ((const uint2 *)s.a)[0], hi = ((const uint2 *)s.a)[1];
            const int2 v0 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(lo.x);
            const int2 v1 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(lo.y);
            const int2 v2 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(hi.x);
            const int2 v3 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(hi.y);
            part_t p;
            p.w[0] = v0.x, p.w[1] = v0.y, p.w[2] = v1.x, p.w[3] = v1.y;
            p.w[4] = v2.x, p.w[5] = v2.y, p.w[6] = v3.x, p.w[7] = v3.y;
            const u32 sc = *(const u16 *)s.b;
            p.s0 = __uint_as_float(g[sc & 0x7Fu]);
            p.s1 = __uint_as_float(g[(sc >> 8) & 0x7Fu]);
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn decode_mxfp4(sec s, const u32 *) -> part_t
        {
            const uint2 lo = ((const uint2 *)s.a)[0], hi = ((const uint2 *)s.a)[1];
            const int2 v0 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(lo.x);
            const int2 v1 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(lo.y);
            const int2 v2 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(hi.x);
            const int2 v3 = table16_linear<fp4_t0, fp4_t1, fp4_t2, fp4_t3>(hi.y);
            part_t p;
            p.w[0] = v0.x, p.w[1] = v0.y, p.w[2] = v1.x, p.w[3] = v1.y;
            p.w[4] = v2.x, p.w[5] = v2.y, p.w[6] = v3.x, p.w[7] = v3.y;
            p.s0 = p.s1 = e8m0_half(*s.b);
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn decode_iq4_nl(sec s, const u32 *) -> part_t
        {
            const uint2 lo = ((const uint2 *)s.a)[0], hi = ((const uint2 *)s.a)[1];
            const int2 v0 = table16_linear<iq4_t0, iq4_t1, iq4_t2, iq4_t3>(lo.x);
            const int2 v1 = table16_linear<iq4_t0, iq4_t1, iq4_t2, iq4_t3>(lo.y);
            const int2 v2 = table16_linear<iq4_t0, iq4_t1, iq4_t2, iq4_t3>(hi.x);
            const int2 v3 = table16_linear<iq4_t0, iq4_t1, iq4_t2, iq4_t3>(hi.y);
            part_t p;
            p.w[0] = v0.x, p.w[1] = v0.y, p.w[2] = v1.x, p.w[3] = v1.y;
            p.w[4] = v2.x, p.w[5] = v2.y, p.w[6] = v3.x, p.w[7] = v3.y;
            p.s0 = p.s1 = half_at(s.b);
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn decode_q8_0(sec s, const u32 *) -> part_t
        {
            const uint4 *q = (const uint4 *)s.a;
            const uint4 q0 = q[0], q1 = q[1];
            part_t p;
            p.w[0] = (int)q0.x, p.w[1] = (int)q0.y;
            p.w[2] = (int)q0.z, p.w[3] = (int)q0.w;
            p.w[4] = (int)q1.x, p.w[5] = (int)q1.y;
            p.w[6] = (int)q1.z, p.w[7] = (int)q1.w;
            p.s0 = p.s1 = half_at(s.b);
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn unpack_u4_pair(u32 w, int &out0, int &out1) -> void
        {
            const u32 ev = w & 0x0F0F0F0Fu, od = (w >> 4) & 0x0F0F0F0Fu;
            out0 = (int)__byte_perm(ev, od, 0x5140);
            out1 = (int)__byte_perm(ev, od, 0x7362);
        }

        __device__ __forceinline__ fn decode_q4_k(sec s, const u32 *) -> part_t
        {
            const uint2 lo = ((const uint2 *)s.a)[0], hi = ((const uint2 *)s.a)[1];
            part_t p;
            unpack_u4_pair(lo.x, p.w[0], p.w[1]);
            unpack_u4_pair(lo.y, p.w[2], p.w[3]);
            unpack_u4_pair(hi.x, p.w[4], p.w[5]);
            unpack_u4_pair(hi.y, p.w[6], p.w[7]);
            p.s0 = p.s1 = half_at(s.c) * (float)s.b[0];
            p.bias = -half_at(s.c + 2) * (float)s.b[1];
            return p;
        }

        __device__ __forceinline__ fn decode_q5_0(sec s, const u32 *) -> part_t
        {
            const u32 *q = (const u32 *)s.a;
            part_t p;
            unpack_u4_pair(q[0], p.w[0], p.w[1]);
            unpack_u4_pair(q[1], p.w[2], p.w[3]);
            unpack_u4_pair(q[2], p.w[4], p.w[5]);
            unpack_u4_pair(q[3], p.w[6], p.w[7]);
            const u32 hb = q[4];
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const u32 m = (((hb >> (4 * g)) & 0xFu) * 0x00204081u) & 0x01010101u;
                p.w[g] |= (int)((m ^ 0x01010101u) * 0xF0u);
            }
            p.s0 = p.s1 = half_at(s.b);
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn decode_q5_1(sec s, const u32 *) -> part_t
        {
            const u32 *q = (const u32 *)s.a;
            part_t p;
            unpack_u4_pair(q[0], p.w[0], p.w[1]);
            unpack_u4_pair(q[1], p.w[2], p.w[3]);
            unpack_u4_pair(q[2], p.w[4], p.w[5]);
            unpack_u4_pair(q[3], p.w[6], p.w[7]);
            const u32 hb = q[4];
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const u32 m = (((hb >> (4 * g)) & 0xFu) * 0x00204081u) & 0x01010101u;
                p.w[g] |= (int)(m << 4);
            }
            p.s0 = p.s1 = half_at(s.b);
            p.bias = half_at(s.b + 2);
            return p;
        }

        __device__ __forceinline__ fn decode_q5_k(sec s, const u32 *) -> part_t
        {
            const u32 *q = (const u32 *)s.a;
            part_t p;
            unpack_u4_pair(q[0], p.w[0], p.w[1]);
            unpack_u4_pair(q[1], p.w[2], p.w[3]);
            unpack_u4_pair(q[2], p.w[4], p.w[5]);
            unpack_u4_pair(q[3], p.w[6], p.w[7]);
            const u32 hb = q[4];
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const u32 m = (((hb >> (4 * g)) & 0xFu) * 0x00204081u) & 0x01010101u;
                p.w[g] |= (int)(m << 4);
            }
            p.s0 = p.s1 = half_at(s.c) * (float)s.b[0];
            p.bias = -half_at(s.c + 2) * (float)s.b[1];
            return p;
        }

        template <int qtype>
        __device__ __forceinline__ fn split_part(const u8 *blk, int sub, u8 *a, u8 *b,
                                                 u8 *c) -> void;

        __device__ __forceinline__ fn copy_bytes(u8 *dst, const u8 *src, int n) -> void
        {
            for (int k = 0; k < n; ++k)
                dst[k] = src[k];
        }

        __device__ __forceinline__ fn interleave_signs(const u32 (&signs)[4], int bits)
            -> u32
        {
            u32 w = 0;
            for (int q = 0; q < 4; ++q)
                for (int k = 0; k < bits; ++k)
                    w |= (signs[q] >> k & 1u) << (4 * k + q);
            return w;
        }
        __device__ __forceinline__ fn put32(u8 *to, u32 v) -> void
        {
            for (int k = 0; k < 4; ++k)
                to[k] = (u8)(v >> 8 * k);
        }
        template <>
        __device__ __forceinline__ fn split_part<16>(const u8 *blk, int sub, u8 *a, u8 *,
                                                     u8 *c) -> void
        {
            const u8 *qs = blk + 2 + 8 * sub;
            const u32 aux = qs[4] | qs[5] << 8 | qs[6] << 16 | (u32)qs[7] << 24;
            const u32 signs[4] = {aux & 0x7F, aux >> 7 & 0x7F, aux >> 14 & 0x7F,
                                  aux >> 21 & 0x7F};
            copy_bytes(a, qs, 4);
            put32(a + 4, interleave_signs(signs, 7) | (aux & 0xF0000000u));
            if (sub == 0)
                copy_bytes(c, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<17>(const u8 *blk, int sub, u8 *a,
                                                     u8 *b, u8 *c) -> void
        {
            const u8 *qs = blk + 2 + 8 * sub;
            u32 signs[4], high = 0;
            for (int l = 0; l < 4; ++l)
            {
                const u32 v = qs[2 * l] | qs[2 * l + 1] << 8;
                a[l] = (u8)(v & 0xFF);
                high |= (v >> 8 & 1u) << (28 + l);
                signs[l] = v >> 9;
            }
            put32(a + 4, interleave_signs(signs, 7) | high);
            b[0] = blk[2 + 64 + sub];
            if (sub == 0)
                copy_bytes(c, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<22>(const u8 *blk, int sub, u8 *a,
                                                     u8 *b, u8 *c) -> void
        {
            const u8 *sg = blk + 2 + 32 + 4 * sub;
            const u32 signs[4] = {sg[0], sg[1], sg[2], sg[3]};
            copy_bytes(a, blk + 2 + 4 * sub, 4);
            put32(a + 4, interleave_signs(signs, 8));
            b[0] = blk[2 + 64 + sub];
            b[1] = blk[2 + 64 + 8 + sub];
            if (sub == 0)
                copy_bytes(c, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<18>(const u8 *blk, int sub, u8 *a,
                                                     u8 *b, u8 *c) -> void
        {
            copy_bytes(a, blk + 2 + 8 * sub, 8);

            copy_bytes(b, blk + 2 + 64 + 4 * sub, 4);
            if (sub == 0)
                copy_bytes(c, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<20>(const u8 *blk, int, u8 *a, u8 *b,
                                                     u8 *) -> void
        {
            const u8 *qs = blk + 2;
            for (int k = 0; k < 8; ++k)
            {
                a[k] = (u8)((qs[2 * k] & 0x0Fu) | ((qs[2 * k + 1] & 0x0Fu) << 4));
                a[8 + k] = (u8)((qs[2 * k] >> 4) | (qs[2 * k + 1] & 0xF0u));
            }
            copy_bytes(b, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<19>(const u8 *blk, int sub, u8 *a,
                                                     u8 *b, u8 *c) -> void
        {
            copy_bytes(a, blk + 2 + 4 * sub, 4);
            copy_bytes(b, blk + 2 + 32 + 2 * sub, 2);
            if (sub == 0)
                copy_bytes(c, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<42>(const u8 *blk, int sub, u8 *a, u8 *,
                                                     u8 *c) -> void
        {
            copy_bytes(a, blk + 2 + 8 * sub, 8);
            if (sub == 0)
                copy_bytes(c, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<40>(const u8 *blk, int sub, u8 *a,
                                                     u8 *b, u8 *) -> void
        {
            const u8 *qs = blk + 4 + 16 * sub;
            for (int i = 0; i < 2; ++i)
            {
                const u8 *s = qs + 8 * i;
                u8 *d = a + 8 * i;
                for (int k = 0; k < 4; ++k)
                {
                    d[k] = (u8)((s[2 * k] & 0x0Fu) | ((s[2 * k + 1] & 0x0Fu) << 4));
                    d[4 + k] = (u8)((s[2 * k] >> 4) | (s[2 * k + 1] & 0xF0u));
                }
            }
            copy_bytes(b, blk + 2 * sub, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<39>(const u8 *blk, int, u8 *a, u8 *b,
                                                     u8 *) -> void
        {
            const u8 *qs = blk + 1;
            for (int k = 0; k < 8; ++k)
            {
                a[k] = (u8)((qs[2 * k] & 0x0Fu) | ((qs[2 * k + 1] & 0x0Fu) << 4));
                a[8 + k] = (u8)((qs[2 * k] >> 4) | (qs[2 * k + 1] & 0xF0u));
            }
            b[0] = blk[0];
        }
        template <>
        __device__ __forceinline__ fn split_part<6>(const u8 *blk, int, u8 *a, u8 *b,
                                                    u8 *) -> void
        {
            const u8 *qs = blk + 6;
            for (int k = 0; k < 8; ++k)
            {
                a[k] = (u8)((qs[2 * k] & 0x0Fu) | ((qs[2 * k + 1] & 0x0Fu) << 4));
                a[8 + k] = (u8)((qs[2 * k] >> 4) | (qs[2 * k + 1] & 0xF0u));
            }
            copy_bytes(a + 16, blk + 2, 4);
            copy_bytes(b, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<7>(const u8 *blk, int, u8 *a, u8 *b,
                                                    u8 *) -> void
        {
            const u8 *qs = blk + 8;
            for (int k = 0; k < 8; ++k)
            {
                a[k] = (u8)((qs[2 * k] & 0x0Fu) | ((qs[2 * k + 1] & 0x0Fu) << 4));
                a[8 + k] = (u8)((qs[2 * k] >> 4) | (qs[2 * k + 1] & 0xF0u));
            }
            copy_bytes(a + 16, blk + 4, 4);
            copy_bytes(b, blk, 4);
        }
        template <>
        __device__ __forceinline__ fn split_part<8>(const u8 *blk, int, u8 *a, u8 *b,
                                                    u8 *) -> void
        {
            copy_bytes(a, blk + 2, 32);
            copy_bytes(b, blk, 2);
        }
        template <>
        __device__ __forceinline__ fn split_part<12>(const u8 *blk, int sub, u8 *a,
                                                     u8 *b, u8 *c) -> void
        {
            const u8 *sc = blk + 4;
            const int j64 = sub >> 1, hi = sub & 1;
            const u8 *qs = blk + 16 + 32 * j64;
            for (int k = 0; k < 16; ++k)
            {
                const u8 q0 = hi ? (qs[2 * k] >> 4) : (qs[2 * k] & 0x0Fu);
                const u8 q1 = hi ? (qs[2 * k + 1] >> 4) : (qs[2 * k + 1] & 0x0Fu);
                a[k] = (u8)(q0 | (q1 << 4));
            }
            b[0] = (u8)(sub < 4 ? (sc[sub] & 63)
                                : ((sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4)));
            b[1] = (u8)(sub < 4 ? (sc[sub + 4] & 63)
                                : ((sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4)));
            if (sub == 0)
                copy_bytes(c, blk, 4);
        }
        template <>
        __device__ __forceinline__ fn split_part<13>(const u8 *blk, int sub, u8 *a,
                                                     u8 *b, u8 *c) -> void
        {
            const u8 *sc = blk + 4;
            const u8 *qh = blk + 16;
            const int j64 = sub >> 1, hi = sub & 1;
            const u8 *qs = blk + 48 + 32 * j64;
            for (int k = 0; k < 16; ++k)
            {
                const u8 q0 = hi ? (qs[2 * k] >> 4) : (qs[2 * k] & 0x0Fu);
                const u8 q1 = hi ? (qs[2 * k + 1] >> 4) : (qs[2 * k + 1] & 0x0Fu);
                a[k] = (u8)(q0 | (q1 << 4));
            }
            u32 hb = 0;
            for (int k = 0; k < 32; ++k)
                hb |= ((u32)((qh[k] >> sub) & 1u)) << k;
            put32(a + 16, hb);
            b[0] = (u8)(sub < 4 ? (sc[sub] & 63)
                                : ((sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4)));
            b[1] = (u8)(sub < 4 ? (sc[sub + 4] & 63)
                                : ((sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4)));
            if (sub == 0)
                copy_bytes(c, blk, 4);
        }

        template <int qtype>
        struct fmt;

        template <class self, int qtype, class block_type, int qk_v, int a_v, int b_v,
                  int c_v, int grid_w>
        struct fmt_base
        {
            static cx int qk = qk_v, parts_n = qk_v / QK8_1,
                          block_bytes = (int)sizeof(block_type), grid_words = grid_w;
            static cx int a_bytes = a_v, b_bytes = b_v, c_bytes = c_v;

            static cx bool has_bias =
                qtype == 7 || qtype == 19 || qtype == 12 || qtype == 13;
            static cx bool same_scale = qtype == 6 || qtype == 7 || qtype == 8 || qtype == 12 || qtype == 13 || qtype == 16 || qtype == 18 || qtype == 19 || qtype == 20 || qtype == 42 || qtype == 39;
            static __host__ __device__ cx fn unit_bytes(int n_in, int unit_rows)
                -> size_t
            {
                return ((size_t)unit_rows * ((size_t)(n_in / QK8_1) * (a_bytes + b_bytes) + (size_t)(n_in / qk) * c_bytes) + 15) / 16 * 16;
            }

            static __device__ __forceinline__ fn decode(const u8 *m, int unit_rows,
                                                        int row, int row_parts, int i,
                                                        const u32 *g) -> part_t
            {
                const unsigned k = (unsigned)i / parts_n,
                               r = (unsigned)row % unit_rows;
                const u8 *u = m + (size_t)((unsigned)row / unit_rows) * unit_bytes(row_parts * QK8_1, unit_rows);
                const unsigned at =
                    (k * unit_rows + r) * parts_n + (unsigned)i % parts_n;
                return self::decode_raw(
                    sec{u + at * a_bytes,
                        u + (unsigned)(unit_rows * row_parts * a_bytes) + at * b_bytes,
                        u + (unsigned)(unit_rows * row_parts * (a_bytes + b_bytes)) + (k * unit_rows + r) * c_bytes},
                    g);
            }
            static __device__ __forceinline__ fn dot(const u8 *m, int unit_rows,
                                                     int row, int row_parts,
                                                     const block_q8_1 *y, int i,
                                                     const u32 *g) -> float
            {
                return part_dot<same_scale, has_bias>(
                    decode(m, unit_rows, row, row_parts, i, g), y[i]);
            }
        };

        template <>
        struct fmt<16> : fmt_base<fmt<16>, 16, block_iq2_xxs, 256, 8, 0, 2, 256>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(iq2xxs_grid);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_iq2_xxs(s, g);
            }
        };
        template <>
        struct fmt<17> : fmt_base<fmt<17>, 17, block_iq2_xs, 256, 8, 1, 2, 512>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(iq2xs_grid);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_iq2_xs(s, g);
            }
        };
        template <>
        struct fmt<22> : fmt_base<fmt<22>, 22, block_iq2_s, 256, 8, 2, 2, 1024>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(iq2s_grid);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_iq2_s(s, g);
            }
        };
        template <>
        struct fmt<19> : fmt_base<fmt<19>, 19, block_iq1_s, 256, 4, 2, 2, 2048>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(iq1s_grid_gpu);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_iq1_s(s, g);
            }
        };
        template <>
        struct fmt<18> : fmt_base<fmt<18>, 18, block_iq3_xxs, 256, 8, 4, 2, 256>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(iq3xxs_grid);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_iq3_xxs(s, g);
            }
        };
        template <>
        struct fmt<20> : fmt_base<fmt<20>, 20, block_iq4_nl, 32, 16, 2, 0, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_iq4_nl(s, g);
            }
        };
        template <>
        struct fmt<42> : fmt_base<fmt<42>, 42, block_q2_0, 64, 8, 0, 2, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_q2_0(s, g);
            }
        };

        template <>
        struct fmt<40> : fmt_base<fmt<40>, 40, block_nvfp4, 64, 16, 2, 0, 128>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_nvfp4(s, g);
            }
        };
        template <>
        struct fmt<39> : fmt_base<fmt<39>, 39, block_mxfp4, 32, 16, 1, 0, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_mxfp4(s, g);
            }
        };
        template <>
        struct fmt<6> : fmt_base<fmt<6>, 6, block_q5_0, 32, 20, 2, 0, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_q5_0(s, g);
            }
        };
        template <>
        struct fmt<7> : fmt_base<fmt<7>, 7, block_q5_1, 32, 20, 4, 0, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_q5_1(s, g);
            }
        };
        template <>
        struct fmt<8> : fmt_base<fmt<8>, 8, block_q8_0, 32, 32, 2, 0, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_q8_0(s, g);
            }
        };
        template <>
        struct fmt<12> : fmt_base<fmt<12>, 12, block_q4_K, 256, 16, 2, 4, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_q4_k(s, g);
            }
        };
        template <>
        struct fmt<13> : fmt_base<fmt<13>, 13, block_q5_K, 256, 20, 2, 4, 0>
        {
            static __device__ __forceinline__ fn grid() -> const u32 *
            {
                return (const u32 *)(nullptr);
            }
            static __device__ __forceinline__ fn decode_raw(sec s, const u32 *g)
                -> part_t
            {
                return decode_q5_k(s, g);
            }
        };

        __device__ __forceinline__ fn float_to_ue4m3(float x) -> u8
        {
            if (!(x > 0.0f))
                return 0u;
            if (x >= 224.0f)
                return 126u;
            if (x < 0x1p-7f)
                return (u8)min(7, max(1, __float2int_rn(x * 1024.0f)));
            const u32 r = __float_as_uint(x) + (1u << 19);
            const int e = (int)((r >> 23) & 0xFFu) - 119;
            const int m = (int)((r >> 20) & 7u);
            if (e < 1)
                return (u8)min(7, max(1, __float2int_rn(x * 1024.0f)));
            if (e >= 15)
                return (u8)((15 << 3) | min(6, m));
            return (u8)((e << 3) | m);
        }

        __device__ __forceinline__ fn fp4_code(float v) -> u8
        {
            const float a = fabsf(v);
            const u8 m = a < 0.5f    ? 0u
                         : a < 1.5f  ? 1u
                         : a < 2.5f  ? 2u
                         : a < 3.5f  ? 3u
                         : a < 5.0f  ? 4u
                         : a < 7.0f  ? 5u
                         : a < 10.0f ? 6u
                                     : 7u;
            return m ? (u8)(m | (v < 0.0f ? 8u : 0u)) : 0u;
        }

        __global__ fn repack_q8_nvfp4_kernel(const u8 *__restrict__ raw,
                                             u8 *__restrict__ out, int n_in, int rows,
                                             int unit_rows, float scale_mult) -> void
        {
            using fmt_t = fmt<40>;
            const int row_parts = n_in / QK8_1;
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= (size_t)rows * row_parts)
                return;
            const int row = (int)(i / row_parts), part = (int)(i % row_parts),
                      k = part / fmt_t::parts_n, r = row % unit_rows;
            const u8 *blk = raw + ((size_t)row * row_parts + part) * 34;
            const float d = half_at(blk) * scale_mult;
            const i8 *qs = (const i8 *)(blk + 2);
            u8 *u =
                out + (size_t)(row / unit_rows) * fmt_t::unit_bytes(n_in, unit_rows);
            const size_t at =
                (size_t)(k * unit_rows + r) * fmt_t::parts_n + part % fmt_t::parts_n;
            u8 *a = u + at * fmt_t::a_bytes;
            u8 *b = u + (size_t)unit_rows * row_parts * fmt_t::a_bytes + at * fmt_t::b_bytes;
            for (int half = 0; half < 2; ++half)
            {
                float amax = 0.0f;
                for (int j = 0; j < 16; ++j)
                    amax = fmaxf(amax, fabsf(d * (float)qs[16 * half + j]));
                const u8 sc = float_to_ue4m3(amax * (1.0f / 12.0f));
                b[half] = sc;
                const float s = ue4m3_half(sc);
                const float inv = s > 0.0f ? __fdividef(1.0f, s) : 0.0f;
                for (int j = 0; j < 8; ++j)
                {
                    const u8 c0 = fp4_code(d * (float)qs[16 * half + 2 * j] * inv);
                    const u8 c1 = fp4_code(d * (float)qs[16 * half + 2 * j + 1] * inv);
                    a[8 * half + j] = (u8)(c0 | (c1 << 4));
                }
            }
            if (r == unit_rows - 1 && part == row_parts - 1)
                for (size_t z =
                         (size_t)unit_rows * ((size_t)row_parts * (fmt_t::a_bytes + fmt_t::b_bytes));
                     z < fmt_t::unit_bytes(n_in, unit_rows); ++z)
                    u[z] = 0;
        }

        template <int qtype>
        __global__ fn repack_kernel(const u8 *__restrict__ raw, u8 *__restrict__ out,
                                    int n_in, int rows, int unit_rows) -> void
        {
            using fmt_t = fmt<qtype>;
            const int row_parts = n_in / QK8_1;
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= (size_t)rows * row_parts)
                return;
            const int row = (int)(i / row_parts), part = (int)(i % row_parts),
                      k = part / fmt_t::parts_n, r = row % unit_rows;
            const u8 *blk = raw + (size_t)row * (n_in / fmt_t::qk) * fmt_t::block_bytes + (size_t)k * fmt_t::block_bytes;
            u8 *u =
                out + (size_t)(row / unit_rows) * fmt_t::unit_bytes(n_in, unit_rows);
            const size_t at =
                (size_t)(k * unit_rows + r) * fmt_t::parts_n + part % fmt_t::parts_n;
            split_part<qtype>(
                blk, part % fmt_t::parts_n, u + at * fmt_t::a_bytes,
                u + (size_t)unit_rows * row_parts * fmt_t::a_bytes + at * fmt_t::b_bytes,
                u + (size_t)unit_rows * row_parts * (fmt_t::a_bytes + fmt_t::b_bytes) + (size_t)(k * unit_rows + r) * fmt_t::c_bytes);
            if (r == unit_rows - 1 && part == row_parts - 1)
                for (size_t z =
                         (size_t)unit_rows * ((size_t)row_parts * (fmt_t::a_bytes + fmt_t::b_bytes) + (size_t)(n_in / fmt_t::qk) * fmt_t::c_bytes);
                     z < fmt_t::unit_bytes(n_in, unit_rows); ++z)
                    u[z] = 0;
        }

        template <int qtype>
        __device__ __forceinline__ fn stage_grid(u32 *s) -> void
        {
            cx int grid_n = fmt<qtype>::grid_words;

            if cx (qtype == 16 || qtype == 17 || qtype == 22)
            {
                const u64 *from = (const u64 *)fmt<qtype>::grid();
                for (int i = threadIdx.x; i < grid_n; i += blockDim.x)
                    s[i] = grid_codes(from[i]);
            }
            else if cx (qtype == 40)
            {
                for (int i = threadIdx.x; i < 128; i += blockDim.x)
                    s[i] = __float_as_uint(ue4m3_half((u8)i));
            }
            else if cx (grid_n > 0)
            {
                const u32 *from = fmt<qtype>::grid();
                for (int i = threadIdx.x; i < grid_n; i += blockDim.x)
                    s[i] = from[i];
            }
        }
        template <int qtype>
        cx int shared_grid = fmt<qtype>::grid_words > 0 ? fmt<qtype>::grid_words : 1;

        template <int qtype>
        cx int gu_unit = fmt<qtype>::parts_n * gu_rows == warp_size ? gu_rows : 1;

        __global__ fn quantize_q8_1_kernel(const float *__restrict__ x,
                                           block_q8_1 *__restrict__ y, int n, int rows)
            -> void
        {
            const int ib = blockIdx.x * blockDim.y + threadIdx.y;
            if (ib >= rows * (n / QK8_1))
                return;
            const float xi = x[(size_t)ib * QK8_1 + threadIdx.x];
            const float amax = warp_max(fabsf(xi));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
            const i8 q = (i8)__float2int_rn(xi * id);
            const int sum = warp_sum((int)q);
            y[ib].qs[threadIdx.x] = q;
            if (threadIdx.x == 0)
                y[ib].ds = make_half2(__float2half(d), __float2half(d * sum));
        }

        __device__ __forceinline__ fn stage_q8_1(block_q8_1 *dst, const block_q8_1 *src,
                                                 int blocks) -> void
        {
            const int *from = (const int *)src;
            int *to = (int *)dst;
            for (int i = threadIdx.x; i < blocks * (int)(sizeof(block_q8_1) / 4);
                 i += block_threads)
                to[i] = from[i];
        }

        template <int qtype, int iter>
        __global__ fn __launch_bounds__(block_threads, EXPERT_BPS)
            gate_up_kernel(const u8 *__restrict__ arena, const i64 *__restrict__ slot,
                           const i32 *__restrict__ ids,
                           const block_q8_1 *__restrict__ xq, float *__restrict__ gu,
                           int n_in, int n_out, int n_used, int per_token, i32 *miss,
                           const float *__restrict__ weights) -> void
        {
            extern __shared__ block_q8_1 sy[];
            const int token = blockIdx.x / per_token, lane = threadIdx.x % warp_size;
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            stage_grid<qtype>(s_grid);
            stage_q8_1(sy, xq + (size_t)token * (n_in / QK8_1), n_in / QK8_1);
            __syncthreads();
            const int parts = n_in / fmt<qtype>::qk * fmt<qtype>::parts_n,
                      groups = (n_out + gu_rows - 1) / gu_rows;
            cx int unit_rows = gu_unit<qtype>;
            for (int u = (blockIdx.x % per_token) * warps + threadIdx.x / warp_size;
                 u < groups * n_used; u += per_token * warps)
            {
                const int pair = token * n_used + u / groups,
                          row0 = u % groups * gu_rows;

                if (weights && weights[pair] == 0.0f)
                    continue;
                const i64 at = slot[ids[pair]];
                if (at < 0)
                {
                    miss[0] = 1;
                    continue;
                }
                const u8 *mat = arena + at;
                float acc[gu_rows] = {};
                if cx (iter > 0)
                {
#pragma unroll
                    for (int k = 0; k < iter; ++k)
                    {
                        const int i = lane + k * warp_size, r = i / parts;
                        const float d = fmt<qtype>::dot(mat, unit_rows, row0 + r, parts,
                                                        sy, i % parts, s_grid);
#pragma unroll
                        for (int j = 0; j < gu_rows; ++j)
                            acc[j] += r == j ? d : 0.0f;
                    }
                }
                else
                {
                    for (int i = lane; i < gu_rows * parts; i += warp_size)
                    {
                        const int r = i / parts;
                        const float d =
                            row0 + r < n_out
                                ? fmt<qtype>::dot(mat, unit_rows, row0 + r, parts, sy,
                                                  i % parts, s_grid)
                                : 0.0f;
#pragma unroll
                        for (int j = 0; j < gu_rows; ++j)
                            acc[j] += r == j ? d : 0.0f;
                    }
                }
#pragma unroll
                for (int j = 0; j < gu_rows; ++j)
                {
                    const float sum = warp_sum(acc[j]);
                    if (lane == 0 && row0 + j < n_out)
                        gu[(size_t)pair * n_out + row0 + j] = sum;
                }
            }
        }

        __global__ fn situ_quantize_kernel(const float *__restrict__ gu,
                                           const float *__restrict__ scale,
                                           const i32 *__restrict__ ids,
                                           const float *__restrict__ weights,
                                           block_q8_1 *__restrict__ act, int n_ff,
                                           float beta, float inv_beta, float lb,
                                           float inv_lb) -> void
        {
            const int pair = blockIdx.y, ib = blockIdx.x * blockDim.y + threadIdx.y;
            if (ib >= n_ff / QK8_1 || (weights && weights[pair] == 0.0f))
                return;
            const int i = ib * QK8_1 + threadIdx.x;
            const float *row = gu + (size_t)pair * 2 * n_ff;
            const float s = scale[ids[pair]];
            const float g = row[i] * s, u = row[n_ff + i] * s;
            const float t = lb > 0.0f ? lb * fast_tanhf(u * inv_lb) : u;
            const float v = beta * fast_tanhf(g * inv_beta) * fast_sigmoidf(g) * t;
            const float amax = warp_max(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
            const i8 q = (i8)__float2int_rn(v * id);
            const int sum = warp_sum((int)q);
            block_q8_1 &y = act[(size_t)pair * (n_ff / QK8_1) + ib];
            y.qs[threadIdx.x] = q;
            if (threadIdx.x == 0)
                y.ds = make_half2(__float2half(d), __float2half(d * sum));
        }

        template <int qtype, int iter>
        __global__ fn __launch_bounds__(block_threads, EXPERT_BPS)
            down_kernel(const u8 *__restrict__ arena, const i64 *__restrict__ slot,
                        size_t down_at, const i32 *__restrict__ ids,
                        const float *__restrict__ weights,
                        const float *__restrict__ scale,
                        const block_q8_1 *__restrict__ act, float *__restrict__ out,
                        int n_in, int n_out, int n_used, int per_token,
                        ink_residual tail) -> void
        {
            extern __shared__ block_q8_1 sy[];
            __shared__ i64 s_at[max_used];
            __shared__ float s_w[max_used];
            const int token = blockIdx.x / per_token, lane = threadIdx.x % warp_size,
                      nb = n_in / QK8_1;
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            stage_grid<qtype>(s_grid);
            stage_q8_1(sy, act + (size_t)token * n_used * nb, n_used * nb);
            if ((int)threadIdx.x < n_used)
            {
                const int pair = token * n_used + threadIdx.x, e = ids[pair];
                s_at[threadIdx.x] = slot[e];
                s_w[threadIdx.x] = slot[e] < 0 ? 0.0f : weights[pair] * scale[e];
            }
            __syncthreads();
            const int parts = n_in / fmt<qtype>::qk * fmt<qtype>::parts_n;
            const int p0 = tail.x ? tail.pos[0] : 0;
            for (int row = (blockIdx.x % per_token) * warps + threadIdx.x / warp_size;
                 row < n_out; row += per_token * warps)
            {
                ink_residual_in rin{};
                if (tail.x && lane == 0)
                    rin = ink_residual_load(tail, row, n_out, p0);
                float acc = 0.0f;
                if cx (iter > 0)
                {
#pragma unroll
                    for (int j = 0; j < iter; ++j)
                    {
                        const int i = lane + j * warp_size, k = i / parts;
                        if (s_w[k] != 0.0f)
                            acc += s_w[k] * fmt<qtype>::dot(arena + s_at[k] + down_at, 1, row,
                                                            parts, sy + k * nb, i % parts,
                                                            s_grid);
                    }
                }
                else
                {
                    for (int i = lane; i < n_used * parts; i += warp_size)
                    {
                        const int k = i / parts;
                        if (s_w[k] != 0.0f)
                            acc += s_w[k] * fmt<qtype>::dot(arena + s_at[k] + down_at, 1, row,
                                                            parts, sy + k * nb, i % parts,
                                                            s_grid);
                    }
                }
                acc = warp_sum(acc);

                if (lane == 0 && tail.x)
                    ink_residual_store(tail, rin, acc, row, n_out, p0);
                else if (lane == 0)
                    out[(size_t)token * n_out + row] = acc;
            }
        }

        __device__ __forceinline__ fn stage_split(int4 *q0, int4 *q1, float2 *ds,
                                                  const block_q8_1 *src, int n_parts)
            -> void
        {
            for (int i = threadIdx.x; i < n_parts * 8; i += blockDim.x)
            {
                const int v = ((const int *)src[i / 8].qs)[i % 8];
                ((int *)(i % 8 < 4 ? q0 : q1))[i / 8 * 4 + i % 4] = v;
            }
            for (int i = threadIdx.x; i < n_parts; i += blockDim.x)
                ds[i] = __half22float2(src[i].ds);
        }

        template <bool has_bias, bool same_scale = false>
        __device__ __forceinline__ fn part_dot_split(const part_t &p, int4 a, int4 b,
                                                     float2 ds) -> float
        {
            int lo = LITOR_DP4A(p.w[0], a.x, 0), hi = LITOR_DP4A(p.w[4], b.x, 0);
            lo = LITOR_DP4A(p.w[1], a.y, lo);
            hi = LITOR_DP4A(p.w[5], b.y, hi);
            lo = LITOR_DP4A(p.w[2], a.z, lo);
            hi = LITOR_DP4A(p.w[6], b.z, hi);
            lo = LITOR_DP4A(p.w[3], a.w, lo);
            hi = LITOR_DP4A(p.w[7], b.w, hi);
            const float v = same_scale
                                ? (ds.x * p.s0) * (float)(lo + hi)
                                : ds.x * (p.s0 * (float)lo + p.s1 * (float)hi);
            if cx (has_bias)
                return v + ds.y * p.bias;
            return v;
        }

        cx int down_max_parts = unroll_parts * warp_size;
        cx int df_threads = 256, df_warps = df_threads / warp_size;

        template <int qtype, int fixed_parts, int W = df_warps,
                  int max_p = down_max_parts>
        __global__ fn __launch_bounds__(W * warp_size, W == 8 ? EXPERT_BPS : (W == 4 ? 8 : 12))
            down_fast_kernel(const u8 *__restrict__ arena, const i64 *__restrict__ slot,
                             size_t down_at, const i32 *__restrict__ ids,
                             const float *__restrict__ weights,
                             const float *__restrict__ scale,
                             const block_q8_1 *__restrict__ act,
                             float *__restrict__ out, int n_out, int n_used,
                             int per_token, ink_residual tail) -> void
        {
            using fmt_t = fmt<qtype>;
            cx int df_t = W * warp_size;
            cx int up_n = max_p / warp_size;
            __shared__ int4 s_q0[max_p], s_q1[max_p];
            __shared__ float2 s_ds[max_p];
            __shared__ const u8 *s_mat[max_used];
            __shared__ float s_w[max_used];
            __shared__ int s_src[max_used], s_n_act;
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            stage_grid<qtype>(s_grid);
            if (threadIdx.x == 0)
            {
                int na = 0;
                for (int k = 0; k < n_used; ++k)
                {
                    const int e = ids[k];
                    const i64 at = slot[e];
                    const float wk = at < 0 ? 0.0f : weights[k] * scale[e];
                    if (wk != 0.0f)
                    {
                        s_mat[na] = arena + at + down_at;
                        s_w[na] = wk;
                        s_src[na] = k;
                        ++na;
                    }
                }
                s_n_act = na;
            }
            __syncthreads();
            const int n_act = s_n_act, total = n_act * fixed_parts;
            for (int i = threadIdx.x; i < total * 8; i += df_t)
            {
                const int idx = i >> 3, k = idx / fixed_parts, p = idx % fixed_parts,
                          w = i & 7;
                const int v = ((const int *)act[s_src[k] * fixed_parts + p].qs)[w];
                ((int *)(w < 4 ? s_q0 : s_q1))[idx * 4 + (w & 3)] = v;
            }
            for (int i = threadIdx.x; i < total; i += df_t)
            {
                const int k = i / fixed_parts, p = i % fixed_parts;
                const float2 ds = __half22float2(act[s_src[k] * fixed_parts + p].ds);
                const float wk = s_w[k];
                s_ds[i] = make_float2(ds.x * wk, ds.y * wk);
            }
            __syncthreads();
            const int lane = threadIdx.x % warp_size;
            const int p0 = tail.x ? tail.pos[0] : 0;
            int kj[up_n], pj[up_n];
#pragma unroll
            for (int j = 0; j < up_n; ++j)
            {
                const int i = lane + j * warp_size;
                kj[j] = i / fixed_parts;
                pj[j] = i % fixed_parts;
            }
            for (int row = blockIdx.x * W + threadIdx.x / warp_size; row < n_out;
                 row += per_token * W)
            {
                float acc = 0.0f;
                if (total == max_p)
                {
#pragma unroll
                    for (int j = 0; j < up_n; ++j)
                    {
                        const int i = lane + j * warp_size;
                        acc += part_dot_split<fmt_t::has_bias, fmt_t::same_scale>(
                            fmt_t::decode(s_mat[kj[j]], 1, row, fixed_parts, pj[j],
                                          s_grid),
                            s_q0[i], s_q1[i], s_ds[i]);
                    }
                }
                else
                {
                    for (int i = lane; i < total; i += warp_size)
                    {
                        const int k = i / fixed_parts, p = i % fixed_parts;
                        acc += part_dot_split<fmt_t::has_bias, fmt_t::same_scale>(
                            fmt_t::decode(s_mat[k], 1, row, fixed_parts, p, s_grid),
                            s_q0[i], s_q1[i], s_ds[i]);
                    }
                }
                acc = warp_sum(acc);
                if (lane == 0)
                {
                    if (tail.x)
                    {
                        const ink_residual_in rin =
                            ink_residual_load(tail, row, n_out, p0);
                        ink_residual_store(tail, rin, acc, row, n_out, p0);
                    }
                    else
                    {
                        out[row] = acc;
                    }
                }
            }
        }

        template <int qtype, int W = warps>
        __global__ fn __launch_bounds__(W * warp_size, W == 8 ? EXPERT_BPS : 8)
            gate_up_lanes_kernel(const u8 *__restrict__ arena,
                                 const i64 *__restrict__ slot,
                                 const i32 *__restrict__ ids,
                                 const block_q8_1 *__restrict__ xq,
                                 float *__restrict__ gu, int n_out, int n_used,
                                 int per_token, i32 *miss,
                                 const float *__restrict__ weights) -> void
        {
            using fmt_t = fmt<qtype>;
            static_assert(fmt_t::parts_n * gu_rows == warp_size,
                          "a warp is GU_ROWS rows of PARTS lanes");
            cx int parts_n = unroll_parts * fmt_t::parts_n;
            __shared__ int4 s_q0[parts_n], s_q1[parts_n];
            __shared__ float2 s_ds[parts_n];
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            __shared__ const u8 *s_mat[max_used];
            __shared__ int s_pair[max_used], s_n_act;
            const int token = blockIdx.x / per_token, lane = threadIdx.x % warp_size,
                      r = lane / fmt_t::parts_n, j = lane % fmt_t::parts_n;
            stage_grid<qtype>(s_grid);
            stage_split(s_q0, s_q1, s_ds, xq + (size_t)token * parts_n, parts_n);
            if (threadIdx.x == 0)
            {
                int na = 0;
                for (int k = 0; k < n_used; ++k)
                {
                    const int pair = token * n_used + k;
                    if (weights && weights[pair] == 0.0f)
                        continue;
                    const i64 at = slot[ids[pair]];
                    if (at < 0)
                    {
                        miss[0] = 1;
                        continue;
                    }
                    s_mat[na] = arena + at;
                    s_pair[na] = pair;
                    ++na;
                }
                s_n_act = na;
            }
            __syncthreads();
            const int groups = n_out / gu_rows, n_act = s_n_act;
            for (int u = (blockIdx.x % per_token) * W + threadIdx.x / warp_size;
                 u < groups * n_act; u += per_token * W)
            {
                const int idx = u / groups, pair = s_pair[idx],
                          row = u % groups * gu_rows + r;
                const u8 *w = s_mat[idx];
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < unroll_parts; ++k)
                {
                    const int p = k * fmt_t::parts_n + j;
                    acc += part_dot_split<fmt_t::has_bias, fmt_t::same_scale>(
                        fmt_t::decode(w, gu_rows, row, parts_n, p, s_grid), s_q0[p],
                        s_q1[p], s_ds[p]);
                }
#pragma unroll
                for (int o = 1; o < fmt_t::parts_n; o <<= 1)
                    acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (j == 0)
                    gu[(size_t)pair * n_out + row] = acc;
            }
        }

        cx int union_max = 4;
        struct union_t
        {
            int n;
            i64 at[warp_size];

            i8 pair[warp_size][union_max];
        };

        __device__ __forceinline__ fn match_any(int e) -> unsigned
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            return __match_any_sync(0xffffffffu, e);
#else
            unsigned same = 0;
#pragma unroll
            for (int o = 0; o < warp_size; ++o)
                same |= (unsigned)(__shfl_sync(0xffffffffu, e, o) == e) << o;
            return same;
#endif
        }

        __device__ __forceinline__ fn make_union(union_t &u,
                                                 const i32 *__restrict__ ids,
                                                 const i64 *__restrict__ slot,
                                                 int n_pairs, int n_used) -> void
        {
            if (threadIdx.x < warp_size)
            {
                const int l = threadIdx.x;

                const int e = l < n_pairs ? ids[l] : -1 - l;
                const unsigned same = match_any(e), below = (1u << l) - 1;

                const bool lead = l < n_pairs && (same & below) == 0;
                const unsigned leads = __ballot_sync(0xffffffffu, lead);
                const int k = __popc(leads & below);
                if (lead)
                {
                    u.at[k] = slot[e];
#pragma unroll
                    for (int t = 0; t < union_max; ++t)
                        u.pair[k][t] = -1;
                }
                __syncwarp();
                const int mine = __shfl_sync(0xffffffffu, k, __ffs(same) - 1);
                if (l < n_pairs)
                    u.pair[mine][l / n_used] = (i8)l;
                if (l == 0)
                    u.n = __popc(leads);
            }
            __syncthreads();
        }

        template <int qtype>
        __global__ fn __launch_bounds__(block_threads, EXPERT_BPS)
            gate_up_union_kernel(const u8 *__restrict__ arena,
                                 const i64 *__restrict__ slot,
                                 const i32 *__restrict__ ids,
                                 const block_q8_1 *__restrict__ xq,
                                 float *__restrict__ gu, int n_out, int n_used,
                                 int n_tokens, i32 *miss) -> void
        {
            using fmt_t = fmt<qtype>;
            static_assert(fmt_t::parts_n * gu_rows == warp_size,
                          "a warp is GU_ROWS rows of PARTS lanes");
            cx int parts_n = unroll_parts * fmt_t::parts_n;
            __shared__ int4 s_q0[union_max][parts_n], s_q1[union_max][parts_n];
            __shared__ float2 s_ds[union_max][parts_n];
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            __shared__ union_t s_u;
            const int lane = threadIdx.x % warp_size, r = lane / fmt_t::parts_n,
                      j = lane % fmt_t::parts_n;
            stage_grid<qtype>(s_grid);
            for (int t = 0; t < n_tokens; ++t)
                stage_split(s_q0[t], s_q1[t], s_ds[t], xq + (size_t)t * parts_n,
                            parts_n);
            make_union(s_u, ids, slot, n_tokens * n_used, n_used);
            const int groups = n_out / gu_rows;
            for (int unit = blockIdx.x * warps + threadIdx.x / warp_size;
                 unit < groups * s_u.n; unit += gridDim.x * warps)
            {
                const int ue = unit / groups, row = unit % groups * gu_rows + r;
                const i64 at = s_u.at[ue];
                if (at < 0)
                {
                    miss[0] = 1;
                    continue;
                }
                int pr[union_max];
#pragma unroll
                for (int t = 0; t < union_max; ++t)
                    pr[t] = s_u.pair[ue][t];
                const u8 *w = arena + at;
                float acc[union_max] = {};
#pragma unroll
                for (int k = 0; k < unroll_parts; ++k)
                {
                    const int p = k * fmt_t::parts_n + j;
                    const part_t d = fmt_t::decode(w, gu_rows, row, parts_n, p, s_grid);
#pragma unroll
                    for (int t = 0; t < union_max; ++t)
                        if (pr[t] >= 0)
                            acc[t] += part_dot_split<fmt_t::has_bias, fmt_t::same_scale>(
                                d, s_q0[t][p], s_q1[t][p], s_ds[t][p]);
                }
#pragma unroll
                for (int t = 0; t < union_max; ++t)
                {
                    if (pr[t] < 0)
                        continue;
                    float a = acc[t];
#pragma unroll
                    for (int o = 1; o < fmt_t::parts_n; o <<= 1)
                        a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (j == 0)
                        gu[(size_t)pr[t] * n_out + row] = a;
                }
            }
        }

        template <int qtype>
        __global__ fn __launch_bounds__(block_threads, EXPERT_BPS) down_union_kernel(
            const u8 *__restrict__ arena, const i64 *__restrict__ slot, size_t down_at,
            const i32 *__restrict__ ids, const float *__restrict__ weights,
            const float *__restrict__ scale, const block_q8_1 *__restrict__ act,
            float *__restrict__ out, int n_in, int n_out, int n_used, int n_tokens)
            -> void
        {
            extern __shared__ block_q8_1 sy[];
            __shared__ union_t s_u;

            __shared__ float s_w[warp_size];
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            const int lane = threadIdx.x % warp_size, nb = n_in / QK8_1,
                      n_pairs = n_tokens * n_used;
            stage_grid<qtype>(s_grid);
            stage_q8_1(sy, act, n_pairs * nb);
            if ((int)threadIdx.x < n_pairs)
            {
                const int e = ids[threadIdx.x];
                s_w[threadIdx.x] = slot[e] < 0 ? 0.0f : weights[threadIdx.x] * scale[e];
            }
            make_union(s_u, ids, slot, n_pairs, n_used);
            const int parts = n_in / fmt<qtype>::qk * fmt<qtype>::parts_n,
                      items = s_u.n * parts;
            for (int row = blockIdx.x * warps + threadIdx.x / warp_size; row < n_out;
                 row += gridDim.x * warps)
            {
                float acc[union_max] = {};
                for (int i = lane; i < items; i += warp_size)
                {
                    const int ue = i / parts, p = i - ue * parts;
                    const i64 at = s_u.at[ue];
                    if (at < 0)
                        continue;
                    const part_t d = fmt<qtype>::decode(arena + at + down_at, 1, row,
                                                        parts, p, s_grid);
#pragma unroll
                    for (int t = 0; t < union_max; ++t)
                    {
                        const int pr = s_u.pair[ue][t];
                        if (pr >= 0)
                            acc[t] +=
                            s_w[pr] * part_dot<fmt<qtype>::same_scale, fmt<qtype>::has_bias>(
                                          d, sy[pr * nb + p]);
                    }
                }
#pragma unroll
                for (int t = 0; t < union_max; ++t)
                {
                    if (t >= n_tokens)
                        break;
                    const float a = warp_sum(acc[t]);
                    if (lane == 0)
                        out[(size_t)t * n_out + row] = a;
                }
            }
        }

        fn lanes_on() -> bool
        {
            static const bool on = []
            {
                const char *v = std::getenv("LITOR_INK_LANES");
                return !v || *v != '0';
            }();
            return on;
        }

        fn row_blocks(int rows) -> unsigned
        {
            return (unsigned)((rows + quant_rows - 1) / quant_rows);
        }

        __global__ fn read_kernel(const u8 *__restrict__ arena,
                                  const i64 *__restrict__ slot,
                                  const i32 *__restrict__ ids, size_t offset,
                                  size_t chunks, int n_used, float *sink) -> void
        {
            int acc = 0;
            for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
                 i < chunks * n_used; i += (size_t)gridDim.x * blockDim.x)
            {
                const int k = (int)(i / chunks);
                const int4 v =
                    ((const int4 *)(arena + slot[ids[k]] + offset))[i % chunks];
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
            if (acc == 0x7f3a5c91)
                sink[0] = 1.0f;
        }

        __global__ fn group_kernel(const i32 *__restrict__ ids, i32 *__restrict__ order,
                                   i32 *__restrict__ lead, int pairs) -> void
        {
            __shared__ i32 s_id[group_pairs];
            for (int i = threadIdx.x; i < pairs; i += blockDim.x)
                s_id[i] = ids[i];
            __syncthreads();
            for (int i = threadIdx.x; i < pairs; i += blockDim.x)
            {
                const int e = s_id[i];
                int rank = 0, before = 0, same = 0;
                for (int j = 0; j < pairs; ++j)
                {
                    const int o = s_id[j];
                    rank += o < e || (o == e && j < i);
                    before += o == e && j < i;
                    same += o == e;
                }
                order[rank] = i;
                lead[rank] =
                    before % ink_group == 0 ? min(ink_group, same - before) : 0;
            }
        }

        template <int qtype>
        __global__ fn rows_kernel(const u8 *__restrict__ arena,
                                  const i64 *__restrict__ slot, size_t offset,
                                  const i32 *__restrict__ ids,
                                  const i32 *__restrict__ order,
                                  const i32 *__restrict__ lead,
                                  const block_q8_1 *__restrict__ x, int x_div,
                                  float *__restrict__ out, int n_in, int n_out,
                                  int per_unit, i32 *miss, int unit_rows) -> void
        {
            extern __shared__ block_q8_1 sy[];
            const int r = blockIdx.x / per_unit, kn = lead[r],
                      lane = threadIdx.x % warp_size, nb = n_in / QK8_1;
            if (kn == 0)
                return;
            int pair[ink_group];
#pragma unroll
            for (int j = 0; j < ink_group; ++j)
            {
                pair[j] = order[r + min(j, kn - 1)];
                if (j < kn)
                    stage_q8_1(sy + j * nb, x + (size_t)(pair[j] / x_div) * nb, nb);
            }
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            stage_grid<qtype>(s_grid);
            __syncthreads();
            const i64 at = slot[ids[pair[0]]];
            if (at < 0)
            {
                miss[0] = 1;
                return;
            }
            const int parts = n_in / QK8_1, groups = (n_out + gu_rows - 1) / gu_rows;
            for (int u = (blockIdx.x % per_unit) * warps + threadIdx.x / warp_size;
                 u < groups; u += per_unit * warps)
            {
                const int row0 = u * gu_rows;
                const u8 *mat = arena + at + offset;
                float acc[ink_group][gu_rows];
#pragma unroll
                for (int j = 0; j < ink_group; ++j)
#pragma unroll
                    for (int q = 0; q < gu_rows; ++q)
                        acc[j][q] = 0.0f;
                for (int i = lane; i < gu_rows * parts; i += warp_size)
                {
                    const int rr = i / parts, ip = i % parts;
                    if (row0 + rr >= n_out)
                        continue;
                    const part_t p = fmt<qtype>::decode(mat, unit_rows, row0 + rr,
                                                        parts, ip, s_grid);
#pragma unroll
                    for (int j = 0; j < ink_group; ++j)
                    {
                        if (j >= kn)
                            continue;
                        const float d =
                            part_dot<fmt<qtype>::same_scale, fmt<qtype>::has_bias>(
                                p, sy[j * nb + ip]);
#pragma unroll
                        for (int q = 0; q < gu_rows; ++q)
                            acc[j][q] += rr == q ? d : 0.0f;
                    }
                }
#pragma unroll
                for (int j = 0; j < ink_group; ++j)
#pragma unroll
                    for (int q = 0; q < gu_rows; ++q)
                    {
                        if (j >= kn)
                            continue;
                        const float sum = warp_sum(acc[j][q]);
                        if (lane == 0 && row0 + q < n_out)
                            out[(size_t)pair[j] * n_out + row0 + q] = sum;
                    }
            }
        }

        __global__ fn sum_kernel(const i32 *__restrict__ ids,
                                 const float *__restrict__ weights,
                                 const float *__restrict__ scale,
                                 const float *__restrict__ rows,
                                 float *__restrict__ out, int n_out, int n_used,
                                 size_t n) -> void
        {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const size_t token = i / n_out, row = i % n_out;
            float a = 0.0f;
            for (int k = 0; k < n_used; ++k)
            {
                const size_t pair = token * n_used + k;
                const float wp = weights[pair];
                if (wp != 0.0f)
                    a += wp * scale[ids[pair]] * rows[pair * n_out + row];
            }
            out[i] = a;
        }

        __global__ fn sum4_kernel(const i32 *__restrict__ ids,
                                  const float *__restrict__ weights,
                                  const float *__restrict__ scale,
                                  const float *__restrict__ rows,
                                  float *__restrict__ out, int n_out4, int n_used)
            -> void
        {
            __shared__ float s_w[max_used];
            const int token = blockIdx.y;
            if ((int)threadIdx.x < n_used)
            {
                const size_t pair = (size_t)token * n_used + threadIdx.x;
                s_w[threadIdx.x] = weights[pair] * scale[ids[pair]];
            }
            __syncthreads();
            const int col = blockIdx.x * blockDim.x + threadIdx.x;
            if (col >= n_out4)
                return;
            const float4 *r4 =
                (const float4 *)rows + (size_t)token * n_used * n_out4 + col;
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < n_used; ++k)
            {
                const float w = s_w[k];
                if (w == 0.0f)
                    continue;
                const float4 v = r4[(size_t)k * n_out4];
                a.x = fmaf(w, v.x, a.x);
                a.y = fmaf(w, v.y, a.y);
                a.z = fmaf(w, v.z, a.z);
                a.w = fmaf(w, v.w, a.w);
            }
            ((float4 *)out)[(size_t)token * n_out4 + col] = a;
        }

        fn unroll_on() -> bool
        {
            static const bool on = []
            {
                const char *v = std::getenv("LITOR_INK_UNROLL");
                return !v || *v != '0';
            }();
            return on;
        }

        cx int mm_m = 64, mm_n = 64, mm_k = 64, mm_ld = mm_k + 8, mm_threads = 128,
               max_experts = 256;
        cx int mq_n = 64;

        __global__ fn sort_kernel(const i32 *__restrict__ ids,
                                  const float *__restrict__ weights,
                                  i32 *__restrict__ order,
                                  i32 *__restrict__ bounds, int pairs, int n_expert)
            -> void
        {
            __shared__ int count[max_experts], cursor[max_experts];
            for (int i = threadIdx.x; i < n_expert; i += blockDim.x)
                count[i] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < pairs; i += blockDim.x)
                if (!weights || weights[i] != 0.0f)
                    atomicAdd(&count[ids[i]], 1);
            __syncthreads();

            __shared__ int wc[8], wt[8];
            const int tid = threadIdx.x;
            int orig_c = 0, orig_t = 0, inc_c = 0, inc_t = 0;
            if (tid < max_experts)
            {
                orig_c = tid < n_expert ? count[tid] : 0;
                orig_t = (orig_c + mq_n - 1) / mq_n;
                inc_c = orig_c;
                inc_t = orig_t;
                const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1)
                {
                    const int vc = __shfl_up_sync(0xffffffffu, inc_c, o);
                    const int vt = __shfl_up_sync(0xffffffffu, inc_t, o);
                    if (lane >= o)
                        inc_c += vc, inc_t += vt;
                }
                if (lane == 31)
                    wc[warp] = inc_c, wt[warp] = inc_t;
            }
            __syncthreads();
            if (tid < 32)
            {
                int vc = tid < 8 ? wc[tid] : 0;
                int vt = tid < 8 ? wt[tid] : 0;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1)
                {
                    const int pc = __shfl_up_sync(0xffffffffu, vc, o);
                    const int pt = __shfl_up_sync(0xffffffffu, vt, o);
                    if (tid >= o)
                        vc += pc, vt += pt;
                }
                if (tid < 8)
                    wc[tid] = vc, wt[tid] = vt;
            }
            __syncthreads();
            if (tid < n_expert)
            {
                const int warp = tid >> 5;
                const int bc = (warp > 0 ? wc[warp - 1] : 0) + inc_c - orig_c;
                const int bt = (warp > 0 ? wt[warp - 1] : 0) + inc_t - orig_t;
                cursor[tid] = bounds[tid] = bc;
                bounds[n_expert + 1 + tid] = bt;
                if (tid == n_expert - 1)
                {
                    bounds[n_expert] = bc + orig_c;
                    bounds[2 * n_expert + 1] = bt + orig_t;
                }
            }
            else if (tid == 0 && n_expert == 0)
            {
                bounds[0] = 0;
                bounds[1] = 0;
            }
            __syncthreads();
            for (int i = threadIdx.x; i < pairs; i += blockDim.x)
                if (!weights || weights[i] != 0.0f)
                    order[atomicAdd(&cursor[ids[i]], 1)] = i;
        }

        __device__ __forceinline__ fn situ_val(float g, float u, float beta,
                                               float inv_beta, float lb, float inv_lb)
            -> float
        {
            const float t = lb > 0.0f ? lb * fast_tanhf(u * inv_lb) : u;
            return beta * fast_tanhf(g * inv_beta) * fast_sigmoidf(g) * t;
        }

        __global__ fn situ_f16_kernel(const float *__restrict__ gu,
                                      const float *__restrict__ scale,
                                      const i32 *__restrict__ ids,
                                      const float *__restrict__ weights,
                                      __half *__restrict__ act, int n_ff, float beta,
                                      float inv_beta, float lb, float inv_lb) -> void
        {
            const int pair = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_ff || (weights && weights[pair] == 0.0f))
                return;
            const float *row = gu + (size_t)pair * 2 * n_ff;
            const float s = scale[ids[pair]];
            act[(size_t)pair * n_ff + i] = __float2half(
                situ_val(row[i] * s, row[n_ff + i] * s, beta, inv_beta, lb, inv_lb));
        }

        template <int qtype>
        __global__ fn __launch_bounds__(mm_threads)
            mma_kernel(const u8 *__restrict__ arena, const i64 *__restrict__ slot,
                       size_t offset, const i32 *__restrict__ order,
                       const i32 *__restrict__ bounds, const __half *__restrict__ x,
                       int x_div, float *__restrict__ y, int n_in, int n_out,
                       int unit_rows) -> void
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            using namespace nvcuda;

            __shared__ __align__(
                32) unsigned char tiles[2 * mm_n * mm_ld * sizeof(__half)];
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            __half(*sw)[mm_ld] = (__half(*)[mm_ld])tiles;
            __half(*sx)[mm_ld] =
                (__half(*)[mm_ld])(tiles + mm_n * mm_ld * sizeof(__half));
            const int e = blockIdx.y, r0 = bounds[e] + blockIdx.z * mm_m,
                      r1 = bounds[e + 1];
            if (r0 >= r1)
                return;
            const i64 at = slot[e];
            if (at < 0)
                return;
            stage_grid<qtype>(s_grid);
            const int rows = min(mm_m, r1 - r0), n0 = blockIdx.x * mm_n,
                      warp = threadIdx.x / warp_size, nch = (rows + 15) / 16;
            const u8 *grid_n = arena + at + offset;

            const int tr = threadIdx.x / 2, th = threadIdx.x % 2;
            const __half *xr =
                tr < rows ? x + (size_t)(order[r0 + tr] / x_div) * n_in : nullptr;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[mm_m / 16];
#pragma unroll
            for (int i = 0; i < mm_m / 16; ++i)
                wmma::fill_fragment(acc[i], 0.0f);
            for (int k0 = 0; k0 < n_in; k0 += mm_k)
            {
                __syncthreads();
                uint4 *dx = (uint4 *)&sx[tr][th * 32];
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    dx[q] = xr ? ((const uint4 *)(xr + k0 + th * 32))[q]
                               : make_uint4(0, 0, 0, 0);
                const part_t p = fmt<qtype>::decode(grid_n, unit_rows, n0 + tr,
                                                    n_in / 32, k0 / 32 + th, s_grid);
                __half2 *dw = (__half2 *)&sw[tr][th * 32];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const float s = j < 4 ? p.s0 : p.s1;
                    const int w = p.w[j];
                    dw[2 * j] = __floats2half2_rn(s * (float)(i8)w + p.bias,
                                                  s * (float)(i8)(w >> 8) + p.bias);
                    dw[2 * j + 1] =
                        __floats2half2_rn(s * (float)(i8)(w >> 16) + p.bias,
                                          s * (float)(i8)(w >> 24) + p.bias);
                }
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < mm_k; kk += 16)
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
                        a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>
                        b;
                    wmma::load_matrix_sync(b, &sw[warp * 16][kk], mm_ld);
#pragma unroll
                    for (int i = 0; i < mm_m / 16; ++i)
                    {
                        if (i >= nch)
                            break;
                        wmma::load_matrix_sync(a, &sx[i * 16][kk], mm_ld);
                        wmma::mma_sync(acc[i], a, b, acc[i]);
                    }
                }
            }
            __syncthreads();

            float (*so)[mm_n + 4] = (float (*)[mm_n + 4]) tiles;
#pragma unroll
            for (int i = 0; i < mm_m / 16; ++i)
                if (i < nch)
                    wmma::store_matrix_sync(&so[i * 16][warp * 16], acc[i], mm_n + 4,
                                            wmma::mem_row_major);
            __syncthreads();
            for (int i = threadIdx.x; i < rows * mm_n; i += mm_threads)
            {
                const int r = i / mm_n, c = i % mm_n;
                y[(size_t)order[r0 + r] * n_out + n0 + c] = so[r][c];
            }
#endif
        }

        cx int mq_m = 128, mq_k = 64, mq_p = mq_k + 16, mq_threads = 256;
        cx int mq_magic = 0x4B400000;
        cx float mq_magic_f = 12582912.0f;

        template <bool has_bias>
        struct mq_stage
        {
            i8 w[mq_m][mq_p], x[mq_n][mq_p];
            float ws[mq_m][2];
            float2 xd[2][mq_n / 2];
            float wb[has_bias ? mq_m : 1][has_bias ? 2 : 1];
            float2 xs[has_bias ? 2 : 1][has_bias ? mq_n / 2 : 1];
        };

        struct mq_x
        {
            const i8 *qs;
            const __half2 *ds;
            int rows;
        };

        __global__ fn mmq_gather_kernel(const block_q8_1 *__restrict__ x,
                                        const i32 *__restrict__ order,
                                        const i32 *__restrict__ bounds, int n_expert,
                                        int x_div, int rows, int row_parts,
                                        i8 *__restrict__ qs,
                                        __half2 *__restrict__ ds) -> void
        {
            __shared__ __half2 s_ds[2][65];
            const int active = bounds ? bounds[n_expert] : rows;
            const int tid = threadIdx.x, r0 = blockIdx.x * 64, kb = blockIdx.y;
            if (r0 >= active)
                return;
            const int dr = tid >> 2, q4 = tid & 3, r = r0 + dr;
            if (r < active)
            {
                const int sr = order ? order[r] / x_div : r;
                const int b = 2 * kb + (q4 >> 1);
                const block_q8_1 &blk = x[(size_t)sr * row_parts + b];
                const int *q = (const int *)blk.qs + 4 * (q4 & 1);
                ((int4 *)(qs + ((size_t)kb * rows + r) * mq_k))[q4] =
                    make_int4(q[0], q[1], q[2], q[3]);
                if ((q4 & 1) == 0)
                    s_ds[q4 >> 1][dr] = blk.ds;
            }
            __syncthreads();
            if (tid < 128)
            {
                const int h = tid >> 6, d = tid & 63;
                if (r0 + d < active)
                    ds[(size_t)(2 * kb + h) * rows + r0 + d] = s_ds[h][d];
            }
        }
        static_assert(sizeof(float) * mq_n * (mq_m + 1) <= 2 * sizeof(mq_stage<false>),
                      "the epilogue's sums fit in the stages");

        __device__ __forceinline__ fn ldsm_x4(int (&r)[4], const void *p) -> void
        {
#if __CUDA_ARCH__ >= 800
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                         : "r"((unsigned)__cvta_generic_to_shared(p)));
#endif
        }
        __device__ __forceinline__ fn mq_sum(int v) -> float
        {
            return __int_as_float(v) - mq_magic_f;
        }

        __device__ __forceinline__ fn mmq_dot8(int4 a0, int4 a1, int4 b0, int4 b1) -> int
        {
            int s = 0;
            s = LITOR_DP4A(a0.x, b0.x, s);
            s = LITOR_DP4A(a0.y, b0.y, s);
            s = LITOR_DP4A(a0.z, b0.z, s);
            s = LITOR_DP4A(a0.w, b0.w, s);
            s = LITOR_DP4A(a1.x, b1.x, s);
            s = LITOR_DP4A(a1.y, b1.y, s);
            s = LITOR_DP4A(a1.z, b1.z, s);
            s = LITOR_DP4A(a1.w, b1.w, s);
            return s;
        }

        __device__ __forceinline__ fn mma_s8_16832_m(int (&d)[4], int a0, int a1,
                                                     int a2, int a3, int b0, int b1,
                                                     int m) -> void
        {
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                           "r"(m));
#endif
        }

        template <int qtype>
        cx bool same_scale_of = qtype == 16 || qtype == 18 || qtype == 19 || qtype == 20 || qtype == 42 || qtype == 39;

        template <int qtype>
        __device__ __forceinline__ fn fmt_sec(const u8 *m, int unit_rows, int row,
                                              int row_parts, int i) -> sec
        {
            using fmt_t = fmt<qtype>;
            const unsigned k = (unsigned)i / fmt_t::parts_n,
                           r = (unsigned)row % unit_rows;
            const u8 *u = m + (size_t)((unsigned)row / unit_rows) * fmt_t::unit_bytes(row_parts * QK8_1, unit_rows);
            const unsigned at =
                (k * unit_rows + r) * fmt_t::parts_n + (unsigned)i % fmt_t::parts_n;
            return sec{u + at * fmt_t::a_bytes,
                       u + (unsigned)(unit_rows * row_parts * fmt_t::a_bytes) + at * fmt_t::b_bytes,
                       u + (unsigned)(unit_rows * row_parts * (fmt_t::a_bytes + fmt_t::b_bytes)) + (k * unit_rows + r) * fmt_t::c_bytes};
        }

        template <int qtype>
        struct alignas(8) raw_t
        {
            u32 a[fmt<qtype>::a_bytes / 4], b, c;
        };
        template <int qtype>
        __device__ __forceinline__ fn raw_load(sec s) -> raw_t<qtype>
        {
            using fmt_t = fmt<qtype>;
            raw_t<qtype> r;
            if cx (fmt_t::a_bytes % 8 != 0)
            {
#pragma unroll
                for (int i = 0; i < fmt_t::a_bytes / 4; ++i)
                    r.a[i] = ((const u32 *)s.a)[i];
            }
            else
            {
#pragma unroll
                for (int i = 0; i < fmt_t::a_bytes / 8; ++i)
                {
                    const uint2 v = ((const uint2 *)s.a)[i];
                    r.a[2 * i] = v.x, r.a[2 * i + 1] = v.y;
                }
            }
            r.b = 0u, r.c = 0u;
            if cx (fmt_t::b_bytes == 4)
                r.b = *(const u32 *)s.b;
            if cx (fmt_t::b_bytes == 2)
                r.b = *(const u16 *)s.b;
            if cx (fmt_t::b_bytes == 1)
                r.b = *s.b;
            if cx (fmt_t::c_bytes == 4)
                r.c = *(const u32 *)s.c;
            if cx (fmt_t::c_bytes == 2)
                r.c = *(const u16 *)s.c;
            return r;
        }

        cx u32 fp4x10_t0 = 0x1E140A00u, fp4x10_t1 = 0x78503C28u,
               fp4x10_t2 = 0xE2ECF600u, fp4x10_t3 = 0x88B0C4D8u;

        __device__ __forceinline__ fn fp4_scaled_table(float r, u32 &t0, u32 &t1,
                                                       u32 &t2, u32 &t3) -> void
        {
            const int v1 = __float2int_rn(r), v2 = __float2int_rn(2.0f * r),
                      v3 = __float2int_rn(3.0f * r), v4 = __float2int_rn(4.0f * r),
                      v6 = __float2int_rn(6.0f * r), v8 = __float2int_rn(8.0f * r),
                      v12 = __float2int_rn(12.0f * r);
            auto pack = [](int a, int b, int c, int d) -> u32
            {
                return ((u32)(u8)a) | ((u32)(u8)b << 8) | ((u32)(u8)c << 16) | ((u32)(u8)d << 24);
            };
            t0 = pack(0, v1, v2, v3);
            t1 = pack(v4, v6, v8, v12);
            t2 = pack(0, -v1, -v2, -v3);
            t3 = pack(-v4, -v6, -v8, -v12);
        }

        __device__ __forceinline__ fn decode_nvfp4_mmq(sec s, const u32 *g) -> part_t
        {
            const uint2 lo = ((const uint2 *)s.a)[0], hi = ((const uint2 *)s.a)[1];
            const u32 sc = *(const u16 *)s.b;
            const float s0 = __uint_as_float(g[sc & 0x7Fu]);
            const float s1 = __uint_as_float(g[(sc >> 8) & 0x7Fu]);
            const float smax = fmaxf(s0, s1);
            const float r = smax > 0.0f ? __fdividef(10.0f * fminf(s0, s1), smax)
                                        : 0.0f;
            u32 st0, st1, st2, st3;
            fp4_scaled_table(r, st0, st1, st2, st3);
            const bool b0 = s0 >= s1;
            const u32 a0 = b0 ? fp4x10_t0 : st0, a1 = b0 ? fp4x10_t1 : st1,
                      a2 = b0 ? fp4x10_t2 : st2, a3 = b0 ? fp4x10_t3 : st3;
            const u32 c0 = b0 ? st0 : fp4x10_t0, c1 = b0 ? st1 : fp4x10_t1,
                      c2 = b0 ? st2 : fp4x10_t2, c3 = b0 ? st3 : fp4x10_t3;
            const int2 v0 = table16_dyn(lo.x, a0, a1, a2, a3);
            const int2 v1 = table16_dyn(lo.y, a0, a1, a2, a3);
            const int2 v2 = table16_dyn(hi.x, c0, c1, c2, c3);
            const int2 v3 = table16_dyn(hi.y, c0, c1, c2, c3);
            part_t p;
            p.w[0] = v0.x, p.w[1] = v0.y, p.w[2] = v1.x, p.w[3] = v1.y;
            p.w[4] = v2.x, p.w[5] = v2.y, p.w[6] = v3.x, p.w[7] = v3.y;
            p.s0 = p.s1 = smax * 0.1f;
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn decode_iq2_s_mmq(sec s, const u32 *g) -> part_t
        {
            const uint2 q = *(const uint2 *)s.a;
            const u32 hs = *(const u16 *)s.b;
            u32 lo0, hi0, lo1, hi1;
            float sc;
            iq2_unified_luts((u8)(hs >> 8), half_at(s.c), lo0, hi0, lo1, hi1, sc);
            part_t p;
#pragma unroll
            for (int l = 0; l < 4; ++l)
                coded_weights_lut(
                    entry(g, byte_x4(q.x, l) | ((hs << (10 - 2 * l)) & 0xC00)),
                    q.y >> l, l < 2 ? lo0 : lo1, l < 2 ? hi0 : hi1, p.w + 2 * l);
            p.s0 = p.s1 = sc;
            p.bias = 0.0f;
            return p;
        }

        __device__ __forceinline__ fn decode_iq2_xs_mmq(sec s, const u32 *g) -> part_t
        {
            const uint2 q = *(const uint2 *)s.a;
            const u32 w = with_parity(q.y);
            u32 lo0, hi0, lo1, hi1;
            float sc;
            iq2_unified_luts(*s.b, half_at(s.c), lo0, hi0, lo1, hi1, sc);
            part_t p;
#pragma unroll
            for (int l = 0; l < 4; ++l)
                coded_weights_lut(
                    entry(g, byte_x4(q.x, l) | (q.y >> (28 + l - 10) & 0x400)), w >> l,
                    l < 2 ? lo0 : lo1, l < 2 ? hi0 : hi1, p.w + 2 * l);
            p.s0 = p.s1 = sc;
            p.bias = 0.0f;
            return p;
        }

        template <int qtype>
        struct expert_weights
        {
            using dense_raw = raw_t<qtype>;
            static cx bool has_bias = fmt<qtype>::has_bias;
            const u8 *grid_n;
            int unit_rows, row_parts;
            __device__ __forceinline__ fn load(int row, int part) const -> dense_raw
            {
                return raw_load<qtype>(
                    fmt_sec<qtype>(grid_n, unit_rows, row, row_parts, part));
            }
            __device__ __forceinline__ fn decode(const dense_raw &r, const u32 *g,
                                                 int) const -> part_t
            {
                return fmt<qtype>::decode_raw(
                    sec{(const u8 *)r.a, (const u8 *)&r.b, (const u8 *)&r.c}, g);
            }
            __device__ __forceinline__ fn decode_mmq(const dense_raw &r, const u32 *g,
                                                     int) const -> part_t
            {
                const sec s{(const u8 *)r.a, (const u8 *)&r.b, (const u8 *)&r.c};
                if cx (qtype == 40)
                    return decode_nvfp4_mmq(s, g);
                if cx (qtype == 22)
                    return decode_iq2_s_mmq(s, g);
                if cx (qtype == 17)
                    return decode_iq2_xs_mmq(s, g);
                return fmt<qtype>::decode_raw(s, g);
            }
        };

        struct dense_q8
        {
            struct dense_raw
            {
                u32 w[9];
            };
            static cx bool has_bias = false;
            const u8 *grid_n;
            int row_bytes;
            __device__ __forceinline__ fn load(int row, int part) const -> dense_raw
            {
                const u32 *a =
                    (const u32 *)(grid_n + (size_t)row * row_bytes + (34 * part & ~3));
                dense_raw r;
#pragma unroll
                for (int i = 0; i < 9; ++i)
                    r.w[i] = a[i];
                return r;
            }
            __device__ __forceinline__ fn decode_mmq(const dense_raw &r, const u32 *,
                                                     int part) const -> part_t
            {
                const bool odd = part & 1;
                part_t p;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    p.w[i] =
                        (int)__funnelshift_rc(r.w[i], r.w[i + 1], odd ? 32u : 16u);
                p.s0 = p.s1 = __half2float(
                    __ushort_as_half((unsigned short)(odd ? r.w[0] >> 16 : r.w[0])));
                p.bias = 0.0f;
                return p;
            }
        };

        struct dense_q8_packed
        {
            struct dense_raw
            {
                int4 a, b;
                __half d;
            };
            static cx bool has_bias = false;
            const i8 *qs;
            const __half *ds;
            int n_in, nb;
            __device__ __forceinline__ fn load(int row, int part) const -> dense_raw
            {
                const int4 *p = (const int4 *)(qs + (size_t)row * n_in + 32 * part);
                return dense_raw{p[0], p[1], ds[(size_t)row * nb + part]};
            }
            __device__ __forceinline__ fn decode_mmq(const dense_raw &r, const u32 *,
                                                     int) const -> part_t
            {
                part_t p;
                p.w[0] = r.a.x, p.w[1] = r.a.y, p.w[2] = r.a.z, p.w[3] = r.a.w;
                p.w[4] = r.b.x, p.w[5] = r.b.y, p.w[6] = r.b.z, p.w[7] = r.b.w;
                p.s0 = p.s1 = __half2float(r.d);
                p.bias = 0.0f;
                return p;
            }
        };

        template <int nt, class wt_t, class out_t>
        __device__ __forceinline__ fn mmq_tile(const wt_t &wt,
                                               mq_stage<wt_t::has_bias> *st,
                                               const u32 *s_grid, int magic, int n0,
                                               int n_in, int cols, mq_x x, int r0,
                                               const out_t &out, float *__restrict__ y,
                                               int n_out) -> void
        {
            cx int tiles_n = nt;
            const int me = threadIdx.x, warp = me / warp_size, lane = me % warp_size,
                      g = lane / 4, t = lane % 4;
            const int tr = 8 * (me / 16) + me % 8, th = me / 8 % 2;
            const int ap = 8 * (me / warp_size) + me % 8, aq = me / 8 % 4;
            const int row_parts = n_in / QK8_1, dp = me / (mq_n / 2),
                      di = me % (mq_n / 2);
            const size_t x_step = (size_t)x.rows * mq_k;
            const i8 *xr =
                ap < cols ? x.qs + (size_t)(r0 + ap) * mq_k + 16 * aq : nullptr;
            const __half2 *xdr =
                me < mq_n && 2 * di < cols ? x.ds + r0 + 2 * di : nullptr;
            typename wt_t::dense_raw wr;
            int4 xv;
            __half2 xd0, xd1;
            auto load = [&](int k0)
            {
                wr = wt.load(n0 + tr, k0 + th);
                xv = xr ? *(const int4 *)(xr + (size_t)(k0 / 2) * x_step)
                        : make_int4(0, 0, 0, 0);
                const __half2 zero = __float2half2_rn(0.0f);
                xd0 = xd1 = zero;
                if (xdr)
                {
                    const __half2 *d = xdr + (size_t)(k0 + dp) * x.rows;
                    xd0 = d[0];
                    if (2 * di + 1 < cols)
                        xd1 = d[1];
                }
            };
            auto store = [&](mq_stage<wt_t::has_bias> &s, int k0)
            {
                const part_t p = wt.decode_mmq(wr, s_grid, k0 + th);
                int4 *dw = (int4 *)&s.w[tr][32 * th];
                dw[0] = make_int4(p.w[0], p.w[1], p.w[2], p.w[3]);
                dw[1] = make_int4(p.w[4], p.w[5], p.w[6], p.w[7]);
                s.ws[tr][th] = p.s0;
                if cx (wt_t::has_bias)
                    s.wb[tr][th] = p.bias;
                *(int4 *)&s.x[ap][16 * aq] = xv;
                if (me < mq_n)
                {
                    const float2 f0 = __half22float2(xd0), f1 = __half22float2(xd1);
                    s.xd[dp][di] = make_float2(f0.x, f1.x);
                    if cx (wt_t::has_bias)
                        s.xs[dp][di] = make_float2(f0.y, f1.y);
                }
            };
            float acc[tiles_n][4];
#pragma unroll
            for (int j = 0; j < tiles_n; ++j)
                acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
            const int ra = 16 * warp + g, rb = ra + 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int a_row = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1),
                      a_col = 16 * (lane >> 4);
            const int b_row = (lane & 7) + 8 * (lane >> 4),
                      b_col = 16 * ((lane >> 3) & 1);
#else
            (void)magic;
#endif
            load(0);
            store(st[0], 0);
            __syncthreads();
            for (int k0 = 0, s = 0; k0 < row_parts; k0 += 2, s ^= 1)
            {
                const bool more = k0 + 2 < row_parts;
                if (more)
                    load(k0 + 2);
                const mq_stage<wt_t::has_bias> &c = st[s];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
#else
#pragma unroll 1
#endif
                for (int pt = 0; pt < 2; ++pt)
                {
                    const int kb = 32 * pt;
                    const float s0a = c.ws[ra][pt], s0b = c.ws[rb][pt];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    int a[4];
                    ldsm_x4(a, &c.w[a_row][kb + a_col]);
#pragma unroll
                    for (int j = 0; j < tiles_n; j += 2)
                    {
                        int b[4];
                        ldsm_x4(b, &c.x[8 * j + b_row][kb + b_col]);
                        if (j + 1 < tiles_n)
                        {
                            int c0[4], c1[4];
                            mma_s8_16832_m(c0, a[0], a[1], a[2], a[3], b[0], b[1],
                                           magic);
                            mma_s8_16832_m(c1, a[0], a[1], a[2], a[3], b[2], b[3],
                                           magic);
                            const float2 d0 = c.xd[pt][4 * j + t];
                            acc[j][0] = fmaf(mq_sum(c0[0]), s0a * d0.x, acc[j][0]);
                            acc[j][1] = fmaf(mq_sum(c0[1]), s0a * d0.y, acc[j][1]);
                            acc[j][2] = fmaf(mq_sum(c0[2]), s0b * d0.x, acc[j][2]);
                            acc[j][3] = fmaf(mq_sum(c0[3]), s0b * d0.y, acc[j][3]);
                            const float2 d1 = c.xd[pt][4 * (j + 1) + t];
                            acc[j + 1][0] =
                                fmaf(mq_sum(c1[0]), s0a * d1.x, acc[j + 1][0]);
                            acc[j + 1][1] =
                                fmaf(mq_sum(c1[1]), s0a * d1.y, acc[j + 1][1]);
                            acc[j + 1][2] =
                                fmaf(mq_sum(c1[2]), s0b * d1.x, acc[j + 1][2]);
                            acc[j + 1][3] =
                                fmaf(mq_sum(c1[3]), s0b * d1.y, acc[j + 1][3]);
                            if cx (wt_t::has_bias)
                            {
                                const float ba = c.wb[ra][pt], bb = c.wb[rb][pt];
                                const float2 s0 = c.xs[pt][4 * j + t];
                                const float2 s1 = c.xs[pt][4 * (j + 1) + t];
                                acc[j][0] = fmaf(ba, s0.x, acc[j][0]);
                                acc[j][1] = fmaf(ba, s0.y, acc[j][1]);
                                acc[j][2] = fmaf(bb, s0.x, acc[j][2]);
                                acc[j][3] = fmaf(bb, s0.y, acc[j][3]);
                                acc[j + 1][0] = fmaf(ba, s1.x, acc[j + 1][0]);
                                acc[j + 1][1] = fmaf(ba, s1.y, acc[j + 1][1]);
                                acc[j + 1][2] = fmaf(bb, s1.x, acc[j + 1][2]);
                                acc[j + 1][3] = fmaf(bb, s1.y, acc[j + 1][3]);
                            }
                        }
                        else
                        {
                            int c0[4];
                            mma_s8_16832_m(c0, a[0], a[1], a[2], a[3], b[0], b[1],
                                           magic);
                            const float2 d0 = c.xd[pt][4 * j + t];
                            acc[j][0] = fmaf(mq_sum(c0[0]), s0a * d0.x, acc[j][0]);
                            acc[j][1] = fmaf(mq_sum(c0[1]), s0a * d0.y, acc[j][1]);
                            acc[j][2] = fmaf(mq_sum(c0[2]), s0b * d0.x, acc[j][2]);
                            acc[j][3] = fmaf(mq_sum(c0[3]), s0b * d0.y, acc[j][3]);
                            if cx (wt_t::has_bias)
                            {
                                const float ba = c.wb[ra][pt], bb = c.wb[rb][pt];
                                const float2 s0 = c.xs[pt][4 * j + t];
                                acc[j][0] = fmaf(ba, s0.x, acc[j][0]);
                                acc[j][1] = fmaf(ba, s0.y, acc[j][1]);
                                acc[j][2] = fmaf(bb, s0.x, acc[j][2]);
                                acc[j][3] = fmaf(bb, s0.y, acc[j][3]);
                            }
                        }
                    }
#else
                    {
                        const int4 w0 = *(const int4 *)&c.w[ra][kb];
                        const int4 w1 = *(const int4 *)&c.w[ra][kb + 16];
                        const float ba = wt_t::has_bias ? c.wb[ra][pt] : 0.0f;
#pragma unroll
                        for (int j = 0; j < tiles_n; ++j)
                        {
                            const int c0 = 8 * j + 2 * t;
                            const float2 d0 = c.xd[pt][4 * j + t];
                            const int4 x0 = *(const int4 *)&c.x[c0][kb];
                            const int4 x1 = *(const int4 *)&c.x[c0][kb + 16];
                            acc[j][0] = fmaf((float)mmq_dot8(w0, w1, x0, x1),
                                             s0a * d0.x, acc[j][0]);
                            const int4 y0 = *(const int4 *)&c.x[c0 + 1][kb];
                            const int4 y1 = *(const int4 *)&c.x[c0 + 1][kb + 16];
                            acc[j][1] = fmaf((float)mmq_dot8(w0, w1, y0, y1),
                                             s0a * d0.y, acc[j][1]);
                            if cx (wt_t::has_bias)
                            {
                                const float2 s0 = c.xs[pt][4 * j + t];
                                acc[j][0] = fmaf(ba, s0.x, acc[j][0]);
                                acc[j][1] = fmaf(ba, s0.y, acc[j][1]);
                            }
                        }
                    }
                    {
                        const int4 w0 = *(const int4 *)&c.w[rb][kb];
                        const int4 w1 = *(const int4 *)&c.w[rb][kb + 16];
                        const float bb = wt_t::has_bias ? c.wb[rb][pt] : 0.0f;
#pragma unroll
                        for (int j = 0; j < tiles_n; ++j)
                        {
                            const int c0 = 8 * j + 2 * t;
                            const float2 d0 = c.xd[pt][4 * j + t];
                            const int4 x0 = *(const int4 *)&c.x[c0][kb];
                            const int4 x1 = *(const int4 *)&c.x[c0][kb + 16];
                            acc[j][2] = fmaf((float)mmq_dot8(w0, w1, x0, x1),
                                             s0b * d0.x, acc[j][2]);
                            const int4 y0 = *(const int4 *)&c.x[c0 + 1][kb];
                            const int4 y1 = *(const int4 *)&c.x[c0 + 1][kb + 16];
                            acc[j][3] = fmaf((float)mmq_dot8(w0, w1, y0, y1),
                                             s0b * d0.y, acc[j][3]);
                            if cx (wt_t::has_bias)
                            {
                                const float2 s0 = c.xs[pt][4 * j + t];
                                acc[j][2] = fmaf(bb, s0.x, acc[j][2]);
                                acc[j][3] = fmaf(bb, s0.y, acc[j][3]);
                            }
                        }
                    }
#endif
                }
                if (more)
                    store(st[s ^ 1], k0 + 2);
                __syncthreads();
            }
            float (*so)[mq_m + 1] = (float (*)[mq_m + 1]) st;
#pragma unroll
            for (int j = 0; j < tiles_n; ++j)
            {
                so[8 * j + 2 * t][ra] = acc[j][0];
                so[8 * j + 2 * t + 1][ra] = acc[j][1];
                so[8 * j + 2 * t][rb] = acc[j][2];
                so[8 * j + 2 * t + 1][rb] = acc[j][3];
            }
            __syncthreads();
            for (int i = threadIdx.x; i < cols * (mq_m / 4); i += mq_threads)
            {
                const int cp = i / (mq_m / 4), r = (i % (mq_m / 4)) * 4;
                const float4 v = make_float4(so[cp][r], so[cp][r + 1], so[cp][r + 2],
                                             so[cp][r + 3]);
                __stcs((float4 *)(y + (size_t)out(cp) * n_out + n0 + r), v);
            }
        }

        template <class wt_t, class out_t>
        __device__ __forceinline__ fn mmq_tiles(const wt_t &wt,
                                                mq_stage<wt_t::has_bias> *st,
                                                const u32 *s_grid, int magic, int n0,
                                                int n_in, int cols, mq_x x, int r0,
                                                const out_t &out, float *__restrict__ y,
                                                int n_out) -> void
        {
            switch ((cols + 7) / 8)
            {
            case 1:
                mmq_tile<1>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            case 2:
                mmq_tile<2>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            case 3:
                mmq_tile<3>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            case 4:
                mmq_tile<4>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            case 5:
                mmq_tile<5>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            case 6:
                mmq_tile<6>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            case 7:
                mmq_tile<7>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            default:
                mmq_tile<8>(wt, st, s_grid, magic, n0, n_in, cols, x, r0, out, y,
                            n_out);
                break;
            }
        }

        template <int qtype>
        __global__ fn __launch_bounds__(mq_threads, MQ_BPS)
            mmq_kernel(const u8 *__restrict__ arena, const i64 *__restrict__ slot,
                       size_t offset, const i32 *__restrict__ order,
                       const i32 *__restrict__ bounds, int n_expert, mq_x x,
                       float *__restrict__ y, int n_in, int n_out, int unit_rows)
                -> void
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
            __shared__ __align__(16) mq_stage<fmt<qtype>::has_bias> st[2];
            __shared__ __align__(16) u32 s_grid[shared_grid<qtype>];
            __shared__ int s_tile[2], s_magic;
            const i32 *tiles = bounds + n_expert + 1;
            const int tile = blockIdx.y, me = threadIdx.x;
            if (tile >= tiles[n_expert])
                return;
            if (me < n_expert && tiles[me] <= tile && tile < tiles[me + 1])
                s_tile[0] = me, s_tile[1] = bounds[me] + (tile - tiles[me]) * mq_n;
            if (me == 0)
                s_magic = mq_magic;
            stage_grid<qtype>(s_grid);
            __syncthreads();
            const int e = s_tile[0], r0 = s_tile[1], r1 = bounds[e + 1];
            const i64 at = slot[e];
            if (at < 0)
                return;
            mmq_tiles(
                expert_weights<qtype>{arena + at + offset, unit_rows, n_in / QK8_1}, st,
                s_grid, s_magic, blockIdx.x * mq_m, n_in, min(mq_n, r1 - r0), x, r0,
                [&](int cp)
                { return order[r0 + cp]; }, y, n_out);
#endif
        }

        template <class wt_t>
        __global__ fn __launch_bounds__(mq_threads, MQ_BPS)
            mmq_dense_kernel(wt_t wt, mq_x x, float *__restrict__ y, int n_in,
                             int n_out) -> void
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
            __shared__ __align__(16) mq_stage<wt_t::has_bias> st[2];
            __shared__ int s_magic;
            if (threadIdx.x == 0)
                s_magic = mq_magic;
            __syncthreads();
            const int r0 = blockIdx.y * mq_n;
            mmq_tiles(
                wt, st, nullptr, s_magic, blockIdx.x * mq_m, n_in,
                min(mq_n, x.rows - r0), x, r0, [&](int cp)
                { return r0 + cp; }, y,
                n_out);
#endif
        }

        fn mmq_gather(const void *xq, const i32 *order, const i32 *bounds,
                      int n_expert, int x_div, int rows, int n_in, void *scratch,
                      cudaStream_t stream) -> mq_x
        {
            i8 *qs = (i8 *)scratch;
            __half2 *ds = (__half2 *)(qs + (size_t)rows * n_in);
            const int row_parts = n_in / QK8_1;
            const dim3 grid((unsigned)((rows + 63) / 64), (unsigned)(row_parts / 2));
            mmq_gather_kernel<<<grid, 256, 0, stream>>>((const block_q8_1 *)xq, order, bounds, n_expert, x_div, rows, row_parts, qs, ds);
            return mq_x{qs, ds, rows};
        }

        template <int qtype>
        fn launch_mmq(const ink_expert_layer &e, bool down, const i32 *order,
                      const i32 *bounds, mq_x x, float *y, int n_expert,
                      cudaStream_t stream) -> void
        {
            static const bool attr = []
            {
                if (cudaFuncSetAttribute(mmq_kernel<qtype>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                    cudaGetLastError();
                return true;
            }();
            (void)attr;
            const int n_in = down ? e.n_ff : e.n_embd,
                      n_out = down ? e.n_embd : 2 * e.n_ff;

            const dim3 grid(n_out / mq_m,
                            (x.rows + mq_n - 1) / mq_n + std::min(n_expert, x.rows));
            mmq_kernel<qtype><<<grid, mq_threads, 0, stream>>>(e.arena, e.slot, down ? e.down_at : 0, order, bounds, n_expert, x, y, n_in, n_out, down ? 1 : gu_unit<qtype>);
        }

        template <int qtype>
        fn launch_mma(const ink_expert_layer &e, bool down, const i32 *order,
                      const i32 *bounds, const void *x16, int x_div, float *y,
                      int n_expert, int max_rows, cudaStream_t stream) -> void
        {
            const int n_in = down ? e.n_ff : e.n_embd,
                      n_out = down ? e.n_embd : 2 * e.n_ff;
            const dim3 grid(n_out / mm_n, n_expert, (max_rows + mm_m - 1) / mm_m);
            mma_kernel<qtype><<<grid, mm_threads, 0, stream>>>(e.arena, e.slot, down ? e.down_at : 0, order, bounds, (const __half *)x16, x_div, y, n_in, n_out, down ? 1 : gu_unit<qtype>);
        }

        fn expert_sm_count() -> int
        {
            static const int n = []
            {
                int dev = 0, sms = 0;
                if (cudaGetDevice(&dev) != cudaSuccess ||
                    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
                    cudaGetLastError();
                return sms > 0 ? sms : 16;
            }();
            return n;
        }

        fn blocks_per_token_w(int units, int n_tokens, int w_per_blk) -> int
        {
            static const int max_thr = []
            {
                int dev = 0, threads = 0;
                if (cudaGetDevice(&dev) != cudaSuccess ||
                    cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev) != cudaSuccess)
                    cudaGetLastError();
                return threads > 0 ? threads : 1024;
            }();
            static const int fixed = []
            {
                const char *v = std::getenv("LITOR_INK_XB");
                return v ? std::atoi(v) : 0;
            }();
            static const int bps_env = []
            {
                const char *v = std::getenv("LITOR_INK_BPS");
                return v ? std::atoi(v) : 0;
            }();
            const int blk_t = w_per_blk * warp_size;
            const int resident =
                std::max(expert_sm_count(), 16) * (bps_env > 0 ? bps_env : std::max(max_thr / blk_t, 1));
            const int want = n_tokens == 1 && fixed > 0
                                 ? std::min(fixed, resident)
                                 : (resident + n_tokens - 1) / n_tokens;
            return std::max(1, std::min(want, (units + w_per_blk - 1) / w_per_blk));
        }

        fn blocks_per_token(int units, int n_tokens) -> int
        {
            return blocks_per_token_w(units, n_tokens, warps);
        }

        template <auto kernel_fn>

        fn carveout() -> void
        {
            static const bool done = []
            {
                if (cudaFuncSetAttribute(kernel_fn,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                    cudaGetLastError();
                return true;
            }();
            (void)done;
        }

        template <int qtype>
        fn launch_gate_up(const ink_expert_layer &e, const i32 *ids, const void *xq,
                          float *gu, int n_tokens, int n_used, i32 *miss,
                          cudaStream_t stream, const float *weights) -> void
        {
            const int n_out = 2 * e.n_ff,
                      per_token = blocks_per_token(
                          (n_out + gu_rows - 1) / gu_rows * n_used, n_tokens);

            if cx (fmt<qtype>::parts_n * gu_rows == warp_size)
            {
                if (e.n_embd == unroll_parts * fmt<qtype>::qk && n_out % gu_rows == 0 && lanes_on())
                {
                    if (n_tokens == 1 && expert_sm_count() >= 48)
                    {
                        const int pt4 = blocks_per_token_w((n_out + gu_rows - 1) / gu_rows * n_used, 1, 4);
                        carveout<gate_up_lanes_kernel<qtype, 4>>();
                        gate_up_lanes_kernel<qtype, 4><<<pt4, 4 * warp_size, 0, stream>>>(e.arena, e.slot, ids, (const block_q8_1 *)xq, gu, n_out, n_used, pt4, miss, weights);
                        return;
                    }
                    carveout<gate_up_lanes_kernel<qtype>>();
                    gate_up_lanes_kernel<qtype><<<per_token * n_tokens, block_threads, 0, stream>>>(e.arena, e.slot, ids, (const block_q8_1 *)xq, gu, n_out, n_used, per_token, miss, weights);
                    return;
                }
            }
            const bool unrolled =
                gu_rows * (e.n_embd / QK8_1) == unroll_parts * warp_size && n_out % gu_rows == 0 && unroll_on();
            auto kernel = unrolled ? gate_up_kernel<qtype, unroll_parts>
                                   : gate_up_kernel<qtype, 0>;
            if (unrolled)
                carveout<gate_up_kernel<qtype, unroll_parts>>();
            else
                carveout<gate_up_kernel<qtype, 0>>();
            kernel<<<per_token * n_tokens, block_threads, ink_q8_1_bytes(e.n_embd, 1),
            stream>>>(e.arena, e.slot, ids, (const block_q8_1 *)xq, gu,
                        e.n_embd, n_out, n_used, per_token, miss, weights);
        }
        fn down_fast_on() -> bool
        {
            static const bool on = []
            {
                const char *v = std::getenv("LITOR_INK_DOWN_FAST");
                return !(v && *v == '0');
            }();
            return on;
        }

        template <int qtype>
        fn launch_down(const ink_expert_layer &e, const i32 *ids, const float *weights,
                       const void *act, float *out, int n_tokens, int n_used,
                       cudaStream_t stream, const ink_residual &tail) -> void
        {
            if (n_tokens == 1 && e.n_ff == 36 * QK8_1 && n_used * 36 <= 2 * down_max_parts && down_fast_on())
            {
                const int sms = expert_sm_count();
                auto go = [&]<int W, int MP>()
                {
                    const int per_token = W == df_warps
                                              ? blocks_per_token(e.n_embd, 1)
                                              : blocks_per_token_w(e.n_embd, 1, W);
                    carveout<down_fast_kernel<qtype, 36, W, MP>>();
                    down_fast_kernel<qtype, 36, W, MP>
                        <<<per_token, W * warp_size, 0, stream>>>(
                            e.arena, e.slot, e.down_at, ids, weights, e.scale_d,
                            (const block_q8_1 *)act, out, e.n_embd, n_used,
                            per_token, tail);
                };
                if (n_used * 36 <= down_max_parts)
                {
                    if (sms >= 120)
                        go.template operator()<2, down_max_parts>();
                    else if (sms >= 48)
                        go.template operator()<4, down_max_parts>();
                    else
                        go.template operator()<df_warps, down_max_parts>();
                }
                else
                {
                    if (sms >= 120)
                        go.template operator()<2, 2 * down_max_parts>();
                    else if (sms >= 48)
                        go.template operator()<4, 2 * down_max_parts>();
                    else
                        go.template operator()<df_warps, 2 * down_max_parts>();
                }
                return;
            }
            const int per_token = blocks_per_token(e.n_embd, n_tokens);
            const bool unrolled =
                n_used * (e.n_ff / QK8_1) == unroll_parts * warp_size && unroll_on();
            auto kernel =
                unrolled ? down_kernel<qtype, unroll_parts> : down_kernel<qtype, 0>;
            if (unrolled)
                carveout<down_kernel<qtype, unroll_parts>>();
            else
                carveout<down_kernel<qtype, 0>>();
            kernel<<<per_token * n_tokens, block_threads,
            ink_q8_1_bytes(e.n_ff, n_used), stream>>>(e.arena, e.slot, e.down_at, ids, weights, e.scale_d, (const block_q8_1 *)act, out, e.n_ff, e.n_embd, n_used, per_token, tail);
        }

        template <int qtype>
        fn launch_gate_up_union(const ink_expert_layer &e, const i32 *ids,
                                const void *xq, float *gu, int n_tokens, int n_used,
                                i32 *miss, cudaStream_t stream) -> void
        {
            if cx (fmt<qtype>::parts_n * gu_rows == warp_size)
            {
                const int n_out = 2 * e.n_ff;
                carveout<gate_up_union_kernel<qtype>>();
                gate_up_union_kernel<qtype><<<blocks_per_token(n_out / gu_rows * n_used * n_tokens, 1),
                block_threads, 0, stream>>>(e.arena, e.slot, ids, (const block_q8_1 *)xq, gu, n_out, n_used, n_tokens, miss);
            }
            else
            {
                throw std::runtime_error("ink_expert_gate_up_union: a QK 256 gate|up");
            }
        }
        template <int qtype>
        fn launch_down_union(const ink_expert_layer &e, const i32 *ids,
                             const float *weights, const void *act, float *out,
                             int n_tokens, int n_used, cudaStream_t stream) -> void
        {
            carveout<down_union_kernel<qtype>>();
            down_union_kernel<qtype><<<blocks_per_token(e.n_embd, 1), block_threads,
            ink_q8_1_bytes(e.n_ff, n_tokens * n_used), stream>>>(e.arena, e.slot, e.down_at, ids, weights, e.scale_d, (const block_q8_1 *)act, out, e.n_ff, e.n_embd, n_used, n_tokens);
        }

        fn union_on() -> bool
        {
            static const bool on = []
            {
                const char *v = std::getenv("LITOR_INK_UNION");
                return !v || *v != '0';
            }();
            return on;
        }

    }

    fn ink_expert_union_ok(const ink_expert_layer &e, int n_tokens,
                           int n_used) noexcept -> bool
    {
        const bool qk256 = e.type_gu == 12 || e.type_gu == 13 || e.type_gu == 16 || e.type_gu == 17 || e.type_gu == 18 || e.type_gu == 19 || e.type_gu == 22;
        const int block = ink_expert_block(e.type_d);
        return union_on() && n_tokens >= 2 && n_tokens <= union_max && n_tokens * n_used <= warp_size && qk256 && e.n_embd == unroll_parts * 256 && (2 * e.n_ff) % gu_rows == 0 && block > 0 && e.n_ff % block == 0 && ink_q8_1_bytes(e.n_ff, n_tokens * n_used) <= 48 * 1024;
    }

    fn ink_expert_gate_up_union(const ink_expert_layer &e, const i32 *ids,
                                const void *xq, float *gu, int n_tokens, int n_used,
                                i32 *miss, void *stream) -> void
    {
        cudaStream_t s = (cudaStream_t)stream;
        switch (e.type_gu)
        {
        case 12:
            launch_gate_up_union<12>(e, ids, xq, gu, n_tokens, n_used, miss, s);
            break;
        case 13:
            launch_gate_up_union<13>(e, ids, xq, gu, n_tokens, n_used, miss, s);
            break;
        case 16:
            launch_gate_up_union<16>(e, ids, xq, gu, n_tokens, n_used, miss, s);
            break;
        case 17:
            launch_gate_up_union<17>(e, ids, xq, gu, n_tokens, n_used, miss, s);
            break;
        case 18:
            launch_gate_up_union<18>(e, ids, xq, gu, n_tokens, n_used, miss, s);
            break;
        case 19:
            launch_gate_up_union<19>(e, ids, xq, gu, n_tokens, n_used, miss, s);
            break;
        default:
            launch_gate_up_union<22>(e, ids, xq, gu, n_tokens, n_used, miss, s);
            break;
        }
        check("ink_expert_gate_up_union");
    }

    fn ink_expert_down_union(const ink_expert_layer &e, const i32 *ids,
                             const float *weights, const void *act, float *out,
                             int n_tokens, int n_used, void *stream) -> void
    {
        cudaStream_t s = (cudaStream_t)stream;
        switch (e.type_d)
        {
        case 6:
            launch_down_union<6>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 7:
            launch_down_union<7>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 8:
            launch_down_union<8>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 12:
            launch_down_union<12>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 13:
            launch_down_union<13>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 39:
            launch_down_union<39>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 20:
            launch_down_union<20>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 40:
            launch_down_union<40>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 42:
            launch_down_union<42>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 16:
            launch_down_union<16>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 17:
            launch_down_union<17>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 18:
            launch_down_union<18>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        case 19:
            launch_down_union<19>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        default:
            launch_down_union<22>(e, ids, weights, act, out, n_tokens, n_used, s);
            break;
        }
        check("ink_expert_down_union");
    }

    fn ink_expert_type(int ggml_type) noexcept -> bool
    {
        switch (ggml_type)
        {
        case 6:
        case 7:
        case 8:
        case 12:
        case 13:
        case 16:
        case 17:
        case 18:
        case 19:
        case 20:
        case 22:
        case 39:
        case 40:
        case 42:
            return true;
        default:
            return false;
        }
    }

    fn ink_expert_block(int ggml_type) noexcept -> int
    {
        switch (ggml_type)
        {
        case 12:
        case 13:
        case 16:
        case 17:
        case 18:
        case 19:
        case 22:
            return 256;
        case 40:
        case 42:
            return 64;
        case 6:
        case 7:
        case 8:
        case 20:
        case 39:
            return 32;
        default:
            return 0;
        }
    }

    fn ink_q8_1_bytes(int n, int rows) -> size_t
    {
        return (size_t)rows * (n / QK8_1) * sizeof(block_q8_1);
    }

    template <int qtype>
    fn matrix_bytes(int n_in, int rows, bool gate_up) -> size_t
    {
        const int unit_rows = gate_up ? gu_unit<qtype> : 1;
        return (size_t)(rows / unit_rows) * fmt<qtype>::unit_bytes(n_in, unit_rows);
    }

    fn ink_expert_bytes(int ggml_type, int n_in, int rows, bool gate_up) noexcept
    -> size_t
    {
        switch (ggml_type)
        {
        case 6:
            return matrix_bytes<6>(n_in, rows, gate_up);
        case 7:
            return matrix_bytes<7>(n_in, rows, gate_up);
        case 8:
            return matrix_bytes<8>(n_in, rows, gate_up);
        case 12:
            return matrix_bytes<12>(n_in, rows, gate_up);
        case 13:
            return matrix_bytes<13>(n_in, rows, gate_up);
        case 16:
            return matrix_bytes<16>(n_in, rows, gate_up);
        case 17:
            return matrix_bytes<17>(n_in, rows, gate_up);
        case 18:
            return matrix_bytes<18>(n_in, rows, gate_up);
        case 19:
            return matrix_bytes<19>(n_in, rows, gate_up);
        case 22:
            return matrix_bytes<22>(n_in, rows, gate_up);
        case 39:
            return matrix_bytes<39>(n_in, rows, gate_up);
        case 20:
            return matrix_bytes<20>(n_in, rows, gate_up);
        case 40:
            return matrix_bytes<40>(n_in, rows, gate_up);
        case 42:
            return matrix_bytes<42>(n_in, rows, gate_up);
        default:
            return 0;
        }
    }

    template <int qtype>
    fn repack_launch(const void *raw, void *out, int n_in, int rows, bool gate_up,
                     cudaStream_t s) -> void
    {
        const int unit_rows = gate_up ? gu_unit<qtype> : 1;
        if (rows % unit_rows != 0)
            throw std::runtime_error("ink_expert_repack: rows in units of " + std::to_string(unit_rows));
        const unsigned grid =
            (unsigned)(((size_t)rows * (n_in / QK8_1) + 255) / 256);
        repack_kernel<qtype><<<grid, 256, 0, s>>>((const u8 *)raw, (u8 *)out, n_in, rows, unit_rows);
    }

    fn ink_expert_repack(int ggml_type, const void *raw, void *out, int n_in,
                         int rows, bool gate_up, void *stream) -> void
    {
        const cudaStream_t s = (cudaStream_t)stream;
        switch (ggml_type)
        {
        case 6:
            repack_launch<6>(raw, out, n_in, rows, gate_up, s);
            break;
        case 7:
            repack_launch<7>(raw, out, n_in, rows, gate_up, s);
            break;
        case 8:
            repack_launch<8>(raw, out, n_in, rows, gate_up, s);
            break;
        case 12:
            repack_launch<12>(raw, out, n_in, rows, gate_up, s);
            break;
        case 13:
            repack_launch<13>(raw, out, n_in, rows, gate_up, s);
            break;
        case 16:
            repack_launch<16>(raw, out, n_in, rows, gate_up, s);
            break;
        case 17:
            repack_launch<17>(raw, out, n_in, rows, gate_up, s);
            break;
        case 18:
            repack_launch<18>(raw, out, n_in, rows, gate_up, s);
            break;
        case 19:
            repack_launch<19>(raw, out, n_in, rows, gate_up, s);
            break;
        case 22:
            repack_launch<22>(raw, out, n_in, rows, gate_up, s);
            break;
        case 39:
            repack_launch<39>(raw, out, n_in, rows, gate_up, s);
            break;
        case 20:
            repack_launch<20>(raw, out, n_in, rows, gate_up, s);
            break;
        case 40:
            repack_launch<40>(raw, out, n_in, rows, gate_up, s);
            break;
        case 42:
            repack_launch<42>(raw, out, n_in, rows, gate_up, s);
            break;
        default:
            throw std::runtime_error("ink_expert_repack: type " + std::to_string(ggml_type));
        }
        check("ink_expert_repack");
    }

    fn ink_expert_repack_q8_nvfp4(const void *raw, void *out, int n_in, int rows,
                                  bool gate_up, float scale_mult, void *stream)
        -> void
    {
        const int unit_rows = gate_up ? gu_unit<40> : 1;
        const unsigned grid =
            (unsigned)(((size_t)rows * (n_in / QK8_1) + 255) / 256);
        repack_q8_nvfp4_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>((const u8 *)raw, (u8 *)out, n_in, rows, unit_rows, scale_mult);
        check("ink_expert_repack_q8_nvfp4");
    }

    fn ink_quantize_q8_1(const float *x, void *xq, int n, int rows, void *stream)
        -> void
    {
        if (n % QK8_1 != 0)
            throw std::runtime_error("ink_quantize_q8_1: a multiple of 32 values");
        quantize_q8_1_kernel<<<row_blocks(rows * (n / QK8_1)),
        dim3(warp_size, quant_rows), 0,
        (cudaStream_t)stream>>>(x, (block_q8_1 *)xq, n,
                                  rows);
        check("ink_quantize_q8_1");
    }

    fn ink_expert_gate_up(const ink_expert_layer &e, const i32 *ids, const void *xq,
                          float *gu, int n_tokens, int n_used, i32 *miss,
                          void *stream, const float *weights) -> void
    {
        const int block = ink_expert_block(e.type_gu);
        if (block == 0 || e.n_embd % block != 0 || e.n_embd % QK8_1 != 0)
            throw std::runtime_error("ink_expert_gate_up: type " + std::to_string(e.type_gu) + " rows of " + std::to_string(e.n_embd));
        cudaStream_t s = (cudaStream_t)stream;
        switch (e.type_gu)
        {
        case 6:
            launch_gate_up<6>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 7:
            launch_gate_up<7>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 8:
            launch_gate_up<8>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 12:
            launch_gate_up<12>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 13:
            launch_gate_up<13>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 16:
            launch_gate_up<16>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 17:
            launch_gate_up<17>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 18:
            launch_gate_up<18>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 19:
            launch_gate_up<19>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 22:
            launch_gate_up<22>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 39:
            launch_gate_up<39>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 20:
            launch_gate_up<20>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        case 40:
            launch_gate_up<40>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        default:
            launch_gate_up<42>(e, ids, xq, gu, n_tokens, n_used, miss, s, weights);
            break;
        }
        check("ink_expert_gate_up");
    }

    fn ink_expert_group(const i32 *ids, i32 *order, i32 *lead, int n_pairs,
                        void *stream) -> void
    {
        if (n_pairs > group_pairs)
            throw std::runtime_error("ink_expert_group: at most 1024 pairs");
        group_kernel<<<1, std::min(group_pairs, (n_pairs + 31) / 32 * 32), 0,
        (cudaStream_t)stream>>>(ids, order, lead, n_pairs);
        check("ink_expert_group");
    }

    namespace
    {
        template <int qtype>
        fn launch_rows(const ink_expert_layer &e, bool down, const i32 *ids,
                       const i32 *order, const i32 *lead, const void *x, float *out,
                       int n_pairs, int n_used, i32 *miss, cudaStream_t stream) -> void
        {
            const int n_in = down ? e.n_ff : e.n_embd,
                      n_out = down ? e.n_embd : 2 * e.n_ff;
            const int per_unit =
                blocks_per_token((n_out + gu_rows - 1) / gu_rows, n_pairs);
            rows_kernel<qtype><<<per_unit * n_pairs, block_threads, ink_q8_1_bytes(n_in, ink_group),
            stream>>>(e.arena, e.slot, down ? e.down_at : 0, ids, order, lead,
                        (const block_q8_1 *)x, down ? 1 : n_used, out, n_in, n_out,
                        per_unit, miss, down ? 1 : gu_unit<qtype>);
        }
    }

    fn ink_expert_rows(const ink_expert_layer &e, bool down, const i32 *ids,
                       const i32 *order, const i32 *lead, const void *x, float *out,
                       int n_pairs, int n_used, i32 *miss, void *stream) -> void
    {
        const int type = down ? e.type_d : e.type_gu,
                  n_in = down ? e.n_ff : e.n_embd, block = ink_expert_block(type);
        if (block == 0 || n_in % block != 0)
            throw std::runtime_error("ink_expert_rows: type " + std::to_string(type) + " rows of " + std::to_string(n_in));
        cudaStream_t s = (cudaStream_t)stream;
        switch (type)
        {
        case 6:
            launch_rows<6>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                           miss, s);
            break;
        case 7:
            launch_rows<7>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                           miss, s);
            break;
        case 8:
            launch_rows<8>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                           miss, s);
            break;
        case 12:
            launch_rows<12>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 13:
            launch_rows<13>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 16:
            launch_rows<16>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 17:
            launch_rows<17>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 18:
            launch_rows<18>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 19:
            launch_rows<19>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 22:
            launch_rows<22>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 39:
            launch_rows<39>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 20:
            launch_rows<20>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        case 40:
            launch_rows<40>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        default:
            launch_rows<42>(e, down, ids, order, lead, x, out, n_pairs, n_used,
                            miss, s);
            break;
        }
        check("ink_expert_rows");
    }

    fn ink_expert_sum(const ink_expert_layer &e, const i32 *ids,
                      const float *weights, const float *rows, float *out,
                      int n_tokens, int n_used, void *stream) -> void
    {
        if (e.n_embd % 4 == 0 && n_used <= max_used)
        {
            const int n4 = e.n_embd / 4;
            sum4_kernel<<<dim3((n4 + block_threads - 1) / block_threads, n_tokens),
            block_threads, 0, (cudaStream_t)stream>>>(ids, weights, e.scale_d, rows, out, n4, n_used);
            check("ink_expert_sum");
            return;
        }
        const size_t n = (size_t)n_tokens * e.n_embd;
        sum_kernel<<<(unsigned)((n + block_threads - 1) / block_threads),
        block_threads, 0, (cudaStream_t)stream>>>(ids, weights, e.scale_d, rows, out, e.n_embd, n_used, n);
        check("ink_expert_sum");
    }

    fn ink_expert_situ(const ink_expert_layer &e, const i32 *ids, const float *gu,
                       void *act, int n_pairs, float beta, float linear_beta,
                       void *stream, const float *weights) -> void
    {
        if (e.n_ff % QK8_1 != 0)
            throw std::runtime_error(
                "ink_expert_situ: a multiple of 32 activations");
        const float inv_beta = 1.0f / beta,
                    inv_lb = linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f;
        const int qr = (n_pairs <= 16 && expert_sm_count() >= 48) ? 1 : quant_rows;
        situ_quantize_kernel<<<dim3((unsigned)((e.n_ff / QK8_1 + qr - 1) / qr), n_pairs),
        dim3(warp_size, qr), 0,
        (cudaStream_t)stream>>>(gu, e.scale_gu, ids, weights, (block_q8_1 *)act, e.n_ff, beta, inv_beta,
                                  linear_beta, inv_lb);
        check("ink_expert_situ");
    }

    fn ink_expert_down(const ink_expert_layer &e, const i32 *ids,
                       const float *weights, const void *act, float *out,
                       int n_tokens, int n_used, void *stream,
                       const ink_residual *tail_in) -> void
    {
        const int block = ink_expert_block(e.type_d);
        const ink_residual tail = tail_in ? *tail_in : ink_residual{};
        if (tail.x && n_tokens != 1)
            throw std::runtime_error(
                "ink_expert_down: the residual step takes one token");
        if (block == 0 || e.n_ff % block != 0 || n_used > max_used)
            throw std::runtime_error("ink_expert_down: type " + std::to_string(e.type_d) + " rows of " + std::to_string(e.n_ff));
        cudaStream_t s = (cudaStream_t)stream;
        switch (e.type_d)
        {
        case 6:
            launch_down<6>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 7:
            launch_down<7>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 8:
            launch_down<8>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 12:
            launch_down<12>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 13:
            launch_down<13>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 16:
            launch_down<16>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 17:
            launch_down<17>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 18:
            launch_down<18>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 19:
            launch_down<19>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 22:
            launch_down<22>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 39:
            launch_down<39>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 20:
            launch_down<20>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        case 40:
            launch_down<40>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        default:
            launch_down<42>(e, ids, weights, act, out, n_tokens, n_used, s, tail);
            break;
        }
        check("ink_expert_down");
    }

    __global__ fn pull_assign_kernel(i64 *__restrict__ slot,
                                     ink_spares_t *__restrict__ sp,
                                     const i32 *__restrict__ ids,
                                     float *__restrict__ weights, int n, u64 host,
                                     u64 stride, i64 *__restrict__ work,
                                     i32 *__restrict__ log, float cold_min,
                                     int cold_cap, float cold_mass) -> void
    {
        if (threadIdx.x)
            return;
        int used = sp->used, count = 0;
        if (weights && (cold_min > 0.0f || cold_cap > 0) && cold_mass > 0.0f && n <= 16)
        {
            float orig_sum = 0.0f, orig_sq = 0.0f;
            int order[16];
            int n_act = 0;
            for (int i = 0; i < n; ++i)
                if (weights[i] > 0.0f)
                {
                    orig_sum += weights[i];
                    orig_sq += weights[i] * weights[i];
                    order[n_act++] = i;
                }
            for (int a = 0; a < n_act; ++a)
                for (int b = a + 1; b < n_act; ++b)
                    if (weights[order[b]] > weights[order[a]])
                    {
                        const int tmp = order[a];
                        order[a] = order[b];
                        order[b] = tmp;
                    }
            const float thresh = cold_min * orig_sum;
            const float max_single = 0.16f * orig_sum;
            const float max_drop = cold_mass * orig_sum;
            float kept_sq = 0.0f, dropped_sum = 0.0f;
            int cold_kept = 0;
            for (int r = 0; r < n_act; ++r)
            {
                const int i = order[r];
                const int e = ids[i];
                const float w = weights[i];
                const bool hot = (u64)slot[e] - sp->arena < sp->arena_bytes;
                if (hot)
                {
                    kept_sq += w * w;
                    continue;
                }
                if (r < 2)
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
                    weights[i] = 0.0f;
                    dropped_sum += w;
                }
                else
                {
                    kept_sq += w * w;
                    ++cold_kept;
                }
            }
            if (kept_sq > 0.0f && kept_sq < orig_sq)
            {
                const float gain = sqrtf(orig_sq / kept_sq);
                for (int i = 0; i < n; ++i)
                    if (weights[i] > 0.0f)
                        weights[i] *= gain;
            }
        }
        for (int i = 0; i < n; ++i)
        {
            if (weights && weights[i] == 0.0f)
                continue;
            const int e = ids[i];
            if ((u64)slot[e] - sp->arena < sp->arena_bytes)
                continue;
            if (e < 256 && !((sp->allow[e >> 6] >> (e & 63)) & 1ULL))
                continue;
            int k = -1;

            while (k < 0 && used < sp->count)
            {
                const int v = sp->victim[used];
                bool read = false;
                for (int j = 0; j < n && v >= 0; ++j)
                    if (!weights || weights[j] != 0.0f)
                        read |= ids[j] == v;
                if (!read)
                    k = used;
                ++used;
            }

            if (k < 0)
                break;
            const int v = sp->victim[k];
            if (v >= 0)
                slot[v] = (i64)(host + (u64)v * stride);
            work[1 + 2 * count] = slot[e];
            work[2 + 2 * count] = sp->dst[k];
            slot[e] = sp->dst[k];
            log[1 + count] = e | k << 16;
            ++count;
        }
        sp->used = used;
        work[0] = count;
        log[0] = count;
    }

    cx int pull_blocks = 32;

    __global__ fn pull_copy_kernel(const i64 *__restrict__ work, size_t words)
        -> void
    {
        const int n_items = (int)work[0];
        if (n_items <= 0)
            return;
        const size_t per = (words + pull_blocks - 1) / pull_blocks,
                     beg = (size_t)blockIdx.x * per + threadIdx.x,
                     end = min(words, (size_t)(blockIdx.x + 1) * per);
        for (int item = 0; item < n_items; ++item)
        {
            const uint4 *__restrict__ src = (const uint4 *)work[1 + 2 * item];
            uint4 *__restrict__ dst = (uint4 *)work[2 + 2 * item];
            for (size_t i = beg; i < end; i += blockDim.x)
                dst[i] = src[i];
        }
    }

    fn ink_expert_pull(i64 *slot, ink_spares_t *spares, const i32 *ids, int n_pairs,
                       const u8 *host, size_t stride, i64 *work, i32 *log,
                       void *stream, float *weights, float cold_min, int cold_cap,
                       float cold_mass) -> void
    {
        if (stride % 16)
            throw std::runtime_error(
                "ink_expert_pull: a slot is a multiple of 16 bytes");
        const cudaStream_t s = (cudaStream_t)stream;
        pull_assign_kernel<<<1, warp_size, 0, s>>>(slot, spares, ids, weights, n_pairs, (u64)(uintptr_t)host, (u64)stride, work, log, cold_min, cold_cap, cold_mass);
        pull_copy_kernel<<<pull_blocks, block_threads, 0, s>>>(work, stride / 16);
        check("ink_expert_pull");
    }

    fn ink_expert_read(const ink_expert_layer &e, bool down, const i32 *ids,
                       int n_used, float *sink, void *stream) -> size_t
    {
        const int type = down ? e.type_d : e.type_gu,
                  n_in = down ? e.n_ff : e.n_embd,
                  n_out = down ? e.n_embd : 2 * e.n_ff;
        const size_t bytes = ink_expert_bytes(type, n_in, n_out, !down);
        read_kernel<<<blocks_per_token(1 << 20, 1), block_threads, 0,
        (cudaStream_t)stream>>>(e.arena, e.slot, ids, down ? e.down_at : 0, bytes / 16, n_used, sink);
        check("ink_expert_read");
        return bytes * n_used;
    }

    fn ink_expert_sort(const i32 *ids, i32 *order, i32 *bounds, int n_pairs,
                       int n_expert, void *stream, const float *weights) -> void
    {
        if (n_expert > max_experts)
            throw std::runtime_error("ink_expert_sort: at most 256 experts");
        sort_kernel<<<1, 1024, 0, (cudaStream_t)stream>>>(ids, weights, order, bounds, n_pairs, n_expert);
        check("ink_expert_sort");
    }

    fn ink_expert_situ_f16(const ink_expert_layer &e, const i32 *ids,
                           const float *gu, void *act16, int n_pairs, float beta,
                           float linear_beta, void *stream,
                           const float *weights) -> void
    {
        const float inv_beta = 1.0f / beta,
                    inv_lb = linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f;
        situ_f16_kernel<<<dim3((e.n_ff + 255) / 256, n_pairs), 256, 0,
        (cudaStream_t)stream>>>(gu, e.scale_gu, ids, weights, (__half *)act16, e.n_ff, beta, inv_beta,
                                  linear_beta, inv_lb);
        check("ink_expert_situ_f16");
    }

    fn ink_mmq_scratch(int rows, int n_in) -> size_t
    {
        return (size_t)rows * n_in / 8 * 9 + 64;
    }

    fn ink_expert_mmq(const ink_expert_layer &e, bool down, const i32 *order,
                      const i32 *bounds, const void *xq, int x_div, float *y,
                      int n_expert, int n_pairs, void *scratch, void *stream)
        -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_MMQ");
            int dev = 0, major = 0, minor = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            const int cc = major * 10 + minor;
            return (cc >= 80 || (cc >= 61 && cc < 70)) && (!v || *v != '0');
        }();
        const int type = down ? e.type_d : e.type_gu,
                  n_in = down ? e.n_ff : e.n_embd,
                  n_out = down ? e.n_embd : 2 * e.n_ff;
        const int block = ink_expert_block(type);
        if (!on || block == 0 || n_expert > mq_threads || n_in % mq_k != 0 || n_in % block != 0 || n_out % mq_m != 0)
            return false;
        cudaStream_t s = (cudaStream_t)stream;
        const mq_x x = mmq_gather(xq, order, bounds, n_expert, x_div, n_pairs,
                                  n_in, scratch, s);
        switch (type)
        {
        case 6:
            launch_mmq<6>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 7:
            launch_mmq<7>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 8:
            launch_mmq<8>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 12:
            launch_mmq<12>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 13:
            launch_mmq<13>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 16:
            launch_mmq<16>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 17:
            launch_mmq<17>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 18:
            launch_mmq<18>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 19:
            launch_mmq<19>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 22:
            launch_mmq<22>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 39:
            launch_mmq<39>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 20:
            launch_mmq<20>(e, down, order, bounds, x, y, n_expert, s);
            break;
        case 40:
            launch_mmq<40>(e, down, order, bounds, x, y, n_expert, s);
            break;
        default:
            launch_mmq<42>(e, down, order, bounds, x, y, n_expert, s);
            break;
        }
        check("ink_expert_mmq");
        return true;
    }

    fn ink_dense_mmq(int ggml_type, const void *w, int n_in, int n_out,
                     const void *xq, float *y, int n_tok, void *scratch,
                     void *stream) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_DMMQ");
            int dev = 0, major = 0, minor = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            const int cc = major * 10 + minor;
            return (cc >= 80 || (cc >= 61 && cc < 70)) && v && *v == '1';
        }();
        if (!on || ggml_type != 8 || n_tok <= 0 || n_in % mq_k != 0 || n_out % mq_m != 0)
            return false;
        cudaStream_t s = (cudaStream_t)stream;
        const mq_x x = mmq_gather(xq, nullptr, nullptr, 0, 1, n_tok, n_in,
                                  scratch, s);
        const dim3 grid(n_out / mq_m, (n_tok + mq_n - 1) / mq_n);
        const int8_t *pqs = nullptr;
        const void *pd = nullptr;
        int pn_in = 0, pn_out = 0;
        if (native_q8_0_packed_lookup(w, &pqs, &pd, &pn_in, &pn_out) && pn_in == n_in && pn_out == n_out)
            mmq_dense_kernel<dense_q8_packed><<<grid, mq_threads, 0, s>>>(
                dense_q8_packed{(const i8 *)pqs, (const __half *)pd, n_in, n_in / QK8_1},
                x, y, n_in, n_out);
        else
            mmq_dense_kernel<dense_q8><<<grid, mq_threads, 0, s>>>(
                dense_q8{(const u8 *)w, n_in / QK8_1 * 34}, x, y, n_in, n_out);
        check("ink_dense_mmq");
        return true;
    }

    fn ink_expert_mma(const ink_expert_layer &e, bool down, const i32 *order,
                      const i32 *bounds, const void *x16, int x_div, float *y,
                      int n_expert, int max_rows, void *stream) -> bool
    {
        static const bool tensor_cores = []
        {
            int dev = 0, major = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            return major >= 7;
        }();
        const int type = down ? e.type_d : e.type_gu,
                  n_in = down ? e.n_ff : e.n_embd,
                  n_out = down ? e.n_embd : 2 * e.n_ff;
        const int block = ink_expert_block(type);
        if (!tensor_cores || block == 0 || n_in % mm_k != 0 || n_in % block != 0 || n_out % mm_n != 0)
            return false;
        cudaStream_t s = (cudaStream_t)stream;
        switch (type)
        {
        case 6:
            launch_mma<6>(e, down, order, bounds, x16, x_div, y, n_expert,
                          max_rows, s);
            break;
        case 7:
            launch_mma<7>(e, down, order, bounds, x16, x_div, y, n_expert,
                          max_rows, s);
            break;
        case 8:
            launch_mma<8>(e, down, order, bounds, x16, x_div, y, n_expert,
                          max_rows, s);
            break;
        case 12:
            launch_mma<12>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 13:
            launch_mma<13>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 16:
            launch_mma<16>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 17:
            launch_mma<17>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 18:
            launch_mma<18>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 19:
            launch_mma<19>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 22:
            launch_mma<22>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 39:
            launch_mma<39>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 20:
            launch_mma<20>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        case 40:
            launch_mma<40>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        default:
            launch_mma<42>(e, down, order, bounds, x16, x_div, y, n_expert,
                           max_rows, s);
            break;
        }
        check("ink_expert_mma");
        return true;
    }

}
