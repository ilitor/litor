#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace litor::kernels
{
namespace
{

cx int gtc_hs = 128;
cx int gtc_ch = 32;
cx int gtc_tp = gtc_ch + 1;
cx int gtc_gsb = 2048;
cx int gtc_nb = gtc_gsb / gtc_ch;
cx int gtc_kp = gtc_hs + 8;
cx int gtc_vp_h = 64 + 4;
cx int gtc_vp16_h = 64 + 8;
cx int gtc_pp = gtc_ch + 8;
cx int gtc_cw = 4;

cx size_t gtc_smem_qk = (size_t) 2 * gtc_ch * gtc_kp * 2;
cx size_t gtc_smem_prep_v = (size_t) gtc_ch * gtc_tp * 4;
cx size_t gtc_smem_scan_f32 = 2 * (2 * gtc_ch * gtc_kp * 2 + gtc_ch * 16)
                              + gtc_ch * gtc_vp_h * 4 + 2 * gtc_ch * gtc_pp * 2
                              + 16;
cx size_t gtc_smem_scan_f16 = 2 * (2 * gtc_ch * gtc_kp * 2 + gtc_ch * 16)
                              + gtc_ch * gtc_vp16_h * 2
                              + 2 * gtc_ch * gtc_pp * 2 + 16;

struct gtc_scratch_t
{
    u16* ti = nullptr;
    float* te = nullptr;
    float4* sc = nullptr;
    u16* kq = nullptr;
    u16* pi = nullptr;
    float* kk = nullptr;
    float* qk = nullptr;
};

il fn gtc_scratch(int nk, int nv) -> gtc_scratch_t
{
    static u8* bufs[16] = {};
    static size_t sizes[16] = {};
    gtc_scratch_t r;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
    {
        (void) cudaGetLastError();
        return r;
    }
    const size_t ti_b = (size_t) gtc_nb * nv * gtc_ch * gtc_ch * 2;
    const size_t te_b = (size_t) gtc_nb * nv * 4;
    const size_t sc_b = (size_t) gtc_nb * nv * gtc_ch * 16;
    const size_t kq_b = (size_t) gtc_nb * nk * 2 * gtc_ch * gtc_hs * 2;
    const size_t pi_b = (size_t) gtc_nb * nv * gtc_ch * gtc_ch * 2;
    const size_t kk_b = (size_t) gtc_nb * nk * gtc_ch * gtc_ch * 4;
    const size_t qk_b = kk_b;
    const size_t need = ti_b + te_b + sc_b + kq_b + pi_b + kk_b + qk_b;
    if (bufs[dev] && sizes[dev] < need)
    {
        cudaFree(bufs[dev]);
        bufs[dev] = nullptr;
    }
    if (!bufs[dev])
    {
        if (cudaMalloc(&bufs[dev], need) != cudaSuccess)
        {
            (void) cudaGetLastError();
            bufs[dev] = nullptr;
            return r;
        }
        sizes[dev] = need;
    }
    u8* p = bufs[dev];
    r.ti = reinterpret_cast<u16*>(p);
    r.te = reinterpret_cast<float*>(p + ti_b);
    r.sc = reinterpret_cast<float4*>(p + ti_b + te_b);
    r.kq = reinterpret_cast<u16*>(p + ti_b + te_b + sc_b);
    r.pi = reinterpret_cast<u16*>(p + ti_b + te_b + sc_b + kq_b);
    r.kk = reinterpret_cast<float*>(p + ti_b + te_b + sc_b + kq_b + pi_b);
    r.qk = reinterpret_cast<float*>(p + ti_b + te_b + sc_b + kq_b + pi_b + kk_b);
    return r;
}

__device__ __forceinline__ fn gtc_cp4(void* smem, const void* gmem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(
                     (u32) __cvta_generic_to_shared(smem)),
                 "l"(gmem));
#else
    *static_cast<u32*>(smem) = *static_cast<const u32*>(gmem);
#endif
}

__device__ __forceinline__ fn gtc_cp16(void* smem, const void* gmem) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                     (u32) __cvta_generic_to_shared(smem)),
                 "l"(gmem));
#else
    *static_cast<uint4*>(smem) = *static_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ fn gtc_cp_commit() -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ fn gtc_cp_wait_all() -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

__device__ __forceinline__ fn gtc_wmax(float v) -> float
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ fn gtc_pow2(int e) -> float
{
    return __int_as_float((e + 127) << 23);
}

__device__ __forceinline__ fn gtc_scale_exp(float m) -> int
{
    if (m == 0.0f)
        return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}

__device__ __forceinline__ fn gtc_ldsm_x4(u32 (&r)[4], const void* smem) -> void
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

__device__ __forceinline__ fn gtc_ldsm_x4_tr(u32 (&r)[4],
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

__device__ __forceinline__ fn gtc_mma_f16(float (&c)[4], const u32 (&a)[4],
                                          u32 b0, u32 b1) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ fn gtc_mma_f16_f16(u32 (&c)[2], const u32 (&a)[4],
                                              u32 b0, u32 b1) -> void
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ fn gtc_f16x2(float x0, float x1) -> u32
{
    union
    {
        __half2 h;
        u32 u;
    } cv;
    cv.h = __floats2half2_rn(x0, x1);
    return cv.u;
}

__device__ __forceinline__ fn gtc_store4(u16* dst, float4 v, float sc) -> void
{
    const u32 h0 = gtc_f16x2(v.x * sc, v.y * sc);
    const u32 h1 = gtc_f16x2(v.z * sc, v.w * sc);
    *reinterpret_cast<uint2*>(dst) = make_uint2(h0, h1);
}

__device__ __forceinline__ fn gtc_lds128(const float4* p) -> float4
{
    float4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((u32) __cvta_generic_to_shared(p)));
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ fn gtc_prod_state(const float (&s)[16][4], float sa,
                                             const u16* kh, const u16* qh,
                                             float (&xt)[4][4],
                                             float (&qs)[4][4]) -> void
{
    const int lane = threadIdx.x & 31;
    const int off =
        (8 * (lane >> 4) + (lane & 7)) * gtc_kp + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < gtc_hs / 16; ++kk)
    {
        const u32 ah[4] = {
            gtc_f16x2(s[2 * kk][0] * sa, s[2 * kk][1] * sa),
            gtc_f16x2(s[2 * kk][2] * sa, s[2 * kk][3] * sa),
            gtc_f16x2(s[2 * kk + 1][0] * sa, s[2 * kk + 1][1] * sa),
            gtc_f16x2(s[2 * kk + 1][2] * sa, s[2 * kk + 1][3] * sa),
        };
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
        {
            const int o = off + 16 * hf * gtc_kp + 16 * kk;
            u32 bh[4];
            gtc_ldsm_x4(bh, kh + o);
            gtc_mma_f16(xt[2 * hf], ah, bh[0], bh[1]);
            gtc_mma_f16(xt[2 * hf + 1], ah, bh[2], bh[3]);
            gtc_ldsm_x4(bh, qh + o);
            gtc_mma_f16(qs[2 * hf], ah, bh[0], bh[1]);
            gtc_mma_f16(qs[2 * hf + 1], ah, bh[2], bh[3]);
        }
    }
}

__device__ __forceinline__ fn gtc_prod_dt(const float (&dt)[4][4], float sd,
                                          const u16* ph,
                                          float (&ot)[4][4]) -> void
{
    const int lane = threadIdx.x & 31;
    const int off =
        (8 * (lane >> 4) + (lane & 7)) * gtc_pp + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < gtc_ch / 16; ++ks)
    {
        const u32 ah[4] = {
            gtc_f16x2(dt[2 * ks][0] * sd, dt[2 * ks][1] * sd),
            gtc_f16x2(dt[2 * ks][2] * sd, dt[2 * ks][3] * sd),
            gtc_f16x2(dt[2 * ks + 1][0] * sd, dt[2 * ks + 1][1] * sd),
            gtc_f16x2(dt[2 * ks + 1][2] * sd, dt[2 * ks + 1][3] * sd),
        };
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
        {
            if (ks == 1 && hf == 0)
                continue;
            const int o = off + 16 * hf * gtc_pp + 16 * ks;
            u32 bh[4];
            gtc_ldsm_x4(bh, ph + o);
            gtc_mma_f16(ot[2 * hf], ah, bh[0], bh[1]);
            gtc_mma_f16(ot[2 * hf + 1], ah, bh[2], bh[3]);
        }
    }
}

__device__ __forceinline__ fn gtc_update_state(float (&s)[16][4],
                                               const float (&dd)[4][4],
                                               const u16* kh) -> void
{
    const int lane = threadIdx.x & 31;
    const int off =
        (8 * ((lane >> 3) & 1) + (lane & 7)) * gtc_kp + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < gtc_ch / 16; ++ks)
    {
        const u32 ah[4] = {
            gtc_f16x2(dd[2 * ks][0], dd[2 * ks][1]),
            gtc_f16x2(dd[2 * ks][2], dd[2 * ks][3]),
            gtc_f16x2(dd[2 * ks + 1][0], dd[2 * ks + 1][1]),
            gtc_f16x2(dd[2 * ks + 1][2], dd[2 * ks + 1][3]),
        };
#pragma unroll
        for (int hf = 0; hf < gtc_hs / 16; ++hf)
        {
            const int o = off + 16 * ks * gtc_kp + 16 * hf;
            u32 bh[4];
            gtc_ldsm_x4_tr(bh, kh + o);
            gtc_mma_f16(s[2 * hf], ah, bh[0], bh[1]);
            gtc_mma_f16(s[2 * hf + 1], ah, bh[2], bh[3]);
        }
    }
}

template <bool h_f16>
__global__ fn __launch_bounds__(256)
k_gdn_tc_qk(const void* __restrict__ hv, u16* __restrict__ kq,
            float* __restrict__ kk_out, float* __restrict__ qk_out, int nk,
            int chs, i64 t0, i64 total_t, float eps) -> void
{
    extern __shared__ __align__(16) u16 im[];
    const int ch = blockIdx.x, qh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const i64 tb = t0 + (i64) ch * gtc_ch;
    const int n = (int) min((i64) gtc_ch, total_t - tb);
    u16* img = kq + ((size_t) ch * nk + qh) * 2 * gtc_ch * gtc_hs;
    const int r = 4 * lane;

#pragma unroll
    for (int m = 0; m < gtc_ch / 8; ++m)
    {
        const int t = warp + 8 * m;
        const int o = t * gtc_kp + r;
        uint2 ku = make_uint2(0, 0), qu = make_uint2(0, 0);
        if (t < n)
        {
            float4 kv, qv;
            const size_t base = (size_t) (tb + t) * chs + r;
            if constexpr (h_f16)
            {
                const auto* hf = static_cast<const __half*>(hv);
                const uint2 rk = *reinterpret_cast<const uint2*>(
                    hf + base + (size_t) (nk + qh) * gtc_hs);
                const uint2 rq = *reinterpret_cast<const uint2*>(
                    hf + base + (size_t) qh * gtc_hs);
                const float2 k0 =
                    __half22float2(*reinterpret_cast<const __half2*>(&rk.x));
                const float2 k1 =
                    __half22float2(*reinterpret_cast<const __half2*>(&rk.y));
                const float2 q0 =
                    __half22float2(*reinterpret_cast<const __half2*>(&rq.x));
                const float2 q1 =
                    __half22float2(*reinterpret_cast<const __half2*>(&rq.y));
                kv = make_float4(k0.x, k0.y, k1.x, k1.y);
                qv = make_float4(q0.x, q0.y, q1.x, q1.y);
            }
            else
            {
                const auto* hf = static_cast<const float*>(hv);
                kv = *reinterpret_cast<const float4*>(
                    hf + base + (size_t) (nk + qh) * gtc_hs);
                qv = *reinterpret_cast<const float4*>(
                    hf + base + (size_t) qh * gtc_hs);
            }
            const float kss =
                wsum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float qss =
                wsum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float ksc = rsqrtf(kss + eps) * 64.0f;
            const float qsc = rsqrtf(qss + eps) * 64.0f;
            ku = make_uint2(gtc_f16x2(kv.x * ksc, kv.y * ksc),
                            gtc_f16x2(kv.z * ksc, kv.w * ksc));
            qu = make_uint2(gtc_f16x2(qv.x * qsc, qv.y * qsc),
                            gtc_f16x2(qv.z * qsc, qv.w * qsc));
        }
        *reinterpret_cast<uint2*>(im + o) = ku;
        *reinterpret_cast<uint2*>(im + gtc_ch * gtc_kp + o) = qu;
        *reinterpret_cast<uint2*>(img + t * gtc_hs + r) = ku;
        *reinterpret_cast<uint2*>(img + gtc_ch * gtc_hs + t * gtc_hs + r) = qu;
    }
    __syncthreads();

    const int pr = warp >> 2, mt = (warp >> 1) & 1, np_ = warp & 1;
    const u16* ah_ = im + pr * gtc_ch * gtc_kp
                     + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * gtc_kp
                     + 8 * (lane >> 4);
    const u16* bh_ = im + (16 * np_ + 8 * (lane >> 4) + (lane & 7)) * gtc_kp
                     + 8 * ((lane >> 3) & 1);
    float c[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < gtc_hs / 16; ++kk)
    {
        u32 ah[4], bh[4];
        gtc_ldsm_x4(ah, ah_ + 16 * kk);
        gtc_ldsm_x4(bh, bh_ + 16 * kk);
        gtc_mma_f16(c[0], ah, bh[0], bh[1]);
        gtc_mma_f16(c[1], ah, bh[2], bh[3]);
    }
    float* g = (pr ? qk_out : kk_out)
               + ((size_t) ch * nk + qh) * gtc_ch * gtc_ch;
    const int gid = lane >> 2, tig = lane & 3;
    const float sc_inv = gtc_pow2(-12);
#pragma unroll
    for (int j = 0; j < 2; ++j)
    {
        const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
        const int col0 = 16 * np_ + 8 * j + 2 * tig, col1 = col0 + 1;
        g[t0_ * gtc_ch + col0] = col0 <= t0_ ? c[j][0] * sc_inv : 0.0f;
        g[t0_ * gtc_ch + col1] = col1 <= t0_ ? c[j][1] * sc_inv : 0.0f;
        g[t1_ * gtc_ch + col0] = col0 <= t1_ ? c[j][2] * sc_inv : 0.0f;
        g[t1_ * gtc_ch + col1] = col1 <= t1_ ? c[j][3] * sc_inv : 0.0f;
    }
}

__global__ fn __launch_bounds__(64)
k_gdn_tc_prep_v(const float* __restrict__ ab, const float* __restrict__ dtb,
                const float* __restrict__ ssm_a,
                const float* __restrict__ kk_in,
                const float* __restrict__ qk_in, u16* __restrict__ ti,
                float* __restrict__ te, float4* __restrict__ sc,
                u16* __restrict__ pi, int nk, int nv, i64 t0,
                i64 total_t) -> void
{
    extern __shared__ __align__(16) float sa[];
    const int ch = blockIdx.x, vh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = vh % nk;
    const i64 tb = t0 + (i64) ch * gtc_ch;
    const int n = (int) min((i64) gtc_ch, total_t - tb);
    const int i = lane;

    float b = 0.0f, gam = 0.0f;
    if (i < n)
    {
        const float* abt = ab + (tb + i) * 2 * (i64) nv;
        const float x = abt[vh] + dtb[vh];
        gam = (x > 20.0f ? x : log1pf(expf(x))) * ssm_a[vh];
        b = 1.0f / (1.0f + expf(-abt[nv + vh]));
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o)
            gam += u;
    }
    const size_t qk_base = ((size_t) ch * nk + qh) * gtc_ch * gtc_ch;
    if (warp == 1)
    {
        const float* sqk = qk_in + qk_base;
        u16* ph = pi + ((i64) ch * nv + vh) * gtc_ch * gtc_ch;
#pragma unroll
        for (int t = 0; t < gtc_ch; ++t)
        {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p =
                (i <= t ? expf(gt - gam) * __ldg(sqk + t * gtc_ch + i) : 0.0f)
                * 64.0f;
            ph[t * gtc_ch + i] = __half_as_ushort(__float2half_rn(p));
        }
        const float gl = __shfl_sync(0xffffffffu, gam, gtc_ch - 1);
        sc[((i64) ch * nv + vh) * gtc_ch + i] =
            make_float4(b, expf(gam), expf(gl - gam), gam);
        return;
    }
    const float* skk = kk_in + qk_base;
#pragma unroll
    for (int t = 0; t < gtc_ch; ++t)
    {
        const float gt = __shfl_sync(0xffffffffu, gam, t);
        const float bt = __shfl_sync(0xffffffffu, b, t);
        sa[t * gtc_tp + i] =
            i < t ? bt * __expf(gt - gam) * __ldg(skk + t * gtc_ch + i)
                  : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    float tv[gtc_ch];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < gtc_ch; ++t)
    {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k)
            v = fmaf(-sa[t * gtc_tp + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < gtc_ch; ++t)
        mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(
        gtc_wmax(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float st = gtc_pow2(et);
    u16* th = ti + ((i64) ch * nv + vh) * gtc_ch * gtc_ch;
#pragma unroll
    for (int t = 0; t < gtc_ch; ++t)
        th[t * gtc_ch + i] = __half_as_ushort(__float2half_rn(tv[t] * st));
    if (i == 0)
        te[(i64) ch * nv + vh] = gtc_pow2(-et);
}

template <bool h_f16>
__global__ fn __launch_bounds__(gtc_cw * 32, 2)
k_gdn_tc_scan(float* __restrict__ state, const void* __restrict__ hv,
              const u16* __restrict__ tig_, const float* __restrict__ teg,
              const float4* __restrict__ scg, const u16* __restrict__ kqg,
              const u16* __restrict__ pig, float* __restrict__ oc_out, i64 t0,
              int nch, i64 total_t, int nk, int nv, int chs) -> void
{
    cx int nt = gtc_cw * 32;
    cx size_t sv_bytes = h_f16 ? (size_t) gtc_ch * gtc_vp16_h * 2
                               : (size_t) gtc_ch * gtc_vp_h * 4;
    extern __shared__ __align__(16) u8 gtc_sm[];
    u16* kh = reinterpret_cast<u16*>(gtc_sm);
    u16* qh = kh + 2 * gtc_ch * gtc_kp;
    u8* sv_raw = reinterpret_cast<u8*>(qh + 2 * gtc_ch * gtc_kp);
    u16* th = reinterpret_cast<u16*>(sv_raw + sv_bytes);
    u16* ph = th + gtc_ch * gtc_pp;
    float4* sc = reinterpret_cast<float4*>(ph + gtc_ch * gtc_pp);
    float* ste = reinterpret_cast<float*>(sc + 2 * gtc_ch);

    const int vh = blockIdx.x, qhd = vh % nk;
    const int c_blk = (int) blockIdx.y * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) nv * gtc_hs;

    auto stage = [&](int ch, int b, int parts)
    {
        const i64 c_t0 = t0 + (i64) ch * gtc_ch;
        const int n = (int) min((i64) gtc_ch, total_t - c_t0);
        if (parts & 1)
        {
            const u16* img = kqg + ((size_t) ch * nk + qhd) * 2 * gtc_ch * gtc_hs;
#pragma unroll
            for (int m = 0; m < 2 * gtc_ch * gtc_hs / 8 / nt; ++m)
            {
                const int pc = tid + nt * m;
                const int im = pc / (gtc_ch * gtc_hs / 8);
                const int t = (pc % (gtc_ch * gtc_hs / 8)) / (gtc_hs / 8);
                const int r = (pc % (gtc_hs / 8)) * 8;
                u16* dst = (im == 0 ? kh : qh) + (b * gtc_ch + t) * gtc_kp + r;
                gtc_cp16(dst, img + (im * gtc_ch + t) * gtc_hs + r);
            }
            if (tid < gtc_ch)
                gtc_cp16(sc + b * gtc_ch + tid,
                         scg + ((i64) ch * nv + vh) * gtc_ch + tid);
            if (tid == 0)
                gtc_cp4(ste + b, teg + (i64) ch * nv + vh);
        }
        if (parts & 2)
        {
            if constexpr (h_f16)
            {
                const auto* hf = static_cast<const __half*>(hv);
                auto* sv16 = reinterpret_cast<__half*>(sv_raw);
#pragma unroll
                for (int m = 0; m < gtc_ch * 64 / 8 / nt; ++m)
                {
                    const int p = tid + nt * m;
                    const int t = p >> 3, r = (p & 7) * 8;
                    __half* dst = sv16 + t * gtc_vp16_h + r;
                    if (t < n)
                        gtc_cp16(dst, hf + (c_t0 + t) * chs + 2 * nk * gtc_hs
                                          + vh * gtc_hs + c_blk + r);
                    else
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            else
            {
                const auto* hf = static_cast<const float*>(hv);
                auto* sv = reinterpret_cast<float*>(sv_raw);
#pragma unroll
                for (int m = 0; m < gtc_ch * 64 / 4 / nt; ++m)
                {
                    const int p = tid + nt * m;
                    const int t = p >> 4, r = (p & 15) * 4;
                    float* dst = sv + t * gtc_vp_h + r;
                    if (t < n)
                        gtc_cp16(dst, hf + (c_t0 + t) * chs + 2 * nk * gtc_hs
                                          + vh * gtc_hs + c_blk + r);
                    else
                        *reinterpret_cast<float4*>(dst) =
                            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            {
                const int t = tid >> 2;
                const int col = (tid & 3) * 8;
                const i64 src = (((i64) ch * nv + vh) * gtc_ch + t) * gtc_ch
                                + col;
                const int dst = t * gtc_pp + col;
                gtc_cp16(th + dst, tig_ + src);
                gtc_cp16(ph + dst, pig + src);
            }
        }
        gtc_cp_commit();
    };

    const int c_loc = 16 * warp;
    const int c0 = c_blk + c_loc;
    float s[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int r0 = 8 * j + 2 * tig;
        const float* p0 =
            state + ((size_t) r0 * nv + vh) * gtc_hs + c0 + gid;
        const float* p1 =
            state + ((size_t) (r0 + 1) * nv + vh) * gtc_hs + c0 + gid;
        s[j][0] = p0[0];
        s[j][1] = p1[0];
        s[j][2] = p0[8];
        s[j][3] = p1[8];
    }

    stage(0, 0, 3);
    const float out_scale = rsqrtf((float) gtc_hs);
    for (int ch = 0; ch < nch; ++ch)
    {
        const int b = ch & 1;
        const i64 c_t0 = t0 + (i64) ch * gtc_ch;
        const int n = (int) min((i64) gtc_ch, total_t - c_t0);
        gtc_cp_wait_all();
        __syncthreads();
        if (ch + 1 < nch)
            stage(ch + 1, b ^ 1, 1);

        const u16* bkh = kh + b * gtc_ch * gtc_kp;
        const u16* bqh = qh + b * gtc_ch * gtc_kp;
        const float4* bsc = sc + b * gtc_ch;

        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                m8[(2 * j + (q >> 1)) & 7] =
                    fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float mm =
            fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])),
                  fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_wmax(mm));
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state(s, gtc_pow2(es), bkh, bqh, xt, qs);

        const float e_s = gtc_pow2(-(6 + es));
        float yt[4][4];
#pragma unroll
        for (int nt_ = 0; nt_ < 4; ++nt_)
        {
            const float4 s0 = gtc_lds128(bsc + 8 * nt_ + 2 * tig);
            const float4 s1 = gtc_lds128(bsc + 8 * nt_ + 2 * tig + 1);
            const float e0 = s0.y * e_s, e1 = s1.y * e_s;
            float v0, v1, v2, v3;
            if constexpr (h_f16)
            {
                const __half* v = reinterpret_cast<const __half*>(sv_raw)
                                  + (8 * nt_ + 2 * tig) * gtc_vp16_h + c_loc
                                  + gid;
                v0 = __half2float(v[0]);
                v1 = __half2float(v[gtc_vp16_h]);
                v2 = __half2float(v[8]);
                v3 = __half2float(v[gtc_vp16_h + 8]);
            }
            else
            {
                const float* v = reinterpret_cast<const float*>(sv_raw)
                                 + (8 * nt_ + 2 * tig) * gtc_vp_h + c_loc + gid;
                v0 = v[0];
                v1 = v[gtc_vp_h];
                v2 = v[8];
                v3 = v[gtc_vp_h + 8];
            }
            yt[nt_][0] = s0.x * fmaf(-e0, xt[nt_][0], v0);
            yt[nt_][1] = s1.x * fmaf(-e1, xt[nt_][1], v1);
            yt[nt_][2] = s0.x * fmaf(-e0, xt[nt_][2], v2);
            yt[nt_][3] = s1.x * fmaf(-e1, xt[nt_][3], v3);
        }

        float my4[4] = {};
#pragma unroll
        for (int nt_ = 0; nt_ < 4; ++nt_)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                my4[q] = fmaxf(my4[q], fabsf(yt[nt_][q]));
        const int ey = gtc_scale_exp(
            gtc_wmax(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        float dt[4][4] = {};
        gtc_prod_dt(yt, gtc_pow2(ey), th, dt);
        const float syt = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int nt_ = 0; nt_ < 4; ++nt_)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                dt[nt_][q] *= syt;

        float md4[4] = {};
#pragma unroll
        for (int nt_ = 0; nt_ < 4; ++nt_)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                md4[q] = fmaxf(md4[q], fabsf(dt[nt_][q]));
        const int ed = gtc_scale_exp(
            gtc_wmax(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sd = gtc_pow2(ed), so = gtc_pow2(ed + 6),
                    soi = gtc_pow2(-(ed + 6)), eo = gtc_pow2(ed - es);
        float ot[4][4];
#pragma unroll
        for (int nt_ = 0; nt_ < 4; ++nt_)
        {
            const float e0 = gtc_lds128(bsc + 8 * nt_ + 2 * tig).y * eo;
            const float e1 = gtc_lds128(bsc + 8 * nt_ + 2 * tig + 1).y * eo;
            ot[nt_][0] = qs[nt_][0] * e0;
            ot[nt_][1] = qs[nt_][1] * e1;
            ot[nt_][2] = qs[nt_][2] * e0;
            ot[nt_][3] = qs[nt_][3] * e1;
        }
        gtc_prod_dt(dt, sd, ph, ot);
        __syncthreads();
        float (*os)[68] = reinterpret_cast<float (*)[68]>(sv_raw);
        const float oi_sc = soi * out_scale;
#pragma unroll
        for (int nt_ = 0; nt_ < 4; ++nt_)
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                const int t = 8 * nt_ + 2 * tig + (q & 1);
                os[t][c_loc + gid + 8 * (q >> 1)] = ot[nt_][q] * oi_sc;
            }
        __syncthreads();
        {
            const int oc4 = (tid & 15) * 4, ot0 = tid >> 4;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass)
            {
                const int t = ot0 + pass * 8;
                if (t < n)
                    __stcs(reinterpret_cast<float4*>(
                               oc_out + (c_t0 + t) * rs + (size_t) vh * gtc_hs
                               + c_blk + oc4),
                           *reinterpret_cast<const float4*>(&os[t][oc4]));
            }
        }
        __syncthreads();
        if (ch + 1 < nch)
            stage(ch + 1, 0, 2);

        const float spre = gtc_lds128(bsc + gtc_ch - 1).y * so;
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                s[j][q] *= spre;
        float dd[4][4];
#pragma unroll
        for (int nt_ = 0; nt_ < 4; ++nt_)
        {
            const float f0 = gtc_lds128(bsc + 8 * nt_ + 2 * tig).z * sd;
            const float f1 = gtc_lds128(bsc + 8 * nt_ + 2 * tig + 1).z * sd;
            dd[nt_][0] = dt[nt_][0] * f0;
            dd[nt_][1] = dt[nt_][1] * f1;
            dd[nt_][2] = dt[nt_][2] * f0;
            dd[nt_][3] = dt[nt_][3] * f1;
        }
        gtc_update_state(s, dd, bkh);
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                s[j][q] *= soi;
    }

#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int r0 = 8 * j + 2 * tig;
        float* p0 = state + ((size_t) r0 * nv + vh) * gtc_hs + c0 + gid;
        float* p1 = state + ((size_t) (r0 + 1) * nv + vh) * gtc_hs + c0 + gid;
        p0[0] = s[j][0];
        p1[0] = s[j][1];
        p0[8] = s[j][2];
        p1[8] = s[j][3];
    }
}

template <bool h_f16>
il fn gdn_tc_launch_t(float* state, void* conv, const float* ab,
                      const float* dt, const float* ssm_a, float* out,
                      int n_tok, int nk, int nv, float eps,
                      cudaStream_t s) -> bool
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
    {
        (void) cudaGetLastError();
        return false;
    }
    static int dev_major[16] = {}, dev_smem[16] = {};
    if (dev_major[dev] == 0)
    {
        int mj = 0, sm = 0;
        if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev)
                != cudaSuccess
            || cudaDeviceGetAttribute(
                   &sm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)
                   != cudaSuccess)
        {
            (void) cudaGetLastError();
            return false;
        }
        dev_major[dev] = mj > 0 ? mj : -1;
        dev_smem[dev] = sm;
    }
    const int major = dev_major[dev], smem = dev_smem[dev];
    cx size_t smem_scan = h_f16 ? gtc_smem_scan_f16 : gtc_smem_scan_f32;
    if (major < 8 || (size_t) smem < smem_scan || n_tok <= 0)
        return false;
    const gtc_scratch_t sc = gtc_scratch(nk, nv);
    if (!sc.ti)
        return false;
    static bool attrs[16] = {};
    if (dev >= 0 && dev < 16 && !attrs[dev])
    {
        cudaFuncSetAttribute(k_gdn_tc_scan<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) gtc_smem_scan_f32);
        cudaFuncSetAttribute(k_gdn_tc_scan<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        cudaFuncSetAttribute(k_gdn_tc_scan<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) gtc_smem_scan_f16);
        cudaFuncSetAttribute(k_gdn_tc_scan<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        cudaFuncSetAttribute(k_gdn_tc_qk<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) gtc_smem_qk);
        cudaFuncSetAttribute(k_gdn_tc_qk<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) gtc_smem_qk);
        cudaFuncSetAttribute(k_gdn_tc_prep_v,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) gtc_smem_prep_v);
        attrs[dev] = true;
    }
    const int chs = (2 * nk + nv) * gtc_hs;
    for (int t0 = 0; t0 < n_tok; t0 += gtc_gsb)
    {
        const int nch = (std::min(gtc_gsb, n_tok - t0) + gtc_ch - 1) / gtc_ch;
        k_gdn_tc_qk<h_f16><<<dim3((unsigned) nch, (unsigned) nk), 256,
                             gtc_smem_qk, s>>>(conv, sc.kq, sc.kk, sc.qk, nk,
                                               chs, t0, n_tok, eps);
        k_gdn_tc_prep_v<<<dim3((unsigned) nch, (unsigned) nv), 64,
                          gtc_smem_prep_v, s>>>(ab, dt, ssm_a, sc.kk, sc.qk,
                                                sc.ti, sc.te, sc.sc, sc.pi, nk,
                                                nv, t0, n_tok);
        k_gdn_tc_scan<h_f16><<<dim3((unsigned) nv, 2), gtc_cw * 32, smem_scan,
                               s>>>(state, conv, sc.ti, sc.te, sc.sc, sc.kq,
                                    sc.pi, out, t0, nch, n_tok, nk, nv, chs);
    }
    return true;
}

}
}
