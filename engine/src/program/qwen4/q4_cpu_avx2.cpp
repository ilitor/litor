#include "litor/kernels/q4_cpu.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "litor/quant/litor-quant-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#define fn auto
#define il inline
#define cx constexpr

namespace litor::kernels
{
namespace
{

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;

cx int max_nt = 8;

#pragma pack(push, 1)
struct blk_q8_k
{
    float d;
    i8 qs[256];
    i16 bsums[16];
};
struct blk_q8_0
{
    u16 d;
    i8 qs[32];
};
struct blk_q8_1
{
    u16 d;
    u16 s;
    i8 qs[32];
};
struct blk_q4_k
{
    u16 d;
    u16 dmin;
    u8 scales[12];
    u8 qs[128];
};
struct blk_q5_k
{
    u16 d;
    u16 dmin;
    u8 scales[12];
    u8 qh[32];
    u8 qs[128];
};
struct blk_q6_k
{
    u8 ql[128];
    u8 qh[64];
    i8 scales[16];
    u16 d;
};
struct blk_iq4_nl
{
    u16 d;
    u8 qs[16];
};
struct blk_iq4_xs
{
    u16 d;
    u16 scales_h;
    u8 scales_l[4];
    u8 qs[128];
};
struct blk_q4_0
{
    u16 d;
    u8 qs[16];
};
struct blk_q5_1
{
    u16 d;
    u16 m;
    u8 qh[4];
    u8 qs[16];
};
#pragma pack(pop)

static_assert(sizeof(blk_q8_k) == 292);
static_assert(sizeof(blk_q8_0) == 34);
static_assert(sizeof(blk_q8_1) == 36);
static_assert(sizeof(blk_q4_k) == 144);
static_assert(sizeof(blk_q5_k) == 176);
static_assert(sizeof(blk_q6_k) == 210);
static_assert(sizeof(blk_iq4_nl) == 18);
static_assert(sizeof(blk_iq4_xs) == 136);
static_assert(sizeof(blk_q4_0) == 18);
static_assert(sizeof(blk_q5_1) == 24);

il fn h2f(u16 h) noexcept -> float
{
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

il fn f2h(float f) noexcept -> u16
{
    return (u16)_mm_cvtsi128_si32(
        _mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
}

il fn hsum8(__m256 x) noexcept -> float
{
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

il fn hsum4(__m128 x) noexcept -> float
{
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

il fn hsum_i32_8(__m256i a) noexcept -> int
{
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a),
                                    _mm256_extracti128_si256(a, 1));
    const __m128i s64 = _mm_add_epi32(_mm_unpackhi_epi64(s, s), s);
    const __m128i s32 =
        _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s32);
}

il fn set_m128i(__m128i hi, __m128i lo) noexcept -> __m256i
{
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

il fn bytes_from_bits32(const u8 *x) noexcept -> __m256i
{
    u32 x32 = 0;
    std::memcpy(&x32, x, 4);
    const __m256i shuf = _mm256_set_epi64x(
        0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0ll);
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int)x32), shuf);
    b = _mm256_or_si256(b, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfell));
    return _mm256_cmpeq_epi8(b, _mm256_set1_epi64x(-1));
}

il fn bytes_from_nibbles32(const u8 *p) noexcept -> __m256i
{
    const __m128i t = _mm_loadu_si128((const __m128i *)p);
    return _mm256_and_si256(set_m128i(_mm_srli_epi16(t, 4), t),
                            _mm256_set1_epi8(0x0f));
}

alignas(32) cx u8 k_shuf_k4[256] = {
    0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
    0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
    2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,
    2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,  2,  3,
    4,  5,  4,  5,  4,  5,  4,  5,  4,  5,  4,  5,  4,  5,  4,  5,
    4,  5,  4,  5,  4,  5,  4,  5,  4,  5,  4,  5,  4,  5,  4,  5,
    6,  7,  6,  7,  6,  7,  6,  7,  6,  7,  6,  7,  6,  7,  6,  7,
    6,  7,  6,  7,  6,  7,  6,  7,  6,  7,  6,  7,  6,  7,  6,  7,
    8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,
    8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,
    10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};

alignas(16) cx u8 k_shuf_q6[128] = {
    0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1,  1,  1,  1,  1,
    2,  2,  2,  2,  2,  2,  2,  2,  3,  3,  3,  3,  3,  3,  3,  3,
    4,  4,  4,  4,  4,  4,  4,  4,  5,  5,  5,  5,  5,  5,  5,  5,
    6,  6,  6,  6,  6,  6,  6,  6,  7,  7,  7,  7,  7,  7,  7,  7,
    8,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,  9,  9,  9,  9,  9,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
    14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};

alignas(16) cx i8 k_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113};

fn quant_q8_k(const float *x, void *vy, int k) -> void
{
    auto *y = static_cast<blk_q8_k *>(vy);
    const int nb = k / 256;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff);
    const __m256i off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < nb; ++i, x += 256)
    {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 8)
            m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m),
                              _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!(amax > 0.0f))
        {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, 256);
            std::memset(y[i].bsums, 0, 32);
            continue;
        }
        float mx = amax;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < 256; j += 8)
        {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(
                _mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
            if (msk)
            {
                int b = 0;
                while (!((msk >> b) & 1))
                    ++b;
                mx = x[j + b];
                break;
            }
        }
        const float iscale = -127.0f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < 256; j += 32)
        {
            __m256i v[4];
            for (int q = 0; q < 4; ++q)
            {
                const __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
                const __m256 t = _mm256_add_ps(p, magic);
                v[q] = _mm256_min_epi32(
                    _mm256_sub_epi32(
                        _mm256_and_si256(_mm256_castps_si256(t), mant), off),
                    c127);
                v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
            }
            for (int q = 0; q < 2; ++q)
            {
                const __m256i s = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s),
                                           _mm256_extracti128_si256(s, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
                y[i].bsums[j / 16 + q] = (i16)_mm_cvtsi128_si32(s4);
            }
            const __m256i p16a = _mm256_packs_epi32(v[0], v[1]);
            const __m256i p16b = _mm256_packs_epi32(v[2], v[3]);
            const __m256i p8 =
                _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
            _mm256_storeu_si256((__m256i *)(y[i].qs + j), p8);
        }
        y[i].d = 1.0f / iscale;
    }
}

fn quant_q8_0(const float *x, void *vy, int k) -> void
{
    auto *y = static_cast<blk_q8_0 *>(vy);
    const int nb = k / 32;
    const __m256 sbit = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < nb; ++i, x += 32)
    {
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        __m256 ma = _mm256_max_ps(_mm256_andnot_ps(sbit, v0),
                                  _mm256_andnot_ps(sbit, v1));
        ma = _mm256_max_ps(ma, _mm256_andnot_ps(sbit, v2));
        ma = _mm256_max_ps(ma, _mm256_andnot_ps(sbit, v3));
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(ma, 1),
                               _mm256_castps256_ps128(ma));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float ms = _mm_cvtss_f32(m4);
        const float d = ms / 127.0f;
        y[i].d = f2h(d);
        const __m256 mul = _mm256_set1_ps(ms != 0.0f ? 127.0f / ms : 0.0f);
        __m256i i0 = _mm256_cvtps_epi32(
            _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_ROUND_NEAREST));
        __m256i i1 = _mm256_cvtps_epi32(
            _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_ROUND_NEAREST));
        __m256i i2 = _mm256_cvtps_epi32(
            _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_ROUND_NEAREST));
        __m256i i3 = _mm256_cvtps_epi32(
            _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_ROUND_NEAREST));
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i0, i2), perm);
        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
}

fn quant_q8_1(const float *x, void *vy, int k) -> void
{
    auto *y = static_cast<blk_q8_1 *>(vy);
    const int nb = k / 32;
    const __m256 sbit = _mm256_set1_ps(-0.0f);
    const __m256 c127 = _mm256_set1_ps(127.0f);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < nb; ++i, x += 32)
    {
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        __m256 ma = _mm256_max_ps(_mm256_andnot_ps(sbit, v0),
                                  _mm256_andnot_ps(sbit, v1));
        ma = _mm256_max_ps(ma, _mm256_andnot_ps(sbit, v2));
        ma = _mm256_max_ps(ma, _mm256_andnot_ps(sbit, v3));
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(ma, 1),
                               _mm256_castps256_ps128(ma));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float ms = _mm_cvtss_f32(m4);
        if (!(ms > 0.0f))
        {
            y[i].d = 0;
            y[i].s = 0;
            _mm256_storeu_si256((__m256i *)y[i].qs, _mm256_setzero_si256());
            continue;
        }
        const float raw_d = ms / 127.0f;
        const float d = raw_d > 65504.0f ? 65504.0f : raw_d;
        y[i].d = f2h(d);
        const __m256 vd = _mm256_set1_ps(d);
        auto rq = [&](__m256 v) noexcept -> __m256i
        {
            const __m256 u = _mm256_div_ps(v, vd);
            const __m256 sgn = _mm256_and_ps(sbit, u);
            const __m256 au = _mm256_min_ps(_mm256_andnot_ps(sbit, u), c127);
            const __m256 t =
                _mm256_round_ps(au, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __m256 r = _mm256_add_ps(
                t,
                _mm256_and_ps(
                    _mm256_cmp_ps(_mm256_sub_ps(au, t), vhalf, _CMP_GE_OQ),
                    vone));
            return _mm256_cvttps_epi32(_mm256_or_ps(r, sgn));
        };
        __m256i i0 = rq(v0);
        __m256i i1 = rq(v1);
        __m256i i2 = rq(v2);
        __m256i i3 = rq(v3);
        const float s_val =
            h2f(y[i].d) * (float)hsum_i32_8(_mm256_add_epi32(
                              _mm256_add_epi32(i0, i1),
                              _mm256_add_epi32(i2, i3)));
        const float s_clamped =
            s_val > 65504.0f ? 65504.0f
                             : (s_val < -65504.0f ? -65504.0f : s_val);
        y[i].s = f2h(s_clamped);
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i0, i2), perm);
        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
}

il fn unpack_q4_k_hdr(const u8 *sc_bytes, __m128i &mins,
                      __m256i &scales) noexcept -> void
{
    cx u32 km1 = 0x3f3f3f3fu, km2 = 0x0f0f0f0fu, km3 = 0x03030303u;
    u32 ut[4] = {};
    std::memcpy(ut, sc_bytes, 12);
    ut[3] = ((ut[2] >> 4) & km2) | (((ut[1] >> 6) & km3) << 4);
    const u32 ua = ut[1] & km1;
    ut[1] = (ut[2] & km2) | (((ut[0] >> 6) & km3) << 4);
    ut[2] = ua;
    ut[0] &= km1;
    const __m256i ms = _mm256_cvtepu8_epi16(
        _mm_set_epi32((int)ut[3], (int)ut[2], (int)ut[1], (int)ut[0]));
    mins = _mm256_extracti128_si256(ms, 1);
    const __m128i sc128 = _mm256_extracti128_si256(ms, 0);
    scales = set_m128i(sc128, sc128);
}

il fn unpack_q4_k_sub(const u8 *qs, int j, __m256i scales, __m256i m4,
                      __m256i &scl, __m256i &sch, __m256i &q4l,
                      __m256i &q4h) noexcept -> void
{
    scl = _mm256_shuffle_epi8(
        scales, _mm256_loadu_si256((const __m256i *)k_shuf_k4 + 2 * j));
    sch = _mm256_shuffle_epi8(
        scales, _mm256_loadu_si256((const __m256i *)k_shuf_k4 + 2 * j + 1));
    const __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + 32 * j));
    q4l = _mm256_and_si256(qb, m4);
    q4h = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
}

fn dot_q4_k(const blk_q4_k *x, int nb, const void *const *act, int nt,
            float *res) -> void
{
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 acc[max_nt];
    __m128 acc_m[max_nt];
    for (int t = 0; t < nt; ++t)
    {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d), xdmin = h2f(x[i].dmin);
        __m128i mins;
        __m256i scales;
        unpack_q4_k_hdr(x[i].scales, mins, scales);
        __m256i scl[4], sch[4], q4l[4], q4h[4];
        for (int j = 0; j < 4; ++j)
            unpack_q4_k_sub(x[i].qs, j, scales, m4, scl[j], sch[j], q4l[j],
                            q4h[j]);
        for (int t = 0; t < nt; ++t)
        {
            const auto *y = static_cast<const blk_q8_k *>(act[t]) + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums =
                _mm256_loadu_si256((const __m256i *)y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin),
                                    _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)),
                                    acc_m[t]);
            const i8 *q8 = y->qs;
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j)
            {
                const __m256i q8l = _mm256_loadu_si256((const __m256i *)q8);
                q8 += 32;
                const __m256i q8h = _mm256_loadu_si256((const __m256i *)q8);
                q8 += 32;
                const __m256i pl = _mm256_madd_epi16(
                    scl[j], _mm256_maddubs_epi16(q4l[j], q8l));
                const __m256i ph = _mm256_madd_epi16(
                    sch[j], _mm256_maddubs_epi16(q4h[j], q8h));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]) + hsum4(acc_m[t]);
}

fn dot_pair_q4_k(const blk_q4_k *xg, const blk_q4_k *xu, int nb,
                 const void *const *act, int nt, float *rg, float *ru) -> void
{
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 g_acc[max_nt], u_acc[max_nt];
    __m128 g_acc_m[max_nt], u_acc_m[max_nt];
    for (int t = 0; t < nt; ++t)
    {
        g_acc[t] = _mm256_setzero_ps();
        u_acc[t] = _mm256_setzero_ps();
        g_acc_m[t] = _mm_setzero_ps();
        u_acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i)
    {
        const float g_xd = h2f(xg[i].d), g_xdmin = h2f(xg[i].dmin);
        const float u_xd = h2f(xu[i].d), u_xdmin = h2f(xu[i].dmin);
        __m128i g_mins, u_mins;
        __m256i g_scales, u_scales;
        unpack_q4_k_hdr(xg[i].scales, g_mins, g_scales);
        unpack_q4_k_hdr(xu[i].scales, u_mins, u_scales);
        __m256i g_sumi[max_nt], u_sumi[max_nt];
        for (int t = 0; t < nt; ++t)
        {
            const auto *y = static_cast<const blk_q8_k *>(act[t]) + i;
            const float yd = y->d;
            const __m256i q8sums =
                _mm256_loadu_si256((const __m256i *)y->bsums);
            const __m128i q8s =
                _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                               _mm256_extracti128_si256(q8sums, 1));
            g_acc_m[t] = _mm_fmadd_ps(
                _mm_set1_ps(-yd * g_xdmin),
                _mm_cvtepi32_ps(_mm_madd_epi16(g_mins, q8s)), g_acc_m[t]);
            u_acc_m[t] = _mm_fmadd_ps(
                _mm_set1_ps(-yd * u_xdmin),
                _mm_cvtepi32_ps(_mm_madd_epi16(u_mins, q8s)), u_acc_m[t]);
            g_sumi[t] = _mm256_setzero_si256();
            u_sumi[t] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 4; ++j)
        {
            __m256i gscl, gsch, gq4l, gq4h;
            __m256i uscl, usch, uq4l, uq4h;
            unpack_q4_k_sub(xg[i].qs, j, g_scales, m4, gscl, gsch, gq4l, gq4h);
            unpack_q4_k_sub(xu[i].qs, j, u_scales, m4, uscl, usch, uq4l, uq4h);
            for (int t = 0; t < nt; ++t)
            {
                const i8 *q8 =
                    (static_cast<const blk_q8_k *>(act[t]) + i)->qs + 64 * j;
                const __m256i q8l = _mm256_loadu_si256((const __m256i *)q8);
                const __m256i q8h =
                    _mm256_loadu_si256((const __m256i *)(q8 + 32));
                const __m256i gpl = _mm256_madd_epi16(
                    gscl, _mm256_maddubs_epi16(gq4l, q8l));
                const __m256i gph = _mm256_madd_epi16(
                    gsch, _mm256_maddubs_epi16(gq4h, q8h));
                g_sumi[t] =
                    _mm256_add_epi32(g_sumi[t], _mm256_add_epi32(gpl, gph));
                const __m256i upl = _mm256_madd_epi16(
                    uscl, _mm256_maddubs_epi16(uq4l, q8l));
                const __m256i uph = _mm256_madd_epi16(
                    usch, _mm256_maddubs_epi16(uq4h, q8h));
                u_sumi[t] =
                    _mm256_add_epi32(u_sumi[t], _mm256_add_epi32(upl, uph));
            }
        }
        for (int t = 0; t < nt; ++t)
        {
            const float yd = (static_cast<const blk_q8_k *>(act[t]) + i)->d;
            g_acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * g_xd),
                                       _mm256_cvtepi32_ps(g_sumi[t]), g_acc[t]);
            u_acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd * u_xd),
                                       _mm256_cvtepi32_ps(u_sumi[t]), u_acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
    {
        rg[t] = hsum8(g_acc[t]) + hsum4(g_acc_m[t]);
        ru[t] = hsum8(u_acc[t]) + hsum4(u_acc_m[t]);
    }
}

fn dot_q5_k(const blk_q5_k *x, int nb, const void *const *act, int nt,
            float *res) -> void
{
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi8(1);
    __m256 acc[max_nt];
    __m128 acc_m[max_nt];
    for (int t = 0; t < nt; ++t)
    {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d), xdmin = h2f(x[i].dmin);
        __m128i mins;
        __m256i scales;
        unpack_q4_k_hdr(x[i].scales, mins, scales);
        const __m256i hbits = _mm256_loadu_si256((const __m256i *)x[i].qh);
        __m256i hmask = mone;
        __m256i sc0[4], sc1[4], q50[4], q51[4];
        const u8 *q5 = x[i].qs;
        int bit = 0;
        for (int j = 0; j < 4; ++j)
        {
            sc0[j] = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256((const __m256i *)k_shuf_k4 + 2 * j));
            sc1[j] = _mm256_shuffle_epi8(
                scales,
                _mm256_loadu_si256((const __m256i *)k_shuf_k4 + 2 * j + 1));
            const __m256i qb = _mm256_loadu_si256((const __m256i *)q5);
            q5 += 32;
            const __m256i q5l0 = _mm256_and_si256(qb, m4);
            const __m256i q5h0 = _mm256_slli_epi16(
                _mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            q50[j] = _mm256_add_epi8(q5l0, q5h0);
            hmask = _mm256_slli_epi16(hmask, 1);
            const __m256i q5l1 = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            const __m256i q5h1 = _mm256_slli_epi16(
                _mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            q51[j] = _mm256_add_epi8(q5l1, q5h1);
            hmask = _mm256_slli_epi16(hmask, 1);
        }
        for (int t = 0; t < nt; ++t)
        {
            const auto *y = static_cast<const blk_q8_k *>(act[t]) + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums =
                _mm256_loadu_si256((const __m256i *)y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin),
                                    _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)),
                                    acc_m[t]);
            const i8 *q8 = y->qs;
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j)
            {
                const __m256i q80 = _mm256_loadu_si256((const __m256i *)q8);
                q8 += 32;
                const __m256i q81 = _mm256_loadu_si256((const __m256i *)q8);
                q8 += 32;
                const __m256i p0 = _mm256_madd_epi16(
                    sc0[j], _mm256_maddubs_epi16(q50[j], q80));
                const __m256i p1 = _mm256_madd_epi16(
                    sc1[j], _mm256_maddubs_epi16(q51[j], q81));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]) + hsum4(acc_m[t]);
}

fn dot_q6_k(const blk_q6_k *x, int nb, const void *const *act, int nt,
            float *res) -> void
{
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i m64 = _mm256_set1_epi8(-64);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i *)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        __m256i q6[8], sc16[8];
        const u8 *q4 = x[i].ql;
        const u8 *qh = x[i].qh;
        for (int j = 0; j < 2; ++j)
        {
            const __m256i qb1 = _mm256_loadu_si256((const __m256i *)q4);
            q4 += 32;
            const __m256i qb2 = _mm256_loadu_si256((const __m256i *)q4);
            q4 += 32;
            const __m256i qbh = _mm256_loadu_si256((const __m256i *)qh);
            qh += 32;
            const int b = j * 4;
            q6[b + 0] = _mm256_or_si256(
                _mm256_and_si256(qb1, m15),
                _mm256_slli_epi16(_mm256_and_si256(qbh, m3), 4));
            q6[b + 1] = _mm256_or_si256(
                _mm256_and_si256(qb2, m15),
                _mm256_slli_epi16(_mm256_and_si256(qbh, m12), 2));
            q6[b + 2] = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m15),
                _mm256_and_si256(qbh, m48));
            q6[b + 3] = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(qb2, 4), m15),
                _mm256_srli_epi16(_mm256_and_si256(qbh, m64), 2));
            for (int k = 0; k < 4; ++k)
                sc16[b + k] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                    scales,
                    _mm_loadu_si128((const __m128i *)k_shuf_q6 + b + k)));
        }
        for (int t = 0; t < nt; ++t)
        {
            const auto *y = static_cast<const blk_q8_k *>(act[t]) + i;
            const float d = y->d * xd;
            const __m256i q8sums =
                _mm256_loadu_si256((const __m256i *)y->bsums);
            const __m256i q8sub =
                _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            const i8 *q8 = y->qs;
            __m256i sumi = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k)
            {
                const __m256i q8v = _mm256_loadu_si256((const __m256i *)q8);
                q8 += 32;
                const __m256i p = _mm256_madd_epi16(
                    sc16[k], _mm256_maddubs_epi16(q6[k], q8v));
                sumi = _mm256_add_epi32(sumi, p);
            }
            sumi = _mm256_sub_epi32(sumi, q8sub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                     _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

il fn acc_single_q8_1(float xd, __m256i a, __m256i sgn, __m256i sc, int idx8,
                      const void *const *act, int nt,
                      __m256 *acc) noexcept -> void
{
    for (int t = 0; t < nt; ++t)
    {
        const auto *yh = static_cast<const blk_q8_1 *>(act[t]) + idx8;
        const __m256i yv = _mm256_loadu_si256((const __m256i *)yh->qs);
        const __m256i p = _mm256_madd_epi16(
            _mm256_maddubs_epi16(a, _mm256_sign_epi8(yv, sgn)), sc);
        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * h2f(yh->d)),
                                 _mm256_cvtepi32_ps(p), acc[t]);
    }
}

il fn acc_pair_q8_1(float g_xd, __m256i ga, __m256i gsgn, __m256i gsc,
                    float u_xd, __m256i ua, __m256i usgn, __m256i usc,
                    int idx8, const void *const *act, int nt, __m256 *g_acc,
                    __m256 *u_acc) noexcept -> void
{
    for (int t = 0; t < nt; ++t)
    {
        const auto *yh = static_cast<const blk_q8_1 *>(act[t]) + idx8;
        const float yd = h2f(yh->d);
        const __m256i yv = _mm256_loadu_si256((const __m256i *)yh->qs);
        const __m256i gp = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ga, _mm256_sign_epi8(yv, gsgn)), gsc);
        const __m256i up = _mm256_madd_epi16(
            _mm256_maddubs_epi16(ua, _mm256_sign_epi8(yv, usgn)), usc);
        g_acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(g_xd * yd),
                                   _mm256_cvtepi32_ps(gp), g_acc[t]);
        u_acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(u_xd * yd),
                                   _mm256_cvtepi32_ps(up), u_acc[t]);
    }
}

il fn unpack_iq4_nl_q4(const u8 *qs, __m128i lut,
                       __m128i m4) noexcept -> __m256i
{
    const __m128i qb = _mm_loadu_si128((const __m128i *)qs);
    return set_m128i(
        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), m4)),
        _mm_shuffle_epi8(lut, _mm_and_si128(qb, m4)));
}

il fn unpack_iq4_xs_sub(const blk_iq4_xs &b, int h, __m128i lut, __m128i m4,
                        __m256i &q4, __m256i &ax,
                        __m256i &sc) noexcept -> void
{
    q4 = unpack_iq4_nl_q4(b.qs + 16 * h, lut, m4);
    ax = _mm256_sign_epi8(q4, q4);
    const int ls = ((b.scales_l[h >> 1] >> (4 * (h & 1))) & 0x0f) |
                   (((b.scales_h >> (2 * h)) & 3) << 4);
    sc = _mm256_set1_epi16((i16)(ls - 32));
}

fn dot_iq4_nl(const blk_iq4_nl *x, int nb, const void *const *act, int nt,
              float *res) -> void
{
    const __m128i lut = _mm_loadu_si128((const __m128i *)k_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib)
    {
        const __m256i q4 = unpack_iq4_nl_q4(x[ib].qs, lut, m4);
        acc_single_q8_1(h2f(x[ib].d), _mm256_sign_epi8(q4, q4), q4, ones, ib,
                        act, nt, acc);
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

fn dot_pair_iq4_nl(const blk_iq4_nl *xg, const blk_iq4_nl *xu, int nb,
                   const void *const *act, int nt, float *rg,
                   float *ru) -> void
{
    const __m128i lut = _mm_loadu_si128((const __m128i *)k_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 g_acc[max_nt], u_acc[max_nt];
    for (int t = 0; t < nt; ++t)
    {
        g_acc[t] = _mm256_setzero_ps();
        u_acc[t] = _mm256_setzero_ps();
    }
    for (int ib = 0; ib < nb; ++ib)
    {
        const __m256i gq4 = unpack_iq4_nl_q4(xg[ib].qs, lut, m4);
        const __m256i uq4 = unpack_iq4_nl_q4(xu[ib].qs, lut, m4);
        acc_pair_q8_1(h2f(xg[ib].d), _mm256_sign_epi8(gq4, gq4), gq4, ones,
                      h2f(xu[ib].d), _mm256_sign_epi8(uq4, uq4), uq4, ones, ib,
                      act, nt, g_acc, u_acc);
    }
    for (int t = 0; t < nt; ++t)
    {
        rg[t] = hsum8(g_acc[t]);
        ru[t] = hsum8(u_acc[t]);
    }
}

fn dot_iq4_xs(const blk_iq4_xs *x, int nb, const void *const *act, int nt,
              float *res) -> void
{
    const __m128i lut = _mm_loadu_si128((const __m128i *)k_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d);
        for (int h = 0; h < 8; ++h)
        {
            __m256i q4, ax, sc;
            unpack_iq4_xs_sub(x[i], h, lut, m4, q4, ax, sc);
            acc_single_q8_1(xd, ax, q4, sc, 8 * i + h, act, nt, acc);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

fn dot_pair_iq4_xs(const blk_iq4_xs *xg, const blk_iq4_xs *xu, int nb,
                   const void *const *act, int nt, float *rg,
                   float *ru) -> void
{
    const __m128i lut = _mm_loadu_si128((const __m128i *)k_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    __m256 g_acc[max_nt], u_acc[max_nt];
    for (int t = 0; t < nt; ++t)
    {
        g_acc[t] = _mm256_setzero_ps();
        u_acc[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i)
    {
        const float g_xd = h2f(xg[i].d), u_xd = h2f(xu[i].d);
        for (int h = 0; h < 8; ++h)
        {
            __m256i gq4, gax, gsc, uq4, uax, usc;
            unpack_iq4_xs_sub(xg[i], h, lut, m4, gq4, gax, gsc);
            unpack_iq4_xs_sub(xu[i], h, lut, m4, uq4, uax, usc);
            acc_pair_q8_1(g_xd, gax, gq4, gsc, u_xd, uax, uq4, usc, 8 * i + h,
                          act, nt, g_acc, u_acc);
        }
    }
    for (int t = 0; t < nt; ++t)
    {
        rg[t] = hsum8(g_acc[t]);
        ru[t] = hsum8(u_acc[t]);
    }
}

fn dot_q8_0(const blk_q8_0 *x, int nb, const void *const *act, int nt,
            float *res) -> void
{
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib)
    {
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < nt; ++t)
        {
            const auto *y = static_cast<const blk_q8_0 *>(act[t]) + ib;
            const __m256i qy = _mm256_loadu_si256((const __m256i *)y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy),
                                                ones);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * h2f(y->d)),
                                     _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

fn dot_q4_0(const blk_q4_0 *x, int nb, const void *const *act, int nt,
            float *res) -> void
{
    const __m256i off = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib)
    {
        const float xd = h2f(x[ib].d);
        const __m256i qx =
            _mm256_sub_epi8(bytes_from_nibbles32(x[ib].qs), off);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < nt; ++t)
        {
            const auto *y = static_cast<const blk_q8_0 *>(act[t]) + ib;
            const __m256i qy = _mm256_loadu_si256((const __m256i *)y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy),
                                                ones);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * h2f(y->d)),
                                     _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

fn dot_q5_1(const blk_q5_1 *x, int nb, const void *const *act, int nt,
            float *res) -> void
{
    const __m256i b16 = _mm256_set1_epi8(0x10);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[max_nt];
    float sm[max_nt] = {};
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib)
    {
        const float xd = h2f(x[ib].d), xm = h2f(x[ib].m);
        const __m256i qx = _mm256_or_si256(
            bytes_from_nibbles32(x[ib].qs),
            _mm256_and_si256(bytes_from_bits32(x[ib].qh), b16));
        for (int t = 0; t < nt; ++t)
        {
            const auto *y = static_cast<const blk_q8_1 *>(act[t]) + ib;
            sm[t] += xm * h2f(y->s);
            const __m256i qy = _mm256_loadu_si256((const __m256i *)y->qs);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(qx, qy),
                                                ones);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * h2f(y->d)),
                                     _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]) + sm[t];
}

il fn acc_iq_sub(const __m256i g, const u8 sb[4], const __m256i sc, int ib,
                 int h, const void *const *act, int nt,
                 __m256i *sumi) noexcept -> void
{
    const __m256i sgn =
        _mm256_or_si256(bytes_from_bits32(sb), _mm256_set1_epi8(1));
    for (int t = 0; t < nt; ++t)
    {
        const auto *y = static_cast<const blk_q8_k *>(act[t]) + ib;
        const __m256i yv =
            _mm256_loadu_si256((const __m256i *)(y->qs + 32 * h));
        const __m256i ys = _mm256_sign_epi8(yv, sgn);
        sumi[t] = _mm256_add_epi32(
            sumi[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g, ys), sc));
    }
}

il fn acc_iq1_sub(const __m256i g, const __m256i delta, const __m256i sc,
                  int ib, int h, const void *const *act, int nt,
                  __m256i *sumi) noexcept -> void
{
    const __m256i g8 = _mm256_and_si256(_mm256_slli_epi16(g, 3),
                                        _mm256_set1_epi8((i8)0xf8));
    const __m256i w = _mm256_add_epi8(g8, delta);
    const __m256i ax = _mm256_sign_epi8(w, w);
    for (int t = 0; t < nt; ++t)
    {
        const auto *y = static_cast<const blk_q8_k *>(act[t]) + ib;
        const __m256i yv =
            _mm256_loadu_si256((const __m256i *)(y->qs + 32 * h));
        const __m256i sy = _mm256_sign_epi8(yv, w);
        sumi[t] = _mm256_add_epi32(
            sumi[t], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), sc));
    }
}

il fn iq_fin_blk(float xd, int ib, const void *const *act, int nt,
                 const __m256i *sumi, __m256 *acc) noexcept -> void
{
    for (int t = 0; t < nt; ++t)
    {
        const auto *y = static_cast<const blk_q8_k *>(act[t]) + ib;
        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * y->d),
                                 _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
}

fn dot_iq2_xxs(const block_iq2_xxs *x, int nb, const void *const *act, int nt,
               float *res) -> void
{
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d) * 0.125f;
        __m256i sumi[max_nt];
        for (int t = 0; t < nt; ++t)
            sumi[t] = _mm256_setzero_si256();
        for (int h = 0; h < 8; ++h)
        {
            const u16 *q2 = x[i].qs + 4 * h;
            const auto *aux8 = reinterpret_cast<const u8 *>(q2);
            const u32 aux32 = (u32)q2[2] | ((u32)q2[3] << 16);
            const __m256i g = _mm256_set_epi64x(
                (long long)iq2xxs_grid[aux8[3]],
                (long long)iq2xxs_grid[aux8[2]],
                (long long)iq2xxs_grid[aux8[1]],
                (long long)iq2xxs_grid[aux8[0]]);
            const u8 sb[4] = {
                ksigns_iq2xs[(aux32 >> 0) & 127],
                ksigns_iq2xs[(aux32 >> 7) & 127],
                ksigns_iq2xs[(aux32 >> 14) & 127],
                ksigns_iq2xs[(aux32 >> 21) & 127]};
            const __m256i sc = _mm256_set1_epi16((i16)(2 * (aux32 >> 28) + 1));
            acc_iq_sub(g, sb, sc, i, h, act, nt, sumi);
        }
        iq_fin_blk(xd, i, act, nt, sumi, acc);
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

fn dot_iq2_xs(const block_iq2_xs *x, int nb, const void *const *act, int nt,
              float *res) -> void
{
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d) * 0.125f;
        __m256i sumi[max_nt];
        for (int t = 0; t < nt; ++t)
            sumi[t] = _mm256_setzero_si256();
        for (int h = 0; h < 8; ++h)
        {
            const u16 *q2 = x[i].qs + 4 * h;
            const __m256i g = _mm256_set_epi64x(
                (long long)iq2xs_grid[q2[3] & 511],
                (long long)iq2xs_grid[q2[2] & 511],
                (long long)iq2xs_grid[q2[1] & 511],
                (long long)iq2xs_grid[q2[0] & 511]);
            const u8 sb[4] = {
                ksigns_iq2xs[q2[0] >> 9], ksigns_iq2xs[q2[1] >> 9],
                ksigns_iq2xs[q2[2] >> 9], ksigns_iq2xs[q2[3] >> 9]};
            const int ls0 = 2 * (x[i].scales[h] & 0xf) + 1;
            const int ls1 = 2 * (x[i].scales[h] >> 4) + 1;
            const __m256i sc = set_m128i(_mm_set1_epi16((i16)ls1),
                                         _mm_set1_epi16((i16)ls0));
            acc_iq_sub(g, sb, sc, i, h, act, nt, sumi);
        }
        iq_fin_blk(xd, i, act, nt, sumi, acc);
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

fn dot_iq2_s(const block_iq2_s *x, int nb, const void *const *act, int nt,
             float *res) -> void
{
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d) * 0.125f;
        __m256i sumi[max_nt];
        for (int t = 0; t < nt; ++t)
            sumi[t] = _mm256_setzero_si256();
        for (int h = 0; h < 8; ++h)
        {
            const u8 *qs = x[i].qs + 4 * h;
            const u32 qh = x[i].qh[h];
            const __m256i g = _mm256_set_epi64x(
                (long long)iq2s_grid[qs[3] | ((qh << 2) & 0x300)],
                (long long)iq2s_grid[qs[2] | ((qh << 4) & 0x300)],
                (long long)iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
                (long long)iq2s_grid[qs[0] | ((qh << 8) & 0x300)]);
            const u8 *sb = x[i].qs + 32 + 4 * h;
            const int ls0 = 2 * (x[i].scales[h] & 0xf) + 1;
            const int ls1 = 2 * (x[i].scales[h] >> 4) + 1;
            const __m256i sc = set_m128i(_mm_set1_epi16((i16)ls1),
                                         _mm_set1_epi16((i16)ls0));
            acc_iq_sub(g, sb, sc, i, h, act, nt, sumi);
        }
        iq_fin_blk(xd, i, act, nt, sumi, acc);
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

il fn hsum4_i32_8(__m256i v0, __m256i v1, __m256i v2,
                  __m256i v3) noexcept -> __m128i
{
    const __m256i t01 = _mm256_hadd_epi32(v0, v1);
    const __m256i t23 = _mm256_hadd_epi32(v2, v3);
    const __m256i t = _mm256_hadd_epi32(t01, t23);
    return _mm_add_epi32(_mm256_castsi256_si128(t),
                         _mm256_extracti128_si256(t, 1));
}

il fn unpack_iq3_xxs_raw(const u8 *qs, const u8 *aux, int h, __m256i one8,
                         __m256i &g, __m256i &sgn) noexcept -> int
{
    const u8 *q3 = qs + 8 * h;
    g = _mm256_set_epi32(
        (int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]],
        (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
        (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]],
        (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
    u32 aux32 = 0;
    std::memcpy(&aux32, aux + 4 * h, 4);
    const u8 sb[4] = {
        ksigns_iq2xs[(aux32 >> 0) & 127],
        ksigns_iq2xs[(aux32 >> 7) & 127],
        ksigns_iq2xs[(aux32 >> 14) & 127],
        ksigns_iq2xs[(aux32 >> 21) & 127]};
    sgn = _mm256_or_si256(bytes_from_bits32(sb), one8);
    return (int)(aux32 >> 28);
}

il fn unpack_iq3_xxs_sub(const block_iq3_xxs &b, int h, __m256i one8,
                         __m256i &g, __m256i &sgn) noexcept -> int
{
    return unpack_iq3_xxs_raw(b.qs, b.qs + 64, h, one8, g, sgn);
}

il fn scale_iq3_xxs_4(__m128i sums, const int ls[4], i32 *dst) noexcept -> void
{
    alignas(16) i32 s[4];
    _mm_store_si128((__m128i *)s, sums);
    for (int k = 0; k < 4; ++k)
        dst[k] = (ls[k] * s[k] + s[k] / 2) / 2;
}

template <bool P2>
il fn iq3_xxs_blk_ptrs(const u8 *row, int i, const u8 *&qs, const u8 *&aux,
                       u16 &d) noexcept -> void
{
    if constexpr (P2)
    {
        const u8 *p2 = row + (std::size_t)(i >> 1) * 196;
        const int b1 = i & 1;
        qs = p2 + b1 * 64;
        aux = p2 + 128 + b1 * 32;
        std::memcpy(&d, p2 + 192 + 2 * b1, 2);
    }
    else
    {
        const auto *b = reinterpret_cast<const block_iq3_xxs *>(row) + i;
        qs = b->qs;
        aux = b->qs + 64;
        d = b->d;
    }
}

template <bool P2>
il fn dot_iq3_xxs_impl(const u8 *x, int nb, const void *const *act, int nt,
                       float *res) -> void
{
    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i ones = _mm256_set1_epi16(1);
    if (nt == 1)
    {
        const auto *y0 = static_cast<const blk_q8_1 *>(act[0]);
        __m256 acc0 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i)
        {
            const u8 *qs = nullptr, *aux = nullptr;
            u16 dh = 0;
            iq3_xxs_blk_ptrs<P2>(x, i, qs, aux, dh);
            const float xd = h2f(dh);
            alignas(32) i32 si[8];
            alignas(16) u16 yd[8];
            __m256i pv[4];
            int ls[4];
            for (int q = 0; q < 2; ++q)
            {
                for (int k = 0; k < 4; ++k)
                {
                    const int h = 4 * q + k;
                    __m256i g, sgn;
                    ls[k] = unpack_iq3_xxs_raw(qs, aux, h, one8, g, sgn);
                    const auto *yh = y0 + 8 * i + h;
                    yd[h] = yh->d;
                    const __m256i yv =
                        _mm256_loadu_si256((const __m256i *)yh->qs);
                    pv[k] = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv, sgn)),
                        ones);
                }
                scale_iq3_xxs_4(hsum4_i32_8(pv[0], pv[1], pv[2], pv[3]), ls,
                                si + 4 * q);
            }
            const __m256 dy =
                _mm256_cvtph_ps(_mm_load_si128((const __m128i *)yd));
            acc0 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(xd), dy),
                _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)si)),
                acc0);
        }
        res[0] = hsum8(acc0);
        return;
    }
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const u8 *qs = nullptr, *aux = nullptr;
        u16 dh = 0;
        iq3_xxs_blk_ptrs<P2>(x, i, qs, aux, dh);
        const float xd = h2f(dh);
        alignas(32) i32 si[max_nt][8];
        alignas(16) u16 yd[max_nt][8];
        for (int q = 0; q < 2; ++q)
        {
            __m256i g[4], sgn[4];
            int ls[4];
            for (int k = 0; k < 4; ++k)
                ls[k] = unpack_iq3_xxs_raw(qs, aux, 4 * q + k, one8, g[k],
                                           sgn[k]);
            for (int t = 0; t < nt; ++t)
            {
                const auto *yb =
                    static_cast<const blk_q8_1 *>(act[t]) + 8 * i + 4 * q;
                __m256i pv[4];
                for (int k = 0; k < 4; ++k)
                {
                    yd[t][4 * q + k] = yb[k].d;
                    const __m256i yv =
                        _mm256_loadu_si256((const __m256i *)yb[k].qs);
                    pv[k] = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(g[k], _mm256_sign_epi8(yv, sgn[k])),
                        ones);
                }
                scale_iq3_xxs_4(hsum4_i32_8(pv[0], pv[1], pv[2], pv[3]), ls,
                                si[t] + 4 * q);
            }
        }
        const __m256 vxd = _mm256_set1_ps(xd);
        for (int t = 0; t < nt; ++t)
        {
            const __m256 dy =
                _mm256_cvtph_ps(_mm_load_si128((const __m128i *)yd[t]));
            acc[t] = _mm256_fmadd_ps(
                _mm256_mul_ps(vxd, dy),
                _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)si[t])),
                acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

template <bool P2>
il fn dot_pair_iq3_xxs_impl(const u8 *xg, const u8 *xu, int nb,
                            const void *const *act, int nt, float *rg,
                            float *ru) -> void
{
    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i ones = _mm256_set1_epi16(1);
    if (nt == 1)
    {
        const auto *y0 = static_cast<const blk_q8_1 *>(act[0]);
        __m256 g_acc0 = _mm256_setzero_ps(), u_acc0 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i)
        {
            const u8 *gqs = nullptr, *gaux = nullptr;
            const u8 *uqs = nullptr, *uaux = nullptr;
            u16 gdh = 0, udh = 0;
            iq3_xxs_blk_ptrs<P2>(xg, i, gqs, gaux, gdh);
            iq3_xxs_blk_ptrs<P2>(xu, i, uqs, uaux, udh);
            const float g_xd = h2f(gdh), u_xd = h2f(udh);
            alignas(32) i32 g_si[8], u_si[8];
            alignas(16) u16 yd[8];
            for (int q = 0; q < 2; ++q)
            {
                __m256i gp[4], up[4];
                int gls[4], uls[4];
                for (int k = 0; k < 4; ++k)
                {
                    const int h = 4 * q + k;
                    __m256i gg, gsgn, ug, usgn;
                    gls[k] = unpack_iq3_xxs_raw(gqs, gaux, h, one8, gg, gsgn);
                    uls[k] = unpack_iq3_xxs_raw(uqs, uaux, h, one8, ug, usgn);
                    const auto *yh = y0 + 8 * i + h;
                    yd[h] = yh->d;
                    const __m256i yv =
                        _mm256_loadu_si256((const __m256i *)yh->qs);
                    gp[k] = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(gg, _mm256_sign_epi8(yv, gsgn)),
                        ones);
                    up[k] = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ug, _mm256_sign_epi8(yv, usgn)),
                        ones);
                }
                scale_iq3_xxs_4(hsum4_i32_8(gp[0], gp[1], gp[2], gp[3]), gls,
                                g_si + 4 * q);
                scale_iq3_xxs_4(hsum4_i32_8(up[0], up[1], up[2], up[3]), uls,
                                u_si + 4 * q);
            }
            const __m256 dy =
                _mm256_cvtph_ps(_mm_load_si128((const __m128i *)yd));
            g_acc0 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(g_xd), dy),
                _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)g_si)),
                g_acc0);
            u_acc0 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(u_xd), dy),
                _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)u_si)),
                u_acc0);
        }
        rg[0] = hsum8(g_acc0);
        ru[0] = hsum8(u_acc0);
        return;
    }
    __m256 g_acc[max_nt], u_acc[max_nt];
    for (int t = 0; t < nt; ++t)
    {
        g_acc[t] = _mm256_setzero_ps();
        u_acc[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i)
    {
        const u8 *gqs = nullptr, *gaux = nullptr;
        const u8 *uqs = nullptr, *uaux = nullptr;
        u16 gdh = 0, udh = 0;
        iq3_xxs_blk_ptrs<P2>(xg, i, gqs, gaux, gdh);
        iq3_xxs_blk_ptrs<P2>(xu, i, uqs, uaux, udh);
        const float g_xd = h2f(gdh), u_xd = h2f(udh);
        alignas(32) i32 g_si[max_nt][8], u_si[max_nt][8];
        alignas(16) u16 yd[max_nt][8];
        for (int q = 0; q < 2; ++q)
        {
            __m256i gg[4], gsgn[4], ug[4], usgn[4];
            int gls[4], uls[4];
            for (int k = 0; k < 4; ++k)
            {
                const int h = 4 * q + k;
                gls[k] =
                    unpack_iq3_xxs_raw(gqs, gaux, h, one8, gg[k], gsgn[k]);
                uls[k] =
                    unpack_iq3_xxs_raw(uqs, uaux, h, one8, ug[k], usgn[k]);
            }
            for (int t = 0; t < nt; ++t)
            {
                const auto *yb =
                    static_cast<const blk_q8_1 *>(act[t]) + 8 * i + 4 * q;
                __m256i gp[4], up[4];
                for (int k = 0; k < 4; ++k)
                {
                    yd[t][4 * q + k] = yb[k].d;
                    const __m256i yv =
                        _mm256_loadu_si256((const __m256i *)yb[k].qs);
                    gp[k] = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(gg[k],
                                             _mm256_sign_epi8(yv, gsgn[k])),
                        ones);
                    up[k] = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ug[k],
                                             _mm256_sign_epi8(yv, usgn[k])),
                        ones);
                }
                scale_iq3_xxs_4(hsum4_i32_8(gp[0], gp[1], gp[2], gp[3]), gls,
                                g_si[t] + 4 * q);
                scale_iq3_xxs_4(hsum4_i32_8(up[0], up[1], up[2], up[3]), uls,
                                u_si[t] + 4 * q);
            }
        }
        const __m256 vg_xd = _mm256_set1_ps(g_xd);
        const __m256 vu_xd = _mm256_set1_ps(u_xd);
        for (int t = 0; t < nt; ++t)
        {
            const __m256 dy =
                _mm256_cvtph_ps(_mm_load_si128((const __m128i *)yd[t]));
            g_acc[t] = _mm256_fmadd_ps(
                _mm256_mul_ps(vg_xd, dy),
                _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)g_si[t])),
                g_acc[t]);
            u_acc[t] = _mm256_fmadd_ps(
                _mm256_mul_ps(vu_xd, dy),
                _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)u_si[t])),
                u_acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
    {
        rg[t] = hsum8(g_acc[t]);
        ru[t] = hsum8(u_acc[t]);
    }
}

fn dot_iq3_xxs(const block_iq3_xxs *x, int nb, const void *const *act, int nt,
               float *res) -> void
{
    dot_iq3_xxs_impl<false>(reinterpret_cast<const u8 *>(x), nb, act, nt, res);
}

fn dot_pair_iq3_xxs(const block_iq3_xxs *xg, const block_iq3_xxs *xu, int nb,
                    const void *const *act, int nt, float *rg,
                    float *ru) -> void
{
    dot_pair_iq3_xxs_impl<false>(reinterpret_cast<const u8 *>(xg),
                                 reinterpret_cast<const u8 *>(xu), nb, act, nt,
                                 rg, ru);
}

il fn unpack_iq3_s_raw(const u8 *qs, const u8 *qh_p, const u8 *signs,
                       const u8 *scales, int h, __m256i one8, __m256i &g,
                       __m256i &sgn, __m256i &sc) noexcept -> void
{
    const u8 *q3 = qs + 8 * h;
    const u32 qh = (u32)qh_p[h];
    g = _mm256_set_epi32(
        (int)iq3s_grid[q3[7] | (((qh >> 7) & 1u) << 8)],
        (int)iq3s_grid[q3[6] | (((qh >> 6) & 1u) << 8)],
        (int)iq3s_grid[q3[5] | (((qh >> 5) & 1u) << 8)],
        (int)iq3s_grid[q3[4] | (((qh >> 4) & 1u) << 8)],
        (int)iq3s_grid[q3[3] | (((qh >> 3) & 1u) << 8)],
        (int)iq3s_grid[q3[2] | (((qh >> 2) & 1u) << 8)],
        (int)iq3s_grid[q3[1] | (((qh >> 1) & 1u) << 8)],
        (int)iq3s_grid[q3[0] | (((qh >> 0) & 1u) << 8)]);
    sgn = _mm256_or_si256(bytes_from_bits32(signs + 4 * h), one8);
    const int ls = 1 + 2 * ((scales[h >> 1] >> (4 * (h & 1))) & 0x0f);
    sc = _mm256_set1_epi16((i16)ls);
}

template <bool P2>
il fn iq3_s_blk_ptrs(const u8 *row, int i, const u8 *&qs, const u8 *&qh,
                     const u8 *&signs, const u8 *&scales,
                     u16 &d) noexcept -> void
{
    if constexpr (P2)
    {
        const u8 *p2 = row + (std::size_t)(i >> 1) * 220;
        const int b1 = i & 1;
        qs = p2 + b1 * 64;
        signs = p2 + 128 + b1 * 32;
        qh = p2 + 192 + b1 * 8;
        scales = p2 + 208 + b1 * 4;
        std::memcpy(&d, p2 + 216 + 2 * b1, 2);
    }
    else
    {
        const auto *b = reinterpret_cast<const block_iq3_s *>(row) + i;
        qs = b->qs;
        qh = b->qh;
        signs = b->signs;
        scales = b->scales;
        d = b->d;
    }
}

template <bool P2>
il fn dot_iq3_s_impl(const u8 *x, int nb, const void *const *act, int nt,
                     float *res) -> void
{
    const __m256i one8 = _mm256_set1_epi8(1);
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const u8 *qs = nullptr, *qh = nullptr, *signs = nullptr,
                 *scales = nullptr;
        u16 dh = 0;
        iq3_s_blk_ptrs<P2>(x, i, qs, qh, signs, scales, dh);
        const float xd = h2f(dh);
        for (int h = 0; h < 8; ++h)
        {
            __m256i g, sgn, sc;
            unpack_iq3_s_raw(qs, qh, signs, scales, h, one8, g, sgn, sc);
            acc_single_q8_1(xd, g, sgn, sc, 8 * i + h, act, nt, acc);
        }
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

template <bool P2>
il fn dot_pair_iq3_s_impl(const u8 *xg, const u8 *xu, int nb,
                          const void *const *act, int nt, float *rg,
                          float *ru) -> void
{
    const __m256i one8 = _mm256_set1_epi8(1);
    __m256 g_acc[max_nt], u_acc[max_nt];
    for (int t = 0; t < nt; ++t)
    {
        g_acc[t] = _mm256_setzero_ps();
        u_acc[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i)
    {
        const u8 *gqs = nullptr, *gqh = nullptr, *gsg = nullptr,
                 *gsc_p = nullptr;
        const u8 *uqs = nullptr, *uqh = nullptr, *usg = nullptr,
                 *usc_p = nullptr;
        u16 gdh = 0, udh = 0;
        iq3_s_blk_ptrs<P2>(xg, i, gqs, gqh, gsg, gsc_p, gdh);
        iq3_s_blk_ptrs<P2>(xu, i, uqs, uqh, usg, usc_p, udh);
        const float g_xd = h2f(gdh), u_xd = h2f(udh);
        for (int h = 0; h < 8; ++h)
        {
            __m256i gg, gsgn, gsc, ug, usgn, usc;
            unpack_iq3_s_raw(gqs, gqh, gsg, gsc_p, h, one8, gg, gsgn, gsc);
            unpack_iq3_s_raw(uqs, uqh, usg, usc_p, h, one8, ug, usgn, usc);
            acc_pair_q8_1(g_xd, gg, gsgn, gsc, u_xd, ug, usgn, usc, 8 * i + h,
                          act, nt, g_acc, u_acc);
        }
    }
    for (int t = 0; t < nt; ++t)
    {
        rg[t] = hsum8(g_acc[t]);
        ru[t] = hsum8(u_acc[t]);
    }
}

fn dot_iq3_s(const block_iq3_s *x, int nb, const void *const *act, int nt,
             float *res) -> void
{
    dot_iq3_s_impl<false>(reinterpret_cast<const u8 *>(x), nb, act, nt, res);
}

fn dot_pair_iq3_s(const block_iq3_s *xg, const block_iq3_s *xu, int nb,
                  const void *const *act, int nt, float *rg, float *ru) -> void
{
    dot_pair_iq3_s_impl<false>(reinterpret_cast<const u8 *>(xg),
                               reinterpret_cast<const u8 *>(xu), nb, act, nt,
                               rg, ru);
}

fn dot_iq1_s(const block_iq1_s *x, int nb, const void *const *act, int nt,
             float *res) -> void
{
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        const float xd = h2f(x[i].d) * 0.125f;
        __m256i sumi[max_nt];
        for (int t = 0; t < nt; ++t)
            sumi[t] = _mm256_setzero_si256();
        for (int h = 0; h < 8; ++h)
        {
            const u16 qh = x[i].qh[h];
            const u8 *qs = x[i].qs + 4 * h;
            const __m256i g = _mm256_set_epi64x(
                (long long)iq1s_grid[qs[3] | (((qh >> 9) & 7) << 8)],
                (long long)iq1s_grid[qs[2] | (((qh >> 6) & 7) << 8)],
                (long long)iq1s_grid[qs[1] | (((qh >> 3) & 7) << 8)],
                (long long)iq1s_grid[qs[0] | (((qh >> 0) & 7) << 8)]);
            const __m256i delta = _mm256_set1_epi8((qh & 0x8000) ? -1 : 1);
            const __m256i sc =
                _mm256_set1_epi16((i16)(2 * ((qh >> 12) & 7) + 1));
            acc_iq1_sub(g, delta, sc, i, h, act, nt, sumi);
        }
        iq_fin_blk(xd, i, act, nt, sumi, acc);
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

fn dot_iq1_m(const block_iq1_m *x, int nb, const void *const *act, int nt,
             float *res) -> void
{
    __m256 acc[max_nt];
    for (int t = 0; t < nt; ++t)
        acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
    {
        u16 scw[4];
        std::memcpy(scw, x[i].scales, 8);
        const u16 d16 = (u16)((scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) |
                              ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000));
        const float xd = h2f(d16) * 0.125f;
        __m256i sumi[max_nt];
        for (int t = 0; t < nt; ++t)
            sumi[t] = _mm256_setzero_si256();
        for (int h = 0; h < 8; ++h)
        {
            const u8 *qs = x[i].qs + 4 * h;
            const u8 qh0 = x[i].qh[2 * h + 0];
            const u8 qh1 = x[i].qh[2 * h + 1];
            const __m256i g = _mm256_set_epi64x(
                (long long)iq1s_grid[qs[3] | (((qh1 >> 4) & 7) << 8)],
                (long long)iq1s_grid[qs[2] | ((qh1 & 7) << 8)],
                (long long)iq1s_grid[qs[1] | (((qh0 >> 4) & 7) << 8)],
                (long long)iq1s_grid[qs[0] | ((qh0 & 7) << 8)]);
            const long long d0 =
                (qh0 & 0x08) ? -1ll : 0x0101010101010101ll;
            const long long d1 =
                (qh0 & 0x80) ? -1ll : 0x0101010101010101ll;
            const long long d2 =
                (qh1 & 0x08) ? -1ll : 0x0101010101010101ll;
            const long long d3 =
                (qh1 & 0x80) ? -1ll : 0x0101010101010101ll;
            const __m256i delta = _mm256_set_epi64x(d3, d2, d1, d0);
            const int tmp = scw[h >> 1] >> (6 * (h & 1));
            const int sc0 = 2 * ((tmp >> 0) & 7) + 1;
            const int sc1 = 2 * ((tmp >> 3) & 7) + 1;
            const __m256i sc = set_m128i(_mm_set1_epi16((i16)sc1),
                                         _mm_set1_epi16((i16)sc0));
            acc_iq1_sub(g, delta, sc, i, h, act, nt, sumi);
        }
        iq_fin_blk(xd, i, act, nt, sumi, acc);
    }
    for (int t = 0; t < nt; ++t)
        res[t] = hsum8(acc[t]);
}

il fn dot_dispatch(int ty, const u8 *row, int n, const void *const *act, int nt,
                   float *res) -> void
{
    switch (ty)
    {
    case 12:
        dot_q4_k(reinterpret_cast<const blk_q4_k *>(row), n / 256, act, nt,
                 res);
        break;
    case 13:
        dot_q5_k(reinterpret_cast<const blk_q5_k *>(row), n / 256, act, nt,
                 res);
        break;
    case 14:
        dot_q6_k(reinterpret_cast<const blk_q6_k *>(row), n / 256, act, nt,
                 res);
        break;
    case 20:
        dot_iq4_nl(reinterpret_cast<const blk_iq4_nl *>(row), n / 32, act, nt,
                   res);
        break;
    case 23:
        dot_iq4_xs(reinterpret_cast<const blk_iq4_xs *>(row), n / 256, act, nt,
                   res);
        break;
    case 8:
        dot_q8_0(reinterpret_cast<const blk_q8_0 *>(row), n / 32, act, nt, res);
        break;
    case 2:
        dot_q4_0(reinterpret_cast<const blk_q4_0 *>(row), n / 32, act, nt, res);
        break;
    case 7:
        dot_q5_1(reinterpret_cast<const blk_q5_1 *>(row), n / 32, act, nt, res);
        break;
    case 16:
        dot_iq2_xxs(reinterpret_cast<const block_iq2_xxs *>(row), n / 256, act,
                    nt, res);
        break;
    case 17:
        dot_iq2_xs(reinterpret_cast<const block_iq2_xs *>(row), n / 256, act,
                   nt, res);
        break;
    case 18:
        dot_iq3_xxs(reinterpret_cast<const block_iq3_xxs *>(row), n / 256, act,
                    nt, res);
        break;
    case 158:
        dot_iq3_xxs_impl<true>(row, n / 256, act, nt, res);
        break;
    case 19:
        dot_iq1_s(reinterpret_cast<const block_iq1_s *>(row), n / 256, act, nt,
                  res);
        break;
    case 21:
        dot_iq3_s(reinterpret_cast<const block_iq3_s *>(row), n / 256, act, nt,
                  res);
        break;
    case 161:
        dot_iq3_s_impl<true>(row, n / 256, act, nt, res);
        break;
    case 22:
        dot_iq2_s(reinterpret_cast<const block_iq2_s *>(row), n / 256, act, nt,
                  res);
        break;
    case 29:
        dot_iq1_m(reinterpret_cast<const block_iq1_m *>(row), n / 256, act, nt,
                  res);
        break;
    default:
        for (int t = 0; t < nt; ++t)
            res[t] = 0.0f;
        break;
    }
}

il fn dot_pair_dispatch(int ty, const u8 *gp, const u8 *up, int n,
                        const void *const *act, int nt, float *rg,
                        float *ru) -> void
{
    switch (ty)
    {
    case 12:
        dot_pair_q4_k(reinterpret_cast<const blk_q4_k *>(gp),
                      reinterpret_cast<const blk_q4_k *>(up), n / 256, act, nt,
                      rg, ru);
        break;
    case 18:
        dot_pair_iq3_xxs(reinterpret_cast<const block_iq3_xxs *>(gp),
                         reinterpret_cast<const block_iq3_xxs *>(up), n / 256,
                         act, nt, rg, ru);
        break;
    case 158:
        dot_pair_iq3_xxs_impl<true>(gp, up, n / 256, act, nt, rg, ru);
        break;
    case 20:
        dot_pair_iq4_nl(reinterpret_cast<const blk_iq4_nl *>(gp),
                        reinterpret_cast<const blk_iq4_nl *>(up), n / 32, act,
                        nt, rg, ru);
        break;
    case 21:
        dot_pair_iq3_s(reinterpret_cast<const block_iq3_s *>(gp),
                       reinterpret_cast<const block_iq3_s *>(up), n / 256, act,
                       nt, rg, ru);
        break;
    case 161:
        dot_pair_iq3_s_impl<true>(gp, up, n / 256, act, nt, rg, ru);
        break;
    case 23:
        dot_pair_iq4_xs(reinterpret_cast<const blk_iq4_xs *>(gp),
                        reinterpret_cast<const blk_iq4_xs *>(up), n / 256, act,
                        nt, rg, ru);
        break;
    default:
        dot_dispatch(ty, gp, n, act, nt, rg);
        dot_dispatch(ty, up, n, act, nt, ru);
        break;
    }
}

}

fn q4_cpu_type_ok(int ty) noexcept -> bool
{
    return ty == 12 || ty == 13 || ty == 14 || ty == 16 || ty == 17 ||
           ty == 18 || ty == 158 || ty == 19 || ty == 20 || ty == 21 ||
           ty == 161 || ty == 22 || ty == 23 || ty == 29 || ty == 8 ||
           ty == 2 || ty == 7;
}

fn q4_cpu_act_kind(int ty) noexcept -> int
{
    if (ty == 7 || ty == 18 || ty == 158 || ty == 20 || ty == 21 ||
        ty == 161 || ty == 23)
        return 3;
    if (ty == 12 || ty == 13 || ty == 14 || ty == 16 || ty == 17 ||
        ty == 19 || ty == 22 || ty == 29)
        return 1;
    return 2;
}

fn q4_cpu_act_bytes(int kind, int n) noexcept -> std::size_t
{
    if (kind == 1)
        return (std::size_t)(n / 256) * sizeof(blk_q8_k);
    if (kind == 3)
        return (std::size_t)(n / 32) * sizeof(blk_q8_1);
    return (std::size_t)(n / 32) * sizeof(blk_q8_0);
}

fn q4_cpu_quant_act(int kind, const float *x, void *dst, int n) -> void
{
    if (kind == 1)
        quant_q8_k(x, dst, n);
    else if (kind == 3)
        quant_q8_1(x, dst, n);
    else
        quant_q8_0(x, dst, n);
}

fn q4_cpu_gu_rows(int gu_type, const u8 *w_gate, const u8 *w_up,
                  std::size_t gu_row, int n_embd, const void *const *acts,
                  int nt, float *const *ff_out, int r0, int r1) -> void
{
    for (int t0 = 0; t0 < nt; t0 += max_nt)
    {
        const int m = nt - t0 < max_nt ? nt - t0 : max_nt;
        float g[max_nt], u[max_nt];
        for (int r = r0; r < r1; ++r)
        {
            const u8 *gp = w_gate + (std::size_t)r * gu_row;
            const u8 *up = w_up + (std::size_t)r * gu_row;
            if (r + 2 < r1)
            {
                _mm_prefetch((const char *)(gp + 2 * gu_row), _MM_HINT_T0);
                _mm_prefetch((const char *)(up + 2 * gu_row), _MM_HINT_T0);
            }
            dot_pair_dispatch(gu_type, gp, up, n_embd, acts + t0, m, g, u);
            for (int t = 0; t < m; ++t)
                ff_out[t0 + t][r] = (g[t] / (1.0f + std::exp(-g[t]))) * u[t];
        }
    }
}

fn q4_cpu_down_rows(int d_type, const u8 *w_down, std::size_t d_row, int n_ff,
                    const void *const *acts, int nt, float *const *out, int r0,
                    int r1) -> void
{
    for (int t0 = 0; t0 < nt; t0 += max_nt)
    {
        const int m = nt - t0 < max_nt ? nt - t0 : max_nt;
        float s[max_nt];
        for (int r = r0; r < r1; ++r)
        {
            const u8 *dp = w_down + (std::size_t)r * d_row;
            if (r + 4 < r1)
                _mm_prefetch((const char *)(dp + 4 * d_row), _MM_HINT_T0);
            dot_dispatch(d_type, dp, n_ff, acts + t0, m, s);
            for (int t = 0; t < m; ++t)
                out[t0 + t][r] = s[t];
        }
    }
}

}
