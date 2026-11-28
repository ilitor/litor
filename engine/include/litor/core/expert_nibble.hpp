#pragma once

#include "litor/kernels/cpu/expert_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(LITOR_EXPERIMENTAL_SM60) && !defined(__HIPCC__) && !defined(LITOR_USE_HIP) && !defined(LITOR_HIP_GFX906) && \
    !defined(LITOR_GPU_METAL)
#define LITOR_EXPERT_NIBBLE_BUILT 1
#else
#define LITOR_EXPERT_NIBBLE_BUILT 0
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LITOR_NIB_HD __host__ __device__
#else
#define LITOR_NIB_HD
#endif

namespace litor::core::nibble
{

    inline constexpr int64_t kNEmbd = 2560;
    inline constexpr int64_t kNFf = 640;
    inline constexpr int64_t kRows = 2 * kNFf;
    inline constexpr int64_t kItems = kNEmbd / 32;
    inline constexpr int64_t kSuper = kNEmbd / 256;
    inline constexpr uint64_t kItemBytes = 16;

    inline constexpr uint64_t kCodesOff = 0;
    inline constexpr uint64_t kUpCodesOff = (uint64_t)kNFf * kItems * kItemBytes;
    inline constexpr uint64_t kScOff = (uint64_t)kRows * kItems * kItemBytes;
    inline constexpr uint64_t kDOff = kScOff + (uint64_t)kRows * kItems;
    inline constexpr uint64_t kGuBytes = kDOff + (uint64_t)kRows * kSuper * 2;
    inline constexpr uint64_t kDownOff = kGuBytes;
    inline constexpr uint64_t kSlotAlign = 256;

    static_assert(kGuBytes == 1766400, "the slot layout above");
    static_assert(kGuBytes % kSlotAlign == 0, "the down part starts 256-aligned");
    static_assert(kScOff % 16 == 0 && kDOff % 16 == 0, "each region starts 16-aligned");

    LITOR_NIB_HD constexpr uint64_t code_off(int64_t row, int64_t k)
    {
        return kCodesOff + ((uint64_t)row * kItems + (uint64_t)k) * kItemBytes;
    }

    LITOR_NIB_HD constexpr uint64_t scale_off(int64_t row, int64_t k) { return kScOff + (uint64_t)row * kItems + (uint64_t)k; }

    LITOR_NIB_HD constexpr uint64_t d_off(int64_t row, int64_t s) { return kDOff + ((uint64_t)row * kSuper + (uint64_t)s) * 2; }

    LITOR_NIB_HD constexpr uint64_t slot_bytes_for(uint64_t down_bytes)
    {
        return (kGuBytes + down_bytes + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
    }

    inline constexpr int kIQ3_XXS = 18;
    inline constexpr int kIQ3_S = 21;
    inline constexpr int kIQ2_S = 22;

    LITOR_NIB_HD constexpr bool fmt_built(int gu_type) { return gu_type == kIQ2_S || gu_type == kIQ3_XXS || gu_type == kIQ3_S; }

    LITOR_NIB_HD constexpr uint64_t raw_gu_row(int gu_type)
    {
        return gu_type == kIQ2_S ? 820 : gu_type == kIQ3_XXS ? 980
                                     : gu_type == kIQ3_S     ? 1100
                                                             : 0;
    }
    inline const char *fmt_name(int gu_type)
    {
        switch (gu_type)
        {
        case kIQ3_XXS:
            return "IQ3_XXS";
        case kIQ3_S:
            return "IQ3_S";
        case kIQ2_S:
            return "IQ2_S";
        default:
            return "?";
        }
    }

    inline bool encode_item(int gu_type, const int8_t g[32], uint32_t q[4])
    {
        bool ok = true;
        auto code = [&](int8_t v) -> uint32_t
        {
            const int a = v < 0 ? -(int)v : (int)v;
            if (gu_type == kIQ3_S)
            {
                if ((v & 1) == 0 || v < -15 || v > 15)
                {
                    ok = false;
                    return 0;
                }
                return (uint32_t)(((int)v + 15) / 2);
            }
            if (gu_type == kIQ3_XXS)
            {
                static constexpr int mag[8] = {4, 12, 20, 28, 36, 44, 52, 62};
                for (uint32_t i = 0; i < 8; ++i)
                    if (a == mag[i])
                        return i | (v < 0 ? 8u : 0u);
                ok = false;
                return 0;
            }
            const uint32_t m = a == 8 ? 0u : a == 25 ? 1u
                                         : a == 43   ? 2u
                                                     : 3u;
            if (m == 3u)
            {
                ok = false;
                return 0;
            }
            return m | (v < 0 ? 4u : 0u);
        };
        for (int m = 0; m < 4; ++m)
        {
            uint32_t w = 0;
            for (int b = 0; b < 4; ++b)
            {
                const uint32_t c0 = code(g[8 * m + b]), c1 = code(g[8 * m + 4 + b]);
                if (gu_type == kIQ3_S)
                    w |= (c0 | c1 << 4) << (8 * b);
                else
                    w |= c0 << (4 * b) | c1 << (16 + 4 * b);
            }
            q[m] = w;
        }
        return ok;
    }

    inline void decode_item(int gu_type, const uint32_t q[4], int8_t g[32])
    {
        static constexpr int8_t iq2[8] = {8, 25, 43, 0, -8, -25, -43, 0};
        static constexpr int8_t iq3[8] = {4, 12, 20, 28, 36, 44, 52, 62};
        for (int m = 0; m < 4; ++m)
            for (int b = 0; b < 4; ++b)
            {
                uint32_t c0, c1;
                if (gu_type == kIQ3_S)
                {
                    c0 = q[m] >> (8 * b) & 15u;
                    c1 = q[m] >> (8 * b + 4) & 15u;
                }
                else
                {
                    c0 = q[m] >> (4 * b) & 15u;
                    c1 = q[m] >> (16 + 4 * b) & 15u;
                }
                auto val = [&](uint32_t c) -> int8_t
                {
                    if (gu_type == kIQ3_S)
                        return (int8_t)(2 * (int)c - 15);
                    if (gu_type == kIQ3_XXS)
                        return (int8_t)((c & 8u) ? -iq3[c & 7u] : iq3[c & 7u]);
                    return iq2[c & 7u];
                };
                g[8 * m + b] = val(c0);
                g[8 * m + 4 + b] = val(c1);
            }
    }

    inline constexpr uint64_t kHashMul = 0x9E3779B97F4A7C15ull;

    inline uint64_t hash_host(const void *p, uint64_t bytes)
    {
        const uint8_t *s = (const uint8_t *)p;
        uint64_t h = 0;
        const uint64_t n = (bytes + 3) / 4;
        for (uint64_t i = 0; i < n; ++i)
        {
            uint32_t w = 0;
            const uint64_t at = 4 * i, take = bytes - at < 4 ? bytes - at : 4;
            std::memcpy(&w, s + at, (size_t)take);
            h += (uint64_t)(w ^ (uint32_t)i) * kHashMul;
        }
        return h;
    }

    struct Config
    {
        bool on = false;
        bool recheck = false;
        std::vector<int> fmts{kIQ2_S, kIQ3_XXS, kIQ3_S};
        std::vector<int64_t> skip;
        std::string error;
    };

    namespace detail
    {

        inline bool parse_list(const char *s, std::vector<int64_t> &out)
        {
            out.clear();
            while (s != nullptr && *s != '\0')
            {
                char *end = nullptr;
                const long long v = std::strtoll(s, &end, 10);
                if (end == s)
                    return false;
                out.push_back((int64_t)v);
                s = end;
                if (*s == ',')
                    ++s;
                else if (*s != '\0')
                    return false;
            }
            return true;
        }
    }

    inline const Config &config()
    {
        static const Config c = []
        {
            Config r;
            const char *e = std::getenv("LITOR_EXPERT_NIBBLE");
            if (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0)
            {
                if (std::strcmp(e, "1") == 0)
                    r.on = true;
                else
                    r.error = std::string("LITOR_EXPERT_NIBBLE=") + e + ": expected 0 or 1";
            }
            const char *rc = std::getenv("LITOR_EXPERT_NIBBLE_RECHECK");
            r.recheck = rc != nullptr && std::strcmp(rc, "1") == 0;
            std::vector<int64_t> v;
            if (const char *f = std::getenv("LITOR_EXPERT_NIBBLE_FMTS"); f != nullptr && f[0] != '\0')
            {
                if (!detail::parse_list(f, v))
                {
                    if (r.error.empty())
                        r.error = std::string("LITOR_EXPERT_NIBBLE_FMTS=") + f + ": expected ggml types, e.g. 22,18,21";
                }
                else
                {
                    r.fmts.clear();
                    for (const int64_t t : v)
                    {
                        if (!fmt_built((int)t) && r.error.empty())
                            r.error = "LITOR_EXPERT_NIBBLE_FMTS: type " + std::to_string(t) +
                                      " is not converted (22 IQ2_S, 18 IQ3_XXS, 21 IQ3_S)";
                        r.fmts.push_back((int)t);
                    }
                }
            }
            if (const char *k = std::getenv("LITOR_EXPERT_NIBBLE_SKIP"); k != nullptr && k[0] != '\0')
            {
                if (!detail::parse_list(k, r.skip) && r.error.empty())
                    r.error = std::string("LITOR_EXPERT_NIBBLE_SKIP=") + k + ": expected layer numbers, e.g. 40,44";
            }
            return r;
        }();
        return c;
    }

    inline std::string env_conflicts()
    {
        auto set = [](const char *n) -> const char *
        {
            const char *v = std::getenv(n);
            return v != nullptr && v[0] != '\0' ? v : nullptr;
        };
        const char *v = set("LITOR_MMQ_DIRECT");
        if (v != nullptr && std::atoi(v) != 0)
            return "LITOR_MMQ_DIRECT (the prompt MMQ would read a converted slot in place as GGUF blocks)";
        v = set("LITOR_PREFILL_MMQ");
        if (v != nullptr && std::atoi(v) == 0)
            return "LITOR_PREFILL_MMQ=0 (the FP16 prompt path reads GGUF blocks)";
        v = set("LITOR_PF_FUSED");
        if (v != nullptr && v[0] == '1')
            return "LITOR_PF_FUSED=1 (the fused prompt kernels read GGUF blocks)";
        v = set("LITOR_FS_SLOTS");
        if (v != nullptr && std::atoi(v) > 0)
            return "LITOR_FS_SLOTS (Foresight swaps GGUF blobs into slots)";
        v = set("LITOR_EXPERT_V2");
        if (v != nullptr && v[0] == '1')
            return "LITOR_EXPERT_V2=1 (the S26 kernels, not the CUDA layout, on IQ3_S)";
        v = set("LITOR_KV_GROW");
        if (v != nullptr && v[0] != '0')
            return "LITOR_KV_GROW (the elastic K/V moves slots at their GGUF size)";
        v = set("LITOR_EXP_MODE");
        if (v != nullptr && std::atoi(v) != 0 && std::atoi(v) != 8)
            return "LITOR_EXP_MODE other than 0 or 8 (another layout's gate/up kernels)";
        return {};
    }

    struct LayerVram
    {
        bool on = false;
        int gu_type = -1, d_type = -1;
        uint64_t down_off = 0;
        uint64_t down_bytes = 0;
        uint64_t hashed = 0;
        uint64_t slot_bytes = 0;

        uint64_t raw_bytes = 0, raw_gu_row = 0, raw_up_off = 0, raw_down_off = 0;
    };

    inline LayerVram plan_layer(int64_t l, const litor::kernels::cpu::NativeFmt &f, const Config &c)
    {
        LayerVram v;
        v.gu_type = f.gu_type;
        v.d_type = f.d_type;
        v.raw_bytes = f.bytes;
        v.raw_gu_row = f.gu_row;
        v.raw_up_off = f.up_off;
        v.raw_down_off = f.down_off;
        v.down_bytes = f.bytes - f.down_off;
        v.down_off = f.down_off;
        v.slot_bytes = f.bytes;
        bool listed = false, skipped = false;
        for (const int t : c.fmts)
            listed = listed || t == f.gu_type;
        for (const int64_t s : c.skip)
            skipped = skipped || s == l;

        const bool shape = f.n_embd == kNEmbd && f.n_ff == kNFf && f.gu_row == raw_gu_row(f.gu_type) &&
                           f.up_off == (uint64_t)kNFf * f.gu_row && f.down_off == 2 * f.up_off && f.bytes > f.down_off &&
                           f.tail_off == 0 && (f.bytes - f.down_off) % 16 == 0;
        if (c.on && c.error.empty() && listed && !skipped && fmt_built(f.gu_type) && shape)
        {
            v.on = true;
            v.down_off = kDownOff;
            v.hashed = kGuBytes + v.down_bytes;
            v.slot_bytes = slot_bytes_for(v.down_bytes);
        }
        return v;
    }

    inline std::vector<LayerVram> plan_layers(const litor::kernels::cpu::ExpertLayout &lay, std::string &err)
    {
        const Config &c = config();
        std::vector<LayerVram> out((size_t)(lay.n_layers > 0 ? lay.n_layers : 0));
        for (int64_t l = 0; l < (int64_t)out.size(); ++l)
        {
            if (lay.native && (size_t)l < lay.fmt.size())
                out[(size_t)l] = plan_layer(l, lay.fmt[(size_t)l], c);
            else
                out[(size_t)l].slot_bytes = out[(size_t)l].raw_bytes = lay.blob_bytes(l);
        }
        if (c.on && !lay.native)
            err = "LITOR_EXPERT_NIBBLE needs a native pack (native_experts.txt)";
        for (const int64_t s : c.skip)
            if (c.on && (s < 0 || s >= lay.n_layers) && err.empty())
                err = "LITOR_EXPERT_NIBBLE_SKIP: layer " + std::to_string(s) + " is not in the model";
        return out;
    }

    namespace detail
    {
        inline std::vector<LayerVram> &table()
        {
            static std::vector<LayerVram> t;
            return t;
        }
    }

    inline void set_layers(std::vector<LayerVram> v) { detail::table() = std::move(v); }

    inline const LayerVram &layer(int64_t l)
    {
        static const LayerVram off;
        const auto &t = detail::table();
        return l >= 0 && (size_t)l < t.size() ? t[(size_t)l] : off;
    }

    inline bool any_on()
    {
        for (const LayerVram &v : detail::table())
            if (v.on)
                return true;
        return false;
    }

    inline uint64_t slot_bytes(int64_t l)
    {
        const auto &t = detail::table();
        if (l >= 0 && (size_t)l < t.size())
            return t[(size_t)l].slot_bytes;
        return litor::kernels::cpu::expert_layout().blob_bytes(l);
    }

    [[noreturn]] inline void fatal(int64_t l, const char *where, const char *why)
    {
        std::fprintf(stderr, "litor: LITOR_EXPERT_NIBBLE: layer %lld (%s, 4-bit slots) reached %s: %s - stopping\n",
                     (long long)l, fmt_name(layer(l).gu_type), where != nullptr ? where : "?", why != nullptr ? why : "");
        std::fflush(stderr);
        std::abort();
    }

    inline void guard_raw(int64_t l, const char *where)
    {
        if (layer(l).on)
            fatal(l, where, "a raw slot copy at the GGUF size");
    }

    inline constexpr int kSkelS = 0, kSkelP = 1;
    LITOR_NIB_HD constexpr int gu_skeleton(int gu_type) { return gu_type == kIQ2_S ? kSkelP : kSkelS; }

    int prepare(void *stream);

    int transcode(const LayerVram &L, const void *staging, int64_t n, const unsigned long long *slot_ptrs,
                  unsigned long long *bad, void *stream);

    int check_gguf(const LayerVram &L, const void *staging, int64_t n, const unsigned long long *slot_ptrs,
                   unsigned long long *bad, void *stream);

    int gather_gguf(const LayerVram &L, const uint8_t * const * slots, int first, int n, void *gu_dst, uint64_t gu_stride,
                    void *d_dst, uint64_t d_stride, uint64_t zero_bytes, void *stream);

    int hash_slots(const LayerVram &L, const unsigned long long *slot_ptrs, int64_t n, unsigned long long *out,
                   void *stream);

}
