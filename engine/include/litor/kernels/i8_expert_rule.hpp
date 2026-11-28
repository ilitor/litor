#pragma once

#include <cstddef>
#include <cstdint>

#include "litor/kernels/gfx_arch.hpp"

namespace litor::kernels
{

    inline constexpr int64_t kI8MinGroupEntries = 256;

    inline bool gfx_arch_is_gfx103x_i8(const char *gcn)
    {
        return gfx_arch_is(gcn, "gfx1030") || gfx_arch_is(gcn, "gfx1031") || gfx_arch_is(gcn, "gfx1032");
    }

    inline int i8_switch_parse(const char *text)
    {
        return text == nullptr || text[0] == '\0' ? -1 : (text[0] == '0' ? 0 : 1);
    }

    inline int i8_switch_effective(int state, bool mmq_free) { return state == -1 && mmq_free ? 1 : state; }

    inline bool i8_expert_class_default(int state, const char *gcn, bool mmq_free = false) { return state == -1 && (mmq_free || gfx_arch_is_gfx103x_i8(gcn)); }

    inline bool i8_order_allows(bool fused_takes, bool staged_takes) { return !fused_takes && !staged_takes; }

    inline bool i8_expert_takes(int state, const char *gcn, int64_t group_entries, bool supported);

    inline bool i8_layer_takes(int raw_state, bool mmq_free, const char *gcn, int64_t group_entries, bool supported, bool fused_takes, bool staged_takes)
    {
        return i8_order_allows(fused_takes, staged_takes) && i8_expert_takes(i8_switch_effective(raw_state, mmq_free), gcn, group_entries, supported);
    }

    inline bool i8_expert_takes(int state, const char *gcn, int64_t group_entries, bool supported)
    {
        if (state == 0 || !supported || group_entries < kI8MinGroupEntries)
            return false;
        return state == 1 || i8_expert_class_default(state, gcn);
    }

    inline constexpr int kI8FewRowsDefault = 7;
    inline constexpr int kI8FewRowsSm60 = 6;

    inline int i8_fewrows_limit(const char *text, int class_default)
    {
        if (text == nullptr || text[0] == '\0')
            return class_default;
        if (text[0] < '0' || text[0] > '9')
            return class_default;
        long v = 0;
        for (const char *p = text; *p >= '0' && *p <= '9'; ++p)
        {
            v = v * 10 + (*p - '0');
            if (v > 100000)
                break;
        }
        return (int)v;
    }

    inline int i8_fewrows_class_default(int cc_major, int cc_minor) { return cc_major == 6 && cc_minor == 0 ? kI8FewRowsSm60 : kI8FewRowsDefault; }

    inline bool i8_fewrows_takes(int limit, int64_t rows, int64_t experts) { return limit > 0 && experts > 0 && rows < (int64_t)limit * experts; }

    inline bool i8_n8_takes(int state, int tile)
    {
        if (state == 0)
            return false;
        return state == 1 ? tile >= 2 && tile <= 4 : tile == 2;
    }

    inline int i8_tile_two_blocks(int tm, std::size_t bytes2, std::size_t bytes3, std::size_t bytes4, std::size_t smem_sm, std::size_t reserved)
    {
        int t = tm >= 4 ? 4 : tm <= 2 ? 2
                                      : 3;
        auto fits = [&](int k)
        { const std::size_t b = (k == 2 ? bytes2 : k == 3 ? bytes3 : bytes4) + reserved; return 2 * b <= smem_sm; };
        while (t > 2 && !fits(t))
            --t;
        return t;
    }

    inline constexpr int64_t kI8hMinAvg = 160;

    inline int i8_tile_volta(int two_block_tile, int64_t avg, bool h_ok) { return h_ok && avg >= kI8hMinAvg ? 5 : two_block_tile; }

    inline bool i8_volta_rule_on(int state) { return state != 0; }

    inline bool i8_chunk_default_allows(int raw_state, bool mmq_free, bool sm60, int64_t chunk_tokens, int64_t limit)
    {
        if (raw_state != -1 || !mmq_free || !sm60)
            return true;
        return chunk_tokens < limit;
    }

}
