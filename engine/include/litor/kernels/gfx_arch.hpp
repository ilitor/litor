#pragma once

#include <cstddef>
#include <cstring>

namespace litor::kernels
{

    inline bool gfx_arch_is(const char *gcn, const char *name)
    {
        if (gcn == nullptr)
            return false;
        const std::size_t n = std::strlen(name);
        return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
    }

    inline bool gfx_arch_is_gfx11_wmma(const char *gcn)
    {
        return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102") || gfx_arch_is(gcn, "gfx1103") ||
               gfx_arch_is(gcn, "gfx1150") || gfx_arch_is(gcn, "gfx1151");
    }

    inline bool gfx_arch_is_gfx12_wmma(const char *gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

    inline bool gfx_arch_is_gfx1151(const char *gcn) { return gfx_arch_is(gcn, "gfx1151"); }

    inline bool gfx_arch_is_gfx12(const char *gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

}
