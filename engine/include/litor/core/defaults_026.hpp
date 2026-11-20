#pragma once

#include <cstdlib>
#include <cstring>

namespace litor
{

    inline bool is_026_token(const char *v)
    {
        return v != nullptr && (std::strcmp(v, "026") == 0 || std::strcmp(v, "0.2.6") == 0 || std::strcmp(v, "v0.2.6") == 0);
    }

    inline bool qwen_defaults_026()
    {
        static const bool on = is_026_token(std::getenv("LITOR_DEFAULTS"));
        return on;
    }

    inline double pcie_start_frac(bool nvfp4_pack, bool native_pack, bool gfx12_default, bool pf_old, bool v026 = false)
    {
        if (nvfp4_pack)
            return 0.25;
        if (!native_pack)
            return 0.2;
        return gfx12_default && !pf_old && !v026 ? 0.15 : 0.55;
    }

}
