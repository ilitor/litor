#pragma once

#include "litor/core/emulate.hpp"

#include <cstdlib>

namespace litor
{

    inline bool sm75_series()
    {
        static const bool on = []
        {
            const char *e = std::getenv("LITOR_SM75_PERF");
            return e != nullptr && std::atoi(e) != 0;
        }();
        return on;
    }

    inline bool is_sm75(int major, int minor) { return cc_major_of(major) == 7 && cc_minor_of(minor) == 5; }

    inline bool sm75_default(int major, int minor) { return is_sm75(major, minor) && sm75_series(); }

    inline bool sm75_switch(const char *name, int major, int minor)
    {
        if (!is_sm75(major, minor))
            return false;
        const char *v = std::getenv(name);
        return v != nullptr ? std::atoi(v) != 0 : sm75_series();
    }

}
