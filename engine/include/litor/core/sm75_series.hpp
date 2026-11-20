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

}
