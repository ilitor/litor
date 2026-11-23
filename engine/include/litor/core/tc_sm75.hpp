#pragma once

#include "litor/core/sm75_series.hpp"

namespace litor::core
{

    inline bool tc_sm75_enabled(int cc_major, int cc_minor)
    {
        return litor::sm75_switch("LITOR_TC_SM75", cc_major, cc_minor);
    }

}
