#pragma once

#include <string>

namespace litor
{

    enum class ModelFamily
    {
        Unknown = 0,
        Qwen4Exp,
        Qwen35Moe,
    };

    inline const char *model_family_title(ModelFamily f)
    {
        switch (f)
        {
        case ModelFamily::Qwen4Exp:
            return "Qwen3.8-Flash-Next";
        case ModelFamily::Qwen35Moe:
            return "Qwen3.6-35B-A3B";
        default:
            return "an unknown model";
        }
    }

    inline bool model_family_runs(ModelFamily f) { return f == ModelFamily::Qwen4Exp; }

}
