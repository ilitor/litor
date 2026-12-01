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

    inline ModelFamily model_family_from_arch(const std::string &arch)
    {
        if (arch == "qwen4exp")
            return ModelFamily::Qwen4Exp;
        if (arch == "qwen35moe")
            return ModelFamily::Qwen35Moe;
        return ModelFamily::Unknown;
    }

    inline const char *model_family_arch(ModelFamily f)
    {
        switch (f)
        {
        case ModelFamily::Qwen4Exp:
            return "qwen4exp";
        case ModelFamily::Qwen35Moe:
            return "qwen35moe";
        default:
            return "";
        }
    }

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

    inline std::string model_family_not_supported(ModelFamily f)
    {
        if (model_family_runs(f))
            return {};
        if (f == ModelFamily::Unknown)
            return "this is not a model family Litor knows";
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Litor; this build does not run it yet (the Intel "
               "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
    }

}
