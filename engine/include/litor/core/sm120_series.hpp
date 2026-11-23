#pragma once

#include "litor/core/defaults_026.hpp"
#include "litor/core/emulate.hpp"

#include <cstdlib>

namespace litor
{

    inline bool sm120_series()
    {
        static const bool on = []
        {
            const char *e = std::getenv("LITOR_SM120_PERF");
            return e == nullptr || std::atoi(e) != 0;
        }();
        return on;
    }

    inline bool sm121_series()
    {
        static const bool on = []
        {
            const char *e = std::getenv("LITOR_SM121_PERF");
            return e == nullptr || std::atoi(e) != 0;
        }();
        return on;
    }

    constexpr bool kGb10GuSwiglu = false;
    constexpr bool kGb10AttnDaily = true;
    constexpr bool kGb10GrUp75 = false;
    constexpr bool kGb10GrDownTg = true;
    constexpr bool kGb10GrUpWide = false;
    constexpr bool kGb10SmallUnr = false;
    constexpr bool kGb10DfPdl = false;
    constexpr bool kGb10GrV3Pf = false;
    constexpr bool kGb10GrV3 = false;

    constexpr double kSmallCardGiB = 13.0;

    constexpr float kRoutePriorSmallCard = 1.5f;

    inline float route_prior_default(bool, bool, double, bool = false) { return 0.0f; }

    inline float route_prior_resolve(const char *env, bool hip, bool integrated, double total_bytes, bool v026 = false)
    {
        return env != nullptr ? (float)std::atof(env) : route_prior_default(hip, integrated, total_bytes, v026);
    }

    inline bool window_warm_on(const char *warm_env, float prior)
    {
        if (warm_env != nullptr && warm_env[0] == '0')
            return false;
        if (warm_env != nullptr && warm_env[0] == '1')
            return true;
        return !(prior > 0.0f);
    }

    inline bool prompt_attn_imma_default(bool hip, int cc, bool v026 = false) { return !v026 && !hip && cc >= 80; }

    inline bool mmvq_il_89_default(bool hip, int cc, bool v026 = false) { return !v026 && !hip && cc == 89; }

    inline bool sm80_default_on(const char *env, bool v026 = false)
    {
        if (env != nullptr && env[0] == '1')
            return true;
        if (env != nullptr && env[0] == '0')
            return false;
        return !v026;
    }

    inline bool mmvq_il_89_resolve(const char *env, bool hip, int cc, bool v026 = false)
    {
        if (env != nullptr && env[0] == '1')
            return true;
        if (env != nullptr && env[0] == '0')
            return false;
        return mmvq_il_89_default(hip, cc, v026);
    }

    inline bool prefill_layer_major_default(bool, int, bool = false) { return false; }

    inline bool prefill_layer_major_resolve(const char *env, bool hip, int stages, bool v026 = false)
    {
        if (env != nullptr && env[0] != '\0')
            return std::atoi(env) != 0;
        return prefill_layer_major_default(hip, stages, v026);
    }

    struct SmallCardPromptPath
    {
        bool fused_off = false;
        bool layer_major = false;
        bool any() const { return fused_off || layer_major; }
    };
    inline constexpr long long kSmallCardChunkBelow = 8192;
    inline SmallCardPromptPath small_card_prompt_path(long long default_chunk, bool hip, int stages, bool native_pack, bool v026, bool fused_env_set,
                                                      bool lm_env_set)
    {
        SmallCardPromptPath r;
        if (hip || v026 || !native_pack || stages > 1 || default_chunk <= 0 || default_chunk >= kSmallCardChunkBelow)
            return r;
        if (fused_env_set)
            return r;
        r.fused_off = true;
        r.layer_major = !lm_env_set;
        return r;
    }

}
