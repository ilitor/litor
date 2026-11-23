#pragma once

#include "litor/kernels/gfx_arch.hpp"

#include <string>
#include <utility>
#include <vector>

namespace litor::core
{

    std::vector<std::pair<std::string, std::string>> arch_default_env(const char *gcn_arch, bool defaults026);

    std::vector<std::pair<std::string, std::string>> arch_default_env(const char *gcn_arch, bool defaults026, bool windows);
    std::vector<std::pair<std::string, std::string>> arch_default_env(const char *gcn_arch);

    bool gfx12_prefill_share_default(const char *gcn_arch, bool defaults026);
    bool gfx12_prefill_share_default(const char *gcn_arch);

    bool igpu_prompt_defaults_arch(const char *gcn_arch);

    inline constexpr bool kIgpuPromptSetDefaultOn = true;
    bool igpu_prompt_set_enabled(const char *gcn_arch, bool windows);

    inline constexpr bool kIgpuUmaArenaDefaultOn = false;
    bool igpu_uma_arena_default(const char *gcn_arch, bool integrated, bool windows, bool on = kIgpuUmaArenaDefaultOn);

    bool igpu_arena_no_thp_default(const char *gcn_arch, bool integrated, bool windows);

    bool igpu_kfd_settle_default(const char *gcn_arch, bool integrated, bool windows);

    bool igpu_cache_drop_default(const char *gcn_arch, bool integrated, bool windows);

    bool igpu_fused_prompt_default(const char *gcn_arch, bool integrated, bool windows);

    inline bool prompt_f16_resolve(const char *env, const char *gcn_arch, bool integrated, bool windows)
    {
        if (env != nullptr)
            return env[0] == '1';
        if (integrated)
            return !windows && litor::kernels::gfx_arch_is(gcn_arch, "gfx1103");
        return litor::kernels::gfx_arch_is(gcn_arch, "gfx1030") || litor::kernels::gfx_arch_is(gcn_arch, "gfx1031") ||
               litor::kernels::gfx_arch_is(gcn_arch, "gfx1032");
    }

    inline bool arena_skip_thp_request(const char *no_arena_thp, bool thp_always, bool igpu_rule)
    {
        if (no_arena_thp != nullptr)
            return no_arena_thp[0] != '0' || thp_always;
        return thp_always || igpu_rule;
    }

    std::vector<std::pair<std::string, std::string>> igpu_default_env(const char *gcn_arch, bool integrated);

    std::vector<std::pair<std::string, std::string>> parallel_default_env(const char *gcn_arch, bool windows, int batch_slots);

    std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots);

    std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots);

    std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda);
    std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda);

    std::vector<std::pair<std::string, std::string>> gdn_chunked_default_env(bool linux_host, bool all_gfx12);
    std::vector<std::string> apply_gdn_chunked_default(bool linux_host, bool all_gfx12);

    std::vector<std::pair<std::string, std::string>> launch_default_env(const char *gcn_arch, bool windows);

    std::vector<std::string> apply_arch_defaults(const char *gcn_arch, bool integrated = false, int batch_slots = 0, bool mmq_built = true);

}
