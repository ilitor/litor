#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__linux__)
#include <cstdio>
#include <dirent.h>
#endif

namespace litor::core::kfd_quiet
{

    enum class Fix
    {
        Load,
        Exit,
        Xfer,
        NoReg,
        Lend
    };

    inline std::atomic<bool> &class_flag()
    {
        static std::atomic<bool> f{false};
        return f;
    }

    inline bool switch_on(const char *all, const char *one)
    {
        auto off = [](const char *v)
        { return v != nullptr && v[0] == '0'; };
        return !off(all) && !off(one);
    }

    inline const char *fix_env(Fix f)
    {
        switch (f)
        {
        case Fix::Load:
            return "LITOR_KFD_QUIET_LOAD";
        case Fix::Exit:
            return "LITOR_KFD_QUIET_EXIT";
        case Fix::Xfer:
            return "LITOR_KFD_QUIET_XFER";
        case Fix::NoReg:
            return "LITOR_KFD_QUIET_NOREG";
        case Fix::Lend:
            return "LITOR_KFD_QUIET_LEND";
        }
        return "LITOR_KFD_QUIET_LOAD";
    }

    inline bool env_on(Fix f) { return switch_on(std::getenv("LITOR_KFD_QUIET"), std::getenv(fix_env(f))); }

    inline bool on(Fix f) { return class_flag().load(std::memory_order_relaxed) && env_on(f); }

    struct LoadMoves
    {
        bool hc_check_early = false;
        bool settle_after_cache = false;
        bool first_prompt_buffers = false;
        bool cpu_share_buffers = false;
        bool staged_copy_warm = false;
    };
    inline LoadMoves load_moves(bool cls, const char *all, const char *one)
    {
        LoadMoves m;
        m.hc_check_early = m.settle_after_cache = m.first_prompt_buffers = m.cpu_share_buffers = m.staged_copy_warm =
            cls && switch_on(all, one);
        return m;
    }

    inline constexpr size_t kStagedWarmBytes = 2u << 20;
    inline LoadMoves load_moves()
    {
        return load_moves(class_flag().load(std::memory_order_relaxed), std::getenv("LITOR_KFD_QUIET"), std::getenv(fix_env(Fix::Load)));
    }

    inline std::atomic<bool> &noreg_flag()
    {
        static std::atomic<bool> f{false};
        return f;
    }

    inline bool noreg_default(bool cls, const char *all, const char *one, const char *uma_register)
    {
        if (uma_register != nullptr && uma_register[0] == '1')
            return false;
        return cls && switch_on(all, one);
    }

    inline bool arena_unregistered(const char *pin_gib, bool engine_flag)
    {
        if (pin_gib != nullptr && *pin_gib != '\0')
            return std::string(pin_gib) == "none";
        return engine_flag;
    }

    inline bool arena_lock_wanted(bool noreg, const char *lock_env)
    {
        if (lock_env != nullptr)
            return std::string(lock_env) != "0";
        return !noreg;
    }

    inline constexpr bool kNoLendDefaultOn = false;

    inline constexpr int64_t kNoLendKeepMib = 3072;

    inline constexpr int64_t kNoLendMaxChunk = 16384;

    inline bool lend_rule_on(bool cls, const char *all, const char *one, const char *prefill_borrow, bool def = kNoLendDefaultOn)
    {
        if (!cls)
            return false;
        if (prefill_borrow != nullptr && prefill_borrow[0] == '1')
            return false;
        if (all != nullptr && all[0] == '0')
            return false;
        if (one != nullptr && one[0] == '0')
            return false;
        if (one != nullptr && one[0] == '1')
            return true;
        return def;
    }

    struct NoLend
    {
        bool no_lend = false;
        bool fits = false;
        int64_t chunk = 0;
    };
    inline NoLend no_lend_pick(bool rule_on, bool lends, bool one_gpu, int64_t chunk, int64_t room_mib, int64_t own_mib)
    {
        NoLend r;
        r.chunk = chunk;
        if (!rule_on || !lends || !one_gpu || chunk <= 0 || chunk > kNoLendMaxChunk)
            return r;
        r.fits = room_mib >= own_mib + kNoLendKeepMib;
        r.no_lend = r.fits;
        return r;
    }

    struct Node
    {
        int64_t gfx = 0;
        int64_t simds = 0;
    };

    inline Node parse_node_properties(const std::string &text)
    {
        Node n;
        size_t i = 0;
        while (i < text.size())
        {
            size_t e = text.find('\n', i);
            if (e == std::string::npos)
                e = text.size();
            const std::string line = text.substr(i, e - i);
            i = e + 1;
            const size_t sp = line.find(' ');
            if (sp == std::string::npos)
                continue;
            const std::string key = line.substr(0, sp);
            int64_t *dst = key == "gfx_target_version" ? &n.gfx : key == "simd_count" ? &n.simds
                                                                                      : nullptr;
            if (dst == nullptr)
                continue;
            int64_t v = 0;
            size_t j = sp;
            while (j < line.size() && line[j] == ' ')
                ++j;
            bool any = false;
            for (; j < line.size() && line[j] >= '0' && line[j] <= '9' && v < (int64_t)1000000000000000LL; ++j)
            {
                v = v * 10 + (line[j] - '0');
                any = true;
            }
            if (any)
                *dst = v;
        }
        return n;
    }

    inline bool gfx_in_class(int64_t gfx) { return gfx == 110003 || gfx == 110500 || gfx == 110501; }

    inline bool nodes_in_class(const std::vector<Node> &nodes)
    {
        int gpus = 0;
        for (const Node &n : nodes)
        {
            if (n.simds <= 0)
                continue;
            ++gpus;
            if (!gfx_in_class(n.gfx))
                return false;
        }
        return gpus > 0;
    }

    inline bool gfx_in_noreg_class(int64_t gfx) { return gfx == 110003; }
    inline bool nodes_in_noreg_class(const std::vector<Node> &nodes)
    {
        int gpus = 0;
        for (const Node &n : nodes)
        {
            if (n.simds <= 0)
                continue;
            ++gpus;
            if (!gfx_in_noreg_class(n.gfx))
                return false;
        }
        return gpus > 0;
    }

#if defined(__linux__)

    inline std::vector<Node> read_topology(const std::string &topo)
    {
        std::vector<Node> out;
        DIR *d = opendir(topo.c_str());
        if (d == nullptr)
            return out;
        while (const dirent *e = readdir(d))
        {
            if (e->d_name[0] < '0' || e->d_name[0] > '9')
                continue;
            const std::string path = topo + "/" + e->d_name + "/properties";
            std::FILE *f = std::fopen(path.c_str(), "r");
            if (f == nullptr)
                continue;
            std::string text;
            char buf[4096];
            size_t got = 0;
            while ((got = std::fread(buf, 1, sizeof buf, f)) > 0)
                text.append(buf, got);
            std::fclose(f);
            out.push_back(parse_node_properties(text));
        }
        closedir(d);
        return out;
    }
#endif

    inline const char *xfer_value(bool in_class, const char *all, const char *one, const char *already)
    {
        if (!in_class || !switch_on(all, one) || already != nullptr)
            return nullptr;
        return "1000000";
    }

    constexpr double kExitBoundS = 3.0;

    struct TeardownResult
    {
        bool released = false;
        bool drained = false;
        bool unregistered = false;
    };

    template <class Stop, class Release, class Drain, class Unregister, class Now>
    TeardownResult teardown(Stop stop, Release release, Drain drain, Unregister unregister, Now now, double bound_s)
    {
        TeardownResult r;
        const double t0 = now();
        auto left_ms = [&]
        {
            const double l = bound_s - (now() - t0);
            return l > 0.0 ? (int)(l * 1000.0) : 0;
        };
        stop();
        r.released = release(left_ms());
        r.drained = drain(left_ms());
        if (r.drained)
        {
            unregister();
            r.unregistered = true;
        }
        return r;
    }

    enum class OnSignal
    {
        StartTeardown,
        DefaultAction
    };
    inline OnSignal on_signal(int signals_before) { return signals_before == 0 ? OnSignal::StartTeardown : OnSignal::DefaultAction; }

}
