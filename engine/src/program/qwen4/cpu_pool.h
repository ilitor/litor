#pragma once

#include "litor/kernels/q4_cpu.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <string>
#endif

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace qwen4
{
    using u8 = std::uint8_t;
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;
    using i32 = std::int32_t;

    il fn cpu_pause() noexcept -> void
    {
#if defined(_MSC_VER) && defined(_M_X64)
        _mm_pause();
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }

    il fn cpu_has_avx2() noexcept -> bool
    {
#if defined(_MSC_VER) && defined(_M_X64)
        int r1[4] = {}, r7[4] = {};
        __cpuid(r1, 1);
        const bool osxsave = (r1[2] & (1 << 27)) != 0;
        const bool avx = (r1[2] & (1 << 28)) != 0;
        const bool fma = (r1[2] & (1 << 12)) != 0;
        const bool f16c = (r1[2] & (1 << 29)) != 0;
        if (!osxsave || !avx || !fma || !f16c)
            return false;
        if ((_xgetbv(0) & 6ull) != 6ull)
            return false;
        __cpuidex(r7, 7, 0);
        return (r7[1] & (1 << 5)) != 0;
#elif defined(__x86_64__)
        return __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") &&
               __builtin_cpu_supports("f16c");
#else
        return false;
#endif
    }

    struct phys_core
    {
        u32 group = 0;
        u64 mask = 0;
        int cpu_id = -1;
    };

    il fn detect_physical_cores(int *out_n_phys = nullptr)
        -> std::vector<phys_core>
    {
        std::vector<phys_core> cores;
        std::vector<phys_core> smt_siblings;
#if defined(_WIN32)
        DWORD bytes = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
        if (bytes == 0)
        {
            if (out_n_phys)
                *out_n_phys = 0;
            return cores;
        }
        std::vector<u8> buf(bytes);
        if (!GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                    buf.data()),
                &bytes))
        {
            if (out_n_phys)
                *out_n_phys = 0;
            return cores;
        }
        for (DWORD off = 0; off < bytes;)
        {
            const auto *info = reinterpret_cast<
                const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data() +
                                                                 off);
            if (info->Size == 0 || off + info->Size > bytes)
                break;
            if (info->Relationship == RelationProcessorCore &&
                info->Processor.GroupCount >= 1)
            {
                const GROUP_AFFINITY &ga = info->Processor.GroupMask[0];
                const u64 m = (u64)ga.Mask;
                bool first = true;
                for (int bit = 0; bit < 64; ++bit)
                {
                    if (((m >> bit) & 1ull) == 0)
                        continue;
                    const phys_core pc{(u32)ga.Group, u64{1} << bit,
                                       (int)ga.Group * 64 + bit};
                    if (first)
                    {
                        cores.push_back(pc);
                        first = false;
                    }
                    else
                        smt_siblings.push_back(pc);
                }
            }
            off += info->Size;
        }
#elif defined(__linux__)
        const int hw = (int)std::thread::hardware_concurrency();
        std::set<int> seen;
        for (int c = 0; c < hw; ++c)
        {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) +
                            "/topology/thread_siblings_list");
            std::string s;
            if (!std::getline(f, s))
                continue;
            std::vector<int> sibs;
            size_t pos = 0;
            while (pos < s.size())
            {
                while (pos < s.size() &&
                       (s[pos] == ',' || s[pos] == ' ' || s[pos] == '\n' ||
                        s[pos] == '\r'))
                    ++pos;
                if (pos >= s.size() || s[pos] < '0' || s[pos] > '9')
                    break;
                int a = 0;
                while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9')
                    a = a * 10 + (s[pos++] - '0');
                int b = a;
                if (pos < s.size() && s[pos] == '-')
                {
                    ++pos;
                    b = 0;
                    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9')
                        b = b * 10 + (s[pos++] - '0');
                }
                for (int v = a; v <= b && v < hw; ++v)
                    sibs.push_back(v);
            }
            if (!sibs.empty() && seen.insert(sibs[0]).second)
            {
                cores.push_back({0u, 0ull, sibs[0]});
                for (size_t k = 1; k < sibs.size(); ++k)
                    if (seen.insert(sibs[k]).second)
                        smt_siblings.push_back({0u, 0ull, sibs[k]});
            }
        }
#endif
        if (out_n_phys)
            *out_n_phys = (int)cores.size();
        cores.insert(cores.end(), smt_siblings.begin(), smt_siblings.end());
        return cores;
    }

    il fn pin_this_thread(const phys_core &c) noexcept -> void
    {
#if defined(_WIN32)
        if (c.mask == 0)
            return;
        GROUP_AFFINITY ga{};
        ga.Group = (WORD)c.group;
        ga.Mask = (KAFFINITY)c.mask;
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#elif defined(__linux__)
        if (c.cpu_id < 0 || c.cpu_id >= CPU_SETSIZE)
            return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(c.cpu_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
        (void)c;
#endif
    }

    struct alignas(64) cpu_exp_job
    {
        const u8 *w_gate = nullptr;
        const u8 *w_up = nullptr;
        const u8 *w_down = nullptr;
        int nt = 0;
        int tok_idx[24] = {};
        int out_slot[24] = {};
        std::atomic<int> gu_rem{0};
        std::atomic<u8> act_ready{0};
    };

    struct cpu_expert_pool
    {
        static constexpr int max_tok = 24;
        static constexpr int max_jobs = 128;
        static constexpr int gu_tile = 16;
        static constexpr int down_tile = 32;

        bool enabled = false;
        int n_workers = 0;
        int n_embd = 0;
        int n_ff = 0;

        std::vector<std::thread> workers;
        std::mutex mu;
        std::condition_variable cv;
        bool stop = false;
        std::atomic<u64> epoch{0};
        std::atomic<int> sleeping{0};
        std::atomic<int> workers_done{0};

        int cur_gu_type = 0;
        int cur_d_type = 0;
        int cur_d_act_kind = 1;
        size_t cur_gu_row = 0;
        size_t cur_d_row = 0;
        int n_jobs = 0;
        int n_gu_tiles_per_job = 0;
        int n_down_tiles_per_job = 0;
        int n_gu_tiles = 0;
        int n_down_tiles = 0;
        float *cur_out_base = nullptr;

        cpu_exp_job jobs[max_jobs];
        int act_x_cap = 0;
        size_t act_x_stride = 0;
        u32 cur_act_tag = 0;
        std::vector<u8> act_x_pool;
        std::vector<u32> act_x_tag;
        std::vector<float> ff_buf;
        std::vector<u8> h_act_buf;
        size_t h_act_stride = 0;

        alignas(64) std::atomic<int> gu_cursor{0};
        alignas(64) std::atomic<int> down_cursor{0};

        cpu_expert_pool() = default;
        ~cpu_expert_pool() { shutdown(); }
        cpu_expert_pool(const cpu_expert_pool &) = delete;
        cpu_expert_pool &operator=(const cpu_expert_pool &) = delete;

        fn shutdown() -> void
        {
            if (workers.empty())
                return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            for (auto &t : workers)
                if (t.joinable())
                    t.join();
            workers.clear();
            n_workers = 0;
            enabled = false;
        }

        fn init(int embd, int ff) -> void
        {
            shutdown();
            n_embd = embd;
            n_ff = ff;
            if (!cpu_has_avx2())
                return;
            int req = -1;
            if (const char *v = std::getenv("LITOR_Q4_CPU_THREADS"))
                req = std::atoi(v);
            if (req == 0)
                return;
            int det_phys = 0;
            const int hw = (int)std::thread::hardware_concurrency();
            const auto cores = detect_physical_cores(&det_phys);
            const int n_phys = det_phys > 0 ? det_phys : std::max(1, hw / 2);
            const int smt_t =
                hw >= n_phys * 2 ? (n_phys + n_phys / 2) : n_phys;
            const int auto_t = std::max(1, std::min(hw - 1, smt_t));
            const int total_t =
                req > 0 ? std::clamp(req, 1, 32) : std::clamp(auto_t, 1, 24);
            n_workers = std::max(0, total_t - 1);
#if defined(_WIN32)
            bool pin_on = false;
#else
            bool pin_on = true;
#endif
            if (const char *pv = std::getenv("LITOR_Q4_CPU_PIN"))
                pin_on = (std::atoi(pv) != 0);
            const size_t max_act =
                std::max(litor::kernels::q4_cpu_act_bytes(1, embd),
                         litor::kernels::q4_cpu_act_bytes(3, embd));
            act_x_stride = (max_act + 63u) & ~size_t(63u);
            act_x_cap = 64;
            cur_act_tag = 0;
            act_x_pool.assign((size_t)act_x_cap * act_x_stride, 0);
            act_x_tag.assign((size_t)act_x_cap, 0u);
            h_act_stride =
                std::max(litor::kernels::q4_cpu_act_bytes(1, ff),
                         litor::kernels::q4_cpu_act_bytes(3, ff));
            ff_buf.assign((size_t)max_jobs * max_tok * ff, 0.0f);
            h_act_buf.assign((size_t)max_jobs * max_tok * h_act_stride, 0);

            stop = false;
            epoch.store(0, std::memory_order_relaxed);
            sleeping.store(0, std::memory_order_relaxed);
            workers_done.store(0, std::memory_order_relaxed);
            workers.reserve(n_workers);
            for (int w = 0; w < n_workers; ++w)
            {
                phys_core target{};
                if (pin_on && w + 1 < (int)cores.size())
                    target = cores[w + 1];
                workers.emplace_back([this, target] { worker_loop(target); });
            }
            enabled = true;
        }

        fn help_work() -> void
        {
            for (;;)
            {
                const int idx = gu_cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_gu_tiles)
                    break;
                const int j = idx / n_gu_tiles_per_job;
                const int tile = idx % n_gu_tiles_per_job;
                const int r0 = tile * gu_tile;
                const int r1 = std::min(n_ff, r0 + gu_tile);
                auto &jb = jobs[j];
                const void *ap[max_tok];
                float *fp[max_tok];
                for (int t = 0; t < jb.nt; ++t)
                {
                    ap[t] = act_x_pool.data() +
                            (size_t)jb.tok_idx[t] * act_x_stride;
                    fp[t] = ff_buf.data() +
                            ((size_t)j * max_tok + t) * (size_t)n_ff;
                }
                litor::kernels::q4_cpu_gu_rows(cur_gu_type, jb.w_gate, jb.w_up,
                                               cur_gu_row, n_embd, ap, jb.nt,
                                               fp, r0, r1);
                if (jb.gu_rem.fetch_sub(1, std::memory_order_acq_rel) == 1)
                {
                    for (int t = 0; t < jb.nt; ++t)
                    {
                        const float *src =
                            ff_buf.data() +
                            ((size_t)j * max_tok + t) * (size_t)n_ff;
                        u8 *dst = h_act_buf.data() +
                                  ((size_t)j * max_tok + t) * h_act_stride;
                        litor::kernels::q4_cpu_quant_act(cur_d_act_kind, src,
                                                         dst, n_ff);
                    }
                    jb.act_ready.store(1, std::memory_order_release);
                }
            }
            int ready_j = -1;
            for (;;)
            {
                const int idx =
                    down_cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_down_tiles)
                    break;
                const int j = idx / n_down_tiles_per_job;
                const int tile = idx % n_down_tiles_per_job;
                const int r0 = tile * down_tile;
                const int r1 = std::min(n_embd, r0 + down_tile);
                auto &jb = jobs[j];
                if (j != ready_j)
                {
                    while (!jb.act_ready.load(std::memory_order_acquire))
                        cpu_pause();
                    ready_j = j;
                }
                const void *hp[max_tok];
                float *op[max_tok];
                for (int t = 0; t < jb.nt; ++t)
                {
                    hp[t] = h_act_buf.data() +
                            ((size_t)j * max_tok + t) * h_act_stride;
                    op[t] = cur_out_base +
                            (size_t)jb.out_slot[t] * (size_t)n_embd;
                }
                litor::kernels::q4_cpu_down_rows(
                    cur_d_type, jb.w_down, cur_d_row, n_ff, hp, jb.nt, op, r0,
                    r1);
            }
        }

        fn worker_loop(phys_core core) -> void
        {
            pin_this_thread(core);
            u64 my_ep = 0;
            for (;;)
            {
                bool got = false;
                for (int spin = 0; spin < 16000; ++spin)
                {
                    if (epoch.load(std::memory_order_acquire) != my_ep)
                    {
                        got = true;
                        break;
                    }
                    cpu_pause();
                }
                if (!got)
                {
                    std::unique_lock<std::mutex> lk(mu);
                    sleeping.fetch_add(1, std::memory_order_seq_cst);
                    cv.wait(lk, [&]
                            {
                                return stop ||
                                       epoch.load(std::memory_order_seq_cst) !=
                                           my_ep;
                            });
                    sleeping.fetch_sub(1, std::memory_order_relaxed);
                    if (stop)
                        return;
                }
                my_ep = epoch.load(std::memory_order_acquire);
                help_work();
                workers_done.fetch_add(1, std::memory_order_release);
            }
        }

        fn begin(int gu_type, int d_type, size_t gu_row, size_t d_row,
                 const float *x_host, int n_tokens, int count,
                 float *out_base) -> void
        {
            cur_gu_type = gu_type;
            cur_d_type = d_type;
            cur_d_act_kind = litor::kernels::q4_cpu_act_kind(d_type);
            cur_gu_row = gu_row;
            cur_d_row = d_row;
            n_jobs = count;
            cur_out_base = out_base;

            if (n_tokens > act_x_cap)
            {
                act_x_cap = std::max(n_tokens, act_x_cap * 2);
                act_x_pool.assign((size_t)act_x_cap * act_x_stride, 0);
                act_x_tag.assign((size_t)act_x_cap, 0u);
                cur_act_tag = 0;
            }
            if (++cur_act_tag == 0u)
            {
                std::fill(act_x_tag.begin(), act_x_tag.end(), 0u);
                cur_act_tag = 1u;
            }
            const int gu_ak = litor::kernels::q4_cpu_act_kind(gu_type);
            for (int j = 0; j < count; ++j)
            {
                const auto &jb = jobs[j];
                for (int t = 0; t < jb.nt; ++t)
                {
                    const int ti = jb.tok_idx[t];
                    if (ti >= 0 && ti < n_tokens &&
                        act_x_tag[ti] != cur_act_tag)
                    {
                        act_x_tag[ti] = cur_act_tag;
                        litor::kernels::q4_cpu_quant_act(
                            gu_ak, x_host + (size_t)ti * n_embd,
                            act_x_pool.data() + (size_t)ti * act_x_stride,
                            n_embd);
                    }
                }
            }

            n_gu_tiles_per_job = (n_ff + gu_tile - 1) / gu_tile;
            n_down_tiles_per_job = (n_embd + down_tile - 1) / down_tile;
            n_gu_tiles = n_jobs * n_gu_tiles_per_job;
            n_down_tiles = n_jobs * n_down_tiles_per_job;
            for (int j = 0; j < n_jobs; ++j)
            {
                jobs[j].gu_rem.store(n_gu_tiles_per_job,
                                     std::memory_order_relaxed);
                jobs[j].act_ready.store(0, std::memory_order_relaxed);
            }

            gu_cursor.store(0, std::memory_order_relaxed);
            down_cursor.store(0, std::memory_order_relaxed);
            workers_done.store(0, std::memory_order_relaxed);

            epoch.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping.load(std::memory_order_seq_cst) > 0)
            {
                std::lock_guard<std::mutex> lk(mu);
                cv.notify_all();
            }
        }

        fn finish() -> void
        {
            help_work();
            while (workers_done.load(std::memory_order_acquire) < n_workers)
                cpu_pause();
        }
    };

}
