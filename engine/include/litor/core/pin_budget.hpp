#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace litor::core
{

    namespace pin_detail
    {

        struct State
        {
            std::mutex mu;
            uint64_t sim_budget = 0;
            uint64_t sim_used = 0;
            uint64_t sim_peak = 0;
            std::map<const void *, uint64_t> sim_ptrs;
            void *soft = nullptr;
            uint64_t soft_bytes = 0;
            void *hard = nullptr;
            uint64_t hard_bytes = 0;
            bool taken = false;
            uint64_t arena_pinned = 0;
            int hard_retries = 0;
            State()
            {
                if (const char *e = std::getenv("LITOR_TEST_PIN_BUDGET_MIB"); e != nullptr && *e != '\0')
                    sim_budget = (uint64_t)std::strtoull(e, nullptr, 10) << 20;
            }
        };
        inline State &st()
        {
            static State s;
            return s;
        }

        inline bool sim_charge(State &s, const void *p, uint64_t bytes)
        {
            if (s.sim_budget == 0)
                return true;
            if (s.sim_used + bytes > s.sim_budget)
                return false;
            s.sim_used += bytes;
            if (s.sim_used > s.sim_peak)
                s.sim_peak = s.sim_used;
            if (p != nullptr)
                s.sim_ptrs[p] = bytes;
            return true;
        }

        inline cudaError_t alloc_locked(State &s, void **p, size_t bytes, unsigned flags)
        {
            if (s.sim_budget != 0 && s.sim_used + bytes > s.sim_budget)
                return cudaErrorMemoryAllocation;
            const cudaError_t e = cudaHostAlloc(p, bytes, flags);
            if (e == cudaSuccess)
                sim_charge(s, *p, bytes);
            return e;
        }
        inline void free_locked(State &s, void *p)
        {
            if (p == nullptr)
                return;
            (void)cudaFreeHost(p);
            sim_uncharge(s, p);
        }

        inline uint64_t soft_reserve_default_mib()
        {
            if (const char *e = std::getenv("LITOR_PIN_RESERVE_MIB"); e != nullptr && *e != '\0')
                return (uint64_t)std::strtoull(e, nullptr, 10);
#if defined(_WIN32) && !defined(LITOR_USE_HIP)
            return 640;
#else
            return st().sim_budget != 0 ? 640 : 0;
#endif
        }
    }

    inline cudaError_t pin_register(void *p, size_t bytes, unsigned flags)
    {
        if (s.sim_budget == 0)
            return cudaHostRegister(p, bytes, flags);
        std::lock_guard<std::mutex> g(s.mu);
        if (s.sim_used + bytes > s.sim_budget)
            return cudaErrorMemoryAllocation;
        const cudaError_t e = cudaHostRegister(p, bytes, flags);
        if (e == cudaSuccess)
            pin_detail::sim_charge(s, p, bytes);
        return e;
    }

    inline void pin_reserve_take()
    {
        std::lock_guard<std::mutex> g(s.mu);
        if (s.taken)
            return;
        s.taken = true;
        const uint64_t soft_mib = pin_detail::soft_reserve_default_mib();
        if (soft_mib == 0)
            return;
        const uint64_t hard_mib = soft_mib / 4 > 64 ? soft_mib / 4 : 64;
        take(s.hard, s.hard_bytes, hard_mib);
        take(s.soft, s.soft_bytes, soft_mib);
        std::fprintf(stderr, "litor: pinned-memory headroom: holding %llu MiB for the buffers allocated after the expert arena "
                             "(released after it: %llu MiB; kept until needed: %llu MiB; LITOR_PIN_RESERVE_MIB changes it)\n",
                     (unsigned long long)((s.soft_bytes + s.hard_bytes) >> 20), (unsigned long long)(s.soft_bytes >> 20),
                     (unsigned long long)(s.hard_bytes >> 20));
        if (s.soft_bytes + s.hard_bytes < ((soft_mib + hard_mib) << 20))
            std::fprintf(stderr, "litor: WARNING: pinned-memory budget is already nearly spent before the expert arena "
                                 "(got %llu of %llu MiB of headroom)\n",
                         (unsigned long long)((s.soft_bytes + s.hard_bytes) >> 20), (unsigned long long)(soft_mib + hard_mib));
    }
    inline uint64_t pin_sim_peak() { return pin_detail::st().sim_peak; }

    inline cudaError_t host_alloc_guarded(void **p, size_t bytes, unsigned flags)
    {
        {
            std::lock_guard<std::mutex> g(s.mu);
            const cudaError_t e = pin_detail::alloc_locked(s, p, bytes, flags);
            if (e == cudaSuccess)
                return e;
            (void)cudaGetLastError();
            if (s.hard == nullptr && s.soft == nullptr)
                return e;
            if (s.soft != nullptr)
            {
                pin_detail::free_locked(s, s.soft);
                s.soft = nullptr;
                s.soft_bytes = 0;
            }
            if (s.hard != nullptr)
            {
                pin_detail::free_locked(s, s.hard);
                s.hard = nullptr;
                s.hard_bytes = 0;
            }
            ++s.hard_retries;
            std::fprintf(stderr, "litor: pinned-memory headroom: a %llu KiB pinned buffer was refused; the held headroom is handed back "
                                 "and the allocation retried\n",
                         (unsigned long long)(bytes >> 10));
            const cudaError_t e2 = pin_detail::alloc_locked(s, p, bytes, flags);
            if (e2 != cudaSuccess)
                (void)cudaGetLastError();
            return e2;
        }
    }

}
