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
        inline void sim_uncharge(State &s, const void *p)
        {
            if (s.sim_budget == 0)
                return;
            auto it = s.sim_ptrs.find(p);
            if (it == s.sim_ptrs.end())
                return;
            s.sim_used -= it->second;
            s.sim_ptrs.erase(it);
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
        auto &s = pin_detail::st();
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
    inline cudaError_t pin_unregister(void *p)
    {
        auto &s = pin_detail::st();
        if (s.sim_budget != 0)
        {
            std::lock_guard<std::mutex> g(s.mu);
            pin_detail::sim_uncharge(s, p);
        }
        return cudaHostUnregister(p);
    }

    inline void pin_reserve_take()
    {
        auto &s = pin_detail::st();
        std::lock_guard<std::mutex> g(s.mu);
        if (s.taken)
            return;
        s.taken = true;
        const uint64_t soft_mib = pin_detail::soft_reserve_default_mib();
        if (soft_mib == 0)
            return;
        const uint64_t hard_mib = soft_mib / 4 > 64 ? soft_mib / 4 : 64;

        auto take = [&](void *&p, uint64_t &got, uint64_t mib)
        {
            for (; mib >= 16; mib /= 2)
            {
                void *q = nullptr;
                if (pin_detail::alloc_locked(s, &q, (size_t)(mib << 20), cudaHostAllocPortable) == cudaSuccess)
                {
                    p = q;
                    got = mib << 20;
                    return;
                }
                (void)cudaGetLastError();
            }
        };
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

    inline void pin_reserve_release_soft()
    {
        auto &s = pin_detail::st();
        std::lock_guard<std::mutex> g(s.mu);
        if (s.soft == nullptr)
            return;
        pin_detail::free_locked(s, s.soft);
        s.soft = nullptr;
        std::fprintf(stderr, "litor: pinned-memory headroom: %llu MiB handed back after the expert arena\n",
                     (unsigned long long)(s.soft_bytes >> 20));
        s.soft_bytes = 0;
    }

    inline void pin_reserve_release_hard()
    {
        auto &s = pin_detail::st();
        std::lock_guard<std::mutex> g(s.mu);
        if (s.hard == nullptr)
            return;
        pin_detail::free_locked(s, s.hard);
        s.hard = nullptr;
        s.hard_bytes = 0;
    }
    inline void pin_note_arena(uint64_t pinned_bytes)
    {
        auto &s = pin_detail::st();
        std::lock_guard<std::mutex> g(s.mu);
        s.arena_pinned = pinned_bytes;

        if (s.sim_budget != 0)
            if (const char *e = std::getenv("LITOR_TEST_PIN_LEFT_KIB"); e != nullptr && *e != 0)
                s.sim_budget = s.sim_used + ((uint64_t)std::strtoull(e, nullptr, 10) << 10);
    }
    inline uint64_t pin_sim_peak() { return pin_detail::st().sim_peak; }

    inline void pin_sim_report(const char *when)
    {
        auto &s = pin_detail::st();
        std::lock_guard<std::mutex> g(s.mu);
        if (s.sim_budget == 0)
            return;
        std::fprintf(stderr, "litor: test pinned budget %llu MiB: %llu MiB charged, peak %llu MiB (%s)\n",
                     (unsigned long long)(s.sim_budget >> 20), (unsigned long long)(s.sim_used >> 20),
                     (unsigned long long)(s.sim_peak >> 20), when);
    }

    inline cudaError_t host_alloc_guarded(void **p, size_t bytes, unsigned flags)
    {
        auto &s = pin_detail::st();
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

    inline std::string pin_exhausted_hint()
    {
        auto &s = pin_detail::st();
        const uint64_t gib = s.arena_pinned >> 30;
        std::string t = "[pinned-memory-exhausted] the OS gave no more page-locked memory";
        if (gib > 2)
            t += "; start again with LITOR_ARENA_PIN_GIB=" + std::to_string(gib - 2) + " (pin less of the expert arena) or with the low-RAM option";
        return t;
    }

}
