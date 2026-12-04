#pragma once

#include "../inkling/elastic.h"
#include "cpu_pool.h"
#include "litor/kernels/iq_kernels.hpp"
#include "litor/kernels/qwen4.h"
#include "litor/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qwen4
{
    using u8 = std::uint8_t;
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;
    using i32 = std::int32_t;
    using i64 = std::int64_t;

    struct host_mem_info
    {
        u64 avail_phys = 0;
        u64 total_phys = 0;
        u64 avail_commit = 0;
        u64 wddm_budget = ~u64{0};
        u64 wddm_usage = 0;
    };

    il fn query_host_mem() -> host_mem_info
    {
        host_mem_info m;
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms))
        {
            m.avail_phys = (u64)ms.ullAvailPhys;
            m.total_phys = (u64)ms.ullTotalPhys;
            m.avail_commit = (u64)ms.ullAvailPageFile;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        {
            u64 b = 0, u = 0;
            std::string why;
            if (litor::platform::gpu_shared_memory_budget(prop.luid, b, u, why))
            {
                m.wddm_budget = b;
                m.wddm_usage = u;
            }
        }
#else
        FILE *f = std::fopen("/proc/meminfo", "r");
        if (f)
        {
            char line[256];
            while (std::fgets(line, sizeof line, f))
            {
                unsigned long long kb = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
                    m.avail_phys = (u64)kb * 1024ull;
                else if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1)
                    m.total_phys = (u64)kb * 1024ull;
            }
            std::fclose(f);
        }
        m.avail_commit = m.avail_phys;
#endif
        return m;
    }

    il fn pack_expert_blob(const litor::kernels::NativeExpertLayout &lay,
                           const u8 *raw_gate, const u8 *raw_up,
                           const u8 *raw_down, int e, u8 *dst) -> void
    {
        const size_t g_bytes = lay.up_off;
        const size_t d_bytes = (size_t)lay.n_embd * lay.d_row;
        if (raw_up)
        {
            std::memcpy(dst, raw_gate + (size_t)e * g_bytes, g_bytes);
            std::memcpy(dst + lay.up_off, raw_up + (size_t)e * g_bytes, g_bytes);
        }
        else
            std::memcpy(dst, raw_gate + (size_t)e * (2 * g_bytes), 2 * g_bytes);
        std::memcpy(dst + lay.down_off, raw_down + (size_t)e * d_bytes,
                    d_bytes);
    }

    struct layer_expert_src
    {
        litor::kernels::NativeExpertLayout lay;
        const u8 *raw_gate = nullptr;
        const u8 *raw_up = nullptr;
        const u8 *raw_down = nullptr;
        bool i8_ok = false;
        bool cpu_ok = false;

        u8 *vram_arena = nullptr;
        elastic_t vram_map;
        bool vram_elastic = false;
        int vram_cap = 0;
        std::vector<i32> vram_slot_of;
        std::vector<i32> vram_held;
        std::vector<float> heat;
        std::vector<u64> last_tick;
        std::vector<u8 *> ram_ptr;
        std::vector<u8> ram_pinned;
    };

    struct host_slab
    {
        u8 *ptr = nullptr;
        size_t bytes = 0;
        bool pinned = false;
    };

    struct expert_cache
    {
        static constexpr int stage_slots = 32;
        static constexpr int wave_size = 16;

        int n_layers = 0;
        int n_expert = 0;
        int n_used = 0;
        int n_embd = 0;
        int n_ff = 0;
        int max_tokens = 512;

        std::vector<layer_expert_src> layers;
        std::vector<host_slab> ram_slabs;
        size_t vram_bytes = 0;
        size_t ram_bytes = 0;
        size_t pinned_ram_bytes = 0;
        size_t vram_slots_total = 0;
        size_t ram_experts_total = 0;
        size_t mmap_experts_total = 0;

        u8 *vram_stage = nullptr;
        size_t stage_stride = 0;
        u8 *host_stage = nullptr;

        unsigned long long *d_grp_ptr[3] = {};
        i32 *d_grp_start[3] = {};
        i32 *d_n_groups[3] = {};
        i32 *d_ent_dst[3] = {};
        i32 *d_ent_tok[3] = {};

        unsigned long long *h_hit_ptr = nullptr;
        i32 *h_hit_start = nullptr;
        i32 *h_hit_ngrp = nullptr;
        i32 *h_hit_dst = nullptr;
        i32 *h_hit_tok = nullptr;

        unsigned long long *h_miss_ptr = nullptr;
        i32 *h_miss_start = nullptr;
        i32 *h_miss_ngrp = nullptr;
        i32 *h_miss_dst = nullptr;
        i32 *h_miss_tok = nullptr;

        i32 *h_ids = nullptr;
        float *h_weights = nullptr;
        float *h_x_in = nullptr;
        float *h_cpu_out = nullptr;
        i32 *h_cpu_dst = nullptr;
        float *d_cpu_out = nullptr;
        i32 *d_cpu_dst = nullptr;
        cpu_expert_pool cpu;
        int gpu_miss_mode = -1;
        int gpu_miss_pct = 33;
        float cold_min = 0.0f;
        int cold_cap = 0;
        float cold_mass = 0.0f;
        int cold_first_layer = 6;
        int cold_last_pad = 9;

        void *d_scratch = nullptr;
        size_t scratch_bytes = 0;
        void *d_xq = nullptr;

        cudaStream_t copy_stream = nullptr;
        cudaEvent_t copy_done[2] = {};
        cudaEvent_t comp_done[2] = {};

        u64 tick = 0;
        u64 stat_vram_hits = 0;
        u64 stat_ram_hits = 0;
        u64 stat_cpu_hits = 0;
        u64 stat_mmap_hits = 0;
        u64 stat_promotions = 0;
        double prof_route_ms = 0.0;
        double prof_hits_ms = 0.0;
        double prof_miss_ms = 0.0;
        bool prof_on = false;

        std::vector<int> scratch_list;
        std::vector<int> scratch_cnt;
        std::vector<int> scratch_off;
        std::vector<int> scratch_cur;
        std::vector<i32> scratch_dst;
        std::vector<i32> scratch_tok;
        std::vector<int> scratch_hits;
        std::vector<int> scratch_misses;
        std::vector<int> scratch_cpu_misses;

        expert_cache() = default;
        ~expert_cache() { release(); }
        expert_cache(const expert_cache &) = delete;
        expert_cache &operator=(const expert_cache &) = delete;

        static fn cu_ok(cudaError_t e, const char *what) -> void
        {
            if (e != cudaSuccess)
                throw std::runtime_error(std::string(what) + ": " +
                                         cudaGetErrorString(e));
        }

        fn release() -> void
        {
            for (auto &l : layers)
            {
                if (l.vram_elastic)
                    l.vram_map.release();
                else if (l.vram_arena)
                    cudaFree(l.vram_arena);
                l.vram_arena = nullptr;
                l.vram_elastic = false;
            }
            layers.clear();
            for (auto &s : ram_slabs)
            {
                if (!s.ptr)
                    continue;
                if (s.pinned)
                    cudaFreeHost(s.ptr);
                else
                {
#ifdef _WIN32
                    VirtualFree(s.ptr, 0, MEM_RELEASE);
#else
                    std::free(s.ptr);
#endif
                }
            }
            ram_slabs.clear();
            if (vram_stage)
                cudaFree(vram_stage);
            vram_stage = nullptr;
            if (host_stage)
                cudaFreeHost(host_stage);
            host_stage = nullptr;
            for (int b = 0; b < 3; ++b)
            {
                if (d_grp_ptr[b])
                    cudaFree(d_grp_ptr[b]);
                if (d_grp_start[b])
                    cudaFree(d_grp_start[b]);
                if (d_n_groups[b])
                    cudaFree(d_n_groups[b]);
                if (d_ent_dst[b])
                    cudaFree(d_ent_dst[b]);
                if (d_ent_tok[b])
                    cudaFree(d_ent_tok[b]);
                d_grp_ptr[b] = nullptr;
                d_grp_start[b] = nullptr;
                d_n_groups[b] = nullptr;
                d_ent_dst[b] = nullptr;
                d_ent_tok[b] = nullptr;
                if (b < 2)
                {
                    if (copy_done[b])
                        cudaEventDestroy(copy_done[b]);
                    if (comp_done[b])
                        cudaEventDestroy(comp_done[b]);
                    copy_done[b] = nullptr;
                    comp_done[b] = nullptr;
                }
            }
            auto frh = [](auto *&p)
            {
                if (p)
                    cudaFreeHost(p);
                p = nullptr;
            };
            frh(h_hit_ptr);
            frh(h_hit_start);
            frh(h_hit_ngrp);
            frh(h_hit_dst);
            frh(h_hit_tok);
            frh(h_miss_ptr);
            frh(h_miss_start);
            frh(h_miss_ngrp);
            frh(h_miss_dst);
            frh(h_miss_tok);
            if (h_ids)
                cudaFreeHost(h_ids);
            if (h_weights)
                cudaFreeHost(h_weights);
            if (h_x_in)
                cudaFreeHost(h_x_in);
            if (h_cpu_out)
                cudaFreeHost(h_cpu_out);
            if (h_cpu_dst)
                cudaFreeHost(h_cpu_dst);
            if (d_cpu_out)
                cudaFree(d_cpu_out);
            if (d_cpu_dst)
                cudaFree(d_cpu_dst);
            h_ids = nullptr;
            h_weights = nullptr;
            h_x_in = nullptr;
            h_cpu_out = nullptr;
            h_cpu_dst = nullptr;
            d_cpu_out = nullptr;
            d_cpu_dst = nullptr;
            cpu.shutdown();
            if (d_scratch)
                cudaFree(d_scratch);
            if (d_xq)
                cudaFree(d_xq);
            d_scratch = nullptr;
            d_xq = nullptr;
            if (copy_stream)
                cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }

        fn init(int num_layers, int num_expert, int num_used, int embd, int ff,
                int prefill_chunk,
                const std::vector<layer_expert_src> &sources,
                const std::vector<float> &layer_priority,
                size_t vram_budget, size_t ram_budget_cap,
                cudaStream_t compute_stream) -> void
        {
            release();
            n_layers = num_layers;
            n_expert = num_expert;
            n_used = num_used;
            n_embd = embd;
            n_ff = ff;
            max_tokens = std::max(8, prefill_chunk);
            layers = sources;

            scratch_cnt.assign(n_expert, 0);
            scratch_off.assign(n_expert, 0);
            scratch_cur.assign(n_expert, 0);
            scratch_list.reserve(n_expert);
            scratch_hits.reserve(n_expert);
            scratch_misses.reserve(n_expert);
            scratch_cpu_misses.reserve(n_expert);
            scratch_dst.reserve((size_t)max_tokens * n_used);
            scratch_tok.reserve((size_t)max_tokens * n_used);

            cpu.init(n_embd, n_ff);
            gpu_miss_mode = -1;
            gpu_miss_pct = 33;
            if (const char *v = std::getenv("LITOR_Q4_GPU_MISS"))
                gpu_miss_mode = std::atoi(v);
            if (const char *v = std::getenv("LITOR_Q4_GPU_MISS_PCT"))
                gpu_miss_pct = std::clamp(std::atoi(v), 0, 100);
            cold_min = 0.0f;
            cold_cap = 0;
            cold_mass = 0.0f;
            cold_first_layer = 6;
            cold_last_pad = 9;
            if (const char *v = std::getenv("LITOR_Q4_COLD_MIN"))
                cold_min = std::max(0.0f, (float)std::atof(v));
            if (const char *v = std::getenv("LITOR_Q4_COLD_CAP"))
                cold_cap = std::max(0, std::atoi(v));
            if (const char *v = std::getenv("LITOR_Q4_COLD_MASS"))
                cold_mass = std::clamp((float)std::atof(v), 0.0f, 1.0f);
            if (const char *v = std::getenv("LITOR_Q4_COLD_FIRST"))
                cold_first_layer = std::max(0, std::atoi(v));
            if (const char *v = std::getenv("LITOR_Q4_COLD_LAST"))
                cold_last_pad = std::max(0, std::atoi(v));

            stage_stride = 0;
            double total_prio_bytes = 0.0;
            for (int li = 0; li < n_layers; ++li)
            {
                auto &l = layers[li];
                l.i8_ok = litor::kernels::native_expert_i8_supported(l.lay);
                l.cpu_ok = litor::kernels::q4_cpu_type_ok(l.lay.gu_type) &&
                           litor::kernels::q4_cpu_type_ok(l.lay.d_type);
                l.vram_slot_of.assign(n_expert, -1);
                l.heat.assign(n_expert, 0.0f);
                l.last_tick.assign(n_expert, 0);
                l.ram_ptr.assign(n_expert, nullptr);
                l.ram_pinned.assign(n_expert, 0);
                l.vram_arena = nullptr;
                l.vram_elastic = false;
                stage_stride = std::max(stage_stride, l.lay.bytes);
                const float pr = li < (int)layer_priority.size()
                                     ? layer_priority[li]
                                     : 1.0f;
                if (pr > 0.0f)
                    total_prio_bytes +=
                        (double)pr * (double)((size_t)n_expert * l.lay.bytes);
            }
            stage_stride = (stage_stride + 255u) & ~size_t(255u);

            const size_t cap_groups = (size_t)n_expert;
            const size_t cap_entries = (size_t)max_tokens * n_used;
            scratch_bytes = std::max(
                litor::kernels::native_expert_scratch_bytes(
                    (i64)cap_entries, (i64)n_ff),
                litor::kernels::native_expert_i8_scratch_bytes(
                    (i64)cap_entries, (i64)cap_groups, (i64)n_ff));

            const size_t stage_vram = (size_t)stage_slots * stage_stride;
            const size_t xq_bytes =
                (size_t)max_tokens * (size_t)(n_embd / 32) * 36u;
            const size_t fixed_vram = stage_vram + scratch_bytes + xq_bytes +
                                      (64u << 20);

            cu_ok(cudaMalloc(&vram_stage, stage_vram), "q4 stage vram");
            cu_ok(cudaHostAlloc(&host_stage, (size_t)stage_slots * stage_stride,
                                cudaHostAllocDefault),
                  "q4 stage host");
            cu_ok(cudaMalloc(&d_scratch, scratch_bytes), "q4 exp scratch");
            cu_ok(cudaMalloc(&d_xq, xq_bytes), "q4 exp xq");
            cu_ok(cudaStreamCreateWithFlags(&copy_stream,
                                            cudaStreamNonBlocking),
                  "q4 copy stream");
            for (int b = 0; b < 3; ++b)
            {
                if (b < 2)
                {
                    cu_ok(cudaEventCreateWithFlags(&copy_done[b],
                                                   cudaEventDisableTiming),
                          "q4 copy event");
                    cu_ok(cudaEventCreateWithFlags(&comp_done[b],
                                                   cudaEventDisableTiming),
                          "q4 comp event");
                }
                cu_ok(cudaMalloc(&d_grp_ptr[b],
                                 cap_groups * sizeof(unsigned long long)),
                      "q4 d_grp_ptr");
                cu_ok(cudaMalloc(&d_grp_start[b], (cap_groups + 1) * sizeof(i32)),
                      "q4 d_grp_start");
                cu_ok(cudaMalloc(&d_n_groups[b], sizeof(i32)), "q4 d_n_groups");
                cu_ok(cudaMalloc(&d_ent_dst[b], cap_entries * sizeof(i32)),
                      "q4 d_ent_dst");
                cu_ok(cudaMalloc(&d_ent_tok[b], cap_entries * sizeof(i32)),
                      "q4 d_ent_tok");
            }
            const size_t max_waves = (cap_groups + wave_size - 1) / wave_size;
            cu_ok(cudaHostAlloc(&h_hit_ptr,
                                cap_groups * sizeof(unsigned long long),
                                cudaHostAllocDefault),
                  "q4 h_hit_ptr");
            cu_ok(cudaHostAlloc(&h_hit_start, (cap_groups + 1) * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_hit_start");
            cu_ok(cudaHostAlloc(&h_hit_ngrp, sizeof(i32), cudaHostAllocDefault),
                  "q4 h_hit_ngrp");
            cu_ok(cudaHostAlloc(&h_hit_dst, cap_entries * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_hit_dst");
            cu_ok(cudaHostAlloc(&h_hit_tok, cap_entries * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_hit_tok");
            cu_ok(cudaHostAlloc(&h_miss_ptr,
                                cap_groups * sizeof(unsigned long long),
                                cudaHostAllocDefault),
                  "q4 h_miss_ptr");
            cu_ok(cudaHostAlloc(&h_miss_start,
                                (cap_groups + max_waves + 1) * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_miss_start");
            cu_ok(cudaHostAlloc(&h_miss_ngrp, (max_waves + 1) * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_miss_ngrp");
            cu_ok(cudaHostAlloc(&h_miss_dst, cap_entries * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_miss_dst");
            cu_ok(cudaHostAlloc(&h_miss_tok, cap_entries * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_miss_tok");
            cu_ok(cudaHostAlloc(&h_ids, cap_entries * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_ids");
            cu_ok(cudaHostAlloc(&h_weights, cap_entries * sizeof(float),
                                cudaHostAllocDefault),
                  "q4 h_weights");
            const size_t max_cpu_ent =
                (size_t)cpu_expert_pool::max_tok * (size_t)n_used;
            cu_ok(cudaHostAlloc(&h_x_in,
                                (size_t)cpu_expert_pool::max_tok * n_embd *
                                    sizeof(float),
                                cudaHostAllocDefault),
                  "q4 h_x_in");
            cu_ok(cudaHostAlloc(&h_cpu_out,
                                max_cpu_ent * n_embd * sizeof(float),
                                cudaHostAllocDefault),
                  "q4 h_cpu_out");
            cu_ok(cudaHostAlloc(&h_cpu_dst, max_cpu_ent * sizeof(i32),
                                cudaHostAllocDefault),
                  "q4 h_cpu_dst");
            cu_ok(cudaMalloc(&d_cpu_out, max_cpu_ent * n_embd * sizeof(float)),
                  "q4 d_cpu_out");
            cu_ok(cudaMalloc(&d_cpu_dst, max_cpu_ent * sizeof(i32)),
                  "q4 d_cpu_dst");

            size_t avail_vram =
                vram_budget > fixed_vram ? vram_budget - fixed_vram : 0;
            vram_bytes = stage_vram + scratch_bytes + xq_bytes;
            vram_slots_total = 0;

            const bool use_vmm = elastic_t::supported();
            for (int li = 0; li < n_layers; ++li)
            {
                auto &l = layers[li];
                const float pr = li < (int)layer_priority.size()
                                     ? layer_priority[li]
                                     : 1.0f;
                const double share =
                    (pr > 0.0f && total_prio_bytes > 0.0)
                        ? ((double)pr *
                           (double)((size_t)n_expert * l.lay.bytes)) /
                              total_prio_bytes
                        : 0.0;
                size_t layer_budget = (size_t)((double)avail_vram * share);
                int cap = pr > 0.0f
                              ? (int)std::min<size_t>((size_t)n_expert,
                                                      layer_budget / l.lay.bytes)
                              : 0;
                if (cap > 0)
                {
                    const size_t need_b = (size_t)cap * l.lay.bytes;
                    if (use_vmm)
                    {
                        const size_t chunk_b = 4u << 20;
                        l.vram_map.reserve(need_b, chunk_b);
                        if (l.vram_map.resize(need_b))
                        {
                            l.vram_arena = l.vram_map.base;
                            l.vram_elastic = true;
                        }
                        else
                        {
                            cap = (int)(l.vram_map.mapped / l.lay.bytes);
                            if (cap > 0)
                            {
                                l.vram_arena = l.vram_map.base;
                                l.vram_elastic = true;
                            }
                            else
                                l.vram_map.release();
                        }
                    }
                    else if (cudaMalloc(&l.vram_arena, need_b) != cudaSuccess)
                    {
                        cudaGetLastError();
                        cap = 0;
                    }
                }
                l.vram_cap = cap;
                l.vram_held.assign(cap, -1);
                vram_bytes += l.vram_elastic ? l.vram_map.mapped
                                             : (size_t)cap * l.lay.bytes;
                vram_slots_total += (size_t)cap;
            }

            int stg_idx = 0;
            for (int li = 0; li < n_layers; ++li)
            {
                auto &l = layers[li];
                for (int e = 0; e < l.vram_cap; ++e)
                {
                    const int slot_s = stg_idx & 1;
                    if (stg_idx >= 2)
                        cu_ok(cudaEventSynchronize(copy_done[slot_s]),
                              "q4 preload sync");
                    u8 *hb = host_stage + (size_t)slot_s * stage_stride;
                    pack_expert_blob(l.lay, l.raw_gate, l.raw_up, l.raw_down, e,
                                     hb);
                    cu_ok(cudaMemcpyAsync(
                              l.vram_arena + (size_t)e * l.lay.bytes, hb,
                              l.lay.bytes, cudaMemcpyHostToDevice,
                              compute_stream),
                          "q4 preload vram expert");
                    cu_ok(cudaEventRecord(copy_done[slot_s], compute_stream),
                          "q4 preload rec");
                    ++stg_idx;
                    l.vram_slot_of[e] = e;
                    l.vram_held[e] = e;
                }
            }
            if (stg_idx > 0)
                cu_ok(cudaStreamSynchronize(compute_stream),
                      "q4 preload finish");

            const host_mem_info hm = query_host_mem();
            const bool low_ram =
                hm.total_phys > 0 && hm.total_phys <= (24ull << 30);
#ifdef _WIN32
            const u64 safety_headroom =
                hm.total_phys > 0
                    ? std::min<u64>(6ull << 30,
                                    std::max<u64>(2560ull << 20,
                                                  hm.total_phys / 4))
                    : (6ull << 30);
#else
            const u64 safety_headroom =
                hm.total_phys > 0
                    ? std::min<u64>(4ull << 30,
                                    std::max<u64>(1536ull << 20,
                                                  hm.total_phys / 5))
                    : (4ull << 30);
#endif
            u64 ram_budget =
                hm.avail_phys > safety_headroom + (512ull << 20)
                    ? hm.avail_phys - safety_headroom
                    : 0;
            if (hm.avail_commit > 0 && hm.avail_commit < ram_budget + (1ull << 30))
                ram_budget = hm.avail_commit > (1ull << 30)
                                 ? hm.avail_commit - (1ull << 30)
                                 : 0;
            if (ram_budget_cap > 0)
                ram_budget = std::min<u64>(ram_budget, (u64)ram_budget_cap);

            u64 pinned_budget = ram_budget;
            if (hm.wddm_budget != ~u64{0})
            {
                const u64 wddm_left =
                    hm.wddm_budget > hm.wddm_usage
                        ? hm.wddm_budget - hm.wddm_usage
                        : 0;
                const u64 wddm_safe =
                    wddm_left > (1ull << 30) ? wddm_left - (1ull << 30) : 0;
                pinned_budget = std::min(pinned_budget, wddm_safe);
            }
            if (low_ram)
                pinned_budget =
                    std::min<u64>(pinned_budget,
                                  std::min<u64>(ram_budget / 2, 3ull << 30));

            const size_t chunk_bytes = low_ram ? (128u << 20) : (256u << 20);
            u8 *cur_slab = nullptr;
            size_t cur_off = 0, cur_cap = 0;
            bool cur_is_pinned = false;
            ram_bytes = 0;
            pinned_ram_bytes = 0;
            ram_experts_total = 0;
            mmap_experts_total = 0;

            auto alloc_ram_slot = [&](size_t need, bool &out_pinned) -> u8 *
            {
                if (cur_slab && cur_off + need <= cur_cap)
                {
                    u8 *p = cur_slab + cur_off;
                    cur_off += need;
                    out_pinned = cur_is_pinned;
                    return p;
                }
                if (ram_bytes + need > ram_budget)
                    return nullptr;
                const size_t ask = std::min<size_t>(
                    chunk_bytes, (size_t)(ram_budget - ram_bytes));
                if (ask < need)
                    return nullptr;
                void *mem = nullptr;
                bool is_pin = false;
                if (pinned_ram_bytes + ask <= pinned_budget &&
                    cudaHostAlloc(&mem, ask, cudaHostAllocDefault) ==
                        cudaSuccess)
                {
                    is_pin = true;
                    pinned_ram_bytes += ask;
                }
                else
                {
                    cudaGetLastError();
#ifdef _WIN32
                    mem = VirtualAlloc(nullptr, ask, MEM_RESERVE | MEM_COMMIT,
                                       PAGE_READWRITE);
#else
                    if (posix_memalign(&mem, 4096, ask) != 0)
                        mem = nullptr;
#endif
                    if (!mem)
                        return nullptr;
                }
                cur_slab = static_cast<u8 *>(mem);
                cur_cap = ask;
                cur_off = need;
                cur_is_pinned = is_pin;
                out_pinned = is_pin;
                ram_slabs.push_back({cur_slab, ask, is_pin});
                ram_bytes += ask;
                return cur_slab;
            };

            for (int li = 0; li < n_layers; ++li)
            {
                const float pr = li < (int)layer_priority.size()
                                     ? layer_priority[li]
                                     : 1.0f;
                if (pr <= 0.0f)
                    continue;
                auto &l = layers[li];
                for (int e = l.vram_cap; e < n_expert; ++e)
                {
                    bool is_pin = false;
                    u8 *dst = alloc_ram_slot(l.lay.bytes, is_pin);
                    if (dst)
                    {
                        pack_expert_blob(l.lay, l.raw_gate, l.raw_up,
                                         l.raw_down, e, dst);
                        l.ram_ptr[e] = dst;
                        l.ram_pinned[e] = is_pin ? 1 : 0;
                        ++ram_experts_total;
                    }
                    else
                        ++mmap_experts_total;
                }
            }
            if (!low_ram && mmap_experts_total == 0)
            {
                for (int li = 0; li < n_layers; ++li)
                {
                    const float pr = li < (int)layer_priority.size()
                                         ? layer_priority[li]
                                         : 1.0f;
                    if (pr <= 0.0f)
                        continue;
                    auto &l = layers[li];
                    for (int e = 0; e < l.vram_cap; ++e)
                    {
                        bool is_pin = false;
                        u8 *dst = alloc_ram_slot(l.lay.bytes, is_pin);
                        if (!dst)
                            break;
                        pack_expert_blob(l.lay, l.raw_gate, l.raw_up,
                                         l.raw_down, e, dst);
                        l.ram_ptr[e] = dst;
                        l.ram_pinned[e] = is_pin ? 1 : 0;
                    }
                }
            }
        }

        fn shrink_vram(size_t need_bytes, cudaStream_t stream) -> size_t
        {
            if (need_bytes == 0)
                return 0;
            cu_ok(cudaStreamSynchronize(stream), "q4 shrink sync");
            size_t freed = 0;
            bool progressed = true;
            while (freed < need_bytes && progressed)
            {
                progressed = false;
                for (int li = n_layers - 1; li >= 0 && freed < need_bytes; --li)
                {
                    auto &l = layers[li];
                    if (l.vram_cap <= 0)
                        continue;
                    if (l.vram_elastic && l.vram_map.mapped > 0)
                    {
                        const size_t before = l.vram_map.mapped;
                        const size_t target = before > l.vram_map.chunk
                                                  ? before - l.vram_map.chunk
                                                  : 0;
                        const int new_cap = (int)(target / l.lay.bytes);
                        for (int s = new_cap; s < l.vram_cap; ++s)
                        {
                            const int he = l.vram_held[s];
                            if (he >= 0)
                                l.vram_slot_of[he] = -1;
                        }
                        l.vram_held.resize(new_cap);
                        vram_slots_total -= (size_t)(l.vram_cap - new_cap);
                        l.vram_cap = new_cap;
                        l.vram_map.resize(target);
                        const size_t delta = before - l.vram_map.mapped;
                        vram_bytes -= delta;
                        freed += delta;
                        progressed = true;
                    }
                    else if (!l.vram_elastic && l.vram_arena)
                    {
                        for (int s = 0; s < l.vram_cap; ++s)
                        {
                            const int he = l.vram_held[s];
                            if (he >= 0)
                                l.vram_slot_of[he] = -1;
                        }
                        const size_t delta = (size_t)l.vram_cap * l.lay.bytes;
                        cudaFree(l.vram_arena);
                        l.vram_arena = nullptr;
                        l.vram_held.clear();
                        vram_slots_total -= (size_t)l.vram_cap;
                        l.vram_cap = 0;
                        vram_bytes -= delta;
                        freed += delta;
                        progressed = true;
                    }
                }
            }
            return freed;
        }

        fn dispatch_groups(const layer_expert_src &l, int buf,
                           const unsigned long long *hp, const i32 *hs,
                           const i32 *hng, const i32 *hdst, const i32 *htok,
                           int n_grp, int n_ent, bool use_i8,
                           cudaStream_t stream, float *out) -> void
        {
            if (n_grp <= 0 || n_ent <= 0)
                return;
            cu_ok(cudaMemcpyAsync(d_grp_ptr[buf], hp,
                                  (size_t)n_grp * sizeof(unsigned long long),
                                  cudaMemcpyHostToDevice, stream),
                  "q4 cp grp_ptr");
            cu_ok(cudaMemcpyAsync(d_grp_start[buf], hs,
                                  (size_t)(n_grp + 1) * sizeof(i32),
                                  cudaMemcpyHostToDevice, stream),
                  "q4 cp grp_start");
            cu_ok(cudaMemcpyAsync(d_n_groups[buf], hng, sizeof(i32),
                                  cudaMemcpyHostToDevice, stream),
                  "q4 cp n_groups");
            cu_ok(cudaMemcpyAsync(d_ent_dst[buf], hdst,
                                  (size_t)n_ent * sizeof(i32),
                                  cudaMemcpyHostToDevice, stream),
                  "q4 cp ent_dst");
            cu_ok(cudaMemcpyAsync(d_ent_tok[buf], htok,
                                  (size_t)n_ent * sizeof(i32),
                                  cudaMemcpyHostToDevice, stream),
                  "q4 cp ent_tok");
            if (use_i8 && l.i8_ok)
                litor::kernels::native_expert_i8(
                    l.lay, d_grp_ptr[buf], d_grp_start[buf], d_n_groups[buf],
                    d_ent_dst[buf], d_ent_tok[buf], n_grp, n_ent, d_xq,
                    d_scratch, out, stream);
            else
                litor::kernels::native_expert_grouped(
                    l.lay, d_grp_ptr[buf], d_grp_start[buf], d_n_groups[buf],
                    d_ent_dst[buf], d_ent_tok[buf], n_grp, n_ent, d_xq,
                    d_scratch, out, stream, n_grp);
        }

        fn run_layer(int li, const float *x_in, const i32 *d_ids,
                     float *d_weights, float *out, int n_tokens,
                     bool allow_promote, cudaStream_t stream) -> void
        {
            using clk = std::chrono::steady_clock;
            const auto t_start = prof_on ? clk::now() : clk::time_point{};
            auto &l = layers[li];
            const int n_pairs = n_tokens * n_used;
            const bool use_i8 = n_tokens >= 16 && l.i8_ok;
            const bool use_cpu = n_tokens <= cpu_expert_pool::max_tok &&
                                 cpu.enabled && l.cpu_ok &&
                                 gpu_miss_mode < 900;
            if (use_i8)
                litor::kernels::native_expert_i8_quantize(
                    x_in, n_tokens, n_embd, d_xq, stream);
            else
                litor::kernels::quantize_q8_1_rows(x_in, n_tokens, n_embd, d_xq,
                                                   stream);

            cu_ok(cudaMemcpyAsync(h_ids, d_ids, (size_t)n_pairs * sizeof(i32),
                                  cudaMemcpyDeviceToHost, stream),
                  "q4 d2h ids");
            cu_ok(cudaMemcpyAsync(h_weights, d_weights,
                                  (size_t)n_pairs * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "q4 d2h weights");
            if (use_cpu)
                cu_ok(cudaMemcpyAsync(
                          h_x_in, x_in,
                          (size_t)n_tokens * n_embd * sizeof(float),
                          cudaMemcpyDeviceToHost, stream),
                      "q4 d2h x");
            cu_ok(cudaStreamSynchronize(stream), "q4 route sync");
            const auto t_routed = prof_on ? clk::now() : clk::time_point{};
            if (prof_on)
                prof_route_ms +=
                    std::chrono::duration<double, std::milli>(t_routed - t_start)
                        .count();

            const bool cold_layer_ok =
                li >= cold_first_layer && li < n_layers - cold_last_pad;
            if (n_tokens <= 8 && l.vram_cap > 0 && cold_layer_ok &&
                (cold_min > 0.0f || cold_cap > 0) && cold_mass > 0.0f)
            {
                bool weights_changed = false;
                for (int t = 0; t < n_tokens; ++t)
                {
                    const i32 *ids = h_ids + (size_t)t * n_used;
                    float *wts = h_weights + (size_t)t * n_used;
                    float orig_sum = 0.0f, orig_sq = 0.0f;
                    int order[16];
                    int n_act = 0;
                    for (int i = 0; i < n_used; ++i)
                        if (wts[i] > 0.0f)
                        {
                            orig_sum += wts[i];
                            orig_sq += wts[i] * wts[i];
                            order[n_act++] = i;
                        }
                    for (int a = 0; a < n_act; ++a)
                        for (int b = a + 1; b < n_act; ++b)
                            if (wts[order[b]] > wts[order[a]])
                                std::swap(order[a], order[b]);
                    const float thresh = cold_min * orig_sum;
                    const float max_single = 0.12f * orig_sum;
                    const float max_drop = cold_mass * orig_sum;
                    float kept_sq = 0.0f, dropped_sum = 0.0f;
                    int cold_kept = 0;
                    bool dropped_any = false;
                    for (int r = 0; r < n_act; ++r)
                    {
                        const int i = order[r];
                        const int e = ids[i];
                        const float w = wts[i];
                        const bool hot =
                            e >= 0 && e < n_expert && l.vram_slot_of[e] >= 0;
                        if (hot)
                        {
                            kept_sq += w * w;
                            continue;
                        }
                        if (r < 3)
                        {
                            kept_sq += w * w;
                            ++cold_kept;
                            continue;
                        }
                        const bool small = w < max_single;
                        const bool mass_ok = dropped_sum + w <= max_drop;
                        const bool over_cap =
                            cold_cap > 0 && cold_kept >= cold_cap;
                        const bool weak = cold_min > 0.0f && w < thresh;
                        if (small && mass_ok && (over_cap || weak))
                        {
                            wts[i] = 0.0f;
                            dropped_sum += w;
                            dropped_any = true;
                        }
                        else
                        {
                            kept_sq += w * w;
                            ++cold_kept;
                        }
                    }
                    if (dropped_any && kept_sq > 0.0f && kept_sq < orig_sq)
                    {
                        const float gain = std::sqrt(orig_sq / kept_sq);
                        for (int i = 0; i < n_used; ++i)
                            if (wts[i] > 0.0f)
                                wts[i] *= gain;
                        weights_changed = true;
                    }
                }
                if (weights_changed)
                    cu_ok(cudaMemcpyAsync(d_weights, h_weights,
                                          (size_t)n_pairs * sizeof(float),
                                          cudaMemcpyHostToDevice, stream),
                          "q4 h2d weights");
            }

            ++tick;
            if ((tick & 255u) == 0)
                for (float &h : l.heat)
                    h *= 0.9f;

            auto &e_list = scratch_list;
            auto &e_count = scratch_cnt;
            auto &e_off = scratch_off;
            auto &e_cur = scratch_cur;
            e_list.clear();
            for (int p = 0; p < n_pairs; ++p)
            {
                if (h_weights[p] == 0.0f)
                    continue;
                const int e = h_ids[p];
                if (e < 0 || e >= n_expert)
                    continue;
                if (e_count[e] == 0)
                    e_list.push_back(e);
                ++e_count[e];
            }

            int total_live = 0;
            for (int e : e_list)
            {
                e_off[e] = total_live;
                e_cur[e] = total_live;
                total_live += e_count[e];
                l.heat[e] += (float)e_count[e];
                l.last_tick[e] = tick;
            }
            scratch_dst.resize(total_live);
            scratch_tok.resize(total_live);
            auto &all_dst = scratch_dst;
            auto &all_tok = scratch_tok;
            for (int p = 0; p < n_pairs; ++p)
            {
                if (h_weights[p] == 0.0f)
                    continue;
                const int e = h_ids[p];
                if (e < 0 || e >= n_expert)
                    continue;
                const int pos = e_cur[e]++;
                all_dst[pos] = p;
                all_tok[pos] = p / n_used;
            }

            auto &hits = scratch_hits;
            auto &misses = scratch_misses;
            auto &cpu_misses = scratch_cpu_misses;
            hits.clear();
            misses.clear();
            cpu_misses.clear();
            for (int e : e_list)
            {
                if (l.vram_slot_of[e] >= 0)
                {
                    hits.push_back(e);
                    stat_vram_hits += (u64)e_count[e];
                }
                else if (use_cpu)
                    cpu_misses.push_back(e);
                else
                {
                    misses.push_back(e);
                    if (l.ram_ptr[e])
                        stat_ram_hits += (u64)e_count[e];
                    else
                        stat_mmap_hits += (u64)e_count[e];
                }
            }
            if (!cpu_misses.empty())
            {
                const int m_ram = (int)cpu_misses.size();
                int want_gpu = 0;
                if (gpu_miss_mode >= 0)
                    want_gpu = std::min(m_ram, gpu_miss_mode);
                else if (gpu_miss_pct > 0)
                {
                    want_gpu = (m_ram * gpu_miss_pct + 50) / 100;
                    if (want_gpu == 0 && m_ram >= 2)
                        want_gpu = 1;
                }
                const int min_gpu =
                    std::max(0, m_ram - cpu_expert_pool::max_jobs);
                want_gpu = std::clamp(want_gpu, min_gpu, m_ram);
                if (want_gpu > 0)
                {
                    auto gpu_score = [&](int e) -> int
                    {
                        int sc = e_count[e] >= 2 ? 1000 * e_count[e] : 0;
                        if (l.ram_ptr[e] && l.ram_pinned[e])
                            sc += 200;
                        if (allow_promote && l.vram_cap > 0 &&
                            l.heat[e] >= 2.0f)
                            sc += 100;
                        sc += (int)(l.heat[e] * 4.0f);
                        return sc;
                    };
                    if (want_gpu < m_ram)
                        std::partial_sort(
                            cpu_misses.begin(),
                            cpu_misses.begin() + want_gpu, cpu_misses.end(),
                            [&](int a, int b)
                            { return gpu_score(a) > gpu_score(b); });
                    for (int k = 0; k < want_gpu; ++k)
                    {
                        const int e = cpu_misses[k];
                        misses.push_back(e);
                        if (l.ram_ptr[e])
                            stat_ram_hits += (u64)e_count[e];
                        else
                            stat_mmap_hits += (u64)e_count[e];
                    }
                    cpu_misses.erase(cpu_misses.begin(),
                                     cpu_misses.begin() + want_gpu);
                }
                for (int e : cpu_misses)
                    stat_cpu_hits += (u64)e_count[e];
            }

            const auto t_hits0 = prof_on ? clk::now() : clk::time_point{};
            if (!hits.empty())
            {
                int ent = 0;
                for (size_t g = 0; g < hits.size(); ++g)
                {
                    const int e = hits[g];
                    const int slot = l.vram_slot_of[e];
                    h_hit_ptr[g] = (unsigned long long)(uintptr_t)(
                        l.vram_arena + (size_t)slot * l.lay.bytes);
                    h_hit_start[g] = ent;
                    const int cnt = e_count[e], base = e_off[e];
                    std::memcpy(h_hit_dst + ent, all_dst.data() + base,
                                (size_t)cnt * sizeof(i32));
                    std::memcpy(h_hit_tok + ent, all_tok.data() + base,
                                (size_t)cnt * sizeof(i32));
                    ent += cnt;
                }
                h_hit_start[hits.size()] = ent;
                *h_hit_ngrp = (i32)hits.size();
                dispatch_groups(l, 2, h_hit_ptr, h_hit_start, h_hit_ngrp,
                                h_hit_dst, h_hit_tok, (int)hits.size(), ent,
                                use_i8, stream, out);
            }

            int cpu_ent = 0;
            if (!cpu_misses.empty())
            {
                const int nj = (int)cpu_misses.size();
                const size_t g_bytes = l.lay.up_off;
                const size_t d_bytes = (size_t)l.lay.n_embd * l.lay.d_row;
                for (int j = 0; j < nj; ++j)
                {
                    const int e = cpu_misses[j];
                    auto &jb = cpu.jobs[j];
                    if (const u8 *b = l.ram_ptr[e])
                    {
                        jb.w_gate = b;
                        jb.w_up = b + l.lay.up_off;
                        jb.w_down = b + l.lay.down_off;
                    }
                    else
                    {
                        if (l.raw_up)
                        {
                            jb.w_gate = l.raw_gate + (size_t)e * g_bytes;
                            jb.w_up = l.raw_up + (size_t)e * g_bytes;
                        }
                        else
                        {
                            jb.w_gate = l.raw_gate + (size_t)e * (2 * g_bytes);
                            jb.w_up = jb.w_gate + g_bytes;
                        }
                        jb.w_down = l.raw_down + (size_t)e * d_bytes;
                    }
                    const int cnt = e_count[e], base = e_off[e];
                    jb.nt = cnt;
                    for (int k = 0; k < cnt; ++k)
                    {
                        jb.tok_idx[k] = all_tok[base + k];
                        jb.out_slot[k] = cpu_ent;
                        h_cpu_dst[cpu_ent] = all_dst[base + k];
                        ++cpu_ent;
                    }
                }
                cpu.begin(l.lay.gu_type, l.lay.d_type, l.lay.gu_row,
                          l.lay.d_row, h_x_in, n_tokens, nj, h_cpu_out);
            }

            auto stage_wave = [&](int buf, size_t m0, size_t mn)
            {
                bool synced = false;
                for (size_t k = 0; k < mn; ++k)
                {
                    const int e = misses[m0 + k];
                    u8 *dst = vram_stage +
                              (size_t)(buf * wave_size + (int)k) * stage_stride;
                    const u8 *src = l.ram_ptr[e];
                    if (!src || !l.ram_pinned[e])
                    {
                        if (!synced)
                        {
                            cu_ok(cudaEventSynchronize(copy_done[buf]),
                                  "q4 host stage sync");
                            synced = true;
                        }
                        u8 *tmp =
                            host_stage +
                            (size_t)(buf * wave_size + (int)k) * stage_stride;
                        if (src)
                            std::memcpy(tmp, src, l.lay.bytes);
                        else
                            pack_expert_blob(l.lay, l.raw_gate, l.raw_up,
                                             l.raw_down, e, tmp);
                        src = tmp;
                    }
                    cu_ok(cudaMemcpyAsync(dst, src, l.lay.bytes,
                                          cudaMemcpyHostToDevice, copy_stream),
                          "q4 dma expert");
                }
                cu_ok(cudaEventRecord(copy_done[buf], copy_stream),
                      "q4 copy rec");
            };

            const size_t first_wave =
                std::min<size_t>((size_t)wave_size, misses.size());
            if (first_wave > 0)
                stage_wave(0, 0, first_wave);

            if (prof_on)
            {
                cu_ok(cudaStreamSynchronize(stream), "q4 prof hits");
                prof_hits_ms += std::chrono::duration<double, std::milli>(
                                    clk::now() - t_hits0)
                                    .count();
            }

            const auto t_miss0 = prof_on ? clk::now() : clk::time_point{};
            if (!misses.empty())
            {
                size_t miss_start_off = 0;
                size_t miss_ent_off = 0;
                for (size_t w0 = 0, wi = 0; w0 < misses.size();
                     w0 += wave_size, ++wi)
                {
                    const int buf = (int)(wi & 1u);
                    const size_t wn =
                        std::min<size_t>((size_t)wave_size, misses.size() - w0);
                    const size_t next_w0 = w0 + wn;
                    const size_t next_wn =
                        next_w0 < misses.size()
                            ? std::min<size_t>((size_t)wave_size,
                                               misses.size() - next_w0)
                            : 0;
                    if (next_wn > 0)
                    {
                        if (wi >= 1)
                            cu_ok(cudaStreamWaitEvent(copy_stream,
                                                      comp_done[buf ^ 1], 0),
                                  "q4 wait comp");
                        stage_wave(buf ^ 1, next_w0, next_wn);
                    }

                    cu_ok(cudaStreamWaitEvent(stream, copy_done[buf], 0),
                          "q4 wait copy");
                    unsigned long long *hp = h_miss_ptr + w0;
                    i32 *hs = h_miss_start + miss_start_off;
                    i32 *hng = h_miss_ngrp + wi;
                    i32 *hdst = h_miss_dst + miss_ent_off;
                    i32 *htok = h_miss_tok + miss_ent_off;
                    int ent = 0;
                    for (size_t k = 0; k < wn; ++k)
                    {
                        const int e = misses[w0 + k];
                        hp[k] = (unsigned long long)(uintptr_t)(
                            vram_stage +
                            (size_t)(buf * wave_size + (int)k) * stage_stride);
                        hs[k] = ent;
                        const int cnt = e_count[e], base = e_off[e];
                        std::memcpy(hdst + ent, all_dst.data() + base,
                                    (size_t)cnt * sizeof(i32));
                        std::memcpy(htok + ent, all_tok.data() + base,
                                    (size_t)cnt * sizeof(i32));
                        ent += cnt;
                    }
                    hs[wn] = ent;
                    *hng = (i32)wn;
                    miss_start_off += wn + 1;
                    miss_ent_off += (size_t)ent;
                    dispatch_groups(l, buf, hp, hs, hng, hdst, htok, (int)wn,
                                    ent, use_i8, stream, out);

                    if (allow_promote && l.vram_cap > 0)
                    {
                        for (size_t k = 0; k < wn; ++k)
                        {
                            const int e = misses[w0 + k];
                            if (l.heat[e] < 2.0f)
                                continue;
                            int victim = -1;
                            float min_h = l.heat[e];
                            for (int s = 0; s < l.vram_cap; ++s)
                            {
                                const int he = l.vram_held[s];
                                if (he < 0)
                                {
                                    victim = s;
                                    break;
                                }
                                if (l.last_tick[he] == tick)
                                    continue;
                                if (l.heat[he] < min_h)
                                {
                                    min_h = l.heat[he];
                                    victim = s;
                                }
                            }
                            if (victim >= 0)
                            {
                                const int old_e = l.vram_held[victim];
                                if (old_e >= 0)
                                    l.vram_slot_of[old_e] = -1;
                                const u8 *src_stage =
                                    vram_stage +
                                    (size_t)(buf * wave_size + (int)k) *
                                        stage_stride;
                                cu_ok(cudaMemcpyAsync(
                                          l.vram_arena +
                                              (size_t)victim * l.lay.bytes,
                                          src_stage, l.lay.bytes,
                                          cudaMemcpyDeviceToDevice, stream),
                                      "q4 promote d2d");
                                l.vram_held[victim] = e;
                                l.vram_slot_of[e] = victim;
                                ++stat_promotions;
                            }
                        }
                    }
                    cu_ok(cudaEventRecord(comp_done[buf], stream),
                          "q4 comp rec");
                }
            }

            if (cpu_ent > 0)
            {
                cpu.finish();
                cu_ok(cudaMemcpyAsync(
                          d_cpu_out, h_cpu_out,
                          (size_t)cpu_ent * n_embd * sizeof(float),
                          cudaMemcpyHostToDevice, stream),
                      "q4 h2d cpu out");
                cu_ok(cudaMemcpyAsync(d_cpu_dst, h_cpu_dst,
                                      (size_t)cpu_ent * sizeof(i32),
                                      cudaMemcpyHostToDevice, stream),
                      "q4 h2d cpu dst");
                litor::kernels::q4_scatter_rows(d_cpu_out, d_cpu_dst, out,
                                                cpu_ent, n_embd, stream);
            }

            for (int e : e_list)
                e_count[e] = 0;
            if (prof_on)
            {
                cu_ok(cudaStreamSynchronize(stream), "q4 prof miss");
                prof_miss_ms += std::chrono::duration<double, std::milli>(
                                    clk::now() - t_miss0)
                                    .count();
            }
        }
    };

}
