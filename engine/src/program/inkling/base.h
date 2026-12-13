#pragma once

#include "litor/artifact/gguf_reader.hpp"
#include "litor/core/graph.hpp"
#include "litor/kernels/dense.hpp"
#include "litor/kernels/dequant_bf16.hpp"
#include "litor/kernels/elementwise.hpp"
#include "litor/kernels/iq_kernels.hpp"
#include "litor/kernels/native_mmvq.hpp"
#include "litor/kernels/sampler.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#ifdef LITOR_INK_VMM
#include <cuda.h>
#endif

#include "litor/kernels/inkling.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace litor;
    using namespace litor::kernels;

    cx int max_window = 2048;
    cx int logit_rows = 16;

    cx int attn_tokens = 16;

    cx int dense_cols = 4, native_cols = 8;

    cx int cache_floor = 4;
    cx int modules = 4;
    cx float mix_eps = 1e-6f;

    cx size_t cache_reserve = (size_t)512 << 20;

    cx float heat_decay = 0.98f;

    cx int slot_turns = 4;

    cx int log_tokens = 16;
    cx int pull_row = 1 + ink_spares;

    cx size_t kv_chunk = (size_t)8 << 20;

    cx size_t arena_chunk = (size_t)4 << 20;

    cx size_t elastic_reserve_default = (size_t)192 << 20;
    size_t g_elastic_reserve = elastic_reserve_default;
    long long g_vram_reserve_mib = -1;

    cx size_t elastic_back = (size_t)512 << 20;

    cx int elastic_ctx = 16384;

    cx int history_max = 1024;

    fn cuda_ok(cudaError_t e, const std::string &what) -> void
    {
        if (e != cudaSuccess)
            throw std::runtime_error(what + ": " + cudaGetErrorString(e));
    }

    fn ink_device_cc() -> int
    {
        static const int cc = []
        {
            cudaDeviceProp prop{};
            return cudaGetDeviceProperties(&prop, 0) == cudaSuccess
                       ? prop.major * 10 + prop.minor
                       : 0;
        }();
        return cc;
    }

    fn ink_dense_mmq_on() -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_DMMQ");
            const int cc = ink_device_cc();
            return (cc >= 80 || (cc >= 61 && cc < 70)) && v && *v == '1';
        }();
        return on;
    }

    template <class elem>
    fn device_zeros(size_t count) -> elem *
    {
        void *p = nullptr;
        cuda_ok(cudaMalloc(&p, count * sizeof(elem)), "cudaMalloc");
        cuda_ok(cudaMemset(p, 0, count * sizeof(elem)), "cudaMemset");
        return static_cast<elem *>(p);
    }

    template <class elem>
    fn mapped(size_t count, elem **device, unsigned flags = cudaHostAllocMapped)
        -> elem *
    {
        void *p = nullptr;
        cuda_ok(cudaHostAlloc(&p, count * sizeof(elem), flags), "cudaHostAlloc");
        std::memset(p, 0, count * sizeof(elem));
        cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void **>(device), p, 0),
                "cudaHostGetDevicePointer");
        return static_cast<elem *>(p);
    }

    template <class elem>
    fn pinned(size_t count) -> elem *
    {
        void *p = nullptr;
        cuda_ok(cudaHostAlloc(&p, count * sizeof(elem), cudaHostAllocDefault),
                "cudaHostAlloc");
        std::memset(p, 0, count * sizeof(elem));
        return static_cast<elem *>(p);
    }
}
