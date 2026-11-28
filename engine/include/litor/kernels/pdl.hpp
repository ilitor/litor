#pragma once

#include <cuda_runtime.h>

#include "litor/core/dispatch_stats.hpp"

#include <utility>

namespace litor::kernels
{

    inline bool &pdl_scope()
    {
        static thread_local bool on = false;
        return on;
    }

    inline bool pdl_supported()
    {
        return false;
    }

#if (defined(__CUDACC__) || defined(__HIPCC__))

#if defined(__HIPCC__)
#define LITOR_PDL_RESTRICT __restrict__
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define LITOR_PDL_RESTRICT __restrict__
#else
#define LITOR_PDL_RESTRICT
#endif

#if defined(__HIPCC__)
    inline constexpr bool kPdlPrefetch = false;
#else
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    inline constexpr bool kPdlPrefetch = false;
#else
    inline constexpr bool kPdlPrefetch = true;
#endif

    inline bool pdl_launch_ok(const void *, cudaStream_t)
    {
        return false;
    }
#endif

    __device__ __forceinline__ void pdl_wait()
    {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }

    __device__ __forceinline__ void pdl_trigger()
    {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
    }

    template <typename... KArgs, typename... Args>
    inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                           Args &&...args)
    {
#if !defined(__HIPCC__)

        if (pdl_scope() && pdl_launch_ok((const void *)kernel, stream))
        {
            litor::dispatch::note("pdl: launch with a programmatic edge");
            cudaLaunchConfig_t cfg = {};
            cfg.gridDim = grid;
            cfg.blockDim = block;
            cfg.dynamicSmemBytes = smem;
            cfg.stream = stream;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            (void)cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
            return;
        }
        if (pdl_scope())
            litor::dispatch::note("pdl: ordinary launch inside a PDL window (kernel not sm_90 code, or a predecessor is not a kernel)");
#endif
        kernel << < grid, block, smem, stream >>> (std::forward<Args>(args)...);
    }

#endif

}
