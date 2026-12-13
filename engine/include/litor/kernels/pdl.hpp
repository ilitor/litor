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

#define LITOR_PDL_RESTRICT __restrict__

    inline constexpr bool kPdlPrefetch = false;

#if !defined(__HIPCC__)
    inline bool pdl_launch_ok(const void *, cudaStream_t)
    {
        return false;
    }
#endif

    __device__ __forceinline__ void pdl_wait()
    {
    }

    __device__ __forceinline__ void pdl_trigger()
    {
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
