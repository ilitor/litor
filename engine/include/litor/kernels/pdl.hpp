#pragma once

#include <cuda_runtime.h>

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
#endif
        kernel << < grid, block, smem, stream >>> (std::forward<Args>(args)...);
    }

#endif

}
