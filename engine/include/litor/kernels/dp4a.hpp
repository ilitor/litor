#pragma once

#include <cstdint>
#if defined(LITOR_HIP_GFX906)
#include <cuda_runtime.h>
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
__device__ __forceinline__ int litor_dp4a(const int a, const int b, const int c)
{
    int r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"

        : "+&r"(r) : "r"(a), "r"(b));
    return r;
}
#define LITOR_DP4A(a, b, c) litor_dp4a((a), (b), (c))
#else
#define LITOR_DP4A(a, b, c) __dp4a((a), (b), (c))
#endif

__device__ __forceinline__ void litor_spin_pause()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700

#else
    __nanosleep(100);
#endif
}
