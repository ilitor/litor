#pragma once

#include <cuda_runtime.h>

namespace litor::kernels {

__device__ __forceinline__ float swilu_legacy(float g, float u) {
    const double x = (double) g;
    return (float) (x / (1.0 + exp(-x))) * u;
}

__device__ __forceinline__ float swilu_fast(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

__device__ __forceinline__ float swilu_native(float g, float u) {
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}

}
