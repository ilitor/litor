#pragma once

#include "litor/kernels/inkling.h"

namespace litor::kernels
{

    struct ink_residual_in
    {
        float4 w;
        float s0, s1, s2, x;
    };

    __device__ __forceinline__ fn ink_residual_load(const ink_residual &r, int c,
                                                    int n, int p0)
        -> ink_residual_in
    {
        auto before = [&](int back)
        {
            return p0 >= back ? r.ring[(size_t)((p0 - back) % ink_conv_ring) * n + c] : 0.0f;
        };
        ink_residual_in o;
        o.w = ((const float4 *)r.w)[c];
        o.s0 = before(3);
        o.s1 = before(2);
        o.s2 = before(1);
        o.x = r.x[c];
        return o;
    }

    __device__ __forceinline__ fn ink_residual_store(const ink_residual &r,
                                                     const ink_residual_in &o,
                                                     float xt, int c, int n, int p0)
        -> void
    {
        const float conv = o.w.x * o.s0 + o.w.y * o.s1 + o.w.z * o.s2 + o.w.w * xt;

        const float v = __fmul_rn(xt + conv, 1.0f / sqrtf(4.0f + 1.0f));
        r.ring[(size_t)(p0 % ink_conv_ring) * n + c] = xt;
        if (r.keep)
        {
            r.keep[c] = o.x;
            r.x[c] = v;
        }
        else
        {
            r.x[c] = o.x + v;
        }
    }

}
