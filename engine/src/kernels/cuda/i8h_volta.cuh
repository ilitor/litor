#pragma once

constexpr int I8H_BM = 64;
constexpr int I8H_LDH = 136;
constexpr int I8H_RS = 16;

__host__ __device__ constexpr bool i8h_type(int t) { return !i8_min_type(t) && (i8_gu_type(t) || i8_d_type(t)); }

template <int T>
struct I8HSmem {
    static constexpr int GW = i8_gg_type(T) ? 0 : (i8_grid_words(T) + 3) / 4 * 4;
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    static constexpr int SZ_W = 64 * I8H_LDH / 2, SZ_A = I8H_BM * I8H_LDH / 2;
    static constexpr int SZ_R = 64 * I8H_RS, SZ_D = I8H_BM * 4;
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + SZ_W, o_r = o_a + SZ_A, o_d = o_r + SZ_R, o_src = o_d + SZ_D,
                         total = (o_src + I8H_BM + 3) / 4 * 4;
    static constexpr size_t bytes = (size_t) total * 4;
};

__device__ __forceinline__ uint2 i8h_cvt4(uint32_t w) {
    const uint32_t c = w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140), hi = __byte_perm(c, 0x64646464u, 0x7362);
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const __half2 l = __hsub2(*(const __half2*) &lo, m), h = __hsub2(*(const __half2*) &hi, m);
    return make_uint2(*(const uint32_t*) &l, *(const uint32_t*) &h);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void i8h_mma(float (&d)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

template <int T, bool GU>
__global__ void __launch_bounds__(I8_NT, 2)
i8h_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
           const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A,
           block_q8_1* __restrict__ hq, float* __restrict__ out, NativeExpertLayout L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    using SM = I8HSmem<T>;
    extern __shared__ uint4 i8_dyn[];
    uint32_t* const smem = (uint32_t*) i8_dyn;
    uint32_t* const s_grid = smem;
    uint32_t* const s_sg = smem + SM::o_sg;
    __half* const s_w = (__half*) (smem + SM::o_w);
    __half* const s_a = (__half*) (smem + SM::o_a);
    uint32_t* const s_r = smem + SM::o_r;
    float* const s_ad = (float*) (smem + SM::o_d);
    int* const s_src = (int*) (smem + SM::o_src);
    const uint32_t* const grid_rd = i8_gg_type(T) ? i8_grid_src<T>() : s_grid;

    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * I8H_BM;
    const int e_hi = min(grp_start[g + 1], e_lo + I8H_BM);
    const int nv = e_hi - e_lo;
    I8P blob = i8_uniform(I8_GPTR(grp_ptr[g]));
    const int tid = threadIdx.x;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = K / I8_KS;
    const size_t wrb = GU ? L.gu_row : L.d_row;

    if constexpr (i8_grid_words(T) > 4 && !i8_gg_type(T)) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < i8_grid_words(T); i += I8_NT) s_grid[i] = src[i];
    }
    if constexpr (i8_sign_type(T)) {
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (!i8_raw_sign_type(T)) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    if (tid < I8H_BM) s_src[tid] = (e_lo + tid < e_hi) ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    __syncthreads();

    const int wr = tid >> 2, wp = tid & 3;
    uint32_t row_off;
    if constexpr (GU) row_off = (uint32_t) ((wr >= 32 ? L.up_off : (size_t) 0) + (size_t) (blockIdx.y * 32 + (wr & 31)) * wrb);
    else row_off = (uint32_t) (L.down_off + (size_t) (blockIdx.y * 64 + wr) * wrb);
    const I8Off woff = i8_offs<T>(row_off, wp);
    I8P const abase = I8_GPTR(A);
    uint32_t a_vo;
    {
        const int src = s_src[tid >> 2];
        a_vo = (uint32_t) ((size_t) (src >= 0 ? src : 0) * (size_t) ((K / 32) * 36) + (size_t) (tid & 3) * 36);
    }
    auto store_w = [&](int st, const uint32_t (&r)[I8NR<T>]) {
        uint32_t q[8], w[I8NW<T>];
        int m0, m1;
        float base, minv = 0.0f;
        const int ibs = (st * 4 + wp) & 7;
        i8_pack<T>(r, ibs, w);
        i8_convert<T>(w, grid_rd, (const uint2*) s_sg, kv, q, m0, m1, base, ibs, &minv);
        uint2* dst = (uint2*) (s_w + wr * I8H_LDH + wp * 32);
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = i8h_cvt4(q[k]);
        *(uint4*) (s_r + wr * I8H_RS + wp * 4) = make_uint4((uint32_t) m0, (uint32_t) m1, __float_as_uint(base), 0u);
    };
    auto store_a = [&](const uint32_t (&ar)[9]) {
        uint2* d = (uint2*) (s_a + (tid >> 2) * I8H_LDH + (tid & 3) * 32);
#pragma unroll
        for (int k = 0; k < 8; ++k) d[k] = i8h_cvt4(ar[1 + k]);
        s_ad[tid] = __uint_as_float(ar[0]);
    };

    const int lane = tid & 31, warp = tid >> 5;
    const int qp = (lane & 15) >> 2, tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3, hh = lane >> 4;
    const int r0 = 16 * (warp & 3) + 8 * (qp & 1);
    const int c0 = 32 * (warp >> 2) + 8 * (qp >> 1);
    const __half* const a_row = s_w + (r0 + tl) * I8H_LDH;
    const __half* const b_col0 = s_a + (c0 + tl) * I8H_LDH;
    const __half* const b_col1 = b_col0 + 16 * I8H_LDH;
    float acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;

    uint32_t wraw[I8NR<T>], ar[9];
    i8_load<T>(blob, woff, 0, wraw);
    {
        I8P p = abase + a_vo;
#pragma unroll
        for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
    }
    store_w(0, wraw);
    store_a(ar);
    __syncthreads();
    for (int st = 0; st < ns; ++st) {
        if (st + 1 < ns) {
            i8_load<T>(blob, woff, st + 1, wraw);
            I8P p = abase + (size_t) (st + 1) * 144 + a_vo;
#pragma unroll
            for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
        }
#pragma unroll 1
        for (int blk = 0; blk < 4; ++blk) {
            float p0[2][8], p1[2][8];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) { p0[j][i] = 0.0f; p1[j][i] = 0.0f; }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int k = 32 * blk + 4 * kk;
                const uint2 a = *(const uint2*) (a_row + k);
                const uint2 b0 = *(const uint2*) (b_col0 + k), b1 = *(const uint2*) (b_col1 + k);
                if (i8_two_scales(T) && kk >= 4) { i8h_mma(p1[0], a, b0); i8h_mma(p1[1], a, b1); }
                else { i8h_mma(p0[0], a, b0); i8h_mma(p0[1], a, b1); }
            }

            float axv[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) axv[j][cc] = s_ad[(c0 + 16 * j + ((cc & 2) << 1) + (gg & 2) + (cc & 1)) * 4 + blk];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = r0 + (gg & 1) + 2 * rr + 4 * hh;
                const uint4 rc = *(const uint4*) (s_r + row * I8H_RS + blk * 4);
                const float base = __uint_as_float(rc.z);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        const int i = (cc & 1) | (rr << 1) | ((cc & 2) << 1);
                        const float ax = axv[j][cc];
                        float t;
                        if constexpr (i8_two_scales(T)) t = p1[j][i] * (float) (int) rc.y + p0[j][i] * (float) (int) rc.x;
                        else if constexpr (i8_unit_scale(T)) t = p0[j][i];
                        else t = p0[j][i] * (float) (int) rc.x;
                        acc[j][i] = fmaf(t, base * ax, acc[j][i]);
                    }
            }
        }
        if (st + 1 < ns) {
            __syncthreads();
            store_w(st + 1, wraw);
            store_a(ar);
        }
        __syncthreads();
    }

    if constexpr (GU) {

        float* const F = (float*) s_w;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = r0 + (gg & 1) + (i & 2) + 4 * hh, col = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                F[row * 65 + col] = acc[j][i];
            }
        __syncthreads();
        const int nb = (int) (L.n_ff / 32);
        for (int e8 = 0; e8 < 8; ++e8) {
            const int el = 8 * warp + e8;
            if (el >= nv) break;
            const float gv = F[lane * 65 + el], uv = F[(32 + lane) * 65 + el];
            const float h = (gv / (1.0f + __expf(-gv))) * uv;
            float amax = fabsf(h);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d_inv = 127.0f / amax;
            block_q8_1* hb = hq + (size_t) (e_lo + el) * nb + blockIdx.y;
            hb->qs[lane] = i8_code(h, d_inv, amax);
            if (lane == 0) i8_put_scale(hb, amax, d_inv);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = r0 + (gg & 1) + (i & 2) + 4 * hh, col = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                if (col < nv) out[(size_t) ent_idx[e_lo + col] * L.n_embd + (size_t) blockIdx.y * 64 + row] = acc[j][i];
            }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) tile_off; (void) ent_idx; (void) A; (void) hq; (void) out; (void) L;
    __trap();
#endif
}
