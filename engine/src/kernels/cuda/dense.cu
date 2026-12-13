#include "litor/kernels/dense.hpp"
#include "litor/kernels/iq_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace litor::kernels {
namespace {

constexpr int HD = DENSE_HEAD_DIM;
constexpr int CHUNK = DENSE_ATTN_CHUNK;
constexpr int GROUP = DENSE_MAX_GROUP;
constexpr int WARPS = HD / 32;
constexpr int PART = HD + 2;
constexpr int QK = 256;
constexpr int GEMV_WARPS = 4;
constexpr int GDN_S = 128;
constexpr int Q2_K = 10, Q4_K = 12, Q6_K = 14;

struct BlockQ4K {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct BlockQ2K {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d, dmin;
};
static_assert(sizeof(BlockQ4K) == 144 && sizeof(BlockQ6K) == 210 && sizeof(BlockQ2K) == 84,
              "GGUF K-quant block sizes");

void pack_nibbles(const uint8_t* v, uint8_t* out) {
    for (int i = 0; i < 16; ++i) out[i] = (uint8_t) ((v[i] & 0xF) | ((v[i + 16] & 0xF) << 4));
}

void pack_tops(const uint8_t* v, uint8_t* out) {
    std::memset(out, 0, 8);
    for (int t = 0; t < 2; ++t)
        for (int b = 0; b < 4; ++b)
            for (int k = 0; k < 4; ++k) out[4 * t + b] |= (uint8_t) (((v[16 * t + b + 4 * k] >> 4) & 3) << (2 * k));
}

void repack_q4k_rows(const BlockQ4K* src, int n_sb, int r0, int r1, int n_out, uint8_t* out) {
    uint8_t v[QK];
    uint8_t* hdr = out;
    uint8_t* qs = out + (size_t) n_out * n_sb * 16;
    for (size_t i = (size_t) r0 * n_sb; i < (size_t) r1 * n_sb; ++i) {
        const BlockQ4K& b = src[i];
        std::memcpy(hdr + i * 16, &b, 16);
        for (int g = 0; g < 4; ++g)
            for (int l = 0; l < 32; ++l) {
                v[64 * g + l] = b.qs[32 * g + l] & 0xF;
                v[64 * g + 32 + l] = b.qs[32 * g + l] >> 4;
            }
        for (int s = 0; s < 8; ++s) pack_nibbles(v + 32 * s, qs + (i * 8 + s) * 16);
    }
}

void repack_q6k_rows(const BlockQ6K* src, int n_sb, int r0, int r1, int n_out, uint8_t* out) {
    uint8_t v[QK];
    const size_t n_sub = (size_t) n_out * n_sb * 8;
    uint8_t* lo = out;
    uint8_t* hi = lo + n_sub * 16;
    int8_t* sc = reinterpret_cast<int8_t*>(hi + n_sub * 8);
    uint16_t* d = reinterpret_cast<uint16_t*>(sc + n_sub * 2);
    for (size_t i = (size_t) r0 * n_sb; i < (size_t) r1 * n_sb; ++i) {
        const BlockQ6K& b = src[i];
        for (int h = 0; h < 2; ++h) {
            const uint8_t *ql = b.ql + 64 * h, *qh = b.qh + 32 * h;
            for (int l = 0; l < 32; ++l) {
                v[128 * h + l] = (uint8_t) ((ql[l] & 0xF) | ((qh[l] & 3) << 4));
                v[128 * h + l + 32] = (uint8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4));
                v[128 * h + l + 64] = (uint8_t) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
                v[128 * h + l + 96] = (uint8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
            }
        }
        for (int s = 0; s < 8; ++s) {
            pack_nibbles(v + 32 * s, lo + (i * 8 + s) * 16);
            pack_tops(v + 32 * s, hi + (i * 8 + s) * 8);
            sc[(i * 8 + s) * 2] = b.scales[2 * s];
            sc[(i * 8 + s) * 2 + 1] = b.scales[2 * s + 1];
        }
        d[i] = b.d;
    }
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float part[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    v = warp_sum(lane < blockDim.x / 32 ? part[lane] : 0.0f);
    __syncthreads();
    return v;
}

__global__ void quantize_act(const float* x, const float* up, DenseAct a, int n_total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n_total ? x[i] : 0.0f;
    if (up && i < n_total) v = v / (1.0f + expf(-v)) * up[i];
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : __float2int_rn(v / d);
    int s = q;
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (i >= n_total) return;
    a.q[i] = (int8_t) q;

    if (threadIdx.x % 32 == 0) a.d[i / 32] = __half2float(__float2half(d));
    if (threadIdx.x % 16 == 0) a.s16[i / 16] = s;
}

__device__ __forceinline__ int dot_nibbles(uint4 q, int4 a0, int4 a1) {
    int dot = __dp4a((int) (q.x & 0x0F0F0F0F), a0.x, 0);
    dot = __dp4a((int) (q.y & 0x0F0F0F0F), a0.y, dot);
    dot = __dp4a((int) (q.z & 0x0F0F0F0F), a0.z, dot);
    dot = __dp4a((int) (q.w & 0x0F0F0F0F), a0.w, dot);
    dot = __dp4a((int) ((q.x >> 4) & 0x0F0F0F0F), a1.x, dot);
    dot = __dp4a((int) ((q.y >> 4) & 0x0F0F0F0F), a1.y, dot);
    dot = __dp4a((int) ((q.z >> 4) & 0x0F0F0F0F), a1.z, dot);
    return __dp4a((int) ((q.w >> 4) & 0x0F0F0F0F), a1.w, dot);
}

__device__ __forceinline__ int q6_bytes(unsigned lo4, unsigned tops, int k) {
    return (int) ((lo4 & 0x0F0F0F0F) | (((tops >> (2 * k)) & 0x03030303) << 4));
}

template <int NC>
__global__ void __launch_bounds__(GEMV_WARPS * 32) gemv_q4r(const uint8_t* w, DenseAct a, float* y, int n_in, int n_out,
                                                          const int32_t* rows, int n_all) {
    const int out = blockIdx.x * GEMV_WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (out >= n_out) return;
    const int row = rows ? __ldg(rows + out) : out;
    const int n_sub = n_in / 32, n_sb = n_in / QK;
    const uint4* hdr = reinterpret_cast<const uint4*>(w) + (size_t) row * n_sb;
    const uint4* qs = reinterpret_cast<const uint4*>(w) + (size_t) n_all * n_sb + (size_t) row * n_sub;
    float acc[NC] = {};
    for (int s = lane; s < n_sub; s += 32) {
        const uint4 q = __ldg(qs + s);
        const uint4 h = __ldg(hdr + s / 8);

        const int j = s % 8, shift = 8 * (j & 3);
        const unsigned sy = h.y >> shift, sz = h.z >> shift, sw = h.w >> shift;
        const int scale = j < 4 ? sy & 63 : (sw & 0xF) | (((sy >> 6) & 3) << 4);
        const int mn = j < 4 ? sz & 63 : ((sw >> 4) & 0xF) | (((sz >> 6) & 3) << 4);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
        const float dsc = dm.x * scale, dmn = dm.y * mn;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4* ac = reinterpret_cast<const int4*>(a.q + (size_t) c * n_in) + 2 * s;
            const int32_t* sums = a.s16 + (size_t) c * (n_in / 16) + 2 * s;
            const int dot = dot_nibbles(q, __ldg(ac), __ldg(ac + 1));
            acc[c] += __ldg(a.d + (size_t) c * n_sub + s) * (dsc * dot - dmn * (__ldg(sums) + __ldg(sums + 1)));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + out] = v;
    }
}

template <int NC>
__global__ void __launch_bounds__(GEMV_WARPS * 32) gemv_q6r(const uint8_t* w, DenseAct a, float* y, int n_in, int n_out,
                                                          const int32_t* rows, int n_all) {
    const int out = blockIdx.x * GEMV_WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (out >= n_out) return;
    const int row = rows ? __ldg(rows + out) : out;
    const int n_sub = n_in / 32, n_sb = n_in / QK;
    const size_t all = (size_t) n_all * n_sub;
    const uint4* lo = reinterpret_cast<const uint4*>(w) + (size_t) row * n_sub;
    const uint2* hi = reinterpret_cast<const uint2*>(w + all * 16) + (size_t) row * n_sub;
    const char2* sc = reinterpret_cast<const char2*>(w + all * 24) + (size_t) row * n_sub;
    const __half* dd = reinterpret_cast<const __half*>(w + all * 26) + (size_t) row * n_sb;
    float acc[NC] = {};
    for (int s = lane; s < n_sub; s += 32) {
        const uint4 q = __ldg(lo + s);
        const uint2 t = __ldg(hi + s);
        const char2 c2 = __ldg(sc + s);
        const float d = __half2float(__ldg(dd + s / 8));
        const int b[8] = {q6_bytes(q.x, t.x, 0), q6_bytes(q.y, t.x, 1), q6_bytes(q.z, t.x, 2), q6_bytes(q.w, t.x, 3),
                          q6_bytes(q.x >> 4, t.y, 0), q6_bytes(q.y >> 4, t.y, 1), q6_bytes(q.z >> 4, t.y, 2),
                          q6_bytes(q.w >> 4, t.y, 3)};
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4* ac = reinterpret_cast<const int4*>(a.q + (size_t) c * n_in) + 2 * s;
            const int32_t* sums = a.s16 + (size_t) c * (n_in / 16) + 2 * s;
            const int4 a0 = __ldg(ac), a1 = __ldg(ac + 1);
            const int d0 = __dp4a(b[3], a0.w, __dp4a(b[2], a0.z, __dp4a(b[1], a0.y, __dp4a(b[0], a0.x, 0))));
            const int d1 = __dp4a(b[7], a1.w, __dp4a(b[6], a1.z, __dp4a(b[5], a1.y, __dp4a(b[4], a1.x, 0))));
            acc[c] += __ldg(a.d + (size_t) c * n_sub + s) * d *
                      (c2.x * (d0 - 32 * __ldg(sums)) + c2.y * (d1 - 32 * __ldg(sums + 1)));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + out] = v;
    }
}

template <int NC>
__global__ void __launch_bounds__(GEMV_WARPS * 32) gemv_q2k(const uint8_t* w, DenseAct a, float* y, int n_in, int n_out,
                                                          const int32_t* rows, int n_all) {
    const int out = blockIdx.x * GEMV_WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (out >= n_out) return;
    const int row = rows ? __ldg(rows + out) : out;
    const int n_sub = n_in / 32, n_sb = n_in / QK;
    const BlockQ2K* blocks = reinterpret_cast<const BlockQ2K*>(w) + (size_t) row * n_sb;
    float acc[NC] = {};
    for (int s = lane; s < n_sub; s += 32) {
        const BlockQ2K* b = blocks + s / 8;
        const int half = s % 8 / 4, shift = 2 * (s % 4);
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(b->qs + 32 * half);
        const int sc0 = b->scales[8 * half + shift], sc1 = b->scales[8 * half + shift + 1];
        const float d = __half2float(__ushort_as_half(b->d)), dmin = __half2float(__ushort_as_half(b->dmin));
        int q[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = (int) ((__ldg(q32 + k) >> shift) & 0x03030303u);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4* ac = reinterpret_cast<const int4*>(a.q + (size_t) c * n_in) + 2 * s;
            const int32_t* sums = a.s16 + (size_t) c * (n_in / 16) + 2 * s;
            const int4 a0 = __ldg(ac), a1 = __ldg(ac + 1);
            const int d0 = __dp4a(q[3], a0.w, __dp4a(q[2], a0.z, __dp4a(q[1], a0.y, __dp4a(q[0], a0.x, 0))));
            const int d1 = __dp4a(q[7], a1.w, __dp4a(q[6], a1.z, __dp4a(q[5], a1.y, __dp4a(q[4], a1.x, 0))));
            acc[c] += __ldg(a.d + (size_t) c * n_sub + s) *
                      (d * ((sc0 & 0xF) * d0 + (sc1 & 0xF) * d1) - dmin * ((sc0 >> 4) * __ldg(sums) + (sc1 >> 4) * __ldg(sums + 1)));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + out] = v;
    }
}

__global__ void stage_step(const int32_t* src_tokens, const int32_t* first_pos, int offset, int32_t* tokens,
                           int32_t* pos, int32_t* q_rows, int n_head, int32_t* k_rows, int n_head_kv) {
    const int t = blockIdx.x, i = threadIdx.x;
    const int32_t p = __shfl_sync(0xffffffffu, i == 0 ? first_pos[0] : 0, 0) + offset + t;
    if (i == 0) {
        tokens[t] = src_tokens[t];
        pos[t] = p;
    }
    if (i < n_head) q_rows[t * n_head + i] = p;
    if (i < n_head_kv) k_rows[t * n_head_kv + i] = p;
}

__global__ void row_norm(const float* src, int src_stride, const float* gamma, float* dst, int dst_stride, int width,
                         float eps) {
    const float* in = src + (size_t) blockIdx.x * src_stride;
    float* out = dst + (size_t) blockIdx.x * dst_stride;
    float squares = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) squares += in[i] * in[i];
    const float scale = rsqrtf(block_sum(squares) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[i] = scale * in[i] * gamma[i];
}

__global__ void select_row(const float* src, const int32_t* index, int bias, float* dst, int width) {
    const float* row = src + (size_t) ((index ? index[0] : 0) + bias) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i] = row[i];
}

__device__ __forceinline__ float conv_input(const float* history, const float* x, int j, int c, int channels) {
    return j < 3 ? history[c * 3 + j] : x[(size_t) (j - 3) * channels + c];
}

__global__ void conv_window(const float* history, const float* x, const float* weights, float* out, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= channels) return;
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) sum += conv_input(history, x, t + tap, c, channels) * weights[c * 4 + tap];
    sum = __fadd_rn(sum, 0.0f);
    out[(size_t) t * channels + c] = sum / (1.0f + expf(-sum));
}

__global__ void conv_window_commit(float* __restrict__ history, const float* __restrict__ x,
                                   const float* __restrict__ weights, float* __restrict__ out, int channels,
                                   int n_tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h0 = history[c * 3 + 0], h1 = history[c * 3 + 1], h2 = history[c * 3 + 2];
    const float w0 = weights[c * 4 + 0], w1 = weights[c * 4 + 1], w2 = weights[c * 4 + 2], w3 = weights[c * 4 + 3];
    for (int t = 0; t < n_tokens; ++t) {
        const float xt = x[(size_t) t * channels + c];
        float sum = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
        sum = __fadd_rn(sum, 0.0f);
        out[(size_t) t * channels + c] = sum / (1.0f + expf(-sum));
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
    history[c * 3 + 0] = h0;
    history[c * 3 + 1] = h1;
    history[c * 3 + 2] = h2;
}

__global__ void conv_commit(float* history, const float* x, const int32_t* n_keep, int n_tokens, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int n = n_keep ? n_keep[0] : n_tokens;
    float last[3];
    for (int i = 0; i < 3; ++i) last[i] = conv_input(history, x, n + i, c, channels);
    for (int i = 0; i < 3; ++i) history[c * 3 + i] = last[i];
}

__global__ void dequant_q4r(const uint8_t* w, float* out, int n_in, int n_out, size_t first, size_t count) {
    const size_t sub = first + (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int n_sub = n_in / 32, n_sb = n_in / QK;
    if (sub >= first + count) return;
    const size_t row = sub / n_sub;
    const int s = (int) (sub % n_sub), j = s % 8, shift = 8 * (j & 3);
    const uint4 q = reinterpret_cast<const uint4*>(w)[(size_t) n_out * n_sb + sub];
    const uint4 h = reinterpret_cast<const uint4*>(w)[row * n_sb + s / 8];
    const unsigned sy = h.y >> shift, sz = h.z >> shift, sw = h.w >> shift;
    const int scale = j < 4 ? sy & 63 : (sw & 0xF) | (((sy >> 6) & 3) << 4);
    const int mn = j < 4 ? sz & 63 : ((sw >> 4) & 0xF) | (((sz >> 6) & 3) << 4);
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
    const float dsc = dm.x * scale, dmn = dm.y * mn;
    const unsigned words[4] = {q.x, q.y, q.z, q.w};
    float4* o = reinterpret_cast<float4*>(out + (sub - first) * 32);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const unsigned v = words[k];
        o[k] = make_float4(dsc * (v & 0xF) - dmn, dsc * ((v >> 8) & 0xF) - dmn, dsc * ((v >> 16) & 0xF) - dmn,
                           dsc * ((v >> 24) & 0xF) - dmn);
        o[4 + k] = make_float4(dsc * ((v >> 4) & 0xF) - dmn, dsc * ((v >> 12) & 0xF) - dmn,
                               dsc * ((v >> 20) & 0xF) - dmn, dsc * ((v >> 28) & 0xF) - dmn);
    }
}

__global__ void dequant_q6r(const uint8_t* w, float* out, int n_in, int n_out, size_t first, size_t count) {
    const size_t sub = first + (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int n_sub = n_in / 32, n_sb = n_in / QK;
    const size_t all = (size_t) n_out * n_sub;
    if (sub >= first + count) return;
    const size_t row = sub / n_sub;
    const int s = (int) (sub % n_sub);
    const uint4 q = reinterpret_cast<const uint4*>(w)[sub];
    const uint2 t = reinterpret_cast<const uint2*>(w + all * 16)[sub];
    const char2 c2 = reinterpret_cast<const char2*>(w + all * 24)[sub];
    const float d = __half2float(reinterpret_cast<const __half*>(w + all * 26)[row * n_sb + s / 8]);
    const float d0 = d * c2.x, d1 = d * c2.y;
    const unsigned words[4] = {q.x, q.y, q.z, q.w};
    float4* o = reinterpret_cast<float4*>(out + (sub - first) * 32);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const unsigned lo = (unsigned) q6_bytes(words[k], t.x, k), hi = (unsigned) q6_bytes(words[k] >> 4, t.y, k);
        o[k] = make_float4(d0 * ((int) (lo & 0xFF) - 32), d0 * ((int) ((lo >> 8) & 0xFF) - 32),
                           d0 * ((int) ((lo >> 16) & 0xFF) - 32), d0 * ((int) (lo >> 24) - 32));
        o[4 + k] = make_float4(d1 * ((int) (hi & 0xFF) - 32), d1 * ((int) ((hi >> 8) & 0xFF) - 32),
                               d1 * ((int) ((hi >> 16) & 0xFF) - 32), d1 * ((int) (hi >> 24) - 32));
    }
}

__global__ void swiglu(const float* gate, const float* up, float* out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

template <bool Q8>
__device__ __forceinline__ float kv_load1(const uint8_t* row, int ch, int kv_dim) {
    if (!Q8) return __half2float(reinterpret_cast<const __half*>(row)[ch]);
    return reinterpret_cast<const int8_t*>(row)[ch] * __half2float(reinterpret_cast<const __half*>(row + kv_dim)[ch / 32]);
}

template <bool Q8>
__device__ __forceinline__ void kv_load8(const uint8_t* row, int ch, int kv_dim, float* out) {
    if (Q8) {
        const uint2 raw = *reinterpret_cast<const uint2*>(row + ch);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        const float d = __half2float(reinterpret_cast<const __half*>(row + kv_dim)[ch / 32]);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = q[j] * d;
        return;
    }
    const uint4 raw = *reinterpret_cast<const uint4*>(row + 2 * ch);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

template <bool Q8>
__device__ __forceinline__ void kv_store(uint8_t* row, int ch, int kv_dim, float x) {
    if (!Q8) {
        reinterpret_cast<__half*>(row)[ch] = __float2half(x);
        return;
    }
    const float d = warp_max(fabsf(x)) / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
    reinterpret_cast<int8_t*>(row)[ch] = (int8_t) roundf(x * id);
    if (ch % 32 == 0) reinterpret_cast<__half*>(row + kv_dim)[ch / 32] = __float2half(d);
}

template <bool Q8>
__global__ void kv_head_f32(const uint8_t* cache, size_t row, int kv_dim, int head, int cells, float* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) cells * HD) return;
    out[i] = kv_load1<Q8>(cache + i / HD * row, head * HD + (int) (i % HD), kv_dim);
}

__global__ void causal_softmax(float* scores, int keys, int first) {
    float* s = scores + (size_t) blockIdx.x * keys;
    const int visible = first + blockIdx.x + 1;
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < visible; i += blockDim.x) m = fmaxf(m, s[i]);
    __shared__ float red[32];
    m = warp_max(m);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = warp_max(threadIdx.x % 32 < blockDim.x / 32 ? red[threadIdx.x % 32] : -FLT_MAX);
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < visible; i += blockDim.x) {
        const float e = expf(s[i] - m);
        s[i] = e;
        sum += e;
    }
    const float inv = 1.0f / block_sum(sum);
    for (int i = threadIdx.x; i < keys; i += blockDim.x) s[i] = i < visible ? s[i] * inv : 0.0f;
}

__global__ void __launch_bounds__(GDN_S, 8) gdn_window_split(float* __restrict__ state, const float* __restrict__ conv,
                                                             const float* __restrict__ alpha,
                                                             const float* __restrict__ beta,
                                                             const float* __restrict__ dt,
                                                             const float* __restrict__ ssm_a, float* __restrict__ out,
                                                             int n_tokens, const int32_t* __restrict__ n_keep,
                                                             int write_state, int h_k, int h_v, float eps) {
    const int h = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, kh = h % h_k;
    const int warp = tid >> 5, lane = tid & 31;
    const int grp = tid >> 4, col = tid & 15, j = jb * 16 + col, i0 = grp * 16;
    const size_t channels = (size_t) (2 * h_k + h_v) * GDN_S;
    const float inv_sqrt = rsqrtf((float) GDN_S);
    __shared__ float qs[GDN_S], ks[GDN_S], red[8][16], nrm[2][4];
    float s[16];
    const size_t stride_i = (size_t) h_v * GDN_S;
    float* st_base = state + ((size_t) i0 * h_v + h) * GDN_S + j;
#pragma unroll
    for (int k = 0; k < 16; ++k) s[k] = st_base[(size_t) k * stride_i];
    const int n = n_keep ? n_keep[0] : n_tokens;
    for (int t = 0; t < n; ++t) {
        const float* c = conv + t * channels;
        const float k_v = c[(h_k + kh) * GDN_S + tid];
        const float q_v = out ? c[kh * GDN_S + tid] : 0.0f;
        const float kw = warp_sum(k_v * k_v);
        const float qw = out ? warp_sum(q_v * q_v) : 0.0f;
        if (lane == 0) {
            nrm[0][warp] = kw;
            nrm[1][warp] = qw;
        }
        __syncthreads();
        const float kss = (nrm[0][0] + nrm[0][1]) + (nrm[0][2] + nrm[0][3]);
        const float kn = rsqrtf(kss / GDN_S + eps / GDN_S);
        ks[tid] = __fmaf_rn(__fmul_rn(kn, k_v), inv_sqrt, 0.0f);
        if (out) {
            const float qss = (nrm[1][0] + nrm[1][1]) + (nrm[1][2] + nrm[1][3]);
            const float qn = rsqrtf(qss / GDN_S + eps / GDN_S);
            qs[tid] = __fmaf_rn(__fmul_rn(qn, q_v), inv_sqrt, 0.0f);
        }
        __syncthreads();
        const float b = 1.0f / (1.0f + expf(-beta[t * h_v + h]));
        const float a = __fadd_rn(alpha[t * h_v + h], dt[h]);
        const float g = expf((a > 20.0f ? a : log1pf(expf(a))) * ssm_a[h]);
        float kv_p = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) kv_p = fmaf(s[k], ks[i0 + k], kv_p);
        red[grp][col] = kv_p;
        __syncthreads();
        const float kv = ((red[0][col] + red[1][col]) + (red[2][col] + red[3][col])) +
                         ((red[4][col] + red[5][col]) + (red[6][col] + red[7][col]));
        const float delta = (c[(2 * h_k + h) * GDN_S + j] - g * kv) * b;
        if (out) {
            float o_p = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                s[k] = fmaf(ks[i0 + k], delta, g * s[k]);
                o_p = fmaf(s[k], qs[i0 + k], o_p);
            }
            __syncthreads();
            red[grp][col] = o_p;
            __syncthreads();
            if (grp == 0)
                out[((size_t) t * h_v + h) * GDN_S + j] =
                    (((red[0][col] + red[1][col]) + (red[2][col] + red[3][col])) +
                     ((red[4][col] + red[5][col]) + (red[6][col] + red[7][col]))) *
                    inv_sqrt;
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) s[k] = fmaf(ks[i0 + k], delta, g * s[k]);
        }
        if (t + 1 < n) __syncthreads();
    }
    if (!write_state) return;
#pragma unroll
    for (int k = 0; k < 16; ++k) st_base[(size_t) k * stride_i] = s[k];
}

int dense_sm_count() {
    static int sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (sms[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            (void) cudaGetLastError();
            n = 1;
        }
        sms[dev] = n;
    }
    return sms[dev];
}

__global__ void __launch_bounds__(GDN_S, 4) gdn_window(float* state, const float* conv, const float* alpha,
                                                       const float* beta, const float* dt, const float* ssm_a,
                                                       float* out, int n_tokens, const int32_t* n_keep,
                                                       int write_state, int h_k, int h_v, float eps) {
    const int h = blockIdx.x, jb = blockIdx.y, tid = threadIdx.x, kh = h % h_k;
    const int warp = tid >> 5, lane = tid & 31, j = jb * 32 + lane, i0 = warp * 32;
    const size_t channels = (size_t) (2 * h_k + h_v) * GDN_S;
    const float inv_sqrt = rsqrtf((float) GDN_S);
    __shared__ float qs[GDN_S], ks[GDN_S], red[4][32];
    float s[32];
    const size_t stride_i = (size_t) h_v * GDN_S;
    float* st_base = state + ((size_t) i0 * h_v + h) * GDN_S + j;
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = st_base[(size_t) k * stride_i];
    const int n = n_keep ? n_keep[0] : n_tokens;
    for (int t = 0; t < n; ++t) {
        const float* c = conv + t * channels;
        const float k_v = c[(h_k + kh) * GDN_S + tid];
        const float kn = rsqrtf(block_sum(k_v * k_v) / GDN_S + eps / GDN_S);
        ks[tid] = __fmaf_rn(__fmul_rn(kn, k_v), inv_sqrt, 0.0f);
        if (out) {
            const float q_v = c[kh * GDN_S + tid];
            const float qn = rsqrtf(block_sum(q_v * q_v) / GDN_S + eps / GDN_S);
            qs[tid] = __fmaf_rn(__fmul_rn(qn, q_v), inv_sqrt, 0.0f);
        }
        __syncthreads();
        const float b = 1.0f / (1.0f + expf(-beta[t * h_v + h]));
        const float a = __fadd_rn(alpha[t * h_v + h], dt[h]);
        const float g = expf((a > 20.0f ? a : log1pf(expf(a))) * ssm_a[h]);
        float kv_p = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) kv_p = fmaf(s[k], ks[i0 + k], kv_p);
        red[warp][lane] = kv_p;
        __syncthreads();
        const float kv = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        const float delta = (c[(2 * h_k + h) * GDN_S + j] - g * kv) * b;
        if (out) {
            float o_p = 0.0f;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                s[k] = fmaf(ks[i0 + k], delta, g * s[k]);
                o_p = fmaf(s[k], qs[i0 + k], o_p);
            }
            __syncthreads();
            red[warp][lane] = o_p;
            __syncthreads();
            if (warp == 0)
                out[((size_t) t * h_v + h) * GDN_S + j] =
                    ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) * inv_sqrt;
        } else {
#pragma unroll
            for (int k = 0; k < 32; ++k) s[k] = fmaf(ks[i0 + k], delta, g * s[k]);
        }
        __syncthreads();
    }
    if (!write_state) return;
#pragma unroll
    for (int k = 0; k < 32; ++k) st_base[(size_t) k * stride_i] = s[k];
}

__global__ void accept(const int32_t* window, const int32_t* picks, int n_tokens, const int32_t* pos, int eos,
                       const int32_t* cap, int32_t* n_keep, int32_t* last_pos, int32_t* emitted) {
    const int most = min(n_tokens, max(cap[0], 1));
    int a = 0;
    while (a + 1 < most && picks[a] != eos && window[a + 1] == picks[a]) ++a;
    n_keep[0] = a + 1;
    last_pos[0] = pos[0] + a;
    for (int t = 0; t <= a; ++t) emitted[1 + t] = picks[t];
    emitted[0] = a + 1;
}

__global__ void advance(int32_t* window, const int32_t* picks, const int32_t* n_keep, int32_t* pos) {
    pos[0] += n_keep[0];
    window[0] = picks[n_keep[0] - 1];
}

__global__ void lookup(const int32_t* index, const int32_t* table, int32_t* out) { out[0] = table[index[0]]; }

__global__ void gdn_out_norm(const float* o, const float* z, const float* gamma, float* dst, int width, float eps) {
    const size_t i = (size_t) blockIdx.x * width + threadIdx.x;
    const float x = o[i], g = z[i];
    const float scale = rsqrtf(block_sum(x * x) / width + eps);
    dst[i] = scale * x * gamma[threadIdx.x] * (g / (1.0f + expf(-g)));
}

template <bool Q8>
__global__ void kv_append(uint8_t* k_cache, uint8_t* v_cache, const float* k, const float* v, const int32_t* pos,
                          int kv_dim, size_t row) {
    const size_t dst = (size_t) pos[blockIdx.x] * row, src = (size_t) blockIdx.x * kv_dim;
    for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) {
        kv_store<Q8>(k_cache + dst, i, kv_dim, k[src + i]);
        kv_store<Q8>(v_cache + dst, i, kv_dim, v[src + i]);
    }
}

template <bool Q8, int G>
__global__ void attn_partial(const float* q, const uint8_t* k_cache, const uint8_t* v_cache, const int32_t* pos,
                             float* part, int n_head, int n_head_kv, int n_chunks, float scale, size_t row) {
    const int t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z, tid = threadIdx.x;
    const int first = chunk * CHUNK;
    const int n = min(CHUNK, pos[t] + 1 - first);
    if (n <= 0) return;
    const int kv_dim = n_head_kv * HD;
    __shared__ float qs[G][HD];
    __shared__ float w[G][CHUNK];
    __shared__ float stat[G][2];
    __shared__ float red[WARPS][32 * 9];
    for (int g = 0; g < G; ++g) qs[g][tid] = q[((size_t) t * n_head + kvh * G + g) * HD + tid] * scale;
    __syncthreads();

    const int lane = tid % 32, warp = tid / 32;
    for (int c = warp; c < n; c += WARPS) {
        float kf[8];
        kv_load8<Q8>(k_cache + (size_t) (first + c) * row, kvh * HD + lane * 8, kv_dim, kf);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += qs[g][lane * 8 + j] * kf[j];
            s = warp_sum(s);
            if (lane == 0) w[g][c] = s;
        }
    }
    __syncthreads();

    if (warp < G) {
        float m = -FLT_MAX;
        for (int c = lane; c < n; c += 32) m = fmaxf(m, w[warp][c]);
        m = warp_max(m);
        float l = 0.0f;
        for (int c = lane; c < n; c += 32) {
            const float e = expf(w[warp][c] - m);
            w[warp][c] = e;
            l += e;
        }
        l = warp_sum(l);
        if (lane == 0) {
            stat[warp][0] = m;
            stat[warp][1] = l;
        }
    }
    __syncthreads();

    float acc[G][8] = {};
    for (int c = warp; c < n; c += WARPS) {
        float vf[8];
        kv_load8<Q8>(v_cache + (size_t) (first + c) * row, kvh * HD + lane * 8, kv_dim, vf);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float e = w[g][c];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[g][j] += e * vf[j];
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) red[warp][9 * lane + j] = acc[g][j];
        __syncthreads();
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < WARPS; ++k) sum += red[k][9 * (tid / 8) + tid % 8];
        float* out = part + (((size_t) t * n_head + kvh * G + g) * n_chunks + chunk) * PART;
        out[2 + tid] = sum;
        if (tid == 0) {
            out[0] = stat[g][0];
            out[1] = stat[g][1];
        }
        __syncthreads();
    }
}

__global__ void attn_combine(const float* part, const int32_t* pos, float* out, int n_head, int n_chunks) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int used = (pos[t] + CHUNK) / CHUNK;
    const float* p = part + ((size_t) t * n_head + h) * n_chunks * PART;
    float m = -FLT_MAX;
    for (int c = 0; c < used; ++c) m = fmaxf(m, p[(size_t) c * PART]);
    float l = 0.0f, a = 0.0f;
    for (int c = 0; c < used; ++c) {
        const float* pc = p + (size_t) c * PART;
        const float s = expf(pc[0] - m);
        l += s * pc[1];
        a += s * pc[2 + tid];
    }
    out[((size_t) t * n_head + h) * HD + tid] = a / l;
}

template <class Kernel>
void launch_gemv(Kernel kernel, const DenseMat& w, DenseAct a, float* y, void* stream) {
    kernel<<<(w.n_out + GEMV_WARPS - 1) / GEMV_WARPS, GEMV_WARPS * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w.data), a, y, w.n_in, w.n_out, w.rows, w.rows ? w.n_all : w.n_out);
}

template <int NC>
void gemv_cols(const DenseMat& w, DenseAct a, float* y, void* stream) {
    if (w.type == Q4_K)
        launch_gemv(gemv_q4r<NC>, w, a, y, stream);
    else if (w.type == Q2_K)
        launch_gemv(gemv_q2k<NC>, w, a, y, stream);
    else
        launch_gemv(gemv_q6r<NC>, w, a, y, stream);
}

void quantize(const float* x, const float* up, DenseAct a, int n, int ncols, void* stream) {
    if (n % 32) throw std::invalid_argument("dense_quantize: n must be a multiple of 32");
    const int total = n * ncols;
    quantize_act<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, up, a, total);
    check_launch("dense_quantize");
}

}

size_t dense_act_bytes(int n, int ncols) {
    const size_t values = (size_t) n * ncols;
    return values + values / 32 * sizeof(float) + values / 16 * sizeof(int32_t);
}

DenseAct dense_act_view(void* buffer, int n, int ncols) {
    const size_t values = (size_t) n * ncols;
    DenseAct a;
    a.q = static_cast<int8_t*>(buffer);
    a.d = reinterpret_cast<float*>(a.q + values);
    a.s16 = reinterpret_cast<int32_t*>(a.d + values / 32);
    return a;
}

void dense_quantize(const float* x, DenseAct a, int n, int ncols, void* stream) {
    quantize(x, nullptr, a, n, ncols, stream);
}

void dense_swiglu_quantize(const float* gate, const float* up, DenseAct a, int n, int ncols, void* stream) {
    quantize(gate, up, a, n, ncols, stream);
}

bool dense_repackable(int ggml_type) noexcept { return ggml_type == Q4_K || ggml_type == Q6_K; }
bool dense_gemv_runs(int ggml_type) noexcept { return dense_repackable(ggml_type) || ggml_type == Q2_K; }
bool dense_dequant_runs(int ggml_type) noexcept {
    return dense_repackable(ggml_type) || embed_type_supported(ggml_type);
}

size_t dense_repacked_bytes(int ggml_type, int n_in, int n_out) {
    if (!dense_repackable(ggml_type) || n_in % QK) return 0;
    return (size_t) n_out * (n_in / QK) * (ggml_type == Q4_K ? sizeof(BlockQ4K) : sizeof(BlockQ6K));
}

void dense_repack(int ggml_type, const void* gguf_rows, int n_in, int n_out, void* out) {
    if (!dense_repacked_bytes(ggml_type, n_in, n_out)) throw std::invalid_argument("dense_repack: not Q4_K / Q6_K");
    const int n_sb = n_in / QK;
    const int n_threads = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    const int per = (n_out + n_threads - 1) / n_threads;
    std::vector<std::thread> pool;
    for (int r0 = 0; r0 < n_out; r0 += per)
        pool.emplace_back([=] {
            const int r1 = std::min(n_out, r0 + per);
            auto* dst = static_cast<uint8_t*>(out);
            if (ggml_type == Q4_K)
                repack_q4k_rows(static_cast<const BlockQ4K*>(gguf_rows), n_sb, r0, r1, n_out, dst);
            else
                repack_q6k_rows(static_cast<const BlockQ6K*>(gguf_rows), n_sb, r0, r1, n_out, dst);
        });
    for (auto& t : pool) t.join();
}

void dense_gemv(const DenseMat& w, DenseAct a, float* y, int ncols, void* stream) {
    if (!dense_gemv_runs(w.type)) throw std::invalid_argument("dense_gemv: not a Q4_K / Q6_K / Q2_K matrix");
    switch (ncols) {
    case 1: gemv_cols<1>(w, a, y, stream); break;
    case 2: gemv_cols<2>(w, a, y, stream); break;
    case 3: gemv_cols<3>(w, a, y, stream); break;
    case 4: gemv_cols<4>(w, a, y, stream); break;
    default: throw std::invalid_argument("dense_gemv: 1..4 columns");
    }
    check_launch("dense_gemv");
}

void dense_stage_step(const int32_t* src_tokens, const int32_t* first_pos, int offset, int n_tokens, int32_t* tokens,
                      int32_t* pos, int32_t* q_rows, int n_head, int32_t* k_rows, int n_head_kv, void* stream) {
    if (n_head > 32 || n_head_kv > n_head) throw std::invalid_argument("dense_stage_step: at most 32 heads");
    stage_step<<<n_tokens, 32, 0, static_cast<cudaStream_t>(stream)>>>(src_tokens, first_pos, offset, tokens, pos,
                                                                       q_rows, n_head, k_rows, n_head_kv);
    check_launch("dense_stage_step");
}

void dense_row_norm(const float* src, int src_stride, const float* gamma, float* dst, int dst_stride, int width,
                    int rows, float eps, void* stream) {
    if (width % 32) throw std::invalid_argument("dense_row_norm: width must be a multiple of 32");
    row_norm<<<rows, std::min(width, 256), 0, static_cast<cudaStream_t>(stream)>>>(src, src_stride, gamma, dst,
                                                                                   dst_stride, width, eps);
    check_launch("dense_row_norm");
}

void dense_select_row(const float* src, const int32_t* index, int bias, float* dst, int width, void* stream) {
    select_row<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, index, bias, dst, width);
    check_launch("dense_select_row");
}

void dense_conv_window(const float* history, const float* x, const float* weights, float* out, int channels,
                       int n_tokens, void* stream) {
    conv_window<<<dim3((channels + 255) / 256, n_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        history, x, weights, out, channels);
    check_launch("dense_conv_window");
}

void dense_conv_window_commit(float* history, const float* x, const float* weights, float* out, int channels,
                              int n_tokens, void* stream) {
    conv_window_commit<<<(channels + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        history, x, weights, out, channels, n_tokens);
    check_launch("dense_conv_window_commit");
}

void dense_conv_commit(float* history, const float* x, const int32_t* n_keep, int n_tokens, int channels,
                       void* stream) {
    conv_commit<<<(channels + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(history, x, n_keep, n_tokens,
                                                                                       channels);
    check_launch("dense_conv_commit");
}

void dense_gdn(float* state, const float* conv, const float* alpha, const float* beta, const float* dt,
               const float* ssm_a, float* out, int n_tokens, const int32_t* n_keep, bool write_state, int h_k,
               int h_v, float eps, void* stream) {
    if (h_v % h_k) throw std::invalid_argument("dense_gdn: value heads must be a multiple of key heads");
    if (dense_sm_count() >= 48)
        gdn_window_split<<<dim3(h_v, 8), GDN_S, 0, static_cast<cudaStream_t>(stream)>>>(
            state, conv, alpha, beta, dt, ssm_a, out, n_tokens, n_keep, write_state, h_k, h_v, eps);
    else
        gdn_window<<<dim3(h_v, 4), GDN_S, 0, static_cast<cudaStream_t>(stream)>>>(
            state, conv, alpha, beta, dt, ssm_a, out, n_tokens, n_keep, write_state, h_k, h_v, eps);
    check_launch("dense_gdn");
}

void dense_accept(const int32_t* window, const int32_t* picks, int n_tokens, const int32_t* pos, int eos,
                  const int32_t* cap, int32_t* n_keep, int32_t* last_pos, int32_t* emitted, void* stream) {
    accept<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(window, picks, n_tokens, pos, eos, cap, n_keep, last_pos,
                                                         emitted);
    check_launch("dense_accept");
}

void dense_advance(int32_t* window, const int32_t* picks, const int32_t* n_keep, int32_t* pos, void* stream) {
    advance<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(window, picks, n_keep, pos);
    check_launch("dense_advance");
}

void dense_lookup(const int32_t* index, const int32_t* table, int32_t* out, void* stream) {
    lookup<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(index, table, out);
    check_launch("dense_lookup");
}

void dense_gdn_out_norm(const float* o, const float* z, const float* gamma, float* dst, int width, int rows,
                        float eps, void* stream) {
    if (width % 32 || width > 1024) throw std::invalid_argument("dense_gdn_out_norm: width must be 32..1024, by 32");
    gdn_out_norm<<<rows, width, 0, static_cast<cudaStream_t>(stream)>>>(o, z, gamma, dst, width, eps);
    check_launch("dense_gdn_out_norm");
}

size_t dense_kv_row_bytes(int kv_dim, bool q8) {
    return q8 ? (size_t) kv_dim + kv_dim / 32 * sizeof(__half) : (size_t) kv_dim * sizeof(__half);
}

void dense_kv_append(void* k_cache, void* v_cache, const float* k, const float* v, const int32_t* pos,
                     int n_tokens, int kv_dim, bool q8, void* stream) {
    if (kv_dim % 256) throw std::invalid_argument("dense_kv_append: kv_dim must be a multiple of 256");
    auto* s = static_cast<cudaStream_t>(stream);
    auto* kc = static_cast<uint8_t*>(k_cache);
    auto* vc = static_cast<uint8_t*>(v_cache);
    const size_t row = dense_kv_row_bytes(kv_dim, q8);
    if (q8)
        kv_append<true><<<n_tokens, 256, 0, s>>>(kc, vc, k, v, pos, kv_dim, row);
    else
        kv_append<false><<<n_tokens, 256, 0, s>>>(kc, vc, k, v, pos, kv_dim, row);
    check_launch("dense_kv_append");
}

size_t dense_attn_scratch_bytes(int n_tokens, int n_head, int n_ctx) {
    return (size_t) n_tokens * n_head * (n_ctx / CHUNK) * PART * sizeof(float);
}

void dense_attention(const float* q, const void* k_cache, const void* v_cache, const int32_t* pos,
                     float* out, int n_tokens, int n_head, int n_head_kv, int n_ctx, float scale, bool q8,
                     void* scratch, void* stream) {
    if (n_ctx % CHUNK || n_head % n_head_kv || n_head / n_head_kv > GROUP)
        throw std::invalid_argument("dense_attention: n_ctx must be a multiple of 256, n_head / n_head_kv <= 8");
    const int n_chunks = n_ctx / CHUNK;
    auto* s = static_cast<cudaStream_t>(stream);
    auto* part = static_cast<float*>(scratch);
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);
    const size_t row = dense_kv_row_bytes(n_head_kv * HD, q8);
    const dim3 grid(n_tokens, n_head_kv, n_chunks);
    auto partial = [&](auto kernel) {
        kernel<<<grid, HD, 0, s>>>(q, kc, vc, pos, part, n_head, n_head_kv, n_chunks, scale, row);
    };
    switch (n_head / n_head_kv * (q8 ? -1 : 1)) {
    case 1: partial(attn_partial<false, 1>); break;
    case 2: partial(attn_partial<false, 2>); break;
    case 4: partial(attn_partial<false, 4>); break;
    case 8: partial(attn_partial<false, 8>); break;
    case -1: partial(attn_partial<true, 1>); break;
    case -2: partial(attn_partial<true, 2>); break;
    case -4: partial(attn_partial<true, 4>); break;
    case -8: partial(attn_partial<true, 8>); break;
    default: throw std::invalid_argument("dense_attention: n_head / n_head_kv must be 1, 2, 4 or 8");
    }
    attn_combine<<<dim3(n_head, n_tokens), HD, 0, s>>>(part, pos, out, n_head, n_chunks);
    check_launch("dense_attention");
}

void dense_dequant(const DenseMat& w, int row0, int rows, float* out, void* stream) {
    if (w.rows) throw std::invalid_argument("dense_dequant: a gathered view is for dense_gemv only");
    const size_t first = (size_t) row0 * (w.n_in / 32), count = (size_t) rows * (w.n_in / 32);
    const unsigned blocks = (unsigned) ((count + 255) / 256);
    auto* data = static_cast<const uint8_t*>(w.data);
    if (w.type == Q4_K)
        dequant_q4r<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(data, out, w.n_in, w.n_out, first, count);
    else if (w.type == Q6_K)
        dequant_q6r<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(data, out, w.n_in, w.n_out, first, count);
    else if (embed_type_supported(w.type))
        iq_dequant_f32(w.type, data + (size_t) row0 * iq_row_bytes(w.type, w.n_in), (int64_t) rows * w.n_in, out, stream);
    else
        throw std::invalid_argument("dense_dequant: no dequantizer for this matrix type");
    check_launch("dense_dequant");
}

void dense_swiglu(const float* gate, const float* up, float* out, size_t n, void* stream) {
    swiglu<<<(unsigned) ((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(gate, up, out, n);
    check_launch("dense_swiglu");
}

namespace {
std::mutex g_cublas_ws_mu;
std::unordered_map<void*, void*> g_cublas_ws;
}

void* dense_cublas_create(void* stream) {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
    cublasSetStream(h, static_cast<cudaStream_t>(stream));
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const size_t ws_bytes = free_b > (1024ull << 20) ? (32ull << 20) : (free_b > (256ull << 20) ? (8ull << 20) : 0);
        if (ws_bytes > 0) {
            void* ws = nullptr;
            if (cudaMalloc(&ws, ws_bytes) == cudaSuccess) {
                if (cublasSetWorkspace(h, ws, ws_bytes) == CUBLAS_STATUS_SUCCESS) {
                    std::lock_guard<std::mutex> lk(g_cublas_ws_mu);
                    g_cublas_ws[h] = ws;
                } else {
                    cudaFree(ws);
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    } else {
        (void) cudaGetLastError();
    }
    return h;
}

void dense_cublas_destroy(void* cublas) {
    if (!cublas) return;
    void* ws = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_cublas_ws_mu);
        auto it = g_cublas_ws.find(cublas);
        if (it != g_cublas_ws.end()) {
            ws = it->second;
            g_cublas_ws.erase(it);
        }
    }
    cublasDestroy(static_cast<cublasHandle_t>(cublas));
    if (ws) cudaFree(ws);
}

namespace {
void blas_ok(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(s));
}
}

void dense_gemm(void* cublas, const float* w, const float* x, float* y, int n_in, int rows, int n_tokens, int ldy) {
    const float one = 1.0f, zero = 0.0f;
    blas_ok(cublasSgemm(static_cast<cublasHandle_t>(cublas), CUBLAS_OP_T, CUBLAS_OP_N, rows, n_tokens, n_in, &one, w,
                        n_in, x, n_in, &zero, y, ldy), "dense_gemm");
}

size_t dense_prefill_attn_floats(int n_tokens, int n_ctx) {
    return (size_t) n_tokens * n_ctx + 2 * (size_t) n_ctx * HD;
}

void dense_attention_prefill(void* cublas, const float* q, const void* k_cache, const void* v_cache, int first,
                             int n_tokens, int n_head, int n_head_kv, float scale, bool q8, float* out, float* scratch,
                             void* stream) {
    auto* h = static_cast<cublasHandle_t>(cublas);
    auto* s = static_cast<cudaStream_t>(stream);
    const int keys = first + n_tokens, group = n_head / n_head_kv, kv_dim = n_head_kv * HD;
    const size_t row = dense_kv_row_bytes(kv_dim, q8);
    float* scores = scratch;
    float* kf = scratch + (size_t) n_tokens * keys;
    float* vf = kf + (size_t) keys * HD;
    const unsigned kv_blocks = (unsigned) (((size_t) keys * HD + 255) / 256);
    const float one = 1.0f, zero = 0.0f;
    auto head_f32 = [&](const void* cache, int g, float* dst) {
        const auto* c = static_cast<const uint8_t*>(cache);
        if (q8)
            kv_head_f32<true><<<kv_blocks, 256, 0, s>>>(c, row, kv_dim, g, keys, dst);
        else
            kv_head_f32<false><<<kv_blocks, 256, 0, s>>>(c, row, kv_dim, g, keys, dst);
    };
    for (int g = 0; g < n_head_kv; ++g) {
        head_f32(k_cache, g, kf);
        head_f32(v_cache, g, vf);
        for (int j = 0; j < group; ++j) {
            const size_t hd = (size_t) (g * group + j) * HD;

            blas_ok(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, keys, n_tokens, HD, &scale, kf, HD, q + hd, n_head * HD,
                                &zero, scores, keys), "attention scores");
            causal_softmax<<<n_tokens, 256, 0, s>>>(scores, keys, first);

            blas_ok(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, HD, n_tokens, keys, &one, vf, HD, scores, keys, &zero,
                                out + hd, n_head * HD), "attention values");
        }
    }
    check_launch("dense_attention_prefill");
}

}
