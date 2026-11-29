#include "litor/kernels/clipstral.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace litor::kernels
{
namespace
{

cx int sdpa_bk = 16;
cx float neg_inf = -std::numeric_limits<float>::infinity();

fn check_cuda(const char* what) -> void
{
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": "
                                 + cudaGetErrorString(e));
}

__device__ __forceinline__ fn warp_sum(float v) -> float
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ fn bf16_to_f16_kernel(const u16* __restrict__ src,
                                 u16* __restrict__ dst, size_t n) -> void
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float f = __uint_as_float((u32) src[i] << 16);
    dst[i] = __half_as_ushort(__float2half_rn(f));
}

__global__ fn layernorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               const float* __restrict__ b,
                               float* __restrict__ y, int dim, float eps)
    -> void
{
    const int row = blockIdx.x;
    const float* xr = x + (size_t) row * dim;
    float* yr = y + (size_t) row * dim;

    __shared__ float s_sum[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        sum += xr[i];
    sum = warp_sum(sum);
    if (lane == 0)
        s_sum[warp] = sum;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float v = threadIdx.x < (blockDim.x >> 5) ? s_sum[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0)
            s_sum[0] = v / (float) dim;
    }
    __syncthreads();
    const float mean = s_sum[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
    {
        const float d = xr[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    if (lane == 0)
        s_sum[warp] = var;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float v = threadIdx.x < (blockDim.x >> 5) ? s_sum[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0)
            s_sum[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ fn add_bias_kernel(float* __restrict__ x,
                              const float* __restrict__ b, int dim, int n_tok)
    -> void
{
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n_tok * dim;
    if (idx >= total)
        return;
    x[idx] += b[idx % dim];
}

__global__ fn gelu_kernel(float* __restrict__ x, size_t n) -> void
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
}

__global__ fn rope_1d_kernel(float* __restrict__ q, float* __restrict__ k,
                             int n_tok, int n_head, int head_dim, float theta)
    -> void
{
    const int half = head_dim / 2;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n_tok * n_head * half;
    if (idx >= total)
        return;
    const int p = (int) (idx % half);
    const size_t th = idx / half;
    const int t = (int) (th / n_head);
    const double inv_f =
        pow((double) theta, -2.0 * (double) p / (double) head_dim);
    const float ang = (float) ((double) t * inv_f);
    float s, c;
    sincosf(ang, &s, &c);
    const size_t base = th * head_dim + 2 * p;
    const float q0 = q[base], q1 = q[base + 1];
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;
    const float k0 = k[base], k1 = k[base + 1];
    k[base] = k0 * c - k1 * s;
    k[base + 1] = k0 * s + k1 * c;
}

__global__ fn rope_2d_kernel(float* __restrict__ q, float* __restrict__ k,
                             int gh, int gw, int n_head, int head_dim,
                             float theta) -> void
{
    const int half = head_dim / 2;
    const int quarter = head_dim / 4;
    const int n_tok = gh * gw;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n_tok * n_head * half;
    if (idx >= total)
        return;
    const int p = (int) (idx % half);
    const size_t th = idx / half;
    const int t = (int) (th / n_head);
    const int row = t / gw;
    const int col = t % gw;
    const bool is_h = p < quarter;
    const int f_idx = is_h ? (2 * p) : (2 * (p - quarter) + 1);
    const int pos = is_h ? row : col;
    const double inv_f =
        pow((double) theta, -2.0 * (double) f_idx / (double) head_dim);
    const float ang = (float) ((double) pos * inv_f);
    float s, c;
    sincosf(ang, &s, &c);
    const size_t base = th * head_dim + 2 * p;
    const float q0 = q[base], q1 = q[base + 1];
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;
    const float k0 = k[base], k1 = k[base + 1];
    k[base] = k0 * c - k1 * s;
    k[base + 1] = k0 * s + k1 * c;
}

__global__ fn rope_3d_kernel(float* __restrict__ q, float* __restrict__ k,
                             int n_frames, int gh, int gw, int n_head,
                             int head_dim, float theta) -> void
{
    const int half = head_dim / 2;
    const int n_h = half / 3;
    const int n_w = half / 3;
    const int n_t = half - n_h - n_w;
    const int n_patches = gh * gw;
    const int n_tok = n_frames * n_patches;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n_tok * n_head * half;
    if (idx >= total)
        return;
    const int p = (int) (idx % half);
    const size_t th = idx / half;
    const int tok = (int) (th / n_head);
    const int t_pos = tok / n_patches;
    const int p_idx = tok % n_patches;
    const int h_pos = p_idx / gw;
    const int w_pos = p_idx % gw;

    int pos = 0, fi = 0, nf = 1;
    if (p < n_t)
    {
        pos = t_pos;
        fi = p;
        nf = n_t;
    }
    else if (p < n_t + n_h)
    {
        pos = h_pos;
        fi = p - n_t;
        nf = n_h;
    }
    else
    {
        pos = w_pos;
        fi = p - n_t - n_h;
        nf = n_w;
    }
    const double inv_f = pow((double) theta, -(double) fi / (double) nf);
    const float ang = (float) ((double) pos * inv_f);
    float s, c;
    sincosf(ang, &s, &c);
    const size_t base = th * head_dim;
    const float q0 = q[base + p], q1 = q[base + p + half];
    q[base + p] = q0 * c - q1 * s;
    q[base + p + half] = q0 * s + q1 * c;
    const float k0 = k[base + p], k1 = k[base + p + half];
    k[base + p] = k0 * c - k1 * s;
    k[base + p + half] = k0 * s + k1 * c;
}

__global__ fn sdpa_kernel(const float* __restrict__ q,
                          const float* __restrict__ k,
                          const float* __restrict__ v, float* __restrict__ out,
                          int seqlen, int n_head, int head_dim, bool causal,
                          float scale) -> void
{
    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_v = smem + sdpa_bk * head_dim;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_pos = blockIdx.x * 4 + warp;
    const int h = blockIdx.y;
    const bool active = q_pos < seqlen;
    const int n_reg = head_dim / 32;

    float qv[8];
    float acc[8];
    for (int d = 0; d < n_reg; ++d)
    {
        qv[d] = active ? q[((size_t) q_pos * n_head + h) * head_dim + lane
                           + d * 32]
                       : 0.0f;
        acc[d] = 0.0f;
    }

    float m_val = neg_inf;
    float l_val = 0.0f;
    const int q_end_blk = min(seqlen, (int) (blockIdx.x * 4 + 4));
    const int kv_lim_blk = causal ? q_end_blk : seqlen;
    const int my_lim = causal ? (q_pos + 1) : seqlen;

    for (int j0 = 0; j0 < kv_lim_blk; j0 += sdpa_bk)
    {
        const int tile_n = min(sdpa_bk, kv_lim_blk - j0);
        const int elems = tile_n * head_dim;
        for (int idx = threadIdx.x; idx < elems; idx += blockDim.x)
        {
            const int r = idx / head_dim;
            const int c = idx % head_dim;
            const size_t off = ((size_t) (j0 + r) * n_head + h) * head_dim + c;
            s_k[idx] = k[off];
            s_v[idx] = v[off];
        }
        __syncthreads();

        if (active)
        {
            const int my_tile = min(tile_n, max(0, my_lim - j0));
            for (int r = 0; r < my_tile; ++r)
            {
                const float* kr = s_k + r * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < n_reg; ++d)
                    dot += qv[d] * kr[lane + d * 32];
                const float score = warp_sum(dot) * scale;
                const float m_new = fmaxf(m_val, score);
                const float alpha =
                    isinf(m_val) ? 0.0f : expf(m_val - m_new);
                const float p = expf(score - m_new);
                l_val = l_val * alpha + p;
                const float* vr = s_v + r * head_dim;
                for (int d = 0; d < n_reg; ++d)
                    acc[d] = acc[d] * alpha + p * vr[lane + d * 32];
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (active)
    {
        const float inv_l = 1.0f / l_val;
        float* dst = out + ((size_t) q_pos * n_head + h) * head_dim;
        for (int d = 0; d < n_reg; ++d)
            dst[lane + d * 32] = acc[d] * inv_l;
    }
}

__global__ fn patch_im2col_kernel(const float* __restrict__ img,
                                  float* __restrict__ patches, int h, int w,
                                  int gh, int gw, int p) -> void
{
    const int patch_dim = 3 * p * p;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) gh * gw * patch_dim;
    if (idx >= total)
        return;
    const int k = (int) (idx % patch_dim);
    const int p_idx = (int) (idx / patch_dim);
    const int pr = p_idx / gw;
    const int pc = p_idx % gw;
    const int pp = p * p;
    const int c = k / pp;
    const int rem = k % pp;
    const int kh = rem / p;
    const int kw = rem % p;
    const int y = pr * p + kh;
    const int x = pc * p + kw;
    patches[idx] = img[((size_t) c * h + y) * w + x];
}

__global__ fn patch_merge_unfold_kernel(const float* __restrict__ x,
                                        float* __restrict__ out, int gh, int gw,
                                        int dim, int s) -> void
{
    const int mh = gh / s;
    const int mw = gw / s;
    const int ss = s * s;
    const int out_dim = dim * ss;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) mh * mw * out_dim;
    if (idx >= total)
        return;
    const int k = (int) (idx % out_dim);
    const int l = (int) (idx / out_dim);
    const int mr = l / mw;
    const int mc = l % mw;
    const int c = k / ss;
    const int rem = k % ss;
    const int kh = rem / s;
    const int kw = rem % s;
    const int r = mr * s + kh;
    const int col = mc * s + kw;
    out[idx] = x[((size_t) r * gw + col) * dim + c];
}

__global__ fn amax_pool_kernel(const float* __restrict__ x,
                               float* __restrict__ out, int n_tok, int dim)
    -> void
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim)
        return;
    float mx = x[c];
    for (int t = 1; t < n_tok; ++t)
        mx = fmaxf(mx, x[(size_t) t * dim + c]);
    out[c] = mx;
}

__global__ fn l2_normalize_kernel(float* __restrict__ x, int dim) -> void
{
    __shared__ float s_sum[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
    {
        const float v = x[i];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0)
        s_sum[warp] = sq;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float v = threadIdx.x < (blockDim.x >> 5) ? s_sum[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0)
            s_sum[0] = 1.0f / fmaxf(sqrtf(v), 1e-12f);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        x[i] *= inv;
}

}

fn clipstral_bf16_to_f16(const u16* src, u16* dst, size_t n, void* stream)
    -> void
{
    if (!n)
        return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0,
                         (cudaStream_t) stream>>>(src, dst, n);
    check_cuda("clipstral_bf16_to_f16");
}

fn clipstral_layernorm(const float* x, const float* w, const float* b, float* y,
                       int dim, int n_tok, float eps, void* stream) -> void
{
    if (n_tok <= 0)
        return;
    layernorm_kernel<<<(unsigned) n_tok, 256, 0, (cudaStream_t) stream>>>(
        x, w, b, y, dim, eps);
    check_cuda("clipstral_layernorm");
}

fn clipstral_add_bias(float* x, const float* b, int dim, int n_tok,
                      void* stream) -> void
{
    const size_t total = (size_t) n_tok * dim;
    if (!total)
        return;
    add_bias_kernel<<<(unsigned) ((total + 255) / 256), 256, 0,
                      (cudaStream_t) stream>>>(x, b, dim, n_tok);
    check_cuda("clipstral_add_bias");
}

fn clipstral_gelu(float* x, size_t n, void* stream) -> void
{
    if (!n)
        return;
    gelu_kernel<<<(unsigned) ((n + 255) / 256), 256, 0,
                  (cudaStream_t) stream>>>(x, n);
    check_cuda("clipstral_gelu");
}

fn clipstral_rope_1d(float* q, float* k, int n_tok, int n_head, int head_dim,
                     float theta, void* stream) -> void
{
    const size_t total = (size_t) n_tok * n_head * (head_dim / 2);
    if (!total)
        return;
    rope_1d_kernel<<<(unsigned) ((total + 255) / 256), 256, 0,
                     (cudaStream_t) stream>>>(q, k, n_tok, n_head, head_dim,
                                              theta);
    check_cuda("clipstral_rope_1d");
}

fn clipstral_rope_2d(float* q, float* k, int gh, int gw, int n_head,
                     int head_dim, float theta, void* stream) -> void
{
    const size_t total = (size_t) gh * gw * n_head * (head_dim / 2);
    if (!total)
        return;
    rope_2d_kernel<<<(unsigned) ((total + 255) / 256), 256, 0,
                     (cudaStream_t) stream>>>(q, k, gh, gw, n_head, head_dim,
                                              theta);
    check_cuda("clipstral_rope_2d");
}

fn clipstral_rope_3d(float* q, float* k, int n_frames, int gh, int gw,
                     int n_head, int head_dim, float theta, void* stream)
    -> void
{
    const size_t total =
        (size_t) n_frames * gh * gw * n_head * (head_dim / 2);
    if (!total)
        return;
    rope_3d_kernel<<<(unsigned) ((total + 255) / 256), 256, 0,
                     (cudaStream_t) stream>>>(q, k, n_frames, gh, gw, n_head,
                                              head_dim, theta);
    check_cuda("clipstral_rope_3d");
}

fn clipstral_sdpa(const float* q, const float* k, const float* v, float* out,
                  int seqlen, int n_head, int head_dim, bool causal,
                  void* stream) -> void
{
    if (seqlen <= 0)
        return;
    if (head_dim <= 0 || head_dim > 256 || head_dim % 32 != 0)
        throw std::runtime_error("clipstral_sdpa: unsupported head_dim");
    const dim3 grid((unsigned) ((seqlen + 3) / 4), (unsigned) n_head);
    const size_t smem = (size_t) 2 * sdpa_bk * head_dim * sizeof(float);
    const float scale = 1.0f / std::sqrt((float) head_dim);
    sdpa_kernel<<<grid, 128, smem, (cudaStream_t) stream>>>(
        q, k, v, out, seqlen, n_head, head_dim, causal, scale);
    check_cuda("clipstral_sdpa");
}

fn clipstral_patch_im2col(const float* img, float* patches, int h, int w,
                          int patch_size, void* stream) -> void
{
    const int gh = h / patch_size;
    const int gw = w / patch_size;
    const size_t total = (size_t) gh * gw * 3 * patch_size * patch_size;
    if (!total)
        return;
    patch_im2col_kernel<<<(unsigned) ((total + 255) / 256), 256, 0,
                          (cudaStream_t) stream>>>(img, patches, h, w, gh, gw,
                                                   patch_size);
    check_cuda("clipstral_patch_im2col");
}

fn clipstral_patch_merge_unfold(const float* x, float* out, int gh, int gw,
                                int dim, int merge, void* stream) -> void
{
    const size_t total = (size_t) gh * gw * dim;
    if (!total)
        return;
    patch_merge_unfold_kernel<<<(unsigned) ((total + 255) / 256), 256, 0,
                                (cudaStream_t) stream>>>(x, out, gh, gw, dim,
                                                         merge);
    check_cuda("clipstral_patch_merge_unfold");
}

fn clipstral_amax_pool(const float* x, float* out, int n_tok, int dim,
                       void* stream) -> void
{
    if (n_tok <= 0 || dim <= 0)
        return;
    amax_pool_kernel<<<(unsigned) ((dim + 255) / 256), 256, 0,
                       (cudaStream_t) stream>>>(x, out, n_tok, dim);
    check_cuda("clipstral_amax_pool");
}

fn clipstral_l2_normalize(float* x, int dim, void* stream) -> void
{
    if (dim <= 0)
        return;
    l2_normalize_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x, dim);
    check_cuda("clipstral_l2_normalize");
}

}
