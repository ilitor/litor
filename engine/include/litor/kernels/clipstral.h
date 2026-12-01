#pragma once

#include <cstddef>
#include <cstdint>

#include "litor/kernels/inkling_base.h"

namespace litor::kernels
{

    fn clipstral_bf16_to_f16(const u16 *src, u16 *dst, size_t n, void *stream)
        -> void;

    fn clipstral_layernorm(const float *x, const float *w, const float *b, float *y,
                           int dim, int n_tok, float eps, void *stream) -> void;

    fn clipstral_add_bias(float *x, const float *b, int dim, int n_tok,
                          void *stream) -> void;

    fn clipstral_gelu(float *x, size_t n, void *stream) -> void;

    fn clipstral_rope_1d(float *q, float *k, int n_tok, int n_head, int head_dim,
                         float theta, void *stream) -> void;

    fn clipstral_rope_2d(float *q, float *k, int gh, int gw, int n_head,
                         int head_dim, float theta, void *stream) -> void;

    fn clipstral_rope_3d(float *q, float *k, int n_frames, int gh, int gw,
                         int n_head, int head_dim, float theta, void *stream)
        -> void;

    fn clipstral_sdpa(const float *q, const float *k, const float *v, float *out,
                      int seqlen, int n_head, int head_dim, bool causal,
                      void *stream) -> void;

    fn clipstral_patch_im2col(const float *img, float *patches, int h, int w,
                              int patch_size, void *stream) -> void;

    fn clipstral_patch_merge_unfold(const float *x, float *out, int gh, int gw,
                                    int dim, int merge, void *stream) -> void;

    fn clipstral_amax_pool(const float *x, float *out, int n_tok, int dim,
                           void *stream) -> void;

    fn clipstral_l2_normalize(float *x, int dim, void *stream) -> void;

}
