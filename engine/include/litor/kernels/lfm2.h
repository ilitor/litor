#pragma once

#include <cstddef>
#include <cstdint>

#include "litor/kernels/inkling_base.h"

namespace litor::kernels
{

    fn lfm2_embed_rows(int ggml_type, const void *table, size_t row_bytes,
                       const i32 *tokens, int n_tok, int n_embd, float *out,
                       void *stream) -> void;

    fn lfm2_shortconv(const float *bcx, const float *conv_w, float *state,
                      const i32 *pos, float *out, int n_embd, int l_cache,
                      int n_tok, void *stream) -> void;

    fn lfm2_qk_norm_rope_store(float *q, const float *k, const float *v,
                               const float *q_norm, const float *k_norm,
                               u16 *k_cache, u16 *v_cache, const i32 *pos,
                               int n_head, int n_head_kv, int head_dim, float eps,
                               float freq_base, int n_tok, void *stream) -> void;

    fn lfm2_gqa_attn(const float *q, const u16 *k_cache, const u16 *v_cache,
                     const i32 *pos, float *out, int n_head, int n_head_kv,
                     int head_dim, int n_tok, void *stream) -> void;

    fn lfm2_moe_route(const float *logits, const float *bias, i32 *ids,
                      float *weights, int n_expert, int n_used, int n_tok,
                      void *stream) -> void;

    fn lfm2_moe_gate_up_swiglu(int g_type, int u_type, const void *gate_exps,
                               size_t g_stride, const void *up_exps,
                               size_t u_stride, const void *x_q8_1, const i32 *ids,
                               float *h_out, int n_in, int n_ff, int n_used,
                               void *stream) -> void;

    fn lfm2_moe_down_add(int d_type, const void *down_exps, size_t d_stride,
                         const void *h_q8_1, const i32 *ids, const float *weights,
                         float *residual, int n_ff, int n_embd, int n_used,
                         void *stream) -> void;

    fn lfm2_add(float *dst, const float *src, size_t n, void *stream) -> void;

    fn lfm2_silu_mul(const float *gate, const float *up, float *out, size_t n,
                     void *stream) -> void;

    fn lfm2_gather_rows(const float *src, const i32 *tok_ids, float *dst,
                        int n_embd, int count, void *stream) -> void;

    fn lfm2_scatter_weighted_add(const float *src, const i32 *tok_ids,
                                 const float *weights, float *dst, int n_embd,
                                 int count, void *stream) -> void;

}
