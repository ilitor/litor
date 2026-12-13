#pragma once

#include "litor/kernels/dense.hpp"
#include <cstddef>
#include <cstdint>

namespace litor::kernels
{

    struct qwen35_prefill_act
    {
        int8_t *q = nullptr;
        float *d = nullptr;
    };

    size_t qwen35_repacked_bytes(int ggml_type, int n_in, int n_out);
    void qwen35_repack(int ggml_type, const void *src, int n_in, int n_out,
                       void *dst);
    void qwen35_repack_q4_concat(const void *const *srcs, const int *n_outs,
                                 int n_parts, int n_in, void *dst);

    bool qwen35_q2_is_t128(const void *src, int n_in, int n_out);
    bool qwen35_is_t128(int ggml_type, const void *src, int n_in, int n_out);
    size_t qwen35_t128_bytes(int n_in, int n_out);
    void qwen35_repack_t128(const void *src, int n_in, int n_out, void *dst);
    void qwen35_repack_t128_concat(const void *const *srcs, const int *n_outs,
                                   int n_parts, int n_in, void *dst,
                                   int ggml_type = 42);
    void qwen35_repack_t128_rows(const void *src, int n_in, const int32_t *rows,
                                 int n_rows, void *dst, int ggml_type = 42);

    void qwen35_rms_norm(const float *x, const float *gamma, float *out, int n_cols,
                         int n_rows, float eps, void *stream);

    void qwen35_add_rms_norm(float *x, const float *a, const float *gamma,
                             float *out, int n_cols, int n_rows, float eps,
                             void *stream);

    void qwen35_add_rms_norm_f16(float *x, const void *a_f16, const float *gamma,
                                 float *out, int n_cols, int n_rows, float eps,
                                 void *stream);

    void qwen35_add_rms_norm_hadamard_quant(float *x, const float *a,
                                            const float *gamma, const float *signs,
                                            float *xn_opt, qwen35_prefill_act act,
                                            int n_embd, int n_tokens, float eps,
                                            void *stream);

    void qwen35_add_rms_norm_hadamard_quant_f16(float *x, const void *a_f16,
                                                const float *gamma,
                                                const float *signs,
                                                void *xn_f16_opt,
                                                qwen35_prefill_act act, int n_embd,
                                                int n_tokens, float eps,
                                                void *stream);

    void qwen35_rope(float *x, int rows, int head_dim, int n_rot, float rope_base,
                     const int32_t *pos, void *stream);

    size_t qwen35_kv_row_bytes(int kv_dim, int kv_mode);

    void qwen35_attn_prep_append(const float *q_full, const float *k_in,
                                 const float *v_in, const float *q_norm,
                                 const float *k_norm, float *q_out, void *k_cache,
                                 void *v_cache, const int32_t *pos, int n_tokens,
                                 int n_head, int n_head_kv, int head_dim, int n_rot,
                                 float eps, float rope_base, bool q8, void *stream);

    void qwen35_attn_prep_append_kv(const float *q_full, const float *k_in,
                                    const float *v_in, const float *q_norm,
                                    const float *k_norm, float *q_out,
                                    void *k_cache, void *v_cache,
                                    const int32_t *pos, int n_tokens, int n_head,
                                    int n_head_kv, int head_dim, int n_rot,
                                    float eps, float rope_base, int kv_mode,
                                    void *stream, int kv_ring_mask = 0);

    void qwen35_attn_prep_append_f16(const void *q_full_f16, const void *k_in_f16,
                                     const void *v_in_f16, const float *q_norm,
                                     const float *k_norm, float *q_out,
                                     void *k_cache, void *v_cache,
                                     const int32_t *pos, int n_tokens, int n_head,
                                     int n_head_kv, int head_dim, int n_rot,
                                     float eps, float rope_base, bool q8,
                                     void *stream);

    void qwen35_attn_prep_append_f16_kv(const void *q_full_f16,
                                        const void *k_in_f16,
                                        const void *v_in_f16, const float *q_norm,
                                        const float *k_norm, float *q_out,
                                        void *k_cache, void *v_cache,
                                        const int32_t *pos, int n_tokens,
                                        int n_head, int n_head_kv, int head_dim,
                                        int n_rot, float eps, float rope_base,
                                        int kv_mode, void *stream);

    void qwen35_attn_gate(const float *attn, const float *q_full, float *out,
                          int n_head_rows, int head_dim, void *stream);

    void qwen35_embed_inv_hadamard(int embd_type, const void *embd_table,
                                   size_t row_bytes, const int32_t *tokens,
                                   const float *signs, int n_tokens, int n_embd,
                                   float *out, void *stream);

    void qwen35_hadamard_quant_q128(const float *x, const float *signs, int perm_hd,
                                    int perm_nk, int perm_rep, qwen35_prefill_act a,
                                    int n_in, int n_tokens, void *stream);

    void qwen35_swiglu_hadamard_quant_q128(const float *gate, const float *up,
                                           const float *signs, qwen35_prefill_act a,
                                           int n_in, int n_tokens, void *stream);

    void qwen35_swiglu_hadamard_quant_q128_f16(const void *gate_f16,
                                               const void *up_f16,
                                               const float *signs,
                                               qwen35_prefill_act a, int n_in,
                                               int n_tokens, void *stream);

    void qwen35_gdn_norm_hadamard_quant_q128(const float *o, const float *z,
                                             const float *gamma, const float *signs,
                                             int nk, int nv, bool grouped,
                                             qwen35_prefill_act a, int n_tokens,
                                             float eps, void *stream);

    void qwen35_gdn_norm_hadamard_quant_q128_f16(const float *o, const void *z_f16,
                                                 const float *gamma,
                                                 const float *signs, int nk, int nv,
                                                 bool grouped, qwen35_prefill_act a,
                                                 int n_tokens, float eps,
                                                 void *stream);

    void qwen35_attn_gate_hadamard_quant_q128(const float *attn,
                                              const float *q_full,
                                              const float *signs,
                                              qwen35_prefill_act a, int n_head,
                                              int head_dim, int n_tokens,
                                              void *stream);

    void qwen35_attn_gate_hadamard_quant_q128_f16(const float *attn,
                                                  const void *q_full_f16,
                                                  const float *signs,
                                                  qwen35_prefill_act a, int n_head,
                                                  int head_dim, int n_tokens,
                                                  void *stream);

    void qwen35_gemv_t128_imma(const void *w, qwen35_prefill_act a, float *y0,
                               int n0, float *y1, int n1, float *y2, int n_in,
                               int n_out, int ncols, void *stream);

    void qwen35_imma_t128(const void *w, qwen35_prefill_act a, float *y0, int n0,
                          float *y1, int n1, float *y2, int n_in, int n_out,
                          int n_tokens, void *stream);

    void qwen35_imma_t128_f16(const void *w, qwen35_prefill_act a, void *y0_f16,
                              int n0, void *y1_f16, int n1, void *y2_f16, int n_in,
                              int n_out, int n_tokens, void *stream);

    void qwen35_gemv_q4_0r(const void *w, DenseAct a, float *y0, int n0, float *y1,
                           int n1, float *y2, int n_in, int n_out, int ncols,
                           void *stream);

    void qwen35_gemv_ab_f16(const void *w_ab_f16, const float *x, float *alpha,
                            float *beta, int n_in, int nv, int ncols, void *stream);

    void qwen35_gemm_ab_f16(const void *w_ab_f16, const float *x, float *ab,
                            int n_in, int nv, int n_tokens, void *stream);

    void qwen35_gemm_ab_f16_h(const void *w_ab_f16, const void *x_f16, float *ab,
                              int n_in, int nv, int n_tokens, void *stream);

    void qwen35_conv_prefill(float *hist, const float *qkv, const float *w,
                             float *out, int c_dim, int n_tokens, void *stream,
                             int qkv_stride = 0);

    void qwen35_conv_prefill_f16(float *hist, const void *qkv_f16, const float *w,
                                 void *out_f16, int c_dim, int n_tokens,
                                 void *stream);

    void qwen35_dequant_q4_0r_f16(const void *w, int row0, int rows, int n_in,
                                  int n_all, void *out_f16, void *stream);

    void qwen35_f32_to_f16(const float *src, void *dst_f16, size_t n, void *stream);

    void qwen35_gemm_f16(void *cublas, const void *w_f16, const void *x_f16,
                         float *y_f32, int n_in, int rows, int n_tokens, int ldy);

    void qwen35_attention_decode(const float *q, const void *k_cache,
                                 const void *v_cache, const int32_t *pos,
                                 float *out, int n_tokens, int n_head,
                                 int n_head_kv, int n_ctx, float scale, bool q8,
                                 void *scratch, void *stream);

    void qwen35_attention_decode_kv(const float *q, const void *k_cache,
                                    const void *v_cache, const int32_t *pos,
                                    float *out, int n_tokens, int n_head,
                                    int n_head_kv, int n_ctx, float scale,
                                    int kv_mode, void *scratch, void *stream);

    void qwen35_attention_prefill(const float *q, const void *k_cache,
                                  const void *v_cache, int first, int n_tokens,
                                  int n_head, int n_head_kv, float scale, bool q8,
                                  float *out, void *stream);

    void qwen35_attention_prefill_kv(const float *q, const void *k_cache,
                                     const void *v_cache, int first, int n_tokens,
                                     int n_head, int n_head_kv, float scale,
                                     int kv_mode, float *out, void *stream);

    void qwen35_gdn_prefill(float *state, float *conv, const float *ab,
                            const float *dt, const float *ssm_a, float *out,
                            int n_tokens, int h_k, int h_v, float eps,
                            void *stream);

    void qwen35_gdn_prefill_f16(float *state, void *conv_f16, const float *ab,
                                const float *dt, const float *ssm_a, float *out,
                                int n_tokens, int h_k, int h_v, float eps,
                                void *stream);

}
