#pragma once

#include <cstddef>
#include <cstdint>

namespace litor::kernels
{

    void q4_hc_init(const float *embd, float *res_hc, int n, int hc,
                    int n_tokens, void *stream);

    void q4_hc_norm(const float *res_hc, const float *gamma, float *xn, int n,
                    int hc, int n_tokens, float eps, void *stream);

    void q4_hc_down_silu(const float *lo_inj, float *lo, float *inj, int lr,
                         int hc, int n_tokens, bool fused, void *stream);

    void q4_hc_gate_mix(const float *xn, const float *gate, float *mixed, int n,
                        int hc, int n_tokens, void *stream);

    void q4_hc_combine(float *res_hc, const float *bo, const float *inj, int n,
                       int hc, int n_tokens, void *stream);

    void q4_hc_combine_norm(float *res_hc, const float *bo, const float *inj,
                            const float *gamma, float *xn, int n, int hc,
                            int n_tokens, float eps, void *stream);

    void q4_bf16_mm(const void *w_bf16, const float *x, float *y, int n_in,
                    int n_out, int n_tokens, void *cublas, void *x_bf16_scratch,
                    void *stream);

    void q4_f32_mm(const float *w_f32, const float *x, float *y, int n_in,
                   int n_out, int n_tokens, void *cublas, void *stream);

    void q4_f16_mm(const void *w_f16, const float *x, float *y, int n_in,
                   int n_out, int n_tokens, void *cublas, void *x_f16_scratch,
                   void *stream);

    void q4_ple_forward(const float *key, const float *val, const float *hidden,
                        const float *norm_key, const float *norm_query,
                        const float *norm_conv, const float *conv_w_f32,
                        float *conv_hist, float *out_hc, float *gated_scratch,
                        float *norm_scratch, int n, int hc, int kern, int dil,
                        int n_tokens, float eps, bool write_hist, void *stream);

    void q4_split_qkvz(const float *qkvz, float *qkv, float *z, int c_dim,
                       int v_dim, int n_tokens, void *stream);

    void q4_split_ba(const float *ba, float *alpha, float *beta, float *ab_out,
                     int n_v, int n_tokens, void *stream);

    void q4_gdn_norm_sigmoid(const float *o, const float *z, const float *gamma,
                             float *out, int n_v, int hs, int n_tokens,
                             float eps, void *stream);

    void q4_qsa_prep_pool(const float *idx_q_raw, const float *idx_k_raw,
                          const float *qn, const float *kn, float *q_out,
                          void *k_ring_f16, int ring_rows, void *k_pooled_f16,
                          const int32_t *pos, int n_tokens, int idx_h,
                          int idx_dim, int n_rot, int pool, float eps,
                          float rope_base, void *stream);

    void q4_qsa_select(const float *q_idx, const void *k_pooled_f16,
                       float *scores, int32_t *sel_cells, int32_t *sel_counts,
                       const int32_t *pos, int n_tokens, int max_pools,
                       int idx_h, int idx_dim, int pool, int top_k,
                       void *stream);

    size_t q4_sparse_attn_scratch_bytes(int n_tokens, int n_head, int max_sel);

    void q4_qsa_sparse_attn(const float *q, const void *k_cache,
                            const void *v_cache, const int32_t *sel_cells,
                            const int32_t *sel_counts, const int32_t *pos,
                            float *out, void *scratch, int n_tokens,
                            int max_sel, int n_head, int n_head_kv,
                            int head_dim, float scale, int kv_mode,
                            void *stream);

    void q4_moe_route(const float *logits, int32_t *ids, float *weights,
                      int n_expert, int n_used, int n_tokens, float prune_min,
                      bool renorm_l2, void *stream);

    void q4_moe_combine_shared(const float *parts, const float *weights,
                               const float *sh_out, const float *sh_gate_logit,
                               float *out, int n_embd, int n_used, int n_tokens,
                               void *stream);

    void q4_mtp_eh_prep(const float *tok_embd, const float *h_hc,
                        const float *enorm, const float *hnorm, float *eh_in,
                        int n_embd, int hc, int n_tokens, float eps,
                        void *stream);

    bool q4_has_bf16_tc();

    void q4_gemm_f16(void *cublas, const void *w_f16, const void *x_f16,
                     float *y_f32, int n_in, int n_out, int n_tokens);

    void q4_gemm_bf16(void *cublas, const void *w_bf16, const void *x_bf16,
                      float *y_f32, int n_in, int n_out, int n_tokens);

    void q4_f32_to_f16(const float *src, void *dst_f16, size_t n, void *stream);

    void q4_f32_to_bf16(const float *src, void *dst_bf16, size_t n,
                        void *stream);

    void q4_bf16_to_f16(const void *src_bf16, void *dst_f16, size_t n,
                        void *stream);

    void q4_scatter_rows(const float *src, const int32_t *dst_idx, float *dst,
                         int n_rows, int width, void *stream);

}
