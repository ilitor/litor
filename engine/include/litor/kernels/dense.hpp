#pragma once

#include <cstddef>
#include <cstdint>

namespace litor::kernels
{

    bool dense_dequant_runs(int ggml_type) noexcept;

    inline constexpr int DENSE_HEAD_DIM = 256;
    inline constexpr int DENSE_ATTN_CHUNK = 256;
    inline constexpr int DENSE_MAX_GROUP = 8;

    void dense_gdn_out_norm(const float *o, const float *z, const float *gamma, float *dst, int width, int rows,
                            float eps, void *stream);

    void dense_kv_append(void *k_cache, void *v_cache, const float *k, const float *v, const int32_t *pos,
                         int n_tokens, int kv_dim, bool q8, void *stream);

    void dense_attention(const float *q, const void *k_cache, const void *v_cache, const int32_t *pos,
                         float *out, int n_tokens, int n_head, int n_head_kv, int n_ctx, float scale, bool q8,
                         void *scratch, void *stream);

    void dense_gemm(void *cublas, const float *w, const float *x, float *y, int n_in, int rows, int n_tokens, int ldy);

    size_t dense_prefill_attn_floats(int n_tokens, int n_ctx);

    void dense_attention_prefill(void *cublas, const float *q, const void *k_cache, const void *v_cache, int first,
                                 int n_tokens, int n_head, int n_head_kv, float scale, bool q8, float *out, float *scratch,
                                 void *stream);

}
