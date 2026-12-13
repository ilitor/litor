#pragma once

#include <cstddef>
#include <cstdint>

namespace litor::kernels
{

    struct DenseAct
    {
        int8_t *q = nullptr;
        float *d = nullptr;
        int32_t *s16 = nullptr;
    };
    size_t dense_act_bytes(int n, int ncols);
    DenseAct dense_act_view(void *buffer, int n, int ncols);
    void dense_quantize(const float *x, DenseAct a, int n, int ncols, void *stream);

    void dense_swiglu_quantize(const float *gate, const float *up, DenseAct a, int n, int ncols, void *stream);

    bool dense_repackable(int ggml_type) noexcept;

    bool dense_gemv_runs(int ggml_type) noexcept;

    bool dense_dequant_runs(int ggml_type) noexcept;
    size_t dense_repacked_bytes(int ggml_type, int n_in, int n_out);

    void dense_repack(int ggml_type, const void *gguf_rows, int n_in, int n_out, void *out);

    struct DenseMat
    {
        int type = 0;
        const void *data = nullptr;
        int n_in = 0, n_out = 0;
        const int32_t *rows = nullptr;
        int n_all = 0;
    };

    void dense_gemv(const DenseMat &w, DenseAct a, float *y, int ncols, void *stream);

    inline constexpr int DENSE_HEAD_DIM = 256;
    inline constexpr int DENSE_ATTN_CHUNK = 256;
    inline constexpr int DENSE_MAX_GROUP = 8;

    void dense_stage_step(const int32_t *src_tokens, const int32_t *first_pos, int offset, int n_tokens, int32_t *tokens,
                          int32_t *pos, int32_t *q_rows, int n_head, int32_t *k_rows, int n_head_kv, void *stream);

    void dense_row_norm(const float *src, int src_stride, const float *gamma, float *dst, int dst_stride, int width,
                        int rows, float eps, void *stream);

    void dense_select_row(const float *src, const int32_t *index, int bias, float *dst, int width, void *stream);

    void dense_conv_window(const float *history, const float *x, const float *weights, float *out, int channels,
                           int n_tokens, void *stream);

    void dense_conv_window_commit(float *history, const float *x, const float *weights, float *out, int channels,
                                  int n_tokens, void *stream);

    void dense_conv_commit(float *history, const float *x, const int32_t *n_keep, int n_tokens, int channels,
                           void *stream);

    void dense_gdn(float *state, const float *conv, const float *alpha, const float *beta, const float *dt,
                   const float *ssm_a, float *out, int n_tokens, const int32_t *n_keep, bool write_state, int h_k,
                   int h_v, float eps, void *stream);

    void dense_accept(const int32_t *window, const int32_t *picks, int n_tokens, const int32_t *pos, int eos,
                      const int32_t *cap, int32_t *n_keep, int32_t *last_pos, int32_t *emitted, void *stream);

    void dense_advance(int32_t *window, const int32_t *picks, const int32_t *n_keep, int32_t *pos, void *stream);

    void dense_lookup(const int32_t *index, const int32_t *table, int32_t *out, void *stream);

    void dense_gdn_out_norm(const float *o, const float *z, const float *gamma, float *dst, int width, int rows,
                            float eps, void *stream);

    size_t dense_kv_row_bytes(int kv_dim, bool q8);

    void dense_kv_append(void *k_cache, void *v_cache, const float *k, const float *v, const int32_t *pos,
                         int n_tokens, int kv_dim, bool q8, void *stream);

    size_t dense_attn_scratch_bytes(int n_tokens, int n_head, int n_ctx);

    void dense_attention(const float *q, const void *k_cache, const void *v_cache, const int32_t *pos,
                         float *out, int n_tokens, int n_head, int n_head_kv, int n_ctx, float scale, bool q8,
                         void *scratch, void *stream);

    void dense_dequant(const DenseMat &w, int row0, int rows, float *out, void *stream);

    void dense_swiglu(const float *gate, const float *up, float *out, size_t n, void *stream);

    void *dense_cublas_create(void *stream);
    void dense_cublas_destroy(void *cublas);

    void dense_gemm(void *cublas, const float *w, const float *x, float *y, int n_in, int rows, int n_tokens, int ldy);

    size_t dense_prefill_attn_floats(int n_tokens, int n_ctx);

    void dense_attention_prefill(void *cublas, const float *q, const void *k_cache, const void *v_cache, int first,
                                 int n_tokens, int n_head, int n_head_kv, float scale, bool q8, float *out, float *scratch,
                                 void *stream);

}
