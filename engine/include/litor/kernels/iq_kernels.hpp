#pragma once

#include <cstddef>
#include <cstdint>

namespace litor::kernels
{

    bool iq_supported(int ggml_type) noexcept;

    bool embed_type_supported(int ggml_type) noexcept;

    size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

    void quantize_q8_1_rows(const float *x, int64_t n_rows, int64_t n_cols, void *y, void *stream);

    void iq_mmvq(int ggml_type, const void *w, const void *x_q8_1, float *y, int n_in, int n_out, int ncols, void *stream);

    void iq_dequant_f16(int ggml_type, const void *src, int64_t n, uint16_t *dst, void *stream, const float *scale = nullptr);
    void iq_dequant_f32(int ggml_type, const void *src, int64_t n, float *dst, void *stream);

    void iq_embed_rows(int ggml_type, const void *table, size_t row_bytes, const int32_t *tokens, int64_t n_tok,
                       int64_t n_embd, float *out, void *stream);

    void iq_dequant_gu_f16(int ggml_type, const void *gate, const void *up, int64_t n_ff, int64_t n_embd, uint16_t *dst,
                           void *stream, const float *tail = nullptr);

    struct NativeExpertLayout
    {
        int gu_type = -1, d_type = -1;
        int64_t n_embd = 0, n_ff = 0;
        size_t gu_row = 0, d_row = 0;
        size_t up_off = 0, down_off = 0;
        size_t bytes = 0;
        size_t tail_off = 0;

        int had_block = 0;
        bool gu_nib = false;

        const float *d_signs = nullptr;
    };
    NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);

    NativeExpertLayout native_expert_layout_nib(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
    bool native_expert_nib_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

    bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

    size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);

    constexpr int kXmxGroupMax = 16;
    void iq_xmx_grouped(int ty, const uint8_t * const * a, const uint8_t * const * b, const int32_t *cnt, int n,
                        const uint16_t *X, float *Y, int N, int K, void *stream);

    void native_expert_grouped(const NativeExpertLayout &L, const unsigned long long *grp_ptr, const int32_t *grp_start,
                               const int32_t *n_groups, const int32_t *ent_dst, const int32_t *ent_tok, int64_t cap_groups,
                               int64_t cap_entries, const void *x_q8_1, void *scratch, float *out, void *stream,
                               int64_t grid_groups = 0);

    bool native_expert_i8_supported(const NativeExpertLayout &L) noexcept;

    bool native_expert_i8_prompt(const NativeExpertLayout &L, int64_t group_entries) noexcept;

    bool native_expert_i8_by_default() noexcept;

    void native_expert_i8_set_mmq_free() noexcept;

    int native_expert_i8_few_rows_limit() noexcept;

    size_t native_expert_i8_smem_limit() noexcept;

    struct NativeExpertI8Launch
    {
        int tile;
        size_t gu_bytes, down_bytes;
        int gu_err, down_err;
    };
    NativeExpertI8Launch native_expert_i8_last_launch() noexcept;

    int native_expert_i8_probe_launch(size_t bytes) noexcept;

    size_t native_expert_i8_scratch_bytes(int64_t cap_entries, int64_t cap_groups, int64_t n_ff);

    void native_expert_i8_quantize(const float *x, int64_t n_rows, int64_t n_cols, void *y, void *stream);

    constexpr size_t kI8PutRecordMax = 512;
    bool native_expert_i8_put_record(void *dst, const void *src, size_t bytes, void *stream);
    void native_expert_i8(const NativeExpertLayout &L, const unsigned long long *grp_ptr, const int32_t *grp_start, const int32_t *n_groups,
                          const int32_t *ent_dst, const int32_t *ent_tok, int64_t cap_groups, int64_t cap_entries, const void *x_q8_1,
                          void *scratch, float *out, void *stream);

    void native_grouped_set_v1(bool v1);

    void native_expert_nib_set_variant(int v);

    bool native_expert_nib_variant_attr(int v, int gu_type, int *regs, int *local_bytes, int *blocks_per_sm);

    void native_expert_set_mode(int mode, int phase);

    void hadamard_rows(const float *x, float *y, int64_t rows, int64_t width, int block, const float *signs, void *stream);
    void hadamard_rows_f16(uint16_t *x, int64_t rows, int64_t width, int block, const float *signs, void *stream);

    const float *hadamard_device_signs(const float *host, int width);

    void native_expert_set_expdec(int on);
    int native_expert_expdec();

    struct NativeExpertExpdecParams
    {
        int gu_rows_per_lane = 0, down_rows_per_lane = 0, gu_min_blocks_per_sm = 0, down_iq4_nl = -1, down = -1;
        int gu_rows_per_block = -1, down_rows_per_block = -1, min_blocks = 0;
    };
    void native_expert_set_expdec_params(const NativeExpertExpdecParams &p);
    NativeExpertExpdecParams native_expert_expdec_params();

    bool native_expert_expdec_takes(const NativeExpertLayout &L, bool &gu, bool &down);

    bool gemm_iq_f16_grouped(int ty, const void *W, size_t expert_bytes, int n_out, int K, const void *X, int ldx,
                             const int32_t *bounds, int n_experts, int max_rows, float *Y, int ldy, void *stream);
    void iq_set_old_kernels(bool old);
    bool iq_old_kernels();

}
