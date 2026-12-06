#pragma once

#include <cstddef>

namespace litor::kernels
{

    std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

    void native_mmvq_set_multi_exact(bool exact);
    bool native_mmvq_multi_exact();

    void native_mmvq_set_b6_rows(int mode);
    int native_mmvq_b6_rows();

    void native_quantize_q8_1(const float *x, void *x_q8_1, int n_in, int ncols,
                              void *stream);

    void native_swiglu_quantize_q8_1(const float *gate, const float *up, void *x_q8_1,
                                     int n_in, int ncols, void *stream);

    void native_q5_k_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    void native_q5_k_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_q2_0_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    void native_q2_0_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_q3_k_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    void native_q3_k_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_iq4_xs_mmvq(const void *weights, const void *x_q8_1, float *y,
                            int n_in, int n_out, int ncols, void *stream);

    void native_iq4_xs_f32(const void *weights, const float *x, void *scratch_q8_1,
                           float *y, int n_in, int n_out, int ncols, void *stream);

    void native_q4_k_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    void native_q4_k_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_q6_k_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    void native_q6_k_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_q4_0_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    void native_q4_0_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_q5_0_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    void native_q5_0_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_q8_0_mmvq(const void *weights, const void *x_q8_1, float *y,
                          int n_in, int n_out, int ncols, void *stream);

    bool native_q8_0_packed_enabled();
    bool native_q8_0_packed_eligible(int n_in, int n_out);
    void native_q8_0_pack_host(const void *gguf_blocks, void *out, int n_in, int n_out);
    void native_q8_0_packed_register(const void *gguf_weights, const void *packed, int n_in, int n_out);
    void native_q8_0_packed_unregister(const void *gguf_weights);
    bool native_q8_0_packed_lookup(const void *weights, const int8_t **qs, const void **d, int *n_in, int *n_out);

    bool native_q8_0_sm60_pack(const void *weights, int n_in, int n_out, const char *what);
    bool native_q8_0_sm60_pack_quiet(const void *weights, int n_in, int n_out, const char *what);

    bool native_q8_0_sm60_pack_in_place(void *weights, int n_in, int n_out, const char *what);
    void native_q8_0_sm60_release(const void *weights);

    bool native_q6_k_packed_enabled();
    bool native_q6_k_pack(const void *weights, int n_in, int n_out, const char *what);
    void native_q6_k_unpack(const void *weights);

    void native_q8_0_f32(const void *weights, const float *x, void *scratch_q8_1,
                         float *y, int n_in, int n_out, int ncols, void *stream);

    void native_iq4_nl_mmvq(const void *weights, const void *x_q8_1, float *y,
                            int n_in, int n_out, int ncols, void *stream);

    void native_iq4_nl_f32(const void *weights, const float *x, void *scratch_q8_1,
                           float *y, int n_in, int n_out, int ncols, void *stream);

    bool native_mmvq_supported(int ggml_type) noexcept;
    std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
    void native_mmvq(int ggml_type, const void *weights, const void *x_q8_1, float *y,
                     int n_in, int n_out, int ncols, void *stream);

    bool native_mmvq_pair(int ggml_type, const void *w1, const void *w2, const void *x_q8_1, float *y1, float *y2,
                          int n_in, int n_out, int ncols, void *stream);

    inline constexpr int NATIVE_MV_GROUP = 8;
    struct NativeMv
    {
        const void *w = nullptr;
        const void *x_q8_1 = nullptr;
        float *y = nullptr;
        int n_out = 0;
    };

    inline constexpr int NATIVE_MV_F32 = 4;
    struct NativeMvF32
    {
        const float *w = nullptr;
        const float *x = nullptr;
        float *y = nullptr;
        int n_out = 0;
    };
    bool native_mmvq_group(int ggml_type, const NativeMv *mv, int n, int n_in, void *stream,
                           const NativeMvF32 *f32 = nullptr, int n_f32 = 0);

    bool native_mmvq_group_cols(int ggml_type, const NativeMv *mvs, int count, int n_in, int ncols, void *stream);

    constexpr int native_q8_1_il_cp(int ncols) { return ncols <= 2 ? 2 : ncols <= 4 ? 4
                                                                                    : 8; }
    std::size_t native_q8_1_il_bytes(int n_in, int ncols);

    void native_quantize_q8_1_il(const float *x, void *x_q8_1, void *x_il, int n_in, int ncols, void *stream);
    void native_q8_1_interleave(const void *x_q8_1, void *x_il, int n_in, int ncols, void *stream);

    bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out);

    void native_mmvq_il(int ggml_type, const void *weights, const void *x_q8_1, const void *x_il, float *y, int n_in,
                        int n_out, int ncols, void *stream);

    int native_mmvq_il_rows_for(int cc, int ggml_type, int ncols, int n_out);

    void native_mmvq_il_tune(int rows);

    void native_mmvq_il_pf(int pf);

}
