#pragma once

#include <cstdint>

namespace litor::kernels
{

    void quantize_q8_0(const float *x, uint8_t *blocks, int64_t n, void *stream);

    void quantize_q8_0_scaled(const float *x, uint8_t *blocks, float *scales, int64_t n, void *stream);

    void swilu_quantize_q8_0(const float *gate, const float *up, float *gate_out, int64_t n, int swilu_kind,
                             uint8_t *blocks, void *stream);

    void swilu_quantize_q8_0_scaled(const float *gate, const float *up, float *gate_out, int64_t n, int swilu_kind,
                                    uint8_t *blocks, float *scales, void *stream);

    void swilu_quantize_q8_K(const float *gate, const float *up, float *gate_out, int64_t n, int swilu_kind,
                             uint8_t *blocks, void *stream);

    void quantize_act_images(const float *x, int64_t n, uint8_t *q8_0_blocks, uint8_t *q8_K_blocks,
                             uint16_t *bf16, void *stream);

    void dequant_q8_0(const uint8_t *blocks, float *x, int64_t n, void *stream);

    void quantize_q8_K(const float *x, uint8_t *blocks, int64_t n, void *stream);

    void dequant_q8_K(const uint8_t *blocks, float *x, int64_t n, void *stream);

}
