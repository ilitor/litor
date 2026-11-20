#pragma once

#include <cstdint>

namespace litor::kernels
{

    void dequant_bf16(int ggml_type, const void *blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t *out,
                      void *stream);

    bool dequant_f16_ld(int ggml_type, const void *blocks, int64_t row0, int64_t rows, int64_t cols, int64_t ld,
                        uint16_t *out, void *stream);

    void dequant_set_wide(int mode);

}
