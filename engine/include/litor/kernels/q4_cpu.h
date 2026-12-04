#pragma once

#include <cstddef>
#include <cstdint>

namespace litor::kernels
{
    auto q4_cpu_avx2_ready() noexcept -> bool;

    auto q4_cpu_type_ok(int ggml_type) noexcept -> bool;

    auto q4_cpu_act_kind(int ggml_type) noexcept -> int;

    auto q4_cpu_act_bytes(int kind, int n) noexcept -> std::size_t;

    auto q4_cpu_quant_act(int kind, const float *x, void *dst, int n) -> void;

    auto q4_cpu_gu_rows(int gu_type, const std::uint8_t *w_gate,
                        const std::uint8_t *w_up, std::size_t gu_row,
                        int n_embd, const void *const *acts, int nt,
                        float *const *ff_out, int r0, int r1) -> void;

    auto q4_cpu_down_rows(int d_type, const std::uint8_t *w_down,
                          std::size_t d_row, int n_ff, const void *const *acts,
                          int nt, float *const *out, int r0, int r1) -> void;
}
