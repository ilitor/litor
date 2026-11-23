#pragma once

#include "litor/artifact/model_family.hpp"

#include <cstdint>

namespace litor::core
{

    struct ModelGeometry
    {
        int64_t n_embd = 2560;
        int64_t n_layers = 48;
        int64_t qsa_interval = 4;
        int64_t n_vocab = 248320;
        double rms_eps = 1e-6;

        int64_t ssm_state_size = 128;
        int64_t ssm_k_heads = 16;
        int64_t ssm_v_heads = 48;
        int64_t ssm_d_conv = 4;
        int64_t ssm_conv_channels = 10240;
        int64_t ssm_value_dim = 6144;

        int64_t n_head = 24;
        int64_t n_head_kv = 2;
        int64_t head_dim = 256;
        int64_t n_rot = 64;
        int64_t idx_q_heads = 4;
        int64_t idx_key_dim = 128;
        int64_t idx_block = 4;
        int64_t idx_top_k = 2048;

        int64_t hc = 4;
        int64_t hc_lr = 320;

        int64_t n_expert = 512;
        int64_t n_expert_used = 10;
        int64_t n_ff = 640;

        int64_t n_ff_shexp = 640;
        ModelFamily family = ModelFamily::Qwen4Exp;
        int64_t n_mtp_layers = 0;

        constexpr bool has_indexer() const { return idx_q_heads > 0; }
        constexpr bool has_hyper_connections() const { return hc > 0; }
        constexpr int64_t hc_dim() const { return hc * n_embd; }

        constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
        constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
    };

}

#if __has_include("litor/core/geometry_selected.hpp")
#include "litor/core/geometry_selected.hpp"
#else
#include "litor/core/geometries/flash_next.hpp"
#endif
#include "litor/core/geometry_checks.hpp"

namespace litor::core
{

    inline bool is_qsa_layer(const ModelGeometry &g, int64_t layer)
    {
        return layer % g.qsa_interval == g.qsa_interval - 1;
    }

}
