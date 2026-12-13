#pragma once

#include <cstddef>
#include <cstdint>

#include "litor/kernels/inkling_base.h"

namespace litor::kernels
{

    il cx int ink_max_states = 8;

    il cx int ink_conv_ring = 24;

    fn ink_gemv_f32(const float *w, const float *x, float *y, int n_in, int n_out,
                    int n_tokens, int x_stride, int y_stride, void *stream) -> void;

    fn ink_rms_norm(const float *x, const float *gamma, float *out, int n, int rows,
                    int x_stride, int out_stride, float eps, void *stream) -> void;

    fn ink_rms_norm_q8_1(const float *x, const float *gamma, float *out, void *q,
                         int n, int rows, float eps, bool exact_sum, void *stream)
        -> void;

    struct ink_norms
    {
        const float *x[3] = {}, *gamma[3] = {};
        float *out[3] = {};
        void *q[3] = {};
        int count = 0;
    };
    fn ink_rms_norm_q8_1_multi(const ink_norms &r, int n, int rows, float eps,
                               bool exact_sum, void *stream) -> void;

    struct ink_states
    {
        const float *p[ink_max_states] = {};
        int n = 0;
    };

    struct ink_residual
    {
        const float *a = nullptr;
        const float *w = nullptr;
        float *ring = nullptr;
        const i32 *pos = nullptr;
        float *x = nullptr;
        float *keep = nullptr;
    };

    fn ink_mix(const ink_states &states, const float *query, int n_q, float *out,
               int n, int n_tokens, void *stream,
               const ink_residual *first = nullptr, int n_sets = 1,
               size_t q_stride = 0, size_t o_stride = 0) -> void;

    fn ink_mix_norm_q8_1(const ink_states &states, const float *query, int n_q,
                         const ink_norms &norms, int n, float eps, bool exact_sum,
                         void *stream, const ink_residual *first = nullptr) -> void;

    il cx int ink_max_controls = 3;

    struct ink_controls
    {
        int n = 0;
        const float *cur[ink_max_controls] = {}, *message[ink_max_controls] = {};
        const void *down[ink_max_controls] = {}, *gain[ink_max_controls] = {},
                   *forget[ink_max_controls] = {};
        float *out[ink_max_controls] = {};

        const void *down8[ink_max_controls] = {}, *gain8[ink_max_controls] = {},
                   *forget8[ink_max_controls] = {};
    };

    fn ink_i8_bytes(int rows, int cols, int group) -> size_t;
    fn ink_quantize_i8(const void *f16, void *out, int rows, int cols, int group,
                       void *stream) -> void;

    fn ink_to_f16(const float *src, void *dst, size_t n, void *stream) -> void;

    fn ink_from_f16(const void *src, float *dst, size_t n, void *stream) -> void;

    fn ink_control(const ink_controls &c, float *h, int n, int rank, int n_tokens,
                   void *stream) -> void;

    fn ink_control_h(const ink_controls &c, float *h, int n, int rank, int n_tokens,
                     void *stream, bool tensor) -> void;

    fn ink_control_apply(const ink_controls &c, const float *h, int n, int rank,
                         int n_tokens, void *stream, bool tensor) -> void;

    fn ink_conv(const float *x, float *ring, const i32 *pos, const float *w,
                const float *taps, float *out, int channels, int heads,
                int n_tokens, void *stream) -> void;

    fn ink_tau(const i32 *pos, float *tau, int n_tokens, float floor, float alpha,
               void *stream) -> void;

    fn ink_feed(const i32 *pick, i32 *tokens, i32 *pos, void *stream) -> void;

    fn ink_kv_row_bytes(int n_head_kv, int head_dim) -> size_t;

    fn ink_kv_row_bytes_q4(int n_head_kv, int head_dim) -> size_t;

    fn ink_kv_pool_bytes(int n_head_kv, int ring_rows) -> size_t;

    struct ink_kv
    {
        const float *k = nullptr, *v = nullptr, *k_w = nullptr, *v_w = nullptr,
                    *k_taps = nullptr, *v_taps = nullptr;
        float *k_ring = nullptr, *v_ring = nullptr;
        void *k_cache = nullptr, *v_cache = nullptr;
        void *k_pool = nullptr;

        const float *k_taps_w = nullptr, *v_taps_w = nullptr, *k_taps_x = nullptr,
                    *v_taps_x = nullptr;
        int n_embd = 0;
        bool kv_q4 = false;
        bool kv_q8t = false;
    };
    fn ink_kv_store(const ink_kv &a, const i32 *pos, int n_tokens, int n_head_kv,
                    int head_dim, int ring_rows, float clip, float eps,
                    void *stream) -> void;

    struct ink_attn
    {
        const float *q = nullptr, *r = nullptr, *sink = nullptr, *gate = nullptr;

        const float *q_scale = nullptr, *r_scale = nullptr, *tau = nullptr,
                    *rel_bias = nullptr;
        const void *k_cache = nullptr, *v_cache = nullptr;
        const void *k_pool = nullptr;

        float *out = nullptr, *scratch = nullptr;
        int n_head = 0, n_head_kv = 0, head_dim = 0, n_rel = 0, extent = 0,
            window = 0, ring_rows = 0, max_keys = 0;
        float scale = 1, q_clip = 0, r_clip = 0;

        void *out_q = nullptr;

        ink_kv kv;
        bool store = false;
        float kv_eps = 0;

        unsigned *done = nullptr;

        const float *sink_w = nullptr, *sink_x = nullptr;
        int n_embd = 0;

        bool warp_decode = false;
        bool kv_q4 = false;
        bool kv_q8t = false;

        int *q4_gm = nullptr;

        void *q4_lg16 = nullptr;
    };
    fn ink_attn_scratch_floats(int n_tokens, int n_head, int head_dim) -> size_t;

    fn ink_attention_max_keys(int n_head, int n_head_kv) -> int;
    fn ink_attention(const ink_attn &a, const i32 *pos, int n_tokens, void *stream)
        -> void;

    fn ink_attention_prefill(const ink_attn &a, const i32 *pos, int n_tokens,
                             void *stream) -> bool;

    fn ink_gate_mul(const float *x, const float *gate, float *out, size_t n,
                    void *stream) -> void;

    fn ink_gate_q8_1(const float *x, const float *gate, void *q, int n,
                     void *stream) -> void;

    fn ink_route(const float *logits, const float *bias, i32 *ids, float *weights,
                 int n_expert, int n_used, int n_tokens, float w_scale,
                 void *stream, bool core = false) -> void;

    fn ink_router(const float *w, const float *x, float *logits, const float *bias,
                  i32 *ids, float *weights, int n_in, int n_expert, int n_used,
                  float w_scale, unsigned *done, void *stream,
                  bool core = false) -> void;

    fn ink_router_norm(const float *w, const float *x, const float *gamma,
                       float eps, void *xq, float *logits, const float *bias,
                       i32 *ids, float *weights, int n_in, int n_expert, int n_used,
                       float w_scale, unsigned *done, void *stream,
                       bool core = false) -> void;

    fn ink_router_norm16(const void *w16, const float *x, const float *gamma,
                         float eps, void *xq, float *logits, const float *bias,
                         i32 *ids, float *weights, int n_in, int n_expert,
                         int n_used, float w_scale, unsigned *done, void *stream,
                         bool core = false) -> void;

    fn ink_router8_q8(const void *w8, const void *xq, float *logits,
                      const float *bias, i32 *ids, float *weights, int n_in,
                      int n_expert, int n_used, float w_scale, unsigned *done,
                      void *stream, bool core = false) -> void;

    struct ink_front_t
    {
        ink_states st;
        const float *query = nullptr;
        int n_q = 0;
        float *mix_out = nullptr;
        ink_residual res;
        ink_controls c;
        float *h = nullptr;
        int rank = 0;
        ink_norms norms;
        float eps = 0.0f;
        bool exact_sum = false;
        const float *router_w = nullptr;
        const void *router16 = nullptr;
        float *logits = nullptr;
        const float *bias = nullptr;
        i32 *ids = nullptr;
        float *weights = nullptr;
        int n_expert = 0, n_used = 0;
        float w_scale = 1.0f;
        bool core = false;
        unsigned *done = nullptr;
        unsigned *bar = nullptr;

        long long *stamps = nullptr;
    };

    fn ink_front_ok(int n) noexcept -> bool;
    fn ink_front(const ink_front_t &f, int n, void *stream) -> void;

    fn ink_situ(const float *gate_up, float s, float *out, int n_ff, float beta,
                float linear_beta, void *stream) -> void;

    fn ink_axpy(float *y, const float *x, float a, size_t n, void *stream) -> void;

    fn ink_softcap(float *logits, int n_padded, int n_valid, int n_tokens,
                   float cap, void *stream) -> void;

    fn ink_draft_fuse(const float *feat, size_t k_stride, size_t t_stride,
                      const float *w, float *out, int n, int rows, void *stream)
        -> void;

    fn ink_draft_norm_rope(const float *x, const float *gamma, float *out,
                           int heads, int rows, int head_dim, int pos0, float eps,
                           float theta, void *stream) -> void;

    fn ink_draft_attn(const float *q, const float *k, const float *v,
                      const float *ctx_k, const float *ctx_v, int lo, int hi,
                      float *out, float *scores, int block_n, int n_head, int n_kv,
                      int head_dim, void *stream) -> void;

    fn ink_draft_swiglu(const float *g, const float *u, float *out, size_t n,
                        void *stream) -> void;

    fn ink_draft_joint_in(const float *state, const void *markov_f16,
                          const i32 *prev, const float *hf, const float *c,
                          float *in, int rank, int n, void *stream) -> void;

    fn ink_draft_gates(const float *z, const float *bias, float *state, float *m,
                       int rank, void *stream) -> void;

    fn ink_draft_sum3(const float *a, const float *b, const float *c, float *out,
                      int n, void *stream) -> void;

    fn ink_expert_type(int ggml_type) noexcept -> bool;

    fn ink_expert_block(int ggml_type) noexcept -> int;

    fn ink_q8_1_bytes(int n, int rows) -> size_t;

    fn ink_quantize_q8_1(const float *x, void *xq, int n, int rows, void *stream)
        -> void;

    struct ink_expert_layer
    {
        int type_gu = 0, type_d = 0;
        int n_embd = 0, n_ff = 0;
        const u8 *arena = nullptr;
        size_t down_at = 0;

        const i64 *slot = nullptr;

        const float *scale_gu = nullptr;
        const float *scale_d = nullptr;
    };

    il cx int ink_spares = 16;
    struct ink_spares_t
    {
        i64 dst[ink_spares];

        i32 victim[ink_spares];
        i32 count, used;

        u64 arena, arena_bytes;
        u64 allow[4];
    };

    fn ink_expert_pull(i64 *slot, ink_spares_t *spares, const i32 *ids, int n_pairs,
                       const u8 *host, size_t stride, i64 *work, i32 *log,
                       void *stream, float *weights = nullptr,
                       float cold_min = 0.0f, int cold_cap = 0,
                       float cold_mass = 0.18f) -> void;

    fn ink_expert_gate_up(const ink_expert_layer &e, const i32 *ids, const void *xq,
                          float *gu, int n_tokens, int n_used, i32 *miss,
                          void *stream, const float *weights = nullptr) -> void;

    fn ink_set_route_min(float share, int renorm = 0,
                         float core_share = -1.0f, float max_drop = 1.0f) -> void;

    fn ink_set_route_alpha(int k_train, int alpha_mode,
                           float global_alpha = 1.0f) -> void;

    il cx int ink_group = 4;

    fn ink_expert_group(const i32 *ids, i32 *order, i32 *lead, int n_pairs,
                        void *stream) -> void;

    fn ink_expert_rows(const ink_expert_layer &e, bool down, const i32 *ids,
                       const i32 *order, const i32 *lead, const void *x, float *out,
                       int n_pairs, int n_used, i32 *miss, void *stream) -> void;

    fn ink_expert_sum(const ink_expert_layer &e, const i32 *ids,
                      const float *weights, const float *rows, float *out,
                      int n_tokens, int n_used, void *stream) -> void;

    fn ink_expert_situ(const ink_expert_layer &e, const i32 *ids, const float *gu,
                       void *act, int n_pairs, float beta, float linear_beta,
                       void *stream, const float *weights = nullptr) -> void;

    fn ink_expert_down(const ink_expert_layer &e, const i32 *ids,
                       const float *weights, const void *act, float *out,
                       int n_tokens, int n_used, void *stream,
                       const ink_residual *tail = nullptr) -> void;

    fn ink_expert_union_ok(const ink_expert_layer &e, int n_tokens,
                           int n_used) noexcept -> bool;
    fn ink_expert_gate_up_union(const ink_expert_layer &e, const i32 *ids,
                                const void *xq, float *gu, int n_tokens, int n_used,
                                i32 *miss, void *stream) -> void;
    fn ink_expert_down_union(const ink_expert_layer &e, const i32 *ids,
                             const float *weights, const void *act, float *out,
                             int n_tokens, int n_used, void *stream) -> void;

    fn ink_expert_read(const ink_expert_layer &e, bool down, const i32 *ids,
                       int n_used, float *sink, void *stream) -> size_t;

    fn ink_expert_bytes(int ggml_type, int n_in, int rows, bool gate_up) noexcept
    -> size_t;

    fn ink_expert_repack(int ggml_type, const void *raw, void *out, int n_in,
                         int rows, bool gate_up, void *stream) -> void;
    fn ink_expert_repack_q8_nvfp4(const void *raw, void *out, int n_in, int rows,
                                  bool gate_up, float scale_mult, void *stream)
        -> void;

    fn ink_expert_sort(const i32 *ids, i32 *order, i32 *bounds, int n_pairs,
                       int n_expert, void *stream,
                       const float *weights = nullptr) -> void;

    fn ink_mmq_scratch(int rows, int n_in) -> size_t;
    fn ink_expert_mmq(const ink_expert_layer &e, bool down, const i32 *order,
                      const i32 *bounds, const void *xq, int x_div, float *y,
                      int n_expert, int n_pairs, void *scratch, void *stream)
        -> bool;
    fn ink_expert_mma(const ink_expert_layer &e, bool down, const i32 *order,
                      const i32 *bounds, const void *x16, int x_div, float *y,
                      int n_expert, int max_rows, void *stream) -> bool;

    fn ink_dense_mmq(int ggml_type, const void *w, int n_in, int n_out,
                     const void *xq, float *y, int n_tok, void *scratch,
                     void *stream) -> bool;
    fn ink_expert_situ_f16(const ink_expert_layer &e, const i32 *ids,
                           const float *gu, void *act16, int n_pairs, float beta,
                           float linear_beta, void *stream,
                           const float *weights = nullptr) -> void;

    fn ink_requant(int to_type, const float *x, void *out, int n_in, int n_out,
                   void *stream) -> void;

    cx int ink_head_select = 2048;

    cx int ink_head_cap = 32768;
    fn ink_head_proxy_bytes(int n_in, int n_rows, int bits = 2) -> size_t;
    fn ink_head_aux_ints() -> int;
    fn ink_head_proxy(const float *w, void *proxy, int n_in, int row0, int rows,
                      void *stream, int bits = 2) -> void;
    fn ink_head2_ok(int head_type, int n_in) -> bool;
    fn ink_head2(const void *proxy, const void *head, int head_type, const void *xq,
                 const float *h, float *proxy_logits, int *aux, float *logits,
                 int n_in, int n_valid, int n_padded, float cap, void *stream,
                 int bits = 2, int select = ink_head_select) -> void;

    fn ink_head2_pick(const int *aux, const float *logits, i32 *out, void *stream)
        -> void;

    fn ink_head2_sample(const int *aux, const float *logits, const i32 *history,
                        int history_len, float temperature, int top_k, float top_p,
                        float min_p, float penalty_repeat, float penalty_freq,
                        float penalty_present, int penalty_last_n, u64 seed,
                        u64 counter, i32 *out, void *stream) -> void;

}
