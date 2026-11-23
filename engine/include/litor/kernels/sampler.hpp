#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace litor::kernels
{

    struct SamplerParams
    {
        int top_k = 20;
        float top_p = 0.95f;
        float min_p = 0.0f;
        float temperature = 1.0f;
        int min_keep = 1;
        int penalty_last_n = 0;
        float penalty_repeat = 1.0f;
        float penalty_freq = 0.0f;
        float penalty_present = 0.0f;
        uint64_t seed = 0;
        uint64_t counter = 0;
        bool greedy = false;
        const float *logit_bias = nullptr;
        bool gumbel = false;
    };

    void sample_tokens(const float *logits, int n_tokens, int n_vocab, const int *history, int history_len,
                       const SamplerParams &p, int *out, void *stream);

    bool sample_greedy_cluster(const float *logits, int n_tokens, int n_vocab, int *out, void *stream);

    size_t coupled_draft_scratch_bytes(int nv);

    void coupled_draft_stage(const SamplerParams *mapped_params, const int32_t *mapped_hist, SamplerParams *params,
                             int32_t *ring, int cap, void *stream);

    void coupled_draft_sample(float *logits, int nv, const int32_t *sub_to_id, const int32_t *id_to_sub, int id_vocab,
                              const SamplerParams *params, int32_t *ring, int cap, int j, const int32_t *step_rec,
                              void *scratch, int32_t *out_id, float *out_prob, void *stream);

    void spec_draft_sample(float *logits, int nv, const int32_t *sub_to_id, const int32_t *id_to_sub, int id_vocab,
                           const SamplerParams *params, int32_t *ring, int cap, int j, const int32_t *step_rec,
                           void *scratch, int32_t *out_id, float *out_prob, int32_t *qrows, int gate_pick, float tscale, void *stream);

    bool sample_tokens_spec(const float *logits, int n_tokens, int n_vocab, const int *history, int history_len,
                            const SamplerParams &p, const int32_t *dtok, const int32_t *qbuf, int n_q, int *out,
                            void *stream);

    bool sample_tokens_proposal(const float *logits, int n_tokens, int n_vocab, const int *history, int history_len,
                                const SamplerParams &p, const int32_t *dtok, const int32_t *qbuf, int n_q, int *out,
                                void *stream);

    inline bool penalty_counts_prompt(const char *env) { return env != nullptr && env[0] == '1'; }

    inline size_t penalty_window_from(size_t consumed_at_decode_start, bool counts_prompt)
    {
        return counts_prompt ? 0 : consumed_at_decode_start;
    }

    inline void penalty_rows(const int32_t *tail, int64_t n_tail, const int32_t *window, int T, int h, int32_t *out)
    {
        for (int t = 0; t < T; ++t)
        {
            int32_t *row = out + (size_t)t * (size_t)h;
            const int64_t avail = n_tail + t + 1;
            const int take = (int)std::min<int64_t>(h, avail);
            std::fill(row, row + (h - take), -1);
            for (int j = 0; j < take; ++j)
            {
                const int64_t i = avail - take + j;
                row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
            }
        }
    }

    inline void slot_penalty_rows(const int *rows, const int32_t *tokens, int S, const int32_t * const * tails, const int64_t *n_tails, int h, int32_t *out)
    {
        for (int t = 0; t < S; ++t)
        {
            int32_t *row = out + (size_t)t * (size_t)h;
            const int slot = rows[t];
            const int32_t *tail = tails[slot];
            const int64_t n_tail = tail != nullptr ? n_tails[slot] : 0;
            int64_t in_window = 0;
            for (int u = 0; u <= t; ++u)
                in_window += rows[u] == slot;
            const int64_t avail = n_tail + in_window;
            const int take = (int)std::min<int64_t>(h, avail);
            std::fill(row, row + (h - take), -1);
            for (int j = 0; j < take; ++j)
            {
                const int64_t i = avail - take + j;
                if (i < n_tail)
                {
                    row[h - take + j] = tail[i];
                    continue;
                }
                int64_t k = i - n_tail, seen = 0;
                for (int u = 0; u <= t; ++u)
                    if (rows[u] == slot)
                    {
                        if (seen == k)
                        {
                            row[h - take + j] = tokens[u];
                            break;
                        }
                        ++seen;
                    }
            }
        }
    }

}
