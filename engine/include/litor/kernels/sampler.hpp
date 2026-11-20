#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace litor::kernels
{

    bool sample_greedy_cluster(const float *logits, int n_tokens, int n_vocab, int *out, void *stream);

    size_t coupled_draft_scratch_bytes(int nv);

    inline bool penalty_counts_prompt(const char *env) { return env != nullptr && env[0] == '1'; }

    inline size_t penalty_window_from(size_t consumed_at_decode_start, bool counts_prompt)
    {
        return counts_prompt ? 0 : consumed_at_decode_start;
    }

    inline void penalty_rows(const int32_t *tail, int64_t n_tail, const int32_t *window, int T, int h, int32_t *out)
    {
    }

    inline void slot_penalty_rows(const int *rows, const int32_t *tokens, int S, const int32_t * const * tails, const int64_t *n_tails, int h, int32_t *out)
    {
    }

}
