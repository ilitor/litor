#pragma once

#include "ops.h"

namespace
{
    enum class expert_path
    {
        fast,
        ref
    };

    fn embed(const model_t &m, state_t &s, int n_tok, cudaStream_t stream,
             bool fed = false) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
        g_profile.start(stream);
        ink_rms_norm(s.x, m.tok_norm, s.x, n, n_tok, n, n, hp.eps, stream);
    }

    fn window(int left, int most = g_window) -> int
    {
        int n_tok = 1;
        while (2 * n_tok <= std::min(left, most))
            n_tok *= 2;
        return n_tok;
    }

    struct cursor
    {
        int n_blocks = 0, n_prelude = 0, n_bank = 0;
    };
    struct plan
    {
        int layer_i = 0, ip = 0;
        int n_prelude = 0, n_bank = 0, n_blocks_in = 0, n_blocks_ffn = 0;
    };

    fn head(const model_t &m, state_t &s, const cursor &c, int n_tok,
            cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
        if (n_tok > logit_rows)
            throw std::runtime_error("a pass this long keeps no logits");
        gemv(m.output, s, s.logits, n_tok, stream);
        ink_softcap(s.logits, hp.n_vocab_padded, hp.n_vocab, n_tok, hp.softcap,
                    stream);
        stage("head", stream);
    }

    fn forward(const model_t &m, state_t &s, int n_tok, expert_path path,
               bool check, cudaStream_t stream, bool fed = false) -> void
    {
        const hparams &hp = m.hp;
        embed(m, s, n_tok, stream, fed);
        cursor c;
        const size_t picks = (size_t)n_tok * hp.n_used;
    }
}
