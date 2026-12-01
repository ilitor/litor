#pragma once

#include "options.h"

namespace
{

    struct sampling
    {
        float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
        float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
        int top_k = 0, penalty_last_n = 0;
        u64 seed = 0;
        fn penalized() const -> bool
        {
            return penalty_last_n > 0 && (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
        }
    };

    fn sampler(const sampling &sp, int pos) -> SamplerParams
    {
        SamplerParams p;
        p.greedy = sp.temperature <= 0.0f;
        p.temperature = sp.temperature;
        p.top_p = sp.top_p;
        p.top_k = sp.top_k > 0 ? std::min(sp.top_k, 64) : 64;
        p.min_p = sp.min_p;
        p.seed = sp.seed;
        p.counter = (u64)pos;
        return p;
    }

    cx int draft_max = 7;
    cx int draft_pend = 64;

    struct drafter
    {
        struct block_t
        {
            mat_t q, k, v, o, k_ctx, v_ctx, gate, up, down;
            const float *attn_norm = nullptr, *ffn_norm = nullptr,
                        *q_norm = nullptr, *k_norm = nullptr;
            const float *k_ctx_norm = nullptr, *ctx_norm = nullptr;
        };
        bool on = false;
        int n_ff = 0, rank = 0, block = 0, n_swa = 0, n_ctx = 0;
        float eps = 0, theta = 0;
        std::vector<block_t> blocks;

        const float *fuse = nullptr;
        const float *rnn_norm = nullptr, *out_norm = nullptr, *joint_w = nullptr,
                    *joint_b = nullptr;

        const float *hid_w = nullptr, *hid_b = nullptr, *mask = nullptr;
        const void *markov = nullptr;

        std::vector<float *> ctx_k, ctx_v;

        float *rnn = nullptr;
        int done = 0;

        float *pend = nullptr;
        int pend_n = 0;
        float *mix = nullptr, *kq = nullptr, *x = nullptr, *h = nullptr,
              *hf = nullptr, *q = nullptr, *k = nullptr;
        float *v = nullptr, *att = nullptr, *g = nullptr, *u = nullptr,
              *scores = nullptr;
        float *state = nullptr, *jin = nullptr, *z = nullptr, *mm = nullptr,
              *corr = nullptr;

        i32 *tok = nullptr, *picks = nullptr;

        i32 *tok_host = nullptr, *guess = nullptr, *own = nullptr;

        double plain_ms = 0, win_ms[draft_max + 1] = {}, acc[draft_max] = {};
        double step_ms[draft_max + 1] = {};

        int uses[draft_max + 1] = {}, since = 0, since_plain = 0;
        long windows = 0, guessed = 0, kept = 0, plain = 0, kept_at[draft_max] = {},
             tried_at[draft_max] = {};
        size_t vram_bytes = 0;
    };

    fn load_drafter(const std::string &path, model_t &m, int n_ctx, drafter &d)
        -> void
    {
        const GgufFile file(path);
        const MetaValue *arch = file.get("general.architecture");
        if (!arch || arch->s != "dflash")
            throw std::runtime_error(path + ": not a dflash (DSpark) drafter");
        auto key = [&](const char *k)
        {
            const MetaValue *v = file.get(std::string("dflash.") + k);
            if (!v || !v->is_num())
                throw std::runtime_error(path + ": no dflash." + k);
            return v->num();
        };
        const hparams &hp = m.hp;
        const int n = hp.n_embd, kv = hp.kv_dim();
        d.n_ff = (int)key("feed_forward_length");
        d.rank = (int)key("dspark.markov_rank");
        d.block = (int)key("block_size");
        d.n_swa = (int)key("attention.sliding_window");
        d.eps = (float)key("attention.layer_norm_rms_epsilon");
        d.theta = (float)key("rope.freq_base");
        d.n_ctx = n_ctx;
        const int n_blocks = (int)key("block_count");
        if ((int)key("embedding_length") != n || (int)key("attention.head_count") != hp.n_head || (int)key("attention.head_count_kv") != hp.n_head_kv || (int)key("attention.key_length") != hp.head_dim || hp.head_dim != 128 || (int)key("vocab_size") != hp.n_vocab_padded || n_blocks != 3 || d.block < 2 || d.block > draft_max + 1 || d.rank < 8 || d.n_ff % 32 != 0)
            throw std::runtime_error(path + ": not a drafter of this model (its widths, "
                                            "heads, vocabulary or 3 layers)");
        const size_t before = m.vram_bytes;
        loader load(file, m);
        auto dev = [&](const std::vector<float> &host)
        {
            float *p = device_zeros<float>(host.size());
            cuda_ok(cudaMemcpy(p, host.data(), host.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    "drafter upload");
            d.vram_bytes += host.size() * sizeof(float);
            return p;
        };
        std::vector<float> fuse = load.host_f32("dspark_fuse.weight", 16);
        for (int r = 0; r < 4; ++r)
        {
            const float top =
                *std::max_element(fuse.begin() + 4 * r, fuse.begin() + 4 * r + 4);
            double sum = 0;
            for (int k = 0; k < 4; ++k)
                sum += fuse[4 * r + k] = std::exp(fuse[4 * r + k] - top);
            for (int k = 0; k < 4; ++k)
                fuse[4 * r + k] = (float)(fuse[4 * r + k] / sum);
        }
        d.fuse = dev(fuse);
        std::vector<float> mask((size_t)d.block * n, 0.0f);
        const std::vector<float> me = load.host_f32("mask_embd.weight", n);
        for (int b = 1; b < d.block; ++b)
            std::copy(me.begin(), me.end(), mask.begin() + (size_t)b * n);
        d.mask = dev(mask);
        d.rnn_norm = load.f32("dspark_norm.weight", n);
        d.out_norm = load.f32("output_norm.weight", n);
        d.joint_w =
            load.f32("joint_proj.weight", (u64)(2 * d.rank + 2 * n) * 3 * d.rank);
        d.joint_b = load.f32("joint_proj.bias", 3 * d.rank);
        d.hid_w = load.f32("dspark_hidden_out.weight", (u64)d.rank * n);
        d.hid_b = load.f32("dspark_hidden_out.bias", n);
        d.markov = load.f16("markov_w1.weight", (u64)d.rank * hp.n_vocab_padded);
        d.blocks.resize(n_blocks);
        for (int b = 0; b < n_blocks; ++b)
        {
            drafter::block_t &lay = d.blocks[b];
            const std::string p = "blk." + std::to_string(b) + ".";
            auto mat = [&](const char *name, int n_in, int n_out)
            {
                const mat_t w = load.mat(p + name + ".weight");
                if (w.n_in != n_in || w.n_out != n_out || !native_path(w.type))
                    throw std::runtime_error(
                        path + ": " + p + name + " is not the " + std::to_string(n_in) + " -> " + std::to_string(n_out) + " matrix a drafter of this model has");
                return w;
            };
            lay.q = mat("attn_q", n, hp.q_dim()), lay.k = mat("attn_k", n, kv),
            lay.v = mat("attn_v", n, kv);
            lay.o = mat("attn_output", hp.q_dim(), n);
            lay.k_ctx = mat("attn_k_ctx", n, kv),
            lay.v_ctx = mat("attn_v_ctx", n, kv);
            lay.gate = mat("ffn_gate", n, d.n_ff),
            lay.up = mat("ffn_up", n, d.n_ff),
            lay.down = mat("ffn_down", d.n_ff, n);
            lay.attn_norm = load.f32(p + "attn_norm.weight", n),
            lay.ffn_norm = load.f32(p + "ffn_norm.weight", n);
            lay.ctx_norm = load.f32(p + "dflare_norm.weight", n);
            lay.q_norm = load.f32(p + "attn_q_norm.weight", hp.head_dim),
            lay.k_norm = load.f32(p + "attn_k_norm.weight", hp.head_dim);
            lay.k_ctx_norm = load.f32(p + "attn_k_ctx_norm.weight", hp.head_dim);
            d.ctx_k.push_back(device_zeros<float>((size_t)n_ctx * kv));
            d.ctx_v.push_back(device_zeros<float>((size_t)n_ctx * kv));
            d.vram_bytes += 2 * (size_t)n_ctx * kv * sizeof(float);
        }
        auto take = [&](float **p, size_t floats)
        {
            *p = device_zeros<float>(floats);
            d.vram_bytes += floats * sizeof(float);
        };
        take(&d.rnn, (size_t)n_ctx * n);
        take(&d.pend, (size_t)draft_pend * 4 * n);
        take(&d.mix, (size_t)max_window * n);
        take(&d.kq, (size_t)max_window * kv);
        for (float **p : {&d.x, &d.h, &d.hf})
            take(p, (size_t)d.block * n);
        for (float **p : {&d.q, &d.att})
            take(p, (size_t)d.block * hp.q_dim());
        for (float **p : {&d.k, &d.v})
            take(p, (size_t)d.block * kv);
        for (float **p : {&d.g, &d.u})
            take(p, (size_t)d.block * d.n_ff);
        take(&d.scores, (size_t)d.block * hp.n_head * (n_ctx + d.block));
        take(&d.state, d.rank), take(&d.mm, d.rank), take(&d.z, 3 * d.rank),
        take(&d.jin, 2 * d.rank + 2 * n);
        take(&d.corr, n);
        d.tok = device_zeros<i32>(1);
        d.picks = device_zeros<i32>(logit_rows);
        d.tok_host = pinned<i32>(1), d.guess = pinned<i32>(logit_rows),
        d.own = pinned<i32>(logit_rows);

        if (!g_feat)
            g_feat = device_zeros<float>((size_t)4 * max_window * n);
        for (double &a : d.acc)
            a = 0.6;
        d.vram_bytes += m.vram_bytes - before;
        d.on = true;
    }

    fn draft_product(const model_t &m, state_t &s, const mat_t &w, const float *x,
                     float *y, int n_tok, bool quantized, cudaStream_t stream)
        -> void
    {
        if (gemm(w, s, x, y, n_tok, stream))
            return;
        if (!quantized)
            quantize(m, s, x, w.n_in, n_tok, stream);
        gemv(w, s, y, n_tok, stream);
    }

    fn draft_rows(const model_t &m, state_t &s, drafter &d, const float *feat,
                  size_t k_stride, size_t t_stride, int first, int count,
                  cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd, kv = hp.kv_dim();
        for (int at = 0, n_tok; at < count; at += n_tok)
        {
            n_tok = std::min(count - at, max_window);
            const float *f = feat + (size_t)at * t_stride;
            const int pos = first + at;

            const bool blas = g_mma && n_tok >= g_mma_min;
            for (size_t b = 0; b < d.blocks.size(); ++b)
            {
                const drafter::block_t &lay = d.blocks[b];
                ink_draft_fuse(f, k_stride, t_stride, d.fuse + 4 * b, d.mix, n,
                               n_tok, stream);
                ink_rms_norm(d.mix, lay.ctx_norm, d.mix, n, n_tok, n, n, d.eps,
                             stream);
                if (!blas)
                    quantize(m, s, d.mix, n, n_tok, stream);
                draft_product(m, s, lay.k_ctx, d.mix, d.kq, n_tok, !blas, stream);
                ink_draft_norm_rope(
                    d.kq, lay.k_ctx_norm, d.ctx_k[b] + (size_t)pos * kv,
                    hp.n_head_kv, n_tok, hp.head_dim, pos, d.eps, d.theta, stream);
                draft_product(m, s, lay.v_ctx, d.mix,
                              d.ctx_v[b] + (size_t)pos * kv, n_tok, !blas, stream);
            }
            ink_draft_fuse(f, k_stride, t_stride, d.fuse + 12, d.mix, n, n_tok,
                           stream);
            ink_rms_norm(d.mix, d.rnn_norm, d.rnn + (size_t)pos * n, n, n_tok, n,
                         n, d.eps, stream);
        }
    }

    fn draft_flush(const model_t &m, state_t &s, drafter &d, cudaStream_t stream)
        -> void
    {
        if (d.pend_n == 0)
            return;
        const size_t n = m.hp.n_embd;
        draft_rows(m, s, d, d.pend, n, 4 * n, d.done, d.pend_n, stream);
        d.done += d.pend_n;
        d.pend_n = 0;
    }

    fn draft_note(const model_t &m, state_t &s, drafter &d, int first, int count,
                  cudaStream_t stream) -> void
    {
        if (!d.on || first + count > d.n_ctx)
            return;
        if (first < d.done)
            d.done = first, d.pend_n = 0;
        else if (first < d.done + d.pend_n)
            d.pend_n = first - d.done;
        if (first != d.done + d.pend_n)
            return;
        const size_t n = m.hp.n_embd;
        if (count == 1 && d.pend_n < draft_pend)
        {
            for (int k = 0; k < 4; ++k)
                copy(d.pend + ((size_t)d.pend_n * 4 + k) * n,
                     g_feat + (size_t)k * max_window * n, n, stream);
            ++d.pend_n;
            return;
        }
        draft_flush(m, s, d, stream);
        draft_rows(m, s, d, g_feat, (size_t)max_window * n, n, first, count,
                   stream);
        d.done = first + count;
    }

    fn draft_step(const model_t &m, state_t &s, drafter &d, i32 anchor, int n_past,
                  int width, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd, kv = hp.kv_dim(), qd = hp.q_dim(),
                  block_n = d.block;
        *d.tok_host = anchor;
        cuda_ok(cudaMemcpyAsync(d.tok, d.tok_host, sizeof(i32),
                                cudaMemcpyHostToDevice, stream),
                "draft token");
        iq_embed_rows(m.embd_type, m.embd, m.embd_row_bytes, d.tok, 1, n, d.x,
                      stream);
        ink_rms_norm(d.x, m.tok_norm, d.x, n, 1, n, n, hp.eps, stream);
        copy(d.x + n, d.mask + n, (size_t)(block_n - 1) * n, stream);
        for (size_t b = 0; b < d.blocks.size(); ++b)
        {
            const drafter::block_t &lay = d.blocks[b];
            ink_rms_norm(d.x, lay.attn_norm, d.h, n, block_n, n, n, d.eps, stream);
            quantize(m, s, d.h, n, block_n, stream);
            gemv(lay.q, s, d.q, block_n, stream);
            gemv(lay.k, s, d.k, block_n, stream);
            gemv(lay.v, s, d.v, block_n, stream);
            ink_draft_norm_rope(d.q, lay.q_norm, d.q, hp.n_head, block_n,
                                hp.head_dim, n_past, d.eps, d.theta, stream);
            ink_draft_norm_rope(d.k, lay.k_norm, d.k, hp.n_head_kv, block_n,
                                hp.head_dim, n_past, d.eps, d.theta, stream);

            const int lo = b == 1 ? 0 : std::max(0, n_past - d.n_swa);
            ink_draft_attn(d.q, d.k, d.v, d.ctx_k[b], d.ctx_v[b], lo, n_past, d.att,
                           d.scores, block_n, hp.n_head, hp.n_head_kv, hp.head_dim,
                           stream);
            quantize(m, s, d.att, qd, block_n, stream);
            gemv(lay.o, s, d.h, block_n, stream);
            add_inplace(d.x, d.h, (i64)block_n * n, stream);
            ink_rms_norm(d.x, lay.ffn_norm, d.h, n, block_n, n, n, d.eps, stream);
            quantize(m, s, d.h, n, block_n, stream);
            gemv(lay.gate, s, d.g, block_n, stream);
            gemv(lay.up, s, d.u, block_n, stream);
            ink_draft_swiglu(d.g, d.u, d.g, (size_t)block_n * d.n_ff, stream);
            quantize(m, s, d.g, d.n_ff, block_n, stream);
            gemv(lay.down, s, d.h, block_n, stream);
            add_inplace(d.x, d.h, (i64)block_n * n, stream);
        }
        ink_rms_norm(d.x, d.out_norm, d.hf, n, block_n, n, n, d.eps, stream);
        cuda_ok(cudaMemsetAsync(d.state, 0, d.rank * sizeof(float), stream),
                "draft state");
        const float *c = d.rnn + (size_t)(n_past - 1) * n;

        for (int j = 1; j <= width; ++j)
        {
            const float *hf = d.hf + (size_t)j * n;
            ink_draft_joint_in(d.state, d.markov,
                               j == 1 ? d.tok : d.picks + (j - 2), hf, c, d.jin,
                               d.rank, n, stream);
            fgemv(d.joint_w, d.jin, d.z, 2 * d.rank + 2 * n, 3 * d.rank, 1, stream);
            ink_draft_gates(d.z, d.joint_b, d.state, d.mm, d.rank, stream);
            fgemv(d.hid_w, d.mm, d.corr, d.rank, n, 1, stream);
            ink_draft_sum3(hf, d.corr, d.hid_b, d.h, n, stream);
            quantize(m, s, d.h, n, 1, stream);
            gemv(m.output, s, s.logits, 1, stream);

            ink_softcap(s.logits, hp.n_vocab_padded, hp.n_vocab, 1, hp.softcap,
                        stream);
            sample_tokens(s.logits, 1, hp.n_vocab_padded, nullptr, 0,
                          sampler(sampling{}, n_past + j), d.picks + (j - 1),
                          stream);
        }
        cuda_ok(cudaMemcpyAsync(d.guess, d.picks, width * sizeof(i32),
                                cudaMemcpyDeviceToHost, stream),
                "guesses");
    }

    fn draft_width(drafter &d, int most) -> int
    {
        static const int fixed = []
        {
            const char *v = std::getenv("LITOR_INK_DRAFT_FIXED");
            return v ? std::atoi(v) : -1;
        }();
        if (most <= 0)
            return 0;
        if (fixed >= 0)
            return std::min(fixed, most);
        if (d.uses[0] < 3 || d.since_plain >= 16)
            return 0;
        for (int width = 1; width <= most; ++width)
            if (d.uses[width] < 3)
                return width;
        int best = 1;
        double best_rate = 0, tokens = 1, run = 1;
        for (int width = 1; width <= most; ++width)
        {
            run *= d.acc[width - 1];
            tokens += run;
            if (tokens / d.win_ms[width] > best_rate)
                best_rate = tokens / d.win_ms[width], best = width;
        }
        if (best_rate * d.plain_ms > 1.0 || d.since >= 8)
            return best;
        return 0;
    }

    template <class next_fn>
    fn speculate(const model_t &m, state_t &s, graphs_t &gs, drafter &d, i32 first,
                 int pos, int n, cudaStream_t stream, next_fn next) -> void
    {
        const hparams &hp = m.hp;
        s.inject.clear();
        static const int k_most = []
        {
            const char *v = std::getenv("LITOR_INK_DRAFT_K");
            return std::clamp(v ? std::atoi(v) : 4, 1, draft_max);
        }();
        i32 tok = first;
        for (int taken = 0; taken < n && pos < s.n_ctx;)
        {
            const bool ready = pos >= 1 && d.done + d.pend_n == pos;
            const int width = draft_width(
                d, ready ? std::min({k_most, d.block - 1, logit_rows - 1,
                                     n - taken - 1, s.n_ctx - 1 - pos})
                         : 0);
            const auto t0 = steady::now();
            if (width > 0)
            {
                draft_flush(m, s, d, stream);
                draft_step(m, s, d, tok, pos, width, stream);
                cuda_ok(cudaStreamSynchronize(stream), "draft");
                const double step = 1e3 * seconds(t0, steady::now());
                d.step_ms[width] +=
                (d.uses[width] < 3 ? 1.0 : 0.3) * (step - d.step_ms[width]);
            }
            s.tokens[0] = tok;
            for (int j = 0; j < width; ++j)
                s.tokens[1 + j] = d.guess[j];
            for (int j = 0; j <= width; ++j)
                s.pos[j] = pos + j;
            fit_context(m, s, gs, pos + width + 1, stream);
            forward_graphs(m, s, gs, width + 1, true, stream);
            sample_tokens(s.logits, width + 1, hp.n_vocab_padded, nullptr, 0,
                          sampler(sampling{}, pos), d.picks, stream);
            cuda_ok(cudaMemcpyAsync(d.own, d.picks, (width + 1) * sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "picks");
            cuda_ok(cudaStreamSynchronize(stream), "window");
            int kept = 0;
            while (kept < width && d.guess[kept] == d.own[kept])
                ++kept;
            draft_note(m, s, d, pos, kept + 1, stream);
            const double ms = 1e3 * seconds(t0, steady::now());

            if (++d.uses[width] == 3)
                (width ? d.win_ms[width] : d.plain_ms) = ms;
            else if (d.uses[width] > 3)
                (width ? d.win_ms[width] : d.plain_ms) +=
                0.3 * (ms - (width ? d.win_ms[width] : d.plain_ms));
            if (width > 0)
            {
                ++d.windows, d.guessed += width, d.kept += kept, d.since = 0,
                                                                 ++d.since_plain;
                for (int j = 0; j < std::min(kept + 1, width); ++j)
                {
                    ++d.tried_at[j], d.kept_at[j] += j < kept;
                    d.acc[j] += 0.1 * ((j < kept ? 1.0 : 0.0) - d.acc[j]);
                }
            }
            else
            {
                ++d.plain, ++d.since, d.since_plain = 0;
            }
            for (int i = 0; i <= kept; ++i)
                if (++taken, !next(d.own[i]) || taken >= n)
                    return;
            tok = d.own[kept];
            pos += kept + 1;
        }
    }

    template <class next_fn>
    fn chained(const model_t &m, state_t &s, graphs_t &gs, i32 first, int pos,
               int n, const sampling &sp, cudaStream_t stream, next_fn next,
               drafter *draft = nullptr) -> void
    {
        s.inject.clear();

        auto launch = [&](int i)
        {
            if (i == 0)
                s.tokens[0] = first, s.pos[0] = pos;
            fit_context(m, s, gs, pos + i + 1, stream);
            const SamplerParams p = sampler(sp, pos + i);
            const bool is_greedy = m.head_proxy && (p.greedy || p.temperature <= 0.0f) && !p.logit_bias;
            const bool picked =
                forward_graphs(m, s, gs, 1, true, stream, i > 0,
                               is_greedy && !draft);
            if (draft)
                draft_note(m, s, *draft, pos + i, 1, stream);

            if (picked)
            {
            }
            else if (is_greedy)

                ink_head2_pick(s.head_aux, s.logits, s.pick_dev, stream);
            else if (m.head_proxy && !p.logit_bias && p.top_k > 0 && p.top_k <= 256)
                ink_head2_sample(s.head_aux, s.logits, nullptr, 0, p.temperature,
                                 p.top_k, p.top_p, p.min_p, 1.0f, 0.0f, 0.0f, 0,
                                 p.seed, p.counter, s.pick_dev, stream);
            else
                sample_tokens(s.logits, 1, m.hp.n_vocab_padded, nullptr, 0, p,
                              s.pick_dev, stream);
            cuda_ok(cudaMemcpyAsync(s.pick_host + i % 2, s.pick_dev, sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "pick");
            cuda_ok(cudaEventRecord(s.picked[i % 2], stream), "pick");
        };
        if (n > 0)
            launch(0);
        for (int i = 0; i < n; ++i)
        {
            if (i + 1 < n)
                launch(i + 1);
            cuda_ok(cudaEventSynchronize(s.picked[i % 2]), "pick");
            if (!next(s.pick_host[i % 2]))
                break;
        }
        cuda_ok(cudaStreamSynchronize(stream), "decode");
    }
}
