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
        if (fed)
        {
            ink_feed(s.pick_dev, s.tokens_dev, s.pos_dev, stream);
        }
        else
        {
            cuda_ok(cudaMemcpyAsync(s.tokens_dev, s.tokens, n_tok * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "tokens");
            cuda_ok(cudaMemcpyAsync(s.pos_dev, s.pos, n_tok * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "positions");
        }
        g_profile.start(stream);
        iq_embed_rows(m.embd_type, m.embd, m.embd_row_bytes, s.tokens_dev, n_tok, n,
                      s.x, stream);
        trace("embd", -1, s.x, (size_t)n_tok * n, stream);
        ink_rms_norm(s.x, m.tok_norm, s.x, n, n_tok, n, n, hp.eps, stream);
        trace("embd_norm", -1, s.x, (size_t)n_tok * n, stream);
        ink_tau(s.pos_dev, s.tau, n_tok, hp.log_floor, hp.log_alpha, stream);
    }

    fn inject_rows(const model_t &m, state_t &s, cudaStream_t stream) -> void
    {
        const size_t n = m.hp.n_embd;
        for (const state_t::rows_t &r : s.inject)
            cuda_ok(cudaMemcpyAsync(s.x + (size_t)r.at * n, s.img_rows + r.row * n,
                                    (size_t)r.count * n * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "a picture's rows");
    }

    fn window(int left, int most = g_window) -> int
    {
        int n_tok = std::min(left, most);
        if (n_tok > logit_rows)
        {
            while (n_tok > logit_rows && (n_tok % ink_conv_ring <= 2 || n_tok % ink_conv_ring >= ink_conv_ring - 2))
                --n_tok;
            if (n_tok > logit_rows)
                return n_tok;
        }
        int p = 1;
        while (2 * p <= n_tok)
            p *= 2;
        return p;
    }

    struct cursor
    {
        int n_blocks = 0, n_prelude = 0, n_bank = 0;
    };
    struct plan
    {
        int layer_i = 0, ip = 0;
        bool core = false, save_prelude = false, restart = false, messages = false,
             push = false;
        int n_prelude = 0, n_bank = 0, n_blocks_in = 0, n_blocks_ffn = 0;
    };
    fn plan_visit(const hparams &hp, cursor &c, int layer_i) -> plan
    {
        plan p;
        p.layer_i = layer_i;
        p.ip = hp.layer_of(layer_i);
        p.core = hp.in_core(layer_i);

        if (p.core)
        {
            const int pass = hp.pass_of(layer_i);
            if (p.ip == hp.core_start && pass == 0)
            {
                c.n_prelude = c.n_blocks;
                p.save_prelude = true;
            }
            else if (p.ip == hp.core_start)
            {
                c.n_bank = c.n_blocks - c.n_prelude - 1;
                c.n_blocks = c.n_prelude;
                p.restart = true;
            }
            p.messages = pass > 0;
        }
        p.n_prelude = c.n_prelude;
        p.n_bank = c.n_bank;
        p.n_blocks_in = c.n_blocks;

        p.push = p.ip % hp.block == 0;
        if (p.push)
            ++c.n_blocks;
        p.n_blocks_ffn = c.n_blocks;
        return p;
    }

    fn visit_front(const model_t &m, state_t &s, const plan &p, int n_tok,
                   bool readback, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
        const size_t row = (size_t)n_tok * n;
        const layer_t &lay = m.layers[p.ip];
        visit &v = s.visits[p.layer_i];
        for (int k = 0; k < 3; ++k)
            if (g_feat && p.layer_i == feat_visits[k])
                copy(g_feat + (size_t)k * max_window * n, s.x, row, stream);
        if (p.save_prelude)
            copy(s.prelude, s.x, row, stream);

        const bool pass_msgs = n_tok == 1 && fused('M');
        if (p.restart)
        {
            for (int b = 0; b < p.n_bank; ++b)
                copy(s.bank[b], s.blocks[p.n_prelude + 1 + b], row, stream);
            copy(s.bank_last, s.x, row, stream);
            copy(s.x, s.prelude, row, stream);
            if (pass_msgs)
                mix(s.bank, p.n_bank, s.bank_last, m.loop_q4, 4, s.msg_pass, n,
                    n_tok, stream, nullptr, hp.n_core());
        }

        const float *msg =
            pass_msgs ? s.msg_pass + (size_t)4 * (p.ip - hp.core_start) * n
                      : s.msg;
        if (p.messages && !pass_msgs)
            mix(s.bank, p.n_bank, s.bank_last,
                m.loop_q4 + (size_t)4 * (p.ip - hp.core_start) * n, 4, s.msg, n,
                n_tok, stream);

        const bool front = front_on(m, n_tok);

        ink_front_t fa;
        const bool fuse_mix_norm = n_tok == 1 && !front && !p.messages && lay.attn_query && !m.has_dense && !g_trace && !skipped('m') && fused('n') && n % 128 == 0 && n <= 4096;
        const float *in[3] = {s.x, s.x, s.x};
        if (lay.attn_query)
        {
            if (front)
            {
                fa.st = states(s.blocks, p.n_blocks_in, s.x);
                fa.query = lay.attn_query, fa.n_q = lay.n_attn_query,
                fa.mix_out = s.mixed;
            }
            else if (!fuse_mix_norm)
            {
                mix(s.blocks, p.n_blocks_in, s.x, lay.attn_query, lay.n_attn_query,
                    s.mixed, n, n_tok, stream);
            }
            for (int j = 0; j < 3; ++j)
                in[j] = s.mixed + (lay.swa ? 0 : j) * row;
        }

        if (p.messages)
        {
            const float *message[3] = {msg, msg + 2 * row, msg + 3 * row};
            if (front)
                fa.c = controls(lay, 0, 3, in, message, s.inp), fa.h = s.h_rank,
                fa.rank = hp.rank;
            else
                control(hp, lay, s, 0, 3, in, message, s.inp, n_tok, stream);
            for (int j = 0; j < 3; ++j)
                in[j] = s.inp[j];
        }
        const float *normed[3];

        const void *nq[3] = {};
        ink_norms norms;
        const bool skip_q = [&]
        {
            if (!g_mma || n_tok < g_mma_min || m.has_dense)
                return false;
            if (ink_dense_mmq_on())
                return false;
            auto ok = [](const mat_t &w)
            { return dequant_bf16_supported(w.type) || w.type == 18; };
            return ok(lay.wq) && ok(lay.rel) && ok(lay.gate) && ok(lay.wk) && ok(lay.wv);
        }();
        for (int j = 0; j < 3; ++j)
        {
            if (j > 0 && in[j] == in[0] && lay.norm[j] == lay.norm[0])
            {
                normed[j] = normed[0];
                nq[j] = nq[0];
                continue;
            }
            if (m.has_dense)
            {
                ink_rms_norm(in[j], lay.norm[j], s.nrm[j], n, n_tok, n, n, hp.eps,
                             stream);
            }
            else
            {
                void *qj = skip_q ? nullptr : s.xq_in[j];
                nq[j] = qj;
                norms.x[norms.count] = in[j];
                norms.gamma[norms.count] = lay.norm[j];
                norms.out[norms.count] = s.nrm[j];
                norms.q[norms.count++] = qj;
            }
            normed[j] = s.nrm[j];
        }
        if (fuse_mix_norm && norms.count == lay.n_attn_query)
        {
            ink_mix_norm_q8_1(states(s.blocks, p.n_blocks_in, s.x), lay.attn_query,
                              lay.n_attn_query, norms, n, hp.eps, false, stream);
        }
        else if (front && norms.count && (fa.n_q > 0 || fa.c.n > 0))
        {
            fa.norms = norms, fa.eps = hp.eps, fa.exact_sum = false,
            fa.bar = s.front_bar;
            ink_front(fa, n, stream);
        }
        else if (norms.count && fused('n'))
        {
            ink_rms_norm_q8_1_multi(norms, n, n_tok, hp.eps, false, stream);
        }
        else
        {
            for (int j = 0; j < norms.count; ++j)
                ink_rms_norm_q8_1(norms.x[j], norms.gamma[j], norms.out[j],
                                  norms.q[j], n, n_tok, hp.eps, false, stream);
        }
        const int slot = trace_slot(hp, p.layer_i);
        attention(m, lay, v, s, normed, nq, n_tok, slot, stream, p.layer_i);

        ink_residual res;
        const bool fold = fold_tails(n_tok);
        if (fold)
        {
            res.a = s.a;
            res.w = lay.attn_conv;
            res.ring = v.hist_attn;
            res.pos = s.pos_dev;
            res.x = s.x;
            res.keep = p.push ? s.blocks[p.n_blocks_in] : nullptr;
        }
        else if (p.push)
        {
            copy(s.blocks[p.n_blocks_in], s.x, row, stream);
            copy(s.x, s.a, row, stream);
        }
        else
        {
            add_inplace(s.x, s.a, (i64)row, stream);
        }
        trace("ffn_inp", slot, s.x, row, stream);

        if (front && fused('r'))
        {
            ink_front_t ff;
            ff.st = states(s.blocks, p.n_blocks_ffn, s.x);
            ff.query = lay.ffn_query, ff.n_q = 1, ff.mix_out = s.f;
            if (fold)
                ff.res = res;
            if (p.messages)
            {
                const float *cur = s.f, *message = msg + row;
                ff.c = controls(lay, 3, 1, &cur, &message, &s.f), ff.h = s.h_rank,
                ff.rank = hp.rank;
            }
            ff.norms.x[0] = s.f, ff.norms.gamma[0] = lay.ffn_norm,
            ff.norms.q[0] = s.fq, ff.norms.count = 1;
            ff.eps = hp.eps, ff.exact_sum = true;
            ff.router_w = lay.router, ff.router16 = lay.router16,
            ff.logits = s.route, ff.bias = lay.router_bias, ff.ids = s.ids_dev;
            ff.weights = s.weights_dev, ff.n_expert = hp.n_expert,
            ff.n_used = hp.n_used, ff.w_scale = hp.w_scale, ff.core = p.core;
            ff.done = s.done, ff.bar = s.front_bar;
            ink_front(ff, n, stream);
            stage("ffn mix, control, norm, router", stream);
            if (readback)
            {
                const size_t picks = (size_t)n_tok * hp.n_used;
                cuda_ok(cudaMemcpyAsync(s.ids, s.ids_dev, picks * sizeof(i32),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
                cuda_ok(cudaMemcpyAsync(s.weights, s.weights_dev,
                                        picks * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
            }
            return;
        }
        const bool use_r8 = n_tok == 1 && lay.router8 && fused('r') && fused('R') && !g_trace && !g_check && !skipped('m') && n % 128 == 0 && n <= 4096;
        if (use_r8 && !p.messages)
        {
            ink_norms fnrm;
            fnrm.gamma[0] = lay.ffn_norm;
            fnrm.out[0] = nullptr;
            fnrm.q[0] = s.fq;
            fnrm.count = 1;
            ink_mix_norm_q8_1(states(s.blocks, p.n_blocks_ffn, s.x), lay.ffn_query,
                              1, fnrm, n, hp.eps, true, stream,
                              fold ? &res : nullptr);
            stage("ffn mix, norm", stream);
            ink_router8_q8(lay.router8, s.fq, s.route, lay.router_bias, s.ids_dev,
                           s.weights_dev, n, hp.n_expert, hp.n_used, hp.w_scale,
                           s.done, stream, p.core);
            if (readback)
            {
                const size_t picks = (size_t)n_tok * hp.n_used;
                cuda_ok(cudaMemcpyAsync(s.ids, s.ids_dev, picks * sizeof(i32),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
                cuda_ok(cudaMemcpyAsync(s.weights, s.weights_dev,
                                        picks * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
            }
            stage("router", stream);
            return;
        }
        mix(s.blocks, p.n_blocks_ffn, s.x, lay.ffn_query, 1, s.f, n, n_tok, stream,
            fold ? &res : nullptr);
        if (p.messages)
        {
            const float *cur = s.f, *message = msg + row;
            control(hp, lay, s, 3, 1, &cur, &message, &s.f, n_tok, stream);
        }
        static const bool r8_msg = []
        {
            const char *v = std::getenv("LITOR_INK_R8_MSG");
            return !v || *v != '0';
        }();
        if (use_r8 && r8_msg)
        {
            ink_rms_norm_q8_1(s.f, lay.ffn_norm, nullptr, s.fq, n, 1, hp.eps, true,
                              stream);
            stage("ffn mix, control, norm", stream);
            ink_router8_q8(lay.router8, s.fq, s.route, lay.router_bias, s.ids_dev,
                           s.weights_dev, n, hp.n_expert, hp.n_used, hp.w_scale,
                           s.done, stream, p.core);
            if (readback)
            {
                const size_t picks = (size_t)n_tok * hp.n_used;
                cuda_ok(cudaMemcpyAsync(s.ids, s.ids_dev, picks * sizeof(i32),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
                cuda_ok(cudaMemcpyAsync(s.weights, s.weights_dev,
                                        picks * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
            }
            stage("router", stream);
            return;
        }
        if (n_tok == 1 && fused('r') && fused('R') && !g_trace && !g_check && hp.n_expert >= n / 32)
        {
            stage("ffn mix, control", stream);
            if (lay.router16)
                ink_router_norm16(lay.router16, s.f, lay.ffn_norm, hp.eps, s.fq,
                                  s.route, lay.router_bias, s.ids_dev,
                                  s.weights_dev, n, hp.n_expert, hp.n_used,
                                  hp.w_scale, s.done, stream, p.core);
            else
                ink_router_norm(lay.router, s.f, lay.ffn_norm, hp.eps, s.fq,
                                s.route, lay.router_bias, s.ids_dev, s.weights_dev,
                                n, hp.n_expert, hp.n_used, hp.w_scale, s.done,
                                stream, p.core);
            if (readback)
            {
                const size_t picks = (size_t)n_tok * hp.n_used;
                cuda_ok(cudaMemcpyAsync(s.ids, s.ids_dev, picks * sizeof(i32),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
                cuda_ok(cudaMemcpyAsync(s.weights, s.weights_dev,
                                        picks * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "picks");
            }
            stage("router", stream);
            return;
        }

        ink_rms_norm_q8_1(s.f, lay.ffn_norm, s.f, s.fq, n, n_tok, hp.eps, true,
                          stream);
        trace("ffn_norm", slot, s.f, row, stream);
        stage("ffn mix, control, norm", stream);
        route(m, lay, s, s.f, n_tok, readback, stream, p.core);
        stage("router", stream);
    }

    fn visit_finish(const model_t &m, state_t &s, const plan &p, int n_tok,
                    cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const size_t row = (size_t)n_tok * hp.n_embd;
        const int slot = trace_slot(hp, p.layer_i);

        float *out = n_tok >= 32 ? s.conv_tmp : s.moe;
        if (s.batch_ids)
        {
            for (int b = 0; b < n_tok; ++b)
                ink_conv(s.moe + (size_t)b * hp.n_embd,
                         visit_of(s, s.batch_ids[b], p.layer_i).hist_ffn,
                         s.pos_dev + b, m.layers[p.ip].ffn_conv, nullptr,
                         out + (size_t)b * hp.n_embd, hp.n_embd, 1, 1, stream);
        }
        else
        {
            ink_conv(s.moe, s.visits[p.layer_i].hist_ffn, s.pos_dev,
                     m.layers[p.ip].ffn_conv, nullptr, out, hp.n_embd, 1, n_tok,
                     stream);
        }
        trace("ffn_out", slot, out, row, stream);
        add_inplace(s.x, out, (i64)row, stream);
        trace("l_out", slot, s.x, row, stream);
    }

    fn visit_back(const model_t &m, state_t &s, const plan &p, int n_tok,
                  cudaStream_t stream, bool pull = false) -> void
    {
        if (pull)
        {
            static const float cold_min = []
            {
                const char *v = std::getenv("LITOR_INK_COLD_MIN");
                return v ? (float)std::atof(v) : 0.0f;
            }();
            static const int cold_cap = []
            {
                const char *v = std::getenv("LITOR_INK_COLD_CAP");
                return v ? std::atoi(v) : 0;
            }();
            static const float cold_mass = []
            {
                const char *v = std::getenv("LITOR_INK_COLD_MASS");
                return v ? (float)std::atof(v) : 0.0f;
            }();
            const residents_t &r = s.residents[p.ip];
            const bool prune_outer = n_tok == 1 && !p.core;
            ink_expert_pull(r.slot, r.spares, s.ids_dev, n_tok * m.hp.n_used,
                            r.staged_dev, r.stride, s.pull_work,
                            s.pull_log + (size_t)p.layer_i * pull_row, stream,
                            s.weights_dev, prune_outer ? cold_min : 0.0f,
                            prune_outer ? cold_cap : 0,
                            prune_outer ? cold_mass : 0.0f);
        }

        ink_residual tail;
        const bool fold = fold_tails(n_tok);
        if (fold)
        {
            tail.w = m.layers[p.ip].ffn_conv;
            tail.ring = s.visits[p.layer_i].hist_ffn;
            tail.pos = s.pos_dev;
            tail.x = s.x;
        }
        experts_fast(m, s.residents[p.ip], s, s.f, s.moe, 0, n_tok, stream,
                     fold ? &tail : nullptr);
        stage("experts", stream);
        if (!fold)
            visit_finish(m, s, p, n_tok, stream);
        stage("ffn conv, add", stream);
    }

    fn final_state(const model_t &m, state_t &s, const cursor &c, int n_tok,
                   cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
        mix(s.blocks, c.n_blocks, s.x, m.output_query, 1, s.f, n, n_tok, stream);
        ink_rms_norm(s.f, m.output_norm, s.h, n, n_tok, n, n, hp.eps, stream);
        if (g_feat)
            copy(g_feat + (size_t)3 * max_window * n, s.h, (size_t)n_tok * n,
                 stream);
        trace("result_norm", -1, s.h, (size_t)n_tok * n, stream);
        stage("ffn conv, add, final mix", stream);
    }

    fn head(const model_t &m, state_t &s, const cursor &c, int n_tok,
            cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
        if (n_tok > logit_rows)
            throw std::runtime_error("a pass this long keeps no logits");
        if (n_tok == 1 && !g_feat && !g_trace && !m.has_dense && m.has_native && !skipped('m') && !skipped('q') && fused('n') && n % 128 == 0 && n <= 4096)
        {
            ink_norms fnrm;
            fnrm.gamma[0] = m.output_norm;
            fnrm.out[0] = s.h;
            fnrm.q[0] = s.xq;
            fnrm.count = 1;
            ink_mix_norm_q8_1(states(s.blocks, c.n_blocks, s.x), m.output_query, 1,
                              fnrm, n, hp.eps, false, stream);
            stage("ffn conv, add, final mix", stream);
        }
        else
        {
            final_state(m, s, c, n_tok, stream);
            quantize(m, s, s.h, n, n_tok, stream);
        }
        if (n_tok == 1 && m.head_proxy)
        {
            ink_head2(m.head_proxy, m.output.data, m.output.type, s.xq, s.h,
                      s.proxy_logits, s.head_aux, s.logits, n, hp.n_vocab,
                      hp.n_vocab_padded, hp.softcap, stream, m.head_bits,
                      m.head_select);
            static const bool check = []
            {
                const char *v = std::getenv("LITOR_INK_HEAD_CHECK");
                return v && *v == '1';
            }();

            if (check)
            {
                float *full = s.logits + hp.n_vocab_padded;
                gemv(m.output, s, full, 1, stream);
                ink_softcap(full, hp.n_vocab_padded, hp.n_vocab, 1, hp.softcap,
                            stream);
                std::vector<float> a(hp.n_vocab), b(hp.n_vocab);
                cuda_ok(cudaStreamSynchronize(stream), "head check");
                cuda_ok(cudaMemcpy(a.data(), s.logits, a.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost),
                        "head check");
                cuda_ok(cudaMemcpy(b.data(), full, b.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost),
                        "head check");
                std::vector<int> idx(hp.n_vocab);
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                                  [&](int x, int y)
                                  { return b[x] > b[y]; });
                int missed = 0, missed20 = 0, kept = 0;
                float worst = 0.0f;
                for (int i = 0; i < 64; ++i)
                    if (std::isinf(a[idx[i]]))
                        ++missed, missed20 += i < 20;
                    else
                        worst = std::max(worst, std::fabs(a[idx[i]] - b[idx[i]]));
                std::fprintf(stderr, "head top20 missed %d\n", missed20);
                for (float v : a)
                    kept += !std::isinf(v);
                std::fprintf(stderr,
                             "head check: %d of the top 64 missed, %d rows kept, "
                             "top1 %s, worst gap %.4f\n",
                             missed, kept,
                             idx[0] == (int)(std::max_element(a.begin(), a.end()) - a.begin())
                                 ? "same"
                                 : "DIFFERS",
                             worst);
            }
            stage("head", stream);
            return;
        }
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
        inject_rows(m, s, stream);
        cursor c;
        const size_t picks = (size_t)n_tok * hp.n_used;
        for (int layer_i = 0; layer_i < hp.n_visit; ++layer_i)
        {
            const plan p = plan_visit(hp, c, layer_i);
            const layer_t &lay = m.layers[p.ip];
            s.ids_dev = s.ids_all + layer_i * picks;
            const residents_t *rp =
                path == expert_path::ref ? nullptr : &s.residents[p.ip];
            const bool need_host =
                !rp || !rp->full || rp->staged_dev != nullptr || check || g_trace;
            visit_front(m, s, p, n_tok, need_host, stream);
            if (need_host)
                cuda_ok(cudaStreamSynchronize(stream), "the router");
            stage("router + host wait", stream);
            if (path == expert_path::ref)
            {
                experts_ref(m, lay, s, s.f, s.moe, n_tok, stream);
            }
            else
            {
                residents_t &r = s.residents[p.ip];

                if (r.staged_dev)
                {
                    r.note(s.ids, picks, n_tok < g_split ? -1e30f : 0.0f, stream,
                           n_tok);
                    r.tally(s.ids, picks);
                }

                if (r.full || r.staged_dev)
                    experts_fast(m, r, s, s.f, s.moe, 0, n_tok, stream);
                else
                    experts_by_runs(m, s, p.ip, n_tok, stream);
                if (check)
                {
                    ensure_ref_buffers(m, s);
                    experts_ref(m, lay, s, s.f, s.moe_ref, n_tok, stream);
                    cuda_ok(cudaStreamSynchronize(stream), "check");
                    s.check_worst[p.ip] = std::max(
                        s.check_worst[p.ip],
                        relative_gap(s.moe, s.moe_ref, (size_t)n_tok * hp.n_embd));
                }
            }
            if (g_trace)
            {
                const int slot = trace_slot(hp, layer_i);
                trace("ffn_moe_logits", slot, s.route, (size_t)n_tok * hp.n_expert,
                      stream);
                std::printf("trace ffn_moe_topk-%d:", slot);
                for (int i = 0; i < n_tok * hp.n_used; ++i)
                    std::printf(" %d:%.4f", s.ids[i], s.weights[i]);
                std::printf("\n");
            }
            stage("experts", stream);
            visit_finish(m, s, p, n_tok, stream);
        }
        if (n_tok <= logit_rows)
            head(m, s, c, n_tok, stream);

        else if (g_feat)
            final_state(m, s, c, n_tok, stream);
    }
}
