#pragma once

#include "serve.h"

fn kernel_bench(const model_t &m, state_t &s, cudaStream_t stream) -> void
{
    const hparams &hp = m.hp;
    auto run = [&](const char *what, int count, auto body)
    {
        core::CapturedGraph g;
        std::string err;
        g.begin(stream, err);
        for (int i = 0; i < count; ++i)
            body();
        g.end(stream, err);
        g.launch(stream, err);
        cudaStreamSynchronize(stream);
        const auto t0 = steady::now();
        for (int r = 0; r < 20; ++r)
            g.launch(stream, err);
        cudaStreamSynchronize(stream);
        std::printf("kbench %-28s %7.2f us a node\n", what,
                    seconds(t0, steady::now()) * 1e6 / 20 / count);
    };
    const int n = hp.n_embd;
    s.pos[0] = 5;
    cudaMemcpy(s.pos_dev, s.pos, 4, cudaMemcpyHostToDevice);
    run("tau (1 thread block)", 1000, [&]
        { ink_tau(s.pos_dev, s.tau, 1, hp.log_floor, hp.log_alpha, stream); });
    run("rms_norm 2304", 1000,
        [&]
        { ink_rms_norm(s.x, nullptr, s.f, n, 1, n, n, hp.eps, stream); });
    run("add 2304", 1000, [&]
        { add_inplace(s.f, s.x, n, stream); });
    run("copy 2304 (memcpy node)", 1000, [&]
        { copy(s.f, s.x, n, stream); });
    run("router gemv 128x2304", 500,
        [&]
        {
            fgemv(m.layers[0].router, s.x, s.route, n, hp.n_expert, 1, stream);
        });
    run("route", 1000,
        [&]
        {
            ink_route(s.route, nullptr, s.ids_dev, s.weights_dev, hp.n_expert,
                      hp.n_used, 1, hp.w_scale, stream);
        });
    if (m.has_dense)
        run("quantize dense", 1000,
            [&]
            { dense_quantize(s.x, s.act, n, 1, stream); });
    run("quantize q8_1", 1000,
        [&]
        { native_quantize_q8_1(s.x, s.xq, n, 1, stream); });
    for (const mat_t *w :
         {&m.layers[0].wq, &m.layers[0].wk, &m.layers[0].wo, &m.layers[0].gate,
          &m.layers[0].rel, &m.layers[3].wq, &m.layers[3].gate})
        run(("gemv type " + std::to_string(w->type) + " " + std::to_string(w->n_out) + "x" + std::to_string(w->n_in))
                .c_str(),
            200, [&]
            { gemv(*w, s, s.q, 1, stream); });
    run(("head gemv type " + std::to_string(m.output.type)).c_str(), 20,
        [&]
        { gemv(m.output, s, s.logits, 1, stream); });
    run("head softcap", 200,
        [&]
        {
            ink_softcap(s.logits, hp.n_vocab_padded, hp.n_vocab, 1, hp.softcap,
                        stream);
        });
    if (m.head_proxy)
        run("head in two steps (5 nodes)", 20,
            [&]
            {
                ink_head2(m.head_proxy, m.output.data, m.output.type, s.xq, s.h,
                          s.proxy_logits, s.head_aux, s.logits, n, hp.n_vocab,
                          hp.n_vocab_padded, hp.softcap, stream, m.head_bits,
                          m.head_select);
            });
    {
        sampling chat;
        chat.temperature = 1.0f, chat.top_p = 0.95f, chat.top_k = 20;
        run("pick greedy", 200,
            [&]
            {
                sample_tokens(s.logits, 1, hp.n_vocab_padded, nullptr, 0,
                              sampler(sampling{}, 5), s.pick_dev, stream);
            });
        if (m.head_proxy)
            run("pick greedy, two-step head", 200, [&]
                { ink_head2_pick(s.head_aux, s.logits, s.pick_dev, stream); });
        run("pick t 1, top_p .95, top_k 20", 200,
            [&]
            {
                sample_tokens(s.logits, 1, hp.n_vocab_padded, nullptr, 0,
                              sampler(chat, 5), s.pick_dev, stream);
            });
    }
    {
        const layer_t &lay = m.layers[hp.core_start];
        visit &v = s.visits[hp.core_start];
        const int hd = hp.head_dim, kvdim = hp.kv_dim();
        run("mix 5 states 1 query", 500,
            [&]
            {
                mix(s.blocks, 4, s.x, lay.attn_query, 1, s.mixed, n, 1, stream);
            });
        run("mix bank states 4 queries", 500,
            [&]
            {
                mix(s.bank, (int)s.bank.size(), s.bank_last, m.loop_q4, 4,
                    s.msg, n, 1, stream);
            });
        const float *in[3] = {s.x, s.x, s.x};
        const float *msg[3] = {s.msg, s.msg + 2 * n, s.msg + 3 * n};
        run("control 3 modules (2 nodes)", 300,
            [&]
            { control(hp, lay, s, 0, 3, in, msg, s.inp, 1, stream); });
        run("control 1 module (2 nodes)", 300,
            [&]
            { control(hp, lay, s, 3, 1, in, msg, s.inp, 1, stream); });

        if (front_on(m, 1))
        {
            ink_front_t fa, ff;
            fa.st = states(s.blocks, 4, s.x),
            fa.query = lay.attn_query ? lay.attn_query : m.loop_q4, fa.n_q = 1;
            fa.mix_out = s.mixed;
            const float *ain[3] = {s.mixed, s.mixed, s.mixed};
            fa.c = controls(lay, 0, 3, ain, msg, s.inp), fa.h = s.h_rank,
            fa.rank = hp.rank;
            for (int j = 0; j < 3; ++j)
            {
                fa.norms.x[j] = s.inp[j], fa.norms.gamma[j] = lay.norm[j],
                fa.norms.out[j] = s.nrm[j];
                fa.norms.q[j] = s.xq_in[j];
            }
            fa.norms.count = 3, fa.eps = hp.eps, fa.bar = s.front_bar;
            ff.st = states(s.blocks, 4, s.x), ff.query = lay.ffn_query,
            ff.n_q = 1, ff.mix_out = s.f;
            const float *fcur = s.f;
            ff.c = controls(lay, 3, 1, &fcur, &msg[1], &s.f), ff.h = s.h_rank,
            ff.rank = hp.rank;
            ff.norms.x[0] = s.f, ff.norms.gamma[0] = lay.ffn_norm,
            ff.norms.q[0] = s.fq, ff.norms.count = 1;
            ff.eps = hp.eps, ff.exact_sum = true, ff.router_w = lay.router,
            ff.logits = s.route;
            ff.bias = lay.router_bias, ff.ids = s.ids_dev,
            ff.weights = s.weights_dev, ff.n_expert = hp.n_expert;
            ff.n_used = hp.n_used, ff.w_scale = hp.w_scale, ff.done = s.done,
            ff.bar = s.front_bar;
            run("front attn: mix, 3 controls, 3 norms", 300,
                [&]
                { ink_front(fa, n, stream); });
            run("front ffn: mix, control, norm, router", 300,
                [&]
                { ink_front(ff, n, stream); });
            long long *st = device_zeros<long long>(8);
            int rate = 0;
            cudaDeviceGetAttribute(&rate, cudaDevAttrClockRate, 0);
            for (ink_front_t *f : {&fa, &ff})
            {
                f->stamps = st;
                ink_front(*f, n, stream);
                cudaStreamSynchronize(stream);
                long long h[8] = {};
                cudaMemcpy(h, st, sizeof(h), cudaMemcpyDeviceToHost);
                std::printf(
                    "kbench front %s steps (us): mix %.2f, h %.2f, out %.2f, "
                    "norms %.2f, rest %.2f\n",
                    f == &fa ? "attn" : "ffn", (h[1] - h[0]) * 1e3 / rate,
                    (h[2] - h[1]) * 1e3 / rate, (h[3] - h[2]) * 1e3 / rate,
                    (h[4] - h[3]) * 1e3 / rate, (h[5] - h[4]) * 1e3 / rate);
                f->stamps = nullptr;
            }
            cudaFree(st);
        }
        run("conv k", 1000,
            [&]
            {
                ink_conv(s.k, v.hist_k, s.pos_dev, lay.k_conv, nullptr, s.k,
                         kvdim, hp.n_head_kv, 1, stream);
            });
        run("conv a", 1000,
            [&]
            {
                ink_conv(s.a, v.hist_attn, s.pos_dev, lay.attn_conv, nullptr,
                         s.a, n, 1, 1, stream);
            });
        for (int pos : {30, 250, 1000, 1900})
        {
            s.pos[0] = pos;
            cudaMemcpy(s.pos_dev, s.pos, 4, cudaMemcpyHostToDevice);
            for (int layer_i : {hp.core_start, hp.core_start + 5})
            {
                const layer_t &attn_lay = m.layers[layer_i];
                visit &va = s.visits[layer_i];
                for (bool wd : {false, true})
                    run(("attention pos " + std::to_string(pos) + (attn_lay.swa ? " swa" : " full") + (wd ? " decode" : ""))
                            .c_str(),
                        200,
                        [&]
                        {
                            ink_attn a;
                            a.warp_decode = wd;
                            a.done = wd ? s.done + 1 : nullptr;
                            a.q = s.q, a.r = s.r, a.sink = s.sink, a.gate = s.g,
                            a.q_scale = attn_lay.q_clip,
                            a.r_scale = attn_lay.rel_clip;
                            a.rel_bias = attn_lay.rel_bias,
                            a.k_cache = va.k_cache, a.v_cache = va.v_cache,
                            a.out = s.att;
                            a.scratch = s.attn_scratch, a.n_head = hp.n_head,
                            a.n_head_kv = hp.n_head_kv, a.head_dim = hd;
                            a.n_rel = hp.n_rel, a.extent = attn_lay.extent,
                            a.window = attn_lay.swa ? hp.n_swa : 0,
                            a.ring_rows = va.ring;
                            a.max_keys = std::max(s.n_ctx, hp.n_swa),
                            a.scale = 0.088f, a.q_clip = hp.qk_clip;
                            a.r_clip = hp.rel_clip;
                            ink_attention(a, s.pos_dev, 1, stream);
                        });
            }
        }
        residents_t &r = s.residents[hp.core_start];
        run("gate_mul", 1000,
            [&]
            { ink_gate_mul(s.att, s.g, s.att, hp.q_dim(), stream); });
        run("expert q8_1 quantize", 1000,
            [&]
            { ink_quantize_q8_1(s.f, s.fq, n, 1, stream); });
        run("expert gate_up x8", 100,
            [&]
            {
                ink_expert_gate_up(r.dev, s.ids_dev, s.fq, s.gu_all, 1,
                                   hp.n_used, s.miss, stream);
            });
        run("expert situ x8", 300,
            [&]
            {
                ink_expert_situ(r.dev, s.ids_dev, s.gu_all, s.actq, hp.n_used,
                                hp.situ_beta, hp.situ_lb, stream);
            });
        run("expert down x8", 100,
            [&]
            {
                ink_expert_down(r.dev, s.ids_dev, s.weights_dev, s.actq, s.moe,
                                1, hp.n_used, stream);
            });
        std::printf("expert types: gate|up %d, down %d\n", r.dev.type_gu,
                    r.dev.type_d);
        for (int l : {0, 8, 12, 16, 20})
        {
            residents_t &rr = s.residents[l];
            if (rr.cap < hp.n_expert)
            {
                std::vector<i32> first(8);
                std::iota(first.begin(), first.end(), 0);
                rr.ensure(first, 1, stream);
            }
            std::vector<i32> ids = {0, 1, 2, 3, 4, 5, 6, 7};
            cudaMemcpy(s.ids_dev, ids.data(), 32, cudaMemcpyHostToDevice);
            cudaStreamSynchronize(stream);
            const std::string tag = "L" + std::to_string(l) + " types " + std::to_string(rr.dev.type_gu) + "/" + std::to_string(rr.dev.type_d);
            run((tag + " gate_up x8").c_str(), 100,
                [&]
                {
                    ink_expert_gate_up(rr.dev, s.ids_dev, s.fq, s.gu_all, 1,
                                       hp.n_used, s.miss, stream);
                });
            run((tag + " down x8").c_str(), 100,
                [&]
                {
                    ink_expert_down(rr.dev, s.ids_dev, s.weights_dev, s.actq,
                                    s.moe, 1, hp.n_used, stream);
                });
            if (rr.dev.type_gu == 22)
                for (bool down : {false, true})
                {
                    size_t bytes = 0;
                    run((tag + (down ? " down" : " gate_up") + " bytes alone")
                            .c_str(),
                        100,
                        [&]
                        {
                            bytes = ink_expert_read(rr.dev, down, s.ids_dev,
                                                    hp.n_used, s.moe, stream);
                        });
                    std::printf("  (%.2f MB a call)\n", bytes / 1e6);
                }
        }
    }
}
