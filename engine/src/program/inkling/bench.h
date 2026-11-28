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
}
