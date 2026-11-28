#pragma once

#include "engine.h"

namespace
{

    fn parse_gen(const std::string &line, int &max_new, sampling &sp,
                 std::vector<i32> &ids, std::string &err,
                 std::string *file = nullptr, int *slot = nullptr,
                 int *pen_from = nullptr) -> bool
    {
        std::vector<std::string> f;
        for (size_t p = 0; p < line.size();)
        {
            const size_t q = std::min(line.find(' ', p), line.size());
            if (q > p)
                f.push_back(line.substr(p, q - p));
            p = q + 1;
        }
        const size_t base = slot ? 2u : 1u;
        const size_t need = base + (file ? 3u : 2u);
        if (f.size() < need)
            return err = slot ? "BGEN: needs <slot> <max_new> and token ids"
                              : "GEN needs <max_new> and token ids (GENI: and the "
                                "embeddings file)",
                   false;
        if (file)
            *file = f[f.size() - 2];
        try
        {
            if (slot)
                *slot = std::stoi(f[1]);
            max_new = std::stoi(f[base]);
            for (size_t i = base + 1; i + (file ? 2 : 1) < f.size(); ++i)
            {
                const size_t eq = f[i].find('=');
                const std::string k = f[i].substr(0, eq),
                                  v = eq == std::string::npos ? ""
                                                              : f[i].substr(eq + 1);
                if (k == "temperature")
                    sp.temperature = std::stof(v);
                else if (k == "top_p")
                    sp.top_p = std::stof(v);
                else if (k == "top_k")
                    sp.top_k = std::stoi(v);
                else if (k == "min_p")
                    sp.min_p = std::stof(v);
                else if (k == "seed")
                    sp.seed = std::stoull(v);
                else if (k == "penalty_repeat")
                    sp.penalty_repeat = std::stof(v);
                else if (k == "penalty_freq")
                    sp.penalty_freq = std::stof(v);
                else if (k == "penalty_present")
                    sp.penalty_present = std::stof(v);
                else if (k == "penalty_last_n")
                    sp.penalty_last_n = std::stoi(v);
                else if (k == "pen_from" && pen_from)
                    *pen_from = std::stoi(v);
            }
            for (size_t p = 0; p < f.back().size();)
            {
                const size_t q = std::min(f.back().find(',', p), f.back().size());
                const long v = std::stol(f.back().substr(p, q - p));
                if (v < 0 || v > 0x7fffffffL || ids.size() >= (1u << 20))
                    return err = "token id out of range", false;
                ids.push_back((i32)v);
                p = q + 1;
            }
        }
        catch (const std::exception &)
        {
            return err = "invalid numeric parameter in request", false;
        }
        if (!std::isfinite(sp.temperature) || !std::isfinite(sp.top_p) || !std::isfinite(sp.min_p) || !std::isfinite(sp.penalty_repeat) || !std::isfinite(sp.penalty_freq) || !std::isfinite(sp.penalty_present))
            return err = "non-finite sampling parameter", false;
        if (max_new <= 0 || max_new > (1 << 20) || ids.empty())
            return err = slot ? "BGEN: needs positive max_new and token ids"
                              : "GEN needs a positive max_new and at least one "
                                "token id",
                   false;
        if (slot && (*slot < 0 || *slot >= logit_rows))
            return err = "BGEN: slot out of range", false;
        if (pen_from && *pen_from < 0)
            *pen_from = 0;
        return true;
    }

    fn serve(engine &e, int n_ctx) -> int
    {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        std::atomic<bool> stop{false}, eof{false};
        std::atomic<bool> slot_stop[logit_rows];
        for (int k = 0; k < logit_rows; ++k)
            slot_stop[k] = false;
        std::thread reader(
            [&]
            {
                for (std::string line; std::getline(std::cin, line);)
                {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
                        line.pop_back();
                    if (line == "STOP")
                    {
                        stop = true;
                        continue;
                    }
                    if (line.rfind("BSTOP ", 0) == 0)
                    {
                        const int b = std::atoi(line.c_str() + 6);
                        if (b >= 0 && b < logit_rows)
                            slot_stop[b] = true;
                        cv.notify_one();
                        continue;
                    }
                    if (line == "BYIELD" || line.rfind("BYIELD ", 0) == 0)
                        continue;
                    std::lock_guard<std::mutex> lock(mu);
                    lines.push_back(line);
                    cv.notify_one();
                }
                eof = true;
                cv.notify_one();
            });
        reader.detach();
        size_t free_b = 0, total_b = 0, slots = 0, exp_bytes = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        for (const residents_t &r : e.s.residents)
        {
            slots += r.cap;
            exp_bytes += r.stride * (size_t)r.cap;
        }
        std::printf("INFO engine=litor-engine context=%d expert_slots=%zu "
                    "expert_total=%d expert_mib=%zu "
                    "vram_free_mib=%zu vram_elastic=%d "
                    "conversation_cache_mib=%zu conversation_cache_slots=%d",
                    n_ctx, slots, e.m.hp.n_layer * e.m.hp.n_expert,
                    exp_bytes >> 20, free_b >> 20, e.s.elastic ? 1 : 0,
                    e.park_budget >> 20, e.park_budget ? e.park_slots : 0);
        if (e.s.batch_slots > 1)
            std::printf(" batch_slots=%d slot_cache=1", e.s.batch_slots);
        std::printf("\nREADY %d stop\n", n_ctx);
        std::fflush(stdout);
    }
}
