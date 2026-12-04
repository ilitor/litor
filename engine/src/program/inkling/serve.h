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
                if (v < 0 || v > 0x7fffffffL || ids.size() >= (1u << 20) + 1u)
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
        if (sp.temperature > 0.0f && sp.seed == 0)
        {
            static std::atomic<u64> seq{1};
            u64 z = (u64)std::chrono::high_resolution_clock::now().time_since_epoch().count() ^
                    (seq.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            sp.seed = (z ^ (z >> 31)) | 1ULL;
        }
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
        auto emit_bt = [](int slot, i32 tok)
        {
            std::printf("BT %d %d\n", slot, tok);
        };
        auto emit_bdone = [](int slot, int gen, const char *fin, double ms)
        {
            std::printf("BDONE %d %d %s %.0f\n", slot, gen, fin, ms);
        };
        auto step_active = [&]
        {
            if (e.step_batch(slot_stop, emit_bt, emit_bdone))
                std::fflush(stdout);
        };
        for (;;)
        {
            std::string line;
            {
                std::unique_lock<std::mutex> lock(mu);
                if (e.active_count() > 0)
                {
                    if (!lines.empty())
                    {
                        line = std::move(lines.front());
                        lines.pop_front();
                    }
                    else if (eof)
                    {
                        return 0;
                    }
                }
                else
                {
                    cv.wait(lock, [&]
                            { return !lines.empty() || eof; });
                    if (lines.empty())
                        return 0;
                    line = std::move(lines.front());
                    lines.pop_front();
                }
            }
            if (line.empty())
            {
                step_active();
                continue;
            }
            if (line == "QUIT")
                return 0;

            if (line.rfind("BCO ", 0) == 0)
            {
                const int b = std::atoi(line.c_str() + 4);
                std::printf("BCOK %d\n", b);
                std::fflush(stdout);
                continue;
            }

            if (line.rfind("SWAP", 0) == 0)
            {
                cuda_ok(cudaStreamSynchronize(e.stream), "swap");
                const int rows = embed_swap(e.m, line.size() > 5 ? line.substr(5)
                                                                 : std::string());

                e.reset_all();
                e.parked.clear();
                e.park_bytes = 0;
                if (rows < 0)
                    std::printf("ERR the swap file %s cannot be read\n",
                                line.substr(5).c_str());
                else
                    std::printf("SWAP rows=%d\n", rows);
                std::fflush(stdout);
                continue;
            }

            if (line.rfind("VRAM", 0) == 0)
            {
                const bool given = line.size() > 5;
                if (!e.s.elastic && given)
                {
                    std::printf("ERR the expert caches do not resize here: start "
                                "with --vram-elastic\n");
                }
                else
                {
                    if (given)
                        reserve_vram(
                            e.m, e.s, e.graphs,
                            (size_t)std::max(0L, std::atol(line.c_str() + 5))
                                << 20,
                            e.stream);
                    else if (e.s.elastic)
                        reserve_vram(e.m, e.s, e.graphs, 0, e.stream);
                    size_t bytes = 0, full = 0;
                    slots = 0;
                    for (const residents_t &r : e.s.residents)
                    {
                        slots += r.cap;
                        bytes += r.stride * (size_t)r.cap;
                        full += r.stride * r.slot_of.size();
                    }
                    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
                    std::printf("VRAM expert_slots=%zu expert_cache_mib=%zu "
                                "expert_cache_full_mib=%zu vram_free_mib=%zu\n",
                                slots, bytes >> 20, full >> 20, free_b >> 20);
                }
            }
            else if (line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0)
            {
                const bool pictures = line[3] == 'I';
                int max_new = 0, pen_from = -1;
                sampling sp;
                std::vector<i32> ids;
                std::string err, file;
                if (!parse_gen(line, max_new, sp, ids, err,
                               pictures ? &file : nullptr, nullptr, &pen_from) ||
                    (int)ids.size() + 1 > n_ctx)
                {
                    std::printf("ERR %s\n",
                                err.empty() ? "the prompt does not fit the context"
                                            : err.c_str());
                }
                else if (std::any_of(ids.begin(), ids.end(), [&](i32 id)
                                     { return id < 0 || id >= e.m.hp.n_vocab; }))
                {
                    std::printf("ERR a token id is outside the vocabulary\n");
                }
                else if (pictures && !(err = e.images(file, ids)).empty())
                {
                    std::printf("ERR %s\n", err.c_str());
                }
                else
                {
                    stop = false;
                    const auto r = e.generate(
                        ids, max_new, sp,
                        [](i32 t)
                        {
                            std::printf("T %d\n", t);
                            std::fflush(stdout);
                        },
                        [&]
                        { return stop.load(); },

                        [total = ids.size(), shown = 0](int pos, int read,
                                                        double ms) mutable
                        {
                            if (read - shown < 64 && (size_t)pos != total)
                                return;
                            shown = read;
                            std::printf("PP %d %zu %.0f %.1f\n", pos, total, ms,
                                        read / std::max(ms, 1.0) * 1e3);
                            std::fflush(stdout);
                        },
                        [](int reused)
                        {
                            std::printf("RESUME %d\n", reused);
                            std::fflush(stdout);
                        },
                        pen_from);
                    std::printf("DONE %zu %zu %.0f %.0f %s 0 0 %d 0 0 0 0 0 %d\n",
                                r.tokens.size(), ids.size(), r.prompt_ms,
                                r.decode_ms, r.finish, r.reused, r.prompt_read);
                }
            }
            else if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0)
            {
                const bool pictures = line[4] == 'I';
                int slot = -1, max_new = 0, pen_from = -1;
                sampling sp;
                std::vector<i32> ids;
                std::string err, file;
                if (!parse_gen(line, max_new, sp, ids, err,
                               pictures ? &file : nullptr, &slot, &pen_from) ||
                    (int)ids.size() + 1 > n_ctx)
                {
                    std::printf("ERR %s\n",
                                err.empty()
                                    ? "BGEN: the prompt does not fit the context"
                                    : err.c_str());
                }
                else if (slot < 0 || slot >= e.s.batch_slots)
                {
                    std::printf("ERR BGEN: slot %d is out of range\n", slot);
                }
                else if (e.slots[slot].active)
                {
                    std::printf("ERR BGEN: slot %d is busy\n", slot);
                }
                else if (std::any_of(ids.begin(), ids.end(), [&](i32 id)
                                     { return id < 0 || id >= e.m.hp.n_vocab; }))
                {
                    std::printf("ERR BGEN: a token id is outside the vocabulary\n");
                }
                else if (pictures && !(err = e.images(file, ids)).empty())
                {
                    std::printf("ERR BGEN: %s\n", err.c_str());
                }
                else
                {
                    stop = false;
                    slot_stop[slot] = false;
                    const auto adm = e.admit_slot(
                        slot, ids, max_new, sp, pen_from,
                        [](i32 t)
                        {
                            std::printf("T %d\n", t);
                            std::fflush(stdout);
                        },
                        [&]
                        { return stop.load() || slot_stop[slot].load(); },
                        [total = ids.size(), shown = 0](int pos, int read,
                                                        double ms) mutable
                        {
                            if (read - shown < 64 && (size_t)pos != total)
                                return;
                            shown = read;
                            std::printf("PP %d %zu %.0f %.1f\n", pos, total, ms,
                                        read / std::max(ms, 1.0) * 1e3);
                            std::fflush(stdout);
                        },
                        [](int reused)
                        {
                            std::printf("RESUME %d\n", reused);
                            std::fflush(stdout);
                        },
                        step_active);
                    const auto &r = adm.r;
                    std::printf("DONE %zu %zu %.0f %.0f %s 0 0 %d 0 0 0 0 0 %d\n",
                                r.tokens.size(), ids.size(), r.prompt_ms,
                                r.decode_ms, r.finish, r.reused, r.prompt_read);
                    std::printf("BADM %d %d\n", slot, adm.cont ? 1 : 0);
                }
            }
            else
            {
                std::printf("ERR litor-engine does not run '%s'\n",
                            line.substr(0, line.find(' ')).c_str());
            }
            std::fflush(stdout);
        }
    }
}
