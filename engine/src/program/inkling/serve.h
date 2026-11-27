#pragma once

#include "engine.h"

namespace
{

    fn serve(engine &e, int n_ctx) -> int
    {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        std::atomic<bool> stop{false}, eof{false};
        std::atomic<bool> slot_stop[logit_rows];
        for (int k = 0; k < logit_rows; ++k)
            slot_stop[k] = false;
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
