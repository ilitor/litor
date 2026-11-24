#pragma once

#include "graphs.h"

namespace
{
    using steady = std::chrono::steady_clock;
    fn seconds(steady::time_point a, steady::time_point b) -> double
    {
        return std::chrono::duration<double>(b - a).count();
    }

    struct options
    {
        std::string model;
        std::vector<i32> tokens;
        int n_predict = 32, n_ctx = 4096, top = 0;
        expert_path experts = expert_path::fast;
        bool check = false, serve = false;

        int image_pad = 200054;
        bool kbench = false, pass_bench = false;
        std::string dump_features, draft;

        long long cache_mib = -1;

        long long conv_mib = 0;
        int conv_slots = 8;
        int batch_slots = 1;

        std::string embed_swap;
        int spec = -1;
        bool kv_q8 = true;
        int prefill = 512;
    };

    fn parse(int argc, char **argv) -> options
    {
        options o;
        if (o.model.empty() || (o.tokens.empty() && !o.serve))
            throw std::runtime_error(
                "usage: litor-engine -m model.gguf (--tokens id,id,... [-n N] "
                "[--top K] [--check] "
                "[--trace] | --serve) [--ctx N] [--experts fast|ref] "
                "[--expert-cache-mib N]");
        return o;
    }
}
