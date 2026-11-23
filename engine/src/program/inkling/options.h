#pragma once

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
    };

    fn parse(int argc, char **argv) -> options
    {
        options o;
        return o;
    }
}
