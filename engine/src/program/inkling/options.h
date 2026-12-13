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
        int kv_mode = 1;
        int prefill = 512;
        bool prefill_set = false;
        bool no_graph = false;
        int n_used = 0;
        int expert_norm = -1;
        float expert_alpha = 1.0f;
    };

    fn parse(int argc, char **argv) -> options
    {
        options o;
        for (int i = 1; i < argc; ++i)
        {
            const std::string a = argv[i];
            auto value = [&]() -> std::string
            {
                if (i + 1 >= argc)
                    throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "-m" || a == "--model")
                o.model = value();
            else if (a == "-n" || a == "--n-predict")
                o.n_predict = std::stoi(value());
            else if (a == "--ctx")
                o.n_ctx = std::stoi(value());
            else if (a == "--top")
                o.top = std::stoi(value());
            else if (a == "--check")
                o.check = true;
            else if (a == "--trace")
                g_trace = true;
            else if (a == "--profile")
                g_profile.on = true;
            else if (a == "--timing")
                g_timing.on = true;
            else if (a == "--stamps")
                g_stamps.on = true;
            else if (a == "--kbench")
                o.kbench = true;
            else if (a == "--pass-bench")
                o.pass_bench = true;
            else if (a == "--dump-features")
                o.dump_features = value();
            else if (a == "--draft")
                o.draft = value();
            else if (a == "--attn-quant")
            {
                const std::string v = value();
                g_attn_quant = v == "smart"  ? 100
                               : v == "smart5" ? 101
                               : v == "iq4nl"  ? 20
                               : v == "q5_0" ? 6
                               : v == "q6_k" ? 14
                               : v == "q5_k" ? 13
                               : v == "q4_k" ? 12
                               : v == "off"  ? 0
                                             : -1;
                if (g_attn_quant < 0)
                    throw std::runtime_error(
                        "--attn-quant smart, smart5, q6_k, q5_k, q4_k, iq4nl, q5_0 or off");
            }
            else if (a == "--expert-min")
                g_expert_min = std::stof(value());
            else if (a == "--conversation-cache-mib")
                o.conv_mib = std::max(0LL, std::stoll(value()));
            else if (a == "--conversation-cache-slots")
                o.conv_slots = std::clamp(std::stoi(value()), 1, 256);
            else if (a == "--batch" || a == "--slots" || a == "--parallel")
                o.batch_slots = std::clamp(std::stoi(value()), 1, logit_rows);
            else if (a == "--embed-swap")
                o.embed_swap = value();
            else if (a == "--spec")
                o.spec = std::clamp(std::stoi(value()), 0, 7);
            else if (a == "--kv")
            {
                const std::string v = value();
                if (v != "q8" && v != "q4" && v != "f16")
                    throw std::runtime_error("--kv q8, q4 or f16");
                o.kv_mode = v == "q4" ? 2 : (v == "q8" ? 1 : 0);
                o.kv_q8 = o.kv_mode != 0;
            }
            else if (a == "--prefill")
            {
                o.prefill = std::clamp(std::stoi(value()), 1, 16384);
                o.prefill_set = true;
            }
            else if (a == "--n-used" || a == "--top-k-experts")
                o.n_used = std::clamp(std::stoi(value()), 1, 16);
            else if (a == "--expert-norm")
            {
                const std::string v = value();
                o.expert_norm = v == "renorm"       ? 0
                                : v == "global_alpha" ? 1
                                : v == "token_alpha"  ? 2
                                : v == "auto"         ? -1
                                                      : -2;
                if (o.expert_norm < -1)
                    throw std::runtime_error(
                        "--expert-norm auto, renorm, token_alpha or global_alpha");
            }
            else if (a == "--expert-alpha")
                o.expert_alpha = std::stof(value());
            else if (a == "--nograph")
                o.no_graph = true;
            else if (a == "--serve")
                o.serve = true;

            else if (a == "--vision")
            {
            }
            else if (a == "--vram-elastic")
                g_force_elastic = true;

            else if (a == "--vram-reserve-mib")
            {
                g_vram_reserve_mib = std::max(64LL, std::stoll(value()));
                g_elastic_reserve = (size_t)g_vram_reserve_mib << 20;
            }
            else if (a == "--vram-segment-mib")
                value();
            else if (a == "--image-pad")
                o.image_pad = std::stoi(value());
            else if (a == "--expert-cache-mib")
                o.cache_mib = std::stoll(value());
            else if (a == "--experts")
            {
                const std::string v = value();
                if (v != "fast" && v != "ref")
                    throw std::runtime_error("--experts fast or ref");
                o.experts = v == "fast" ? expert_path::fast : expert_path::ref;
            }
            else if (a == "--tokens" || a == "--tokens-file")
            {
                std::string list = value();

                if (a == "--tokens-file")
                {
                    FILE *f = std::fopen(list.c_str(), "rb");
                    if (!f)
                        throw std::runtime_error("cannot open " + list);
                    std::string text;
                    char buf[65536];
                    for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;)
                        text.append(buf, got);
                    std::fclose(f);
                    list = text;
                }
                for (char &c : list)
                    if (c == ',')
                        c = ' ';
                const char *p = list.c_str();
                for (char *end;; p = end)
                {
                    const long id = std::strtol(p, &end, 10);
                    if (end == p)
                        break;
                    o.tokens.push_back((i32)id);
                }
            }
            else
                throw std::runtime_error("unknown argument " + a);
        }
        if (o.model.empty() || (o.tokens.empty() && !o.serve))
            throw std::runtime_error(
                "usage: litor-engine -m model.gguf (--tokens id,id,... [-n N] "
                "[--top K] [--check] "
                "[--trace] | --serve) [--ctx N] [--experts fast|ref] "
                "[--expert-cache-mib N]");
        return o;
    }
}
