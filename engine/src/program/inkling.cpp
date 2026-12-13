#include "clipstral/clipstral.h"
#include "inkling/bench.h"
#include "lfm2/lfm2.h"
#include "qwen35/qwen35.h"
#include "qwen4/qwen4.h"

fn main(int argc, char **argv) -> int
try
{
    options o = parse(argc, argv);

    {
        const int cc = ink_device_cc();
        int sms = 0;
        {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
                cudaGetLastError();
        }
        const char *native = std::getenv("LITOR_INK_NATIVE");
        g_native_only = cc >= 61 && native && *native == '1';
        const char *mma = std::getenv("LITOR_INK_MMA");
        g_mma = cc >= 61 && !(mma && *mma == '0');
        if (const char *v = std::getenv("LITOR_INK_MMA_MIN"))
            g_mma_min = std::clamp(std::atoi(v), 2, 1024);

        const char *win = std::getenv("LITOR_INK_WINDOW");
        g_window = g_mma ? (win ? std::clamp(std::atoi(win), 16, max_window)
                                : (cc >= 80 && sms >= 48 ? 2048 : (cc >= 80 ? 1024 : 512)))
                         : 64;
        const char *fuse = std::getenv("LITOR_INK_FUSE");
        const char *in_place = std::getenv("LITOR_INK_INPLACE");
        g_in_place = !(in_place && *in_place == '0');
        if (const char *v = std::getenv("LITOR_INK_SPLIT"))
            g_split = std::clamp(std::atoi(v), 1, log_tokens);

        g_fuse = !(fuse && *fuse == '0');

#ifdef _WIN32
        if (!std::getenv("LITOR_Q8_SM60"))
            _putenv_s("LITOR_Q8_SM60", "1");
#else
        setenv("LITOR_Q8_SM60", "1", 0);
#endif
        g_native_only = g_native_only || g_mma;
    }
    if (const char *em = std::getenv("LITOR_INK_EXPERT_MIN"))
        g_expert_min = (float)std::atof(em);
    if (const char *cm = std::getenv("LITOR_INK_CORE_MIN"))
        g_core_min = (float)std::atof(cm);
    if (g_expert_min > 0.0f || g_core_min > 0.0f)
    {
        const char *r = std::getenv("LITOR_INK_EXPERT_RENORM");
        const char *md = std::getenv("LITOR_INK_ROUTE_MASS");
        const float max_drop = md ? (float)std::atof(md) : 1.0f;
        ink_set_route_min(g_expert_min, r ? std::atoi(r) : 0, g_core_min, max_drop);
    }
    const auto t_load = steady::now();
    GgufFile file(o.model);
    if (const MetaValue *av = file.get("general.architecture"); av)
    {
        if (av->s == "lfm2moe" || av->s == "lfm2")
            return lfm2::run(file, o);
        if (av->s == "mistral_contrastive")
            return clipstral::run(file, o);
        if (av->s == "qwen35")
            return qwen35::run(file, o);
        if (av->s == "qwen4exp")
            return qwen4::run(file, o);
    }
    model_t m = load_model(file);
    {
        int req_u = o.n_used;
        if (req_u <= 0)
            if (const char *nu = std::getenv("LITOR_INK_N_USED"))
                req_u = std::atoi(nu);
        if (req_u > 0)
            m.hp.n_used = std::clamp(req_u, 1, std::min(16, m.hp.n_expert));
        int am = o.expert_norm;
        if (am < 0)
            if (const char *am_e = std::getenv("LITOR_INK_ALPHA_MODE"))
                am = std::atoi(am_e);
        if (am < 0)
            am = (m.hp.n_used != m.hp.n_used_train) ? 2 : 0;
        float ga = o.expert_alpha;
        if (const char *ga_e = std::getenv("LITOR_INK_GLOBAL_ALPHA"))
            ga = (float)std::atof(ga_e);
        ink_set_route_alpha(m.hp.n_used_train, am, ga);
    }
    const hparams &hp = m.hp;

    if (!o.embed_swap.empty())
    {
        const int rows = embed_swap(m, o.embed_swap);
        if (rows > 0)
            std::fprintf(stderr,
                         "embed swap: %d rows read as other tokens (%s)\n",
                         rows, o.embed_swap.c_str());
    }
    if (const int most = ink_attention_max_keys(hp.n_head, hp.n_head_kv);
        o.n_ctx > most)
    {
        std::fprintf(stderr,
                     "--ctx %d: this card's attention kernels take %d "
                     "positions, the context is that\n",
                     o.n_ctx, most);
        o.n_ctx = most;
    }
    if (!o.serve && (int)o.tokens.size() + o.n_predict > o.n_ctx)
        throw std::runtime_error("the prompt and -n exceed --ctx");
    for (i32 id : o.tokens)
        if (id < 0 || id >= hp.n_vocab)
            throw std::runtime_error("token id out of range");
    state_t s = make_state(m, o.n_ctx, o.batch_slots);

    cudaStream_t stream = nullptr;
    int least = 0, greatest = 0;
    cuda_ok(cudaDeviceGetStreamPriorityRange(&least, &greatest),
            "cudaDeviceGetStreamPriorityRange");
    cuda_ok(cudaStreamCreateWithPriority(&stream, cudaStreamDefault, greatest),
            "cudaStreamCreate");
    drafter draft;
    const char *draft_env = std::getenv("LITOR_INK_DRAFT");
    const std::string draft_path = !o.draft.empty() ? o.draft
                                   : draft_env      ? draft_env
                                                    : "";
    if (!draft_path.empty())
    {
        if (o.experts != expert_path::fast)
            throw std::runtime_error("--draft: with --experts fast");
        load_drafter(draft_path, m, o.n_ctx, draft);
        std::fprintf(o.serve ? stderr : stdout,
                     "drafter %s: %.2f GB in VRAM, a block of %d\n",
                     draft_path.c_str(), draft.vram_bytes / 1e9, draft.block);
    }
    size_t free_b = 0, total_b = 0;
    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    graphs_t graphs;
    if (o.experts == expert_path::fast)
    {
        const size_t init_reserve =
            g_vram_reserve_mib >= 0
                ? ((size_t)g_vram_reserve_mib << 20)
                : (s.elastic ? std::min(cache_reserve, (size_t)256 << 20)
                             : cache_reserve);
        const size_t safe_reserve = std::max(init_reserve, elastic_wddm_pad());
        const size_t exp_budget =
            o.cache_mib >= 0
                ? (size_t)o.cache_mib << 20
                : free_b - std::min(free_b, safe_reserve);
        if (s.elastic)
            s.vram_base_limit = s.vram_limit = s.vram_bytes + exp_budget;
        make_residents(m, s, exp_budget);
        preload(m, s, stream);
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    }
    if (o.kbench)
    {
        kernel_bench(m, s, stream);
        return 0;
    }
    g_check = o.check || o.experts == expert_path::ref;
    const bool eager =
        o.experts == expert_path::ref || o.check || g_trace || g_profile.on;
    std::fprintf(
        o.serve ? stderr : stdout,
        "loaded %s: %d layers, %d visits a token (core %d..%d x %d), %d of %d "
        "experts, vocab %d, weights "
        "%.2f GB in VRAM, state %.2f GB (ctx %d), %.1f s; %.0f MiB free\n",
        o.model.c_str(), hp.n_layer, hp.n_visit, hp.core_start, hp.core_end,
        hp.n_pass, hp.n_used, hp.n_expert, hp.n_vocab, m.vram_bytes / 1e9,
        s.vram_bytes / 1e9, o.n_ctx, seconds(t_load, steady::now()),
        free_b / 1048576.0);
    std::fflush(o.serve ? stderr : stdout);
    if (o.serve)
    {
        engine e(m, s, stream, o.experts);
        if (draft.on)
            e.draft = &draft;
        e.image_pad = o.image_pad;
        e.park_budget = (size_t)o.conv_mib << 20;
        e.park_slots = o.conv_slots;
        return serve(e, o.n_ctx);
    }

    FILE *feat_file = nullptr;

    int top = o.top;
    if (!o.dump_features.empty())
    {
        if (!eager && !graphs.sets.empty())
            throw std::runtime_error("--dump-features: before any graph");
        g_feat = device_zeros<float>((size_t)4 * max_window * hp.n_embd);
        feat_file = std::fopen(o.dump_features.c_str(), "wb");
        if (!feat_file)
            throw std::runtime_error("--dump-features: cannot write " + o.dump_features);
        top = std::max(top, 1);
    }

    std::vector<float> row;
    auto pass = [&](const i32 *ids, int first, int n_tok, bool logits)
    {
        fit_context(m, s, graphs, first + n_tok, stream);
        for (int t = 0; t < n_tok; ++t)
        {
            s.tokens[t] = ids[t];
            s.pos[t] = first + t;
        }
        if (eager)
            forward(m, s, n_tok, o.experts, o.check, stream);
        else
            forward_graphs(m, s, graphs, n_tok, logits, stream);
        if (draft.on)
            draft_note(m, s, draft, first, n_tok, stream);
        cuda_ok(cudaStreamSynchronize(stream), "a pass");
        if (feat_file)
        {
            const size_t n = hp.n_embd;
            std::vector<float> rows(4 * max_window * n);
            cuda_ok(cudaMemcpy(rows.data(), g_feat, rows.size() * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    "features");
            for (int t = 0; t < n_tok; ++t)
            {
                std::fwrite(&ids[t], sizeof(i32), 1, feat_file);
                for (int k = 0; k < 4; ++k)
                    std::fwrite(rows.data() + ((size_t)k * max_window + t) * n,
                                sizeof(float), n, feat_file);
            }
        }
        int next = -1;
        for (int t = (top > 0 ? 0 : n_tok - 1); logits && t < n_tok; ++t)
            next = read_row(s.logits + (size_t)t * hp.n_vocab_padded,
                            hp.n_vocab, o.top, first + t, ids[t], row);
        return next;
    };

    const int top_tail = []
    {
        const char *v = std::getenv("LITOR_INK_TOP_DECODE");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    const int n_prompt = (int)o.tokens.size();
    const auto t0 = steady::now();
    int next = -1;
    int prompt_passes = 0;
    if (feat_file || (top > 0 && top_tail <= 0))
    {
        for (int p = 0, n_tok; p < n_prompt; p += n_tok, ++prompt_passes)
        {
            n_tok = std::min(logit_rows, n_prompt - p);
            next = pass(o.tokens.data() + p, p, n_tok, true);
        }
    }
    else if (top > 0 && top_tail > 0)
    {
        const int fast_end = std::max(0, n_prompt - top_tail);
        for (int p = 0; p < fast_end; ++prompt_passes)
        {
            const int n_tok = window(fast_end - p);
            pass(o.tokens.data() + p, p, n_tok, false);
            p += n_tok;
        }
        for (int p = fast_end, n_tok; p < n_prompt; p += n_tok, ++prompt_passes)
        {
            n_tok = std::min(logit_rows, n_prompt - p);
            next = pass(o.tokens.data() + p, p, n_tok, true);
        }
    }
    else if (n_prompt > 0 && n_prompt <= logit_rows && n_prompt < ink_conv_ring - 2)
    {
        next = pass(o.tokens.data(), 0, n_prompt, true);
        ++prompt_passes;
    }
    else if (n_prompt > 0)
    {
        for (int p = 0; p < n_prompt - 1; ++prompt_passes)
        {
            const int n_tok = window(n_prompt - 1 - p);
            pass(o.tokens.data() + p, p, n_tok, false);
            p += n_tok;
        }
        next = pass(o.tokens.data() + n_prompt - 1, n_prompt - 1, 1, true);
        ++prompt_passes;
    }
    const auto t1 = steady::now();
    if (g_profile.on)
        std::puts("the prompt's passes:");

    g_profile.print(prompt_passes);
    g_profile.stages.clear();
    g_profile.marks = 0;

    if (o.pass_bench)
    {
        std::vector<i32> ids(max_window);
        for (int i = 0; i < max_window; ++i)
            ids[i] = o.tokens[i % o.tokens.size()];
        for (int n_tok :
             {1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1024})
        {
            if (n_tok > g_window)
                break;
            const bool logits = n_tok <= logit_rows;
            for (int w = 0; w < 3; ++w)
                pass(ids.data(), n_prompt, n_tok, logits);
            const int reps = 10;

            g_profile.stages.clear();
            g_profile.marks = 0;
            const auto a = steady::now();
            for (int r = 0; r < reps; ++r)
                pass(ids.data(), n_prompt, n_tok, logits);
            const double ms = seconds(a, steady::now()) * 1e3 / reps;
            std::printf("pass-bench T %3d: %7.2f ms a pass, %6.2f ms a token, "
                        "%7.1f tok/s\n",
                        n_tok, ms, ms / n_tok, 1e3 * n_tok / ms);
            g_profile.print(reps);
        }
        return 0;
    }
    if (g_timing.on)
        std::puts("the prompt's passes:");
    g_timing.print(prompt_passes);
    g_timing.stages.clear();
    g_timing.marks = 0;

    for (residents_t &r : s.residents)
        r.uploads = r.picks = r.cold = 0;
    std::vector<i32> out;

    if (!eager && top <= 0 && o.n_predict > 0)
    {
        out.push_back(next);
        const int n_new = std::min(o.n_predict - 1, s.n_ctx - n_prompt);
        auto take = [&](i32 t)
        {
            out.push_back(t);
            return t != hp.eos;
        };
        if (next == hp.eos)
        {
        }
        else if (draft.on)
        {
            speculate(m, s, graphs, draft, next, n_prompt, n_new, stream, take);
            std::printf(
                "draft: %ld windows, %.2f tokens a window (%ld of %ld guesses "
                "kept), %ld plain tokens; kept by "
                "place:",
                draft.windows,
                draft.windows ? 1.0 + (double)draft.kept / draft.windows : 0.0,
                draft.kept, draft.guessed, draft.plain);
            for (int j = 0; j < draft_max && draft.tried_at[j]; ++j)
                std::printf(" %.2f",
                            (double)draft.kept_at[j] / draft.tried_at[j]);
            std::printf("; ms: plain %.2f, windows", draft.plain_ms);
            for (int width = 1; width <= draft_max && draft.uses[width];
                 ++width)
                std::printf(" %.2f", draft.win_ms[width]);
            std::printf(", of them the draft step");
            for (int width = 1; width <= draft_max && draft.uses[width];
                 ++width)
                std::printf(" %.2f", draft.step_ms[width]);
            std::printf("\n");
        }
        else
        {
            sampling sp;

            if (const char *v = std::getenv("LITOR_INK_BENCH_SAMPLE"))
                std::sscanf(v, "%f,%f,%d", &sp.temperature, &sp.top_p,
                            &sp.top_k);
            chained(m, s, graphs, next, n_prompt, n_new, sp, stream, take);
        }
    }
    else
    {
        for (int i = 0; i < o.n_predict; ++i)
        {
            out.push_back(next);
            if (next == hp.eos || i + 1 == o.n_predict)
                break;
            const i32 fed = next;
            next = pass(&fed, n_prompt + i, 1, true);
        }
    }
    const auto t2 = steady::now();
    g_profile.print((int)out.size() - 1);
    g_timing.print((int)out.size() - 1);
    g_stamps.print();
    if (o.experts == expert_path::fast)
    {
        size_t slots = 0, bytes = 0;
        u64 uploads = 0, picks = 0, cold = 0;
        for (const residents_t &r : s.residents)
        {
            slots += r.cap;
            bytes += r.stride * (size_t)r.cap;
            uploads += r.uploads;
            picks += r.picks;
            cold += r.cold;
        }
        std::printf("expert cache: %zu of %d experts (%.0f MiB), %llu uploads "
                    "for %llu picks",
                    slots, hp.n_layer * hp.n_expert, bytes / 1048576.0,
                    (unsigned long long)uploads, (unsigned long long)picks);
        if (s.in_place)
            std::printf(", %llu read from host memory in place",
                        (unsigned long long)cold);
        std::printf("\n");
    }
    if (o.check && o.experts == expert_path::fast)
    {
        std::printf("check (largest |fast - ref| / |ref| of a visit's expert "
                    "sum, per layer):");
        for (double w : s.check_worst)
            std::printf(" %.4f", w);
        std::printf("\n");
    }
    std::printf("generated:");
    for (i32 t : out)
        std::printf(" %d", t);
    std::printf("\nprompt %d tokens %.2f tok/s, decode %zu tokens %.2f tok/s "
                "(%s experts)\n",
                n_prompt, n_prompt / seconds(t0, t1), out.size(),
                (out.size() - 1) / std::max(seconds(t1, t2), 1e-9),
                o.experts == expert_path::fast ? "in-place" : "reference");
    return 0;
}
catch (const std::exception &e)
{
    std::fprintf(stderr, "litor-engine: %s\n", e.what());
    return 1;
}
