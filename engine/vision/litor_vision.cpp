#include "gguf.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable : 4996)
#endif

namespace
{

    int projection_dim(const char *path)
    {
        gguf_init_params p{};
        p.no_alloc = true;
        gguf_context *g = gguf_init_from_file(path, p);
        if (!g)
            return 0;
        const int64_t key = gguf_find_key(g, "clip.vision.projection_dim");
        const int n = key < 0 ? 0 : (int)gguf_get_val_u32(g, key);
        gguf_free(g);
        return n;
    }

    struct Encoded
    {
        size_t n = 0, nx = 0, ny = 0;
        std::string error;
    };

    Encoded encode(mtmd_context *ctx, const std::string &image, const std::string &out, int n_embd)
    {
        Encoded r;
        mtmd_helper_bitmap_wrapper pic = mtmd_helper_bitmap_init_from_file(ctx, image.c_str(), false, mtmd_helper_init_opt_default());
        if (!pic.bitmap)
            return r.error = "the file is not a picture this reader decodes (JPEG, PNG, BMP, GIF)", r;
        mtmd_input_chunks *chunks = mtmd_input_chunks_init();
        const std::string marker = mtmd_default_marker();
        const mtmd_input_text text{marker.c_str(), marker.size(), false, true};
        const mtmd_bitmap *pics[1] = {pic.bitmap};
        const int32_t rc = mtmd_tokenize(ctx, chunks, &text, pics, 1);
        if (rc != 0)
            r.error = rc == 2 ? "the picture could not be prepared for the tower" : "the picture did not become one image";
        for (size_t i = 0; r.error.empty() && i < mtmd_input_chunks_size(chunks); ++i)
        {
            const mtmd_input_chunk *c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE)
                continue;
            const mtmd_image_tokens *t = mtmd_input_chunk_get_tokens_image(c);
            r.n = mtmd_input_chunk_get_n_tokens(c);
            r.nx = mtmd_image_tokens_get_nx(t);
            r.ny = mtmd_image_tokens_get_ny(t);
            if (r.n == 0 || r.nx * r.ny != r.n)
            {
                r.error = "the tower's rows are not a grid";
                break;
            }
            if (mtmd_encode_chunk(ctx, c) != 0)
            {
                r.error = "the tower failed on this picture (out of memory?)";
                break;
            }
            const float *rows = mtmd_get_output_embd(ctx);
            FILE *f = std::fopen(out.c_str(), "wb");
            const int32_t head[5] = {0x31455653, (int32_t)r.n, (int32_t)r.nx, (int32_t)r.ny, n_embd};
            if (!f || std::fwrite(head, sizeof(head), 1, f) != 1 ||
                std::fwrite(rows, sizeof(float), r.n * (size_t)n_embd, f) != r.n * (size_t)n_embd)
                r.error = "the output file could not be written";
            if (f)
                std::fclose(f);
            break;
        }
        if (r.error.empty() && r.n == 0)
            r.error = "the picture gave no image rows";
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(pic.bitmap);
        return r;
    }

}

int main(int argc, char **argv)
{
    std::string mmproj, model;
    bool gpu = false;
    int threads = 0, max_tokens = 0, min_tokens = 0;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto value = [&]() -> const char *
        { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--mmproj")
            mmproj = value();
        else if (a == "--model")
            model = value();
        else if (a == "--gpu")
            gpu = true;
        else if (a == "--threads")
            threads = std::atoi(value());
        else if (a == "--max-tokens")
            max_tokens = std::atoi(value());
        else if (a == "--min-tokens")
            min_tokens = std::atoi(value());
        else if (a == "--tower" || a == "--flash-attn")
            value();
    }
    if (mmproj.empty())
    {
        std::printf("ERR --mmproj <file> is needed\n");
        return 2;
    }
    const int n_embd = projection_dim(mmproj.c_str());
    if (n_embd <= 0)
    {
        std::printf("ERR %s is not a vision projector file\n", mmproj.c_str());
        return 2;
    }
    llama_backend_init();
    llama_model *text = nullptr;
    if (!model.empty())
    {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        text = llama_model_load_from_file(model.c_str(), mp);
        if (!text)
            std::fprintf(stderr, "litor-vision: %s was not read; going on without its vocabulary\n", model.c_str());
    }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.warmup = gpu;
    if (threads > 0)
        cp.n_threads = threads;
    if (max_tokens > 0)
        cp.image_max_tokens = max_tokens;
    if (min_tokens > 0)
        cp.image_min_tokens = min_tokens;
    mtmd_context *ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx))
    {
        std::printf("ERR the vision projector did not load%s\n", gpu ? " on the GPU (CUDA out of memory, or no card of this build)" : "");
        std::fflush(stdout);
        return 1;
    }
    std::fprintf(stderr, "litor-vision: tower loaded (%s), rows of %d, at most %d image tokens a picture\n",
                 gpu ? "GPU" : "CPU", n_embd, max_tokens > 0 ? max_tokens : 4096);
    std::printf("READY %d mtmd\n", n_embd);
    std::fflush(stdout);
    for (std::string line; std::getline(std::cin, line);)
    {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
            line.pop_back();
        if (line == "QUIT")
            break;
        if (line.rfind("ENC ", 0) != 0)
        {
            std::printf("ERR expected: ENC <image> <output>\n");
            std::fflush(stdout);
            continue;
        }
        const size_t cut = line.find(' ', 4);
        if (cut == std::string::npos || cut + 1 >= line.size())
        {
            std::printf("ERR expected: ENC <image> <output>\n");
            std::fflush(stdout);
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const Encoded r = encode(ctx, line.substr(4, cut - 4), line.substr(cut + 1), n_embd);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r.error.empty())
            std::printf("OK %zu %zu %zu %.0f\n", r.n, r.nx, r.ny, ms);
        else
            std::printf("ERR %s\n", r.error.c_str());
        std::fflush(stdout);
    }
    mtmd_free(ctx);
    if (text)
        llama_model_free(text);
    llama_backend_free();
    return 0;
}
