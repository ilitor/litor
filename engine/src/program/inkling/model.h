#pragma once

#include "elastic.h"

namespace
{
    struct hparams
    {
        int n_visit = 0, n_layer = 0;
        int n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0,
            n_rel = 0, n_swa = 0, n_conv = 0;
        int n_expert = 0, n_used = 0, n_used_train = 0, block = 0,
            n_vocab_padded = 0, n_vocab = 0, eos = -1;
        int core_start = 0, core_end = 0, n_pass = 1, rank = 0;
        float eps = 0, qk_clip = 0, rel_clip = 0, log_floor = 0, log_alpha = 0,
              situ_beta = 0, situ_lb = 0;
        float w_scale = 1, softcap = 0;
        fn q_dim() const -> int
        {
            return n_head * head_dim;
        }
        fn kv_dim() const -> int
        {
            return n_head_kv * head_dim;
        }
        fn n_core() const -> int
        {
            return n_pass > 1 ? core_end - core_start : 0;
        }
        fn in_core(int layer_i) const -> bool
        {
            return n_core() && layer_i >= core_start && layer_i < core_start + n_pass * n_core();
        }
        fn pass_of(int layer_i) const -> int
        {
            return (layer_i - core_start) / n_core();
        }

        fn layer_of(int layer_i) const -> int
        {
            if (!n_core() || layer_i < core_start)
                return layer_i;
            return in_core(layer_i) ? core_start + (layer_i - core_start) % n_core()
                                    : layer_i - (n_pass - 1) * n_core();
        }
    };

    using mat_t = DenseMat;

    struct experts_t
    {
        int type = 0, n_in = 0, n_out = 0;
        const u8 *data = nullptr;
        size_t bytes = 0;

        std::vector<float> scale;
    };

    struct layer_t
    {
        bool swa = true;
        int extent = 0;
        mat_t wq, wk, wv, wo, gate, rel;
        const float *q_clip = nullptr, *sink = nullptr, *rel_bias = nullptr,
                    *rel_clip = nullptr;
        const float *k_conv = nullptr, *v_conv = nullptr, *attn_conv = nullptr,
                    *ffn_conv = nullptr;

        const float *norm[3] = {};

        const float *k_taps = nullptr, *v_taps = nullptr;

        const float *attn_query = nullptr;
        int n_attn_query = 0;
        const float *ffn_query = nullptr, *ffn_norm = nullptr, *router = nullptr,
                    *router_bias = nullptr;
        const void *router16 = nullptr;
        const void *router8 = nullptr;
        experts_t gate_up, down;

        const void *loop_down[modules] = {}, *loop_gain[modules] = {},
                   *loop_forget[modules] = {};

        const void *loop_down8[modules] = {}, *loop_gain8[modules] = {},
                   *loop_forget8[modules] = {};
    };

    struct model_t
    {
        hparams hp;
        std::vector<layer_t> layers;
        mat_t output;

        void *head_proxy = nullptr;

        int head_bits = 1, head_select = 16384;
        const float *output_norm = nullptr, *output_query = nullptr,
                    *tok_norm = nullptr;

        const float *loop_query = nullptr, *loop_kv_query = nullptr;

        const float *loop_q4 = nullptr;
        int embd_type = 0;
        size_t embd_row_bytes = 0;

        const void *embd = nullptr;

        u8 *embd_host = nullptr;

        mutable std::vector<std::pair<i32, std::vector<u8>>> embd_orig;
        size_t vram_bytes = 0;

        bool has_native = false;

        bool has_dense = false;
    };

    bool g_native_only = false;

    bool g_mma = false;

    int g_window = 64;

    bool g_fuse = false;

    bool g_in_place = true;

    bool g_force_elastic = false;

    int g_split = 8;

    int g_mma_min = 16;

    cublasHandle_t g_blas = nullptr;

    float *g_feat = nullptr;

    cx int feat_visits[3] = {5, 23, 41};
    fn native_path(int type) -> bool
    {
        return !dense_gemv_runs(type) || (g_native_only && native_mmvq_supported(type));
    }

    float g_expert_min = 0.0f;
    float g_core_min = -1.0f;

    int g_attn_quant = 0;

    fn quant_bits(int type) -> double
    {
        switch (type)
        {
        case 8:
            return 8.5;
        case 14:
            return 6.5625;
        case 7:
            return 6.0;
        case 13:
        case 6:
            return 5.5;
        case 12:
        case 20:
            return 4.5;
        default:
            return 0.0;
        }
    }

    double g_requant_err = 0.0;
    int g_requant_n = 0;

    class loader
    {
    public:
        loader(const GgufFile &file, model_t &model) : file_(file), model_(model)
        {
        }

        fn info(const std::string &name) const -> const TensorInfo &
        {
            const TensorInfo *t = file_.find(name);
            if (!t)
                throw std::runtime_error("missing tensor " + name);
            return *t;
        }
        fn has(const std::string &name) const -> bool
        {
            return file_.find(name) != nullptr;
        }

        fn mat(const std::string &name) const -> mat_t
        {
            const TensorInfo &t = info(name);
            if (t.shape.size() != 2 || !(native_mmvq_supported((int)t.type) || dense_gemv_runs((int)t.type)))
                throw std::runtime_error(
                    name + ": " + t.type_name() + " is not a matrix type litor-engine runs");
            mat_t m{(int)t.type, nullptr, (int)t.shape[0], (int)t.shape[1]};
            const size_t bytes =
                native_mmvq_supported(m.type)
                    ? native_mmvq_weight_bytes(m.type, m.n_in, m.n_out)
                    : iq_row_bytes(m.type, m.n_in) * (size_t)m.n_out;
            int target_q = g_attn_quant;
            if (g_attn_quant == 100 || g_attn_quant == 101)
            {
                const bool keep_hi = name.find("attn_k.weight") != std::string::npos ||
                                     name.find("attn_v.weight") != std::string::npos ||
                                     name.find("attn_rel.weight") != std::string::npos;
                target_q = keep_hi ? 14 : (g_attn_quant == 100 ? 12 : 13);
            }
            if (target_q && name != "output.weight" && quant_bits(m.type) > quant_bits(target_q) && m.n_in % (target_q >= 12 && target_q <= 14 ? 256 : 32) == 0)
            {
                void *raw = nullptr, *f32 = nullptr, *out = nullptr;
                const size_t want =
                    native_mmvq_weight_bytes(target_q, m.n_in, m.n_out);
                cuda_ok(cudaMalloc(&raw, bytes), "cudaMalloc " + name);
                cuda_ok(cudaMalloc(&f32, (size_t)m.n_in * m.n_out * sizeof(float)),
                        "cudaMalloc " + name);
                cuda_ok(cudaMalloc(&out, want), "cudaMalloc " + name);
                cuda_ok(cudaMemcpy(raw, bytes_of(t, bytes), bytes,
                                   cudaMemcpyHostToDevice),
                        "upload " + name);
                dequant_f32(m.type, raw, 0, m.n_out, m.n_in,
                            static_cast<float *>(f32), nullptr);
                ink_requant(target_q, static_cast<const float *>(f32), out,
                            m.n_in, m.n_out, nullptr);
                cuda_ok(cudaDeviceSynchronize(), "re-quantize " + name);
                static const bool check = []
                {
                    const char *v = std::getenv("LITOR_INK_REQUANT_CHECK");
                    return v && *v == '1';
                }();

                if (check)
                {
                    const size_t count = (size_t)m.n_in * m.n_out;
                    std::vector<float> a(count), r(count);
                    cuda_ok(cudaMemcpy(r.data(), f32, count * sizeof(float),
                                       cudaMemcpyDeviceToHost),
                            name);
                    dequant_f32(target_q, out, 0, m.n_out, m.n_in,
                                static_cast<float *>(f32), nullptr);
                    cuda_ok(cudaDeviceSynchronize(), name);
                    cuda_ok(cudaMemcpy(a.data(), f32, count * sizeof(float),
                                       cudaMemcpyDeviceToHost),
                            name);
                    double d2 = 0, r2 = 0;
                    for (size_t i = 0; i < count; ++i)
                        d2 += ((double)a[i] - r[i]) * ((double)a[i] - r[i]),
                        r2 += (double)r[i] * r[i];
                    const double e = std::sqrt(d2 / std::max(r2, 1e-30));
                    g_requant_err += e, ++g_requant_n;
                    std::fprintf(stderr,
                                 "requant %s type %d -> %d: rel rms %.4f (mean of "
                                 "%d: %.4f)\n",
                                 name.c_str(), (int)t.type, target_q, e,
                                 g_requant_n, g_requant_err / g_requant_n);
                }
                cudaFree(raw);
                cudaFree(f32);
                m.type = target_q;

                if (dense_repackable(m.type) && !native_path(m.type))
                {
                    std::vector<u8> blocks(want),
                    packed(dense_repacked_bytes(m.type, m.n_in, m.n_out));
                    cuda_ok(cudaMemcpy(blocks.data(), out, want,
                                       cudaMemcpyDeviceToHost),
                            "re-quantize " + name);
                    cudaFree(out);
                    dense_repack(m.type, blocks.data(), m.n_in, m.n_out,
                                 packed.data());
                    model_.has_dense = true;
                    m.data = upload(packed.data(), packed.size(), name);
                    return m;
                }
                model_.vram_bytes += want;
                model_.has_native = true;
                m.data = out;
                return m;
            }

            if (!dense_repackable(m.type) || native_path(m.type))
            {
                model_.has_native = model_.has_native || native_path(m.type);
                model_.has_dense = model_.has_dense || !native_path(m.type);
                m.data = upload(bytes_of(t, bytes), bytes, name);

                if (m.type == 8 && name != "output.weight" && name != "token_embd.weight")
                    native_q8_0_sm60_pack_in_place(const_cast<void *>(m.data),
                                                   m.n_in, m.n_out, name.c_str());
                return m;
            }
            model_.has_dense = true;
            std::vector<u8> packed(dense_repacked_bytes(m.type, m.n_in, m.n_out));
            dense_repack(m.type, bytes_of(t, bytes), m.n_in, m.n_out,
                         packed.data());
            m.data = upload(packed.data(), packed.size(), name);
            return m;
        }

        fn host_f32(const std::string &name, u64 elements) const
        -> std::vector<float>
        {
            const TensorInfo &t = info(name);
            const int type = (int)t.type;
            if (t.elements() != elements)
                throw std::runtime_error(
                    name + ": expected " + std::to_string(elements) + " values, got " + std::to_string(t.elements()) + " of " + t.type_name());
            std::vector<float> out(elements);
            if (type == 0)
            {
                std::memcpy(out.data(), bytes_of(t, elements * 4), elements * 4);
                return out;
            }
            if (type == 1 || type == 30)
            {
                const u16 *h = static_cast<const u16 *>(bytes_of(t, elements * 2));
                for (u64 i = 0; i < elements; ++i)
                {
                    if (type == 30)
                    {
                        const u32 bits = (u32)h[i] << 16;
                        std::memcpy(&out[i], &bits, 4);
                    }
                    else
                    {
                        out[i] = half_to_float(h[i]);
                    }
                }
                return out;
            }
            if (type == 8 && elements % 32 == 0)
            {
                const u64 nb = elements / 32;
                const u8 *src = static_cast<const u8 *>(bytes_of(t, nb * 34));
                for (u64 b = 0; b < nb; ++b)
                {
                    u16 dh = 0;
                    std::memcpy(&dh, src + b * 34, 2);
                    const float d = half_to_float(dh);
                    const signed char *qs =
                        reinterpret_cast<const signed char *>(src + b * 34 + 2);
                    for (int k = 0; k < 32; ++k)
                        out[b * 32 + k] = d * (float)qs[k];
                }
                return out;
            }
            const bool dq_ok = type == 2 || type == 6 || type == 7 || type == 11 || type == 12 || type == 13 || type == 14 || type == 20 || type == 23 || type == 42;
            if (dq_ok && !t.shape.empty())
            {
                const int cols = (int)t.shape[0];
                const int rows = (int)(elements / (u64)cols);
                const size_t rb = iq_row_bytes(type, cols);
                if (rb > 0)
                {
                    const size_t raw_b = (size_t)rows * rb;
                    void *d_raw = nullptr, *d_f32 = nullptr;
                    cuda_ok(cudaMalloc(&d_raw, raw_b), "cudaMalloc " + name);
                    cuda_ok(cudaMalloc(&d_f32, elements * sizeof(float)),
                            "cudaMalloc " + name);
                    cuda_ok(cudaMemcpy(d_raw, bytes_of(t, raw_b), raw_b,
                                       cudaMemcpyHostToDevice),
                            "upload " + name);
                    dequant_f32(type, d_raw, 0, rows, cols,
                                static_cast<float *>(d_f32), nullptr);
                    cuda_ok(cudaMemcpy(out.data(), d_f32, elements * sizeof(float),
                                       cudaMemcpyDeviceToHost),
                            "download " + name);
                    cuda_ok(cudaFree(d_raw), "cudaFree " + name);
                    cuda_ok(cudaFree(d_f32), "cudaFree " + name);
                    return out;
                }
            }
            throw std::runtime_error(
                name + ": expected " + std::to_string(elements) + " F32 / F16 / BF16 / Q8_0 values, got " + std::to_string(t.elements()) + " of " + t.type_name());
        }

        fn f32(const std::string &name, u64 elements) const -> const float *
        {
            const std::vector<float> v = host_f32(name, elements);
            return static_cast<const float *>(
                upload(v.data(), v.size() * sizeof(float), name));
        }

        fn f16(const std::string &name, u64 elements) const -> const void *
        {
            const std::vector<float> v = host_f32(name, elements);
            void *tmp = nullptr, *d = nullptr;
            cuda_ok(cudaMalloc(&tmp, v.size() * sizeof(float)),
                    "cudaMalloc " + name);
            cuda_ok(cudaMalloc(&d, v.size() * 2), "cudaMalloc " + name);
            cuda_ok(cudaMemcpy(tmp, v.data(), v.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    "upload " + name);
            ink_to_f16(static_cast<const float *>(tmp), d, v.size(), nullptr);
            cuda_ok(cudaDeviceSynchronize(), "f16 " + name);
            cuda_ok(cudaFree(tmp), "cudaFree " + name);
            model_.vram_bytes += v.size() * 2;
            return d;
        }

        fn experts(const std::string &name, const std::string &scale,
                   int n_expert) const -> experts_t
        {
            const TensorInfo &t = info(name);
            if (t.shape.size() != 3 || (int)t.shape[2] != n_expert || !embed_type_supported((int)t.type))
                throw std::runtime_error(
                    name + ": " + t.type_name() + " experts are not a type litor-engine runs");
            experts_t e;
            e.type = (int)t.type;
            e.n_in = (int)t.shape[0];
            e.n_out = (int)t.shape[1];
            e.bytes = iq_row_bytes(e.type, e.n_in) * (size_t)e.n_out;
            if (e.bytes == 0 || ((u64)e.n_in * e.n_out) % 256 != 0)
                throw std::runtime_error(name + ": " + t.type_name() + " rows of " + std::to_string(e.n_in) + " values");
            e.data = static_cast<const u8 *>(bytes_of(t, e.bytes * n_expert));
            e.scale = has(scale) ? host_f32(scale, n_expert)
                                 : std::vector<float>(n_expert, 1.0f);
            return e;
        }

        fn bytes_of(const TensorInfo &t, size_t bytes) const -> const void *
        {
            if (file_.data_start() + t.offset + bytes > file_.file_size())
                throw std::runtime_error(t.name + ": data runs past the end of the file");
            return file_.tensor_data(t);
        }

    private:
        static fn half_to_float(u16 h) -> float
        {
            const u32 sign = (u32)(h >> 15) << 31, exp = (h >> 10) & 31,
                      man = h & 1023;
            u32 bits;
            if (exp == 0)
            {
                if (man == 0)
                {
                    bits = sign;
                }
                else
                {
                    int e = -1;
                    u32 m = man;
                    do
                    {
                        ++e;
                        m <<= 1;
                    } while (!(m & 1024));
                    bits = sign | (u32)(112 - e) << 23 | (m & 1023) << 13;
                }
            }
            else
            {
                bits = sign | (exp == 31 ? 255u : exp + 112) << 23 | man << 13;
            }
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        }

        fn upload(const void *src, size_t bytes, const std::string &name) const
        -> const void *
        {
            void *d = nullptr;
            cuda_ok(cudaMalloc(&d, bytes), "cudaMalloc " + name);
            cuda_ok(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice),
                    "upload " + name);
            model_.vram_bytes += bytes;
            return d;
        }

        const GgufFile &file_;
        model_t &model_;
    };

    fn meta(const GgufFile &f, const std::string &key) -> double
    {
        const MetaValue *v = f.get(key);
        if (!v || !v->is_num())
            throw std::runtime_error("missing metadata " + key);
        return v->num();
    }

    fn embed_swap(const model_t &m, const std::string &file) -> int
    {
        const size_t rb = m.embd_row_bytes;
        for (const auto &[id, row] : m.embd_orig)
        {
            std::memcpy(m.embd_host + (size_t)id * rb, row.data(), rb);
            if (m.embd != nullptr)
            {
                cudaPointerAttributes attr{};
                if (cudaPointerGetAttributes(&attr, m.embd) == cudaSuccess &&
                    attr.type == cudaMemoryTypeDevice)
                    cudaMemcpy(static_cast<u8 *>(const_cast<void *>(m.embd)) + (size_t)id * rb,
                               row.data(), rb, cudaMemcpyHostToDevice);
            }
        }
        m.embd_orig.clear();
        if (file.empty())
            return 0;
        std::FILE *f = std::fopen(file.c_str(), "r");
        if (!f)
            return -1;

        std::vector<std::pair<i32, std::vector<u8>>> want;
        long a = 0, b = 0;
        char line[256];
        while (std::fgets(line, sizeof line, f))
        {
            if (line[0] == '#' || std::sscanf(line, "%ld %ld", &a, &b) != 2 || a == b || a < 0 || b < 0 || a >= m.hp.n_vocab || b >= m.hp.n_vocab)
                continue;
            const u8 *row = m.embd_host + (size_t)b * rb;

            want.push_back({(i32)a, std::vector<u8>(row, row + rb)});
        }
        std::fclose(f);
        for (const auto &[id, row] : want)
        {
            u8 *dst = m.embd_host + (size_t)id * rb;
            if (std::none_of(m.embd_orig.begin(), m.embd_orig.end(),
                             [&](const auto &o)
                             { return o.first == id; }))
                m.embd_orig.push_back({id, std::vector<u8>(dst, dst + rb)});
            std::memcpy(dst, row.data(), rb);
            if (m.embd != nullptr)
            {
                cudaPointerAttributes attr{};
                if (cudaPointerGetAttributes(&attr, m.embd) == cudaSuccess &&
                    attr.type == cudaMemoryTypeDevice)
                    cudaMemcpy(static_cast<u8 *>(const_cast<void *>(m.embd)) + (size_t)id * rb,
                               row.data(), rb, cudaMemcpyHostToDevice);
            }
        }

        std::atomic_thread_fence(std::memory_order_seq_cst);
        return (int)m.embd_orig.size();
    }

    fn load_model(const GgufFile &file) -> model_t
    {
        const MetaValue *arch = file.get("general.architecture");
        const bool loop_fmt = arch && arch->s == "inkling2_loop";
        if (!arch || (arch->s != "inkling2" && !loop_fmt))
            throw std::runtime_error(
                "expected an inkling2 or inkling2_loop GGUF (Inkling 2), got '" + (arch ? arch->s : "") + "'");
        model_t m;
        hparams &hp = m.hp;
        const std::string pfx = arch->s + ".";
        auto key = [&](const char *k)
        { return meta(file, pfx + k); };
        auto opt = [&](const char *k, double d)
        { return file.get(pfx + k) ? key(k) : d; };
        const int blocks = (int)key("block_count");
        hp.n_embd = (int)key("embedding_length");
        hp.n_ff = (int)key("expert_feed_forward_length");
        hp.head_dim = (int)key("attention.key_length");
        hp.n_rel = (int)key("attention.relative_length");
        hp.n_swa = (int)key("attention.sliding_window");
        hp.n_conv = (int)key("shortconv.l_cache");
        hp.n_expert = (int)key("expert_count");
        hp.n_used = (int)key("expert_used_count");
        hp.n_used_train = hp.n_used;
        hp.block = (int)key("attn_res.block_size");
        hp.n_vocab_padded = (int)key("vocab_size");
        hp.n_vocab = (int)key("vocab_size_unpadded");
        hp.eps = (float)key("attention.layer_norm_rms_epsilon");
        hp.qk_clip = (float)key("attention.qk_clip");
        hp.rel_clip = (float)key("attention.relative_clip");
        hp.log_floor = (float)key("attention.log_scale_floor");
        hp.log_alpha = (float)key("attention.log_scale_alpha");
        hp.situ_beta = (float)key("activation.situ_beta");
        hp.situ_lb = (float)key("activation.situ_linear_beta");
        hp.w_scale = (float)opt("expert_weights_scale", 1.0);
        hp.softcap = (float)opt("final_logit_softcapping", 0.0);
        hp.n_pass = (int)opt(loop_fmt ? "loop.count" : "num_loops", 1.0);
        if (hp.n_pass > 1)
        {
            hp.core_start = (int)key(loop_fmt ? "loop.start" : "loop.core_start");
            hp.core_end = (int)key(loop_fmt ? "loop.end" : "loop.core_end");
            hp.rank = (int)key("loop.gate_rank");
        }
        hp.n_layer = loop_fmt ? blocks : blocks - (hp.n_pass - 1) * hp.n_core();
        hp.n_visit = loop_fmt ? blocks + (hp.n_pass - 1) * hp.n_core() : blocks;
        if (const MetaValue *eos = file.get("tokenizer.ggml.eos_token_id"))
            hp.eos = (int)eos->num();
        if (hp.n_conv != 4 || hp.n_layer <= 0 || hp.block <= 0 || hp.n_embd % 256 != 0 || (hp.n_pass > 1 && (hp.core_start % hp.block != 0 || hp.n_core() % hp.block != 0 || hp.core_start == 0)))
            throw std::runtime_error("unsupported geometry: conv 4, embedding a "
                                     "multiple of 256, a core of whole blocks");

        loader load(file, m);
        const int n = hp.n_embd;
        m.output = load.mat("output.weight");
        m.output_norm = load.f32("output_norm.weight", n);
        m.output_query = load.f32("output_res_query.weight", n);
        m.tok_norm = load.f32("token_embd_norm.weight", n);
        if (m.output.n_out != hp.n_vocab_padded)
            throw std::runtime_error("output.weight does not match vocab_size");

        static const bool head2 = []
        {
            const char *v = std::getenv("LITOR_INK_HEAD2");
            return !(v && *v == '0');
        }();
        if (head2 && g_mma && native_path(m.output.type) && ink_head2_ok(m.output.type, n))
        {
            const int rows = m.output.n_out, chunk = 8192;

            if (m.output.type == 12 || m.output.type == 13 || m.output.type == 8)
                m.head_bits = 2, m.head_select = 4096;
            if (const char *v = std::getenv("LITOR_INK_HEAD_BITS"))
                m.head_bits = std::atoi(v) == 1 ? 1 : 2;
            if (const char *v = std::getenv("LITOR_INK_HEAD_SELECT"))
                m.head_select = std::clamp(std::atoi(v), 1, ink_head_cap);
            cuda_ok(cudaMalloc(&m.head_proxy,
                               ink_head_proxy_bytes(n, rows, m.head_bits)),
                    "the head's copy");
            float *f32 = nullptr;
            cuda_ok(cudaMalloc(&f32, (size_t)chunk * n * sizeof(float)),
                    "the head's copy");
            for (int r0 = 0; r0 < rows; r0 += chunk)
            {
                const int r = std::min(chunk, rows - r0);
                dequant_f32(m.output.type, m.output.data, r0, r, n, f32, nullptr);
                ink_head_proxy(f32, m.head_proxy, n, r0, r, nullptr, m.head_bits);
            }
            cuda_ok(cudaDeviceSynchronize(), "the head's copy");
            cudaFree(f32);
            m.vram_bytes += ink_head_proxy_bytes(n, rows, m.head_bits);
        }
        if (hp.n_pass > 1)
        {
            float *q4 = device_zeros<float>((size_t)4 * hp.n_core() * n);
            if (loop_fmt)
            {
                cx int map[4] = {0, 3, 1, 2};
                for (int li = 0; li < hp.n_core(); ++li)
                {
                    const std::string nm =
                        "blk." + std::to_string(hp.core_start + li) + ".loop_msg_query.weight";
                    const float *mq = load.f32(nm, (u64)4 * n);
                    for (int j = 0; j < 4; ++j)
                        cuda_ok(cudaMemcpy(q4 + (size_t)(4 * li + j) * n,
                                           mq + (size_t)map[j] * n,
                                           n * sizeof(float),
                                           cudaMemcpyDeviceToDevice),
                                "the loop's queries");
                }
            }
            else
            {
                m.loop_query =
                    load.f32("loop_res_query.weight", (u64)2 * hp.n_core() * n);
                m.loop_kv_query =
                    load.f32("loop_kv_res_query.weight", (u64)2 * hp.n_core() * n);
                for (int li = 0; li < hp.n_core(); ++li)
                    for (int k = 0; k < 2; ++k)
                        cuda_ok(cudaMemcpy(q4 + (size_t)(4 * li + 2 * k) * n,
                                           (k ? m.loop_kv_query : m.loop_query) + (size_t)2 * li * n,
                                           2 * n * sizeof(float),
                                           cudaMemcpyDeviceToDevice),
                                "the loop's queries");
            }
            m.loop_q4 = q4;
        }

        const TensorInfo &embd = load.info("token_embd.weight");
        m.embd_type = (int)embd.type;
        if (!embed_type_supported(m.embd_type) || embd.shape.size() != 2 || (int)embd.shape[0] != n)
            throw std::runtime_error(std::string("token_embd.weight: unsupported ") + embd.type_name());
        m.embd_row_bytes = iq_row_bytes(m.embd_type, n);
        const size_t embd_bytes = m.embd_row_bytes * embd.shape[1];
        void *embd_dev = nullptr;
        void *embd_host =
            mapped<u8>(embd_bytes, reinterpret_cast<u8 **>(&embd_dev),
                       cudaHostAllocMapped | cudaHostAllocWriteCombined);
        std::memcpy(embd_host, load.bytes_of(embd, embd_bytes), embd_bytes);
        m.embd = embd_dev;
        m.embd_host = static_cast<u8 *>(embd_host);

        static const char *const module_names_v1[modules] = {"attn", "k", "v", "mlp"};
        static const char *const module_names_v2[modules] = {"q_ctrl", "k_ctrl",
                                                             "v_ctrl", "ffn_ctrl"};
        const char *const *module_names =
            loop_fmt ? module_names_v2 : module_names_v1;
        for (int l = 0; l < hp.n_layer; ++l)
        {
            const std::string p = "blk." + std::to_string(l) + ".";
            layer_t lay;
            lay.swa = load.has(p + "attn_norm.weight");
            lay.wq = load.mat(p + "attn_q.weight");
            lay.wk = load.mat(p + "attn_k.weight");
            lay.wv = load.mat(p + "attn_v.weight");
            lay.wo = load.mat(p + "attn_output.weight");
            lay.gate = load.mat(p + "attn_gate.weight");
            lay.rel = load.mat(p + "attn_rel.weight");
            if (l == 0)
            {
                hp.n_head = lay.wq.n_out / hp.head_dim;
                hp.n_head_kv = lay.wk.n_out / hp.head_dim;
            }
            if (lay.wq.n_out != hp.q_dim() || lay.wk.n_out != hp.kv_dim() || lay.wv.n_out != hp.kv_dim() || lay.gate.n_out != hp.q_dim() || lay.wo.n_in != hp.q_dim() || lay.rel.n_out != hp.n_rel * hp.n_head || hp.n_head % hp.n_head_kv != 0)
                throw std::runtime_error(
                    p + "attention projections do not match the head geometry");
            lay.q_clip = load.f32(p + "attn_q_clip.weight", (u64)hp.q_dim());
            lay.sink = load.f32(p + "attn_sink_proj.weight", (u64)hp.n_head * n);
            lay.extent =
                (int)(load.info(p + "attn_rel_bias.weight").elements() / hp.n_rel);
            lay.rel_bias =
                load.f32(p + "attn_rel_bias.weight", (u64)lay.extent * hp.n_rel);
            lay.rel_clip =
                load.f32(p + "attn_rel_clip.weight", (u64)hp.n_rel * hp.n_head);
            lay.k_conv =
                load.f32(p + "attn_k_conv.weight", (u64)hp.n_conv * hp.kv_dim());
            lay.v_conv =
                load.f32(p + "attn_v_conv.weight", (u64)hp.n_conv * hp.kv_dim());
            lay.attn_conv =
                load.f32(p + "attn_post_conv.weight", (u64)hp.n_conv * n);
            lay.ffn_conv =
                load.f32(p + "ffn_post_conv.weight", (u64)hp.n_conv * n);
            if (lay.swa)
            {
                lay.norm[0] = lay.norm[1] = lay.norm[2] =
                    load.f32(p + "attn_norm.weight", n);
            }
            else
            {
                lay.norm[0] = load.f32(p + "attn_q_inp_norm.weight", n);
                lay.norm[1] = load.f32(p + "attn_k_inp_norm.weight", n);
                lay.norm[2] = load.f32(p + "attn_v_inp_norm.weight", n);
                lay.k_taps = load.f32(p + "attn_k_conv_proj.weight",
                                      (u64)hp.n_conv * hp.n_head_kv * n);
                lay.v_taps = load.f32(p + "attn_v_conv_proj.weight",
                                      (u64)hp.n_conv * hp.n_head_kv * n);
            }
            if (l > 0)
            {
                lay.n_attn_query = lay.swa ? 1 : 3;
                lay.attn_query = load.f32(p + "attn_res_query.weight",
                                          (u64)lay.n_attn_query * n);
            }
            lay.ffn_query = load.f32(p + "ffn_res_query.weight", n);
            lay.ffn_norm = load.f32(p + "ffn_norm.weight", n);
            lay.router = load.f32(p + "ffn_gate_inp.weight", (u64)hp.n_expert * n);
            static const bool router16_on = []
            {
                const char *v = std::getenv("LITOR_INK_ROUTER16");
                return !v || *v != '0';
            }();
            if (router16_on && g_mma)
            {
                void *r16 = nullptr;
                const size_t cnt = (size_t)hp.n_expert * n;
                cuda_ok(cudaMalloc(&r16, cnt * sizeof(u16)), "router f16");
                ink_to_f16(lay.router, r16, cnt, nullptr);
                lay.router16 = r16;
                m.vram_bytes += cnt * sizeof(u16);
                static const bool router8_on = []
                {
                    const char *v = std::getenv("LITOR_INK_ROUTER8");
                    return v && *v == '1';
                }();
                if (router8_on && n % 32 == 0 && n <= 4096)
                {
                    void *r8 = nullptr;
                    const size_t b8 = ink_i8_bytes(hp.n_expert, n, 32);
                    cuda_ok(cudaMalloc(&r8, b8), "router i8");
                    ink_quantize_i8(r16, r8, hp.n_expert, n, 32, nullptr);
                    lay.router8 = r8;
                    m.vram_bytes += b8;
                }
            }
            if (load.has(p + "exp_probs_b.bias"))
                lay.router_bias = load.f32(p + "exp_probs_b.bias", hp.n_expert);
            lay.gate_up = load.experts(p + "ffn_gate_up_exps.weight",
                                       p + "ffn_gate_up_exps.scale", hp.n_expert);
            lay.down = load.experts(p + "ffn_down_exps.weight",
                                    p + "ffn_down_exps.scale", hp.n_expert);
            if (lay.gate_up.n_in != n || lay.gate_up.n_out != 2 * hp.n_ff || lay.down.n_in != hp.n_ff || lay.down.n_out != n)
                throw std::runtime_error(
                    p + "expert matrices do not match the feed-forward geometry");
            if (hp.n_core() && l >= hp.core_start && l < hp.core_end)
                for (int k = 0; k < modules; ++k)
                {
                    const std::string q = p + "loop_" + module_names[k];
                    lay.loop_down[k] =
                        load.f16(q + "_down.weight", (u64)hp.rank * 2 * n);
                    lay.loop_gain[k] =
                        load.f16(q + "_gain.weight", (u64)n * hp.rank);
                    lay.loop_forget[k] =
                        load.f16(q + "_forget.weight", (u64)n * hp.rank);
                    static const bool ctrl8 = []
                    {
                        const char *v = std::getenv("LITOR_INK_CTRL8");
                        return v && *v == '1';
                    }();

                    if (ctrl8 && g_mma && hp.rank == 64 && n % 32 == 0)
                    {
                        auto make =
                            [&](const void *f16, int rows, int cols, int group)
                        {
                            void *out = nullptr;
                            cuda_ok(
                                cudaMalloc(&out, ink_i8_bytes(rows, cols, group)),
                                q + " int8");
                            ink_quantize_i8(f16, out, rows, cols, group, nullptr);
                            m.vram_bytes += ink_i8_bytes(rows, cols, group);
                            return (const void *)out;
                        };
                        lay.loop_down8[k] =
                            make(lay.loop_down[k], hp.rank, 2 * n, 32);
                        lay.loop_gain8[k] =
                            make(lay.loop_gain[k], n, hp.rank, hp.rank);
                        lay.loop_forget8[k] =
                            make(lay.loop_forget[k], n, hp.rank, hp.rank);
                    }
                }
            m.layers.push_back(std::move(lay));
        }
        if (m.head_proxy)
        {
            size_t free_b = 0, total_b = 0;
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
            size_t exp_b = 0;
            for (const layer_t &lay : m.layers)
                exp_b += (size_t)hp.n_expert * (lay.gate_up.bytes + lay.down.bytes);
            const char *oh = std::getenv("LITOR_INK_HOST_HEAD");
            const bool want_host = oh ? *oh == '1' : exp_b + (1ULL << 30) > free_b;
            if (want_host)
            {
                const size_t ob = native_mmvq_weight_bytes(
                    m.output.type, m.output.n_in, m.output.n_out);
                void *host_p = nullptr;
                void *dev_p = nullptr;
                if (cudaHostAlloc(&host_p, ob, cudaHostAllocMapped) == cudaSuccess && cudaHostGetDevicePointer(&dev_p, host_p, 0) == cudaSuccess)
                {
                    cuda_ok(cudaMemcpy(host_p, m.output.data, ob,
                                       cudaMemcpyDeviceToHost),
                            "head host");
                    cudaFree(const_cast<void *>(m.output.data));
                    m.output.data = dev_p;
                    m.vram_bytes -= ob;
                }
                else
                {
                    cudaGetLastError();
                    if (host_p)
                        cudaFreeHost(host_p);
                }
            }
        }
        {
            const char *he = std::getenv("LITOR_INK_HOST_EMBD");
            if (!(he && *he == '1'))
            {
                size_t free_b = 0, total_b = 0;
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
                size_t exp_b = 0;
                for (const layer_t &lay : m.layers)
                    exp_b += (size_t)hp.n_expert * (lay.gate_up.bytes + lay.down.bytes);
                if (free_b > exp_b + embd_bytes + (2ULL << 30))
                {
                    void *ve = nullptr;
                    if (cudaMalloc(&ve, embd_bytes) == cudaSuccess)
                    {
                        cuda_ok(cudaMemcpy(ve, m.embd_host, embd_bytes,
                                           cudaMemcpyHostToDevice),
                                "embd vram");
                        m.embd = ve;
                        m.vram_bytes += embd_bytes;
                    }
                    else
                        cudaGetLastError();
                }
            }
        }
        return m;
    }
}
