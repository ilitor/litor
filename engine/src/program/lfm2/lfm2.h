#pragma once

#include "../inkling/serve.h"
#include "litor/kernels/lfm2.h"

namespace lfm2
{
    using namespace litor;
    using namespace litor::kernels;

    struct hparams
    {
        std::string arch;
        int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, head_dim = 0;
        int n_dense_lead = 0, n_expert = 0, n_used = 0, n_ff_exp = 0;
        int l_cache = 3, n_vocab = 0, n_ctx_train = 128000, eos = 7;
        float eps = 1e-5f, rope_base = 1000000.0f;
        std::vector<int> n_head_kv;
    };

    struct mat
    {
        const void *data = nullptr;
        int type = 0, n_in = 0, n_out = 0;
        size_t bytes = 0;
    };

    struct exps_mat
    {
        const void *data = nullptr;
        int type = 0, n_in = 0, n_out = 0, n_exp = 0;
        size_t exp_stride = 0, bytes = 0;
    };

    struct layer
    {
        bool is_attn = false, is_moe = false;
        int n_head_kv = 0;
        const float *attn_norm = nullptr, *ffn_norm = nullptr;

        const float *conv_w = nullptr;
        mat in_proj, out_proj;

        const float *q_norm = nullptr, *k_norm = nullptr;
        mat wq, wk, wv, wo;

        mat ffn_gate, ffn_up, ffn_down;

        const float *router_w = nullptr, *router_b = nullptr;
        exps_mat gate_exps, up_exps, down_exps;
    };

    struct model
    {
        hparams hp;
        mat tok_embd, output;
        const float *out_norm = nullptr;
        std::vector<layer> layers;
        size_t vram_bytes = 0;
    };

    il fn ggml_row_bytes(int type, int n_in) -> size_t
    {
        if (type == 0)
            return (size_t)n_in * 4;
        if (type == 1 || type == 30)
            return (size_t)n_in * 2;
        return native_mmvq_weight_bytes(type, n_in, 1);
    }

    il fn f16_bits_to_f32(u16 h) -> float
    {
        const u32 s = (u32)(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u;
        u32 bits = 0;
        if (e == 0)
        {
            if (m)
            {
                u32 mm = m, ee = 113;
                while (!(mm & 1024u))
                    mm <<= 1, --ee;
                bits = s | (ee << 23) | ((mm & 1023u) << 13);
            }
            else
                bits = s;
        }
        else if (e == 31)
            bits = s | 0x7f800000u | (m << 13);
        else
            bits = s | ((e + 112u) << 23) | (m << 13);
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    il fn load_f32_dev(const GgufFile &f, const std::string &name, size_t count,
                       size_t &vram) -> const float *
    {
        const TensorInfo *t = f.find(name);
        if (!t)
            throw std::runtime_error("lfm2: missing tensor " + name);
        std::vector<float> host(count);
        const u8 *src = f.tensor_data(*t);
        if (t->type == 0)
            std::memcpy(host.data(), src, count * sizeof(float));
        else if (t->type == 1)
        {
            const u16 *h = reinterpret_cast<const u16 *>(src);
            for (size_t i = 0; i < count; ++i)
                host[i] = f16_bits_to_f32(h[i]);
        }
        else if (t->type == 30)
        {
            const u16 *h = reinterpret_cast<const u16 *>(src);
            for (size_t i = 0; i < count; ++i)
            {
                const u32 bits = (u32)h[i] << 16;
                std::memcpy(&host[i], &bits, 4);
            }
        }
        else
            throw std::runtime_error("lfm2: unsupported norm/router type " + std::to_string(t->type) + " for " + name);
        float *dev = nullptr;
        cuda_ok(cudaMalloc(&dev, count * sizeof(float)), name.c_str());
        cuda_ok(cudaMemcpy(dev, host.data(), count * sizeof(float),
                           cudaMemcpyHostToDevice),
                name.c_str());
        vram += count * sizeof(float);
        return dev;
    }

    il fn load_mat_dev(const GgufFile &f, const std::string &name, int n_in,
                       int n_out, size_t &vram) -> mat
    {
        const TensorInfo *t = f.find(name);
        if (!t)
            throw std::runtime_error("lfm2: missing tensor " + name);
        mat m;
        m.type = (int)t->type;
        m.n_in = n_in;
        m.n_out = n_out;
        m.bytes = ggml_row_bytes(m.type, n_in) * (size_t)n_out;
        void *dev = nullptr;
        cuda_ok(cudaMalloc(&dev, m.bytes), name.c_str());
        cuda_ok(cudaMemcpy(dev, f.tensor_data(*t), m.bytes, cudaMemcpyHostToDevice),
                name.c_str());
        m.data = dev;
        vram += m.bytes;
        return m;
    }

    il fn load_exps_dev(const GgufFile &f, const std::string &name, int n_in,
                        int n_out, int n_exp, size_t &vram) -> exps_mat
    {
        const TensorInfo *t = f.find(name);
        if (!t)
            throw std::runtime_error("lfm2: missing tensor " + name);
        exps_mat e;
        e.type = (int)t->type;
        e.n_in = n_in;
        e.n_out = n_out;
        e.n_exp = n_exp;
        e.exp_stride = ggml_row_bytes(e.type, n_in) * (size_t)n_out;
        e.bytes = e.exp_stride * (size_t)n_exp;
        void *dev = nullptr;
        cuda_ok(cudaMalloc(&dev, e.bytes), name.c_str());
        cuda_ok(cudaMemcpy(dev, f.tensor_data(*t), e.bytes, cudaMemcpyHostToDevice),
                name.c_str());
        e.data = dev;
        vram += e.bytes;
        return e;
    }

    il fn load_model(const GgufFile &f) -> model
    {
        model m;
        hparams &hp = m.hp;
        const MetaValue *av = f.get("general.architecture");
        hp.arch = av ? av->s : "";
        auto req = [&](const std::string &suf) -> double
        {
            const MetaValue *v = f.get(hp.arch + "." + suf);
            if (!v || !v->is_num())
                throw std::runtime_error("lfm2: missing metadata " + hp.arch + "." + suf);
            return v->num();
        };
        auto opt = [&](const std::string &suf, double def) -> double
        {
            const MetaValue *v = f.get(hp.arch + "." + suf);
            return (v && v->is_num()) ? v->num() : def;
        };
        hp.n_layer = (int)req("block_count");
        hp.n_embd = (int)req("embedding_length");
        hp.n_ff = (int)opt("feed_forward_length", 0);
        hp.n_head = (int)req("attention.head_count");
        hp.head_dim = (int)opt("attention.key_length", hp.n_embd / hp.n_head);
        hp.l_cache = (int)opt("shortconv.l_cache", 3);
        hp.eps = (float)opt("attention.layer_norm_rms_epsilon", 1e-5);
        hp.rope_base = (float)opt("rope.freq_base", 1000000.0);
        hp.n_ctx_train = (int)opt("context_length", 128000);
        hp.n_expert = (int)opt("expert_count", 0);
        hp.n_used = (int)opt("expert_used_count", 0);
        hp.n_ff_exp = (int)opt("expert_feed_forward_length", 0);
        hp.n_dense_lead =
            hp.n_expert > 0 ? (int)opt("leading_dense_block_count", 0) : hp.n_layer;
        if (const MetaValue *v = f.get("tokenizer.ggml.eos_token_id");
            v && v->is_num())
            hp.eos = (int)v->num();

        const MetaValue *kv_v = f.get(hp.arch + ".attention.head_count_kv");
        if (!kv_v)
            throw std::runtime_error("lfm2: missing attention.head_count_kv");
        hp.n_head_kv.resize(hp.n_layer, 0);
        if (kv_v->type == MetaType::ARRAY)
        {
            for (int i = 0; i < hp.n_layer && i < (int)kv_v->items.size(); ++i)
                hp.n_head_kv[i] = (int)kv_v->items[i].num();
        }
        else
            std::fill(hp.n_head_kv.begin(), hp.n_head_kv.end(), (int)kv_v->num());

        const TensorInfo *te = f.find("token_embd.weight");
        if (!te)
            throw std::runtime_error("lfm2: missing token_embd.weight");
        hp.n_vocab = (int)opt("vocab_size", (double)te->shape[1]);

        m.tok_embd =
            load_mat_dev(f, "token_embd.weight", hp.n_embd, hp.n_vocab, m.vram_bytes);
        m.out_norm = load_f32_dev(f, "token_embd_norm.weight", hp.n_embd,
                                  m.vram_bytes);
        if (f.find("output.weight"))
            m.output = load_mat_dev(f, "output.weight", hp.n_embd, hp.n_vocab,
                                    m.vram_bytes);
        else
            m.output = m.tok_embd;

        m.layers.resize(hp.n_layer);
        for (int l = 0; l < hp.n_layer; ++l)
        {
            const std::string p = "blk." + std::to_string(l) + ".";
            layer &lay = m.layers[l];
            lay.n_head_kv = hp.n_head_kv[l];
            lay.is_attn = lay.n_head_kv > 0;
            lay.is_moe = hp.n_expert > 0 && l >= hp.n_dense_lead;
            lay.attn_norm =
                load_f32_dev(f, p + "attn_norm.weight", hp.n_embd, m.vram_bytes);
            lay.ffn_norm =
                load_f32_dev(f, p + "ffn_norm.weight", hp.n_embd, m.vram_bytes);

            if (lay.is_attn)
            {
                const int qd = hp.n_head * hp.head_dim;
                const int kvd = lay.n_head_kv * hp.head_dim;
                lay.q_norm = load_f32_dev(f, p + "attn_q_norm.weight", hp.head_dim,
                                          m.vram_bytes);
                lay.k_norm = load_f32_dev(f, p + "attn_k_norm.weight", hp.head_dim,
                                          m.vram_bytes);
                lay.wq = load_mat_dev(f, p + "attn_q.weight", hp.n_embd, qd,
                                      m.vram_bytes);
                lay.wk = load_mat_dev(f, p + "attn_k.weight", hp.n_embd, kvd,
                                      m.vram_bytes);
                lay.wv = load_mat_dev(f, p + "attn_v.weight", hp.n_embd, kvd,
                                      m.vram_bytes);
                lay.wo = load_mat_dev(f, p + "attn_output.weight", qd, hp.n_embd,
                                      m.vram_bytes);
            }
            else
            {
                lay.conv_w = load_f32_dev(f, p + "shortconv.conv.weight",
                                          (size_t)hp.l_cache * hp.n_embd,
                                          m.vram_bytes);
                lay.in_proj = load_mat_dev(f, p + "shortconv.in_proj.weight",
                                           hp.n_embd, 3 * hp.n_embd, m.vram_bytes);
                lay.out_proj = load_mat_dev(f, p + "shortconv.out_proj.weight",
                                            hp.n_embd, hp.n_embd, m.vram_bytes);
            }

            if (lay.is_moe)
            {
                lay.router_w = load_f32_dev(f, p + "ffn_gate_inp.weight",
                                            (size_t)hp.n_embd * hp.n_expert,
                                            m.vram_bytes);
                if (f.find(p + "exp_probs_b.bias"))
                    lay.router_b = load_f32_dev(f, p + "exp_probs_b.bias",
                                                hp.n_expert, m.vram_bytes);
                lay.gate_exps =
                    load_exps_dev(f, p + "ffn_gate_exps.weight", hp.n_embd,
                                  hp.n_ff_exp, hp.n_expert, m.vram_bytes);
                lay.up_exps =
                    load_exps_dev(f, p + "ffn_up_exps.weight", hp.n_embd,
                                  hp.n_ff_exp, hp.n_expert, m.vram_bytes);
                lay.down_exps =
                    load_exps_dev(f, p + "ffn_down_exps.weight", hp.n_ff_exp,
                                  hp.n_embd, hp.n_expert, m.vram_bytes);
            }
            else
            {
                lay.ffn_gate = load_mat_dev(f, p + "ffn_gate.weight", hp.n_embd,
                                            hp.n_ff, m.vram_bytes);
                lay.ffn_up = load_mat_dev(f, p + "ffn_up.weight", hp.n_embd,
                                          hp.n_ff, m.vram_bytes);
                lay.ffn_down = load_mat_dev(f, p + "ffn_down.weight", hp.n_ff,
                                            hp.n_embd, m.vram_bytes);
            }
        }
        return m;
    }

    struct layer_state
    {
        float *conv_state = nullptr;
        u16 *k_cache = nullptr, *v_cache = nullptr;
    };

    struct state
    {
        static cx int max_win = 512;
        int n_ctx = 0;
        size_t vram_bytes = 0;
        std::vector<layer_state> layers;
        float *x = nullptr, *norm = nullptr, *bcx = nullptr, *delta = nullptr;
        float *ffn_g = nullptr, *ffn_u = nullptr, *ffn_h = nullptr;
        float *router_logits = nullptr, *weights_dev = nullptr,
              *weights_host = nullptr;
        i32 *ids_dev = nullptr, *ids_host = nullptr;
        float *gather_x = nullptr, *gather_y = nullptr, *gather_w_dev = nullptr;
        i32 *gather_tok_dev = nullptr;
        void *xq = nullptr, *w16 = nullptr, *in16 = nullptr, *out16 = nullptr;
        size_t out16_bytes = 0;
        float *logits = nullptr;
        i32 *tokens_dev = nullptr, *pos_dev = nullptr;
        i32 *tokens_host = nullptr, *pos_host = nullptr;
        i32 *pick_dev = nullptr, *pick_host = nullptr, *history = nullptr;
        cudaGraphExec_t decode_graph = nullptr;
        bool graph_warm = false, use_graph = true;
    };

    il fn make_state(const model &m, int req_ctx) -> state
    {
        state s;
        const hparams &hp = m.hp;
        const size_t W = state::max_win;
        const size_t n = hp.n_embd;
        const size_t ff_max = (size_t)std::max(hp.n_ff, hp.n_ff_exp);
        const size_t h_max =
            (size_t)std::max(hp.n_ff, hp.n_ff_exp * std::max(1, hp.n_used));
        const size_t qd = (size_t)hp.n_head * hp.head_dim;

        auto alloc_f = [&](size_t cnt) -> float *
        {
            s.vram_bytes += cnt * sizeof(float);
            return device_zeros<float>(cnt);
        };
        auto alloc_u8 = [&](size_t b) -> void *
        {
            s.vram_bytes += b;
            return device_zeros<u8>(b);
        };

        s.x = alloc_f(W * n);
        s.norm = alloc_f(W * n);
        s.bcx = alloc_f(W * std::max(3 * n, qd * 2));
        s.delta = alloc_f(W * n);
        s.ffn_g = alloc_f(W * ff_max);
        s.ffn_u = alloc_f(W * ff_max);
        s.ffn_h = alloc_f(W * h_max);
        if (hp.n_expert > 0)
        {
            s.router_logits = alloc_f(W * hp.n_expert);
            s.ids_dev = device_zeros<i32>(W * hp.n_used);
            s.weights_dev = alloc_f(W * hp.n_used);
            s.ids_host = pinned<i32>(W * hp.n_used);
            s.weights_host = pinned<float>(W * hp.n_used);
            s.gather_x = alloc_f(W * n);
            s.gather_y = alloc_f(W * n);
            s.gather_tok_dev = device_zeros<i32>(W * hp.n_used);
            s.gather_w_dev = alloc_f(W * hp.n_used);
            s.vram_bytes += (W * hp.n_used * 2) * sizeof(i32);
        }
        const size_t q8_cols = std::max({n, ff_max, h_max});
        s.xq = alloc_u8(native_q8_1_bytes((int)q8_cols, 1) * W);
        const size_t w16_elems = std::max({3 * n * n, ff_max * n, qd * n});
        s.w16 = alloc_u8(w16_elems * sizeof(u16));
        s.in16 = alloc_u8(W * std::max(n, ff_max) * sizeof(u16));
        s.out16_bytes = W * std::max(3 * n, ff_max) * sizeof(u16);
        s.out16 = alloc_u8(s.out16_bytes);
        s.logits = alloc_f(hp.n_vocab);
        s.tokens_dev = device_zeros<i32>(W);
        s.pos_dev = device_zeros<i32>(W);
        s.tokens_host = pinned<i32>(W);
        s.pos_host = pinned<i32>(W);
        s.pick_dev = device_zeros<i32>(1);
        s.pick_host = pinned<i32>(2);
        s.history = device_zeros<i32>(history_max);
        s.vram_bytes += (2 * W + history_max + 1) * sizeof(i32);

        size_t kv_per_tok = 0;
        for (const layer &lay : m.layers)
            if (lay.is_attn)
                kv_per_tok += 2 * (size_t)lay.n_head_kv * hp.head_dim * sizeof(u16);
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t reserve = 512u << 20;
        int ctx = std::min(req_ctx, hp.n_ctx_train);
        if (kv_per_tok > 0 && free_b > reserve)
        {
            const int max_fit = (int)((free_b - reserve) / kv_per_tok);
            if (max_fit < ctx)
                ctx = std::max(4096, (max_fit / 1024) * 1024);
        }
        s.n_ctx = ctx;

        s.layers.resize(hp.n_layer);
        for (int l = 0; l < hp.n_layer; ++l)
        {
            const layer &lay = m.layers[l];
            layer_state &ls = s.layers[l];
            if (lay.is_attn)
            {
                const size_t elems =
                    (size_t)s.n_ctx * lay.n_head_kv * hp.head_dim;
                ls.k_cache = device_zeros<u16>(elems);
                ls.v_cache = device_zeros<u16>(elems);
                s.vram_bytes += 2 * elems * sizeof(u16);
            }
            else
            {
                const size_t elems = (size_t)(hp.l_cache - 1) * n;
                ls.conv_state = alloc_f(elems);
            }
        }
        return s;
    }

    il fn linear(const mat &w, state &s, const float *x, float *y, int n_tok,
                 cudaStream_t stream, const void *xq_ready = nullptr,
                 bool x16_ready = false) -> void
    {
        if (n_tok >= 8 && dequant_bf16_supported(w.type))
        {
            blas_on(stream);
            dequant_f16(w.type, w.data, 0, w.n_out, w.n_in,
                        static_cast<u16 *>(s.w16), stream);
            if (!x16_ready)
                ink_to_f16(x, s.in16, (size_t)n_tok * w.n_in, stream);
            const size_t out_n = (size_t)n_tok * w.n_out;
            if (n_tok >= 32 && w.n_out >= 512 && out_n * sizeof(u16) <= s.out16_bytes)
            {
                cx u16 one16 = 0x3c00u, zero16 = 0u;
                if (cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, w.n_out, n_tok,
                                 w.n_in, &one16, s.w16, CUDA_R_16F, w.n_in, s.in16,
                                 CUDA_R_16F, w.n_in, &zero16, s.out16, CUDA_R_16F,
                                 w.n_out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("lfm2 cublasGemmEx16");
                ink_from_f16(s.out16, y, out_n, stream);
                return;
            }
            const float one = 1.0f, zero = 0.0f;
            if (cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, w.n_out, n_tok,
                             w.n_in, &one, s.w16, CUDA_R_16F, w.n_in, s.in16,
                             CUDA_R_16F, w.n_in, &zero, y, CUDA_R_32F, w.n_out,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("lfm2 cublasGemmEx32");
            return;
        }
        if (xq_ready)
        {
            native_mmvq(w.type, w.data, xq_ready, y, w.n_in, w.n_out, n_tok,
                        stream);
            return;
        }
        for (int off = 0; off < n_tok; off += 8)
        {
            const int chunk = std::min(8, n_tok - off);
            native_quantize_q8_1(x + (size_t)off * w.n_in, s.xq, w.n_in, chunk,
                                 stream);
            native_mmvq(w.type, w.data, s.xq, y + (size_t)off * w.n_out, w.n_in,
                        w.n_out, chunk, stream);
        }
    }

    il fn forward_step(const model &m, state &s, int n_tok, bool want_logits,
                       cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
        const size_t emb_row_b = ggml_row_bytes(m.tok_embd.type, n);
        lfm2_embed_rows(m.tok_embd.type, m.tok_embd.data, emb_row_b, s.tokens_dev,
                        n_tok, n, s.x, stream);

        for (int l = 0; l < hp.n_layer; ++l)
        {
            const layer &lay = m.layers[l];
            layer_state &ls = s.layers[l];

            if (n_tok == 1)
                ink_rms_norm_q8_1(s.x, lay.attn_norm, s.norm, s.xq, n, 1, hp.eps,
                                  false, stream);
            else
                ink_rms_norm(s.x, lay.attn_norm, s.norm, n, n_tok, n, n, hp.eps,
                             stream);

            if (lay.is_attn)
            {
                const int qd = hp.n_head * hp.head_dim;
                const int kvd = lay.n_head_kv * hp.head_dim;
                float *q = s.bcx;
                float *k = q + (size_t)n_tok * qd;
                float *v = k + (size_t)n_tok * kvd;
                const void *xq = n_tok == 1 ? s.xq : nullptr;
                linear(lay.wq, s, s.norm, q, n_tok, stream, xq, false);
                linear(lay.wk, s, s.norm, k, n_tok, stream, xq, n_tok >= 8);
                linear(lay.wv, s, s.norm, v, n_tok, stream, xq, n_tok >= 8);
                lfm2_qk_norm_rope_store(q, k, v, lay.q_norm, lay.k_norm, ls.k_cache,
                                        ls.v_cache, s.pos_dev, hp.n_head,
                                        lay.n_head_kv, hp.head_dim, hp.eps,
                                        hp.rope_base, n_tok, stream);

                lfm2_gqa_attn(q, ls.k_cache, ls.v_cache, s.pos_dev, s.norm,
                              hp.n_head, lay.n_head_kv, hp.head_dim, n_tok, stream);
                linear(lay.wo, s, s.norm, s.delta, n_tok, stream);
            }
            else
            {
                linear(lay.in_proj, s, s.norm, s.bcx, n_tok, stream,
                       n_tok == 1 ? s.xq : nullptr);
                lfm2_shortconv(s.bcx, lay.conv_w, ls.conv_state, s.pos_dev, s.norm,
                               n, hp.l_cache, n_tok, stream);
                linear(lay.out_proj, s, s.norm, s.delta, n_tok, stream);
            }
            lfm2_add(s.x, s.delta, (size_t)n_tok * n, stream);

            if (n_tok == 1)
                ink_rms_norm_q8_1(s.x, lay.ffn_norm, s.norm, s.xq, n, 1, hp.eps,
                                  false, stream);
            else
                ink_rms_norm(s.x, lay.ffn_norm, s.norm, n, n_tok, n, n, hp.eps,
                             stream);

            if (!lay.is_moe)
            {
                const void *xq = n_tok == 1 ? s.xq : nullptr;
                linear(lay.ffn_gate, s, s.norm, s.ffn_g, n_tok, stream, xq, false);
                linear(lay.ffn_up, s, s.norm, s.ffn_u, n_tok, stream, xq,
                       n_tok >= 8);
                if (n_tok < 8)
                {
                    native_swiglu_quantize_q8_1(s.ffn_g, s.ffn_u, s.xq, hp.n_ff,
                                                n_tok, stream);
                    native_mmvq(lay.ffn_down.type, lay.ffn_down.data, s.xq, s.delta,
                                hp.n_ff, n, n_tok, stream);
                }
                else
                {
                    lfm2_silu_mul(s.ffn_g, s.ffn_u, s.ffn_h,
                                  (size_t)n_tok * hp.n_ff, stream);
                    linear(lay.ffn_down, s, s.ffn_h, s.delta, n_tok, stream);
                }
                lfm2_add(s.x, s.delta, (size_t)n_tok * n, stream);
            }
            else
            {
                ink_gemv_f32(lay.router_w, s.norm, s.router_logits, n, hp.n_expert,
                             n_tok, n, hp.n_expert, stream);
                lfm2_moe_route(s.router_logits, lay.router_b, s.ids_dev,
                               s.weights_dev, hp.n_expert, hp.n_used, n_tok,
                               stream);
                if (n_tok == 1)
                {
                    lfm2_moe_gate_up_swiglu(lay.gate_exps.type, lay.up_exps.type,
                                            lay.gate_exps.data,
                                            lay.gate_exps.exp_stride,
                                            lay.up_exps.data,
                                            lay.up_exps.exp_stride, s.xq, s.ids_dev,
                                            s.ffn_h, n, hp.n_ff_exp, hp.n_used,
                                            stream);
                    native_quantize_q8_1(s.ffn_h, s.xq, hp.n_ff_exp, hp.n_used,
                                         stream);
                    lfm2_moe_down_add(lay.down_exps.type, lay.down_exps.data,
                                      lay.down_exps.exp_stride, s.xq, s.ids_dev,
                                      s.weights_dev, s.x, hp.n_ff_exp, n, hp.n_used,
                                      stream);
                }
                else
                {
                    const size_t pairs = (size_t)n_tok * hp.n_used;
                    cuda_ok(cudaMemcpyAsync(s.ids_host, s.ids_dev,
                                            pairs * sizeof(i32),
                                            cudaMemcpyDeviceToHost, stream),
                            "moe ids");
                    cuda_ok(cudaMemcpyAsync(s.weights_host, s.weights_dev,
                                            pairs * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream),
                            "moe w");
                    cuda_ok(cudaStreamSynchronize(stream), "moe route sync");

                    std::vector<std::vector<std::pair<i32, float>>> grp(
                        hp.n_expert);
                    for (int t = 0; t < n_tok; ++t)
                        for (int k = 0; k < hp.n_used; ++k)
                            grp[s.ids_host[t * hp.n_used + k]].push_back(
                                {t, s.weights_host[t * hp.n_used + k]});

                    std::vector<i32> tok_buf;
                    std::vector<float> w_buf;
                    tok_buf.reserve(n_tok);
                    w_buf.reserve(n_tok);
                    for (int e = 0; e < hp.n_expert; ++e)
                    {
                        const int cnt = (int)grp[e].size();
                        if (!cnt)
                            continue;
                        tok_buf.clear();
                        w_buf.clear();
                        for (auto [t, wt] : grp[e])
                        {
                            tok_buf.push_back(t);
                            w_buf.push_back(wt);
                        }
                        cuda_ok(cudaMemcpyAsync(s.gather_tok_dev, tok_buf.data(),
                                                cnt * sizeof(i32),
                                                cudaMemcpyHostToDevice, stream),
                                "gather tok");
                        cuda_ok(cudaMemcpyAsync(s.gather_w_dev, w_buf.data(),
                                                cnt * sizeof(float),
                                                cudaMemcpyHostToDevice, stream),
                                "gather w");
                        lfm2_gather_rows(s.norm, s.gather_tok_dev, s.gather_x, n,
                                         cnt, stream);
                        mat gm{static_cast<const u8 *>(lay.gate_exps.data) + (size_t)e * lay.gate_exps.exp_stride,
                               lay.gate_exps.type, n, hp.n_ff_exp,
                               lay.gate_exps.exp_stride};
                        mat um{static_cast<const u8 *>(lay.up_exps.data) + (size_t)e * lay.up_exps.exp_stride,
                               lay.up_exps.type, n, hp.n_ff_exp,
                               lay.up_exps.exp_stride};
                        mat dm{static_cast<const u8 *>(lay.down_exps.data) + (size_t)e * lay.down_exps.exp_stride,
                               lay.down_exps.type, hp.n_ff_exp, n,
                               lay.down_exps.exp_stride};
                        if (cnt < 8)
                        {
                            native_quantize_q8_1(s.gather_x, s.xq, n, cnt, stream);
                            native_mmvq(gm.type, gm.data, s.xq, s.ffn_g, n,
                                        hp.n_ff_exp, cnt, stream);
                            native_mmvq(um.type, um.data, s.xq, s.ffn_u, n,
                                        hp.n_ff_exp, cnt, stream);
                            native_swiglu_quantize_q8_1(s.ffn_g, s.ffn_u, s.xq,
                                                        hp.n_ff_exp, cnt, stream);
                            native_mmvq(dm.type, dm.data, s.xq, s.gather_y,
                                        hp.n_ff_exp, n, cnt, stream);
                        }
                        else
                        {
                            linear(gm, s, s.gather_x, s.ffn_g, cnt, stream, nullptr,
                                   false);
                            linear(um, s, s.gather_x, s.ffn_u, cnt, stream, nullptr,
                                   true);
                            lfm2_silu_mul(s.ffn_g, s.ffn_u, s.ffn_h,
                                          (size_t)cnt * hp.n_ff_exp, stream);
                            linear(dm, s, s.ffn_h, s.gather_y, cnt, stream);
                        }
                        lfm2_scatter_weighted_add(s.gather_y, s.gather_tok_dev,
                                                  s.gather_w_dev, s.x, n, cnt,
                                                  stream);
                    }
                }
            }
        }

        if (want_logits)
        {
            const float *last_x = s.x + (size_t)(n_tok - 1) * n;
            ink_rms_norm_q8_1(last_x, m.out_norm, s.norm, s.xq, n, 1, hp.eps, false,
                              stream);
            native_mmvq(m.output.type, m.output.data, s.xq, s.logits, n, hp.n_vocab,
                        1, stream);
        }
    }

    struct checkpoint
    {
        int len = 0;
        std::vector<u8> state;
    };

    struct engine
    {
        const model &m;
        state &s;
        cudaStream_t stream;
        std::vector<i32> held;
        std::vector<std::unique_ptr<checkpoint>> marks;
        struct parked_t
        {
            std::vector<i32> tokens;
            std::unique_ptr<checkpoint> live;
            std::vector<std::unique_ptr<checkpoint>> marks;
            std::vector<u8> kv;
            size_t bytes = 0;
            u64 used = 0;
        };
        std::vector<parked_t> parked;
        size_t park_budget = 0, park_bytes = 0, park_evictions = 0;
        int park_slots = 8;
        u64 park_clock = 0;
        static cx int park_min = 64;
        static cx int max_marks = 16;

        fn conv_bytes() const -> size_t
        {
            size_t b = 0;
            const size_t one =
                (size_t)(m.hp.l_cache - 1) * m.hp.n_embd * sizeof(float);
            for (const layer &lay : m.layers)
                if (!lay.is_attn)
                    b += one;
            return b;
        }

        template <class each_fn>
        fn each_conv(each_fn f) const -> void
        {
            const size_t one =
                (size_t)(m.hp.l_cache - 1) * m.hp.n_embd * sizeof(float);
            for (int l = 0; l < m.hp.n_layer; ++l)
                if (!m.layers[l].is_attn)
                    f(s.layers[l].conv_state, one);
        }

        template <class each_fn>
        fn each_kv(int rows, each_fn f) const -> void
        {
            for (int l = 0; l < m.hp.n_layer; ++l)
            {
                if (!m.layers[l].is_attn)
                    continue;
                const size_t b = (size_t)rows * m.layers[l].n_head_kv * m.hp.head_dim * sizeof(u16);
                f(s.layers[l].k_cache, b);
                f(s.layers[l].v_cache, b);
            }
        }

        fn capture(int len) const -> std::unique_ptr<checkpoint>
        {
            cuda_ok(cudaStreamSynchronize(stream), "lfm2 checkpoint");
            auto c = std::make_unique<checkpoint>();
            c->len = len;
            c->state.resize(conv_bytes());
            size_t at = 0;
            each_conv(
                [&](float *p, size_t b)
                {
                    cuda_ok(cudaMemcpy(c->state.data() + at, p, b,
                                       cudaMemcpyDeviceToHost),
                            "lfm2 checkpoint");
                    at += b;
                });
            return c;
        }

        fn restore(const checkpoint &c) -> void
        {
            cuda_ok(cudaStreamSynchronize(stream), "lfm2 restore");
            size_t at = 0;
            each_conv(
                [&](float *p, size_t b)
                {
                    cuda_ok(cudaMemcpy(p, c.state.data() + at, b,
                                       cudaMemcpyHostToDevice),
                            "lfm2 restore");
                    at += b;
                });
            held.resize(c.len);
        }

        static fn best_mark(const std::vector<std::unique_ptr<checkpoint>> &ms,
                            int shared, int plen) -> int
        {
            int best = -1;
            for (size_t i = 0; i < ms.size(); ++i)
                if (ms[i] && ms[i]->len <= shared && ms[i]->len < plen && (best < 0 || ms[i]->len > ms[best]->len))
                    best = (int)i;
            return best;
        }

        fn add_mark(int len) -> void
        {
            if (len <= 0)
                return;
            while (!marks.empty() && marks.back()->len >= len)
                marks.pop_back();
            marks.push_back(capture(len));
            while ((int)marks.size() > max_marks)
            {
                size_t drop = 1;
                int min_span = marks[2]->len - marks[0]->len;
                for (size_t i = 2; i + 1 < marks.size(); ++i)
                {
                    const int span = marks[i + 1]->len - marks[i - 1]->len;
                    if (span < min_span)
                        min_span = span, drop = i;
                }
                marks.erase(marks.begin() + drop);
            }
        }

        fn reset() -> void
        {
            held.clear();
            marks.clear();
        }

        fn park() -> void
        {
            const int len = (int)held.size();
            if (!park_budget || len < park_min)
                return;
            size_t kv = 0;
            each_kv(len, [&](u16 *, size_t b)
                    { kv += b; });
            const size_t cb = conv_bytes();
            size_t need = (size_t)len * sizeof(i32) + cb + kv;
            for (size_t i = parked.size(); i-- > 0;)
            {
                const auto &t = parked[i].tokens;
                if ((int)t.size() > len || !std::equal(t.begin(), t.end(), held.begin()))
                    continue;
                park_bytes -= parked[i].bytes;
                parked.erase(parked.begin() + i);
            }
            if (need > park_budget)
                return;
            std::vector<size_t> keep;
            for (size_t i = 0; i < marks.size(); ++i)
                if (marks[i] && marks[i]->len < len && need + marks[i]->state.size() <= park_budget)
                    need += marks[i]->state.size(), keep.push_back(i);
            while (!parked.empty() && (park_bytes + need > park_budget || (int)parked.size() >= park_slots))
            {
                const auto oldest =
                    std::min_element(parked.begin(), parked.end(),
                                     [](const parked_t &a, const parked_t &b)
                                     { return a.used < b.used; });
                park_bytes -= oldest->bytes;
                parked.erase(oldest);
                ++park_evictions;
            }
            cuda_ok(cudaStreamSynchronize(stream), "lfm2 park");
            parked_t p;
            p.tokens = held;
            p.live = capture(len);
            for (size_t idx : keep)
                p.marks.push_back(std::move(marks[idx]));
            marks.clear();
            p.kv.resize(kv);
            size_t at = 0;
            each_kv(len,
                    [&](u16 *dev, size_t b)
                    {
                        cuda_ok(cudaMemcpy(p.kv.data() + at, dev, b,
                                           cudaMemcpyDeviceToHost),
                                "lfm2 park");
                        at += b;
                    });
            p.bytes = need;
            p.used = ++park_clock;
            park_bytes += need;
            parked.push_back(std::move(p));
            std::fprintf(stderr,
                         "litor serve: conversation cache: parked %d tokens (%zu "
                         "MiB, %zu marks); parked=%zu bytes=%zu\n",
                         len, need >> 20, parked.back().marks.size(),
                         parked.size(), park_bytes);
        }

        struct park_match
        {
            int idx = -1, len = 0, mark_i = -1;
        };

        fn find_parked(const std::vector<i32> &prompt) const -> park_match
        {
            park_match best;
            const int plen = (int)prompt.size();
            for (size_t i = 0; i < parked.size(); ++i)
            {
                const parked_t &q = parked[i];
                const int n = (int)q.tokens.size();
                const int shared =
                    (int)(std::mismatch(q.tokens.begin(), q.tokens.end(),
                                        prompt.begin(), prompt.end())
                              .first -
                          q.tokens.begin());
                int len = 0, mi = -1;
                if (shared == n && n < plen)
                    len = n;
                else if ((mi = best_mark(q.marks, shared, plen)) >= 0)
                    len = q.marks[mi]->len;
                if (len > best.len)
                    best = {(int)i, len, mi};
            }
            return best;
        }

        fn restore_parked(parked_t p, int best_len, int mark_i) -> int
        {
            cuda_ok(cudaStreamSynchronize(stream), "lfm2 unpark");
            size_t at = 0;
            const int full_n = (int)p.tokens.size();
            for (int l = 0; l < m.hp.n_layer; ++l)
            {
                if (!m.layers[l].is_attn)
                    continue;
                const size_t row_b =
                    (size_t)m.layers[l].n_head_kv * m.hp.head_dim * sizeof(u16);
                const size_t full_b = (size_t)full_n * row_b;
                const size_t copy_b = (size_t)best_len * row_b;
                cuda_ok(cudaMemcpy(s.layers[l].k_cache, p.kv.data() + at, copy_b,
                                   cudaMemcpyHostToDevice),
                        "lfm2 unpark");
                at += full_b;
                cuda_ok(cudaMemcpy(s.layers[l].v_cache, p.kv.data() + at, copy_b,
                                   cudaMemcpyHostToDevice),
                        "lfm2 unpark");
                at += full_b;
            }
            held = std::move(p.tokens);
            restore(mark_i < 0 ? *p.live : *p.marks[mark_i]);
            marks = std::move(p.marks);
            while (!marks.empty() && marks.back()->len > (int)held.size())
                marks.pop_back();
            return best_len;
        }

        fn resume(const std::vector<i32> &prompt) -> int
        {
            const int n = (int)prompt.size(), live_was = (int)held.size();
            const int shared = (int)(std::mismatch(held.begin(), held.end(),
                                                   prompt.begin(), prompt.end())
                                         .first -
                                     held.begin());
            int live_len = 0, live_mi = -1;
            if (!held.empty() && shared == live_was && shared < n)
                live_len = shared;
            else if ((live_mi = best_mark(marks, shared, n)) >= 0)
                live_len = marks[live_mi]->len;

            const park_match pm = find_parked(prompt);
            if (pm.len > live_len)
            {
                parked_t target = std::move(parked[pm.idx]);
                parked.erase(parked.begin() + pm.idx);
                park_bytes -= target.bytes;
                park();
                const int len = restore_parked(std::move(target), pm.len, pm.mark_i);
                std::fprintf(stderr,
                             "litor serve: resume: reused=%d/%d (unparked; "
                             "prev_live=%d shared=%d)\n",
                             len, n, live_was, shared);
                return len;
            }
            if (live_len > 0)
            {
                if (live_mi >= 0)
                {
                    restore(*marks[live_mi]);
                    marks.resize((size_t)live_mi + 1);
                }
                std::fprintf(stderr,
                             "litor serve: resume: reused=%d/%d (%s; live=%d "
                             "shared=%d marks=%zu)\n",
                             live_len, n, live_mi < 0 ? "live" : "mark", live_was,
                             shared, marks.size());
                return live_len;
            }
            park();
            reset();
            std::fprintf(stderr,
                         "litor serve: resume: reused=0/%d (fresh; prev_live=%d "
                         "shared=%d)\n",
                         n, live_was, shared);
            return 0;
        }

        fn ensure_decode_graph() -> void
        {
            if (s.decode_graph)
                return;

            cudaGraph_t g = nullptr;
            cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
                    "lfm2 capture");
            forward_step(m, s, 1, true, stream);
            cuda_ok(cudaStreamEndCapture(stream, &g), "lfm2 end capture");
            cuda_ok(cudaGraphInstantiate(&s.decode_graph, g, nullptr, nullptr, 0),
                    "lfm2 instantiate");
            cudaGraphDestroy(g);
        }

        fn pass(const i32 *ids, int first, int n_tok, bool want_logits) -> void
        {
            for (int t = 0; t < n_tok; ++t)
            {
                s.tokens_host[t] = ids[t];
                s.pos_host[t] = first + t;
            }
            cuda_ok(cudaMemcpyAsync(s.tokens_dev, s.tokens_host,
                                    n_tok * sizeof(i32), cudaMemcpyHostToDevice,
                                    stream),
                    "lfm2 tok");
            cuda_ok(cudaMemcpyAsync(s.pos_dev, s.pos_host, n_tok * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "lfm2 pos");
            if (n_tok == 1 && want_logits && s.use_graph)
            {
                if (!s.graph_warm)
                {
                    forward_step(m, s, 1, true, stream);
                    s.graph_warm = true;
                }
                else
                {
                    ensure_decode_graph();
                    cuda_ok(cudaGraphLaunch(s.decode_graph, stream), "lfm2 graph");
                }
            }
            else
                forward_step(m, s, n_tok, want_logits, stream);
            held.insert(held.end(), ids, ids + n_tok);
        }

        fn pick(int pos, const sampling &sp, const std::vector<i32> &reply) -> i32
        {
            SamplerParams p = sampler(sp, pos);
            int h = 0;
            if (sp.penalized() && !reply.empty())
            {
                h = std::min(sp.penalty_last_n, history_max);
                p.penalty_last_n = h;
                p.penalty_repeat = sp.penalty_repeat;
                p.penalty_freq = sp.penalty_freq;
                p.penalty_present = sp.penalty_present;
                std::vector<i32> rows((size_t)h);
                penalty_rows(reply.data(), (i64)reply.size() - 1, &reply.back(), 1,
                             h, rows.data());
                cuda_ok(cudaMemcpyAsync(s.history, rows.data(),
                                        rows.size() * sizeof(i32),
                                        cudaMemcpyHostToDevice, stream),
                        "penalty history");
            }
            sample_tokens(s.logits, 1, m.hp.n_vocab, h ? s.history : nullptr, h, p,
                          s.pick_dev, stream);
            cuda_ok(cudaMemcpyAsync(s.pick_host, s.pick_dev, sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "pick");
            cuda_ok(cudaStreamSynchronize(stream), "pick");
            return s.pick_host[0];
        }

        struct result
        {
            std::vector<i32> tokens;
            int prompt_read = 0, reused = 0;
            double prompt_ms = 0, decode_ms = 0;
            const char *finish = "length";
        };

        template <class emit_fn, class stop_fn, class progress_fn, class resume_fn>
        fn generate(const std::vector<i32> &prompt, int max_new, const sampling &sp,
                    emit_fn emit, stop_fn stop, progress_fn progress,
                    resume_fn on_resume) -> result
        {
            result r;
            const auto t0 = steady::now();
            const int n = (int)prompt.size(), start = resume(prompt);
            r.reused = start;
            r.prompt_read = n - start;
            on_resume(start);
            for (int p = start; p < n - 1;)
            {
                const int n_tok = std::min(state::max_win, n - 1 - p);
                pass(prompt.data() + p, p, n_tok, false);
                p += n_tok;
                cuda_ok(cudaStreamSynchronize(stream), "lfm2 prompt");
                progress(p, p - start, 1e3 * seconds(t0, steady::now()));
                if (stop())
                {
                    r.finish = "cancel";
                    r.prompt_read = p - start;
                    r.prompt_ms = 1e3 * seconds(t0, steady::now());
                    return r;
                }
            }
            if (n > 1 && (marks.empty() || marks.back()->len != n - 1))
                add_mark(n - 1);
            pass(prompt.data() + n - 1, n - 1, 1, true);
            i32 last = pick(n - 1, sp, r.tokens);
            progress(n, n - start, 1e3 * seconds(t0, steady::now()));
            const auto t1 = steady::now();
            r.prompt_ms = 1e3 * seconds(t0, t1);
            r.tokens.push_back(last);
            emit(last);
            for (int pos = n;; ++pos)
            {
                if (last == m.hp.eos)
                {
                    r.finish = "stop";
                    break;
                }
                if ((int)r.tokens.size() >= max_new || pos + 1 > s.n_ctx)
                    break;
                if (stop())
                {
                    r.finish = "cancel";
                    break;
                }
                pass(&last, pos, 1, true);
                last = pick(pos, sp, r.tokens);
                r.tokens.push_back(last);
                emit(last);
            }
            r.decode_ms = 1e3 * seconds(t1, steady::now());
            return r;
        }
    };

    il fn serve_loop(engine &e, int n_ctx) -> int
    {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        std::atomic<bool> stop{false}, eof{false};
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
                    std::lock_guard<std::mutex> lock(mu);
                    lines.push_back(line);
                    cv.notify_one();
                }
                eof = true;
                cv.notify_one();
            });
        reader.detach();

        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        std::printf("INFO engine=litor-lfm2 context=%d expert_slots=0 "
                    "vram_free_mib=%zu vram_elastic=0 "
                    "conversation_cache_mib=%zu conversation_cache_slots=%d\n",
                    n_ctx, free_b >> 20, e.park_budget >> 20,
                    e.park_budget ? e.park_slots : 0);
        std::printf("READY %d stop\n", n_ctx);
        std::fflush(stdout);

        for (;;)
        {
            std::string line;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&]
                        { return !lines.empty() || eof; });
                if (lines.empty())
                    return 0;
                line = std::move(lines.front());
                lines.pop_front();
            }
            if (line == "QUIT")
                return 0;
            if (line.rfind("SWAP", 0) == 0)
                std::printf("SWAP rows=0\n");
            else if (line.rfind("VRAM", 0) == 0)
            {
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
                std::printf("VRAM expert_slots=0 expert_cache_mib=0 "
                            "expert_cache_full_mib=0 vram_free_mib=%zu\n",
                            free_b >> 20);
            }
            else if (line.rfind("GEN ", 0) == 0)
            {
                int max_new = 0;
                sampling sp;
                std::vector<i32> ids;
                std::string err;
                if (!parse_gen(line, max_new, sp, ids, err) || (int)ids.size() + 1 > n_ctx)
                    std::printf("ERR %s\n",
                                err.empty() ? "the prompt does not fit the context"
                                            : err.c_str());
                else if (std::any_of(ids.begin(), ids.end(), [&](i32 id)
                                     { return id < 0 || id >= e.m.hp.n_vocab; }))
                    std::printf("ERR a token id is outside the vocabulary\n");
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
                        });
                    std::printf("DONE %zu %zu %.0f %.0f %s 0 0 %d 0 0 0 0 0 %d\n",
                                r.tokens.size(), ids.size(), r.prompt_ms,
                                r.decode_ms, r.finish, r.reused, r.prompt_read);
                }
            }
            else
                std::printf("ERR litor-lfm2 does not run '%s'\n",
                            line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
        }
    }

    il fn run(const GgufFile &file, const options &o) -> int
    {
        const bool trace = std::getenv("LITOR_LFM2_TRACE") != nullptr;
        const auto t0 = steady::now();
        if (trace)
            std::fprintf(stderr, "[lfm2] loading weights...\n"),
            std::fflush(stderr);
        model m = load_model(file);
        if (trace)
            std::fprintf(stderr, "[lfm2] loaded weights %.2f GB in %.2fs\n",
                         m.vram_bytes / 1e9, seconds(t0, steady::now())),
            std::fflush(stderr);
        state s = make_state(m, o.n_ctx);
        const char *ng = std::getenv("LITOR_LFM2_NOGRAPH");
        s.use_graph = !(ng && *ng == '1');
        if (trace)
            std::fprintf(stderr, "[lfm2] state %.2f GB ctx=%d graph=%d\n",
                         s.vram_bytes / 1e9, s.n_ctx, (int)s.use_graph),
            std::fflush(stderr);
        cudaStream_t stream = nullptr;
        cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                "cudaStreamCreate");
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        FILE *info_out = o.serve ? stderr : stdout;
        std::fprintf(
            info_out,
            "loaded %s (%s): %d layers (%d attn, %d conv), %d of %d experts, "
            "vocab %d, weights %.2f GB, state %.2f GB (ctx %d), %.1f s; %.0f MiB free\n",
            o.model.c_str(), m.hp.arch.c_str(), m.hp.n_layer,
            (int)std::count_if(m.layers.begin(), m.layers.end(),
                               [](const layer &l)
                               { return l.is_attn; }),
            (int)std::count_if(m.layers.begin(), m.layers.end(),
                               [](const layer &l)
                               { return !l.is_attn; }),
            m.hp.n_used, m.hp.n_expert, m.hp.n_vocab, m.vram_bytes / 1e9,
            s.vram_bytes / 1e9, s.n_ctx, seconds(t0, steady::now()),
            free_b / 1048576.0);
        std::fflush(info_out);

        engine e{m, s, stream};
        e.park_budget = (size_t)o.conv_mib << 20;
        e.park_slots = o.conv_slots;
        if (o.serve)
            return serve_loop(e, s.n_ctx);

        if (o.tokens.empty())
            throw std::runtime_error("lfm2: pass --serve or --tokens");
        sampling sp;
        sp.temperature = 0.0f;
        std::vector<i32> out;
        const auto r = e.generate(
            o.tokens, std::max(1, o.n_predict), sp,
            [&](i32 t)
            { out.push_back(t); }, []
            { return false; },
            [](int, int, double) {}, [](int) {});
        std::printf("prompt %d tok in %.1f ms (%.1f tok/s), decode %zu tok in %.1f "
                    "ms (%.1f tok/s)\n",
                    r.prompt_read, r.prompt_ms,
                    r.prompt_read / std::max(r.prompt_ms, 0.1) * 1e3, out.size(),
                    r.decode_ms,
                    (out.size() > 1 ? (out.size() - 1) : 1) / std::max(r.decode_ms, 0.1) * 1e3);
        std::printf("generated:");
        for (i32 t : out)
            std::printf(" %d", t);
        std::printf("\n");
        return 0;
    }

}
