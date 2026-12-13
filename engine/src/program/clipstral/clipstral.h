#pragma once

#include "../inkling/serve.h"
#include "litor/kernels/clipstral.h"
#include "litor/kernels/lfm2.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace clipstral
{
    using namespace litor;
    using namespace litor::kernels;

    struct hparams
    {
        int projection_dim = 1024;
        int eos_token_id = 2;
        int text_vocab = 131072;
        int text_dim = 1792;
        int text_layers = 14;
        int text_heads = 14;
        int text_head_dim = 128;
        int text_ff = 4864;
        float text_eps = 1e-5f;
        float text_rope_theta = 1000000.0f;

        int vision_dim = 1024;
        int vision_layers = 24;
        int vision_heads = 8;
        int vision_head_dim = 128;
        int vision_ff = 4096;
        float vision_eps = 1e-5f;
        float vision_rope_theta = 10000.0f;
        int patch_size = 14;
        int spatial_merge = 2;
        int num_channels = 3;
        bool ln_pre = true;

        int temporal_layers = 4;
        int temporal_heads = 8;
        int temporal_head_dim = 128;
        int temporal_ff = 4096;
        float temporal_eps = 1e-5f;
        float temporal_rope_theta = 10000.0f;
    };

    struct mat
    {
        const void *data = nullptr;
        int type = 0;
        int n_in = 0;
        int n_out = 0;
        size_t bytes = 0;
        bool host_only = false;
    };

    struct trans_layer
    {
        const float *attn_norm = nullptr;
        const float *ffn_norm = nullptr;
        mat wq, wk, wv, wo;
        mat gate, up, down;
    };

    struct temporal_block
    {
        const float *norm1_w = nullptr;
        const float *norm1_b = nullptr;
        const float *norm2_w = nullptr;
        const float *norm2_b = nullptr;
        mat wq, wk, wv, wo;
        const float *bq = nullptr;
        const float *bk = nullptr;
        const float *bv = nullptr;
        const float *bo = nullptr;
        mat c_fc, c_proj;
        const float *c_fc_b = nullptr;
        const float *c_proj_b = nullptr;
    };

    struct model
    {
        hparams hp;
        float logit_scale = 2.659260036932778f;
        size_t vram_bytes = 0;
        size_t host_bytes = 0;
        size_t max_text_bytes = 0;
        size_t max_text_elems = 0;
        size_t max_vis_bytes = 0;
        size_t max_vis_elems = 0;
        bool stream_mode = true;
        bool has_vision = false;

        mat text_embed;
        std::vector<trans_layer> text_layers;
        const float *text_norm = nullptr;
        mat text_proj;

        const float *patch_conv = nullptr;
        const float *vision_ln_pre = nullptr;
        std::vector<trans_layer> vision_layers;
        const float *vision_pre_mm_norm = nullptr;
        mat patch_merger;
        const float *vision_contrastive_norm = nullptr;
        mat visual_proj;

        std::vector<temporal_block> temporal_blocks;
        const float *temporal_norm_w = nullptr;
        const float *temporal_norm_b = nullptr;
    };

    template <typename T>
    struct dev_buf
    {
        T *ptr = nullptr;
        size_t cap = 0;

        fn ensure(size_t need) -> T *
        {
            if (need <= cap)
                return ptr;
            if (ptr)
                cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
            cuda_ok(cudaMalloc(&ptr, need * sizeof(T)), "clipstral cudaMalloc");
            cap = need;
            return ptr;
        }

        fn trim(size_t max_elems) -> void
        {
            if (cap > max_elems && ptr)
            {
                cudaFree(ptr);
                ptr = nullptr;
                cap = 0;
            }
        }

        ~dev_buf()
        {
            if (ptr)
                cudaFree(ptr);
        }

        dev_buf() = default;
        dev_buf(const dev_buf &) = delete;
        fn operator=(const dev_buf &)->dev_buf & = delete;
    };

    struct state
    {
        dev_buf<i32> tok;
        dev_buf<float> img;
        dev_buf<float> patches;
        dev_buf<float> x;
        dev_buf<float> norm;
        dev_buf<float> q;
        dev_buf<float> k;
        dev_buf<float> v;
        dev_buf<float> attn;
        dev_buf<float> delta;
        dev_buf<float> ffn_g;
        dev_buf<float> ffn_u;
        dev_buf<float> ffn_h;
        dev_buf<float> merged_in;
        dev_buf<float> merged_out;
        dev_buf<float> vid_seq;
        dev_buf<float> pooled;
        dev_buf<float> emb;
        dev_buf<u16> w16;
        dev_buf<u16> x16;
        dev_buf<u8> w_raw;
        dev_buf<u8> emb_raw;
        std::vector<u8> emb_host;
        std::vector<i32> seq_ids;

        fn trim_scratch(size_t max_elems = 0) -> void
        {
            tok.trim(max_elems);
            img.trim(max_elems);
            patches.trim(max_elems);
            x.trim(max_elems);
            norm.trim(max_elems);
            q.trim(max_elems);
            k.trim(max_elems);
            v.trim(max_elems);
            attn.trim(max_elems);
            delta.trim(max_elems);
            ffn_g.trim(max_elems);
            ffn_u.trim(max_elems);
            ffn_h.trim(max_elems);
            merged_in.trim(max_elems);
            merged_out.trim(max_elems);
            vid_seq.trim(max_elems);
            pooled.trim(max_elems);
            emb.trim(max_elems);
            w16.trim(max_elems);
            x16.trim(max_elems);
            w_raw.trim(max_elems);
            emb_raw.trim(max_elems);
        }
    };

    il fn stream_enabled() -> bool
    {
        const char *v = std::getenv("LITOR_CLIPSTRAL_STREAM");
        return !(v && *v == '0');
    }

    il fn row_bytes_of(int type, int n_in) -> size_t
    {
        if (type == 0)
            return (size_t)n_in * 4;
        if (type == 1 || type == 30)
            return (size_t)n_in * 2;
        const size_t b = iq_row_bytes(type, n_in);
        if (!b)
            throw std::runtime_error("clipstral: unsupported ggml type " + std::to_string(type));
        return b;
    }

    il fn f16_to_f32(u16 h) -> float
    {
        const u32 s = (u32)(h >> 15) << 31;
        const u32 e = (h >> 10) & 31u;
        const u32 m = h & 1023u;
        u32 bits = 0;
        if (e == 0)
        {
            if (m)
            {
                u32 mm = m;
                u32 ee = 113;
                while (!(mm & 1024u))
                {
                    mm <<= 1;
                    --ee;
                }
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

    il fn tensor_elems(const TensorInfo &t) -> size_t
    {
        size_t n = 1;
        for (u64 d : t.shape)
            n *= (size_t)d;
        return n;
    }

    il fn load_f32_host(const GgufFile &f, const std::string &name, size_t count)
        -> std::vector<float>
    {
        const TensorInfo *t = f.find(name);
        if (!t)
            throw std::runtime_error("clipstral: missing tensor " + name);
        if (tensor_elems(*t) != count)
            throw std::runtime_error("clipstral: bad size for " + name);
        std::vector<float> host(count);
        const u8 *src = f.tensor_data(*t);
        if (t->type == 0)
            std::memcpy(host.data(), src, count * sizeof(float));
        else if (t->type == 1)
        {
            const u16 *h = reinterpret_cast<const u16 *>(src);
            for (size_t i = 0; i < count; ++i)
                host[i] = f16_to_f32(h[i]);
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
            throw std::runtime_error("clipstral: unsupported f32 tensor type " + std::to_string(t->type) + " for " + name);
        return host;
    }

    il fn load_f32_dev(const GgufFile &f, const std::string &name, size_t count,
                       size_t &vram) -> const float *
    {
        const std::vector<float> host = load_f32_host(f, name, count);
        float *dev = nullptr;
        cuda_ok(cudaMalloc(&dev, count * sizeof(float)), name.c_str());
        cuda_ok(cudaMemcpy(dev, host.data(), count * sizeof(float),
                           cudaMemcpyHostToDevice),
                name.c_str());
        vram += count * sizeof(float);
        return dev;
    }

    il fn load_mat(const GgufFile &f, const std::string &name, int n_in,
                   int n_out, bool host_only, size_t &vram, size_t &host) -> mat
    {
        const TensorInfo *t = f.find(name);
        if (!t)
            throw std::runtime_error("clipstral: missing tensor " + name);
        if (t->shape.size() != 2 || (int)t->shape[0] != n_in || (int)t->shape[1] != n_out)
            throw std::runtime_error("clipstral: shape mismatch for " + name);
        mat m;
        m.type = (int)t->type;
        m.n_in = n_in;
        m.n_out = n_out;
        m.bytes = row_bytes_of(m.type, n_in) * (size_t)n_out;
        m.host_only = host_only;
        if (host_only)
        {
            m.data = f.tensor_data(*t);
            host += m.bytes;
            return m;
        }
        void *dev = nullptr;
        cuda_ok(cudaMalloc(&dev, m.bytes), name.c_str());
        cuda_ok(cudaMemcpy(dev, f.tensor_data(*t), m.bytes, cudaMemcpyHostToDevice),
                name.c_str());
        m.data = dev;
        vram += m.bytes;
        return m;
    }

    il fn json_num(const std::string &js, const char *key, double def) -> double
    {
        const std::string pat = std::string("\"") + key + "\"";
        size_t pos = js.find(pat);
        if (pos == std::string::npos)
            return def;
        pos = js.find(':', pos + pat.size());
        if (pos == std::string::npos)
            return def;
        ++pos;
        while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\t' || js[pos] == '\r' || js[pos] == '\n'))
            ++pos;
        if (pos >= js.size())
            return def;
        char *end = nullptr;
        const double val = std::strtod(js.c_str() + pos, &end);
        return end > js.c_str() + pos ? val : def;
    }

    il fn load_model(const GgufFile &f) -> model
    {
        model m;
        m.stream_mode = stream_enabled();
        hparams &hp = m.hp;

        if (const MetaValue *cfg = f.get("mistral_contrastive.config_json");
            cfg && !cfg->s.empty())
        {
            const std::string &js = cfg->s;
            hp.eos_token_id = (int)json_num(js, "eos_token_id", hp.eos_token_id);
            hp.text_heads =
                (int)json_num(js, "text_num_attention_heads", hp.text_heads);
            hp.text_head_dim =
                (int)json_num(js, "text_head_dim", hp.text_head_dim);
            hp.text_eps = (float)json_num(js, "text_norm_eps", hp.text_eps);
            hp.text_rope_theta =
                (float)json_num(js, "text_rope_theta", hp.text_rope_theta);
            hp.vision_heads =
                (int)json_num(js, "vision_num_attention_heads", hp.vision_heads);
            hp.vision_head_dim =
                (int)json_num(js, "vision_head_dim", hp.vision_head_dim);
            hp.vision_eps = (float)json_num(js, "vision_norm_eps", hp.vision_eps);
            hp.vision_rope_theta =
                (float)json_num(js, "vision_rope_theta", hp.vision_rope_theta);
            hp.temporal_heads = (int)json_num(js, "temporal_num_attention_heads",
                                              hp.temporal_heads);
            hp.temporal_rope_theta =
                (float)json_num(js, "temporal_rope_theta", hp.temporal_rope_theta);
        }

        const TensorInfo *te = f.find("text_model.embed_tokens.weight");
        if (!te || te->shape.size() != 2)
            throw std::runtime_error("clipstral: missing text_model.embed_tokens");
        hp.text_dim = (int)te->shape[0];
        hp.text_vocab = (int)te->shape[1];

        const TensorInfo *tp = f.find("text_model.text_projection.weight");
        if (!tp || tp->shape.size() != 2)
            throw std::runtime_error("clipstral: missing text_projection");
        hp.projection_dim = (int)tp->shape[1];

        hp.text_layers = 0;
        while (f.find("text_model.layers." + std::to_string(hp.text_layers) + ".input_layernorm.weight"))
            ++hp.text_layers;
        if (hp.text_layers <= 0)
            throw std::runtime_error("clipstral: no text layers found");
        const TensorInfo *tg = f.find("text_model.layers.0.mlp.gate_proj.weight");
        if (!tg || tg->shape.size() != 2)
            throw std::runtime_error("clipstral: missing text mlp gate_proj");
        hp.text_ff = (int)tg->shape[1];
        hp.text_head_dim = hp.text_dim / hp.text_heads;

        const TensorInfo *pc = f.find("vision_model.patch_conv.weight");
        m.has_vision = pc != nullptr;
        hp.vision_layers = 0;
        hp.temporal_layers = 0;
        if (m.has_vision)
        {
            if (pc->shape.size() != 4)
                throw std::runtime_error("clipstral: bad vision patch_conv shape");
            hp.patch_size = (int)pc->shape[0];
            hp.num_channels = (int)pc->shape[2];
            hp.vision_dim = (int)pc->shape[3];

            while (f.find("vision_model.layers." + std::to_string(hp.vision_layers) + ".input_layernorm.weight"))
                ++hp.vision_layers;
            if (hp.vision_layers <= 0)
                throw std::runtime_error("clipstral: no vision layers found");
            const TensorInfo *vg = f.find("vision_model.layers.0.mlp.gate_proj.weight");
            if (!vg || vg->shape.size() != 2)
                throw std::runtime_error("clipstral: missing vision mlp gate_proj");
            hp.vision_ff = (int)vg->shape[1];
            hp.vision_head_dim = hp.vision_dim / hp.vision_heads;

            const TensorInfo *pm = f.find("vision_model.patch_merger.merging_layer.weight");
            if (!pm || pm->shape.size() != 2)
                throw std::runtime_error("clipstral: missing patch_merger");
            const int merge_sq = (int)pm->shape[0] / hp.vision_dim;
            hp.spatial_merge = (int)std::lround(std::sqrt((double)merge_sq));
            hp.ln_pre = f.find("vision_model.ln_pre.weight") != nullptr;

            while (f.find("temporal_encoder.blocks." + std::to_string(hp.temporal_layers) + ".norm1.weight"))
                ++hp.temporal_layers;
            if (hp.temporal_layers > 0)
            {
                const TensorInfo *tc = f.find("temporal_encoder.blocks.0.mlp.c_fc.weight");
                if (!tc || tc->shape.size() != 2)
                    throw std::runtime_error("clipstral: missing temporal c_fc");
                hp.temporal_ff = (int)tc->shape[1];
                hp.temporal_head_dim = hp.vision_dim / hp.temporal_heads;
            }
        }

        if (f.find("logit_scale"))
        {
            const std::vector<float> ls = load_f32_host(f, "logit_scale", 1);
            m.logit_scale = ls[0];
        }

        auto f32_d = [&](const std::string &name, size_t cnt) -> const float * {
            return load_f32_dev(f, name, cnt, m.vram_bytes);
        };
        auto track_mat = [&](const std::string &name, int ni, int no,
                             size_t &max_b, size_t &max_e) -> mat {
            mat w = load_mat(f, name, ni, no, m.stream_mode, m.vram_bytes, m.host_bytes);
            if (w.bytes > max_b)
                max_b = w.bytes;
            const size_t el = (size_t)ni * no;
            if (w.type != 0 && w.type != 1 && el > max_e)
                max_e = el;
            return w;
        };
        auto load_stack = [&](const char *prefix, int n_lay, int dim, int ff,
                              size_t &max_b, size_t &max_e) -> std::vector<trans_layer> {
            std::vector<trans_layer> out(n_lay);
            for (int l = 0; l < n_lay; ++l)
            {
                const std::string p = std::string(prefix) + std::to_string(l) + ".";
                trans_layer &lay = out[l];
                lay.attn_norm = f32_d(p + "input_layernorm.weight", dim);
                lay.ffn_norm = f32_d(p + "post_attention_layernorm.weight", dim);
                lay.wq = track_mat(p + "self_attn.q_proj.weight", dim, dim, max_b, max_e);
                lay.wk = track_mat(p + "self_attn.k_proj.weight", dim, dim, max_b, max_e);
                lay.wv = track_mat(p + "self_attn.v_proj.weight", dim, dim, max_b, max_e);
                lay.wo = track_mat(p + "self_attn.o_proj.weight", dim, dim, max_b, max_e);
                lay.gate = track_mat(p + "mlp.gate_proj.weight", dim, ff, max_b, max_e);
                lay.up = track_mat(p + "mlp.up_proj.weight", dim, ff, max_b, max_e);
                lay.down = track_mat(p + "mlp.down_proj.weight", ff, dim, max_b, max_e);
            }
            return out;
        };

        m.text_embed = load_mat(f, "text_model.embed_tokens.weight",
                                hp.text_dim, hp.text_vocab, true,
                                m.vram_bytes, m.host_bytes);
        m.text_layers = load_stack("text_model.layers.", hp.text_layers,
                                   hp.text_dim, hp.text_ff,
                                   m.max_text_bytes, m.max_text_elems);
        m.text_norm = f32_d("text_model.norm.weight", hp.text_dim);
        m.text_proj = track_mat("text_model.text_projection.weight",
                                hp.text_dim, hp.projection_dim,
                                m.max_text_bytes, m.max_text_elems);

        if (m.has_vision)
        {
            const size_t pc_cnt = (size_t)hp.vision_dim * hp.num_channels * hp.patch_size * hp.patch_size;
            m.patch_conv = f32_d("vision_model.patch_conv.weight", pc_cnt);
            if (hp.ln_pre)
                m.vision_ln_pre = f32_d("vision_model.ln_pre.weight", hp.vision_dim);

            m.vision_layers = load_stack("vision_model.layers.", hp.vision_layers,
                                         hp.vision_dim, hp.vision_ff,
                                         m.max_vis_bytes, m.max_vis_elems);
            m.vision_pre_mm_norm = f32_d("vision_model.pre_mm_projector_norm.weight", hp.vision_dim);
            m.patch_merger = track_mat("vision_model.patch_merger.merging_layer.weight",
                                       hp.vision_dim * hp.spatial_merge * hp.spatial_merge,
                                       hp.vision_dim, m.max_vis_bytes, m.max_vis_elems);
            m.vision_contrastive_norm = f32_d("vision_model.contrastive_pre_norm.weight", hp.vision_dim);
            m.visual_proj = track_mat("vision_model.visual_projection.weight",
                                      hp.vision_dim, hp.projection_dim,
                                      m.max_vis_bytes, m.max_vis_elems);
        }

        if (hp.temporal_layers > 0)
        {
            m.temporal_blocks.resize(hp.temporal_layers);
            for (int l = 0; l < hp.temporal_layers; ++l)
            {
                const std::string p = "temporal_encoder.blocks." + std::to_string(l) + ".";
                temporal_block &b = m.temporal_blocks[l];
                b.norm1_w = f32_d(p + "norm1.weight", hp.vision_dim);
                b.norm1_b = f32_d(p + "norm1.bias", hp.vision_dim);
                b.norm2_w = f32_d(p + "norm2.weight", hp.vision_dim);
                b.norm2_b = f32_d(p + "norm2.bias", hp.vision_dim);
                b.wq = track_mat(p + "q_proj.weight", hp.vision_dim, hp.vision_dim, m.max_vis_bytes, m.max_vis_elems);
                b.bq = f32_d(p + "q_proj.bias", hp.vision_dim);
                b.wk = track_mat(p + "k_proj.weight", hp.vision_dim, hp.vision_dim, m.max_vis_bytes, m.max_vis_elems);
                b.bk = f32_d(p + "k_proj.bias", hp.vision_dim);
                b.wv = track_mat(p + "v_proj.weight", hp.vision_dim, hp.vision_dim, m.max_vis_bytes, m.max_vis_elems);
                b.bv = f32_d(p + "v_proj.bias", hp.vision_dim);
                b.wo = track_mat(p + "out_proj.weight", hp.vision_dim, hp.vision_dim, m.max_vis_bytes, m.max_vis_elems);
                b.bo = f32_d(p + "out_proj.bias", hp.vision_dim);
                b.c_fc = track_mat(p + "mlp.c_fc.weight", hp.vision_dim, hp.temporal_ff, m.max_vis_bytes, m.max_vis_elems);
                b.c_fc_b = f32_d(p + "mlp.c_fc.bias", hp.temporal_ff);
                b.c_proj = track_mat(p + "mlp.c_proj.weight", hp.temporal_ff, hp.vision_dim, m.max_vis_bytes, m.max_vis_elems);
                b.c_proj_b = f32_d(p + "mlp.c_proj.bias", hp.vision_dim);
            }
            m.temporal_norm_w = f32_d("temporal_encoder.norm.weight", hp.vision_dim);
            m.temporal_norm_b = f32_d("temporal_encoder.norm.bias", hp.vision_dim);
        }

        return m;
    }

    il fn linear(const mat &w, state &s, const float *x, float *y, int n_tok,
                 cudaStream_t stream, const float *bias = nullptr,
                 bool x16_ready = false) -> void
    {
        blas_on(stream);
        const void *src = w.data;
        if (w.host_only)
        {
            u8 *raw = s.w_raw.ensure(w.bytes);
            cuda_ok(cudaMemcpyAsync(raw, w.data, w.bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "clipstral weight h2d");
            src = raw;
        }
        const float one = 1.0f;
        const float zero = 0.0f;
        if (w.type == 0)
        {
            if (cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, w.n_out, n_tok,
                            w.n_in, &one, static_cast<const float *>(src), w.n_in,
                            x, w.n_in, &zero, y, w.n_out) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("clipstral cublasSgemm");
        }
        else
        {
            const void *wptr = src;
            const size_t w_elems = (size_t)w.n_out * w.n_in;
            if (w.type != 1)
            {
                u16 *wb = s.w16.ensure(w_elems);
                if (w.type == 30)
                    clipstral_bf16_to_f16(static_cast<const u16 *>(src), wb,
                                          w_elems, stream);
                else if (iq_supported(w.type) && (w.n_in % 256 == 0))
                    iq_dequant_f16(w.type, src, (i64)w_elems, wb, stream);
                else if (dequant_bf16_supported(w.type))
                    dequant_f16(w.type, src, 0, w.n_out, w.n_in, wb, stream);
                else
                    throw std::runtime_error("clipstral: unsupported linear type " + std::to_string(w.type));
                wptr = wb;
            }
            u16 *xb = s.x16.ensure((size_t)n_tok * w.n_in);
            if (!x16_ready)
                ink_to_f16(x, xb, (size_t)n_tok * w.n_in, stream);
            if (cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, w.n_out, n_tok,
                             w.n_in, &one, wptr, CUDA_R_16F, w.n_in, xb, CUDA_R_16F,
                             w.n_in, &zero, y, CUDA_R_32F, w.n_out,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("clipstral cublasGemmEx");
        }
        if (bias)
            clipstral_add_bias(y, bias, w.n_out, n_tok, stream);
    }

    il fn embed_text(const model &m, state &s, const std::vector<i32> &ids,
                     cudaStream_t stream) -> std::vector<float>
    {
        const hparams &hp = m.hp;
        const int n_tok = (int)ids.size();
        if (n_tok <= 0)
            throw std::runtime_error("clipstral: empty token sequence");
        int eos_idx = -1;
        for (int i = 0; i < n_tok; ++i)
        {
            if (ids[i] < 0 || ids[i] >= hp.text_vocab)
                throw std::runtime_error("clipstral: token id out of range");
            if (eos_idx < 0 && ids[i] == hp.eos_token_id)
                eos_idx = i;
        }
        if (eos_idx < 0)
            eos_idx = n_tok - 1;

        const int d = hp.text_dim;
        const int ff = hp.text_ff;
        const size_t rb = row_bytes_of(m.text_embed.type, d);
        i32 *tok_d = s.tok.ensure(n_tok);
        const void *emb_table = m.text_embed.data;
        if (m.text_embed.host_only)
        {
            s.emb_host.resize((size_t)n_tok * rb);
            s.seq_ids.resize(n_tok);
            const u8 *base = static_cast<const u8 *>(m.text_embed.data);
            for (int i = 0; i < n_tok; ++i)
            {
                std::memcpy(s.emb_host.data() + (size_t)i * rb,
                            base + (size_t)ids[i] * rb, rb);
                s.seq_ids[i] = i;
            }
            u8 *raw = s.emb_raw.ensure(s.emb_host.size());
            cuda_ok(cudaMemcpyAsync(raw, s.emb_host.data(), s.emb_host.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "clipstral emb h2d");
            cuda_ok(cudaMemcpyAsync(tok_d, s.seq_ids.data(),
                                    (size_t)n_tok * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "clipstral tok h2d");
            emb_table = raw;
        }
        else
            cuda_ok(cudaMemcpyAsync(tok_d, ids.data(), (size_t)n_tok * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "clipstral tok h2d");

        if (m.stream_mode && m.max_text_bytes)
            s.w_raw.ensure(m.max_text_bytes);
        if (m.max_text_elems)
            s.w16.ensure(m.max_text_elems);
        s.x16.ensure((size_t)n_tok * (ff > d ? ff : d));

        float *x = s.x.ensure((size_t)n_tok * d);
        float *norm = s.norm.ensure((size_t)n_tok * d);
        float *q = s.q.ensure((size_t)n_tok * d);
        float *k = s.k.ensure((size_t)n_tok * d);
        float *v = s.v.ensure((size_t)n_tok * d);
        float *attn = s.attn.ensure((size_t)n_tok * d);
        float *delta = s.delta.ensure((size_t)n_tok * d);
        float *fg = s.ffn_g.ensure((size_t)n_tok * ff);
        float *fu = s.ffn_u.ensure((size_t)n_tok * ff);
        float *fh = s.ffn_h.ensure((size_t)n_tok * ff);

        if (m.text_embed.type == 0 || m.text_embed.type == 1)
            lfm2_embed_rows(m.text_embed.type, emb_table, rb, tok_d, n_tok,
                            d, x, stream);
        else if (embed_type_supported(m.text_embed.type))
            iq_embed_rows(m.text_embed.type, emb_table, rb, tok_d, n_tok, d,
                          x, stream);
        else
            throw std::runtime_error("clipstral: unsupported embed table type " + std::to_string(m.text_embed.type));

        for (int l = 0; l < hp.text_layers; ++l)
        {
            const trans_layer &lay = m.text_layers[l];
            ink_rms_norm(x, lay.attn_norm, norm, d, n_tok, d, d, hp.text_eps,
                         stream);
            linear(lay.wq, s, norm, q, n_tok, stream, nullptr, false);
            linear(lay.wk, s, norm, k, n_tok, stream, nullptr, lay.wq.type != 0);
            linear(lay.wv, s, norm, v, n_tok, stream, nullptr, lay.wq.type != 0);
            clipstral_rope_1d(q, k, n_tok, hp.text_heads, hp.text_head_dim,
                              hp.text_rope_theta, stream);
            clipstral_sdpa(q, k, v, attn, n_tok, hp.text_heads, hp.text_head_dim,
                           true, stream);
            linear(lay.wo, s, attn, delta, n_tok, stream);
            lfm2_add(x, delta, (size_t)n_tok * d, stream);

            ink_rms_norm(x, lay.ffn_norm, norm, d, n_tok, d, d, hp.text_eps,
                         stream);
            linear(lay.gate, s, norm, fg, n_tok, stream, nullptr, false);
            linear(lay.up, s, norm, fu, n_tok, stream, nullptr, lay.gate.type != 0);
            lfm2_silu_mul(fg, fu, fh, (size_t)n_tok * ff, stream);
            linear(lay.down, s, fh, delta, n_tok, stream);
            lfm2_add(x, delta, (size_t)n_tok * d, stream);
        }

        ink_rms_norm(x, m.text_norm, norm, d, n_tok, d, d, hp.text_eps, stream);
        float *emb = s.emb.ensure(hp.projection_dim);
        linear(m.text_proj, s, norm + (size_t)eos_idx * d, emb, 1, stream);
        clipstral_l2_normalize(emb, hp.projection_dim, stream);

        std::vector<float> out(hp.projection_dim);
        cuda_ok(cudaMemcpyAsync(out.data(), emb,
                                (size_t)hp.projection_dim * sizeof(float),
                                cudaMemcpyDeviceToHost, stream),
                "clipstral text d2h");
        cuda_ok(cudaStreamSynchronize(stream), "clipstral text sync");
        if (m.stream_mode)
            s.trim_scratch(0);
        return out;
    }

    il fn encode_frame_patches(const model &m, state &s, const float *img_dev,
                               int h, int w, float *merged_dst,
                               cudaStream_t stream) -> std::pair<int, int>
    {
        const hparams &hp = m.hp;
        const int unit = hp.patch_size * hp.spatial_merge;
        if (h <= 0 || w <= 0 || h % unit != 0 || w % unit != 0)
            throw std::runtime_error("clipstral: image size must be multiple of " + std::to_string(unit));
        const int gh = h / hp.patch_size;
        const int gw = w / hp.patch_size;
        const int n_p = gh * gw;
        const int pdim = hp.num_channels * hp.patch_size * hp.patch_size;
        const int d = hp.vision_dim;
        const int ff = hp.vision_ff;

        if (m.stream_mode && m.max_vis_bytes)
            s.w_raw.ensure(m.max_vis_bytes);
        if (m.max_vis_elems)
            s.w16.ensure(m.max_vis_elems);
        s.x16.ensure((size_t)n_p * (ff > d ? ff : d));

        float *patches = s.patches.ensure((size_t)n_p * pdim);
        float *x = s.x.ensure((size_t)n_p * d);
        float *norm = s.norm.ensure((size_t)n_p * d);
        float *q = s.q.ensure((size_t)n_p * d);
        float *k = s.k.ensure((size_t)n_p * d);
        float *v = s.v.ensure((size_t)n_p * d);
        float *attn = s.attn.ensure((size_t)n_p * d);
        float *delta = s.delta.ensure((size_t)n_p * d);
        float *fg = s.ffn_g.ensure((size_t)n_p * ff);
        float *fu = s.ffn_u.ensure((size_t)n_p * ff);
        float *fh = s.ffn_h.ensure((size_t)n_p * ff);

        clipstral_patch_im2col(img_dev, patches, h, w, hp.patch_size, stream);
        blas_on(stream);
        const float one = 1.0f;
        const float zero = 0.0f;
        if (cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, d, n_p, pdim, &one,
                        m.patch_conv, pdim, patches, pdim, &zero, x, d) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("clipstral patch_conv sgemm");

        if (m.vision_ln_pre)
        {
            ink_rms_norm(x, m.vision_ln_pre, norm, d, n_p, d, d, hp.vision_eps,
                         stream);
            cuda_ok(cudaMemcpyAsync(x, norm, (size_t)n_p * d * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream),
                    "clipstral ln_pre copy");
        }

        for (int l = 0; l < hp.vision_layers; ++l)
        {
            const trans_layer &lay = m.vision_layers[l];
            ink_rms_norm(x, lay.attn_norm, norm, d, n_p, d, d, hp.vision_eps,
                         stream);
            linear(lay.wq, s, norm, q, n_p, stream, nullptr, false);
            linear(lay.wk, s, norm, k, n_p, stream, nullptr, lay.wq.type != 0);
            linear(lay.wv, s, norm, v, n_p, stream, nullptr, lay.wq.type != 0);
            clipstral_rope_2d(q, k, gh, gw, hp.vision_heads, hp.vision_head_dim,
                              hp.vision_rope_theta, stream);
            clipstral_sdpa(q, k, v, attn, n_p, hp.vision_heads, hp.vision_head_dim,
                           false, stream);
            linear(lay.wo, s, attn, delta, n_p, stream);
            lfm2_add(x, delta, (size_t)n_p * d, stream);

            ink_rms_norm(x, lay.ffn_norm, norm, d, n_p, d, d, hp.vision_eps,
                         stream);
            linear(lay.gate, s, norm, fg, n_p, stream, nullptr, false);
            linear(lay.up, s, norm, fu, n_p, stream, nullptr, lay.gate.type != 0);
            lfm2_silu_mul(fg, fu, fh, (size_t)n_p * ff, stream);
            linear(lay.down, s, fh, delta, n_p, stream);
            lfm2_add(x, delta, (size_t)n_p * d, stream);
        }

        ink_rms_norm(x, m.vision_pre_mm_norm, norm, d, n_p, d, d, hp.vision_eps,
                     stream);
        const int mh = gh / hp.spatial_merge;
        const int mw = gw / hp.spatial_merge;
        const int n_m = mh * mw;
        float *min_buf = s.merged_in.ensure((size_t)n_p * d);
        clipstral_patch_merge_unfold(norm, min_buf, gh, gw, d, hp.spatial_merge,
                                     stream);
        linear(m.patch_merger, s, min_buf, merged_dst, n_m, stream);
        return {mh, mw};
    }

    il fn embed_image(const model &m, state &s, const float *host_rgb, int h, int w,
                      cudaStream_t stream) -> std::vector<float>
    {
        if (!m.has_vision)
            throw std::runtime_error("clipstral: checkpoint is text-only (no vision encoder)");
        const hparams &hp = m.hp;
        const size_t n_pix = (size_t)hp.num_channels * h * w;
        float *img_d = s.img.ensure(n_pix);
        cuda_ok(cudaMemcpyAsync(img_d, host_rgb, n_pix * sizeof(float),
                                cudaMemcpyHostToDevice, stream),
                "clipstral img h2d");

        const int mh = (h / hp.patch_size) / hp.spatial_merge;
        const int mw = (w / hp.patch_size) / hp.spatial_merge;
        const int n_m = mh * mw;
        const int d = hp.vision_dim;
        float *merged = s.merged_out.ensure((size_t)n_m * d);
        encode_frame_patches(m, s, img_d, h, w, merged, stream);

        float *norm = s.norm.ensure((size_t)n_m * d);
        ink_rms_norm(merged, m.vision_contrastive_norm, norm, d, n_m, d, d,
                     hp.vision_eps, stream);
        float *pooled = s.pooled.ensure(d);
        clipstral_amax_pool(norm, pooled, n_m, d, stream);
        float *emb = s.emb.ensure(hp.projection_dim);
        linear(m.visual_proj, s, pooled, emb, 1, stream);
        clipstral_l2_normalize(emb, hp.projection_dim, stream);

        std::vector<float> out(hp.projection_dim);
        cuda_ok(cudaMemcpyAsync(out.data(), emb,
                                (size_t)hp.projection_dim * sizeof(float),
                                cudaMemcpyDeviceToHost, stream),
                "clipstral img d2h");
        cuda_ok(cudaStreamSynchronize(stream), "clipstral img sync");
        if (m.stream_mode)
            s.trim_scratch(0);
        return out;
    }

    il fn embed_video(const model &m, state &s, const float *host_frames,
                      int n_frames, int h, int w, cudaStream_t stream)
        -> std::vector<float>
    {
        const hparams &hp = m.hp;
        if (!m.has_vision || hp.temporal_layers <= 0)
            throw std::runtime_error("clipstral: checkpoint has no temporal encoder");
        if (n_frames <= 0)
            throw std::runtime_error("clipstral: video needs at least 1 frame");

        const int unit = hp.patch_size * hp.spatial_merge;
        if (h <= 0 || w <= 0 || h % unit != 0 || w % unit != 0)
            throw std::runtime_error("clipstral: frame size must be multiple of " + std::to_string(unit));
        const int mh = (h / hp.patch_size) / hp.spatial_merge;
        const int mw = (w / hp.patch_size) / hp.spatial_merge;
        const int l_tok = mh * mw;
        const int d = hp.vision_dim;
        const size_t frame_elems = (size_t)hp.num_channels * h * w;

        float *img_d = s.img.ensure(frame_elems);
        float *seq = s.vid_seq.ensure((size_t)n_frames * l_tok * d);
        for (int f = 0; f < n_frames; ++f)
        {
            cuda_ok(cudaMemcpyAsync(img_d, host_frames + (size_t)f * frame_elems,
                                    frame_elems * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "clipstral frame h2d");
            encode_frame_patches(m, s, img_d, h, w,
                                 seq + (size_t)f * l_tok * d, stream);
        }

        const int n_vid = n_frames * l_tok;
        const int ff = hp.temporal_ff;
        float *norm = s.norm.ensure((size_t)n_vid * d);
        float *q = s.q.ensure((size_t)n_vid * d);
        float *k = s.k.ensure((size_t)n_vid * d);
        float *v = s.v.ensure((size_t)n_vid * d);
        float *attn = s.attn.ensure((size_t)n_vid * d);
        float *delta = s.delta.ensure((size_t)n_vid * d);
        float *fh = s.ffn_h.ensure((size_t)n_vid * ff);

        for (int l = 0; l < hp.temporal_layers; ++l)
        {
            const temporal_block &b = m.temporal_blocks[l];
            clipstral_layernorm(seq, b.norm1_w, b.norm1_b, norm, d, n_vid,
                                hp.temporal_eps, stream);
            linear(b.wq, s, norm, q, n_vid, stream, b.bq, false);
            linear(b.wk, s, norm, k, n_vid, stream, b.bk, b.wq.type != 0);
            linear(b.wv, s, norm, v, n_vid, stream, b.bv, b.wq.type != 0);
            clipstral_rope_3d(q, k, n_frames, mh, mw, hp.temporal_heads,
                              hp.temporal_head_dim, hp.temporal_rope_theta, stream);
            clipstral_sdpa(q, k, v, attn, n_vid, hp.temporal_heads,
                           hp.temporal_head_dim, false, stream);
            linear(b.wo, s, attn, delta, n_vid, stream, b.bo);
            lfm2_add(seq, delta, (size_t)n_vid * d, stream);

            clipstral_layernorm(seq, b.norm2_w, b.norm2_b, norm, d, n_vid,
                                hp.temporal_eps, stream);
            linear(b.c_fc, s, norm, fh, n_vid, stream, b.c_fc_b);
            clipstral_gelu(fh, (size_t)n_vid * ff, stream);
            linear(b.c_proj, s, fh, delta, n_vid, stream, b.c_proj_b);
            lfm2_add(seq, delta, (size_t)n_vid * d, stream);
        }

        clipstral_layernorm(seq, m.temporal_norm_w, m.temporal_norm_b, norm, d,
                            n_vid, hp.temporal_eps, stream);
        ink_rms_norm(norm, m.vision_contrastive_norm, seq, d, n_vid, d, d,
                     hp.vision_eps, stream);
        float *pooled = s.pooled.ensure(d);
        clipstral_amax_pool(seq, pooled, n_vid, d, stream);
        float *emb = s.emb.ensure(hp.projection_dim);
        linear(m.visual_proj, s, pooled, emb, 1, stream);
        clipstral_l2_normalize(emb, hp.projection_dim, stream);

        std::vector<float> out(hp.projection_dim);
        cuda_ok(cudaMemcpyAsync(out.data(), emb,
                                (size_t)hp.projection_dim * sizeof(float),
                                cudaMemcpyDeviceToHost, stream),
                "clipstral vid d2h");
        cuda_ok(cudaStreamSynchronize(stream), "clipstral vid sync");

        if (m.stream_mode)
            s.trim_scratch(0);
        else
        {
            cx size_t trim_cap = 16u << 20;
            s.norm.trim(trim_cap);
            s.q.trim(trim_cap);
            s.k.trim(trim_cap);
            s.v.trim(trim_cap);
            s.attn.trim(trim_cap);
            s.delta.trim(trim_cap);
            s.ffn_h.trim(trim_cap);
            s.vid_seq.trim(trim_cap);
        }
        return out;
    }

    il fn read_f32_file(const std::string &path, size_t expected_floats)
        -> std::vector<float>
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("clipstral: cannot open " + path);
        const std::streamsize sz = in.tellg();
        const size_t need_bytes = expected_floats * sizeof(float);
        if (sz < 0 || (size_t)sz != need_bytes)
            throw std::runtime_error("clipstral: unexpected byte size in " + path);
        in.seekg(0);
        std::vector<float> buf(expected_floats);
        if (!in.read(reinterpret_cast<char *>(buf.data()),
                     static_cast<std::streamsize>(need_bytes)))
            throw std::runtime_error("clipstral: read failed on " + path);
        return buf;
    }

    il fn emit_vec(const std::vector<float> &vec) -> void
    {
        std::printf("VEC");
        for (float v : vec)
            std::printf(" %.7g", v);
        std::printf("\n");
        std::fflush(stdout);
    }

    il fn parse_ids_csv(const std::string &s) -> std::vector<i32>
    {
        std::vector<i32> ids;
        size_t p = 0;
        while (p < s.size())
        {
            while (p < s.size() && (s[p] == ' ' || s[p] == ',' || s[p] == '\t'))
                ++p;
            if (p >= s.size())
                break;
            size_t q = p;
            while (q < s.size() && s[q] != ',' && s[q] != ' ' && s[q] != '\t')
                ++q;
            ids.push_back((i32)std::stol(s.substr(p, q - p)));
            p = q + 1;
        }
        return ids;
    }

    il fn run(const GgufFile &file, const options &o) -> int
    {
        const auto t0 = steady::now();
        model m = load_model(file);
        state s;
        cudaStream_t stream = nullptr;
        cuda_ok(cudaStreamCreate(&stream), "clipstral stream");

        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        std::fprintf(
            o.serve ? stderr : stdout,
            "loaded clipstral %s: text %dL/%dd, vision %dL/%dd, temporal %dL, "
            "dim %d, vram %.1f MiB, host %.1f MiB, stream=%d, %.2f s; %.0f MiB free\n",
            o.model.c_str(), m.hp.text_layers, m.hp.text_dim, m.hp.vision_layers,
            m.hp.vision_dim, m.hp.temporal_layers, m.hp.projection_dim,
            m.vram_bytes / 1048576.0, m.host_bytes / 1048576.0,
            m.stream_mode ? 1 : 0, seconds(t0, steady::now()), free_b / 1048576.0);
        std::fflush(o.serve ? stderr : stdout);

        if (!o.serve)
        {
            std::vector<i32> ids = o.tokens;
            if (ids.empty())
                ids = {1, 2};
            const auto ts = steady::now();
            const std::vector<float> vec = embed_text(m, s, ids, stream);
            double sq = 0.0;
            for (float v : vec)
                sq += (double)v * v;
            std::printf("embed_text %zu tokens in %.1f ms, norm=%.6f, first4=[%.5f "
                        "%.5f %.5f %.5f]\n",
                        ids.size(), seconds(ts, steady::now()) * 1000.0,
                        std::sqrt(sq), vec[0], vec[1], vec[2], vec[3]);
            cudaStreamDestroy(stream);
            return 0;
        }

        std::printf(
            "INFO engine=litor-engine arch=mistral_contrastive dim=%d "
            "logit_scale=%.6f vision=%d temporal=%d stream=%d weights_mib=%zu "
            "host_mib=%zu vram_free_mib=%zu\n",
            m.hp.projection_dim, m.logit_scale, m.has_vision ? 1 : 0,
            m.hp.temporal_layers > 0 ? 1 : 0, m.stream_mode ? 1 : 0,
            m.vram_bytes >> 20, m.host_bytes >> 20, free_b >> 20);
        std::printf("READY %d embed\n", m.hp.projection_dim);
        std::fflush(stdout);

        for (std::string line; std::getline(std::cin, line);)
        {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
                line.pop_back();
            if (line.empty())
                continue;
            if (line == "QUIT")
                break;
            if (line == "PING")
            {
                std::printf("PONG\n");
                std::fflush(stdout);
                continue;
            }
            try
            {
                if (line.rfind("EMBED_TEXT ", 0) == 0)
                {
                    const std::vector<i32> ids = parse_ids_csv(line.substr(11));
                    const std::vector<float> vec = embed_text(m, s, ids, stream);
                    emit_vec(vec);
                }
                else if (line.rfind("EMBED_IMG ", 0) == 0)
                {
                    std::istringstream iss(line.substr(10));
                    int h = 0, w = 0;
                    iss >> h >> w;
                    if (h <= 0 || w <= 0 || h > 4096 || w > 4096)
                        throw std::runtime_error("clipstral: invalid image shape");
                    std::string path;
                    std::getline(iss, path);
                    while (!path.empty() && path.front() == ' ')
                        path.erase(path.begin());
                    const std::vector<float> rgb =
                        read_f32_file(path, (size_t)m.hp.num_channels * h * w);
                    const std::vector<float> vec =
                        embed_image(m, s, rgb.data(), h, w, stream);
                    emit_vec(vec);
                }
                else if (line.rfind("EMBED_VID ", 0) == 0)
                {
                    std::istringstream iss(line.substr(10));
                    int nf = 0, h = 0, w = 0;
                    iss >> nf >> h >> w;
                    if (nf <= 0 || nf > 256 || h <= 0 || w <= 0 || h > 4096 || w > 4096)
                        throw std::runtime_error("clipstral: invalid video shape");
                    std::string path;
                    std::getline(iss, path);
                    while (!path.empty() && path.front() == ' ')
                        path.erase(path.begin());
                    const std::vector<float> frames = read_f32_file(
                        path, (size_t)nf * m.hp.num_channels * h * w);
                    const std::vector<float> vec =
                        embed_video(m, s, frames.data(), nf, h, w, stream);
                    emit_vec(vec);
                }
                else
                {
                    std::printf("ERR unknown command\n");
                    std::fflush(stdout);
                }
            }
            catch (const std::exception &ex)
            {
                std::printf("ERR %s\n", ex.what());
                std::fflush(stdout);
            }
        }

        cudaStreamDestroy(stream);
        return 0;
    }

}
