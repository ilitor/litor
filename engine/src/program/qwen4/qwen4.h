#pragma once

#include "../inkling/serve.h"
#include "expert_cache.h"
#include "ple_reader.h"

#include "litor/core/graph.hpp"
#include "litor/kernels/dense.hpp"
#include "litor/kernels/dequant_bf16.hpp"
#include "litor/kernels/iq_kernels.hpp"
#include "litor/kernels/native_mmvq.hpp"
#include "litor/kernels/qwen35.h"
#include "litor/kernels/qwen4.h"
#include "litor/kernels/sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace qwen4
{
    using namespace litor;
    using namespace litor::kernels;

    il cx int max_spec_win = 8;

    struct hparams
    {
        int n_layer_all = 0;
        int n_layer = 0;
        int n_nextn = 0;
        int n_embd = 0;
        int n_vocab = 0;
        int n_ctx_train = 1048576;

        int hc = 4;
        int hc_lr = 256;

        int n_head = 16;
        int n_head_kv = 2;
        int head_dim = 256;
        int n_rot = 64;
        float eps = 1e-6f;
        float rope_base = 10000000.0f;

        int ssm_conv_k = 4;
        int ssm_state = 128;
        int ssm_k_heads = 16;
        int ssm_v_heads = 32;
        int ssm_inner = 4096;

        int idx_heads = 4;
        int idx_dim = 128;
        int idx_top_k = 2048;
        int idx_pool = 4;

        int n_expert = 256;
        int n_used = 8;
        int n_used_train = 8;
        int alpha_mode = 0;
        float global_alpha = 1.0f;
        int n_ff_exp = 512;
        int n_ff_shexp = 512;

        int ple_layer = -1;
        ple_consts ple;

        i32 eos_id = 248046;
        i32 pad_id = 248044;

        std::vector<u8> is_recr;
        std::vector<int> compress_ratio;
        std::vector<int> attn_slot;
        std::vector<int> gdn_slot;
        int n_attn_layers = 0;
        int n_gdn_layers = 0;
        bool has_dense_attn = false;

        fn hc_dim() const -> int { return hc * n_embd; }
        fn q_dim() const -> int { return n_head * head_dim; }
        fn kv_dim() const -> int { return n_head_kv * head_dim; }
        fn ple_dim() const -> int { return ple.n_heads * ple.head_dim; }
        fn conv_dim() const -> int
        {
            return (2 * ssm_k_heads + ssm_v_heads) * ssm_state;
        }
        fn max_sel() const -> int { return idx_top_k + idx_pool - 1; }
    };

    struct mat_t
    {
        int type = 0;
        int n_in = 0;
        int n_out = 0;
        const void *data = nullptr;
        const void *bf16_data = nullptr;
        const void *p_qs = nullptr;
        const void *p_d = nullptr;
        size_t bytes = 0;
    };

    struct hc_weights
    {
        const float *norm = nullptr;
        mat_t down_inj;
        mat_t down;
        mat_t inj;
        mat_t up;
    };

    struct layer_t
    {
        bool recurrent = false;
        bool has_ple = false;
        int compress_ratio = 0;
        int attn_idx = -1;
        int gdn_idx = -1;

        hc_weights hc_attn;
        hc_weights hc_ffn;

        mat_t wqkv_z;
        mat_t wqkv;
        mat_t wqkv_gate;
        mat_t ba_cat;
        mat_t w_beta;
        mat_t w_alpha;
        const float *conv_w = nullptr;
        const float *ssm_a = nullptr;
        const float *dt_bias = nullptr;
        const float *ssm_norm = nullptr;
        mat_t ssm_out;

        mat_t wq;
        mat_t wk;
        mat_t wv;
        mat_t wo;
        const float *q_norm = nullptr;
        const float *k_norm = nullptr;
        mat_t idx_q;
        mat_t idx_k;
        const float *idx_qn = nullptr;
        const float *idx_kn = nullptr;

        mat_t ple_key;
        mat_t ple_val;
        const float *ple_norm_k = nullptr;
        const float *ple_norm_q = nullptr;
        const float *ple_norm_c = nullptr;
        const float *ple_conv_f32 = nullptr;

        const float *router_w = nullptr;
        const float *shexp_gate_w = nullptr;
        mat_t shexp_gate;
        mat_t shexp_up;
        mat_t shexp_down;
    };

    struct mtp_t
    {
        bool on = false;
        const float *enorm = nullptr;
        const float *hnorm = nullptr;
        mat_t eh_proj;
        layer_t block;
        hc_weights hc_head;
        int exp_layer_idx = -1;
    };

    struct model_t
    {
        hparams hp;
        const GgufFile *shard1 = nullptr;
        std::string shard2_path;
        float ple_scale_fallback = 1.0f;

        std::vector<void *> dev_allocs;
        size_t vram_bytes = 0;

        mat_t tok_embd;
        const u8 *tok_embd_host = nullptr;
        void *tok_embd_pinned = nullptr;
        void *ple_vram = nullptr;
        size_t embd_row_bytes = 0;
        hc_weights out_hc;
        mat_t output;

        void *draft_proxy = nullptr;
        int draft_proxy_bits = 2;

        std::vector<layer_t> layers;
        std::vector<layer_expert_src> exp_sources;
        mtp_t mtp;

        model_t() = default;
        ~model_t()
        {
            for (void *p : dev_allocs)
            {
                if (p)
                {
                    native_q8_0_sm60_release(p);
                    cudaFree(p);
                }
            }
            dev_allocs.clear();
            if (draft_proxy)
                cudaFree(draft_proxy);
            draft_proxy = nullptr;
            if (tok_embd_pinned)
                cudaFreeHost(tok_embd_pinned);
            tok_embd_pinned = nullptr;
            ple_vram = nullptr;
        }
        model_t(const model_t &) = delete;
        model_t &operator=(const model_t &) = delete;
        model_t(model_t &&o) noexcept
            : hp(std::move(o.hp)),
              shard1(o.shard1),
              shard2_path(std::move(o.shard2_path)),
              ple_scale_fallback(o.ple_scale_fallback),
              dev_allocs(std::move(o.dev_allocs)),
              vram_bytes(o.vram_bytes),
              tok_embd(o.tok_embd),
              tok_embd_host(o.tok_embd_host),
              tok_embd_pinned(o.tok_embd_pinned),
              ple_vram(o.ple_vram),
              embd_row_bytes(o.embd_row_bytes),
              out_hc(o.out_hc),
              output(o.output),
              draft_proxy(o.draft_proxy),
              draft_proxy_bits(o.draft_proxy_bits),
              layers(std::move(o.layers)),
              exp_sources(std::move(o.exp_sources)),
              mtp(std::move(o.mtp))
        {
            o.dev_allocs.clear();
            o.draft_proxy = nullptr;
            o.tok_embd_pinned = nullptr;
            o.ple_vram = nullptr;
        }
    };

    template <class T>
    il fn dev_alloc(size_t n) -> T *
    {
        T *p = nullptr;
        cuda_ok(cudaMalloc(&p, n * sizeof(T)), "q4 cudaMalloc");
        cuda_ok(cudaMemset(p, 0, n * sizeof(T)), "q4 cudaMemset");
        return p;
    }

    il fn get_u64_meta(const GgufFile &f, const std::string &k, u64 def) -> u64
    {
        const MetaValue *v = f.get(k);
        if (!v || !v->is_num())
            return def;
        return v->u;
    }

    il fn get_f32_meta(const GgufFile &f, const std::string &k, float def)
        -> float
    {
        const MetaValue *v = f.get(k);
        if (!v || !v->is_num())
            return def;
        return (float)v->num();
    }

    il fn get_u64_arr(const GgufFile &f, const std::string &k)
        -> std::vector<u64>
    {
        std::vector<u64> out;
        const MetaValue *v = f.get(k);
        if (!v || v->type != MetaType::ARRAY)
            return out;
        out.reserve(v->items.size());
        for (const auto &it : v->items)
            out.push_back(it.u);
        return out;
    }

    il fn find_shard2_path(const GgufFile &f, const std::string &model_path,
                           const std::string &override_ple) -> std::string
    {
        if (!override_ple.empty())
            return override_ple;
        const auto shards = gguf_split_paths(model_path);
        if (shards.size() >= 2)
            return shards[1];
        if (f.find("per_layer_token_embd.weight"))
            return model_path;
        return "";
    }

    il fn upload_tensor(model_t &m, const GgufFile &f, const std::string &name,
                        bool pack_q8 = true,
                        bool pack_q8_planes = false) -> mat_t
    {
        const TensorInfo *t = f.find(name);
        if (!t)
            throw std::runtime_error("qwen4: missing tensor " + name);
        const size_t bytes = (size_t)tensor_payload_bytes(*t);
        mat_t r;
        r.type = (int)t->type;
        r.n_in = t->shape.empty() ? 0 : (int)t->shape[0];
        r.n_out = t->shape.size() >= 2 ? (int)t->shape[1] : 1;
        void *d = nullptr;
        cuda_ok(cudaMalloc(&d, bytes), ("q4 malloc " + name).c_str());
        if (pack_q8_planes && r.type == 8 && r.n_in >= 128 &&
            (r.n_in & 127) == 0 && r.n_out > 0 && q4_use_q8_0_imma())
        {
            std::vector<u8> planes(bytes);
            native_q8_0_pack_host(f.tensor_data(*t), planes.data(), r.n_in,
                                  r.n_out);
            cuda_ok(
                cudaMemcpy(d, planes.data(), bytes, cudaMemcpyHostToDevice),
                ("q4 upload " + name).c_str());
            r.p_qs = d;
            r.p_d = static_cast<const u8 *>(d) +
                    (size_t)r.n_in * (size_t)r.n_out;
        }
        else
        {
            cuda_ok(
                cudaMemcpy(d, f.tensor_data(*t), bytes, cudaMemcpyHostToDevice),
                ("q4 upload " + name).c_str());
        }
        m.dev_allocs.push_back(d);
        m.vram_bytes += bytes;
        r.data = d;
        r.bytes = bytes;
        if (pack_q8 && r.type == 8 && !r.p_qs)
        {
            native_q8_0_sm60_pack_in_place(d, r.n_in, r.n_out, name.c_str());
            const int8_t *pqs = nullptr;
            const void *pd = nullptr;
            int pi = 0, po = 0;
            if (native_q8_0_packed_lookup(d, &pqs, &pd, &pi, &po))
            {
                r.p_qs = pqs;
                r.p_d = pd;
            }
        }
        return r;
    }

    il fn upload_opt(model_t &m, const GgufFile &f, const std::string &name,
                     bool pack_q8 = true,
                     bool pack_q8_planes = false) -> mat_t
    {
        if (!f.find(name))
            return {};
        return upload_tensor(m, f, name, pack_q8, pack_q8_planes);
    }

    il fn upload_concat_opt(model_t &m, const GgufFile &f,
                            const std::string &n0, const std::string &n1,
                            bool pack_q8 = true) -> mat_t
    {
        const TensorInfo *t0 = f.find(n0);
        const TensorInfo *t1 = f.find(n1);
        if (!t0 || !t1 || t0->type != t1->type || t0->shape.size() != 2 ||
            t1->shape.size() != 2 || t0->shape[0] != t1->shape[0])
            return {};
        const size_t b0 = (size_t)tensor_payload_bytes(*t0);
        const size_t b1 = (size_t)tensor_payload_bytes(*t1);
        const size_t bytes = b0 + b1;
        void *d = nullptr;
        cuda_ok(cudaMalloc(&d, bytes), ("q4 malloc " + n0 + "+" + n1).c_str());
        cuda_ok(cudaMemcpy(d, f.tensor_data(*t0), b0, cudaMemcpyHostToDevice),
                ("q4 upload " + n0).c_str());
        cuda_ok(cudaMemcpy(static_cast<u8 *>(d) + b0, f.tensor_data(*t1), b1,
                           cudaMemcpyHostToDevice),
                ("q4 upload " + n1).c_str());
        m.dev_allocs.push_back(d);
        m.vram_bytes += bytes;
        mat_t r;
        r.type = (int)t0->type;
        r.n_in = (int)t0->shape[0];
        r.n_out = (int)t0->shape[1] + (int)t1->shape[1];
        r.data = d;
        r.bytes = bytes;
        if (pack_q8 && r.type == 8)
        {
            const std::string tag = n0 + "+" + n1;
            native_q8_0_sm60_pack_in_place(d, r.n_in, r.n_out, tag.c_str());
            const int8_t *pqs = nullptr;
            const void *pd = nullptr;
            int pi = 0, po = 0;
            if (native_q8_0_packed_lookup(d, &pqs, &pd, &pi, &po))
            {
                r.p_qs = pqs;
                r.p_d = pd;
            }
        }
        return r;
    }

    il fn upload_f32(model_t &m, const GgufFile &f, const std::string &name)
        -> const float *
    {
        const TensorInfo *t = f.find(name);
        if (!t)
            throw std::runtime_error("qwen4: missing f32 tensor " + name);
        const size_t n = (size_t)t->elements();
        std::vector<float> host(n);
        const u8 *src = f.tensor_data(*t);
        if (t->type == 0)
            std::memcpy(host.data(), src, n * sizeof(float));
        else if (t->type == 1)
        {
            const auto *p = reinterpret_cast<const u16 *>(src);
            for (size_t i = 0; i < n; ++i)
                host[i] = f16_to_f32(p[i]);
        }
        else if (t->type == 30)
        {
            const auto *p = reinterpret_cast<const u16 *>(src);
            for (size_t i = 0; i < n; ++i)
                host[i] = bf16_to_f32_host(p[i]);
        }
        else
            throw std::runtime_error("qwen4: unsupported norm type in " + name);
        float *d = nullptr;
        cuda_ok(cudaMalloc(&d, n * sizeof(float)), ("q4 f32 " + name).c_str());
        cuda_ok(cudaMemcpy(d, host.data(), n * sizeof(float),
                           cudaMemcpyHostToDevice),
                ("q4 upload f32 " + name).c_str());
        m.dev_allocs.push_back(d);
        m.vram_bytes += n * sizeof(float);
        return d;
    }

    il fn load_model(const GgufFile &f, const std::string &path,
                     const std::string &ple_override) -> model_t
    {
        model_t m;
        m.shard1 = &f;
        m.shard2_path = find_shard2_path(f, path, ple_override);
        if (const TensorInfo *sc = f.find("per_layer_token_embd.scale");
            sc && sc->type == 0)
            std::memcpy(&m.ple_scale_fallback, f.tensor_data(*sc),
                        sizeof(float));

        hparams &hp = m.hp;
        hp.n_layer_all = (int)get_u64_meta(f, "qwen4exp.block_count", 41);
        hp.n_nextn = (int)get_u64_meta(f, "qwen4exp.nextn_predict_layers", 0);
        hp.n_layer = hp.n_layer_all - hp.n_nextn;
        hp.n_embd = (int)get_u64_meta(f, "qwen4exp.embedding_length", 2048);
        hp.n_ctx_train =
            (int)get_u64_meta(f, "qwen4exp.context_length", 1048576);
        hp.hc = (int)get_u64_meta(f, "qwen4exp.hyper_connection.count", 4);
        hp.hc_lr =
            (int)get_u64_meta(f, "qwen4exp.hyper_connection.low_rank", 256);

        hp.n_head =
            (int)get_u64_meta(f, "qwen4exp.attention.head_count", 16);
        hp.n_head_kv =
            (int)get_u64_meta(f, "qwen4exp.attention.head_count_kv", 2);
        hp.head_dim =
            (int)get_u64_meta(f, "qwen4exp.attention.key_length", 256);
        hp.n_rot = (int)get_u64_meta(f, "qwen4exp.rope.dimension_count", 64);
        hp.eps = get_f32_meta(
            f, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        hp.rope_base =
            get_f32_meta(f, "qwen4exp.rope.freq_base", 10000000.0f);

        hp.ssm_conv_k = (int)get_u64_meta(f, "qwen4exp.ssm.conv_kernel", 4);
        hp.ssm_state = (int)get_u64_meta(f, "qwen4exp.ssm.state_size", 128);
        hp.ssm_k_heads = (int)get_u64_meta(f, "qwen4exp.ssm.group_count", 16);
        hp.ssm_v_heads =
            (int)get_u64_meta(f, "qwen4exp.ssm.time_step_rank", 32);
        hp.ssm_inner = (int)get_u64_meta(f, "qwen4exp.ssm.inner_size", 4096);

        hp.idx_heads =
            (int)get_u64_meta(f, "qwen4exp.attention.indexer.head_count", 4);
        hp.idx_dim =
            (int)get_u64_meta(f, "qwen4exp.attention.indexer.key_length", 128);
        hp.idx_top_k =
            (int)get_u64_meta(f, "qwen4exp.attention.indexer.top_k", 2048);

        hp.n_expert = (int)get_u64_meta(f, "qwen4exp.expert_count", 256);
        hp.n_used = (int)get_u64_meta(f, "qwen4exp.expert_used_count", 8);
        hp.n_used_train = hp.n_used;
        hp.n_ff_exp =
            (int)get_u64_meta(f, "qwen4exp.expert_feed_forward_length", 512);
        hp.n_ff_shexp = (int)get_u64_meta(
            f, "qwen4exp.expert_shared_feed_forward_length", 512);

        hp.eos_id = (i32)get_u64_meta(f, "tokenizer.ggml.eos_token_id", 248046);
        hp.pad_id =
            (i32)get_u64_meta(f, "tokenizer.ggml.padding_token_id", 248044);

        const int interval =
            (int)get_u64_meta(f, "qwen4exp.full_attention_interval", 4);
        hp.is_recr.assign(hp.n_layer_all, 0);
        const auto rec_arr = get_u64_arr(f, "qwen4exp.attention.recurrent_layers");
        if (!rec_arr.empty())
        {
            for (int i = 0; i < hp.n_layer_all && i < (int)rec_arr.size(); ++i)
                hp.is_recr[i] = rec_arr[i] ? 1 : 0;
        }
        else
        {
            for (int i = 0; i < hp.n_layer; ++i)
                hp.is_recr[i] = ((i + 1) % interval != 0) ? 1 : 0;
        }

        hp.compress_ratio.assign(hp.n_layer_all, 0);
        const auto cr = get_u64_arr(f, "qwen4exp.attention.compress_ratios");
        if (!cr.empty())
        {
            for (int i = 0; i < hp.n_layer_all && i < (int)cr.size(); ++i)
            {
                hp.compress_ratio[i] = (int)cr[i];
                if (cr[i] > 1)
                    hp.idx_pool = (int)cr[i];
            }
        }
        else
        {
            for (int i = 0; i < hp.n_layer_all; ++i)
                if (!hp.is_recr[i])
                    hp.compress_ratio[i] = hp.idx_pool;
        }

        const auto ple_layers = get_u64_arr(f, "qwen4exp.ple.layers");
        if (!ple_layers.empty())
        {
            hp.ple_layer = (int)ple_layers[0];
            hp.ple.ngram_size =
                (int)get_u64_meta(f, "qwen4exp.ple.ngram_size", 3);
            hp.ple.heads_per_ngram =
                (int)get_u64_meta(f, "qwen4exp.ple.heads_per_ngram", 8);
            hp.ple.n_heads =
                (hp.ple.ngram_size - 1) * hp.ple.heads_per_ngram;
            hp.ple.head_dim = (int)get_u64_meta(
                f, "qwen4exp.embedding_length_per_layer_input", 128);
            hp.ple.conv_kernel =
                (int)get_u64_meta(f, "qwen4exp.ple.conv_kernel", 4);
            hp.ple.eos_id =
                (i32)get_u64_meta(f, "qwen4exp.ple.eos_token_id", 248044);
            hp.ple.image_id =
                (i32)get_u64_meta(f, "qwen4exp.ple.image_token_id", 248056);
            hp.ple.mult = get_u64_arr(f, "qwen4exp.ple.layer_multipliers");
            hp.ple.offset = get_u64_arr(f, "qwen4exp.ple.head_offsets");
            hp.ple.vocab = get_u64_arr(f, "qwen4exp.ple.head_vocab_sizes");
            if ((int)hp.ple.mult.size() < hp.ple.ngram_size - 1 ||
                (int)hp.ple.offset.size() < hp.ple.n_heads ||
                (int)hp.ple.vocab.size() < hp.ple.n_heads)
                throw std::runtime_error("qwen4: incomplete PLE hash metadata");
        }

        hp.attn_slot.assign(hp.n_layer_all, -1);
        hp.gdn_slot.assign(hp.n_layer_all, -1);
        for (int i = 0; i < hp.n_layer_all; ++i)
        {
            if (hp.is_recr[i])
                hp.gdn_slot[i] = hp.n_gdn_layers++;
            else
            {
                hp.attn_slot[i] = hp.n_attn_layers++;
                if (hp.compress_ratio[i] <= 0)
                    hp.has_dense_attn = true;
            }
        }

        const TensorInfo *te = f.find("token_embd.weight");
        if (!te)
            throw std::runtime_error("qwen4: missing tensor token_embd.weight");
        const int te_type = (int)te->type;
        const size_t te_rb = iq_row_bytes(te_type, hp.n_embd);
        const bool hc_planes =
            hp.hc <= 8 && hp.hc_lr <= 512 && (hp.n_embd & 31) == 0 &&
            (hp.hc_dim() & 127) == 0 && (hp.hc_lr & 127) == 0;
        m.out_hc.norm = upload_f32(m, f, "output_hc_norm.weight");
        m.out_hc.down =
            upload_tensor(m, f, "output_hc_down.weight", true, hc_planes);
        m.out_hc.up =
            upload_tensor(m, f, "output_hc_up.weight", true, hc_planes);
        if (f.find("output.weight") && embed_type_supported(te_type) &&
            (hp.n_embd % 256) == 0 && te_rb > 0)
        {
            m.tok_embd.type = te_type;
            m.tok_embd.n_in = te->shape.empty() ? 0 : (int)te->shape[0];
            m.tok_embd.n_out = te->shape.size() >= 2 ? (int)te->shape[1] : 1;
            m.tok_embd.data = nullptr;
            m.tok_embd.bytes = (size_t)tensor_payload_bytes(*te);
            m.tok_embd_host = f.tensor_data(*te);
            m.output = upload_tensor(m, f, "output.weight", false);
        }
        else
        {
            m.tok_embd = upload_tensor(m, f, "token_embd.weight", false);
            m.output = upload_opt(m, f, "output.weight", false);
            if (!m.output.data)
                m.output = m.tok_embd;
        }
        hp.n_vocab = m.tok_embd.n_out;
        m.embd_row_bytes = te_rb;

        auto load_hc = [&](const std::string &pfx, hc_weights &hc)
        {
            hc.norm = upload_f32(m, f, pfx + "_norm.weight");
            hc.up = upload_tensor(m, f, pfx + "_up.weight", true, hc_planes);
            hc.down_inj = upload_opt(m, f, pfx + "_down_inject.weight", true,
                                     hc_planes);
            if (!hc.down_inj.data)
            {
                hc.down =
                    upload_tensor(m, f, pfx + "_down.weight", true, hc_planes);
                hc.inj = upload_opt(m, f, pfx + "_inject.weight");
            }
        };

        auto load_blk = [&](int li, layer_t &L)
        {
            const std::string p = "blk." + std::to_string(li) + ".";
            L.recurrent = hp.is_recr[li] != 0;
            L.has_ple = (li == hp.ple_layer);
            L.compress_ratio = hp.compress_ratio[li];
            L.attn_idx = hp.attn_slot[li];
            L.gdn_idx = hp.gdn_slot[li];

            load_hc(p + "hc_attn", L.hc_attn);
            load_hc(p + "hc_ffn", L.hc_ffn);

            if (L.recurrent)
            {
                L.wqkv_z = upload_opt(m, f, p + "attn_qkv_gate.weight");
                if (!L.wqkv_z.data)
                    L.wqkv_z = upload_concat_opt(m, f, p + "attn_qkv.weight",
                                                 p + "attn_gate.weight");
                if (!L.wqkv_z.data)
                {
                    L.wqkv = upload_tensor(m, f, p + "attn_qkv.weight");
                    L.wqkv_gate = upload_tensor(m, f, p + "attn_gate.weight");
                }
                L.ba_cat = upload_opt(m, f, p + "ssm_beta_alpha.weight");
                if (!L.ba_cat.data)
                    L.ba_cat = upload_concat_opt(m, f, p + "ssm_beta.weight",
                                                 p + "ssm_alpha.weight");
                if (!L.ba_cat.data)
                {
                    L.w_beta = upload_tensor(m, f, p + "ssm_beta.weight");
                    L.w_alpha = upload_tensor(m, f, p + "ssm_alpha.weight");
                }
                L.conv_w = upload_f32(m, f, p + "ssm_conv1d.weight");
                L.ssm_a = upload_f32(m, f, p + "ssm_a");
                L.dt_bias = upload_f32(m, f, p + "ssm_dt.bias");
                L.ssm_norm = upload_f32(m, f, p + "ssm_norm.weight");
                L.ssm_out = upload_tensor(m, f, p + "ssm_out.weight");
            }
            else
            {
                L.wq = upload_tensor(m, f, p + "attn_q.weight");
                L.wk = upload_tensor(m, f, p + "attn_k.weight");
                L.wv = upload_tensor(m, f, p + "attn_v.weight");
                L.wo = upload_tensor(m, f, p + "attn_output.weight");
                L.q_norm = upload_f32(m, f, p + "attn_q_norm.weight");
                L.k_norm = upload_f32(m, f, p + "attn_k_norm.weight");
                if (L.compress_ratio > 0)
                {
                    L.idx_q = upload_tensor(m, f, p + "indexer.q_proj.weight");
                    L.idx_k = upload_tensor(m, f, p + "indexer.k_proj.weight");
                    L.idx_qn = upload_f32(m, f, p + "indexer.q_norm.weight");
                    L.idx_kn = upload_f32(m, f, p + "indexer.k_norm.weight");
                }
            }

            if (L.has_ple)
            {
                L.ple_key = upload_tensor(m, f, p + "ple_key.weight");
                L.ple_val = upload_tensor(m, f, p + "ple_value.weight");
                L.ple_norm_k = upload_f32(m, f, p + "ple_norm_key.weight");
                L.ple_norm_q = upload_f32(m, f, p + "ple_norm_query.weight");
                L.ple_norm_c = upload_f32(m, f, p + "ple_norm_conv.weight");
                L.ple_conv_f32 = upload_f32(m, f, p + "ple_conv1d.weight");
            }

            L.router_w = upload_f32(m, f, p + "ffn_gate_inp.weight");
            L.shexp_gate_w = upload_f32(m, f, p + "ffn_gate_inp_shexp.weight");
            L.shexp_gate = upload_tensor(m, f, p + "ffn_gate_shexp.weight");
            L.shexp_up = upload_tensor(m, f, p + "ffn_up_shexp.weight");
            L.shexp_down = upload_tensor(m, f, p + "ffn_down_shexp.weight");

            layer_expert_src es;
            const TensorInfo *tg = f.find(p + "ffn_gate_exps.weight");
            const TensorInfo *tu = f.find(p + "ffn_up_exps.weight");
            const TensorInfo *tgu = f.find(p + "ffn_gate_up_exps.weight");
            const TensorInfo *td = f.find(p + "ffn_down_exps.weight");
            if (!td || (!tgu && (!tg || !tu)))
                throw std::runtime_error("qwen4: missing expert tensors at " +
                                         p);
            if (!tgu && tu->type != tg->type)
                throw std::runtime_error("qwen4: gate/up expert type mismatch at " +
                                         p);
            const int gu_ty = tgu ? (int)tgu->type : (int)tg->type;
            es.lay =
                native_expert_layout(gu_ty, (int)td->type, hp.n_embd, hp.n_ff_exp);
            if (tgu)
            {
                es.raw_gate = f.tensor_data(*tgu);
                es.raw_up = nullptr;
            }
            else
            {
                es.raw_gate = f.tensor_data(*tg);
                es.raw_up = f.tensor_data(*tu);
            }
            es.raw_down = f.tensor_data(*td);
            m.exp_sources.push_back(es);
        };

        m.layers.resize(hp.n_layer);
        for (int li = 0; li < hp.n_layer; ++li)
            load_blk(li, m.layers[li]);

        if (hp.n_nextn > 0)
        {
            const int li = hp.n_layer;
            const std::string p = "blk." + std::to_string(li) + ".";
            if (f.find(p + "nextn.eh_proj.weight"))
            {
                m.mtp.on = true;
                m.mtp.enorm = upload_f32(m, f, p + "nextn.enorm.weight");
                m.mtp.hnorm = upload_f32(m, f, p + "nextn.hnorm.weight");
                m.mtp.eh_proj = upload_tensor(m, f, p + "nextn.eh_proj.weight");
                m.mtp.hc_head.norm =
                    upload_f32(m, f, p + "nextn.hc_head_norm.weight");
                m.mtp.hc_head.down =
                    upload_tensor(m, f, p + "nextn.hc_head_down.weight");
                m.mtp.hc_head.up =
                    upload_tensor(m, f, p + "nextn.hc_head_up.weight");
                m.mtp.exp_layer_idx = (int)m.exp_sources.size();
                load_blk(li, m.mtp.block);
            }
        }
        return m;
    }

    struct state_t
    {
        int n_ctx = 0;
        int max_t = 0;
        int kv_mode = 1;
        size_t vram_bytes = 0;
        size_t dev_total_vram = 0;
        bool high_vram = false;

        void *cublas = nullptr;

        std::vector<u8 *> k_cache;
        std::vector<u8 *> v_cache;
        std::vector<u16 *> idx_k_ring;
        std::vector<u16 *> idx_k_pooled;
        std::vector<elastic_t> k_map;
        std::vector<elastic_t> v_map;
        std::vector<elastic_t> idx_map;
        bool kv_elastic = false;
        int kv_mapped_rows = 0;
        size_t kv_row_bytes = 0;
        int idx_ring_rows = 64;
        int max_pools = 0;

        std::vector<float *> gdn_state;
        std::vector<float *> gdn_conv;
        float *ple_hist = nullptr;

        std::vector<float *> gdn_qkv_save;
        std::vector<float *> gdn_alpha_save;
        std::vector<float *> gdn_beta_save;
        float *ple_norm_save = nullptr;

        u8 *scratch_arena = nullptr;
        i32 *d_tokens = nullptr;
        i32 *d_pos = nullptr;
        float *embd = nullptr;
        float *res_hc = nullptr;
        float *res_hc_mtp = nullptr;
        float *xn = nullptr;
        float *lo_inj = nullptr;
        float *lo = nullptr;
        float *inj = nullptr;
        float *gate = nullptr;
        float *mixed = nullptr;

        float *ple_emb_d = nullptr;
        float *ple_key = nullptr;
        float *ple_val = nullptr;
        float *ple_gated = nullptr;
        float *ple_norm = nullptr;
        float *ple_out = nullptr;
        float *ple_emb_h = nullptr;

        float *qkvz = nullptr;
        float *qkv = nullptr;
        float *z_buf = nullptr;
        float *conv_out = nullptr;
        float *ba_buf = nullptr;
        float *alpha = nullptr;
        float *beta = nullptr;
        float *ab_buf = nullptr;
        float *gdn_o = nullptr;
        float *gdn_n = nullptr;
        float *sub_out = nullptr;

        float *q_full = nullptr;
        float *q_norm = nullptr;
        float *k_cur = nullptr;
        float *v_cur = nullptr;
        float *attn_o = nullptr;
        float *idx_q_raw = nullptr;
        float *idx_k_raw = nullptr;
        float *idx_q = nullptr;
        float *qsa_scores = nullptr;
        i32 *qsa_cells = nullptr;
        i32 *qsa_counts = nullptr;
        void *attn_scratch = nullptr;

        float *router_logits = nullptr;
        i32 *exp_ids = nullptr;
        float *exp_w = nullptr;
        float *exp_parts = nullptr;
        float *sh_gate = nullptr;
        float *sh_up = nullptr;
        float *sh_out = nullptr;
        float *sh_glogit = nullptr;

        float *mtp_eh_in = nullptr;
        float *h_nextn_save = nullptr;
        float *h_mtp_cur = nullptr;

        float *logits = nullptr;
        float *proxy_logits = nullptr;
        int *proxy_aux = nullptr;
        i32 *d_pick = nullptr;
        i32 *d_history = nullptr;
        i32 *d_pen_rows = nullptr;
        int pen_cap = 0;

        void *q8_scratch = nullptr;
        void *q8_shexp_scratch = nullptr;
        void *q8_il_scratch = nullptr;
        void *w_f16_scratch = nullptr;
        void *x_f16_scratch = nullptr;
        size_t w_f16_elems = 0;
        size_t x_f16_elems = 0;
        size_t w_f16_max_elems = 0;
        size_t x_f16_max_elems = 0;
        size_t x_f16_dec_elems = 0;
        int attn_batch_cap = 64;
        int ple_chunk_cap = 512;
        size_t attn_scratch_bytes = 0;
        int mtp_attn_idx = -1;
        cx static int mtp_ring_cap = 2048;
        cx static int mtp_ring_win = 2040;

        elastic_t scratch_map;
        elastic_t res_hc_map;
        elastic_t xn_map;
        elastic_t mixed_map;
        elastic_t sub_out_map;
        elastic_t w_f16_map;
        elastic_t x_f16_map;
        bool prefill_elastic = false;
        bool prefill_mapped = false;
        u64 scratch_epoch = 0;
        u8 *last_dec_arena = nullptr;
        size_t prefill_arena_bytes = 0;
        size_t decode_arena_bytes = 0;
        void *ec_ext_scratch = nullptr;
        void *ec_ext_xq = nullptr;
        u8 *d_embd_raw = nullptr;

        cx static int io_ring = 8;
        cx static int embd_chunk_cap = 512;
        cx static size_t ple_max_row_b = 512;
        u8 *h_embd_raw[io_ring] = {};
        cudaEvent_t embd_done[io_ring] = {};
        bool embd_armed[io_ring] = {};
        u32 embd_cur = 0;

        u8 *d_ple_raw = nullptr;
        u8 *h_ple_raw[io_ring] = {};
        cudaEvent_t ple_raw_done[io_ring] = {};
        bool ple_raw_armed[io_ring] = {};
        u32 ple_raw_cur = 0;
        bool ple_raw_inline = false;

        i32 *h_tok_ring[io_ring] = {};
        i32 *h_pos_ring[io_ring] = {};
        cudaEvent_t tok_done[io_ring] = {};
        bool tok_armed[io_ring] = {};
        u32 tok_ring_cur = 0;
        i32 *h_step_io = nullptr;
        i32 *h_pen_pinned = nullptr;
        int h_pen_cap = 0;

        i32 *d_win = nullptr;
        i32 *d_n_keep = nullptr;
        u32 *d_ple_rows = nullptr;
        float **d_gdn_states = nullptr;
        float **d_gdn_convs = nullptr;
        const float **d_gdn_qkv_saves = nullptr;
        const float **d_gdn_alpha_saves = nullptr;
        const float **d_gdn_beta_saves = nullptr;
        const float **d_conv_ws = nullptr;
        const float **d_dt_biases = nullptr;
        const float **d_ssm_as = nullptr;

        state_t() = default;
        ~state_t() { release(); }
        state_t(const state_t &) = delete;
        state_t &operator=(const state_t &) = delete;

        template <class T>
        fn alloc_dev(size_t n) -> T *
        {
            T *p = dev_alloc<T>(n);
            vram_bytes += n * sizeof(T);
            return p;
        }

        fn release() -> void
        {
            auto fr = [](auto *&p)
            {
                if (p)
                    cudaFree(p);
                p = nullptr;
            };
            if (kv_elastic)
            {
                for (auto &em : k_map)
                    em.release();
                for (auto &em : v_map)
                    em.release();
                for (auto &em : idx_map)
                    em.release();
            }
            else
            {
                for (auto *&p : k_cache)
                    fr(p);
                for (auto *&p : v_cache)
                    fr(p);
                for (auto *&p : idx_k_pooled)
                    fr(p);
            }
            for (auto *&p : idx_k_ring)
                fr(p);
            for (auto *&p : gdn_state)
                fr(p);
            for (auto *&p : gdn_conv)
                fr(p);
            for (auto *&p : gdn_qkv_save)
                fr(p);
            for (auto *&p : gdn_alpha_save)
                fr(p);
            for (auto *&p : gdn_beta_save)
                fr(p);
            k_cache.clear();
            v_cache.clear();
            idx_k_ring.clear();
            idx_k_pooled.clear();
            k_map.clear();
            v_map.clear();
            idx_map.clear();
            kv_elastic = false;
            kv_mapped_rows = 0;
            kv_row_bytes = 0;
            attn_scratch_bytes = 0;
            gdn_state.clear();
            gdn_conv.clear();
            gdn_qkv_save.clear();
            gdn_alpha_save.clear();
            gdn_beta_save.clear();
            fr(ple_hist);
            fr(ple_norm_save);
            if (prefill_elastic)
            {
                scratch_map.release();
                res_hc_map.release();
                xn_map.release();
                mixed_map.release();
                sub_out_map.release();
                w_f16_map.release();
                x_f16_map.release();
                scratch_arena = nullptr;
                res_hc = nullptr;
                xn = nullptr;
                mixed = nullptr;
                sub_out = nullptr;
                w_f16_scratch = nullptr;
                x_f16_scratch = nullptr;
            }
            else
            {
                fr(scratch_arena);
                fr(res_hc);
                fr(xn);
                fr(mixed);
                fr(sub_out);
                fr(w_f16_scratch);
                fr(x_f16_scratch);
            }
            prefill_elastic = false;
            prefill_mapped = false;
            ec_ext_scratch = nullptr;
            ec_ext_xq = nullptr;
            d_embd_raw = nullptr;
            embd = nullptr;
            fr(d_tokens);
            fr(d_pos);
            fr(d_ple_rows);
            fr(d_ple_raw);
            res_hc_mtp = nullptr;
            lo_inj = nullptr;
            lo = nullptr;
            fr(inj);
            gate = nullptr;
            ple_emb_d = nullptr;
            ple_key = nullptr;
            ple_val = nullptr;
            ple_gated = nullptr;
            ple_norm = nullptr;
            ple_out = nullptr;
            if (ple_emb_h)
                cudaFreeHost(ple_emb_h);
            ple_emb_h = nullptr;
            for (int r = 0; r < io_ring; ++r)
            {
                if (h_embd_raw[r])
                    cudaFreeHost(h_embd_raw[r]);
                if (embd_done[r])
                    cudaEventDestroy(embd_done[r]);
                if (h_ple_raw[r])
                    cudaFreeHost(h_ple_raw[r]);
                if (ple_raw_done[r])
                    cudaEventDestroy(ple_raw_done[r]);
                if (h_tok_ring[r])
                    cudaFreeHost(h_tok_ring[r]);
                if (h_pos_ring[r])
                    cudaFreeHost(h_pos_ring[r]);
                if (tok_done[r])
                    cudaEventDestroy(tok_done[r]);
                h_embd_raw[r] = nullptr;
                embd_done[r] = nullptr;
                embd_armed[r] = false;
                h_ple_raw[r] = nullptr;
                ple_raw_done[r] = nullptr;
                ple_raw_armed[r] = false;
                h_tok_ring[r] = nullptr;
                h_pos_ring[r] = nullptr;
                tok_done[r] = nullptr;
                tok_armed[r] = false;
            }
            embd_cur = 0;
            ple_raw_cur = 0;
            ple_raw_inline = false;
            tok_ring_cur = 0;
            if (h_step_io)
                cudaFreeHost(h_step_io);
            h_step_io = nullptr;
            if (h_pen_pinned)
                cudaFreeHost(h_pen_pinned);
            h_pen_pinned = nullptr;
            h_pen_cap = 0;
            qkvz = nullptr;
            qkv = nullptr;
            z_buf = nullptr;
            conv_out = nullptr;
            ba_buf = nullptr;
            alpha = nullptr;
            beta = nullptr;
            ab_buf = nullptr;
            gdn_o = nullptr;
            gdn_n = nullptr;
            q_full = nullptr;
            q_norm = nullptr;
            k_cur = nullptr;
            v_cur = nullptr;
            attn_o = nullptr;
            idx_q_raw = nullptr;
            idx_k_raw = nullptr;
            idx_q = nullptr;
            qsa_scores = nullptr;
            qsa_cells = nullptr;
            qsa_counts = nullptr;
            fr(attn_scratch);
            router_logits = nullptr;
            exp_ids = nullptr;
            exp_w = nullptr;
            exp_parts = nullptr;
            sh_gate = nullptr;
            sh_up = nullptr;
            sh_out = nullptr;
            sh_glogit = nullptr;
            mtp_eh_in = nullptr;
            fr(h_nextn_save);
            fr(h_mtp_cur);
            fr(logits);
            fr(proxy_logits);
            fr(proxy_aux);
            fr(d_pick);
            fr(d_history);
            fr(d_pen_rows);
            pen_cap = 0;
            fr(q8_scratch);
            fr(q8_shexp_scratch);
            fr(q8_il_scratch);
            fr(d_win);
            fr(d_n_keep);
            fr(d_gdn_states);
            fr(d_gdn_convs);
            fr(d_gdn_qkv_saves);
            fr(d_gdn_alpha_saves);
            fr(d_gdn_beta_saves);
            fr(d_conv_ws);
            fr(d_dt_biases);
            fr(d_ssm_as);
            if (cublas)
                dense_cublas_destroy(cublas);
            cublas = nullptr;
        }

        fn bind_arena_views(const model_t &m, int tok_cap,
                            expert_cache *ec_ptr) -> size_t
        {
            const hparams &hp = m.hp;
            auto align256 = [](size_t x) -> size_t
            { return (x + 255u) & ~size_t(255u); };
            auto bump = [&](size_t &off, size_t bytes) -> size_t
            {
                const size_t at = off;
                off = align256(off + bytes);
                return at;
            };

            const int tc = std::max(max_spec_win, tok_cap);
            size_t off_mtp = 0;
            const size_t o_res_mtp =
                bump(off_mtp, (size_t)tc * hp.hc_dim() * sizeof(float));

            const int p_cap = std::min(tc, high_vram ? 4096 : 512);
            size_t off_ple = 0;
            size_t o_ple_emb = 0, o_ple_key = 0, o_ple_val = 0,
                   o_ple_gated = 0, o_ple_norm = 0;
            if (hp.ple_layer >= 0)
            {
                const int pdim = hp.ple_dim() > 0 ? hp.ple_dim() : hp.n_embd;
                o_ple_emb =
                    bump(off_ple, (size_t)p_cap * pdim * sizeof(float));
                o_ple_key =
                    bump(off_ple, (size_t)p_cap * hp.hc_dim() * sizeof(float));
                o_ple_val =
                    bump(off_ple, (size_t)p_cap * hp.n_embd * sizeof(float));
                o_ple_gated =
                    bump(off_ple, (size_t)p_cap * hp.hc_dim() * sizeof(float));
                o_ple_norm =
                    bump(off_ple, (size_t)p_cap * hp.hc_dim() * sizeof(float));
            }

            const int split_cap =
                q4_has_bf16_tc() ? std::min(tc, 16) : tc;
            size_t off_gdn = 0;
            const size_t o_ba = bump(
                off_gdn, (size_t)tc * 2 * hp.ssm_v_heads * sizeof(float));
            const size_t o_alpha =
                bump(off_gdn, (size_t)tc * hp.ssm_v_heads * sizeof(float));
            const size_t o_beta =
                bump(off_gdn, (size_t)tc * hp.ssm_v_heads * sizeof(float));
            const size_t o_ab = bump(
                off_gdn, (size_t)tc * 2 * hp.ssm_v_heads * sizeof(float));
            const size_t o_qkvz = bump(
                off_gdn,
                (size_t)tc * (hp.conv_dim() + hp.ssm_inner) * sizeof(float));
            const size_t o_qkv = bump(
                off_gdn, (size_t)split_cap * hp.conv_dim() * sizeof(float));
            const size_t o_z = bump(
                off_gdn, (size_t)split_cap * hp.ssm_inner * sizeof(float));
            const size_t o_conv = bump(
                off_gdn,
                (size_t)tc * std::max(hp.conv_dim(), hp.ssm_inner) *
                    sizeof(float));
            const size_t o_gdn_n = o_conv;
            const size_t o_gdn_o =
                bump(off_gdn, (size_t)tc * hp.ssm_inner * sizeof(float));

            size_t off_hc = off_mtp;
            const size_t o_lo_inj = bump(
                off_hc, (size_t)tc * (hp.hc_lr + hp.hc) * sizeof(float));
            const size_t o_lo =
                bump(off_hc, (size_t)tc * hp.hc_lr * sizeof(float));
            const size_t o_gate =
                bump(off_hc, (size_t)tc * hp.hc_dim() * sizeof(float));

            const int b_cap = std::min(
                tc, dev_total_vram >= (70ull << 30)
                        ? 4096
                        : (high_vram
                               ? 2048
                               : (n_ctx > 262144 ? 64 : 512)));
            size_t off_attn = off_mtp;
            const size_t o_q_full =
                bump(off_attn, (size_t)tc * 2 * hp.q_dim() * sizeof(float));
            const size_t o_q_norm =
                bump(off_attn, (size_t)tc * hp.q_dim() * sizeof(float));
            const size_t o_k_cur =
                bump(off_attn, (size_t)tc * hp.kv_dim() * sizeof(float));
            const size_t o_v_cur =
                bump(off_attn, (size_t)tc * hp.kv_dim() * sizeof(float));
            const size_t o_attn_o =
                bump(off_attn, (size_t)tc * hp.q_dim() * sizeof(float));
            const size_t o_iqr = bump(
                off_attn,
                (size_t)tc * hp.idx_heads * hp.idx_dim * sizeof(float));
            const size_t o_ikr =
                bump(off_attn, (size_t)tc * hp.idx_dim * sizeof(float));
            const size_t o_iq = bump(
                off_attn,
                (size_t)tc * hp.idx_heads * hp.idx_dim * sizeof(float));
            const size_t o_qsas = bump(
                off_attn, (size_t)b_cap * max_pools * sizeof(float));
            const size_t o_qsac =
                bump(off_attn, (size_t)b_cap * hp.max_sel() * sizeof(i32));
            const size_t o_qsan = bump(off_attn, (size_t)b_cap * sizeof(i32));

            size_t off_moe =
                align256((size_t)max_spec_win * hp.hc_dim() * sizeof(float));
            const size_t o_rlog =
                bump(off_moe, (size_t)tc * hp.n_expert * sizeof(float));
            const size_t o_eids =
                bump(off_moe, (size_t)tc * hp.n_used * sizeof(i32));
            const size_t o_ew =
                bump(off_moe, (size_t)tc * hp.n_used * sizeof(float));
            const size_t o_eparts = bump(
                off_moe, (size_t)tc * hp.n_used * hp.n_embd * sizeof(float));
            const size_t o_shg =
                bump(off_moe, (size_t)tc * hp.n_ff_shexp * sizeof(float));
            const size_t o_shu =
                bump(off_moe, (size_t)tc * hp.n_ff_shexp * sizeof(float));
            const size_t o_sho =
                bump(off_moe, (size_t)tc * hp.n_embd * sizeof(float));
            const size_t o_shgl = bump(off_moe, (size_t)tc * sizeof(float));
            bool all_i8 = !m.exp_sources.empty();
            for (const auto &es : m.exp_sources)
                if (!native_expert_i8_supported(es.lay))
                    all_i8 = false;
            const size_t o_ec_sc = bump(
                off_moe, expert_cache::required_scratch_bytes(
                             tc, hp.n_expert, hp.n_used, hp.n_ff_exp, all_i8));
            const size_t o_ec_xq = bump(
                off_moe, expert_cache::required_xq_bytes(tc, hp.n_embd));

            size_t off_eh = off_mtp;
            const size_t o_mtp_eh = bump(
                off_eh, (size_t)tc * hp.hc * 2 * hp.n_embd * sizeof(float));
            const size_t o_embd =
                bump(off_eh, (size_t)tc * hp.n_embd * sizeof(float));
            const int e_cap = std::min(tc, embd_chunk_cap);
            const size_t o_embd_raw = bump(
                off_eh,
                (size_t)e_cap * std::max<size_t>(m.embd_row_bytes, 64));

            const size_t total = std::max(
                {off_ple, off_gdn, off_hc, off_attn, off_moe, off_eh});
            if (!scratch_arena)
                return total;

            ple_chunk_cap = p_cap;
            attn_batch_cap = b_cap;
            auto view = [&]<class T>(size_t off) -> T *
            { return reinterpret_cast<T *>(scratch_arena + off); };

            res_hc_mtp = view.template operator()<float>(o_res_mtp);
            lo_inj = view.template operator()<float>(o_lo_inj);
            lo = view.template operator()<float>(o_lo);
            gate = view.template operator()<float>(o_gate);
            if (hp.ple_layer >= 0)
            {
                ple_emb_d = view.template operator()<float>(o_ple_emb);
                ple_key = view.template operator()<float>(o_ple_key);
                ple_val = view.template operator()<float>(o_ple_val);
                ple_gated = view.template operator()<float>(o_ple_gated);
                ple_norm = view.template operator()<float>(o_ple_norm);
                ple_out = xn;
            }
            qkvz = view.template operator()<float>(o_qkvz);
            qkv = view.template operator()<float>(o_qkv);
            z_buf = view.template operator()<float>(o_z);
            conv_out = view.template operator()<float>(o_conv);
            ba_buf = view.template operator()<float>(o_ba);
            alpha = view.template operator()<float>(o_alpha);
            beta = view.template operator()<float>(o_beta);
            ab_buf = view.template operator()<float>(o_ab);
            gdn_o = view.template operator()<float>(o_gdn_o);
            gdn_n = view.template operator()<float>(o_gdn_n);
            q_full = view.template operator()<float>(o_q_full);
            q_norm = view.template operator()<float>(o_q_norm);
            k_cur = view.template operator()<float>(o_k_cur);
            v_cur = view.template operator()<float>(o_v_cur);
            attn_o = view.template operator()<float>(o_attn_o);
            idx_q_raw = view.template operator()<float>(o_iqr);
            idx_k_raw = view.template operator()<float>(o_ikr);
            idx_q = view.template operator()<float>(o_iq);
            qsa_scores = view.template operator()<float>(o_qsas);
            qsa_cells = view.template operator()<i32>(o_qsac);
            qsa_counts = view.template operator()<i32>(o_qsan);
            router_logits = view.template operator()<float>(o_rlog);
            exp_ids = view.template operator()<i32>(o_eids);
            exp_w = view.template operator()<float>(o_ew);
            exp_parts = view.template operator()<float>(o_eparts);
            sh_gate = view.template operator()<float>(o_shg);
            sh_up = view.template operator()<float>(o_shu);
            sh_out = view.template operator()<float>(o_sho);
            sh_glogit = view.template operator()<float>(o_shgl);
            ec_ext_scratch = scratch_arena + o_ec_sc;
            ec_ext_xq = scratch_arena + o_ec_xq;
            mtp_eh_in = view.template operator()<float>(o_mtp_eh);
            embd = view.template operator()<float>(o_embd);
            d_embd_raw = scratch_arena + o_embd_raw;
            if (ec_ptr)
            {
                ec_ptr->d_scratch = ec_ext_scratch;
                ec_ptr->d_xq = ec_ext_xq;
            }
            if (tc == max_spec_win && scratch_arena != last_dec_arena)
            {
                last_dec_arena = scratch_arena;
                ++scratch_epoch;
            }
            return total;
        }

        fn init(const model_t &m, int ctx_req, int prefill_chunk, int kv_m,
                cudaStream_t stream) -> void
        {
            release();
            const hparams &hp = m.hp;
            n_ctx = ((std::max(256, ctx_req) + 255) / 256) * 256;
            max_t = std::max(max_spec_win, prefill_chunk);
            kv_mode = std::clamp(kv_m, 0, 2);
            vram_bytes = 0;
            {
                size_t fb = 0, tb = 0;
                cuda_ok(cudaMemGetInfo(&fb, &tb), "q4 init meminfo");
                dev_total_vram = tb;
                high_vram = tb >= (48ull << 30);
            }

            cublas = dense_cublas_create(stream);

            kv_row_bytes = qwen35_kv_row_bytes(hp.kv_dim(), kv_mode);
            const size_t kv_layer_bytes = (size_t)n_ctx * kv_row_bytes;
            max_pools = std::max(1, n_ctx / hp.idx_pool);
            const size_t idx_layer_bytes =
                (size_t)max_pools * hp.idx_dim * sizeof(u16);
            idx_ring_rows = std::max(64, max_t + hp.idx_pool * 2);

            const char *el_env = std::getenv("LITOR_Q4_ELASTIC");
            const bool force_el = el_env && *el_env == '1';
            const bool allow_el = !(el_env && *el_env == '0');
            kv_elastic = (force_el || !high_vram) && allow_el &&
                         elastic_t::supported() && n_ctx > 32768;

            k_cache.resize(hp.n_attn_layers, nullptr);
            v_cache.resize(hp.n_attn_layers, nullptr);
            idx_k_ring.resize(hp.n_attn_layers, nullptr);
            idx_k_pooled.resize(hp.n_attn_layers, nullptr);
            const char *mr_env = std::getenv("LITOR_Q4_MTP_RING");
            const bool allow_mr = !(mr_env && *mr_env == '0');
            mtp_attn_idx = (allow_mr && m.mtp.on && !m.mtp.block.recurrent &&
                            n_ctx > mtp_ring_cap)
                               ? m.mtp.block.attn_idx
                               : -1;
            const size_t mtp_kv_b = (size_t)mtp_ring_cap * kv_row_bytes;
            if (kv_elastic)
            {
                const int init_rows = std::min(n_ctx, 32768);
                const size_t init_kv_b = (size_t)init_rows * kv_row_bytes;
                const size_t init_idx_b =
                    (size_t)std::max(1, (init_rows + hp.idx_pool - 1) /
                                            hp.idx_pool) *
                    hp.idx_dim * sizeof(u16);
                const size_t kv_chunk_b = 2u << 20;
                const size_t idx_chunk_b = 2u << 20;
                k_map.resize(hp.n_attn_layers);
                v_map.resize(hp.n_attn_layers);
                idx_map.resize(hp.n_attn_layers);
                for (int a = 0; a < hp.n_attn_layers; ++a)
                {
                    if (a == mtp_attn_idx)
                    {
                        k_map[a].reserve(mtp_kv_b, kv_chunk_b);
                        v_map[a].reserve(mtp_kv_b, kv_chunk_b);
                        if (!k_map[a].resize(mtp_kv_b) ||
                            !v_map[a].resize(mtp_kv_b))
                            throw std::runtime_error(
                                "qwen4: OOM reserving MTP ring KV");
                        k_cache[a] = k_map[a].base;
                        v_cache[a] = v_map[a].base;
                        vram_bytes += k_map[a].mapped + v_map[a].mapped;
                        continue;
                    }
                    k_map[a].reserve(kv_layer_bytes, kv_chunk_b);
                    v_map[a].reserve(kv_layer_bytes, kv_chunk_b);
                    idx_map[a].reserve(idx_layer_bytes, idx_chunk_b);
                    if (!k_map[a].resize(init_kv_b) ||
                        !v_map[a].resize(init_kv_b) ||
                        !idx_map[a].resize(init_idx_b))
                        throw std::runtime_error(
                            "qwen4: OOM reserving elastic KV");
                    cuda_ok(cudaMemset(idx_map[a].base, 0, idx_map[a].mapped),
                            "q4 z idx");
                    k_cache[a] = k_map[a].base;
                    v_cache[a] = v_map[a].base;
                    idx_k_pooled[a] =
                        reinterpret_cast<u16 *>(idx_map[a].base);
                    vram_bytes += k_map[a].mapped + v_map[a].mapped +
                                  idx_map[a].mapped;
                    idx_k_ring[a] =
                        alloc_dev<u16>((size_t)idx_ring_rows * hp.idx_dim);
                }
                kv_mapped_rows = init_rows;
            }
            else
            {
                for (int a = 0; a < hp.n_attn_layers; ++a)
                {
                    if (a == mtp_attn_idx)
                    {
                        k_cache[a] = alloc_dev<u8>(mtp_kv_b);
                        v_cache[a] = alloc_dev<u8>(mtp_kv_b);
                        continue;
                    }
                    k_cache[a] = alloc_dev<u8>(kv_layer_bytes);
                    v_cache[a] = alloc_dev<u8>(kv_layer_bytes);
                    idx_k_ring[a] =
                        alloc_dev<u16>((size_t)idx_ring_rows * hp.idx_dim);
                    idx_k_pooled[a] =
                        alloc_dev<u16>((size_t)max_pools * hp.idx_dim);
                }
                kv_mapped_rows = n_ctx;
            }

            const size_t gdn_state_elems =
                (size_t)hp.ssm_v_heads * hp.ssm_state * hp.ssm_state;
            const size_t gdn_conv_elems =
                (size_t)(hp.ssm_conv_k - 1) * hp.conv_dim();
            gdn_state.resize(hp.n_gdn_layers, nullptr);
            gdn_conv.resize(hp.n_gdn_layers, nullptr);
            gdn_qkv_save.resize(hp.n_gdn_layers, nullptr);
            gdn_alpha_save.resize(hp.n_gdn_layers, nullptr);
            gdn_beta_save.resize(hp.n_gdn_layers, nullptr);
            for (int g = 0; g < hp.n_gdn_layers; ++g)
            {
                gdn_state[g] = alloc_dev<float>(gdn_state_elems);
                gdn_conv[g] = alloc_dev<float>(gdn_conv_elems);
                gdn_qkv_save[g] =
                    alloc_dev<float>((size_t)max_spec_win * hp.conv_dim());
                gdn_alpha_save[g] =
                    alloc_dev<float>((size_t)max_spec_win * hp.ssm_v_heads);
                gdn_beta_save[g] =
                    alloc_dev<float>((size_t)max_spec_win * hp.ssm_v_heads);
            }

            if (hp.ple_layer >= 0)
            {
                const int hist = (hp.ple.conv_kernel - 1) * hp.ple.ngram_size;
                ple_hist = alloc_dev<float>((size_t)hist * hp.hc_dim());
                ple_norm_save =
                    alloc_dev<float>((size_t)max_spec_win * hp.hc_dim());
            }

            d_tokens = alloc_dev<i32>(max_t);
            d_pos = alloc_dev<i32>(max_t);
            inj = alloc_dev<float>((size_t)max_t * hp.hc);

            if (hp.ple_layer >= 0)
            {
                const int pdim = hp.ple_dim() > 0 ? hp.ple_dim() : hp.n_embd;
                cuda_ok(cudaHostAlloc(
                            &ple_emb_h, (size_t)max_t * pdim * sizeof(float),
                            cudaHostAllocDefault),
                        "q4 ple host");
                d_ple_rows =
                    alloc_dev<u32>((size_t)max_t * std::max(1, hp.ple.n_heads));
                const size_t ple_rb = (size_t)max_spec_win *
                                      (size_t)std::max(1, hp.ple.n_heads) *
                                      ple_max_row_b;
                d_ple_raw = alloc_dev<u8>(ple_rb);
                for (int r = 0; r < io_ring; ++r)
                {
                    cuda_ok(cudaHostAlloc(&h_ple_raw[r], ple_rb,
                                          cudaHostAllocDefault),
                            "q4 h_ple_raw");
                    cuda_ok(cudaEventCreateWithFlags(&ple_raw_done[r],
                                                     cudaEventDisableTiming),
                            "q4 ple_raw ev");
                    ple_raw_armed[r] = false;
                }
            }

            const int pdim = hp.ple_dim() > 0 ? hp.ple_dim() : hp.n_embd;
            const int max_in = std::max(
                {hp.hc_dim(), 2 * hp.n_embd, hp.q_dim(), hp.ssm_inner,
                 hp.n_ff_shexp, pdim});

            prefill_arena_bytes = bind_arena_views(m, max_t, nullptr);
            decode_arena_bytes = bind_arena_views(m, max_spec_win, nullptr);
            w_f16_max_elems = std::max(
                {(size_t)hp.n_embd * (hp.conv_dim() + hp.ssm_inner),
                 (size_t)hp.n_embd * 2 * hp.q_dim(),
                 (size_t)hp.hc_dim() * (hp.hc_lr + hp.hc),
                 (size_t)hp.hc_dim() * hp.n_embd,
                 (size_t)hp.q_dim() * hp.n_embd,
                 (size_t)hp.ssm_inner * hp.n_embd,
                 (size_t)pdim * hp.hc_dim()});
            x_f16_dec_elems = (size_t)max_spec_win * hp.hc * max_in;
            x_f16_max_elems =
                std::max((size_t)max_t * max_in, x_f16_dec_elems);

            const char *pe_env = std::getenv("LITOR_Q4_ELASTIC_SCRATCH");
            const bool force_pe = pe_env && *pe_env == '1';
            prefill_elastic = (force_pe || !high_vram) &&
                              !(pe_env && *pe_env == '0') &&
                              elastic_t::supported() && max_t > max_spec_win;
            if (prefill_elastic)
            {
                scratch_map.reserve(prefill_arena_bytes, 2u << 20);
                res_hc_map.reserve(
                    (size_t)max_t * hp.hc_dim() * sizeof(float), 2u << 20);
                xn_map.reserve((size_t)max_t * hp.hc_dim() * sizeof(float),
                               2u << 20);
                mixed_map.reserve((size_t)max_t * hp.n_embd * sizeof(float),
                                  2u << 20);
                sub_out_map.reserve((size_t)max_t * hp.n_embd * sizeof(float),
                                    2u << 20);
                w_f16_map.reserve(w_f16_max_elems * sizeof(u16), 2u << 20);
                x_f16_map.reserve(x_f16_max_elems * sizeof(u16), 2u << 20);

                if (!scratch_map.resize(decode_arena_bytes) ||
                    !res_hc_map.resize((size_t)max_spec_win * hp.hc_dim() *
                                       sizeof(float)) ||
                    !xn_map.resize((size_t)max_spec_win * hp.hc_dim() *
                                   sizeof(float)) ||
                    !mixed_map.resize((size_t)max_spec_win * hp.n_embd *
                                      sizeof(float)) ||
                    !sub_out_map.resize((size_t)max_spec_win * hp.n_embd *
                                        sizeof(float)) ||
                    !x_f16_map.resize(x_f16_dec_elems * sizeof(u16)))
                    throw std::runtime_error(
                        "qwen4: OOM mapping decode scratch");

                scratch_arena = scratch_map.base;
                res_hc = reinterpret_cast<float *>(res_hc_map.base);
                xn = reinterpret_cast<float *>(xn_map.base);
                mixed = reinterpret_cast<float *>(mixed_map.base);
                sub_out = reinterpret_cast<float *>(sub_out_map.base);
                w_f16_scratch = w_f16_map.base;
                x_f16_scratch = x_f16_map.base;
                w_f16_elems = 0;
                x_f16_elems = x_f16_map.mapped / sizeof(u16);
                prefill_mapped = false;
                vram_bytes += scratch_map.mapped + res_hc_map.mapped +
                              xn_map.mapped + mixed_map.mapped +
                              sub_out_map.mapped + x_f16_map.mapped;
                bind_arena_views(m, max_spec_win, nullptr);
            }
            else
            {
                res_hc = alloc_dev<float>((size_t)max_t * hp.hc_dim());
                xn = alloc_dev<float>((size_t)max_t * hp.hc_dim());
                mixed = alloc_dev<float>((size_t)max_t * hp.n_embd);
                sub_out = alloc_dev<float>((size_t)max_t * hp.n_embd);
                scratch_arena = alloc_dev<u8>(prefill_arena_bytes);
                w_f16_elems = w_f16_max_elems;
                w_f16_scratch = alloc_dev<u16>(w_f16_elems);
                x_f16_elems = x_f16_max_elems;
                x_f16_scratch = alloc_dev<u16>(x_f16_elems);
                prefill_mapped = true;
                bind_arena_views(m, max_t, nullptr);
            }

            const int init_attn_b =
                (hp.n_head / std::max(1, hp.n_head_kv) == 8)
                    ? max_spec_win
                    : std::min(max_t, n_ctx > 262144 ? 32 : 64);
            const size_t attn_sb = q4_sparse_attn_scratch_bytes(
                init_attn_b, hp.n_head, hp.max_sel());
            attn_scratch = alloc_dev<u8>(attn_sb);
            attn_scratch_bytes = attn_sb;

            h_nextn_save = alloc_dev<float>((size_t)max_spec_win * hp.hc_dim());
            h_mtp_cur = alloc_dev<float>(hp.hc_dim());

            logits = alloc_dev<float>((size_t)max_spec_win * hp.n_vocab);
            d_pick = alloc_dev<i32>(max_spec_win);
            d_history = alloc_dev<i32>(n_ctx);
            d_win = alloc_dev<i32>(max_spec_win);
            d_n_keep = alloc_dev<i32>(1);

            q8_scratch = alloc_dev<u8>(native_q8_1_bytes(max_in, max_spec_win));
            q8_shexp_scratch = alloc_dev<u8>(
                native_q8_1_bytes(hp.n_ff_shexp, max_spec_win));
            q8_il_scratch =
                alloc_dev<u8>(native_q8_1_il_bytes(max_in, max_spec_win));

            const size_t raw_eb =
                (size_t)std::min(max_t, embd_chunk_cap) *
                std::max<size_t>(m.embd_row_bytes, 64);
            for (int r = 0; r < io_ring; ++r)
            {
                if (m.tok_embd_host)
                    cuda_ok(cudaHostAlloc(&h_embd_raw[r], raw_eb,
                                          cudaHostAllocDefault),
                            "q4 h_embd");
                cuda_ok(cudaEventCreateWithFlags(&embd_done[r],
                                                 cudaEventDisableTiming),
                        "q4 embd ev");
                embd_armed[r] = false;
                const size_t tok_ring_n =
                    (size_t)max_t *
                    (size_t)std::max(1, hp.ple_layer >= 0 ? hp.ple.n_heads : 1);
                cuda_ok(cudaHostAlloc(&h_tok_ring[r], tok_ring_n * sizeof(i32),
                                      cudaHostAllocDefault),
                        "q4 h_tok");
                cuda_ok(cudaHostAlloc(&h_pos_ring[r],
                                      (size_t)max_t * sizeof(i32),
                                      cudaHostAllocDefault),
                        "q4 h_pos");
                cuda_ok(cudaEventCreateWithFlags(&tok_done[r],
                                                 cudaEventDisableTiming),
                        "q4 tok ev");
                tok_armed[r] = false;
            }
            cuda_ok(cudaHostAlloc(&h_step_io, 64 * sizeof(i32),
                                  cudaHostAllocDefault),
                    "q4 h_step_io");

            if (hp.n_gdn_layers > 0)
            {
                std::vector<float *> h_st(hp.n_gdn_layers);
                std::vector<float *> h_cv(hp.n_gdn_layers);
                std::vector<const float *> h_qs(hp.n_gdn_layers);
                std::vector<const float *> h_as(hp.n_gdn_layers);
                std::vector<const float *> h_bs(hp.n_gdn_layers);
                std::vector<const float *> h_cw(hp.n_gdn_layers, nullptr);
                std::vector<const float *> h_dt(hp.n_gdn_layers, nullptr);
                std::vector<const float *> h_sa(hp.n_gdn_layers, nullptr);
                for (int g = 0; g < hp.n_gdn_layers; ++g)
                {
                    h_st[g] = gdn_state[g];
                    h_cv[g] = gdn_conv[g];
                    h_qs[g] = gdn_qkv_save[g];
                    h_as[g] = gdn_alpha_save[g];
                    h_bs[g] = gdn_beta_save[g];
                }
                for (int li = 0; li < hp.n_layer; ++li)
                {
                    const layer_t &L = m.layers[li];
                    if (L.recurrent && L.gdn_idx >= 0)
                    {
                        h_cw[L.gdn_idx] = L.conv_w;
                        h_dt[L.gdn_idx] = L.dt_bias;
                        h_sa[L.gdn_idx] = L.ssm_a;
                    }
                }
                auto up_ptrs = [&]<class P>(const std::vector<P> &src) -> P *
                {
                    P *d = nullptr;
                    const size_t nb = src.size() * sizeof(P);
                    cuda_ok(cudaMalloc(&d, nb), "q4 gdn ptrs alloc");
                    vram_bytes += nb;
                    cuda_ok(cudaMemcpyAsync(d, src.data(), nb,
                                            cudaMemcpyHostToDevice, stream),
                            "q4 gdn ptrs");
                    return d;
                };
                d_gdn_states = up_ptrs(h_st);
                d_gdn_convs = up_ptrs(h_cv);
                d_gdn_qkv_saves = up_ptrs(h_qs);
                d_gdn_alpha_saves = up_ptrs(h_as);
                d_gdn_beta_saves = up_ptrs(h_bs);
                d_conv_ws = up_ptrs(h_cw);
                d_dt_biases = up_ptrs(h_dt);
                d_ssm_as = up_ptrs(h_sa);
            }
            cuda_ok(cudaDeviceSynchronize(), "q4 state init sync");
        }

        fn ensure_prefill_scratch(const model_t &m, expert_cache &ec,
                                  cudaStream_t stream) -> void
        {
            if (!prefill_elastic || prefill_mapped)
                return;
            const hparams &hp = m.hp;
            const size_t want_rh =
                (size_t)max_t * hp.hc_dim() * sizeof(float);
            const size_t want_xn = want_rh;
            const size_t want_mx = (size_t)max_t * hp.n_embd * sizeof(float);
            const size_t want_sb = want_mx;
            const size_t want_w16 = w_f16_max_elems * sizeof(u16);
            const size_t want_x16 = x_f16_max_elems * sizeof(u16);
            const size_t deficit =
                scratch_map.short_of(prefill_arena_bytes) +
                res_hc_map.short_of(want_rh) + xn_map.short_of(want_xn) +
                mixed_map.short_of(want_mx) + sub_out_map.short_of(want_sb) +
                w_f16_map.short_of(want_w16) + x_f16_map.short_of(want_x16) +
                ec.pf_stage_short_of();
            if (deficit > 0)
            {
                size_t free_b = 0, total_b = 0;
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "q4 pf meminfo");
                const size_t margin = 160u << 20;
                if (free_b < deficit + margin)
                    ec.shrink_vram(deficit + margin - free_b, stream);
            }
            auto grow = [&](elastic_t &em, size_t want)
            {
                const size_t b0 = em.mapped;
                if (!em.resize(want))
                {
                    ec.shrink_vram(em.short_of(want) + (64u << 20), stream);
                    if (!em.resize(want))
                        throw std::runtime_error(
                            "qwen4: out of VRAM mapping prefill scratch");
                }
                vram_bytes += em.mapped - b0;
            };
            grow(scratch_map, prefill_arena_bytes);
            grow(res_hc_map, want_rh);
            grow(xn_map, want_xn);
            grow(mixed_map, want_mx);
            grow(sub_out_map, want_sb);
            grow(w_f16_map, want_w16);
            grow(x_f16_map, want_x16);
            w_f16_elems = w_f16_max_elems;
            x_f16_elems = x_f16_max_elems;
            prefill_mapped = true;
            bind_arena_views(m, max_t, &ec);
            ec.ensure_pf_stage(stream);
        }

        fn release_prefill_scratch(const model_t &m, expert_cache &ec,
                                   size_t reserve_bytes,
                                   cudaStream_t stream) -> void
        {
            if (!prefill_elastic || !prefill_mapped)
                return;
            cuda_ok(cudaStreamSynchronize(stream), "q4 pf rel sync");
            ec.release_pf_stage();
            const hparams &hp = m.hp;
            bind_arena_views(m, max_spec_win, &ec);
            auto shrink = [&](elastic_t &em, size_t want)
            {
                const size_t b0 = em.mapped;
                em.resize(want);
                if (b0 >= em.mapped)
                    vram_bytes -= (b0 - em.mapped);
            };
            shrink(w_f16_map, 0);
            shrink(x_f16_map, x_f16_dec_elems * sizeof(u16));
            shrink(scratch_map, decode_arena_bytes);
            shrink(res_hc_map,
                   (size_t)max_spec_win * hp.hc_dim() * sizeof(float));
            shrink(xn_map, (size_t)max_spec_win * hp.hc_dim() * sizeof(float));
            shrink(mixed_map,
                   (size_t)max_spec_win * hp.n_embd * sizeof(float));
            shrink(sub_out_map,
                   (size_t)max_spec_win * hp.n_embd * sizeof(float));
            w_f16_elems = 0;
            x_f16_elems = x_f16_map.mapped / sizeof(u16);
            prefill_mapped = false;
            ec.grow_vram(reserve_bytes, stream);
        }

        fn ensure_attn_scratch(size_t need) -> void
        {
            if (need <= attn_scratch_bytes)
                return;
            if (attn_scratch)
            {
                cudaFree(attn_scratch);
                vram_bytes -= attn_scratch_bytes;
                attn_scratch = nullptr;
            }
            cuda_ok(cudaMalloc(&attn_scratch, need), "q4 attn scratch");
            vram_bytes += need;
            attn_scratch_bytes = need;
        }

        fn ensure_kv_rows(const hparams &hp, int need_rows, expert_cache &ec,
                          cudaStream_t stream) -> void
        {
            if (!kv_elastic || need_rows <= kv_mapped_rows)
                return;
            const int step = 2048;
            const int target =
                std::min(n_ctx, ((need_rows + step - 1) / step) * step);
            const size_t kv_b = (size_t)target * kv_row_bytes;
            const size_t idx_b =
                (size_t)std::max(1, (target + hp.idx_pool - 1) / hp.idx_pool) *
                hp.idx_dim * sizeof(u16);
            size_t deficit = 0;
            for (int a = 0; a < hp.n_attn_layers; ++a)
            {
                if (a == mtp_attn_idx)
                    continue;
                deficit += k_map[a].short_of(kv_b);
                deficit += v_map[a].short_of(kv_b);
                deficit += idx_map[a].short_of(idx_b);
            }
            if (deficit > 0)
            {
                size_t free_b = 0, total_b = 0;
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "q4 kv meminfo");
                const size_t margin = (size_t)144u << 20;
                if (free_b < deficit + margin)
                    ec.shrink_vram(deficit + margin - free_b, stream);
                for (int a = 0; a < hp.n_attn_layers; ++a)
                {
                    if (a == mtp_attn_idx)
                        continue;
                    const size_t kb0 = k_map[a].mapped;
                    const size_t vb0 = v_map[a].mapped;
                    const size_t ib0 = idx_map[a].mapped;
                    auto grow = [&](elastic_t &em, size_t want)
                    {
                        if (em.resize(want))
                            return;
                        ec.shrink_vram(em.short_of(want) + ((size_t)64u << 20),
                                       stream);
                        if (!em.resize(want))
                            throw std::runtime_error(
                                "qwen4: out of VRAM growing KV to " +
                                std::to_string(target));
                    };
                    grow(k_map[a], kv_b);
                    grow(v_map[a], kv_b);
                    grow(idx_map[a], idx_b);
                    if (idx_map[a].mapped > ib0)
                        cuda_ok(cudaMemsetAsync(idx_map[a].base + ib0, 0,
                                                idx_map[a].mapped - ib0,
                                                stream),
                                "q4 z idx grow");
                    vram_bytes += (k_map[a].mapped - kb0) +
                                  (v_map[a].mapped - vb0) +
                                  (idx_map[a].mapped - ib0);
                }
            }
            kv_mapped_rows = target;
        }

        fn reset_recurrent(const hparams &hp, cudaStream_t stream) -> void
        {
            const size_t gdn_sb = (size_t)hp.ssm_v_heads * hp.ssm_state *
                                  hp.ssm_state * sizeof(float);
            const size_t gdn_cb =
                (size_t)(hp.ssm_conv_k - 1) * hp.conv_dim() * sizeof(float);
            for (int g = 0; g < hp.n_gdn_layers; ++g)
            {
                cuda_ok(cudaMemsetAsync(gdn_state[g], 0, gdn_sb, stream),
                        "q4 rst gdn");
                cuda_ok(cudaMemsetAsync(gdn_conv[g], 0, gdn_cb, stream),
                        "q4 rst conv");
            }
            if (ple_hist)
            {
                const int hist = (hp.ple.conv_kernel - 1) * hp.ple.ngram_size;
                cuda_ok(cudaMemsetAsync(
                            ple_hist, 0,
                            (size_t)hist * hp.hc_dim() * sizeof(float), stream),
                        "q4 rst ple");
            }
        }
    };

    il fn q8_imma_mat_ok(const mat_t &w) -> bool
    {
        return w.data != nullptr && w.type == 8 && w.bf16_data == nullptr &&
               w.n_in >= 128 && (w.n_in & 127) == 0 && q4_use_q8_0_imma();
    }

    il fn mm_run(const mat_t &w, const float *x, float *y, int n_tokens,
                 state_t &s, cudaStream_t stream, bool x_bf16_ready = false,
                 bool x_q8_ready = false) -> void
    {
        if (n_tokens > 8 && s.x_f16_scratch && q8_imma_mat_ok(w))
        {
            if (x_q8_ready && (size_t)n_tokens * w.n_in <= s.x_f16_elems)
            {
                q4_gemm_q8_0(w.data, w.p_qs, w.p_d, s.x_f16_scratch, y,
                             w.n_in, w.n_out, n_tokens, stream);
                return;
            }
            const int step =
                std::max(1, (int)(s.x_f16_elems / (size_t)w.n_in));
            if (step >= 16)
            {
                for (int t0 = 0; t0 < n_tokens; t0 += step)
                {
                    const int nt = std::min(step, n_tokens - t0);
                    quantize_q8_1_rows(x + (size_t)t0 * w.n_in, nt, w.n_in,
                                       s.x_f16_scratch, stream);
                    q4_gemm_q8_0(w.data, w.p_qs, w.p_d, s.x_f16_scratch,
                                 y + (size_t)t0 * w.n_out, w.n_in, w.n_out,
                                 nt, stream);
                }
                return;
            }
        }
        const void *w_bf16 =
            w.type == 30 ? w.data : (n_tokens > 8 ? w.bf16_data : nullptr);
        if (w_bf16)
        {
            if (x_bf16_ready && n_tokens > 8 && s.cublas && s.x_f16_scratch &&
                q4_has_bf16_tc() && (size_t)n_tokens * w.n_in <= s.x_f16_elems)
            {
                q4_gemm_bf16(s.cublas, w_bf16, s.x_f16_scratch, y, w.n_in,
                             w.n_out, n_tokens);
                return;
            }
            const int step = std::max(1, (int)(s.x_f16_elems / (size_t)w.n_in));
            if (n_tokens > 8 && s.cublas && s.w_f16_scratch &&
                s.x_f16_scratch && !q4_has_bf16_tc() &&
                (size_t)w.n_in * w.n_out <= s.w_f16_elems)
            {
                q4_bf16_to_f16(w_bf16, s.w_f16_scratch,
                               (size_t)w.n_in * w.n_out, stream);
                for (int t0 = 0; t0 < n_tokens; t0 += step)
                {
                    const int nt = std::min(step, n_tokens - t0);
                    q4_f32_to_f16(x + (size_t)t0 * w.n_in, s.x_f16_scratch,
                                  (size_t)nt * w.n_in, stream);
                    q4_gemm_f16(s.cublas, s.w_f16_scratch, s.x_f16_scratch,
                                y + (size_t)t0 * w.n_out, w.n_in, w.n_out, nt);
                }
                return;
            }
            for (int t0 = 0; t0 < n_tokens; t0 += step)
            {
                const int nt = std::min(step, n_tokens - t0);
                q4_bf16_mm(w_bf16, x + (size_t)t0 * w.n_in,
                           y + (size_t)t0 * w.n_out, w.n_in, w.n_out, nt,
                           s.cublas, s.x_f16_scratch, stream);
            }
            return;
        }
        if (w.type == 1)
        {
            const int step = std::max(1, (int)(s.x_f16_elems / (size_t)w.n_in));
            for (int t0 = 0; t0 < n_tokens; t0 += step)
            {
                const int nt = std::min(step, n_tokens - t0);
                q4_f16_mm(w.data, x + (size_t)t0 * w.n_in,
                          y + (size_t)t0 * w.n_out, w.n_in, w.n_out, nt,
                          s.cublas, s.x_f16_scratch, stream);
            }
            return;
        }
        if (w.type == 0)
        {
            q4_f32_mm(static_cast<const float *>(w.data), x, y, w.n_in, w.n_out,
                      n_tokens, s.cublas, stream);
            return;
        }
        if (n_tokens > 8 && ((size_t)w.n_in * w.n_out) <= s.w_f16_elems &&
            (w.n_in % 32 == 0))
        {
            const int step = std::max(1, (int)(s.x_f16_elems / (size_t)w.n_in));
            if (q4_has_bf16_tc() && dequant_bf16_supported(w.type))
            {
                dequant_bf16(w.type, w.data, 0, w.n_out, w.n_in,
                             static_cast<u16 *>(s.w_f16_scratch), stream);
                if (x_bf16_ready && (size_t)n_tokens * w.n_in <= s.x_f16_elems)
                {
                    q4_gemm_bf16(s.cublas, s.w_f16_scratch, s.x_f16_scratch, y,
                                 w.n_in, w.n_out, n_tokens);
                    return;
                }
                for (int t0 = 0; t0 < n_tokens; t0 += step)
                {
                    const int nt = std::min(step, n_tokens - t0);
                    q4_f32_to_bf16(x + (size_t)t0 * w.n_in, s.x_f16_scratch,
                                   (size_t)nt * w.n_in, stream);
                    q4_gemm_bf16(s.cublas, s.w_f16_scratch, s.x_f16_scratch,
                                 y + (size_t)t0 * w.n_out, w.n_in, w.n_out, nt);
                }
                return;
            }
            if (dequant_bf16_supported(w.type) || iq_supported(w.type))
            {
                dequant_f16(w.type, w.data, 0, w.n_out, w.n_in,
                            static_cast<u16 *>(s.w_f16_scratch), stream);
                for (int t0 = 0; t0 < n_tokens; t0 += step)
                {
                    const int nt = std::min(step, n_tokens - t0);
                    q4_f32_to_f16(x + (size_t)t0 * w.n_in, s.x_f16_scratch,
                                  (size_t)nt * w.n_in, stream);
                    q4_gemm_f16(s.cublas, s.w_f16_scratch, s.x_f16_scratch,
                                y + (size_t)t0 * w.n_out, w.n_in, w.n_out, nt);
                }
                return;
            }
        }
        if (native_mmvq_supported(w.type))
        {
            for (int t0 = 0; t0 < n_tokens; t0 += 8)
            {
                const int nt = std::min(8, n_tokens - t0);
                const float *xt = x + (size_t)t0 * w.n_in;
                float *yt = y + (size_t)t0 * w.n_out;
                if (nt >= 2 && native_mmvq_il_supported(w.type, nt, w.n_out))
                {
                    native_quantize_q8_1_il(xt, s.q8_scratch, s.q8_il_scratch,
                                            w.n_in, nt, stream);
                    native_mmvq_il(w.type, w.data, s.q8_scratch,
                                   s.q8_il_scratch, yt, w.n_in, w.n_out, nt,
                                   stream);
                }
                else
                {
                    native_quantize_q8_1(xt, s.q8_scratch, w.n_in, nt, stream);
                    native_mmvq(w.type, w.data, s.q8_scratch, yt, w.n_in,
                                w.n_out, nt, stream);
                }
            }
            return;
        }
        if (iq_supported(w.type))
        {
            for (int t0 = 0; t0 < n_tokens; t0 += 8)
            {
                const int nt = std::min(8, n_tokens - t0);
                quantize_q8_1_rows(x + (size_t)t0 * w.n_in, nt, w.n_in,
                                   s.q8_scratch, stream);
                iq_mmvq(w.type, w.data, s.q8_scratch, y + (size_t)t0 * w.n_out,
                        w.n_in, w.n_out, nt, stream);
            }
            return;
        }
        throw std::runtime_error("qwen4: unsupported mat type " +
                                 std::to_string(w.type));
    }

    struct mm_job_t
    {
        const mat_t *w = nullptr;
        float *y = nullptr;
    };

    il fn mm_run_same_x(const mm_job_t *jobs, int n_jobs, const float *x,
                        int n_tokens, state_t &s, cudaStream_t stream,
                        const NativeMvF32 *f32 = nullptr, int n_f32 = 0,
                        bool *f32_done = nullptr) -> void
    {
        if (n_jobs <= 0)
            return;
        if (n_tokens > 8)
        {
            const bool bf16_tc = q4_has_bf16_tc();
            const int n_in = jobs[0].w->n_in;
            const bool fits_x = (size_t)n_tokens * n_in <= s.x_f16_elems;
            int x_mode = 0;
            for (int i = 0; i < n_jobs; ++i)
            {
                const mat_t &w = *jobs[i].w;
                const void *w_bf16 = w.type == 30 ? w.data : w.bf16_data;
                if (fits_x && w.n_in == n_in && q8_imma_mat_ok(w))
                {
                    if (x_mode != 3)
                    {
                        quantize_q8_1_rows(x, n_tokens, n_in, s.x_f16_scratch,
                                           stream);
                        x_mode = 3;
                    }
                    q4_gemm_q8_0(w.data, w.p_qs, w.p_d, s.x_f16_scratch,
                                 jobs[i].y, w.n_in, w.n_out, n_tokens, stream);
                }
                else if (bf16_tc && fits_x && w.n_in == n_in &&
                         w_bf16 != nullptr)
                {
                    if (x_mode != 2)
                    {
                        q4_f32_to_bf16(x, s.x_f16_scratch,
                                       (size_t)n_tokens * n_in, stream);
                        x_mode = 2;
                    }
                    q4_gemm_bf16(s.cublas, w_bf16, s.x_f16_scratch, jobs[i].y,
                                 w.n_in, w.n_out, n_tokens);
                }
                else if (!bf16_tc && fits_x && w.n_in == n_in && w.type == 30 &&
                         s.cublas && s.w_f16_scratch &&
                         ((size_t)w.n_in * w.n_out) <= s.w_f16_elems)
                {
                    if (x_mode != 1)
                    {
                        q4_f32_to_f16(x, s.x_f16_scratch,
                                      (size_t)n_tokens * n_in, stream);
                        x_mode = 1;
                    }
                    q4_bf16_to_f16(w.data, s.w_f16_scratch,
                                   (size_t)w.n_in * w.n_out, stream);
                    q4_gemm_f16(s.cublas, s.w_f16_scratch, s.x_f16_scratch,
                                jobs[i].y, w.n_in, w.n_out, n_tokens);
                }
                else if (fits_x && w.n_in == n_in && w.type == 1)
                {
                    if (x_mode != 1)
                    {
                        q4_f32_to_f16(x, s.x_f16_scratch,
                                      (size_t)n_tokens * n_in, stream);
                        x_mode = 1;
                    }
                    q4_gemm_f16(s.cublas, w.data, s.x_f16_scratch, jobs[i].y,
                                w.n_in, w.n_out, n_tokens);
                }
                else if (bf16_tc && fits_x && w.n_in == n_in && w.type != 0 &&
                         w.type != 1 && dequant_bf16_supported(w.type) &&
                         ((size_t)w.n_in * w.n_out) <= s.w_f16_elems &&
                         (w.n_in % 32 == 0))
                {
                    if (x_mode != 2)
                    {
                        q4_f32_to_bf16(x, s.x_f16_scratch,
                                       (size_t)n_tokens * n_in, stream);
                        x_mode = 2;
                    }
                    dequant_bf16(w.type, w.data, 0, w.n_out, w.n_in,
                                 static_cast<u16 *>(s.w_f16_scratch), stream);
                    q4_gemm_bf16(s.cublas, s.w_f16_scratch, s.x_f16_scratch,
                                 jobs[i].y, w.n_in, w.n_out, n_tokens);
                }
                else if (fits_x && w.n_in == n_in && w.type != 30 &&
                         w.type != 0 && w.type != 1 &&
                         (dequant_bf16_supported(w.type) ||
                          iq_supported(w.type)) &&
                         ((size_t)w.n_in * w.n_out) <= s.w_f16_elems &&
                         (w.n_in % 32 == 0))
                {
                    if (x_mode != 1)
                    {
                        q4_f32_to_f16(x, s.x_f16_scratch,
                                      (size_t)n_tokens * n_in, stream);
                        x_mode = 1;
                    }
                    dequant_f16(w.type, w.data, 0, w.n_out, w.n_in,
                                static_cast<u16 *>(s.w_f16_scratch), stream);
                    q4_gemm_f16(s.cublas, s.w_f16_scratch, s.x_f16_scratch,
                                jobs[i].y, w.n_in, w.n_out, n_tokens);
                }
                else
                {
                    mm_run(w, x, jobs[i].y, n_tokens, s, stream);
                    x_mode = 0;
                }
            }
            return;
        }
        bool any_nat = false;
        bool any_il = false;
        int n_in = 0;
        int nat_cnt = 0;
        int first_nat_ty = -1;
        bool all_same_nat = true;
        for (int i = 0; i < n_jobs; ++i)
        {
            const mat_t &w = *jobs[i].w;
            if (native_mmvq_supported(w.type))
            {
                if (!any_nat)
                {
                    any_nat = true;
                    n_in = w.n_in;
                    first_nat_ty = w.type;
                }
                else if (w.type != first_nat_ty || w.n_in != n_in)
                    all_same_nat = false;
                ++nat_cnt;
                if (n_tokens >= 2 &&
                    native_mmvq_il_supported(w.type, n_tokens, w.n_out))
                    any_il = true;
            }
        }
        const bool prefer_grp_cols =
            any_nat && n_tokens >= 2 && n_tokens <= 8 && nat_cnt >= 2 &&
            all_same_nat && (n_in % 256) == 0 && n_in <= 4096 &&
            (size_t)n_tokens * (size_t)(n_in / 32) * 36u <= 49152u &&
            (first_nat_ty == 8 || first_nat_ty == 12 || first_nat_ty == 13 ||
             first_nat_ty == 14 || first_nat_ty == 20 || first_nat_ty == 23);
        if (any_nat)
        {
            if (any_il && !prefer_grp_cols)
                native_quantize_q8_1_il(x, s.q8_scratch, s.q8_il_scratch, n_in,
                                        n_tokens, stream);
            else
            {
                any_il = false;
                native_quantize_q8_1(x, s.q8_scratch, n_in, n_tokens, stream);
            }
        }
        bool done[8] = {};
        if (n_tokens >= 1 && n_tokens <= 8 && any_nat)
        {
            for (int i = 0; i < n_jobs; ++i)
            {
                if (done[i])
                    continue;
                const mat_t &w = *jobs[i].w;
                if (!native_mmvq_supported(w.type) || w.n_in != n_in)
                    continue;
                NativeMv mv[8];
                int idx[8];
                int cnt = 0;
                for (int j = i; j < n_jobs && cnt < 8; ++j)
                {
                    if (done[j])
                        continue;
                    const mat_t &o = *jobs[j].w;
                    if (o.type == w.type && o.n_in == n_in)
                    {
                        mv[cnt] = {o.data, s.q8_scratch, jobs[j].y, o.n_out};
                        idx[cnt++] = j;
                    }
                }
                if (n_tokens == 1)
                {
                    const bool ride =
                        f32 && n_f32 > 0 && f32_done && !*f32_done;
                    if (cnt >= 2 || ride)
                    {
                        if (native_mmvq_group(w.type, mv, cnt, n_in, stream,
                                              ride ? f32 : nullptr,
                                              ride ? n_f32 : 0))
                        {
                            for (int k = 0; k < cnt; ++k)
                                done[idx[k]] = true;
                            if (ride)
                                *f32_done = true;
                        }
                    }
                }
                else if (cnt >= 2)
                {
                    if (native_mmvq_group_cols(w.type, mv, cnt, n_in, n_tokens,
                                               stream))
                    {
                        for (int k = 0; k < cnt; ++k)
                            done[idx[k]] = true;
                    }
                }
            }
        }
        for (int i = 0; i < n_jobs; ++i)
        {
            if (done[i])
                continue;
            const mat_t &w = *jobs[i].w;
            if (any_nat && native_mmvq_supported(w.type) && w.n_in == n_in)
            {
                if (any_il && n_tokens >= 2 &&
                    native_mmvq_il_supported(w.type, n_tokens, w.n_out))
                    native_mmvq_il(w.type, w.data, s.q8_scratch,
                                   s.q8_il_scratch, jobs[i].y, w.n_in, w.n_out,
                                   n_tokens, stream);
                else
                    native_mmvq(w.type, w.data, s.q8_scratch, jobs[i].y, w.n_in,
                                w.n_out, n_tokens, stream);
            }
            else
                mm_run(w, x, jobs[i].y, n_tokens, s, stream);
        }
    }

    il fn hc_q8_ok(const hc_weights &hc, bool want_inj, int n_tokens,
                   const hparams &hp) -> bool
    {
        const mat_t &wd = hc.down_inj.data ? hc.down_inj : hc.down;
        return n_tokens >= 1 && n_tokens <= max_spec_win && wd.data &&
               wd.type == 8 && hc.up.data && hc.up.type == 8 &&
               (hc.down_inj.data || !hc.inj.data || !want_inj) &&
               hp.hc <= 8 && hp.hc_lr <= 512 && (hp.n_embd & 31) == 0 &&
               (hp.hc_dim() & 127) == 0 && (hp.hc_lr & 127) == 0;
    }

    il fn hc_bf16_x_ok(const hc_weights &hc, int n_tokens, const hparams &hp,
                       const state_t &s) -> bool
    {
        const mat_t &wd = hc.down_inj.data ? hc.down_inj : hc.down;
        if (n_tokens <= 8 || !q4_has_bf16_tc() || !wd.data ||
            (size_t)n_tokens * hp.hc_dim() > s.x_f16_elems)
            return false;
        return wd.type == 30 || wd.bf16_data != nullptr ||
               (wd.type != 0 && wd.type != 1 &&
                dequant_bf16_supported(wd.type) &&
                ((size_t)wd.n_in * wd.n_out) <= s.w_f16_elems &&
                (wd.n_in % 32 == 0));
    }

    il fn hc_imma_x_ok(const hc_weights &hc, int n_tokens, const hparams &hp,
                       const state_t &s) -> bool
    {
        const mat_t &wd = hc.down_inj.data ? hc.down_inj : hc.down;
        return n_tokens > 8 && q8_imma_mat_ok(wd) &&
               (!hc.down_inj.data && hc.inj.data ? q8_imma_mat_ok(hc.inj)
                                                 : true) &&
               (size_t)n_tokens * hp.hc_dim() <= s.x_f16_elems;
    }

    il fn hc_mix_run(const hc_weights &hc, const float *res_hc, float *xn,
                     float *mixed_out, float *inj_out, int n_tokens,
                     const hparams &hp, state_t &s, bool already_normed,
                     cudaStream_t stream, bool xq_ready = false,
                     bool xbf16_ready = false) -> void
    {
        const mat_t &wd = hc.down_inj.data ? hc.down_inj : hc.down;
        const bool q8_ok = hc_q8_ok(hc, inj_out != nullptr, n_tokens, hp);
        if (!already_normed)
        {
            const bool want_imma =
                !q8_ok && hc_imma_x_ok(hc, n_tokens, hp, s);
            const bool want_bf =
                !q8_ok && !want_imma && hc_bf16_x_ok(hc, n_tokens, hp, s);
            q4_hc_norm(res_hc, hc.norm, xn, hp.n_embd, hp.hc, n_tokens, hp.eps,
                       stream,
                       q8_ok ? s.q8_scratch
                             : (want_imma ? s.x_f16_scratch : nullptr),
                       want_bf ? s.x_f16_scratch : nullptr);
            xq_ready = want_imma;
            xbf16_ready = want_bf;
        }
        if (q8_ok)
        {
            if (already_normed && !xq_ready)
                native_quantize_q8_1(xn, s.q8_scratch, hp.hc_dim(), n_tokens,
                                     stream);
            q4_hc_mix_q8_0(wd.data, hc.up.data, xn, s.q8_scratch, s.lo,
                           hc.down_inj.data ? inj_out : nullptr, mixed_out,
                           hp.n_embd, hp.hc, hp.hc_lr, n_tokens, stream,
                           wd.p_qs, wd.p_d, hc.up.p_qs, hc.up.p_d);
            return;
        }
        const bool fused_ok =
            n_tokens >= 1 && n_tokens <= 8 && wd.data && wd.type == 30 &&
            hc.up.data && hc.up.type == 30 &&
            (hc.down_inj.data || !hc.inj.data || !inj_out) && hp.hc <= 8 &&
            hp.hc_lr <= 512 && (hp.hc_dim() & 7) == 0 && (hp.hc_lr & 7) == 0 &&
            ((((uintptr_t)wd.data | (uintptr_t)hc.up.data) & 15u) == 0);
        if (fused_ok)
        {
            q4_hc_mix_bf16(wd.data, hc.up.data, xn, s.lo,
                           hc.down_inj.data ? inj_out : nullptr, mixed_out,
                           hp.n_embd, hp.hc, hp.hc_lr, n_tokens, stream);
            return;
        }
        const bool up_bf_ok =
            n_tokens > 8 && q4_has_bf16_tc() && s.cublas && s.x_f16_scratch &&
            (hc.up.type == 30 || hc.up.bf16_data != nullptr) &&
            (size_t)n_tokens * hp.hc_lr <= s.x_f16_elems;
        if (hc.down_inj.data)
        {
            mm_run(hc.down_inj, xn, s.lo_inj, n_tokens, s, stream, xbf16_ready,
                   xq_ready);
            q4_hc_down_silu(s.lo_inj, s.lo, inj_out, hp.hc_lr, hp.hc, n_tokens,
                            true, stream, up_bf_ok ? s.x_f16_scratch : nullptr);
        }
        else
        {
            mm_run(hc.down, xn, s.lo, n_tokens, s, stream, xbf16_ready,
                   xq_ready);
            if (hc.inj.data && inj_out)
                mm_run(hc.inj, xn, inj_out, n_tokens, s, stream, xbf16_ready,
                       xq_ready);
            q4_hc_down_silu(nullptr, s.lo,
                            hc.inj.data ? inj_out : nullptr, hp.hc_lr, hp.hc,
                            n_tokens, false, stream,
                            up_bf_ok ? s.x_f16_scratch : nullptr);
        }
        mm_run(hc.up, s.lo, s.gate, n_tokens, s, stream, up_bf_ok);
        q4_hc_gate_mix(xn, s.gate, mixed_out, hp.n_embd, hp.hc, n_tokens,
                       stream);
    }

    il fn build_draft_proxy(model_t &m, state_t &s, cudaStream_t stream) -> void
    {
        if (!ink_head2_ok(m.output.type, m.hp.n_embd))
            return;
        const int n_in = m.hp.n_embd;
        const int n_vocab = m.hp.n_vocab;
        const int bits = 1;
        const size_t pbytes = ink_head_proxy_bytes(n_in, n_vocab, bits);
        cuda_ok(cudaMalloc(&m.draft_proxy, pbytes), "q4 draft proxy");
        m.vram_bytes += pbytes;
        const int slice = 4096;
        float *tmp = nullptr;
        cuda_ok(cudaMalloc(&tmp, (size_t)slice * n_in * sizeof(float)),
                "q4 draft proxy tmp");
        const size_t rb = iq_row_bytes(m.output.type, n_in);
        for (int r0 = 0; r0 < n_vocab; r0 += slice)
        {
            const int rn = std::min(slice, n_vocab - r0);
            iq_dequant_f32(m.output.type,
                           static_cast<const u8 *>(m.output.data) +
                               (size_t)r0 * rb,
                           (i64)rn * n_in, tmp, stream);
            ink_head_proxy(tmp, m.draft_proxy, n_in, r0, rn, stream, bits);
        }
        cuda_ok(cudaStreamSynchronize(stream), "q4 draft proxy sync");
        cudaFree(tmp);
        s.proxy_logits = s.alloc_dev<float>(n_vocab);
        s.proxy_aux = s.alloc_dev<int>(ink_head_aux_ints());
        cuda_ok(cudaDeviceSynchronize(), "q4 draft proxy dev sync");
    }

    il fn cache_bf16_dense_weights(model_t &m, cudaStream_t stream) -> void
    {
        const char *env = std::getenv("LITOR_Q4_BF16_CACHE");
        if ((env && *env == '0') || !q4_has_bf16_tc())
            return;
        std::vector<mat_t *> mats;
        auto add_mat = [&](mat_t &w)
        {
            if (w.data && !w.bf16_data && !w.p_qs && w.type != 0 &&
                w.type != 1 && w.type != 30 && w.n_in > 0 && w.n_out > 0 &&
                (w.n_in % 32 == 0) && dequant_bf16_supported(w.type))
                mats.push_back(&w);
        };
        auto add_hc = [&](hc_weights &hc)
        {
            add_mat(hc.down_inj);
            add_mat(hc.down);
            add_mat(hc.inj);
            add_mat(hc.up);
        };
        auto add_blk = [&](layer_t &L)
        {
            add_hc(L.hc_attn);
            add_hc(L.hc_ffn);
            add_mat(L.wqkv_z);
            add_mat(L.wqkv);
            add_mat(L.wqkv_gate);
            add_mat(L.ba_cat);
            add_mat(L.w_beta);
            add_mat(L.w_alpha);
            add_mat(L.ssm_out);
            add_mat(L.wq);
            add_mat(L.wk);
            add_mat(L.wv);
            add_mat(L.wo);
            add_mat(L.idx_q);
            add_mat(L.idx_k);
            add_mat(L.ple_key);
            add_mat(L.ple_val);
            add_mat(L.shexp_gate);
            add_mat(L.shexp_up);
            add_mat(L.shexp_down);
        };
        for (auto &L : m.layers)
            add_blk(L);
        add_hc(m.out_hc);
        if (m.mtp.on)
        {
            add_mat(m.mtp.eh_proj);
            add_blk(m.mtp.block);
            add_hc(m.mtp.hc_head);
        }
        if (mats.empty())
            return;
        auto align256 = [](size_t x) -> size_t
        { return (x + 255u) & ~size_t(255u); };
        size_t total_bytes = 0;
        for (mat_t *w : mats)
            total_bytes +=
                align256((size_t)w->n_in * (size_t)w->n_out * sizeof(u16));
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "q4 bf16 cache meminfo");
        const bool force = env && *env == '1';
        if (!force &&
            (total_b < (48ull << 30) || free_b <= total_bytes + (8ull << 30)))
            return;
        if (free_b <= total_bytes + (512ull << 20))
            return;
        u8 *arena = nullptr;
        if (cudaMalloc(&arena, total_bytes) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return;
        }
        m.dev_allocs.push_back(arena);
        m.vram_bytes += total_bytes;
        size_t off = 0;
        for (mat_t *w : mats)
        {
            u16 *dst = reinterpret_cast<u16 *>(arena + off);
            dequant_bf16(w->type, w->data, 0, w->n_out, w->n_in, dst, stream);
            w->bf16_data = dst;
            off += align256((size_t)w->n_in * (size_t)w->n_out * sizeof(u16));
        }
        cuda_ok(cudaStreamSynchronize(stream), "q4 bf16 cache sync");
    }

    struct engine_t
    {
        model_t &m;
        state_t &s;
        ple_reader &ple;
        expert_cache &ec;
        cudaStream_t stream;

        int spec_k = 0;
        float prune_min = 0.0f;
        bool prune_l2 = true;
        bool turbo_layer_guard = false;
        bool use_draft_proxy = false;
        bool graph_en = true;
        u64 graph_epoch = 0;
        u64 graph_ec_epoch = 0;
        u64 graph_mtp_ec_epoch = 0;
        size_t vram_reserve = 384u << 20;

        struct trunk_graph_key
        {
            int n_tokens = 0;
            int qsa_pools = 0;
            int compute_logits = 0;
            int logits_from = 0;
            int write_state = 0;
            fn operator<(const trunk_graph_key &o) const -> bool
            {
                return std::tie(n_tokens, qsa_pools, compute_logits,
                                logits_from, write_state) <
                       std::tie(o.n_tokens, o.qsa_pools, o.compute_logits,
                                o.logits_from, o.write_state);
            }
        };

        struct trunk_graph_slot
        {
            int runs = 0;
            litor::core::CapturedGraph pre;
            litor::core::CapturedGraph post;
        };

        struct mtp_graph_key
        {
            int h_sel = 0;
            int qsa_pools = 0;
            int head_mode = 0;
            fn operator<(const mtp_graph_key &o) const -> bool
            {
                return std::tie(h_sel, qsa_pools, head_mode) <
                       std::tie(o.h_sel, o.qsa_pools, o.head_mode);
            }
        };

        struct mtp_graph_slot
        {
            int runs = 0;
            litor::core::CapturedGraph g;
        };

        std::map<trunk_graph_key, trunk_graph_slot> trunk_graphs;
        std::map<mtp_graph_key, mtp_graph_slot> mtp_graphs;

        fn sync_graph_epochs() -> void
        {
            if (graph_epoch != s.scratch_epoch)
            {
                trunk_graphs.clear();
                mtp_graphs.clear();
                graph_epoch = s.scratch_epoch;
                graph_ec_epoch = ec.slot_epoch;
                graph_mtp_ec_epoch = ec.mtp_slot_epoch;
                return;
            }
            if (graph_ec_epoch != ec.slot_epoch)
            {
                trunk_graphs.clear();
                graph_ec_epoch = ec.slot_epoch;
            }
            if (graph_mtp_ec_epoch != ec.mtp_slot_epoch)
            {
                mtp_graphs.clear();
                graph_mtp_ec_epoch = ec.mtp_slot_epoch;
            }
        }

        fn qsa_pool_bucket(int max_p) const -> int
        {
            const int top_p = m.hp.idx_top_k / std::max(1, m.hp.idx_pool);
            const int raw = std::max(1, (max_p + 1) / std::max(1, m.hp.idx_pool));
            if (raw <= top_p)
                return top_p;
            return std::min(s.max_pools, ((raw + 1023) / 1024) * 1024);
        }

        fn all_trunk_vram(int n_tokens = 1) const -> bool
        {
            if (!graph_en || prof_on || m.hp.has_dense_attn)
                return false;
            for (int li = 0; li < m.hp.n_layer; ++li)
                if (!ec.fast_gpu_only(li, n_tokens))
                    return false;
            return true;
        }

        template <class Body>
        fn replay_graph(litor::core::CapturedGraph &g, Body &&body) -> bool
        {
            std::string err;
            if (!g.valid())
            {
                if (!g.begin(stream, err))
                    return false;
                body();
                if (!g.end(stream, err))
                    return false;
            }
            return g.launch(stream, err);
        }

        int cur_pos = 0;
        std::vector<i32> held_tokens;
        i32 last_tok = 0;
        bool has_mtp_kv = false;
        int mtp_kv_pos = 0;

        struct ckpt_t
        {
            bool valid = false;
            int pos = 0;
            int mtp_pos = 0;
            bool has_mtp = false;
            std::vector<i32> tokens;
            std::vector<std::vector<float>> gdn_state;
            std::vector<std::vector<float>> gdn_conv;
            std::vector<float> ple_hist;
            std::vector<std::vector<u16>> idx_ring;
            std::vector<float> h_nextn;
        };
        ckpt_t ckpt;

        fn save_ckpt() -> void
        {
            if (cur_pos < 32)
                return;
            const hparams &hp = m.hp;
            const size_t gdn_se =
                (size_t)hp.ssm_v_heads * hp.ssm_state * hp.ssm_state;
            const size_t gdn_ce =
                (size_t)(hp.ssm_conv_k - 1) * hp.conv_dim();
            ckpt.gdn_state.resize(hp.n_gdn_layers);
            ckpt.gdn_conv.resize(hp.n_gdn_layers);
            for (int g = 0; g < hp.n_gdn_layers; ++g)
            {
                ckpt.gdn_state[g].resize(gdn_se);
                ckpt.gdn_conv[g].resize(gdn_ce);
                cuda_ok(cudaMemcpyAsync(ckpt.gdn_state[g].data(),
                                        s.gdn_state[g], gdn_se * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "q4 ckpt sv gdn");
                cuda_ok(cudaMemcpyAsync(ckpt.gdn_conv[g].data(), s.gdn_conv[g],
                                        gdn_ce * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "q4 ckpt sv conv");
            }
            if (s.ple_hist)
            {
                const size_t pe =
                    (size_t)(hp.ple.conv_kernel - 1) * hp.ple.ngram_size *
                    hp.hc_dim();
                ckpt.ple_hist.resize(pe);
                cuda_ok(cudaMemcpyAsync(ckpt.ple_hist.data(), s.ple_hist,
                                        pe * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "q4 ckpt sv ple");
            }
            const size_t re = (size_t)s.idx_ring_rows * hp.idx_dim;
            ckpt.idx_ring.resize(hp.n_attn_layers);
            for (int a = 0; a < hp.n_attn_layers; ++a)
            {
                if (!s.idx_k_ring[a])
                    continue;
                ckpt.idx_ring[a].resize(re);
                cuda_ok(cudaMemcpyAsync(ckpt.idx_ring[a].data(),
                                        s.idx_k_ring[a], re * sizeof(u16),
                                        cudaMemcpyDeviceToHost, stream),
                        "q4 ckpt sv ring");
            }
            if (m.mtp.on)
            {
                ckpt.h_nextn.resize((size_t)hp.hc_dim());
                cuda_ok(cudaMemcpyAsync(ckpt.h_nextn.data(), s.h_nextn_save,
                                        (size_t)hp.hc_dim() * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "q4 ckpt sv h");
            }
            cuda_ok(cudaStreamSynchronize(stream), "q4 ckpt sv sync");
            ckpt.pos = cur_pos;
            ckpt.mtp_pos = mtp_kv_pos;
            ckpt.has_mtp = has_mtp_kv;
            ckpt.tokens = held_tokens;
            ckpt.valid = true;
        }

        fn restore_ckpt() -> void
        {
            const hparams &hp = m.hp;
            const size_t gdn_se =
                (size_t)hp.ssm_v_heads * hp.ssm_state * hp.ssm_state;
            const size_t gdn_ce =
                (size_t)(hp.ssm_conv_k - 1) * hp.conv_dim();
            for (int g = 0; g < hp.n_gdn_layers; ++g)
            {
                cuda_ok(cudaMemcpyAsync(s.gdn_state[g],
                                        ckpt.gdn_state[g].data(),
                                        gdn_se * sizeof(float),
                                        cudaMemcpyHostToDevice, stream),
                        "q4 ckpt rs gdn");
                cuda_ok(cudaMemcpyAsync(s.gdn_conv[g], ckpt.gdn_conv[g].data(),
                                        gdn_ce * sizeof(float),
                                        cudaMemcpyHostToDevice, stream),
                        "q4 ckpt rs conv");
            }
            if (s.ple_hist && !ckpt.ple_hist.empty())
                cuda_ok(cudaMemcpyAsync(s.ple_hist, ckpt.ple_hist.data(),
                                        ckpt.ple_hist.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, stream),
                        "q4 ckpt rs ple");
            const size_t re = (size_t)s.idx_ring_rows * hp.idx_dim;
            for (int a = 0; a < hp.n_attn_layers; ++a)
            {
                if (!s.idx_k_ring[a] || ckpt.idx_ring[a].empty())
                    continue;
                cuda_ok(cudaMemcpyAsync(s.idx_k_ring[a],
                                        ckpt.idx_ring[a].data(),
                                        re * sizeof(u16),
                                        cudaMemcpyHostToDevice, stream),
                        "q4 ckpt rs ring");
            }
            if (m.mtp.on && !ckpt.h_nextn.empty())
                cuda_ok(cudaMemcpyAsync(s.h_nextn_save, ckpt.h_nextn.data(),
                                        ckpt.h_nextn.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, stream),
                        "q4 ckpt rs h");
            cur_pos = ckpt.pos;
            mtp_kv_pos = ckpt.mtp_pos;
            has_mtp_kv = ckpt.has_mtp;
            held_tokens = ckpt.tokens;
        }

        bool prof_on = false;
        double prof_hc_ms = 0.0;
        double prof_gdn_ms = 0.0;
        double prof_attn_ms = 0.0;
        double prof_ple_ms = 0.0;
        double prof_shexp_ms = 0.0;
        double prof_head_ms = 0.0;
        double prof_mtp_ms = 0.0;
        double prof_commit_ms = 0.0;

        fn prof_mark(double &acc, steady::time_point t0, const char *tag,
                     int li = -1, int nt = -1) -> void
        {
            if (!prof_on)
                return;
            const cudaError_t e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess)
            {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%s (li=%d nt=%d)", tag, li, nt);
                cuda_ok(e, buf);
            }
            acc += 1e3 * seconds(t0, steady::now());
        }

        fn prof_reset() -> void
        {
            prof_hc_ms = prof_gdn_ms = prof_attn_ms = prof_ple_ms = 0.0;
            prof_shexp_ms = prof_head_ms = prof_mtp_ms = prof_commit_ms = 0.0;
            ec.prof_route_ms = ec.prof_hits_ms = ec.prof_miss_ms = 0.0;
        }

        struct gen_res
        {
            std::vector<i32> tokens;
            double prompt_ms = 0.0;
            double decode_ms = 0.0;
            int prompt_read = 0;
            int reused = 0;
            int steps = 0;
            i64 drafts_offered = 0;
            i64 drafts_accepted = 0;
            const char *finish = "length";
        };

        engine_t(model_t &m_, state_t &s_, ple_reader &ple_, expert_cache &ec_,
                 cudaStream_t st_)
            : m(m_), s(s_), ple(ple_), ec(ec_), stream(st_)
        {
        }

        std::vector<i32> ple_prev_buf;
        std::vector<u32> ple_rows_buf;

        fn reset_session() -> void
        {
            cur_pos = 0;
            mtp_kv_pos = 0;
            has_mtp_kv = false;
            held_tokens.clear();
            s.reset_recurrent(m.hp, stream);
        }

        fn issue_ple_for(const i32 *ids, int first_pos, int n_tokens,
                         const std::vector<i32> &prefix) -> void
        {
            const hparams &hp = m.hp;
            if (hp.ple_layer < 0)
                return;
            const int n_prev = hp.ple.ngram_size - 1;
            ple_prev_buf.assign((size_t)n_tokens * n_prev, -1);
            for (int i = 0; i < n_tokens; ++i)
            {
                const int p = first_pos + i;
                for (int k = 0; k < n_prev; ++k)
                {
                    const int src_p = p - n_prev + k;
                    if (src_p < 0)
                        ple_prev_buf[(size_t)i * n_prev + k] = -1;
                    else if (src_p >= first_pos)
                        ple_prev_buf[(size_t)i * n_prev + k] =
                            ids[src_p - first_pos];
                    else if (src_p < (int)prefix.size())
                        ple_prev_buf[(size_t)i * n_prev + k] = prefix[src_p];
                    else
                        ple_prev_buf[(size_t)i * n_prev + k] = -1;
                }
            }
            ple_rows_buf.resize((size_t)n_tokens * hp.ple.n_heads);
            ple_hash_rows(hp.ple, ids, ple_prev_buf.data(), n_tokens,
                          ple_rows_buf.data());
            s.ple_raw_inline = false;
            if (m.ple_vram)
                upload_i32_async(
                    reinterpret_cast<i32 *>(s.d_ple_rows),
                    reinterpret_cast<const i32 *>(ple_rows_buf.data()),
                    n_tokens * hp.ple.n_heads, "q4 ple rows");
            else if (ple.resident && n_tokens <= max_spec_win && s.d_ple_raw &&
                     ple.row_bytes <= state_t::ple_max_row_b)
            {
                const int total_r = n_tokens * hp.ple.n_heads;
                const size_t nb = (size_t)total_r * ple.row_bytes;
                const int slot =
                    (int)(s.ple_raw_cur++ & (u32)(state_t::io_ring - 1));
                if (s.ple_raw_armed[slot])
                    cuda_ok(cudaEventSynchronize(s.ple_raw_done[slot]),
                            "q4 ple raw sync");
                u8 *hb = s.h_ple_raw[slot];
                ple.pack_resident_raw(ple_rows_buf.data(), total_r, hb);
                cuda_ok(cudaMemcpyAsync(s.d_ple_raw, hb, nb,
                                        cudaMemcpyHostToDevice, stream),
                        "q4 cp ple raw");
                cuda_ok(cudaEventRecord(s.ple_raw_done[slot], stream),
                        "q4 rec ple raw");
                s.ple_raw_armed[slot] = true;
                s.ple_raw_inline = true;
            }
            else
                ple.issue_async(ple_rows_buf.data(), n_tokens);
        }

        fn upload_i32_async(i32 *dst_dev, const i32 *src, int n,
                            const char *tag) -> void
        {
            if (n <= 0)
                return;
            const int slot =
                (int)(s.tok_ring_cur++ & (u32)(state_t::io_ring - 1));
            if (s.tok_armed[slot])
                cuda_ok(cudaEventSynchronize(s.tok_done[slot]), "q4 tok sync");
            i32 *hp = s.h_tok_ring[slot];
            std::memcpy(hp, src, (size_t)n * sizeof(i32));
            cuda_ok(cudaMemcpyAsync(dst_dev, hp, (size_t)n * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    tag);
            cuda_ok(cudaEventRecord(s.tok_done[slot], stream), "q4 tok rec");
            s.tok_armed[slot] = true;
        }

        fn upload_tok_pos(const i32 *ids, int first_pos, int n_tokens,
                          bool need_d_tok) -> void
        {
            const int slot =
                (int)(s.tok_ring_cur++ & (u32)(state_t::io_ring - 1));
            if (s.tok_armed[slot])
                cuda_ok(cudaEventSynchronize(s.tok_done[slot]), "q4 tok sync");
            i32 *hp_pos = s.h_pos_ring[slot];
            for (int i = 0; i < n_tokens; ++i)
                hp_pos[i] = first_pos + i;
            cuda_ok(cudaMemcpyAsync(s.d_pos, hp_pos,
                                    (size_t)n_tokens * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "q4 cp pos");
            if (need_d_tok)
            {
                i32 *hp_tok = s.h_tok_ring[slot];
                std::memcpy(hp_tok, ids, (size_t)n_tokens * sizeof(i32));
                cuda_ok(cudaMemcpyAsync(s.d_tokens, hp_tok,
                                        (size_t)n_tokens * sizeof(i32),
                                        cudaMemcpyHostToDevice, stream),
                        "q4 cp tok");
            }
            cuda_ok(cudaEventRecord(s.tok_done[slot], stream), "q4 tok rec");
            s.tok_armed[slot] = true;
        }

        fn embed_tokens(const i32 *ids, int first_pos, int n_tokens) -> void
        {
            const hparams &hp = m.hp;
            if (m.tok_embd_host)
            {
                upload_tok_pos(ids, first_pos, n_tokens, false);
                const size_t rb = m.embd_row_bytes;
                for (int t0 = 0; t0 < n_tokens; t0 += state_t::embd_chunk_cap)
                {
                    const int nt =
                        std::min(state_t::embd_chunk_cap, n_tokens - t0);
                    const int slot =
                        (int)(s.embd_cur++ & (u32)(state_t::io_ring - 1));
                    if (s.embd_armed[slot])
                        cuda_ok(cudaEventSynchronize(s.embd_done[slot]),
                                "q4 embd sync");
                    u8 *hb = s.h_embd_raw[slot];
                    for (int i = 0; i < nt; ++i)
                        std::memcpy(hb + (size_t)i * rb,
                                    m.tok_embd_host +
                                        (size_t)ids[t0 + i] * rb,
                                    rb);
                    cuda_ok(cudaMemcpyAsync(s.d_embd_raw, hb, (size_t)nt * rb,
                                            cudaMemcpyHostToDevice, stream),
                            "q4 cp embd");
                    cuda_ok(cudaEventRecord(s.embd_done[slot], stream),
                            "q4 rec embd");
                    s.embd_armed[slot] = true;
                    iq_dequant_f32(m.tok_embd.type, s.d_embd_raw,
                                   (i64)nt * hp.n_embd,
                                   s.embd + (size_t)t0 * hp.n_embd, stream);
                }
                return;
            }
            upload_tok_pos(ids, first_pos, n_tokens, true);
            iq_embed_rows(m.tok_embd.type, m.tok_embd.data, m.embd_row_bytes,
                          s.d_tokens, n_tokens, hp.n_embd, s.embd, stream);
        }

        fn run_attn_sub(const layer_t &L, const float *x_in, float *y_out,
                        int first_pos, int n_tokens, bool kv_only,
                        int qsa_pools_ovr = 0) -> void
        {
            const hparams &hp = m.hp;
            const int a = L.attn_idx;
            const int max_p = first_pos + n_tokens - 1;
            const bool is_mtp_ring =
                (a == s.mtp_attn_idx && s.mtp_attn_idx >= 0);
            const bool do_qsa =
                !is_mtp_ring && L.compress_ratio > 0 && hp.idx_pool > 1;

            if (do_qsa)
            {
                if (kv_only)
                {
                    const mm_job_t jobs[3] = {{&L.idx_k, s.idx_k_raw},
                                              {&L.wk, s.k_cur},
                                              {&L.wv, s.v_cur}};
                    mm_run_same_x(jobs, 3, x_in, n_tokens, s, stream);
                    q4_qsa_prep_pool(nullptr, s.idx_k_raw, L.idx_qn, L.idx_kn,
                                     nullptr, s.idx_k_ring[a], s.idx_ring_rows,
                                     s.idx_k_pooled[a], s.d_pos, n_tokens,
                                     hp.idx_heads, hp.idx_dim, hp.n_rot,
                                     hp.idx_pool, hp.eps, hp.rope_base, stream);
                }
                else
                {
                    const mm_job_t jobs[5] = {{&L.idx_q, s.idx_q_raw},
                                              {&L.idx_k, s.idx_k_raw},
                                              {&L.wq, s.q_full},
                                              {&L.wk, s.k_cur},
                                              {&L.wv, s.v_cur}};
                    mm_run_same_x(jobs, 5, x_in, n_tokens, s, stream);
                    q4_qsa_prep_pool(s.idx_q_raw, s.idx_k_raw, L.idx_qn,
                                     L.idx_kn, s.idx_q, s.idx_k_ring[a],
                                     s.idx_ring_rows, s.idx_k_pooled[a],
                                     s.d_pos, n_tokens, hp.idx_heads,
                                     hp.idx_dim, hp.n_rot, hp.idx_pool, hp.eps,
                                     hp.rope_base, stream);
                }
            }
            else
            {
                if (kv_only)
                {
                    const mm_job_t jobs[2] = {{&L.wk, s.k_cur},
                                              {&L.wv, s.v_cur}};
                    mm_run_same_x(jobs, 2, x_in, n_tokens, s, stream);
                }
                else
                {
                    const mm_job_t jobs[3] = {{&L.wq, s.q_full},
                                              {&L.wk, s.k_cur},
                                              {&L.wv, s.v_cur}};
                    mm_run_same_x(jobs, 3, x_in, n_tokens, s, stream);
                }
            }

            qwen35_attn_prep_append_kv(
                kv_only ? nullptr : s.q_full, s.k_cur, s.v_cur, L.q_norm,
                L.k_norm, kv_only ? nullptr : s.q_norm, s.k_cache[a],
                s.v_cache[a], s.d_pos, n_tokens, hp.n_head, hp.n_head_kv,
                hp.head_dim, hp.n_rot, hp.eps, hp.rope_base, s.kv_mode, stream,
                is_mtp_ring ? (state_t::mtp_ring_cap - 1) : 0);
            if (kv_only)
                return;

            const float scale = 1.0f / std::sqrt((float)hp.head_dim);
            if (is_mtp_ring)
            {
                s.ensure_attn_scratch(q4_sparse_attn_scratch_bytes(
                    std::min(n_tokens, s.attn_batch_cap), hp.n_head,
                    hp.max_sel()));
                for (int t0 = 0; t0 < n_tokens; t0 += s.attn_batch_cap)
                {
                    const int nt = std::min(s.attn_batch_cap, n_tokens - t0);
                    q4_qsa_ring_select(s.qsa_cells, s.qsa_counts, s.d_pos + t0,
                                       nt, hp.max_sel(),
                                       state_t::mtp_ring_cap - 1,
                                       state_t::mtp_ring_win, stream);
                    q4_qsa_sparse_attn(
                        s.q_norm + (size_t)t0 * hp.q_dim(), s.k_cache[a],
                        s.v_cache[a], s.qsa_cells, s.qsa_counts, s.d_pos + t0,
                        s.attn_o + (size_t)t0 * hp.q_dim(), s.attn_scratch, nt,
                        hp.max_sel(), hp.n_head, hp.n_head_kv, hp.head_dim,
                        scale, s.kv_mode, stream,
                        s.q_full + (size_t)t0 * 2 * hp.q_dim());
                }
                mm_run(L.wo, s.attn_o, y_out, n_tokens, s, stream);
                return;
            }
            auto run_sparse_batched = [&]()
            {
                if (hp.n_head / std::max(1, hp.n_head_kv) != 8 || n_tokens <= 8)
                    s.ensure_attn_scratch(q4_sparse_attn_scratch_bytes(
                        std::min(n_tokens, s.attn_batch_cap), hp.n_head,
                        hp.max_sel()));
                for (int t0 = 0; t0 < n_tokens; t0 += s.attn_batch_cap)
                {
                    const int nt = std::min(s.attn_batch_cap, n_tokens - t0);
                    const int sub_max_p = first_pos + t0 + nt - 1;
                    const int sub_pools =
                        qsa_pools_ovr > 0
                            ? qsa_pools_ovr
                            : std::max(1, (sub_max_p + 1) / hp.idx_pool);
                    q4_qsa_select(
                        s.idx_q + (size_t)t0 * hp.idx_heads * hp.idx_dim,
                        s.idx_k_pooled[a], s.qsa_scores, s.qsa_cells,
                        s.qsa_counts, s.d_pos + t0, nt, sub_pools, hp.idx_heads,
                        hp.idx_dim, hp.idx_pool, hp.idx_top_k, stream, s.cublas,
                        s.x_f16_scratch, static_cast<float *>(s.w_f16_scratch),
                        (s.w_f16_elems * sizeof(u16)) / sizeof(float));
                    const bool can_u4 =
                        (hp.n_head / std::max(1, hp.n_head_kv) == 8) &&
                        hp.idx_pool == 4 &&
                        (first_pos + t0) >= (hp.idx_top_k + hp.idx_pool) &&
                        (first_pos + t0 + nt) <= 262144;
                    q4_qsa_sparse_attn(
                        s.q_norm + (size_t)t0 * hp.q_dim(), s.k_cache[a],
                        s.v_cache[a], s.qsa_cells, s.qsa_counts, s.d_pos + t0,
                        s.attn_o + (size_t)t0 * hp.q_dim(), s.attn_scratch, nt,
                        hp.max_sel(), hp.n_head, hp.n_head_kv, hp.head_dim,
                        scale, s.kv_mode, stream,
                        s.q_full + (size_t)t0 * 2 * hp.q_dim(),
                        can_u4 ? s.qsa_cells : nullptr,
                        can_u4 ? s.qsa_counts : nullptr);
                }
            };
            bool gated = false;
            if (!do_qsa)
            {
                if (n_tokens > 8 && q4_has_bf16_tc())
                    qwen35_attention_prefill_kv(
                        s.q_norm, s.k_cache[a], s.v_cache[a], first_pos,
                        n_tokens, hp.n_head, hp.n_head_kv, scale, s.kv_mode,
                        s.attn_o, stream);
                else
                {
                    const int act_ctx = ((max_p + 256) / 256) * 256;
                    const int n_ch = act_ctx / 256;
                    const size_t need =
                        (size_t)std::min(n_tokens, s.attn_batch_cap) *
                        hp.n_head * n_ch * (hp.head_dim + 2) * sizeof(float);
                    s.ensure_attn_scratch(need);
                    for (int t0 = 0; t0 < n_tokens; t0 += s.attn_batch_cap)
                    {
                        const int nt =
                            std::min(s.attn_batch_cap, n_tokens - t0);
                        qwen35_attention_decode_kv(
                            s.q_norm + (size_t)t0 * hp.q_dim(), s.k_cache[a],
                            s.v_cache[a], s.d_pos + t0,
                            s.attn_o + (size_t)t0 * hp.q_dim(), nt, hp.n_head,
                            hp.n_head_kv, act_ctx, scale, s.kv_mode,
                            s.attn_scratch, stream);
                    }
                }
            }
            else if (max_p < hp.idx_top_k && n_tokens > 8 && q4_has_bf16_tc())
                qwen35_attention_prefill_kv(
                    s.q_norm, s.k_cache[a], s.v_cache[a], first_pos, n_tokens,
                    hp.n_head, hp.n_head_kv, scale, s.kv_mode, s.attn_o,
                    stream);
            else
            {
                run_sparse_batched();
                gated = true;
            }
            if (!gated)
                qwen35_attn_gate(s.attn_o, s.q_full, s.attn_o,
                                 n_tokens * hp.n_head, hp.head_dim, stream);
            mm_run(L.wo, s.attn_o, y_out, n_tokens, s, stream);
        }

        fn run_gdn_sub(const layer_t &L, const float *x_in, float *y_out,
                       int n_tokens, bool write_state) -> void
        {
            const hparams &hp = m.hp;
            const int g = L.gdn_idx;
            const int c_dim = hp.conv_dim();
            const int v_dim = hp.ssm_inner;

            const bool use_tc = write_state && n_tokens >= 16 &&
                                q4_has_bf16_tc();
            const bool strided_qkvz = use_tc && L.wqkv_z.data != nullptr;
            const bool zero_copy_1 = !use_tc && write_state && n_tokens == 1;
            float *qkv_p =
                (L.wqkv_z.data && !zero_copy_1) ? s.qkv : s.qkvz;
            float *z_p = (L.wqkv_z.data && !zero_copy_1)
                             ? s.z_buf
                             : (s.qkvz + (size_t)n_tokens * c_dim);
            float *beta_p =
                (L.ba_cat.data && zero_copy_1) ? s.ba_buf : s.beta;
            float *alpha_p = (L.ba_cat.data && zero_copy_1)
                                 ? (s.ba_buf + hp.ssm_v_heads)
                                 : s.alpha;
            mm_job_t jobs[4];
            int nj = 0;
            if (L.wqkv_z.data)
                jobs[nj++] = {&L.wqkv_z, s.qkvz};
            else
            {
                jobs[nj++] = {&L.wqkv, qkv_p};
                jobs[nj++] = {&L.wqkv_gate, z_p};
            }
            if (L.ba_cat.data)
                jobs[nj++] = {&L.ba_cat, s.ba_buf};
            else
            {
                jobs[nj++] = {&L.w_beta, s.beta};
                jobs[nj++] = {&L.w_alpha, s.alpha};
            }
            mm_run_same_x(jobs, nj, x_in, n_tokens, s, stream);
            const bool fused_split =
                !use_tc && !zero_copy_1 && L.wqkv_z.data && L.ba_cat.data;
            if (fused_split)
                q4_split_qkvz_ba_save(
                    s.qkvz, s.ba_buf, qkv_p, z_p, s.alpha, s.beta,
                    write_state ? nullptr : s.gdn_qkv_save[g],
                    write_state ? nullptr : s.gdn_alpha_save[g],
                    write_state ? nullptr : s.gdn_beta_save[g], c_dim, v_dim,
                    hp.ssm_v_heads, n_tokens, stream);
            else if (!zero_copy_1)
            {
                if (L.wqkv_z.data && !strided_qkvz)
                    q4_split_qkvz(s.qkvz, qkv_p, z_p, c_dim, v_dim, n_tokens,
                                  stream);
                if (L.ba_cat.data)
                    q4_split_ba(s.ba_buf, s.alpha, s.beta,
                                use_tc ? s.ab_buf : nullptr, hp.ssm_v_heads,
                                n_tokens, stream);
                else if (use_tc)
                    q4_interleave_ab(s.alpha, s.beta, s.ab_buf, hp.ssm_v_heads,
                                     n_tokens, stream);
            }

            if (use_tc)
            {
                qwen35_conv_prefill(
                    s.gdn_conv[g], strided_qkvz ? s.qkvz : qkv_p, L.conv_w,
                    s.conv_out, c_dim, n_tokens, stream,
                    strided_qkvz ? (c_dim + v_dim) : 0);
                qwen35_gdn_prefill(s.gdn_state[g], s.conv_out, s.ab_buf,
                                   L.dt_bias, L.ssm_a, s.gdn_o, n_tokens,
                                   hp.ssm_k_heads, hp.ssm_v_heads, hp.eps,
                                   stream);
            }
            else
            {
                if (write_state)
                    dense_conv_window_commit(s.gdn_conv[g], qkv_p, L.conv_w,
                                             s.conv_out, c_dim, n_tokens,
                                             stream);
                else
                {
                    dense_conv_window(s.gdn_conv[g], qkv_p, L.conv_w,
                                      s.conv_out, c_dim, n_tokens, stream);
                    if (!fused_split)
                    {
                        cuda_ok(cudaMemcpyAsync(
                                    s.gdn_qkv_save[g], qkv_p,
                                    (size_t)n_tokens * c_dim * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream),
                                "q4 save qkv");
                        cuda_ok(cudaMemcpyAsync(
                                    s.gdn_alpha_save[g], alpha_p,
                                    (size_t)n_tokens * hp.ssm_v_heads *
                                        sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream),
                                "q4 save alpha");
                        cuda_ok(cudaMemcpyAsync(
                                    s.gdn_beta_save[g], beta_p,
                                    (size_t)n_tokens * hp.ssm_v_heads *
                                        sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream),
                                "q4 save beta");
                    }
                }
                dense_gdn(s.gdn_state[g], s.conv_out, alpha_p, beta_p,
                          L.dt_bias, L.ssm_a, s.gdn_o, n_tokens, nullptr,
                          write_state, hp.ssm_k_heads, hp.ssm_v_heads, hp.eps,
                          stream);
            }
            if (n_tokens <= max_spec_win && hp.ssm_state == 128 &&
                native_mmvq_supported(L.ssm_out.type) &&
                !native_mmvq_il_supported(L.ssm_out.type, n_tokens,
                                          L.ssm_out.n_out))
            {
                q4_gdn_norm_sigmoid_q8_1(s.gdn_o, z_p, L.ssm_norm,
                                         s.q8_scratch, hp.ssm_v_heads,
                                         hp.ssm_state, n_tokens, hp.eps,
                                         stream);
                native_mmvq(L.ssm_out.type, L.ssm_out.data, s.q8_scratch, y_out,
                            L.ssm_out.n_in, L.ssm_out.n_out, n_tokens, stream);
            }
            else
            {
                q4_gdn_norm_sigmoid(s.gdn_o,
                                    strided_qkvz ? (s.qkvz + c_dim) : z_p,
                                    L.ssm_norm, s.gdn_n, hp.ssm_v_heads,
                                    hp.ssm_state, n_tokens, hp.eps, stream,
                                    strided_qkvz ? (c_dim + v_dim) : 0);
                mm_run(L.ssm_out, s.gdn_n, y_out, n_tokens, s, stream);
            }
        }

        fn run_moe_sub(const layer_t &L, int exp_idx, const float *x_in,
                       float *y_out, int n_tokens, bool allow_promote) -> void
        {
            const hparams &hp = m.hp;
            const mm_job_t sh_jobs[2] = {{&L.shexp_gate, s.sh_gate},
                                         {&L.shexp_up, s.sh_up}};
            const bool mid_layer =
                exp_idx >= ec.cold_first_layer &&
                exp_idx < hp.n_layer - ec.cold_last_pad;
            const float eff_prune =
                (turbo_layer_guard && !mid_layer) ? 0.0f : prune_min;
            if (n_tokens == 1 && ec.fast_all_vram(exp_idx))
            {
                const NativeMvF32 f32_jobs[2] = {
                    {L.router_w, x_in, s.router_logits, hp.n_expert},
                    {L.shexp_gate_w, x_in, s.sh_glogit, 1}};
                bool f32_done = false;
                mm_run_same_x(sh_jobs, 2, x_in, 1, s, stream, f32_jobs, 2,
                              &f32_done);
                if (!f32_done)
                    q4_f32_mm_pair(L.router_w, L.shexp_gate_w, x_in,
                                   s.router_logits, s.sh_glogit, hp.n_embd,
                                   hp.n_expert, 1, 1, s.cublas, stream);
                q4_moe_route(s.router_logits, s.exp_ids, s.exp_w, hp.n_expert,
                             hp.n_used, 1, eff_prune, prune_l2, stream,
                             hp.n_used_train, hp.alpha_mode, hp.global_alpha,
                             ec.vram_mask_for(exp_idx, 1));
                ec.begin_route_d2h(exp_idx, x_in, s.exp_ids, s.exp_w, 1,
                                   stream);
            }
            else
            {
                q4_f32_mm_pair(L.router_w, L.shexp_gate_w, x_in,
                               s.router_logits, s.sh_glogit, hp.n_embd,
                               hp.n_expert, 1, n_tokens, s.cublas, stream);
                q4_moe_route(s.router_logits, s.exp_ids, s.exp_w, hp.n_expert,
                             hp.n_used, n_tokens, eff_prune, prune_l2, stream,
                             hp.n_used_train, hp.alpha_mode, hp.global_alpha,
                             ec.vram_mask_for(exp_idx, n_tokens));
                ec.begin_route_d2h(exp_idx, x_in, s.exp_ids, s.exp_w, n_tokens,
                                   stream);
                mm_run_same_x(sh_jobs, 2, x_in, n_tokens, s, stream);
            }
            const bool reuse_xq =
                n_tokens <= max_spec_win && L.shexp_up.n_in == hp.n_embd &&
                native_mmvq_supported(L.shexp_down.type) &&
                (native_mmvq_supported(L.shexp_gate.type) ||
                 native_mmvq_supported(L.shexp_up.type));
            if (n_tokens <= max_spec_win &&
                native_mmvq_supported(L.shexp_down.type))
            {
                native_swiglu_quantize_q8_1(s.sh_gate, s.sh_up,
                                            s.q8_shexp_scratch, hp.n_ff_shexp,
                                            n_tokens, stream);
                native_mmvq(L.shexp_down.type, L.shexp_down.data,
                            s.q8_shexp_scratch, s.sh_out, hp.n_ff_shexp,
                            hp.n_embd, n_tokens, stream);
            }
            else
            {
                dense_swiglu(s.sh_gate, s.sh_up, s.sh_gate,
                             (size_t)n_tokens * hp.n_ff_shexp, stream);
                mm_run(L.shexp_down, s.sh_gate, s.sh_out, n_tokens, s, stream);
            }
            if (!reuse_xq)
                ec.quantize_x(exp_idx, x_in, n_tokens, stream);
            ec.launch_gpu_hits_async(exp_idx, s.exp_ids, s.exp_w, n_tokens,
                                     reuse_xq ? s.q8_scratch : nullptr,
                                     s.exp_parts, stream);

            ec.finish_layer(exp_idx, s.exp_w, s.exp_parts, n_tokens,
                            allow_promote, stream);

            const auto t_c0 = prof_on ? steady::now() : steady::time_point{};
            q4_moe_combine_shared(s.exp_parts, s.exp_w, s.sh_out, s.sh_glogit,
                                  y_out, hp.n_embd, hp.n_used, n_tokens,
                                  stream);
            prof_mark(prof_shexp_ms, t_c0, "q4 prof moe_comb", exp_idx,
                      n_tokens);
        }

        fn exec_ple_layer_gpu(const layer_t &L, int n_tokens,
                              bool write_state) -> void
        {
            const hparams &hp = m.hp;
            if (m.ple_vram)
                q4_ple_gather(ple.type, m.ple_vram, ple.row_bytes, ple.n_rows,
                              s.d_ple_rows, n_tokens * hp.ple.n_heads,
                              hp.ple.head_dim, ple.scale, s.ple_emb_d, stream);
            else if (s.ple_raw_inline)
            {
                const int tr = n_tokens * hp.ple.n_heads;
                q4_ple_gather(ple.type, s.d_ple_raw, ple.row_bytes, (u64)tr,
                              nullptr, tr, hp.ple.head_dim, ple.scale,
                              s.ple_emb_d, stream);
            }
            const mm_job_t pj[2] = {{&L.ple_key, s.ple_key},
                                    {&L.ple_val, s.ple_val}};
            mm_run_same_x(pj, 2, s.ple_emb_d, n_tokens, s, stream);
            q4_ple_forward(s.ple_key, s.ple_val, s.res_hc, L.ple_norm_k,
                           L.ple_norm_q, L.ple_norm_c, L.ple_conv_f32,
                           s.ple_hist, s.res_hc, s.ple_gated, s.ple_norm,
                           hp.n_embd, hp.hc, hp.ple.conv_kernel,
                           hp.ple.ngram_size, n_tokens, hp.eps, write_state,
                           stream);
            if (!write_state)
                cuda_ok(cudaMemcpyAsync(
                            s.ple_norm_save, s.ple_norm,
                            (size_t)n_tokens * hp.hc_dim() * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
                        "q4 ple save");
        }

        fn upload_ple_host(int n_tokens) -> void
        {
            const hparams &hp = m.hp;
            if (hp.ple_layer < 0)
                return;
            const int pdim = hp.ple_dim() > 0 ? hp.ple_dim() : hp.n_embd;
            ple.collect_async(s.ple_emb_h, n_tokens);
            cuda_ok(cudaMemcpyAsync(s.ple_emb_d, s.ple_emb_h,
                                    (size_t)n_tokens * pdim * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "q4 cp ple");
        }

        fn exec_trunk_range(int li0, int li1, int first_pos, int n_tokens,
                            bool compute_logits, int logits_from,
                            bool write_state, bool allow_promote,
                            int qsa_pools_ovr, bool do_tail) -> void
        {
            const hparams &hp = m.hp;
            bool next_normed = false;
            bool next_q8 = false;
            bool next_bf16 = false;
            for (int li = li0; li < li1; ++li)
            {
                const layer_t &L = m.layers[li];
                if (L.has_ple)
                {
                    next_normed = false;
                    next_q8 = false;
                    next_bf16 = false;
                    exec_ple_layer_gpu(L, n_tokens, write_state);
                }
                hc_mix_run(L.hc_attn, s.res_hc, s.xn, s.mixed, s.inj, n_tokens,
                           hp, s, next_normed, stream, next_q8, next_bf16);
                next_normed = false;
                next_q8 = false;
                next_bf16 = false;
                if (L.recurrent)
                    run_gdn_sub(L, s.mixed, s.sub_out, n_tokens, write_state);
                else
                    run_attn_sub(L, s.mixed, s.sub_out, first_pos, n_tokens,
                                 false, qsa_pools_ovr);
                const bool ffn_q8 = hc_q8_ok(L.hc_ffn, true, n_tokens, hp);
                const bool ffn_imma =
                    !ffn_q8 && hc_imma_x_ok(L.hc_ffn, n_tokens, hp, s);
                const bool ffn_bf = !ffn_q8 && !ffn_imma &&
                                    hc_bf16_x_ok(L.hc_ffn, n_tokens, hp, s);
                q4_hc_combine_norm(
                    s.res_hc, s.sub_out, s.inj, L.hc_ffn.norm, s.xn, hp.n_embd,
                    hp.hc, n_tokens, hp.eps, stream,
                    ffn_q8 ? s.q8_scratch
                           : (ffn_imma ? s.x_f16_scratch : nullptr),
                    ffn_bf ? s.x_f16_scratch : nullptr);
                hc_mix_run(L.hc_ffn, s.res_hc, s.xn, s.mixed, s.inj, n_tokens,
                           hp, s, true, stream, ffn_q8 || ffn_imma, ffn_bf);
                run_moe_sub(L, li, s.mixed, s.sub_out, n_tokens, allow_promote);
                if (li + 1 < li1 && !m.layers[li + 1].has_ple)
                {
                    const bool att_q8 = hc_q8_ok(
                        m.layers[li + 1].hc_attn, true, n_tokens, hp);
                    const bool att_imma =
                        !att_q8 &&
                        hc_imma_x_ok(m.layers[li + 1].hc_attn, n_tokens, hp, s);
                    const bool att_bf =
                        !att_q8 && !att_imma &&
                        hc_bf16_x_ok(m.layers[li + 1].hc_attn, n_tokens, hp, s);
                    q4_hc_combine_norm(
                        s.res_hc, s.sub_out, s.inj,
                        m.layers[li + 1].hc_attn.norm, s.xn, hp.n_embd, hp.hc,
                        n_tokens, hp.eps, stream,
                        att_q8 ? s.q8_scratch
                               : (att_imma ? s.x_f16_scratch : nullptr),
                        att_bf ? s.x_f16_scratch : nullptr);
                    next_normed = true;
                    next_q8 = att_q8 || att_imma;
                    next_bf16 = att_bf;
                }
                else
                    q4_hc_combine(s.res_hc, s.sub_out, s.inj, hp.n_embd, hp.hc,
                                  n_tokens, stream);
            }
            if (!do_tail)
                return;
            if (m.mtp.on)
            {
                if (write_state)
                    cuda_ok(cudaMemcpyAsync(
                                s.h_nextn_save,
                                s.res_hc +
                                    (size_t)(n_tokens - 1) * hp.hc_dim(),
                                (size_t)hp.hc_dim() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                            "q4 save h_nextn 1");
                else
                {
                    const int save_n = std::min(max_spec_win, n_tokens);
                    cuda_ok(cudaMemcpyAsync(
                                s.h_nextn_save, s.res_hc,
                                (size_t)save_n * hp.hc_dim() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                            "q4 save h_nextn");
                }
            }
            if (!compute_logits)
                return;
            const int lf = std::clamp(logits_from, 0, n_tokens - 1);
            const int ln = n_tokens - lf;
            hc_mix_run(m.out_hc, s.res_hc + (size_t)lf * hp.hc_dim(), s.xn,
                       s.mixed, nullptr, ln, hp, s, false, stream);
            mm_run(m.output, s.mixed, s.logits, ln, s, stream);
        }

        fn forward_trunk(const i32 *ids, int first_pos, int n_tokens,
                         bool compute_logits, int logits_from,
                         bool write_state, bool allow_promote,
                         const std::vector<i32> &prefix) -> void
        {
            const hparams &hp = m.hp;
            s.ensure_kv_rows(hp, first_pos + n_tokens, ec, stream);
            if (!allow_promote && n_tokens >= 512)
                ec.prefetch_prefill_layer(0);
            issue_ple_for(ids, first_pos, n_tokens, prefix);
            embed_tokens(ids, first_pos, n_tokens);
            q4_hc_init(s.embd, s.res_hc, hp.n_embd, hp.hc, n_tokens, stream);

            if (n_tokens >= 1 && n_tokens <= max_spec_win &&
                n_tokens <= s.attn_batch_cap && n_tokens <= s.ple_chunk_cap &&
                all_trunk_vram(n_tokens))
            {
                sync_graph_epochs();
                s.ensure_attn_scratch(q4_sparse_attn_scratch_bytes(
                    std::min(n_tokens, s.attn_batch_cap), hp.n_head,
                    hp.max_sel()));
                const int qsa_p = qsa_pool_bucket(first_pos + n_tokens - 1);
                const int lf =
                    compute_logits ? std::clamp(logits_from, 0, n_tokens - 1)
                                   : 0;
                const trunk_graph_key key{n_tokens, qsa_p,
                                          compute_logits ? 1 : 0, lf,
                                          write_state ? 1 : 0};
                auto &slot = trunk_graphs[key];
                const bool gpu_ple =
                    m.ple_vram != nullptr || s.ple_raw_inline;
                const int split =
                    (hp.ple_layer > 0 && !gpu_ple) ? hp.ple_layer : 0;
                if (slot.runs++ == 0)
                {
                    if (split > 0)
                        exec_trunk_range(0, split, first_pos, n_tokens, false,
                                         0, write_state, false, qsa_p, false);
                    if (hp.ple_layer >= 0 && !gpu_ple)
                        upload_ple_host(n_tokens);
                    exec_trunk_range(split, hp.n_layer, first_pos, n_tokens,
                                     compute_logits, lf, write_state, false,
                                     qsa_p, true);
                    return;
                }
                bool ok = true;
                bool ran_pre = false;
                if (split > 0)
                {
                    ok = replay_graph(slot.pre, [&]
                    {
                        exec_trunk_range(0, split, first_pos, n_tokens, false,
                                         0, write_state, false, qsa_p, false);
                    });
                    ran_pre = ok;
                }
                if (ok && hp.ple_layer >= 0 && !gpu_ple)
                    upload_ple_host(n_tokens);
                if (ok)
                    ok = replay_graph(slot.post, [&]
                    {
                        exec_trunk_range(split, hp.n_layer, first_pos, n_tokens,
                                         compute_logits, lf, write_state, false,
                                         qsa_p, true);
                    });
                if (ok)
                {
                    ec.stat_vram_hits +=
                        (u64)hp.n_layer * (u64)n_tokens * (u64)hp.n_used;
                    return;
                }
                graph_en = false;
                trunk_graphs.clear();
                mtp_graphs.clear();
                if (ran_pre)
                {
                    exec_trunk_range(split, hp.n_layer, first_pos, n_tokens,
                                     compute_logits, lf, write_state, false,
                                     0, true);
                    return;
                }
            }

            bool next_normed = false;
            bool next_q8 = false;
            bool next_bf16 = false;
            for (int li = 0; li < hp.n_layer; ++li)
            {
                const layer_t &L = m.layers[li];
                if (L.has_ple)
                {
                    next_normed = false;
                    next_q8 = false;
                    next_bf16 = false;
                    const auto tp0 = prof_on ? steady::now() : steady::time_point{};
                    const int pdim =
                        hp.ple_dim() > 0 ? hp.ple_dim() : hp.n_embd;
                    if (!m.ple_vram && !s.ple_raw_inline)
                        ple.collect_async(s.ple_emb_h, n_tokens);
                    const mm_job_t pj[2] = {{&L.ple_key, s.ple_key},
                                            {&L.ple_val, s.ple_val}};
                    for (int t0 = 0; t0 < n_tokens; t0 += s.ple_chunk_cap)
                    {
                        const int nt = std::min(s.ple_chunk_cap, n_tokens - t0);
                        if (m.ple_vram)
                            q4_ple_gather(
                                ple.type, m.ple_vram, ple.row_bytes,
                                ple.n_rows,
                                s.d_ple_rows + (size_t)t0 * hp.ple.n_heads,
                                nt * hp.ple.n_heads, hp.ple.head_dim, ple.scale,
                                s.ple_emb_d, stream);
                        else if (s.ple_raw_inline)
                        {
                            const int tr = nt * hp.ple.n_heads;
                            q4_ple_gather(
                                ple.type,
                                s.d_ple_raw + (size_t)t0 * hp.ple.n_heads *
                                                  ple.row_bytes,
                                ple.row_bytes, (u64)tr, nullptr, tr,
                                hp.ple.head_dim, ple.scale, s.ple_emb_d,
                                stream);
                        }
                        else
                            cuda_ok(cudaMemcpyAsync(
                                        s.ple_emb_d,
                                        s.ple_emb_h + (size_t)t0 * pdim,
                                        (size_t)nt * pdim * sizeof(float),
                                        cudaMemcpyHostToDevice, stream),
                                    "q4 cp ple");
                        mm_run_same_x(pj, 2, s.ple_emb_d, nt, s, stream);
                        float *h_seg = s.res_hc + (size_t)t0 * hp.hc_dim();
                        q4_ple_forward(s.ple_key, s.ple_val, h_seg, L.ple_norm_k,
                                       L.ple_norm_q, L.ple_norm_c,
                                       L.ple_conv_f32, s.ple_hist, h_seg,
                                       s.ple_gated, s.ple_norm, hp.n_embd,
                                       hp.hc, hp.ple.conv_kernel,
                                       hp.ple.ngram_size, nt, hp.eps,
                                       write_state, stream);
                        if (!write_state)
                            cuda_ok(cudaMemcpyAsync(
                                        s.ple_norm_save +
                                            (size_t)t0 * hp.hc_dim(),
                                        s.ple_norm,
                                        (size_t)nt * hp.hc_dim() * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream),
                                    "q4 ple save");
                    }
                    prof_mark(prof_ple_ms, tp0, "q4 prof ple", li, n_tokens);
                }

                const auto th0 = prof_on ? steady::now() : steady::time_point{};
                hc_mix_run(L.hc_attn, s.res_hc, s.xn, s.mixed, s.inj, n_tokens,
                           hp, s, next_normed, stream, next_q8, next_bf16);
                next_normed = false;
                next_q8 = false;
                next_bf16 = false;
                prof_mark(prof_hc_ms, th0, "q4 prof hc_att", li, n_tokens);

                const auto ts0 = prof_on ? steady::now() : steady::time_point{};
                if (L.recurrent)
                {
                    run_gdn_sub(L, s.mixed, s.sub_out, n_tokens, write_state);
                    prof_mark(prof_gdn_ms, ts0, "q4 prof gdn", li, n_tokens);
                }
                else
                {
                    run_attn_sub(L, s.mixed, s.sub_out, first_pos, n_tokens,
                                 false);
                    prof_mark(prof_attn_ms, ts0, "q4 prof attn", li, n_tokens);
                }

                const auto th1 = prof_on ? steady::now() : steady::time_point{};
                const bool ffn_q8 = hc_q8_ok(L.hc_ffn, true, n_tokens, hp);
                const bool ffn_imma =
                    !ffn_q8 && hc_imma_x_ok(L.hc_ffn, n_tokens, hp, s);
                const bool ffn_bf = !ffn_q8 && !ffn_imma &&
                                    hc_bf16_x_ok(L.hc_ffn, n_tokens, hp, s);
                q4_hc_combine_norm(
                    s.res_hc, s.sub_out, s.inj, L.hc_ffn.norm, s.xn, hp.n_embd,
                    hp.hc, n_tokens, hp.eps, stream,
                    ffn_q8 ? s.q8_scratch
                           : (ffn_imma ? s.x_f16_scratch : nullptr),
                    ffn_bf ? s.x_f16_scratch : nullptr);

                hc_mix_run(L.hc_ffn, s.res_hc, s.xn, s.mixed, s.inj, n_tokens,
                           hp, s, true, stream, ffn_q8 || ffn_imma, ffn_bf);
                prof_mark(prof_hc_ms, th1, "q4 prof hc_ffn", li, n_tokens);

                run_moe_sub(L, li, s.mixed, s.sub_out, n_tokens, allow_promote);

                const auto th2 = prof_on ? steady::now() : steady::time_point{};
                if (li + 1 < hp.n_layer && !m.layers[li + 1].has_ple)
                {
                    const bool att_q8 = hc_q8_ok(
                        m.layers[li + 1].hc_attn, true, n_tokens, hp);
                    const bool att_imma =
                        !att_q8 &&
                        hc_imma_x_ok(m.layers[li + 1].hc_attn, n_tokens, hp, s);
                    const bool att_bf = !att_q8 && !att_imma &&
                                        hc_bf16_x_ok(m.layers[li + 1].hc_attn,
                                                     n_tokens, hp, s);
                    q4_hc_combine_norm(
                        s.res_hc, s.sub_out, s.inj,
                        m.layers[li + 1].hc_attn.norm, s.xn, hp.n_embd, hp.hc,
                        n_tokens, hp.eps, stream,
                        att_q8 ? s.q8_scratch
                               : (att_imma ? s.x_f16_scratch : nullptr),
                        att_bf ? s.x_f16_scratch : nullptr);
                    next_normed = true;
                    next_q8 = att_q8 || att_imma;
                    next_bf16 = att_bf;
                }
                else
                    q4_hc_combine(s.res_hc, s.sub_out, s.inj, hp.n_embd, hp.hc,
                                  n_tokens, stream);
                prof_mark(prof_hc_ms, th2, "q4 prof hc_end", li, n_tokens);
            }

            if (m.mtp.on)
            {
                if (write_state)
                    cuda_ok(cudaMemcpyAsync(
                                s.h_nextn_save,
                                s.res_hc +
                                    (size_t)(n_tokens - 1) * hp.hc_dim(),
                                (size_t)hp.hc_dim() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                            "q4 save h_nextn 1");
                else
                {
                    const int save_n = std::min(max_spec_win, n_tokens);
                    cuda_ok(cudaMemcpyAsync(
                                s.h_nextn_save, s.res_hc,
                                (size_t)save_n * hp.hc_dim() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                            "q4 save h_nextn");
                }
            }

            if (!compute_logits)
                return;

            const auto thd = prof_on ? steady::now() : steady::time_point{};
            const int lf = std::clamp(logits_from, 0, n_tokens - 1);
            const int ln = n_tokens - lf;
            hc_mix_run(m.out_hc, s.res_hc + (size_t)lf * hp.hc_dim(), s.xn,
                       s.mixed, nullptr, ln, hp, s, false, stream);
            mm_run(m.output, s.mixed, s.logits, ln, s, stream);
            prof_mark(prof_head_ms, thd, "q4 prof head", -1, ln);
        }

        fn commit_ple_state(int n_keep) -> void
        {
            const hparams &hp = m.hp;
            if (hp.ple_layer < 0 || !s.ple_hist)
                return;
            const int hist = (hp.ple.conv_kernel - 1) * hp.ple.ngram_size;
            const int hc_dim = hp.hc_dim();
            if (n_keep >= hist)
                cuda_ok(cudaMemcpyAsync(
                            s.ple_hist,
                            s.ple_norm_save +
                                (size_t)(n_keep - hist) * hc_dim,
                            (size_t)hist * hc_dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
                        "q4 ple commit hi");
            else
            {
                const int keep = hist - n_keep;
                cuda_ok(cudaMemcpyAsync(
                            s.ple_out, s.ple_hist + (size_t)n_keep * hc_dim,
                            (size_t)keep * hc_dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
                        "q4 ple commit sh1");
                cuda_ok(cudaMemcpyAsync(
                            s.ple_hist, s.ple_out,
                            (size_t)keep * hc_dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
                        "q4 ple commit sh2");
                cuda_ok(cudaMemcpyAsync(
                            s.ple_hist + (size_t)keep * hc_dim,
                            s.ple_norm_save,
                            (size_t)n_keep * hc_dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
                        "q4 ple commit tail");
            }
        }

        fn commit_verify_state(int n_keep) -> void
        {
            const hparams &hp = m.hp;
            commit_ple_state(n_keep);
            if (hp.n_gdn_layers > 0 && s.d_gdn_states)
            {
                s.h_step_io[8] = n_keep;
                cuda_ok(cudaMemcpyAsync(s.d_n_keep, s.h_step_io + 8,
                                        sizeof(i32), cudaMemcpyHostToDevice,
                                        stream),
                        "q4 cp n_keep");
                q4_commit_gdn_all(s.d_gdn_states, s.d_gdn_convs,
                                  s.d_gdn_qkv_saves, s.d_gdn_alpha_saves,
                                  s.d_gdn_beta_saves, s.d_conv_ws,
                                  s.d_dt_biases, s.d_ssm_as, s.d_n_keep,
                                  hp.n_gdn_layers, hp.conv_dim(),
                                  hp.ssm_k_heads, hp.ssm_v_heads, hp.eps,
                                  stream);
            }
        }

        fn make_sampler_params(const sampling &sp, u64 step_ctr,
                               bool use_gumbel) const -> SamplerParams
        {
            SamplerParams p{};
            p.temperature = sp.temperature;
            p.greedy = sp.temperature <= 0.0f;
            p.top_p = sp.top_p;
            p.top_k = sp.top_k;
            p.min_p = sp.min_p;
            p.penalty_repeat = sp.penalty_repeat;
            p.penalty_freq = sp.penalty_freq;
            p.penalty_present = sp.penalty_present;
            const bool has_pen =
                sp.penalty_last_n > 0 &&
                (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f ||
                 sp.penalty_present != 0.0f);
            p.penalty_last_n = has_pen ? sp.penalty_last_n : 0;
            p.seed = sp.seed;
            p.counter = step_ctr;
            p.gumbel = use_gumbel && !p.greedy;
            return p;
        }

        fn ensure_pen_rows(int rows, int h) -> void
        {
            const int need = rows * h;
            if (need > s.pen_cap)
            {
                if (s.d_pen_rows)
                {
                    cudaFree(s.d_pen_rows);
                    s.d_pen_rows = nullptr;
                }
                cuda_ok(cudaMalloc(&s.d_pen_rows, (size_t)need * sizeof(i32)),
                        "q4 d_pen");
                s.pen_cap = need;
            }
            if (need > s.h_pen_cap)
            {
                if (s.h_pen_pinned)
                    cudaFreeHost(s.h_pen_pinned);
                cuda_ok(cudaHostAlloc(&s.h_pen_pinned,
                                      (size_t)need * sizeof(i32),
                                      cudaHostAllocDefault),
                        "q4 h_pen");
                s.h_pen_cap = need;
            }
        }

        fn mtp_step(const i32 *next_toks, const float *h_in, int first_pos,
                    int n_tokens, bool kv_only, i32 *draft_tok_out,
                    const SamplerParams *draft_sp = nullptr,
                    const i32 *draft_hist = nullptr, int draft_hlen = 0,
                    const i32 *next_tok_dev = nullptr,
                    i32 *draft_tok_dev = nullptr) -> void
        {
            const hparams &hp = m.hp;
            if (!m.mtp.on)
                return;
            s.ensure_kv_rows(hp, first_pos + n_tokens, ec, stream);
            if (next_tok_dev && !m.tok_embd_host && n_tokens == 1)
            {
                upload_tok_pos(nullptr, first_pos, 1, false);
                iq_embed_rows(m.tok_embd.type, m.tok_embd.data,
                              m.embd_row_bytes, next_tok_dev, 1, hp.n_embd,
                              s.embd, stream);
            }
            else
                embed_tokens(next_toks, first_pos, n_tokens);

            SamplerParams def_greedy{};
            def_greedy.temperature = 0.0f;
            def_greedy.greedy = true;
            const SamplerParams &sp_use = draft_sp ? *draft_sp : def_greedy;
            const bool pure_greedy =
                sp_use.greedy &&
                (draft_hlen <= 0 ||
                 (sp_use.penalty_repeat == 1.0f && sp_use.penalty_freq == 0.0f &&
                  sp_use.penalty_present == 0.0f));
            const bool use_px = use_draft_proxy && m.draft_proxy != nullptr;
            const int head_mode = use_px ? (pure_greedy ? 2 : 1) : 0;
            const bool want_draft = draft_tok_out != nullptr || draft_tok_dev != nullptr;

            auto run_mtp_body = [&](int qsa_p_ovr)
            {
                q4_mtp_eh_prep(s.embd, h_in, m.mtp.enorm, m.mtp.hnorm,
                               s.mtp_eh_in, hp.n_embd, hp.hc, n_tokens, hp.eps,
                               stream);
                mm_run(m.mtp.eh_proj, s.mtp_eh_in, s.res_hc_mtp,
                       n_tokens * hp.hc, s, stream);
                const layer_t &L = m.mtp.block;
                hc_mix_run(L.hc_attn, s.res_hc_mtp, s.xn, s.mixed, s.inj,
                           n_tokens, hp, s, false, stream);
                run_attn_sub(L, s.mixed, s.sub_out, first_pos, n_tokens,
                             kv_only, qsa_p_ovr);
                if (kv_only)
                    return;
                const bool mtp_q8 = hc_q8_ok(L.hc_ffn, true, n_tokens, hp);
                q4_hc_combine_norm(s.res_hc_mtp, s.sub_out, s.inj,
                                   L.hc_ffn.norm, s.xn, hp.n_embd, hp.hc,
                                   n_tokens, hp.eps, stream,
                                   mtp_q8 ? s.q8_scratch : nullptr);
                hc_mix_run(L.hc_ffn, s.res_hc_mtp, s.xn, s.mixed, s.inj,
                           n_tokens, hp, s, true, stream, mtp_q8);
                run_moe_sub(L, m.mtp.exp_layer_idx, s.mixed, s.sub_out,
                            n_tokens, n_tokens <= 8);
                q4_hc_combine(s.res_hc_mtp, s.sub_out, s.inj, hp.n_embd, hp.hc,
                              n_tokens, stream);
                cuda_ok(cudaMemcpyAsync(
                            s.h_mtp_cur,
                            s.res_hc_mtp +
                                (size_t)(n_tokens - 1) * hp.hc_dim(),
                            (size_t)hp.hc_dim() * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
                        "q4 mtp hcur");
                if (!want_draft)
                    return;
                hc_mix_run(m.mtp.hc_head, s.h_mtp_cur, s.xn, s.mixed, nullptr,
                           1, hp, s, false, stream);
                if (head_mode >= 1)
                {
                    ink_quantize_q8_1(s.mixed, s.q8_scratch, hp.n_embd, 1,
                                      stream);
                    ink_head2(m.draft_proxy, m.output.data, m.output.type,
                              s.q8_scratch, s.mixed, s.proxy_logits,
                              s.proxy_aux, s.logits, hp.n_embd, hp.n_vocab,
                              hp.n_vocab, 0.0f, stream, 1, ink_head_select);
                    if (head_mode == 2)
                        ink_head2_pick(s.proxy_aux, s.logits, s.d_pick, stream);
                }
                else
                    mm_run(m.output, s.mixed, s.logits, 1, s, stream);
            };

            const bool can_g =
                graph_en && !prof_on && n_tokens == 1 && !kv_only &&
                want_draft && m.mtp.block.compress_ratio > 0 &&
                hp.idx_pool > 1 && ec.fast_all_vram(m.mtp.exp_layer_idx) &&
                (h_in == s.h_nextn_save || h_in == s.h_mtp_cur);
            bool ran_body = false;
            if (can_g)
            {
                sync_graph_epochs();
                s.ensure_attn_scratch(q4_sparse_attn_scratch_bytes(
                    1, hp.n_head, hp.max_sel()));
                const int qsa_p =
                    (s.mtp_attn_idx >= 0 &&
                     m.mtp.block.attn_idx == s.mtp_attn_idx)
                        ? 0
                        : qsa_pool_bucket(first_pos);
                const mtp_graph_key key{h_in == s.h_nextn_save ? 0 : 1, qsa_p,
                                        head_mode};
                auto &slot = mtp_graphs[key];
                if (slot.runs++ == 0)
                {
                    run_mtp_body(qsa_p);
                    ran_body = true;
                }
                else if (replay_graph(slot.g, [&] { run_mtp_body(qsa_p); }))
                {
                    ec.stat_vram_hits += (u64)hp.n_used;
                    ran_body = true;
                }
                else
                {
                    graph_en = false;
                    trunk_graphs.clear();
                    mtp_graphs.clear();
                }
            }
            if (!ran_body)
                run_mtp_body(0);
            if (kv_only || !want_draft)
                return;
            if (draft_tok_dev)
            {
                if (head_mode == 2)
                    cuda_ok(cudaMemcpyAsync(draft_tok_dev, s.d_pick,
                                            sizeof(i32),
                                            cudaMemcpyDeviceToDevice, stream),
                            "q4 mtp pick d2d");
                else
                    sample_tokens(s.logits, 1, hp.n_vocab, draft_hist,
                                  draft_hlen, sp_use, draft_tok_dev, stream);
                return;
            }
            if (head_mode != 2)
                sample_tokens(s.logits, 1, hp.n_vocab, draft_hist, draft_hlen,
                              sp_use, s.d_pick, stream);
            cuda_ok(cudaMemcpyAsync(s.h_step_io + 18, s.d_pick, sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "q4 mtp pick");
            cuda_ok(cudaStreamSynchronize(stream), "q4 mtp sync");
            *draft_tok_out = s.h_step_io[18];
        }

        fn sample_row(int row_idx, const sampling &sp, const i32 *hist_dev,
                      int hist_len, u64 step_ctr,
                      bool use_gumbel = false) -> i32
        {
            const SamplerParams p = make_sampler_params(sp, step_ctr, use_gumbel);
            sample_tokens(s.logits + (size_t)row_idx * m.hp.n_vocab, 1,
                          m.hp.n_vocab, hist_dev, hist_len, p, s.d_pick,
                          stream);
            cuda_ok(cudaMemcpyAsync(s.h_step_io + 9, s.d_pick, sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "q4 pick");
            cuda_ok(cudaStreamSynchronize(stream), "q4 pick sync");
            return s.h_step_io[9];
        }

        fn is_stop_tok(i32 tok) const -> bool
        {
            return tok == m.hp.eos_id || tok == m.hp.pad_id;
        }

        struct pld_drafter
        {
            cx static u32 tab_bits = 18;
            cx static u32 tab_sz = 1u << tab_bits;
            cx static u32 tab_mask = tab_sz - 1u;
            cx static u32 pair_bits_lg2 = 19;
            cx static u32 pair_words = 1u << (pair_bits_lg2 - 6);
            cx static u32 pair_mask = (1u << pair_bits_lg2) - 1u;

            std::vector<i32> tab4;
            std::vector<i32> tab3;
            std::vector<u64> pair_bits;
            int indexed = 0;
            i32 anchor_tok = -1;

            static il fn h2(i32 a, i32 b) noexcept -> u32
            {
                u64 h = (u64)(u32)a * 0x9e3779b185ebca87ull;
                h ^= (u64)(u32)b * 0xc2b2ae3d27d4eb4full + (h >> 15);
                return (u32)((h ^ (h >> 29)) & pair_mask);
            }

            static il fn h3(i32 a, i32 b, i32 c) noexcept -> u32
            {
                u64 h = (u64)(u32)a * 0x9e3779b185ebca87ull;
                h ^= (u64)(u32)b * 0xc2b2ae3d27d4eb4full + (h >> 17);
                h ^= (u64)(u32)c * 0x165667b19e3779f9ull + (h << 13);
                return (u32)((h ^ (h >> 31)) & tab_mask);
            }

            static il fn h4(i32 a, i32 b, i32 c, i32 d) noexcept -> u32
            {
                u64 h = (u64)(u32)a * 0x9e3779b185ebca87ull;
                h ^= (u64)(u32)b * 0xc2b2ae3d27d4eb4full;
                h = (h << 19) | (h >> 45);
                h ^= (u64)(u32)c * 0x165667b19e3779f9ull;
                h ^= (u64)(u32)d * 0x27d4eb2f165667c5ull;
                return (u32)((h ^ (h >> 29)) & tab_mask);
            }

            fn reset() -> void
            {
                if (tab4.size() != tab_sz)
                {
                    tab4.assign(tab_sz, -1);
                    tab3.assign(tab_sz, -1);
                    pair_bits.assign(pair_words, 0ull);
                }
                else
                {
                    std::fill(tab4.begin(), tab4.end(), -1);
                    std::fill(tab3.begin(), tab3.end(), -1);
                    std::fill(pair_bits.begin(), pair_bits.end(), 0ull);
                }
                indexed = 0;
                anchor_tok = -1;
            }

            fn sync(const std::vector<i32> &toks) -> void
            {
                const int n = (int)toks.size();
                if (tab4.size() != tab_sz || indexed > n ||
                    (indexed > 0 && toks[indexed - 1] != anchor_tok))
                    reset();
                const int lim = n - 1;
                for (int i = std::max(1, indexed); i < lim; ++i)
                {
                    const u32 pb = h2(toks[i - 1], toks[i]);
                    pair_bits[pb >> 6] |= (1ull << (pb & 63u));
                    if (i >= 2)
                        tab3[h3(toks[i - 2], toks[i - 1], toks[i])] = i;
                    if (i >= 3)
                        tab4[h4(toks[i - 3], toks[i - 2], toks[i - 1],
                                toks[i])] = i;
                }
                if (lim > indexed)
                {
                    indexed = lim;
                    anchor_tok = toks[indexed - 1];
                }
            }

            fn has_pair(const std::vector<i32> &toks, i32 cur) const -> bool
            {
                if (pair_bits.size() != pair_words || toks.empty())
                    return false;
                const u32 pb = h2(toks.back(), cur);
                return ((pair_bits[pb >> 6] >> (pb & 63u)) & 1ull) != 0ull;
            }

            template <class StopFn>
            fn query(const std::vector<i32> &toks, const i32 *tail, int n_tail,
                     i32 *out, int max_k, int turn_floor,
                     StopFn &&is_stop) const -> int
            {
                if (max_k <= 0 || tab4.size() != tab_sz)
                    return 0;
                const int nh = (int)toks.size();
                const int total = nh + n_tail;
                if (total < 3)
                    return 0;
                auto at = [&](int idx) -> i32
                { return idx < nh ? toks[idx] : tail[idx - nh]; };
                const i32 c0 = at(total - 1);
                const i32 c1 = at(total - 2);
                const i32 c2 = at(total - 3);
                const u32 pb = h2(c1, c0);
                if (((pair_bits[pb >> 6] >> (pb & 63u)) & 1ull) == 0ull)
                    return 0;
                const bool has4 = total >= 4;
                const i32 c3 = has4 ? at(total - 4) : -1;

                int hit = -1;
                int cap_k = max_k;
                const int loc_hi = nh - 2;
                const int loc_lo4 = std::max(3, nh - 4096);
                if (has4)
                {
                    for (int i = loc_hi; i >= loc_lo4; --i)
                        if (toks[i] == c0 && toks[i - 1] == c1 &&
                            toks[i - 2] == c2 && toks[i - 3] == c3)
                        {
                            hit = i;
                            break;
                        }
                }
                if (hit < 0 && has4)
                {
                    const int p = tab4[h4(c3, c2, c1, c0)];
                    if (p >= 3 && p <= nh - 2 && toks[p] == c0 &&
                        toks[p - 1] == c1 && toks[p - 2] == c2 &&
                        toks[p - 3] == c3)
                        hit = p;
                }
                if (hit < 0)
                {
                    const int loc_lo3 = std::max(2, nh - 2048);
                    for (int i = loc_hi; i >= loc_lo3; --i)
                        if (toks[i] == c0 && toks[i - 1] == c1 &&
                            toks[i - 2] == c2)
                        {
                            hit = i;
                            cap_k = std::min(max_k, 6);
                            break;
                        }
                }
                if (hit < 0 && n_tail >= 2)
                {
                    const int p = tab3[h3(c2, c1, c0)];
                    if (p >= turn_floor && p <= nh - 2 && toks[p] == c0 &&
                        toks[p - 1] == c1 && toks[p - 2] == c2)
                    {
                        hit = p;
                        cap_k = std::min(max_k, 6);
                    }
                }
                if (hit < 0 && n_tail >= 2 && nh - 2 >= turn_floor)
                {
                    const int lo2 = std::max(1, turn_floor);
                    for (int i = loc_hi; i >= lo2; --i)
                        if (toks[i] == c0 && toks[i - 1] == c1)
                        {
                            hit = i;
                            cap_k = std::min(max_k, 4);
                            break;
                        }
                }
                if (hit < 0)
                    return 0;

                int got = 0;
                for (int k = 0; k < cap_k && hit + 1 + k < nh; ++k)
                {
                    const i32 cand = toks[hit + 1 + k];
                    if (is_stop(cand))
                        break;
                    out[got++] = cand;
                }
                return got;
            }
        };
        pld_drafter pld;

        template <class Emit, class Stop, class Prog, class Resume>
        fn generate(const std::vector<i32> &prompt, int max_new,
                    const sampling &sp, Emit &&emit, Stop &&stopped,
                    Prog &&prog, Resume &&on_resume) -> gen_res
        {
            gen_res r;
            const auto t0 = steady::now();
            const hparams &hp = m.hp;
            const int n_prompt = (int)prompt.size();

            int common = 0;
            if (!held_tokens.empty())
            {
                const int lim = std::min((int)held_tokens.size(), n_prompt - 1);
                while (common < lim && held_tokens[common] == prompt[common])
                    ++common;
            }
            if (common != cur_pos || cur_pos == 0)
            {
                bool rewound = false;
                if (ckpt.valid && ckpt.pos > 0 && ckpt.pos <= n_prompt - 1)
                {
                    int cc = 0;
                    while (cc < ckpt.pos && ckpt.tokens[cc] == prompt[cc])
                        ++cc;
                    if (cc == ckpt.pos)
                    {
                        restore_ckpt();
                        common = ckpt.pos;
                        rewound = true;
                    }
                }
                if (!rewound)
                {
                    reset_session();
                    common = 0;
                }
            }
            if (common > 0 && m.mtp.on && spec_k > 0)
            {
                if (mtp_kv_pos == common - 1)
                {
                    mtp_step(&prompt[common], s.h_nextn_save, common - 1, 1,
                             true, nullptr);
                    mtp_kv_pos = common;
                    has_mtp_kv = true;
                }
                else if (mtp_kv_pos != common)
                {
                    reset_session();
                    common = 0;
                }
            }
            if (common > 0)
            {
                r.reused = common;
                on_resume(common);
            }

            const int n_new_prompt = n_prompt - common;
            if (n_new_prompt > max_spec_win)
                s.ensure_prefill_scratch(m, ec, stream);

            std::vector<i32> prefix(prompt.begin(), prompt.begin() + common);
            const int chunk_cap = s.prefill_mapped ? s.max_t : max_spec_win;
            const int ckpt_split =
                (n_prompt >= 64 && common < n_prompt - 1) ? (n_prompt - 1) : 0;
            int mtp_pf_win =
                (s.mtp_attn_idx >= 0) ? std::min(state_t::mtp_ring_win, 512)
                                      : 32768;
            if (const char *mw = std::getenv("LITOR_Q4_MTP_PF_WINDOW"))
                mtp_pf_win = std::max(0, std::atoi(mw));
            for (int p = common; p < n_prompt;)
            {
                if (stopped())
                {
                    s.release_prefill_scratch(m, ec, vram_reserve, stream);
                    reset_session();
                    r.finish = "stop";
                    return r;
                }
                const int stop_at =
                    (ckpt_split > 0 && p < ckpt_split) ? ckpt_split : n_prompt;
                const int n_tok = std::min(chunk_cap, stop_at - p);
                const bool is_last = (p + n_tok == n_prompt);
                const bool at_ckpt = (ckpt_split > 0 && p + n_tok == ckpt_split);
                forward_trunk(prompt.data() + p, p, n_tok, is_last,
                              n_tok - 1, true, n_tok <= 8 && !at_ckpt, prefix);
                if (m.mtp.on && spec_k > 0)
                {
                    const int mtp_n = (is_last || at_ckpt) ? (n_tok - 1) : n_tok;
                    const int mtp_min_p =
                        mtp_pf_win > 0 ? std::max(0, n_prompt - mtp_pf_win) : 0;
                    const int off_m =
                        p < mtp_min_p ? std::min(mtp_n, mtp_min_p - p) : 0;
                    if (mtp_n > off_m)
                    {
                        const int run_m = mtp_n - off_m;
                        std::vector<i32> next_ids(run_m);
                        for (int i = 0; i < run_m; ++i)
                            next_ids[i] = prompt[p + off_m + i + 1];
                        mtp_step(next_ids.data(),
                                 s.res_hc + (size_t)off_m * hp.hc_dim(),
                                 p + off_m, run_m, true, nullptr);
                        mtp_kv_pos = p + mtp_n;
                        has_mtp_kv = true;
                    }
                }
                for (int i = 0; i < n_tok; ++i)
                    prefix.push_back(prompt[p + i]);
                p += n_tok;
                r.prompt_read += n_tok;
                if (at_ckpt)
                {
                    cur_pos = p;
                    held_tokens = prefix;
                    save_ckpt();
                    if (m.mtp.on && spec_k > 0 && p < n_prompt)
                    {
                        mtp_step(&prompt[p], s.h_nextn_save, p - 1, 1, true,
                                 nullptr);
                        mtp_kv_pos = p;
                        has_mtp_kv = true;
                    }
                }
                prog(p, r.prompt_read, 1e3 * seconds(t0, steady::now()));
            }
            if (max_new > 0)
                s.ensure_kv_rows(
                    hp,
                    std::min(s.n_ctx, n_prompt + std::min(max_new + 16, 512)),
                    ec, stream);
            if (s.prefill_mapped)
                s.release_prefill_scratch(m, ec, vram_reserve, stream);
            if (n_new_prompt >= 512)
                ec.rebalance_hot_vram(stream);
            if (n_new_prompt >= 64)
                ec.cap_prefill_heat(n_new_prompt >= 16384 ? 0.35f : 0.65f);
            cur_pos = n_prompt;
            held_tokens = prompt;
            cuda_ok(cudaMemcpyAsync(s.d_history, held_tokens.data(),
                                    held_tokens.size() * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "q4 hist");

            u64 ctr = 1;
            i32 cur = sample_row(0, sp, s.d_history, (int)held_tokens.size(),
                                 ctr++);
            r.prompt_ms = 1e3 * seconds(t0, steady::now());
            r.tokens.push_back(cur);
            emit(cur);
            if (is_stop_tok(cur) || (int)r.tokens.size() >= max_new ||
                cur_pos >= s.n_ctx - 1)
            {
                r.finish = is_stop_tok(cur) ? "stop" : "length";
                return r;
            }

            const auto t1 = steady::now();
            if (prof_on)
            {
                if (r.prompt_read >= 256)
                {
                    const double k_inv = 1000.0 / (double)r.prompt_read;
                    std::fprintf(
                        stderr,
                        "q4 pf_prof ms/1ktok (read=%d slots=%zu): hc=%.1f "
                        "gdn=%.1f attn=%.1f ple=%.1f route=%.1f hits=%.1f "
                        "miss=%.1f shexp=%.1f head=%.1f\n",
                        r.prompt_read, ec.vram_slots_total, prof_hc_ms * k_inv,
                        prof_gdn_ms * k_inv, prof_attn_ms * k_inv,
                        prof_ple_ms * k_inv, ec.prof_route_ms * k_inv,
                        ec.prof_hits_ms * k_inv, ec.prof_miss_ms * k_inv,
                        prof_shexp_ms * k_inv, prof_head_ms * k_inv);
                    std::fflush(stderr);
                }
                prof_reset();
            }
            const bool use_mtp = m.mtp.on && spec_k > 0;
            const bool has_pen =
                sp.penalty_last_n > 0 &&
                (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f ||
                 sp.penalty_present != 0.0f);
            const int pen_h = has_pen ? std::min(sp.penalty_last_n, s.n_ctx) : 0;
            int dec_prom_ovr = -1;
            if (const char *dp_e = std::getenv("LITOR_Q4_DEC_PROMOTE"))
                dec_prom_ovr = (*dp_e == '1') ? 1 : 0;
            bool allow_pld = true;
            if (const char *pld_e = std::getenv("LITOR_Q4_PLD"))
                allow_pld = (*pld_e != '0');
            int pld_max_k = 7;
            if (const char *pk_e = std::getenv("LITOR_Q4_PLD_MAX"))
                pld_max_k = std::clamp(std::atoi(pk_e), 1, max_spec_win - 1);
            const bool base_uva_dec = ec.uva_decode_en;
            const char *uva_ovr = std::getenv("LITOR_Q4_UVA_DECODE");
            const char *au_e = std::getenv("LITOR_Q4_AUTO_UVA");
            bool auto_uva = (uva_ovr == nullptr) && !prof_on && graph_en &&
                            (ec.mmap_experts_total == 0) &&
                            (au_e != nullptr && *au_e == '1');
            int uva_warm_steps = (r.reused >= 2048) ? 6 : 24;
            if (const char *uw_e = std::getenv("LITOR_Q4_UVA_WARM"))
                uva_warm_steps = std::max(0, std::atoi(uw_e));
            struct uva_guard_t
            {
                expert_cache &ec_ref;
                bool prev;
                ~uva_guard_t() { ec_ref.uva_decode_en = prev; }
            } uva_guard{ec, base_uva_dec};
            const int turn_floor = std::max(1, n_prompt);

            while ((int)r.tokens.size() < max_new && cur_pos < s.n_ctx - 1 &&
                   !stopped())
            {
                ++r.steps;
                if (auto_uva && !ec.uva_decode_en && r.steps > uva_warm_steps)
                    ec.uva_decode_en = true;
                const bool dec_prom =
                    !ec.uva_decode_en &&
                    (dec_prom_ovr >= 0 ? (dec_prom_ovr != 0) : (r.steps <= 28));
                const int remain =
                    std::min(max_new - (int)r.tokens.size(),
                             s.n_ctx - 1 - cur_pos);
                const int max_win_k = std::min(max_spec_win - 1, remain - 1);
                const int mtp_cap_k =
                    use_mtp ? std::min(spec_k, max_win_k) : 0;
                const int pld_cap_k =
                    allow_pld ? std::min(pld_max_k, max_win_k) : 0;
                if (mtp_cap_k <= 0 && pld_cap_k <= 0)
                {
                    if (use_mtp && cur_pos > 0)
                    {
                        mtp_step(&cur, s.h_nextn_save, cur_pos - 1, 1, true,
                                 nullptr);
                        mtp_kv_pos = cur_pos;
                        has_mtp_kv = true;
                    }
                    forward_trunk(&cur, cur_pos, 1, true, 0, true, dec_prom,
                                  held_tokens);
                    held_tokens.push_back(cur);
                    upload_i32_async(s.d_history + cur_pos, &cur, 1,
                                     "q4 hist 1");
                    ++cur_pos;
                    cur = sample_row(0, sp, s.d_history, cur_pos, ctr++,
                                     use_mtp);
                    r.tokens.push_back(cur);
                    emit(cur);
                    if (is_stop_tok(cur))
                    {
                        r.finish = "stop";
                        break;
                    }
                    continue;
                }

                if (pld_cap_k > 0)
                    pld.sync(held_tokens);

                i32 *win = s.h_step_io + 10;
                win[0] = cur;
                const auto tm0 = prof_on ? steady::now() : steady::time_point{};
                int k_draft = 0;
                bool mtp_j0_ran = false;
                bool pure_mtp_step = false;
                bool win_on_dev = false;

                if (pld_cap_k >= 2)
                {
                    k_draft = pld.query(
                        held_tokens, &cur, 1, win + 1, pld_cap_k, turn_floor,
                        [&](i32 tk) { return is_stop_tok(tk); });
                }

                const bool gpu_rollout = !m.tok_embd_host && !has_pen;
                if (k_draft == 0 && mtp_cap_k > 0)
                {
                    const int eff_mtp_k =
                        (ec.layers[0].all_vram || ec.mmap_experts_total == 0)
                            ? std::min(mtp_cap_k, 6)
                            : std::min(mtp_cap_k, 2);
                    if (gpu_rollout)
                    {
                        upload_i32_async(s.d_win, &cur, 1, "q4 win0");
                        for (int j = 0; j < eff_mtp_k; ++j)
                        {
                            const float *hin =
                                (j == 0) ? s.h_nextn_save : s.h_mtp_cur;
                            const SamplerParams dp =
                                make_sampler_params(sp, ctr + (u64)j, true);
                            mtp_step(nullptr, hin, cur_pos - 1 + j, 1, false,
                                     nullptr, &dp, nullptr, 0, s.d_win + j,
                                     s.d_win + 1 + j);
                        }
                        cuda_ok(cudaMemcpyAsync(win + 1, s.d_win + 1,
                                                (size_t)eff_mtp_k * sizeof(i32),
                                                cudaMemcpyDeviceToHost, stream),
                                "q4 mtp win d2h");
                        cuda_ok(cudaStreamSynchronize(stream),
                                "q4 mtp win sync");
                        k_draft = eff_mtp_k;
                        mtp_j0_ran = true;
                        pure_mtp_step = true;
                        win_on_dev = true;
                        if (pld_cap_k > k_draft && !is_stop_tok(win[k_draft]))
                        {
                            const int ext = pld.query(
                                held_tokens, win, 1 + k_draft,
                                win + 1 + k_draft, pld_cap_k - k_draft,
                                turn_floor,
                                [&](i32 tk) { return is_stop_tok(tk); });
                            if (ext > 0)
                            {
                                k_draft += ext;
                                win_on_dev = false;
                            }
                        }
                    }
                    else
                    {
                        i32 dt = cur;
                        for (int j = 0; j < eff_mtp_k; ++j)
                        {
                            const float *hin =
                                (j == 0) ? s.h_nextn_save : s.h_mtp_cur;
                            const SamplerParams dp =
                                make_sampler_params(sp, ctr + (u64)j, true);
                            const i32 *d_ph = nullptr;
                            if (has_pen)
                            {
                                ensure_pen_rows(1, pen_h);
                                const i64 avail =
                                    (i64)held_tokens.size() + j + 1;
                                const int take =
                                    (int)std::min<i64>(pen_h, avail);
                                std::fill(s.h_pen_pinned,
                                          s.h_pen_pinned + (pen_h - take), -1);
                                for (int q = 0; q < take; ++q)
                                {
                                    const i64 idx = avail - take + q;
                                    s.h_pen_pinned[pen_h - take + q] =
                                        idx < (i64)held_tokens.size()
                                            ? held_tokens[idx]
                                            : win[idx - (i64)held_tokens.size()];
                                }
                                cuda_ok(cudaMemcpyAsync(
                                            s.d_pen_rows, s.h_pen_pinned,
                                            (size_t)pen_h * sizeof(i32),
                                            cudaMemcpyHostToDevice, stream),
                                        "q4 pen d");
                                d_ph = s.d_pen_rows;
                            }
                            i32 pred = 0;
                            mtp_step(&dt, hin, cur_pos - 1 + j, 1, false, &pred,
                                     &dp, d_ph, pen_h);
                            win[1 + j] = pred;
                            dt = pred;
                            if (j == 0 && pld_cap_k >= 2 && !is_stop_tok(pred))
                            {
                                const int ext = pld.query(
                                    held_tokens, win, 2, win + 2,
                                    std::max(0, pld_cap_k - 1), turn_floor,
                                    [&](i32 tk) { return is_stop_tok(tk); });
                                if (ext > 0)
                                {
                                    k_draft = 1 + ext;
                                    mtp_j0_ran = true;
                                    break;
                                }
                            }
                            k_draft = j + 1;
                            mtp_j0_ran = true;
                            pure_mtp_step = true;
                        }
                    }
                }

                if (ec.uva_decode_en && k_draft > 0)
                {
                    const int base_k = mtp_cap_k > 0 ? mtp_cap_k : 1;
                    if (k_draft > base_k && k_draft < max_win_k)
                    {
                        if (k_draft >= 5 && max_win_k >= 7)
                        {
                            while (k_draft < 7)
                            {
                                win[1 + k_draft] = win[k_draft];
                                ++k_draft;
                            }
                            win_on_dev = false;
                        }
                        else
                            k_draft = base_k;
                    }
                }
                (void)pure_mtp_step;
                prof_mark(prof_mtp_ms, tm0, "q4 prof mtp_draft", -1, k_draft);

                if (k_draft <= 0)
                {
                    if (use_mtp && cur_pos > 0)
                    {
                        mtp_step(&cur, s.h_nextn_save, cur_pos - 1, 1, true,
                                 nullptr);
                        mtp_kv_pos = cur_pos;
                        has_mtp_kv = true;
                    }
                    forward_trunk(&cur, cur_pos, 1, true, 0, true, dec_prom,
                                  held_tokens);
                    held_tokens.push_back(cur);
                    upload_i32_async(s.d_history + cur_pos, &cur, 1,
                                     "q4 hist 1");
                    ++cur_pos;
                    cur = sample_row(0, sp, s.d_history, cur_pos, ctr++,
                                     use_mtp);
                    r.tokens.push_back(cur);
                    emit(cur);
                    if (is_stop_tok(cur))
                    {
                        r.finish = "stop";
                        break;
                    }
                    continue;
                }

                if (use_mtp && !mtp_j0_ran && cur_pos > 0)
                    cuda_ok(cudaMemcpyAsync(
                                s.h_mtp_cur, s.h_nextn_save,
                                (size_t)hp.hc_dim() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                            "q4 save hprev pld");

                prof_mark(prof_mtp_ms, tm0, "q4 prof mtp0", -1, k_draft);
                r.drafts_offered += k_draft;

                forward_trunk(win, cur_pos, 1 + k_draft, true, 0, false,
                              dec_prom, held_tokens);
                if (!win_on_dev)
                    upload_i32_async(s.d_win, win, 1 + k_draft, "q4 cp win");
                const SamplerParams vp = make_sampler_params(sp, ctr, true);
                const i32 *v_ph = nullptr;
                if (has_pen)
                {
                    ensure_pen_rows(1 + k_draft, pen_h);
                    penalty_rows(held_tokens.data(), (i64)held_tokens.size(),
                                 win, 1 + k_draft, pen_h, s.h_pen_pinned);
                    cuda_ok(cudaMemcpyAsync(
                                s.d_pen_rows, s.h_pen_pinned,
                                (size_t)(1 + k_draft) * pen_h * sizeof(i32),
                                cudaMemcpyHostToDevice, stream),
                            "q4 pen v");
                    v_ph = s.d_pen_rows;
                }
                sample_tokens(s.logits, 1 + k_draft, hp.n_vocab, v_ph, pen_h,
                              vp, s.d_pick, stream);

                const int max_rem = max_new - (int)r.tokens.size();
                if (!prof_on && hp.n_gdn_layers > 0 && s.d_gdn_states)
                {
                    q4_accept_spec(s.d_pick, s.d_win, k_draft, hp.eos_id,
                                   hp.pad_id, max_rem, s.d_n_keep, stream);
                    q4_commit_gdn_all(s.d_gdn_states, s.d_gdn_convs,
                                      s.d_gdn_qkv_saves, s.d_gdn_alpha_saves,
                                      s.d_gdn_beta_saves, s.d_conv_ws,
                                      s.d_dt_biases, s.d_ssm_as, s.d_n_keep,
                                      hp.n_gdn_layers, hp.conv_dim(),
                                      hp.ssm_k_heads, hp.ssm_v_heads, hp.eps,
                                      stream);
                    cuda_ok(cudaMemcpyAsync(s.h_step_io, s.d_pick,
                                            (size_t)(1 + k_draft) * sizeof(i32),
                                            cudaMemcpyDeviceToHost, stream),
                            "q4 pick batch");
                    cuda_ok(cudaMemcpyAsync(s.h_step_io + 8, s.d_n_keep,
                                            sizeof(i32), cudaMemcpyDeviceToHost,
                                            stream),
                            "q4 keep d2h");
                    cuda_ok(cudaStreamSynchronize(stream),
                            "q4 pick batch sync");
                    const int n_keep = s.h_step_io[8];
                    r.drafts_accepted += (n_keep - 1);
                    ctr += (u64)n_keep;
                    commit_ple_state(n_keep);
                }
                else
                {
                    cuda_ok(cudaMemcpyAsync(s.h_step_io, s.d_pick,
                                            (size_t)(1 + k_draft) * sizeof(i32),
                                            cudaMemcpyDeviceToHost, stream),
                            "q4 pick batch");
                    cuda_ok(cudaStreamSynchronize(stream),
                            "q4 pick batch sync");
                    int n_acc = 0;
                    while (n_acc < k_draft && s.h_step_io[n_acc] == win[1 + n_acc])
                    {
                        if (is_stop_tok(s.h_step_io[n_acc]) ||
                            1 + n_acc >= max_rem)
                            break;
                        ++n_acc;
                    }
                    r.drafts_accepted += n_acc;
                    const int n_keep = 1 + n_acc;
                    s.h_step_io[8] = n_keep;
                    ctr += (u64)n_keep;
                    const auto tc0 =
                        prof_on ? steady::now() : steady::time_point{};
                    commit_verify_state(n_keep);
                    prof_mark(prof_commit_ms, tc0, "q4 prof commit", -1, n_keep);
                }

                const int n_keep = s.h_step_io[8];
                const i32 *target_tok = s.h_step_io;
                for (int j = 0; j < n_keep; ++j)
                    held_tokens.push_back(win[j]);
                upload_i32_async(s.d_history + cur_pos, win, n_keep,
                                 "q4 hist v");
                if (use_mtp && !mtp_j0_ran && cur_pos > 0)
                {
                    const auto tm1 =
                        prof_on ? steady::now() : steady::time_point{};
                    mtp_step(win, s.h_mtp_cur, cur_pos - 1, 1, true, nullptr);
                    prof_mark(prof_mtp_ms, tm1, "q4 prof mtp_pld0", -1, 1);
                }
                if (use_mtp && n_keep > 1)
                {
                    const auto tm1 =
                        prof_on ? steady::now() : steady::time_point{};
                    mtp_step(win + 1, s.h_nextn_save, cur_pos, n_keep - 1, true,
                             nullptr);
                    prof_mark(prof_mtp_ms, tm1, "q4 prof mtp_kv", -1,
                              n_keep - 1);
                    cuda_ok(cudaMemcpyAsync(
                                s.h_nextn_save,
                                s.h_nextn_save +
                                    (size_t)(n_keep - 1) * hp.hc_dim(),
                                (size_t)hp.hc_dim() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                            "q4 mtp keep h");
                }
                else if (!use_mtp && m.mtp.on && n_keep > 1)
                {
                    cuda_ok(cudaMemcpyAsync(
                                s.h_nextn_save,
                                s.h_nextn_save +
                                    (size_t)(n_keep - 1) * hp.hc_dim(),
                                (size_t)hp.hc_dim() * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                            "q4 keep h");
                }
                cur_pos += n_keep;
                if (use_mtp)
                {
                    mtp_kv_pos = cur_pos - 1;
                    has_mtp_kv = true;
                }

                bool hit_eos = false;
                for (int j = 0; j < n_keep; ++j)
                {
                    const i32 tk = target_tok[j];
                    r.tokens.push_back(tk);
                    emit(tk);
                    cur = tk;
                    if (is_stop_tok(tk) || (int)r.tokens.size() >= max_new)
                    {
                        hit_eos = is_stop_tok(tk);
                        break;
                    }
                }
                if (hit_eos)
                {
                    r.finish = "stop";
                    break;
                }
            }
            r.decode_ms = 1e3 * seconds(t1, steady::now());
            if (prof_on && r.steps > 0)
            {
                const double s_inv = 1.0 / (double)r.steps;
                std::fprintf(
                    stderr,
                    "q4 dec_prof ms/step (steps=%d gen=%zu acc=%lld/%lld "
                    "tot=%.1f): mtp=%.2f hc=%.2f gdn=%.2f attn=%.2f ple=%.2f "
                    "route=%.2f hits=%.2f miss=%.2f shexp=%.2f head=%.2f "
                    "commit=%.2f\n",
                    r.steps, r.tokens.size(), (long long)r.drafts_accepted,
                    (long long)r.drafts_offered, r.decode_ms * s_inv,
                    prof_mtp_ms * s_inv, prof_hc_ms * s_inv,
                    prof_gdn_ms * s_inv, prof_attn_ms * s_inv,
                    prof_ple_ms * s_inv, ec.prof_route_ms * s_inv,
                    ec.prof_hits_ms * s_inv, ec.prof_miss_ms * s_inv,
                    prof_shexp_ms * s_inv, prof_head_ms * s_inv,
                    prof_commit_ms * s_inv);
                std::fflush(stderr);
            }
            return r;
        }
    };

    il fn serve_loop(engine_t &e, int n_ctx) -> int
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
                    while (!line.empty() &&
                           (line.back() == '\r' || line.back() == '\n'))
                        line.pop_back();
                    if (line == "STOP")
                    {
                        stop = true;
                        continue;
                    }
                    if (line.rfind("BSTOP ", 0) == 0)
                    {
                        stop = true;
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

        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        std::printf("INFO engine=litor-qwen4 context=%d expert_slots=%zu "
                    "expert_total=%d expert_mib=%zu "
                    "vram_free_mib=%zu vram_elastic=%d "
                    "conversation_cache_mib=0 conversation_cache_slots=0\n"
                    "READY %d stop\n",
                    n_ctx, e.ec.vram_slots_total,
                    e.m.hp.n_layer * e.m.hp.n_expert, e.ec.vram_bytes >> 20,
                    free_b >> 20, e.s.kv_elastic ? 1 : 0, n_ctx);
        std::fflush(stdout);

        for (;;)
        {
            std::string line;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&] { return !lines.empty() || eof; });
                if (lines.empty())
                    return 0;
                line = std::move(lines.front());
                lines.pop_front();
            }
            if (line == "QUIT")
                return 0;
            if (line.rfind("BCO ", 0) == 0)
            {
                std::printf("BCOK %d\n", std::atoi(line.c_str() + 4));
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("SWAP", 0) == 0)
                std::printf("SWAP rows=0\n");
            else if (line.rfind("VRAM", 0) == 0)
            {
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
                std::printf("VRAM expert_slots=%zu expert_cache_mib=%zu "
                            "expert_cache_full_mib=%zu vram_free_mib=%zu\n",
                            e.ec.vram_slots_total, e.ec.vram_bytes >> 20,
                            e.ec.vram_bytes >> 20, free_b >> 20);
            }
            else if (line.rfind("GEN ", 0) == 0)
            {
                int max_new = 0;
                sampling sp;
                std::vector<i32> ids;
                std::string err;
                if (!parse_gen(line, max_new, sp, ids, err) ||
                    (int)ids.size() + 1 > n_ctx)
                    std::printf("ERR %s\n",
                                err.empty() ? "prompt exceeds context"
                                            : err.c_str());
                else if (std::any_of(ids.begin(), ids.end(), [&](i32 id)
                                     { return id < 0 || id >= e.m.hp.n_vocab; }))
                    std::printf("ERR token id outside vocabulary\n");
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
                        [&] { return stop.load(); },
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
                    std::printf(
                        "DONE %zu %zu %.0f %.0f %s 0 0 %d 0 0 0 0 0 %d\n",
                        r.tokens.size(), ids.size(), r.prompt_ms, r.decode_ms,
                        r.finish, r.reused, r.prompt_read);
                    if (const char *st_e = std::getenv("LITOR_Q4_STAT");
                        st_e && *st_e == '1')
                    {
                        std::fprintf(
                            stderr,
                            "q4 stat: steps=%d gen=%zu acc=%lld/%lld "
                            "slots=%zu vram_hits=%llu ram_hits=%llu "
                            "cpu_hits=%llu\n",
                            r.steps, r.tokens.size(),
                            (long long)r.drafts_accepted,
                            (long long)r.drafts_offered,
                            e.ec.vram_slots_total,
                            (unsigned long long)e.ec.stat_vram_hits,
                            (unsigned long long)e.ec.stat_ram_hits,
                            (unsigned long long)e.ec.stat_cpu_hits);
                        std::fflush(stderr);
                    }
                    if (e.prof_on && r.tokens.size() > 1)
                    {
                        const double inv_t =
                            1.0 / (double)(r.tokens.size() - 1);
                        std::fprintf(
                            stderr,
                            "q4 prof ms/tok (slots=%zu): hc=%.2f gdn=%.2f "
                            "attn=%.2f ple=%.2f route=%.2f hits=%.2f "
                            "miss=%.2f shexp=%.2f head=%.2f mtp=%.2f "
                            "commit=%.2f\n",
                            e.ec.vram_slots_total, e.prof_hc_ms * inv_t,
                            e.prof_gdn_ms * inv_t, e.prof_attn_ms * inv_t,
                            e.prof_ple_ms * inv_t, e.ec.prof_route_ms * inv_t,
                            e.ec.prof_hits_ms * inv_t,
                            e.ec.prof_miss_ms * inv_t,
                            e.prof_shexp_ms * inv_t, e.prof_head_ms * inv_t,
                            e.prof_mtp_ms * inv_t, e.prof_commit_ms * inv_t);
                        std::fflush(stderr);
                    }
                }
            }
            else
                std::printf("ERR litor-qwen4 does not run '%s'\n",
                            line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
        }
    }

    il fn run(const GgufFile &file, const options &o) -> int
    {
        const auto t0 = steady::now();
        const char *ple_env = std::getenv("LITOR_PLE_GGUF");
        const std::string ple_ovr = ple_env ? ple_env : "";
        model_t m = load_model(file, o.model, ple_ovr);
        {
            int req_u = o.n_used;
            if (req_u <= 0)
                if (const char *nu = std::getenv("LITOR_Q4_N_USED"))
                    req_u = std::atoi(nu);
            if (req_u > 0)
                m.hp.n_used = std::clamp(req_u, 1, std::min(16, m.hp.n_expert));
            int am = o.expert_norm;
            if (am < 0)
                if (const char *am_e = std::getenv("LITOR_Q4_ALPHA_MODE"))
                    am = std::atoi(am_e);
            if (am < 0)
                am = (m.hp.n_used != m.hp.n_used_train) ? 2 : 0;
            m.hp.alpha_mode = std::clamp(am, 0, 2);
            m.hp.global_alpha = o.expert_alpha;
            if (const char *ga_e = std::getenv("LITOR_Q4_GLOBAL_ALPHA"))
                m.hp.global_alpha = (float)std::atof(ga_e);
        }

        cudaStream_t stream = nullptr;
        cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                "q4 stream");

        int prefill_use = o.prefill;
        if (const char *pf_e = std::getenv("LITOR_Q4_PREFILL"))
            prefill_use = std::clamp(std::atoi(pf_e), 1, 16384);
        else if (!o.prefill_set)
        {
            size_t fb0 = 0, tb0 = 0;
            cuda_ok(cudaMemGetInfo(&fb0, &tb0), "q4 pf meminfo");
            prefill_use = tb0 >= (48ull << 30)
                              ? 16384
                              : (tb0 >= (20ull << 30)
                                     ? 4096
                                     : (tb0 >= (11ull << 30) ? 3584
                                                             : o.prefill));
        }

        state_t s;
        s.init(m, o.n_ctx, prefill_use, o.kv_mode, stream);

        const char *q4_t_env = std::getenv("LITOR_Q4_TURBO");
        const bool q4_turbo = q4_t_env && *q4_t_env == '1';
        const int eff_spec =
            o.spec >= 0 ? (m.mtp.on ? o.spec : 0)
                        : (m.mtp.on ? (q4_turbo ? 5 : 4) : 0);
        const char *proxy_env = std::getenv("LITOR_Q4_DRAFT_PROXY");
        const bool want_proxy =
            eff_spec > 0 && (proxy_env ? (*proxy_env == '1') : true);
        if (want_proxy && m.mtp.on)
            build_draft_proxy(m, s, stream);

        ple_reader ple;
        if (m.hp.ple_layer >= 0)
        {
            if (m.shard2_path.empty())
                throw std::runtime_error(
                    "qwen4: missing shard 2 (PLE n-gram table)");
            const host_mem_info hm = query_host_mem();
            const bool low_ram =
                hm.total_phys > 0 && hm.total_phys <= (24ull << 30);
            const char *pio = std::getenv("LITOR_PLE_IO");
            const bool prefer_ram =
                pio ? (std::string(pio) == "ram")
                    : (hm.avail_phys >= (40ull << 30));
            u64 cache_rows = low_ram ? 262144ull : (4ull << 20);
            if (const char *cr = std::getenv("LITOR_PLE_CACHE_ROWS"))
                cache_rows = (u64)std::strtoull(cr, nullptr, 10);
            ple.open(m.shard2_path, m.hp.ple.head_dim, m.hp.ple.n_heads,
                     prefer_ram, cache_rows, m.ple_scale_fallback);
        }

        size_t free_b = 0, total_b = 0;
        {
            const char *he = std::getenv("LITOR_Q4_HOST_EMBD");
            if (m.tok_embd_host && !(he && *he == '1'))
            {
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "q4 meminfo embd");
                if (total_b >= (24ull << 30) &&
                    free_b > m.tok_embd.bytes + (512ull << 20))
                {
                    void *ed = nullptr;
                    if (cudaMalloc(&ed, m.tok_embd.bytes) == cudaSuccess)
                    {
                        cuda_ok(cudaMemcpy(ed, m.tok_embd_host,
                                           m.tok_embd.bytes,
                                           cudaMemcpyHostToDevice),
                                "q4 upload tok_embd");
                        m.dev_allocs.push_back(ed);
                        m.tok_embd.data = ed;
                        m.vram_bytes += m.tok_embd.bytes;
                        m.tok_embd_host = nullptr;
                    }
                    else
                        (void)cudaGetLastError();
                }
                if (m.tok_embd_host)
                {
                    void *hp_mem = nullptr;
                    void *ed = nullptr;
                    if (cudaHostAlloc(&hp_mem, m.tok_embd.bytes,
                                      cudaHostAllocMapped) == cudaSuccess &&
                        cudaHostGetDevicePointer(&ed, hp_mem, 0) == cudaSuccess)
                    {
                        std::memcpy(hp_mem, m.tok_embd_host, m.tok_embd.bytes);
                        m.tok_embd_pinned = hp_mem;
                        m.tok_embd.data = ed;
                        m.tok_embd_host = nullptr;
                    }
                    else
                    {
                        if (hp_mem)
                            cudaFreeHost(hp_mem);
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "q4 meminfo");
        const size_t def_res =
            (total_b < (20ull << 30) && s.kv_elastic) ? ((size_t)240u << 20)
                                                      : ((size_t)384u << 20);
        const size_t reserve =
            g_vram_reserve_mib >= 0 ? ((size_t)g_vram_reserve_mib << 20)
                                    : def_res;
        const size_t grow_res =
            g_vram_reserve_mib >= 0
                ? reserve
                : ((total_b < (20ull << 30) && s.kv_elastic)
                       ? ((size_t)184u << 20)
                       : reserve);
        const size_t exp_budget =
            o.cache_mib >= 0
                ? ((size_t)o.cache_mib << 20)
                : (free_b > reserve ? free_b - reserve : 0);

        size_t exp_ram_cap = 0;
        if (const char *v = std::getenv("LITOR_Q4_RAM_MIB"))
            exp_ram_cap = (size_t)std::max(0LL, std::stoll(v)) << 20;

        std::vector<float> layer_prio(m.exp_sources.size(), 1.0f);
        if (m.mtp.on && m.mtp.exp_layer_idx >= 0 &&
            m.mtp.exp_layer_idx < (int)layer_prio.size())
            layer_prio[m.mtp.exp_layer_idx] = eff_spec > 0 ? 2.0f : 0.0f;

        expert_cache ec;
        ec.init((int)m.exp_sources.size(), m.hp.n_expert, m.hp.n_used,
                m.hp.n_embd, m.hp.n_ff_exp, s.max_t, m.exp_sources, layer_prio,
                exp_budget, exp_ram_cap, stream, s.ec_ext_scratch,
                s.ec_ext_xq);

        {
            const char *pio = std::getenv("LITOR_PLE_IO");
            const bool allow_ple_vram =
                !pio || std::string(pio) == "vram";
            if (m.hp.ple_layer >= 0 && allow_ple_vram && ple.table_bytes > 0)
            {
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "q4 meminfo ple");
                if (free_b > ple.table_bytes + (2ull << 30))
                {
                    void *pd = nullptr;
                    if (cudaMalloc(&pd, (size_t)ple.table_bytes) == cudaSuccess)
                    {
                        if (ple.mapped_base)
                            cuda_ok(cudaMemcpy(pd, ple.mapped_base,
                                               (size_t)ple.table_bytes,
                                               cudaMemcpyHostToDevice),
                                    "q4 upload ple");
                        else
                        {
                            GgufFile gf(m.shard2_path);
                            const TensorInfo *ti =
                                gf.find("per_layer_token_embd.weight");
                            if (ti)
                                cuda_ok(cudaMemcpy(pd, gf.tensor_data(*ti),
                                                   (size_t)ple.table_bytes,
                                                   cudaMemcpyHostToDevice),
                                        "q4 upload ple gf");
                        }
                        m.dev_allocs.push_back(pd);
                        m.ple_vram = pd;
                        m.vram_bytes += (size_t)ple.table_bytes;
                        ple.mapped.reset();
                        ple.mapped_base = nullptr;
                    }
                    else
                        (void)cudaGetLastError();
                }
            }
            cache_bf16_dense_weights(m, stream);
        }

        engine_t eng(m, s, ple, ec, stream);
        eng.spec_k = eff_spec;
        eng.prune_min =
            g_expert_min > 0.0f ? g_expert_min : (q4_turbo ? 0.055f : 0.0f);
        eng.turbo_layer_guard = q4_turbo;
        eng.use_draft_proxy = want_proxy && m.draft_proxy != nullptr;
        eng.vram_reserve = grow_res;
        const char *prof_env = std::getenv("LITOR_Q4_PROF");
        eng.prof_on = prof_env && *prof_env == '1';
        ec.prof_on = eng.prof_on;
        const char *graph_env = std::getenv("LITOR_Q4_GRAPH");
        eng.graph_en = !(graph_env && *graph_env == '0');

        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "q4 meminfo 2");
        FILE *out_f = o.serve ? stderr : stdout;
        std::fprintf(
            out_f,
            "loaded %s (qwen4exp): %d layers (%d gdn + %d qsa), %d/%d experts "
            "(vram %zu, ram %zu, mmap %zu, cpu=%dt), ple=%s, mtp=%d spec=%d, "
            "kv=%s elastic=%d, weights %.2f GB + exp %.2f GB + state %.2f GB "
            "(ctx %d), %.1f s; %.0f MiB free\n",
            o.model.c_str(), m.hp.n_layer, m.hp.n_gdn_layers,
            m.hp.n_attn_layers, m.hp.n_used, m.hp.n_expert,
            ec.vram_slots_total, ec.ram_experts_total, ec.mmap_experts_total,
            ec.cpu.enabled ? ec.cpu.n_workers + 1 : 0,
            m.hp.ple_layer >= 0
                ? (m.ple_vram ? "vram"
                              : (ple.resident ? "ram" : "direct-nvme"))
                : "off",
            (int)m.mtp.on, eng.spec_k,
            s.kv_mode == 2 ? "q4" : (s.kv_mode == 1 ? "q8" : "f16"),
            s.kv_elastic ? 1 : 0, m.vram_bytes / 1e9, ec.vram_bytes / 1e9,
            s.vram_bytes / 1e9, s.n_ctx, seconds(t0, steady::now()),
            free_b / 1048576.0);
        std::fflush(out_f);

        if (o.serve)
            return serve_loop(eng, s.n_ctx);

        if (o.tokens.empty())
            throw std::runtime_error("qwen4: pass --serve or --tokens");
        if ((int)o.tokens.size() + 1 > s.n_ctx)
            throw std::runtime_error("qwen4: prompt exceeds --ctx");

        if (o.top > 0)
        {
            const int np = (int)o.tokens.size();
            if (np > max_spec_win)
                s.ensure_prefill_scratch(m, ec, stream);
            const int t_cap = s.prefill_mapped ? s.max_t : max_spec_win;
            std::vector<i32> pfx;
            for (int p = 0; p < np;)
            {
                const int nt = std::min(t_cap, np - p);
                const bool last = (p + nt == np);
                eng.forward_trunk(o.tokens.data() + p, p, nt, last, nt - 1,
                                  true, false, pfx);
                for (int i = 0; i < nt; ++i)
                    pfx.push_back(o.tokens[p + i]);
                p += nt;
            }
            cuda_ok(cudaStreamSynchronize(stream), "q4 top sync");
            std::vector<float> row(m.hp.n_vocab);
            cuda_ok(cudaMemcpy(row.data(), s.logits,
                               (size_t)m.hp.n_vocab * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    "q4 top d2h");
            if (const char *dump_p = std::getenv("LITOR_Q4_LOGITS_OUT"))
            {
                if (*dump_p)
                {
                    if (FILE *lf = std::fopen(dump_p, "wb"))
                    {
                        std::fwrite(row.data(), sizeof(float), row.size(), lf);
                        std::fclose(lf);
                    }
                }
            }
            std::vector<int> idx(m.hp.n_vocab);
            for (int i = 0; i < m.hp.n_vocab; ++i)
                idx[i] = i;
            const int k = std::min(o.top, m.hp.n_vocab);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int a, int b) { return row[a] > row[b]; });
            std::printf("pos %d tok %d top %d:", np - 1, o.tokens.back(), k);
            for (int i = 0; i < k; ++i)
                std::printf(" %d=%.5f", idx[i], row[idx[i]]);
            std::printf("\n");
            return 0;
        }

        sampling sp;
        sp.temperature = 0.0f;
        std::vector<i32> out;
        const auto r = eng.generate(
            o.tokens, std::max(1, o.n_predict), sp,
            [&](i32 t) { out.push_back(t); }, [] { return false; },
            [](int, int, double) {}, [](int) {});
        const double pp_tps = r.prompt_read / std::max(r.prompt_ms, 0.1) * 1e3;
        const double dec_tok = out.size() > 1 ? (double)(out.size() - 1) : 1.0;
        const double dec_tps = dec_tok / std::max(r.decode_ms, 0.1) * 1e3;
        std::printf(
            "prompt %d tok in %.1f ms (%.1f tok/s), decode %zu tok in %.1f ms "
            "(%.1f tok/s, %d steps, %lld/%lld drafts accepted, "
            "exp hit vram=%llu cpu=%llu ram=%llu mmap=%llu prom=%llu)\n",
            r.prompt_read, r.prompt_ms, pp_tps, out.size(), r.decode_ms,
            dec_tps, r.steps, r.drafts_accepted, r.drafts_offered,
            (unsigned long long)ec.stat_vram_hits,
            (unsigned long long)ec.stat_cpu_hits,
            (unsigned long long)ec.stat_ram_hits,
            (unsigned long long)ec.stat_mmap_hits,
            (unsigned long long)ec.stat_promotions);
        if (eng.prof_on)
        {
            const double inv_t = 1.0 / std::max(dec_tok, 1.0);
            std::printf(
                "prof ms/tok: hc=%.2f gdn=%.2f attn=%.2f ple=%.2f route=%.2f "
                "hits=%.2f miss=%.2f shexp=%.2f head=%.2f mtp=%.2f "
                "commit=%.2f\n",
                eng.prof_hc_ms * inv_t, eng.prof_gdn_ms * inv_t,
                eng.prof_attn_ms * inv_t, eng.prof_ple_ms * inv_t,
                ec.prof_route_ms * inv_t, ec.prof_hits_ms * inv_t,
                ec.prof_miss_ms * inv_t, eng.prof_shexp_ms * inv_t,
                eng.prof_head_ms * inv_t, eng.prof_mtp_ms * inv_t,
                eng.prof_commit_ms * inv_t);
        }
        std::printf("generated:");
        for (i32 t : out)
            std::printf(" %d", t);
        std::printf("\n");
        return 0;
    }

}
