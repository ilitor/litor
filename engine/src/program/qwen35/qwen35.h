#pragma once

#include "../inkling/serve.h"
#include "litor/core/graph.hpp"
#include "litor/kernels/dequant_bf16.hpp"
#include "litor/kernels/elementwise.hpp"
#include "litor/kernels/iq_kernels.hpp"
#include "litor/kernels/native_mmvq.hpp"
#include "litor/kernels/qwen35.h"
#include "litor/kernels/sampler.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace qwen35
{
    using namespace litor;
    using namespace litor::kernels;

    cx int max_win = 8;
    cx int ty_f32 = 0;
    cx int ty_q4_0 = 2;
    cx int ty_q2_0 = 42;
    cx int ty_pq2_0 = 142;
    cx int ty_ptq1_0 = 143;
    cx int short_prompt = 16;
    cx int history_max = 256;

    struct hparams
    {
        int n_layer = 0, n_embd = 0, n_ff = 0, n_vocab = 0;
        int n_head = 0, n_head_kv = 0, head_dim = 256, n_rot = 64;
        int d_conv = 4, d_state = 128, k_heads = 16, v_heads = 48, interval = 4;
        int eos = 248046;
        float eps = 1e-6f, rope_base = 10000000.0f;

        fn q_dim() const -> int { return n_head * head_dim; }
        fn kv_dim() const -> int { return n_head_kv * head_dim; }
        fn value_dim() const -> int { return v_heads * d_state; }
        fn conv_channels() const -> int
        {
            return (2 * k_heads + v_heads) * d_state;
        }
        fn recurrent(int l) const -> bool
        {
            return (l + 1) % interval != 0;
        }
    };

    struct mat
    {
        int type = 0, n_in = 0, n_out = 0;
        const void *data = nullptr;
        const float *signs = nullptr;
        bool hadamard = false;
        bool gdn_perm = false;
        bool repacked = false;
        bool t128 = false;
    };

    struct layer
    {
        bool recurrent = false;
        const float *attn_norm = nullptr, *post_norm = nullptr;
        mat ffn_gu, ffn_down;

        mat qkv_z, ssm_out;
        const void *ab_f16 = nullptr;
        const float *conv = nullptr, *ssm_a = nullptr, *dt_bias = nullptr,
                    *ssm_norm = nullptr;

        mat wqkv, wo;
        const float *q_norm = nullptr, *k_norm = nullptr;
    };

    struct mtp_block
    {
        bool on = false;
        const float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
        mat eh_proj;
        layer block;
        mat draft_head;
        const i32 *draft_ids = nullptr;
    };

    struct model
    {
        hparams hp;
        std::vector<layer> layers;
        mtp_block mtp;
        mat output;
        const float *output_norm = nullptr;
        const void *embd = nullptr;
        int embd_type = 0;
        size_t embd_row_bytes = 0;
        bool embd_inv_hadamard = false;
        const float *embd_inv_signs = nullptr;
        std::unordered_map<int, const float *> signs_by_width;
        bool gdn_v_grouped = false;
        size_t vram_bytes = 0;
    };

    template <class T>
    il fn dev_alloc(size_t n) -> T *
    {
        T *p = nullptr;
        cuda_ok(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        cuda_ok(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
        return p;
    }

    template <class T>
    il fn mapped_alloc(size_t n, T **dev_out,
                       unsigned flags = cudaHostAllocMapped) -> T *
    {
        T *h = nullptr;
        cuda_ok(cudaHostAlloc(&h, n * sizeof(T), flags), "cudaHostAlloc");
        std::memset(h, 0, n * sizeof(T));
        cuda_ok(cudaHostGetDevicePointer(dev_out, h, 0), "cudaHostGetDevicePointer");
        return h;
    }

    il fn meta_num(const GgufFile &f, const std::string &k) -> double
    {
        const MetaValue *v = f.get(k);
        if (!v || !v->is_num())
            throw std::runtime_error("qwen35: missing metadata " + k);
        return v->num();
    }

    il fn load_f32(const GgufFile &f, const std::string &name, size_t count,
                   size_t &vram) -> const float *
    {
        const TensorInfo *t = f.find(name);
        if (!t || t->type != ty_f32 || t->elements() != count)
            throw std::runtime_error("qwen35: bad f32 tensor " + name);
        float *d = nullptr;
        const size_t bytes = count * sizeof(float);
        cuda_ok(cudaMalloc(&d, bytes), "cudaMalloc f32");
        cuda_ok(cudaMemcpy(d, f.tensor_data(*t), bytes, cudaMemcpyHostToDevice),
                "cudaMemcpy f32");
        vram += bytes;
        return d;
    }

    il fn load_ab_f16(const GgufFile &f, const std::string &p, int n_in, int nv,
                      float *tmp, size_t &vram) -> const void *
    {
        const TensorInfo *ta = f.find(p + "ssm_alpha.weight");
        const TensorInfo *tb = f.find(p + "ssm_beta.weight");
        const size_t half_n = (size_t)n_in * nv;
        if (!ta || !tb || ta->type != ty_f32 || tb->type != ty_f32 || ta->elements() != half_n || tb->elements() != half_n)
            throw std::runtime_error("qwen35: bad ssm alpha/beta " + p);
        cuda_ok(cudaMemcpy(tmp, f.tensor_data(*ta), half_n * sizeof(float),
                           cudaMemcpyHostToDevice),
                "cudaMemcpy alpha");
        cuda_ok(cudaMemcpy(tmp + half_n, f.tensor_data(*tb), half_n * sizeof(float),
                           cudaMemcpyHostToDevice),
                "cudaMemcpy beta");
        void *d = nullptr;
        const size_t bytes = 2 * half_n * sizeof(u16);
        cuda_ok(cudaMalloc(&d, bytes), "cudaMalloc ab_f16");
        qwen35_f32_to_f16(tmp, d, 2 * half_n, nullptr);
        cuda_ok(cudaDeviceSynchronize(), "qwen35 ab_f16 sync");
        vram += bytes;
        return d;
    }

    il fn load_fused_mat(const GgufFile &f, const std::vector<std::string> &names,
                         const std::unordered_set<std::string> &folded,
                         const std::unordered_map<int, const float *> &signs,
                         bool gdn_v_grouped, size_t &vram) -> mat
    {
        std::vector<const void *> srcs;
        std::vector<int> n_outs;
        int type = -1, n_in = 0, total_out = 0;
        for (const auto &name : names)
        {
            const TensorInfo *t = f.find(name);
            if (!t || t->shape.size() != 2)
                throw std::runtime_error("qwen35: missing matrix " + name);
            if (type < 0)
            {
                type = (int)t->type;
                n_in = (int)t->shape[0];
            }
            else if ((int)t->type != type || (int)t->shape[0] != n_in)
                throw std::runtime_error("qwen35: mismatched fused matrix " + name);
            srcs.push_back(f.tensor_data(*t));
            n_outs.push_back((int)t->shape[1]);
            total_out += (int)t->shape[1];
        }
        mat w;
        w.type = type;
        w.n_in = n_in;
        w.n_out = total_out;
        w.hadamard = folded.count(names[0]) > 0;
        if (w.hadamard)
        {
            auto it = signs.find(w.n_in);
            if (it != signs.end())
                w.signs = it->second;
            w.gdn_perm =
                gdn_v_grouped && names[0].find(".ssm_out.") != std::string::npos;
        }

        size_t bytes = 0;
        if (type == ty_q2_0 || type == ty_pq2_0 || type == ty_ptq1_0)
        {
            bool ok_t128 = true;
            for (size_t i = 0; i < srcs.size() && ok_t128; ++i)
                ok_t128 = qwen35_is_t128(type, srcs[i], n_in, n_outs[i]);
            if (!ok_t128)
                throw std::runtime_error("qwen35: matrix not ternary group-128: " + names[0]);
            bytes = qwen35_t128_bytes(n_in, total_out);
            std::vector<u8> tmp(bytes);
            qwen35_repack_t128_concat(srcs.data(), n_outs.data(), (int)srcs.size(),
                                      n_in, tmp.data(), type);
            void *d = nullptr;
            cuda_ok(cudaMalloc(&d, bytes), "cudaMalloc t128");
            cuda_ok(cudaMemcpy(d, tmp.data(), bytes, cudaMemcpyHostToDevice),
                    "cudaMemcpy t128");
            w.data = d;
            w.repacked = true;
            w.t128 = true;
        }
        else if (type == ty_q4_0)
        {
            bytes = qwen35_repacked_bytes(ty_q4_0, n_in, total_out);
            std::vector<u8> tmp(bytes);
            qwen35_repack_q4_concat(srcs.data(), n_outs.data(), (int)srcs.size(),
                                    n_in, tmp.data());
            void *d = nullptr;
            cuda_ok(cudaMalloc(&d, bytes), "cudaMalloc q4");
            cuda_ok(cudaMemcpy(d, tmp.data(), bytes, cudaMemcpyHostToDevice),
                    "cudaMemcpy q4");
            w.data = d;
            w.repacked = true;
        }
        else
            throw std::runtime_error("qwen35: unsupported matrix type " + names[0]);
        vram += bytes;
        return w;
    }

    il fn is_latin_bpe_token(const std::string &s) -> bool
    {
        static const auto inv = []
        {
            std::array<i32, 512> t{};
            t.fill(-1);
            for (int b = 0x21; b <= 0x7e; ++b)
                t[b] = b;
            for (int b = 0xa1; b <= 0xac; ++b)
                t[b] = b;
            for (int b = 0xae; b <= 0xff; ++b)
                t[b] = b;
            int n = 0;
            for (int b = 0; b < 256; ++b)
            {
                if (t[b] < 0)
                    t[256 + n++] = b;
            }
            return t;
        }();
        std::vector<u8> raw;
        raw.reserve(s.size());
        for (size_t i = 0; i < s.size();)
        {
            const u8 c = (u8)s[i];
            u32 cp = 0;
            if (c < 0x80)
            {
                cp = c;
                ++i;
            }
            else if ((c & 0xe0) == 0xc0 && i + 1 < s.size())
            {
                cp = ((u32)(c & 0x1f) << 6) | ((u8)s[i + 1] & 0x3f);
                i += 2;
            }
            else
                return false;
            if (cp >= 512 || inv[cp] < 0)
                return false;
            raw.push_back((u8)inv[cp]);
        }
        for (size_t i = 0; i < raw.size();)
        {
            const u8 b = raw[i];
            if (b < 0x80)
                ++i;
            else if ((b == 0xc2 || b == 0xc3) && i + 1 < raw.size() && (raw[i + 1] & 0xc0) == 0x80)
                i += 2;
            else
                return false;
        }
        return true;
    }

    il fn build_draft_head(const GgufFile &f, model &m, int cap) -> void
    {
        if (cap <= 0 || cap >= m.hp.n_vocab || !m.output.t128)
            return;
        const TensorInfo *t = f.find("output.weight");
        const MetaValue *toks = f.get("tokenizer.ggml.tokens");
        const MetaValue *ttypes = f.get("tokenizer.ggml.token_type");
        if (!t || !toks || (int)toks->items.size() < m.hp.n_vocab)
            return;
        std::vector<u8> keep((size_t)m.hp.n_vocab, 0);
        std::vector<i32> ids;
        ids.reserve((size_t)cap);
        auto add = [&](int id)
        {
            if (id >= 0 && id < m.hp.n_vocab && !keep[id] && (int)ids.size() < cap)
            {
                keep[id] = 1;
                ids.push_back(id);
            }
        };
        add(m.hp.eos);
        if (ttypes && (int)ttypes->items.size() >= m.hp.n_vocab)
            for (int i = 0; i < m.hp.n_vocab; ++i)
                if ((int)ttypes->items[i].num() == 3)
                    add(i);
        for (int i = 0; i < m.hp.n_vocab && (int)ids.size() < cap; ++i)
            if (is_latin_bpe_token(toks->items[i].s))
                add(i);
        for (int i = 0; i < m.hp.n_vocab && (int)ids.size() < cap; ++i)
            add(i);
        const int n_rows = ((int)ids.size() / 16) * 16;
        if (n_rows <= 0 || n_rows >= m.hp.n_vocab)
            return;
        ids.resize((size_t)n_rows);
        std::sort(ids.begin(), ids.end());

        const size_t bytes = qwen35_t128_bytes(m.hp.n_embd, n_rows);
        std::vector<u8> tmp(bytes);
        qwen35_repack_t128_rows(f.tensor_data(*t), m.hp.n_embd, ids.data(), n_rows,
                                tmp.data(), (int)t->type);
        void *d = nullptr;
        cuda_ok(cudaMalloc(&d, bytes), "cudaMalloc draft_head");
        cuda_ok(cudaMemcpy(d, tmp.data(), bytes, cudaMemcpyHostToDevice),
                "cudaMemcpy draft_head");
        i32 *dids = nullptr;
        cuda_ok(cudaMalloc(&dids, (size_t)n_rows * sizeof(i32)),
                "cudaMalloc draft_ids");
        cuda_ok(cudaMemcpy(dids, ids.data(), (size_t)n_rows * sizeof(i32),
                           cudaMemcpyHostToDevice),
                "cudaMemcpy draft_ids");
        m.mtp.draft_head = m.output;
        m.mtp.draft_head.n_out = n_rows;
        m.mtp.draft_head.data = d;
        m.mtp.draft_ids = dids;
        m.vram_bytes += bytes + (size_t)n_rows * sizeof(i32);
    }

    il fn load_model(const GgufFile &f, int n_ctx = 0, int kv_mode = 1,
                     int batch_slots = 1) -> model
    {
        model m;
        hparams &hp = m.hp;
        auto key = [&](const char *k) -> double
        { return meta_num(f, std::string("qwen35.") + k); };
        const MetaValue *nextn = f.get("qwen35.nextn_predict_layers");
        const int n_mtp = nextn ? (int)nextn->num() : 0;
        hp.n_layer = (int)key("block_count") - n_mtp;
        hp.n_embd = (int)key("embedding_length");
        hp.n_ff = (int)key("feed_forward_length");
        hp.n_head = (int)key("attention.head_count");
        hp.n_head_kv = (int)key("attention.head_count_kv");
        hp.head_dim = (int)key("attention.key_length");
        hp.n_rot = (int)key("rope.dimension_count");
        hp.rope_base = (float)key("rope.freq_base");
        hp.eps = (float)key("attention.layer_norm_rms_epsilon");
        hp.d_conv = (int)key("ssm.conv_kernel");
        hp.d_state = (int)key("ssm.state_size");
        hp.k_heads = (int)key("ssm.group_count");
        hp.v_heads = (int)key("ssm.time_step_rank");
        hp.interval = f.get("qwen35.full_attention_interval")
                          ? (int)key("full_attention_interval")
                          : 4;
        if (const MetaValue *eos = f.get("tokenizer.ggml.eos_token_id"))
            hp.eos = (int)eos->num();

        std::unordered_set<std::string> folded;
        if (const MetaValue *hv = f.get("prism.hadamard.version"))
        {
            if (hv->num() != 1.0 && hv->num() != 2.0)
                throw std::runtime_error("qwen35: unsupported prism.hadamard.version");
            if (const MetaValue *bs = f.get("prism.hadamard.block_size");
                !bs || (int)bs->num() != 1024)
                throw std::runtime_error(
                    "qwen35: prism.hadamard.block_size must be 1024");
            if (const MetaValue *wn = f.get("prism.hadamard.weight_names"))
                for (const auto &it : wn->items)
                    folded.insert(it.s);
            if (const MetaValue *inv = f.get("prism.hadamard.inverse_weight_names"))
                for (const auto &it : inv->items)
                    if (it.s == "token_embd.weight")
                        m.embd_inv_hadamard = true;
            if (const MetaValue *gvg = f.get("prism.hadamard.gdn_v_grouped"))
                m.gdn_v_grouped = gvg->u != 0;
            if (const MetaValue *sm = f.get("prism.hadamard.sign_mode");
                sm && sm->s == "explicit")
            {
                const MetaValue *sw = f.get("prism.hadamard.sign_widths");
                const MetaValue *sv = f.get("prism.hadamard.sign_values");
                if (!sw || !sv)
                    throw std::runtime_error("qwen35: missing prism.hadamard signs");
                size_t off = 0;
                for (const auto &wi : sw->items)
                {
                    const int w = (int)wi.snum();
                    if (w <= 0 || off + (size_t)w > sv->items.size())
                        throw std::runtime_error(
                            "qwen35: bad prism.hadamard sign_widths");
                    std::vector<float> sbuf(w);
                    for (int i = 0; i < w; ++i)
                        sbuf[i] = (float)sv->items[off + i].snum();
                    float *d = nullptr;
                    cuda_ok(cudaMalloc(&d, (size_t)w * sizeof(float)),
                            "cudaMalloc signs");
                    cuda_ok(cudaMemcpy(d, sbuf.data(), (size_t)w * sizeof(float),
                                       cudaMemcpyHostToDevice),
                            "cudaMemcpy signs");
                    m.signs_by_width[w] = d;
                    m.vram_bytes += (size_t)w * sizeof(float);
                    off += (size_t)w;
                }
            }
        }

        auto lmat = [&](const std::string &name) -> mat
        {
            return load_fused_mat(f, {name}, folded, m.signs_by_width,
                                  m.gdn_v_grouped, m.vram_bytes);
        };
        auto lfused = [&](std::vector<std::string> names) -> mat
        {
            return load_fused_mat(f, names, folded, m.signs_by_width,
                                  m.gdn_v_grouped, m.vram_bytes);
        };
        auto lf32 = [&](const std::string &name, size_t n) -> const float *
        { return load_f32(f, name, n, m.vram_bytes); };

        m.output = lmat("output.weight");
        hp.n_vocab = m.output.n_out;
        m.output_norm = lf32("output_norm.weight", (size_t)hp.n_embd);

        float *ab_tmp = dev_alloc<float>((size_t)2 * hp.n_embd * hp.v_heads);

        auto load_blk = [&](const std::string &p, layer &l)
        {
            l.attn_norm = lf32(p + "attn_norm.weight", (size_t)hp.n_embd);
            l.post_norm = lf32(p + "post_attention_norm.weight", (size_t)hp.n_embd);
            l.ffn_gu = lfused({p + "ffn_gate.weight", p + "ffn_up.weight"});
            l.ffn_down = lmat(p + "ffn_down.weight");
            if (l.recurrent)
            {
                l.qkv_z = lfused({p + "attn_qkv.weight", p + "attn_gate.weight"});
                l.ab_f16 =
                    load_ab_f16(f, p, hp.n_embd, hp.v_heads, ab_tmp, m.vram_bytes);
                l.ssm_out = lmat(p + "ssm_out.weight");
                l.conv = lf32(p + "ssm_conv1d.weight",
                              (size_t)hp.d_conv * hp.conv_channels());
                l.ssm_a = lf32(p + "ssm_a", (size_t)hp.v_heads);
                l.dt_bias = lf32(p + "ssm_dt.bias", (size_t)hp.v_heads);
                l.ssm_norm = lf32(p + "ssm_norm.weight", (size_t)hp.d_state);
            }
            else
            {
                l.wqkv = lfused({p + "attn_q.weight", p + "attn_k.weight",
                                 p + "attn_v.weight"});
                l.wo = lmat(p + "attn_output.weight");
                l.q_norm = lf32(p + "attn_q_norm.weight", (size_t)hp.head_dim);
                l.k_norm = lf32(p + "attn_k_norm.weight", (size_t)hp.head_dim);
            }
        };

        m.layers.resize((size_t)hp.n_layer);
        for (int i = 0; i < hp.n_layer; ++i)
        {
            m.layers[i].recurrent = hp.recurrent(i);
            load_blk("blk." + std::to_string(i) + ".", m.layers[i]);
        }
        cudaFree(ab_tmp);

        if (n_mtp == 1)
        {
            const std::string p = "blk." + std::to_string(hp.n_layer) + ".";
            m.mtp.on = true;
            m.mtp.enorm = lf32(p + "nextn.enorm.weight", (size_t)hp.n_embd);
            m.mtp.hnorm = lf32(p + "nextn.hnorm.weight", (size_t)hp.n_embd);
            m.mtp.head_norm = f.find(p + "nextn.shared_head_norm.weight")
                                  ? lf32(p + "nextn.shared_head_norm.weight",
                                         (size_t)hp.n_embd)
                                  : m.output_norm;
            m.mtp.eh_proj = lmat(p + "nextn.eh_proj.weight");
            m.mtp.block.recurrent = false;
            load_blk(p, m.mtp.block);
            int dv_cap = 65536;
            if (const char *env = std::getenv("LITOR_Q35_DRAFT_VOCAB"))
                dv_cap = std::atoi(env);
            build_draft_head(f, m, dv_cap);
        }

        const TensorInfo *embd = f.find("token_embd.weight");
        if (!embd || embd->shape.size() != 2 || (int)embd->shape[0] != hp.n_embd)
            throw std::runtime_error("qwen35: bad token_embd.weight");
        m.embd_type = (int)embd->type;
        m.embd_row_bytes = iq_row_bytes(m.embd_type, hp.n_embd);
        const size_t embd_bytes = m.embd_row_bytes * embd->shape[1];
        size_t vram_free = 0, vram_total = 0;
        const int n_ctx_a = n_ctx > 0 ? ((n_ctx + 255) & ~255) : 0;
        const int slots = std::clamp(batch_slots, 1, logit_rows);
        int n_full = m.mtp.on ? 1 : 0;
        for (int l = 0; l < hp.n_layer; ++l)
            if (!hp.recurrent(l))
                ++n_full;
        const size_t est_kv = (size_t)slots * (size_t)n_full * 2 * (size_t)n_ctx_a *
                              qwen35_kv_row_bytes(hp.kv_dim(), kv_mode);
        const size_t keep_margin =
            n_ctx_a > 0 ? (est_kv + (size_t)slots * (450ULL << 20) + (1280ULL << 20))
                        : (2048ULL << 20);
        if (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess && vram_free > embd_bytes + keep_margin)
        {
            void *d = nullptr;
            cuda_ok(cudaMalloc(&d, embd_bytes), "cudaMalloc embd");
            cuda_ok(cudaMemcpy(d, f.tensor_data(*embd), embd_bytes,
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy embd");
            m.embd = d;
            m.vram_bytes += embd_bytes;
        }
        else
        {
            u8 *embd_dev = nullptr;
            u8 *embd_host = mapped_alloc<u8>(
                embd_bytes, &embd_dev,
                cudaHostAllocMapped | cudaHostAllocWriteCombined);
            std::memcpy(embd_host, f.tensor_data(*embd), embd_bytes);
            m.embd = embd_dev;
        }
        if (m.embd_inv_hadamard)
        {
            auto it = m.signs_by_width.find(hp.n_embd);
            if (it != m.signs_by_width.end())
                m.embd_inv_signs = it->second;
        }
        return m;
    }

    struct slot_buf
    {
        u8 *rec_pool = nullptr;
        std::vector<float *> ssm, conv_hist;
        std::vector<u8 *> k_cache, v_cache;
        u8 *mtp_k = nullptr, *mtp_v = nullptr;
        i32 *window = nullptr, *pos0 = nullptr, *last_pos = nullptr;
    };

    struct state
    {
        int n_ctx = 0;
        int kv_mode = 1;
        int batch_slots = 1;
        int active_slot = 0;
        size_t vram_bytes = 0;

        u8 *rec_pool = nullptr;
        size_t rec_pool_bytes = 0;
        std::vector<float *> ssm, conv_hist;
        std::vector<u8 *> k_cache, v_cache;
        u8 *mtp_k = nullptr, *mtp_v = nullptr;
        std::vector<slot_buf> slot_bufs;

        std::vector<float *> win_qkv, win_conv, win_alpha, win_beta;

        float *x = nullptr, *xn = nullptr, *a = nullptr, *h_final = nullptr;
        float *z = nullptr, *o = nullptr;
        float *q_full = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
              *att = nullptr;
        float *f_gate = nullptr, *f_up = nullptr;
        float *e = nullptr, *cat = nullptr, *h_mtp = nullptr, *h_sel = nullptr;
        float *logits = nullptr;

        void *act_buf = nullptr;
        DenseAct act;
        i8 *act_q = nullptr;
        float *act_d = nullptr;
        void *attn_scratch = nullptr;

        i32 *tokens = nullptr, *pos = nullptr, *q_rows = nullptr, *k_rows = nullptr;
        i32 *window = nullptr, *picks = nullptr, *pos0 = nullptr, *cap = nullptr;
        i32 *n_keep = nullptr, *last_pos = nullptr, *draft_idx = nullptr;
        i32 *in_tokens = nullptr, *in_tokens_dev = nullptr;
        i32 *in_next = nullptr, *in_next_dev = nullptr;
        i32 *in_pos = nullptr, *in_pos_dev = nullptr;
        i32 *emitted = nullptr, *emitted_dev = nullptr;

        fn bind_slot(int k) -> void
        {
            const slot_buf &b = slot_bufs[k];
            active_slot = k;
            rec_pool = b.rec_pool;
            for (size_t i = 0; i < b.ssm.size(); ++i)
            {
                ssm[i] = b.ssm[i];
                conv_hist[i] = b.conv_hist[i];
                k_cache[i] = b.k_cache[i];
                v_cache[i] = b.v_cache[i];
            }
            mtp_k = b.mtp_k;
            mtp_v = b.mtp_v;
            window = b.window;
            pos0 = b.pos0;
            last_pos = b.last_pos;
        }
    };

    il fn make_state(const model &m, int n_ctx, int kv_mode,
                     int batch_slots = 1) -> state
    {
        const hparams &hp = m.hp;
        state s;
        s.n_ctx = (n_ctx + 255) & ~255;
        s.kv_mode = kv_mode;
        s.batch_slots = std::clamp(batch_slots, 1, logit_rows);

        auto take_f = [&](size_t n) -> float *
        {
            s.vram_bytes += n * sizeof(float);
            return dev_alloc<float>(n);
        };
        auto take_b = [&](size_t bytes) -> u8 *
        {
            s.vram_bytes += bytes;
            return dev_alloc<u8>(bytes);
        };

        const size_t ssm_n = (size_t)hp.value_dim() * hp.d_state;
        const size_t conv_n = (size_t)hp.conv_channels() * (hp.d_conv - 1);
        const size_t kv_bytes =
            (size_t)s.n_ctx * qwen35_kv_row_bytes(hp.kv_dim(), kv_mode);

        s.ssm.resize(hp.n_layer, nullptr);
        s.conv_hist.resize(hp.n_layer, nullptr);
        s.k_cache.resize(hp.n_layer, nullptr);
        s.v_cache.resize(hp.n_layer, nullptr);
        s.win_qkv.resize(hp.n_layer, nullptr);
        s.win_conv.resize(hp.n_layer, nullptr);
        s.win_alpha.resize(hp.n_layer, nullptr);
        s.win_beta.resize(hp.n_layer, nullptr);

        const size_t ssm_b = ((ssm_n * sizeof(float) + 255) & ~(size_t)255);
        const size_t conv_b = ((conv_n * sizeof(float) + 255) & ~(size_t)255);
        size_t n_rec = 0;
        for (int l = 0; l < hp.n_layer; ++l)
            if (hp.recurrent(l))
                ++n_rec;
        s.rec_pool_bytes = n_rec * (ssm_b + conv_b);
        for (int l = 0; l < hp.n_layer; ++l)
            if (hp.recurrent(l))
            {
                s.win_qkv[l] = take_f((size_t)max_win * hp.conv_channels());
                s.win_conv[l] = take_f((size_t)max_win * hp.conv_channels());
                s.win_alpha[l] = take_f((size_t)max_win * hp.v_heads);
                s.win_beta[l] = take_f((size_t)max_win * hp.v_heads);
            }

        const size_t w = max_win;
        s.slot_bufs.resize(s.batch_slots);
        for (int k = 0; k < s.batch_slots; ++k)
        {
            slot_buf &b = s.slot_bufs[k];
            b.ssm.resize(hp.n_layer, nullptr);
            b.conv_hist.resize(hp.n_layer, nullptr);
            b.k_cache.resize(hp.n_layer, nullptr);
            b.v_cache.resize(hp.n_layer, nullptr);
            if (s.rec_pool_bytes > 0)
                b.rec_pool = take_b(s.rec_pool_bytes);
            size_t rec_at = 0;
            for (int l = 0; l < hp.n_layer; ++l)
            {
                if (hp.recurrent(l))
                {
                    b.ssm[l] = reinterpret_cast<float *>(b.rec_pool + rec_at);
                    rec_at += ssm_b;
                    b.conv_hist[l] = reinterpret_cast<float *>(b.rec_pool + rec_at);
                    rec_at += conv_b;
                }
                else
                {
                    b.k_cache[l] = take_b(kv_bytes);
                    b.v_cache[l] = take_b(kv_bytes);
                }
            }
            if (m.mtp.on)
            {
                b.mtp_k = take_b(kv_bytes);
                b.mtp_v = take_b(kv_bytes);
            }
            b.window = dev_alloc<i32>(w);
            b.pos0 = dev_alloc<i32>(1);
            b.last_pos = dev_alloc<i32>(1);
        }
        s.bind_slot(0);

        s.x = take_f(w * hp.n_embd);
        s.xn = take_f(w * hp.n_embd);
        s.a = take_f(w * hp.n_embd);
        s.h_final = take_f(w * hp.n_embd);
        s.z = take_f(w * hp.value_dim());
        s.o = take_f(w * hp.value_dim());
        s.q_full = take_f(w * 2 * hp.q_dim());
        s.q = take_f(w * hp.q_dim());
        s.k = take_f(w * hp.kv_dim());
        s.v = take_f(w * hp.kv_dim());
        s.att = take_f(w * hp.q_dim());
        s.f_gate = take_f(w * hp.n_ff);
        s.f_up = take_f(w * hp.n_ff);
        s.e = take_f(w * hp.n_embd);
        s.cat = take_f(w * 2 * hp.n_embd);
        s.h_mtp = take_f(w * hp.n_embd);
        s.h_sel = take_f(hp.n_embd);
        s.logits = take_f(w * hp.n_vocab);

        const int max_in = std::max({hp.n_ff, 2 * hp.n_embd, hp.value_dim(),
                                     hp.q_dim()});
        s.act_buf = take_b(dense_act_bytes(max_in, max_win));
        s.act_q = reinterpret_cast<i8 *>(take_b(w * max_in));
        s.act_d = take_f(w);
        s.attn_scratch =
            take_b(dense_attn_scratch_bytes(max_win, hp.n_head, s.n_ctx));

        s.tokens = dev_alloc<i32>(w);
        s.pos = dev_alloc<i32>(w);
        s.q_rows = dev_alloc<i32>(w * hp.n_head);
        s.k_rows = dev_alloc<i32>(w * hp.n_head_kv);
        s.picks = dev_alloc<i32>(w);
        s.cap = dev_alloc<i32>(1);
        s.n_keep = dev_alloc<i32>(1);
        s.draft_idx = dev_alloc<i32>(1);
        s.in_tokens = mapped_alloc<i32>(w, &s.in_tokens_dev);
        s.in_next = mapped_alloc<i32>(w, &s.in_next_dev);
        s.in_pos = mapped_alloc<i32>(1, &s.in_pos_dev);
        s.emitted = mapped_alloc<i32>(w + 2, &s.emitted_dev);
        return s;
    }

    struct prefill_buf
    {
        int n = 0;
        void *blas = nullptr;
        float *x = nullptr, *xn = nullptr, *a = nullptr, *h = nullptr, *e = nullptr;
        float *qkv = nullptr, *conv = nullptr, *cat = nullptr;
        float *z = nullptr, *o = nullptr;
        float *ab = nullptr;
        float *q_full = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
              *att = nullptr;
        float *g = nullptr, *u = nullptr;
        i8 *act_q = nullptr;
        float *act_d = nullptr;
        void *w_f16 = nullptr;
        void *x_f16 = nullptr;
        size_t w_f16_elems = 0;
        i32 *tokens = nullptr, *pos = nullptr, *q_rows = nullptr, *k_rows = nullptr;
        i32 *in_tokens = nullptr, *in_tokens_dev = nullptr;
        i32 *in_next = nullptr, *in_next_dev = nullptr;
        i32 *in_pos = nullptr, *in_pos_dev = nullptr;
        size_t vram_bytes = 0;
    };

    il fn make_prefill(const model &m, int n, int n_ctx, cudaStream_t stream)
        -> prefill_buf
    {
        (void)n_ctx;
        const hparams &hp = m.hp;
        prefill_buf p;
        p.n = n;
        p.blas = dense_cublas_create(stream);
        auto take_f = [&](size_t cnt) -> float *
        {
            p.vram_bytes += cnt * sizeof(float);
            return dev_alloc<float>(cnt);
        };
        auto take_b = [&](size_t bytes) -> u8 *
        {
            p.vram_bytes += bytes;
            return dev_alloc<u8>(bytes);
        };

        const size_t N = n;
        const size_t emb = hp.n_embd, conv = hp.conv_channels(),
                     vdim = hp.value_dim(), qdim = hp.q_dim(), kvdim = hp.kv_dim();
        p.x = take_f(N * emb);
        p.xn = take_f(N * emb);
        p.a = take_f(N * emb);
        p.h = take_f(N * emb);
        p.e = take_f(N * emb);
        p.conv = reinterpret_cast<float *>(take_b(N * conv * sizeof(u16)));
        p.cat = take_f(N * 2 * emb);
        p.o = take_f(N * vdim);
        p.ab = take_f(N * 2 * hp.v_heads);
        p.q = take_f(N * qdim);
        p.att = take_f(N * qdim);

        const size_t gu_bytes = std::max(
            {N * (size_t)(2 * hp.n_ff) * sizeof(u16),
             N * (conv + vdim) * sizeof(u16),
             N * (2 * qdim + 2 * kvdim) * sizeof(float)});
        u8 *gu_pool = take_b(gu_bytes);
        p.g = reinterpret_cast<float *>(gu_pool);
        p.u = reinterpret_cast<float *>(gu_pool + N * hp.n_ff * sizeof(u16));
        p.qkv = p.g;
        p.z = reinterpret_cast<float *>(gu_pool + N * conv * sizeof(u16));
        p.q_full = p.g;
        p.k = p.g + N * 2 * qdim;
        p.v = p.k + N * kvdim;

        const size_t max_in =
            (size_t)std::max({hp.n_ff, 2 * hp.n_embd, hp.value_dim(), hp.q_dim()});
        p.act_q = reinterpret_cast<i8 *>(take_b(N * max_in));
        p.act_d = take_f(N);
        p.w_f16_elems = (size_t)8 << 20;
        p.w_f16 = take_b(p.w_f16_elems * 2);
        p.x_f16 = take_b(N * (size_t)(2 * hp.n_embd) * 2);

        p.tokens = dev_alloc<i32>(N);
        p.pos = dev_alloc<i32>(N);
        p.q_rows = dev_alloc<i32>(N * hp.n_head);
        p.k_rows = dev_alloc<i32>(N * hp.n_head_kv);
        p.in_tokens = mapped_alloc<i32>(N, &p.in_tokens_dev);
        p.in_next = mapped_alloc<i32>(N, &p.in_next_dev);
        p.in_pos = mapped_alloc<i32>(1, &p.in_pos_dev);
        return p;
    }

    struct source
    {
        const i32 *tokens = nullptr;
        const i32 *first_pos = nullptr;
        int offset = 0;
    };

    il fn stage(const hparams &hp, state &s, const source &src, int t,
                cudaStream_t stream) -> void
    {
        dense_stage_step(src.tokens, src.first_pos, src.offset, t, s.tokens, s.pos,
                         s.q_rows, hp.n_head, s.k_rows, hp.n_head_kv, stream);
    }

    il fn q2_act(const state &s) -> qwen35_prefill_act
    {
        return {s.act_q, s.act_d};
    }

    il fn pf_act(const prefill_buf &p, int t) -> qwen35_prefill_act
    {
        (void)t;
        return {p.act_q, p.act_d};
    }

    il fn quant_decode(const mat &w, const hparams &hp, state &s, const float *x,
                       int t, cudaStream_t stream) -> void
    {
        if (w.t128)
        {
            const int phd = w.gdn_perm ? hp.d_state : 0;
            const int pnk = w.gdn_perm ? hp.k_heads : 0;
            const int prep = w.gdn_perm ? (hp.v_heads / hp.k_heads) : 0;
            qwen35_hadamard_quant_q128(x, w.signs, phd, pnk, prep, q2_act(s),
                                       w.n_in, t, stream);
            return;
        }
        s.act = dense_act_view(s.act_buf, w.n_in, t);
        dense_quantize(x, s.act, w.n_in, t, stream);
    }

    il fn swiglu_quant_decode(const mat &w, state &s, const float *gate,
                              const float *up, int t, cudaStream_t stream) -> void
    {
        if (w.t128)
        {
            qwen35_swiglu_hadamard_quant_q128(gate, up, w.signs, q2_act(s), w.n_in,
                                              t, stream);
            return;
        }
        s.act = dense_act_view(s.act_buf, w.n_in, t);
        dense_swiglu_quantize(gate, up, s.act, w.n_in, t, stream);
    }

    il fn gemv_split(const mat &w, state &s, float *y0, int n0, float *y1, int n1,
                     float *y2, int t, cudaStream_t stream) -> void
    {
        if (w.t128)
            qwen35_gemv_t128_imma(w.data, q2_act(s), y0, n0, y1, n1, y2, w.n_in,
                                  w.n_out, t, stream);
        else if (w.type == ty_q4_0 && w.repacked)
            qwen35_gemv_q4_0r(w.data, s.act, y0, n0, y1, n1, y2, w.n_in, w.n_out, t,
                              stream);
        else
            throw std::runtime_error("qwen35: unsupported decode matrix type");
    }

    il fn gemv_run(const mat &w, state &s, float *y, int t,
                   cudaStream_t stream) -> void
    {
        gemv_split(w, s, y, w.n_out, nullptr, 0, nullptr, t, stream);
    }

    struct prof_acc
    {
        bool on = false;
        double pf_embd = 0, pf_norm = 0, pf_quant = 0, pf_imma = 0, pf_f32 = 0,
               pf_conv = 0, pf_gdn = 0, pf_gdn_norm = 0, pf_attn = 0, pf_mlp_sw = 0,
               pf_mtp = 0, pf_head = 0;
        double dec_verify = 0, dec_pick = 0, dec_rest = 0;
        double d_q2 = 0, d_q4 = 0, d_f32 = 0, d_quant = 0, d_gdn = 0, d_attn = 0,
               d_norm = 0, d_head = 0, d_commit = 0, d_mtp = 0;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        fn init(bool enable) -> void
        {
            on = enable;
            if (on)
            {
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
            }
        }
        template <class F>
        fn time(double &acc, cudaStream_t s, F &&f) -> void
        {
            if (!on)
            {
                f();
                return;
            }
            cudaEventRecord(e0, s);
            f();
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            acc += ms;
        }
        fn print_pf(int n_tok) const -> void
        {
            if (!on)
                return;
            const double tot = pf_embd + pf_norm + pf_quant + pf_imma + pf_f32 + pf_conv + pf_gdn + pf_gdn_norm + pf_attn + pf_mlp_sw + pf_mtp + pf_head;
            std::printf(
                "[prof prefill %d tok, sum %.1f ms] embd=%.1f norm=%.1f quant=%.1f "
                "imma=%.1f (%.1f TOPS) ab=%.1f conv=%.1f gdn=%.1f gdn_norm=%.1f "
                "attn=%.1f swiglu_q=%.1f head=%.1f mtp=%.1f\n",
                n_tok, tot, pf_embd, pf_norm, pf_quant, pf_imma,
                pf_imma > 0 ? (48.66 * n_tok) / pf_imma : 0.0, pf_f32, pf_conv,
                pf_gdn, pf_gdn_norm, pf_attn, pf_mlp_sw, pf_head, pf_mtp);
        }
        fn print_dec(int steps) const -> void
        {
            if (!on || steps <= 0)
                return;
            std::printf(
                "[prof decode %d steps] per-step: verify=%.2f pick=%.2f rest=%.2f | "
                "detail: t128=%.2f head=%.2f q4=%.2f ab=%.2f quant=%.2f gdn=%.2f "
                "attn=%.2f norm=%.2f commit=%.2f mtp_tot=%.2f\n",
                steps, dec_verify / steps, dec_pick / steps, dec_rest / steps,
                d_q2 / steps, d_head / steps, d_q4 / steps, d_f32 / steps,
                d_quant / steps, d_gdn / steps, d_attn / steps, d_norm / steps,
                d_commit / steps, d_mtp / steps);
        }
    };
    il prof_acc g_q35_prof;

    il fn attn_decode(const model &m, const layer &l, u8 *kc, u8 *vc, state &s,
                      int t, bool pre_quantized, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int hd = hp.head_dim;
        double &tq = l.wqkv.type == ty_q4_0 ? g_q35_prof.d_q4 : g_q35_prof.d_q2;
        if (!pre_quantized)
            g_q35_prof.time(g_q35_prof.d_quant, stream,
                            [&]
                            { quant_decode(l.wqkv, hp, s, s.xn, t, stream); });
        g_q35_prof.time(tq, stream,
                        [&]
                        {
                            gemv_split(l.wqkv, s, s.q_full, 2 * hp.q_dim(), s.k,
                                       hp.kv_dim(), s.v, t, stream);
                        });
        g_q35_prof.time(
            g_q35_prof.d_attn, stream,
            [&]
            {
                qwen35_attn_prep_append_kv(s.q_full, s.k, s.v, l.q_norm, l.k_norm, s.q,
                                           kc, vc, s.pos, t, hp.n_head, hp.n_head_kv,
                                           hd, hp.n_rot, hp.eps, hp.rope_base, s.kv_mode,
                                           stream);
                qwen35_attention_decode_kv(s.q, kc, vc, s.pos, s.att, t, hp.n_head,
                                           hp.n_head_kv, s.n_ctx,
                                           1.0f / std::sqrt((float)hd), s.kv_mode,
                                           s.attn_scratch, stream);
            });
        g_q35_prof.time(
            g_q35_prof.d_quant, stream,
            [&]
            {
                if (l.wo.t128 && l.wo.hadamard)
                    qwen35_attn_gate_hadamard_quant_q128(s.att, s.q_full,
                                                         l.wo.signs, q2_act(s),
                                                         hp.n_head, hd, t, stream);
                else
                {
                    qwen35_attn_gate(s.att, s.q_full, s.att, hp.n_head * t, hd,
                                     stream);
                    quant_decode(l.wo, hp, s, s.att, t, stream);
                }
            });
        g_q35_prof.time(tq, stream, [&]
                        { gemv_run(l.wo, s, s.a, t, stream); });
    }

    il fn mlp_decode(const model &m, const layer &l, state &s, int t,
                     bool pre_quantized, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        double &tq = l.ffn_gu.type == ty_q4_0 ? g_q35_prof.d_q4 : g_q35_prof.d_q2;
        if (!pre_quantized)
            g_q35_prof.time(g_q35_prof.d_quant, stream,
                            [&]
                            { quant_decode(l.ffn_gu, hp, s, s.xn, t, stream); });
        g_q35_prof.time(tq, stream,
                        [&]
                        {
                            gemv_split(l.ffn_gu, s, s.f_gate, hp.n_ff, s.f_up, 0,
                                       nullptr, t, stream);
                        });
        g_q35_prof.time(
            g_q35_prof.d_quant, stream,
            [&]
            { swiglu_quant_decode(l.ffn_down, s, s.f_gate, s.f_up, t, stream); });
        g_q35_prof.time(tq, stream,
                        [&]
                        { gemv_run(l.ffn_down, s, s.a, t, stream); });
    }

    il fn trunk_decode(const model &m, state &s, const source &src, int t,
                       bool commit, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int c_dim = hp.conv_channels();
        stage(hp, s, src, t, stream);
        qwen35_embed_inv_hadamard(m.embd_type, m.embd, m.embd_row_bytes, s.tokens,
                                  m.embd_inv_signs, t, hp.n_embd, s.x, stream);
        {
            const layer &l0 = m.layers[0];
            const float *sg0 = l0.recurrent ? l0.qkv_z.signs : l0.wqkv.signs;
            g_q35_prof.time(
                g_q35_prof.d_norm, stream,
                [&]
                {
                    qwen35_add_rms_norm_hadamard_quant(
                        s.x, nullptr, l0.attn_norm, sg0,
                        l0.recurrent ? s.xn : nullptr, q2_act(s), hp.n_embd, t,
                        hp.eps, stream);
                });
        }
        for (int i = 0; i < hp.n_layer; ++i)
        {
            const layer &l = m.layers[i];
            if (l.recurrent)
            {
                g_q35_prof.time(g_q35_prof.d_q2, stream,
                                [&]
                                {
                                    gemv_split(l.qkv_z, s, s.win_qkv[i], c_dim, s.z,
                                               0, nullptr, t, stream);
                                });
                g_q35_prof.time(
                    g_q35_prof.d_f32, stream,
                    [&]
                    {
                        qwen35_gemv_ab_f16(l.ab_f16, s.xn, s.win_alpha[i],
                                           s.win_beta[i], hp.n_embd, hp.v_heads, t,
                                           stream);
                    });
                g_q35_prof.time(
                    g_q35_prof.d_gdn, stream,
                    [&]
                    {
                        dense_conv_window(s.conv_hist[i], s.win_qkv[i], l.conv,
                                          s.win_conv[i], c_dim, t, stream);
                        dense_gdn(s.ssm[i], s.win_conv[i], s.win_alpha[i],
                                  s.win_beta[i], l.dt_bias, l.ssm_a, s.o, t,
                                  nullptr, commit, hp.k_heads, hp.v_heads, hp.eps,
                                  stream);
                        if (commit)
                            dense_conv_commit(s.conv_hist[i], s.win_qkv[i], nullptr,
                                              t, c_dim, stream);
                    });
                g_q35_prof.time(
                    g_q35_prof.d_quant, stream,
                    [&]
                    {
                        qwen35_gdn_norm_hadamard_quant_q128(
                            s.o, s.z, l.ssm_norm, l.ssm_out.signs, hp.k_heads,
                            hp.v_heads, l.ssm_out.gdn_perm, q2_act(s), t, hp.eps,
                            stream);
                    });
                g_q35_prof.time(g_q35_prof.d_q2, stream,
                                [&]
                                { gemv_run(l.ssm_out, s, s.a, t, stream); });
            }
            else
                attn_decode(m, l, s.k_cache[i], s.v_cache[i], s, t, true, stream);
            g_q35_prof.time(
                g_q35_prof.d_norm, stream,
                [&]
                {
                    qwen35_add_rms_norm_hadamard_quant(
                        s.x, s.a, l.post_norm, l.ffn_gu.signs, nullptr, q2_act(s),
                        hp.n_embd, t, hp.eps, stream);
                });
            mlp_decode(m, l, s, t, true, stream);
            if (i + 1 < hp.n_layer)
            {
                const layer &nxt = m.layers[i + 1];
                const float *sg = nxt.recurrent ? nxt.qkv_z.signs : nxt.wqkv.signs;
                g_q35_prof.time(
                    g_q35_prof.d_norm, stream,
                    [&]
                    {
                        qwen35_add_rms_norm_hadamard_quant(
                            s.x, s.a, nxt.attn_norm, sg,
                            nxt.recurrent ? s.xn : nullptr, q2_act(s), hp.n_embd, t,
                            hp.eps, stream);
                    });
            }
            else
            {
                g_q35_prof.time(
                    g_q35_prof.d_norm, stream,
                    [&]
                    {
                        qwen35_add_rms_norm_hadamard_quant(
                            s.x, s.a, m.output_norm, m.output.signs, s.h_final,
                            q2_act(s), hp.n_embd, t, hp.eps, stream);
                    });
            }
        }
        g_q35_prof.time(g_q35_prof.d_head, stream,
                        [&]
                        { gemv_run(m.output, s, s.logits, t, stream); });
    }

    il fn commit_window(const model &m, state &s, int t, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        for (int i = 0; i < hp.n_layer; ++i)
        {
            if (!hp.recurrent(i))
                continue;
            const layer &l = m.layers[i];
            dense_gdn(s.ssm[i], s.win_conv[i], s.win_alpha[i], s.win_beta[i],
                      l.dt_bias, l.ssm_a, nullptr, t, s.n_keep, true, hp.k_heads,
                      hp.v_heads, hp.eps, stream);
            dense_conv_commit(s.conv_hist[i], s.win_qkv[i], s.n_keep, t,
                              hp.conv_channels(), stream);
        }
    }

    il fn draft_head(const model &m, state &s, i32 *draft,
                     cudaStream_t stream) -> void
    {
        const mtp_block &d = m.mtp;
        quant_decode(m.output, m.hp, s, s.h_sel, 1, stream);
        const mat &head = d.draft_ids ? d.draft_head : m.output;
        gemv_run(head, s, s.logits, 1, stream);
        SamplerParams greedy;
        greedy.greedy = true;
        greedy.temperature = 0.0f;
        sample_tokens(s.logits, 1, head.n_out, nullptr, 0, greedy,
                      d.draft_ids ? s.draft_idx : draft, stream);
        if (d.draft_ids)
            dense_lookup(s.draft_idx, d.draft_ids, draft, stream);
    }

    il fn mtp_decode(const model &m, state &s, const source &src, const float *h,
                     int r, const i32 *pick_index, int pick_bias, i32 *draft,
                     cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const mtp_block &d = m.mtp;
        const int emb = hp.n_embd;
        stage(hp, s, src, r, stream);
        qwen35_embed_inv_hadamard(m.embd_type, m.embd, m.embd_row_bytes, s.tokens,
                                  m.embd_inv_signs, r, emb, s.e, stream);
        dense_row_norm(s.e, emb, d.enorm, s.cat, 2 * emb, emb, r, hp.eps, stream);
        dense_row_norm(h, emb, d.hnorm, s.cat + emb, 2 * emb, emb, r, hp.eps,
                       stream);
        quant_decode(d.eh_proj, hp, s, s.cat, r, stream);
        gemv_run(d.eh_proj, s, s.x, r, stream);
        qwen35_rms_norm(s.x, d.block.attn_norm, s.xn, emb, r, hp.eps, stream);
        attn_decode(m, d.block, s.mtp_k, s.mtp_v, s, r, false, stream);
        if (!draft)
            return;
        qwen35_add_rms_norm(s.x, s.a, d.block.post_norm, s.xn, emb, r, hp.eps,
                            stream);
        mlp_decode(m, d.block, s, r, false, stream);
        qwen35_add_rms_norm(s.x, s.a, d.head_norm, s.h_mtp, emb, r, hp.eps, stream);
        dense_select_row(s.h_mtp, pick_index, pick_bias, s.h_sel, emb, stream);
        draft_head(m, s, draft, stream);
    }

    il fn prefill_t128_split(const mat &w, prefill_buf &p, float *y0, int n0,
                             float *y1, int n1, float *y2, int t,
                             cudaStream_t stream) -> void
    {
        qwen35_imma_t128(w.data, pf_act(p, t), y0, n0, y1, n1, y2, w.n_in, w.n_out,
                         t, stream);
    }

    il fn prefill_t128_split_f16(const mat &w, prefill_buf &p, void *y0, int n0,
                                 void *y1, int n1, void *y2, int t,
                                 cudaStream_t stream) -> void
    {
        qwen35_imma_t128_f16(w.data, pf_act(p, t), y0, n0, y1, n1, y2, w.n_in,
                             w.n_out, t, stream);
    }

    il fn prefill_t128_gemm_f16(const mat &w, prefill_buf &p, void *y, int t,
                                cudaStream_t stream) -> void
    {
        prefill_t128_split_f16(w, p, y, w.n_out, nullptr, 0, nullptr, t, stream);
    }

    il fn prefill_q4_slice(const mat &w, int r_start, int r_count, prefill_buf &p,
                           const float *x, float *y, int t,
                           cudaStream_t stream) -> void
    {
        qwen35_f32_to_f16(x, p.x_f16, (size_t)t * w.n_in, stream);
        const int slice = (int)std::max<size_t>(1, p.w_f16_elems / (size_t)w.n_in);
        for (int off = 0; off < r_count; off += slice)
        {
            const int rows = std::min(slice, r_count - off);
            qwen35_dequant_q4_0r_f16(w.data, r_start + off, rows, w.n_in, w.n_out,
                                     p.w_f16, stream);
            qwen35_gemm_f16(p.blas, p.w_f16, p.x_f16, y + off, w.n_in, rows, t,
                            r_count);
        }
    }

    il fn chunk_stage(const hparams &hp, prefill_buf &p, const i32 *tokens, int t,
                      cudaStream_t stream) -> void
    {
        dense_stage_step(tokens, p.in_pos_dev, 0, t, p.tokens, p.pos, p.q_rows,
                         hp.n_head, p.k_rows, hp.n_head_kv, stream);
    }

    il fn chunk_attn(const model &m, const layer &l, u8 *kc, u8 *vc, int kv_mode,
                     prefill_buf &p, int first, int t, bool kv_only,
                     cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int hd = hp.head_dim;
        if (l.wqkv.t128)
        {
            g_q35_prof.time(g_q35_prof.pf_imma, stream,
                            [&]
                            {
                                prefill_t128_split_f16(l.wqkv, p, p.q_full,
                                                       2 * hp.q_dim(), p.k,
                                                       hp.kv_dim(), p.v, t, stream);
                            });
            g_q35_prof.time(
                g_q35_prof.pf_attn, stream,
                [&]
                {
                    qwen35_attn_prep_append_f16_kv(
                        p.q_full, p.k, p.v, l.q_norm, l.k_norm,
                        kv_only ? nullptr : p.q, kc, vc, p.pos, t, hp.n_head,
                        hp.n_head_kv, hd, hp.n_rot, hp.eps, hp.rope_base, kv_mode,
                        stream);
                    if (!kv_only)
                        qwen35_attention_prefill_kv(
                            p.q, kc, vc, first, t, hp.n_head, hp.n_head_kv,
                            1.0f / std::sqrt((float)hd), kv_mode, p.att, stream);
                });
        }
        else
        {
            if (!kv_only)
                prefill_q4_slice(l.wqkv, 0, 2 * hp.q_dim(), p, p.xn, p.q_full, t,
                                 stream);
            prefill_q4_slice(l.wqkv, 2 * hp.q_dim(), hp.kv_dim(), p, p.xn, p.k, t,
                             stream);
            prefill_q4_slice(l.wqkv, 2 * hp.q_dim() + hp.kv_dim(), hp.kv_dim(), p,
                             p.xn, p.v, t, stream);
            g_q35_prof.time(
                g_q35_prof.pf_attn, stream,
                [&]
                {
                    qwen35_attn_prep_append_kv(
                        p.q_full, p.k, p.v, l.q_norm, l.k_norm,
                        kv_only ? nullptr : p.q, kc, vc, p.pos, t, hp.n_head,
                        hp.n_head_kv, hd, hp.n_rot, hp.eps, hp.rope_base, kv_mode,
                        stream);
                    if (!kv_only)
                        qwen35_attention_prefill_kv(
                            p.q, kc, vc, first, t, hp.n_head, hp.n_head_kv,
                            1.0f / std::sqrt((float)hd), kv_mode, p.att, stream);
                });
        }
        if (kv_only)
            return;
        if (l.wo.t128 && l.wo.hadamard)
        {
            g_q35_prof.time(
                g_q35_prof.pf_quant, stream,
                [&]
                {
                    if (l.wqkv.t128)
                        qwen35_attn_gate_hadamard_quant_q128_f16(
                            p.att, p.q_full, l.wo.signs, pf_act(p, t), hp.n_head,
                            hd, t, stream);
                    else
                        qwen35_attn_gate_hadamard_quant_q128(
                            p.att, p.q_full, l.wo.signs, pf_act(p, t), hp.n_head,
                            hd, t, stream);
                });
            g_q35_prof.time(
                g_q35_prof.pf_imma, stream,
                [&]
                { prefill_t128_gemm_f16(l.wo, p, p.a, t, stream); });
        }
        else
        {
            qwen35_attn_gate(p.att, p.q_full, p.att, hp.n_head * t, hd, stream);
            prefill_q4_slice(l.wo, 0, l.wo.n_out, p, p.att, p.a, t, stream);
        }
    }

    il fn chunk_mlp(const model &m, const layer &l, prefill_buf &p, int t,
                    cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        if (l.ffn_gu.t128)
        {
            g_q35_prof.time(g_q35_prof.pf_imma, stream,
                            [&]
                            {
                                prefill_t128_split_f16(l.ffn_gu, p, p.g, hp.n_ff,
                                                       p.u, 0, nullptr, t, stream);
                            });
            g_q35_prof.time(
                g_q35_prof.pf_mlp_sw, stream,
                [&]
                {
                    qwen35_swiglu_hadamard_quant_q128_f16(
                        p.g, p.u, l.ffn_down.signs, pf_act(p, t), hp.n_ff, t,
                        stream);
                });
            g_q35_prof.time(
                g_q35_prof.pf_imma, stream,
                [&]
                { prefill_t128_gemm_f16(l.ffn_down, p, p.a, t, stream); });
        }
        else
        {
            prefill_q4_slice(l.ffn_gu, 0, hp.n_ff, p, p.xn, p.g, t, stream);
            prefill_q4_slice(l.ffn_gu, hp.n_ff, hp.n_ff, p, p.xn, p.u, t, stream);
            dense_swiglu(p.g, p.u, p.g, (size_t)t * hp.n_ff, stream);
            prefill_q4_slice(l.ffn_down, 0, l.ffn_down.n_out, p, p.g, p.a, t,
                             stream);
        }
    }

    il fn trunk_chunk(const model &m, state &s, prefill_buf &p, int first, int t,
                      bool need_logits, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const int c_dim = hp.conv_channels();
        const qwen35_prefill_act pact = pf_act(p, t);
        g_q35_prof.time(
            g_q35_prof.pf_embd, stream,
            [&]
            {
                chunk_stage(hp, p, p.in_tokens_dev, t, stream);
                qwen35_embed_inv_hadamard(m.embd_type, m.embd, m.embd_row_bytes,
                                          p.tokens, m.embd_inv_signs, t, hp.n_embd,
                                          p.x, stream);
            });
        {
            const layer &l0 = m.layers[0];
            const float *sg0 = l0.recurrent ? l0.qkv_z.signs : l0.wqkv.signs;
            g_q35_prof.time(
                g_q35_prof.pf_norm, stream,
                [&]
                {
                    qwen35_add_rms_norm_hadamard_quant_f16(
                        p.x, nullptr, l0.attn_norm, sg0,
                        l0.recurrent ? static_cast<void *>(p.xn) : nullptr, pact,
                        hp.n_embd, t, hp.eps, stream);
                });
        }
        for (int i = 0; i < hp.n_layer; ++i)
        {
            const layer &l = m.layers[i];
            if (l.recurrent)
            {
                g_q35_prof.time(
                    g_q35_prof.pf_imma, stream,
                    [&]
                    {
                        prefill_t128_split_f16(l.qkv_z, p, p.qkv, c_dim, p.z, 0,
                                               nullptr, t, stream);
                    });
                g_q35_prof.time(
                    g_q35_prof.pf_f32, stream,
                    [&]
                    {
                        qwen35_gemm_ab_f16_h(l.ab_f16, p.xn, p.ab, hp.n_embd,
                                             hp.v_heads, t, stream);
                    });
                g_q35_prof.time(
                    g_q35_prof.pf_conv, stream,
                    [&]
                    {
                        qwen35_conv_prefill_f16(s.conv_hist[i], p.qkv, l.conv,
                                                p.conv, c_dim, t, stream);
                    });
                g_q35_prof.time(
                    g_q35_prof.pf_gdn, stream,
                    [&]
                    {
                        qwen35_gdn_prefill_f16(s.ssm[i], p.conv, p.ab, l.dt_bias,
                                               l.ssm_a, p.o, t, hp.k_heads,
                                               hp.v_heads, hp.eps, stream);
                    });
                g_q35_prof.time(
                    g_q35_prof.pf_gdn_norm, stream,
                    [&]
                    {
                        qwen35_gdn_norm_hadamard_quant_q128_f16(
                            p.o, p.z, l.ssm_norm, l.ssm_out.signs, hp.k_heads,
                            hp.v_heads, l.ssm_out.gdn_perm, pact, t, hp.eps,
                            stream);
                    });
                g_q35_prof.time(
                    g_q35_prof.pf_imma, stream,
                    [&]
                    { prefill_t128_gemm_f16(l.ssm_out, p, p.a, t, stream); });
            }
            else
                chunk_attn(m, l, s.k_cache[i], s.v_cache[i], s.kv_mode, p, first, t,
                           false, stream);
            g_q35_prof.time(
                g_q35_prof.pf_norm, stream,
                [&]
                {
                    qwen35_add_rms_norm_hadamard_quant_f16(
                        p.x, p.a, l.post_norm, l.ffn_gu.signs, nullptr, pact,
                        hp.n_embd, t, hp.eps, stream);
                });
            chunk_mlp(m, l, p, t, stream);
            if (i + 1 < hp.n_layer)
            {
                const layer &nxt = m.layers[i + 1];
                const float *sg = nxt.recurrent ? nxt.qkv_z.signs : nxt.wqkv.signs;
                g_q35_prof.time(
                    g_q35_prof.pf_norm, stream,
                    [&]
                    {
                        qwen35_add_rms_norm_hadamard_quant_f16(
                            p.x, p.a, nxt.attn_norm, sg,
                            nxt.recurrent ? static_cast<void *>(p.xn) : nullptr,
                            pact, hp.n_embd, t, hp.eps, stream);
                    });
            }
            else
            {
                g_q35_prof.time(
                    g_q35_prof.pf_norm, stream,
                    [&]
                    {
                        qwen35_add_rms_norm_f16(p.x, p.a, m.output_norm, p.h,
                                                hp.n_embd, t, hp.eps, stream);
                    });
            }
        }
        if (need_logits)
        {
            g_q35_prof.time(
                g_q35_prof.pf_head, stream,
                [&]
                {
                    quant_decode(m.output, hp, s,
                                 p.h + (size_t)(t - 1) * hp.n_embd, 1, stream);
                    gemv_run(m.output, s, s.logits, 1, stream);
                });
        }
    }

    il fn mtp_chunk(const model &m, state &s, prefill_buf &p, int first, int t,
                    i32 *draft, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const mtp_block &d = m.mtp;
        const int emb = hp.n_embd;
        chunk_stage(hp, p, p.in_next_dev, t, stream);
        qwen35_embed_inv_hadamard(m.embd_type, m.embd, m.embd_row_bytes, p.tokens,
                                  m.embd_inv_signs, t, emb, p.e, stream);
        dense_row_norm(p.e, emb, d.enorm, p.cat, 2 * emb, emb, t, hp.eps, stream);
        dense_row_norm(p.h, emb, d.hnorm, p.cat + emb, 2 * emb, emb, t, hp.eps,
                       stream);
        prefill_q4_slice(d.eh_proj, 0, d.eh_proj.n_out, p, p.cat, p.x, t, stream);
        qwen35_rms_norm(p.x, d.block.attn_norm, p.xn, emb, t, hp.eps, stream);
        chunk_attn(m, d.block, s.mtp_k, s.mtp_v, s.kv_mode, p, first, t, !draft,
                   stream);
        if (!draft)
            return;
        float *x_last = p.x + (size_t)(t - 1) * emb;
        const float *a_last = p.a + (size_t)(t - 1) * emb;
        qwen35_add_rms_norm(x_last, a_last, d.block.post_norm, s.xn, emb, 1, hp.eps,
                            stream);
        mlp_decode(m, d.block, s, 1, false, stream);
        qwen35_add_rms_norm(x_last, s.a, d.head_norm, s.h_sel, emb, 1, hp.eps,
                            stream);
        draft_head(m, s, draft, stream);
    }

    struct engine
    {
        struct slot_meta
        {
            core::CapturedGraph g_verify, g_rest;
            std::vector<i32> held;
            u8 *ckpt_host = nullptr;
            std::vector<u8> ckpt_fallback;
            bool ckpt_pinned = false;
            bool ckpt_inflight = false;
            cudaEvent_t ev_ckpt = nullptr;
            int mark_len = 0;

            bool active = false;
            i32 last_tok = 0;
            int pos = 0;
            int generated = 0;
            int max_new = 0;
            sampling sp;
            steady::time_point decode_t0;
        };

        const model &m;
        state &s;
        prefill_buf *pf = nullptr;
        cudaStream_t stream = nullptr;
        cudaStream_t ckpt_stream = nullptr;
        cudaEvent_t ev_prefill = nullptr;
        int spec = 0;
        bool use_graphs = true;
        i32 *history = nullptr;
        std::vector<slot_meta> slots;
        size_t state_bytes = 0;
        size_t park_budget = 0;
        int park_slots = 4;

        engine(const model &mod, state &st, prefill_buf *prefill, int k,
               bool graphs, cudaStream_t strm)
            : m(mod), s(st), pf(prefill), stream(strm), spec(k), use_graphs(graphs)
        {
            state_bytes = s.rec_pool_bytes;
            cuda_ok(cudaStreamCreateWithFlags(&ckpt_stream, cudaStreamNonBlocking),
                    "ckpt_stream");
            cuda_ok(cudaEventCreateWithFlags(&ev_prefill, cudaEventDisableTiming),
                    "ev_prefill");
            slots.resize(s.batch_slots);
            for (int i = 0; i < s.batch_slots; ++i)
            {
                slot_meta &sm = slots[i];
                cuda_ok(cudaEventCreateWithFlags(&sm.ev_ckpt, cudaEventDisableTiming),
                        "ev_ckpt");
                if (state_bytes > 0)
                {
                    if (cudaHostAlloc(&sm.ckpt_host, state_bytes,
                                      cudaHostAllocDefault) == cudaSuccess)
                        sm.ckpt_pinned = true;
                    else
                    {
                        cudaGetLastError();
                        sm.ckpt_fallback.resize(state_bytes);
                        sm.ckpt_host = sm.ckpt_fallback.data();
                    }
                }
            }
            history = dev_alloc<i32>((size_t)max_win * history_max);
            if (use_graphs)
                for (int i = 0; i < s.batch_slots; ++i)
                    capture_graphs(i);
            slot_use(0);
        }

        ~engine()
        {
            for (slot_meta &sm : slots)
            {
                if (sm.ckpt_inflight && sm.ev_ckpt)
                    cudaEventSynchronize(sm.ev_ckpt);
                if (sm.ckpt_pinned && sm.ckpt_host)
                    cudaFreeHost(sm.ckpt_host);
                if (sm.ev_ckpt)
                    cudaEventDestroy(sm.ev_ckpt);
            }
            if (ev_prefill)
                cudaEventDestroy(ev_prefill);
            if (ckpt_stream)
                cudaStreamDestroy(ckpt_stream);
        }

        engine(const engine &) = delete;
        engine &operator=(const engine &) = delete;

        fn sync() const -> void
        {
            cuda_ok(cudaStreamSynchronize(stream), "qwen35 sync");
        }
        fn slot_use(int k) -> void
        {
            if (s.active_slot != k)
                s.bind_slot(k);
        }
        fn active_count() const -> int
        {
            int n = 0;
            for (const slot_meta &sm : slots)
                n += sm.active ? 1 : 0;
            return n;
        }
        fn wait_ckpt_host(int slot) -> void
        {
            slot_meta &sm = slots[slot];
            if (!sm.ckpt_inflight)
                return;
            cuda_ok(cudaEventSynchronize(sm.ev_ckpt), "ckpt sync");
            sm.ckpt_inflight = false;
        }
        fn wait_ckpt_stream(int slot) -> void
        {
            slot_meta &sm = slots[slot];
            if (!sm.ckpt_inflight)
                return;
            cuda_ok(cudaStreamWaitEvent(stream, sm.ev_ckpt, 0), "ckpt stream wait");
        }
        fn set_i32(i32 *dev, i32 val) const -> void
        {
            cuda_ok(cudaMemcpyAsync(dev, &val, sizeof(i32), cudaMemcpyHostToDevice,
                                    stream),
                    "set_i32");
        }

        fn verify_window() -> void
        {
            trunk_decode(m, s, source{s.window, s.pos0, 0}, spec + 1, spec == 0,
                         stream);
        }
        fn draft_rest() -> void
        {
            for (int j = 2; j <= spec; ++j)
                mtp_decode(m, s, source{s.window + j - 1, s.last_pos, j - 1},
                           s.h_sel, 1, nullptr, 0, s.window + j, stream);
        }
        fn finish_window() -> void
        {
            const int t = spec + 1;
            dense_accept(s.window, s.picks, t, s.pos0, m.hp.eos, s.cap, s.n_keep,
                         s.last_pos, s.emitted_dev, stream);
            if (spec > 0)
            {
                g_q35_prof.time(g_q35_prof.d_commit, stream,
                                [&]
                                { commit_window(m, s, t, stream); });
                const auto tm0 = steady::now();
                mtp_decode(m, s, source{s.picks, s.pos0, 0}, s.h_final, t,
                           s.n_keep, -1, s.window + 1, stream);
                draft_rest();
                if (g_q35_prof.on)
                {
                    sync();
                    g_q35_prof.d_mtp += 1e3 * seconds(tm0, steady::now());
                }
            }
            dense_advance(s.window, s.picks, s.n_keep, s.pos0, stream);
        }
        fn capture_graphs(int slot) -> void
        {
            slot_use(slot);
            slot_meta &sm = slots[slot];
            set_i32(s.pos0, 0);
            set_i32(s.cap, 1);
            set_i32(s.n_keep, 1);
            set_i32(s.last_pos, 0);
            sync();
            std::string err;
            if (!sm.g_verify.begin(stream, err))
                throw std::runtime_error("qwen35 capture verify begin: " + err);
            verify_window();
            if (!sm.g_verify.end(stream, err))
                throw std::runtime_error("qwen35 capture verify end: " + err);
            if (!sm.g_rest.begin(stream, err))
                throw std::runtime_error("qwen35 capture rest begin: " + err);
            finish_window();
            if (!sm.g_rest.end(stream, err))
                throw std::runtime_error("qwen35 capture rest end: " + err);
            reset_slot(slot);
        }

        fn reset_slot(int slot) -> void
        {
            slot_use(slot);
            wait_ckpt_stream(slot);
            if (state_bytes > 0)
                cuda_ok(cudaMemsetAsync(s.rec_pool, 0, state_bytes, stream),
                        "reset");
            slots[slot].held.clear();
            slots[slot].mark_len = 0;
        }

        fn save_ckpt_async(int slot, int len) -> void
        {
            slot_meta &sm = slots[slot];
            if (state_bytes == 0 || !sm.ckpt_host)
            {
                sm.mark_len = len;
                return;
            }
            wait_ckpt_host(slot);
            cuda_ok(cudaEventRecord(ev_prefill, stream), "ev_prefill");
            cuda_ok(cudaStreamWaitEvent(ckpt_stream, ev_prefill, 0), "ckpt wait");
            cuda_ok(cudaMemcpyAsync(sm.ckpt_host, s.slot_bufs[slot].rec_pool,
                                    state_bytes, cudaMemcpyDeviceToHost,
                                    ckpt_stream),
                    "ckpt d2h");
            cuda_ok(cudaEventRecord(sm.ev_ckpt, ckpt_stream), "ev_ckpt");
            sm.ckpt_inflight = true;
            sm.mark_len = len;
        }

        fn slot_prefix_len(int slot, const std::vector<i32> &prompt) const -> int
        {
            const slot_meta &sm = slots[slot];
            const int live =
                (int)(std::mismatch(sm.held.begin(), sm.held.end(), prompt.begin(),
                                    prompt.end())
                          .first -
                      sm.held.begin());
            const int n = (int)prompt.size();
            if (live == (int)sm.held.size() && live < n && live > 0)
                return live;
            if (sm.mark_len > 0 && sm.mark_len <= live && sm.mark_len < n)
                return sm.mark_len;
            return 0;
        }

        fn slot_swap_cache(int a, int b) -> void
        {
            if (a == b)
                return;
            wait_ckpt_host(a);
            wait_ckpt_host(b);
            std::swap(s.slot_bufs[a], s.slot_bufs[b]);
            std::swap(slots[a].g_verify, slots[b].g_verify);
            std::swap(slots[a].g_rest, slots[b].g_rest);
            std::swap(slots[a].held, slots[b].held);
            std::swap(slots[a].ckpt_host, slots[b].ckpt_host);
            std::swap(slots[a].ckpt_fallback, slots[b].ckpt_fallback);
            std::swap(slots[a].ckpt_pinned, slots[b].ckpt_pinned);
            std::swap(slots[a].mark_len, slots[b].mark_len);
            s.bind_slot(s.active_slot);
        }

        fn resume_slot(int slot, const std::vector<i32> &prompt) -> int
        {
            slot_use(slot);
            slot_meta &sm = slots[slot];
            const int live =
                (int)(std::mismatch(sm.held.begin(), sm.held.end(), prompt.begin(),
                                    prompt.end())
                          .first -
                      sm.held.begin());
            const int n = (int)prompt.size();
            if (live == (int)sm.held.size() && live < n && live > 0)
                return live;
            if (sm.mark_len > 0 && sm.mark_len <= live && sm.mark_len < n)
            {
                wait_ckpt_host(slot);
                if (state_bytes > 0)
                    cuda_ok(cudaMemcpyAsync(s.rec_pool, sm.ckpt_host, state_bytes,
                                            cudaMemcpyHostToDevice, stream),
                            "ckpt h2d");
                sm.held.resize(sm.mark_len);
                return sm.mark_len;
            }
            reset_slot(slot);
            return 0;
        }

        fn pick(int rows, int pos, const sampling &sp, const i32 *tail,
                size_t n_tail, const i32 *win) -> void
        {
            SamplerParams p;
            p.greedy = sp.temperature <= 0.0f;
            p.temperature = sp.temperature;
            p.top_p = sp.top_p;
            p.top_k = sp.top_k > 0 ? std::min(sp.top_k, 64) : 64;
            p.min_p = sp.min_p;
            p.seed = sp.seed;
            p.counter = (u64)pos;
            const bool pen =
                sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
            if (!pen)
            {
                sample_tokens(s.logits, rows, m.hp.n_vocab, nullptr, 0, p, s.picks,
                              stream);
                return;
            }
            const int h = std::min(sp.penalty_last_n, history_max);
            p.penalty_last_n = h;
            p.penalty_repeat = sp.penalty_repeat;
            p.penalty_freq = sp.penalty_freq;
            p.penalty_present = sp.penalty_present;
            std::vector<i32> rows_h((size_t)rows * h);
            penalty_rows(tail, (i64)n_tail, win, rows, h, rows_h.data());
            cuda_ok(cudaMemcpyAsync(history, rows_h.data(),
                                    rows_h.size() * sizeof(i32),
                                    cudaMemcpyHostToDevice, stream),
                    "penalty history");
            sample_tokens(s.logits, rows, m.hp.n_vocab, history, h, p, s.picks,
                          stream);
        }

        fn step_slot(int slot, int max_new, int generated, int pos,
                     const sampling &sp, const std::vector<i32> &held_vec) -> int
        {
            slot_use(slot);
            slot_meta &sm = slots[slot];
            const int win_t = spec + 1;
            i32 win_h[max_win] = {};
            const bool pen =
                sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
            if (pen)
            {
                cuda_ok(cudaMemcpyAsync(win_h, s.window, sizeof(i32) * win_t,
                                        cudaMemcpyDeviceToHost, stream),
                        "win_h");
                sync();
            }
            set_i32(s.cap, std::max(1, max_new - generated));
            if (use_graphs)
            {
                std::string err;
                if (!sm.g_verify.launch(stream, err))
                    throw std::runtime_error(err);
                pick(win_t, pos, sp, held_vec.data(), held_vec.size(), win_h);
                if (!sm.g_rest.launch(stream, err) || !sm.g_rest.wait_ms(60000))
                    throw std::runtime_error("qwen35 step: " + err);
            }
            else
            {
                const auto tv0 = steady::now();
                verify_window();
                sync();
                const auto tv1 = steady::now();
                pick(win_t, pos, sp, held_vec.data(), held_vec.size(), win_h);
                sync();
                const auto tv2 = steady::now();
                finish_window();
                sync();
                const auto tv3 = steady::now();
                g_q35_prof.dec_verify += 1e3 * seconds(tv0, tv1);
                g_q35_prof.dec_pick += 1e3 * seconds(tv1, tv2);
                g_q35_prof.dec_rest += 1e3 * seconds(tv2, tv3);
            }
            const volatile i32 *ev = s.emitted;
            return (int)ev[0];
        }

        struct result
        {
            std::vector<i32> tokens;
            int steps = 0, prompt_read = 0, reused = 0;
            double prompt_ms = 0, decode_ms = 0;
            long long drafts_offered = 0, drafts_accepted = 0;
            const char *finish = "length";
        };

        struct admit_result
        {
            result r;
            bool cont = false;
        };

        template <class emit_fn, class stop_fn, class progress_fn, class resume_fn,
                  class step_fn>
        fn admit_slot(int slot, const std::vector<i32> &prompt, int max_new,
                      const sampling &sp, emit_fn emit, stop_fn stop,
                      progress_fn progress, resume_fn on_resume,
                      step_fn step_others) -> admit_result
        {
            admit_result out;
            result &r = out.r;
            const auto t0 = steady::now();
            int best = slot;
            int best_len = slot_prefix_len(slot, prompt);
            for (int k = 0; k < s.batch_slots; ++k)
            {
                if (k == slot || slots[k].active)
                    continue;
                const int ml = slot_prefix_len(k, prompt);
                if (ml > best_len)
                    best_len = ml, best = k;
            }
            if (best != slot)
                slot_swap_cache(slot, best);
            const int start = resume_slot(slot, prompt);
            const int n = (int)prompt.size();
            r.reused = start;
            r.prompt_read = n - start;
            on_resume(start);

            for (int p0 = start; p0 < n;)
            {
                slot_use(slot);
                const bool chunk = pf && (n - p0) >= short_prompt;
                const int t = std::min(chunk ? pf->n : max_win, n - p0);
                const bool last = p0 + t == n;
                sync();
                if (chunk)
                {
                    std::copy(prompt.begin() + p0, prompt.begin() + p0 + t,
                              pf->in_tokens);
                    for (int i = 0; i < t; ++i)
                        pf->in_next[i] =
                            p0 + i + 1 < n ? prompt[p0 + i + 1] : 0;
                    pf->in_pos[0] = p0;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    trunk_chunk(m, s, *pf, p0, t, last, stream);
                    if (last)
                    {
                        pick(1, n - 1, sp, prompt.data(), (size_t)n - 1,
                             prompt.data() + n - 1);
                        cuda_ok(cudaMemcpyAsync(s.window, s.picks, sizeof(i32),
                                                cudaMemcpyDeviceToDevice, stream),
                                "first pick");
                    }
                    if (spec > 0)
                    {
                        if (last)
                            cuda_ok(cudaMemcpyAsync(pf->in_next_dev + t - 1,
                                                    s.picks, sizeof(i32),
                                                    cudaMemcpyDeviceToDevice,
                                                    stream),
                                    "next");
                        g_q35_prof.time(
                            g_q35_prof.pf_mtp, stream,
                            [&]
                            {
                                mtp_chunk(m, s, *pf, p0, t,
                                          last ? s.window + 1 : nullptr, stream);
                            });
                    }
                }
                else
                {
                    std::copy(prompt.begin() + p0, prompt.begin() + p0 + t,
                              s.in_tokens);
                    for (int i = 0; i < t; ++i)
                        s.in_next[i] = p0 + i + 1 < n ? prompt[p0 + i + 1] : 0;
                    s.in_pos[0] = p0;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    trunk_decode(m, s, source{s.in_tokens_dev, s.in_pos_dev, 0}, t,
                                 true, stream);
                    if (last)
                    {
                        pick(t, p0, sp, prompt.data(), (size_t)p0,
                             prompt.data() + p0);
                        cuda_ok(cudaMemcpyAsync(s.window, s.picks + t - 1,
                                                sizeof(i32),
                                                cudaMemcpyDeviceToDevice, stream),
                                "first pick");
                    }
                    if (spec > 0)
                    {
                        if (last)
                            cuda_ok(cudaMemcpyAsync(s.in_next_dev + t - 1,
                                                    s.picks + t - 1, sizeof(i32),
                                                    cudaMemcpyDeviceToDevice,
                                                    stream),
                                    "next");
                        mtp_decode(m, s, source{s.in_next_dev, s.in_pos_dev, 0},
                                   s.h_final, t, nullptr, t - 1,
                                   last ? s.window + 1 : nullptr, stream);
                    }
                }
                p0 += t;
                sync();
                progress(p0, p0 - start, 1e3 * seconds(t0, steady::now()));
                if (!last && stop())
                {
                    r.finish = "cancel";
                    r.prompt_read = p0 - start;
                    r.prompt_ms = 1e3 * seconds(t0, steady::now());
                    return out;
                }
                if (!last && active_count() > 0)
                    step_others();
            }
            slot_use(slot);
            slot_meta &sm = slots[slot];
            sm.held.assign(prompt.begin(), prompt.end());
            i32 last_tok = 0;
            cuda_ok(cudaMemcpyAsync(&last_tok, s.window, sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "first tok");
            save_ckpt_async(slot, n);
            sync();
            const auto t1 = steady::now();
            r.prompt_ms = 1e3 * seconds(t0, t1);
            r.tokens.push_back(last_tok);
            emit(last_tok);

            set_i32(s.pos0, n);
            if (spec > 0)
            {
                set_i32(s.last_pos, n - 1);
                draft_rest();
            }
            wait_ckpt_stream(slot);

            const int win_t = spec + 1;
            if (last_tok == m.hp.eos)
                r.finish = "stop";
            else if (max_new <= 1 || n + win_t > s.n_ctx)
                r.finish = "length";
            else if (stop())
                r.finish = "cancel";
            else
            {
                sm.active = true;
                sm.last_tok = last_tok;
                sm.pos = n;
                sm.generated = 1;
                sm.max_new = max_new;
                sm.sp = sp;
                sm.decode_t0 = t1;
                out.cont = true;
            }
            return out;
        }

        template <class bt_fn, class bdone_fn>
        fn step_batch(std::atomic<bool> *slot_stop, bt_fn emit_bt,
                      bdone_fn emit_bdone) -> bool
        {
            bool emitted = false;
            for (int k = 0; k < s.batch_slots; ++k)
                if (slots[k].active && slot_stop[k].exchange(false))
                {
                    slots[k].active = false;
                    emit_bdone(k, slots[k].generated, "cancel",
                               1e3 * seconds(slots[k].decode_t0, steady::now()));
                    emitted = true;
                }
            int active[logit_rows];
            int n_act = 0;
            for (int k = 0; k < s.batch_slots; ++k)
                if (slots[k].active)
                    active[n_act++] = k;
            if (n_act == 0)
                return emitted;
            const int win_t = spec + 1;
            for (int b = 0; b < n_act; ++b)
            {
                const int sid = active[b];
                slot_meta &sm = slots[sid];
                const int cnt =
                    step_slot(sid, sm.max_new, sm.generated, sm.pos, sm.sp, sm.held);
                const volatile i32 *ev = s.emitted;
                sm.held.push_back(sm.last_tok);
                for (int i = 0; i < cnt - 1; ++i)
                    sm.held.push_back((i32)ev[1 + i]);
                for (int i = 0; i < cnt; ++i)
                {
                    const i32 tk = (i32)ev[1 + i];
                    sm.last_tok = tk;
                    ++sm.generated;
                    emit_bt(sid, tk);
                }
                sm.pos += cnt;
                const char *fin = nullptr;
                if (sm.last_tok == m.hp.eos)
                    fin = "stop";
                else if (sm.generated >= sm.max_new || sm.pos + win_t > s.n_ctx)
                    fin = "length";
                else if (slot_stop[sid].exchange(false))
                    fin = "cancel";
                if (fin)
                {
                    sm.active = false;
                    emit_bdone(sid, sm.generated, fin,
                               1e3 * seconds(sm.decode_t0, steady::now()));
                }
            }
            return true;
        }

        template <class emit_fn, class stop_fn, class progress_fn, class resume_fn>
        fn generate(const std::vector<i32> &prompt, int max_new, const sampling &sp,
                    emit_fn emit, stop_fn stop, progress_fn progress,
                    resume_fn on_resume) -> result
        {
            admit_result adm = admit_slot(0, prompt, max_new, sp, emit, stop,
                                          progress, on_resume, [] {});
            result r = std::move(adm.r);
            if (!adm.cont)
                return r;
            slot_meta &sm = slots[0];
            sm.active = false;
            const auto t1 = sm.decode_t0;
            const int win_t = spec + 1;
            while (true)
            {
                if (sm.last_tok == m.hp.eos)
                {
                    r.finish = "stop";
                    break;
                }
                if ((int)r.tokens.size() >= max_new || sm.pos + win_t > s.n_ctx)
                    break;
                if (stop())
                {
                    r.finish = "cancel";
                    break;
                }
                const int cnt = step_slot(0, max_new, (int)r.tokens.size(), sm.pos,
                                          sp, sm.held);
                const volatile i32 *ev = s.emitted;
                ++r.steps;
                r.drafts_offered += spec;
                r.drafts_accepted += (long long)cnt - 1;
                sm.held.push_back(sm.last_tok);
                for (int i = 0; i < cnt - 1; ++i)
                    sm.held.push_back((i32)ev[1 + i]);
                for (int i = 0; i < cnt; ++i)
                {
                    const i32 tk = (i32)ev[1 + i];
                    r.tokens.push_back(tk);
                    emit(tk);
                    sm.last_tok = tk;
                }
                sm.pos += cnt;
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
        std::atomic<bool> slot_stop[logit_rows];
        for (int k = 0; k < logit_rows; ++k)
            slot_stop[k] = false;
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
                    if (line.rfind("BSTOP ", 0) == 0)
                    {
                        const int b = std::atoi(line.c_str() + 6);
                        if (b >= 0 && b < logit_rows)
                            slot_stop[b] = true;
                        cv.notify_one();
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
        std::printf("INFO engine=litor-qwen35 context=%d expert_slots=0 "
                    "vram_free_mib=%zu vram_elastic=0 "
                    "conversation_cache_mib=%zu conversation_cache_slots=%d",
                    n_ctx, free_b >> 20, e.park_budget >> 20,
                    e.park_budget ? e.park_slots : 0);
        if (e.s.batch_slots > 1)
            std::printf(" batch_slots=%d slot_cache=1", e.s.batch_slots);
        std::printf("\nREADY %d stop\n", n_ctx);
        std::fflush(stdout);

        auto emit_bt = [](int slot, i32 tok)
        {
            std::printf("BT %d %d\n", slot, tok);
        };
        auto emit_bdone = [](int slot, int gen, const char *fin, double ms)
        {
            std::printf("BDONE %d %d %s %.0f\n", slot, gen, fin, ms);
        };
        auto step_active = [&]
        {
            if (e.step_batch(slot_stop, emit_bt, emit_bdone))
                std::fflush(stdout);
        };

        for (;;)
        {
            std::string line;
            {
                std::unique_lock<std::mutex> lock(mu);
                if (e.active_count() > 0)
                {
                    if (!lines.empty())
                    {
                        line = std::move(lines.front());
                        lines.pop_front();
                    }
                    else if (eof)
                    {
                        return 0;
                    }
                }
                else
                {
                    cv.wait(lock, [&]
                            { return !lines.empty() || eof; });
                    if (lines.empty())
                        return 0;
                    line = std::move(lines.front());
                    lines.pop_front();
                }
            }
            if (line.empty())
            {
                step_active();
                continue;
            }
            if (line == "QUIT")
                return 0;
            if (line.rfind("BCO ", 0) == 0)
            {
                const int b = std::atoi(line.c_str() + 4);
                std::printf("BCOK %d\n", b);
                std::fflush(stdout);
                continue;
            }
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
            else if (line.rfind("BGEN ", 0) == 0)
            {
                int slot = -1, max_new = 0;
                sampling sp;
                std::vector<i32> ids;
                std::string err;
                if (!parse_gen(line, max_new, sp, ids, err, nullptr, &slot) ||
                    (int)ids.size() + 1 > n_ctx)
                    std::printf("ERR %s\n",
                                err.empty() ? "BGEN: the prompt does not fit the context"
                                            : err.c_str());
                else if (slot < 0 || slot >= e.s.batch_slots)
                    std::printf("ERR BGEN: slot %d is out of range\n", slot);
                else if (e.slots[slot].active)
                    std::printf("ERR BGEN: slot %d is busy\n", slot);
                else if (std::any_of(ids.begin(), ids.end(), [&](i32 id)
                                     { return id < 0 || id >= e.m.hp.n_vocab; }))
                    std::printf("ERR BGEN: a token id is outside the vocabulary\n");
                else
                {
                    stop = false;
                    slot_stop[slot] = false;
                    const auto adm = e.admit_slot(
                        slot, ids, max_new, sp,
                        [](i32 t)
                        {
                            std::printf("T %d\n", t);
                            std::fflush(stdout);
                        },
                        [&]
                        { return stop.load() || slot_stop[slot].load(); },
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
                        },
                        step_active);
                    const auto &r = adm.r;
                    std::printf("DONE %zu %zu %.0f %.0f %s 0 0 %d 0 0 0 0 0 %d\n",
                                r.tokens.size(), ids.size(), r.prompt_ms,
                                r.decode_ms, r.finish, r.reused, r.prompt_read);
                    std::printf("BADM %d %d\n", slot, adm.cont ? 1 : 0);
                }
            }
            else
                std::printf("ERR litor-qwen35 does not run '%s'\n",
                            line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
        }
    }

    il fn run(const GgufFile &file, const options &o) -> int
    {
        const auto t0 = steady::now();
        model m = load_model(file, o.n_ctx, o.kv_mode, o.batch_slots);
        const int spec =
            o.spec >= 0 ? (m.mtp.on ? o.spec : 0) : (m.mtp.on ? 4 : 0);
        state s = make_state(m, o.n_ctx, o.kv_mode, o.batch_slots);
        cudaStream_t stream = nullptr;
        cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                "cudaStreamCreate");
        prefill_buf pf = make_prefill(m, o.prefill, s.n_ctx, stream);
        const bool prof_on = std::getenv("LITOR_Q35_PROF") != nullptr;
        g_q35_prof.init(prof_on);
        const bool use_graphs = !o.no_graph && !std::getenv("LITOR_Q35_NOGRAPH") && !prof_on;
        engine e(m, s, &pf, spec, use_graphs, stream);
        e.park_budget = (size_t)o.conv_mib << 20;
        e.park_slots = o.conv_slots;

        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        FILE *info_out = o.serve ? stderr : stdout;
        std::fprintf(
            info_out,
            "loaded %s (qwen35%s+t128): %d layers, vocab %d (draft %d), mtp=%d "
            "spec=%d kv=%s slots=%d, weights %.2f GB, state %.2f GB (ctx %d), prefill %.2f "
            "GB (chunk %d), %.1f s; %.0f MiB free\n",
            o.model.c_str(), m.embd_inv_hadamard ? "+hadamard" : "", m.hp.n_layer,
            m.hp.n_vocab, m.mtp.draft_ids ? m.mtp.draft_head.n_out : m.hp.n_vocab,
            (int)m.mtp.on, spec,
            s.kv_mode == 2 ? "q4" : (s.kv_mode == 1 ? "q8" : "f16"),
            s.batch_slots,
            m.vram_bytes / 1e9, s.vram_bytes / 1e9, s.n_ctx, pf.vram_bytes / 1e9,
            pf.n, seconds(t0, steady::now()), free_b / 1048576.0);
        std::fflush(info_out);

        if (o.serve)
            return serve_loop(e, s.n_ctx);

        if (o.tokens.empty())
            throw std::runtime_error("qwen35: pass --serve or --tokens");
        sampling sp;
        sp.temperature = 0.0f;
        std::vector<i32> out;
        const auto r = e.generate(
            o.tokens, std::max(1, o.n_predict), sp,
            [&](i32 t)
            { out.push_back(t); }, []
            { return false; },
            [](int, int, double) {}, [](int) {});
        const double pp_tps = r.prompt_read / std::max(r.prompt_ms, 0.1) * 1e3;
        const double dec_tok = out.size() > 1 ? (double)(out.size() - 1) : 1.0;
        const double dec_tps = dec_tok / std::max(r.decode_ms, 0.1) * 1e3;
        const double avg_acc =
            r.steps > 0 ? (double)(out.size() - 1) / (double)r.steps : 1.0;
        std::printf(
            "prompt %d tok in %.1f ms (%.1f tok/s), decode %zu tok in %.1f ms "
            "(%.1f tok/s, %d steps, %.2f tok/step, %lld/%lld drafts accepted)\n",
            r.prompt_read, r.prompt_ms, pp_tps, out.size(), r.decode_ms, dec_tps,
            r.steps, avg_acc, r.drafts_accepted, r.drafts_offered);
        std::printf("generated:");
        for (i32 t : out)
            std::printf(" %d", t);
        std::printf("\n");
        g_q35_prof.print_pf(r.prompt_read);
        g_q35_prof.print_dec(r.steps);
        return 0;
    }

}
