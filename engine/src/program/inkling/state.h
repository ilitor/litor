#pragma once

#include "model.h"

namespace
{

    struct residents_t
    {
        ink_expert_layer dev;
        const experts_t *gu = nullptr, *down = nullptr;
        u8 *arena = nullptr, *staged = nullptr;

        const u8 *staged_dev = nullptr;

        i64 *slot = nullptr, *slot_host = nullptr;
        int turn = 0;

        size_t stride = 0;

        size_t raw_down_at = 0, raw_stride = 0;

        u8 *raw = nullptr;
        int cap = 0;

        bool full = false;
        std::vector<i32> slot_of;
        std::vector<i32> held;
        std::vector<u64> used;
        std::vector<float> heat;
        std::vector<u8> seen;
        std::vector<int> scratch;

        std::vector<u8> lent;

        elastic_t map;

        int lent_slot[2][ink_spares] = {};

        ink_spares_t *spares = nullptr;

        bool q8_as_nvfp4_gu = false, q8_as_nvfp4_d = false;
        u64 uploads = 0, picks = 0, cold = 0;

        fn address(int e) const -> i64
        {
            if (slot_of[e] >= 0)
                return (i64)(uintptr_t)(arena + (size_t)slot_of[e] * stride);
            return staged_dev ? (i64)(uintptr_t)(staged_dev + (size_t)e * stride)
                              : -1;
        }

        fn send_slots(cudaStream_t stream) -> void
        {
            turn = (turn + 1) % slot_turns;
            i64 *table = slot_host + (size_t)turn * slot_of.size();
            for (size_t e = 0; e < slot_of.size(); ++e)
                table[e] = address((int)e);
            cuda_ok(cudaMemcpyAsync(slot, table, slot_of.size() * sizeof(i64),
                                    cudaMemcpyHostToDevice, stream),
                    "slots");
        }

        fn stage_from_vram() -> bool
        {
            void *host = nullptr, *seen = nullptr;
            const size_t n_expert = slot_of.size();
            if (!g_in_place || !full || cudaHostAlloc(&host, stride * n_expert, cudaHostAllocMapped) != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
            if (cudaHostGetDevicePointer(&seen, host, 0) != cudaSuccess)
            {
                cudaGetLastError();
                cudaFreeHost(host);
                return false;
            }
            staged = static_cast<u8 *>(host);
            for (size_t e = 0; e < n_expert; ++e)
                cuda_ok(cudaMemcpy(staged + e * stride,
                                   arena + (size_t)slot_of[e] * stride, stride,
                                   cudaMemcpyDeviceToHost),
                        "stage an expert");
            staged_dev = static_cast<const u8 *>(seen);
            return true;
        }

        fn give(int floor, cudaStream_t stream) -> size_t
        {
            if (!map.base || map.mapped <= map.chunk)
                return 0;
            const int keep =
                (int)std::min<size_t>(cap, (map.mapped - map.chunk) / stride);
            if (keep < floor || (!staged_dev && !stage_from_vram()))
                return 0;
            bool moved = false;
            for (int at = keep; at < cap; ++at)
            {
                const int e = held[at];
                if (e < 0)
                    continue;
                int dst = -1;
                for (int k = 0; k < keep; ++k)
                    if (held[k] < 0 || (heat[held[k]] < heat[e] && (dst < 0 || (held[dst] >= 0 && heat[held[k]] < heat[held[dst]]))))
                        dst = k;
                if (dst >= 0)
                {
                    if (held[dst] >= 0)
                        slot_of[held[dst]] = -1;
                    cuda_ok(cudaMemcpyAsync(arena + (size_t)dst * stride,
                                            arena + (size_t)at * stride, stride,
                                            cudaMemcpyDeviceToDevice, stream),
                            "keep hot expert");
                    held[dst] = e;
                    slot_of[e] = dst;
                    held[at] = -1;
                    moved = true;
                }
                else
                {
                    slot_of[e] = -1;
                }
            }
            if (moved)
                cuda_ok(cudaStreamSynchronize(stream), "keep hot expert");
            cap = keep;
            held.resize(cap);
            used.resize(cap);
            lent.resize(cap);
            full = false;
            map.resize(map.mapped - map.chunk);
            return map.chunk;
        }

        fn take() -> size_t
        {
            const int most = (int)slot_of.size();
            if (!map.base || full || cap >= most || map.mapped >= map.reserved)
                return 0;
            const size_t before = map.mapped;
            if (!map.resize(map.mapped + map.chunk))
                return 0;
            cap = (int)std::min<size_t>(most, map.mapped / stride);
            held.resize(cap, -1);
            used.resize(cap, 0);
            lent.resize(cap, 0);
            return map.mapped - before;
        }

        fn lend(int turn, ink_spares_t &out) -> void
        {
            static const float pull_margin = []
            {
                const char *p = std::getenv("LITOR_INK_PULL");
                if (p && *p == '0')
                    return -1.0f;
                const char *v = std::getenv("LITOR_INK_PULL_MARGIN");
                return v ? (float)std::atof(v) : 0.5f;
            }();
            scratch.clear();
            for (int i = 0; i < cap; ++i)
                if (!lent[i])
                    scratch.push_back(i);
            const int count =
                pull_margin < 0.0f ? 0 : std::min(ink_spares, (int)scratch.size());
            auto warmth = [&](int at)
            { return held[at] < 0 ? -1.0f : heat[held[at]]; };
            std::partial_sort(scratch.begin(), scratch.begin() + count,
                              scratch.end(),
                              [&](int a, int b)
                              { return warmth(a) < warmth(b); });
            for (int k = 0; k < count; ++k)
            {
                const int at = scratch[k];
                out.dst[k] = (i64)(uintptr_t)(arena + (size_t)at * stride);
                out.victim[k] = held[at];
                lent_slot[turn][k] = at;
                lent[at] |= (u8)(1 << turn);
            }
            out.count = count;
            out.used = 0;
            out.arena = (u64)(uintptr_t)arena;
            out.arena_bytes = (u64)cap * stride;
            out.allow[0] = out.allow[1] = out.allow[2] = out.allow[3] = 0;
            if (count > 0)
            {
                const float min_h = warmth(scratch[0]);
                const int ne = std::min(256, (int)heat.size());
                for (int e = 0; e < ne; ++e)
                    if (min_h < 0.0f || heat[e] > min_h + pull_margin)
                        out.allow[e >> 6] |= 1ULL << (e & 63);
            }
        }

        fn took(int turn, const i32 *pulls, int count) -> void
        {
            for (int i = 0; i < count; ++i)
            {
                const int e = pulls[i] & 0xffff,
                          at = lent_slot[turn][pulls[i] >> 16];
                if (held[at] >= 0)
                    slot_of[held[at]] = -1;
                held[at] = e;
                slot_of[e] = at;
                ++uploads;
            }
        }
        fn returned(int turn) -> void
        {
            for (u8 &b : lent)
                b &= (u8) ~(1 << turn);
        }
        fn warm(const i32 *ids, size_t n, int n_tok = 1) -> void
        {
            const float d =
                n_tok > 1 ? std::pow(heat_decay, (float)n_tok) : heat_decay;
            const float add =
                n_tok > 1 ? (1.0f - d) / ((1.0f - heat_decay) * (float)n_tok)
                          : 1.0f;
            for (float &h : heat)
                h *= d;
            for (size_t i = 0; i < n; ++i)
                heat[ids[i]] += add;
        }

        fn tally(const i32 *ids, size_t n) -> void
        {
            seen.assign(slot_of.size(), 0);
            for (size_t i = 0; i < n; ++i)
            {
                if (seen[ids[i]])
                    continue;
                seen[ids[i]] = 1;
                ++picks;
                cold += slot_of[ids[i]] < 0;
            }
        }

        fn note(const i32 *ids, size_t n, float margin, cudaStream_t stream,
                int n_tok = 1) -> void
        {
            warm(ids, n, n_tok);
            const u64 before = uploads;
            seen.assign(slot_of.size(), 0);
            for (size_t i = 0; i < n; ++i)
            {
                const i32 e = ids[i];
                if (slot_of[e] >= 0 || seen[e])
                    continue;
                seen[e] = 1;
                int at = 0;
                for (int k = 1; k < cap && held[at] >= 0; ++k)
                    if (held[k] < 0 || heat[held[k]] < heat[held[at]])
                        at = k;
                if (held[at] >= 0)
                {
                    if (heat[e] < heat[held[at]] + margin)
                        continue;
                    slot_of[held[at]] = -1;
                }
                cuda_ok(cudaMemcpyAsync(arena + (size_t)at * stride,
                                        staged + (size_t)e * stride, stride,
                                        cudaMemcpyHostToDevice, stream),
                        "upload an expert");
                held[at] = e;
                slot_of[e] = at;
                ++uploads;
            }
            if (uploads != before)
                send_slots(stream);
        }

        fn ensure(const std::vector<i32> &picked, u64 clock, cudaStream_t stream)
            -> void
        {
            if ((int)picked.size() > cap)
                throw std::runtime_error(
                    "the expert cache is smaller than one pass's picks");
            picks += picked.size();
            for (float &h : heat)
                h *= heat_decay;
            for (i32 e : picked)
            {
                heat[e] += 1.0f;
                if (slot_of[e] >= 0)
                    used[slot_of[e]] = clock;
            }
            const u64 before = uploads;
            for (i32 e : picked)
            {
                if (slot_of[e] >= 0)
                    continue;

                int at = -1;
                for (int i = 0; i < cap && (at < 0 || held[at] >= 0); ++i)
                    if (used[i] != clock && (at < 0 || held[i] < 0 || heat[held[i]] < heat[held[at]]))
                        at = i;
                if (held[at] >= 0)
                    slot_of[held[at]] = -1;
                u8 *dst = arena + (size_t)at * stride;
                auto bring = [&](u8 *to, const u8 *from, size_t bytes)
                {
                    cuda_ok(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice,
                                            stream),
                            "upload an expert");
                };
                if (staged)
                {
                    bring(dst, staged + (size_t)e * stride, stride);
                }
                else
                {
                    bring(raw, gu->data + (size_t)e * gu->bytes, gu->bytes);
                    bring(raw + raw_down_at, down->data + (size_t)e * down->bytes,
                          down->bytes);

                    if (q8_as_nvfp4_gu)
                        ink_expert_repack_q8_nvfp4(raw, dst, gu->n_in, gu->n_out,
                                                   true, 256.0f, stream);
                    else
                        ink_expert_repack(gu->type, raw, dst, gu->n_in, gu->n_out,
                                          true, stream);
                    if (q8_as_nvfp4_d)
                        ink_expert_repack_q8_nvfp4(raw + raw_down_at,
                                                   dst + dev.down_at, down->n_in,
                                                   down->n_out, false, 256.0f,
                                                   stream);
                    else
                        ink_expert_repack(down->type, raw + raw_down_at,
                                          dst + dev.down_at, down->n_in,
                                          down->n_out, false, stream);
                }
                held[at] = e;
                slot_of[e] = at;
                used[at] = clock;
                ++uploads;
            }
            if (uploads != before)
                send_slots(stream);
        }
    };

    struct visit
    {
        float *hist_k = nullptr, *hist_v = nullptr, *hist_attn = nullptr,
              *hist_ffn = nullptr;
        u8 *k_cache = nullptr, *v_cache = nullptr;
        u8 *k_pool = nullptr;
        int ring = 0;

        elastic_t k_map, v_map;
    };

    struct slot_state
    {
        std::vector<visit> visits;
        int kv_rows = 0;
    };

    struct state_t
    {
        int n_ctx = 0;

        bool elastic = false;

        int kv_rows = 0;
        std::vector<visit> visits;

        int batch_slots = 1;
        int active_slot = 0;
        std::vector<slot_state> slot_kv;
        const int *batch_ids = nullptr;
        u64 graph_epoch = 0, batch_graph_epoch = 0;

        std::vector<float *> blocks, bank;

        float *x, *a, *prelude, *bank_last, *mixed, *msg, *inp[3], *nrm[3], *h_rank;

        float *msg_pass = nullptr;
        float *q, *k, *v, *r, *g, *sink, *k_taps, *v_taps, *att, *tau,
        *attn_scratch;
        float *f = nullptr, *route = nullptr, *moe = nullptr, *moe_ref = nullptr,
              *gu = nullptr, *ff = nullptr, *d = nullptr, *w_gu = nullptr,
              *w_d = nullptr, *h = nullptr, *logits = nullptr;
        float *proxy_logits = nullptr;
        int *head_aux = nullptr;

        float *conv_tmp;

        std::vector<residents_t> residents;

        float *gu_all = nullptr;

        i32 *order = nullptr, *lead = nullptr;

        i32 *bounds = nullptr;

        void *x16 = nullptr, *act16 = nullptr;

        void *w16 = nullptr, *in16 = nullptr;

        void *mmq_x = nullptr;
        size_t mmq_x_bytes = 0;

        void *fq = nullptr, *actq = nullptr;
        i32 *miss = nullptr;
        u16 *attn_lg16 = nullptr;

        unsigned *done = nullptr;

        unsigned *front_bar = nullptr;

        u8 *expert_raw = nullptr;
        u64 clock = 0;

        std::vector<double> check_worst;

        u8 *raw = nullptr;
        size_t raw_half = 0;
        DenseAct act;

        void *xq;

        void *xq_in[3] = {};

        i32 *tokens, *pos, *ids;
        float *weights;

        i32 *tokens_dev, *pos_dev, *ids_dev;

        i32 *ids_all = nullptr;

        i32 *pull_log = nullptr;
        i64 *pull_work = nullptr;

        ink_spares_t *spares_dev = nullptr, *spares_host = nullptr;
        int spares_turn = 0;

        i32 *log_host[2] = {};
        cudaEvent_t logged[2];

        int log_n_tok[2] = {0, 0};
        int log_turn = 0;

        bool in_place = false;
        struct rows_t
        {
            int at, count;
            size_t row;
        };

        std::vector<rows_t> inject;

        const float *img_rows = nullptr;
        float *weights_dev;

        i32 *pick_dev, *pick_host;
        cudaEvent_t picked[2];

        cudaStream_t side;
        cudaEvent_t fork, join;
        size_t vram_bytes = 0, vram_limit = 0, vram_base_limit = 0;
    };

    fn kv_q4_on(const hparams &hp) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_KV_Q4");
            return v && *v == '1';
        }();
        return on && hp.head_dim == 128;
    }

    fn swa_kv_q4_on(const hparams &hp) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_SWA_Q4");
            return v && *v == '1';
        }();
        return on && kv_q4_on(hp);
    }

    fn kv_q4_pool_on(const hparams &hp) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_Q4_POOL");
            return v && *v == '1';
        }();
        return on && kv_q4_on(hp);
    }

    fn kv_q8t_on(const hparams &hp) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_KV_Q8T");
            return !(v && *v == '0');
        }();
        return on && hp.head_dim == 128;
    }

    fn full_kv_row_bytes(const hparams &hp) -> size_t
    {
        return kv_q4_on(hp) ? ink_kv_row_bytes_q4(hp.n_head_kv, hp.head_dim)
                            : ink_kv_row_bytes(hp.n_head_kv, hp.head_dim);
    }

    fn full_kv_bytes(const hparams &hp, int rows) -> size_t
    {
        const bool tiled = kv_q4_on(hp) || kv_q8t_on(hp);
        const size_t n = tiled ? ((size_t)(rows + 31) & ~size_t(31))
                               : (size_t)rows;
        return n * full_kv_row_bytes(hp);
    }

    fn kv_map(const model_t &m, state_t &s, int rows) -> bool
    {
        const size_t kv_row = full_kv_row_bytes(m.hp);
        const size_t need = full_kv_bytes(m.hp, rows);
        bool fits = true;
        size_t least = SIZE_MAX;
        for (visit &v : s.visits)
            for (elastic_t *e : {&v.k_map, &v.v_map})
            {
                if (!e->base)
                    continue;
                const size_t before = e->mapped;
                fits = fits && e->resize(need);
                if (e->mapped > before)
                {
                    s.vram_bytes += e->mapped - before;
                    cuda_ok(cudaMemset(e->base + before, 0, e->mapped - before),
                            "cudaMemset");
                }
                else if (before > e->mapped)
                {
                    const size_t freed = before - e->mapped;
                    s.vram_bytes = s.vram_bytes > freed ? s.vram_bytes - freed : 0;
                }
                least = std::min(least, e->mapped);
            }
        if (least != SIZE_MAX)
        {
            const bool tiled = kv_q4_on(m.hp) || kv_q8t_on(m.hp);
            s.kv_rows = (int)std::min<size_t>(
                s.n_ctx, tiled ? ((least / kv_row) & ~size_t(31))
                               : (least / kv_row));
        }
        return fits;
    }

    fn ensure_ref_buffers(const model_t &m, state_t &s) -> void
    {
        if (s.raw)
            return;
        const hparams &hp = m.hp;
        const size_t win = g_window, n = hp.n_embd;
        s.moe_ref = device_zeros<float>(win * n);
        s.gu = device_zeros<float>(2 * (size_t)hp.n_ff);
        s.ff = device_zeros<float>((size_t)hp.n_ff);
        s.d = device_zeros<float>(n);
        s.w_gu = device_zeros<float>(2 * (size_t)hp.n_ff * n);
        s.w_d = device_zeros<float>((size_t)hp.n_ff * n);
        size_t raw = 0;
        for (const layer_t &lay : m.layers)
            raw = std::max({raw, lay.gate_up.bytes, lay.down.bytes});
        s.raw = device_zeros<u8>(2 * raw);
        s.raw_half = raw;
    }

    fn select_slot(state_t &s, int slot) -> void
    {
        if (slot == s.active_slot || s.slot_kv.empty())
            return;
        std::swap(s.visits, s.slot_kv[s.active_slot].visits);
        std::swap(s.kv_rows, s.slot_kv[s.active_slot].kv_rows);
        std::swap(s.visits, s.slot_kv[slot].visits);
        std::swap(s.kv_rows, s.slot_kv[slot].kv_rows);
        s.active_slot = slot;
    }

    fn swap_slot_kv(state_t &s, int a, int b) -> void
    {
        if (a == b || s.slot_kv.empty())
            return;
        if (a == s.active_slot)
        {
            std::swap(s.visits, s.slot_kv[b].visits);
            std::swap(s.kv_rows, s.slot_kv[b].kv_rows);
        }
        else if (b == s.active_slot)
        {
            std::swap(s.visits, s.slot_kv[a].visits);
            std::swap(s.kv_rows, s.slot_kv[a].kv_rows);
        }
        else
        {
            std::swap(s.slot_kv[a], s.slot_kv[b]);
        }
        ++s.batch_graph_epoch;
    }

    fn visit_of(state_t &s, int slot, int layer_i) -> visit &
    {
        return slot == s.active_slot ? s.visits[layer_i]
                                     : s.slot_kv[slot].visits[layer_i];
    }

    fn kv_rows_of(const state_t &s, int slot) -> int
    {
        return slot == s.active_slot ? s.kv_rows : s.slot_kv[slot].kv_rows;
    }

    fn make_state(const model_t &m, int n_ctx, int batch_slots = 1) -> state_t
    {
        const hparams &hp = m.hp;
        const size_t win = g_window, n = hp.n_embd, qdim = hp.q_dim(),
                     kvdim = hp.kv_dim();

        const int widest = std::max(hp.n_embd, hp.q_dim());
        state_t s;
        s.n_ctx = n_ctx;
        const char *elastic = std::getenv("LITOR_INK_ELASTIC");
        s.elastic =
            g_in_place && elastic_t::supported() && (elastic ? *elastic != '0' : n_ctx > elastic_ctx || g_force_elastic);
        s.kv_rows = n_ctx;
        size_t bytes_extra = 0, floats = 0;
        auto take = [&](float **f, size_t count)
        {
            *f = device_zeros<float>(count);
            floats += count;
        };
        auto align256 = [](size_t b) -> size_t
        { return (b + 255u) & ~size_t(255); };
        for (float **f : {&s.x, &s.a, &s.prelude, &s.bank_last})
            take(f, win * n);
        for (float **f : {&s.nrm[0], &s.nrm[1], &s.nrm[2]})
            take(f, win * n);

        s.moe = s.a;
        s.h = s.a;
        s.f = s.nrm[0];
        take(&s.msg, 4 * win * n);
        take(&s.msg_pass, (size_t)std::max(hp.n_core(), 1) * 4 * n);
        take(&s.h_rank, ink_max_controls * win * std::max(hp.rank, 1));
        take(&s.sink, win * hp.n_head);
        for (float **f : {&s.k_taps, &s.v_taps})
            take(f, win * hp.n_conv * hp.n_head_kv);
        take(&s.tau, win);
        take(&s.attn_scratch,
             ink_attn_scratch_floats(attn_tokens, hp.n_head, hp.head_dim));
        if (kv_q4_on(hp) || kv_q8t_on(hp))
        {
            const int lg_ctx = std::min(std::max(n_ctx, hp.n_swa), 262144);
            const size_t lg_n = (size_t)hp.n_head * ((size_t)(lg_ctx + 31) & ~size_t(31));
            s.attn_lg16 = device_zeros<u16>(lg_n);
            bytes_extra += lg_n * sizeof(u16);
        }
        take(&s.route, win * hp.n_expert);
        take(&s.logits, logit_rows * (size_t)hp.n_vocab_padded);
        if (m.head_proxy)
        {
            take(&s.proxy_logits, (size_t)hp.n_vocab_padded);
            s.head_aux = device_zeros<int>((size_t)ink_head_aux_ints());
        }
        const int n_blocks = (hp.n_layer + hp.block - 1) / hp.block;
        const int n_bank_buf = std::max(1, hp.n_core() / hp.block);
        s.blocks.resize(n_blocks);
        s.bank.resize(n_bank_buf);
        for (float *&b : s.blocks)
            take(&b, win * n);
        for (float *&b : s.bank)
            take(&b, win * n);
        if (m.has_dense)
            s.act = dense_act_view(
                device_zeros<u8>(dense_act_bytes(widest, (int)win)), widest,
                (int)win);
        s.xq = device_zeros<u8>(native_q8_1_bytes(widest, 1) * win);
        for (void *&b : s.xq_in)
            b = device_zeros<u8>(native_q8_1_bytes(hp.n_embd, 1) * win);
        s.tokens = pinned<i32>(win);
        s.pos = pinned<i32>(win);
        s.ids = pinned<i32>(win * hp.n_used);
        s.weights = pinned<float>(win * hp.n_used);
        s.tokens_dev = device_zeros<i32>(win);
        s.pos_dev = device_zeros<i32>(win);
        s.pull_log =
            device_zeros<i32>((size_t)hp.n_visit * (pull_row + win * hp.n_used));
        s.ids_all = s.pull_log + (size_t)hp.n_visit * pull_row;
        s.ids_dev = s.ids_all;
        s.pull_work = device_zeros<i64>(1 + 2 * ink_spares);
        s.spares_dev = device_zeros<ink_spares_t>(hp.n_layer);
        s.spares_host = pinned<ink_spares_t>((size_t)slot_turns * hp.n_layer);
        for (int i = 0; i < 2; ++i)
        {
            s.log_host[i] = pinned<i32>((size_t)hp.n_visit * (pull_row + log_tokens * hp.n_used));
            cuda_ok(cudaEventCreateWithFlags(&s.logged[i], cudaEventDisableTiming),
                    "cudaEventCreate");
        }
        s.weights_dev = device_zeros<float>(win * hp.n_used);
        s.pick_dev = device_zeros<i32>(logit_rows);
        s.pick_host = pinned<i32>(logit_rows);
        for (cudaEvent_t &e : s.picked)
            cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
                    "cudaEventCreate");
        int least = 0, greatest = 0;
        cuda_ok(cudaDeviceGetStreamPriorityRange(&least, &greatest),
                "cudaDeviceGetStreamPriorityRange");
        cuda_ok(cudaStreamCreateWithPriority(&s.side, cudaStreamNonBlocking, least),
                "cudaStreamCreate");
        for (cudaEvent_t *e : {&s.fork, &s.join})
            cuda_ok(cudaEventCreateWithFlags(e, cudaEventDisableTiming),
                    "cudaEventCreate");

        const size_t b_row = align256(win * n * sizeof(float));
        const size_t phase_a = align256(3 * win * n * sizeof(float)) + 3 * b_row;
        size_t most_w16 = 0;
        if (g_mma)
            for (const layer_t &lay : m.layers)
                for (const mat_t *w :
                     {&lay.wq, &lay.wk, &lay.wv, &lay.wo, &lay.gate, &lay.rel})
                    most_w16 = std::max(most_w16, (size_t)w->n_in * w->n_out);
        const size_t b_q = align256(win * std::max(qdim, n) * sizeof(float));
        const size_t b_qg = align256(win * qdim * sizeof(float));
        const size_t b_kv = align256(win * kvdim * sizeof(float));
        const size_t b_r = align256(win * hp.n_rel * hp.n_head * sizeof(float));
        const size_t b_w16 = g_mma ? align256(most_w16 * sizeof(u16)) : 0;
        const size_t b_in16 = g_mma ? align256(win * widest * sizeof(u16)) : 0;
        const size_t phase_b = b_q + 2 * b_qg + 2 * b_kv + b_r + b_w16 + b_in16;
        const size_t phase_c =
            align256(win * hp.n_used * std::max(2 * hp.n_ff, hp.n_embd) * sizeof(float));
        const size_t pool1_bytes = std::max({phase_a, phase_b, phase_c});
        u8 *pool1 = device_zeros<u8>(pool1_bytes);
        bytes_extra += pool1_bytes;

        s.mixed = reinterpret_cast<float *>(pool1);
        const size_t off_inp = align256(3 * win * n * sizeof(float));
        s.inp[0] = reinterpret_cast<float *>(pool1 + off_inp);
        s.inp[1] = reinterpret_cast<float *>(pool1 + off_inp + b_row);
        s.inp[2] = reinterpret_cast<float *>(pool1 + off_inp + 2 * b_row);

        size_t off = 0;
        s.q = reinterpret_cast<float *>(pool1 + off);
        s.conv_tmp = s.q;
        off += b_q;
        s.g = reinterpret_cast<float *>(pool1 + off);
        off += b_qg;
        s.att = reinterpret_cast<float *>(pool1 + off);
        off += b_qg;
        s.k = reinterpret_cast<float *>(pool1 + off);
        off += b_kv;
        s.v = reinterpret_cast<float *>(pool1 + off);
        off += b_kv;
        s.r = reinterpret_cast<float *>(pool1 + off);
        off += b_r;
        if (g_mma)
        {
            s.w16 = pool1 + off;
            off += b_w16;
            s.in16 = pool1 + off;
        }

        s.gu_all = reinterpret_cast<float *>(pool1);
        s.order = device_zeros<i32>(win * hp.n_used);
        s.lead = device_zeros<i32>(win * hp.n_used);

        const size_t b_actq =
            align256(ink_q8_1_bytes(hp.n_ff, (int)win * hp.n_used));
        const size_t b_mmq =
            g_mma ? align256(std::max(
                        ink_mmq_scratch((int)win * hp.n_used,
                                        std::max(hp.n_embd, hp.n_ff)),
                        ink_mmq_scratch((int)win, widest)))
                  : 0;
        const bool need_wmma = g_mma && ink_device_cc() >= 70;
        const size_t b_x16 = need_wmma ? align256(win * n * sizeof(u16)) : 0;
        const size_t b_act16 =
            need_wmma ? align256(win * hp.n_used * hp.n_ff * sizeof(u16)) : 0;
        const size_t pool2_bytes = std::max(b_mmq + b_actq, b_x16 + b_act16);
        u8 *pool2 = device_zeros<u8>(pool2_bytes);
        bytes_extra += pool2_bytes;
        if (g_mma)
        {
            s.bounds = device_zeros<i32>(2 * (hp.n_expert + 1));
            s.mmq_x = pool2;
            s.mmq_x_bytes = pool2_bytes;
            s.actq = pool2 + b_mmq;
            if (need_wmma)
            {
                s.x16 = pool2;
                s.act16 = pool2 + b_x16;
            }
        }
        else
        {
            s.actq = pool2;
        }
        s.fq = device_zeros<u8>(ink_q8_1_bytes(hp.n_embd, (int)win));
        s.miss = device_zeros<i32>(1);
        s.done = device_zeros<unsigned>(1 + hp.n_head_kv * 5);
        s.front_bar = device_zeros<unsigned>(2);
        s.check_worst.assign(hp.n_layer, 0.0);
        s.vram_bytes = floats * sizeof(float) + bytes_extra;

        auto init_visits = [&](std::vector<visit> &vs)
        {
            vs.resize(hp.n_visit);
            for (int layer_i = 0; layer_i < hp.n_visit; ++layer_i)
            {
                visit &v = vs[layer_i];
                v.hist_k = device_zeros<float>(ink_conv_ring * kvdim);
                v.hist_v = device_zeros<float>(ink_conv_ring * kvdim);
                v.hist_attn = device_zeros<float>(ink_conv_ring * n);
                v.hist_ffn = device_zeros<float>(ink_conv_ring * n);

                const bool swa = m.layers[hp.layer_of(layer_i)].swa;
                const bool q4 = swa ? swa_kv_q4_on(hp) : kv_q4_on(hp);
                const bool q8t = !swa && !q4 && kv_q8t_on(hp);
                const size_t kv_row =
                    q4 ? ink_kv_row_bytes_q4(hp.n_head_kv, hp.head_dim)
                       : ink_kv_row_bytes(hp.n_head_kv, hp.head_dim);
                const int raw_ring =
                    swa ? std::min(n_ctx, hp.n_swa + max_window) : n_ctx;
                v.ring = (q4 || q8t) ? ((raw_ring + 31) & ~31) : raw_ring;
                s.vram_bytes += 2 * ink_conv_ring * (kvdim + n) * sizeof(float);
                if (!swa && q4 && v.ring <= 262144 && kv_q4_pool_on(hp))
                {
                    const size_t pb = ink_kv_pool_bytes(hp.n_head_kv, v.ring);
                    v.k_pool = device_zeros<u8>(pb);
                    s.vram_bytes += pb;
                }
                if (s.elastic && !swa)
                {
                    const size_t chunk = q4 ? (kv_chunk / 2) : kv_chunk;
                    v.k_map.reserve(v.ring * kv_row, chunk);
                    v.v_map.reserve(v.ring * kv_row, chunk);
                    v.k_cache = v.k_map.base;
                    v.v_cache = v.v_map.base;
                    continue;
                }
                v.k_cache = device_zeros<u8>(v.ring * kv_row);
                v.v_cache = device_zeros<u8>(v.ring * kv_row);
                s.vram_bytes += 2 * v.ring * kv_row;
            }
        };
        init_visits(s.visits);
        if (s.elastic && !kv_map(m, s, 1))
            throw std::runtime_error("no VRAM for the KV caches' first chunk");
        s.batch_slots = std::clamp(batch_slots, 1, logit_rows);
        if (s.batch_slots > 1)
        {
            s.slot_kv.resize(s.batch_slots);
            for (int k = 1; k < s.batch_slots; ++k)
            {
                init_visits(s.slot_kv[k].visits);
                s.slot_kv[k].kv_rows = s.elastic ? 0 : n_ctx;
            }
        }
        return s;
    }

    fn make_residents(const model_t &m, state_t &s, size_t budget) -> void
    {
        const hparams &hp = m.hp;
        const int core_floor = std::min(hp.n_expert, cache_floor * hp.n_used);
        const int outer_floor =
            g_in_place ? std::min(hp.n_expert, hp.n_used) : core_floor;
        size_t raw_total = 0;
        for (const layer_t &lay : m.layers)
            raw_total +=
            (size_t)hp.n_expert * (lay.gate_up.bytes + lay.down.bytes);
        static const int env_nvfp4 = []
        {
            const char *v = std::getenv("LITOR_INK_EXP_NVFP4");
            return v ? (*v == '1' ? 1 : 0) : -1;
        }();
        const bool compact_q8 = env_nvfp4 == 1;
        s.residents.resize(hp.n_layer);
        size_t spent = 0;
        for (int l = 0; l < hp.n_layer; ++l)
        {
            const layer_t &lay = m.layers[l];
            residents_t &r = s.residents[l];
            if (!ink_expert_type(lay.gate_up.type) || !ink_expert_type(lay.down.type))
                throw std::runtime_error(
                    "blk." + std::to_string(l) + ": expert types " + std::to_string(lay.gate_up.type) + " / " + std::to_string(lay.down.type) + " have no in-place kernel (--experts ref)");
            r.q8_as_nvfp4_gu = compact_q8 && lay.gate_up.type == 8 && lay.gate_up.n_in % 64 == 0;
            r.q8_as_nvfp4_d =
                compact_q8 && lay.down.type == 8 && lay.down.n_in % 64 == 0;
            const int t_gu = r.q8_as_nvfp4_gu ? 40 : lay.gate_up.type;
            const int t_d = r.q8_as_nvfp4_d ? 40 : lay.down.type;
            r.dev.down_at = (ink_expert_bytes(t_gu, lay.gate_up.n_in,
                                              lay.gate_up.n_out, true) +
                             15) /
                            16 * 16;
            r.stride = r.dev.down_at + (ink_expert_bytes(t_d, lay.down.n_in, lay.down.n_out,
                                                         false) +
                                        15) /
                                           16 * 16;
            r.raw_down_at = (lay.gate_up.bytes + 15) / 16 * 16;
            r.raw_stride = r.raw_down_at + (lay.down.bytes + 15) / 16 * 16;
            const bool in_core =
                hp.n_core() && l >= hp.core_start && l < hp.core_end;
            r.cap = in_core ? core_floor : outer_floor;
            spent += r.stride * (size_t)r.cap;
        }
        if (spent > budget)
            throw std::runtime_error("the expert cache needs at least " + std::to_string((spent >> 20) + 1) + " MiB (" + std::to_string(budget >> 20) + " MiB available)");
        auto spread = [&](bool core)
        {
            for (bool grew = true; grew;)
            {
                grew = false;
                for (int l = 0; l < hp.n_layer; ++l)
                {
                    residents_t &r = s.residents[l];
                    const bool in_core =
                        hp.n_core() && l >= hp.core_start && l < hp.core_end;
                    if (in_core != core || r.cap >= hp.n_expert || spent + r.stride > budget)
                        continue;
                    ++r.cap;
                    spent += r.stride;
                    grew = true;
                }
            }
        };
        spread(true);
        spread(false);
        cudaStream_t stage_s = nullptr;
        cuda_ok(cudaStreamCreate(&stage_s), "stage stream");
        for (int l = 0; l < hp.n_layer; ++l)
        {
            const layer_t &lay = m.layers[l];
            residents_t &r = s.residents[l];
            const bool in_core =
                hp.n_core() && l >= hp.core_start && l < hp.core_end;
            const int lay_floor = in_core ? core_floor : outer_floor;

            if (s.elastic)
            {
                r.map.reserve(r.stride * (size_t)hp.n_expert, arena_chunk);
                const size_t bytes = r.stride * (size_t)r.cap,
                             floor_bytes = r.stride * (size_t)lay_floor;
                if (!r.map.resize(r.cap == hp.n_expert
                                      ? bytes
                                      : std::max(bytes / r.map.chunk * r.map.chunk,
                                                 floor_bytes)))
                    throw std::runtime_error("no VRAM for the expert cache");
                r.cap =
                    (int)std::min<size_t>(hp.n_expert, r.map.mapped / r.stride);
                r.arena = r.map.base;
            }
            else
            {
                void *arena = nullptr;
                cuda_ok(cudaMalloc(&arena, r.stride * (size_t)r.cap),
                        "cudaMalloc the expert cache");
                r.arena = static_cast<u8 *>(arena);
            }

            if (!s.expert_raw)
            {
                size_t most = 0;
                for (const residents_t &o : s.residents)
                    most = std::max(most, o.raw_stride);
                cuda_ok(cudaMalloc(&s.expert_raw, most),
                        "cudaMalloc the expert upload buffer");
            }
            r.raw = s.expert_raw;
            r.gu = &lay.gate_up;
            r.down = &lay.down;
            r.slot = device_zeros<i64>(hp.n_expert);
            r.slot_host = pinned<i64>((size_t)slot_turns * hp.n_expert);
            void *host = nullptr;
            const size_t staged_bytes = r.stride * (size_t)hp.n_expert;
            const bool partial = r.cap < hp.n_expert;

            if (partial && g_in_place && cudaHostAlloc(&host, staged_bytes, cudaHostAllocMapped) == cudaSuccess)
            {
                void *seen = nullptr;
                if (cudaHostGetDevicePointer(&seen, host, 0) == cudaSuccess)
                    r.staged_dev = static_cast<const u8 *>(seen);
            }
            if (!r.staged_dev)
                cudaGetLastError();
            if (partial && (host || cudaHostAlloc(&host, staged_bytes, cudaHostAllocDefault) == cudaSuccess))
            {
                r.staged = static_cast<u8 *>(host);
                for (size_t e = 0; e < (size_t)hp.n_expert; ++e)
                {
                    u8 *slot_dst = r.arena + (e % (size_t)r.cap) * r.stride;
                    cuda_ok(cudaMemcpyAsync(r.raw,
                                            lay.gate_up.data + e * lay.gate_up.bytes,
                                            lay.gate_up.bytes,
                                            cudaMemcpyHostToDevice, stage_s),
                            "stage an expert");
                    cuda_ok(cudaMemcpyAsync(r.raw + r.raw_down_at,
                                            lay.down.data + e * lay.down.bytes,
                                            lay.down.bytes,
                                            cudaMemcpyHostToDevice, stage_s),
                            "stage an expert");
                    if (r.q8_as_nvfp4_gu)
                        ink_expert_repack_q8_nvfp4(r.raw, slot_dst,
                                                   lay.gate_up.n_in,
                                                   lay.gate_up.n_out, true, 256.0f,
                                                   stage_s);
                    else
                        ink_expert_repack(lay.gate_up.type, r.raw, slot_dst,
                                          lay.gate_up.n_in, lay.gate_up.n_out, true,
                                          stage_s);
                    if (r.q8_as_nvfp4_d)
                        ink_expert_repack_q8_nvfp4(r.raw + r.raw_down_at,
                                                   slot_dst + r.dev.down_at,
                                                   lay.down.n_in, lay.down.n_out,
                                                   false, 256.0f, stage_s);
                    else
                        ink_expert_repack(lay.down.type, r.raw + r.raw_down_at,
                                          slot_dst + r.dev.down_at, lay.down.n_in,
                                          lay.down.n_out, false, stage_s);
                    cuda_ok(cudaMemcpyAsync(r.staged + e * r.stride, slot_dst,
                                            r.stride, cudaMemcpyDeviceToHost,
                                            stage_s),
                            "stage an expert");
                }
                cuda_ok(cudaStreamSynchronize(stage_s), "stage layer");
            }
            else
            {
                cudaGetLastError();
            }
            std::vector<float> s_gu = lay.gate_up.scale, s_d = lay.down.scale;
            if (r.q8_as_nvfp4_gu)
                for (float &v : s_gu)
                    v *= (1.0f / 256.0f);
            if (r.q8_as_nvfp4_d)
                for (float &v : s_d)
                    v *= (1.0f / 256.0f);
            float *scales = device_zeros<float>(2 * (size_t)hp.n_expert);
            cuda_ok(cudaMemcpy(scales, s_gu.data(), hp.n_expert * sizeof(float),
                               cudaMemcpyHostToDevice),
                    "scales");
            cuda_ok(cudaMemcpy(scales + hp.n_expert, s_d.data(),
                               hp.n_expert * sizeof(float), cudaMemcpyHostToDevice),
                    "scales");
            r.dev.type_gu = r.q8_as_nvfp4_gu ? 40 : lay.gate_up.type;
            r.dev.type_d = r.q8_as_nvfp4_d ? 40 : lay.down.type;
            r.dev.n_embd = hp.n_embd;
            r.dev.n_ff = hp.n_ff;

            r.dev.arena = nullptr;
            r.dev.slot = r.slot;
            r.dev.scale_gu = scales;
            r.dev.scale_d = scales + hp.n_expert;
            r.slot_of.assign(hp.n_expert, -1);
            r.heat.assign(hp.n_expert, 0.0f);
            r.held.assign(r.cap, -1);
            r.used.assign(r.cap, 0);
            r.lent.assign(r.cap, 0);
            r.spares = s.spares_dev + l;
            r.send_slots(nullptr);
            s.in_place = s.in_place || r.staged_dev;
        }
        cudaStreamDestroy(stage_s);
        cuda_ok(cudaDeviceSynchronize(), "the slot tables");
        size_t actual_spent = 0;
        for (const residents_t &r : s.residents)
            actual_spent += s.elastic ? r.map.mapped : r.stride * (size_t)r.cap;
        s.vram_bytes += actual_spent;
    }

    fn preload(const model_t &m, state_t &s, cudaStream_t stream) -> void
    {
        size_t most_raw = 0;
        for (const residents_t &r : s.residents)
            if (r.cap >= m.hp.n_expert)
                most_raw = std::max(most_raw, r.raw_stride);
        u8 *pin_raw[2] = {};
        u8 *dev_raw[2] = {};
        if (most_raw > 0)
        {
            for (int b = 0; b < 2; ++b)
            {
                cudaHostAlloc(&pin_raw[b], most_raw, cudaHostAllocDefault);
                cudaMalloc(&dev_raw[b], most_raw);
            }
            cudaGetLastError();
        }
        const bool fast_pin = pin_raw[0] && pin_raw[1] && dev_raw[0] && dev_raw[1];
        cudaEvent_t done[2] = {};
        if (fast_pin)
            for (int b = 0; b < 2; ++b)
                cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming);
        std::vector<i32> all(m.hp.n_expert);
        std::iota(all.begin(), all.end(), 0);
        for (residents_t &r : s.residents)
        {
            if (r.cap < m.hp.n_expert || r.full)
                continue;
            if (fast_pin && !r.staged)
            {
                for (int e = 0; e < m.hp.n_expert; ++e)
                {
                    const int b = e & 1;
                    if (e >= 2)
                        cudaEventSynchronize(done[b]);
                    std::memcpy(pin_raw[b], r.gu->data + (size_t)e * r.gu->bytes,
                                r.gu->bytes);
                    std::memcpy(pin_raw[b] + r.raw_down_at,
                                r.down->data + (size_t)e * r.down->bytes,
                                r.down->bytes);
                    cuda_ok(cudaMemcpyAsync(dev_raw[b], pin_raw[b], r.raw_stride,
                                            cudaMemcpyHostToDevice, stream),
                            "preload an expert");
                    u8 *dst = r.arena + (size_t)e * r.stride;
                    if (r.q8_as_nvfp4_gu)
                        ink_expert_repack_q8_nvfp4(dev_raw[b], dst, r.gu->n_in,
                                                   r.gu->n_out, true, 256.0f,
                                                   stream);
                    else
                        ink_expert_repack(r.gu->type, dev_raw[b], dst, r.gu->n_in,
                                          r.gu->n_out, true, stream);
                    if (r.q8_as_nvfp4_d)
                        ink_expert_repack_q8_nvfp4(dev_raw[b] + r.raw_down_at,
                                                   dst + r.dev.down_at,
                                                   r.down->n_in, r.down->n_out,
                                                   false, 256.0f, stream);
                    else
                        ink_expert_repack(r.down->type, dev_raw[b] + r.raw_down_at,
                                          dst + r.dev.down_at, r.down->n_in,
                                          r.down->n_out, false, stream);
                    cudaEventRecord(done[b], stream);
                    r.held[e] = e;
                    r.slot_of[e] = e;
                }
                r.send_slots(stream);
            }
            else
            {
                r.ensure(all, ++s.clock, stream);
            }
            r.uploads = r.picks = r.cold = 0;
            r.full = true;
        }
        cuda_ok(cudaStreamSynchronize(stream), "preload the experts");
        for (int b = 0; b < 2; ++b)
        {
            if (done[b])
                cudaEventDestroy(done[b]);
            if (pin_raw[b])
                cudaFreeHost(pin_raw[b]);
            if (dev_raw[b])
                cudaFree(dev_raw[b]);
        }
    }
}
