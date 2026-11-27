#pragma once

#include "draft.h"

namespace
{

    struct checkpoint
    {
        int len = 0;
        std::vector<u8> state;
    };

    struct engine
    {
        const model_t &m;
        state_t &s;
        cudaStream_t stream;
        expert_path path;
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
        static cx int max_marks = 8;
        static cx int max_parked_marks = 4;
        i32 *history = nullptr;
        i32 *history_host = nullptr;
        graphs_t graphs;
        batch_graphs_t batch_graphs;

        struct slot_meta
        {
            std::vector<i32> held;
            std::vector<std::unique_ptr<checkpoint>> marks;
            graphs_t graphs;
            bool active = false;
            int pos = 0, generated = 0, max_new = 0;
            sampling sp;
            std::vector<i32> reply;
            steady::time_point decode_t0;
        };
        std::deque<slot_meta> slots;

        drafter *draft = nullptr;

        i32 image_pad = 200054;

        float *img = nullptr;
        size_t img_cap = 0;

        std::vector<i32> img_row;

        fn images(const std::string &file, std::vector<i32> &ids) -> std::string
        {
            const size_t n = m.hp.n_embd;
            FILE *f = std::fopen(file.c_str(), "rb");
            if (!f)
                return "the embeddings file " + file + " cannot be read";

            std::vector<std::pair<size_t, size_t>> runs;
            for (size_t i = 0; i < ids.size(); ++i)
                if (ids[i] == image_pad)
                {
                    if (!runs.empty() && runs.back().first + runs.back().second == i)
                        ++runs.back().second;
                    else
                        runs.push_back({i, 1});
                }
            size_t rows = 0;
            if (rows > img_cap)
            {
                if (img)
                    cudaFreeHost(img);
                img = pinned<float>(rows * n);
                img_cap = rows;
            }
            img_row.assign(ids.size(), -1);
            std::string err;
            size_t row = 0;
            if (err.empty() && std::fgetc(f) != EOF)
                err = "the prompt and its images do not match";
            std::fclose(f);
            return err;
        }

        engine(const model_t &model, state_t &state, cudaStream_t st,
               expert_path experts)
            : m(model), s(state), stream(st), path(experts)
        {
            history = device_zeros<i32>((size_t)logit_rows * history_max);
            history_host = pinned<i32>((size_t)logit_rows * history_max);
            slots.resize(s.batch_slots);
        }

        fn slot_held(int slot) -> std::vector<i32> &
        {
            return slot == s.active_slot ? held : slots[slot].held;
        }

        fn slot_held(int slot) const -> const std::vector<i32> &
        {
            return slot == s.active_slot ? held : slots[slot].held;
        }

        fn slot_marks(int slot) -> std::vector<std::unique_ptr<checkpoint>> &
        {
            return slot == s.active_slot ? marks : slots[slot].marks;
        }

        fn slot_marks(int slot) const
        -> const std::vector<std::unique_ptr<checkpoint>> &
        {
            return slot == s.active_slot ? marks : slots[slot].marks;
        }

        fn slot_use(int slot) -> void
        {
            if (slot == s.active_slot || s.batch_slots <= 1)
                return;
            const int cur = s.active_slot;
            std::swap(held, slots[cur].held);
            std::swap(marks, slots[cur].marks);
            std::swap(graphs, slots[cur].graphs);
            std::swap(held, slots[slot].held);
            std::swap(marks, slots[slot].marks);
            std::swap(graphs, slots[slot].graphs);
            select_slot(s, slot);
        }

        static fn slot_prefix_len(
            const std::vector<i32> &h,
            const std::vector<std::unique_ptr<checkpoint>> &ms,
            const std::vector<i32> &prompt) -> int
        {
            const int n = (int)prompt.size(), live = (int)h.size();
            const int shared =
                (int)(std::mismatch(h.begin(), h.end(), prompt.begin(),
                                    prompt.end())
                          .first -
                      h.begin());
            if (!h.empty() && shared == live && shared < n)
                return shared;
            const int mi = best_mark(ms, shared, n);
            return mi >= 0 ? ms[mi]->len : 0;
        }

        fn active_count() const -> int
        {
            int n = 0;
            for (const slot_meta &sm : slots)
                n += sm.active;
            return n;
        }

        fn pass(const i32 *ids, int first, int n_tok, bool logits = true) -> void
        {
            fit_context(m, s, graphs, first + n_tok, stream);
            s.inject.clear();
            s.img_rows = img;
            for (int t = 0; t < n_tok; ++t)
            {
                s.tokens[t] = ids[t] < 0 ? image_pad : ids[t];
                s.pos[t] = first + t;
                if (ids[t] >= 0)
                    continue;
                const size_t row = (size_t)img_row[first + t];
                if (!s.inject.empty() && s.inject.back().at + s.inject.back().count == t && s.inject.back().row + s.inject.back().count == row)
                    ++s.inject.back().count;
                else
                    s.inject.push_back({t, 1, row});
            }
            if (path == expert_path::fast && !g_profile.on)
                forward_graphs(m, s, graphs, n_tok, logits, stream);
            else
                forward(m, s, n_tok, path, false, stream);
            if (draft)
                draft_note(m, s, *draft, first, n_tok, stream);
            held.insert(held.end(), ids, ids + n_tok);
        }

        fn sample_row(int slot_row, int out_idx, int pos, const sampling &sp,
                      const std::vector<i32> &reply, const float *logits,
                      bool from_head2) -> void
        {
            const hparams &hp = m.hp;
            SamplerParams p = sampler(sp, pos);
            int h = 0;
            i32 *h_dev = history + (size_t)slot_row * history_max;
            if (sp.penalized() && !reply.empty())
            {
                h = std::min(sp.penalty_last_n, history_max);
                p.penalty_last_n = h;
                p.penalty_repeat = sp.penalty_repeat;
                p.penalty_freq = sp.penalty_freq;
                p.penalty_present = sp.penalty_present;
                i32 *h_host = history_host + (size_t)slot_row * history_max;
                penalty_rows(reply.data(), (i64)reply.size() - 1, &reply.back(), 1,
                             h, h_host);
                cuda_ok(cudaMemcpyAsync(h_dev, h_host, (size_t)h * sizeof(i32),
                                        cudaMemcpyHostToDevice, stream),
                        "penalty history");
            }
            i32 *dst = s.pick_dev + out_idx;
            if (from_head2 && !p.logit_bias && !h && p.temperature <= 0.0f)
                ink_head2_pick(s.head_aux, logits, dst, stream);
            else if (from_head2 && !p.logit_bias && p.top_k > 0 && p.top_k <= 256)
                ink_head2_sample(s.head_aux, logits, h ? h_dev : nullptr, h,
                                 p.temperature, p.top_k, p.top_p, p.min_p,
                                 p.penalty_repeat, p.penalty_freq,
                                 p.penalty_present, p.penalty_last_n, p.seed,
                                 p.counter, dst, stream);
            else
                sample_tokens(logits, 1, hp.n_vocab_padded, h ? h_dev : nullptr, h,
                              p, dst, stream);
        }

        fn pick(int row, int pos, const sampling &sp, const std::vector<i32> &reply)
            -> i32
        {
            const float *logits = s.logits + (size_t)row * m.hp.n_vocab_padded;
            sample_row(0, 0, pos, sp, reply, logits, m.head_proxy && row == 0);
            cuda_ok(cudaMemcpyAsync(s.pick_host, s.pick_dev, sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "pick");
            cuda_ok(cudaStreamSynchronize(stream), "pick");
            return s.pick_host[0];
        }

        template <class each_fn>
        fn carried_at(int len, each_fn f) const -> void
        {
            const hparams &hp = m.hp;
            const size_t kv = ink_conv_ring * (size_t)hp.kv_dim() * sizeof(float);
            const size_t emb = ink_conv_ring * (size_t)hp.n_embd * sizeof(float);
            const bool swa_q4 = swa_kv_q4_on(hp);
            const size_t row_b =
                swa_q4 ? ink_kv_row_bytes_q4(hp.n_head_kv, hp.head_dim)
                       : ink_kv_row_bytes(hp.n_head_kv, hp.head_dim);
            for (int layer_i = 0; layer_i < hp.n_visit; ++layer_i)
            {
                const visit &v = s.visits[layer_i];
                f(v.hist_k, kv);
                f(v.hist_v, kv);
                f(v.hist_attn, emb);
                f(v.hist_ffn, emb);
                if (!m.layers[hp.layer_of(layer_i)].swa)
                    continue;
                const int count = std::min(len, std::min(hp.n_swa, v.ring));
                if (count <= 0)
                    continue;
                if (swa_q4)
                {
                    const int first = (len - count) % v.ring;
                    const int ring_t = v.ring >> 5, t0 = first >> 5;
                    const int nt = std::min(ring_t, ((first & 31) + count + 31) >> 5);
                    const int t1 = std::min(nt, ring_t - t0), t2 = nt - t1;
                    const size_t tb = 32 * row_b;
                    f(v.k_cache + (size_t)t0 * tb, (size_t)t1 * tb);
                    if (t2)
                        f(v.k_cache, (size_t)t2 * tb);
                    f(v.v_cache + (size_t)t0 * tb, (size_t)t1 * tb);
                    if (t2)
                        f(v.v_cache, (size_t)t2 * tb);
                    continue;
                }
                const int first = (len - count) % v.ring;
                const int n1 = std::min(count, v.ring - first), n2 = count - n1;
                const size_t off = (size_t)first * row_b;
                const size_t b1 = (size_t)n1 * row_b, b2 = (size_t)n2 * row_b;
                f(v.k_cache + off, b1);
                if (b2)
                    f(v.k_cache, b2);
                f(v.v_cache + off, b1);
                if (b2)
                    f(v.v_cache, b2);
            }
        }

        fn carried_bytes(int len) const -> size_t
        {
            size_t total = 0;
            carried_at(len, [&](void *, size_t b)
                       { total += b; });
            return total;
        }

        static fn best_mark(const std::vector<std::unique_ptr<checkpoint>> &ms,
                            int shared, int prompt_len) -> int
        {
            int best = -1;
            for (size_t i = 0; i < ms.size(); ++i)
                if (ms[i] && ms[i]->len <= shared && ms[i]->len < prompt_len && (best < 0 || ms[i]->len > ms[best]->len))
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

        template <class each_fn>
        fn full_kv(int rows, each_fn f) const -> void
        {
            const hparams &hp = m.hp;
            const size_t bytes = full_kv_bytes(hp, rows);
            for (int layer_i = 0; layer_i < hp.n_visit; ++layer_i)
            {
                if (m.layers[hp.layer_of(layer_i)].swa)
                    continue;
                f(s.visits[layer_i].k_cache, bytes);
                f(s.visits[layer_i].v_cache, bytes);
            }
        }

        fn park() -> void
        {
            const int len = (int)held.size();
            if (!park_budget || draft || len < park_min)
                return;
            size_t kv = 0;
            full_kv(len, [&](u8 *, size_t b)
                    { kv += b; });
            const size_t live_b = carried_bytes(len);
            size_t need = (size_t)len * sizeof(i32) + live_b + kv;
            if (need > park_budget)
            {
                std::fprintf(stderr,
                             "litor serve: conversation cache: skipped %d tokens "
                             "(%zu MiB, over the budget); "
                             "parked=%zu bytes=%zu\n",
                             len, need >> 20, parked.size(), park_bytes);
                return;
            }

            std::vector<size_t> keep;
            if (!marks.empty())
            {
                try_keep(marks.size() - 1);
                try_keep(0);
                for (size_t i = marks.size(); i-- > 0;)
                    try_keep(i);
            }
            std::sort(keep.begin(), keep.end());
            cuda_ok(cudaStreamSynchronize(stream), "park");
            parked_t p;
            p.tokens = held;
            p.live = capture(len);
            for (size_t idx : keep)
                p.marks.push_back(std::move(marks[idx]));
            marks.clear();
            p.kv.resize(kv);
            size_t at = 0;
            full_kv(len,
                    [&](u8 *dev, size_t b)
                    {
                        cuda_ok(cudaMemcpy(p.kv.data() + at, dev, b,
                                           cudaMemcpyDeviceToHost),
                                "park");
                        at += b;
                    });
            p.bytes = need;
            p.used = ++park_clock;
            park_bytes += need;
            parked.push_back(std::move(p));
            std::fprintf(stderr,
                         "litor serve: conversation cache: parked %d tokens (%zu "
                         "MiB, %zu marks); parked=%zu bytes=%zu "
                         "evictions=%zu\n",
                         len, need >> 20, parked.back().marks.size(),
                         parked.size(), park_bytes, park_evictions);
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
            fit_context(m, s, graphs, best_len, stream);
            cuda_ok(cudaStreamSynchronize(stream), "unpark");
            size_t at = 0;
            full_kv((int)p.tokens.size(),
                    [&](u8 *dev, size_t b)
                    {
                        const size_t rows_b = std::min(
                            b, (size_t)best_len * full_kv_row_bytes(m.hp));
                        cuda_ok(cudaMemcpy(dev, p.kv.data() + at, rows_b,
                                           cudaMemcpyHostToDevice),
                                "unpark");
                        at += b;
                    });
            held = std::move(p.tokens);
            restore(mark_i < 0 ? *p.live : *p.marks[mark_i]);
            marks = std::move(p.marks);
            while (!marks.empty() && marks.back()->len > (int)held.size())
                marks.pop_back();
            std::fprintf(stderr,
                         "litor serve: conversation cache: restored %d tokens "
                         "(%zu MiB, %s); parked=%zu bytes=%zu\n",
                         best_len, p.bytes >> 20,
                         mark_i < 0 ? "its state" : "a mark", parked.size(),
                         park_bytes);
            return best_len;
        }

        fn unpark(const std::vector<i32> &prompt) -> int
        {
            const park_match best = find_parked(prompt);
            if (best.idx < 0)
                return 0;
            parked_t p = std::move(parked[best.idx]);
            parked.erase(parked.begin() + best.idx);
            park_bytes -= p.bytes;
            return restore_parked(std::move(p), best.len, best.mark_i);
        }

        fn capture(int len) const -> std::unique_ptr<checkpoint>
        {
            cuda_ok(cudaStreamSynchronize(stream), "checkpoint");
            c->len = len;
            c->state.resize(carried_bytes(len));
            size_t at = 0;
            carried_at(len,
                       [&](void *p, size_t bytes)
                       {
                           cuda_ok(cudaMemcpy(c->state.data() + at, p, bytes,
                                              cudaMemcpyDeviceToHost),
                                   "checkpoint");
                           at += bytes;
                       });
            return c;
        }

        fn restore(const checkpoint &c) -> void
        {
            cuda_ok(cudaStreamSynchronize(stream), "restore");
            size_t at = 0;
            carried_at(c.len,
                       [&](void *p, size_t bytes)
                       {
                           cuda_ok(cudaMemcpy(p, c.state.data() + at, bytes,
                                              cudaMemcpyHostToDevice),
                                   "restore");
                           at += bytes;
                       });
            held.resize(c.len);
        }

        fn reset() -> void
        {
            held.clear();
            marks.clear();
        }

        fn reset_all() -> void
        {
            reset();
            for (slot_meta &sm : slots)
            {
                sm.held.clear();
                sm.marks.clear();
                sm.active = false;
                sm.reply.clear();
            }
        }

        fn resume(const std::vector<i32> &prompt) -> int
        {
            const int n = (int)prompt.size();
            const int live_was = (int)held.size();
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
            if (const int len = unpark(prompt))
                return len;
            reset();
            std::fprintf(stderr,
                         "litor serve: resume: reused=0/%d (fresh; prev_live=%d "
                         "shared=%d)\n",
                         n, live_was, shared);
            return 0;
        }

        struct result
        {
            std::vector<i32> tokens;
            int prompt_read = 0, reused = 0;
            double prompt_ms = 0, decode_ms = 0;
            const char *finish = "length";
        };

        struct admit_result
        {
            result r;
            bool cont = false;
        };

        template <class bt_fn, class bdone_fn>
        fn step_batch(std::atomic<bool> *slot_stop, bt_fn emit_bt,
                      bdone_fn emit_bdone) -> bool
        {
            int active[logit_rows];
            int n_act = 0;
            for (int k = 0; k < s.batch_slots; ++k)
                if (slots[k].active)
                    active[n_act++] = k;
            s.inject.clear();
            forward_batch(m, s, batch_graphs, active, n_act, path, stream);
            const hparams &hp = m.hp;
            if (m.head_proxy)
            {
                const size_t xq_stride = native_q8_1_bytes(hp.n_embd, 1);
                for (int b = 0; b < n_act; ++b)
                {
                    const int sid = active[b];
                    const slot_meta &sm = slots[sid];
                    ink_head2(m.head_proxy, m.output.data, m.output.type,
                              static_cast<const u8 *>(s.xq) + (size_t)b * xq_stride,
                              s.h + (size_t)b * hp.n_embd, s.proxy_logits,
                              s.head_aux, s.logits, hp.n_embd, hp.n_vocab,
                              hp.n_vocab_padded, hp.softcap, stream, m.head_bits,
                              m.head_select);
                    sample_row(b, b, sm.pos, sm.sp, sm.reply, s.logits, true);
                }
            }
            else
            {
                gemv(m.output, s, s.logits, n_act, stream);
                ink_softcap(s.logits, hp.n_vocab_padded, hp.n_vocab, n_act,
                            hp.softcap, stream);
                for (int b = 0; b < n_act; ++b)
                {
                    const int sid = active[b];
                    const slot_meta &sm = slots[sid];
                    sample_row(b, b, sm.pos, sm.sp, sm.reply,
                               s.logits + (size_t)b * hp.n_vocab_padded, false);
                }
            }
            cuda_ok(cudaMemcpyAsync(s.pick_host, s.pick_dev,
                                    (size_t)n_act * sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "batch pick");
            cuda_ok(cudaStreamSynchronize(stream), "batch pick");
            return true;
        }
    };
}
