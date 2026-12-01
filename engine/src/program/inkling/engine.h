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
            i32 last_tok = 0;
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
            for (const auto &r : runs)
                rows += r.second;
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
            for (const auto &r : runs)
            {
                i32 head[5] = {};
                if (std::fread(head, sizeof(head), 1, f) != 1 || head[0] != 0x31455653)
                    err = "the embeddings file is not litor-vision's";
                else if ((size_t)head[4] != n)
                    err = "the picture reader's rows are not this model's width";
                else if ((size_t)head[1] != r.second)
                    err = "the prompt and its images do not match";
                else if (std::fread(img + row * n, sizeof(float), r.second * n, f) != r.second * n)
                    err = "the embeddings file is cut short";
                if (!err.empty())
                    break;
                u32 h = 2166136261u;
                const unsigned char *bytes =
                    reinterpret_cast<const unsigned char *>(img + row * n);
                for (size_t b = 0; b < r.second * n * sizeof(float); ++b)
                    h = (h ^ bytes[b]) * 16777619u;
                for (size_t k = 0; k < r.second; ++k)
                {
                    ids[r.first + k] =
                        -1 - (i32)((h ^ ((u32)k * 0x9E3779B1u)) & 0x7fffffffu);
                    img_row[r.first + k] = (i32)(row + k);
                }
                row += r.second;
            }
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

        fn slot_swap_cache(int a, int b) -> void
        {
            if (a == b || s.batch_slots <= 1)
                return;
            std::swap(slot_held(a), slot_held(b));
            std::swap(slot_marks(a), slot_marks(b));
            auto &ga = a == s.active_slot ? graphs : slots[a].graphs;
            auto &gb = b == s.active_slot ? graphs : slots[b].graphs;
            std::swap(ga, gb);
            swap_slot_kv(s, a, b);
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

            for (size_t i = parked.size(); i-- > 0;)
            {
                const auto &t = parked[i].tokens;
                if ((int)t.size() > len || !std::equal(t.begin(), t.end(), held.begin()))
                    continue;
                park_bytes -= parked[i].bytes;
                parked.erase(parked.begin() + i);
            }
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
            auto try_keep = [&](size_t idx)
            {
                if ((int)keep.size() >= max_parked_marks || idx >= marks.size() || !marks[idx] || marks[idx]->len >= len)
                    return;
                if (std::find(keep.begin(), keep.end(), idx) != keep.end())
                    return;
                if (need + marks[idx]->state.size() > park_budget)
                    return;
                need += marks[idx]->state.size();
                keep.push_back(idx);
            };
            if (!marks.empty())
            {
                try_keep(marks.size() - 1);
                try_keep(0);
                for (size_t i = marks.size(); i-- > 0;)
                    try_keep(i);
            }
            std::sort(keep.begin(), keep.end());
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
            auto c = std::make_unique<checkpoint>();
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

        template <class emit_fn, class stop_fn, class progress_fn, class resume_fn>
        fn generate(const std::vector<i32> &prompt, int max_new, const sampling &sp,
                    emit_fn emit, stop_fn stop, progress_fn progress,
                    resume_fn on_resume, int pen_from = -1) -> result
        {
            result r;
            const auto t0 = steady::now();
            if (s.batch_slots > 1)
            {
                int best = -1, best_len = 0, empty_slot = -1;
                for (int k = 0; k < s.batch_slots; ++k)
                {
                    const int ml =
                        slot_prefix_len(slot_held(k), slot_marks(k), prompt);
                    if (ml > best_len)
                        best_len = ml, best = k;
                    if (empty_slot < 0 && slot_held(k).empty())
                        empty_slot = k;
                }
                if (best >= 0)
                    slot_use(best);
                else if (empty_slot >= 0)
                    slot_use(empty_slot);
                else
                    slot_use(0);
            }
            const int n = (int)prompt.size(), start = resume(prompt);
            release_context(m, s, std::min(s.n_ctx, n + max_new), stream);
            r.reused = start;
            r.prompt_read = n - start;
            on_resume(start);

            for (int p = start; p < n - 1;)
            {
                const int n_tok = window(n - 1 - p);
                pass(prompt.data() + p, p, n_tok, false);
                p += n_tok;
                cuda_ok(cudaStreamSynchronize(stream), "the prompt");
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
            std::vector<i32> pen_hist;
            if (pen_from >= 0 && pen_from + 1 < n)
                pen_hist.assign(prompt.begin() + pen_from + 1, prompt.end());
            pass(prompt.data() + n - 1, n - 1, 1);
            i32 last = pick(0, n - 1, sp, pen_hist);
            progress(n, n - start, 1e3 * seconds(t0, steady::now()));
            const auto t1 = steady::now();
            r.prompt_ms = 1e3 * seconds(t0, t1);
            r.tokens.push_back(last);
            pen_hist.push_back(last);
            emit(last);
            if (!sp.penalized())
            {
                if (last == m.hp.eos)
                    r.finish = "stop";
                i32 read = last;
                const int n_new =
                    last == m.hp.eos
                        ? 0
                        : std::min(max_new - (int)r.tokens.size(), s.n_ctx - n);
                auto take = [&](i32 t)
                {
                    held.push_back(read);
                    read = t;
                    r.tokens.push_back(t);
                    emit(t);
                    if (t == m.hp.eos)
                        r.finish = "stop";
                    else if (stop())
                        r.finish = "cancel";
                    else
                        return true;
                    return false;
                };

                if (draft && path == expert_path::fast && sp.temperature <= 0.0f)
                    speculate(m, s, graphs, *draft, last, n, n_new, stream, take);
                else
                    chained(m, s, graphs, last, n, n_new, sp, stream, take, draft);
                r.decode_ms = 1e3 * seconds(t1, steady::now());
                return r;
            }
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
                pass(&last, pos, 1);
                last = pick(0, pos, sp, pen_hist);
                r.tokens.push_back(last);
                pen_hist.push_back(last);
                emit(last);
            }
            r.decode_ms = 1e3 * seconds(t1, steady::now());
            return r;
        }

        template <class emit_fn, class stop_fn, class progress_fn, class resume_fn,
                  class step_fn>
        fn admit_slot(int slot, const std::vector<i32> &prompt, int max_new,
                      const sampling &sp, int pen_from, emit_fn emit, stop_fn stop,
                      progress_fn progress, resume_fn on_resume,
                      step_fn step_others) -> admit_result
        {
            admit_result out;
            result &r = out.r;
            const auto t0 = steady::now();
            int best = slot;
            int best_len =
                slot_prefix_len(slot_held(slot), slot_marks(slot), prompt);
            for (int k = 0; k < s.batch_slots; ++k)
            {
                if (k == slot || slots[k].active)
                    continue;
                const int ml = slot_prefix_len(slot_held(k), slot_marks(k), prompt);
                if (ml > best_len)
                    best_len = ml, best = k;
            }
            if (best != slot)
                slot_swap_cache(slot, best);
            slot_use(slot);
            const int n = (int)prompt.size(), start = resume(prompt);
            release_context(m, s, std::min(s.n_ctx, n + max_new), stream);
            r.reused = start;
            r.prompt_read = n - start;
            on_resume(start);
            for (int p = start; p < n - 1;)
            {
                slot_use(slot);
                const int n_tok = window(n - 1 - p);
                pass(prompt.data() + p, p, n_tok, false);
                p += n_tok;
                cuda_ok(cudaStreamSynchronize(stream), "the prompt");
                progress(p, p - start, 1e3 * seconds(t0, steady::now()));
                if (stop())
                {
                    r.finish = "cancel";
                    r.prompt_read = p - start;
                    r.prompt_ms = 1e3 * seconds(t0, steady::now());
                    return out;
                }
                if (active_count() > 0)
                    step_others();
            }
            slot_use(slot);
            if (n > 1 && (marks.empty() || marks.back()->len != n - 1))
                add_mark(n - 1);
            std::vector<i32> reply;
            if (pen_from >= 0 && pen_from + 1 < n)
                reply.assign(prompt.begin() + pen_from + 1, prompt.end());
            pass(prompt.data() + n - 1, n - 1, 1);
            const i32 last = pick(0, n - 1, sp, reply);
            progress(n, n - start, 1e3 * seconds(t0, steady::now()));
            const auto t1 = steady::now();
            r.prompt_ms = 1e3 * seconds(t0, t1);
            r.tokens.push_back(last);
            reply.push_back(last);
            emit(last);
            if (last == m.hp.eos)
                r.finish = "stop";
            else if (max_new <= 1 || n >= s.n_ctx)
                r.finish = "length";
            else if (stop())
                r.finish = "cancel";
            else
            {
                slot_meta &sm = slots[slot];
                sm.active = true;
                sm.last_tok = last;
                sm.pos = n;
                sm.generated = 1;
                sm.max_new = max_new;
                sm.sp = sp;
                sm.reply = std::move(reply);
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
            if (n_act == 1)
            {
                const int sid = active[0];
                slot_meta &sm = slots[sid];
                slot_use(sid);
                pass(&sm.last_tok, sm.pos, 1, true);
                const i32 tok = pick(0, sm.pos, sm.sp, sm.reply);
                sm.last_tok = tok;
                ++sm.pos;
                ++sm.generated;
                sm.reply.push_back(tok);
                emit_bt(sid, tok);
                const char *fin = nullptr;
                if (tok == m.hp.eos)
                    fin = "stop";
                else if (sm.generated >= sm.max_new || sm.pos >= s.n_ctx)
                    fin = "length";
                else if (slot_stop[sid].exchange(false))
                    fin = "cancel";
                if (fin)
                {
                    sm.active = false;
                    emit_bdone(sid, sm.generated, fin,
                               1e3 * seconds(sm.decode_t0, steady::now()));
                }
                return true;
            }
            for (int b = 0; b < n_act; ++b)
            {
                const int sid = active[b];
                const slot_meta &sm = slots[sid];
                if (s.elastic && sm.pos + 1 > kv_rows_of(s, sid))
                {
                    slot_use(sid);
                    fit_context(m, s, graphs, sm.pos + 1, stream);
                }
                s.tokens[b] = sm.last_tok;
                s.pos[b] = sm.pos;
            }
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
            for (int b = 0; b < n_act; ++b)
            {
                const int sid = active[b];
                slot_meta &sm = slots[sid];
                slot_held(sid).push_back(sm.last_tok);
                const i32 tok = s.pick_host[b];
                sm.last_tok = tok;
                ++sm.pos;
                ++sm.generated;
                sm.reply.push_back(tok);
                emit_bt(sid, tok);
                const char *fin = nullptr;
                if (tok == m.hp.eos)
                    fin = "stop";
                else if (sm.generated >= sm.max_new || sm.pos >= s.n_ctx)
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
    };
}
