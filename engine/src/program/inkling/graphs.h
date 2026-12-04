#pragma once

#include "forward.h"

namespace
{

    struct graphs_t
    {
        struct set_t
        {
            core::CapturedGraph embed, embed_fed, head, whole_fed, whole_fed_greedy;

            core::CapturedGraph final;

            std::vector<core::CapturedGraph> run, front, back;
            int runs = 0;
        };
        u64 epoch = 0;
        std::map<int, set_t> sets;
    };

    using batch_key = std::array<u8, logit_rows + 1>;

    struct batch_graphs_t
    {
        struct entry_t
        {
            core::CapturedGraph g;
            int runs = 0;
        };
        u64 epoch = 0;
        std::map<batch_key, entry_t> entries;
    };

    fn harvest(const model_t &m, state_t &s, int turn, bool wait) -> void
    {
        if (!s.log_n_tok[turn])
            return;
        if (wait)
        {
            cuda_ok(cudaEventSynchronize(s.logged[turn]), "a pass's picks");
        }
        else if (cudaEventQuery(s.logged[turn]) != cudaSuccess)
        {
            cudaGetLastError();
            return;
        }
        const hparams &hp = m.hp;
        const int nt = s.log_n_tok[turn];
        const size_t picks = (size_t)nt * hp.n_used;
        s.log_n_tok[turn] = 0;
        const i32 *pulls = s.log_host[turn];
        const i32 *ids = pulls + (size_t)hp.n_visit * pull_row;
        for (int layer_i = 0; layer_i < hp.n_visit; ++layer_i)
        {
            residents_t &r = s.residents[hp.layer_of(layer_i)];
            if (!r.staged_dev || r.full)
                continue;
            const i32 *row = pulls + (size_t)layer_i * pull_row;
            r.warm(ids + layer_i * picks, picks, nt);
            r.took(turn, row + 1, row[0]);
            r.tally(ids + layer_i * picks, picks);
        }
        for (residents_t &r : s.residents)
            if (r.staged_dev && !r.full)
                r.returned(turn);
    }

    fn elastic_wddm_pad() -> size_t
    {
#ifdef _WIN32
        static const size_t pad = []
        {
            const char *v = std::getenv("LITOR_INK_WDDM_PAD_MIB");
            const long mb = v ? std::atol(v) : 256;
            return mb > 0 ? ((size_t)mb << 20) : 0;
        }();
        return pad;
#else
        return 0;
#endif
    }

    fn yield_experts(const model_t &m, state_t &s, graphs_t &gs, size_t bytes,
                     cudaStream_t stream, bool strict = true) -> size_t
    {
        const hparams &hp = m.hp;
        harvest(m, s, 0, true);
        harvest(m, s, 1, true);
        const int core_floor = std::min(hp.n_expert, cache_floor * hp.n_used);
        const int outer_floor =
            g_in_place ? std::min(hp.n_expert, hp.n_used) : core_floor;
        std::vector<u8> gave(s.residents.size(), 0);
        bool recapture = false;
        size_t freed = 0;
        for (bool core : {false, true})
            for (bool any = true; any && freed < bytes;)
            {
                any = false;
                for (size_t l = 0; l < s.residents.size() && freed < bytes; ++l)
                {
                    residents_t &r = s.residents[l];
                    if ((hp.n_core() && (int)l >= hp.core_start && (int)l < hp.core_end) != core)
                        continue;
                    const bool was_full = r.full;
                    const size_t got =
                        r.give(core ? core_floor : outer_floor, stream);
                    if (!got)
                        continue;
                    freed += got;
                    gave[l] = 1;
                    any = true;
                    recapture = recapture || was_full;
                }
            }
        s.vram_bytes = s.vram_bytes > freed ? s.vram_bytes - freed : 0;
        for (size_t l = 0; l < s.residents.size(); ++l)
        {
            if (!gave[l])
                continue;
            s.residents[l].send_slots(stream);
            s.in_place = true;
        }

        if (recapture)
        {
            ++s.graph_epoch;
            ++s.batch_graph_epoch;
            gs.sets.clear();
            gs.epoch = s.graph_epoch;
        }
        if (strict && freed < bytes)
            throw std::runtime_error("the context does not fit: VRAM is full with "
                                     "the expert caches at their floor");
        return freed;
    }

    fn fit_context(const model_t &m, state_t &s, graphs_t &gs, int rows,
                   cudaStream_t stream) -> void
    {
        rows = std::min(rows, s.n_ctx);
        if (!s.elastic || rows <= s.kv_rows)
            return;
        cuda_ok(cudaStreamSynchronize(stream), "the context grows");
        const size_t bytes = full_kv_bytes(m.hp, rows);
        size_t need = 0;
        for (const visit &v : s.visits)
            need += v.k_map.short_of(bytes) + v.v_map.short_of(bytes);
        size_t hard_shed = 0;
        if (s.vram_limit > 0 && s.vram_bytes + need > s.vram_limit)
            hard_shed = s.vram_bytes + need - s.vram_limit;
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t base_keep = std::min(g_elastic_reserve, (size_t)256 << 20);
        const size_t fit_keep = s.vram_limit ? base_keep : std::max(base_keep, elastic_wddm_pad());
        const size_t soft_shed = free_b < need + fit_keep ? (need + fit_keep - free_b) : 0;
        const size_t shed = std::max(hard_shed, soft_shed);
        if (shed > 0)
        {
            const size_t freed = yield_experts(m, s, gs, shed, stream, false);
            if (freed < hard_shed && free_b + freed < need + ((size_t)128 << 20))
                throw std::runtime_error("the context does not fit: VRAM is full with "
                                         "the expert caches at their floor");
        }
        const int prev_kv = s.kv_rows;
        if (!kv_map(m, s, rows))
            throw std::runtime_error("no VRAM for the context");
        if ((prev_kv <= 262144) != (s.kv_rows <= 262144))
        {
            gs.sets.clear();
            ++s.batch_graph_epoch;
        }
    }

    fn grow_experts(const model_t &m, state_t &s, size_t keep) -> void
    {
        const hparams &hp = m.hp;
        const size_t min_free = s.vram_limit ? keep : std::max(keep, elastic_wddm_pad());
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        if (free_b <= min_free + arena_chunk)
            return;
        size_t added = 0;
        int steps = 0;
        for (bool core : {true, false})
            for (bool any = true; any;)
            {
                any = false;
                for (size_t l = 0; l < s.residents.size(); ++l)
                {
                    if ((hp.n_core() && (int)l >= hp.core_start && (int)l < hp.core_end) != core)
                        continue;
                    if (s.vram_limit && s.vram_bytes + added + arena_chunk > s.vram_limit)
                    {
                        s.vram_bytes += added;
                        return;
                    }
                    if ((steps & 15) == 0)
                    {
                        cuda_ok(cudaMemGetInfo(&free_b, &total_b),
                                "cudaMemGetInfo");
                        if (free_b < arena_chunk + min_free)
                        {
                            s.vram_bytes += added;
                            return;
                        }
                    }
                    const size_t got = s.residents[l].take();
                    if (!got)
                        continue;
                    added += got;
                    ++steps;
                    any = true;
                }
            }
        s.vram_bytes += added;
    }

    fn release_context(const model_t &m, state_t &s, int rows, cudaStream_t stream)
        -> void
    {
        if (!s.elastic)
            return;
        const hparams &hp = m.hp;
        const size_t bytes = full_kv_bytes(hp, std::max(rows, 1));
        size_t spare = 0;
        for (const visit &v : s.visits)
            for (const elastic_t *e : {&v.k_map, &v.v_map})
                if (e->base)
                    spare += e->mapped - std::min(e->mapped, (bytes + e->chunk - 1) / e->chunk * e->chunk);
        if (spare < elastic_back)
            return;
        cuda_ok(cudaStreamSynchronize(stream), "the context shrinks");
        harvest(m, s, 0, true);
        harvest(m, s, 1, true);
        kv_map(m, s, std::max(rows, 1));
        grow_experts(m, s, g_elastic_reserve);
    }

    fn reserve_vram(const model_t &m, state_t &s, graphs_t &gs, size_t reserve,
                    cudaStream_t stream) -> void
    {
        if (!s.elastic)
            return;
        cuda_ok(cudaStreamSynchronize(stream), "VRAM");
        harvest(m, s, 0, true);
        harvest(m, s, 1, true);
        if (s.vram_base_limit > 0)
        {
            s.vram_limit =
                s.vram_base_limit > reserve ? s.vram_base_limit - reserve : 0;
            if (s.vram_bytes <= s.vram_limit)
            {
                grow_experts(m, s, g_elastic_reserve);
                return;
            }
            try
            {
                yield_experts(m, s, gs, s.vram_bytes - s.vram_limit, stream);
            }
            catch (const std::runtime_error &)
            {
            }
            cuda_ok(cudaStreamSynchronize(stream), "VRAM");
            return;
        }
        const size_t keep = std::max(reserve, g_elastic_reserve);
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        if (free_b >= keep)
        {
            grow_experts(m, s, keep);
            return;
        }
        try
        {
            yield_experts(m, s, gs, keep - free_b, stream);
        }
        catch (const std::runtime_error &)
        {
        }
        cuda_ok(cudaStreamSynchronize(stream), "VRAM");
    }

    fn lend(const model_t &m, state_t &s, int turn, cudaStream_t stream) -> void
    {
        s.spares_turn = (s.spares_turn + 1) % slot_turns;
        ink_spares_t *lists = s.spares_host + (size_t)s.spares_turn * m.hp.n_layer;
        for (int l = 0; l < m.hp.n_layer; ++l)
        {
            residents_t &r = s.residents[l];
            if (r.staged_dev && !r.full)
                r.lend(turn, lists[l]);
        }
        cuda_ok(cudaMemcpyAsync(s.spares_dev, lists,
                                m.hp.n_layer * sizeof(ink_spares_t),
                                cudaMemcpyHostToDevice, stream),
                "the spare slots");
    }

    template <class body_fn>
    fn replay(core::CapturedGraph &g, cudaStream_t stream, body_fn body) -> void
    {
        std::string err;
        if (!g.valid())
        {
            if (!g.begin(stream, err))
                throw std::runtime_error("graph capture: " + err);
            g_stamps.mark("between graphs", stream);
            body();
            if (!g.end(stream, err))
                throw std::runtime_error("graph capture: " + err);
        }
        if (!g.launch(stream, err))
            throw std::runtime_error("graph launch: " + err);
    }

    fn forward_graphs(const model_t &m, state_t &s, graphs_t &gs, int n_tok,
                      bool logits, cudaStream_t stream, bool fed = false,
                      bool greedy_pick = false) -> bool
    {
        if (gs.epoch != s.graph_epoch)
        {
            gs.sets.clear();
            gs.epoch = s.graph_epoch;
        }
        const hparams &hp = m.hp;
        if (n_tok > logit_rows)
        {
            if (s.in_place)
            {
                harvest(m, s, s.log_turn, true);
                harvest(m, s, s.log_turn ^ 1, true);
            }
            forward(m, s, n_tok, expert_path::fast, false, stream, fed);
            return false;
        }
        graphs_t::set_t &set = gs.sets[n_tok];
        const size_t picks = (size_t)n_tok * hp.n_used;

        const bool logged = s.in_place && n_tok < g_split && set.runs > 0;

        if (s.in_place)
        {
            harvest(m, s, s.log_turn, true);

            harvest(m, s, s.log_turn ^ 1, !logged);
            if (logged)
                lend(m, s, s.log_turn, stream);
        }

        if (set.runs++ == 0)
        {
            set.run.resize(hp.n_visit);
            set.front.resize(hp.n_visit);
            set.back.resize(hp.n_visit);
            forward(m, s, n_tok, expert_path::fast, false, stream, fed);
            return false;
        }

        auto log = [&]
        {
            if (!logged)
                return;
            const int turn = s.log_turn;
            cuda_ok(cudaMemcpyAsync(s.log_host[turn], s.pull_log,
                                    hp.n_visit * (pull_row + picks) * sizeof(i32),
                                    cudaMemcpyDeviceToHost, stream),
                    "a pass's picks");
            cuda_ok(cudaEventRecord(s.logged[turn], stream), "a pass's picks");
            s.log_n_tok[turn] = n_tok;
            s.log_turn ^= 1;
        };

        if (n_tok == 1 && fed && logits && !g_timing.on && !g_stamps.on && !g_trace && !g_check && s.inject.empty())
        {
            bool all_graph = true;
            for (int v = 0; v < hp.n_visit && all_graph; ++v)
            {
                const residents_t &r = s.residents[hp.layer_of(v)];
                all_graph = r.full || (r.staged_dev && logged);
            }
            if (all_graph)
            {
                const bool do_pick = greedy_pick && m.head_proxy != nullptr;
                core::CapturedGraph &g =
                    do_pick ? set.whole_fed_greedy : set.whole_fed;
                replay(g, stream,
                       [&]
                       {
                           embed(m, s, 1, stream, true);
                           cursor cc;
                           for (int v = 0; v < hp.n_visit; ++v)
                           {
                               const plan p = plan_visit(hp, cc, v);
                               s.ids_dev = s.ids_all + v * picks;
                               visit_front(m, s, p, 1, false, stream);
                               visit_back(m, s, p, 1, stream,
                                          !s.residents[p.ip].full);
                           }
                           head(m, s, cc, 1, stream);
                           if (do_pick)
                               ink_head2_pick(s.head_aux, s.logits, s.pick_dev,
                                              stream);
                       });
                log();
                return do_pick;
            }
        }

        if (g_stamps.on && n_tok == 1 && set.runs > 3)
            g_stamps.collect();

        g_stamps.armed = g_stamps.on && n_tok == 1 && set.runs == 2;
        g_timing.start(stream);
        replay(fed ? set.embed_fed : set.embed, stream,
               [&]
               { embed(m, s, n_tok, stream, fed); });
        inject_rows(m, s, stream);
        g_timing.mark("embed", stream);
        cursor c;
        for (int layer_i = 0; layer_i < hp.n_visit; ++layer_i)
        {
            auto full = [&](int v)
            {
                if (v < 0 || v >= hp.n_visit)
                    return false;
                const residents_t &r = s.residents[hp.layer_of(v)];
                return r.full || (r.staged_dev && logged);
            };
            if (full(layer_i))
            {
                const bool starts = !full(layer_i - 1);
                if (starts)
                    replay(set.run[layer_i], stream,
                           [&]
                           {
                               cursor cc = c;
                               for (int v = layer_i; full(v); ++v)
                               {
                                   const plan p = plan_visit(hp, cc, v);
                                   s.ids_dev = s.ids_all + v * picks;
                                   visit_front(m, s, p, n_tok, false, stream);
                                   visit_back(m, s, p, n_tok, stream,
                                              !s.residents[p.ip].full);
                               }
                           });
                plan_visit(hp, c, layer_i);
                if (starts)
                    g_timing.mark("resident visits (one graph)", stream);
                continue;
            }
            const plan p = plan_visit(hp, c, layer_i);
            residents_t &r = s.residents[p.ip];
            s.ids_dev = s.ids_all + layer_i * picks;
            replay(set.front[layer_i], stream,
                   [&]
                   { visit_front(m, s, p, n_tok, true, stream); });
            cuda_ok(cudaStreamSynchronize(stream), "the router");
            g_timing.mark("outer visits: front", stream);
            const std::vector<i32> picked =
                r.staged_dev ? std::vector<i32>() : distinct(s.ids, picks);

            if (r.staged_dev)
            {
                r.note(s.ids, picks, 0.0f, stream, n_tok);
                r.tally(s.ids, picks);
                g_timing.mark("outer visits: uploads", stream);
                replay(set.back[layer_i], stream,
                       [&]
                       { visit_back(m, s, p, n_tok, stream); });
            }
            else if ((int)picked.size() <= r.cap)
            {
                r.ensure(picked, ++s.clock, stream);
                g_timing.mark("outer visits: uploads", stream);
                replay(set.back[layer_i], stream,
                       [&]
                       { visit_back(m, s, p, n_tok, stream); });
            }
            else
            {
                experts_by_runs(m, s, p.ip, n_tok, stream);
                visit_finish(m, s, p, n_tok, stream);
            }
            g_timing.mark("outer visits: back", stream);
        }
        if (!logits)
        {
            if (g_feat)
                replay(set.final, stream,
                       [&]
                       { final_state(m, s, c, n_tok, stream); });
            log();
            return false;
        }
        replay(set.head, stream, [&]
               { head(m, s, c, n_tok, stream); });
        log();
        g_timing.mark("head", stream);
        if (n_tok == 1 && set.runs == 2)
        {
            size_t nodes = set.embed.nodes() + set.head.nodes();
            for (int v = 0; v < hp.n_visit; ++v)
                nodes +=
                set.run[v].nodes() + set.front[v].nodes() + set.back[v].nodes();
            std::fprintf(stderr, "graph nodes a token: %zu\n", nodes);
        }
        return false;
    }

    fn forward_batch(const model_t &m, state_t &s, batch_graphs_t &bg,
                     const int *slots, int n_tok, expert_path path,
                     cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const size_t picks = (size_t)n_tok * hp.n_used;
        const bool logged = path == expert_path::fast && s.in_place && n_tok <= log_tokens;
        if (logged)
        {
            harvest(m, s, s.log_turn, true);
            harvest(m, s, s.log_turn ^ 1, false);
            lend(m, s, s.log_turn, stream);
        }
        static const bool graph_on = []
        {
            const char *v = std::getenv("LITOR_INK_BATCH_GRAPH");
            return !v || *v != '0';
        }();
        bool all_graph = graph_on && path == expert_path::fast && !g_timing.on && !g_stamps.on && !g_profile.on && !g_trace && !g_check;
        for (int v = 0; v < hp.n_visit && all_graph; ++v)
        {
            const residents_t &r = s.residents[hp.layer_of(v)];
            all_graph = r.full || (r.staged_dev && logged);
        }
        auto body = [&]
        {
            embed(m, s, n_tok, stream, false);
            cursor c;
            for (int layer_i = 0; layer_i < hp.n_visit; ++layer_i)
            {
                const plan p = plan_visit(hp, c, layer_i);
                const layer_t &lay = m.layers[p.ip];
                residents_t &r = s.residents[p.ip];
                const bool need_host =
                    path == expert_path::fast && !r.full && !r.staged_dev;
                s.ids_dev = s.ids_all + (size_t)layer_i * picks;
                visit_front(m, s, p, n_tok, need_host, stream);
                if (path == expert_path::ref)
                {
                    experts_ref(m, lay, s, s.f, s.moe, n_tok, stream);
                    visit_finish(m, s, p, n_tok, stream);
                }
                else if (r.full || r.staged_dev)
                {
                    const bool pull = logged && r.staged_dev && !r.full;
                    visit_back(m, s, p, n_tok, stream, pull);
                }
                else
                {
                    cuda_ok(cudaStreamSynchronize(stream), "the router");
                    experts_by_runs(m, s, p.ip, n_tok, stream);
                    visit_finish(m, s, p, n_tok, stream);
                }
            }
            final_state(m, s, c, n_tok, stream);
            quantize(m, s, s.h, hp.n_embd, n_tok, stream);
        };
        s.batch_ids = slots;
        try
        {
            if (all_graph)
            {
                if (bg.epoch != s.batch_graph_epoch)
                {
                    bg.entries.clear();
                    bg.epoch = s.batch_graph_epoch;
                }
                batch_key key = {};
                key[0] = (u8)n_tok;
                for (int b = 0; b < n_tok; ++b)
                    key[1 + b] = (u8)slots[b];
                if (bg.entries.size() >= 16 && bg.entries.find(key) == bg.entries.end())
                    bg.entries.clear();
                batch_graphs_t::entry_t &ent = bg.entries[key];
                if (ent.runs++ == 0)
                    body();
                else
                    replay(ent.g, stream, body);
            }
            else
            {
                body();
            }
            if (logged)
            {
                const int turn = s.log_turn;
                cuda_ok(cudaMemcpyAsync(s.log_host[turn], s.pull_log,
                                        (size_t)hp.n_visit * (pull_row + picks) * sizeof(i32),
                                        cudaMemcpyDeviceToHost, stream),
                        "a pass's picks");
                cuda_ok(cudaEventRecord(s.logged[turn], stream), "a pass's picks");
                s.log_n_tok[turn] = n_tok;
                s.log_turn ^= 1;
            }
        }
        catch (...)
        {
            s.batch_ids = nullptr;
            throw;
        }
        s.batch_ids = nullptr;
    }

    fn read_row(const float *logits, int n_vocab, int k, int pos, int token,
                std::vector<float> &h) -> int
    {
        h.resize(n_vocab);
        cuda_ok(cudaMemcpy(h.data(), logits, h.size() * sizeof(float),
                           cudaMemcpyDeviceToHost),
                "logits");
        const int best = (int)(std::max_element(h.begin(), h.end()) - h.begin());
        if (k <= 0)
            return best;
        const float mx = h[best];
        double sum = 0;
        for (float v : h)
            sum += std::exp((double)v - mx);
        const double lse = mx + std::log(sum);
        std::vector<int> idx(n_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b)
                          { return h[a] > h[b]; });
        std::printf("top %d %d:", pos, token);
        for (int i = 0; i < k; ++i)
            std::printf(" %d:%.5f", idx[i], h[idx[i]] - lse);
        std::printf("\n");
        return best;
    }
}
