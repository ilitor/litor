#pragma once

namespace
{

    fn gemm_f16(const mat_t &w, state_t &s, const float *x, float *y, int n_tok,
                cudaStream_t stream, bool x_ready = false) -> void
    {
        dequant_f16(w.type, w.data, 0, w.n_out, w.n_in, static_cast<u16 *>(s.w16),
                    stream);
        if (!x_ready)
            ink_to_f16(x, s.in16, (size_t)n_tok * w.n_in, stream);
        static const bool use_f16_acc = []
        {
            const char *v = std::getenv("LITOR_INK_GEMM16");
            return !v || *v != '0';
        }();
        const size_t out_n = (size_t)n_tok * w.n_out;
        if (use_f16_acc && n_tok >= 32 && w.n_out >= 256 && s.mmq_x && out_n * sizeof(u16) <= s.mmq_x_bytes)
        {
            cx u16 one16 = 0x3c00u, zero16 = 0u;
            if (cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, w.n_out, n_tok,
                             w.n_in, &one16, s.w16, CUDA_R_16F, w.n_in, s.in16,
                             CUDA_R_16F, w.n_in, &zero16, s.mmq_x, CUDA_R_16F,
                             w.n_out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cublasGemmEx16 " + std::to_string(w.n_out) + " x " + std::to_string(w.n_in));
            ink_from_f16(s.mmq_x, y, out_n, stream);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, w.n_out, n_tok, w.n_in,
                         &one, s.w16, CUDA_R_16F, w.n_in, s.in16, CUDA_R_16F,
                         w.n_in, &zero, y, CUDA_R_32F, w.n_out, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx " + std::to_string(w.n_out) + " x " + std::to_string(w.n_in));
    }

    fn compare(const char *what, const float *got, const float *ref, int rows,
               int cols, cudaStream_t stream) -> void
    {
        std::vector<float> a((size_t)rows * cols), r(a.size());
        cuda_ok(cudaStreamSynchronize(stream), what);
        cuda_ok(cudaMemcpy(a.data(), got, a.size() * sizeof(float),
                           cudaMemcpyDeviceToHost),
                what);
        cuda_ok(cudaMemcpy(r.data(), ref, r.size() * sizeof(float),
                           cudaMemcpyDeviceToHost),
                what);
        double d2 = 0, r2 = 0, worst = 0, top = 0;
        size_t at = 0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const double d = std::fabs((double)a[i] - r[i]);
            d2 += d * d, r2 += (double)r[i] * r[i],
            top = std::max(top, (double)std::fabs(r[i]));
            if (!(d <= worst))
                worst = d, at = i;
        }
        std::fprintf(
            stderr,
            "check %s %d x %d: rel rms %.2e, max %.2e of the largest (row %d)\n",
            what, rows, cols, std::sqrt(d2 / std::max(r2, 1e-30)),
            worst / std::max(top, 1e-30), (int)(at / cols));
    }

    fn gemv(const mat_t &w, const state_t &s, float *y, int n_tok,
            cudaStream_t stream, const void *xq) -> void;

    fn gemv(const mat_t &w, const state_t &s, float *y, int n_tok,
            cudaStream_t stream, const void *xq = nullptr) -> void
    {
        if (native_path(w.type))
        {
            const size_t column = native_q8_1_bytes(w.n_in, 1);
            for (int c = 0; c < n_tok; c += native_cols)
                native_mmvq(w.type, w.data,
                            static_cast<const u8 *>(xq ? xq : s.xq) + c * column,
                            y + (size_t)c * w.n_out, w.n_in, w.n_out,
                            std::min(native_cols, n_tok - c), stream);
            return;
        }

        for (int c = 0; c < n_tok; c += dense_cols)
        {
            const DenseAct a{s.act.q + (size_t)c * w.n_in,
                             s.act.d + (size_t)c * (w.n_in / 32),
                             s.act.s16 + (size_t)c * (w.n_in / 16)};
            dense_gemv(w, a, y + (size_t)c * w.n_out,
                       std::min(dense_cols, n_tok - c), stream);
        }
    }

    fn copy(float *dst, const float *src, size_t floats, cudaStream_t stream)
        -> void
    {
        cuda_ok(cudaMemcpyAsync(dst, src, floats * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                "copy");
    }

    fn mix(const std::vector<float *> &blocks, int n_blocks, const float *cur,
           const float *query, int n_q, float *out, int n, int n_tok,
           cudaStream_t stream, const ink_residual *first = nullptr, int n_sets = 1)
        -> void
    {
        ink_states st;
        for (int b = 0; b < n_blocks; ++b)
            st.p[st.n++] = blocks[b];
        st.p[st.n++] = cur;
        ink_mix(st, query, n_q, out, n, n_tok, stream, first, n_sets,
                (size_t)n_q * n, (size_t)n_q * n_tok * n);
    }

    fn controls(const layer_t &lay, int first, int count, const float *const *in,
                const float *const *message, float *const *out) -> ink_controls
    {
        ink_controls c;
        c.n = count;
        for (int j = 0; j < count; ++j)
        {
            c.cur[j] = in[j];
            c.message[j] = message[j];
            c.out[j] = out[j];
            c.down[j] = lay.loop_down[first + j];
            c.gain[j] = lay.loop_gain[first + j];
            c.forget[j] = lay.loop_forget[first + j];
            c.down8[j] = lay.loop_down8[first + j];
            c.gain8[j] = lay.loop_gain8[first + j];
            c.forget8[j] = lay.loop_forget8[first + j];
        }
        return c;
    }
    fn control(const hparams &hp, const layer_t &lay, state_t &s, int first,
               int count, const float *const *in, const float *const *message,
               float *const *out, int n_tok, cudaStream_t stream) -> void
    {
        const ink_controls c = controls(lay, first, count, in, message, out);

        static const bool check = std::getenv("LITOR_INK_CTRL_CHECK") != nullptr;
        static float *ref =
            check
                ? device_zeros<float>((size_t)ink_max_controls * max_window * 128)
                : nullptr;
        static float *ref_out = check
                                    ? device_zeros<float>((size_t)ink_max_controls * max_window * hp.n_embd)
                                    : nullptr;
        const bool checked = check && n_tok >= 16 && hp.rank == 64;

        if (checked)
        {
            ink_controls old = c;
            for (int k = 0; k < count; ++k)
                old.out[k] = ref_out + (size_t)k * max_window * hp.n_embd;
            ink_control_h(c, ref, hp.n_embd, hp.rank, n_tok, stream, false);
            ink_control_apply(old, ref, hp.n_embd, hp.rank, n_tok, stream, false);
        }
        ink_control(c, s.h_rank, hp.n_embd, hp.rank, n_tok, stream);
        if (checked)
        {
            compare("control h", s.h_rank, ref, count * n_tok, hp.rank, stream);
            for (int k = 0; k < count; ++k)
                compare("control out", out[k],
                        ref_out + (size_t)k * max_window * hp.n_embd, n_tok,
                        hp.n_embd, stream);
        }
    }

    fn states(const std::vector<float *> &blocks, int n_blocks, const float *cur)
        -> ink_states
    {
        ink_states st;
        for (int b = 0; b < n_blocks; ++b)
            st.p[st.n++] = blocks[b];
        st.p[st.n++] = cur;
        return st;
    }

    fn group_gemvs(const layer_t &lay, state_t &s, const void *const inq[3],
                   int n_tok, cudaStream_t stream, const NativeMvF32 *f32 = nullptr,
                   int n_f32 = 0, bool *f32_done = nullptr, bool no_gate = false)
        -> bool
    {
        struct job
        {
            const mat_t *w;
            const void *x;
            float *y;
        };
        const job jobs[5] = {{&lay.wq, inq[0], s.q},
                             {&lay.rel, inq[0], s.r},
                             {&lay.gate, inq[0], s.g},
                             {&lay.wk, inq[1], s.k},
                             {&lay.wv, inq[2], s.v}};
        bool done[5] = {false, false, no_gate, false, false};
        for (int i = 0; i < 5; ++i)
        {
            if (done[i])
                continue;
            const mat_t &w = *jobs[i].w;
            NativeMv mv[5];
            int of[5], n = 0;
            for (int j = i; j < 5; ++j)
            {
                const mat_t &o = *jobs[j].w;
                if (done[j] || o.type != w.type || o.n_in != w.n_in || o.rows)
                    continue;
                of[n] = j;
                mv[n++] = {o.data, jobs[j].x, jobs[j].y, o.n_out};
                done[j] = true;
            }
            const bool ride = f32_done && !*f32_done && n_f32 > 0;
            if (n > 0 && native_path(w.type) && native_mmvq_group(w.type, mv, n, w.n_in, stream, ride ? f32 : nullptr, ride ? n_f32 : 0))
            {
                if (ride)
                    *f32_done = true;
            }
            else
            {
                if (n == 0)
                    of[n++] = i, done[i] = true;
                for (int k = 0; k < n; ++k)
                    gemv(*jobs[of[k]].w, s, jobs[of[k]].y, n_tok, stream,
                         jobs[of[k]].x);
            }
        }
        return true;
    }

    cx int side_gate_max = 4;

    fn attention(const model_t &m, const layer_t &lay, visit &v, state_t &s,
                 const float *const in[3], const void *const inq[3], int n_tok,
                 int slot, cudaStream_t stream, int visit_i = -1) -> void
    {
        const hparams &hp = m.hp;
        const int n = hp.n_embd, hd = hp.head_dim, kvdim = hp.kv_dim();
        const float *tau = lay.swa ? nullptr : s.tau;
        stage("mix, control, norm", stream);
        NativeMvF32 kt[3];
        int n_kt = 0;
        bool kt_done = false;
        const bool grouped =
            group_gemvs(lay, s, inq, n_tok, stream, kt, n_kt, &kt_done, side_gate);
        bool x0_ready = false;
        stage("gemv q, rel, gate, sink", stream);
        bool x1_ready = false;
        if (side_gate)
            cuda_ok(cudaEventRecord(s.fork, stream), "fork");

        stage("gemv k, v, taps", stream);
        ink_kv kv;
        kv.k = s.k;
        kv.v = s.v;
        kv.k_w = lay.k_conv;
        kv.v_w = lay.v_conv;
        kv.k_taps = lay.k_taps && !fold_kt ? s.k_taps : nullptr;
        kv.v_taps = lay.v_taps && !fold_kt ? s.v_taps : nullptr;
        if (fold_kt)
        {
            kv.k_taps_w = lay.k_taps, kv.v_taps_w = lay.v_taps, kv.k_taps_x = in[1],
            kv.v_taps_x = in[2];
            kv.n_embd = n;
        }
        kv.k_ring = v.hist_k;
        kv.v_ring = v.hist_v;
        kv.k_cache = v.k_cache;
        kv.v_cache = v.v_cache;
        kv.kv_q4 = lay.swa ? swa_kv_q4_on(hp) : kv_q4_on(hp);

        const bool one = n_tok == 1;
        const bool batched = s.batch_ids != nullptr && visit_i >= 0;
        stage("kv store", stream);
        ink_attn a;
        a.kv = kv;
        a.kv_eps = hp.eps;
        a.kv_q4 = kv.kv_q4;
        a.q4_gm = a.done ? reinterpret_cast<int *>(s.done + 1 + hp.n_head_kv)
                         : nullptr;
        a.q4_lg16 =
            (s.elastic ? s.kv_rows : s.n_ctx) <= 262144 ? s.attn_lg16 : nullptr;
        a.q_scale = lay.q_clip;
        a.r_scale = lay.rel_clip;
        a.rel_bias = lay.rel_bias;
        a.k_cache = v.k_cache;
        a.v_cache = v.v_cache;
        a.scratch = s.attn_scratch;
        a.n_head = hp.n_head;
        a.n_head_kv = hp.n_head_kv;
        a.head_dim = hd;
        a.n_rel = hp.n_rel;
        a.extent = lay.extent;
        a.window = lay.swa ? hp.n_swa : 0;
        a.ring_rows = v.ring;
        a.max_keys = std::max(s.n_ctx, hp.n_swa);
        a.scale = 1.0f / std::sqrt((float)hd);
        a.q_clip = hp.qk_clip;
        a.r_clip = hp.rel_clip;

        int n_tok_done = 0;

        if (side_gate)
        {
            cuda_ok(cudaStreamWaitEvent(s.side, s.fork, 0), "fork");
            gemv(lay.gate, s, s.g, n_tok, s.side, inq[0]);
            cuda_ok(cudaEventRecord(s.join, s.side), "join");
            cuda_ok(cudaStreamWaitEvent(stream, s.join, 0), "join");
            ink_gate_q8_1(s.att, s.g, s.xq, n_tok * hp.q_dim(), stream);
        }
        stage("attention", stream);

        float *wo_out = !fold_tails(n_tok) && n_tok >= 32 ? s.conv_tmp : s.a;
    }

    fn route(const model_t &m, const layer_t &lay, state_t &s, const float *f,
             int n_tok, bool readback, cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        const size_t picks = (size_t)n_tok * hp.n_used;
        if (!readback)
            return;
        cuda_ok(cudaMemcpyAsync(s.ids, s.ids_dev, picks * sizeof(i32),
                                cudaMemcpyDeviceToHost, stream),
                "picks");
        cuda_ok(cudaMemcpyAsync(s.weights, s.weights_dev, picks * sizeof(float),
                                cudaMemcpyDeviceToHost, stream),
                "picks");
    }

    fn experts_ref(const model_t &m, const layer_t &lay, state_t &s, const float *f,
                   float *out, int n_tok, cudaStream_t stream) -> void
    {
        ensure_ref_buffers(m, s);
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
    }

    fn experts_fast(const model_t &m, residents_t &r, state_t &s, const float *f,
                    float *out, int first, int count, cudaStream_t stream,
                    const ink_residual *tail = nullptr) -> void
    {
        const hparams &hp = m.hp;
        const size_t pair = (size_t)first * hp.n_used;
        void *fq = static_cast<u8 *>(s.fq) + ink_q8_1_bytes(hp.n_embd, first);
        void *actq = static_cast<u8 *>(s.actq) + ink_q8_1_bytes(hp.n_ff, (int)pair);
        float *gu = s.gu_all + pair * 2 * hp.n_ff;
        const i32 *ids = s.ids_dev + pair;
        const int pairs = count * hp.n_used;
        float *to = out + (size_t)first * hp.n_embd;
        (void)f;

        static const bool use_union = []
        {
            const char *v = std::getenv("LITOR_INK_UNION");
            return v && *v == '1';
        }();
        if (use_union && ink_expert_union_ok(r.dev, count, hp.n_used))
        {
            ink_expert_gate_up_union(r.dev, ids, fq, gu, count, hp.n_used, s.miss,
                                     stream);
            ink_expert_situ(r.dev, ids, gu, actq, pairs, hp.situ_beta, hp.situ_lb,
                            stream);
            ink_expert_down_union(r.dev, ids, s.weights_dev + pair, actq, to, count,
                                  hp.n_used, stream);
            return;
        }

        static const int one_by_one = []
        {
            const char *v = std::getenv("LITOR_INK_PICKS");
            return v ? std::atoi(v) : g_mma_min - 1;
        }();
        if (count <= one_by_one)
        {
            ink_expert_gate_up(r.dev, ids, fq, gu, count, hp.n_used, s.miss, stream,
                               s.weights_dev + pair);
            ink_expert_situ(r.dev, ids, gu, actq, pairs, hp.situ_beta, hp.situ_lb,
                            stream);
            ink_expert_down(r.dev, ids, s.weights_dev + pair, actq, to, count,
                            hp.n_used, stream, tail);
            return;
        }

        if (g_mma && (r.full || r.staged_dev) && count >= g_mma_min)
        {
            ink_expert_sort(ids, s.order, s.bounds, pairs, hp.n_expert, stream);

            if (ink_expert_mmq(r.dev, false, s.order, s.bounds, fq, hp.n_used, gu,
                               hp.n_expert, pairs, s.mmq_x, stream))
            {
                ink_expert_situ(r.dev, ids, gu, actq, pairs, hp.situ_beta,
                                hp.situ_lb, stream);
                if (!ink_expert_mmq(r.dev, true, s.order, s.bounds, actq, 1, gu,
                                    hp.n_expert, pairs, s.mmq_x, stream))
                    throw std::runtime_error("ink_expert_mmq: the down matrices' "
                                             "shapes are not covered");
                ink_expert_sum(r.dev, ids, s.weights_dev + pair, gu, to, count,
                               hp.n_used, stream);
                return;
            }
            ink_to_f16(f + (size_t)first * hp.n_embd, s.x16,
                       (size_t)count * hp.n_embd, stream);
            if (ink_expert_mma(r.dev, false, s.order, s.bounds, s.x16, hp.n_used,
                               gu, hp.n_expert, count, stream))
            {
                ink_expert_situ_f16(r.dev, ids, gu, s.act16, pairs, hp.situ_beta,
                                    hp.situ_lb, stream);
                if (ink_expert_mma(r.dev, true, s.order, s.bounds, s.act16, 1, gu,
                                   hp.n_expert, count, stream))
                {
                    ink_expert_sum(r.dev, ids, s.weights_dev + pair, gu, to, count,
                                   hp.n_used, stream);
                    return;
                }
            }
            throw std::runtime_error(
                "ink_expert_mma: this layer's shapes or types are not covered");
        }

        ink_expert_group(ids, s.order, s.lead, pairs, stream);
        ink_expert_rows(r.dev, false, ids, s.order, s.lead, fq, gu, pairs,
                        hp.n_used, s.miss, stream);
        ink_expert_situ(r.dev, ids, gu, actq, pairs, hp.situ_beta, hp.situ_lb,
                        stream);

        ink_expert_rows(r.dev, true, ids, s.order, s.lead, actq, gu, pairs,
                        hp.n_used, s.miss, stream);
        ink_expert_sum(r.dev, ids, s.weights_dev + pair, gu, to, count, hp.n_used,
                       stream);
    }

    fn experts_by_runs(const model_t &m, state_t &s, int layer, int n_tok,
                       cudaStream_t stream) -> void
    {
        const hparams &hp = m.hp;
        residents_t &r = s.residents[layer];
        const int pairs = n_tok * hp.n_used;
        std::vector<std::pair<i32, i32>> by(pairs);
        for (int i = 0; i < pairs; ++i)
            by[i] = {s.ids[i], i};
        std::sort(by.begin(), by.end());

        if (n_tok > 1)
            ink_quantize_q8_1(s.f, s.fq, hp.n_embd, n_tok, stream);
        std::vector<i32> order(pairs), lead(pairs), set;
        ink_expert_sum(r.dev, s.ids_dev, s.weights_dev, s.gu_all, s.moe, n_tok,
                       hp.n_used, stream);
    }

    fn relative_gap(const float *a, const float *b, size_t n) -> double
    {
        std::vector<float> ha(n), hb(n);
        cuda_ok(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost),
                "check");
        cuda_ok(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost),
                "check");
        double diff = 0, ref = 0;
        for (size_t i = 0; i < n; ++i)
        {
            diff += ((double)ha[i] - hb[i]) * ((double)ha[i] - hb[i]);
            ref += (double)hb[i] * hb[i];
        }
        return std::sqrt(diff / std::max(ref, 1e-30));
    }
}
