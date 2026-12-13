#pragma once

#include "trace.h"

namespace
{
    fn quantize(const model_t &m, state_t &s, const float *x, int n, int n_tok,
                cudaStream_t stream) -> void
    {
        if (skipped('q'))
            return;
        if (m.has_dense)
            dense_quantize(x, s.act, n, n_tok, stream);

        if (m.has_native)
            native_quantize_q8_1(x, s.xq, n * n_tok, 1, stream);
    }

    fn blas_on(cudaStream_t stream) -> void
    {
        if (!g_blas)
        {
            void *ws = nullptr;
            cuda_ok(cudaMalloc(&ws, 32u << 20), "cuBLAS workspace");
            if (cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS || cublasSetWorkspace(g_blas, ws, 32u << 20) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cuBLAS");
        }
        cublasSetStream(g_blas, stream);
    }

    fn gemm_f16(const mat_t &w, state_t &s, const float *x, float *y, int n_tok,
                cudaStream_t stream, bool x_ready = false) -> void
    {
        blas_on(stream);
        dequant_f16(w.type, w.data, 0, w.n_out, w.n_in, static_cast<u16 *>(s.w16),
                    stream);
        if (!x_ready)
            ink_to_f16(x, s.in16, (size_t)n_tok * w.n_in, stream);
        static const bool use_f16_acc = []
        {
            const char *v = std::getenv("LITOR_INK_GEMM16");
            return ink_device_cc() >= 70 && v && *v == '1';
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

    fn gemm(const mat_t &w, state_t &s, const float *x, float *y, int n_tok,
            cudaStream_t stream, const void *xq = nullptr, bool *x_ready = nullptr)
        -> bool
    {
        if (!g_mma || n_tok < g_mma_min)
            return false;
        if (ink_dense_mmq_on() && w.type == 8 && w.n_in % 64 == 0 && w.n_out % 128 == 0)
        {
            if (!xq)
            {
                native_quantize_q8_1(x, s.xq, (i64)w.n_in * n_tok, 1, stream);
                xq = s.xq;
            }
            if (ink_dense_mmq(w.type, w.data, w.n_in, w.n_out, xq, y, n_tok,
                              s.mmq_x, stream))
            {
                static const bool check =
                    std::getenv("LITOR_INK_DMMQ_CHECK") != nullptr;
                if (check)
                {
                    static float *ref =
                        device_zeros<float>((size_t)max_window * 4096);
                    gemm_f16(w, s, x, ref, n_tok, stream);
                    compare("dense mmq", y, ref, n_tok, w.n_out, stream);
                }
                return true;
            }
        }

        if (!(dequant_bf16_supported(w.type) || w.type == 18))
            return false;
        gemm_f16(w, s, x, y, n_tok, stream, x_ready && *x_ready);
        if (x_ready)
            *x_ready = true;

        static const bool gemm_check =
            std::getenv("LITOR_INK_GEMM_CHECK") != nullptr;
        if (gemm_check && native_path(w.type))
        {
            static float *ref = device_zeros<float>((size_t)max_window * 4096);

            static u8 *q =
                device_zeros<u8>(native_q8_1_bytes(4096, 1) * max_window);
            native_quantize_q8_1(x, q, (i64)w.n_in * n_tok, 1, stream);
            gemv(w, s, ref, n_tok, stream, q);
            char what[64];
            std::snprintf(what, sizeof what, "gemm type %d %dx%d", w.type, w.n_out,
                          w.n_in);
            compare(what, y, ref, n_tok, w.n_out, stream);
        }
        return true;
    }

    fn gemv(const mat_t &w, const state_t &s, float *y, int n_tok,
            cudaStream_t stream, const void *xq = nullptr) -> void
    {
        if (skipped('p'))
            return;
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

    fn fgemv(const float *w, const float *x, float *y, int n_in, int n_out,
             int n_tok, cudaStream_t stream) -> void
    {
        if (n_tok >= 16)
        {
            blas_on(stream);
            const float one = 1.0f, zero = 0.0f;
            if (cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n_tok, n_in,
                            &one, w, n_in, x, n_in, &zero, y, n_out) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cublasSgemm " + std::to_string(n_out) + " x " + std::to_string(n_in));
            return;
        }
        ink_gemv_f32(w, x, y, n_in, n_out, n_tok, n_in, n_out, stream);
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
        if (skipped('m'))
            return;
        ink_states st;
        for (int b = 0; b < n_blocks; ++b)
            st.p[st.n++] = blocks[b];
        st.p[st.n++] = cur;
        ink_mix(st, query, n_q, out, n, n_tok, stream, first, n_sets,
                (size_t)n_q * n, (size_t)n_q * n_tok * n);
    }

    fn fold_tails(int n_tok) -> bool
    {
        return n_tok == 1 && fused('t') && !g_trace && !skipped('m') && !skipped('e');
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
        if (skipped('c'))
            return;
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

    fn front_on(const model_t &m, int n_tok) -> bool
    {
        static const bool want = []
        {
            const char *v = std::getenv("LITOR_INK_FRONT");
            return v && *v == '1';
        }();
        return want && n_tok == 1 && fused('F') && fused('n') && !g_trace && !g_check && !m.has_dense && !skipped('m') && !skipped('c') && ink_front_ok(m.hp.n_embd);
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
        if (n_tok != 1 || !fused('g') || !inq[0] || !inq[1] || !inq[2])
            return false;
        if (skipped('p'))
            return true;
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
        trace("attn_in_q", slot, in[0], (size_t)n_tok * n, stream);
        const float *tau = lay.swa ? nullptr : s.tau;
        stage("mix, control, norm", stream);

        const bool fold_kt = n_tok == 1 && !fused('k') && fused('K') && fused('w') && fused('s') && !g_trace && !skipped('a');
        NativeMvF32 kt[3];
        int n_kt = 0;
        bool kt_done = false;
        if (n_tok == 1 && fused('k') && fused('K') && !g_trace)
        {
            kt[n_kt++] = {lay.sink, in[0], s.sink, hp.n_head};
            if (lay.k_taps)
                kt[n_kt++] = {lay.k_taps, in[1], s.k_taps,
                              hp.n_conv * hp.n_head_kv};
            if (lay.v_taps)
                kt[n_kt++] = {lay.v_taps, in[2], s.v_taps,
                              hp.n_conv * hp.n_head_kv};
        }

        static const bool side_gate_1_off = []
        {
            const char *v = std::getenv("LITOR_INK_SIDE_GATE");
            if (v && *v)
                return *v == '0';
            int dev = 0, sms = 0;
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
                cudaGetLastError();
            return sms >= 48;
        }();
        const bool side_gate = n_tok <= side_gate_max && !(n_tok == 1 && side_gate_1_off) && fused('G') && fused('q') && !g_trace && !skipped('a') && !skipped('p') && inq[0] && native_path(lay.gate.type) && native_path(lay.wo.type);
        const bool grouped =
            group_gemvs(lay, s, inq, n_tok, stream, kt, n_kt, &kt_done, side_gate);
        bool x0_ready = false;
        if (!grouped)
        {
            const bool need_q0 = !inq[0] && (!g_mma || n_tok < g_mma_min);
            if (need_q0)
                quantize(m, s, in[0], n, n_tok, stream);
            const void *q0 = inq[0] ? inq[0] : s.xq;
            if (!gemm(lay.wq, s, in[0], s.q, n_tok, stream, q0, &x0_ready))
                gemv(lay.wq, s, s.q, n_tok, stream, inq[0]);
            if (!gemm(lay.rel, s, in[0], s.r, n_tok, stream, q0, &x0_ready))
                gemv(lay.rel, s, s.r, n_tok, stream, inq[0]);
            if (!side_gate && !gemm(lay.gate, s, in[0], s.g, n_tok, stream, q0, &x0_ready))
                gemv(lay.gate, s, s.g, n_tok, stream, inq[0]);
        }
        if (!fold_kt && !kt_done)
            fgemv(lay.sink, in[0], s.sink, n, hp.n_head, n_tok, stream);
        stage("gemv q, rel, gate, sink", stream);
        bool x1_ready = false;
        if (!grouped)
        {
            const bool same10 = in[1] == in[0];
            if (!inq[1] && !same10 && (!g_mma || n_tok < g_mma_min))
                quantize(m, s, in[1], n, n_tok, stream);
            x1_ready = same10 && x0_ready;
            if (!gemm(lay.wk, s, in[1], s.k, n_tok, stream, inq[1] ? inq[1] : s.xq,
                      &x1_ready))
                gemv(lay.wk, s, s.k, n_tok, stream, inq[1]);
        }
        if (lay.k_taps && !fold_kt && !kt_done)
            fgemv(lay.k_taps, in[1], s.k_taps, n, hp.n_conv * hp.n_head_kv, n_tok,
                  stream);
        if (!grouped)
        {
            const bool same21 = in[2] == in[1];
            if (!inq[2] && !same21 && (!g_mma || n_tok < g_mma_min))
                quantize(m, s, in[2], n, n_tok, stream);
            bool x2_ready = same21 && x1_ready;
            if (!gemm(lay.wv, s, in[2], s.v, n_tok, stream, inq[2] ? inq[2] : s.xq,
                      &x2_ready))
                gemv(lay.wv, s, s.v, n_tok, stream, inq[2]);
        }
        if (lay.v_taps && !fold_kt && !kt_done)
            fgemv(lay.v_taps, in[2], s.v_taps, n, hp.n_conv * hp.n_head_kv, n_tok,
                  stream);
        if (side_gate)
            cuda_ok(cudaEventRecord(s.fork, stream), "fork");

        stage("gemv k, v, taps", stream);
        trace("sinks", slot, s.sink, (size_t)n_tok * hp.n_head, stream);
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
        kv.k_pool = lay.swa ? nullptr : v.k_pool;
        kv.kv_q4 = lay.swa ? swa_kv_q4_on(hp) : kv_q4_on(hp);
        kv.kv_q8t = !lay.swa && !kv.kv_q4 && kv_q8t_on(hp);

        const bool one = n_tok == 1;
        const bool batched = s.batch_ids != nullptr && visit_i >= 0;
        if (!batched && !skipped('a') && !(one && fused('s')))
            ink_kv_store(kv, s.pos_dev, n_tok, hp.n_head_kv, hd, v.ring, hp.qk_clip,
                         hp.eps, stream);
        stage("kv store", stream);
        ink_attn a;
        a.store = one && fused('s');
        a.kv = kv;
        a.kv_eps = hp.eps;
        a.out_q =
            one && fused('q') && !g_trace && native_path(lay.wo.type) && !side_gate
                ? s.xq
                : nullptr;
        a.warp_decode = one && fused('w');
        a.kv_q4 = kv.kv_q4;
        a.kv_q8t = kv.kv_q8t;
        a.done = one && (a.warp_decode || fused('a')) ? s.done + 1 : nullptr;
        a.q4_gm = a.done ? reinterpret_cast<int *>(s.done + 1 + hp.n_head_kv)
                         : nullptr;
        a.q4_lg16 =
            (s.elastic ? s.kv_rows : s.n_ctx) <= 262144 ? s.attn_lg16 : nullptr;

        a.gate = g_trace || side_gate ? nullptr : s.g;
        a.q_scale = lay.q_clip;
        a.r_scale = lay.rel_clip;
        a.rel_bias = lay.rel_bias;
        a.k_cache = v.k_cache;
        a.v_cache = v.v_cache;
        a.k_pool = kv.k_pool;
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
        if (batched && !skipped('a'))
        {
            for (int b = 0; b < n_tok; ++b)
            {
                const int sid = s.batch_ids[b];
                visit &vb = visit_of(s, sid, visit_i);
                ink_kv kv_b = kv;
                kv_b.k = s.k + (size_t)b * kvdim;
                kv_b.v = s.v + (size_t)b * kvdim;
                kv_b.k_taps = lay.k_taps
                                  ? s.k_taps + (size_t)b * hp.n_conv * hp.n_head_kv
                                  : nullptr;
                kv_b.v_taps = lay.v_taps
                                  ? s.v_taps + (size_t)b * hp.n_conv * hp.n_head_kv
                                  : nullptr;
                kv_b.k_ring = vb.hist_k;
                kv_b.v_ring = vb.hist_v;
                kv_b.k_cache = vb.k_cache;
                kv_b.v_cache = vb.v_cache;
                kv_b.k_pool = lay.swa ? nullptr : vb.k_pool;
                ink_attn ab = a;
                ab.store = fused('s');
                ab.kv = kv_b;
                ab.k_cache = vb.k_cache;
                ab.v_cache = vb.v_cache;
                ab.k_pool = kv_b.k_pool;
                ab.ring_rows = vb.ring;
                ab.out_q = nullptr;
                ab.warp_decode = fused('w');
                ab.done = (ab.warp_decode || fused('a')) ? s.done + 1 : nullptr;
                ab.q4_gm = ab.done
                               ? reinterpret_cast<int *>(s.done + 1 + hp.n_head_kv)
                               : nullptr;
                ab.q4_lg16 =
                    (s.elastic ? kv_rows_of(s, sid) : s.n_ctx) <= 262144
                        ? s.attn_lg16
                        : nullptr;
                ab.q = s.q + (size_t)b * hp.q_dim();
                ab.r = s.r + (size_t)b * hp.n_head * hp.n_rel;
                ab.sink = s.sink + (size_t)b * hp.n_head;
                ab.gate = a.gate ? s.g + (size_t)b * hp.q_dim() : nullptr;
                ab.tau = tau ? tau + b : nullptr;
                ab.out = s.att + (size_t)b * hp.q_dim();
                if (!ab.store)
                    ink_kv_store(kv_b, s.pos_dev + b, 1, hp.n_head_kv, hd, vb.ring,
                                 hp.qk_clip, hp.eps, stream);
                ink_attention(ab, s.pos_dev + b, 1, stream);
            }
            n_tok_done = n_tok;
        }
        else if (!skipped('a') && n_tok > 1)
        {
            a.q = s.q, a.r = s.r, a.sink = s.sink, a.tau = tau, a.out = s.att;
            if (a.gate)
                a.gate = s.g;
            if (ink_attention_prefill(a, s.pos_dev, n_tok, stream))
                n_tok_done = n_tok;
        }

        for (int t = n_tok_done; t < n_tok && !skipped('a'); t += attn_tokens)
        {
            a.q = s.q + (size_t)t * hp.q_dim();
            a.r = s.r + (size_t)t * hp.n_head * hp.n_rel;
            a.sink = s.sink + (size_t)t * hp.n_head;
            if (fold_kt)
                a.sink_w = lay.sink, a.sink_x = in[0], a.n_embd = n;
            if (a.gate)
                a.gate = s.g + (size_t)t * hp.q_dim();
            a.tau = tau ? tau + t : nullptr;
            a.out = s.att + (size_t)t * hp.q_dim();
            ink_attention(a, s.pos_dev + t, std::min(attn_tokens, n_tok - t),
                          stream);
        }
        if (g_trace)
        {
            trace("kqv", slot, s.att, (size_t)n_tok * hp.q_dim(), stream);
            ink_gate_mul(s.att, s.g, s.att, (size_t)n_tok * hp.q_dim(), stream);
        }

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
        if (!gemm(lay.wo, s, s.att, wo_out, n_tok, stream))
        {
            if ((!a.out_q && !side_gate) || skipped('a'))
                quantize(m, s, s.att, hp.q_dim(), n_tok, stream);
            gemv(lay.wo, s, wo_out, n_tok, stream);
        }
        if (!fold_tails(n_tok))
        {
            if (batched)
            {
                for (int b = 0; b < n_tok; ++b)
                    ink_conv(wo_out + (size_t)b * n,
                             visit_of(s, s.batch_ids[b], visit_i).hist_attn,
                             s.pos_dev + b, lay.attn_conv, nullptr,
                             s.a + (size_t)b * n, n, 1, 1, stream);
            }
            else
            {
                ink_conv(wo_out, v.hist_attn, s.pos_dev, lay.attn_conv, nullptr,
                         s.a, n, 1, n_tok, stream);
            }
        }
        stage("gate, wo gemv, conv", stream);
        trace("attn_out", slot, s.a, (size_t)n_tok * n, stream);
    }

    fn route(const model_t &m, const layer_t &lay, state_t &s, const float *f,
             int n_tok, bool readback, cudaStream_t stream,
             bool core = false) -> void
    {
        const hparams &hp = m.hp;
        const size_t picks = (size_t)n_tok * hp.n_used;
        if (n_tok == 1 && fused('r'))
        {
            ink_router(lay.router, f, s.route, lay.router_bias, s.ids_dev,
                       s.weights_dev, hp.n_embd, hp.n_expert, hp.n_used, hp.w_scale,
                       s.done, stream, core);
        }
        else if (n_tok >= 16 && g_mma && lay.router16)
        {
            blas_on(stream);
            ink_to_f16(f, s.in16, (size_t)n_tok * hp.n_embd, stream);
            const float one = 1.0f, zero = 0.0f;
            if (cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, hp.n_expert, n_tok,
                             hp.n_embd, &one, lay.router16, CUDA_R_16F, hp.n_embd,
                             s.in16, CUDA_R_16F, hp.n_embd, &zero, s.route,
                             CUDA_R_32F, hp.n_expert, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cublasGemmEx router16");
            ink_route(s.route, lay.router_bias, s.ids_dev, s.weights_dev,
                      hp.n_expert, hp.n_used, n_tok, hp.w_scale, stream, core);
        }
        else
        {
            fgemv(lay.router, f, s.route, hp.n_embd, hp.n_expert, n_tok, stream);
            ink_route(s.route, lay.router_bias, s.ids_dev, s.weights_dev,
                      hp.n_expert, hp.n_used, n_tok, hp.w_scale, stream, core);
        }
        if (!readback)
            return;
        cuda_ok(cudaMemcpyAsync(s.ids, s.ids_dev, picks * sizeof(i32),
                                cudaMemcpyDeviceToHost, stream),
                "picks");
        cuda_ok(cudaMemcpyAsync(s.weights, s.weights_dev, picks * sizeof(float),
                                cudaMemcpyDeviceToHost, stream),
                "picks");
    }

    fn distinct(const i32 *ids, size_t n) -> std::vector<i32>
    {
        std::vector<i32> picked(ids, ids + n);
        std::sort(picked.begin(), picked.end());
        picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
        return picked;
    }

    fn experts_ref(const model_t &m, const layer_t &lay, state_t &s, const float *f,
                   float *out, int n_tok, cudaStream_t stream) -> void
    {
        ensure_ref_buffers(m, s);
        const hparams &hp = m.hp;
        const int n = hp.n_embd;
        cuda_ok(cudaMemsetAsync(out, 0, (size_t)n_tok * n * sizeof(float), stream),
                "clear the expert sum");
        for (i32 e : distinct(s.ids, (size_t)n_tok * hp.n_used))
        {
            auto load = [&](const experts_t &x, u8 *raw, float *w)
            {
                cuda_ok(cudaMemcpyAsync(raw, x.data + (size_t)e * x.bytes, x.bytes,
                                        cudaMemcpyHostToDevice, stream),
                        "upload an expert");
                iq_dequant_f32(x.type, raw, (i64)x.n_in * x.n_out, w, stream);
            };
            load(lay.gate_up, s.raw, s.w_gu);
            load(lay.down, s.raw + s.raw_half, s.w_d);
            for (int i = 0; i < n_tok * hp.n_used; ++i)
            {
                if (s.ids[i] != e)
                    continue;
                const int t = i / hp.n_used;
                fgemv(s.w_gu, f + (size_t)t * n, s.gu, n, 2 * hp.n_ff, 1, stream);
                ink_situ(s.gu, lay.gate_up.scale[e], s.ff, hp.n_ff, hp.situ_beta,
                         hp.situ_lb, stream);
                fgemv(s.w_d, s.ff, s.d, hp.n_ff, n, 1, stream);
                ink_axpy(out + (size_t)t * n, s.d,
                         s.weights[i] * lay.down.scale[e], n, stream);
            }

            cuda_ok(cudaStreamSynchronize(stream), "an expert");
        }
    }

    fn experts_fast(const model_t &m, residents_t &r, state_t &s, const float *f,
                    float *out, int first, int count, cudaStream_t stream,
                    const ink_residual *tail = nullptr) -> void
    {
        if (skipped('e'))
            return;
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
                            stream, s.weights_dev + pair);
            ink_expert_down(r.dev, ids, s.weights_dev + pair, actq, to, count,
                            hp.n_used, stream, tail);
            return;
        }

        if (g_mma && (r.full || r.staged_dev) && count >= g_mma_min)
        {
            const float *w_prune =
                (g_expert_min > 0.0f || g_core_min > 0.0f) ? (s.weights_dev + pair) : nullptr;
            ink_expert_sort(ids, s.order, s.bounds, pairs, hp.n_expert, stream,
                            w_prune);

            if (ink_expert_mmq(r.dev, false, s.order, s.bounds, fq, hp.n_used, gu,
                               hp.n_expert, pairs, s.mmq_x, stream))
            {
                ink_expert_situ(r.dev, ids, gu, actq, pairs, hp.situ_beta,
                                hp.situ_lb, stream, w_prune);
                if (!ink_expert_mmq(r.dev, true, s.order, s.bounds, actq, 1, gu,
                                    hp.n_expert, pairs, s.mmq_x, stream))
                {
                    if (ink_device_cc() >= 70)
                        throw std::runtime_error("ink_expert_mmq: the down matrices' "
                                                 "shapes are not covered");
                    ink_expert_group(ids, s.order, s.lead, pairs, stream);
                    ink_expert_rows(r.dev, true, ids, s.order, s.lead, actq, gu,
                                    pairs, hp.n_used, s.miss, stream);
                }
                ink_expert_sum(r.dev, ids, s.weights_dev + pair, gu, to, count,
                               hp.n_used, stream);
                return;
            }
            if (ink_device_cc() >= 70)
            {
                ink_to_f16(f + (size_t)first * hp.n_embd, s.x16,
                           (size_t)count * hp.n_embd, stream);
                if (ink_expert_mma(r.dev, false, s.order, s.bounds, s.x16, hp.n_used,
                                   gu, hp.n_expert, count, stream))
                {
                    ink_expert_situ_f16(r.dev, ids, gu, s.act16, pairs, hp.situ_beta,
                                        hp.situ_lb, stream, w_prune);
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
        for (int a = 0, b; a < pairs; a = b)
        {
            set.clear();
            for (b = a; b < pairs && (b > a && by[b].first == by[b - 1].first
                                          ? true
                                          : (int)set.size() < r.cap);
                 ++b)
                if (b == a || by[b].first != by[b - 1].first)
                    set.push_back(by[b].first);
            std::fill(lead.begin(), lead.end(), 0);

            for (int i = a, start = a; i < b; ++i)
            {
                if (by[i].first != by[start].first)
                    start = i;
                int same = start;
                while (same < b && by[same].first == by[start].first)
                    ++same;
                order[i - a] = by[i].second;
                if ((i - start) % ink_group == 0)
                    lead[i - a] = std::min(ink_group, same - i);
            }

            if (a > 0)
                cuda_ok(cudaStreamSynchronize(stream), "a set of experts");
            r.ensure(set, ++s.clock, stream);

            const size_t bytes = (size_t)(b - a) * sizeof(i32);
            cuda_ok(cudaMemcpyAsync(s.order, order.data(), bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "the pairs' order");
            cuda_ok(cudaMemcpyAsync(s.lead, lead.data(), bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "the pairs' order");
            ink_expert_rows(r.dev, false, s.ids_dev, s.order, s.lead, s.fq,
                            s.gu_all, b - a, hp.n_used, s.miss, stream);

            ink_expert_situ(r.dev, s.ids_dev, s.gu_all, s.actq, pairs, hp.situ_beta,
                            hp.situ_lb, stream);
            ink_expert_rows(r.dev, true, s.ids_dev, s.order, s.lead, s.actq,
                            s.gu_all, b - a, hp.n_used, s.miss, stream);
        }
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
