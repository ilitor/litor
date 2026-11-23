#pragma once

#include "model.h"

namespace
{

    struct residents_t
    {
        ink_expert_layer dev;
        const experts_t *gu = nullptr, *down = nullptr;

        const u8 *staged_dev = nullptr;

        i64 *slot = nullptr, *slot_host = nullptr;

        size_t stride = 0;

        size_t raw_down_at = 0, raw_stride = 0;

        u8 *raw = nullptr;
        int cap = 0;

        bool full = false;
        std::vector<i32> held;
        std::vector<u64> used;
        std::vector<u8> seen;
        std::vector<int> scratch;

        std::vector<u8> lent;

        int lent_slot[2][ink_spares] = {};

        ink_spares_t *spares = nullptr;

        bool q8_as_nvfp4_gu = false, q8_as_nvfp4_d = false;
        u64 uploads = 0, picks = 0, cold = 0;

        fn stage_from_vram() -> bool
        {
            void *host = nullptr, *seen = nullptr;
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
            staged_dev = static_cast<const u8 *>(seen);
            return true;
        }

        fn take() -> size_t
        {
            const size_t before = map.mapped;
            cap = (int)std::min<size_t>(most, map.mapped / stride);
            return map.mapped - before;
        }

        fn note(const i32 *ids, size_t n, float margin, cudaStream_t stream,
                int n_tok = 1) -> void
        {
            const u64 before = uploads;
        }

        fn ensure(const std::vector<i32> &picked, u64 clock, cudaStream_t stream)
            -> void
        {
            if ((int)picked.size() > cap)
                throw std::runtime_error(
                    "the expert cache is smaller than one pass's picks");
            picks += picked.size();
            const u64 before = uploads;
        }
    };

    struct visit
    {
        float *hist_k = nullptr, *hist_v = nullptr, *hist_attn = nullptr,
              *hist_ffn = nullptr;
        u8 *k_cache = nullptr, *v_cache = nullptr;
        int ring = 0;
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
        std::vector<slot_state> slot_kv;
        const int *batch_ids = nullptr;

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

        i32 *ids_all = nullptr;

        i32 *pull_log = nullptr;
        i64 *pull_work = nullptr;

        bool in_place = false;
        struct rows_t
        {
            int at, count;
            size_t row;
        };

        std::vector<rows_t> inject;

        const float *img_rows = nullptr;
        float *weights_dev;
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
            return !(v && *v == '0');
        }();
        return on && hp.head_dim == 128;
    }

    fn swa_kv_q4_on(const hparams &hp) -> bool
    {
        static const bool on = []
        {
            const char *v = std::getenv("LITOR_INK_SWA_Q4");
            return !(v && *v == '0');
        }();
        return on && kv_q4_on(hp);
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

    fn make_state(const model_t &m, int n_ctx, int batch_slots = 1) -> state_t
    {
        const hparams &hp = m.hp;
        const size_t win = g_window, n = hp.n_embd, qdim = hp.q_dim(),
                     kvdim = hp.kv_dim();

        const int widest = std::max(hp.n_embd, hp.q_dim());
        state_t s;
        s.n_ctx = n_ctx;
        const char *elastic = std::getenv("LITOR_INK_ELASTIC");
        s.kv_rows = n_ctx;
        size_t bytes_extra = 0, floats = 0;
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
        if (kv_q4_on(hp))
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
        s.pull_log =
            device_zeros<i32>((size_t)hp.n_visit * (pull_row + win * hp.n_used));
        s.ids_all = s.pull_log + (size_t)hp.n_visit * pull_row;
        s.ids_dev = s.ids_all;
        s.pull_work = device_zeros<i64>(1 + 2 * ink_spares);
        s.weights_dev = device_zeros<float>(win * hp.n_used);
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
        const size_t b_x16 = g_mma ? align256(win * n * sizeof(u16)) : 0;
        const size_t b_act16 =
            g_mma ? align256(win * hp.n_used * hp.n_ff * sizeof(u16)) : 0;
        const size_t pool2_bytes = std::max(b_mmq + b_actq, b_x16 + b_act16);
        u8 *pool2 = device_zeros<u8>(pool2_bytes);
        bytes_extra += pool2_bytes;
        if (g_mma)
        {
            s.bounds = device_zeros<i32>(2 * (hp.n_expert + 1));
            s.mmq_x = pool2;
            s.mmq_x_bytes = pool2_bytes;
            s.actq = pool2 + b_mmq;
            s.x16 = pool2;
            s.act16 = pool2 + b_x16;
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
        init_visits(s.visits);
        s.batch_slots = std::clamp(batch_slots, 1, logit_rows);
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
        spread(true);
        spread(false);
        cudaStream_t stage_s = nullptr;
        cuda_ok(cudaStreamCreate(&stage_s), "stage stream");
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
