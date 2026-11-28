#pragma once

#include "state.h"

namespace
{

    struct profile
    {
        bool on = false;
        std::vector<std::pair<std::string, double>> stages;
        std::chrono::steady_clock::time_point last;
        long long marks = 0;
        fn start(cudaStream_t stream) -> void
        {
            if (!on)
                return;
            cudaStreamSynchronize(stream);
            last = std::chrono::steady_clock::now();
        }
        fn mark(const char *stage, cudaStream_t stream) -> void
        {
            if (!on)
                return;
            cudaStreamSynchronize(stream);
            const auto now = std::chrono::steady_clock::now();
            const double ms =
                std::chrono::duration<double, std::milli>(now - last).count();
            last = now;
            ++marks;
            for (auto &s : stages)
                if (s.first == stage)
                {
                    s.second += ms;
                    return;
                }
            stages.emplace_back(stage, ms);
        }
        fn print(int passes) const -> void
        {
            if (!on || passes <= 0)
                return;
            double total = 0;
            for (const auto &s : stages)
                total += s.second;
            std::printf("profile, ms a pass over %d passes (%.1f in all, %lld "
                        "marks a pass):\n",
                        passes, total / passes, marks / passes);
            for (const auto &s : stages)
                std::printf("  %-22s %7.2f  %4.1f%%\n", s.first.c_str(),
                            s.second / passes, 100 * s.second / total);
        }

    } g_profile, g_timing;

    struct stamps_t
    {
        bool on = false, armed = false;
        std::vector<cudaEvent_t> events;
        std::vector<int> stage_of;
        std::vector<std::pair<std::string, double>> stages;
        int passes = 0;
        fn mark(const char *stage, cudaStream_t stream) -> void
        {
            if (!armed)
                return;
            cudaEvent_t e;
            cuda_ok(cudaEventCreate(&e), "cudaEventCreate");
            cuda_ok(cudaEventRecord(e, stream), "cudaEventRecord");
            size_t i = 0;
            while (i < stages.size() && stages[i].first != stage)
                ++i;
            if (i == stages.size())
                stages.emplace_back(stage, 0.0);
            events.push_back(e);
            stage_of.push_back((int)i);
        }

        fn collect() -> void
        {
            if (!events.empty())
                cuda_ok(cudaEventSynchronize(events.back()), "stamps");
            for (size_t i = 1; i < events.size(); ++i)
            {
                float ms = 0;
                cuda_ok(cudaEventElapsedTime(&ms, events[i - 1], events[i]),
                        "cudaEventElapsedTime");
                stages[stage_of[i]].second += ms;
            }
            ++passes;
        }
        fn print() const -> void
        {
            if (!passes)
                return;
            double total = 0;
            for (const auto &s : stages)
                total += s.second;
            std::printf(
                "stamps, ms a pass over %d passes (%.2f in all, %zu events):\n",
                passes, total / passes, events.size());
            for (const auto &s : stages)
                std::printf("  %-26s %7.2f  %4.1f%%\n", s.first.c_str(),
                            s.second / passes, 100 * s.second / total);
        }
    } g_stamps;

    fn stage(const char *name, cudaStream_t stream) -> void
    {
        g_profile.mark(name, stream);
        g_stamps.mark(name, stream);
    }

    bool g_trace = false;

    bool g_check = false;
    fn trace(const char *name, int slot, const float *data, size_t count,
             cudaStream_t stream) -> void
    {
        if (!g_trace)
            return;
        cuda_ok(cudaStreamSynchronize(stream), "trace");
        std::vector<float> h(count);
        cuda_ok(cudaMemcpy(h.data(), data, count * sizeof(float),
                           cudaMemcpyDeviceToHost),
                "trace");
        double sum = 0;
        for (float v : h)
            sum += v;
        std::printf("trace %s-%d: sum %.6f first %.6f %.6f %.6f\n", name, slot, sum,
                    h[0], h[1], h[2]);
    }

    fn trace_slot(const hparams &hp, int layer_i) -> int
    {
        if (!hp.in_core(layer_i))
            return hp.layer_of(layer_i);
        const int pass = hp.pass_of(layer_i), ip = hp.layer_of(layer_i);
        return pass == 0
                   ? ip
                   : hp.n_layer + (pass - 1) * hp.n_core() + (ip - hp.core_start);
    }

    fn skipped(char part) -> bool
    {
        static const std::string skip = []
        {
            const char *v = std::getenv("LITOR_INK_SKIP");
            return v ? v : "";
        }();
        return skip.find(part) != std::string::npos;
    }

    fn fused(char part) -> bool
    {
        static const std::string off = []
        {
            const char *v = std::getenv("LITOR_INK_UNFUSE");
            return v ? v : "";
        }();
        return g_fuse && off.find(part) == std::string::npos;
    }
}
