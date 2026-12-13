#pragma once

#include "litor/artifact/gguf_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace qwen4
{
    using u8 = std::uint8_t;
    using u16 = std::uint16_t;
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;
    using i8 = std::int8_t;
    using i32 = std::int32_t;
    using i64 = std::int64_t;

    il fn f16_to_f32(u16 h) noexcept -> float
    {
        const u32 s = (u32)(h >> 15) << 31;
        u32 e = (h >> 10) & 31u;
        u32 m = h & 1023u;
        u32 u = 0;
        if (e == 0)
        {
            if (m == 0)
                u = s;
            else
            {
                e = 127 - 14;
                while ((m & 1024u) == 0)
                {
                    m <<= 1;
                    --e;
                }
                m &= 1023u;
                u = s | (e << 23) | (m << 13);
            }
        }
        else if (e == 31)
            u = s | 0x7f800000u | (m << 13);
        else
            u = s | ((e + (127 - 15)) << 23) | (m << 13);
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    }

    il fn bf16_to_f32_host(u16 b) noexcept -> float
    {
        const u32 u = (u32)b << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    }

    il fn fp8_e4m3_to_f32(u8 v) noexcept -> float
    {
        const int sign = (v >> 7) & 1;
        const int exp = (v >> 3) & 15;
        const int man = v & 7;
        float r = 0.0f;
        if (exp == 0)
            r = std::ldexp((float)man, -9);
        else if (exp == 15 && man == 7)
            r = 0.0f;
        else
            r = std::ldexp((float)(8 + man), exp - 10);
        return sign ? -r : r;
    }

    il fn ple_row_bytes_for(u32 type, int dim) -> u32
    {
        switch (type)
        {
        case 0:
            return (u32)(dim * 4);
        case 1:
        case 30:
            return (u32)(dim * 2);
        case 7:
            return (u32)((dim / 32) * 24);
        case 8:
            return (u32)((dim / 32) * 34);
        case 20:
            return (u32)((dim / 32) * 18);
        case 24:
        case 43:
            return (u32)dim;
        default:
            throw std::runtime_error("ple: unsupported table type " +
                                     std::to_string(type));
        }
    }

    il fn ple_dequant_row(u32 type, const u8 *src, int dim, float scale,
                          float *dst) -> void
    {
        static constexpr i8 k_iq4nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1,    13,   25,  38,  53,  69,  89,  113};
        if (type == 20)
        {
            const int nb = dim / 32;
            for (int b = 0; b < nb; ++b)
            {
                const u8 *blk = src + (size_t)b * 18;
                u16 dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                const u8 *qs = blk + 2;
                float *o = dst + (size_t)b * 32;
                for (int j = 0; j < 16; ++j)
                {
                    o[j] = d * (float)k_iq4nl[qs[j] & 0x0f];
                    o[j + 16] = d * (float)k_iq4nl[qs[j] >> 4];
                }
            }
            return;
        }
        if (type == 8)
        {
            const int nb = dim / 32;
            for (int b = 0; b < nb; ++b)
            {
                const u8 *blk = src + (size_t)b * 34;
                u16 dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                const auto *qs = reinterpret_cast<const i8 *>(blk + 2);
                float *o = dst + (size_t)b * 32;
                for (int j = 0; j < 32; ++j)
                    o[j] = d * (float)qs[j];
            }
            return;
        }
        if (type == 7)
        {
            const int nb = dim / 32;
            for (int b = 0; b < nb; ++b)
            {
                const u8 *blk = src + (size_t)b * 24;
                u16 dh = 0, mh = 0;
                u32 qh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&mh, blk + 2, 2);
                std::memcpy(&qh, blk + 4, 4);
                const float d = f16_to_f32(dh), m = f16_to_f32(mh);
                const u8 *qs = blk + 8;
                float *o = dst + (size_t)b * 32;
                for (int j = 0; j < 16; ++j)
                {
                    const int x0 = (qs[j] & 0x0f) | (((qh >> j) & 1u) << 4);
                    const int x1 =
                        (qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4);
                    o[j] = (float)x0 * d + m;
                    o[j + 16] = (float)x1 * d + m;
                }
            }
            return;
        }
        if (type == 30)
        {
            const auto *p = reinterpret_cast<const u16 *>(src);
            for (int i = 0; i < dim; ++i)
                dst[i] = bf16_to_f32_host(p[i]);
            return;
        }
        if (type == 1)
        {
            const auto *p = reinterpret_cast<const u16 *>(src);
            for (int i = 0; i < dim; ++i)
                dst[i] = f16_to_f32(p[i]);
            return;
        }
        if (type == 0)
        {
            std::memcpy(dst, src, (size_t)dim * sizeof(float));
            return;
        }
        if (type == 24)
        {
            const auto *p = reinterpret_cast<const i8 *>(src);
            for (int i = 0; i < dim; ++i)
                dst[i] = (float)p[i] * scale;
            return;
        }
        if (type == 43)
        {
            for (int i = 0; i < dim; ++i)
                dst[i] = fp8_e4m3_to_f32(src[i]) * scale;
            return;
        }
    }

    il fn ple_dequant_scaled(u32 type, const u8 *src, int dim, float scale,
                             float *dst) -> void
    {
        ple_dequant_row(type, src, dim, scale, dst);
        if (scale != 1.0f && type != 24 && type != 43)
            for (int i = 0; i < dim; ++i)
                dst[i] *= scale;
    }

    struct ple_consts
    {
        int ngram_size = 3;
        int heads_per_ngram = 8;
        int n_heads = 16;
        int head_dim = 128;
        int conv_kernel = 4;
        i32 eos_id = 248044;
        i32 image_id = 248056;
        std::vector<u64> mult;
        std::vector<u64> vocab;
        std::vector<u64> offset;
    };

    il fn ple_hash_rows(const ple_consts &c, const i32 *tokens,
                        const i32 *prev_oldest, int n_tokens, u32 *out) -> void
    {
        const int ng = c.ngram_size;
        const int n_prev = ng - 1;
        const int per_g = c.heads_per_ngram;
        const int nh = c.n_heads;
        i64 ctx[8] = {};
        for (int i = 0; i < n_tokens; ++i)
        {
            ctx[0] = (i64)tokens[i];
            bool cut = false;
            for (int s = 1; s < ng; ++s)
            {
                const i32 t =
                    cut ? -1 : prev_oldest[i * n_prev + (n_prev - s)];
                cut = cut || t < 0 || t == c.eos_id;
                ctx[s] = cut ? (i64)c.eos_id : (i64)t;
            }
            for (int n = 2; n <= ng; ++n)
            {
                u64 mixed = (u64)ctx[0] * c.mult[0];
                for (int j = 1; j < n; ++j)
                    mixed ^= (u64)ctx[j] * c.mult[j];
                const int base = (n - 2) * per_g;
                for (int g = 0; g < per_g; ++g)
                {
                    const int h = base + g;
                    out[(size_t)i * nh + h] =
                        (u32)(mixed % c.vocab[h] + c.offset[h]);
                }
            }
        }
    }

    struct ple_row_cache
    {
        static constexpr u32 ways = 8;
        static constexpr u32 empty = 0xffffffffu;
        u64 sets = 0;
        u32 rb = 0;
        std::vector<u32> keys;
        std::vector<u8> data;
        std::vector<u8> next;

        fn init(u64 rows, u32 row_bytes) -> void
        {
            rb = row_bytes;
            sets = rows > 0 ? std::max<u64>(1, rows / ways) : 0;
            keys.assign(sets * ways, empty);
            data.assign(sets * ways * rb, 0);
            next.assign(sets, 0);
        }

        static fn mix(u32 r) noexcept -> u64
        {
            const u64 x = (u64)r * 0x9e3779b97f4a7c15ull;
            return x ^ (x >> 29);
        }

        fn find(u32 row) const -> const u8 *
        {
            if (sets == 0)
                return nullptr;
            const u64 s = mix(row) % sets;
            for (u32 w = 0; w < ways; ++w)
                if (keys[s * ways + w] == row)
                    return &data[(s * ways + w) * rb];
            return nullptr;
        }

        fn insert(u32 row, const u8 *bytes) -> void
        {
            if (sets == 0 || find(row) != nullptr)
                return;
            const u64 s = mix(row) % sets;
            const u32 w = next[s];
            next[s] = (u8)((w + 1) % ways);
            keys[s * ways + w] = row;
            std::memcpy(&data[(s * ways + w) * rb], bytes, rb);
        }
    };

    struct ple_reader
    {
        static constexpr u32 page = 4096;

        u32 type = 20;
        int dim = 128;
        int n_heads = 16;
        u32 row_bytes = 72;
        u64 table_offset = 0;
        u64 n_rows = 0;
        u64 table_bytes = 0;
        float scale = 1.0f;
        bool resident = false;

        std::unique_ptr<litor::GgufFile> mapped;
        const u8 *mapped_base = nullptr;

        ple_row_cache cache;
        std::mutex cache_mu;

#ifdef _WIN32
        HANDLE file = INVALID_HANDLE_VALUE;
        std::vector<HANDLE> io_evs;
        std::vector<OVERLAPPED> io_ovs;
#else
        int fd = -1;
#endif
        u8 *slab = nullptr;
        u32 max_inflight = 256;

        std::thread bg_thread;
        std::mutex bg_mu;
        std::condition_variable bg_cv;
        bool bg_stop = false;
        bool bg_pending = false;
        bool bg_done = true;
        std::vector<u32> bg_rows;
        std::vector<float> bg_out;

        u64 stat_hits = 0;
        u64 stat_misses = 0;

        ple_reader() = default;
        ~ple_reader() { close(); }
        ple_reader(const ple_reader &) = delete;
        ple_reader &operator=(const ple_reader &) = delete;

        static fn alloc_aligned(size_t bytes) -> u8 *
        {
#ifdef _WIN32
            return static_cast<u8 *>(
                VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT,
                             PAGE_READWRITE));
#else
            void *p = nullptr;
            return posix_memalign(&p, page, bytes) == 0 ? static_cast<u8 *>(p)
                                                        : nullptr;
#endif
        }

        static fn free_aligned(u8 *p) -> void
        {
            if (!p)
                return;
#ifdef _WIN32
            VirtualFree(p, 0, MEM_RELEASE);
#else
            std::free(p);
#endif
        }

        fn close() -> void
        {
            if (bg_thread.joinable())
            {
                {
                    std::lock_guard<std::mutex> lk(bg_mu);
                    bg_stop = true;
                }
                bg_cv.notify_all();
                bg_thread.join();
            }
#ifdef _WIN32
            for (HANDLE h : io_evs)
                if (h)
                    CloseHandle(h);
            io_evs.clear();
            io_ovs.clear();
            if (file != INVALID_HANDLE_VALUE)
            {
                CloseHandle(file);
                file = INVALID_HANDLE_VALUE;
            }
#else
            if (fd >= 0)
            {
                ::close(fd);
                fd = -1;
            }
#endif
            free_aligned(slab);
            slab = nullptr;
            mapped.reset();
            mapped_base = nullptr;
        }

        fn open(const std::string &path, int head_dim, int heads,
                bool prefer_ram, u64 cache_rows,
                float scale_fallback = 1.0f) -> void
        {
            close();
            dim = head_dim;
            n_heads = heads;
            scale = scale_fallback;
            {
                auto gf = std::make_unique<litor::GgufFile>(path);
                const litor::TensorInfo *ti =
                    gf->find("per_layer_token_embd.weight");
                if (!ti)
                    throw std::runtime_error(
                        "ple: missing per_layer_token_embd.weight in " + path);
                type = ti->type;
                row_bytes = ple_row_bytes_for(type, dim);
                n_rows = ti->shape.size() >= 2 ? ti->shape[1] : 0;
                table_offset = gf->data_start() + ti->offset;
                table_bytes = n_rows * (u64)row_bytes;
                if (const litor::TensorInfo *sc =
                        gf->find("per_layer_token_embd.scale");
                    sc && sc->type == 0)
                {
                    std::memcpy(&scale, gf->tensor_data(*sc), sizeof(float));
                }
                if (prefer_ram)
                {
                    resident = true;
                    mapped = std::move(gf);
                    mapped_base = mapped->tensor_data(*ti);
                }
            }
            if (cache_rows > 0)
                cache.init(cache_rows, row_bytes);
            if (!resident)
            {
                slab = alloc_aligned((size_t)max_inflight * 2 * page);
                if (!slab)
                    throw std::runtime_error("ple: failed aligned slab alloc");
#ifdef _WIN32
                const int wlen = MultiByteToWideChar(
                    CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
                std::wstring wpath((size_t)(wlen > 0 ? wlen : 1), L'\0');
                MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(),
                                    wlen);
                file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                   nullptr, OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING |
                                       FILE_FLAG_OVERLAPPED |
                                       FILE_FLAG_RANDOM_ACCESS,
                                   nullptr);
                if (file == INVALID_HANDLE_VALUE)
                    throw std::runtime_error("ple: CreateFileW failed for " +
                                             path);
                io_evs.resize(max_inflight, nullptr);
                io_ovs.resize(max_inflight);
                for (u32 k = 0; k < max_inflight; ++k)
                    io_evs[k] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#else
                fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
                if (fd < 0)
                    fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0)
                    throw std::runtime_error("ple: open failed for " + path);
#endif
            }
            bg_stop = false;
            bg_pending = false;
            bg_done = true;
            bg_thread = std::thread([this] { bg_worker(); });
        }

        fn pack_resident_raw(const u32 *rows, int total_rows, u8 *dst) const
            -> void
        {
            for (int i = 0; i < total_rows; ++i)
            {
                const u32 r = rows[i];
                u8 *out = dst + (size_t)i * row_bytes;
                if ((u64)r >= n_rows)
                    std::memset(out, 0, row_bytes);
                else
                    std::memcpy(out, mapped_base + (u64)r * row_bytes,
                                row_bytes);
            }
        }

        fn gather_sync(const u32 *rows, int n_tokens, float *out) -> void
        {
            const size_t total = (size_t)n_tokens * n_heads;
            if (resident)
            {
                for (size_t i = 0; i < total; ++i)
                {
                    const u32 r = rows[i];
                    float *dst = out + i * dim;
                    if (r >= n_rows)
                    {
                        std::memset(dst, 0, (size_t)dim * sizeof(float));
                        continue;
                    }
                    ple_dequant_scaled(type, mapped_base + (u64)r * row_bytes,
                                       dim, scale, dst);
                }
                return;
            }
            struct miss_t
            {
                u64 page_off;
                u32 page_len;
                u32 in_page;
                u32 row;
                size_t out_idx;
            };
            std::vector<miss_t> misses;
            misses.reserve(total);
            {
                std::lock_guard<std::mutex> lk(cache_mu);
                for (size_t i = 0; i < total; ++i)
                {
                    const u32 r = rows[i];
                    float *dst = out + i * dim;
                    if (r >= n_rows)
                    {
                        std::memset(dst, 0, (size_t)dim * sizeof(float));
                        continue;
                    }
                    if (const u8 *hit = cache.find(r))
                    {
                        ++stat_hits;
                        ple_dequant_scaled(type, hit, dim, scale, dst);
                        continue;
                    }
                    ++stat_misses;
                    const u64 byte_off = table_offset + (u64)r * row_bytes;
                    const u64 p0 = byte_off & ~(u64)(page - 1);
                    const u32 off = (u32)(byte_off - p0);
                    const u32 len = off + row_bytes > page ? 2 * page : page;
                    misses.push_back({p0, len, off, r, i});
                }
            }
            if (misses.empty())
                return;
            std::sort(misses.begin(), misses.end(),
                      [](const miss_t &a, const miss_t &b)
                      { return a.page_off < b.page_off; });
            struct job_t
            {
                u64 off;
                u32 len;
                size_t m0, m1;
            };
            std::vector<job_t> jobs;
            jobs.reserve(misses.size());
            for (size_t i = 0; i < misses.size();)
            {
                u64 off = misses[i].page_off;
                u32 len = misses[i].page_len;
                size_t j = i + 1;
                while (j < misses.size() && misses[j].page_off == off)
                {
                    if (misses[j].page_len > len)
                        len = misses[j].page_len;
                    ++j;
                }
                jobs.push_back({off, len, i, j});
                i = j;
            }
            for (size_t b0 = 0; b0 < jobs.size(); b0 += max_inflight)
            {
                const size_t bn =
                    std::min<size_t>(max_inflight, jobs.size() - b0);
#ifdef _WIN32
                for (size_t k = 0; k < bn; ++k)
                {
                    ResetEvent(io_evs[k]);
                    std::memset(&io_ovs[k], 0, sizeof(OVERLAPPED));
                    io_ovs[k].Offset =
                        (DWORD)(jobs[b0 + k].off & 0xffffffffull);
                    io_ovs[k].OffsetHigh = (DWORD)(jobs[b0 + k].off >> 32);
                    io_ovs[k].hEvent = io_evs[k];
                    u8 *buf = slab + k * 2 * page;
                    if (!ReadFile(file, buf, jobs[b0 + k].len, nullptr,
                                  &io_ovs[k]))
                    {
                        if (GetLastError() != ERROR_IO_PENDING)
                            SetEvent(io_evs[k]);
                    }
                }
                for (size_t k = 0; k < bn; k += MAXIMUM_WAIT_OBJECTS)
                {
                    const DWORD cnt = (DWORD)std::min<size_t>(
                        MAXIMUM_WAIT_OBJECTS, bn - k);
                    WaitForMultipleObjects(cnt, io_evs.data() + k, TRUE,
                                           INFINITE);
                }
                for (size_t k = 0; k < bn; ++k)
                {
                    DWORD got = 0;
                    if (!GetOverlappedResult(file, &io_ovs[k], &got, FALSE) ||
                        got == 0)
                        throw std::runtime_error("ple: direct NVMe read failed");
                }
#else
                for (size_t k = 0; k < bn; ++k)
                {
                    u8 *buf = slab + k * 2 * page;
                    const ssize_t got = ::pread(fd, buf, jobs[b0 + k].len,
                                                (off_t)jobs[b0 + k].off);
                    if (got <= 0)
                        throw std::runtime_error("ple: pread failed");
                }
#endif
                std::lock_guard<std::mutex> lk(cache_mu);
                for (size_t k = 0; k < bn; ++k)
                {
                    const u8 *buf = slab + k * 2 * page;
                    for (size_t m = jobs[b0 + k].m0; m < jobs[b0 + k].m1; ++m)
                    {
                        const u8 *row_ptr = buf + misses[m].in_page;
                        cache.insert(misses[m].row, row_ptr);
                        ple_dequant_scaled(type, row_ptr, dim, scale,
                                           out + misses[m].out_idx * dim);
                    }
                }
            }
        }

        fn bg_worker() -> void
        {
            std::unique_lock<std::mutex> lk(bg_mu);
            for (;;)
            {
                bg_cv.wait(lk, [&] { return bg_stop || bg_pending; });
                if (bg_stop)
                    return;
                const int nt = (int)(bg_rows.size() / (size_t)n_heads);
                lk.unlock();
                gather_sync(bg_rows.data(), nt, bg_out.data());
                lk.lock();
                bg_pending = false;
                bg_done = true;
                bg_cv.notify_all();
            }
        }

        fn issue_async(const u32 *rows, int n_tokens) -> void
        {
            std::unique_lock<std::mutex> lk(bg_mu);
            bg_cv.wait(lk, [&] { return bg_done; });
            bg_rows.assign(rows, rows + (size_t)n_tokens * n_heads);
            bg_out.resize((size_t)n_tokens * n_heads * dim);
            bg_pending = true;
            bg_done = false;
            bg_cv.notify_one();
        }

        fn collect_async(float *dst, int n_tokens) -> void
        {
            std::unique_lock<std::mutex> lk(bg_mu);
            bg_cv.wait(lk, [&] { return bg_done; });
            std::memcpy(dst, bg_out.data(),
                        (size_t)n_tokens * n_heads * dim * sizeof(float));
        }
    };

}
