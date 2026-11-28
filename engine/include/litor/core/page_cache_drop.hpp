#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace litor::core
{

    inline std::atomic<bool> &arena_cache_drop_flag()
    {
        static std::atomic<bool> f{false};
        return f;
    }

    namespace page_cache_drop
    {

        inline bool off_by_env()
        {
            const char *e = std::getenv("LITOR_NO_ARENA_CACHE_DROP");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }

        inline bool enabled()
        {
#if defined(__linux__)
            return arena_cache_drop_flag().load(std::memory_order_relaxed) && !off_by_env();
#else
            return false;
#endif
        }

        inline std::atomic<uint64_t> &advised_bytes()
        {
            static std::atomic<uint64_t> n{0};
            return n;
        }

        inline bool drop_range(int fd, uint64_t off, uint64_t len)
        {
#if defined(__linux__)
            if (fd < 0 || len == 0)
                return false;
            if (::posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED) != 0)
                return false;
            advised_bytes().fetch_add(len, std::memory_order_relaxed);
            return true;
#else
            (void)fd;
            (void)off;
            (void)len;
            return false;
#endif
        }

        inline bool drop_file(const std::string &path)
        {
#if defined(__linux__)
            if (path.empty())
                return false;
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0)
                return false;
            const bool ok = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
            ::close(fd);
            return ok;
#else
            (void)path;
            return false;
#endif
        }

        inline uint64_t meminfo_bytes(const char *key)
        {
#if defined(__linux__)
            std::FILE *f = std::fopen("/proc/meminfo", "r");
            if (f == nullptr)
                return 0;
            char line[256];
            const size_t n = std::strlen(key);
            uint64_t v = 0;
            while (std::fgets(line, sizeof line, f) != nullptr)
            {
                if (std::strncmp(line, key, n) == 0 && line[n] == ':')
                {
                    v = (uint64_t)std::strtoull(line + n + 1, nullptr, 10) * 1024ull;
                    break;
                }
            }
            std::fclose(f);
            return v;
#else
            (void)key;
            return 0;
#endif
        }

        struct Outcome
        {
            size_t files = 0;
            size_t failed = 0;
            uint64_t advised_behind = 0;
            uint64_t cached_before = 0;
            uint64_t cached_after = 0;
            double ms = 0.0;
        };

        inline Outcome give_back(const std::vector<std::string> &files)
        {
            Outcome o;
            o.advised_behind = advised_bytes().load(std::memory_order_relaxed);
            o.cached_before = meminfo_bytes("Cached");
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::string> seen;
            for (const std::string &p : files)
            {
                if (p.empty())
                    continue;
                bool dup = false;
                for (const std::string &s : seen)
                    dup = dup || s == p;
                if (dup)
                    continue;
                seen.push_back(p);
                ++o.files;
                if (!drop_file(p))
                    ++o.failed;
            }
            o.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            o.cached_after = meminfo_bytes("Cached");
            return o;
        }

        inline std::string draft_line(const Outcome &o)
        {
            const double gib = 1073741824.0;
            const uint64_t after_call = o.cached_before > o.cached_after ? o.cached_before - o.cached_after : 0;
            if (o.advised_behind == 0 && after_call == 0)
                return std::string();
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "the model files' cached pages were given back after the expert load: %.1f GiB asked back during the read, %.1f GiB "
                          "by the call after it (%.0f ms); the file cache is %.1f GiB now (LITOR_NO_ARENA_CACHE_DROP=1 keeps it)",
                          (double)o.advised_behind / gib, (double)after_call / gib, o.ms, (double)o.cached_after / gib);
            return std::string(buf);
        }

    }
}
