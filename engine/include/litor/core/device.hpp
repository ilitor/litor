#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace litor::core
{

    struct DeviceInfo
    {
        std::string name;
        int cc_major = 0, cc_minor = 0;
        uint64_t total_bytes = 0;
        int multi_processor_count = 0;
        std::string arch;
    };

    const char *compiled_gpu_archs();

    int device_count();
    int primary_device();

    std::string device_code_error();

    class CudaError : public std::runtime_error
    {
    public:
        CudaError(const std::string &what, int code) : std::runtime_error(what), code_(code) {}
        int code() const { return code_; }

    private:
        int code_;
    };

    class DeviceArena
    {
    public:
        ~DeviceArena();
        DeviceArena(const DeviceArena &) = delete;
        DeviceArena &operator=(const DeviceArena &) = delete;

        uint64_t capacity() const { return capacity_; }
        uint64_t used() const { return used_; }
        uint64_t peak() const { return used_; }
        void *base() const { return base_; }

    private:
        void *base_ = nullptr;
        uint64_t capacity_ = 0, used_ = 0;
        int ordinal_ = 0;
        bool poison_ = false;
    };

}
