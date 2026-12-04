#pragma once

#include "base.h"

namespace
{

    struct elastic_t
    {
        u8 *base = nullptr;
        size_t reserved = 0, mapped = 0, chunk = 0;
#ifdef LITOR_INK_VMM
        std::vector<CUmemGenericAllocationHandle> chunks;

        static fn vram() -> CUmemAllocationProp
        {
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = 0;
            return prop;
        }
        static fn ok(CUresult r, const char *what) -> void
        {
            if (r == CUDA_SUCCESS)
                return;
            const char *text = nullptr;
            cuGetErrorString(r, &text);
            throw std::runtime_error(std::string(what) + ": " + (text ? text : "?"));
        }

        static fn supported() -> bool
        {
            CUdevice dev;
            int on = 0;
            return cuDeviceGet(&dev, 0) == CUDA_SUCCESS && cuDeviceGetAttribute(&on, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && on;
        }

        fn reserve(size_t bytes, size_t chunk_bytes) -> void
        {
            const CUmemAllocationProp prop = vram();
            size_t step = 0;
            ok(cuMemGetAllocationGranularity(&step, &prop,
                                             CU_MEM_ALLOC_GRANULARITY_MINIMUM),
               "cuMemGetAllocationGranularity");
            chunk = (chunk_bytes + step - 1) / step * step;
            reserved = (std::max<size_t>(bytes, 1) + chunk - 1) / chunk * chunk;
            CUdeviceptr at = 0;
            ok(cuMemAddressReserve(&at, reserved, 0, 0, 0), "cuMemAddressReserve");
            base = reinterpret_cast<u8 *>(static_cast<uintptr_t>(at));
        }

        fn resize(size_t bytes) -> bool
        {
            const size_t want =
                std::min(reserved, (bytes + chunk - 1) / chunk * chunk);
            const CUmemAllocationProp prop = vram();
            CUmemAccessDesc access{};
            access.location = prop.location;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            while (mapped < want)
            {
                const CUdeviceptr at =
                    static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(base)) + mapped;
                CUmemGenericAllocationHandle h;
                if (cuMemCreate(&h, chunk, &prop, 0) != CUDA_SUCCESS)
                    return false;
                if (cuMemMap(at, chunk, 0, h, 0) != CUDA_SUCCESS)
                {
                    cuMemRelease(h);
                    return false;
                }
                ok(cuMemSetAccess(at, chunk, &access, 1), "cuMemSetAccess");
                chunks.push_back(h);
                mapped += chunk;
            }
            while (mapped > want)
            {
                mapped -= chunk;
                ok(cuMemUnmap(
                       static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(base)) + mapped,
                       chunk),
                   "cuMemUnmap");
                ok(cuMemRelease(chunks.back()), "cuMemRelease");
                chunks.pop_back();
            }
            return true;
        }

        fn release() -> void
        {
            if (!base)
                return;
            resize(0);
            ok(cuMemAddressFree(
                   static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(base)),
                   reserved),
               "cuMemAddressFree");
            base = nullptr;
            reserved = mapped = chunk = 0;
        }
#else
        static fn supported() -> bool
        {
            return false;
        }
        fn reserve(size_t, size_t) -> void
        {
            throw std::runtime_error(
                "built without CUDA's virtual memory management");
        }
        fn resize(size_t) -> bool
        {
            return false;
        }
        fn release() -> void
        {
            base = nullptr;
            reserved = mapped = chunk = 0;
        }
#endif

        fn short_of(size_t bytes) const -> size_t
        {
            if (!chunk)
                return 0;
            const size_t want =
                std::min(reserved, (bytes + chunk - 1) / chunk * chunk);
            return want > mapped ? want - mapped : 0;
        }
    };
}
