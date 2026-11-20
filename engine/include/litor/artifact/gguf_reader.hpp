#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "litor/artifact/gguf_split.hpp"
#include "litor/artifact/model_family.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace litor
{

    inline const char *ggml_type_name(uint32_t t)
    {
        switch (t)
        {
        case 0:
            return "F32";
        case 1:
            return "F16";
        case 2:
            return "Q4_0";
        case 3:
            return "Q4_1";
        case 6:
            return "Q5_0";
        case 7:
            return "Q5_1";
        case 8:
            return "Q8_0";
        case 9:
            return "Q8_1";
        case 10:
            return "Q2_K";
        case 11:
            return "Q3_K";
        case 12:
            return "Q4_K";
        case 13:
            return "Q5_K";
        case 14:
            return "Q6_K";
        case 15:
            return "Q8_K";
        case 16:
            return "IQ2_XXS";
        case 17:
            return "IQ2_XS";
        case 18:
            return "IQ3_XXS";
        case 19:
            return "IQ1_S";
        case 20:
            return "IQ4_NL";
        case 21:
            return "IQ3_S";
        case 22:
            return "IQ2_S";
        case 23:
            return "IQ4_XS";
        case 24:
            return "I8";
        case 30:
            return "BF16";
        case 34:
            return "TQ1_0";
        case 35:
            return "TQ2_0";
        case 39:
            return "MXFP4";
        case 40:
            return "NVFP4";
        case 41:
            return "Q1_0";
        case 42:
            return "Q2_0";

        case 143:
            return "PTQ1_0";
        case 144:
            return "TQ2_T";
        case 145:
            return "TQK6";
        case 146:
            return "TQK7";
        case 147:
            return "TQP5";
        case 148:
            return "TQP6";
        case 149:
            return "TQP7";
        default:
            return "?";
        }
    }

    inline bool block_geometry(uint32_t t, int &elems, int &bytes)
    {
        switch (t)
        {
        case 0:
            elems = 1;
            bytes = 4;
            return true;
        case 1:
        case 30:
            elems = 1;
            bytes = 2;
            return true;
        case 2:
            elems = 32;
            bytes = 18;
            return true;
        case 3:
            elems = 32;
            bytes = 20;
            return true;
        case 6:
            elems = 32;
            bytes = 22;
            return true;
        case 7:
            elems = 32;
            bytes = 24;
            return true;
        case 8:
            elems = 32;
            bytes = 34;
            return true;
        case 9:
            elems = 32;
            bytes = 36;
            return true;
        case 10:
            elems = 256;
            bytes = 84;
            return true;
        case 11:
            elems = 256;
            bytes = 110;
            return true;
        case 12:
            elems = 256;
            bytes = 144;
            return true;
        case 13:
            elems = 256;
            bytes = 176;
            return true;
        case 14:
            elems = 256;
            bytes = 210;
            return true;
        case 16:
            elems = 256;
            bytes = 66;
            return true;
        case 17:
            elems = 256;
            bytes = 74;
            return true;
        case 18:
            elems = 256;
            bytes = 98;
            return true;
        case 20:
            elems = 32;
            bytes = 18;
            return true;
        case 21:
            elems = 256;
            bytes = 110;
            return true;
        case 22:
            elems = 256;
            bytes = 82;
            return true;
        case 23:
            elems = 256;
            bytes = 136;
            return true;
        case 29:
            elems = 256;
            bytes = 56;
            return true;
        case 24:
            elems = 1;
            bytes = 1;
            return true;
        case 40:
            elems = 64;
            bytes = 36;
            return true;
        case 39:
            elems = 32;
            bytes = 17;
            return true;
        case 42:
            elems = 64;
            bytes = 18;
            return true;

        case 143:
            elems = 128;
            bytes = 28;
            return true;
        case 144:
            elems = 128;
            bytes = 34;
            return true;
        case 145:
            elems = 128;
            bytes = 26;
            return true;
        case 146:
            elems = 128;
            bytes = 30;
            return true;

        case 147:
            elems = 128;
            bytes = 42;
            return true;
        case 148:
            elems = 128;
            bytes = 50;
            return true;
        case 149:
            elems = 128;
            bytes = 58;
            return true;
        default:
            return false;
        }
    }

    class Cursor
    {
    public:
        Cursor(const uint8_t *base, size_t size) : base_(base), size_(size) {}
        void need(size_t n) const
        {
            if (n > size_ - pos_)
                throw std::runtime_error("GGUF: unexpected end of file in header");
        }
        template <class T>
        T read()
        {
            need(sizeof(T));
            T v;
            std::memcpy(&v, base_ + pos_, sizeof(T));
            pos_ += sizeof(T);
            return v;
        }
        std::string str()
        {
            const uint64_t n = read<uint64_t>();
            need((size_t)n);
            std::string s(reinterpret_cast<const char *>(base_ + pos_), (size_t)n);
            pos_ += (size_t)n;
            return s;
        }
        size_t pos() const { return pos_; }

    private:
        const uint8_t *base_;
        size_t size_;
        size_t pos_ = 0;
    };

    class GgufModel
    {
    public:
        explicit GgufModel(const std::vector<std::string> &paths)
        {
            if (paths.empty())
                throw std::runtime_error("GGUF: a model needs at least one shard");
            validate_split();
        }

        static GgufModel open(const std::string &any_shard) { return GgufModel(gguf_split_paths(any_shard)); }

        size_t size() const { return shards_.size(); }

    private:
        void validate_split() const
        {
            const size_t n = shards_.size();
            if (n == 1)
            {
                if (count0 && count0->u > 1)
                    throw std::runtime_error("GGUF: " + shards_[0]->path() + " is shard 1 of " + std::to_string(count0->u) +
                                             ", but it was opened as a whole model");
                return;
            }
        }
    };

}
