#pragma once

#include "util/bytes.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

// reading the .npy arrays tools/reference/dump_reference.py writes, and comparing tensors against them
namespace cohear::test
{
    struct array
    {
        std::vector<std::int64_t> shape;
        // every dtype is widened to double
        std::vector<double> values;

        [[nodiscard]] std::int64_t dim(std::size_t i) const noexcept
        {
            return i < shape.size() ? shape[i] : 1;
        }

        [[nodiscard]] std::vector<float> floats() const
        {
            std::vector<float> out(values.size());
            for (std::size_t i = 0; i < values.size(); ++i)
                out[i] = static_cast<float>(values[i]);
            return out;
        }
    };

    // little-endian f4, f8, i4 and i8 arrays in C order
    [[nodiscard]] inline std::optional<array> read_npy(const std::filesystem::path &path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            return std::nullopt;
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (bytes.size() < 10 || std::string(bytes.data() + 1, 5) != "NUMPY")
            return std::nullopt;
        const int major = static_cast<unsigned char>(bytes[6]);
        const std::size_t header_length = major == 1 ? bytes::load_le<std::uint16_t>(bytes.data() + 8)
                                                     : bytes::load_le<std::uint32_t>(bytes.data() + 8);
        const std::size_t header_start = major == 1 ? 10 : 12;
        const std::string header(bytes.data() + header_start, header_length);
        if (header.find("'fortran_order': False") == std::string::npos)
            return std::nullopt;

        const std::size_t descr = header.find("'descr': '") + 10;
        const std::string type = header.substr(descr, header.find('\'', descr) - descr);
        array out;
        const std::size_t open = header.find('(', header.find("'shape'"));
        const std::size_t close = header.find(')', open);
        for (std::size_t at = open + 1; at < close;)
        {
            const std::size_t comma = std::min(header.find(',', at), close);
            const std::string dim = header.substr(at, comma - at);
            if (dim.find_first_not_of(' ') != std::string::npos)
                out.shape.push_back(std::stoll(dim));
            at = comma + 1;
        }
        std::int64_t count = 1;
        for (const std::int64_t d : out.shape)
            count *= d;

        const char *data = bytes.data() + header_start + header_length;
        const std::size_t size = type == "<f4" || type == "<i4" ? 4 : 8;
        if (bytes.size() < header_start + header_length + static_cast<std::size_t>(count) * size)
            return std::nullopt;
        out.values.resize(static_cast<std::size_t>(count));
        for (std::size_t i = 0; i < out.values.size(); ++i)
        {
            const char *p = data + i * size;
            if (type == "<f4")
                out.values[i] = bytes::load<float>(p);
            else if (type == "<f8")
                out.values[i] = bytes::load<double>(p);
            else if (type == "<i4")
                out.values[i] = bytes::load_le<std::int32_t>(p);
            else if (type == "<i8")
                out.values[i] = static_cast<double>(bytes::load_le<std::int64_t>(p));
            else
                return std::nullopt;
        }
        return out;
    }

    struct difference
    {
        // largest |a - b|
        double max_abs = 0.0;
        // largest |a - b| over the largest |b|: an error relative to the tensor's scale
        double max_rel = 0.0;
        // ||a - b|| / ||b||
        double norm_rel = 0.0;
    };

    [[nodiscard]] inline difference compare(const float *a, const array &expected, std::size_t count)
    {
        difference d;
        double scale = 0.0;
        double diff_squares = 0.0;
        double squares = 0.0;
        for (std::size_t i = 0; i < count; ++i)
        {
            const double e = expected.values[i];
            const double delta = std::abs(static_cast<double>(a[i]) - e);
            d.max_abs = std::max(d.max_abs, delta);
            scale = std::max(scale, std::abs(e));
            diff_squares += delta * delta;
            squares += e * e;
        }
        d.max_rel = scale > 0.0 ? d.max_abs / scale : d.max_abs;
        d.norm_rel = squares > 0.0 ? std::sqrt(diff_squares / squares) : std::sqrt(diff_squares);
        return d;
    }
}
