#include "io/safetensors.h"

#include "util/bytes.h"
#include "util/json.h"

#include <algorithm>
#include <cstring>
#include <format>

namespace cohear
{
    namespace
    {
        [[nodiscard]] std::string shape_string(std::span<const std::int64_t> shape)
        {
            std::string out = "[";
            for (std::size_t i = 0; i < shape.size(); ++i)
                out += std::format("{}{}", i ? ", " : "", shape[i]);
            return out + "]";
        }

        [[nodiscard]] std::size_t dtype_size(dtype type) noexcept
        {
            switch (type)
            {
                case dtype::f32: return 4;
                case dtype::f16:
                case dtype::bf16: return 2;
                case dtype::i64: return 8;
                default: return 0;
            }
        }

        [[nodiscard]] dtype parse_dtype(std::string_view name) noexcept
        {
            if (name == "F32")
                return dtype::f32;
            if (name == "F16")
                return dtype::f16;
            if (name == "BF16")
                return dtype::bf16;
            if (name == "I64")
                return dtype::i64;
            return dtype::other;
        }
    }

    std::int64_t tensor_view::numel() const noexcept
    {
        std::int64_t count = 1;
        for (const std::int64_t dim : shape)
            count *= dim;
        return count;
    }

    float f16_to_f32(std::uint16_t bits) noexcept
    {
        const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000) << 16;
        const std::uint32_t exponent = (bits >> 10) & 0x1F;
        std::uint32_t mantissa = bits & 0x3FF;
        if (exponent == 31)
            return std::bit_cast<float>(sign | 0x7F800000 | (mantissa << 13));
        if (exponent != 0)
            return std::bit_cast<float>(sign | ((exponent + 127 - 15) << 23) | (mantissa << 13));
        if (mantissa == 0)
            return std::bit_cast<float>(sign);
        // subnormal: normalize the mantissa
        int shift = 0;
        while ((mantissa & 0x400) == 0)
        {
            mantissa <<= 1;
            ++shift;
        }
        mantissa &= 0x3FF;
        return std::bit_cast<float>(sign | (static_cast<std::uint32_t>(127 - 15 - shift + 1) << 23) | (mantissa << 13));
    }

    std::uint16_t f32_to_bf16(float value) noexcept
    {
        std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
        bits += 0x7FFF + ((bits >> 16) & 1);
        return static_cast<std::uint16_t>(bits >> 16);
    }

    result<safetensors> safetensors::open(const std::filesystem::path &path)
    {
        const auto fail = [&](std::string why) { return std::unexpected(error{std::format("{}: {}", path.string(), why)}); };

        std::string why;
        auto file = mapped_file::open(path, &why);
        if (!file)
            return std::unexpected(error{why});
        if (file->size() < 8)
            return fail("too small for safetensors");
        const auto header_size = bytes::load_le<std::uint64_t>(file->data());
        if (header_size > file->size() - 8)
            return fail("bad header size");

        const std::string_view header(reinterpret_cast<const char *>(file->data() + 8), header_size);
        json::parse_error parse_failure;
        const auto root = json::parse(header, &parse_failure);
        if (!root || !root->is_object())
            return fail(std::format("bad header: {}", parse_failure.message));

        safetensors out;
        out.path_ = path;
        const std::uint8_t *payload = file->data() + 8 + header_size;
        const std::size_t payload_size = file->size() - 8 - header_size;
        for (const auto &[name, entry] : root->as_object())
        {
            if (name == "__metadata__")
                continue;
            const json::value *type = entry.find("dtype");
            const json::value *shape = entry.find("shape");
            const json::value *offsets = entry.find("data_offsets");
            if (type == nullptr || shape == nullptr || offsets == nullptr || offsets->as_array().size() != 2)
                return fail(std::format("tensor {} has a malformed entry", name));

            tensor_view view;
            view.dtype = parse_dtype(type->as_string());
            for (const json::value &dim : shape->as_array())
                view.shape.push_back(dim.as_int(-1));
            const auto begin = static_cast<std::size_t>(offsets->as_array()[0].as_int(-1));
            const auto end = static_cast<std::size_t>(offsets->as_array()[1].as_int(-1));
            if (begin > end || end > payload_size)
                return fail(std::format("tensor {} lies outside the file", name));
            view.data = payload + begin;
            view.bytes = end - begin;
            const std::size_t element = dtype_size(view.dtype);
            if (element != 0 && view.bytes != static_cast<std::size_t>(view.numel()) * element)
                return fail(std::format("tensor {} has {} bytes for shape {}", name, view.bytes, shape_string(view.shape)));
            out.tensors_.emplace(name, std::move(view));
        }
        out.file_ = std::move(*file);
        return out;
    }

    result<const tensor_view *> safetensors::get(std::string_view name, std::initializer_list<std::int64_t> shape) const
    {
        const auto it = tensors_.find(name);
        if (it == tensors_.end())
            return std::unexpected(error{std::format("{}: no tensor {}", path_.string(), name)});
        const tensor_view &view = it->second;
        if (shape.size() != 0 && !std::ranges::equal(shape, view.shape))
        {
            return std::unexpected(error{std::format("{}: tensor {} has shape {}, expected {}", path_.string(), name,
                shape_string(view.shape), shape_string(std::vector<std::int64_t>(shape)))});
        }
        return &view;
    }

    result<std::span<const std::uint16_t>> safetensors::bf16(std::string_view name,
        std::initializer_list<std::int64_t> shape) const
    {
        const auto view = get(name, shape);
        if (!view)
            return std::unexpected(view.error());
        if ((*view)->dtype != dtype::bf16)
            return std::unexpected(error{std::format("{}: tensor {} is not bfloat16", path_.string(), name)});
        return std::span(reinterpret_cast<const std::uint16_t *>((*view)->data), static_cast<std::size_t>((*view)->numel()));
    }

    void safetensors::release(std::string_view name) const noexcept
    {
        if (const auto it = tensors_.find(name); it != tensors_.end())
            file_.release(it->second.data, it->second.bytes);
    }

    result<std::vector<float>> safetensors::f32(std::string_view name, std::initializer_list<std::int64_t> shape) const
    {
        const auto view = get(name, shape);
        if (!view)
            return std::unexpected(view.error());
        const tensor_view &t = **view;
        const auto count = static_cast<std::size_t>(t.numel());
        std::vector<float> out(count);
        switch (t.dtype)
        {
            case dtype::f32: std::memcpy(out.data(), t.data, count * 4); break;
            case dtype::bf16:
            case dtype::f16:
                for (std::size_t i = 0; i < count; ++i)
                {
                    const auto bits = bytes::load_le<std::uint16_t>(t.data + 2 * i);
                    out[i] = t.dtype == dtype::bf16 ? bf16_to_f32(bits) : f16_to_f32(bits);
                }
                break;
            default: return std::unexpected(error{std::format("{}: tensor {} is not a float tensor", path_.string(), name)});
        }
        return out;
    }
}
