#pragma once

#include "io/mapped_file.h"

#include <cohear/cohear.h>

#include <bit>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cohear
{
    enum class dtype : std::uint8_t
    {
        f32,
        f16,
        bf16,
        i64,
        other,
    };

    // a tensor inside the mapped file; valid while the safetensors it came from lives
    struct tensor_view
    {
        cohear::dtype dtype = dtype::other;
        std::vector<std::int64_t> shape;
        const std::uint8_t *data = nullptr;
        std::size_t bytes = 0;

        [[nodiscard]] std::int64_t numel() const noexcept;
    };

    // reads the tensors of a memory-mapped .safetensors file without copying them
    class safetensors
    {
    public:
        [[nodiscard]] static result<safetensors> open(const std::filesystem::path &path);

        [[nodiscard]] bool contains(std::string_view name) const noexcept
        {
            return tensors_.contains(name);
        }
        [[nodiscard]] const std::map<std::string, tensor_view, std::less<>> &tensors() const noexcept
        {
            return tensors_;
        }

        // the tensor, checked against `shape` when one is given
        [[nodiscard]] result<const tensor_view *> get(std::string_view name,
            std::initializer_list<std::int64_t> shape = {}) const;
        // a bfloat16 tensor's raw values
        [[nodiscard]] result<std::span<const std::uint16_t>> bf16(std::string_view name,
            std::initializer_list<std::int64_t> shape = {}) const;
        // drops a tensor's pages from memory once it has been copied (see mapped_file::release)
        void release(std::string_view name) const noexcept;
        // any float tensor widened to float32
        [[nodiscard]] result<std::vector<float>> f32(std::string_view name,
            std::initializer_list<std::int64_t> shape = {}) const;

    private:
        std::filesystem::path path_;
        mapped_file file_;
        std::map<std::string, tensor_view, std::less<>> tensors_;
    };

    [[nodiscard]] inline float bf16_to_f32(std::uint16_t bits) noexcept
    {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    [[nodiscard]] float f16_to_f32(std::uint16_t bits) noexcept;

    // round to nearest even
    [[nodiscard]] std::uint16_t f32_to_bf16(float value) noexcept;
}
