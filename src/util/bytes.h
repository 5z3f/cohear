#pragma once

#include <bit>
#include <concepts>
#include <cstdint>
#include <cstring>

// reading and writing integers of a fixed byte order from unaligned memory (file headers, sample data)
namespace cohear::bytes
{
    // the little-endian T at `p`
    template <std::integral T>
    [[nodiscard]] T load_le(const void *p) noexcept
    {
        T value;
        std::memcpy(&value, p, sizeof value);
        if constexpr (std::endian::native == std::endian::big)
            value = std::byteswap(value);
        return value;
    }

    // the little-endian signed 24-bit integer at `p` (24-bit PCM)
    [[nodiscard]] inline std::int32_t load_i24_le(const void *p) noexcept
    {
        const auto *b = static_cast<const std::uint8_t *>(p);
        const std::uint32_t raw = static_cast<std::uint32_t>(b[0]) | static_cast<std::uint32_t>(b[1]) << 8 |
            static_cast<std::uint32_t>(b[2]) << 16;
        // sign-extend from bit 23
        return static_cast<std::int32_t>(raw << 8) >> 8;
    }

    // the T at `p`, in native byte order (floats in files written on the same kind of machine)
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] T load(const void *p) noexcept
    {
        T value;
        std::memcpy(&value, p, sizeof value);
        return value;
    }
}
