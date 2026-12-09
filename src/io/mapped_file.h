#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace cohear
{
    // read-only memory mapping of a whole file
    class mapped_file
    {
    public:
        mapped_file() = default;
        ~mapped_file();
        mapped_file(mapped_file &&other) noexcept;
        mapped_file &operator=(mapped_file &&other) noexcept;
        mapped_file(const mapped_file &) = delete;
        mapped_file &operator=(const mapped_file &) = delete;

        // nullopt with `error` set when the file is missing, empty or cannot be mapped
        [[nodiscard]] static std::optional<mapped_file> open(const std::filesystem::path &path, std::string *error);

        [[nodiscard]] const std::uint8_t *data() const noexcept
        {
            return data_;
        }
        [[nodiscard]] std::size_t size() const noexcept
        {
            return size_;
        }

        // drops the pages of [data, data + bytes) from this process's memory; they are read again from the file if
        // touched later. Loading calls it on each tensor once it is copied, so the file and the copies are never all
        // resident at once
        void release(const void *data, std::size_t bytes) const noexcept;

    private:
        void close() noexcept;

        const std::uint8_t *data_ = nullptr;
        std::size_t size_ = 0;
#ifdef _WIN32
        void *file_ = nullptr;
        void *mapping_ = nullptr;
#endif
    };
}
