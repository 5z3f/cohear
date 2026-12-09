#include "io/mapped_file.h"

#include <format>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cohear
{
    std::optional<mapped_file> mapped_file::open(const std::filesystem::path &path, std::string *error)
    {
        const auto fail = [&](const char *why) -> std::optional<mapped_file> {
            if (error != nullptr)
                *error = std::format("{}: {}", path.string(), why);
            return std::nullopt;
        };
        mapped_file out;
#ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            return fail("cannot open");
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file, &size) || size.QuadPart == 0)
        {
            CloseHandle(file);
            return fail("empty or unreadable");
        }
        HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping == nullptr)
        {
            CloseHandle(file);
            return fail("cannot map");
        }
        void *view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        if (view == nullptr)
        {
            CloseHandle(mapping);
            CloseHandle(file);
            return fail("cannot map");
        }
        out.file_ = file;
        out.mapping_ = mapping;
        out.data_ = static_cast<const std::uint8_t *>(view);
        out.size_ = static_cast<std::size_t>(size.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0)
            return fail("cannot open");
        struct stat info{};
        if (::fstat(fd, &info) != 0 || info.st_size == 0)
        {
            ::close(fd);
            return fail("empty or unreadable");
        }
        void *view = ::mmap(nullptr, static_cast<std::size_t>(info.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (view == MAP_FAILED)
            return fail("cannot map");
        out.data_ = static_cast<const std::uint8_t *>(view);
        out.size_ = static_cast<std::size_t>(info.st_size);
#endif
        return out;
    }

    void mapped_file::release(const void *data, std::size_t bytes) const noexcept
    {
        if (data == nullptr || bytes == 0)
            return;
        // whole pages inside the range only: its first and last page may hold a neighbouring tensor
        constexpr std::uintptr_t page = 4096;
        const auto begin = (reinterpret_cast<std::uintptr_t>(data) + page - 1) & ~(page - 1);
        const auto end = (reinterpret_cast<std::uintptr_t>(data) + bytes) & ~(page - 1);
        if (end <= begin)
            return;
#ifdef _WIN32
        // unlocking pages that are not locked takes them out of the working set
        VirtualUnlock(reinterpret_cast<void *>(begin), end - begin);
#else
        ::madvise(reinterpret_cast<void *>(begin), end - begin, MADV_DONTNEED);
#endif
    }

    void mapped_file::close() noexcept
    {
#ifdef _WIN32
        if (data_ != nullptr)
            UnmapViewOfFile(data_);
        if (mapping_ != nullptr)
            CloseHandle(mapping_);
        if (file_ != nullptr)
            CloseHandle(file_);
        file_ = nullptr;
        mapping_ = nullptr;
#else
        if (data_ != nullptr)
            ::munmap(const_cast<std::uint8_t *>(data_), size_);
#endif
        data_ = nullptr;
        size_ = 0;
    }

    mapped_file::~mapped_file()
    {
        close();
    }

    mapped_file::mapped_file(mapped_file &&other) noexcept
    {
        *this = std::move(other);
    }

    mapped_file &mapped_file::operator=(mapped_file &&other) noexcept
    {
        if (this != &other)
        {
            close();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
            file_ = std::exchange(other.file_, nullptr);
            mapping_ = std::exchange(other.mapping_, nullptr);
#endif
        }
        return *this;
    }
}
