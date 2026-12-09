#include "io/wav.h"

#include "util/bytes.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>

namespace cohear
{
    namespace
    {
        // one sample of the given encoding as a float in [-1, 1]
        [[nodiscard]] float read_sample(const std::uint8_t *p, int bits, bool is_float) noexcept
        {
            switch (bits)
            {
                case 8: return (static_cast<float>(p[0]) - 128.0f) / 128.0f;
                case 16: return static_cast<float>(bytes::load_le<std::int16_t>(p)) / 32768.0f;
                case 24: return static_cast<float>(bytes::load_i24_le(p)) / 8388608.0f;
                case 32:
                    if (is_float)
                        return bytes::load<float>(p);
                    return static_cast<float>(static_cast<double>(bytes::load_le<std::int32_t>(p)) / 2147483648.0);
                case 64: return static_cast<float>(bytes::load<double>(p));
                default: return 0.0f;
            }
        }
    }

    result<audio> parse_wav(std::span<const std::uint8_t> file)
    {
        const auto fail = [](std::string why) { return std::unexpected(error{std::move(why)}); };
        if (file.size() < 12 || std::memcmp(file.data(), "RIFF", 4) != 0 || std::memcmp(file.data() + 8, "WAVE", 4) != 0)
            return fail("not a RIFF/WAVE file");

        std::uint16_t format = 0;
        std::uint16_t channels = 0;
        std::uint32_t rate = 0;
        std::uint16_t bits = 0;
        const std::uint8_t *data = nullptr;
        std::size_t data_size = 0;
        for (std::size_t pos = 12; pos + 8 <= file.size();)
        {
            const std::string_view id(reinterpret_cast<const char *>(file.data() + pos), 4);
            const std::size_t size = bytes::load_le<std::uint32_t>(file.data() + pos + 4);
            const std::size_t body = pos + 8;
            const std::size_t available = file.size() - body;
            if (id == "fmt ")
            {
                if (size < 16 || size > available)
                    return fail("bad fmt chunk");
                format = bytes::load_le<std::uint16_t>(file.data() + body);
                channels = bytes::load_le<std::uint16_t>(file.data() + body + 2);
                rate = bytes::load_le<std::uint32_t>(file.data() + body + 4);
                bits = bytes::load_le<std::uint16_t>(file.data() + body + 14);
                // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the format code
                if (format == 0xFFFE && size >= 26)
                    format = bytes::load_le<std::uint16_t>(file.data() + body + 24);
            }
            else if (id == "data")
            {
                data = file.data() + body;
                // streamed files may say 0 or more than they hold
                data_size = size == 0 ? available : std::min(size, available);
            }
            if (data != nullptr && channels != 0)
                break;
            pos = body + size + (size & 1);
        }
        if (channels == 0 || rate == 0)
            return fail("WAV without a fmt chunk");
        if (data == nullptr)
            return fail("WAV without a data chunk");
        const bool is_float = format == 3;
        const bool supported = is_float ? (bits == 32 || bits == 64)
                                        : (format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32));
        if (!supported)
            return fail(std::format("unsupported WAV encoding (format {}, {} bits)", format, bits));

        const std::size_t sample_bytes = bits / 8u;
        const std::size_t frame_bytes = channels * sample_bytes;
        const std::size_t frames = data_size / frame_bytes;
        audio out;
        out.sample_rate = static_cast<int>(rate);
        out.samples.resize(frames);
        for (std::size_t f = 0; f < frames; ++f)
        {
            const std::uint8_t *p = data + f * frame_bytes;
            float sum = 0.0f;
            for (std::uint16_t c = 0; c < channels; ++c)
                sum += read_sample(p + c * sample_bytes, bits, is_float);
            out.samples[f] = channels == 1 ? sum : sum / static_cast<float>(channels);
        }
        return out;
    }

    result<audio> read_wav(const std::filesystem::path &path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            return std::unexpected(error{std::format("cannot open {}", path.string())});
        const std::vector<std::uint8_t> contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        auto parsed = parse_wav(contents);
        if (!parsed)
            return std::unexpected(error{std::format("{}: {}", path.string(), parsed.error().message)});
        return parsed;
    }
}
