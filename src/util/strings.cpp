#include "util/strings.h"

#include <charconv>
#include <system_error>

namespace cohear
{
    std::string replace_all(std::string_view text, std::string_view from, std::string_view to)
    {
        if (from.empty())
            return std::string(text);
        std::string out;
        for (std::size_t i = 0;;)
        {
            const std::size_t at = text.find(from, i);
            if (at == std::string_view::npos)
            {
                out.append(text.substr(i));
                return out;
            }
            out.append(text.substr(i, at - i));
            out.append(to);
            i = at + from.size();
        }
    }

    std::optional<int> parse_int(std::string_view text) noexcept
    {
        int value = 0;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (text.empty() || ec != std::errc{} || end != text.data() + text.size())
            return std::nullopt;
        return value;
    }
}
