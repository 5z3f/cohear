#pragma once

#include <optional>
#include <string>
#include <string_view>

// string helpers shared by the library and the tools
namespace cohear
{
    // `text` with every `from` replaced by `to`, left to right; an empty `from` changes nothing
    [[nodiscard]] std::string replace_all(std::string_view text, std::string_view from, std::string_view to);

    // a whole decimal int, or nullopt (empty, other characters, out of range)
    [[nodiscard]] std::optional<int> parse_int(std::string_view text) noexcept;
}
