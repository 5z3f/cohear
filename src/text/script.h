#pragma once

#include <string_view>

// Chinese and Japanese text: written without spaces, so chunks join without them and words are timed per token
namespace cohear
{
    // the processor's _is_chinese_or_japanese_char: CJK ideographs and kana
    [[nodiscard]] bool is_chinese_or_japanese(char32_t c) noexcept;

    // whether most letters of `text` are Chinese characters or kana
    [[nodiscard]] bool is_chinese_or_japanese_script(std::string_view text);

    // Chinese or Japanese by its language code, or, with the language detected (empty), by its script
    [[nodiscard]] bool written_without_spaces(std::string_view language, std::string_view text);
}
