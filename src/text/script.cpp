#include "text/script.h"

#include "text/unicode.h"

namespace cohear
{
    bool is_chinese_or_japanese(char32_t c) noexcept
    {
        return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
            (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) ||
            (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F) || (c >= 0x3040 && c <= 0x30FF) ||
            (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F);
    }

    bool is_chinese_or_japanese_script(std::string_view text)
    {
        std::size_t letters = 0;
        std::size_t cjk = 0;
        for (std::size_t i = 0; i < text.size();)
        {
            const char32_t c = unicode::next(text, i);
            if (!unicode::is_letter(c))
                continue;
            ++letters;
            cjk += is_chinese_or_japanese(c) ? 1 : 0;
        }
        return 2 * cjk > letters;
    }

    bool written_without_spaces(std::string_view language, std::string_view text)
    {
        if (language == "ja" || language == "zh")
            return true;
        return language.empty() && is_chinese_or_japanese_script(text);
    }
}
