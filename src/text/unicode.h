#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// the bits of Unicode the text handling needs, from tables generated out of the reference's own Python and tokenizers
// (tools/reference/make_unicode_tables.py)
namespace cohear::unicode
{
    // the length of the valid UTF-8 sequence at text[i] (lead byte and continuation bytes), or 0
    [[nodiscard]] std::size_t sequence_length(std::string_view text, std::size_t i) noexcept;
    // the code point at text[i], moving i past it; a byte that starts no valid UTF-8 sequence reads as U+FFFD
    [[nodiscard]] char32_t next(std::string_view text, std::size_t &i) noexcept;
    void append(std::string &out, char32_t c);
    [[nodiscard]] std::u32string decode(std::string_view text);
    [[nodiscard]] std::string encode(std::u32string_view text);

    // general category as its two-letter name ("Lu", "Po", "Cn" for unassigned)
    [[nodiscard]] std::string_view category(char32_t c) noexcept;
    [[nodiscard]] bool is_letter(char32_t c) noexcept;
    [[nodiscard]] int combining_class(char32_t c) noexcept;

    // the classes of the alignment tokenizer's normalizer, as the tokenizers library matches them
    // [\s\x{1C}-\x{1F}]
    [[nodiscard]] bool is_regex_space(char32_t c) noexcept;
    // [\p{C}\p{P}\p{S}]
    [[nodiscard]] bool is_regex_other(char32_t c) noexcept;
    // [\p{Nd}\p{No}]
    [[nodiscard]] bool is_regex_digit(char32_t c) noexcept;
    // what its Strip trims: the White_Space property
    [[nodiscard]] bool is_white_space(char32_t c) noexcept;

    // Python's unicodedata.normalize("NFKC", text) and str.casefold()
    [[nodiscard]] std::u32string nfkc(std::u32string_view text);
    [[nodiscard]] std::u32string casefold(std::u32string_view text);

    // where the extended grapheme cluster that starts at text[start] ends (UAX #29 without its emoji and Indic
    // conjunct rules: a ZWJ or an extending mark stays with what precedes it all the same)
    [[nodiscard]] std::size_t grapheme_end(std::u32string_view text, std::size_t start) noexcept;
}
