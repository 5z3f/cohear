#include "text/unicode.h"

#include "text/unicode_data.h"

#include <algorithm>
#include <span>

namespace cohear::unicode
{
    namespace
    {
        constexpr char32_t replacement = 0xFFFD;

        // Hangul syllables, decomposed and composed by rule
        constexpr char32_t hangul_base = 0xAC00;
        constexpr char32_t lead_base = 0x1100;
        constexpr char32_t vowel_base = 0x1161;
        constexpr char32_t trail_base = 0x11A7;
        constexpr int lead_count = 19;
        constexpr int vowel_count = 21;
        constexpr int trail_count = 28;
        constexpr int syllable_count = lead_count * vowel_count * trail_count;

        [[nodiscard]] const unicode_data::range *find_range(std::span<const unicode_data::range> table,
            char32_t c) noexcept
        {
            const auto it = std::ranges::upper_bound(table, c, {}, &unicode_data::range::first);
            if (it == table.begin())
                return nullptr;
            const unicode_data::range &r = *(it - 1);
            return c <= r.last ? &r : nullptr;
        }

        [[nodiscard]] int range_value(std::span<const unicode_data::range> table, char32_t c) noexcept
        {
            const unicode_data::range *r = find_range(table, c);
            return r != nullptr ? r->value : 0;
        }

        [[nodiscard]] std::u32string_view find_mapping(std::span<const unicode_data::mapping> table,
            const char32_t *strings, char32_t c) noexcept
        {
            const auto it = std::ranges::lower_bound(table, c, {}, &unicode_data::mapping::code_point);
            if (it == table.end() || it->code_point != c)
                return {};
            return {strings + it->offset, it->length};
        }

        [[nodiscard]] bool is_hangul_syllable(char32_t c) noexcept
        {
            return c >= hangul_base && c < hangul_base + syllable_count;
        }

        void decompose(char32_t c, std::u32string &out)
        {
            if (is_hangul_syllable(c))
            {
                const int index = static_cast<int>(c - hangul_base);
                out += lead_base + static_cast<char32_t>(index / (vowel_count * trail_count));
                out += vowel_base + static_cast<char32_t>(index % (vowel_count * trail_count) / trail_count);
                if (index % trail_count != 0)
                    out += trail_base + static_cast<char32_t>(index % trail_count);
                return;
            }
            const std::u32string_view mapped =
                find_mapping(unicode_data::decompositions, unicode_data::decompositions_strings, c);
            if (mapped.empty())
                out += c;
            else
                out += mapped;
        }

        // the primary composite of a canonical pair, or 0
        [[nodiscard]] char32_t compose(char32_t first, char32_t second) noexcept
        {
            if (first >= lead_base && first < lead_base + lead_count && second >= vowel_base &&
                second < vowel_base + vowel_count)
            {
                return hangul_base +
                    static_cast<char32_t>(((first - lead_base) * vowel_count + (second - vowel_base)) * trail_count);
            }
            if (is_hangul_syllable(first) && (first - hangul_base) % trail_count == 0 && second > trail_base &&
                second < trail_base + trail_count)
            {
                return first + (second - trail_base);
            }
            const auto it = std::ranges::lower_bound(unicode_data::compositions, std::pair{first, second}, {},
                [](const unicode_data::composition &k) { return std::pair{k.first, k.second}; });
            if (it == std::end(unicode_data::compositions) || it->first != first || it->second != second)
                return 0;
            return it->composite;
        }

        enum class break_class : std::uint8_t
        {
            other,
            cr,
            lf,
            control,
            extend,
            zwj,
            spacing_mark,
            prepend,
            regional_indicator,
            l,
            v,
            t,
            lv,
            lvt,
        };

        // Grapheme_Cluster_Break from the general categories, plus the property's few explicit lists
        [[nodiscard]] break_class break_class_of(char32_t c) noexcept
        {
            if (c == 0x0D)
                return break_class::cr;
            if (c == 0x0A)
                return break_class::lf;
            if (c == 0x200D)
                return break_class::zwj;
            if (c == 0x200C || (c >= 0xFF9E && c <= 0xFF9F) || (c >= 0x1F3FB && c <= 0x1F3FF) ||
                (c >= 0xE0020 && c <= 0xE007F))
            {
                return break_class::extend;
            }
            // Other_Grapheme_Extend spacing marks
            constexpr char32_t extending_marks[] = {0x09BE, 0x09D7, 0x0B3E, 0x0B57, 0x0BBE, 0x0BD7, 0x0CC2, 0x0CD5,
                0x0CD6, 0x0D3E, 0x0D57, 0x0DCF, 0x0DDF, 0x1B35, 0x302E, 0x302F, 0x1D165, 0x1D16E, 0x1D16F, 0x1D170,
                0x1D171, 0x1D172};
            if (std::ranges::contains(extending_marks, c))
                return break_class::extend;
            constexpr char32_t prepended[] = {0x0600, 0x0601, 0x0602, 0x0603, 0x0604, 0x0605, 0x06DD, 0x070F, 0x0890,
                0x0891, 0x08E2, 0x0D4E, 0x110BD, 0x110CD};
            if (std::ranges::contains(prepended, c))
                return break_class::prepend;
            if (c >= 0x1F1E6 && c <= 0x1F1FF)
                return break_class::regional_indicator;
            if ((c >= 0x1100 && c <= 0x115F) || (c >= 0xA960 && c <= 0xA97C))
                return break_class::l;
            if ((c >= 0x1160 && c <= 0x11A7) || (c >= 0xD7B0 && c <= 0xD7C6))
                return break_class::v;
            if ((c >= 0x11A8 && c <= 0x11FF) || (c >= 0xD7CB && c <= 0xD7FB))
                return break_class::t;
            if (is_hangul_syllable(c))
                return (c - hangul_base) % trail_count == 0 ? break_class::lv : break_class::lvt;
            if (c == 0x0E33 || c == 0x0EB3)
                return break_class::spacing_mark;
            // spacing marks that UAX #29 leaves out of SpacingMark
            constexpr char32_t not_spacing[] = {0x102B, 0x102C, 0x1038, 0x1062, 0x1063, 0x1064, 0x1067, 0x1068, 0x1069,
                0x106A, 0x106B, 0x106C, 0x106D, 0x1083, 0x1087, 0x1088, 0x1089, 0x108A, 0x108B, 0x108C, 0x108F, 0x109A,
                0x109B, 0x109C, 0x1A61, 0x1A63, 0x1A64, 0xAA7B, 0xAA7D, 0x11720, 0x11721};
            if (std::ranges::contains(not_spacing, c))
                return break_class::other;
            const std::string_view name = category(c);
            if (name == "Mn" || name == "Me")
                return break_class::extend;
            if (name == "Mc")
                return break_class::spacing_mark;
            if (name == "Cc" || name == "Cf" || name == "Zl" || name == "Zp" || name == "Cs")
                return break_class::control;
            return break_class::other;
        }
    }

    std::size_t sequence_length(std::string_view text, std::size_t i) noexcept
    {
        const auto lead = static_cast<unsigned char>(text[i]);
        const std::size_t length = lead < 0x80 ? 1
            : (lead >> 5) == 0x6               ? 2
            : (lead >> 4) == 0xE               ? 3
            : (lead >> 3) == 0x1E              ? 4
                                               : 0;
        if (length == 0 || i + length > text.size())
            return 0;
        for (std::size_t k = 1; k < length; ++k)
        {
            if ((static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80)
                return 0;
        }
        return length;
    }

    char32_t next(std::string_view text, std::size_t &i) noexcept
    {
        const std::size_t length = sequence_length(text, i);
        if (length == 0)
        {
            ++i;
            return replacement;
        }
        const auto lead = static_cast<unsigned char>(text[i]);
        char32_t code = length == 1 ? lead : lead & (0x7F >> length);
        for (std::size_t k = 1; k < length; ++k)
            code = code << 6 | (static_cast<unsigned char>(text[i + k]) & 0x3F);
        i += length;
        return code;
    }

    void append(std::string &out, char32_t c)
    {
        if (c < 0x80)
        {
            out += static_cast<char>(c);
        }
        else if (c < 0x800)
        {
            out += static_cast<char>(0xC0 | c >> 6);
            out += static_cast<char>(0x80 | (c & 0x3F));
        }
        else if (c < 0x10000)
        {
            out += static_cast<char>(0xE0 | c >> 12);
            out += static_cast<char>(0x80 | (c >> 6 & 0x3F));
            out += static_cast<char>(0x80 | (c & 0x3F));
        }
        else
        {
            out += static_cast<char>(0xF0 | c >> 18);
            out += static_cast<char>(0x80 | (c >> 12 & 0x3F));
            out += static_cast<char>(0x80 | (c >> 6 & 0x3F));
            out += static_cast<char>(0x80 | (c & 0x3F));
        }
    }

    std::u32string decode(std::string_view text)
    {
        std::u32string out;
        out.reserve(text.size());
        for (std::size_t i = 0; i < text.size();)
            out += next(text, i);
        return out;
    }

    std::string encode(std::u32string_view text)
    {
        std::string out;
        out.reserve(text.size());
        for (const char32_t c : text)
            append(out, c);
        return out;
    }

    std::string_view category(char32_t c) noexcept
    {
        return unicode_data::category_names[range_value(unicode_data::categories, c)];
    }

    bool is_letter(char32_t c) noexcept
    {
        return category(c).starts_with('L');
    }

    int combining_class(char32_t c) noexcept
    {
        return range_value(unicode_data::combining_classes, c);
    }

    bool is_regex_space(char32_t c) noexcept
    {
        return find_range(unicode_data::regex_spaces, c) != nullptr;
    }

    bool is_regex_other(char32_t c) noexcept
    {
        return find_range(unicode_data::regex_others, c) != nullptr;
    }

    bool is_regex_digit(char32_t c) noexcept
    {
        return find_range(unicode_data::regex_digits, c) != nullptr;
    }

    bool is_white_space(char32_t c) noexcept
    {
        return find_range(unicode_data::white_space, c) != nullptr;
    }

    std::u32string nfkc(std::u32string_view text)
    {
        std::u32string decomposed;
        decomposed.reserve(text.size());
        for (const char32_t c : text)
            decompose(c, decomposed);

        // canonical order: each run of non-starters sorted by combining class, stably
        for (std::size_t i = 0; i < decomposed.size();)
        {
            if (combining_class(decomposed[i]) == 0)
            {
                ++i;
                continue;
            }
            std::size_t end = i;
            while (end < decomposed.size() && combining_class(decomposed[end]) != 0)
                ++end;
            std::stable_sort(decomposed.begin() + static_cast<std::ptrdiff_t>(i),
                decomposed.begin() + static_cast<std::ptrdiff_t>(end),
                [](char32_t a, char32_t b) { return combining_class(a) < combining_class(b); });
            i = end;
        }

        // canonical composition: each character joins the last starter unless something between blocks it
        std::u32string out;
        out.reserve(decomposed.size());
        std::size_t starter = std::u32string::npos;
        int last_class = 0;
        for (const char32_t c : decomposed)
        {
            const int c_class = combining_class(c);
            if (starter != std::u32string::npos)
            {
                const bool adjacent = starter + 1 == out.size();
                if (adjacent || (last_class != 0 && last_class < c_class))
                {
                    if (const char32_t composite = compose(out[starter], c); composite != 0)
                    {
                        out[starter] = composite;
                        continue;
                    }
                }
            }
            if (c_class == 0)
                starter = out.size();
            last_class = c_class;
            out += c;
        }
        return out;
    }

    std::u32string casefold(std::u32string_view text)
    {
        std::u32string out;
        out.reserve(text.size());
        for (const char32_t c : text)
        {
            const std::u32string_view folded =
                find_mapping(unicode_data::case_folds, unicode_data::case_folds_strings, c);
            if (folded.empty())
                out += c;
            else
                out += folded;
        }
        return out;
    }

    std::size_t grapheme_end(std::u32string_view text, std::size_t start) noexcept
    {
        if (start >= text.size())
            return text.size();
        break_class previous = break_class_of(text[start]);
        int regional_run = previous == break_class::regional_indicator ? 1 : 0;
        std::size_t i = start + 1;
        for (; i < text.size(); ++i)
        {
            const break_class next_class = break_class_of(text[i]);
            using enum break_class;
            bool joins = false;
            if (previous == cr && next_class == lf)
                joins = true;
            else if (previous == cr || previous == lf || previous == control)
                joins = false;
            else if (next_class == cr || next_class == lf || next_class == control)
                joins = false;
            else if (previous == l && (next_class == l || next_class == v || next_class == lv || next_class == lvt))
                joins = true;
            else if ((previous == lv || previous == v) && (next_class == v || next_class == t))
                joins = true;
            else if ((previous == lvt || previous == t) && next_class == t)
                joins = true;
            else if (next_class == extend || next_class == zwj || next_class == spacing_mark)
                joins = true;
            else if (previous == prepend)
                joins = true;
            else if (previous == regional_indicator && next_class == regional_indicator)
                joins = regional_run % 2 == 1;
            if (!joins)
                break;
            regional_run = next_class == regional_indicator ? regional_run + 1 : 0;
            previous = next_class;
        }
        return i;
    }
}
