#include "util/json.h"

#include <charconv>
#include <format>
#if !defined(__cpp_lib_to_chars)
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <xlocale.h>
#endif
#include <fstream>
#include <iterator>
#include <system_error>

namespace cohear::json
{
    namespace
    {
        constexpr int max_depth = 256;

        // the number at the start of [begin, end), correctly rounded; returns its end, or begin when there is none
        const char *read_double(const char *begin, const char *end, double &out)
        {
#if defined(__cpp_lib_to_chars)
            const auto [next, ec] = std::from_chars(begin, end, out);
            return ec == std::errc{} ? next : begin;
#else
            // Apple's libc++ has no floating-point from_chars: strtod in the C locale, over the characters a JSON
            // number can have (so no inf, hex or leading spaces)
            const char *stop = begin;
            while (stop != end && stop - begin < 64 && (std::isdigit(static_cast<unsigned char>(*stop)) || *stop == '-' ||
                                                         *stop == '+' || *stop == '.' || *stop == 'e' || *stop == 'E'))
                ++stop;
            if (stop == begin || *begin == '+')
                return begin;
            char buffer[65];
            std::memcpy(buffer, begin, static_cast<std::size_t>(stop - begin));
            buffer[stop - begin] = '\0';
            static const locale_t c_locale = newlocale(LC_ALL_MASK, "C", nullptr);
            char *parsed = nullptr;
            errno = 0;
            out = strtod_l(buffer, &parsed, c_locale);
            if (parsed == buffer || errno == ERANGE)
                return begin;
            return begin + (parsed - buffer);
#endif
        }

        void append_utf8(std::string &out, std::uint32_t code)
        {
            if (code < 0x80)
            {
                out.push_back(static_cast<char>(code));
            }
            else if (code < 0x800)
            {
                out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            else if (code < 0x10000)
            {
                out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            else
            {
                out.push_back(static_cast<char>(0xF0 | (code >> 18)));
                out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
        }

        [[nodiscard]] int hex_digit(char c) noexcept
        {
            if (c >= '0' && c <= '9')
                return c - '0';
            if (c >= 'a' && c <= 'f')
                return c - 'a' + 10;
            if (c >= 'A' && c <= 'F')
                return c - 'A' + 10;
            return -1;
        }

        const std::string empty_string;
        const std::vector<value> empty_array;
        const value::object_map empty_object;
    }

    // recursive descent; the first error stops it and is kept with its offset
    class parser
    {
    public:
        explicit parser(std::string_view text) : text_(text) {}

        [[nodiscard]] std::optional<value> document(parse_error *error)
        {
            value out;
            if (parse_value(out, 0))
            {
                skip_space();
                if (pos_ == text_.size())
                    return out;
                fail("trailing characters");
            }
            if (error != nullptr)
                *error = {.offset = error_offset_, .message = error_};
            return std::nullopt;
        }

    private:
        bool fail(const char *message)
        {
            if (error_.empty())
            {
                error_ = message;
                error_offset_ = pos_;
            }
            return false;
        }

        void skip_space() noexcept
        {
            while (pos_ < text_.size() &&
                (text_[pos_] == ' ' || text_[pos_] == '\n' || text_[pos_] == '\r' || text_[pos_] == '\t'))
                ++pos_;
        }

        // the next non-space character, or '\0' at the end
        [[nodiscard]] char peek() noexcept
        {
            skip_space();
            return pos_ < text_.size() ? text_[pos_] : '\0';
        }

        bool literal(std::string_view word) noexcept
        {
            if (text_.substr(pos_, word.size()) != word)
                return false;
            pos_ += word.size();
            return true;
        }

        bool parse_value(value &out, int depth)
        {
            if (depth > max_depth)
                return fail("nesting too deep");
            const char c = peek();
            if (c == '{')
                return parse_object(out, depth);
            if (c == '[')
                return parse_array(out, depth);
            if (c == '"')
            {
                out.kind_ = kind::string;
                return parse_string(out.string_);
            }
            if (literal("true"))
            {
                out.kind_ = kind::boolean;
                out.boolean_ = true;
                return true;
            }
            if (literal("false"))
            {
                out.kind_ = kind::boolean;
                return true;
            }
            if (literal("null"))
                return true;
            out.kind_ = kind::number;
            return parse_number(out.number_);
        }

        bool parse_object(value &out, int depth)
        {
            ++pos_;
            out.kind_ = kind::object;
            if (peek() == '}')
            {
                ++pos_;
                return true;
            }
            while (true)
            {
                if (peek() != '"')
                    return fail("expected a key");
                std::string key;
                if (!parse_string(key))
                    return false;
                if (peek() != ':')
                    return fail("expected :");
                ++pos_;
                value member;
                if (!parse_value(member, depth + 1))
                    return false;
                out.object_.insert_or_assign(std::move(key), std::move(member));
                const char next = peek();
                if (next != ',' && next != '}')
                    return fail("expected , or }");
                ++pos_;
                if (next == '}')
                    return true;
            }
        }

        bool parse_array(value &out, int depth)
        {
            ++pos_;
            out.kind_ = kind::array;
            if (peek() == ']')
            {
                ++pos_;
                return true;
            }
            while (true)
            {
                value item;
                if (!parse_value(item, depth + 1))
                    return false;
                out.array_.push_back(std::move(item));
                const char next = peek();
                if (next != ',' && next != ']')
                    return fail("expected , or ]");
                ++pos_;
                if (next == ']')
                    return true;
            }
        }

        bool parse_number(double &out)
        {
            const char *begin = text_.data() + pos_;
            const char *end = text_.data() + text_.size();
            const char *next = read_double(begin, end, out);
            if (next == begin)
                return fail("bad number");
            pos_ += static_cast<std::size_t>(next - begin);
            return true;
        }

        bool parse_hex4(std::uint32_t &out)
        {
            if (pos_ + 4 > text_.size())
                return fail("short \\u escape");
            out = 0;
            for (int i = 0; i < 4; ++i)
            {
                const int digit = hex_digit(text_[pos_++]);
                if (digit < 0)
                    return fail("bad \\u escape");
                out = out << 4 | static_cast<std::uint32_t>(digit);
            }
            return true;
        }

        bool parse_string(std::string &out)
        {
            ++pos_; // the opening quote
            while (true)
            {
                if (pos_ >= text_.size())
                    return fail("unterminated string");
                const char c = text_[pos_++];
                if (c == '"')
                    return true;
                if (c != '\\')
                {
                    out.push_back(c);
                    continue;
                }
                if (pos_ >= text_.size())
                    return fail("unterminated escape");
                switch (text_[pos_++])
                {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                    {
                        std::uint32_t code = 0;
                        if (!parse_hex4(code))
                            return false;
                        // a surrogate pair is one code point; a lone surrogate becomes U+FFFD
                        if (code >= 0xD800 && code <= 0xDBFF && text_.substr(pos_, 2) == "\\u")
                        {
                            pos_ += 2;
                            std::uint32_t low = 0;
                            if (!parse_hex4(low))
                                return false;
                            if (low >= 0xDC00 && low <= 0xDFFF)
                            {
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            }
                            else
                            {
                                append_utf8(out, 0xFFFD);
                                code = low;
                            }
                        }
                        if (code >= 0xD800 && code <= 0xDFFF)
                            code = 0xFFFD;
                        append_utf8(out, code);
                        break;
                    }
                    default: return fail("bad escape");
                }
            }
        }

        std::string_view text_;
        std::size_t pos_ = 0;
        std::string error_;
        std::size_t error_offset_ = 0;
    };

    bool value::as_bool(bool otherwise) const noexcept
    {
        return kind_ == kind::boolean ? boolean_ : otherwise;
    }

    double value::as_number(double otherwise) const noexcept
    {
        return kind_ == kind::number ? number_ : otherwise;
    }

    std::int64_t value::as_int(std::int64_t otherwise) const noexcept
    {
        return kind_ == kind::number ? static_cast<std::int64_t>(number_) : otherwise;
    }

    const std::string &value::as_string() const noexcept
    {
        return kind_ == kind::string ? string_ : empty_string;
    }

    const std::vector<value> &value::as_array() const noexcept
    {
        return kind_ == kind::array ? array_ : empty_array;
    }

    const value::object_map &value::as_object() const noexcept
    {
        return kind_ == kind::object ? object_ : empty_object;
    }

    const value *value::find(std::string_view key) const noexcept
    {
        if (kind_ != kind::object)
            return nullptr;
        const auto it = object_.find(key);
        return it == object_.end() ? nullptr : &it->second;
    }

    std::optional<value> parse(std::string_view text, parse_error *error)
    {
        if (text.starts_with("\xEF\xBB\xBF"))
            text.remove_prefix(3);
        return parser(text).document(error);
    }

    std::optional<value> parse_file(const std::filesystem::path &path, std::string *error)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            if (error != nullptr)
                *error = std::format("cannot open {}", path.string());
            return std::nullopt;
        }
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        parse_error why;
        auto parsed = parse(text, &why);
        if (!parsed && error != nullptr)
            *error = std::format("{}: {} at offset {}", path.string(), why.message, why.offset);
        return parsed;
    }
}
