#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// minimal JSON reader and writer for the model's config, processor and tokenizer files and the safetensors header
namespace cohear::json
{
    enum class kind : std::uint8_t
    {
        null,
        boolean,
        number,
        string,
        array,
        object,
    };

    class value
    {
    public:
        using object_map = std::map<std::string, value, std::less<>>;

        [[nodiscard]] json::kind type() const noexcept
        {
            return kind_;
        }
        [[nodiscard]] bool is_null() const noexcept { return kind_ == kind::null; }
        [[nodiscard]] bool is_bool() const noexcept { return kind_ == kind::boolean; }
        [[nodiscard]] bool is_number() const noexcept { return kind_ == kind::number; }
        [[nodiscard]] bool is_string() const noexcept { return kind_ == kind::string; }
        [[nodiscard]] bool is_array() const noexcept { return kind_ == kind::array; }
        [[nodiscard]] bool is_object() const noexcept { return kind_ == kind::object; }

        // a value of another kind reads as `otherwise`, or as empty
        [[nodiscard]] bool as_bool(bool otherwise = false) const noexcept;
        [[nodiscard]] double as_number(double otherwise = 0.0) const noexcept;
        [[nodiscard]] std::int64_t as_int(std::int64_t otherwise = 0) const noexcept;
        [[nodiscard]] const std::string &as_string() const noexcept;
        [[nodiscard]] const std::vector<value> &as_array() const noexcept;
        [[nodiscard]] const object_map &as_object() const noexcept;

        // the member `key` of an object, or nullptr
        [[nodiscard]] const value *find(std::string_view key) const noexcept;

    private:
        friend class parser;

        json::kind kind_ = kind::null;
        bool boolean_ = false;
        double number_ = 0.0;
        std::string string_;
        std::vector<value> array_;
        object_map object_;
    };

    struct parse_error
    {
        std::size_t offset = 0;
        std::string message;
    };

    // strict JSON: one value, optionally surrounded by whitespace (and a UTF-8 byte order mark); on failure, where and
    // why
    [[nodiscard]] std::optional<value> parse(std::string_view text, parse_error *error = nullptr);

    // the file's text parsed; nullopt with `error` set when it cannot be read or is not JSON
    [[nodiscard]] std::optional<value> parse_file(const std::filesystem::path &path, std::string *error = nullptr);

    // `text` as a JSON string, quoted and escaped
    inline void append_string(std::string &out, std::string_view text)
    {
        out += '"';
        for (const char c : text)
        {
            switch (c)
            {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20)
                {
                    char escaped[8];
                    std::snprintf(escaped, sizeof escaped, "\\u%04x", static_cast<unsigned>(c));
                    out += escaped;
                }
                else
                    out += c;
            }
        }
        out += '"';
    }

    // {"a":1,"b":[...]}: open and close objects and arrays, fields name themselves; commas are placed as needed
    class writer
    {
    public:
        writer &begin_object(std::string_view key = {})
        {
            prefix(key);
            out_ += '{';
            first_ = true;
            return *this;
        }

        writer &end_object()
        {
            out_ += '}';
            first_ = false;
            return *this;
        }

        writer &begin_array(std::string_view key = {})
        {
            prefix(key);
            out_ += '[';
            first_ = true;
            return *this;
        }

        writer &end_array()
        {
            out_ += ']';
            first_ = false;
            return *this;
        }

        writer &string(std::string_view key, std::string_view value)
        {
            prefix(key);
            append_string(out_, value);
            return *this;
        }

        writer &string_or_null(std::string_view key, std::string_view value)
        {
            return value.empty() ? null(key) : string(key, value);
        }

        writer &number(std::string_view key, double value, int decimals = 3)
        {
            prefix(key);
            char text[64];
            std::snprintf(text, sizeof text, "%.*f", decimals, value);
            out_ += text;
            return *this;
        }

        writer &integer(std::string_view key, long long value)
        {
            prefix(key);
            out_ += std::to_string(value);
            return *this;
        }

        writer &boolean(std::string_view key, bool value)
        {
            prefix(key);
            out_ += value ? "true" : "false";
            return *this;
        }

        writer &null(std::string_view key)
        {
            prefix(key);
            out_ += "null";
            return *this;
        }

        // a value written elsewhere
        writer &raw(std::string_view key, std::string_view json)
        {
            prefix(key);
            out_ += json;
            return *this;
        }

        [[nodiscard]] const std::string &str() const noexcept
        {
            return out_;
        }

    private:
        void prefix(std::string_view key)
        {
            if (!first_)
                out_ += ',';
            first_ = false;
            if (!key.empty())
            {
                append_string(out_, key);
                out_ += ':';
            }
        }

        std::string out_;
        bool first_ = true;
    };
}
