#include "text/tokenizer.h"

#include "text/unicode.h"
#include "util/strings.h"
#include "util/json.h"

#include <algorithm>
#include <format>
#include <limits>

namespace cohear
{
    namespace
    {
        // U+2581, SentencePiece's word boundary
        constexpr std::string_view metaspace = "\xE2\x96\x81";
        constexpr std::string_view replacement_character = "\xEF\xBF\xBD";

        // "<0xAB>" is the byte 0xAB
        [[nodiscard]] std::optional<char> byte_piece(std::string_view piece) noexcept
        {
            if (piece.size() != 6 || !piece.starts_with("<0x") || piece[5] != '>')
                return std::nullopt;
            int value = 0;
            for (const char c : piece.substr(3, 2))
            {
                const int digit = c >= '0' && c <= '9' ? c - '0'
                    : c >= 'A' && c <= 'F'             ? c - 'A' + 10
                    : c >= 'a' && c <= 'f'             ? c - 'a' + 10
                                                       : -1;
                if (digit < 0)
                    return std::nullopt;
                value = value << 4 | digit;
            }
            return static_cast<char>(value);
        }

        [[nodiscard]] bool is_space(char c) noexcept
        {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
        }

        // standard base64, padding optional; nullopt on anything else
        [[nodiscard]] std::optional<std::string> base64_decode(std::string_view text)
        {
            std::string out;
            out.reserve(text.size() / 4 * 3);
            std::uint32_t bits = 0;
            int count = 0;
            for (const char c : text)
            {
                if (c == '=')
                    break;
                const int value = c >= 'A' && c <= 'Z' ? c - 'A'
                    : c >= 'a' && c <= 'z'             ? c - 'a' + 26
                    : c >= '0' && c <= '9'             ? c - '0' + 52
                    : c == '+'                         ? 62
                    : c == '/'                         ? 63
                                                       : -1;
                if (value < 0)
                    return std::nullopt;
                bits = bits << 6 | static_cast<std::uint32_t>(value);
                count += 6;
                if (count >= 8)
                {
                    count -= 8;
                    out += static_cast<char>(bits >> count & 0xFF);
                }
            }
            return out;
        }

        [[nodiscard]] std::uint32_t read_u32(std::string_view bytes, std::size_t at) noexcept
        {
            std::uint32_t value = 0;
            for (int k = 3; k >= 0; --k)
                value = value << 8 | static_cast<unsigned char>(bytes[at + static_cast<std::size_t>(k)]);
            return value;
        }

        // the regex patterns of the alignment tokenizer's normalizer that are implemented, as tokenizer.json has them
        constexpr std::string_view spaces_pattern = R"([\s\x{1C}-\x{1F}]+)";
        constexpr std::string_view decimal_separator_pattern = R"((?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}]))";
        constexpr std::string_view drop_symbols_pattern =
            R"([[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\.)";

        // the normalizer steps of tokenizer.json, or what is not implemented
        [[nodiscard]] std::string read_normalizer(const json::value *normalizer, std::string_view &charsmap_base64,
            std::vector<tokenizer::normalizer_step> &steps)
        {
            if (normalizer == nullptr || normalizer->is_null())
                return {};
            std::vector<const json::value *> parts;
            if (const json::value *type = normalizer->find("type"); type != nullptr && type->as_string() == "Sequence")
            {
                const json::value *list = normalizer->find("normalizers");
                if (list == nullptr)
                    return "a Sequence normalizer without normalizers";
                for (const json::value &part : list->as_array())
                    parts.push_back(&part);
            }
            else
            {
                parts.push_back(normalizer);
            }
            for (const json::value *part : parts)
            {
                const json::value *type = part->find("type");
                const std::string kind = type != nullptr ? type->as_string() : std::string();
                tokenizer::normalizer_step step;
                if (kind == "Precompiled")
                {
                    const json::value *map = part->find("precompiled_charsmap");
                    if (map == nullptr || !map->is_string())
                        return "a Precompiled normalizer without its map";
                    charsmap_base64 = map->as_string();
                    step.kind = tokenizer::step_kind::precompiled;
                }
                else if (kind == "Prepend")
                {
                    const json::value *prepend = part->find("prepend");
                    step.kind = tokenizer::step_kind::prepend;
                    step.to = prepend != nullptr ? prepend->as_string() : std::string();
                }
                else if (kind == "Strip")
                {
                    const json::value *left = part->find("strip_left");
                    const json::value *right = part->find("strip_right");
                    step.kind = tokenizer::step_kind::strip;
                    step.left = left != nullptr && left->as_bool();
                    step.right = right != nullptr && right->as_bool();
                }
                else if (kind == "Replace")
                {
                    const json::value *pattern = part->find("pattern");
                    const json::value *content = part->find("content");
                    if (pattern == nullptr || content == nullptr)
                        return "a Replace normalizer without its pattern";
                    step.to = content->as_string();
                    if (const json::value *literal = pattern->find("String"))
                    {
                        step.kind = tokenizer::step_kind::replace_string;
                        step.from = literal->as_string();
                    }
                    else if (const json::value *regex = pattern->find("Regex"))
                    {
                        const std::string &r = regex->as_string();
                        if (r == spaces_pattern && step.to == " ")
                            step.kind = tokenizer::step_kind::spaces_to_space;
                        else if (r == decimal_separator_pattern && step.to == ".")
                            step.kind = tokenizer::step_kind::decimal_separator_to_dot;
                        else if (r == drop_symbols_pattern && step.to.empty())
                            step.kind = tokenizer::step_kind::drop_symbols;
                        else
                            return std::format("the Replace pattern {} is not implemented", r);
                    }
                    else
                    {
                        return "a Replace normalizer without its pattern";
                    }
                }
                else
                {
                    return std::format("the {} normalizer is not implemented", kind);
                }
                steps.push_back(std::move(step));
            }
            return {};
        }
    }

    std::optional<std::string_view> tokenizer::charsmap::transform(std::string_view chunk) const noexcept
    {
        // darts-clone's unit layout, as spm_precompiled reads it
        const auto has_leaf = [](std::uint32_t unit) { return (unit >> 8 & 1) == 1; };
        const auto value = [](std::uint32_t unit) { return unit & ((1U << 31) - 1); };
        const auto label = [](std::uint32_t unit) { return unit & ((1U << 31) | 0xFF); };
        const auto offset = [](std::uint32_t unit) { return (unit >> 10) << ((unit & (1U << 9)) >> 6); };
        if (trie.empty())
            return std::nullopt;
        std::size_t node = offset(trie[0]);
        for (const char byte : chunk)
        {
            const auto c = static_cast<unsigned char>(byte);
            if (c == 0)
                break;
            node ^= c;
            if (node >= trie.size())
                return std::nullopt;
            const std::uint32_t unit = trie[node];
            if (label(unit) != c)
                return std::nullopt;
            node ^= offset(unit);
            if (node >= trie.size())
                return std::nullopt;
            if (has_leaf(unit))
            {
                // the first match: the shortest key
                const std::size_t start = value(trie[node]);
                if (start >= normalized.size())
                    return std::nullopt;
                const std::size_t end = normalized.find('\0', start);
                return std::string_view(normalized).substr(start, end == std::string::npos ? end : end - start);
            }
        }
        return std::nullopt;
    }

    std::string tokenizer::charsmap::apply(std::string_view text) const
    {
        const std::u32string points = unicode::decode(text);
        std::string out;
        out.reserve(text.size());
        for (std::size_t start = 0; start < points.size();)
        {
            const std::size_t end = unicode::grapheme_end(points, start);
            const std::string grapheme = unicode::encode(std::u32string_view(points).substr(start, end - start));
            start = end;
            if (grapheme.size() < 6)
            {
                if (const auto whole = transform(grapheme))
                {
                    out += *whole;
                    continue;
                }
            }
            for (std::size_t i = 0; i < grapheme.size();)
            {
                const std::size_t from = i;
                (void)unicode::next(grapheme, i);
                const std::string_view part = std::string_view(grapheme).substr(from, i - from);
                const auto mapped = transform(part);
                out += mapped ? *mapped : part;
            }
        }
        return out;
    }

    result<tokenizer> tokenizer::load(const std::filesystem::path &tokenizer_json)
    {
        const auto fail = [&](std::string_view why) {
            return std::unexpected(error{std::format("{}: {}", tokenizer_json.string(), why)});
        };
        std::string why;
        const auto root = json::parse_file(tokenizer_json, &why);
        if (!root)
            return std::unexpected(error{why});
        const json::value *model = root->find("model");
        const json::value *vocab = model != nullptr ? model->find("vocab") : nullptr;
        if (vocab == nullptr || !vocab->is_object())
            return fail("no model.vocab");
        if (const json::value *type = model->find("type"); type == nullptr || type->as_string() != "BPE")
            return fail("not a BPE tokenizer");
        const json::value *added = root->find("added_tokens");

        std::int64_t max_id = -1;
        for (const auto &[piece, id] : vocab->as_object())
            max_id = std::max(max_id, id.as_int(-1));
        if (added != nullptr)
        {
            for (const json::value &token : added->as_array())
                max_id = std::max(max_id, token.find("id") != nullptr ? token.find("id")->as_int(-1) : -1);
        }
        if (max_id < 0 || max_id > 10'000'000)
            return fail("bad vocabulary ids");

        tokenizer out;
        out.pieces_.resize(static_cast<std::size_t>(max_id + 1));
        out.special_.assign(out.pieces_.size(), false);
        for (const auto &[piece, id] : vocab->as_object())
        {
            if (id.as_int(-1) >= 0)
                out.pieces_[static_cast<std::size_t>(id.as_int())] = piece;
        }
        if (added != nullptr)
        {
            for (const json::value &token : added->as_array())
            {
                const json::value *id = token.find("id");
                const json::value *content = token.find("content");
                if (id == nullptr || content == nullptr || id->as_int(-1) < 0)
                    return fail("malformed added token");
                const auto index = static_cast<std::size_t>(id->as_int());
                out.pieces_[index] = content->as_string();
                out.added_.push_back(static_cast<std::int32_t>(index));
                const json::value *special = token.find("special");
                out.special_[index] = special != nullptr && special->as_bool();
            }
        }
        // views into pieces_, which no longer changes size
        for (std::size_t i = 0; i < out.pieces_.size(); ++i)
            out.ids_.insert_or_assign(out.pieces_[i], static_cast<std::int32_t>(i));

        // what encoding needs; a tokenizer that has something else still decodes
        std::string_view charsmap_base64;
        out.encode_error_ = read_normalizer(root->find("normalizer"), charsmap_base64, out.normalizer_);
        if (out.encode_error_.empty() && !charsmap_base64.empty())
        {
            const auto bytes = base64_decode(charsmap_base64);
            const std::size_t trie_bytes = bytes && bytes->size() >= 4 ? read_u32(*bytes, 0) : 0;
            if (!bytes || bytes->size() < 4 || trie_bytes % 4 != 0 || 4 + trie_bytes > bytes->size())
            {
                out.encode_error_ = "malformed precompiled_charsmap";
            }
            else
            {
                out.charsmap_.trie.resize(trie_bytes / 4);
                for (std::size_t k = 0; k < out.charsmap_.trie.size(); ++k)
                    out.charsmap_.trie[k] = read_u32(*bytes, 4 + 4 * k);
                out.charsmap_.normalized = bytes->substr(4 + trie_bytes);
            }
        }
        if (const json::value *pre = root->find("pre_tokenizer"); pre != nullptr && !pre->is_null())
            out.encode_error_ = "pre-tokenizers are not implemented";
        if (const json::value *prefix = model->find("continuing_subword_prefix"); prefix != nullptr && !prefix->is_null())
            out.encode_error_ = "continuing_subword_prefix is not implemented";
        if (const json::value *suffix = model->find("end_of_word_suffix"); suffix != nullptr && !suffix->is_null())
            out.encode_error_ = "end_of_word_suffix is not implemented";
        const json::value *byte_fallback = model->find("byte_fallback");
        const json::value *fuse_unk = model->find("fuse_unk");
        const json::value *unk = model->find("unk_token");
        out.byte_fallback_ = byte_fallback != nullptr && byte_fallback->as_bool();
        out.fuse_unk_ = fuse_unk != nullptr && fuse_unk->as_bool();
        if (unk != nullptr && unk->is_string())
            out.unk_ = out.find(unk->as_string()).value_or(-1);
        if (const json::value *merges = model->find("merges"))
        {
            std::int32_t rank = 0;
            for (const json::value &merge : merges->as_array())
            {
                std::string left;
                std::string right;
                if (merge.is_array() && merge.as_array().size() == 2)
                {
                    left = merge.as_array()[0].as_string();
                    right = merge.as_array()[1].as_string();
                }
                else if (const std::size_t space = merge.as_string().find(' '); space != std::string::npos)
                {
                    left = merge.as_string().substr(0, space);
                    right = merge.as_string().substr(space + 1);
                }
                const auto a = out.find(left);
                const auto b = out.find(right);
                const auto merged = out.find(left + right);
                if (!a || !b || !merged)
                    return fail(std::format("merge {} of pieces not in the vocabulary", rank));
                const std::uint64_t key = static_cast<std::uint64_t>(static_cast<std::uint32_t>(*a)) << 32 |
                    static_cast<std::uint32_t>(*b);
                out.merges_.try_emplace(key, rank, *merged);
                ++rank;
            }
        }
        return out;
    }

    std::string tokenizer::token_text(std::string_view token)
    {
        std::string text = replace_all(token, metaspace, " ");
        if (const auto byte = byte_piece(text))
        {
            // a lone byte is text only if it is ASCII
            text = static_cast<unsigned char>(*byte) < 0x80 ? std::string(1, *byte) : std::string(replacement_character);
        }
        if (text.starts_with(' '))
            text.erase(0, 1);
        return text;
    }

    std::string tokenizer::normalize(std::string_view input) const
    {
        std::string text(input);
        for (const normalizer_step &step : normalizer_)
        {
            switch (step.kind)
            {
            case step_kind::precompiled:
                text = charsmap_.apply(text);
                break;
            case step_kind::prepend:
                if (!text.empty())
                    text.insert(0, step.to);
                break;
            case step_kind::replace_string:
                text = replace_all(text, step.from, step.to);
                break;
            case step_kind::strip:
            {
                const std::u32string points = unicode::decode(text);
                std::size_t first = 0;
                std::size_t last = points.size();
                while (step.left && first < last && unicode::is_white_space(points[first]))
                    ++first;
                while (step.right && last > first && unicode::is_white_space(points[last - 1]))
                    --last;
                text = unicode::encode(std::u32string_view(points).substr(first, last - first));
                break;
            }
            case step_kind::spaces_to_space:
            {
                std::string out;
                bool in_run = false;
                for (std::size_t i = 0; i < text.size();)
                {
                    const std::size_t from = i;
                    const char32_t c = unicode::next(text, i);
                    if (unicode::is_regex_space(c))
                    {
                        if (!in_run)
                            out += ' ';
                        in_run = true;
                        continue;
                    }
                    in_run = false;
                    out.append(text, from, i - from);
                }
                text = std::move(out);
                break;
            }
            case step_kind::decimal_separator_to_dot:
            case step_kind::drop_symbols:
            {
                // single-character matches with lookarounds on the text as it was before this step
                const std::u32string points = unicode::decode(text);
                std::u32string out;
                out.reserve(points.size());
                for (std::size_t i = 0; i < points.size(); ++i)
                {
                    const char32_t c = points[i];
                    const bool digit_before = i > 0 && unicode::is_regex_digit(points[i - 1]);
                    const bool digit_after = i + 1 < points.size() && unicode::is_regex_digit(points[i + 1]);
                    if (step.kind == step_kind::decimal_separator_to_dot)
                    {
                        out += c == U'\u066B' && digit_before && digit_after ? U'.' : c;
                        continue;
                    }
                    const bool dropped = c == U'.' ? !(digit_before && digit_after) : unicode::is_regex_other(c);
                    if (!dropped)
                        out += c;
                }
                text = unicode::encode(out);
                break;
            }
            }
        }
        return text;
    }

    std::vector<std::int32_t> tokenizer::encode_normalized(std::string_view normalized) const
    {
        // one symbol per character: its piece, its bytes' pieces, or unknown (consecutive unknowns fused)
        std::vector<std::int32_t> symbols;
        bool last_unknown = false;
        for (std::size_t i = 0; i < normalized.size();)
        {
            const std::size_t from = i;
            (void)unicode::next(normalized, i);
            const std::string_view character = normalized.substr(from, i - from);
            if (const auto id = find(character))
            {
                symbols.push_back(*id);
                last_unknown = false;
                continue;
            }
            if (byte_fallback_)
            {
                std::vector<std::int32_t> bytes;
                for (const char byte : character)
                {
                    if (const auto id = find(std::format("<0x{:02X}>", static_cast<unsigned char>(byte))))
                        bytes.push_back(*id);
                }
                if (bytes.size() == character.size())
                {
                    symbols.insert(symbols.end(), bytes.begin(), bytes.end());
                    last_unknown = false;
                    continue;
                }
            }
            if (unk_ >= 0 && !(fuse_unk_ && last_unknown))
                symbols.push_back(unk_);
            last_unknown = unk_ >= 0;
        }

        // the lowest-ranked adjacent pair merged first, the leftmost among equals, until none merges
        for (;;)
        {
            std::size_t best = symbols.size();
            std::int32_t best_rank = std::numeric_limits<std::int32_t>::max();
            std::int32_t best_id = -1;
            for (std::size_t k = 0; k + 1 < symbols.size(); ++k)
            {
                const std::uint64_t key = static_cast<std::uint64_t>(static_cast<std::uint32_t>(symbols[k])) << 32 |
                    static_cast<std::uint32_t>(symbols[k + 1]);
                const auto it = merges_.find(key);
                if (it != merges_.end() && it->second.first < best_rank)
                {
                    best = k;
                    best_rank = it->second.first;
                    best_id = it->second.second;
                }
            }
            if (best == symbols.size())
                return symbols;
            symbols[best] = best_id;
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best) + 1);
        }
    }

    std::vector<std::int32_t> tokenizer::encode_with_added_tokens(std::string_view text) const
    {
        std::vector<std::int32_t> out;
        std::size_t segment = 0;
        const auto flush = [&](std::size_t end) {
            if (end > segment)
            {
                const std::vector<std::int32_t> ids = encode(text.substr(segment, end - segment));
                out.insert(out.end(), ids.begin(), ids.end());
            }
        };
        for (std::size_t i = 0; i < text.size();)
        {
            std::int32_t found = -1;
            std::size_t length = 0;
            for (const std::int32_t id : added_)
            {
                const std::string_view content = piece(id);
                if (content.size() > length && text.substr(i).starts_with(content))
                {
                    found = id;
                    length = content.size();
                }
            }
            if (found < 0)
            {
                ++i;
                continue;
            }
            flush(i);
            out.push_back(found);
            i += length;
            segment = i;
        }
        flush(text.size());
        return out;
    }

    std::optional<std::int32_t> tokenizer::find(std::string_view piece) const
    {
        const auto it = ids_.find(piece);
        if (it == ids_.end())
            return std::nullopt;
        return it->second;
    }

    std::string_view tokenizer::piece(std::int32_t id) const noexcept
    {
        if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size())
            return {};
        return pieces_[static_cast<std::size_t>(id)];
    }

    bool tokenizer::is_special(std::int32_t id) const noexcept
    {
        return id >= 0 && static_cast<std::size_t>(id) < special_.size() && special_[static_cast<std::size_t>(id)];
    }

    std::string tokenizer::decode(std::span<const std::int32_t> ids) const
    {
        std::string bytes;
        for (const std::int32_t id : ids)
        {
            if (is_special(id))
                continue;
            const std::string_view p = piece(id);
            if (const auto byte = byte_piece(p))
            {
                bytes.push_back(*byte);
                continue;
            }
            for (std::size_t i = 0; i < p.size();)
            {
                if (p.substr(i).starts_with(metaspace))
                {
                    bytes.push_back(' ');
                    i += metaspace.size();
                }
                else
                {
                    bytes.push_back(p[i++]);
                }
            }
        }

        // byte runs that are not valid UTF-8 become U+FFFD, one per byte
        std::string text;
        text.reserve(bytes.size());
        for (std::size_t i = 0; i < bytes.size();)
        {
            if (const std::size_t length = unicode::sequence_length(bytes, i))
            {
                text.append(bytes, i, length);
                i += length;
            }
            else
            {
                text += replacement_character;
                ++i;
            }
        }

        const auto first = std::ranges::find_if_not(text, is_space);
        const auto last = std::find_if_not(text.rbegin(), text.rend(), is_space).base();
        return first < last ? std::string(first, last) : std::string();
    }
}
