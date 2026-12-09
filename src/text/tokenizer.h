#pragma once

#include <cohear/cohear.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cohear
{
    // a tokenizer.json (the model's, or the alignment tokenizer's), for what inference needs: the ids of the prompt's
    // special tokens, generated ids decoded to text as its decoder does (Replace "▁" -> " ", ByteFallback, Fuse, Strip
    // one leading space) with the special tokens skipped, and text encoded to ids (its normalizer, then BPE with byte
    // fallback) for the word timestamps
    class tokenizer
    {
    public:
        tokenizer() = default;
        // ids_ views the strings in pieces_: a move keeps them, a copy would not
        tokenizer(tokenizer &&) noexcept = default;
        tokenizer &operator=(tokenizer &&) noexcept = default;
        tokenizer(const tokenizer &) = delete;
        tokenizer &operator=(const tokenizer &) = delete;

        [[nodiscard]] static result<tokenizer> load(const std::filesystem::path &tokenizer_json);

        [[nodiscard]] std::optional<std::int32_t> find(std::string_view piece) const;
        [[nodiscard]] std::string_view piece(std::int32_t id) const noexcept;
        [[nodiscard]] bool is_special(std::int32_t id) const noexcept;
        [[nodiscard]] std::int32_t vocab_size() const noexcept
        {
            return static_cast<std::int32_t>(pieces_.size());
        }

        // the text of `ids`, trimmed of surrounding whitespace as CohereAsrV2Processor.decode returns it
        [[nodiscard]] std::string decode(std::span<const std::int32_t> ids) const;
        // one token as convert_tokens_to_string([token]) gives it: the decoder on that token alone
        [[nodiscard]] static std::string token_text(std::string_view token);

        // whether normalize and encode can run: the normalizer is made of the steps this implements (empty when not)
        [[nodiscard]] const std::string &encode_error() const noexcept
        {
            return encode_error_;
        }
        // the normalizer's output
        [[nodiscard]] std::string normalize(std::string_view text) const;
        // the BPE model on normalized text, as one word (these tokenizers have no pre-tokenizer); added tokens are not
        // looked for
        [[nodiscard]] std::vector<std::int32_t> encode_normalized(std::string_view normalized) const;
        [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text) const
        {
            return encode_normalized(normalize(text));
        }
        // as tokenizer.tokenize does with special tokens matched: the added tokens found in the text first (leftmost,
        // longest), and what lies between them normalized and encoded piece by piece
        [[nodiscard]] std::vector<std::int32_t> encode_with_added_tokens(std::string_view text) const;

        // SentencePiece's precompiled normalization map: a double-array trie of byte strings and what they become
        struct charsmap
        {
            std::vector<std::uint32_t> trie;
            std::string normalized;
            // what the first (shortest) key that prefixes `chunk` maps to, as the tokenizers library looks it up;
            // nullopt when no key does
            [[nodiscard]] std::optional<std::string_view> transform(std::string_view chunk) const noexcept;
            // the tokenizers library's Precompiled normalizer: each grapheme cluster of fewer than 6 bytes whole if it
            // can, else each character
            [[nodiscard]] std::string apply(std::string_view text) const;
        };

        enum class step_kind : std::uint8_t
        {
            precompiled,
            prepend,
            replace_string,
            strip,
            // the alignment tokenizer's three regex replacements
            spaces_to_space,
            decimal_separator_to_dot,
            drop_symbols,
        };

        struct normalizer_step
        {
            step_kind kind = step_kind::precompiled;
            std::string from;
            std::string to;
            bool left = true;
            bool right = true;
        };

    private:
        std::vector<std::string> pieces_;
        std::vector<bool> special_;
        std::unordered_map<std::string_view, std::int32_t> ids_;
        std::vector<std::int32_t> added_;

        std::vector<normalizer_step> normalizer_;
        charsmap charsmap_;
        // (left id << 32 | right id) -> rank, then merged id
        std::unordered_map<std::uint64_t, std::pair<std::int32_t, std::int32_t>> merges_;
        bool byte_fallback_ = false;
        bool fuse_unk_ = false;
        std::int32_t unk_ = -1;
        std::string encode_error_ = "not loaded";
    };
}
