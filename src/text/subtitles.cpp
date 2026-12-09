#include "cohear/cohear.h"
#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

// subtitles from the timed words: cues of whole words, broken at the ends of sentences, at pauses and where a cue
// would grow past two lines or a few seconds, each cue's text cut from the transcript so its spacing and
// punctuation stay as they are
namespace cohear
{
    namespace
    {
        constexpr int line_width = 42;
        constexpr double longest_cue = 7.0;
        constexpr double pause = 1.0;

        // columns a code point takes: two for East Asian wide ones
        [[nodiscard]] int width(char32_t c) noexcept
        {
            const bool wide = (c >= 0x1100 && c <= 0x115F) || (c >= 0x2E80 && c <= 0xA4CF) ||
                (c >= 0xAC00 && c <= 0xD7A3) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFE30 && c <= 0xFE4F) ||
                (c >= 0xFF00 && c <= 0xFF60) || (c >= 0xFFE0 && c <= 0xFFE6) || (c >= 0x20000 && c <= 0x3FFFD);
            return wide ? 2 : 1;
        }

        [[nodiscard]] int width(std::string_view text) noexcept
        {
            int out = 0;
            for (std::size_t i = 0; i < text.size();)
                out += width(unicode::next(text, i));
            return out;
        }

        [[nodiscard]] bool ends_sentence(std::string_view word) noexcept
        {
            char32_t last = 0;
            for (std::size_t i = 0; i < word.size();)
            {
                const char32_t c = unicode::next(word, i);
                // closing quotes and brackets after the stop
                if (c != U'"' && c != U'\'' && c != U')' && c != U'”' && c != U'’' && c != U'」' &&
                    c != U'』' && c != U'）')
                    last = c;
            }
            return last == U'.' || last == U'?' || last == U'!' || last == U'…' || last == U'。' ||
                last == U'？' || last == U'！';
        }

        // text wider than a line in two, at the space nearest the middle, or at the middle where there are none
        [[nodiscard]] std::string two_lines(const std::string &text)
        {
            const int total = width(text);
            if (total <= line_width)
                return text;
            std::size_t best = std::string::npos;
            int best_distance = total;
            std::size_t middle = std::string::npos;
            int columns = 0;
            for (std::size_t i = 0; i < text.size();)
            {
                const std::size_t at = i;
                const char32_t c = unicode::next(text, i);
                if (c == U' ' && std::abs(2 * columns - total) < best_distance)
                {
                    best = at;
                    best_distance = std::abs(2 * columns - total);
                }
                if (middle == std::string::npos && 2 * columns >= total)
                    middle = at;
                columns += width(c);
            }
            if (best != std::string::npos)
                return text.substr(0, best) + "\n" + text.substr(best + 1);
            if (middle == std::string::npos || middle == 0)
                return text;
            return text.substr(0, middle) + "\n" + text.substr(middle);
        }

        [[nodiscard]] std::string stamp(double seconds, char separator)
        {
            const auto ms = static_cast<long long>(std::llround(std::max(seconds, 0.0) * 1000.0));
            char out[32];
            std::snprintf(out, sizeof out, "%02lld:%02lld:%02lld%c%03lld", ms / 3600000, ms / 60000 % 60,
                ms / 1000 % 60, separator, ms % 1000);
            return out;
        }
    }

    std::string subtitles(const transcript &t, subtitle_format format)
    {
        const std::vector<word> &words = t.words;
        // where each word is in the text, in order (npos where it is not found)
        std::vector<std::size_t> at(words.size(), std::string::npos);
        std::size_t from = 0;
        for (std::size_t i = 0; i < words.size(); ++i)
        {
            const std::size_t found = t.text.find(words[i].text, from);
            if (found == std::string::npos)
                continue;
            at[i] = found;
            from = found + words[i].text.size();
        }
        const auto cue_text = [&](std::size_t first, std::size_t last) {
            if (at[first] != std::string::npos && at[last] != std::string::npos)
                return t.text.substr(at[first], at[last] + words[last].text.size() - at[first]);
            std::string out;
            for (std::size_t i = first; i <= last; ++i)
                out += (i == first ? "" : " ") + words[i].text;
            return out;
        };

        std::string out = format == subtitle_format::vtt ? "WEBVTT\n\n" : "";
        const char separator = format == subtitle_format::vtt ? '.' : ',';
        int cues = 0;
        const auto emit = [&](std::size_t first, std::size_t last) {
            ++cues;
            if (format == subtitle_format::srt)
                out += std::to_string(cues) + "\n";
            out += stamp(words[first].start, separator) + " --> " + stamp(words[last].end, separator) + "\n";
            out += two_lines(cue_text(first, last)) + "\n\n";
        };
        // runs of words between the ends of sentences and pauses, each in the fewest cues that fit, of about
        // equal width, so no cue is left with a word or two
        std::size_t first = 0;
        for (std::size_t i = 0; i < words.size(); ++i)
        {
            const bool last = i + 1 == words.size();
            if (!last && !ends_sentence(words[i].text) && words[i + 1].start - words[i].end < pause)
                continue;
            const int run_width = width(cue_text(first, i));
            const double run_seconds = words[i].end - words[first].start;
            const int parts = std::max({1, (run_width + 2 * line_width - 1) / (2 * line_width),
                static_cast<int>(std::ceil(run_seconds / longest_cue))});
            const int target = (run_width + parts - 1) / parts;
            std::size_t cue = first;
            for (std::size_t j = first; j < i; ++j)
            {
                const int so_far = width(cue_text(cue, j));
                const int with_next = width(cue_text(cue, j + 1));
                const bool full = with_next > 2 * line_width || words[j + 1].end - words[cue].start > longest_cue;
                // past the target: end the cue at whichever side of it is nearer
                const bool past = with_next > target && with_next - target > target - so_far;
                if (full || past)
                {
                    emit(cue, j);
                    cue = j + 1;
                }
            }
            emit(cue, i);
            first = i + 1;
        }
        return out;
    }
}
