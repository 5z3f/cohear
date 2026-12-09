#include "model/alignment.h"

#include "cpu/simd.h"
#include "text/unicode.h"
#include "util/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace cohear
{
    namespace
    {
        // U+2581, where the model tokenizer's normalizer marks word starts
        constexpr std::string_view metaspace = "\xE2\x96\x81";

        // the pieces of a Metaspace pre-tokenizer with split=True and prepend_scheme="never": each "▁" starts a piece
        [[nodiscard]] std::vector<std::string_view> split_at_metaspace(std::string_view text)
        {
            std::vector<std::string_view> pieces;
            std::size_t start = 0;
            for (std::size_t at = text.find(metaspace, 1); at != std::string_view::npos;
                 at = text.find(metaspace, at + metaspace.size()))
            {
                if (at > start)
                    pieces.push_back(text.substr(start, at - start));
                start = at;
            }
            if (start < text.size())
                pieces.push_back(text.substr(start));
            return pieces;
        }
    }

    std::vector<word_labels> words_with_labels(const tokenizer &text_tokenizer, const tokenizer &label_tokenizer,
        std::string_view text, bool by_token, std::int32_t blank)
    {
        std::vector<std::string> words;
        if (by_token)
        {
            for (const std::int32_t id : text_tokenizer.encode_with_added_tokens(text))
                words.push_back(tokenizer::token_text(text_tokenizer.piece(id)));
        }
        else
        {
            // the replacement of " " by "▁" the pre-tokenizer does first is a no-op after the normalizer's
            const std::string normalized = text_tokenizer.normalize(text);
            for (const std::string_view piece : split_at_metaspace(normalized))
                words.push_back(tokenizer::token_text(piece));
        }

        std::vector<word_labels> out;
        out.reserve(words.size());
        for (std::string &word : words)
        {
            const std::string folded = unicode::encode(unicode::casefold(unicode::nfkc(unicode::decode(word))));
            std::vector<std::int32_t> labels = label_tokenizer.encode(folded);
            std::erase(labels, blank);
            out.push_back({std::move(word), std::move(labels)});
        }
        return out;
    }

    void log_softmax_rows(thread_pool &pool, float *x, int rows, int cols)
    {
        pool.parallel_for(rows, 4, [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t r = first; r < last; ++r)
            {
                float *row = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
                const int vector_end = cols - cols % 8;
                simd::f32x8 max8 = simd::set(-std::numeric_limits<float>::infinity());
                for (int c = 0; c < vector_end; c += 8)
                    max8 = simd::max(max8, simd::load(row + c));
                float max = simd::max_of(max8);
                for (int c = vector_end; c < cols; ++c)
                    max = std::max(max, row[c]);
                const simd::f32x8 shift = simd::set(max);
                simd::f32x8 sum8 = simd::zero();
                for (int c = 0; c < vector_end; c += 8)
                    sum8 = simd::add(sum8, simd::exp(simd::sub(simd::load(row + c), shift)));
                float sum = simd::sum(sum8);
                for (int c = vector_end; c < cols; ++c)
                    sum += std::exp(row[c] - max);
                const float offset = max + std::log(sum);
                const simd::f32x8 offset8 = simd::set(offset);
                for (int c = 0; c < vector_end; c += 8)
                    simd::store(row + c, simd::sub(simd::load(row + c), offset8));
                for (int c = vector_end; c < cols; ++c)
                    row[c] -= offset;
            }
        });
    }

    std::vector<std::int32_t> forced_align(const float *log_probs, int frames, int repeat, int classes,
        std::span<const std::int32_t> labels, std::int32_t blank)
    {
        // torchaudio's CPU forced_align (functional/forced_align.cpp), step for step: the same order of comparisons
        // gives the same path among equally likely ones
        const int t_count = frames * repeat;
        const int l_count = static_cast<int>(labels.size());
        const int s_count = 2 * l_count + 1;
        const auto log_prob = [&](int t, std::int32_t label) {
            return log_probs[static_cast<std::size_t>(t / repeat) * static_cast<std::size_t>(classes) +
                static_cast<std::size_t>(label)];
        };
        const auto target = [&](int i) { return labels[static_cast<std::size_t>(i)]; };
        int repeats = 0;
        for (int i = 1; i < l_count; ++i)
            repeats += target(i) == target(i - 1) ? 1 : 0;
        if (t_count < l_count + repeats || t_count < 1)
            return {};

        constexpr float negative_infinity = -std::numeric_limits<float>::infinity();
        std::vector<float> alphas(static_cast<std::size_t>(2 * s_count), negative_infinity);
        std::vector<std::int8_t> back(static_cast<std::size_t>(t_count) * static_cast<std::size_t>(s_count), -1);
        const auto alpha = [&](int row, int s) -> float & {
            return alphas[static_cast<std::size_t>(row * s_count + s)];
        };
        const auto back_at = [&](int t, int s) -> std::int8_t & {
            return back[static_cast<std::size_t>(t) * static_cast<std::size_t>(s_count) + static_cast<std::size_t>(s)];
        };

        int start = t_count - (l_count + repeats) > 0 ? 0 : 1;
        int end = s_count == 1 ? 1 : 2;
        for (int i = start; i < end; ++i)
            alpha(0, i) = log_prob(0, i % 2 == 0 ? blank : target(i / 2));

        for (int t = 1; t < t_count; ++t)
        {
            if (t_count - t <= l_count + repeats)
            {
                // torchaudio reads one label past the end here when start is at the last label; a label that is not
                // there differs from it
                if (start % 2 == 1 && (start / 2 + 1 >= l_count || target(start / 2) != target(start / 2 + 1)))
                    start = start + 1;
                start = start + 1;
            }
            if (t <= l_count + repeats)
            {
                if (end % 2 == 0 && end < 2 * l_count && target(end / 2 - 1) != target(end / 2))
                    end = end + 1;
                end = end + 1;
            }
            int first = start;
            const int current = t % 2;
            const int previous = (t - 1) % 2;
            for (int j = 0; j < s_count; ++j)
                alpha(current, j) = negative_infinity;
            if (start == 0)
            {
                alpha(current, 0) = alpha(previous, 0) + log_prob(t, blank);
                back_at(t, 0) = 0;
                first += 1;
            }
            for (int i = first; i < end; ++i)
            {
                const float x0 = alpha(previous, i);
                const float x1 = alpha(previous, i - 1);
                float x2 = negative_infinity;
                const std::int32_t label = i % 2 == 0 ? blank : target(i / 2);
                // the blank between two labels can be skipped when they differ
                if (i % 2 != 0 && i != 1 && target(i / 2) != target(i / 2 - 1))
                    x2 = alpha(previous, i - 2);
                float best = 0.0f;
                if (x2 > x1 && x2 > x0)
                {
                    best = x2;
                    back_at(t, i) = 2;
                }
                else if (x1 > x0 && x1 > x2)
                {
                    best = x1;
                    back_at(t, i) = 1;
                }
                else
                {
                    best = x0;
                    back_at(t, i) = 0;
                }
                alpha(current, i) = best + log_prob(t, label);
            }
        }

        const int last = (t_count - 1) % 2;
        int state = s_count == 1 || alpha(last, s_count - 1) > alpha(last, s_count - 2) ? s_count - 1 : s_count - 2;
        std::vector<std::int32_t> path(static_cast<std::size_t>(t_count));
        for (int t = t_count - 1; t >= 0; --t)
        {
            path[static_cast<std::size_t>(t)] = state % 2 == 0 ? blank : target(state / 2);
            state -= back_at(t, state);
        }
        return path;
    }

    std::vector<frame_span> merge_tokens(std::span<const std::int32_t> frame_labels, std::int32_t blank)
    {
        std::vector<frame_span> spans;
        const int count = static_cast<int>(frame_labels.size());
        for (int start = 0; start < count;)
        {
            int end = start + 1;
            while (end < count && frame_labels[static_cast<std::size_t>(end)] ==
                       frame_labels[static_cast<std::size_t>(start)])
                ++end;
            if (frame_labels[static_cast<std::size_t>(start)] != blank)
                spans.push_back({start, end});
            start = end;
        }
        return spans;
    }

    std::vector<float> boundary_logits(thread_pool &pool, const alignment_config &config,
        const alignment_weights &weights, const float *encoder_rows, int encoder_hidden, const float *features,
        int frames, int mels)
    {
        const int width = config.boundary_hidden;
        const int sub = config.subsampling;
        const int encoder_frames = (frames + sub - 1) / sub;
        const auto at = [](std::vector<float> &v, int row, int ld) {
            return v.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(ld);
        };

        // the rows of a convolution over time, (frames, taps * channels), zeros past either end
        std::vector<float> taps;
        const auto gather = [&](const float *x, int channels, int kernel, int dilation) {
            taps.assign(static_cast<std::size_t>(frames) * kernel * channels, 0.0f);
            pool.parallel_for(frames, 64, [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t t = first; t < last; ++t)
                {
                    for (int k = 0; k < kernel; ++k)
                    {
                        const std::int64_t source = t + static_cast<std::int64_t>(k - kernel / 2) * dilation;
                        if (source < 0 || source >= frames)
                            continue;
                        std::copy_n(x + source * channels, channels,
                            taps.data() + (t * kernel + k) * static_cast<std::int64_t>(channels));
                    }
                }
            });
        };

        // projections: each encoder frame's, plus an embedding per spectrogram frame within it, plus the features'
        std::vector<float> projected(static_cast<std::size_t>(encoder_frames) * width);
        linear(pool, encoder_rows, encoder_frames, encoder_hidden, weights.encoder_projection, projected.data(), width);
        gather(features, mels, 5, 1);
        std::vector<float> mel(static_cast<std::size_t>(frames) * width);
        linear(pool, taps.data(), frames, 5 * mels, weights.mel_projection, mel.data(), width);
        std::vector<float> x(static_cast<std::size_t>(frames) * width);
        pool.parallel_for(frames, 64, [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t t = first; t < last; ++t)
            {
                const float *e = at(projected, static_cast<int>(t) / sub, width);
                const float *s = weights.subframe_embeddings.data() + static_cast<std::size_t>(t % sub) * width;
                const float *m = mel.data() + t * width;
                float *row = x.data() + t * width;
                for (int c = 0; c < width; ++c)
                    row[c] = (e[c] + s[c]) + m[c];
            }
        });

        std::vector<float> normed(x.size());
        std::vector<float> convolved(x.size());
        std::vector<double> row_sums(static_cast<std::size_t>(frames));
        for (const boundary_block_weights &block : weights.blocks)
        {
            // GroupNorm with one group: one mean and variance over every channel of every frame, summed by rows in
            // parallel and the rows in order, so the result does not depend on the threads
            const auto total = [&](auto &&row_value) {
                pool.parallel_for(frames, 64, [&](std::int64_t first, std::int64_t last) {
                    for (std::int64_t t = first; t < last; ++t)
                    {
                        const float *row = x.data() + t * width;
                        double sum = 0.0;
                        for (int c = 0; c < width; ++c)
                            sum += row_value(row[c]);
                        row_sums[static_cast<std::size_t>(t)] = sum;
                    }
                });
                double sum = 0.0;
                for (const double v : row_sums)
                    sum += v;
                return sum;
            };
            const double count = static_cast<double>(x.size());
            const double mean = total([](float v) { return static_cast<double>(v); }) / count;
            const double variance = total([mean](float v) { return (v - mean) * (v - mean); }) / count;
            const auto inverse = static_cast<float>(1.0 / std::sqrt(variance + 1e-5));
            const auto mean_f = static_cast<float>(mean);
            pool.parallel_for(frames, 64, [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t t = first; t < last; ++t)
                {
                    const float *in = x.data() + t * width;
                    float *out = normed.data() + t * width;
                    for (int c = 0; c < width; ++c)
                        out[c] = (in[c] - mean_f) * inverse * block.norm_weight[c] + block.norm_bias[c];
                }
            });
            gather(normed.data(), width, config.kernel, block.dilation);
            linear(pool, taps.data(), frames, config.kernel * width, block.conv, convolved.data(), width);
            // exact GELU
            pool.parallel_for(frames, 64, [&](std::int64_t first, std::int64_t last) {
                for (float *v = convolved.data() + first * width; v < convolved.data() + last * width; ++v)
                    *v = 0.5f * *v * (1.0f + std::erf(*v * 0.70710678118654752f));
            });
            // the residual added by the pointwise layer
            linear(pool, convolved.data(), frames, width, block.pointwise, x.data(), width, {.beta = 1.0f});
        }
        std::vector<float> logits(static_cast<std::size_t>(frames) * 2);
        linear(pool, x.data(), frames, width, weights.classifier, logits.data(), 2);
        return logits;
    }

    std::optional<std::vector<std::pair<int, int>>> place_word_boundaries(std::span<const double> start_scores,
        std::span<const double> end_scores, std::span<const std::pair<int, int>> anchors,
        const boundary_placement &placement)
    {
        // the processor's dynamic program, step for step in float64, so ties resolve alike
        if (anchors.empty())
            return std::vector<std::pair<int, int>>{};
        const auto positions_count = static_cast<std::int64_t>(start_scores.size());
        constexpr double unreachable = -1e18;
        struct step
        {
            std::int64_t start = 0;
            std::vector<std::int64_t> back;
        };
        std::vector<step> steps;
        std::int64_t previous_start = 0;
        std::vector<double> previous_values;
        std::vector<double> previous_best;
        std::vector<std::int64_t> previous_best_index;
        const std::size_t boundaries = 2 * anchors.size();
        for (std::size_t boundary = 0; boundary < boundaries; ++boundary)
        {
            const std::pair<int, int> &pair = anchors[boundary / 2];
            const double anchor = boundary % 2 == 0 ? pair.first : pair.second;
            const auto low = static_cast<std::int64_t>(std::max(0.0, std::floor(anchor - placement.window)));
            const auto high = std::min(positions_count - 1, static_cast<std::int64_t>(std::ceil(anchor + placement.window)));
            if (low > high)
                return std::nullopt;
            const std::span<const double> scores = boundary % 2 == 0 ? start_scores : end_scores;
            const auto count = static_cast<std::size_t>(high - low + 1);
            std::vector<double> values(count);
            step s{low, {}};
            for (std::size_t k = 0; k < count; ++k)
            {
                const auto position = low + static_cast<std::int64_t>(k);
                const double score = scores[static_cast<std::size_t>(position)] -
                    placement.penalty * std::abs(static_cast<double>(position) - anchor);
                if (boundary == 0)
                {
                    values[k] = score;
                    continue;
                }
                // an end comes at least min_duration after its start, a start no earlier than the previous end
                const std::int64_t gap = boundary % 2 == 1 ? placement.min_duration : 0;
                std::int64_t latest = std::min(position - gap,
                    previous_start + static_cast<std::int64_t>(previous_values.size()) - 1) - previous_start;
                const bool reachable = latest >= 0;
                latest = std::max<std::int64_t>(latest, 0);
                const double best = reachable ? previous_best[static_cast<std::size_t>(latest)] : unreachable;
                values[k] = best > unreachable / 2 ? score + best : unreachable;
                s.back.push_back(reachable ? previous_best_index[static_cast<std::size_t>(latest)] : 0);
            }
            if (*std::max_element(values.begin(), values.end()) < unreachable / 2)
                return std::nullopt;
            steps.push_back(std::move(s));
            previous_start = low;
            previous_values = std::move(values);
            previous_best.assign(count, 0.0);
            previous_best_index.assign(count, 0);
            for (std::size_t k = 0; k < count; ++k)
            {
                previous_best[k] = k == 0 ? previous_values[0] : std::max(previous_best[k - 1], previous_values[k]);
                // among equal running maxima, the latest position
                const std::int64_t candidate = previous_values[k] >= previous_best[k] ? static_cast<std::int64_t>(k) : 0;
                previous_best_index[k] = k == 0 ? candidate : std::max(previous_best_index[k - 1], candidate);
            }
        }

        std::int64_t position = previous_start +
            (std::max_element(previous_values.begin(), previous_values.end()) - previous_values.begin());
        std::vector<std::int64_t> path{position};
        std::int64_t window_start = previous_start;
        for (std::size_t boundary = boundaries - 1; boundary > 0; --boundary)
        {
            const step &s = steps[boundary];
            const std::int64_t start = steps[boundary - 1].start;
            position = start + s.back[static_cast<std::size_t>(position - window_start)];
            window_start = start;
            path.push_back(position);
        }
        std::ranges::reverse(path);
        std::vector<std::pair<int, int>> out;
        for (std::size_t w = 0; w < anchors.size(); ++w)
            out.emplace_back(static_cast<int>(path[2 * w]), static_cast<int>(path[2 * w + 1]));
        return out;
    }

    std::vector<word> time_words(std::span<const word_labels> words, const float *log_probs, int head_frames,
        int classes, std::int32_t blank, int feature_frames, const float *boundary_logits,
        const alignment_timing &timing, std::string &error)
    {
        error.clear();
        std::vector<std::int32_t> labels;
        for (const word_labels &word : words)
            labels.insert(labels.end(), word.labels.begin(), word.labels.end());
        if (labels.empty())
            return {};
        int repeats = 0;
        for (std::size_t i = 1; i < labels.size(); ++i)
            repeats += labels[i] == labels[i - 1] ? 1 : 0;
        // a frame per label and one between repeated labels; for faster speech, each frame is split in two
        const int needed = static_cast<int>(labels.size()) + repeats;
        const int split = head_frames >= needed ? 1 : head_frames * 2 >= needed ? 2 : 0;
        if (split == 0)
        {
            error = std::format("{} frames are too few for {} CTC labels with {} adjacent repeats, even with each "
                                "frame split in two.",
                head_frames, labels.size(), repeats);
            return {};
        }
        const std::vector<std::int32_t> path = forced_align(log_probs, head_frames, split, classes, labels, blank);
        const std::vector<frame_span> spans = merge_tokens(path, blank);
        if (spans.size() != labels.size())
        {
            error = "the alignment lost labels";
            return {};
        }

        const int step = timing.subsampling / split;
        const auto seconds = [&](int frame) { return std::round(frame * timing.hop_seconds * 100.0) / 100.0; };
        std::vector<word> out;
        std::vector<std::pair<int, int>> anchors;
        std::size_t next = 0;
        for (const word_labels &w : words)
        {
            if (w.labels.empty())
                continue;
            const frame_span &first = spans[next];
            const frame_span &last = spans[next + w.labels.size() - 1];
            next += w.labels.size();
            anchors.emplace_back(first.start * step, last.end * step);
            // the head's last frame can pass the end of the audio
            out.push_back({w.text, seconds(first.start * step), seconds(std::min(last.end * step, feature_frames))});
        }
        if (boundary_logits == nullptr)
            return out;

        // log-sigmoid scores of a word starting and ending at each frame, and a repeated last position where the last
        // word can end
        std::vector<double> starts(static_cast<std::size_t>(feature_frames) + 1);
        std::vector<double> ends(starts.size());
        const auto log_sigmoid = [](float x) { return std::min(x, 0.0f) - std::log1p(std::exp(-std::abs(x))); };
        for (int t = 0; t < feature_frames; ++t)
        {
            starts[static_cast<std::size_t>(t)] = log_sigmoid(boundary_logits[2 * static_cast<std::size_t>(t)]);
            ends[static_cast<std::size_t>(t)] = log_sigmoid(boundary_logits[2 * static_cast<std::size_t>(t) + 1]);
        }
        starts.back() = starts[starts.size() - 2];
        ends.back() = ends[ends.size() - 2];
        const auto placed = place_word_boundaries(starts, ends, anchors, timing.placement);
        if (!placed)
        {
            error = std::format("no placement of the word boundaries keeps {} words in order in {} frames; the words "
                                "keep the word timestamp head's times.",
                anchors.size(), feature_frames);
            return out;
        }
        for (std::size_t w = 0; w < out.size(); ++w)
        {
            out[w].start = seconds((*placed)[w].first);
            out[w].end = seconds((*placed)[w].second);
        }
        return out;
    }
}
