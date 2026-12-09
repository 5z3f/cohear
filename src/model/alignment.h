#pragma once

#include "model/weights.h"
#include "text/tokenizer.h"

#include <cohear/cohear.h>

#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <string>
#include <string_view>
#include <vector>

// word timestamps as CohereAsrV2Processor.align_word_timestamps gives them for one transcribed chunk: the words'
// labels in the alignment tokenizer's vocabulary are force-aligned (torchaudio.functional.forced_align) on the log
// probabilities of the word timestamp head, which reads an encoder block, one frame per 8 spectrogram frames (80 ms)
namespace cohear
{
    struct word_labels
    {
        std::string text;
        // none for a word of punctuation only, which is not timed
        std::vector<std::int32_t> labels;
    };


    // the words of a transcript (split at spaces by the model tokenizer's normalizer, or its tokens) with their labels:
    // the alignment tokenizer's ids of each word after NFKC and case folding, the blank left out
    // (_split_words and _map_to_ctc_labels)
    [[nodiscard]] std::vector<word_labels> words_with_labels(const tokenizer &text_tokenizer,
        const tokenizer &label_tokenizer, std::string_view text, bool by_token, std::int32_t blank);

    class thread_pool;

    // log_softmax of each row, in place, rows spread over the pool
    void log_softmax_rows(thread_pool &pool, float *x, int rows, int cols);

    // torchaudio.functional.forced_align on (frames * repeat, classes) log probabilities, each row of `log_probs` used
    // `repeat` times in a row: the label or blank of every frame on the most likely path. Empty when the frames are
    // too few (fewer than the labels and their adjacent repeats)
    [[nodiscard]] std::vector<std::int32_t> forced_align(const float *log_probs, int frames, int repeat, int classes,
        std::span<const std::int32_t> labels, std::int32_t blank);

    struct frame_span
    {
        int start = 0;
        int end = 0;
    };

    // torchaudio.functional.merge_tokens: the [start, end) frames of each run of one label, blanks left out
    [[nodiscard]] std::vector<frame_span> merge_tokens(std::span<const std::int32_t> frame_labels, std::int32_t blank);

    // the word boundary head over one chunk's valid frames: from the encoder block it reads, (encoder frames,
    // encoder hidden), and the log-mel features, (frames, mels), the word-start and word-end logits of each
    // spectrogram frame, (frames, 2)
    [[nodiscard]] std::vector<float> boundary_logits(thread_pool &pool, const alignment_config &config,
        const alignment_weights &weights, const float *encoder_rows, int encoder_hidden, const float *features,
        int frames, int mels);

    struct boundary_placement
    {
        double window = 48.0;
        double penalty = 0.05;
        int min_duration = 6;
    };

    // _place_word_boundaries: the start and end of every word, in order and each at least min_duration long, within
    // the window of its anchors, maximizing the boundary scores less the penalty per frame from the anchors. nullopt
    // when no placement keeps to that
    [[nodiscard]] std::optional<std::vector<std::pair<int, int>>> place_word_boundaries(
        std::span<const double> start_scores, std::span<const double> end_scores,
        std::span<const std::pair<int, int>> anchors, const boundary_placement &placement);

    struct alignment_timing
    {
        // spectrogram frames per head frame, and seconds per spectrogram frame
        int subsampling = 8;
        double hop_seconds = 0.01;
        boundary_placement placement;
    };

    // the words with labels timed on one chunk's head log probabilities, (head_frames, classes), its valid frames
    // only, in seconds from the chunk's start (_align_row and _time_words): each from its first label's start to its
    // last label's end, or with the word boundary head's logits, (feature_frames, 2), where it places them near
    // those. `error` says why, when the words could not be timed, or kept the first times
    [[nodiscard]] std::vector<word> time_words(std::span<const word_labels> words, const float *log_probs,
        int head_frames, int classes, std::int32_t blank, int feature_frames, const float *boundary_logits,
        const alignment_timing &timing, std::string &error);
}
