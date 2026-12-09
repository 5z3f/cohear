#pragma once

#include "audio/chunks.h"
#include "audio/features.h"
#include "model/alignment.h"
#include "model/backend.h"
#include "model/encoder.h"
#include "model/weights.h"
#include "text/tokenizer.h"
#include "util/thread_pool.h"

#include <cohear/cohear.h>

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// the state behind cohear::model; tests reach the stages through it
namespace cohear
{
    struct model::impl
    {
        // chunks decoded together: each step reads the decoder weights once for all of them
        static constexpr int max_batch = 8;

        model_config config;
        model_weights weights;
        cohear::tokenizer tokenizer;
        // for word timestamps, loaded on first use: the alignment tokenizer, its blank, and the word timestamp head;
        // or why there are none
        cohear::tokenizer label_tokenizer;
        std::int32_t blank = -1;
        alignment_weights alignment;
        bool alignment_loaded = false;
        // the backend runs the alignment heads: the word boundary head as it encodes, the word timestamp head on request
        bool alignment_heads_on_device = false;
        std::string timestamps_error;
        feature_extractor features;
        std::unique_ptr<thread_pool> pool;
        // the encoder and decoder, on the CPU or a GPU
        std::unique_ptr<cohear::backend> engine;
        // where it was loaded from and how, for model::info
        std::filesystem::path dir;
        load_options options;
        double load_seconds = 0.0;

        // on the CPU; a GPU engine is set afterwards, and the host weights then dropped
        impl(model_config c, model_weights w, cohear::tokenizer t, int threads);

        // the decoder prompt for a language (empty: detect) and transcript mode
        [[nodiscard]] result<std::vector<std::int32_t>> prompt(const std::string &language, transcript_mode mode) const;

        // generated ids of one chunk of at most max_clip seconds, end token excluded
        [[nodiscard]] std::vector<std::int32_t> transcribe_chunk(std::span<const float> samples,
            std::span<const std::int32_t> prompt, bool dither, const tensor_probe *probe = nullptr);

        // what the word timestamp head needs of a chunk: its valid feature frames and the encoder block it reads
        struct chunk_states
        {
            int feature_frames = 0;
            std::vector<float> rows;
            // for the word boundary head on the CPU: the block it reads and the valid frames' features; or its
            // logits (frames, 2), where the backend runs it
            std::vector<float> boundary_rows;
            std::vector<float> features;
            std::vector<float> boundaries;
        };

        // the same for every chunk of `samples`, decoded max_batch at a time; ids equal transcribe_chunk's. With
        // `states`, each chunk's states for the word timestamp head too
        [[nodiscard]] std::vector<std::vector<std::int32_t>> transcribe_chunks(std::span<const float> samples,
            std::span<const chunk_span> chunks, std::span<const std::int32_t> prompt, bool dither,
            std::vector<chunk_states> *states = nullptr);

        // whether the model has what word timestamps need, without loading it: sets timestamps_error if not
        void check_alignment(const std::filesystem::path &model_dir);
        // loads the alignment tokenizer and the word timestamp head once; false with timestamps_error set if it fails
        [[nodiscard]] bool load_alignment();

        struct timed_chunk
        {
            // in seconds from the chunk's start
            std::vector<word> words;
            // the words with labels that could not be timed, by position among them
            std::vector<unaligned_word> unaligned;
            std::string error;
        };

        // the words of one chunk's text timed on its states
        [[nodiscard]] timed_chunk time_chunk(std::string_view text, const std::string &language,
            const chunk_states &states);
    };
}
