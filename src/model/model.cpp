#include "model/model_impl.h"

#include "audio/resample.h"
#include "io/safetensors.h"
#include "io/wav.h"
#include "model/alignment.h"
#include "text/script.h"
#include "util/strings.h"
#include "util/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <numeric>

namespace cohear
{
    namespace
    {
        [[nodiscard]] std::string_view trim(std::string_view text) noexcept
        {
            constexpr std::string_view space = " \t\n\r\f\v";
            const std::size_t first = text.find_first_not_of(space);
            if (first == std::string_view::npos)
                return {};
            return text.substr(first, text.find_last_not_of(space) - first + 1);
        }

    }

    model::impl::impl(model_config c, model_weights w, cohear::tokenizer t, int threads)
        : config(std::move(c)), weights(std::move(w)), tokenizer(std::move(t)), features(config.features),
          pool(std::make_unique<thread_pool>(threads))
    {
        engine = make_cpu_backend(config, weights, *pool);
    }

    result<std::vector<std::int32_t>> model::impl::prompt(const std::string &language, transcript_mode mode) const
    {
        std::string code = language.empty() ? config.auto_language : language;
        if (!language.empty() && !std::ranges::contains(config.languages, language))
        {
            std::string supported;
            for (const std::string &l : config.languages)
                supported += (supported.empty() ? "" : " ") + l;
            return std::unexpected(error{std::format("unsupported language \"{}\" (supported: {})", language, supported)});
        }
        const std::string_view mode_name = mode == transcript_mode::clean ? "clean" : "verbatim";
        std::vector<std::int32_t> ids;
        for (const std::string &piece : config.prompt_template)
        {
            const std::string filled = replace_all(replace_all(piece, "{language}", code), "{transcript_mode}", mode_name);
            const auto id = tokenizer.find(filled);
            if (!id)
                return std::unexpected(error{std::format("tokenizer has no prompt token \"{}\"", filled)});
            ids.push_back(*id);
        }
        return ids;
    }

    std::vector<std::int32_t> model::impl::transcribe_chunk(std::span<const float> samples,
        std::span<const std::int32_t> prompt_ids, bool dither, const tensor_probe *probe)
    {
        const cohear::features f = features.compute(samples, dither, pool.get());
        if (probe != nullptr)
            (*probe)("features", f.data.data(), f.frames, f.n_mels);
        // the padding frame carries no audio; with batch size 1 the valid frames are the whole input
        if (encoder::output_frames(f.valid) < 1)
            return {};
        engine->encode(0, f.data.data(), f.valid, probe);
        const int slot = 0;
        engine->start(std::span(&slot, 1), probe);

        std::vector<std::int32_t> generated;
        std::vector<std::int32_t> next(prompt_ids.begin(), prompt_ids.end());
        const int only = 0;
        std::int32_t token = 0;
        while (static_cast<int>(prompt_ids.size() + generated.size()) < config.max_length)
        {
            engine->step(std::span(&only, 1), next, std::span(&token, 1), probe);
            if (token == config.eos_token || engine->failed())
                break;
            generated.push_back(token);
            next.assign(1, token);
        }
        return generated;
    }

    std::vector<std::vector<std::int32_t>> model::impl::transcribe_chunks(std::span<const float> samples,
        std::span<const chunk_span> chunks, std::span<const std::int32_t> prompt_ids, bool dither,
        std::vector<chunk_states> *states)
    {
        std::vector<std::vector<std::int32_t>> out(chunks.size());
        if (states != nullptr)
            states->assign(chunks.size(), {});
        for (std::size_t first = 0; first < chunks.size(); first += max_batch)
        {
            const std::size_t count = std::min<std::size_t>(max_batch, chunks.size() - first);
            // encoded one by one (the encoder is bound by arithmetic, not by reading weights)
            std::vector<int> slots;
            std::vector<std::size_t> owner;
            for (std::size_t i = 0; i < count; ++i)
            {
                const chunk_span &chunk = chunks[first + i];
                const cohear::features f =
                    features.compute(samples.subspan(chunk.begin, chunk.end - chunk.begin), dither, pool.get());
                if (encoder::output_frames(f.valid) < 1)
                    continue;
                if (states != nullptr)
                {
                    chunk_states &s = (*states)[first + i];
                    s.feature_frames = f.valid;
                    // the word boundary head runs where the encoder does, or on the CPU from a kept block
                    const bool on_host = !alignment.blocks.empty() && !alignment_heads_on_device;
                    if (on_host)
                        s.features.assign(f.data.begin(), f.data.begin() + static_cast<std::ptrdiff_t>(f.valid) * f.n_mels);
                    const layer_copy keep[] = {{config.alignment.timestamp_layer, &s.rows},
                        {config.alignment.boundary_layer, &s.boundary_rows}};
                    engine->encode(static_cast<int>(slots.size()), f.data.data(), f.valid, nullptr,
                        std::span(keep, on_host ? 2 : 1), alignment_heads_on_device ? &s.boundaries : nullptr);
                }
                else
                {
                    engine->encode(static_cast<int>(slots.size()), f.data.data(), f.valid);
                }
                slots.push_back(static_cast<int>(slots.size()));
                owner.push_back(first + i);
            }
            if (slots.empty())
                continue;

            engine->start(slots);
            std::vector<int> live(slots.size());
            std::iota(live.begin(), live.end(), 0);
            std::vector<std::int32_t> next;
            for (std::size_t i = 0; i < slots.size(); ++i)
                next.insert(next.end(), prompt_ids.begin(), prompt_ids.end());
            std::vector<std::int32_t> best(slots.size());
            for (int length = static_cast<int>(prompt_ids.size()); !live.empty() && length < config.max_length; ++length)
            {
                engine->step(live, next, std::span(best).first(live.size()));
                if (engine->failed())
                    return out;
                std::vector<int> still;
                next.clear();
                for (std::size_t j = 0; j < live.size(); ++j)
                {
                    const std::int32_t token = best[j];
                    if (token == config.eos_token)
                        continue;
                    out[owner[static_cast<std::size_t>(live[j])]].push_back(token);
                    still.push_back(live[j]);
                    next.push_back(token);
                }
                live = std::move(still);
            }
        }
        return out;
    }

    void model::impl::check_alignment(const std::filesystem::path &model_dir)
    {
        if (config.alignment.timestamp_layer < 0)
            timestamps_error = "the model has no word timestamp head";
        else if (!tokenizer.encode_error().empty())
            timestamps_error = "tokenizer.json: " + tokenizer.encode_error();
        else if (!std::filesystem::is_regular_file(model_dir / "alignment_tokenizer" / "tokenizer.json"))
            timestamps_error = "the model has no alignment_tokenizer/tokenizer.json";
    }

    bool model::impl::load_alignment()
    {
        if (alignment_loaded || !timestamps_error.empty())
            return timestamps_error.empty();
        const auto fail = [&](std::string why) {
            timestamps_error = std::move(why);
            return false;
        };
        auto labels = tokenizer::load(dir / "alignment_tokenizer" / "tokenizer.json");
        if (!labels)
            return fail(labels.error().message);
        if (!labels->encode_error().empty())
            return fail("alignment_tokenizer/tokenizer.json: " + labels->encode_error());
        // the word-start marker is the blank, after the labels
        const auto blank_id = labels->find("\xE2\x96\x81");
        if (!blank_id || *blank_id != config.alignment.vocab - 1)
            return fail("the alignment tokenizer's blank is not the head's last class");
        auto file = safetensors::open(dir / "model.safetensors");
        auto head = file ? load_alignment_weights(*file, config) : std::unexpected(file.error());
        if (!head)
            return fail(head.error().message);
        label_tokenizer = std::move(*labels);
        blank = *blank_id;
        alignment = std::move(*head);
        alignment_heads_on_device = !alignment.blocks.empty() && engine->load_alignment_heads(config.alignment, alignment);
        alignment_loaded = true;
        return true;
    }

    model::impl::timed_chunk model::impl::time_chunk(std::string_view text, const std::string &language,
        const chunk_states &states)
    {
        const int hidden = config.encoder.hidden;
        const int classes = config.alignment.vocab;
        const int head_frames = encoder::output_frames(states.feature_frames);
        if (head_frames < 1 || states.rows.size() < static_cast<std::size_t>(head_frames) * hidden)
            return {};
        const std::vector<word_labels> labelled =
            words_with_labels(tokenizer, label_tokenizer, text, written_without_spaces(language, text), blank);
        std::vector<float> log_probs;
        if (!alignment_heads_on_device || !engine->timestamp_log_probs(states.rows.data(), head_frames, log_probs))
        {
            log_probs.resize(static_cast<std::size_t>(head_frames) * static_cast<std::size_t>(classes));
            linear(*pool, states.rows.data(), head_frames, hidden, alignment.timestamp_head, log_probs.data(), classes);
            log_softmax_rows(*pool, log_probs.data(), head_frames, classes);
        }
        const alignment_config &a = config.alignment;
        const alignment_timing timing{a.subsampling,
            static_cast<double>(config.features.hop_length) / config.features.sample_rate,
            {static_cast<double>(a.window_frames), a.penalty, a.min_duration_frames}};
        // the logits the backend computed, or the head on the CPU from the kept block
        const float *boundaries = states.boundaries.size() == static_cast<std::size_t>(states.feature_frames) * 2
            ? states.boundaries.data()
            : nullptr;
        std::vector<float> computed;
        if (boundaries == nullptr && !alignment.blocks.empty() &&
            states.boundary_rows.size() >= static_cast<std::size_t>(head_frames) * hidden &&
            states.features.size() >= static_cast<std::size_t>(states.feature_frames) * config.encoder.mels)
        {
            computed = boundary_logits(*pool, a, alignment, states.boundary_rows.data(), hidden,
                states.features.data(), states.feature_frames, config.encoder.mels);
            boundaries = computed.data();
        }
        timed_chunk out;
        out.words = time_words(labelled, log_probs.data(), head_frames, classes, blank, states.feature_frames,
            boundaries, timing, out.error);
        // too few frames: none of the words is timed (_unaligned_words)
        if (out.words.empty() && !out.error.empty())
        {
            for (const word_labels &w : labelled)
            {
                if (!w.labels.empty())
                    out.unaligned.push_back({w.text, static_cast<int>(out.unaligned.size())});
            }
        }
        return out;
    }

    model::model(std::unique_ptr<impl> state) : impl_(std::move(state)) {}

    model::~model() = default;

    result<std::unique_ptr<model>> model::load(const std::filesystem::path &model_dir, const load_options &options)
    {
        const auto started = std::chrono::steady_clock::now();
        auto config = load_config(model_dir);
        if (!config)
            return std::unexpected(config.error());
        auto vocabulary = tokenizer::load(model_dir / "tokenizer.json");
        if (!vocabulary)
            return std::unexpected(vocabulary.error());
        auto weights = [&]() -> result<model_weights> {
            // the packed weights are copies: the mapping closes once they are made
            auto file = safetensors::open(model_dir / "model.safetensors");
            if (!file)
                return std::unexpected(file.error());
            return load_weights(*file, *config,
                options.precision == precision::int8 ? weight_format::int8 : weight_format::bf16);
        }();
        if (!weights)
            return std::unexpected(weights.error());
        const int threads = options.threads > 0 ? options.threads : thread_pool::default_threads();
        auto state = std::make_unique<impl>(std::move(*config), std::move(*weights), std::move(*vocabulary), threads);
        state->check_alignment(model_dir);
        if (options.device == device::cuda)
        {
            std::string message;
            auto gpu = make_cuda_backend(state->config, state->weights, message);
            if (!gpu)
            {
                if (message.starts_with("not enough GPU memory") && options.precision == precision::bf16)
                    message += "; int8 weights (--int8) take about half";
                return std::unexpected(error{"CUDA: " + message});
            }
            // the GPU holds its own copy: the CPU engine and the host weights go
            state->engine = std::move(gpu);
            state->weights = {};
        }
        state->dir = model_dir;
        state->options = options;
        state->load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return std::unique_ptr<model>(new model(std::move(state)));
    }

    result<transcript> model::transcribe(std::span<const float> samples, const transcribe_options &options)
    {
        auto prompt = impl_->prompt(options.language, options.mode);
        if (!prompt)
            return std::unexpected(prompt.error());
        if (options.word_timestamps && !impl_->load_alignment())
            return std::unexpected(error{"word timestamps: " + impl_->timestamps_error});

        transcript out;
        std::string joined_spaced;
        std::string joined_tight;
        const model_config &config = impl_->config;
        const std::vector<chunk_span> chunks = split_chunks(samples, {config.features.sample_rate, config.max_clip_seconds,
            config.boundary_search_seconds, config.min_energy_window_samples});
        std::vector<impl::chunk_states> states;
        const auto generated = impl_->transcribe_chunks(samples, chunks, *prompt, options.dither,
            options.word_timestamps ? &states : nullptr);
        // each chunk's words are shifted by the length of the chunks before it, in whole feature frames
        const double hop_seconds =
            static_cast<double>(impl_->config.features.hop_length) / impl_->config.features.sample_rate;
        int frames_before = 0;
        for (std::size_t c = 0; c < generated.size(); ++c)
        {
            const std::vector<std::int32_t> &ids = generated[c];
            out.tokens.insert(out.tokens.end(), ids.begin(), ids.end());
            const std::string text = impl_->tokenizer.decode(ids);
            if (options.word_timestamps)
            {
                const double offset = frames_before * hop_seconds;
                impl::timed_chunk timed = impl_->time_chunk(text, options.language, states[c]);
                // a chunk's unaligned words are indexed after the words before it
                const int position = static_cast<int>(out.words.size() + out.unaligned_words.size());
                for (word &w : timed.words)
                {
                    w.start = std::round((offset + w.start) * 100.0) / 100.0;
                    w.end = std::round((offset + w.end) * 100.0) / 100.0;
                    out.words.push_back(std::move(w));
                }
                for (unaligned_word &w : timed.unaligned)
                    out.unaligned_words.push_back({std::move(w.text), position + w.index});
                if (!timed.error.empty())
                    out.alignment_error += (out.alignment_error.empty() ? "" : " ") + timed.error;
                frames_before += states[c].feature_frames;
            }
            // the processor's _reassemble_chunk_texts: empty chunks dropped, the others trimmed and joined
            const std::string_view part = trim(text);
            if (part.empty())
                continue;
            joined_spaced += joined_spaced.empty() ? std::string(part) : " " + std::string(part);
            joined_tight += part;
        }
        if (impl_->engine->failed() || !impl_->engine->finish())
            return std::unexpected(error{"CUDA: " + impl_->engine->error()});
        out.chunks = static_cast<int>(chunks.size());
        const bool tight = written_without_spaces(options.language, joined_tight);
        out.text = chunks.size() > 1 && tight ? joined_tight : joined_spaced;
        return out;
    }

    result<transcript> model::transcribe_file(const std::filesystem::path &path, const transcribe_options &options)
    {
        auto clip = read_wav(path);
        if (!clip)
            return std::unexpected(clip.error());
        const int rate = impl_->config.features.sample_rate;
        if (clip->sample_rate != rate)
            clip->samples = resample(clip->samples, clip->sample_rate, rate);
        return transcribe(clip->samples, options);
    }

    model_info model::info() const
    {
        const impl &m = *impl_;
        model_info out;
        out.name = m.dir.filename().string();
        if (out.name.empty())
            out.name = m.dir.parent_path().filename().string();
        out.path = m.dir;
        out.device = m.options.device;
        out.precision = m.options.precision;
        out.backend = m.engine->description();
        out.encoder_layers = m.config.encoder.layers;
        out.encoder_hidden = m.config.encoder.hidden;
        out.decoder_layers = m.config.decoder.layers;
        out.languages = m.config.languages;
        out.word_timestamps_error = m.timestamps_error;
        out.load_seconds = m.load_seconds;
        out.device_memory = m.engine->device_memory();
        out.device_memory_peak = m.engine->device_memory_peak();
        return out;
    }
}
