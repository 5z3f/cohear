#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

// inference for Cohere Transcribe 2.0 (Nano and 2B): speech to text in 14 languages
//
//     auto model = cohear::model::load("models/cohere-transcribe-2.0-nano");
//     if (!model)
//         return fail(model.error().message);
//     auto transcript = (*model)->transcribe_file("clip.wav", {.language = "en"});
//
// the model directory is the Hugging Face repository as downloaded: config.json, processor_config.json,
// tokenizer.json and model.safetensors.
//
// A model transcribes one call at a time: share it between threads behind a mutex, or give each thread its own
namespace cohear
{
    struct error
    {
        std::string message;
    };

    template <typename T>
    using result = std::expected<T, error>;

    enum class device : std::uint8_t
    {
        cpu,
        cuda,
    };

    // verbatim keeps disfluencies ("uh", repeats); clean drops them
    enum class transcript_mode : std::uint8_t
    {
        verbatim,
        clean,
    };

    // how the weights of the linear layers are kept in memory
    enum class precision : std::uint8_t
    {
        // as published: matches the reference model token for token
        bf16,
        // 8-bit with a scale per 32 values: half the memory and faster decoding, slightly different output
        int8,
    };

    struct load_options
    {
        cohear::device device = device::cpu;
        // 0: one thread per physical core
        int threads = 0;
        cohear::precision precision = precision::bf16;
    };

    struct transcribe_options
    {
        // ISO 639-1: ar de el en es fr it ja ko nl pl pt vi zh; empty detects the language
        std::string language;
        transcript_mode mode = transcript_mode::verbatim;
        // the feature extractor's deterministic dither, as transformers applies it; off matches NeMo
        bool dither = true;
        // time each word (in Chinese and Japanese, each token) as align_word_timestamps does: on the word timestamp
        // head's 80 ms frames, refined to 10 ms by the word boundary head; see model_info::word_timestamps_error
        bool word_timestamps = false;
    };

    struct word
    {
        // as in the text, punctuation included
        std::string text;
        // seconds from the start of the audio
        double start = 0.0;
        double end = 0.0;
    };

    // a word that could not be timed, and its position among the timed and untimed words together
    struct unaligned_word
    {
        std::string text;
        int index = 0;
    };

    struct transcript
    {
        std::string text;
        // with transcribe_options::word_timestamps: the words of the text that have letters or digits, in order
        std::vector<word> words;
        // the words that could not be timed (a chunk with fewer frames than its text needs), and what went wrong:
        // why words are unaligned, or that no placement of the word boundaries kept the words in order, so they have
        // the 80 ms times. Empty when everything was timed
        std::vector<unaligned_word> unaligned_words;
        std::string alignment_error;
        // generated ids of every chunk, without the prompts and end tokens
        std::vector<std::int32_t> tokens;
        // audio longer than 30 s is split at quiet points and transcribed in chunks
        int chunks = 0;
    };

    enum class subtitle_format
    {
        srt,
        vtt,
    };

    // the timed words of a transcript (transcribe_options::word_timestamps) as SubRip or WebVTT subtitles: cues of
    // up to two lines of 42 columns and 7 s, ending at the ends of sentences and at pauses of a second
    [[nodiscard]] std::string subtitles(const transcript &t, subtitle_format format);

    // the sample rate the model takes
    inline constexpr int sample_rate = 16000;

    // band-limited conversion of mono samples between sample rates (polyphase windowed sinc at the exact ratio)
    [[nodiscard]] std::vector<float> resample(std::span<const float> input, int from_rate, int to_rate);

    struct audio
    {
        // mono, in [-1, 1]
        std::vector<float> samples;
        int sample_rate = 0;
    };

    // WAV, PCM 8/16/24/32-bit or IEEE float, any sample rate; channels are averaged to mono
    [[nodiscard]] result<audio> parse_wav(std::span<const std::uint8_t> file);
    [[nodiscard]] result<audio> read_wav(const std::filesystem::path &path);

    // what a loaded model is and where it runs
    struct model_info
    {
        // the model directory's name ("cohere-transcribe-2.0-nano") and path
        std::string name;
        std::filesystem::path path;
        cohear::device device = device::cpu;
        cohear::precision precision = precision::bf16;
        // "cpu, 6 threads", "cuda, NVIDIA GeForce RTX 3050 Laptop GPU, compute 8.6, 4.0 GB, 846 MB of weights"
        std::string backend;
        int encoder_layers = 0;
        int encoder_hidden = 0;
        int decoder_layers = 0;
        // ISO 639-1 codes the model transcribes
        std::vector<std::string> languages;
        // whether it can time words (empty), or why not
        std::string word_timestamps_error;
        double load_seconds = 0.0;
        // GPU memory the model holds now and at most since it was loaded, in bytes; 0 on the CPU
        std::size_t device_memory = 0;
        std::size_t device_memory_peak = 0;
    };

    class model
    {
    public:
        [[nodiscard]] static result<std::unique_ptr<model>> load(const std::filesystem::path &model_dir,
            const load_options &options = {});

        ~model();
        model(const model &) = delete;
        model &operator=(const model &) = delete;

        // mono samples in [-1, 1] at 16 kHz
        [[nodiscard]] result<transcript> transcribe(std::span<const float> samples,
            const transcribe_options &options = {});
        // WAV (PCM 8/16/24/32-bit or float) at any sample rate and channel count
        [[nodiscard]] result<transcript> transcribe_file(const std::filesystem::path &path,
            const transcribe_options &options = {});
        [[nodiscard]] model_info info() const;

        struct impl;
        [[nodiscard]] impl &internals() noexcept
        {
            return *impl_;
        }

    private:
        explicit model(std::unique_ptr<impl> state);
        std::unique_ptr<impl> impl_;
    };
}
