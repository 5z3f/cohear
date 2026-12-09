#include <cohear/cohear.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace
{
    constexpr std::string_view usage = R"(usage: cohear [options] <audio.wav>...

  --model <dir>      model directory (default: models/cohere-transcribe-2.0-nano)
  --language <code>  ar de el en es fr it ja ko nl pl pt vi zh (default: detect)
  --clean            drop disfluencies (default: verbatim)
  --no-dither        skip the feature extractor's dither (matches NeMo)
  --threads <n>      worker threads (default: one per physical core)
  --int8             8-bit weights: half the memory, faster, slightly different output
  --cuda             run on the GPU (builds with -DCOHEAR_CUDA=ON)
  --tokens           also print the generated token ids
  --words            also print each word with its start and end in seconds
  --srt, --vtt       print subtitles (SubRip or WebVTT) instead of the text
  --timing           print load and transcription times to stderr
)";

    struct arguments
    {
        std::string model = "models/cohere-transcribe-2.0-nano";
        cohear::transcribe_options options;
        int threads = 0;
        bool int8 = false;
        bool cuda = false;
        bool tokens = false;
        bool timing = false;
        // print subtitles instead of the text
        std::optional<cohear::subtitle_format> subtitles;
        std::vector<std::string> files;
    };

    [[nodiscard]] bool parse_arguments(int argc, char **argv, arguments &out)
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view arg = argv[i];
            const auto value = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
            if (arg == "--model")
            {
                const char *v = value();
                if (v == nullptr)
                    return false;
                out.model = v;
            }
            else if (arg == "--language")
            {
                const char *v = value();
                if (v == nullptr)
                    return false;
                out.options.language = v;
            }
            else if (arg == "--threads")
            {
                const char *v = value();
                if (v == nullptr)
                    return false;
                out.threads = std::atoi(v);
            }
            else if (arg == "--clean")
            {
                out.options.mode = cohear::transcript_mode::clean;
            }
            else if (arg == "--int8")
            {
                out.int8 = true;
            }
            else if (arg == "--cuda")
            {
                out.cuda = true;
            }
            else if (arg == "--no-dither")
            {
                out.options.dither = false;
            }
            else if (arg == "--tokens")
            {
                out.tokens = true;
            }
            else if (arg == "--words")
            {
                out.options.word_timestamps = true;
            }
            else if (arg == "--srt" || arg == "--vtt")
            {
                out.subtitles = arg == "--srt" ? cohear::subtitle_format::srt : cohear::subtitle_format::vtt;
                out.options.word_timestamps = true;
            }
            else if (arg == "--timing")
            {
                out.timing = true;
            }
            else if (arg.starts_with("--"))
            {
                return false;
            }
            else
            {
                out.files.emplace_back(arg);
            }
        }
        return !out.files.empty();
    }

    // the most memory this process has held so far, in MB (0 where unknown)
    [[nodiscard]] double peak_memory_mb()
    {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS counters{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof counters))
            return static_cast<double>(counters.PeakWorkingSetSize) / (1024.0 * 1024.0);
#else
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0)
        {
            // bytes on macOS, kilobytes on Linux
#ifdef __APPLE__
            return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
            return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
        }
#endif
        return 0.0;
    }

    [[nodiscard]] double seconds_since(std::chrono::steady_clock::time_point start)
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
}

int main(int argc, char **argv)
{
#ifdef _WIN32
    // transcripts are UTF-8
    SetConsoleOutputCP(CP_UTF8);
#endif
    arguments args;
    if (!parse_arguments(argc, argv, args))
    {
        std::fputs(usage.data(), stderr);
        return 2;
    }

    const auto load_start = std::chrono::steady_clock::now();
    auto model = cohear::model::load(args.model,
        {.device = args.cuda ? cohear::device::cuda : cohear::device::cpu,
            .threads = args.threads,
            .precision = args.int8 ? cohear::precision::int8 : cohear::precision::bf16});
    if (!model)
    {
        std::fprintf(stderr, "cohear: %s\n", model.error().message.c_str());
        return 1;
    }
    if (args.timing)
        std::fprintf(stderr, "load: %.2f s\n", seconds_since(load_start));

    int failures = 0;
    for (const std::string &file : args.files)
    {
        const auto start = std::chrono::steady_clock::now();
        const auto transcript = (*model)->transcribe_file(std::filesystem::path(file), args.options);
        if (!transcript)
        {
            std::fprintf(stderr, "cohear: %s\n", transcript.error().message.c_str());
            ++failures;
            continue;
        }
        if (args.subtitles)
        {
            if (args.files.size() > 1)
                std::printf("%s:\n", file.c_str());
            std::fputs(cohear::subtitles(*transcript, *args.subtitles).c_str(), stdout);
            if (!transcript->alignment_error.empty())
                std::fprintf(stderr, "%s: word timestamps: %s\n", file.c_str(), transcript->alignment_error.c_str());
            if (args.timing)
                std::fprintf(stderr, "%s: %.2f s, %d chunk(s)\n", file.c_str(), seconds_since(start), transcript->chunks);
            continue;
        }
        if (args.files.size() > 1)
            std::printf("%s: ", file.c_str());
        std::printf("%s\n", transcript->text.c_str());
        if (args.tokens)
        {
            for (const std::int32_t id : transcript->tokens)
                std::printf("%d ", id);
            std::printf("\n");
        }
        // the timed words, and the untimed ones in their places
        const auto &untimed = transcript->unaligned_words;
        std::size_t next_timed = 0;
        std::size_t next_untimed = 0;
        while (next_timed < transcript->words.size() || next_untimed < untimed.size())
        {
            if (next_untimed < untimed.size() &&
                (untimed[next_untimed].index == static_cast<int>(next_timed + next_untimed) ||
                    next_timed == transcript->words.size()))
            {
                std::printf("%8s %8s  %s\n", "?", "?", untimed[next_untimed++].text.c_str());
                continue;
            }
            const cohear::word &w = transcript->words[next_timed++];
            std::printf("%8.2f %8.2f  %s\n", w.start, w.end, w.text.c_str());
        }
        if (!transcript->alignment_error.empty())
            std::fprintf(stderr, "%s: word timestamps: %s\n", file.c_str(), transcript->alignment_error.c_str());
        if (args.timing)
            std::fprintf(stderr, "%s: %.2f s, %d chunk(s)\n", file.c_str(), seconds_since(start), transcript->chunks);
    }
    if (args.timing)
        std::fprintf(stderr, "peak memory: %.0f MB\n", peak_memory_mb());
    return failures == 0 ? 0 : 1;
}
