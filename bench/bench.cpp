#include "audio/resample.h"
#include "io/wav.h"
#include "model/model_impl.h"
#include "util/profile.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

// times cohear stage by stage on WAV files: one warm-up run, then the median of --reps runs; the output lines are
// what tools/reference/bench_reference.py prints for PyTorch, to compare side by side
namespace
{
    using clock_type = std::chrono::steady_clock;

    [[nodiscard]] double seconds(clock_type::time_point from, clock_type::time_point to)
    {
        return std::chrono::duration<double>(to - from).count();
    }

    [[nodiscard]] double median(std::vector<double> values)
    {
        std::ranges::sort(values);
        return values.empty() ? 0.0 : values[values.size() / 2];
    }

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

    struct timing
    {
        double features = 0.0;
        double encoder = 0.0;
        double decoder = 0.0;
        int tokens = 0;
    };

    // one chunk through the stages, timed; greedy decoding as model::transcribe does it
    [[nodiscard]] timing run_once(cohear::model::impl &state, std::span<const float> samples,
        std::span<const std::int32_t> prompt)
    {
        timing t;
        const auto t0 = clock_type::now();
        const cohear::features f = state.features.compute(samples, true, state.pool.get());
        const auto t1 = clock_type::now();
        state.engine->encode(0, f.data.data(), f.valid);
        // a GPU queues the encoder: wait for it, so its time is not counted as the decoder's
        static_cast<void>(state.engine->finish());
        const auto t2 = clock_type::now();
        const int slot = 0;
        state.engine->start(std::span(&slot, 1));
        std::vector<std::int32_t> next(prompt.begin(), prompt.end());
        std::int32_t token = 0;
        int length = static_cast<int>(prompt.size());
        while (length < state.config.max_length)
        {
            state.engine->step(std::span(&slot, 1), next, std::span(&token, 1));
            if (token == state.config.eos_token || state.engine->failed())
                break;
            next.assign(1, token);
            ++length;
            ++t.tokens;
        }
        const auto t3 = clock_type::now();
        t.features = seconds(t0, t1);
        t.encoder = seconds(t1, t2);
        t.decoder = seconds(t2, t3);
        return t;
    }
}

int main(int argc, char **argv)
{
    std::string model_dir = "models/cohere-transcribe-2.0-nano";
    std::string language = "en";
    int reps = 3;
    int threads = 0;
    bool int8 = false;
    bool cuda = false;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--model" && i + 1 < argc)
            model_dir = argv[++i];
        else if (arg == "--language" && i + 1 < argc)
            language = argv[++i];
        else if (arg == "--reps" && i + 1 < argc)
            reps = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--threads" && i + 1 < argc)
            threads = std::atoi(argv[++i]);
        else if (arg == "--int8")
            int8 = true;
        else if (arg == "--cuda")
            cuda = true;
        else
            files.emplace_back(arg);
    }
    if (files.empty())
    {
        std::fputs("usage: cohear_bench [--model dir] [--language xx] [--reps n] [--threads n] [--int8] [--cuda] <wav>...\n", stderr);
        return 2;
    }

    const auto load_start = clock_type::now();
    auto model = cohear::model::load(model_dir,
        {.device = cuda ? cohear::device::cuda : cohear::device::cpu,
            .threads = threads,
            .precision = int8 ? cohear::precision::int8 : cohear::precision::bf16});
    if (!model)
    {
        std::fprintf(stderr, "%s\n", model.error().message.c_str());
        return 1;
    }
    auto &state = (*model)->internals();
    std::printf("cohear  load %.2f s, %s\n", seconds(load_start, clock_type::now()),
        state.engine->description().c_str());
    std::printf("%-32s %7s %7s %9s %9s %9s %8s %7s\n", "clip", "audio", "tokens", "features", "encoder", "decoder",
        "total", "x rt");

    double audio_total = 0.0;
    double time_total = 0.0;
    for (const std::string &file : files)
    {
        auto clip = cohear::read_wav(file);
        if (!clip)
        {
            std::fprintf(stderr, "%s\n", clip.error().message.c_str());
            continue;
        }
        const int rate = state.config.features.sample_rate;
        if (clip->sample_rate != rate)
            clip->samples = cohear::resample(clip->samples, clip->sample_rate, rate);
        // the language from the clip's name when it has one, as the reference dump does
        const std::string name = std::filesystem::path(file).stem().string();
        std::string code = name.substr(0, name.find('_'));
        if (code == "cmn")
            code = "zh";
        const auto prompt = state.prompt(std::ranges::contains(state.config.languages, code) ? code : language,
            cohear::transcript_mode::verbatim);
        if (!prompt)
        {
            std::fprintf(stderr, "%s\n", prompt.error().message.c_str());
            return 1;
        }
        // chunks longer than max_clip are not benchmarked here: the clips fit one chunk
        (void)run_once(state, clip->samples, *prompt);
        std::vector<double> f, e, d, total;
        int tokens = 0;
        for (int r = 0; r < reps; ++r)
        {
            const timing t = run_once(state, clip->samples, *prompt);
            f.push_back(t.features);
            e.push_back(t.encoder);
            d.push_back(t.decoder);
            total.push_back(t.features + t.encoder + t.decoder);
            tokens = t.tokens;
        }
        const double audio_seconds = static_cast<double>(clip->samples.size()) / rate;
#ifdef COHEAR_PROFILE
        // the warm-up run is included: per run, roughly
        ::cohear::profile::report(1.0 / (reps + 1));
#endif
        const double t = median(total);
        audio_total += audio_seconds;
        time_total += t;
        std::printf("%-32s %6.1fs %7d %8.1fms %8.1fms %8.1fms %7.3fs %6.1fx\n", name.substr(0, 32).c_str(), audio_seconds,
            tokens, 1e3 * median(f), 1e3 * median(e), 1e3 * median(d), t, audio_seconds / t);
    }
    std::printf("total: %.1f s of audio in %.2f s, %.1fx real time; peak memory %.0f MB\n", audio_total, time_total,
        audio_total / time_total, peak_memory_mb());
    if (state.engine->device_memory_peak() > 0)
    {
        std::printf("gpu memory: peak %.0f MB\n",
            static_cast<double>(state.engine->device_memory_peak()) / (1024.0 * 1024.0));
    }
    if (state.engine->failed())
    {
        std::fprintf(stderr, "%s\n", state.engine->error().c_str());
        return 1;
    }
    return 0;
}
