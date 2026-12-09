#include "metrics.h"

#include "util/json.h"

#include <algorithm>

#ifdef _WIN32
// clang-format off
#include <windows.h>
#include <psapi.h>
// clang-format on
#elif defined(__APPLE__)
#include <mach/mach.h>
#else
#include <cstdio>
#include <unistd.h>
#endif

namespace cohear::server
{
    namespace
    {
        [[nodiscard]] double percentile(std::vector<double> values, double p)
        {
            if (values.empty())
                return 0.0;
            std::ranges::sort(values);
            const std::size_t at = static_cast<std::size_t>(p * static_cast<double>(values.size() - 1) + 0.5);
            return values[std::min(at, values.size() - 1)];
        }
    }

    std::size_t process_memory()
    {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS counters{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof counters))
            return counters.WorkingSetSize;
#elif defined(__APPLE__)
        mach_task_basic_info info{};
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) ==
            KERN_SUCCESS)
            return info.resident_size;
#else
        if (std::FILE *f = std::fopen("/proc/self/statm", "r"))
        {
            unsigned long size = 0;
            unsigned long resident = 0;
            const bool read = std::fscanf(f, "%lu %lu", &size, &resident) == 2;
            std::fclose(f);
            if (read)
                return static_cast<std::size_t>(resident) * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
        }
#endif
        return 0;
    }

    metrics::metrics() : started_(std::chrono::steady_clock::now()) {}

    void metrics::transcription(work_kind kind, double audio_seconds, double wait_seconds, double processing_seconds,
        bool ok)
    {
        const std::lock_guard lock(mutex_);
        work &w = work_[static_cast<int>(kind)];
        if (!ok)
        {
            ++w.errors;
            return;
        }
        ++w.count;
        w.audio += audio_seconds;
        const sample s{audio_seconds, wait_seconds, processing_seconds};
        if (w.recent.size() < window)
            w.recent.push_back(s);
        else
            w.recent[w.next] = s;
        w.next = (w.next + 1) % window;
    }

    std::string metrics::json(const gauges &g) const
    {
        const std::size_t memory = process_memory();
        const std::lock_guard lock(mutex_);
        json::writer j;
        j.begin_object();
        j.number("uptime_seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count(), 1);

        // recordings: speed is what matters, since their lengths differ
        {
            const work &w = work_[static_cast<int>(work_kind::file)];
            double audio = 0.0;
            double busy = 0.0;
            for (const sample &s : w.recent)
            {
                audio += s.audio;
                busy += s.processing;
            }
            j.begin_object("files")
                .integer("count", static_cast<long long>(w.count))
                .integer("errors", static_cast<long long>(w.errors))
                .number("audio_seconds", w.audio, 1)
                .number("speed", busy > 0.0 ? audio / busy : 0.0, 1)
                .end_object();
        }

        // live: how long a pass takes, how long it waited behind other work, and how far behind the streams are
        {
            const work &w = work_[static_cast<int>(work_kind::stream)];
            std::vector<double> processing;
            std::vector<double> wait;
            for (const sample &s : w.recent)
            {
                processing.push_back(s.processing);
                wait.push_back(s.wait);
            }
            j.begin_object("live")
                .integer("streams", static_cast<long long>(g.streams))
                .integer("passes", static_cast<long long>(w.count))
                .integer("errors", static_cast<long long>(w.errors))
                .number("pass_p50_seconds", percentile(processing, 0.5), 4)
                .number("pass_p95_seconds", percentile(processing, 0.95), 4)
                .number("wait_p95_seconds", percentile(wait, 0.95), 4)
                .number("max_lag_seconds", g.stream_lag, 2)
                .end_object();
        }

        j.begin_object("memory")
            .integer("process_bytes", static_cast<long long>(memory))
            .integer("gpu_bytes", static_cast<long long>(g.device_memory))
            .end_object();
        j.end_object();
        return j.str();
    }
}
