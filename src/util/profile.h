#pragma once

// time per step of the forward passes, compiled in only with COHEAR_PROFILE defined (cmake
// -DCOHEAR_PROFILE=ON). COHEAR_LAP("name") charges the time since the previous lap on this thread to "name";
// profile::report() prints the totals
#ifdef COHEAR_PROFILE

#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace cohear::profile
{
    struct totals
    {
        std::mutex mutex;
        std::map<std::string, std::pair<double, long>> entries;
    };

    inline totals &state()
    {
        static totals t;
        return t;
    }

    inline std::chrono::steady_clock::time_point &last()
    {
        thread_local std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
        return t;
    }

    inline void start()
    {
        last() = std::chrono::steady_clock::now();
    }

    inline void lap(const char *name)
    {
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - last()).count();
        last() = now;
        totals &t = state();
        const std::lock_guard lock(t.mutex);
        auto &[sum, count] = t.entries[name];
        sum += seconds;
        ++count;
    }

    inline void report(double scale = 1.0)
    {
        totals &t = state();
        const std::lock_guard lock(t.mutex);
        std::vector<std::pair<double, std::string>> sorted;
        double all = 0.0;
        for (const auto &[name, entry] : t.entries)
        {
            sorted.emplace_back(entry.first, name);
            all += entry.first;
        }
        std::ranges::sort(sorted, std::greater{});
        for (const auto &[seconds, name] : sorted)
            std::printf("  %-28s %8.1f ms %5.1f%%\n", name.c_str(), 1e3 * seconds * scale, 100.0 * seconds / all);
        t.entries.clear();
    }
}

#define COHEAR_LAP_START() ::cohear::profile::start()
#define COHEAR_LAP(name) ::cohear::profile::lap(name)

#else

#define COHEAR_LAP_START() ((void)0)
#define COHEAR_LAP(name) ((void)0)

#endif
