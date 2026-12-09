#include "util/thread_pool.h"

#include <chrono>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace cohear
{
    namespace
    {
        // how long a worker keeps polling for the next loop before it sleeps
        constexpr auto spin_time = std::chrono::microseconds(200);

        // a hint to the CPU inside spin-wait loops
        inline void pause() noexcept
        {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#elif defined(__aarch64__)
            __asm__ __volatile__("yield");
#elif defined(_M_ARM64)
            __yield();
#endif
        }
    }

    thread_pool::thread_pool(int threads)
    {
        threads = std::max(1, threads);
        workers_.reserve(static_cast<std::size_t>(threads - 1));
        for (int i = 1; i < threads; ++i)
            workers_.emplace_back([this] { worker_loop(); });
    }

    thread_pool::~thread_pool()
    {
        {
            const std::lock_guard lock(mutex_);
            stop_.store(true);
            generation_.fetch_add(1);
        }
        wake_.notify_all();
        for (std::thread &worker : workers_)
            worker.join();
    }

    void thread_pool::drain(const std::function<void(std::int64_t)> &task, std::int64_t count)
    {
        std::int64_t done = 0;
        while (true)
        {
            const std::int64_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count)
                break;
            task(i);
            ++done;
        }
        if (done > 0)
            finished_.fetch_add(done, std::memory_order_acq_rel);
    }

    void thread_pool::worker_loop()
    {
        std::uint64_t seen = 0;
        while (true)
        {
            // poll for a new loop, then sleep until one comes
            const auto spin_until = std::chrono::steady_clock::now() + spin_time;
            while (generation_.load(std::memory_order_acquire) == seen && std::chrono::steady_clock::now() < spin_until)
                pause();
            if (generation_.load(std::memory_order_acquire) == seen)
            {
                std::unique_lock lock(mutex_);
                sleepers_.fetch_add(1);
                wake_.wait(lock, [&] { return generation_.load() != seen; });
                sleepers_.fetch_sub(1);
            }
            if (stop_.load())
                return;

            // join under the lock: either the loop is still on offer and active_ makes run() wait for this thread,
            // or run() already withdrew it
            const std::function<void(std::int64_t)> *task = nullptr;
            std::int64_t count = 0;
            {
                const std::lock_guard lock(mutex_);
                seen = generation_.load(std::memory_order_relaxed);
                task = task_;
                count = count_;
                if (task != nullptr)
                    active_.fetch_add(1, std::memory_order_relaxed);
            }
            if (task == nullptr)
                continue;
            drain(*task, count);
            active_.fetch_sub(1, std::memory_order_release);
        }
    }

    void thread_pool::run(std::int64_t count, const std::function<void(std::int64_t)> &task)
    {
        if (count <= 0)
            return;
        if (workers_.empty() || count == 1)
        {
            for (std::int64_t i = 0; i < count; ++i)
                task(i);
            return;
        }
        {
            const std::lock_guard lock(mutex_);
            task_ = &task;
            count_ = count;
            next_.store(0, std::memory_order_relaxed);
            finished_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_release);
        }
        if (sleepers_.load() > 0)
            wake_.notify_all();

        drain(task, count);
        while (finished_.load(std::memory_order_acquire) < count)
            pause();
        // withdraw the loop, then wait for workers that joined it to leave drain()
        {
            const std::lock_guard lock(mutex_);
            task_ = nullptr;
        }
        while (active_.load(std::memory_order_acquire) != 0)
            pause();
    }

    int thread_pool::default_threads()
    {
#ifdef _WIN32
        DWORD length = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
        if (length > 0)
        {
            std::vector<std::uint8_t> buffer(length);
            auto *info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer.data());
            if (GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length))
            {
                int cores = 0;
                for (DWORD offset = 0; offset < length; ++cores)
                    offset += reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer.data() + offset)->Size;
                if (cores > 0)
                    return cores;
            }
        }
#elif defined(__APPLE__)
        // the performance cores only: the efficiency cores would hold every parallel loop back
        for (const char *name : {"hw.perflevel0.physicalcpu", "hw.physicalcpu"})
        {
            int cores = 0;
            std::size_t size = sizeof cores;
            if (sysctlbyname(name, &cores, &size, nullptr, 0) == 0 && cores > 0)
                return cores;
        }
#endif
        const unsigned logical = std::thread::hardware_concurrency();
        return logical == 0 ? 1 : static_cast<int>(logical);
    }
}
