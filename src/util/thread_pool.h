#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cohear
{
    // a fixed set of worker threads that splits loops into tasks; the calling thread takes part, so a pool of n
    // threads starts n - 1 workers.
    //
    // workers spin for a short while after a loop before they sleep: the decoder issues dozens of small loops per
    // token, microseconds apart, and waking a sleeping thread costs more than most of them
    class thread_pool
    {
    public:
        explicit thread_pool(int threads);
        ~thread_pool();

        thread_pool(const thread_pool &) = delete;
        thread_pool &operator=(const thread_pool &) = delete;

        [[nodiscard]] int size() const noexcept
        {
            return static_cast<int>(workers_.size()) + 1;
        }

        // runs task(i) for every i in [0, count) across the pool and returns when all are done; tasks come in order
        // from a shared counter, so uneven ones balance themselves. Not reentrant
        void run(std::int64_t count, const std::function<void(std::int64_t)> &task);

        // runs body(begin, end) over [0, count) in contiguous ranges of at least `grain` items
        template <typename Body>
        void parallel_for(std::int64_t count, std::int64_t grain, Body &&body)
        {
            if (count <= 0)
                return;
            const std::int64_t pieces = std::min<std::int64_t>(size() * 4, (count + grain - 1) / grain);
            if (pieces <= 1)
            {
                body(std::int64_t{0}, count);
                return;
            }
            const std::int64_t step = (count + pieces - 1) / pieces;
            run(pieces, [&](std::int64_t piece) {
                const std::int64_t begin = piece * step;
                const std::int64_t end = std::min(count, begin + step);
                if (begin < end)
                    body(begin, end);
            });
        }

        // physical cores of this machine (logical processors where that is unknown)
        [[nodiscard]] static int default_threads();

    private:
        void worker_loop();
        void drain(const std::function<void(std::int64_t)> &task, std::int64_t count);

        std::vector<std::thread> workers_;
        std::mutex mutex_;
        std::condition_variable wake_;
        // the loop on offer, under mutex_; generation_ changes when a new one is set
        const std::function<void(std::int64_t)> *task_ = nullptr;
        std::int64_t count_ = 0;
        std::atomic<std::uint64_t> generation_{0};
        std::atomic<std::int64_t> next_{0};
        std::atomic<std::int64_t> finished_{0};
        // workers inside drain(): run() returns only once they are out
        std::atomic<int> active_{0};
        std::atomic<int> sleepers_{0};
        std::atomic<bool> stop_{false};
    };
}
