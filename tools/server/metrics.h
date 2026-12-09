#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

// how fast the server is, read as JSON at /v1/metrics: speed for recordings, pass time and lag for live streams,
// memory. Percentiles and speed cover the most recent work only, so they follow the model in use
namespace cohear::server
{
    enum class work_kind : std::uint8_t
    {
        // a whole recording (POST /v1/transcriptions)
        file,
        // one pass over a stream's open window
        stream,
    };

    // what the engine knows when metrics are read
    struct gauges
    {
        std::size_t streams = 0;
        // audio a stream has sent that no pass has covered yet, the most of any stream, in seconds
        double stream_lag = 0.0;
        std::size_t device_memory = 0;
    };

    class metrics
    {
    public:
        metrics();

        void transcription(work_kind kind, double audio_seconds, double wait_seconds, double processing_seconds,
            bool ok);

        [[nodiscard]] std::string json(const gauges &g) const;

    private:
        // the most recent operations of a kind
        static constexpr std::size_t window = 200;

        struct sample
        {
            double audio = 0.0;
            double wait = 0.0;
            double processing = 0.0;
        };

        struct work
        {
            std::uint64_t count = 0;
            std::uint64_t errors = 0;
            double audio = 0.0;
            std::vector<sample> recent;
            std::size_t next = 0;
        };

        mutable std::mutex mutex_;
        std::chrono::steady_clock::time_point started_;
        work work_[2];
    };

    // resident memory of this process, in bytes (0 where unknown)
    [[nodiscard]] std::size_t process_memory();
}
