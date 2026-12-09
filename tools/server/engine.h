#pragma once

#include "metrics.h"

#include <cohear/cohear.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

// the model and everything that runs on it. One worker thread owns the model: it loads and switches models,
// transcribes queued recordings and makes passes over open streams. Stream passes go first, since they are short
// and someone is waiting on each; recordings run in the order they came. HTTP threads only queue work and read state
namespace cohear::server
{
    // an error and the HTTP status that reports it
    struct failure
    {
        int status = 500;
        std::string message;
    };

    template <typename T>
    using outcome = std::expected<T, failure>;

    // a directory under the models directory with config.json, tokenizer.json and model.safetensors
    struct model_entry
    {
        std::string name;
        std::filesystem::path path;
        std::uintmax_t bytes = 0;
    };

    struct load_request
    {
        std::string name;
        cohear::device device = device::cpu;
        cohear::precision precision = precision::bf16;
    };

    enum class model_state : std::uint8_t
    {
        // no model yet, or the last load failed with nothing to fall back to
        empty,
        loading,
        ready,
    };

    [[nodiscard]] const char *state_name(model_state state) noexcept;
    [[nodiscard]] const char *device_name(cohear::device device) noexcept;
    [[nodiscard]] const char *precision_name(cohear::precision precision) noexcept;

    struct engine_status
    {
        model_state state = model_state::empty;
        // the model in use (none while loading)
        std::optional<model_info> model;
        // what is being loaded
        std::optional<load_request> loading;
        // why the last load failed, until the next one succeeds
        std::string load_error;
        std::size_t queue_depth = 0;
        std::size_t streams = 0;
    };

    struct transcription
    {
        cohear::transcript transcript;
        double audio_seconds = 0.0;
        double wait_seconds = 0.0;
        double processing_seconds = 0.0;
        std::string model;
        cohear::device device = device::cpu;
        cohear::precision precision = precision::bf16;
    };

    struct stream_options
    {
        std::string language;
        transcript_mode mode = transcript_mode::verbatim;
        // of the samples the client sends; anything else than 16000 is resampled
        int sample_rate = cohear::sample_rate;
    };

    // a stream's transcript so far: final text, then the open window's agreed words, then its newest words
    struct stream_view
    {
        std::string id;
        std::string final_text;
        std::string stable;
        std::string tentative;
        // final, stable and tentative joined
        std::string text;
        // ended and fully transcribed
        bool done = false;
        // the stream was ended by the server (a model switch, an error); see error
        bool closed = false;
        std::string error;
        double received_seconds = 0.0;
        // received audio no pass has covered yet
        double lag_seconds = 0.0;
        int passes = 0;
        double last_pass_seconds = 0.0;
    };

    struct engine_options
    {
        std::filesystem::path models_dir = "models";
        int threads = 0;
        // open streams at most; one that gets nothing for idle_timeout is dropped
        std::size_t max_streams = 16;
        std::chrono::seconds idle_timeout{60};
    };

    class engine
    {
    public:
        engine(engine_options options, metrics &m);
        ~engine();
        engine(const engine &) = delete;
        engine &operator=(const engine &) = delete;

        [[nodiscard]] std::vector<model_entry> models() const;
        // starts loading in the background: the model in use stays until the work queued before it is done, then
        // makes room for the new one; if the new one fails, the previous one is loaded again. Open streams close
        [[nodiscard]] outcome<void> load(const load_request &request);
        [[nodiscard]] engine_status status() const;
        [[nodiscard]] gauges read_gauges() const;

        // mono samples at 16 kHz; waits for the result
        [[nodiscard]] outcome<transcription> transcribe(std::vector<float> samples, const transcribe_options &options);

        [[nodiscard]] outcome<stream_view> open_stream(const stream_options &options);
        // float samples at the stream's rate; end marks the last of them
        [[nodiscard]] outcome<stream_view> push(const std::string &id, std::span<const float> samples, bool end);
        [[nodiscard]] outcome<stream_view> stream(const std::string &id);
        [[nodiscard]] bool close_stream(const std::string &id);

    private:
        using clock = std::chrono::steady_clock;

        struct job
        {
            std::vector<float> samples;
            transcribe_options options;
            clock::time_point queued;
            bool finished = false;
            outcome<transcription> result = std::unexpected(failure{});
        };

        struct stream_state
        {
            std::string id;
            stream_options options;
            // the open window at the stream's rate; how much of it the last pass looked at, and how much the
            // latest text covers
            std::vector<float> audio;
            std::size_t checked = 0;
            std::size_t transcribed = 0;
            std::size_t received = 0;
            std::string final_text;
            std::string latest;
            std::vector<std::string> latest_units;
            std::string stable;
            std::string tentative;
            bool ended = false;
            bool done = false;
            bool closed = false;
            std::string error;
            // how loud the stream's background and its speech are (RMS of 100 ms frames), 0 until a pass measured them
            double noise_level = 0.0;
            double speech_level = 0.0;
            int passes = 0;
            double last_pass_seconds = 0.0;
            clock::time_point last_activity;
            // since when a pass has been due, for the wait metric
            std::optional<clock::time_point> due;
        };

        void run();
        void run_load(std::unique_lock<std::mutex> &lock);
        void run_job(std::unique_lock<std::mutex> &lock);
        void run_pass(std::unique_lock<std::mutex> &lock, stream_state &s);
        [[nodiscard]] bool has_work(const stream_state &s) const;
        [[nodiscard]] stream_state *next_stream();
        [[nodiscard]] stream_view view(const stream_state &s) const;
        void refresh_info();
        void close_all_streams(const std::string &reason);
        [[nodiscard]] std::optional<model_entry> find_model(const std::string &name) const;

        engine_options options_;
        metrics &metrics_;

        mutable std::mutex mutex_;
        std::condition_variable wake_;
        std::condition_variable finished_;
        // touched by the worker only, outside the lock
        std::unique_ptr<cohear::model> model_;

        model_state state_ = model_state::empty;
        std::optional<model_info> info_;
        std::optional<load_request> current_;
        std::optional<load_request> pending_load_;
        std::string load_error_;
        std::deque<std::shared_ptr<job>> jobs_;
        std::map<std::string, stream_state> streams_;
        std::string last_stream_;
        std::uint64_t stream_counter_ = 0;
        bool stop_ = false;
        std::thread worker_;
    };
}
