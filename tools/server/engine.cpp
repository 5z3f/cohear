#include "engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <random>
#include <system_error>

namespace cohear::server
{
    namespace
    {
        // stream passes, in samples at 16 kHz
        constexpr std::size_t rate = cohear::sample_rate;
        // the open window is cut at its quietest 100 ms within its last 4 s once it is longer than this: shorter
        // windows mean quicker passes, longer ones more context per cut
        constexpr std::size_t max_window = 15 * rate;
        constexpr std::size_t cut_search = 4 * rate;
        constexpr std::size_t quiet_size = rate / 10;
        // sound to hear before the first pass over a window: the model makes up a "Thank you" for silence
        constexpr std::size_t min_sound = rate;
        // a 100 ms frame is sound when it stands out from the stream's background (12 dB) and is within 20 dB of its
        // speech, and above an absolute floor (digital silence and very quiet hiss stay under it)
        constexpr double sound_rms = 2e-4;
        constexpr double sound_over_noise = 4.0;
        constexpr double sound_under_speech = 0.1;
        // the speaker stopped: this many quiet frames after sound finalize the window, cut this many frames after the
        // last sound
        constexpr std::size_t endpoint_quiet = 8;
        constexpr std::size_t keep_after_sound = 3;
        // the background is the quietest tenth of a window's frames and the speech its loudest tenth; the stream keeps
        // the lowest background and the highest speech, which drift back per second of audio as rooms and voices change
        constexpr double noise_quantile = 0.1;
        constexpr double speech_quantile = 0.9;
        constexpr double noise_rise_per_second = 1.05;
        constexpr double speech_fall_per_second = 0.98;

        // start of the quietest quiet_size samples within [from, to), plus half of them
        [[nodiscard]] std::size_t quiet_point(std::span<const float> audio, std::size_t from, std::size_t to)
        {
            std::size_t best = to;
            double best_energy = 0.0;
            for (std::size_t i = from; i + quiet_size <= to; i += quiet_size / 10)
            {
                double energy = 0.0;
                for (std::size_t j = i; j < i + quiet_size; ++j)
                    energy += static_cast<double>(audio[j]) * audio[j];
                if (best == to || energy < best_energy)
                {
                    best = i;
                    best_energy = energy;
                }
            }
            return best == to ? to : best + quiet_size / 2;
        }

        // the RMS of every whole 100 ms frame
        [[nodiscard]] std::vector<double> frame_levels(std::span<const float> audio)
        {
            std::vector<double> levels(audio.size() / quiet_size);
            for (std::size_t f = 0; f < levels.size(); ++f)
            {
                double energy = 0.0;
                for (std::size_t j = f * quiet_size; j < (f + 1) * quiet_size; ++j)
                    energy += static_cast<double>(audio[j]) * audio[j];
                levels[f] = std::sqrt(energy / static_cast<double>(quiet_size));
            }
            return levels;
        }

        struct loudness
        {
            double noise = 0.0;
            double speech = 0.0;

            // the level above which a frame is sound
            [[nodiscard]] double threshold() const noexcept
            {
                if (noise <= 0.0)
                    return sound_rms;
                // speech that stands out from the background lowers the bar for its quieter parts; without any, only
                // the background counts
                const double over_noise = noise * sound_over_noise;
                const double bar = speech >= over_noise ? std::min(over_noise, speech * sound_under_speech) : over_noise;
                return std::max(sound_rms, bar);
            }
        };

        // what the window says about the stream's loudness, given what was known `seconds` of audio ago. A short window
        // may be speech throughout, so it teaches nothing
        constexpr std::size_t learn_min_frames = 20;

        [[nodiscard]] loudness learn(std::span<const double> levels, loudness known, double seconds)
        {
            if (levels.size() < learn_min_frames)
                return known;
            std::vector<double> sorted(levels.begin(), levels.end());
            std::ranges::sort(sorted);
            const auto at = [&](double q) { return sorted[static_cast<std::size_t>(q * static_cast<double>(sorted.size() - 1))]; };
            loudness out;
            out.noise = known.noise > 0.0 ? std::min(known.noise * std::pow(noise_rise_per_second, seconds), at(noise_quantile))
                                          : at(noise_quantile);
            out.speech = std::max(known.speech * std::pow(speech_fall_per_second, seconds), at(speech_quantile));
            return out;
        }

        // the first frame with sound, or levels.size()
        [[nodiscard]] std::size_t first_sound(std::span<const double> levels, double threshold)
        {
            std::size_t f = 0;
            while (f < levels.size() && levels[f] <= threshold)
                ++f;
            return f;
        }

        // frames of quiet at the end
        [[nodiscard]] std::size_t trailing_quiet(std::span<const double> levels, double threshold)
        {
            std::size_t n = 0;
            while (n < levels.size() && levels[levels.size() - 1 - n] <= threshold)
                ++n;
            return n;
        }

        [[nodiscard]] bool without_spaces(const std::string &language, std::string_view text)
        {
            return language == "zh" || language == "ja" ||
                (language.empty() && !text.empty() && text.find(' ') == std::string_view::npos);
        }

        // words, or UTF-8 characters for text written without spaces
        [[nodiscard]] std::vector<std::string> split_units(std::string_view text, bool characters)
        {
            std::vector<std::string> units;
            std::size_t i = 0;
            while (i < text.size())
            {
                if (characters)
                {
                    const auto lead = static_cast<unsigned char>(text[i]);
                    const std::size_t length = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
                    units.emplace_back(text.substr(i, length));
                    i += length;
                    continue;
                }
                const std::size_t end = std::min(text.find(' ', i), text.size());
                if (end > i)
                    units.emplace_back(text.substr(i, end - i));
                i = end + 1;
            }
            return units;
        }

        // the same word, ignoring case and trailing punctuation: "Congress" and "congress." agree
        [[nodiscard]] bool same_unit(std::string_view a, std::string_view b)
        {
            const auto trim = [](std::string_view w) {
                while (!w.empty() && std::ispunct(static_cast<unsigned char>(w.back())))
                    w.remove_suffix(1);
                return w;
            };
            a = trim(a);
            b = trim(b);
            return a.size() == b.size() && std::ranges::equal(a, b, [](char x, char y) {
                return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
            });
        }

        [[nodiscard]] std::string join_units(std::span<const std::string> units, bool characters)
        {
            std::string out;
            for (const std::string &unit : units)
            {
                if (!out.empty() && !characters)
                    out += ' ';
                out += unit;
            }
            return out;
        }

        void append_text(std::string &to, std::string_view text, const std::string &language)
        {
            if (text.empty())
                return;
            if (!to.empty() && language != "zh" && language != "ja")
                to += ' ';
            to += text;
        }

        [[nodiscard]] double seconds_between(std::chrono::steady_clock::time_point from,
            std::chrono::steady_clock::time_point to)
        {
            return std::chrono::duration<double>(to - from).count();
        }

        void clear_window_text(auto &s)
        {
            s.latest.clear();
            s.latest_units.clear();
            s.stable.clear();
            s.tentative.clear();
            s.transcribed = 0;
            s.checked = 0;
        }
    }

    const char *state_name(model_state state) noexcept
    {
        switch (state)
        {
        case model_state::loading: return "loading";
        case model_state::ready: return "ready";
        default: return "empty";
        }
    }

    const char *device_name(cohear::device device) noexcept
    {
        return device == device::cuda ? "cuda" : "cpu";
    }

    const char *precision_name(cohear::precision precision) noexcept
    {
        return precision == precision::int8 ? "int8" : "bf16";
    }

    engine::engine(engine_options options, metrics &m) : options_(std::move(options)), metrics_(m)
    {
        worker_ = std::thread([this] { run(); });
    }

    engine::~engine()
    {
        {
            const std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        worker_.join();
    }

    std::vector<model_entry> engine::models() const
    {
        std::vector<model_entry> out;
        std::error_code error;
        for (const auto &entry : std::filesystem::directory_iterator(options_.models_dir, error))
        {
            const std::filesystem::path dir = entry.path();
            if (!entry.is_directory(error) || !std::filesystem::exists(dir / "config.json", error) ||
                !std::filesystem::exists(dir / "tokenizer.json", error) ||
                !std::filesystem::exists(dir / "model.safetensors", error))
                continue;
            out.push_back({dir.filename().string(), dir, std::filesystem::file_size(dir / "model.safetensors", error)});
        }
        std::ranges::sort(out, {}, &model_entry::name);
        return out;
    }

    std::optional<model_entry> engine::find_model(const std::string &name) const
    {
        // only names from the scan: no path from a request reaches the file system
        for (model_entry &entry : models())
        {
            if (entry.name == name)
                return std::move(entry);
        }
        return std::nullopt;
    }

    outcome<void> engine::load(const load_request &request)
    {
        if (!find_model(request.name))
            return std::unexpected(failure{404, "no model \"" + request.name + "\" in " + options_.models_dir.string()});
        {
            const std::lock_guard lock(mutex_);
            if (state_ == model_state::loading)
                return std::unexpected(failure{409, "a model is already loading"});
            pending_load_ = request;
            state_ = model_state::loading;
            close_all_streams("the server is switching models");
        }
        wake_.notify_all();
        return {};
    }

    engine_status engine::status() const
    {
        const std::lock_guard lock(mutex_);
        engine_status s;
        s.state = state_;
        if (state_ == model_state::ready)
            s.model = info_;
        if (state_ == model_state::loading)
            s.loading = pending_load_ ? pending_load_ : current_;
        s.load_error = load_error_;
        s.queue_depth = jobs_.size();
        for (const auto &[id, stream] : streams_)
            s.streams += !stream.done && !stream.closed;
        return s;
    }

    gauges engine::read_gauges() const
    {
        const std::lock_guard lock(mutex_);
        gauges g;
        if (info_)
            g.device_memory = info_->device_memory;
        for (const auto &[id, s] : streams_)
        {
            if (s.done || s.closed)
                continue;
            ++g.streams;
            g.stream_lag = std::max(g.stream_lag, view(s).lag_seconds);
        }
        return g;
    }

    outcome<transcription> engine::transcribe(std::vector<float> samples, const transcribe_options &options)
    {
        auto j = std::make_shared<job>();
        j->samples = std::move(samples);
        j->options = options;
        j->queued = clock::now();
        std::unique_lock lock(mutex_);
        if (state_ != model_state::ready)
        {
            return std::unexpected(failure{503,
                state_ == model_state::loading ? "a model is loading; try again when /v1/health says ready"
                                               : "no model is loaded: POST /v1/models/load"});
        }
        jobs_.push_back(j);
        wake_.notify_all();
        finished_.wait(lock, [&] { return j->finished; });
        return std::move(j->result);
    }

    outcome<stream_view> engine::open_stream(const stream_options &options)
    {
        const std::lock_guard lock(mutex_);
        if (state_ != model_state::ready)
            return std::unexpected(failure{503, "no model is ready"});
        std::size_t open = 0;
        for (const auto &[id, s] : streams_)
            open += !s.done && !s.closed;
        if (open >= options_.max_streams)
            return std::unexpected(failure{503, "too many open streams"});
        // the counter keeps ids in the order streams opened; the random part keeps them unguessable
        static std::mt19937_64 random{std::random_device{}()};
        char id[40];
        std::snprintf(id, sizeof id, "%08llx%08llx", static_cast<unsigned long long>(++stream_counter_),
            static_cast<unsigned long long>(random() & 0xffffffffull));
        stream_state &s = streams_[id];
        s.id = id;
        s.options = options;
        s.last_activity = clock::now();
        return view(s);
    }

    outcome<stream_view> engine::push(const std::string &id, std::span<const float> samples, bool end)
    {
        stream_view out;
        {
            const std::lock_guard lock(mutex_);
            const auto it = streams_.find(id);
            if (it == streams_.end())
                return std::unexpected(failure{404, "no stream " + id});
            stream_state &s = it->second;
            s.last_activity = clock::now();
            if (!s.closed && !s.ended)
            {
                s.audio.insert(s.audio.end(), samples.begin(), samples.end());
                s.received += samples.size();
                s.ended = end;
                if (has_work(s) && !s.due)
                    s.due = clock::now();
            }
            out = view(s);
        }
        wake_.notify_all();
        return out;
    }

    outcome<stream_view> engine::stream(const std::string &id)
    {
        const std::lock_guard lock(mutex_);
        const auto it = streams_.find(id);
        if (it == streams_.end())
            return std::unexpected(failure{404, "no stream " + id});
        it->second.last_activity = clock::now();
        return view(it->second);
    }

    bool engine::close_stream(const std::string &id)
    {
        const std::lock_guard lock(mutex_);
        return streams_.erase(id) > 0;
    }

    bool engine::has_work(const stream_state &s) const
    {
        // a pass is due once 0.1 s more has arrived, or as much as the last pass took: a fast device keeps the
        // transcript close behind, a slow one does not queue passes it cannot keep up with
        const double step_seconds = std::max(0.1, s.last_pass_seconds);
        const auto step = static_cast<std::size_t>(step_seconds * static_cast<double>(s.options.sample_rate));
        return !s.done && !s.closed && (s.ended || s.audio.size() >= s.checked + step);
    }

    engine::stream_state *engine::next_stream()
    {
        // round robin: the first stream with work after the one served last
        stream_state *first = nullptr;
        for (auto &[id, s] : streams_)
        {
            if (!has_work(s))
                continue;
            if (id > last_stream_)
                return &s;
            if (first == nullptr)
                first = &s;
        }
        return first;
    }

    stream_view engine::view(const stream_state &s) const
    {
        const double r = s.options.sample_rate;
        stream_view v;
        v.id = s.id;
        v.final_text = s.final_text;
        v.stable = s.stable;
        v.tentative = s.tentative;
        append_text(v.text, s.final_text, s.options.language);
        append_text(v.text, s.stable, s.options.language);
        append_text(v.text, s.tentative, s.options.language);
        v.done = s.done;
        v.closed = s.closed;
        v.error = s.error;
        v.received_seconds = static_cast<double>(s.received) / r;
        v.lag_seconds = s.done || s.closed ? 0.0 : static_cast<double>(s.audio.size() - s.transcribed) / r;
        v.passes = s.passes;
        v.last_pass_seconds = s.last_pass_seconds;
        return v;
    }

    void engine::close_all_streams(const std::string &reason)
    {
        for (auto &[id, s] : streams_)
        {
            if (s.done || s.closed)
                continue;
            s.closed = true;
            s.error = reason;
        }
    }

    void engine::refresh_info()
    {
        if (model_)
            info_ = model_->info();
        else
            info_.reset();
    }

    void engine::run()
    {
        std::unique_lock lock(mutex_);
        while (true)
        {
            wake_.wait_for(lock, std::chrono::seconds(1), [&] {
                return stop_ || next_stream() != nullptr || !jobs_.empty() || pending_load_.has_value();
            });
            if (stop_)
                break;

            const auto now = clock::now();
            std::erase_if(streams_, [&](const auto &entry) {
                return now - entry.second.last_activity > options_.idle_timeout;
            });

            if (stream_state *s = next_stream())
            {
                last_stream_ = s->id;
                run_pass(lock, *s);
            }
            else if (!jobs_.empty())
                run_job(lock);
            else if (pending_load_)
                run_load(lock);
        }
        // whoever still waits gets an answer
        for (const auto &j : jobs_)
        {
            j->result = std::unexpected(failure{503, "the server is stopping"});
            j->finished = true;
        }
        jobs_.clear();
        finished_.notify_all();
    }

    void engine::run_load(std::unique_lock<std::mutex> &lock)
    {
        const load_request request = *pending_load_;
        const std::optional<load_request> previous = current_;
        const std::optional<model_entry> entry = find_model(request.name);
        const std::optional<model_entry> previous_entry = previous ? find_model(previous->name) : std::nullopt;
        info_.reset();
        lock.unlock();

        // the old model goes first: two of them may not fit in memory
        model_.reset();
        const auto load_one = [&](const model_entry &e, const load_request &r) -> std::string {
            auto loaded = cohear::model::load(e.path,
                {.device = r.device, .threads = options_.threads, .precision = r.precision});
            if (!loaded)
                return loaded.error().message;
            model_ = std::move(*loaded);
            return {};
        };
        const auto started = clock::now();
        std::string error = entry ? load_one(*entry, request) : "the model directory is gone";
        const double seconds = seconds_between(started, clock::now());
        std::optional<load_request> now_current;
        if (error.empty())
            now_current = request;
        else
        {
            std::fprintf(stderr, "loading %s failed: %s\n", request.name.c_str(), error.c_str());
            if (previous && previous_entry && load_one(*previous_entry, *previous).empty())
                now_current = previous;
        }

        lock.lock();
        pending_load_.reset();
        current_ = now_current;
        load_error_ = error;
        state_ = model_ ? model_state::ready : model_state::empty;
        refresh_info();
        if (error.empty())
        {
            std::printf("loaded %s (%s, %s) in %.1f s: %s\n", request.name.c_str(), device_name(request.device),
                precision_name(request.precision), seconds, info_ ? info_->backend.c_str() : "");
            std::fflush(stdout);
        }
    }

    void engine::run_job(std::unique_lock<std::mutex> &lock)
    {
        const std::shared_ptr<job> j = jobs_.front();
        jobs_.pop_front();
        const model_info info = info_ ? *info_ : model_info{};
        lock.unlock();

        const auto started = clock::now();
        auto result = model_->transcribe(j->samples, j->options);
        const auto ended = clock::now();
        transcription t;
        t.audio_seconds = static_cast<double>(j->samples.size()) / static_cast<double>(rate);
        t.wait_seconds = seconds_between(j->queued, started);
        t.processing_seconds = seconds_between(started, ended);
        t.model = info.name;
        t.device = info.device;
        t.precision = info.precision;
        metrics_.transcription(work_kind::file, t.audio_seconds, t.wait_seconds, t.processing_seconds,
            result.has_value());

        lock.lock();
        if (result)
        {
            t.transcript = std::move(*result);
            j->result = std::move(t);
        }
        else
            j->result = std::unexpected(failure{500, result.error().message});
        j->finished = true;
        refresh_info();
        finished_.notify_all();
    }

    void engine::run_pass(std::unique_lock<std::mutex> &lock, stream_state &s)
    {
        // the stream ended and the last pass already covers all of it: that is the final text
        if (s.ended && s.transcribed == s.audio.size())
        {
            append_text(s.final_text, s.latest, s.options.language);
            s.audio.clear();
            clear_window_text(s);
            s.done = true;
            return;
        }
        const std::string id = s.id;
        const bool ended = s.ended;
        const stream_options options = s.options;
        const std::vector<float> window = s.audio;
        const loudness known{s.noise_level, s.speech_level};
        const std::size_t checked_before = std::min(s.checked, window.size());
        s.checked = window.size();
        const auto now = clock::now();
        const double wait = s.due ? seconds_between(*s.due, now) : 0.0;
        s.due.reset();
        lock.unlock();

        // passes look at 16 kHz; cuts are mapped back to the stream's rate
        const int in_rate = options.sample_rate;
        const std::vector<float> resampled = in_rate == static_cast<int>(rate)
            ? std::vector<float>{}
            : cohear::resample(window, in_rate, static_cast<int>(rate));
        const std::span<const float> audio = in_rate == static_cast<int>(rate) ? std::span(window) : std::span(resampled);

        // sound is what stands out from the stream's background
        const std::vector<double> levels = frame_levels(audio);
        const loudness heard_as = learn(levels, known, static_cast<double>(window.size() - checked_before) / in_rate);
        const double threshold = heard_as.threshold();
        const std::size_t sound_frame = first_sound(levels, threshold);
        const bool heard = sound_frame < levels.size();
        const std::size_t quiet_frames = trailing_quiet(levels, threshold);

        // a long window, the end of the stream, or the speaker stopping finalizes text; otherwise the whole window is
        // the partial
        std::size_t cut = 0;
        if (audio.size() > max_window)
            cut = quiet_point(audio, audio.size() - cut_search, audio.size());
        else if (ended)
            cut = audio.size();
        else if (heard && quiet_frames >= endpoint_quiet)
            cut = (levels.size() - quiet_frames + keep_after_sound) * quiet_size;
        const std::span<const float> part = audio.first(cut > 0 ? cut : audio.size());
        const std::size_t sound = heard ? sound_frame * quiet_size : part.size();

        // nothing but background, or too little sound yet: no pass. Background counts as covered (it holds no words);
        // the audio stays, in case it is speech after all
        if (cut == 0 && part.size() < sound + min_sound)
        {
            lock.lock();
            const auto it = streams_.find(id);
            if (it == streams_.end())
                return;
            it->second.noise_level = heard_as.noise;
            it->second.speech_level = heard_as.speech;
            if (!heard)
                it->second.transcribed = window.size();
            return;
        }

        std::string text;
        std::string error;
        double processing = 0.0;
        if (sound < part.size())
        {
            const auto started = clock::now();
            auto transcript = model_->transcribe(part, {.language = options.language, .mode = options.mode});
            processing = seconds_between(started, clock::now());
            metrics_.transcription(work_kind::stream, static_cast<double>(part.size()) / static_cast<double>(rate),
                wait, processing, transcript.has_value());
            if (transcript)
                text = std::move(transcript->text);
            else
                error = transcript.error().message;
        }

        lock.lock();
        const auto it = streams_.find(id);
        if (it == streams_.end() || it->second.closed)
            return;
        stream_state &t = it->second;
        ++t.passes;
        t.last_pass_seconds = processing;
        t.noise_level = heard_as.noise;
        t.speech_level = heard_as.speech;
        if (!error.empty())
        {
            t.error = error;
            t.closed = true;
            return;
        }
        if (cut > 0)
        {
            const std::size_t cut_in = cut == audio.size()
                ? window.size()
                : std::min(window.size(), cut * static_cast<std::size_t>(in_rate) / rate);
            append_text(t.final_text, text, options.language);
            t.audio.erase(t.audio.begin(), t.audio.begin() + static_cast<std::ptrdiff_t>(cut_in));
            clear_window_text(t);
            t.done = t.ended && t.audio.empty();
        }
        else
        {
            // agreed: the words this pass shares with the previous one, never the last one
            const bool characters = without_spaces(options.language, text);
            std::vector<std::string> units = split_units(text, characters);
            std::size_t agreed = 0;
            while (agreed + 1 < units.size() && agreed < t.latest_units.size() &&
                same_unit(units[agreed], t.latest_units[agreed]))
                ++agreed;
            t.stable = join_units(std::span(units).first(agreed), characters);
            t.tentative = join_units(std::span(units).subspan(agreed), characters);
            t.latest = std::move(text);
            t.latest_units = std::move(units);
            t.transcribed = window.size();
        }
        if (has_work(t) && !t.due)
            t.due = clock::now();
    }
}
