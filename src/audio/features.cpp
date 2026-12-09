#include "audio/features.h"

#include "audio/fft.h"
#include "util/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

namespace cohear
{
    namespace
    {
        constexpr double min_log_hertz = 1000.0;
        constexpr double min_log_mel = 15.0;
        // 2^-24, added before the log
        constexpr float log_zero_guard = 5.9604644775390625e-08f;
        constexpr float normalize_epsilon = 1e-5f;

        // transformers.audio_utils with mel_scale="slaney"
        [[nodiscard]] double hertz_to_mel(double hertz) noexcept
        {
            if (hertz >= min_log_hertz)
                return min_log_mel + std::log(hertz / min_log_hertz) * (27.0 / std::log(6.4));
            return 3.0 * hertz / 200.0;
        }

        [[nodiscard]] double mel_to_hertz(double mel) noexcept
        {
            if (mel >= min_log_mel)
                return min_log_hertz * std::exp(std::log(6.4) / 27.0 * (mel - min_log_mel));
            return 200.0 * mel / 3.0;
        }

        // numpy.linspace, whose last value is exactly `stop`
        [[nodiscard]] std::vector<double> linspace(double start, double stop, int count)
        {
            std::vector<double> out(static_cast<std::size_t>(count));
            const double step = (stop - start) / (count - 1);
            for (int i = 0; i < count; ++i)
                out[static_cast<std::size_t>(i)] = start + i * step;
            out.back() = stop;
            return out;
        }

        // at::uniform_real_distribution<float>(0, 1): the low 24 bits of one 32-bit draw
        [[nodiscard]] float uniform01(std::mt19937 &engine) noexcept
        {
            return static_cast<float>(engine() & ((1u << 24) - 1)) * (1.0f / static_cast<float>(1u << 24));
        }

        // torch's normal_fill_16: uniforms in data[0, 8) and data[8, 16) become 16 normals
        void normal_fill_16(float *data) noexcept
        {
            const auto two_pi = static_cast<float>(2.0 * std::numbers::pi);
            for (int j = 0; j < 8; ++j)
            {
                const float u1 = 1.0f - data[j];
                const float u2 = data[j + 8];
                const float radius = std::sqrt(-2.0f * static_cast<float>(std::log(static_cast<double>(u1))));
                const float theta = two_pi * u2;
                data[j] = radius * static_cast<float>(std::cos(static_cast<double>(theta)));
                data[j + 8] = radius * static_cast<float>(std::sin(static_cast<double>(theta)));
            }
        }
    }

    void torch_randn(std::uint64_t seed, std::span<float> out)
    {
        std::mt19937 engine(static_cast<std::uint32_t>(seed));
        const std::size_t size = out.size();
        // torch takes a scalar path below 16 values; dither that short does not change the features
        if (size < 16)
        {
            std::ranges::fill(out, 0.0f);
            return;
        }
        for (float &value : out)
            value = uniform01(engine);
        for (std::size_t i = 0; i + 16 <= size; i += 16)
            normal_fill_16(out.data() + i);
        if (size % 16 != 0)
        {
            float *tail = out.data() + size - 16;
            for (int i = 0; i < 16; ++i)
                tail[i] = uniform01(engine);
            normal_fill_16(tail);
        }
    }

    feature_extractor::feature_extractor(const feature_config &config) : config_(config)
    {
        const int bins = config.n_fft / 2 + 1;
        const int mels = config.n_mels;

        // mel_filter_bank(num_frequency_bins=bins, num_mel_filters=mels, min_frequency=0, max_frequency=sr/2,
        // norm="slaney", mel_scale="slaney"): float64 math, float32 result
        const std::vector<double> mel_points = linspace(hertz_to_mel(0.0), hertz_to_mel(config.sample_rate / 2.0), mels + 2);
        std::vector<double> filter_freqs(mel_points.size());
        std::ranges::transform(mel_points, filter_freqs.begin(), mel_to_hertz);
        const std::vector<double> fft_freqs = linspace(0.0, static_cast<double>(config.sample_rate / 2), bins);

        filterbank_.assign(static_cast<std::size_t>(bins * mels), 0.0f);
        bands_.resize(static_cast<std::size_t>(mels));
        for (int m = 0; m < mels; ++m)
        {
            const double lower = filter_freqs[static_cast<std::size_t>(m)];
            const double center = filter_freqs[static_cast<std::size_t>(m + 1)];
            const double upper = filter_freqs[static_cast<std::size_t>(m + 2)];
            const double enorm = 2.0 / (upper - lower);
            band &b = bands_[static_cast<std::size_t>(m)];
            b.first = -1;
            for (int k = 0; k < bins; ++k)
            {
                const double f = fft_freqs[static_cast<std::size_t>(k)];
                const double down = -(lower - f) / (center - lower);
                const double up = (upper - f) / (upper - center);
                const auto weight = static_cast<float>(std::max(0.0, std::min(down, up)) * enorm);
                filterbank_[static_cast<std::size_t>(k * mels + m)] = weight;
                if (weight == 0.0f)
                    continue;
                if (b.first < 0)
                    b.first = k;
                b.weights.resize(static_cast<std::size_t>(k - b.first + 1), 0.0f);
                b.weights.back() = weight;
            }
            b.first = std::max(b.first, 0);
        }

        // torch.hann_window(win_length, periodic=False), zero-padded to n_fft and centred as torch.stft does
        window_.assign(static_cast<std::size_t>(config.n_fft), 0.0);
        const int offset = (config.n_fft - config.win_length) / 2;
        for (int i = 0; i < config.win_length; ++i)
        {
            const double phase = 2.0 * std::numbers::pi * i / (config.win_length - 1);
            window_[static_cast<std::size_t>(offset + i)] = 0.5f - 0.5f * static_cast<float>(std::cos(phase));
        }
    }

    features feature_extractor::compute(std::span<const float> samples, bool dither, thread_pool *pool) const
    {
        const int n_fft = config_.n_fft;
        const int hop = config_.hop_length;
        const int bins = n_fft / 2 + 1;
        const int mels = config_.n_mels;
        const auto length = static_cast<std::int64_t>(samples.size());

        // dither, then pre-emphasis against the dithered previous sample, in float32 as the reference does
        std::vector<float> wave(samples.begin(), samples.end());
        if (dither && config_.dither > 0.0f && length > 0)
        {
            std::vector<float> noise(wave.size());
            torch_randn(static_cast<std::uint64_t>(length), noise);
            for (std::size_t i = 0; i < wave.size(); ++i)
                wave[i] += config_.dither * noise[i];
        }
        if (config_.preemphasis != 0.0f)
        {
            for (std::size_t i = wave.size(); i-- > 1;)
                wave[i] = wave[i] - config_.preemphasis * wave[i - 1];
        }

        features out;
        out.n_mels = mels;
        out.frames = static_cast<int>(1 + length / hop);
        out.valid = static_cast<int>(length / hop);
        out.data.assign(static_cast<std::size_t>(out.frames) * static_cast<std::size_t>(mels), 0.0f);

        const fft transform(n_fft);
        const auto frame_range = [&](std::int64_t begin, std::int64_t end) {
            std::vector<double> frame(static_cast<std::size_t>(n_fft));
            std::vector<double> power(static_cast<std::size_t>(bins));
            std::vector<std::complex<double>> scratch;
            for (std::int64_t t = begin; t < end; ++t)
            {
                // centred: frame t starts n_fft/2 samples before t * hop, zero outside the signal
                const std::int64_t start = t * hop - n_fft / 2;
                for (int i = 0; i < n_fft; ++i)
                {
                    const std::int64_t s = start + i;
                    const double x = s >= 0 && s < length ? wave[static_cast<std::size_t>(s)] : 0.0;
                    frame[static_cast<std::size_t>(i)] = x * window_[static_cast<std::size_t>(i)];
                }
                transform.real_power(frame, power, scratch);
                float *row = out.data.data() + t * mels;
                for (int m = 0; m < mels; ++m)
                {
                    const band &b = bands_[static_cast<std::size_t>(m)];
                    double acc = 0.0;
                    for (std::size_t j = 0; j < b.weights.size(); ++j)
                    {
                        // the reference squares a float32 magnitude
                        const auto magnitude = static_cast<float>(std::sqrt(power[static_cast<std::size_t>(b.first) + j]));
                        acc += static_cast<double>(b.weights[j]) * static_cast<double>(magnitude * magnitude);
                    }
                    row[m] = std::log(static_cast<float>(acc) + log_zero_guard);
                }
            }
        };
        if (pool != nullptr)
            pool->parallel_for(out.frames, 64, frame_range);
        else
            frame_range(0, out.frames);

        // normalize each mel band over the valid frames (unbiased variance); the padding frame becomes zero
        const int valid = out.valid;
        for (int m = 0; m < mels; ++m)
        {
            double sum = 0.0;
            for (int t = 0; t < valid; ++t)
                sum += out.data[static_cast<std::size_t>(t * mels + m)];
            const double mean = valid > 0 ? sum / valid : 0.0;
            double squares = 0.0;
            for (int t = 0; t < valid; ++t)
            {
                const double d = out.data[static_cast<std::size_t>(t * mels + m)] - mean;
                squares += d * d;
            }
            const double variance = valid > 1 ? squares / (valid - 1) : 0.0;
            const auto mean_f = static_cast<float>(mean);
            const float denominator = static_cast<float>(std::sqrt(variance)) + normalize_epsilon;
            for (int t = 0; t < out.frames; ++t)
            {
                float &x = out.data[static_cast<std::size_t>(t * mels + m)];
                x = t < valid ? (x - mean_f) / denominator : 0.0f;
            }
        }
        return out;
    }
}
