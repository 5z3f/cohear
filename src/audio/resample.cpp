#include "audio/resample.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>

namespace cohear
{
    namespace
    {
        constexpr int zero_crossings = 32;
        constexpr double kaiser_beta = 9.0;
        // the cutoff sits this far inside the lower Nyquist frequency, so the transition band stays out of it
        constexpr double cutoff_margin = 0.97;

        // zeroth-order modified Bessel function of the first kind
        [[nodiscard]] double bessel_i0(double x) noexcept
        {
            double sum = 1.0;
            double term = 1.0;
            const double half = x / 2.0;
            for (int k = 1; k < 64 && term >= sum * 1e-17; ++k)
            {
                term *= (half / k) * (half / k);
                sum += term;
            }
            return sum;
        }
    }

    std::vector<float> resample(std::span<const float> input, int from_rate, int to_rate)
    {
        if (from_rate <= 0 || to_rate <= 0 || from_rate == to_rate || input.empty())
            return {input.begin(), input.end()};
        const int divisor = std::gcd(from_rate, to_rate);
        const std::int64_t up = to_rate / divisor;
        const std::int64_t down = from_rate / divisor;

        // cutoff as a fraction of the input Nyquist frequency
        const double cutoff = cutoff_margin * std::min(1.0, static_cast<double>(up) / static_cast<double>(down));
        const auto half_taps = static_cast<std::int64_t>(std::ceil(zero_crossings / cutoff));
        const std::int64_t taps = 2 * half_taps;
        const double i0_beta = bessel_i0(kaiser_beta);

        // phase p (output at input position base + p/up), tap j reads input base - half_taps + 1 + j
        std::vector<float> table(static_cast<std::size_t>(up * taps));
        for (std::int64_t p = 0; p < up; ++p)
        {
            const double fraction = static_cast<double>(p) / static_cast<double>(up);
            float *row = table.data() + p * taps;
            double gain = 0.0;
            for (std::int64_t j = 0; j < taps; ++j)
            {
                const double x = static_cast<double>(j - half_taps + 1) - fraction;
                const double t = x / static_cast<double>(half_taps);
                const double window = std::abs(t) >= 1.0 ? 0.0 : bessel_i0(kaiser_beta * std::sqrt(1.0 - t * t)) / i0_beta;
                const double arg = std::numbers::pi * cutoff * x;
                const double h = cutoff * (arg == 0.0 ? 1.0 : std::sin(arg) / arg) * window;
                row[j] = static_cast<float>(h);
                gain += h;
            }
            // unity gain at DC for every phase
            for (std::int64_t j = 0; j < taps; ++j)
                row[j] = static_cast<float>(row[j] / gain);
        }

        const auto in_length = static_cast<std::int64_t>(input.size());
        const std::int64_t out_length = (in_length * up + down - 1) / down;
        std::vector<float> output(static_cast<std::size_t>(out_length));
        for (std::int64_t n = 0; n < out_length; ++n)
        {
            const std::int64_t position = n * down;
            const std::int64_t first = position / up - half_taps + 1;
            const float *h = table.data() + (position % up) * taps;
            const std::int64_t j0 = std::max<std::int64_t>(0, -first);
            const std::int64_t j1 = std::min(taps, in_length - first);
            double acc = 0.0;
            for (std::int64_t j = j0; j < j1; ++j)
                acc += static_cast<double>(h[j]) * input[static_cast<std::size_t>(first + j)];
            output[static_cast<std::size_t>(n)] = static_cast<float>(acc);
        }
        return output;
    }
}
