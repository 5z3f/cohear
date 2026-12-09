#include "audio/fft.h"

#include <bit>
#include <cmath>
#include <numbers>

namespace cohear
{
    fft::fft(int n) : n_(n)
    {
        const auto size = static_cast<std::size_t>(n);
        const int bits = std::countr_zero(static_cast<unsigned>(n));
        bit_reverse_.resize(size);
        for (int i = 0; i < n; ++i)
        {
            int reversed = 0;
            for (int b = 0; b < bits; ++b)
                reversed |= ((i >> b) & 1) << (bits - 1 - b);
            bit_reverse_[static_cast<std::size_t>(i)] = reversed;
        }
        twiddles_.resize(size / 2);
        for (std::size_t k = 0; k < size / 2; ++k)
        {
            const double angle = -2.0 * std::numbers::pi * static_cast<double>(k) / n;
            twiddles_[k] = {std::cos(angle), std::sin(angle)};
        }
    }

    void fft::forward(std::span<std::complex<double>> data) const noexcept
    {
        const auto n = static_cast<std::size_t>(n_);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto j = static_cast<std::size_t>(bit_reverse_[i]);
            if (i < j)
                std::swap(data[i], data[j]);
        }
        for (std::size_t length = 2; length <= n; length <<= 1)
        {
            const std::size_t half = length / 2;
            const std::size_t stride = n / length;
            for (std::size_t start = 0; start < n; start += length)
            {
                for (std::size_t k = 0; k < half; ++k)
                {
                    const std::complex<double> a = data[start + k];
                    const std::complex<double> b = data[start + k + half] * twiddles_[k * stride];
                    data[start + k] = a + b;
                    data[start + k + half] = a - b;
                }
            }
        }
    }

    void fft::real_power(std::span<const double> input, std::span<double> power,
        std::vector<std::complex<double>> &scratch) const
    {
        const auto n = static_cast<std::size_t>(n_);
        scratch.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            scratch[i] = {input[i], 0.0};
        forward(scratch);
        for (std::size_t k = 0; k <= n / 2; ++k)
            power[k] = std::norm(scratch[k]);
    }
}
