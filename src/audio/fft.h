#pragma once

#include <complex>
#include <span>
#include <vector>

namespace cohear
{
    // radix-2 FFT in double precision, for the feature extractor's short-time Fourier transform
    class fft
    {
    public:
        // n must be a power of two of at least 2
        explicit fft(int n);

        [[nodiscard]] int size() const noexcept
        {
            return n_;
        }

        // in-place forward transform of n values, unscaled
        void forward(std::span<std::complex<double>> data) const noexcept;

        // |X[k]|^2 for k in [0, n/2] of n real values; `scratch` is resized to n
        void real_power(std::span<const double> input, std::span<double> power,
            std::vector<std::complex<double>> &scratch) const;

    private:
        int n_;
        std::vector<int> bit_reverse_;
        // e^{-2 pi i k / n} for k < n/2
        std::vector<std::complex<double>> twiddles_;
    };
}
