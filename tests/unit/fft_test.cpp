#include "audio/fft.h"
#include "audio/resample.h"

#include <doctest.h>

#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

TEST_SUITE("cohear.audio")
{
    TEST_CASE("the FFT matches a direct DFT")
    {
        const int n = 64;
        std::vector<std::complex<double>> data(n);
        for (int i = 0; i < n; ++i)
            data[static_cast<std::size_t>(i)] = {std::sin(0.3 * i) + 0.1 * i, std::cos(1.7 * i)};
        const std::vector<std::complex<double>> input = data;
        cohear::fft(n).forward(data);
        for (int k = 0; k < n; ++k)
        {
            std::complex<double> expected;
            for (int t = 0; t < n; ++t)
                expected += input[static_cast<std::size_t>(t)] * std::polar(1.0, -2.0 * std::numbers::pi * k * t / n);
            CHECK(std::abs(data[static_cast<std::size_t>(k)] - expected) < 1e-9);
        }
    }

    TEST_CASE("resampling keeps a tone below the new Nyquist frequency and its length")
    {
        const int from = 44100;
        const int to = 16000;
        std::vector<float> tone(static_cast<std::size_t>(from));
        for (std::size_t i = 0; i < tone.size(); ++i)
            tone[i] = static_cast<float>(0.5 * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(i) / from));
        const std::vector<float> out = cohear::resample(tone, from, to);
        CHECK(out.size() == 16000);
        // away from the edges every sample is the 1 kHz tone at the new rate
        double worst = 0.0;
        for (std::size_t i = 200; i < out.size() - 200; ++i)
        {
            const double expected = 0.5 * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(i) / to);
            worst = std::max(worst, std::abs(out[i] - expected));
        }
        CHECK(worst < 1e-3);
    }
}
