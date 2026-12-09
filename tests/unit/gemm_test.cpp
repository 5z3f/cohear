#include "cpu/gemm.h"
#include "util/thread_pool.h"

#include <doctest.h>

#include <cmath>
#include <random>
#include <vector>

namespace
{
    std::vector<float> random_values(std::size_t count, unsigned seed)
    {
        std::mt19937 engine(seed);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<float> out(count);
        for (float &v : out)
            v = normal(engine);
        return out;
    }

    // largest difference relative to the largest reference value
    double relative_error(const std::vector<float> &got, const std::vector<float> &expected)
    {
        double worst = 0.0;
        double scale = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            worst = std::max(worst, static_cast<double>(std::abs(got[i] - expected[i])));
            scale = std::max(scale, static_cast<double>(std::abs(expected[i])));
        }
        return worst / scale;
    }
}

TEST_SUITE("cohear.gemm")
{
    TEST_CASE("the streamed and blocked kernels match the reference at every shape")
    {
        cohear::thread_pool pool(4);
        // n not a multiple of 16 and k not a multiple of the 256 block exercise the edges
        const int shapes[][3] = {{1, 37, 300}, {3, 64, 768}, {8, 100, 40}, {9, 37, 300}, {50, 130, 520}, {97, 768, 768}};
        for (const auto &[m, n, k] : shapes)
        {
            CAPTURE(m);
            CAPTURE(n);
            CAPTURE(k);
            const std::vector<float> w = random_values(static_cast<std::size_t>(n) * k, 1);
            cohear::packed_matrix packed = cohear::packed_matrix::from_f32(w, k);
            packed.set_bias(random_values(static_cast<std::size_t>(n), 2));
            const std::vector<float> a = random_values(static_cast<std::size_t>(m) * k, 3);
            const std::vector<float> start = random_values(static_cast<std::size_t>(m) * n, 4);

            std::vector<float> got = start;
            std::vector<float> expected = start;
            cohear::linear(pool, a.data(), m, k, packed, got.data(), n);
            cohear::linear_reference(a.data(), m, k, packed, expected.data(), n);
            CHECK(relative_error(got, expected) < 1e-5);

            // the fused residual: C = 0.5 * (A W^T + b) + C
            got = start;
            expected = start;
            cohear::linear(pool, a.data(), m, k, packed, got.data(), n, {.alpha = 0.5f, .beta = 1.0f});
            cohear::linear_reference(a.data(), m, k, packed, expected.data(), n, {.alpha = 0.5f, .beta = 1.0f});
            CHECK(relative_error(got, expected) < 1e-5);
        }
    }

    TEST_CASE("int8 weights: both kernels match the reference over the dequantized values")
    {
        cohear::thread_pool pool(4);
        const int shapes[][3] = {{1, 37, 300}, {4, 64, 768}, {9, 37, 300}, {97, 768, 768}};
        for (const auto &[m, n, k] : shapes)
        {
            CAPTURE(m);
            CAPTURE(n);
            CAPTURE(k);
            const std::vector<float> w = random_values(static_cast<std::size_t>(n) * k, 1);
            cohear::packed_matrix full = cohear::packed_matrix::from_f32(w, k);
            full.set_bias(random_values(static_cast<std::size_t>(n), 2));
            const cohear::packed_matrix packed = full.quantized();
            CHECK(packed.format() == cohear::weight_format::int8);
            CHECK(packed.bytes() < full.bytes() * 3 / 5);
            const std::vector<float> a = random_values(static_cast<std::size_t>(m) * k, 3);

            std::vector<float> got(static_cast<std::size_t>(m) * n);
            std::vector<float> expected(got.size());
            std::vector<float> exact(got.size());
            cohear::linear(pool, a.data(), m, k, packed, got.data(), n);
            cohear::linear_reference(a.data(), m, k, packed, expected.data(), n);
            cohear::linear_reference(a.data(), m, k, full, exact.data(), n);
            CHECK(relative_error(got, expected) < 1e-5);
            // and close to the unquantized product: 8 bits per value is about 0.4% per weight
            CHECK(relative_error(got, exact) < 2e-2);
        }
    }

    TEST_CASE("stacked parts keep their rows in order")
    {
        const std::vector<std::uint16_t> first = {0x3F80, 0x4000};  // 1, 2
        const std::vector<std::uint16_t> second = {0x4040, 0x4080}; // 3, 4
        const std::span<const std::uint16_t> parts[] = {first, second};
        const cohear::packed_matrix w = cohear::packed_matrix::from_bf16(parts, 1);
        REQUIRE(w.n() == 4);
        CHECK(w.at(0, 0) == 1.0f);
        CHECK(w.at(1, 0) == 2.0f);
        CHECK(w.at(2, 0) == 3.0f);
        CHECK(w.at(3, 0) == 4.0f);
    }
}
