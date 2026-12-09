#include "cpu/ops.h"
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

    // attention in double, one query row at a time
    std::vector<float> attention_reference(const cohear::attention_shape &s, const std::vector<float> &q,
        const std::vector<float> &k, const std::vector<float> &v)
    {
        const int d = s.head_dim;
        const int qw = s.heads * d;
        const int kw = s.kv_heads * d;
        std::vector<float> out(static_cast<std::size_t>(s.q_rows) * qw);
        for (int i = 0; i < s.q_rows; ++i)
        {
            for (int h = 0; h < s.heads; ++h)
            {
                const int kvh = h / (s.heads / s.kv_heads);
                const int visible = s.causal_offset < 0 ? s.kv_rows : std::min(s.kv_rows, s.causal_offset + i + 1);
                std::vector<double> p(static_cast<std::size_t>(visible));
                double max = -1e300;
                for (int j = 0; j < visible; ++j)
                {
                    double dot = 0.0;
                    for (int t = 0; t < d; ++t)
                        dot += static_cast<double>(q[static_cast<std::size_t>(i * qw + h * d + t)]) * k[static_cast<std::size_t>(j * kw + kvh * d + t)];
                    p[static_cast<std::size_t>(j)] = dot / std::sqrt(static_cast<double>(d));
                    max = std::max(max, p[static_cast<std::size_t>(j)]);
                }
                double sum = 0.0;
                for (double &x : p)
                    sum += x = std::exp(x - max);
                for (int t = 0; t < d; ++t)
                {
                    double acc = 0.0;
                    for (int j = 0; j < visible; ++j)
                        acc += p[static_cast<std::size_t>(j)] * v[static_cast<std::size_t>(j * kw + kvh * d + t)];
                    out[static_cast<std::size_t>(i * qw + h * d + t)] = static_cast<float>(acc / sum);
                }
            }
        }
        return out;
    }
}

TEST_SUITE("cohear.ops")
{
    TEST_CASE("attention matches a double-precision reference, full, causal and grouped")
    {
        cohear::thread_pool pool(4);
        const cohear::attention_shape shapes[] = {
            {.q_rows = 37, .kv_rows = 37, .heads = 8, .kv_heads = 8, .head_dim = 96},
            {.q_rows = 6, .kv_rows = 6, .heads = 8, .kv_heads = 4, .head_dim = 128, .causal_offset = 0},
            {.q_rows = 1, .kv_rows = 21, .heads = 8, .kv_heads = 4, .head_dim = 128, .causal_offset = 20},
            {.q_rows = 3, .kv_rows = 250, .heads = 8, .kv_heads = 8, .head_dim = 128},
        };
        for (const auto &s : shapes)
        {
            CAPTURE(s.q_rows);
            CAPTURE(s.kv_rows);
            const auto q = random_values(static_cast<std::size_t>(s.q_rows) * s.heads * s.head_dim, 1);
            const auto k = random_values(static_cast<std::size_t>(s.kv_rows) * s.kv_heads * s.head_dim, 2);
            const auto v = random_values(static_cast<std::size_t>(s.kv_rows) * s.kv_heads * s.head_dim, 3);
            std::vector<float> out(q.size());
            const int qw = s.heads * s.head_dim;
            const int kw = s.kv_heads * s.head_dim;
            cohear::attention(pool, s, q.data(), qw, k.data(), kw, v.data(), kw, out.data(), qw);
            const std::vector<float> expected = attention_reference(s, q, k, v);
            double worst = 0.0;
            for (std::size_t i = 0; i < out.size(); ++i)
                worst = std::max(worst, static_cast<double>(std::abs(out[i] - expected[i])));
            CHECK(worst < 2e-5);
        }
    }

    TEST_CASE("swiglu and glu match their formulas")
    {
        cohear::thread_pool pool(2);
        const int dim = 21;
        const auto input = random_values(2 * dim * 3, 5);
        std::vector<float> out(static_cast<std::size_t>(dim) * 3);
        cohear::swiglu(pool, input.data(), 3, dim, 2 * dim, out.data(), dim);
        for (int r = 0; r < 3; ++r)
        {
            for (int i = 0; i < dim; ++i)
            {
                const double g = input[static_cast<std::size_t>(r * 2 * dim + i)];
                const double u = input[static_cast<std::size_t>(r * 2 * dim + dim + i)];
                CHECK(out[static_cast<std::size_t>(r * dim + i)] == doctest::Approx(g / (1.0 + std::exp(-g)) * u).epsilon(1e-5));
            }
        }
        cohear::glu(pool, input.data(), 3, dim, 2 * dim, out.data(), dim);
        for (int r = 0; r < 3; ++r)
        {
            for (int i = 0; i < dim; ++i)
            {
                const double a = input[static_cast<std::size_t>(r * 2 * dim + i)];
                const double b = input[static_cast<std::size_t>(r * 2 * dim + dim + i)];
                CHECK(out[static_cast<std::size_t>(r * dim + i)] == doctest::Approx(a / (1.0 + std::exp(-b))).epsilon(1e-5));
            }
        }
    }

    TEST_CASE("argmax takes the first of equal maxima")
    {
        const float values[] = {1.0f, 3.0f, -2.0f, 3.0f};
        CHECK(cohear::argmax(values, 4) == 1);
    }
}
