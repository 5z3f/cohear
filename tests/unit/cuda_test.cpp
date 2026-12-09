#include "cpu/gemm.h"
#include "cpu/ops.h"
#include "cuda/cuda.h"
#include "model/cuda_upload.h"
#include "util/thread_pool.h"

#include <doctest.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

// every CUDA kernel against its CPU counterpart: the elementwise ones bit for bit, the sums (linear layers,
// attention, norms) to float32 rounding, as they add the same products in another order
namespace
{
    namespace cuda = cohear::cuda;

    std::vector<float> random_values(std::size_t count, unsigned seed, float scale = 1.0f)
    {
        std::mt19937 engine(seed);
        std::normal_distribution<float> normal(0.0f, scale);
        std::vector<float> out(count);
        for (float &v : out)
            v = normal(engine);
        return out;
    }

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

    bool have_gpu()
    {
        static const bool ok = cuda::init();
        return ok;
    }

    cuda::buffer device(const std::vector<float> &values)
    {
        bool ok = true;
        cuda::buffer out = cohear::to_device(values, ok);
        REQUIRE(ok);
        return out;
    }

    std::vector<float> host(const cuda::buffer &b, std::size_t count)
    {
        std::vector<float> out(count);
        REQUIRE(cuda::download(out.data(), b.as<float>(), count * sizeof(float)));
        return out;
    }
}

TEST_SUITE("cohear.cuda")
{
    TEST_CASE("linear layers match the CPU in bfloat16 and int8, tiled and by rows")
    {
        if (!have_gpu())
        {
            MESSAGE("no CUDA device: " << cuda::error());
            return;
        }
        cohear::thread_pool pool(4);
        // k a multiple of 32 (int8 groups); n and m off the tile sizes; k = 100 takes the unaligned kernel (bfloat16)
        const int shapes[][3] = {{1, 37, 320}, {3, 64, 768}, {8, 100, 64}, {9, 37, 320}, {50, 130, 512}, {97, 768, 768},
            {300, 200, 2304}, {5, 33, 100}};
        for (const bool int8 : {false, true})
        {
            for (const auto &[m, n, k] : shapes)
            {
                if (int8 && k % 32 != 0)
                    continue;
                CAPTURE(int8);
                CAPTURE(m);
                CAPTURE(n);
                CAPTURE(k);
                cohear::packed_matrix w =
                    cohear::packed_matrix::from_f32(random_values(static_cast<std::size_t>(n) * k, 1), k);
                w.set_bias(random_values(static_cast<std::size_t>(n), 2));
                if (int8)
                    w = w.quantized();
                bool ok = true;
                std::string error;
                const cuda::matrix gw = cohear::to_device(w, ok, error);
                REQUIRE(ok);
                const std::vector<float> a = random_values(static_cast<std::size_t>(m) * k, 3);
                const std::vector<float> start = random_values(static_cast<std::size_t>(m) * n, 4);
                const cuda::buffer ga = device(a);

                // C = A Wᵀ + b, then the fused residual C = 0.5 (A Wᵀ + b) + C
                for (const auto &[alpha, beta] : {std::pair{1.0f, 0.0f}, std::pair{0.5f, 1.0f}})
                {
                    std::vector<float> expected = start;
                    cohear::linear(pool, a.data(), m, k, w, expected.data(), n, {.alpha = alpha, .beta = beta});
                    cuda::buffer tiled = device(start);
                    cuda::linear(ga.as<float>(), m, k, gw, tiled.as<float>(), n, alpha, beta);
                    CHECK(relative_error(host(tiled, expected.size()), expected) < 1e-5);
                    if (k % 8 == 0)
                    {
                        cuda::buffer rows = device(start);
                        cuda::linear_rows(ga.as<float>(), m, k, gw, rows.as<float>(), n, alpha, beta);
                        CHECK(relative_error(host(rows, expected.size()), expected) < 1e-5);
                    }
                }
            }
        }
        CHECK(cuda::synchronize());
    }

    TEST_CASE("linear_rows gives a row the same bits alone as in a batch")
    {
        if (!have_gpu())
            return;
        const int m = 21;
        const int n = 300;
        const int k = 1024;
        bool ok = true;
        std::string error;
        const cuda::matrix gw = cohear::to_device(
            cohear::packed_matrix::from_f32(random_values(static_cast<std::size_t>(n) * k, 5), k), ok, error);
        REQUIRE(ok);
        const std::vector<float> a = random_values(static_cast<std::size_t>(m) * k, 6);
        const cuda::buffer ga = device(a);
        cuda::buffer batch;
        REQUIRE(batch.reserve(static_cast<std::size_t>(m) * n * sizeof(float)));
        cuda::linear_rows(ga.as<float>(), m, k, gw, batch.as<float>(), n);
        const std::vector<float> together = host(batch, static_cast<std::size_t>(m) * n);
        for (int r = 0; r < m; ++r)
        {
            cuda::buffer one;
            REQUIRE(one.reserve(static_cast<std::size_t>(n) * sizeof(float)));
            cuda::linear_rows(ga.as<float>() + static_cast<std::size_t>(r) * k, 1, k, gw, one.as<float>(), n);
            const std::vector<float> alone = host(one, static_cast<std::size_t>(n));
            for (int j = 0; j < n; ++j)
                REQUIRE(alone[static_cast<std::size_t>(j)] == together[static_cast<std::size_t>(r) * n + j]);
        }
    }

    TEST_CASE("the elementwise kernels give the CPU's bits")
    {
        if (!have_gpu())
            return;
        cohear::thread_pool pool(4);
        const int rows = 13;
        const int dim = 384;
        const std::vector<float> in = random_values(static_cast<std::size_t>(rows) * 2 * dim, 7, 4.0f);
        const cuda::buffer gin = device(in);
        cuda::buffer gout;
        REQUIRE(gout.reserve(static_cast<std::size_t>(rows) * dim * sizeof(float)));

        std::vector<float> expected(static_cast<std::size_t>(rows) * dim);
        cohear::swiglu(pool, in.data(), rows, dim, 2 * dim, expected.data(), dim);
        cuda::swiglu(gin.as<float>(), rows, dim, 2 * dim, gout.as<float>(), dim);
        CHECK(host(gout, expected.size()) == expected);

        cohear::glu(pool, in.data(), rows, dim, 2 * dim, expected.data(), dim);
        cuda::glu(gin.as<float>(), rows, dim, 2 * dim, gout.as<float>(), dim);
        CHECK(host(gout, expected.size()) == expected);

        std::vector<float> s = in;
        cohear::silu_inplace(s.data(), s.size());
        cuda::buffer gs = device(in);
        cuda::silu(gs.as<float>(), in.size());
        CHECK(host(gs, s.size()) == s);

        // rotary embedding of 3 heads of 64 per row, rows at positions 5, 6, ...
        cohear::rope_table table;
        table.build(64, 64, 10000.0);
        bool ok = true;
        const cuda::buffer cos = cohear::to_device(table.cos, ok);
        const cuda::buffer sin = cohear::to_device(table.sin, ok);
        REQUIRE(ok);
        std::vector<float> r = random_values(static_cast<std::size_t>(rows) * 200, 8);
        cuda::buffer gr = device(r);
        cohear::apply_rope(r.data(), rows, 200, 3, 64, table, 5);
        cuda::rope(gr.as<float>(), rows, 200, 3, 64, cos.as<float>(), sin.as<float>(), 5, rows);
        CHECK(host(gr, r.size()) == r);
    }

    TEST_CASE("rms norms match the CPU")
    {
        if (!have_gpu())
            return;
        cohear::thread_pool pool(4);
        const int rows = 11;
        const int dim = 768;
        const std::vector<float> x = random_values(static_cast<std::size_t>(rows) * dim, 9, 3.0f);
        const std::vector<float> weight = random_values(dim, 10);
        const cuda::buffer gx = device(x);
        const cuda::buffer gw = device(weight);
        cuda::buffer gy;
        REQUIRE(gy.reserve(x.size() * sizeof(float)));
        std::vector<float> y(x.size());
        cohear::rms_norm(pool, x.data(), rows, dim, dim, weight.data(), 1e-6f, y.data(), dim);
        cuda::rms_norm(gx.as<float>(), rows, dim, dim, gw.as<float>(), 1e-6f, gy.as<float>(), dim);
        CHECK(relative_error(host(gy, y.size()), y) < 1e-6);

        std::vector<float> heads = x;
        cuda::buffer gh = device(x);
        cohear::rms_norm_heads(pool, heads.data(), rows, dim, 8, 96, weight.data(), 1e-6f);
        cuda::rms_norm_heads(gh.as<float>(), rows, dim, 8, 96, gw.as<float>(), 1e-6f);
        CHECK(relative_error(host(gh, heads.size()), heads) < 1e-6);
    }

    TEST_CASE("attention matches the CPU, full, causal and grouped")
    {
        if (!have_gpu())
            return;
        cohear::thread_pool pool(4);
        struct shape
        {
            int q_rows, kv_rows, heads, kv_heads, head_dim, causal_offset;
        };
        const shape shapes[] = {{37, 37, 8, 8, 96, -1}, {1, 300, 8, 8, 128, -1}, {9, 9, 8, 4, 128, 0},
            {1, 41, 8, 4, 128, 40}, {3, 437, 8, 8, 96, -1}, {321, 321, 8, 8, 96, -1}, {450, 450, 8, 8, 128, -1}, {333, 333, 8, 8, 160, -1}};
        for (const shape &s : shapes)
        {
            CAPTURE(s.q_rows);
            CAPTURE(s.kv_rows);
            CAPTURE(s.kv_heads);
            CAPTURE(s.causal_offset);
            const int q_width = s.heads * s.head_dim;
            const int kv_width = s.kv_heads * s.head_dim;
            const std::vector<float> q = random_values(static_cast<std::size_t>(s.q_rows) * q_width, 11);
            const std::vector<float> k = random_values(static_cast<std::size_t>(s.kv_rows) * kv_width, 12);
            const std::vector<float> v = random_values(static_cast<std::size_t>(s.kv_rows) * kv_width, 13);
            std::vector<float> expected(static_cast<std::size_t>(s.q_rows) * q_width);
            cohear::attention(pool,
                {.q_rows = s.q_rows, .kv_rows = s.kv_rows, .heads = s.heads, .kv_heads = s.kv_heads,
                    .head_dim = s.head_dim, .causal_offset = s.causal_offset},
                q.data(), q_width, k.data(), kv_width, v.data(), kv_width, expected.data(), q_width);
            const cuda::buffer gq = device(q);
            const cuda::buffer gk = device(k);
            const cuda::buffer gv = device(v);
            cuda::buffer gout;
            REQUIRE(gout.reserve(expected.size() * sizeof(float)));
            cuda::attention(gq.as<float>(), q_width, gk.as<float>(), kv_width, gv.as<float>(), kv_width,
                gout.as<float>(), q_width, s.q_rows, s.kv_rows, s.heads, s.kv_heads, s.head_dim, s.causal_offset);
            CHECK(relative_error(host(gout, expected.size()), expected) < 1e-5);
        }
    }

    TEST_CASE("argmax takes the first of equal maxima")
    {
        if (!have_gpu())
            return;
        std::vector<float> x = random_values(3 * 16384, 14);
        x[100] = 50.0f;
        x[9000] = 50.0f;
        x[16384 + 7] = 60.0f;
        x[2 * 16384 + 16383] = 70.0f;
        const cuda::buffer gx = device(x);
        cuda::buffer best;
        REQUIRE(best.reserve(3 * sizeof(std::int32_t)));
        cuda::argmax_rows(gx.as<float>(), 3, 16384, best.as<std::int32_t>());
        std::int32_t got[3] = {};
        REQUIRE(cuda::download(got, best.as<void>(), sizeof got));
        CHECK(got[0] == 100);
        CHECK(got[1] == 7);
        CHECK(got[2] == 16383);
    }
}
