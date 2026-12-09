#include "cpu/gemm.h"
#include "util/thread_pool.h"
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
int main()
{
    cohear::thread_pool pool(cohear::thread_pool::default_threads());
    const int shapes[][3] = {{321, 4608, 768}, {321, 768, 2304}, {321, 2304, 768}, {321, 1536, 768}, {25700, 256, 256}, {1, 16384, 1024}, {1, 6144, 1024}};
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    for (auto [m, n, k] : shapes)
    {
        std::vector<float> w(static_cast<size_t>(n) * k), a(static_cast<size_t>(m) * k), c(static_cast<size_t>(m) * n);
        for (auto &x : w) x = nd(rng);
        for (auto &x : a) x = nd(rng);
        auto p = cohear::packed_matrix::from_f32(w, k);
        for (int i = 0; i < 3; ++i) cohear::linear(pool, a.data(), m, k, p, c.data(), n);
        int reps = m == 1 ? 200 : 20;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) cohear::linear(pool, a.data(), m, k, p, c.data(), n);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
        std::printf("m=%5d n=%5d k=%5d  %8.3f ms  %7.1f GFLOPS  %6.1f GB/s weights\n", m, n, k, s * 1e3, 2.0 * m * n * k / s / 1e9, 2.0 * n * k / s / 1e9);
    }
}
