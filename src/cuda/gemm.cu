#include "cuda/common.cuh"
#include "cuda/cuda.h"

// C = alpha * (A · Wᵀ + bias) + beta * C on the CUDA cores in float32: W widened from bfloat16 (exact) or from int8
// times its group's scale (as the CPU's widen), every product a fused multiply-add into one float accumulator per
// output, over k in order. No split k and no atomics: the same inputs give the same bits on every run
namespace cohear::cuda
{
    namespace
    {
        constexpr int tile_m = 64;
        constexpr int tile_n = 64;
        constexpr int tile_k = 16;
        // 16 x 16 threads, 4 x 4 outputs each
        constexpr int tile_threads = 256;

        template <bool Int8>
        __device__ __forceinline__ float weight_at(const void *w, const float *scales, int k, int groups, int row,
            int col)
        {
            const std::size_t at = static_cast<std::size_t>(row) * k + col;
            if constexpr (Int8)
            {
                const float scale = scales[static_cast<std::size_t>(row) * groups + col / matrix::group];
                return static_cast<float>(static_cast<const std::int8_t *>(w)[at]) * scale;
            }
            else
            {
                return bf16_to_f32(static_cast<const std::uint16_t *>(w)[at]);
            }
        }

        __device__ __forceinline__ void store(float *c, float acc, const float *bias, int col, float alpha, float beta)
        {
            const float v = acc + (bias != nullptr ? bias[col] : 0.0f);
            *c = beta == 0.0f ? alpha * v : alpha * v + beta * *c;
        }

        // the encoder's kernel: 128 x 128 tiles, 8 x 8 outputs per thread (two 4 x 4 quadrants 64 apart, so the
        // shared reads are float4 and conflict free), k in steps of 8 through two shared buffers: the next step's
        // values are loaded into registers while this one is computed. Needs k % 8 == 0, lda % 4 == 0 and A 16-byte
        // aligned; each output is still one fused multiply-add chain over k in order
        constexpr int big_m = 128;
        constexpr int big_n = 128;
        constexpr int big_k = 8;

        template <bool Int8>
        __global__ void __launch_bounds__(256) gemm_big(const float *a, int m, int lda, const void *w,
            const float *scales, int n, int k, const float *bias, float *c, int ldc, float alpha, float beta)
        {
            __shared__ __align__(16) float as[2][big_k][big_m];
            __shared__ __align__(16) float ws[2][big_k][big_n];
            const int tid = static_cast<int>(threadIdx.x);
            const int tx = tid % 16;
            const int ty = tid / 16;
            const int row0 = static_cast<int>(blockIdx.y) * big_m;
            const int col0 = static_cast<int>(blockIdx.x) * big_n;
            const int groups = k / matrix::group;

            // each thread brings 4 consecutive k of one row of A and one row of W per step
            const int load_row = tid / 2;
            const int load_k = (tid % 2) * 4;
            const int ga = row0 + load_row;
            const int gw = col0 + load_row;
            const bool a_in = ga < m;
            const bool w_in = gw < n;
            const float *a_row = a + static_cast<std::size_t>(a_in ? ga : 0) * lda + load_k;

            float a_next[4];
            float w_next[4];
            const auto fetch = [&](int k0) {
                if (a_in)
                {
                    const float4 v = *reinterpret_cast<const float4 *>(a_row + k0);
                    a_next[0] = v.x;
                    a_next[1] = v.y;
                    a_next[2] = v.z;
                    a_next[3] = v.w;
                }
                else
                {
                    a_next[0] = a_next[1] = a_next[2] = a_next[3] = 0.0f;
                }
                if (!w_in)
                {
                    w_next[0] = w_next[1] = w_next[2] = w_next[3] = 0.0f;
                    return;
                }
                const std::size_t at = static_cast<std::size_t>(gw) * k + k0 + load_k;
                if constexpr (Int8)
                {
                    const unsigned word = *reinterpret_cast<const unsigned *>(static_cast<const std::int8_t *>(w) + at);
                    const float scale = scales[static_cast<std::size_t>(gw) * groups + (k0 + load_k) / matrix::group];
                    for (int q = 0; q < 4; ++q)
                        w_next[q] = static_cast<float>(static_cast<std::int8_t>((word >> (8 * q)) & 0xffu)) * scale;
                }
                else
                {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(w) + at);
                    w_next[0] = __uint_as_float(raw.x << 16);
                    w_next[1] = __uint_as_float(raw.x & 0xffff0000u);
                    w_next[2] = __uint_as_float(raw.y << 16);
                    w_next[3] = __uint_as_float(raw.y & 0xffff0000u);
                }
            };
            const auto put = [&](int buffer) {
                for (int q = 0; q < 4; ++q)
                {
                    as[buffer][load_k + q][load_row] = a_next[q];
                    ws[buffer][load_k + q][load_row] = w_next[q];
                }
            };

            float acc[8][8] = {};
            fetch(0);
            put(0);
            __syncthreads();
            int buffer = 0;
            for (int k0 = 0; k0 < k; k0 += big_k)
            {
                const bool more = k0 + big_k < k;
                if (more)
                    fetch(k0 + big_k);
                for (int kk = 0; kk < big_k; ++kk)
                {
                    const float4 a0 = *reinterpret_cast<const float4 *>(&as[buffer][kk][ty * 4]);
                    const float4 a1 = *reinterpret_cast<const float4 *>(&as[buffer][kk][64 + ty * 4]);
                    const float4 w0 = *reinterpret_cast<const float4 *>(&ws[buffer][kk][tx * 4]);
                    const float4 w1 = *reinterpret_cast<const float4 *>(&ws[buffer][kk][64 + tx * 4]);
                    const float ar[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    const float wr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    for (int i = 0; i < 8; ++i)
                    {
                        for (int j = 0; j < 8; ++j)
                            acc[i][j] = fmaf(ar[i], wr[j], acc[i][j]);
                    }
                }
                if (more)
                {
                    put(buffer ^ 1);
                    __syncthreads();
                    buffer ^= 1;
                }
            }

            for (int i = 0; i < 8; ++i)
            {
                const int row = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
                if (row >= m)
                    continue;
                for (int j = 0; j < 8; ++j)
                {
                    const int col = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
                    if (col < n)
                        store(c + static_cast<std::size_t>(row) * ldc + col, acc[i][j], bias, col, alpha, beta);
                }
            }
        }

        template <bool Int8>
        __global__ void __launch_bounds__(tile_threads) gemm_tiled(const float *a, int m, int lda, const void *w,
            const float *scales, int n, int k, const float *bias, float *c, int ldc, float alpha, float beta)
        {
            // k-major tiles, padded so the float4 reads below stay aligned and spread over the banks
            __shared__ __align__(16) float as[tile_k][tile_m + 4];
            __shared__ __align__(16) float ws[tile_k][tile_n + 4];
            const int tid = static_cast<int>(threadIdx.x);
            const int tx = tid % 16;
            const int ty = tid / 16;
            const int row0 = static_cast<int>(blockIdx.y) * tile_m;
            const int col0 = static_cast<int>(blockIdx.x) * tile_n;
            const int groups = k / matrix::group;

            // each thread loads 4 consecutive k of one row of A and of one row of W
            const int load_row = tid / 4;
            const int load_k = (tid % 4) * 4;

            float acc[4][4] = {};
            for (int k0 = 0; k0 < k; k0 += tile_k)
            {
                const int ga = row0 + load_row;
                const int gw = col0 + load_row;
                for (int q = 0; q < 4; ++q)
                {
                    const int gk = k0 + load_k + q;
                    as[load_k + q][load_row] = ga < m && gk < k ? a[static_cast<std::size_t>(ga) * lda + gk] : 0.0f;
                    ws[load_k + q][load_row] = gw < n && gk < k ? weight_at<Int8>(w, scales, k, groups, gw, gk) : 0.0f;
                }
                __syncthreads();
                for (int kk = 0; kk < tile_k; ++kk)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(&as[kk][ty * 4]);
                    const float4 wv = *reinterpret_cast<const float4 *>(&ws[kk][tx * 4]);
                    const float ar[4] = {av.x, av.y, av.z, av.w};
                    const float wr[4] = {wv.x, wv.y, wv.z, wv.w};
                    for (int i = 0; i < 4; ++i)
                    {
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(ar[i], wr[j], acc[i][j]);
                    }
                }
                __syncthreads();
            }

            for (int i = 0; i < 4; ++i)
            {
                const int row = row0 + ty * 4 + i;
                if (row >= m)
                    continue;
                for (int j = 0; j < 4; ++j)
                {
                    const int col = col0 + tx * 4 + j;
                    if (col < n)
                        store(c + static_cast<std::size_t>(row) * ldc + col, acc[i][j], bias, col, alpha, beta);
                }
            }
        }

        // M <= 8 rows (decoding): one warp per output column, its lanes 8 values of k apart, then a fixed-order warp
        // sum. Bound by reading W once, 16 bytes per lane per load. Needs k % 8 == 0 and lda % 4 == 0
        template <int M, bool Int8>
        __global__ void gemm_rows(const float *a, int lda, const void *w, const float *scales, int n, int k,
            const float *bias, float *c, int ldc, float alpha, float beta)
        {
            const int col = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
            const int lane = static_cast<int>(threadIdx.x & 31);
            if (col >= n)
                return;
            const int groups = k / matrix::group;
            float acc[M] = {};
            for (int k0 = lane * 8; k0 < k; k0 += 256)
            {
                float wv[8];
                if constexpr (Int8)
                {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(static_cast<const std::int8_t *>(w) +
                        static_cast<std::size_t>(col) * k + k0);
                    const float scale = scales[static_cast<std::size_t>(col) * groups + k0 / matrix::group];
                    const unsigned words[2] = {raw.x, raw.y};
                    for (int i = 0; i < 8; ++i)
                    {
                        const auto q = static_cast<std::int8_t>((words[i / 4] >> (8 * (i % 4))) & 0xffu);
                        wv[i] = static_cast<float>(q) * scale;
                    }
                }
                else
                {
                    const uint4 raw = *reinterpret_cast<const uint4 *>(static_cast<const std::uint16_t *>(w) +
                        static_cast<std::size_t>(col) * k + k0);
                    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
                    for (int i = 0; i < 4; ++i)
                    {
                        wv[2 * i] = __uint_as_float(words[i] << 16);
                        wv[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
                    }
                }
                for (int r = 0; r < M; ++r)
                {
                    const float *ar = a + static_cast<std::size_t>(r) * lda + k0;
                    const float4 a0 = *reinterpret_cast<const float4 *>(ar);
                    const float4 a1 = *reinterpret_cast<const float4 *>(ar + 4);
                    acc[r] = fmaf(a0.x, wv[0], acc[r]);
                    acc[r] = fmaf(a0.y, wv[1], acc[r]);
                    acc[r] = fmaf(a0.z, wv[2], acc[r]);
                    acc[r] = fmaf(a0.w, wv[3], acc[r]);
                    acc[r] = fmaf(a1.x, wv[4], acc[r]);
                    acc[r] = fmaf(a1.y, wv[5], acc[r]);
                    acc[r] = fmaf(a1.z, wv[6], acc[r]);
                    acc[r] = fmaf(a1.w, wv[7], acc[r]);
                }
            }
            for (int r = 0; r < M; ++r)
            {
                const float total = warp_sum(acc[r]);
                if (lane == 0)
                    store(c + static_cast<std::size_t>(r) * ldc + col, total, bias, col, alpha, beta);
            }
        }

        template <bool Int8>
        void launch_rows(int m, const float *a, int lda, const void *w, const float *scales, int n, int k,
            const float *bias, float *c, int ldc, float alpha, float beta)
        {
            constexpr unsigned threads = 256;
            const unsigned blocks = blocks_for(static_cast<std::size_t>(n) * 32, threads);
            switch (m)
            {
                case 1: gemm_rows<1, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
                case 2: gemm_rows<2, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
                case 3: gemm_rows<3, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
                case 4: gemm_rows<4, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
                case 5: gemm_rows<5, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
                case 6: gemm_rows<6, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
                case 7: gemm_rows<7, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
                default: gemm_rows<8, Int8><<<blocks, threads, 0, stream()>>>(a, lda, w, scales, n, k, bias, c, ldc, alpha, beta); break;
            }
        }
    }

    void linear(const float *a, int m, int lda, const matrix &w, float *c, int ldc, float alpha, float beta)
    {
        if (m <= 0 || w.n <= 0)
            return;
        // 128 x 128 tiles where they still give every multiprocessor two blocks; smaller ones otherwise (the narrow
        // layers of the encoder, n = 768, would leave most of the GPU idle)
        const dim3 big_grid(blocks_for(static_cast<std::size_t>(w.n), big_n), blocks_for(static_cast<std::size_t>(m), big_m));
        const bool fills = big_grid.x * big_grid.y >= 2u * static_cast<unsigned>(sm_count());
        if (fills && w.k % big_k == 0 && lda % 4 == 0 && reinterpret_cast<std::uintptr_t>(a) % 16 == 0)
        {
            const dim3 grid = big_grid;
            if (w.int8)
            {
                gemm_big<true><<<grid, 256, 0, stream()>>>(a, m, lda, w.values.as<void>(), w.scales.as<float>(), w.n,
                    w.k, w.bias.as<float>(), c, ldc, alpha, beta);
            }
            else
            {
                gemm_big<false><<<grid, 256, 0, stream()>>>(a, m, lda, w.values.as<void>(), w.scales.as<float>(), w.n,
                    w.k, w.bias.as<float>(), c, ldc, alpha, beta);
            }
            check_launch("gemm_big");
            return;
        }
        const dim3 grid(blocks_for(static_cast<std::size_t>(w.n), tile_n), blocks_for(static_cast<std::size_t>(m), tile_m));
        if (w.int8)
        {
            gemm_tiled<true><<<grid, tile_threads, 0, stream()>>>(a, m, lda, w.values.as<void>(), w.scales.as<float>(),
                w.n, w.k, w.bias.as<float>(), c, ldc, alpha, beta);
        }
        else
        {
            gemm_tiled<false><<<grid, tile_threads, 0, stream()>>>(a, m, lda, w.values.as<void>(), w.scales.as<float>(),
                w.n, w.k, w.bias.as<float>(), c, ldc, alpha, beta);
        }
        check_launch("gemm_tiled");
    }

    void linear_rows(const float *a, int m, int lda, const matrix &w, float *c, int ldc, float alpha, float beta)
    {
        if (m <= 0 || w.n <= 0)
            return;
        if (w.k % 8 != 0 || lda % 4 != 0 || reinterpret_cast<std::uintptr_t>(a) % 16 != 0)
        {
            check(cudaErrorInvalidValue, "linear_rows needs k % 8 == 0 and 16-byte aligned rows");
            return;
        }
        for (int first = 0; first < m; first += 8)
        {
            const int rows = m - first < 8 ? m - first : 8;
            const float *ar = a + static_cast<std::size_t>(first) * lda;
            float *cr = c + static_cast<std::size_t>(first) * ldc;
            if (w.int8)
                launch_rows<true>(rows, ar, lda, w.values.as<void>(), w.scales.as<float>(), w.n, w.k, w.bias.as<float>(), cr, ldc, alpha, beta);
            else
                launch_rows<false>(rows, ar, lda, w.values.as<void>(), w.scales.as<float>(), w.n, w.k, w.bias.as<float>(), cr, ldc, alpha, beta);
        }
        check_launch("gemm_rows");
    }
}
