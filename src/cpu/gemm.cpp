#include "cpu/gemm.h"

#include "cpu/simd.h"
#include "io/safetensors.h"
#include "util/thread_pool.h"


#include <algorithm>
#include <cmath>

namespace cohear
{
    namespace
    {
        // columns of a register tile: two 8-float registers
        constexpr int nr = packed_matrix::panel_rows;
        // rows of a register tile: 12 accumulators
        constexpr int mr = 6;
        // depth of a cache block
        constexpr int kc_max = 256;
        // panels per task: 64 columns
        constexpr int group_panels = 4;
        // up to this many rows stream the weights straight from memory
        constexpr int small_m = 8;

        // one k of an int8 panel: 16 weights times their scales
        inline void widen_q(const std::int8_t *src, simd::f32x8 s0, simd::f32x8 s1, simd::f32x8 &b0, simd::f32x8 &b1) noexcept
        {
            simd::widen_i8(src, b0, b1);
            b0 = simd::mul(b0, s0);
            b1 = simd::mul(b1, s1);
        }

        // c[R x 16] += a[R x kc] · b[kc x 16]: a packed k-major in groups of mr rows, b float32 k-major; both walked
        // by a single pointer each, so the loop is loads, broadcasts and FMAs
        template <int R>
        void tile_kernel(int kc, const float *a, const float *b, float *c, int ldc) noexcept
        {
            simd::f32x8 acc0[R];
            simd::f32x8 acc1[R];
            for (int r = 0; r < R; ++r)
            {
                acc0[r] = simd::load(c + r * ldc);
                acc1[r] = simd::load(c + r * ldc + 8);
            }
            for (int k = 0; k < kc; ++k, a += mr, b += nr)
            {
                const simd::f32x8 b0 = simd::load(b);
                const simd::f32x8 b1 = simd::load(b + 8);
                for (int r = 0; r < R; ++r)
                {
                    const simd::f32x8 av = simd::broadcast(a + r);
                    acc0[r] = simd::fma(av, b0, acc0[r]);
                    acc1[r] = simd::fma(av, b1, acc1[r]);
                }
            }
            for (int r = 0; r < R; ++r)
            {
                simd::store(c + r * ldc, acc0[r]);
                simd::store(c + r * ldc + 8, acc1[r]);
            }
        }

        void tile_kernel_rows(int rows, int kc, const float *a, const float *b, float *c, int ldc) noexcept
        {
            switch (rows)
            {
                case 6: tile_kernel<6>(kc, a, b, c, ldc); break;
                case 5: tile_kernel<5>(kc, a, b, c, ldc); break;
                case 4: tile_kernel<4>(kc, a, b, c, ldc); break;
                case 3: tile_kernel<3>(kc, a, b, c, ldc); break;
                case 2: tile_kernel<2>(kc, a, b, c, ldc); break;
                case 1: tile_kernel<1>(kc, a, b, c, ldc); break;
                default: break;
            }
        }

        // R rows of A against one panel, widening the bfloat16 weights in registers
        template <int R>
        void stream_kernel(const float *a, int lda, const std::uint16_t *panel, int k, float *result) noexcept
        {
            simd::f32x8 acc0[R];
            simd::f32x8 acc1[R];
            for (int r = 0; r < R; ++r)
            {
                acc0[r] = simd::zero();
                acc1[r] = simd::zero();
            }
            for (int kk = 0; kk < k; ++kk)
            {
                simd::f32x8 b0;
                simd::f32x8 b1;
                simd::widen_bf16(panel + static_cast<std::size_t>(kk) * nr, b0, b1);
                for (int r = 0; r < R; ++r)
                {
                    const simd::f32x8 av = simd::broadcast(a + r * lda + kk);
                    acc0[r] = simd::fma(av, b0, acc0[r]);
                    acc1[r] = simd::fma(av, b1, acc1[r]);
                }
            }
            for (int r = 0; r < R; ++r)
            {
                simd::store(result + r * nr, acc0[r]);
                simd::store(result + r * nr + 8, acc1[r]);
            }
        }

        // stream_kernel for int8 panels, one group of scales at a time
        template <int R>
        void stream_kernel_q(const float *a, int lda, const std::int8_t *panel, const float *scales, int k,
            float *result) noexcept
        {
            simd::f32x8 acc0[R];
            simd::f32x8 acc1[R];
            for (int r = 0; r < R; ++r)
            {
                acc0[r] = simd::zero();
                acc1[r] = simd::zero();
            }
            for (int k0 = 0; k0 < k; k0 += packed_matrix::quant_group, scales += nr)
            {
                const simd::f32x8 s0 = simd::load(scales);
                const simd::f32x8 s1 = simd::load(scales + 8);
                const int k1 = std::min(k, k0 + packed_matrix::quant_group);
                for (int kk = k0; kk < k1; ++kk)
                {
                    simd::f32x8 b0;
                    simd::f32x8 b1;
                    widen_q(panel + static_cast<std::size_t>(kk) * nr, s0, s1, b0, b1);
                    for (int r = 0; r < R; ++r)
                    {
                        const simd::f32x8 av = simd::broadcast(a + r * lda + kk);
                        acc0[r] = simd::fma(av, b0, acc0[r]);
                        acc1[r] = simd::fma(av, b1, acc1[r]);
                    }
                }
            }
            for (int r = 0; r < R; ++r)
            {
                simd::store(result + r * nr, acc0[r]);
                simd::store(result + r * nr + 8, acc1[r]);
            }
        }

        template <int R>
        void stream_panel(const float *a, int lda, const packed_matrix &w, int p, float *result) noexcept
        {
            if (w.format() == weight_format::int8)
                stream_kernel_q<R>(a, lda, w.panel_q(p), w.scales(p), w.k(), result);
            else
                stream_kernel<R>(a, lda, w.panel(p), w.k(), result);
        }

        // panel p's rows [k0, k0 + kc) as float32 into dst (kc rows of 16)
        void widen_block(const packed_matrix &w, int p, int k0, int kc, float *dst) noexcept
        {
            if (w.format() == weight_format::int8)
            {
                const std::int8_t *src = w.panel_q(p);
                const float *scales = w.scales(p);
                // a group's scales once for its 32 rows
                for (int kk = k0; kk < k0 + kc;)
                {
                    const int g = kk / packed_matrix::quant_group;
                    const simd::f32x8 s0 = simd::load(scales + static_cast<std::size_t>(g) * nr);
                    const simd::f32x8 s1 = simd::load(scales + static_cast<std::size_t>(g) * nr + 8);
                    const int end = std::min(k0 + kc, (g + 1) * packed_matrix::quant_group);
                    for (; kk < end; ++kk, dst += nr)
                    {
                        simd::f32x8 b0;
                        simd::f32x8 b1;
                        widen_q(src + static_cast<std::size_t>(kk) * nr, s0, s1, b0, b1);
                        simd::store(dst, b0);
                        simd::store(dst + 8, b1);
                    }
                }
                return;
            }
            const std::uint16_t *src = w.panel(p) + static_cast<std::size_t>(k0) * nr;
            for (int i = 0; i < kc * nr; i += 16)
            {
                simd::f32x8 lo;
                simd::f32x8 hi;
                simd::widen_bf16(src + i, lo, hi);
                simd::store(dst + i, lo);
                simd::store(dst + i + 8, hi);
            }
        }

        void store_row(float *dst, int count, const float *values, const float *bias, linear_out out) noexcept
        {
            for (int j = 0; j < count; ++j)
            {
                const float v = values[j] + (bias != nullptr ? bias[j] : 0.0f);
                dst[j] = out.beta == 0.0f ? out.alpha * v : out.alpha * v + out.beta * dst[j];
            }
        }

        // few rows: every panel streams from memory once per 4 rows; parallel over panels
        void linear_streamed(thread_pool &pool, const float *a, int m, int lda, const packed_matrix &w, float *c,
            int ldc, linear_out out)
        {
            const float *bias = w.bias();
            pool.parallel_for(w.panels(), 2, [&](std::int64_t begin, std::int64_t end) {
                alignas(32) float result[4 * nr];
                for (auto p = static_cast<int>(begin); p < end; ++p)
                {
                    const int col = p * nr;
                    const int cols = std::min(nr, w.n() - col);
                    for (int r0 = 0; r0 < m; r0 += 4)
                    {
                        const int rows = std::min(4, m - r0);
                        const float *ar = a + static_cast<std::size_t>(r0) * lda;
                        switch (rows)
                        {
                            case 4: stream_panel<4>(ar, lda, w, p, result); break;
                            case 3: stream_panel<3>(ar, lda, w, p, result); break;
                            case 2: stream_panel<2>(ar, lda, w, p, result); break;
                            default: stream_panel<1>(ar, lda, w, p, result); break;
                        }
                        for (int r = 0; r < rows; ++r)
                        {
                            store_row(c + static_cast<std::size_t>(r0 + r) * ldc + col, cols, result + r * nr,
                                bias != nullptr ? bias + col : nullptr, out);
                        }
                    }
                }
            });
        }

        // many rows: tasks of (row block, 4 panels); each widens its panels block by block into a float32 buffer that
        // stays in L2 while every 6-row tile of the block runs over it
        void linear_blocked(thread_pool &pool, const float *a, int m, int lda, const packed_matrix &w, float *c,
            int ldc, linear_out out)
        {
            const int k = w.k();
            const float *bias = w.bias();
            const int panels = w.panels();
            const int groups = (panels + group_panels - 1) / group_panels;
            // a few tasks per thread, but row blocks thick enough that widening stays cheap
            const int want = std::max(1, pool.size() * 3 / groups);
            const int mc = std::clamp(((m + want - 1) / want + mr - 1) / mr * mr, 4 * mr, 16 * mr);
            const int row_blocks = (m + mc - 1) / mc;

            pool.run(static_cast<std::int64_t>(row_blocks) * groups, [&](std::int64_t task) {
                const int row0 = static_cast<int>(task / groups) * mc;
                const int rows = std::min(mc, m - row0);
                const int p0 = static_cast<int>(task % groups) * group_panels;
                const int np = std::min(group_panels, panels - p0);
                const int width = np * nr;

                thread_local std::vector<float> widened;
                thread_local std::vector<float> packed_a;
                thread_local std::vector<float> tile;
                widened.resize(static_cast<std::size_t>(kc_max) * group_panels * nr);
                packed_a.resize(static_cast<std::size_t>((rows + mr - 1) / mr) * mr * kc_max);
                tile.assign(static_cast<std::size_t>(rows) * width, 0.0f);

                for (int k0 = 0; k0 < k; k0 += kc_max)
                {
                    const int kc = std::min(kc_max, k - k0);
                    for (int q = 0; q < np; ++q)
                        widen_block(w, p0 + q, k0, kc, widened.data() + static_cast<std::size_t>(q) * kc * nr);
                    // this block of A as (row group, k, mr rows)
                    for (int i0 = 0; i0 < rows; i0 += mr)
                    {
                        const int r = std::min(mr, rows - i0);
                        float *dst = packed_a.data() + static_cast<std::size_t>(i0) * kc;
                        for (int i = 0; i < r; ++i)
                        {
                            const float *src = a + static_cast<std::size_t>(row0 + i0 + i) * lda + k0;
                            for (int kk = 0; kk < kc; ++kk)
                                dst[kk * mr + i] = src[kk];
                        }
                    }
                    for (int i0 = 0; i0 < rows; i0 += mr)
                    {
                        const float *ai = packed_a.data() + static_cast<std::size_t>(i0) * kc;
                        for (int q = 0; q < np; ++q)
                        {
                            tile_kernel_rows(std::min(mr, rows - i0), kc, ai,
                                widened.data() + static_cast<std::size_t>(q) * kc * nr,
                                tile.data() + static_cast<std::size_t>(i0) * width + q * nr, width);
                        }
                    }
                }
                const int col0 = p0 * nr;
                const int cols = std::min(width, w.n() - col0);
                for (int i = 0; i < rows; ++i)
                {
                    store_row(c + static_cast<std::size_t>(row0 + i) * ldc + col0, cols,
                        tile.data() + static_cast<std::size_t>(i) * width, bias != nullptr ? bias + col0 : nullptr, out);
                }
            });
        }
    }

    packed_matrix packed_matrix::from_bf16(std::span<const std::span<const std::uint16_t>> parts, int k)
    {
        packed_matrix w;
        w.k_ = k;
        for (const auto &part : parts)
            w.n_ += static_cast<int>(part.size() / static_cast<std::size_t>(k));
        w.data_.assign(static_cast<std::size_t>(w.panels()) * static_cast<std::size_t>(k) * panel_rows, 0);
        int row = 0;
        for (const auto &part : parts)
        {
            const int rows = static_cast<int>(part.size() / static_cast<std::size_t>(k));
            for (int r = 0; r < rows; ++r, ++row)
            {
                std::uint16_t *dst = w.data_.data() + static_cast<std::size_t>(row / panel_rows) * k * panel_rows +
                    row % panel_rows;
                const std::uint16_t *src = part.data() + static_cast<std::size_t>(r) * k;
                for (int kk = 0; kk < k; ++kk)
                    dst[static_cast<std::size_t>(kk) * panel_rows] = src[kk];
            }
        }
        return w;
    }

    packed_matrix packed_matrix::from_bf16(std::span<const std::uint16_t> rows, int k)
    {
        return from_bf16(std::span(&rows, 1), k);
    }

    packed_matrix packed_matrix::from_f32(std::span<const float> rows, int k)
    {
        std::vector<std::uint16_t> narrowed(rows.size());
        std::ranges::transform(rows, narrowed.begin(), f32_to_bf16);
        return from_bf16(std::span<const std::uint16_t>(narrowed), k);
    }

    packed_matrix packed_matrix::quantized() const
    {
        packed_matrix out;
        out.n_ = n_;
        out.k_ = k_;
        out.format_ = weight_format::int8;
        out.bias_ = bias_;
        out.q_.assign(static_cast<std::size_t>(panels()) * static_cast<std::size_t>(k_) * panel_rows, 0);
        out.scales_.assign(static_cast<std::size_t>(panels()) * static_cast<std::size_t>(groups()) * panel_rows, 0.0f);
        // panel by panel: a group is 32 rows of 16 lanes, contiguous
        const int count = groups();
        for (int p = 0; p < panels(); ++p)
        {
            const std::uint16_t *src = panel(p);
            std::int8_t *dst = out.q_.data() + static_cast<std::size_t>(p) * k_ * panel_rows;
            float *scales = out.scales_.data() + static_cast<std::size_t>(p) * count * panel_rows;
            for (int g = 0; g < count; ++g, scales += panel_rows)
            {
                const int k0 = g * quant_group;
                const int k1 = std::min(k_, k0 + quant_group);
                float largest[panel_rows] = {};
                for (int kk = k0; kk < k1; ++kk)
                {
                    for (int lane = 0; lane < panel_rows; ++lane)
                        largest[lane] = std::max(largest[lane], std::abs(bf16_to_f32(src[kk * panel_rows + lane])));
                }
                // a lane whose largest value is 0 holds only zeros: dividing them by 1 keeps them 0
                float divisor[panel_rows];
                for (int lane = 0; lane < panel_rows; ++lane)
                {
                    scales[lane] = largest[lane] / 127.0f;
                    divisor[lane] = scales[lane] == 0.0f ? 1.0f : scales[lane];
                }
                // round half to even, as nearbyint does (MSVC's nearbyint is a slow library call)
                const simd::f32x8 s0 = simd::load(divisor);
                const simd::f32x8 s1 = simd::load(divisor + 8);
                for (int kk = k0; kk < k1; ++kk)
                {
                    simd::f32x8 lo;
                    simd::f32x8 hi;
                    simd::widen_bf16(src + kk * panel_rows, lo, hi);
                    std::int32_t q[panel_rows];
                    simd::store(q, simd::to_int(simd::div(lo, s0)));
                    simd::store(q + 8, simd::to_int(simd::div(hi, s1)));
                    for (int lane = 0; lane < panel_rows; ++lane)
                        dst[kk * panel_rows + lane] = static_cast<std::int8_t>(std::clamp(q[lane], -127, 127));
                }
            }
        }
        return out;
    }

    float packed_matrix::at(int i, int j) const noexcept
    {
        const std::size_t index = (static_cast<std::size_t>(i / panel_rows) * k_ + j) * panel_rows + i % panel_rows;
        if (format_ == weight_format::int8)
        {
            const float scale = scales_[(static_cast<std::size_t>(i / panel_rows) * groups() + j / quant_group) *
                panel_rows + i % panel_rows];
            return static_cast<float>(q_[index]) * scale;
        }
        return bf16_to_f32(data_[index]);
    }

    void linear(thread_pool &pool, const float *a, int m, int lda, const packed_matrix &w, float *c, int ldc,
        linear_out out)
    {
        if (m <= 0)
            return;
        if (m <= small_m)
            linear_streamed(pool, a, m, lda, w, c, ldc, out);
        else
            linear_blocked(pool, a, m, lda, w, c, ldc, out);
    }

    void linear_reference(const float *a, int m, int lda, const packed_matrix &w, float *c, int ldc, linear_out out)
    {
        const float *bias = w.bias();
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j < w.n(); ++j)
            {
                double acc = 0.0;
                for (int kk = 0; kk < w.k(); ++kk)
                    acc += static_cast<double>(a[static_cast<std::size_t>(i) * lda + kk]) * w.at(j, kk);
                const float v = static_cast<float>(acc) + (bias != nullptr ? bias[j] : 0.0f);
                float &dst = c[static_cast<std::size_t>(i) * ldc + j];
                dst = out.beta == 0.0f ? out.alpha * v : out.alpha * v + out.beta * dst;
            }
        }
    }
}
