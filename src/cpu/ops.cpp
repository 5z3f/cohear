#include "cpu/ops.h"

#include "util/thread_pool.h"

#include "cpu/simd.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cohear
{
    namespace
    {
        // x / (1 + e^-x)
        [[nodiscard]] inline simd::f32x8 silu8(simd::f32x8 x) noexcept
        {
            const simd::f32x8 one = simd::set(1.0f);
            return simd::div(x, simd::add(one, simd::exp(simd::sub(simd::zero(), x))));
        }

        [[nodiscard]] inline float silu1(float x) noexcept
        {
            return x / (1.0f + std::exp(-x));
        }

        // one row of rms norm; the mean square in double, as the float32 reference sums it in a different order
        void rms_row(const float *x, int dim, const float *weight, float eps, float *y) noexcept
        {
            double squares = 0.0;
            for (int i = 0; i < dim; ++i)
                squares += static_cast<double>(x[i]) * x[i];
            const float variance = static_cast<float>(squares / dim);
            const float scale = 1.0f / std::sqrt(variance + eps);
            for (int i = 0; i < dim; ++i)
                y[i] = weight[i] * (x[i] * scale);
        }

        // e^(x - max) in place over `count` values; returns their sum
        float exp_shifted(float *x, int count, float max) noexcept
        {
            const simd::f32x8 vmax = simd::set(max);
            simd::f32x8 vsum = simd::zero();
            int i = 0;
            for (; i + 8 <= count; i += 8)
            {
                const simd::f32x8 e = simd::exp(simd::sub(simd::load(x + i), vmax));
                simd::store(x + i, e);
                vsum = simd::add(vsum, e);
            }
            float sum = simd::sum(vsum);
            for (; i < count; ++i)
            {
                x[i] = std::exp(x[i] - max);
                sum += x[i];
            }
            return sum;
        }
    }

    void rms_norm(thread_pool &pool, const float *x, int rows, int dim, int ld_x, const float *weight, float eps,
        float *y, int ld_y)
    {
        pool.parallel_for(rows, 16, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t r = begin; r < end; ++r)
                rms_row(x + r * ld_x, dim, weight, eps, y + r * ld_y);
        });
    }

    void rms_norm_heads(thread_pool &pool, float *x, int rows, int ld, int heads, int head_dim, const float *weight,
        float eps)
    {
        pool.parallel_for(rows, 16, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t r = begin; r < end; ++r)
            {
                for (int h = 0; h < heads; ++h)
                {
                    float *head = x + r * ld + static_cast<std::int64_t>(h) * head_dim;
                    rms_row(head, head_dim, weight, eps, head);
                }
            }
        });
    }

    void swiglu(thread_pool &pool, const float *gate_up, int rows, int dim, int ld_in, float *out, int ld_out)
    {
        pool.parallel_for(rows, 4, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t r = begin; r < end; ++r)
            {
                const float *gate = gate_up + r * ld_in;
                const float *up = gate + dim;
                float *dst = out + r * ld_out;
                int i = 0;
                for (; i + 8 <= dim; i += 8)
                    simd::store(dst + i, simd::mul(silu8(simd::load(gate + i)), simd::load(up + i)));
                for (; i < dim; ++i)
                    dst[i] = silu1(gate[i]) * up[i];
            }
        });
    }

    void glu(thread_pool &pool, const float *ab, int rows, int dim, int ld_in, float *out, int ld_out)
    {
        pool.parallel_for(rows, 4, [&](std::int64_t begin, std::int64_t end) {
            const simd::f32x8 one = simd::set(1.0f);
            for (std::int64_t r = begin; r < end; ++r)
            {
                const float *a = ab + r * ld_in;
                const float *b = a + dim;
                float *dst = out + r * ld_out;
                int i = 0;
                for (; i + 8 <= dim; i += 8)
                {
                    const simd::f32x8 sigmoid = simd::div(one,
                        simd::add(one, simd::exp(simd::sub(simd::zero(), simd::load(b + i)))));
                    simd::store(dst + i, simd::mul(simd::load(a + i), sigmoid));
                }
                for (; i < dim; ++i)
                    dst[i] = a[i] / (1.0f + std::exp(-b[i]));
            }
        });
    }

    void silu_inplace(float *x, std::size_t count) noexcept
    {
        std::size_t i = 0;
        for (; i + 8 <= count; i += 8)
            simd::store(x + i, silu8(simd::load(x + i)));
        for (; i < count; ++i)
            x[i] = silu1(x[i]);
    }

    void rope_table::build(int positions, int dim, double theta)
    {
        head_dim = dim;
        cos.assign(static_cast<std::size_t>(positions) * dim, 0.0f);
        sin.assign(cos.size(), 0.0f);
        const int half = dim / 2;
        for (int i = 0; i < half; ++i)
        {
            // as transformers computes it: inv_freq in float32, the angle a float32 product
            const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
            const float inv_freq = 1.0f / std::pow(static_cast<float>(theta), exponent);
            for (int p = 0; p < positions; ++p)
            {
                const float angle = static_cast<float>(p) * inv_freq;
                const auto c = static_cast<float>(std::cos(static_cast<double>(angle)));
                const auto s = static_cast<float>(std::sin(static_cast<double>(angle)));
                const std::size_t row = static_cast<std::size_t>(p) * dim;
                cos[row + i] = cos[row + i + half] = c;
                sin[row + i] = sin[row + i + half] = s;
            }
        }
    }

    void apply_rope(float *x, int rows, int ld, int heads, int head_dim, const rope_table &table, int first_position) noexcept
    {
        const int half = head_dim / 2;
        for (int r = 0; r < rows; ++r)
        {
            const std::size_t row = static_cast<std::size_t>(first_position + r) * head_dim;
            const float *c = table.cos.data() + row;
            const float *s = table.sin.data() + row;
            for (int h = 0; h < heads; ++h)
            {
                float *v = x + static_cast<std::size_t>(r) * ld + static_cast<std::size_t>(h) * head_dim;
                // x * cos + rotate_half(x) * sin, rotate_half(x) = (-x2, x1)
                for (int i = 0; i < half; ++i)
                {
                    const float x1 = v[i];
                    const float x2 = v[i + half];
                    v[i] = x1 * c[i] + -x2 * s[i];
                    v[i + half] = x2 * c[i + half] + x1 * s[i + half];
                }
            }
        }
    }

    namespace
    {
        // R queries of one head against their visible keys: q at q + r * ld_q, keys transposed (head_dim rows of
        // ld_kt), scores scratch of R * padded. The partial sums stay in registers; every output value is summed in
        // the same order as a plain loop over t (scores) and over keys (values) would, so blocking changes no bits.
        // head_dim is a multiple of 16
        template <int R>
        void attend_block(const float *q, int ld_q, const float *kt, int ld_kt, int padded, const float *v, int ld_v,
            int d, float scale, const int *visible, float *scores, float *out, int ld_out) noexcept
        {
            // q kᵀ, 16 keys at a time, then 8
            int j = 0;
            for (; j + 16 <= padded; j += 16)
            {
                simd::f32x8 s0[R];
                simd::f32x8 s1[R];
                for (int r = 0; r < R; ++r)
                    s0[r] = s1[r] = simd::zero();
                for (int t = 0; t < d; ++t)
                {
                    const float *k = kt + static_cast<std::size_t>(t) * ld_kt + j;
                    const simd::f32x8 k0 = simd::load(k);
                    const simd::f32x8 k1 = simd::load(k + 8);
                    for (int r = 0; r < R; ++r)
                    {
                        const simd::f32x8 qv = simd::broadcast(q + static_cast<std::size_t>(r) * ld_q + t);
                        s0[r] = simd::fma(qv, k0, s0[r]);
                        s1[r] = simd::fma(qv, k1, s1[r]);
                    }
                }
                for (int r = 0; r < R; ++r)
                {
                    simd::store(scores + static_cast<std::size_t>(r) * padded + j, s0[r]);
                    simd::store(scores + static_cast<std::size_t>(r) * padded + j + 8, s1[r]);
                }
            }
            for (; j < padded; j += 8)
            {
                simd::f32x8 s0[R];
                for (int r = 0; r < R; ++r)
                    s0[r] = simd::zero();
                for (int t = 0; t < d; ++t)
                {
                    const simd::f32x8 k0 = simd::load(kt + static_cast<std::size_t>(t) * ld_kt + j);
                    for (int r = 0; r < R; ++r)
                        s0[r] = simd::fma(simd::broadcast(q + static_cast<std::size_t>(r) * ld_q + t), k0, s0[r]);
                }
                for (int r = 0; r < R; ++r)
                    simd::store(scores + static_cast<std::size_t>(r) * padded + j, s0[r]);
            }

            // softmax of each row over its visible keys; the keys past them up to the longest row weigh 0
            int longest = 0;
            for (int r = 0; r < R; ++r)
                longest = std::max(longest, visible[r]);
            float inv_sum[R];
            for (int r = 0; r < R; ++r)
            {
                float *row = scores + static_cast<std::size_t>(r) * padded;
                const simd::f32x8 vscale = simd::set(scale);
                simd::f32x8 vmax = simd::set(-std::numeric_limits<float>::infinity());
                int jj = 0;
                for (; jj + 8 <= visible[r]; jj += 8)
                {
                    const simd::f32x8 scaled = simd::mul(simd::load(row + jj), vscale);
                    simd::store(row + jj, scaled);
                    vmax = simd::max(vmax, scaled);
                }
                float max = simd::max_of(vmax);
                for (; jj < visible[r]; ++jj)
                {
                    row[jj] *= scale;
                    max = std::max(max, row[jj]);
                }
                inv_sum[r] = 1.0f / exp_shifted(row, visible[r], max);
                std::fill(row + visible[r], row + longest, 0.0f);
            }

            // weighted sum of the values, 16 dimensions at a time
            for (int c = 0; c < d; c += 16)
            {
                simd::f32x8 a0[R];
                simd::f32x8 a1[R];
                for (int r = 0; r < R; ++r)
                    a0[r] = a1[r] = simd::zero();
                for (int jj = 0; jj < longest; ++jj)
                {
                    const float *vr = v + static_cast<std::size_t>(jj) * ld_v + c;
                    const simd::f32x8 v0 = simd::load(vr);
                    const simd::f32x8 v1 = simd::load(vr + 8);
                    for (int r = 0; r < R; ++r)
                    {
                        const simd::f32x8 p = simd::broadcast(scores + static_cast<std::size_t>(r) * padded + jj);
                        a0[r] = simd::fma(p, v0, a0[r]);
                        a1[r] = simd::fma(p, v1, a1[r]);
                    }
                }
                for (int r = 0; r < R; ++r)
                {
                    float *dst = out + static_cast<std::size_t>(r) * ld_out + c;
                    const simd::f32x8 inv = simd::set(inv_sum[r]);
                    simd::store(dst, simd::mul(a0[r], inv));
                    simd::store(dst + 8, simd::mul(a1[r], inv));
                }
            }
        }
    }

    void transpose_keys(thread_pool &pool, const float *keys, int rows, int ld_k, int kv_heads, int head_dim,
        float *out, int ld_out, int first_row)
    {
        const auto transpose = [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t hd = begin; hd < end; ++hd)
            {
                float *dst = out + hd * ld_out + first_row;
                const float *src = keys + hd;
                for (int j = 0; j < rows; ++j)
                    dst[j] = src[static_cast<std::int64_t>(j) * ld_k];
            }
        };
        const std::int64_t lines = static_cast<std::int64_t>(kv_heads) * head_dim;
        if (rows <= 8)
            transpose(0, lines);
        else
            pool.parallel_for(lines, 8, transpose);
    }

    void attention(thread_pool &pool, const attention_shape &shape, const float *q, int ld_q, const float *k,
        int ld_k, const float *v, int ld_v, float *out, int ld_out)
    {
        const int padded = (shape.kv_rows + 7) / 8 * 8;
        thread_local std::vector<float> scratch;
        scratch.assign(static_cast<std::size_t>(shape.kv_heads) * shape.head_dim * padded, 0.0f);
        transpose_keys(pool, k, shape.kv_rows, ld_k, shape.kv_heads, shape.head_dim, scratch.data(), padded);
        attention(pool, shape, q, ld_q, {.data = scratch.data(), .ld = padded}, v, ld_v, out, ld_out);
    }

    void attention(thread_pool &pool, const attention_shape &shape, const float *q, int ld_q, transposed_keys keys,
        const float *v, int ld_v, float *out, int ld_out)
    {
        const int d = shape.head_dim;
        const int kv_rows = shape.kv_rows;
        const int group = shape.heads / shape.kv_heads;
        const int padded = (kv_rows + 7) / 8 * 8;
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));

        constexpr int query_block = 16;
        const int blocks = (shape.q_rows + query_block - 1) / query_block;
        const auto task = [&](std::int64_t index) {
            const int h = static_cast<int>(index / blocks);
            const int i0 = static_cast<int>(index % blocks) * query_block;
            const int i1 = std::min(shape.q_rows, i0 + query_block);
            const int kvh = h / group;
            const float *kt = keys.data + static_cast<std::size_t>(kvh) * d * keys.ld;
            const float *vh = v + static_cast<std::size_t>(kvh) * d;

            thread_local std::vector<float> scores;
            scores.resize(static_cast<std::size_t>(4) * padded);

            for (int i = i0; i < i1; i += 4)
            {
                const int rows = std::min(4, i1 - i);
                int visible[4];
                for (int r = 0; r < rows; ++r)
                    visible[r] = shape.causal_offset < 0 ? kv_rows : std::min(kv_rows, shape.causal_offset + i + r + 1);
                const float *qi = q + static_cast<std::size_t>(i) * ld_q + static_cast<std::size_t>(h) * d;
                float *oi = out + static_cast<std::size_t>(i) * ld_out + static_cast<std::size_t>(h) * d;
                switch (rows)
                {
                    case 4: attend_block<4>(qi, ld_q, kt, keys.ld, padded, vh, ld_v, d, scale, visible, scores.data(), oi, ld_out); break;
                    case 3: attend_block<3>(qi, ld_q, kt, keys.ld, padded, vh, ld_v, d, scale, visible, scores.data(), oi, ld_out); break;
                    case 2: attend_block<2>(qi, ld_q, kt, keys.ld, padded, vh, ld_v, d, scale, visible, scores.data(), oi, ld_out); break;
                    default: attend_block<1>(qi, ld_q, kt, keys.ld, padded, vh, ld_v, d, scale, visible, scores.data(), oi, ld_out); break;
                }
            }
        };
        if (shape.heads * blocks == 1)
            task(0);
        else
            pool.run(static_cast<std::int64_t>(shape.heads) * blocks, task);
    }

    std::int32_t argmax(const float *x, int count) noexcept
    {
        std::int32_t best = 0;
        for (int i = 1; i < count; ++i)
        {
            if (x[i] > x[best])
                best = i;
        }
        return best;
    }
}
