#include "model/encoder.h"

#include "util/profile.h"
#include "util/thread_pool.h"

#include <algorithm>
#include <format>

namespace cohear
{
    namespace
    {
        // length after a 3-tap, stride-2, pad-1 convolution
        [[nodiscard]] constexpr int halved(int length) noexcept
        {
            return length <= 0 ? 0 : (length - 1) / 2 + 1;
        }

        // 3x3, stride 2, pad 1 over a (time, freq, channels) plane, one kernel per channel: (kt, kf, channels)
        void depthwise_3x3(thread_pool &pool, const float *in, int time, int freq, int channels, const float *kernel,
            const float *bias, float *out)
        {
            const int out_time = halved(time);
            const int out_freq = halved(freq);
            pool.parallel_for(out_time, 4, [&](std::int64_t begin, std::int64_t end) {
                for (auto t = static_cast<int>(begin); t < end; ++t)
                {
                    for (int f = 0; f < out_freq; ++f)
                    {
                        float *dst = out + (static_cast<std::size_t>(t) * out_freq + f) * channels;
                        std::copy(bias, bias + channels, dst);
                        for (int kt = 0; kt < 3; ++kt)
                        {
                            const int ti = 2 * t - 1 + kt;
                            if (ti < 0 || ti >= time)
                                continue;
                            for (int kf = 0; kf < 3; ++kf)
                            {
                                const int fi = 2 * f - 1 + kf;
                                if (fi < 0 || fi >= freq)
                                    continue;
                                const float *src = in + (static_cast<std::size_t>(ti) * freq + fi) * channels;
                                const float *k = kernel + static_cast<std::size_t>(kt * 3 + kf) * channels;
                                for (int c = 0; c < channels; ++c)
                                    dst[c] += k[c] * src[c];
                            }
                        }
                    }
                }
            });
        }
    }

    encoder::encoder(const encoder_config &config, const encoder_weights &weights) : config_(config), weights_(weights)
    {
    }

    int encoder::output_frames(int feature_frames) noexcept
    {
        return halved(halved(halved(feature_frames)));
    }

    void encoder::subsample(thread_pool &pool, const float *features, int frames, std::vector<float> &out)
    {
        const int channels = config_.subsampling_channels;
        const int mels = config_.mels;
        COHEAR_LAP_START();

        // conv0: one input channel to `channels`, then SiLU; planes are (time, freq, channels)
        const int t1 = halved(frames);
        const int f1 = halved(mels);
        plane_a_.resize(static_cast<std::size_t>(t1) * f1 * channels);
        const float *k0 = weights_.conv0.data();
        const float *b0 = weights_.conv0_bias.data();
        pool.parallel_for(t1, 4, [&](std::int64_t begin, std::int64_t end) {
            for (auto t = static_cast<int>(begin); t < end; ++t)
            {
                for (int f = 0; f < f1; ++f)
                {
                    float *dst = plane_a_.data() + (static_cast<std::size_t>(t) * f1 + f) * channels;
                    std::copy(b0, b0 + channels, dst);
                    for (int kt = 0; kt < 3; ++kt)
                    {
                        const int ti = 2 * t - 1 + kt;
                        if (ti < 0 || ti >= frames)
                            continue;
                        for (int kf = 0; kf < 3; ++kf)
                        {
                            const int fi = 2 * f - 1 + kf;
                            if (fi < 0 || fi >= mels)
                                continue;
                            const float x = features[static_cast<std::size_t>(ti) * mels + fi];
                            const float *k = k0 + static_cast<std::size_t>(kt * 3 + kf) * channels;
                            for (int c = 0; c < channels; ++c)
                                dst[c] += k[c] * x;
                        }
                    }
                    silu_inplace(dst, static_cast<std::size_t>(channels));
                }
            }
        });
        COHEAR_LAP("sub conv0");

        // two blocks of depthwise 3x3 stride 2, pointwise 1x1, SiLU
        int time = t1;
        int freq = f1;
        for (int block = 0; block < 2; ++block)
        {
            const int next_time = halved(time);
            const int next_freq = halved(freq);
            plane_b_.resize(static_cast<std::size_t>(next_time) * next_freq * channels);
            depthwise_3x3(pool, plane_a_.data(), time, freq, channels, weights_.depthwise[block].data(),
                weights_.depthwise_bias[block].data(), plane_b_.data());
            COHEAR_LAP("sub depthwise");
            time = next_time;
            freq = next_freq;
            const int positions = time * freq;
            plane_a_.resize(static_cast<std::size_t>(positions) * channels);
            linear(pool, plane_b_.data(), positions, channels, weights_.pointwise[block], plane_a_.data(), channels);
            COHEAR_LAP("sub pointwise gemm");
            silu_inplace(plane_a_.data(), plane_a_.size());
            COHEAR_LAP("sub silu");
        }

        // (time, freq, channels) -> (time, channels * freq), then the projection to the model width
        const int flat = channels * freq;
        mid_.resize(static_cast<std::size_t>(time) * flat);
        for (int t = 0; t < time; ++t)
        {
            for (int f = 0; f < freq; ++f)
            {
                const float *src = plane_a_.data() + (static_cast<std::size_t>(t) * freq + f) * channels;
                float *dst = mid_.data() + static_cast<std::size_t>(t) * flat + f;
                for (int c = 0; c < channels; ++c)
                    dst[static_cast<std::size_t>(c) * freq] = src[c];
            }
        }
        COHEAR_LAP("sub flatten");
        out.resize(static_cast<std::size_t>(time) * config_.hidden);
        linear(pool, mid_.data(), time, flat, weights_.subsampling_out, out.data(), config_.hidden);
        COHEAR_LAP("sub out gemm");
    }

    void encoder::layer(thread_pool &pool, const encoder_layer_weights &w, float *x, int rows)
    {
        const int h = config_.hidden;
        const int inter = config_.intermediate;
        const int heads = config_.heads;
        const int head_dim = config_.head_dim;
        const float eps = config_.rms_eps;
        const auto size = [&](int cols) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols); };
        normed_.resize(size(h));
        wide_.resize(size(std::max(3 * h, 2 * inter)));
        mid_.resize(size(std::max(h, inter)));

        // x + scale * ff(norm(x)), ff = down(silu(gate) * up)
        const auto feed_forward = [&](const std::vector<float> &norm, const packed_matrix &gate_up,
                                      const packed_matrix &down) {
            rms_norm(pool, x, rows, h, h, norm.data(), eps, normed_.data(), h);
            COHEAR_LAP("rms_norm");
            linear(pool, normed_.data(), rows, h, gate_up, wide_.data(), 2 * inter);
            COHEAR_LAP("ff gate_up gemm");
            swiglu(pool, wide_.data(), rows, inter, 2 * inter, mid_.data(), inter);
            COHEAR_LAP("swiglu");
            linear(pool, mid_.data(), rows, inter, down, x, h, {.alpha = config_.feed_forward_scale, .beta = 1.0f});
            COHEAR_LAP("ff down gemm");
        };

        feed_forward(w.norm_ff1, w.ff1_gate_up, w.ff1_down);

        // self-attention: per-head RMSNorm on q and k, then rotary embedding, over every frame
        rms_norm(pool, x, rows, h, h, w.norm_attention.data(), eps, normed_.data(), h);
        COHEAR_LAP("rms_norm");
        linear(pool, normed_.data(), rows, h, w.qkv, wide_.data(), 3 * h);
        COHEAR_LAP("qkv gemm");
        float *q = wide_.data();
        float *k = wide_.data() + h;
        const float *v = wide_.data() + 2 * h;
        rms_norm_heads(pool, q, rows, 3 * h, heads, head_dim, w.q_norm.data(), eps);
        rms_norm_heads(pool, k, rows, 3 * h, heads, head_dim, w.k_norm.data(), eps);
        apply_rope(q, rows, 3 * h, heads, head_dim, rope_, 0);
        apply_rope(k, rows, 3 * h, heads, head_dim, rope_, 0);
        COHEAR_LAP("qk norm + rope");
        attention(pool, {.q_rows = rows, .kv_rows = rows, .heads = heads, .kv_heads = heads, .head_dim = head_dim},
            q, 3 * h, k, 3 * h, v, 3 * h, mid_.data(), h);
        COHEAR_LAP("attention");
        linear(pool, mid_.data(), rows, h, w.attention_out, x, h, {.beta = 1.0f});
        COHEAR_LAP("attention out gemm");

        // convolution module: pointwise to 2h, GLU, depthwise over time (batch norm folded in), SiLU, pointwise
        rms_norm(pool, x, rows, h, h, w.norm_conv.data(), eps, normed_.data(), h);
        COHEAR_LAP("rms_norm");
        linear(pool, normed_.data(), rows, h, w.pointwise1, wide_.data(), 2 * h);
        COHEAR_LAP("conv pw1 gemm");
        glu(pool, wide_.data(), rows, h, 2 * h, mid_.data(), h);
        COHEAR_LAP("glu");
        const int kernel = config_.conv_kernel;
        const int pad = (kernel - 1) / 2;
        pool.parallel_for(rows, 8, [&](std::int64_t begin, std::int64_t end) {
            for (auto t = static_cast<int>(begin); t < end; ++t)
            {
                float *dst = normed_.data() + static_cast<std::size_t>(t) * h;
                std::copy(w.depthwise_bias.begin(), w.depthwise_bias.end(), dst);
                for (int j = 0; j < kernel; ++j)
                {
                    const int src_t = t + j - pad;
                    if (src_t < 0 || src_t >= rows)
                        continue;
                    const float *src = mid_.data() + static_cast<std::size_t>(src_t) * h;
                    const float *taps = w.depthwise.data() + static_cast<std::size_t>(j) * h;
                    for (int c = 0; c < h; ++c)
                        dst[c] += taps[c] * src[c];
                }
                silu_inplace(dst, static_cast<std::size_t>(h));
            }
        });
        COHEAR_LAP("conv depthwise");
        linear(pool, normed_.data(), rows, h, w.pointwise2, x, h, {.beta = 1.0f});
        COHEAR_LAP("conv pw2 gemm");

        feed_forward(w.norm_ff2, w.ff2_gate_up, w.ff2_down);
    }

    void encoder::forward(thread_pool &pool, const float *features, int frames, std::vector<float> &out,
        const tensor_probe *probe, std::span<const layer_copy> keep)
    {
        subsample(pool, features, frames, out);
        const int rows = output_frames(frames);
        const int h = config_.hidden;
        if (probe != nullptr)
            (*probe)("subsampler", out.data(), rows, h);
        if (rope_.positions() < rows)
            rope_.build(std::max(rows, 512), config_.head_dim, config_.rope_theta);

        for (std::size_t i = 0; i < weights_.layers.size(); ++i)
        {
            layer(pool, weights_.layers[i], out.data(), rows);
            if (probe != nullptr)
                (*probe)(std::format("layer_{:02}", i), out.data(), rows, h);
            for (const layer_copy &copy : keep)
            {
                if (copy.layer == static_cast<int>(i))
                    copy.rows->assign(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(rows) * h);
            }
        }
        rms_norm(pool, out.data(), rows, h, h, weights_.final_norm.data(), config_.rms_eps, out.data(), h);
        if (probe != nullptr)
            (*probe)("encoder_out", out.data(), rows, h);
    }
}
