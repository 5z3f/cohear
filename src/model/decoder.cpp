#include "model/decoder.h"

#include "util/profile.h"
#include "util/thread_pool.h"

#include <algorithm>

namespace cohear
{
    decoder::decoder(const decoder_config &config, const decoder_weights &weights, int max_length)
        : config_(config), weights_(weights), max_length_(max_length)
    {
        rope_.build(max_length, config.head_dim, config.rope_theta);
        ld_cache_ = (max_length + 7) / 8 * 8;
    }

    void decoder::start(thread_pool &pool, std::span<const encoder_output> inputs, int encoder_width,
        const tensor_probe *probe)
    {
        const int h = config_.hidden;
        const int width = config_.heads * config_.head_dim;
        const auto layers = static_cast<std::size_t>(config_.layers);
        const std::size_t cache_size = static_cast<std::size_t>(ld_cache_) * config_.kv_heads * config_.head_dim;
        position_ = 0;
        if (sequences_.size() < inputs.size())
            sequences_.resize(inputs.size());

        for (std::size_t s = 0; s < inputs.size(); ++s)
        {
            sequence &seq = sequences_[s];
            const int frames = inputs[s].frames;
            seq.frames = frames;
            seq.cross_kv.resize(layers);
            seq.cross_kt.resize(layers);
            seq.self_kt.resize(layers);
            seq.self_v.resize(layers);
            memory_.resize(static_cast<std::size_t>(frames) * h);
            linear(pool, inputs[s].data, frames, encoder_width, weights_.bridge, memory_.data(), h);
            if (probe != nullptr && s == 0)
                (*probe)("projected", memory_.data(), frames, h);
            seq.ld_cross = (frames + 7) / 8 * 8;
            for (std::size_t i = 0; i < layers; ++i)
            {
                std::vector<float> &kv = seq.cross_kv[i];
                kv.resize(static_cast<std::size_t>(frames) * 2 * width);
                linear(pool, memory_.data(), frames, h, weights_.layers[i].cross_kv, kv.data(), 2 * width);
                rms_norm_heads(pool, kv.data(), frames, 2 * width, config_.heads, config_.head_dim,
                    weights_.layers[i].cross_k_norm.data(), config_.rms_eps);
                seq.cross_kt[i].assign(static_cast<std::size_t>(width) * seq.ld_cross, 0.0f);
                transpose_keys(pool, kv.data(), frames, 2 * width, config_.heads, config_.head_dim,
                    seq.cross_kt[i].data(), seq.ld_cross);
                seq.self_kt[i].resize(cache_size);
                seq.self_v[i].resize(cache_size);
            }
        }
    }

    void decoder::step(thread_pool &pool, std::span<const int> live, std::span<const std::int32_t> tokens,
        std::vector<float> &logits)
    {
        const int batch = static_cast<int>(live.size());
        if (batch == 0 || tokens.size() % live.size() != 0)
            return;
        const int n = static_cast<int>(tokens.size() / live.size());
        const int rows = batch * n;
        const int h = config_.hidden;
        const int heads = config_.heads;
        const int kv_heads = config_.kv_heads;
        const int head_dim = config_.head_dim;
        const int q_width = heads * head_dim;
        const int kv_width = kv_heads * head_dim;
        const int qkv_width = q_width + 2 * kv_width;
        const float eps = config_.rms_eps;
        const int start = position_;
        if (n <= 0 || start + n > max_length_)
            return;

        const auto size = [&](int cols) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols); };
        x_.resize(size(h));
        normed_.resize(size(h));
        wide_.resize(size(std::max(qkv_width, 2 * config_.intermediate)));
        mid_.resize(size(std::max(q_width, config_.intermediate)));
        const auto row = [](std::vector<float> &m, int r, int ld) { return m.data() + static_cast<std::size_t>(r) * ld; };

        COHEAR_LAP_START();
        // embeddings: rows of the tied output matrix
        for (int r = 0; r < rows; ++r)
        {
            float *dst = row(x_, r, h);
            for (int j = 0; j < h; ++j)
                dst[j] = weights_.embedding.at(tokens[static_cast<std::size_t>(r)], j);
        }

        for (std::size_t i = 0; i < weights_.layers.size(); ++i)
        {
            const decoder_layer_weights &w = weights_.layers[i];

            // causal self-attention; keys and values go to each sequence's cache at their positions
            COHEAR_LAP("dec misc");
            rms_norm(pool, x_.data(), rows, h, h, w.self_norm.data(), eps, normed_.data(), h);
            COHEAR_LAP("dec rms_norm");
            linear(pool, normed_.data(), rows, h, w.self_qkv, wide_.data(), qkv_width);
            COHEAR_LAP("dec qkv gemv");
            rms_norm_heads(pool, wide_.data(), rows, qkv_width, heads, head_dim, w.self_q_norm.data(), eps);
            rms_norm_heads(pool, wide_.data() + q_width, rows, qkv_width, kv_heads, head_dim, w.self_k_norm.data(),
                eps);
            COHEAR_LAP("dec qk norm + rope");
            for (int b = 0; b < batch; ++b)
            {
                sequence &seq = sequences_[static_cast<std::size_t>(live[static_cast<std::size_t>(b)])];
                float *q = row(wide_, b * n, qkv_width);
                float *k = q + q_width;
                const float *v = q + q_width + kv_width;
                apply_rope(q, n, qkv_width, heads, head_dim, rope_, start);
                apply_rope(k, n, qkv_width, kv_heads, head_dim, rope_, start);
                transpose_keys(pool, k, n, qkv_width, kv_heads, head_dim, seq.self_kt[i].data(), ld_cache_, start);
                for (int r = 0; r < n; ++r)
                {
                    std::copy_n(v + static_cast<std::size_t>(r) * qkv_width, kv_width,
                        seq.self_v[i].data() + static_cast<std::size_t>(start + r) * kv_width);
                }
                attention(pool,
                    {.q_rows = n, .kv_rows = start + n, .heads = heads, .kv_heads = kv_heads, .head_dim = head_dim,
                        .causal_offset = start},
                    q, qkv_width, {.data = seq.self_kt[i].data(), .ld = ld_cache_}, seq.self_v[i].data(), kv_width,
                    row(mid_, b * n, q_width), q_width);
            }
            COHEAR_LAP("dec self attention");
            linear(pool, mid_.data(), rows, q_width, w.self_out, x_.data(), h, {.beta = 1.0f});
            COHEAR_LAP("dec out gemv");

            // cross-attention over each sequence's encoder frames
            rms_norm(pool, x_.data(), rows, h, h, w.cross_norm.data(), eps, normed_.data(), h);
            COHEAR_LAP("dec rms_norm");
            linear(pool, normed_.data(), rows, h, w.cross_q, wide_.data(), q_width);
            COHEAR_LAP("dec cross q gemv");
            rms_norm_heads(pool, wide_.data(), rows, q_width, heads, head_dim, w.cross_q_norm.data(), eps);
            COHEAR_LAP("dec qk norm + rope");
            for (int b = 0; b < batch; ++b)
            {
                const sequence &seq = sequences_[static_cast<std::size_t>(live[static_cast<std::size_t>(b)])];
                attention(pool,
                    {.q_rows = n, .kv_rows = seq.frames, .heads = heads, .kv_heads = heads, .head_dim = head_dim},
                    row(wide_, b * n, q_width), q_width, {.data = seq.cross_kt[i].data(), .ld = seq.ld_cross},
                    seq.cross_kv[i].data() + q_width, 2 * q_width, row(mid_, b * n, q_width), q_width);
            }
            COHEAR_LAP("dec cross attention");
            linear(pool, mid_.data(), rows, q_width, w.cross_out, x_.data(), h, {.beta = 1.0f});
            COHEAR_LAP("dec out gemv");

            // feed-forward
            rms_norm(pool, x_.data(), rows, h, h, w.ffn_norm.data(), eps, normed_.data(), h);
            COHEAR_LAP("dec rms_norm");
            linear(pool, normed_.data(), rows, h, w.gate_up, wide_.data(), 2 * config_.intermediate);
            COHEAR_LAP("dec ff gate_up gemv");
            swiglu(pool, wide_.data(), rows, config_.intermediate, 2 * config_.intermediate, mid_.data(),
                config_.intermediate);
            COHEAR_LAP("dec swiglu");
            linear(pool, mid_.data(), rows, config_.intermediate, w.down, x_.data(), h, {.beta = 1.0f});
            COHEAR_LAP("dec ff down gemv");
        }
        position_ += n;

        // only each sequence's last token needs logits
        for (int b = 0; b < batch; ++b)
            rms_norm(pool, row(x_, b * n + n - 1, h), 1, h, h, weights_.final_norm.data(), eps, row(normed_, b, h), h);
        logits.resize(static_cast<std::size_t>(batch) * config_.vocab);
        COHEAR_LAP("dec misc");
        linear(pool, normed_.data(), batch, h, weights_.embedding, logits.data(), config_.vocab);
        COHEAR_LAP("dec logits gemv");
    }
}
