#pragma once

#include "cpu/ops.h"
#include "model/encoder.h"
#include "model/weights.h"

#include <cstdint>
#include <span>
#include <vector>

namespace cohear
{
    class thread_pool;

    struct encoder_output
    {
        // (frames, encoder width)
        const float *data = nullptr;
        int frames = 0;
    };

    // Transformer decoder: grouped-query causal self-attention with rotary embeddings and QK norm, cross-attention
    // over the projected encoder output, SwiGLU, pre-RMSNorm, output projection tied to the embeddings.
    //
    // it runs several sequences at once, one per encoder output, so every step reads the weights once for all of
    // them (decoding is bound by reading the weights). Each sequence's rows go through the same arithmetic as alone,
    // so its tokens are the same either way. The sequences advance together: all at the same position
    class decoder
    {
    public:
        decoder(const decoder_config &config, const decoder_weights &weights, int max_length);

        // one sequence per input: projects its encoder output and computes every layer's cross-attention keys and
        // values; empties the self-attention caches. The probe sees "projected" of the first input
        void start(thread_pool &pool, std::span<const encoder_output> inputs, int encoder_width,
            const tensor_probe *probe = nullptr);
        void start(thread_pool &pool, const float *encoder_out, int frames, int encoder_width,
            const tensor_probe *probe = nullptr)
        {
            const encoder_output input{.data = encoder_out, .frames = frames};
            start(pool, std::span(&input, 1), encoder_width, probe);
        }

        // runs the same number of tokens for each sequence in `live` (tokens grouped by sequence) at the next
        // positions; logits gets the last token's logits of each, (live.size(), vocab). Sequences left out of `live`
        // are done: they stay behind
        void step(thread_pool &pool, std::span<const int> live, std::span<const std::int32_t> tokens,
            std::vector<float> &logits);
        void step(thread_pool &pool, std::span<const std::int32_t> tokens, std::vector<float> &logits)
        {
            const int only = 0;
            step(pool, std::span(&only, 1), tokens, logits);
        }

        [[nodiscard]] int position() const noexcept
        {
            return position_;
        }

    private:
        struct sequence
        {
            int frames = 0;
            // per layer: cross keys then values as projected (frames, 2 * heads * head_dim) and the keys again in
            // attention's transposed layout (ld_cross); the self-attention cache, keys transposed (kv_heads *
            // head_dim, ld_cache_) and values in rows (max_length, kv_heads * head_dim)
            std::vector<std::vector<float>> cross_kv;
            std::vector<std::vector<float>> cross_kt;
            int ld_cross = 0;
            std::vector<std::vector<float>> self_kt;
            std::vector<std::vector<float>> self_v;
        };

        const decoder_config &config_;
        const decoder_weights &weights_;
        int max_length_;
        int position_ = 0;
        int ld_cache_ = 0;
        rope_table rope_;
        // grown as needed, kept between starts
        std::vector<sequence> sequences_;
        // scratch
        std::vector<float> memory_;
        std::vector<float> x_;
        std::vector<float> normed_;
        std::vector<float> wide_;
        std::vector<float> mid_;
    };
}
