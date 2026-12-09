#pragma once

#include "cpu/ops.h"
#include "model/weights.h"

#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace cohear
{
    class thread_pool;

    // sees intermediate tensors (rows, cols) by name as they are computed, for tests against the reference
    using tensor_probe = std::function<void(std::string_view name, const float *data, int rows, int cols)>;

    // a copy of one encoder block's output (frames, hidden), before the final norm, for the word timestamp head
    struct layer_copy
    {
        int layer = -1;
        std::vector<float> *rows = nullptr;
    };

    // FastConformer encoder: 8x subsampling by three stride-2 convolutions, then Macaron Conformer blocks
    // (half feed-forward, self-attention with rotary embeddings and QK norm, convolution module, half feed-forward)
    // and a final RMSNorm
    class encoder
    {
    public:
        encoder(const encoder_config &config, const encoder_weights &weights);

        // encoder frames for `feature_frames` valid feature frames
        [[nodiscard]] static int output_frames(int feature_frames) noexcept;

        // features (frames, mels) of the valid frames only -> out (output_frames(frames), hidden)
        void forward(thread_pool &pool, const float *features, int frames, std::vector<float> &out,
            const tensor_probe *probe = nullptr, std::span<const layer_copy> keep = {});

    private:
        void subsample(thread_pool &pool, const float *features, int frames, std::vector<float> &out);
        void layer(thread_pool &pool, const encoder_layer_weights &w, float *x, int rows);

        const encoder_config &config_;
        const encoder_weights &weights_;
        rope_table rope_;
        // scratch, reused between calls
        std::vector<float> plane_a_;
        std::vector<float> plane_b_;
        std::vector<float> normed_;
        std::vector<float> wide_;
        std::vector<float> mid_;
    };
}
