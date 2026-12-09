#pragma once

#include <cstdint>
#include <span>
#include <vector>

// log-mel features as CohereAsrFeatureExtractor in transformers computes them: deterministic dither, pre-emphasis, a
// centred STFT with a symmetric Hann window, power spectrum, Slaney mel filterbank, natural log and per-feature
// normalization over the valid frames
namespace cohear
{
    class thread_pool;

    struct feature_config
    {
        int sample_rate = 16000;
        int n_mels = 128;
        int n_fft = 512;
        int win_length = 400;
        int hop_length = 160;
        float preemphasis = 0.97f;
        float dither = 1e-5f;
    };

    struct features
    {
        // rows of `data`: 1 + samples / hop, the frames of the centred STFT
        int frames = 0;
        // samples / hop; the last frame is padding and zero, as in transformers
        int valid = 0;
        int n_mels = 0;
        // (frames, n_mels), row-major
        std::vector<float> data;
    };

    class feature_extractor
    {
    public:
        explicit feature_extractor(const feature_config &config);

        [[nodiscard]] const feature_config &config() const noexcept
        {
            return config_;
        }

        [[nodiscard]] features compute(std::span<const float> samples, bool dither, thread_pool *pool = nullptr) const;

    private:
        // the nonzero run of one mel filter
        struct band
        {
            int first = 0;
            std::vector<float> weights;
        };

        feature_config config_;
        std::vector<float> filterbank_;
        std::vector<band> bands_;
        // win_length Hann values centred in n_fft
        std::vector<double> window_;
    };

    // torch.randn(count, generator=torch.Generator().manual_seed(seed)) for float32 on a CPU with AVX2: MT19937
    // uniforms turned into normals by Box-Muller in blocks of 16, with the last block redrawn from fresh uniforms
    void torch_randn(std::uint64_t seed, std::span<float> out);
}
