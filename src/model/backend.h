#pragma once

#include "model/encoder.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// where the encoder and decoder run. Encoder outputs stay on the device in numbered slots, so a GPU backend keeps
// them in its memory, and greedy decoding picks each next token there too: only token ids cross per step
namespace cohear
{
    struct alignment_config;
    struct alignment_weights;
    struct model_config;
    struct model_weights;
    class thread_pool;

    class backend
    {
    public:
        virtual ~backend() = default;

        // the encoder over features (frames, mels) of the valid frames into `slot`; returns its output frames. The
        // blocks in `keep` also have their outputs copied to the host, and with `boundaries` (after
        // load_boundary_head) the word boundary head's logits (frames, 2) are computed on the device
        virtual int encode(int slot, const float *features, int frames, const tensor_probe *probe = nullptr,
            std::span<const layer_copy> keep = {}, std::vector<float> *boundaries = nullptr) = 0;
        // takes the word timestamp and word boundary heads to the device: the boundary head for encode to run, the
        // timestamp head for timestamp_log_probs. False where the backend does not (the CPU, whose caller runs the
        // heads on kept blocks) or could not
        [[nodiscard]] virtual bool load_alignment_heads(const alignment_config &, const alignment_weights &)
        {
            return false;
        }
        // the word timestamp head's log probabilities (rows, vocab) from its block's output (rows, hidden) on the
        // host; false when it did not run
        [[nodiscard]] virtual bool timestamp_log_probs(const float *, int, std::vector<float> &) { return false; }
        // one sequence per slot, in that order: projects their encoder outputs and empties the caches
        virtual void start(std::span<const int> slots, const tensor_probe *probe = nullptr) = 0;
        // runs the same number of tokens for each sequence in `live` (indices into the started sequences, tokens
        // grouped by sequence); next gets the most likely token after each one's last token. The probe sees
        // "logits" of each live sequence in order
        virtual void step(std::span<const int> live, std::span<const std::int32_t> tokens,
            std::span<std::int32_t> next, const tensor_probe *probe = nullptr) = 0;
        // waits for queued work (timing); false after a device failure, with the message in error()
        [[nodiscard]] virtual bool finish() { return true; }
        [[nodiscard]] virtual std::string error() const { return {}; }
        // a device failure happened: what was computed since is not to be used
        [[nodiscard]] virtual bool failed() const { return false; }
        // device memory held now and at most since the backend was made, in bytes (0 on the CPU)
        [[nodiscard]] virtual std::size_t device_memory() const { return 0; }
        [[nodiscard]] virtual std::size_t device_memory_peak() const { return 0; }
        // "cpu, 8 threads", "cuda, NVIDIA ..."
        [[nodiscard]] virtual std::string description() const = 0;
    };

    [[nodiscard]] std::unique_ptr<backend> make_cpu_backend(const model_config &config, const model_weights &weights,
        thread_pool &pool);

    // copies the weights to the GPU; the host copies are no longer needed after it. Empty (see error) without a
    // usable device or in a build without CUDA
    [[nodiscard]] std::unique_ptr<backend> make_cuda_backend(const model_config &config, const model_weights &weights,
        std::string &error);
}
