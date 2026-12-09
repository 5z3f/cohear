#include "model/backend.h"

#include "model/decoder.h"
#include "model/encoder.h"
#include "model/weights.h"
#include "util/thread_pool.h"

#include <format>

namespace cohear
{
    namespace
    {
        class cpu_backend final : public backend
        {
        public:
            cpu_backend(const model_config &config, const model_weights &weights, thread_pool &pool)
                : config_(config), pool_(pool), encoder_(config.encoder, weights.encoder),
                  decoder_(config.decoder, weights.decoder, config.max_length)
            {
            }

            int encode(int slot, const float *features, int frames, const tensor_probe *probe,
                std::span<const layer_copy> keep, std::vector<float> *) override
            {
                if (slots_.size() <= static_cast<std::size_t>(slot))
                    slots_.resize(static_cast<std::size_t>(slot) + 1);
                output &out = slots_[static_cast<std::size_t>(slot)];
                encoder_.forward(pool_, features, frames, out.data, probe, keep);
                out.frames = encoder::output_frames(frames);
                return out.frames;
            }

            void start(std::span<const int> slots, const tensor_probe *probe) override
            {
                std::vector<encoder_output> inputs;
                for (const int slot : slots)
                {
                    const output &out = slots_[static_cast<std::size_t>(slot)];
                    inputs.push_back({.data = out.data.data(), .frames = out.frames});
                }
                decoder_.start(pool_, inputs, config_.encoder.hidden, probe);
            }

            void step(std::span<const int> live, std::span<const std::int32_t> tokens, std::span<std::int32_t> next,
                const tensor_probe *probe) override
            {
                decoder_.step(pool_, live, tokens, logits_);
                const int vocab = config_.decoder.vocab;
                for (std::size_t j = 0; j < live.size(); ++j)
                {
                    const float *row = logits_.data() + j * static_cast<std::size_t>(vocab);
                    if (probe != nullptr)
                        (*probe)("logits", row, 1, vocab);
                    next[j] = argmax(row, vocab);
                }
            }

            [[nodiscard]] std::string description() const override
            {
                return std::format("cpu, {} threads", pool_.size());
            }

        private:
            struct output
            {
                std::vector<float> data;
                int frames = 0;
            };

            const model_config &config_;
            thread_pool &pool_;
            encoder encoder_;
            decoder decoder_;
            std::vector<output> slots_;
            std::vector<float> logits_;
        };
    }

    std::unique_ptr<backend> make_cpu_backend(const model_config &config, const model_weights &weights,
        thread_pool &pool)
    {
        return std::make_unique<cpu_backend>(config, weights, pool);
    }
}
