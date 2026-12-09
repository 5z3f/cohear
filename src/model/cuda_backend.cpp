#include "model/backend.h"

#include "cpu/ops.h"
#include "cuda/cuda.h"
#include "model/cuda_upload.h"
#include "model/weights.h"
#include "util/profile.h"

#include <algorithm>
#include <cstdint>
#include <format>

// the model on a CUDA GPU: the weights copied once, then encoder.cpp's and decoder.cpp's steps one for one as
// kernels on the device. Features come from the CPU; per decoding step only the token ids cross
// with COHEAR_PROFILE, waits for the GPU and charges the time since the last lap to `name`
#ifdef COHEAR_PROFILE
#define COHEAR_GPU_LAP(name) (static_cast<void>(::cohear::cuda::synchronize()), COHEAR_LAP(name))
#else
#define COHEAR_GPU_LAP(name) ((void)0)
#endif

namespace cohear
{
    namespace
    {
        struct encoder_layer
        {
            cuda::buffer norm_ff1;
            cuda::buffer norm_attention;
            cuda::buffer norm_conv;
            cuda::buffer norm_ff2;
            cuda::matrix ff1_gate_up;
            cuda::matrix ff1_down;
            cuda::matrix ff2_gate_up;
            cuda::matrix ff2_down;
            cuda::matrix qkv;
            cuda::matrix attention_out;
            cuda::buffer q_norm;
            cuda::buffer k_norm;
            cuda::matrix pointwise1;
            cuda::matrix pointwise2;
            cuda::buffer depthwise;
            cuda::buffer depthwise_bias;
        };

        struct boundary_block
        {
            int dilation = 1;
            cuda::buffer norm_weight;
            cuda::buffer norm_bias;
            cuda::matrix conv;
            cuda::matrix pointwise;
        };

        struct decoder_layer
        {
            cuda::buffer self_norm;
            cuda::matrix self_qkv;
            cuda::matrix self_out;
            cuda::buffer self_q_norm;
            cuda::buffer self_k_norm;
            cuda::buffer cross_norm;
            cuda::matrix cross_q;
            cuda::matrix cross_kv;
            cuda::matrix cross_out;
            cuda::buffer cross_q_norm;
            cuda::buffer cross_k_norm;
            cuda::buffer ffn_norm;
            cuda::matrix gate_up;
            cuda::matrix down;
        };

        [[nodiscard]] float *floats(cuda::buffer &b) noexcept
        {
            return b.as<float>();
        }

        [[nodiscard]] const float *floats(const cuda::buffer &b) noexcept
        {
            return b.as<float>();
        }

        // at least `count` floats
        float *scratch(cuda::buffer &b, std::size_t count)
        {
            static_cast<void>(b.reserve(count * sizeof(float)));
            return b.as<float>();
        }

        class cuda_backend final : public backend
        {
        public:
            explicit cuda_backend(const model_config &config) : config_(config) {}

            [[nodiscard]] bool load(const model_weights &weights, std::string &error)
            {
                bool ok = true;
                const encoder_weights &ew = weights.encoder;
                conv0_ = to_device(ew.conv0, ok);
                conv0_bias_ = to_device(ew.conv0_bias, ok);
                for (int b = 0; b < 2; ++b)
                {
                    depthwise_[b] = to_device(ew.depthwise[b], ok);
                    depthwise_bias_[b] = to_device(ew.depthwise_bias[b], ok);
                    pointwise_[b] = to_device(ew.pointwise[b], ok, error);
                }
                subsampling_out_ = to_device(ew.subsampling_out, ok, error);
                for (const encoder_layer_weights &w : ew.layers)
                {
                    encoder_layer &l = encoder_layers_.emplace_back();
                    l.norm_ff1 = to_device(w.norm_ff1, ok);
                    l.norm_attention = to_device(w.norm_attention, ok);
                    l.norm_conv = to_device(w.norm_conv, ok);
                    l.norm_ff2 = to_device(w.norm_ff2, ok);
                    l.ff1_gate_up = to_device(w.ff1_gate_up, ok, error);
                    l.ff1_down = to_device(w.ff1_down, ok, error);
                    l.ff2_gate_up = to_device(w.ff2_gate_up, ok, error);
                    l.ff2_down = to_device(w.ff2_down, ok, error);
                    l.qkv = to_device(w.qkv, ok, error);
                    l.attention_out = to_device(w.attention_out, ok, error);
                    l.q_norm = to_device(w.q_norm, ok);
                    l.k_norm = to_device(w.k_norm, ok);
                    l.pointwise1 = to_device(w.pointwise1, ok, error);
                    l.pointwise2 = to_device(w.pointwise2, ok, error);
                    l.depthwise = to_device(w.depthwise, ok);
                    l.depthwise_bias = to_device(w.depthwise_bias, ok);
                }
                encoder_final_norm_ = to_device(ew.final_norm, ok);

                const decoder_weights &dw = weights.decoder;
                embedding_ = to_device(dw.embedding, ok, error);
                bridge_ = to_device(dw.bridge, ok, error);
                for (const decoder_layer_weights &w : dw.layers)
                {
                    decoder_layer &l = decoder_layers_.emplace_back();
                    l.self_norm = to_device(w.self_norm, ok);
                    l.self_qkv = to_device(w.self_qkv, ok, error);
                    l.self_out = to_device(w.self_out, ok, error);
                    l.self_q_norm = to_device(w.self_q_norm, ok);
                    l.self_k_norm = to_device(w.self_k_norm, ok);
                    l.cross_norm = to_device(w.cross_norm, ok);
                    l.cross_q = to_device(w.cross_q, ok, error);
                    l.cross_kv = to_device(w.cross_kv, ok, error);
                    l.cross_out = to_device(w.cross_out, ok, error);
                    l.cross_q_norm = to_device(w.cross_q_norm, ok);
                    l.cross_k_norm = to_device(w.cross_k_norm, ok);
                    l.ffn_norm = to_device(w.ffn_norm, ok);
                    l.gate_up = to_device(w.gate_up, ok, error);
                    l.down = to_device(w.down, ok, error);
                }
                decoder_final_norm_ = to_device(dw.final_norm, ok);

                rope_table decoder_rope;
                decoder_rope.build(config_.max_length, config_.decoder.head_dim, config_.decoder.rope_theta);
                decoder_cos_ = to_device(decoder_rope.cos, ok);
                decoder_sin_ = to_device(decoder_rope.sin, ok);
                weight_bytes_ = cuda::memory_in_use();
                if (!cuda::synchronize() || !ok)
                {
                    if (error.empty())
                        error = cuda::error();
                    return false;
                }
                return true;
            }

            [[nodiscard]] bool load_alignment_heads(const alignment_config &config,
                const alignment_weights &weights) override
            {
                if (boundary_layer_ >= 0)
                    return true;
                if (config.boundary_layer < 0 || weights.blocks.empty())
                    return false;
                bool ok = true;
                std::string error;
                timestamp_head_ = to_device(weights.timestamp_head, ok, error);
                boundary_projection_ = to_device(weights.encoder_projection, ok, error);
                boundary_subframes_ = to_device(weights.subframe_embeddings, ok);
                boundary_mel_ = to_device(weights.mel_projection, ok, error);
                boundary_blocks_.clear();
                for (const boundary_block_weights &b : weights.blocks)
                {
                    boundary_block block;
                    block.dilation = b.dilation;
                    block.norm_weight = to_device(b.norm_weight, ok);
                    block.norm_bias = to_device(b.norm_bias, ok);
                    block.conv = to_device(b.conv, ok, error);
                    block.pointwise = to_device(b.pointwise, ok, error);
                    boundary_blocks_.push_back(std::move(block));
                }
                boundary_classifier_ = to_device(weights.classifier, ok, error);
                if (!ok || !cuda::synchronize())
                {
                    // the CPU runs the heads instead
                    timestamp_head_ = {};
                    boundary_blocks_.clear();
                    static_cast<void>(cuda::recover());
                    return false;
                }
                boundary_width_ = config.boundary_hidden;
                boundary_kernel_ = config.kernel;
                boundary_subsampling_ = config.subsampling;
                boundary_layer_ = config.boundary_layer;
                return true;
            }

            int encode(int slot, const float *features, int frames, const tensor_probe *probe,
                std::span<const layer_copy> keep, std::vector<float> *boundaries) override
            {
                const encoder_config &c = config_.encoder;
                const int rows = encoder::output_frames(frames);
                if (slots_.size() <= static_cast<std::size_t>(slot))
                    slots_.resize(static_cast<std::size_t>(slot) + 1);
                output &out = slots_[static_cast<std::size_t>(slot)];
                out.frames = rows;
                if (rows < 1)
                    return rows;
                ensure_encoder_rope(rows);
                COHEAR_LAP_START();
                float *x = scratch(out.data, static_cast<std::size_t>(rows) * c.hidden);
                cuda::upload_to(scratch(features_, static_cast<std::size_t>(frames) * c.mels), features,
                    static_cast<std::size_t>(frames) * c.mels * sizeof(float));
                subsample(frames, x);
                COHEAR_GPU_LAP("subsampling");
                show(probe, "subsampler", x, rows, c.hidden);
                for (std::size_t i = 0; i < encoder_layers_.size(); ++i)
                {
                    encoder_layer_forward(encoder_layers_[i], x, rows);
                    if (probe != nullptr)
                        show(probe, std::format("layer_{:02}", i), x, rows, c.hidden);
                    for (const layer_copy &copy : keep)
                    {
                        if (copy.layer != static_cast<int>(i))
                            continue;
                        copy.rows->resize(static_cast<std::size_t>(rows) * c.hidden);
                        if (!cuda::download(copy.rows->data(), x, copy.rows->size() * sizeof(float)))
                            copy.rows->clear();
                    }
                    if (boundaries != nullptr && boundary_layer_ == static_cast<int>(i))
                        boundary_head(x, rows, frames, *boundaries);
                }
                cuda::rms_norm(x, rows, c.hidden, c.hidden, floats(encoder_final_norm_), c.rms_eps, x, c.hidden);
                show(probe, "encoder_out", x, rows, c.hidden);
                return rows;
            }

            [[nodiscard]] bool timestamp_log_probs(const float *rows, int count, std::vector<float> &out) override
            {
                if (boundary_layer_ < 0 || count < 1)
                    return false;
                const int hidden = config_.encoder.hidden;
                const int vocab = timestamp_head_.n;
                float *in = scratch(timestamp_rows_, static_cast<std::size_t>(count) * hidden);
                cuda::upload_to(in, rows, static_cast<std::size_t>(count) * hidden * sizeof(float));
                float *logits = scratch(timestamp_logits_, static_cast<std::size_t>(count) * vocab);
                cuda::linear(in, count, hidden, timestamp_head_, logits, vocab);
                cuda::log_softmax_rows(logits, count, vocab);
                out.resize(static_cast<std::size_t>(count) * vocab);
                if (cuda::download(out.data(), logits, out.size() * sizeof(float)))
                    return true;
                out.clear();
                return false;
            }

            // the word boundary head (alignment.cpp's boundary_logits) on the block's output x (rows, hidden) and the
            // features still on the device, into `out` (frames, 2)
            void boundary_head(const float *x, int rows, int frames, std::vector<float> &out)
            {
                const encoder_config &c = config_.encoder;
                const int width = boundary_width_;
                const std::size_t size = static_cast<std::size_t>(frames) * width;
                float *projected = scratch(boundary_projected_, static_cast<std::size_t>(rows) * width);
                cuda::linear(x, rows, c.hidden, boundary_projection_, projected, width);
                float *taps = scratch(boundary_taps_, static_cast<std::size_t>(frames) *
                    std::max(5 * c.mels, boundary_kernel_ * width));
                float *h = scratch(boundary_x_, size);
                float *normed = scratch(boundary_normed_, size);
                float *convolved = scratch(boundary_convolved_, size);
                float *stats = scratch(boundary_stats_, 2);
                cuda::gather_taps(floats(features_), frames, c.mels, 5, 1, taps);
                cuda::linear(taps, frames, 5 * c.mels, boundary_mel_, normed, width);
                cuda::boundary_input(projected, floats(boundary_subframes_), normed, frames, boundary_subsampling_,
                    width, h);
                for (const boundary_block &block : boundary_blocks_)
                {
                    cuda::group_norm(h, frames, width, floats(block.norm_weight), floats(block.norm_bias), 1e-5f,
                        stats, normed);
                    cuda::gather_taps(normed, frames, width, boundary_kernel_, block.dilation, taps);
                    cuda::linear(taps, frames, boundary_kernel_ * width, block.conv, convolved, width);
                    cuda::gelu(convolved, size);
                    cuda::linear(convolved, frames, width, block.pointwise, h, width, 1.0f, 1.0f);
                }
                float *logits = scratch(boundary_logits_, static_cast<std::size_t>(frames) * 2);
                cuda::linear(h, frames, width, boundary_classifier_, logits, 2);
                out.resize(static_cast<std::size_t>(frames) * 2);
                if (!cuda::download(out.data(), logits, out.size() * sizeof(float)))
                    out.clear();
            }

            void start(std::span<const int> slots, const tensor_probe *probe) override
            {
                const decoder_config &c = config_.decoder;
                const int h = c.hidden;
                const int width = c.heads * c.head_dim;
                const int kv_width = c.kv_heads * c.head_dim;
                position_ = 0;
                // the encoder may have moved the scratch, and the sequences' buffers are reserved again below
                step_graph_.clear();
                step_key_.clear();
                if (sequences_.size() < slots.size())
                    sequences_.resize(slots.size());
                for (std::size_t s = 0; s < slots.size(); ++s)
                {
                    const output &in = slots_[static_cast<std::size_t>(slots[s])];
                    sequence &seq = sequences_[s];
                    seq.frames = in.frames;
                    seq.cross_kv.resize(decoder_layers_.size());
                    seq.self_k.resize(decoder_layers_.size());
                    seq.self_v.resize(decoder_layers_.size());
                    float *memory = scratch(memory_, static_cast<std::size_t>(in.frames) * h);
                    cuda::linear(floats(in.data), in.frames, config_.encoder.hidden, bridge_, memory, h);
                    if (s == 0)
                        show(probe, "projected", memory, in.frames, h);
                    for (std::size_t i = 0; i < decoder_layers_.size(); ++i)
                    {
                        float *kv = scratch(seq.cross_kv[i], static_cast<std::size_t>(in.frames) * 2 * width);
                        cuda::linear(memory, in.frames, h, decoder_layers_[i].cross_kv, kv, 2 * width);
                        cuda::rms_norm_heads(kv, in.frames, 2 * width, c.heads, c.head_dim,
                            floats(decoder_layers_[i].cross_k_norm), c.rms_eps);
                        static_cast<void>(scratch(seq.self_k[i], static_cast<std::size_t>(config_.max_length) * kv_width));
                        static_cast<void>(scratch(seq.self_v[i], static_cast<std::size_t>(config_.max_length) * kv_width));
                    }
                }
            }

            void step(std::span<const int> live, std::span<const std::int32_t> tokens, std::span<std::int32_t> next,
                const tensor_probe *probe) override
            {
                const decoder_config &c = config_.decoder;
                const int batch = static_cast<int>(live.size());
                if (batch == 0 || tokens.size() % live.size() != 0)
                    return;
                const int n = static_cast<int>(tokens.size() / live.size());
                const int rows = batch * n;
                const int start = position_;
                if (n <= 0 || start + n > config_.max_length)
                    return;
                const int h = c.hidden;
                const int q_width = c.heads * c.head_dim;
                const int qkv_width = q_width + 2 * c.kv_heads * c.head_dim;
                const auto size = [&](int cols) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols); };

                // the step's inputs on the device: its position, then the token ids
                input_.assign(1, start);
                input_.insert(input_.end(), tokens.begin(), tokens.end());
                auto *input = static_cast<std::int32_t *>(static_cast<void *>(scratch(ids_, input_.size())));
                cuda::upload_to(input, input_.data(), input_.size() * sizeof(std::int32_t));
                const step_buffers buffers{
                    .position = input,
                    .ids = input + 1,
                    .x = scratch(x_, size(h)),
                    .normed = scratch(normed_, size(h)),
                    .wide = scratch(wide_, size(std::max(qkv_width, 2 * c.intermediate))),
                    .mid = scratch(mid_, size(std::max(q_width, c.intermediate))),
                    .logits = scratch(logits_, static_cast<std::size_t>(batch) * c.vocab),
                    .best = static_cast<std::int32_t *>(static_cast<void *>(scratch(best_, live.size()))),
                };

                // a step of one token per sequence is recorded once and replayed: the kernels then go to the GPU with
                // one launch instead of one each. Recorded steps see the same pointers, so they are part of the key
                const bool replayable = n == 1 && probe == nullptr && graphs_;
                std::vector<std::uintptr_t> key(live.begin(), live.end());
                for (const void *pointer : {static_cast<const void *>(buffers.position), static_cast<const void *>(buffers.x),
                         static_cast<const void *>(buffers.normed), static_cast<const void *>(buffers.wide),
                         static_cast<const void *>(buffers.mid), static_cast<const void *>(buffers.logits),
                         static_cast<const void *>(buffers.best)})
                    key.push_back(reinterpret_cast<std::uintptr_t>(pointer));
                if (replayable && step_graph_.ready() && key == step_key_)
                    step_graph_.replay();
                else if (replayable && step_graph_.record())
                {
                    run_step(live, n, buffers, nullptr);
                    if (step_graph_.stop_recording())
                    {
                        step_key_ = std::move(key);
                        step_graph_.replay();
                    }
                }
                else
                    run_step(live, n, buffers, probe);
                position_ += n;
                static_cast<void>(cuda::download(next.data(), buffers.best, live.size() * sizeof(std::int32_t)));
            }

            // the device buffers of a decoding step
            struct step_buffers
            {
                const std::int32_t *position = nullptr;
                const std::int32_t *ids = nullptr;
                float *x = nullptr;
                float *normed = nullptr;
                float *wide = nullptr;
                float *mid = nullptr;
                float *logits = nullptr;
                std::int32_t *best = nullptr;
            };

            // the kernels of a decoding step: n tokens for each live sequence, from the position on the device to the
            // next token of each
            void run_step(std::span<const int> live, int n, const step_buffers &d, const tensor_probe *probe)
            {
                const decoder_config &c = config_.decoder;
                const int batch = static_cast<int>(live.size());
                const int rows = batch * n;
                const int h = c.hidden;
                const int heads = c.heads;
                const int kv_heads = c.kv_heads;
                const int head_dim = c.head_dim;
                const int q_width = heads * head_dim;
                const int kv_width = kv_heads * head_dim;
                const int qkv_width = q_width + 2 * kv_width;
                const float eps = c.rms_eps;
                float *x = d.x;
                float *normed = d.normed;
                float *wide = d.wide;
                float *mid = d.mid;
                COHEAR_LAP_START();
                cuda::embed(embedding_, d.ids, rows, x);
                COHEAR_GPU_LAP("dec embed");

                for (std::size_t i = 0; i < decoder_layers_.size(); ++i)
                {
                    const decoder_layer &w = decoder_layers_[i];

                    // causal self-attention; keys and values go to each sequence's cache at their positions
                    cuda::rms_norm(x, rows, h, h, floats(w.self_norm), eps, normed, h);
                    COHEAR_GPU_LAP("dec rms_norm");
                    cuda::linear_rows(normed, rows, h, w.self_qkv, wide, qkv_width);
                    COHEAR_GPU_LAP("dec qkv gemv");
                    cuda::rms_norm_heads(wide, rows, qkv_width, heads, head_dim, floats(w.self_q_norm), eps);
                    cuda::rms_norm_heads(wide + q_width, rows, qkv_width, kv_heads, head_dim, floats(w.self_k_norm), eps);
                    cuda::rope_at(wide, rows, qkv_width, heads, head_dim, floats(decoder_cos_), floats(decoder_sin_),
                        d.position, n);
                    cuda::rope_at(wide + q_width, rows, qkv_width, kv_heads, head_dim, floats(decoder_cos_),
                        floats(decoder_sin_), d.position, n);
                    COHEAR_GPU_LAP("dec qk norm + rope");
                    for (int b = 0; b < batch; ++b)
                    {
                        sequence &seq = sequences_[static_cast<std::size_t>(live[static_cast<std::size_t>(b)])];
                        const float *q = wide + static_cast<std::size_t>(b) * n * qkv_width;
                        float *keys = floats(seq.self_k[i]);
                        float *values = floats(seq.self_v[i]);
                        cuda::copy_rows_at(keys, kv_width, d.position, q + q_width, qkv_width, kv_width, n);
                        cuda::copy_rows_at(values, kv_width, d.position, q + q_width + kv_width, qkv_width, kv_width, n);
                        cuda::attention_at(q, qkv_width, keys, kv_width, values, kv_width,
                            mid + static_cast<std::size_t>(b) * n * q_width, q_width, n, config_.max_length, heads,
                            kv_heads, head_dim, d.position);
                    }
                    COHEAR_GPU_LAP("dec self attention");
                    cuda::linear_rows(mid, rows, q_width, w.self_out, x, h, 1.0f, 1.0f);
                    COHEAR_GPU_LAP("dec out gemv");

                    // cross-attention over each sequence's encoder frames
                    cuda::rms_norm(x, rows, h, h, floats(w.cross_norm), eps, normed, h);
                    COHEAR_GPU_LAP("dec rms_norm");
                    cuda::linear_rows(normed, rows, h, w.cross_q, wide, q_width);
                    COHEAR_GPU_LAP("dec cross q gemv");
                    cuda::rms_norm_heads(wide, rows, q_width, heads, head_dim, floats(w.cross_q_norm), eps);
                    COHEAR_GPU_LAP("dec qk norm + rope");
                    for (int b = 0; b < batch; ++b)
                    {
                        const sequence &seq = sequences_[static_cast<std::size_t>(live[static_cast<std::size_t>(b)])];
                        const float *kv = floats(seq.cross_kv[i]);
                        cuda::attention(wide + static_cast<std::size_t>(b) * n * q_width, q_width, kv, 2 * q_width,
                            kv + q_width, 2 * q_width, mid + static_cast<std::size_t>(b) * n * q_width, q_width, n,
                            seq.frames, heads, heads, head_dim, -1);
                    }
                    COHEAR_GPU_LAP("dec cross attention");
                    cuda::linear_rows(mid, rows, q_width, w.cross_out, x, h, 1.0f, 1.0f);
                    COHEAR_GPU_LAP("dec out gemv");

                    // feed-forward
                    cuda::rms_norm(x, rows, h, h, floats(w.ffn_norm), eps, normed, h);
                    COHEAR_GPU_LAP("dec rms_norm");
                    cuda::linear_rows(normed, rows, h, w.gate_up, wide, 2 * c.intermediate);
                    COHEAR_GPU_LAP("dec ff gate_up gemv");
                    cuda::swiglu(wide, rows, c.intermediate, 2 * c.intermediate, mid, c.intermediate);
                    COHEAR_GPU_LAP("dec swiglu");
                    cuda::linear_rows(mid, rows, c.intermediate, w.down, x, h, 1.0f, 1.0f);
                    COHEAR_GPU_LAP("dec ff down gemv");
                }

                // only each sequence's last token needs logits: rows n - 1, 2n - 1, ...
                cuda::rms_norm(x + static_cast<std::size_t>(n - 1) * h, batch, h, n * h, floats(decoder_final_norm_), eps,
                    normed, h);
                COHEAR_GPU_LAP("dec misc");
                cuda::linear_rows(normed, batch, h, embedding_, d.logits, c.vocab);
                COHEAR_GPU_LAP("dec logits gemv");
                cuda::argmax_rows(d.logits, batch, c.vocab, d.best);
                if (probe != nullptr)
                {
                    for (int b = 0; b < batch; ++b)
                        show(probe, "logits", d.logits + static_cast<std::size_t>(b) * c.vocab, 1, c.vocab);
                }
            }

            [[nodiscard]] bool finish() override
            {
                return cuda::synchronize();
            }

            [[nodiscard]] std::string error() const override
            {
                return cuda::error();
            }

            [[nodiscard]] std::size_t device_memory() const override
            {
                return cuda::memory_in_use();
            }

            [[nodiscard]] std::size_t device_memory_peak() const override
            {
                return cuda::peak_memory();
            }

            [[nodiscard]] bool failed() const override
            {
                return !cuda::error().empty();
            }

            [[nodiscard]] std::string description() const override
            {
                return std::format("cuda, {}, {:.0f} MB of weights", cuda::device_description(),
                    static_cast<double>(weight_bytes_) / (1024.0 * 1024.0));
            }

        private:
            struct output
            {
                cuda::buffer data;
                int frames = 0;
            };

            struct sequence
            {
                int frames = 0;
                // per layer: cross keys then values (frames, 2 * heads * head_dim) and the self-attention cache in rows
                // (max_length, kv_heads * head_dim)
                std::vector<cuda::buffer> cross_kv;
                std::vector<cuda::buffer> self_k;
                std::vector<cuda::buffer> self_v;
            };

            // a copy for the probe, which reads host memory
            void show(const tensor_probe *probe, std::string_view name, const float *data, int rows, int cols)
            {
                if (probe == nullptr)
                    return;
                host_.resize(static_cast<std::size_t>(rows) * cols);
                if (cuda::download(host_.data(), data, host_.size() * sizeof(float)))
                    (*probe)(name, host_.data(), rows, cols);
            }

            void ensure_encoder_rope(int rows)
            {
                if (encoder_rope_positions_ >= rows)
                    return;
                rope_table table;
                table.build(std::max(rows, 512), config_.encoder.head_dim, config_.encoder.rope_theta);
                bool ok = true;
                encoder_cos_ = to_device(table.cos, ok);
                encoder_sin_ = to_device(table.sin, ok);
                encoder_rope_positions_ = ok ? table.positions() : 0;
            }

            [[nodiscard]] static int halved(int length) noexcept
            {
                return length <= 0 ? 0 : (length - 1) / 2 + 1;
            }

            void subsample(int frames, float *out)
            {
                const encoder_config &c = config_.encoder;
                const int channels = c.subsampling_channels;
                const int t1 = halved(frames);
                const int f1 = halved(c.mels);
                float *a = scratch(plane_a_, static_cast<std::size_t>(t1) * f1 * channels);
                float *b = scratch(plane_b_, static_cast<std::size_t>(halved(t1)) * halved(f1) * channels);
                cuda::subsample_conv0_silu(floats(features_), frames, c.mels, floats(conv0_), floats(conv0_bias_), channels, a);
                int time = t1;
                int freq = f1;
                for (int block = 0; block < 2; ++block)
                {
                    cuda::depthwise_3x3_s2(a, time, freq, channels, floats(depthwise_[block]),
                        floats(depthwise_bias_[block]), b);
                    time = halved(time);
                    freq = halved(freq);
                    const int positions = time * freq;
                    cuda::linear(b, positions, channels, pointwise_[block], a, channels);
                    cuda::silu(a, static_cast<std::size_t>(positions) * channels);
                }
                const int flat = channels * freq;
                float *mid = scratch(mid_, static_cast<std::size_t>(time) * flat);
                cuda::flatten_channels(a, time, freq, channels, mid);
                cuda::linear(mid, time, flat, subsampling_out_, out, c.hidden);
            }

            void encoder_layer_forward(const encoder_layer &w, float *x, int rows)
            {
                const encoder_config &c = config_.encoder;
                const int h = c.hidden;
                const int inter = c.intermediate;
                const float eps = c.rms_eps;
                const auto size = [&](int cols) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols); };
                float *normed = scratch(normed_, size(h));
                float *wide = scratch(wide_, size(std::max(3 * h, 2 * inter)));
                float *mid = scratch(mid_, size(std::max(h, inter)));

                const auto feed_forward = [&](const cuda::buffer &norm, const cuda::matrix &gate_up,
                                              const cuda::matrix &down) {
                    cuda::rms_norm(x, rows, h, h, floats(norm), eps, normed, h);
                    COHEAR_GPU_LAP("rms_norm");
                    cuda::linear(normed, rows, h, gate_up, wide, 2 * inter);
                    COHEAR_GPU_LAP("ff gate_up gemm");
                    cuda::swiglu(wide, rows, inter, 2 * inter, mid, inter);
                    COHEAR_GPU_LAP("swiglu");
                    cuda::linear(mid, rows, inter, down, x, h, c.feed_forward_scale, 1.0f);
                    COHEAR_GPU_LAP("ff down gemm");
                };

                feed_forward(w.norm_ff1, w.ff1_gate_up, w.ff1_down);

                cuda::rms_norm(x, rows, h, h, floats(w.norm_attention), eps, normed, h);
                COHEAR_GPU_LAP("rms_norm");
                cuda::linear(normed, rows, h, w.qkv, wide, 3 * h);
                COHEAR_GPU_LAP("qkv gemm");
                cuda::rms_norm_heads(wide, rows, 3 * h, c.heads, c.head_dim, floats(w.q_norm), eps);
                cuda::rms_norm_heads(wide + h, rows, 3 * h, c.heads, c.head_dim, floats(w.k_norm), eps);
                cuda::rope(wide, rows, 3 * h, c.heads, c.head_dim, floats(encoder_cos_), floats(encoder_sin_), 0, rows);
                cuda::rope(wide + h, rows, 3 * h, c.heads, c.head_dim, floats(encoder_cos_), floats(encoder_sin_), 0, rows);
                COHEAR_GPU_LAP("qk norm + rope");
                cuda::attention(wide, 3 * h, wide + h, 3 * h, wide + 2 * h, 3 * h, mid, h, rows, rows, c.heads, c.heads,
                    c.head_dim, -1);
                COHEAR_GPU_LAP("attention");
                cuda::linear(mid, rows, h, w.attention_out, x, h, 1.0f, 1.0f);
                COHEAR_GPU_LAP("attention out gemm");

                cuda::rms_norm(x, rows, h, h, floats(w.norm_conv), eps, normed, h);
                COHEAR_GPU_LAP("rms_norm");
                cuda::linear(normed, rows, h, w.pointwise1, wide, 2 * h);
                COHEAR_GPU_LAP("conv pw1 gemm");
                cuda::glu(wide, rows, h, 2 * h, mid, h);
                COHEAR_GPU_LAP("glu");
                cuda::depthwise_time_silu(mid, rows, h, floats(w.depthwise), floats(w.depthwise_bias), c.conv_kernel,
                    normed);
                COHEAR_GPU_LAP("conv depthwise");
                cuda::linear(normed, rows, h, w.pointwise2, x, h, 1.0f, 1.0f);
                COHEAR_GPU_LAP("conv pw2 gemm");

                feed_forward(w.norm_ff2, w.ff2_gate_up, w.ff2_down);
            }

            const model_config &config_;
            std::size_t weight_bytes_ = 0;

            cuda::buffer conv0_;
            cuda::buffer conv0_bias_;
            cuda::buffer depthwise_[2];
            cuda::buffer depthwise_bias_[2];
            cuda::matrix pointwise_[2];
            cuda::matrix subsampling_out_;
            std::vector<encoder_layer> encoder_layers_;
            cuda::buffer encoder_final_norm_;
            cuda::buffer encoder_cos_;
            cuda::buffer encoder_sin_;
            int encoder_rope_positions_ = 0;

            cuda::matrix embedding_;
            cuda::matrix bridge_;
            std::vector<decoder_layer> decoder_layers_;
            cuda::buffer decoder_final_norm_;
            cuda::buffer decoder_cos_;
            cuda::buffer decoder_sin_;

            // the word boundary head, from the first request for word timestamps (layer -1 until then)
            int boundary_layer_ = -1;
            cuda::matrix timestamp_head_;
            int boundary_width_ = 0;
            int boundary_kernel_ = 0;
            int boundary_subsampling_ = 0;
            cuda::matrix boundary_projection_;
            cuda::buffer boundary_subframes_;
            cuda::matrix boundary_mel_;
            std::vector<boundary_block> boundary_blocks_;
            cuda::matrix boundary_classifier_;

            std::vector<output> slots_;
            std::vector<sequence> sequences_;
            int position_ = 0;

            // scratch, grown as needed
            cuda::buffer features_;
            cuda::buffer plane_a_;
            cuda::buffer plane_b_;
            cuda::buffer memory_;
            cuda::buffer x_;
            cuda::buffer normed_;
            cuda::buffer wide_;
            cuda::buffer mid_;
            cuda::buffer logits_;
            cuda::buffer ids_;
            cuda::buffer best_;
            cuda::buffer boundary_projected_;
            cuda::buffer boundary_taps_;
            cuda::buffer boundary_x_;
            cuda::buffer boundary_normed_;
            cuda::buffer boundary_convolved_;
            cuda::buffer boundary_stats_;
            cuda::buffer boundary_logits_;
            cuda::buffer timestamp_rows_;
            cuda::buffer timestamp_logits_;
            std::vector<float> host_;
            std::vector<std::int32_t> input_;

            // the recorded one-token step and what it was recorded for (the live sequences and the buffers). Off when
            // profiling, which waits for the GPU between kernels
#ifdef COHEAR_PROFILE
            bool graphs_ = false;
#else
            bool graphs_ = true;
#endif
            cuda::graph step_graph_;
            std::vector<std::uintptr_t> step_key_;
        };
    }

    std::unique_ptr<backend> make_cuda_backend(const model_config &config, const model_weights &weights,
        std::string &error)
    {
        if (!cuda::recover())
        {
            error = cuda::error() + " (the GPU failed: restart the process)";
            return nullptr;
        }
        if (!cuda::init())
        {
            error = cuda::error();
            return nullptr;
        }
        cuda::reset_peak();
        auto out = std::make_unique<cuda_backend>(config);
        if (!out->load(weights, error))
            return nullptr;
        return out;
    }
}
