#include "model/weights.h"

#include "io/safetensors.h"
#include "util/json.h"

#include <cmath>
#include <format>
#include <initializer_list>

namespace cohear
{
    namespace
    {
        // tensor reads that keep the first failure and hand out empty data after it, so loading reads straight
        // through and checks once at the end
        class tensor_reader
        {
        public:
            tensor_reader(const safetensors &file, weight_format format) : file_(file), format_(format) {}

            [[nodiscard]] bool ok() const noexcept { return !failed_; }
            [[nodiscard]] const error &failure() const noexcept { return error_; }

            [[nodiscard]] std::vector<float> f32(const std::string &name, std::initializer_list<std::int64_t> shape)
            {
                if (failed_)
                    return {};
                auto values = file_.f32(name, shape);
                file_.release(name);
                if (!values)
                {
                    fail(values.error());
                    return {};
                }
                return std::move(*values);
            }

            [[nodiscard]] std::span<const std::uint16_t> bf16(const std::string &name,
                std::initializer_list<std::int64_t> shape)
            {
                if (failed_)
                    return {};
                auto values = file_.bf16(name, shape);
                if (!values)
                {
                    fail(values.error());
                    return {};
                }
                in_use_.push_back(name);
                return *values;
            }

            // the bf16 tensors handed out so far are copied: drop them from memory
            void release_used() noexcept
            {
                for (const std::string &name : in_use_)
                    file_.release(name);
                in_use_.clear();
            }

            // rows of every named (n_i, k) matrix stacked into one; biases stacked the same way when given
            [[nodiscard]] packed_matrix linear(std::initializer_list<std::pair<std::string, std::int64_t>> parts, int k,
                std::initializer_list<std::string> biases = {})
            {
                std::vector<std::span<const std::uint16_t>> rows;
                for (const auto &[name, n] : parts)
                    rows.push_back(bf16(name, {n, k}));
                if (failed_)
                    return {};
                packed_matrix w = convert(packed_matrix::from_bf16(rows, k));
                release_used();
                if (biases.size() != 0)
                {
                    std::vector<float> bias;
                    auto n = parts.begin();
                    for (const std::string &name : biases)
                    {
                        const std::vector<float> part = f32(name, {(n++)->second});
                        bias.insert(bias.end(), part.begin(), part.end());
                    }
                    w.set_bias(std::move(bias));
                }
                return w;
            }

            // a 1x1 convolution (n, k, 1[, 1]) is a linear layer
            [[nodiscard]] packed_matrix pointwise(const std::string &name, int n, int k, bool conv2d)
            {
                const std::span<const std::uint16_t> rows =
                    conv2d ? bf16(name + ".weight", {n, k, 1, 1}) : bf16(name + ".weight", {n, k, 1});
                if (failed_)
                    return {};
                packed_matrix w = convert(packed_matrix::from_bf16(rows, k));
                release_used();
                w.set_bias(f32(name + ".bias", {n}));
                return w;
            }

        private:
            [[nodiscard]] packed_matrix convert(packed_matrix w) const
            {
                return format_ == weight_format::int8 ? w.quantized() : w;
            }

            void fail(const error &e)
            {
                if (!failed_)
                    error_ = e;
                failed_ = true;
            }

            const safetensors &file_;
            weight_format format_;
            std::vector<std::string> in_use_;
            bool failed_ = false;
            error error_;
        };

        // a (channels, 1, kt, kf) kernel as (kt, kf, channels)
        [[nodiscard]] std::vector<float> channels_last(const std::vector<float> &kernel, int channels, int taps)
        {
            if (kernel.empty())
                return {};
            std::vector<float> out(kernel.size());
            for (int c = 0; c < channels; ++c)
            {
                for (int t = 0; t < taps; ++t)
                    out[static_cast<std::size_t>(t * channels + c)] = kernel[static_cast<std::size_t>(c * taps + t)];
            }
            return out;
        }

        void load_encoder_layer(tensor_reader &read, const encoder_config &c, int index, encoder_layer_weights &w)
        {
            const std::string p = std::format("encoder.layers.{}.", index);
            const int h = c.hidden;
            const int f = c.intermediate;
            w.norm_ff1 = read.f32(p + "norm_feed_forward1.weight", {h});
            w.norm_attention = read.f32(p + "norm_self_att.weight", {h});
            w.norm_conv = read.f32(p + "norm_conv.weight", {h});
            w.norm_ff2 = read.f32(p + "norm_feed_forward2.weight", {h});
            for (int ff = 1; ff <= 2; ++ff)
            {
                const std::string q = std::format("{}feed_forward{}.", p, ff);
                packed_matrix gate_up = read.linear({{q + "gate_proj.weight", f}, {q + "up_proj.weight", f}}, h,
                    {q + "gate_proj.bias", q + "up_proj.bias"});
                packed_matrix down = read.linear({{q + "down_proj.weight", h}}, f, {q + "down_proj.bias"});
                (ff == 1 ? w.ff1_gate_up : w.ff2_gate_up) = std::move(gate_up);
                (ff == 1 ? w.ff1_down : w.ff2_down) = std::move(down);
            }
            const std::string a = p + "self_attn.";
            w.qkv = read.linear({{a + "linear_q.weight", h}, {a + "linear_k.weight", h}, {a + "linear_v.weight", h}}, h);
            w.attention_out = read.linear({{a + "linear_out.weight", h}}, h, {a + "linear_out.bias"});
            w.q_norm = read.f32(a + "q_norm.weight", {c.head_dim});
            w.k_norm = read.f32(a + "k_norm.weight", {c.head_dim});

            const std::string v = p + "conv.";
            w.pointwise1 = read.pointwise(v + "pointwise_conv1", 2 * h, h, false);
            w.pointwise2 = read.pointwise(v + "pointwise_conv2", h, h, false);
            const std::vector<float> kernel = read.f32(v + "depthwise_conv.weight", {h, 1, c.conv_kernel});
            const std::vector<float> bias = read.f32(v + "depthwise_conv.bias", {h});
            const std::vector<float> scale = read.f32(v + "batch_norm.weight", {h});
            const std::vector<float> shift = read.f32(v + "batch_norm.bias", {h});
            const std::vector<float> mean = read.f32(v + "batch_norm.running_mean", {h});
            const std::vector<float> var = read.f32(v + "batch_norm.running_var", {h});
            if (!read.ok())
                return;
            // eval-mode batch norm (eps 1e-5) folded into the depthwise convolution before it
            w.depthwise = channels_last(kernel, h, c.conv_kernel);
            w.depthwise_bias.resize(static_cast<std::size_t>(h));
            for (std::size_t ch = 0; ch < static_cast<std::size_t>(h); ++ch)
            {
                const double s = scale[ch] / std::sqrt(static_cast<double>(var[ch]) + 1e-5);
                for (int t = 0; t < c.conv_kernel; ++t)
                {
                    float &k = w.depthwise[static_cast<std::size_t>(t) * h + ch];
                    k = static_cast<float>(k * s);
                }
                w.depthwise_bias[ch] = static_cast<float>((bias[ch] - mean[ch]) * s + shift[ch]);
            }
        }

        void load_decoder_layer(tensor_reader &read, const decoder_config &c, int index, decoder_layer_weights &w)
        {
            const std::string p = std::format("transf_decoder._decoder.layers.{}.", index);
            const int h = c.hidden;
            const int q_width = c.heads * c.head_dim;
            const int kv_width = c.kv_heads * c.head_dim;
            w.self_norm = read.f32(p + "self_norm.weight", {h});
            const std::string s = p + "self_attention.";
            w.self_qkv = read.linear({{s + "q_proj.weight", q_width}, {s + "k_proj.weight", kv_width},
                                         {s + "v_proj.weight", kv_width}},
                h);
            w.self_out = read.linear({{s + "o_proj.weight", h}}, q_width);
            w.self_q_norm = read.f32(s + "q_norm.weight", {c.head_dim});
            w.self_k_norm = read.f32(s + "k_norm.weight", {c.head_dim});

            w.cross_norm = read.f32(p + "cross_norm.weight", {h});
            const std::string x = p + "cross_attention.";
            w.cross_q = read.linear({{x + "q_proj.weight", q_width}}, h);
            w.cross_kv = read.linear({{x + "k_proj.weight", q_width}, {x + "v_proj.weight", q_width}}, h);
            w.cross_out = read.linear({{x + "o_proj.weight", h}}, q_width);
            w.cross_q_norm = read.f32(x + "q_norm.weight", {c.head_dim});
            w.cross_k_norm = read.f32(x + "k_norm.weight", {c.head_dim});

            w.ffn_norm = read.f32(p + "ffn_norm.weight", {h});
            w.gate_up = read.linear({{p + "ffn.gate_proj.weight", c.intermediate}, {p + "ffn.up_proj.weight", c.intermediate}}, h);
            w.down = read.linear({{p + "ffn.down_proj.weight", h}}, c.intermediate);
        }

        [[nodiscard]] float number_or(const json::value *object, std::string_view key, float otherwise)
        {
            const json::value *v = object != nullptr ? object->find(key) : nullptr;
            return v != nullptr ? static_cast<float>(v->as_number(otherwise)) : otherwise;
        }

        [[nodiscard]] int int_or(const json::value *object, std::string_view key, int otherwise)
        {
            const json::value *v = object != nullptr ? object->find(key) : nullptr;
            return v != nullptr ? static_cast<int>(v->as_int(otherwise)) : otherwise;
        }

        [[nodiscard]] double rope_theta(const json::value *object, double otherwise)
        {
            const json::value *rope = object != nullptr ? object->find("rope_parameters") : nullptr;
            const json::value *theta = rope != nullptr ? rope->find("rope_theta") : nullptr;
            return theta != nullptr ? theta->as_number(otherwise) : otherwise;
        }
    }

    result<model_config> load_config(const std::filesystem::path &model_dir)
    {
        std::string why;
        const auto config = json::parse_file(model_dir / "config.json", &why);
        if (!config)
            return std::unexpected(error{why});
        const auto processor = json::parse_file(model_dir / "processor_config.json", &why);
        if (!processor)
            return std::unexpected(error{why});
        if (const json::value *type = config->find("model_type"); type == nullptr || type->as_string() != "cohere_asr_v2")
            return std::unexpected(error{std::format("{}: not a cohere_asr_v2 model", model_dir.string())});

        model_config out;
        const json::value *enc = config->find("encoder_config");
        encoder_config &e = out.encoder;
        e.hidden = int_or(enc, "hidden_size", e.hidden);
        e.layers = int_or(enc, "num_hidden_layers", e.layers);
        e.heads = int_or(enc, "num_attention_heads", e.heads);
        e.head_dim = e.hidden / e.heads;
        e.intermediate = int_or(enc, "intermediate_size", e.intermediate);
        e.conv_kernel = int_or(enc, "conv_kernel_size", e.conv_kernel);
        e.subsampling_channels = int_or(enc, "subsampling_conv_channels", e.subsampling_channels);
        e.mels = int_or(enc, "num_mel_bins", e.mels);
        e.rms_eps = number_or(enc, "rms_norm_eps", e.rms_eps);
        e.rope_theta = rope_theta(enc, e.rope_theta);
        e.feed_forward_scale = number_or(enc, "feed_forward_residual_scale", e.feed_forward_scale);
        const int factor = int_or(enc, "subsampling_factor", 8);
        if (int_or(enc, "subsampling_conv_kernel_size", 3) != 3 || int_or(enc, "subsampling_conv_stride", 2) != 2 ||
            factor != 8)
            return std::unexpected(error{"unsupported subsampling (cohear implements 3 stride-2 3x3 convolutions)"});

        const json::value *dec = config->find("decoder_config");
        decoder_config &d = out.decoder;
        d.vocab = int_or(dec, "vocab_size", d.vocab);
        d.hidden = int_or(dec, "hidden_size", d.hidden);
        d.layers = int_or(dec, "num_hidden_layers", d.layers);
        d.heads = int_or(dec, "num_attention_heads", d.heads);
        d.kv_heads = int_or(dec, "num_key_value_heads", d.kv_heads);
        d.head_dim = int_or(dec, "head_dim", d.hidden / d.heads);
        d.intermediate = int_or(dec, "intermediate_size", d.intermediate);
        d.rms_eps = number_or(dec, "rms_norm_eps", d.rms_eps);
        d.rope_theta = rope_theta(dec, d.rope_theta);
        d.max_positions = int_or(dec, "max_position_embeddings", d.max_positions);
        out.eos_token = int_or(&*config, "eos_token_id", out.eos_token);
        if (const json::value *head = config->find("alignment_head_config"); head != nullptr && head->is_object())
        {
            out.alignment.timestamp_layer = int_or(head, "word_timestamp_layer", -1);
            out.alignment.vocab = int_or(head, "vocab_size", 0);
            out.alignment.subsampling = int_or(&*processor, "subsampling_factor", factor);
            if (out.alignment.timestamp_layer >= e.layers || out.alignment.vocab < 2 || out.alignment.subsampling != factor)
                out.alignment.timestamp_layer = -1;
            alignment_config &a = out.alignment;
            a.boundary_layer = int_or(head, "word_boundary_layer", -1);
            a.boundary_hidden = int_or(head, "hidden_size", a.boundary_hidden);
            a.kernel = int_or(head, "kernel_size", a.kernel);
            if (const json::value *dilations = head->find("word_boundary_dilations"))
            {
                for (const json::value &dilation : dilations->as_array())
                    a.dilations.push_back(static_cast<int>(dilation.as_int(1)));
            }
            a.window_frames = int_or(&*processor, "word_boundary_window_frames", a.window_frames);
            // a double, as the processor computes with it
            if (const json::value *penalty = processor->find("word_boundary_penalty"))
                a.penalty = penalty->as_number(a.penalty);
            a.min_duration_frames = int_or(&*processor, "word_boundary_min_duration_frames", a.min_duration_frames);
            const json::value *act = head->find("hidden_act");
            const bool gelu = act == nullptr || act->as_string() == "gelu";
            if (a.boundary_layer < 0 || a.boundary_layer >= e.layers || a.dilations.empty() || a.kernel % 2 == 0 ||
                a.boundary_hidden < 1 || !gelu)
                a.boundary_layer = -1;
        }

        if (const auto generation = json::parse_file(model_dir / "generation_config.json"))
            out.max_length = int_or(&*generation, "max_length", out.max_length);
        out.max_length = std::min(out.max_length, d.max_positions);

        const json::value *fe = processor->find("feature_extractor");
        feature_config &f = out.features;
        f.sample_rate = int_or(fe, "sampling_rate", f.sample_rate);
        f.n_mels = int_or(fe, "feature_size", f.n_mels);
        f.n_fft = int_or(fe, "n_fft", f.n_fft);
        f.win_length = int_or(fe, "win_length", f.win_length);
        f.hop_length = int_or(fe, "hop_length", f.hop_length);
        f.preemphasis = number_or(fe, "preemphasis", f.preemphasis);
        f.dither = number_or(fe, "dither", f.dither);
        out.max_clip_seconds = number_or(fe, "max_audio_clip_s", out.max_clip_seconds);
        out.boundary_search_seconds = number_or(fe, "overlap_chunk_second", out.boundary_search_seconds);
        out.min_energy_window_samples = int_or(fe, "min_energy_window_samples", out.min_energy_window_samples);
        if (f.n_mels != e.mels || f.n_fft < 2 || (f.n_fft & (f.n_fft - 1)) != 0 || f.win_length > f.n_fft)
            return std::unexpected(error{"unsupported feature extractor settings"});

        if (const json::value *prompt = processor->find("prompt_template"))
        {
            for (const json::value &piece : prompt->as_array())
                out.prompt_template.push_back(piece.as_string());
        }
        if (const json::value *slots = processor->find("prompt_slots"))
        {
            if (const json::value *language = slots->find("language"))
            {
                if (const json::value *values = language->find("values"))
                {
                    for (const json::value &code : values->as_array())
                        out.languages.push_back(code.as_string());
                }
                if (const json::value *automatic = language->find("auto"); automatic != nullptr && automatic->is_string())
                    out.auto_language = automatic->as_string();
            }
        }
        if (out.prompt_template.empty())
            return std::unexpected(error{"processor_config.json has no prompt_template"});
        return out;
    }

    result<alignment_weights> load_alignment_weights(const safetensors &file, const model_config &config)
    {
        const alignment_config &a = config.alignment;
        if (a.timestamp_layer < 0)
            return std::unexpected(error{"the model has no word timestamp head"});
        tensor_reader read(file, weight_format::bf16);
        const std::string name = std::format("aux_ctc.heads.{}.net.1.", a.timestamp_layer);
        const auto rows = read.bf16(name + "weight", {a.vocab, config.encoder.hidden, 1});
        alignment_weights out;
        if (read.ok())
            out.timestamp_head = packed_matrix::from_bf16(rows, config.encoder.hidden);
        std::vector<float> bias = read.f32(name + "bias", {a.vocab});
        read.release_used();
        if (!read.ok())
            return std::unexpected(read.failure());
        out.timestamp_head.set_bias(std::move(bias));
        if (a.boundary_layer < 0)
            return out;

        // a Conv1d weight (out, in, kernel) as a linear layer over the input's (kernel, in) rows
        const auto convolution = [&](const std::string &prefix, int out_channels, int in_channels, int kernel) {
            const std::vector<float> w = read.f32(prefix + "weight", {out_channels, in_channels, kernel});
            std::vector<float> rows(w.size());
            for (int o = 0; o < out_channels && !w.empty(); ++o)
            {
                for (int i = 0; i < in_channels; ++i)
                {
                    for (int k = 0; k < kernel; ++k)
                    {
                        rows[(static_cast<std::size_t>(o) * kernel + k) * in_channels + i] =
                            w[(static_cast<std::size_t>(o) * in_channels + i) * kernel + k];
                    }
                }
            }
            // the values are bfloat16 to begin with: rounding them back is exact
            packed_matrix m = packed_matrix::from_f32(rows, in_channels * kernel);
            m.set_bias(read.f32(prefix + "bias", {out_channels}));
            return m;
        };
        const std::string b = "aux_ctc.boundary_head.";
        const int width = a.boundary_hidden;
        const int hidden = config.encoder.hidden;
        out.encoder_projection = packed_matrix::from_f32(read.f32(b + "enc_proj.weight", {width, hidden}), hidden);
        out.encoder_projection.set_bias(read.f32(b + "enc_proj.bias", {width}));
        out.subframe_embeddings = read.f32(b + "sub", {a.subsampling, width});
        out.mel_projection = convolution(b + "mel_proj.", width, config.encoder.mels, 5);
        for (std::size_t i = 0; i < a.dilations.size(); ++i)
        {
            const std::string p = std::format("{}blocks.{}.", b, i);
            boundary_block_weights block;
            block.dilation = a.dilations[i];
            block.norm_weight = read.f32(p + "norm.weight", {width});
            block.norm_bias = read.f32(p + "norm.bias", {width});
            block.conv = convolution(p + "conv.", width, width, a.kernel);
            block.pointwise = convolution(p + "pw.", width, width, 1);
            out.blocks.push_back(std::move(block));
        }
        out.classifier = convolution(b + "out.", 2, width, 1);
        if (!read.ok())
            return std::unexpected(read.failure());
        return out;
    }

    result<model_weights> load_weights(const safetensors &file, const model_config &config, weight_format format)
    {
        tensor_reader read(file, format);
        model_weights out;
        const encoder_config &e = config.encoder;
        const decoder_config &d = config.decoder;
        const int ch = e.subsampling_channels;

        encoder_weights &enc = out.encoder;
        enc.conv0 = channels_last(read.f32("encoder.pre_encode.conv.0.weight", {ch, 1, 3, 3}), ch, 9);
        enc.conv0_bias = read.f32("encoder.pre_encode.conv.0.bias", {ch});
        // torch.nn.Sequential indices: 0 conv, 1 act, then (depthwise, pointwise, act) at 2-4 and 5-7
        for (int i = 0; i < 2; ++i)
        {
            const int index = 2 + 3 * i;
            enc.depthwise[i] = channels_last(read.f32(std::format("encoder.pre_encode.conv.{}.weight", index), {ch, 1, 3, 3}), ch, 9);
            enc.depthwise_bias[i] = read.f32(std::format("encoder.pre_encode.conv.{}.bias", index), {ch});
            enc.pointwise[i] = read.pointwise(std::format("encoder.pre_encode.conv.{}", index + 1), ch, ch, true);
        }
        const int flat = ch * (e.mels >> e.subsampling_layers);
        enc.subsampling_out = read.linear({{"encoder.pre_encode.out.weight", e.hidden}}, flat, {"encoder.pre_encode.out.bias"});
        enc.layers.resize(static_cast<std::size_t>(e.layers));
        for (int i = 0; i < e.layers && read.ok(); ++i)
            load_encoder_layer(read, e, i, enc.layers[static_cast<std::size_t>(i)]);
        enc.final_norm = read.f32("encoder.final_norm.weight", {e.hidden});

        decoder_weights &dec = out.decoder;
        dec.embedding = read.linear({{"transf_decoder._decoder.embedding.token_embedding.weight", d.vocab}}, d.hidden);
        dec.bridge = read.linear({{"transf_decoder._decoder.encoder_bridge.weight", d.hidden}}, e.hidden);
        dec.layers.resize(static_cast<std::size_t>(d.layers));
        for (int i = 0; i < d.layers && read.ok(); ++i)
            load_decoder_layer(read, d, i, dec.layers[static_cast<std::size_t>(i)]);
        dec.final_norm = read.f32("transf_decoder._decoder.final_norm.weight", {d.hidden});

        if (!read.ok())
            return std::unexpected(read.failure());
        return out;
    }
}
