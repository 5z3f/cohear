#pragma once

#include "audio/features.h"
#include "cpu/gemm.h"

#include <cohear/cohear.h>

#include <filesystem>
#include <string>
#include <vector>

// the model's hyper-parameters (config.json, processor_config.json) and its weights, read from model.safetensors
// under the NeMo names it ships with and laid out for the kernels
namespace cohear
{
    class safetensors;

    struct encoder_config
    {
        int hidden = 768;
        int layers = 24;
        int heads = 8;
        int head_dim = 96;
        int intermediate = 2304;
        int conv_kernel = 9;
        int subsampling_channels = 256;
        // three stride-2 convolutions
        int subsampling_layers = 3;
        int mels = 128;
        float rms_eps = 2.44140625e-10f;
        double rope_theta = 10000.0;
        float feed_forward_scale = 0.5f;
    };

    struct decoder_config
    {
        int vocab = 16384;
        int hidden = 1024;
        int layers = 4;
        int heads = 8;
        int kv_heads = 4;
        int head_dim = 128;
        int intermediate = 3072;
        float rms_eps = 2.44140625e-10f;
        double rope_theta = 10000.0;
        int max_positions = 4096;
    };

    // the word timestamp head (alignment_head_config, processor_config.json)
    struct alignment_config
    {
        // the encoder block whose output it reads; -1 when the model has no alignment heads
        int timestamp_layer = -1;
        // the alignment tokenizer's labels and the blank
        int vocab = 0;
        // spectrogram frames per encoder frame
        int subsampling = 8;

        // the word boundary head: the encoder block it reads (-1: none), its width, and its residual blocks'
        // dilated convolutions
        int boundary_layer = -1;
        int boundary_hidden = 256;
        int kernel = 5;
        std::vector<int> dilations;
        // how align_word_timestamps places the boundaries: within window_frames of the word timestamp head's,
        // penalty per frame away from them, words at least min_duration_frames long
        int window_frames = 48;
        double penalty = 0.05;
        int min_duration_frames = 6;
    };

    struct model_config
    {
        encoder_config encoder;
        decoder_config decoder;
        alignment_config alignment;
        feature_config features;
        int eos_token = 3;
        // generation stops when the sequence, prompt included, is this long
        int max_length = 512;
        float max_clip_seconds = 35.0f;
        // how far back from a chunk's end to look for a quiet split point
        float boundary_search_seconds = 5.0f;
        int min_energy_window_samples = 1600;
        // prompt pieces with {language} and {transcript_mode} slots
        std::vector<std::string> prompt_template;
        std::vector<std::string> languages;
        std::string auto_language = "unklang";
    };

    [[nodiscard]] result<model_config> load_config(const std::filesystem::path &model_dir);

    struct encoder_layer_weights
    {
        std::vector<float> norm_ff1;
        std::vector<float> norm_attention;
        std::vector<float> norm_conv;
        std::vector<float> norm_ff2;
        // gate then up rows: one product gives both
        packed_matrix ff1_gate_up;
        packed_matrix ff1_down;
        packed_matrix ff2_gate_up;
        packed_matrix ff2_down;
        // q, k and v rows stacked
        packed_matrix qkv;
        packed_matrix attention_out;
        std::vector<float> q_norm;
        std::vector<float> k_norm;
        packed_matrix pointwise1;
        packed_matrix pointwise2;
        // depthwise kernel with the batch norm folded in, (kernel, channels), and its bias
        std::vector<float> depthwise;
        std::vector<float> depthwise_bias;
    };

    struct encoder_weights
    {
        // 3x3 kernels as (kt, kf, channels), so loops run over channels
        std::vector<float> conv0;
        std::vector<float> conv0_bias;
        std::vector<float> depthwise[2];
        std::vector<float> depthwise_bias[2];
        packed_matrix pointwise[2];
        packed_matrix subsampling_out;
        std::vector<encoder_layer_weights> layers;
        std::vector<float> final_norm;
    };

    struct decoder_layer_weights
    {
        std::vector<float> self_norm;
        // q (heads), k and v (kv_heads) rows stacked
        packed_matrix self_qkv;
        packed_matrix self_out;
        std::vector<float> self_q_norm;
        std::vector<float> self_k_norm;
        std::vector<float> cross_norm;
        packed_matrix cross_q;
        // k then v rows, applied once to the encoder output
        packed_matrix cross_kv;
        packed_matrix cross_out;
        std::vector<float> cross_q_norm;
        std::vector<float> cross_k_norm;
        std::vector<float> ffn_norm;
        packed_matrix gate_up;
        packed_matrix down;
    };

    struct decoder_weights
    {
        // token embeddings, also the output projection (tied)
        packed_matrix embedding;
        // encoder width to decoder width
        packed_matrix bridge;
        std::vector<decoder_layer_weights> layers;
        std::vector<float> final_norm;
    };

    struct model_weights
    {
        encoder_weights encoder;
        decoder_weights decoder;
    };

    // kept on the host whatever the backend, and bfloat16 whatever the precision: the reference runs it in float32
    struct boundary_block_weights
    {
        int dilation = 1;
        // GroupNorm with one group: its per-channel scale and shift
        std::vector<float> norm_weight;
        std::vector<float> norm_bias;
        // the dilated convolution as a linear layer over (kernel taps, channels) of the input, and the pointwise one
        packed_matrix conv;
        packed_matrix pointwise;
    };

    struct alignment_weights
    {
        // (vocab, encoder hidden) with its bias
        packed_matrix timestamp_head;
        // the word boundary head: projections of the encoder block (per encoder frame, plus an embedding per
        // spectrogram frame within it) and of the log-mel features (a convolution over (taps, mels)), its residual
        // blocks and the start and end classifier; empty when the model has none
        packed_matrix encoder_projection;
        std::vector<float> subframe_embeddings;
        packed_matrix mel_projection;
        std::vector<boundary_block_weights> blocks;
        packed_matrix classifier;
    };

    [[nodiscard]] result<alignment_weights> load_alignment_weights(const safetensors &file, const model_config &config);

    // int8 quantizes every linear layer (see packed_matrix::quantized)
    [[nodiscard]] result<model_weights> load_weights(const safetensors &file, const model_config &config,
        weight_format format = weight_format::bf16);
}
