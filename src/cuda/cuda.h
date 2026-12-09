#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// the CUDA kernels behind the GPU backend: plain functions over device pointers, queued in order on one stream.
//
// Errors are sticky: the first failure is kept (error() describes it) and is reported at the next synchronize().
// The arithmetic follows the CPU kernels operation for operation (the same fused multiply-adds, the same exp), so
// the elementwise kernels give the CPU's bits and the sums differ from it only in their order.
//
// this header is C++20 and includes no CUDA header, so the host code that drives the kernels needs neither
namespace cohear::cuda
{
    // whether the NVIDIA driver is installed (its library loads)
    [[nodiscard]] bool driver_present() noexcept;
    // picks the device and creates the stream; false (see error()) when there is no usable GPU
    [[nodiscard]] bool init(int device = 0);
    // "NVIDIA GeForce RTX 3050 Laptop GPU, compute 8.6, 4.0 GB"
    [[nodiscard]] std::string device_description();
    // waits for everything queued; false if anything failed since init
    [[nodiscard]] bool synchronize();
    [[nodiscard]] const std::string &error() noexcept;
    // device memory the process holds now and at most, in bytes
    [[nodiscard]] std::size_t memory_in_use() noexcept;
    [[nodiscard]] std::size_t peak_memory() noexcept;
    // forgets a kept error once the device works again (a refused allocation, a failed load), so the process can
    // load another model; false when the device itself failed, which only a new process recovers from
    [[nodiscard]] bool recover();
    // the peak starts again from what is in use now (a new model)
    void reset_peak() noexcept;

    // owned device memory
    class buffer
    {
    public:
        buffer() = default;
        ~buffer();
        buffer(buffer &&other) noexcept;
        buffer &operator=(buffer &&other) noexcept;
        buffer(const buffer &) = delete;
        buffer &operator=(const buffer &) = delete;

        // at least `bytes`, contents undefined; keeps the allocation when it is large enough
        bool reserve(std::size_t bytes);
        void release() noexcept;

        [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
        [[nodiscard]] bool empty() const noexcept { return data_ == nullptr; }
        template <typename T>
        [[nodiscard]] T *as() const noexcept
        {
            return static_cast<T *>(data_);
        }

    private:
        void *data_ = nullptr;
        std::size_t bytes_ = 0;
    };

    // kernels recorded once and queued again with one launch: between record() and stop_recording() the stream's
    // work is recorded instead of run (no allocations, copies from the host or waits in between). Replays see the
    // same pointers and arguments; what changes per replay has to live in device memory
    class graph
    {
    public:
        graph() = default;
        ~graph();
        graph(const graph &) = delete;
        graph &operator=(const graph &) = delete;

        bool record();
        bool stop_recording();
        bool replay();
        void clear() noexcept;
        [[nodiscard]] bool ready() const noexcept { return exec_ != nullptr; }

    private:
        void *graph_ = nullptr;
        void *exec_ = nullptr;
    };

    // host to device and back, queued on the stream; download waits for it
    bool upload(buffer &dst, const void *src, std::size_t bytes);
    void upload_to(void *dst, const void *src, std::size_t bytes);
    bool download(void *dst, const void *src, std::size_t bytes);
    // rows of `width` bytes between pitched device regions
    void copy_rows(void *dst, std::size_t dst_pitch, const void *src, std::size_t src_pitch, std::size_t width,
        std::size_t rows);

    // a linear layer's weight W (n rows of k, as torch stores it) and bias: bfloat16, or int8 with a float scale per
    // `group` values of a row (the CPU's packed_matrix values, unpacked to rows)
    struct matrix
    {
        static constexpr int group = 32;

        int n = 0;
        int k = 0;
        bool int8 = false;
        // n * k uint16 (bfloat16) or int8
        buffer values;
        // int8: n * (k / group) floats
        buffer scales;
        // n floats, or empty
        buffer bias;

        [[nodiscard]] std::size_t bytes() const noexcept
        {
            return values.bytes() + scales.bytes() + bias.bytes();
        }
    };

    // C (m rows, leading dimension ldc) = alpha * (A · Wᵀ + bias) + beta * C, A (m rows of w.k, leading dimension lda):
    // tiles for many rows (the encoder)
    void linear(const float *a, int m, int lda, const matrix &w, float *c, int ldc, float alpha = 1.0f,
        float beta = 0.0f);
    // the same for a few rows (decoding), 8 at a time, each read of W shared by them. Every row is summed in the same
    // order whatever m is, so a sequence decoded in a batch gets the bits it gets alone. Needs k % 8 == 0, lda % 4 == 0
    // and A 16-byte aligned
    void linear_rows(const float *a, int m, int lda, const matrix &w, float *c, int ldc, float alpha = 1.0f,
        float beta = 0.0f);

    // y = weight * (x / sqrt(mean(x²) + eps)) per row of `dim`; the mean square in double. x and y may be the same
    void rms_norm(const float *x, int rows, int dim, int ld_x, const float *weight, float eps, float *y, int ld_y);
    // rms_norm over every head_dim-wide group of a row, in place
    void rms_norm_heads(float *x, int rows, int ld, int heads, int head_dim, const float *weight, float eps);

    // the "rotate half" rotary embedding of `heads` heads per row, in place, from tables (positions, head_dim);
    // row r is at position first_position + r % period (period: the rows of one sequence)
    void rope(float *x, int rows, int ld, int heads, int head_dim, const float *cos, const float *sin,
        int first_position, int period);

    // rope with the first position read on the device (a recorded decoding step reads the step's position)
    void rope_at(float *x, int rows, int ld, int heads, int head_dim, const float *cos, const float *sin,
        const int *first_position, int period);
    // rows of `width` floats from src to dst starting at row *first_row (read on the device)
    void copy_rows_at(float *dst, int ld_dst, const int *first_row, const float *src, int ld_src, int width, int rows);

    // out = silu(gate) * up, gate at column 0 and up at column dim
    void swiglu(const float *gate_up, int rows, int dim, int ld_in, float *out, int ld_out);
    // out = a * sigmoid(b), a at column 0 and b at column dim
    void glu(const float *ab, int rows, int dim, int ld_in, float *out, int ld_out);
    void silu(float *x, std::size_t count);

    // the conformer's depthwise convolution over time, then SiLU: taps (kernel, channels) with the batch norm
    // folded in, zero padding of (kernel - 1) / 2 on both sides; in and out (rows, channels)
    void depthwise_time_silu(const float *in, int rows, int channels, const float *taps, const float *bias, int kernel,
        float *out);

    // subsampling conv0: features (frames, mels) through a 3x3 stride-2 convolution to `channels`, then SiLU, into
    // a (time, freq, channels) plane; kernel (3, 3, channels)
    void subsample_conv0_silu(const float *features, int frames, int mels, const float *kernel, const float *bias,
        int channels, float *out);
    // 3x3 stride-2 depthwise convolution of a (time, freq, channels) plane; kernel (3, 3, channels)
    void depthwise_3x3_s2(const float *in, int time, int freq, int channels, const float *kernel, const float *bias,
        float *out);
    // (time, freq, channels) -> (time, channels * freq)
    void flatten_channels(const float *in, int time, int freq, int channels, float *out);

    // rows of the embedding matrix for the tokens (device ids)
    void embed(const matrix &embedding, const std::int32_t *tokens, int count, float *out);

    // softmax(q kᵀ / sqrt(head_dim)) v per head; query head h reads kv head h / (heads / kv_heads). Keys and values
    // in rows; causal_offset >= 0 lets query row i see kv rows [0, causal_offset + i]
    void attention(const float *q, int ld_q, const float *k, int ld_k, const float *v, int ld_v, float *out, int ld_out,
        int q_rows, int kv_rows, int heads, int kv_heads, int head_dim, int causal_offset);

    // causal attention with the offset read on the device: query row i sees kv rows [0, *causal_offset + i], and
    // max_kv_rows bounds that (the scores are sized for it). The same sums as attention()
    void attention_at(const float *q, int ld_q, const float *k, int ld_k, const float *v, int ld_v, float *out,
        int ld_out, int q_rows, int max_kv_rows, int heads, int kv_heads, int head_dim, const int *causal_offset);

    // index of the first largest value of each row
    void argmax_rows(const float *x, int rows, int cols, std::int32_t *out);

    // the word boundary head's pieces. A convolution over time as rows (frames, kernel * channels) of the input's
    // taps, zeros past either end
    void gather_taps(const float *x, int frames, int channels, int kernel, int dilation, float *out);
    // out (frames, width) = projected row t / subsampling + subframe embedding t % subsampling + mel row t
    void boundary_input(const float *projected, const float *subframes, const float *mel, int frames, int subsampling,
        int width, float *out);
    // GroupNorm with one group over all of x (frames, width), its mean and variance in double, then the per-channel
    // scale and shift; stats is device scratch for two floats
    void group_norm(const float *x, int frames, int width, const float *weight, const float *bias, float eps,
        float *stats, float *out);
    // exact (erf) GELU in place
    void gelu(float *x, std::size_t count);
    // log softmax of each row in place, the sum of exponentials in double
    void log_softmax_rows(float *x, int rows, int cols);
}
