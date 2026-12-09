#pragma once

#include <cstdint>
#include <span>
#include <vector>

// linear layers on the CPU: C = alpha * (A · Wᵀ + bias) + beta * C, A float32 and W bfloat16 or int8
//
// the weights stay bfloat16 in memory, half the bytes of float32 (what bounds the decoder), and are widened in
// registers or in cache-sized blocks. bfloat16 to float32 is exact, so the products are the float32 products of the
// reference; accumulation is float32.
//
// int8 weights halve the bytes again: every 32 values of a row along k share one float32 scale (as llama.cpp's
// Q8_0), and are widened to q * scale the same way; an approximation of the model, so opt-in
namespace cohear
{
    class thread_pool;

    enum class weight_format : std::uint8_t
    {
        bf16,
        int8,
    };

    // W (n rows of k, row-major as torch.nn.Linear stores it) in panels of 16 rows, k-major inside a panel, so a
    // panel streams as 16 consecutive values per k
    class packed_matrix
    {
    public:
        static constexpr int panel_rows = 16;
        // int8: values along k per scale
        static constexpr int quant_group = 32;

        packed_matrix() = default;

        // the rows of every part stacked in order (q, k and v into one matrix, say)
        [[nodiscard]] static packed_matrix from_bf16(std::span<const std::span<const std::uint16_t>> parts, int k);
        [[nodiscard]] static packed_matrix from_bf16(std::span<const std::uint16_t> rows, int k);
        // rounded to bfloat16
        [[nodiscard]] static packed_matrix from_f32(std::span<const float> rows, int k);

        // this matrix in int8: per row, groups of quant_group values scaled so the largest is ±127
        [[nodiscard]] packed_matrix quantized() const;

        [[nodiscard]] int n() const noexcept { return n_; }
        [[nodiscard]] int k() const noexcept { return k_; }
        [[nodiscard]] int panels() const noexcept { return (n_ + panel_rows - 1) / panel_rows; }
        [[nodiscard]] weight_format format() const noexcept { return format_; }
        // bf16: panel p as k rows of 16 values
        [[nodiscard]] const std::uint16_t *panel(int p) const noexcept
        {
            return data_.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(k_) * panel_rows;
        }
        // int8: panel p as k rows of 16 values, and its scales as groups() rows of 16
        [[nodiscard]] const std::int8_t *panel_q(int p) const noexcept
        {
            return q_.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(k_) * panel_rows;
        }
        [[nodiscard]] int groups() const noexcept { return (k_ + quant_group - 1) / quant_group; }
        [[nodiscard]] const float *scales(int p) const noexcept
        {
            return scales_.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(groups()) * panel_rows;
        }
        [[nodiscard]] const float *bias() const noexcept
        {
            return bias_.empty() ? nullptr : bias_.data();
        }
        void set_bias(std::vector<float> bias) { bias_ = std::move(bias); }
        [[nodiscard]] std::size_t bytes() const noexcept
        {
            return data_.size() * sizeof(std::uint16_t) + q_.size() + (scales_.size() + bias_.size()) * sizeof(float);
        }

        // the value at row i, column j, widened
        [[nodiscard]] float at(int i, int j) const noexcept;

    private:
        int n_ = 0;
        int k_ = 0;
        weight_format format_ = weight_format::bf16;
        std::vector<std::uint16_t> data_;
        std::vector<std::int8_t> q_;
        std::vector<float> scales_;
        std::vector<float> bias_;
    };

    struct linear_out
    {
        // scale of A·Wᵀ + bias
        float alpha = 1.0f;
        // 1 adds to what C holds: a fused residual
        float beta = 0.0f;
    };

    // C (m rows, leading dimension ldc) from A (m rows of w.k(), leading dimension lda)
    void linear(thread_pool &pool, const float *a, int m, int lda, const packed_matrix &w, float *c, int ldc,
        linear_out out = {});

    // the same with double accumulation on one thread, for tests
    void linear_reference(const float *a, int m, int lda, const packed_matrix &w, float *c, int ldc,
        linear_out out = {});
}
