#pragma once

#include <cstdint>
#include <vector>

// elementwise and attention kernels of the model, float32 on the CPU; rows are contiguous, with a leading dimension
namespace cohear
{
    class thread_pool;

    // y = weight * (x / sqrt(mean(x^2) + eps)) over each row of `dim` values; x and y may be the same
    void rms_norm(thread_pool &pool, const float *x, int rows, int dim, int ld_x, const float *weight, float eps,
        float *y, int ld_y);
    // rms_norm over every head_dim-wide group of a row (per-head QK norm), in place
    void rms_norm_heads(thread_pool &pool, float *x, int rows, int ld, int heads, int head_dim, const float *weight,
        float eps);

    // out = silu(gate) * up, gate at column 0 and up at column `dim` of each input row
    void swiglu(thread_pool &pool, const float *gate_up, int rows, int dim, int ld_in, float *out, int ld_out);
    // out = a * sigmoid(b), a at column 0 and b at column `dim`
    void glu(thread_pool &pool, const float *ab, int rows, int dim, int ld_in, float *out, int ld_out);
    void silu_inplace(float *x, std::size_t count) noexcept;

    // cos and sin of position * theta^(-2i/d) for the "rotate half" rotary embedding, (positions, head_dim)
    struct rope_table
    {
        int head_dim = 0;
        std::vector<float> cos;
        std::vector<float> sin;

        void build(int positions, int dim, double theta);
        [[nodiscard]] int positions() const noexcept
        {
            return head_dim == 0 ? 0 : static_cast<int>(cos.size()) / head_dim;
        }
    };

    // rotates `heads` heads of each row in place; row r is at position first_position + r
    void apply_rope(float *x, int rows, int ld, int heads, int head_dim, const rope_table &table, int first_position) noexcept;

    struct attention_shape
    {
        int q_rows = 0;
        int kv_rows = 0;
        int heads = 0;
        // query head h reads kv head h / (heads / kv_heads)
        int kv_heads = 0;
        int head_dim = 0;
        // >= 0: query row i sees kv rows [0, causal_offset + i]; -1 sees all of them
        int causal_offset = -1;
    };

    // keys laid out for attention(): per kv head, head_dim rows of `ld` values (ld >= kv_rows rounded up to 8), so
    // scores are computed 8 keys at a time
    struct transposed_keys
    {
        const float *data = nullptr;
        int ld = 0;
    };

    // keys (rows, kv_heads * head_dim) with leading dimension ld_k into `out` at columns [first_row, first_row +
    // rows) of the transposed layout with leading dimension ld_out
    void transpose_keys(thread_pool &pool, const float *keys, int rows, int ld_k, int kv_heads, int head_dim,
        float *out, int ld_out, int first_row = 0);

    // softmax(q kᵀ / sqrt(head_dim)) v for every head; q (q_rows, heads * head_dim), v (kv_rows, kv_heads * head_dim)
    // and out (q_rows, heads * head_dim), each with its own leading dimension
    void attention(thread_pool &pool, const attention_shape &shape, const float *q, int ld_q, transposed_keys keys,
        const float *v, int ld_v, float *out, int ld_out);

    // attention() for keys in rows: transposes them into a scratch buffer first
    void attention(thread_pool &pool, const attention_shape &shape, const float *q, int ld_q, const float *k,
        int ld_k, const float *v, int ld_v, float *out, int ld_out);

    // index of the first largest value
    [[nodiscard]] std::int32_t argmax(const float *x, int count) noexcept;
}
