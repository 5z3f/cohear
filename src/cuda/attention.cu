#include "cuda/common.cuh"
#include "cuda/cuda.h"

#include <cfloat>

// attention one (query row, head) per block: the scores in shared memory, then the weighted values. Every score is
// a fused multiply-add chain over the head dimension in order and every output one over the keys in order, as the
// CPU's attend_block sums them; only the softmax's sum of exponentials is added in another order
namespace cohear::cuda
{
    namespace
    {
        constexpr unsigned threads = 128;

        __global__ void attention_kernel(const float *q, int ld_q, const float *k, int ld_k, const float *v, int ld_v,
            float *out, int ld_out, int kv_rows, int group, int head_dim, int causal_offset, const int *causal_offset_at,
            float scale);

        // one block per (query row, head); causal_offset_at, when given, is read on the device in place of
        // causal_offset, and kv_rows only bounds the keys (and sizes the scores)
        void attention_rows(const float *q, int ld_q, const float *k, int ld_k, const float *v, int ld_v, float *out,
            int ld_out, int q_rows, int kv_rows, int heads, int kv_heads, int head_dim, int causal_offset,
            const int *causal_offset_at)
        {
            const std::size_t shared = (32 + static_cast<std::size_t>(head_dim) + kv_rows) * sizeof(float);
            if (shared > 48 * 1024)
            {
                check(cudaErrorInvalidValue, "attention over more keys than shared memory holds");
                return;
            }
            const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
            const dim3 grid(static_cast<unsigned>(q_rows), static_cast<unsigned>(heads));
            attention_kernel<<<grid, threads, shared, stream()>>>(q, ld_q, k, ld_k, v, ld_v, out, ld_out, kv_rows,
                heads / kv_heads, head_dim, causal_offset, causal_offset_at, scale);
            check_launch("attention");
        }

        __global__ void attention_kernel(const float *q, int ld_q, const float *k, int ld_k, const float *v, int ld_v,
            float *out, int ld_out, int kv_rows, int group, int head_dim, int causal_offset, const int *causal_offset_at,
            float scale)
        {
            if (causal_offset_at != nullptr)
                causal_offset = *causal_offset_at;
            extern __shared__ float shared[];
            float *reduce = shared;
            float *qs = shared + 32;
            float *scores = qs + head_dim;

            const int i = static_cast<int>(blockIdx.x);
            const int h = static_cast<int>(blockIdx.y);
            const int kvh = h / group;
            const int visible = causal_offset < 0 ? kv_rows : min(kv_rows, causal_offset + i + 1);
            const float *qi = q + static_cast<std::size_t>(i) * ld_q + static_cast<std::size_t>(h) * head_dim;
            const float *kh = k + static_cast<std::size_t>(kvh) * head_dim;
            const float *vh = v + static_cast<std::size_t>(kvh) * head_dim;

            for (int t = threadIdx.x; t < head_dim; t += blockDim.x)
                qs[t] = qi[t];
            __syncthreads();

            float local_max = -FLT_MAX;
            for (int j = threadIdx.x; j < visible; j += blockDim.x)
            {
                const float *kj = kh + static_cast<std::size_t>(j) * ld_k;
                float s = 0.0f;
                for (int t = 0; t < head_dim; ++t)
                    s = fmaf(qs[t], kj[t], s);
                s = s * scale;
                scores[j] = s;
                local_max = fmaxf(local_max, s);
            }
            const float max = block_reduce(local_max, reduce, [](float a, float b) { return fmaxf(a, b); });

            float local_sum = 0.0f;
            for (int j = threadIdx.x; j < visible; j += blockDim.x)
            {
                const float e = exp_cephes(scores[j] - max);
                scores[j] = e;
                local_sum += e;
            }
            const float sum = block_reduce(local_sum, reduce, [](float a, float b) { return a + b; });
            const float inv_sum = 1.0f / sum;
            __syncthreads();

            float *oi = out + static_cast<std::size_t>(i) * ld_out + static_cast<std::size_t>(h) * head_dim;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
            {
                float acc = 0.0f;
                for (int j = 0; j < visible; ++j)
                    acc = fmaf(scores[j], vh[static_cast<std::size_t>(j) * ld_v + d], acc);
                oi[d] = acc * inv_sum;
            }
        }
        // many queries over all keys (the encoder): a block takes tile_q queries of one head and streams the keys,
        // then the values, through shared memory tile_kv rows at a time; the score rows of its queries stay in shared
        // memory between the passes. Rows are padded by one float so a warp reading down a column of the tile hits
        // 32 banks. 256 threads, head_dim <= tiled_max_head_dim (nano 96, 2B 160)
        constexpr int tile_q = 16;
        constexpr int tile_kv = 32;
        constexpr unsigned tiled_threads = 256;
        constexpr int tiled_max_head_dim = 160;

        [[nodiscard]] std::size_t tiled_shared_bytes(int kv_rows, int head_dim) noexcept
        {
            const std::size_t dp = static_cast<std::size_t>(head_dim) + 1;
            const std::size_t kv_pad = (static_cast<std::size_t>(kv_rows) + tile_kv - 1) / tile_kv * tile_kv;
            return (tile_q * dp + tile_kv * dp + tile_q * kv_pad + tile_q) * sizeof(float);
        }

        __global__ void __launch_bounds__(tiled_threads) attention_tiled_kernel(const float *q, int ld_q,
            const float *k, int ld_k, const float *v, int ld_v, float *out, int ld_out, int q_rows, int kv_rows,
            int group, int head_dim, float scale)
        {
            extern __shared__ float shared[];
            const int dp = head_dim + 1;
            const int kv_pad = (kv_rows + tile_kv - 1) / tile_kv * tile_kv;
            float *qs = shared;
            float *tile = qs + tile_q * dp;
            float *scores = tile + tile_kv * dp;
            float *inv_sum = scores + static_cast<std::size_t>(tile_q) * kv_pad;

            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int h = static_cast<int>(blockIdx.y);
            const int kvh = h / group;
            const int q0 = static_cast<int>(blockIdx.x) * tile_q;
            const int rows = min(tile_q, q_rows - q0);
            const float *kh = k + static_cast<std::size_t>(kvh) * head_dim;
            const float *vh = v + static_cast<std::size_t>(kvh) * head_dim;

            for (int idx = tid; idx < tile_q * head_dim; idx += tiled_threads)
            {
                const int r = idx / head_dim;
                const int t = idx % head_dim;
                qs[r * dp + t] = r < rows ? q[static_cast<std::size_t>(q0 + r) * ld_q + static_cast<std::size_t>(h) * head_dim + t] : 0.0f;
            }

            // scores: lane = key within the tile, warp = query (and query + 8)
            for (int j0 = 0; j0 < kv_rows; j0 += tile_kv)
            {
                __syncthreads();
                for (int idx = tid; idx < tile_kv * head_dim; idx += tiled_threads)
                {
                    const int j = idx / head_dim;
                    const int t = idx % head_dim;
                    tile[j * dp + t] = j0 + j < kv_rows ? kh[static_cast<std::size_t>(j0 + j) * ld_k + t] : 0.0f;
                }
                __syncthreads();
                if (j0 + lane < kv_rows)
                {
                    for (int r = warp; r < tile_q; r += tiled_threads / 32)
                    {
                        float acc = 0.0f;
                        for (int t = 0; t < head_dim; ++t)
                            acc = fmaf(qs[r * dp + t], tile[lane * dp + t], acc);
                        scores[static_cast<std::size_t>(r) * kv_pad + j0 + lane] = acc * scale;
                    }
                }
            }
            __syncthreads();

            // softmax of each query row, one warp per row
            for (int r = warp; r < tile_q; r += tiled_threads / 32)
            {
                float *row = scores + static_cast<std::size_t>(r) * kv_pad;
                float max = -FLT_MAX;
                for (int j = lane; j < kv_rows; j += 32)
                    max = fmaxf(max, row[j]);
                max = warp_max(max);
                float sum = 0.0f;
                for (int j = lane; j < kv_rows; j += 32)
                {
                    const float e = exp_cephes(row[j] - max);
                    row[j] = e;
                    sum += e;
                }
                sum = warp_sum(sum);
                if (lane == 0)
                    inv_sum[r] = 1.0f / sum;
            }

            // weighted values: thread owns outputs tid, tid + 256, ... of the (tile_q, head_dim) block
            constexpr int per_thread = tile_q * tiled_max_head_dim / tiled_threads;
            float acc[per_thread] = {};
            for (int j0 = 0; j0 < kv_rows; j0 += tile_kv)
            {
                __syncthreads();
                for (int idx = tid; idx < tile_kv * head_dim; idx += tiled_threads)
                {
                    const int j = idx / head_dim;
                    const int t = idx % head_dim;
                    tile[j * dp + t] = j0 + j < kv_rows ? vh[static_cast<std::size_t>(j0 + j) * ld_v + t] : 0.0f;
                }
                __syncthreads();
                const int count = min(tile_kv, kv_rows - j0);
                for (int i = 0; i < per_thread; ++i)
                {
                    const int idx = tid + i * static_cast<int>(tiled_threads);
                    if (idx >= tile_q * head_dim)
                        break;
                    const int r = idx / head_dim;
                    const int d = idx % head_dim;
                    const float *row = scores + static_cast<std::size_t>(r) * kv_pad + j0;
                    float a = acc[i];
                    for (int j = 0; j < count; ++j)
                        a = fmaf(row[j], tile[j * dp + d], a);
                    acc[i] = a;
                }
            }
            for (int i = 0; i < per_thread; ++i)
            {
                const int idx = tid + i * static_cast<int>(tiled_threads);
                if (idx >= tile_q * head_dim)
                    break;
                const int r = idx / head_dim;
                const int d = idx % head_dim;
                if (r < rows)
                    out[static_cast<std::size_t>(q0 + r) * ld_out + static_cast<std::size_t>(h) * head_dim + d] = acc[i] * inv_sum[r];
            }
        }
    }

    void attention(const float *q, int ld_q, const float *k, int ld_k, const float *v, int ld_v, float *out, int ld_out,
        int q_rows, int kv_rows, int heads, int kv_heads, int head_dim, int causal_offset)
    {
        if (q_rows <= 0 || heads <= 0)
            return;
        const float scale_tiled = 1.0f / sqrtf(static_cast<float>(head_dim));
        if (causal_offset < 0 && q_rows >= tile_q && head_dim <= tiled_max_head_dim)
        {
            const std::size_t bytes = tiled_shared_bytes(kv_rows, head_dim);
            static std::size_t allowed = 48 * 1024;
            if (bytes > allowed)
            {
                if (!check(cudaFuncSetAttribute(attention_tiled_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(bytes)),
                        "attention over more keys than shared memory holds"))
                    return;
                allowed = bytes;
            }
            const dim3 grid(blocks_for(static_cast<std::size_t>(q_rows), tile_q), static_cast<unsigned>(heads));
            attention_tiled_kernel<<<grid, tiled_threads, bytes, stream()>>>(q, ld_q, k, ld_k, v, ld_v, out, ld_out,
                q_rows, kv_rows, heads / kv_heads, head_dim, scale_tiled);
            check_launch("attention_tiled");
            return;
        }
        attention_rows(q, ld_q, k, ld_k, v, ld_v, out, ld_out, q_rows, kv_rows, heads, kv_heads, head_dim, causal_offset,
            nullptr);
    }

    void attention_at(const float *q, int ld_q, const float *k, int ld_k, const float *v, int ld_v, float *out,
        int ld_out, int q_rows, int max_kv_rows, int heads, int kv_heads, int head_dim, const int *causal_offset)
    {
        if (q_rows <= 0 || heads <= 0)
            return;
        attention_rows(q, ld_q, k, ld_k, v, ld_v, out, ld_out, q_rows, max_kv_rows, heads, kv_heads, head_dim, 0,
            causal_offset);
    }
}
