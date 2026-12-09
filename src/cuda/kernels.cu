#include "cuda/common.cuh"
#include "cuda/cuda.h"

#include <cfloat>

namespace cohear::cuda
{
    namespace
    {
        constexpr unsigned threads = 256;

        // one block per row
        __global__ void rms_norm_kernel(const float *x, int dim, int ld_x, const float *weight, float eps, float *y,
            int ld_y)
        {
            __shared__ double partial[32];
            const float *row = x + static_cast<std::size_t>(blockIdx.x) * ld_x;
            float *dst = y + static_cast<std::size_t>(blockIdx.x) * ld_y;
            double squares = 0.0;
            for (int i = threadIdx.x; i < dim; i += blockDim.x)
                squares += static_cast<double>(row[i]) * row[i];
            squares = block_reduce(squares, partial, [](double a, double b) { return a + b; });
            const float variance = static_cast<float>(squares / dim);
            const float scale = 1.0f / sqrtf(variance + eps);
            for (int i = threadIdx.x; i < dim; i += blockDim.x)
                dst[i] = weight[i] * (row[i] * scale);
        }

        // one warp per (row, head)
        __global__ void rms_norm_heads_kernel(float *x, int rows, int ld, int heads, int head_dim,
            const float *weight, float eps)
        {
            const int item = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
            const int lane = threadIdx.x & 31;
            if (item >= rows * heads)
                return;
            float *v = x + static_cast<std::size_t>(item / heads) * ld + static_cast<std::size_t>(item % heads) * head_dim;
            double squares = 0.0;
            for (int i = lane; i < head_dim; i += 32)
                squares += static_cast<double>(v[i]) * v[i];
            squares = warp_sum(squares);
            const float variance = static_cast<float>(squares / head_dim);
            const float scale = 1.0f / sqrtf(variance + eps);
            for (int i = lane; i < head_dim; i += 32)
                v[i] = weight[i] * (v[i] * scale);
        }

        // one thread per (row, head, i < half)
        __global__ void rope_kernel(float *x, int rows, int ld, int heads, int head_dim, const float *cos,
            const float *sin, int first_position, const int *first_position_at, int period)
        {
            if (first_position_at != nullptr)
                first_position = *first_position_at;
            const int half = head_dim / 2;
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(rows) * heads * half)
                return;
            const int i = static_cast<int>(index % half);
            const int h = static_cast<int>(index / half % heads);
            const int r = static_cast<int>(index / half / heads);
            const std::size_t table = static_cast<std::size_t>(first_position + r % period) * head_dim;
            float *v = x + static_cast<std::size_t>(r) * ld + static_cast<std::size_t>(h) * head_dim;
            const float x1 = v[i];
            const float x2 = v[i + half];
            v[i] = x1 * cos[table + i] + -x2 * sin[table + i];
            v[i + half] = x2 * cos[table + i + half] + x1 * sin[table + i + half];
        }

        __global__ void copy_rows_at_kernel(float *dst, int ld_dst, const int *first_row, const float *src, int ld_src,
            int width, int rows)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(rows) * width)
                return;
            const std::size_t r = index / width;
            const std::size_t i = index % width;
            dst[(static_cast<std::size_t>(*first_row) + r) * ld_dst + i] = src[r * ld_src + i];
        }

        __global__ void swiglu_kernel(const float *gate_up, int rows, int dim, int ld_in, float *out, int ld_out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(rows) * dim)
                return;
            const std::size_t r = index / dim;
            const std::size_t i = index % dim;
            const float *gate = gate_up + r * ld_in;
            out[r * ld_out + i] = silu(gate[i]) * gate[dim + i];
        }

        __global__ void glu_kernel(const float *ab, int rows, int dim, int ld_in, float *out, int ld_out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(rows) * dim)
                return;
            const std::size_t r = index / dim;
            const std::size_t i = index % dim;
            const float *a = ab + r * ld_in;
            const float sigmoid = 1.0f / (1.0f + exp_cephes(0.0f - a[dim + i]));
            out[r * ld_out + i] = a[i] * sigmoid;
        }

        __global__ void silu_kernel(float *x, std::size_t count)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < count)
                x[index] = silu(x[index]);
        }

        // one thread per (row, channel)
        __global__ void depthwise_time_silu_kernel(const float *in, int rows, int channels, const float *taps,
            const float *bias, int kernel, float *out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(rows) * channels)
                return;
            const int c = static_cast<int>(index % channels);
            const int t = static_cast<int>(index / channels);
            const int pad = (kernel - 1) / 2;
            float acc = bias[c];
            for (int j = 0; j < kernel; ++j)
            {
                const int src = t + j - pad;
                if (src < 0 || src >= rows)
                    continue;
                acc = acc + taps[static_cast<std::size_t>(j) * channels + c] * in[static_cast<std::size_t>(src) * channels + c];
            }
            out[index] = silu(acc);
        }

        __host__ __device__ constexpr int halved(int length)
        {
            return length <= 0 ? 0 : (length - 1) / 2 + 1;
        }

        // one thread per output (t, f, c)
        __global__ void subsample_conv0_silu_kernel(const float *features, int frames, int mels, const float *kernel,
            const float *bias, int channels, float *out)
        {
            const int out_freq = halved(mels);
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(halved(frames)) * out_freq * channels)
                return;
            const int c = static_cast<int>(index % channels);
            const int f = static_cast<int>(index / channels % out_freq);
            const int t = static_cast<int>(index / channels / out_freq);
            float acc = bias[c];
            for (int kt = 0; kt < 3; ++kt)
            {
                const int ti = 2 * t - 1 + kt;
                if (ti < 0 || ti >= frames)
                    continue;
                for (int kf = 0; kf < 3; ++kf)
                {
                    const int fi = 2 * f - 1 + kf;
                    if (fi < 0 || fi >= mels)
                        continue;
                    acc = acc + kernel[static_cast<std::size_t>(kt * 3 + kf) * channels + c] *
                        features[static_cast<std::size_t>(ti) * mels + fi];
                }
            }
            out[index] = silu(acc);
        }

        __global__ void depthwise_3x3_s2_kernel(const float *in, int time, int freq, int channels, const float *kernel,
            const float *bias, float *out)
        {
            const int out_freq = halved(freq);
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(halved(time)) * out_freq * channels)
                return;
            const int c = static_cast<int>(index % channels);
            const int f = static_cast<int>(index / channels % out_freq);
            const int t = static_cast<int>(index / channels / out_freq);
            float acc = bias[c];
            for (int kt = 0; kt < 3; ++kt)
            {
                const int ti = 2 * t - 1 + kt;
                if (ti < 0 || ti >= time)
                    continue;
                for (int kf = 0; kf < 3; ++kf)
                {
                    const int fi = 2 * f - 1 + kf;
                    if (fi < 0 || fi >= freq)
                        continue;
                    acc = acc + kernel[static_cast<std::size_t>(kt * 3 + kf) * channels + c] *
                        in[(static_cast<std::size_t>(ti) * freq + fi) * channels + c];
                }
            }
            out[index] = acc;
        }

        // one thread per output (t, c, f)
        __global__ void flatten_channels_kernel(const float *in, int time, int freq, int channels, float *out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(time) * channels * freq)
                return;
            const int f = static_cast<int>(index % freq);
            const int c = static_cast<int>(index / freq % channels);
            const int t = static_cast<int>(index / freq / channels);
            out[index] = in[(static_cast<std::size_t>(t) * freq + f) * channels + c];
        }

        __global__ void embed_kernel(const void *values, const float *scales, int k, bool int8,
            const std::int32_t *tokens, int count, float *out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(count) * k)
                return;
            const int j = static_cast<int>(index % k);
            const std::size_t at = static_cast<std::size_t>(tokens[index / k]) * k + j;
            if (int8)
            {
                const int groups = k / matrix::group;
                const float scale = scales[static_cast<std::size_t>(tokens[index / k]) * groups + j / matrix::group];
                out[index] = static_cast<float>(static_cast<const std::int8_t *>(values)[at]) * scale;
            }
            else
            {
                out[index] = bf16_to_f32(static_cast<const std::uint16_t *>(values)[at]);
            }
        }

        // one block per row; the first index of the largest value, as the CPU's argmax
        __global__ void argmax_rows_kernel(const float *x, int cols, std::int32_t *out)
        {
            __shared__ float best_value[threads];
            __shared__ int best_index[threads];
            const float *row = x + static_cast<std::size_t>(blockIdx.x) * cols;
            float value = -FLT_MAX;
            int index = cols;
            for (int i = threadIdx.x; i < cols; i += blockDim.x)
            {
                if (row[i] > value || index == cols)
                {
                    value = row[i];
                    index = i;
                }
            }
            best_value[threadIdx.x] = value;
            best_index[threadIdx.x] = index;
            __syncthreads();
            for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1)
            {
                if (threadIdx.x < stride)
                {
                    const float other = best_value[threadIdx.x + stride];
                    const int other_index = best_index[threadIdx.x + stride];
                    if (other > best_value[threadIdx.x] ||
                        (other == best_value[threadIdx.x] && other_index < best_index[threadIdx.x]))
                    {
                        best_value[threadIdx.x] = other;
                        best_index[threadIdx.x] = other_index;
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0)
                out[blockIdx.x] = best_index[0];
        }
    }

    void rms_norm(const float *x, int rows, int dim, int ld_x, const float *weight, float eps, float *y, int ld_y)
    {
        if (rows <= 0)
            return;
        rms_norm_kernel<<<rows, threads, 0, stream()>>>(x, dim, ld_x, weight, eps, y, ld_y);
        check_launch("rms_norm");
    }

    void rms_norm_heads(float *x, int rows, int ld, int heads, int head_dim, const float *weight, float eps)
    {
        const std::size_t warps = static_cast<std::size_t>(rows) * heads;
        if (warps == 0)
            return;
        rms_norm_heads_kernel<<<blocks_for(warps * 32, 128), 128, 0, stream()>>>(x, rows, ld, heads, head_dim, weight,
            eps);
        check_launch("rms_norm_heads");
    }

    void rope(float *x, int rows, int ld, int heads, int head_dim, const float *cos, const float *sin,
        int first_position, int period)
    {
        const std::size_t count = static_cast<std::size_t>(rows) * heads * (head_dim / 2);
        if (count == 0)
            return;
        rope_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(x, rows, ld, heads, head_dim, cos, sin,
            first_position, nullptr, period);
        check_launch("rope");
    }

    void rope_at(float *x, int rows, int ld, int heads, int head_dim, const float *cos, const float *sin,
        const int *first_position, int period)
    {
        const std::size_t count = static_cast<std::size_t>(rows) * heads * (head_dim / 2);
        if (count == 0)
            return;
        rope_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(x, rows, ld, heads, head_dim, cos, sin, 0,
            first_position, period);
        check_launch("rope");
    }

    void copy_rows_at(float *dst, int ld_dst, const int *first_row, const float *src, int ld_src, int width, int rows)
    {
        const std::size_t count = static_cast<std::size_t>(rows) * width;
        if (count == 0)
            return;
        copy_rows_at_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(dst, ld_dst, first_row, src, ld_src,
            width, rows);
        check_launch("copy_rows_at");
    }

    void swiglu(const float *gate_up, int rows, int dim, int ld_in, float *out, int ld_out)
    {
        const std::size_t count = static_cast<std::size_t>(rows) * dim;
        if (count == 0)
            return;
        swiglu_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(gate_up, rows, dim, ld_in, out, ld_out);
        check_launch("swiglu");
    }

    void glu(const float *ab, int rows, int dim, int ld_in, float *out, int ld_out)
    {
        const std::size_t count = static_cast<std::size_t>(rows) * dim;
        if (count == 0)
            return;
        glu_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(ab, rows, dim, ld_in, out, ld_out);
        check_launch("glu");
    }

    void silu(float *x, std::size_t count)
    {
        if (count == 0)
            return;
        silu_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(x, count);
        check_launch("silu");
    }

    void depthwise_time_silu(const float *in, int rows, int channels, const float *taps, const float *bias, int kernel,
        float *out)
    {
        const std::size_t count = static_cast<std::size_t>(rows) * channels;
        if (count == 0)
            return;
        depthwise_time_silu_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(in, rows, channels, taps,
            bias, kernel, out);
        check_launch("depthwise_time_silu");
    }

    void subsample_conv0_silu(const float *features, int frames, int mels, const float *kernel, const float *bias,
        int channels, float *out)
    {
        const std::size_t count = static_cast<std::size_t>(halved(frames)) * halved(mels) * channels;
        if (count == 0)
            return;
        subsample_conv0_silu_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(features, frames, mels,
            kernel, bias, channels, out);
        check_launch("subsample_conv0_silu");
    }

    void depthwise_3x3_s2(const float *in, int time, int freq, int channels, const float *kernel, const float *bias,
        float *out)
    {
        const std::size_t count = static_cast<std::size_t>(halved(time)) * halved(freq) * channels;
        if (count == 0)
            return;
        depthwise_3x3_s2_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(in, time, freq, channels,
            kernel, bias, out);
        check_launch("depthwise_3x3_s2");
    }

    void flatten_channels(const float *in, int time, int freq, int channels, float *out)
    {
        const std::size_t count = static_cast<std::size_t>(time) * freq * channels;
        if (count == 0)
            return;
        flatten_channels_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(in, time, freq, channels, out);
        check_launch("flatten_channels");
    }

    void embed(const matrix &embedding, const std::int32_t *tokens, int count, float *out)
    {
        const std::size_t total = static_cast<std::size_t>(count) * embedding.k;
        if (total == 0)
            return;
        embed_kernel<<<blocks_for(total, threads), threads, 0, stream()>>>(embedding.values.as<void>(),
            embedding.scales.as<float>(), embedding.k, embedding.int8, tokens, count, out);
        check_launch("embed");
    }

    void argmax_rows(const float *x, int rows, int cols, std::int32_t *out)
    {
        if (rows <= 0)
            return;
        argmax_rows_kernel<<<rows, threads, 0, stream()>>>(x, cols, out);
        check_launch("argmax_rows");
    }

    namespace
    {
        // one thread per (frame, tap, channel)
        __global__ void gather_taps_kernel(const float *x, int frames, int channels, int kernel, int dilation, float *out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t row = static_cast<std::size_t>(kernel) * channels;
            if (index >= static_cast<std::size_t>(frames) * row)
                return;
            const int t = static_cast<int>(index / row);
            const int k = static_cast<int>(index % row) / channels;
            const int c = static_cast<int>(index % channels);
            const int source = t + (k - kernel / 2) * dilation;
            out[index] = source >= 0 && source < frames ? x[static_cast<std::size_t>(source) * channels + c] : 0.0f;
        }

        __global__ void boundary_input_kernel(const float *projected, const float *subframes, const float *mel,
            int frames, int subsampling, int width, float *out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(frames) * width)
                return;
            const int t = static_cast<int>(index / width);
            const int c = static_cast<int>(index % width);
            out[index] = (projected[static_cast<std::size_t>(t / subsampling) * width + c] +
                subframes[static_cast<std::size_t>(t % subsampling) * width + c]) + mel[index];
        }

        // one block: the mean, then the variance around it, in double; stats = {mean, 1 / sqrt(variance + eps)}
        __global__ void group_norm_stats_kernel(const float *x, std::size_t count, float eps, float *stats)
        {
            __shared__ double partial[1024];
            __shared__ double mean;
            const unsigned tid = threadIdx.x;
            double sum = 0.0;
            for (std::size_t i = tid; i < count; i += blockDim.x)
                sum += x[i];
            partial[tid] = sum;
            __syncthreads();
            for (unsigned half = blockDim.x / 2; half > 0; half /= 2)
            {
                if (tid < half)
                    partial[tid] += partial[tid + half];
                __syncthreads();
            }
            if (tid == 0)
                mean = partial[0] / static_cast<double>(count);
            __syncthreads();
            const double m = mean;
            double squares = 0.0;
            for (std::size_t i = tid; i < count; i += blockDim.x)
                squares += (x[i] - m) * (x[i] - m);
            __syncthreads();
            partial[tid] = squares;
            __syncthreads();
            for (unsigned half = blockDim.x / 2; half > 0; half /= 2)
            {
                if (tid < half)
                    partial[tid] += partial[tid + half];
                __syncthreads();
            }
            if (tid == 0)
            {
                stats[0] = static_cast<float>(m);
                stats[1] = static_cast<float>(1.0 / sqrt(partial[0] / static_cast<double>(count) + eps));
            }
        }

        __global__ void group_norm_apply_kernel(const float *x, int frames, int width, const float *stats,
            const float *weight, const float *bias, float *out)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index >= static_cast<std::size_t>(frames) * width)
                return;
            const int c = static_cast<int>(index % width);
            out[index] = (x[index] - stats[0]) * stats[1] * weight[c] + bias[c];
        }

        __global__ void gelu_kernel(float *x, std::size_t count)
        {
            const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < count)
                x[index] = 0.5f * x[index] * (1.0f + erff(x[index] * 0.70710678118654752f));
        }

        // one block per row: x - max - log(sum(exp(x - max))), the sum in double
        __global__ void log_softmax_rows_kernel(float *x, int cols)
        {
            __shared__ float maxima[threads];
            __shared__ double sums[threads];
            float *row = x + static_cast<std::size_t>(blockIdx.x) * cols;
            const unsigned tid = threadIdx.x;
            float best = -FLT_MAX;
            for (int i = static_cast<int>(tid); i < cols; i += static_cast<int>(blockDim.x))
                best = fmaxf(best, row[i]);
            maxima[tid] = best;
            __syncthreads();
            for (unsigned half = blockDim.x / 2; half > 0; half /= 2)
            {
                if (tid < half)
                    maxima[tid] = fmaxf(maxima[tid], maxima[tid + half]);
                __syncthreads();
            }
            const float top = maxima[0];
            double sum = 0.0;
            for (int i = static_cast<int>(tid); i < cols; i += static_cast<int>(blockDim.x))
                sum += expf(row[i] - top);
            sums[tid] = sum;
            __syncthreads();
            for (unsigned half = blockDim.x / 2; half > 0; half /= 2)
            {
                if (tid < half)
                    sums[tid] += sums[tid + half];
                __syncthreads();
            }
            const float shift = top + static_cast<float>(log(sums[0]));
            for (int i = static_cast<int>(tid); i < cols; i += static_cast<int>(blockDim.x))
                row[i] -= shift;
        }
    }

    void gather_taps(const float *x, int frames, int channels, int kernel, int dilation, float *out)
    {
        const std::size_t count = static_cast<std::size_t>(frames) * kernel * channels;
        if (count == 0)
            return;
        gather_taps_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(x, frames, channels, kernel, dilation,
            out);
        check_launch("gather_taps");
    }

    void boundary_input(const float *projected, const float *subframes, const float *mel, int frames, int subsampling,
        int width, float *out)
    {
        const std::size_t count = static_cast<std::size_t>(frames) * width;
        if (count == 0)
            return;
        boundary_input_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(projected, subframes, mel, frames,
            subsampling, width, out);
        check_launch("boundary_input");
    }

    void group_norm(const float *x, int frames, int width, const float *weight, const float *bias, float eps,
        float *stats, float *out)
    {
        const std::size_t count = static_cast<std::size_t>(frames) * width;
        if (count == 0)
            return;
        group_norm_stats_kernel<<<1, 1024, 0, stream()>>>(x, count, eps, stats);
        check_launch("group_norm_stats");
        group_norm_apply_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(x, frames, width, stats, weight,
            bias, out);
        check_launch("group_norm_apply");
    }

    void gelu(float *x, std::size_t count)
    {
        if (count == 0)
            return;
        gelu_kernel<<<blocks_for(count, threads), threads, 0, stream()>>>(x, count);
        check_launch("gelu");
    }

    void log_softmax_rows(float *x, int rows, int cols)
    {
        if (rows <= 0)
            return;
        log_softmax_rows_kernel<<<rows, threads, 0, stream()>>>(x, cols);
        check_launch("log_softmax_rows");
    }
}
