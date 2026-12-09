#pragma once

#include <cuda_runtime.h>

#include <cstdint>

// what the .cu files share: the stream, error checks and the device arithmetic that mirrors the CPU kernels.
// Compiled with -fmad=false, so a * b + c is two roundings unless written as fmaf, as on the CPU
namespace cohear::cuda
{
    [[nodiscard]] cudaStream_t stream() noexcept;
    // streaming multiprocessors of the device
    [[nodiscard]] int sm_count() noexcept;
    // keeps the first failure; false if this one failed
    bool check(cudaError_t status, const char *what) noexcept;
    // after a kernel launch
    void check_launch(const char *kernel) noexcept;

    [[nodiscard]] inline unsigned blocks_for(std::size_t count, unsigned threads) noexcept
    {
        return static_cast<unsigned>((count + threads - 1) / threads);
    }

    // e^x as simd::exp computes it (Cephes, degree 5), so softmax and the activations match the CPU bit for bit
    __device__ __forceinline__ float exp_cephes(float x)
    {
        x = fminf(x, 88.3762626647949f);
        x = fmaxf(x, -87.3365447505531f);
        const float n = rintf(x * 1.44269504088896341f);
        float r = fmaf(-n, 0.693359375f, x);
        r = fmaf(-n, -2.12194440e-4f, r);
        float p = 1.9875691500e-4f;
        p = fmaf(p, r, 1.3981999507e-3f);
        p = fmaf(p, r, 8.3334519073e-3f);
        p = fmaf(p, r, 4.1665795894e-2f);
        p = fmaf(p, r, 1.6666665459e-1f);
        p = fmaf(p, r, 5.0000001201e-1f);
        p = fmaf(p, r * r, r + 1.0f);
        return p * __int_as_float((__float2int_rn(n) + 127) << 23);
    }

    // x / (1 + e^-x)
    __device__ __forceinline__ float silu(float x)
    {
        return x / (1.0f + exp_cephes(0.0f - x));
    }

    __device__ __forceinline__ float bf16_to_f32(std::uint16_t v)
    {
        return __uint_as_float(static_cast<unsigned>(v) << 16);
    }

    // sums and maxima across a warp, in a fixed order: every lane gets the same result on every run
    template <typename T>
    __device__ __forceinline__ T warp_sum(T v)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, offset);
        return v;
    }

    __device__ __forceinline__ float warp_max(float v)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
        return v;
    }

    // across a block of whole warps (at most 32 of them); `shared` holds 32 values. Every thread gets the result
    template <typename T, typename Op>
    __device__ __forceinline__ T block_reduce(T v, T *shared, Op op)
    {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int warps = blockDim.x >> 5;
        for (int offset = 16; offset > 0; offset >>= 1)
            v = op(v, __shfl_xor_sync(0xffffffffu, v, offset));
        __syncthreads();
        if (lane == 0)
            shared[warp] = v;
        __syncthreads();
        T total = shared[0];
        for (int w = 1; w < warps; ++w)
            total = op(total, shared[w]);
        return total;
    }
}
