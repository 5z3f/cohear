#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

// 8 floats as one vector for the kernels: an AVX2 register on x86-64, a pair of NEON registers on ARM64, and plain
// arrays elsewhere. Every operation rounds the same way on each (fused multiply-add, round half to even, the same
// order of horizontal sums), so the kernels compute the same values on every CPU
#if defined(__AVX2__)
#define COHEAR_SIMD_AVX2 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(_M_ARM64)
#define COHEAR_SIMD_NEON 1
#include <arm_neon.h>
#endif

namespace cohear::simd
{
#if defined(COHEAR_SIMD_AVX2)

    using f32x8 = __m256;
    using i32x8 = __m256i;

    [[nodiscard]] inline f32x8 zero() noexcept { return _mm256_setzero_ps(); }
    [[nodiscard]] inline f32x8 set(float x) noexcept { return _mm256_set1_ps(x); }
    [[nodiscard]] inline f32x8 load(const float *p) noexcept { return _mm256_loadu_ps(p); }
    [[nodiscard]] inline f32x8 broadcast(const float *p) noexcept { return _mm256_broadcast_ss(p); }
    inline void store(float *p, f32x8 x) noexcept { _mm256_storeu_ps(p, x); }

    [[nodiscard]] inline f32x8 add(f32x8 a, f32x8 b) noexcept { return _mm256_add_ps(a, b); }
    [[nodiscard]] inline f32x8 sub(f32x8 a, f32x8 b) noexcept { return _mm256_sub_ps(a, b); }
    [[nodiscard]] inline f32x8 mul(f32x8 a, f32x8 b) noexcept { return _mm256_mul_ps(a, b); }
    [[nodiscard]] inline f32x8 div(f32x8 a, f32x8 b) noexcept { return _mm256_div_ps(a, b); }
    [[nodiscard]] inline f32x8 min(f32x8 a, f32x8 b) noexcept { return _mm256_min_ps(a, b); }
    [[nodiscard]] inline f32x8 max(f32x8 a, f32x8 b) noexcept { return _mm256_max_ps(a, b); }
    // a * b + c, rounded once
    [[nodiscard]] inline f32x8 fma(f32x8 a, f32x8 b, f32x8 c) noexcept { return _mm256_fmadd_ps(a, b, c); }
    // c - a * b, rounded once
    [[nodiscard]] inline f32x8 fnma(f32x8 a, f32x8 b, f32x8 c) noexcept { return _mm256_fnmadd_ps(a, b, c); }
    // to the nearest integer, ties to even
    [[nodiscard]] inline f32x8 round(f32x8 x) noexcept
    {
        return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    [[nodiscard]] inline i32x8 to_int(f32x8 x) noexcept { return _mm256_cvtps_epi32(x); }
    inline void store(std::int32_t *p, i32x8 x) noexcept { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), x); }

    // 2^n for whole n in [-126, 127]
    [[nodiscard]] inline f32x8 pow2(f32x8 n) noexcept
    {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
    }

    // (lanes 0-3 + lanes 4-7), then pairwise down to one
    [[nodiscard]] inline float sum(f32x8 v) noexcept
    {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        return _mm_cvtss_f32(s);
    }

    [[nodiscard]] inline float max_of(f32x8 v) noexcept
    {
        __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_max_ps(s, _mm_movehl_ps(s, s));
        s = _mm_max_ss(s, _mm_movehdup_ps(s));
        return _mm_cvtss_f32(s);
    }

    // 16 bfloat16 values as floats: the first 8 in lo, the rest in hi (exact)
    inline void widen_bf16(const std::uint16_t *p, f32x8 &lo, f32x8 &hi) noexcept
    {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
        lo = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(raw)), 16));
        hi = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(raw, 1)), 16));
    }

    // 16 int8 values as floats
    inline void widen_i8(const std::int8_t *p, f32x8 &lo, f32x8 &hi) noexcept
    {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
        hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
    }

#elif defined(COHEAR_SIMD_NEON)

    struct f32x8
    {
        float32x4_t lo;
        float32x4_t hi;
    };

    struct i32x8
    {
        int32x4_t lo;
        int32x4_t hi;
    };

    [[nodiscard]] inline f32x8 zero() noexcept { return {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)}; }
    [[nodiscard]] inline f32x8 set(float x) noexcept { return {vdupq_n_f32(x), vdupq_n_f32(x)}; }
    [[nodiscard]] inline f32x8 load(const float *p) noexcept { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
    [[nodiscard]] inline f32x8 broadcast(const float *p) noexcept { return set(*p); }
    inline void store(float *p, f32x8 x) noexcept
    {
        vst1q_f32(p, x.lo);
        vst1q_f32(p + 4, x.hi);
    }

    [[nodiscard]] inline f32x8 add(f32x8 a, f32x8 b) noexcept { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
    [[nodiscard]] inline f32x8 sub(f32x8 a, f32x8 b) noexcept { return {vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)}; }
    [[nodiscard]] inline f32x8 mul(f32x8 a, f32x8 b) noexcept { return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)}; }
    [[nodiscard]] inline f32x8 div(f32x8 a, f32x8 b) noexcept { return {vdivq_f32(a.lo, b.lo), vdivq_f32(a.hi, b.hi)}; }
    [[nodiscard]] inline f32x8 min(f32x8 a, f32x8 b) noexcept { return {vminq_f32(a.lo, b.lo), vminq_f32(a.hi, b.hi)}; }
    [[nodiscard]] inline f32x8 max(f32x8 a, f32x8 b) noexcept { return {vmaxq_f32(a.lo, b.lo), vmaxq_f32(a.hi, b.hi)}; }
    [[nodiscard]] inline f32x8 fma(f32x8 a, f32x8 b, f32x8 c) noexcept
    {
        return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
    }
    [[nodiscard]] inline f32x8 fnma(f32x8 a, f32x8 b, f32x8 c) noexcept
    {
        return {vfmsq_f32(c.lo, a.lo, b.lo), vfmsq_f32(c.hi, a.hi, b.hi)};
    }
    [[nodiscard]] inline f32x8 round(f32x8 x) noexcept { return {vrndnq_f32(x.lo), vrndnq_f32(x.hi)}; }
    [[nodiscard]] inline i32x8 to_int(f32x8 x) noexcept { return {vcvtnq_s32_f32(x.lo), vcvtnq_s32_f32(x.hi)}; }
    inline void store(std::int32_t *p, i32x8 x) noexcept
    {
        vst1q_s32(p, x.lo);
        vst1q_s32(p + 4, x.hi);
    }

    [[nodiscard]] inline f32x8 pow2(f32x8 n) noexcept
    {
        const int32x4_t bias = vdupq_n_s32(127);
        return {vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n.lo), bias), 23)),
            vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n.hi), bias), 23))};
    }

    [[nodiscard]] inline float sum(f32x8 v) noexcept
    {
        const float32x4_t s = vaddq_f32(v.lo, v.hi);
        const float32x2_t pair = vadd_f32(vget_low_f32(s), vget_high_f32(s));
        return vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
    }

    [[nodiscard]] inline float max_of(f32x8 v) noexcept
    {
        const float32x4_t s = vmaxq_f32(v.lo, v.hi);
        const float32x2_t pair = vmax_f32(vget_low_f32(s), vget_high_f32(s));
        const float a = vget_lane_f32(pair, 0);
        const float b = vget_lane_f32(pair, 1);
        return a > b ? a : b;
    }

    inline void widen_bf16(const std::uint16_t *p, f32x8 &lo, f32x8 &hi) noexcept
    {
        const uint16x8_t a = vld1q_u16(p);
        const uint16x8_t b = vld1q_u16(p + 8);
        lo = {vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16)), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(a), 16))};
        hi = {vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16))};
    }

    inline void widen_i8(const std::int8_t *p, f32x8 &lo, f32x8 &hi) noexcept
    {
        const int8x16_t raw = vld1q_s8(p);
        const int16x8_t a = vmovl_s8(vget_low_s8(raw));
        const int16x8_t b = vmovl_s8(vget_high_s8(raw));
        lo = {vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(a)))};
        hi = {vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(b)))};
    }

#else

    // portable fallback: correct everywhere, fast nowhere
    struct f32x8
    {
        float v[8];
    };

    struct i32x8
    {
        std::int32_t v[8];
    };

    template <typename F>
    [[nodiscard]] inline f32x8 map(F f) noexcept
    {
        f32x8 out;
        for (int i = 0; i < 8; ++i)
            out.v[i] = f(i);
        return out;
    }

    [[nodiscard]] inline f32x8 zero() noexcept { return map([](int) { return 0.0f; }); }
    [[nodiscard]] inline f32x8 set(float x) noexcept { return map([&](int) { return x; }); }
    [[nodiscard]] inline f32x8 load(const float *p) noexcept { return map([&](int i) { return p[i]; }); }
    [[nodiscard]] inline f32x8 broadcast(const float *p) noexcept { return set(*p); }
    inline void store(float *p, f32x8 x) noexcept { std::memcpy(p, x.v, sizeof x.v); }

    [[nodiscard]] inline f32x8 add(f32x8 a, f32x8 b) noexcept { return map([&](int i) { return a.v[i] + b.v[i]; }); }
    [[nodiscard]] inline f32x8 sub(f32x8 a, f32x8 b) noexcept { return map([&](int i) { return a.v[i] - b.v[i]; }); }
    [[nodiscard]] inline f32x8 mul(f32x8 a, f32x8 b) noexcept { return map([&](int i) { return a.v[i] * b.v[i]; }); }
    [[nodiscard]] inline f32x8 div(f32x8 a, f32x8 b) noexcept { return map([&](int i) { return a.v[i] / b.v[i]; }); }
    [[nodiscard]] inline f32x8 min(f32x8 a, f32x8 b) noexcept
    {
        return map([&](int i) { return a.v[i] < b.v[i] ? a.v[i] : b.v[i]; });
    }
    [[nodiscard]] inline f32x8 max(f32x8 a, f32x8 b) noexcept
    {
        return map([&](int i) { return a.v[i] > b.v[i] ? a.v[i] : b.v[i]; });
    }
    [[nodiscard]] inline f32x8 fma(f32x8 a, f32x8 b, f32x8 c) noexcept
    {
        return map([&](int i) { return std::fma(a.v[i], b.v[i], c.v[i]); });
    }
    [[nodiscard]] inline f32x8 fnma(f32x8 a, f32x8 b, f32x8 c) noexcept
    {
        return map([&](int i) { return std::fma(-a.v[i], b.v[i], c.v[i]); });
    }
    [[nodiscard]] inline f32x8 round(f32x8 x) noexcept { return map([&](int i) { return std::nearbyint(x.v[i]); }); }
    [[nodiscard]] inline i32x8 to_int(f32x8 x) noexcept
    {
        i32x8 out;
        for (int i = 0; i < 8; ++i)
            out.v[i] = static_cast<std::int32_t>(std::nearbyint(x.v[i]));
        return out;
    }
    inline void store(std::int32_t *p, i32x8 x) noexcept { std::memcpy(p, x.v, sizeof x.v); }

    [[nodiscard]] inline f32x8 pow2(f32x8 n) noexcept
    {
        return map([&](int i) {
            const auto bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(n.v[i]) + 127) << 23;
            float out;
            std::memcpy(&out, &bits, sizeof out);
            return out;
        });
    }

    [[nodiscard]] inline float sum(f32x8 v) noexcept
    {
        float s[4];
        for (int i = 0; i < 4; ++i)
            s[i] = v.v[i] + v.v[i + 4];
        return (s[0] + s[2]) + (s[1] + s[3]);
    }

    [[nodiscard]] inline float max_of(f32x8 v) noexcept
    {
        float m = v.v[0];
        for (int i = 1; i < 8; ++i)
            m = v.v[i] > m ? v.v[i] : m;
        return m;
    }

    inline void widen_bf16(const std::uint16_t *p, f32x8 &lo, f32x8 &hi) noexcept
    {
        const auto widen = [](std::uint16_t bits) {
            const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
            float out;
            std::memcpy(&out, &wide, sizeof out);
            return out;
        };
        lo = map([&](int i) { return widen(p[i]); });
        hi = map([&](int i) { return widen(p[i + 8]); });
    }

    inline void widen_i8(const std::int8_t *p, f32x8 &lo, f32x8 &hi) noexcept
    {
        lo = map([&](int i) { return static_cast<float>(p[i]); });
        hi = map([&](int i) { return static_cast<float>(p[i + 8]); });
    }

#endif

    // e^x within about 1 ulp (Cephes): x = n ln2 + r, e^r by a degree-5 polynomial, 2^n by the exponent bits;
    // saturates outside [-87.3, 88.7]
    [[nodiscard]] inline f32x8 exp(f32x8 x) noexcept
    {
        x = min(x, set(88.3762626647949f));
        x = max(x, set(-87.3365447505531f));
        const f32x8 n = round(mul(x, set(1.44269504088896341f)));
        // r = x - n ln2, ln2 split in two for precision
        f32x8 r = fnma(n, set(0.693359375f), x);
        r = fnma(n, set(-2.12194440e-4f), r);
        f32x8 p = set(1.9875691500e-4f);
        p = fma(p, r, set(1.3981999507e-3f));
        p = fma(p, r, set(8.3334519073e-3f));
        p = fma(p, r, set(4.1665795894e-2f));
        p = fma(p, r, set(1.6666665459e-1f));
        p = fma(p, r, set(5.0000001201e-1f));
        p = fma(p, mul(r, r), add(r, set(1.0f)));
        return mul(p, pow2(n));
    }
}
