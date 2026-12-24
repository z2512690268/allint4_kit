// [AllINT4 Kit v4.1] Zero-Dependency Native CPU SIMD + OpenMP/std::thread High-Speed Backend
//   - Single-barrier fused Tri-Phase Linear (pad + perm + FWHT128 + E5M3 + 1/2-slice + 4-row-tiled GEMM + bias)
//   - Single-unpack dual-slice dot product (dot128_u4_s8_dual) + 4-row SIMD register tiling + prefetch
//   - Zero heap malloc/free per token (reusable aligned scratch buffers), ZERO FP64!
//   - Bit-exact identity with NVIDIA CUDA __dp4a and pure-PyTorch int32 reference!
//   - ISAs: x86_64 AVX-512 VNNI, x86_64 AVX2, ARM64 NEON SDOT, Scalar C++17.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#else
#include <thread>
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#define ALLINT4_CPU_AVX512VNNI 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define ALLINT4_CPU_AVX2 1
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define ALLINT4_CPU_NEON_SDOT 1
#endif

namespace {

inline void prefetch_ro(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
#else
    (void)p;
#endif
}

template <typename Fn>
inline void parallel_for_range(int total, Fn&& fn) {
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total; ++i) {
        fn(i);
    }
#else
    int n_threads = (int)std::thread::hardware_concurrency();
    if (n_threads < 1) n_threads = 1;
    if (n_threads > total) n_threads = total;
    if (n_threads <= 1) {
        for (int i = 0; i < total; ++i) fn(i);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    int chunk = (total + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        int e = std::min(total, s + chunk);
        if (s >= e) break;
        workers.emplace_back([s, e, &fn]() {
            for (int i = s; i < e; ++i) fn(i);
        });
    }
    for (auto& w : workers) w.join();
#endif
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float quant_e5m3_ceil_scalar(float s_raw) {
    float sf = std::min(std::max(s_raw, 3.0517578125e-5f), 122880.0f);
    int e = 0;
    float m = frexpf(sf, &e);
    float mant = ceilf((m * 2.0f - 1.0f) * 8.0f);
    if (mant >= 8.0f) {
        mant = 0.0f;
    } else {
        e -= 1;
    }
    return ldexpf(1.0f + mant * 0.125f, e);
}

inline int8_t clamp_i4_s8(float v) {
    int32_t q = (int32_t)nearbyintf(v);
    if (q < -7) q = -7;
    if (q > 7) q = 7;
    return (int8_t)q;
}

inline void fwht128_inplace(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        const int step = h << 1;
        for (int base = 0; base < 128; base += step) {
            for (int j = 0; j < h; ++j) {
                float a = v[base + j];
                float b = v[base + j + h];
                v[base + j] = a + b;
                v[base + j + h] = a - b;
            }
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    for (int j = 0; j < 128; ++j) v[j] *= inv_sqrt128;
}

// Reusable scratch buffer (zero per-call malloc/free!)
struct CpuGemmScratch {
    std::vector<int8_t> x0_e, x0_o, x1_e, x1_o;
    std::vector<int32_t> x0_s8, x1_s8;
    std::vector<float> sx;

    void ensure(size_t mg, bool need_x1, bool need_sx) {
        if (x0_e.size() < mg * 64) {
            x0_e.resize(mg * 64);
            x0_o.resize(mg * 64);
            x0_s8.resize(mg);
        }
        if (need_x1 && x1_e.size() < mg * 64) {
            x1_e.resize(mg * 64);
            x1_o.resize(mg * 64);
            x1_s8.resize(mg);
        }
        if (need_sx && sx.size() < mg) {
            sx.resize(mg);
        }
    }
};

thread_local CpuGemmScratch g_scratch;

// Single-slice exact int32 dot product between 128-element packed uint8 weights (w_u = w_s8 + 8)
// and pre-deinterleaved signed int8 activations (x_even[64], x_odd[64]).
inline int32_t dot128_u4_s8(const uint8_t* w_u8, const int8_t* x_even, const int8_t* x_odd, int32_t sum_x8) {
#if defined(ALLINT4_CPU_AVX512VNNI)
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    __m512i wb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_u8));
    __m512i w_lo = _mm512_and_si512(wb, mask0f);
    __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(wb, 4), mask0f);
    __m512i xe = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_even));
    __m512i xo = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_odd));
    __m512i acc = _mm512_setzero_si512();
    acc = _mm512_dpbusd_epi32(acc, w_lo, xe);
    acc = _mm512_dpbusd_epi32(acc, w_hi, xo);
    return _mm512_reduce_add_epi32(acc) - sum_x8;
#elif defined(ALLINT4_CPU_AVX2)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i wb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_u8));
    __m256i wb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_u8 + 32));
    __m256i wlo0 = _mm256_and_si256(wb0, mask0f);
    __m256i whi0 = _mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask0f);
    __m256i wlo1 = _mm256_and_si256(wb1, mask0f);
    __m256i whi1 = _mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask0f);
    __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even));
    __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + 32));
    __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd));
    __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + 32));
    __m256i p0 = _mm256_maddubs_epi16(wlo0, xe0);
    __m256i p1 = _mm256_maddubs_epi16(whi0, xo0);
    __m256i p2 = _mm256_maddubs_epi16(wlo1, xe1);
    __m256i p3 = _mm256_maddubs_epi16(whi1, xo1);
    __m256i s32 = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16)),
        _mm256_add_epi32(_mm256_madd_epi16(p2, ones16), _mm256_madd_epi16(p3, ones16))
    );
    __m128i lo128 = _mm256_castsi256_si128(s32);
    __m128i hi128 = _mm256_extracti128_si256(s32, 1);
    __m128i sum128 = _mm_add_epi32(lo128, hi128);
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0x4E));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0xB1));
    return _mm_cvtsi128_si32(sum128) - sum_x8;
#elif defined(ALLINT4_CPU_NEON_SDOT)
    (void)sum_x8;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    int32x4_t acc = vdupq_n_s32(0);
    for (int j = 0; j < 64; j += 16) {
        uint8x16_t wb = vld1q_u8(w_u8 + j);
        int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(wb, mask0f)), eight);
        int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(wb, 4)), eight);
        int8x16_t xe = vld1q_s8(x_even + j);
        int8x16_t xo = vld1q_s8(x_odd + j);
        acc = vdotq_s32(acc, wlo, xe);
        acc = vdotq_s32(acc, whi, xo);
    }
    return vaddvq_s32(acc);
#else
    (void)sum_x8;
    int32_t acc = 0;
    for (int j = 0; j < 64; ++j) {
        uint8_t b = w_u8[j];
        int32_t wl = (int32_t)(b & 0x0F) - 8;
        int32_t wh = (int32_t)(b >> 4) - 8;
        acc += wl * (int32_t)x_even[j] + wh * (int32_t)x_odd[j];
    }
    return acc;
#endif
}

// Single-unpack DUAL-SLICE exact int32 dot product: unpacks w_u8[64] ONCE to compute both (c0, c1)!
inline void dot128_u4_s8_dual(
    const uint8_t* w_u8,
    const int8_t* xe0, const int8_t* xo0, int32_t sum0_x8,
    const int8_t* xe1, const int8_t* xo1, int32_t sum1_x8,
    int32_t& out0, int32_t& out1
) {
#if defined(ALLINT4_CPU_AVX512VNNI)
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    __m512i wb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_u8));
    __m512i w_lo = _mm512_and_si512(wb, mask0f);
    __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(wb, 4), mask0f);
    __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xe0)));
    a0 = _mm512_dpbusd_epi32(a0, w_hi, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xo0)));
    __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_lo, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xe1)));
    a1 = _mm512_dpbusd_epi32(a1, w_hi, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xo1)));
    out0 = _mm512_reduce_add_epi32(a0) - sum0_x8;
    out1 = _mm512_reduce_add_epi32(a1) - sum1_x8;
#elif defined(ALLINT4_CPU_AVX2)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i wb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_u8));
    __m256i wb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_u8 + 32));
    __m256i wlo0 = _mm256_and_si256(wb0, mask0f);
    __m256i whi0 = _mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask0f);
    __m256i wlo1 = _mm256_and_si256(wb1, mask0f);
    __m256i whi1 = _mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask0f);
    auto _hsum = [&](__m256i s32) -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
    };
    __m256i s0 = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wlo0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe0))), ones16),
                         _mm256_madd_epi16(_mm256_maddubs_epi16(whi0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo0))), ones16)),
        _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wlo1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe0 + 32))), ones16),
                         _mm256_madd_epi16(_mm256_maddubs_epi16(whi1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo0 + 32))), ones16))
    );
    __m256i s1 = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wlo0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe1))), ones16),
                         _mm256_madd_epi16(_mm256_maddubs_epi16(whi0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo1))), ones16)),
        _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wlo1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe1 + 32))), ones16),
                         _mm256_madd_epi16(_mm256_maddubs_epi16(whi1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo1 + 32))), ones16))
    );
    out0 = _hsum(s0) - sum0_x8;
    out1 = _hsum(s1) - sum1_x8;
#elif defined(ALLINT4_CPU_NEON_SDOT)
    (void)sum0_x8;
    (void)sum1_x8;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    for (int j = 0; j < 64; j += 16) {
        uint8x16_t wb = vld1q_u8(w_u8 + j);
        int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(wb, mask0f)), eight);
        int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(wb, 4)), eight);
        a0 = vdotq_s32(a0, wlo, vld1q_s8(xe0 + j));
        a0 = vdotq_s32(a0, whi, vld1q_s8(xo0 + j));
        a1 = vdotq_s32(a1, wlo, vld1q_s8(xe1 + j));
        a1 = vdotq_s32(a1, whi, vld1q_s8(xo1 + j));
    }
    out0 = vaddvq_s32(a0);
    out1 = vaddvq_s32(a1);
#else
    (void)sum0_x8; (void)sum1_x8;
    int32_t a0 = 0, a1 = 0;
    for (int j = 0; j < 64; ++j) {
        uint8_t b = w_u8[j];
        int32_t wl = (int32_t)(b & 0x0F) - 8;
        int32_t wh = (int32_t)(b >> 4) - 8;
        a0 += wl * (int32_t)xe0[j] + wh * (int32_t)xo0[j];
        a1 += wl * (int32_t)xe1[j] + wh * (int32_t)xo1[j];
    }
    out0 = a0; out1 = a1;
#endif
}

// 4-row register-tiled group-128 accumulator (loads xe0/xo0/xe1/xo1 ONCE into SIMD registers across 4 rows!)
inline void accum_4rows_g128(
    const uint8_t* w0_r0, const uint8_t* w0_r1, const uint8_t* w0_r2, const uint8_t* w0_r3,
    const uint8_t* w1_r0, const uint8_t* w1_r1, const uint8_t* w1_r2, const uint8_t* w1_r3,
    const float* sw_r0, const float* sw_r1, const float* sw_r2, const float* sw_r3,
    const int8_t* x0_e, const int8_t* x0_o, const int32_t* x0_s8,
    const int8_t* x1_e, const int8_t* x1_o, const int32_t* x1_s8,
    const float* sx_row,
    int G, int has_x1, int has_w1,
    float& y0, float& y1, float& y2, float& y3
) {
#if defined(ALLINT4_CPU_AVX512VNNI)
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    for (int g = 0; g < G; ++g) {
        const size_t go = (size_t)g * 64;
        if (g + 2 < G) {
            const size_t gp = (size_t)(g + 2) * 64;
            prefetch_ro(w0_r0 + gp); prefetch_ro(w0_r1 + gp);
            prefetch_ro(w0_r2 + gp); prefetch_ro(w0_r3 + gp);
            if (has_w1) {
                prefetch_ro(w1_r0 + gp); prefetch_ro(w1_r1 + gp);
                prefetch_ro(w1_r2 + gp); prefetch_ro(w1_r3 + gp);
            }
        }
        const __m512i xe0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x0_e + go));
        const __m512i xo0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x0_o + go));
        const int32_t s0_x8 = x0_s8[g];
        const float sxg = sx_row[g];
        if (has_x1) {
            const __m512i xe1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x1_e + go));
            const __m512i xo1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x1_o + go));
            const int32_t s1_x8 = x1_s8[g];
            if (has_w1) {
                auto _row = [&](const uint8_t* p0, const uint8_t* p1, float swg) -> float {
                    __m512i wb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0));
                    __m512i wl0 = _mm512_and_si512(wb0, mask0f);
                    __m512i wh0 = _mm512_and_si512(_mm512_srli_epi16(wb0, 4), mask0f);
                    int32_t c00 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), wl0, xe0), wh0, xo0)) - s0_x8;
                    int32_t c10 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), wl0, xe1), wh0, xo1)) - s1_x8;
                    __m512i wb1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1));
                    __m512i wl1 = _mm512_and_si512(wb1, mask0f);
                    __m512i wh1 = _mm512_and_si512(_mm512_srli_epi16(wb1, 4), mask0f);
                    int32_t c01 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), wl1, xe0), wh1, xo0)) - s0_x8;
                    int32_t c11 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), wl1, xe1), wh1, xo1)) - s1_x8;
                    float term = (float)c00 + (float)(c01 + c10) * 0.0625f + (float)c11 * 0.00390625f;
                    return term * (sxg * swg);
                };
                y0 += _row(w0_r0 + go, w1_r0 + go, sw_r0[g]);
                y1 += _row(w0_r1 + go, w1_r1 + go, sw_r1[g]);
                y2 += _row(w0_r2 + go, w1_r2 + go, sw_r2[g]);
                y3 += _row(w0_r3 + go, w1_r3 + go, sw_r3[g]);
            } else {
                auto _row = [&](const uint8_t* p0, float swg) -> float {
                    __m512i wb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0));
                    __m512i wl0 = _mm512_and_si512(wb0, mask0f);
                    __m512i wh0 = _mm512_and_si512(_mm512_srli_epi16(wb0, 4), mask0f);
                    int32_t c00 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), wl0, xe0), wh0, xo0)) - s0_x8;
                    int32_t c10 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), wl0, xe1), wh0, xo1)) - s1_x8;
                    float term = (float)c00 + (float)c10 * 0.0625f;
                    return term * (sxg * swg);
                };
                y0 += _row(w0_r0 + go, sw_r0[g]);
                y1 += _row(w0_r1 + go, sw_r1[g]);
                y2 += _row(w0_r2 + go, sw_r2[g]);
                y3 += _row(w0_r3 + go, sw_r3[g]);
            }
        } else if (has_w1) {
            auto _row = [&](const uint8_t* p0, const uint8_t* p1, float swg) -> float {
                __m512i wb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0));
                int32_t c00 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(wb0, mask0f), xe0), _mm512_and_si512(_mm512_srli_epi16(wb0, 4), mask0f), xo0)) - s0_x8;
                __m512i wb1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1));
                int32_t c01 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(wb1, mask0f), xe0), _mm512_and_si512(_mm512_srli_epi16(wb1, 4), mask0f), xo0)) - s0_x8;
                return ((float)c00 + (float)c01 * 0.0625f) * (sxg * swg);
            };
            y0 += _row(w0_r0 + go, w1_r0 + go, sw_r0[g]);
            y1 += _row(w0_r1 + go, w1_r1 + go, sw_r1[g]);
            y2 += _row(w0_r2 + go, w1_r2 + go, sw_r2[g]);
            y3 += _row(w0_r3 + go, w1_r3 + go, sw_r3[g]);
        } else {
            auto _row = [&](const uint8_t* p0, float swg) -> float {
                __m512i wb0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0));
                int32_t c00 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(wb0, mask0f), xe0), _mm512_and_si512(_mm512_srli_epi16(wb0, 4), mask0f), xo0)) - s0_x8;
                return (float)c00 * (sxg * swg);
            };
            y0 += _row(w0_r0 + go, sw_r0[g]);
            y1 += _row(w0_r1 + go, sw_r1[g]);
            y2 += _row(w0_r2 + go, sw_r2[g]);
            y3 += _row(w0_r3 + go, sw_r3[g]);
        }
    }
#else
    const uint8_t* w0s[4] = {w0_r0, w0_r1, w0_r2, w0_r3};
    const uint8_t* w1s[4] = {w1_r0, w1_r1, w1_r2, w1_r3};
    const float* sws[4] = {sw_r0, sw_r1, sw_r2, sw_r3};
    float ys[4] = {y0, y1, y2, y3};
    for (int g = 0; g < G; ++g) {
        const size_t go = (size_t)g * 64;
        if (g + 2 < G) {
            const size_t gp = (size_t)(g + 2) * 64;
            for (int r = 0; r < 4; ++r) prefetch_ro(w0s[r] + gp);
        }
        const int8_t* xe0 = x0_e + go;
        const int8_t* xo0 = x0_o + go;
        const int32_t s0 = x0_s8[g];
        const float sxg = sx_row[g];
        if (has_x1) {
            const int8_t* xe1 = x1_e + go;
            const int8_t* xo1 = x1_o + go;
            const int32_t s1 = x1_s8[g];
            for (int r = 0; r < 4; ++r) {
                int32_t c00, c10;
                dot128_u4_s8_dual(w0s[r] + go, xe0, xo0, s0, xe1, xo1, s1, c00, c10);
                float term = (float)c00;
                if (has_w1) {
                    int32_t c01, c11;
                    dot128_u4_s8_dual(w1s[r] + go, xe0, xo0, s0, xe1, xo1, s1, c01, c11);
                    term += (float)(c01 + c10) * 0.0625f + (float)c11 * 0.00390625f;
                } else {
                    term += (float)c10 * 0.0625f;
                }
                ys[r] += term * (sxg * sws[r][g]);
            }
        } else {
            for (int r = 0; r < 4; ++r) {
                int32_t c00 = dot128_u4_s8(w0s[r] + go, xe0, xo0, s0);
                float term = (float)c00;
                if (has_w1) {
                    int32_t c01 = dot128_u4_s8(w1s[r] + go, xe0, xo0, s0);
                    term += (float)c01 * 0.0625f;
                }
                ys[r] += term * (sxg * sws[r][g]);
            }
        }
    }
    y0 = ys[0]; y1 = ys[1]; y2 = ys[2]; y3 = ys[3];
#endif
}

inline float accum_1row_g128(
    const uint8_t* w0_r, const uint8_t* w1_r, const float* sw_r,
    const int8_t* x0_e, const int8_t* x0_o, const int32_t* x0_s8,
    const int8_t* x1_e, const int8_t* x1_o, const int32_t* x1_s8,
    const float* sx_row,
    int G, int has_x1, int has_w1
) {
    float acc_y = 0.0f;
    for (int g = 0; g < G; ++g) {
        const size_t go = (size_t)g * 64;
        const int8_t* xe0 = x0_e + go;
        const int8_t* xo0 = x0_o + go;
        float term;
        if (has_x1) {
            const int8_t* xe1 = x1_e + go;
            const int8_t* xo1 = x1_o + go;
            int32_t c00, c10;
            dot128_u4_s8_dual(w0_r + go, xe0, xo0, x0_s8[g], xe1, xo1, x1_s8[g], c00, c10);
            term = (float)c00;
            if (has_w1) {
                int32_t c01, c11;
                dot128_u4_s8_dual(w1_r + go, xe0, xo0, x0_s8[g], xe1, xo1, x1_s8[g], c01, c11);
                term += (float)(c01 + c10) * 0.0625f + (float)c11 * 0.00390625f;
            } else {
                term += (float)c10 * 0.0625f;
            }
        } else {
            int32_t c00 = dot128_u4_s8(w0_r + go, xe0, xo0, x0_s8[g]);
            term = (float)c00;
            if (has_w1) {
                int32_t c01 = dot128_u4_s8(w1_r + go, xe0, xo0, x0_s8[g]);
                term += (float)c01 * 0.0625f;
            }
        }
        acc_y += term * (sx_row[g] * sw_r[g]);
    }
    return acc_y;
}

inline int32_t dot_s8_s8(const int8_t* a, const int8_t* b, int K) {
    int k = 0;
    int32_t acc = 0;
#if defined(ALLINT4_CPU_AVX512VNNI)
    const __m512i eight = _mm512_set1_epi8(8);
    __m512i vacc = _mm512_setzero_si512();
    __m512i vsum_b = _mm512_setzero_si512();
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    for (; k + 64 <= K; k += 64) {
        __m512i va = _mm512_add_epi8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(a + k)), eight);
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b + k));
        vacc = _mm512_dpbusd_epi32(vacc, va, vb);
        vsum_b = _mm512_dpbusd_epi32(vsum_b, ones_u8, vb);
    }
    acc = _mm512_reduce_add_epi32(vacc) - 8 * _mm512_reduce_add_epi32(vsum_b);
#elif defined(ALLINT4_CPU_AVX2)
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i vacc = _mm256_setzero_si256();
    __m256i vsum_b = _mm256_setzero_si256();
    for (; k + 32 <= K; k += 32) {
        __m256i va = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)), eight);
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(_mm256_maddubs_epi16(va, vb), ones16));
        vsum_b = _mm256_add_epi32(vsum_b, _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vb), ones16));
    }
    __m128i lo = _mm256_castsi256_si128(vacc), hi = _mm256_extracti128_si256(vacc, 1);
    __m128i s = _mm_add_epi32(lo, hi); s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E)); s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    __m128i lob = _mm256_castsi256_si128(vsum_b), hib = _mm256_extracti128_si256(vsum_b, 1);
    __m128i sb = _mm_add_epi32(lob, hib); sb = _mm_add_epi32(sb, _mm_shuffle_epi32(sb, 0x4E)); sb = _mm_add_epi32(sb, _mm_shuffle_epi32(sb, 0xB1));
    acc = _mm_cvtsi128_si32(s) - 8 * _mm_cvtsi128_si32(sb);
#elif defined(ALLINT4_CPU_NEON_SDOT)
    int32x4_t vacc = vdupq_n_s32(0);
    for (; k + 16 <= K; k += 16) {
        vacc = vdotq_s32(vacc, vld1q_s8(a + k), vld1q_s8(b + k));
    }
    acc = vaddvq_s32(vacc);
#endif
    for (; k < K; ++k) acc += (int32_t)a[k] * (int32_t)b[k];
    return acc;
}

} // namespace

extern "C" {

const char* cpu_allint4_isa_name() {
#if defined(ALLINT4_CPU_AVX512VNNI)
    return "x86_64_AVX512_VNNI";
#elif defined(ALLINT4_CPU_AVX2)
    return "x86_64_AVX2";
#elif defined(ALLINT4_CPU_NEON_SDOT)
    return "ARM64_NEON_SDOT";
#else
    return "Scalar_INT32";
#endif
}

// Direct-uint8 Group-128 INT4 x INT4 GEMM on CPU (4-row register-tiled + dual-slice + zero-malloc):
void cpu_g128_u8_gemm(
    const int8_t* x0, const int8_t* x1, const float* sx,
    const uint8_t* w0_u8, const uint8_t* w1_u8, const float* sw_ng,
    float* Y, int M, int N, int K, int has_x1, int has_w1
) {
    const int G = K / 128;
    const int K2 = K / 2;
    const size_t MG = (size_t)M * (size_t)G;
    g_scratch.ensure(MG, has_x1 != 0, false);

    int8_t* x0_e = g_scratch.x0_e.data();
    int8_t* x0_o = g_scratch.x0_o.data();
    int32_t* x0_s8 = g_scratch.x0_s8.data();
    int8_t* x1_e = has_x1 ? g_scratch.x1_e.data() : nullptr;
    int8_t* x1_o = has_x1 ? g_scratch.x1_o.data() : nullptr;
    int32_t* x1_s8 = has_x1 ? g_scratch.x1_s8.data() : nullptr;
    const int n_blks = (N + 3) / 4;

#if defined(_OPENMP)
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int mg = 0; mg < (int)MG; ++mg) {
            const int m = mg / G;
            const int g = mg % G;
            const int8_t* src0 = x0 + ((size_t)m * K + (size_t)g * 128);
            int8_t* de0 = x0_e + (size_t)mg * 64;
            int8_t* do0 = x0_o + (size_t)mg * 64;
            int32_t s0 = 0;
            for (int j = 0; j < 64; ++j) {
                int8_t a = src0[2 * j], b = src0[2 * j + 1];
                de0[j] = a; do0[j] = b; s0 += (int32_t)a + (int32_t)b;
            }
            x0_s8[mg] = s0 * 8;
            if (has_x1) {
                const int8_t* src1 = x1 + ((size_t)m * K + (size_t)g * 128);
                int8_t* de1 = x1_e + (size_t)mg * 64;
                int8_t* do1 = x1_o + (size_t)mg * 64;
                int32_t s1 = 0;
                for (int j = 0; j < 64; ++j) {
                    int8_t a = src1[2 * j], b = src1[2 * j + 1];
                    de1[j] = a; do1[j] = b; s1 += (int32_t)a + (int32_t)b;
                }
                x1_s8[mg] = s1 * 8;
            }
        }
        #pragma omp for schedule(static)
        for (int nb = 0; nb < n_blks; ++nb) {
            const int n0 = nb * 4;
            if (n0 + 4 <= N) {
                const uint8_t* w0r0 = w0_u8 + (size_t)(n0 + 0) * K2;
                const uint8_t* w0r1 = w0_u8 + (size_t)(n0 + 1) * K2;
                const uint8_t* w0r2 = w0_u8 + (size_t)(n0 + 2) * K2;
                const uint8_t* w0r3 = w0_u8 + (size_t)(n0 + 3) * K2;
                const uint8_t* w1r0 = has_w1 ? (w1_u8 + (size_t)(n0 + 0) * K2) : nullptr;
                const uint8_t* w1r1 = has_w1 ? (w1_u8 + (size_t)(n0 + 1) * K2) : nullptr;
                const uint8_t* w1r2 = has_w1 ? (w1_u8 + (size_t)(n0 + 2) * K2) : nullptr;
                const uint8_t* w1r3 = has_w1 ? (w1_u8 + (size_t)(n0 + 3) * K2) : nullptr;
                const float* swr0 = sw_ng + (size_t)(n0 + 0) * G;
                const float* swr1 = sw_ng + (size_t)(n0 + 1) * G;
                const float* swr2 = sw_ng + (size_t)(n0 + 2) * G;
                const float* swr3 = sw_ng + (size_t)(n0 + 3) * G;
                for (int m = 0; m < M; ++m) {
                    const size_t mo = (size_t)m * G;
                    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                    accum_4rows_g128(
                        w0r0, w0r1, w0r2, w0r3, w1r0, w1r1, w1r2, w1r3, swr0, swr1, swr2, swr3,
                        x0_e + mo * 64, x0_o + mo * 64, x0_s8 + mo,
                        has_x1 ? (x1_e + mo * 64) : nullptr, has_x1 ? (x1_o + mo * 64) : nullptr, has_x1 ? (x1_s8 + mo) : nullptr,
                        sx + mo, G, has_x1, has_w1, y0, y1, y2, y3
                    );
                    float* Ym = Y + (size_t)m * N + n0;
                    Ym[0] = y0; Ym[1] = y1; Ym[2] = y2; Ym[3] = y3;
                }
            } else {
                for (int n = n0; n < N; ++n) {
                    const uint8_t* w0r = w0_u8 + (size_t)n * K2;
                    const uint8_t* w1r = has_w1 ? (w1_u8 + (size_t)n * K2) : nullptr;
                    const float* swr = sw_ng + (size_t)n * G;
                    for (int m = 0; m < M; ++m) {
                        const size_t mo = (size_t)m * G;
                        Y[(size_t)m * N + n] = accum_1row_g128(
                            w0r, w1r, swr,
                            x0_e + mo * 64, x0_o + mo * 64, x0_s8 + mo,
                            has_x1 ? (x1_e + mo * 64) : nullptr, has_x1 ? (x1_o + mo * 64) : nullptr, has_x1 ? (x1_s8 + mo) : nullptr,
                            sx + mo, G, has_x1, has_w1
                        );
                    }
                }
            }
        }
    }
#else
    for (int mg = 0; mg < (int)MG; ++mg) {
        const int m = mg / G, g = mg % G;
        const int8_t* src0 = x0 + ((size_t)m * K + (size_t)g * 128);
        int8_t* de0 = x0_e + (size_t)mg * 64; int8_t* do0 = x0_o + (size_t)mg * 64;
        int32_t s0 = 0;
        for (int j = 0; j < 64; ++j) { int8_t a = src0[2*j], b = src0[2*j+1]; de0[j] = a; do0[j] = b; s0 += (int32_t)a + (int32_t)b; }
        x0_s8[mg] = s0 * 8;
        if (has_x1) {
            const int8_t* src1 = x1 + ((size_t)m * K + (size_t)g * 128);
            int8_t* de1 = x1_e + (size_t)mg * 64; int8_t* do1 = x1_o + (size_t)mg * 64;
            int32_t s1 = 0;
            for (int j = 0; j < 64; ++j) { int8_t a = src1[2*j], b = src1[2*j+1]; de1[j] = a; do1[j] = b; s1 += (int32_t)a + (int32_t)b; }
            x1_s8[mg] = s1 * 8;
        }
    }
    parallel_for_range(n_blks, [&](int nb) {
        const int n0 = nb * 4;
        if (n0 + 4 <= N) {
            for (int m = 0; m < M; ++m) {
                const size_t mo = (size_t)m * G;
                float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                accum_4rows_g128(
                    w0_u8 + (size_t)(n0+0)*K2, w0_u8 + (size_t)(n0+1)*K2, w0_u8 + (size_t)(n0+2)*K2, w0_u8 + (size_t)(n0+3)*K2,
                    has_w1 ? w1_u8 + (size_t)(n0+0)*K2 : nullptr, has_w1 ? w1_u8 + (size_t)(n0+1)*K2 : nullptr,
                    has_w1 ? w1_u8 + (size_t)(n0+2)*K2 : nullptr, has_w1 ? w1_u8 + (size_t)(n0+3)*K2 : nullptr,
                    sw_ng + (size_t)(n0+0)*G, sw_ng + (size_t)(n0+1)*G, sw_ng + (size_t)(n0+2)*G, sw_ng + (size_t)(n0+3)*G,
                    x0_e + mo*64, x0_o + mo*64, x0_s8 + mo,
                    has_x1 ? x1_e + mo*64 : nullptr, has_x1 ? x1_o + mo*64 : nullptr, has_x1 ? x1_s8 + mo : nullptr,
                    sx + mo, G, has_x1, has_w1, y0, y1, y2, y3
                );
                float* Ym = Y + (size_t)m * N + n0;
                Ym[0] = y0; Ym[1] = y1; Ym[2] = y2; Ym[3] = y3;
            }
        } else {
            for (int n = n0; n < N; ++n) {
                for (int m = 0; m < M; ++m) {
                    const size_t mo = (size_t)m * G;
                    Y[(size_t)m * N + n] = accum_1row_g128(
                        w0_u8 + (size_t)n*K2, has_w1 ? w1_u8 + (size_t)n*K2 : nullptr, sw_ng + (size_t)n*G,
                        x0_e + mo*64, x0_o + mo*64, x0_s8 + mo,
                        has_x1 ? x1_e + mo*64 : nullptr, has_x1 ? x1_o + mo*64 : nullptr, has_x1 ? x1_s8 + mo : nullptr,
                        sx + mo, G, has_x1, has_w1
                    );
                }
            }
        }
    });
#endif
}

// =================================================================================================
// SINGLE-BARRIER FUSED TRI-PHASE LINEAR ON CPU (1 OpenMP parallel region for the ENTIRE layer!):
//   Fuses: BF16/FP32 read + pad + perm + hot(2-slice) + cold(FWHT128 + a2/a1) +
//          direct deinterleave + 4-row-tiled dual-slice GEMM (w2 + ca2 + ca1) + bias!
//   Zero malloc/free per token, zero intermediate Python tensors, zero transpose copies!
// =================================================================================================
void cpu_triphase_linear_u8(
    const void* x_in, int is_bf16,
    const int32_t* perm_i32,
    const uint8_t* w2_w0, const uint8_t* w2_w1, const float* w2_sw_ng,
    const uint8_t* ca2_w0, const float* ca2_sw_ng,
    const uint8_t* ca1_w0, const float* ca1_sw_ng,
    const float* bias,
    float* Y,
    int M, int N, int in_f, int k_pad,
    int n_w2, int n_a2_cold, int n_a1,
    float a1_clip
) {
    (void)k_pad;
    const int G_w2 = n_w2 / 128;
    const int G_a2 = n_a2_cold / 128;
    const int G_a1 = n_a1 / 128;
    const int G_tot = G_w2 + G_a2 + G_a1;
    const size_t MG = (size_t)M * (size_t)G_tot;
    const bool need_x1 = (G_w2 + G_a2) > 0;
    g_scratch.ensure(MG, need_x1, true);

    int8_t* x0_e = g_scratch.x0_e.data();
    int8_t* x0_o = g_scratch.x0_o.data();
    int32_t* x0_s8 = g_scratch.x0_s8.data();
    int8_t* x1_e = need_x1 ? g_scratch.x1_e.data() : nullptr;
    int8_t* x1_o = need_x1 ? g_scratch.x1_o.data() : nullptr;
    int32_t* x1_s8 = need_x1 ? g_scratch.x1_s8.data() : nullptr;
    float* sx_all = g_scratch.sx.data();

    const int K2_w2 = n_w2 / 2;
    const int K2_a2 = n_a2_cold / 2;
    const int K2_a1 = n_a1 / 2;
    const int n_blks = (N + 3) / 4;

    auto _prep_one_mg = [&](int mg) {
        const int m = mg / G_tot;
        const int g = mg % G_tot;
        const int col0 = g * 128;
        float buf[128];
        if (is_bf16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(x_in) + (size_t)m * in_f;
            if (perm_i32 != nullptr) {
                for (int j = 0; j < 128; ++j) {
                    int src_c = perm_i32[col0 + j];
                    buf[j] = (src_c >= 0 && src_c < in_f) ? bf16_to_f32(row[src_c]) : 0.0f;
                }
            } else {
                for (int j = 0; j < 128; ++j) {
                    int src_c = col0 + j;
                    buf[j] = (src_c < in_f) ? bf16_to_f32(row[src_c]) : 0.0f;
                }
            }
        } else {
            const float* row = reinterpret_cast<const float*>(x_in) + (size_t)m * in_f;
            if (perm_i32 != nullptr) {
                for (int j = 0; j < 128; ++j) {
                    int src_c = perm_i32[col0 + j];
                    buf[j] = (src_c >= 0 && src_c < in_f) ? row[src_c] : 0.0f;
                }
            } else {
                for (int j = 0; j < 128; ++j) {
                    int src_c = col0 + j;
                    buf[j] = (src_c < in_f) ? row[src_c] : 0.0f;
                }
            }
        }

        const bool is_cold = (g >= G_w2);
        const bool is_a1 = (g >= G_w2 + G_a2);
        if (is_cold) fwht128_inplace(buf);

        float amax = 0.0f;
        for (int j = 0; j < 128; ++j) {
            float a = fabsf(buf[j]);
            if (a > amax) amax = a;
        }
        float clip_r = is_a1 ? a1_clip : 1.0f;
        float div_s = is_a1 ? 7.0f : 7.4375f;
        float scale = quant_e5m3_ceil_scalar((std::max(amax, 1e-8f) * clip_r) / div_s);
        sx_all[mg] = scale;

        int8_t* de0 = x0_e + (size_t)mg * 64;
        int8_t* do0 = x0_o + (size_t)mg * 64;
        int32_t s0 = 0;
        if (!is_a1) {
            int8_t* de1 = x1_e + (size_t)mg * 64;
            int8_t* do1 = x1_o + (size_t)mg * 64;
            int32_t s1 = 0;
            for (int j = 0; j < 64; ++j) {
                float u0 = buf[2 * j] / scale;
                float u1 = buf[2 * j + 1] / scale;
                int8_t a0 = clamp_i4_s8(u0);
                int8_t b0 = clamp_i4_s8(u1);
                de0[j] = a0; do0[j] = b0; s0 += (int32_t)a0 + (int32_t)b0;
                int8_t a1 = clamp_i4_s8((u0 - (float)a0) * 16.0f);
                int8_t b1 = clamp_i4_s8((u1 - (float)b0) * 16.0f);
                de1[j] = a1; do1[j] = b1; s1 += (int32_t)a1 + (int32_t)b1;
            }
            x0_s8[mg] = s0 * 8;
            x1_s8[mg] = s1 * 8;
        } else {
            for (int j = 0; j < 64; ++j) {
                int8_t a0 = clamp_i4_s8(buf[2 * j] / scale);
                int8_t b0 = clamp_i4_s8(buf[2 * j + 1] / scale);
                de0[j] = a0; do0[j] = b0; s0 += (int32_t)a0 + (int32_t)b0;
            }
            x0_s8[mg] = s0 * 8;
        }
    };

    auto _gemm_one_nblk = [&](int nb) {
        const int n0 = nb * 4;
        if (n0 + 4 <= N) {
            for (int m = 0; m < M; ++m) {
                const size_t mo = (size_t)m * G_tot;
                float y0 = bias ? bias[n0 + 0] : 0.0f;
                float y1 = bias ? bias[n0 + 1] : 0.0f;
                float y2 = bias ? bias[n0 + 2] : 0.0f;
                float y3 = bias ? bias[n0 + 3] : 0.0f;
                if (G_w2 > 0) {
                    accum_4rows_g128(
                        w2_w0 + (size_t)(n0+0)*K2_w2, w2_w0 + (size_t)(n0+1)*K2_w2, w2_w0 + (size_t)(n0+2)*K2_w2, w2_w0 + (size_t)(n0+3)*K2_w2,
                        w2_w1 + (size_t)(n0+0)*K2_w2, w2_w1 + (size_t)(n0+1)*K2_w2, w2_w1 + (size_t)(n0+2)*K2_w2, w2_w1 + (size_t)(n0+3)*K2_w2,
                        w2_sw_ng + (size_t)(n0+0)*G_w2, w2_sw_ng + (size_t)(n0+1)*G_w2, w2_sw_ng + (size_t)(n0+2)*G_w2, w2_sw_ng + (size_t)(n0+3)*G_w2,
                        x0_e + mo*64, x0_o + mo*64, x0_s8 + mo,
                        x1_e + mo*64, x1_o + mo*64, x1_s8 + mo,
                        sx_all + mo, G_w2, 1, 1, y0, y1, y2, y3
                    );
                }
                if (G_a2 > 0) {
                    const size_t mo2 = mo + G_w2;
                    accum_4rows_g128(
                        ca2_w0 + (size_t)(n0+0)*K2_a2, ca2_w0 + (size_t)(n0+1)*K2_a2, ca2_w0 + (size_t)(n0+2)*K2_a2, ca2_w0 + (size_t)(n0+3)*K2_a2,
                        nullptr, nullptr, nullptr, nullptr,
                        ca2_sw_ng + (size_t)(n0+0)*G_a2, ca2_sw_ng + (size_t)(n0+1)*G_a2, ca2_sw_ng + (size_t)(n0+2)*G_a2, ca2_sw_ng + (size_t)(n0+3)*G_a2,
                        x0_e + mo2*64, x0_o + mo2*64, x0_s8 + mo2,
                        x1_e + mo2*64, x1_o + mo2*64, x1_s8 + mo2,
                        sx_all + mo2, G_a2, 1, 0, y0, y1, y2, y3
                    );
                }
                if (G_a1 > 0) {
                    const size_t mo1 = mo + G_w2 + G_a2;
                    accum_4rows_g128(
                        ca1_w0 + (size_t)(n0+0)*K2_a1, ca1_w0 + (size_t)(n0+1)*K2_a1, ca1_w0 + (size_t)(n0+2)*K2_a1, ca1_w0 + (size_t)(n0+3)*K2_a1,
                        nullptr, nullptr, nullptr, nullptr,
                        ca1_sw_ng + (size_t)(n0+0)*G_a1, ca1_sw_ng + (size_t)(n0+1)*G_a1, ca1_sw_ng + (size_t)(n0+2)*G_a1, ca1_sw_ng + (size_t)(n0+3)*G_a1,
                        x0_e + mo1*64, x0_o + mo1*64, x0_s8 + mo1,
                        nullptr, nullptr, nullptr,
                        sx_all + mo1, G_a1, 0, 0, y0, y1, y2, y3
                    );
                }
                float* Ym = Y + (size_t)m * N + n0;
                Ym[0] = y0; Ym[1] = y1; Ym[2] = y2; Ym[3] = y3;
            }
        } else {
            for (int n = n0; n < N; ++n) {
                for (int m = 0; m < M; ++m) {
                    const size_t mo = (size_t)m * G_tot;
                    float y = bias ? bias[n] : 0.0f;
                    if (G_w2 > 0) {
                        y += accum_1row_g128(
                            w2_w0 + (size_t)n*K2_w2, w2_w1 + (size_t)n*K2_w2, w2_sw_ng + (size_t)n*G_w2,
                            x0_e + mo*64, x0_o + mo*64, x0_s8 + mo,
                            x1_e + mo*64, x1_o + mo*64, x1_s8 + mo,
                            sx_all + mo, G_w2, 1, 1
                        );
                    }
                    if (G_a2 > 0) {
                        const size_t mo2 = mo + G_w2;
                        y += accum_1row_g128(
                            ca2_w0 + (size_t)n*K2_a2, nullptr, ca2_sw_ng + (size_t)n*G_a2,
                            x0_e + mo2*64, x0_o + mo2*64, x0_s8 + mo2,
                            x1_e + mo2*64, x1_o + mo2*64, x1_s8 + mo2,
                            sx_all + mo2, G_a2, 1, 0
                        );
                    }
                    if (G_a1 > 0) {
                        const size_t mo1 = mo + G_w2 + G_a2;
                        y += accum_1row_g128(
                            ca1_w0 + (size_t)n*K2_a1, nullptr, ca1_sw_ng + (size_t)n*G_a1,
                            x0_e + mo1*64, x0_o + mo1*64, x0_s8 + mo1,
                            nullptr, nullptr, nullptr,
                            sx_all + mo1, G_a1, 0, 0
                        );
                    }
                    Y[(size_t)m * N + n] = y;
                }
            }
        }
    };

#if defined(_OPENMP)
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int mg = 0; mg < (int)MG; ++mg) {
            _prep_one_mg(mg);
        }
        #pragma omp for schedule(static)
        for (int nb = 0; nb < n_blks; ++nb) {
            _gemm_one_nblk(nb);
        }
    }
#else
    parallel_for_range((int)MG, _prep_one_mg);
    parallel_for_range(n_blks, _gemm_one_nblk);
#endif
}

// Batched int8 x int8 -> int32 BMM on CPU: A[B, M, K] @ B_t[B, N, K]^T -> C[B, M, N]
void cpu_bmm_i8(
    const int8_t* A, const int8_t* B_t, int32_t* C,
    int B, int M, int N, int K
) {
    parallel_for_range(B * M, [&](int bm) {
        const int b = bm / M;
        const int m = bm % M;
        const int8_t* a_row = A + ((size_t)b * M + m) * K;
        const int8_t* b_mat = B_t + (size_t)b * N * K;
        int32_t* c_row = C + ((size_t)b * M + m) * N;
        for (int n = 0; n < N; ++n) {
            c_row[n] = dot_s8_s8(a_row, b_mat + (size_t)n * K, K);
        }
    });
}

// Standalone fused CPU activation prep (kept for s3 / s23 / moe3d modes)
void cpu_fused_act_prep(
    const float* x_in, const int32_t* perm_i32,
    int8_t* q0, int8_t* q1, int8_t* q2, float* sx,
    int M, int in_f, int k_pad, int col_start, int k_sub,
    int do_fwht, int n_slices
) {
    (void)k_pad;
    const int G = k_sub / 128;
    parallel_for_range(M * G, [&](int mg) {
        const int m = mg / G;
        const int g = mg % G;
        const float* row = x_in + (size_t)m * in_f;
        float buf[128];
        const int col0 = col_start + g * 128;
        if (perm_i32 != nullptr) {
            for (int j = 0; j < 128; ++j) {
                int src_c = perm_i32[col0 + j];
                buf[j] = (src_c >= 0 && src_c < in_f) ? row[src_c] : 0.0f;
            }
        } else {
            for (int j = 0; j < 128; ++j) {
                int src_c = col0 + j;
                buf[j] = (src_c < in_f) ? row[src_c] : 0.0f;
            }
        }
        if (do_fwht) fwht128_inplace(buf);
        float amax = 0.0f;
        for (int j = 0; j < 128; ++j) {
            float a = fabsf(buf[j]);
            if (a > amax) amax = a;
        }
        float div_s = (n_slices == 1) ? 7.0f : ((n_slices == 2) ? 7.4375f : 7.46484375f);
        float scale = quant_e5m3_ceil_scalar(std::max(amax, 1e-8f) / div_s);
        float inv_s = 1.0f / scale;
        sx[(size_t)m * G + g] = scale;
        int8_t* o0 = q0 + (size_t)m * k_sub + (size_t)g * 128;
        int8_t* o1 = (n_slices >= 2) ? (q1 + (size_t)m * k_sub + (size_t)g * 128) : nullptr;
        int8_t* o2 = (n_slices >= 3) ? (q2 + (size_t)m * k_sub + (size_t)g * 128) : nullptr;
        for (int j = 0; j < 128; ++j) {
            float u = buf[j] * inv_s;
            int8_t v0 = clamp_i4_s8(u);
            o0[j] = v0;
            if (n_slices >= 2) {
                float r1 = (u - (float)v0) * 16.0f;
                int8_t v1 = clamp_i4_s8(r1);
                o1[j] = v1;
                if (n_slices >= 3) {
                    o2[j] = clamp_i4_s8((r1 - (float)v1) * 16.0f);
                }
            }
        }
    });
}

} // extern "C"
