// BitPlane-ANN Core Engine (C++17, ARM64 NEON SDOT + x86-64 AVX2 + Scalar)
// IEEE-754 Binary64 Outward-Rounded Zero-False-Drop Certificate Engine:
// - Strict no-FMA-contraction binary64 reference oracle & certificate helpers
// - Binary64 half_x_sq (zero FP32 underflow at 2^-80, zero FP32 overflow at 2^66)
// - Build-time certified collinear beta_i with fallback to beta=0 under extreme cancellation
// - Bit-exact Stage-1 centered int32->binary64 block sums + coordinatewise Stages 2-3 |q_j * r_hat_j| bounds
// - Additive-error downward-rounded absolute-cosine lower bound c_lo
// - Reference evaluation error enclosure (encloses executable sequential binary64 oracle f_ref)
// - Per-partition releasable ColdMeta23 slab + exact ordered Top-K / unordered / approximate contracts
// - Matched C++ baselines: FP32 SIMD Flat, Canonical Binary64 Exact Flat, PDX-BOND-style Vertical Exact,
//   Direct Row-Major Nibble Extraction, and Float Re-Encoding.

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define BP_ARCH_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define BP_ARCH_AVX2 1
#endif

namespace bitplane {

static constexpr int kBlockSize = 128;
static constexpr double kU64 = 1.1102230246251565e-16; // 2^-53
static constexpr double kU32 = 5.9604644775390625e-8;  // 2^-24
static constexpr double kNormCap = 1.0e35;             // Admitted finite binary32 norm ceiling
static constexpr int kMaxDim = 1048576;                // D' <= 2^20 (G <= 8192)

// Register-only, branch-free outward rounding (strictly >= nextup_f64 / <= nextdown_f64 for all |v| <= 1e300,
// including binary64 subnormals since 1e-300 >> 2^-1074; zero libc nextafter overhead in hot Stage-1 loop!)
static inline double fast_up_f64(double v) {
    return v + (8.0 * kU64) * std::abs(v) + 1e-300;
}

static inline double fast_down_f64(double v) {
    return v - (8.0 * kU64) * std::abs(v) - 1e-300;
}

static inline double nextup_f64(double v) {
    if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
    return std::nextafter(v, std::numeric_limits<double>::infinity());
}

static inline double nextdown_f64(double v) {
    if (!std::isfinite(v)) return -std::numeric_limits<double>::infinity();
    return std::nextafter(v, -std::numeric_limits<double>::infinity());
}

static inline float nextup_f32_from_f64(double v) {
    if (v <= 0.0) return 0.0f;
    if (!std::isfinite(v) || v > static_cast<double>(std::numeric_limits<float>::max())) {
        return std::numeric_limits<float>::infinity();
    }
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) {
        f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline double gamma64(int k) {
    double ku = static_cast<double>(k) * kU64;
    return ku / (1.0 - ku);
}

static inline double canonical_zero(double v) {
    return (v == 0.0) ? 0.0 : v;
}

// Binary64 128-point normalized Walsh-Hadamard transform with Rademacher signs (no FMA contraction)
static inline void fwht128_sign_f64(const double* in, const float* signs, double* out) {
    for (int i = 0; i < 128; ++i) out[i] = in[i] * static_cast<double>(signs[i]);
    for (int len = 1; len < 128; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                double u = out[i + j];
                double v = out[i + j + len];
                out[i + j] = u + v;
                out[i + j + len] = u - v;
            }
        }
    }
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) out[i] *= inv_sqrt128;
}

static inline void pack_block128_k4(const uint8_t* nibbles, uint8_t* dst64) {
    for (int g8 = 0; g8 < 16; ++g8) {
        const uint8_t* src = nibbles + g8 * 8;
        uint8_t* dst = dst64 + g8 * 4;
        dst[0] = (src[0] & 0x0F) | ((src[4] & 0x0F) << 4);
        dst[1] = (src[1] & 0x0F) | ((src[5] & 0x0F) << 4);
        dst[2] = (src[2] & 0x0F) | ((src[6] & 0x0F) << 4);
        dst[3] = (src[3] & 0x0F) | ((src[7] & 0x0F) << 4);
    }
}

static inline void permute_query_i8_k4(const int8_t* q128, int8_t* q_lo64, int8_t* q_hi64) {
    for (int g8 = 0; g8 < 16; ++g8) {
        const int8_t* src = q128 + g8 * 8;
        int8_t* lo = q_lo64 + g8 * 4;
        int8_t* hi = q_hi64 + g8 * 4;
        lo[0] = src[0]; lo[1] = src[1]; lo[2] = src[2]; lo[3] = src[3];
        hi[0] = src[4]; hi[1] = src[5]; hi[2] = src[6]; hi[3] = src[7];
    }
}

static inline void permute_query_f64_k4(const double* q128, double* q_lo64, double* q_hi64) {
    for (int g8 = 0; g8 < 16; ++g8) {
        const double* src = q128 + g8 * 8;
        double* lo = q_lo64 + g8 * 4;
        double* hi = q_hi64 + g8 * 4;
        lo[0] = src[0]; lo[1] = src[1]; lo[2] = src[2]; lo[3] = src[3];
        hi[0] = src[4]; hi[1] = src[5]; hi[2] = src[6]; hi[3] = src[7];
    }
}

static inline int32_t dot128_u4_i8(const uint8_t* packed64, const int8_t* q_lo64, const int8_t* q_hi64) {
#if defined(BP_ARCH_NEON)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    uint8x16_t r0 = vld1q_u8(packed64);
    uint8x16_t r1 = vld1q_u8(packed64 + 16);
    uint8x16_t r2 = vld1q_u8(packed64 + 32);
    uint8x16_t r3 = vld1q_u8(packed64 + 48);
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), vld1q_s8(q_lo64));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), vld1q_s8(q_hi64));
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), vld1q_s8(q_lo64 + 16));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), vld1q_s8(q_hi64 + 16));
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(r2, mask0f)), vld1q_s8(q_lo64 + 32));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), vld1q_s8(q_hi64 + 32));
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(r3, mask0f)), vld1q_s8(q_lo64 + 48));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), vld1q_s8(q_hi64 + 48));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
#elif defined(BP_ARCH_AVX2)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int k = 0; k < 64; k += 32) {
        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed64 + k));
        __m256i lo = _mm256_and_si256(raw, mask0f);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
        __m256i qlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_lo64 + k));
        __m256i qhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_hi64 + k));
        __m256i p0 = _mm256_maddubs_epi16(lo, qlo);
        __m256i p1 = _mm256_maddubs_epi16(hi, qhi);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0, ones16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, ones16));
    }
    __m128i low128 = _mm256_castsi256_si128(acc);
    __m128i high128 = _mm256_extracti128_si256(acc, 1);
    __m128i s128 = _mm_add_epi32(low128, high128);
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    return _mm_cvtsi128_si32(s128);
#else
    int32_t acc = 0;
    for (int k = 0; k < 64; ++k) {
        uint8_t b = packed64[k];
        acc += static_cast<int32_t>(b & 0x0F) * static_cast<int32_t>(q_lo64[k]);
        acc += static_cast<int32_t>(b >> 4) * static_cast<int32_t>(q_hi64[k]);
    }
    return acc;
#endif
}

// Stage-2 exact coordinatewise block dot + absolute sum sum_j |q_j * r_hat_j^(2)|
// Because d2 = a / 128 is an exact power-of-two scaling of FP32 alpha_g and (U^(2) - 127.5) is an exact 9-bit half-integer,
// r_lo and r_hi are BIT-EXACT in binary64; coordinatewise abs sum bounds ALL intra-block cancellation!
static inline void dot128_p01_f64(const uint8_t* p0, const uint8_t* p1,
                                  const double* q_lo, const double* q_hi,
                                  double d2, double& out_dot, double& out_abs) {
    double acc = 0.0;
    double aacc = 0.0;
    for (int k = 0; k < 64; ++k) {
        uint8_t b0 = p0[k];
        uint8_t b1 = p1[k];
        int u_lo = ((b0 & 0x0F) << 4) | (b1 & 0x0F);
        int u_hi = ((b0 >> 4) << 4) | (b1 >> 4);
        double p_lo = (d2 * (static_cast<double>(u_lo) - 127.5)) * q_lo[k];
        double p_hi = (d2 * (static_cast<double>(u_hi) - 127.5)) * q_hi[k];
        acc += p_lo;
        acc += p_hi;
        aacc += std::abs(p_lo) + std::abs(p_hi);
    }
    out_dot = acc;
    out_abs = aacc;
}

// Stage-3 exact coordinatewise Plane-2 increment dot + absolute sum (reads ONLY Plane 2 via Theorem 1!)
static inline void dot128_p2_inc_f64(const uint8_t* p2,
                                     const double* q_lo, const double* q_hi,
                                     double d3, double& out_dot, double& out_abs) {
    double acc = 0.0;
    double aacc = 0.0;
    for (int k = 0; k < 64; ++k) {
        uint8_t b2 = p2[k];
        double p_lo = (d3 * (static_cast<double>(b2 & 0x0F) - 7.5)) * q_lo[k];
        double p_hi = (d3 * (static_cast<double>(b2 >> 4) - 7.5)) * q_hi[k];
        acc += p_lo;
        acc += p_hi;
        aacc += std::abs(p_lo) + std::abs(p_hi);
    }
    out_dot = acc;
    out_abs = aacc;
}

// Stage-1 FP64 query ablation dot (reads ONLY Plane 0)
static inline void dot128_p0_f64(const uint8_t* p0,
                                 const double* q_lo, const double* q_hi,
                                 double d1, double& out_dot, double& out_abs) {
    double acc = 0.0;
    double aacc = 0.0;
    for (int k = 0; k < 64; ++k) {
        uint8_t b0 = p0[k];
        double p_lo = (d1 * (static_cast<double>(b0 & 0x0F) - 7.5)) * q_lo[k];
        double p_hi = (d1 * (static_cast<double>(b0 >> 4) - 7.5)) * q_hi[k];
        acc += p_lo;
        acc += p_hi;
        aacc += std::abs(p_lo) + std::abs(p_hi);
    }
    out_dot = acc;
    out_abs = aacc;
}

static inline float dot_f32(const float* a, const float* b, int D) {
#if defined(BP_ARCH_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float res = vaddvq_f32(sum);
    for (; i < D; ++i) res += a[i] * b[i];
    return res;
#elif defined(BP_ARCH_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_hadd_ps(r, r);
    r = _mm_hadd_ps(r, r);
    float res = _mm_cvtss_f32(r);
    for (; i < D; ++i) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < D; ++i) res += a[i] * b[i];
    return res;
#endif
}

// Canonical executable binary64 reference score (strict left-to-right binary64, NO FMA contraction, -0.0 -> +0.0)
// Unified L2 score = -0.5 * ||q - x||_2^2 for both Flat L2 and IVF L2 (strictly translation-invariant under mean-centering!)
// Unified IP/Cosine score = <q, x>
static inline double exact_ref_score_f64(const float* x_raw, const float* q_raw, int D, int metric, bool /*is_ivf_l2*/) {
    if (metric == 1) {
        double dsq = 0.0;
        for (int r = 0; r < D; ++r) {
            double d = static_cast<double>(q_raw[r]) - static_cast<double>(x_raw[r]);
            double sq = d * d;
            dsq = dsq + sq;
        }
        return canonical_zero(-0.5 * dsq);
    } else {
        double ip = 0.0;
        for (int r = 0; r < D; ++r) {
            double p = static_cast<double>(x_raw[r]) * static_cast<double>(q_raw[r]);
            ip = ip + p;
        }
        return canonical_zero(ip);
    }
}

struct QueryStats {
    uint64_t stage1_scanned;
    uint64_t stage1_fast_pruned;
    uint64_t stage1_orth_pruned;
    uint64_t stage2_refined;
    uint64_t stage3_refined;
    uint64_t fp32_fallbacks;
    uint64_t bytes_plane0;
    uint64_t bytes_dir_hot;
    uint64_t bytes_plane1;
    uint64_t bytes_plane2;
    uint64_t bytes_dir_cold;
    uint64_t bytes_fp32_fb;
    double elapsed_us;
};

// Per-partition ColdMeta23 (24 bytes/vector, stored per-partition so tier demotion releases it in O(1) too!)
struct ColdMeta23 {
    float beta2;
    float e_perp2;
    float xhat_norm2;
    float beta3;
    float e_perp3;
    float xhat_norm3;
};

struct Partition {
    uint32_t start_id;
    uint32_t count;
    uint8_t tier;
    uint8_t has_oob;          // 1 if any vector in partition violates finite/norm-cap domain -> conservative fallback
    uint8_t* slab_p0;
    uint8_t* slab_p1;
    uint8_t* slab_p2;
    ColdMeta23* cold_meta23;  // Released alongside slab_p1/slab_p2 on tier demotion to Tier 1!
    double max_res_norm;      // Outward-rounded binary64 max ||r_i||_2 for exact IVF cluster skip
};

struct SlabPool {
    std::vector<void*> free_slabs;
    void release(void* p) {
        if (p) free_slabs.push_back(p);
    }
    ~SlabPool() {
        for (void* p : free_slabs) std::free(p);
    }
};

// Cache-line aligned 16-byte hot Stage-1 record (zero extra array needed for xhat_norm1!)
// For L2 (metric == 1), binary64 half_x_sq is stored in a dedicated double[] array (8 B/vec; 0 B for IP/Cosine!)
struct alignas(16) HotMeta1 {
    float beta1;
    float e_perp1;    // outward-rounded upper bound on ||r_exact - beta1 * r_hat1||_2
    float x_norm;     // outward-rounded upper bound on ||r_exact||_2
    float xhat_norm1; // outward-rounded upper bound on ||r_hat^(1)||_2
};

struct PreparedQuery {
    std::vector<double> q_rot;
    std::vector<int8_t> q_lo, q_hi;
    std::vector<double> q_f64_lo, q_f64_hi;
    std::vector<double> sq_inv8;
    std::vector<int32_t> q_i8_sum; // exact int32 block sum of quantized INT8 query (bit-exact offset!)
    double q_norm_up = 0.0;
    double q_hat_norm_up = 0.0;
    double q_rot_norm_up = 0.0;
    double eps_q_s1 = 0.0;         // includes query quant error + FWHT error + canonical f_ref error!
    double eps_q_fp = 0.0;         // includes FWHT error + canonical f_ref error!
    double gamma_s1 = 0.0;         // gamma64(G + 16) for Stage-1 block sum
    double gamma_s2 = 0.0;         // gamma64(Dp + 32) for Stage-2 coordinatewise sum
    double gamma_s3 = 0.0;         // gamma64(2*Dp + 32) for Stage-3 coordinatewise sum
    double gamma_ref = 0.0;        // gamma64(D_orig + 32) for canonical f_ref & h_i
    double q_ep_coeff = 0.0;
    double q_xn_coeff = 0.0;
    bool out_of_domain = false;
};

static inline void prepare_query_vec(const double* q_eff64, int D_orig, int Dp, int G,
                                     int use_rotation, const float* signs,
                                     double q_raw_norm_up, PreparedQuery& pq) {
    pq.out_of_domain = (Dp > kMaxDim);
    double q_max = 0.0;
    for (int r = 0; r < D_orig; ++r) {
        if (!std::isfinite(q_eff64[r])) { pq.out_of_domain = true; return; }
        q_max = std::max(q_max, std::abs(q_eff64[r]));
    }
    double q_norm_exact = 0.0;
    if (q_max > 0.0) {
        double ssq = 0.0;
        for (int r = 0; r < D_orig; ++r) {
            double v = q_eff64[r] / q_max;
            ssq += v * v;
        }
        q_norm_exact = q_max * std::sqrt(ssq);
    }
    if (!std::isfinite(q_norm_exact) || q_norm_exact > 2.5 * kNormCap) {
        pq.out_of_domain = true;
        return;
    }

    std::vector<double> q_pad(Dp, 0.0);
    std::memcpy(q_pad.data(), q_eff64, sizeof(double) * D_orig);
    pq.q_rot.resize(Dp);
    if (use_rotation) {
        for (int g = 0; g < G; ++g) {
            fwht128_sign_f64(q_pad.data() + g * 128, signs, pq.q_rot.data() + g * 128);
        }
    } else {
        pq.q_rot = q_pad;
    }

    pq.q_lo.resize(G * 64);
    pq.q_hi.resize(G * 64);
    pq.q_f64_lo.resize(G * 64);
    pq.q_f64_hi.resize(G * 64);
    pq.sq_inv8.resize(G);
    pq.q_i8_sum.resize(G);

    double q_rot_max = 0.0, q_hat_max = 0.0, q_err_max = 0.0;
    std::vector<double> q_hat_full(Dp, 0.0);
    int8_t q_i8_blk[128];

    for (int g = 0; g < G; ++g) {
        const double* qb = pq.q_rot.data() + g * 128;
        permute_query_f64_k4(qb, pq.q_f64_lo.data() + g * 64, pq.q_f64_hi.data() + g * 64);
        double amax = 0.0;
        for (int r = 0; r < 128; ++r) amax = std::max(amax, std::abs(qb[r]));
        q_rot_max = std::max(q_rot_max, amax);
        double scale = (amax > 0.0) ? (amax / 127.0) : 1.0;
        pq.sq_inv8[g] = scale * 0.125;
        int32_t isum = 0;
        for (int r = 0; r < 128; ++r) {
            int qi = (amax > 0.0) ? static_cast<int>(std::llrint(qb[r] / scale)) : 0;
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            q_i8_blk[r] = static_cast<int8_t>(qi);
            isum += qi;
            double qh = static_cast<double>(qi) * scale;
            q_hat_full[g * 128 + r] = qh;
            q_hat_max = std::max(q_hat_max, std::abs(qh));
            q_err_max = std::max(q_err_max, std::abs(qb[r] - qh));
        }
        pq.q_i8_sum[g] = isum;
        permute_query_i8_k4(q_i8_blk, pq.q_lo.data() + g * 64, pq.q_hi.data() + g * 64);
    }

    auto scaled_norm = [&](const std::vector<double>& v, double vmax) -> double {
        if (vmax <= 0.0) return 0.0;
        double ssq = 0.0;
        for (int r = 0; r < Dp; ++r) {
            double s = v[r] / vmax;
            ssq += s * s;
        }
        return vmax * std::sqrt(ssq);
    };
    double q_rot_norm = scaled_norm(pq.q_rot, q_rot_max);
    double q_hat_norm = scaled_norm(q_hat_full, q_hat_max);
    double q_err_norm = 0.0;
    if (q_err_max > 0.0) {
        double ssq = 0.0;
        for (int r = 0; r < Dp; ++r) {
            double s = (pq.q_rot[r] - q_hat_full[r]) / q_err_max;
            ssq += s * s;
        }
        q_err_norm = q_err_max * std::sqrt(ssq);
    }

    const double g_norm = gamma64(Dp + 16);
    const double g_fwht = use_rotation ? gamma64(32) : 0.0;
    pq.gamma_s1 = gamma64(G + 16);
    pq.gamma_s2 = gamma64(Dp + 32);
    pq.gamma_s3 = gamma64(2 * Dp + 32);
    pq.gamma_ref = gamma64(D_orig + 32);

    pq.q_norm_up = nextup_f64(q_norm_exact * (1.0 + g_norm));
    pq.q_rot_norm_up = nextup_f64(q_rot_norm * (1.0 + g_norm));
    pq.q_hat_norm_up = nextup_f64(q_hat_norm * (1.0 + g_norm));

    // Canonical binary64 f_ref enclosure term: |f_ref(q, x_i) - f_exact(q, x_i)| <= gamma_ref * q_raw_norm * x_norm (+ h_i term)
    // Folded directly into eps_q_s1 and eps_q_fp at ZERO per-vector runtime cost!
    double ref_q_term = pq.gamma_ref * std::max(pq.q_norm_up, q_raw_norm_up);
    pq.eps_q_s1 = nextup_f64((q_err_norm * (1.0 + g_norm) + 2.0 * g_fwht * pq.q_norm_up + ref_q_term) * (1.0 + 16.0 * kU64));
    pq.eps_q_fp = nextup_f64((2.0 * g_fwht * pq.q_norm_up + ref_q_term) * (1.0 + 16.0 * kU64));
    const double g_mul = 1.0 + 32.0 * kU64;
    pq.q_ep_coeff = nextup_f64(pq.q_hat_norm_up * g_mul);
    pq.q_xn_coeff = nextup_f64(pq.eps_q_s1 * g_mul);
}

struct BitPlaneIndex {
    int64_t N = 0;
    int D_orig = 0;
    int Dp = 0;
    int G = 0;
    int metric = 0; // 0 = IP/Cosine, 1 = L2
    int use_rotation = 1;
    int partition_size = 4096;
    bool is_ivf = false;
    int nlist = 0;
    std::vector<float> signs;

    // Optional Flat L2 binary64 mean-centering shift mu (preserves exact raw -0.5*||q - x||_2^2!)
    bool has_mean_shift = false;
    std::vector<double> mean_shift64;
    double mean_norm_up = 0.0;

    // IVF centroids & ID remapping
    std::vector<float> centroids;
    std::vector<double> centroid_norms_up;
    std::vector<int64_t> orig_ids;

    // Slotted Bit-Plane Partition Directory
    std::vector<Partition> partitions;
    SlabPool pool;

    // Hot Stage-1 Per-Vector Directory
    std::vector<float> alpha;
    std::vector<HotMeta1> hot1;
    std::vector<double> half_x_sq; // Binary64 0.5*||r_i||^2 (allocated ONLY when metric == 1; 0 B for IP/Cosine!)
    std::vector<uint8_t> vec_oob;  // 1 if vector violates finite/norm-cap domain -> exact fallback

    // Optional raw FP32 vectors (stored in original ID order) for exact ordered finalizer
    std::vector<float> raw_fp32;
    bool keep_raw_fp32 = true;

    ~BitPlaneIndex() {
        for (auto& p : partitions) {
            if (p.slab_p0) std::free(p.slab_p0);
            if (p.slab_p1) std::free(p.slab_p1);
            if (p.slab_p2) std::free(p.slab_p2);
            if (p.cold_meta23) std::free(p.cold_meta23);
        }
    }

    void encode_one_vector(const double* vec_pad64, int64_t pos, int64_t pid, int64_t local_i,
                           size_t bytes_per_vec, std::vector<double>& rot64,
                           std::vector<double>& xh1, std::vector<double>& xh2, std::vector<double>& xh3) {
        double vmax = 0.0;
        bool finite_ok = (Dp <= kMaxDim);
        for (int r = 0; r < D_orig; ++r) {
            if (!std::isfinite(vec_pad64[r])) { finite_ok = false; break; }
            vmax = std::max(vmax, std::abs(vec_pad64[r]));
        }
        double norm_exact = 0.0, nsq_exact = 0.0;
        if (finite_ok && vmax > 0.0) {
            double ssq = 0.0;
            for (int r = 0; r < D_orig; ++r) {
                double s = vec_pad64[r] / vmax;
                ssq += s * s;
            }
            norm_exact = vmax * std::sqrt(ssq);
            nsq_exact = (vmax * vmax) * ssq;
        }
        if (!finite_ok || !std::isfinite(norm_exact) || !std::isfinite(nsq_exact) || norm_exact > 2.5 * kNormCap) {
            vec_oob[pos] = 1;
            partitions[pid].has_oob = 1;
            hot1[pos] = {0.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), 0.0f};
            if (metric == 1) half_x_sq[pos] = 0.0;
            return;
        }

        const double g_norm = gamma64(D_orig + 16);
        double norm_up = nextup_f64(norm_exact * (1.0 + g_norm));
        hot1[pos].x_norm = nextup_f32_from_f64(norm_up);
        if (metric == 1) half_x_sq[pos] = 0.5 * nsq_exact;
        if (norm_up > partitions[pid].max_res_norm) {
            partitions[pid].max_res_norm = norm_up;
        }

        if (use_rotation) {
            for (int g = 0; g < G; ++g) {
                fwht128_sign_f64(vec_pad64 + g * 128, signs.data(), rot64.data() + g * 128);
            }
        } else {
            for (int r = 0; r < Dp; ++r) rot64[r] = vec_pad64[r];
        }

        uint8_t* dst_p0 = partitions[pid].slab_p0 + local_i * bytes_per_vec;
        uint8_t* dst_p1 = partitions[pid].slab_p1 + local_i * bytes_per_vec;
        uint8_t* dst_p2 = partitions[pid].slab_p2 + local_i * bytes_per_vec;
        uint8_t nib0[128], nib1[128], nib2[128];

        for (int g = 0; g < G; ++g) {
            const double* blk = rot64.data() + g * 128;
            double amax = 0.0;
            for (int r = 0; r < 128; ++r) amax = std::max(amax, std::abs(blk[r]));
            if (amax == 0.0) {
                alpha[pos * G + g] = 0.0f;
                std::memset(nib0, 0, 128);
                std::memset(nib1, 0, 128);
                std::memset(nib2, 0, 128);
                for (int r = 0; r < 128; ++r) {
                    xh1[g * 128 + r] = 0.0;
                    xh2[g * 128 + r] = 0.0;
                    xh3[g * 128 + r] = 0.0;
                }
            } else {
                float a32 = nextup_f32_from_f64(amax);
                if (!std::isfinite(a32)) {
                    vec_oob[pos] = 1;
                    partitions[pid].has_oob = 1;
                    return;
                }
                alpha[pos * G + g] = a32;
                double a64 = static_cast<double>(a32);
                double d1 = a64 * 0.125;           // 2*a64 / 16 (exact power-of-two shift)
                double d2 = a64 * (1.0 / 128.0);   // 2*a64 / 256
                double d3 = a64 * (1.0 / 2048.0);  // 2*a64 / 4096
                for (int r = 0; r < 128; ++r) {
                    int u = static_cast<int>(std::floor((blk[r] + a64) / d3));
                    if (u < 0) u = 0;
                    if (u > 4095) u = 4095;
                    uint8_t b0 = static_cast<uint8_t>((u >> 8) & 0xF);
                    uint8_t b1 = static_cast<uint8_t>((u >> 4) & 0xF);
                    uint8_t b2 = static_cast<uint8_t>(u & 0xF);
                    nib0[r] = b0;
                    nib1[r] = b1;
                    nib2[r] = b2;
                    int u1 = b0;
                    int u2 = (b0 << 4) | b1;
                    int u3 = (u2 << 4) | b2;
                    // Bit-exact binary64 midpoint reconstructions matching Theorem 1 & runtime Stages 1-3!
                    xh1[g * 128 + r] = d1 * (static_cast<double>(u1) - 7.5);
                    xh2[g * 128 + r] = d2 * (static_cast<double>(u2) - 127.5);
                    xh3[g * 128 + r] = d3 * (static_cast<double>(u3) - 2047.5);
                }
            }
            pack_block128_k4(nib0, dst_p0 + g * 64);
            pack_block128_k4(nib1, dst_p1 + g * 64);
            pack_block128_k4(nib2, dst_p2 + g * 64);
        }

        // Build-time certified collinear projection beta_i:
        // Explicitly certifies |beta_true_exact - beta_f32| <= 4*u32*|beta_f32| using residual inner-product
        // abs-sum bound; if extreme cancellation or subnormal beta fails certification, falls back cleanly to beta=0!
        auto compute_meta = [&](const std::vector<double>& xh, float& out_beta, float& out_ep, float& out_xh_norm) {
            double xh_max = 0.0;
            for (int r = 0; r < Dp; ++r) xh_max = std::max(xh_max, std::abs(xh[r]));
            if (xh_max == 0.0) {
                out_beta = 0.0f;
                out_ep = nextup_f32_from_f64(norm_up * (1.0 + 16.0 * kU64));
                out_xh_norm = 0.0f;
                return;
            }
            double ssq = 0.0, sdot = 0.0;
            for (int r = 0; r < Dp; ++r) {
                double s = xh[r] / xh_max;
                ssq += s * s;
                sdot += (rot64[r] / xh_max) * s;
            }
            double xh_norm = xh_max * std::sqrt(ssq);
            double beta_exact = sdot / ssq;
            float b32 = static_cast<float>(beta_exact);
            double b64 = static_cast<double>(b32);

            // Certify |beta_true_exact - b64| <= 4 * u32 * |b64| directly from scaled residual dot!
            double rdot = 0.0, rabs = 0.0;
            double g_dp = gamma64(Dp + 16);
            for (int r = 0; r < Dp; ++r) {
                double sr = rot64[r] / xh_max;
                double sx = xh[r] / xh_max;
                double diff = sr - b64 * sx;
                double prod = diff * sx;
                rdot += prod;
                rabs += std::abs(prod) + 2.0 * kU64 * (std::abs(sr) + std::abs(b64 * sx)) * std::abs(sx);
            }
            double ssq_dn = ssq * (1.0 - g_dp);
            double beta_err_up = (ssq_dn > 0.0) ? ((std::abs(rdot) + g_dp * rabs) / ssq_dn) : std::numeric_limits<double>::infinity();
            bool beta_cert_ok = std::isfinite(b64) && std::isfinite(beta_err_up) &&
                                (std::abs(b64) <= 1e30) &&
                                (beta_err_up <= 4.0 * kU32 * std::abs(b64));
            if (!beta_cert_ok) {
                // Safe exact fallback: beta = 0, full norm as residual (still 100% certified!)
                out_beta = 0.0f;
                out_ep = nextup_f32_from_f64(norm_up * (1.0 + 16.0 * kU64));
                out_xh_norm = 0.0f;
                return;
            }

            double res_max = 0.0;
            for (int r = 0; r < Dp; ++r) {
                res_max = std::max(res_max, std::abs(rot64[r] - b64 * xh[r]));
            }
            double res_norm = 0.0;
            if (res_max > 0.0) {
                double rssq = 0.0;
                for (int r = 0; r < Dp; ++r) {
                    double d = (rot64[r] - b64 * xh[r]) / res_max;
                    rssq += d * d;
                }
                res_norm = res_max * std::sqrt(rssq);
            }
            double g_res = gamma64(Dp + 32);
            out_beta = b32;
            out_ep = nextup_f32_from_f64(res_norm * (1.0 + g_res));
            out_xh_norm = nextup_f32_from_f64(xh_norm * (1.0 + g_res));
            if (!std::isfinite(out_ep) || !std::isfinite(out_xh_norm)) {
                vec_oob[pos] = 1;
                partitions[pid].has_oob = 1;
            }
        };

        compute_meta(xh1, hot1[pos].beta1, hot1[pos].e_perp1, hot1[pos].xhat_norm1);
        ColdMeta23& cm = partitions[pid].cold_meta23[local_i];
        compute_meta(xh2, cm.beta2, cm.e_perp2, cm.xhat_norm2);
        compute_meta(xh3, cm.beta3, cm.e_perp3, cm.xhat_norm3);
    }

    void build_flat(const float* X, int64_t n_vecs, int d_orig, int metric_type,
                    int enable_rot, int part_size, const float* signs128, int keep_raw, int center_l2) {
        is_ivf = false;
        N = n_vecs;
        D_orig = d_orig;
        Dp = ((d_orig + 127) / 128) * 128;
        G = Dp / 128;
        metric = metric_type;
        use_rotation = enable_rot;
        partition_size = std::max(64, part_size);
        keep_raw_fp32 = (keep_raw != 0);
        signs.assign(signs128, signs128 + 128);
        if (keep_raw_fp32 && N > 0) raw_fp32.assign(X, X + N * D_orig);

        has_mean_shift = (metric == 1 && center_l2 != 0 && N > 0);
        mean_shift64.assign(D_orig, 0.0);
        mean_norm_up = 0.0;
        if (has_mean_shift) {
            for (int64_t i = 0; i < N; ++i) {
                const float* xi = X + i * D_orig;
                for (int r = 0; r < D_orig; ++r) mean_shift64[r] += static_cast<double>(xi[r]);
            }
            double invN = 1.0 / static_cast<double>(N);
            double mmax = 0.0;
            for (int r = 0; r < D_orig; ++r) {
                mean_shift64[r] *= invN;
                if (!std::isfinite(mean_shift64[r])) { has_mean_shift = false; break; }
                mmax = std::max(mmax, std::abs(mean_shift64[r]));
            }
            if (has_mean_shift && mmax > 0.0) {
                double ssq = 0.0;
                for (int r = 0; r < D_orig; ++r) {
                    double s = mean_shift64[r] / mmax;
                    ssq += s * s;
                }
                double mn = mmax * std::sqrt(ssq);
                if (!std::isfinite(mn) || mn > kNormCap) {
                    has_mean_shift = false;
                } else {
                    mean_norm_up = nextup_f64(mn * (1.0 + gamma64(D_orig + 16)));
                }
            }
            if (!has_mean_shift) mean_shift64.assign(D_orig, 0.0);
        }

        alpha.resize(static_cast<size_t>(N) * G);
        hot1.resize(N);
        vec_oob.assign(N, 0);
        if (metric == 1) half_x_sq.resize(N, 0.0); else half_x_sq.clear();
        orig_ids.resize(N);
        for (int64_t i = 0; i < N; ++i) orig_ids[i] = i;

        int64_t n_parts = (N == 0) ? 0 : (N + partition_size - 1) / partition_size;
        size_t bytes_per_vec = static_cast<size_t>(Dp / 2);
        partitions.resize(n_parts);
        for (int64_t pid = 0; pid < n_parts; ++pid) {
            uint32_t s = static_cast<uint32_t>(pid * partition_size);
            uint32_t c = static_cast<uint32_t>(std::min<int64_t>(partition_size, N - s));
            partitions[pid] = {s, c, 3, 0, nullptr, nullptr, nullptr, nullptr, 0.0};
            size_t sz = std::max<size_t>(64, static_cast<size_t>(c) * bytes_per_vec);
            size_t csz = std::max<size_t>(64, static_cast<size_t>(c) * sizeof(ColdMeta23));
            void *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *cm = nullptr;
            posix_memalign(&p0, 64, sz); posix_memalign(&p1, 64, sz);
            posix_memalign(&p2, 64, sz); posix_memalign(&cm, 64, csz);
            std::memset(p0, 0, sz); std::memset(p1, 0, sz);
            std::memset(p2, 0, sz); std::memset(cm, 0, csz);
            partitions[pid].slab_p0 = static_cast<uint8_t*>(p0);
            partitions[pid].slab_p1 = static_cast<uint8_t*>(p1);
            partitions[pid].slab_p2 = static_cast<uint8_t*>(p2);
            partitions[pid].cold_meta23 = static_cast<ColdMeta23*>(cm);
        }

        if (n_parts == 0) return;
        unsigned n_threads = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), 12u));
        n_threads = std::min<unsigned>(n_threads, static_cast<unsigned>(n_parts));
        std::vector<std::thread> workers;
        for (unsigned tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                std::vector<double> pad64(Dp, 0.0), rot64(Dp, 0.0), xh1(Dp, 0.0), xh2(Dp, 0.0), xh3(Dp, 0.0);
                for (int64_t pid = tid; pid < n_parts; pid += n_threads) {
                    const uint32_t s = partitions[pid].start_id;
                    const uint32_t c = partitions[pid].count;
                    for (uint32_t loc = 0; loc < c; ++loc) {
                        int64_t i = s + loc;
                        const float* xi = X + i * D_orig;
                        for (int r = 0; r < D_orig; ++r) {
                            pad64[r] = has_mean_shift ? (static_cast<double>(xi[r]) - mean_shift64[r]) : static_cast<double>(xi[r]);
                        }
                        for (int r = D_orig; r < Dp; ++r) pad64[r] = 0.0;
                        encode_one_vector(pad64.data(), i, pid, loc, bytes_per_vec, rot64, xh1, xh2, xh3);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    void build_ivf(const float* X, int64_t n_vecs, int d_orig, int metric_type,
                   int enable_rot, int n_lists, const float* cents, const int32_t* assign,
                   const float* signs128, int keep_raw) {
        is_ivf = true;
        nlist = n_lists;
        N = n_vecs;
        D_orig = d_orig;
        Dp = ((d_orig + 127) / 128) * 128;
        G = Dp / 128;
        metric = metric_type;
        use_rotation = enable_rot;
        keep_raw_fp32 = (keep_raw != 0);
        signs.assign(signs128, signs128 + 128);
        if (keep_raw_fp32 && N > 0) raw_fp32.assign(X, X + N * D_orig);

        centroids.assign(cents, cents + static_cast<size_t>(nlist) * D_orig);
        centroid_norms_up.resize(nlist, 0.0);
        const double g_c = gamma64(D_orig + 16);
        for (int c = 0; c < nlist; ++c) {
            const float* cp = centroids.data() + static_cast<size_t>(c) * D_orig;
            double cm = 0.0;
            for (int r = 0; r < D_orig; ++r) cm = std::max(cm, std::abs(static_cast<double>(cp[r])));
            double cn = 0.0;
            if (cm > 0.0) {
                double ssq = 0.0;
                for (int r = 0; r < D_orig; ++r) {
                    double v = static_cast<double>(cp[r]) / cm;
                    ssq += v * v;
                }
                cn = cm * std::sqrt(ssq);
            }
            centroid_norms_up[c] = nextup_f64(cn * (1.0 + g_c));
        }

        std::vector<uint32_t> counts(nlist, 0);
        for (int64_t i = 0; i < N; ++i) counts[assign[i]]++;
        partitions.resize(nlist);
        uint32_t offset = 0;
        size_t bytes_per_vec = static_cast<size_t>(Dp / 2);
        for (int c = 0; c < nlist; ++c) {
            partitions[c] = {offset, counts[c], 3, 0, nullptr, nullptr, nullptr, nullptr, 0.0};
            offset += counts[c];
            size_t sz = std::max<size_t>(64, static_cast<size_t>(counts[c]) * bytes_per_vec);
            size_t csz = std::max<size_t>(64, static_cast<size_t>(counts[c]) * sizeof(ColdMeta23));
            void *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *cm = nullptr;
            posix_memalign(&p0, 64, sz); posix_memalign(&p1, 64, sz);
            posix_memalign(&p2, 64, sz); posix_memalign(&cm, 64, csz);
            std::memset(p0, 0, sz); std::memset(p1, 0, sz);
            std::memset(p2, 0, sz); std::memset(cm, 0, csz);
            partitions[c].slab_p0 = static_cast<uint8_t*>(p0);
            partitions[c].slab_p1 = static_cast<uint8_t*>(p1);
            partitions[c].slab_p2 = static_cast<uint8_t*>(p2);
            partitions[c].cold_meta23 = static_cast<ColdMeta23*>(cm);
        }

        orig_ids.resize(N);
        std::vector<uint32_t> cursors(nlist, 0);
        for (int64_t i = 0; i < N; ++i) {
            int c = assign[i];
            uint32_t pos = partitions[c].start_id + cursors[c]++;
            orig_ids[pos] = i;
        }

        alpha.resize(static_cast<size_t>(N) * G);
        hot1.resize(N);
        vec_oob.assign(N, 0);
        if (metric == 1) half_x_sq.resize(N, 0.0); else half_x_sq.clear();

        if (nlist == 0) return;
        unsigned n_threads = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), 12u));
        n_threads = std::min<unsigned>(n_threads, static_cast<unsigned>(nlist));
        std::vector<std::thread> workers;
        for (unsigned tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                std::vector<double> pad64(Dp, 0.0), rot64(Dp, 0.0), xh1(Dp, 0.0), xh2(Dp, 0.0), xh3(Dp, 0.0);
                for (int c = tid; c < nlist; c += n_threads) {
                    const float* cp = centroids.data() + static_cast<size_t>(c) * D_orig;
                    const uint32_t s = partitions[c].start_id;
                    const uint32_t cnt = partitions[c].count;
                    for (uint32_t loc = 0; loc < cnt; ++loc) {
                        int64_t pos = s + loc;
                        int64_t oid = orig_ids[pos];
                        const float* xi = X + oid * D_orig;
                        for (int r = 0; r < D_orig; ++r) {
                            pad64[r] = static_cast<double>(xi[r]) - static_cast<double>(cp[r]);
                        }
                        for (int r = D_orig; r < Dp; ++r) pad64[r] = 0.0;
                        encode_one_vector(pad64.data(), pos, c, loc, bytes_per_vec, rot64, xh1, xh2, xh3);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    double downgrade_zero_copy(int64_t part_start, int64_t part_end, uint8_t target_tier) {
        auto t0 = std::chrono::steady_clock::now();
        for (int64_t pid = part_start; pid < part_end; ++pid) {
            Partition& p = partitions[pid];
            if (target_tier < 3 && p.slab_p2) {
                pool.release(p.slab_p2);
                p.slab_p2 = nullptr;
            }
            if (target_tier < 2) {
                if (p.slab_p1) {
                    pool.release(p.slab_p1);
                    p.slab_p1 = nullptr;
                }
                if (p.cold_meta23) {
                    pool.release(p.cold_meta23);
                    p.cold_meta23 = nullptr;
                }
            }
            if (p.tier > target_tier) p.tier = target_tier;
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    struct HeapItem { double lb; double ub; double est; int64_t pos; };
    struct BorderCand { int64_t pos; double lb; double ub; double est; };

    // Overflow-safe, additive-error downward-rounded perpendicular query norm (kills Counterexample 4.5!)
    static inline double safe_orth_q_perp(double dot_val, double dot_abs_err,
                                          double q_norm_up, double xh_norm_up) {
        if (q_norm_up <= 0.0 || xh_norm_up <= 0.0) return q_norm_up;
        double d_lo = std::abs(dot_val) - dot_abs_err;
        if (!(d_lo > 0.0)) return q_norm_up;
        // Sequential division avoids q_norm_up * xh_norm_up overflow even near 1e35!
        double c_raw = (d_lo / q_norm_up) / xh_norm_up;
        if (!std::isfinite(c_raw)) return q_norm_up;
        double c_lo = fast_down_f64(c_raw);
        if (c_lo <= 0.0) return q_norm_up;
        if (c_lo >= 1.0) c_lo = nextdown_f64(1.0);
        double sin_sq_up = fast_up_f64(1.0 - c_lo * c_lo);
        if (sin_sq_up < 0.0) sin_sq_up = 0.0;
        return fast_up_f64(q_norm_up * std::sqrt(sin_sq_up));
    }

    // Ablation bitflags for controlled component evaluation:
    //   flag 0: full certified BitPlane-ANN
    //   bit 0 (1): disable_orth_cs (use ordinary CS ||q|| * e_perp instead of orthogonal CS)
    //   bit 1 (2): disable_fast_prefilter (skip zero-sqrt fast prefilter)
    //   bit 2 (4): two_plane_only (stop refinement at Stage 2 / Plane 1)
    //   bit 3 (8): use_fp64_stage1_query (use exact FP64 query in Stage 1 instead of INT8 SIMD)
    void scan_partition_exact(const Partition& part, const PreparedQuery& pq,
                              const float* q_raw, double base_offset, double base_err,
                              int K, int ablation_flags, bool approx_on_demoted,
                              double& tau_k, std::vector<HeapItem>& heap,
                              std::vector<BorderCand>& borderline, QueryStats& stats) const {
        const size_t bytes_per_vec = static_cast<size_t>(Dp / 2);
        const uint8_t* p0_base = part.slab_p0;
        const uint8_t* p1_base = part.slab_p1;
        const uint8_t* p2_base = part.slab_p2;
        const ColdMeta23* cm_base = part.cold_meta23;
        const int64_t start = part.start_id;
        const int64_t cnt = part.count;

        const float* alpha_ptr = alpha.data();
        const HotMeta1* hot1_ptr = hot1.data();
        const double* hx_ptr = (metric == 1) ? half_x_sq.data() : nullptr;
        const uint8_t* oob_ptr = vec_oob.data();
        const int8_t* qlo = pq.q_lo.data();
        const int8_t* qhi = pq.q_hi.data();
        const double* sq_inv8 = pq.sq_inv8.data();
        const int32_t* qi8sum = pq.q_i8_sum.data();
        const double* qflo = pq.q_f64_lo.data();
        const double* qfhi = pq.q_f64_hi.data();
        auto cmp_min = [](const HeapItem& a, const HeapItem& b) { return a.lb > b.lb; };

        const bool no_orth = (ablation_flags & 1) != 0;
        const bool no_fast = (ablation_flags & 2) != 0;
        const bool two_plane = (ablation_flags & 4) != 0;
        const bool fp64_s1 = (ablation_flags & 8) != 0;

        const double q_ep_coeff = pq.q_ep_coeff;
        const double q_xn_coeff = pq.q_xn_coeff;
        const double q_hat_norm_up = pq.q_hat_norm_up;
        const double q_rot_norm_up = pq.q_rot_norm_up;
        const double eps_q_s1 = pq.eps_q_s1;
        const double eps_q_fp = pq.eps_q_fp;
        const double gamma_s1 = pq.gamma_s1;
        const double gamma_s2 = pq.gamma_s2;
        const double gamma_s3 = pq.gamma_s3;
        const double gamma_ref = pq.gamma_ref;
        const double g_mul = 1.0 + 32.0 * kU64;
        const double g_beta_cert = 4.0 * kU32; // build-time certified bound |beta_ex - beta_f32| <= 4*u32*|beta_f32|
        const double hx_err_coeff = (metric == 1) ? (8.0 * gamma_ref) : 0.0;

        stats.stage1_scanned += static_cast<uint64_t>(cnt);
        stats.bytes_plane0 += static_cast<uint64_t>(cnt) * bytes_per_vec;
        const uint64_t base_dir = static_cast<uint64_t>(G * 4 + 16 + (metric == 1 ? 8 : 0));
        stats.bytes_dir_hot += static_cast<uint64_t>(cnt) * base_dir;

        for (int64_t loc = 0; loc < cnt; ++loc) {
            const int64_t pos = start + loc;
            if (part.has_oob && oob_ptr[pos]) {
                // Conservative exact fallback for any vector outside admitted finite/norm domain
                if (keep_raw_fp32) {
                    int64_t oid = orig_ids[pos];
                    double sc = exact_ref_score_f64(raw_fp32.data() + oid * D_orig, q_raw, D_orig, metric, is_ivf && (metric == 1));
                    stats.fp32_fallbacks++;
                    borderline.push_back({pos, sc, sc, sc});
                    if (static_cast<int>(heap.size()) < K) {
                        heap.push_back({sc, sc, sc, pos});
                        std::push_heap(heap.begin(), heap.end(), cmp_min);
                        if (static_cast<int>(heap.size()) == K) tau_k = heap.front().lb;
                    } else if (sc > tau_k) {
                        std::pop_heap(heap.begin(), heap.end(), cmp_min);
                        heap.back() = {sc, sc, sc, pos};
                        std::push_heap(heap.begin(), heap.end(), cmp_min);
                        tau_k = heap.front().lb;
                    }
                }
                continue;
            }

            const uint8_t* p0_i = p0_base + loc * bytes_per_vec;
            if (loc + 4 < cnt) {
                __builtin_prefetch(p0_i + 4 * bytes_per_vec, 0, 1);
            }
            const float* a_i = alpha_ptr + pos * G;
            const HotMeta1 m = hot1_ptr[pos];
            const double hx = hx_ptr ? hx_ptr[pos] : 0.0;
            const double b1 = static_cast<double>(m.beta1);
            const double xn = static_cast<double>(m.x_norm);
            const double ep1 = static_cast<double>(m.e_perp1);
            const double xhn1 = static_cast<double>(m.xhat_norm1);
            const double hx_err = hx_err_coeff * hx;

            double dot1 = 0.0;
            double ed1 = 0.0;
            double q_s1_norm = q_hat_norm_up;
            double eps_s1 = eps_q_s1;
            if (!fp64_s1) {
                double abs_dot1 = 0.0;
                for (int g = 0; g < G; ++g) {
                    int32_t idot = dot128_u4_i8(p0_i + g * 64, qlo + g * 64, qhi + g * 64);
                    // Bit-exact centered sum in binary64 (both terms exact half-integers << 2^52)
                    double centered = static_cast<double>(idot) - 7.5 * static_cast<double>(qi8sum[g]);
                    double term = (static_cast<double>(a_i[g]) * sq_inv8[g]) * centered;
                    dot1 += term;
                    abs_dot1 += std::abs(term);
                }
                ed1 = gamma_s1 * abs_dot1 + 1e-300;
            } else {
                double abs_coord1 = 0.0;
                for (int g = 0; g < G; ++g) {
                    double bd = 0.0, ba = 0.0;
                    dot128_p0_f64(p0_i + g * 64, qflo + g * 64, qfhi + g * 64,
                                  static_cast<double>(a_i[g]) * 0.125, bd, ba);
                    dot1 += bd;
                    abs_coord1 += ba;
                }
                ed1 = gamma_s2 * abs_coord1 + 1e-300;
                q_s1_norm = q_rot_norm_up;
                eps_s1 = eps_q_fp;
            }

            const double est1_ip = b1 * dot1;
            const double dot_err1 = std::abs(b1) * ed1 + g_beta_cert * (std::abs(est1_ip) + std::abs(b1) * ed1);
            const double base_minus_hx = base_offset - hx;
            const double est1 = base_minus_hx + est1_ip;
            const double sum_abs1 = std::abs(base_offset) + std::abs(hx) + std::abs(est1_ip);
            const double cancel_err1 = 4.0 * kU64 * sum_abs1;

            if (!no_fast) {
                const double rad_fast = fast_up_f64(
                    (fp64_s1 ? (q_s1_norm * g_mul) : q_ep_coeff) * ep1 +
                    (fp64_s1 ? (eps_s1 * g_mul) : q_xn_coeff) * xn +
                    (dot_err1 + hx_err + base_err + cancel_err1) * g_mul);
                const double ub_fast = fast_up_f64(est1 + rad_fast);
                if (ub_fast < tau_k) {
                    stats.stage1_fast_pruned++;
                    continue;
                }
            }

            double q_perp1 = no_orth ? q_s1_norm : safe_orth_q_perp(dot1, ed1, q_s1_norm, xhn1);
            double rad1 = fast_up_f64(
                (q_perp1 * ep1 + eps_s1 * xn + dot_err1 + hx_err + base_err + cancel_err1) * g_mul);
            double ub1 = fast_up_f64(est1 + rad1);
            if (ub1 < tau_k) {
                stats.stage1_orth_pruned++;
                continue;
            }

            if (!p1_base || !cm_base) {
                double lb1 = approx_on_demoted ? est1 : fast_down_f64(est1 - rad1);
                double ub1_eff = approx_on_demoted ? est1 : ub1;
                borderline.push_back({pos, lb1, ub1_eff, est1});
                if (static_cast<int>(heap.size()) < K) {
                    heap.push_back({lb1, ub1_eff, est1, pos});
                    std::push_heap(heap.begin(), heap.end(), cmp_min);
                    if (static_cast<int>(heap.size()) == K) tau_k = heap.front().lb;
                } else if (lb1 > tau_k) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_min);
                    heap.back() = {lb1, ub1_eff, est1, pos};
                    std::push_heap(heap.begin(), heap.end(), cmp_min);
                    tau_k = heap.front().lb;
                }
                continue;
            }

            // Stage 2: Plane 0 (L1-warm) + Plane 1 with exact coordinatewise abs-sum bound (kills Counterexample 4.4!)
            stats.stage2_refined++;
            const uint8_t* p1_i = p1_base + loc * bytes_per_vec;
            const ColdMeta23& cm = cm_base[loc];
            double dot2 = 0.0;
            double abs_coord2 = 0.0;
            const double inv128 = 1.0 / 128.0;
            for (int g = 0; g < G; ++g) {
                double bd = 0.0, ba = 0.0;
                dot128_p01_f64(p0_i + g * 64, p1_i + g * 64, qflo + g * 64, qfhi + g * 64,
                               static_cast<double>(a_i[g]) * inv128, bd, ba);
                dot2 += bd;
                abs_coord2 += ba;
            }
            const double ed2 = gamma_s2 * abs_coord2 + 1e-300;
            const double b2 = static_cast<double>(cm.beta2);
            const double est2_ip = b2 * dot2;
            const double est2 = base_minus_hx + est2_ip;
            const double cancel_err2 = 4.0 * kU64 * (std::abs(base_offset) + std::abs(hx) + std::abs(est2_ip));
            const double dot_err2 = std::abs(b2) * ed2 + g_beta_cert * (std::abs(est2_ip) + std::abs(b2) * ed2);
            double q_perp2 = no_orth ? q_rot_norm_up : safe_orth_q_perp(dot2, ed2, q_rot_norm_up, static_cast<double>(cm.xhat_norm2));
            double rad2 = fast_up_f64(
                (q_perp2 * static_cast<double>(cm.e_perp2) + eps_q_fp * xn + dot_err2 + hx_err + base_err + cancel_err2) * g_mul);
            double ub2 = fast_up_f64(est2 + rad2);
            if (ub2 < tau_k) continue;

            // Stage 3: Plane 2 ONLY via exact Theorem 1 additive telescoping + coordinatewise abs-sum bound!
            double final_lb, final_ub, final_est;
            if (p2_base && !two_plane) {
                stats.stage3_refined++;
                const uint8_t* p2_i = p2_base + loc * bytes_per_vec;
                double dot3 = dot2;
                double abs_coord3 = abs_coord2;
                const double inv2048 = 1.0 / 2048.0;
                for (int g = 0; g < G; ++g) {
                    double bd = 0.0, ba = 0.0;
                    dot128_p2_inc_f64(p2_i + g * 64, qflo + g * 64, qfhi + g * 64,
                                      static_cast<double>(a_i[g]) * inv2048, bd, ba);
                    dot3 += bd;
                    abs_coord3 += ba;
                }
                const double ed3 = gamma_s3 * abs_coord3 + 1e-300;
                const double b3 = static_cast<double>(cm.beta3);
                const double est3_ip = b3 * dot3;
                final_est = base_minus_hx + est3_ip;
                const double cancel_err3 = 4.0 * kU64 * (std::abs(base_offset) + std::abs(hx) + std::abs(est3_ip));
                const double dot_err3 = std::abs(b3) * ed3 + g_beta_cert * (std::abs(est3_ip) + std::abs(b3) * ed3);
                double q_perp3 = no_orth ? q_rot_norm_up : safe_orth_q_perp(dot3, ed3, q_rot_norm_up, static_cast<double>(cm.xhat_norm3));
                double rad3 = fast_up_f64(
                    (q_perp3 * static_cast<double>(cm.e_perp3) + eps_q_fp * xn + dot_err3 + hx_err + base_err + cancel_err3) * g_mul);
                final_ub = fast_up_f64(final_est + rad3);
                final_lb = fast_down_f64(final_est - rad3);
                if (final_ub < tau_k) continue;
            } else {
                final_ub = ub2;
                final_lb = fast_down_f64(est2 - rad2);
                final_est = est2;
            }

            borderline.push_back({pos, final_lb, final_ub, final_est});
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({final_lb, final_ub, final_est, pos});
                std::push_heap(heap.begin(), heap.end(), cmp_min);
                if (static_cast<int>(heap.size()) == K) tau_k = heap.front().lb;
            } else if (final_lb > tau_k) {
                std::pop_heap(heap.begin(), heap.end(), cmp_min);
                heap.back() = {final_lb, final_ub, final_est, pos};
                std::push_heap(heap.begin(), heap.end(), cmp_min);
                tau_k = heap.front().lb;
            }
        }
    }

    // Exact Ordered Top-K + Canonical Binary64 Reference Score Finalizer (handles |A|=0, |A|<K, |A|=K, ties, -0.0!)
    void finalize_exact(const float* q_raw, int K, double tau_k, bool exact_ordered_scores,
                        bool skip_fp32_fallback, std::vector<BorderCand>& borderline,
                        int64_t* out_ids, float* out_scores, double* out_scores_f64,
                        QueryStats& stats) const {
        std::vector<BorderCand> active;
        active.reserve(borderline.size());
        for (const auto& c : borderline) {
            if (c.ub >= tau_k) active.push_back(c);
        }
        auto cmp_cand = [&](const BorderCand& a, const BorderCand& b) {
            double ea = canonical_zero(a.est), eb = canonical_zero(b.est);
            if (ea != eb) return ea > eb;
            return orig_ids[a.pos] < orig_ids[b.pos];
        };
        std::sort(active.begin(), active.end(), cmp_cand);

        if (keep_raw_fp32 && !skip_fp32_fallback && !active.empty()) {
            int top_lim = std::min<int>(K, static_cast<int>(active.size()));
            double min_topK_lb = std::numeric_limits<double>::infinity();
            for (int j = 0; j < top_lim; ++j) min_topK_lb = std::min(min_topK_lb, active[j].lb);
            double max_rest_ub = -std::numeric_limits<double>::infinity();
            for (size_t j = static_cast<size_t>(top_lim); j < active.size(); ++j) {
                max_rest_ub = std::max(max_rest_ub, active[j].ub);
            }
            bool boundary_overlap = (static_cast<int>(active.size()) > K) && (min_topK_lb <= max_rest_ub);

            for (size_t idx = 0; idx < active.size(); ++idx) {
                auto& c = active[idx];
                bool in_boundary = boundary_overlap && (c.ub >= min_topK_lb && c.lb <= max_rest_ub);
                bool in_topk_exact = exact_ordered_scores && (static_cast<int>(idx) < top_lim);
                if (in_boundary || in_topk_exact) {
                    int64_t oid = orig_ids[c.pos];
                    const float* xr = raw_fp32.data() + oid * D_orig;
                    double sc = exact_ref_score_f64(xr, q_raw, D_orig, metric, is_ivf && (metric == 1));
                    c.lb = sc; c.ub = sc; c.est = sc;
                    stats.fp32_fallbacks++;
                }
            }
            std::sort(active.begin(), active.end(), cmp_cand);
        }

        int out_n = std::min<int>(K, static_cast<int>(active.size()));
        for (int r = 0; r < out_n; ++r) {
            out_ids[r] = orig_ids[active[r].pos];
            double sc = canonical_zero(active[r].est);
            out_scores[r] = static_cast<float>(sc);
            if (out_scores_f64) out_scores_f64[r] = sc;
        }
        for (int r = out_n; r < K; ++r) {
            out_ids[r] = -1;
            out_scores[r] = -std::numeric_limits<float>::infinity();
            if (out_scores_f64) out_scores_f64[r] = -std::numeric_limits<double>::infinity();
        }

        const size_t bytes_per_vec = static_cast<size_t>(Dp / 2);
        stats.bytes_plane1 = stats.stage2_refined * (2 * bytes_per_vec);
        stats.bytes_plane2 = stats.stage3_refined * bytes_per_vec;
        stats.bytes_dir_cold = stats.stage2_refined * 12 + stats.stage3_refined * 12;
        stats.bytes_fp32_fb = stats.fp32_fallbacks * static_cast<uint64_t>(D_orig * 4);
    }

    void search_flat_one(const float* q_raw, int K, int mode, int ablation_flags,
                         int64_t* out_ids, float* out_scores, double* out_scores_f64,
                         QueryStats* st) const {
        auto t0 = std::chrono::steady_clock::now();
        QueryStats stats{};
        if (N == 0 || K <= 0) {
            for (int r = 0; r < K; ++r) {
                out_ids[r] = -1;
                out_scores[r] = -std::numeric_limits<float>::infinity();
                if (out_scores_f64) out_scores_f64[r] = -std::numeric_limits<double>::infinity();
            }
            if (st) *st = stats;
            return;
        }

        std::vector<double> q64(D_orig);
        double qmax = 0.0;
        bool q_ok = true;
        for (int r = 0; r < D_orig; ++r) {
            double v = static_cast<double>(q_raw[r]);
            if (!std::isfinite(v)) { q_ok = false; break; }
            q64[r] = v;
            qmax = std::max(qmax, std::abs(v));
        }
        double q_raw_norm_up = 0.0;
        if (q_ok && qmax > 0.0) {
            double ssq = 0.0;
            for (int r = 0; r < D_orig; ++r) {
                double s = q64[r] / qmax;
                ssq += s * s;
            }
            q_raw_norm_up = nextup_f64(qmax * std::sqrt(ssq) * (1.0 + gamma64(D_orig + 16)));
            if (!std::isfinite(q_raw_norm_up) || q_raw_norm_up > kNormCap) q_ok = false;
        }

        std::vector<double> q_eff64(D_orig);
        double base_offset = 0.0;
        double base_err = 0.0;
        if (q_ok && metric == 1) {
            double dsq = 0.0;
            for (int r = 0; r < D_orig; ++r) {
                double d = has_mean_shift ? (q64[r] - mean_shift64[r]) : q64[r];
                q_eff64[r] = d;
                dsq += d * d;
            }
            base_offset = -0.5 * dsq;
            const double g_c0 = gamma64(D_orig + 32);
            double qplusm = q_raw_norm_up + mean_norm_up;
            base_err = nextup_f64(8.0 * g_c0 * (std::abs(base_offset) + qplusm * qplusm));
        } else {
            q_eff64 = q64;
        }

        PreparedQuery pq;
        if (q_ok) {
            prepare_query_vec(q_eff64.data(), D_orig, Dp, G, use_rotation, signs.data(), q_raw_norm_up, pq);
        } else {
            pq.out_of_domain = true;
        }

        if (pq.out_of_domain && keep_raw_fp32) {
            // Conservative exact binary64 fallback for out-of-domain / non-finite queries
            struct RItem { double sc; int64_t oid; };
            std::vector<RItem> all(N);
            for (int64_t i = 0; i < N; ++i) {
                all[i] = {exact_ref_score_f64(raw_fp32.data() + i * D_orig, q_raw, D_orig, metric, false), i};
            }
            int out_n = std::min<int>(K, static_cast<int>(N));
            std::partial_sort(all.begin(), all.begin() + out_n, all.end(), [](const RItem& a, const RItem& b) {
                if (a.sc != b.sc) return a.sc > b.sc;
                return a.oid < b.oid;
            });
            for (int r = 0; r < out_n; ++r) {
                out_ids[r] = all[r].oid;
                out_scores[r] = static_cast<float>(all[r].sc);
                if (out_scores_f64) out_scores_f64[r] = all[r].sc;
            }
            for (int r = out_n; r < K; ++r) {
                out_ids[r] = -1;
                out_scores[r] = -std::numeric_limits<float>::infinity();
                if (out_scores_f64) out_scores_f64[r] = -std::numeric_limits<double>::infinity();
            }
            stats.fp32_fallbacks = static_cast<uint64_t>(N);
            stats.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (st) *st = stats;
            return;
        }

        if (mode == 1) {
            // Plane-0 Approximate-Only mode (separated cleanly from exact certification)
            std::vector<HeapItem> heap;
            heap.reserve(K + 1);
            auto cmp_min = [](const HeapItem& a, const HeapItem& b) { return a.lb > b.lb; };
            double tau_k = -std::numeric_limits<double>::infinity();
            const size_t bytes_per_vec = static_cast<size_t>(Dp / 2);
            const double* hx_ptr = (metric == 1) ? half_x_sq.data() : nullptr;
            for (const auto& part : partitions) {
                for (uint32_t loc = 0; loc < part.count; ++loc) {
                    int64_t pos = part.start_id + loc;
                    const uint8_t* p0_i = part.slab_p0 + loc * bytes_per_vec;
                    const float* a_i = alpha.data() + pos * G;
                    const HotMeta1 m = hot1[pos];
                    double dot1 = 0.0;
                    for (int g = 0; g < G; ++g) {
                        int32_t idot = dot128_u4_i8(p0_i + g * 64, pq.q_lo.data() + g * 64, pq.q_hi.data() + g * 64);
                        double centered = static_cast<double>(idot) - 7.5 * static_cast<double>(pq.q_i8_sum[g]);
                        dot1 += (static_cast<double>(a_i[g]) * pq.sq_inv8[g]) * centered;
                    }
                    double sc = base_offset + static_cast<double>(m.beta1) * dot1 - (hx_ptr ? hx_ptr[pos] : 0.0);
                    if (static_cast<int>(heap.size()) < K) {
                        heap.push_back({sc, sc, sc, pos});
                        std::push_heap(heap.begin(), heap.end(), cmp_min);
                        if (static_cast<int>(heap.size()) == K) tau_k = heap.front().lb;
                    } else if (sc > tau_k) {
                        std::pop_heap(heap.begin(), heap.end(), cmp_min);
                        heap.back() = {sc, sc, sc, pos};
                        std::push_heap(heap.begin(), heap.end(), cmp_min);
                        tau_k = heap.front().lb;
                    }
                }
            }
            std::sort(heap.begin(), heap.end(), [&](const HeapItem& a, const HeapItem& b) {
                if (a.est != b.est) return a.est > b.est;
                return orig_ids[a.pos] < orig_ids[b.pos];
            });
            int out_n = std::min<int>(K, static_cast<int>(heap.size()));
            for (int r = 0; r < out_n; ++r) {
                out_ids[r] = orig_ids[heap[r].pos];
                out_scores[r] = static_cast<float>(heap[r].est);
                if (out_scores_f64) out_scores_f64[r] = heap[r].est;
            }
            for (int r = out_n; r < K; ++r) {
                out_ids[r] = -1;
                out_scores[r] = -std::numeric_limits<float>::infinity();
                if (out_scores_f64) out_scores_f64[r] = -std::numeric_limits<double>::infinity();
            }
            stats.stage1_scanned = static_cast<uint64_t>(N);
            stats.bytes_plane0 = static_cast<uint64_t>(N) * bytes_per_vec;
            stats.bytes_dir_hot = static_cast<uint64_t>(N) * (G * 4 + 16 + (metric == 1 ? 8 : 0));
        } else {
            // mode == 0: Certified Exact Ordered Top-K + Canonical Binary64 Reference Scores
            // mode == 2: Certified Exact Unordered Membership
            // mode == 3: Mixed-Tier Approximate Serving (demoted Tier-1 partitions ranked by est1 without FP32 fallback)
            std::vector<HeapItem> heap;
            heap.reserve(K + 1);
            std::vector<BorderCand> borderline;
            borderline.reserve(64);
            double tau_k = -std::numeric_limits<double>::infinity();
            bool approx_demoted = (mode == 3);
            for (const auto& part : partitions) {
                scan_partition_exact(part, pq, q_raw, base_offset, base_err, K, ablation_flags, approx_demoted,
                                     tau_k, heap, borderline, stats);
            }
            finalize_exact(q_raw, K, tau_k, (mode == 0), approx_demoted, borderline,
                           out_ids, out_scores, out_scores_f64, stats);
        }

        auto t1 = std::chrono::steady_clock::now();
        stats.elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (st) *st = stats;
    }

    void search_ivf_one(const float* q_raw, int K, int nprobe, int mode,
                        int64_t* out_ids, float* out_scores, double* out_scores_f64,
                        QueryStats* st) const {
        auto t0 = std::chrono::steady_clock::now();
        QueryStats stats{};
        if (N == 0 || nlist == 0 || nprobe <= 0 || K <= 0) {
            for (int r = 0; r < K; ++r) {
                out_ids[r] = -1;
                out_scores[r] = -std::numeric_limits<float>::infinity();
                if (out_scores_f64) out_scores_f64[r] = -std::numeric_limits<double>::infinity();
            }
            if (st) *st = stats;
            return;
        }

        std::vector<double> q64(D_orig);
        double qmax = 0.0;
        for (int r = 0; r < D_orig; ++r) {
            q64[r] = static_cast<double>(q_raw[r]);
            qmax = std::max(qmax, std::abs(q64[r]));
        }
        double q_raw_norm_up = 0.0;
        if (qmax > 0.0) {
            double ssq = 0.0;
            for (int r = 0; r < D_orig; ++r) {
                double s = q64[r] / qmax;
                ssq += s * s;
            }
            q_raw_norm_up = nextup_f64(qmax * std::sqrt(ssq) * (1.0 + gamma64(D_orig + 16)));
        }

        struct CItem { double score; double dist_norm; double score_err; int cid; };
        std::vector<CItem> cscores(nlist);
        const double g_c0 = gamma64(D_orig + 32);
        for (int c = 0; c < nlist; ++c) {
            const float* cp = centroids.data() + static_cast<size_t>(c) * D_orig;
            double cn = centroid_norms_up[c];
            if (metric == 1) {
                double dsq = 0.0;
                for (int r = 0; r < D_orig; ++r) {
                    double d = q64[r] - static_cast<double>(cp[r]);
                    dsq += d * d;
                }
                double neg_hd2 = -0.5 * dsq;
                double d_norm = std::sqrt(dsq);
                // Includes c_0 error + canonical binary64 f_ref & residual subtraction error
                double s_err = nextup_f64(8.0 * g_c0 * (std::abs(neg_hd2) + (q_raw_norm_up + cn) * (q_raw_norm_up + cn)));
                cscores[c] = {neg_hd2, d_norm, s_err, c};
            } else {
                double ip = 0.0, abs_ip = 0.0;
                for (int r = 0; r < D_orig; ++r) {
                    double p = q64[r] * static_cast<double>(cp[r]);
                    ip += p;
                    abs_ip += std::abs(p);
                }
                // Includes c_0 error + canonical f_ref & residual subtraction error on centroid term
                double s_err = nextup_f64(2.0 * g_c0 * (abs_ip + q_raw_norm_up * cn));
                cscores[c] = {ip, 0.0, s_err, c};
            }
        }
        int np = std::min(nprobe, nlist);
        std::partial_sort(cscores.begin(), cscores.begin() + np, cscores.end(),
                          [](const CItem& a, const CItem& b) {
                              if (a.score != b.score) return a.score > b.score;
                              return a.cid < b.cid;
                          });

        std::vector<HeapItem> heap;
        heap.reserve(K + 1);
        std::vector<BorderCand> borderline;
        borderline.reserve(64);
        double tau_k = -std::numeric_limits<double>::infinity();
        bool approx_demoted = (mode == 3);

        PreparedQuery pq_ip;
        if (metric == 0) {
            prepare_query_vec(q64.data(), D_orig, Dp, G, use_rotation, signs.data(), q_raw_norm_up, pq_ip);
        }

        std::vector<double> q_minus_c(D_orig);
        PreparedQuery pq_l2;
        for (int idx = 0; idx < np; ++idx) {
            int cid = cscores[idx].cid;
            const Partition& part = partitions[cid];
            if (part.count == 0) continue;

            if (metric == 1) {
                if (!part.has_oob) {
                    double d_down = nextdown_f64(cscores[idx].dist_norm * (1.0 - g_c0));
                    double lb_dist = d_down - part.max_res_norm;
                    if (lb_dist > 0.0 && nextup_f64(-0.5 * lb_dist * lb_dist + cscores[idx].score_err) < tau_k) {
                        continue;
                    }
                }
                const float* cp = centroids.data() + static_cast<size_t>(cid) * D_orig;
                for (int r = 0; r < D_orig; ++r) q_minus_c[r] = q64[r] - static_cast<double>(cp[r]);
                prepare_query_vec(q_minus_c.data(), D_orig, Dp, G, use_rotation, signs.data(), q_raw_norm_up, pq_l2);
                scan_partition_exact(part, pq_l2, q_raw, cscores[idx].score, cscores[idx].score_err,
                                     K, 0, approx_demoted, tau_k, heap, borderline, stats);
            } else {
                if (!part.has_oob) {
                    double cluster_ub = nextup_f64(cscores[idx].score + cscores[idx].score_err +
                                                   (pq_ip.q_norm_up + pq_ip.eps_q_fp) * part.max_res_norm);
                    if (cluster_ub < tau_k) continue;
                }
                scan_partition_exact(part, pq_ip, q_raw, cscores[idx].score, cscores[idx].score_err,
                                     K, 0, approx_demoted, tau_k, heap, borderline, stats);
            }
        }

        stats.bytes_dir_hot += static_cast<uint64_t>(nlist) * static_cast<uint64_t>(D_orig * 4);
        finalize_exact(q_raw, K, tau_k, (mode == 0), approx_demoted, borderline,
                       out_ids, out_scores, out_scores_f64, stats);

        auto t1 = std::chrono::steady_clock::now();
        stats.elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (st) *st = stats;
    }

    // Exact exhaustive binary64 reference over the IDENTICAL probed clusters
    void search_ivf_exact_ref_one(const float* q_raw, int K, int nprobe,
                                  int64_t* out_ids, float* out_scores, double* out_scores_f64) const {
        if (N == 0 || nlist == 0 || nprobe <= 0 || K <= 0) {
            for (int r = 0; r < K; ++r) {
                out_ids[r] = -1;
                out_scores[r] = -std::numeric_limits<float>::infinity();
                if (out_scores_f64) out_scores_f64[r] = -std::numeric_limits<double>::infinity();
            }
            return;
        }
        std::vector<double> q64(D_orig);
        for (int r = 0; r < D_orig; ++r) q64[r] = static_cast<double>(q_raw[r]);
        struct CItem { double score; int cid; };
        std::vector<CItem> cscores(nlist);
        for (int c = 0; c < nlist; ++c) {
            const float* cp = centroids.data() + static_cast<size_t>(c) * D_orig;
            if (metric == 1) {
                double dsq = 0.0;
                for (int r = 0; r < D_orig; ++r) {
                    double d = q64[r] - static_cast<double>(cp[r]);
                    dsq += d * d;
                }
                cscores[c] = {-0.5 * dsq, c};
            } else {
                double ip = 0.0;
                for (int r = 0; r < D_orig; ++r) ip += q64[r] * static_cast<double>(cp[r]);
                cscores[c] = {ip, c};
            }
        }
        int np = std::min(nprobe, nlist);
        std::partial_sort(cscores.begin(), cscores.begin() + np, cscores.end(),
                          [](const CItem& a, const CItem& b) {
                              if (a.score != b.score) return a.score > b.score;
                              return a.cid < b.cid;
                          });
        struct RItem { double sc; int64_t oid; };
        std::vector<RItem> all;
        for (int idx = 0; idx < np; ++idx) {
            const Partition& part = partitions[cscores[idx].cid];
            for (uint32_t loc = 0; loc < part.count; ++loc) {
                int64_t oid = orig_ids[part.start_id + loc];
                double sc = exact_ref_score_f64(raw_fp32.data() + oid * D_orig, q_raw, D_orig, metric, (metric == 1));
                all.push_back({sc, oid});
            }
        }
        int out_n = std::min<int>(K, static_cast<int>(all.size()));
        std::partial_sort(all.begin(), all.begin() + out_n, all.end(),
                          [](const RItem& a, const RItem& b) {
                              if (a.sc != b.sc) return a.sc > b.sc;
                              return a.oid < b.oid;
                          });
        for (int r = 0; r < out_n; ++r) {
            out_ids[r] = all[r].oid;
            out_scores[r] = static_cast<float>(all[r].sc);
            if (out_scores_f64) out_scores_f64[r] = all[r].sc;
        }
        for (int r = out_n; r < K; ++r) {
            out_ids[r] = -1;
            out_scores[r] = -std::numeric_limits<float>::infinity();
            if (out_scores_f64) out_scores_f64[r] = -std::numeric_limits<double>::infinity();
        }
    }
};

// Matched C++ SIMD FP32 Flat baseline
void fp32_flat_search(const float* X, int64_t N, int D, const float* half_x_sq,
                      int metric, const float* q, int K,
                      int64_t* out_ids, float* out_scores) {
    struct Item { float s; int64_t id; };
    std::vector<Item> heap;
    heap.reserve(K + 1);
    auto cmp = [](const Item& a, const Item& b) { return a.s > b.s; };
    float tau = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < N; ++i) {
        float sc = dot_f32(X + i * D, q, D) - (metric == 1 ? half_x_sq[i] : 0.0f);
        if (static_cast<int>(heap.size()) < K) {
            heap.push_back({sc, i});
            std::push_heap(heap.begin(), heap.end(), cmp);
            if (static_cast<int>(heap.size()) == K) tau = heap.front().s;
        } else if (sc > tau) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            heap.back() = {sc, i};
            std::push_heap(heap.begin(), heap.end(), cmp);
            tau = heap.front().s;
        }
    }
    std::sort(heap.begin(), heap.end(), [](const Item& a, const Item& b) {
        if (a.s != b.s) return a.s > b.s;
        return a.id < b.id;
    });
    int out_n = std::min<int>(K, static_cast<int>(heap.size()));
    for (int r = 0; r < out_n; ++r) {
        out_ids[r] = heap[r].id;
        out_scores[r] = heap[r].s;
    }
}

// Canonical Binary64 Exact Oracle Full-Scan baseline (computes identical ordered f_ref contract!)
void fp64_exact_flat_search(const float* X, int64_t N, int D, int metric,
                            const float* q, int K,
                            int64_t* out_ids, float* out_scores, double* out_scores_f64) {
    struct Item { double s; int64_t id; };
    std::vector<Item> heap;
    heap.reserve(K + 1);
    auto cmp = [](const Item& a, const Item& b) {
        if (a.s != b.s) return a.s > b.s;
        return a.id < b.id; // min-heap pops WORST item: lower score, or larger ID on tie!
    };
    for (int64_t i = 0; i < N; ++i) {
        double sc = exact_ref_score_f64(X + i * D, q, D, metric, false);
        if (static_cast<int>(heap.size()) < K) {
            heap.push_back({sc, i});
            std::push_heap(heap.begin(), heap.end(), cmp);
        } else {
            const Item& top = heap.front();
            if (sc > top.s || (sc == top.s && i < top.id)) {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                heap.back() = {sc, i};
                std::push_heap(heap.begin(), heap.end(), cmp);
            }
        }
    }
    std::sort(heap.begin(), heap.end(), [](const Item& a, const Item& b) {
        if (a.s != b.s) return a.s > b.s;
        return a.id < b.id;
    });
    int out_n = std::min<int>(K, static_cast<int>(heap.size()));
    for (int r = 0; r < out_n; ++r) {
        out_ids[r] = heap[r].id;
        out_scores[r] = static_cast<float>(heap[r].s);
        if (out_scores_f64) out_scores_f64[r] = heap[r].s;
    }
}

// PDX-BOND-style Dimension-Major Vertical Exact Pruning Engine (matched C++ exact baseline!)
// Layout: blocks of Bv=64 vectors stored dimension-major (dim 0..D-1, 64 contiguous floats per dim)
// with precomputed suffix L2 norms across C=8 dimension chunks for exact early-exit Cauchy-Schwarz pruning.
struct PDXBondIndex {
    int64_t N = 0;
    int D = 0;
    int metric = 0;
    int n_chunks = 8;
    int chunk_dim = 0;
    static constexpr int kBv = 64;
    std::vector<float> vertical_data; // [n_blocks][D][kBv]
    std::vector<float> suffix_norms;  // [n_blocks][n_chunks][kBv]
    std::vector<double> half_x_sq;

    void build(const float* X, int64_t n_vecs, int d_orig, int metric_type) {
        N = n_vecs;
        D = d_orig;
        metric = metric_type;
        n_chunks = std::min(8, std::max(2, D / 16));
        chunk_dim = (D + n_chunks - 1) / n_chunks;
        int64_t n_blocks = (N + kBv - 1) / kBv;
        vertical_data.assign(static_cast<size_t>(n_blocks) * D * kBv, 0.0f);
        suffix_norms.assign(static_cast<size_t>(n_blocks) * n_chunks * kBv, 0.0f);
        if (metric == 1) half_x_sq.assign(N, 0.0);

        for (int64_t b = 0; b < n_blocks; ++b) {
            int64_t base = b * kBv;
            int cnt = static_cast<int>(std::min<int64_t>(kBv, N - base));
            float* vblk = vertical_data.data() + static_cast<size_t>(b) * D * kBv;
            for (int r = 0; r < D; ++r) {
                float* row = vblk + static_cast<size_t>(r) * kBv;
                for (int j = 0; j < cnt; ++j) row[j] = X[(base + j) * D + r];
            }
            // Suffix L2 norms after each chunk c (remaining dims [(c+1)*chunk_dim .. D-1])
            for (int j = 0; j < cnt; ++j) {
                const float* xj = X + (base + j) * D;
                double ssq = 0.0;
                for (int c = n_chunks - 1; c >= 0; --c) {
                    int r_start = c * chunk_dim;
                    int r_end = std::min(D, (c + 1) * chunk_dim);
                    suffix_norms[(static_cast<size_t>(b) * n_chunks + c) * kBv + j] =
                        nextup_f32_from_f64(std::sqrt(ssq) * (1.0 + gamma64(D + 16)));
                    for (int r = r_start; r < r_end; ++r) {
                        double v = static_cast<double>(xj[r]);
                        ssq += v * v;
                    }
                }
                if (metric == 1) half_x_sq[base + j] = 0.5 * ssq;
            }
        }
    }

    void search_one(const float* q, int K, int64_t* out_ids, float* out_scores,
                    uint64_t* out_bytes_read) const {
        // Compute query suffix norms
        std::vector<float> q_suf(n_chunks, 0.0f);
        double qssq = 0.0;
        for (int c = n_chunks - 1; c >= 0; --c) {
            int r_start = c * chunk_dim;
            int r_end = std::min(D, (c + 1) * chunk_dim);
            q_suf[c] = nextup_f32_from_f64(std::sqrt(qssq) * (1.0 + gamma64(D + 16)));
            for (int r = r_start; r < r_end; ++r) {
                double v = static_cast<double>(q[r]);
                qssq += v * v;
            }
        }

        struct Item { double s; int64_t id; };
        std::vector<Item> heap;
        heap.reserve(K + 1);
        auto cmp = [](const Item& a, const Item& b) { return a.s > b.s; };
        double tau = -std::numeric_limits<double>::infinity();
        uint64_t bytes_read = 0;

        int64_t n_blocks = (N + kBv - 1) / kBv;
        alignas(64) float acc[kBv];
        int active[kBv];

        for (int64_t b = 0; b < n_blocks; ++b) {
            int64_t base = b * kBv;
            int cnt = static_cast<int>(std::min<int64_t>(kBv, N - base));
            const float* vblk = vertical_data.data() + static_cast<size_t>(b) * D * kBv;
            for (int j = 0; j < kBv; ++j) {
                acc[j] = (metric == 1 && j < cnt) ? static_cast<float>(-half_x_sq[base + j]) : 0.0f;
                active[j] = j;
            }
            int n_act = cnt;
            for (int c = 0; c < n_chunks && n_act > 0; ++c) {
                int r_start = c * chunk_dim;
                int r_end = std::min(D, (c + 1) * chunk_dim);
                int c_len = r_end - r_start;
                if (n_act == cnt) {
                    // Tight contiguous vertical block scan (auto-vectorized FP32 SIMD over 64 vectors!)
                    for (int r = r_start; r < r_end; ++r) {
                        const float qr = q[r];
                        const float* __restrict row = vblk + static_cast<size_t>(r) * kBv;
                        for (int j = 0; j < kBv; ++j) acc[j] += row[j] * qr;
                    }
                    bytes_read += static_cast<uint64_t>(c_len) * cnt * 4;
                } else {
                    for (int r = r_start; r < r_end; ++r) {
                        const float qr = q[r];
                        const float* __restrict row = vblk + static_cast<size_t>(r) * kBv;
                        for (int a = 0; a < n_act; ++a) {
                            int j = active[a];
                            acc[j] += row[j] * qr;
                        }
                    }
                    bytes_read += static_cast<uint64_t>(c_len) * n_act * 4;
                }
                if (c < n_chunks - 1 && static_cast<int>(heap.size()) == K) {
                    const float* sn = suffix_norms.data() + (static_cast<size_t>(b) * n_chunks + c) * kBv;
                    double qs = static_cast<double>(q_suf[c]);
                    int next_act = 0;
                    for (int a = 0; a < n_act; ++a) {
                        int j = active[a];
                        double av = static_cast<double>(acc[j]);
                        double ub = av + qs * static_cast<double>(sn[j]) + 1e-4 * std::abs(av) + 1e-6;
                        if (ub >= tau) active[next_act++] = j;
                    }
                    n_act = next_act;
                    bytes_read += static_cast<uint64_t>(cnt) * 4;
                }
            }
            for (int a = 0; a < n_act; ++a) {
                int j = active[a];
                double sc = static_cast<double>(acc[j]);
                int64_t id = base + j;
                if (static_cast<int>(heap.size()) < K) {
                    heap.push_back({sc, id});
                    std::push_heap(heap.begin(), heap.end(), cmp);
                    if (static_cast<int>(heap.size()) == K) tau = heap.front().s;
                } else if (sc > tau) {
                    std::pop_heap(heap.begin(), heap.end(), cmp);
                    heap.back() = {sc, id};
                    std::push_heap(heap.begin(), heap.end(), cmp);
                    tau = heap.front().s;
                }
            }
        }
        std::sort(heap.begin(), heap.end(), [](const Item& a, const Item& b) {
            if (a.s != b.s) return a.s > b.s;
            return a.id < b.id;
        });
        int out_n = std::min<int>(K, static_cast<int>(heap.size()));
        for (int r = 0; r < out_n; ++r) {
            out_ids[r] = heap[r].id;
            out_scores[r] = static_cast<float>(heap[r].s);
        }
        if (out_bytes_read) *out_bytes_read = bytes_read;
    }
};

// Monolithic Baseline 1: Full float re-encoding (FP32 -> 4b)
double benchmark_monolithic_reencode(const float* X, int64_t n_vecs, int D) {
    auto t0 = std::chrono::steady_clock::now();
    int Dp = ((D + 127) / 128) * 128;
    std::vector<uint8_t> out(static_cast<size_t>(n_vecs) * (Dp / 2));
    for (int64_t i = 0; i < n_vecs; ++i) {
        const float* xi = X + i * D;
        float amax = 0.0f;
        for (int r = 0; r < D; ++r) amax = std::max(amax, std::abs(xi[r]));
        float inv = (amax > 0.0f) ? (7.5f / amax) : 0.0f;
        uint8_t* dst = out.data() + i * (Dp / 2);
        for (int r = 0; r < D; r += 2) {
            int q0 = std::max(0, std::min(15, static_cast<int>(std::floor((xi[r] + amax) * inv))));
            int q1 = (r + 1 < D) ? std::max(0, std::min(15, static_cast<int>(std::floor((xi[r + 1] + amax) * inv)))) : 0;
            dst[r >> 1] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    volatile uint8_t sink = out[0];
    (void)sink;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Monolithic Baseline 2: Direct Nibble Extraction from packed row-major 12-bit codes (zero float math!)
double benchmark_monolithic_nibble_extract(int64_t n_vecs, int D) {
    int Dp = ((D + 127) / 128) * 128;
    size_t src_bytes = static_cast<size_t>(n_vecs) * (Dp * 3 / 2);
    size_t dst_bytes = static_cast<size_t>(n_vecs) * (Dp / 2);
    std::vector<uint8_t> src(src_bytes, 0xA5);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> dst(dst_bytes);
    const uint8_t* sp = src.data();
    uint8_t* dp = dst.data();
    size_t pairs = dst_bytes;
    for (size_t k = 0; k < pairs; ++k) {
        uint8_t b0 = sp[3 * k];
        uint8_t b1 = sp[3 * k + 1];
        dp[k] = static_cast<uint8_t>((b0 >> 4) | ((b1 & 0x0F) << 4));
    }
    volatile uint8_t sink = dst[0];
    (void)sink;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

} // namespace bitplane

extern "C" {

void* bp_create_flat(const float* X, int64_t N, int D, int metric,
                     int use_rotation, int partition_size, const float* signs128, int keep_raw, int center_l2) {
    auto* idx = new bitplane::BitPlaneIndex();
    idx->build_flat(X, N, D, metric, use_rotation, partition_size, signs128, keep_raw, center_l2);
    return idx;
}

void* bp_create_ivf(const float* X, int64_t N, int D, int metric,
                    int use_rotation, int nlist, const float* centroids, const int32_t* assign,
                    const float* signs128, int keep_raw) {
    auto* idx = new bitplane::BitPlaneIndex();
    idx->build_ivf(X, N, D, metric, use_rotation, nlist, centroids, assign, signs128, keep_raw);
    return idx;
}

void bp_destroy_index(void* handle) {
    delete static_cast<bitplane::BitPlaneIndex*>(handle);
}

void bp_search_flat_batch(void* handle, const float* Q, int n_queries, int K, int mode, int n_threads,
                          int64_t* out_ids, float* out_scores, bitplane::QueryStats* out_stats) {
    auto* idx = static_cast<bitplane::BitPlaneIndex*>(handle);
    if (n_threads <= 1) {
        for (int qi = 0; qi < n_queries; ++qi) {
            idx->search_flat_one(Q + static_cast<int64_t>(qi) * idx->D_orig, K, mode, 0,
                                 out_ids + static_cast<int64_t>(qi) * K,
                                 out_scores + static_cast<int64_t>(qi) * K,
                                 nullptr,
                                 out_stats ? (out_stats + qi) : nullptr);
        }
        return;
    }
    std::vector<std::thread> workers;
    int nt = std::min(n_threads, n_queries);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int qi = t; qi < n_queries; qi += nt) {
                idx->search_flat_one(Q + static_cast<int64_t>(qi) * idx->D_orig, K, mode, 0,
                                     out_ids + static_cast<int64_t>(qi) * K,
                                     out_scores + static_cast<int64_t>(qi) * K,
                                     nullptr,
                                     out_stats ? (out_stats + qi) : nullptr);
            }
        });
    }
    for (auto& w : workers) w.join();
}

void bp_search_flat_ablation_batch(void* handle, const float* Q, int n_queries, int K, int mode,
                                   int ablation_flags, int n_threads,
                                   int64_t* out_ids, float* out_scores, double* out_scores_f64,
                                   bitplane::QueryStats* out_stats) {
    auto* idx = static_cast<bitplane::BitPlaneIndex*>(handle);
    if (n_threads <= 1) {
        for (int qi = 0; qi < n_queries; ++qi) {
            idx->search_flat_one(Q + static_cast<int64_t>(qi) * idx->D_orig, K, mode, ablation_flags,
                                 out_ids + static_cast<int64_t>(qi) * K,
                                 out_scores + static_cast<int64_t>(qi) * K,
                                 out_scores_f64 ? (out_scores_f64 + static_cast<int64_t>(qi) * K) : nullptr,
                                 out_stats ? (out_stats + qi) : nullptr);
        }
        return;
    }
    std::vector<std::thread> workers;
    int nt = std::min(n_threads, n_queries);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int qi = t; qi < n_queries; qi += nt) {
                idx->search_flat_one(Q + static_cast<int64_t>(qi) * idx->D_orig, K, mode, ablation_flags,
                                     out_ids + static_cast<int64_t>(qi) * K,
                                     out_scores + static_cast<int64_t>(qi) * K,
                                     out_scores_f64 ? (out_scores_f64 + static_cast<int64_t>(qi) * K) : nullptr,
                                     out_stats ? (out_stats + qi) : nullptr);
            }
        });
    }
    for (auto& w : workers) w.join();
}

void bp_search_ivf_batch(void* handle, const float* Q, int n_queries, int K, int nprobe, int mode, int n_threads,
                         int64_t* out_ids, float* out_scores, bitplane::QueryStats* out_stats) {
    auto* idx = static_cast<bitplane::BitPlaneIndex*>(handle);
    if (n_threads <= 1) {
        for (int qi = 0; qi < n_queries; ++qi) {
            idx->search_ivf_one(Q + static_cast<int64_t>(qi) * idx->D_orig, K, nprobe, mode,
                                out_ids + static_cast<int64_t>(qi) * K,
                                out_scores + static_cast<int64_t>(qi) * K,
                                nullptr,
                                out_stats ? (out_stats + qi) : nullptr);
        }
        return;
    }
    std::vector<std::thread> workers;
    int nt = std::min(n_threads, n_queries);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int qi = t; qi < n_queries; qi += nt) {
                idx->search_ivf_one(Q + static_cast<int64_t>(qi) * idx->D_orig, K, nprobe, mode,
                                    out_ids + static_cast<int64_t>(qi) * K,
                                    out_scores + static_cast<int64_t>(qi) * K,
                                    nullptr,
                                    out_stats ? (out_stats + qi) : nullptr);
            }
        });
    }
    for (auto& w : workers) w.join();
}

void bp_search_ivf_exact_ref_batch(void* handle, const float* Q, int n_queries, int K, int nprobe,
                                   int64_t* out_ids, float* out_scores) {
    auto* idx = static_cast<bitplane::BitPlaneIndex*>(handle);
    for (int qi = 0; qi < n_queries; ++qi) {
        idx->search_ivf_exact_ref_one(Q + static_cast<int64_t>(qi) * idx->D_orig, K, nprobe,
                                      out_ids + static_cast<int64_t>(qi) * K,
                                      out_scores + static_cast<int64_t>(qi) * K,
                                      nullptr);
    }
}

double bp_downgrade_zero_copy(void* handle, int64_t part_start, int64_t part_end, int target_tier) {
    auto* idx = static_cast<bitplane::BitPlaneIndex*>(handle);
    return idx->downgrade_zero_copy(part_start, part_end, static_cast<uint8_t>(target_tier));
}

double bp_benchmark_monolithic_reencode(const float* X, int64_t n_vecs, int D) {
    return bitplane::benchmark_monolithic_reencode(X, n_vecs, D);
}

double bp_benchmark_monolithic_nibble_extract(int64_t n_vecs, int D) {
    return bitplane::benchmark_monolithic_nibble_extract(n_vecs, D);
}

void bp_fp32_flat_batch(const float* X, int64_t N, int D, const float* half_x_sq,
                        int metric, const float* Q, int n_queries, int K, int n_threads,
                        int64_t* out_ids, float* out_scores, double* out_us) {
    auto run_one = [&](int qi) {
        auto t0 = std::chrono::steady_clock::now();
        bitplane::fp32_flat_search(X, N, D, half_x_sq, metric, Q + static_cast<int64_t>(qi) * D, K,
                                   out_ids + static_cast<int64_t>(qi) * K,
                                   out_scores + static_cast<int64_t>(qi) * K);
        auto t1 = std::chrono::steady_clock::now();
        if (out_us) out_us[qi] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    if (n_threads <= 1) {
        for (int qi = 0; qi < n_queries; ++qi) run_one(qi);
        return;
    }
    std::vector<std::thread> workers;
    int nt = std::min(n_threads, n_queries);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int qi = t; qi < n_queries; qi += nt) run_one(qi);
        });
    }
    for (auto& w : workers) w.join();
}

void bp_fp64_flat_batch(const float* X, int64_t N, int D, int metric,
                        const float* Q, int n_queries, int K, int n_threads,
                        int64_t* out_ids, float* out_scores, double* out_scores_f64, double* out_us) {
    auto run_one = [&](int qi) {
        auto t0 = std::chrono::steady_clock::now();
        bitplane::fp64_exact_flat_search(X, N, D, metric, Q + static_cast<int64_t>(qi) * D, K,
                                         out_ids + static_cast<int64_t>(qi) * K,
                                         out_scores + static_cast<int64_t>(qi) * K,
                                         out_scores_f64 ? (out_scores_f64 + static_cast<int64_t>(qi) * K) : nullptr);
        auto t1 = std::chrono::steady_clock::now();
        if (out_us) out_us[qi] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    if (n_threads <= 1) {
        for (int qi = 0; qi < n_queries; ++qi) run_one(qi);
        return;
    }
    std::vector<std::thread> workers;
    int nt = std::min(n_threads, n_queries);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int qi = t; qi < n_queries; qi += nt) run_one(qi);
        });
    }
    for (auto& w : workers) w.join();
}

void* bp_create_pdx_bond(const float* X, int64_t N, int D, int metric) {
    auto* idx = new bitplane::PDXBondIndex();
    idx->build(X, N, D, metric);
    return idx;
}

void bp_destroy_pdx_bond(void* handle) {
    delete static_cast<bitplane::PDXBondIndex*>(handle);
}

void bp_search_pdx_bond_batch(void* handle, const float* Q, int n_queries, int K, int n_threads,
                              int64_t* out_ids, float* out_scores, uint64_t* out_bytes, double* out_us) {
    auto* idx = static_cast<bitplane::PDXBondIndex*>(handle);
    auto run_one = [&](int qi) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t br = 0;
        idx->search_one(Q + static_cast<int64_t>(qi) * idx->D, K,
                        out_ids + static_cast<int64_t>(qi) * K,
                        out_scores + static_cast<int64_t>(qi) * K, &br);
        auto t1 = std::chrono::steady_clock::now();
        if (out_bytes) out_bytes[qi] = br;
        if (out_us) out_us[qi] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    if (n_threads <= 1) {
        for (int qi = 0; qi < n_queries; ++qi) run_one(qi);
        return;
    }
    std::vector<std::thread> workers;
    int nt = std::min(n_threads, n_queries);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int qi = t; qi < n_queries; qi += nt) run_one(qi);
        });
    }
    for (auto& w : workers) w.join();
}

int bp_get_arch_id() {
#if defined(BP_ARCH_NEON)
    return 1;
#elif defined(BP_ARCH_AVX2)
    return 2;
#else
    return 0;
#endif
}

} // extern "C"
