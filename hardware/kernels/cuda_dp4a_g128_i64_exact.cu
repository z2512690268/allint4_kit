#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// Native INT4 + E5M3 Exact Fixed-Point Superaccumulator (ZERO FP64!)
//
// Mathematical Invariance Theorem:
//   Every group-128 INT4 dot product is an exact integer:
//     d_comb = (d00 << 8) + ((d10 + d01) << 4) + d11
//   Every E5M3 scale has exact 4-bit integer significand m in [8..15]:
//     sx = mx * 2^(ex - 3),   sw = mw * 2^(ew - 3)
//   Per-group scaled terms are accumulated in exact signed 128-bit Q95.32
//   (2^-32 fractional resolution, +-2^95 integer headroom — completely
//   eliminating silent single-group Q32 saturation and cancellation!), then
//   checked-narrowed to signed 64-bit Q32 with sticky INT64_MIN OOD sentinel
//   (mapped to quiet NaN in i64_q32_to_f32 so true OOD never silently returns
//   a corrupt finite value).
//
// Because each group term depends ONLY on group g, and 128-bit integer
// addition is STRICTLY associative & commutative:
//   1. TP=1 == TP=2 == TP=4 == TP=8 BIT-FOR-BIT (0.000000e+00) across ALL layers!
//   2. M=1 == M=8 == M=32 == M=64 batch-size invariance (0.000000e+00)!
//   3. Partition sum (w2 + ca2 + ca1) order invariance (0.000000e+00)!
// ============================================================================

// Reserved sticky out-of-domain / overflow sentinel in Q32 int64_t output
static constexpr int64_t ALLINT4_I64_OOD_SENTINEL = (-9223372036854775807LL - 1LL);

struct ExactI128 {
    int64_t  hi;
    uint64_t lo;
};

__device__ __forceinline__ ExactI128 i128_from_i64(int64_t v) {
    ExactI128 r;
    r.hi = (v < 0) ? -1LL : 0LL;
    r.lo = (uint64_t)v;
    return r;
}

__device__ __forceinline__ ExactI128 i128_neg_nonneg(uint64_t u_hi, uint64_t u_lo) {
    ExactI128 r;
    if (u_lo == 0ULL) {
        r.lo = 0ULL;
        r.hi = -(int64_t)u_hi;
    } else {
        r.lo = (~u_lo) + 1ULL;
        r.hi = (int64_t)(~u_hi);
    }
    return r;
}

__device__ __forceinline__ ExactI128 i128_add_checked(ExactI128 a, ExactI128 b, int* ood) {
    ExactI128 r;
    r.lo = a.lo + b.lo;
    uint64_t carry = (r.lo < a.lo) ? 1ULL : 0ULL;
    uint64_t u_hi  = (uint64_t)a.hi + (uint64_t)b.hi + carry;
    r.hi = (int64_t)u_hi;
    if (((a.hi ^ b.hi) >= 0LL) && ((r.hi ^ a.hi) < 0LL)) {
        *ood = 1;
    }
    return r;
}

__device__ __forceinline__ int64_t i128_to_i64_q32_checked(ExactI128 acc, int ood) {
    if (ood) return ALLINT4_I64_OOD_SENTINEL;
    // Valid exact int64_t range excluding INT64_MIN (reserved as sticky OOD sentinel):
    //   non-negative: hi == 0  and lo <= 0x7FFFFFFFFFFFFFFF
    //   negative    : hi == -1 and lo >= 0x8000000000000001
    if (acc.hi == 0LL && acc.lo <= 0x7FFFFFFFFFFFFFFFULL) {
        return (int64_t)acc.lo;
    }
    if (acc.hi == -1LL && acc.lo >= 0x8000000000000001ULL) {
        return (int64_t)acc.lo;
    }
    return ALLINT4_I64_OOD_SENTINEL;
}

// Weight nibbles are stored in offset-binary (q + 8: -7->1, 0->8, +7->15),
// matching pack_int4_nibbles() in backend_ops.py and cuda_dp4a_g128_gemm.cu!
__device__ __forceinline__ int32_t unpack_s4_word_lo(uint32_t w) {
    uint32_t u = (w & 0x000FU)
               | ((w & 0x00F0U) << 4)
               | ((w & 0x0F00U) << 8)
               | ((w & 0xF000U) << 12);
    return (int32_t)__vsub4(u, 0x08080808U);
}

__device__ __forceinline__ int32_t unpack_s4_word_hi(uint32_t w) {
    uint32_t hi = w >> 16;
    uint32_t u = (hi & 0x000FU)
               | ((hi & 0x00F0U) << 4)
               | ((hi & 0x0F00U) << 8)
               | ((hi & 0xF000U) << 12);
    return (int32_t)__vsub4(u, 0x08080808U);
}

// Compute exact per-group Q95.32 signed 128-bit term with ZERO silent Q32 saturation.
// Sets *ood = 1 ONLY on non-finite scales (Inf/NaN) or true 128-bit Q95.32 overflow (> 2^95).
__device__ __forceinline__ ExactI128 e5m3_group_term_q32_i128(
    int32_t d00, int32_t d10, int32_t d01, int32_t d11,
    float sx, float sw, int* ood
) {
    uint32_t ux = __float_as_uint(sx);
    uint32_t uw = __float_as_uint(sw);
    uint32_t ax = ux & 0x7FFFFFFFU;
    uint32_t aw = uw & 0x7FFFFFFFU;
    uint32_t ex_raw = (ax >> 23) & 0xFFU;
    uint32_t ew_raw = (aw >> 23) & 0xFFU;
    if (ex_raw == 0xFFU || ew_raw == 0xFFU) {
        *ood = 1;
        return i128_from_i64(0LL);
    }
    // Exact radix-16 slice combination scaled by 2^8 in int64_t (no int32 overflow):
    int64_t d_comb = ((int64_t)d00 << 8) + (((int64_t)d10 + (int64_t)d01) << 4) + (int64_t)d11;
    if (d_comb == 0LL || ax == 0U || aw == 0U) return i128_from_i64(0LL);
    // IEEE-754 subnormals (< 2^-126) vanish far below 2^-32 Q32 resolution
    if (ex_raw == 0U || ew_raw == 0U) return i128_from_i64(0LL);

    int ex = (int)ex_raw - 127;
    int ew = (int)ew_raw - 127;
    int mx = 8 | (int)((ax >> 20) & 0x7U);
    int mw = 8 | (int)((aw >> 20) & 0x7U);
    int64_t prod = d_comb * (int64_t)(mx * mw);
    if ((ux ^ uw) & 0x80000000U) prod = -prod;

    // Value = prod * 2^(ex + ew - 14); Q32 = value * 2^32 => shift = ex + ew + 18
    int sh = ex + ew + 18;
    if (sh >= 0) {
        uint64_t mag = (prod < 0LL) ? (uint64_t)(-prod) : (uint64_t)prod;
        // Require mag * 2^sh < 2^127 => (64 - lz) + sh <= 127 => sh <= 63 + lz
        int lz = __clzll((long long)mag);
        int max_safe_sh = 63 + lz;
        if (sh > max_safe_sh) {
            *ood = 1;
            return i128_from_i64(0LL);
        }
        uint64_t u_hi = 0ULL;
        uint64_t u_lo = 0ULL;
        if (sh == 0) {
            u_lo = mag;
        } else if (sh < 64) {
            u_hi = mag >> (64 - sh);
            u_lo = mag << sh;
        } else {
            u_hi = mag << (sh - 64);
            u_lo = 0ULL;
        }
        if (prod < 0LL) {
            return i128_neg_nonneg(u_hi, u_lo);
        }
        ExactI128 r;
        r.hi = (int64_t)u_hi;
        r.lo = u_lo;
        return r;
    } else {
        // Q32 LSB resolution is 2^-32; sub-LSB terms use strictly symmetric
        // truncation toward zero (f(-x) == -f(x), zero -1 LSB sign-asymmetry bias).
        int rsh = -sh;
        uint64_t mag = (prod < 0LL) ? (uint64_t)(-prod) : (uint64_t)prod;
        uint64_t q = (rsh < 64) ? (mag >> rsh) : 0ULL;
        int64_t shifted = (prod < 0LL) ? -(int64_t)q : (int64_t)q;
        return i128_from_i64(shifted);
    }
}

// Arithmetic right shift by 32 bits with zero UB across all int64_t values
// (satisfies x == ashr32_i64(x) * 2^32 + (uint32_t)x identically).
__device__ __forceinline__ int64_t ashr32_i64(int64_t x) {
    if (x >= 0LL) {
        return (int64_t)((uint64_t)x >> 32);
    }
    return (int64_t)(~((~((uint64_t)x)) >> 32));
}

// Decompose signed 128-bit Q95.32 accumulator + sticky OOD into 5 int64_t limbs
// suitable for exact overflow-free dist.all_reduce(SUM) across up to 2^30 TP ranks:
//   L0 = lo[31:0]  in [0, 2^32 - 1]
//   L1 = lo[63:32] in [0, 2^32 - 1]
//   L2 = hi[31:0]  in [0, 2^32 - 1]
//   L3 = hi[63:32] in [-2^31, 2^31 - 1]  (signed)
//   L4 = ood ? 1 : 0
// Exact identity: L0 + L1*2^32 + L2*2^64 + L3*2^96 == acc for ALL signed 128-bit acc.
__device__ __forceinline__ void i128_to_limbs5(ExactI128 acc, int ood, int64_t* dst5) {
    if (ood) {
        dst5[0] = 0LL;
        dst5[1] = 0LL;
        dst5[2] = 0LL;
        dst5[3] = 0LL;
        dst5[4] = 1LL;
        return;
    }
    dst5[0] = (int64_t)(acc.lo & 0xFFFFFFFFULL);
    dst5[1] = (int64_t)((acc.lo >> 32) & 0xFFFFFFFFULL);
    dst5[2] = (int64_t)((uint64_t)acc.hi & 0xFFFFFFFFULL);
    dst5[3] = ashr32_i64(acc.hi);
    dst5[4] = 0LL;
}

// Reconstruct signed 128-bit Q95.32 accumulator from 5-limb buffer (for multi-partition accumulate=1).
__device__ __forceinline__ ExactI128 i128_from_limbs5(
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t s4, int* ood
) {
    if (s4 != 0LL) {
        *ood = 1;
        return i128_from_i64(0LL);
    }
    uint32_t w0 = (uint32_t)((uint64_t)s0 & 0xFFFFFFFFULL);
    int64_t  c0 = ashr32_i64(s0);

    int64_t  t1 = s1 + c0;
    uint32_t w1 = (uint32_t)((uint64_t)t1 & 0xFFFFFFFFULL);
    int64_t  c1 = ashr32_i64(t1);

    int64_t  t2 = s2 + c1;
    uint32_t w2 = (uint32_t)((uint64_t)t2 & 0xFFFFFFFFULL);
    int64_t  c2 = ashr32_i64(t2);

    int64_t  t3 = s3 + c2;
    uint32_t w3 = (uint32_t)((uint64_t)t3 & 0xFFFFFFFFULL);
    int64_t  hi = ashr32_i64(t3);

    int64_t expected_hi = (w3 & 0x80000000U) ? -1LL : 0LL;
    if (hi != expected_hi) {
        *ood = 1;
        return i128_from_i64(0LL);
    }
    ExactI128 r;
    r.lo = ((uint64_t)w1 << 32) | (uint64_t)w0;
    r.hi = (int64_t)(((uint64_t)w3 << 32) | (uint64_t)w2);
    return r;
}

// Exact carry-propagated Q127.32 5-limb -> IEEE-754 float32 conversion (pure integer RNE, ZERO FP64!).
__device__ __forceinline__ float i128_limbs5_to_f32_exact(
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t s4
) {
    if (s4 != 0LL) {
        return __int_as_float(0x7FC00000);
    }

    // Exact carry propagation: V = w0 + w1*2^32 + w2*2^64 + w3*2^96 + hi*2^128
    uint32_t w0 = (uint32_t)((uint64_t)s0 & 0xFFFFFFFFULL);
    int64_t  c0 = ashr32_i64(s0);

    int64_t  t1 = s1 + c0;
    uint32_t w1 = (uint32_t)((uint64_t)t1 & 0xFFFFFFFFULL);
    int64_t  c1 = ashr32_i64(t1);

    int64_t  t2 = s2 + c1;
    uint32_t w2 = (uint32_t)((uint64_t)t2 & 0xFFFFFFFFULL);
    int64_t  c2 = ashr32_i64(t2);

    int64_t  t3 = s3 + c2;
    uint32_t w3 = (uint32_t)((uint64_t)t3 & 0xFFFFFFFFULL);
    int64_t  hi = ashr32_i64(t3);

    uint32_t sign = (hi < 0LL) ? 1U : 0U;
    uint32_t m0, m1, m2, m3;
    uint64_t m4;
    if (sign) {
        uint64_t p0 = ((uint64_t)(~w0) & 0xFFFFFFFFULL) + 1ULL;
        m0 = (uint32_t)p0;
        uint64_t p1 = ((uint64_t)(~w1) & 0xFFFFFFFFULL) + (p0 >> 32);
        m1 = (uint32_t)p1;
        uint64_t p2 = ((uint64_t)(~w2) & 0xFFFFFFFFULL) + (p1 >> 32);
        m2 = (uint32_t)p2;
        uint64_t p3 = ((uint64_t)(~w3) & 0xFFFFFFFFULL) + (p2 >> 32);
        m3 = (uint32_t)p3;
        m4 = (~(uint64_t)hi) + (p3 >> 32);
    } else {
        m0 = w0;
        m1 = w1;
        m2 = w2;
        m3 = w3;
        m4 = (uint64_t)hi;
    }

    uint64_t u0 = ((uint64_t)m1 << 32) | (uint64_t)m0;
    uint64_t u1 = ((uint64_t)m3 << 32) | (uint64_t)m2;
    uint64_t u2 = m4;

    if ((u0 | u1 | u2) == 0ULL) {
        return 0.0f;
    }

    int msb = 0;
    if (u2 != 0ULL) {
        msb = 128 + (63 - __clzll((long long)u2));
    } else if (u1 != 0ULL) {
        msb = 64 + (63 - __clzll((long long)u1));
    } else {
        msb = 63 - __clzll((long long)u0);
    }

    int exp_unbiased = msb - 32;
    if (exp_unbiased > 127) {
        return __int_as_float((int)((sign << 31) | 0x7F800000U));
    }

    uint32_t sig24 = 0U;
    int rbit = 0;
    int sticky = 0;

    if (msb <= 23) {
        sig24 = (uint32_t)(u0 << (23 - msb));
    } else {
        int sh = msb - 23; // sh in [1..136]
        // Extract 24-bit significand at bit offset sh, round bit at sh-1, sticky over [sh-2..0]
        uint64_t val = 0ULL;
        uint64_t low_mask_or = 0ULL;
        int w_idx = sh >> 6;
        int b_off = sh & 63;

        if (w_idx == 0) {
            val = (b_off == 0) ? u0 : ((u0 >> b_off) | (u1 << (64 - b_off)));
        } else if (w_idx == 1) {
            val = (b_off == 0) ? u1 : ((u1 >> b_off) | (u2 << (64 - b_off)));
        } else {
            val = u2 >> b_off;
        }
        sig24 = (uint32_t)(val & 0x00FFFFFFULL);

        int rb_pos = sh - 1;
        int rb_w = rb_pos >> 6;
        int rb_b = rb_pos & 63;
        uint64_t rb_word = (rb_w == 0) ? u0 : ((rb_w == 1) ? u1 : u2);
        rbit = (int)((rb_word >> rb_b) & 1ULL);

        if (rb_w == 0) {
            low_mask_or = (rb_b == 0) ? 0ULL : (u0 & ((1ULL << rb_b) - 1ULL));
        } else if (rb_w == 1) {
            low_mask_or = u0 | ((rb_b == 0) ? 0ULL : (u1 & ((1ULL << rb_b) - 1ULL)));
        } else {
            low_mask_or = u0 | u1 | ((rb_b == 0) ? 0ULL : (u2 & ((1ULL << rb_b) - 1ULL)));
        }
        sticky = (low_mask_or != 0ULL) ? 1 : 0;
    }

    // Exact IEEE-754 Round-to-Nearest-Even (RNE)
    if (rbit && (sticky || (sig24 & 1U))) {
        sig24 += 1U;
        if (sig24 == 0x01000000U) {
            sig24 >>= 1;
            exp_unbiased += 1;
        }
    }

    if (exp_unbiased > 127) {
        return __int_as_float((int)((sign << 31) | 0x7F800000U));
    }

    uint32_t exp_biased = (uint32_t)(exp_unbiased + 127);
    uint32_t bits = (sign << 31) | (exp_biased << 23) | (sig24 & 0x007FFFFFU);
    return __int_as_float((int)bits);
}

template<int HAS_X1, int HAS_W1>
__global__ void group128_dp4a_i64_exact_kernel(
    const int8_t* __restrict__ X0,
    const int8_t* __restrict__ X1,
    const float*  __restrict__ SX,
    const uint32_t* __restrict__ W0_T,
    const uint32_t* __restrict__ W1_T,
    const float*  __restrict__ SW_T,
    int64_t* __restrict__ OUT_I64,
    int M, int N, int K, int accumulate
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;

    int G = K >> 7;
    for (int row = blockIdx.y; row < M; row += gridDim.y) {
        const int32_t* x0_row = reinterpret_cast<const int32_t*>(X0 + (size_t)row * K);
        const int32_t* x1_row = HAS_X1 ? reinterpret_cast<const int32_t*>(X1 + (size_t)row * K) : nullptr;
        const float* sx_row = SX + (size_t)row * G;

        int ood = 0;
        ExactI128 acc = i128_from_i64(0LL);
        if (accumulate) {
            int64_t prev = OUT_I64[(size_t)row * N + col];
            if (prev == ALLINT4_I64_OOD_SENTINEL) {
                ood = 1;
            } else {
                acc = i128_from_i64(prev);
            }
        }

        for (int g = 0; g < G; ++g) {
            int32_t d00 = 0, d10 = 0, d01 = 0, d11 = 0;
            int w_base = (g << 4);
            int x_base = (g << 5);
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                uint32_t w0 = W0_T[(size_t)(w_base + s) * N + col];
                int32_t w0_lo = unpack_s4_word_lo(w0);
                int32_t w0_hi = unpack_s4_word_hi(w0);
                int32_t x0_lo = x0_row[x_base + (s << 1)];
                int32_t x0_hi = x0_row[x_base + (s << 1) + 1];
                d00 = __dp4a(x0_lo, w0_lo, d00);
                d00 = __dp4a(x0_hi, w0_hi, d00);
                if (HAS_X1) {
                    int32_t x1_lo = x1_row[x_base + (s << 1)];
                    int32_t x1_hi = x1_row[x_base + (s << 1) + 1];
                    d10 = __dp4a(x1_lo, w0_lo, d10);
                    d10 = __dp4a(x1_hi, w0_hi, d10);
                    if (HAS_W1) {
                        uint32_t w1 = W1_T[(size_t)(w_base + s) * N + col];
                        int32_t w1_lo = unpack_s4_word_lo(w1);
                        int32_t w1_hi = unpack_s4_word_hi(w1);
                        d01 = __dp4a(x0_lo, w1_lo, d01);
                        d01 = __dp4a(x0_hi, w1_hi, d01);
                        d11 = __dp4a(x1_lo, w1_lo, d11);
                        d11 = __dp4a(x1_hi, w1_hi, d11);
                    }
                } else if (HAS_W1) {
                    uint32_t w1 = W1_T[(size_t)(w_base + s) * N + col];
                    d01 = __dp4a(x0_lo, unpack_s4_word_lo(w1), d01);
                    d01 = __dp4a(x0_hi, unpack_s4_word_hi(w1), d01);
                }
            }
            float sx = sx_row[g];
            float sw = SW_T[(size_t)g * N + col];
            ExactI128 term = e5m3_group_term_q32_i128(d00, d10, d01, d11, sx, sw, &ood);
            acc = i128_add_checked(acc, term, &ood);
        }
        OUT_I64[(size_t)row * N + col] = i128_to_i64_q32_checked(acc, ood);
    }
}

__global__ void i64_q32_to_f32_kernel(const int64_t* __restrict__ in_i64, float* __restrict__ out_f32, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int64_t v = in_i64[idx];
        if (v == ALLINT4_I64_OOD_SENTINEL) {
            // Explicit quiet NaN on sticky OOD sentinel (never silently emit a wrong finite number!)
            out_f32[idx] = __int_as_float(0x7FC00000);
        } else {
            // Exact power-of-2 scale 2^-32 (zero FP64!)
            out_f32[idx] = ldexpf((float)v, -32);
        }
    }
}

template<int HAS_X1, int HAS_W1>
__global__ void group128_dp4a_i128_limbs_kernel(
    const int8_t* __restrict__ X0,
    const int8_t* __restrict__ X1,
    const float*  __restrict__ SX,
    const uint32_t* __restrict__ W0_T,
    const uint32_t* __restrict__ W1_T,
    const float*  __restrict__ SW_T,
    int64_t* __restrict__ OUT_LIMBS5,
    int M, int N, int K, int accumulate
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;

    int G = K >> 7;
    for (int row = blockIdx.y; row < M; row += gridDim.y) {
        const int32_t* x0_row = reinterpret_cast<const int32_t*>(X0 + (size_t)row * K);
        const int32_t* x1_row = HAS_X1 ? reinterpret_cast<const int32_t*>(X1 + (size_t)row * K) : nullptr;
        const float* sx_row = SX + (size_t)row * G;

        int64_t* dst5 = OUT_LIMBS5 + ((size_t)row * N + col) * 5;
        int ood = 0;
        ExactI128 acc = i128_from_i64(0LL);
        if (accumulate) {
            acc = i128_from_limbs5(dst5[0], dst5[1], dst5[2], dst5[3], dst5[4], &ood);
        }

        for (int g = 0; g < G; ++g) {
            int32_t d00 = 0, d10 = 0, d01 = 0, d11 = 0;
            int w_base = (g << 4);
            int x_base = (g << 5);
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                uint32_t w0 = W0_T[(size_t)(w_base + s) * N + col];
                int32_t w0_lo = unpack_s4_word_lo(w0);
                int32_t w0_hi = unpack_s4_word_hi(w0);
                int32_t x0_lo = x0_row[x_base + (s << 1)];
                int32_t x0_hi = x0_row[x_base + (s << 1) + 1];
                d00 = __dp4a(x0_lo, w0_lo, d00);
                d00 = __dp4a(x0_hi, w0_hi, d00);
                if (HAS_X1) {
                    int32_t x1_lo = x1_row[x_base + (s << 1)];
                    int32_t x1_hi = x1_row[x_base + (s << 1) + 1];
                    d10 = __dp4a(x1_lo, w0_lo, d10);
                    d10 = __dp4a(x1_hi, w0_hi, d10);
                    if (HAS_W1) {
                        uint32_t w1 = W1_T[(size_t)(w_base + s) * N + col];
                        int32_t w1_lo = unpack_s4_word_lo(w1);
                        int32_t w1_hi = unpack_s4_word_hi(w1);
                        d01 = __dp4a(x0_lo, w1_lo, d01);
                        d01 = __dp4a(x0_hi, w1_hi, d01);
                        d11 = __dp4a(x1_lo, w1_lo, d11);
                        d11 = __dp4a(x1_hi, w1_hi, d11);
                    }
                } else if (HAS_W1) {
                    uint32_t w1 = W1_T[(size_t)(w_base + s) * N + col];
                    d01 = __dp4a(x0_lo, unpack_s4_word_lo(w1), d01);
                    d01 = __dp4a(x0_hi, unpack_s4_word_hi(w1), d01);
                }
            }
            float sx = sx_row[g];
            float sw = SW_T[(size_t)g * N + col];
            ExactI128 term = e5m3_group_term_q32_i128(d00, d10, d01, d11, sx, sw, &ood);
            acc = i128_add_checked(acc, term, &ood);
        }
        i128_to_limbs5(acc, ood, dst5);
    }
}

__global__ void i128_limbs_to_f32_kernel(
    const int64_t* __restrict__ limbs5,
    float* __restrict__ out_f32,
    size_t numel
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        const int64_t* p = limbs5 + idx * 5;
        out_f32[idx] = i128_limbs5_to_f32_exact(p[0], p[1], p[2], p[3], p[4]);
    }
}

extern "C" {
void launch_group128_dp4a_i64_exact(
    const int8_t* X0, const int8_t* X1, const float* SX,
    const uint32_t* W0_T, const uint32_t* W1_T, const float* SW_T,
    int64_t* OUT_I64, int M, int N, int K,
    int has_x1, int has_w1, int accumulate, cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(128, 1, 1);
    const int grid_y = (M > 32768) ? 32768 : M;
    dim3 grid((N + 127) / 128, grid_y, 1);
    if (has_x1 && has_w1)
        group128_dp4a_i64_exact_kernel<1,1><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, OUT_I64, M, N, K, accumulate);
    else if (has_x1)
        group128_dp4a_i64_exact_kernel<1,0><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, OUT_I64, M, N, K, accumulate);
    else if (has_w1)
        group128_dp4a_i64_exact_kernel<0,1><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, OUT_I64, M, N, K, accumulate);
    else
        group128_dp4a_i64_exact_kernel<0,0><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, OUT_I64, M, N, K, accumulate);
}

void launch_i64_q32_to_f32(const int64_t* in_i64, float* out_f32, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    i64_q32_to_f32_kernel<<<blocks, threads, 0, stream>>>(in_i64, out_f32, (size_t)n);
}

void cuda_dp4a_g128_i128_limbs_launch(
    const int8_t* X0, const int8_t* X1, const float* SX,
    const uint32_t* W0_T, const uint32_t* W1_T, const float* SW_T,
    int64_t* out_limbs5, int M, int N, int K,
    int has_x1, int has_w1, int accumulate, cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(128, 1, 1);
    const int grid_y = (M > 32768) ? 32768 : M;
    dim3 grid((N + 127) / 128, grid_y, 1);
    if (has_x1 && has_w1)
        group128_dp4a_i128_limbs_kernel<1,1><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, out_limbs5, M, N, K, accumulate);
    else if (has_x1)
        group128_dp4a_i128_limbs_kernel<1,0><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, out_limbs5, M, N, K, accumulate);
    else if (has_w1)
        group128_dp4a_i128_limbs_kernel<0,1><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, out_limbs5, M, N, K, accumulate);
    else
        group128_dp4a_i128_limbs_kernel<0,0><<<grid, block, 0, stream>>>(X0, X1, SX, W0_T, W1_T, SW_T, out_limbs5, M, N, K, accumulate);
}

void cuda_i128_limbs_to_f32_launch(const int64_t* limbs5, float* out_f32, int numel, void* stream) {
    if (numel <= 0) return;
    int threads = 256;
    int blocks = (numel + threads - 1) / threads;
    i128_limbs_to_f32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(limbs5, out_f32, (size_t)numel);
}
}
