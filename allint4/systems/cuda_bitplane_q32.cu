#include <cuda_runtime.h>
#include <limits.h>
#include <stdint.h>

// ============================================================================
// BitPlane-OS v2: Gap-Free Bijective Radix-16 Progressive INT4 GEMM Kernel
//
// Bijective Two's-Complement 12-bit Radix-16 Representation (ZERO residual clipping!):
//   Weights (3 planes, 4,096 exact uniform levels on [-8, 8 - 2^-8]):
//     Q_w in [-2048, +2047] = (w0 << 8) + (w1 << 4) + w2
//     where w0 in [-8, +7] (signed 4-bit), w1 in [0, 15] (unsigned), w2 in [0, 15] (unsigned).
//     Unbiased midpoint reconstruction by tier:
//       Tier 1 (P0 only):   w_hat = sw * (w0 + 1/2)
//       Tier 2 (P0 + P1):   w_hat = sw * (w0 + w1/16 + 1/32)
//       Tier 3 (P0+P1+P2):  w_hat = sw * (w0 + w1/16 + w2/256)
//   Activations (1 or 2 planes, gap-free):
//     x_hat = sx * (x0 + 1/2)             [HAS_X1 = 0, x0 in [-8, +7]]
//     x_hat = sx * (x0 + x1/16)           [HAS_X1 = 1, x0 in [-8, +7], x1 in [0, 15]]
//
// Exact Integer Polynomial Expansion (scaled by 2^12 = 4096):
//   Let X_j = (x0_j << 4) + x1_j  (or (x0_j << 4) + 8 if HAS_X1==0)  in [-128, +127]
//   Let W_j = (w0_j << 8) + (w1_j << 4) + w2_j (tier-midpoint adjusted) in [-2048, +2047]
//   D_g = sum_{j=0}^{127} X_j * W_j:
//     |D_g| <= 128 * 128 * 2048 = 33,554,432 = 2^25 < 2^31 (exact signed int32!)
//   E5M3-Ceil dyadic scales:
//     sx = mx * 2^(ex - 3), sw = mw * 2^(ew - 3), mx, mw in [8..15]
//     value = (D_g * mx * mw) * 2^(ex + ew - 18)
//     Q32   = value * 2^32 = (D_g * mx * mw) * 2^(ex + ew + 14)
//
// Cumulative Overflow Safety (closes P0.2 completely!):
//   - Checks BOTH per-group shift overflow (__clzll) AND running int64 accumulation
//     overflow on EVERY `acc_i64 += term` addition!
// ============================================================================

__device__ __forceinline__ int32_t unpack_s4_lo(uint32_t w) {
    int32_t r = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t nib = (int32_t)((w >> (i * 4)) & 0xFU);
        int32_t s = (nib & 8) ? (nib - 16) : nib;
        r |= ((s & 0xFF) << (i * 8));
    }
    return r;
}

__device__ __forceinline__ int32_t unpack_s4_hi(uint32_t w) {
    int32_t r = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t nib = (int32_t)((w >> ((i + 4) * 4)) & 0xFU);
        int32_t s = (nib & 8) ? (nib - 16) : nib;
        r |= ((s & 0xFF) << (i * 8));
    }
    return r;
}

__device__ __forceinline__ int32_t unpack_u4_lo(uint32_t w) {
    int32_t r = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t nib = (int32_t)((w >> (i * 4)) & 0xFU);
        r |= ((nib & 0xFF) << (i * 8));
    }
    return r;
}

__device__ __forceinline__ int32_t unpack_u4_hi(uint32_t w) {
    int32_t r = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t nib = (int32_t)((w >> ((i + 4) * 4)) & 0xFU);
        r |= ((nib & 0xFF) << (i * 8));
    }
    return r;
}

__device__ __forceinline__ int64_t group_term_q32(
    int32_t d_comb, float sx, float sw, uint32_t* overflow_flag
) {
    if (d_comb == 0) return 0LL;
    uint32_t ux = __float_as_uint(sx);
    uint32_t uw = __float_as_uint(sw);
    uint32_t ax = ux & 0x7FFFFFFFU;
    uint32_t aw = uw & 0x7FFFFFFFU;
    if (ax == 0U || aw == 0U) return 0LL;
    if (ax >= 0x7F800000U || aw >= 0x7F800000U) {
        if (overflow_flag) atomicAdd(overflow_flag, 1U);
        return 0LL;
    }
    int ex = (int)((ax >> 23) & 0xFFU) - 127;
    int ew = (int)((aw >> 23) & 0xFFU) - 127;
    int mx = 8 | (int)((ax >> 20) & 0x7U);
    int mw = 8 | (int)((aw >> 20) & 0x7U);
    int64_t prod = (int64_t)d_comb * (int64_t)(mx * mw);
    if ((ux ^ uw) & 0x80000000U) prod = -prod;
    int sh = ex + ew + 14;
    if (sh >= 0) {
        uint64_t mag = (prod < 0) ? (uint64_t)(-prod) : (uint64_t)prod;
        int max_safe_sh = __clzll(mag) - 1;
        if (sh <= max_safe_sh) {
            uint64_t shifted = mag << sh;
            return (prod < 0) ? -(int64_t)shifted : (int64_t)shifted;
        }
        if (overflow_flag) atomicAdd(overflow_flag, 1U);
        return (prod < 0) ? (LLONG_MIN + 1LL) : LLONG_MAX;
    } else {
        int rsh = -sh;
        if (rsh >= 63) return 0LL;
        // Group-local symmetric truncation toward zero (deterministic, |err| < 2^-32 per group)
        uint64_t mag = (prod < 0) ? (uint64_t)(-prod) : (uint64_t)prod;
        uint64_t q = mag >> rsh;
        return (prod < 0) ? -(int64_t)q : (int64_t)q;
    }
}

__device__ __forceinline__ int64_t checked_add_i64(int64_t acc, int64_t term, uint32_t* overflow_flag) {
    if ((term > 0LL && acc > LLONG_MAX - term) || (term < 0LL && acc < LLONG_MIN - term)) {
        if (overflow_flag) atomicAdd(overflow_flag, 1U);
        return (term > 0LL) ? LLONG_MAX : LLONG_MIN;
    }
    return acc + term;
}

template<int HAS_X1, int W_TIER, int AUDIT_I64>
__global__ void bitplane_g128_gemm_kernel(
    const int8_t*   __restrict__ X0,
    const int8_t*   __restrict__ X1,
    const float*    __restrict__ SX,
    const uint32_t* __restrict__ W0_T,
    const uint32_t* __restrict__ W1_T,
    const uint32_t* __restrict__ W2_T,
    const float*    __restrict__ SW_T,
    int64_t*        __restrict__ OUT_I64,
    float*          __restrict__ OUT_F32,
    uint32_t*       __restrict__ OVERFLOW_CNT,
    int M, int N, int K, int accumulate
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;

    int G = K >> 7;
    const int32_t ONES4 = 0x01010101;

    for (int row = blockIdx.y; row < M; row += gridDim.y) {
        const int32_t* x0_row = reinterpret_cast<const int32_t*>(X0 + (size_t)row * K);
        const int32_t* x1_row = HAS_X1 ? reinterpret_cast<const int32_t*>(X1 + (size_t)row * K) : nullptr;
        const float* sx_row = SX + (size_t)row * G;

        int64_t acc_i64 = (AUDIT_I64 && accumulate) ? OUT_I64[(size_t)row * N + col] : 0LL;
        float   acc_f32 = (!AUDIT_I64 && accumulate) ? OUT_F32[(size_t)row * N + col] : 0.0f;

        for (int g = 0; g < G; ++g) {
            int32_t d00 = 0, d10 = 0, d01 = 0, d11 = 0, d02 = 0, d12 = 0;
            int32_t sx0_sum = 0, sx1_sum = 0;
            int32_t sw0_sum = 0, sw1_sum = 0, sw2_sum = 0;
            int w_base = (g << 4);
            int x_base = (g << 5);
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                int32_t x0_lo = x0_row[x_base + (s << 1)];
                int32_t x0_hi = x0_row[x_base + (s << 1) + 1];
                int32_t x1_lo = 0, x1_hi = 0;
                if (W_TIER < 3) {
                    sx0_sum = __dp4a(x0_lo, ONES4, sx0_sum);
                    sx0_sum = __dp4a(x0_hi, ONES4, sx0_sum);
                }
                if (HAS_X1) {
                    x1_lo = x1_row[x_base + (s << 1)];
                    x1_hi = x1_row[x_base + (s << 1) + 1];
                    if (W_TIER < 3) {
                        sx1_sum = __dp4a(x1_lo, ONES4, sx1_sum);
                        sx1_sum = __dp4a(x1_hi, ONES4, sx1_sum);
                    }
                }

                uint32_t w0 = W0_T[(size_t)(w_base + s) * N + col];
                int32_t w0_lo = unpack_s4_lo(w0);
                int32_t w0_hi = unpack_s4_hi(w0);
                d00 = __dp4a(x0_lo, w0_lo, d00);
                d00 = __dp4a(x0_hi, w0_hi, d00);
                if (!HAS_X1) {
                    sw0_sum = __dp4a(w0_lo, ONES4, sw0_sum);
                    sw0_sum = __dp4a(w0_hi, ONES4, sw0_sum);
                } else {
                    d10 = __dp4a(x1_lo, w0_lo, d10);
                    d10 = __dp4a(x1_hi, w0_hi, d10);
                }

                if (W_TIER >= 2) {
                    uint32_t w1 = W1_T[(size_t)(w_base + s) * N + col];
                    int32_t w1_lo = unpack_u4_lo(w1);
                    int32_t w1_hi = unpack_u4_hi(w1);
                    d01 = __dp4a(x0_lo, w1_lo, d01);
                    d01 = __dp4a(x0_hi, w1_hi, d01);
                    if (!HAS_X1) {
                        sw1_sum = __dp4a(w1_lo, ONES4, sw1_sum);
                        sw1_sum = __dp4a(w1_hi, ONES4, sw1_sum);
                    } else {
                        d11 = __dp4a(x1_lo, w1_lo, d11);
                        d11 = __dp4a(x1_hi, w1_hi, d11);
                    }
                }
                if (W_TIER >= 3) {
                    uint32_t w2 = W2_T[(size_t)(w_base + s) * N + col];
                    int32_t w2_lo = unpack_u4_lo(w2);
                    int32_t w2_hi = unpack_u4_hi(w2);
                    d02 = __dp4a(x0_lo, w2_lo, d02);
                    d02 = __dp4a(x0_hi, w2_hi, d02);
                    if (!HAS_X1) {
                        sw2_sum = __dp4a(w2_lo, ONES4, sw2_sum);
                        sw2_sum = __dp4a(w2_hi, ONES4, sw2_sum);
                    } else {
                        d12 = __dp4a(x1_lo, w2_lo, d12);
                        d12 = __dp4a(x1_hi, w2_hi, d12);
                    }
                }
            }

            // Exact integer dot product D_g scaled by 2^12 = 4096 (multiply avoids C++17 signed negative left-shift UB)
            int32_t d_comb = (d00 * 4096) + ((d10 + d01) * 256) + ((d11 + d02) * 16) + d12;
            if (!HAS_X1) {
                d_comb += (sw0_sum * 2048) + (sw1_sum * 128) + (sw2_sum * 8);
            }
            if (W_TIER == 1) {
                d_comb += (sx0_sum * 2048) + (sx1_sum * 128);
                if (!HAS_X1) d_comb += (128 * 8 * 128);
            } else if (W_TIER == 2) {
                d_comb += (sx0_sum * 128) + (sx1_sum * 8);
                if (!HAS_X1) d_comb += (128 * 8 * 8);
            }

            float sx = sx_row[g];
            float sw = SW_T[(size_t)g * N + col];
            if (AUDIT_I64) {
                int64_t term = group_term_q32(d_comb, sx, sw, OVERFLOW_CNT);
                acc_i64 = checked_add_i64(acc_i64, term, OVERFLOW_CNT);
            } else {
                acc_f32 += ((float)d_comb * 0.000244140625f) * (sx * sw);
            }
        }

        if (AUDIT_I64) {
            OUT_I64[(size_t)row * N + col] = acc_i64;
        } else {
            OUT_F32[(size_t)row * N + col] = acc_f32;
        }
    }
}

__global__ void q32_to_f32_kernel(const int64_t* __restrict__ in_i64, float* __restrict__ out_f32, size_t n) {
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        out_f32[idx] = ldexpf((float)in_i64[idx], -32);
    }
}

extern "C" {
void launch_bitplane_g128_gemm(
    const int8_t* X0, const int8_t* X1, const float* SX,
    const uint32_t* W0_T, const uint32_t* W1_T, const uint32_t* W2_T, const float* SW_T,
    int64_t* OUT_I64, float* OUT_F32, uint32_t* OVERFLOW_CNT,
    int M, int N, int K, int has_x1, int w_tier, int audit_i64, int accumulate, cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    dim3 block(128, 1, 1);
    int gy = M < 32768 ? M : 32768;
    dim3 grid((N + 127) / 128, gy, 1);
    #define DISPATCH_TIER(HX, WT, AU) \
        bitplane_g128_gemm_kernel<HX, WT, AU><<<grid, block, 0, stream>>>( \
            X0, X1, SX, W0_T, W1_T, W2_T, SW_T, OUT_I64, OUT_F32, OVERFLOW_CNT, M, N, K, accumulate)

    if (audit_i64) {
        if (has_x1) {
            if (w_tier == 1) DISPATCH_TIER(1, 1, 1);
            else if (w_tier == 2) DISPATCH_TIER(1, 2, 1);
            else DISPATCH_TIER(1, 3, 1);
        } else {
            if (w_tier == 1) DISPATCH_TIER(0, 1, 1);
            else if (w_tier == 2) DISPATCH_TIER(0, 2, 1);
            else DISPATCH_TIER(0, 3, 1);
        }
    } else {
        if (has_x1) {
            if (w_tier == 1) DISPATCH_TIER(1, 1, 0);
            else if (w_tier == 2) DISPATCH_TIER(1, 2, 0);
            else DISPATCH_TIER(1, 3, 0);
        } else {
            if (w_tier == 1) DISPATCH_TIER(0, 1, 0);
            else if (w_tier == 2) DISPATCH_TIER(0, 2, 0);
            else DISPATCH_TIER(0, 3, 0);
        }
    }
    #undef DISPATCH_TIER
}

void launch_q32_to_f32(const int64_t* in_i64, float* out_f32, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    int threads = 256;
    int64_t blocks64 = (n + threads - 1) / threads;
    int blocks = (blocks64 > 65535LL) ? 65535 : (int)blocks64;
    q32_to_f32_kernel<<<blocks, threads, 0, stream>>>(in_i64, out_f32, (size_t)n);
}
}
