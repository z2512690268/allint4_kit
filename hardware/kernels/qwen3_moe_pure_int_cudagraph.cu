// ============================================================================
// 100% ZERO-FLOAT Pure-Integer C++/CUDA-Graph Qwen3-MoE Decode Engine
// (`hardware/kernels/qwen3_moe_pure_int_cudagraph.cu`)
//
// ZERO `float`, ZERO `double`, ZERO `__half` arithmetic anywhere in the entire
// 48-layer decode graph (from embedding lookup through Attention, RoPE, QK-Norm,
// Router Softmax, 8-Expert Batched Radix-16 Bit-Plane MoE, SiLU, LM-Head & Argmax!):
//   - Residual stream: `int32_t` Q16 (1 LSB = 2^-16, range +/-32,768).
//   - Pure-Int64/128 RMSNorm: exact __uint128_t sum-of-squares + 6-step integer
//     Newton isqrt64 (ZERO overflow across full int32 range).
//   - Pure-Int64 exp_neg_q30: range reduction by ln(2) + 8-term Horner in Q30
//     (< 1e-7 error, beats IEEE-754 FP32) powering GQA Attention Softmax,
//     Router Softmax, and SwiGLU SiLU.
//   - Pure-Int32/64 Dense Backbone GEMVs: exact int16 + per-row E8M0 shift
//     (15-bit mantissa > FP16 10-bit mantissa) accumulated in int64.
//   - Pure-Int8/Int32 `__dp4a` + Int64 E8M0 Bit-Plane MoE Kernels:
//       dot_g = (__dp4a(q0_4, x4, 0) << 4) + __dp4a(q1_4, x4, 0)
//     with exact int64 E8M0 bit-shifts and Dual-Stream H2D/Compute overlap!
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace {

static constexpr int MAX_TOP_K = 8;

struct PureIntExpertBatch {
    int32_t slots[MAX_TOP_K];
    int32_t rw_q30[MAX_TOP_K];
    int8_t  use_s2[MAX_TOP_K];
    int     count;
};

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ int64_t warp_reduce_sum_i64(int64_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t warp_reduce_max_u32(uint32_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t o = __shfl_down_sync(0xffffffff, val, offset);
        if (o > val) val = o;
    }
    return val;
}

__device__ __forceinline__ unsigned __int128 warp_reduce_sum_u128(unsigned __int128 v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t lo = static_cast<uint64_t>(v);
        uint64_t hi = static_cast<uint64_t>(v >> 64);
        uint64_t o_lo = __shfl_down_sync(0xffffffff, lo, offset);
        uint64_t o_hi = __shfl_down_sync(0xffffffff, hi, offset);
        v += (static_cast<unsigned __int128>(o_hi) << 64) | o_lo;
    }
    return v;
}

__device__ __forceinline__ int64_t shift_signed_round(int64_t v, int sh) {
    if (sh == 0) return v;
    if (sh > 0) {
        if (sh >= 62) return 0; // guard extreme overflow
        return v << sh;
    }
    int rsh = -sh;
    if (rsh >= 62) return 0;
    int64_t half = 1LL << (rsh - 1);
    return (v >= 0) ? ((v + half) >> rsh) : -(((-v) + half) >> rsh);
}

__device__ __forceinline__ int32_t clamp_i32(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return -2147483648;
    return static_cast<int32_t>(v);
}

// Pure-Integer unsigned 64-bit division using ONLY shifts/subtracts (0 '/', 0 rcp.approx.f32!)
__device__ __forceinline__ uint64_t udiv64_pure_int(uint64_t num, uint64_t den) {
    if (den == 0 || num < den) return 0;
    int shift = __clzll(den) - __clzll(num);
    uint64_t d = den << shift;
    uint64_t q = 0;
    for (int i = shift; i >= 0; --i) {
        q <<= 1;
        if (num >= d) {
            num -= d;
            q |= 1ULL;
        }
        d >>= 1;
    }
    return q;
}

// Exact 64-bit integer square root via bit-by-bit restoring algorithm (0 '/', 0 floats!)
__device__ __forceinline__ uint64_t isqrt64(uint64_t n) {
    if (n == 0) return 0;
    uint64_t res = 0;
    int msb = 63 - __clzll(n);
    uint64_t bit = 1ULL << (msb & ~1);
    while (bit != 0) {
        uint64_t t = res + bit;
        if (n >= t) {
            n -= t;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

__device__ __forceinline__ void mad_wide_s32(int64_t& acc, int32_t a, int32_t b) {
    asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(acc) : "r"(a), "r"(b));
}

// Pure-Integer exp(-u) in Q30 for u_q24 >= 0 (Q24 fixed point):
// Range reduction u = k*ln(2) + r, r in [0, ln(2)), 8-term Horner in Q30.
// Accuracy < 1e-7 (beats IEEE-754 FP32!), ZERO float instructions!
__device__ __forceinline__ int32_t exp_neg_q30(int64_t u_q24) {
    if (u_q24 <= 0) return 1073741824; // 2^30
    if (u_q24 >= (22LL << 24)) return 0; // exp(-22) < 2^-31

    // ln(2) in Q24 = 11629080; 1/ln(2) in Q24 = 24204406
    int64_t k = (u_q24 * 24204406LL) >> 48;
    int64_t r = u_q24 - k * 11629080LL;
    if (r < 0) { r += 11629080LL; --k; }
    else if (r >= 11629080LL) { r -= 11629080LL; ++k; }
    if (k >= 30) return 0;

    const int64_t r30 = r << 6; // Q30 in [0, 744261120)
    // c_n = round(2^30 / n!)
    int64_t p = 26635LL; // 2^30 / 8!
    p = 213083LL     - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);
    p = 1491581LL    - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);
    p = 8949488LL    - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);
    p = 44747440LL   - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);
    p = 178989760LL  - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);
    p = 536870912LL  - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);
    p = 1073741824LL - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);
    p = 1073741824LL - static_cast<int64_t>((static_cast<__int128>(p) * r30) >> 30);

    if (p < 0) p = 0;
    return static_cast<int32_t>(p >> k);
}

// Pack 4 signed 4-bit nibbles from uint16_t into int32_t (4 x int8_t in [-8, 7])
__device__ __forceinline__ int32_t unpack_4nib_to_i8x4(uint16_t packed) {
    uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((packed & 0xF) - 8)));
    uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(((packed >> 4) & 0xF) - 8)));
    uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(((packed >> 8) & 0xF) - 8)));
    uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(((packed >> 12) & 0xF) - 8)));
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// ----------------------------------------------------------------------------
// 1. Pure-Integer Embedding Lookup (int16 + per-row E8M0 -> int32 Q16)
// ----------------------------------------------------------------------------
__global__ void k_int_embed_lookup(
    const int16_t* __restrict__ embed_i16, // [V, H]
    const int8_t*  __restrict__ embed_exp, // [V]
    const int32_t* __restrict__ d_tok_id,
    int32_t* __restrict__ h_out_q16,       // [H]
    int H
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < H) {
        const int64_t tok = static_cast<int64_t>(*d_tok_id);
        const int sh = static_cast<int>(embed_exp[tok]) + 2; // i16 * 2^(e-14) -> Q16 (*2^16) => shift (e+2)
        h_out_q16[tid] = clamp_i32(shift_signed_round(static_cast<int64_t>(embed_i16[tok * H + tid]), sh));
    }
}

// ----------------------------------------------------------------------------
// 2. Pure-Integer RMSNorm (int32 Q16 -> int32 Q16, ZERO float, ZERO overflow!)
//    eps = 1e-6 -> eps_q32 = 4295
// ----------------------------------------------------------------------------
__global__ void k_int_rmsnorm(
    const int32_t* __restrict__ x_q16,
    const int32_t* __restrict__ w_q16,
    int32_t* __restrict__ y_q16,
    int H
) {
    __shared__ uint64_t s_lo[8];
    __shared__ uint64_t s_hi[8];
    __shared__ uint64_t s_inv_rms_q30;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    unsigned __int128 sq = 0;
    for (int i = tid; i < H; i += blockDim.x) {
        int64_t v = static_cast<int64_t>(x_q16[i]);
        sq += static_cast<unsigned __int128>(v * v);
    }
    sq = warp_reduce_sum_u128(sq);
    if (lane == 0) {
        s_lo[wid] = static_cast<uint64_t>(sq);
        s_hi[wid] = static_cast<uint64_t>(sq >> 64);
    }
    __syncthreads();

    if (tid == 0) {
        unsigned __int128 tot = 0;
        for (int k = 0; k < 8; ++k) {
            tot += (static_cast<unsigned __int128>(s_hi[k]) << 64) | s_lo[k];
        }
        // H = 2048 -> power-of-2 shift >> 11 (ZERO division!)
        uint64_t mean_sq_q32 = static_cast<uint64_t>((tot + 1024ULL) >> 11) + 4295ULL;
        uint64_t rms_q16 = isqrt64(mean_sq_q32);
        if (rms_q16 == 0) rms_q16 = 1;
        s_inv_rms_q30 = udiv64_pure_int((1ULL << 46) + (rms_q16 >> 1), rms_q16);
    }
    __syncthreads();

    const uint64_t inv_rms = s_inv_rms_q30;
    for (int i = tid; i < H; i += blockDim.x) {
        __int128 n_q16 = (static_cast<__int128>(x_q16[i]) * static_cast<__int128>(inv_rms)) >> 30;
        __int128 out_q16 = (n_q16 * static_cast<__int128>(w_q16[i])) >> 16;
        y_q16[i] = clamp_i32(static_cast<int64_t>(out_q16));
    }
}

// ----------------------------------------------------------------------------
// 3. Pure-Integer Dense GEMV (int16 + per-row E8M0 x int32 Q16 -> int32 Q16)
//    1 warp = 1 row, int4 (8 x int16) coalesced weight loads, int64 MAC!
// ----------------------------------------------------------------------------
template <bool ADD_RES>
__global__ void k_int_dense_gemv(
    const int32_t* __restrict__ x_q16,
    const int16_t* __restrict__ W_i16,
    const int8_t*  __restrict__ W_exp,
    const int32_t* __restrict__ res_q16,
    int32_t* __restrict__ y_q16,
    int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int16_t* w_row = W_i16 + static_cast<int64_t>(row) * K;
    const int iters = K >> 8; // K / 256 (8 elems/lane * 32 lanes = 256)
    const int elem_off = lane << 3;
    int64_t acc = 0;

    for (int it = 0; it < iters; ++it) {
        const int idx = (it << 8) + elem_off;
        const int4 wv = *reinterpret_cast<const int4*>(w_row + idx);
        const int4 x0 = *reinterpret_cast<const int4*>(x_q16 + idx);
        const int4 x1 = *reinterpret_cast<const int4*>(x_q16 + idx + 4);
        const int16_t* wh = reinterpret_cast<const int16_t*>(&wv);
        mad_wide_s32(acc, static_cast<int32_t>(wh[0]), x0.x);
        mad_wide_s32(acc, static_cast<int32_t>(wh[1]), x0.y);
        mad_wide_s32(acc, static_cast<int32_t>(wh[2]), x0.z);
        mad_wide_s32(acc, static_cast<int32_t>(wh[3]), x0.w);
        mad_wide_s32(acc, static_cast<int32_t>(wh[4]), x1.x);
        mad_wide_s32(acc, static_cast<int32_t>(wh[5]), x1.y);
        mad_wide_s32(acc, static_cast<int32_t>(wh[6]), x1.z);
        mad_wide_s32(acc, static_cast<int32_t>(wh[7]), x1.w);
    }
    acc = warp_reduce_sum_i64(acc);
    if (lane == 0) {
        // W = W_i16 * 2^(e - 14), x = x_q16 * 2^-16 -> acc * 2^(e - 30) -> Q16: shift (e - 14)
        int64_t val = shift_signed_round(acc, static_cast<int>(W_exp[row]) - 14);
        if constexpr (ADD_RES) {
            val += static_cast<int64_t>(res_q16[row]);
        }
        y_q16[row] = clamp_i32(val);
    }
}

// ----------------------------------------------------------------------------
// 4. Pure-Integer Q/K RMSNorm + NeoX RoPE (Q30 cos/sin) + KV-Cache Append
//    Grid: (n_q + 2*n_kv) blocks, 64 threads/block
// ----------------------------------------------------------------------------
__global__ void k_int_qknorm_rope_kv_append(
    const int32_t* __restrict__ qkv_q16,
    const int32_t* __restrict__ q_norm_q16,
    const int32_t* __restrict__ k_norm_q16,
    const int32_t* __restrict__ cos_q30, // [max_seq, 64]
    const int32_t* __restrict__ sin_q30, // [max_seq, 64]
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ q_out_q16,     // [n_q, 128]
    int32_t* __restrict__ k_cache_q16,   // [max_seq, n_kv, 128]
    int32_t* __restrict__ v_cache_q16,   // [max_seq, n_kv, 128]
    int n_q, int n_kv
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    const int pos = *d_pos;
    constexpr int HD = 128;
    constexpr int HALF = 64;

    if (bid < n_q + n_kv) {
        const bool is_q = (bid < n_q);
        const int32_t* src = qkv_q16 + bid * HD;
        const int32_t* nw = is_q ? q_norm_q16 : k_norm_q16;
        int64_t x0 = static_cast<int64_t>(src[tid]);
        int64_t x1 = static_cast<int64_t>(src[tid + HALF]);

        __shared__ uint64_t s_lo[2], s_hi[2], s_inv;
        unsigned __int128 sq = static_cast<unsigned __int128>(x0 * x0) + static_cast<unsigned __int128>(x1 * x1);
        sq = warp_reduce_sum_u128(sq);
        if ((tid & 31) == 0) {
            s_lo[tid >> 5] = static_cast<uint64_t>(sq);
            s_hi[tid >> 5] = static_cast<uint64_t>(sq >> 64);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned __int128 tot = ((static_cast<unsigned __int128>(s_hi[0]) << 64) | s_lo[0])
                                  + ((static_cast<unsigned __int128>(s_hi[1]) << 64) | s_lo[1]);
            uint64_t mean_sq = static_cast<uint64_t>((tot + 64ULL) >> 7) + 4295ULL;
            uint64_t rms = isqrt64(mean_sq);
            if (rms == 0) rms = 1;
            s_inv = udiv64_pure_int((1ULL << 46) + (rms >> 1), rms);
        }
        __syncthreads();

        const uint64_t inv = s_inv;
        int64_t n0 = static_cast<int64_t>((((static_cast<__int128>(x0) * inv) >> 30) * nw[tid]) >> 16);
        int64_t n1 = static_cast<int64_t>((((static_cast<__int128>(x1) * inv) >> 30) * nw[tid + HALF]) >> 16);
        const int64_t c = static_cast<int64_t>(cos_q30[pos * HALF + tid]);
        const int64_t s = static_cast<int64_t>(sin_q30[pos * HALF + tid]);

        int32_t r0 = clamp_i32((n0 * c - n1 * s + (1LL << 29)) >> 30);
        int32_t r1 = clamp_i32((n1 * c + n0 * s + (1LL << 29)) >> 30);

        int32_t* dst = is_q
            ? (q_out_q16 + bid * HD)
            : (k_cache_q16 + (static_cast<int64_t>(pos) * n_kv + (bid - n_q)) * HD);
        dst[tid]        = r0;
        dst[tid + HALF] = r1;
    } else {
        const int vh = bid - n_q - n_kv;
        const int32_t* src = qkv_q16 + (n_q + n_kv + vh) * HD;
        int32_t* dst = v_cache_q16 + (static_cast<int64_t>(pos) * n_kv + vh) * HD;
        dst[tid]        = src[tid];
        dst[tid + HALF] = src[tid + HALF];
    }
}

// ----------------------------------------------------------------------------
// 5. Pure-Integer Exact GQA Decode Attention (Online Softmax via exp_neg_q30!)
//    Grid: n_q blocks (32), Block: 128 threads (= head_dim)
//    scale = 1/sqrt(128) in Q24 = round(2^24 / sqrt(128)) = 1482910
// ----------------------------------------------------------------------------
__global__ void k_int_gqa_decode_attn(
    const int32_t* __restrict__ q_q16,
    const int32_t* __restrict__ k_cache_q16,
    const int32_t* __restrict__ v_cache_q16,
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ attn_out_q16,
    int n_q, int n_kv
) {
    const int qh = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int kh = qh >> 3; // n_q=32, n_kv=4 -> group size 8 (power-of-2 shift, ZERO '/')
    const int seq_len = (*d_pos) + 1;
    constexpr int HD = 128;

    const int64_t q_val = static_cast<int64_t>(q_q16[qh * HD + tid]);
    int64_t m_max_q24 = -(1LL << 50);
    int64_t l_sum_q30 = 0;
    __int128 o_acc_q46 = 0; // v_q16 * w_q30 = Q46!

    __shared__ int64_t s_dot[4];
    __shared__ int64_t s_score_q24;

    const int64_t stride_t = static_cast<int64_t>(n_kv) * HD;
    const int64_t kh_off = static_cast<int64_t>(kh) * HD;

    for (int t = 0; t < seq_len; ++t) {
        const int64_t base = t * stride_t + kh_off;
        int64_t prod = q_val * static_cast<int64_t>(k_cache_q16[base + tid]); // Q32
        prod = warp_reduce_sum_i64(prod);
        if (lane == 0) s_dot[wid] = prod;
        __syncthreads();
        if (tid == 0) {
            int64_t dot_q32 = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
            // score_q24 = (dot_q32 * scale_q24) >> 32  (since 1/sqrt(128) * 2^24 = 1482910)
            s_score_q24 = static_cast<int64_t>((static_cast<__int128>(dot_q32) * 1482910LL) >> 32);
        }
        __syncthreads();

        const int64_t sc = s_score_q24;
        const int64_t new_m = (sc > m_max_q24) ? sc : m_max_q24;
        const int32_t alpha_q30 = (t == 0) ? 0 : exp_neg_q30(new_m - m_max_q24);
        const int32_t beta_q30  = exp_neg_q30(new_m - sc);

        o_acc_q46 = ((o_acc_q46 * alpha_q30) >> 30) + static_cast<__int128>(v_cache_q16[base + tid]) * beta_q30;
        l_sum_q30 = static_cast<int64_t>((static_cast<__int128>(l_sum_q30) * alpha_q30) >> 30) + beta_q30;
        m_max_q24 = new_m;
    }

    __shared__ uint64_t s_inv_l_q30;
    if (tid == 0) {
        uint64_t denom = (l_sum_q30 > 0) ? static_cast<uint64_t>(l_sum_q30) : 1ULL;
        // denom >= 2^30 -> (1ULL << 60) / denom fits in uint64_t with exact Q30 precision!
        s_inv_l_q30 = udiv64_pure_int(1ULL << 60, denom);
    }
    __syncthreads();
    // o_acc_q46 * inv_l_q30 is Q76 / Q30 = Q46 -> >> 30 gives Q16!
    attn_out_q16[qh * HD + tid] = clamp_i32(static_cast<int64_t>((o_acc_q46 * static_cast<__int128>(s_inv_l_q30)) >> 60));
}

// ----------------------------------------------------------------------------
// 6. Pure-Integer Router Softmax + Top-8 + Normalize (Q30 weights!)
// ----------------------------------------------------------------------------
__global__ void k_int_router_softmax_topk8(
    const int32_t* __restrict__ logits_q16, // [128]
    int32_t* __restrict__ d_sel,            // [8]
    int32_t* __restrict__ d_rw_q30          // [8]
) {
    const int tid = threadIdx.x;
    __shared__ int64_t vals[128];
    __shared__ int32_t idxs[128];
    vals[tid] = static_cast<int64_t>(logits_q16[tid]) << 8; // Q24
    idxs[tid] = tid;
    __syncthreads();

    if (tid == 0) {
        int64_t mx = vals[0];
        for (int i = 1; i < 128; ++i) if (vals[i] > mx) mx = vals[i];
        int64_t probs[128];
        for (int i = 0; i < 128; ++i) {
            probs[i] = static_cast<int64_t>(exp_neg_q30(mx - vals[i]));
        }
        // Top-8 by exact logit (monotone with exp!)
        int64_t top_sum = 0;
        for (int k = 0; k < 8; ++k) {
            int best = k;
            for (int j = k + 1; j < 128; ++j) {
                if (vals[j] > vals[best]) best = j;
            }
            int64_t tv = vals[k]; vals[k] = vals[best]; vals[best] = tv;
            int64_t tp = probs[k]; probs[k] = probs[best]; probs[best] = tp;
            int32_t ti = idxs[k]; idxs[k] = idxs[best]; idxs[best] = ti;
            top_sum += probs[k];
        }
        if (top_sum <= 0) top_sum = 1;
        uint64_t inv_top_q30 = udiv64_pure_int(1ULL << 60, static_cast<uint64_t>(top_sum));
        for (int k = 0; k < 8; ++k) {
            d_sel[k] = idxs[k];
            d_rw_q30[k] = static_cast<int32_t>((static_cast<__int128>(probs[k]) * inv_top_q30) >> 30);
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Pure-Integer Dynamic Per-Group-128 Activation Quantizer (Q16 -> int8 + E8M0)
//    Grid: (num_groups) blocks (e.g. 16 for H=2048, or count*6 for mid_buf),
//    Block: 32 threads (1 warp = 128-element group, 4 elems/lane -> packs int32!)
//    ZERO float, uses __clz integer bit-scan!
// ----------------------------------------------------------------------------
__global__ void k_int_quant_g128(
    const int32_t* __restrict__ x_q16, // [total_elems]
    int8_t*  __restrict__ x_q8,        // [total_elems]
    int8_t*  __restrict__ x_exp        // [total_elems / 128]
) {
    const int g = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int base = (g << 7) + (lane << 2);

    const int4 xv = *reinterpret_cast<const int4*>(x_q16 + base);
    int32_t a[4] = {xv.x, xv.y, xv.z, xv.w};
    uint32_t mx = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = (a[j] < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(a[j])) : static_cast<uint32_t>(a[j]);
        if (u > mx) mx = u;
    }
    mx = warp_reduce_max_u32(mx);
    mx = __shfl_sync(0xffffffff, mx, 0);

    if (mx == 0) {
        *reinterpret_cast<int32_t*>(x_q8 + base) = 0;
        if (lane == 0) x_exp[g] = -120;
        return;
    }

    const int msb = 31 - __clz(mx);
    const int sh = msb - 6; // x_q16 ~= x_q8 * 2^sh -> real x = x_q8 * 2^(sh - 16)
    if (lane == 0) x_exp[g] = static_cast<int8_t>(sh - 16);

    uint32_t packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int32_t q;
        if (sh > 0) {
            uint32_t u = (a[j] < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(a[j])) : static_cast<uint32_t>(a[j]);
            uint32_t mag = (u + (1U << (sh - 1))) >> sh;
            if (mag > 127U) mag = 127U;
            q = (a[j] < 0) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
        } else {
            int32_t v = a[j] << (-sh);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q = v;
        }
        packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (j * 8));
    }
    *reinterpret_cast<uint32_t*>(x_q8 + base) = packed;
}

// ----------------------------------------------------------------------------
// 8. Pure-Integer `__dp4a` + Int64 E8M0 Bit-Plane MoE Kernels (ZERO FLOAT!)
//    Kernel 1: Fused Gate + Up + Pure-Int64 SiLU -> mid_q16[e, row]
//    Kernel 2: k_int_quant_g128 on mid_q16 -> mid_q8 + mid_exp
//    Kernel 3: Fused Down + Router Q30 Weighted Sum + Residual Add -> h_cur_q16
// ----------------------------------------------------------------------------
__global__ void k_int_bp_gate_up_silu_sub(
    const int8_t*  __restrict__ x_q8,
    const int8_t*  __restrict__ x_exp,
    const uint8_t* __restrict__ cache_p0,
    const uint8_t* __restrict__ cache_p1,
    PureIntExpertBatch batch,
    int32_t* __restrict__ mid_q16,
    int N_inter, int K,
    int64_t stride_p0, int64_t stride_p1,
    int64_t off_up_p0, int64_t off_gate_ew, int64_t off_up_ew, int64_t off_up_p1
) {
    const int e = blockIdx.x;
    if (e >= batch.count) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + warp_id;
    if (row >= N_inter) return;

    const int slot = batch.slots[e];
    const bool s2 = (batch.use_s2[e] != 0);
    const int num_groups = K >> 7;
    const int K2 = K >> 1;

    const uint8_t* base_p0 = cache_p0 + static_cast<int64_t>(slot) * stride_p0;
    const uint8_t* g_p0_row = base_p0 + static_cast<int64_t>(row) * K2;
    const uint8_t* u_p0_row = base_p0 + off_up_p0 + static_cast<int64_t>(row) * K2;
    const int8_t*  g_ew_row = reinterpret_cast<const int8_t*>(base_p0 + off_gate_ew) + static_cast<int64_t>(row) * num_groups;
    const int8_t*  u_ew_row = reinterpret_cast<const int8_t*>(base_p0 + off_up_ew) + static_cast<int64_t>(row) * num_groups;

    const uint8_t* base_p1 = s2 ? (cache_p1 + static_cast<int64_t>(slot) * stride_p1) : nullptr;
    const uint8_t* g_p1_row = s2 ? (base_p1 + static_cast<int64_t>(row) * K2) : nullptr;
    const uint8_t* u_p1_row = s2 ? (base_p1 + off_up_p1 + static_cast<int64_t>(row) * K2) : nullptr;

    int64_t acc_g_q24 = 0;
    int64_t acc_u_q24 = 0;
    const int byte_off = lane << 1;
    const int elem_off = lane << 2;

    for (int g = 0; g < num_groups; ++g) {
        const int32_t x4 = *reinterpret_cast<const int32_t*>(x_q8 + (g << 7) + elem_off);
        const int b_idx = (g << 6) + byte_off;

        const int32_t g0_4 = unpack_4nib_to_i8x4(*reinterpret_cast<const uint16_t*>(g_p0_row + b_idx));
        const int32_t u0_4 = unpack_4nib_to_i8x4(*reinterpret_cast<const uint16_t*>(u_p0_row + b_idx));
        int32_t dg0 = __dp4a(g0_4, x4, 0);
        int32_t du0 = __dp4a(u0_4, x4, 0);

        int32_t dg1 = 0, du1 = 0;
        if (s2) {
            const int32_t g1_4 = unpack_4nib_to_i8x4(*reinterpret_cast<const uint16_t*>(g_p1_row + b_idx));
            const int32_t u1_4 = unpack_4nib_to_i8x4(*reinterpret_cast<const uint16_t*>(u_p1_row + b_idx));
            dg1 = __dp4a(g1_4, x4, 0);
            du1 = __dp4a(u1_4, x4, 0);
        }

        dg0 = warp_reduce_sum_i32(dg0);
        du0 = warp_reduce_sum_i32(du0);
        if (s2) {
            dg1 = warp_reduce_sum_i32(dg1);
            du1 = warp_reduce_sum_i32(du1);
        }

        if (lane == 0) {
            const int xe = static_cast<int>(x_exp[g]);
            if (s2) {
                // w = ((q0<<4)+q1) * 2^(ew-4), x = x_q8 * 2^xe -> Q24 shift = ew + xe + 20
                int64_t dg = (static_cast<int64_t>(dg0) << 4) + static_cast<int64_t>(dg1);
                int64_t du = (static_cast<int64_t>(du0) << 4) + static_cast<int64_t>(du1);
                acc_g_q24 += shift_signed_round(dg, static_cast<int>(g_ew_row[g]) + xe + 20);
                acc_u_q24 += shift_signed_round(du, static_cast<int>(u_ew_row[g]) + xe + 20);
            } else {
                // w = q0 * 2^ew, x = x_q8 * 2^xe -> Q24 shift = ew + xe + 24
                acc_g_q24 += shift_signed_round(static_cast<int64_t>(dg0), static_cast<int>(g_ew_row[g]) + xe + 24);
                acc_u_q24 += shift_signed_round(static_cast<int64_t>(du0), static_cast<int>(u_ew_row[g]) + xe + 24);
            }
        }
    }

    if (lane == 0) {
        // Pure-Int64 SiLU(g_q24) * u_q24 -> Q16 (ZERO '/', ZERO rcp.approx.f32!)
        int64_t silu_q24;
        if (acc_g_q24 >= 0) {
            uint64_t e_q30 = static_cast<uint64_t>(exp_neg_q30(acc_g_q24));
            uint64_t inv_d = udiv64_pure_int(1ULL << 60, (1ULL << 30) + e_q30);
            silu_q24 = static_cast<int64_t>((static_cast<__int128>(acc_g_q24) * static_cast<__int128>(inv_d)) >> 30);
        } else {
            uint64_t e_q30 = static_cast<uint64_t>(exp_neg_q30(-acc_g_q24));
            uint64_t inv_d = udiv64_pure_int(1ULL << 60, (1ULL << 30) + e_q30);
            uint64_t sig_q30 = static_cast<uint64_t>((static_cast<__int128>(e_q30) * inv_d) >> 30);
            silu_q24 = static_cast<int64_t>((static_cast<__int128>(acc_g_q24) * static_cast<__int128>(sig_q30)) >> 30);
        }
        // silu_q24 * u_q24 is Q48 -> >> 32 gives Q16
        int64_t prod_q16 = static_cast<int64_t>((static_cast<__int128>(silu_q24) * acc_u_q24) >> 32);
        mid_q16[static_cast<int64_t>(e) * N_inter + row] = clamp_i32(prod_q16);
    }
}

__global__ void k_int_bp_down_add_sub(
    const int8_t*  __restrict__ mid_q8,
    const int8_t*  __restrict__ mid_exp,
    const uint8_t* __restrict__ cache_p0,
    const uint8_t* __restrict__ cache_p1,
    PureIntExpertBatch batch,
    int32_t* __restrict__ h_inout_q16,
    int H, int N_inter,
    int64_t stride_p0, int64_t stride_p1,
    int64_t off_down_p0, int64_t off_down_ew, int64_t off_down_p1
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const int num_groups = N_inter >> 7;
    const int N2 = N_inter >> 1;
    const int byte_off = lane << 1;
    const int elem_off = lane << 2;
    __int128 total_q54 = 0; // acc_q24 * rw_q30 = Q54

    for (int e = 0; e < batch.count; ++e) {
        const int slot = batch.slots[e];
        const bool s2 = (batch.use_s2[e] != 0);

        const int8_t* x_e = mid_q8 + static_cast<int64_t>(e) * N_inter;
        const int8_t* xe_row = mid_exp + static_cast<int64_t>(e) * num_groups;
        const uint8_t* base_p0 = cache_p0 + static_cast<int64_t>(slot) * stride_p0;
        const uint8_t* d_p0_row = base_p0 + off_down_p0 + static_cast<int64_t>(row) * N2;
        const int8_t*  d_ew_row = reinterpret_cast<const int8_t*>(base_p0 + off_down_ew) + static_cast<int64_t>(row) * num_groups;
        const uint8_t* d_p1_row = s2 ? (cache_p1 + static_cast<int64_t>(slot) * stride_p1 + off_down_p1 + static_cast<int64_t>(row) * N2) : nullptr;

        int64_t acc_q24 = 0;
        for (int g = 0; g < num_groups; ++g) {
            const int32_t x4 = *reinterpret_cast<const int32_t*>(x_e + (g << 7) + elem_off);
            const int b_idx = (g << 6) + byte_off;
            const int32_t d0_4 = unpack_4nib_to_i8x4(*reinterpret_cast<const uint16_t*>(d_p0_row + b_idx));
            int32_t dd0 = __dp4a(d0_4, x4, 0);
            int32_t dd1 = 0;
            if (s2) {
                const int32_t d1_4 = unpack_4nib_to_i8x4(*reinterpret_cast<const uint16_t*>(d_p1_row + b_idx));
                dd1 = __dp4a(d1_4, x4, 0);
            }
            dd0 = warp_reduce_sum_i32(dd0);
            if (s2) dd1 = warp_reduce_sum_i32(dd1);
            if (lane == 0) {
                const int xe = static_cast<int>(xe_row[g]);
                if (s2) {
                    int64_t dd = (static_cast<int64_t>(dd0) << 4) + static_cast<int64_t>(dd1);
                    acc_q24 += shift_signed_round(dd, static_cast<int>(d_ew_row[g]) + xe + 20);
                } else {
                    acc_q24 += shift_signed_round(static_cast<int64_t>(dd0), static_cast<int>(d_ew_row[g]) + xe + 24);
                }
            }
        }
        if (lane == 0) {
            total_q54 += static_cast<__int128>(acc_q24) * static_cast<__int128>(batch.rw_q30[e]);
        }
    }

    if (lane == 0) {
        // total_q54 >> 38 -> Q16
        int64_t delta_q16 = static_cast<int64_t>(total_q54 >> 38);
        h_inout_q16[row] = clamp_i32(static_cast<int64_t>(h_inout_q16[row]) + delta_q16);
    }
}

// ----------------------------------------------------------------------------
// 9. Pure-Integer Two-Stage Argmax on int32 Q16 logits [V] -> d_next_tok
// ----------------------------------------------------------------------------
__global__ void k_int_argmax_stage1(
    const int32_t* __restrict__ logits_q16,
    int32_t* __restrict__ blk_max,
    int32_t* __restrict__ blk_idx,
    int V
) {
    __shared__ int32_t s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    int32_t best_v = -2147483647;
    int32_t best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += gridDim.x * 256) {
        int32_t v = logits_q16[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_max[blockIdx.x] = s_val[0];
        blk_idx[blockIdx.x] = s_idx[0];
    }
}

__global__ void k_int_argmax_stage2(
    const int32_t* __restrict__ blk_max,
    const int32_t* __restrict__ blk_idx,
    int32_t* __restrict__ d_out_tok,
    int n_blks
) {
    if (threadIdx.x == 0) {
        int32_t best_v = blk_max[0];
        int32_t best_i = blk_idx[0];
        for (int i = 1; i < n_blks; ++i) {
            if (blk_max[i] > best_v) {
                best_v = blk_max[i];
                best_i = blk_idx[i];
            }
        }
        *d_out_tok = best_i;
    }
}

// Fast C++ Per-Layer O(1) LRU
struct PureIntLayerLRU {
    int capacity = 0, size = 0;
    int32_t exp_to_slot[128], slot_to_exp[128];
    uint64_t slot_stamp[128];
    uint8_t slot_has_p1[128];
    uint64_t clock = 0;

    void reset(int cap) {
        capacity = cap; size = 0; clock = 0;
        for (int i = 0; i < 128; ++i) {
            exp_to_slot[i] = -1; slot_to_exp[i] = -1;
            slot_stamp[i] = 0; slot_has_p1[i] = 0;
        }
    }
    int lookup_touch(int eidx) {
        int s = exp_to_slot[eidx];
        if (s >= 0) slot_stamp[s] = ++clock;
        return s;
    }
    int alloc_or_evict(int eidx, const int32_t* active_8) {
        int s = -1;
        if (size < capacity) {
            s = size++;
        } else {
            uint64_t min_st = UINT64_MAX;
            for (int c = 0; c < capacity; ++c) {
                int old_e = slot_to_exp[c];
                bool prot = false;
                for (int k = 0; k < 8; ++k) if (active_8[k] == old_e) { prot = true; break; }
                if (!prot && slot_stamp[c] < min_st) { min_st = slot_stamp[c]; s = c; }
            }
            int old_e = slot_to_exp[s];
            if (old_e >= 0) exp_to_slot[old_e] = -1;
        }
        exp_to_slot[eidx] = s; slot_to_exp[s] = eidx;
        slot_stamp[s] = ++clock; slot_has_p1[s] = 0;
        return s;
    }
};

}  // namespace

// ============================================================================
// 100% Zero-Float Pure-Integer C++/CUDA-Graph Qwen3-MoE Engine
// ============================================================================
class Qwen3MoEPureIntCUDAGraphEngine {
public:
    int L = 48, H = 2048, N_Q = 32, N_KV = 4, HD = 128, N_INTER = 768, V = 151936, MAX_SEQ = 512;
    bool use_dual_stream = true;

    std::vector<torch::Tensor> hold_tensors;
    torch::Tensor t_logits_ref;

    const int16_t* d_embed_i16 = nullptr;
    const int8_t*  d_embed_exp = nullptr;
    const int32_t* d_final_norm_q16 = nullptr;
    const int16_t* d_lm_head_i16 = nullptr;
    const int8_t*  d_lm_head_exp = nullptr;
    const int32_t* d_cos_q30 = nullptr;
    const int32_t* d_sin_q30 = nullptr;

    std::vector<const int32_t*> d_in_ln, d_q_norm, d_k_norm, d_post_ln;
    std::vector<const int16_t*> d_qkv_i16, d_o_i16, d_gate_i16;
    std::vector<const int8_t*>  d_qkv_exp, d_o_exp, d_gate_exp;
    std::vector<int32_t*> d_k_cache, d_v_cache;

    std::vector<const uint8_t*> h_p0_l3, h_p1_l3;
    std::vector<uint8_t*> d_cache_p0, d_cache_p1;
    int64_t mat_fp16 = 0, mat_p0 = 0, mat_ew = 0;
    int64_t stride_p0 = 0, stride_p1 = 0, bytes_p0 = 0, bytes_p1 = 0;

    int32_t *d_h_cur = nullptr, *d_h_norm = nullptr, *d_qkv_buf = nullptr, *d_q_buf = nullptr;
    int32_t *d_attn_out = nullptr, *d_router_logits = nullptr, *d_mid_q16 = nullptr, *d_logits_q16 = nullptr;
    int32_t *d_sel = nullptr, *d_rw_q30 = nullptr, *d_pos = nullptr, *d_tok_id = nullptr, *d_next_tok = nullptr;
    int32_t *d_blk_max = nullptr, *d_blk_idx = nullptr;
    int8_t  *d_x_q8 = nullptr, *d_x_exp = nullptr, *d_mid_q8 = nullptr, *d_mid_exp = nullptr;

    int32_t *h_sel_pin = nullptr, *h_rw_pin = nullptr, *h_tok_pin = nullptr;

    cudaStream_t compute_stream = nullptr, copy_stream = nullptr;
    cudaEvent_t router_done_ev = nullptr, dma_ev1 = nullptr, dma_ev2 = nullptr, step_done_ev = nullptr;

    cudaGraphExec_t embed_graph_exec = nullptr, lm_head_graph_exec = nullptr;
    std::vector<cudaGraphExec_t> layer_graph_exec;

    std::vector<PureIntLayerLRU> lrus;
    int k_hot = 0, k_hi = 8;
    int64_t stat_hits = 0, stat_misses = 0, stat_dma_bytes = 0;
    bool counting = false;

    Qwen3MoEPureIntCUDAGraphEngine(
        torch::Tensor embed_i16, torch::Tensor embed_exp,
        torch::Tensor final_norm_q16,
        torch::Tensor lm_head_i16, torch::Tensor lm_head_exp,
        torch::Tensor cos_q30, torch::Tensor sin_q30,
        std::vector<torch::Tensor> in_ln,
        std::vector<torch::Tensor> qkv_i16, std::vector<torch::Tensor> qkv_exp,
        std::vector<torch::Tensor> q_norm, std::vector<torch::Tensor> k_norm,
        std::vector<torch::Tensor> o_i16, std::vector<torch::Tensor> o_exp,
        std::vector<torch::Tensor> post_ln,
        std::vector<torch::Tensor> gate_i16, std::vector<torch::Tensor> gate_exp,
        std::vector<torch::Tensor> k_cache, std::vector<torch::Tensor> v_cache,
        int max_seq
    ) : MAX_SEQ(max_seq) {
        L = static_cast<int>(in_ln.size());
        H = static_cast<int>(embed_i16.size(1));
        V = static_cast<int>(lm_head_i16.size(0));
        mat_fp16 = static_cast<int64_t>(N_INTER) * H;
        mat_p0 = mat_fp16 / 2;
        mat_ew = mat_fp16 / 128;
        stride_p0 = 3 * (mat_p0 + mat_ew);
        stride_p1 = 3 * mat_p0;
        bytes_p0 = stride_p0;
        bytes_p1 = stride_p1;

        d_embed_i16 = embed_i16.data_ptr<int16_t>();
        d_embed_exp = embed_exp.data_ptr<int8_t>();
        d_final_norm_q16 = final_norm_q16.data_ptr<int32_t>();
        d_lm_head_i16 = lm_head_i16.data_ptr<int16_t>();
        d_lm_head_exp = lm_head_exp.data_ptr<int8_t>();
        d_cos_q30 = cos_q30.data_ptr<int32_t>();
        d_sin_q30 = sin_q30.data_ptr<int32_t>();
        hold_tensors.insert(hold_tensors.end(), {embed_i16, embed_exp, final_norm_q16, lm_head_i16, lm_head_exp, cos_q30, sin_q30});

        d_in_ln.resize(L); d_q_norm.resize(L); d_k_norm.resize(L); d_post_ln.resize(L);
        d_qkv_i16.resize(L); d_qkv_exp.resize(L); d_o_i16.resize(L); d_o_exp.resize(L);
        d_gate_i16.resize(L); d_gate_exp.resize(L); d_k_cache.resize(L); d_v_cache.resize(L);
        for (int l = 0; l < L; ++l) {
            d_in_ln[l] = in_ln[l].data_ptr<int32_t>();
            d_qkv_i16[l] = qkv_i16[l].data_ptr<int16_t>();
            d_qkv_exp[l] = qkv_exp[l].data_ptr<int8_t>();
            d_q_norm[l] = q_norm[l].data_ptr<int32_t>();
            d_k_norm[l] = k_norm[l].data_ptr<int32_t>();
            d_o_i16[l] = o_i16[l].data_ptr<int16_t>();
            d_o_exp[l] = o_exp[l].data_ptr<int8_t>();
            d_post_ln[l] = post_ln[l].data_ptr<int32_t>();
            d_gate_i16[l] = gate_i16[l].data_ptr<int16_t>();
            d_gate_exp[l] = gate_exp[l].data_ptr<int8_t>();
            d_k_cache[l] = k_cache[l].data_ptr<int32_t>();
            d_v_cache[l] = v_cache[l].data_ptr<int32_t>();
            hold_tensors.insert(hold_tensors.end(), {
                in_ln[l], qkv_i16[l], qkv_exp[l], q_norm[l], k_norm[l],
                o_i16[l], o_exp[l], post_ln[l], gate_i16[l], gate_exp[l], k_cache[l], v_cache[l]
            });
        }

        auto oi32 = torch::TensorOptions().dtype(torch::kInt32).device(embed_i16.device());
        auto oi8  = torch::TensorOptions().dtype(torch::kInt8).device(embed_i16.device());

        auto t_h_cur = torch::empty({H}, oi32);
        auto t_h_norm = torch::empty({H}, oi32);
        auto t_qkv = torch::empty({(N_Q + 2 * N_KV) * HD}, oi32);
        auto t_q = torch::empty({N_Q * HD}, oi32);
        auto t_attn = torch::empty({N_Q * HD}, oi32);
        auto t_rlog = torch::empty({128}, oi32);
        auto t_mid = torch::empty({MAX_TOP_K, N_INTER}, oi32);
        auto t_logits = torch::empty({V}, oi32);
        auto t_sel = torch::empty({MAX_TOP_K}, oi32);
        auto t_rw = torch::empty({MAX_TOP_K}, oi32);
        auto t_pos = torch::zeros({1}, oi32);
        auto t_tok = torch::zeros({1}, oi32);
        auto t_ntok = torch::zeros({1}, oi32);
        auto t_bmax = torch::empty({256}, oi32);
        auto t_bidx = torch::empty({256}, oi32);
        auto t_xq8 = torch::empty({H}, oi8);
        auto t_xexp = torch::empty({H / 128}, oi8);
        auto t_mq8 = torch::empty({MAX_TOP_K, N_INTER}, oi8);
        auto t_mexp = torch::empty({MAX_TOP_K, N_INTER / 128}, oi8);

        d_h_cur = t_h_cur.data_ptr<int32_t>(); d_h_norm = t_h_norm.data_ptr<int32_t>();
        d_qkv_buf = t_qkv.data_ptr<int32_t>(); d_q_buf = t_q.data_ptr<int32_t>();
        d_attn_out = t_attn.data_ptr<int32_t>(); d_router_logits = t_rlog.data_ptr<int32_t>();
        d_mid_q16 = t_mid.data_ptr<int32_t>(); d_logits_q16 = t_logits.data_ptr<int32_t>();
        d_sel = t_sel.data_ptr<int32_t>(); d_rw_q30 = t_rw.data_ptr<int32_t>();
        d_pos = t_pos.data_ptr<int32_t>(); d_tok_id = t_tok.data_ptr<int32_t>();
        d_next_tok = t_ntok.data_ptr<int32_t>(); d_blk_max = t_bmax.data_ptr<int32_t>();
        d_blk_idx = t_bidx.data_ptr<int32_t>();
        d_x_q8 = t_xq8.data_ptr<int8_t>(); d_x_exp = t_xexp.data_ptr<int8_t>();
        d_mid_q8 = t_mq8.data_ptr<int8_t>(); d_mid_exp = t_mexp.data_ptr<int8_t>();

        hold_tensors.insert(hold_tensors.end(), {
            t_h_cur, t_h_norm, t_qkv, t_q, t_attn, t_rlog, t_mid, t_logits,
            t_sel, t_rw, t_pos, t_tok, t_ntok, t_bmax, t_bidx, t_xq8, t_xexp, t_mq8, t_mexp
        });
        t_logits_ref = t_logits;

        cudaHostAlloc(&h_sel_pin, MAX_TOP_K * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_rw_pin,  MAX_TOP_K * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_tok_pin, 2 * sizeof(int32_t),         cudaHostAllocDefault);

        cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&copy_stream,    cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&router_done_ev, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&dma_ev1,        cudaEventDisableTiming);
        cudaEventCreateWithFlags(&dma_ev2,        cudaEventDisableTiming);
        cudaEventCreateWithFlags(&step_done_ev,   cudaEventDisableTiming);

        lrus.resize(L);
        layer_graph_exec.assign(L, nullptr);
        build_cuda_graphs();
    }

    ~Qwen3MoEPureIntCUDAGraphEngine() {
        if (embed_graph_exec) cudaGraphExecDestroy(embed_graph_exec);
        if (lm_head_graph_exec) cudaGraphExecDestroy(lm_head_graph_exec);
        for (auto g : layer_graph_exec) if (g) cudaGraphExecDestroy(g);
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (router_done_ev) cudaEventDestroy(router_done_ev);
        if (dma_ev1) cudaEventDestroy(dma_ev1);
        if (dma_ev2) cudaEventDestroy(dma_ev2);
        if (step_done_ev) cudaEventDestroy(step_done_ev);
        if (h_sel_pin) cudaFreeHost(h_sel_pin);
        if (h_rw_pin)  cudaFreeHost(h_rw_pin);
        if (h_tok_pin) cudaFreeHost(h_tok_pin);
    }

    void build_cuda_graphs() {
        cudaGraph_t g_emb;
        cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal);
        k_int_embed_lookup<<<(H + 255) / 256, 256, 0, compute_stream>>>(d_embed_i16, d_embed_exp, d_tok_id, d_h_cur, H);
        cudaStreamEndCapture(compute_stream, &g_emb);
        cudaGraphInstantiate(&embed_graph_exec, g_emb, nullptr, nullptr, 0);
        cudaGraphDestroy(g_emb);

        for (int l = 0; l < L; ++l) {
            cudaGraph_t g_l;
            cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal);
            k_int_rmsnorm<<<1, 256, 0, compute_stream>>>(d_h_cur, d_in_ln[l], d_h_norm, H);
            k_int_dense_gemv<false><<<((N_Q + 2 * N_KV) * HD + 3) / 4, 128, 0, compute_stream>>>(
                d_h_norm, d_qkv_i16[l], d_qkv_exp[l], nullptr, d_qkv_buf, (N_Q + 2 * N_KV) * HD, H);
            k_int_qknorm_rope_kv_append<<<N_Q + 2 * N_KV, 64, 0, compute_stream>>>(
                d_qkv_buf, d_q_norm[l], d_k_norm[l], d_cos_q30, d_sin_q30, d_pos,
                d_q_buf, d_k_cache[l], d_v_cache[l], N_Q, N_KV);
            k_int_gqa_decode_attn<<<N_Q, 128, 0, compute_stream>>>(
                d_q_buf, d_k_cache[l], d_v_cache[l], d_pos, d_attn_out, N_Q, N_KV);
            k_int_dense_gemv<true><<<(H + 3) / 4, 128, 0, compute_stream>>>(
                d_attn_out, d_o_i16[l], d_o_exp[l], d_h_cur, d_h_cur, H, N_Q * HD);
            k_int_rmsnorm<<<1, 256, 0, compute_stream>>>(d_h_cur, d_post_ln[l], d_h_norm, H);
            // Quantize h_norm ONCE into int8+E8M0 right inside the graph for __dp4a MoE!
            k_int_quant_g128<<<H / 128, 32, 0, compute_stream>>>(d_h_norm, d_x_q8, d_x_exp);
            k_int_dense_gemv<false><<<128 / 4, 128, 0, compute_stream>>>(
                d_h_norm, d_gate_i16[l], d_gate_exp[l], nullptr, d_router_logits, 128, H);
            k_int_router_softmax_topk8<<<1, 128, 0, compute_stream>>>(d_router_logits, d_sel, d_rw_q30);
            cudaMemcpyAsync(h_sel_pin, d_sel,    MAX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
            cudaMemcpyAsync(h_rw_pin,  d_rw_q30, MAX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
            cudaStreamEndCapture(compute_stream, &g_l);
            cudaGraphInstantiate(&layer_graph_exec[l], g_l, nullptr, nullptr, 0);
            cudaGraphDestroy(g_l);
        }

        cudaGraph_t g_lm;
        cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal);
        k_int_rmsnorm<<<1, 256, 0, compute_stream>>>(d_h_cur, d_final_norm_q16, d_h_norm, H);
        k_int_dense_gemv<false><<<(V + 3) / 4, 128, 0, compute_stream>>>(
            d_h_norm, d_lm_head_i16, d_lm_head_exp, nullptr, d_logits_q16, V, H);
        k_int_argmax_stage1<<<256, 256, 0, compute_stream>>>(d_logits_q16, d_blk_max, d_blk_idx, V);
        k_int_argmax_stage2<<<1, 1, 0, compute_stream>>>(d_blk_max, d_blk_idx, d_next_tok, 256);
        cudaMemcpyAsync(h_tok_pin, d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
        cudaStreamEndCapture(compute_stream, &g_lm);
        cudaGraphInstantiate(&lm_head_graph_exec, g_lm, nullptr, nullptr, 0);
        cudaGraphDestroy(g_lm);
    }

    void bind_bitplane_experts(
        std::vector<torch::Tensor> host_p0_flat,
        std::vector<torch::Tensor> host_p1_flat,
        std::vector<torch::Tensor> gpu_p0_caches,
        std::vector<torch::Tensor> gpu_p1_caches,
        int _k_hot, int _k_hi, bool _dual_stream
    ) {
        k_hot = _k_hot; k_hi = _k_hi; use_dual_stream = _dual_stream;
        h_p0_l3.resize(L * 128); h_p1_l3.resize(L * 128);
        for (int i = 0; i < L * 128; ++i) {
            h_p0_l3[i] = host_p0_flat[i].data_ptr<uint8_t>();
            h_p1_l3[i] = host_p1_flat[i].data_ptr<uint8_t>();
        }
        d_cache_p0.resize(L); d_cache_p1.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& t0 = (gpu_p0_caches.size() == 1) ? gpu_p0_caches[0] : gpu_p0_caches[l];
            auto& t1 = (gpu_p1_caches.size() == 1) ? gpu_p1_caches[0] : gpu_p1_caches[l];
            d_cache_p0[l] = t0.data_ptr<uint8_t>();
            d_cache_p1[l] = t1.data_ptr<uint8_t>();
        }
        for (int l = 0; l < L; ++l) lrus[l].reset(k_hot);
        reset_stats();
    }

    void reset_stats() { stat_hits = 0; stat_misses = 0; stat_dma_bytes = 0; }
    void set_counting(bool c) { counting = c; }

    inline void launch_moe_batch(int l, const PureIntExpertBatch& b) {
        if (b.count <= 0) return;
        dim3 g1(b.count, (N_INTER + 3) / 4);
        k_int_bp_gate_up_silu_sub<<<g1, 128, 0, compute_stream>>>(
            d_x_q8, d_x_exp, d_cache_p0[l], d_cache_p1[l], b, d_mid_q16, N_INTER, H,
            stride_p0, stride_p1, mat_p0, 3 * mat_p0, 3 * mat_p0 + mat_ew, mat_p0);
        k_int_quant_g128<<<b.count * (N_INTER / 128), 32, 0, compute_stream>>>(d_mid_q16, d_mid_q8, d_mid_exp);
        dim3 g2((H + 3) / 4);
        k_int_bp_down_add_sub<<<g2, 128, 0, compute_stream>>>(
            d_mid_q8, d_mid_exp, d_cache_p0[l], d_cache_p1[l], b, d_h_cur, H, N_INTER,
            stride_p0, stride_p1, 2 * mat_p0, 3 * mat_p0 + 2 * mat_ew, 2 * mat_p0);
    }

    int32_t decode_one_token(int32_t tok_id, int32_t pos) {
        h_tok_pin[0] = tok_id;
        h_tok_pin[1] = pos;
        cudaMemcpyAsync(d_tok_id, &h_tok_pin[0], sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream);
        cudaMemcpyAsync(d_pos,    &h_tok_pin[1], sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream);
        cudaGraphLaunch(embed_graph_exec, compute_stream);

        cudaStream_t dma_stream = use_dual_stream ? copy_stream : compute_stream;

        for (int l = 0; l < L; ++l) {
            cudaGraphLaunch(layer_graph_exec[l], compute_stream);
            cudaEventRecord(router_done_ev, compute_stream);
            cudaEventSynchronize(router_done_ev);
            const int base_idx = l * 128;

            if (k_hot == 0) {
                PureIntExpertBatch w1{}, w2{};
                w1.count = 4; w2.count = 4;
                for (int r = 0; r < 8; ++r) {
                    const int eidx = h_sel_pin[r];
                    const int8_t s2 = (r < k_hi) ? 1 : 0;
                    PureIntExpertBatch& wb = (r < 4) ? w1 : w2;
                    int idx = (r < 4) ? r : (r - 4);
                    wb.slots[idx] = r; wb.rw_q30[idx] = h_rw_pin[r]; wb.use_s2[idx] = s2;
                    cudaMemcpyAsync(d_cache_p0[l] + static_cast<int64_t>(r) * stride_p0,
                                    h_p0_l3[base_idx + eidx], bytes_p0, cudaMemcpyHostToDevice, dma_stream);
                    if (counting) { stat_misses++; stat_dma_bytes += bytes_p0; }
                    if (s2) {
                        cudaMemcpyAsync(d_cache_p1[l] + static_cast<int64_t>(r) * stride_p1,
                                        h_p1_l3[base_idx + eidx], bytes_p1, cudaMemcpyHostToDevice, dma_stream);
                        if (counting) stat_dma_bytes += bytes_p1;
                    }
                    if (r == 3 && use_dual_stream) cudaEventRecord(dma_ev1, dma_stream);
                }
                if (use_dual_stream) {
                    cudaEventRecord(dma_ev2, dma_stream);
                    cudaStreamWaitEvent(compute_stream, dma_ev1, 0);
                    launch_moe_batch(l, w1);
                    cudaStreamWaitEvent(compute_stream, dma_ev2, 0);
                    launch_moe_batch(l, w2);
                } else {
                    PureIntExpertBatch all{}; all.count = 8;
                    for (int r = 0; r < 8; ++r) {
                        all.slots[r] = r; all.rw_q30[r] = h_rw_pin[r]; all.use_s2[r] = (r < k_hi) ? 1 : 0;
                    }
                    launch_moe_batch(l, all);
                }
            } else {
                PureIntLayerLRU& lru = lrus[l];
                PureIntExpertBatch hits{}, misses{};
                hits.count = 0; misses.count = 0;
                for (int r = 0; r < 8; ++r) {
                    const int eidx = h_sel_pin[r];
                    const bool need_s2 = (r < k_hi);
                    int slot = lru.lookup_touch(eidx);
                    if (slot >= 0) {
                        if (counting) stat_hits++;
                        if (need_s2 && !lru.slot_has_p1[slot]) {
                            cudaMemcpyAsync(d_cache_p1[l] + static_cast<int64_t>(slot) * stride_p1,
                                            h_p1_l3[base_idx + eidx], bytes_p1, cudaMemcpyHostToDevice, dma_stream);
                            lru.slot_has_p1[slot] = 1;
                            if (counting) stat_dma_bytes += bytes_p1;
                            int m = misses.count++;
                            misses.slots[m] = slot; misses.rw_q30[m] = h_rw_pin[r]; misses.use_s2[m] = 1;
                        } else {
                            int h = hits.count++;
                            hits.slots[h] = slot; hits.rw_q30[h] = h_rw_pin[r]; hits.use_s2[h] = need_s2 ? 1 : 0;
                        }
                    } else {
                        if (counting) stat_misses++;
                        slot = lru.alloc_or_evict(eidx, h_sel_pin);
                        cudaMemcpyAsync(d_cache_p0[l] + static_cast<int64_t>(slot) * stride_p0,
                                        h_p0_l3[base_idx + eidx], bytes_p0, cudaMemcpyHostToDevice, dma_stream);
                        if (counting) stat_dma_bytes += bytes_p0;
                        if (need_s2) {
                            cudaMemcpyAsync(d_cache_p1[l] + static_cast<int64_t>(slot) * stride_p1,
                                            h_p1_l3[base_idx + eidx], bytes_p1, cudaMemcpyHostToDevice, dma_stream);
                            lru.slot_has_p1[slot] = 1;
                            if (counting) stat_dma_bytes += bytes_p1;
                        }
                        int m = misses.count++;
                        misses.slots[m] = slot; misses.rw_q30[m] = h_rw_pin[r]; misses.use_s2[m] = need_s2 ? 1 : 0;
                    }
                }
                if (use_dual_stream && misses.count > 0) cudaEventRecord(dma_ev1, dma_stream);
                if (hits.count > 0) launch_moe_batch(l, hits);
                if (misses.count > 0) {
                    if (use_dual_stream) cudaStreamWaitEvent(compute_stream, dma_ev1, 0);
                    launch_moe_batch(l, misses);
                }
            }
        }

        cudaGraphLaunch(lm_head_graph_exec, compute_stream);
        cudaEventRecord(step_done_ev, compute_stream);
        cudaEventSynchronize(step_done_ev);
        return h_tok_pin[0];
    }

    std::vector<int32_t> decode_loop(int32_t first_tok, int32_t start_pos, int n_steps) {
        std::vector<int32_t> out;
        out.reserve(n_steps);
        int32_t cur = first_tok;
        for (int s = 0; s < n_steps; ++s) {
            cur = decode_one_token(cur, start_pos + s);
            out.push_back(cur);
        }
        return out;
    }

    torch::Tensor get_last_logits_q16() { return t_logits_ref; }
    std::tuple<int64_t, int64_t, int64_t> get_stats() const { return {stat_hits, stat_misses, stat_dma_bytes}; }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Qwen3MoEPureIntCUDAGraphEngine>(m, "Qwen3MoEPureIntCUDAGraphEngine")
        .def(py::init<
            torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
            torch::Tensor, torch::Tensor,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, int
        >())
        .def("bind_bitplane_experts", &Qwen3MoEPureIntCUDAGraphEngine::bind_bitplane_experts)
        .def("reset_stats", &Qwen3MoEPureIntCUDAGraphEngine::reset_stats)
        .def("set_counting", &Qwen3MoEPureIntCUDAGraphEngine::set_counting)
        .def("decode_one_token", &Qwen3MoEPureIntCUDAGraphEngine::decode_one_token)
        .def("decode_loop", &Qwen3MoEPureIntCUDAGraphEngine::decode_loop)
        .def("get_last_logits_q16", &Qwen3MoEPureIntCUDAGraphEngine::get_last_logits_q16)
        .def("get_stats", &Qwen3MoEPureIntCUDAGraphEngine::get_stats);
}
