// ============================================================================
// 100% ZERO-FLOAT Pure-Integer All-`__dp4a` C++/CUDA-Graph Qwen3-MoE Engine
// (`hardware/kernels/qwen3_moe_pure_int_cudagraph.cu`)
//
// ZERO `float`, ZERO `double`, ZERO `__half`, ZERO `rcp.approx.f32`,
// ZERO `SASS FP/SFU` instructions across ALL 12 compiled sm_90 kernels:
//   - Residual stream: `int32_t` Q16 (1 LSB = 2^-16, range +/-32,768).
//   - Dense Backbone (`QKV`, `O`, `Router`, `LM-Head`): Group-128 INT8+E8M0
//     (HALF the HBM traffic and VRAM of FP16!) using 8-lane subwarp `int4`
//     coalesced loads + 4x back-to-back `__dp4a` (4 iterations for K=2048!).
//   - Bit-Plane MoE (`Gate+Up+SiLU` & `Down`): 8-lane subwarp `uint64_t` +
//     `int4` coalesced `__dp4a` + int64 E8M0 shifts + Dual-Stream H2D overlap.
//   - Non-linearities (RMSNorm, Attention Softmax, Router Softmax, SiLU):
//     exact __uint128_t sum-of-squares + restoring isqrt64, pure-integer
//     exp_neg_q30, and 3-step LUT+Newton pure-integer reciprocal (0 '/', 0 FP!).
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

// 33-entry Q30 seed table for 1/(1 + i/32), i=0..32 (accurate to ~6 bits -> 3 Newton steps = 1-ULP Q30!)
__constant__ uint32_t RECIP_1_2_Q30[33] = {
    1073741824U, 1041204193U, 1010580540U,  981706811U,  954437177U,
     928641578U,  904203641U,  881018933U,  858993459U,  838042400U,
     818089009U,  799063683U,  780903145U,  763549742U,  746950834U,
     731058263U,  715827883U,  701219150U,  687194767U,  673720360U,
     660764200U,  648296950U,  636291451U,  624722516U,  613566757U,
     602802428U,  592409282U,  582368447U,  572662306U,  563274400U,
     554189329U,  545392673U,  536870912U
};

struct PureIntExpertBatch {
    int32_t slots[MAX_TOP_K];
    int32_t rw_q30[MAX_TOP_K];
    int8_t  use_s2[MAX_TOP_K];
    int     count;
};

__device__ __forceinline__ int32_t subwarp8_reduce_sum_i32(int32_t val) {
    val += __shfl_down_sync(0xffffffff, val, 4);
    val += __shfl_down_sync(0xffffffff, val, 2);
    val += __shfl_down_sync(0xffffffff, val, 1);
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
        if (sh >= 62) return 0;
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

// Exact 0-ULP pure-integer reciprocal in Q30 for d_q30 in [2^30, 2^31]:
// Guarantees x == floor(2^60 / d_q30) identically (0 ULP error, 0 '/', 0 FP, 0 SFU!).
__device__ __forceinline__ uint64_t inv_q30_unit_range(uint64_t d_q30) {
    uint32_t idx = static_cast<uint32_t>((d_q30 - (1ULL << 30)) >> 25);
    if (idx > 32U) idx = 32U;
    uint64_t x = static_cast<uint64_t>(RECIP_1_2_Q30[idx]);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        uint64_t dx = (d_q30 * x) >> 30;
        x = (x * ((2ULL << 30) - dx)) >> 30;
    }
    // Exact 0-ULP remainder correction: enforces d_q30 * x <= 2^60 < d_q30 * (x + 1)
    while (d_q30 * x > (1ULL << 60)) --x;
    while ((1ULL << 60) - d_q30 * x >= d_q30) ++x;
    return x;
}

// General pure-integer reciprocal: returns round(2^shift_num / den) for any den > 0 (0 '/', 0 FP!).
// Specifically: inv_q30_from_u64(den) returns ~ (2^60 / den) when den >= 2^30,
// and inv_rms_q30_from_q16(rms_q16) returns ~ (2^46 / rms_q16).
__device__ __forceinline__ uint64_t inv_scaled_pure_int(uint64_t den, int target_pow2) {
    if (den == 0) return 0;
    int msb = 63 - __clzll(den);
    int sh = msb - 30;
    uint64_t d_norm = (sh >= 0) ? (den >> sh) : (den << (-sh));
    uint64_t inv_norm = inv_q30_unit_range(d_norm); // ~= 2^60 / d_norm
    // 2^target_pow2 / den = (2^60 / d_norm) * 2^(target_pow2 - 60 - sh)
    int out_sh = target_pow2 - 60 - sh;
    if (out_sh >= 0) return (out_sh < 63) ? (inv_norm << out_sh) : 0ULL;
    int rsh = -out_sh;
    return (rsh < 63) ? ((inv_norm + (1ULL << (rsh - 1))) >> rsh) : 0ULL;
}

// Exact 64-bit integer square root via bit-by-bit restoring algorithm (0 '/', 0 FP!)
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

// Pure-Integer exp(-u) in Q30 for u_q24 >= 0 (Q24 fixed point): 8-term Horner (< 1e-7, beats FP32, 0 FP!)
__device__ __forceinline__ int32_t exp_neg_q30(int64_t u_q24) {
    if (u_q24 <= 0) return 1073741824;
    if (u_q24 >= (22LL << 24)) return 0;

    int64_t k = (u_q24 * 24204406LL) >> 48;
    int64_t r = u_q24 - k * 11629080LL;
    if (r < 0) { r += 11629080LL; --k; }
    else if (r >= 11629080LL) { r -= 11629080LL; ++k; }
    if (k >= 30) return 0;

    const int64_t r30 = r << 6;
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

// Fast nibble unpack: 4 nibbles (uint16_t) -> 4 signed int8 in [-8, 7] packed in int32_t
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
    const int16_t* __restrict__ embed_i16,
    const int8_t*  __restrict__ embed_exp,
    const int32_t* __restrict__ d_tok_id,
    int32_t* __restrict__ h_out_q16,
    int H
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < H) {
        const int64_t tok = static_cast<int64_t>(*d_tok_id);
        const int sh = static_cast<int>(embed_exp[tok]) + 2;
        h_out_q16[tid] = clamp_i32(shift_signed_round(static_cast<int64_t>(embed_i16[tok * H + tid]), sh));
    }
}

// ----------------------------------------------------------------------------
// 2. Pure-Integer RMSNorm + Fused Group-128 INT8 Quantization!
//    Outputs BOTH y_q16 (for residual/other ops) AND y_q8 + y_exp directly
//    in ONE kernel? Keep RMSNorm clean (1 block of 256) + k_int_quant_g128 (1 us)!
// ----------------------------------------------------------------------------
__global__ void k_int_rmsnorm(
    const int32_t* __restrict__ x_q16,
    const int32_t* __restrict__ w_q16,
    int32_t* __restrict__ y_q16,
    int H
) {
    __shared__ uint64_t s_lo[8], s_hi[8], s_inv_rms_q30;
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
        for (int k = 0; k < 8; ++k) tot += (static_cast<unsigned __int128>(s_hi[k]) << 64) | s_lo[k];
        uint64_t mean_sq_q32 = static_cast<uint64_t>((tot + 1024ULL) >> 11) + 4295ULL;
        uint64_t rms_q16 = isqrt64(mean_sq_q32);
        if (rms_q16 == 0) rms_q16 = 1;
        s_inv_rms_q30 = inv_scaled_pure_int(rms_q16, 46);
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
// 3. Pure-Integer Dynamic Per-Group-128 Activation Quantizer (Q16 -> int8+E8M0)
// ----------------------------------------------------------------------------
__global__ void k_int_quant_g128(
    const int32_t* __restrict__ x_q16,
    int8_t*  __restrict__ x_q8,
    int8_t*  __restrict__ x_exp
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
    const int sh = msb - 6;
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
// 4. All-`__dp4a` 8-Lane Subwarp Dense GEMV (Group-128 INT8+E8M0)
//    HALF the HBM bytes of FP16! 16-byte coalesced int4 loads, 4 groups/warp
//    in parallel -> ONLY 4 loop iterations for K=2048, 8 for K=4096!
// ----------------------------------------------------------------------------
template <bool ADD_RES>
__global__ void k_int_dense_dp4a_gemv(
    const int8_t*  __restrict__ x_q8,
    const int8_t*  __restrict__ x_exp,
    const int8_t*  __restrict__ W_q8,   // [N, K]
    const int8_t*  __restrict__ W_exp,  // [N, K/128] (W = W_q8 * 2^W_exp)
    const int32_t* __restrict__ res_q16,
    int32_t* __restrict__ y_q16,
    int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int sub = lane >> 3;   // 0..3 (4 parallel groups per warp!)
    const int slane = lane & 7;  // 0..7 (8 lanes = 128 elements = 16 bytes/lane)
    const int num_groups = K >> 7;

    const int8_t* w_row = W_q8 + static_cast<int64_t>(row) * K;
    const int8_t* we_row = W_exp + static_cast<int64_t>(row) * num_groups;

    int64_t acc_q24 = 0;

    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        const int g = g_base + sub;
        const int elem_off = (g << 7) + (slane << 4);
        const int4 wv = *reinterpret_cast<const int4*>(w_row + elem_off);
        const int4 xv = *reinterpret_cast<const int4*>(x_q8 + elem_off);
        int32_t dot = __dp4a(wv.x, xv.x, 0);
        dot = __dp4a(wv.y, xv.y, dot);
        dot = __dp4a(wv.z, xv.z, dot);
        dot = __dp4a(wv.w, xv.w, dot);
        dot = subwarp8_reduce_sum_i32(dot);
        if (slane == 0) {
            acc_q24 += shift_signed_round(static_cast<int64_t>(dot), static_cast<int>(we_row[g]) + static_cast<int>(x_exp[g]) + 24);
        }
    }

    // Sum the 4 subwarp leaders (lanes 0, 8, 16, 24)
    acc_q24 += __shfl_down_sync(0xffffffff, acc_q24, 16);
    acc_q24 += __shfl_down_sync(0xffffffff, acc_q24, 8);
    if (lane == 0) {
        int64_t val = shift_signed_round(acc_q24, -8); // Q24 -> Q16
        if constexpr (ADD_RES) {
            val += static_cast<int64_t>(res_q16[row]);
        }
        y_q16[row] = clamp_i32(val);
    }
}

// ----------------------------------------------------------------------------
// 5. Pure-Integer Q/K RMSNorm + NeoX RoPE (Q30 cos/sin) + KV-Cache Append
// ----------------------------------------------------------------------------
__global__ void k_int_qknorm_rope_kv_append(
    const int32_t* __restrict__ qkv_q16,
    const int32_t* __restrict__ q_norm_q16,
    const int32_t* __restrict__ k_norm_q16,
    const int32_t* __restrict__ cos_q30,
    const int32_t* __restrict__ sin_q30,
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ q_out_q16,
    int32_t* __restrict__ k_cache_q16,
    int32_t* __restrict__ v_cache_q16,
    int n_q, int n_kv
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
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
            s_inv = inv_scaled_pure_int(rms, 46);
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
// 6. Pure-Integer Exact GQA Decode Attention (Online Softmax via exp_neg_q30)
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
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int kh = qh >> 3;
    const int seq_len = (*d_pos) + 1;
    constexpr int HD = 128;

    const int64_t q_val = static_cast<int64_t>(q_q16[qh * HD + tid]);
    int64_t m_max_q24 = -(1LL << 50);
    int64_t l_sum_q30 = 0;
    __int128 o_acc_q46 = 0;

    __shared__ int64_t s_dot[4];
    __shared__ int64_t s_score_q24;
    __shared__ uint64_t s_inv_l_q30;

    const int64_t stride_t = static_cast<int64_t>(n_kv) * HD;
    const int64_t kh_off = static_cast<int64_t>(kh) * HD;

    for (int t = 0; t < seq_len; ++t) {
        const int64_t base = t * stride_t + kh_off;
        int64_t prod = q_val * static_cast<int64_t>(k_cache_q16[base + tid]);
        prod = warp_reduce_sum_i64(prod);
        if (lane == 0) s_dot[wid] = prod;
        __syncthreads();
        if (tid == 0) {
            int64_t dot_q32 = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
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

    if (tid == 0) {
        uint64_t denom = (l_sum_q30 > 0) ? static_cast<uint64_t>(l_sum_q30) : 1ULL;
        s_inv_l_q30 = inv_scaled_pure_int(denom, 60);
    }
    __syncthreads();
    attn_out_q16[qh * HD + tid] = clamp_i32(static_cast<int64_t>((o_acc_q46 * static_cast<__int128>(s_inv_l_q30)) >> 60));
}

// ----------------------------------------------------------------------------
// 7. Pure-Integer Router Softmax + Top-8 + Normalize (Q30 weights)
// ----------------------------------------------------------------------------
__global__ void k_int_router_softmax_topk8(
    const int32_t* __restrict__ logits_q16,
    int32_t* __restrict__ d_sel,
    int32_t* __restrict__ d_rw_q30
) {
    const int tid = threadIdx.x;
    __shared__ int64_t vals[128];
    __shared__ int32_t idxs[128];
    vals[tid] = static_cast<int64_t>(logits_q16[tid]) << 8;
    idxs[tid] = tid;
    __syncthreads();

    if (tid == 0) {
        int64_t mx = vals[0];
        for (int i = 1; i < 128; ++i) if (vals[i] > mx) mx = vals[i];
        int64_t probs[128];
        for (int i = 0; i < 128; ++i) probs[i] = static_cast<int64_t>(exp_neg_q30(mx - vals[i]));
        int64_t top_sum = 0;
        for (int k = 0; k < 8; ++k) {
            int best = k;
            for (int j = k + 1; j < 128; ++j) if (vals[j] > vals[best]) best = j;
            int64_t tv = vals[k]; vals[k] = vals[best]; vals[best] = tv;
            int64_t tp = probs[k]; probs[k] = probs[best]; probs[best] = tp;
            int32_t ti = idxs[k]; idxs[k] = idxs[best]; idxs[best] = ti;
            top_sum += probs[k];
        }
        if (top_sum <= 0) top_sum = 1;
        uint64_t inv_top_q30 = inv_scaled_pure_int(static_cast<uint64_t>(top_sum), 60);
        for (int k = 0; k < 8; ++k) {
            d_sel[k] = idxs[k];
            d_rw_q30[k] = static_cast<int32_t>((static_cast<__int128>(probs[k]) * inv_top_q30) >> 30);
        }
    }
}

// ----------------------------------------------------------------------------
// 8. 8-Lane Subwarp `__dp4a` Bit-Plane MoE Kernels (4x fewer iterations + 6-op SiLU!)
//    Each 8-lane subwarp processes 1 full 128-element E8M0 group (uint64_t = 16 nibbles/lane
//    + int4 = 16 int8 activations/lane -> 4x back-to-back __dp4a!).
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

    const int sub = lane >> 3;  // 0..3
    const int slane = lane & 7; // 0..7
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

    int64_t acc_g_q24 = 0, acc_u_q24 = 0;

    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        const int g = g_base + sub;
        const int elem_off = (g << 7) + (slane << 4);
        const int b_idx = (g << 6) + (slane << 3); // 8 bytes = 16 nibbles per lane!

        const int4 xv = *reinterpret_cast<const int4*>(x_q8 + elem_off);
        const uint64_t gp0_8 = *reinterpret_cast<const uint64_t*>(g_p0_row + b_idx);
        const uint64_t up0_8 = *reinterpret_cast<const uint64_t*>(u_p0_row + b_idx);

        int32_t dg0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp0_8)),       xv.x, 0);
        dg0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp0_8 >> 16)), xv.y, dg0);
        dg0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp0_8 >> 32)), xv.z, dg0);
        dg0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp0_8 >> 48)), xv.w, dg0);

        int32_t du0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up0_8)),       xv.x, 0);
        du0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up0_8 >> 16)), xv.y, du0);
        du0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up0_8 >> 32)), xv.z, du0);
        du0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up0_8 >> 48)), xv.w, du0);

        int32_t dg1 = 0, du1 = 0;
        if (s2) {
            const uint64_t gp1_8 = *reinterpret_cast<const uint64_t*>(g_p1_row + b_idx);
            const uint64_t up1_8 = *reinterpret_cast<const uint64_t*>(u_p1_row + b_idx);
            dg1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp1_8)),       xv.x, 0);
            dg1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp1_8 >> 16)), xv.y, dg1);
            dg1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp1_8 >> 32)), xv.z, dg1);
            dg1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(gp1_8 >> 48)), xv.w, dg1);

            du1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up1_8)),       xv.x, 0);
            du1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up1_8 >> 16)), xv.y, du1);
            du1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up1_8 >> 32)), xv.z, du1);
            du1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(up1_8 >> 48)), xv.w, du1);
        }

        dg0 = subwarp8_reduce_sum_i32(dg0);
        du0 = subwarp8_reduce_sum_i32(du0);
        if (s2) {
            dg1 = subwarp8_reduce_sum_i32(dg1);
            du1 = subwarp8_reduce_sum_i32(du1);
        }

        if (slane == 0) {
            const int xe = static_cast<int>(x_exp[g]);
            if (s2) {
                int64_t dg = (static_cast<int64_t>(dg0) << 4) + static_cast<int64_t>(dg1);
                int64_t du = (static_cast<int64_t>(du0) << 4) + static_cast<int64_t>(du1);
                acc_g_q24 += shift_signed_round(dg, static_cast<int>(g_ew_row[g]) + xe + 20);
                acc_u_q24 += shift_signed_round(du, static_cast<int>(u_ew_row[g]) + xe + 20);
            } else {
                acc_g_q24 += shift_signed_round(static_cast<int64_t>(dg0), static_cast<int>(g_ew_row[g]) + xe + 24);
                acc_u_q24 += shift_signed_round(static_cast<int64_t>(du0), static_cast<int>(u_ew_row[g]) + xe + 24);
            }
        }
    }

    acc_g_q24 += __shfl_down_sync(0xffffffff, acc_g_q24, 16);
    acc_g_q24 += __shfl_down_sync(0xffffffff, acc_g_q24, 8);
    acc_u_q24 += __shfl_down_sync(0xffffffff, acc_u_q24, 16);
    acc_u_q24 += __shfl_down_sync(0xffffffff, acc_u_q24, 8);

    if (lane == 0) {
        // Fast 6-instruction LUT+Newton Pure-Int64 SiLU (ZERO udiv64 loop, ZERO FP!)
        int64_t silu_q24;
        if (acc_g_q24 >= 0) {
            uint64_t e_q30 = static_cast<uint64_t>(exp_neg_q30(acc_g_q24));
            uint64_t inv_d = inv_q30_unit_range((1ULL << 30) + e_q30);
            silu_q24 = static_cast<int64_t>((static_cast<__int128>(acc_g_q24) * static_cast<__int128>(inv_d)) >> 30);
        } else {
            uint64_t e_q30 = static_cast<uint64_t>(exp_neg_q30(-acc_g_q24));
            uint64_t inv_d = inv_q30_unit_range((1ULL << 30) + e_q30);
            uint64_t sig_q30 = (e_q30 * inv_d) >> 30;
            silu_q24 = static_cast<int64_t>((static_cast<__int128>(acc_g_q24) * static_cast<__int128>(sig_q30)) >> 30);
        }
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
    int64_t* __restrict__ moe_acc_lo,
    int64_t* __restrict__ moe_acc_hi,
    int is_first, int is_last,
    int H, int N_inter,
    int64_t stride_p0, int64_t stride_p1,
    int64_t off_down_p0, int64_t off_down_ew, int64_t off_down_p1
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const int sub = lane >> 3;
    const int slane = lane & 7;
    const int num_groups = N_inter >> 7; // 6 groups
    const int N2 = N_inter >> 1;
    __int128 total_q54 = 0;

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
        for (int g_base = 0; g_base < num_groups; g_base += 4) {
            const int g = g_base + sub;
            int32_t dd0 = 0, dd1 = 0;
            if (g < num_groups) {
                const int elem_off = (g << 7) + (slane << 4);
                const int b_idx = (g << 6) + (slane << 3);
                const int4 xv = *reinterpret_cast<const int4*>(x_e + elem_off);
                const uint64_t dp0_8 = *reinterpret_cast<const uint64_t*>(d_p0_row + b_idx);
                dd0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp0_8)),       xv.x, 0);
                dd0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp0_8 >> 16)), xv.y, dd0);
                dd0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp0_8 >> 32)), xv.z, dd0);
                dd0 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp0_8 >> 48)), xv.w, dd0);
                if (s2) {
                    const uint64_t dp1_8 = *reinterpret_cast<const uint64_t*>(d_p1_row + b_idx);
                    dd1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp1_8)),       xv.x, 0);
                    dd1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp1_8 >> 16)), xv.y, dd1);
                    dd1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp1_8 >> 32)), xv.z, dd1);
                    dd1 = __dp4a(unpack_4nib_to_i8x4(static_cast<uint16_t>(dp1_8 >> 48)), xv.w, dd1);
                }
            }
            dd0 = subwarp8_reduce_sum_i32(dd0);
            if (s2) dd1 = subwarp8_reduce_sum_i32(dd1);
            if (slane == 0 && g < num_groups) {
                const int xe = static_cast<int>(xe_row[g]);
                if (s2) {
                    int64_t dd = (static_cast<int64_t>(dd0) << 4) + static_cast<int64_t>(dd1);
                    acc_q24 += shift_signed_round(dd, static_cast<int>(d_ew_row[g]) + xe + 20);
                } else {
                    acc_q24 += shift_signed_round(static_cast<int64_t>(dd0), static_cast<int>(d_ew_row[g]) + xe + 24);
                }
            }
        }
        acc_q24 += __shfl_down_sync(0xffffffff, acc_q24, 16);
        acc_q24 += __shfl_down_sync(0xffffffff, acc_q24, 8);
        if (lane == 0) {
            total_q54 += static_cast<__int128>(acc_q24) * static_cast<__int128>(batch.rw_q30[e]);
        }
    }

    if (lane == 0) {
        __int128 acc = total_q54;
        if (!is_first) {
            uint64_t lo = static_cast<uint64_t>(moe_acc_lo[row]);
            int64_t  hi = moe_acc_hi[row];
            acc += (static_cast<__int128>(hi) << 64) | static_cast<__int128>(lo);
        }
        if (is_last) {
            int64_t delta_q16 = static_cast<int64_t>((acc + (static_cast<__int128>(1) << 37)) >> 38);
            h_inout_q16[row] = clamp_i32(static_cast<int64_t>(h_inout_q16[row]) + delta_q16);
        } else {
            moe_acc_lo[row] = static_cast<int64_t>(static_cast<uint64_t>(acc));
            moe_acc_hi[row] = static_cast<int64_t>(acc >> 64);
        }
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
    __shared__ int32_t s_val[256], s_idx[256];
    const int tid = threadIdx.x;
    int32_t best_v = -2147483647, best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += gridDim.x * 256) {
        int32_t v = logits_q16[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v; s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { blk_max[blockIdx.x] = s_val[0]; blk_idx[blockIdx.x] = s_idx[0]; }
}

__global__ void k_int_argmax_stage2(
    const int32_t* __restrict__ blk_max,
    const int32_t* __restrict__ blk_idx,
    int32_t* __restrict__ d_out_tok,
    int n_blks
) {
    if (threadIdx.x == 0) {
        int32_t best_v = blk_max[0], best_i = blk_idx[0];
        for (int i = 1; i < n_blks; ++i) {
            if (blk_max[i] > best_v) { best_v = blk_max[i]; best_i = blk_idx[i]; }
        }
        *d_out_tok = best_i;
    }
}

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
// 100% Zero-Float Pure-Integer All-`__dp4a` C++/CUDA-Graph Qwen3-MoE Engine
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
    const int8_t*  d_lm_head_q8 = nullptr;
    const int8_t*  d_lm_head_exp = nullptr;
    const int32_t* d_cos_q30 = nullptr;
    const int32_t* d_sin_q30 = nullptr;

    std::vector<const int32_t*> d_in_ln, d_q_norm, d_k_norm, d_post_ln;
    std::vector<const int8_t*>  d_qkv_q8, d_qkv_exp, d_o_q8, d_o_exp, d_gate_q8, d_gate_exp;
    std::vector<int32_t*> d_k_cache, d_v_cache;

    std::vector<const uint8_t*> h_p0_l3, h_p1_l3;
    std::vector<uint8_t*> d_cache_p0, d_cache_p1;
    int64_t mat_fp16 = 0, mat_p0 = 0, mat_ew = 0;
    int64_t stride_p0 = 0, stride_p1 = 0, bytes_p0 = 0, bytes_p1 = 0;

    int32_t *d_h_cur = nullptr, *d_h_norm = nullptr, *d_qkv_buf = nullptr, *d_q_buf = nullptr;
    int32_t *d_attn_out = nullptr, *d_router_logits = nullptr, *d_mid_q16 = nullptr, *d_logits_q16 = nullptr;
    int32_t *d_sel = nullptr, *d_rw_q30 = nullptr, *d_pos = nullptr, *d_tok_id = nullptr, *d_next_tok = nullptr;
    int32_t *d_blk_max = nullptr, *d_blk_idx = nullptr;
    int8_t  *d_x_q8 = nullptr, *d_x_exp = nullptr, *d_attn_q8 = nullptr, *d_attn_exp = nullptr;
    int8_t  *d_mid_q8 = nullptr, *d_mid_exp = nullptr;
    int64_t *d_moe_acc_lo = nullptr, *d_moe_acc_hi = nullptr;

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
        torch::Tensor lm_head_q8, torch::Tensor lm_head_exp,
        torch::Tensor cos_q30, torch::Tensor sin_q30,
        std::vector<torch::Tensor> in_ln,
        std::vector<torch::Tensor> qkv_q8, std::vector<torch::Tensor> qkv_exp,
        std::vector<torch::Tensor> q_norm, std::vector<torch::Tensor> k_norm,
        std::vector<torch::Tensor> o_q8, std::vector<torch::Tensor> o_exp,
        std::vector<torch::Tensor> post_ln,
        std::vector<torch::Tensor> gate_q8, std::vector<torch::Tensor> gate_exp,
        std::vector<torch::Tensor> k_cache, std::vector<torch::Tensor> v_cache,
        int max_seq
    ) : MAX_SEQ(max_seq) {
        L = static_cast<int>(in_ln.size());
        H = static_cast<int>(embed_i16.size(1));
        V = static_cast<int>(lm_head_q8.size(0));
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
        d_lm_head_q8 = lm_head_q8.data_ptr<int8_t>();
        d_lm_head_exp = lm_head_exp.data_ptr<int8_t>();
        d_cos_q30 = cos_q30.data_ptr<int32_t>();
        d_sin_q30 = sin_q30.data_ptr<int32_t>();
        hold_tensors.insert(hold_tensors.end(), {embed_i16, embed_exp, final_norm_q16, lm_head_q8, lm_head_exp, cos_q30, sin_q30});

        d_in_ln.resize(L); d_q_norm.resize(L); d_k_norm.resize(L); d_post_ln.resize(L);
        d_qkv_q8.resize(L); d_qkv_exp.resize(L); d_o_q8.resize(L); d_o_exp.resize(L);
        d_gate_q8.resize(L); d_gate_exp.resize(L); d_k_cache.resize(L); d_v_cache.resize(L);
        for (int l = 0; l < L; ++l) {
            d_in_ln[l] = in_ln[l].data_ptr<int32_t>();
            d_qkv_q8[l] = qkv_q8[l].data_ptr<int8_t>();
            d_qkv_exp[l] = qkv_exp[l].data_ptr<int8_t>();
            d_q_norm[l] = q_norm[l].data_ptr<int32_t>();
            d_k_norm[l] = k_norm[l].data_ptr<int32_t>();
            d_o_q8[l] = o_q8[l].data_ptr<int8_t>();
            d_o_exp[l] = o_exp[l].data_ptr<int8_t>();
            d_post_ln[l] = post_ln[l].data_ptr<int32_t>();
            d_gate_q8[l] = gate_q8[l].data_ptr<int8_t>();
            d_gate_exp[l] = gate_exp[l].data_ptr<int8_t>();
            d_k_cache[l] = k_cache[l].data_ptr<int32_t>();
            d_v_cache[l] = v_cache[l].data_ptr<int32_t>();
            hold_tensors.insert(hold_tensors.end(), {
                in_ln[l], qkv_q8[l], qkv_exp[l], q_norm[l], k_norm[l],
                o_q8[l], o_exp[l], post_ln[l], gate_q8[l], gate_exp[l], k_cache[l], v_cache[l]
            });
        }

        auto oi32 = torch::TensorOptions().dtype(torch::kInt32).device(embed_i16.device());
        auto oi64 = torch::TensorOptions().dtype(torch::kInt64).device(embed_i16.device());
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
        auto t_aq8 = torch::empty({N_Q * HD}, oi8);
        auto t_aexp = torch::empty({(N_Q * HD) / 128}, oi8);
        auto t_mq8 = torch::empty({MAX_TOP_K, N_INTER}, oi8);
        auto t_mexp = torch::empty({MAX_TOP_K, N_INTER / 128}, oi8);
        auto t_malo = torch::zeros({H}, oi64);
        auto t_mahi = torch::zeros({H}, oi64);

        d_h_cur = t_h_cur.data_ptr<int32_t>(); d_h_norm = t_h_norm.data_ptr<int32_t>();
        d_qkv_buf = t_qkv.data_ptr<int32_t>(); d_q_buf = t_q.data_ptr<int32_t>();
        d_attn_out = t_attn.data_ptr<int32_t>(); d_router_logits = t_rlog.data_ptr<int32_t>();
        d_mid_q16 = t_mid.data_ptr<int32_t>(); d_logits_q16 = t_logits.data_ptr<int32_t>();
        d_sel = t_sel.data_ptr<int32_t>(); d_rw_q30 = t_rw.data_ptr<int32_t>();
        d_pos = t_pos.data_ptr<int32_t>(); d_tok_id = t_tok.data_ptr<int32_t>();
        d_next_tok = t_ntok.data_ptr<int32_t>(); d_blk_max = t_bmax.data_ptr<int32_t>();
        d_blk_idx = t_bidx.data_ptr<int32_t>();
        d_x_q8 = t_xq8.data_ptr<int8_t>(); d_x_exp = t_xexp.data_ptr<int8_t>();
        d_attn_q8 = t_aq8.data_ptr<int8_t>(); d_attn_exp = t_aexp.data_ptr<int8_t>();
        d_mid_q8 = t_mq8.data_ptr<int8_t>(); d_mid_exp = t_mexp.data_ptr<int8_t>();
        d_moe_acc_lo = t_malo.data_ptr<int64_t>(); d_moe_acc_hi = t_mahi.data_ptr<int64_t>();

        hold_tensors.insert(hold_tensors.end(), {
            t_h_cur, t_h_norm, t_qkv, t_q, t_attn, t_rlog, t_mid, t_logits,
            t_sel, t_rw, t_pos, t_tok, t_ntok, t_bmax, t_bidx, t_xq8, t_xexp, t_aq8, t_aexp, t_mq8, t_mexp, t_malo, t_mahi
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
            k_int_quant_g128<<<H / 128, 32, 0, compute_stream>>>(d_h_norm, d_x_q8, d_x_exp);
            k_int_dense_dp4a_gemv<false><<<((N_Q + 2 * N_KV) * HD + 3) / 4, 128, 0, compute_stream>>>(
                d_x_q8, d_x_exp, d_qkv_q8[l], d_qkv_exp[l], nullptr, d_qkv_buf, (N_Q + 2 * N_KV) * HD, H);
            k_int_qknorm_rope_kv_append<<<N_Q + 2 * N_KV, 64, 0, compute_stream>>>(
                d_qkv_buf, d_q_norm[l], d_k_norm[l], d_cos_q30, d_sin_q30, d_pos,
                d_q_buf, d_k_cache[l], d_v_cache[l], N_Q, N_KV);
            k_int_gqa_decode_attn<<<N_Q, 128, 0, compute_stream>>>(
                d_q_buf, d_k_cache[l], d_v_cache[l], d_pos, d_attn_out, N_Q, N_KV);
            k_int_quant_g128<<<(N_Q * HD) / 128, 32, 0, compute_stream>>>(d_attn_out, d_attn_q8, d_attn_exp);
            k_int_dense_dp4a_gemv<true><<<(H + 3) / 4, 128, 0, compute_stream>>>(
                d_attn_q8, d_attn_exp, d_o_q8[l], d_o_exp[l], d_h_cur, d_h_cur, H, N_Q * HD);
            k_int_rmsnorm<<<1, 256, 0, compute_stream>>>(d_h_cur, d_post_ln[l], d_h_norm, H);
            k_int_quant_g128<<<H / 128, 32, 0, compute_stream>>>(d_h_norm, d_x_q8, d_x_exp);
            k_int_dense_dp4a_gemv<false><<<128 / 4, 128, 0, compute_stream>>>(
                d_x_q8, d_x_exp, d_gate_q8[l], d_gate_exp[l], nullptr, d_router_logits, 128, H);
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
        k_int_quant_g128<<<H / 128, 32, 0, compute_stream>>>(d_h_norm, d_x_q8, d_x_exp);
        k_int_dense_dp4a_gemv<false><<<(V + 3) / 4, 128, 0, compute_stream>>>(
            d_x_q8, d_x_exp, d_lm_head_q8, d_lm_head_exp, nullptr, d_logits_q16, V, H);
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

    inline void launch_moe_batch(int l, const PureIntExpertBatch& b, int is_first, int is_last) {
        if (b.count <= 0) return;
        dim3 g1(b.count, (N_INTER + 3) / 4);
        k_int_bp_gate_up_silu_sub<<<g1, 128, 0, compute_stream>>>(
            d_x_q8, d_x_exp, d_cache_p0[l], d_cache_p1[l], b, d_mid_q16, N_INTER, H,
            stride_p0, stride_p1, mat_p0, 3 * mat_p0, 3 * mat_p0 + mat_ew, mat_p0);
        k_int_quant_g128<<<b.count * (N_INTER / 128), 32, 0, compute_stream>>>(d_mid_q16, d_mid_q8, d_mid_exp);
        dim3 g2((H + 3) / 4);
        k_int_bp_down_add_sub<<<g2, 128, 0, compute_stream>>>(
            d_mid_q8, d_mid_exp, d_cache_p0[l], d_cache_p1[l], b, d_h_cur, d_moe_acc_lo, d_moe_acc_hi, is_first, is_last, H, N_INTER,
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
                    launch_moe_batch(l, w1, 1, 0);
                    cudaStreamWaitEvent(compute_stream, dma_ev2, 0);
                    launch_moe_batch(l, w2, 0, 1);
                } else {
                    PureIntExpertBatch all{}; all.count = 8;
                    for (int r = 0; r < 8; ++r) {
                        all.slots[r] = r; all.rw_q30[r] = h_rw_pin[r]; all.use_s2[r] = (r < k_hi) ? 1 : 0;
                    }
                    launch_moe_batch(l, all, 1, 1);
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
                if (hits.count > 0) launch_moe_batch(l, hits, 1, misses.count == 0 ? 1 : 0);
                if (misses.count > 0) {
                    if (use_dual_stream) cudaStreamWaitEvent(compute_stream, dma_ev1, 0);
                    launch_moe_batch(l, misses, hits.count == 0 ? 1 : 0, 1);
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
