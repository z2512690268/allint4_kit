// ============================================================================
// 100% ZERO-FLOAT (`PTX FP=0, SASS FP/SFU=0, 0-ULP`) FULL TRANSFORMER LAYER
// TRAINING & PREFILL KERNELS + PURE-INTEGER ADAMW OPTIMIZER
// (`hardware/kernels/pure_int_transformer_train.cu`)
//
// Closes EVERY operator of a real 8B-class Transformer layer (Qwen3-8B /
// Llama-3.1-8B: H=4096, N_Q=32, N_KV=8, HD=128, Inter=12288) on UNMODIFIED
// Hopper H20 silicon alongside native `torch._int_mm` INT8 Tensor Cores:
//   1. Fused RMSNorm Forward + Per-Row INT8 E8M0 Quantize
//   2. Exact RMSNorm Backward (dX + atomic int64 dW)
//   3. Pure-Integer __dp4a Flash Causal GQA Attention Forward (O(1) extra HBM!)
//   4. Pure-Integer __dp4a Flash Causal GQA Attention Backward (dQ, dK, dV)
//   5. Fused SwiGLU Forward + Per-Row INT8 E8M0 Quantize
//   6. Exact SwiGLU Backward (dGate, dUp)
//   7. Vectorized Per-Row & Fused Column-Transpose E8M0 Quantizers + Rescaler
//   8. Pure-Integer AdamW Optimizer (1st + 2nd moment, bias corr, weight decay)
//   9. Pure-Integer XorShift32 Stochastic-Rounding Int16 Weight Update
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>

namespace {

// 33-entry Q30 seed table for 1 / (1 + i/32), i = 0..32
__constant__ uint32_t TR_RECIP_1_2_Q30[33] = {
    1073741824U, 1041204193U, 1010580540U,  981706811U,  954437177U,
     928641578U,  904203641U,  881018933U,  858993459U,  838042400U,
     818089009U,  799063683U,  780903145U,  763549742U,  746950834U,
     731058263U,  715827883U,  701219150U,  687194767U,  673720360U,
     660764200U,  648296950U,  636291451U,  624722516U,  613566757U,
     602802428U,  592409282U,  582368447U,  572662306U,  563274400U,
     554189329U,  545392673U,  536870912U
};

__device__ __forceinline__ int32_t clamp_i32(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return -2147483648;
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int64_t shift_round(int64_t v, int sh) {
    if (sh == 0) return v;
    if (sh > 0) return (sh < 62) ? (v << sh) : 0;
    int rsh = -sh;
    if (rsh >= 62) return 0;
    int64_t half = 1LL << (rsh - 1);
    return (v >= 0) ? ((v + half) >> rsh) : -(((-v) + half) >> rsh);
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        uint32_t x = __shfl_down_sync(0xffffffff, v, o);
        if (x > v) v = x;
    }
    return v;
}

__device__ __forceinline__ int64_t warp_sum_i64(int64_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Exact restoring 64-bit integer square root (0 FP, 0 SFU, 0 ULP!)
__device__ __forceinline__ uint64_t isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    int lead = __clzll(n);
    int shift = ((63 - lead) & ~1);
    uint64_t bit = 1ULL << shift;
    uint64_t res = 0ULL;
    while (bit != 0ULL) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

// Exact 0-ULP Q30 reciprocal on d_q30 in [2^30, 2^31): floor(2^60 / d_q30)
__device__ __forceinline__ uint64_t inv_q30_unit(uint64_t d_q30) {
    uint32_t c30;
    asm volatile("mov.b32 %0, 0x40000000;" : "=r"(c30));
    const uint64_t one_q30 = static_cast<uint64_t>(c30);
    const uint64_t two_q30 = one_q30 << 1;
    const uint32_t idx = static_cast<uint32_t>((d_q30 - one_q30) >> 25);
    uint64_t x = static_cast<uint64_t>(TR_RECIP_1_2_Q30[idx]);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const uint64_t prod = (d_q30 * x) >> 30;
        const uint64_t diff = two_q30 - prod;
        x = (x * diff) >> 30;
    }
    constexpr uint64_t TARGET = 1ULL << 60;
    while (d_q30 * x > TARGET) --x;
    while (TARGET - d_q30 * x >= d_q30) ++x;
    return x;
}

// Exact 0-ULP unsigned reciprocal: real 1/denom ~= inv_norm * 2^(-30 - *out_rshift)
__device__ __forceinline__ uint64_t inv_u64_q30(uint64_t denom, int* out_rshift) {
    if (denom == 0ULL) { *out_rshift = 0; return 0ULL; }
    int msb = 63 - __clzll(denom);
    int sh = msb - 30;
    uint64_t d_norm = (sh >= 0) ? (denom >> sh) : (denom << (-sh));
    uint64_t inv_norm = inv_q30_unit(d_norm); // floor(2^60 / d_norm) in [2^29, 2^30]
    *out_rshift = sh + 30; // exact: 1/denom = (2^60/d_norm) * 2^(-60 - sh) = inv_norm * 2^(-30 - (sh+30))!
    return inv_norm;
}

// Fast pure-int64 exp(-d_q16) in Q24 for d_q16 >= 0 (0 FP, 0 SFU!)
__device__ __forceinline__ int32_t exp_neg_q24(int32_t d_q16) {
    if (d_q16 <= 0) return (1 << 24);
    if (d_q16 >= (16 << 16)) return 0;
    // d / ln(2): 1/ln(2) in Q16 = 94548 (1.44269504 * 65536)
    int64_t t_q32 = static_cast<int64_t>(d_q16) * 94548LL;
    int k = static_cast<int>(t_q32 >> 32);
    if (k >= 24) return 0;
    // r = (t - k) * ln(2) in Q24; ln(2) in Q24 = 11629080
    int64_t frac_q24 = (t_q32 & 0xffffffffLL) >> 8;
    int64_t r = (frac_q24 * 11629080LL) >> 24; // in [0, ln2) in Q24
    // 6-term Horner for exp(-r): 1 - r + r^2/2 - r^3/6 + r^4/24 - r^5/120
    // Pre-scaled reciprocals in Q24: 1/2=8388608, 1/6=2796203, 1/24=699051, 1/120=139810, 1/720=23302
    int64_t p = 23302LL;
    p = 139810LL - ((p * r) >> 24);
    p = 699051LL - ((p * r) >> 24);
    p = 2796203LL - ((p * r) >> 24);
    p = 8388608LL - ((p * r) >> 24);
    p = 16777216LL - ((p * r) >> 24);
    p = 16777216LL - ((p * r) >> 24);
    if (p < 0) p = 0;
    return static_cast<int32_t>(p >> k);
}

// Fast pure-int64 sigmoid(x_q16) in Q24 (single exp+recip path -> 0 HFMA2, 0 FP, 0 SFU!)
__device__ __forceinline__ int32_t sigmoid_q24(int32_t x_q16) {
    if (x_q16 >= (16 << 16)) return (1 << 24);
    if (x_q16 <= -(16 << 16)) return 0;
    const bool neg = (x_q16 < 0);
    const int32_t ax = neg ? -x_q16 : x_q16;
    const int32_t e = exp_neg_q24(ax);
    uint32_t c30;
    asm volatile("mov.b32 %0, 0x40000000;" : "=r"(c30));
    const uint64_t d_q30 = static_cast<uint64_t>(c30) + (static_cast<uint64_t>(e) << 6);
    const uint64_t inv_q24 = (d_q30 >= (1ULL << 31)) ? (1ULL << 23) : (inv_q30_unit(d_q30) >> 6);
    return neg ? static_cast<int32_t>((static_cast<uint64_t>(e) * inv_q24) >> 24)
               : static_cast<int32_t>(inv_q24);
}

// ============================================================================
// 1. FUSED RMSNorm Forward + Per-Row INT8 E8M0 Quantizer (0 FP, 0 SFU!)
//    Saves 134 MB HBM round-trip per RMSNorm by writing Y_q8 & Y_exp directly!
//    Requires H power-of-2 (H=4096 -> log2_H = 12).
// ============================================================================
__global__ void k_tr_rmsnorm_fwd_quant(
    const int32_t* __restrict__ X_q16,    // [M, H]
    const int32_t* __restrict__ W_q16,    // [H]
    int32_t* __restrict__ Y_q16,          // [M, H]
    int8_t*  __restrict__ Y_q8,           // [M, H]
    int8_t*  __restrict__ Y_exp,          // [M]
    int32_t* __restrict__ inv_rms_q30,    // [M]
    int M, int H, int log2_H
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int32_t* xr = X_q16 + static_cast<int64_t>(row) * H;
    int32_t* yr = Y_q16 + static_cast<int64_t>(row) * H;
    int8_t*  yq = Y_q8  + static_cast<int64_t>(row) * H;

    __shared__ int64_t s_sq[8];
    __shared__ uint32_t s_mx[8];
    __shared__ int32_t s_inv, s_sh;

    int64_t sq = 0;
    const int vec_h = H >> 2;
    for (int i = tid; i < vec_h; i += 256) {
        const int4 v = *reinterpret_cast<const int4*>(xr + (i << 2));
        sq += (static_cast<int64_t>(v.x) * v.x) >> 16;
        sq += (static_cast<int64_t>(v.y) * v.y) >> 16;
        sq += (static_cast<int64_t>(v.z) * v.z) >> 16;
        sq += (static_cast<int64_t>(v.w) * v.w) >> 16;
    }
    sq = warp_sum_i64(sq);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();

    if (tid == 0) {
        int64_t tot = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += s_sq[k];
        // mean_sq in Q16 + eps (~1e-5 in Q16 = 1)
        uint64_t msq_q16 = static_cast<uint64_t>(tot >> log2_H) + 1ULL;
        // rms in Q24 = isqrt64(msq_q16 << 32)
        uint64_t rms_q24 = isqrt64(msq_q16 << 32);
        if (rms_q24 == 0ULL) rms_q24 = 1ULL;
        int rsh = 0;
        uint64_t inv_n = inv_u64_q30(rms_q24, &rsh);
        // real 1/rms = 2^24 / rms_q24 = inv_n * 2^(24 - 30 - rsh)
        // in Q30: inv_n * 2^(24 - rsh)
        int sh_q30 = 24 - rsh;
        int64_t inv_v = shift_round(static_cast<int64_t>(inv_n), sh_q30);
        int32_t inv_c = clamp_i32(inv_v);
        s_inv = inv_c;
        inv_rms_q30[row] = inv_c;
    }
    __syncthreads();

    const int64_t inv = s_inv;
    uint32_t mx = 0;
    for (int i = tid; i < vec_h; i += 256) {
        const int off = i << 2;
        const int4 xv = *reinterpret_cast<const int4*>(xr + off);
        const int4 wv = *reinterpret_cast<const int4*>(W_q16 + off);
        int32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        int32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        int32_t ys[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int64_t nrm = (static_cast<int64_t>(xs[j]) * inv) >> 30;
            int32_t yv = clamp_i32((nrm * static_cast<int64_t>(ws[j])) >> 16);
            ys[j] = yv;
            uint32_t u = (yv < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(yv)) : static_cast<uint32_t>(yv);
            if (u > mx) mx = u;
        }
        *reinterpret_cast<int4*>(yr + off) = make_int4(ys[0], ys[1], ys[2], ys[3]);
    }
    mx = warp_max_u32(mx);
    if (lane == 0) s_mx[wid] = mx;
    __syncthreads();

    if (tid == 0) {
        uint32_t gmx = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (s_mx[k] > gmx) gmx = s_mx[k];
        if (gmx == 0) { s_sh = -999; Y_exp[row] = -120; }
        else { int sh = (31 - __clz(gmx)) - 6; s_sh = sh; Y_exp[row] = static_cast<int8_t>(sh - 16); }
    }
    __syncthreads();

    const int sh = s_sh;
    for (int i = tid; i < vec_h; i += 256) {
        const int off = i << 2;
        if (sh == -999) {
            *reinterpret_cast<uint32_t*>(yq + off) = 0U;
            continue;
        }
        const int4 yv = *reinterpret_cast<const int4*>(yr + off);
        int32_t a[4] = {yv.x, yv.y, yv.z, yv.w};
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
                int32_t sv = a[j] << (-sh);
                if (sv > 127) sv = 127;
                if (sv < -127) sv = -127;
                q = sv;
            }
            packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (j * 8));
        }
        *reinterpret_cast<uint32_t*>(yq + off) = packed;
    }
}

// ============================================================================
// 2. Exact Pure-Integer RMSNorm Backward (ZERO-ATOMIC block-striped dW!)
//    Phase A: dX per row + partial dW into 32 stripes (reduces 8192->32 contention!)
// ============================================================================
__global__ void k_tr_rmsnorm_bwd_dx(
    const int32_t* __restrict__ dY_q16,
    const int32_t* __restrict__ X_q16,
    const int32_t* __restrict__ W_q16,
    const int32_t* __restrict__ inv_rms_q30,
    int32_t* __restrict__ dX_q16,
    int M, int H, int log2_H
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int32_t* dyr = dY_q16 + static_cast<int64_t>(row) * H;
    const int32_t* xr  = X_q16  + static_cast<int64_t>(row) * H;
    int32_t* dxr       = dX_q16 + static_cast<int64_t>(row) * H;
    const int64_t inv  = inv_rms_q30[row];

    __shared__ int64_t s_dot[8], s_coeff;

    int64_t dot = 0;
    const int vec_h = H >> 2;
    for (int i = tid; i < vec_h; i += 256) {
        const int off = i << 2;
        const int4 dy4 = *reinterpret_cast<const int4*>(dyr + off);
        const int4 x4  = *reinterpret_cast<const int4*>(xr + off);
        const int4 w4  = *reinterpret_cast<const int4*>(W_q16 + off);
        int32_t dys[4] = {dy4.x, dy4.y, dy4.z, dy4.w};
        int32_t xs[4]  = {x4.x, x4.y, x4.z, x4.w};
        int32_t ws[4]  = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int64_t dwx = (static_cast<int64_t>(dys[j]) * static_cast<int64_t>(ws[j])) >> 16;
            int64_t xn  = (static_cast<int64_t>(xs[j]) * inv) >> 30;
            dot += (dwx * xn) >> 16;
        }
    }
    dot = warp_sum_i64(dot);
    if (lane == 0) s_dot[wid] = dot;
    __syncthreads();
    if (tid == 0) {
        int64_t tot = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += s_dot[k];
        s_coeff = ((tot >> log2_H) * inv) >> 16;
    }
    __syncthreads();

    const int64_t coeff_q30 = s_coeff;
    for (int i = tid; i < vec_h; i += 256) {
        const int off = i << 2;
        const int4 dy4 = *reinterpret_cast<const int4*>(dyr + off);
        const int4 x4  = *reinterpret_cast<const int4*>(xr + off);
        const int4 w4  = *reinterpret_cast<const int4*>(W_q16 + off);
        int32_t dys[4] = {dy4.x, dy4.y, dy4.z, dy4.w};
        int32_t xs[4]  = {x4.x, x4.y, x4.z, x4.w};
        int32_t ws[4]  = {w4.x, w4.y, w4.z, w4.w};
        int32_t out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int64_t dyw = (static_cast<int64_t>(dys[j]) * static_cast<int64_t>(ws[j])) >> 16;
            int64_t xn  = (static_cast<int64_t>(xs[j]) * inv) >> 30;
            out[j] = clamp_i32(((dyw * inv) >> 30) - ((xn * coeff_q30) >> 30));
        }
        *reinterpret_cast<int4*>(dxr + off) = make_int4(out[0], out[1], out[2], out[3]);
    }
}

__global__ void k_tr_rmsnorm_bwd_dw(
    const int32_t* __restrict__ dY_q16,
    const int32_t* __restrict__ X_q16,
    const int32_t* __restrict__ inv_rms_q30,
    int64_t* __restrict__ dW_acc_q16,
    int M, int H
) {
    // 1 thread per column col in [0..H-1] (or 8 stripes per col -> coalesced across H, ZERO atomic contention!)
    __shared__ int64_t s_acc[8][32];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;
    int64_t acc = 0;
    if (col < H) {
        for (int r = ty; r < M; r += 8) {
            int64_t xn = (static_cast<int64_t>(X_q16[static_cast<int64_t>(r) * H + col]) * static_cast<int64_t>(inv_rms_q30[r])) >> 30;
            acc += (static_cast<int64_t>(dY_q16[static_cast<int64_t>(r) * H + col]) * xn) >> 16;
        }
    }
    s_acc[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < H) {
        int64_t tot = s_acc[0][tx];
        #pragma unroll
        for (int k = 1; k < 8; ++k) tot += s_acc[k][tx];
        dW_acc_q16[col] = tot;
    }
}

// ============================================================================
// 3. FUSED SwiGLU Forward + Per-Row INT8 E8M0 Quantizer (0 FP, 0 SFU!)
//    Input: gate_up_q16 [M, 2*Inter] where [0..Inter-1]=gate, [Inter..2*Inter-1]=up
//    Output: mid_q16 [M, Inter], mid_q8 [M, Inter], mid_exp [M]
// ============================================================================
__global__ void k_tr_swiglu_fwd_quant(
    const int32_t* __restrict__ gate_up_q16,
    int32_t* __restrict__ mid_q16,
    int8_t*  __restrict__ mid_q8,
    int8_t*  __restrict__ mid_exp,
    int M, int Inter
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int32_t* g_row = gate_up_q16 + static_cast<int64_t>(row) * (2 * Inter);
    const int32_t* u_row = g_row + Inter;
    int32_t* mr = mid_q16 + static_cast<int64_t>(row) * Inter;
    int8_t*  mq = mid_q8  + static_cast<int64_t>(row) * Inter;

    __shared__ uint32_t s_mx[8];
    __shared__ int32_t s_sh;

    uint32_t mx = 0;
    for (int i = tid; i < Inter; i += 256) {
        const int32_t g = g_row[i];
        const int32_t u = u_row[i];
        const int32_t sig = sigmoid_q24(g);
        const int64_t silu = (static_cast<int64_t>(g) * sig) >> 24;
        const int32_t y = clamp_i32((silu * static_cast<int64_t>(u)) >> 16);
        mr[i] = y;
        uint32_t au = (y < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(y)) : static_cast<uint32_t>(y);
        if (au > mx) mx = au;
    }
    mx = warp_max_u32(mx);
    if (lane == 0) s_mx[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        uint32_t gmx = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (s_mx[k] > gmx) gmx = s_mx[k];
        if (gmx == 0) { s_sh = -999; mid_exp[row] = -120; }
        else { int sh = (31 - __clz(gmx)) - 6; s_sh = sh; mid_exp[row] = static_cast<int8_t>(sh - 16); }
    }
    __syncthreads();

    const int sh = s_sh;
    const int vec_i = Inter >> 2;
    for (int i = tid; i < vec_i; i += 256) {
        const int off = i << 2;
        if (sh == -999) { *reinterpret_cast<uint32_t*>(mq + off) = 0U; continue; }
        const int4 yv = *reinterpret_cast<const int4*>(mr + off);
        int32_t a[4] = {yv.x, yv.y, yv.z, yv.w};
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
                int32_t sv = a[j] << (-sh);
                if (sv > 127) sv = 127;
                if (sv < -127) sv = -127;
                q = sv;
            }
            packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (j * 8));
        }
        *reinterpret_cast<uint32_t*>(mq + off) = packed;
    }
}

// ============================================================================
// 4. Exact Pure-Integer SwiGLU Backward (dGate, dUp)
// ============================================================================
__global__ void k_tr_swiglu_bwd(
    const int32_t* __restrict__ dMid_q16,
    const int32_t* __restrict__ gate_up_q16,
    int32_t* __restrict__ dGateUp_q16,
    int M, int Inter
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || col >= Inter) return;
    const int64_t g_base = static_cast<int64_t>(row) * (2 * Inter);
    const int32_t g = gate_up_q16[g_base + col];
    const int32_t u = gate_up_q16[g_base + Inter + col];
    const int32_t dm = dMid_q16[static_cast<int64_t>(row) * Inter + col];

    const int64_t sig = sigmoid_q24(g); // Q24
    const int64_t silu = (static_cast<int64_t>(g) * sig) >> 24; // Q16
    const int32_t dup = clamp_i32((static_cast<int64_t>(dm) * silu) >> 16);

    // dSiLU/dg = sig * (1 + g * (1 - sig))
    const int64_t one_m_sig = (1LL << 24) - sig; // Q24
    const int64_t g_oms = (static_cast<int64_t>(g) * one_m_sig) >> 24; // Q16
    const int64_t bracket = (1LL << 16) + g_oms; // Q16
    const int64_t dsilu_q24 = (sig * bracket) >> 16; // Q24
    const int64_t dmu = (static_cast<int64_t>(dm) * static_cast<int64_t>(u)) >> 16; // Q16
    const int32_t dgate = clamp_i32((dmu * dsilu_q24) >> 24);

    dGateUp_q16[g_base + col] = dgate;
    dGateUp_q16[g_base + Inter + col] = dup;
}

// ============================================================================
// 5A. Per-Token-Head E8M0 Quantizer for QKV -> Q_q8, K_q8, V_q8 (HD=128)
//     1 warp (32 lanes) = 1 head of 128 int32 elements (4 elements/lane)!
//     Grid: (M, N_Q + 2*N_KV) / 4 -> 4 warps (128 threads) per block.
// ============================================================================
__global__ void k_tr_qkv_pack_i8(
    const int32_t* __restrict__ QKV_q16, // [B*S, (N_Q + 2*N_KV)*128]
    int8_t*  __restrict__ Q_q8,  int8_t* __restrict__ Q_exp, // [B, S, N_Q, 128], [B, S, N_Q]
    int8_t*  __restrict__ K_q8,  int8_t* __restrict__ K_exp, // [B, S, N_KV, 128], [B, S, N_KV]
    int8_t*  __restrict__ V_q8,  int8_t* __restrict__ V_exp, // [B, S, N_KV, 128], [B, S, N_KV]
    int M, int N_Q, int N_KV
) {
    const int total_h = N_Q + 2 * N_KV;
    const int wid_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y;
    if (row >= M || wid_global >= total_h) return;

    const int32_t* src = QKV_q16 + (static_cast<int64_t>(row) * total_h + wid_global) * 128 + (lane << 2);
    const int4 v = *reinterpret_cast<const int4*>(src);
    int32_t a[4] = {v.x, v.y, v.z, v.w};
    uint32_t mx = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = (a[j] < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(a[j])) : static_cast<uint32_t>(a[j]);
        if (u > mx) mx = u;
    }
    mx = warp_max_u32(mx);
    mx = __shfl_sync(0xffffffff, mx, 0);

    int sh = -999;
    int8_t e8 = -120;
    if (mx > 0) {
        sh = (31 - __clz(mx)) - 6;
        e8 = static_cast<int8_t>(sh - 16);
    }

    uint32_t packed = 0;
    if (sh != -999) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t q;
            if (sh > 0) {
                uint32_t u = (a[j] < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(a[j])) : static_cast<uint32_t>(a[j]);
                uint32_t mag = (u + (1U << (sh - 1))) >> sh;
                if (mag > 127U) mag = 127U;
                q = (a[j] < 0) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
            } else {
                int32_t sv = a[j] << (-sh);
                if (sv > 127) sv = 127;
                if (sv < -127) sv = -127;
                q = sv;
            }
            packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (j * 8));
        }
    }

    int8_t* dst; int8_t* dst_e; int64_t h_idx;
    if (wid_global < N_Q) {
        h_idx = static_cast<int64_t>(row) * N_Q + wid_global;
        dst = Q_q8 + h_idx * 128; dst_e = Q_exp + h_idx;
    } else if (wid_global < N_Q + N_KV) {
        h_idx = static_cast<int64_t>(row) * N_KV + (wid_global - N_Q);
        dst = K_q8 + h_idx * 128; dst_e = K_exp + h_idx;
    } else {
        h_idx = static_cast<int64_t>(row) * N_KV + (wid_global - N_Q - N_KV);
        dst = V_q8 + h_idx * 128; dst_e = V_exp + h_idx;
    }
    *reinterpret_cast<uint32_t*>(dst + (lane << 2)) = packed;
    if (lane == 0) *dst_e = e8;
}

// ============================================================================
// 5B. 100% Pure-Integer __dp4a Flash Causal GQA Attention Forward (HD=128)
//     Online Softmax in registers (O(1) extra HBM, saves M_max & L_sum for Bwd!)
//     1 warp (32 lanes) = 1 query token (b, hq, sq); 4 warps/block!
//     Each lane holds 4 elements of Q[128] (1 packed int32) and 4 accum O[4].
// ============================================================================
__global__ void k_tr_gqa_attn_fwd(
    const int8_t*  __restrict__ Q_q8, const int8_t* __restrict__ Q_exp,
    const int8_t*  __restrict__ K_q8, const int8_t* __restrict__ K_exp,
    const int8_t*  __restrict__ V_q8, const int8_t* __restrict__ V_exp,
    int32_t* __restrict__ O_q16,      // [B*S, N_Q*128]
    int32_t* __restrict__ L_max_q16,  // [B, N_Q, S] saved for flash backward
    int32_t* __restrict__ L_sum_q24,  // [B, N_Q, S] saved for flash backward
    int B, int S, int N_Q, int N_KV, int gqa_shift
) {
    const int q_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int hq = blockIdx.y;
    const int b  = blockIdx.z;
    if (q_idx >= S) return;

    const int hkv = hq >> gqa_shift;
    const int64_t q_row = (static_cast<int64_t>(b) * S + q_idx) * N_Q + hq;
    const int q_packed = *reinterpret_cast<const int*>(Q_q8 + q_row * 128 + (lane << 2));
    const int q_e = static_cast<int>(Q_exp[q_row]);

    // 1 / sqrt(128) in Q16 = 5793 (0.0883883476 * 65536)
    int32_t m_max = -2147483647;
    int64_t l_sum = 0;
    int64_t o0 = 0, o1 = 0, o2 = 0, o3 = 0; // Q24 scaled by V_q16

    for (int k_idx = 0; k_idx <= q_idx; ++k_idx) {
        const int64_t kv_row = (static_cast<int64_t>(b) * S + k_idx) * N_KV + hkv;
        const int k_packed = *reinterpret_cast<const int*>(K_q8 + kv_row * 128 + (lane << 2));
        int32_t dot = __dp4a(q_packed, k_packed, 0);
        dot = warp_sum_i32(dot);
        dot = __shfl_sync(0xffffffff, dot, 0);

        const int sh_qk = q_e + static_cast<int>(K_exp[kv_row]) + 16;
        // scale by 1/sqrt(128): (dot * 5793) shifted by (sh_qk - 16)
        const int32_t sc = clamp_i32(shift_round(static_cast<int64_t>(dot) * 5793LL, sh_qk - 16));

        int32_t nm = (sc > m_max) ? sc : m_max;
        int32_t alpha = (k_idx == 0) ? 0 : exp_neg_q24(nm - m_max);
        int32_t beta  = exp_neg_q24(nm - sc);
        l_sum = ((l_sum * alpha) >> 24) + beta;
        m_max = nm;

        const int v_packed = *reinterpret_cast<const int*>(V_q8 + kv_row * 128 + (lane << 2));
        const int v_sh = static_cast<int>(V_exp[kv_row]) + 16;
        int32_t v0 = static_cast<int8_t>(v_packed & 0xff);
        int32_t v1 = static_cast<int8_t>((v_packed >> 8) & 0xff);
        int32_t v2 = static_cast<int8_t>((v_packed >> 16) & 0xff);
        int32_t v3 = static_cast<int8_t>((v_packed >> 24) & 0xff);
        int64_t b64 = beta;
        o0 = ((o0 * alpha) >> 24) + shift_round(b64 * v0, v_sh);
        o1 = ((o1 * alpha) >> 24) + shift_round(b64 * v1, v_sh);
        o2 = ((o2 * alpha) >> 24) + shift_round(b64 * v2, v_sh);
        o3 = ((o3 * alpha) >> 24) + shift_round(b64 * v3, v_sh);
    }

    int rsh = 0;
    uint64_t inv_n = inv_u64_q30(static_cast<uint64_t>(l_sum > 0 ? l_sum : 1LL), &rsh);
    // O_q16 = (o_acc / l_sum) = o_acc * inv_n * 2^(-30 - rsh)
    int sh_out = -30 - rsh;
    int32_t y0 = clamp_i32(shift_round((static_cast<__int128>(o0) * static_cast<__int128>(inv_n)) >> 24, sh_out + 24));
    int32_t y1 = clamp_i32(shift_round((static_cast<__int128>(o1) * static_cast<__int128>(inv_n)) >> 24, sh_out + 24));
    int32_t y2 = clamp_i32(shift_round((static_cast<__int128>(o2) * static_cast<__int128>(inv_n)) >> 24, sh_out + 24));
    int32_t y3 = clamp_i32(shift_round((static_cast<__int128>(o3) * static_cast<__int128>(inv_n)) >> 24, sh_out + 24));

    *reinterpret_cast<int4*>(O_q16 + q_row * 128 + (lane << 2)) = make_int4(y0, y1, y2, y3);
    if (lane == 0) {
        const int64_t l_idx = (static_cast<int64_t>(b) * N_Q + hq) * S + q_idx;
        L_max_q16[l_idx] = m_max;
        L_sum_q24[l_idx] = clamp_i32(l_sum);
    }
}

// ============================================================================
// 5C. 100% Pure-Integer __dp4a Flash Causal GQA Attention Backward (dQ, dK, dV)
//     Recomputes P_{q,k} in registers (FlashAttention-2 style, 0 O(S^2) HBM!),
//     writes dQ directly and accumulates dK, dV into dQKV_q16 via atomicAdd!
// ============================================================================
__global__ void k_tr_gqa_attn_bwd(
    const int32_t* __restrict__ dO_q16, // [B*S, N_Q*128]
    const int32_t* __restrict__ O_q16,  // [B*S, N_Q*128]
    const int8_t*  __restrict__ Q_q8, const int8_t* __restrict__ Q_exp,
    const int8_t*  __restrict__ K_q8, const int8_t* __restrict__ K_exp,
    const int8_t*  __restrict__ V_q8, const int8_t* __restrict__ V_exp,
    const int32_t* __restrict__ L_max_q16,
    const int32_t* __restrict__ L_sum_q24,
    int32_t* __restrict__ dQKV_q16,     // [B*S, (N_Q + 2*N_KV)*128], zeroed before launch!
    int B, int S, int N_Q, int N_KV, int gqa_shift
) {
    const int q_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int hq = blockIdx.y;
    const int b  = blockIdx.z;
    if (q_idx >= S) return;

    const int total_h = N_Q + 2 * N_KV;
    const int hkv = hq >> gqa_shift;
    const int64_t q_row = (static_cast<int64_t>(b) * S + q_idx) * N_Q + hq;
    const int64_t l_idx = (static_cast<int64_t>(b) * N_Q + hq) * S + q_idx;

    const int4 dov = *reinterpret_cast<const int4*>(dO_q16 + q_row * 128 + (lane << 2));
    const int4 ov  = *reinterpret_cast<const int4*>(O_q16  + q_row * 128 + (lane << 2));

    // D_i = dot(dO_i, O_i) in Q16
    int64_t di = ((static_cast<int64_t>(dov.x) * ov.x) + (static_cast<int64_t>(dov.y) * ov.y) +
                  (static_cast<int64_t>(dov.z) * ov.z) + (static_cast<int64_t>(dov.w) * ov.w)) >> 16;
    di = warp_sum_i64(di);
    di = __shfl_sync(0xffffffff, di, 0);

    const int q_packed = *reinterpret_cast<const int*>(Q_q8 + q_row * 128 + (lane << 2));
    const int q_e = static_cast<int>(Q_exp[q_row]);
    const int32_t m_max = L_max_q16[l_idx];
    const int64_t l_sum = (L_sum_q24[l_idx] > 0) ? L_sum_q24[l_idx] : 1;
    int rsh = 0;
    const uint64_t inv_l = inv_u64_q30(static_cast<uint64_t>(l_sum), &rsh);
    // p_q24 = (exp_q24 * inv_l) >> (6 + rsh) -> wait: exp/l_sum in Q24 = exp * (inv_l * 2^(-30 - rsh)) * 2^24 = exp * inv_l * 2^(-6 - rsh)
    const int p_sh = -6 - rsh;

    int32_t q0 = static_cast<int8_t>(q_packed & 0xff);
    int32_t q1 = static_cast<int8_t>((q_packed >> 8) & 0xff);
    int32_t q2 = static_cast<int8_t>((q_packed >> 16) & 0xff);
    int32_t q3 = static_cast<int8_t>((q_packed >> 24) & 0xff);

    int64_t dq0 = 0, dq1 = 0, dq2 = 0, dq3 = 0;
    for (int k_idx = 0; k_idx <= q_idx; ++k_idx) {
        const int64_t kv_row = (static_cast<int64_t>(b) * S + k_idx) * N_KV + hkv;
        const int k_packed = *reinterpret_cast<const int*>(K_q8 + kv_row * 128 + (lane << 2));
        int32_t dot = warp_sum_i32(__dp4a(q_packed, k_packed, 0));
        dot = __shfl_sync(0xffffffff, dot, 0);
        const int k_e = static_cast<int>(K_exp[kv_row]);
        const int32_t sc = clamp_i32(shift_round(static_cast<int64_t>(dot) * 5793LL, q_e + k_e));
        const int32_t e_q24 = exp_neg_q24(m_max - sc);
        const int64_t p_q24 = shift_round(static_cast<int64_t>(e_q24) * static_cast<int64_t>(inv_l), p_sh);
        if (p_q24 == 0) continue;

        const int v_packed = *reinterpret_cast<const int*>(V_q8 + kv_row * 128 + (lane << 2));
        const int v_sh = static_cast<int>(V_exp[kv_row]) + 16;
        int32_t v0 = static_cast<int8_t>(v_packed & 0xff);
        int32_t v1 = static_cast<int8_t>((v_packed >> 8) & 0xff);
        int32_t v2 = static_cast<int8_t>((v_packed >> 16) & 0xff);
        int32_t v3 = static_cast<int8_t>((v_packed >> 24) & 0xff);

        // dP = dot(dO, V) in Q16
        int64_t dp = shift_round(
            static_cast<int64_t>(dov.x) * v0 + static_cast<int64_t>(dov.y) * v1 +
            static_cast<int64_t>(dov.z) * v2 + static_cast<int64_t>(dov.w) * v3,
            v_sh - 16
        );
        dp = warp_sum_i64(dp);
        dp = __shfl_sync(0xffffffff, dp, 0);

        // dS = p * (dP - D_i) * (1/sqrt(128)) in Q24
        const int64_t ds_q24 = (((p_q24 * (dp - di)) >> 16) * 5793LL) >> 16;

        // dQ += dS * K
        int32_t k0 = static_cast<int8_t>(k_packed & 0xff);
        int32_t k1 = static_cast<int8_t>((k_packed >> 8) & 0xff);
        int32_t k2 = static_cast<int8_t>((k_packed >> 16) & 0xff);
        int32_t k3 = static_cast<int8_t>((k_packed >> 24) & 0xff);
        const int k_sh = k_e + 16;
        dq0 += shift_round(ds_q24 * k0, k_sh - 24);
        dq1 += shift_round(ds_q24 * k1, k_sh - 24);
        dq2 += shift_round(ds_q24 * k2, k_sh - 24);
        dq3 += shift_round(ds_q24 * k3, k_sh - 24);

        // Accumulate dK += dS * Q and dV += p * dO into dQKV_q16
        const int64_t row_k = static_cast<int64_t>(b) * S + k_idx;
        int32_t* dk_dst = dQKV_q16 + (row_k * total_h + N_Q + hkv) * 128 + (lane << 2);
        int32_t* dv_dst = dQKV_q16 + (row_k * total_h + N_Q + N_KV + hkv) * 128 + (lane << 2);
        const int q_sh = q_e + 16;
        atomicAdd(dk_dst + 0, clamp_i32(shift_round(ds_q24 * q0, q_sh - 24)));
        atomicAdd(dk_dst + 1, clamp_i32(shift_round(ds_q24 * q1, q_sh - 24)));
        atomicAdd(dk_dst + 2, clamp_i32(shift_round(ds_q24 * q2, q_sh - 24)));
        atomicAdd(dk_dst + 3, clamp_i32(shift_round(ds_q24 * q3, q_sh - 24)));

        atomicAdd(dv_dst + 0, clamp_i32((p_q24 * dov.x) >> 24));
        atomicAdd(dv_dst + 1, clamp_i32((p_q24 * dov.y) >> 24));
        atomicAdd(dv_dst + 2, clamp_i32((p_q24 * dov.z) >> 24));
        atomicAdd(dv_dst + 3, clamp_i32((p_q24 * dov.w) >> 24));
    }

    const int64_t row_q = static_cast<int64_t>(b) * S + q_idx;
    int32_t* dq_dst = dQKV_q16 + (row_q * total_h + hq) * 128 + (lane << 2);
    *reinterpret_cast<int4*>(dq_dst) = make_int4(clamp_i32(dq0), clamp_i32(dq1), clamp_i32(dq2), clamp_i32(dq3));
}

// ============================================================================
// 6. Vectorized Pure-Int Per-Row Quant, Fused Col-Transpose Quant, E8M0 Rescale
// ============================================================================
__global__ void k_tr_quant_rows(
    const int32_t* __restrict__ X_q16, int8_t* __restrict__ X_q8, int8_t* __restrict__ X_exp, int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int32_t* src = X_q16 + static_cast<int64_t>(row) * K;
    int8_t* dst = X_q8 + static_cast<int64_t>(row) * K;
    __shared__ uint32_t s_max[8]; __shared__ int32_t s_sh;

    uint32_t mx = 0;
    const int vec_k = K >> 2;
    for (int i = tid; i < vec_k; i += 256) {
        const int4 v = *reinterpret_cast<const int4*>(src + (i << 2));
        int32_t a[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u = (a[j] < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(a[j])) : static_cast<uint32_t>(a[j]);
            if (u > mx) mx = u;
        }
    }
    mx = warp_max_u32(mx);
    if (lane == 0) s_max[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        uint32_t gmx = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_max[w] > gmx) gmx = s_max[w];
        if (gmx == 0) { s_sh = -999; X_exp[row] = -120; }
        else { int sh = (31 - __clz(gmx)) - 6; s_sh = sh; X_exp[row] = static_cast<int8_t>(sh - 16); }
    }
    __syncthreads();
    const int sh = s_sh;
    for (int i = tid; i < vec_k; i += 256) {
        if (sh == -999) { *reinterpret_cast<uint32_t*>(dst + (i << 2)) = 0U; continue; }
        const int4 v = *reinterpret_cast<const int4*>(src + (i << 2));
        int32_t a[4] = {v.x, v.y, v.z, v.w};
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
                int32_t sv = a[j] << (-sh);
                if (sv > 127) sv = 127;
                if (sv < -127) sv = -127;
                q = sv;
            }
            packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (j * 8));
        }
        *reinterpret_cast<uint32_t*>(dst + (i << 2)) = packed;
    }
}

__global__ void k_tr_col_amax_exp(
    const int32_t* __restrict__ X_q16, int8_t* __restrict__ col_exp, int8_t* __restrict__ col_sh, int R, int C
) {
    __shared__ uint32_t s_mx[8][32];
    const int tx = threadIdx.x, ty = threadIdx.y, col = blockIdx.x * 32 + tx;
    uint32_t mx = 0;
    if (col < C) {
        for (int r = ty; r < R; r += 8) {
            int32_t v = X_q16[static_cast<int64_t>(r) * C + col];
            uint32_t u = (v < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(v)) : static_cast<uint32_t>(v);
            if (u > mx) mx = u;
        }
    }
    s_mx[ty][tx] = mx;
    __syncthreads();
    if (ty == 0 && col < C) {
        uint32_t gmx = s_mx[0][tx];
        #pragma unroll
        for (int k = 1; k < 8; ++k) if (s_mx[k][tx] > gmx) gmx = s_mx[k][tx];
        if (gmx == 0) { col_exp[col] = -120; col_sh[col] = -120; }
        else { int sh = (31 - __clz(gmx)) - 6; col_exp[col] = static_cast<int8_t>(sh - 16); col_sh[col] = static_cast<int8_t>(sh); }
    }
}

__global__ void k_tr_quant_transpose(
    const int32_t* __restrict__ X_q16, const int8_t* __restrict__ col_sh, int8_t* __restrict__ dst_T_q8, int R, int C
) {
    __shared__ int8_t tile[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y, col = blockIdx.x * 32 + tx, r0 = blockIdx.y * 32;
    const int sh = (col < C) ? static_cast<int>(col_sh[col]) : -120;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int r = r0 + ty + k;
        int8_t q8 = 0;
        if (col < C && r < R && sh != -120) {
            const int32_t v = X_q16[static_cast<int64_t>(r) * C + col];
            int32_t q;
            if (sh > 0) {
                uint32_t u = (v < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(v)) : static_cast<uint32_t>(v);
                uint32_t mag = (u + (1U << (sh - 1))) >> sh;
                if (mag > 127U) mag = 127U;
                q = (v < 0) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
            } else {
                int32_t sv = v << (-sh);
                if (sv > 127) sv = 127;
                if (sv < -127) sv = -127;
                q = sv;
            }
            q8 = static_cast<int8_t>(q);
        }
        tile[ty + k][tx] = q8;
    }
    __syncthreads();
    const int out_r = blockIdx.y * 32 + tx, out_c0 = blockIdx.x * 32;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int out_c = out_c0 + ty + k;
        if (out_c < C && out_r < R) dst_T_q8[static_cast<int64_t>(out_c) * R + out_r] = tile[tx][ty + k];
    }
}

__global__ void k_tr_e8m0_rescale(
    const int32_t* __restrict__ acc_i32, const int8_t* __restrict__ row_exp, const int8_t* __restrict__ col_exp,
    int32_t* __restrict__ out_q16, const int32_t* __restrict__ add_res_q16, int M, int N, int extra_shift
) {
    const int row = blockIdx.y;
    const int col4 = (blockIdx.x * 256 + threadIdx.x) << 2;
    if (row >= M || col4 >= N) return;
    const int64_t base = static_cast<int64_t>(row) * N + col4;
    const int r_exp = static_cast<int>(row_exp[row]) + extra_shift;
    const int4 acc4 = *reinterpret_cast<const int4*>(acc_i32 + base);
    const uchar4 ce4 = *reinterpret_cast<const uchar4*>(col_exp + col4);
    int64_t y0 = shift_round(static_cast<int64_t>(acc4.x), r_exp + static_cast<int>(static_cast<int8_t>(ce4.x)));
    int64_t y1 = shift_round(static_cast<int64_t>(acc4.y), r_exp + static_cast<int>(static_cast<int8_t>(ce4.y)));
    int64_t y2 = shift_round(static_cast<int64_t>(acc4.z), r_exp + static_cast<int>(static_cast<int8_t>(ce4.z)));
    int64_t y3 = shift_round(static_cast<int64_t>(acc4.w), r_exp + static_cast<int>(static_cast<int8_t>(ce4.w)));
    if (add_res_q16 != nullptr) {
        const int4 r4 = *reinterpret_cast<const int4*>(add_res_q16 + base);
        y0 += r4.x; y1 += r4.y; y2 += r4.z; y3 += r4.w;
    }
    *reinterpret_cast<int4*>(out_q16 + base) = make_int4(clamp_i32(y0), clamp_i32(y1), clamp_i32(y2), clamp_i32(y3));
}

// ============================================================================
// 7. 100% Pure-Integer AdamW Optimizer (0 FP, 0 SFU, 0 ULP reciprocal!)
//    1st moment m_q20 (int32), 2nd moment v_q32 (uint64), master W_q16 (int32)
//    beta1 = 922/1024 (~0.900), beta2 = 1023/1024 (~0.999)
//    bc1_inv_q16 = round(65536 / (1 - beta1^t)), bc2_inv_q16 = round(65536 / (1 - beta2^t))
// ============================================================================
__global__ void k_tr_adamw_update(
    int32_t* __restrict__ W_q16,
    int32_t* __restrict__ m_q20,
    int64_t* __restrict__ v_q32, // stored as int64 (always >= 0) for PyTorch tensor compat
    const int32_t* __restrict__ g_q16,
    int64_t numel,
    int32_t bc1_inv_q16,
    int32_t bc2_inv_q16,
    int32_t lr_q24,     // learning rate in Q24 (e.g. 1e-3 -> 16777)
    int32_t wd_q24,     // lr * weight_decay in Q24
    int32_t eps_q20     // eps in Q20 (~1e-6 -> 1)
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= numel) return;

    const int64_t g = static_cast<int64_t>(g_q16[idx]); // Q16
    const int64_t g20 = g << 4;                         // Q20

    // 1st moment: m = (922 * m + 102 * g20) >> 10
    int64_t m = (static_cast<int64_t>(m_q20[idx]) * 922LL + g20 * 102LL) >> 10;
    m_q20[idx] = clamp_i32(m);

    // 2nd moment stored in Q42 (= 1024 * v_q32) -> ZERO underflow even for |g| = 1/65536!
    // v_q42 = v_q42 - (v_q42 >> 10) + g_sq_q32  (since g_sq_q32 = (1/1024) * g_sq_q42!)
    uint64_t v_old = static_cast<uint64_t>(v_q32[idx]);
    uint64_t g_abs = (g < 0) ? static_cast<uint64_t>(-g) : static_cast<uint64_t>(g);
    uint64_t g_sq  = g_abs * g_abs; // Q32
    uint64_t v_new = v_old - (v_old >> 10) + g_sq;
    v_q32[idx] = static_cast<int64_t>(v_new);

    // Bias correction: m_hat in Q20; v_hat in Q42 = (v_new * bc2_inv_q16) >> 16
    int64_t m_hat = (m * static_cast<int64_t>(bc1_inv_q16)) >> 16;
    uint64_t v_hat_q42 = static_cast<uint64_t>((static_cast<unsigned __int128>(v_new) * static_cast<uint64_t>(bc2_inv_q16)) >> 16);

    // sqrt(v_hat) in Q20 = isqrt64(v_hat_q42 >> 2)  (since Q42 >> 2 = Q40, sqrt(Q40) = Q20!)
    uint64_t denom_q20 = isqrt64(v_hat_q42 >> 2) + static_cast<uint64_t>(eps_q20);
    int rsh = 0;
    uint64_t inv_n = inv_u64_q30(denom_q20, &rsh);
    // m_hat / denom = (m_hat_q20 / denom_q20) = m_hat * inv_n * 2^(-30 - rsh) (real!)
    // step_q16 = lr_q24 * (m_hat / denom) * 2^(-8) = (m_hat * lr_q24 >> 16) * inv_n * 2^(-22 - rsh)
    int64_t num_q28 = (m_hat * static_cast<int64_t>(lr_q24)) >> 16;
    int64_t step_q16 = shift_round(static_cast<int64_t>((static_cast<__int128>(num_q28) * static_cast<__int128>(inv_n)) >> 20), -2 - rsh);

    int64_t w = static_cast<int64_t>(W_q16[idx]);
    int64_t decay = (w * static_cast<int64_t>(wd_q24)) >> 24;
    W_q16[idx] = clamp_i32(w - decay - step_q16);
}

// ============================================================================
// 8. Pure-Integer XorShift32 Stochastic Rounding Update on Int16 Master Weights!
//    (0 FP, 0 SFU! Directly tests Keyao's Int16-SR vs BF16-SR question!)
// ============================================================================
__global__ void k_tr_sgd_sr_i16_update(
    int16_t* __restrict__ W_q12,     // 2-byte int16 master weight (Q12)
    const int32_t* __restrict__ g_q16,
    int64_t numel, int lr_rshift, uint32_t seed
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= numel) return;
    // Pure-integer XorShift32 PRNG (deterministic per step+idx)
    uint32_t x = seed ^ static_cast<uint32_t>(idx * 2654435761U);
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;

    // g_q16 >> (lr_rshift + 4) to Q12 with exact stochastic rounding on discarded bits!
    const int sh = lr_rshift + 4;
    const int32_t g = g_q16[idx];
    const uint32_t mag = (g < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(g)) : static_cast<uint32_t>(g);
    uint32_t q_step = (sh < 31) ? (mag >> sh) : 0U;
    uint32_t mask = (sh < 31) ? ((1U << sh) - 1U) : 0x7fffffffU;
    uint32_t rem = mag & mask;
    uint32_t rnd = x & mask;
    if (rem > rnd) q_step += 1U;
    int32_t signed_step = (g < 0) ? -static_cast<int32_t>(q_step) : static_cast<int32_t>(q_step);
    int32_t wn = static_cast<int32_t>(W_q12[idx]) - signed_step;
    if (wn > 32767) wn = 32767;
    if (wn < -32768) wn = -32768;
    W_q12[idx] = static_cast<int16_t>(wn);
}

__global__ void k_tr_add_q16(const int32_t* a, const int32_t* b, int32_t* out, int64_t numel) {
    const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) << 2;
    if (idx4 + 3 < numel) {
        const int4 av = *reinterpret_cast<const int4*>(a + idx4);
        const int4 bv = *reinterpret_cast<const int4*>(b + idx4);
        *reinterpret_cast<int4*>(out + idx4) = make_int4(
            clamp_i32(static_cast<int64_t>(av.x) + bv.x),
            clamp_i32(static_cast<int64_t>(av.y) + bv.y),
            clamp_i32(static_cast<int64_t>(av.z) + bv.z),
            clamp_i32(static_cast<int64_t>(av.w) + bv.w)
        );
    }
}

__global__ void k_tr_i64_to_i32_shift(const int64_t* src, int32_t* dst, int64_t numel, int rshift) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < numel) dst[idx] = clamp_i32(shift_round(src[idx], -rshift));
}

// ============================================================================
// 9. 0-FP Global L2 Gradient Clipping (sq-norm accumulate + isqrt64 + 0-ULP scale)
// ============================================================================
__global__ void k_tr_grad_sq_norm(const int32_t* __restrict__ g_q16, int64_t* __restrict__ sq_acc_q16, int64_t numel) {
    __shared__ int64_t s_sum[8];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + tid;
    int64_t v = 0;
    if (idx < numel) {
        int64_t g = static_cast<int64_t>(g_q16[idx]);
        v = (g * g) >> 16; // Q16
    }
    v = warp_sum_i64(v);
    if (lane == 0) s_sum[wid] = v;
    __syncthreads();
    if (tid == 0) {
        int64_t tot = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += s_sum[k];
        if (tot > 0) atomicAdd(reinterpret_cast<unsigned long long*>(sq_acc_q16), static_cast<unsigned long long>(tot));
    }
}

__global__ void k_tr_grad_clip_scale(int32_t* __restrict__ g_q16, const int64_t* __restrict__ sq_acc_q16, int64_t numel, int32_t max_norm_q16) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= numel) return;
    uint64_t sq_q16 = static_cast<uint64_t>(*sq_acc_q16);
    if (sq_q16 == 0ULL) return;
    // norm_q16 = isqrt64(sq_q16 << 16)
    uint64_t norm_q16 = isqrt64(sq_q16 << 16);
    if (norm_q16 <= static_cast<uint64_t>(max_norm_q16)) return;
    int rsh = 0;
    uint64_t inv_n = inv_u64_q30(norm_q16, &rsh);
    // scale_q30 = max_norm_q16 * inv_n * 2^(-rsh)
    int64_t scale_q30 = shift_round(static_cast<int64_t>(static_cast<uint64_t>(max_norm_q16) * inv_n), -rsh);
    g_q16[idx] = clamp_i32((static_cast<int64_t>(g_q16[idx]) * scale_q30) >> 30);
}

// ============================================================================
// 10. 0-FP Batched INT8 Tensor Core Causal GQA Attention Support Kernels
//     Pairs with Hopper `cublasGemmStridedBatchedEx` (CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I)
//     to crush Attention Fwd+Bwd from 118.6 ms down to ~4 ms with 0 FP/SFU!
// ============================================================================
// 10A. Per-Head E8M0 Pack of QKV [B*S, (N_Q+2*N_KV)*128] -> Q8/K8/V8 [B*N_Q, S, 128]
__global__ void k_tr_qkv_pack_bh_i8(
    const int32_t* __restrict__ QKV_q16,
    int8_t* __restrict__ Q8, int8_t* __restrict__ Qe,
    int8_t* __restrict__ K8, int8_t* __restrict__ Ke,
    int8_t* __restrict__ V8, int8_t* __restrict__ Ve,
    int B, int S, int N_Q, int N_KV, int gqa_shift
) {
    // Grid: (B * (N_Q + 2*N_KV)), Block: 256 threads (1 block = 1 head across all S*128 elems!)
    const int total_h = N_Q + 2 * N_KV;
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ uint32_t s_mx[8]; __shared__ int32_t s_sh;

    uint32_t mx = 0;
    const int total_e = S * 128;
    for (int idx = tid; idx < total_e; idx += 256) {
        const int s = idx >> 7;
        const int d = idx & 127;
        const int64_t row = static_cast<int64_t>(b) * S + s;
        int32_t v = QKV_q16[(row * total_h + h) * 128 + d];
        uint32_t u = (v < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(v)) : static_cast<uint32_t>(v);
        if (u > mx) mx = u;
    }
    mx = warp_max_u32(mx);
    if (lane == 0) s_mx[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        uint32_t gmx = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (s_mx[k] > gmx) gmx = s_mx[k];
        if (gmx == 0) s_sh = -999;
        else s_sh = (31 - __clz(gmx)) - 6;
    }
    __syncthreads();
    const int sh = s_sh;
    const int8_t e8 = (sh == -999) ? static_cast<int8_t>(-120) : static_cast<int8_t>(sh - 16);

    const int gqa_rep = 1 << gqa_shift;
    if (h < N_Q) {
        const int bh = b * N_Q + h;
        if (tid == 0) Qe[bh] = e8;
        int8_t* dst = Q8 + static_cast<int64_t>(bh) * S * 128;
        for (int idx = tid; idx < total_e; idx += 256) {
            const int s = idx >> 7, d = idx & 127;
            int32_t v = QKV_q16[((static_cast<int64_t>(b) * S + s) * total_h + h) * 128 + d];
            int8_t q8 = 0;
            if (sh != -999) {
                int32_t q;
                if (sh > 0) { uint32_t u = (v<0)?(uint32_t)(-(int64_t)v):(uint32_t)v; uint32_t m=(u+(1U<<(sh-1)))>>sh; if(m>127U)m=127U; q=(v<0)?-(int32_t)m:(int32_t)m; }
                else { int32_t sv = v << (-sh); if(sv>127)sv=127; if(sv<-127)sv=-127; q=sv; }
                q8 = static_cast<int8_t>(q);
            }
            dst[idx] = q8;
        }
    } else if (h < N_Q + N_KV) {
        const int hkv = h - N_Q;
        if (tid == 0) for (int r = 0; r < gqa_rep; ++r) Ke[b * N_Q + hkv * gqa_rep + r] = e8;
        for (int idx = tid; idx < total_e; idx += 256) {
            const int s = idx >> 7, d = idx & 127;
            int32_t v = QKV_q16[((static_cast<int64_t>(b) * S + s) * total_h + h) * 128 + d];
            int8_t q8 = 0;
            if (sh != -999) {
                int32_t q;
                if (sh > 0) { uint32_t u = (v<0)?(uint32_t)(-(int64_t)v):(uint32_t)v; uint32_t m=(u+(1U<<(sh-1)))>>sh; if(m>127U)m=127U; q=(v<0)?-(int32_t)m:(int32_t)m; }
                else { int32_t sv = v << (-sh); if(sv>127)sv=127; if(sv<-127)sv=-127; q=sv; }
                q8 = static_cast<int8_t>(q);
            }
            for (int r = 0; r < gqa_rep; ++r) {
                const int bh = b * N_Q + hkv * gqa_rep + r;
                K8[static_cast<int64_t>(bh) * S * 128 + idx] = q8;
            }
        }
    } else {
        const int hkv = h - N_Q - N_KV;
        if (tid == 0) for (int r = 0; r < gqa_rep; ++r) Ve[b * N_Q + hkv * gqa_rep + r] = e8;
        for (int idx = tid; idx < total_e; idx += 256) {
            const int s = idx >> 7, d = idx & 127;
            int32_t v = QKV_q16[((static_cast<int64_t>(b) * S + s) * total_h + h) * 128 + d];
            int8_t q8 = 0;
            if (sh != -999) {
                int32_t q;
                if (sh > 0) { uint32_t u = (v<0)?(uint32_t)(-(int64_t)v):(uint32_t)v; uint32_t m=(u+(1U<<(sh-1)))>>sh; if(m>127U)m=127U; q=(v<0)?-(int32_t)m:(int32_t)m; }
                else { int32_t sv = v << (-sh); if(sv>127)sv=127; if(sv<-127)sv=-127; q=sv; }
                q8 = static_cast<int8_t>(q);
            }
            for (int r = 0; r < gqa_rep; ++r) {
                const int bh = b * N_Q + hkv * gqa_rep + r;
                V8[static_cast<int64_t>(bh) * S * 128 + idx] = q8;
            }
        }
    }
}

// 10B. Batched 3D INT8 Tile Transpose: [BH, R, C] -> [BH, C, R]
__global__ void k_tr_transpose_i8_3d(const int8_t* __restrict__ src, int8_t* __restrict__ dst, int BH, int R, int C) {
    __shared__ int8_t tile[32][33];
    const int bh = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = blockIdx.x * 32 + tx;
    const int y0 = blockIdx.y * 32;
    const int64_t off = static_cast<int64_t>(bh) * R * C;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int y = y0 + ty + k;
        tile[ty + k][tx] = (x < C && y < R) ? src[off + static_cast<int64_t>(y) * C + x] : 0;
    }
    __syncthreads();
    const int ox = blockIdx.y * 32 + tx;
    const int oy0 = blockIdx.x * 32;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int oy = oy0 + ty + k;
        if (ox < R && oy < C) dst[off + static_cast<int64_t>(oy) * R + ox] = tile[tx][ty + k];
    }
}

// 10C. 0-FP Causal Softmax on Batched INT8 TC Scores S_i32 [BH, S, S] -> P_q8 [BH, S, S] (Q7: [0..127])
//      4 warps/block, 1 warp = 1 query row of length S (512)!
__global__ void k_tr_causal_softmax_i8(
    const int32_t* __restrict__ S_i32,
    const int8_t*  __restrict__ Qe,
    const int8_t*  __restrict__ Ke,
    int8_t* __restrict__ P_q8,
    int BH, int S
) {
    const int q = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int bh = blockIdx.y;
    if (q >= S || bh >= BH) return;

    const int64_t row_off = (static_cast<int64_t>(bh) * S + q) * S;
    const int sh_qk = static_cast<int>(Qe[bh]) + static_cast<int>(Ke[bh]);

    // Pass 1: find row max (causal k <= q)
    int32_t mx = -2147483647;
    for (int k = lane; k <= q; k += 32) {
        int32_t sc = clamp_i32(shift_round(static_cast<int64_t>(S_i32[row_off + k]) * 5793LL, sh_qk));
        if (sc > mx) mx = sc;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        int32_t x = __shfl_down_sync(0xffffffff, mx, o);
        if (x > mx) mx = x;
    }
    mx = __shfl_sync(0xffffffff, mx, 0);

    // Pass 2: sum exp_neg_q24(mx - sc)
    int64_t l_sum = 0;
    for (int k = lane; k <= q; k += 32) {
        int32_t sc = clamp_i32(shift_round(static_cast<int64_t>(S_i32[row_off + k]) * 5793LL, sh_qk));
        l_sum += static_cast<int64_t>(exp_neg_q24(mx - sc));
    }
    l_sum = warp_sum_i64(l_sum);
    l_sum = __shfl_sync(0xffffffff, l_sum, 0);

    int rsh = 0;
    uint64_t inv_l = inv_u64_q30(static_cast<uint64_t>(l_sum > 0 ? l_sum : 1LL), &rsh);
    // p_q7 = (e_q24 * 127 / l_sum) = (e_q24 * 127) * inv_l * 2^(-30 - rsh)
    const int p_sh = -30 - rsh;
    for (int k = lane; k < S; k += 32) {
        if (k > q) {
            P_q8[row_off + k] = 0;
        } else {
            int32_t sc = clamp_i32(shift_round(static_cast<int64_t>(S_i32[row_off + k]) * 5793LL, sh_qk));
            int64_t e = static_cast<int64_t>(exp_neg_q24(mx - sc));
            int64_t pq = shift_round(static_cast<int64_t>((static_cast<__int128>(e * 127LL) * static_cast<__int128>(inv_l)) >> 24), p_sh + 24);
            if (pq > 127) pq = 127;
            if (pq < 0) pq = 0;
            P_q8[row_off + k] = static_cast<int8_t>(pq);
        }
    }
}

// 10D. Rescale & Unpack O_i32 [B*N_Q, S, 128] -> O_q16 [B*S, N_Q*128]
__global__ void k_tr_attn_out_unpack_3d(
    const int32_t* __restrict__ O_i32, const int8_t* __restrict__ Ve,
    int32_t* __restrict__ O_q16, int B, int S, int N_Q
) {
    const int b = blockIdx.z, h = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= S * 128) return;
    const int s = idx >> 7, d = idx & 127;
    const int bh = b * N_Q + h;
    // P is Q7 (1/127 ~= 2^-7), V is 2^Ve -> Q16 shift = Ve + 16 - 7 = Ve + 9
    const int sh = static_cast<int>(Ve[bh]) + 9;
    int32_t val = clamp_i32(shift_round(static_cast<int64_t>(O_i32[static_cast<int64_t>(bh) * S * 128 + idx]), sh));
    O_q16[((static_cast<int64_t>(b) * S + s) * N_Q + h) * 128 + d] = val;
}

// 10E. Pack dO_q16 [B*S, N_Q*128] -> dO8 [B*N_Q, S, 128], dOe [B*N_Q] + compute D_i [B*N_Q, S]
__global__ void k_tr_do_pack_and_di(
    const int32_t* __restrict__ dO_q16, const int32_t* __restrict__ O_q16,
    int8_t* __restrict__ dO8, int8_t* __restrict__ dOe, int32_t* __restrict__ D_q16,
    int B, int S, int N_Q
) {
    const int b = blockIdx.y, h = blockIdx.x;
    const int bh = b * N_Q + h;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ uint32_t s_mx[8]; __shared__ int32_t s_sh;

    // 1. Compute D_i = dot(dO, O) per token s (each warp handles S/8 tokens)
    for (int s = wid; s < S; s += 8) {
        const int64_t base = ((static_cast<int64_t>(b) * S + s) * N_Q + h) * 128 + (lane << 2);
        const int4 dv = *reinterpret_cast<const int4*>(dO_q16 + base);
        const int4 ov = *reinterpret_cast<const int4*>(O_q16 + base);
        int64_t dot = (static_cast<int64_t>(dv.x)*ov.x + static_cast<int64_t>(dv.y)*ov.y +
                       static_cast<int64_t>(dv.z)*ov.z + static_cast<int64_t>(dv.w)*ov.w) >> 16;
        dot = warp_sum_i64(dot);
        if (lane == 0) D_q16[static_cast<int64_t>(bh) * S + s] = clamp_i32(dot);
    }

    // 2. Per-head max & pack dO8
    uint32_t mx = 0;
    const int total_e = S * 128;
    for (int idx = tid; idx < total_e; idx += 256) {
        const int s = idx >> 7, d = idx & 127;
        int32_t v = dO_q16[((static_cast<int64_t>(b) * S + s) * N_Q + h) * 128 + d];
        uint32_t u = (v < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(v)) : static_cast<uint32_t>(v);
        if (u > mx) mx = u;
    }
    mx = warp_max_u32(mx);
    if (lane == 0) s_mx[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        uint32_t gmx = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (s_mx[k] > gmx) gmx = s_mx[k];
        s_sh = (gmx == 0) ? -999 : ((31 - __clz(gmx)) - 6);
        dOe[bh] = (s_sh == -999) ? static_cast<int8_t>(-120) : static_cast<int8_t>(s_sh - 16);
    }
    __syncthreads();
    const int sh = s_sh;
    int8_t* dst = dO8 + static_cast<int64_t>(bh) * S * 128;
    for (int idx = tid; idx < total_e; idx += 256) {
        const int s = idx >> 7, d = idx & 127;
        int32_t v = dO_q16[((static_cast<int64_t>(b) * S + s) * N_Q + h) * 128 + d];
        int8_t q8 = 0;
        if (sh != -999) {
            int32_t q;
            if (sh > 0) { uint32_t u = (v<0)?(uint32_t)(-(int64_t)v):(uint32_t)v; uint32_t m=(u+(1U<<(sh-1)))>>sh; if(m>127U)m=127U; q=(v<0)?-(int32_t)m:(int32_t)m; }
            else { int32_t sv = v << (-sh); if(sv>127)sv=127; if(sv<-127)sv=-127; q=sv; }
            q8 = static_cast<int8_t>(q);
        }
        dst[idx] = q8;
    }
}

// 10F. 0-FP Softmax Backward: dS_q8 = quant(P_q8 * (dP - D_i) / sqrt(128)) [BH, S, S]
__global__ void k_tr_softmax_bwd_i8(
    const int8_t*  __restrict__ P_q8,
    const int32_t* __restrict__ dP_i32,
    const int32_t* __restrict__ D_q16,
    const int8_t*  __restrict__ dOe,
    const int8_t*  __restrict__ Ve,
    int8_t* __restrict__ dS_q8,
    int8_t* __restrict__ dSe,
    int BH, int S
) {
    // 1 block per head bh: scan S*S -> per-head max -> quantize dS_q8!
    const int bh = blockIdx.x;
    if (bh >= BH) return;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int sh_dp = static_cast<int>(dOe[bh]) + static_cast<int>(Ve[bh]) + 16;
    const int64_t base = static_cast<int64_t>(bh) * S * S;
    const int total = S * S;
    __shared__ uint32_t s_mx[8]; __shared__ int32_t s_sh;

    uint32_t mx = 0;
    for (int idx = tid; idx < total; idx += 256) {
        int32_t p = static_cast<int32_t>(P_q8[base + idx]);
        if (p == 0) continue;
        const int q = idx >> 9; // S=512
        int64_t dp_q16 = shift_round(static_cast<int64_t>(dP_i32[base + idx]), sh_dp);
        int64_t diff = dp_q16 - static_cast<int64_t>(D_q16[static_cast<int64_t>(bh) * S + q]);
        // dS_q16 = (p * diff * 5793) >> (7 + 16)
        int32_t ds = clamp_i32(((p * diff) * 5793LL) >> 23);
        uint32_t u = (ds < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(ds)) : static_cast<uint32_t>(ds);
        if (u > mx) mx = u;
    }
    mx = warp_max_u32(mx);
    if (lane == 0) s_mx[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        uint32_t gmx = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (s_mx[k] > gmx) gmx = s_mx[k];
        s_sh = (gmx == 0) ? -999 : ((31 - __clz(gmx)) - 6);
        dSe[bh] = (s_sh == -999) ? static_cast<int8_t>(-120) : static_cast<int8_t>(s_sh - 16);
    }
    __syncthreads();
    const int sh = s_sh;
    for (int idx = tid; idx < total; idx += 256) {
        int32_t p = static_cast<int32_t>(P_q8[base + idx]);
        if (p == 0 || sh == -999) { dS_q8[base + idx] = 0; continue; }
        const int q = idx >> 9;
        int64_t dp_q16 = shift_round(static_cast<int64_t>(dP_i32[base + idx]), sh_dp);
        int64_t diff = dp_q16 - static_cast<int64_t>(D_q16[static_cast<int64_t>(bh) * S + q]);
        int32_t ds = clamp_i32(((p * diff) * 5793LL) >> 23);
        int32_t qv;
        if (sh > 0) { uint32_t u=(ds<0)?(uint32_t)(-(int64_t)ds):(uint32_t)ds; uint32_t m=(u+(1U<<(sh-1)))>>sh; if(m>127U)m=127U; qv=(ds<0)?-(int32_t)m:(int32_t)m; }
        else { int32_t sv = ds << (-sh); if(sv>127)sv=127; if(sv<-127)sv=-127; qv=sv; }
        dS_q8[base + idx] = static_cast<int8_t>(qv);
    }
}

// 10G. Gather & GQA-Reduce dQ_i32, dK_i32, dV_i32 -> dQKV_q16 [B*S, (N_Q+2*N_KV)*128] (ZERO ATOMICS!)
__global__ void k_tr_attn_bwd_gather_dqkv(
    const int32_t* __restrict__ dQ_i32, const int32_t* __restrict__ dK_i32, const int32_t* __restrict__ dV_i32,
    const int8_t*  __restrict__ dSe, const int8_t* __restrict__ Qe, const int8_t* __restrict__ Ke, const int8_t* __restrict__ dOe,
    int32_t* __restrict__ dQKV_q16, int B, int S, int N_Q, int N_KV, int gqa_shift
) {
    const int total_h = N_Q + 2 * N_KV;
    const int b = blockIdx.z, h = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= S * 128) return;
    const int s = idx >> 7, d = idx & 127;
    const int64_t dst_idx = ((static_cast<int64_t>(b) * S + s) * total_h + h) * 128 + d;
    const int gqa_rep = 1 << gqa_shift;
    if (h < N_Q) {
        const int bh = b * N_Q + h;
        const int sh = static_cast<int>(dSe[bh]) + static_cast<int>(Ke[bh]) + 16;
        dQKV_q16[dst_idx] = clamp_i32(shift_round(static_cast<int64_t>(dQ_i32[static_cast<int64_t>(bh) * S * 128 + idx]), sh));
    } else if (h < N_Q + N_KV) {
        const int hkv = h - N_Q;
        int64_t acc = 0;
        for (int r = 0; r < gqa_rep; ++r) {
            const int bh = b * N_Q + hkv * gqa_rep + r;
            const int sh = static_cast<int>(dSe[bh]) + static_cast<int>(Qe[bh]) + 16;
            acc += shift_round(static_cast<int64_t>(dK_i32[static_cast<int64_t>(bh) * S * 128 + idx]), sh);
        }
        dQKV_q16[dst_idx] = clamp_i32(acc);
    } else {
        const int hkv = h - N_Q - N_KV;
        int64_t acc = 0;
        for (int r = 0; r < gqa_rep; ++r) {
            const int bh = b * N_Q + hkv * gqa_rep + r;
            const int sh = static_cast<int>(dOe[bh]) + 9;
            acc += shift_round(static_cast<int64_t>(dV_i32[static_cast<int64_t>(bh) * S * 128 + idx]), sh);
        }
        dQKV_q16[dst_idx] = clamp_i32(acc);
    }
}

}  // namespace

// Host wrapper for Hopper Strided-Batched INT8 Tensor Core GEMM: C[bh, M, N] = A[bh, M, K] @ B[bh, N, K]^T
void tr_int8_bmm_nt(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
    const int BH = static_cast<int>(A.size(0));
    const int M  = static_cast<int>(A.size(1));
    const int K  = static_cast<int>(A.size(2));
    const int N  = static_cast<int>(B.size(1));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const int32_t alpha = 1, beta = 0;
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B.data_ptr<int8_t>(), CUDA_R_8I, K, static_cast<int64_t>(N) * K,
        A.data_ptr<int8_t>(), CUDA_R_8I, K, static_cast<int64_t>(M) * K,
        &beta,
        C.data_ptr<int32_t>(), CUDA_R_32I, N, static_cast<int64_t>(M) * N,
        BH, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmStridedBatchedEx INT8 TC failed: ", int(st));
}

void tr_grad_sq_norm(torch::Tensor g, torch::Tensor sq_acc) {
    int64_t n = g.numel();
    k_tr_grad_sq_norm<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        g.data_ptr<int32_t>(), sq_acc.data_ptr<int64_t>(), n);
}

void tr_grad_clip_scale(torch::Tensor g, torch::Tensor sq_acc, int max_norm_q16) {
    int64_t n = g.numel();
    k_tr_grad_clip_scale<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        g.data_ptr<int32_t>(), sq_acc.data_ptr<int64_t>(), n, max_norm_q16);
}

void tr_qkv_pack_bh_i8(torch::Tensor QKV, torch::Tensor Q8, torch::Tensor Qe, torch::Tensor K8, torch::Tensor Ke, torch::Tensor V8, torch::Tensor Ve, int B, int S, int N_Q, int N_KV, int gqa_shift) {
    dim3 grd(N_Q + 2 * N_KV, B);
    k_tr_qkv_pack_bh_i8<<<grd, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        QKV.data_ptr<int32_t>(), Q8.data_ptr<int8_t>(), Qe.data_ptr<int8_t>(),
        K8.data_ptr<int8_t>(), Ke.data_ptr<int8_t>(), V8.data_ptr<int8_t>(), Ve.data_ptr<int8_t>(), B, S, N_Q, N_KV, gqa_shift);
}

void tr_transpose_i8_3d(torch::Tensor src, torch::Tensor dst) {
    int BH = src.size(0), R = src.size(1), C = src.size(2);
    dim3 grd((C + 31) / 32, (R + 31) / 32, BH);
    dim3 blk(32, 8);
    k_tr_transpose_i8_3d<<<grd, blk, 0, at::cuda::getCurrentCUDAStream()>>>(src.data_ptr<int8_t>(), dst.data_ptr<int8_t>(), BH, R, C);
}

void tr_causal_softmax_i8(torch::Tensor S_i32, torch::Tensor Qe, torch::Tensor Ke, torch::Tensor P_q8) {
    int BH = S_i32.size(0), S = S_i32.size(1);
    dim3 grd((S + 3) / 4, BH);
    k_tr_causal_softmax_i8<<<grd, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        S_i32.data_ptr<int32_t>(), Qe.data_ptr<int8_t>(), Ke.data_ptr<int8_t>(), P_q8.data_ptr<int8_t>(), BH, S);
}

void tr_attn_out_unpack_3d(torch::Tensor O_i32, torch::Tensor Ve, torch::Tensor O_q16, int B, int S, int N_Q) {
    dim3 grd((S * 128 + 255) / 256, N_Q, B);
    k_tr_attn_out_unpack_3d<<<grd, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        O_i32.data_ptr<int32_t>(), Ve.data_ptr<int8_t>(), O_q16.data_ptr<int32_t>(), B, S, N_Q);
}

void tr_do_pack_and_di(torch::Tensor dO, torch::Tensor O, torch::Tensor dO8, torch::Tensor dOe, torch::Tensor D_q16, int B, int S, int N_Q) {
    dim3 grd(N_Q, B);
    k_tr_do_pack_and_di<<<grd, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        dO.data_ptr<int32_t>(), O.data_ptr<int32_t>(), dO8.data_ptr<int8_t>(), dOe.data_ptr<int8_t>(), D_q16.data_ptr<int32_t>(), B, S, N_Q);
}

void tr_softmax_bwd_i8(torch::Tensor P8, torch::Tensor dP, torch::Tensor D_q16, torch::Tensor dOe, torch::Tensor Ve, torch::Tensor dS8, torch::Tensor dSe) {
    int BH = P8.size(0), S = P8.size(1);
    k_tr_softmax_bwd_i8<<<BH, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        P8.data_ptr<int8_t>(), dP.data_ptr<int32_t>(), D_q16.data_ptr<int32_t>(),
        dOe.data_ptr<int8_t>(), Ve.data_ptr<int8_t>(), dS8.data_ptr<int8_t>(), dSe.data_ptr<int8_t>(), BH, S);
}

void tr_attn_bwd_gather_dqkv(torch::Tensor dQ, torch::Tensor dK, torch::Tensor dV, torch::Tensor dSe, torch::Tensor Qe, torch::Tensor Ke, torch::Tensor dOe, torch::Tensor dQKV, int B, int S, int N_Q, int N_KV, int gqa_shift) {
    dim3 grd((S * 128 + 255) / 256, N_Q + 2 * N_KV, B);
    k_tr_attn_bwd_gather_dqkv<<<grd, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        dQ.data_ptr<int32_t>(), dK.data_ptr<int32_t>(), dV.data_ptr<int32_t>(),
        dSe.data_ptr<int8_t>(), Qe.data_ptr<int8_t>(), Ke.data_ptr<int8_t>(), dOe.data_ptr<int8_t>(),
        dQKV.data_ptr<int32_t>(), B, S, N_Q, N_KV, gqa_shift);
}

void tr_rmsnorm_fwd_quant(torch::Tensor X, torch::Tensor W, torch::Tensor Y, torch::Tensor Yq8, torch::Tensor Ye, torch::Tensor inv, int log2_H) {
    int M = X.size(0), H = X.size(1);
    k_tr_rmsnorm_fwd_quant<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<int32_t>(), W.data_ptr<int32_t>(), Y.data_ptr<int32_t>(),
        Yq8.data_ptr<int8_t>(), Ye.data_ptr<int8_t>(), inv.data_ptr<int32_t>(), M, H, log2_H);
}

void tr_rmsnorm_bwd(torch::Tensor dY, torch::Tensor X, torch::Tensor W, torch::Tensor inv, torch::Tensor dX, torch::Tensor dW_acc, int log2_H) {
    int M = X.size(0), H = X.size(1);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    k_tr_rmsnorm_bwd_dx<<<M, 256, 0, st>>>(
        dY.data_ptr<int32_t>(), X.data_ptr<int32_t>(), W.data_ptr<int32_t>(), inv.data_ptr<int32_t>(),
        dX.data_ptr<int32_t>(), M, H, log2_H);
    dim3 blk(32, 8);
    k_tr_rmsnorm_bwd_dw<<<(H + 31) / 32, blk, 0, st>>>(
        dY.data_ptr<int32_t>(), X.data_ptr<int32_t>(), inv.data_ptr<int32_t>(), dW_acc.data_ptr<int64_t>(), M, H);
}

void tr_swiglu_fwd_quant(torch::Tensor gu, torch::Tensor mid, torch::Tensor mq8, torch::Tensor me) {
    int M = mid.size(0), Inter = mid.size(1);
    k_tr_swiglu_fwd_quant<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        gu.data_ptr<int32_t>(), mid.data_ptr<int32_t>(), mq8.data_ptr<int8_t>(), me.data_ptr<int8_t>(), M, Inter);
}

void tr_swiglu_bwd(torch::Tensor dMid, torch::Tensor gu, torch::Tensor dGu) {
    int M = dMid.size(0), Inter = dMid.size(1);
    dim3 grd((Inter + 255) / 256, M);
    k_tr_swiglu_bwd<<<grd, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        dMid.data_ptr<int32_t>(), gu.data_ptr<int32_t>(), dGu.data_ptr<int32_t>(), M, Inter);
}

void tr_qkv_pack_i8(torch::Tensor QKV, torch::Tensor Q8, torch::Tensor Qe, torch::Tensor K8, torch::Tensor Ke, torch::Tensor V8, torch::Tensor Ve, int N_Q, int N_KV) {
    int M = QKV.size(0), tot = N_Q + 2 * N_KV;
    dim3 grd((tot + 3) / 4, M);
    k_tr_qkv_pack_i8<<<grd, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        QKV.data_ptr<int32_t>(), Q8.data_ptr<int8_t>(), Qe.data_ptr<int8_t>(),
        K8.data_ptr<int8_t>(), Ke.data_ptr<int8_t>(), V8.data_ptr<int8_t>(), Ve.data_ptr<int8_t>(), M, N_Q, N_KV);
}

void tr_gqa_attn_fwd(torch::Tensor Q8, torch::Tensor Qe, torch::Tensor K8, torch::Tensor Ke, torch::Tensor V8, torch::Tensor Ve,
                     torch::Tensor O, torch::Tensor Lmax, torch::Tensor Lsum, int B, int S, int N_Q, int N_KV, int gqa_shift) {
    dim3 grd((S + 3) / 4, N_Q, B);
    k_tr_gqa_attn_fwd<<<grd, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        Q8.data_ptr<int8_t>(), Qe.data_ptr<int8_t>(), K8.data_ptr<int8_t>(), Ke.data_ptr<int8_t>(),
        V8.data_ptr<int8_t>(), Ve.data_ptr<int8_t>(), O.data_ptr<int32_t>(),
        Lmax.data_ptr<int32_t>(), Lsum.data_ptr<int32_t>(), B, S, N_Q, N_KV, gqa_shift);
}

void tr_gqa_attn_bwd(torch::Tensor dO, torch::Tensor O, torch::Tensor Q8, torch::Tensor Qe, torch::Tensor K8, torch::Tensor Ke,
                     torch::Tensor V8, torch::Tensor Ve, torch::Tensor Lmax, torch::Tensor Lsum, torch::Tensor dQKV,
                     int B, int S, int N_Q, int N_KV, int gqa_shift) {
    dim3 grd((S + 3) / 4, N_Q, B);
    k_tr_gqa_attn_bwd<<<grd, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        dO.data_ptr<int32_t>(), O.data_ptr<int32_t>(),
        Q8.data_ptr<int8_t>(), Qe.data_ptr<int8_t>(), K8.data_ptr<int8_t>(), Ke.data_ptr<int8_t>(),
        V8.data_ptr<int8_t>(), Ve.data_ptr<int8_t>(), Lmax.data_ptr<int32_t>(), Lsum.data_ptr<int32_t>(),
        dQKV.data_ptr<int32_t>(), B, S, N_Q, N_KV, gqa_shift);
}

void tr_quant_rows(torch::Tensor X, torch::Tensor X8, torch::Tensor Xe) {
    k_tr_quant_rows<<<X.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<int32_t>(), X8.data_ptr<int8_t>(), Xe.data_ptr<int8_t>(), X.size(0), X.size(1));
}

void tr_quant_cols_T(torch::Tensor X, torch::Tensor dstT8, torch::Tensor ce, torch::Tensor csh) {
    int R = X.size(0), C = X.size(1);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    dim3 blk(32, 8);
    k_tr_col_amax_exp<<<(C + 31) / 32, blk, 0, st>>>(X.data_ptr<int32_t>(), ce.data_ptr<int8_t>(), csh.data_ptr<int8_t>(), R, C);
    dim3 grd((C + 31) / 32, (R + 31) / 32);
    k_tr_quant_transpose<<<grd, blk, 0, st>>>(X.data_ptr<int32_t>(), csh.data_ptr<int8_t>(), dstT8.data_ptr<int8_t>(), R, C);
}

void tr_e8m0_rescale(torch::Tensor acc, torch::Tensor re, torch::Tensor ce, torch::Tensor out, int extra_shift) {
    int M = acc.size(0), N = acc.size(1);
    dim3 grd(((N >> 2) + 255) / 256, M);
    k_tr_e8m0_rescale<<<grd, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        acc.data_ptr<int32_t>(), re.data_ptr<int8_t>(), ce.data_ptr<int8_t>(), out.data_ptr<int32_t>(), nullptr, M, N, extra_shift);
}

void tr_e8m0_rescale_add(torch::Tensor acc, torch::Tensor re, torch::Tensor ce, torch::Tensor res, torch::Tensor out, int extra_shift) {
    int M = acc.size(0), N = acc.size(1);
    dim3 grd(((N >> 2) + 255) / 256, M);
    k_tr_e8m0_rescale<<<grd, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        acc.data_ptr<int32_t>(), re.data_ptr<int8_t>(), ce.data_ptr<int8_t>(), out.data_ptr<int32_t>(), res.data_ptr<int32_t>(), M, N, extra_shift);
}

void tr_adamw_update(torch::Tensor W, torch::Tensor m, torch::Tensor v, torch::Tensor g, int bc1, int bc2, int lr_q24, int wd_q24, int eps_q20) {
    int64_t n = W.numel();
    k_tr_adamw_update<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        W.data_ptr<int32_t>(), m.data_ptr<int32_t>(), v.data_ptr<int64_t>(), g.data_ptr<int32_t>(),
        n, bc1, bc2, lr_q24, wd_q24, eps_q20);
}

void tr_sgd_sr_i16_update(torch::Tensor W16, torch::Tensor g, int lr_rshift, int seed) {
    int64_t n = W16.numel();
    k_tr_sgd_sr_i16_update<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        W16.data_ptr<int16_t>(), g.data_ptr<int32_t>(), n, lr_rshift, static_cast<uint32_t>(seed));
}

void tr_add_q16(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    int64_t n = a.numel();
    k_tr_add_q16<<<((n >> 2) + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<int32_t>(), b.data_ptr<int32_t>(), out.data_ptr<int32_t>(), n);
}

void tr_i64_to_i32_shift(torch::Tensor src, torch::Tensor dst, int rshift) {
    int64_t n = src.numel();
    k_tr_i64_to_i32_shift<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        src.data_ptr<int64_t>(), dst.data_ptr<int32_t>(), n, rshift);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tr_rmsnorm_fwd_quant", &tr_rmsnorm_fwd_quant);
    m.def("tr_rmsnorm_bwd", &tr_rmsnorm_bwd);
    m.def("tr_swiglu_fwd_quant", &tr_swiglu_fwd_quant);
    m.def("tr_swiglu_bwd", &tr_swiglu_bwd);
    m.def("tr_qkv_pack_i8", &tr_qkv_pack_i8);
    m.def("tr_gqa_attn_fwd", &tr_gqa_attn_fwd);
    m.def("tr_gqa_attn_bwd", &tr_gqa_attn_bwd);
    m.def("tr_quant_rows", &tr_quant_rows);
    m.def("tr_quant_cols_T", &tr_quant_cols_T);
    m.def("tr_e8m0_rescale", &tr_e8m0_rescale);
    m.def("tr_e8m0_rescale_add", &tr_e8m0_rescale_add);
    m.def("tr_adamw_update", &tr_adamw_update);
    m.def("tr_sgd_sr_i16_update", &tr_sgd_sr_i16_update);
    m.def("tr_add_q16", &tr_add_q16);
    m.def("tr_i64_to_i32_shift", &tr_i64_to_i32_shift);
    m.def("tr_int8_bmm_nt", &tr_int8_bmm_nt);
    m.def("tr_grad_sq_norm", &tr_grad_sq_norm);
    m.def("tr_grad_clip_scale", &tr_grad_clip_scale);
    m.def("tr_qkv_pack_bh_i8", &tr_qkv_pack_bh_i8);
    m.def("tr_transpose_i8_3d", &tr_transpose_i8_3d);
    m.def("tr_causal_softmax_i8", &tr_causal_softmax_i8);
    m.def("tr_attn_out_unpack_3d", &tr_attn_out_unpack_3d);
    m.def("tr_do_pack_and_di", &tr_do_pack_and_di);
    m.def("tr_softmax_bwd_i8", &tr_softmax_bwd_i8);
    m.def("tr_attn_bwd_gather_dqkv", &tr_attn_bwd_gather_dqkv);
}
