#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Part A: BF16-Boundary Adapter — Fused FWHT-128 (FP32 SMEM) + E5M3-Ceil + INT4
// NOTE (Dogfooding Boundary): This kernel ingests legacy BF16 activations and
// computes the 7-stage butterfly in FP32 with E5M3-Ceil scales. For 100% pure-
// integer pipelines with ZERO floating-point instructions, see Part B below
// (`fused_fwht128_e8m0_int4_pure_int_kernel`).
// ============================================================================
__device__ __forceinline__ float quant_e5m3_ceil_dev(float s_raw) {
    float sf = fminf(fmaxf(s_raw, 3.0517578125e-5f), 122880.0f); // [2^-15, 1.875 * 2^16]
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

__global__ void fused_fwht128_e5m3_int4_kernel(
    const __nv_bfloat16* __restrict__ X,  // [M, K]
    uint8_t* __restrict__ Q_packed,       // [M, K/2] physical packed INT4!
    float* __restrict__ S_e5m3,           // [M, K/128] E5M3 scales
    int M, int K, float act_clip
) {
    int64_t G = (int64_t)(K >> 7);
    int64_t total_blks = (int64_t)M * G;
    int tid = threadIdx.x; // 0..127

    __shared__ float smem[128];
    __shared__ float red[128];

    for (int64_t blk_id = (int64_t)blockIdx.x; blk_id < total_blks; blk_id += (int64_t)gridDim.x) {
        int64_t m = blk_id / G;
        int64_t g = blk_id % G;
        int64_t base_idx = m * (int64_t)K + (g << 7) + (int64_t)tid;
        float v = __bfloat162float(X[base_idx]);
        smem[tid] = v;
        __syncthreads();

        // 7-stage exact length-128 Walsh-Hadamard butterfly: PURE +-1 ADD/SUB, ZERO HBM TRAFFIC!
        #pragma unroll
        for (int stride = 1; stride < 128; stride <<= 1) {
            int partner = tid ^ stride;
            float a = smem[tid];
            float b = smem[partner];
            float res = ((tid & stride) == 0) ? (a + b) : (b - a);
            __syncthreads();
            smem[tid] = res;
            __syncthreads();
        }

        // Normalize by 1/sqrt(128) = 0.0883883476f
        float rot = smem[tid] * 0.08838834764831844f;
        red[tid] = fabsf(rot);
        __syncthreads();

        // Parallel max reduction in SMEM
        #pragma unroll
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
            __syncthreads();
        }

        float amax = fmaxf(red[0] * act_clip, 1e-12f);
        float scale = quant_e5m3_ceil_dev(amax / 7.0f);
        if (tid == 0) S_e5m3[blk_id] = scale;

        int q = __float2int_rn(rot / scale);
        q = max(-7, min(7, q));
        smem[tid] = __int_as_float((q + 8) & 0xF);
        __syncthreads();

        // Pack two 4-bit nibbles into one physical uint8 byte (64 threads write 64 bytes coalesced!)
        if (tid < 64) {
            int lo = __float_as_int(smem[2 * tid]);
            int hi = __float_as_int(smem[2 * tid + 1]);
            Q_packed[(blk_id << 6) + (int64_t)tid] = (uint8_t)((lo & 0xF) | ((hi & 0xF) << 4));
        }
        __syncthreads();
    }
}

extern "C" void launch_fused_fwht128_e5m3_int4(
    const void* X, void* Q_packed, void* S_e5m3, int M, int K, float act_clip, void* stream
) {
    if (M <= 0 || K < 128 || (K & 127) != 0) return;
    int64_t total_blks = (int64_t)M * (int64_t)(K >> 7);
    if (total_blks <= 0) return;
    int grid_x = (total_blks > 2147483647LL) ? 65535 : (int)total_blks;
    fused_fwht128_e5m3_int4_kernel<<<grid_x, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)X, (uint8_t*)Q_packed, (float*)S_e5m3, M, K, act_clip
    );
}

// ============================================================================
// Part B: 100% Pure-Integer Fused FWHT-128 (int32 SMEM) + E8M0 (__clz) + INT4
// ZERO floating-point instructions, ZERO frexpf/ceilf/ldexpf!
// Input `X_q`: signed int32 fixed-point activations [M, K] (K % 128 == 0),
//              representing value X_q * 2^(-q_in_shift).
// Output:
//   - `Q_packed`: [M, K/2] packed signed 4-bit nibbles (biased by +8, range [-7, +7])
//   - `E8M0_exp`: [M, K/128] signed int8 pure power-of-2 exponent e such that
//                 unnormalized FWHT value ~= q * 2^e (exact 1/sqrt(128) = 2^(-3.5)
//                 absorbed in paired weight/activation shift: 1/sqrt(128)^2 = 2^(-7)!).
// ============================================================================
__global__ void fused_fwht128_e8m0_int4_pure_int_kernel(
    const int32_t* __restrict__ X_q,     // [M, K] signed int32 fixed-point
    uint8_t* __restrict__ Q_packed,      // [M, K/2] physical packed INT4
    int8_t* __restrict__ E8M0_exp,       // [M, K/128] signed int8 E8M0 exponent
    int M, int K, int q_in_shift
) {
    int64_t G = (int64_t)(K >> 7);
    int64_t total_blks = (int64_t)M * G;
    int tid = threadIdx.x; // 0..127

    __shared__ int64_t smem[128];
    __shared__ uint64_t red[128];

    for (int64_t blk_id = (int64_t)blockIdx.x; blk_id < total_blks; blk_id += (int64_t)gridDim.x) {
        int64_t m = blk_id / G;
        int64_t g = blk_id % G;
        int64_t base_idx = m * (int64_t)K + (g << 7) + (int64_t)tid;
        smem[tid] = (int64_t)X_q[base_idx];
        __syncthreads();

        // 7-stage exact integer Walsh-Hadamard butterfly: 100% int64 +-1 ADD/SUB, ZERO float!
        #pragma unroll
        for (int stride = 1; stride < 128; stride <<= 1) {
            int partner = tid ^ stride;
            int64_t a = smem[tid];
            int64_t b = smem[partner];
            int64_t res = ((tid & stride) == 0) ? (a + b) : (b - a);
            __syncthreads();
            smem[tid] = res;
            __syncthreads();
        }

        int64_t val = smem[tid];
        uint64_t aval = (val < 0) ? (uint64_t)(-val) : (uint64_t)val;
        red[tid] = aval;
        __syncthreads();

        #pragma unroll
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                uint64_t r1 = red[tid + s];
                if (r1 > red[tid]) red[tid] = r1;
            }
            __syncthreads();
        }

        uint64_t amax = red[0];
        int shift = 0;
        if (amax > 7ULL) {
            int bit_len = 64 - __clzll(amax); // floor(log2(amax)) + 1
            // Need amax <= 7 * 2^shift => start at bit_len - 3
            shift = bit_len - 3;
            if (shift < 0) shift = 0;
            if (amax > (7ULL << shift)) shift += 1;
        }

        int exp_raw = shift - q_in_shift;
        int8_t exp_i8 = (amax == 0ULL) ? (int8_t)-126 :
                        (exp_raw > 127 ? (int8_t)127 : (exp_raw < -126 ? (int8_t)-126 : (int8_t)exp_raw));
        if (tid == 0) E8M0_exp[blk_id] = exp_i8;

        int q = 0;
        if (amax != 0ULL) {
            if (shift > 0) {
                int64_t half = 1LL << (shift - 1);
                int64_t q64 = (val >= 0) ? ((val + half) >> shift) : -((-val + half) >> shift);
                q = (q64 > 7LL) ? 7 : ((q64 < -7LL) ? -7 : (int)q64);
            } else {
                q = (val > 7LL) ? 7 : ((val < -7LL) ? -7 : (int)val);
            }
        }
        smem[tid] = (int64_t)((q + 8) & 0xF);
        __syncthreads();

        if (tid < 64) {
            int lo = (int)smem[2 * tid];
            int hi = (int)smem[2 * tid + 1];
            Q_packed[(blk_id << 6) + (int64_t)tid] = (uint8_t)((lo & 0xF) | ((hi & 0xF) << 4));
        }
        __syncthreads();
    }
}

extern "C" void launch_fused_fwht128_e8m0_int4_pure_int(
    const void* X_q, void* Q_packed, void* E8M0_exp, int M, int K, int q_in_shift, void* stream
) {
    if (M <= 0 || K < 128 || (K & 127) != 0) return;
    int64_t total_blks = (int64_t)M * (int64_t)(K >> 7);
    if (total_blks <= 0) return;
    int grid_x = (total_blks > 2147483647LL) ? 65535 : (int)total_blks;
    fused_fwht128_e8m0_int4_pure_int_kernel<<<grid_x, 128, 0, (cudaStream_t)stream>>>(
        (const int32_t*)X_q, (uint8_t*)Q_packed, (int8_t*)E8M0_exp, M, K, q_in_shift
    );
}
