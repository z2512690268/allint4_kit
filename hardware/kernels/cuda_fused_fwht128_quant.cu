#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// Single-Pass On-Chip Fused Bulk-FWHT128 (7-stage +-1 butterfly, ZERO multiplies!) + E5M3-Ceil Scale + Packed uint8 INT4!
// Each block of 128 threads processes ONE group-128 block in SMEM/registers -> ZERO intermediate HBM round-trip!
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
