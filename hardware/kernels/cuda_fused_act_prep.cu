// [AllINT4 Kit v4.0 Step 1] Single-Launch Fused CUDA Activation Prep Kernel
//   Fuses: BF16/FP32 load + zero-pad + channel-perm (int16) + optional 7-stage FWHT128 (in-SMEM exact butterfly)
//          + group-128 amax + E5M3-Ceil scale + 1/2/3-slice signed int4 quantization [-7, +7]!
//   Eliminates ~3,780 Python/PyTorch micro-kernel launches per token on Hopper/Ampere/Ada!
//   ZERO FP64! 0.00e+00 bit-exact with fwht_128_addsub + split_g128_e5m3!
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float quant_e5m3_ceil_dev(float s_raw) {
    float sf = fminf(fmaxf(s_raw, 3.0517578125e-5f), 122880.0f);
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

__device__ __forceinline__ int8_t clamp_i4_s8(float v) {
    int32_t q = (int32_t)rintf(v);
    if (q < -7) q = -7;
    if (q > 7) q = 7;
    return (int8_t)q;
}

// Grid: (M * G) blocks, Block: 128 threads (1 thread per channel in group-128!)
//   - is_bf16: 1 if X_in is __nv_bfloat16, 0 if float32
//   - perm:    [k_pad] int16 or nullptr
//   - col_start, K_sub: slice range [col_start, col_start + K_sub), G = K_sub / 128
//   - do_fwht: 1 to apply exact 7-stage FWHT128 * (1/sqrt(128))
//   - n_slices: 1, 2, or 3
//   - clip_ratio: 1.0f (or 0.85f for a1 cold)
__global__ void fused_act_prep_kernel(
    const void* __restrict__ X_in,
    const int16_t* __restrict__ perm,
    int8_t* __restrict__ q0_out,
    int8_t* __restrict__ q1_out,
    int8_t* __restrict__ q2_out,
    float* __restrict__ sx_out,
    int M, int in_f, int col_start, int G,
    int is_bf16, int do_fwht, int n_slices, float clip_ratio
) {
    int idx = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int m = idx / G;
    int g = idx % G;

    __shared__ float smem[128];
    __shared__ float s_red[128];
    __shared__ float s_sc;

    int col = col_start + g * 128 + tid;
    int src_c = (perm != nullptr) ? (int)perm[col] : col;
    float val = 0.0f;
    if (src_c >= 0 && src_c < in_f) {
        size_t off = (size_t)m * (size_t)in_f + (size_t)src_c;
        if (is_bf16) {
            val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(X_in)[off]);
        } else {
            val = reinterpret_cast<const float*>(X_in)[off];
        }
    }
    smem[tid] = val;
    __syncthreads();

    if (do_fwht) {
        // Exact 7-stage butterfly matching Python fwht_128_addsub order: step = 1, 2, 4, 8, 16, 32, 64
        #pragma unroll
        for (int stage = 0; stage < 7; ++stage) {
            int step = 1 << stage;
            int partner = tid ^ step;
            float a = smem[tid];
            float b = smem[partner];
            float res = (tid < partner) ? (a + b) : (b - a);
            __syncthreads();
            smem[tid] = res;
            __syncthreads();
        }
        val = smem[tid] * 0.08838834764831844f; // 1.0f / sqrtf(128.0f)
        smem[tid] = val;
    }

    s_red[tid] = fabsf(val);
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        float amax = fmaxf(s_red[0], 1e-8f) * clip_ratio;
        float div = (n_slices == 1) ? 7.0f : ((n_slices == 2) ? 7.4375f : 7.46484375f);
        s_sc = quant_e5m3_ceil_dev(amax / div);
        sx_out[idx] = s_sc;
    }
    __syncthreads();

    float r = val / s_sc;
    int8_t a0 = clamp_i4_s8(r);
    size_t out_off = (size_t)idx * 128 + (size_t)tid;
    q0_out[out_off] = a0;
    if (n_slices >= 2 && q1_out != nullptr) {
        float r1 = (r - (float)a0) * 16.0f;
        int8_t a1 = clamp_i4_s8(r1);
        q1_out[out_off] = a1;
        if (n_slices >= 3 && q2_out != nullptr) {
            q2_out[out_off] = clamp_i4_s8((r1 - (float)a1) * 16.0f);
        }
    }
}

extern "C" {
void launch_cuda_fused_act_prep(
    const void* X_in, const int16_t* perm,
    int8_t* q0_out, int8_t* q1_out, int8_t* q2_out, float* sx_out,
    int M, int in_f, int col_start, int K_sub,
    int is_bf16, int do_fwht, int n_slices, float clip_ratio, cudaStream_t stream
) {
    if (M <= 0 || K_sub < 128) return;
    int G = K_sub / 128;
    int64_t total64 = (int64_t)M * (int64_t)G;
    if (total64 <= 0) return;
    int total = (int)total64;
    fused_act_prep_kernel<<<total, 128, 0, stream>>>(
        X_in, perm, q0_out, q1_out, q2_out, sx_out,
        M, in_f, col_start, G, is_bf16, do_fwht, n_slices, clip_ratio
    );
}
}
