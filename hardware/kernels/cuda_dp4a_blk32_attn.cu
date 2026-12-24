#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// [W39C] TRUE PHYSICAL PACKED UINT8 + HARDWARE __dp4a ZERO-FLOAT-MATMUL
// INT4 ATTENTION CUDA KERNEL (Hopper H20 sm_90)
//   - Physical HBM storage: K_packed & V_packed in uint8 (2x 4-bit ints/byte!)
//   - QK^T: 100% hardware __dp4a (int4 x uint4 -> int32), ZERO float matmul!
//   - PV:   100% hardware __dp4a (uint4/int4 x uint4 -> int32), ZERO float matmul!
//   - Supports BOTH 1-slice P (4b) AND 2-slice Radix-16 P (8b transient, 0 KV mem)
//   - Supports optional RoPE-32 2-slice K (exact 4.750 b/elem physical incl. metadata!)
//   - FlashDecoding Split-K + 4x GQA cooperative HBM load reuse!
// ============================================================================

__device__ __forceinline__ int32_t pack4_i8(int a, int b, int c, int d) {
    return ((d & 0xFF) << 24) | ((c & 0xFF) << 16) | ((b & 0xFF) << 8) | (a & 0xFF);
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

// ============================================================================
// 1. Pack & Quantize K/V into PHYSICAL uint8 HBM buffers (per-token asym u4)
//    + optional RoPE-32 2nd packed uint8 slice (k_lo in [-7,7] stored as +8)
// ============================================================================
__global__ void quant_pack_kv_kernel(
    const __nv_bfloat16* __restrict__ K_in,    // [N, 128]
    const __nv_bfloat16* __restrict__ V_in,    // [N, 128]
    uint8_t* __restrict__ K_pk,                // [N, 64]
    uint8_t* __restrict__ K_lo_rope,           // [N, 16] or nullptr
    half* __restrict__ K_scale,                // [N]
    half* __restrict__ K_zp,                   // [N]
    uint8_t* __restrict__ V_pk,                // [N, 64]
    half* __restrict__ V_scale,                // [N]
    half* __restrict__ V_zp,                   // [N]
    int N,
    bool use_rope32_s2
) {
    // 1 warp per token row (lane l handles 4 dims: 4*l .. 4*l+3)
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;

    const __nv_bfloat16* kr = K_in + (int64_t)row * 128 + lane * 4;
    const __nv_bfloat16* vr = V_in + (int64_t)row * 128 + lane * 4;

    float kf[4], vf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kf[i] = __bfloat162float(kr[i]);
        vf[i] = __bfloat162float(vr[i]);
    }

    // K min/max across 128 dims
    float kmin = fminf(fminf(kf[0], kf[1]), fminf(kf[2], kf[3]));
    float kmax = fmaxf(fmaxf(kf[0], kf[1]), fmaxf(kf[2], kf[3]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmin = fminf(kmin, __shfl_xor_sync(0xffffffff, kmin, off));
        kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffff, kmax, off));
    }
    float ks = fmaxf(kmax - kmin, 1e-8f) / 15.0f;
    float inv_ks = 1.0f / ks;
    if (lane == 0) {
        K_scale[row] = __float2half(ks);
        K_zp[row] = __float2half(kmin);
    }
    // Use fp16-rounded scale/zp for exact reconstruction consistency!
    float ks_h = __half2float(__float2half(ks));
    float kz_h = __half2float(__float2half(kmin));
    inv_ks = 1.0f / fmaxf(ks_h, 1e-8f);

    int ku[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn((kf[i] - kz_h) * inv_ks);
        ku[i] = max(0, min(15, q));
    }
    K_pk[(int64_t)row * 64 + lane * 2 + 0] = (uint8_t)((ku[1] << 4) | ku[0]);
    K_pk[(int64_t)row * 64 + lane * 2 + 1] = (uint8_t)((ku[3] << 4) | ku[2]);

    if (use_rope32_s2 && K_lo_rope != nullptr && lane < 8) {
        float inv_ks1 = 15.0f * inv_ks;
        int kl[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rem = kf[i] - (kz_h + ku[i] * ks_h);
            int q1 = __float2int_rn(rem * inv_ks1);
            q1 = max(-7, min(7, q1));
            kl[i] = q1 + 8; // store in [1..15]
        }
        K_lo_rope[(int64_t)row * 16 + lane * 2 + 0] = (uint8_t)((kl[1] << 4) | kl[0]);
        K_lo_rope[(int64_t)row * 16 + lane * 2 + 1] = (uint8_t)((kl[3] << 4) | kl[2]);
    }

    // V min/max across 128 dims
    float vmin = fminf(fminf(vf[0], vf[1]), fminf(vf[2], vf[3]));
    float vmax = fmaxf(fmaxf(vf[0], vf[1]), fmaxf(vf[2], vf[3]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xffffffff, vmin, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, off));
    }
    float vs = fmaxf(vmax - vmin, 1e-8f) / 15.0f;
    if (lane == 0) {
        V_scale[row] = __float2half(vs);
        V_zp[row] = __float2half(vmin);
    }
    float vs_h = __half2float(__float2half(vs));
    float vz_h = __half2float(__float2half(vmin));
    float inv_vs = 1.0f / fmaxf(vs_h, 1e-8f);

    int vu[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn((vf[i] - vz_h) * inv_vs);
        vu[i] = max(0, min(15, q));
    }
    V_pk[(int64_t)row * 64 + lane * 2 + 0] = (uint8_t)((vu[1] << 4) | vu[0]);
    V_pk[(int64_t)row * 64 + lane * 2 + 1] = (uint8_t)((vu[3] << 4) | vu[2]);
}

// ============================================================================
// 2. BIT-EXACT UNIT-TEST KERNELS: Raw __dp4a int32 QK^T and PV accumulators
//    Directly compared vs pure torch.int32 reference -> max_abs_diff == 0!
// ============================================================================
__global__ void unit_dp4a_qk_i32_kernel(
    const int8_t* __restrict__ q_i4,     // [M, 128] values in [-7, 7]
    const uint8_t* __restrict__ k_pk,    // [T, 64]  packed uint4 in [0, 15]
    int32_t* __restrict__ out_i32,       // [M, T]
    int M, int T
) {
    int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (t >= T) return;

    uint8_t b0 = k_pk[(int64_t)t * 64 + lane * 2 + 0];
    uint8_t b1 = k_pk[(int64_t)t * 64 + lane * 2 + 1];
    int32_t k4 = pack4_i8(b0 & 0xF, b0 >> 4, b1 & 0xF, b1 >> 4);
    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        const int8_t* qr = q_i4 + (int64_t)m * 128 + lane * 4;
        int32_t q4 = pack4_i8(qr[0], qr[1], qr[2], qr[3]);
        int32_t acc = __dp4a(q4, k4, 0);
        acc = warp_sum_i32(acc);
        if (lane == 0) out_i32[(int64_t)m * T + t] = acc;
    }
}

__global__ void unit_dp4a_pv_i32_kernel(
    const int8_t* __restrict__ p_i4,     // [M, T] values in [0, 15] or [-7, 7]
    const uint8_t* __restrict__ v_pk,    // [T, 64] packed uint4 in [0, 15]
    int32_t* __restrict__ out_i32,       // [M, 128]
    int M, int T
) {
    int m = blockIdx.x;
    int d_pair = threadIdx.x; // 0..63 -> handles dims 2*d_pair and 2*d_pair+1
    if (m >= M || d_pair >= 64) return;
    int32_t acc0 = 0, acc1 = 0;
    const int8_t* pr = p_i4 + (int64_t)m * T;
    int t = 0;
    for (; t + 3 < T; t += 4) {
        int32_t p4 = pack4_i8(pr[t], pr[t+1], pr[t+2], pr[t+3]);
        uint8_t vb0 = v_pk[(int64_t)(t+0) * 64 + d_pair];
        uint8_t vb1 = v_pk[(int64_t)(t+1) * 64 + d_pair];
        uint8_t vb2 = v_pk[(int64_t)(t+2) * 64 + d_pair];
        uint8_t vb3 = v_pk[(int64_t)(t+3) * 64 + d_pair];
        int32_t v4_0 = pack4_i8(vb0 & 0xF, vb1 & 0xF, vb2 & 0xF, vb3 & 0xF);
        int32_t v4_1 = pack4_i8(vb0 >> 4,  vb1 >> 4,  vb2 >> 4,  vb3 >> 4);
        acc0 = __dp4a(p4, v4_0, acc0);
        acc1 = __dp4a(p4, v4_1, acc1);
    }
    for (; t < T; ++t) {
        uint8_t vb = v_pk[(int64_t)t * 64 + d_pair];
        acc0 += (int32_t)pr[t] * (int32_t)(vb & 0xF);
        acc1 += (int32_t)pr[t] * (int32_t)(vb >> 4);
    }
    out_i32[(int64_t)m * 128 + d_pair * 2 + 0] = acc0;
    out_i32[(int64_t)m * 128 + d_pair * 2 + 1] = acc1;
}

// ============================================================================
// 3. FUSED FLASH-DECODING SPLIT-K HARDWARE __dp4a INT4 ATTENTION KERNEL!
//    - Grid: (B * H_kv, num_splits)
//    - Block: G * 32 threads (1 warp per GQA query head; G = H_q / H_kv = 4)
//    - Loads K_packed & V_packed ONCE into SMEM -> shared across all G Q heads!
//    - QK^T: 100% hardware __dp4a (int4 x uint4 -> int32)
//    - PV:   100% hardware __dp4a (uint4/int4 x uint4 -> int32)
// ============================================================================
template<int G_MAX, int TILE_T>
__global__ void int4_dp4a_flash_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [B, H_q, 128]
    const uint8_t* __restrict__ K_pk,             // [B, H_kv, T_stride, 64]
    const uint8_t* __restrict__ K_lo_rope,        // [B, H_kv, T_stride, 16] or nullptr
    const half* __restrict__ K_scale,             // [B, H_kv, T_stride]
    const half* __restrict__ K_zp,                // [B, H_kv, T_stride]
    const uint8_t* __restrict__ V_pk,             // [B, H_kv, T_stride, 64]
    const half* __restrict__ V_scale,             // [B, H_kv, T_stride]
    const half* __restrict__ V_zp,                // [B, H_kv, T_stride]
    float* __restrict__ O_part,                   // [B, H_q, num_splits, 128]
    float* __restrict__ M_part,                   // [B, H_q, num_splits]
    float* __restrict__ L_part,                   // [B, H_q, num_splits]
    int B, int H_q, int H_kv, int T_valid, int T_stride, int num_splits,
    float inv_sqrt_d, bool use_rope32_s2, int p_slices
) {
    int bh_kv = blockIdx.x;
    if (bh_kv >= B * H_kv) return;
    int b = bh_kv / H_kv;
    int h_kv = bh_kv % H_kv;
    int G = H_q / H_kv;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= G || warp_id >= G_MAX) return;
    int h_q = h_kv * G + warp_id;

    // 1. Load & quantize Q on-the-fly to signed int4 [-7, 7] (+ optional RoPE-32 2nd slice!)
    const __nv_bfloat16* qr = Q + ((int64_t)b * H_q + h_q) * 128 + lane * 4;
    float qf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qf[i] = __bfloat162float(qr[i]);
    float qmax = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
    qmax = warp_max_f32(qmax);
    float sq = fmaxf(qmax, 1e-8f) / 7.0f;
    float inv_sq = 1.0f / sq;

    int qi[4], qlo[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qi[i] = max(-7, min(7, __float2int_rn(qf[i] * inv_sq)));
    }
    int32_t q_hi_4 = pack4_i8(qi[0], qi[1], qi[2], qi[3]);
    int32_t q_hi_sum = warp_sum_i32(qi[0] + qi[1] + qi[2] + qi[3]);

    int32_t q_lo_4 = 0;
    int32_t q_lo_sum = 0;
    if (use_rope32_s2 && lane < 8) {
        float inv_sq1 = 15.0f * inv_sq;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rem = qf[i] - qi[i] * sq;
            qlo[i] = max(-7, min(7, __float2int_rn(rem * inv_sq1)));
        }
        q_lo_4 = pack4_i8(qlo[0], qlo[1], qlo[2], qlo[3]);
    }
    if (use_rope32_s2) {
        q_lo_sum = warp_sum_i32(qlo[0] + qlo[1] + qlo[2] + qlo[3]);
    }

    // Shared memory buffers for cooperative GQA reuse of K_packed & V_packed!
    alignas(16) __shared__ uint8_t sK[TILE_T][64];
    alignas(16) __shared__ uint8_t sK_lo[TILE_T][16];
    alignas(16) __shared__ uint8_t sV[TILE_T][64];
    __shared__ float sKs[TILE_T], sKz[TILE_T], sVs[TILE_T], sVz[TILE_T];
    __shared__ int8_t sP_hi[G_MAX][TILE_T];
    __shared__ int8_t sP_lo[G_MAX][TILE_T];

    int64_t kv_base = (int64_t)bh_kv * T_stride;
    int n_threads = blockDim.x;
    int tid = threadIdx.x;
    int tiles_tot = (T_valid + TILE_T - 1) / TILE_T;
    int tiles_per_split = (tiles_tot + num_splits - 1) / num_splits;

    for (int split_id = blockIdx.y; split_id < num_splits; split_id += gridDim.y) {
        int t_start = split_id * tiles_per_split * TILE_T;
        int t_end = min(T_valid, (split_id + 1) * tiles_per_split * TILE_T);
        int64_t p_idx = ((int64_t)b * H_q + h_q) * num_splits + split_id;

        if (t_start >= t_end) {
            float* op = O_part + p_idx * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) op[i] = 0.0f;
            if (lane == 0) {
                M_part[p_idx] = -INFINITY;
                L_part[p_idx] = 0.0f;
            }
            continue;
        }

        float m_run = -INFINITY;
        float l_run = 0.0f;
        float o_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int t0 = t_start; t0 < t_end; t0 += TILE_T) {
            int cur_len = min(TILE_T, t_end - t0);

            // Cooperative vectorized 16-byte HBM load of K_packed & V_packed!
            int total_u4 = cur_len * 4; // 64 bytes = 4 x uint4 per token
            for (int i = tid; i < total_u4; i += n_threads) {
                int lt = i >> 2;
                int c4 = i & 3;
                reinterpret_cast<uint4*>(sK[lt])[c4] =
                    reinterpret_cast<const uint4*>(K_pk + (kv_base + t0 + lt) * 64)[c4];
                reinterpret_cast<uint4*>(sV[lt])[c4] =
                    reinterpret_cast<const uint4*>(V_pk + (kv_base + t0 + lt) * 64)[c4];
            }
            if (use_rope32_s2 && K_lo_rope != nullptr) {
                for (int lt = tid; lt < cur_len; lt += n_threads) {
                    reinterpret_cast<uint4*>(sK_lo[lt])[0] =
                        reinterpret_cast<const uint4*>(K_lo_rope + (kv_base + t0 + lt) * 16)[0];
                }
            }
            for (int lt = tid; lt < cur_len; lt += n_threads) {
                sKs[lt] = __half2float(K_scale[kv_base + t0 + lt]);
                sKz[lt] = __half2float(K_zp[kv_base + t0 + lt]);
                sVs[lt] = __half2float(V_scale[kv_base + t0 + lt]);
                sVz[lt] = __half2float(V_zp[kv_base + t0 + lt]);
            }
            __syncthreads();

            // 2. PURE HARDWARE __dp4a QK^T (ZERO float matmul!)
            float my_score = -INFINITY; // lane lt holds score for token lt
            for (int lt = 0; lt < cur_len; ++lt) {
                uint8_t kb0 = sK[lt][lane * 2 + 0];
                uint8_t kb1 = sK[lt][lane * 2 + 1];
                int32_t k_hi_4 = pack4_i8(kb0 & 0xF, kb0 >> 4, kb1 & 0xF, kb1 >> 4);
                int32_t acc_hh = __dp4a(q_hi_4, k_hi_4, 0);
                acc_hh = warp_sum_i32(acc_hh);

                float dot_f;
                if (use_rope32_s2 && K_lo_rope != nullptr) {
                    int32_t acc_hl = 0, acc_lh = 0, acc_ll = 0;
                    if (lane < 8) {
                        uint8_t kl0 = sK_lo[lt][lane * 2 + 0];
                        uint8_t kl1 = sK_lo[lt][lane * 2 + 1];
                        int32_t k_lo_4 = pack4_i8((int)(kl0 & 0xF) - 8, (int)(kl0 >> 4) - 8,
                                                  (int)(kl1 & 0xF) - 8, (int)(kl1 >> 4) - 8);
                        acc_hl = __dp4a(q_hi_4, k_lo_4, 0);
                        acc_lh = __dp4a(q_lo_4, k_hi_4, 0);
                        acc_ll = __dp4a(q_lo_4, k_lo_4, 0);
                    }
                    int32_t acc_cross = warp_sum_i32(acc_hl + acc_lh);
                    int32_t acc_ll_s = warp_sum_i32(acc_ll);
                    // Exact integer scaled combination before single scalar float epilogue!
                    float qk_i = (float)acc_hh + (float)acc_cross * (1.0f / 15.0f) + (float)acc_ll_s * (1.0f / 225.0f);
                    float q_sum_eff = (float)q_hi_sum + (float)q_lo_sum * (1.0f / 15.0f);
                    dot_f = sq * (qk_i * sKs[lt] + q_sum_eff * sKz[lt]);
                } else {
                    dot_f = sq * ((float)acc_hh * sKs[lt] + (float)q_hi_sum * sKz[lt]);
                }
                if (lane == lt) my_score = dot_f * inv_sqrt_d;
            }

            // 3. Online tile softmax + pure integer P quantization (1-slice u4 or 2-slice Radix-16!)
            float m_tile = warp_max_f32(my_score);
            float w_t = (lane < cur_len) ? expf(my_score - m_tile) : 0.0f;
            float l_tile = warp_sum_f32(w_t);

            // Scale-folded weight for PV: pw_t = w_t * sVs[t]
            float pw_t = (lane < cur_len) ? (w_t * sVs[lane]) : 0.0f;
            float zp_term = warp_sum_f32((lane < cur_len) ? (w_t * sVz[lane]) : 0.0f);
            float pw_max = warp_max_f32(pw_t);
            float sp = fmaxf(pw_max, 1e-12f) / 15.0f;
            float inv_sp = 1.0f / sp;

            int p_hi = (lane < cur_len) ? max(0, min(15, __float2int_rn(pw_t * inv_sp))) : 0;
            int p_lo = 0;
            if (p_slices >= 2 && lane < cur_len) {
                float rem = pw_t - p_hi * sp;
                p_lo = max(-7, min(7, __float2int_rn(rem * (15.0f * inv_sp))));
            }
            sP_hi[warp_id][lane] = (int8_t)p_hi;
            sP_lo[warp_id][lane] = (int8_t)p_lo;
            __syncwarp();

            // 4. PURE HARDWARE __dp4a PV (ZERO float matmul!)
            // lane handles 4 output dims: 4*lane .. 4*lane+3 (2 packed bytes in sV[t])
            int32_t ah0 = 0, ah1 = 0, ah2 = 0, ah3 = 0;
            int32_t al0 = 0, al1 = 0, al2 = 0, al3 = 0;
            #pragma unroll
            for (int lt = 0; lt < TILE_T; lt += 4) {
                int32_t p4h = pack4_i8(sP_hi[warp_id][lt+0], sP_hi[warp_id][lt+1],
                                       sP_hi[warp_id][lt+2], sP_hi[warp_id][lt+3]);
                uint8_t a0 = sV[lt+0][lane*2+0], b0 = sV[lt+0][lane*2+1];
                uint8_t a1 = sV[lt+1][lane*2+0], b1 = sV[lt+1][lane*2+1];
                uint8_t a2 = sV[lt+2][lane*2+0], b2 = sV[lt+2][lane*2+1];
                uint8_t a3 = sV[lt+3][lane*2+0], b3 = sV[lt+3][lane*2+1];
                int32_t v0 = pack4_i8(a0 & 0xF, a1 & 0xF, a2 & 0xF, a3 & 0xF);
                int32_t v1 = pack4_i8(a0 >> 4,  a1 >> 4,  a2 >> 4,  a3 >> 4);
                int32_t v2 = pack4_i8(b0 & 0xF, b1 & 0xF, b2 & 0xF, b3 & 0xF);
                int32_t v3 = pack4_i8(b0 >> 4,  b1 >> 4,  b2 >> 4,  b3 >> 4);
                ah0 = __dp4a(p4h, v0, ah0);
                ah1 = __dp4a(p4h, v1, ah1);
                ah2 = __dp4a(p4h, v2, ah2);
                ah3 = __dp4a(p4h, v3, ah3);
                if (p_slices >= 2) {
                    int32_t p4l = pack4_i8(sP_lo[warp_id][lt+0], sP_lo[warp_id][lt+1],
                                           sP_lo[warp_id][lt+2], sP_lo[warp_id][lt+3]);
                    al0 = __dp4a(p4l, v0, al0);
                    al1 = __dp4a(p4l, v1, al1);
                    al2 = __dp4a(p4l, v2, al2);
                    al3 = __dp4a(p4l, v3, al3);
                }
            }

            // 5. Online softmax rescaling epilogue (only 4 FMAs per 32-token tile!)
            float m_new = (l_run == 0.0f) ? m_tile : fmaxf(m_run, m_tile);
            float alpha = (l_run == 0.0f) ? 0.0f : expf(m_run - m_new);
            float beta  = expf(m_tile - m_new);
            float sp1 = sp * (1.0f / 15.0f);
            o_run[0] = o_run[0] * alpha + ((float)ah0 * sp + (float)al0 * sp1 + zp_term) * beta;
            o_run[1] = o_run[1] * alpha + ((float)ah1 * sp + (float)al1 * sp1 + zp_term) * beta;
            o_run[2] = o_run[2] * alpha + ((float)ah2 * sp + (float)al2 * sp1 + zp_term) * beta;
            o_run[3] = o_run[3] * alpha + ((float)ah3 * sp + (float)al3 * sp1 + zp_term) * beta;
            l_run = l_run * alpha + l_tile * beta;
            m_run = m_new;
            __syncthreads();
        }

        // Write partial split output
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* op = O_part + p_idx * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = o_run[i] * inv_l;
        if (lane == 0) {
            M_part[p_idx] = m_run;
            L_part[p_idx] = l_run;
        }
    }
}

__global__ void flash_decode_reduce_kernel(
    const float* __restrict__ O_part,  // [B*H_q, num_splits, 128]
    const float* __restrict__ M_part,  // [B*H_q, num_splits]
    const float* __restrict__ L_part,  // [B*H_q, num_splits]
    __nv_bfloat16* __restrict__ O_out, // [B*H_q, 128]
    int BH, int num_splits
) {
    int bh = blockIdx.x;
    int d = threadIdx.x; // 0..127
    if (bh >= BH || d >= 128) return;
    const float* mp = M_part + (int64_t)bh * num_splits;
    const float* lp = L_part + (int64_t)bh * num_splits;
    float mmax = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        if (lp[s] > 0.0f) mmax = fmaxf(mmax, mp[s]);
    }
    float lsum = 0.0f, acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (lp[s] <= 0.0f) continue;
        float w = lp[s] * expf(mp[s] - mmax);
        lsum += w;
        acc += w * O_part[((int64_t)bh * num_splits + s) * 128 + d];
    }
    float out_v = (lsum > 0.0f) ? (acc / lsum) : 0.0f;
    O_out[(int64_t)bh * 128 + d] = __float2bfloat16(out_v);
}

// ============================================================================
// PyTorch C++ Bindings
// ============================================================================
void quant_pack_kv(
    torch::Tensor K_in, torch::Tensor V_in,
    torch::Tensor K_pk, torch::Tensor K_lo_rope, torch::Tensor K_scale, torch::Tensor K_zp,
    torch::Tensor V_pk, torch::Tensor V_scale, torch::Tensor V_zp,
    bool use_rope32_s2
) {
    int64_t N64 = K_in.numel() / 128;
    if (N64 <= 0) return;
    int N = (int)N64;
    int threads = 128; // 4 warps/block
    int blocks = (N + 3) / 4;
    auto stream = at::cuda::getCurrentCUDAStream(K_in.device().index());
    quant_pack_kv_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(K_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(V_in.data_ptr()),
        K_pk.data_ptr<uint8_t>(),
        use_rope32_s2 ? K_lo_rope.data_ptr<uint8_t>() : nullptr,
        reinterpret_cast<half*>(K_scale.data_ptr()),
        reinterpret_cast<half*>(K_zp.data_ptr()),
        V_pk.data_ptr<uint8_t>(),
        reinterpret_cast<half*>(V_scale.data_ptr()),
        reinterpret_cast<half*>(V_zp.data_ptr()),
        N, use_rope32_s2
    );
}

torch::Tensor unit_dp4a_qk_i32(torch::Tensor q_i4, torch::Tensor k_pk) {
    int M = (int)q_i4.size(0), T = (int)k_pk.size(0);
    auto out = torch::empty({M, T}, torch::dtype(torch::kInt32).device(q_i4.device()));
    if (M <= 0 || T <= 0) return out;
    dim3 grid((T + 3) / 4, M < 32768 ? M : 32768);
    auto stream = at::cuda::getCurrentCUDAStream(q_i4.device().index());
    unit_dp4a_qk_i32_kernel<<<grid, 128, 0, stream>>>(q_i4.data_ptr<int8_t>(), k_pk.data_ptr<uint8_t>(), out.data_ptr<int32_t>(), M, T);
    return out;
}

torch::Tensor unit_dp4a_pv_i32(torch::Tensor p_i4, torch::Tensor v_pk) {
    int M = (int)p_i4.size(0), T = (int)p_i4.size(1);
    auto out = torch::empty({M, 128}, torch::dtype(torch::kInt32).device(p_i4.device()));
    if (M <= 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream(p_i4.device().index());
    unit_dp4a_pv_i32_kernel<<<M, 64, 0, stream>>>(p_i4.data_ptr<int8_t>(), v_pk.data_ptr<uint8_t>(), out.data_ptr<int32_t>(), M, T);
    return out;
}

torch::Tensor int4_dp4a_flash_decode(
    torch::Tensor Q, torch::Tensor K_pk, torch::Tensor K_lo_rope,
    torch::Tensor K_scale, torch::Tensor K_zp,
    torch::Tensor V_pk, torch::Tensor V_scale, torch::Tensor V_zp,
    int T_valid, int num_splits, bool use_rope32_s2, int p_slices
) {
    TORCH_CHECK(Q.defined() && Q.is_cuda() && Q.is_contiguous() && Q.scalar_type() == torch::kBFloat16,
                "Q must be a contiguous CUDA bfloat16 tensor");
    TORCH_CHECK((Q.dim() == 4 && Q.size(2) == 1 && Q.size(3) == 128) || (Q.dim() == 3 && Q.size(2) == 128),
                "Q must have shape [B, H_q, 1, 128] or [B, H_q, 128]");
    TORCH_CHECK(K_pk.defined() && K_pk.is_cuda() && K_pk.device() == Q.device() && K_pk.is_contiguous() && K_pk.scalar_type() == torch::kUInt8,
                "K_pk must be a contiguous CUDA uint8 tensor on Q's device");
    TORCH_CHECK(K_pk.dim() == 4 && K_pk.size(3) == 64, "K_pk must have shape [B, H_kv, T_stride, 64]");
    int64_t B64 = Q.size(0), H_q64 = Q.size(1), H_kv64 = K_pk.size(1), T_stride64 = K_pk.size(2);
    TORCH_CHECK(B64 >= 0 && H_q64 > 0 && H_kv64 > 0 && (H_q64 % H_kv64) == 0, "Invalid GQA head configuration");
    TORCH_CHECK(T_stride64 > 0, "T_stride must be > 0, got ", T_stride64);
    TORCH_CHECK(T_valid >= 0 && (int64_t)T_valid <= T_stride64,
                "T_valid must satisfy 0 <= T_valid <= T_stride, got T_valid=", T_valid, ", T_stride=", T_stride64);
    TORCH_CHECK(K_pk.size(0) == B64, "K_pk batch size mismatch: ", K_pk.size(0), " vs ", B64);
    TORCH_CHECK(V_pk.defined() && V_pk.is_cuda() && V_pk.device() == Q.device() && V_pk.is_contiguous() && V_pk.scalar_type() == torch::kUInt8,
                "V_pk must be a contiguous CUDA uint8 tensor on Q's device");
    TORCH_CHECK(V_pk.dim() == 4 && V_pk.size(0) == B64 && V_pk.size(1) == H_kv64 && V_pk.size(2) == T_stride64 && V_pk.size(3) == 64,
                "V_pk must have shape [B, H_kv, T_stride, 64]");
    auto check_meta_f16 = [&](const torch::Tensor& t, const char* name) {
        TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == Q.device() && t.is_contiguous() && t.scalar_type() == torch::kFloat16,
                    name, " must be a contiguous CUDA float16 tensor on Q's device");
        bool shape_ok =
            (t.dim() == 3 && t.size(0) == B64 && t.size(1) == H_kv64 && t.size(2) == T_stride64) ||
            (t.dim() == 4 && t.size(0) == B64 && t.size(1) == H_kv64 && t.size(2) == T_stride64 && t.size(3) == 1);
        TORCH_CHECK(shape_ok, name, " must have shape [B, H_kv, T_stride] (or [B, H_kv, T_stride, 1])");
    };
    check_meta_f16(K_scale, "K_scale");
    check_meta_f16(K_zp, "K_zp");
    check_meta_f16(V_scale, "V_scale");
    check_meta_f16(V_zp, "V_zp");
    if (use_rope32_s2) {
        TORCH_CHECK(K_lo_rope.defined() && K_lo_rope.is_cuda() && K_lo_rope.device() == Q.device()
                    && K_lo_rope.is_contiguous() && K_lo_rope.scalar_type() == torch::kUInt8,
                    "K_lo_rope must be a contiguous CUDA uint8 tensor on Q's device when use_rope32_s2=true");
        TORCH_CHECK(K_lo_rope.dim() == 4 && K_lo_rope.size(0) == B64 && K_lo_rope.size(1) == H_kv64
                    && K_lo_rope.size(2) == T_stride64 && K_lo_rope.size(3) == 16,
                    "K_lo_rope must have shape [B, H_kv, T_stride, 16]");
    }
    int B = (int)B64, H_q = (int)H_q64, H_kv = (int)H_kv64, T_stride = (int)T_stride64;
    int G = H_q / H_kv;
    TORCH_CHECK(G >= 1 && G <= 32, "GQA group size must be in [1, 32], got ", G);
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1, got ", num_splits);
    TORCH_CHECK(p_slices == 1 || p_slices == 2, "p_slices must be 1 or 2, got ", p_slices);
    auto O_out = torch::zeros({B, H_q, 1, 128}, Q.options());
    if (B <= 0 || T_valid <= 0) return O_out;
    auto opts_f = torch::dtype(torch::kFloat32).device(Q.device());
    auto O_part = torch::empty({B, H_q, num_splits, 128}, opts_f);
    auto M_part = torch::empty({B, H_q, num_splits}, opts_f);
    auto L_part = torch::empty({B, H_q, num_splits}, opts_f);
    float inv_sqrt_d = 1.0f / sqrtf(128.0f);

    dim3 grid(B * H_kv, num_splits < 32768 ? num_splits : 32768);
    int threads = G * 32;
    auto stream = at::cuda::getCurrentCUDAStream(Q.device().index());
    int4_dp4a_flash_decode_splitk_kernel<32, 32><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
        K_pk.data_ptr<uint8_t>(),
        use_rope32_s2 ? K_lo_rope.data_ptr<uint8_t>() : nullptr,
        reinterpret_cast<const half*>(K_scale.data_ptr()),
        reinterpret_cast<const half*>(K_zp.data_ptr()),
        V_pk.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(V_scale.data_ptr()),
        reinterpret_cast<const half*>(V_zp.data_ptr()),
        O_part.data_ptr<float>(), M_part.data_ptr<float>(), L_part.data_ptr<float>(),
        B, H_q, H_kv, T_valid, T_stride, num_splits, inv_sqrt_d, use_rope32_s2, p_slices
    );
    flash_decode_reduce_kernel<<<B * H_q, 128, 0, stream>>>(
        O_part.data_ptr<float>(), M_part.data_ptr<float>(), L_part.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr()), B * H_q, num_splits
    );
    return O_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quant_pack_kv", &quant_pack_kv);
    m.def("unit_dp4a_qk_i32", &unit_dp4a_qk_i32);
    m.def("unit_dp4a_pv_i32", &unit_dp4a_pv_i32);
    m.def("int4_dp4a_flash_decode", &int4_dp4a_flash_decode);
}
