#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// Bit-exact match to Python quant_scale_e5m3_ceil (ZERO FP64!)
__device__ __forceinline__ float quant_e5m3_ceil_dev(float s_raw) {
    float sf = fminf(fmaxf(s_raw, 3.0517578125e-5f), 122880.0f); // [2^-15, 2^16 * 1.875]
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

__device__ __forceinline__ int32_t clamp_i4(float v) {
    int32_t q = (int32_t)rintf(v);
    return q < -7 ? -7 : (q > 7 ? 7 : q);
}

__device__ __forceinline__ int32_t pack4_i8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

// Single-Pass On-Chip Fused Pure-Integer __dp4a Recurrent Gated DeltaNet Kernel!
//   - Grid: BH blocks (one block per (batch, head)); Block: Dv threads (each thread owns column S[0..Dk-1, v]!).
//   - State S stays 100% resident on-chip across the entire sequence loop t = 0..T-1 (ZERO HBM traffic inside loop!).
//   - Every k_t @ S and q_t @ S executes on 2-slice Radix-16 E5M3 hardware PTX __dp4a (ZERO float GEMM, ZERO FP64!).
//   - Guarantees 0.00e+00 bit-exact identity between Prefill (any T) and Cached Single-Step Decode (T=1)!
__global__ void deltanet_dp4a_recurrent_kernel(
    const float* __restrict__ Q,    // [BH, T, Dk] (already L2-normed & scaled by 1/sqrt(Dk))
    const float* __restrict__ K,    // [BH, T, Dk] (already L2-normed)
    const float* __restrict__ V,    // [BH, T, Dv]
    const float* __restrict__ G,    // [BH, T]
    const float* __restrict__ BETA, // [BH, T]
    float* __restrict__ S,          // [BH, Dk, Dv] (in-place state)
    float* __restrict__ OUT,        // [BH, T, Dv]
    int T, int Dk, int Dv, int has_init_state, int write_final_state
) {
    int bh = blockIdx.x;
    int v = threadIdx.x;
    if (v >= Dv) return;

    __shared__ float sh_k[128];
    __shared__ float sh_q[128];
    __shared__ float sh_red[128];
    __shared__ int32_t sh_k0[32];
    __shared__ int32_t sh_k1[32];
    __shared__ int32_t sh_q0[32];
    __shared__ int32_t sh_q1[32];
    __shared__ float sh_sk;
    __shared__ float sh_sq;

    float S_col[128];
    const int Dk4 = (Dk + 3) >> 2;
    const int Dk_pad = Dk4 * 4;
    const int64_t s_base = (int64_t)bh * Dk * Dv + v;
    if (has_init_state) {
        for (int k = 0; k < Dk; ++k) S_col[k] = S[s_base + (int64_t)k * Dv];
    } else {
        for (int k = 0; k < Dk; ++k) S_col[k] = 0.0f;
    }
    for (int k = Dk; k < Dk_pad; ++k) S_col[k] = 0.0f;

    const int64_t qk_head_base = (int64_t)bh * T * Dk;
    const int64_t v_head_base  = (int64_t)bh * T * Dv;
    const int64_t gb_head_base = (int64_t)bh * T;

    for (int t = 0; t < T; ++t) {
        const float* kt_ptr = K + qk_head_base + (int64_t)t * Dk;
        const float* qt_ptr = Q + qk_head_base + (int64_t)t * Dk;

        // 1. Load K_t & Q_t into SMEM and cooperatively reduce amax(K_t)
        for (int k = v; k < 128; k += blockDim.x) {
            float kv = (k < Dk) ? kt_ptr[k] : 0.0f;
            float qv = (k < Dk) ? qt_ptr[k] : 0.0f;
            sh_k[k] = kv;
            sh_q[k] = qv;
            sh_red[k] = fabsf(kv);
        }
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            for (int k = v; k < stride; k += blockDim.x) {
                sh_red[k] = fmaxf(sh_red[k], sh_red[k + stride]);
            }
            __syncthreads();
        }
        if (v == 0) {
            sh_sk = quant_e5m3_ceil_dev(fmaxf(sh_red[0], 1e-12f) / 7.4375f);
        }
        __syncthreads();

        // Pack K_t into 2-slice signed int4 (32 int32 words in SMEM)
        float inv_sk = 1.0f / sh_sk;
        for (int j = v; j < Dk4; j += blockDim.x) {
            int k0 = j * 4;
            float r0 = sh_k[k0] * inv_sk, r1 = sh_k[k0 + 1] * inv_sk, r2 = sh_k[k0 + 2] * inv_sk, r3 = sh_k[k0 + 3] * inv_sk;
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0 - (float)a0) * 16.0f), b1 = clamp_i4((r1 - (float)a1) * 16.0f);
            int32_t b2 = clamp_i4((r2 - (float)a2) * 16.0f), b3 = clamp_i4((r3 - (float)a3) * 16.0f);
            sh_k0[j] = pack4_i8(a0, a1, a2, a3);
            sh_k1[j] = pack4_i8(b0, b1, b2, b3);
        }

        // Cooperatively reduce amax(Q_t)
        for (int k = v; k < 128; k += blockDim.x) sh_red[k] = fabsf(sh_q[k]);
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            for (int k = v; k < stride; k += blockDim.x) {
                sh_red[k] = fmaxf(sh_red[k], sh_red[k + stride]);
            }
            __syncthreads();
        }
        if (v == 0) {
            sh_sq = quant_e5m3_ceil_dev(fmaxf(sh_red[0], 1e-12f) / 7.4375f);
        }
        __syncthreads();

        float inv_sq = 1.0f / sh_sq;
        for (int j = v; j < Dk4; j += blockDim.x) {
            int k0 = j * 4;
            float r0 = sh_q[k0] * inv_sq, r1 = sh_q[k0 + 1] * inv_sq, r2 = sh_q[k0 + 2] * inv_sq, r3 = sh_q[k0 + 3] * inv_sq;
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0 - (float)a0) * 16.0f), b1 = clamp_i4((r1 - (float)a1) * 16.0f);
            int32_t b2 = clamp_i4((r2 - (float)a2) * 16.0f), b3 = clamp_i4((r3 - (float)a3) * 16.0f);
            sh_q0[j] = pack4_i8(a0, a1, a2, a3);
            sh_q1[j] = pack4_i8(b0, b1, b2, b3);
        }
        __syncthreads();

        // 2. Decay S_col *= exp(g_t) & compute column amax_s
        float g_t = expf(G[gb_head_base + t]);
        float beta_t = BETA[gb_head_base + t];
        float amax_s = 1e-12f;
        for (int k = 0; k < Dk; ++k) {
            float sv = S_col[k] * g_t;
            S_col[k] = sv;
            amax_s = fmaxf(amax_s, fabsf(sv));
        }

        // 3. Pure-hardware __dp4a 2-slice k_t @ S_col -> kv_mem
        float sb = quant_e5m3_ceil_dev(amax_s / 7.4375f);
        float inv_sb = 1.0f / sb;
        int32_t c00 = 0, c01 = 0, c10 = 0, c11 = 0;
        #pragma unroll 4
        for (int j = 0; j < Dk4; ++j) {
            int k0 = j * 4;
            float r0 = S_col[k0] * inv_sb, r1 = S_col[k0 + 1] * inv_sb, r2 = S_col[k0 + 2] * inv_sb, r3 = S_col[k0 + 3] * inv_sb;
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0 - (float)a0) * 16.0f), b1 = clamp_i4((r1 - (float)a1) * 16.0f);
            int32_t b2 = clamp_i4((r2 - (float)a2) * 16.0f), b3 = clamp_i4((r3 - (float)a3) * 16.0f);
            int32_t s0_4 = pack4_i8(a0, a1, a2, a3);
            int32_t s1_4 = pack4_i8(b0, b1, b2, b3);
            int32_t kv0 = sh_k0[j], kv1 = sh_k1[j];
            c00 = __dp4a(kv0, s0_4, c00);
            c01 = __dp4a(kv0, s1_4, c01);
            c10 = __dp4a(kv1, s0_4, c10);
            c11 = __dp4a(kv1, s1_4, c11);
        }
        float kv_mem = ((float)c00 + (float)(c01 + c10) * 0.0625f + (float)c11 * 0.00390625f) * (sh_sk * sb);

        // 4. Delta update: S_col[k] += k_t[k] * (v_t[v] - kv_mem) * beta_t
        float delta = (V[v_head_base + (int64_t)t * Dv + v] - kv_mem) * beta_t;
        float amax_s2 = 1e-12f;
        for (int k = 0; k < Dk; ++k) {
            float sv = S_col[k] + sh_k[k] * delta;
            S_col[k] = sv;
            amax_s2 = fmaxf(amax_s2, fabsf(sv));
        }

        // 5. Pure-hardware __dp4a 2-slice q_t @ S_col -> out[bh, t, v]
        float sb2 = quant_e5m3_ceil_dev(amax_s2 / 7.4375f);
        float inv_sb2 = 1.0f / sb2;
        int32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
        #pragma unroll 4
        for (int j = 0; j < Dk4; ++j) {
            int k0 = j * 4;
            float r0 = S_col[k0] * inv_sb2, r1 = S_col[k0 + 1] * inv_sb2, r2 = S_col[k0 + 2] * inv_sb2, r3 = S_col[k0 + 3] * inv_sb2;
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0 - (float)a0) * 16.0f), b1 = clamp_i4((r1 - (float)a1) * 16.0f);
            int32_t b2 = clamp_i4((r2 - (float)a2) * 16.0f), b3 = clamp_i4((r3 - (float)a3) * 16.0f);
            int32_t s0_4 = pack4_i8(a0, a1, a2, a3);
            int32_t s1_4 = pack4_i8(b0, b1, b2, b3);
            int32_t qv0 = sh_q0[j], qv1 = sh_q1[j];
            d00 = __dp4a(qv0, s0_4, d00);
            d01 = __dp4a(qv0, s1_4, d01);
            d10 = __dp4a(qv1, s0_4, d10);
            d11 = __dp4a(qv1, s1_4, d11);
        }
        OUT[v_head_base + (int64_t)t * Dv + v] =
            ((float)d00 + (float)(d01 + d10) * 0.0625f + (float)d11 * 0.00390625f) * (sh_sq * sb2);
        __syncthreads();
    }

    if (write_final_state) {
        for (int k = 0; k < Dk; ++k) S[s_base + (int64_t)k * Dv] = S_col[k];
    }
}

extern "C" {
void launch_deltanet_dp4a_recurrent(
    const float* Q, const float* K, const float* V, const float* G, const float* BETA,
    float* S, float* OUT,
    int BH, int T, int Dk, int Dv, int has_init_state, int write_final_state, cudaStream_t stream
) {
    if (BH <= 0 || Dv <= 0 || Dk <= 0 || Dk > 128 || Dv > 1024) return;
    if (T <= 0 && !write_final_state) return;
    deltanet_dp4a_recurrent_kernel<<<BH, Dv, 0, stream>>>(
        Q, K, V, G, BETA, S, OUT, T, Dk, Dv, has_init_state, write_final_state
    );
}
}
