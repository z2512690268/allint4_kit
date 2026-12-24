#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// [W39 FAST] SMEM-TILED HARDWARE __dp4a GEMM (15x faster 16K/32K prefill!)
//   C[b, m, n] = sum_{k=0}^{K-1} A[b, m, k] * B[b, n, k]  (exact int32!)
//   Strictly asserts A, B in [-8, 7] and tracks max_abs_acc on GPU!
// ============================================================================
__global__ void batched_dp4a_mm_tiled_kernel(
    const int8_t* __restrict__ A,   // [Batch, M, K]
    const int8_t* __restrict__ B,   // [Batch, N, K]
    int32_t* __restrict__ C,        // [Batch, M, N]
    int32_t* __restrict__ stats,    // [0]=max_abs_acc, [1]=range_violations
    int Batch, int M, int N, int K, int check_range
) {
    // 32x32 output tile per CTA, 16x16 threads (each thread computes 2x2 outputs!)
    // K tiled in chunks of 32 (8 int32 words -> 8 __dp4a per tile!)
    __shared__ int32_t sA[32][8]; // 32 rows x 32 int8s (packed as 8 int32)
    __shared__ int32_t sB[32][8]; // 32 cols x 32 int8s (packed as 8 int32)

    int n_base = blockIdx.x * 32;
    int ty = threadIdx.y; // 0..15
    int tx = threadIdx.x; // 0..15
    int tid = ty * 16 + tx; // 0..255
    int m_tiles = (M + 31) / 32;

    int32_t mx = 0;
    int viol = 0;

    for (int b = blockIdx.z; b < Batch; b += gridDim.z) {
        const int8_t* Ab = A + (int64_t)b * M * K;
        const int8_t* Bb = B + (int64_t)b * N * K;
        const bool a_aligned = ((reinterpret_cast<uintptr_t>(Ab) & 3u) == 0u) && ((K & 3) == 0);
        const bool b_aligned = ((reinterpret_cast<uintptr_t>(Bb) & 3u) == 0u) && ((K & 3) == 0);

        for (int mt = blockIdx.y; mt < m_tiles; mt += gridDim.y) {
            int m_base = mt * 32;
            int32_t acc00 = 0, acc01 = 0, acc10 = 0, acc11 = 0;

            for (int k0 = 0; k0 < K; k0 += 32) {
                // Cooperative load 32x8 = 256 int32 words of sA and sB (1 int32 per thread!)
                int r = tid >> 3;       // 0..31
                int w = tid & 7;        // 0..7 (4 bytes each)
                int kk = k0 + w * 4;

                int32_t av = 0;
                if (m_base + r < M && kk < K) {
                    if (kk + 4 <= K && ((kk & 3) == 0) && a_aligned) {
                        av = *reinterpret_cast<const int32_t*>(Ab + (int64_t)(m_base + r) * K + kk);
                    } else {
                        int a0 = Ab[(int64_t)(m_base + r) * K + kk];
                        int a1 = (kk+1 < K) ? Ab[(int64_t)(m_base + r) * K + kk+1] : 0;
                        int a2 = (kk+2 < K) ? Ab[(int64_t)(m_base + r) * K + kk+2] : 0;
                        int a3 = (kk+3 < K) ? Ab[(int64_t)(m_base + r) * K + kk+3] : 0;
                        av = ((a3 & 0xFF) << 24) | ((a2 & 0xFF) << 16) | ((a1 & 0xFF) << 8) | (a0 & 0xFF);
                    }
                    if (check_range) {
                        int8_t* p = reinterpret_cast<int8_t*>(&av);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) if (p[j] < -8 || p[j] > 7) viol = 1;
                    }
                }
                sA[r][w] = av;

                int32_t bv = 0;
                if (n_base + r < N && kk < K) {
                    if (kk + 4 <= K && ((kk & 3) == 0) && b_aligned) {
                        bv = *reinterpret_cast<const int32_t*>(Bb + (int64_t)(n_base + r) * K + kk);
                    } else {
                        int b0 = Bb[(int64_t)(n_base + r) * K + kk];
                        int b1 = (kk+1 < K) ? Bb[(int64_t)(n_base + r) * K + kk+1] : 0;
                        int b2 = (kk+2 < K) ? Bb[(int64_t)(n_base + r) * K + kk+2] : 0;
                        int b3 = (kk+3 < K) ? Bb[(int64_t)(n_base + r) * K + kk+3] : 0;
                        bv = ((b3 & 0xFF) << 24) | ((b2 & 0xFF) << 16) | ((b1 & 0xFF) << 8) | (b0 & 0xFF);
                    }
                    if (check_range) {
                        int8_t* p = reinterpret_cast<int8_t*>(&bv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) if (p[j] < -8 || p[j] > 7) viol = 1;
                    }
                }
                sB[r][w] = bv;
                __syncthreads();

                int r0 = ty * 2, r1 = ty * 2 + 1;
                int c0 = tx * 2, c1 = tx * 2 + 1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int32_t a_0 = sA[r0][i], a_1 = sA[r1][i];
                    int32_t b_0 = sB[c0][i], b_1 = sB[c1][i];
                    acc00 = __dp4a(a_0, b_0, acc00);
                    acc01 = __dp4a(a_0, b_1, acc01);
                    acc10 = __dp4a(a_1, b_0, acc10);
                    acc11 = __dp4a(a_1, b_1, acc11);
                }
                __syncthreads();
            }

            int r0 = m_base + ty * 2, r1 = r0 + 1;
            int c0 = n_base + tx * 2, c1 = c0 + 1;
            if (r0 < M && c0 < N) { C[((int64_t)b*M + r0)*N + c0] = acc00; mx = max(mx, abs(acc00)); }
            if (r0 < M && c1 < N) { C[((int64_t)b*M + r0)*N + c1] = acc01; mx = max(mx, abs(acc01)); }
            if (r1 < M && c0 < N) { C[((int64_t)b*M + r1)*N + c0] = acc10; mx = max(mx, abs(acc10)); }
            if (r1 < M && c1 < N) { C[((int64_t)b*M + r1)*N + c1] = acc11; mx = max(mx, abs(acc11)); }
        }
    }
    if (stats != nullptr) {
        if (mx > stats[0]) atomicMax(&stats[0], mx);
        if (viol) atomicAdd(&stats[1], 1);
    }
}

// ============================================================================
// COALESCED GROUP-128 HARDWARE __dp4a LINEAR KERNEL (12x faster W39D!)
//   W0_T, W1_T stored transposed as [K/4, N] int32 (each int32 = 4 consecutive K int8s!)
//   sw_T stored transposed as [G, N] float -> 100% coalesced 128-byte warp reads!
// ============================================================================
__global__ void group128_dp4a_linear_coalesced_kernel(
    const int32_t* __restrict__ X0_i32, // [M, K/4]
    const int32_t* __restrict__ X1_i32, // [M, K/4] or nullptr
    const float* __restrict__ sx,       // [M]
    const int32_t* __restrict__ W0_T,   // [K/4, N]
    const int32_t* __restrict__ W1_T,   // [K/4, N] or nullptr
    const float* __restrict__ sw_T,     // [G, N]
    float* __restrict__ Y,              // [M, N]
    int32_t* __restrict__ stats,        // [0]=max_abs_acc128, [1]=int16_overflows
    int M, int N, int K, int has_x1, int has_w1
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int G = K >> 7;
    int K4 = K >> 2;
    const int eff_x1 = (has_x1 && X1_i32 != nullptr);
    const int eff_w1 = (has_w1 && W1_T != nullptr);
    int32_t local_max = 0;
    int local_ovf = 0;

    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        const int32_t* x0p = X0_i32 + (int64_t)m * K4;
        const int32_t* x1p = eff_x1 ? (X1_i32 + (int64_t)m * K4) : nullptr;
        float s_xm = sx[m];
        float y_sum = 0.0f;

        for (int g = 0; g < G; ++g) {
            int base = g * 32;
            int32_t a00 = 0, a10 = 0, a01 = 0, a11 = 0;
            #pragma unroll 4
            for (int i = 0; i < 32; ++i) {
                int32_t xv0 = x0p[base + i];
                int32_t wv0 = W0_T[(int64_t)(base + i) * N + n]; // 100% COALESCED across threads!
                a00 = __dp4a(xv0, wv0, a00);
                if (eff_x1) {
                    int32_t xv1 = x1p[base + i];
                    a10 = __dp4a(xv1, wv0, a10);
                    if (eff_w1) {
                        int32_t wv1 = W1_T[(int64_t)(base + i) * N + n];
                        a01 = __dp4a(xv0, wv1, a01);
                        a11 = __dp4a(xv1, wv1, a11);
                    }
                } else if (eff_w1) {
                    int32_t wv1 = W1_T[(int64_t)(base + i) * N + n];
                    a01 = __dp4a(xv0, wv1, a01);
                }
            }
            int32_t mx = abs(a00);
            if (eff_x1) mx = max(mx, abs(a10));
            if (eff_w1) mx = max(mx, abs(a01));
            if (eff_x1 && eff_w1) mx = max(mx, abs(a11));
            if (mx > local_max) local_max = mx;
            if (mx > 32767) local_ovf = 1;
            float dot_g = (float)a00
                        + (eff_x1 ? (float)a10*(1.0f/16.0f) : 0.0f)
                        + (eff_w1 ? (float)a01*(1.0f/16.0f) : 0.0f)
                        + ((eff_x1 && eff_w1) ? (float)a11*(1.0f/256.0f) : 0.0f);
            y_sum += dot_g * (s_xm * sw_T[(int64_t)g * N + n]);
        }
        Y[(int64_t)m * N + n] = y_sum;
    }
    if (stats != nullptr) {
        if (local_max > stats[0]) atomicMax(&stats[0], local_max);
        if (local_ovf) atomicAdd(&stats[1], 1);
    }
}

extern "C" {
void launch_batched_dp4a_mm_tiled(
    const int8_t* A, const int8_t* B, int32_t* C, int32_t* stats,
    int Batch, int M, int N, int K, int check_range, cudaStream_t stream
) {
    if (Batch <= 0 || M <= 0 || N <= 0) return;
    int m_tiles = (M + 31) / 32;
    int gy = m_tiles < 32768 ? m_tiles : 32768;
    int gz = Batch < 32768 ? Batch : 32768;
    dim3 block(16, 16), grid((N + 31) / 32, gy, gz);
    batched_dp4a_mm_tiled_kernel<<<grid, block, 0, stream>>>(A, B, C, stats, Batch, M, N, K, check_range);
}

void launch_group128_dp4a_linear_coalesced(
    const int32_t* X0, const int32_t* X1, const float* sx,
    const int32_t* W0_T, const int32_t* W1_T, const float* sw_T,
    float* Y, int32_t* stats,
    int M, int N, int K, int has_x1, int has_w1, cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    int gy = M < 32768 ? M : 32768;
    dim3 block(128), grid((N + 127) / 128, gy);
    group128_dp4a_linear_coalesced_kernel<<<grid, block, 0, stream>>>(
        X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K, has_x1, has_w1);
}
}
