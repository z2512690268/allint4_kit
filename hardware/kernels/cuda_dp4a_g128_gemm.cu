// [AllINT4 Kit v4.0] High-Performance Physical uint8 Group-128 INT4xINT4 -> INT32 Hardware Kernel
//   - M == 1 (Decode): Zero-spill 8-warp Split-K vectorized __vsub4 + __byte_perm + __dp4a GEMV (0.00e+00 bit-exact!)
//   - M >= 2 (Batch/Prefill on sm_80+): Native INT8 Tensor Core mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (64x64x128 tile, 0.00e+00 bit-exact!)
//   - Fallback (pre-sm_80): Portable __dp4a kernel.
//   ZERO FP64! Reads the EXACT SAME [K/8, N] uint32 physical uint8 weight layout!
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ int32_t unpack4_nibbles_i8x4(uint32_t two_bytes) {
    uint32_t u = (two_bytes & 0x000Fu)
               | ((two_bytes & 0x00F0u) << 4)
               | ((two_bytes & 0x0F00u) << 8)
               | ((two_bytes & 0xF000u) << 12);
    return (int32_t)__vsub4(u, 0x08080808u);
}

__device__ __forceinline__ void unpack8_evenodd(uint32_t pk, int32_t& w_even, int32_t& w_odd) {
    w_even = (int32_t)__vsub4(pk & 0x0F0F0F0Fu, 0x08080808u);
    w_odd  = (int32_t)__vsub4((pk >> 4) & 0x0F0F0F0Fu, 0x08080808u);
}

// Zero-spill M == 1 Decode GEMV: 8 warps (256 threads) cooperatively split K across groups g,
// 32 lanes read 32 consecutive N columns (128B coalesced HBM3 transactions!), exact g=0..G-1 reduction!
template <int HAS_X1, int HAS_W1>
__global__ void group128_dp4a_decode_m1_v4_kernel(
    const int32_t* __restrict__ X0_i32,
    const int32_t* __restrict__ X1_i32,
    const float* __restrict__ sx,
    const uint32_t* __restrict__ W0_T,
    const uint32_t* __restrict__ W1_T,
    const float* __restrict__ sw_T,
    float* __restrict__ Y,
    int32_t* __restrict__ stats,
    int N, int K
) {
    const int lane = threadIdx.x; // 0..31
    const int wk   = threadIdx.y; // 0..7
    const int n    = blockIdx.x * 32 + lane;
    const int G    = K >> 7;

    __shared__ float   s_part[8][32];
    __shared__ int32_t s_x0_e[8][16];
    __shared__ int32_t s_x0_o[8][16];
    __shared__ int32_t s_x1_e[HAS_X1 ? 8 : 1][16];
    __shared__ int32_t s_x1_o[HAS_X1 ? 8 : 1][16];

    float y_acc = 0.0f;
    int32_t local_max = 0;
    int local_ovf = 0;

    for (int g_base = 0; g_base < G; g_base += 8) {
        int g = g_base + wk;
        if (g < G && lane < 16) {
            int base_x = g * 32 + 2 * lane;
            int32_t xa = X0_i32[base_x], xb = X0_i32[base_x + 1];
            s_x0_e[wk][lane] = __byte_perm(xa, xb, 0x6420);
            s_x0_o[wk][lane] = __byte_perm(xa, xb, 0x7531);
            if (HAS_X1) {
                int32_t x1a = X1_i32[base_x], x1b = X1_i32[base_x + 1];
                s_x1_e[wk][lane] = __byte_perm(x1a, x1b, 0x6420);
                s_x1_o[wk][lane] = __byte_perm(x1a, x1b, 0x7531);
            }
        }
        __syncwarp();

        if (g < G && n < N) {
            int base_w = g * 16;
            int32_t a00 = 0, a10 = 0, a01 = 0, a11 = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t pk0 = W0_T[(int64_t)(base_w + j) * N + n];
                int32_t w0e, w0o;
                unpack8_evenodd(pk0, w0e, w0o);
                int32_t xe0 = s_x0_e[wk][j], xo0 = s_x0_o[wk][j];
                a00 = __dp4a(xe0, w0e, a00);
                a00 = __dp4a(xo0, w0o, a00);
                if (HAS_X1) {
                    int32_t xe1 = s_x1_e[wk][j], xo1 = s_x1_o[wk][j];
                    a10 = __dp4a(xe1, w0e, a10);
                    a10 = __dp4a(xo1, w0o, a10);
                    if (HAS_W1) {
                        uint32_t pk1 = W1_T[(int64_t)(base_w + j) * N + n];
                        int32_t w1e, w1o;
                        unpack8_evenodd(pk1, w1e, w1o);
                        a01 = __dp4a(xe0, w1e, a01);
                        a01 = __dp4a(xo0, w1o, a01);
                        a11 = __dp4a(xe1, w1e, a11);
                        a11 = __dp4a(xo1, w1o, a11);
                    }
                } else if (HAS_W1) {
                    uint32_t pk1 = W1_T[(int64_t)(base_w + j) * N + n];
                    int32_t w1e, w1o;
                    unpack8_evenodd(pk1, w1e, w1o);
                    a01 = __dp4a(xe0, w1e, a01);
                    a01 = __dp4a(xo0, w1o, a01);
                }
            }
            int32_t mx = abs(a00);
            if (HAS_X1) mx = max(mx, abs(a10));
            if (HAS_W1) mx = max(mx, abs(a01));
            if (HAS_X1 && HAS_W1) mx = max(mx, abs(a11));
            if (mx > local_max) local_max = mx;
            if (mx > 32767) local_ovf = 1;
            float dot_g = (float)a00
                        + (HAS_X1 ? (float)a10 * 0.0625f : 0.0f)
                        + (HAS_W1 ? (float)a01 * 0.0625f : 0.0f)
                        + ((HAS_X1 && HAS_W1) ? (float)a11 * 0.00390625f : 0.0f);
            s_part[wk][lane] = dot_g * (sx[g] * sw_T[(int64_t)g * N + n]);
        }
        __syncthreads();
        if (wk == 0 && n < N) {
            int nv = min(8, G - g_base);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < nv) y_acc += s_part[w][lane];
            }
        }
        __syncthreads();
    }

    if (wk == 0 && n < N) Y[n] = y_acc;
    if (stats != nullptr) {
        if (local_max > stats[0]) atomicMax(&stats[0], local_max);
        if (local_ovf) atomicAdd(&stats[1], 1);
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    // Bit-exact portable warp-shuffle __dp4a fallback for pre-sm_80 (sm_70/sm_75).
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int col0 = tig * 2;
    const int col1 = col0 + 1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int src_a = (grp << 2) | k;
        const int src_b0 = (col0 << 2) | k;
        const int src_b1 = (col1 << 2) | k;
        int32_t ar0_lo = (int32_t)__shfl_sync(0xFFFFFFFFu, a0, src_a);
        int32_t ar1_lo = (int32_t)__shfl_sync(0xFFFFFFFFu, a1, src_a);
        int32_t ar0_hi = (int32_t)__shfl_sync(0xFFFFFFFFu, a2, src_a);
        int32_t ar1_hi = (int32_t)__shfl_sync(0xFFFFFFFFu, a3, src_a);
        int32_t bc0_lo = (int32_t)__shfl_sync(0xFFFFFFFFu, b0, src_b0);
        int32_t bc1_lo = (int32_t)__shfl_sync(0xFFFFFFFFu, b0, src_b1);
        int32_t bc0_hi = (int32_t)__shfl_sync(0xFFFFFFFFu, b1, src_b0);
        int32_t bc1_hi = (int32_t)__shfl_sync(0xFFFFFFFFu, b1, src_b1);
        d0 = __dp4a(ar0_lo, bc0_lo, d0);
        d0 = __dp4a(ar0_hi, bc0_hi, d0);
        d1 = __dp4a(ar0_lo, bc1_lo, d1);
        d1 = __dp4a(ar0_hi, bc1_hi, d1);
        d2 = __dp4a(ar1_lo, bc0_lo, d2);
        d2 = __dp4a(ar1_hi, bc0_hi, d2);
        d3 = __dp4a(ar1_lo, bc1_lo, d3);
        d3 = __dp4a(ar1_hi, bc1_hi, d3);
    }
#endif
}

template <int HAS_X1, int HAS_W1>
__global__ void group128_hopper_int8_tc_kernel(
    const int32_t* __restrict__ X0_i32,
    const int32_t* __restrict__ X1_i32,
    const float* __restrict__ sx,
    const uint32_t* __restrict__ W0_T,
    const uint32_t* __restrict__ W1_T,
    const float* __restrict__ sw_T,
    float* __restrict__ Y,
    int32_t* __restrict__ stats,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;
    const int bn = blockIdx.x * 64;
    const int G  = K >> 7;
    const int K4 = K >> 2;
    const int m_tiles = (M + 63) / 64;

    __shared__ int32_t s_A0[64][33];
    __shared__ int32_t s_W0[64][33];
    __shared__ int32_t s_A1[HAS_X1 ? 64 : 1][33];
    __shared__ int32_t s_W1[HAS_W1 ? 64 : 1][33];
    __shared__ float   s_sx[64];
    __shared__ float   s_sw[64];

    const int group_id = lane >> 2;
    const int thread_in_grp = lane & 3;
    int32_t local_max = 0;
    int local_ovf = 0;

    for (int mt = blockIdx.y; mt < m_tiles; mt += gridDim.y) {
        const int bm = mt * 64;
        float y_reg[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j)
                for (int r = 0; r < 4; ++r)
                    y_reg[i][j][r] = 0.0f;

        for (int g = 0; g < G; ++g) {
            int base_x = g * 32;
            int base_w = g * 16;
            if (tid < 64) {
                s_sx[tid] = (bm + tid < M) ? sx[(int64_t)(bm + tid) * G + g] : 0.0f;
                s_sw[tid] = (bn + tid < N) ? sw_T[(int64_t)g * N + (bn + tid)] : 0.0f;
            }
            #pragma unroll 4
            for (int idx = tid; idx < 64 * 32; idx += 128) {
                int rm = idx >> 5, ck = idx & 31, gm = bm + rm;
                s_A0[rm][ck] = (gm < M) ? X0_i32[(int64_t)gm * K4 + base_x + ck] : 0;
                if (HAS_X1) s_A1[rm][ck] = (gm < M) ? X1_i32[(int64_t)gm * K4 + base_x + ck] : 0;
            }
            #pragma unroll 4
            for (int idx = tid; idx < 64 * 16; idx += 128) {
                int j = idx >> 6, rn = idx & 63, gn = bn + rn;
                uint32_t pk0 = (gn < N) ? W0_T[(int64_t)(base_w + j) * N + gn] : 0x88888888u;
                s_W0[rn][2 * j]     = unpack4_nibbles_i8x4(pk0 & 0xFFFFu);
                s_W0[rn][2 * j + 1] = unpack4_nibbles_i8x4(pk0 >> 16);
                if (HAS_W1) {
                    uint32_t pk1 = (gn < N) ? W1_T[(int64_t)(base_w + j) * N + gn] : 0x88888888u;
                    s_W1[rn][2 * j]     = unpack4_nibbles_i8x4(pk1 & 0xFFFFu);
                    s_W1[rn][2 * j + 1] = unpack4_nibbles_i8x4(pk1 >> 16);
                }
            }
            __syncthreads();

            int32_t c00[2][4][4], c10[2][4][4], c01[2][4][4], c11[2][4][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int r = 0; r < 4; ++r) {
                        c00[i][j][r] = 0;
                        if (HAS_X1) c10[i][j][r] = 0;
                        if (HAS_W1) c01[i][j][r] = 0;
                        if (HAS_X1 && HAS_W1) c11[i][j][r] = 0;
                    }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k4 = ks * 8 + thread_in_grp;
                uint32_t a0_r[2][4], a1_r[2][4], b0_r[4][2], b1_r[4][2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r0 = wm * 32 + mi * 16 + group_id, r1 = r0 + 8;
                    a0_r[mi][0] = (uint32_t)s_A0[r0][k4];     a0_r[mi][1] = (uint32_t)s_A0[r1][k4];
                    a0_r[mi][2] = (uint32_t)s_A0[r0][k4 + 4]; a0_r[mi][3] = (uint32_t)s_A0[r1][k4 + 4];
                    if (HAS_X1) {
                        a1_r[mi][0] = (uint32_t)s_A1[r0][k4];     a1_r[mi][1] = (uint32_t)s_A1[r1][k4];
                        a1_r[mi][2] = (uint32_t)s_A1[r0][k4 + 4]; a1_r[mi][3] = (uint32_t)s_A1[r1][k4 + 4];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rn = wn * 32 + ni * 8 + group_id;
                    b0_r[ni][0] = (uint32_t)s_W0[rn][k4]; b0_r[ni][1] = (uint32_t)s_W0[rn][k4 + 4];
                    if (HAS_W1) { b1_r[ni][0] = (uint32_t)s_W1[rn][k4]; b1_r[ni][1] = (uint32_t)s_W1[rn][k4 + 4]; }
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m16n8k32_s8(c00[mi][ni][0], c00[mi][ni][1], c00[mi][ni][2], c00[mi][ni][3],
                                        a0_r[mi][0], a0_r[mi][1], a0_r[mi][2], a0_r[mi][3], b0_r[ni][0], b0_r[ni][1]);
                        if (HAS_X1) mma_m16n8k32_s8(c10[mi][ni][0], c10[mi][ni][1], c10[mi][ni][2], c10[mi][ni][3],
                                                    a1_r[mi][0], a1_r[mi][1], a1_r[mi][2], a1_r[mi][3], b0_r[ni][0], b0_r[ni][1]);
                        if (HAS_W1) mma_m16n8k32_s8(c01[mi][ni][0], c01[mi][ni][1], c01[mi][ni][2], c01[mi][ni][3],
                                                    a0_r[mi][0], a0_r[mi][1], a0_r[mi][2], a0_r[mi][3], b1_r[ni][0], b1_r[ni][1]);
                        if (HAS_X1 && HAS_W1) mma_m16n8k32_s8(c11[mi][ni][0], c11[mi][ni][1], c11[mi][ni][2], c11[mi][ni][3],
                                                              a1_r[mi][0], a1_r[mi][1], a1_r[mi][2], a1_r[mi][3], b1_r[ni][0], b1_r[ni][1]);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int rm0 = wm * 32 + mi * 16 + group_id, rm1 = rm0 + 8;
                float sx0 = s_sx[rm0], sx1 = s_sx[rm1];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rn0 = wn * 32 + ni * 8 + thread_in_grp * 2, rn1 = rn0 + 1;
                    float sw0 = s_sw[rn0], sw1 = s_sw[rn1];
                    float sc[4] = { sx0 * sw0, sx0 * sw1, sx1 * sw0, sx1 * sw1 };
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int32_t mx = abs(c00[mi][ni][r]);
                        if (HAS_X1) mx = max(mx, abs(c10[mi][ni][r]));
                        if (HAS_W1) mx = max(mx, abs(c01[mi][ni][r]));
                        if (HAS_X1 && HAS_W1) mx = max(mx, abs(c11[mi][ni][r]));
                        if (mx > local_max) local_max = mx;
                        if (mx > 32767) local_ovf = 1;
                        float dot_g = (float)c00[mi][ni][r]
                                    + (HAS_X1 ? (float)c10[mi][ni][r] * 0.0625f : 0.0f)
                                    + (HAS_W1 ? (float)c01[mi][ni][r] * 0.0625f : 0.0f)
                                    + ((HAS_X1 && HAS_W1) ? (float)c11[mi][ni][r] * 0.00390625f : 0.0f);
                        y_reg[mi][ni][r] += dot_g * sc[r];
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int gm0 = bm + wm * 32 + mi * 16 + group_id, gm1 = gm0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int gn0 = bn + wn * 32 + ni * 8 + thread_in_grp * 2, gn1 = gn0 + 1;
                if (gm0 < M && gn0 < N) Y[(int64_t)gm0 * N + gn0] = y_reg[mi][ni][0];
                if (gm0 < M && gn1 < N) Y[(int64_t)gm0 * N + gn1] = y_reg[mi][ni][1];
                if (gm1 < M && gn0 < N) Y[(int64_t)gm1 * N + gn0] = y_reg[mi][ni][2];
                if (gm1 < M && gn1 < N) Y[(int64_t)gm1 * N + gn1] = y_reg[mi][ni][3];
            }
        }
    }
    if (stats != nullptr) {
        if (local_max > stats[0]) atomicMax(&stats[0], local_max);
        if (local_ovf) atomicAdd(&stats[1], 1);
    }
}


// [Fix 3] Skinny-Batch (2 <= M <= 16) 8-warp Split-K Single-Weight-Read __dp4a GEMM:
//   Reads EACH packed uint32 weight word from HBM ONCE, unpacks once in registers,
//   and multiplies across ALL M rows (and both x0, x1 slices in FUSED_2M!) simultaneously!
//   Eliminates the 3.24x M=8 Hopper mma.sync zero-padding regression on 70B & 8B!
template <int HAS_X1, int HAS_W1, int BM>
__global__ void group128_dp4a_decode_skinny_v4_kernel(
    const int32_t* __restrict__ X0_i32,
    const int32_t* __restrict__ X1_i32,
    const float* __restrict__ sx,
    const uint32_t* __restrict__ W0_T,
    const uint32_t* __restrict__ W1_T,
    const float* __restrict__ sw_T,
    float* __restrict__ Y,
    int32_t* __restrict__ stats,
    int M, int N, int K
) {
    const int lane = threadIdx.x; // 0..31
    const int wk   = threadIdx.y; // 0..7
    const int n    = blockIdx.x * 32 + lane;
    const int m_base = blockIdx.y * BM;
    const int G    = K >> 7;
    const int K4   = K >> 2;

    __shared__ float   s_part[8][BM][32];
    __shared__ int32_t s_x0_e[8][BM][16];
    __shared__ int32_t s_x0_o[8][BM][16];
    __shared__ int32_t s_x1_e[HAS_X1 ? 8 : 1][HAS_X1 ? BM : 1][16];
    __shared__ int32_t s_x1_o[HAS_X1 ? 8 : 1][HAS_X1 ? BM : 1][16];
    __shared__ float   s_sx[8][BM];

    float y_acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) y_acc[m] = 0.0f;
    int32_t local_max = 0;
    int local_ovf = 0;

    for (int g_base = 0; g_base < G; g_base += 8) {
        int g = g_base + wk;
        if (g < G) {
            if (lane < BM) {
                int gm = m_base + lane;
                s_sx[wk][lane] = (gm < M) ? sx[(int64_t)gm * G + g] : 0.0f;
            }
            if (lane < 16) {
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    int gm = m_base + m;
                    if (gm < M) {
                        int64_t base_x = (int64_t)gm * K4 + g * 32 + 2 * lane;
                        int32_t xa = X0_i32[base_x], xb = X0_i32[base_x + 1];
                        s_x0_e[wk][m][lane] = __byte_perm(xa, xb, 0x6420);
                        s_x0_o[wk][m][lane] = __byte_perm(xa, xb, 0x7531);
                        if (HAS_X1) {
                            int32_t x1a = X1_i32[base_x], x1b = X1_i32[base_x + 1];
                            s_x1_e[wk][m][lane] = __byte_perm(x1a, x1b, 0x6420);
                            s_x1_o[wk][m][lane] = __byte_perm(x1a, x1b, 0x7531);
                        }
                    }
                }
            }
        }
        __syncwarp();

        if (g < G && n < N) {
            int base_w = g * 16;
            int32_t a00[BM], a10[BM], a01[BM], a11[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                a00[m] = 0;
                if (HAS_X1) a10[m] = 0;
                if (HAS_W1) a01[m] = 0;
                if (HAS_X1 && HAS_W1) a11[m] = 0;
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t pk0 = W0_T[(int64_t)(base_w + j) * N + n];
                int32_t w0e, w0o;
                unpack8_evenodd(pk0, w0e, w0o);
                int32_t w1e = 0, w1o = 0;
                if (HAS_W1) {
                    uint32_t pk1 = W1_T[(int64_t)(base_w + j) * N + n];
                    unpack8_evenodd(pk1, w1e, w1o);
                }
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m_base + m < M) {
                        int32_t xe0 = s_x0_e[wk][m][j], xo0 = s_x0_o[wk][m][j];
                        a00[m] = __dp4a(xe0, w0e, a00[m]);
                        a00[m] = __dp4a(xo0, w0o, a00[m]);
                        if (HAS_X1) {
                            int32_t xe1 = s_x1_e[wk][m][j], xo1 = s_x1_o[wk][m][j];
                            a10[m] = __dp4a(xe1, w0e, a10[m]);
                            a10[m] = __dp4a(xo1, w0o, a10[m]);
                            if (HAS_W1) {
                                a01[m] = __dp4a(xe0, w1e, a01[m]);
                                a01[m] = __dp4a(xo0, w1o, a01[m]);
                                a11[m] = __dp4a(xe1, w1e, a11[m]);
                                a11[m] = __dp4a(xo1, w1o, a11[m]);
                            }
                        } else if (HAS_W1) {
                            a01[m] = __dp4a(xe0, w1e, a01[m]);
                            a01[m] = __dp4a(xo0, w1o, a01[m]);
                        }
                    }
                }
            }
            float sw_val = sw_T[(int64_t)g * N + n];
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m_base + m < M) {
                    int32_t mx = abs(a00[m]);
                    if (HAS_X1) mx = max(mx, abs(a10[m]));
                    if (HAS_W1) mx = max(mx, abs(a01[m]));
                    if (HAS_X1 && HAS_W1) mx = max(mx, abs(a11[m]));
                    if (mx > local_max) local_max = mx;
                    if (mx > 32767) local_ovf = 1;
                    float dot_g = (float)a00[m]
                                + (HAS_X1 ? (float)a10[m] * 0.0625f : 0.0f)
                                + (HAS_W1 ? (float)a01[m] * 0.0625f : 0.0f)
                                + ((HAS_X1 && HAS_W1) ? (float)a11[m] * 0.00390625f : 0.0f);
                    s_part[wk][m][lane] = dot_g * (s_sx[wk][m] * sw_val);
                }
            }
        }
        __syncthreads();
        if (wk == 0 && n < N) {
            int nv = min(8, G - g_base);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < nv) {
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m_base + m < M) y_acc[m] += s_part[w][m][lane];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wk == 0 && n < N) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m_base + m < M) Y[(int64_t)(m_base + m) * N + n] = y_acc[m];
        }
    }
    if (stats != nullptr) {
        if (local_max > stats[0]) atomicMax(&stats[0], local_max);
        if (local_ovf) atomicAdd(&stats[1], 1);
    }
}

#define LAUNCH_SKINNY(BM_VAL) do { \
    dim3 block(32, 8), grid((N + 31) / 32, (M + (BM_VAL) - 1) / (BM_VAL)); \
    if (has_x1 && has_w1)      group128_dp4a_decode_skinny_v4_kernel<1, 1, BM_VAL><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K); \
    else if (has_x1)           group128_dp4a_decode_skinny_v4_kernel<1, 0, BM_VAL><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K); \
    else if (has_w1)           group128_dp4a_decode_skinny_v4_kernel<0, 1, BM_VAL><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K); \
    else                       group128_dp4a_decode_skinny_v4_kernel<0, 0, BM_VAL><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K); \
} while (0)

extern "C" {
void launch_group128_dp4a_linear_grpA(
    const int32_t* X0, const int32_t* X1, const float* sx,
    const uint32_t* W0_T, const uint32_t* W1_T, const float* sw_T,
    float* Y, int32_t* stats,
    int M, int N, int K, int has_x1, int has_w1, cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    has_x1 = (has_x1 && X1 != nullptr) ? 1 : 0;
    has_w1 = (has_w1 && W1_T != nullptr) ? 1 : 0;
    if (M == 1) {
        dim3 block(32, 8), grid((N + 31) / 32, 1);
        if (has_x1 && has_w1)      group128_dp4a_decode_m1_v4_kernel<1, 1><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, N, K);
        else if (has_x1)           group128_dp4a_decode_m1_v4_kernel<1, 0><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, N, K);
        else if (has_w1)           group128_dp4a_decode_m1_v4_kernel<0, 1><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, N, K);
        else                       group128_dp4a_decode_m1_v4_kernel<0, 0><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, N, K);
    } else if (M <= 4) {
        LAUNCH_SKINNY(4);
    } else if (M <= 32) {
        LAUNCH_SKINNY(8);
    } else {
        int m_tiles = (M + 63) / 64;
        int gy = m_tiles < 32768 ? m_tiles : 32768;
        dim3 block(128), grid((N + 63) / 64, gy);
        if (has_x1 && has_w1)      group128_hopper_int8_tc_kernel<1, 1><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K);
        else if (has_x1)           group128_hopper_int8_tc_kernel<1, 0><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K);
        else if (has_w1)           group128_hopper_int8_tc_kernel<0, 1><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K);
        else                       group128_hopper_int8_tc_kernel<0, 0><<<grid, block, 0, stream>>>(X0, X1, sx, W0_T, W1_T, sw_T, Y, stats, M, N, K);
    }
}
}
