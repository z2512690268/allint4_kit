// [AllINT4 Kit v4.1] Fused Zero-Sync CUDA Grouped-MoE Physical-uint8 INT4 x INT4 __dp4a Kernel
//   - Eliminates 100% of Python per-expert loops, GPU<->CPU .item()/torch.where syncs, and atomicAdd non-determinism!
//   - Grid = ((N + 31)/32, min(P, 32768)) with grid-stride loop over P = M * k_active
//     (avoids CUDA grid.y <= 65535 limit for arbitrary P); each iteration reads e = expert_ids[p] on-device,
//     streams physical uint8 nibbles [E, K/8, N] in 128B-coalesced HBM3 transactions via 8-warp Split-K __dp4a!
//   - Supports full continuous [1.0b, 12.0625b] (1-slice, 2-slice, 3-slice via accum_into_Y + out_scale), ZERO FP64!
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void moe3d_unpack8_evenodd(uint32_t packed, int32_t& w_even, int32_t& w_odd) {
    w_even = (int32_t)__vsub4(packed & 0x0F0F0F0Fu, 0x08080808u);
    w_odd  = (int32_t)__vsub4((packed >> 4) & 0x0F0F0F0Fu, 0x08080808u);
}

template <int HAS_X1, int HAS_W1, int ACCUM>
__global__ void moe3d_grouped_g128_dp4a_kernel(
    const int32_t* __restrict__ X0_i32,
    const int32_t* __restrict__ X1_i32,
    const float* __restrict__ sx,
    const uint32_t* __restrict__ W0_E,
    const uint32_t* __restrict__ W1_E,
    const float* __restrict__ sw_E,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ Y,
    int32_t* __restrict__ stats,
    int P, int N, int K, int k_div, float out_scale
) {
    const int lane = threadIdx.x; // 0..31
    const int wk   = threadIdx.y; // 0..7
    const int n    = blockIdx.x * 32 + lane;
    const int G = K >> 7;
    const int64_t K8 = (int64_t)(K >> 3);

    __shared__ float   s_part[8][32];
    __shared__ int32_t s_x0_e[8][16];
    __shared__ int32_t s_x0_o[8][16];
    __shared__ int32_t s_x1_e[HAS_X1 ? 8 : 1][16];
    __shared__ int32_t s_x1_o[HAS_X1 ? 8 : 1][16];

    int32_t local_max = 0;
    int local_ovf = 0;

    for (int p = blockIdx.y; p < P; p += gridDim.y) {
        const int e = expert_ids[p];
        const int m = (k_div > 1) ? (p / k_div) : p;

        const int32_t* X0_row = X0_i32 + (int64_t)m * (K >> 2);
        const int32_t* X1_row = HAS_X1 ? (X1_i32 + (int64_t)m * (K >> 2)) : nullptr;
        const float*   sx_row = sx + (int64_t)m * G;
        const uint32_t* W0_e  = W0_E + (int64_t)e * K8 * N;
        const uint32_t* W1_e  = HAS_W1 ? (W1_E + (int64_t)e * K8 * N) : nullptr;
        const float*    sw_e  = sw_E + (int64_t)e * (int64_t)G * N;

        float y_acc = 0.0f;
        int p_ovf = 0;

        for (int g_base = 0; g_base < G; g_base += 8) {
            int g = g_base + wk;
            if (g < G && lane < 16) {
                int base_x = g * 32 + 2 * lane;
                int32_t xa = X0_row[base_x], xb = X0_row[base_x + 1];
                s_x0_e[wk][lane] = __byte_perm(xa, xb, 0x6420);
                s_x0_o[wk][lane] = __byte_perm(xa, xb, 0x7531);
                if (HAS_X1) {
                    int32_t x1a = X1_row[base_x], x1b = X1_row[base_x + 1];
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
                    uint32_t pk0 = W0_e[(int64_t)(base_w + j) * N + n];
                    int32_t w0e, w0o;
                    moe3d_unpack8_evenodd(pk0, w0e, w0o);
                    int32_t xe0 = s_x0_e[wk][j], xo0 = s_x0_o[wk][j];
                    a00 = __dp4a(xe0, w0e, a00);
                    a00 = __dp4a(xo0, w0o, a00);
                    if (HAS_X1) {
                        int32_t xe1 = s_x1_e[wk][j], xo1 = s_x1_o[wk][j];
                        a10 = __dp4a(xe1, w0e, a10);
                        a10 = __dp4a(xo1, w0o, a10);
                        if (HAS_W1) {
                            uint32_t pk1 = W1_e[(int64_t)(base_w + j) * N + n];
                            int32_t w1e, w1o;
                            moe3d_unpack8_evenodd(pk1, w1e, w1o);
                            a01 = __dp4a(xe0, w1e, a01);
                            a01 = __dp4a(xo0, w1o, a01);
                            a11 = __dp4a(xe1, w1e, a11);
                            a11 = __dp4a(xo1, w1o, a11);
                        }
                    } else if (HAS_W1) {
                        uint32_t pk1 = W1_e[(int64_t)(base_w + j) * N + n];
                        int32_t w1e, w1o;
                        moe3d_unpack8_evenodd(pk1, w1e, w1o);
                        a01 = __dp4a(xe0, w1e, a01);
                        a01 = __dp4a(xo0, w1o, a01);
                    }
                }
                int32_t mx = abs(a00);
                if (HAS_X1) mx = max(mx, abs(a10));
                if (HAS_W1) mx = max(mx, abs(a01));
                if (HAS_X1 && HAS_W1) mx = max(mx, abs(a11));
                if (mx > local_max) local_max = mx;
                if (mx > 32767) p_ovf = 1;
                float dot_g = (float)a00
                            + (HAS_X1 ? (float)a10 * 0.0625f : 0.0f)
                            + (HAS_W1 ? (float)a01 * 0.0625f : 0.0f)
                            + ((HAS_X1 && HAS_W1) ? (float)a11 * 0.00390625f : 0.0f);
                s_part[wk][lane] = dot_g * (sx_row[g] * sw_e[(int64_t)g * N + n]);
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

        if (wk == 0 && n < N) {
            if (ACCUM) {
                Y[(int64_t)p * N + n] += y_acc * out_scale;
            } else {
                Y[(int64_t)p * N + n] = y_acc * out_scale;
            }
        }
        local_ovf += p_ovf;
    }

    if (stats != nullptr && local_ovf > 0) {
        atomicAdd(stats + 1, local_ovf);
    }
    if (stats != nullptr) {
        for (int off = 16; off > 0; off >>= 1) {
            int32_t other = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
            if (other > local_max) local_max = other;
        }
        if (lane == 0 && local_max > 0) atomicMax(stats, local_max);
    }
}

extern "C" void launch_moe3d_grouped_g128(
    const void* x0, const void* x1, const void* sx,
    const void* w0_e, const void* w1_e, const void* sw_e,
    const void* expert_ids, void* Y, void* stats,
    int P, int N, int K, int k_div,
    int has_x1, int has_w1, int accum_into_Y, float out_scale,
    void* stream_ptr
) {
    if (P <= 0 || N <= 0 || K <= 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    dim3 block(32, 8);
    const int grid_y = (P > 32768) ? 32768 : P;
    dim3 grid((N + 31) / 32, grid_y);
    const int32_t* x0p = (const int32_t*)x0;
    const int32_t* x1p = (const int32_t*)x1;
    const float*   sxp = (const float*)sx;
    const uint32_t* w0p = (const uint32_t*)w0_e;
    const uint32_t* w1p = (const uint32_t*)w1_e;
    const float*    swp = (const float*)sw_e;
    const int32_t*  eid = (const int32_t*)expert_ids;
    float*          yp  = (float*)Y;
    int32_t*        stp = (int32_t*)stats;

#define DISPATCH_MOE3D(HX, HW, AC) \
    moe3d_grouped_g128_dp4a_kernel<HX, HW, AC><<<grid, block, 0, stream>>>( \
        x0p, x1p, sxp, w0p, w1p, swp, eid, yp, stp, P, N, K, k_div, out_scale)

    int key = ((has_x1 ? 4 : 0) | (has_w1 ? 2 : 0) | (accum_into_Y ? 1 : 0));
    switch (key) {
        case 0: DISPATCH_MOE3D(0, 0, 0); break;
        case 1: DISPATCH_MOE3D(0, 0, 1); break;
        case 2: DISPATCH_MOE3D(0, 1, 0); break;
        case 3: DISPATCH_MOE3D(0, 1, 1); break;
        case 4: DISPATCH_MOE3D(1, 0, 0); break;
        case 5: DISPATCH_MOE3D(1, 0, 1); break;
        case 6: DISPATCH_MOE3D(1, 1, 0); break;
        case 7: DISPATCH_MOE3D(1, 1, 1); break;
    }
#undef DISPATCH_MOE3D
}
