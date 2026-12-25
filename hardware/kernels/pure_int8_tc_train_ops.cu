// ============================================================================
// 100% ZERO-FLOAT (`PTX FP=0, SASS FP/SFU=0`) Pure-Integer INT8 Tensor Core
// Training & Prefill Support Kernels (`hardware/kernels/pure_int8_tc_train_ops.cu`)
//
// Pairs directly with unmodified NVIDIA Ampere/Hopper INT8 Tensor Cores
// (`torch._int_mm` / `cublasLtMatmul` CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I,
// 2x native peak TOPS over BF16/FP16!) to accelerate BOTH Prefill and full
// Transformer Training (`Forward + Backward dX + Backward dW + Pure-Int Update`)
// with ZERO floating-point instructions in the quantize/transpose/E8M0-rescale
// and master-weight update kernels!
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        uint32_t x = __shfl_down_sync(0xffffffff, v, o);
        if (x > v) v = x;
    }
    return v;
}

__device__ __forceinline__ int32_t clamp_i32_tc(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return -2147483648;
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int64_t shift_round_tc(int64_t v, int sh) {
    if (sh == 0) return v;
    if (sh > 0) return (sh < 62) ? (v << sh) : 0;
    int rsh = -sh;
    if (rsh >= 62) return 0;
    int64_t half = 1LL << (rsh - 1);
    return (v >= 0) ? ((v + half) >> rsh) : -(((-v) + half) >> rsh);
}

// ----------------------------------------------------------------------------
// 1. Fast Pure-Integer Per-Row Quantizer: int32 Q16 [M, K] -> int8 [M, K] + int8 exp[M]
//    Grid: M blocks, Block: 256 threads (8 warps cooperatively quantize 1 row!)
//    Real value: X_q16[m, k] * 2^-16 ~= X_q8[m, k] * 2^X_exp[m]
//    ZERO float, uses __clz integer bit-scan!
// ----------------------------------------------------------------------------
__global__ void k_int_tc_quant_rows(
    const int32_t* __restrict__ X_q16, // [M, K]
    int8_t*  __restrict__ X_q8,        // [M, K]
    int8_t*  __restrict__ X_exp,       // [M]
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int32_t* src = X_q16 + static_cast<int64_t>(row) * K;
    int8_t* dst = X_q8 + static_cast<int64_t>(row) * K;

    __shared__ uint32_t s_max[8];
    __shared__ int32_t s_sh;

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
        for (int w = 0; w < 8; ++w) if (s_max[w] > gmx) gmx = s_max[w];
        if (gmx == 0) {
            s_sh = -999;
            X_exp[row] = -120;
        } else {
            int msb = 31 - __clz(gmx);
            int sh = msb - 6; // gmx >> sh in [64, 127]
            s_sh = sh;
            X_exp[row] = static_cast<int8_t>(sh - 16);
        }
    }
    __syncthreads();

    const int sh = s_sh;
    if (sh == -999) {
        for (int i = tid; i < vec_k; i += 256) {
            *reinterpret_cast<uint32_t*>(dst + (i << 2)) = 0U;
        }
        return;
    }

    for (int i = tid; i < vec_k; i += 256) {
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

// ----------------------------------------------------------------------------
// 2. Vectorized Pure-Integer E8M0 Rescaler for INT8 Tensor Core Output:
//    int32 acc[M, N] (from torch._int_mm) -> int32 Y_q16[M, N] via exact bit-shifts!
//    Vectorized int4 loads/stores (4 elements/thread, requires N % 4 == 0).
// ----------------------------------------------------------------------------
__global__ void k_int_tc_e8m0_rescale(
    const int32_t* __restrict__ acc_i32, // [M, N]
    const int8_t*  __restrict__ row_exp, // [M]
    const int8_t*  __restrict__ col_exp, // [N]
    int32_t* __restrict__ out_q16,       // [M, N]
    int M, int N, int extra_shift
) {
    const int row = blockIdx.y;
    const int col4 = (blockIdx.x * 256 + threadIdx.x) << 2;
    if (row >= M || col4 >= N) return;
    const int64_t base = static_cast<int64_t>(row) * N + col4;
    const int r_exp = static_cast<int>(row_exp[row]) + extra_shift;
    const int4 acc4 = *reinterpret_cast<const int4*>(acc_i32 + base);
    const uchar4 ce4 = *reinterpret_cast<const uchar4*>(col_exp + col4);
    int4 out4;
    out4.x = clamp_i32_tc(shift_round_tc(static_cast<int64_t>(acc4.x), r_exp + static_cast<int>(static_cast<int8_t>(ce4.x))));
    out4.y = clamp_i32_tc(shift_round_tc(static_cast<int64_t>(acc4.y), r_exp + static_cast<int>(static_cast<int8_t>(ce4.y))));
    out4.z = clamp_i32_tc(shift_round_tc(static_cast<int64_t>(acc4.z), r_exp + static_cast<int>(static_cast<int8_t>(ce4.z))));
    out4.w = clamp_i32_tc(shift_round_tc(static_cast<int64_t>(acc4.w), r_exp + static_cast<int>(static_cast<int8_t>(ce4.w))));
    *reinterpret_cast<int4*>(out_q16 + base) = out4;
}

// ----------------------------------------------------------------------------
// 3A. Fused Column-Max E8M0 Exponent Scan: int32 [R, C] -> col_exp[C], col_sh[C]
//     100% coalesced reads across columns, ZERO int32 transpose allocation!
// ----------------------------------------------------------------------------
__global__ void k_int_tc_col_amax_exp(
    const int32_t* __restrict__ X_q16, // [R, C]
    int8_t* __restrict__ col_exp,      // [C]
    int8_t* __restrict__ col_sh,       // [C]
    int R, int C
) {
    __shared__ uint32_t s_mx[8][32];
    const int tx = threadIdx.x; // 0..31 (column within block)
    const int ty = threadIdx.y; // 0..7  (row stride group)
    const int col = blockIdx.x * 32 + tx;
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
        if (gmx == 0) {
            col_exp[col] = -120;
            col_sh[col] = -120;
        } else {
            int msb = 31 - __clz(gmx);
            int sh = msb - 6;
            col_exp[col] = static_cast<int8_t>(sh - 16);
            col_sh[col] = static_cast<int8_t>(sh);
        }
    }
}

// ----------------------------------------------------------------------------
// 3B. Fused Quantize + Shared-Tile Transpose: int32 [R, C] -> int8 [C, R]
//     Quantizes directly in registers while transposing through 32x33 SMEM tile!
// ----------------------------------------------------------------------------
__global__ void k_int_tc_quant_transpose(
    const int32_t* __restrict__ X_q16, // [R, C]
    const int8_t*  __restrict__ col_sh,// [C]
    int8_t* __restrict__ dst_T_q8,     // [C, R]
    int R, int C
) {
    __shared__ int8_t tile[32][33];
    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7
    const int col = blockIdx.x * 32 + tx;
    const int r0 = blockIdx.y * 32;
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

    const int out_r = blockIdx.y * 32 + tx; // column index in dst [C, R]
    const int out_c0 = blockIdx.x * 32;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int out_c = out_c0 + ty + k;
        if (out_c < C && out_r < R) {
            dst_T_q8[static_cast<int64_t>(out_c) * R + out_r] = tile[tx][ty + k];
        }
    }
}

// ----------------------------------------------------------------------------
// 3C. Fast Pure-Integer Matrix Transpose: int8 [M, N] -> int8 [N, M] (32x32 shared tile)
// ----------------------------------------------------------------------------
__global__ void k_int_tc_transpose_i8(
    const int8_t* __restrict__ src, // [M, N]
    int8_t* __restrict__ dst,       // [N, M]
    int M, int N
) {
    __shared__ int8_t tile[32][33];
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 32 + threadIdx.y;
    if (x < N && y < M) {
        tile[threadIdx.y][threadIdx.x] = src[static_cast<int64_t>(y) * N + x];
    }
    __syncthreads();
    const int ox = blockIdx.y * 32 + threadIdx.x;
    const int oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < M && oy < N) {
        dst[static_cast<int64_t>(oy) * M + ox] = tile[threadIdx.x][threadIdx.y];
    }
}

// ----------------------------------------------------------------------------
// 4. Vectorized Pure-Integer SGD Master-Weight Update: W_q16 -= (grad_q16 >> lr_shift)
//    ZERO float! Exact deterministic integer weight update!
// ----------------------------------------------------------------------------
__global__ void k_int_tc_sgd_update(
    int32_t* __restrict__ W_q16,
    const int32_t* __restrict__ dW_q16,
    int64_t numel, int lr_rshift
) {
    const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) << 2;
    if (idx4 + 3 < numel) {
        int4 w4 = *reinterpret_cast<const int4*>(W_q16 + idx4);
        const int4 g4 = *reinterpret_cast<const int4*>(dW_q16 + idx4);
        w4.x = clamp_i32_tc(static_cast<int64_t>(w4.x) - shift_round_tc(static_cast<int64_t>(g4.x), -lr_rshift));
        w4.y = clamp_i32_tc(static_cast<int64_t>(w4.y) - shift_round_tc(static_cast<int64_t>(g4.y), -lr_rshift));
        w4.z = clamp_i32_tc(static_cast<int64_t>(w4.z) - shift_round_tc(static_cast<int64_t>(g4.z), -lr_rshift));
        w4.w = clamp_i32_tc(static_cast<int64_t>(w4.w) - shift_round_tc(static_cast<int64_t>(g4.w), -lr_rshift));
        *reinterpret_cast<int4*>(W_q16 + idx4) = w4;
    } else {
        for (int64_t i = idx4; i < numel; ++i) {
            int64_t step = shift_round_tc(static_cast<int64_t>(dW_q16[i]), -lr_rshift);
            W_q16[i] = clamp_i32_tc(static_cast<int64_t>(W_q16[i]) - step);
        }
    }
}

}  // namespace

void pure_int_quant_rows(torch::Tensor X_q16, torch::Tensor X_q8, torch::Tensor X_exp) {
    const int M = static_cast<int>(X_q16.size(0));
    const int K = static_cast<int>(X_q16.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    k_int_tc_quant_rows<<<M, 256, 0, stream>>>(
        X_q16.data_ptr<int32_t>(), X_q8.data_ptr<int8_t>(), X_exp.data_ptr<int8_t>(), M, K);
}

void pure_int_quant_cols_T(torch::Tensor X_q16, torch::Tensor dst_T_q8, torch::Tensor col_exp, torch::Tensor col_sh_tmp) {
    const int R = static_cast<int>(X_q16.size(0));
    const int C = static_cast<int>(X_q16.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 blk(32, 8);
    k_int_tc_col_amax_exp<<<(C + 31) / 32, blk, 0, stream>>>(
        X_q16.data_ptr<int32_t>(), col_exp.data_ptr<int8_t>(), col_sh_tmp.data_ptr<int8_t>(), R, C);
    dim3 grd((C + 31) / 32, (R + 31) / 32);
    k_int_tc_quant_transpose<<<grd, blk, 0, stream>>>(
        X_q16.data_ptr<int32_t>(), col_sh_tmp.data_ptr<int8_t>(), dst_T_q8.data_ptr<int8_t>(), R, C);
}

void pure_int_e8m0_rescale(torch::Tensor acc_i32, torch::Tensor row_exp, torch::Tensor col_exp, torch::Tensor out_q16, int extra_shift) {
    const int M = static_cast<int>(acc_i32.size(0));
    const int N = static_cast<int>(acc_i32.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(((N >> 2) + 255) / 256, M);
    k_int_tc_e8m0_rescale<<<grid, 256, 0, stream>>>(
        acc_i32.data_ptr<int32_t>(), row_exp.data_ptr<int8_t>(), col_exp.data_ptr<int8_t>(),
        out_q16.data_ptr<int32_t>(), M, N, extra_shift);
}

void pure_int_transpose_i8(torch::Tensor src, torch::Tensor dst) {
    const int M = static_cast<int>(src.size(0));
    const int N = static_cast<int>(src.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    dim3 block(32, 32);
    k_int_tc_transpose_i8<<<grid, block, 0, stream>>>(src.data_ptr<int8_t>(), dst.data_ptr<int8_t>(), M, N);
}

void pure_int_sgd_update(torch::Tensor W_q16, torch::Tensor dW_q16, int lr_rshift) {
    const int64_t numel = W_q16.numel();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int blocks = static_cast<int>(((numel + 3) / 4 + 255) / 256);
    k_int_tc_sgd_update<<<blocks, 256, 0, stream>>>(W_q16.data_ptr<int32_t>(), dW_q16.data_ptr<int32_t>(), numel, lr_rshift);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pure_int_quant_rows", &pure_int_quant_rows, "0-FP Pure-Integer Per-Row E8M0 Quantizer");
    m.def("pure_int_quant_cols_T", &pure_int_quant_cols_T, "0-FP Fused Per-Column E8M0 Quantize + Transpose");
    m.def("pure_int_e8m0_rescale", &pure_int_e8m0_rescale, "0-FP Pure-Integer E8M0 Bit-Shift Rescaler (int4 vec)");
    m.def("pure_int_transpose_i8", &pure_int_transpose_i8, "0-FP Pure-Integer INT8 Tile Transpose");
    m.def("pure_int_sgd_update", &pure_int_sgd_update, "0-FP Pure-Integer Master-Weight SGD Update (int4 vec)");
}
