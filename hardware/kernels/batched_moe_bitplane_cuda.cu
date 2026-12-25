// ============================================================================
// [FP16/FP32 Reference Control — Exp 2B]
// Native C++/CUDA Batched Multi-Expert Fused MoE Kernels (Bit-Plane & FP16)
// (`hardware/kernels/batched_moe_bitplane_cuda.cu`)
// NOTE: This file is the FP16/FP32-accumulator control kernel used in Exp 2B.
// For the 100% ZERO-FLOAT (PTX FP=0, SASS FP/SFU=0) pure-integer 48-layer
// CUDA-Graph MoE engine, see `qwen3_moe_pure_int_cudagraph.cu`.
//
// Eliminates Python per-expert dispatch overhead completely:
//   - 1 C++ entry call per MoE layer launches ONLY 2 CUDA kernels for ALL
//     active top-K experts simultaneously (zero Python loop, zero .item() sync,
//     zero FP16 weight buffer materialization!).
//   - Hardware symmetry: 1 warp (32 threads) = 1 output row; per E8M0 group of
//     128 elements (64 packed bytes), each lane loads 2 bytes (4 weights) via a
//     single coalesced 64-byte cache-line transaction + 1 warp-broadcast E8M0 byte.
//   - Includes an IDENTICAL 2-kernel Native C++/CUDA Batched FP16 reference so
//     all Bit-Plane vs. Exact FP16 latency comparisons are 100% fair like-for-like.
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float e8m0_to_float(int8_t ew) {
    uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(ew) + 127) << 23;
    return __uint_as_float(bits);
}

// ----------------------------------------------------------------------------
// Kernel 1 (Bit-Plane): Fused Batched Gate + Up + SiLU across all top_k experts
//   Grid:  (top_k, (N_inter + 3) / 4)
//   Block: 128 threads = 4 warps (1 warp per output row)
//   Layout inside each cached expert slot:
//     cache_p0[slot]: [gate_p0 (N_inter*K/2), up_p0 (N_inter*K/2), down_p0 (H*N_inter/2),
//                      gate_ew (N_inter*K/128), up_ew (N_inter*K/128), down_ew (H*N_inter/128)]
//     cache_p1[slot]: [gate_p1 (N_inter*K/2), up_p1 (N_inter*K/2), down_p1 (H*N_inter/2)]
// ----------------------------------------------------------------------------
__global__ void k_bp_gate_up_silu_batched(
    const __half* __restrict__ x,          // [K]
    const uint8_t* __restrict__ cache_p0,  // [num_slots, stride_p0]
    const uint8_t* __restrict__ cache_p1,  // [num_slots, stride_p1]
    const int32_t* __restrict__ slot_ids,  // [top_k]
    const int8_t*  __restrict__ use_s2,    // [top_k] (1=S2, 0=S1)
    __half* __restrict__ mid_out,          // [top_k, N_inter]
    int N_inter, int K,
    int64_t stride_p0, int64_t stride_p1,
    int64_t off_up_p0, int64_t off_gate_ew, int64_t off_up_ew, int64_t off_up_p1
) {
    const int e = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + warp_id;
    if (row >= N_inter) return;

    const int slot = slot_ids[e];
    const bool s2 = (use_s2[e] != 0);
    const int num_groups = K >> 7;  // K / 128
    const int K2 = K >> 1;

    const uint8_t* base_p0 = cache_p0 + static_cast<int64_t>(slot) * stride_p0;
    const uint8_t* g_p0_row = base_p0 + static_cast<int64_t>(row) * K2;
    const uint8_t* u_p0_row = base_p0 + off_up_p0 + static_cast<int64_t>(row) * K2;
    const int8_t*  g_ew_row = reinterpret_cast<const int8_t*>(base_p0 + off_gate_ew) + static_cast<int64_t>(row) * num_groups;
    const int8_t*  u_ew_row = reinterpret_cast<const int8_t*>(base_p0 + off_up_ew) + static_cast<int64_t>(row) * num_groups;

    const uint8_t* base_p1 = s2 ? (cache_p1 + static_cast<int64_t>(slot) * stride_p1) : nullptr;
    const uint8_t* g_p1_row = s2 ? (base_p1 + static_cast<int64_t>(row) * K2) : nullptr;
    const uint8_t* u_p1_row = s2 ? (base_p1 + off_up_p1 + static_cast<int64_t>(row) * K2) : nullptr;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    // Each lane processes 2 bytes (= 4 consecutive elements) per 128-element E8M0 group
    const int byte_off = lane << 1;
    const int elem_off = lane << 2;

    for (int g = 0; g < num_groups; ++g) {
        const int x_base = (g << 7) + elem_off;
        // Vectorized 64-bit load of 4 FP16 input activations (read ONCE for both gate & up!)
        const half2 x01 = *reinterpret_cast<const half2*>(x + x_base);
        const half2 x23 = *reinterpret_cast<const half2*>(x + x_base + 2);
        const float fx0 = __half2float(x01.x);
        const float fx1 = __half2float(x01.y);
        const float fx2 = __half2float(x23.x);
        const float fx3 = __half2float(x23.y);

        const int b_idx = (g << 6) + byte_off;
        const uint16_t gb0 = *reinterpret_cast<const uint16_t*>(g_p0_row + b_idx);
        const uint16_t ub0 = *reinterpret_cast<const uint16_t*>(u_p0_row + b_idx);

        float gw0 = static_cast<float>((int)(gb0 & 0xF) - 8);
        float gw1 = static_cast<float>((int)((gb0 >> 4) & 0xF) - 8);
        float gw2 = static_cast<float>((int)((gb0 >> 8) & 0xF) - 8);
        float gw3 = static_cast<float>((int)((gb0 >> 12) & 0xF) - 8);

        float uw0 = static_cast<float>((int)(ub0 & 0xF) - 8);
        float uw1 = static_cast<float>((int)((ub0 >> 4) & 0xF) - 8);
        float uw2 = static_cast<float>((int)((ub0 >> 8) & 0xF) - 8);
        float uw3 = static_cast<float>((int)((ub0 >> 12) & 0xF) - 8);

        if (s2) {
            const uint16_t gb1 = *reinterpret_cast<const uint16_t*>(g_p1_row + b_idx);
            const uint16_t ub1 = *reinterpret_cast<const uint16_t*>(u_p1_row + b_idx);
            gw0 = fmaf(static_cast<float>((int)(gb1 & 0xF) - 8), 0.0625f, gw0);
            gw1 = fmaf(static_cast<float>((int)((gb1 >> 4) & 0xF) - 8), 0.0625f, gw1);
            gw2 = fmaf(static_cast<float>((int)((gb1 >> 8) & 0xF) - 8), 0.0625f, gw2);
            gw3 = fmaf(static_cast<float>((int)((gb1 >> 12) & 0xF) - 8), 0.0625f, gw3);

            uw0 = fmaf(static_cast<float>((int)(ub1 & 0xF) - 8), 0.0625f, uw0);
            uw1 = fmaf(static_cast<float>((int)((ub1 >> 4) & 0xF) - 8), 0.0625f, uw1);
            uw2 = fmaf(static_cast<float>((int)((ub1 >> 8) & 0xF) - 8), 0.0625f, uw2);
            uw3 = fmaf(static_cast<float>((int)((ub1 >> 12) & 0xF) - 8), 0.0625f, uw3);
        }

        const float sg = e8m0_to_float(g_ew_row[g]);
        const float su = e8m0_to_float(u_ew_row[g]);

        const float dg = gw0 * fx0 + gw1 * fx1 + gw2 * fx2 + gw3 * fx3;
        const float du = uw0 * fx0 + uw1 * fx1 + uw2 * fx2 + uw3 * fx3;
        acc_g = fmaf(dg, sg, acc_g);
        acc_u = fmaf(du, su, acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu_g = acc_g / (1.0f + __expf(-acc_g));
        mid_out[e * N_inter + row] = __float2half(silu_g * acc_u);
    }
}

// ----------------------------------------------------------------------------
// Kernel 2 (Bit-Plane): Fused Batched Down-Projection + Weighted Sum over top_k
//   Grid:  ((H + 3) / 4,)
//   Block: 128 threads = 4 warps (1 warp per output hidden channel 0..H-1)
// ----------------------------------------------------------------------------
__global__ void k_bp_down_weighted_sum_batched(
    const __half* __restrict__ mid_in,     // [top_k, N_inter]
    const float*  __restrict__ rw,         // [top_k]
    const uint8_t* __restrict__ cache_p0,  // [num_slots, stride_p0]
    const uint8_t* __restrict__ cache_p1,  // [num_slots, stride_p1]
    const int32_t* __restrict__ slot_ids,  // [top_k]
    const int8_t*  __restrict__ use_s2,    // [top_k]
    __half* __restrict__ y_out,            // [H]
    int H, int N_inter, int top_k,
    int64_t stride_p0, int64_t stride_p1,
    int64_t off_down_p0, int64_t off_down_ew, int64_t off_down_p1
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const int num_groups = N_inter >> 7;
    const int N2 = N_inter >> 1;
    const int byte_off = lane << 1;
    const int elem_off = lane << 2;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = slot_ids[e];
        const bool s2 = (use_s2[e] != 0);
        const float w_route = rw[e];
        const __half* x_e = mid_in + static_cast<int64_t>(e) * N_inter;

        const uint8_t* base_p0 = cache_p0 + static_cast<int64_t>(slot) * stride_p0;
        const uint8_t* d_p0_row = base_p0 + off_down_p0 + static_cast<int64_t>(row) * N2;
        const int8_t*  d_ew_row = reinterpret_cast<const int8_t*>(base_p0 + off_down_ew) + static_cast<int64_t>(row) * num_groups;
        const uint8_t* d_p1_row = s2 ? (cache_p1 + static_cast<int64_t>(slot) * stride_p1 + off_down_p1 + static_cast<int64_t>(row) * N2) : nullptr;

        float acc = 0.0f;
        for (int g = 0; g < num_groups; ++g) {
            const int x_base = (g << 7) + elem_off;
            const half2 x01 = *reinterpret_cast<const half2*>(x_e + x_base);
            const half2 x23 = *reinterpret_cast<const half2*>(x_e + x_base + 2);
            const float fx0 = __half2float(x01.x);
            const float fx1 = __half2float(x01.y);
            const float fx2 = __half2float(x23.x);
            const float fx3 = __half2float(x23.y);

            const int b_idx = (g << 6) + byte_off;
            const uint16_t b0 = *reinterpret_cast<const uint16_t*>(d_p0_row + b_idx);
            float w0 = static_cast<float>((int)(b0 & 0xF) - 8);
            float w1 = static_cast<float>((int)((b0 >> 4) & 0xF) - 8);
            float w2 = static_cast<float>((int)((b0 >> 8) & 0xF) - 8);
            float w3 = static_cast<float>((int)((b0 >> 12) & 0xF) - 8);

            if (s2) {
                const uint16_t b1 = *reinterpret_cast<const uint16_t*>(d_p1_row + b_idx);
                w0 = fmaf(static_cast<float>((int)(b1 & 0xF) - 8), 0.0625f, w0);
                w1 = fmaf(static_cast<float>((int)((b1 >> 4) & 0xF) - 8), 0.0625f, w1);
                w2 = fmaf(static_cast<float>((int)((b1 >> 8) & 0xF) - 8), 0.0625f, w2);
                w3 = fmaf(static_cast<float>((int)((b1 >> 12) & 0xF) - 8), 0.0625f, w3);
            }
            const float sd = e8m0_to_float(d_ew_row[g]);
            acc = fmaf(w0 * fx0 + w1 * fx1 + w2 * fx2 + w3 * fx3, sd, acc);
        }
        total = fmaf(w_route, acc, total);
    }

    total = warp_reduce_sum(total);
    if (lane == 0) {
        y_out[row] = __float2half(total);
    }
}

// ----------------------------------------------------------------------------
// IDENTICAL 2-Kernel Native C++/CUDA Batched FP16 Reference (100% Fair Baseline!)
// ----------------------------------------------------------------------------
__global__ void k_fp16_gate_up_silu_batched(
    const __half* __restrict__ x,          // [K]
    const __half* __restrict__ cache_fp16, // [num_slots, 3 * N_inter * K]
    const int32_t* __restrict__ slot_ids,  // [top_k]
    __half* __restrict__ mid_out,          // [top_k, N_inter]
    int N_inter, int K, int64_t stride_fp16, int64_t off_up
) {
    const int e = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + warp_id;
    if (row >= N_inter) return;

    const int slot = slot_ids[e];
    const __half* base = cache_fp16 + static_cast<int64_t>(slot) * stride_fp16;
    const __half* g_row = base + static_cast<int64_t>(row) * K;
    const __half* u_row = base + off_up + static_cast<int64_t>(row) * K;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    // Vectorized 128-bit float4 loads (8 FP16 per load -> 32 lanes * 8 = 256 elems/step!)
    const int vec_iters = K >> 8;
    const int elem_off = lane << 3;
    for (int it = 0; it < vec_iters; ++it) {
        const int idx = (it << 8) + elem_off;
        const float4 xv = *reinterpret_cast<const float4*>(x + idx);
        const float4 gv = *reinterpret_cast<const float4*>(g_row + idx);
        const float4 uv = *reinterpret_cast<const float4*>(u_row + idx);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* gh = reinterpret_cast<const half2*>(&gv);
        const half2* uh = reinterpret_cast<const half2*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __half22float2(xh[j]);
            const float2 gf = __half22float2(gh[j]);
            const float2 uf = __half22float2(uh[j]);
            acc_g = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, acc_g));
            acc_u = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, acc_u));
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu_g = acc_g / (1.0f + __expf(-acc_g));
        mid_out[e * N_inter + row] = __float2half(silu_g * acc_u);
    }
}

__global__ void k_fp16_down_weighted_sum_batched(
    const __half* __restrict__ mid_in,     // [top_k, N_inter]
    const float*  __restrict__ rw,         // [top_k]
    const __half* __restrict__ cache_fp16, // [num_slots, 3 * N_inter * H]
    const int32_t* __restrict__ slot_ids,  // [top_k]
    __half* __restrict__ y_out,            // [H]
    int H, int N_inter, int top_k, int64_t stride_fp16, int64_t off_down
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const int vec_iters = N_inter >> 8;
    const int elem_off = lane << 3;
    float total = 0.0f;

    for (int e = 0; e < top_k; ++e) {
        const int slot = slot_ids[e];
        const float w_route = rw[e];
        const __half* x_e = mid_in + static_cast<int64_t>(e) * N_inter;
        const __half* d_row = cache_fp16 + static_cast<int64_t>(slot) * stride_fp16 + off_down + static_cast<int64_t>(row) * N_inter;

        float acc = 0.0f;
        for (int it = 0; it < vec_iters; ++it) {
            const int idx = (it << 8) + elem_off;
            const float4 xv = *reinterpret_cast<const float4*>(x_e + idx);
            const float4 dv = *reinterpret_cast<const float4*>(d_row + idx);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            const half2* dh = reinterpret_cast<const half2*>(&dv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __half22float2(xh[j]);
                const float2 df = __half22float2(dh[j]);
                acc = fmaf(df.x, xf.x, fmaf(df.y, xf.y, acc));
            }
        }
        total = fmaf(w_route, acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        y_out[row] = __float2half(total);
    }
}

}  // namespace

void batched_bitplane_moe_forward(
    torch::Tensor x,         // [K] fp16
    torch::Tensor rw,        // [top_k] fp32
    torch::Tensor cache_p0,  // [num_slots, stride_p0] uint8
    torch::Tensor cache_p1,  // [num_slots, stride_p1] uint8
    torch::Tensor slot_ids,  // [top_k] int32
    torch::Tensor use_s2,    // [top_k] int8
    torch::Tensor mid_buf,   // [top_k, N_inter] fp16
    torch::Tensor y_out,     // [H] fp16
    int64_t N_inter, int64_t H
) {
    const int top_k = static_cast<int>(slot_ids.size(0));
    const int64_t stride_p0 = cache_p0.stride(0);
    const int64_t stride_p1 = cache_p1.stride(0);
    const int64_t mat_p0 = (N_inter * H) / 2;
    const int64_t mat_ew = (N_inter * H) / 128;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 g1(top_k, (N_inter + 3) / 4);
    k_bp_gate_up_silu_batched<<<g1, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        cache_p0.data_ptr<uint8_t>(),
        cache_p1.data_ptr<uint8_t>(),
        slot_ids.data_ptr<int32_t>(),
        use_s2.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(mid_buf.data_ptr<at::Half>()),
        static_cast<int>(N_inter), static_cast<int>(H),
        stride_p0, stride_p1,
        mat_p0, 3 * mat_p0, 3 * mat_p0 + mat_ew, mat_p0
    );

    dim3 g2((H + 3) / 4);
    k_bp_down_weighted_sum_batched<<<g2, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(mid_buf.data_ptr<at::Half>()),
        rw.data_ptr<float>(),
        cache_p0.data_ptr<uint8_t>(),
        cache_p1.data_ptr<uint8_t>(),
        slot_ids.data_ptr<int32_t>(),
        use_s2.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(y_out.data_ptr<at::Half>()),
        static_cast<int>(H), static_cast<int>(N_inter), top_k,
        stride_p0, stride_p1,
        2 * mat_p0, 3 * mat_p0 + 2 * mat_ew, 2 * mat_p0
    );
}

void batched_fp16_moe_forward(
    torch::Tensor x,          // [K] fp16
    torch::Tensor rw,         // [top_k] fp32
    torch::Tensor cache_fp16, // [num_slots, 3 * N_inter * H] fp16
    torch::Tensor slot_ids,   // [top_k] int32
    torch::Tensor mid_buf,    // [top_k, N_inter] fp16
    torch::Tensor y_out,      // [H] fp16
    int64_t N_inter, int64_t H
) {
    const int top_k = static_cast<int>(slot_ids.size(0));
    const int64_t stride_fp16 = cache_fp16.stride(0);
    const int64_t mat_fp16 = N_inter * H;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 g1(top_k, (N_inter + 3) / 4);
    k_fp16_gate_up_silu_batched<<<g1, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(cache_fp16.data_ptr<at::Half>()),
        slot_ids.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(mid_buf.data_ptr<at::Half>()),
        static_cast<int>(N_inter), static_cast<int>(H),
        stride_fp16, mat_fp16
    );

    dim3 g2((H + 3) / 4);
    k_fp16_down_weighted_sum_batched<<<g2, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(mid_buf.data_ptr<at::Half>()),
        rw.data_ptr<float>(),
        reinterpret_cast<const __half*>(cache_fp16.data_ptr<at::Half>()),
        slot_ids.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(y_out.data_ptr<at::Half>()),
        static_cast<int>(H), static_cast<int>(N_inter), top_k,
        stride_fp16, 2 * mat_fp16
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batched_bitplane_moe_forward", &batched_bitplane_moe_forward, "Fused 2-kernel Batched Bit-Plane MoE layer (CUDA)");
    m.def("batched_fp16_moe_forward", &batched_fp16_moe_forward, "Fused 2-kernel Batched FP16 MoE layer (CUDA)");
}
