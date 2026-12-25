// ============================================================================
// [FP16/FP32 Reference Control — Exp 2C]
// Native C++/CUDA-Graph Qwen3-MoE Decode Engine + Dual-Stream H2D/Compute Overlap
// (`hardware/kernels/qwen3_moe_cudagraph_engine.cu`)
// NOTE: This file provides the Exact FP16 & FP32-accum CUDA-Graph reference
// control benchmarked head-to-head against our 100% ZERO-FLOAT pure-integer
// engine (`qwen3_moe_pure_int_cudagraph.cu`, PTX FP=0, SASS FP/SFU=0).
//
// Eliminates the ~36.4 ms/tok HuggingFace Eager Python 48-layer Attention wrapper:
//   - Per-layer static CUDA Graph captures:
//       Input RMSNorm -> Fused QKV GEMV -> Q/K RMSNorm + NeoX RoPE + KV Append
//       -> GQA Decode Attention -> Fused O_proj + Residual Add
//       -> Post-Attn RMSNorm -> Router GEMV + Softmax + Top-8 + D2H sel[8]
//     with zero graph recapture across decode steps (reads device `*d_pos`).
//   - Zero-Python C++ O(1) per-layer Dynamic LRU cache + Dual-Stream Overlap:
//       * When k_hot > 0: `copy_stream` transfers cache-miss experts (or P1
//         upgrades) asynchronously while `compute_stream` SIMULTANEOUSLY
//         computes all cache-HIT experts.
//       * When k_hot == 0 (3.0 GiB cold streaming): 2-wave dual-stream pipeline
//         overlaps Wave-1 MoE compute with Wave-2 PCIe H2D DMA.
//   - Identical C++/CUDA-Graph backbone + C++ LRU + Dual-Stream engine for BOTH
//     Exact FP16 and Radix-16 Bit-Plane (S=2, Top-4, Top-2, S=1) for 100% fair
//     like-for-like end-to-end comparisons on PCIe Gen5/Gen4/Gen3.
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace {

static constexpr int MAX_TOP_K = 8;

struct ExpertBatch {
    int32_t slots[MAX_TOP_K];
    float   rw[MAX_TOP_K];
    int8_t  use_s2[MAX_TOP_K];
    int     count;
};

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
// 1. Embedding lookup for single token (reads *d_tok_id on device)
// ----------------------------------------------------------------------------
__global__ void k_embed_lookup(
    const __half* __restrict__ embed_w, // [V, H]
    const int32_t* __restrict__ d_tok_id,
    __half* __restrict__ h_out,         // [H]
    int H
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < H) {
        const int64_t tok = static_cast<int64_t>(*d_tok_id);
        h_out[tid] = embed_w[tok * H + tid];
    }
}

// ----------------------------------------------------------------------------
// 2. RMSNorm (H=2048, 1 block of 256 threads = 8 floats/thread)
// ----------------------------------------------------------------------------
__global__ void k_rmsnorm(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int H, float eps
) {
    __shared__ float s_sum[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float sq = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __half2float(x[i]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < 8) ? s_sum[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    for (int i = tid; i < H; i += blockDim.x) {
        float v = __half2float(x[i]) * inv_rms * __half2float(w[i]);
        y[i] = __float2half(v);
    }
}

// ----------------------------------------------------------------------------
// 3. Vectorized FP16 GEMV (1 warp = 1 row, float4 = 8 halfs/lane/iter)
//    Optional residual add: y[row] = dot(W[row], x) + (add_res ? res[row] : 0)
//    Requires K % 256 == 0 (holds for K=2048 and K=4096).
// ----------------------------------------------------------------------------
template <bool ADD_RES>
__global__ void k_fp16_gemv(
    const __half* __restrict__ x,
    const __half* __restrict__ W,
    const __half* __restrict__ res,
    __half* __restrict__ y,
    int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const __half* w_row = W + static_cast<int64_t>(row) * K;
    const int iters = K >> 8; // K / 256
    const int elem_off = lane << 3;
    float acc = 0.0f;

    for (int it = 0; it < iters; ++it) {
        const int idx = (it << 8) + elem_off;
        const float4 xv = *reinterpret_cast<const float4*>(x + idx);
        const float4 wv = *reinterpret_cast<const float4*>(w_row + idx);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __half22float2(xh[j]);
            const float2 wf = __half22float2(wh[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (ADD_RES) {
            acc += __half2float(res[row]);
        }
        y[row] = __float2half(acc);
    }
}

// ----------------------------------------------------------------------------
// 4. Q/K RMSNorm + NeoX Split-Half RoPE + KV-Cache Append
//    Grid: (n_q_heads + 2 * n_kv_heads) blocks, 64 threads/block (each thread
//    handles pair (i, i + 64) for head_dim = 128!).
//    qkv_buf layout: [Q (n_q*128), K (n_kv*128), V (n_kv*128)]
//    k_cache/v_cache layout: [max_seq, n_kv, 128]
// ----------------------------------------------------------------------------
__global__ void k_qknorm_rope_kv_append(
    const __half* __restrict__ qkv_buf,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float*  __restrict__ cos_tab,   // [max_seq, 64]
    const float*  __restrict__ sin_tab,   // [max_seq, 64]
    const int32_t* __restrict__ d_pos,
    __half* __restrict__ q_out,           // [n_q, 128]
    __half* __restrict__ k_cache,         // [max_seq, n_kv, 128]
    __half* __restrict__ v_cache,         // [max_seq, n_kv, 128]
    int n_q, int n_kv, float eps
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    const int pos = *d_pos;
    constexpr int HD = 128;
    constexpr int HALF = 64;

    if (bid < n_q) {
        // Q head: RMSNorm + RoPE
        const __half* src = qkv_buf + bid * HD;
        float x0 = __half2float(src[tid]);
        float x1 = __half2float(src[tid + HALF]);
        __shared__ float s_w[2];
        float sq = x0 * x0 + x1 * x1;
        sq = warp_reduce_sum(sq);
        if ((tid & 31) == 0) s_w[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((s_w[0] + s_w[1]) / 128.0f + eps);
        // Apply RMSNorm and round to fp16 matching HF Qwen3RMSNorm before RoPE
        float n0 = __half2float(__float2half(x0 * inv_rms * __half2float(q_norm_w[tid])));
        float n1 = __half2float(__float2half(x1 * inv_rms * __half2float(q_norm_w[tid + HALF])));
        float c = cos_tab[pos * HALF + tid];
        float s = sin_tab[pos * HALF + tid];
        __half* dst = q_out + bid * HD;
        dst[tid]        = __float2half(n0 * c - n1 * s);
        dst[tid + HALF] = __float2half(n1 * c + n0 * s);
    } else if (bid < n_q + n_kv) {
        // K head: RMSNorm + RoPE -> write k_cache[pos, k_head]
        const int kh = bid - n_q;
        const __half* src = qkv_buf + (n_q + kh) * HD;
        float x0 = __half2float(src[tid]);
        float x1 = __half2float(src[tid + HALF]);
        __shared__ float s_w[2];
        float sq = x0 * x0 + x1 * x1;
        sq = warp_reduce_sum(sq);
        if ((tid & 31) == 0) s_w[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((s_w[0] + s_w[1]) / 128.0f + eps);
        float n0 = __half2float(__float2half(x0 * inv_rms * __half2float(k_norm_w[tid])));
        float n1 = __half2float(__float2half(x1 * inv_rms * __half2float(k_norm_w[tid + HALF])));
        float c = cos_tab[pos * HALF + tid];
        float s = sin_tab[pos * HALF + tid];
        __half* dst = k_cache + (static_cast<int64_t>(pos) * n_kv + kh) * HD;
        dst[tid]        = __float2half(n0 * c - n1 * s);
        dst[tid + HALF] = __float2half(n1 * c + n0 * s);
    } else {
        // V head: copy directly to v_cache[pos, v_head]
        const int vh = bid - n_q - n_kv;
        const __half* src = qkv_buf + (n_q + n_kv + vh) * HD;
        __half* dst = v_cache + (static_cast<int64_t>(pos) * n_kv + vh) * HD;
        dst[tid]        = src[tid];
        dst[tid + HALF] = src[tid + HALF];
    }
}

// ----------------------------------------------------------------------------
// 5. Exact GQA Single-Token Decode Attention (Online Softmax in FP32)
//    Grid: n_q blocks (32), Block: 128 threads (= head_dim)
//    Each thread holds 1 element of q[qh, tid] and 1 accumulator acc[tid].
// ----------------------------------------------------------------------------
__global__ void k_gqa_decode_attn(
    const __half* __restrict__ q,        // [n_q, 128]
    const __half* __restrict__ k_cache,  // [max_seq, n_kv, 128]
    const __half* __restrict__ v_cache,  // [max_seq, n_kv, 128]
    const int32_t* __restrict__ d_pos,
    __half* __restrict__ attn_out,       // [n_q, 128]
    int n_q, int n_kv
) {
    const int qh = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int wid = tid >> 5;    // 0..3
    const int kh = qh / (n_q / n_kv);
    const int seq_len = (*d_pos) + 1;
    constexpr int HD = 128;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const float q_val = __half2float(q[qh * HD + tid]);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    __shared__ float s_dot[4];
    __shared__ float s_score;

    const int64_t stride_t = static_cast<int64_t>(n_kv) * HD;
    const int64_t kh_off = static_cast<int64_t>(kh) * HD;

    for (int t = 0; t < seq_len; ++t) {
        const int64_t base = t * stride_t + kh_off;
        float prod = q_val * __half2float(k_cache[base + tid]);
        prod = warp_reduce_sum(prod);
        if (lane == 0) s_dot[wid] = prod;
        __syncthreads();
        if (tid == 0) {
            s_score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        }
        __syncthreads();

        const float sc = s_score;
        const float new_m = fmaxf(m_max, sc);
        const float alpha = __expf(m_max - new_m);
        const float beta  = __expf(sc - new_m);
        o_acc = o_acc * alpha + beta * __half2float(v_cache[base + tid]);
        l_sum = l_sum * alpha + beta;
        m_max = new_m;
    }

    attn_out[qh * HD + tid] = __float2half(o_acc / l_sum);
}

// ----------------------------------------------------------------------------
// 6. Router GEMV (128 x 2048) + FP32 Softmax + Top-8 + Normalize
//    Grid: 1 block of 128 threads (or 16 blocks for GEMV + 1 block for Top-8).
//    Using 2 tiny kernels keeps GEMV parallel across 32 blocks (4 warps/block = 128 rows)!
// ----------------------------------------------------------------------------
__global__ void k_router_softmax_topk8(
    const __half* __restrict__ logits, // [128]
    int32_t* __restrict__ d_sel,       // [8]
    float*   __restrict__ d_rw         // [8]
) {
    // 1 block of 128 threads
    const int tid = threadIdx.x;
    __shared__ float vals[128];
    __shared__ int32_t idxs[128];
    vals[tid] = __half2float(logits[tid]);
    idxs[tid] = tid;
    __syncthreads();

    if (tid == 0) {
        float mx = vals[0];
        for (int i = 1; i < 128; ++i) mx = fmaxf(mx, vals[i]);
        float sum = 0.0f;
        for (int i = 0; i < 128; ++i) {
            vals[i] = expf(vals[i] - mx);
            sum += vals[i];
        }
        float inv_s = 1.0f / sum;
        for (int i = 0; i < 128; ++i) vals[i] *= inv_s;

        // Exact Top-8 selection
        float top_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best = k;
            for (int j = k + 1; j < 128; ++j) {
                if (vals[j] > vals[best]) best = j;
            }
            float tv = vals[k]; vals[k] = vals[best]; vals[best] = tv;
            int ti = idxs[k]; idxs[k] = idxs[best]; idxs[best] = ti;
            top_sum += vals[k];
        }
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) {
            d_sel[k] = idxs[k];
            d_rw[k]  = vals[k] * inv_top;
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Batched Multi-Expert MoE Kernels (Pass ExpertBatch by value -> 0 H2D!)
//    Supports arbitrary batch size (1..8) and IN-PLACE residual accumulation
//    directly into `h_cur` so Hits and Misses sum cleanly with 0 extra kernels!
// ----------------------------------------------------------------------------
__global__ void k_bp_gate_up_silu_sub(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ cache_p0,
    const uint8_t* __restrict__ cache_p1,
    ExpertBatch batch,
    __half* __restrict__ mid_out,
    int N_inter, int K,
    int64_t stride_p0, int64_t stride_p1,
    int64_t off_up_p0, int64_t off_gate_ew, int64_t off_up_ew, int64_t off_up_p1
) {
    const int e = blockIdx.x;
    if (e >= batch.count) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + warp_id;
    if (row >= N_inter) return;

    const int slot = batch.slots[e];
    const bool s2 = (batch.use_s2[e] != 0);
    const int num_groups = K >> 7;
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
    const int byte_off = lane << 1;
    const int elem_off = lane << 2;

    for (int g = 0; g < num_groups; ++g) {
        const int x_base = (g << 7) + elem_off;
        const half2 x01 = *reinterpret_cast<const half2*>(x + x_base);
        const half2 x23 = *reinterpret_cast<const half2*>(x + x_base + 2);
        const float fx0 = __half2float(x01.x), fx1 = __half2float(x01.y);
        const float fx2 = __half2float(x23.x), fx3 = __half2float(x23.y);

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
        const float dg = fmaf(gw0, fx0, fmaf(gw1, fx1, fmaf(gw2, fx2, gw3 * fx3)));
        const float du = fmaf(uw0, fx0, fmaf(uw1, fx1, fmaf(uw2, fx2, uw3 * fx3)));
        acc_g = fmaf(dg, sg, acc_g);
        acc_u = fmaf(du, su, acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu_g = acc_g / (1.0f + __expf(-acc_g));
        mid_out[static_cast<int64_t>(e) * N_inter + row] = __float2half(silu_g * acc_u);
    }
}

__global__ void k_bp_down_add_sub(
    const __half* __restrict__ mid_in,
    const uint8_t* __restrict__ cache_p0,
    const uint8_t* __restrict__ cache_p1,
    ExpertBatch batch,
    __half* __restrict__ h_inout, // adds directly into residual h_cur!
    int H, int N_inter,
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

    for (int e = 0; e < batch.count; ++e) {
        const int slot = batch.slots[e];
        const bool s2 = (batch.use_s2[e] != 0);
        const float w_route = batch.rw[e];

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
            const float fx0 = __half2float(x01.x), fx1 = __half2float(x01.y);
            const float fx2 = __half2float(x23.x), fx3 = __half2float(x23.y);

            const int b_idx = (g << 6) + byte_off;
            const uint16_t db0 = *reinterpret_cast<const uint16_t*>(d_p0_row + b_idx);
            float dw0 = static_cast<float>((int)(db0 & 0xF) - 8);
            float dw1 = static_cast<float>((int)((db0 >> 4) & 0xF) - 8);
            float dw2 = static_cast<float>((int)((db0 >> 8) & 0xF) - 8);
            float dw3 = static_cast<float>((int)((db0 >> 12) & 0xF) - 8);

            if (s2) {
                const uint16_t db1 = *reinterpret_cast<const uint16_t*>(d_p1_row + b_idx);
                dw0 = fmaf(static_cast<float>((int)(db1 & 0xF) - 8), 0.0625f, dw0);
                dw1 = fmaf(static_cast<float>((int)((db1 >> 4) & 0xF) - 8), 0.0625f, dw1);
                dw2 = fmaf(static_cast<float>((int)((db1 >> 8) & 0xF) - 8), 0.0625f, dw2);
                dw3 = fmaf(static_cast<float>((int)((db1 >> 12) & 0xF) - 8), 0.0625f, dw3);
            }
            const float sd = e8m0_to_float(d_ew_row[g]);
            const float dd = fmaf(dw0, fx0, fmaf(dw1, fx1, fmaf(dw2, fx2, dw3 * fx3)));
            acc = fmaf(dd, sd, acc);
        }
        total = fmaf(w_route, acc, total);
    }

    total = warp_reduce_sum(total);
    if (lane == 0) {
        h_inout[row] = __float2half(__half2float(h_inout[row]) + total);
    }
}

__global__ void k_fp16_gate_up_silu_sub(
    const __half* __restrict__ x,
    const __half* __restrict__ cache_fp16,
    ExpertBatch batch,
    __half* __restrict__ mid_out,
    int N_inter, int K,
    int64_t stride_fp16, int64_t off_up
) {
    const int e = blockIdx.x;
    if (e >= batch.count) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + warp_id;
    if (row >= N_inter) return;

    const int slot = batch.slots[e];
    const __half* base = cache_fp16 + static_cast<int64_t>(slot) * stride_fp16;
    const __half* g_row = base + static_cast<int64_t>(row) * K;
    const __half* u_row = base + off_up + static_cast<int64_t>(row) * K;

    const int vec_iters = K >> 8;
    const int elem_off = lane << 3;
    float acc_g = 0.0f, acc_u = 0.0f;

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
        mid_out[static_cast<int64_t>(e) * N_inter + row] = __float2half(silu_g * acc_u);
    }
}

__global__ void k_fp16_down_add_sub(
    const __half* __restrict__ mid_in,
    const __half* __restrict__ cache_fp16,
    ExpertBatch batch,
    __half* __restrict__ h_inout,
    int H, int N_inter,
    int64_t stride_fp16, int64_t off_down
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const int vec_iters = N_inter >> 8;
    const int elem_off = lane << 3;
    float total = 0.0f;

    for (int e = 0; e < batch.count; ++e) {
        const int slot = batch.slots[e];
        const float w_route = batch.rw[e];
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
        h_inout[row] = __float2half(__half2float(h_inout[row]) + total);
    }
}

// ----------------------------------------------------------------------------
// 8. Two-stage Argmax on FP16 logits [V] -> d_next_tok
// ----------------------------------------------------------------------------
__global__ void k_argmax_stage1(
    const __half* __restrict__ logits,
    float* __restrict__ blk_max,
    int32_t* __restrict__ blk_idx,
    int V
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += gridDim.x * 256) {
        float v = __half2float(logits[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_max[blockIdx.x] = s_val[0];
        blk_idx[blockIdx.x] = s_idx[0];
    }
}

__global__ void k_argmax_stage2(
    const float* __restrict__ blk_max,
    const int32_t* __restrict__ blk_idx,
    int32_t* __restrict__ d_out_tok,
    int n_blks
) {
    if (threadIdx.x == 0) {
        float best_v = blk_max[0];
        int32_t best_i = blk_idx[0];
        for (int i = 1; i < n_blks; ++i) {
            if (blk_max[i] > best_v) {
                best_v = blk_max[i];
                best_i = blk_idx[i];
            }
        }
        *d_out_tok = best_i;
    }
}

// ----------------------------------------------------------------------------
// Fast C++ Per-Layer LRU (N_EXP = 128 -> O(1) lookup, < 0.2 us per layer!)
// ----------------------------------------------------------------------------
struct LayerLRU {
    int capacity = 0;
    int size = 0;
    int32_t exp_to_slot[128];
    int32_t slot_to_exp[128];
    uint64_t slot_stamp[128];
    uint8_t  slot_has_p1[128];
    uint64_t clock = 0;

    void reset(int cap) {
        capacity = cap;
        size = 0;
        clock = 0;
        for (int i = 0; i < 128; ++i) {
            exp_to_slot[i] = -1;
            slot_to_exp[i] = -1;
            slot_stamp[i] = 0;
            slot_has_p1[i] = 0;
        }
    }

    int lookup_touch(int eidx) {
        int s = exp_to_slot[eidx];
        if (s >= 0) slot_stamp[s] = ++clock;
        return s;
    }

    int alloc_or_evict(int eidx, const int32_t* active_8) {
        int s = -1;
        if (size < capacity) {
            s = size++;
        } else {
            // Find least-recently-used slot not in active_8
            uint64_t min_st = UINT64_MAX;
            for (int c = 0; c < capacity; ++c) {
                int old_e = slot_to_exp[c];
                bool protected_e = false;
                for (int k = 0; k < 8; ++k) {
                    if (active_8[k] == old_e) { protected_e = true; break; }
                }
                if (!protected_e && slot_stamp[c] < min_st) {
                    min_st = slot_stamp[c];
                    s = c;
                }
            }
            int old_e = slot_to_exp[s];
            if (old_e >= 0) exp_to_slot[old_e] = -1;
        }
        exp_to_slot[eidx] = s;
        slot_to_exp[s] = eidx;
        slot_stamp[s] = ++clock;
        slot_has_p1[s] = 0;
        return s;
    }
};

}  // namespace

// ============================================================================
// C++ Engine Class: Captures 48 Per-Layer CUDA Graphs + Final LM-Head Graph
// and runs the full 48-layer decode step in C++ with Dual-Stream H2D Overlap!
// ============================================================================
class Qwen3MoECUDAGraphEngine {
public:
    int L = 48, H = 2048, N_Q = 32, N_KV = 4, HD = 128, N_INTER = 768, V = 151936, MAX_SEQ = 512;
    float eps = 1e-6f;
    bool use_dual_stream = true;

    // Kept references to prevent Python GC
    std::vector<torch::Tensor> hold_tensors;
    torch::Tensor t_logits_ref;

    // Device pointers for dense backbone weights
    const __half* d_embed_w = nullptr;
    const __half* d_final_norm = nullptr;
    const __half* d_lm_head_w = nullptr;
    const float*  d_cos_tab = nullptr;
    const float*  d_sin_tab = nullptr;

    std::vector<const __half*> d_in_ln, d_qkv_w, d_q_norm, d_k_norm, d_o_w, d_post_ln, d_gate_w;
    std::vector<__half*> d_k_cache, d_v_cache;

    // Expert L3 pinned host pointers: [layer * 128 + eidx]
    std::vector<const __half*>  h_fp16_l3;
    std::vector<const uint8_t*> h_p0_l3;
    std::vector<const uint8_t*> h_p1_l3;

    // GPU expert cache pools per layer (shared pointer if k_hot == 0)
    std::vector<__half*>  d_cache_fp16;
    std::vector<uint8_t*> d_cache_p0;
    std::vector<uint8_t*> d_cache_p1;
    int64_t stride_fp16 = 0, stride_p0 = 0, stride_p1 = 0;
    int64_t bytes_fp16 = 0, bytes_p0 = 0, bytes_p1 = 0;
    int64_t mat_fp16 = 0, mat_p0 = 0, mat_ew = 0;

    // Scratch GPU buffers
    __half *d_h_cur = nullptr, *d_h_norm = nullptr, *d_qkv_buf = nullptr, *d_q_buf = nullptr;
    __half *d_attn_out = nullptr, *d_router_logits = nullptr, *d_mid_buf = nullptr, *d_logits = nullptr;
    float  *d_rw = nullptr, *d_blk_max = nullptr;
    int32_t *d_sel = nullptr, *d_pos = nullptr, *d_tok_id = nullptr, *d_next_tok = nullptr, *d_blk_idx = nullptr;

    // Pinned host sync buffers (tiny: 32B sel + 32B rw + 4B next_tok)
    int32_t* h_sel_pin = nullptr;
    float*   h_rw_pin = nullptr;
    int32_t* h_tok_pin = nullptr;

    // Streams, events, CUDA Graphs
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t  router_done_ev = nullptr;
    cudaEvent_t  dma_ev1 = nullptr, dma_ev2 = nullptr;
    cudaEvent_t  step_done_ev = nullptr;

    cudaGraphExec_t embed_graph_exec = nullptr;
    std::vector<cudaGraphExec_t> layer_graph_exec;
    cudaGraphExec_t lm_head_graph_exec = nullptr;
    bool graphs_built = false;

    // C++ LRU state & accounting
    std::vector<LayerLRU> lrus;
    int mode_id = 0; // 0 = fp16, 1 = bitplane
    int k_hot = 0;
    int k_hi = 8;
    int64_t stat_hits = 0, stat_misses = 0, stat_dma_bytes = 0;
    bool counting = false;

    Qwen3MoECUDAGraphEngine(
        torch::Tensor embed_w,
        torch::Tensor final_norm,
        torch::Tensor lm_head_w,
        torch::Tensor cos_tab,
        torch::Tensor sin_tab,
        std::vector<torch::Tensor> in_ln,
        std::vector<torch::Tensor> qkv_w,
        std::vector<torch::Tensor> q_norm,
        std::vector<torch::Tensor> k_norm,
        std::vector<torch::Tensor> o_w,
        std::vector<torch::Tensor> post_ln,
        std::vector<torch::Tensor> gate_w,
        std::vector<torch::Tensor> k_cache,
        std::vector<torch::Tensor> v_cache,
        int max_seq
    ) : MAX_SEQ(max_seq) {
        L = static_cast<int>(in_ln.size());
        H = static_cast<int>(embed_w.size(1));
        V = static_cast<int>(lm_head_w.size(0));
        mat_fp16 = static_cast<int64_t>(N_INTER) * H;
        mat_p0 = mat_fp16 / 2;
        mat_ew = mat_fp16 / 128;
        stride_fp16 = 3 * mat_fp16;
        stride_p0 = 3 * (mat_p0 + mat_ew);
        stride_p1 = 3 * mat_p0;
        bytes_fp16 = stride_fp16 * sizeof(__half);
        bytes_p0 = stride_p0;
        bytes_p1 = stride_p1;

        d_embed_w = reinterpret_cast<const __half*>(embed_w.data_ptr<at::Half>());
        d_final_norm = reinterpret_cast<const __half*>(final_norm.data_ptr<at::Half>());
        d_lm_head_w = reinterpret_cast<const __half*>(lm_head_w.data_ptr<at::Half>());
        d_cos_tab = cos_tab.data_ptr<float>();
        d_sin_tab = sin_tab.data_ptr<float>();

        hold_tensors.push_back(embed_w);
        hold_tensors.push_back(final_norm);
        hold_tensors.push_back(lm_head_w);
        hold_tensors.push_back(cos_tab);
        hold_tensors.push_back(sin_tab);

        d_in_ln.resize(L); d_qkv_w.resize(L); d_q_norm.resize(L); d_k_norm.resize(L);
        d_o_w.resize(L); d_post_ln.resize(L); d_gate_w.resize(L);
        d_k_cache.resize(L); d_v_cache.resize(L);
        for (int l = 0; l < L; ++l) {
            d_in_ln[l] = reinterpret_cast<const __half*>(in_ln[l].data_ptr<at::Half>());
            d_qkv_w[l] = reinterpret_cast<const __half*>(qkv_w[l].data_ptr<at::Half>());
            d_q_norm[l] = reinterpret_cast<const __half*>(q_norm[l].data_ptr<at::Half>());
            d_k_norm[l] = reinterpret_cast<const __half*>(k_norm[l].data_ptr<at::Half>());
            d_o_w[l] = reinterpret_cast<const __half*>(o_w[l].data_ptr<at::Half>());
            d_post_ln[l] = reinterpret_cast<const __half*>(post_ln[l].data_ptr<at::Half>());
            d_gate_w[l] = reinterpret_cast<const __half*>(gate_w[l].data_ptr<at::Half>());
            d_k_cache[l] = reinterpret_cast<__half*>(k_cache[l].data_ptr<at::Half>());
            d_v_cache[l] = reinterpret_cast<__half*>(v_cache[l].data_ptr<at::Half>());
            hold_tensors.insert(hold_tensors.end(), {in_ln[l], qkv_w[l], q_norm[l], k_norm[l], o_w[l], post_ln[l], gate_w[l], k_cache[l], v_cache[l]});
        }

        auto opts_f16 = torch::TensorOptions().dtype(torch::kFloat16).device(embed_w.device());
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(embed_w.device());
        auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(embed_w.device());

        auto t_h_cur = torch::empty({H}, opts_f16);
        auto t_h_norm = torch::empty({H}, opts_f16);
        auto t_qkv = torch::empty({(N_Q + 2 * N_KV) * HD}, opts_f16);
        auto t_q = torch::empty({N_Q * HD}, opts_f16);
        auto t_attn = torch::empty({N_Q * HD}, opts_f16);
        auto t_rlog = torch::empty({128}, opts_f16);
        auto t_mid = torch::empty({MAX_TOP_K, N_INTER}, opts_f16);
        auto t_logits = torch::empty({V}, opts_f16);
        auto t_rw = torch::empty({MAX_TOP_K}, opts_f32);
        auto t_bmax = torch::empty({256}, opts_f32);
        auto t_sel = torch::empty({MAX_TOP_K}, opts_i32);
        auto t_pos = torch::zeros({1}, opts_i32);
        auto t_tok = torch::zeros({1}, opts_i32);
        auto t_ntok = torch::zeros({1}, opts_i32);
        auto t_bidx = torch::empty({256}, opts_i32);

        d_h_cur = reinterpret_cast<__half*>(t_h_cur.data_ptr<at::Half>());
        d_h_norm = reinterpret_cast<__half*>(t_h_norm.data_ptr<at::Half>());
        d_qkv_buf = reinterpret_cast<__half*>(t_qkv.data_ptr<at::Half>());
        d_q_buf = reinterpret_cast<__half*>(t_q.data_ptr<at::Half>());
        d_attn_out = reinterpret_cast<__half*>(t_attn.data_ptr<at::Half>());
        d_router_logits = reinterpret_cast<__half*>(t_rlog.data_ptr<at::Half>());
        d_mid_buf = reinterpret_cast<__half*>(t_mid.data_ptr<at::Half>());
        d_logits = reinterpret_cast<__half*>(t_logits.data_ptr<at::Half>());
        d_rw = t_rw.data_ptr<float>();
        d_blk_max = t_bmax.data_ptr<float>();
        d_sel = t_sel.data_ptr<int32_t>();
        d_pos = t_pos.data_ptr<int32_t>();
        d_tok_id = t_tok.data_ptr<int32_t>();
        d_next_tok = t_ntok.data_ptr<int32_t>();
        d_blk_idx = t_bidx.data_ptr<int32_t>();

        hold_tensors.insert(hold_tensors.end(), {t_h_cur, t_h_norm, t_qkv, t_q, t_attn, t_rlog, t_mid, t_logits, t_rw, t_bmax, t_sel, t_pos, t_tok, t_ntok, t_bidx});
        t_logits_ref = t_logits;

        cudaHostAlloc(&h_sel_pin, MAX_TOP_K * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_rw_pin,  MAX_TOP_K * sizeof(float),   cudaHostAllocDefault);
        cudaHostAlloc(&h_tok_pin, 2 * sizeof(int32_t),         cudaHostAllocDefault);

        cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&copy_stream,    cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&router_done_ev, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&dma_ev1,        cudaEventDisableTiming);
        cudaEventCreateWithFlags(&dma_ev2,        cudaEventDisableTiming);
        cudaEventCreateWithFlags(&step_done_ev,   cudaEventDisableTiming);

        lrus.resize(L);
        layer_graph_exec.assign(L, nullptr);
        build_cuda_graphs();
    }

    ~Qwen3MoECUDAGraphEngine() {
        if (embed_graph_exec) cudaGraphExecDestroy(embed_graph_exec);
        if (lm_head_graph_exec) cudaGraphExecDestroy(lm_head_graph_exec);
        for (auto g : layer_graph_exec) if (g) cudaGraphExecDestroy(g);
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (router_done_ev) cudaEventDestroy(router_done_ev);
        if (dma_ev1) cudaEventDestroy(dma_ev1);
        if (dma_ev2) cudaEventDestroy(dma_ev2);
        if (step_done_ev) cudaEventDestroy(step_done_ev);
        if (h_sel_pin) cudaFreeHost(h_sel_pin);
        if (h_rw_pin)  cudaFreeHost(h_rw_pin);
        if (h_tok_pin) cudaFreeHost(h_tok_pin);
    }

    void build_cuda_graphs() {
        // 1. Capture embed lookup graph
        cudaGraph_t g_emb;
        cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal);
        k_embed_lookup<<<(H + 255) / 256, 256, 0, compute_stream>>>(d_embed_w, d_tok_id, d_h_cur, H);
        cudaStreamEndCapture(compute_stream, &g_emb);
        cudaGraphInstantiate(&embed_graph_exec, g_emb, nullptr, nullptr, 0);
        cudaGraphDestroy(g_emb);

        // 2. Capture 48 per-layer Attention + Router CUDA Graphs!
        for (int l = 0; l < L; ++l) {
            cudaGraph_t g_l;
            cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal);
            k_rmsnorm<<<1, 256, 0, compute_stream>>>(d_h_cur, d_in_ln[l], d_h_norm, H, eps);
            k_fp16_gemv<false><<<((N_Q + 2 * N_KV) * HD + 3) / 4, 128, 0, compute_stream>>>(
                d_h_norm, d_qkv_w[l], nullptr, d_qkv_buf, (N_Q + 2 * N_KV) * HD, H);
            k_qknorm_rope_kv_append<<<N_Q + 2 * N_KV, 64, 0, compute_stream>>>(
                d_qkv_buf, d_q_norm[l], d_k_norm[l], d_cos_tab, d_sin_tab, d_pos,
                d_q_buf, d_k_cache[l], d_v_cache[l], N_Q, N_KV, eps);
            k_gqa_decode_attn<<<N_Q, 128, 0, compute_stream>>>(
                d_q_buf, d_k_cache[l], d_v_cache[l], d_pos, d_attn_out, N_Q, N_KV);
            k_fp16_gemv<true><<<(H + 3) / 4, 128, 0, compute_stream>>>(
                d_attn_out, d_o_w[l], d_h_cur, d_h_cur, H, N_Q * HD);
            k_rmsnorm<<<1, 256, 0, compute_stream>>>(d_h_cur, d_post_ln[l], d_h_norm, H, eps);
            k_fp16_gemv<false><<<128 / 4, 128, 0, compute_stream>>>(
                d_h_norm, d_gate_w[l], nullptr, d_router_logits, 128, H);
            k_router_softmax_topk8<<<1, 128, 0, compute_stream>>>(d_router_logits, d_sel, d_rw);
            cudaMemcpyAsync(h_sel_pin, d_sel, MAX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
            cudaMemcpyAsync(h_rw_pin,  d_rw,  MAX_TOP_K * sizeof(float),   cudaMemcpyDeviceToHost, compute_stream);
            cudaStreamEndCapture(compute_stream, &g_l);
            cudaGraphInstantiate(&layer_graph_exec[l], g_l, nullptr, nullptr, 0);
            cudaGraphDestroy(g_l);
        }

        // 3. Capture Final RMSNorm + LM-Head GEMV + 2-stage Argmax graph
        cudaGraph_t g_lm;
        cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal);
        k_rmsnorm<<<1, 256, 0, compute_stream>>>(d_h_cur, d_final_norm, d_h_norm, H, eps);
        k_fp16_gemv<false><<<(V + 3) / 4, 128, 0, compute_stream>>>(
            d_h_norm, d_lm_head_w, nullptr, d_logits, V, H);
        k_argmax_stage1<<<256, 256, 0, compute_stream>>>(d_logits, d_blk_max, d_blk_idx, V);
        k_argmax_stage2<<<1, 1, 0, compute_stream>>>(d_blk_max, d_blk_idx, d_next_tok, 256);
        cudaMemcpyAsync(h_tok_pin, d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream);
        cudaStreamEndCapture(compute_stream, &g_lm);
        cudaGraphInstantiate(&lm_head_graph_exec, g_lm, nullptr, nullptr, 0);
        cudaGraphDestroy(g_lm);

        graphs_built = true;
    }

    void bind_fp16_experts(
        std::vector<torch::Tensor> host_l3_flat, // length L*128 pinned fp16
        std::vector<torch::Tensor> gpu_caches,   // length L (or 1 shared if k_hot==0)
        int _k_hot, bool _dual_stream
    ) {
        mode_id = 0; k_hot = _k_hot; k_hi = 8; use_dual_stream = _dual_stream;
        h_fp16_l3.resize(L * 128);
        for (int i = 0; i < L * 128; ++i)
            h_fp16_l3[i] = reinterpret_cast<const __half*>(host_l3_flat[i].data_ptr<at::Half>());
        d_cache_fp16.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& t = (gpu_caches.size() == 1) ? gpu_caches[0] : gpu_caches[l];
            d_cache_fp16[l] = reinterpret_cast<__half*>(t.data_ptr<at::Half>());
        }
        for (int l = 0; l < L; ++l) lrus[l].reset(k_hot);
        reset_stats();
    }

    void bind_bitplane_experts(
        std::vector<torch::Tensor> host_p0_flat, // length L*128 pinned uint8
        std::vector<torch::Tensor> host_p1_flat, // length L*128 pinned uint8
        std::vector<torch::Tensor> gpu_p0_caches,
        std::vector<torch::Tensor> gpu_p1_caches,
        int _k_hot, int _k_hi, bool _dual_stream
    ) {
        mode_id = 1; k_hot = _k_hot; k_hi = _k_hi; use_dual_stream = _dual_stream;
        h_p0_l3.resize(L * 128);
        h_p1_l3.resize(L * 128);
        for (int i = 0; i < L * 128; ++i) {
            h_p0_l3[i] = host_p0_flat[i].data_ptr<uint8_t>();
            h_p1_l3[i] = host_p1_flat[i].data_ptr<uint8_t>();
        }
        d_cache_p0.resize(L);
        d_cache_p1.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& t0 = (gpu_p0_caches.size() == 1) ? gpu_p0_caches[0] : gpu_p0_caches[l];
            auto& t1 = (gpu_p1_caches.size() == 1) ? gpu_p1_caches[0] : gpu_p1_caches[l];
            d_cache_p0[l] = t0.data_ptr<uint8_t>();
            d_cache_p1[l] = t1.data_ptr<uint8_t>();
        }
        for (int l = 0; l < L; ++l) lrus[l].reset(k_hot);
        reset_stats();
    }

    void reset_stats() { stat_hits = 0; stat_misses = 0; stat_dma_bytes = 0; }
    void set_counting(bool c) { counting = c; }

    inline void launch_moe_batch(int l, const ExpertBatch& b) {
        if (b.count <= 0) return;
        dim3 g1(b.count, (N_INTER + 3) / 4);
        dim3 g2((H + 3) / 4);
        if (mode_id == 0) {
            k_fp16_gate_up_silu_sub<<<g1, 128, 0, compute_stream>>>(
                d_h_norm, d_cache_fp16[l], b, d_mid_buf, N_INTER, H, stride_fp16, mat_fp16);
            k_fp16_down_add_sub<<<g2, 128, 0, compute_stream>>>(
                d_mid_buf, d_cache_fp16[l], b, d_h_cur, H, N_INTER, stride_fp16, 2 * mat_fp16);
        } else {
            k_bp_gate_up_silu_sub<<<g1, 128, 0, compute_stream>>>(
                d_h_norm, d_cache_p0[l], d_cache_p1[l], b, d_mid_buf, N_INTER, H,
                stride_p0, stride_p1, mat_p0, 3 * mat_p0, 3 * mat_p0 + mat_ew, mat_p0);
            k_bp_down_add_sub<<<g2, 128, 0, compute_stream>>>(
                d_mid_buf, d_cache_p0[l], d_cache_p1[l], b, d_h_cur, H, N_INTER,
                stride_p0, stride_p1, 2 * mat_p0, 3 * mat_p0 + 2 * mat_ew, 2 * mat_p0);
        }
    }

    int32_t decode_one_token(int32_t tok_id, int32_t pos) {
        h_tok_pin[0] = tok_id;
        h_tok_pin[1] = pos;
        cudaMemcpyAsync(d_tok_id, &h_tok_pin[0], sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream);
        cudaMemcpyAsync(d_pos,    &h_tok_pin[1], sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream);
        cudaGraphLaunch(embed_graph_exec, compute_stream);

        cudaStream_t dma_stream = use_dual_stream ? copy_stream : compute_stream;

        for (int l = 0; l < L; ++l) {
            // 1. Launch static CUDA Graph for full Attention + RoPE + KV + Router!
            cudaGraphLaunch(layer_graph_exec[l], compute_stream);
            cudaEventRecord(router_done_ev, compute_stream);
            cudaEventSynchronize(router_done_ev);

            const int base_idx = l * 128;

            if (k_hot == 0) {
                // 100% Cold Streaming: 2-Wave Dual-Stream Pipeline (Wave1 0..3 || Wave2 4..7)!
                ExpertBatch w1{}, w2{};
                w1.count = 4; w2.count = 4;
                for (int r = 0; r < 8; ++r) {
                    const int eidx = h_sel_pin[r];
                    const int8_t s2 = (r < k_hi) ? 1 : 0;
                    ExpertBatch& wb = (r < 4) ? w1 : w2;
                    int idx = (r < 4) ? r : (r - 4);
                    wb.slots[idx] = r;
                    wb.rw[idx] = h_rw_pin[r];
                    wb.use_s2[idx] = s2;

                    if (mode_id == 0) {
                        cudaMemcpyAsync(d_cache_fp16[l] + static_cast<int64_t>(r) * stride_fp16,
                                        h_fp16_l3[base_idx + eidx], bytes_fp16, cudaMemcpyHostToDevice, dma_stream);
                        if (counting) { stat_misses++; stat_dma_bytes += bytes_fp16; }
                    } else {
                        cudaMemcpyAsync(d_cache_p0[l] + static_cast<int64_t>(r) * stride_p0,
                                        h_p0_l3[base_idx + eidx], bytes_p0, cudaMemcpyHostToDevice, dma_stream);
                        if (counting) { stat_misses++; stat_dma_bytes += bytes_p0; }
                        if (s2) {
                            cudaMemcpyAsync(d_cache_p1[l] + static_cast<int64_t>(r) * stride_p1,
                                            h_p1_l3[base_idx + eidx], bytes_p1, cudaMemcpyHostToDevice, dma_stream);
                            if (counting) stat_dma_bytes += bytes_p1;
                        }
                    }
                    if (r == 3 && use_dual_stream) {
                        cudaEventRecord(dma_ev1, dma_stream);
                    }
                }
                if (use_dual_stream) {
                    cudaEventRecord(dma_ev2, dma_stream);
                    cudaStreamWaitEvent(compute_stream, dma_ev1, 0);
                    launch_moe_batch(l, w1); // OVERLAPPED with Wave-2 H2D DMA!
                    cudaStreamWaitEvent(compute_stream, dma_ev2, 0);
                    launch_moe_batch(l, w2);
                } else {
                    ExpertBatch all{};
                    all.count = 8;
                    for (int r = 0; r < 8; ++r) {
                        all.slots[r] = r; all.rw[r] = h_rw_pin[r]; all.use_s2[r] = (r < k_hi) ? 1 : 0;
                    }
                    launch_moe_batch(l, all);
                }
            } else {
                // Dynamic Live C++ O(1) LRU + Dual-Stream Hit-Compute / Miss-DMA Overlap!
                LayerLRU& lru = lrus[l];
                ExpertBatch hits{}, misses{};
                hits.count = 0; misses.count = 0;

                for (int r = 0; r < 8; ++r) {
                    const int eidx = h_sel_pin[r];
                    const bool need_s2 = (r < k_hi);
                    int slot = lru.lookup_touch(eidx);
                    if (slot >= 0) {
                        if (counting) stat_hits++;
                        if (mode_id == 1 && need_s2 && !lru.slot_has_p1[slot]) {
                            // Cache hit on P0, needs P1 upgrade via copy_stream
                            cudaMemcpyAsync(d_cache_p1[l] + static_cast<int64_t>(slot) * stride_p1,
                                            h_p1_l3[base_idx + eidx], bytes_p1, cudaMemcpyHostToDevice, dma_stream);
                            lru.slot_has_p1[slot] = 1;
                            if (counting) stat_dma_bytes += bytes_p1;
                            int m = misses.count++;
                            misses.slots[m] = slot; misses.rw[m] = h_rw_pin[r]; misses.use_s2[m] = 1;
                        } else {
                            int h = hits.count++;
                            hits.slots[h] = slot; hits.rw[h] = h_rw_pin[r]; hits.use_s2[h] = need_s2 ? 1 : 0;
                        }
                    } else {
                        if (counting) stat_misses++;
                        slot = lru.alloc_or_evict(eidx, h_sel_pin);
                        if (mode_id == 0) {
                            cudaMemcpyAsync(d_cache_fp16[l] + static_cast<int64_t>(slot) * stride_fp16,
                                            h_fp16_l3[base_idx + eidx], bytes_fp16, cudaMemcpyHostToDevice, dma_stream);
                            if (counting) stat_dma_bytes += bytes_fp16;
                        } else {
                            cudaMemcpyAsync(d_cache_p0[l] + static_cast<int64_t>(slot) * stride_p0,
                                            h_p0_l3[base_idx + eidx], bytes_p0, cudaMemcpyHostToDevice, dma_stream);
                            if (counting) stat_dma_bytes += bytes_p0;
                            if (need_s2) {
                                cudaMemcpyAsync(d_cache_p1[l] + static_cast<int64_t>(slot) * stride_p1,
                                                h_p1_l3[base_idx + eidx], bytes_p1, cudaMemcpyHostToDevice, dma_stream);
                                lru.slot_has_p1[slot] = 1;
                                if (counting) stat_dma_bytes += bytes_p1;
                            }
                        }
                        int m = misses.count++;
                        misses.slots[m] = slot; misses.rw[m] = h_rw_pin[r]; misses.use_s2[m] = need_s2 ? 1 : 0;
                    }
                }

                if (use_dual_stream && misses.count > 0) {
                    cudaEventRecord(dma_ev1, dma_stream);
                }
                // Compute all HIT experts IMMEDIATELY while copy_stream transfers misses!
                if (hits.count > 0) {
                    launch_moe_batch(l, hits);
                }
                if (misses.count > 0) {
                    if (use_dual_stream) cudaStreamWaitEvent(compute_stream, dma_ev1, 0);
                    launch_moe_batch(l, misses);
                }
            }
        }

        // Final RMSNorm + LM-Head + Argmax via CUDA Graph!
        cudaGraphLaunch(lm_head_graph_exec, compute_stream);
        cudaEventRecord(step_done_ev, compute_stream);
        cudaEventSynchronize(step_done_ev);
        return h_tok_pin[0];
    }

    std::vector<int32_t> decode_loop(int32_t first_tok, int32_t start_pos, int n_steps) {
        std::vector<int32_t> out;
        out.reserve(n_steps);
        int32_t cur = first_tok;
        for (int s = 0; s < n_steps; ++s) {
            cur = decode_one_token(cur, start_pos + s);
            out.push_back(cur);
        }
        return out;
    }

    torch::Tensor get_last_logits() {
        return t_logits_ref;
    }

    std::tuple<int64_t, int64_t, int64_t> get_stats() const {
        return {stat_hits, stat_misses, stat_dma_bytes};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Qwen3MoECUDAGraphEngine>(m, "Qwen3MoECUDAGraphEngine")
        .def(py::init<
            torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>, int
        >())
        .def("bind_fp16_experts", &Qwen3MoECUDAGraphEngine::bind_fp16_experts)
        .def("bind_bitplane_experts", &Qwen3MoECUDAGraphEngine::bind_bitplane_experts)
        .def("reset_stats", &Qwen3MoECUDAGraphEngine::reset_stats)
        .def("set_counting", &Qwen3MoECUDAGraphEngine::set_counting)
        .def("decode_one_token", &Qwen3MoECUDAGraphEngine::decode_one_token)
        .def("decode_loop", &Qwen3MoECUDAGraphEngine::decode_loop)
        .def("get_last_logits", &Qwen3MoECUDAGraphEngine::get_last_logits)
        .def("get_stats", &Qwen3MoECUDAGraphEngine::get_stats);
}
