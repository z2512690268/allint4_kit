// ============================================================================
// [FP16/FP32 Reference Control — Exp 2F Fair Megakernel Baseline]
// SINGLE-LAUNCH PERSISTENT MEGAKERNEL + PINNED RING-BUFFER CPU PROXY (EXACT FP16)
// (`hardware/kernels/qwen3_moe_fp16_megakernel_ctrl.cu`)
//
// Structurally IDENTICAL to `qwen3_moe_pure_int_megakernel.cu` (same single
// `cudaLaunchCooperativeKernel`, same 48-layer persistent grid, same spinning
// host DMA proxy, same L2-coherent `__ldcg` cache loads, same dual-stream
// hit/miss overlap), differing ONLY in using Exact FP16 weights & FP32 accum
// so that all head-to-head comparisons strictly decouple Megakernel orchestration
// (prior art: Hazy Research No-Bubbles / Mirage Persistent Kernel) from our
// Radix-16 Bit-Plane + 0-FP/0-SFU Pure-Integer representation!
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <vector>
#include <cstring>
#include <stdexcept>

namespace cg = cooperative_groups;

namespace {

static constexpr int FP16_MK_TOP_K = 8;
static constexpr int FP16_MK_LAYERS_MAX = 64;

struct alignas(64) FP16MKMailbox {
    volatile int32_t req_seq;
    volatile int32_t sel[FP16_MK_TOP_K];
    volatile float   rw[FP16_MK_TOP_K];
    volatile int32_t hits_ready;
    volatile int32_t wave1_ready;
    volatile int32_t misses_ready;
    volatile int32_t hits_count;
    volatile int32_t hits_slots[FP16_MK_TOP_K];
    volatile float   hits_rw[FP16_MK_TOP_K];
    volatile int32_t misses_count;
    volatile int32_t misses_slots[FP16_MK_TOP_K];
    volatile float   misses_rw[FP16_MK_TOP_K];
    volatile int32_t next_tok_out;
};

__device__ __forceinline__ int32_t fp16_ld_acq_sys_s32(const volatile int32_t* ptr) {
    int32_t v;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

struct FP16MKParams {
    int L, H, N_Q, N_KV, HD, N_INTER, V;
    int32_t tok_id, pos, seq_base;
    int k_hot;
    bool use_dual_stream;
    bool write_logits;

    const __half* embed_w;
    const __half* final_norm;
    const __half* lm_head_w;
    const float*  cos_tab;
    const float*  sin_tab;

    const __half* const* in_ln;
    const __half* const* qkv_w;
    const __half* const* q_norm;
    const __half* const* k_norm;
    const __half* const* o_w;
    const __half* const* post_ln;
    const __half* const* gate_w;
    __half*       const* k_cache;
    __half*       const* v_cache;
    const __half* const* cache_fp16;

    int64_t stride_fp16, mat_fp16;

    __half* h_cur;
    __half* h_norm;
    __half* qkv_buf;
    __half* q_buf;
    __half* attn_out;
    __half* router_logits;
    __half* mid_buf;
    __half* logits_buf;
    float*  blk_max;
    int32_t* blk_idx;

    int32_t* d_wave1_ready;
    int32_t* d_misses_ready;
    int32_t* d_batch_i32; // [2 + 16]: hits_count, misses_count, hits_slots[8], misses_slots[8]
    float*   d_batch_rw;  // [16]:     hits_rw[8], misses_rw[8]
    FP16MKMailbox* mb;
};

__device__ __forceinline__ float fp16_mk_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float4 ldcg_f4(const __half* ptr) {
    return __ldcg(reinterpret_cast<const float4*>(ptr));
}

__device__ __forceinline__ void fp16_mk_rmsnorm_b0(
    const __half* x, const __half* w, __half* y, int H, int tid
) {
    __shared__ float s_sum[8], s_inv;
    const int lane = tid & 31, wid = tid >> 5;
    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) { float v = __half2float(x[i]); sq += v * v; }
    sq = fp16_mk_warp_sum(sq);
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_sum[k];
        s_inv = rsqrtf(tot / static_cast<float>(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < H; i += 256) {
        y[i] = __float2half(__half2float(x[i]) * inv * __half2float(w[i]));
    }
}

__device__ __forceinline__ float fp16_mk_gemv_row(
    const __half* x, const __half* w_row, int K, int lane
) {
    const int iters = K >> 8;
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
    return fp16_mk_warp_sum(acc);
}

__device__ __forceinline__ void fp16_mk_run_moe_subbatch(
    cg::grid_group& grid, const FP16MKParams& P, int l,
    int count, const int32_t* slots_arr, const float* rw_arr,
    int warp_global, int total_warps, int lane, int tid
) {
    if (count <= 0) return;
    // Read from GPU L2 device broadcast buffer (ZERO PCIe reads across all 156 blocks!)
    __shared__ int32_t s_slots[FP16_MK_TOP_K];
    __shared__ float   s_rw[FP16_MK_TOP_K];
    if (tid < count) {
        s_slots[tid] = slots_arr[tid];
        s_rw[tid]    = rw_arr[tid];
    }
    __syncthreads();

    const int H = P.H, N_inter = P.N_INTER;
    const __half* cpool = P.cache_fp16[l];
    const int iters_h = H >> 8;
    const int iters_n = N_inter >> 8;
    const int elem_off = lane << 3;

    // 1. Fused Gate + Up + SiLU (L2-coherent __ldcg for Copy-Engine H2D visibility!)
    const int total_gu = count * N_inter;
    for (int idx = warp_global; idx < total_gu; idx += total_warps) {
        const int e = idx / N_inter;
        const int row = idx - e * N_inter;
        const int slot = s_slots[e];
        const __half* base = cpool + static_cast<int64_t>(slot) * P.stride_fp16;
        const __half* g_row = base + static_cast<int64_t>(row) * H;
        const __half* u_row = base + P.mat_fp16 + static_cast<int64_t>(row) * H;
        float ag = 0.0f, au = 0.0f;
        for (int it = 0; it < iters_h; ++it) {
            const int off = (it << 8) + elem_off;
            const float4 xv = *reinterpret_cast<const float4*>(P.h_norm + off);
            const float4 gv = ldcg_f4(g_row + off);
            const float4 uv = ldcg_f4(u_row + off);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            const half2* gh = reinterpret_cast<const half2*>(&gv);
            const half2* uh = reinterpret_cast<const half2*>(&uv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __half22float2(xh[j]);
                const float2 gf = __half22float2(gh[j]);
                const float2 uf = __half22float2(uh[j]);
                ag = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, ag));
                au = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, au));
            }
        }
        ag = fp16_mk_warp_sum(ag); au = fp16_mk_warp_sum(au);
        if (lane == 0) {
            const float silu_g = ag / (1.0f + __expf(-ag));
            P.mid_buf[static_cast<int64_t>(e) * N_inter + row] = __float2half(silu_g * au);
        }
    }
    grid.sync();

    // 2. Fused Down-Proj + Router Weighted Sum + Residual Add
    for (int row = warp_global; row < H; row += total_warps) {
        float total = 0.0f;
        for (int e = 0; e < count; ++e) {
            const int slot = s_slots[e];
            const float w_route = s_rw[e];
            const __half* x_e = P.mid_buf + static_cast<int64_t>(e) * N_inter;
            const __half* d_row = cpool + static_cast<int64_t>(slot) * P.stride_fp16 + 2 * P.mat_fp16 + static_cast<int64_t>(row) * N_inter;
            float acc = 0.0f;
            for (int it = 0; it < iters_n; ++it) {
                const int off = (it << 8) + elem_off;
                const float4 xv = *reinterpret_cast<const float4*>(x_e + off);
                const float4 dv = ldcg_f4(d_row + off);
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
        total = fp16_mk_warp_sum(total);
        if (lane == 0) P.h_cur[row] = __float2half(__half2float(P.h_cur[row]) + total);
    }
    grid.sync();
}

__global__ void k_fp16_qwen3_moe_persistent_megakernel(FP16MKParams P) {
    cg::grid_group grid = cg::this_grid();
    const int bid = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int warp_global = bid * 8 + wid;
    const int total_warps = gridDim.x * 8;
    const int gtid = bid * 256 + tid, total_threads = gridDim.x * 256;

    // Phase 0: Embed Lookup
    for (int i = gtid; i < P.H; i += total_threads) {
        P.h_cur[i] = P.embed_w[static_cast<int64_t>(P.tok_id) * P.H + i];
    }
    grid.sync();

    const int qkv_rows = (P.N_Q + 2 * P.N_KV) * P.HD;
    const int q_dim = P.N_Q * P.HD;
    const int pos = P.pos;

    for (int l = 0; l < P.L; ++l) {
        // Phase 1: Input RMSNorm
        if (bid == 0) fp16_mk_rmsnorm_b0(P.h_cur, P.in_ln[l], P.h_norm, P.H, tid);
        grid.sync();

        // Phase 2: QKV GEMV
        {
            const __half* W = P.qkv_w[l];
            for (int row = warp_global; row < qkv_rows; row += total_warps) {
                float v = fp16_mk_gemv_row(P.h_norm, W + static_cast<int64_t>(row) * P.H, P.H, lane);
                if (lane == 0) P.qkv_buf[row] = __float2half(v);
            }
        }
        grid.sync();

        // Phase 3: QK-Norm + RoPE + KV Append
        if (bid < P.N_Q + 2 * P.N_KV) {
            constexpr int HD = 128, HALF = 64;
            if (bid < P.N_Q + P.N_KV) {
                const bool is_q = (bid < P.N_Q);
                const __half* src = P.qkv_buf + bid * HD;
                const __half* nw = is_q ? P.q_norm[l] : P.k_norm[l];
                __shared__ float s_w[2];
                float x0 = 0.0f, x1 = 0.0f;
                if (tid < 64) {
                    x0 = __half2float(src[tid]); x1 = __half2float(src[tid + HALF]);
                    float sq = fp16_mk_warp_sum(x0 * x0 + x1 * x1);
                    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
                }
                __syncthreads();
                if (tid < 64) {
                    float inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
                    float n0 = __half2float(__float2half(x0 * inv * __half2float(nw[tid])));
                    float n1 = __half2float(__float2half(x1 * inv * __half2float(nw[tid + HALF])));
                    float c = P.cos_tab[pos * HALF + tid], s = P.sin_tab[pos * HALF + tid];
                    __half* dst = is_q ? (P.q_buf + bid * HD) : (P.k_cache[l] + (static_cast<int64_t>(pos) * P.N_KV + (bid - P.N_Q)) * HD);
                    dst[tid] = __float2half(n0 * c - n1 * s);
                    dst[tid + HALF] = __float2half(n1 * c + n0 * s);
                }
            } else if (tid < 64) {
                const int vh = bid - P.N_Q - P.N_KV;
                const __half* src = P.qkv_buf + (P.N_Q + P.N_KV + vh) * HD;
                __half* dst = P.v_cache[l] + (static_cast<int64_t>(pos) * P.N_KV + vh) * HD;
                dst[tid] = src[tid]; dst[tid + HALF] = src[tid + HALF];
            }
        }
        grid.sync();

        // Phase 4: GQA Decode Attention
        if (bid < P.N_Q) {
            constexpr int HD = 128;
            const int kh = bid >> 3, seq_len = pos + 1;
            const float q_val = (tid < 128) ? __half2float(P.q_buf[bid * HD + tid]) : 0.0f;
            float m_max = -1e30f, l_sum = 0.0f, o_acc = 0.0f;
            __shared__ float s_dot[4], s_alpha, s_beta;
            const int64_t stride_t = static_cast<int64_t>(P.N_KV) * HD, kh_off = static_cast<int64_t>(kh) * HD;
            const __half* kc = P.k_cache[l], *vc = P.v_cache[l];
            for (int t = 0; t < seq_len; ++t) {
                const int64_t base = t * stride_t + kh_off;
                if (tid < 128) {
                    float prod = fp16_mk_warp_sum(q_val * __half2float(kc[base + tid]));
                    if (lane == 0) s_dot[wid] = prod;
                }
                __syncthreads();
                if (tid == 0) {
                    float sc = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * 0.08838834764831845f;
                    float nm = fmaxf(m_max, sc);
                    float a = (t == 0) ? 0.0f : __expf(m_max - nm);
                    float b = __expf(sc - nm);
                    s_alpha = a; s_beta = b;
                    l_sum = l_sum * a + b;
                    m_max = nm;
                }
                __syncthreads();
                if (tid < 128) o_acc = o_acc * s_alpha + s_beta * __half2float(vc[base + tid]);
            }
            __shared__ float s_inv_l;
            if (tid == 0) s_inv_l = 1.0f / l_sum;
            __syncthreads();
            if (tid < 128) P.attn_out[bid * HD + tid] = __float2half(o_acc * s_inv_l);
        }
        grid.sync();

        // Phase 5: O-Proj + Residual Add
        {
            const __half* W = P.o_w[l];
            for (int row = warp_global; row < P.H; row += total_warps) {
                float v = fp16_mk_gemv_row(P.attn_out, W + static_cast<int64_t>(row) * q_dim, q_dim, lane);
                if (lane == 0) P.h_cur[row] = __float2half(__half2float(P.h_cur[row]) + v);
            }
        }
        grid.sync();

        // Phase 6: Post-Attn RMSNorm
        if (bid == 0) fp16_mk_rmsnorm_b0(P.h_cur, P.post_ln[l], P.h_norm, P.H, tid);
        grid.sync();

        // Phase 7: Router GEMV + Softmax + Top-8 + Ring-Buffer Signal
        {
            const __half* W = P.gate_w[l];
            for (int row = warp_global; row < 128; row += total_warps) {
                float v = fp16_mk_gemv_row(P.h_norm, W + static_cast<int64_t>(row) * P.H, P.H, lane);
                if (lane == 0) P.router_logits[row] = __float2half(v);
            }
        }
        grid.sync();

        const int32_t seq_id = P.seq_base + l + 1;
        if (bid == 0) {
            __shared__ float vals[128];
            __shared__ int32_t idxs[128];
            if (tid < 128) { vals[tid] = __half2float(P.router_logits[tid]); idxs[tid] = tid; }
            __syncthreads();
            if (tid == 0) {
                float mx = vals[0];
                for (int i = 1; i < 128; ++i) mx = fmaxf(mx, vals[i]);
                float sum = 0.0f;
                for (int i = 0; i < 128; ++i) { vals[i] = expf(vals[i] - mx); sum += vals[i]; }
                float inv_s = 1.0f / sum;
                for (int i = 0; i < 128; ++i) vals[i] *= inv_s;
                float top_sum = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    int best = k;
                    for (int j = k + 1; j < 128; ++j) if (vals[j] > vals[best]) best = j;
                    float tv = vals[k]; vals[k] = vals[best]; vals[best] = tv;
                    int32_t ti = idxs[k]; idxs[k] = idxs[best]; idxs[best] = ti;
                    top_sum += vals[k];
                }
                float inv_top = 1.0f / top_sum;
                for (int k = 0; k < 8; ++k) { P.mb->sel[k] = idxs[k]; P.mb->rw[k] = vals[k] * inv_top; }
                __threadfence_system();
                P.mb->req_seq = seq_id;
                __threadfence_system();
                while (fp16_ld_acq_sys_s32(&P.mb->hits_ready) != seq_id) { asm volatile("nanosleep.u32 400;"); }
                // Single-thread PCIe read -> GPU L2 device broadcast (ZERO PCIe reads for blocks 1..155!)
                const int hc = P.mb->hits_count;
                const int mc = P.mb->misses_count;
                P.d_batch_i32[0] = hc;
                P.d_batch_i32[1] = mc;
                for (int k = 0; k < hc; ++k) { P.d_batch_i32[2 + k] = P.mb->hits_slots[k]; P.d_batch_rw[k] = P.mb->hits_rw[k]; }
                for (int k = 0; k < mc; ++k) { P.d_batch_i32[10 + k] = P.mb->misses_slots[k]; P.d_batch_rw[8 + k] = P.mb->misses_rw[k]; }
            }
        }
        grid.sync();

        // Phase 8: Dual-Stream Overlapped FP16 MoE (ALL 156 blocks read from GPU L2 d_batch!)
        const int hc_gpu = P.d_batch_i32[0];
        const int mc_gpu = P.d_batch_i32[1];
        if (P.k_hot == 0 && P.use_dual_stream) {
            if (bid == 0 && tid == 0) while (fp16_ld_acq_sys_s32(&P.mb->wave1_ready) != seq_id) { asm volatile("nanosleep.u32 1000;"); }
            grid.sync();
            fp16_mk_run_moe_subbatch(grid, P, l, hc_gpu, P.d_batch_i32 + 2, P.d_batch_rw, warp_global, total_warps, lane, tid);
            if (bid == 0 && tid == 0) while (fp16_ld_acq_sys_s32(&P.mb->misses_ready) != seq_id) { asm volatile("nanosleep.u32 1000;"); }
            grid.sync();
            fp16_mk_run_moe_subbatch(grid, P, l, mc_gpu, P.d_batch_i32 + 10, P.d_batch_rw + 8, warp_global, total_warps, lane, tid);
        } else {
            if (hc_gpu > 0) fp16_mk_run_moe_subbatch(grid, P, l, hc_gpu, P.d_batch_i32 + 2, P.d_batch_rw, warp_global, total_warps, lane, tid);
            if (mc_gpu > 0) {
                if (bid == 0 && tid == 0) while (fp16_ld_acq_sys_s32(&P.mb->misses_ready) != seq_id) { asm volatile("nanosleep.u32 1000;"); }
                grid.sync();
                fp16_mk_run_moe_subbatch(grid, P, l, mc_gpu, P.d_batch_i32 + 10, P.d_batch_rw + 8, warp_global, total_warps, lane, tid);
            }
        }
    }

    // Phase 9: Final RMSNorm + LM-Head + Fused Argmax
    if (bid == 0) fp16_mk_rmsnorm_b0(P.h_cur, P.final_norm, P.h_norm, P.H, tid);
    grid.sync();
    {
        const __half* W = P.lm_head_w;
        float lbv = -1e30f; int32_t lbi = 0;
        for (int row = warp_global; row < P.V; row += total_warps) {
            float v = fp16_mk_gemv_row(P.h_norm, W + static_cast<int64_t>(row) * P.H, P.H, lane);
            if (lane == 0) {
                if (P.write_logits) P.logits_buf[row] = __float2half(v);
                if (v > lbv) { lbv = v; lbi = row; }
            }
        }
        __shared__ float s_bv[8]; __shared__ int32_t s_bi[8];
        if (lane == 0) { s_bv[wid] = lbv; s_bi[wid] = lbi; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_bv[0]; int32_t bi = s_bi[0];
            for (int w = 1; w < 8; ++w) if (s_bv[w] > bv) { bv = s_bv[w]; bi = s_bi[w]; }
            P.blk_max[bid] = bv; P.blk_idx[bid] = bi;
        }
    }
    grid.sync();
    if (bid == 0 && tid == 0) {
        float bv = P.blk_max[0]; int32_t bi = P.blk_idx[0];
        for (int b = 1; b < gridDim.x; ++b) if (P.blk_max[b] > bv) { bv = P.blk_max[b]; bi = P.blk_idx[b]; }
        P.mb->next_tok_out = bi;
        __threadfence_system();
    }
}

struct FP16MKLRU {
    int capacity = 0, size = 0;
    int32_t exp_to_slot[128], slot_to_exp[128];
    uint64_t slot_stamp[128], clock = 0;
    void reset(int cap) {
        capacity = cap; size = 0; clock = 0;
        for (int i = 0; i < 128; ++i) { exp_to_slot[i] = -1; slot_to_exp[i] = -1; slot_stamp[i] = 0; }
    }
    int lookup_touch(int e) { int s = exp_to_slot[e]; if (s >= 0) slot_stamp[s] = ++clock; return s; }
    int alloc_or_evict(int e, const int32_t* act) {
        int s = -1;
        if (size < capacity) s = size++;
        else {
            uint64_t ms = UINT64_MAX;
            for (int c = 0; c < capacity; ++c) {
                int oe = slot_to_exp[c]; bool p = false;
                for (int k = 0; k < 8; ++k) if (act[k] == oe) { p = true; break; }
                if (!p && slot_stamp[c] < ms) { ms = slot_stamp[c]; s = c; }
            }
            if (slot_to_exp[s] >= 0) exp_to_slot[slot_to_exp[s]] = -1;
        }
        exp_to_slot[e] = s; slot_to_exp[s] = e; slot_stamp[s] = ++clock;
        return s;
    }
};

}  // namespace

class Qwen3MoEFP16MegakernelCtrl {
public:
    int L = 48, H = 2048, N_Q = 32, N_KV = 4, HD = 128, N_INTER = 768, V = 151936, MAX_SEQ = 512;
    int grid_blocks = 78;
    int32_t global_seq = 0;
    std::vector<torch::Tensor> hold_tensors;
    torch::Tensor t_logits_ref;
    std::vector<const __half*> h_fp16_l3;
    std::vector<__half*> h_cache_ptrs;
    __half** d_cache_tbl = nullptr;
    FP16MKParams base_P{};
    FP16MKMailbox *h_mb = nullptr, *d_mb = nullptr;
    int32_t* h_flag_pin = nullptr;
    cudaStream_t compute_stream = nullptr, copy_stream = nullptr;
    cudaEvent_t ev_wave1 = nullptr, ev_misses = nullptr;
    std::vector<FP16MKLRU> lrus;
    int k_hot = 0; bool use_dual_stream = true;
    int64_t stat_hits = 0, stat_misses = 0, stat_dma_bytes = 0;
    bool counting = false;
    std::vector<void*> alloc_ptrs;

    template <typename T>
    T* upload_ptr_array(const std::vector<T>& v) {
        T* d = nullptr; cudaMalloc(&d, v.size() * sizeof(T));
        cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
        alloc_ptrs.push_back(d); return d;
    }

    Qwen3MoEFP16MegakernelCtrl(
        torch::Tensor embed_w, torch::Tensor final_norm, torch::Tensor lm_head_w,
        torch::Tensor cos_tab, torch::Tensor sin_tab,
        std::vector<torch::Tensor> in_ln, std::vector<torch::Tensor> qkv_w,
        std::vector<torch::Tensor> q_norm, std::vector<torch::Tensor> k_norm,
        std::vector<torch::Tensor> o_w, std::vector<torch::Tensor> post_ln,
        std::vector<torch::Tensor> gate_w, std::vector<torch::Tensor> k_cache,
        std::vector<torch::Tensor> v_cache, int max_seq
    ) : MAX_SEQ(max_seq) {
        L = static_cast<int>(in_ln.size()); H = static_cast<int>(embed_w.size(1)); V = static_cast<int>(lm_head_w.size(0));
        base_P.L = L; base_P.H = H; base_P.N_Q = N_Q; base_P.N_KV = N_KV; base_P.HD = HD; base_P.N_INTER = N_INTER; base_P.V = V;
        base_P.mat_fp16 = static_cast<int64_t>(N_INTER) * H;
        base_P.stride_fp16 = 3 * base_P.mat_fp16;
        base_P.embed_w = reinterpret_cast<const __half*>(embed_w.data_ptr<at::Half>());
        base_P.final_norm = reinterpret_cast<const __half*>(final_norm.data_ptr<at::Half>());
        base_P.lm_head_w = reinterpret_cast<const __half*>(lm_head_w.data_ptr<at::Half>());
        base_P.cos_tab = cos_tab.data_ptr<float>(); base_P.sin_tab = sin_tab.data_ptr<float>();
        hold_tensors.insert(hold_tensors.end(), {embed_w, final_norm, lm_head_w, cos_tab, sin_tab});

        std::vector<const __half*> vi(L), vqkv(L), vqn(L), vkn(L), vo(L), vp(L), vg(L);
        std::vector<__half*> vkc(L), vvc(L);
        for (int l = 0; l < L; ++l) {
            vi[l] = reinterpret_cast<const __half*>(in_ln[l].data_ptr<at::Half>());
            vqkv[l] = reinterpret_cast<const __half*>(qkv_w[l].data_ptr<at::Half>());
            vqn[l] = reinterpret_cast<const __half*>(q_norm[l].data_ptr<at::Half>());
            vkn[l] = reinterpret_cast<const __half*>(k_norm[l].data_ptr<at::Half>());
            vo[l] = reinterpret_cast<const __half*>(o_w[l].data_ptr<at::Half>());
            vp[l] = reinterpret_cast<const __half*>(post_ln[l].data_ptr<at::Half>());
            vg[l] = reinterpret_cast<const __half*>(gate_w[l].data_ptr<at::Half>());
            vkc[l] = reinterpret_cast<__half*>(k_cache[l].data_ptr<at::Half>());
            vvc[l] = reinterpret_cast<__half*>(v_cache[l].data_ptr<at::Half>());
            hold_tensors.insert(hold_tensors.end(), {in_ln[l], qkv_w[l], q_norm[l], k_norm[l], o_w[l], post_ln[l], gate_w[l], k_cache[l], v_cache[l]});
        }
        base_P.in_ln = upload_ptr_array(vi); base_P.qkv_w = upload_ptr_array(vqkv);
        base_P.q_norm = upload_ptr_array(vqn); base_P.k_norm = upload_ptr_array(vkn);
        base_P.o_w = upload_ptr_array(vo); base_P.post_ln = upload_ptr_array(vp);
        base_P.gate_w = upload_ptr_array(vg); base_P.k_cache = upload_ptr_array(vkc); base_P.v_cache = upload_ptr_array(vvc);
        cudaMalloc(&d_cache_tbl, L * sizeof(__half*)); alloc_ptrs.push_back(d_cache_tbl);
        base_P.cache_fp16 = d_cache_tbl;

        int dev_id = 0, sm_count = 0, max_blks_sm = 0;
        cudaGetDevice(&dev_id); cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks_sm, k_fp16_qwen3_moe_persistent_megakernel, 256, 0);
        grid_blocks = sm_count * std::min(max_blks_sm, 2);
        if (grid_blocks < 40) grid_blocks = sm_count;

        auto of16 = torch::TensorOptions().dtype(torch::kFloat16).device(embed_w.device());
        auto of32 = torch::TensorOptions().dtype(torch::kFloat32).device(embed_w.device());
        auto oi32 = torch::TensorOptions().dtype(torch::kInt32).device(embed_w.device());
        auto t_hc = torch::empty({H}, of16), t_hn = torch::empty({H}, of16);
        auto t_qkv = torch::empty({(N_Q + 2 * N_KV) * HD}, of16), t_q = torch::empty({N_Q * HD}, of16);
        auto t_at = torch::empty({N_Q * HD}, of16), t_rl = torch::empty({128}, of16);
        auto t_md = torch::empty({FP16_MK_TOP_K, N_INTER}, of16), t_lg = torch::empty({V}, of16);
        auto t_bm = torch::empty({grid_blocks}, of32), t_bi = torch::empty({grid_blocks}, oi32);
        auto t_w1 = torch::zeros({1}, oi32), t_mr = torch::zeros({1}, oi32);
        auto t_bi32 = torch::zeros({18}, oi32), t_brw = torch::zeros({16}, of32);
        base_P.h_cur = reinterpret_cast<__half*>(t_hc.data_ptr<at::Half>());
        base_P.h_norm = reinterpret_cast<__half*>(t_hn.data_ptr<at::Half>());
        base_P.qkv_buf = reinterpret_cast<__half*>(t_qkv.data_ptr<at::Half>());
        base_P.q_buf = reinterpret_cast<__half*>(t_q.data_ptr<at::Half>());
        base_P.attn_out = reinterpret_cast<__half*>(t_at.data_ptr<at::Half>());
        base_P.router_logits = reinterpret_cast<__half*>(t_rl.data_ptr<at::Half>());
        base_P.mid_buf = reinterpret_cast<__half*>(t_md.data_ptr<at::Half>());
        base_P.logits_buf = reinterpret_cast<__half*>(t_lg.data_ptr<at::Half>());
        base_P.blk_max = t_bm.data_ptr<float>(); base_P.blk_idx = t_bi.data_ptr<int32_t>();
        base_P.d_wave1_ready = t_w1.data_ptr<int32_t>(); base_P.d_misses_ready = t_mr.data_ptr<int32_t>();
        base_P.d_batch_i32 = t_bi32.data_ptr<int32_t>(); base_P.d_batch_rw = t_brw.data_ptr<float>();
        hold_tensors.insert(hold_tensors.end(), {t_hc, t_hn, t_qkv, t_q, t_at, t_rl, t_md, t_lg, t_bm, t_bi, t_w1, t_mr, t_bi32, t_brw});
        t_logits_ref = t_lg;

        cudaHostAlloc(&h_mb, sizeof(FP16MKMailbox), cudaHostAllocMapped | cudaHostAllocPortable);
        std::memset(h_mb, 0, sizeof(FP16MKMailbox));
        cudaHostGetDevicePointer(&d_mb, h_mb, 0); base_P.mb = d_mb;
        cudaHostAlloc(&h_flag_pin, 2 * FP16_MK_LAYERS_MAX * sizeof(int32_t), cudaHostAllocDefault);
        cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&copy_stream,    cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&ev_wave1,  cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_misses, cudaEventDisableTiming);
        lrus.resize(L);
    }

    ~Qwen3MoEFP16MegakernelCtrl() {
        for (void* p : alloc_ptrs) cudaFree(p);
        if (ev_wave1) cudaEventDestroy(ev_wave1);
        if (ev_misses) cudaEventDestroy(ev_misses);
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (h_mb) cudaFreeHost(h_mb);
        if (h_flag_pin) cudaFreeHost(h_flag_pin);
    }

    int get_grid_blocks() const { return grid_blocks; }

    void bind_fp16_experts(std::vector<torch::Tensor> host_l3, std::vector<torch::Tensor> gpu_caches, int _k_hot, bool _dual) {
        k_hot = _k_hot; use_dual_stream = _dual;
        base_P.k_hot = k_hot; base_P.use_dual_stream = use_dual_stream;
        h_fp16_l3.resize(L * 128);
        for (int i = 0; i < L * 128; ++i) h_fp16_l3[i] = reinterpret_cast<const __half*>(host_l3[i].data_ptr<at::Half>());
        h_cache_ptrs.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& t = (gpu_caches.size() == 1) ? gpu_caches[0] : gpu_caches[l];
            h_cache_ptrs[l] = reinterpret_cast<__half*>(t.data_ptr<at::Half>());
        }
        cudaMemcpy(d_cache_tbl, h_cache_ptrs.data(), L * sizeof(__half*), cudaMemcpyHostToDevice);
        for (int l = 0; l < L; ++l) lrus[l].reset(k_hot);
        reset_stats();
    }

    void reset_stats() { stat_hits = 0; stat_misses = 0; stat_dma_bytes = 0; }
    void set_counting(bool c) { counting = c; }

    int32_t decode_one_token(int32_t tok_id, int32_t pos, bool write_logits = false) {
        FP16MKParams P = base_P;
        P.tok_id = tok_id; P.pos = pos; P.seq_base = global_seq; P.write_logits = write_logits;
        global_seq += L;
        void* args[] = { &P };
        cudaError_t err = cudaLaunchCooperativeKernel((void*)k_fp16_qwen3_moe_persistent_megakernel, dim3(grid_blocks), dim3(256), args, 0, compute_stream);
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));

        const int64_t bytes = base_P.stride_fp16 * sizeof(__half);
        for (int l = 0; l < L; ++l) {
            const int32_t seq_id = P.seq_base + l + 1;
            while (__atomic_load_n(&h_mb->req_seq, __ATOMIC_ACQUIRE) != seq_id) {}
            int32_t sel_local[8]; float rw_local[8];
            for (int r = 0; r < 8; ++r) { sel_local[r] = h_mb->sel[r]; rw_local[r] = h_mb->rw[r]; }
            const int base_idx = l * 128;

            if (k_hot == 0) {
                int hc = 0, mc = 0;
                for (int r = 0; r < 8; ++r) {
                    cudaMemcpyAsync(h_cache_ptrs[l] + static_cast<int64_t>(r) * base_P.stride_fp16,
                                    h_fp16_l3[base_idx + sel_local[r]], bytes, cudaMemcpyHostToDevice, copy_stream);
                    if (counting) { stat_misses++; stat_dma_bytes += bytes; }
                    if (use_dual_stream && r < 4) {
                        h_mb->hits_slots[hc] = r; h_mb->hits_rw[hc] = rw_local[r]; hc++;
                        if (r == 3) cudaEventRecord(ev_wave1, copy_stream);
                    } else {
                        h_mb->misses_slots[mc] = r; h_mb->misses_rw[mc] = rw_local[r]; mc++;
                    }
                }
                cudaEventRecord(ev_misses, copy_stream);
                h_mb->hits_count = hc; h_mb->misses_count = mc;
                __atomic_store_n(&h_mb->hits_ready, seq_id, __ATOMIC_RELEASE);
                if (use_dual_stream) {
                    while (cudaEventQuery(ev_wave1) == cudaErrorNotReady) {}
                    __atomic_store_n(&h_mb->wave1_ready, seq_id, __ATOMIC_RELEASE);
                }
                while (cudaEventQuery(ev_misses) == cudaErrorNotReady) {}
                __atomic_store_n(&h_mb->misses_ready, seq_id, __ATOMIC_RELEASE);
            } else {
                FP16MKLRU& lru = lrus[l];
                int hc = 0, mc = 0;
                for (int r = 0; r < 8; ++r) {
                    int eidx = sel_local[r], slot = lru.lookup_touch(eidx);
                    if (slot >= 0) {
                        if (counting) stat_hits++;
                        h_mb->hits_slots[hc] = slot; h_mb->hits_rw[hc] = rw_local[r]; hc++;
                    } else {
                        if (counting) { stat_misses++; stat_dma_bytes += bytes; }
                        slot = lru.alloc_or_evict(eidx, sel_local);
                        cudaMemcpyAsync(h_cache_ptrs[l] + static_cast<int64_t>(slot) * base_P.stride_fp16,
                                        h_fp16_l3[base_idx + eidx], bytes, cudaMemcpyHostToDevice, copy_stream);
                        h_mb->misses_slots[mc] = slot; h_mb->misses_rw[mc] = rw_local[r]; mc++;
                    }
                }
                if (mc > 0) cudaEventRecord(ev_misses, copy_stream);
                h_mb->hits_count = hc; h_mb->misses_count = mc;
                __atomic_store_n(&h_mb->hits_ready, seq_id, __ATOMIC_RELEASE);
                if (mc > 0) {
                    while (cudaEventQuery(ev_misses) == cudaErrorNotReady) {}
                    __atomic_store_n(&h_mb->misses_ready, seq_id, __ATOMIC_RELEASE);
                }
            }
        }
        cudaStreamSynchronize(compute_stream);
        return h_mb->next_tok_out;
    }

    std::vector<int32_t> decode_loop(int32_t first_tok, int32_t start_pos, int n_steps) {
        std::vector<int32_t> out; out.reserve(n_steps);
        int32_t cur = first_tok;
        for (int s = 0; s < n_steps; ++s) { cur = decode_one_token(cur, start_pos + s, false); out.push_back(cur); }
        return out;
    }

    torch::Tensor get_last_logits() { return t_logits_ref; }
    std::tuple<int64_t, int64_t, int64_t> get_stats() const { return {stat_hits, stat_misses, stat_dma_bytes}; }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Qwen3MoEFP16MegakernelCtrl>(m, "Qwen3MoEFP16MegakernelCtrl")
        .def(py::init<
            torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>,
            std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>, int
        >())
        .def("get_grid_blocks", &Qwen3MoEFP16MegakernelCtrl::get_grid_blocks)
        .def("bind_fp16_experts", &Qwen3MoEFP16MegakernelCtrl::bind_fp16_experts)
        .def("reset_stats", &Qwen3MoEFP16MegakernelCtrl::reset_stats)
        .def("set_counting", &Qwen3MoEFP16MegakernelCtrl::set_counting)
        .def("decode_one_token", &Qwen3MoEFP16MegakernelCtrl::decode_one_token)
        .def("decode_loop", &Qwen3MoEFP16MegakernelCtrl::decode_loop)
        .def("get_last_logits", &Qwen3MoEFP16MegakernelCtrl::get_last_logits)
        .def("get_stats", &Qwen3MoEFP16MegakernelCtrl::get_stats);
}
