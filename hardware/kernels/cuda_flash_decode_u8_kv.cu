// [AllINT4 Kit v4.0 Step 4] Fused CUDA __dp4a Flash-Attention Reading Physical uint8 Blk32 KV Directly!
//   - Zero BF16/FP32 KV materialization! Unpacks 4-bit nibbles & 1-byte E5M3 scales directly in registers/SMEM.
//   - Every QK^T (Bulk + RoPE 2-slice) and PV (2-slice P x 4-bit V) executes on hardware PTX __dp4a!
//   - Streaming Online Softmax (O(1) SMEM, supports arbitrary L = 1 .. 65,536+ with zero OOM!).
//   - Handles BOTH single-token Decode (Tq == 1, Split-KV optional) AND multi-token Causal Prefill (Tq > 1)!
//   - ZERO FP64!
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <mutex>
#include <unordered_map>

__device__ __forceinline__ float decode_e5m3_u8_dev(uint8_t u8) {
    if (u8 == 0u) return 0.0f;
    int exp = ((int)(u8 >> 3)) - 15;
    float mant = 1.0f + (float)(u8 & 0x07u) * 0.125f;
    return ldexpf(mant, exp);
}

__device__ __forceinline__ float quant_e5m3_ceil_dev(float s_raw) {
    if (isnan(s_raw)) return 3.4332275390625e-5f;
    float sf = fminf(fmaxf(s_raw, 3.4332275390625e-5f), 122880.0f);
    int e = 0;
    float m = frexpf(sf, &e);
    float mant = ceilf((m * 2.0f - 1.0f) * 8.0f);
    if (mant >= 8.0f) { mant = 0.0f; } else { e -= 1; }
    return ldexpf(1.0f + mant * 0.125f, e);
}

// R8-P1-17: Pre-clamp finite domain BEFORE float-to-int cast (eliminates out-of-range UB on 2^100 inputs!).
__device__ __forceinline__ int32_t clamp_i4(float v) {
    if (!isfinite(v)) return (v > 0.0f) ? 7 : ((v < 0.0f) ? -7 : 0);
    float vc = fminf(7.0f, fmaxf(-7.0f, v));
    return (int32_t)rintf(vc);
}

// R8-P1-15, R9-P1-15 & R9-P1-16: Pure-FP32 6-Limb Shewchuk Non-Overlapping Expansion (144+ bits significand,
// arbitrary multi-scale exponent span, ZERO FP64!) + dynamic power-of-2 exponent scaling o_exp.
// Survives [2^34..2^120, 1, 0, -2^34..-2^120] & multi-scale cancellations across ALL permutations and Split-K,
// AND prevents overflow/NaN on V = +-FLT_MAX and +-2^125!
__device__ __forceinline__ void two_sum_f32(float a, float b, float& s, float& e) {
    s = a + b;
    float v = s - a;
    e = (a - (s - v)) + (b - v);
}

__device__ __forceinline__ void two_prod_f32(float a, float b, float& p, float& e) {
    p = a * b;
    e = fmaf(a, b, -p);
}

__device__ __forceinline__ void df_add_f32(
    float a_hi, float a_lo, float b_hi, float b_lo, float& r_hi, float& r_lo
) {
    float s1, s2, t1, t2;
    two_sum_f32(a_hi, b_hi, s1, s2);
    two_sum_f32(a_lo, b_lo, t1, t2);
    float v_hi, v_lo;
    two_sum_f32(s1, s2 + t1, v_hi, v_lo);
    two_sum_f32(v_hi, t2 + v_lo, r_hi, r_lo);
}

__device__ __forceinline__ void df_mul_f32(
    float a_hi, float a_lo, float b, float& r_hi, float& r_lo
) {
    float p_hi, p_lo;
    two_prod_f32(a_hi, b, p_hi, p_lo);
    p_lo = fmaf(a_lo, b, p_lo);
    two_sum_f32(p_hi, p_lo, r_hi, r_lo);
}

__device__ __forceinline__ float df_div_to_f32(
    float a_hi, float a_lo, float b_hi, float b_lo
) {
    float q1 = __fdiv_rn(a_hi, b_hi);
    float p_hi, p_lo;
    df_mul_f32(b_hi, b_lo, q1, p_hi, p_lo);
    float rem_hi, rem_lo;
    df_add_f32(a_hi, a_lo, -p_hi, -p_lo, rem_hi, rem_lo);
    float q2 = __fdiv_rn(rem_hi, b_hi);
    return q1 + q2;
}

__device__ __forceinline__ void exp6_compress_f32(float e[6]) {
    float q = e[5];
    #pragma unroll
    for (int i = 4; i >= 0; --i) {
        float s, err;
        two_sum_f32(e[i], q, s, err);
        e[i + 1] = err;
        q = s;
    }
    e[0] = q;
    float tmp[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int k = 0;
    float cur = e[0];
    #pragma unroll
    for (int i = 1; i < 6; ++i) {
        float s, err;
        two_sum_f32(cur, e[i], s, err);
        if (err != 0.0f) {
            tmp[k++] = s;
            cur = err;
        } else {
            cur = s;
        }
    }
    if (cur != 0.0f && k < 6) tmp[k++] = cur;
    #pragma unroll
    for (int i = 0; i < 6; ++i) e[i] = tmp[i];
}

__device__ __forceinline__ float exp6_add_scalar_f32(float e[6], float x) {
    if (x == 0.0f) return 0.0f;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        float s, err;
        two_sum_f32(e[i], x, s, err);
        e[i] = s;
        x = err;
    }
    exp6_compress_f32(e);
    return x;
}

__device__ __forceinline__ void exp6_scale_f32(float e[6], float alpha) {
    if (alpha == 1.0f) return;
    if (alpha == 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = 0.0f;
        return;
    }
    float out[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (e[i] != 0.0f) {
            float p, err;
            two_prod_f32(e[i], alpha, p, err);
            exp6_add_scalar_f32(out, p);
            if (err != 0.0f) exp6_add_scalar_f32(out, err);
        }
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) e[i] = out[i];
}

__device__ __forceinline__ float safe_ldexpf_d(float x, int exp) {
    if (x == 0.0f || exp == 0) return x;
    if (exp > 100 || exp < -100) {
        int e1 = exp / 2;
        int e2 = exp - e1;
        return ldexpf(ldexpf(x, e1), e2);
    }
    return ldexpf(x, exp);
}

// R10-P1-09: 2-Band Independent-Exponent Pure-FP32 Shewchuk Accumulator (ZERO FP64!).
// Value = (sum_{i=0..5} hi[i]) * 2^(hi_exp) + (sum_{i=0..5} lo[i]) * 2^(lo_exp).
// Survives arbitrary extreme-span cancellations such as [2^120, 1, -2^120] with weights
// [32, 32*2^-100, 32] across ALL permutations and Split-K with ZERO subnormal underflow!
struct Exp2BandF32 {
    float hi[6];
    int   hi_exp;
    float lo[6];
    int   lo_exp;
};

__device__ __forceinline__ void exp2band_zero(Exp2BandF32& acc) {
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        acc.hi[i] = 0.0f;
        acc.lo[i] = 0.0f;
    }
    acc.hi_exp = 0;
    acc.lo_exp = 0;
}

__device__ __forceinline__ void exp6_recenter_f32(float e[6], int& exp) {
    if (e[0] == 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = 0.0f;
        exp = 0;
        return;
    }
    int e0 = 0;
    frexpf(fabsf(e[0]), &e0);
    if (e0 < 32 || e0 > 64) {
        int shift = 48 - e0;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            if (e[i] != 0.0f) e[i] = safe_ldexpf_d(e[i], shift);
        }
        exp -= shift;
    }
}

__device__ __forceinline__ void exp6_scale_band_f32(float e[6], int& exp, float alpha) {
    if (e[0] == 0.0f || alpha == 1.0f) return;
    if (alpha == 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = 0.0f;
        exp = 0;
        return;
    }
    int ea = 0;
    float ma = frexpf(alpha, &ea);
    exp6_scale_f32(e, ma);
    exp += ea;
    exp6_recenter_f32(e, exp);
}

__device__ __forceinline__ void exp6_merge_into_lo_f32(
    float lo[6], int& lo_exp, const float v_in[6], int v_exp_in
) {
    if (v_in[0] == 0.0f) return;
    float v[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) v[i] = v_in[i];
    int v_exp = v_exp_in;
    exp6_recenter_f32(v, v_exp);
    if (lo[0] == 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) lo[i] = v[i];
        lo_exp = v_exp;
        return;
    }
    int diff = v_exp - lo_exp;
    if (diff > 100) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) lo[i] = v[i];
        lo_exp = v_exp;
        return;
    }
    if (diff < -100) {
        return;
    }
    int new_exp = (lo_exp > v_exp) ? lo_exp : v_exp;
    if (new_exp > lo_exp) {
        int dl = lo_exp - new_exp;
        #pragma unroll
        for (int i = 0; i < 6; ++i) lo[i] = safe_ldexpf_d(lo[i], dl);
        lo_exp = new_exp;
    }
    int dv = v_exp - new_exp;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (v[i] != 0.0f) {
            float x = (dv == 0) ? v[i] : safe_ldexpf_d(v[i], dv);
            exp6_add_scalar_f32(lo, x);
        }
    }
    exp6_recenter_f32(lo, lo_exp);
}

__device__ __forceinline__ void exp2band_spill_scalar_f32(
    float lo[6], int& lo_exp, float x, int x_exp
) {
    if (x == 0.0f) return;
    float v[6] = {x, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    exp6_merge_into_lo_f32(lo, lo_exp, v, x_exp);
}

__device__ __forceinline__ void exp2band_add_band_f32(
    Exp2BandF32& acc, const float v_in[6], int v_exp_in
) {
    if (v_in[0] == 0.0f) return;
    float v[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) v[i] = v_in[i];
    int v_exp = v_exp_in;
    exp6_recenter_f32(v, v_exp);

    if (acc.hi[0] == 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) acc.hi[i] = v[i];
        acc.hi_exp = v_exp;
        if (acc.lo[0] != 0.0f && acc.lo_exp > acc.hi_exp) {
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                float tmp = acc.hi[i];
                acc.hi[i] = acc.lo[i];
                acc.lo[i] = tmp;
            }
            int te = acc.hi_exp;
            acc.hi_exp = acc.lo_exp;
            acc.lo_exp = te;
        }
        return;
    }

    int diff = v_exp - acc.hi_exp;
    if (diff > 100) {
        // Incoming term is >100 bits above hi: spill hi into lo BEFORE promoting hi!
        exp6_merge_into_lo_f32(acc.lo, acc.lo_exp, acc.hi, acc.hi_exp);
        #pragma unroll
        for (int i = 0; i < 6; ++i) acc.hi[i] = v[i];
        acc.hi_exp = v_exp;
        return;
    }
    if (diff < -100) {
        // Incoming term is >100 bits below hi: accumulate in lo at its own exponent band!
        exp6_merge_into_lo_f32(acc.lo, acc.lo_exp, v, v_exp);
        return;
    }

    int new_exp = (acc.hi_exp > v_exp) ? acc.hi_exp : v_exp;
    if (new_exp > acc.hi_exp) {
        int dh = acc.hi_exp - new_exp;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            if (acc.hi[i] != 0.0f) {
                int ei = 0;
                frexpf(fabsf(acc.hi[i]), &ei);
                if (ei + dh < -96) {
                    exp2band_spill_scalar_f32(acc.lo, acc.lo_exp, acc.hi[i], acc.hi_exp);
                    acc.hi[i] = 0.0f;
                } else {
                    acc.hi[i] = safe_ldexpf_d(acc.hi[i], dh);
                }
            }
        }
        exp6_compress_f32(acc.hi);
        acc.hi_exp = new_exp;
    }
    int dv = v_exp - new_exp;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (v[i] != 0.0f) {
            int ei = 0;
            frexpf(fabsf(v[i]), &ei);
            if (dv < 0 && (ei + dv < -96)) {
                exp2band_spill_scalar_f32(acc.lo, acc.lo_exp, v[i], v_exp);
            } else {
                float x = (dv == 0) ? v[i] : safe_ldexpf_d(v[i], dv);
                float drop = exp6_add_scalar_f32(acc.hi, x);
                if (drop != 0.0f) {
                    exp2band_spill_scalar_f32(acc.lo, acc.lo_exp, drop, acc.hi_exp);
                }
            }
        }
    }
    exp6_recenter_f32(acc.hi, acc.hi_exp);
    if (acc.hi[0] == 0.0f && acc.lo[0] != 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            acc.hi[i] = acc.lo[i];
            acc.lo[i] = 0.0f;
        }
        acc.hi_exp = acc.lo_exp;
        acc.lo_exp = 0;
    }
}

__device__ __forceinline__ float exp2band_finalize_f32(
    const Exp2BandF32& acc, float l_hi, float l_lo
) {
    if (!(l_hi > 0.0f)) return 0.0f;
    if (acc.hi[0] == 0.0f && acc.lo[0] == 0.0f) return 0.0f;
    float num[6];
    int nexp = 0;
    if (acc.hi[0] == 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) num[i] = acc.lo[i];
        nexp = acc.lo_exp;
    } else {
        #pragma unroll
        for (int i = 0; i < 6; ++i) num[i] = acc.hi[i];
        nexp = acc.hi_exp;
        if (acc.lo[0] != 0.0f) {
            int d = acc.lo_exp - nexp;
            if (d >= -120 && d <= 0) {
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    if (acc.lo[i] != 0.0f) {
                        exp6_add_scalar_f32(num, safe_ldexpf_d(acc.lo[i], d));
                    }
                }
            } else if (d > 0 && d <= 120) {
                float tmp[6];
                #pragma unroll
                for (int i = 0; i < 6; ++i) tmp[i] = acc.lo[i];
                int te = acc.lo_exp;
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    if (num[i] != 0.0f) {
                        exp6_add_scalar_f32(tmp, safe_ldexpf_d(num[i], -d));
                    }
                }
                #pragma unroll
                for (int i = 0; i < 6; ++i) num[i] = tmp[i];
                nexp = te;
            } else if (d > 120) {
                #pragma unroll
                for (int i = 0; i < 6; ++i) num[i] = acc.lo[i];
                nexp = acc.lo_exp;
            }
        }
    }
    exp6_recenter_f32(num, nexp);
    if (num[0] == 0.0f) return 0.0f;
    int el = 0;
    frexpf(l_hi, &el);
    float lm_hi = safe_ldexpf_d(l_hi, -el);
    float lm_lo = safe_ldexpf_d(l_lo, -el);
    float q = df_div_to_f32(num[0], num[1], lm_hi, lm_lo);
    float res = safe_ldexpf_d(q, nexp - el);
    if (isfinite(q) && isinf(res)) res = copysignf(3.402823466e+38f, res);
    return res;
}

__device__ __forceinline__ void compute_scale_shift_f32(
    float attn_scale, float& eff_scale, int& scale_shift
) {
    if (isfinite(attn_scale) && fabsf(attn_scale) > 1.8446744073709552e19f) {
        int e_s = 0;
        frexpf(fabsf(attn_scale), &e_s);
        scale_shift = e_s;
        eff_scale = ldexpf(attn_scale, -scale_shift);
    } else {
        scale_shift = 0;
        eff_scale = attn_scale;
    }
}

__device__ __forceinline__ float reconstruct_pv_blk_f32(
    float pv_int_sc, int pvs_exp, float vb_sc, int pz_exp
) {
    int g_shift = ((-pvs_exp >= 100) || (-pz_exp >= 100)) ? 16 : 0;
    float pv_int_s = safe_ldexpf_d(pv_int_sc, -pvs_exp - g_shift);
    float pv_bias_s = safe_ldexpf_d(vb_sc, -pz_exp - g_shift);
    float sum_s = pv_int_s + pv_bias_s;
    float res = (g_shift == 0) ? sum_s : safe_ldexpf_d(sum_s, g_shift);
    if (isfinite(sum_s) && !isfinite(res)) {
        res = copysignf(3.402823466e+38f, sum_s);
    }
    return res;
}

__device__ __forceinline__ void df_convex_merge(
    Exp2BandF32& acc,
    float alpha, float blk_val, float l_blk_hi, float l_blk_lo
) {
    exp6_scale_band_f32(acc.hi, acc.hi_exp, alpha);
    exp6_scale_band_f32(acc.lo, acc.lo_exp, alpha);
    if (blk_val == 0.0f || !(l_blk_hi > 0.0f)) return;
    int eb = 0, el = 0;
    float mb = frexpf(blk_val, &eb);
    frexpf(l_blk_hi, &el);
    float lm_hi = safe_ldexpf_d(l_blk_hi, -el);
    float lm_lo = safe_ldexpf_d(l_blk_lo, -el);
    float t_hi, t_lo;
    df_mul_f32(lm_hi, lm_lo, mb, t_hi, t_lo);
    float term[6] = {
        ldexpf(t_hi, 48),
        ldexpf(t_lo, 48),
        0.0f, 0.0f, 0.0f, 0.0f
    };
    int term_exp = eb + el - 48;
    exp2band_add_band_f32(acc, term, term_exp);
}

__device__ __forceinline__ void df_add_weighted(
    Exp2BandF32& acc, const Exp2BandF32& part, float w
) {
    if (w == 0.0f) return;
    if (part.hi[0] != 0.0f) {
        float h[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) h[i] = part.hi[i];
        int he = part.hi_exp;
        exp6_scale_band_f32(h, he, w);
        exp2band_add_band_f32(acc, h, he);
    }
    if (part.lo[0] != 0.0f) {
        float l[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) l[i] = part.lo[i];
        int le = part.lo_exp;
        exp6_scale_band_f32(l, le, w);
        exp2band_add_band_f32(acc, l, le);
    }
}

__device__ __forceinline__ int pow2_comp_exp(float amax_v) {
    if (!(amax_v > 0.0f) || !isfinite(amax_v)) return 0;
    int fe = 0;
    frexpf(amax_v, &fe);
    int e = -(fe - 1);
    if (e < -128) e = -128;
    if (e > 149) e = 149;
    return e;
}

__device__ __forceinline__ int32_t pack4_s8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

// Each block handles ONE query (b, hq, qi), 32 threads (1 warp) = 32 KV tokens per Blk32 block!
//   - D <= 128 (standard head_dim 64 or 128), D % 4 == 0, rd % 4 == 0.
//   - Grid: (Tq, B * Hq), Block: 32 threads (1 warp — zero __syncthreads overhead, pure warp shuffles!).
__global__ void flash_u8_kv_dp4a_kernel(
    const float* __restrict__ Q,          // [B, Hq, Tq, D] (already scaled by 1/sqrt(D) or passed scale)
    const uint8_t* __restrict__ kb_q0,    // [B, Hk, nb, 32, (D-rd)/2] uint8 unsigned [0..15] nibbles (or nullptr if rd==D)
    const uint8_t* __restrict__ kb_s,     // [B, Hk, nb, D-rd] uint8 E5M3
    const float*   __restrict__ kb_min,   // [B, Hk, nb, D-rd] float32 (R5-P1-09: zero FP16 overflow!)
    const uint8_t* __restrict__ kr_q0,    // [B, Hk, nb, 32, rd/2] uint8 offset-8 nibbles (or nullptr if rd==0)
    const uint8_t* __restrict__ kr_q1,    // [B, Hk, nb, 32, rd/2] uint8 offset-8 nibbles
    const uint8_t* __restrict__ kr_s,     // [B, Hk, nb, 32] uint8 E5M3
    const uint8_t* __restrict__ v_q0,     // [B, Hk, nb, 32, D/2] uint8 unsigned [0..15] nibbles
    const uint8_t* __restrict__ v_s,      // [B, Hk, nb, 32] uint8 E5M3
    const float*   __restrict__ v_min,    // [B, Hk, nb, 32] float32 (R5-P1-09: zero FP16 overflow!)
    const float*   __restrict__ k_raw,    // [B, Hk, T_raw, D] float32 (covers [raw_start .. raw_start+T_raw))
    const float*   __restrict__ v_raw,    // [B, Hk, T_raw, D] float32
    float* __restrict__ OUT,              // [B, Hq, Tq, D] float32
    int B, int Hq, int Hk, int Tq, int nb, int raw_start, int T_raw, int total_tk, int D, int rd,
    int past_offset, int is_causal, float attn_scale
) {
    const int qi = blockIdx.x;
    const int bhq = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 (one lane per token inside each 32-token block!)
    if (qi >= Tq) return;

    const int b = bhq / Hq;
    const int hq = bhq % Hq;
    const int gqa_rep = Hq / Hk;
    const int hk = hq / gqa_rep;
    const int bhk = b * Hk + hk;
    const int D_bulk = D - rd;
    const int q_pos = past_offset + qi;
    const int max_k_pos = is_causal ? q_pos : (total_tk - 1);
    float eff_scale = attn_scale;
    int scale_shift = 0;
    compute_scale_shift_f32(attn_scale, eff_scale, scale_shift);

    // Load Q[b, hq, qi, 0..D-1] into SMEM (unscaled) — supports D <= 256!
    __shared__ float s_q[256];
    __shared__ int32_t s_qr0[64], s_qr1[64]; // up to rd=256 -> 64 int32
    __shared__ float s_sqr;
    __shared__ float s_kbs[256], s_kbm[256];
    __shared__ int32_t s_qb0[64], s_qb1[64];
    __shared__ float s_sqb;
    __shared__ int32_t s_p0[8], s_p1[8];     // 32 tokens packed as 8 int32 (4x int8 each!)
    __shared__ float s_sp;
    __shared__ float s_vs[32], s_vmin[32];

    const float* q_ptr = Q + ((int64_t)bhq * Tq + qi) * D;
    for (int d = lane; d < D; d += 32) {
        s_q[d] = q_ptr[d];
    }
    __syncwarp();

    // Pre-quantize Q_rope[0:rd] ONCE into 2-slice int4 (s_qr0, s_qr1, s_sqr) — exact IEEE-754 __fdiv_rn!
    if (rd > 0) {
        float amax_r = 1e-8f;
        for (int d = lane; d < rd; d += 32) amax_r = fmaxf(amax_r, fabsf(s_q[d]));
        for (int off = 16; off > 0; off >>= 1) amax_r = fmaxf(amax_r, __shfl_xor_sync(0xFFFFFFFFu, amax_r, off));
        float sqr = quant_e5m3_ceil_dev(__fdiv_rn(amax_r, 7.4375f));
        if (lane == 0) s_sqr = sqr;
        for (int j = lane; j < (rd >> 2); j += 32) {
            int d0 = j * 4;
            float r0 = __fdiv_rn(s_q[d0], sqr), r1 = __fdiv_rn(s_q[d0+1], sqr), r2 = __fdiv_rn(s_q[d0+2], sqr), r3 = __fdiv_rn(s_q[d0+3], sqr);
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
            s_qr0[j] = pack4_s8(a0, a1, a2, a3);
            s_qr1[j] = pack4_s8(b0, b1, b2, b3);
        }
    }
    // R7-P1-13 & R9-P1-18: Pre-quantize unscaled Q_bulk[rd:D] ONCE using exact __fdiv_rn!
    if (D_bulk > 0) {
        float amax_b = 1e-8f;
        for (int d = lane; d < D_bulk; d += 32) amax_b = fmaxf(amax_b, fabsf(s_q[rd + d]));
        for (int off = 16; off > 0; off >>= 1) amax_b = fmaxf(amax_b, __shfl_xor_sync(0xFFFFFFFFu, amax_b, off));
        float sqb = quant_e5m3_ceil_dev(__fdiv_rn(amax_b, 7.4375f));
        if (lane == 0) s_sqb = sqb;
        for (int j = lane; j < (D_bulk >> 2); j += 32) {
            int d0 = rd + j * 4;
            float r0 = __fdiv_rn(s_q[d0], sqb), r1 = __fdiv_rn(s_q[d0+1], sqb), r2 = __fdiv_rn(s_q[d0+2], sqb), r3 = __fdiv_rn(s_q[d0+3], sqb);
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
            s_qb0[j] = pack4_s8(a0, a1, a2, a3);
            s_qb1[j] = pack4_s8(b0, b1, b2, b3);
        }
    }
    __syncwarp();

    // Online softmax accumulators: 2-band independent-exponent Shewchuk numerator + DF denominator (ZERO FP64!)
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float l_run_lo = 0.0f;
    Exp2BandF32 acc_o[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) exp2band_zero(acc_o[c]);

    // R5-P1-08: Use each query's own `q_pos / 32` for the `k_blk < q_blk` sealed-vs-raw boundary!
    const int cur_blk = q_pos / 32;
    const int use_raw_cur = (k_raw != nullptr) && (T_raw > 0) && (cur_blk * 32 >= raw_start);
    const int n_active_blks = use_raw_cur ? min(nb, cur_blk) : min(nb, (max_k_pos + 1 + 31) / 32);

    // 1. Loop over sealed Blk32 physical uint8 blocks
    for (int blk = 0; blk < n_active_blks; ++blk) {
        int k_tok = blk * 32 + lane;
        bool valid = (k_tok <= max_k_pos);
        float score = -INFINITY;

        if (D_bulk > 0) {
            const uint8_t* kbs_ptr = kb_s + ((int64_t)bhk * nb + blk) * D_bulk;
            const float* kbm_ptr = kb_min + ((int64_t)bhk * nb + blk) * D_bulk;
            for (int d = lane; d < D_bulk; d += 32) {
                s_kbs[d] = decode_e5m3_u8_dev(kbs_ptr[d]);
                s_kbm[d] = kbm_ptr[d];
            }
            __syncwarp();
        }

        if (valid) {
            float sc_total = 0.0f;
            if (D_bulk > 0) {
                const uint8_t* kbp = kb_q0 + (((int64_t)bhk * nb + blk) * 32 + lane) * (D_bulk >> 1);
                float kamax_b = 1e-8f;
                for (int d = 0; d < D_bulk; ++d) {
                    uint8_t byte_v = kbp[d >> 1];
                    float u4 = (float)((d & 1) ? (byte_v >> 4) : (byte_v & 0xFu));
                    kamax_b = fmaxf(kamax_b, fabsf(u4 * s_kbs[d] + s_kbm[d]));
                }
                float skb = quant_e5m3_ceil_dev(__fdiv_rn(kamax_b, 7.4375f));
                int32_t b00 = 0, b01 = 0, b10 = 0, b11 = 0;
                for (int j = 0; j < (D_bulk >> 2); ++j) {
                    int d0 = j * 4;
                    uint8_t byte0 = kbp[2 * j], byte1 = kbp[2 * j + 1];
                    float r0 = __fdiv_rn((float)(byte0 & 0xFu) * s_kbs[d0]     + s_kbm[d0],     skb);
                    float r1 = __fdiv_rn((float)(byte0 >> 4)   * s_kbs[d0 + 1] + s_kbm[d0 + 1], skb);
                    float r2 = __fdiv_rn((float)(byte1 & 0xFu) * s_kbs[d0 + 2] + s_kbm[d0 + 2], skb);
                    float r3 = __fdiv_rn((float)(byte1 >> 4)   * s_kbs[d0 + 3] + s_kbm[d0 + 3], skb);
                    int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                    int32_t c0 = clamp_i4((r0-a0)*16.f), c1 = clamp_i4((r1-a1)*16.f), c2 = clamp_i4((r2-a2)*16.f), c3 = clamp_i4((r3-a3)*16.f);
                    int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(c0, c1, c2, c3);
                    b00 = __dp4a(s_qb0[j], k0_4, b00);
                    b01 = __dp4a(s_qb0[j], k1_4, b01);
                    b10 = __dp4a(s_qb1[j], k0_4, b10);
                    b11 = __dp4a(s_qb1[j], k1_4, b11);
                }
                sc_total += ((float)b00 + (float)(b01 + b10) * 0.0625f + (float)b11 * 0.00390625f) * (s_sqb * skb);
            }
            if (rd > 0) {
                const uint8_t* kr0p = kr_q0 + (((int64_t)bhk * nb + blk) * 32 + lane) * (rd >> 1);
                const uint8_t* kr1p = kr_q1 + (((int64_t)bhk * nb + blk) * 32 + lane) * (rd >> 1);
                float krs = decode_e5m3_u8_dev(kr_s[((int64_t)bhk * nb + blk) * 32 + lane]);
                int32_t r00 = 0, r01 = 0, r10 = 0, r11 = 0;
                for (int j = 0; j < (rd >> 2); ++j) {
                    uint8_t a0 = kr0p[2*j], a1 = kr0p[2*j+1];
                    uint8_t b0 = kr1p[2*j], b1 = kr1p[2*j+1];
                    int32_t k0_4 = pack4_s8((int32_t)(a0 & 0xFu)-8, (int32_t)(a0 >> 4)-8, (int32_t)(a1 & 0xFu)-8, (int32_t)(a1 >> 4)-8);
                    int32_t k1_4 = pack4_s8((int32_t)(b0 & 0xFu)-8, (int32_t)(b0 >> 4)-8, (int32_t)(b1 & 0xFu)-8, (int32_t)(b1 >> 4)-8);
                    r00 = __dp4a(s_qr0[j], k0_4, r00);
                    r01 = __dp4a(s_qr0[j], k1_4, r01);
                    r10 = __dp4a(s_qr1[j], k0_4, r10);
                    r11 = __dp4a(s_qr1[j], k1_4, r11);
                }
                sc_total += ((float)r00 + (float)(r01 + r10) * 0.0625f + (float)r11 * 0.00390625f) * (s_sqr * krs);
            }
            score = sc_total * eff_scale;
        }

        // R8-P1-14, R9-P1-15, R9-P1-16, R9-P1-17: Exact -INFINITY validity + scale-shift overflow guard +
        // normalized p_blk + power-of-2 exponent compensation + 3-slice v_bias + unnormalized DF merge!
        float m_blk = score;
        for (int off = 16; off > 0; off >>= 1) m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, off));
        bool has_blk = isfinite(m_blk);
        if (!has_blk) continue;
        bool has_run = isfinite(m_run);
        float m_new = has_run ? fmaxf(m_run, m_blk) : m_blk;
        float alpha = (has_run && isfinite(m_new)) ? expf(ldexpf(m_run - m_new, scale_shift)) : 0.0f;
        float beta  = isfinite(m_new) ? expf(ldexpf(m_blk - m_new, scale_shift)) : 0.0f;
        float p_local = valid ? expf(ldexpf(score - m_blk, scale_shift)) : 0.0f;
        if (!isfinite(p_local)) p_local = 0.0f;
        float l_blk = p_local;
        for (int off = 16; off > 0; off >>= 1) l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, off);
        float p_blk = (valid && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f;

        // Load V scales/mins for block & pre-normalize before p_blk multiply (subnormal-safe R10-P1-12)!
        float vs_t = decode_e5m3_u8_dev(v_s[((int64_t)bhk * nb + blk) * 32 + lane]);
        float vm_t = v_min[((int64_t)bhk * nb + blk) * 32 + lane];
        s_vs[lane] = vs_t;
        s_vmin[lane] = vm_t;
        float vs_amax = fabsf(vs_t);
        for (int off = 16; off > 0; off >>= 1) vs_amax = fmaxf(vs_amax, __shfl_xor_sync(0xFFFFFFFFu, vs_amax, off));
        int vs_pre = pow2_comp_exp(vs_amax);
        if (vs_pre < -126) vs_pre = -126;
        float pv_sc = p_blk * safe_ldexpf_d(vs_t, vs_pre);
        float p_amax = fabsf(pv_sc);
        for (int off = 16; off > 0; off >>= 1) p_amax = fmaxf(p_amax, __shfl_xor_sync(0xFFFFFFFFu, p_amax, off));
        int pvs_exp = pow2_comp_exp(p_amax);
        float pv_sc_c = safe_ldexpf_d(pv_sc, pvs_exp);
        float p_amax_c = safe_ldexpf_d(p_amax, pvs_exp);
        float sp = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(p_amax_c, 1e-8f), 7.4375f));
        if (lane == 0) s_sp = sp;
        float r_p = __fdiv_rn(pv_sc_c, sp);
        int32_t qp0 = clamp_i4(r_p);
        int32_t qp1 = clamp_i4((r_p - (float)qp0) * 16.0f);
        int32_t p0_a = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 0);
        int32_t p0_b = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 1);
        int32_t p0_c = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 2);
        int32_t p0_d = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 3);
        int32_t p1_a = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 0);
        int32_t p1_b = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 1);
        int32_t p1_c = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 2);
        int32_t p1_d = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 3);
        if ((lane & 3) == 0) {
            s_p0[lane >> 2] = pack4_s8(p0_a, p0_b, p0_c, p0_d);
            s_p1[lane >> 2] = pack4_s8(p1_a, p1_b, p1_c, p1_d);
        }
        // 3-slice Radix-16 compensated normalized V bias (matches portable _pure_int_pv_chunk, subnormal-safe!)
        float vzeff_t = vm_t + 8.0f * vs_t;
        float vz_amax = fabsf(vzeff_t);
        for (int off = 16; off > 0; off >>= 1) vz_amax = fmaxf(vz_amax, __shfl_xor_sync(0xFFFFFFFFu, vz_amax, off));
        int vz_pre = pow2_comp_exp(vz_amax);
        if (vz_pre < -126) vz_pre = -126;
        float pz = p_blk * safe_ldexpf_d(vzeff_t, vz_pre);
        float pz_max = fabsf(pz);
        for (int off = 16; off > 0; off >>= 1) pz_max = fmaxf(pz_max, __shfl_xor_sync(0xFFFFFFFFu, pz_max, off));
        int pz_exp = pow2_comp_exp(pz_max);
        float pz_c = safe_ldexpf_d(pz, pz_exp);
        float pz_max_c = safe_ldexpf_d(pz_max, pz_exp);
        float pzs = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(pz_max_c, 1e-12f), 7.46484375f));
        float pzr = __fdiv_rn(pz_c, pzs);
        int32_t pz0 = clamp_i4(pzr);
        float pzr1 = (pzr - (float)pz0) * 16.0f;
        int32_t pz1 = clamp_i4(pzr1);
        int32_t pz2 = clamp_i4((pzr1 - (float)pz1) * 16.0f);
        for (int off = 16; off > 0; off >>= 1) {
            pz0 += __shfl_xor_sync(0xFFFFFFFFu, pz0, off);
            pz1 += __shfl_xor_sync(0xFFFFFFFFu, pz1, off);
            pz2 += __shfl_xor_sync(0xFFFFFFFFu, pz2, off);
        }
        float v_bias_sc = ((float)pz0 + (float)pz1 * 0.0625f + (float)pz2 * 0.00390625f) * pzs;
        int pvs_tot_exp = pvs_exp + vs_pre;
        int pz_tot_exp = pz_exp + vz_pre;
        __syncwarp();

        float l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo;
        df_mul_f32(l_run, l_run_lo, alpha, l_prev_hi, l_prev_lo);
        two_prod_f32(l_blk, beta, l_blk_hi, l_blk_lo);
        df_add_f32(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo);

        // Hardware __dp4a PV accumulation for each of this lane's D/32 output dimensions!
        const uint8_t* v_blk = v_q0 + ((int64_t)bhk * nb + blk) * 32 * (D >> 1);
        const int half_D = D >> 1;
        const int n_chunks = D >> 5;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                int d = c * 32 + lane;
                int byte_d = d >> 1;
                int shift_d = (d & 1) << 2;
                int32_t pv0 = 0, pv1 = 0;
                #pragma unroll 4
                for (int t4 = 0; t4 < 8; ++t4) {
                    int t0 = t4 * 4;
                    int32_t v0 = (int32_t)((v_blk[(t0 + 0) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v1 = (int32_t)((v_blk[(t0 + 1) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v2 = (int32_t)((v_blk[(t0 + 2) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v3 = (int32_t)((v_blk[(t0 + 3) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v4 = pack4_s8(v0, v1, v2, v3);
                    pv0 = __dp4a(s_p0[t4], v4, pv0);
                    pv1 = __dp4a(s_p1[t4], v4, pv1);
                }
                float pv_int_sc = ((float)pv0 + (float)pv1 * 0.0625f) * s_sp;
                float blk_o = reconstruct_pv_blk_f32(pv_int_sc, pvs_tot_exp, v_bias_sc, pz_tot_exp);
                if (l_blk_hi > 0.0f) {
                    df_convex_merge(acc_o[c], alpha, blk_o, l_blk_hi, l_blk_lo);
                }
            }
        }
        l_run = l_new_hi;
        l_run_lo = l_new_lo;
        m_run = m_new;
    }

    // 2. Process unsealed/raw blocks [n_active_blks*32 .. max_k_pos] in 32-token tiles using exact 2-slice __dp4a!
    // R5-P1-09 & R9-P1-18: Quantize RoPE [0:rd] and Bulk [rd:D] subspaces SEPARATELY using exact __fdiv_rn!
    const int rem_start_init = n_active_blks * 32;
    if (max_k_pos >= rem_start_init && k_raw != nullptr && T_raw > 0 && rem_start_init >= raw_start) {
        const bool split_sub = (rd > 0) && (rd < D);
        float sq_sub = 1.0f;
        if (split_sub) {
            float amax_b = 1e-8f;
            for (int d = lane; d < D_bulk; d += 32) amax_b = fmaxf(amax_b, fabsf(s_q[rd + d]));
            for (int off = 16; off > 0; off >>= 1) amax_b = fmaxf(amax_b, __shfl_xor_sync(0xFFFFFFFFu, amax_b, off));
            sq_sub = quant_e5m3_ceil_dev(__fdiv_rn(amax_b, 7.4375f));
            for (int j = lane; j < (D_bulk >> 2); j += 32) {
                int d0 = rd + j * 4;
                float r0 = __fdiv_rn(s_q[d0], sq_sub), r1 = __fdiv_rn(s_q[d0+1], sq_sub), r2 = __fdiv_rn(s_q[d0+2], sq_sub), r3 = __fdiv_rn(s_q[d0+3], sq_sub);
                int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                s_qb0[j] = pack4_s8(a0, a1, a2, a3);
                s_qb1[j] = pack4_s8(b0, b1, b2, b3);
            }
        } else {
            float amax_q = 1e-8f;
            for (int d = lane; d < D; d += 32) amax_q = fmaxf(amax_q, fabsf(s_q[d]));
            for (int off = 16; off > 0; off >>= 1) amax_q = fmaxf(amax_q, __shfl_xor_sync(0xFFFFFFFFu, amax_q, off));
            sq_sub = quant_e5m3_ceil_dev(__fdiv_rn(amax_q, 7.4375f));
            for (int j = lane; j < (D >> 2); j += 32) {
                int d0 = j * 4;
                float r0 = __fdiv_rn(s_q[d0], sq_sub), r1 = __fdiv_rn(s_q[d0+1], sq_sub), r2 = __fdiv_rn(s_q[d0+2], sq_sub), r3 = __fdiv_rn(s_q[d0+3], sq_sub);
                int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                s_qb0[j] = pack4_s8(a0, a1, a2, a3);
                s_qb1[j] = pack4_s8(b0, b1, b2, b3);
            }
        }
        __syncwarp();
        for (int rem_start = rem_start_init; rem_start <= max_k_pos; rem_start += 32) {
        const int rem_len = min(32, max_k_pos - rem_start + 1);
        int k_tok = rem_start + lane;
        int raw_idx = k_tok - raw_start;
        bool valid = (lane < rem_len) && (raw_idx >= 0) && (raw_idx < T_raw);
        float score = -INFINITY;

        if (valid) {
            const float* kp = k_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
            if (split_sub) {
                float kamax_r = 1e-8f, kamax_b = 1e-8f;
                for (int d = 0; d < rd; ++d) kamax_r = fmaxf(kamax_r, fabsf(kp[d]));
                for (int d = rd; d < D; ++d) kamax_b = fmaxf(kamax_b, fabsf(kp[d]));
                float skr = quant_e5m3_ceil_dev(__fdiv_rn(kamax_r, 7.4375f));
                float skb = quant_e5m3_ceil_dev(__fdiv_rn(kamax_b, 7.4375f));
                int32_t r00 = 0, r01 = 0, r10 = 0, r11 = 0;
                for (int j = 0; j < (rd >> 2); ++j) {
                    int d0 = j * 4;
                    float r0 = __fdiv_rn(kp[d0], skr), r1 = __fdiv_rn(kp[d0+1], skr), r2 = __fdiv_rn(kp[d0+2], skr), r3 = __fdiv_rn(kp[d0+3], skr);
                    int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                    int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                    int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(b0, b1, b2, b3);
                    r00 = __dp4a(s_qr0[j], k0_4, r00);
                    r01 = __dp4a(s_qr0[j], k1_4, r01);
                    r10 = __dp4a(s_qr1[j], k0_4, r10);
                    r11 = __dp4a(s_qr1[j], k1_4, r11);
                }
                int32_t b00 = 0, b01 = 0, b10 = 0, b11 = 0;
                for (int j = 0; j < (D_bulk >> 2); ++j) {
                    int d0 = rd + j * 4;
                    float r0 = __fdiv_rn(kp[d0], skb), r1 = __fdiv_rn(kp[d0+1], skb), r2 = __fdiv_rn(kp[d0+2], skb), r3 = __fdiv_rn(kp[d0+3], skb);
                    int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                    int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                    int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(b0, b1, b2, b3);
                    b00 = __dp4a(s_qb0[j], k0_4, b00);
                    b01 = __dp4a(s_qb0[j], k1_4, b01);
                    b10 = __dp4a(s_qb1[j], k0_4, b10);
                    b11 = __dp4a(s_qb1[j], k1_4, b11);
                }
                float sc_r = ((float)r00 + (float)(r01 + r10) * 0.0625f + (float)r11 * 0.00390625f) * (s_sqr * skr);
                float sc_b = ((float)b00 + (float)(b01 + b10) * 0.0625f + (float)b11 * 0.00390625f) * (sq_sub * skb);
                score = (sc_r + sc_b) * eff_scale;
            } else {
                float kamax = 1e-8f;
                for (int d = 0; d < D; ++d) kamax = fmaxf(kamax, fabsf(kp[d]));
                float sk = quant_e5m3_ceil_dev(__fdiv_rn(kamax, 7.4375f));
                int32_t c00 = 0, c01 = 0, c10 = 0, c11 = 0;
                for (int j = 0; j < (D >> 2); ++j) {
                    int d0 = j * 4;
                    float r0 = __fdiv_rn(kp[d0], sk), r1 = __fdiv_rn(kp[d0+1], sk), r2 = __fdiv_rn(kp[d0+2], sk), r3 = __fdiv_rn(kp[d0+3], sk);
                    int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                    int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                    int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(b0, b1, b2, b3);
                    c00 = __dp4a(s_qb0[j], k0_4, c00);
                    c01 = __dp4a(s_qb0[j], k1_4, c01);
                    c10 = __dp4a(s_qb1[j], k0_4, c10);
                    c11 = __dp4a(s_qb1[j], k1_4, c11);
                }
                score = (((float)c00 + (float)(c01 + c10) * 0.0625f + (float)c11 * 0.00390625f) * (sq_sub * sk)) * eff_scale;
            }
        }

        float m_blk = score;
        for (int off = 16; off > 0; off >>= 1) m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, off));
        bool has_blk = isfinite(m_blk);
        if (!has_blk) continue;
        bool has_run = isfinite(m_run);
        float m_new = has_run ? fmaxf(m_run, m_blk) : m_blk;
        float alpha = (has_run && isfinite(m_new)) ? expf(ldexpf(m_run - m_new, scale_shift)) : 0.0f;
        float beta  = isfinite(m_new) ? expf(ldexpf(m_blk - m_new, scale_shift)) : 0.0f;
        float p_local = valid ? expf(ldexpf(score - m_blk, scale_shift)) : 0.0f;
        if (!isfinite(p_local)) p_local = 0.0f;
        float l_blk = p_local;
        for (int off = 16; off > 0; off >>= 1) l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, off);
        float p_blk = (valid && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f;

        // Quantize tail V per-token (4-bit asym, R9-P1-14 overflow-safe /7.5f + R10-P1-12 zero-span vs=0.0)!
        float vmin_t = 0.0f, vs_t = 0.0f;
        if (valid) {
            const float* vp = v_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
            float mn = vp[0], mx = vp[0];
            for (int d = 1; d < D; ++d) { mn = fminf(mn, vp[d]); mx = fmaxf(mx, vp[d]); }
            vmin_t = mn;
            if (mx == mn) {
                vs_t = 0.0f;
            } else {
                float span = __fdiv_rn(mx * 0.5f - mn * 0.5f, 7.5f);
                vs_t = quant_e5m3_ceil_dev(fmaxf(span, 1e-8f));
            }
        }
        s_vs[lane] = vs_t;
        s_vmin[lane] = vmin_t;
        float vs_amax = valid ? fabsf(vs_t) : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vs_amax = fmaxf(vs_amax, __shfl_xor_sync(0xFFFFFFFFu, vs_amax, off));
        int vs_pre = pow2_comp_exp(vs_amax);
        if (vs_pre < -126) vs_pre = -126;
        float pv_sc = valid ? (p_blk * safe_ldexpf_d(vs_t, vs_pre)) : 0.0f;
        float p_amax = fabsf(pv_sc);
        for (int off = 16; off > 0; off >>= 1) p_amax = fmaxf(p_amax, __shfl_xor_sync(0xFFFFFFFFu, p_amax, off));
        int pvs_exp = pow2_comp_exp(p_amax);
        float pv_sc_c = safe_ldexpf_d(pv_sc, pvs_exp);
        float p_amax_c = safe_ldexpf_d(p_amax, pvs_exp);
        float sp = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(p_amax_c, 1e-8f), 7.4375f));
        if (lane == 0) s_sp = sp;
        float r_p = __fdiv_rn(pv_sc_c, sp);
        int32_t qp0 = clamp_i4(r_p), qp1 = clamp_i4((r_p - (float)qp0) * 16.0f);
        int32_t p0_a = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 0);
        int32_t p0_b = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 1);
        int32_t p0_c = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 2);
        int32_t p0_d = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 3);
        int32_t p1_a = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 0);
        int32_t p1_b = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 1);
        int32_t p1_c = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 2);
        int32_t p1_d = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 3);
        if ((lane & 3) == 0) {
            s_p0[lane >> 2] = pack4_s8(p0_a, p0_b, p0_c, p0_d);
            s_p1[lane >> 2] = pack4_s8(p1_a, p1_b, p1_c, p1_d);
        }
        float vzeff_t = valid ? (vmin_t + 8.0f * vs_t) : 0.0f;
        float vz_amax = fabsf(vzeff_t);
        for (int off = 16; off > 0; off >>= 1) vz_amax = fmaxf(vz_amax, __shfl_xor_sync(0xFFFFFFFFu, vz_amax, off));
        int vz_pre = pow2_comp_exp(vz_amax);
        if (vz_pre < -126) vz_pre = -126;
        float pz = valid ? (p_blk * safe_ldexpf_d(vzeff_t, vz_pre)) : 0.0f;
        float pz_max = fabsf(pz);
        for (int off = 16; off > 0; off >>= 1) pz_max = fmaxf(pz_max, __shfl_xor_sync(0xFFFFFFFFu, pz_max, off));
        int pz_exp = pow2_comp_exp(pz_max);
        float pz_c = safe_ldexpf_d(pz, pz_exp);
        float pz_max_c = safe_ldexpf_d(pz_max, pz_exp);
        float pzs = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(pz_max_c, 1e-12f), 7.46484375f));
        float pzr = __fdiv_rn(pz_c, pzs);
        int32_t pz0 = clamp_i4(pzr);
        float pzr1 = (pzr - (float)pz0) * 16.0f;
        int32_t pz1 = clamp_i4(pzr1);
        int32_t pz2 = clamp_i4((pzr1 - (float)pz1) * 16.0f);
        for (int off = 16; off > 0; off >>= 1) {
            pz0 += __shfl_xor_sync(0xFFFFFFFFu, pz0, off);
            pz1 += __shfl_xor_sync(0xFFFFFFFFu, pz1, off);
            pz2 += __shfl_xor_sync(0xFFFFFFFFu, pz2, off);
        }
        float v_bias_sc = ((float)pz0 + (float)pz1 * 0.0625f + (float)pz2 * 0.00390625f) * pzs;
        int pvs_tot_exp = pvs_exp + vs_pre;
        int pz_tot_exp = pz_exp + vz_pre;
        __syncwarp();

        float l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo;
        df_mul_f32(l_run, l_run_lo, alpha, l_prev_hi, l_prev_lo);
        two_prod_f32(l_blk, beta, l_blk_hi, l_blk_lo);
        df_add_f32(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo);

        const float* v_base = v_raw + (int64_t)bhk * T_raw * D;
        const int n_chunks = D >> 5;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                int d = c * 32 + lane;
                int32_t pv0 = 0, pv1 = 0;
                for (int t4 = 0; t4 < ((rem_len + 3) >> 2); ++t4) {
                    int t0 = t4 * 4;
                    int32_t vv[4] = {0, 0, 0, 0};
                    for (int u = 0; u < 4; ++u) {
                        int tt = t0 + u;
                        int r_i = (rem_start + tt) - raw_start;
                        if (tt < rem_len && r_i >= 0 && r_i < T_raw) {
                            int32_t qv = 0;
                            if (s_vs[tt] > 0.0f) {
                                float vr = __fdiv_rn(v_base[(int64_t)r_i * D + d] - s_vmin[tt], s_vs[tt]);
                                if (!isfinite(vr)) vr = (vr > 0.0f) ? 15.0f : 0.0f;
                                vr = fminf(15.0f, fmaxf(0.0f, vr));
                                qv = (int32_t)rintf(vr);
                            }
                            vv[u] = qv - 8;
                        }
                    }
                    int32_t v4 = pack4_s8(vv[0], vv[1], vv[2], vv[3]);
                    pv0 = __dp4a(s_p0[t4], v4, pv0);
                    pv1 = __dp4a(s_p1[t4], v4, pv1);
                }
                float pv_int_sc = ((float)pv0 + (float)pv1 * 0.0625f) * s_sp;
                float blk_o = reconstruct_pv_blk_f32(pv_int_sc, pvs_tot_exp, v_bias_sc, pz_tot_exp);
                if (l_blk_hi > 0.0f) {
                    df_convex_merge(acc_o[c], alpha, blk_o, l_blk_hi, l_blk_lo);
                }
            }
        }
        l_run = l_new_hi;
        l_run_lo = l_new_lo;
        m_run = m_new;
        } // end for rem_start
    }

    float* o_ptr = OUT + ((int64_t)bhq * Tq + qi) * D;
    const int n_chunks = D >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            o_ptr[c * 32 + lane] = (l_run > 0.0f) ? exp2band_finalize_f32(acc_o[c], l_run, l_run_lo) : 0.0f;
        }
    }
}


__global__ void flash_u8_kv_dp4a_splitk_kernel(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ kb_q0,
    const uint8_t* __restrict__ kb_s,
    const float*   __restrict__ kb_min,
    const uint8_t* __restrict__ kr_q0,
    const uint8_t* __restrict__ kr_q1,
    const uint8_t* __restrict__ kr_s,
    const uint8_t* __restrict__ v_q0,
    const uint8_t* __restrict__ v_s,
    const float*   __restrict__ v_min,
    const float*   __restrict__ k_raw,
    const float*   __restrict__ v_raw,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_l_lo,
    float* __restrict__ part_o_hi,
    float* __restrict__ part_o_lo,
    int*   __restrict__ part_o_exp,
    int B, int Hq, int Hk, int nb, int raw_start, int T_raw, int total_tk, int D, int rd,
    int past_offset, int is_causal, float attn_scale, int num_splits
) {
    const int sid = blockIdx.x;
    const int bhq = blockIdx.y;
    const int lane = threadIdx.x;
    if (sid >= num_splits) return;

    const int b = bhq / Hq;
    const int hq = bhq % Hq;
    const int hk = hq / (Hq / Hk);
    const int bhk = b * Hk + hk;
    const int D_bulk = D - rd;
    const int max_k_pos = is_causal ? past_offset : (total_tk - 1);
    float eff_scale = attn_scale;
    int scale_shift = 0;
    compute_scale_shift_f32(attn_scale, eff_scale, scale_shift);

    const int cur_blk = past_offset / 32;
    const int use_raw_cur = (k_raw != nullptr) && (T_raw > 0) && (cur_blk * 32 >= raw_start);
    const int n_active_blks = use_raw_cur ? min(nb, cur_blk) : min(nb, (max_k_pos + 1 + 31) / 32);

    const int blks_per_split = (n_active_blks + num_splits - 1) / num_splits;
    const int blk_s = sid * blks_per_split;
    const int blk_e = min(n_active_blks, blk_s + blks_per_split);
    const bool do_tail = (sid == num_splits - 1) && (max_k_pos >= n_active_blks * 32) && (k_raw != nullptr) && (T_raw > 0) && (n_active_blks * 32 >= raw_start);

    if (blk_s >= blk_e && !do_tail) {
        if (lane == 0) {
            part_m[(int64_t)bhq * num_splits + sid] = -INFINITY;
            part_l[(int64_t)bhq * num_splits + sid] = 0.0f;
            part_l_lo[(int64_t)bhq * num_splits + sid] = 0.0f;
        }
        return;
    }

    __shared__ float s_q[256];
    __shared__ int32_t s_qr0[64], s_qr1[64];
    __shared__ float s_sqr;
    __shared__ float s_kbs[256], s_kbm[256];
    __shared__ int32_t s_qb0[64], s_qb1[64];
    __shared__ float s_sqb;
    __shared__ int32_t s_p0[8], s_p1[8];
    __shared__ float s_sp;
    __shared__ float s_vs[32], s_vmin[32];

    const float* q_ptr = Q + (int64_t)bhq * D;
    for (int d = lane; d < D; d += 32) s_q[d] = q_ptr[d];
    __syncwarp();

    if (rd > 0 && (blk_s < blk_e || do_tail)) {
        float amax_r = 1e-8f;
        for (int d = lane; d < rd; d += 32) amax_r = fmaxf(amax_r, fabsf(s_q[d]));
        for (int off = 16; off > 0; off >>= 1) amax_r = fmaxf(amax_r, __shfl_xor_sync(0xFFFFFFFFu, amax_r, off));
        float sqr = quant_e5m3_ceil_dev(__fdiv_rn(amax_r, 7.4375f));
        if (lane == 0) s_sqr = sqr;
        for (int j = lane; j < (rd >> 2); j += 32) {
            int d0 = j * 4;
            float r0 = __fdiv_rn(s_q[d0], sqr), r1 = __fdiv_rn(s_q[d0+1], sqr), r2 = __fdiv_rn(s_q[d0+2], sqr), r3 = __fdiv_rn(s_q[d0+3], sqr);
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
            s_qr0[j] = pack4_s8(a0, a1, a2, a3);
            s_qr1[j] = pack4_s8(b0, b1, b2, b3);
        }
    }
    if (D_bulk > 0 && (blk_s < blk_e || do_tail)) {
        float amax_b = 1e-8f;
        for (int d = lane; d < D_bulk; d += 32) amax_b = fmaxf(amax_b, fabsf(s_q[rd + d]));
        for (int off = 16; off > 0; off >>= 1) amax_b = fmaxf(amax_b, __shfl_xor_sync(0xFFFFFFFFu, amax_b, off));
        float sqb = quant_e5m3_ceil_dev(__fdiv_rn(amax_b, 7.4375f));
        if (lane == 0) s_sqb = sqb;
        for (int j = lane; j < (D_bulk >> 2); j += 32) {
            int d0 = rd + j * 4;
            float r0 = __fdiv_rn(s_q[d0], sqb), r1 = __fdiv_rn(s_q[d0+1], sqb), r2 = __fdiv_rn(s_q[d0+2], sqb), r3 = __fdiv_rn(s_q[d0+3], sqb);
            int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
            int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
            s_qb0[j] = pack4_s8(a0, a1, a2, a3);
            s_qb1[j] = pack4_s8(b0, b1, b2, b3);
        }
    }
    __syncwarp();

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float l_run_lo = 0.0f;
    Exp2BandF32 acc_o[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) exp2band_zero(acc_o[c]);
    const int half_D = D >> 1;
    const int n_chunks = D >> 5;

    for (int blk = blk_s; blk < blk_e; ++blk) {
        int k_tok = blk * 32 + lane;
        bool valid = (k_tok <= max_k_pos);
        float score = -INFINITY;
        if (D_bulk > 0) {
            const uint8_t* kbs_ptr = kb_s + ((int64_t)bhk * nb + blk) * D_bulk;
            const float* kbm_ptr = kb_min + ((int64_t)bhk * nb + blk) * D_bulk;
            for (int d = lane; d < D_bulk; d += 32) {
                s_kbs[d] = decode_e5m3_u8_dev(kbs_ptr[d]);
                s_kbm[d] = kbm_ptr[d];
            }
            __syncwarp();
        }
        if (valid) {
            float sc_total = 0.0f;
            if (D_bulk > 0) {
                const uint8_t* kbp = kb_q0 + (((int64_t)bhk * nb + blk) * 32 + lane) * (D_bulk >> 1);
                float kamax_b = 1e-8f;
                for (int d = 0; d < D_bulk; ++d) {
                    uint8_t byte_v = kbp[d >> 1];
                    float u4 = (float)((d & 1) ? (byte_v >> 4) : (byte_v & 0xFu));
                    kamax_b = fmaxf(kamax_b, fabsf(u4 * s_kbs[d] + s_kbm[d]));
                }
                float skb = quant_e5m3_ceil_dev(__fdiv_rn(kamax_b, 7.4375f));
                int32_t b00 = 0, b01 = 0, b10 = 0, b11 = 0;
                for (int j = 0; j < (D_bulk >> 2); ++j) {
                    int d0 = j * 4;
                    uint8_t byte0 = kbp[2*j], byte1 = kbp[2*j+1];
                    float r0 = __fdiv_rn((float)(byte0 & 0xFu) * s_kbs[d0]     + s_kbm[d0],     skb);
                    float r1 = __fdiv_rn((float)(byte0 >> 4)   * s_kbs[d0 + 1] + s_kbm[d0 + 1], skb);
                    float r2 = __fdiv_rn((float)(byte1 & 0xFu) * s_kbs[d0 + 2] + s_kbm[d0 + 2], skb);
                    float r3 = __fdiv_rn((float)(byte1 >> 4)   * s_kbs[d0 + 3] + s_kbm[d0 + 3], skb);
                    int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                    int32_t c0 = clamp_i4((r0-a0)*16.f), c1 = clamp_i4((r1-a1)*16.f), c2 = clamp_i4((r2-a2)*16.f), c3 = clamp_i4((r3-a3)*16.f);
                    int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(c0, c1, c2, c3);
                    b00 = __dp4a(s_qb0[j], k0_4, b00);
                    b01 = __dp4a(s_qb0[j], k1_4, b01);
                    b10 = __dp4a(s_qb1[j], k0_4, b10);
                    b11 = __dp4a(s_qb1[j], k1_4, b11);
                }
                sc_total += ((float)b00 + (float)(b01 + b10) * 0.0625f + (float)b11 * 0.00390625f) * (s_sqb * skb);
            }
            if (rd > 0) {
                const uint8_t* kr0p = kr_q0 + (((int64_t)bhk * nb + blk) * 32 + lane) * (rd >> 1);
                const uint8_t* kr1p = kr_q1 + (((int64_t)bhk * nb + blk) * 32 + lane) * (rd >> 1);
                float krs = decode_e5m3_u8_dev(kr_s[((int64_t)bhk * nb + blk) * 32 + lane]);
                int32_t r00 = 0, r01 = 0, r10 = 0, r11 = 0;
                for (int j = 0; j < (rd >> 2); ++j) {
                    uint8_t a0 = kr0p[2*j], a1 = kr0p[2*j+1], b0 = kr1p[2*j], b1 = kr1p[2*j+1];
                    int32_t k0_4 = pack4_s8((int32_t)(a0&0xFu)-8, (int32_t)(a0>>4)-8, (int32_t)(a1&0xFu)-8, (int32_t)(a1>>4)-8);
                    int32_t k1_4 = pack4_s8((int32_t)(b0&0xFu)-8, (int32_t)(b0>>4)-8, (int32_t)(b1&0xFu)-8, (int32_t)(b1>>4)-8);
                    r00 = __dp4a(s_qr0[j], k0_4, r00);
                    r01 = __dp4a(s_qr0[j], k1_4, r01);
                    r10 = __dp4a(s_qr1[j], k0_4, r10);
                    r11 = __dp4a(s_qr1[j], k1_4, r11);
                }
                sc_total += ((float)r00 + (float)(r01 + r10) * 0.0625f + (float)r11 * 0.00390625f) * (s_sqr * krs);
            }
            score = sc_total * eff_scale;
        }
        float m_blk = score;
        for (int off = 16; off > 0; off >>= 1) m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, off));
        bool has_blk = isfinite(m_blk);
        if (!has_blk) continue;
        bool has_run = isfinite(m_run);
        float m_new = has_run ? fmaxf(m_run, m_blk) : m_blk;
        float alpha = (has_run && isfinite(m_new)) ? expf(ldexpf(m_run - m_new, scale_shift)) : 0.0f;
        float beta  = isfinite(m_new) ? expf(ldexpf(m_blk - m_new, scale_shift)) : 0.0f;
        float p_local = valid ? expf(ldexpf(score - m_blk, scale_shift)) : 0.0f;
        if (!isfinite(p_local)) p_local = 0.0f;
        float l_blk = p_local;
        for (int off = 16; off > 0; off >>= 1) l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, off);
        float p_blk = (valid && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f;

        float vs_t = decode_e5m3_u8_dev(v_s[((int64_t)bhk * nb + blk) * 32 + lane]);
        float vm_t = v_min[((int64_t)bhk * nb + blk) * 32 + lane];
        float vs_amax = fabsf(vs_t);
        for (int off = 16; off > 0; off >>= 1) vs_amax = fmaxf(vs_amax, __shfl_xor_sync(0xFFFFFFFFu, vs_amax, off));
        int vs_pre = pow2_comp_exp(vs_amax);
        if (vs_pre < -126) vs_pre = -126;
        float pv_sc = p_blk * safe_ldexpf_d(vs_t, vs_pre);
        float p_amax = fabsf(pv_sc);
        for (int off = 16; off > 0; off >>= 1) p_amax = fmaxf(p_amax, __shfl_xor_sync(0xFFFFFFFFu, p_amax, off));
        int pvs_exp = pow2_comp_exp(p_amax);
        float pv_sc_c = safe_ldexpf_d(pv_sc, pvs_exp);
        float p_amax_c = safe_ldexpf_d(p_amax, pvs_exp);
        float sp = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(p_amax_c, 1e-8f), 7.4375f));
        if (lane == 0) s_sp = sp;
        float r_p = __fdiv_rn(pv_sc_c, sp);
        int32_t qp0 = clamp_i4(r_p), qp1 = clamp_i4((r_p - (float)qp0) * 16.0f);
        int32_t p0_a = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 0);
        int32_t p0_b = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 1);
        int32_t p0_c = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 2);
        int32_t p0_d = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 3);
        int32_t p1_a = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 0);
        int32_t p1_b = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 1);
        int32_t p1_c = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 2);
        int32_t p1_d = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 3);
        if ((lane & 3) == 0) {
            s_p0[lane >> 2] = pack4_s8(p0_a, p0_b, p0_c, p0_d);
            s_p1[lane >> 2] = pack4_s8(p1_a, p1_b, p1_c, p1_d);
        }
        float vzeff_t = vm_t + 8.0f * vs_t;
        float vz_amax = fabsf(vzeff_t);
        for (int off = 16; off > 0; off >>= 1) vz_amax = fmaxf(vz_amax, __shfl_xor_sync(0xFFFFFFFFu, vz_amax, off));
        int vz_pre = pow2_comp_exp(vz_amax);
        if (vz_pre < -126) vz_pre = -126;
        float pz = p_blk * safe_ldexpf_d(vzeff_t, vz_pre);
        float pz_max = fabsf(pz);
        for (int off = 16; off > 0; off >>= 1) pz_max = fmaxf(pz_max, __shfl_xor_sync(0xFFFFFFFFu, pz_max, off));
        int pz_exp = pow2_comp_exp(pz_max);
        float pz_c = safe_ldexpf_d(pz, pz_exp);
        float pz_max_c = safe_ldexpf_d(pz_max, pz_exp);
        float pzs = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(pz_max_c, 1e-12f), 7.46484375f));
        float pzr = __fdiv_rn(pz_c, pzs);
        int32_t pz0 = clamp_i4(pzr);
        float pzr1 = (pzr - (float)pz0) * 16.0f;
        int32_t pz1 = clamp_i4(pzr1);
        int32_t pz2 = clamp_i4((pzr1 - (float)pz1) * 16.0f);
        for (int off = 16; off > 0; off >>= 1) {
            pz0 += __shfl_xor_sync(0xFFFFFFFFu, pz0, off);
            pz1 += __shfl_xor_sync(0xFFFFFFFFu, pz1, off);
            pz2 += __shfl_xor_sync(0xFFFFFFFFu, pz2, off);
        }
        float v_bias_sc = ((float)pz0 + (float)pz1 * 0.0625f + (float)pz2 * 0.00390625f) * pzs;
        int pvs_tot_exp = pvs_exp + vs_pre;
        int pz_tot_exp = pz_exp + vz_pre;
        __syncwarp();

        float l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo;
        df_mul_f32(l_run, l_run_lo, alpha, l_prev_hi, l_prev_lo);
        two_prod_f32(l_blk, beta, l_blk_hi, l_blk_lo);
        df_add_f32(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo);

        const uint8_t* v_blk = v_q0 + ((int64_t)bhk * nb + blk) * 32 * half_D;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                int d = c * 32 + lane;
                int byte_d = d >> 1, shift_d = (d & 1) << 2;
                int32_t pv0 = 0, pv1 = 0;
                #pragma unroll 4
                for (int t4 = 0; t4 < 8; ++t4) {
                    int t0 = t4 * 4;
                    int32_t v0 = (int32_t)((v_blk[(t0 + 0) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v1 = (int32_t)((v_blk[(t0 + 1) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v2 = (int32_t)((v_blk[(t0 + 2) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v3 = (int32_t)((v_blk[(t0 + 3) * half_D + byte_d] >> shift_d) & 0xFu) - 8;
                    int32_t v4 = pack4_s8(v0, v1, v2, v3);
                    pv0 = __dp4a(s_p0[t4], v4, pv0);
                    pv1 = __dp4a(s_p1[t4], v4, pv1);
                }
                float pv_int_sc = ((float)pv0 + (float)pv1 * 0.0625f) * s_sp;
                float blk_o = reconstruct_pv_blk_f32(pv_int_sc, pvs_tot_exp, v_bias_sc, pz_tot_exp);
                if (l_blk_hi > 0.0f) {
                    df_convex_merge(acc_o[c], alpha, blk_o, l_blk_hi, l_blk_lo);
                }
            }
        }
        l_run = l_new_hi;
        l_run_lo = l_new_lo;
        m_run = m_new;
    }

    if (do_tail) {
        const int rem_start_init = n_active_blks * 32;
        const bool split_sub = (rd > 0) && (rd < D);
        float sq_sub = 1.0f;
        if (split_sub) {
            float amax_b = 1e-8f;
            for (int d = lane; d < D_bulk; d += 32) amax_b = fmaxf(amax_b, fabsf(s_q[rd + d]));
            for (int off = 16; off > 0; off >>= 1) amax_b = fmaxf(amax_b, __shfl_xor_sync(0xFFFFFFFFu, amax_b, off));
            sq_sub = quant_e5m3_ceil_dev(__fdiv_rn(amax_b, 7.4375f));
            for (int j = lane; j < (D_bulk >> 2); j += 32) {
                int d0 = rd + j * 4;
                float r0 = __fdiv_rn(s_q[d0], sq_sub), r1 = __fdiv_rn(s_q[d0+1], sq_sub), r2 = __fdiv_rn(s_q[d0+2], sq_sub), r3 = __fdiv_rn(s_q[d0+3], sq_sub);
                int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                s_qb0[j] = pack4_s8(a0, a1, a2, a3);
                s_qb1[j] = pack4_s8(b0, b1, b2, b3);
            }
        } else {
            float amax_q = 1e-8f;
            for (int d = lane; d < D; d += 32) amax_q = fmaxf(amax_q, fabsf(s_q[d]));
            for (int off = 16; off > 0; off >>= 1) amax_q = fmaxf(amax_q, __shfl_xor_sync(0xFFFFFFFFu, amax_q, off));
            sq_sub = quant_e5m3_ceil_dev(__fdiv_rn(amax_q, 7.4375f));
            for (int j = lane; j < (D >> 2); j += 32) {
                int d0 = j * 4;
                float r0 = __fdiv_rn(s_q[d0], sq_sub), r1 = __fdiv_rn(s_q[d0+1], sq_sub), r2 = __fdiv_rn(s_q[d0+2], sq_sub), r3 = __fdiv_rn(s_q[d0+3], sq_sub);
                int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                s_qb0[j] = pack4_s8(a0, a1, a2, a3);
                s_qb1[j] = pack4_s8(b0, b1, b2, b3);
            }
        }
        __syncwarp();
        for (int rem_start = rem_start_init; rem_start <= max_k_pos; rem_start += 32) {
            const int rem_len = min(32, max_k_pos - rem_start + 1);
            int k_tok = rem_start + lane;
            int raw_idx = k_tok - raw_start;
            bool valid = (lane < rem_len) && (raw_idx >= 0) && (raw_idx < T_raw);
            float score = -INFINITY;
            if (valid) {
                const float* kp = k_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
                if (split_sub) {
                    float kamax_r = 1e-8f, kamax_b = 1e-8f;
                    for (int d = 0; d < rd; ++d) kamax_r = fmaxf(kamax_r, fabsf(kp[d]));
                    for (int d = rd; d < D; ++d) kamax_b = fmaxf(kamax_b, fabsf(kp[d]));
                    float skr = quant_e5m3_ceil_dev(__fdiv_rn(kamax_r, 7.4375f));
                    float skb = quant_e5m3_ceil_dev(__fdiv_rn(kamax_b, 7.4375f));
                    int32_t r00 = 0, r01 = 0, r10 = 0, r11 = 0;
                    for (int j = 0; j < (rd >> 2); ++j) {
                        int d0 = j * 4;
                        float r0 = __fdiv_rn(kp[d0], skr), r1 = __fdiv_rn(kp[d0+1], skr), r2 = __fdiv_rn(kp[d0+2], skr), r3 = __fdiv_rn(kp[d0+3], skr);
                        int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                        int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                        int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(b0, b1, b2, b3);
                        r00 = __dp4a(s_qr0[j], k0_4, r00);
                        r01 = __dp4a(s_qr0[j], k1_4, r01);
                        r10 = __dp4a(s_qr1[j], k0_4, r10);
                        r11 = __dp4a(s_qr1[j], k1_4, r11);
                    }
                    int32_t b00 = 0, b01 = 0, b10 = 0, b11 = 0;
                    for (int j = 0; j < (D_bulk >> 2); ++j) {
                        int d0 = rd + j * 4;
                        float r0 = __fdiv_rn(kp[d0], skb), r1 = __fdiv_rn(kp[d0+1], skb), r2 = __fdiv_rn(kp[d0+2], skb), r3 = __fdiv_rn(kp[d0+3], skb);
                        int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                        int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                        int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(b0, b1, b2, b3);
                        b00 = __dp4a(s_qb0[j], k0_4, b00);
                        b01 = __dp4a(s_qb0[j], k1_4, b01);
                        b10 = __dp4a(s_qb1[j], k0_4, b10);
                        b11 = __dp4a(s_qb1[j], k1_4, b11);
                    }
                    float sc_r = ((float)r00 + (float)(r01 + r10) * 0.0625f + (float)r11 * 0.00390625f) * (s_sqr * skr);
                    float sc_b = ((float)b00 + (float)(b01 + b10) * 0.0625f + (float)b11 * 0.00390625f) * (sq_sub * skb);
                    score = (sc_r + sc_b) * eff_scale;
                } else {
                    float kamax = 1e-8f;
                    for (int d = 0; d < D; ++d) kamax = fmaxf(kamax, fabsf(kp[d]));
                    float sk = quant_e5m3_ceil_dev(__fdiv_rn(kamax, 7.4375f));
                    int32_t c00 = 0, c01 = 0, c10 = 0, c11 = 0;
                    for (int j = 0; j < (D >> 2); ++j) {
                        int d0 = j * 4;
                        float r0 = __fdiv_rn(kp[d0], sk), r1 = __fdiv_rn(kp[d0+1], sk), r2 = __fdiv_rn(kp[d0+2], sk), r3 = __fdiv_rn(kp[d0+3], sk);
                        int32_t a0 = clamp_i4(r0), a1 = clamp_i4(r1), a2 = clamp_i4(r2), a3 = clamp_i4(r3);
                        int32_t b0 = clamp_i4((r0-a0)*16.f), b1 = clamp_i4((r1-a1)*16.f), b2 = clamp_i4((r2-a2)*16.f), b3 = clamp_i4((r3-a3)*16.f);
                        int32_t k0_4 = pack4_s8(a0, a1, a2, a3), k1_4 = pack4_s8(b0, b1, b2, b3);
                        c00 = __dp4a(s_qb0[j], k0_4, c00);
                        c01 = __dp4a(s_qb0[j], k1_4, c01);
                        c10 = __dp4a(s_qb1[j], k0_4, c10);
                        c11 = __dp4a(s_qb1[j], k1_4, c11);
                    }
                    score = (((float)c00 + (float)(c01 + c10) * 0.0625f + (float)c11 * 0.00390625f) * (sq_sub * sk)) * eff_scale;
                }
            }
            float m_blk = score;
            for (int off = 16; off > 0; off >>= 1) m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, off));
            bool has_blk = isfinite(m_blk);
            if (!has_blk) continue;
            bool has_run = isfinite(m_run);
            float m_new = has_run ? fmaxf(m_run, m_blk) : m_blk;
            float alpha = (has_run && isfinite(m_new)) ? expf(ldexpf(m_run - m_new, scale_shift)) : 0.0f;
            float beta  = isfinite(m_new) ? expf(ldexpf(m_blk - m_new, scale_shift)) : 0.0f;
            float p_local = valid ? expf(ldexpf(score - m_blk, scale_shift)) : 0.0f;
            if (!isfinite(p_local)) p_local = 0.0f;
            float l_blk = p_local;
            for (int off = 16; off > 0; off >>= 1) l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, off);
            float p_blk = (valid && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f;

            float vmin_t = 0.0f, vs_t = 0.0f;
            if (valid) {
                const float* vp = v_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
                float mn = vp[0], mx = vp[0];
                for (int d = 1; d < D; ++d) { mn = fminf(mn, vp[d]); mx = fmaxf(mx, vp[d]); }
                vmin_t = mn;
                if (mx == mn) {
                    vs_t = 0.0f;
                } else {
                    float span = __fdiv_rn(mx * 0.5f - mn * 0.5f, 7.5f);
                    vs_t = quant_e5m3_ceil_dev(fmaxf(span, 1e-8f));
                }
            }
            s_vs[lane] = vs_t;
            s_vmin[lane] = vmin_t;
            float vs_amax = valid ? fabsf(vs_t) : 0.0f;
            for (int off = 16; off > 0; off >>= 1) vs_amax = fmaxf(vs_amax, __shfl_xor_sync(0xFFFFFFFFu, vs_amax, off));
            int vs_pre = pow2_comp_exp(vs_amax);
            if (vs_pre < -126) vs_pre = -126;
            float pv_sc = valid ? (p_blk * safe_ldexpf_d(vs_t, vs_pre)) : 0.0f;
            float p_amax = fabsf(pv_sc);
            for (int off = 16; off > 0; off >>= 1) p_amax = fmaxf(p_amax, __shfl_xor_sync(0xFFFFFFFFu, p_amax, off));
            int pvs_exp = pow2_comp_exp(p_amax);
            float pv_sc_c = safe_ldexpf_d(pv_sc, pvs_exp);
            float p_amax_c = safe_ldexpf_d(p_amax, pvs_exp);
            float sp = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(p_amax_c, 1e-8f), 7.4375f));
            if (lane == 0) s_sp = sp;
            float r_p = __fdiv_rn(pv_sc_c, sp);
            int32_t qp0 = clamp_i4(r_p), qp1 = clamp_i4((r_p - (float)qp0) * 16.0f);
            int32_t p0_a = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 0);
            int32_t p0_b = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 1);
            int32_t p0_c = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 2);
            int32_t p0_d = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 3);
            int32_t p1_a = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 0);
            int32_t p1_b = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 1);
            int32_t p1_c = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 2);
            int32_t p1_d = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 3);
            if ((lane & 3) == 0) {
                s_p0[lane >> 2] = pack4_s8(p0_a, p0_b, p0_c, p0_d);
                s_p1[lane >> 2] = pack4_s8(p1_a, p1_b, p1_c, p1_d);
            }
            float vzeff_t = valid ? (vmin_t + 8.0f * vs_t) : 0.0f;
            float vz_amax = fabsf(vzeff_t);
            for (int off = 16; off > 0; off >>= 1) vz_amax = fmaxf(vz_amax, __shfl_xor_sync(0xFFFFFFFFu, vz_amax, off));
            int vz_pre = pow2_comp_exp(vz_amax);
            if (vz_pre < -126) vz_pre = -126;
            float pz = valid ? (p_blk * safe_ldexpf_d(vzeff_t, vz_pre)) : 0.0f;
            float pz_max = fabsf(pz);
            for (int off = 16; off > 0; off >>= 1) pz_max = fmaxf(pz_max, __shfl_xor_sync(0xFFFFFFFFu, pz_max, off));
            int pz_exp = pow2_comp_exp(pz_max);
            float pz_c = safe_ldexpf_d(pz, pz_exp);
            float pz_max_c = safe_ldexpf_d(pz_max, pz_exp);
            float pzs = quant_e5m3_ceil_dev(__fdiv_rn(fmaxf(pz_max_c, 1e-12f), 7.46484375f));
            float pzr = __fdiv_rn(pz_c, pzs);
            int32_t pz0 = clamp_i4(pzr);
            float pzr1 = (pzr - (float)pz0) * 16.0f;
            int32_t pz1 = clamp_i4(pzr1);
            int32_t pz2 = clamp_i4((pzr1 - (float)pz1) * 16.0f);
            for (int off = 16; off > 0; off >>= 1) {
                pz0 += __shfl_xor_sync(0xFFFFFFFFu, pz0, off);
                pz1 += __shfl_xor_sync(0xFFFFFFFFu, pz1, off);
                pz2 += __shfl_xor_sync(0xFFFFFFFFu, pz2, off);
            }
            float v_bias_sc = ((float)pz0 + (float)pz1 * 0.0625f + (float)pz2 * 0.00390625f) * pzs;
            int pvs_tot_exp = pvs_exp + vs_pre;
            int pz_tot_exp = pz_exp + vz_pre;
            __syncwarp();

            float l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo;
            df_mul_f32(l_run, l_run_lo, alpha, l_prev_hi, l_prev_lo);
            two_prod_f32(l_blk, beta, l_blk_hi, l_blk_lo);
            df_add_f32(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo);

            const float* v_base = v_raw + (int64_t)bhk * T_raw * D;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < n_chunks) {
                    int d = c * 32 + lane;
                    int32_t pv0 = 0, pv1 = 0;
                    for (int t4 = 0; t4 < ((rem_len + 3) >> 2); ++t4) {
                        int t0 = t4 * 4;
                        int32_t vv[4] = {0, 0, 0, 0};
                        for (int u = 0; u < 4; ++u) {
                            int tt = t0 + u;
                            int r_i = (rem_start + tt) - raw_start;
                            if (tt < rem_len && r_i >= 0 && r_i < T_raw) {
                                int32_t qv = 0;
                                if (s_vs[tt] > 0.0f) {
                                    float vr = __fdiv_rn(v_base[(int64_t)r_i * D + d] - s_vmin[tt], s_vs[tt]);
                                    if (!isfinite(vr)) vr = (vr > 0.0f) ? 15.0f : 0.0f;
                                    vr = fminf(15.0f, fmaxf(0.0f, vr));
                                    qv = (int32_t)rintf(vr);
                                }
                                vv[u] = qv - 8;
                            }
                        }
                        int32_t v4 = pack4_s8(vv[0], vv[1], vv[2], vv[3]);
                        pv0 = __dp4a(s_p0[t4], v4, pv0);
                        pv1 = __dp4a(s_p1[t4], v4, pv1);
                    }
                    float pv_int_sc = ((float)pv0 + (float)pv1 * 0.0625f) * s_sp;
                    float blk_o = reconstruct_pv_blk_f32(pv_int_sc, pvs_tot_exp, v_bias_sc, pz_tot_exp);
                    if (l_blk_hi > 0.0f) {
                        df_convex_merge(acc_o[c], alpha, blk_o, l_blk_hi, l_blk_lo);
                    }
                }
            }
            l_run = l_new_hi;
            l_run_lo = l_new_lo;
            m_run = m_new;
        }
    }

    if (lane == 0) {
        part_m[(int64_t)bhq * num_splits + sid] = m_run;
        part_l[(int64_t)bhq * num_splits + sid] = l_run;
        part_l_lo[(int64_t)bhq * num_splits + sid] = l_run_lo;
    }
    float* po_hi = part_o_hi + ((int64_t)bhq * num_splits + sid) * (6 * D);
    float* po_lo = part_o_lo + ((int64_t)bhq * num_splits + sid) * (6 * D);
    int*   po_ex = part_o_exp + ((int64_t)bhq * num_splits + sid) * (2 * D);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            int d = c * 32 + lane;
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                po_hi[k * D + d] = acc_o[c].hi[k];
                po_lo[k * D + d] = acc_o[c].lo[k];
            }
            po_ex[0 * D + d] = acc_o[c].hi_exp;
            po_ex[1 * D + d] = acc_o[c].lo_exp;
        }
    }
}

__global__ void flash_u8_kv_splitk_combine_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_l_lo,
    const float* __restrict__ part_o_hi,
    const float* __restrict__ part_o_lo,
    const int*   __restrict__ part_o_exp,
    float* __restrict__ OUT,
    int BHq, int num_splits, int D, float attn_scale
) {
    const int bhq = blockIdx.x;
    const int lane = threadIdx.x;
    if (bhq >= BHq) return;

    float eff_scale = attn_scale;
    int scale_shift = 0;
    compute_scale_shift_f32(attn_scale, eff_scale, scale_shift);

    const float* pm = part_m + (int64_t)bhq * num_splits;
    const float* pl = part_l + (int64_t)bhq * num_splits;
    const float* pl_lo = part_l_lo + (int64_t)bhq * num_splits;

    float m_tot = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        float ms = pm[s];
        if (pl[s] > 0.0f && isfinite(ms) && ms > m_tot) m_tot = ms;
    }
    float l_tot_hi = 0.0f, l_tot_lo = 0.0f;
    Exp2BandF32 acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) exp2band_zero(acc[c]);
    const int n_chunks = D >> 5;
    if (isfinite(m_tot)) {
        for (int s = 0; s < num_splits; ++s) {
            float ls = pl[s];
            if (ls > 0.0f && isfinite(pm[s])) {
                float w = expf(ldexpf(pm[s] - m_tot, scale_shift));
                float ls_hi, ls_lo;
                df_mul_f32(ls, pl_lo[s], w, ls_hi, ls_lo);
                df_add_f32(l_tot_hi, l_tot_lo, ls_hi, ls_lo, l_tot_hi, l_tot_lo);
                const float* po_h = part_o_hi + ((int64_t)bhq * num_splits + s) * (6 * D);
                const float* po_l = part_o_lo + ((int64_t)bhq * num_splits + s) * (6 * D);
                const int*   po_e = part_o_exp + ((int64_t)bhq * num_splits + s) * (2 * D);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (c < n_chunks) {
                        int d = c * 32 + lane;
                        Exp2BandF32 part;
                        #pragma unroll
                        for (int k = 0; k < 6; ++k) {
                            part.hi[k] = po_h[k * D + d];
                            part.lo[k] = po_l[k * D + d];
                        }
                        part.hi_exp = po_e[0 * D + d];
                        part.lo_exp = po_e[1 * D + d];
                        df_add_weighted(acc[c], part, w);
                    }
                }
            }
        }
    }
    float* out_ptr = OUT + (int64_t)bhq * D;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            out_ptr[c * 32 + lane] = (l_tot_hi > 0.0f) ? exp2band_finalize_f32(acc[c], l_tot_hi, l_tot_lo) : 0.0f;
        }
    }
}

struct SplitKScratchKey {
    int       dev_id;
    uintptr_t stream_id;
    bool operator==(const SplitKScratchKey& other) const {
        return dev_id == other.dev_id && stream_id == other.stream_id;
    }
};

struct SplitKScratchKeyHash {
    size_t operator()(const SplitKScratchKey& k) const {
        size_t h1 = std::hash<int>{}(k.dev_id);
        size_t h2 = std::hash<uintptr_t>{}(k.stream_id);
        return h1 ^ (h2 + static_cast<size_t>(0x9e3779b97f4a7c15ULL) + (h1 << 6) + (h1 >> 2));
    }
};

struct SplitKScratch {
    float* buf = nullptr;
    size_t cap_floats = 0;
};

static std::mutex& splitk_scratch_mutex() {
    static std::mutex mtx;
    return mtx;
}

static std::unordered_map<SplitKScratchKey, SplitKScratch, SplitKScratchKeyHash>&
splitk_scratch_map() {
    static std::unordered_map<SplitKScratchKey, SplitKScratch, SplitKScratchKeyHash> cache;
    return cache;
}

// Stream-isolated, thread-safe Split-K scratch buffer cache keyed by (dev_id, stream).
// Prevents concurrent CUDA streams on the same device from clobbering each other's
// part_m / part_l / part_o buffers.
static float* get_splitk_scratch(int dev_id, cudaStream_t stream, size_t need_floats) {
    std::lock_guard<std::mutex> lock(splitk_scratch_mutex());
    SplitKScratchKey key{dev_id, reinterpret_cast<uintptr_t>(stream)};
    SplitKScratch& sc = splitk_scratch_map()[key];
    if (sc.cap_floats < need_floats || sc.buf == nullptr) {
        if (sc.buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(sc.buf);
            sc.buf = nullptr;
            sc.cap_floats = 0;
        }
        size_t alloc_f = (need_floats * 3) / 2 + 4096;
        float* new_buf = nullptr;
        if (cudaMalloc(&new_buf, alloc_f * sizeof(float)) != cudaSuccess) {
            return nullptr;
        }
        sc.buf = new_buf;
        sc.cap_floats = alloc_f;
    }
    return sc.buf;
}

extern "C" {
void launch_flash_u8_kv_dp4a(
    const float* Q,
    const uint8_t* kb_q0, const uint8_t* kb_s, const void* kb_min,
    const uint8_t* kr_q0, const uint8_t* kr_q1, const uint8_t* kr_s,
    const uint8_t* v_q0, const uint8_t* v_s, const void* v_min,
    const float* k_raw, const float* v_raw,
    float* OUT,
    int B, int Hq, int Hk, int Tq, int nb, int raw_start, int T_raw, int total_tk, int D, int rd,
    int past_offset, int is_causal, float attn_scale, cudaStream_t stream
) {
    const int BHq = B * Hq;
    if (Tq == 1 && nb >= 16 && BHq <= 512) {
        int num_splits = nb / 4;
        if (num_splits > 64) num_splits = 64;
        if (num_splits < 4) num_splits = 4;
        while (num_splits > 4 && (BHq * num_splits) > 4096) num_splits >>= 1;
        int dev_id = 0;
        cudaGetDevice(&dev_id);
        size_t sz_ml = (size_t)BHq * num_splits;
        size_t sz_o  = sz_ml * (size_t)D;
        float* base = get_splitk_scratch(dev_id, stream, sz_ml * 3 + sz_o * 14);
        if (base != nullptr) {
            float* pm    = base;
            float* pl    = base + sz_ml;
            float* pl_lo = base + sz_ml * 2;
            float* po_hi = base + sz_ml * 3;
            float* po_lo = po_hi + sz_o * 6;
            int*   po_ex = reinterpret_cast<int*>(po_lo + sz_o * 6);
            dim3 block(32), grid(num_splits, BHq);
            flash_u8_kv_dp4a_splitk_kernel<<<grid, block, 0, stream>>>(
                Q, kb_q0, kb_s, reinterpret_cast<const float*>(kb_min),
                kr_q0, kr_q1, kr_s, v_q0, v_s, reinterpret_cast<const float*>(v_min),
                k_raw, v_raw, pm, pl, pl_lo, po_hi, po_lo, po_ex, B, Hq, Hk, nb, raw_start, T_raw, total_tk, D, rd,
                past_offset, is_causal, attn_scale, num_splits
            );
            flash_u8_kv_splitk_combine_kernel<<<dim3(BHq), dim3(32), 0, stream>>>(
                pm, pl, pl_lo, po_hi, po_lo, po_ex, OUT, BHq, num_splits, D, attn_scale
            );
            return;
        }
    }
    dim3 block(32), grid(Tq, BHq);
    flash_u8_kv_dp4a_kernel<<<grid, block, 0, stream>>>(
        Q, kb_q0, kb_s, reinterpret_cast<const float*>(kb_min),
        kr_q0, kr_q1, kr_s, v_q0, v_s, reinterpret_cast<const float*>(v_min),
        k_raw, v_raw, OUT, B, Hq, Hk, Tq, nb, raw_start, T_raw, total_tk, D, rd,
        past_offset, is_causal, attn_scale
    );
}

int allint4_flash_u8_abi_version() {
    return 3;
}
}
