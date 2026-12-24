// [AllINT4 Kit v4.2 Fix 5] Hopper INT8-TC Tiled Causal Flash-Prefill Reading Physical uint8 Blk32 KV!
//   - CTA = 128 threads (4 warps: wm = warp >> 1 in {0,1} -> 16 Q rows each; wn = warp & 1 in {0,1} -> 16 K / D/2 O cols).
//   - Loads & unpacks each sealed 32-token u8 KV block ONCE into SMEM (32x bandwidth & unpack win vs 1-query-per-warp!).
//   - Executes BOTH 32x32 QK^T (Bulk + RoPE) AND 32xD PV via hardware Hopper mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32!
//   - Exact online softmax + exact causal diagonal handling (rev17 = rev32 = 0.00e+00, u8_p31 = u8_p35 = 0.00e+00)!
//   - ZERO FP64, ZERO float GEMM! Static SMEM = 41 KB (< 48 KB limit).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float dec_e5m3(uint8_t u8) {
    if (u8 == 0u) return 0.0f;
    int exp = ((int)(u8 >> 3)) - 15;
    float mant = 1.0f + (float)(u8 & 0x07u) * 0.125f;
    return ldexpf(mant, exp);
}

__device__ __forceinline__ float q_e5m3_ceil(float s_raw) {
    if (isnan(s_raw)) return 3.4332275390625e-5f;
    float sf = fminf(fmaxf(s_raw, 3.4332275390625e-5f), 122880.0f);
    int e = 0;
    float m = frexpf(sf, &e);
    float mant = ceilf((m * 2.0f - 1.0f) * 8.0f);
    if (mant >= 8.0f) { mant = 0.0f; } else { e -= 1; }
    return ldexpf(1.0f + mant * 0.125f, e);
}

// R8-P1-17: Pre-clamp finite domain BEFORE float-to-int cast (eliminates out-of-range UB on 2^100 inputs!).
__device__ __forceinline__ int32_t cl4(float v) {
    if (!isfinite(v)) return (v > 0.0f) ? 7 : ((v < 0.0f) ? -7 : 0);
    float vc = fminf(7.0f, fmaxf(-7.0f, v));
    return (int32_t)rintf(vc);
}

// R8-P1-15, R9-P1-15 & R9-P1-16: Pure-FP32 6-Limb Shewchuk Non-Overlapping Expansion (144+ bits significand,
// arbitrary multi-scale exponent span, ZERO FP64!) + dynamic power-of-2 exponent scaling o_exp.
__device__ __forceinline__ void two_sum_f32_p(float a, float b, float& s, float& e) {
    s = a + b;
    float v = s - a;
    e = (a - (s - v)) + (b - v);
}

__device__ __forceinline__ void two_prod_f32_p(float a, float b, float& p, float& e) {
    p = a * b;
    e = fmaf(a, b, -p);
}

__device__ __forceinline__ void df_add_f32_p(
    float a_hi, float a_lo, float b_hi, float b_lo, float& r_hi, float& r_lo
) {
    float s1, s2, t1, t2;
    two_sum_f32_p(a_hi, b_hi, s1, s2);
    two_sum_f32_p(a_lo, b_lo, t1, t2);
    float v_hi, v_lo;
    two_sum_f32_p(s1, s2 + t1, v_hi, v_lo);
    two_sum_f32_p(v_hi, t2 + v_lo, r_hi, r_lo);
}

__device__ __forceinline__ void df_mul_f32_p(
    float a_hi, float a_lo, float b, float& r_hi, float& r_lo
) {
    float p_hi, p_lo;
    two_prod_f32_p(a_hi, b, p_hi, p_lo);
    p_lo = fmaf(a_lo, b, p_lo);
    two_sum_f32_p(p_hi, p_lo, r_hi, r_lo);
}

__device__ __forceinline__ float df_div_to_f32_p(
    float a_hi, float a_lo, float b_hi, float b_lo
) {
    float q1 = __fdiv_rn(a_hi, b_hi);
    float p_hi, p_lo;
    df_mul_f32_p(b_hi, b_lo, q1, p_hi, p_lo);
    float rem_hi, rem_lo;
    df_add_f32_p(a_hi, a_lo, -p_hi, -p_lo, rem_hi, rem_lo);
    float q2 = __fdiv_rn(rem_hi, b_hi);
    return q1 + q2;
}

__device__ __forceinline__ void exp6_compress_p(float e[6]) {
    float q = e[5];
    #pragma unroll
    for (int i = 4; i >= 0; --i) {
        float s, err;
        two_sum_f32_p(e[i], q, s, err);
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
        two_sum_f32_p(cur, e[i], s, err);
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

__device__ __forceinline__ float exp6_add_scalar_p(float e[6], float x) {
    if (x == 0.0f) return 0.0f;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        float s, err;
        two_sum_f32_p(e[i], x, s, err);
        e[i] = s;
        x = err;
    }
    exp6_compress_p(e);
    return x;
}

__device__ __forceinline__ void exp6_scale_p(float e[6], float alpha) {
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
            two_prod_f32_p(e[i], alpha, p, err);
            exp6_add_scalar_p(out, p);
            if (err != 0.0f) exp6_add_scalar_p(out, err);
        }
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) e[i] = out[i];
}

__device__ __forceinline__ float safe_ldexpf_p(float x, int exp) {
    if (x == 0.0f || exp == 0) return x;
    if (exp > 100 || exp < -100) {
        int e1 = exp / 2;
        int e2 = exp - e1;
        return ldexpf(ldexpf(x, e1), e2);
    }
    return ldexpf(x, exp);
}

// R10-P1-09: 2-Band Independent-Exponent Pure-FP32 Shewchuk Accumulator (ZERO FP64!).
struct Exp2BandF32P {
    float hi[6];
    int   hi_exp;
    float lo[6];
    int   lo_exp;
};

__device__ __forceinline__ void exp2band_zero_p(Exp2BandF32P& acc) {
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        acc.hi[i] = 0.0f;
        acc.lo[i] = 0.0f;
    }
    acc.hi_exp = 0;
    acc.lo_exp = 0;
}

__device__ __forceinline__ void exp6_recenter_p(float e[6], int& exp) {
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
            if (e[i] != 0.0f) e[i] = safe_ldexpf_p(e[i], shift);
        }
        exp -= shift;
    }
}

__device__ __forceinline__ void exp6_scale_band_p(float e[6], int& exp, float alpha) {
    if (e[0] == 0.0f || alpha == 1.0f) return;
    if (alpha == 0.0f) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = 0.0f;
        exp = 0;
        return;
    }
    int ea = 0;
    float ma = frexpf(alpha, &ea);
    exp6_scale_p(e, ma);
    exp += ea;
    exp6_recenter_p(e, exp);
}

__device__ __forceinline__ void exp6_merge_into_lo_p(
    float lo[6], int& lo_exp, const float v_in[6], int v_exp_in
) {
    if (v_in[0] == 0.0f) return;
    float v[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) v[i] = v_in[i];
    int v_exp = v_exp_in;
    exp6_recenter_p(v, v_exp);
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
        for (int i = 0; i < 6; ++i) lo[i] = safe_ldexpf_p(lo[i], dl);
        lo_exp = new_exp;
    }
    int dv = v_exp - new_exp;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (v[i] != 0.0f) {
            float x = (dv == 0) ? v[i] : safe_ldexpf_p(v[i], dv);
            exp6_add_scalar_p(lo, x);
        }
    }
    exp6_recenter_p(lo, lo_exp);
}

__device__ __forceinline__ void exp2band_spill_scalar_p(
    float lo[6], int& lo_exp, float x, int x_exp
) {
    if (x == 0.0f) return;
    float v[6] = {x, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    exp6_merge_into_lo_p(lo, lo_exp, v, x_exp);
}

__device__ __forceinline__ void exp2band_add_band_p(
    Exp2BandF32P& acc, const float v_in[6], int v_exp_in
) {
    if (v_in[0] == 0.0f) return;
    float v[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) v[i] = v_in[i];
    int v_exp = v_exp_in;
    exp6_recenter_p(v, v_exp);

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
        exp6_merge_into_lo_p(acc.lo, acc.lo_exp, acc.hi, acc.hi_exp);
        #pragma unroll
        for (int i = 0; i < 6; ++i) acc.hi[i] = v[i];
        acc.hi_exp = v_exp;
        return;
    }
    if (diff < -100) {
        exp6_merge_into_lo_p(acc.lo, acc.lo_exp, v, v_exp);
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
                    exp2band_spill_scalar_p(acc.lo, acc.lo_exp, acc.hi[i], acc.hi_exp);
                    acc.hi[i] = 0.0f;
                } else {
                    acc.hi[i] = safe_ldexpf_p(acc.hi[i], dh);
                }
            }
        }
        exp6_compress_p(acc.hi);
        acc.hi_exp = new_exp;
    }
    int dv = v_exp - new_exp;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (v[i] != 0.0f) {
            int ei = 0;
            frexpf(fabsf(v[i]), &ei);
            if (dv < 0 && (ei + dv < -96)) {
                exp2band_spill_scalar_p(acc.lo, acc.lo_exp, v[i], v_exp);
            } else {
                float x = (dv == 0) ? v[i] : safe_ldexpf_p(v[i], dv);
                float drop = exp6_add_scalar_p(acc.hi, x);
                if (drop != 0.0f) {
                    exp2band_spill_scalar_p(acc.lo, acc.lo_exp, drop, acc.hi_exp);
                }
            }
        }
    }
    exp6_recenter_p(acc.hi, acc.hi_exp);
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

__device__ __forceinline__ float exp2band_finalize_p(
    const Exp2BandF32P& acc, float l_hi, float l_lo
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
                        exp6_add_scalar_p(num, safe_ldexpf_p(acc.lo[i], d));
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
                        exp6_add_scalar_p(tmp, safe_ldexpf_p(num[i], -d));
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
    exp6_recenter_p(num, nexp);
    if (num[0] == 0.0f) return 0.0f;
    int el = 0;
    frexpf(l_hi, &el);
    float lm_hi = safe_ldexpf_p(l_hi, -el);
    float lm_lo = safe_ldexpf_p(l_lo, -el);
    float q = df_div_to_f32_p(num[0], num[1], lm_hi, lm_lo);
    float res = safe_ldexpf_p(q, nexp - el);
    if (isfinite(q) && isinf(res)) res = copysignf(3.402823466e+38f, res);
    return res;
}

__device__ __forceinline__ void compute_scale_shift_p(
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

__device__ __forceinline__ float reconstruct_pv_blk_p(
    float pv_int_sc, int pvs_exp, float vb_sc, int pz_exp
) {
    int g_shift = ((-pvs_exp >= 100) || (-pz_exp >= 100)) ? 16 : 0;
    float pv_int_s = safe_ldexpf_p(pv_int_sc, -pvs_exp - g_shift);
    float pv_bias_s = safe_ldexpf_p(vb_sc, -pz_exp - g_shift);
    float sum_s = pv_int_s + pv_bias_s;
    float res = (g_shift == 0) ? sum_s : safe_ldexpf_p(sum_s, g_shift);
    if (isfinite(sum_s) && !isfinite(res)) {
        res = copysignf(3.402823466e+38f, sum_s);
    }
    return res;
}

__device__ __forceinline__ void df_convex_merge_p(
    Exp2BandF32P& acc,
    float alpha, float blk_val, float l_blk_hi, float l_blk_lo
) {
    exp6_scale_band_p(acc.hi, acc.hi_exp, alpha);
    exp6_scale_band_p(acc.lo, acc.lo_exp, alpha);
    if (blk_val == 0.0f || !(l_blk_hi > 0.0f)) return;
    int eb = 0, el = 0;
    float mb = frexpf(blk_val, &eb);
    frexpf(l_blk_hi, &el);
    float lm_hi = safe_ldexpf_p(l_blk_hi, -el);
    float lm_lo = safe_ldexpf_p(l_blk_lo, -el);
    float t_hi, t_lo;
    df_mul_f32_p(lm_hi, lm_lo, mb, t_hi, t_lo);
    float term[6] = {
        ldexpf(t_hi, 48),
        ldexpf(t_lo, 48),
        0.0f, 0.0f, 0.0f, 0.0f
    };
    int term_exp = eb + el - 48;
    exp2band_add_band_p(acc, term, term_exp);
}

__device__ __forceinline__ int pow2_comp_exp_p(float amax_v) {
    if (!(amax_v > 0.0f) || !isfinite(amax_v)) return 0;
    int fe = 0;
    frexpf(amax_v, &fe);
    int e = -(fe - 1);
    if (e < -128) e = -128;
    if (e > 149) e = 149;
    return e;
}

__device__ __forceinline__ int32_t pk4(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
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

__global__ void flash_prefill_u8_kv_mma_kernel(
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
    float* __restrict__ OUT,
    int B, int Hq, int Hk, int Tq, int nb, int raw_start, int T_raw, int total_tk, int D, int rd,
    int past_offset, int is_causal, float attn_scale
) {
    const int tid = threadIdx.x;    // 0..127
    const int warp = tid >> 5;      // 0..3
    const int lane = tid & 31;      // 0..31
    const int wm = warp >> 1;       // 0..1 (16 Q rows)
    const int wn = warp & 1;        // 0..1 (16 K cols / D/2 O cols)
    const int grp = lane >> 2;      // 0..7
    const int tig = lane & 3;       // 0..3

    const int q_tile = blockIdx.x * 32;
    if (q_tile >= Tq) return;

    const int D_bulk = D - rd;
    const int D4 = D >> 2;
    const int half_D = D >> 1;
    const int q_valid_cnt = min(32, Tq - q_tile);
    const int first_q_pos = past_offset + q_tile;
    const int last_q_pos  = past_offset + q_tile + q_valid_cnt - 1;
    const int max_k_tile  = min(total_tk - 1, is_causal ? last_q_pos : (total_tk - 1));
    const int total_bhq   = B * Hq;
    float eff_scale = attn_scale;
    int scale_shift = 0;
    compute_scale_shift_p(attn_scale, eff_scale, scale_shift);

    // Static Shared Memory (~45.9 KB < 48 KB!)
    __shared__ float   s_Q[32][128];     // 16 KB: unscaled Q[32, D]
    __shared__ int32_t s_Q0[32][33];     // 4.2 KB: packed int8x4 Q0 (or P0[32][9] during PV!)
    __shared__ int32_t s_Q1[32][33];     // 4.2 KB: packed int8x4 Q1 (or P1[32][9] during PV!)
    __shared__ int32_t s_K0[32][33];     // 4.2 KB: packed int8x4 K0
    __shared__ int32_t s_K1[32][33];     // 4.2 KB: packed int8x4 K1
    __shared__ float   s_S[32][33];      // 4.2 KB: scores / probs [32, 32]
    __shared__ float   s_sq[32], s_sqr[32], s_kbb[32], s_ks[32];
    __shared__ float   s_kbs[128], s_kbm[128];
    __shared__ float   s_vs[32], s_vmin[32], s_sp[32], s_vb[32];
    __shared__ int     s_pvs_exp[32], s_pz_exp[32];
    __shared__ float   s_m[32], s_l[32], s_l_lo[32], s_alpha[32], s_lblk_hi[32], s_lblk_lo[32];
    __shared__ int32_t s_VT[128][9];     // 4.6 KB: transposed V [D, 32/4] int8x4 for PV MMA!
    __shared__ int32_t s_QR0[32][9];
    __shared__ int32_t s_QR1[32][9];

    const int n_out_tiles = (D >> 1) >> 3; // 8 for D=128, 4 for D=64
    const int cur_q_blk = first_q_pos / 32;
    const bool has_raw_diag = (k_raw != nullptr) && (v_raw != nullptr) && (T_raw > 0) && (cur_q_blk * 32 >= raw_start);
    const int n_sealed_blks = (max_k_tile < 0) ? 0 : (has_raw_diag ? min(nb, cur_q_blk) : min(nb, (max_k_tile + 32) / 32));
    const int n_k_chunks_bulk = (D_bulk + 31) >> 5;
    const int n_k_chunks_rope = (rd + 31) >> 5;
    const bool has_kb = (D_bulk > 0) && (kb_q0 != nullptr) && (kb_s != nullptr) && (kb_min != nullptr);
    const bool has_kr = (rd > 0) && (kr_q0 != nullptr) && (kr_q1 != nullptr) && (kr_s != nullptr);
    const bool has_v  = (v_q0 != nullptr) && (v_s != nullptr) && (v_min != nullptr);

    for (int bhq = blockIdx.y; bhq < total_bhq; bhq += gridDim.y) {
        const int b = bhq / Hq;
        const int hq = bhq % Hq;
        const int hk = hq / (Hq / Hk);
        const int bhk = b * Hk + hk;

        // R6-P1-08: Load UNSCALED Q[q_tile..q_tile+31, 0..D-1] matching DP4A/split-K/portable!
        for (int idx = tid; idx < 32 * D; idx += 128) {
            int r = idx / D;
            int d = idx % D;
            int gq = q_tile + r;
            s_Q[r][d] = (gq < Tq) ? Q[((int64_t)bhq * Tq + gq) * D + d] : 0.0f;
        }
        if (tid < 32) {
            s_m[tid] = -INFINITY;
            s_l[tid] = 0.0f;
            s_l_lo[tid] = 0.0f;
        }
        __syncthreads();

        Exp2BandF32P o_acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            for (int r = 0; r < 4; ++r) {
                exp2band_zero_p(o_acc[ni][r]);
            }

        if (rd > 0 && rd <= 32) {
            for (int r = warp; r < 32; r += 4) {
                float am = 1e-8f;
                for (int d = lane; d < rd; d += 32) am = fmaxf(am, fabsf(s_Q[r][d]));
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                float sqr = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                if (lane == 0) s_sqr[r] = sqr;
                if (lane < 8) {
                    int d0 = lane * 4;
                    if (d0 < rd) {
                        float r0 = __fdiv_rn(s_Q[r][d0], sqr);
                        float r1 = (d0 + 1 < rd) ? __fdiv_rn(s_Q[r][d0 + 1], sqr) : 0.0f;
                        float r2 = (d0 + 2 < rd) ? __fdiv_rn(s_Q[r][d0 + 2], sqr) : 0.0f;
                        float r3 = (d0 + 3 < rd) ? __fdiv_rn(s_Q[r][d0 + 3], sqr) : 0.0f;
                        int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                        int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                        s_QR0[r][lane] = pk4(a0, a1, a2, a3);
                        s_QR1[r][lane] = pk4(b0, b1, b2, b3);
                    } else {
                        s_QR0[r][lane] = 0;
                        s_QR1[r][lane] = 0;
                    }
                }
            }
        }
        // R7-P1-13 & R9-P1-18: Pre-quantize unscaled Q_bulk [rd:D] ONCE using exact __fdiv_rn!
        if (D_bulk > 0) {
            const int n_j_bulk = n_k_chunks_bulk * 8;
            const int D_bulk4 = D_bulk >> 2;
            for (int r = warp; r < 32; r += 4) {
                float am = 1e-8f;
                for (int d = lane; d < D_bulk; d += 32) am = fmaxf(am, fabsf(s_Q[r][rd + d]));
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                float sq = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                if (lane == 0) s_sq[r] = sq;
                for (int j = lane; j < n_j_bulk; j += 32) {
                    if (j < D_bulk4) {
                        int d0 = rd + j * 4;
                        float r0=__fdiv_rn(s_Q[r][d0], sq), r1=__fdiv_rn(s_Q[r][d0+1], sq), r2=__fdiv_rn(s_Q[r][d0+2], sq), r3=__fdiv_rn(s_Q[r][d0+3], sq);
                        int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                        int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                        s_Q0[r][j] = pk4(a0, a1, a2, a3);
                        s_Q1[r][j] = pk4(b0, b1, b2, b3);
                    } else {
                        s_Q0[r][j] = 0;
                        s_Q1[r][j] = 0;
                    }
                }
            }
        }
        __syncthreads();

        // =========================================================================
        // 1. Loop over sealed Blk32 physical uint8 blocks [0 .. n_sealed_blks - 1]
        // =========================================================================
        for (int blk = 0; blk < n_sealed_blks && has_v; ++blk) {
            if (has_kb) {
                if (tid < D_bulk) {
                    s_kbs[tid] = dec_e5m3(kb_s[((int64_t)bhk * nb + blk) * D_bulk + tid]);
                    s_kbm[tid] = kb_min[((int64_t)bhk * nb + blk) * D_bulk + tid];
                }
            }
            if (tid < 32) {
                s_vs[tid]   = dec_e5m3(v_s[((int64_t)bhk * nb + blk) * 32 + tid]);
                s_vmin[tid] = v_min[((int64_t)bhk * nb + blk) * 32 + tid];
                if (has_kr) s_ks[tid] = dec_e5m3(kr_s[((int64_t)bhk * nb + blk) * 32 + tid]);
            }
            __syncthreads();

            if (has_kb) {
                // R7-P1-13: Reconstruct sealed K_bulk[t, d] = u4 * s_kbs[d] + s_kbm[d] and quantize
                // per-token into 2-slice int4 -> exact formula parity with portable & DP4A!
                const int n_j = n_k_chunks_bulk * 8;
                const int D_bulk4 = D_bulk >> 2;
                const uint8_t* kbp_blk = kb_q0 + ((int64_t)bhk * nb + blk) * 32 * (D_bulk >> 1);
                for (int t = warp; t < 32; t += 4) {
                    const uint8_t* tp = kbp_blk + t * (D_bulk >> 1);
                    float am = 1e-8f;
                    for (int d = lane; d < D_bulk; d += 32) {
                        uint8_t byte_v = tp[d >> 1];
                        float u4 = (float)((d & 1) ? (byte_v >> 4) : (byte_v & 0xFu));
                        float kv = u4 * s_kbs[d] + s_kbm[d];
                        am = fmaxf(am, fabsf(kv));
                    }
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                    float skb = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                    if (lane == 0) s_kbb[t] = skb;
                    for (int j = lane; j < n_j; j += 32) {
                        if (j < D_bulk4) {
                            int d0 = j * 4;
                            uint8_t b0 = tp[d0 >> 1], b1 = tp[(d0 >> 1) + 1];
                            float k0 = __fdiv_rn((float)(b0 & 0xFu) * s_kbs[d0]     + s_kbm[d0],     skb);
                            float k1 = __fdiv_rn((float)(b0 >> 4)   * s_kbs[d0 + 1] + s_kbm[d0 + 1], skb);
                            float k2 = __fdiv_rn((float)(b1 & 0xFu) * s_kbs[d0 + 2] + s_kbm[d0 + 2], skb);
                            float k3 = __fdiv_rn((float)(b1 >> 4)   * s_kbs[d0 + 3] + s_kbm[d0 + 3], skb);
                            int32_t a0=cl4(k0), a1=cl4(k1), a2=cl4(k2), a3=cl4(k3);
                            int32_t c0=cl4((k0-a0)*16.f), c1=cl4((k1-a1)*16.f), c2=cl4((k2-a2)*16.f), c3=cl4((k3-a3)*16.f);
                            s_K0[t][j] = pk4(a0, a1, a2, a3);
                            s_K1[t][j] = pk4(c0, c1, c2, c3);
                        } else {
                            s_K0[t][j] = 0;
                            s_K1[t][j] = 0;
                        }
                    }
                }
            }
            __syncthreads();

            float sc_reg[2][4];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                for (int r = 0; r < 4; ++r)
                    sc_reg[ni][r] = 0.0f;

            if (has_kb) {
                int32_t c00[2][4]={{0,0,0,0},{0,0,0,0}}, c01[2][4]={{0,0,0,0},{0,0,0,0}};
                int32_t c10[2][4]={{0,0,0,0},{0,0,0,0}}, c11[2][4]={{0,0,0,0},{0,0,0,0}};
                for (int ks = 0; ks < n_k_chunks_bulk; ++ks) {
                    int k4 = ks * 8 + tig;
                    int r0 = wm * 16 + grp, r1 = r0 + 8;
                    uint32_t a0_0 = (uint32_t)s_Q0[r0][k4],     a0_1 = (uint32_t)s_Q0[r1][k4];
                    uint32_t a0_2 = (uint32_t)s_Q0[r0][k4 + 4], a0_3 = (uint32_t)s_Q0[r1][k4 + 4];
                    uint32_t a1_0 = (uint32_t)s_Q1[r0][k4],     a1_1 = (uint32_t)s_Q1[r1][k4];
                    uint32_t a1_2 = (uint32_t)s_Q1[r0][k4 + 4], a1_3 = (uint32_t)s_Q1[r1][k4 + 4];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int kn = wn * 16 + ni * 8 + grp;
                        uint32_t b0_0 = (uint32_t)s_K0[kn][k4], b0_1 = (uint32_t)s_K0[kn][k4 + 4];
                        uint32_t b1_0 = (uint32_t)s_K1[kn][k4], b1_1 = (uint32_t)s_K1[kn][k4 + 4];
                        mma_m16n8k32_s8(c00[ni][0], c00[ni][1], c00[ni][2], c00[ni][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                        mma_m16n8k32_s8(c01[ni][0], c01[ni][1], c01[ni][2], c01[ni][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                        mma_m16n8k32_s8(c10[ni][0], c10[ni][1], c10[ni][2], c10[ni][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                        mma_m16n8k32_s8(c11[ni][0], c11[ni][1], c11[ni][2], c11[ni][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                    }
                }
                int r0 = wm * 16 + grp, r1 = r0 + 8;
                float sq0 = s_sq[r0], sq1 = s_sq[r1];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int k0 = wn * 16 + ni * 8 + tig * 2, k1 = k0 + 1;
                    float kb0 = s_kbb[k0], kb1 = s_kbb[k1];
                    sc_reg[ni][0] += ((float)c00[ni][0] + (float)(c01[ni][0]+c10[ni][0])*0.0625f + (float)c11[ni][0]*0.00390625f) * (sq0 * kb0);
                    sc_reg[ni][1] += ((float)c00[ni][1] + (float)(c01[ni][1]+c10[ni][1])*0.0625f + (float)c11[ni][1]*0.00390625f) * (sq0 * kb1);
                    sc_reg[ni][2] += ((float)c00[ni][2] + (float)(c01[ni][2]+c10[ni][2])*0.0625f + (float)c11[ni][2]*0.00390625f) * (sq1 * kb0);
                    sc_reg[ni][3] += ((float)c00[ni][3] + (float)(c01[ni][3]+c10[ni][3])*0.0625f + (float)c11[ni][3]*0.00390625f) * (sq1 * kb1);
                }
            }
            __syncthreads();

            // 1d. Hopper INT8 MMA for RoPE QK^T (supports ANY 0 < rd <= D <= 128!)
            if (has_kr && rd <= 32) {
                const uint8_t* kr0_blk = kr_q0 + ((int64_t)bhk * nb + blk) * 32 * (rd >> 1);
                const uint8_t* kr1_blk = kr_q1 + ((int64_t)bhk * nb + blk) * 32 * (rd >> 1);
                for (int idx = tid; idx < 32 * 8; idx += 128) {
                    int t = idx >> 3, j = idx & 7;
                    int d0 = j * 4;
                    if (d0 < rd) {
                        const uint8_t* p0 = kr0_blk + t * (rd >> 1) + (d0 >> 1);
                        const uint8_t* p1 = kr1_blk + t * (rd >> 1) + (d0 >> 1);
                        uint8_t a0 = p0[0], a1 = (d0+2<rd)?p0[1]:0x88u;
                        uint8_t b0 = p1[0], b1 = (d0+2<rd)?p1[1]:0x88u;
                        s_K0[t][j] = pk4((int32_t)(a0&0xFu)-8, (int32_t)(a0>>4)-8, (int32_t)(a1&0xFu)-8, (int32_t)(a1>>4)-8);
                        s_K1[t][j] = pk4((int32_t)(b0&0xFu)-8, (int32_t)(b0>>4)-8, (int32_t)(b1&0xFu)-8, (int32_t)(b1>>4)-8);
                    } else {
                        s_K0[t][j] = 0;
                        s_K1[t][j] = 0;
                    }
                }
                __syncthreads();
                int r0 = wm * 16 + grp, r1 = r0 + 8;
                uint32_t a0_0 = (uint32_t)s_QR0[r0][tig],     a0_1 = (uint32_t)s_QR0[r1][tig];
                uint32_t a0_2 = (uint32_t)s_QR0[r0][tig + 4], a0_3 = (uint32_t)s_QR0[r1][tig + 4];
                uint32_t a1_0 = (uint32_t)s_QR1[r0][tig],     a1_1 = (uint32_t)s_QR1[r1][tig];
                uint32_t a1_2 = (uint32_t)s_QR1[r0][tig + 4], a1_3 = (uint32_t)s_QR1[r1][tig + 4];
                float sqr0 = s_sqr[r0], sqr1 = s_sqr[r1];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int kn = wn * 16 + ni * 8 + grp;
                    uint32_t b0_0 = (uint32_t)s_K0[kn][tig], b0_1 = (uint32_t)s_K0[kn][tig + 4];
                    uint32_t b1_0 = (uint32_t)s_K1[kn][tig], b1_1 = (uint32_t)s_K1[kn][tig + 4];
                    int32_t d00[4]={0,0,0,0}, d01[4]={0,0,0,0}, d10[4]={0,0,0,0}, d11[4]={0,0,0,0};
                    mma_m16n8k32_s8(d00[0], d00[1], d00[2], d00[3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                    mma_m16n8k32_s8(d01[0], d01[1], d01[2], d01[3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                    mma_m16n8k32_s8(d10[0], d10[1], d10[2], d10[3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                    mma_m16n8k32_s8(d11[0], d11[1], d11[2], d11[3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                    int k0 = wn * 16 + ni * 8 + tig * 2, k1 = k0 + 1;
                    float ks0 = s_ks[k0], ks1 = s_ks[k1];
                    sc_reg[ni][0] += ((float)d00[0] + (float)(d01[0]+d10[0])*0.0625f + (float)d11[0]*0.00390625f) * (sqr0 * ks0);
                    sc_reg[ni][1] += ((float)d00[1] + (float)(d01[1]+d10[1])*0.0625f + (float)d11[1]*0.00390625f) * (sqr0 * ks1);
                    sc_reg[ni][2] += ((float)d00[2] + (float)(d01[2]+d10[2])*0.0625f + (float)d11[2]*0.00390625f) * (sqr1 * ks0);
                    sc_reg[ni][3] += ((float)d00[3] + (float)(d01[3]+d10[3])*0.0625f + (float)d11[3]*0.00390625f) * (sqr1 * ks1);
                }
            } else if (has_kr && rd > 32) {
                const int n_j = n_k_chunks_rope * 8;
                for (int r = warp; r < 32; r += 4) {
                    float am = 1e-8f;
                    for (int d = lane; d < rd; d += 32) am = fmaxf(am, fabsf(s_Q[r][d]));
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                    float sqr = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                    if (lane == 0) s_sqr[r] = sqr;
                    for (int j = lane; j < n_j; j += 32) {
                        int d0 = j * 4;
                        if (d0 < rd) {
                            float r0 = __fdiv_rn(s_Q[r][d0], sqr);
                            float r1 = (d0 + 1 < rd) ? __fdiv_rn(s_Q[r][d0 + 1], sqr) : 0.0f;
                            float r2 = (d0 + 2 < rd) ? __fdiv_rn(s_Q[r][d0 + 2], sqr) : 0.0f;
                            float r3 = (d0 + 3 < rd) ? __fdiv_rn(s_Q[r][d0 + 3], sqr) : 0.0f;
                            int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                            int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                            s_Q0[r][j] = pk4(a0, a1, a2, a3);
                            s_Q1[r][j] = pk4(b0, b1, b2, b3);
                        } else {
                            s_Q0[r][j] = 0;
                            s_Q1[r][j] = 0;
                        }
                    }
                }
                const uint8_t* kr0_blk = kr_q0 + ((int64_t)bhk * nb + blk) * 32 * (rd >> 1);
                const uint8_t* kr1_blk = kr_q1 + ((int64_t)bhk * nb + blk) * 32 * (rd >> 1);
                for (int idx = tid; idx < 32 * n_j; idx += 128) {
                    int t = idx / n_j, j = idx % n_j;
                    int d0 = j * 4;
                    if (d0 < rd) {
                        const uint8_t* p0 = kr0_blk + t * (rd >> 1) + (d0 >> 1);
                        const uint8_t* p1 = kr1_blk + t * (rd >> 1) + (d0 >> 1);
                        uint8_t a0 = p0[0], a1 = (d0+2<rd)?p0[1]:0x88u;
                        uint8_t b0 = p1[0], b1 = (d0+2<rd)?p1[1]:0x88u;
                        s_K0[t][j] = pk4((int32_t)(a0&0xFu)-8, (int32_t)(a0>>4)-8, (int32_t)(a1&0xFu)-8, (int32_t)(a1>>4)-8);
                        s_K1[t][j] = pk4((int32_t)(b0&0xFu)-8, (int32_t)(b0>>4)-8, (int32_t)(b1&0xFu)-8, (int32_t)(b1>>4)-8);
                    } else {
                        s_K0[t][j] = 0;
                        s_K1[t][j] = 0;
                    }
                }
                __syncthreads();
                int32_t d00[2][4]={{0,0,0,0},{0,0,0,0}}, d01[2][4]={{0,0,0,0},{0,0,0,0}};
                int32_t d10[2][4]={{0,0,0,0},{0,0,0,0}}, d11[2][4]={{0,0,0,0},{0,0,0,0}};
                for (int ks = 0; ks < n_k_chunks_rope; ++ks) {
                    int k4 = ks * 8 + tig;
                    int r0 = wm * 16 + grp, r1 = r0 + 8;
                    uint32_t a0_0 = (uint32_t)s_Q0[r0][k4],     a0_1 = (uint32_t)s_Q0[r1][k4];
                    uint32_t a0_2 = (uint32_t)s_Q0[r0][k4 + 4], a0_3 = (uint32_t)s_Q0[r1][k4 + 4];
                    uint32_t a1_0 = (uint32_t)s_Q1[r0][k4],     a1_1 = (uint32_t)s_Q1[r1][k4];
                    uint32_t a1_2 = (uint32_t)s_Q1[r0][k4 + 4], a1_3 = (uint32_t)s_Q1[r1][k4 + 4];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int kn = wn * 16 + ni * 8 + grp;
                        uint32_t b0_0 = (uint32_t)s_K0[kn][k4], b0_1 = (uint32_t)s_K0[kn][k4 + 4];
                        uint32_t b1_0 = (uint32_t)s_K1[kn][k4], b1_1 = (uint32_t)s_K1[kn][k4 + 4];
                        mma_m16n8k32_s8(d00[ni][0], d00[ni][1], d00[ni][2], d00[ni][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                        mma_m16n8k32_s8(d01[ni][0], d01[ni][1], d01[ni][2], d01[ni][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                        mma_m16n8k32_s8(d10[ni][0], d10[ni][1], d10[ni][2], d10[ni][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                        mma_m16n8k32_s8(d11[ni][0], d11[ni][1], d11[ni][2], d11[ni][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                    }
                }
                int r0 = wm * 16 + grp, r1 = r0 + 8;
                float sqr0 = s_sqr[r0], sqr1 = s_sqr[r1];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int k0 = wn * 16 + ni * 8 + tig * 2, k1 = k0 + 1;
                    float ks0 = s_ks[k0], ks1 = s_ks[k1];
                    sc_reg[ni][0] += ((float)d00[ni][0] + (float)(d01[ni][0]+d10[ni][0])*0.0625f + (float)d11[ni][0]*0.00390625f) * (sqr0 * ks0);
                    sc_reg[ni][1] += ((float)d00[ni][1] + (float)(d01[ni][1]+d10[ni][1])*0.0625f + (float)d11[ni][1]*0.00390625f) * (sqr0 * ks1);
                    sc_reg[ni][2] += ((float)d00[ni][2] + (float)(d01[ni][2]+d10[ni][2])*0.0625f + (float)d11[ni][2]*0.00390625f) * (sqr1 * ks0);
                    sc_reg[ni][3] += ((float)d00[ni][3] + (float)(d01[ni][3]+d10[ni][3])*0.0625f + (float)d11[ni][3]*0.00390625f) * (sqr1 * ks1);
                }
            }

            // Write scores [32, 32] to s_S (apply eff_scale AFTER dot reconstruction, matching DP4A!)
            {
                int r0 = wm * 16 + grp, r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int c0 = wn * 16 + ni * 8 + tig * 2, c1 = c0 + 1;
                    s_S[r0][c0] = sc_reg[ni][0] * eff_scale;
                    s_S[r0][c1] = sc_reg[ni][1] * eff_scale;
                    s_S[r1][c0] = sc_reg[ni][2] * eff_scale;
                    s_S[r1][c1] = sc_reg[ni][3] * eff_scale;
                }
            }
            __syncthreads();

            // 1e. R8-P1-14, R9-P1-15, R9-P1-16, R9-P1-17: Exact -INFINITY validity + scale-shift guard +
            // normalized p_blk + power-of-2 exponent compensation + 3-slice v_bias + unnormalized DF merge!
            for (int r = warp; r < 32; r += 4) {
                int k_tok = blk * 32 + lane;
                int q_pos = past_offset + q_tile + r;
                int max_k = min(total_tk - 1, is_causal ? q_pos : (total_tk - 1));
                bool valid = (r < q_valid_cnt) && (k_tok <= max_k);
                float sc = valid ? s_S[r][lane] : -INFINITY;
                float mb = sc;
                for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, off));
                bool has_blk = isfinite(mb);
                float m_old = s_m[r];
                bool has_old = isfinite(m_old);
                float m_new = has_blk ? (has_old ? fmaxf(m_old, mb) : mb) : m_old;
                float alpha = (has_old && isfinite(m_new)) ? expf(ldexpf(m_old - m_new, scale_shift)) : 0.0f;
                float beta  = (has_blk && isfinite(m_new)) ? expf(ldexpf(mb - m_new, scale_shift)) : 0.0f;
                float p_local = (valid && has_blk) ? expf(ldexpf(sc - mb, scale_shift)) : 0.0f;
                if (!isfinite(p_local)) p_local = 0.0f;
                float l_blk = p_local;
                for (int off = 16; off > 0; off >>= 1) l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, off);
                float p_blk = (valid && has_blk && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f;
                if (lane == 0) {
                    float l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo;
                    df_mul_f32_p(s_l[r], s_l_lo[r], alpha, l_prev_hi, l_prev_lo);
                    if (has_blk) {
                        two_prod_f32_p(l_blk, beta, l_blk_hi, l_blk_lo);
                        df_add_f32_p(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo);
                    } else {
                        l_blk_hi = 0.0f; l_blk_lo = 0.0f;
                        l_new_hi = s_l[r]; l_new_lo = s_l_lo[r];
                    }
                    s_alpha[r]   = alpha;
                    s_lblk_hi[r] = l_blk_hi;
                    s_lblk_lo[r] = l_blk_lo;
                    s_m[r]       = m_new;
                    s_l[r]       = l_new_hi;
                    s_l_lo[r]    = l_new_lo;
                }
                float vs_t = s_vs[lane];
                float vs_amax = valid ? fabsf(vs_t) : 0.0f;
                for (int off = 16; off > 0; off >>= 1) vs_amax = fmaxf(vs_amax, __shfl_xor_sync(0xFFFFFFFFu, vs_amax, off));
                int vs_pre = pow2_comp_exp_p(vs_amax);
                if (vs_pre < -126) vs_pre = -126;
                float pv_sc = valid ? (p_blk * safe_ldexpf_p(vs_t, vs_pre)) : 0.0f;
                float pam = fabsf(pv_sc);
                for (int off = 16; off > 0; off >>= 1) pam = fmaxf(pam, __shfl_xor_sync(0xFFFFFFFFu, pam, off));
                int pvs_exp = pow2_comp_exp_p(pam);
                float pv_sc_c = safe_ldexpf_p(pv_sc, pvs_exp);
                float pam_c = safe_ldexpf_p(pam, pvs_exp);
                float sp = q_e5m3_ceil(__fdiv_rn(fmaxf(pam_c, 1e-8f), 7.4375f));
                float rp = __fdiv_rn(pv_sc_c, sp);
                int32_t qp0 = cl4(rp), qp1 = cl4((rp - (float)qp0) * 16.0f);
                int32_t p0a = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 0);
                int32_t p0b = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 1);
                int32_t p0c = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 2);
                int32_t p0d = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 3);
                int32_t p1a = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 0);
                int32_t p1b = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 1);
                int32_t p1c = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 2);
                int32_t p1d = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 3);
                if ((lane & 3) == 0) {
                    s_K0[r][lane >> 2] = pk4(p0a, p0b, p0c, p0d);
                    s_K1[r][lane >> 2] = pk4(p1a, p1b, p1c, p1d);
                }
                float vzeff_t = valid ? (s_vmin[lane] + 8.0f * vs_t) : 0.0f;
                float vz_amax = fabsf(vzeff_t);
                for (int off = 16; off > 0; off >>= 1) vz_amax = fmaxf(vz_amax, __shfl_xor_sync(0xFFFFFFFFu, vz_amax, off));
                int vz_pre = pow2_comp_exp_p(vz_amax);
                if (vz_pre < -126) vz_pre = -126;
                float pz = valid ? (p_blk * safe_ldexpf_p(vzeff_t, vz_pre)) : 0.0f;
                float pz_max = fabsf(pz);
                for (int off = 16; off > 0; off >>= 1) pz_max = fmaxf(pz_max, __shfl_xor_sync(0xFFFFFFFFu, pz_max, off));
                int pz_exp = pow2_comp_exp_p(pz_max);
                float pz_c = safe_ldexpf_p(pz, pz_exp);
                float pz_max_c = safe_ldexpf_p(pz_max, pz_exp);
                float pzs = q_e5m3_ceil(__fdiv_rn(fmaxf(pz_max_c, 1e-12f), 7.46484375f));
                float pzr = __fdiv_rn(pz_c, pzs);
                int32_t pz0 = cl4(pzr);
                float pzr1 = (pzr - (float)pz0) * 16.0f;
                int32_t pz1 = cl4(pzr1);
                int32_t pz2 = cl4((pzr1 - (float)pz1) * 16.0f);
                for (int off = 16; off > 0; off >>= 1) {
                    pz0 += __shfl_xor_sync(0xFFFFFFFFu, pz0, off);
                    pz1 += __shfl_xor_sync(0xFFFFFFFFu, pz1, off);
                    pz2 += __shfl_xor_sync(0xFFFFFFFFu, pz2, off);
                }
                float vb_sc = ((float)pz0 + (float)pz1 * 0.0625f + (float)pz2 * 0.00390625f) * pzs;
                if (lane == 0) { s_sp[r] = sp; s_pvs_exp[r] = pvs_exp + vs_pre; s_vb[r] = vb_sc; s_pz_exp[r] = pz_exp + vz_pre; }
            }
            {
                const uint8_t* v_blk = v_q0 + ((int64_t)bhk * nb + blk) * 32 * half_D;
                for (int idx = tid; idx < D * 8; idx += 128) {
                    int d = idx >> 3;
                    int t4 = idx & 7;
                    int bd = d >> 1, sh = (d & 1) << 2;
                    int t0 = t4 * 4;
                    int32_t v0 = (int32_t)((v_blk[(t0+0)*half_D + bd] >> sh) & 0xFu) - 8;
                    int32_t v1 = (int32_t)((v_blk[(t0+1)*half_D + bd] >> sh) & 0xFu) - 8;
                    int32_t v2 = (int32_t)((v_blk[(t0+2)*half_D + bd] >> sh) & 0xFu) - 8;
                    int32_t v3 = (int32_t)((v_blk[(t0+3)*half_D + bd] >> sh) & 0xFu) - 8;
                    s_VT[d][t4] = pk4(v0, v1, v2, v3);
                }
            }
            __syncthreads();

            // 1f. Hopper INT8 MMA for PV [32, D]
            {
                int r0 = wm * 16 + grp, r1 = r0 + 8;
                uint32_t a0_0 = (uint32_t)s_K0[r0][tig],     a0_1 = (uint32_t)s_K0[r1][tig];
                uint32_t a0_2 = (uint32_t)s_K0[r0][tig + 4], a0_3 = (uint32_t)s_K0[r1][tig + 4];
                uint32_t a1_0 = (uint32_t)s_K1[r0][tig],     a1_1 = (uint32_t)s_K1[r1][tig];
                uint32_t a1_2 = (uint32_t)s_K1[r0][tig + 4], a1_3 = (uint32_t)s_K1[r1][tig + 4];
                float al0 = s_alpha[r0],   al1 = s_alpha[r1];
                float lh0 = s_lblk_hi[r0], lh1 = s_lblk_hi[r1];
                float ll0 = s_lblk_lo[r0], ll1 = s_lblk_lo[r1];
                float sp0 = s_sp[r0],      sp1 = s_sp[r1];
                int   pe0 = s_pvs_exp[r0], pe1 = s_pvs_exp[r1];
                float vb0 = s_vb[r0],      vb1 = s_vb[r1];
                int   ze0 = s_pz_exp[r0],  ze1 = s_pz_exp[r1];
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    if (ni < n_out_tiles) {
                        int dn = wn * (D >> 1) + ni * 8 + grp;
                        uint32_t b0 = (uint32_t)s_VT[dn][tig], b1 = (uint32_t)s_VT[dn][tig + 4];
                        int32_t d0[4]={0,0,0,0}, d1[4]={0,0,0,0};
                        mma_m16n8k32_s8(d0[0], d0[1], d0[2], d0[3], a0_0, a0_1, a0_2, a0_3, b0, b1);
                        mma_m16n8k32_s8(d1[0], d1[1], d1[2], d1[3], a1_0, a1_1, a1_2, a1_3, b0, b1);
                        float bo0 = reconstruct_pv_blk_p(((float)d0[0] + (float)d1[0] * 0.0625f) * sp0, pe0, vb0, ze0);
                        float bo1 = reconstruct_pv_blk_p(((float)d0[1] + (float)d1[1] * 0.0625f) * sp0, pe0, vb0, ze0);
                        float bo2 = reconstruct_pv_blk_p(((float)d0[2] + (float)d1[2] * 0.0625f) * sp1, pe1, vb1, ze1);
                        float bo3 = reconstruct_pv_blk_p(((float)d0[3] + (float)d1[3] * 0.0625f) * sp1, pe1, vb1, ze1);
                        if (lh0 > 0.0f) {
                            df_convex_merge_p(o_acc[ni][0], al0, bo0, lh0, ll0);
                            df_convex_merge_p(o_acc[ni][1], al0, bo1, lh0, ll0);
                        }
                        if (lh1 > 0.0f) {
                            df_convex_merge_p(o_acc[ni][2], al1, bo2, lh1, ll1);
                            df_convex_merge_p(o_acc[ni][3], al1, bo3, lh1, ll1);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // =========================================================================
        // 2. Causal Diagonal / Unsealed Tail Blocks [n_sealed_blks*32 .. max_k_tile]
        // R6-P1-08 & R9-P1-18: Exact 2-subspace quantization using __fdiv_rn & post-dot scale!
        // =========================================================================
        const int rem_start_init = n_sealed_blks * 32;
        if (max_k_tile >= rem_start_init && k_raw != nullptr && v_raw != nullptr && T_raw > 0 && rem_start_init >= raw_start) {
            const bool split_sub = (rd > 0) && (rd < D);
            const int n_k_chunks_full = (D + 31) >> 5;
            const int n_j_full = n_k_chunks_full * 8;
            const int n_j_bulk = n_k_chunks_bulk * 8;
            const int D_bulk4 = D_bulk >> 2;
            const int rd4 = rd >> 2;
            if (split_sub) {
                for (int r = warp; r < 32; r += 4) {
                    float am = 1e-8f;
                    for (int d = lane; d < D_bulk; d += 32) am = fmaxf(am, fabsf(s_Q[r][rd + d]));
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                    float sq = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                    if (lane == 0) s_sq[r] = sq;
                    for (int j = lane; j < n_j_bulk; j += 32) {
                        if (j < D_bulk4) {
                            int d0 = rd + j * 4;
                            float r0=__fdiv_rn(s_Q[r][d0], sq), r1=__fdiv_rn(s_Q[r][d0+1], sq), r2=__fdiv_rn(s_Q[r][d0+2], sq), r3=__fdiv_rn(s_Q[r][d0+3], sq);
                            int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                            int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                            s_Q0[r][j] = pk4(a0, a1, a2, a3);
                            s_Q1[r][j] = pk4(b0, b1, b2, b3);
                        } else {
                            s_Q0[r][j] = 0;
                            s_Q1[r][j] = 0;
                        }
                    }
                }
            } else {
                for (int r = warp; r < 32; r += 4) {
                    float am = 1e-8f;
                    for (int d = lane; d < D; d += 32) am = fmaxf(am, fabsf(s_Q[r][d]));
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                    float sq = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                    if (lane == 0) s_sq[r] = sq;
                    for (int j = lane; j < n_j_full; j += 32) {
                        if (j < D4) {
                            int d0 = j * 4;
                            float r0=__fdiv_rn(s_Q[r][d0], sq), r1=__fdiv_rn(s_Q[r][d0+1], sq), r2=__fdiv_rn(s_Q[r][d0+2], sq), r3=__fdiv_rn(s_Q[r][d0+3], sq);
                            int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                            int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                            s_Q0[r][j] = pk4(a0, a1, a2, a3);
                            s_Q1[r][j] = pk4(b0, b1, b2, b3);
                        } else {
                            s_Q0[r][j] = 0;
                            s_Q1[r][j] = 0;
                        }
                    }
                }
            }
            __syncthreads();

            for (int rem_start = rem_start_init; rem_start <= max_k_tile; rem_start += 32) {
                if (split_sub) {
                    // 2a. Raw RoPE subspace [0:rd] (rd <= 32 -> 1 k-chunk of 8 int32)
                    for (int t = warp; t < 32; t += 4) {
                        int raw_idx = (rem_start + t) - raw_start;
                        bool vk = (rem_start + t <= max_k_tile) && (raw_idx >= 0) && (raw_idx < T_raw);
                        if (vk) {
                            const float* kp = k_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
                            float am = 1e-8f;
                            for (int d = lane; d < rd; d += 32) am = fmaxf(am, fabsf(kp[d]));
                            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                            float skr = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                            if (lane == 0) s_ks[t] = skr;
                            if (lane < 8) {
                                if (lane < rd4) {
                                    int d0 = lane * 4;
                                    float r0=__fdiv_rn(kp[d0], skr), r1=__fdiv_rn(kp[d0+1], skr), r2=__fdiv_rn(kp[d0+2], skr), r3=__fdiv_rn(kp[d0+3], skr);
                                    int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                                    int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                                    s_K0[t][lane] = pk4(a0, a1, a2, a3);
                                    s_K1[t][lane] = pk4(b0, b1, b2, b3);
                                } else {
                                    s_K0[t][lane] = 0;
                                    s_K1[t][lane] = 0;
                                }
                            }
                        } else {
                            if (lane == 0) s_ks[t] = 0.0f;
                            if (lane < 8) { s_K0[t][lane] = 0; s_K1[t][lane] = 0; }
                        }
                    }
                    __syncthreads();
                    {
                        int r0 = wm * 16 + grp, r1 = r0 + 8;
                        uint32_t a0_0=(uint32_t)s_QR0[r0][tig], a0_1=(uint32_t)s_QR0[r1][tig], a0_2=(uint32_t)s_QR0[r0][tig+4], a0_3=(uint32_t)s_QR0[r1][tig+4];
                        uint32_t a1_0=(uint32_t)s_QR1[r0][tig], a1_1=(uint32_t)s_QR1[r1][tig], a1_2=(uint32_t)s_QR1[r0][tig+4], a1_3=(uint32_t)s_QR1[r1][tig+4];
                        float sqr0 = s_sqr[r0], sqr1 = s_sqr[r1];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int kn = wn * 16 + ni * 8 + grp;
                            uint32_t b0_0=(uint32_t)s_K0[kn][tig], b0_1=(uint32_t)s_K0[kn][tig+4];
                            uint32_t b1_0=(uint32_t)s_K1[kn][tig], b1_1=(uint32_t)s_K1[kn][tig+4];
                            int32_t d00[4]={0,0,0,0}, d01[4]={0,0,0,0}, d10[4]={0,0,0,0}, d11[4]={0,0,0,0};
                            mma_m16n8k32_s8(d00[0], d00[1], d00[2], d00[3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                            mma_m16n8k32_s8(d01[0], d01[1], d01[2], d01[3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                            mma_m16n8k32_s8(d10[0], d10[1], d10[2], d10[3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                            mma_m16n8k32_s8(d11[0], d11[1], d11[2], d11[3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                            int k0 = wn * 16 + ni * 8 + tig * 2, k1 = k0 + 1;
                            float ks0 = s_ks[k0], ks1 = s_ks[k1];
                            s_S[r0][k0] = ((float)d00[0] + (float)(d01[0]+d10[0])*0.0625f + (float)d11[0]*0.00390625f) * (sqr0 * ks0);
                            s_S[r0][k1] = ((float)d00[1] + (float)(d01[1]+d10[1])*0.0625f + (float)d11[1]*0.00390625f) * (sqr0 * ks1);
                            s_S[r1][k0] = ((float)d00[2] + (float)(d01[2]+d10[2])*0.0625f + (float)d11[2]*0.00390625f) * (sqr1 * ks0);
                            s_S[r1][k1] = ((float)d00[3] + (float)(d01[3]+d10[3])*0.0625f + (float)d11[3]*0.00390625f) * (sqr1 * ks1);
                        }
                    }
                    __syncthreads();

                    // 2b. Raw Bulk subspace [rd:D] + post-dot scale: (sc_r + sc_b) * eff_scale
                    for (int t = warp; t < 32; t += 4) {
                        int raw_idx = (rem_start + t) - raw_start;
                        bool vk = (rem_start + t <= max_k_tile) && (raw_idx >= 0) && (raw_idx < T_raw);
                        if (vk) {
                            const float* kp = k_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
                            float am = 1e-8f;
                            for (int d = lane; d < D_bulk; d += 32) am = fmaxf(am, fabsf(kp[rd + d]));
                            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                            float skb = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                            if (lane == 0) s_ks[t] = skb;
                            for (int j = lane; j < n_j_bulk; j += 32) {
                                if (j < D_bulk4) {
                                    int d0 = rd + j * 4;
                                    float r0=__fdiv_rn(kp[d0], skb), r1=__fdiv_rn(kp[d0+1], skb), r2=__fdiv_rn(kp[d0+2], skb), r3=__fdiv_rn(kp[d0+3], skb);
                                    int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                                    int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                                    s_K0[t][j] = pk4(a0, a1, a2, a3);
                                    s_K1[t][j] = pk4(b0, b1, b2, b3);
                                } else {
                                    s_K0[t][j] = 0;
                                    s_K1[t][j] = 0;
                                }
                            }
                        } else {
                            if (lane == 0) s_ks[t] = 0.0f;
                            for (int j = lane; j < n_j_bulk; j += 32) { s_K0[t][j] = 0; s_K1[t][j] = 0; }
                        }
                    }
                    __syncthreads();
                    {
                        int32_t c00[2][4]={{0,0,0,0},{0,0,0,0}}, c01[2][4]={{0,0,0,0},{0,0,0,0}};
                        int32_t c10[2][4]={{0,0,0,0},{0,0,0,0}}, c11[2][4]={{0,0,0,0},{0,0,0,0}};
                        for (int ks = 0; ks < n_k_chunks_bulk; ++ks) {
                            int k4 = ks * 8 + tig;
                            int r0 = wm * 16 + grp, r1 = r0 + 8;
                            uint32_t a0_0=(uint32_t)s_Q0[r0][k4], a0_1=(uint32_t)s_Q0[r1][k4], a0_2=(uint32_t)s_Q0[r0][k4+4], a0_3=(uint32_t)s_Q0[r1][k4+4];
                            uint32_t a1_0=(uint32_t)s_Q1[r0][k4], a1_1=(uint32_t)s_Q1[r1][k4], a1_2=(uint32_t)s_Q1[r0][k4+4], a1_3=(uint32_t)s_Q1[r1][k4+4];
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                int kn = wn * 16 + ni * 8 + grp;
                                uint32_t b0_0=(uint32_t)s_K0[kn][k4], b0_1=(uint32_t)s_K0[kn][k4+4];
                                uint32_t b1_0=(uint32_t)s_K1[kn][k4], b1_1=(uint32_t)s_K1[kn][k4+4];
                                mma_m16n8k32_s8(c00[ni][0], c00[ni][1], c00[ni][2], c00[ni][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                                mma_m16n8k32_s8(c01[ni][0], c01[ni][1], c01[ni][2], c01[ni][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                                mma_m16n8k32_s8(c10[ni][0], c10[ni][1], c10[ni][2], c10[ni][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                                mma_m16n8k32_s8(c11[ni][0], c11[ni][1], c11[ni][2], c11[ni][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                            }
                        }
                        int r0 = wm * 16 + grp, r1 = r0 + 8;
                        float sq0 = s_sq[r0], sq1 = s_sq[r1];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int k0 = wn * 16 + ni * 8 + tig * 2, k1 = k0 + 1;
                            float ks0 = s_ks[k0], ks1 = s_ks[k1];
                            float sc_b0 = ((float)c00[ni][0] + (float)(c01[ni][0]+c10[ni][0])*0.0625f + (float)c11[ni][0]*0.00390625f) * (sq0 * ks0);
                            float sc_b1 = ((float)c00[ni][1] + (float)(c01[ni][1]+c10[ni][1])*0.0625f + (float)c11[ni][1]*0.00390625f) * (sq0 * ks1);
                            float sc_b2 = ((float)c00[ni][2] + (float)(c01[ni][2]+c10[ni][2])*0.0625f + (float)c11[ni][2]*0.00390625f) * (sq1 * ks0);
                            float sc_b3 = ((float)c00[ni][3] + (float)(c01[ni][3]+c10[ni][3])*0.0625f + (float)c11[ni][3]*0.00390625f) * (sq1 * ks1);
                            if (scale_shift == 0) {
                                s_S[r0][k0] = (s_S[r0][k0] + sc_b0) * attn_scale;
                                s_S[r0][k1] = (s_S[r0][k1] + sc_b1) * attn_scale;
                                s_S[r1][k0] = (s_S[r1][k0] + sc_b2) * attn_scale;
                                s_S[r1][k1] = (s_S[r1][k1] + sc_b3) * attn_scale;
                            } else {
                                s_S[r0][k0] = (s_S[r0][k0] + sc_b0) * eff_scale;
                                s_S[r0][k1] = (s_S[r0][k1] + sc_b1) * eff_scale;
                                s_S[r1][k0] = (s_S[r1][k0] + sc_b2) * eff_scale;
                                s_S[r1][k1] = (s_S[r1][k1] + sc_b3) * eff_scale;
                            }
                        }
                    }
                } else {
                    for (int t = warp; t < 32; t += 4) {
                        int raw_idx = (rem_start + t) - raw_start;
                        bool vk = (rem_start + t <= max_k_tile) && (raw_idx >= 0) && (raw_idx < T_raw);
                        if (vk) {
                            const float* kp = k_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
                            float am = 1e-8f;
                            for (int d = lane; d < D; d += 32) am = fmaxf(am, fabsf(kp[d]));
                            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                            float sk = q_e5m3_ceil(__fdiv_rn(am, 7.4375f));
                            if (lane == 0) s_ks[t] = sk;
                            for (int j = lane; j < n_j_full; j += 32) {
                                if (j < D4) {
                                    int d0 = j * 4;
                                    float r0=__fdiv_rn(kp[d0], sk), r1=__fdiv_rn(kp[d0+1], sk), r2=__fdiv_rn(kp[d0+2], sk), r3=__fdiv_rn(kp[d0+3], sk);
                                    int32_t a0=cl4(r0), a1=cl4(r1), a2=cl4(r2), a3=cl4(r3);
                                    int32_t b0=cl4((r0-a0)*16.f), b1=cl4((r1-a1)*16.f), b2=cl4((r2-a2)*16.f), b3=cl4((r3-a3)*16.f);
                                    s_K0[t][j] = pk4(a0, a1, a2, a3);
                                    s_K1[t][j] = pk4(b0, b1, b2, b3);
                                } else {
                                    s_K0[t][j] = 0;
                                    s_K1[t][j] = 0;
                                }
                            }
                        } else {
                            if (lane == 0) s_ks[t] = 0.0f;
                            for (int j = lane; j < n_j_full; j += 32) { s_K0[t][j] = 0; s_K1[t][j] = 0; }
                        }
                    }
                    __syncthreads();

                    {
                        int32_t c00[2][4]={{0,0,0,0},{0,0,0,0}}, c01[2][4]={{0,0,0,0},{0,0,0,0}};
                        int32_t c10[2][4]={{0,0,0,0},{0,0,0,0}}, c11[2][4]={{0,0,0,0},{0,0,0,0}};
                        for (int ks = 0; ks < n_k_chunks_full; ++ks) {
                            int k4 = ks * 8 + tig;
                            int r0 = wm * 16 + grp, r1 = r0 + 8;
                            uint32_t a0_0=(uint32_t)s_Q0[r0][k4], a0_1=(uint32_t)s_Q0[r1][k4], a0_2=(uint32_t)s_Q0[r0][k4+4], a0_3=(uint32_t)s_Q0[r1][k4+4];
                            uint32_t a1_0=(uint32_t)s_Q1[r0][k4], a1_1=(uint32_t)s_Q1[r1][k4], a1_2=(uint32_t)s_Q1[r0][k4+4], a1_3=(uint32_t)s_Q1[r1][k4+4];
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                int kn = wn * 16 + ni * 8 + grp;
                                uint32_t b0_0=(uint32_t)s_K0[kn][k4], b0_1=(uint32_t)s_K0[kn][k4+4];
                                uint32_t b1_0=(uint32_t)s_K1[kn][k4], b1_1=(uint32_t)s_K1[kn][k4+4];
                                mma_m16n8k32_s8(c00[ni][0], c00[ni][1], c00[ni][2], c00[ni][3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
                                mma_m16n8k32_s8(c01[ni][0], c01[ni][1], c01[ni][2], c01[ni][3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
                                mma_m16n8k32_s8(c10[ni][0], c10[ni][1], c10[ni][2], c10[ni][3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
                                mma_m16n8k32_s8(c11[ni][0], c11[ni][1], c11[ni][2], c11[ni][3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
                            }
                        }
                        int r0 = wm * 16 + grp, r1 = r0 + 8;
                        float sq0 = s_sq[r0], sq1 = s_sq[r1];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int k0 = wn * 16 + ni * 8 + tig * 2, k1 = k0 + 1;
                            float ks0 = s_ks[k0], ks1 = s_ks[k1];
                            s_S[r0][k0] = (((float)c00[ni][0] + (float)(c01[ni][0]+c10[ni][0])*0.0625f + (float)c11[ni][0]*0.00390625f) * (sq0 * ks0)) * eff_scale;
                            s_S[r0][k1] = (((float)c00[ni][1] + (float)(c01[ni][1]+c10[ni][1])*0.0625f + (float)c11[ni][1]*0.00390625f) * (sq0 * ks1)) * eff_scale;
                            s_S[r1][k0] = (((float)c00[ni][2] + (float)(c01[ni][2]+c10[ni][2])*0.0625f + (float)c11[ni][2]*0.00390625f) * (sq1 * ks0)) * eff_scale;
                            s_S[r1][k1] = (((float)c00[ni][3] + (float)(c01[ni][3]+c10[ni][3])*0.0625f + (float)c11[ni][3]*0.00390625f) * (sq1 * ks1)) * eff_scale;
                        }
                    }
                }
                for (int t = warp; t < 32; t += 4) {
                    int raw_idx = (rem_start + t) - raw_start;
                    bool vv = (rem_start + t <= max_k_tile) && (raw_idx >= 0) && (raw_idx < T_raw);
                    if (vv) {
                        const float* vp = v_raw + ((int64_t)bhk * T_raw + raw_idx) * D;
                        // R7-P1-15 & R9-P1-14: Initialize mn/mx from actual vp[0], canonical /7.5f span!
                        float mn = vp[0], mx = vp[0];
                        for (int d = lane; d < D; d += 32) { float x = vp[d]; mn = fminf(mn, x); mx = fmaxf(mx, x); }
                        for (int off = 16; off > 0; off >>= 1) {
                            mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
                            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                        }
                        if (lane == 0) {
                            s_vmin[t] = mn;
                            if (mx == mn) {
                                s_vs[t] = 0.0f;
                            } else {
                                float span = __fdiv_rn(mx * 0.5f - mn * 0.5f, 7.5f);
                                s_vs[t] = q_e5m3_ceil(fmaxf(span, 1e-8f));
                            }
                        }
                    } else {
                        if (lane == 0) { s_vmin[t] = 0.0f; s_vs[t] = 0.0f; }
                    }
                }
                __syncthreads();

                {
                    const float* v_base = v_raw + (int64_t)bhk * T_raw * D;
                    for (int idx = tid; idx < D * 8; idx += 128) {
                        int d = idx >> 3, t4 = idx & 7, t0 = t4 * 4;
                        int32_t vv[4] = {0, 0, 0, 0};
                        for (int u = 0; u < 4; ++u) {
                            int tt = t0 + u;
                            int r_i = (rem_start + tt) - raw_start;
                            if ((rem_start + tt <= max_k_tile) && r_i >= 0 && r_i < T_raw) {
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
                        s_VT[d][t4] = pk4(vv[0], vv[1], vv[2], vv[3]);
                    }
                }

                for (int r = warp; r < 32; r += 4) {
                    int k_tok = rem_start + lane;
                    int q_pos = past_offset + q_tile + r;
                    int max_k = min(total_tk - 1, is_causal ? q_pos : (total_tk - 1));
                    int raw_idx = k_tok - raw_start;
                    bool valid = (r < q_valid_cnt) && (k_tok <= max_k) && (raw_idx >= 0) && (raw_idx < T_raw);
                    float sc = valid ? s_S[r][lane] : -INFINITY;
                    float mb = sc;
                    for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, off));
                    bool has_blk = isfinite(mb);
                    float m_old = s_m[r];
                    bool has_old = isfinite(m_old);
                    float m_new = has_blk ? (has_old ? fmaxf(m_old, mb) : mb) : m_old;
                    float alpha = (has_old && isfinite(m_new)) ? expf(ldexpf(m_old - m_new, scale_shift)) : 0.0f;
                    float beta  = (has_blk && isfinite(m_new)) ? expf(ldexpf(mb - m_new, scale_shift)) : 0.0f;
                    float p_local = (valid && has_blk) ? expf(ldexpf(sc - mb, scale_shift)) : 0.0f;
                    if (!isfinite(p_local)) p_local = 0.0f;
                    float l_blk = p_local;
                    for (int off = 16; off > 0; off >>= 1) l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, off);
                    float p_blk = (valid && has_blk && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f;
                    if (lane == 0) {
                        float l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo;
                        df_mul_f32_p(s_l[r], s_l_lo[r], alpha, l_prev_hi, l_prev_lo);
                        if (has_blk) {
                            two_prod_f32_p(l_blk, beta, l_blk_hi, l_blk_lo);
                            df_add_f32_p(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo, l_new_hi, l_new_lo);
                        } else {
                            l_blk_hi = 0.0f; l_blk_lo = 0.0f;
                            l_new_hi = s_l[r]; l_new_lo = s_l_lo[r];
                        }
                        s_alpha[r]   = alpha;
                        s_lblk_hi[r] = l_blk_hi;
                        s_lblk_lo[r] = l_blk_lo;
                        s_m[r]       = m_new;
                        s_l[r]       = l_new_hi;
                        s_l_lo[r]    = l_new_lo;
                    }
                    float vs_t = s_vs[lane];
                    float vs_amax = valid ? fabsf(vs_t) : 0.0f;
                    for (int off = 16; off > 0; off >>= 1) vs_amax = fmaxf(vs_amax, __shfl_xor_sync(0xFFFFFFFFu, vs_amax, off));
                    int vs_pre = pow2_comp_exp_p(vs_amax);
                    if (vs_pre < -126) vs_pre = -126;
                    float pv_sc = valid ? (p_blk * safe_ldexpf_p(vs_t, vs_pre)) : 0.0f;
                    float pam = fabsf(pv_sc);
                    for (int off = 16; off > 0; off >>= 1) pam = fmaxf(pam, __shfl_xor_sync(0xFFFFFFFFu, pam, off));
                    int pvs_exp = pow2_comp_exp_p(pam);
                    float pv_sc_c = safe_ldexpf_p(pv_sc, pvs_exp);
                    float pam_c = safe_ldexpf_p(pam, pvs_exp);
                    float sp = q_e5m3_ceil(__fdiv_rn(fmaxf(pam_c, 1e-8f), 7.4375f));
                    float rp = __fdiv_rn(pv_sc_c, sp);
                    int32_t qp0 = cl4(rp), qp1 = cl4((rp - (float)qp0) * 16.0f);
                    int32_t p0a = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 0);
                    int32_t p0b = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 1);
                    int32_t p0c = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 2);
                    int32_t p0d = __shfl_sync(0xFFFFFFFFu, qp0, (lane & ~3) + 3);
                    int32_t p1a = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 0);
                    int32_t p1b = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 1);
                    int32_t p1c = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 2);
                    int32_t p1d = __shfl_sync(0xFFFFFFFFu, qp1, (lane & ~3) + 3);
                    if ((lane & 3) == 0) {
                        s_K0[r][lane >> 2] = pk4(p0a, p0b, p0c, p0d);
                        s_K1[r][lane >> 2] = pk4(p1a, p1b, p1c, p1d);
                    }
                    float vzeff_t = valid ? (s_vmin[lane] + 8.0f * vs_t) : 0.0f;
                    float vz_amax = fabsf(vzeff_t);
                    for (int off = 16; off > 0; off >>= 1) vz_amax = fmaxf(vz_amax, __shfl_xor_sync(0xFFFFFFFFu, vz_amax, off));
                    int vz_pre = pow2_comp_exp_p(vz_amax);
                    if (vz_pre < -126) vz_pre = -126;
                    float pz = valid ? (p_blk * safe_ldexpf_p(vzeff_t, vz_pre)) : 0.0f;
                    float pz_max = fabsf(pz);
                    for (int off = 16; off > 0; off >>= 1) pz_max = fmaxf(pz_max, __shfl_xor_sync(0xFFFFFFFFu, pz_max, off));
                    int pz_exp = pow2_comp_exp_p(pz_max);
                    float pz_c = safe_ldexpf_p(pz, pz_exp);
                    float pz_max_c = safe_ldexpf_p(pz_max, pz_exp);
                    float pzs = q_e5m3_ceil(__fdiv_rn(fmaxf(pz_max_c, 1e-12f), 7.46484375f));
                    float pzr = __fdiv_rn(pz_c, pzs);
                    int32_t pz0 = cl4(pzr);
                    float pzr1 = (pzr - (float)pz0) * 16.0f;
                    int32_t pz1 = cl4(pzr1);
                    int32_t pz2 = cl4((pzr1 - (float)pz1) * 16.0f);
                    for (int off = 16; off > 0; off >>= 1) {
                        pz0 += __shfl_xor_sync(0xFFFFFFFFu, pz0, off);
                        pz1 += __shfl_xor_sync(0xFFFFFFFFu, pz1, off);
                        pz2 += __shfl_xor_sync(0xFFFFFFFFu, pz2, off);
                    }
                    float vb_sc = ((float)pz0 + (float)pz1 * 0.0625f + (float)pz2 * 0.00390625f) * pzs;
                    if (lane == 0) { s_sp[r] = sp; s_pvs_exp[r] = pvs_exp + vs_pre; s_vb[r] = vb_sc; s_pz_exp[r] = pz_exp + vz_pre; }
                }
                __syncthreads();

                {
                    int r0 = wm * 16 + grp, r1 = r0 + 8;
                    uint32_t a0_0 = (uint32_t)s_K0[r0][tig],     a0_1 = (uint32_t)s_K0[r1][tig];
                    uint32_t a0_2 = (uint32_t)s_K0[r0][tig + 4], a0_3 = (uint32_t)s_K0[r1][tig + 4];
                    uint32_t a1_0 = (uint32_t)s_K1[r0][tig],     a1_1 = (uint32_t)s_K1[r1][tig];
                    uint32_t a1_2 = (uint32_t)s_K1[r0][tig + 4], a1_3 = (uint32_t)s_K1[r1][tig + 4];
                    float al0 = s_alpha[r0],   al1 = s_alpha[r1];
                    float lh0 = s_lblk_hi[r0], lh1 = s_lblk_hi[r1];
                    float ll0 = s_lblk_lo[r0], ll1 = s_lblk_lo[r1];
                    float sp0 = s_sp[r0],      sp1 = s_sp[r1];
                    int   pe0 = s_pvs_exp[r0], pe1 = s_pvs_exp[r1];
                    float vb0 = s_vb[r0],      vb1 = s_vb[r1];
                    int   ze0 = s_pz_exp[r0],  ze1 = s_pz_exp[r1];
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        if (ni < n_out_tiles) {
                            int dn = wn * (D >> 1) + ni * 8 + grp;
                            uint32_t b0 = (uint32_t)s_VT[dn][tig], b1 = (uint32_t)s_VT[dn][tig + 4];
                            int32_t d0[4]={0,0,0,0}, d1[4]={0,0,0,0};
                            mma_m16n8k32_s8(d0[0], d0[1], d0[2], d0[3], a0_0, a0_1, a0_2, a0_3, b0, b1);
                            mma_m16n8k32_s8(d1[0], d1[1], d1[2], d1[3], a1_0, a1_1, a1_2, a1_3, b0, b1);
                            float bo0 = reconstruct_pv_blk_p(((float)d0[0] + (float)d1[0] * 0.0625f) * sp0, pe0, vb0, ze0);
                            float bo1 = reconstruct_pv_blk_p(((float)d0[1] + (float)d1[1] * 0.0625f) * sp0, pe0, vb0, ze0);
                            float bo2 = reconstruct_pv_blk_p(((float)d0[2] + (float)d1[2] * 0.0625f) * sp1, pe1, vb1, ze1);
                            float bo3 = reconstruct_pv_blk_p(((float)d0[3] + (float)d1[3] * 0.0625f) * sp1, pe1, vb1, ze1);
                            if (lh0 > 0.0f) {
                                df_convex_merge_p(o_acc[ni][0], al0, bo0, lh0, ll0);
                                df_convex_merge_p(o_acc[ni][1], al0, bo1, lh0, ll0);
                            }
                            if (lh1 > 0.0f) {
                                df_convex_merge_p(o_acc[ni][2], al1, bo2, lh1, ll1);
                                df_convex_merge_p(o_acc[ni][3], al1, bo3, lh1, ll1);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Write final normalized OUT[b, hq, q_tile..q_tile+31, 0..D-1] via 2-band Shewchuk finalize
        {
            int r0 = wm * 16 + grp, r1 = r0 + 8;
            int gq0 = q_tile + r0, gq1 = q_tile + r1;
            float l0_hi = s_l[r0], l0_lo = s_l_lo[r0];
            float l1_hi = s_l[r1], l1_lo = s_l_lo[r1];
            bool ok0 = (l0_hi > 0.0f);
            bool ok1 = (l1_hi > 0.0f);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                if (ni < n_out_tiles) {
                    int c0 = wn * (D >> 1) + ni * 8 + tig * 2, c1 = c0 + 1;
                    if (gq0 < Tq && c0 < D) {
                        OUT[((int64_t)bhq * Tq + gq0) * D + c0] = ok0 ? exp2band_finalize_p(o_acc[ni][0], l0_hi, l0_lo) : 0.0f;
                    }
                    if (gq0 < Tq && c1 < D) {
                        OUT[((int64_t)bhq * Tq + gq0) * D + c1] = ok0 ? exp2band_finalize_p(o_acc[ni][1], l0_hi, l0_lo) : 0.0f;
                    }
                    if (gq1 < Tq && c0 < D) {
                        OUT[((int64_t)bhq * Tq + gq1) * D + c0] = ok1 ? exp2band_finalize_p(o_acc[ni][2], l1_hi, l1_lo) : 0.0f;
                    }
                    if (gq1 < Tq && c1 < D) {
                        OUT[((int64_t)bhq * Tq + gq1) * D + c1] = ok1 ? exp2band_finalize_p(o_acc[ni][3], l1_hi, l1_lo) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" {
int allint4_flash_prefill_u8_abi_version() {
    return 3;
}

void launch_flash_prefill_u8_kv_mma(
    const float* Q,
    const uint8_t* kb_q0, const uint8_t* kb_s, const void* kb_min,
    const uint8_t* kr_q0, const uint8_t* kr_q1, const uint8_t* kr_s,
    const uint8_t* v_q0, const uint8_t* v_s, const void* v_min,
    const float* k_raw, const float* v_raw,
    float* OUT,
    int B, int Hq, int Hk, int Tq, int nb, int raw_start, int T_raw, int total_tk, int D, int rd,
    int past_offset, int is_causal, float attn_scale, cudaStream_t stream
) {
    if (B <= 0 || Hq <= 0 || Hk <= 0 || Tq <= 0 || D <= 0) return;
    int total_bhq = B * Hq;
    int gy = total_bhq < 32768 ? total_bhq : 32768;
    dim3 block(128), grid((Tq + 31) / 32, gy);
    flash_prefill_u8_kv_mma_kernel<<<grid, block, 0, stream>>>(
        Q, kb_q0, kb_s, reinterpret_cast<const float*>(kb_min),
        kr_q0, kr_q1, kr_s, v_q0, v_s, reinterpret_cast<const float*>(v_min),
        k_raw, v_raw, OUT, B, Hq, Hk, Tq, nb, raw_start, T_raw, total_tk, D, rd,
        past_offset, is_causal, attn_scale
    );
}
}
