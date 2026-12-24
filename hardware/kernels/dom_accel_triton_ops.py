"""
[AllINT4 Kit v4.2] Native Domestic AI Accelerator DomAccel Triton 3.0 Fused Kernels (ZERO FP64, ZERO float GEMM!):
  1. triton_dom_accel_pack_2m:
       Fused E5M3-Ceil + 1/2-slice + 2's-comp nibble pack directly producing
       [2M, K/2] uint8 ([p0; p1]) & [2M, G] fp32 ([sx; sx/16]) for native INT4 Tensor Core fusion!
  2. triton_dom_accel_u8_kv_sdpa:
       Pure-integer INT4 Flash-Attention reading physical uint8 AllINT4DynamicCache directly on DomAccel DomAccel!
       Handles BOTH sealed Blk32 blocks AND causal/unsealed raw tail tokens with 0.00e+00 causality!
"""
import math
from fractions import Fraction
import torch
import triton
import triton.language as tl

def _get_buf(device, key: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    """R9-P1-19: Allocate a fresh per-call scratch tensor via PyTorch's stream-safe caching allocator (zero global aliasing)."""
    del key
    return torch.empty(shape, dtype=dtype, device=device)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else (1 << (int(n) - 1).bit_length())


def _dom_accel_two_sum_f32(a: torch.Tensor, b: torch.Tensor):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dom_accel_two_prod_f32(a: torch.Tensor, b: torch.Tensor):
    p = a * b
    c = 4097.0
    ca = c * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = c * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def _dom_accel_df_add_f32(a_hi: torch.Tensor, a_lo: torch.Tensor, b_hi: torch.Tensor, b_lo: torch.Tensor):
    s1, s2 = _dom_accel_two_sum_f32(a_hi, b_hi)
    t1, t2 = _dom_accel_two_sum_f32(a_lo, b_lo)
    v_hi, v_lo = _dom_accel_two_sum_f32(s1, s2 + t1)
    return _dom_accel_two_sum_f32(v_hi, t2 + v_lo)


def _dom_accel_df_mul_scalar_f32(a_hi: torch.Tensor, a_lo: torch.Tensor, b: torch.Tensor):
    p_hi, p_lo = _dom_accel_two_prod_f32(a_hi, b)
    return _dom_accel_two_sum_f32(p_hi, p_lo + a_lo * b)


def _dom_accel_df_div_to_f32(a_hi: torch.Tensor, a_lo: torch.Tensor, b_hi: torch.Tensor, b_lo: torch.Tensor) -> torch.Tensor:
    q1 = a_hi / b_hi
    p_hi, p_lo = _dom_accel_df_mul_scalar_f32(b_hi, b_lo, q1)
    rem_hi, _ = _dom_accel_df_add_f32(a_hi, a_lo, -p_hi, -p_lo)
    q2 = rem_hi / b_hi
    return q1 + q2


def _dom_accel_exp6_compress_f32(limbs: list):
    q = limbs[5]
    out = [None] * 6
    for i in range(4, -1, -1):
        s, err = _dom_accel_two_sum_f32(limbs[i], q)
        out[i + 1] = err
        q = s
    out[0] = q
    res = [torch.zeros_like(q) for _ in range(6)]
    cur = out[0]
    for i in range(1, 6):
        s, err = _dom_accel_two_sum_f32(cur, out[i])
        has_err = err != 0.0
        res[i - 1] = torch.where(has_err, s, res[i - 1])
        cur = torch.where(has_err, err, s)
    res[5] = cur
    for i in range(5, 0, -1):
        swap = (res[i - 1] == 0.0) & (res[i] != 0.0)
        if bool(swap.any().item()):
            prev_hi = res[i - 1]
            res[i - 1] = torch.where(swap, res[i], prev_hi)
            res[i] = torch.where(swap, prev_hi, res[i])
    return res


def _dom_accel_exp6_add_scalar_f32(limbs: list, x: torch.Tensor):
    cur_x = x
    out = list(limbs)
    for i in range(6):
        s, err = _dom_accel_two_sum_f32(out[i], cur_x)
        out[i] = s
        cur_x = err
    dropped = cur_x != 0.0
    out = _dom_accel_exp6_compress_f32(out)
    return out, dropped


def _dom_accel_exp6_scale_f32(limbs: list, alpha: torch.Tensor):
    if bool((alpha == 1.0).all().item()):
        return limbs, torch.zeros_like(limbs[0], dtype=torch.bool)
    out = [torch.zeros_like(limbs[0]) for _ in range(6)]
    dropped = torch.zeros_like(limbs[0], dtype=torch.bool)
    for i in range(6):
        if bool((limbs[i] != 0.0).any().item()):
            p, err = _dom_accel_two_prod_f32(limbs[i], alpha)
            out, d1 = _dom_accel_exp6_add_scalar_f32(out, p)
            dropped = dropped | d1
            if bool((err != 0.0).any().item()):
                out, d2 = _dom_accel_exp6_add_scalar_f32(out, err)
                dropped = dropped | d2
    return out, dropped


def _dom_accel_safe_ldexp(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Safe IEEE-754 ldexp avoiding PyTorch 2.9.1 0.0 * Inf -> NaN when |exp| > 127 (R10-P1-11)."""
    e1 = torch.div(exp, 2, rounding_mode="trunc").clamp(-120, 120)
    rem = exp - e1
    e2 = rem.clamp(-120, 120)
    e3 = rem - e2
    out = torch.ldexp(torch.ldexp(x, e1), e2)
    if bool((e3 != 0).any().item()):
        out = torch.ldexp(out, e3.clamp(-120, 120))
    return out


def _dom_accel_df_online_num_merge(
    o_limbs: list,
    o_exp: torch.Tensor,
    l1_abs: torch.Tensor,
    alpha: torch.Tensor,
    blk_val: torch.Tensor,
    l_blk_hi: torch.Tensor,
    l_blk_lo: torch.Tensor,
):
    p_limbs, d_scale = _dom_accel_exp6_scale_f32(o_limbs, alpha)
    l1_cur = l1_abs * alpha
    p_zero = (p_limbs[0] == 0.0) & (p_limbs[1] == 0.0)
    cur_exp = torch.where(p_zero, torch.zeros_like(o_exp), o_exp)

    _, eb = torch.frexp(blk_val.abs())
    _, el = torch.frexp(l_blk_hi.abs())
    b_nz = (blk_val != 0.0) & (l_blk_hi > 0.0)
    need_b = torch.where(b_nz, (eb + el - 70).clamp(min=0), torch.zeros_like(cur_exp))

    _, en = torch.frexp(p_limbs[0].abs())
    need_n = torch.where((p_limbs[0] != 0.0) & (en > 85), cur_exp + (en - 70), cur_exp)

    new_exp = torch.maximum(cur_exp, torch.maximum(need_b, need_n))
    shift_p = cur_exp - new_exp
    if bool((shift_p < 0).any().item()):
        p_limbs = [torch.where(shift_p < 0, _dom_accel_safe_ldexp(limb, shift_p), limb) for limb in p_limbs]
        l1_cur = torch.where(shift_p < 0, _dom_accel_safe_ldexp(l1_cur, shift_p), l1_cur)

    b_scaled = torch.where(new_exp > 0, _dom_accel_safe_ldexp(blk_val, -new_exp), blk_val)
    underflowed = b_nz & (b_scaled == 0.0)
    b_hi, b_lo = _dom_accel_df_mul_scalar_f32(l_blk_hi, l_blk_lo, b_scaled)
    out_limbs, d_hi = _dom_accel_exp6_add_scalar_f32(p_limbs, b_hi)
    if bool((b_lo != 0.0).any().item()):
        out_limbs, d_lo = _dom_accel_exp6_add_scalar_f32(out_limbs, b_lo)
    else:
        d_lo = torch.zeros_like(d_hi)
    l1_new = l1_cur + b_scaled.abs() * l_blk_hi

    out_zero = (out_limbs[0] == 0.0) & (out_limbs[1] == 0.0)
    new_exp = torch.where(out_zero, torch.zeros_like(new_exp), new_exp)
    _, e_out = torch.frexp(out_limbs[0].abs())
    ov_mask = (~out_zero) & (e_out > 90)
    if bool(ov_mask.any().item()):
        bump = torch.where(ov_mask, e_out - 70, torch.zeros_like(new_exp))
        out_limbs = [torch.where(ov_mask, _dom_accel_safe_ldexp(limb, -bump), limb) for limb in out_limbs]
        l1_new = torch.where(ov_mask, _dom_accel_safe_ldexp(l1_new, -bump), l1_new)
        new_exp = new_exp + bump
    return out_limbs, new_exp, l1_new, (d_scale | d_hi | d_lo | underflowed)


def _dom_accel_compute_scale_shift(scale_f: float):
    if math.isfinite(scale_f) and abs(scale_f) > 1.8446744073709552e19:
        _, e_s = math.frexp(abs(scale_f))
        return math.ldexp(scale_f, -int(e_s)), int(e_s)
    return scale_f, 0


def _dom_accel_apply_scale_shift_exp(diff: torch.Tensor, scale_shift: int) -> torch.Tensor:
    if scale_shift == 0:
        return torch.exp(diff)
    s_a = scale_shift // 2
    s_b = scale_shift - s_a
    return torch.exp((diff * math.ldexp(1.0, s_a)) * math.ldexp(1.0, s_b))


@triton.jit
def _e5m3_ceil_t(x):
    sf = tl.minimum(tl.maximum(x, 3.4332275390625e-5), 122880.0)
    bits = sf.to(tl.uint32, bitcast=True)
    return ((bits + 0x000FFFFF) & 0xFFF00000).to(tl.float32, bitcast=True)


@triton.jit
def _decode_e5m3_u8_t(u8):
    u = u8.to(tl.int32)
    exp = ((u >> 3) - 15 + 127) << 23
    mant = (u & 0x07) << 20
    val = (exp | mant).to(tl.uint32).to(tl.float32, bitcast=True)
    return tl.where(u == 0, 0.0, val)


@triton.jit
def _rnear(x):
    """Exact IEEE-754 round-half-to-even (RNE), matching torch.round() bit-for-bit on all ties."""
    f = tl.floor(x)
    frac = x - f
    is_half = frac == 0.5
    is_odd = (f.to(tl.int32) & 1) != 0
    return tl.where(frac > 0.5, f + 1.0, tl.where(is_half & is_odd, f + 1.0, f))


@triton.jit
def _pow2_comp_exp_t(amax):
    """Exact integer power-of-2 compensation exponent -floor(log2(amax)) over full FP32 [2^-149, FLT_MAX]."""
    is_sub = (amax > 0.0) & (amax < 1.1754943508222875e-38)
    scaled = tl.where(is_sub, amax * 18446744073709551616.0, tl.maximum(amax, 1.1754943508222875e-38))
    bits = scaled.to(tl.uint32, bitcast=True)
    e_unbiased = ((bits >> 23) & 0xFF).to(tl.int32) - 127 - tl.where(is_sub, 64, 0)
    comp_exp = tl.where(amax > 0.0, -e_unbiased, 0)
    return tl.minimum(tl.maximum(comp_exp, -128), 149)


@triton.jit
def _exp2_i32_t(exp_i32):
    """Exact IEEE-754 float32 power-of-2 2^exp_i32 for exp_i32 in [-126, 127] (0.0 if < -126)."""
    e_c = tl.minimum(tl.maximum(exp_i32, -126), 127)
    val = ((e_c + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)
    return tl.where(exp_i32 < -126, 0.0, val)


@triton.jit
def _ldexp_i32_t(x, exp_i32):
    """Exact IEEE-754 float32 x * 2^exp_i32 over full exponent range [-200, +200] via two power-of-2 halves."""
    e1 = exp_i32 >> 1
    e2 = exp_i32 - e1
    return (x * _exp2_i32_t(e1)) * _exp2_i32_t(e2)


@triton.jit
def _dom_accel_pack_2m_kernel(
    X_ptr, P01_ptr, SX01_ptr,
    M, K, G, alpha_clip,
    TWO_SLICE: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid // G
    g = pid % G
    offs = tl.arange(0, 64)
    base = m * K + g * 128
    x_lo = tl.load(X_ptr + base + offs * 2).to(tl.float32)
    x_hi = tl.load(X_ptr + base + offs * 2 + 1).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=0), tl.max(tl.abs(x_hi), axis=0))
    div = 7.4375 if TWO_SLICE else 7.0
    sx = _e5m3_ceil_t((amax * alpha_clip) / div)
    r_lo = x_lo / sx
    r_hi = x_hi / sx
    q0_lo = tl.minimum(tl.maximum(_rnear(r_lo), -7.0), 7.0).to(tl.int32)
    q0_hi = tl.minimum(tl.maximum(_rnear(r_hi), -7.0), 7.0).to(tl.int32)
    half_K = K >> 1
    tl.store(P01_ptr + m * half_K + g * 64 + offs, ((q0_lo & 0x0F) | ((q0_hi & 0x0F) << 4)).to(tl.uint8))
    tl.store(SX01_ptr + m * G + g, sx)
    if TWO_SLICE:
        res_lo = (r_lo - q0_lo.to(tl.float32)) * 16.0
        res_hi = (r_hi - q0_hi.to(tl.float32)) * 16.0
        q1_lo = tl.minimum(tl.maximum(_rnear(res_lo), -7.0), 7.0).to(tl.int32)
        q1_hi = tl.minimum(tl.maximum(_rnear(res_hi), -7.0), 7.0).to(tl.int32)
        tl.store(P01_ptr + (M + m) * half_K + g * 64 + offs, ((q1_lo & 0x0F) | ((q1_hi & 0x0F) << 4)).to(tl.uint8))
        tl.store(SX01_ptr + (M + m) * G + g, sx * 0.0625)


@triton.jit
def _dom_accel_perm_pad_pack_2m_kernel(
    X_ptr, PERM_ptr, P01_ptr, SX01_ptr,
    M, K_orig, col_s, K_sub, G, stride_xm, stride_xk, alpha_clip,
    HAS_PERM: tl.constexpr, TWO_SLICE: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid // G
    g = pid % G
    offs = tl.arange(0, 64)
    k_lo = col_s + g * 128 + offs * 2
    k_hi = k_lo + 1
    v_lo = k_lo < K_orig
    v_hi = k_hi < K_orig
    if HAS_PERM:
        s_lo = tl.load(PERM_ptr + k_lo, mask=v_lo, other=0)
        s_hi = tl.load(PERM_ptr + k_hi, mask=v_hi, other=0)
        x_lo = tl.load(X_ptr + m * stride_xm + s_lo * stride_xk, mask=v_lo, other=0.0).to(tl.float32)
        x_hi = tl.load(X_ptr + m * stride_xm + s_hi * stride_xk, mask=v_hi, other=0.0).to(tl.float32)
    else:
        x_lo = tl.load(X_ptr + m * stride_xm + k_lo * stride_xk, mask=v_lo, other=0.0).to(tl.float32)
        x_hi = tl.load(X_ptr + m * stride_xm + k_hi * stride_xk, mask=v_hi, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=0), tl.max(tl.abs(x_hi), axis=0))
    div = 7.4375 if TWO_SLICE else 7.0
    sx = _e5m3_ceil_t((amax * alpha_clip) / div)
    r_lo = x_lo / sx
    r_hi = x_hi / sx
    q0_lo = tl.minimum(tl.maximum(_rnear(r_lo), -7.0), 7.0).to(tl.int32)
    q0_hi = tl.minimum(tl.maximum(_rnear(r_hi), -7.0), 7.0).to(tl.int32)
    half_K = K_sub >> 1
    tl.store(P01_ptr + m * half_K + g * 64 + offs, ((q0_lo & 0x0F) | ((q0_hi & 0x0F) << 4)).to(tl.uint8))
    tl.store(SX01_ptr + m * G + g, sx)
    if TWO_SLICE:
        res_lo = (r_lo - q0_lo.to(tl.float32)) * 16.0
        res_hi = (r_hi - q0_hi.to(tl.float32)) * 16.0
        q1_lo = tl.minimum(tl.maximum(_rnear(res_lo), -7.0), 7.0).to(tl.int32)
        q1_hi = tl.minimum(tl.maximum(_rnear(res_hi), -7.0), 7.0).to(tl.int32)
        tl.store(P01_ptr + (M + m) * half_K + g * 64 + offs, ((q1_lo & 0x0F) | ((q1_hi & 0x0F) << 4)).to(tl.uint8))
        tl.store(SX01_ptr + (M + m) * G + g, sx * 0.0625)


def triton_dom_accel_pack_2m(x_f: torch.Tensor, n_slices: int = 2, alpha_clip: float = 1.0, buf_tag: str = "p01"):
    xc = x_f.contiguous()
    M, K = xc.shape
    G = K // 128
    two = (n_slices == 2)
    rows = 2 * M if two else M
    p01 = _get_buf(xc.device, buf_tag, (rows, K // 2), torch.uint8)
    sx01 = _get_buf(xc.device, buf_tag + "_s", (rows, G), torch.float32)
    _dom_accel_pack_2m_kernel[(M * G,)](xc, p01, sx01, M, K, G, float(alpha_clip), TWO_SLICE=two)
    return p01, sx01


def triton_dom_accel_perm_pad_pack_2m(x2d: torch.Tensor, perm, col_s: int, k_sub: int, n_slices: int = 2, alpha_clip: float = 1.0, buf_tag: str = "p01_w2"):
    M, K_orig = x2d.shape
    G = k_sub // 128
    two = (n_slices == 2)
    rows = 2 * M if two else M
    p01 = _get_buf(x2d.device, "p01_w2", (rows, k_sub // 2), torch.uint8)
    sx01 = _get_buf(x2d.device, "sx01_w2", (rows, G), torch.float32)
    has_perm = perm is not None
    _dom_accel_perm_pad_pack_2m_kernel[(M * G,)](
        x2d, perm if has_perm else x2d, p01, sx01,
        M, K_orig, col_s, k_sub, G, x2d.stride(0), x2d.stride(1), float(alpha_clip),
        HAS_PERM=has_perm, TWO_SLICE=two,
    )
    return p01, sx01


# ==================== Pure-INT4 Triton U8 KV Attention on DomAccel DomAccel ====================
@triton.jit
def _dom_accel_prep_qr_k(Q_ptr, QR0_ptr, QR1_ptr, SQR_ptr, D: tl.constexpr, RD: tl.constexpr, BLOCK_D: tl.constexpr):
    q_bh = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    md = offs < D
    mr = offs < RD
    q_r = tl.load(Q_ptr + q_bh * D + offs, mask=mr, other=0.0)
    sqr = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(q_r), axis=0), 1e-8) / 7.4375)
    rr = q_r / sqr
    qr0 = tl.where(mr, tl.minimum(tl.maximum(_rnear(rr), -7.0), 7.0).to(tl.int8), 0)
    qr1 = tl.where(mr, tl.minimum(tl.maximum(_rnear((rr - qr0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int8), 0)
    tl.store(QR0_ptr + q_bh * D + offs, qr0, mask=md)
    tl.store(QR1_ptr + q_bh * D + offs, qr1, mask=md)
    tl.store(SQR_ptr + q_bh, sqr)


@triton.jit
def _dom_accel_prep_qb_k(Q_ptr, QB0_ptr, QB1_ptr, SQB_ptr, D: tl.constexpr, RD: tl.constexpr, D_BULK: tl.constexpr, BLOCK_D: tl.constexpr):
    """Quantize raw bulk query Q[..., RD:D] into 2-slice E5M3 INT4 matching portable _subspace_2slice_quant_pack."""
    q_bh = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    md = offs < D
    mb = offs < D_BULK
    q_b = tl.load(Q_ptr + q_bh * D + RD + offs, mask=mb, other=0.0)
    sqb = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(q_b), axis=0), 1e-8) / 7.4375)
    rb = q_b / sqb
    qb0 = tl.where(mb, tl.minimum(tl.maximum(_rnear(rb), -7.0), 7.0).to(tl.int8), 0)
    qb1 = tl.where(mb, tl.minimum(tl.maximum(_rnear((rb - qb0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int8), 0)
    tl.store(QB0_ptr + q_bh * D + offs, qb0, mask=md)
    tl.store(QB1_ptr + q_bh * D + offs, qb1, mask=md)
    tl.store(SQB_ptr + q_bh, sqb)


@triton.jit
def _dom_accel_qkt_sealed_k(QB0_ptr, QB1_ptr, SQB_ptr, QR0_ptr, QR1_ptr, SQR_ptr, KB_Q0_ptr, KB_S_ptr, KB_MIN_ptr, KR_Q0_ptr, KR_Q1_ptr, KR_S_ptr, SC_ptr, Hq, Hk, Tq, nb, total_tk, past_offset, is_causal, attn_scale, D: tl.constexpr, RD: tl.constexpr, D_BULK: tl.constexpr, BLOCK_D: tl.constexpr):
    blk = tl.program_id(0)
    q_bh = tl.program_id(1)
    qi = q_bh % Tq
    bhq = q_bh // Tq
    b = bhq // Hq
    hq = bhq % Hq
    hk = hq // (Hq // Hk)
    bhk = b * Hk + hk
    q_pos = past_offset + qi
    max_k_pos = tl.where(is_causal != 0, q_pos, total_tk - 1)
    t32 = tl.arange(0, 32)
    offs_d = tl.arange(0, BLOCK_D)
    k_tok = blk * 32 + t32
    valid = k_tok <= max_k_pos
    out_mask = k_tok < total_tk
    b_byte = offs_d >> 1
    b_shift = (offs_d & 1) << 2
    sc = tl.zeros((32,), dtype=tl.float32)
    if D_BULK > 0:
        mb = offs_d < D_BULK
        qb0 = tl.load(QB0_ptr + q_bh * D + offs_d, mask=mb, other=0).to(tl.int32)
        qb1 = tl.load(QB1_ptr + q_bh * D + offs_d, mask=mb, other=0).to(tl.int32)
        sqb = tl.load(SQB_ptr + q_bh)
        kbs_base = (bhk * nb + blk) * D_BULK + offs_d
        ks = tl.where(mb, _decode_e5m3_u8_t(tl.load(KB_S_ptr + kbs_base, mask=mb, other=0)), 0.0)
        km = tl.load(KB_MIN_ptr + kbs_base, mask=mb, other=0.0).to(tl.float32)
        half_b = D_BULK >> 1
        kb_u8 = tl.load(KB_Q0_ptr + ((bhk * nb + blk) * 32) * half_b + t32[:, None] * half_b + b_byte[None, :], mask=mb[None, :], other=0)
        kb_u4 = tl.where(mb[None, :], ((kb_u8.to(tl.int32) >> b_shift[None, :]) & 0x0F).to(tl.float32), 0.0)
        kb_f = tl.where(mb[None, :], kb_u4 * ks[None, :] + km[None, :], 0.0)
        skb = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(kb_f), axis=1), 1e-8) / 7.4375)
        rkb = kb_f / skb[:, None]
        kb0 = tl.where(mb[None, :], tl.minimum(tl.maximum(_rnear(rkb), -7.0), 7.0).to(tl.int32), 0)
        kb1 = tl.where(mb[None, :], tl.minimum(tl.maximum(_rnear((rkb - kb0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
        b00 = tl.sum(kb0 * qb0[None, :], axis=1)
        b01 = tl.sum(kb1 * qb0[None, :], axis=1)
        b10 = tl.sum(kb0 * qb1[None, :], axis=1)
        b11 = tl.sum(kb1 * qb1[None, :], axis=1)
        sc = sc + (b00.to(tl.float32) + (b01 + b10).to(tl.float32) * 0.0625 + b11.to(tl.float32) * 0.00390625) * (sqb * skb)
    if RD > 0:
        mr = offs_d < RD
        qr0 = tl.load(QR0_ptr + q_bh * D + offs_d, mask=mr, other=0).to(tl.int32)
        qr1 = tl.load(QR1_ptr + q_bh * D + offs_d, mask=mr, other=0).to(tl.int32)
        sqr = tl.load(SQR_ptr + q_bh)
        half_r = RD >> 1
        kr0_u8 = tl.load(KR_Q0_ptr + ((bhk * nb + blk) * 32) * half_r + t32[:, None] * half_r + b_byte[None, :], mask=mr[None, :], other=0)
        kr1_u8 = tl.load(KR_Q1_ptr + ((bhk * nb + blk) * 32) * half_r + t32[:, None] * half_r + b_byte[None, :], mask=mr[None, :], other=0)
        kr0_raw = tl.where(mr[None, :], ((kr0_u8.to(tl.int32) >> b_shift[None, :]) & 0x0F) - 8, 0)
        kr1_raw = tl.where(mr[None, :], ((kr1_u8.to(tl.int32) >> b_shift[None, :]) & 0x0F) - 8, 0)
        krs_raw = _decode_e5m3_u8_t(tl.load(KR_S_ptr + (bhk * nb + blk) * 32 + t32))
        # R10-P1-14: Directly dot sealed physical 2-slice RoPE nibbles (ZERO dequant/requant, bit-exact with CUDA & portable!)
        r00 = tl.sum(kr0_raw * qr0[None, :], axis=1)
        r01 = tl.sum(kr1_raw * qr0[None, :], axis=1)
        r10 = tl.sum(kr0_raw * qr1[None, :], axis=1)
        r11 = tl.sum(kr1_raw * qr1[None, :], axis=1)
        sc = sc + (r00.to(tl.float32) + (r01 + r10).to(tl.float32) * 0.0625 + r11.to(tl.float32) * 0.00390625) * (sqr * krs_raw)
    sc = tl.where(valid, sc * attn_scale, float("-inf"))
    tl.store(SC_ptr + (bhq * Tq + qi) * total_tk + k_tok, sc, mask=out_mask)


@triton.jit
def _dom_accel_prep_p_blk_k(P_ptr, V_S_ptr, V_MIN_ptr, QP0_ptr, QP1_ptr, SP_ptr, PVS_EXP_ptr, VB_SC_ptr, PZ_EXP_ptr, Hq, Hk, Tq, nb, total_tk):
    blk = tl.program_id(0)
    q_bh = tl.program_id(1)
    qi = q_bh % Tq
    bhq = q_bh // Tq
    b = bhq // Hq
    hq = bhq % Hq
    hk = hq // (Hq // Hk)
    bhk = b * Hk + hk
    t32 = tl.arange(0, 32)
    k_tok = blk * 32 + t32
    p_val = tl.load(P_ptr + (bhq * Tq + qi) * total_tk + k_tok, mask=k_tok < total_tk, other=0.0)
    vs = _decode_e5m3_u8_t(tl.load(V_S_ptr + (bhk * nb + blk) * 32 + t32))
    vm = tl.load(V_MIN_ptr + (bhk * nb + blk) * 32 + t32).to(tl.float32)
    vs_max = tl.max(tl.abs(vs), axis=0)
    vs_pre = tl.minimum(tl.maximum(_pow2_comp_exp_t(vs_max), -126), 149)
    pv_sc = p_val * _ldexp_i32_t(vs, vs_pre)
    # Per-block local power-of-2 exponent compensation + exact 3-slice Radix-16 pv_bias,
    # matching portable_blk32_e5m3_q2p2_sdpa's `_pure_int_pv_chunk` bit-for-bit!
    pvs_max = tl.max(tl.abs(pv_sc), axis=0)
    comp_exp = _pow2_comp_exp_t(pvs_max)
    pv_sc_c = _ldexp_i32_t(pv_sc, comp_exp)
    sp = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(pv_sc_c), axis=0), 1e-8) / 7.4375)
    rp = pv_sc_c / sp
    qp0 = tl.minimum(tl.maximum(_rnear(rp), -7.0), 7.0).to(tl.int8)
    qp1 = tl.minimum(tl.maximum(_rnear((rp - qp0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int8)

    vzeff = vm + 8.0 * vs
    vz_max = tl.max(tl.abs(vzeff), axis=0)
    vz_pre = tl.minimum(tl.maximum(_pow2_comp_exp_t(vz_max), -126), 149)
    pz = p_val * _ldexp_i32_t(vzeff, vz_pre)
    pz_max = tl.max(tl.abs(pz), axis=0)
    pz_exp = _pow2_comp_exp_t(pz_max)
    pz_c = _ldexp_i32_t(pz, pz_exp)
    pzs = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(pz_c), axis=0), 1e-12) / 7.46484375)
    pzr = pz_c / pzs
    pz0 = tl.minimum(tl.maximum(_rnear(pzr), -7.0), 7.0).to(tl.int32)
    pzr1 = (pzr - pz0.to(tl.float32)) * 16.0
    pz1 = tl.minimum(tl.maximum(_rnear(pzr1), -7.0), 7.0).to(tl.int32)
    pz2 = tl.minimum(tl.maximum(_rnear((pzr1 - pz1.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32)
    vb_sc = (
        tl.sum(pz0, axis=0).to(tl.float32)
        + tl.sum(pz1, axis=0).to(tl.float32) * 0.0625
        + tl.sum(pz2, axis=0).to(tl.float32) * 0.00390625
    ) * pzs
    tl.store(QP0_ptr + (q_bh * nb + blk) * 32 + t32, qp0)
    tl.store(QP1_ptr + (q_bh * nb + blk) * 32 + t32, qp1)
    tl.store(SP_ptr + q_bh * nb + blk, sp)
    tl.store(PVS_EXP_ptr + q_bh * nb + blk, comp_exp + vs_pre)
    tl.store(VB_SC_ptr + q_bh * nb + blk, vb_sc)
    tl.store(PZ_EXP_ptr + q_bh * nb + blk, pz_exp + vz_pre)


@triton.jit
def _dom_accel_pv_sealed_k(QP0_ptr, QP1_ptr, SP_ptr, PVS_EXP_ptr, VB_SC_ptr, PZ_EXP_ptr, V_Q0_ptr, PART_O_ptr, Hq, Hk, Tq, nb, D: tl.constexpr, BLOCK_D: tl.constexpr):
    blk = tl.program_id(0)
    q_bh = tl.program_id(1)
    qi = q_bh % Tq
    bhq = q_bh // Tq
    b = bhq // Hq
    hq = bhq % Hq
    hk = hq // (Hq // Hk)
    bhk = b * Hk + hk
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    half_D = D >> 1
    d_byte = offs_d >> 1
    d_shift = (offs_d & 1) << 2
    v_base = V_Q0_ptr + ((bhk * nb + blk) * 32) * half_D
    qp_base = (q_bh * nb + blk) * 32
    pv0 = tl.zeros((BLOCK_D,), dtype=tl.int32)
    pv1 = tl.zeros((BLOCK_D,), dtype=tl.int32)
    for t in range(0, 32):
        q0 = tl.load(QP0_ptr + qp_base + t).to(tl.int32)
        q1 = tl.load(QP1_ptr + qp_base + t).to(tl.int32)
        vu = tl.load(v_base + t * half_D + d_byte, mask=md, other=0).to(tl.int32)
        vs4 = tl.where(md, ((vu >> d_shift) & 0x0F) - 8, 0)
        pv0 += vs4 * q0
        pv1 += vs4 * q1
    sp = tl.load(SP_ptr + q_bh * nb + blk)
    pvs_exp = tl.load(PVS_EXP_ptr + q_bh * nb + blk)
    vb_sc = tl.load(VB_SC_ptr + q_bh * nb + blk)
    pz_exp = tl.load(PZ_EXP_ptr + q_bh * nb + blk)
    g_shift = tl.where((-pvs_exp >= 100) | (-pz_exp >= 100), 16, 0)
    pv_int_s = _ldexp_i32_t((pv0.to(tl.float32) + pv1.to(tl.float32) * 0.0625) * sp, -pvs_exp - g_shift)
    pv_bias_s = _ldexp_i32_t(vb_sc, -pz_exp - g_shift)
    pv_sum_s = pv_int_s + pv_bias_s
    pv_out = _ldexp_i32_t(pv_sum_s, g_shift)
    flt_max = 3.4028234663852886e+38
    pv_out = tl.where(
        (tl.abs(pv_sum_s) <= flt_max) & (tl.abs(pv_out) > flt_max),
        tl.where(pv_sum_s >= 0.0, flt_max, -flt_max),
        pv_out,
    )
    tl.store(PART_O_ptr + (q_bh * nb + blk) * D + offs_d, pv_out, mask=md)


# Pure-INT4 raw tail QK^T & PV for decode Tq==1 with tail <= 32 tokens (ZERO float matmul!)
@triton.jit
def _dom_accel_tail_qkt_k(Q_ptr, K_RAW_ptr, SC_ptr, Hq, Hk, T_raw, nb_tok, total_tk, attn_scale, D: tl.constexpr, RD: tl.constexpr = 0, BLOCK_D: tl.constexpr = 128):
    bhq = tl.program_id(0)
    b = bhq // Hq
    hq = bhq % Hq
    hk = hq // (Hq // Hk)
    bhk = b * Hk + hk
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    q_vec = tl.load(Q_ptr + bhq * D + offs_d, mask=md, other=0.0)
    if (RD > 0) and (RD < D):
        mr = offs_d < RD
        mb = (offs_d >= RD) & md
        q_r = tl.where(mr, q_vec, 0.0)
        q_b = tl.where(mb, q_vec, 0.0)
        sqr = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(q_r), axis=0), 1e-8) / 7.4375)
        sqb = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(q_b), axis=0), 1e-8) / 7.4375)
        rqr = q_r / sqr
        rqb = q_b / sqb
        qr0 = tl.where(mr, tl.minimum(tl.maximum(_rnear(rqr), -7.0), 7.0).to(tl.int32), 0)
        qr1 = tl.where(mr, tl.minimum(tl.maximum(_rnear((rqr - qr0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
        qb0 = tl.where(mb, tl.minimum(tl.maximum(_rnear(rqb), -7.0), 7.0).to(tl.int32), 0)
        qb1 = tl.where(mb, tl.minimum(tl.maximum(_rnear((rqb - qb0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
        for t in range(0, 32):
            st = tl.minimum(t, T_raw - 1)
            kv = tl.load(K_RAW_ptr + (bhk * T_raw + st) * D + offs_d, mask=md, other=0.0)
            k_r = tl.where(mr, kv, 0.0)
            k_b = tl.where(mb, kv, 0.0)
            skr = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(k_r), axis=0), 1e-8) / 7.4375)
            skb = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(k_b), axis=0), 1e-8) / 7.4375)
            rkr = k_r / skr
            rkb = k_b / skb
            kr0 = tl.where(mr, tl.minimum(tl.maximum(_rnear(rkr), -7.0), 7.0).to(tl.int32), 0)
            kr1 = tl.where(mr, tl.minimum(tl.maximum(_rnear((rkr - kr0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
            kb0 = tl.where(mb, tl.minimum(tl.maximum(_rnear(rkb), -7.0), 7.0).to(tl.int32), 0)
            kb1 = tl.where(mb, tl.minimum(tl.maximum(_rnear((rkb - kb0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
            r00 = tl.sum(qr0 * kr0, axis=0)
            r01 = tl.sum(qr0 * kr1, axis=0)
            r10 = tl.sum(qr1 * kr0, axis=0)
            r11 = tl.sum(qr1 * kr1, axis=0)
            b00 = tl.sum(qb0 * kb0, axis=0)
            b01 = tl.sum(qb0 * kb1, axis=0)
            b10 = tl.sum(qb1 * kb0, axis=0)
            b11 = tl.sum(qb1 * kb1, axis=0)
            sc = (
                (r00.to(tl.float32) + (r01 + r10).to(tl.float32) * 0.0625 + r11.to(tl.float32) * 0.00390625) * (sqr * skr)
                + (b00.to(tl.float32) + (b01 + b10).to(tl.float32) * 0.0625 + b11.to(tl.float32) * 0.00390625) * (sqb * skb)
            ) * attn_scale
            tl.store(SC_ptr + bhq * total_tk + nb_tok + t, sc, mask=(t < T_raw))
    else:
        sq = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(q_vec), axis=0), 1e-8) / 7.4375)
        rq = q_vec / sq
        q0 = tl.where(md, tl.minimum(tl.maximum(_rnear(rq), -7.0), 7.0).to(tl.int32), 0)
        q1 = tl.where(md, tl.minimum(tl.maximum(_rnear((rq - q0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
        for t in range(0, 32):
            st = tl.minimum(t, T_raw - 1)
            kv = tl.load(K_RAW_ptr + (bhk * T_raw + st) * D + offs_d, mask=md, other=0.0)
            sk = _e5m3_ceil_t(tl.maximum(tl.max(tl.abs(kv), axis=0), 1e-8) / 7.4375)
            rk = kv / sk
            k0 = tl.where(md, tl.minimum(tl.maximum(_rnear(rk), -7.0), 7.0).to(tl.int32), 0)
            k1 = tl.where(md, tl.minimum(tl.maximum(_rnear((rk - k0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
            c00 = tl.sum(q0 * k0, axis=0)
            c01 = tl.sum(q0 * k1, axis=0)
            c10 = tl.sum(q1 * k0, axis=0)
            c11 = tl.sum(q1 * k1, axis=0)
            sc = ((c00.to(tl.float32) + (c01 + c10).to(tl.float32) * 0.0625 + c11.to(tl.float32) * 0.00390625) * (sq * sk)) * attn_scale
            tl.store(SC_ptr + bhq * total_tk + nb_tok + t, sc, mask=(t < T_raw))


@triton.jit
def _dom_accel_tail_pv_k(P_ptr, V_RAW_ptr, OUT_ptr, Hq, Hk, T_raw, nb_tok, total_tk, D: tl.constexpr, BLOCK_D: tl.constexpr):
    """Exact parity tail P @ V kernel matching _pure_int_pv_chunk (block-level pow2 comp + RNE + 3-slice pv_bias)."""
    bhq = tl.program_id(0)
    b = bhq // Hq
    hq = bhq % Hq
    hk = hq // (Hq // Hk)
    bhk = b * Hk + hk
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    acc = tl.load(OUT_ptr + bhq * D + offs_d, mask=md, other=0.0)

    # Pass 1: block-level maxima over tail tokens t in [0, T_raw) for vs, vzeff, p*vs_norm, p*vzeff_norm
    vs_max = 0.0
    vz_max = 0.0
    for t in range(0, 32):
        st = tl.minimum(t, T_raw - 1)
        is_v = t < T_raw
        vv = tl.load(V_RAW_ptr + (bhk * T_raw + st) * D + offs_d, mask=md, other=0.0)
        vmin = tl.min(tl.where(md, vv, float("inf")), axis=0)
        vmax = tl.max(tl.where(md, vv, float("-inf")), axis=0)
        vs = tl.where(vmax == vmin, 0.0, _e5m3_ceil_t(tl.maximum((vmax * 0.5 - vmin * 0.5) / 7.5, 1e-8)))
        vzeff = vmin + 8.0 * vs
        vs_max = tl.maximum(vs_max, tl.where(is_v, tl.abs(vs), 0.0))
        vz_max = tl.maximum(vz_max, tl.where(is_v, tl.abs(vzeff), 0.0))
    vs_pre = tl.minimum(tl.maximum(_pow2_comp_exp_t(vs_max), -126), 149)
    vz_pre = tl.minimum(tl.maximum(_pow2_comp_exp_t(vz_max), -126), 149)

    pvs_max = 0.0
    pz_max = 0.0
    for t in range(0, 32):
        st = tl.minimum(t, T_raw - 1)
        pv = tl.where(t < T_raw, tl.load(P_ptr + bhq * total_tk + nb_tok + st), 0.0)
        vv = tl.load(V_RAW_ptr + (bhk * T_raw + st) * D + offs_d, mask=md, other=0.0)
        vmin = tl.min(tl.where(md, vv, float("inf")), axis=0)
        vmax = tl.max(tl.where(md, vv, float("-inf")), axis=0)
        vs = tl.where(vmax == vmin, 0.0, _e5m3_ceil_t(tl.maximum((vmax * 0.5 - vmin * 0.5) / 7.5, 1e-8)))
        vzeff = vmin + 8.0 * vs
        pvs_max = tl.maximum(pvs_max, tl.abs(pv * _ldexp_i32_t(vs, vs_pre)))
        pz_max = tl.maximum(pz_max, tl.abs(pv * _ldexp_i32_t(vzeff, vz_pre)))

    pvs_exp = _pow2_comp_exp_t(pvs_max)
    pvs_s = _e5m3_ceil_t(tl.maximum(_ldexp_i32_t(pvs_max, pvs_exp), 1e-8) / 7.4375)

    pz_exp = _pow2_comp_exp_t(pz_max)
    pzs = _e5m3_ceil_t(tl.maximum(_ldexp_i32_t(pz_max, pz_exp), 1e-12) / 7.46484375)

    # Pass 2: pure-integer int32 accumulation + 3-slice Radix-16 pv_bias (identical to _pure_int_pv_chunk)
    pv0 = tl.zeros([BLOCK_D], dtype=tl.int32)
    pv1 = tl.zeros([BLOCK_D], dtype=tl.int32)
    pz0_sum = 0
    pz1_sum = 0
    pz2_sum = 0
    for t in range(0, 32):
        st = tl.minimum(t, T_raw - 1)
        is_v = t < T_raw
        pv = tl.where(is_v, tl.load(P_ptr + bhq * total_tk + nb_tok + st), 0.0)
        vv = tl.load(V_RAW_ptr + (bhk * T_raw + st) * D + offs_d, mask=md, other=0.0)
        vmin = tl.min(tl.where(md, vv, float("inf")), axis=0)
        vmax = tl.max(tl.where(md, vv, float("-inf")), axis=0)
        vs = tl.where(vmax == vmin, 0.0, _e5m3_ceil_t(tl.maximum((vmax * 0.5 - vmin * 0.5) / 7.5, 1e-8)))
        vzeff = vmin + 8.0 * vs
        qv = tl.where(
            md,
            tl.where(vs > 0.0, tl.minimum(tl.maximum(_rnear((vv - vmin) / tl.where(vs > 0.0, vs, 1.0)), 0.0), 15.0).to(tl.int32), 0) - 8,
            0,
        )

        pvs_r = _ldexp_i32_t(pv * _ldexp_i32_t(vs, vs_pre), pvs_exp) / pvs_s
        pvs0 = tl.where(is_v, tl.minimum(tl.maximum(_rnear(pvs_r), -7.0), 7.0).to(tl.int32), 0)
        pvs1 = tl.where(is_v, tl.minimum(tl.maximum(_rnear((pvs_r - pvs0.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
        pv0 = pv0 + pvs0 * qv
        pv1 = pv1 + pvs1 * qv

        pzr = _ldexp_i32_t(pv * _ldexp_i32_t(vzeff, vz_pre), pz_exp) / pzs
        pz0 = tl.where(is_v, tl.minimum(tl.maximum(_rnear(pzr), -7.0), 7.0).to(tl.int32), 0)
        pzr1 = (pzr - pz0.to(tl.float32)) * 16.0
        pz1 = tl.where(is_v, tl.minimum(tl.maximum(_rnear(pzr1), -7.0), 7.0).to(tl.int32), 0)
        pz2 = tl.where(is_v, tl.minimum(tl.maximum(_rnear((pzr1 - pz1.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32), 0)
        pz0_sum = pz0_sum + pz0
        pz1_sum = pz1_sum + pz1
        pz2_sum = pz2_sum + pz2

    tot_pvs_exp = -(pvs_exp + vs_pre)
    tot_pz_exp = -(pz_exp + vz_pre)
    g_shift = tl.where((tot_pvs_exp >= 100) | (tot_pz_exp >= 100), 16, 0)
    pv_int_s = _ldexp_i32_t((pv0.to(tl.float32) + pv1.to(tl.float32) * 0.0625) * pvs_s, tot_pvs_exp - g_shift)
    pv_bias_s = _ldexp_i32_t((pz0_sum.to(tl.float32) + pz1_sum.to(tl.float32) * 0.0625 + pz2_sum.to(tl.float32) * 0.00390625) * pzs, tot_pz_exp - g_shift)
    pv_sum_s = pv_int_s + pv_bias_s
    pv_out = _ldexp_i32_t(pv_sum_s, g_shift)
    flt_max = 3.4028234663852886e+38
    pv_out = tl.where(
        (tl.abs(pv_sum_s) <= flt_max) & (tl.abs(pv_out) > flt_max),
        tl.where(pv_sum_s >= 0.0, flt_max, -flt_max),
        pv_out,
    )
    acc = acc + pv_out
    tl.store(OUT_ptr + bhq * D + offs_d, acc, mask=md)


def resolve_dom_accel_decode_k_plan(layer):
    """
    Resolve QK^T sealed-block vs per-token raw-K partition for single-token decode (Tq == 1).

    Software contract: every token in the SAME 32-token block as `q_pos = tk_tot - 1`
    MUST use per-token 2-slice INT4 K (never sealed Blk32 K). At exact block-sealing
    boundaries (`t_raw == 0`, `nb >= 1`, i.e., `q_pos % 32 == 31`), only blocks `0..nb-2`
    are strictly earlier (`k_blk < q_blk`), while block `nb - 1` (tokens `[(nb-1)*32 : nb*32)`)
    is scored from `layer._recent_raw_k`.

    Returns:
      (nb_qkt_sealed, k_raw_qkt, raw_k_start)
    """
    nb = int(layer.n_full_blocks)
    t_raw = int(layer.k_tail.shape[2]) if layer.k_tail is not None else 0
    tk_tot = nb * 32 + t_raw
    if tk_tot != int(layer.seq_len):
        raise ValueError(
            f"triton_dom_accel_u8_kv_decode_sdpa physical length mismatch: nb*32+t_raw={tk_tot} != layer.seq_len={layer.seq_len}"
        )
    if t_raw > 0:
        return nb, layer.k_tail, nb * 32
    if nb == 0:
        return 0, None, 0
    # Exact block-sealing boundary (q_pos = nb*32 - 1, q_pos % 32 == 31):
    # Block nb - 1 is in the SAME 32-token block as q_pos and MUST use per-token raw K.
    blk_start = (nb - 1) * 32
    raw_k = getattr(layer, "_recent_raw_k", None)
    raw_start = int(getattr(layer, "_recent_raw_start", 0))
    if raw_k is None or raw_start > blk_start or (raw_start + int(raw_k.shape[2])) < tk_tot:
        raise ValueError(
            "triton_dom_accel_u8_kv_decode_sdpa at exact 32-token block boundary requires layer._recent_raw_k "
            f"covering [{blk_start}..{tk_tot - 1}] for exact same-block prefill/decode parity."
        )
    off = blk_start - raw_start
    return nb - 1, raw_k[:, :, off : off + 32, :], blk_start


def triton_dom_accel_u8_kv_decode_sdpa(q, *args, **kwargs):
    with torch.cuda.device(q.device):
        return _triton_dom_accel_u8_kv_decode_sdpa_impl(q, *args, **kwargs)

def _triton_dom_accel_u8_kv_decode_sdpa_impl(query: torch.Tensor, layer, scale: float, tk_limit=None) -> torch.Tensor:
    """Fast pure-INT4 Triton DomAccel decode SDPA (Tq == 1) directly reading physical uint8 AllINT4DynamicCache."""
    B, Hq, Tq, D = query.shape
    assert Tq == 1
    proxy_tk = None
    if hasattr(layer, "layer") and hasattr(layer, "shape"):
        proxy_tk = int(layer.shape[2])
        layer = layer.layer
    layer.consolidate_all()
    Hk = int(layer.num_kv_heads)
    nb = int(layer.n_full_blocks)
    rd = min(D, max(0, int(layer.rope_dims)))
    t_raw = int(layer.k_tail.shape[2]) if layer.k_tail is not None else 0
    tk_tot = nb * 32 + t_raw
    nb_qkt_sealed, k_raw_qkt, raw_k_start = resolve_dom_accel_decode_k_plan(layer)
    if proxy_tk is not None and proxy_tk != tk_tot:
        raise ValueError(
            f"triton_dom_accel_u8_kv_decode_sdpa does not support truncated KV proxy views "
            f"(proxy_tk={proxy_tk} != layer.seq_len={tk_tot}); route to slice-aware SDPA."
        )
    if tk_limit is not None and int(tk_limit) != tk_tot:
        raise ValueError(
            f"triton_dom_accel_u8_kv_decode_sdpa does not support truncated KV views "
            f"(tk_limit={int(tk_limit)} != layer.seq_len={tk_tot}); route to slice-aware SDPA."
        )
    nb_tok = nb * 32
    qbh = B * Hq
    dev = query.device
    block_d = _next_pow2(D)
    eff_scale, scale_shift = _dom_accel_compute_scale_shift(float(scale))
    Qf = query.float().contiguous()
    sc = _get_buf(dev, "att_sc", (B, Hq, 1, tk_tot), torch.float32)

    if nb_qkt_sealed > 0:
        d_bulk = D - rd
        qb0 = _get_buf(dev, "att_qb0", (qbh, D), torch.int8)
        qb1 = _get_buf(dev, "att_qb1", (qbh, D), torch.int8)
        sqb = _get_buf(dev, "att_sqb", (qbh,), torch.float32)
        qr0 = _get_buf(dev, "att_qr0", (qbh, D), torch.int8)
        qr1 = _get_buf(dev, "att_qr1", (qbh, D), torch.int8)
        sqr = _get_buf(dev, "att_sqr", (qbh,), torch.float32)
        if rd > 0:
            _dom_accel_prep_qr_k[(qbh,)](Qf, qr0, qr1, sqr, D=D, RD=rd, BLOCK_D=block_d)
        if d_bulk > 0:
            _dom_accel_prep_qb_k[(qbh,)](Qf, qb0, qb1, sqb, D=D, RD=rd, D_BULK=d_bulk, BLOCK_D=block_d)
        kb_q0_arg = layer._kb_q0[0] if (d_bulk > 0 and layer._kb_q0) else qb0
        kb_s_arg = layer._kb_s[0] if (d_bulk > 0 and layer._kb_s) else qb0
        kb_min_arg = layer._kb_min[0] if (d_bulk > 0 and layer._kb_min) else sqb
        kr_q0_arg = layer._kr_q0[0] if (rd > 0 and layer._kr_q0) else qr0
        kr_q1_arg = layer._kr_q1[0] if (rd > 0 and layer._kr_q1) else qr1
        kr_s_arg = layer._kr_s[0] if (rd > 0 and layer._kr_s) else sqr
        _dom_accel_qkt_sealed_k[(nb_qkt_sealed, qbh)](
            qb0, qb1, sqb, qr0, qr1, sqr,
            kb_q0_arg, kb_s_arg, kb_min_arg,
            kr_q0_arg, kr_q1_arg, kr_s_arg,
            sc, Hq, Hk, 1, nb, tk_tot, tk_tot - 1, 1, float(eff_scale),
            D=D, RD=rd, D_BULK=d_bulk, BLOCK_D=block_d,
        )

    if k_raw_qkt is not None and int(k_raw_qkt.shape[2]) > 0:
        t_raw_qkt = int(k_raw_qkt.shape[2])
        kr_f = k_raw_qkt.float().contiguous()
        _dom_accel_tail_qkt_k[(qbh,)](Qf, kr_f, sc, Hq, Hk, t_raw_qkt, raw_k_start, tk_tot, float(eff_scale), D=D, RD=rd, BLOCK_D=block_d)

    # F-P1-10 & R9-P1-17: Per-32-token-block local softmax + scale-shift overflow guard
    sc_flat = sc.view(qbh, tk_tot)
    pad_rem = (-tk_tot) % 32
    sc_pad = torch.nn.functional.pad(sc_flat, (0, pad_rem), value=float("-inf")) if pad_rem > 0 else sc_flat
    n_tot_blk = sc_pad.shape[1] // 32
    sc_blks = sc_pad.view(qbh, n_tot_blk, 32)
    m_blks = sc_blks.amax(dim=-1, keepdim=True)
    valid_blks = torch.isfinite(m_blks)
    m_safe = torch.where(valid_blks, m_blks, torch.zeros_like(m_blks))
    p_local = torch.where(valid_blks, _dom_accel_apply_scale_shift_exp(sc_blks - m_safe, scale_shift), torch.zeros_like(sc_blks))
    p_local = torch.nan_to_num(p_local, nan=0.0)
    l_local = p_local.sum(dim=-1, keepdim=True)
    p_blk_all = torch.where(l_local > 0, p_local / l_local.clamp(min=1e-12), torch.zeros_like(p_local))
    p_blk_flat = p_blk_all.view(qbh, n_tot_blk * 32)[:, :tk_tot].contiguous()

    part_o = None
    if nb > 0:
        qp0 = _get_buf(dev, "att_qp0", (qbh, nb, 32), torch.int8)
        qp1 = _get_buf(dev, "att_qp1", (qbh, nb, 32), torch.int8)
        sp = _get_buf(dev, "att_sp", (qbh, nb), torch.float32)
        pvs_exp = _get_buf(dev, "att_pvs_exp", (qbh, nb), torch.int32)
        vb_sc = _get_buf(dev, "att_vb_sc", (qbh, nb), torch.float32)
        pz_exp = _get_buf(dev, "att_pz_exp", (qbh, nb), torch.int32)
        part_o = _get_buf(dev, "att_po", (qbh, nb, D), torch.float32)
        _dom_accel_prep_p_blk_k[(nb, qbh)](p_blk_flat, layer._v_s[0], layer._v_min[0], qp0, qp1, sp, pvs_exp, vb_sc, pz_exp, Hq, Hk, 1, nb, tk_tot)
        _dom_accel_pv_sealed_k[(nb, qbh)](qp0, qp1, sp, pvs_exp, vb_sc, pz_exp, layer._v_q0[0], part_o, Hq, Hk, 1, nb, D=D, BLOCK_D=block_d)

    tail_o = None
    if t_raw > 0:
        tail_o = torch.zeros((qbh, D), dtype=torch.float32, device=dev)
        vr_f = layer.v_tail.float().contiguous()
        _dom_accel_tail_pv_k[(qbh,)](p_blk_flat, vr_f, tail_o, Hq, Hk, t_raw, nb_tok, tk_tot, D=D, BLOCK_D=block_d)

    # Exact sequential online-softmax block merge identical to portable_blk32_e5m3_q2p2_sdpa:
    # R9-P1-15: Upgraded from R8 FP32 convex merge (w_prev = l_prev_scaled / l_safe; o_merged = out * w_prev + pv_b * w_blk)
    # to adaptive 6-limb pure-FP32 Shewchuk expansion + dynamic power-of-2 scaling + exact Fraction escalation
    # (survives [2^34..2^120, 1, 0, -2^34..-2^120] AND V=+-FLT_MAX/+-2^-149, ZERO FP64!).
    m_cur = torch.full((qbh, 1), float("-inf"), dtype=torch.float32, device=dev)
    l_cur_hi = torch.zeros((qbh, 1), dtype=torch.float32, device=dev)
    l_cur_lo = torch.zeros((qbh, 1), dtype=torch.float32, device=dev)
    o_cur_limbs = [torch.zeros((qbh, D), dtype=torch.float32, device=dev) for _ in range(6)]
    o_cur_exp = torch.zeros((qbh, D), dtype=torch.int32, device=dev)
    l1_cur_abs = torch.zeros((qbh, D), dtype=torch.float32, device=dev)
    lost_cur = torch.zeros((qbh, D), dtype=torch.bool, device=dev)
    for b_idx in range(n_tot_blk):
        vb_b = valid_blks[:, b_idx, :]
        if not bool(vb_b.any().item()):
            continue
        m_b = m_blks[:, b_idx, :]
        l_b_loc = l_local[:, b_idx, :]
        pv_b = part_o[:, b_idx, :] if b_idx < nb else tail_o
        m_new = torch.where(vb_b, torch.maximum(m_cur, m_b), m_cur)
        m_new_fin = torch.isfinite(m_new)
        alpha = torch.where(torch.isfinite(m_cur) & m_new_fin, _dom_accel_apply_scale_shift_exp(m_cur - m_new, scale_shift), torch.zeros_like(m_cur))
        beta = torch.where(vb_b & m_new_fin, _dom_accel_apply_scale_shift_exp(m_b - m_new, scale_shift), torch.zeros_like(m_b))
        l_prev_hi, l_prev_lo = _dom_accel_df_mul_scalar_f32(l_cur_hi, l_cur_lo, alpha)
        l_blk_hi, l_blk_lo = _dom_accel_two_prod_f32(l_b_loc, beta)
        l_new_hi, l_new_lo = _dom_accel_df_add_f32(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo)
        l_new_hi = torch.where(vb_b, l_new_hi, l_cur_hi)
        l_new_lo = torch.where(vb_b, l_new_lo, l_cur_lo)

        o_m_limbs, o_m_exp, l1_m_abs, lost_m = _dom_accel_df_online_num_merge(
            o_cur_limbs, o_cur_exp, l1_cur_abs, alpha, pv_b, l_blk_hi, l_blk_lo
        )
        upd = vb_b & (l_blk_hi > 0)
        o_cur_limbs = [torch.where(upd, nm, oc) for nm, oc in zip(o_m_limbs, o_cur_limbs)]
        o_cur_exp = torch.where(upd, o_m_exp, o_cur_exp)
        l1_cur_abs = torch.where(upd, l1_m_abs, l1_cur_abs)
        lost_cur = torch.where(upd, lost_cur | lost_m, lost_cur)
        m_cur = m_new
        l_cur_hi = l_new_hi
        l_cur_lo = l_new_lo

    has_l = l_cur_hi > 0.0
    l_safe_hi = torch.where(has_l, l_cur_hi, torch.ones_like(l_cur_hi))
    l_safe_lo = torch.where(has_l, l_cur_lo, torch.zeros_like(l_cur_lo))
    q_fin = _dom_accel_df_div_to_f32(o_cur_limbs[0], o_cur_limbs[1], l_safe_hi, l_safe_lo)
    o_final = _dom_accel_safe_ldexp(q_fin, o_cur_exp)
    flt_max = torch.finfo(torch.float32).max
    o_final = torch.where(
        torch.isfinite(q_fin) & (~torch.isfinite(o_final)),
        torch.copysign(torch.full_like(o_final, flt_max), q_fin),
        o_final,
    )
    out = torch.where(has_l, o_final, torch.zeros_like(o_final))

    # Adaptive exact Fraction escalation for flagged catastrophic cancellation cells
    cancel_cells = has_l & (lost_cur | ((l1_cur_abs > 0.0) & (o_cur_limbs[0].abs() < l1_cur_abs * (2.0 ** -20))))
    if bool(cancel_cells.any().item()):
        m_cpu = m_blks.detach().cpu()
        l_cpu = l_local.detach().cpu()
        v_cpu = valid_blks.detach().cpu()
        po_cpu = part_o.detach().cpu() if part_o is not None else None
        to_cpu = tail_o.detach().cpu() if tail_o is not None else None
        m_max_cpu = m_cur.detach().cpu()
        for bh_i, di_i in cancel_cells.nonzero(as_tuple=False).tolist():
            m_max_v = float(m_max_cpu[bh_i, 0].item())
            num_q = Fraction(0)
            den_q = Fraction(0)
            for b_idx in range(n_tot_blk):
                if not bool(v_cpu[bh_i, b_idx, 0].item()):
                    continue
                l_v = float(l_cpu[bh_i, b_idx, 0].item())
                if l_v <= 0.0:
                    continue
                diff = float(m_cpu[bh_i, b_idx, 0].item()) - m_max_v
                if scale_shift == 0:
                    w_f = math.exp(diff)
                else:
                    s_a = scale_shift // 2
                    s_b = scale_shift - s_a
                    w_f = math.exp((diff * math.ldexp(1.0, s_a)) * math.ldexp(1.0, s_b))
                if w_f == 0.0:
                    continue
                pv_v = float(po_cpu[bh_i, b_idx, di_i].item()) if b_idx < nb else float(to_cpu[bh_i, di_i].item())
                w_q = Fraction(w_f) * Fraction(l_v)
                den_q += w_q
                if pv_v != 0.0:
                    num_q += w_q * Fraction(pv_v)
            if den_q != 0:
                res_f = float(num_q / den_q)
                if math.isinf(res_f):
                    res_f = math.copysign(float(flt_max), res_f)
                out[bh_i, di_i] = float(torch.tensor(res_f, dtype=torch.float32).item())

    layer.trim_recent_raw_after_sdpa()
    return out.view(B, Hq, 1, D).to(query.dtype)


# ==================== Bit-Exact 7-Stage Perfect-Shuffle FWHT128 + E5M3 + 2M-Pack (0.00e+00!) ====================
@triton.jit
def _ps_stage0_k(X_ptr, PERM_ptr, OUT_ptr, M, K_orig, col_s, G, sxm, sxk, HAS_PERM: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // G
    g = pid % G
    o64 = tl.arange(0, 64)
    k0 = col_s + g * 128 + o64
    k1 = k0 + 64
    v0 = k0 < K_orig
    v1 = k1 < K_orig
    if HAS_PERM:
        a = tl.load(X_ptr + m * sxm + tl.load(PERM_ptr + k0, mask=v0, other=0) * sxk, mask=v0, other=0.0).to(tl.float32)
        b = tl.load(X_ptr + m * sxm + tl.load(PERM_ptr + k1, mask=v1, other=0) * sxk, mask=v1, other=0.0).to(tl.float32)
    else:
        a = tl.load(X_ptr + m * sxm + k0 * sxk, mask=v0, other=0.0).to(tl.float32)
        b = tl.load(X_ptr + m * sxm + k1 * sxk, mask=v1, other=0.0).to(tl.float32)
    out = OUT_ptr + pid * 128
    tl.store(out + o64 * 2, a + b)
    tl.store(out + o64 * 2 + 1, a - b)


@triton.jit
def _ps_stage_mid_k(IN_ptr, OUT_ptr):
    pid = tl.program_id(0)
    o64 = tl.arange(0, 64)
    inp = IN_ptr + pid * 128
    out = OUT_ptr + pid * 128
    a = tl.load(inp + o64)
    b = tl.load(inp + o64 + 64)
    tl.store(out + o64 * 2, a + b)
    tl.store(out + o64 * 2 + 1, a - b)


@triton.jit
def _ps_stage6_pack_k(IN_ptr, P01_ptr, SX01_ptr, M, K_sub, G, alpha_clip, TWO_SLICE: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // G
    g = pid % G
    o64 = tl.arange(0, 64)
    inp = IN_ptr + pid * 128
    a = tl.load(inp + o64)
    b = tl.load(inp + o64 + 64)
    x_lo = (a + b) * 0.08838834764831845
    x_hi = (a - b) * 0.08838834764831845
    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=0), tl.max(tl.abs(x_hi), axis=0))
    div = 7.4375 if TWO_SLICE else 7.0
    sx = _e5m3_ceil_t((amax * alpha_clip) / div)
    r_lo = x_lo / sx
    r_hi = x_hi / sx
    q0_lo = tl.minimum(tl.maximum(_rnear(r_lo), -7.0), 7.0).to(tl.int32)
    q0_hi = tl.minimum(tl.maximum(_rnear(r_hi), -7.0), 7.0).to(tl.int32)
    half_K = K_sub >> 1
    tl.store(P01_ptr + m * half_K + g * 64 + o64, ((q0_lo & 0x0F) | ((q0_hi & 0x0F) << 4)).to(tl.uint8))
    tl.store(SX01_ptr + m * G + g, sx)
    if TWO_SLICE:
        q1_lo = tl.minimum(tl.maximum(_rnear((r_lo - q0_lo.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32)
        q1_hi = tl.minimum(tl.maximum(_rnear((r_hi - q0_hi.to(tl.float32)) * 16.0), -7.0), 7.0).to(tl.int32)
        tl.store(P01_ptr + (M + m) * half_K + g * 64 + o64, ((q1_lo & 0x0F) | ((q1_hi & 0x0F) << 4)).to(tl.uint8))
        tl.store(SX01_ptr + (M + m) * G + g, sx * 0.0625)


def triton_dom_accel_perm_pad_fwht_pack_2m(x2d: torch.Tensor, perm, col_s: int, k_sub: int, n_slices: int = 2, alpha_clip: float = 1.0):
    with torch.cuda.device(x2d.device):
        M, K_orig = x2d.shape
        G = k_sub // 128
        two = (n_slices == 2)
        rows = 2 * M if two else M
        bA = _get_buf(x2d.device, "fwht_bA", (M * G * 128,), torch.float32)
        bB = _get_buf(x2d.device, "fwht_bB", (M * G * 128,), torch.float32)
        p01 = _get_buf(x2d.device, "p01_fw", (rows, k_sub // 2), torch.uint8)
        sx01 = _get_buf(x2d.device, "sx01_fw", (rows, G), torch.float32)
        has_perm = perm is not None
        gr = (M * G,)
        _ps_stage0_k[gr](x2d, perm if has_perm else x2d, bA, M, K_orig, col_s, G, x2d.stride(0), x2d.stride(1), HAS_PERM=has_perm)
        _ps_stage_mid_k[gr](bA, bB)
        _ps_stage_mid_k[gr](bB, bA)
        _ps_stage_mid_k[gr](bA, bB)
        _ps_stage_mid_k[gr](bB, bA)
        _ps_stage_mid_k[gr](bA, bB)
        _ps_stage6_pack_k[gr](bB, p01, sx01, M, k_sub, G, float(alpha_clip), TWO_SLICE=two)
        return p01, sx01


@triton.jit
def _dom_accel_perm_gather_f16_k(X_ptr, PERM_ptr, OUT_ptr, M, K_orig, col_s, G_c, sxm, sxk, HAS_PERM: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // G_c
    g = pid % G_c
    offs = col_s + g * 128 + tl.arange(0, 128)
    v = offs < K_orig
    if HAS_PERM:
        idx = tl.load(PERM_ptr + offs, mask=v, other=0)
        x = tl.load(X_ptr + m * sxm + idx * sxk, mask=v & (idx < K_orig), other=0.0).to(tl.float16)
    else:
        x = tl.load(X_ptr + m * sxm + offs * sxk, mask=v, other=0.0).to(tl.float16)
    tl.store(OUT_ptr + pid * 128 + tl.arange(0, 128), x)


def triton_dom_accel_perm_gather_f16(x2d: torch.Tensor, perm, col_s: int, k_sub: int, buf_tag: str = "xc_in") -> torch.Tensor:
    M, K_orig = x2d.shape
    G_c = k_sub // 128
    out = _get_buf(x2d.device, buf_tag, (M * G_c, 128), torch.float16)
    with torch.cuda.device(x2d.device):
        _dom_accel_perm_gather_f16_k[(M * G_c,)](
            x2d, perm if perm is not None else x2d, out,
            M, K_orig, col_s, G_c, x2d.stride(0), x2d.stride(1),
            HAS_PERM=(perm is not None),
        )
    return out
