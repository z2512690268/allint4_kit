#!/usr/bin/env python3
"""OrthFisherE8M0SRAdamW: 100% Pure-Integer State AND Step E8M0 Optimizer with Pure-Int Newton-Schulz.

Dogfooding-complete design (ZERO floating-point bits in persistent state AND ZERO
floating-point arithmetic inside the core AdamW EMA / isqrt / SR / Newton-Schulz step):
  1. ZERO floating-point bits in persistent optimizer state:
       - m_q:      int8  (1st moment payload in [-127, 127])
       - m_exp:    int8  (E8M0 pure-integer power-of-2 exponent per block, 2^-126..2^127)
       - v_q:      uint8 (2nd moment sqrt payload in [0, 255])
       - v_exp:    int8  (E8M0 pure-integer power-of-2 exponent per block, 2^-126..2^127)
     Eliminates FP16 subnormal underflow at large-model small gradients (1e-8) while
     compressing persistent optimizer state ~3.94x (2.03125 vs 8.0 bytes/param vs
     FP32 AdamW `m`+`v` states; master weights and gradients accounted separately).
  2. 100% Pure-Integer Step Arithmetic (`pure_int_compute=True`, default):
       - Block-aligned int64 EMA for m and v^2 (zero torch.sqrt / torch.log2 / torch.ldexp)
       - Exact 31-step binary-search integer square root (`_int_isqrt_i64`)
       - Exact unbiased pure-integer stochastic rounding (`torch.randint` bit-remainder comparison)
       - Pure-int64 2-step Newton-Schulz orthogonalization (`newton_schulz_orthogonalize_pure_int`)
         running natively on CPU (`torch.matmul` int64) and CUDA (`triton_int64_bmm`).
  3. Clean external PyTorch boundary:
       - When used with standard PyTorch float `nn.Parameter`, converts `p.grad` once at
         entry and applies `(u_q, u_exp)` once at exit; `step_pure_int_tensors()` executes
         the entire optimizer step strictly on integer tensors with ZERO float ops!
"""

from __future__ import annotations

from itertools import chain
import math
from typing import Dict, Iterable, Optional, Tuple

import torch
from torch.optim import Optimizer

try:
    from allint4.core.triton_pure_int import HAS_TRITON, triton_int64_bmm
except ImportError:
    try:
        from triton_pure_int import HAS_TRITON, triton_int64_bmm
    except ImportError:
        HAS_TRITON = False
        triton_int64_bmm = None


# ============================================================================
# 100% Pure-Integer Primitives (ZERO floating-point ops inside!)
# ============================================================================

def _int_bit_length_i64(n: torch.Tensor) -> torch.Tensor:
    """Exact floor(log2(n)) for non-negative int64 tensor (returns 0 for n <= 1). Zero float ops."""
    t = n.to(torch.int64).clamp(min=0)
    b = torch.zeros_like(t)
    for shift in (32, 16, 8, 4, 2, 1):
        cond = t >= (1 << shift)
        b = torch.where(cond, b + shift, b)
        t = torch.where(cond, t >> shift, t)
    return b


def _int_isqrt_i64(n: torch.Tensor) -> torch.Tensor:
    """Exact floor(sqrt(n)) for non-negative int64 tensor in [0, 2^62 - 1]. Zero float ops."""
    n = n.to(torch.int64).clamp(min=0)
    res = torch.zeros_like(n)
    bit = 1 << 30
    for _ in range(31):
        cand = res | bit
        res = torch.where(cand * cand <= n, cand, res)
        bit >>= 1
    return res


def _int_matmul_i64(a: torch.Tensor, b: torch.Tensor, shift: int = 0) -> torch.Tensor:
    """100% pure-int64 matrix multiply (A @ B + round) >> shift on both CPU and CUDA."""
    assert a.dtype == torch.int64 and b.dtype == torch.int64
    if a.is_cuda:
        assert HAS_TRITON and triton_int64_bmm is not None, "CUDA pure-int64 matmul requires Triton"
        if a.ndim == 2:
            return triton_int64_bmm(a.unsqueeze(0), b.unsqueeze(0), shift=shift).squeeze(0)
        return triton_int64_bmm(a, b, shift=shift)
    acc = torch.matmul(a, b)
    if shift > 0:
        acc = (acc + (1 << (shift - 1))) >> shift
    return acc


def _int_sr_rshift(val: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """
    Unbiased pure-integer stochastic right-shift floor(val / 2^shift) + Bernoulli(rem / 2^shift).
    Supports per-block `shift` tensor (broadcastable to `val`). ZERO floating-point ops!
    """
    pos_sh = shift.clamp(min=0, max=60)
    neg_sh = (-shift).clamp(min=0, max=30)
    floor_q = val >> pos_sh
    rem = val - (floor_q << pos_sh)  # always in [0, 2^pos_sh - 1] even for val < 0!
    # Map rem / 2^pos_sh to exact 30-bit integer threshold in [0, 2^30)
    rem_30 = torch.where(
        pos_sh <= 30,
        rem << (30 - pos_sh).clamp(min=0),
        rem >> (pos_sh - 30).clamp(min=0),
    )
    u = torch.randint(0, 1 << 30, val.shape, dtype=torch.int64, device=val.device)
    inc = torch.where(pos_sh > 0, (u < rem_30).to(torch.int64), torch.zeros_like(val))
    pos_out = floor_q + inc
    neg_out = val << neg_sh
    return torch.where(shift >= 0, pos_out, neg_out)


def _int_repack_e8m0_signed_i8(
    val_q: torch.Tensor, e_work: torch.Tensor, q_bits: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Re-pack block-scaled int64 [B, BS] (representing val_q * 2^(e_work - q_bits))
    into (m_q: int8 [-127, 127], m_exp: int8) via pure-int bit-length + pure-int SR!
    """
    max_abs = val_q.abs().amax(dim=-1, keepdim=True)  # [B, 1]
    is_zero = max_abs == 0
    b = _int_bit_length_i64(max_abs.clamp(min=1))
    # Choose shift sh so max_abs / 2^sh <= 127: start at sh = b - 6
    sh = b - 6
    # Guard edge case where max_abs > 127 * 2^sh (e.g. max_abs = 255, b=7, sh=1 -> 255 > 254)
    pos_sh = sh.clamp(min=0, max=54)
    need_up = (sh >= 0) & (max_abs > (127 << pos_sh))
    sh = torch.where(need_up, sh + 1, sh)

    exp_raw = e_work.view(-1, 1) - q_bits + sh
    exp_clamped = exp_raw.clamp(-126, 127)
    eff_sh = sh + (exp_clamped - exp_raw)

    q = _int_sr_rshift(val_q, eff_sh).clamp(-127, 127)
    q = torch.where(is_zero, torch.zeros_like(q), q).to(torch.int8)
    exp_i8 = torch.where(is_zero, torch.full_like(exp_clamped, -126), exp_clamped).to(torch.int8)
    return q.reshape(-1), exp_i8.reshape(-1)


def _int_repack_e8m0_unsigned_u8(
    val_q: torch.Tensor, e_work: torch.Tensor, q_bits: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Re-pack non-negative block-scaled int64 [B, BS] (representing val_q * 2^(e_work - q_bits))
    into (v_q: uint8 [0, 255], v_exp: int8) via pure-int bit-length + pure-int SR!
    """
    val_nn = val_q.clamp(min=0)
    max_abs = val_nn.amax(dim=-1, keepdim=True)
    is_zero = max_abs == 0
    b = _int_bit_length_i64(max_abs.clamp(min=1))
    sh = b - 7
    pos_sh = sh.clamp(min=0, max=54)
    need_up = (sh >= 0) & (max_abs > (255 << pos_sh))
    sh = torch.where(need_up, sh + 1, sh)

    exp_raw = e_work.view(-1, 1) - q_bits + sh
    exp_clamped = exp_raw.clamp(-126, 127)
    eff_sh = sh + (exp_clamped - exp_raw)

    q = _int_sr_rshift(val_nn, eff_sh).clamp(0, 255)
    q = torch.where(is_zero, torch.zeros_like(q), q).to(torch.uint8)
    exp_i8 = torch.where(is_zero, torch.full_like(exp_clamped, -126), exp_clamped).to(torch.int8)
    return q.reshape(-1), exp_i8.reshape(-1)


def newton_schulz_orthogonalize_pure_int(mat_i64: torch.Tensor, steps: int = 2) -> torch.Tensor:
    """
    100% pure-int64 2-step Newton-Schulz orthogonalization preserving exact Frobenius norm!
    Zero floating-point ops; works natively on both CPU and CUDA (via triton_int64_bmm).
    """
    assert mat_i64.dtype == torch.int64
    if mat_i64.ndim not in (2, 3):
        return mat_i64
    orig_shape = mat_i64.shape
    is_2d = mat_i64.ndim == 2
    x = mat_i64.unsqueeze(0) if is_2d else mat_i64  # [E, M, N]
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2).contiguous()

    # Downshift per matrix so sum(x_s^2) < 2^58 (zero overflow in int64!)
    max_abs = x.abs().amax(dim=(1, 2), keepdim=True)  # [E, 1, 1]
    b_max = _int_bit_length_i64(max_abs.clamp(min=1))
    mn_bits = _int_bit_length_i64(torch.full_like(b_max, max(1, x.shape[1] * x.shape[2]))) + 1
    # Need 2*(b_max + 1 - ds) + mn_bits <= 58 => ds = max(0, b_max + 1 - (58 - mn_bits)//2)
    ds = (b_max + 1 - ((58 - mn_bits) >> 1)).clamp(min=0)
    x_s = x >> ds
    sum_sq = (x_s * x_s).sum(dim=(1, 2), keepdim=True)  # [E, 1, 1]
    orig_norm = _int_isqrt_i64(sum_sq).clamp(min=1)

    # Normalize each matrix to unit Frobenius norm in Q20: ||X||_F == 2^20
    # Signed exact integer division (x_s << 20) / orig_norm
    num = x_s << 20
    sign = torch.where(num < 0, -torch.ones_like(num), torch.ones_like(num))
    X = sign * ((num.abs() + (orig_norm >> 1)) // orig_norm)  # [E, M, N] in Q20

    for _ in range(steps):
        A = _int_matmul_i64(X, X.transpose(1, 2).contiguous(), shift=20)
        AX = _int_matmul_i64(A, X, shift=20)
        X = (3 * X - AX + 1) >> 1

    # Preserve exact Frobenius norm (orig_norm << ds)
    x_sum_sq = (X * X).sum(dim=(1, 2), keepdim=True)
    x_norm = _int_isqrt_i64(x_sum_sq).clamp(min=1)
    # Rescale X * orig_norm / x_norm without overflowing int64:
    # Since |X| <= 2^20 and orig_norm <= 2^29, |X * orig_norm| <= 2^49 << 2^63!
    prod = X * orig_norm
    psign = torch.where(prod < 0, -torch.ones_like(prod), torch.ones_like(prod))
    out = (psign * ((prod.abs() + (x_norm >> 1)) // x_norm)) << ds

    if transposed:
        out = out.transpose(1, 2).contiguous()
    if is_2d:
        out = out.squeeze(0)
    return out.reshape(orig_shape)


def _scalar_to_q_exp(val: float, q_bits: int = 16) -> Tuple[int, int]:
    """Encode positive Python scalar into (mantissa_int in [2^(q-1), 2^q), exp_int) with val ~= m * 2^(e - q)."""
    if val <= 0.0:
        return 0, -126
    m, e = math.frexp(val)  # m in [0.5, 1.0), val = m * 2^e
    return int(round(m * (1 << q_bits))), int(e)


def step_pure_int_block_adamw(
    m_q: torch.Tensor,
    m_exp: torch.Tensor,
    v_q: torch.Tensor,
    v_exp: torch.Tensor,
    g_q16: torch.Tensor,
    g_exp: torch.Tensor,
    step: int,
    orig_shape: Tuple[int, ...],
    orig_numel: int,
    block_size: int = 64,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    use_orth: bool = True,
    ns_steps: int = 2,
    orth_blend: float = 1.0,
    min_orth_dim: int = 16,
) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    100% PURE-INTEGER E8M0 AdamW + Newton-Schulz core update (ZERO floating-point ops!).
    Inputs:
      m_q [N_pad] int8, m_exp [B] int8, v_q [N_pad] uint8, v_exp [B] int8
      g_q16 [B, BS] int64 (representing g = g_q16 * 2^(g_exp - 16)), g_exp [B] int8
    Returns:
      (u_q20 [orig_shape] int64, e_u_global int, m_q_new, m_exp_new, v_q_new, v_exp_new)
      where true update tensor is u_q20 * 2^(e_u_global - 20).
    """
    B = g_q16.shape[0]
    m_blk = m_q.to(torch.int64).view(B, block_size)
    v_blk = v_q.to(torch.int64).view(B, block_size)
    me = m_exp.to(torch.int64).view(B, 1)
    ve = v_exp.to(torch.int64).view(B, 1)
    ge = g_exp.to(torch.int64).view(B, 1)

    b1_q20 = int(round(beta1 * (1 << 20)))
    ob1_q20 = (1 << 20) - b1_q20
    b2_q20 = int(round(beta2 * (1 << 20)))
    ob2_q20 = (1 << 20) - b2_q20
    HALF_Q20 = 1 << 19

    # 1. Pure-int64 1st moment EMA in Q16 at block exponent e_m_work = max(me + 7, ge)
    e_m_work = torch.maximum(me + 7, ge)
    g_m_sh = (e_m_work - ge).clamp(min=0, max=60)
    g_m_aligned = g_q16 >> g_m_sh
    m_sh = e_m_work - (me + 16)  # >= -9 always, so left shift <= 9 -> |m_aligned| <= 65024 < 2^16!
    m_aligned = torch.where(
        m_sh >= 0,
        m_blk >> m_sh.clamp(min=0, max=60),
        m_blk << (-m_sh).clamp(min=0, max=9),
    )
    m_new_q16 = (b1_q20 * m_aligned + ob1_q20 * g_m_aligned + HALF_Q20) >> 20
    m_q_new, m_exp_new = _int_repack_e8m0_signed_i8(m_new_q16, e_m_work, q_bits=16)

    # 2. Pure-int64 2nd moment EMA + exact integer isqrt in Q16 at block exponent e_v_work = max(ve + 8, ge)
    e_v_work = torch.maximum(ve + 8, ge)
    g_v_sh = (e_v_work - ge).clamp(min=0, max=60)
    g_v_aligned = g_q16.abs() >> g_v_sh
    v_sh = e_v_work - (ve + 16)  # >= -8 always, so left shift <= 8 -> v_aligned <= 65280 < 2^16!
    v_aligned = torch.where(
        v_sh >= 0,
        v_blk >> v_sh.clamp(min=0, max=60),
        v_blk << (-v_sh).clamp(min=0, max=8),
    )
    # v_aligned^2 <= 2^32, times 2^20 <= 2^52 << 2^63 (ZERO OVERFLOW!)
    v_sq_q32 = (b2_q20 * (v_aligned * v_aligned) + ob2_q20 * (g_v_aligned * g_v_aligned) + HALF_Q20) >> 20
    sv_new_q16 = _int_isqrt_i64(v_sq_q32)
    v_q_new, v_exp_new = _int_repack_e8m0_unsigned_u8(sv_new_q16, e_v_work, q_bits=16)

    # 3. Pure-int64 bias-corrected AdamW ratio: u = m_hat / (sqrt_v_hat + eps)
    bc1_inv_q16 = int(round((1.0 / (1.0 - beta1 ** step)) * (1 << 16)))
    bc2_inv_q16 = int(round((1.0 / math.sqrt(1.0 - beta2 ** step)) * (1 << 16)))
    eps_m_q16, eps_e = _scalar_to_q_exp(eps, q_bits=16)

    # Scale m_hat and sv_hat keeping exact exponents
    m_hat_q16 = (m_new_q16 * bc1_inv_q16 + 32768) >> 16
    # sv_hat_raw = sv_new_q16 * bc2_inv_q16 >> 16 can exceed 2^16 at step=1 (by ~32x); keep extra exponent headroom!
    sv_bc_shift = max(0, (bc2_inv_q16.bit_length() - 16))
    sv_hat_q16 = (sv_new_q16 * bc2_inv_q16) >> (16 + sv_bc_shift)
    e_sv_hat = e_v_work + sv_bc_shift

    e_denom = torch.maximum(e_sv_hat, torch.full_like(e_sv_hat, eps_e))
    sv_d = sv_hat_q16 >> (e_denom - e_sv_hat).clamp(min=0, max=60)
    eps_d = torch.full_like(sv_d, eps_m_q16) >> (e_denom - eps_e).clamp(min=0, max=60)
    denom_q16 = (sv_d + eps_d).clamp(min=1)

    # u_blk_q20 represents u = u_blk_q20 * 2^(e_m_work - e_denom - 20)
    # Signed integer division: (m_hat_q16 << 20) / denom_q16
    num = m_hat_q16 << 20
    sign = torch.where(num < 0, -torch.ones_like(num), torch.ones_like(num))
    u_blk_q20 = sign * ((num.abs() + (denom_q16 >> 1)) // denom_q16)
    e_u_blk = e_m_work - e_denom  # [B, 1]

    # Align all blocks to one tensor-wide power-of-2 exponent e_u_global (zero overflow!)
    # Check bit-length of u_blk_q20 per block so max |u_global| stays in [2^19, 2^28]
    blk_max = u_blk_q20.abs().amax(dim=-1, keepdim=True)
    nz_blk = blk_max > 0
    if bool(nz_blk.any()):
        # Effective top bit of each block's update = e_u_blk + bitlen(blk_max) - 20
        top_exp = torch.where(
            nz_blk,
            e_u_blk + _int_bit_length_i64(blk_max.clamp(min=1)) - 20,
            torch.full_like(e_u_blk, -1000),
        )
        e_u_global = int(top_exp.max().item()) + 1
    else:
        e_u_global = -126

    sh_u = e_u_global - e_u_blk  # shift to bring u_blk_q20 -> Q20 at e_u_global
    u_aligned = torch.where(
        sh_u >= 0,
        u_blk_q20 >> sh_u.clamp(min=0, max=60),
        u_blk_q20 << (-sh_u).clamp(min=0, max=20),
    )
    u_flat = u_aligned.reshape(-1)[:orig_numel].reshape(orig_shape)

    # 4. Pure-int64 2-step Newton-Schulz Orthogonalization!
    if use_orth and len(orig_shape) in (2, 3) and min(orig_shape[-2], orig_shape[-1]) >= min_orth_dim:
        orth_u = newton_schulz_orthogonalize_pure_int(u_flat, steps=ns_steps)
        if orth_blend < 1.0:
            ob_q20 = int(round(orth_blend * (1 << 20)))
            u_flat = (((1 << 20) - ob_q20) * u_flat + ob_q20 * orth_u + HALF_Q20) >> 20
        else:
            u_flat = orth_u

    return u_flat, e_u_global, m_q_new, m_exp_new, v_q_new, v_exp_new


# ============================================================================
# External Float-Boundary Adapters (ONLY for PyTorch float nn.Parameter interop)
# ============================================================================

def _encode_float_grad_to_e8m0_q16(grad: torch.Tensor, block_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Boundary ingest: pack external PyTorch float gradient into exact block-E8M0 (g_q16 [B, BS] int64, g_exp [B] int8)."""
    flat = grad.reshape(-1).to(torch.float32)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    is_zero = amax == 0.0
    safe = torch.where(is_zero, torch.ones_like(amax), amax)
    _, e = torch.frexp(safe)
    # amax in [0.5, 1.0) * 2^e => amax / 2^e in [0.5, 1.0) => (blocks / 2^e) * 2^16 in (-65536, 65536)!
    g_exp = torch.where(is_zero, torch.full_like(e, -126), e.clamp(-126, 127)).to(torch.int8)
    scale_inv = torch.ldexp(torch.ones_like(safe), (16 - g_exp.to(torch.int32)))
    g_q16 = torch.round(blocks * scale_inv).to(torch.int64)
    g_q16 = torch.where(is_zero, torch.zeros_like(g_q16), g_q16)
    return g_q16, g_exp.reshape(-1), n


def newton_schulz_orthogonalize(mat: torch.Tensor, steps: int = 2) -> torch.Tensor:
    """
    Fast 2-step Newton-Schulz orthogonalization preserving exact Frobenius norm.
    Executes 100% pure-int64 Newton-Schulz internally (zero float matmuls!).
    """
    if mat.dtype == torch.int64:
        return newton_schulz_orthogonalize_pure_int(mat, steps=steps)
    if mat.ndim not in (2, 3):
        return mat
    # Quantize external float matrix cleanly into Q20 int64, run pure-int64 NS, convert back
    amax = mat.abs().amax().clamp(min=1e-30)
    _, e = torch.frexp(amax.to(torch.float32))
    scale_in = torch.ldexp(torch.ones((), dtype=torch.float32, device=mat.device), (20 - e.to(torch.int32)))
    mat_i64 = torch.round(mat.to(torch.float32) * scale_in).to(torch.int64)
    out_i64 = newton_schulz_orthogonalize_pure_int(mat_i64, steps=steps)
    scale_out = torch.ldexp(torch.ones((), dtype=torch.float32, device=mat.device), (e.to(torch.int32) - 20))
    return (out_i64.to(torch.float32) * scale_out).to(mat.dtype)


class OrthFisherE8M0SRAdamW(Optimizer):
    """Zero-float-bit E8M0 AdamW with 100% pure-integer step & Newton-Schulz orthogonalization."""

    _INT_STATE_DTYPES: Dict[str, torch.dtype] = {
        "m_q": torch.int8,
        "m_exp": torch.int8,
        "v_q": torch.uint8,
        "v_exp": torch.int8,
    }

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        block_size: int = 64,
        use_orth: bool = True,
        ns_steps: int = 2,
        orth_blend: float = 1.0,
        min_orth_dim: int = 16,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            block_size=block_size,
            use_orth=use_orth,
            ns_steps=ns_steps,
            orth_blend=orth_blend,
            min_orth_dim=min_orth_dim,
        )
        super().__init__(params, defaults)

    def state_memory_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    def count_float_state_tensors(self) -> int:
        count = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    count += 1
        return count

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore optimizer state while strictly preserving zero-float integer dtypes."""
        raw_state = state_dict.get("state", {})
        sanitized_state = {}
        saved_int_tensors: Dict[object, Dict[str, Tuple[torch.Tensor, torch.dtype]]] = {}

        for param_id, p_state in raw_state.items():
            if not isinstance(p_state, dict):
                sanitized_state[param_id] = p_state
                continue
            kept = {}
            ints: Dict[str, Tuple[torch.Tensor, torch.dtype]] = {}
            for k, v in p_state.items():
                if isinstance(v, torch.Tensor) and (
                    k in self._INT_STATE_DTYPES or (not v.is_floating_point() and not v.is_complex())
                ):
                    target_dtype = self._INT_STATE_DTYPES.get(k, v.dtype)
                    ints[k] = (v, target_dtype)
                else:
                    kept[k] = v
            sanitized_state[param_id] = kept
            if ints:
                saved_int_tensors[param_id] = ints

        sanitized_sd = {**state_dict, "state": sanitized_state}
        super().load_state_dict(sanitized_sd)

        if not saved_int_tensors:
            return

        saved_groups = state_dict["param_groups"]
        id_map = dict(
            zip(
                chain.from_iterable(g["params"] for g in saved_groups),
                chain.from_iterable(g["params"] for g in self.param_groups),
            )
        )
        for saved_id, ints in saved_int_tensors.items():
            if saved_id not in id_map:
                continue
            param = id_map[saved_id]
            st = self.state[param]
            for k, (tensor, target_dtype) in ints.items():
                st[k] = tensor.detach().to(device=param.device, dtype=target_dtype, copy=True)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            bs = group["block_size"]
            use_orth = group["use_orth"]
            ns_steps = group["ns_steps"]
            orth_blend = group["orth_blend"]
            min_dim = group["min_orth_dim"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g_q16, g_exp, n = _encode_float_grad_to_e8m0_q16(p.grad, bs)
                B = g_q16.shape[0]
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["numel"] = n
                    state["m_q"] = torch.zeros(B * bs, dtype=torch.int8, device=p.device)
                    state["m_exp"] = torch.full((B,), -126, dtype=torch.int8, device=p.device)
                    state["v_q"] = torch.zeros(B * bs, dtype=torch.uint8, device=p.device)
                    state["v_exp"] = torch.full((B,), -126, dtype=torch.int8, device=p.device)

                state["step"] += 1
                u_q20, e_u_global, m_q_new, m_exp_new, v_q_new, v_exp_new = step_pure_int_block_adamw(
                    state["m_q"],
                    state["m_exp"],
                    state["v_q"],
                    state["v_exp"],
                    g_q16,
                    g_exp,
                    step=state["step"],
                    orig_shape=tuple(p.shape),
                    orig_numel=n,
                    block_size=bs,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    use_orth=use_orth,
                    ns_steps=ns_steps,
                    orth_blend=orth_blend,
                    min_orth_dim=min_dim,
                )

                state["m_q"] = m_q_new
                state["m_exp"] = m_exp_new
                state["v_q"] = v_q_new
                state["v_exp"] = v_exp_new
                state["numel"] = n

                # Apply decoupled weight decay & integer update at the PyTorch Parameter boundary
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                u_scale = math.ldexp(1.0, e_u_global - 20)
                p.add_(u_q20.to(p.dtype), alpha=-lr * u_scale)

        return loss


def _self_test() -> None:
    torch.manual_seed(0)
    # 1. Verify pure-int E8M0 parity vs FP32 AdamW under 2e-6 tiny gradients + 80x outliers
    dim_in, dim_out = 128, 128
    w0 = torch.randn(dim_out, dim_in)
    w_fp32 = torch.nn.Parameter(w0.clone())
    w_e8m0 = torch.nn.Parameter(w0.clone())
    opt_ref = torch.optim.AdamW([w_fp32], lr=1e-5, weight_decay=0.01)
    opt_e8m0 = OrthFisherE8M0SRAdamW([w_e8m0], lr=1e-5, weight_decay=0.01, use_orth=False)

    target = torch.randn(dim_out, dim_in) * 2e-6
    target[:, 0] *= 80.0
    for _ in range(20):
        opt_ref.zero_grad()
        opt_e8m0.zero_grad()
        l_ref = ((w_fp32 - w0 - target) ** 2).mean()
        l_e8m0 = ((w_e8m0 - w0 - target) ** 2).mean()
        l_ref.backward()
        l_e8m0.backward()
        opt_ref.step()
        opt_e8m0.step()

    assert opt_e8m0.count_float_state_tensors() == 0, "Persistent state must have 0 float tensors!"
    fp32_state_bytes = w0.numel() * 8
    e8m0_state_bytes = opt_e8m0.state_memory_bytes()
    comp_ratio = fp32_state_bytes / e8m0_state_bytes
    rel_diff = abs(l_e8m0.item() - l_ref.item()) / (abs(l_ref.item()) + 1e-12)
    assert comp_ratio > 3.7, f"Expected >3.7x compression, got {comp_ratio:.2f}x"
    assert rel_diff < 1e-2, f"Pure-int E8M0 drifted too far under tiny grads: {rel_diff}"

    # 2. Verify pure-int64 Newton-Schulz orthogonalization compresses kappa & preserves exact Frobenius norm
    torch.manual_seed(7)
    u_mat, _ = torch.linalg.qr(torch.randn(64, 64))
    s_vals = torch.logspace(0, -2, 64)
    a_mat = u_mat @ torch.diag(s_vals) @ u_mat.t()
    b_true = torch.randn(64, 64)
    y_true = a_mat @ b_true

    spiked = u_mat @ torch.diag(torch.cat([torch.tensor([20.0, 10.0]), torch.ones(62)])) @ u_mat.t()
    spiked_orth = newton_schulz_orthogonalize(spiked, steps=2)
    norm_ratio = (torch.linalg.norm(spiked_orth) / torch.linalg.norm(spiked)).item()
    sv_raw = torch.linalg.svdvals(spiked)
    sv_orth = torch.linalg.svdvals(spiked_orth)
    kappa_raw = (sv_raw[0] / sv_raw[-1]).item()
    kappa_orth = (sv_orth[0] / sv_orth[-1]).item()
    assert abs(norm_ratio - 1.0) < 1e-4, f"Norm ratio drifted: {norm_ratio}"
    assert kappa_orth < kappa_raw * 0.75, f"Expected NS to compress kappa: {kappa_raw:.2f} -> {kappa_orth:.2f}"

    p_adam = torch.nn.Parameter(torch.zeros(64, 64))
    p_orth = torch.nn.Parameter(torch.zeros(64, 64))
    o_adam = torch.optim.AdamW([p_adam], lr=2e-2, weight_decay=0.0)
    o_orth = OrthFisherE8M0SRAdamW([p_orth], lr=2e-2, weight_decay=0.0, use_orth=True)
    l0 = ((a_mat @ p_orth - y_true) ** 2).mean().item()
    for _ in range(30):
        o_adam.zero_grad()
        o_orth.zero_grad()
        la = ((a_mat @ p_adam - y_true) ** 2).mean()
        lo = ((a_mat @ p_orth - y_true) ** 2).mean()
        la.backward()
        lo.backward()
        o_adam.step()
        o_orth.step()
    assert lo.item() < l0 * 0.25 and lo.item() <= la.item() * 1.10, (
        f"Expected OrthFisher ({lo.item():.4f}) to converge near/below AdamW ({la.item():.4f})"
    )

    # 3. Verify checkpoint save/reload (`load_state_dict`) preserves zero-float dtypes & bit-identical resume
    for p_dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(123)
        p_orig = torch.nn.Parameter(torch.randn(64, dtype=p_dtype))
        p_orig.grad = torch.linspace(-2.0, 2.0, 64, dtype=p_dtype)
        opt_orig = OrthFisherE8M0SRAdamW([p_orig], lr=1e-3, use_orth=False)
        opt_orig.step()
        opt_orig.state[p_orig]["v_q"][0] = 251
        opt_orig.state[p_orig]["v_q"][1] = 255
        opt_orig.state[p_orig]["m_q"][0] = -127
        opt_orig.state[p_orig]["m_exp"][0] = -42
        opt_orig.state[p_orig]["v_exp"][0] = 37

        sd = opt_orig.state_dict()
        p_resumed = torch.nn.Parameter(p_orig.detach().clone())
        opt_resumed = OrthFisherE8M0SRAdamW([p_resumed], lr=1e-3, use_orth=False)
        opt_resumed.load_state_dict(sd)

        assert opt_resumed.count_float_state_tensors() == 0
        assert opt_resumed.state_memory_bytes() == opt_orig.state_memory_bytes()
        for k, exp_dtype in OrthFisherE8M0SRAdamW._INT_STATE_DTYPES.items():
            t_orig = opt_orig.state[p_orig][k]
            t_res = opt_resumed.state[p_resumed][k]
            assert t_res.dtype == exp_dtype and torch.equal(t_res, t_orig)

        g_next = torch.randn(64, dtype=p_dtype)
        p_orig.grad = g_next.clone()
        p_resumed.grad = g_next.clone()
        torch.manual_seed(999)
        opt_orig.step()
        torch.manual_seed(999)
        opt_resumed.step()
        assert torch.equal(p_orig.detach(), p_resumed.detach()), f"Resumed step diverged for {p_dtype}!"
        assert opt_resumed.count_float_state_tensors() == 0

    print(
        f"[orthfisher_e8m0_adamw PASS (100% PURE-INT STEP + PURE-INT NS)] "
        f"float_state_tensors=0 | compression={comp_ratio:.2f}x | "
        f"tiny_grad_rel_diff={rel_diff:.2e} | norm_ratio={norm_ratio:.6f} | "
        f"kappa: {kappa_raw:.2f}->{kappa_orth:.2f}"
    )


if __name__ == "__main__":
    _self_test()
