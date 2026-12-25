#!/usr/bin/env python3
"""
Zero-Exp, Zero-Calibration, Finite-Support Pure-INT64 Attention Weighting
(`allint4/core/zero_exp_attention.py`).

Replaces transcendental Softmax `exp(s - s_max)` with pure-integer repeated squaring
using **ZERO calibration data, ZERO lookup tables, ZERO exp(), and ZERO floating-point ops**:

  1. `cubic_inner` (Recommended Smooth Variant — Zero Calibration, Zero Boundary Jump, O(1/p^2)):
       psi_p(s) = (ReLU(1 + x/p) * (1 + x^2 / (2 p^2)))^p  /  sum(...)
       where x = s - s_max <= 0, p = 2^k in {4, 8, 16}.
     - Factors cleanly as u(t) = ReLU(1 + t) * (1 + t^2 / 2) = 1 + t + t^2/2 + t^3/2 on t in [-1, 0]:
       strictly monotone (u'(t) = 1 + t + 3t^2/2 >= 8/9 > 0), u(-1) = 0 (C^(p-1)-smooth at x = -p,
       ZERO jump discontinuity!), and ln(u(t))^p = x + x^3/(3 p^2) + O(x^4/p^3) = O(1/p^2) accuracy.

  2. `quad_inner` (Zero Calibration, O(1/p^2) analytical accuracy, 2^-p boundary step at x = -p):
       psi_p(s) = 1_{x > -p} * (1 + x/p + x^2 / (2 p^2))^p  /  sum(...)
       where x = s - s_max <= 0, p = 2^k in {4, 8, 16}.
     - Because ln(1 + t + t^2/2)^p = x - x^3 / (6 p^2) + O(x^4 / p^3), the entire O(1/p)
       over-sharpening bias of naive (1 + x/p)^p cancels analytically in 1 integer multiply!
     - Boundary note: at x = -p^+, u(-1^+) = 1/2 so unnormalized weight jumps from 2^-p to 0 at x = -p
       (use `cubic_inner` when C^(p-1) boundary continuity at x = -p is required).
     - Exact zero weight for all x <= -p (eliminates Softmax's log(T) dilution wall and
       enables Axiom II Plane-0 pruning whenever s_ub <= s_max_lb - p).
     - Power-of-2 p = 2^k reduces x/p to a pure bit-shift `x >> k`, t^2/2 to 1 multiply + 1 shift,
       and `^p` to exactly `k` integer squarings (`k=2` for p=4, `k=3` for p=8, `k=4` for p=16).

  3. `exact_mean` (Zero Calibration, exact first-moment conservation on (-inf, 0]):
       psi_p(s) = ReLU(1 + x / (p + 2))^p / sum(...)

  4. `calibrated_1d` (Optional 1 uint8 per head, e.g., 784 B for 28L x 28H):
       psi_p(s) = ReLU(1 + (k_u8 / (16 * p)) * x)^p / sum(...)

Strict Zero-Float Guarantee:
  - Built exclusively on `pure_int_lib.py` with dynamic `FixedPointSpec(q_shift)` (Q8 .. Q52).
  - Enforced by `pure_int_lib.audit_zero_float_source(__file__) == []`.
  - Exact `0 ULP` bit-identity across Pure Python Stdlib, PyTorch CPU, PyTorch CUDA,
    and Fused Triton CUDA (`tl.int64`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

try:
    from allint4.core.pure_int_lib import (  # noqa: E402
        FixedPointSpec,
        q_div_vec,
        resolve_spec,
        stdlib_q_div_vec,
    )
except ImportError:  # pragma: no cover
    _CORE_DIR = Path(__file__).resolve().parent
    if str(_CORE_DIR) not in sys.path:
        sys.path.insert(0, str(_CORE_DIR))
    from pure_int_lib import (  # noqa: E402
        FixedPointSpec,
        q_div_vec,
        resolve_spec,
        stdlib_q_div_vec,
    )

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _power_of_two_k(p: int) -> int:
    if p <= 0 or (p & (p - 1)) != 0:
        raise ValueError(f"p must be a power of 2 (e.g. 4, 8, 16), got {p}")
    return p.bit_length() - 1


def _stdlib_q_mul_scalar(a: int, b: int, sp: FixedPointSpec) -> int:
    lo = sp.lo_bits
    mask = sp.lo_mask
    if not sp.use_two_sided_split:
        s_hi = a * (b >> lo)
        s_lo = a * (b & mask)
        return (s_hi + ((s_lo + sp.half_q) >> lo)) >> sp.hi_bits
    ah, al = a >> lo, a & mask
    bh, bl = b >> lo, b & mask
    c1 = ah * bl + al * bh + ((al * bl + sp.half_q) >> lo)
    if sp.hi_bits == lo:
        return ah * bh + (c1 >> lo)
    return (ah * bh + (c1 >> lo)) >> 1


def _tensor_q_mul_elem(a: Any, b: Any, sp: FixedPointSpec) -> Any:
    lo = sp.lo_bits
    mask = sp.lo_mask
    if not sp.use_two_sided_split:
        s_hi = a * (b >> lo)
        s_lo = a * (b & mask)
        return (s_hi + ((s_lo + sp.half_q) >> lo)) >> sp.hi_bits
    ah, al = a >> lo, a & mask
    bh, bl = b >> lo, b & mask
    c1 = ah * bl + al * bh + ((al * bl + sp.half_q) >> lo)
    if sp.hi_bits == lo:
        return ah * bh + (c1 >> lo)
    return (ah * bh + (c1 >> lo)) >> 1


# =============================================================================
# 1. Zero-Dependency Pure-Python Stdlib Implementation
# =============================================================================

def stdlib_zero_exp_weights(
    scores_q: Sequence[int],
    p: int = 8,
    mode: str = "quad_inner",
    spec: Union[FixedPointSpec, int, None] = None,
    k_u8: int = 16,
) -> List[int]:
    """
    100% pure-integer zero-exp attention weighting in dynamic `Q{q_shift}`.
    Returns normalized Q{q_shift} weights summing to ~one_q (exact 0 outside finite support!).
    """
    sp = resolve_spec(spec)
    k_pow = _power_of_two_k(p)
    if not scores_q:
        return []
    s_max = max(scores_q)
    one_q = sp.one_q
    cut_neg = -(p << sp.q_shift)
    weights: List[int] = []

    for s in scores_q:
        x = s - s_max  # <= 0
        if mode == "quad_inner":
            if x <= cut_neg:
                weights.append(0)
                continue
            t = x >> k_pow  # exact x / p (arithmetic shift)
            t2_half = _stdlib_q_mul_scalar(t, t, sp) >> 1
            u = one_q + t + t2_half
            if u < 0:
                u = 0
        elif mode == "cubic_inner":
            if x <= cut_neg:
                weights.append(0)
                continue
            t = x >> k_pow  # exact x / p in (-1, 0]
            lin = one_q + t
            if lin <= 0:
                weights.append(0)
                continue
            t2_half = _stdlib_q_mul_scalar(t, t, sp) >> 1
            u = _stdlib_q_mul_scalar(lin, one_q + t2_half, sp)
            if u <= 0:
                weights.append(0)
                continue
        elif mode == "exact_mean":
            # ReLU(1 + x / (p + 2))
            p2 = p + 2
            # Signed symmetric rounding division toward -inf / nearest
            t = -((-x + (p2 >> 1)) // p2) if x < 0 else 0
            u = one_q + t
            if u <= 0:
                weights.append(0)
                continue
        elif mode == "calibrated_1d":
            # ReLU(1 + (k_u8 / (16 * p)) * x)
            sh = 4 + k_pow
            u = one_q + ((x * int(k_u8)) >> sh)
            if u <= 0:
                weights.append(0)
                continue
        else:
            raise ValueError(
                f"Unknown mode '{mode}'; expected 'quad_inner', 'cubic_inner', 'exact_mean', or 'calibrated_1d'"
            )

        w = u
        for _ in range(k_pow):
            w = _stdlib_q_mul_scalar(w, w, sp)
        weights.append(w)

    denom = sum(weights)
    if denom <= 0:
        denom = 1
    return stdlib_q_div_vec(weights, denom, spec=sp)


# =============================================================================
# 2. Fused Triton Pure-INT64 GPU Kernel (Dynamic Q8..Q52, Zero Float PTX!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _triton_zero_exp_quad_power_kernel(
        S_ptr,
        Out_ptr,
        stride_row,
        N,
        BLOCK_N: tl.constexpr,
        Q_SHIFT: tl.constexpr,
        ONE_Q: tl.constexpr,
        HALF_Q: tl.constexpr,
        LO_BITS: tl.constexpr,
        HI_BITS: tl.constexpr,
        LO_MASK: tl.constexpr,
        TWO_SIDED: tl.constexpr,
        K_POW: tl.constexpr,
        CUT_NEG: tl.constexpr,
        DIV_CHUNK: tl.constexpr,
        DIV_STEPS: tl.constexpr,
        DIV_LAST: tl.constexpr,
        USE_CUBIC: tl.constexpr,
    ):
        """
        Single-launch fused pure-`int64` Quad-Inner / Cubic-Inner Zero-Exp Attention kernel.
        Computes:
          x = s - s_max
          if USE_CUBIC == 0: u = 1_{x > -p} * (1 + t + (t^2 >> 1))
          if USE_CUBIC == 1: u = ReLU(1 + t) * (1 + (t^2 >> 1))  (C^(p-1)-smooth at x = -p!)
          w = u^(2^k)  (k exact integer squarings!)
          out = (w << Q_SHIFT) / sum(w)
        ZERO float instructions anywhere in PTX!
        """
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * stride_row

        neg_inf = -(tl.full([], 1, dtype=tl.int64) << 61)
        s = tl.load(S_ptr + base + offs, mask=mask, other=neg_inf).to(tl.int64)
        s_max = tl.max(s, axis=0)
        x = s - s_max

        active = mask & (x > CUT_NEG)
        t = x >> K_POW
        # t2 = q_mul(t, t)
        if TWO_SIDED == 0:
            t2 = (t * (t >> LO_BITS) + ((t * (t & LO_MASK) + HALF_Q) >> LO_BITS)) >> HI_BITS
        else:
            th, tl_ = t >> LO_BITS, t & LO_MASK
            c1 = 2 * th * tl_ + ((tl_ * tl_ + HALF_Q) >> LO_BITS)
            if HI_BITS == LO_BITS:
                t2 = th * th + (c1 >> LO_BITS)
            else:
                t2 = (th * th + (c1 >> LO_BITS)) >> 1
        if USE_CUBIC == 0:
            u = ONE_Q + t + (t2 >> 1)
            u = tl.where(active & (u > 0), u, 0)
        else:
            lin = tl.where(active & ((ONE_Q + t) > 0), ONE_Q + t, 0)
            fac = ONE_Q + (t2 >> 1)
            if TWO_SIDED == 0:
                u = (lin * (fac >> LO_BITS) + ((lin * (fac & LO_MASK) + HALF_Q) >> LO_BITS)) >> HI_BITS
            else:
                lh, ll = lin >> LO_BITS, lin & LO_MASK
                fh, fl = fac >> LO_BITS, fac & LO_MASK
                uc1 = lh * fl + ll * fh + ((ll * fl + HALF_Q) >> LO_BITS)
                if HI_BITS == LO_BITS:
                    u = lh * fh + (uc1 >> LO_BITS)
                else:
                    u = (lh * fh + (uc1 >> LO_BITS)) >> 1
            u = tl.where(active & (u > 0), u, 0)

        w = u
        for _ in tl.static_range(0, K_POW):
            if TWO_SIDED == 0:
                w = (w * (w >> LO_BITS) + ((w * (w & LO_MASK) + HALF_Q) >> LO_BITS)) >> HI_BITS
            else:
                wh, wl = w >> LO_BITS, w & LO_MASK
                wc1 = 2 * wh * wl + ((wl * wl + HALF_Q) >> LO_BITS)
                if HI_BITS == LO_BITS:
                    w = wh * wh + (wc1 >> LO_BITS)
                else:
                    w = (wh * wh + (wc1 >> LO_BITS)) >> 1

        denom = tl.sum(w, axis=0)
        denom = tl.where(denom < 1, 1, denom)
        half_d = denom >> 1

        # Exact dynamic multi-step integer long division: (w << Q_SHIFT) / denom
        rem = w
        acc = tl.zeros((BLOCK_N,), dtype=tl.int64)
        for step in tl.static_range(0, DIV_STEPS):
            if step < DIV_STEPS - 1:
                n_st = rem << DIV_CHUNK
                q_st = n_st // denom
                rem = n_st - q_st * denom
                acc = (acc << DIV_CHUNK) + q_st
            else:
                n_st = rem << DIV_LAST
                q_st = (n_st + half_d) // denom
                acc = (acc << DIV_LAST) + q_st

        tl.store(Out_ptr + base + offs, acc, mask=mask)


# =============================================================================
# 3. PyTorch CPU / CUDA / Fused Triton Entrypoint (0-ULP Exact!)
# =============================================================================

def zero_exp_attention_weights_int64(
    scores_q: Any,
    p: int = 8,
    mode: str = "quad_inner",
    spec: Union[FixedPointSpec, int, None] = None,
    k_u8: Optional[Any] = None,
    use_triton: bool = True,
) -> Any:
    """
    100% Pure-INT64 Zero-Exp Attention Weighting on PyTorch CPU / CUDA / Fused Triton.
    Input:  `scores_q` int64 `[..., N]` in dynamic `Q{q_shift}`.
    Output: `probs_q`  int64 `[..., N]` in `Q{q_shift}` summing to `~one_q`, with literal `0`
            for all elements outside finite support `[-p, 0]`!
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for zero_exp_attention_weights_int64.")
    if scores_q.dtype != torch.int64:
        raise TypeError(f"Expected int64 scores_q, got {scores_q.dtype}")
    sp = resolve_spec(spec)
    k_pow = _power_of_two_k(p)
    orig_shape = scores_q.shape
    N = int(orig_shape[-1])
    flat = scores_q.reshape(-1, N).contiguous()
    M = int(flat.shape[0])

    if (
        use_triton
        and _HAS_TRITON
        and mode in ("quad_inner", "cubic_inner")
        and flat.is_cuda
        and N <= 4096
    ):
        block_n = 1
        while block_n < N:
            block_n <<= 1
        sched = sp.div_schedule
        out = torch.empty_like(flat)
        _triton_zero_exp_quad_power_kernel[(M,)](
            flat,
            out,
            flat.stride(0),
            N,
            BLOCK_N=block_n,
            Q_SHIFT=sp.q_shift,
            ONE_Q=sp.one_q,
            HALF_Q=sp.half_q,
            LO_BITS=sp.lo_bits,
            HI_BITS=sp.hi_bits,
            LO_MASK=sp.lo_mask,
            TWO_SIDED=1 if sp.use_two_sided_split else 0,
            K_POW=k_pow,
            CUT_NEG=-(p << sp.q_shift),
            DIV_CHUNK=sp.div_chunk_bits,
            DIV_STEPS=len(sched),
            DIV_LAST=sched[-1],
            USE_CUBIC=1 if mode == "cubic_inner" else 0,
        )
        return out.reshape(orig_shape)

    s_max = flat.amax(dim=-1, keepdim=True)
    x = flat - s_max  # <= 0
    one_q = sp.one_q
    if mode == "quad_inner":
        cut_neg = -(p << sp.q_shift)
        active = x > cut_neg
        t = x >> k_pow
        t2_half = _tensor_q_mul_elem(t, t, sp) >> 1
        u = torch.where(active, (one_q + t + t2_half).clamp(min=0), torch.zeros_like(x))
    elif mode == "cubic_inner":
        cut_neg = -(p << sp.q_shift)
        active = x > cut_neg
        t = x >> k_pow
        lin = (one_q + t).clamp(min=0)
        t2_half = _tensor_q_mul_elem(t, t, sp) >> 1
        u_raw = _tensor_q_mul_elem(lin, one_q + t2_half, sp)
        u = torch.where(active, u_raw.clamp(min=0), torch.zeros_like(x))
    elif mode == "exact_mean":
        p2 = p + 2
        t = -torch.div(-x + (p2 >> 1), p2, rounding_mode="trunc")
        u = (one_q + t).clamp(min=0)
    elif mode == "calibrated_1d":
        if k_u8 is None:
            k_scale = torch.full((M, 1), 16, dtype=torch.int64, device=flat.device)
        else:
            k_scale = k_u8.to(dtype=torch.int64, device=flat.device).reshape(M, 1)
        sh = 4 + k_pow
        u = (one_q + ((x * k_scale) >> sh)).clamp(min=0)
    else:
        raise ValueError(f"Unknown mode '{mode}'")

    w = u
    for _ in range(k_pow):
        w = _tensor_q_mul_elem(w, w, sp)
    denom = w.sum(dim=-1).clamp(min=1)
    probs = q_div_vec(w, denom, spec=sp)
    return probs.reshape(orig_shape)


# =============================================================================
# 4. 1-Pass E8M0 Bit-Shift Online Softmax (Pure-INT64 Cody-Waite 2^u + Bit-Shift Merge)
# =============================================================================
# NOTE on terminology & scope:
#   - Unlike `quad_inner` above (which genuinely replaces exp() with a finite-support
#     algebraic kernel), `e8m0_online_attention_int64` implements exact Softmax in pure
#     int64 via Cody-Waite base-2 range reduction (s/ln2 = e + u, |u| <= 1/2) + Taylor 2^u,
#     replacing FlashAttention's floating-point `exp(m_old - m_new)` chunk rescaling with
#     pure integer right-shift `>> (E_new - E_old)` and eliminating the 2-pass global s_max
#     pre-scan.
#   - Associativity boundary: right-shifting `>>` at chunk merges truncates low bits, so it
#     is NOT strictly Kulisch-associative like fixed-grid Q32 linear accumulation (guard bits
#     yield 0 ULP across chunk=16/32/64/full at Q16/Q26/Q32, whereas Q48 shows ~52 ULP
#     chunk-size sensitivity).

# Exact 18-digit integer ratios for ln(2)^r / r! (r = 1..13) — ZERO float literals!
_E8M0_TAYLOR_NUMS_1E18 = (
    693147180559945309,   # r=1:  ln(2)
    240226506959100712,   # r=2:  ln(2)^2 / 2!
    55504108664821580,    # r=3:  ln(2)^3 / 3!
    9618129107628477,     # r=4:  ln(2)^4 / 4!
    1333355814642844,     # r=5:  ln(2)^5 / 5!
    154035303933816,      # r=6:  ln(2)^6 / 6!
    15252733804060,       # r=7:  ln(2)^7 / 7!
    1321548679024,        # r=8:  ln(2)^8 / 8!
    101780860092,         # r=9:  ln(2)^9 / 9!
    7054911620,           # r=10: ln(2)^10 / 10!
    444553827,            # r=11: ln(2)^11 / 11!
    25678436,             # r=12: ln(2)^12 / 12!
    1369149,              # r=13: ln(2)^13 / 13!
)
_E8M0_TAYLOR_DEN = 1000000000000000000
# Strict upper bounds * 10^18 for pure-integer Lagrange remainder evaluation:
_E8M0_LN2_UB_1E18 = 693147180559945310
_E8M0_SQRT2_UB_1E18 = 1414213562373095049

_E8M0_Q52 = 52
_E8M0_ONE52 = 1 << _E8M0_Q52
_E8M0_LO26 = 26
_E8M0_MASK26 = (1 << _E8M0_LO26) - 1
_E8M0_HALF26 = 1 << (_E8M0_LO26 - 1)


def closed_form_e8m0_degree(target_bits: int) -> int:
    """
    Zero-empirical-parameter closed-form Lagrange remainder degree m*(b) for 2^u on |u| <= 1/2:
      m*(b) = min { m in N : sqrt(2) * (ln 2)^(m+1) / ((m+1)! * 2^(m+1)) < 2^(-(b + 1)) }
    Computed strictly with exact arbitrary-precision Python integers (ZERO float!).
    Examples: b=11 -> 4, b=16 -> 5, b=24 -> 7, b=32 -> 9, b=42 -> 11, b=48 -> 12, b=52 -> 13.
    """
    if target_bits < 1:
        raise ValueError(f"target_bits must be >= 1, got {target_bits}")
    fact = 1
    ln2_pow = 1
    den_pow = 1
    for m in range(1, 14):
        mp1 = m + 1
        fact *= mp1
        ln2_pow *= _E8M0_LN2_UB_1E18
        den_pow *= _E8M0_TAYLOR_DEN
        # Check sqrt(2) * ln2^(m+1) / ((m+1)! * 2^(m+1)) < 1 / 2^(target_bits + 1)
        # <=> sqrt2_ub * ln2_ub^(m+1) * 2^(target_bits + 1) < (m+1)! * 2^(m+1) * 10^(18*(m+2))
        lhs = (_E8M0_SQRT2_UB_1E18 * ln2_pow) << (target_bits + 1)
        rhs = (fact * den_pow * _E8M0_TAYLOR_DEN) << mp1
        if lhs < rhs:
            return m
    return 13


def _e8m0_poly_coeffs_q52(deg: int) -> List[int]:
    """Exact Q52 integer Taylor coefficients round(2^52 * ln(2)^r / r!) for r = 1..deg (ZERO float!)."""
    if deg < 2 or deg > 13:
        raise ValueError(f"deg must be in [2, 13], got {deg}")
    den = _E8M0_TAYLOR_DEN
    half = den >> 1
    return [((_E8M0_TAYLOR_NUMS_1E18[r] << _E8M0_Q52) + half) // den for r in range(deg)]


def _mul_q52_signed_scalar(a: int, b: int) -> int:
    ah, al = a >> _E8M0_LO26, a & _E8M0_MASK26
    bh, bl = b >> _E8M0_LO26, b & _E8M0_MASK26
    mid = ah * bl + al * bh + ((al * bl + _E8M0_HALF26) >> _E8M0_LO26)
    return ah * bh + ((mid + _E8M0_HALF26) >> _E8M0_LO26)


def _mul_q52_signed_tensor(a: Any, b: Any) -> Any:
    ah, al = a >> _E8M0_LO26, a & _E8M0_MASK26
    bh, bl = b >> _E8M0_LO26, b & _E8M0_MASK26
    mid = ah * bl + al * bh + ((al * bl + _E8M0_HALF26) >> _E8M0_LO26)
    return ah * bh + ((mid + _E8M0_HALF26) >> _E8M0_LO26)


def _e8m0_shift_term_scalar(val: int, b_weight: int, r_shift: int) -> int:
    d = b_weight - r_shift
    if d >= 0:
        return val << d
    return val >> (-d)


def _e8m0_shift_term_tensor(val: Any, b_weight: int, r_shift: int) -> Any:
    d = b_weight - r_shift
    if d >= 0:
        return val << d
    return val >> (-d)


def _e8m0_div_schedule(r_shift: int) -> List[int]:
    """Overflow-free chunked integer long-division schedule for total shift r_shift (<= 6 bits/step)."""
    steps: List[int] = []
    rem = r_shift
    while rem > 6:
        steps.append(6)
        rem -= 6
    if rem > 0:
        steps.append(rem)
    return steps


def _stdlib_signed_long_div(num: int, den: int, r_shift: int) -> int:
    """Exact signed overflow-free integer division round((num << r_shift) / den) using <=6-bit steps."""
    if den < 1:
        den = 1
    while den >= (1 << 55):
        den = (den + 1) >> 1
        num = num >> 1
    neg = num < 0
    anum = -num if neg else num
    q = anum // den
    rem = anum - q * den
    sched = _e8M0_sched = _e8m0_div_schedule(r_shift)
    n_st = len(_e8M0_sched)
    for idx, ch in enumerate(sched):
        n_cur = rem << ch
        if idx < n_st - 1:
            qs = n_cur // den
            rem = n_cur - qs * den
        else:
            qs = (n_cur + (den >> 1)) // den
        q = (q << ch) + qs
    return -q if neg else q


def stdlib_e8m0_online_attention(
    s_tilde_q: Sequence[int],
    v_q: Sequence[Sequence[int]],
    chunk_size: int = 32,
    deg: Optional[int] = None,
    spec: Union[FixedPointSpec, int, None] = None,
) -> List[int]:
    """
    Zero-dependency Pure-Python Stdlib 1-Pass E8M0 Bit-Shift Online Softmax
    (ZERO 2-pass global s_max pre-scan, ZERO float, ZERO empirical parameters!).

    Decomposes s_tilde = s / ln(2) = e_j + u_j with e_j = round(s_tilde), u_j in [-1/2, +1/2],
    evaluates 2^{u_j} via exact Q52 Taylor polynomial of closed-form Lagrange degree m*(q_shift),
    streams tiles of `chunk_size`, and merges running (O, Z, E) via pure integer bit-shift
    (replacing FlashAttention's float exp(m_old - m_new) rescale).
    Matches PyTorch CPU, CUDA, and Fused Triton to strict `0 ULP` for fixed `chunk_size`!
    """
    sp_out = resolve_spec(spec)
    q_out = sp_out.q_shift
    m_deg = closed_form_e8m0_degree(q_out) if deg is None else int(deg)
    cs = _e8m0_poly_coeffs_q52(m_deg)

    T = len(s_tilde_q)
    if T == 0:
        return []
    D = len(v_q[0])
    half_out = 1 << (q_out - 1)
    u_lshift = _E8M0_Q52 - q_out
    q_o = min(46, q_out + 12)
    r_shift = 40 + q_out - q_o
    v_lo_bits = max(4, (q_out + 1) >> 1)
    v_mask = (1 << v_lo_bits) - 1
    w_mask = (1 << 20) - 1

    O_run = [0] * D
    Z_run = 0
    E_run: Optional[int] = None

    for st in range(0, T, chunk_size):
        ed = min(T, st + chunk_size)
        e_list: List[int] = []
        p_list: List[int] = []
        for idx in range(st, ed):
            sc = int(s_tilde_q[idx])
            ej = (sc + half_out) >> q_out
            u52 = (sc - (ej << q_out)) << u_lshift
            acc = cs[-1]
            for c in reversed(cs[:-1]):
                acc = _mul_q52_signed_scalar(acc, u52) + c
            pj = _E8M0_ONE52 + _mul_q52_signed_scalar(u52, acc)
            e_list.append(ej)
            p_list.append(pj)

        E_c = max(e_list)
        w40_list: List[int] = []
        Z_c = 0
        for ej, pj in zip(e_list, p_list):
            dc = E_c - ej
            if dc >= 52:
                w40 = 0
            else:
                w52 = pj >> dc
                w40 = (w52 + 2048) >> 12
            w40_list.append(w40)
            Z_c += w40

        O_c = [0] * D
        for d_i in range(D):
            s_hh = 0
            s_hl = 0
            s_lh = 0
            s_ll = 0
            for j_off, w40 in enumerate(w40_list):
                wh = w40 >> 20
                wl = w40 & w_mask
                vj = int(v_q[st + j_off][d_i])
                vh = vj >> v_lo_bits
                vl = vj & v_mask
                s_hh += wh * vh
                s_hl += wh * vl
                s_lh += wl * vh
                s_ll += wl * vl
            O_c[d_i] = (
                _e8m0_shift_term_scalar(s_hh, 20 + v_lo_bits, r_shift)
                + _e8m0_shift_term_scalar(s_hl, 20, r_shift)
                + _e8m0_shift_term_scalar(s_lh, v_lo_bits, r_shift)
                + _e8m0_shift_term_scalar(s_ll, 0, r_shift)
            )

        if E_run is None:
            O_run, Z_run, E_run = O_c, Z_c, E_c
        else:
            E_new = E_c if E_c > E_run else E_run
            sh_old = E_new - E_run
            sh_new = E_new - E_c
            O_run = [
                (0 if sh_old >= 55 else (O_run[k] >> sh_old))
                + (0 if sh_new >= 55 else (O_c[k] >> sh_new))
                for k in range(D)
            ]
            Z_run = (0 if sh_old >= 55 else (Z_run >> sh_old)) + (0 if sh_new >= 55 else (Z_c >> sh_new))
            E_run = E_new

    return [_stdlib_signed_long_div(O_run[k], Z_run, r_shift) for k in range(D)]


if _HAS_TRITON:

    @triton.jit
    def _triton_mul_q52_signed(a, b):
        MASK26: tl.constexpr = 67108863
        HALF26: tl.constexpr = 33554432
        ah = a >> 26
        al = a & MASK26
        bh = b >> 26
        bl = b & MASK26
        mid = ah * bl + al * bh + ((al * bl + HALF26) >> 26)
        return ah * bh + ((mid + HALF26) >> 26)

    @triton.jit
    def _triton_e8m0_online_attn_kernel(
        S_ptr,       # [M, T] int64 in Q{Q_OUT}
        V_ptr,       # [M, T, D] int64 in Q{Q_OUT}
        Out_ptr,     # [M, D] int64 in Q{Q_OUT}
        stride_sm, stride_st,
        stride_vm, stride_vt, stride_vd,
        stride_om, stride_od,
        T,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CHUNK: tl.constexpr,
        Q_OUT: tl.constexpr,
        R_SHIFT: tl.constexpr,
        V_LO_BITS: tl.constexpr,
        DEG: tl.constexpr,
        C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr, C4: tl.constexpr,
        C5: tl.constexpr, C6: tl.constexpr, C7: tl.constexpr, C8: tl.constexpr,
        C9: tl.constexpr, C10: tl.constexpr, C11: tl.constexpr, C12: tl.constexpr,
        C13: tl.constexpr,
        DIV_STEPS: tl.constexpr,
        DIV_LAST: tl.constexpr,
    ):
        """
        Single-launch Fused Pure-INT64 1-Pass E8M0 Bit-Shift Online Attention Kernel (1 row/program).
        Streams tiles of CHUNK keys/values and merges (O, Z, E) strictly by integer right-shift `>>`.
        ZERO s_max pre-scan, ZERO exp(), ZERO float PTX instructions anywhere!
        """
        row = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        offs_c = tl.arange(0, CHUNK)

        ONE52: tl.constexpr = 4503599627370496
        HALF_OUT: tl.constexpr = 1 << (Q_OUT - 1)
        U_LSHIFT: tl.constexpr = 52 - Q_OUT
        W_MASK20: tl.constexpr = 1048575
        V_MASK: tl.constexpr = (1 << V_LO_BITS) - 1
        NEG_SENT: tl.constexpr = -1000000000
        D_HH: tl.constexpr = (20 + V_LO_BITS) - R_SHIFT
        D_HL: tl.constexpr = 20 - R_SHIFT
        D_LH: tl.constexpr = V_LO_BITS - R_SHIFT
        D_LL: tl.constexpr = -R_SHIFT

        O_run = tl.zeros((BLOCK_D,), dtype=tl.int64)
        Z_run = tl.full([], 0, dtype=tl.int64)
        E_run = tl.full([], NEG_SENT, dtype=tl.int64)
        has_run = tl.full([], 0, dtype=tl.int64)

        n_chunks = tl.cdiv(T, CHUNK)
        for ci in range(0, n_chunks):
            t_idx = ci * CHUNK + offs_c
            m_c = t_idx < T
            sc = tl.load(S_ptr + row * stride_sm + t_idx * stride_st, mask=m_c, other=0).to(tl.int64)
            ej = (sc + HALF_OUT) >> Q_OUT
            u52 = (sc - (ej << Q_OUT)) << U_LSHIFT

            # Compile-time unrolled Horner evaluation for 2^u on |u| <= 1/2 in Q52
            acc = tl.zeros((CHUNK,), dtype=tl.int64)
            if DEG >= 13:
                acc = _triton_mul_q52_signed(acc, u52) + C13
            if DEG >= 12:
                acc = _triton_mul_q52_signed(acc, u52) + C12
            if DEG >= 11:
                acc = _triton_mul_q52_signed(acc, u52) + C11
            if DEG >= 10:
                acc = _triton_mul_q52_signed(acc, u52) + C10
            if DEG >= 9:
                acc = _triton_mul_q52_signed(acc, u52) + C9
            if DEG >= 8:
                acc = _triton_mul_q52_signed(acc, u52) + C8
            if DEG >= 7:
                acc = _triton_mul_q52_signed(acc, u52) + C7
            if DEG >= 6:
                acc = _triton_mul_q52_signed(acc, u52) + C6
            if DEG >= 5:
                acc = _triton_mul_q52_signed(acc, u52) + C5
            if DEG >= 4:
                acc = _triton_mul_q52_signed(acc, u52) + C4
            if DEG >= 3:
                acc = _triton_mul_q52_signed(acc, u52) + C3
            acc = _triton_mul_q52_signed(acc, u52) + C2
            acc = _triton_mul_q52_signed(acc, u52) + C1
            pj = ONE52 + _triton_mul_q52_signed(u52, acc)

            ej_m = tl.where(m_c, ej, NEG_SENT)
            E_c = tl.max(ej_m, axis=0)
            dc = tl.minimum(tl.maximum(E_c - ej_m, 0), 60)
            w52 = tl.where(m_c & (dc < 52), pj >> dc, 0)
            w40 = tl.where(m_c & (dc < 52), (w52 + 2048) >> 12, 0)
            Z_c = tl.sum(w40, axis=0)

            # Load tile V [CHUNK, BLOCK_D] and accumulate exact 2x2-limb dot
            v_ptrs = (
                V_ptr
                + row * stride_vm
                + t_idx[:, None] * stride_vt
                + offs_d[None, :] * stride_vd
            )
            v_tile = tl.load(v_ptrs, mask=m_c[:, None] & mask_d[None, :], other=0).to(tl.int64)
            wh = (w40 >> 20)[:, None]
            wl = (w40 & W_MASK20)[:, None]
            vh = v_tile >> V_LO_BITS
            vl = v_tile & V_MASK
            s_hh = tl.sum(wh * vh, axis=0)
            s_hl = tl.sum(wh * vl, axis=0)
            s_lh = tl.sum(wl * vh, axis=0)
            s_ll = tl.sum(wl * vl, axis=0)

            t_hh = (s_hh << D_HH) if D_HH >= 0 else (s_hh >> (-D_HH))
            t_hl = (s_hl << D_HL) if D_HL >= 0 else (s_hl >> (-D_HL))
            t_lh = (s_lh << D_LH) if D_LH >= 0 else (s_lh >> (-D_LH))
            t_ll = (s_ll << D_LL) if D_LL >= 0 else (s_ll >> (-D_LL))
            O_c = t_hh + t_hl + t_lh + t_ll

            # Merge (O_run, Z_run, E_run) with (O_c, Z_c, E_c) strictly via bit-shift!
            E_new = tl.where(has_run == 0, E_c, tl.maximum(E_run, E_c))
            sh_old = tl.minimum(tl.maximum(E_new - E_run, 0), 60)
            sh_new = tl.minimum(tl.maximum(E_new - E_c, 0), 60)
            O_old_s = tl.where((has_run != 0) & (sh_old < 55), O_run >> sh_old, 0)
            O_new_s = tl.where(sh_new < 55, O_c >> sh_new, 0)
            Z_old_s = tl.where((has_run != 0) & (sh_old < 55), Z_run >> sh_old, 0)
            Z_new_s = tl.where(sh_new < 55, Z_c >> sh_new, 0)
            O_run = O_old_s + O_new_s
            Z_run = Z_old_s + Z_new_s
            E_run = E_new
            has_run = tl.full([], 1, dtype=tl.int64)

        # Overflow-free signed integer division round((O_run << R_SHIFT) / Z_run)
        Z_safe = tl.where(Z_run < 1, 1, Z_run)
        O_work = O_run
        LIMIT55: tl.constexpr = 36028797018963968
        for _ in tl.static_range(0, 8):
            big = Z_safe >= LIMIT55
            Z_safe = tl.where(big, (Z_safe + 1) >> 1, Z_safe)
            O_work = tl.where(big, O_work >> 1, O_work)

        neg = O_work < 0
        anum = tl.where(neg, -O_work, O_work)
        q_acc = anum // Z_safe
        rem = anum - q_acc * Z_safe
        half_z = Z_safe >> 1
        for step in tl.static_range(0, DIV_STEPS):
            if step < DIV_STEPS - 1:
                n_cur = rem << 6
                qs = n_cur // Z_safe
                rem = n_cur - qs * Z_safe
                q_acc = (q_acc << 6) + qs
            else:
                n_cur = rem << DIV_LAST
                qs = (n_cur + half_z) // Z_safe
                q_acc = (q_acc << DIV_LAST) + qs

        out = tl.where(neg, -q_acc, q_acc)
        tl.store(Out_ptr + row * stride_om + offs_d * stride_od, out, mask=mask_d)


def e8m0_online_attention_int64(
    s_tilde_q: Any,
    v_q: Any,
    chunk_size: int = 32,
    deg: Optional[int] = None,
    spec: Union[FixedPointSpec, int, None] = None,
    use_triton: bool = True,
) -> Any:
    """
    100% Pure-INT64 1-Pass E8M0 Bit-Shift Online Softmax (CPU / CUDA / Fused Triton).
    ZERO 2-pass global s_max pre-scan, ZERO float, ZERO empirical parameters!

    Inputs:
      `s_tilde_q`: int64 `[..., T]` in `Q{q_shift}` (= q^T k / (sqrt(d) * ln(2)))
      `v_q`:       int64 `[..., T, D]` in `Q{q_shift}`
    Returns:
      `out_q`:     int64 `[..., D]` in `Q{q_shift}` (0 ULP exact across Stdlib == CPU == CUDA == Triton for fixed chunk_size!)
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for e8m0_online_attention_int64.")
    if s_tilde_q.dtype != torch.int64 or v_q.dtype != torch.int64:
        raise TypeError("e8m0_online_attention_int64 requires int64 inputs.")
    if s_tilde_q.ndim < 1 or v_q.ndim != s_tilde_q.ndim + 1:
        raise ValueError(f"Expected s_tilde_q [..., T] and v_q [..., T, D], got {s_tilde_q.shape} and {v_q.shape}")
    if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
        raise ValueError(f"chunk_size must be a power of 2 (e.g. 16, 32, 64, 128), got {chunk_size}")

    sp_out = resolve_spec(spec)
    q_out = sp_out.q_shift
    m_deg = closed_form_e8m0_degree(q_out) if deg is None else int(deg)
    cs = _e8m0_poly_coeffs_q52(m_deg)

    lead_shape = s_tilde_q.shape[:-1]
    T = int(s_tilde_q.shape[-1])
    D = int(v_q.shape[-1])
    if int(v_q.shape[-2]) != T:
        raise ValueError(f"T mismatch: s_tilde_q has {T}, v_q has {v_q.shape[-2]}")

    s_flat = s_tilde_q.reshape(-1, T).contiguous()
    v_flat = v_q.reshape(-1, T, D).contiguous()
    M = int(s_flat.shape[0])
    q_o = min(46, q_out + 12)
    r_shift = 40 + q_out - q_o
    v_lo_bits = max(4, (q_out + 1) >> 1)
    sched = _e8m0_div_schedule(r_shift)

    if use_triton and _HAS_TRITON and s_flat.is_cuda and D <= 1024 and chunk_size <= 256:
        block_d = 1
        while block_d < D:
            block_d <<= 1
        cs_pad = cs + [0] * (13 - len(cs))
        out_flat = torch.empty((M, D), dtype=torch.int64, device=s_flat.device)
        _triton_e8m0_online_attn_kernel[(M,)](
            s_flat, v_flat, out_flat,
            s_flat.stride(0), s_flat.stride(1),
            v_flat.stride(0), v_flat.stride(1), v_flat.stride(2),
            out_flat.stride(0), out_flat.stride(1),
            T,
            D=D,
            BLOCK_D=block_d,
            CHUNK=chunk_size,
            Q_OUT=q_out,
            R_SHIFT=r_shift,
            V_LO_BITS=v_lo_bits,
            DEG=m_deg,
            C1=cs_pad[0], C2=cs_pad[1], C3=cs_pad[2], C4=cs_pad[3],
            C5=cs_pad[4], C6=cs_pad[5], C7=cs_pad[6], C8=cs_pad[7],
            C9=cs_pad[8], C10=cs_pad[9], C11=cs_pad[10], C12=cs_pad[11],
            C13=cs_pad[12],
            DIV_STEPS=len(sched),
            DIV_LAST=sched[-1],
        )
        return out_flat.reshape(*lead_shape, D)

    dev = v_flat.device
    half_out = 1 << (q_out - 1)
    u_lshift = _E8M0_Q52 - q_out
    v_mask = (1 << v_lo_bits) - 1
    w_mask = (1 << 20) - 1

    O_run = torch.zeros((M, D), dtype=torch.int64, device=dev)
    Z_run = torch.zeros((M, 1), dtype=torch.int64, device=dev)
    E_run: Optional[Any] = None

    for st in range(0, T, chunk_size):
        ed = min(T, st + chunk_size)
        sc = s_flat[:, st:ed]
        vc = v_flat[:, st:ed, :]
        ej = (sc + half_out) >> q_out
        u52 = (sc - (ej << q_out)) << u_lshift

        acc = torch.full_like(u52, cs[-1])
        for c in reversed(cs[:-1]):
            acc = _mul_q52_signed_tensor(acc, u52) + c
        pj = _E8M0_ONE52 + _mul_q52_signed_tensor(u52, acc)

        E_c = ej.amax(dim=-1, keepdim=True)
        dc = (E_c - ej).clamp(min=0, max=60)
        w52 = torch.where(dc < 52, pj >> dc, torch.zeros_like(pj))
        w40 = torch.where(dc < 52, (w52 + 2048) >> 12, torch.zeros_like(pj))
        Z_c = w40.sum(dim=-1, keepdim=True)

        wh = (w40 >> 20).unsqueeze(-1)
        wl = (w40 & w_mask).unsqueeze(-1)
        vh = vc >> v_lo_bits
        vl = vc & v_mask
        s_hh = (wh * vh).sum(dim=1)
        s_hl = (wh * vl).sum(dim=1)
        s_lh = (wl * vh).sum(dim=1)
        s_ll = (wl * vl).sum(dim=1)
        O_c = (
            _e8m0_shift_term_tensor(s_hh, 20 + v_lo_bits, r_shift)
            + _e8m0_shift_term_tensor(s_hl, 20, r_shift)
            + _e8m0_shift_term_tensor(s_lh, v_lo_bits, r_shift)
            + _e8m0_shift_term_tensor(s_ll, 0, r_shift)
        )

        if E_run is None:
            O_run, Z_run, E_run = O_c, Z_c, E_c
        else:
            E_new = torch.maximum(E_run, E_c)
            sh_old = (E_new - E_run).clamp(min=0, max=60)
            sh_new = (E_new - E_c).clamp(min=0, max=60)
            O_run = torch.where(sh_old < 55, O_run >> sh_old, torch.zeros_like(O_run)) + \
                    torch.where(sh_new < 55, O_c >> sh_new, torch.zeros_like(O_c))
            Z_run = torch.where(sh_old < 55, Z_run >> sh_old, torch.zeros_like(Z_run)) + \
                    torch.where(sh_new < 55, Z_c >> sh_new, torch.zeros_like(Z_c))
            E_run = E_new

    Z_safe = Z_run.clamp(min=1)
    O_work = O_run
    limit55 = 1 << 55
    for _ in range(8):
        big = Z_safe >= limit55
        if not bool(big.any().item()):
            break
        Z_safe = torch.where(big, (Z_safe + 1) >> 1, Z_safe)
        O_work = torch.where(big, O_work >> 1, O_work)

    neg = O_work < 0
    anum = torch.where(neg, -O_work, O_work)
    q_acc = torch.div(anum, Z_safe, rounding_mode="trunc")
    rem = anum - q_acc * Z_safe
    half_z = Z_safe >> 1
    n_st = len(sched)
    for idx, ch in enumerate(sched):
        n_cur = rem << ch
        if idx < n_st - 1:
            qs = torch.div(n_cur, Z_safe, rounding_mode="trunc")
            rem = n_cur - qs * Z_safe
        else:
            qs = torch.div(n_cur + half_z, Z_safe, rounding_mode="trunc")
        q_acc = (q_acc << ch) + qs
    out_flat = torch.where(neg, -q_acc, q_acc)
    return out_flat.reshape(*lead_shape, D)
