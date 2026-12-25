#!/usr/bin/env python3
"""
Zero-Exp, Zero-Calibration, Finite-Support Pure-INT64 Attention Weighting
(`allint4/core/zero_exp_attention.py`).

Replaces transcendental Softmax `exp(s - s_max)` with pure-integer repeated squaring
using **ZERO calibration data, ZERO lookup tables, ZERO exp(), and ZERO floating-point ops**:

  1. `quad_inner` (Recommended — Zero Calibration, O(1/p^2) analytical accuracy!):
       psi_p(s) = 1_{x > -p} * (1 + x/p + x^2 / (2 p^2))^p  /  sum(...)
       where x = s - s_max <= 0, p = 2^k in {4, 8, 16}.
     - Because ln(1 + t + t^2/2)^p = x - x^3 / (6 p^2) + O(x^4 / p^3), the entire O(1/p)
       over-sharpening bias of naive (1 + x/p)^p cancels analytically in 1 integer multiply!
     - Exact zero weight for all x <= -p (eliminates Softmax's log(T) dilution wall and
       enables Axiom II Plane-0 pruning whenever s_ub <= s_max_lb - p).
     - Power-of-2 p = 2^k reduces x/p to a pure bit-shift `x >> k`, t^2/2 to 1 multiply + 1 shift,
       and `^p` to exactly `k` integer squarings (`k=2` for p=4, `k=3` for p=8, `k=4` for p=16).

  2. `exact_mean` (Zero Calibration, exact first-moment conservation on (-inf, 0]):
       psi_p(s) = ReLU(1 + x / (p + 2))^p / sum(...)

  3. `calibrated_1d` (Optional 1 uint8 per head, e.g., 784 B for 28L x 28H):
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
            raise ValueError(f"Unknown mode '{mode}'; expected 'quad_inner', 'exact_mean', or 'calibrated_1d'")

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
    ):
        """
        Single-launch fused pure-`int64` Quadratic-Inner Zero-Exp Attention kernel (1 row/program).
        Computes:
          x = s - s_max
          u = 1_{x > -p} * (1 + (x >> k) + ((x >> k)^2 >> 1))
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
        u = ONE_Q + t + (t2 >> 1)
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
        and mode == "quad_inner"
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
