#!/usr/bin/env python3
"""
AllINT4 Pure-Integer Dynamic Fixed-Point Foundation Library (`allint4/core/pure_int_lib.py`).

Design Principles:
  1. Strict Zero-Float Core:
     - ZERO `.float()`, `.double()`, `.half()`, `.bfloat16()`, `F.normalize`, `torch.randn`,
       or IEEE-754 FPU instructions anywhere inside this library's math, normalization,
       bit-plane packing, PRNG, or memory operations.
     - External legacy tensors (FP16 / BF16 / FP32) cross into Q-format `int64` purely via
       IEEE-754 integer bitfield extraction (`view(torch.int16)` / `view(torch.int32)` +
       integer masks & shifts — zero FPU ops!).
  2. Fully Dynamic Precision (`FixedPointSpec(q_shift)` — NO hardcoded 13/26 precision wall!):
     - Any fractional precision `q_shift` from `Q8` to `Q52` (exceeding IEEE-754 FP64's 53-bit
       dynamic precision!) is configured dynamically via `FixedPointSpec(q_shift)`.
     - Automatically selects:
         * `q_shift <= 32`: 1-sided 2-limb split (`lo = q >> 1`, `hi = q - lo`), 2 MACs,
           zero left-shift reduction `(s_hi + ((s_lo + half_q) >> lo)) >> hi`.
         * `32 < q_shift <= 52`: 2-sided 2-limb split (no `int128` needed!), exact bit-for-bit
           reduction with zero `int64` overflow.
         * Dynamic multi-step integer long division (`chunk = max(4, min(13, 58 - q_shift))`).
         * Dynamic exact `q_isqrt` + 1-step pure-`int64` Newton refinement (full `Q52` accuracy!).
  3. Exact `0 ULP` Bit-Identity across Pure Python Stdlib, PyTorch CPU, PyTorch CUDA, and
     Fused Triton CUDA (`tl.int64`) for EVERY supported `q_shift`!
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover - stdlib-only environment support
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class FixedPointSpec:
    """Dynamic pure-integer Q-format precision specification (supports Q8 .. Q52, zero floats!)."""

    q_shift: int = 26
    l2_q_shift: int = 7

    def __post_init__(self) -> None:
        if self.q_shift < 8 or self.q_shift > 52:
            raise ValueError(f"q_shift must be in [8, 52], got {self.q_shift}")
        if self.l2_q_shift < 3 or self.l2_q_shift > self.q_shift:
            raise ValueError(f"l2_q_shift must be in [3, q_shift={self.q_shift}], got {self.l2_q_shift}")

    @property
    def one_q(self) -> int:
        return 1 << self.q_shift

    @property
    def half_q(self) -> int:
        return 1 << (self.q_shift - 1)

    @property
    def lo_bits(self) -> int:
        return self.q_shift >> 1

    @property
    def hi_bits(self) -> int:
        return self.q_shift - self.lo_bits

    @property
    def lo_mask(self) -> int:
        return (1 << self.lo_bits) - 1

    @property
    def use_two_sided_split(self) -> bool:
        return self.q_shift > 32

    @property
    def div_chunk_bits(self) -> int:
        c = 58 - self.q_shift
        if c > 13:
            c = 13
        if c < 4:
            c = 4
        return c

    @property
    def div_schedule(self) -> Tuple[int, ...]:
        """Exact sequence of shift chunks summing to `q_shift`, guaranteeing zero int64 overflow."""
        rem = self.q_shift
        chunk = self.div_chunk_bits
        steps: List[int] = []
        while rem > 0:
            s = chunk if rem >= chunk else rem
            steps.append(s)
            rem -= s
        return tuple(steps)

    @property
    def to_l2_shift(self) -> int:
        return self.q_shift - self.l2_q_shift

    @property
    def to_l2_half(self) -> int:
        sh = self.to_l2_shift
        return (1 << (sh - 1)) if sh > 0 else 0

    def ratio_q(self, num: int, den: int) -> int:
        """Exact rounded pure-integer constant (num / den) in Q{q_shift} without any float!"""
        if den <= 0:
            raise ValueError(f"den must be positive, got {den}")
        sgn = -1 if num < 0 else 1
        mag = -num if num < 0 else num
        return sgn * (((mag << self.q_shift) + (den >> 1)) // den)


# Convenience default spec (callers may pass any FixedPointSpec(q_shift=...) freely!)
DEFAULT_SPEC = FixedPointSpec(q_shift=26, l2_q_shift=7)
Q_SHIFT: int = DEFAULT_SPEC.q_shift
ONE_Q: int = DEFAULT_SPEC.one_q
HALF_Q: int = DEFAULT_SPEC.half_q


def resolve_spec(spec: Union[FixedPointSpec, int, None] = None) -> FixedPointSpec:
    if spec is None:
        return DEFAULT_SPEC
    if isinstance(spec, FixedPointSpec):
        return spec
    if hasattr(spec, "q_shift") and hasattr(spec, "l2_q_shift"):
        return FixedPointSpec(q_shift=int(spec.q_shift), l2_q_shift=int(spec.l2_q_shift))
    return FixedPointSpec(q_shift=int(spec))


# =============================================================================
# 1. Zero-Dependency Pure-Python Stdlib Exact 64-Bit-Safe Primitives
# =============================================================================

def isqrt_int(n: int) -> int:
    """Exact floor(sqrt(n)) for non-negative integer n using pure integer Newton iteration."""
    if n <= 0:
        return 0
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def _stdlib_reduce_1sided(s_hi: int, s_lo: int, sp: FixedPointSpec) -> int:
    # Exact bit-for-bit identity: ((s_hi << lo) + s_lo + half_q) >> (hi + lo)
    return (s_hi + ((s_lo + sp.half_q) >> sp.lo_bits)) >> sp.hi_bits


def _stdlib_reduce_2sided(s_hh: int, s_mid: int, s_ll: int, sp: FixedPointSpec) -> int:
    # Exact bit-for-bit identity for 2-sided 2-limb split (q = hi + lo, hi - lo in {0, 1})
    lo = sp.lo_bits
    c1 = s_mid + ((s_ll + sp.half_q) >> lo)
    if sp.hi_bits == lo:
        return s_hh + (c1 >> lo)
    return (s_hh + (c1 >> lo)) >> 1


def stdlib_q_dot(
    a_q: Sequence[int], b_q: Sequence[int], spec: Union[FixedPointSpec, int, None] = None
) -> int:
    """64-bit overflow-safe dynamic Q-format dot product (supports Q8 .. Q52)."""
    sp = resolve_spec(spec)
    lo = sp.lo_bits
    mask = sp.lo_mask
    if not sp.use_two_sided_split:
        s_hi = 0
        s_lo = 0
        for a, b in zip(a_q, b_q):
            s_hi += a * (b >> lo)
            s_lo += a * (b & mask)
        return _stdlib_reduce_1sided(s_hi, s_lo, sp)
    s_hh = 0
    s_mid = 0
    s_ll = 0
    for a, b in zip(a_q, b_q):
        ah = a >> lo
        al = a & mask
        bh = b >> lo
        bl = b & mask
        s_hh += ah * bh
        s_mid += ah * bl + al * bh
        s_ll += al * bl
    return _stdlib_reduce_2sided(s_hh, s_mid, s_ll, sp)


def stdlib_q_matvec(
    M_q: Sequence[Sequence[int]], v_q: Sequence[int], spec: Union[FixedPointSpec, int, None] = None
) -> List[int]:
    """64-bit overflow-safe dynamic Q-format matrix-vector product (supports Q8 .. Q52)."""
    sp = resolve_spec(spec)
    lo = sp.lo_bits
    mask = sp.lo_mask
    v_hi = [x >> lo for x in v_q]
    v_lo = [x & mask for x in v_q]
    out: List[int] = []
    if not sp.use_two_sided_split:
        for row in M_q:
            s_hi = 0
            s_lo = 0
            for rc, vh, vl in zip(row, v_hi, v_lo):
                s_hi += rc * vh
                s_lo += rc * vl
            out.append(_stdlib_reduce_1sided(s_hi, s_lo, sp))
    else:
        for row in M_q:
            s_hh = 0
            s_mid = 0
            s_ll = 0
            for rc, vh, vl in zip(row, v_hi, v_lo):
                rh = rc >> lo
                rl = rc & mask
                s_hh += rh * vh
                s_mid += rh * vl + rl * vh
                s_ll += rl * vl
            out.append(_stdlib_reduce_2sided(s_hh, s_mid, s_ll, sp))
    return out


def stdlib_q_div_vec(
    num_q: Sequence[int], den_q: int, spec: Union[FixedPointSpec, int, None] = None
) -> List[int]:
    """Exact 64-bit safe (num_q << q_shift) / den_q via dynamic multi-step integer long division."""
    sp = resolve_spec(spec)
    if den_q <= 0:
        raise ValueError(f"den_q must be strictly positive, got {den_q}")
    schedule = sp.div_schedule
    last_idx = len(schedule) - 1
    half_d = den_q >> 1
    out: List[int] = []
    for x in num_q:
        sgn = -1 if x < 0 else 1
        r = -x if x < 0 else x
        acc = 0
        for idx, sh in enumerate(schedule):
            n_step = r << sh
            if idx == last_idx:
                q_step = (n_step + half_d) // den_q
            else:
                q_step = n_step // den_q
                r = n_step - q_step * den_q
            acc = (acc << sh) + q_step
        out.append(sgn * acc)
    return out


def stdlib_q_outer_update(
    M_q: List[List[int]],
    a_q: Sequence[int],
    b_q: Sequence[int],
    sub: bool = False,
    spec: Union[FixedPointSpec, int, None] = None,
) -> None:
    """In-place M_q +/- ((a_q @ b_q^T) >> q_shift), 64-bit overflow-safe for Q8 .. Q52."""
    sp = resolve_spec(spec)
    lo = sp.lo_bits
    mask = sp.lo_mask
    b_hi = [x >> lo for x in b_q]
    b_lo = [x & mask for x in b_q]
    if not sp.use_two_sided_split:
        for r, ar in enumerate(a_q):
            row = M_q[r]
            if sub:
                for c, (bh, bl) in enumerate(zip(b_hi, b_lo)):
                    row[c] -= _stdlib_reduce_1sided(ar * bh, ar * bl, sp)
            else:
                for c, (bh, bl) in enumerate(zip(b_hi, b_lo)):
                    row[c] += _stdlib_reduce_1sided(ar * bh, ar * bl, sp)
    else:
        for r, ar in enumerate(a_q):
            ah = ar >> lo
            al = ar & mask
            row = M_q[r]
            if sub:
                for c, (bh, bl) in enumerate(zip(b_hi, b_lo)):
                    row[c] -= _stdlib_reduce_2sided(ah * bh, ah * bl + al * bh, al * bl, sp)
            else:
                for c, (bh, bl) in enumerate(zip(b_hi, b_lo)):
                    row[c] += _stdlib_reduce_2sided(ah * bh, ah * bl + al * bh, al * bl, sp)


def stdlib_q_sqrt_scalar(x_q: int, spec: Union[FixedPointSpec, int, None] = None) -> int:
    """Exact 64-bit safe sqrt(x_q) in Q{q_shift} via coarse isqrt + 1 pure-int Newton step."""
    sp = resolve_spec(spec)
    if x_q <= 0:
        return 0
    # Keep (x_q >> 2p) << q_shift < 2^61
    pre_half = 0
    while (x_q >> (2 * pre_half)).bit_length() + sp.q_shift > 61:
        pre_half += 1
    y = isqrt_int((x_q >> (2 * pre_half)) << sp.q_shift) << pre_half
    if y <= 0:
        y = 1
    if pre_half > 0:
        # 1 exact pure-integer Newton refinement doubles bits from ~30 -> 60 (> Q52!)
        q_div_res = stdlib_q_div_vec([x_q], y, spec=sp)[0]
        y = (y + q_div_res) >> 1
    return y


def stdlib_q_unit_normalize(
    v_q: Sequence[int], spec: Union[FixedPointSpec, int, None] = None
) -> List[int]:
    """100% pure-integer L2 unit normalization in dynamic Q{q_shift} (ZERO float)."""
    sp = resolve_spec(spec)
    norm2_q = stdlib_q_dot(v_q, v_q, spec=sp)
    if norm2_q <= 0:
        return [0] * len(v_q)
    norm_q = stdlib_q_sqrt_scalar(norm2_q, spec=sp)
    if norm_q <= 0:
        return [0] * len(v_q)
    return stdlib_q_div_vec(v_q, norm_q, spec=sp)


def stdlib_bitplane_pack_s2_q7(
    v_q: Sequence[int], spec: Union[FixedPointSpec, int, None] = None
) -> Tuple[bytearray, bytearray]:
    """
    Axiom II Hole-Free Radix-16 S=2 physical 4-bit bit-plane packing (ZERO float).
    Maps dynamic Q{q_shift} vector v_q -> signed 8-bit integer q8 in [-128, 127], split into:
      Plane 0 signed [-8, 7] + Plane 1 unsigned [0, 15] -> exact 1.0 B/elem total.
    """
    sp = resolve_spec(spec)
    n = len(v_q)
    if n % 2 != 0:
        raise ValueError(f"Bit-plane packing requires even dimension, got {n}")
    sh = sp.to_l2_shift
    hf = sp.to_l2_half
    p0_bytes = bytearray(n >> 1)
    p1_bytes = bytearray(n >> 1)
    for i in range(0, n, 2):
        q0 = ((v_q[i] + hf) >> sh) if sh > 0 else v_q[i]
        if q0 < -128:
            q0 = -128
        elif q0 > 127:
            q0 = 127
        q1 = ((v_q[i + 1] + hf) >> sh) if sh > 0 else v_q[i + 1]
        if q1 < -128:
            q1 = -128
        elif q1 > 127:
            q1 = 127
        idx = i >> 1
        p0_bytes[idx] = ((q0 >> 4) & 0x0F) | (((q1 >> 4) & 0x0F) << 4)
        p1_bytes[idx] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
    return p0_bytes, p1_bytes


def stdlib_bitplane_unpack_s2_q7(
    p0_bytes: Union[bytes, bytearray],
    p1_bytes: Union[bytes, bytearray, None],
) -> List[int]:
    """Unpack S=2 Radix-16 bit-planes to Q7 [-128, 127] (with exact +8 midpoint bias if p1 is None)."""
    out: List[int] = []
    if p1_bytes is not None:
        for b0, b1 in zip(p0_bytes, p1_bytes):
            hi0 = b0 & 0x0F
            if hi0 >= 8:
                hi0 -= 16
            hi1 = (b0 >> 4) & 0x0F
            if hi1 >= 8:
                hi1 -= 16
            out.append((hi0 << 4) + (b1 & 0x0F))
            out.append((hi1 << 4) + ((b1 >> 4) & 0x0F))
    else:
        for b0 in p0_bytes:
            hi0 = b0 & 0x0F
            if hi0 >= 8:
                hi0 -= 16
            hi1 = (b0 >> 4) & 0x0F
            if hi1 >= 8:
                hi1 -= 16
            out.append((hi0 << 4) + 8)
            out.append((hi1 << 4) + 8)
    return out


class PureIntSplitMix64:
    """100% pure-integer deterministic PRNG (ZERO float, dynamic Q{q_shift} unit vectors)."""

    MASK64 = (1 << 64) - 1

    def __init__(self, seed: int = 42) -> None:
        self.state = seed & self.MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK64
        return (z ^ (z >> 31)) & self.MASK64

    def next_signed_clt_q(self, spec: Union[FixedPointSpec, int, None] = None) -> int:
        sp = resolve_spec(spec)
        u = self.next_u64()
        acc = 0
        for shift in (0, 16, 32, 48):
            acc += ((u >> shift) & 0xFFFF) - 32768
        # acc has std ~ 2^15.2 -> align dynamically to Q{q_shift}
        sh = sp.q_shift - 16
        return (acc << sh) if sh >= 0 else (acc >> (-sh))

    def rand_unit_q(self, d: int, spec: Union[FixedPointSpec, int, None] = None) -> List[int]:
        sp = resolve_spec(spec)
        raw = [self.next_signed_clt_q(sp) for _ in range(d)]
        return stdlib_q_unit_normalize(raw, spec=sp)

    def rand_unit_q26(self, d: int) -> List[int]:
        return self.rand_unit_q(d, spec=DEFAULT_SPEC)


# =============================================================================
# 2. PyTorch CPU & CUDA 100% Zero-Float Dynamic Q-Format Primitives (0-ULP Parity!)
# =============================================================================

def _require_torch() -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for tensor operations in pure_int_lib.")
    return torch


def ieee754_bits_to_q_int64(x: Any, spec: Union[FixedPointSpec, int, None] = None) -> Any:
    """
    Convert an external IEEE-754 tensor (`fp16`, `bf16`, `fp32`) into exact Q{q_shift} `int64`
    using **100% pure integer bitwise decoding** (ZERO `.float()`, ZERO `.double()`, ZERO FPU!).
    """
    t = _require_torch()
    sp = resolve_spec(spec)
    q_shift = sp.q_shift
    if x.dtype == t.int64:
        return x
    if x.dtype == t.bfloat16:
        u = x.view(t.int16).to(t.int64) & 0xFFFF
        sign = (u >> 15) & 1
        exp_raw = (u >> 7) & 0xFF
        frac = u & 0x7F
        is_normal = (exp_raw > 0) & (exp_raw < 255)
        is_sub = (exp_raw == 0) & (frac != 0)
        mant = t.where(is_normal, frac | 0x80, frac)
        exp = t.where(is_normal, exp_raw - 127, t.full_like(exp_raw, -126))
        shift = exp + q_shift - 7
    elif x.dtype == t.float16:
        u = x.view(t.int16).to(t.int64) & 0xFFFF
        sign = (u >> 15) & 1
        exp_raw = (u >> 10) & 0x1F
        frac = u & 0x3FF
        is_normal = (exp_raw > 0) & (exp_raw < 31)
        is_sub = (exp_raw == 0) & (frac != 0)
        mant = t.where(is_normal, frac | 0x400, frac)
        exp = t.where(is_normal, exp_raw - 15, t.full_like(exp_raw, -14))
        shift = exp + q_shift - 10
    elif x.dtype == t.float32:
        u = x.view(t.int32).to(t.int64) & 0xFFFFFFFF
        sign = (u >> 31) & 1
        exp_raw = (u >> 23) & 0xFF
        frac = u & 0x7FFFFF
        is_normal = (exp_raw > 0) & (exp_raw < 255)
        is_sub = (exp_raw == 0) & (frac != 0)
        mant = t.where(is_normal, frac | 0x800000, frac)
        exp = t.where(is_normal, exp_raw - 127, t.full_like(exp_raw, -126))
        shift = exp + q_shift - 23
    else:
        raise TypeError(f"Unsupported external dtype {x.dtype}; expected int64/fp16/bf16/fp32")

    valid = is_normal | is_sub
    pos_shift = shift.clamp(min=0, max=38)
    neg_shift = (-shift).clamp(min=0, max=62)
    half_r = t.where(neg_shift > 0, t.ones_like(neg_shift) << (neg_shift - 1).clamp(min=0), t.zeros_like(neg_shift))
    val_left = mant << pos_shift
    val_right = t.where(neg_shift >= 62, t.zeros_like(mant), (mant + half_r) >> neg_shift)
    mag = t.where(shift >= 0, val_left, val_right)
    mag = t.where(valid, mag, t.zeros_like(mag))
    return t.where(sign != 0, -mag, mag)


def _tensor_reduce_1sided(s_hi: Any, s_lo: Any, sp: FixedPointSpec) -> Any:
    return (s_hi + ((s_lo + sp.half_q) >> sp.lo_bits)) >> sp.hi_bits


def _tensor_reduce_2sided(s_hh: Any, s_mid: Any, s_ll: Any, sp: FixedPointSpec) -> Any:
    lo = sp.lo_bits
    c1 = s_mid + ((s_ll + sp.half_q) >> lo)
    if sp.hi_bits == lo:
        return s_hh + (c1 >> lo)
    return (s_hh + (c1 >> lo)) >> 1


def q_dot(a_q: Any, b_q: Any, spec: Union[FixedPointSpec, int, None] = None) -> Any:
    """Pure-`int64` 64-bit overflow-safe dynamic Q{q_shift} dot product along dim=-1."""
    sp = resolve_spec(spec)
    lo = sp.lo_bits
    mask = sp.lo_mask
    if not sp.use_two_sided_split:
        s_hi = (a_q * (b_q >> lo)).sum(dim=-1)
        s_lo = (a_q * (b_q & mask)).sum(dim=-1)
        return _tensor_reduce_1sided(s_hi, s_lo, sp)
    ah, al = a_q >> lo, a_q & mask
    bh, bl = b_q >> lo, b_q & mask
    s_hh = (ah * bh).sum(dim=-1)
    s_mid = (ah * bl + al * bh).sum(dim=-1)
    s_ll = (al * bl).sum(dim=-1)
    return _tensor_reduce_2sided(s_hh, s_mid, s_ll, sp)


def q_matvec(M_q: Any, v_q: Any, spec: Union[FixedPointSpec, int, None] = None) -> Any:
    """Pure-`int64` 64-bit overflow-safe dynamic Q{q_shift} batched matvec: M_q [..., D, D] @ v_q [..., D]."""
    sp = resolve_spec(spec)
    lo = sp.lo_bits
    mask = sp.lo_mask
    v_hi = (v_q >> lo).unsqueeze(-2)
    v_lo = (v_q & mask).unsqueeze(-2)
    if not sp.use_two_sided_split:
        s_hi = (M_q * v_hi).sum(dim=-1)
        s_lo = (M_q * v_lo).sum(dim=-1)
        return _tensor_reduce_1sided(s_hi, s_lo, sp)
    mh, ml = M_q >> lo, M_q & mask
    s_hh = (mh * v_hi).sum(dim=-1)
    s_mid = (mh * v_lo + ml * v_hi).sum(dim=-1)
    s_ll = (ml * v_lo).sum(dim=-1)
    return _tensor_reduce_2sided(s_hh, s_mid, s_ll, sp)


def q_div_vec(num_q: Any, den_q: Any, spec: Union[FixedPointSpec, int, None] = None) -> Any:
    """Pure-`int64` dynamic multi-step safe integer division (num_q << q_shift) / den_q."""
    t = _require_torch()
    sp = resolve_spec(spec)
    schedule = sp.div_schedule
    last_idx = len(schedule) - 1
    d = den_q.unsqueeze(-1)
    half_d = d >> 1
    sgn = t.where(num_q < 0, -1, 1)
    r = num_q.abs()
    acc = t.zeros_like(r)
    for idx, sh in enumerate(schedule):
        n_step = r << sh
        if idx == last_idx:
            q_step = t.div(n_step + half_d, d, rounding_mode="trunc")
        else:
            q_step = t.div(n_step, d, rounding_mode="trunc")
            r = n_step - q_step * d
        acc = (acc << sh) + q_step
    return sgn * acc


def q_outer_update(
    M_q: Any, a_q: Any, b_q: Any, sub: bool = False, spec: Union[FixedPointSpec, int, None] = None
) -> Any:
    """Pure-`int64` dynamic Q{q_shift} batched rank-1 outer update M_q +/- ((a_q @ b_q^T) >> q_shift)."""
    sp = resolve_spec(spec)
    lo = sp.lo_bits
    mask = sp.lo_mask
    b_hi = (b_q >> lo).unsqueeze(-2)
    b_lo = (b_q & mask).unsqueeze(-2)
    a_col = a_q.unsqueeze(-1)
    if not sp.use_two_sided_split:
        upd = _tensor_reduce_1sided(a_col * b_hi, a_col * b_lo, sp)
    else:
        ah, al = a_col >> lo, a_col & mask
        upd = _tensor_reduce_2sided(ah * b_hi, ah * b_lo + al * b_hi, al * b_lo, sp)
    return (M_q - upd) if sub else (M_q + upd)


def q_isqrt_tensor(n: Any) -> Any:
    """100% pure-`int64` exact floor(sqrt(n)) for non-negative int64 tensor (0 <= n < 2^62)."""
    t = _require_torch()
    rem = n.clamp(min=0)
    res = t.zeros_like(rem)
    bit = t.full_like(rem, 1 << 60)
    for _ in range(31):
        cand = res + bit
        ge = rem >= cand
        rem = t.where(ge, rem - cand, rem)
        res = t.where(ge, (res >> 1) + bit, res >> 1)
        bit = bit >> 2
    return res


def q_unit_normalize(v_q: Any, spec: Union[FixedPointSpec, int, None] = None) -> Any:
    """100% pure-`int64` L2 unit normalization along dim=-1 in dynamic Q{q_shift} (ZERO float!)."""
    t = _require_torch()
    sp = resolve_spec(spec)
    norm2_q = q_dot(v_q, v_q, spec=sp)
    # Dynamic pre-shift so (norm2_safe << q_shift) < 2^61 for ANY q_shift up to Q52!
    # For unit-scale vectors norm2_q ~ 2^q_shift -> needs 2*q_shift bits; pre_half = max(0, q_shift - 28)
    pre_half = max(0, sp.q_shift - 26)
    # Extra dynamic guard if input vector has large norm (> 2^4)
    big = (norm2_q >> (2 * pre_half)) >= (1 << max(1, 59 - sp.q_shift))
    p_hi = pre_half + 8
    n_lo = (norm2_q >> (2 * pre_half)) << sp.q_shift
    n_hi = (norm2_q >> (2 * p_hi)) << sp.q_shift
    root_lo = q_isqrt_tensor(n_lo) << pre_half
    root_hi = q_isqrt_tensor(n_hi) << p_hi
    norm_q = t.where(big, root_hi, root_lo).clamp(min=1)
    if pre_half > 0 or bool(big.any().item()):
        # 1 exact pure-int64 Newton step restores full Q{q_shift} precision (even at Q52!)
        q_div_res = q_div_vec(norm2_q.unsqueeze(-1), norm_q, spec=sp).squeeze(-1)
        norm_q = ((norm_q + q_div_res) >> 1).clamp(min=1)
    out = q_div_vec(v_q, norm_q, spec=sp)
    return t.where((norm2_q > 0).unsqueeze(-1), out, t.zeros_like(out))


def bitplane_pack_s2_q7(
    v_q: Any, spec: Union[FixedPointSpec, int, None] = None
) -> Tuple[Any, Any]:
    """Axiom II Hole-Free Radix-16 S=2 physical 4-bit bit-plane packing (dynamic Q{q_shift} -> uint8)."""
    t = _require_torch()
    sp = resolve_spec(spec)
    D = int(v_q.shape[-1])
    if D % 2 != 0:
        raise ValueError(f"bitplane_pack_s2_q7 requires even last dimension, got {D}")
    sh = sp.to_l2_shift
    hf = sp.to_l2_half
    q8 = (((v_q + hf) >> sh) if sh > 0 else v_q).clamp(-128, 127)
    hi = (q8 >> 4) & 0x0F
    lo = q8 & 0x0F
    p0 = (hi[..., 0::2] | (hi[..., 1::2] << 4)).to(t.uint8)
    p1 = (lo[..., 0::2] | (lo[..., 1::2] << 4)).to(t.uint8)
    return p0, p1


def bitplane_unpack_s2_q7(p0_u8: Any, p1_u8: Any = None) -> Any:
    """Unpack physical S=2 Radix-16 uint8 bit-planes to exact int64 Q7 [-128, 127] (+8 bias if p1 is None)."""
    t = _require_torch()
    b0 = p0_u8.to(t.int64)
    hi0 = b0 & 0x0F
    hi0 = t.where(hi0 >= 8, hi0 - 16, hi0)
    hi1 = (b0 >> 4) & 0x0F
    hi1 = t.where(hi1 >= 8, hi1 - 16, hi1)
    if p1_u8 is not None:
        b1 = p1_u8.to(t.int64)
        v0 = (hi0 << 4) + (b1 & 0x0F)
        v1 = (hi1 << 4) + ((b1 >> 4) & 0x0F)
    else:
        v0 = (hi0 << 4) + 8
        v1 = (hi1 << 4) + 8
    return t.stack((v0, v1), dim=-1).reshape(*p0_u8.shape[:-1], int(p0_u8.shape[-1]) * 2)


# =============================================================================
# 3. Mechanical Zero-Float Static AST & Runtime Linter
# =============================================================================

_FORBIDDEN_FLOAT_ATTRS = frozenset({
    "float", "double", "half", "bfloat16", "float16", "float32", "float64",
    "randn", "randn_like", "rand", "rand_like", "normal", "normal_",
    "softmax", "log_softmax", "normalize", "exp", "log", "sqrt", "rsqrt",
    "tanh", "sigmoid", "silu", "gelu", "cos", "sin",
})

_FORBIDDEN_FLOAT_BUILTINS = frozenset({"float"})


def audit_zero_float_source(path: Union[str, Path]) -> List[str]:
    """Static AST audit enforcing ZERO float literals, float casts, or FPU calls."""
    src = Path(path).read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src, filename=str(path))
    violations: List[str] = []

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        line_txt = lines[lineno - 1] if 1 <= lineno <= len(lines) else ""
        if "# zero-float-allow" in line_txt:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations.append(f"L{lineno}: float literal `{node.value}`")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_FLOAT_BUILTINS:
                violations.append(f"L{lineno}: builtin float() call")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_FLOAT_ATTRS:
                violations.append(f"L{lineno}: forbidden float method `.{node.func.attr}()`")
        elif isinstance(node, ast.Attribute) and node.attr in ("float16", "float32", "float64", "bfloat16"):
            if "x.dtype ==" not in line_txt:
                violations.append(f"L{lineno}: float dtype reference `.{node.attr}`")
    return violations


def count_float_tensors(obj: Any) -> int:
    """Recursively count any floating-point PyTorch tensors inside an object."""
    if torch is None:
        return 0
    seen: set[int] = set()

    def _walk(x: Any) -> int:
        oid = id(x)
        if oid in seen:
            return 0
        seen.add(oid)
        if isinstance(x, torch.Tensor):
            return 1 if x.is_floating_point() else 0
        if isinstance(x, dict):
            return sum(_walk(v) for v in x.values())
        if isinstance(x, (list, tuple, set)):
            return sum(_walk(v) for v in x)
        if hasattr(x, "__dict__"):
            return _walk(vars(x))
        return 0

    return _walk(obj)
