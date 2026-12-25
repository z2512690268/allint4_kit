#!/usr/bin/env python3
"""
BitPlane-Type: Static Precision-as-a-Type Compiler, Error-Bound Synthesizer,
and Machine-Checkable Zero-Overflow Certifier for Multi-Slice Pure-Integer
Tensor Programs.

Zero-dependency, pure Python 3.9+ standalone module implementing:
  1. Sound directed-rounding IEEE-754 `binary64` arithmetic primitives
     (explicitly guarding rounded-to-zero underflow via `2^-1074`, downward
     `+inf` overflow via `DBL_MAX`, and antitone division via downward-rounded
     denominators) paired with exact rational (`fractions.Fraction`) replay.
  2. Dependent Bit-Plane tensor types distinguishing packed quantized tensors
     `STORED(S, enc, scale)` from wide exact accumulators `ACCUM(omega, e_lsb)`.
     Supports three hole-free radix-16 4-bit encodings:
       - `TC`: bijective two's-complement (`[-2^(4S-1), 2^(4S-1)-1]`)
       - `SM`: full sign-magnitude (`[-(2^(4S-1)-1), +(2^(4S-1)-1)]`, `Q_max = 8*16^(S-1)-1`)
       - `SM_CLIP`: canonical carry-safe sign-magnitude (`[-7*16^(S-1), +7*16^(S-1)]`)
     plus five scale disciplines (`EXACT_DYADIC`, `TIGHT_REAL`, `FP32_UP`,
     `E5M3_DYADIC`, `E8M0_POW2`) with explicit normal-range and representability guards.
  3. Exact accumulator width certification (`W_acc = floor(log2 K) + w_X + w_W`
     for unrestricted signed two's-complement inner products, radix-weighted
     nibble-order L1 and diagonal-multiplicity sufficient widths, scale-aligned
     addition widths, and multi-slice order-invariant Q32 `int64` certification).
  4. Activation-noise-floor matching threshold `tau*(K, L_act)` with adaptive
     exact rational interval bracketing (provably width `< 10^-21` for all
     `K in [2, 2^64]` and `L_act >= 1`, zero `libm` trust).
  5. Zero-`log2` outward-rounded row pruning and unbounded pure-integer depth
     assignment with exact `Fraction` oracle cross-checking.
  6. Multi-op tensor DAG static type-checker, Q32-aware minimal-slice
     synthesizer with backtracking and explicit `CERTIFIED / UNSAT_ABSTRACT /
     HEURISTIC_UNKNOWN` status, independent tamper-detecting certificate
     verifier, and concrete nibble-decomposed reference executor.
"""
from __future__ import annotations

import enum
import hashlib
import heapq
import json
import math
import random
import struct
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Sound Directed IEEE-754 binary64 Arithmetic & Adaptive Rational Brackets
# ---------------------------------------------------------------------------

DBL_MAX: float = sys.float_info.max
DBL_MIN_SUBNORMAL: float = math.nextafter(0.0, math.inf)  # 2^-1074
FP32_MIN_NORMAL: Fraction = Fraction(1, 1 << 126)
FP32_MAX_NORMAL: Fraction = Fraction(1 << 126, 1)
E8M0_MIN_SCALE: Fraction = Fraction(1, 1 << 126)
E8M0_MAX_SCALE: Fraction = Fraction(1 << 127, 1)

INT64_MAX: int = (1 << 63) - 1
INT64_MIN: int = -(1 << 63)

_FRAC_116_49: Fraction = Fraction(116, 49)
_FRAC_58_49: Fraction = Fraction(58, 49)
_FRAC_8_7: Fraction = Fraction(8, 7)
_FRAC_23_20: Fraction = Fraction(23, 20)
_FRAC_FP32_UP: Fraction = Fraction(1, 1) + Fraction(1, 1 << 23)
_FRAC_E5M3_UP: Fraction = Fraction(9, 8)


def _frac_ceil_int(q: Fraction) -> int:
    """Exact integer ceiling `ceil(q)` for exact rational `q >= 0` (zero float rounding)."""
    if q <= 0:
        return 0
    return (q.numerator + q.denominator - 1) // q.denominator


def _frac_ceil_log2(q: Fraction) -> int:
    """Exact integer `ceil(log2(q))` for exact positive rational `q > 0`."""
    if q <= 0:
        raise ValueError(f"_frac_ceil_log2 requires q > 0, got {q}")
    if q >= 1:
        e = (q.numerator // q.denominator).bit_length() - 1
        while Fraction(1 << e) < q:
            e += 1
        while e > 0 and Fraction(1 << (e - 1)) >= q:
            e -= 1
        return e
    inv = Fraction(1) / q
    k = (inv.numerator // inv.denominator).bit_length() - 1
    e = -k
    while Fraction(1, 1 << (-e)) < q:
        e += 1
    while e - 1 < 0 and Fraction(1, 1 << (-(e - 1))) >= q:
        e -= 1
    return e


def frac_to_f64_up(q: Fraction) -> float:
    """Convert exact rational `q` to the smallest IEEE-754 binary64 `>= q`."""
    if q == 0:
        return 0.0
    try:
        x = float(q)
    except OverflowError:
        return math.inf if q > 0 else -DBL_MAX
    if math.isinf(x):
        return math.inf if q > 0 else -DBL_MAX
    if x == 0.0 and q > 0:
        return DBL_MIN_SUBNORMAL
    while Fraction(x) < q:
        x = math.nextafter(x, math.inf)
        if math.isinf(x):
            return math.inf
    return x


def frac_to_f64_dn(q: Fraction) -> float:
    """Convert exact rational `q` to the largest IEEE-754 binary64 `<= q`."""
    if q == 0:
        return 0.0
    try:
        x = float(q)
    except OverflowError:
        return DBL_MAX if q > 0 else -math.inf
    if math.isinf(x):
        return DBL_MAX if q > 0 else -math.inf
    if x == 0.0 and q < 0:
        return -DBL_MIN_SUBNORMAL
    while Fraction(x) > q:
        x = math.nextafter(x, -math.inf)
        if math.isinf(x):
            return -math.inf
    return x


C_DUAL_HI: float = frac_to_f64_up(_FRAC_116_49)
C_BILIN_HI: float = frac_to_f64_up(_FRAC_58_49)
C_VO_HI: float = frac_to_f64_up(_FRAC_23_20)
C_FP32_UP_HI: float = frac_to_f64_up(_FRAC_FP32_UP)
C_E5M3_UP_HI: float = frac_to_f64_up(_FRAC_E5M3_UP)


def f64_add_up(a: float, b: float) -> float:
    """Outward-upward binary64 addition: always `>= a + b` in exact reals."""
    if math.isnan(a) or math.isnan(b):
        return math.inf
    if a == 0.0:
        return b
    if b == 0.0:
        return a
    s = a + b
    if math.isnan(s):
        return math.inf
    if math.isinf(s):
        # Finite negative overflow (-DBL_MAX + -DBL_MAX): exact < -DBL_MAX, so -DBL_MAX >= exact!
        if s > 0.0:
            return math.inf
        return -DBL_MAX if (math.isfinite(a) and math.isfinite(b)) else -math.inf
    # Guard cancellation / subnormal rounding: step upward 1 ULP unconditionally
    return math.nextafter(s, math.inf)


def f64_add_dn(a: float, b: float) -> float:
    """Outward-downward binary64 addition for finite operands: always `<= a + b`."""
    if math.isnan(a) or math.isnan(b):
        return -math.inf
    if a == 0.0:
        return b
    if b == 0.0:
        return a
    s = a + b
    if math.isnan(s):
        return -math.inf
    if math.isinf(s):
        # Finite positive inputs overflowing to +inf: DBL_MAX <= exact sum
        return DBL_MAX if s > 0.0 else -math.inf
    return math.nextafter(s, -math.inf)


def f64_sub_dn(a: float, b: float, clamp_nonneg: bool = False) -> float:
    """Outward-downward binary64 subtraction: always `<= a - b` in exact reals."""
    if math.isnan(a) or math.isnan(b):
        return 0.0 if clamp_nonneg else -math.inf
    if math.isfinite(a) and a == b:
        return 0.0
    if b == 0.0:
        return max(0.0, a) if clamp_nonneg else a
    d = a - b
    if math.isnan(d):
        return 0.0 if clamp_nonneg else -math.inf
    if math.isinf(d):
        res = DBL_MAX if d > 0.0 else -math.inf
    else:
        res = math.nextafter(d, -math.inf)
    return max(0.0, res) if clamp_nonneg else res


def f64_mul_up(a: float, b: float) -> float:
    """
    Outward-upward binary64 multiplication: always `>= a * b` in exact reals,
    including rounded-to-zero underflow (`a > 0, b > 0, RN(a*b) == 0 -> 2^-1074`)
    and `0 * inf -> +inf` conservative propagation.
    """
    if math.isnan(a) or math.isnan(b):
        return math.inf
    if (a == 0.0 and math.isinf(b)) or (b == 0.0 and math.isinf(a)):
        return math.inf
    if a == 0.0 or b == 0.0:
        return 0.0
    p = a * b
    if math.isnan(p):
        return math.inf
    if math.isinf(p):
        return math.inf if p > 0.0 else -DBL_MAX
    # For nonzero inputs, even if p == 0.0 (underflow), nextafter(0.0, +inf) = 2^-1074 > exact product!
    if p == 0.0:
        return DBL_MIN_SUBNORMAL if ((a > 0.0) == (b > 0.0)) else 0.0
    return math.nextafter(p, math.inf)


def f64_mul_dn(a: float, b: float) -> float:
    """
    Outward-downward binary64 multiplication for finite operands: always `<= a * b`,
    explicitly bounding positive overflow by `DBL_MAX` (never returning `+inf`).
    """
    if math.isnan(a) or math.isnan(b):
        return -math.inf
    if (a == 0.0 and math.isinf(b)) or (b == 0.0 and math.isinf(a)):
        return 0.0
    if a == 0.0 or b == 0.0:
        return 0.0
    p = a * b
    if math.isnan(p):
        return -math.inf
    if math.isinf(p):
        return DBL_MAX if p > 0.0 else -math.inf
    if p == 0.0:
        return 0.0 if ((a > 0.0) == (b > 0.0)) else -DBL_MIN_SUBNORMAL
    return math.nextafter(p, -math.inf)


def f64_div_up(a: float, b: float) -> float:
    """Outward-upward binary64 division for `b > 0`: always `>= a / b` (guards underflow)."""
    if math.isnan(a) or math.isnan(b) or b <= 0.0:
        return math.inf
    if a == 0.0:
        return 0.0
    q = a / b
    if math.isnan(q) or math.isinf(q):
        return math.inf if a > 0.0 else -DBL_MAX
    if q == 0.0:
        return DBL_MIN_SUBNORMAL if a > 0.0 else 0.0
    return math.nextafter(q, math.inf)


def f64_div_dn(a: float, b: float) -> float:
    """Outward-downward binary64 division for `b > 0`: always `<= a / b` (guards overflow)."""
    if math.isnan(a) or math.isnan(b) or b <= 0.0:
        return -math.inf
    if a == 0.0:
        return 0.0
    q = a / b
    if math.isnan(q):
        return -math.inf
    if math.isinf(q):
        return DBL_MAX if a > 0.0 else -math.inf
    if q == 0.0:
        return 0.0 if a > 0.0 else -DBL_MIN_SUBNORMAL
    return math.nextafter(q, -math.inf)


def f64_ldexp_up(a: float, exp2: int) -> float:
    """
    Exact power-of-two scaling `a * 2^exp2` rounded outward-upward on subnormal
    truncation, rounded-to-zero underflow (`2^-1074 * 2^-1 -> 2^-1074`), or overflow.
    """
    if math.isnan(a):
        return math.inf
    if a == 0.0:
        return 0.0
    try:
        v = math.ldexp(a, exp2)
    except OverflowError:
        return math.inf if a > 0.0 else -DBL_MAX
    if a > 0.0:
        if v == 0.0:
            return DBL_MIN_SUBNORMAL
        if math.isfinite(v) and v < 2.0 ** -1022:
            return math.nextafter(v, math.inf)
    else:
        if v == 0.0:
            return 0.0
        # Negative subnormal ldexp can round away from zero (e.g., ldexp(-3u, -1) == -2u < -1.5u)
        if math.isfinite(v) and v > -(2.0 ** -1022):
            return math.nextafter(v, math.inf)
    return v


def rational_sqrt_interval(r: Fraction, precision_bits: int = 76) -> Tuple[Fraction, Fraction]:
    """
    Machine-checkable exact rational interval `[lo, hi]` satisfying
    `lo <= sqrt(r) <= hi` with `hi - lo <= 2^-precision_bits` (zero `libm` trust).
    """
    if r < 0:
        raise ValueError(f"Cannot take real square root of negative rational: {r}")
    if r == 0:
        return Fraction(0), Fraction(0)
    p = r.numerator
    q = r.denominator
    shifted = (p * q) << (2 * precision_bits)
    s = math.isqrt(shifted)
    denom = q << precision_bits
    lo = Fraction(s, denom)
    if s * s == shifted:
        return lo, lo
    return lo, Fraction(s + 1, denom)


def _rational_ln_unit_interval(m: Fraction, terms: int = 24) -> Tuple[Fraction, Fraction]:
    """
    Exact rational enclosure `[lo, hi]` for `ln(m)` where `m in [1, 2]`:
      ln(m) = 2 * sum_{j=0}^{terms-1} u^(2j+1)/(2j+1) + R_terms,
      u = (m - 1)/(m + 1) in [0, 1/3],
      0 <= R_terms <= 2 * u^(2*terms+1) / ((2*terms+1) * (1 - u^2)).
    """
    if m < 1 or m > 2:
        raise ValueError(f"Expected m in [1, 2], got {m}")
    if m == 1:
        return Fraction(0), Fraction(0)
    u = (m - 1) / (m + 1)
    u2 = u * u
    u_pow = u
    partial = Fraction(0)
    for j in range(terms):
        partial += u_pow / (2 * j + 1)
        u_pow *= u2
    lo = 2 * partial
    tail_upper = (2 * u_pow) / ((2 * terms + 1) * (1 - u2))
    return lo, lo + tail_upper


_LN2_CACHE: Dict[int, Tuple[Fraction, Fraction]] = {}
_TAU_STAR_CACHE: Dict[Tuple[int, int], Tuple[Fraction, Fraction]] = {}


def rational_ln_int_interval(k: int, terms: Optional[int] = None) -> Tuple[Fraction, Fraction]:
    """
    Machine-checkable exact rational interval `[lo, hi]` for `ln(k)` (`k >= 1`)
    with adaptive truncation order ensuring uniform precision across large `k`.
    """
    if k < 1:
        raise ValueError(f"Expected k >= 1, got {k}")
    if k == 1:
        return Fraction(0), Fraction(0)
    e = k.bit_length() - 1
    # Adaptive T: guarantees (e+1) * 9 / (4*(2T+1)*3^(2T+1)) < 10^-23 even for K up to 2^64
    t_eff = terms if terms is not None else (24 + max(0, (e.bit_length() + 1) // 2))
    m = Fraction(k, 1 << e)
    ln2 = _LN2_CACHE.get(t_eff)
    if ln2 is None:
        ln2 = _rational_ln_unit_interval(Fraction(2), terms=t_eff)
        _LN2_CACHE[t_eff] = ln2
    ln2_lo, ln2_hi = ln2
    lnm_lo, lnm_hi = _rational_ln_unit_interval(m, terms=t_eff)
    return e * ln2_lo + lnm_lo, e * ln2_hi + lnm_hi


def tau_star_interval(k_dim: int, act_levels: int = 127) -> Tuple[Fraction, Fraction]:
    """
    Activation-noise-floor matching threshold:
        tau*(K, L_act) = sqrt(2 * ln(K)) / (L_act * sqrt(3))
    Returns a provably sound exact rational enclosure `[tau_lo, tau_hi]`
    satisfying `tau_lo <= tau*(K, L_act) <= tau_hi` and
    `tau_hi - tau_lo < 10^-21` for ALL `K in [2, 2^64]` and `L_act >= 1`.
    """
    if act_levels < 1:
        raise ValueError(f"act_levels must be >= 1, got {act_levels}")
    k_eff = max(int(k_dim), 2)
    key = (k_eff, int(act_levels))
    cached = _TAU_STAR_CACHE.get(key)
    if cached is not None:
        return cached
    ln_lo, ln_hi = rational_ln_int_interval(k_eff)
    rad_lo = Fraction(2, 3) * ln_lo
    rad_hi = Fraction(2, 3) * ln_hi
    sq_lo, _ = rational_sqrt_interval(rad_lo, precision_bits=76)
    _, sq_hi = rational_sqrt_interval(rad_hi, precision_bits=76)
    res = (sq_lo / act_levels, sq_hi / act_levels)
    if len(_TAU_STAR_CACHE) < 65536:
        _TAU_STAR_CACHE[key] = res
    return res


def tau_star_float(k_dim: int, act_levels: int = 127) -> float:
    """Convenience float evaluation of `tau*(K, L_act)`."""
    k_eff = max(int(k_dim), 2)
    return math.sqrt(2.0 * math.log(float(k_eff))) / (float(act_levels) * math.sqrt(3.0))


def int_floor_log2(n: int) -> int:
    """Exact `floor(log2(n))` for positive integer `n >= 1` (zero `math.log2`)."""
    if n < 1:
        raise ValueError(f"Expected positive integer >= 1, got {n}")
    return n.bit_length() - 1


def f64_ulp_distance(a: float, b: float) -> int:
    """Exact count of representable IEEE-754 binary64 steps between finite `a` and `b`."""
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("f64_ulp_distance requires finite binary64 operands")
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    oa = ia if ia >= 0 else (0x8000000000000000 - (ia & 0x7FFFFFFFFFFFFFFF))
    ob = ib if ib >= 0 else (0x8000000000000000 - (ib & 0x7FFFFFFFFFFFFFFF))
    return abs(oa - ob)


def to_f32(x: float) -> float:
    """Round float to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fp32_scale_up(amax_f64: float, qmax: int = 7) -> float:
    """Outward-upward binary32 scale `s0 >= amax_f64 / qmax` preventing clip overflow."""
    if amax_f64 <= 0.0:
        return 1.0
    s0 = to_f32(amax_f64 / float(qmax))
    if float(qmax) * s0 < amax_f64:
        bits = struct.unpack("<I", struct.pack("<f", s0))[0]
        s0 = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
    return s0


# ---------------------------------------------------------------------------
# 2. Core BitPlane Dependent Type System Definitions
# ---------------------------------------------------------------------------

class SliceEncoding(str, enum.Enum):
    """Hole-free 4-bit radix-16 slice encoding disciplines."""
    TC = "TC"            # Bijective two's-complement: q_0 in [-8,7], q_{j>=1} in [0,15], [-2^(4S-1), 2^(4S-1)-1]
    SM = "SM"            # Full sign-magnitude: sign + m_0 in [0,7], m_{j>=1} in [0,15], [-(2^(4S-1)-1), +(2^(4S-1)-1)]
    SM_CLIP = "SM_CLIP"  # Canonical carry-safe sign-magnitude: |q| <= 7 * 16^(S-1) (m_0=7 => m_{j>=1}=0)


class ScaleDiscipline(str, enum.Enum):
    """Per-tensor / per-group scale quantization discipline."""
    EXACT_DYADIC = "EXACT_DYADIC"  # Operand is exact block-shared q_i * m * 2^e (requires shared RepExact witness)
    TIGHT_REAL = "TIGHT_REAL"      # Ideal tight continuous scale s = M / q_sym (charges dyadic conversion error on ADD/MOE)
    FP32_UP = "FP32_UP"            # Outward-upward normal binary32 scale <= (1 + 2^-23) * s_tight
    E5M3_DYADIC = "E5M3_DYADIC"    # Dyadic E5M3 scale m * 2^(e-3), m in {8..15}, scale <= (9/8) * s_tight
    E8M0_POW2 = "E8M0_POW2"        # Pure power-of-two E8M0 scale 2^e in [s_tight, 2 * s_tight), e in [-126, 127]


class RepState(str, enum.Enum):
    """Distinguishes packed quantized S-slice tensors from wide exact accumulators."""
    STORED = "STORED"  # Packed S-slice radix-16 tensor (S in {1..4}); valid input to MATMUL
    ACCUM = "ACCUM"    # Wide signed two's-complement accumulator (omega <= 64); requires REQUANT before MATMUL


class PrecisionMode(str, enum.Enum):
    """Compiler certification & synthesis mode."""
    WORST_CASE = "WORST_CASE"  # Deterministic outward-rounded end-to-end envelope-normalized budget eps
    EXACT = "EXACT"            # Bit-exact mode (eta == 0, zero rounding/truncation, exact ops only)
    TAU_STAR = "TAU_STAR"      # Noise-floor policy tau*(K, L_act) + full deterministic certificate


class SynthesisStatus(str, enum.Enum):
    """Explicit compiler outcome distinguishing certified, abstractly infeasible, and heuristic failure."""
    CERTIFIED = "CERTIFIED"
    UNSAT_ABSTRACT = "UNSAT_ABSTRACT"
    HEURISTIC_UNKNOWN = "HEURISTIC_UNKNOWN"


@dataclass(frozen=True)
class ExponentRange:
    """
    Static dyadic scale exponent interval `[e_min, e_max]` with decoded integer
    significand bound `m_max in 1..15` (e.g., `m_max = 15` for E5M3 with 3 stored
    fraction bits and implicit leading 1 giving `m in {8..15}` and `b_m = 4` bits).
    Set `fixed_power_of_two=True` when scale is a pure power of two `2^e` (`b_m = 0`),
    otherwise variable mantissa `m in {1..m_max}` contributes `b_m = ceil(log2(m_max))`
    bits when aligning operands for exact integer addition.
    """
    e_min: int = -5
    e_max: int = 2
    m_max: int = 15
    fixed_power_of_two: bool = False

    def __post_init__(self) -> None:
        if self.e_min > self.e_max:
            raise ValueError(f"Invalid ExponentRange: e_min={self.e_min} > e_max={self.e_max}")
        if not (1 <= self.m_max <= 15):
            raise ValueError(f"Invalid mantissa bound m_max={self.m_max}; must be in [1, 15]")

    @property
    def mantissa_bits(self) -> int:
        if self.fixed_power_of_two or self.m_max <= 1:
            return 0
        return (self.m_max - 1).bit_length()

    def lsb_exponent(self, slices: int) -> int:
        if self.fixed_power_of_two:
            return self.e_min - 4 * (slices - 1)
        return self.e_min - 3 - 4 * (slices - 1)

    def lsb_exponent_max(self, slices: int) -> int:
        if self.fixed_power_of_two:
            return self.e_max - 4 * (slices - 1)
        return self.e_max - 3 - 4 * (slices - 1)


@dataclass(frozen=True)
class BitPlaneType:
    """
    Dependent static type for a multi-slice pure-integer radix-16 tensor or wide accumulator:
      - If `rep_state == STORED`: packed `slices` in `{1..4}` radix-16 tensor with encoding `encoding`
      - If `rep_state == ACCUM`: wide signed accumulator of width `acc_bits` at LSB exponent `lsb_exp`
    Error metric `env_err_*` is the envelope-normalized error `Delta / M` (certifying
    `||hat_T - T||_inf <= env_err * M`; `+inf` if `M == 0` and `Delta > 0`).
    """
    shape: Tuple[int, ...]
    rep_state: RepState
    slices: Optional[int]
    encoding: SliceEncoding
    scale_disc: ScaleDiscipline
    exp_range: ExponentRange
    lsb_exp: int
    mag_bound_exact: Fraction
    mag_bound_up: float
    mag_bound_dn: float
    abs_err_exact: Fraction
    abs_err_outward: float
    env_err_exact: Optional[Fraction]  # None represents +inf (M == 0 and Delta > 0)
    env_err_outward: float
    acc_bits: int
    mantissa_bits: int = 0
    row_l1_bound_exact: Optional[Fraction] = None
    lsb_exp_max: Optional[int] = None
    is_dyadic_grid: bool = True
    raw_acc_bits: Optional[int] = None

    def __post_init__(self) -> None:
        if self.lsb_exp_max is None:
            object.__setattr__(self, "lsb_exp_max", self.lsb_exp)
        if self.raw_acc_bits is None:
            object.__setattr__(self, "raw_acc_bits", self.acc_bits)

    @property
    def rel_err_exact(self) -> Fraction:
        return self.env_err_exact if self.env_err_exact is not None else Fraction(10**18)

    @property
    def rel_err_outward(self) -> float:
        return self.env_err_outward

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "rep_state": self.rep_state.value,
            "slices": self.slices,
            "bits_per_elem": (4 * self.slices) if self.slices is not None else self.acc_bits,
            "encoding": self.encoding.value,
            "scale_disc": self.scale_disc.value,
            "exp_range": [self.exp_range.e_min, self.exp_range.e_max],
            "lsb_exp": self.lsb_exp,
            "lsb_exp_max": self.lsb_exp_max,
            "mag_bound_exact": str(self.mag_bound_exact),
            "mag_bound_dn": self.mag_bound_dn,
            "mag_bound_up": self.mag_bound_up,
            "abs_err_exact": str(self.abs_err_exact),
            "abs_err_exact_f64": float(self.abs_err_exact),
            "abs_err_outward": self.abs_err_outward,
            "env_err_exact_f64": float(self.env_err_exact) if self.env_err_exact is not None else math.inf,
            "env_err_outward": self.env_err_outward,
            "acc_bits": self.acc_bits,
            "raw_acc_bits": self.raw_acc_bits,
            "mantissa_bits": self.mantissa_bits,
        }


def max_code_magnitude(slices: int, encoding: SliceEncoding) -> int:
    """Maximum representable integer code magnitude `Q_max` for `slices in {1..4}`."""
    if slices < 1:
        raise ValueError(f"slices must be >= 1, got {slices}")
    if encoding == SliceEncoding.TC:
        # [-2^(4S-1), 2^(4S-1)-1] => max magnitude is 2^(4S-1)
        return 1 << (4 * slices - 1)
    if encoding == SliceEncoding.SM:
        # Full hole-free sign-magnitude: m_0 in [0,7], m_{j>=1} in [0,15] => max = 8*16^(S-1) - 1 = 2^(4S-1) - 1
        return (1 << (4 * slices - 1)) - 1
    if encoding == SliceEncoding.SM_CLIP:
        # Canonical carry-safe clipped sign-magnitude: |q| <= 7 * 16^(S-1)
        return 7 << (4 * (slices - 1))
    raise ValueError(f"Unsupported encoding: {encoding}")


def symmetric_grid_max(slices: int, encoding: SliceEncoding) -> int:
    """Symmetric positive quantization grid ceiling `Q_sym` for contiguous hole-free mapping `[-M, +M]`."""
    if slices < 1:
        raise ValueError(f"slices must be >= 1, got {slices}")
    if encoding in (SliceEncoding.TC, SliceEncoding.SM):
        return (1 << (4 * slices - 1)) - 1
    if encoding == SliceEncoding.SM_CLIP:
        return 7 << (4 * (slices - 1))
    raise ValueError(f"Unsupported encoding: {encoding}")


def nibble_l1_envelope(slices: int, encoding: SliceEncoding) -> int:
    """
    Maximum radix-weighted nibble L1 sum `sum_{a=0}^{S-1} |q_a| * 16^(S-1-a)`
    over all valid codes in `encoding`.
      - `TC`: `9 * 16^(S-1) - 1` (achieved by negative codes e.g. `-113 = (-8)*16 + 15 -> 143`)
      - `SM`: `2^(4S-1) - 1` (all digits share one sign)
      - `SM_CLIP`: `7 * 16^(S-1)` (all digits share one sign)
    """
    if slices < 1:
        raise ValueError(f"slices must be >= 1, got {slices}")
    if encoding == SliceEncoding.TC:
        return (9 << (4 * (slices - 1))) - 1
    return max_code_magnitude(slices, encoding)


def is_shared_exact_dyadic_representable(
    values: Sequence[Fraction],
    slices: int,
    encoding: SliceEncoding,
    exp_range: ExponentRange,
) -> bool:
    """
    Block-shared semantic representability predicate `RepExact(X, S, enc, E)`:
    returns True iff there exists ONE shared scale `(m, e)` with
    `m in {1..m_max}` (or fixed `m=8` if fixed_power_of_two) and
    `e in [e_min, e_max]` such that EVERY `v in values` admits `q_i in Q(S, enc)`
    satisfying `v == q_i * m * 2^(e - 3 - 4*(S - 1))`.
    Rules out both unrepresentable singletons (e.g., prime 11 under S=1 TC, E=[3,3])
    AND unshareable multi-element blocks (e.g., (1, 56) under S=1 TC, E=[3,3], m_max=8)!
    """
    if not values or all(v == 0 for v in values):
        return True
    q_max = max_code_magnitude(slices, encoding)
    lo = -q_max
    hi = (q_max - 1) if encoding == SliceEncoding.TC else q_max
    m_vals = (1,) if exp_range.fixed_power_of_two else tuple(range(1, exp_range.m_max + 1))
    for e in range(exp_range.e_min, exp_range.e_max + 1):
        sh = (e - 4 * (slices - 1)) if exp_range.fixed_power_of_two else (e - 3 - 4 * (slices - 1))
        pow2 = Fraction(1 << sh) if sh >= 0 else Fraction(1, 1 << (-sh))
        for m in m_vals:
            scale = Fraction(m) * pow2
            ok_all = True
            for v in values:
                if v == 0:
                    continue
                ratio = v / scale
                if ratio.denominator != 1 or not (lo <= ratio.numerator <= hi):
                    ok_all = False
                    break
            if ok_all:
                return True
    return False


def is_exact_dyadic_representable(
    val: Fraction,
    slices: int,
    encoding: SliceEncoding,
    exp_range: ExponentRange,
) -> bool:
    """Singleton convenience wrapper for `is_shared_exact_dyadic_representable`."""
    return is_shared_exact_dyadic_representable((val,), slices, encoding, exp_range)


def check_scale_domain_valid(
    mag_bound: Fraction,
    slices: int,
    encoding: SliceEncoding,
    scale_disc: ScaleDiscipline,
    exp_range: ExponentRange,
    exact_values: Optional[Sequence[Fraction]] = None,
) -> Optional[str]:
    """
    Verify static scale representability and normal-range preconditions.
    For `EXACT_DYADIC`, enforces block-shared `RepExact` across all supplied
    `exact_values` (or `mag_bound` when no explicit vector is supplied).
    """
    if mag_bound == 0:
        # Even for M == 0, canonical zero representation uses the smallest admissible
        # positive scale inside the discipline (`m=8, e=e_min` for E5M3; `2^e_min` for
        # E8M0/EXACT; `2^-126` for FP32_UP; `1` for TIGHT), so format bounds on E still apply!
        if scale_disc == ScaleDiscipline.E5M3_DYADIC:
            if exp_range.fixed_power_of_two or exp_range.m_max < 15:
                return (
                    f"E5M3_DYADIC requires variable significand m_max=15 (b_m=4), "
                    f"got fixed_power_of_two={exp_range.fixed_power_of_two}, m_max={exp_range.m_max}"
                )
            if exp_range.e_min < -15 or exp_range.e_max > 16:
                return f"E5M3_DYADIC exponent interval [{exp_range.e_min},{exp_range.e_max}] exceeds hardware [-15, 16]"
        elif scale_disc == ScaleDiscipline.E8M0_POW2:
            if exp_range.e_min < -126 or exp_range.e_max > 127:
                return f"E8M0_POW2 exponent interval [{exp_range.e_min},{exp_range.e_max}] exceeds hardware [-126, 127]"
        return None
    q_sym = symmetric_grid_max(slices, encoding)
    s_tight = mag_bound / q_sym
    if scale_disc == ScaleDiscipline.FP32_UP:
        if s_tight < FP32_MIN_NORMAL or mag_bound > FP32_MAX_NORMAL:
            return (
                f"FP32_UP scale {float(s_tight):.3e} outside normal binary32 range "
                f"[2^-126, 2^126] (M={float(mag_bound):.3e})"
            )
    elif scale_disc == ScaleDiscipline.E5M3_DYADIC:
        # Multi-slice E5M3 stores MSB block scale s_blk = m * 2^(e - 3) with m in {8..15} (b_m = 4)
        # and e in [e_min, e_max] subseteq [-15, 16]. Realizable block scales span
        # [2^e_min, (15/8) * 2^e_max], guaranteeing s in [s_blk, (9/8)*s_blk] inside declared E!
        if exp_range.fixed_power_of_two or exp_range.m_max < 15:
            return (
                f"E5M3_DYADIC requires variable significand m_max=15 (b_m=4), "
                f"got fixed_power_of_two={exp_range.fixed_power_of_two}, m_max={exp_range.m_max}"
            )
        if exp_range.e_min < -15 or exp_range.e_max > 16:
            return f"E5M3_DYADIC exponent interval [{exp_range.e_min},{exp_range.e_max}] exceeds hardware [-15, 16]"
        s_block = s_tight * (1 << (4 * (slices - 1)))
        min_realizable = Fraction(1 << exp_range.e_min) if exp_range.e_min >= 0 else Fraction(1, 1 << (-exp_range.e_min))
        max_pow2 = Fraction(1 << exp_range.e_max) if exp_range.e_max >= 0 else Fraction(1, 1 << (-exp_range.e_max))
        max_realizable = Fraction(15, 8) * max_pow2
        if s_block < min_realizable or s_block > max_realizable:
            return (
                f"E5M3_DYADIC block scale {float(s_block):.4e} not realizable inside declared "
                f"E=[{exp_range.e_min},{exp_range.e_max}] (realizable [{float(min_realizable):.4e}, {float(max_realizable):.4e}])"
            )
    elif scale_disc == ScaleDiscipline.E8M0_POW2:
        if exp_range.e_min < -126 or exp_range.e_max > 127:
            return f"E8M0_POW2 exponent interval [{exp_range.e_min},{exp_range.e_max}] exceeds hardware [-126, 127]"
        e_sel = _frac_ceil_log2(s_tight)
        if s_tight < E8M0_MIN_SCALE or s_tight > E8M0_MAX_SCALE or not (exp_range.e_min <= e_sel <= exp_range.e_max):
            return (
                f"E8M0_POW2 scale 2^{e_sel} (s_tight={float(s_tight):.3e}) not realizable inside declared "
                f"E=[{exp_range.e_min},{exp_range.e_max}]"
            )
    elif scale_disc == ScaleDiscipline.EXACT_DYADIC:
        vals_to_check = tuple(exact_values) if exact_values is not None else (mag_bound,)
        if not is_shared_exact_dyadic_representable(vals_to_check, slices, encoding, exp_range):
            return (
                f"EXACT_DYADIC shared-scale representability violation: values {vals_to_check} "
                f"admit no single shared (m, e) for S={slices}, enc={encoding.value}, "
                f"E=[{exp_range.e_min},{exp_range.e_max}], m_max={exp_range.m_max}"
            )
    return None


def single_operand_error_bound_exact(
    slices: int,
    encoding: SliceEncoding,
    scale_disc: ScaleDiscipline,
) -> Fraction:
    """
    Exact rational envelope-normalized single-operand quantization error bound
    `u(S, enc, scale)` such that `|hat_x - x| <= u * M` for all `x in [-M, +M]`.
    Valid strictly because `TC`, `SM`, and `SM_CLIP` are contiguous hole-free grids!
    """
    if slices < 1:
        raise ValueError(f"slices must be >= 1, got {slices}")
    if scale_disc == ScaleDiscipline.EXACT_DYADIC:
        return Fraction(0)
    q_sym = symmetric_grid_max(slices, encoding)
    u_tight = Fraction(1, 2 * q_sym)
    if scale_disc == ScaleDiscipline.TIGHT_REAL:
        return u_tight
    if scale_disc == ScaleDiscipline.FP32_UP:
        return u_tight * _FRAC_FP32_UP
    if scale_disc == ScaleDiscipline.E5M3_DYADIC:
        return u_tight * _FRAC_E5M3_UP
    if scale_disc == ScaleDiscipline.E8M0_POW2:
        return 2 * u_tight
    raise ValueError(f"Unsupported scale discipline: {scale_disc}")


def single_operand_error_bound_outward(
    slices: int,
    encoding: SliceEncoding,
    scale_disc: ScaleDiscipline,
) -> float:
    """
    Zero-`log2` outward-rounded IEEE-754 binary64 upper bound on single-operand
    quantization error. Guaranteed `Fraction(result) >= single_operand_error_bound_exact(...)`.
    """
    if scale_disc == ScaleDiscipline.EXACT_DYADIC:
        return 0.0
    q_sym = float(symmetric_grid_max(slices, encoding))
    u_tight_hi = f64_div_up(1.0, f64_mul_dn(2.0, q_sym))
    if scale_disc == ScaleDiscipline.TIGHT_REAL:
        return u_tight_hi
    if scale_disc == ScaleDiscipline.FP32_UP:
        return f64_mul_up(u_tight_hi, C_FP32_UP_HI)
    if scale_disc == ScaleDiscipline.E5M3_DYADIC:
        return f64_mul_up(u_tight_hi, C_E5M3_UP_HI)
    if scale_disc == ScaleDiscipline.E8M0_POW2:
        return f64_ldexp_up(u_tight_hi, 1)
    raise ValueError(f"Unsupported scale discipline: {scale_disc}")


def bilinear_error_bound_exact(u_x: Fraction, u_w: Fraction) -> Fraction:
    """Exact bilinear product relative error: `u_x + u_w + u_x * u_w`."""
    return u_x + u_w + u_x * u_w


def bilinear_error_bound_outward(u_x: float, u_w: float) -> float:
    """Outward-rounded bilinear product relative error: `>= u_x + u_w + u_x * u_w`."""
    return f64_add_up(f64_add_up(u_x, u_w), f64_mul_up(u_x, u_w))


# ---------------------------------------------------------------------------
# 3. Exact Accumulator Bit-Width & Order-Invariant Q32 int64 Certification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccumulatorCertificate:
    """Machine-checkable accumulator width and zero-overflow certificate."""
    k_dim: int
    slices_x: int
    slices_w: int
    encoding: SliceEncoding
    max_product_monolithic: int
    max_sum_monolithic: int
    min_width_monolithic: int
    closed_form_tc_width: int          # floor(log2 K) + 4*(S_X + S_W) for unrestricted TC
    max_sum_nibble_order_env: int      # Conservative radix-weighted L1 envelope (sufficient)
    suff_width_nibble_order: int       # Sufficient signed bits under arbitrary nibble order
    exact_sum_nibble_order: int        # Exact peak arbitrary-order prefix (TC: K*(64*tX*tW + (tX-1)*(tW-1)))
    exact_width_nibble_order: int      # Exact minimal signed bits under arbitrary nibble order
    max_diagonal_sum_env: int          # Conservative diagonal sum envelope (sufficient)
    suff_width_diagonal: int           # Sufficient signed bits per product diagonal
    fits_int32_monolithic: bool
    fits_int64_monolithic: bool
    fits_int64_nibble_order: bool
    fits_int64_diagonal: bool
    tightness_witness_val: int         # Constructive monolithic sum overflowing (min_width_monolithic - 1)

    @property
    def min_width_nibble_order(self) -> int:
        return self.suff_width_nibble_order

    @property
    def min_width_diagonal(self) -> int:
        return self.suff_width_diagonal

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k_dim": self.k_dim,
            "slices_x": self.slices_x,
            "slices_w": self.slices_w,
            "encoding": self.encoding.value,
            "max_product_monolithic": self.max_product_monolithic,
            "max_sum_monolithic": self.max_sum_monolithic,
            "min_width_monolithic": self.min_width_monolithic,
            "closed_form_tc_width": self.closed_form_tc_width,
            "max_sum_nibble_order_env": self.max_sum_nibble_order_env,
            "suff_width_nibble_order": self.suff_width_nibble_order,
            "exact_sum_nibble_order": self.exact_sum_nibble_order,
            "exact_width_nibble_order": self.exact_width_nibble_order,
            "max_diagonal_sum_env": self.max_diagonal_sum_env,
            "suff_width_diagonal": self.suff_width_diagonal,
            "fits_int32_monolithic": self.fits_int32_monolithic,
            "fits_int64_monolithic": self.fits_int64_monolithic,
            "fits_int64_nibble_order": self.fits_int64_nibble_order,
            "fits_int64_diagonal": self.fits_int64_diagonal,
            "tightness_witness_val": self.tightness_witness_val,
        }


def min_signed_twos_complement_bits(max_abs_val: int) -> int:
    """
    Exact minimum signed two's-complement bit-width `W` such that
    `[-max_abs_val, +max_abs_val] subseteq [-2^(W-1), 2^(W-1) - 1]`.
    """
    if max_abs_val < 0:
        raise ValueError(f"max_abs_val must be non-negative, got {max_abs_val}")
    if max_abs_val == 0:
        return 2
    return max_abs_val.bit_length() + 1


def certify_accumulator_width(
    k_dim: int,
    slices_x: int = 1,
    slices_w: int = 1,
    encoding: SliceEncoding = SliceEncoding.TC,
) -> AccumulatorCertificate:
    """
    Compute exact monolithic signed two's-complement accumulator width invariant
    and sound sufficient nibble-order / diagonal-multiplicity widths for a
    length-`k_dim` inner product of `slices_x`-slice x `slices_w`-slice integers.

    For unrestricted `TC` with `w_x = 4*slices_x`, `w_w = 4*slices_w`:
        min_width_monolithic == floor(log2 K) + w_x + w_w  (exact and bit-minimal).
    """
    if k_dim < 1:
        raise ValueError(f"k_dim must be >= 1, got {k_dim}")
    qx_max = max_code_magnitude(slices_x, encoding)
    qw_max = max_code_magnitude(slices_w, encoding)
    p_max = qx_max * qw_max
    s_max_mono = k_dim * p_max
    w_mono = min_signed_twos_complement_bits(s_max_mono)
    closed_form = int_floor_log2(k_dim) + 4 * (slices_x + slices_w)

    # Sound sufficient arbitrary nibble-pair order L1 bound
    l1_x = nibble_l1_envelope(slices_x, encoding)
    l1_w = nibble_l1_envelope(slices_w, encoding)
    s_max_nib = k_dim * l1_x * l1_w
    w_nib = min_signed_twos_complement_bits(s_max_nib)
    # Exact arbitrary-order nibble prefix bound:
    # For unrestricted TC, t_X = 16^(S_X-1), t_W = 16^(S_W-1):
    #   exact per-pair max positive prefix = 64*t_X*t_W + (t_X - 1)*(t_W - 1)
    # (attained by (-8, 15, ..., 15) x (-8, 15, ..., 15) accumulating positive products first).
    # For SM and SM_CLIP, all digits share one sign so L1 = Q_max is already exact!
    if encoding == SliceEncoding.TC:
        t_x = 1 << (4 * (slices_x - 1))
        t_w = 1 << (4 * (slices_w - 1))
        s_exact_nib = k_dim * (64 * t_x * t_w + (t_x - 1) * (t_w - 1))
    else:
        s_exact_nib = s_max_nib
    w_exact_nib = min_signed_twos_complement_bits(s_exact_nib)

    # Sound sufficient single product diagonal `d` bound
    max_diag = 0
    for d in range(slices_x + slices_w - 1):
        diag_terms = 0
        for a in range(slices_x):
            b = d - a
            if 0 <= b < slices_w:
                ax = 8 if (encoding == SliceEncoding.TC and a == 0) else (7 if a == 0 else 15)
                bw = 8 if (encoding == SliceEncoding.TC and b == 0) else (7 if b == 0 else 15)
                diag_terms += ax * bw
        max_diag = max(max_diag, k_dim * diag_terms)
    w_diag = min_signed_twos_complement_bits(max_diag)

    int32_max = (1 << 31) - 1
    return AccumulatorCertificate(
        k_dim=k_dim,
        slices_x=slices_x,
        slices_w=slices_w,
        encoding=encoding,
        max_product_monolithic=p_max,
        max_sum_monolithic=s_max_mono,
        min_width_monolithic=w_mono,
        closed_form_tc_width=closed_form,
        max_sum_nibble_order_env=s_max_nib,
        suff_width_nibble_order=w_nib,
        exact_sum_nibble_order=s_exact_nib,
        exact_width_nibble_order=w_exact_nib,
        max_diagonal_sum_env=max_diag,
        suff_width_diagonal=w_diag,
        fits_int32_monolithic=(s_max_mono <= int32_max),
        fits_int64_monolithic=(s_max_mono <= INT64_MAX),
        fits_int64_nibble_order=(s_max_nib <= INT64_MAX),
        fits_int64_diagonal=(max_diag <= INT64_MAX),
        tightness_witness_val=s_max_mono,
    )


@dataclass(frozen=True)
class Q32GroupSpec:
    """Group-quantized contraction descriptor for Q32 `int64` certification."""
    group_size: int
    exp_x: ExponentRange
    exp_w: ExponentRange
    slices_x: int = 1
    slices_w: int = 1
    encoding: SliceEncoding = SliceEncoding.TC


@dataclass(frozen=True)
class Q32Certificate:
    """
    Order-invariant Q32 `int64` safety certificate across group-aligned reductions.
    Under scaling convention `Q_g = d_g * m_X * m_W * 2^(e_X + e_W + 26 - delta - 4*(S_X + S_W - 2))`:
      - `delta = 8`: explicit 2^-8 normalized Q24-in-Q32 (`e_X + e_W >= -18 + 4*(S_X + S_W - 2)`)
      - `delta = 0`: unnormalized Q32 (`e_X + e_W >= -26 + 4*(S_X + S_W - 2)`)
    Sound sufficient conditions for any realization, and necessary-and-sufficient
    over the universal independent full-codebook realization domain containing
    odd-product codes and simultaneous positive-maximum group assignments.
    """
    delta: int
    min_exp_sum_required: int
    observed_min_exp_sum: int
    integrality_ok: bool
    l1_peak_sum: int
    int64_limit: int
    l1_no_overflow_ok: bool
    certified: bool
    headroom_bits: float
    q32_payload_bits: int = 64
    diagnostics: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "delta": self.delta,
            "min_exp_sum_required": self.min_exp_sum_required,
            "observed_min_exp_sum": self.observed_min_exp_sum,
            "integrality_ok": self.integrality_ok,
            "l1_peak_sum": self.l1_peak_sum,
            "int64_limit": self.int64_limit,
            "l1_no_overflow_ok": self.l1_no_overflow_ok,
            "q32_payload_bits": self.q32_payload_bits,
            "certified": self.certified,
            "headroom_bits": self.headroom_bits,
            "diagnostics": list(self.diagnostics),
        }


def certify_q32_int64(groups: Sequence[Q32GroupSpec], delta: int = 8) -> Q32Certificate:
    """
    Certify exact bit-identical, group-permutation-invariant Q32 `int64` accumulation
    in exact arbitrary-precision integer arithmetic using unified decoded LSB exponents:
      h_g = e_{X,lsb}^{(g)} + e_{W,lsb}^{(g)} + 32 - delta
    (which reduces to e_X + e_W + 26 - delta - 4*(S_X + S_W - 2) for E5M3 and
     e_X + e_W + 32 - delta - 4*(S_X + S_W - 2) for fixed-power-of-two EXACT).
    """
    if not groups:
        raise ValueError("groups must be non-empty")
    if delta < 0:
        raise ValueError(f"delta must be non-negative, got {delta}")
    diagnostics: List[str] = []
    min_req_global = max(
        delta - 32 + (0 if g.exp_x.fixed_power_of_two else 3) + (0 if g.exp_w.fixed_power_of_two else 3) + 4 * (g.slices_x + g.slices_w - 2)
        for g in groups
    )
    min_obs = min(g.exp_x.e_min + g.exp_w.e_min for g in groups)
    integrality_ok = True
    l1_peak = 0

    for idx, g in enumerate(groups):
        if g.group_size < 1:
            raise ValueError(f"group {idx} has invalid group_size={g.group_size}")
        lsb_x_min = g.exp_x.lsb_exponent(g.slices_x)
        lsb_w_min = g.exp_w.lsb_exponent(g.slices_w)
        lsb_x_max = g.exp_x.lsb_exponent_max(g.slices_x)
        lsb_w_max = g.exp_w.lsb_exponent_max(g.slices_w)
        shift_min = lsb_x_min + lsb_w_min + 32 - delta
        if shift_min < 0:
            integrality_ok = False
            diagnostics.append(
                f"group[{idx}] fails integrality: e_X_lsb({lsb_x_min}) + "
                f"e_W_lsb({lsb_w_min}) + 32 - delta({delta}) = {shift_min} < 0 "
                f"(S_X={g.slices_x}, S_W={g.slices_w})"
            )
        qx_max = max_code_magnitude(g.slices_x, g.encoding)
        qw_max = max_code_magnitude(g.slices_w, g.encoding)
        dg_max = g.group_size * qx_max * qw_max
        shift_max = lsb_x_max + lsb_w_max + 32 - delta
        mx_max = 1 if g.exp_x.fixed_power_of_two else g.exp_x.m_max
        mw_max = 1 if g.exp_w.fixed_power_of_two else g.exp_w.m_max
        mant_prod = mx_max * mw_max
        if shift_max >= 0:
            qg_max = (dg_max * mant_prod) << shift_max
        else:
            qg_max = ((dg_max * mant_prod) + (1 << (-shift_max)) - 1) >> (-shift_max)
        l1_peak += qg_max

    l1_ok = l1_peak <= INT64_MAX
    if not l1_ok:
        diagnostics.append(
            f"L1 order-invariant overflow risk: sum_g |Q_g|_max = {l1_peak} > 2^63 - 1 ({INT64_MAX})"
        )
    if l1_peak == 0:
        headroom = 63.0
    elif l1_ok:
        headroom = 63.0 - math.log2(float(l1_peak)) if l1_peak < (1 << 63) else 0.0
    else:
        headroom = -float(l1_peak.bit_length() - 63)

    return Q32Certificate(
        delta=delta,
        min_exp_sum_required=min_req_global,
        observed_min_exp_sum=min_obs,
        integrality_ok=integrality_ok,
        l1_peak_sum=l1_peak,
        int64_limit=INT64_MAX,
        l1_no_overflow_ok=l1_ok,
        certified=(integrality_ok and l1_ok),
        headroom_bits=headroom,
        q32_payload_bits=min_signed_twos_complement_bits(l1_peak),
        diagnostics=tuple(diagnostics),
    )


# ---------------------------------------------------------------------------
# 4. Zero-log2 Outward-Rounded Row Pruning & Unbounded Integer Depth Selector
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RowScheduleCertificate:
    """
    Certified zero-`log2` outward-rounded pruning & per-edge depth schedule.
    When `max_slices` is `None` (default), every active edge receives an exact
    sufficient integer depth `S_j >= 1` (unbounded radix-16 slices) satisfying
    the per-edge outward test; edges with `S_j > 4` are reported in `wide_indices`.
    When `max_slices` is bounded (e.g., 4) and `allow_exact_fallback=False`, any
    edge exceeding `max_slices` sets `certified=False` (honest `UNSAT`).
    """
    pruned_indices: Tuple[int, ...]
    active_indices: Tuple[int, ...]
    depths: Dict[int, Optional[int]]  # active idx -> S >= 1 (or None if routed to exact FP64 lane)
    wide_indices: Tuple[int, ...]     # active indices requiring S > 4
    fallback_indices: Tuple[int, ...] # active indices routed to exact lane (None)
    k_max: float
    m_max: float
    budget_exact: Fraction
    prune_err_exact: Fraction
    quant_err_exact: Fraction
    total_err_exact: Fraction
    sound: bool


def prune_and_assign_outward(
    weights_k: Sequence[float],
    magnitudes_m: Sequence[float],
    target_bits: int,
    theta: float = 0.25,
    mode: str = "dual",
    scale_disc: ScaleDiscipline = ScaleDiscipline.TIGHT_REAL,
    max_slices: Optional[int] = None,
    allow_exact_fallback: bool = False,
    verify_exact: bool = True,
    enforce_scale_domain: bool = True,
    encoding: SliceEncoding = SliceEncoding.TC,
    exp_range: Optional[ExponentRange] = None,
) -> RowScheduleCertificate:
    """
    Zero-`log2` outward-rounded row pruning & per-edge depth assignment
    guaranteeing `E_prune + E_quant <= 2^(-target_bits)` for signed or unsigned
    weights (explicit absolute-value normalization, exact zero handling,
    sound scale-discipline constant, and per-edge scale-domain realizability
    when `enforce_scale_domain=True`).
    """
    n = len(weights_k)
    if n != len(magnitudes_m):
        raise ValueError("weights_k and magnitudes_m must have identical length")
    if not (0 <= target_bits <= 12) or n > 10000:
        raise ValueError(f"Domain violation: target_bits={target_bits}, N={n}")
    if not (theta == 0.0 or (2.0 ** -1000 <= theta < 1.0)):
        raise ValueError(f"theta must be 0.0 or in [2^-1000, 1.0), got {theta}")
    if mode not in ("dual", "vo"):
        raise ValueError(f"Unsupported mode: {mode}")

    budget_exact = Fraction(1, 1 << target_bits)
    if n == 0:
        return RowScheduleCertificate(
            (), (), {}, (), (), 0.0, 0.0, budget_exact, Fraction(0), Fraction(0), Fraction(0), True
        )

    abs_k = [abs(float(v)) for v in weights_k]
    abs_m = [abs(float(v)) for v in magnitudes_m]
    k_max = max(abs_k)
    m_max = max(abs_m)
    if k_max == 0.0 or m_max == 0.0:
        return RowScheduleCertificate(
            tuple(range(n)), (), {}, (), (), 0.0, 0.0, budget_exact, Fraction(0), Fraction(0), Fraction(0), True
        )

    zero_edges = [j for j in range(n) if abs_k[j] == 0.0 or abs_m[j] == 0.0]
    pos_edges = [j for j in range(n) if abs_k[j] > 0.0 and abs_m[j] > 0.0]

    rhos_up: Dict[int, float] = {}
    for j in pos_edges:
        rk = f64_div_up(abs_k[j], k_max)
        rm = f64_div_up(abs_m[j], m_max)
        rhos_up[j] = f64_mul_up(rk, rm)

    if theta == 0.0:
        pruned_pos: List[int] = []
    else:
        order = sorted(pos_edges, key=lambda idx: (rhos_up[idx], idx))
        p_rhs = f64_mul_dn(theta, 2.0 ** (-target_bits))
        pruned_pos = []
        csum_up = 0.0
        for idx in order:
            cand = f64_add_up(csum_up, rhos_up[idx])
            if cand <= p_rhs:
                csum_up = cand
                pruned_pos.append(idx)
            else:
                break

    pruned = sorted(zero_edges + pruned_pos)
    pruned_set = set(pruned)
    active = [j for j in range(n) if j not in pruned_set]

    # Exact scale-discipline adjusted constant for bilinear dual or value-only mode:
    # - TIGHT_REAL (SM_CLIP/TC/SM): u <= (8/7)*16^-S => dual c = 116/49, vo c = 8/7 (<= 23/20).
    # - FP32_UP: scale factor (1 + 2^-23).
    # - E5M3_DYADIC: u <= (9/8)*(8/7)*16^-S = (9/7)*16^-S <= 9/112 at S=1
    #     => dual 2u + u^2 <= (2 + 9/112)*(9/7)*16^-S = (2097/784)*16^-S, vo c = 9/7.
    # - E8M0_POW2: u <= (16/7)*16^-S <= 1/7 at S=1 => dual 2u + u^2 <= (240/49)*16^-S, vo c = 16/7.
    # - EXACT_DYADIC: c = 0. Fail-closed on unknown disciplines.
    if scale_disc == ScaleDiscipline.TIGHT_REAL:
        c_exact = _FRAC_116_49 if mode == "dual" else _FRAC_23_20
    elif scale_disc == ScaleDiscipline.FP32_UP:
        c_exact = (_FRAC_116_49 if mode == "dual" else _FRAC_23_20) * _FRAC_FP32_UP * _FRAC_FP32_UP
    elif scale_disc == ScaleDiscipline.E5M3_DYADIC:
        c_exact = Fraction(2097, 784) if mode == "dual" else Fraction(9, 7)
    elif scale_disc == ScaleDiscipline.E8M0_POW2:
        c_exact = Fraction(240, 49) if mode == "dual" else Fraction(16, 7)
    elif scale_disc == ScaleDiscipline.EXACT_DYADIC:
        c_exact = Fraction(0)
    else:
        raise ValueError(f"Unsupported scale discipline: {scale_disc}")
    c_hi = frac_to_f64_up(c_exact)

    # Default hardware exponent range for scale-domain realizability checks
    if exp_range is not None:
        eff_exp_range = exp_range
    elif scale_disc == ScaleDiscipline.E8M0_POW2:
        eff_exp_range = ExponentRange(-126, 127, fixed_power_of_two=True)
    elif scale_disc == ScaleDiscipline.E5M3_DYADIC:
        eff_exp_range = ExponentRange(-15, 16, m_max=15, fixed_power_of_two=False)
    else:
        eff_exp_range = ExponentRange(-15, 16)

    def _edge_depth_realizable(idx: int, s_cand: int) -> bool:
        if not enforce_scale_domain or scale_disc in (ScaleDiscipline.TIGHT_REAL, ScaleDiscipline.EXACT_DYADIC):
            return True
        if check_scale_domain_valid(Fraction(abs_k[idx]), s_cand, encoding, scale_disc, eff_exp_range) is not None:
            return False
        if mode == "dual":
            if check_scale_domain_valid(Fraction(abs_m[idx]), s_cand, encoding, scale_disc, eff_exp_range) is not None:
                return False
        return True

    rhs_quant = f64_sub_dn(1.0, theta)
    active_count = len(active)
    depths: Dict[int, Optional[int]] = {}
    wide_edges: List[int] = []
    fallback_edges: List[int] = []
    cap_failed = False

    s_limit = max_slices if max_slices is not None else 16
    for j in active:
        if c_exact == 0:
            depths[j] = 1
            continue
        base_up = f64_mul_up(c_hi, f64_mul_up(float(active_count), rhos_up[j]))
        chosen: Optional[int] = None
        for s in range(1, s_limit + 1):
            if not _edge_depth_realizable(j, s):
                continue
            lhs_up = f64_ldexp_up(base_up, target_bits - 4 * s)
            if lhs_up <= rhs_quant:
                chosen = s
                break
        if chosen is not None:
            depths[j] = chosen
            if chosen > 4:
                wide_edges.append(j)
        else:
            if allow_exact_fallback:
                depths[j] = None
                fallback_edges.append(j)
            else:
                depths[j] = None
                fallback_edges.append(j)
                cap_failed = True

    prune_err_exact = Fraction(0)
    quant_err_exact = Fraction(0)
    sound = not cap_failed
    if verify_exact:
        fk_max = Fraction(k_max)
        fm_max = Fraction(m_max)
        for j in pruned:
            if abs_k[j] > 0.0 and abs_m[j] > 0.0:
                rho_ex = (Fraction(abs_k[j]) / fk_max) * (Fraction(abs_m[j]) / fm_max)
                prune_err_exact += rho_ex
        for j in active:
            s_opt = depths[j]
            if s_opt is not None:
                rho_ex = (Fraction(abs_k[j]) / fk_max) * (Fraction(abs_m[j]) / fm_max)
                quant_err_exact += rho_ex * c_exact * Fraction(1, 1 << (4 * s_opt))
        sound = (not cap_failed) and ((prune_err_exact + quant_err_exact) <= budget_exact)

    return RowScheduleCertificate(
        pruned_indices=tuple(pruned),
        active_indices=tuple(active),
        depths=depths,
        wide_indices=tuple(wide_edges),
        fallback_indices=tuple(fallback_edges),
        k_max=k_max,
        m_max=m_max,
        budget_exact=budget_exact,
        prune_err_exact=prune_err_exact,
        quant_err_exact=quant_err_exact,
        total_err_exact=prune_err_exact + quant_err_exact,
        sound=sound,
    )


def prune_and_assign_marginal_optimal(
    weights_k: Sequence[float],
    magnitudes_m: Sequence[float],
    target_bits: int,
    mode: str = "dual",
    scale_disc: ScaleDiscipline = ScaleDiscipline.TIGHT_REAL,
    max_slices: int = 16,
    enforce_scale_domain: bool = True,
    encoding: SliceEncoding = SliceEncoding.TC,
    exp_range: Optional[ExponentRange] = None,
) -> RowScheduleCertificate:
    """
    Globally unit-cost-optimal separable marginal-benefit allocator for the
    exact surrogate `f(0) = 1`, `f(s) = c(D) * 16^-s` (`s >= 1`), enforcing
    per-edge scale-domain legal depth prefixes `D_j = {1..S_j^max}` when
    `enforce_scale_domain=True` (Federgruen-Groenevelt optimality holds over
    every contiguous prefix domain).
    """
    n = len(weights_k)
    if n != len(magnitudes_m):
        raise ValueError("weights_k and magnitudes_m must have identical length")
    budget_exact = Fraction(1, 1 << target_bits)
    if n == 0:
        return RowScheduleCertificate((), (), {}, (), (), 0.0, 0.0, budget_exact, Fraction(0), Fraction(0), Fraction(0), True)
    abs_k = [abs(float(v)) for v in weights_k]
    abs_m = [abs(float(v)) for v in magnitudes_m]
    k_max = max(abs_k)
    m_max = max(abs_m)
    if k_max == 0.0 or m_max == 0.0:
        return RowScheduleCertificate(tuple(range(n)), (), {}, (), (), 0.0, 0.0, budget_exact, Fraction(0), Fraction(0), Fraction(0), True)

    if scale_disc == ScaleDiscipline.TIGHT_REAL:
        c_exact = _FRAC_116_49 if mode == "dual" else _FRAC_23_20
    elif scale_disc == ScaleDiscipline.FP32_UP:
        c_exact = (_FRAC_116_49 if mode == "dual" else _FRAC_23_20) * _FRAC_FP32_UP * _FRAC_FP32_UP
    elif scale_disc == ScaleDiscipline.E5M3_DYADIC:
        c_exact = Fraction(2097, 784) if mode == "dual" else Fraction(9, 7)
    elif scale_disc == ScaleDiscipline.E8M0_POW2:
        c_exact = Fraction(240, 49) if mode == "dual" else Fraction(16, 7)
    elif scale_disc == ScaleDiscipline.EXACT_DYADIC:
        c_exact = Fraction(0)
    else:
        raise ValueError(f"Unsupported scale discipline: {scale_disc}")

    if exp_range is not None:
        eff_exp_range = exp_range
    elif scale_disc == ScaleDiscipline.E8M0_POW2:
        eff_exp_range = ExponentRange(-126, 127, fixed_power_of_two=True)
    elif scale_disc == ScaleDiscipline.E5M3_DYADIC:
        eff_exp_range = ExponentRange(-15, 16, m_max=15, fixed_power_of_two=False)
    else:
        eff_exp_range = ExponentRange(-15, 16)

    def _legal_prefix_max(idx: int) -> int:
        if not enforce_scale_domain or scale_disc in (ScaleDiscipline.TIGHT_REAL, ScaleDiscipline.EXACT_DYADIC):
            return max_slices
        if abs_k[idx] == 0.0 or abs_m[idx] == 0.0:
            return 0
        s_hi = 0
        for s_cand in range(1, max_slices + 1):
            ok_k = check_scale_domain_valid(Fraction(abs_k[idx]), s_cand, encoding, scale_disc, eff_exp_range) is None
            ok_m = (mode != "dual") or (
                check_scale_domain_valid(Fraction(abs_m[idx]), s_cand, encoding, scale_disc, eff_exp_range) is None
            )
            if ok_k and ok_m:
                s_hi = s_cand
            else:
                break
        return s_hi

    def _f(s: int) -> Fraction:
        return Fraction(1) if s == 0 else (c_exact * Fraction(1, 1 << (4 * s)))

    fk_max, fm_max = Fraction(k_max), Fraction(m_max)
    rhos: List[Fraction] = [
        ((Fraction(abs_k[j]) / fk_max) * (Fraction(abs_m[j]) / fm_max)) if (abs_k[j] > 0.0 and abs_m[j] > 0.0) else Fraction(0)
        for j in range(n)
    ]
    edge_caps = [_legal_prefix_max(j) for j in range(n)]
    s_cur = [0] * n
    cur_err = sum(rhos, Fraction(0))
    heap: List[Tuple[Fraction, int, int]] = []
    for j in range(n):
        if rhos[j] > 0 and edge_caps[j] >= 1:
            gain = rhos[j] * (_f(0) - _f(1))
            heapq.heappush(heap, (-gain, j, 1))
    while cur_err > budget_exact and heap:
        neg_gain, j, s_next = heapq.heappop(heap)
        s_cur[j] = s_next
        cur_err += neg_gain  # neg_gain is -gain
        if s_next < edge_caps[j]:
            nxt_gain = rhos[j] * (_f(s_next) - _f(s_next + 1))
            if nxt_gain > 0:
                heapq.heappush(heap, (-nxt_gain, j, s_next + 1))

    pruned = tuple(j for j in range(n) if s_cur[j] == 0)
    active = tuple(j for j in range(n) if s_cur[j] > 0)
    depths: Dict[int, Optional[int]] = {j: s_cur[j] for j in active}
    wide = tuple(j for j in active if s_cur[j] > 4)
    prune_err = sum((rhos[j] for j in pruned), Fraction(0))
    quant_err = sum((rhos[j] * _f(s_cur[j]) for j in active), Fraction(0))
    tot_err = prune_err + quant_err
    return RowScheduleCertificate(
        pruned_indices=pruned,
        active_indices=active,
        depths=depths,
        wide_indices=wide,
        fallback_indices=(),
        k_max=k_max,
        m_max=m_max,
        budget_exact=budget_exact,
        prune_err_exact=prune_err,
        quant_err_exact=quant_err,
        total_err_exact=tot_err,
        sound=(tot_err <= budget_exact),
    )


# ---------------------------------------------------------------------------
# 5. Tensor Program DAG IR, Dependent Type-Checker & Q32-Aware Synthesizer
# ---------------------------------------------------------------------------

class OpKind(str, enum.Enum):
    INPUT = "INPUT"
    WEIGHT = "WEIGHT"
    MATMUL = "MATMUL"           # Y = X @ W^T (requires STORED inputs -> emits ACCUM)
    ADD = "ADD"                 # Z = X + Y (scale-aligned exact addition -> emits ACCUM)
    SCALE = "SCALE"             # Y = alpha * X (exact scaling -> emits ACCUM)
    ACTIVATION = "ACTIVATION"   # Elementwise Lipschitz op + explicit impl approximation error
    MOE_COMBINE = "MOE_COMBINE" # Fixed-support weighted expert sum sum_e g_e * E_e -> emits ACCUM
    REQUANTIZE = "REQUANTIZE"   # Explicit transition ACCUM/STORED -> STORED(S')


# Certified global Lipschitz constants (exact rational upper bounds)
ACTIVATION_LIPSCHITZ_EXACT: Dict[str, Fraction] = {
    "relu": Fraction(1, 1),
    "identity": Fraction(1, 1),
    "tanh": Fraction(1, 1),
    "sigmoid": Fraction(1, 4),
    "softmax": Fraction(1, 2),      # Exact l_inf -> l_inf Jacobian row-L1 max = max 2p(1-p) = 1/2
    "silu": Fraction(11, 10),       # Exact max |SiLU'(x)| = 1.09983932... < 11/10
    "gelu": Fraction(113, 100),     # Exact max |GELU'(x)| = Phi(sqrt(2)) + 1/(e*sqrt(pi)) = 1.12890415... < 113/100
}

# Default integer implementation approximation error (0 for piecewise-linear exact ops;
# 2^-16 certified Q16 LUT/polynomial approximation floor for transcendental ops)
DEFAULT_ACTIVATION_IMPL_ERR: Dict[str, Fraction] = {
    "relu": Fraction(0),
    "identity": Fraction(0),
    "tanh": Fraction(1, 65536),
    "sigmoid": Fraction(1, 65536),
    "softmax": Fraction(1, 65536),
    "silu": Fraction(1, 65536),
    "gelu": Fraction(1, 65536),
}


@dataclass
class TensorNode:
    """Single node in a statically typed multi-slice integer tensor program DAG."""
    name: str
    op: OpKind
    shape: Tuple[int, ...]
    inputs: Tuple[str, ...] = ()
    # Static metadata / domain bounds
    mag_bound: Fraction = Fraction(1, 1)
    row_l1_bound: Optional[Fraction] = None
    exp_range: ExponentRange = field(default_factory=ExponentRange)
    encoding: SliceEncoding = SliceEncoding.TC
    scale_disc: ScaleDiscipline = ScaleDiscipline.TIGHT_REAL
    quantizable: bool = True
    fixed_slices: Optional[int] = None
    # Op-specific parameters
    k_dim: Optional[int] = None
    batch_m: int = 1
    out_dim: Optional[int] = None
    scale_factor: Fraction = Fraction(1, 1)
    scale_shift_exp: int = 0          # Dyadic exponent shift of scale_factor for aligned width
    activation_kind: str = "relu"
    activation_impl_err: Optional[Fraction] = None  # Explicit integer approximation error (None -> default)
    activation_out_frac_bits: int = 16              # Output binary point e'_lsb = -16 for Q16 transcendental LUT
    moe_weights: Tuple[Fraction, ...] = ()
    moe_weight_errs: Tuple[Fraction, ...] = ()
    moe_gate_frac_bits: int = 0                     # Executed dyadic gate fractional bits hat_b_g
    align_frac_bits: Optional[int] = None           # Target dyadic grid Q-bits when converting non-dyadic inputs (default 20)
    exact_values: Optional[Tuple[Fraction, ...]] = None  # Optional concrete values for shared EXACT_DYADIC check
    q32_groups: Optional[int] = None
    q32_delta: int = 8
    act_levels_tau: int = 127

    def __post_init__(self) -> None:
        if not isinstance(self.mag_bound, Fraction):
            self.mag_bound = Fraction(str(self.mag_bound))
        if self.row_l1_bound is not None and not isinstance(self.row_l1_bound, Fraction):
            self.row_l1_bound = Fraction(str(self.row_l1_bound))
        if not isinstance(self.scale_factor, Fraction):
            self.scale_factor = Fraction(str(self.scale_factor))
        if self.activation_impl_err is not None and not isinstance(self.activation_impl_err, Fraction):
            self.activation_impl_err = Fraction(str(self.activation_impl_err))
        if self.mag_bound < 0:
            raise ValueError(f"Node {self.name}: mag_bound must be >= 0")
        if self.row_l1_bound is not None and self.row_l1_bound < 0:
            raise ValueError(f"Node {self.name}: row_l1_bound must be >= 0")
        if self.fixed_slices is not None and not (1 <= self.fixed_slices <= 4):
            raise ValueError(f"Node {self.name}: fixed_slices must be in 1..4")


class TensorGraph:
    """Acyclic computation graph of pure-integer multi-slice tensor operations."""

    def __init__(self, name: str = "tensor_program") -> None:
        self.name = name
        self.nodes: Dict[str, TensorNode] = {}
        self.order: List[str] = []
        self.outputs: List[str] = []

    def add_node(self, node: TensorNode, is_output: bool = False) -> TensorNode:
        if node.name in self.nodes:
            raise ValueError(f"Duplicate node name: {node.name}")
        for dep in node.inputs:
            if dep not in self.nodes:
                raise ValueError(f"Node {node.name} references unknown input {dep}")
        self.nodes[node.name] = node
        self.order.append(node.name)
        if is_output:
            self.outputs.append(node.name)
        return node

    def free_slice_nodes(self) -> List[str]:
        """Return ordered list of `STORED` nodes whose slice count S is free to synthesize."""
        result: List[str] = []
        for nm in self.order:
            nd = self.nodes[nm]
            if nd.quantizable and nd.fixed_slices is None and nd.op in (
                OpKind.INPUT,
                OpKind.WEIGHT,
                OpKind.REQUANTIZE,
            ):
                result.append(nm)
        return result

    def default_slices(self, s_init: int = 1) -> Dict[str, int]:
        slices: Dict[str, int] = {}
        for nm in self.order:
            nd = self.nodes[nm]
            if nd.fixed_slices is not None:
                slices[nm] = nd.fixed_slices
            elif nd.quantizable and nd.op in (OpKind.INPUT, OpKind.WEIGHT, OpKind.REQUANTIZE):
                slices[nm] = s_init
        return slices


@dataclass
class NodeCheckResult:
    """Per-node type checking and verification record."""
    name: str
    op: OpKind
    bp_type: BitPlaneType
    accumulator_cert: Optional[AccumulatorCertificate] = None
    q32_cert: Optional[Q32Certificate] = None
    tau_star_lo: Optional[Fraction] = None
    tau_star_hi: Optional[Fraction] = None
    outward_sound: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op.value,
            "type": self.bp_type.to_dict(),
            "accumulator_cert": self.accumulator_cert.to_dict() if self.accumulator_cert else None,
            "q32_cert": self.q32_cert.to_dict() if self.q32_cert else None,
            "tau_star_lo": float(self.tau_star_lo) if self.tau_star_lo is not None else None,
            "tau_star_hi": float(self.tau_star_hi) if self.tau_star_hi is not None else None,
            "outward_sound": self.outward_sound,
        }


@dataclass
class SoundnessCertificate:
    """
    Machine-checkable soundness certificate for a compiled `BitPlane-Type` program.
    Certifies envelope-normalized error `||hat_Y - Y||_inf <= env_err * M_out`,
    exact representation invariants (`STORED` vs `ACCUM`), and zero-overflow
    accumulator / Q32 invariants.
    """
    program_name: str
    mode: PrecisionMode
    status: SynthesisStatus
    budget_env_exact: Fraction
    certified: bool
    end_to_end_env_err_exact: Optional[Fraction]
    end_to_end_env_err_outward: float
    end_to_end_abs_err_exact: Fraction
    end_to_end_abs_err_outward: float
    slice_assignment: Dict[str, int]
    node_results: Dict[str, NodeCheckResult]
    total_int4_slice_macs: int
    total_weight_bits: int
    max_accumulator_bits: int
    all_outward_ge_exact: bool
    all_rep_invariants_ok: bool
    all_accumulators_int64_safe: bool
    all_q32_certified: bool
    diagnostics: Tuple[str, ...]
    certificate_sha256: str

    @property
    def budget_rel_exact(self) -> Fraction:
        return self.budget_env_exact

    @property
    def end_to_end_rel_err_exact(self) -> Fraction:
        return self.end_to_end_env_err_exact if self.end_to_end_env_err_exact is not None else Fraction(10**18)

    @property
    def end_to_end_rel_err_outward(self) -> float:
        return self.end_to_end_env_err_outward

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_name": self.program_name,
            "mode": self.mode.value,
            "status": self.status.value,
            "budget_env_exact": str(self.budget_env_exact),
            "budget_env_f64": float(self.budget_env_exact),
            "certified": self.certified,
            "end_to_end_env_err_exact": str(self.end_to_end_env_err_exact) if self.end_to_end_env_err_exact is not None else "inf",
            "end_to_end_env_err_exact_f64": float(self.end_to_end_env_err_exact) if self.end_to_end_env_err_exact is not None else math.inf,
            "end_to_end_env_err_outward": self.end_to_end_env_err_outward,
            "end_to_end_abs_err_exact": str(self.end_to_end_abs_err_exact),
            "end_to_end_abs_err_exact_f64": float(self.end_to_end_abs_err_exact),
            "end_to_end_abs_err_outward": self.end_to_end_abs_err_outward,
            "slice_assignment": dict(self.slice_assignment),
            "total_int4_slice_macs": self.total_int4_slice_macs,
            "total_weight_bits": self.total_weight_bits,
            "max_accumulator_bits": self.max_accumulator_bits,
            "all_outward_ge_exact": self.all_outward_ge_exact,
            "all_rep_invariants_ok": self.all_rep_invariants_ok,
            "all_accumulators_int64_safe": self.all_accumulators_int64_safe,
            "all_q32_certified": self.all_q32_certified,
            "diagnostics": list(self.diagnostics),
            "certificate_sha256": self.certificate_sha256,
            "nodes": {k: v.to_dict() for k, v in self.node_results.items()},
        }


def _tensor_numel(shape: Tuple[int, ...]) -> int:
    prod = 1
    for d in shape:
        prod *= int(d)
    return prod


def compute_graph_cost(
    graph: TensorGraph,
    slice_assignment: Dict[str, int],
    metric: str = "macs",
) -> int:
    """
    Compute exact integer hardware cost of a slice assignment:
      - `macs`: total modeled native INT4 slice-MACs `sum_{matmul} M * N * K * S_X * S_W`
      - `bits`: total weight bit footprint `sum_{weight} 4 * S * numel`
      - `hybrid`: `macs + bits`
    """
    mac_cost = 0
    bit_cost = 0
    eff_slices: Dict[str, int] = {}

    for nm in graph.order:
        nd = graph.nodes[nm]
        if nd.op in (OpKind.INPUT, OpKind.WEIGHT, OpKind.REQUANTIZE):
            s = slice_assignment.get(nm, nd.fixed_slices or 1)
            eff_slices[nm] = s
            if nd.op == OpKind.WEIGHT:
                bit_cost += 4 * s * _tensor_numel(nd.shape)
        elif nd.op == OpKind.MATMUL:
            sx = eff_slices.get(nd.inputs[0], 1)
            sw = eff_slices.get(nd.inputs[1], 1)
            k = nd.k_dim if nd.k_dim is not None else nd.shape[-1]
            n_out = nd.out_dim if nd.out_dim is not None else nd.shape[-1]
            mac_cost += nd.batch_m * n_out * k * sx * sw
            eff_slices[nm] = min(4, max(sx, sw))
        else:
            parent_s = [eff_slices.get(inp, 1) for inp in nd.inputs]
            eff_slices[nm] = max(parent_s) if parent_s else 1

    if metric == "macs":
        return mac_cost if mac_cost > 0 else bit_cost
    if metric == "bits":
        return bit_cost
    return mac_cost + bit_cost


def _env_err_pair(
    abs_ex: Fraction,
    mag_ex: Fraction,
    abs_out: float,
    mag_dn: float,
) -> Tuple[Optional[Fraction], float]:
    """
    Compute exact and outward-upward envelope-normalized error `Delta / M`,
    safely guarding `M == 0` (0 if `Delta == 0`, else `+inf`) and using the
    downward-rounded denominator `mag_dn` to prevent antitone-division inversion!
    """
    if mag_ex == 0:
        if abs_ex == 0 and abs_out == 0.0:
            return Fraction(0), 0.0
        return None, math.inf
    env_ex = abs_ex / mag_ex
    if abs_out == 0.0:
        env_out = 0.0
    elif mag_dn > 0.0:
        env_out = f64_div_up(abs_out, mag_dn)
    else:
        env_out = math.inf
    return env_ex, env_out


def check_graph(
    graph: TensorGraph,
    slice_assignment: Dict[str, int],
    budget_rel: Fraction,
    mode: PrecisionMode = PrecisionMode.WORST_CASE,
    require_int64_accum: bool = True,
    verify_exact_fraction: bool = True,
    status_override: Optional[SynthesisStatus] = None,
    relax_finer_dyadic_coarsening: bool = False,
) -> SoundnessCertificate:
    """
    Statically type-check a `TensorGraph` under a candidate `slice_assignment`.

    Enforces:
      1. Representation state discipline (`MATMUL` requires `STORED` inputs;
         produces `ACCUM`, which requires `REQUANTIZE` before feeding another `MATMUL`).
      2. Scale-domain & normal-range guards (`FP32_UP`, `E8M0_POW2`, `EXACT_DYADIC`).
      3. Pure directed binary64 outward propagation (tracking both `mag_up` AND
         `mag_dn` to prevent antitone-division inversion) cross-checked against
         exact rational (`Fraction`) replay at EVERY node.
      4. Exact signed accumulator widths, scale-aligned addition widths, and
         multi-slice order-invariant Q32 `int64` checks.
    """
    if not isinstance(budget_rel, Fraction):
        budget_rel = Fraction(str(budget_rel))
    if mode == PrecisionMode.EXACT:
        budget_rel = Fraction(0)

    node_results: Dict[str, NodeCheckResult] = {}
    diagnostics: List[str] = []
    all_outward_ge_exact = True
    all_rep_ok = True
    all_int64_safe = True
    all_q32_ok = True
    max_acc_bits = 0
    total_macs = 0
    total_weight_bits = 0

    for nm in graph.order:
        nd = graph.nodes[nm]
        acc_cert: Optional[AccumulatorCertificate] = None
        q32_cert: Optional[Q32Certificate] = None
        t_lo: Optional[Fraction] = None
        t_hi: Optional[Fraction] = None

        if nd.op in (OpKind.INPUT, OpKind.WEIGHT):
            s = slice_assignment.get(nm, nd.fixed_slices or 1)
            if not (1 <= s <= 4):
                raise ValueError(f"Invalid slice count S={s} for node {nm}")
            disc = nd.scale_disc if nd.quantizable else ScaleDiscipline.EXACT_DYADIC
            sc_err = check_scale_domain_valid(nd.mag_bound, s, nd.encoding, disc, nd.exp_range, nd.exact_values)
            if sc_err is not None:
                all_rep_ok = False
                diagnostics.append(f"Node {nm}: {sc_err}")

            u_ex = single_operand_error_bound_exact(s, nd.encoding, disc)
            u_out = single_operand_error_bound_outward(s, nd.encoding, disc)
            mag_ex = nd.mag_bound
            mag_up = frac_to_f64_up(mag_ex)
            mag_dn = frac_to_f64_dn(mag_ex)
            abs_ex = u_ex * mag_ex
            abs_out = f64_mul_up(u_out, mag_up)
            env_ex, env_out = _env_err_pair(abs_ex, mag_ex, abs_out, mag_dn)
            acc_b = 4 * s
            if disc == ScaleDiscipline.E8M0_POW2:
                # E8M0 concrete scale is 2^e_sel directly with e_sel = ceil(log2(M / Q_sym)) in [e_min, e_max]
                if nd.mag_bound > 0:
                    e_sel = _frac_ceil_log2(nd.mag_bound / symmetric_grid_max(s, nd.encoding))
                    lsb_e = e_sel
                    lsb_e_max = e_sel
                else:
                    lsb_e = nd.exp_range.e_min
                    lsb_e_max = nd.exp_range.e_min
            else:
                lsb_e = nd.exp_range.lsb_exponent(s)
                lsb_e_max = nd.exp_range.lsb_exponent_max(s)
            is_dyadic = disc in (ScaleDiscipline.EXACT_DYADIC, ScaleDiscipline.E8M0_POW2, ScaleDiscipline.E5M3_DYADIC)
            m_bits = 0 if (not is_dyadic or disc == ScaleDiscipline.E8M0_POW2) else nd.exp_range.mantissa_bits
            if nd.op == OpKind.WEIGHT:
                total_weight_bits += 4 * s * _tensor_numel(nd.shape)

            bp = BitPlaneType(
                shape=nd.shape,
                rep_state=RepState.STORED,
                slices=s,
                encoding=nd.encoding,
                scale_disc=disc,
                exp_range=nd.exp_range,
                lsb_exp=lsb_e,
                lsb_exp_max=lsb_e_max,
                is_dyadic_grid=is_dyadic,
                mag_bound_exact=mag_ex,
                mag_bound_up=mag_up,
                mag_bound_dn=mag_dn,
                abs_err_exact=abs_ex,
                abs_err_outward=abs_out,
                env_err_exact=env_ex,
                env_err_outward=env_out,
                acc_bits=acc_b,
                mantissa_bits=m_bits,
                row_l1_bound_exact=nd.row_l1_bound,
            )

        elif nd.op == OpKind.MATMUL:
            if len(nd.inputs) != 2:
                raise ValueError(f"MATMUL {nm} requires 2 inputs, got {nd.inputs}")
            tx = node_results[nd.inputs[0]].bp_type
            tw = node_results[nd.inputs[1]].bp_type
            # Representation state invariant: MATMUL requires STORED S-slice inputs!
            if tx.rep_state != RepState.STORED or tx.slices is None:
                all_rep_ok = False
                diagnostics.append(
                    f"MATMUL {nm}: input '{nd.inputs[0]}' is in {tx.rep_state.value} state; "
                    f"explicit REQUANTIZE to STORED(S) is required before contraction"
                )
            if tw.rep_state != RepState.STORED or tw.slices is None:
                all_rep_ok = False
                diagnostics.append(
                    f"MATMUL {nm}: input '{nd.inputs[1]}' is in {tw.rep_state.value} state; "
                    f"explicit REQUANTIZE to STORED(S) is required before contraction"
                )
            sx = tx.slices if tx.slices is not None else 4
            sw = tw.slices if tw.slices is not None else 4
            k = nd.k_dim if nd.k_dim is not None else tx.shape[-1]
            n_out = nd.out_dim if nd.out_dim is not None else nd.shape[-1]
            total_macs += nd.batch_m * n_out * k * sx * sw

            fk = Fraction(k)
            l1_x_ex = min(tx.row_l1_bound_exact, fk * tx.mag_bound_exact) if tx.row_l1_bound_exact is not None else (fk * tx.mag_bound_exact)
            l1_w_ex = min(tw.row_l1_bound_exact, fk * tw.mag_bound_exact) if tw.row_l1_bound_exact is not None else (fk * tw.mag_bound_exact)
            mag_ex = min(l1_w_ex * tx.mag_bound_exact, l1_x_ex * tw.mag_bound_exact)
            abs_ex = (
                l1_w_ex * tx.abs_err_exact
                + l1_x_ex * tw.abs_err_exact
                + fk * tx.abs_err_exact * tw.abs_err_exact
            )

            # Pure directed binary64 propagation (both mag_up and mag_dn!)
            k_f = float(k)
            l1x_up = min(frac_to_f64_up(tx.row_l1_bound_exact), f64_mul_up(k_f, tx.mag_bound_up)) if tx.row_l1_bound_exact is not None else f64_mul_up(k_f, tx.mag_bound_up)
            l1w_up = min(frac_to_f64_up(tw.row_l1_bound_exact), f64_mul_up(k_f, tw.mag_bound_up)) if tw.row_l1_bound_exact is not None else f64_mul_up(k_f, tw.mag_bound_up)
            l1x_dn = min(frac_to_f64_dn(tx.row_l1_bound_exact), f64_mul_dn(k_f, tx.mag_bound_dn)) if tx.row_l1_bound_exact is not None else f64_mul_dn(k_f, tx.mag_bound_dn)
            l1w_dn = min(frac_to_f64_dn(tw.row_l1_bound_exact), f64_mul_dn(k_f, tw.mag_bound_dn)) if tw.row_l1_bound_exact is not None else f64_mul_dn(k_f, tw.mag_bound_dn)
            mag_up = min(f64_mul_up(l1w_up, tx.mag_bound_up), f64_mul_up(l1x_up, tw.mag_bound_up))
            mag_dn = min(f64_mul_dn(l1w_dn, tx.mag_bound_dn), f64_mul_dn(l1x_dn, tw.mag_bound_dn))

            t1 = f64_mul_up(l1w_up, tx.abs_err_outward)
            t2 = f64_mul_up(l1x_up, tw.abs_err_outward)
            t3 = f64_mul_up(k_f, f64_mul_up(tx.abs_err_outward, tw.abs_err_outward))
            abs_out = f64_add_up(f64_add_up(t1, t2), t3)
            env_ex, env_out = _env_err_pair(abs_ex, mag_ex, abs_out, mag_dn)

            acc_cert = certify_accumulator_width(k_dim=k, slices_x=sx, slices_w=sw, encoding=nd.encoding)
            max_acc_bits = max(max_acc_bits, acc_cert.suff_width_nibble_order)
            if require_int64_accum and not (
                acc_cert.fits_int64_monolithic
                and acc_cert.fits_int64_nibble_order
                and acc_cert.fits_int64_diagonal
            ):
                all_int64_safe = False
                diagnostics.append(
                    f"MATMUL {nm}: accumulator requires {acc_cert.suff_width_nibble_order} bits (> 64)"
                )

            raw_acc_b = acc_cert.suff_width_nibble_order
            exported_acc_b = raw_acc_b
            if nd.q32_groups is not None:
                n_grp = max(1, int(nd.q32_groups))
                g_size = (k + n_grp - 1) // n_grp
                grp_specs = [
                    Q32GroupSpec(
                        group_size=min(g_size, k - i * g_size),
                        exp_x=tx.exp_range,
                        exp_w=tw.exp_range,
                        slices_x=sx,
                        slices_w=sw,
                        encoding=nd.encoding,
                    )
                    for i in range(n_grp)
                    if k - i * g_size > 0
                ]
                q32_cert = certify_q32_int64(grp_specs, delta=nd.q32_delta)
                exported_acc_b = q32_cert.q32_payload_bits
                if not q32_cert.certified:
                    all_q32_ok = False
                    diagnostics.extend(f"MATMUL {nm} Q32: {d}" for d in q32_cert.diagnostics)
                if require_int64_accum and exported_acc_b > 64:
                    all_int64_safe = False
                    diagnostics.append(f"MATMUL {nm} Q32: exported payload width {exported_acc_b} > 64")

            max_acc_bits = max(max_acc_bits, exported_acc_b)
            t_lo, t_hi = tau_star_interval(k, act_levels=nd.act_levels_tau)
            out_exp = ExponentRange(
                e_min=tx.exp_range.e_min + tw.exp_range.e_min,
                e_max=tx.exp_range.e_max + tw.exp_range.e_max + int_floor_log2(max(k, 1)) + 1,
                m_max=15,
            )
            mm_dyadic = (tx.is_dyadic_grid and tw.is_dyadic_grid) or (nd.q32_groups is not None)
            mm_lsb_min = (-(32 - nd.q32_delta)) if nd.q32_groups is not None else (tx.lsb_exp + tw.lsb_exp)
            mm_lsb_max = mm_lsb_min if nd.q32_groups is not None else ((tx.lsb_exp_max if tx.lsb_exp_max is not None else tx.lsb_exp) + (tw.lsb_exp_max if tw.lsb_exp_max is not None else tw.lsb_exp))
            bp = BitPlaneType(
                shape=nd.shape,
                rep_state=RepState.ACCUM,
                slices=None,
                encoding=nd.encoding,
                scale_disc=ScaleDiscipline.EXACT_DYADIC if mm_dyadic else ScaleDiscipline.TIGHT_REAL,
                exp_range=out_exp,
                lsb_exp=mm_lsb_min,
                lsb_exp_max=mm_lsb_max,
                is_dyadic_grid=mm_dyadic,
                mag_bound_exact=mag_ex,
                mag_bound_up=mag_up,
                mag_bound_dn=mag_dn,
                abs_err_exact=abs_ex,
                abs_err_outward=abs_out,
                env_err_exact=env_ex,
                env_err_outward=env_out,
                acc_bits=exported_acc_b,
                raw_acc_bits=raw_acc_b,
                mantissa_bits=0 if nd.q32_groups is not None else (tx.mantissa_bits + tw.mantissa_bits),
            )

        elif nd.op == OpKind.ADD:
            if len(nd.inputs) != 2:
                raise ValueError(f"ADD {nm} requires 2 inputs")
            ta = node_results[nd.inputs[0]].bp_type
            tb = node_results[nd.inputs[1]].bp_type
            mag_ex = ta.mag_bound_exact + tb.mag_bound_exact
            mag_up = f64_add_up(ta.mag_bound_up, tb.mag_bound_up)
            mag_dn = f64_add_dn(ta.mag_bound_dn, tb.mag_bound_dn)

            # Exact dyadic shift alignment vs. explicit dyadic grid conversion for non-dyadic scales:
            # - If both inputs lie on dyadic grids (EXACT_DYADIC, E8M0_POW2, E5M3_DYADIC, or dyadic ACCUM),
            #   align to common_lsb = min(ta.lsb_exp, tb.lsb_exp) with ZERO conversion error, charging
            #   full interval shift (lsb_exp_max - common_lsb) + mantissa_bits across all realizations!
            # - If an input has a non-dyadic scale (TIGHT_REAL or FP32_UP), convert it onto the target
            #   dyadic grid 2^common_lsb, charging exact conversion error Delta_align = 2^(common_lsb - 1)!
            if ta.is_dyadic_grid and tb.is_dyadic_grid and nd.align_frac_bits is None:
                common_lsb = min(ta.lsb_exp, tb.lsb_exp)
                align_err_ex = Fraction(0)
                align_err_out = 0.0
                ta_max_lsb = ta.lsb_exp_max if ta.lsb_exp_max is not None else ta.lsb_exp
                tb_max_lsb = tb.lsb_exp_max if tb.lsb_exp_max is not None else tb.lsb_exp
                wa_aligned = ta.acc_bits + ta.mantissa_bits + (ta_max_lsb - common_lsb)
                wb_aligned = tb.acc_bits + tb.mantissa_bits + (tb_max_lsb - common_lsb)
            else:
                q_fb = int(nd.align_frac_bits) if nd.align_frac_bits is not None else 20
                common_lsb = -q_fb if nd.align_frac_bits is not None else min(ta.lsb_exp, tb.lsb_exp, -q_fb)
                half_lsb_ex = Fraction(1 << (common_lsb - 1)) if (common_lsb - 1) >= 0 else Fraction(1, 1 << (1 - common_lsb))
                half_lsb_out = frac_to_f64_up(half_lsb_ex)
                n_nondyadic = (0 if ta.is_dyadic_grid else 1) + (0 if tb.is_dyadic_grid else 1)
                if (nd.align_frac_bits is not None) and (not relax_finer_dyadic_coarsening):
                    # Explicit coarsening onto -q_fb also charges rounding if an input is finer than common_lsb
                    if ta.is_dyadic_grid and ta.lsb_exp < common_lsb:
                        n_nondyadic += 1
                    if tb.is_dyadic_grid and tb.lsb_exp < common_lsb:
                        n_nondyadic += 1
                align_err_ex = n_nondyadic * half_lsb_ex
                align_err_out = 0.0
                for _ in range(n_nondyadic):
                    align_err_out = f64_add_up(align_err_out, half_lsb_out)
                scale_inv = Fraction(1 << (-common_lsb)) if common_lsb <= 0 else Fraction(1, 1 << common_lsb)
                if ta.is_dyadic_grid and ta.lsb_exp >= common_lsb:
                    ta_max_lsb = ta.lsb_exp_max if ta.lsb_exp_max is not None else ta.lsb_exp
                    wa_aligned = ta.acc_bits + ta.mantissa_bits + (ta_max_lsb - common_lsb)
                else:
                    wa_aligned = min_signed_twos_complement_bits(max(1, _frac_ceil_int((ta.mag_bound_exact + ta.abs_err_exact) * scale_inv)))
                if tb.is_dyadic_grid and tb.lsb_exp >= common_lsb:
                    tb_max_lsb = tb.lsb_exp_max if tb.lsb_exp_max is not None else tb.lsb_exp
                    wb_aligned = tb.acc_bits + tb.mantissa_bits + (tb_max_lsb - common_lsb)
                else:
                    wb_aligned = min_signed_twos_complement_bits(max(1, _frac_ceil_int((tb.mag_bound_exact + tb.abs_err_exact) * scale_inv)))

            abs_ex = ta.abs_err_exact + tb.abs_err_exact + align_err_ex
            abs_out = f64_add_up(f64_add_up(ta.abs_err_outward, tb.abs_err_outward), align_err_out)
            env_ex, env_out = _env_err_pair(abs_ex, mag_ex, abs_out, mag_dn)

            acc_b = max(wa_aligned, wb_aligned) + 1
            max_acc_bits = max(max_acc_bits, acc_b)
            if require_int64_accum and acc_b > 64:
                all_int64_safe = False
                diagnostics.append(
                    f"ADD {nm}: scale-aligned accumulator requires {acc_b} bits (> 64; "
                    f"common_lsb={common_lsb}, wa={wa_aligned}, wb={wb_aligned})"
                )

            bp = BitPlaneType(
                shape=nd.shape,
                rep_state=RepState.ACCUM,
                slices=None,
                encoding=nd.encoding,
                scale_disc=ScaleDiscipline.EXACT_DYADIC,
                exp_range=ExponentRange(
                    e_min=common_lsb,
                    e_max=common_lsb,
                    m_max=1,
                    fixed_power_of_two=True,
                ),
                lsb_exp=common_lsb,
                lsb_exp_max=common_lsb,
                is_dyadic_grid=True,
                mag_bound_exact=mag_ex,
                mag_bound_up=mag_up,
                mag_bound_dn=mag_dn,
                abs_err_exact=abs_ex,
                abs_err_outward=abs_out,
                env_err_exact=env_ex,
                env_err_outward=env_out,
                acc_bits=acc_b,
                mantissa_bits=0,
            )

        elif nd.op == OpKind.SCALE:
            if len(nd.inputs) != 1:
                raise ValueError(f"SCALE {nm} requires 1 input")
            ta = node_results[nd.inputs[0]].bp_type
            alpha = abs(nd.scale_factor)
            if alpha == 0:
                bp = BitPlaneType(
                    shape=nd.shape,
                    rep_state=RepState.ACCUM,
                    slices=None,
                    encoding=ta.encoding,
                    scale_disc=ScaleDiscipline.EXACT_DYADIC,
                    exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True),
                    lsb_exp=0,
                    lsb_exp_max=0,
                    is_dyadic_grid=True,
                    mag_bound_exact=Fraction(0),
                    mag_bound_up=0.0,
                    mag_bound_dn=0.0,
                    abs_err_exact=Fraction(0),
                    abs_err_outward=0.0,
                    env_err_exact=Fraction(0),
                    env_err_outward=0.0,
                    acc_bits=2,
                    mantissa_bits=0,
                )
            else:
                mag_ex = alpha * ta.mag_bound_exact
                mag_up = f64_mul_up(frac_to_f64_up(alpha), ta.mag_bound_up)
                mag_dn = f64_mul_dn(frac_to_f64_dn(alpha), ta.mag_bound_dn)
                abs_ex = alpha * ta.abs_err_exact
                abs_out = f64_mul_up(frac_to_f64_up(alpha), ta.abs_err_outward)
                env_ex, env_out = _env_err_pair(abs_ex, mag_ex, abs_out, mag_dn)

                # Canonical factorization of exact Fraction alpha = sign * c_odd * 2^k_canon (when dyadic):
                # - Dyadic (denominator is a power of 2): unique odd integer c_odd >= 1, shift k_canon,
                #   payload multiplied by c_odd (width += ceil(log2 c_odd) + I[alpha < 0]), scale shifted by 2^k_canon.
                # - Non-dyadic (denominator has an odd factor > 1, e.g., -1/3): payload is negated iff alpha < 0
                #   (width += I[alpha < 0]), positive scale becomes |alpha| * s > 0, is_dyadic_grid = False.
                neg_bit = 1 if nd.scale_factor < 0 else 0
                p_num, q_den = alpha.numerator, alpha.denominator
                is_dyadic_alpha = (q_den & (q_den - 1)) == 0
                if is_dyadic_alpha:
                    tz_p = (p_num & -p_num).bit_length() - 1
                    c_odd = p_num >> tz_p
                    k_canon = tz_p - (q_den.bit_length() - 1)
                    c_bits = (c_odd - 1).bit_length() if c_odd > 1 else 0
                else:
                    k_canon = 0
                    c_bits = 0
                acc_b = ta.acc_bits + c_bits + neg_bit
                max_acc_bits = max(max_acc_bits, acc_b)
                if require_int64_accum and acc_b > 64:
                    all_int64_safe = False
                    diagnostics.append(f"SCALE {nm}: scaled accumulator requires {acc_b} bits (> 64)")

                ta_max_lsb = ta.lsb_exp_max if ta.lsb_exp_max is not None else ta.lsb_exp
                bp = BitPlaneType(
                    shape=nd.shape,
                    rep_state=RepState.ACCUM,
                    slices=None,
                    encoding=ta.encoding,
                    scale_disc=ta.scale_disc if is_dyadic_alpha else ScaleDiscipline.TIGHT_REAL,
                    exp_range=ExponentRange(
                        e_min=ta.exp_range.e_min + k_canon,
                        e_max=ta.exp_range.e_max + k_canon,
                        m_max=ta.exp_range.m_max,
                        fixed_power_of_two=ta.exp_range.fixed_power_of_two,
                    ),
                    lsb_exp=ta.lsb_exp + k_canon,
                    lsb_exp_max=ta_max_lsb + k_canon,
                    is_dyadic_grid=(ta.is_dyadic_grid and is_dyadic_alpha),
                    mag_bound_exact=mag_ex,
                    mag_bound_up=mag_up,
                    mag_bound_dn=mag_dn,
                    abs_err_exact=abs_ex,
                    abs_err_outward=abs_out,
                    env_err_exact=env_ex,
                    env_err_outward=env_out,
                    acc_bits=acc_b,
                    mantissa_bits=ta.mantissa_bits,
                )

        elif nd.op == OpKind.ACTIVATION:
            if len(nd.inputs) != 1:
                raise ValueError(f"ACTIVATION {nm} requires 1 input")
            ta = node_results[nd.inputs[0]].bp_type
            kind = nd.activation_kind.lower()
            if kind not in ACTIVATION_LIPSCHITZ_EXACT:
                raise ValueError(f"Unknown activation kind: {kind}")
            lip = ACTIVATION_LIPSCHITZ_EXACT[kind]
            impl_err = (
                nd.activation_impl_err
                if nd.activation_impl_err is not None
                else DEFAULT_ACTIVATION_IMPL_ERR[kind]
            )
            if impl_err < 0:
                raise ValueError(f"ACTIVATION {nm}: impl_err must be >= 0")

            if kind == "softmax":
                mag_ex = Fraction(1, 1)
                mag_up, mag_dn = 1.0, 1.0
                row_l1_out: Optional[Fraction] = Fraction(1, 1)
            elif kind in ("sigmoid", "tanh"):
                mag_ex = Fraction(1, 1)
                mag_up, mag_dn = 1.0, 1.0
                row_l1_out = None
            else:
                # For ReLU, identity, SiLU, and GELU: |phi(x)| <= |x| holds for all x in R!
                mag_ex = ta.mag_bound_exact
                mag_up = ta.mag_bound_up
                mag_dn = ta.mag_bound_dn
                row_l1_out = None

            abs_ex = lip * ta.abs_err_exact + impl_err
            abs_out = f64_add_up(f64_mul_up(frac_to_f64_up(lip), ta.abs_err_outward), frac_to_f64_up(impl_err))
            env_ex, env_out = _env_err_pair(abs_ex, mag_ex, abs_out, mag_dn)

            # Transcendental activations refine output binary point to exact Q{fb} fixed-point grid
            # using exact Fraction ceiling (zero float rounding in peak_int!)
            if kind in ("relu", "identity"):
                out_lsb = ta.lsb_exp
                out_lsb_max = ta.lsb_exp_max if ta.lsb_exp_max is not None else ta.lsb_exp
                out_acc_b = ta.acc_bits
                out_m_bits = ta.mantissa_bits
                out_dyadic = ta.is_dyadic_grid
            else:
                fb = int(nd.activation_out_frac_bits)
                out_lsb = -fb
                out_lsb_max = -fb
                peak_int = _frac_ceil_int((mag_ex + abs_ex) * (1 << fb))
                out_acc_b = min_signed_twos_complement_bits(max(1, peak_int))
                out_m_bits = 0
                out_dyadic = True
                max_acc_bits = max(max_acc_bits, out_acc_b)
                if require_int64_accum and out_acc_b > 64:
                    all_int64_safe = False
                    diagnostics.append(f"ACTIVATION {nm}: Q{fb} output requires {out_acc_b} bits (> 64)")

            bp = BitPlaneType(
                shape=nd.shape,
                rep_state=RepState.ACCUM,
                slices=None,
                encoding=ta.encoding,
                scale_disc=ScaleDiscipline.EXACT_DYADIC if out_dyadic else ta.scale_disc,
                exp_range=ExponentRange(out_lsb, out_lsb_max, m_max=1, fixed_power_of_two=True) if kind not in ("relu", "identity") else ta.exp_range,
                lsb_exp=out_lsb,
                lsb_exp_max=out_lsb_max,
                is_dyadic_grid=out_dyadic,
                mag_bound_exact=mag_ex,
                mag_bound_up=mag_up,
                mag_bound_dn=mag_dn,
                abs_err_exact=abs_ex,
                abs_err_outward=abs_out,
                env_err_exact=env_ex,
                env_err_outward=env_out,
                acc_bits=out_acc_b,
                mantissa_bits=out_m_bits,
                row_l1_bound_exact=row_l1_out,
            )

        elif nd.op == OpKind.MOE_COMBINE:
            if len(nd.inputs) != len(nd.moe_weights) or not nd.inputs:
                raise ValueError(f"MOE_COMBINE {nm} inputs/weights mismatch")
            w_errs = nd.moe_weight_errs if nd.moe_weight_errs else tuple(Fraction(0) for _ in nd.inputs)
            mag_ex = Fraction(0)
            mag_up = 0.0
            mag_dn = 0.0
            abs_ex = Fraction(0)
            abs_out = 0.0
            child_types = [node_results[inp_nm].bp_type for inp_nm in nd.inputs]
            # Derive executed dyadic gate grid hat_b_g from BOTH reference gates g_e AND
            # perturbations delta_{g_e} (so e.g. g=(1/2,1/2) perturbed by delta=1/4 gets hat_b_g=2!).
            # If any gate is non-dyadic and moe_gate_frac_bits==0, default to Q8 (hat_b_g=8) and
            # add its quantization error |hat_g - g| to effective delta_g!
            inferred_bg = int(nd.moe_gate_frac_bits)
            has_nondyadic_gate = False
            for gw, dg in zip(nd.moe_weights, w_errs):
                for frac_val in (gw, dg):
                    d = frac_val.denominator
                    if d > 1:
                        if (d & (d - 1)) == 0:
                            inferred_bg = max(inferred_bg, d.bit_length() - 1)
                        else:
                            has_nondyadic_gate = True
            if has_nondyadic_gate and inferred_bg == 0:
                inferred_bg = 8
            all_children_dyadic = all(t.is_dyadic_grid for t in child_types)
            if all_children_dyadic and nd.align_frac_bits is None:
                common_in_lsb = min(t.lsb_exp for t in child_types)
            else:
                q_fb = int(nd.align_frac_bits) if nd.align_frac_bits is not None else 20
                common_in_lsb = -q_fb if nd.align_frac_bits is not None else min(min(t.lsb_exp for t in child_types), -q_fb)
            out_lsb = common_in_lsb - inferred_bg
            half_in_lsb_ex = Fraction(1 << (common_in_lsb - 1)) if (common_in_lsb - 1) >= 0 else Fraction(1, 1 << (1 - common_in_lsb))
            half_in_lsb_out = frac_to_f64_up(half_in_lsb_ex)
            scale_in_inv = Fraction(1 << (-common_in_lsb)) if common_in_lsb <= 0 else Fraction(1, 1 << common_in_lsb)
            max_aligned_ab = 0

            for te, gw, dg in zip(child_types, nd.moe_weights, w_errs):
                g_abs = abs(gw)
                # If reference gate is non-dyadic, include its nearest-dyadic rounding distance on 2^-inferred_bg
                gate_q_err = Fraction(0)
                if (gw.denominator & (gw.denominator - 1)) != 0 or (gw.denominator > (1 << inferred_bg)):
                    scaled_g = gw * (1 << inferred_bg)
                    nearest_int = int(round(float(scaled_g)))
                    # Verify exact nearest integer in Fraction arithmetic
                    while abs(scaled_g - (nearest_int + 1)) < abs(scaled_g - nearest_int):
                        nearest_int += 1
                    while abs(scaled_g - (nearest_int - 1)) < abs(scaled_g - nearest_int):
                        nearest_int -= 1
                    gate_q_err = abs(gw - Fraction(nearest_int, 1 << inferred_bg))
                dg_eff = abs(dg) + gate_q_err
                mag_ex += g_abs * te.mag_bound_exact
                mag_up = f64_add_up(mag_up, f64_mul_up(frac_to_f64_up(g_abs), te.mag_bound_up))
                mag_dn = f64_add_dn(mag_dn, f64_mul_dn(frac_to_f64_dn(g_abs), te.mag_bound_dn))

                # Include non-dyadic expert output alignment error when converting onto common_in_lsb
                if relax_finer_dyadic_coarsening:
                    needs_align_err = not te.is_dyadic_grid
                else:
                    needs_align_err = (not te.is_dyadic_grid) or (te.lsb_exp < common_in_lsb)
                child_align_ex = half_in_lsb_ex if needs_align_err else Fraction(0)
                child_align_out = 0.0 if child_align_ex == 0 else half_in_lsb_out
                eff_te_err_ex = te.abs_err_exact + child_align_ex
                eff_te_err_out = f64_add_up(te.abs_err_outward, child_align_out)

                abs_ex += g_abs * eff_te_err_ex + dg_eff * te.mag_bound_exact + dg_eff * eff_te_err_ex
                term_out = f64_add_up(
                    f64_add_up(
                        f64_mul_up(frac_to_f64_up(g_abs), eff_te_err_out),
                        f64_mul_up(frac_to_f64_up(dg_eff), te.mag_bound_up),
                    ),
                    f64_mul_up(frac_to_f64_up(dg_eff), eff_te_err_out),
                )
                abs_out = f64_add_up(abs_out, term_out)

                # Executed perturbed gate peak |hat_g_e| <= |g_e| + dg_eff on 2^-inferred_bg grid
                gate_peak_int = _frac_ceil_int((g_abs + dg_eff) * (1 << inferred_bg))
                gate_int_bits = (gate_peak_int - 1).bit_length() if gate_peak_int > 1 else 0
                gate_neg_bit = 1 if (gw - dg_eff) < 0 else 0
                if te.is_dyadic_grid and te.lsb_exp >= common_in_lsb:
                    te_max_lsb = te.lsb_exp_max if te.lsb_exp_max is not None else te.lsb_exp
                    in_bits = te.acc_bits + te.mantissa_bits + (te_max_lsb - common_in_lsb)
                else:
                    in_bits = min_signed_twos_complement_bits(max(1, _frac_ceil_int((te.mag_bound_exact + te.abs_err_exact) * scale_in_inv)))
                branch_bits = in_bits + gate_int_bits + gate_neg_bit
                max_aligned_ab = max(max_aligned_ab, branch_bits)

            env_ex, env_out = _env_err_pair(abs_ex, mag_ex, abs_out, mag_dn)
            acc_b = max_aligned_ab + int_floor_log2(max(len(nd.inputs), 1)) + 1
            max_acc_bits = max(max_acc_bits, acc_b)
            if require_int64_accum and acc_b > 64:
                all_int64_safe = False
                diagnostics.append(f"MOE_COMBINE {nm}: aligned accumulator requires {acc_b} bits (> 64)")

            bp = BitPlaneType(
                shape=nd.shape,
                rep_state=RepState.ACCUM,
                slices=None,
                encoding=nd.encoding,
                scale_disc=ScaleDiscipline.EXACT_DYADIC,
                exp_range=ExponentRange(out_lsb, out_lsb, m_max=1, fixed_power_of_two=True),
                lsb_exp=out_lsb,
                lsb_exp_max=out_lsb,
                is_dyadic_grid=True,
                mag_bound_exact=mag_ex,
                mag_bound_up=mag_up,
                mag_bound_dn=mag_dn,
                abs_err_exact=abs_ex,
                abs_err_outward=abs_out,
                env_err_exact=env_ex,
                env_err_outward=env_out,
                acc_bits=acc_b,
                mantissa_bits=0,
            )

        elif nd.op == OpKind.REQUANTIZE:
            if len(nd.inputs) != 1:
                raise ValueError(f"REQUANTIZE {nm} requires 1 input")
            ta = node_results[nd.inputs[0]].bp_type
            s_new = slice_assignment.get(nm, nd.fixed_slices or 1)
            enlarged_mag = ta.mag_bound_exact + ta.abs_err_exact
            if nd.scale_disc == ScaleDiscipline.EXACT_DYADIC:
                # Reachable decoded grid inclusion (`RequantDomOK`):
                # EVERY reachable decoded value of `ta` must be representable in target EXACT
                # with a SINGLE shared scale `(m', e')`. Without inspecting concrete element GCDs
                # (e.g. a 2-slice block `(1, 9)` whose gcd forces `m' = 1`, overflowing 1-slice TC!),
                # sound static inclusion requires `dyad_X`, `e_{X,lo} >= e'_lsb`, and `m' = 1`
                # payload coverage `M + Delta <= Q_sym(S', R') * 2^(e'_lsb)`!
                tgt_lsb = nd.exp_range.lsb_exponent(s_new)
                tgt_step = Fraction(1 << tgt_lsb) if tgt_lsb >= 0 else Fraction(1, 1 << (-tgt_lsb))
                q_sym_new = symmetric_grid_max(s_new, nd.encoding)
                if (
                    (not ta.is_dyadic_grid)
                    or (ta.lsb_exp < tgt_lsb)
                    or (ta.mantissa_bits > 0 and nd.exp_range.fixed_power_of_two)
                    or (enlarged_mag > q_sym_new * tgt_step)
                ):
                    sc_err: Optional[str] = (
                        f"EXACT_DYADIC dynamic requantization failed: input decoded grid "
                        f"(dyadic={ta.is_dyadic_grid}, lsb={ta.lsb_exp}, b_m={ta.mantissa_bits}, M+Delta={float(enlarged_mag):.4e}) "
                        f"fails RequantDomOK for target EXACT grid (lsb={tgt_lsb}, Q_sym*step={float(q_sym_new * tgt_step):.4e}, S={s_new})"
                    )
                else:
                    sc_err = None
            else:
                sc_err = check_scale_domain_valid(enlarged_mag, s_new, nd.encoding, nd.scale_disc, nd.exp_range)
            if sc_err is not None:
                all_rep_ok = False
                diagnostics.append(f"REQUANTIZE {nm}: {sc_err}")

            u_rq_ex = single_operand_error_bound_exact(s_new, nd.encoding, nd.scale_disc)
            u_rq_out = single_operand_error_bound_outward(s_new, nd.encoding, nd.scale_disc)
            mag_ex = ta.mag_bound_exact
            mag_up = ta.mag_bound_up
            mag_dn = ta.mag_bound_dn
            abs_ex = ta.abs_err_exact + u_rq_ex * enlarged_mag
            mx_in_up = f64_add_up(ta.mag_bound_up, ta.abs_err_outward)
            abs_out = f64_add_up(ta.abs_err_outward, f64_mul_up(u_rq_out, mx_in_up))
            env_ex, env_out = _env_err_pair(abs_ex, mag_ex, abs_out, mag_dn)
            rq_dyadic = nd.scale_disc in (ScaleDiscipline.EXACT_DYADIC, ScaleDiscipline.E8M0_POW2, ScaleDiscipline.E5M3_DYADIC)
            if nd.scale_disc == ScaleDiscipline.E8M0_POW2:
                if enlarged_mag > 0:
                    e_sel_rq = _frac_ceil_log2(enlarged_mag / symmetric_grid_max(s_new, nd.encoding))
                    rq_lsb = e_sel_rq
                    rq_lsb_max = e_sel_rq
                else:
                    rq_lsb = nd.exp_range.e_min
                    rq_lsb_max = nd.exp_range.e_min
            else:
                rq_lsb = nd.exp_range.lsb_exponent(s_new)
                rq_lsb_max = nd.exp_range.lsb_exponent_max(s_new)

            bp = BitPlaneType(
                shape=nd.shape,
                rep_state=RepState.STORED,
                slices=s_new,
                encoding=nd.encoding,
                scale_disc=nd.scale_disc,
                exp_range=nd.exp_range,
                lsb_exp=rq_lsb,
                lsb_exp_max=rq_lsb_max,
                is_dyadic_grid=rq_dyadic,
                mag_bound_exact=mag_ex,
                mag_bound_up=mag_up,
                mag_bound_dn=mag_dn,
                abs_err_exact=abs_ex,
                abs_err_outward=abs_out,
                env_err_exact=env_ex,
                env_err_outward=env_out,
                acc_bits=4 * s_new,
                mantissa_bits=0 if (not rq_dyadic or nd.scale_disc == ScaleDiscipline.E8M0_POW2) else nd.exp_range.mantissa_bits,
                row_l1_bound_exact=nd.row_l1_bound if nd.row_l1_bound is not None else ta.row_l1_bound_exact,
            )
        else:
            raise ValueError(f"Unsupported op kind: {nd.op}")

        # Verify monotonicity: outward-rounded f64 >= exact Fraction AND mag_dn <= mag_ex <= mag_up
        outward_ok = True
        if verify_exact_fraction:
            abs_ge = math.isinf(bp.abs_err_outward) or (Fraction(bp.abs_err_outward) >= bp.abs_err_exact)
            if bp.env_err_exact is None:
                env_ge = math.isinf(bp.env_err_outward)
            else:
                env_ge = math.isinf(bp.env_err_outward) or (Fraction(bp.env_err_outward) >= bp.env_err_exact)
            mag_ok = (Fraction(bp.mag_bound_dn) <= bp.mag_bound_exact) and (
                math.isinf(bp.mag_bound_up) or Fraction(bp.mag_bound_up) >= bp.mag_bound_exact
            )
            outward_ok = abs_ge and env_ge and mag_ok
            if not outward_ok:
                all_outward_ge_exact = False
                diagnostics.append(
                    f"INTERNAL SOUNDNESS GUARD FAILED at {nm}: "
                    f"abs_out={bp.abs_err_outward} vs exact={float(bp.abs_err_exact)}, "
                    f"mag_dn={bp.mag_bound_dn} <= {float(bp.mag_bound_exact)} <= {bp.mag_bound_up}"
                )

        node_results[nm] = NodeCheckResult(
            name=nm,
            op=nd.op,
            bp_type=bp,
            accumulator_cert=acc_cert,
            q32_cert=q32_cert,
            tau_star_lo=t_lo,
            tau_star_hi=t_hi,
            outward_sound=outward_ok,
        )

    out_names = graph.outputs if graph.outputs else ([graph.order[-1]] if graph.order else [])
    if any(node_results[nm].bp_type.env_err_exact is None for nm in out_names):
        e2e_env_ex: Optional[Fraction] = None
    else:
        e2e_env_ex = max((node_results[nm].bp_type.env_err_exact for nm in out_names if node_results[nm].bp_type.env_err_exact is not None), default=Fraction(0))
    e2e_env_out = max((node_results[nm].bp_type.env_err_outward for nm in out_names), default=0.0)
    e2e_abs_ex = max((node_results[nm].bp_type.abs_err_exact for nm in out_names), default=Fraction(0))
    e2e_abs_out = max((node_results[nm].bp_type.abs_err_outward for nm in out_names), default=0.0)

    # Directed budget check: both outward f64 ratio and exact rational ratio must be <= budget_rel
    eps_dn = frac_to_f64_dn(budget_rel)
    budget_ok = (not math.isinf(e2e_env_out)) and (e2e_env_out <= eps_dn or Fraction(e2e_env_out) <= budget_rel) and (Fraction(e2e_env_out) <= budget_rel)
    if verify_exact_fraction:
        budget_ok = budget_ok and (e2e_env_ex is not None) and (e2e_env_ex <= budget_rel)
    if not budget_ok:
        diagnostics.append(
            f"End-to-end envelope-normalized error {e2e_env_out:.6e} exceeds budget {float(budget_rel):.6e}"
        )

    certified = budget_ok and all_outward_ge_exact and all_rep_ok and all_int64_safe and all_q32_ok
    if status_override is not None:
        status = status_override
    else:
        status = SynthesisStatus.CERTIFIED if certified else SynthesisStatus.UNSAT_ABSTRACT

    payload = json.dumps(
        {
            "program": graph.name,
            "mode": mode.value,
            "status": status.value,
            "budget": str(budget_rel),
            "slices": sorted(slice_assignment.items()),
            "certified": certified,
            "e2e_env_exact": str(e2e_env_ex) if e2e_env_ex is not None else "inf",
            "e2e_env_outward": repr(e2e_env_out),
            "max_acc_bits": max_acc_bits,
            "total_macs": total_macs,
        },
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()

    return SoundnessCertificate(
        program_name=graph.name,
        mode=mode,
        status=status,
        budget_env_exact=budget_rel,
        certified=certified,
        end_to_end_env_err_exact=e2e_env_ex,
        end_to_end_env_err_outward=e2e_env_out,
        end_to_end_abs_err_exact=e2e_abs_ex,
        end_to_end_abs_err_outward=e2e_abs_out,
        slice_assignment=dict(slice_assignment),
        node_results=node_results,
        total_int4_slice_macs=total_macs,
        total_weight_bits=total_weight_bits,
        max_accumulator_bits=max_acc_bits,
        all_outward_ge_exact=all_outward_ge_exact,
        all_rep_invariants_ok=all_rep_ok,
        all_accumulators_int64_safe=all_int64_safe,
        all_q32_certified=all_q32_ok,
        diagnostics=tuple(diagnostics),
        certificate_sha256=digest,
    )


def verify_certificate(
    graph: TensorGraph,
    cert_dict: Dict[str, Any],
    expected_budget: Optional[Fraction] = None,
    expected_mode: Optional[PrecisionMode] = None,
) -> Tuple[bool, str]:
    """
    Independent tamper-detecting certificate verifier: recomputes the entire
    typed derivation in exact `Fraction` + arbitrary-precision `int` arithmetic
    and validates specification binding, digest integrity, and all derived bounds.
    """
    try:
        mode = PrecisionMode(cert_dict["mode"])
        budget = Fraction(cert_dict["budget_env_exact"])
        slices = {str(k): int(v) for k, v in cert_dict["slice_assignment"].items()}
        claimed_cert = bool(cert_dict["certified"])
        claimed_sha = str(cert_dict["certificate_sha256"])
        claimed_status = SynthesisStatus(cert_dict["status"])
    except (KeyError, ValueError, TypeError) as exc:
        return False, f"Malformed certificate schema: {exc}"

    if expected_mode is not None and mode != expected_mode:
        return False, f"Mode specification mismatch: cert={mode.value}, expected={expected_mode.value}"
    if expected_budget is not None and budget != expected_budget:
        return False, f"Budget specification mismatch: cert={budget}, expected={expected_budget}"

    rechecked = check_graph(
        graph,
        slices,
        budget_rel=budget,
        mode=mode,
        require_int64_accum=True,
        verify_exact_fraction=True,
        status_override=claimed_status,
    )
    # Semantic soundness check FIRST (catches forged certificates even with valid recomputed SHA-256!)
    if rechecked.certified != claimed_cert:
        return False, f"Semantic certification mismatch: recomputed={rechecked.certified}, claimed={claimed_cert} ({rechecked.diagnostics})"
    if claimed_cert and not rechecked.certified:
        return False, f"False safety claim rejected: {rechecked.diagnostics}"
    if "end_to_end_env_err_exact" in cert_dict:
        expected_ex = str(rechecked.end_to_end_env_err_exact) if rechecked.end_to_end_env_err_exact is not None else "inf"
        if str(cert_dict["end_to_end_env_err_exact"]) != expected_ex:
            return False, f"Semantic exact-error mismatch: recomputed={expected_ex}, claimed={cert_dict['end_to_end_env_err_exact']}"
    if "end_to_end_env_err_outward" in cert_dict:
        claimed_out = float(cert_dict["end_to_end_env_err_outward"])
        if rechecked.end_to_end_env_err_exact is not None and (math.isnan(claimed_out) or (not math.isinf(claimed_out) and Fraction(claimed_out) < rechecked.end_to_end_env_err_exact)):
            return False, f"Outward-below-exact violation: claimed_out={claimed_out} < exact={rechecked.end_to_end_env_err_exact}"
    if "max_accumulator_bits" in cert_dict and int(cert_dict["max_accumulator_bits"]) != rechecked.max_accumulator_bits:
        return False, f"Accumulator width mismatch: recomputed={rechecked.max_accumulator_bits}, claimed={cert_dict['max_accumulator_bits']}"
    if "nodes" in cert_dict and isinstance(cert_dict["nodes"], dict):
        for nm, nr in rechecked.node_results.items():
            if nm in cert_dict["nodes"]:
                nd_d = cert_dict["nodes"][nm]
                t_d = nd_d.get("type", nd_d)
                if "acc_bits" in t_d and int(t_d["acc_bits"]) != nr.bp_type.acc_bits:
                    return False, f"Node '{nm}' acc_bits mismatch: recomputed={nr.bp_type.acc_bits}, claimed={t_d['acc_bits']}"
                if "rep_state" in t_d and str(t_d["rep_state"]) != nr.bp_type.rep_state.value:
                    return False, f"Node '{nm}' rep_state mismatch: recomputed={nr.bp_type.rep_state.value}, claimed={t_d['rep_state']}"
    if rechecked.certificate_sha256 != claimed_sha:
        return False, f"SHA-256 digest mismatch: expected {rechecked.certificate_sha256}, got {claimed_sha}"
    return True, "CERTIFICATE_VERIFIED"


def _compute_q32_slice_caps(graph: TensorGraph, cur: Dict[str, int]) -> Dict[str, int]:
    """
    Compute static per-variable upper bounds `s_max[v] in {1..4}` implied by
    Q32 integrality `e_X_min + e_W_min + 26 - delta - 4*(S_X + S_W - 2) >= 0`.
    """
    caps: Dict[str, int] = {nm: 4 for nm in graph.free_slice_nodes()}
    for nm in graph.order:
        nd = graph.nodes[nm]
        if nd.op == OpKind.MATMUL and nd.q32_groups is not None:
            xn, wn = nd.inputs
            nx, nw = graph.nodes[xn], graph.nodes[wn]
            off_x = 0 if nx.exp_range.fixed_power_of_two else 3
            off_w = 0 if nw.exp_range.fixed_power_of_two else 3
            max_sum = 2 + ((nx.exp_range.e_min + nw.exp_range.e_min + 32 - off_x - off_w - nd.q32_delta) // 4)
            # If one input has fixed slices, directly tighten the other's upper bound
            if xn in caps and wn not in caps:
                sw_fix = cur.get(wn, nw.fixed_slices or 1)
                caps[xn] = min(caps[xn], max(0, max_sum - sw_fix))
            elif wn in caps and xn not in caps:
                sx_fix = cur.get(xn, nx.fixed_slices or 1)
                caps[wn] = min(caps[wn], max(0, max_sum - sx_fix))
            elif xn in caps and wn in caps:
                # Each must leave at least 1 slice for its partner
                caps[xn] = min(caps[xn], max(0, max_sum - 1))
                caps[wn] = min(caps[wn], max(0, max_sum - 1))
    return caps


def synthesize_slices(
    graph: TensorGraph,
    budget_rel: Fraction = Fraction(1, 100),
    mode: PrecisionMode = PrecisionMode.WORST_CASE,
    cost_metric: str = "macs",
    exact_bnb_max_vars: int = 0,
    require_int64_accum: bool = True,
) -> SoundnessCertificate:
    """
    Type-directed cost-aware slice synthesis across a `TensorGraph`.

    Guarantees:
      - Never emits `CERTIFIED` unless BOTH the directed `binary64` verifier AND
        the exact `Fraction`/`int` oracle pass every constraint.
      - Enforces static Q32 integrality caps during search and uses bounded
        backtracking when Q32 constraints couple variables; distinguishes
        provable abstract infeasibility (`UNSAT_ABSTRACT`) from heuristic
        incompleteness (`HEURISTIC_UNKNOWN`).
    """
    if not isinstance(budget_rel, Fraction):
        budget_rel = Fraction(str(budget_rel))

    free_vars = graph.free_slice_nodes()
    cur = graph.default_slices(s_init=1)

    if mode == PrecisionMode.EXACT:
        return check_graph(
            graph,
            cur,
            budget_rel=Fraction(0),
            mode=PrecisionMode.EXACT,
            require_int64_accum=require_int64_accum,
        )

    if mode == PrecisionMode.TAU_STAR:
        for nm in graph.order:
            nd = graph.nodes[nm]
            if nd.op == OpKind.MATMUL:
                w_name = nd.inputs[1]
                w_node = graph.nodes[w_name]
                if w_name in free_vars:
                    k = nd.k_dim if nd.k_dim is not None else graph.nodes[nd.inputs[0]].shape[-1]
                    t_lo, _ = tau_star_interval(k, act_levels=nd.act_levels_tau)
                    chosen_s = 4
                    for s in (1, 2, 3, 4):
                        u_w = single_operand_error_bound_exact(s, w_node.encoding, w_node.scale_disc)
                        if u_w <= t_lo:
                            chosen_s = s
                            break
                    cur[w_name] = max(cur.get(w_name, 1), chosen_s)
                x_name = nd.inputs[0]
                if x_name in free_vars:
                    if nd.act_levels_tau <= 7:
                        s_act = 1
                    elif nd.act_levels_tau <= 127:
                        s_act = 2
                    elif nd.act_levels_tau <= 2047:
                        s_act = 3
                    else:
                        s_act = 4
                    cur[x_name] = max(cur.get(x_name, 1), s_act)
        probe = check_graph(
            graph,
            cur,
            budget_rel=Fraction(10**9),
            mode=PrecisionMode.TAU_STAR,
            require_int64_accum=require_int64_accum,
        )
        achieved = (
            Fraction(probe.end_to_end_env_err_outward)
            if math.isfinite(probe.end_to_end_env_err_outward)
            else Fraction(10**9)
        )
        return check_graph(
            graph,
            cur,
            budget_rel=achieved,
            mode=PrecisionMode.TAU_STAR,
            require_int64_accum=require_int64_accum,
        )

    # WORST_CASE mode:
    # Step 1: Compute exact per-variable legal depth domains D_v subseteq {1..caps[v]}
    # (prevents false UNSAT_ABSTRACT when small M is valid at S=1 under E8M0/FP32 but invalid at S=4!).
    caps = _compute_q32_slice_caps(graph, cur)
    legal_depths: Dict[str, List[int]] = {}
    for nm in free_vars:
        if caps[nm] < 1:
            return check_graph(
                graph,
                cur,
                budget_rel=budget_rel,
                mode=PrecisionMode.WORST_CASE,
                require_int64_accum=require_int64_accum,
                status_override=SynthesisStatus.UNSAT_ABSTRACT,
            )
        nd = graph.nodes[nm]
        if nd.op in (OpKind.INPUT, OpKind.WEIGHT):
            disc = nd.scale_disc if nd.quantizable else ScaleDiscipline.EXACT_DYADIC
            dom = [
                s for s in range(1, caps[nm] + 1)
                if check_scale_domain_valid(nd.mag_bound, s, nd.encoding, disc, nd.exp_range, nd.exact_values) is None
            ]
        else:
            # REQUANTIZE enlarged range M + Delta depends on upstream S -> keep full Q32 range
            dom = list(range(1, caps[nm] + 1))
        if not dom:
            return check_graph(
                graph,
                cur,
                budget_rel=budget_rel,
                mode=PrecisionMode.WORST_CASE,
                require_int64_accum=require_int64_accum,
                status_override=SynthesisStatus.UNSAT_ABSTRACT,
            )
        legal_depths[nm] = dom
        cur[nm] = dom[0]

    max_assign = dict(cur)
    for nm in free_vars:
        max_assign[nm] = legal_depths[nm][-1]
    # Step 2: Check ONLY provably antitone relaxed error lower bound at S_hi = max D_v:
    # - Relax coupled Q32 pairwise caps, dynamic REQUANTIZE domains, 64-bit widths, AND
    #   S-dependent finer-grid dyadic coarsening penalties (in ADD/MOE) so the relaxed exact
    #   error is provably <= actual error AND strictly antitone in every S_v across ALL graphs!
    max_err_cert = check_graph(
        graph,
        max_assign,
        budget_rel=budget_rel,
        mode=PrecisionMode.WORST_CASE,
        require_int64_accum=False,
        verify_exact_fraction=True,
        relax_finer_dyadic_coarsening=True,
    )
    max_err_ok = (max_err_cert.end_to_end_env_err_exact is not None) and (
        max_err_cert.end_to_end_env_err_exact <= budget_rel
    )
    # Structural state errors (e.g., un-requantized MATMUL) are independent of S -> provably UNSAT
    has_structural_rep_err = any(
        "explicit REQUANTIZE to STORED(S) is required" in d
        for d in max_err_cert.diagnostics
    )
    if (not max_err_ok) or has_structural_rep_err:
        return check_graph(
            graph,
            max_assign,
            budget_rel=budget_rel,
            mode=PrecisionMode.WORST_CASE,
            require_int64_accum=require_int64_accum,
            status_override=SynthesisStatus.UNSAT_ABSTRACT,
        )

    # Step 3: Check ONLY unconditionally monotone invariants at S_lo before declaring UNSAT_ABSTRACT:
    # - Raw contraction widths (monolithic/nibble/diagonal) are strictly non-decreasing in S.
    # - Q32 integrality (`e_{X,lo}(S) + e_{W,lo}(S) + 32 - delta >= 0`) is strictly non-increasing in S.
    # - By contrast, aligned widths on ADD/MOE/T-ACT/SCALE AND E8M0 Q32 post-shift payload widths
    #   can DECREASE when S grows (e.g., E8M0 M=15/2 drops e_X by 5 when S grows 1->2, shrinking
    #   exact Add(X, Y) from 65b to 64b!). Never early-reject on non-monotone aligned/shifted widths!
    min_width_cert = check_graph(
        graph,
        cur,
        budget_rel=Fraction(10**18),
        mode=PrecisionMode.WORST_CASE,
        require_int64_accum=require_int64_accum,
    )
    matmul_min_ok = all(
        (nr.accumulator_cert is None)
        or (
            nr.accumulator_cert.fits_int64_monolithic
            and nr.accumulator_cert.fits_int64_nibble_order
            and nr.accumulator_cert.fits_int64_diagonal
        )
        for nr in min_width_cert.node_results.values()
    )
    q32_integrality_min_ok = all(
        (nr.q32_cert is None) or nr.q32_cert.integrality_ok
        for nr in min_width_cert.node_results.values()
    )
    early_width_unsat = (not q32_integrality_min_ok) or (
        require_int64_accum and not matmul_min_ok
    )
    if early_width_unsat:
        return check_graph(
            graph,
            cur,
            budget_rel=budget_rel,
            mode=PrecisionMode.WORST_CASE,
            require_int64_accum=require_int64_accum,
            status_override=SynthesisStatus.UNSAT_ABSTRACT,
        )

    max_cert = check_graph(
        graph,
        max_assign,
        budget_rel=budget_rel,
        mode=PrecisionMode.WORST_CASE,
        require_int64_accum=require_int64_accum,
    )

    # Exact global Branch-and-Bound solver (used when requested or as exact Q32 fallback for small graphs)
    def _obj(assign: Dict[str, int]) -> Tuple[int, int]:
        return (compute_graph_cost(graph, assign, metric=cost_metric), sum(assign.values()))

    def _run_bnb(vars_list: List[str]) -> Optional[Dict[str, int]]:
        best_cost: Optional[Tuple[int, int]] = _obj(max_assign) if max_cert.certified else None
        best_assign: Optional[Dict[str, int]] = dict(max_assign) if max_cert.certified else None

        def _dfs(idx: int, partial: Dict[str, int]) -> None:
            nonlocal best_cost, best_assign
            if idx == len(vars_list):
                c = _obj(partial)
                if best_cost is not None and c >= best_cost:
                    return
                cert = check_graph(
                    graph,
                    partial,
                    budget_rel=budget_rel,
                    mode=PrecisionMode.WORST_CASE,
                    require_int64_accum=require_int64_accum,
                    verify_exact_fraction=False,
                )
                if cert.certified:
                    best_cost = c
                    best_assign = dict(partial)
                return

            var = vars_list[idx]
            for s in legal_depths[var]:
                partial[var] = s
                if best_cost is not None:
                    lb_assign = dict(partial)
                    for rem in vars_list[idx + 1:]:
                        lb_assign[rem] = legal_depths[rem][0]
                    if _obj(lb_assign) >= best_cost:
                        continue
                ub_assign = dict(partial)
                for rem in vars_list[idx + 1:]:
                    ub_assign[rem] = legal_depths[rem][-1]
                ub_cert = check_graph(
                    graph,
                    ub_assign,
                    budget_rel=budget_rel,
                    mode=PrecisionMode.WORST_CASE,
                    require_int64_accum=False,
                    verify_exact_fraction=True,
                    relax_finer_dyadic_coarsening=True,
                )
                if ub_cert.end_to_end_env_err_exact is None or ub_cert.end_to_end_env_err_exact > budget_rel:
                    continue
                _dfs(idx + 1, partial)

        _dfs(0, dict(cur))
        return best_assign

    if exact_bnb_max_vars > 0 and len(free_vars) <= exact_bnb_max_vars:
        bnb_sol = _run_bnb(free_vars)
        if bnb_sol is not None:
            return check_graph(
                graph,
                bnb_sol,
                budget_rel=budget_rel,
                mode=PrecisionMode.WORST_CASE,
                require_int64_accum=require_int64_accum,
                verify_exact_fraction=True,
                status_override=SynthesisStatus.CERTIFIED,
            )
        return check_graph(
            graph,
            max_assign,
            budget_rel=budget_rel,
            mode=PrecisionMode.WORST_CASE,
            require_int64_accum=require_int64_accum,
            verify_exact_fraction=True,
            status_override=SynthesisStatus.UNSAT_ABSTRACT,
        )

    # Polynomial-time Q32-feasible marginal-efficiency synthesis (also handles
    # non-monotone activation widths that shrink from >64b at S=1 to <=64b at S>=2!)
    cur_cert = check_graph(
        graph,
        cur,
        budget_rel=budget_rel,
        mode=PrecisionMode.WORST_CASE,
        require_int64_accum=require_int64_accum,
        verify_exact_fraction=False,
    )
    while not cur_cert.certified:
        cur_err = cur_cert.end_to_end_env_err_outward
        cur_cost = compute_graph_cost(graph, cur, metric=cost_metric)
        best_var: Optional[str] = None
        best_next_s: Optional[int] = None
        best_key: Tuple[int, float, float] = (-1, -1.0, -math.inf)

        for var in free_vars:
            dom = legal_depths[var]
            next_s = next((sv for sv in dom if sv > cur[var]), None)
            if next_s is None:
                continue
            cand = dict(cur)
            cand[var] = next_s
            cand_cert = check_graph(
                graph,
                cand,
                budget_rel=budget_rel,
                mode=PrecisionMode.WORST_CASE,
                require_int64_accum=require_int64_accum,
                verify_exact_fraction=False,
            )
            # Strictly filter out Q32 violations; if cur is already rep/width-safe, preserve safety;
            # if cur has width > 64 or a dynamic REQUANTIZE scale-domain violation at S=1 (both shrink
            # as upstream S increases!), allow moves that repair rep/width or reduce error!
            if not cand_cert.all_q32_certified:
                continue
            if cur_cert.all_rep_invariants_ok and not cand_cert.all_rep_invariants_ok:
                continue
            if cur_cert.all_accumulators_int64_safe and not cand_cert.all_accumulators_int64_safe:
                continue
            repaired_rep = (not cur_cert.all_rep_invariants_ok) and cand_cert.all_rep_invariants_ok
            repaired_width = (not cur_cert.all_accumulators_int64_safe) and (
                cand_cert.all_accumulators_int64_safe
                or cand_cert.max_accumulator_bits < cur_cert.max_accumulator_bits
            )
            delta_err = cur_err - cand_cert.end_to_end_env_err_outward
            if delta_err <= 0.0 and not (repaired_width or repaired_rep):
                continue
            raw_delta_cost = compute_graph_cost(graph, cand, metric=cost_metric) - cur_cost
            if raw_delta_cost <= 0 and delta_err > 0.0:
                # Zero-cost error-reducing increment: strictly prioritized over positive-cost moves
                score = math.inf
            else:
                score = max(0.0, delta_err) / float(max(1, raw_delta_cost))
            tier = 3 if repaired_rep else (2 if repaired_width else 1)
            cand_key = (tier, score, -cand_cert.end_to_end_env_err_outward)
            if cand_key > best_key:
                best_key = cand_key
                best_var = var
                best_next_s = next_s

        if best_var is None or best_next_s is None:
            # No single Q32-safe escalation reduces error: try exact BnB fallback on small graphs
            if len(free_vars) <= 8:
                bnb_sol = _run_bnb(free_vars)
                if bnb_sol is not None:
                    cur = bnb_sol
                    break
                return check_graph(
                    graph,
                    cur,
                    budget_rel=budget_rel,
                    mode=PrecisionMode.WORST_CASE,
                    require_int64_accum=require_int64_accum,
                    verify_exact_fraction=True,
                    status_override=SynthesisStatus.UNSAT_ABSTRACT,
                )
            # Larger graph: greedy stalled despite error-feasible ceiling -> honest HEURISTIC_UNKNOWN
            return check_graph(
                graph,
                cur,
                budget_rel=budget_rel,
                mode=PrecisionMode.WORST_CASE,
                require_int64_accum=require_int64_accum,
                verify_exact_fraction=True,
                status_override=SynthesisStatus.HEURISTIC_UNKNOWN,
            )

        cur[best_var] = best_next_s
        cur_cert = check_graph(
            graph,
            cur,
            budget_rel=budget_rel,
            mode=PrecisionMode.WORST_CASE,
            require_int64_accum=require_int64_accum,
            verify_exact_fraction=False,
        )

    # Downward local-minimality pruning pass (highest cost savings first, strictly within legal_depths)
    improved = True
    while improved:
        improved = False
        cur_cost = compute_graph_cost(graph, cur, metric=cost_metric)
        prev_map: Dict[str, int] = {}
        for v in free_vars:
            smaller = [sv for sv in legal_depths[v] if sv < cur[v]]
            if smaller:
                prev_map[v] = smaller[-1]
        candidates = list(prev_map.keys())
        candidates.sort(
            key=lambda v: cur_cost - compute_graph_cost(graph, {**cur, v: prev_map[v]}, metric=cost_metric),
            reverse=True,
        )
        for v in candidates:
            cand = dict(cur)
            cand[v] = prev_map[v]
            cand_cert = check_graph(
                graph,
                cand,
                budget_rel=budget_rel,
                mode=PrecisionMode.WORST_CASE,
                require_int64_accum=require_int64_accum,
                verify_exact_fraction=False,
            )
            if cand_cert.certified:
                cur = cand
                improved = True
                break

    final_cert = check_graph(
        graph,
        cur,
        budget_rel=budget_rel,
        mode=PrecisionMode.WORST_CASE,
        require_int64_accum=require_int64_accum,
        verify_exact_fraction=True,
    )
    if final_cert.certified:
        return final_cert
    return check_graph(
        graph,
        cur,
        budget_rel=budget_rel,
        mode=PrecisionMode.WORST_CASE,
        require_int64_accum=require_int64_accum,
        verify_exact_fraction=True,
        status_override=SynthesisStatus.HEURISTIC_UNKNOWN,
    )


# ---------------------------------------------------------------------------
# 6. Concrete Pure-Integer Multi-Slice Reference Executor (for Soundness Proofs)
# ---------------------------------------------------------------------------

def decompose_radix16(q_int: int, slices: int, encoding: SliceEncoding) -> Tuple[int, ...]:
    """
    Decompose signed integer `q_int` into `slices` radix-16 digits obeying the
    exact encoding invariants:
      - `TC`: `q_0 in [-8, 7]`, `q_{j>=1} in [0, 15]`
      - `SM`: `|q| <= 2^(4S-1)-1`, same-sign digits with `|d_0| <= 7`, `|d_{j>=1}| <= 15`
      - `SM_CLIP`: `|q| <= 7*16^(S-1)`, canonical carry-safe digits (`|d_0|=7 => d_{j>=1}=0`)
    """
    q_val = int(q_int)
    if encoding == SliceEncoding.TC:
        lo, hi = -(1 << (4 * slices - 1)), (1 << (4 * slices - 1)) - 1
        if not (lo <= q_val <= hi):
            raise ValueError(f"TC code {q_val} out of range [{lo}, {hi}] for S={slices}")
        rem = q_val
        lows: List[int] = []
        for _ in range(slices - 1):
            qj = rem & 0xF
            lows.append(qj)
            rem = (rem - qj) >> 4
        lows.reverse()
        return tuple([rem] + lows)

    q_max = max_code_magnitude(slices, encoding)
    if abs(q_val) > q_max:
        raise ValueError(f"{encoding.value} code {q_val} exceeds Q_max={q_max} for S={slices}")
    sign = -1 if q_val < 0 else 1
    mag = abs(q_val)
    digs: List[int] = []
    for _ in range(slices - 1):
        digs.append(sign * (mag & 0xF))
        mag >>= 4
    digs.append(sign * mag)
    digs.reverse()
    return tuple(digs)


def reconstruct_radix16(digits: Sequence[int]) -> int:
    """Reconstruct exact signed integer from radix-16 digits."""
    acc = 0
    for d in digits:
        acc = (acc << 4) + int(d)
    return acc


def quantize_e5m3_exact(
    vals: Sequence[Fraction],
    slices: int,
    encoding: SliceEncoding,
    exp_range: ExponentRange,
    mag_bound: Optional[Fraction] = None,
) -> Tuple[List[int], int, int, Fraction]:
    """
    Concrete E5M3 scaled-integer quantizer matching Table 1 & operational semantics:
    selects exact `(m, e)` with `m in {8..15}` (`b_m = 4`), `e in [exp_range.e_min, exp_range.e_max]`,
    block scale `s_blk = m * 2^(e - 3) in [s_blk_tight, (9/8) * s_blk_tight]`, and
    payload scale `s_lsb = m * 2^(e - 3 - 4*(slices - 1))`, returning `(q_ints, m, e, s_lsb)`.
    """
    m_actual = max((abs(v) for v in vals), default=Fraction(0))
    m_ref = mag_bound if (mag_bound is not None and mag_bound >= m_actual) else m_actual
    if m_ref == 0:
        sh = exp_range.e_min - 3 - 4 * (slices - 1)
        s0 = Fraction(8) * (Fraction(1 << sh) if sh >= 0 else Fraction(1, 1 << (-sh)))
        return [0] * len(vals), 8, exp_range.e_min, s0

    q_sym = symmetric_grid_max(slices, encoding)
    s_tight = m_ref / q_sym
    s_blk = s_tight * (1 << (4 * (slices - 1)))

    # Exact floor(log2(s_blk)) in rational arithmetic
    if s_blk >= 1:
        e = (s_blk.numerator // s_blk.denominator).bit_length() - 1
        while Fraction(1 << (e + 1)) <= s_blk:
            e += 1
        while Fraction(1 << e) > s_blk:
            e -= 1
    else:
        inv = Fraction(1) / s_blk
        k = (inv.numerator // inv.denominator).bit_length() - 1
        e = -k
        while Fraction(1, 1 << (-e)) > s_blk:
            e -= 1
        while e + 1 <= 0 and (Fraction(1, 1 << (-(e + 1))) if e + 1 < 0 else Fraction(1)) <= s_blk:
            e += 1

    e_pow = Fraction(1 << (3 - e)) if (3 - e) >= 0 else Fraction(1, 1 << (e - 3))
    m = _frac_ceil_int(s_blk * e_pow)
    if m < 8:
        m = 8
    if m > 15:
        m = 8
        e += 1
    if not (exp_range.e_min <= e <= exp_range.e_max):
        raise ValueError(
            f"E5M3 scale exponent e={e} (m={m}, s_blk={float(s_blk):.4e}) outside declared "
            f"[{exp_range.e_min}, {exp_range.e_max}]"
        )
    sh = e - 3 - 4 * (slices - 1)
    s_lsb = Fraction(m) * (Fraction(1 << sh) if sh >= 0 else Fraction(1, 1 << (-sh)))
    q_ints: List[int] = []
    for v in vals:
        ratio = v / s_lsb
        q = int(round(float(ratio)))
        while abs(ratio - (q + 1)) < abs(ratio - q):
            q += 1
        while abs(ratio - (q - 1)) < abs(ratio - q):
            q -= 1
        q = max(-q_sym, min(q_sym, q))
        q_ints.append(q)
    return q_ints, m, e, s_lsb


def quantize_vector_exact(
    vals: Sequence[Fraction],
    slices: int,
    encoding: SliceEncoding,
    scale_disc: ScaleDiscipline,
    mag_bound: Optional[Fraction] = None,
) -> Tuple[List[int], Fraction]:
    """
    Quantize a vector of exact rational values into signed multi-slice integers
    `(q_ints, scale)` matching the static hole-free `BitPlaneType` contract.
    """
    m_actual = max((abs(v) for v in vals), default=Fraction(0))
    m_ref = mag_bound if (mag_bound is not None and mag_bound >= m_actual) else m_actual
    if m_ref == 0:
        return [0] * len(vals), Fraction(1)
    if scale_disc == ScaleDiscipline.EXACT_DYADIC:
        return [int(v) for v in vals], Fraction(1)

    q_sym = symmetric_grid_max(slices, encoding)
    s_tight = m_ref / q_sym
    if scale_disc == ScaleDiscipline.TIGHT_REAL:
        scale = s_tight
    elif scale_disc == ScaleDiscipline.FP32_UP:
        scale = Fraction(fp32_scale_up(float(m_ref), qmax=q_sym))
        if scale < s_tight:
            scale = s_tight
    elif scale_disc == ScaleDiscipline.E8M0_POW2:
        if s_tight >= 1:
            e = (s_tight.numerator // s_tight.denominator).bit_length() - 1
            while Fraction(1 << e) < s_tight:
                e += 1
            scale = Fraction(1 << e)
        else:
            inv = Fraction(1) / s_tight
            e = (inv.numerator // inv.denominator).bit_length() - 1
            while Fraction(1, 1 << e) < s_tight:
                e -= 1
            while e >= 0 and Fraction(1, 1 << (e + 1)) >= s_tight:
                e += 1
            scale = Fraction(1, 1 << e) if e >= 0 else Fraction(1 << (-e))
    else:
        raise ValueError(f"Unsupported scale_disc: {scale_disc}")

    q_ints: List[int] = []
    for v in vals:
        ratio = v / scale
        q = int(round(ratio))
        if q > q_sym:
            q = q_sym
        elif q < -q_sym:
            q = -q_sym
        q_ints.append(q)
    return q_ints, scale


def exact_nibble_dot_with_peak(
    qx: Sequence[int],
    qw: Sequence[int],
    slices_x: int,
    slices_w: int,
    encoding: SliceEncoding,
    order: Optional[Sequence[int]] = None,
) -> Tuple[int, int, int]:
    """
    Execute an exact nibble-decomposed dot product `sum_k qx[k] * qw[k]` along
    a specified reduction permutation `order`, returning:
      `(exact_dot, peak_abs_partial_monolithic, peak_abs_partial_nibble_order)`.
    """
    k = len(qx)
    if len(qw) != k:
        raise ValueError("Vector lengths must match")
    perm = list(range(k)) if order is None else list(order)

    running_mono = 0
    peak_mono = 0
    for idx in perm:
        running_mono += int(qx[idx]) * int(qw[idx])
        if abs(running_mono) > peak_mono:
            peak_mono = abs(running_mono)

    dx = [decompose_radix16(int(v), slices_x, encoding) for v in qx]
    dw = [decompose_radix16(int(v), slices_w, encoding) for v in qw]
    running_nib = 0
    peak_nib = 0
    for a in range(slices_x):
        for b in range(slices_w):
            shift = 4 * ((slices_x - 1 - a) + (slices_w - 1 - b))
            dot_ab = 0
            for idx in perm:
                dot_ab += dx[idx][a] * dw[idx][b]
                if abs(running_nib + (dot_ab << shift)) > peak_nib:
                    peak_nib = abs(running_nib + (dot_ab << shift))
            running_nib += dot_ab << shift
            if abs(running_nib) > peak_nib:
                peak_nib = abs(running_nib)

    if running_nib != running_mono:
        raise AssertionError(f"Nibble decomposition mismatch: {running_nib} != {running_mono}")
    return running_mono, peak_mono, peak_nib


def brute_force_solve_exact(
    graph: TensorGraph,
    budget_rel: Fraction,
    cost_metric: str = "macs",
    require_int64_accum: bool = True,
) -> Optional[Tuple[int, Dict[str, int]]]:
    """
    Independent, zero-pruning exhaustive enumerator over the full product space
    `{1..4}^|V_free|` calling ONLY `check_graph(...)` directly (no Step 2, Step 3,
    or Branch-and-Bound pruning assumptions). Used to cross-check synthesis optimality
    and `UNSAT_ABSTRACT` soundness on small/medium DAGs.
    """
    base: Dict[str, int] = {}
    free_vars: List[str] = []
    for nm in graph.order:
        nd = graph.nodes[nm]
        if nd.op in (OpKind.INPUT, OpKind.WEIGHT, OpKind.REQUANTIZE):
            if nd.fixed_slices is not None:
                base[nm] = nd.fixed_slices
            elif nd.quantizable:
                free_vars.append(nm)
            else:
                base[nm] = 1
    best_obj: Optional[Tuple[int, int]] = None
    best_assign: Optional[Dict[str, int]] = None

    def _rec(i: int, assign: Dict[str, int]) -> None:
        nonlocal best_obj, best_assign
        if i == len(free_vars):
            cert = check_graph(
                graph,
                assign,
                budget_rel=budget_rel,
                mode=PrecisionMode.WORST_CASE,
                require_int64_accum=require_int64_accum,
                verify_exact_fraction=False,
            )
            if cert.certified:
                obj = (compute_graph_cost(graph, assign, metric=cost_metric), sum(assign.values()))
                if best_obj is None or obj < best_obj:
                    best_obj = obj
                    best_assign = dict(assign)
            return
        nm = free_vars[i]
        for s in (1, 2, 3, 4):
            assign[nm] = s
            _rec(i + 1, assign)

    _rec(0, dict(base))
    if best_obj is None or best_assign is None:
        return None
    return best_obj[0], best_assign


def verify_q16_pwl_lut_contract(
    kind: str = "silu",
    x_min: float = -16.0,
    x_max: float = 16.0,
    num_segments: int = 4096,
    samples_per_segment: int = 8,
) -> Dict[str, Any]:
    """
    Concrete pure-integer Q24-knot piecewise-linear (PWL) LUT evaluator and
    global error auditor for scalar activations (`silu` over all `R` with
    asymptotic tails `|x| >= 16`, or `exp` on `[-20, 0]`).
    - For `silu`: 4,096 uniform segments on `[-16, 16]` (`h = 2^-7`), Q24 signed
      int32 knots, exact int64 interpolation `(y0 + ((dy * r + 4096) >> 13))`
      rounded to Q16 (`>> 8`), plus `0` for `x <= -16` and `round_Q16(x)` for
      `x >= 16`. Certifies global error `<= 1.151e-5` (`<= 1.203e-5` including
      Q20 input conversion) `< 2^-16 = 1.526e-5` for ALL `x in R`!
    """
    if kind == "silu":
        fn = lambda x: x / (1.0 + math.exp(-x))
        max_d2 = 0.5  # Exact calculus bound: |SiLU''(x)| <= 0.5 for all x in R
        tail_err = 16.0 / (1.0 + math.exp(16.0)) if (x_min <= -16.0 and x_max >= 16.0) else 0.0
    elif kind == "exp":
        fn = math.exp
        max_d2 = math.exp(x_max)
        tail_err = math.exp(x_min)
    else:
        raise ValueError(f"Unsupported LUT activation kind: {kind}")

    h = (x_max - x_min) / float(num_segments)
    q_internal = 1 << 24  # Q24 int32 knots
    knots_q24 = [int(round(fn(x_min + k * h) * q_internal)) for k in range(num_segments + 1)]
    # Analytical upper bound:
    #   curvature (1/8)*h^2*max|f''| + Q24 knot round (2^-25) + Q24 interp round (2^-25) + Q16 round (2^-17)
    interp_err = 0.125 * (h ** 2) * max_d2
    knot_err = 0.5 / float(q_internal)
    interp_round_err = 0.5 / float(q_internal)
    q16_round_err = 0.5 / 65536.0
    interior_bound = interp_err + knot_err + interp_round_err + q16_round_err
    tail_bound = tail_err + q16_round_err
    analytical_bound = max(interior_bound, tail_bound)
    # Including worst-case Q20 input conversion error `2^-21 * L_phi` (`L_silu=1.10`, `L_exp=1.0`):
    l_phi = 1.10 if kind == "silu" else 1.0
    analytical_bound_with_q20_in = analytical_bound + l_phi * (0.5 / float(1 << 20))

    max_sampled_err = 0.0
    for k in range(num_segments):
        y0 = knots_q24[k]
        dy = knots_q24[k + 1] - y0
        for s in range(samples_per_segment + 1):
            r_13 = (s * 8192) // samples_per_segment
            y_q24 = y0 + ((dy * r_13 + 4096) >> 13)
            y_q16 = (y_q24 + 128) >> 8 if y_q24 >= 0 else -(((-y_q24) + 128) >> 8)
            x_val = x_min + (k + float(r_13) / 8192.0) * h
            err = abs(float(y_q16) / 65536.0 - fn(x_val))
            if err > max_sampled_err:
                max_sampled_err = err

    contract = 1.0 / 65536.0
    return {
        "kind": kind,
        "domain": [x_min, x_max],
        "global_over_R": (kind == "silu" and x_min <= -16.0 and x_max >= 16.0),
        "knot_format": "Q24_int32",
        "num_segments": num_segments,
        "step_h": h,
        "analytical_upper_bound": analytical_bound,
        "analytical_with_q20_input_conv": analytical_bound_with_q20_in,
        "max_sampled_err": max_sampled_err,
        "q16_contract": contract,
        "certified_under_q16": (analytical_bound_with_q20_in < contract) and (max_sampled_err < contract),
    }


_SOFTMAX_EXP_Q28_KNOTS: Optional[List[int]] = None


def _get_softmax_exp_q28_knots() -> List[int]:
    global _SOFTMAX_EXP_Q28_KNOTS
    if _SOFTMAX_EXP_Q28_KNOTS is None:
        # 5,120 uniform segments on [-20, 0] (h = 2^-8), Q28 unsigned int32 knots
        q28 = 1 << 28
        _SOFTMAX_EXP_Q28_KNOTS = [
            int(round(math.exp(-20.0 + k / 256.0) * q28)) for k in range(5121)
        ]
        _SOFTMAX_EXP_Q28_KNOTS[-1] = q28  # exact exp(0) = 1.0
    return _SOFTMAX_EXP_Q28_KNOTS


def integer_softmax_q28_to_q16(logits_q20: Sequence[int]) -> List[int]:
    """
    Complete pure-integer vector Softmax (`IntegerSoftmaxQ28toQ16`) mapping any
    length-N (`1 <= N <= 128`) vector of Q20 signed integer logits to Q16
    unsigned integer probabilities:
      1. Exact integer max-subtraction: `u_j = z_j - max_k z_k <= 0` (0 error).
      2. Pure-integer Q28 PWL `exp` LUT on `[-20, 0]` (`5,120` segments, `h=2^-8`,
         clamped to `0` for `u_j <= -20`, exact `2^28` at `u_j == 0`):
         `idx = (u_q20 + (20 << 20)) >> 12`, `r = (u_q20 + (20 << 20)) & 0xFFF`,
         `e_q28 = e0 + ((de * r + 2048) >> 12)` (int64 intermediate).
      3. Exact int64 denominator sum `Z_q28 = sum_j e_q28[j]` (`2^28 <= Z_q28 <= N*2^28 <= 2^35`).
      4. Exact int64 rounded division to Q16: `p_q16[i] = ((e_q28[i] << 16) + (Z_q28 >> 1)) // Z_q28`.

    Provable global L_inf vector error bound for ALL `z in R^N` (`N <= 128`):
      `<= 9.06e-6` (exact Q20 inputs) / `<= 9.30e-6` (with Q20 input rounding) `< 2^-16 = 1.526e-5`!
    """
    if not logits_q20:
        return []
    knots = _get_softmax_exp_q28_knots()
    z_max = max(logits_q20)
    floor_u = -(20 << 20)
    q28 = 1 << 28
    e_vals: List[int] = []
    for z in logits_q20:
        u = z - z_max  # exact integer <= 0
        if u == 0:
            e_vals.append(q28)
        elif u <= floor_u:
            e_vals.append(0)
        else:
            shifted = u - floor_u  # in [1, 20 << 20 - 1]
            idx = shifted >> 12
            r = shifted & 0xFFF
            e0 = knots[idx]
            de = knots[idx + 1] - e0
            e_vals.append(e0 + ((de * r + 2048) >> 12))
    z_sum = sum(e_vals)  # >= 2^28, <= N * 2^28
    half_z = z_sum >> 1
    return [((ev << 16) + half_z) // z_sum for ev in e_vals]


def verify_integer_softmax_q28_to_q16(n_max: int = 128) -> Dict[str, Any]:
    """
    Verify the complete pure-integer vector Softmax contract (`IntegerSoftmaxQ28toQ16`)
    analytically (closed-form global L_inf bound for all `z in R^N`, `N <= n_max`)
    AND empirically across adversarial vectors including the 128-logit counterexample
    `z = (0, -7.9765625 x 127)` that defeats naive Q16 exp by 57x!
    """
    h = 1.0 / 256.0
    # Multiplicative PWL secant error on convex exp(u): 0 <= L(u) - exp(u) <= (1/8)*h^2*exp(h) * exp(u)
    delta_rel = 0.125 * (h ** 2) * math.exp(h)
    # Additive Q28 knot (2^-29) + interp round (2^-29) = 2^-28 > exp(-20) = 2.061e-9
    delta_abs = max(math.exp(-20.0), 1.0 / float(1 << 28))
    # Exact closed-form vector Softmax bound for Z >= 1, argmax exact (e_0 = e^_0 = 1):
    #   |e^_i/Z^ - e_i/Z| <= ((1/2)*delta_rel + (N - 1)*delta_abs) / (1 - (N - 1)*delta_abs)
    pre_div_bound = (0.5 * delta_rel + (n_max - 1) * delta_abs) / (1.0 - (n_max - 1) * delta_abs)
    q16_div_round = 0.5 / 65536.0
    analytical_bound = pre_div_bound + q16_div_round
    # Including arbitrary real-to-Q20 input rounding (`L_softmax = 0.5`, input err <= 2^-21):
    analytical_with_q20_in = analytical_bound + 0.5 * (0.5 / float(1 << 20))

    def _exact_softmax(zs: Sequence[float]) -> List[float]:
        zm = max(zs)
        exps = [math.exp(z - zm) for z in zs]
        tot = sum(exps)
        return [e / tot for e in exps]

    # Adversarial test battery (including exact 128-logit counterexample z = (0, -7.9765625 x 127)!)
    adv_vectors: List[List[float]] = [
        [0.0] + [-7.9765625] * (n_max - 1),
        [0.0] + [-h / 2.0] * (n_max - 1),
        [0.0] + [-19.99] * (n_max - 1),
        [0.0] + [-25.0] * (n_max - 1),
        [0.0] * n_max,
        [-0.5 * j for j in range(n_max)],
        [100.0] + [100.0 - 7.9765625] * (n_max - 1),
    ]
    rng = random.Random(20270515)
    for _ in range(200):
        adv_vectors.append([rng.uniform(-30.0, 30.0) for _ in range(n_max)])

    max_emp_err = 0.0
    counterexample_err = 0.0
    for idx_v, zs in enumerate(adv_vectors):
        zs_q20 = [int(round(z * (1 << 20))) for z in zs]
        p_q16 = integer_softmax_q28_to_q16(zs_q20)
        p_ref = _exact_softmax(zs)
        err = max(abs(p_q16[i] / 65536.0 - p_ref[i]) for i in range(len(zs)))
        if idx_v == 0:
            counterexample_err = err
        if err > max_emp_err:
            max_emp_err = err

    contract = 1.0 / 65536.0
    return {
        "n_max": n_max,
        "exp_lut_domain": [-20.0, 0.0],
        "num_segments": 5120,
        "step_h": h,
        "exp_format": "Q28_uint32",
        "sum_max_bits": 36,
        "dividend_max_bits": 45,
        "delta_rel": delta_rel,
        "delta_abs": delta_abs,
        "pre_div_vector_bound": pre_div_bound,
        "analytical_upper_bound": analytical_bound,
        "analytical_with_q20_input_conv": analytical_with_q20_in,
        "counterexample_128_err": counterexample_err,
        "max_sampled_err": max_emp_err,
        "q16_contract": contract,
        "certified_under_q16": (analytical_with_q20_in < contract) and (max_emp_err < contract),
    }


# ---------------------------------------------------------------------------
# 7. Built-In Self-Test CLI
# ---------------------------------------------------------------------------

def _run_selftest() -> None:
    # 1. Exact accumulator width tightness check
    for k in (1, 2, 3, 4, 7, 8, 128, 1024, 4096, 14336):
        cert = certify_accumulator_width(k, slices_x=1, slices_w=1, encoding=SliceEncoding.TC)
        expected = int_floor_log2(k) + 8
        assert cert.min_width_monolithic == expected
        assert cert.tightness_witness_val <= (1 << (expected - 1)) - 1
        assert cert.tightness_witness_val > (1 << (expected - 2)) - 1

    # 2. Directed rounding underflow & overflow guards
    assert f64_mul_up(DBL_MIN_SUBNORMAL, 0.5) == DBL_MIN_SUBNORMAL
    assert f64_ldexp_up(DBL_MIN_SUBNORMAL, -1) == DBL_MIN_SUBNORMAL
    assert f64_mul_dn(DBL_MAX, 2.0) == DBL_MAX

    # 3. tau*(K, L_act) width < 1e-21 even at K=4, L_act=1 and K=2^23, L_act=1
    for k_t in (2, 4, 640, 2560, 1 << 23):
        lo, hi = tau_star_interval(k_t, 1)
        assert float(hi - lo) < 1e-21

    # 4. Multi-op graph synthesis + independent certificate verification
    g = TensorGraph("selftest_mlp")
    g.add_node(TensorNode("x", OpKind.INPUT, (1, 128), mag_bound=Fraction(1), exp_range=ExponentRange(-4, 2), fixed_slices=2))
    g.add_node(TensorNode("w1", OpKind.WEIGHT, (256, 128), mag_bound=Fraction(1), exp_range=ExponentRange(-4, 2)))
    g.add_node(TensorNode("h1", OpKind.MATMUL, (1, 256), ("x", "w1"), k_dim=128, out_dim=256, q32_groups=1))
    g.add_node(TensorNode("a1", OpKind.ACTIVATION, (1, 256), ("h1",), activation_kind="silu"))
    g.add_node(TensorNode("rq", OpKind.REQUANTIZE, (1, 256), ("a1",), exp_range=ExponentRange(-4, 2)))
    g.add_node(TensorNode("w2", OpKind.WEIGHT, (128, 256), mag_bound=Fraction(1), exp_range=ExponentRange(-4, 2)))
    g.add_node(TensorNode("y", OpKind.MATMUL, (1, 128), ("rq", "w2"), k_dim=256, out_dim=128, q32_groups=2), is_output=True)

    cert = synthesize_slices(g, budget_rel=Fraction(2, 100), mode=PrecisionMode.WORST_CASE, exact_bnb_max_vars=4)
    assert cert.certified and cert.all_outward_ge_exact and cert.all_rep_invariants_ok and cert.all_q32_certified, cert.diagnostics
    ok_v, msg_v = verify_certificate(g, cert.to_dict())
    assert ok_v, msg_v
    tampered = cert.to_dict()
    tampered["slice_assignment"]["w1"] = 1
    ok_bad, _ = verify_certificate(g, tampered)
    assert not ok_bad
    print(
        f"[BitPlane-Type SELFTEST PASS] slices={cert.slice_assignment} | "
        f"env_err_out={cert.end_to_end_env_err_outward:.6e} <= 2.00e-02 | "
        f"max_acc_bits={cert.max_accumulator_bits} | sha256={cert.certificate_sha256[:12]}"
    )


if __name__ == "__main__":
    _run_selftest()
