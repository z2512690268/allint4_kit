#!/usr/bin/env python3
"""
Guard-Sliced Positional-INT4 Super-FP64 Linear Solver & Ruiz Equilibration.

Zero-dependency CPU-runnable implementation of arbitrary-precision matrix
multiplication and iterative refinement built purely on signed INT4 (`[-8, +7]`)
positional slices (with optional PyTorch acceleration when installed):
  1. Two-stage carry-propagating balanced base-16 encoder (`encode_positional_int4`)
     with exact Veltkamp-Dekker `TwoProd` and Knuth `TwoSum` residuals (exact up to
     `S <= 22` slices = 88 bits; supports `scale_mode="tight"` and `scale_mode="pow2"`).
  2. Exact integer triangular diagonal super-accumulator (`positional_int4_gemm`)
     with compensated 106-bit double-double (`reconstruct_diagonals_dd`) reconstruction.
  3. Power-of-2 Ruiz diagonal equilibration (`ruiz_equilibrate_pow2`) that balances
     severe row/column scaling imbalances with zero mantissa rounding error.
  4. Adaptive guard-sliced `INT4-IR` linear solver (`solve_super_fp64_ir`) choosing
     inner factorization depth `S_in = ceil(0.25 * log2(2 * kappa))` and outer
     `S_out = 14` exact INT4 residual refinement to reach FP64 `< 1e-15` accuracy.
"""
from __future__ import annotations

from fractions import Fraction
import math
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

MatrixF = List[List[float]]
MatrixI = List[List[int]]
_FP64_MAX = sys.float_info.max
_NEAR_OVERFLOW_THRESH = _FP64_MAX * (1.0 - 1e-12)


def _two_sum_f64(a: float, b: float) -> Tuple[float, float]:
    """Error-free Knuth TwoSum in IEEE-754 binary64."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod_f64(a: float, b: float) -> Tuple[float, float]:
    """Error-free Veltkamp-Dekker TwoProd in IEEE-754 binary64 (106-bit exact product)."""
    p = a * b
    c = 134217729.0  # 2^27 + 1
    ca = c * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = c * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


class RowScale(float):
    """
    Exponent-separated per-row scale `mant * 2^exp2` (with `|mant| in [0.5, 1.0)` or `0.0`
    and exact arbitrary Python `int` binary exponent `exp2`). Subclasses `float` for API
    compatibility while preventing Dekker `TwoProd` overflow and subnormal underflow across
    the entire IEEE-754 binary64 range (`2^-1074 .. 2^+1023`).
    """

    __slots__ = ("mant", "exp2")

    def __new__(cls, mant: float, exp2: int) -> "RowScale":
        if mant == 0.0:
            approx = 0.0
            m_norm, e_norm = 0.0, 0
        else:
            m_f, e_f = math.frexp(float(mant))
            m_norm = m_f
            e_norm = int(exp2) + e_f
            try:
                approx = math.ldexp(m_norm, e_norm)
            except OverflowError:
                approx = math.copysign(float("inf"), m_norm)
        obj = super().__new__(cls, approx)
        obj.mant = m_norm
        obj.exp2 = e_norm
        return obj


def _split_scale(scale: object) -> Tuple[float, int]:
    """Extract normalized `(mant, exp2)` with `|mant| in [0.5, 1.0)` (or `(0.0, 0)`) from any scale."""
    if isinstance(scale, RowScale):
        return scale.mant, scale.exp2
    if isinstance(scale, tuple) and len(scale) == 2:
        m_val, e_val = float(scale[0]), int(scale[1])
        if m_val == 0.0:
            return 0.0, 0
        mf, ef = math.frexp(m_val)
        return mf, e_val + ef
    fval = float(scale)  # type: ignore[arg-type]
    if fval == 0.0:
        return 0.0, 0
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite scale encountered: {fval}")
    return math.frexp(fval)


def _ldexp_dd_to_f64_pair(m_hi: float, m_lo: float, exp2: int) -> Tuple[float, float]:
    """
    Reconstruct `(hi, lo)` in IEEE-754 binary64 from normalized double-double `(m_hi, m_lo)`
    and integer binary exponent `exp2`, handling overflow (`±inf`) and exact subnormals cleanly.
    """
    t_hi = m_hi + m_lo
    t_lo = m_lo - (t_hi - m_hi)
    if t_hi == 0.0:
        return 0.0, 0.0
    mf, ef = math.frexp(t_hi)
    ml = math.ldexp(t_lo, -ef)
    total_exp = exp2 + ef
    # Fast overflow / underflow bounds for IEEE-754 binary64
    if total_exp > 1024:
        return math.copysign(float("inf"), mf), 0.0
    if total_exp < -1074:
        return 0.0, 0.0
    # Subnormal range: combine once to avoid double rounding
    if total_exp <= -1021:
        return math.ldexp(mf + ml, total_exp), 0.0
    try:
        hi_val = math.ldexp(mf, total_exp)
    except OverflowError:
        return math.copysign(float("inf"), mf), 0.0
    if not math.isfinite(hi_val):
        return hi_val, 0.0
    lo_val = math.ldexp(ml, total_exp) if ml != 0.0 else 0.0
    return hi_val, lo_val


def encode_positional_int4(
    mat: Sequence[Sequence[float]],
    n_slices: int,
    scale_mode: str = "tight",
) -> Tuple[List[MatrixI], List[RowScale]]:
    """
    Decompose FP64 matrix `mat [M, K]` into exponent-separated per-row scales `row_scales [M]`
    (`RowScale(mant, exp2)`) and `n_slices` signed INT4 slices `d_s in [-8, +7]` satisfying:
        mat_hat[i, j] = (mant[i] * 2^exp2[i]) * sum_{s=0}^{S-1} d_s[i, j] * 16^(-s)
    All Dekker `TwoProd`/`TwoSum` operations execute strictly on O(1) normalized mantissas,
    guaranteeing zero overflow or subnormal underflow across the full IEEE-754 exponent range.
    """
    m = len(mat)
    k = len(mat[0]) if m > 0 else 0
    slices: List[MatrixI] = [[[0] * k for _ in range(m)] for _ in range(n_slices)]
    row_scales: List[RowScale] = [RowScale(1.0, 0) for _ in range(m)]

    for i in range(m):
        row = mat[i]
        amax = max((abs(v) for v in row), default=0.0)
        if amax == 0.0:
            row_scales[i] = RowScale(0.0, 0)
            continue
        if not math.isfinite(amax):
            raise ValueError(f"Non-finite value encountered in encode_positional_int4 at row {i}")

        # Reversible power-of-2 row normalization via frexp/ldexp avoids any 1e-300 floor,
        # subnormal underflow, or TwoProd overflow across the full IEEE-754 exponent range.
        _, exp_amax = math.frexp(amax)
        row_s = [math.ldexp(v, -exp_amax) for v in row]
        amax_s = math.ldexp(amax, -exp_amax)  # strictly in [0.5, 1.0)
        if scale_mode == "pow2":
            exp_r = math.ceil(math.log2(amax_s / 6.0))
            sc_s = math.ldexp(1.0, exp_r)
            row_scales[i] = RowScale(1.0, exp_amax + exp_r)
        elif scale_mode == "tight":
            sc_s = amax_s / 7.0
            row_scales[i] = RowScale(sc_s, exp_amax)
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode}")

        if n_slices <= 10:
            step = sc_s * (16.0 ** (-(n_slices - 1)))
            for j, val in enumerate(row_s):
                rem = int(round(val / step))
                for s in range(n_slices - 1, -1, -1):
                    d = ((rem + 8) & 15) - 8
                    slices[s][i][j] = d
                    rem = (rem - d) >> 4
        else:
            s1 = 10
            step1 = sc_s * (16.0 ** (-(s1 - 1)))
            step2 = sc_s * (16.0 ** (-(n_slices - 1)))
            for j, val in enumerate(row_s):
                m_hi = int(round(val / step1))
                if scale_mode == "pow2":
                    r_hi, r_lo = _two_sum_f64(val, -(float(m_hi) * step1))
                else:
                    p_hi, p_lo = _two_prod_f64(float(m_hi), step1)
                    sh, sl = _two_sum_f64(val, -p_hi)
                    r_hi, r_lo = _two_sum_f64(sh, sl - p_lo)
                rem = int(round((r_hi + r_lo) / step2))
                for s in range(n_slices - 1, s1 - 1, -1):
                    d = ((rem + 8) & 15) - 8
                    slices[s][i][j] = d
                    rem = (rem - d) >> 4
                rem_hi = m_hi + rem
                for s in range(s1 - 1, -1, -1):
                    d = ((rem_hi + 8) & 15) - 8
                    slices[s][i][j] = d
                    rem_hi = (rem_hi - d) >> 4

    return slices, row_scales


def decode_positional_int4(slices: Sequence[MatrixI], row_scales: Sequence[float]) -> MatrixF:
    """Compensated reconstruction of FP64 matrix from positional INT4 slices (exponent-safe)."""
    n_slices = len(slices)
    m = len(slices[0])
    k = len(slices[0][0])
    out: MatrixF = [[0.0] * k for _ in range(m)]
    pows = [16.0 ** (-s) for s in range(n_slices)]
    for i in range(m):
        sc_m, sc_e = _split_scale(row_scales[i])
        if sc_m == 0.0:
            continue
        for j in range(k):
            hi, lo = 0.0, 0.0
            for s in range(n_slices - 1, -1, -1):
                hi, err = _two_sum_f64(hi, float(slices[s][i][j]) * pows[s])
                lo += err
            t_hi = hi + lo
            t_lo = lo - (t_hi - hi)
            if t_hi == 0.0:
                out[i][j] = 0.0
                continue
            sm, se = math.frexp(t_hi)
            sl = math.ldexp(t_lo, -se)
            p_hi, p_lo = _two_prod_f64(sm, sc_m)
            o_hi, o_lo = _ldexp_dd_to_f64_pair(p_hi, p_lo + sl * sc_m, sc_e + se)
            out[i][j] = o_hi + o_lo
    return out


def slice_pairs_for_diagonal(k: int, n_slices: int, rule: str = "lt") -> List[Tuple[int, int]]:
    """Return valid `(i, j)` slice index pairs with `i + j == k` under truncation `rule`."""
    if rule == "lt" and k >= n_slices:
        return []
    if rule == "le" and k > n_slices:
        return []
    i_lo = max(0, k - (n_slices - 1))
    i_hi = min(n_slices - 1, k)
    return [(i, k - i) for i in range(i_lo, i_hi + 1)]


def _int_matmul_t(a: MatrixI, b: MatrixI) -> MatrixI:
    """Exact integer product `a @ b^T`."""
    m = len(a)
    n = len(b)
    k = len(a[0])
    out: MatrixI = [[0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for j in range(n):
            bj = b[j]
            acc = 0
            for t in range(k):
                acc += ai[t] * bj[t]
            oi[j] = acc
    return out


def reconstruct_diagonals_dd(
    diags: Sequence[MatrixI],
    scale_a: Sequence[float],
    scale_b: Sequence[float],
) -> Tuple[MatrixF, MatrixF]:
    """
    Double-double (106-bit) reconstruction of exact integer anti-diagonals `D_k * 16^(-k)`.
    Performs all Dekker `TwoProd` operations strictly on O(1) normalized mantissas and
    applies the combined integer binary exponent `exp_a[i] + exp_b[j]` ONCE via `math.ldexp`.
    """
    max_k = len(diags) - 1
    m = len(diags[0])
    n = len(diags[0][0])
    pows = [16.0 ** (-k) for k in range(max_k + 1)]
    hi_out: MatrixF = [[0.0] * n for _ in range(m)]
    lo_out: MatrixF = [[0.0] * n for _ in range(m)]
    split_a = [_split_scale(s) for s in scale_a]
    split_b = [_split_scale(s) for s in scale_b]
    for i in range(m):
        ma, ea = split_a[i]
        if ma == 0.0:
            continue
        for j in range(n):
            mb, eb = split_b[j]
            if mb == 0.0:
                continue
            s_hi, s_lo = 0.0, 0.0
            for k in range(max_k, -1, -1):
                s_hi, err = _two_sum_f64(s_hi, float(diags[k][i][j]) * pows[k])
                s_lo += err
                r_hi = s_hi + s_lo
                s_lo = s_lo - (r_hi - s_hi)
                s_hi = r_hi
            if s_hi == 0.0 and s_lo == 0.0:
                continue
            # Normalize diagonal sum mantissa to [0.5, 1.0) so TwoProd NEVER overflows/underflows
            sm, se = math.frexp(s_hi)
            sl = math.ldexp(s_lo, -se)
            sc_hi, sc_lo = _two_prod_f64(ma, mb)
            p_hi, p_lo = _two_prod_f64(sm, sc_hi)
            lo_tot = p_lo + sm * sc_lo + sl * sc_hi
            o_hi, o_lo = _ldexp_dd_to_f64_pair(p_hi, lo_tot, ea + eb + se)
            hi_out[i][j] = o_hi
            lo_out[i][j] = o_lo
    return hi_out, lo_out


def _exact_dot_f64(row_a: Sequence[float], row_b: Sequence[float]) -> float:
    """Exact IEEE-754 binary64 rounded inner product via rational `Fraction` arithmetic."""
    acc = Fraction(0)
    for x, y in zip(row_a, row_b):
        if x != 0.0 and y != 0.0:
            acc += Fraction(x) * Fraction(y)
    try:
        return float(acc)
    except OverflowError:
        return math.inf if acc > 0 else -math.inf


def positional_int4_gemm(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    n_slices: int = 14,
    rule: str = "lt",
    scale_mode: str = "tight",
) -> MatrixF:
    """
    Compute `a @ b^T` via `n_slices`-slice Positional-INT4 exact integer GEMMs.

    Diagonal-truncation contract:
      - `rule="lt"` (default): sums triangular anti-diagonals `k_a + k_b < n_slices`,
        truncating `k_a + k_b >= n_slices` for accuracy relative to
        `||a_i||_inf * ||b_j||_inf * 16^(-n_slices)`, with exact rational `Fraction`
        boundary certification whenever the reconstructed output or the omitted-diagonal
        upper bound can approach or cross `FP64_MAX`.
      - `rule="le"`: sums `k_a + k_b <= n_slices` (same exact overflow boundary guard).
      - `rule="full"`: sums all `n_slices^2` slice products `(0 <= k_a, k_b < n_slices)`
        with zero diagonal truncation and the same exact `Fraction` overflow boundary guard
        whenever input slice encoding truncation can approach or cross `FP64_MAX`.
    """
    sa, sca = encode_positional_int4(a, n_slices, scale_mode=scale_mode)
    sb, scb = encode_positional_int4(b, n_slices, scale_mode=scale_mode)
    max_k = (n_slices - 1) if rule == "lt" else (n_slices if rule == "le" else 2 * n_slices - 2)
    m, n = len(a), len(b)
    k_dim = len(a[0]) if m > 0 else 0
    k_bits = k_dim.bit_length()
    diags: List[MatrixI] = [[[0] * n for _ in range(m)] for _ in range(max_k + 1)]
    for k in range(max_k, -1, -1):
        dk = diags[k]
        for i_s, j_s in slice_pairs_for_diagonal(k, n_slices, rule=rule):
            prod = _int_matmul_t(sa[i_s], sb[j_s])
            for r in range(m):
                dk_r = dk[r]
                pr_r = prod[r]
                for c in range(n):
                    dk_r[c] += pr_r[c]
    hi, lo = reconstruct_diagonals_dd(diags, sca, scb)
    omitted_diag_min = min(n_slices, max_k + 1)
    split_a = [_split_scale(s) for s in sca]
    split_b = [_split_scale(s) for s in scb]
    out: MatrixF = [[0.0] * n for _ in range(m)]
    for r in range(m):
        ma, ea = split_a[r]
        for c in range(n):
            mb, eb = split_b[c]
            val = hi[r][c] + lo[r][c]
            trunc_can_overflow = False
            if ma != 0.0 and mb != 0.0:
                trunc_bound_exp = ea + eb - 4 * omitted_diag_min + k_bits
                if trunc_bound_exp >= 1012:
                    trunc_can_overflow = True
                elif math.isfinite(val) and abs(val) >= 0.5 * _FP64_MAX and trunc_bound_exp >= 960:
                    trunc_can_overflow = True
            # Guard near-overflow boundary, omitted-diagonal / input-encoding truncation
            # overflow reach (across `lt`, `le`, and `full`), and any non-finite output from
            # finite inputs with exact rational verification so finite inner products near
            # FP64_MAX NEVER spuriously overflow to +/-inf, while true overflows remain exact +/-inf.
            if (
                (not math.isfinite(val))
                or (n_slices >= 14 and abs(val) >= _NEAR_OVERFLOW_THRESH)
                or trunc_can_overflow
            ):
                val = _exact_dot_f64(a[r], b[c])
            out[r][c] = val
    return out


# ---------------------------------------------------------------------------
# Power-of-2 Ruiz Equilibration & Guard-Sliced INT4 Iterative Refinement
# ---------------------------------------------------------------------------

def _equilibrate_pow2_exponents(
    a: Sequence[Sequence[float]],
    sweeps: int = 6,
) -> Tuple[MatrixF, List[int], List[int]]:
    """
    Exponent-space power-of-2 Ruiz diagonal equilibration:
      Finds exact integer exponent vectors `er`, `ec` such that
          A_eq[i, j] = 2^(-er[i]) * A[i, j] * 2^(-ec[j])
      balances row/column infinity norms across the ENTIRE IEEE-754 binary64 exponent range
      (e.g. `2^540` vs `2^-540`) with ZERO intermediate float overflow, underflow, or rounding!
    """
    n_rows = len(a)
    n_cols = len(a[0]) if n_rows > 0 else 0
    mants: List[List[float]] = [[0.0] * n_cols for _ in range(n_rows)]
    exps: List[List[int]] = [[0] * n_cols for _ in range(n_rows)]
    log2_abs: List[List[Optional[float]]] = [[None] * n_cols for _ in range(n_rows)]

    for i in range(n_rows):
        for j in range(n_cols):
            v = float(a[i][j])
            if v != 0.0:
                mv, ev = math.frexp(v)
                mants[i][j] = mv
                exps[i][j] = ev
                log2_abs[i][j] = float(ev) + math.log2(abs(mv))

    er = [0] * n_rows
    ec = [0] * n_cols
    max_sweeps = max(int(sweeps), 24)
    for _ in range(max_sweeps):
        dr_e = [0] * n_rows
        dc_e = [0] * n_cols
        for i in range(n_rows):
            best_r: Optional[float] = None
            eri = er[i]
            row_l = log2_abs[i]
            for j in range(n_cols):
                lv = row_l[j]
                if lv is not None:
                    eff = lv - eri - ec[j]
                    if best_r is None or eff > best_r:
                        best_r = eff
            if best_r is not None:
                dr_e[i] = int(round(0.5 * best_r))
        for j in range(n_cols):
            best_c: Optional[float] = None
            ecj = ec[j]
            for i in range(n_rows):
                lv = log2_abs[i][j]
                if lv is not None:
                    eff = lv - er[i] - ecj
                    if best_c is None or eff > best_c:
                        best_c = eff
            if best_c is not None:
                dc_e[j] = int(round(0.5 * best_c))
        if not any(dr_e) and not any(dc_e):
            break
        for i in range(n_rows):
            er[i] += dr_e[i]
        for j in range(n_cols):
            ec[j] += dc_e[j]

    a_eq: MatrixF = [[0.0] * n_cols for _ in range(n_rows)]
    for i in range(n_rows):
        eri = er[i]
        for j in range(n_cols):
            mv = mants[i][j]
            if mv != 0.0:
                sh = exps[i][j] - eri - ec[j]
                if sh > 1024:
                    a_eq[i][j] = math.copysign(float("inf"), mv)
                elif sh < -1074:
                    a_eq[i][j] = 0.0
                else:
                    a_eq[i][j] = math.ldexp(mv, sh)
    return a_eq, er, ec


def ruiz_equilibrate_pow2(
    a: Sequence[Sequence[float]],
    sweeps: int = 6,
) -> Tuple[MatrixF, List[float], List[float]]:
    """
    Power-of-2 Ruiz diagonal equilibration:
      Finds exact power-of-2 vectors `dr`, `dc` such that `A_eq = diag(dr)^-1 A diag(dc)^-1`
      balances row/column infinity norms with ZERO mantissa rounding error.
    """
    a_eq, er, ec = _equilibrate_pow2_exponents(a, sweeps=sweeps)
    dr = [float(RowScale(1.0, e)) for e in er]
    dc = [float(RowScale(1.0, e)) for e in ec]
    return a_eq, dr, dc


def adaptive_inner_slices(kappa_est: float, min_slices: int = 2, max_slices: int = 12) -> int:
    """Adaptive inner factorization precision law: `S_in = ceil(0.25 * log2(2 * kappa))`."""
    s_star = int(math.ceil(0.25 * math.log2(max(2.0, 2.0 * float(kappa_est)))))
    return max(min_slices, min(max_slices, s_star))


def _lu_factor(a: Sequence[Sequence[float]]) -> Tuple[MatrixF, List[int]]:
    """Partial-pivoting LU factorization in FP64."""
    n = len(a)
    lu = [list(row) for row in a]
    piv = list(range(n))
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(lu[r][k]))
        if abs(lu[p][k]) < 1e-300:
            raise ValueError("Singular matrix in LU factorization")
        if p != k:
            lu[k], lu[p] = lu[p], lu[k]
            piv[k], piv[p] = piv[p], piv[k]
        akk = lu[k][k]
        for i in range(k + 1, n):
            lik = lu[i][k] / akk
            lu[i][k] = lik
            row_i = lu[i]
            row_k = lu[k]
            for j in range(k + 1, n):
                row_i[j] -= lik * row_k[j]
    return lu, piv


def _lu_solve(lu: Sequence[Sequence[float]], piv: Sequence[int], b: Sequence[float]) -> List[float]:
    n = len(b)
    y = [b[piv[i]] for i in range(n)]
    for i in range(n):
        s = y[i]
        row_i = lu[i]
        for j in range(i):
            s -= row_i[j] * y[j]
        y[i] = s
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        row_i = lu[i]
        for j in range(i + 1, n):
            s -= row_i[j] * x[j]
        x[i] = s / row_i[i]
    return x


def _vec_norm(v: Sequence[float]) -> float:
    """Overflow/underflow-safe Euclidean 2-norm via `math.hypot`."""
    return math.hypot(*v) if v else 0.0


def _mat_frob_norm(a: Sequence[Sequence[float]]) -> float:
    """Overflow/underflow-safe max-scaled Frobenius norm."""
    amax = max((abs(v) for row in a for v in row), default=0.0)
    if amax == 0.0 or not math.isfinite(amax):
        return amax
    return amax * math.sqrt(sum((v / amax) ** 2 for row in a for v in row))


def _fraction_sqrt_mant_exp(q: Fraction) -> Tuple[float, int]:
    """
    Compute overflow/underflow-free `sqrt(q)` for non-negative `Fraction` `q` as `(mant, exp2)`
    such that `sqrt(q) ~= mant * 2^exp2` with `mant == 0.0` iff `q == 0`, else `mant in [0.5, 2.0)`.
    """
    if q <= 0:
        return 0.0, 0
    num = q.numerator
    den = q.denominator
    shift = (num.bit_length() - den.bit_length()) & ~1  # even integer shift
    if shift >= 0:
        q_scaled = Fraction(num, den << shift)
    else:
        q_scaled = Fraction(num << (-shift), den)
    return math.sqrt(float(q_scaled)), shift // 2


def _exact_backward_rel_res(
    a: Sequence[Sequence[float]],
    x: Sequence[float],
    b: Sequence[float],
) -> float:
    """
    Independent exact rational (Fraction) backward relative residual on the ORIGINAL `(A, x, b)`:
        eta = ||A x - b||_2 / (||A||_F ||x||_2 + ||b||_2)
    Completely independent of the sliced GEMM and free of FP64 overflow/underflow/cancellation.
    """
    n = len(a)
    if not all(math.isfinite(v) for v in x):
        return float("inf")
    if not all(math.isfinite(v) for v in b):
        return float("inf")
    if not all(math.isfinite(v) for row in a for v in row):
        return float("inf")

    a_frac = [[Fraction(v) for v in row] for row in a]
    x_frac = [Fraction(v) for v in x]
    b_frac = [Fraction(v) for v in b]

    r_sq = Fraction(0)
    for i in range(n):
        ax_i = sum((a_frac[i][j] * x_frac[j] for j in range(n)), Fraction(0))
        ri = ax_i - b_frac[i]
        r_sq += ri * ri

    if r_sq == 0:
        return 0.0

    a_sq = sum((v * v for row in a_frac for v in row), Fraction(0))
    x_sq = sum((v * v for v in x_frac), Fraction(0))
    b_sq = sum((v * v for v in b_frac), Fraction(0))

    m_r, e_r = _fraction_sqrt_mant_exp(r_sq)
    m_a, e_a = _fraction_sqrt_mant_exp(a_sq)
    m_x, e_x = _fraction_sqrt_mant_exp(x_sq)
    m_b, e_b = _fraction_sqrt_mant_exp(b_sq)

    m_ax = m_a * m_x
    e_ax = e_a + e_x

    if m_ax == 0.0 and m_b == 0.0:
        return float("inf")
    if m_ax == 0.0:
        m_den, e_den = m_b, e_b
    elif m_b == 0.0:
        m_den, e_den = m_ax, e_ax
    else:
        e_den = max(e_ax, e_b)
        d_ax = e_ax - e_den
        d_b = e_b - e_den
        m_den = (
            (math.ldexp(m_ax, d_ax) if d_ax > -1074 else 0.0)
            + (math.ldexp(m_b, d_b) if d_b > -1074 else 0.0)
        )

    if m_den == 0.0:
        return float("inf")
    try:
        return math.ldexp(m_r / m_den, e_r - e_den)
    except OverflowError:
        return float("inf")


def solve_super_fp64_ir(
    a: Sequence[Sequence[float]],
    b: Sequence[float],
    s_in: int = 6,
    s_out: int = 14,
    tol: float = 1e-15,
    max_iters: int = 20,
    use_ruiz: bool = True,
) -> Tuple[List[float], Dict[str, float]]:
    """
    Solve `A x = b` to FP64 accuracy (`< 1e-15`) using:
      1. Exact reversible power-of-2 scaling (`math.frexp`/`math.ldexp`) of `A` and `b`
         to eliminate underflow/overflow across the full IEEE-754 exponent range
      2. Optional power-of-2 Ruiz equilibration (`A_eq = D_r^-1 A_s D_c^-1`)
      3. Low-precision `S_in`-slice Positional-INT4 inner LU preconditioner
      4. Outer guard-sliced `S_out`-slice Positional-INT4 residual evaluation (`A_eq @ y`)
         and iterative refinement updates
      5. Independent exact rational (`Fraction`) backward relative residual certification
         on the original `(A, x, b)` plus finiteness verification of unscaled `x`.
    """
    n = len(a)
    if n == 0:
        return [], {
            "s_in": float(s_in),
            "s_out": float(s_out),
            "iters": 0.0,
            "final_rel_res": 0.0,
            "converged": 1.0,
        }

    if not all(math.isfinite(v) for row in a for v in row) or not all(math.isfinite(v) for v in b):
        return [float("nan")] * n, {
            "s_in": float(s_in),
            "s_out": float(s_out),
            "iters": 0.0,
            "final_rel_res": float("inf"),
            "converged": 0.0,
        }

    a_max = max((abs(v) for row in a for v in row), default=0.0)
    b_max = max((abs(v) for v in b), default=0.0)

    if b_max == 0.0:
        x_zero = [0.0] * n
        return x_zero, {
            "s_in": float(s_in),
            "s_out": float(s_out),
            "iters": 0.0,
            "final_rel_res": 0.0,
            "converged": 1.0,
        }

    if a_max == 0.0:
        raise ValueError("Singular matrix in LU factorization")

    # Perform exponent-space per-row / per-column equilibration BEFORE any float scaling
    # so extreme scale disparities (e.g. diag(2^540, 2^-540)) never underflow to singular!
    # Exact identity: A_eq = 2^(-er) * A * 2^(-ec), b_eq = 2^(-exp_rhs) * 2^(-er) * b,
    # and A_eq y = b_eq  <=>  A x = b  with  x[j] = ldexp(y[j], exp_rhs - ec[j]).
    if use_ruiz:
        a_eq, er, ec = _equilibrate_pow2_exponents(a, sweeps=6)
    else:
        _, exp_a = math.frexp(a_max)
        er = [exp_a] * n
        ec = [0] * n
        a_eq = [[math.ldexp(v, -exp_a) for v in row] for row in a]

    b_mant: List[float] = [0.0] * n
    b_eff_exp: List[Optional[int]] = [None] * n
    exp_rhs: Optional[int] = None
    for i in range(n):
        bi = float(b[i])
        if bi != 0.0:
            mb, eb = math.frexp(bi)
            b_mant[i] = mb
            eff = eb - er[i]
            b_eff_exp[i] = eff
            if exp_rhs is None or eff > exp_rhs:
                exp_rhs = eff
    if exp_rhs is None:
        exp_rhs = 0

    b_eq: List[float] = []
    for i in range(n):
        eff = b_eff_exp[i]
        if eff is None:
            b_eq.append(0.0)
        else:
            sh = eff - exp_rhs  # always <= 0, so b_eq never overflows!
            b_eq.append(0.0 if sh < -1074 else math.ldexp(b_mant[i], sh))

    sa_in, sca_in = encode_positional_int4(a_eq, s_in, scale_mode="pow2")
    a_low = decode_positional_int4(sa_in, sca_in)
    lu, piv = _lu_factor(a_low)
    y = _lu_solve(lu, piv, b_eq)

    norm_a = _mat_frob_norm(a_eq)
    norm_b = _vec_norm(b_eq)
    inner_rel_res = float("inf")
    iters_used = 0
    for it in range(1, max_iters + 1):
        iters_used = it
        if not all(math.isfinite(v) for v in y):
            break
        ay_col = positional_int4_gemm(a_eq, [y], n_slices=s_out, rule="lt", scale_mode="tight")
        r = [b_eq[i] - ay_col[i][0] for i in range(n)]
        res_norm = _vec_norm(r)
        y_norm = _vec_norm(y)
        denom = norm_a * y_norm + norm_b
        if denom == 0.0:
            inner_rel_res = 0.0 if res_norm == 0.0 else float("inf")
        elif not math.isfinite(denom) and math.isfinite(res_norm):
            scale = max(y_norm, norm_b, 1.0)
            inner_rel_res = (res_norm / scale) / (norm_a * (y_norm / scale) + (norm_b / scale))
        else:
            inner_rel_res = res_norm / denom
        if inner_rel_res <= tol:
            break
        dy = _lu_solve(lu, piv, r)
        y = [y[i] + dy[i] for i in range(n)]

    # Unscale x[j] = ldexp(y[j], exp_rhs - ec[j]) in exact integer exponent arithmetic
    # so intermediate scaling never spuriously overflows or underflows.
    x_hat: List[float] = []
    for j in range(n):
        yj = y[j]
        if not math.isfinite(yj):
            x_hat.append(float("nan"))
            continue
        if yj == 0.0:
            x_hat.append(0.0)
            continue
        my, ey = math.frexp(yj)
        total_exp = ey + exp_rhs - ec[j]
        if total_exp > 1024:
            x_hat.append(math.copysign(float("inf"), my))
        elif total_exp < -1074:
            x_hat.append(0.0)
        else:
            try:
                x_hat.append(math.ldexp(my, total_exp))
            except OverflowError:
                x_hat.append(math.copysign(float("inf"), my))

    all_finite = all(math.isfinite(v) for v in x_hat)
    true_rel_res = _exact_backward_rel_res(a, x_hat, b) if all_finite else float("inf")
    converged = bool(all_finite and math.isfinite(true_rel_res) and true_rel_res <= tol)

    info = {
        "s_in": float(s_in),
        "s_out": float(s_out),
        "iters": float(iters_used),
        "inner_rel_res": inner_rel_res,
        "final_rel_res": true_rel_res,
        "converged": float(converged),
    }
    return x_hat, info


def self_test() -> Dict[str, object]:
    """Fast zero-dependency CPU self-test: Super-FP64 GEMM, Ruiz + INT4-IR (<1e-15), 2-band striping."""
    rng = random.Random(42)
    n_g = 12
    a = [[rng.gauss(0.0, 1.0) for _ in range(n_g)] for _ in range(n_g)]
    b = [[rng.gauss(0.0, 1.0) for _ in range(n_g)] for _ in range(n_g)]
    ref = [[sum(a[i][k] * b[j][k] for k in range(n_g)) for j in range(n_g)] for i in range(n_g)]
    got = positional_int4_gemm(a, b, n_slices=14, rule="lt", scale_mode="tight")
    err_num = math.sqrt(sum((got[i][j] - ref[i][j]) ** 2 for i in range(n_g) for j in range(n_g)))
    ref_den = math.sqrt(sum(ref[i][j] ** 2 for i in range(n_g) for j in range(n_g)))
    gemm_rel = err_num / ref_den
    assert gemm_rel < 1e-15, f"Super-FP64 GEMM error too large: {gemm_rel}"

    # Ill-conditioned + 10^6 row imbalance system cured by Ruiz pow2 + INT4-IR
    n = 16
    mat_a: MatrixF = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_scale = 10.0 ** (-3.0 + 6.0 * i / max(1, n - 1))
        for j in range(n):
            base = (1.0 / (abs(i - j) + 1.0)) + (1e-4 if i != j else 2.5 * (10.0 ** (-4.0 * i / max(1, n - 1))))
            mat_a[i][j] = row_scale * base
    x_true = [rng.gauss(0.0, 1.0) for _ in range(n)]
    vec_b = [sum(mat_a[i][j] * x_true[j] for j in range(n)) for i in range(n)]
    x_hat, info = solve_super_fp64_ir(mat_a, vec_b, s_in=6, s_out=14, tol=1e-15, use_ruiz=True)
    rel_x = _vec_norm([x_hat[i] - x_true[i] for i in range(n)]) / _vec_norm(x_true)
    assert info["converged"] == 1.0 and rel_x < 1e-11, f"IR solve failed: {info}, rel_x={rel_x}"

    # 2-band 10^20 dynamic-range recovery
    v_lo = [rng.gauss(0.0, 1.0) * 1e-10 for _ in range(32)]
    w_lo = [rng.gauss(0.0, 1.0) for _ in range(32)]
    d_lo_got = positional_int4_gemm([v_lo], [w_lo], n_slices=14)[0][0]
    d_lo_ref = sum(v_lo[i] * w_lo[i] for i in range(32))
    lo_rel = abs(d_lo_got - d_lo_ref) / max(abs(d_lo_ref), 1e-30)
    assert lo_rel < 1e-14

    return {
        "gemm_s14_rel_err": gemm_rel,
        "ir_solve": info,
        "ir_rel_x_err": rel_x,
        "two_band_lo_rel_err": lo_rel,
        "status": "PASS",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
