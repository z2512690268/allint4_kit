#!/usr/bin/env python3
"""
Radix-16 Q32 `int64` Bitwise-Deterministic Contraction & Zero-Drift Replay Engine.

Zero-dependency CPU-runnable implementation of exact, reduction-order-invariant
Transformer execution primitives guaranteeing **0 IEEE-754 bit differences** between:
  - Autoregressive KV-cached decoding (`use_cache=True`, `L=1` GEMV) vs.
    uncached full-sequence prefill/learner replay (`use_cache=False`, `L=T` GEMM), AND
  - Varying batch sizes (`B=1` vs `B=4` vs arbitrary microbatching).

Key Components:
  1. `decompose_bijective_radix16` / `quant_bijective_radix16_row`: gap-free
     two's-complement radix-16 encoding (`q_0 in [-8, 7]`, `q_j in [0, 15]`).
  2. `exact_nibble_matmul_i64`: explicit 4-bit nibble-decomposed exact integer
     contraction matching direct integer matmul bit-for-bit across all codepoints.
  3. `ExactBijectiveLinear`, `ExactInt64RMSNorm`, `ExactQ30CausalAttention`, and
     `DeterministicTinyBlock`: complete zero-drift Transformer building blocks.
  4. `audit_bitwise_drift`: verifies 0 IEEE-754 `int32` bit diffs across batch
     invariance and cached-vs-uncached rollout replay.
"""
from __future__ import annotations

import random
import struct
from typing import Dict, List, Optional, Sequence, Tuple


def _f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


# Pure-integer deterministic transcendental helpers (ZERO platform libm math.sqrt / math.exp!)
_INV_LN2_Q52 = 6497320848556798  # round(2^52 / ln(2))
_LN2_TAYLOR_Q52 = (
    3121655264559839,  # ln(2) * 2^52
    1081883329047314,  # ln(2)^2 / 2! * 2^52
    249968151535648,   # ln(2)^3 / 3! * 2^52
    43316154710220,    # ln(2)^4 / 4! * 2^52
    6004896432959,     # ln(2)^5 / 5! * 2^52
    693712611520,      # ln(2)^6 / 6! * 2^52
    68692140119,       # ln(2)^7 / 7! * 2^52
    5951721869,        # ln(2)^8 / 8! * 2^52
    458380428,         # ln(2)^9 / 9! * 2^52
    31772462,          # ln(2)^10 / 10! * 2^52
    2002091,           # ln(2)^11 / 11! * 2^52
    115645,            # ln(2)^12 / 12! * 2^52
)


def _int_isqrt(n: int) -> int:
    """Exact platform-independent integer floor(sqrt(n)) via Newton iteration (zero libm)."""
    if n <= 0:
        return 0
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def _det_sqrt_f64(x: float) -> float:
    """Platform-independent deterministic sqrt(x) via exact integer isqrt (zero math.sqrt)."""
    if x <= 0.0:
        return 0.0
    # Decompose IEEE-754 binary64 bits exactly into m * 2^e with even exponent
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    exp_raw = (bits >> 52) & 0x7FF
    frac = bits & ((1 << 52) - 1)
    if exp_raw == 0:
        m = frac
        e = -1074
    else:
        m = (1 << 52) | frac
        e = exp_raw - 1075
    if (e & 1) != 0:
        m <<= 1
        e -= 1
    # Scale significand up by 2^56 so isqrt yields >54 bits of deterministic precision
    s = _int_isqrt(m << 56)
    return float(s) * (2.0 ** ((e // 2) - 28))


def _det_exp_q30_from_nonpos(x: float) -> int:
    """
    Platform-independent deterministic round(exp(x) * 2^30) for x <= 0 using pure integer
    Cody-Waite base-2 range reduction + Q52 Horner polynomial (ZERO math.exp / libm).
    """
    if x >= 0.0:
        return 1 << 30
    if x <= -22.0:
        return 0
    # Convert x to Q30 integer deterministically
    x_q30 = int(round(x * float(1 << 30)))
    # t_q52 = (x / ln2) in Q52 = (x_q30 * inv_ln2_q52) >> 30
    t_q52 = (x_q30 * _INV_LN2_Q52) >> 30
    half52 = 1 << 51
    e = (t_q52 + half52) >> 52
    u52 = t_q52 - (e << 52)  # |u| <= 1/2 in Q52
    acc = _LN2_TAYLOR_Q52[-1]
    for c in reversed(_LN2_TAYLOR_Q52[:-1]):
        acc = ((acc * u52 + half52) >> 52) + c
    p52 = (1 << 52) + ((u52 * acc + half52) >> 52)  # 2^u in Q52
    # Result = round(p52 * 2^(e - 22))
    shift = 22 - e
    if shift >= 56:
        return 0
    if shift <= 0:
        return p52 << (-shift)
    return (p52 + (1 << (shift - 1))) >> shift


def _det_silu_f32(v: float) -> float:
    """Platform-independent deterministic SiLU(v) = v / (1 + exp(-v)) with zero math.exp."""
    if v >= 22.0:
        return _f32_round(v + 0.0)
    if v <= -22.0:
        return 0.0
    if v >= 0.0:
        e_neg = float(_det_exp_q30_from_nonpos(-v)) / float(1 << 30)
        return _f32_round((v / (1.0 + e_neg)) + 0.0)
    e_pos = float(_det_exp_q30_from_nonpos(v)) / float(1 << 30)
    return _f32_round(((v * e_pos) / (1.0 + e_pos)) + 0.0)


# ---------------------------------------------------------------------------
# 1. Bijective Two's-Complement Radix-16 Decomposition & Exact int64 Matmul
# ---------------------------------------------------------------------------

def decompose_bijective_radix16_scalar(q_int: int, n_slices: int) -> List[int]:
    """
    Bijective two's-complement radix-16 decomposition into `[q_0, q_1, ..., q_{S-1}]`:
      - `q_0 in [-8, 7]` (signed MSB nibble)
      - `q_j in [0, 15]` for `j >= 1` (unsigned LSB nibbles)
    Satisfies `sum_{j=0}^{S-1} 16^(S-1-j) * q_j == q_int` identically.
    """
    rem = int(q_int)
    lows: List[int] = []
    for _ in range(n_slices - 1):
        qj = rem & 0xF
        lows.append(qj)
        rem = (rem - qj) >> 4
    lows.reverse()
    return [rem] + lows


def verify_bijective_radix16_codes() -> Dict[str, int]:
    """Exhaustively verify all 256 (S=2) + 4,096 (S=3) = 4,352 canonical codepoints."""
    checked = 0
    for s in (2, 3):
        lo, hi = -(1 << (4 * s - 1)), (1 << (4 * s - 1)) - 1
        for q in range(lo, hi + 1):
            digits = decompose_bijective_radix16_scalar(q, s)
            assert -8 <= digits[0] <= 7
            for qj in digits[1:]:
                assert 0 <= qj <= 15
            recon = 0
            for qj in digits:
                recon = recon * 16 + qj
            assert recon == q
            checked += 1
    return {"verified_codepoints": checked, "errors": 0}


def quant_bijective_radix16_row(row: Sequence[float], n_slices: int = 2) -> Tuple[List[int], float]:
    """
    Canonical per-row symmetric quantization to gap-free two's-complement radix-16:
      - `S=2`: `Q in [-127, 127]`,   `step = amax / 127`
      - `S=3`: `Q in [-2047, 2047]`, `step = amax / 2047`
    """
    qmax = float((1 << (4 * n_slices - 1)) - 1)
    amax = max(max((abs(v) for v in row), default=0.0), 1e-12)
    step = amax / qmax
    q_int = [int(round(max(-qmax, min(qmax, v / step)))) for v in row]
    return q_int, step


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _check_i64(val: int, context: str = "int64 accumulator") -> int:
    """Enforce signed 64-bit integer bounds instead of silently widening to Python bigint."""
    if val < _INT64_MIN or val > _INT64_MAX:
        raise OverflowError(
            f"{context} overflowed signed int64 range [{_INT64_MIN}, {_INT64_MAX}]: {val}"
        )
    return val


def exact_nibble_matmul_i64(qx: Sequence[Sequence[int]], qw: Sequence[Sequence[int]], n_slices: int) -> List[List[int]]:
    """
    Explicit 4-bit nibble-decomposed exact integer matrix product `qx @ qw^T`.
    Accumulates each `(nibble_a, nibble_b)` product in associative exact integer
    arithmetic with explicit signed-int64 overflow checking, making results 100%
    invariant to batching or tile reduction order.

    Every input element is explicitly cast to Python `int(...)` prior to nibble
    decomposition and multiplication so fixed-width array scalars (e.g. `np.int8`,
    `np.int64`) can never silently wrap around.

    Intermediate signed-int64 precondition:
      - Each partial nibble dot product `sum_t x_a[i, t] * w_b[j, t]`,
      - Each individual shifted nibble cross-term `dot << (4 * ((S - 1 - a) + (S - 1 - b)))`, and
      - Each running accumulator `acc[i][j]`
      must remain within signed 64-bit integer range `[-2^63, 2^63 - 1]`; otherwise
      `OverflowError` is raised. (Cancellation across distinct `(a, b)` pairs does not
      exempt an individual shifted nibble cross-term from staying within signed int64.)
    """
    m = len(qx)
    n = len(qw)
    if m == 0 or n == 0:
        return [[0] * n for _ in range(m)]
    k = len(qx[0])
    dx = [[[0] * k for _ in range(m)] for _ in range(n_slices)]
    for i in range(m):
        for t in range(k):
            digs = decompose_bijective_radix16_scalar(int(qx[i][t]), n_slices)
            for s in range(n_slices):
                dx[s][i][t] = int(digs[s])
    dw = [[[0] * k for _ in range(n)] for _ in range(n_slices)]
    for j in range(n):
        for t in range(k):
            digs = decompose_bijective_radix16_scalar(int(qw[j][t]), n_slices)
            for s in range(n_slices):
                dw[s][j][t] = int(digs[s])

    acc = [[0] * n for _ in range(m)]
    for a in range(n_slices):
        xa = dx[a]
        for b in range(n_slices):
            wb = dw[b]
            shift = 4 * ((n_slices - 1 - a) + (n_slices - 1 - b))
            for i in range(m):
                xai = xa[i]
                acci = acc[i]
                for j in range(n):
                    wbj = wb[j]
                    dot = 0
                    for t in range(k):
                        prod = int(xai[t]) * int(wbj[t])
                        _check_i64(prod, "exact_nibble_matmul_i64 partial product")
                        dot += prod
                        _check_i64(dot, "exact_nibble_matmul_i64 partial dot")
                    term = _check_i64(dot << shift, "exact_nibble_matmul_i64 shifted term")
                    acci[j] = _check_i64(acci[j] + term, "exact_nibble_matmul_i64 accumulator")
    return acc


def exact_direct_matmul_i64(qx: Sequence[Sequence[int]], qw: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    Direct exact integer product `qx @ qw^T` (reference for bitwise equality).
    Casts every element to Python `int(...)` before multiplying so fixed-width
    NumPy scalars (`np.int8`, `np.int64`, etc.) never silently wrap around, and
    checks both elementwise products and running sums against signed int64 bounds.
    """
    m, n = len(qx), len(qw)
    if m == 0 or n == 0:
        return [[0] * n for _ in range(m)]
    k = len(qx[0])
    out: List[List[int]] = [[0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            acc = 0
            for t in range(k):
                prod = int(qx[i][t]) * int(qw[j][t])
                _check_i64(prod, "exact_direct_matmul_i64 product")
                acc += prod
                _check_i64(acc, "exact_direct_matmul_i64 accumulator")
            out[i][j] = acc
    return out


# ---------------------------------------------------------------------------
# 2. Bitwise-Deterministic Transformer Building Blocks
# ---------------------------------------------------------------------------

class ExactBijectiveLinear:
    """Reduction-order-invariant Radix-16 exact-integer Linear layer."""

    def __init__(self, in_features: int, out_features: int, n_slices: int = 2, rng: Optional[random.Random] = None):
        r = rng or random.Random(0)
        self.in_features = in_features
        self.out_features = out_features
        self.n_slices = n_slices
        self.weight = [[r.gauss(0.0, 0.05) for _ in range(in_features)] for _ in range(out_features)]
        # Pre-quantize weight rows canonically
        self._qw: List[List[int]] = []
        self._sw: List[float] = []
        for row in self.weight:
            q, s = quant_bijective_radix16_row(row, n_slices=n_slices)
            self._qw.append(q)
            self._sw.append(s)

    def forward_2d(self, x_2d: Sequence[Sequence[float]]) -> List[List[float]]:
        qx: List[List[int]] = []
        sx: List[float] = []
        for row in x_2d:
            q, s = quant_bijective_radix16_row(row, n_slices=self.n_slices)
            qx.append(q)
            sx.append(s)
        acc = exact_nibble_matmul_i64(qx, self._qw, n_slices=self.n_slices)
        out: List[List[float]] = []
        for i in range(len(x_2d)):
            sxi = sx[i]
            acci = acc[i]
            out.append([_f32_round((float(acci[j]) * sxi) * self._sw[j] + 0.0) for j in range(self.out_features)])
        return out

    def forward_3d(self, x_3d: Sequence[Sequence[Sequence[float]]]) -> List[List[List[float]]]:
        bsz = len(x_3d)
        seq_len = len(x_3d[0])
        flat = [x_3d[b][t] for b in range(bsz) for t in range(seq_len)]
        y_flat = self.forward_2d(flat)
        return [[y_flat[b * seq_len + t] for t in range(seq_len)] for b in range(bsz)]


class ExactInt64RMSNorm:
    """Exact Q20 `int64` sum-of-squares RMSNorm invariant to reduction order."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = dim
        self.weight = [1.0] * dim
        self.eps = eps

    def forward_3d(self, x_3d: Sequence[Sequence[Sequence[float]]]) -> List[List[List[float]]]:
        out: List[List[List[float]]] = []
        scale_q20 = float(1 << 20)
        denom_q40 = float(self.dim) * float(1 << 40)
        for seq in x_3d:
            seq_out: List[List[float]] = []
            for row in seq:
                sx = max(max((abs(v) for v in row), default=0.0), 1e-12)
                xi = [int(round((v / sx) * scale_q20)) for v in row]
                sum_sq = sum(v * v for v in xi)
                mean_sq = (float(sum_sq) / denom_q40) * (sx * sx)
                inv_rms = 1.0 / _det_sqrt_f64(mean_sq + self.eps)
                seq_out.append([_f32_round((row[d] * inv_rms) * self.weight[d] + 0.0) for d in range(self.dim)])
            out.append(seq_out)
        return out


KVCacheType = Tuple[
    List[List[List[List[int]]]],   # k_int [B][H][L_k][D]
    List[List[List[float]]],       # k_sc  [B][H][L_k]
    List[List[List[List[int]]]],   # v_int [B][H][L_k][D]
    List[List[List[float]]],       # v_sc  [B][H][L_k]
]


class ExactQ30CausalAttention:
    """
    Bitwise-deterministic causal self-attention using:
      - Bijective Radix-16 `S=2` quantized K/V cache
      - Explicit 4-bit nibble-decomposed exact integer QK^T
      - Exact `Q30 int64` softmax denominator
      - Explicit 3-nibble x 2-nibble exact integer PV contraction
    """

    def __init__(self, d_model: int, n_heads: int, rng: Optional[random.Random] = None):
        assert d_model % n_heads == 0
        r = rng or random.Random(1)
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scaling = 1.0 / _det_sqrt_f64(float(self.head_dim))
        self.q_proj = ExactBijectiveLinear(d_model, d_model, n_slices=2, rng=r)
        self.k_proj = ExactBijectiveLinear(d_model, d_model, n_slices=2, rng=r)
        self.v_proj = ExactBijectiveLinear(d_model, d_model, n_slices=2, rng=r)
        self.o_proj = ExactBijectiveLinear(d_model, d_model, n_slices=2, rng=r)

    def forward(
        self,
        x_3d: Sequence[Sequence[Sequence[float]]],
        kv_cache: Optional[KVCacheType] = None,
    ) -> Tuple[List[List[List[float]]], KVCacheType]:
        bsz = len(x_3d)
        l_q = len(x_3d[0])
        nh, hd = self.n_heads, self.head_dim

        q_lin = self.q_proj.forward_3d(x_3d)
        k_lin = self.k_proj.forward_3d(x_3d)
        v_lin = self.v_proj.forward_3d(x_3d)

        k_int_all: List[List[List[List[int]]]] = []
        k_sc_all: List[List[List[float]]] = []
        v_int_all: List[List[List[List[int]]]] = []
        v_sc_all: List[List[List[float]]] = []
        merged: List[List[List[float]]] = [[[0.0] * self.d_model for _ in range(l_q)] for _ in range(bsz)]

        for b in range(bsz):
            kb_i: List[List[List[int]]] = []
            kb_s: List[List[float]] = []
            vb_i: List[List[List[int]]] = []
            vb_s: List[List[float]] = []

            for h in range(nh):
                h0, h1 = h * hd, (h + 1) * hd
                k_new_i: List[List[int]] = []
                k_new_s: List[float] = []
                v_new_i: List[List[int]] = []
                v_new_s: List[float] = []
                for t in range(l_q):
                    qi_k, sc_k = quant_bijective_radix16_row(k_lin[b][t][h0:h1], n_slices=2)
                    qi_v, sc_v = quant_bijective_radix16_row(v_lin[b][t][h0:h1], n_slices=2)
                    k_new_i.append(qi_k)
                    k_new_s.append(sc_k)
                    v_new_i.append(qi_v)
                    v_new_s.append(sc_v)

                if kv_cache is not None:
                    kh_i = list(kv_cache[0][b][h]) + k_new_i
                    kh_s = list(kv_cache[1][b][h]) + k_new_s
                    vh_i = list(kv_cache[2][b][h]) + v_new_i
                    vh_s = list(kv_cache[3][b][h]) + v_new_s
                else:
                    kh_i, kh_s, vh_i, vh_s = k_new_i, k_new_s, v_new_i, v_new_s

                kb_i.append(kh_i)
                kb_s.append(kh_s)
                vb_i.append(vh_i)
                vb_s.append(vh_s)

                l_k = len(kh_i)
                qh_i: List[List[int]] = []
                qh_s: List[float] = []
                for t in range(l_q):
                    qi_q, sc_q = quant_bijective_radix16_row(q_lin[b][t][h0:h1], n_slices=2)
                    qh_i.append(qi_q)
                    qh_s.append(sc_q)

                qk_i64 = exact_nibble_matmul_i64(qh_i, kh_i, n_slices=2)
                for t in range(l_q):
                    pos_q = (l_k - l_q) + t
                    valid_k = pos_q + 1
                    scores = [
                        float(qk_i64[t][j]) * ((qh_s[t] * kh_s[j]) * self.scaling)
                        for j in range(valid_k)
                    ]
                    s_max = max(scores)
                    exp_q30 = [_det_exp_q30_from_nonpos(sc - s_max) for sc in scores]
                    denom = max(1, sum(exp_q30))
                    w_s = [(float(eq) / float(denom)) * vh_s[j] for j, eq in enumerate(exp_q30)]
                    w_max = max(max(w_s), 1e-18)
                    w_int = [max(0, min(2047, int(round((ws / w_max) * 2047.0)))) for ws in w_s]

                    # Explicit 3-nibble (unsigned) x 2-nibble (signed) exact integer PV contraction
                    pv_row = [0] * hd
                    for j in range(valid_k):
                        w0, w1, w2 = (w_int[j] >> 8) & 0xF, (w_int[j] >> 4) & 0xF, w_int[j] & 0xF
                        dw_j = (w0, w1, w2)
                        vj = vh_i[j]
                        for d in range(hd):
                            dv = decompose_bijective_radix16_scalar(vj[d], 2)
                            acc_d = 0
                            for a_idx in range(3):
                                wa = dw_j[a_idx]
                                for b_idx in range(2):
                                    sh = 4 * ((2 - a_idx) + (1 - b_idx))
                                    acc_d += (wa * dv[b_idx]) << sh
                            pv_row[d] += acc_d
                    scale_out = w_max / 2047.0
                    for d in range(hd):
                        merged[b][t][h0 + d] = _f32_round(float(pv_row[d]) * scale_out + 0.0)

            k_int_all.append(kb_i)
            k_sc_all.append(kb_s)
            v_int_all.append(vb_i)
            v_sc_all.append(vb_s)

        return self.o_proj.forward_3d(merged), (k_int_all, k_sc_all, v_int_all, v_sc_all)


class DeterministicTinyBlock:
    """Single deterministic Transformer block (Exact RMSNorm + Q30 Attention + Radix-16 MLP)."""

    def __init__(self, d_model: int = 16, n_heads: int = 2, seed: int = 42):
        rng = random.Random(seed)
        self.d_model = d_model
        self.norm1 = ExactInt64RMSNorm(d_model)
        self.attn = ExactQ30CausalAttention(d_model, n_heads, rng=rng)
        self.norm2 = ExactInt64RMSNorm(d_model)
        self.fc1 = ExactBijectiveLinear(d_model, d_model * 2, n_slices=2, rng=rng)
        self.fc2 = ExactBijectiveLinear(d_model * 2, d_model, n_slices=2, rng=rng)

    def forward(self, x_3d: Sequence[Sequence[Sequence[float]]], kv_cache: Optional[KVCacheType] = None):
        h, new_cache = self.attn.forward(self.norm1.forward_3d(x_3d), kv_cache=kv_cache)
        bsz, seq_len = len(x_3d), len(x_3d[0])
        x1 = [[[_f32_round(x_3d[b][t][d] + h[b][t][d] + 0.0) for d in range(self.d_model)] for t in range(seq_len)] for b in range(bsz)]
        m1 = self.fc1.forward_3d(self.norm2.forward_3d(x1))
        m_act = [[[_det_silu_f32(v) for v in m1[b][t]] for t in range(seq_len)] for b in range(bsz)]
        m2 = self.fc2.forward_3d(m_act)
        x2 = [[[_f32_round(x1[b][t][d] + m2[b][t][d] + 0.0) for d in range(self.d_model)] for t in range(seq_len)] for b in range(bsz)]
        return x2, new_cache


def audit_bitwise_drift(
    block: DeterministicTinyBlock,
    lm_head: ExactBijectiveLinear,
    hidden_seq: Sequence[Sequence[Sequence[float]]],
) -> Dict[str, float]:
    """
    Compare exact IEEE-754 float32 bit patterns across:
      (A) Batched uncached prefill replay (`B=batch`, `use_cache=False`)
      (B) Single-sequence uncached replay (`B=1`, `use_cache=False`)
      (C) Step-by-step KV-cached decode (`B=1`, `use_cache=True`, `L=1` rollout)
    """
    bsz = len(hidden_seq)
    seq_len = len(hidden_seq[0])

    h_batch, _ = block.forward(hidden_seq, kv_cache=None)
    logits_batch = lm_head.forward_3d(h_batch)

    logits_b1: List[List[List[float]]] = []
    logits_cached: List[List[List[float]]] = []
    for b in range(bsz):
        hb, _ = block.forward([hidden_seq[b]], kv_cache=None)
        logits_b1.append(lm_head.forward_3d(hb)[0])

        cache: Optional[KVCacheType] = None
        seq_steps: List[List[float]] = []
        for t in range(seq_len):
            ht, cache = block.forward([[hidden_seq[b][t]]], kv_cache=cache)
            seq_steps.append(lm_head.forward_3d(ht)[0][0])
        logits_cached.append(seq_steps)

    batch_diffs = 0
    cache_diffs = 0
    max_batch_err = 0.0
    max_cache_err = 0.0
    vocab = lm_head.out_features
    for b in range(bsz):
        for t in range(seq_len):
            for v in range(vocab):
                lb = logits_batch[b][t][v]
                l1 = logits_b1[b][t][v]
                lc = logits_cached[b][t][v]
                if _f32_bits(lb) != _f32_bits(l1):
                    batch_diffs += 1
                if _f32_bits(lc) != _f32_bits(l1):
                    cache_diffs += 1
                max_batch_err = max(max_batch_err, abs(lb - l1))
                max_cache_err = max(max_cache_err, abs(lc - l1))

    return {
        "batch_ieee754_bit_diffs": float(batch_diffs),
        "cache_ieee754_bit_diffs": float(cache_diffs),
        "max_batch_logit_diff": max_batch_err,
        "max_cache_logit_diff": max_cache_err,
    }


def self_test() -> Dict[str, object]:
    """Fast zero-dependency CPU self-test proving 0 bitwise drift across batching and KV replay."""
    code_chk = verify_bijective_radix16_codes()

    rng = random.Random(123)
    qx = [[rng.randint(-127, 127) for _ in range(16)] for _ in range(6)]
    qw = [[rng.randint(-127, 127) for _ in range(16)] for _ in range(8)]
    assert exact_nibble_matmul_i64(qx, qw, 2) == exact_direct_matmul_i64(qx, qw)

    block = DeterministicTinyBlock(d_model=16, n_heads=2, seed=42)
    lm_head = ExactBijectiveLinear(16, 12, n_slices=3, rng=random.Random(99))
    hidden = [[[_f32_round(rng.gauss(0.0, 1.0)) for _ in range(16)] for _ in range(8)] for _ in range(3)]
    drift = audit_bitwise_drift(block, lm_head, hidden)
    assert drift["batch_ieee754_bit_diffs"] == 0.0
    assert drift["cache_ieee754_bit_diffs"] == 0.0
    assert drift["max_batch_logit_diff"] == 0.0
    assert drift["max_cache_logit_diff"] == 0.0
    return {"radix16_codes": code_chk, "zero_drift_audit": drift, "status": "PASS"}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
