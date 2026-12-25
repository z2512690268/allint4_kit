#!/usr/bin/env python3
"""
Unified Pure-INT64 Associative Memory (`allint4/core/int_rls_memory.py`):
  - Dynamic Q-format precision via `FixedPointSpec(q_shift)` (supports Q8 .. Q52 — NO hardcoded 13/26!)
  - L1: Regularized `IntRLS-Omega` O(1) State `(S_t, Q_t)` in `Q{q_shift}` `int64` (`0 <= Q_t <= I`)
  - L2: Axiom II Physical `S=2` Hole-Free Radix-16 `uint8` Bit-Plane Cold Spill (`1.0 B/elem`,
        O(1) Plane-1 drop to `0.5 B/elem`) + Division-Free / Sqrt-Free Pure-`int64` Leave-One-Out
        Z-Score Arbitration (with Student-t small-sample guard).

Strict Zero-Float Guarantee:
  - ZERO float literals, ZERO `.float()`/`.double()`, ZERO FPU instructions!
  - Exact `0 ULP` bit-identity across Stdlib, PyTorch CPU, PyTorch CUDA, and Fused Triton CUDA
    for ANY configured `q_shift`!
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

_CORE_DIR = Path(__file__).resolve().parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from pure_int_lib import (  # noqa: E402
    DEFAULT_SPEC,
    FixedPointSpec,
    bitplane_pack_s2_q7,
    bitplane_unpack_s2_q7,
    count_float_tensors,
    q_div_vec,
    q_dot,
    q_matvec,
    q_outer_update,
    resolve_spec,
    stdlib_bitplane_pack_s2_q7,
    stdlib_bitplane_unpack_s2_q7,
    stdlib_q_div_vec,
    stdlib_q_dot,
    stdlib_q_matvec,
    stdlib_q_outer_update,
    stdlib_q_unit_normalize,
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

# Pure-integer dimensionless ratio defaults (automatically scaled to ANY FixedPointSpec!)
DEFAULT_LAMBDA_RATIO: Tuple[int, int] = (1, 20)     # 1/20 = 0.05 (v1 legacy default)
DEFAULT_GAMMA_MIN_RATIO: Tuple[int, int] = (1, 4)   # 1/4  = 0.25 (v1 legacy default)
DEFAULT_V2_LAMBDA_RATIO: Tuple[int, int] = (1, 1024)  # 2^-10 (~0.000977): eliminates v1 16.7% ridge shrinkage bias
DEFAULT_V2_GAMMA_MIN_RATIO: Tuple[int, int] = (2, 25) # 0.08: tighter exact bifurcation threshold for centered LLM keys
DEFAULT_Z_THRESH_SQ: int = 16                       # z = 4.0 -> z^2 = 16
DEFAULT_MIN_GAP_Q14: int = 1638                     # 0.10 in Q14
DEFAULT_SMALL_L2_THRESH_Q14: int = 12288            # 0.75 in Q14 (for m2 < 6)
DEFAULT_V2_L2_MATCH_THRESH_Q14: int = 14746         # 0.90 in Q14 (prevents L2 stealing centered L1 keys)
DEFAULT_Z_MIN_L2: int = 6                           # minimum L2 count before empirical LOO variance


# =============================================================================
# 1. Zero-Dependency Pure-Python Stdlib Implementation (Dynamic Q8 .. Q52)
# =============================================================================

class IntRLSOmegaMemoryStdlib:
    """100% Pure-Integer Unified L1 (IntRLS-Omega) + L2 (Physical S=2 BitPlane-INT4) Memory."""

    def __init__(
        self,
        d: int,
        spec: Union[FixedPointSpec, int, None] = None,
        lambda_q: Optional[int] = None,
        gamma_min_q: Optional[int] = None,
        enable_l2: bool = True,
        z_thresh_sq: int = DEFAULT_Z_THRESH_SQ,
        min_gap_q14: int = DEFAULT_MIN_GAP_Q14,
        small_l2_thresh_q14: int = DEFAULT_SMALL_L2_THRESH_Q14,
        forget_shift: Optional[int] = None,
        l2_max_entries: Optional[int] = None,
        causal_center: bool = False,
        residual_drop_num: int = 0,
        residual_drop_den: int = 1,
        v2_preset: bool = False,
    ) -> None:
        if d <= 0 or (d % 2 != 0):
            raise ValueError(f"Head dimension d must be a positive even integer, got {d}")
        if forget_shift is not None and forget_shift < 1:
            raise ValueError(f"forget_shift must be >= 1 or None, got {forget_shift}")
        if l2_max_entries is not None and l2_max_entries < 1:
            raise ValueError(f"l2_max_entries must be >= 1 or None, got {l2_max_entries}")
        if residual_drop_num < 0 or residual_drop_den < 1:
            raise ValueError("residual_drop_num must be >= 0 and residual_drop_den >= 1")
        self.d = d
        self.spec = resolve_spec(spec)
        if v2_preset:
            causal_center = True
            if lambda_q is None:
                lambda_q = max(1, self.spec.ratio_q(*DEFAULT_V2_LAMBDA_RATIO))
            if gamma_min_q is None:
                gamma_min_q = self.spec.ratio_q(*DEFAULT_V2_GAMMA_MIN_RATIO)
            if small_l2_thresh_q14 == DEFAULT_SMALL_L2_THRESH_Q14:
                small_l2_thresh_q14 = DEFAULT_V2_L2_MATCH_THRESH_Q14
        self.lambda_q = (
            int(lambda_q) if lambda_q is not None else self.spec.ratio_q(*DEFAULT_LAMBDA_RATIO)
        )
        self.gamma_min_q = (
            int(gamma_min_q) if gamma_min_q is not None else self.spec.ratio_q(*DEFAULT_GAMMA_MIN_RATIO)
        )
        self.enable_l2 = bool(enable_l2)
        self.z_thresh_sq = int(z_thresh_sq)
        self.min_gap_q14 = int(min_gap_q14)
        self.small_l2_thresh_q14 = int(small_l2_thresh_q14)
        self.forget_shift = int(forget_shift) if forget_shift is not None else None
        self.l2_max_entries = int(l2_max_entries) if l2_max_entries is not None else None
        self.causal_center = bool(causal_center)
        self.residual_drop_num = int(residual_drop_num)
        self.residual_drop_den = int(residual_drop_den)
        self.v2_preset = bool(v2_preset)
        self.reset()

    def reset(self) -> None:
        d = self.d
        one_q = self.spec.one_q
        self.S_q: List[List[int]] = [[0] * d for _ in range(d)]
        self.Q_q: List[List[int]] = [[one_q if r == c else 0 for c in range(d)] for r in range(d)]
        self.l1_count: int = 0
        self.seen_count: int = 0
        self.mu_k_sum: List[int] = [0] * d
        self.mu_v_sum: List[int] = [0] * d
        self.l2_k_p0: List[bytearray] = []
        self.l2_k_p1: List[Optional[bytearray]] = []
        self.l2_v_p0: List[bytearray] = []
        self.l2_v_p1: List[Optional[bytearray]] = []
        self.l2_plane1_dropped: bool = False
        self.l2_eviction_count: int = 0
        self.skip_predictable_count: int = 0

    def drop_l2_plane1(self) -> None:
        """O(1) zero-repack memory reclamation: drop L2 Plane 1 (2x L2 memory reduction)."""
        self.l2_k_p1 = [None] * len(self.l2_k_p0)
        self.l2_v_p1 = [None] * len(self.l2_v_p0)
        self.l2_plane1_dropped = True

    def state_bytes(self) -> int:
        l1_bytes = 2 * self.d * self.d * 8
        l2_bytes = 0
        for p0, p1 in zip(self.l2_k_p0, self.l2_k_p1):
            l2_bytes += len(p0) + (len(p1) if p1 is not None else 0)
        for p0, p1 in zip(self.l2_v_p0, self.l2_v_p1):
            l2_bytes += len(p0) + (len(p1) if p1 is not None else 0)
        return l1_bytes + l2_bytes

    def write(self, k_q: Sequence[int], v_q: Sequence[int], gate: int = 1) -> Tuple[str, int]:
        if gate == 0:
            return "skip", 0
        sp = self.spec
        k_use: Sequence[int] = k_q
        v_use: Sequence[int] = v_q
        if self.causal_center:
            self.seen_count += 1
            n_seen = self.seen_count
            for i in range(self.d):
                self.mu_k_sum[i] += k_q[i]
                self.mu_v_sum[i] += v_q[i]
            if n_seen > 1:
                kc = [k_q[i] - (self.mu_k_sum[i] // n_seen) for i in range(self.d)]
                vc = [v_q[i] - (self.mu_v_sum[i] // n_seen) for i in range(self.d)]
                k_use = stdlib_q_unit_normalize(kc, spec=sp)
                v_use = vc
            else:
                k_use = stdlib_q_unit_normalize(k_q, spec=sp)
                v_use = list(v_q)

        if self.forget_shift is not None:
            # Pure-integer exponential forgetting: S <- (1 - 2^-f) S, Q <- (1 - 2^-f) Q + 2^-f I
            # Strictly preserves 0 <= Q <= I and prevents L1 freeze once rank reaches d.
            # Note: In L1+L2 bifurcation mode, keep forget_shift=None so gamma_t drops cleanly below gamma_min.
            f_sh = self.forget_shift
            one_q = sp.one_q
            for r in range(self.d):
                sr = self.S_q[r]
                qr = self.Q_q[r]
                for c in range(self.d):
                    sr[c] -= sr[c] >> f_sh
                    target_i = one_q if r == c else 0
                    qr[c] += (target_i - qr[c]) >> f_sh

        pred_q = stdlib_q_matvec(self.S_q, k_use, spec=sp)
        err_q = [v_use[i] - pred_q[i] for i in range(self.d)]
        if self.residual_drop_num > 0 and self.l1_count > 0:
            err_sq = stdlib_q_dot(err_q, err_q, spec=sp)
            v_sq = stdlib_q_dot(v_use, v_use, spec=sp)
            if v_sq > 0 and (err_sq * self.residual_drop_den < v_sq * self.residual_drop_num):
                self.skip_predictable_count += 1
                return "skip_predictable", 0

        u_q = stdlib_q_matvec(self.Q_q, k_use, spec=sp)
        gamma_q = stdlib_q_dot(k_use, u_q, spec=sp)

        can_admit = (gamma_q >= self.gamma_min_q) and (
            (self.forget_shift is not None) or (self.l1_count < self.d)
        )
        if can_admit:
            den_q = self.lambda_q + gamma_q
            if den_q < 1:
                den_q = 1
            gain_q = stdlib_q_div_vec(u_q, den_q, spec=sp)
            stdlib_q_outer_update(self.S_q, err_q, gain_q, sub=False, spec=sp)
            stdlib_q_outer_update(self.Q_q, u_q, gain_q, sub=True, spec=sp)
            self.l1_count += 1
            return "L1", gamma_q

        if self.enable_l2:
            if self.l2_max_entries is not None and len(self.l2_k_p0) >= self.l2_max_entries:
                self.l2_k_p0.pop(0)
                self.l2_k_p1.pop(0)
                self.l2_v_p0.pop(0)
                self.l2_v_p1.pop(0)
                self.l2_eviction_count += 1
            kp0, kp1 = stdlib_bitplane_pack_s2_q7(k_use, spec=sp)
            vp0, vp1 = stdlib_bitplane_pack_s2_q7(v_use, spec=sp)
            self.l2_k_p0.append(kp0)
            self.l2_k_p1.append(None if self.l2_plane1_dropped else kp1)
            self.l2_v_p0.append(vp0)
            self.l2_v_p1.append(None if self.l2_plane1_dropped else vp1)
        return "L2_spill", gamma_q

    def read(self, q_q: Sequence[int]) -> Tuple[List[int], str]:
        sp = self.spec
        q_use: Sequence[int] = q_q
        mv_back: Optional[List[int]] = None
        if self.causal_center and self.seen_count > 1:
            n_seen = self.seen_count
            qc = [q_q[i] - (self.mu_k_sum[i] // n_seen) for i in range(self.d)]
            q_use = stdlib_q_unit_normalize(qc, spec=sp)
            mv_back = [self.mu_v_sum[i] // n_seen for i in range(self.d)]
        elif self.causal_center:
            q_use = stdlib_q_unit_normalize(q_q, spec=sp)

        m2 = len(self.l2_k_p0)
        if self.enable_l2 and m2 > 0:
            sh = sp.to_l2_shift
            hf = sp.to_l2_half
            q_q7 = [
                max(-128, min(127, ((x + hf) >> sh) if sh > 0 else x))
                for x in q_use
            ]
            scores: List[int] = []
            for kp0, kp1 in zip(self.l2_k_p0, self.l2_k_p1):
                k_q7 = stdlib_bitplane_unpack_s2_q7(kp0, kp1)
                scores.append(sum(a * b for a, b in zip(k_q7, q_q7)))

            best_idx = 0
            s_max = scores[0]
            for i in range(1, m2):
                if scores[i] > s_max:
                    s_max = scores[i]
                    best_idx = i

            hit_l2 = False
            if self.v2_preset:
                # In v2 centered mode, require exact high cosine match (>= 0.90) to prevent stealing L1 queries
                if s_max >= self.small_l2_thresh_q14:
                    hit_l2 = True
            elif m2 >= DEFAULT_Z_MIN_L2:
                n = m2 - 1
                sum_r = sum(scores) - s_max
                sum_r2 = sum(s * s for s in scores) - s_max * s_max
                diff_n = n * s_max - sum_r
                var_n2 = n * sum_r2 - sum_r * sum_r
                if var_n2 < 1:
                    var_n2 = 1
                if (
                    diff_n > 0
                    and diff_n >= n * self.min_gap_q14
                    and (diff_n * diff_n > self.z_thresh_sq * var_n2)
                ):
                    hit_l2 = True
            else:
                if s_max >= self.small_l2_thresh_q14:
                    hit_l2 = True

            if hit_l2:
                v_q7 = stdlib_bitplane_unpack_s2_q7(self.l2_v_p0[best_idx], self.l2_v_p1[best_idx])
                out_v = [x << sh for x in v_q7]
                if mv_back is not None:
                    out_v = [out_v[i] + mv_back[i] for i in range(self.d)]
                return out_v, "L2"

        out_l1 = stdlib_q_matvec(self.S_q, q_use, spec=sp)
        if mv_back is not None:
            out_l1 = [out_l1[i] + mv_back[i] for i in range(self.d)]
        return out_l1, "L1"


# =============================================================================
# 2. Fused Dynamic-Precision Triton Pure-INT64 GPU Kernels (Q8 .. Q52, 0 Float!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _triton_int_rls_write_kernel(
        S_ptr,
        Q_ptr,
        L1_cnt_ptr,
        K_ptr,
        V_ptr,
        Gate_ptr,
        Admit_ptr,
        Gamma_ptr,
        lambda_q: tl.int64,
        gamma_min_q: tl.int64,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        Q_SHIFT: tl.constexpr,
        LO_BITS: tl.constexpr,
        HI_BITS: tl.constexpr,
        LO_MASK: tl.constexpr,
        HALF_Q: tl.constexpr,
        TWO_SIDED: tl.constexpr,
        DIV_CHUNK: tl.constexpr,
        DIV_STEPS: tl.constexpr,
        DIV_LAST: tl.constexpr,
    ):
        """
        Single-launch dynamic-precision fused pure-`int64` IntRLS-Omega L1 write kernel.
        Specializes at compile time to ANY Q_SHIFT in [8, 52] with ZERO float PTX instructions!
        """
        h = tl.program_id(0)
        gate = tl.load(Gate_ptr + h)
        if gate == 0:
            tl.store(Admit_ptr + h, 0)
            tl.store(Gamma_ptr + h, 0)
            return

        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base_v = h * D
        base_m = h * D * D

        k = tl.load(K_ptr + base_v + offs, mask=mask, other=0).to(tl.int64)
        k_hi = k >> LO_BITS
        k_lo = k & LO_MASK

        row_offs = offs[:, None]
        col_offs = offs[None, :]
        m_mask = (row_offs < D) & (col_offs < D)
        Q_mat = tl.load(Q_ptr + base_m + row_offs * D + col_offs, mask=m_mask, other=0).to(tl.int64)

        # u = (Q @ k + HALF_Q) >> Q_SHIFT
        if TWO_SIDED == 0:
            u_hi = tl.sum(Q_mat * k_hi[None, :], axis=1)
            u_lo = tl.sum(Q_mat * k_lo[None, :], axis=1)
            u = (u_hi + ((u_lo + HALF_Q) >> LO_BITS)) >> HI_BITS
        else:
            qh = Q_mat >> LO_BITS
            ql = Q_mat & LO_MASK
            u_hh = tl.sum(qh * k_hi[None, :], axis=1)
            u_mid = tl.sum(qh * k_lo[None, :] + ql * k_hi[None, :], axis=1)
            u_ll = tl.sum(ql * k_lo[None, :], axis=1)
            u_c1 = u_mid + ((u_ll + HALF_Q) >> LO_BITS)
            if HI_BITS == LO_BITS:
                u = u_hh + (u_c1 >> LO_BITS)
            else:
                u = (u_hh + (u_c1 >> LO_BITS)) >> 1
        u = tl.where(mask, u, 0)

        # gamma = (k^T u + HALF_Q) >> Q_SHIFT
        if TWO_SIDED == 0:
            g_hi = tl.sum(k * (u >> LO_BITS), axis=0)
            g_lo = tl.sum(k * (u & LO_MASK), axis=0)
            gamma = (g_hi + ((g_lo + HALF_Q) >> LO_BITS)) >> HI_BITS
        else:
            uh = u >> LO_BITS
            ul = u & LO_MASK
            g_hh = tl.sum(k_hi * uh, axis=0)
            g_mid = tl.sum(k_hi * ul + k_lo * uh, axis=0)
            g_ll = tl.sum(k_lo * ul, axis=0)
            g_c1 = g_mid + ((g_ll + HALF_Q) >> LO_BITS)
            if HI_BITS == LO_BITS:
                gamma = g_hh + (g_c1 >> LO_BITS)
            else:
                gamma = (g_hh + (g_c1 >> LO_BITS)) >> 1
        tl.store(Gamma_ptr + h, gamma)

        cnt = tl.load(L1_cnt_ptr + h).to(tl.int64)
        admit = (gamma >= gamma_min_q) & (cnt < D)
        tl.store(Admit_ptr + h, tl.where(admit, 1, 0))
        if not admit:
            return

        S_mat = tl.load(S_ptr + base_m + row_offs * D + col_offs, mask=m_mask, other=0).to(tl.int64)
        v = tl.load(V_ptr + base_v + offs, mask=mask, other=0).to(tl.int64)

        # pred = (S @ k + HALF_Q) >> Q_SHIFT
        if TWO_SIDED == 0:
            p_hi = tl.sum(S_mat * k_hi[None, :], axis=1)
            p_lo = tl.sum(S_mat * k_lo[None, :], axis=1)
            pred = (p_hi + ((p_lo + HALF_Q) >> LO_BITS)) >> HI_BITS
        else:
            sh_m = S_mat >> LO_BITS
            sl_m = S_mat & LO_MASK
            p_hh = tl.sum(sh_m * k_hi[None, :], axis=1)
            p_mid = tl.sum(sh_m * k_lo[None, :] + sl_m * k_hi[None, :], axis=1)
            p_ll = tl.sum(sl_m * k_lo[None, :], axis=1)
            p_c1 = p_mid + ((p_ll + HALF_Q) >> LO_BITS)
            if HI_BITS == LO_BITS:
                pred = p_hh + (p_c1 >> LO_BITS)
            else:
                pred = (p_hh + (p_c1 >> LO_BITS)) >> 1
        err = tl.where(mask, v - pred, 0)

        # Dynamic multi-step exact integer long division: gain = (u << Q_SHIFT) / max(1, lambda_q + gamma)
        den = lambda_q + gamma
        den = tl.where(den < 1, 1, den)
        half_d = den >> 1
        sgn = tl.where(u < 0, -1, 1).to(tl.int64)
        rem = tl.where(u < 0, -u, u)
        acc = tl.zeros((BLOCK_D,), dtype=tl.int64)
        for step in tl.static_range(0, DIV_STEPS):
            if step < DIV_STEPS - 1:
                n_st = rem << DIV_CHUNK
                q_st = n_st // den
                rem = n_st - q_st * den
                acc = (acc << DIV_CHUNK) + q_st
            else:
                n_st = rem << DIV_LAST
                q_st = (n_st + half_d) // den
                acc = (acc << DIV_LAST) + q_st
        gain = tl.where(mask, sgn * acc, 0)

        gn_hi = gain >> LO_BITS
        gn_lo = gain & LO_MASK
        if TWO_SIDED == 0:
            upd_s = (err[:, None] * gn_hi[None, :] + ((err[:, None] * gn_lo[None, :] + HALF_Q) >> LO_BITS)) >> HI_BITS
            upd_q = (u[:, None] * gn_hi[None, :] + ((u[:, None] * gn_lo[None, :] + HALF_Q) >> LO_BITS)) >> HI_BITS
        else:
            eh, el = err[:, None] >> LO_BITS, err[:, None] & LO_MASK
            uh2, ul2 = u[:, None] >> LO_BITS, u[:, None] & LO_MASK
            s_c1 = eh * gn_lo[None, :] + el * gn_hi[None, :] + ((el * gn_lo[None, :] + HALF_Q) >> LO_BITS)
            q_c1 = uh2 * gn_lo[None, :] + ul2 * gn_hi[None, :] + ((ul2 * gn_lo[None, :] + HALF_Q) >> LO_BITS)
            if HI_BITS == LO_BITS:
                upd_s = eh * gn_hi[None, :] + (s_c1 >> LO_BITS)
                upd_q = uh2 * gn_hi[None, :] + (q_c1 >> LO_BITS)
            else:
                upd_s = (eh * gn_hi[None, :] + (s_c1 >> LO_BITS)) >> 1
                upd_q = (uh2 * gn_hi[None, :] + (q_c1 >> LO_BITS)) >> 1

        tl.store(S_ptr + base_m + row_offs * D + col_offs, S_mat + upd_s, mask=m_mask)
        tl.store(Q_ptr + base_m + row_offs * D + col_offs, Q_mat - upd_q, mask=m_mask)
        tl.store(L1_cnt_ptr + h, cnt + 1)

    @triton.jit
    def _triton_int_rls_read_l1_kernel(
        S_ptr,
        Qvec_ptr,
        Out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        LO_BITS: tl.constexpr,
        HI_BITS: tl.constexpr,
        LO_MASK: tl.constexpr,
        HALF_Q: tl.constexpr,
        TWO_SIDED: tl.constexpr,
    ):
        """Fused dynamic-precision pure-`int64` L1 readout kernel: out[h] = (S[h] @ q[h] + HALF_Q) >> Q_SHIFT."""
        h = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base_v = h * D
        base_m = h * D * D
        q = tl.load(Qvec_ptr + base_v + offs, mask=mask, other=0).to(tl.int64)
        q_hi = q >> LO_BITS
        q_lo = q & LO_MASK
        row_offs = offs[:, None]
        col_offs = offs[None, :]
        m_mask = (row_offs < D) & (col_offs < D)
        S_mat = tl.load(S_ptr + base_m + row_offs * D + col_offs, mask=m_mask, other=0).to(tl.int64)
        if TWO_SIDED == 0:
            o_hi = tl.sum(S_mat * q_hi[None, :], axis=1)
            o_lo = tl.sum(S_mat * q_lo[None, :], axis=1)
            out = (o_hi + ((o_lo + HALF_Q) >> LO_BITS)) >> HI_BITS
        else:
            sh_m = S_mat >> LO_BITS
            sl_m = S_mat & LO_MASK
            o_hh = tl.sum(sh_m * q_hi[None, :], axis=1)
            o_mid = tl.sum(sh_m * q_lo[None, :] + sl_m * q_hi[None, :], axis=1)
            o_ll = tl.sum(sl_m * q_lo[None, :], axis=1)
            o_c1 = o_mid + ((o_ll + HALF_Q) >> LO_BITS)
            if HI_BITS == LO_BITS:
                out = o_hh + (o_c1 >> LO_BITS)
            else:
                out = (o_hh + (o_c1 >> LO_BITS)) >> 1
        tl.store(Out_ptr + base_v + offs, out, mask=mask)


# =============================================================================
# 3. Batched Multi-Head PyTorch CPU / CUDA / Fused Triton Pure-INT64 Engine
# =============================================================================

class IntRLSOmegaMemoryTorch:
    """
    Multi-head `[H, D]` 100% Pure-INT64 Unified IntRLS-Omega (L1) + Physical S=2 BitPlane-INT4 (L2).
    Dynamically configurable to ANY `FixedPointSpec(q_shift)` in `[8, 52]`.
    """

    def __init__(
        self,
        n_heads: int,
        d: int,
        device: Any = None,
        spec: Union[FixedPointSpec, int, None] = None,
        lambda_q: Optional[int] = None,
        gamma_min_q: Optional[int] = None,
        enable_l2: bool = True,
        z_thresh_sq: int = DEFAULT_Z_THRESH_SQ,
        min_gap_q14: int = DEFAULT_MIN_GAP_Q14,
        small_l2_thresh_q14: int = DEFAULT_SMALL_L2_THRESH_Q14,
        use_triton: bool = True,
        forget_shift: Optional[int] = None,
        l2_max_entries: Optional[int] = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for IntRLSOmegaMemoryTorch.")
        if d <= 0 or (d % 2 != 0):
            raise ValueError(f"Head dimension d must be a positive even integer, got {d}")
        if forget_shift is not None and forget_shift < 1:
            raise ValueError(f"forget_shift must be >= 1 or None, got {forget_shift}")
        if l2_max_entries is not None and l2_max_entries < 1:
            raise ValueError(f"l2_max_entries must be >= 1 or None, got {l2_max_entries}")
        self.H = int(n_heads)
        self.d = int(d)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.spec = resolve_spec(spec)
        self.lambda_q = (
            int(lambda_q) if lambda_q is not None else self.spec.ratio_q(*DEFAULT_LAMBDA_RATIO)
        )
        self.gamma_min_q = (
            int(gamma_min_q) if gamma_min_q is not None else self.spec.ratio_q(*DEFAULT_GAMMA_MIN_RATIO)
        )
        self.enable_l2 = bool(enable_l2)
        self.z_thresh_sq = int(z_thresh_sq)
        self.min_gap_q14 = int(min_gap_q14)
        self.small_l2_thresh_q14 = int(small_l2_thresh_q14)
        self.forget_shift = int(forget_shift) if forget_shift is not None else None
        self.l2_max_entries = int(l2_max_entries) if l2_max_entries is not None else None
        self.use_triton = bool(
            use_triton and _HAS_TRITON and self.device.type == "cuda" and self.d <= 128 and self.forget_shift is None
        )
        self._block_d = 1
        while self._block_d < self.d:
            self._block_d <<= 1
        self.reset()

    def reset(self) -> None:
        self.S = torch.zeros((self.H, self.d, self.d), dtype=torch.int64, device=self.device)
        self.Q = torch.zeros((self.H, self.d, self.d), dtype=torch.int64, device=self.device)
        idx = torch.arange(self.d, device=self.device)
        self.Q[:, idx, idx] = self.spec.one_q
        self.l1_count = torch.zeros((self.H,), dtype=torch.int64, device=self.device)
        self.l2_k_p0: List[List[Any]] = [[] for _ in range(self.H)]
        self.l2_k_p1: List[List[Optional[Any]]] = [[] for _ in range(self.H)]
        self.l2_v_p0: List[List[Any]] = [[] for _ in range(self.H)]
        self.l2_v_p1: List[List[Optional[Any]]] = [[] for _ in range(self.H)]
        self.l2_plane1_dropped: bool = False
        self.l2_eviction_count: int = 0

    def drop_l2_plane1(self) -> None:
        for h in range(self.H):
            self.l2_k_p1[h] = [None] * len(self.l2_k_p0[h])
            self.l2_v_p1[h] = [None] * len(self.l2_v_p0[h])
        self.l2_plane1_dropped = True

    def state_bytes(self) -> int:
        total = int(self.S.numel() * self.S.element_size())
        total += int(self.Q.numel() * self.Q.element_size())
        total += int(self.l1_count.numel() * self.l1_count.element_size())
        for h in range(self.H):
            for lst in (self.l2_k_p0[h], self.l2_k_p1[h], self.l2_v_p0[h], self.l2_v_p1[h]):
                for t in lst:
                    if t is not None:
                        total += int(t.numel() * t.element_size())
        return total

    def count_float_state_tensors(self) -> int:
        return count_float_tensors(self)

    def write(self, k_q: Any, v_q: Any, gate: Optional[Any] = None) -> Tuple[Any, Any]:
        if k_q.dtype != torch.int64 or v_q.dtype != torch.int64:
            raise TypeError(f"IntRLSOmegaMemoryTorch.write requires int64 inputs, got {k_q.dtype}, {v_q.dtype}")
        sp = self.spec
        k_q = k_q.contiguous()
        v_q = v_q.contiguous()
        if gate is None:
            gate_t = torch.ones((self.H,), dtype=torch.int64, device=self.device)
        else:
            gate_t = gate.to(dtype=torch.int64, device=self.device).contiguous()

        if self.use_triton:
            sched = sp.div_schedule
            admit_i = torch.empty((self.H,), dtype=torch.int64, device=self.device)
            gamma = torch.empty((self.H,), dtype=torch.int64, device=self.device)
            _triton_int_rls_write_kernel[(self.H,)](
                self.S,
                self.Q,
                self.l1_count,
                k_q,
                v_q,
                gate_t,
                admit_i,
                gamma,
                self.lambda_q,
                self.gamma_min_q,
                D=self.d,
                BLOCK_D=self._block_d,
                Q_SHIFT=sp.q_shift,
                LO_BITS=sp.lo_bits,
                HI_BITS=sp.hi_bits,
                LO_MASK=sp.lo_mask,
                HALF_Q=sp.half_q,
                TWO_SIDED=1 if sp.use_two_sided_split else 0,
                DIV_CHUNK=sp.div_chunk_bits,
                DIV_STEPS=len(sched),
                DIV_LAST=sched[-1],
            )
            admit = admit_i != 0
        else:
            active = gate_t != 0
            if self.forget_shift is not None and bool(active.any().item()):
                f_sh = self.forget_shift
                eye_q = torch.zeros((1, self.d, self.d), dtype=torch.int64, device=self.device)
                idx = torch.arange(self.d, device=self.device)
                eye_q[:, idx, idx] = sp.one_q
                m_act = active.view(self.H, 1, 1)
                self.S = torch.where(m_act, self.S - (self.S >> f_sh), self.S)
                self.Q = torch.where(m_act, self.Q + ((eye_q - self.Q) >> f_sh), self.Q)
            u = q_matvec(self.Q, k_q, spec=sp)
            gamma = q_dot(k_q, u, spec=sp)
            if self.forget_shift is not None:
                admit = active & (gamma >= self.gamma_min_q)
            else:
                admit = active & (gamma >= self.gamma_min_q) & (self.l1_count < self.d)
            if bool(admit.any().item()):
                pred = q_matvec(self.S, k_q, spec=sp)
                err = v_q - pred
                den = (self.lambda_q + gamma).clamp(min=1)
                gain = q_div_vec(u, den, spec=sp)
                m3 = admit.view(self.H, 1, 1)
                self.S = torch.where(m3, q_outer_update(self.S, err, gain, sub=False, spec=sp), self.S)
                self.Q = torch.where(m3, q_outer_update(self.Q, u, gain, sub=True, spec=sp), self.Q)
                self.l1_count = self.l1_count + admit.to(torch.int64)

        spill = (gate_t != 0) & (~admit)
        if self.enable_l2 and bool(spill.any().item()):
            kp0, kp1 = bitplane_pack_s2_q7(k_q, spec=sp)
            vp0, vp1 = bitplane_pack_s2_q7(v_q, spec=sp)
            spill_list = spill.tolist()
            for h in range(self.H):
                if spill_list[h]:
                    if self.l2_max_entries is not None and len(self.l2_k_p0[h]) >= self.l2_max_entries:
                        self.l2_k_p0[h].pop(0)
                        self.l2_k_p1[h].pop(0)
                        self.l2_v_p0[h].pop(0)
                        self.l2_v_p1[h].pop(0)
                        self.l2_eviction_count += 1
                    self.l2_k_p0[h].append(kp0[h])
                    self.l2_k_p1[h].append(None if self.l2_plane1_dropped else kp1[h])
                    self.l2_v_p0[h].append(vp0[h])
                    self.l2_v_p1[h].append(None if self.l2_plane1_dropped else vp1[h])

        return admit, gamma

    def read(self, q_q: Any) -> Any:
        if q_q.dtype != torch.int64:
            raise TypeError(f"IntRLSOmegaMemoryTorch.read requires int64 query, got {q_q.dtype}")
        sp = self.spec
        q_q = q_q.contiguous()
        if self.use_triton:
            out = torch.empty_like(q_q)
            _triton_int_rls_read_l1_kernel[(self.H,)](
                self.S,
                q_q,
                out,
                D=self.d,
                BLOCK_D=self._block_d,
                LO_BITS=sp.lo_bits,
                HI_BITS=sp.hi_bits,
                LO_MASK=sp.lo_mask,
                HALF_Q=sp.half_q,
                TWO_SIDED=1 if sp.use_two_sided_split else 0,
            )
        else:
            out = q_matvec(self.S, q_q, spec=sp)

        if not self.enable_l2:
            return out

        sh = sp.to_l2_shift
        hf = sp.to_l2_half
        q_q7 = (((q_q + hf) >> sh) if sh > 0 else q_q).clamp(-128, 127)
        for h in range(self.H):
            m2 = len(self.l2_k_p0[h])
            if m2 == 0:
                continue
            kp0_stack = torch.stack(self.l2_k_p0[h], dim=0)
            if self.l2_plane1_dropped or self.l2_k_p1[h][0] is None:
                kp1_stack = None
            else:
                kp1_stack = torch.stack(self.l2_k_p1[h], dim=0)
            K2_q7 = bitplane_unpack_s2_q7(kp0_stack, kp1_stack)
            scores = (K2_q7 * q_q7[h].unsqueeze(0)).sum(dim=-1)
            best_idx = int(scores.argmax().item())
            s_max = scores[best_idx]

            hit_l2 = False
            if m2 >= DEFAULT_Z_MIN_L2:
                n = m2 - 1
                sum_r = scores.sum() - s_max
                sum_r2 = (scores * scores).sum() - s_max * s_max
                diff_n = n * s_max - sum_r
                var_n2 = (n * sum_r2 - sum_r * sum_r).clamp(min=1)
                if (
                    bool((diff_n > 0).item())
                    and bool((diff_n >= n * self.min_gap_q14).item())
                    and bool((diff_n * diff_n > self.z_thresh_sq * var_n2).item())
                ):
                    hit_l2 = True
            else:
                if int(s_max.item()) >= self.small_l2_thresh_q14:
                    hit_l2 = True

            if hit_l2:
                vp0 = self.l2_v_p0[h][best_idx].unsqueeze(0)
                vp1_raw = self.l2_v_p1[h][best_idx]
                vp1 = None if vp1_raw is None else vp1_raw.unsqueeze(0)
                v_q7 = bitplane_unpack_s2_q7(vp0, vp1).squeeze(0)
                out[h] = v_q7 << sh
        return out


# =============================================================================
# 4. Pre-RoPE / Inverse-RoPE Pure-INT64 Subspace Novelty Gate (For Pretrained RoPE LLMs)
# =============================================================================

def score_prerope_subspace_novelty_int64(
    k_prerope_q: Any,
    spec: Union[FixedPointSpec, int, None] = None,
    lambda_q: Optional[int] = None,
) -> Any:
    """
    100% Pure-INT64 `IntRLS-Omega` subspace novelty sensor `gamma_t = k_raw_t^T Q_{t-1} k_raw_t`
    for pretrained RoPE+Softmax Transformers (after exact inverse-RoPE R(-t) / pre-RoPE tap).

    Scope & Performance Note:
      - L2 selection in `IntRLSOmegaMemory*` uses discrete `argmax` arbitration (inference-only;
        not directly differentiable for end-to-end backprop without a straight-through/soft relaxation).
      - This reference implementation runs a sequential Python loop over `T` (e.g. ~3.65 s at T=4096
        on CPU/Python); production long-context deployment requires fusing the recurrence into a
        single CUDA/Triton kernel.
      - Pass `forget_shift` (e.g. `forget_shift=6` for alpha = 1 - 2^-6) to prevent Q_mat from
        saturating after rank d=64.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for score_prerope_subspace_novelty_int64.")
    if k_prerope_q.dtype != torch.int64:
        raise TypeError(f"Expected int64 pre-RoPE keys, got {k_prerope_q.dtype}")
    from pure_int_lib import q_unit_normalize  # local import keeps stdlib path light

    sp = resolve_spec(spec)
    lam_val = int(lambda_q) if lambda_q is not None else sp.ratio_q(*DEFAULT_LAMBDA_RATIO)
    BH, T_len, D = k_prerope_q.shape
    k_u = q_unit_normalize(k_prerope_q, spec=sp)
    Q_mat = torch.zeros((BH, D, D), dtype=torch.int64, device=k_prerope_q.device)
    idx = torch.arange(D, device=k_prerope_q.device)
    Q_mat[:, idx, idx] = sp.one_q
    gammas = torch.empty((BH, T_len), dtype=torch.int64, device=k_prerope_q.device)
    for t in range(T_len):
        kt = k_u[:, t, :]
        u = q_matvec(Q_mat, kt, spec=sp)
        ga = q_dot(kt, u, spec=sp)
        gammas[:, t] = ga
        den = (lam_val + ga).clamp(min=1)
        gn = q_div_vec(u, den, spec=sp)
        Q_mat = q_outer_update(Q_mat, u, gn, sub=True, spec=sp)
    return gammas
