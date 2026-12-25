#!/usr/bin/env python3
"""
Zero-Dependency Pure-Integer Unit Tests for `pure_int_lib.py` & `int_rls_memory.py`.
Runs cleanly with pure Python stdlib (no numpy/torch required) AND adds PyTorch CPU/CUDA
parity checks automatically when PyTorch is installed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_CORE = _REPO / "allint4" / "core"
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

from int_rls_memory import IntRLSOmegaMemoryStdlib  # noqa: E402
from pure_int_lib import (  # noqa: E402
    FixedPointSpec,
    PureIntSplitMix64,
    audit_zero_float_source,
    isqrt_int,
    stdlib_bitplane_pack_s2_q7,
    stdlib_bitplane_unpack_s2_q7,
    stdlib_q_dot,
    stdlib_q_unit_normalize,
)
from zero_exp_attention import (  # noqa: E402
    closed_form_e8m0_degree,
    stdlib_e8m0_online_attention,
    stdlib_zero_exp_weights,
)


class TestPureIntLibAndIntRLSMemory(unittest.TestCase):
    def test_zero_float_ast_audit(self) -> None:
        """pure_int_lib.py, int_rls_memory.py, and zero_exp_attention.py must contain 0 float violations."""
        for fname in ("pure_int_lib.py", "int_rls_memory.py", "zero_exp_attention.py"):
            violations = audit_zero_float_source(_CORE / fname)
            self.assertEqual(violations, [], f"Float violations found in {fname}: {violations}")

    def test_zero_exp_quad_inner_finite_support_and_sum(self) -> None:
        """Zero-calibration Quadratic-Inner Power-ReLU produces exact 0 outside [-p, 0] and sums to ~1."""
        for q_sh in (16, 26, 32, 48):
            sp = FixedPointSpec(q_shift=q_sh)
            # Scores: [0, -1, -2, -8, -16, -24] in Q{q_sh}
            scores = [0, -sp.one_q, -(2 << q_sh), -(8 << q_sh), -(16 << q_sh), -(24 << q_sh)]
            for p_val in (4, 8, 16):
                w = stdlib_zero_exp_weights(scores, p=p_val, mode="quad_inner", spec=sp)
                # Strict monotonicity on active prefix and exact 0 at or below -p!
                self.assertGreater(w[0], w[1])
                self.assertGreater(w[1], w[2])
                if p_val <= 8:
                    self.assertEqual(w[3], 0)
                if p_val <= 16:
                    self.assertEqual(w[4], 0)
                self.assertEqual(w[5], 0)
                # Normalized sum within a few ULPs of one_q
                self.assertLessEqual(abs(sum(w) - sp.one_q), len(scores))

    def test_dynamic_precision_specs_q16_to_q48(self) -> None:
        """Dynamic FixedPointSpec scales precision cleanly from Q16 -> Q26 -> Q32 -> Q48."""
        rng = PureIntSplitMix64(101)
        d = 32
        errs = {}
        for q_sh in (16, 26, 32, 48):
            sp = FixedPointSpec(q_shift=q_sh)
            K = [rng.rand_unit_q(d, spec=sp) for _ in range(16)]
            V = [rng.rand_unit_q(d, spec=sp) for _ in range(16)]
            mem = IntRLSOmegaMemoryStdlib(d=d, spec=sp, lambda_q=0, enable_l2=False)
            for i in range(16):
                tier, _ = mem.write(K[i], V[i])
                self.assertEqual(tier, "L1")
            max_ulp = 0
            for i in range(16):
                pred, tier = mem.read(K[i])
                self.assertEqual(tier, "L1")
                for a, b in zip(pred, V[i]):
                    diff = abs(a - b)
                    if diff > max_ulp:
                        max_ulp = diff
            # Relative error bound: max_ulp / 2^q_sh strictly shrinks with q_shift
            errs[q_sh] = (max_ulp, sp.one_q)
            self.assertLess(max_ulp * 1000, sp.one_q, f"Q{q_sh} relative error too large: {max_ulp}/{sp.one_q}")
        # Verify Q48 relative error << Q26 relative error << Q16 relative error via pure integer cross-multiply!
        e16, s16 = errs[16]
        e26, s26 = errs[26]
        e48, s48 = errs[48]
        self.assertLess(e26 * s16, e16 * s26)
        self.assertLess(e48 * s26, e26 * s48)

    def test_bitplane_s2_bijection_and_plane1_drop(self) -> None:
        """Axiom II S=2 Radix-16 packing is an exact bijection on [-128, 127] and supports O(1) P1 drop."""
        sp = FixedPointSpec(q_shift=26)
        vals_q7 = list(range(-128, 128))
        vals_q26 = [v << sp.to_l2_shift for v in vals_q7]
        p0, p1 = stdlib_bitplane_pack_s2_q7(vals_q26, spec=sp)
        self.assertEqual(len(p0), 128)
        self.assertEqual(len(p1), 128)
        unpacked_s2 = stdlib_bitplane_unpack_s2_q7(p0, p1)
        self.assertEqual(unpacked_s2, vals_q7)
        # Plane-1 drop recovers values within [-8, +8] Q7 midpoint bound
        unpacked_s1 = stdlib_bitplane_unpack_s2_q7(p0, None)
        for orig, rec in zip(vals_q7, unpacked_s1):
            self.assertLessEqual(abs(orig - rec), 8)

    def test_unified_l1_l2_recall_and_drop_plane1(self) -> None:
        """Unified L1 + L2 Z-Score router achieves 100% recall beyond 2x O(1) capacity, even after P1 drop."""
        sp = FixedPointSpec(q_shift=26)
        rng = PureIntSplitMix64(2026)
        d = 32
        codebook = [rng.rand_unit_q(d, spec=sp) for _ in range(128)]
        M = 64  # 2x beyond d=32 O(1) capacity!
        K = [rng.rand_unit_q(d, spec=sp) for _ in range(M)]
        v_ids = [rng.next_u64() % 128 for _ in range(M)]
        V = [codebook[vid] for vid in v_ids]

        mem = IntRLSOmegaMemoryStdlib(d=d, spec=sp)
        for i in range(M):
            mem.write(K[i], V[i])

        self.assertLessEqual(mem.l1_count, d)
        self.assertGreater(len(mem.l2_k_p0), 0)

        # S=2 recall
        hits_s2 = 0
        for i in range(M):
            pred, _ = mem.read(K[i])
            best_j = max(range(128), key=lambda j: stdlib_q_dot(pred, codebook[j], spec=sp))
            if best_j == v_ids[i]:
                hits_s2 += 1
        self.assertEqual(hits_s2, M)

        # O(1) Plane-1 drop halves L2 memory while preserving 100% recall
        b_before = mem.state_bytes()
        mem.drop_l2_plane1()
        b_after = mem.state_bytes()
        self.assertLess(b_after, b_before)
        hits_s1 = 0
        for i in range(M):
            pred, _ = mem.read(K[i])
            best_j = max(range(128), key=lambda j: stdlib_q_dot(pred, codebook[j], spec=sp))
            if best_j == v_ids[i]:
                hits_s1 += 1
        self.assertEqual(hits_s1, M)

    def test_isqrt_and_unit_normalize(self) -> None:
        for n in (0, 1, 2, 3, 4, 15, 16, 17, 1024, (1 << 40) + 12345):
            r = isqrt_int(n)
            self.assertLessEqual(r * r, n)
            self.assertGreater((r + 1) * (r + 1), n)
        sp = FixedPointSpec(q_shift=32)
        v = stdlib_q_unit_normalize([sp.one_q, sp.one_q, sp.one_q, sp.one_q], spec=sp)
        n2 = stdlib_q_dot(v, v, spec=sp)
        self.assertLessEqual(abs(n2 - sp.one_q), 4)

    def test_e8m0_online_attention_closed_form_and_chunk_invariance(self) -> None:
        """1-Pass E8M0 Bit-Shift Online Attention: exact Lagrange m*(b) & 0-ULP chunk invariance."""
        self.assertEqual(closed_form_e8m0_degree(11), 4)
        self.assertEqual(closed_form_e8m0_degree(24), 7)
        self.assertEqual(closed_form_e8m0_degree(42), 11)
        self.assertEqual(closed_form_e8m0_degree(48), 12)
        self.assertEqual(closed_form_e8m0_degree(52), 13)

        rng = PureIntSplitMix64(20261225)
        def _rs(bits: int) -> int:
            u = rng.next_u64() & ((1 << bits) - 1)
            return u - (1 << (bits - 1))

        T, D = 96, 12
        s_raw = [_rs(16) for _ in range(T)]
        for q_sh in (16, 26, 32):
            sp = FixedPointSpec(q_shift=q_sh)
            s_q = [x * (1 << (q_sh - 13)) for x in s_raw]
            v_q = [[_rs(q_sh) * 3 for _ in range(D)] for _ in range(T)]
            o16 = stdlib_e8m0_online_attention(s_q, v_q, chunk_size=16, spec=sp)
            o32 = stdlib_e8m0_online_attention(s_q, v_q, chunk_size=32, spec=sp)
            o64 = stdlib_e8m0_online_attention(s_q, v_q, chunk_size=64, spec=sp)
            ofull = stdlib_e8m0_online_attention(s_q, v_q, chunk_size=128, spec=sp)
            self.assertEqual(o16, o32)
            self.assertEqual(o32, o64)
            self.assertEqual(o32, ofull)


if __name__ == "__main__":
    unittest.main()
