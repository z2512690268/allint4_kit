#!/usr/bin/env python3
"""
Zero-Dependency Pure-Integer Unit Tests for `pure_int_lib.py` & `zero_exp_attention.py`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_CORE = _REPO / "allint4" / "core"
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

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


class TestPureIntLib(unittest.TestCase):
    def test_zero_float_ast_audit(self) -> None:
        """pure_int_lib.py and zero_exp_attention.py must contain 0 float violations."""
        for fname in ("pure_int_lib.py", "zero_exp_attention.py"):
            violations = audit_zero_float_source(_CORE / fname)
            self.assertEqual(violations, [], f"Float violations found in {fname}: {violations}")

    def test_zero_exp_quad_inner_finite_support_and_sum(self) -> None:
        """Zero-calibration Quadratic-Inner Power-ReLU produces exact 0 outside [-p, 0] and sums to ~1."""
        for q_sh in (16, 26, 32, 48):
            sp = FixedPointSpec(q_shift=q_sh)
            scores = [0, -sp.one_q, -(2 << q_sh), -(8 << q_sh), -(16 << q_sh), -(24 << q_sh)]
            for p_val in (4, 8, 16):
                w = stdlib_zero_exp_weights(scores, p=p_val, mode="quad_inner", spec=sp)
                self.assertGreater(w[0], w[1])
                self.assertGreater(w[1], w[2])
                if p_val <= 8:
                    self.assertEqual(w[3], 0)
                if p_val <= 16:
                    self.assertEqual(w[4], 0)
                self.assertEqual(w[5], 0)
                self.assertLessEqual(abs(sum(w) - sp.one_q), len(scores))

    def test_bitplane_s2_bijection_and_plane1_drop(self) -> None:
        """S=2 Radix-16 packing is an exact bijection on [-128, 127] and supports O(1) P1 drop."""
        sp = FixedPointSpec(q_shift=26)
        vals_q7 = list(range(-128, 128))
        vals_q26 = [v << sp.to_l2_shift for v in vals_q7]
        p0, p1 = stdlib_bitplane_pack_s2_q7(vals_q26, spec=sp)
        self.assertEqual(len(p0), 128)
        self.assertEqual(len(p1), 128)
        unpacked_s2 = stdlib_bitplane_unpack_s2_q7(p0, p1)
        self.assertEqual(unpacked_s2, vals_q7)
        unpacked_s1 = stdlib_bitplane_unpack_s2_q7(p0, None)
        for orig, rec in zip(vals_q7, unpacked_s1):
            self.assertLessEqual(abs(orig - rec), 8)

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
