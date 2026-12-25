#!/usr/bin/env python3
"""Regression suite verifying self-audit code & kernel fixes (zero external deps)."""
from __future__ import annotations

import ast
import math
import pathlib
import sys
import unittest
from fractions import Fraction

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "allint4" / "core"))
sys.path.insert(0, str(REPO / "allint4" / "systems"))

from allint4.core import pure_int_lib, q32_deterministic, zero_exp_attention
from allint4.systems import precision_type_checker as ptc


class TestSelfAuditFixes(unittest.TestCase):
    def test_01_e5m3_dyadic_row_pruning_soundness(self) -> None:
        """Defect #1: E5M3_DYADIC must never fall back to Fraction(0) in row pruning."""
        ks = [0.4, 0.25, 0.18, 0.10, 0.05, 0.02]
        ms = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
        for mode in ("dual", "vo"):
            cert_out = ptc.prune_and_assign_outward(
                ks, ms, target_bits=8, theta=0.1, mode=mode,
                scale_disc=ptc.ScaleDiscipline.E5M3_DYADIC,
            )
            cert_opt = ptc.prune_and_assign_marginal_optimal(
                ks, ms, target_bits=8, mode=mode,
                scale_disc=ptc.ScaleDiscipline.E5M3_DYADIC,
            )
            for cert in (cert_out, cert_opt):
                self.assertTrue(cert.sound)
                self.assertGreater(cert.quant_err_exact, Fraction(0))
                self.assertLessEqual(cert.total_err_exact, cert.budget_exact)
                fk_max = Fraction(cert.k_max)
                fm_max = Fraction(cert.m_max)
                true_q = Fraction(0)
                for j in cert.active_indices:
                    s = cert.depths[j]
                    self.assertIsNotNone(s)
                    u = ptc.single_operand_error_bound_exact(
                        s, ptc.SliceEncoding.TC, ptc.ScaleDiscipline.E5M3_DYADIC
                    )
                    err_j = ptc.bilinear_error_bound_exact(u, u) if mode == "dual" else u
                    rho_j = (Fraction(abs(ks[j])) / fk_max) * (Fraction(abs(ms[j])) / fm_max)
                    true_q += rho_j * err_j
                self.assertLessEqual(true_q, cert.quant_err_exact)
                self.assertLessEqual(cert.prune_err_exact + true_q, cert.budget_exact)

    def test_02_q32_deterministic_zero_libm_and_zero_drift(self) -> None:
        """Defect #2: q32_deterministic.py must have zero math.exp/math.sqrt and pass self_test."""
        src = (REPO / "allint4" / "core" / "q32_deterministic.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "math")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "math")
        res = q32_deterministic.self_test()
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["zero_drift_audit"]["batch_ieee754_bit_diffs"], 0.0)
        self.assertEqual(res["zero_drift_audit"]["cache_ieee754_bit_diffs"], 0.0)

    def test_03_cuda_fwht128_pure_int_kernel_zero_float(self) -> None:
        """Defect #3: pure-int FWHT-128 CUDA kernel must contain zero float/libm calls."""
        src = (REPO / "hardware" / "kernels" / "cuda_fused_fwht128_quant.cu").read_text()
        marker = "__global__ void fused_fwht128_e8m0_int4_pure_int_kernel"
        self.assertIn(marker, src)
        part_b_code = "\n".join(
            line.split("//", 1)[0] for line in src[src.index(marker):].splitlines()
        )
        for forbidden in ("float", "frexpf", "ceilf", "ldexpf", "fabsf", "__bfloat16"):
            self.assertNotIn(forbidden, part_b_code)

    def test_04_cubic_inner_zero_jump_and_zero_float_audit(self) -> None:
        """Defect #10: cubic_inner eliminates the 2^-p jump at x=-p and passes zero-float audit."""
        self.assertEqual(pure_int_lib.audit_zero_float_source(zero_exp_attention.__file__), [])
        sp = pure_int_lib.FixedPointSpec(26)
        p = 8
        s0 = 0
        s_just_above = -(p << sp.q_shift) + (1 << (sp.q_shift - 6))
        s_at_cut = -(p << sp.q_shift)
        w_quad = zero_exp_attention.stdlib_zero_exp_weights([s0, s_just_above], p=p, mode="quad_inner", spec=sp)
        w_cubic = zero_exp_attention.stdlib_zero_exp_weights([s0, s_just_above], p=p, mode="cubic_inner", spec=sp)
        w_cubic_cut = zero_exp_attention.stdlib_zero_exp_weights([s0, s_at_cut], p=p, mode="cubic_inner", spec=sp)
        self.assertGreater(w_quad[1], 100000)
        self.assertEqual(w_cubic[1], 0)
        self.assertEqual(w_cubic_cut[1], 0)

        xs = [0.0, -0.5, -1.0, -2.0, -3.0]
        s_q = [int(round(x * sp.one_q)) for x in xs]
        w_c = zero_exp_attention.stdlib_zero_exp_weights(s_q, p=16, mode="cubic_inner", spec=sp)
        for i in range(len(w_c) - 1):
            self.assertGreater(w_c[i], w_c[i + 1])
        exps = [math.exp(x) for x in xs]
        sm = [e / sum(exps) for e in exps]
        probs_c = [w / sp.one_q for w in w_c]
        max_err = max(abs(a - b) for a, b in zip(probs_c, sm))
        self.assertLess(max_err, 5e-3)

    def test_05_optimizer_byte_accounting_consistency(self) -> None:
        """Verify corrected 2.03125 B/param (3.94x) state accounting in orthfisher_e8m0_adamw.py."""
        opt_src = (REPO / "allint4" / "core" / "orthfisher_e8m0_adamw.py").read_text()
        self.assertNotIn("4.06 vs 16.0", opt_src)
        self.assertIn("2.03125", opt_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
