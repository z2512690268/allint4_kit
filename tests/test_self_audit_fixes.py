#!/usr/bin/env python3
"""Regression suite verifying all self-audit code/kernel/doc fixes (zero external deps)."""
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
from allint4.core.int_rls_memory import IntRLSOmegaMemoryStdlib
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
                # Cross-check against exact single/bilinear operand error bounds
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
        # Test continuity approaching x = -p from above: x = -p + eps -> weight -> 0 (no 2^-p jump!)
        s0 = 0
        s_just_above = -(p << sp.q_shift) + (1 << (sp.q_shift - 6))  # -p + 1/64
        s_at_cut = -(p << sp.q_shift)
        w_quad = zero_exp_attention.stdlib_zero_exp_weights([s0, s_just_above], p=p, mode="quad_inner", spec=sp)
        w_cubic = zero_exp_attention.stdlib_zero_exp_weights([s0, s_just_above], p=p, mode="cubic_inner", spec=sp)
        w_cubic_cut = zero_exp_attention.stdlib_zero_exp_weights([s0, s_at_cut], p=p, mode="cubic_inner", spec=sp)
        # quad_inner has ~2^-8 = 0.0039 jump; cubic_inner is O((1/64)^8) == 0 in Q26!
        self.assertGreater(w_quad[1], 100000)
        self.assertEqual(w_cubic[1], 0)
        self.assertEqual(w_cubic_cut[1], 0)

        # Monotonicity & O(1/p^2) accuracy vs exp on [-3, 0]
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

    def test_05_int_rls_forget_gate_and_bounded_l2(self) -> None:
        """Defect #9: forget_shift unlocks L1 past rank d, l2_max_entries bounds L2, zero float."""
        self.assertEqual(pure_int_lib.audit_zero_float_source(REPO / "allint4" / "core" / "int_rls_memory.py"), [])
        sp = pure_int_lib.FixedPointSpec(20)
        d = 4
        mem = IntRLSOmegaMemoryStdlib(d=d, spec=sp, forget_shift=2, l2_max_entries=3)
        # Write 12 orthogonal/cycling basis vectors -> L1 must continue admitting past d=4!
        l1_hits = 0
        for step in range(12):
            k = [sp.one_q if i == (step % d) else 0 for i in range(d)]
            v = [((step + 1) << (sp.q_shift - 4)) if i == (step % d) else 0 for i in range(d)]
            dst, _ = mem.write(k, v)
            if dst == "L1":
                l1_hits += 1
        self.assertGreater(l1_hits, d, "forget_shift must prevent permanent L1 freeze at d")
        # Force L2 spills with bounded l2_max_entries=3
        mem_cap = IntRLSOmegaMemoryStdlib(d=d, spec=sp, gamma_min_q=sp.one_q * 2, l2_max_entries=3)
        for step in range(7):
            k = [sp.one_q if i == (step % d) else 0 for i in range(d)]
            mem_cap.write(k, k)
        self.assertEqual(len(mem_cap.l2_k_p0), 3)
        self.assertEqual(mem_cap.l2_eviction_count, 4)

    def test_06_docs_and_byte_accounting_consistency(self) -> None:
        """Defects #5, #6, #7, #11: fixed byte accounting, NestQuant citation, retracted lossless claim."""
        opt_src = (REPO / "allint4" / "core" / "orthfisher_e8m0_adamw.py").read_text()
        art22 = (REPO / "docs" / "articles" / "22_zero_float_optimizer_and_e8m0_underflow.md").read_text()
        art24 = (REPO / "docs" / "articles" / "24_zero_training_structural_absorption_and_shared_vocab.md").read_text()
        readme = (REPO / "README.md").read_text()
        self.assertNotIn("4.06 vs 16.0", opt_src)
        self.assertNotIn("4.06 vs 16.0", art22)
        self.assertIn("2.03125", opt_src)
        self.assertIn("2.03125", art22)
        self.assertIn("2502.09720", readme)
        self.assertTrue((REPO / "benchmarks" / "h20_p2_e8_mmlu.py").exists())
        self.assertNotIn("无损换壳", art24.splitlines()[0])

    def test_07_intrls_v2_anisotropic_llm_keys_and_zero_float(self) -> None:
        """IntRLS-Omega v2 (causal K/V centering + 2^-10 ridge) handles strongly anisotropic LLM keys."""
        from allint4.core.int_rls_memory import IntRLSOmegaMemoryStdlib
        from allint4.core.pure_int_lib import FixedPointSpec, audit_zero_float_source, stdlib_q_unit_normalize

        sp = FixedPointSpec(26)
        d = 16
        one = sp.one_q
        base_k = [one // 4] * d
        base_v = [one // 4] * d
        keys, vals = [], []
        for idx in range(12):
            k = list(base_k)
            k[idx] += one // 2
            k[(idx + 1) % d] -= one // 3
            v = list(base_v)
            v[idx] += one // 2
            keys.append(stdlib_q_unit_normalize(k, spec=sp))
            vals.append(v)

        mem_v1 = IntRLSOmegaMemoryStdlib(d=d, spec=sp, enable_l2=False)
        mem_v2 = IntRLSOmegaMemoryStdlib(d=d, spec=sp, enable_l2=True, v2_preset=True)
        for k, v in zip(keys, vals):
            mem_v1.write(k, v)
            mem_v2.write(k, v)

        self.assertGreater(mem_v2.l1_count, mem_v1.l1_count)
        self.assertGreaterEqual(mem_v2.l1_count, 10)
        hits = 0
        for fi, k in enumerate(keys):
            v_hat, _ = mem_v2.read(k)
            best = max(range(len(vals)), key=lambda j: sum(v_hat[c] * vals[j][c] for c in range(d)))
            if best == fi:
                hits += 1
        self.assertEqual(hits, len(keys))
        self.assertEqual(audit_zero_float_source(REPO / "allint4" / "core" / "int_rls_memory.py"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
