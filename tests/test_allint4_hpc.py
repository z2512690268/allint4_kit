#!/usr/bin/env python3
"""Unit tests and adversarial regression suite for the standalone allint4_hpc module."""
from __future__ import annotations
import sys, pathlib
_HPC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "allint4" / "hpc")
if _HPC_DIR not in sys.path: sys.path.insert(0, _HPC_DIR)

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if (ROOT.parent / "modules").is_dir():
    sys.path.insert(0, str(ROOT.parent / "modules"))

import allint4_hpc as hpc

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


class TestAllInt4HPC(unittest.TestCase):
    def test_01_builtin_self_test(self):
        res = hpc.self_test()
        self.assertEqual(res["status"], "PASS", f"self_test failed: {res}")

    def test_02_hardware_probe_and_overflow_domain(self):
        prof = hpc.probe_hardware("numpy" if np is not None else "python")
        self.assertTrue(prof.native_fp64_is_real)
        self.assertFalse(prof.silent_fp32_downcast)
        self.assertEqual(hpc.max_safe_k_int32(4), (2 ** 31 - 1) // 64)
        self.assertEqual(hpc.max_safe_k_int32(6), (2 ** 31 - 1) // 1024)
        self.assertEqual(hpc.max_safe_k_int32(7), (2 ** 31 - 1) // 4096)
        # Worked example: K=4096, S=16, b=4 -> M_diag=2^22, w=23, G=10
        self.assertEqual(hpc.max_diags_per_int64_limb(4096, 16, 4), 10)
        # Domain precondition w <= 61 must reject b=7, S=1, K=2^51 (M_diag=2^63, w=64)
        with self.assertRaises(OverflowError):
            hpc.max_diags_per_int64_limb(1 << 51, 1, 7)

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_03_double_double_int64_lossless_roundtrip(self):
        vals = np.array([0, 1, -1, (1 << 62) - 123456789, -(1 << 62) + 987654321, (1 << 53) + 17], dtype=np.int64)
        dd = hpc.DoubleDouble.from_int64(vals)
        for v, hi, lo in zip(vals.tolist(), dd.hi.tolist(), dd.lo.tolist()):
            self.assertEqual(Fraction(hi) + Fraction(lo), Fraction(v))

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_04_adversarial_midpoint_counterexample_and_certification(self):
        """
        Regression test for the exact triangular rounding-midpoint counterexample:
        M=N=16, K=512, b=7, S=12, A_ik = 1 + 2^-42, B_jk = 1 + 2^-11 + 2^-42.
        Uncertified triangular S=12 drops slice pair (6,6) -> 100% 1-ULP error.
        Certified midpoint-guard + rational fallback achieves 0/256 errors!
        """
        eng = hpc.AllInt4Engine(device="numpy")
        A = np.full((16, 512), 1.0 + 2.0 ** -42, dtype=np.float64)
        B = np.full((16, 512), 1.0 + 2.0 ** -11 + 2.0 ** -42, dtype=np.float64)
        exact_val = float(
            Fraction(512)
            * (1 + Fraction(1, 2 ** 42))
            * (1 + Fraction(1, 2 ** 11) + Fraction(1, 2 ** 42))
        )
        self.assertEqual(exact_val.hex(), "0x1.0020000000801p+9")

        C_uncert = eng.matmul(A, B, n_slices=12, bits=7, rule="lt", certified_exact=False)
        self.assertEqual(C_uncert[0, 0].hex(), "0x1.0020000000800p+9")
        self.assertEqual(hpc.ieee754_bit_mismatches(C_uncert, np.full((16, 16), exact_val)), 256)

        C_cert, st = eng.matmul(A, B, n_slices=12, bits=7, rule="lt", certified_exact=True, return_stats=True)
        self.assertEqual(st["ambiguous_fallback_count"], 256)
        self.assertEqual(hpc.ieee754_bit_mismatches(C_cert, np.full((16, 16), exact_val)), 0)
        self.assertEqual(C_cert[0, 0].hex(), "0x1.0020000000801p+9")

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_05_encoder_zero_rows_subnormals_extreme_spread_and_53bit_dot(self):
        X = np.array([
            [0.0, 0.0, 0.0],
            [2.0 ** 1023, 2.0 ** -1022, -1.0],
            [2.0 ** -1050, -2.0 ** -1055, 0.0],
            [1.0, 1.0 + 2.0 ** -52, -1.0 - 2.0 ** -51],
        ], dtype=np.float64)
        for b, S in [(4, 18), (6, 12), (7, 12)]:
            sl, sc, re, ex = hpc.encode_ieee754_i64_np(X, n_slices=S, bits=b)
            self.assertTrue(bool(ex[0]))
            self.assertFalse(bool(ex[1]))  # 2^1023 and 2^-1022 span >2000 bits -> truncated!
            self.assertTrue(bool(ex[3]))   # Normal O(1) row -> 0 quantization error!
            self.assertTrue(all(np.all(s[0] == 0) for s in sl))

        # Exact 53-bit significand separation in exact_int64_dot
        self.assertEqual(hpc.exact_int64_dot(np.array([1.0]), np.array([1.0])), 1.0)
        self.assertEqual(hpc.exact_int64_dot(np.array([1.0]), np.array([1.0 + 2.0 ** -52])), 1.0 + 2.0 ** -52)
        # Rational accuracy check on cancelling vector
        v1 = np.array([1.0, 2.0 ** -52, -1.0], dtype=np.float64)
        v2 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        self.assertEqual(hpc.exact_int64_dot(v1, v2), 2.0 ** -52)

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_06_linear_ir_near_singular_balanced_matrix_and_dd106(self):
        """
        Verify balanced near-singular A = [[1, 1], [1, 1 + 2^-38]] (kappa ~ 1.1e12):
        FP32 inner LU cannot solve it (singular in FP32), whereas higher guard-precision
        inner LU + AllINT4 DD106 residual refinement solves it cleanly!
        """
        eng = hpc.AllInt4Engine(device="numpy")
        A = np.array([[1.0, 1.0], [1.0, 1.0 + 2.0 ** -38]], dtype=np.float64)
        x_true = np.array([1.25, -0.75], dtype=np.float64)
        b = A @ x_true
        res_fp32_lu = hpc.solve_linear_ir(A, b, engine=eng, equilibrate=True, use_fp32_inner_lu=True, s_out=15, bits=7)
        self.assertFalse(res_fp32_lu["converged"])

        res_guard_dd = hpc.solve_linear_ir(
            A, b, engine=eng, equilibrate=True, use_fp32_inner_lu=False,
            s_out=15, bits=7, residual_precision="dd106", tol=1e-24
        )
        self.assertTrue(res_guard_dd["converged"])
        self.assertLess(res_guard_dd["final_eq_rel_residual"], 1e-24)

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_07_poisson_2d_flux_control_and_dd106(self):
        rng = np.random.default_rng(99)
        kf = np.ones((24, 24), dtype=np.float64)
        kf[8:16, 8:16] = 1e8
        rhs = rng.standard_normal((24, 24))
        res_fp32 = hpc.solve_poisson_2d_pcg(rhs, kappa_field=kf, tol=1e-14, max_iters=400, simulate_fp32_downcast=True)
        res_exp64 = hpc.solve_poisson_2d_pcg(rhs, kappa_field=kf, tol=1e-14, max_iters=400, precision="fp64", stencil_form="expanded")
        res_flux64 = hpc.solve_poisson_2d_pcg(rhs, kappa_field=kf, tol=1e-14, max_iters=400, precision="fp64", stencil_form="flux")
        res_dd106 = hpc.solve_poisson_2d_pcg(rhs, kappa_field=kf, tol=1e-14, max_iters=400, precision="dd106")
        self.assertFalse(res_fp32["converged"])
        self.assertLess(res_exp64["backward_error"], 1e-14)
        self.assertLess(res_flux64["backward_error"], 1e-14)
        self.assertTrue(res_dd106["converged"])
        self.assertLess(res_dd106["true_dd_rel_residual"], 1e-14)

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_08_eigensolver_and_nbody_determinism(self):
        rng = np.random.default_rng(77)
        eng = hpc.AllInt4Engine(device="numpy")
        M = rng.standard_normal((24, 24))
        M = 0.5 * (M + M.T)
        res_e = hpc.eigsh_subspace(M, k=3, p_oversample=4, engine=eng, n_slices=11, bits=7, max_iters=100, tol=1e-13)
        self.assertTrue(res_e["converged"])
        self.assertLess(res_e["rel_residual"], 1e-12)
        self.assertLess(res_e["orthogonality_error"], 1e-14)

        pos = rng.standard_normal((16, 3))
        vel = 0.05 * rng.standard_normal((16, 3))
        mass = rng.uniform(0.5, 2.0, size=16)
        r1 = hpc.nbody_symplectic_integrate(pos, vel, mass, dt=1e-3, n_steps=15, integrator="yoshida4")
        perm = rng.permutation(16)
        inv_perm = np.argsort(perm)
        r2 = hpc.nbody_symplectic_integrate(pos[perm], vel[perm], mass[perm], dt=1e-3, n_steps=15, integrator="yoshida4")
        self.assertEqual(hpc.ieee754_bit_mismatches(r1["pos"], r2["pos"][inv_perm]), 0)
        self.assertEqual(hpc.ieee754_bit_mismatches(r1["vel"], r2["vel"][inv_perm]), 0)

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_09_soundness_counterexamples_and_cpp_parity(self):
        from fractions import Fraction
        eng = hpc.AllInt4Engine(device="numpy")

        # 1. Exact integer bit_length() boundary for w=62 (float log2(2^61+1) == 61.0 would fail!)
        # K = 2^55, S = 1, b = 4 -> M_diag = 2^55 * 64 = 2^61 -> w = 62 -> must raise OverflowError
        with self.assertRaises(OverflowError):
            hpc.max_diags_per_int64_limb(K=1 << 55, n_slices=1, bits=4)
        # K = 2^55 - 1, S = 1, b = 4 -> M_diag = 2^61 - 64 -> w = 61 -> G = 1
        self.assertEqual(hpc.max_diags_per_int64_limb(K=(1 << 55) - 1, n_slices=1, bits=4), 1)

        # 2. Counterexample 1: normal output whose DD low component is below min subnormal 2^-1074
        A1 = np.array([[1.5 * (2.0 ** -511)]], dtype=np.float64)
        B1 = np.array([[(1.0 + 2.0 ** -52) * (2.0 ** -511)]], dtype=np.float64)
        C1, st1 = eng.matmul(A1, B1, n_slices=12, bits=7, rule="full", certified_exact=True, return_stats=True)
        ref1 = float(Fraction(float(A1[0, 0])) * Fraction(float(B1[0, 0])))
        self.assertGreaterEqual(st1["ambiguous_fallback_count"], 1)
        self.assertEqual(hpc.ieee754_bit_mismatches(C1, np.array([[ref1]])), 0)

        # 3. Counterexample 2: severe cross-limb cancellation (2^-52, -2^-52, 2^-110, 2^-163, 2^-220)
        A2 = np.array([[2.0 ** -26, -1.0, 2.0 ** -55, 2.0 ** -81, 2.0 ** -110, 0.0]], dtype=np.float64)
        B2 = np.array([[2.0 ** -26, 2.0 ** -52, 2.0 ** -55, 2.0 ** -82, 2.0 ** -110, 1.0]], dtype=np.float64)
        C2, st2 = eng.matmul(A2, B2, n_slices=16, bits=7, rule="full", certified_exact=True, return_stats=True)
        ref2 = float(sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(A2[0], B2[0])))
        self.assertEqual(float(C2[0, 0]).hex(), "0x1.0000000000001p-110")
        self.assertEqual(hpc.ieee754_bit_mismatches(C2, np.array([[ref2]])), 0)

        # 4. Counterexample 3: encoding truncation loses 2^-100; universal fallback MUST use original inputs
        A3 = np.array([[1.0, 2.0 ** -53, 2.0 ** -100]], dtype=np.float64)
        B3 = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
        C3, st3 = eng.matmul(A3, B3, n_slices=12, bits=7, rule="full", certified_exact=True, return_stats=True)
        self.assertGreaterEqual(st3["ambiguous_fallback_count"], 1)
        self.assertEqual(float(C3[0, 0]).hex(), "0x1.0000000000001p+0")

        # 5. Counterexample 4: exact_int64_dot (Kulisch/Neal superaccumulator) under wide cancellation
        x4 = np.array([1.0, 2.0 ** -60, -1.0], dtype=np.float64)
        y4 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        self.assertEqual(hpc.exact_int64_dot(x4, y4), 2.0 ** -60)
        # Verify permutation invariance across all 6 permutations of x4
        for perm in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
            self.assertEqual(hpc.exact_int64_dot(x4[perm], y4[perm]), 2.0 ** -60)

        # 6. Exact 0-bit-diff parity between C++/OpenMP finalizer and pure-NumPy finalizer
        rng = np.random.default_rng(123)
        Am = rng.standard_normal((32, 64))
        Bm = rng.standard_normal((32, 64))
        sa, sca, ea, _ = hpc.encode_ieee754_i64_np(Am, n_slices=12, bits=7)
        sb, scb, eb, _ = hpc.encode_ieee754_i64_np(Bm, n_slices=12, bits=7)
        limbs, _, _ = eng._execute_sliced_int64_limbs(sa, [s.T for s in sb], 32, 32, 64, 12, 7, "lt", False)
        dd_cpp, _, _, p_cpp = hpc.reconstruct_limbs_to_dd_with_bounds(limbs, 7, sca, scb, ea, eb, use_cpp_ext=True)
        dd_np, _, _, p_np = hpc.reconstruct_limbs_to_dd_with_bounds(limbs, 7, sca, scb, ea, eb, use_cpp_ext=False)
        self.assertEqual(p_np, "host_numpy_dd106")
        self.assertEqual(hpc.ieee754_bit_mismatches(dd_cpp.hi, dd_np.hi), 0)
        self.assertEqual(hpc.ieee754_bit_mismatches(dd_cpp.lo, dd_np.lo), 0)

        # 7. Counterexample 5: eps_q / tail_factor underflow at huge slice counts (bits=4, n_slices=270)
        x_tiny = 1.25 * (2.0 ** -178)
        A5 = np.array([[2.0 ** 900, x_tiny]], dtype=np.float64)
        B5 = np.array([[0.0, 1.0]], dtype=np.float64)
        for disable_cpp in (False, True):
            saved_cache, saved_tried = hpc._CPP_EXT_CACHE, hpc._CPP_EXT_TRIED
            try:
                if disable_cpp:
                    hpc._CPP_EXT_CACHE = None
                    hpc._CPP_EXT_TRIED = True
                for rule in ("full", "lt"):
                    C5, st5 = eng.matmul(A5, B5, n_slices=270, bits=4, rule=rule, certified_exact=True, return_stats=True)
                    self.assertGreaterEqual(st5["ambiguous_fallback_count"], 1)
                    self.assertEqual(float(C5[0, 0]), x_tiny)
            finally:
                hpc._CPP_EXT_CACHE, hpc._CPP_EXT_TRIED = saved_cache, saved_tried

        # 8. Counterexample 6 (P0-1): triangular tail underflow lifted by nextafter at (269, lt) & (268, le)
        a_ce = float.fromhex("0x1.1dddddddddddep+450")
        b_ce = float.fromhex("0x1.7777777777778p-568")
        A6 = np.array([[a_ce, b_ce]], dtype=np.float64)
        B6 = np.array([[b_ce, a_ce]], dtype=np.float64)
        exact_ce = float(Fraction(a_ce) * Fraction(b_ce) + Fraction(b_ce) * Fraction(a_ce))
        exact_sq = float(Fraction(a_ce) * Fraction(a_ce) + Fraction(b_ce) * Fraction(b_ce))
        for disable_cpp in (False, True):
            saved_cache, saved_tried = hpc._CPP_EXT_CACHE, hpc._CPP_EXT_TRIED
            try:
                if disable_cpp:
                    hpc._CPP_EXT_CACHE = None
                    hpc._CPP_EXT_TRIED = True
                elif hpc.get_cpp_ext() is None:
                    continue
                for n_sl, rule in ((269, "lt"), (268, "le")):
                    C6, st6 = eng.matmul(A6, B6, n_slices=n_sl, bits=4, rule=rule, certified_exact=True, return_stats=True)
                    self.assertGreaterEqual(st6["ambiguous_fallback_count"], 1)
                    self.assertEqual(hpc.ieee754_bit_mismatches(C6, np.array([[exact_ce]])), 0)
                    C6_sq, st6_sq = eng.matmul(A6, A6, n_slices=n_sl, bits=4, rule=rule, certified_exact=True, return_stats=True)
                    self.assertGreaterEqual(st6_sq["ambiguous_fallback_count"], 1)
                    self.assertEqual(hpc.ieee754_bit_mismatches(C6_sq, np.array([[exact_sq]])), 0)
            finally:
                hpc._CPP_EXT_CACHE, hpc._CPP_EXT_TRIED = saved_cache, saved_tried

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_10_linear_ir_extreme_scales_and_max_ulp_unsigned(self):
        eng = hpc.AllInt4Engine(device="numpy")

        # P0-2a: Extreme large RHS b=[2^1023] with A=[[257/256]]
        A_hi = np.array([[257.0 / 256.0]], dtype=np.float64)
        b_hi = np.array([2.0 ** 1023], dtype=np.float64)
        res_hi = hpc.solve_linear_ir(A_hi, b_hi, engine=eng, use_fp32_inner_lu=False, tol=1e-15)
        self.assertTrue(res_hi["converged"])
        self.assertTrue(np.all(np.isfinite(res_hi["x"])))
        self.assertLessEqual(res_hi["final_orig_fp64_rel_residual"], 1e-15)
        # Verify exact Fraction residual matches
        x_hi = Fraction(float(res_hi["x"][0]))
        true_eta_hi = float(abs(Fraction(float(b_hi[0])) - Fraction(257, 256) * x_hi) / (Fraction(257, 256) * abs(x_hi) + Fraction(float(b_hi[0]))))
        self.assertLessEqual(true_eta_hi, 1e-15)

        # With max_iters=1 and s_in=2 (coarse inner factor), must NOT falsely report converged!
        res_hi_1 = hpc.solve_linear_ir(A_hi, b_hi, engine=eng, use_fp32_inner_lu=False, max_iters=1, tol=1e-15)
        self.assertFalse(res_hi_1["converged"])
        self.assertGreater(res_hi_1["final_orig_fp64_rel_residual"], 1e-6)

        # P0-2c: 64 -> 65 dim DD106 residual certification consistency (single Kulisch b - A*x_hi - A*x_lo)
        for n_dim in (64, 65):
            A_dd = np.eye(n_dim, dtype=np.float64)
            A_dd[0, 1:64] = 2.0 ** -54
            r_dd = hpc.solve_linear_ir(A_dd, np.ones(n_dim, dtype=np.float64), residual_precision="dd106", s_out=13)
            self.assertFalse(r_dd["converged"], f"n={n_dim} must NOT false-converge")
            self.assertGreater(r_dd["final_orig_fp64_rel_residual"], 1e-15)
        A_dd16 = np.eye(65, dtype=np.float64)
        A_dd16[0, 1:] = 577.0 * (2.0 ** -64)
        r_dd16 = hpc.solve_linear_ir(A_dd16, np.ones(65, dtype=np.float64), residual_precision="dd106", s_out=16)
        self.assertFalse(r_dd16["converged"], "n=65 s_out=16 must NOT false-converge")

        # P0-2b: Subnormal RHS b=[2^-1050] with A=[[1.0]] (default FP32 inner LU)
        A_lo = np.array([[1.0]], dtype=np.float64)
        b_lo = np.array([2.0 ** -1050], dtype=np.float64)
        res_lo = hpc.solve_linear_ir(A_lo, b_lo, engine=eng)
        self.assertTrue(res_lo["converged"])
        self.assertEqual(float(res_lo["x"][0]), 2.0 ** -1050)
        self.assertEqual(res_lo["final_orig_fp64_rel_residual"], 0.0)

        # P1-2: max_ulp_distance must never overflow signed int64
        self.assertEqual(hpc.max_ulp_distance([-2.0], [math.nextafter(2.0, 0.0)]), (1 << 63) - 1)
        self.assertEqual(hpc.max_ulp_distance([-2.0], [2.0]), 1 << 63)
        self.assertEqual(hpc.max_ulp_distance([-math.ldexp(1.0, -1074)], [math.ldexp(1.0, -1074)]), 2)
        self.assertEqual(hpc.max_ulp_distance([-0.0], [0.0]), 0)

    @unittest.skipIf(np is None, "NumPy not installed")
    def test_11_p1_11_dot_and_gemm_shape_validation(self):
        """Regression for P1-11A: dot products and GEMM/matvec consistently reject mismatched shapes."""
        import ctypes

        for disable_cpp in (False, True):
            saved_cache, saved_tried = hpc._CPP_EXT_CACHE, hpc._CPP_EXT_TRIED
            try:
                if disable_cpp:
                    hpc._CPP_EXT_CACHE = None
                    hpc._CPP_EXT_TRIED = True
                # Exact audit counterexample: [1, 2] vs [3] must raise ValueError in BOTH APIs
                with self.assertRaises(ValueError):
                    hpc.exact_int64_dot([1, 2], [3])
                with self.assertRaises(ValueError):
                    hpc.repro_fixed_dot([1, 2], [3])
                # Mismatched rank / 0-D scalars must also raise ValueError
                with self.assertRaises(ValueError):
                    hpc.exact_int64_dot([[1, 2]], [1, 2])
                with self.assertRaises(ValueError):
                    hpc.repro_fixed_dot([[1, 2]], [1, 2])
                with self.assertRaises(ValueError):
                    hpc.exact_int64_dot(1.0, 2.0)
                with self.assertRaises(ValueError):
                    hpc.repro_fixed_dot(1.0, 2.0)
                # Empty matching vectors and matching 2D grids work consistently in both APIs
                self.assertEqual(hpc.exact_int64_dot([], []), 0.0)
                self.assertEqual(hpc.repro_fixed_dot([], []), 0.0)
                self.assertEqual(hpc.exact_int64_dot([[1.0, 2.0], [3.0, 4.0]], [[1.0, 0.0], [0.0, 1.0]]), 5.0)
                self.assertEqual(hpc.repro_fixed_dot([[1.0, 2.0], [3.0, 4.0]], [[1.0, 0.0], [0.0, 1.0]]), 5.0)
            finally:
                hpc._CPP_EXT_CACHE, hpc._CPP_EXT_TRIED = saved_cache, saved_tried

        # Verify C++ checked dot product rejects length mismatch directly if extension is loaded
        lib = hpc.get_cpp_ext()
        if lib is not None and hasattr(lib, "allint4_exact_superacc_dot_checked"):
            a = np.array([1.0, 2.0], dtype=np.float64)
            b = np.array([3.0], dtype=np.float64)
            err = ctypes.c_int32(0)
            val = lib.allint4_exact_superacc_dot_checked(
                a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 2,
                b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1,
                ctypes.byref(err),
            )
            self.assertEqual(err.value, 1)
            self.assertTrue(math.isnan(val))

        # Matmul & matvec shape checks
        eng = hpc.AllInt4Engine(device="numpy")
        with self.assertRaises(ValueError):
            eng.matmul(np.ones((2, 3)), np.ones((2, 4)), transpose_b=True)
        with self.assertRaises(ValueError):
            eng.matmul(np.ones((2, 3)), np.ones((4, 2)), transpose_b=False)
        with self.assertRaises(ValueError):
            eng.matvec(np.ones((2, 3)), np.ones((4,)))
        with self.assertRaises(ValueError):
            eng.matvec(np.ones((2, 3)), np.ones((1, 3)))


if __name__ == "__main__":
    unittest.main()
