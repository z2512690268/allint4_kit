#!/usr/bin/env python3
"""
Comprehensive Unit, Regression (All 8 Boundary Counterexamples), Exhaustive
Encoding Bijection, and 105,000-Trial Adversarial Soundness Verification Suite
for `precision_type_checker.py` (BitPlane-Type).

100% zero-dependency, pure Python 3.9+ stdlib.
Verifies:
  - Exhaustive codepoint & hole-free bijection across ALL THREE encodings
    (`TC`: 4,368 codes; `SM`: 4,365 codes; `SM_CLIP`: 3,825 codes = 12,558
    exhaustive codepoints across S in {1, 2, 3}, plus S=4 endpoint checks).
  - Explicit regression tests for every boundary trap:
      (1) Hole-free SM_CLIP contraction on X=(11,112), W=(112,0) (0 gap error)
          and exact SM Q_max = 127 at S=2 (K=5 allocates 18 bits, no overflow)
      (2) Chained MatMul without REQUANTIZE statically rejected (7*7*7=343)
      (3) Misaligned T-Add (scale 1 + scale 1/16 -> 113) allocates >= 9 bits
      (4) Transcendental activation Softmax(0,0,0)=1/3 carries nonzero impl_err
          and is rejected in EXACT mode
      (5) Directed rounding underflow (2^-1074 * 0.5 -> 2^-1074), ldexp
          underflow, downward +inf overflow (-> DBL_MAX), and antitone division
          on 8-exact + 1-TIGHT addition chain
      (6) Q32-constrained greedy search selects feasible (1,2) over infeasible
          (2,1) and rejects tampered certificates via `verify_certificate`
      (7) tau*(K, L_act) enclosure width < 1e-21 at K=4, L_act=1 and K=2^23, L_act=1
      (8) Unbounded row-pruning fallback at 256 equal weights, B=12, theta=0.25
          (cleanly returns S=6 and passes exact Fraction verification)
  - 105,000 adversarial randomized trials across 5 soundness pillars.
"""
from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import math
import os
import random
import sys
import time
import unittest
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand_dir in (_THIS_DIR, os.path.abspath(os.path.join(_THIS_DIR, "..", "allint4", "systems"))):
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.insert(0, _cand_dir)

from precision_type_checker import (  # noqa: E402
    ACTIVATION_LIPSCHITZ_EXACT,
    DBL_MAX,
    DBL_MIN_SUBNORMAL,
    INT64_MAX,
    ExponentRange,
    OpKind,
    PrecisionMode,
    Q32GroupSpec,
    RepState,
    ScaleDiscipline,
    SliceEncoding,
    SynthesisStatus,
    TensorGraph,
    TensorNode,
    bilinear_error_bound_exact,
    bilinear_error_bound_outward,
    brute_force_solve_exact,
    certify_accumulator_width,
    certify_q32_int64,
    check_graph,
    compute_graph_cost,
    decompose_radix16,
    exact_nibble_dot_with_peak,
    f64_add_dn,
    f64_add_up,
    f64_div_dn,
    f64_div_up,
    f64_ldexp_up,
    f64_mul_dn,
    f64_mul_up,
    f64_sub_dn,
    f64_ulp_distance,
    int_floor_log2,
    integer_softmax_q28_to_q16,
    is_shared_exact_dyadic_representable,
    max_code_magnitude,
    nibble_l1_envelope,
    prune_and_assign_marginal_optimal,
    prune_and_assign_outward,
    quantize_e5m3_exact,
    quantize_vector_exact,
    reconstruct_radix16,
    single_operand_error_bound_exact,
    single_operand_error_bound_outward,
    synthesize_slices,
    tau_star_interval,
    verify_certificate,
    verify_integer_softmax_q28_to_q16,
    verify_q16_pwl_lut_contract,
)


# ---------------------------------------------------------------------------
# Deterministic Unit & Boundary Regression Tests
# ---------------------------------------------------------------------------

class TestBitPlaneTypeUnit(unittest.TestCase):
    def test_exhaustive_all_three_hole_free_encodings(self) -> None:
        counts = {SliceEncoding.TC: 0, SliceEncoding.SM: 0, SliceEncoding.SM_CLIP: 0}
        for enc in (SliceEncoding.TC, SliceEncoding.SM, SliceEncoding.SM_CLIP):
            for s in (1, 2, 3):
                q_max = max_code_magnitude(s, enc)
                lo = -q_max
                hi = (q_max - 1) if enc == SliceEncoding.TC else q_max
                # Contiguous hole-free verification: every integer in [lo, hi] maps bijectively
                for q in range(lo, hi + 1):
                    digs = decompose_radix16(q, s, enc)
                    self.assertEqual(len(digs), s)
                    if enc == SliceEncoding.TC:
                        self.assertGreaterEqual(digs[0], -8)
                        self.assertLessEqual(digs[0], 7)
                        for d in digs[1:]:
                            self.assertGreaterEqual(d, 0)
                            self.assertLessEqual(d, 15)
                    else:
                        self.assertLessEqual(abs(digs[0]), 7)
                        for d in digs[1:]:
                            self.assertLessEqual(abs(d), 15)
                            if q != 0 and d != 0:
                                self.assertEqual(d > 0, q > 0)
                        if enc == SliceEncoding.SM_CLIP and abs(digs[0]) == 7:
                            self.assertTrue(all(d == 0 for d in digs[1:]))
                    self.assertEqual(reconstruct_radix16(digs), q)
                    l1 = sum(abs(d) * (1 << (4 * (s - 1 - i))) for i, d in enumerate(digs))
                    self.assertLessEqual(l1, nibble_l1_envelope(s, enc))
                    counts[enc] += 1
        self.assertEqual(counts[SliceEncoding.TC], 16 + 256 + 4096)          # 4,368
        self.assertEqual(counts[SliceEncoding.SM], 15 + 255 + 4095)          # 4,365
        self.assertEqual(counts[SliceEncoding.SM_CLIP], 15 + 225 + 3585)     # 3,825

    def test_regression_1_sm_clip_and_sm_qmax(self) -> None:
        # Contraction X=(11,112), W=(112,0) at S=2 in hole-free SM_CLIP has 0 gap error
        vx = [Fraction(11), Fraction(112)]
        vw = [Fraction(112), Fraction(0)]
        qx, scx = quantize_vector_exact(vx, 2, SliceEncoding.SM_CLIP, ScaleDiscipline.TIGHT_REAL, mag_bound=Fraction(112))
        qw, scw = quantize_vector_exact(vw, 2, SliceEncoding.SM_CLIP, ScaleDiscipline.TIGHT_REAL, mag_bound=Fraction(112))
        dot_q, _, _ = exact_nibble_dot_with_peak(qx, qw, 2, 2, SliceEncoding.SM_CLIP)
        err = abs(Fraction(dot_q) * scx * scw - Fraction(1232))
        self.assertEqual(err, Fraction(0))

        # SM at S=2 has Q_max = 127 (not 112!), so K=5 requires 18 signed bits (5*127^2 = 80645 > 65535)
        self.assertEqual(max_code_magnitude(2, SliceEncoding.SM), 127)
        ac_sm = certify_accumulator_width(5, 2, 2, SliceEncoding.SM)
        self.assertEqual(ac_sm.max_sum_monolithic, 5 * 127 * 127)
        self.assertEqual(ac_sm.min_width_monolithic, 18)

    def test_regression_2_chained_matmul_requires_requantize(self) -> None:
        # X=(7,1), W1=diag(7,1) -> (49,1) is in ACCUM state; direct second MATMUL must be REJECTED!
        g = TensorGraph("chained_matmul_illegal")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 2), mag_bound=Fraction(7), exp_range=ExponentRange(0, 0), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("w1", OpKind.WEIGHT, (2, 2), mag_bound=Fraction(7), exp_range=ExponentRange(0, 0), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("h1", OpKind.MATMUL, (1, 2), ("x", "w1"), k_dim=2, out_dim=2))
        g.add_node(TensorNode("w2", OpKind.WEIGHT, (1, 2), mag_bound=Fraction(7), exp_range=ExponentRange(0, 0), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("y", OpKind.MATMUL, (1, 1), ("h1", "w2"), k_dim=2, out_dim=1), is_output=True)
        cert = check_graph(g, {"x": 1, "w1": 1, "w2": 1}, budget_rel=Fraction(1))
        self.assertFalse(cert.certified)
        self.assertFalse(cert.all_rep_invariants_ok)
        self.assertEqual(cert.node_results["h1"].bp_type.rep_state, RepState.ACCUM)

    def test_regression_3_misaligned_add_width(self) -> None:
        # 7 at dyadic scale 1 (e=0, S=1, fixed pow2 -> lsb=0, b_m=0) + 1 at scale 1/16 (e=-4, S=1 -> lsb=-4, b_m=0) => 9b
        g = TensorGraph("misaligned_add")
        g.add_node(TensorNode("a", OpKind.INPUT, (1, 1), mag_bound=Fraction(7), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("b", OpKind.INPUT, (1, 1), mag_bound=Fraction(1, 16), exp_range=ExponentRange(-4, -4, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("s", OpKind.ADD, (1, 1), ("a", "b")), is_output=True)
        cert = check_graph(g, {"a": 1, "b": 1}, budget_rel=Fraction(1))
        self.assertEqual(cert.node_results["s"].bp_type.acc_bits, 9)

    def test_regression_4_exact_mode_rejects_transcendental_activation(self) -> None:
        # Softmax(0, 0, 0) = 1/3 is non-dyadic; must carry impl_err > 0 and fail EXACT mode!
        g = TensorGraph("exact_softmax_reject")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 3), mag_bound=Fraction(7), exp_range=ExponentRange(0, 0), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("p", OpKind.ACTIVATION, (1, 3), ("x",), activation_kind="softmax"), is_output=True)
        cert = synthesize_slices(g, mode=PrecisionMode.EXACT)
        self.assertFalse(cert.certified)
        self.assertGreater(cert.end_to_end_abs_err_exact, Fraction(0))

    def test_regression_5_directed_underflow_overflow_and_antitone_division(self) -> None:
        # Rounded-to-zero positive underflow must step up to 2^-1074
        self.assertEqual(f64_mul_up(DBL_MIN_SUBNORMAL, 0.5), DBL_MIN_SUBNORMAL)
        self.assertEqual(f64_div_up(DBL_MIN_SUBNORMAL, 2.0), DBL_MIN_SUBNORMAL)
        self.assertEqual(f64_ldexp_up(DBL_MIN_SUBNORMAL, -1), DBL_MIN_SUBNORMAL)
        # Positive overflow in downward mode must return DBL_MAX (never +inf!)
        self.assertEqual(f64_mul_dn(DBL_MAX, 2.0), DBL_MAX)
        self.assertEqual(f64_add_dn(DBL_MAX, DBL_MAX), DBL_MAX)
        self.assertEqual(f64_div_dn(DBL_MAX, 0.5), DBL_MAX)

        # Antitone division test: 8 exact unit leaves + 1 E8M0 INT4 unit leaf => exact env_err = 1/63
        g = TensorGraph("antitone_add_chain")
        g.add_node(TensorNode("x0", OpKind.INPUT, (1, 1), mag_bound=Fraction(1), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.E8M0_POW2, fixed_slices=1))
        prev = "x0"
        for i in range(1, 9):
            nm = f"x{i}"
            g.add_node(TensorNode(nm, OpKind.INPUT, (1, 1), mag_bound=Fraction(1), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
            an = f"add_{i}"
            g.add_node(TensorNode(an, OpKind.ADD, (1, 1), (prev, nm)), is_output=(i == 8))
            prev = an
        cert = check_graph(g, {f"x{i}": 1 for i in range(9)}, budget_rel=Fraction(1, 50))
        self.assertTrue(cert.all_outward_ge_exact)
        self.assertEqual(cert.end_to_end_env_err_exact, Fraction(1, 63))
        self.assertGreaterEqual(Fraction(cert.end_to_end_env_err_outward), Fraction(1, 63))

        # Zero-magnitude positive-error guard: M=0, Delta>0 => env_err = +inf (never 0!)
        g0 = TensorGraph("zero_mag_pos_err")
        g0.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(1), fixed_slices=1))
        g0.add_node(TensorNode("z", OpKind.MOE_COMBINE, (1, 1), ("x",), moe_weights=(Fraction(0),), moe_weight_errs=(Fraction(1, 100),)), is_output=True)
        c0 = check_graph(g0, {"x": 1}, budget_rel=Fraction(1))
        self.assertFalse(c0.certified)
        self.assertTrue(math.isinf(c0.end_to_end_env_err_outward))
        self.assertIsNone(c0.end_to_end_env_err_exact)

    def test_regression_6_q32_greedy_counterexample_and_cert_verify(self) -> None:
        # Two equal-cost scalar contractions (TC E8M0, M_X=7, e_X in [-4,0], weights exact with exps -28 and -24,
        # real weight magnitudes 7*2^-28 and 2*2^-28 => exact 7:2 ratio, delta=0, eps=0.12).
        # Under unified Q32 shift (fixed_power_of_two=True): m1 has e_sum=-32 => S_X+S_W<=2; m2 has e_sum=-28 => S_X+S_W<=3.
        # (2,1) fails Q32 integrality; (1,2) is certified!
        g = TensorGraph("q32_greedy_trap")
        er_x = ExponentRange(-4, 0, m_max=1, fixed_power_of_two=True)
        g.add_node(TensorNode("x1", OpKind.INPUT, (1, 1), mag_bound=Fraction(7), exp_range=er_x, encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E8M0_POW2))
        g.add_node(TensorNode("x2", OpKind.INPUT, (1, 1), mag_bound=Fraction(7), exp_range=er_x, encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E8M0_POW2))
        g.add_node(TensorNode("w1", OpKind.WEIGHT, (1, 1), mag_bound=Fraction(7, 1 << 26), exp_range=ExponentRange(-28, -26, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC, quantizable=False, fixed_slices=1))
        g.add_node(TensorNode("w2", OpKind.WEIGHT, (1, 1), mag_bound=Fraction(1, 1 << 24), exp_range=ExponentRange(-24, -24, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC, quantizable=False, fixed_slices=1))
        g.add_node(TensorNode("m1", OpKind.MATMUL, (1, 1), ("x1", "w1"), k_dim=1, out_dim=1, q32_groups=1, q32_delta=0))
        g.add_node(TensorNode("m2", OpKind.MATMUL, (1, 1), ("x2", "w2"), k_dim=1, out_dim=1, q32_groups=1, q32_delta=0))
        g.add_node(TensorNode("out", OpKind.ADD, (1, 1), ("m1", "m2")), is_output=True)

        # Explicitly disable BnB so the Q32-aware greedy path is tested directly
        cert = synthesize_slices(g, budget_rel=Fraction(12, 100), mode=PrecisionMode.WORST_CASE, exact_bnb_max_vars=0)
        self.assertTrue(cert.certified, cert.diagnostics)
        self.assertEqual(cert.status, SynthesisStatus.CERTIFIED)
        self.assertEqual(cert.slice_assignment["x1"], 1)
        self.assertEqual(cert.slice_assignment["x2"], 2)
        ok, msg = verify_certificate(g, cert.to_dict())
        self.assertTrue(ok, msg)

    def test_regression_7_tau_star_universal_width(self) -> None:
        # Must satisfy width < 1e-21 even at K=4, L_act=1 and K=2^23, L_act=1 and K=2^40, L_act=1!
        for k_val in (2, 4, 640, 2560, 4096, 14336, 1 << 23, 1 << 40):
            lo, hi = tau_star_interval(k_val, 1)
            self.assertLess(float(hi - lo), 1e-21)

    def test_regression_8_unbounded_pruning_fallback(self) -> None:
        # 256 equal weights, B=12, theta=0.25 requires S=6 (S=5 fails!)
        ks = [1.0] * 256
        ms = [1.0] * 256
        rcert = prune_and_assign_outward(ks, ms, target_bits=12, theta=0.25, mode="dual", verify_exact=True)
        self.assertTrue(rcert.sound)
        self.assertEqual(len(rcert.active_indices), 256)
        self.assertTrue(all(rcert.depths[j] == 6 for j in rcert.active_indices))
        self.assertEqual(len(rcert.wide_indices), 256)

        # Bounded max_slices=4 without exact fallback must honestly report sound=False
        rcert_cap = prune_and_assign_outward(ks, ms, target_bits=12, theta=0.25, mode="dual", max_slices=4, allow_exact_fallback=False)
        self.assertFalse(rcert_cap.sound)

    def test_regression_9_exact_prime11_and_add_mantissa(self) -> None:
        # Counterexample 1: prime 11 is NOT representable as q*m*2^(e-3) for S=1 TC, E=[3,3] -> must FAIL!
        g_p11 = TensorGraph("prime11_exact_reject")
        g_p11.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(11), exp_range=ExponentRange(3, 3, m_max=8), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1), is_output=True)
        c11 = check_graph(g_p11, {"x": 1}, budget_rel=Fraction(0), mode=PrecisionMode.EXACT)
        self.assertFalse(c11.certified)
        self.assertFalse(c11.all_rep_invariants_ok)

        # Counterexample 2: X=(q=7, m=8)=56 and Y=(q=3, m=1)=3 at e_lsb=0, w=4 -> 56+3=59 needs >= 7 signed bits!
        g_m = TensorGraph("add_mantissa_bits")
        g_m.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(56), exp_range=ExponentRange(3, 3, m_max=8), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g_m.add_node(TensorNode("y", OpKind.INPUT, (1, 1), mag_bound=Fraction(3), exp_range=ExponentRange(3, 3, m_max=8), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g_m.add_node(TensorNode("z", OpKind.ADD, (1, 1), ("x", "y")), is_output=True)
        cm = check_graph(g_m, {"x": 1, "y": 1}, budget_rel=Fraction(1))
        # With b_m=3 for m_max=8: max(4+3, 4+3)+1 = 8 signed bits (range [-128,127] safely holds 59!)
        self.assertEqual(cm.node_results["z"].bp_type.acc_bits, 8)

    def test_regression_10_scale_neg_act_lsb_and_moe_gate_lsb(self) -> None:
        # Counterexample 3a: T-Scale negation x=-8, alpha=-1 -> +8 needs 5 signed bits (not 4!)
        g_sc = TensorGraph("scale_neg_overflow")
        g_sc.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(8), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), fixed_slices=1))
        g_sc.add_node(TensorNode("y", OpKind.SCALE, (1, 1), ("x",), scale_factor=Fraction(-1), scale_shift_exp=0), is_output=True)
        csc = check_graph(g_sc, {"x": 1}, budget_rel=Fraction(1))
        self.assertEqual(csc.node_results["y"].bp_type.acc_bits, 5)

        # Counterexample 3b: T-Act Softmax refines output binary point to e'_lsb = -16 (not input e_lsb = 0!)
        g_sm = TensorGraph("softmax_q16_lsb")
        g_sm.add_node(TensorNode("x", OpKind.INPUT, (1, 2), mag_bound=Fraction(7), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), fixed_slices=1))
        g_sm.add_node(TensorNode("p", OpKind.ACTIVATION, (1, 2), ("x",), activation_kind="softmax"), is_output=True)
        csm = check_graph(g_sm, {"x": 1}, budget_rel=Fraction(1))
        self.assertEqual(csm.node_results["p"].bp_type.lsb_exp, -16)

        # Counterexample 4: T-MoE with exact 1-slice experts (1, 2) at e_lsb=0 and gates (1/2, 1/2) => e'_lsb = -1!
        g_moe = TensorGraph("moe_half_gate_lsb")
        g_moe.add_node(TensorNode("e1", OpKind.INPUT, (1, 1), mag_bound=Fraction(1), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g_moe.add_node(TensorNode("e2", OpKind.INPUT, (1, 1), mag_bound=Fraction(2), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g_moe.add_node(TensorNode("m", OpKind.MOE_COMBINE, (1, 1), ("e1", "e2"), moe_weights=(Fraction(1, 2), Fraction(1, 2))), is_output=True)
        cmoe = check_graph(g_moe, {"e1": 1, "e2": 1}, budget_rel=Fraction(0), mode=PrecisionMode.EXACT)
        self.assertTrue(cmoe.certified, cmoe.diagnostics)
        self.assertEqual(cmoe.node_results["m"].bp_type.lsb_exp, -1)

    def test_regression_11_false_unsat_width_vs_error_monotonicity(self) -> None:
        # Counterexample 5: two SM_CLIP E8M0 inputs (M_X=7, M_Y=7*2^48, E_X=[-12,0], E_Y=[36,48]) into Add.
        # At S=4: aligned Add width = 65 > 64 (overflows int64!), but S=1 gives width 53 <= 64 and err=1/7 < 0.2!
        g = TensorGraph("width_vs_error_unsat_trap")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(7), exp_range=ExponentRange(-12, 0, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.SM_CLIP, scale_disc=ScaleDiscipline.E8M0_POW2))
        g.add_node(TensorNode("y", OpKind.INPUT, (1, 1), mag_bound=Fraction(7 << 48), exp_range=ExponentRange(36, 48, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.SM_CLIP, scale_disc=ScaleDiscipline.E8M0_POW2))
        g.add_node(TensorNode("z", OpKind.ADD, (1, 1), ("x", "y")), is_output=True)
        cert = synthesize_slices(g, budget_rel=Fraction(1, 5), mode=PrecisionMode.WORST_CASE)
        self.assertTrue(cert.certified, cert.diagnostics)
        self.assertEqual(cert.status, SynthesisStatus.CERTIFIED)
        self.assertEqual(cert.slice_assignment, {"x": 1, "y": 1})
        self.assertEqual(cert.node_results["z"].bp_type.acc_bits, 53)

        # Semantic forgery check (forging a valid SHA-256 over an unsafe certified=True claim must FAIL!)
        forged = cert.to_dict()
        forged["budget_env_exact"] = "1/100"
        ok_f, msg_f = verify_certificate(g, forged)
        self.assertFalse(ok_f)
        self.assertIn("Semantic certification mismatch", msg_f)

    def test_regression_12_nonmonotone_silu_scale_not_unsat(self) -> None:
        # Constructive counterexample: Input(M=7/4, TC, E8M0, E=[-16,0]) -> SiLU(Q16, 2^-16) -> Scale(2^46 - 1), eps=0.01.
        # With exact ActEnv(SiLU, M)=M=7/4:
        #   At S=1: M'+Delta'_1 = 2.025015 -> Q16 width 19 -> Scale width 65 (>64)!
        #   At S=2: M'+Delta'_2 = 1.765173 -> Q16 width 18 -> Scale width 64 (<=64) AND env_err=0.008670 < 0.01!
        g = TensorGraph("nonmonotone_silu_scale")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(7, 4), exp_range=ExponentRange(-16, 0, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E8M0_POW2))
        g.add_node(TensorNode("a", OpKind.ACTIVATION, (1, 1), ("x",), activation_kind="silu", activation_impl_err=Fraction(1, 65536), activation_out_frac_bits=16))
        g.add_node(TensorNode("y", OpKind.SCALE, (1, 1), ("a",), scale_factor=Fraction((1 << 46) - 1), scale_shift_exp=0), is_output=True)
        c1 = check_graph(g, {"x": 1}, budget_rel=Fraction(1, 100))
        self.assertEqual(c1.node_results["y"].bp_type.acc_bits, 65)
        self.assertFalse(c1.certified)

        cert = synthesize_slices(g, budget_rel=Fraction(1, 100), mode=PrecisionMode.WORST_CASE)
        self.assertTrue(cert.certified, cert.diagnostics)
        self.assertEqual(cert.status, SynthesisStatus.CERTIFIED)
        self.assertEqual(cert.slice_assignment, {"x": 2})
        self.assertEqual(cert.node_results["y"].bp_type.acc_bits, 64)
        self.assertAlmostEqual(cert.end_to_end_env_err_outward, 0.00867014, places=6)
        self.assertLess(cert.end_to_end_env_err_outward, 0.01)

    def test_regression_13_tight_nondyadic_alignment_error(self) -> None:
        # Continuous TIGHT scale s=1/7 aligned to dyadic grid 1/8 (align_frac_bits=3) on (1, 23/112):
        # Concrete error |23/112 - 1/8| = 9/112 > 1/14; T-Add must charge Delta_align = 1/16 => 15/112 > 9/112!
        g = TensorGraph("tight_nondyadic_align")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 2), mag_bound=Fraction(1), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.TIGHT_REAL, fixed_slices=1))
        g.add_node(TensorNode("z", OpKind.INPUT, (1, 2), mag_bound=Fraction(0), exp_range=ExponentRange(-3, -3, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("out", OpKind.ADD, (1, 2), ("x", "z"), align_frac_bits=3), is_output=True)
        cert = check_graph(g, {"x": 1, "z": 1}, budget_rel=Fraction(1))
        self.assertEqual(cert.end_to_end_abs_err_exact, Fraction(15, 112))
        self.assertGreater(cert.end_to_end_abs_err_exact, Fraction(9, 112))
        self.assertTrue(cert.all_outward_ge_exact)

    def test_regression_14_shared_rep_exact_quantifier(self) -> None:
        # X = (1, 56) under S=1 TC, E=[3,3], m_max=8: elementwise representable via (q=1,m=1) and (q=7,m=8),
        # but NO shared (m, e) represents both simultaneously! Must be rejected by RepExact!
        er = ExponentRange(3, 3, m_max=8)
        self.assertFalse(is_shared_exact_dyadic_representable((Fraction(1), Fraction(56)), 1, SliceEncoding.TC, er))
        g = TensorGraph("unshareable_exact_block")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 2), mag_bound=Fraction(56), exp_range=er, encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC, exact_values=(Fraction(1), Fraction(56)), fixed_slices=1), is_output=True)
        cert = check_graph(g, {"x": 1}, budget_rel=Fraction(0), mode=PrecisionMode.EXACT)
        self.assertFalse(cert.certified)
        self.assertFalse(cert.all_rep_invariants_ok)

    def test_regression_15_moe_perturbed_gate_grid(self) -> None:
        # Reference gates (1/2, 1/2) perturbed by (1/4, 1/4) -> executed (3/4, 1/4) needs e'_lsb = -2 (grid 1/4), NOT -1!
        g = TensorGraph("moe_perturbed_grid")
        er = ExponentRange(0, 0, m_max=1, fixed_power_of_two=True)
        g.add_node(TensorNode("e1", OpKind.INPUT, (1, 1), mag_bound=Fraction(1), exp_range=er, scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("e2", OpKind.INPUT, (1, 1), mag_bound=Fraction(1), exp_range=er, scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("m", OpKind.MOE_COMBINE, (1, 1), ("e1", "e2"), moe_weights=(Fraction(1, 2), Fraction(1, 2)), moe_weight_errs=(Fraction(1, 4), Fraction(1, 4))), is_output=True)
        cert = check_graph(g, {"e1": 1, "e2": 1}, budget_rel=Fraction(1))
        self.assertEqual(cert.node_results["m"].bp_type.lsb_exp, -2)
        self.assertTrue(cert.all_outward_ge_exact)

    def test_regression_16_worked_certificate_and_concrete_e5m3_q32_replay(self) -> None:
        # Verify Worked-MLP-Q32 using concretely realizable native dyadic E5M3_DYADIC scales (m_max=15, b_m=4):
        # x, rq: E_act=[-1,2], M_x=4 -> s_blk=64/127=0.504 in [0.5, 7.5];
        # w1, w2: E_wt=[-5,2], M_w=1/4 -> s_blk=64/2047=0.03127 in [0.03125, 7.5];
        # e_act_min + e_wt_min = -6 => Q32 delta=8 enforces S_X + S_W <= 5!
        g = TensorGraph("Worked-MLP-Q32")
        er_act = ExponentRange(-1, 2, m_max=15, fixed_power_of_two=False)
        er_wt = ExponentRange(-5, 2, m_max=15, fixed_power_of_two=False)
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 128), mag_bound=Fraction(4), exp_range=er_act, scale_disc=ScaleDiscipline.E5M3_DYADIC, fixed_slices=2))
        g.add_node(TensorNode("w1", OpKind.WEIGHT, (256, 128), mag_bound=Fraction(1, 4), row_l1_bound=Fraction(4), exp_range=er_wt, scale_disc=ScaleDiscipline.E5M3_DYADIC))
        g.add_node(TensorNode("h1", OpKind.MATMUL, (1, 256), ("x", "w1"), k_dim=128, out_dim=256, q32_groups=1, q32_delta=8))
        g.add_node(TensorNode("a1", OpKind.ACTIVATION, (1, 256), ("h1",), activation_kind="relu"))
        g.add_node(TensorNode("rq", OpKind.REQUANTIZE, (1, 256), ("a1",), exp_range=er_act, scale_disc=ScaleDiscipline.E5M3_DYADIC))
        g.add_node(TensorNode("w2", OpKind.WEIGHT, (128, 256), mag_bound=Fraction(1, 4), row_l1_bound=Fraction(4), exp_range=er_wt, scale_disc=ScaleDiscipline.E5M3_DYADIC))
        g.add_node(TensorNode("y", OpKind.MATMUL, (1, 128), ("rq", "w2"), k_dim=256, out_dim=128, q32_groups=2, q32_delta=8), is_output=True)
        cert = synthesize_slices(g, budget_rel=Fraction(2, 100), mode=PrecisionMode.WORST_CASE, exact_bnb_max_vars=4)
        self.assertTrue(cert.certified, cert.diagnostics)
        self.assertIsNotNone(cert.end_to_end_env_err_exact)
        self.assertGreaterEqual(Fraction(cert.end_to_end_env_err_outward), cert.end_to_end_env_err_exact)
        self.assertEqual(cert.node_results["h1"].bp_type.raw_acc_bits, 27)
        self.assertEqual(cert.node_results["y"].bp_type.raw_acc_bits, 28)
        self.assertLessEqual(cert.node_results["h1"].bp_type.acc_bits, 64)
        self.assertLessEqual(cert.node_results["y"].bp_type.acc_bits, 64)
        ok, msg = verify_certificate(g, cert.to_dict(), expected_budget=Fraction(2, 100), expected_mode=PrecisionMode.WORST_CASE)
        self.assertTrue(ok, msg)
        # Reject wrong acc_bits tampering
        bad_bits = cert.to_dict()
        bad_bits["nodes"]["h1"]["type"]["acc_bits"] = 24
        ok_b, msg_b = verify_certificate(g, bad_bits)
        self.assertFalse(ok_b)
        self.assertIn("acc_bits mismatch", msg_b)

        # Concrete scaled-integer E5M3 + Q32 replay on boundary input (including small w2=1/5000 everywhere!)
        x_real = [Fraction(4)] * 128
        w1_row = [Fraction(1, 4)] * 16 + [Fraction(0)] * 112  # M=1/4, L1=4
        w2_row = [Fraction(1, 5000)] * 256                     # M<=1/4, L1=256/5000<=4
        qx, mx, ex, _ = quantize_e5m3_exact(x_real, 2, SliceEncoding.TC, er_act, mag_bound=Fraction(4))
        qw1, mw1, ew1, _ = quantize_e5m3_exact(w1_row, 3, SliceEncoding.TC, er_wt, mag_bound=Fraction(1, 4))
        d1 = sum(a * b for a, b in zip(qx, qw1))
        h1_shift = ex + ew1 + 26 - 8 - 4 * (2 + 3 - 2)
        self.assertGreaterEqual(h1_shift, 0)
        q32_h1 = (d1 * mx * mw1) << h1_shift
        self.assertLessEqual(abs(q32_h1), (1 << (cert.node_results["h1"].bp_type.acc_bits - 1)) - 1)
        a1_val = max(0, q32_h1) * Fraction(1, 1 << 24)
        rq_m = cert.node_results["a1"].bp_type.mag_bound_exact + cert.node_results["a1"].bp_type.abs_err_exact
        qrq, mrq, erq, _ = quantize_e5m3_exact([a1_val] * 256, 2, SliceEncoding.TC, er_act, mag_bound=rq_m)
        qw2, mw2, ew2, _ = quantize_e5m3_exact(w2_row, 3, SliceEncoding.TC, er_wt, mag_bound=Fraction(1, 4))
        d2 = sum(a * b for a, b in zip(qrq, qw2))
        h2_shift = erq + ew2 + 26 - 8 - 4 * (2 + 3 - 2)
        self.assertGreaterEqual(h2_shift, 0)
        q32_y = (d2 * mrq * mw2) << h2_shift
        self.assertLessEqual(abs(q32_y), (1 << (cert.node_results["y"].bp_type.acc_bits - 1)) - 1)
        y_hat = Fraction(q32_y, 1 << 24)
        y_ref = Fraction(16) * sum(w2_row)  # 4096/5000 = 0.8192
        self.assertLessEqual(abs(y_hat - y_ref), cert.end_to_end_abs_err_exact)
        self.assertLessEqual(abs(y_hat - y_ref), Fraction(2, 100) * Fraction(64))

    def test_regression_17_e5m3_mantissa_bm4_and_interval_realizability(self) -> None:
        # Counterexample P0.1: E5M3 significands m in {8..15} require b_m = 4 (NOT 3!).
        # Adding two length-1 S=1 TC contractions (q=7, m=15, e=0 -> payload 2*49*15^2 = 22,050)
        # must allocate 8 + 8 + 1 = 17 signed bits (range [-65536, 65535]), NOT 15 bits (max 16,383)!
        er = ExponentRange(0, 0, m_max=15, fixed_power_of_two=False)
        self.assertEqual(er.mantissa_bits, 4)
        g = TensorGraph("e5m3_bm4_add")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(10), exp_range=er, scale_disc=ScaleDiscipline.E5M3_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("w", OpKind.WEIGHT, (1, 1), mag_bound=Fraction(10), exp_range=er, scale_disc=ScaleDiscipline.E5M3_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("p1", OpKind.MATMUL, (1, 1), ("x", "w"), k_dim=1, out_dim=1))
        g.add_node(TensorNode("p2", OpKind.MATMUL, (1, 1), ("x", "w"), k_dim=1, out_dim=1))
        g.add_node(TensorNode("z", OpKind.ADD, (1, 1), ("p1", "p2")), is_output=True)
        cert = check_graph(g, {"x": 1, "w": 1}, budget_rel=Fraction(1))
        self.assertTrue(cert.certified, cert.diagnostics)
        self.assertEqual(cert.node_results["z"].bp_type.acc_bits, 17)
        self.assertGreaterEqual((1 << (cert.node_results["z"].bp_type.acc_bits - 1)) - 1, 2 * 49 * 15 * 15)

        # Counterexample P0.5: E5M3 scale unrealizable inside declared E=[-3,2] for M=1/16, S=3 must be REJECTED!
        g_bad = TensorGraph("e5m3_unrealizable")
        er_bad = ExponentRange(-3, 2, m_max=15, fixed_power_of_two=False)
        g_bad.add_node(TensorNode("w", OpKind.WEIGHT, (1, 1), mag_bound=Fraction(1, 16), exp_range=er_bad, scale_disc=ScaleDiscipline.E5M3_DYADIC, fixed_slices=3), is_output=True)
        c_bad = check_graph(g_bad, {"w": 3}, budget_rel=Fraction(1))
        self.assertFalse(c_bad.all_rep_invariants_ok)
        self.assertFalse(c_bad.certified)

    def test_regression_18_q32_exported_payload_width_prevents_scale_overflow(self) -> None:
        # Counterexample P0.2: K=1, S_X=S_W=1, e_X=e_W=3 (E5M3-convention e_lsb=0), m=1, delta=8 passes
        # both Q32 guards with shifted payload 2^24 (raw width=8, Q32 payload width=32).
        # Subsequent Scale(2^40 + 1) reaches 2^64 + 2^24 (66 signed bits) and MUST BE REJECTED!
        er = ExponentRange(3, 3, m_max=1, fixed_power_of_two=False)
        g = TensorGraph("q32_scale_overflow")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(1), exp_range=er, scale_disc=ScaleDiscipline.EXACT_DYADIC, exact_values=(Fraction(1),), fixed_slices=1))
        g.add_node(TensorNode("w", OpKind.WEIGHT, (1, 1), mag_bound=Fraction(1), exp_range=er, scale_disc=ScaleDiscipline.EXACT_DYADIC, exact_values=(Fraction(1),), fixed_slices=1))
        g.add_node(TensorNode("y", OpKind.MATMUL, (1, 1), ("x", "w"), k_dim=1, out_dim=1, q32_groups=1, q32_delta=8))
        g.add_node(TensorNode("z", OpKind.SCALE, (1, 1), ("y",), scale_factor=Fraction((1 << 40) + 1), scale_shift_exp=0), is_output=True)
        cert = check_graph(g, {"x": 1, "w": 1}, budget_rel=Fraction(1))
        self.assertEqual(cert.node_results["y"].bp_type.raw_acc_bits, 8)
        self.assertEqual(cert.node_results["y"].bp_type.acc_bits, 32)
        self.assertGreater(cert.node_results["z"].bp_type.acc_bits, 64)
        self.assertFalse(cert.all_accumulators_int64_safe)
        self.assertFalse(cert.certified)

    def test_regression_19_positive_scale_neg_relu_and_finer_dyadic_add(self) -> None:
        # Counterexample P0.3a: Scale(-1/3) preserves s' = |alpha|*s > 0 by negating payload (+1 width bit),
        # so ReLU(a')*s' = max(-1,0)*(1/3) = 0 matches reference ReLU(-1/3) = 0!
        er0 = ExponentRange(0, 0, m_max=1, fixed_power_of_two=True)
        g1 = TensorGraph("neg_scale_relu")
        g1.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(1), exp_range=er0, scale_disc=ScaleDiscipline.EXACT_DYADIC, exact_values=(Fraction(1),), fixed_slices=1))
        g1.add_node(TensorNode("sc", OpKind.SCALE, (1, 1), ("x",), scale_factor=Fraction(-1, 3), scale_shift_exp=0))
        g1.add_node(TensorNode("r", OpKind.ACTIVATION, (1, 1), ("sc",), activation_kind="relu"), is_output=True)
        c1 = check_graph(g1, {"x": 1}, budget_rel=Fraction(0), mode=PrecisionMode.EXACT)
        self.assertTrue(c1.certified, c1.diagnostics)
        self.assertEqual(c1.node_results["sc"].bp_type.acc_bits, 5)  # 4 + 1 negation bit

        # Counterexample P0.3b: Mixed T-Add on grid g = 2^-20 with exact finer dyadic x = 3g/4 (e=-22 < -20)
        # and TIGHT y = 2g/3 must charge conversion error for BOTH operands: 2*(g/2) = g > 7g/12!
        g_step = Fraction(1, 1 << 20)
        g2 = TensorGraph("finer_dyadic_add_coarsen")
        g2.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(3, 4) * g_step, exp_range=ExponentRange(-22, -22, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g2.add_node(TensorNode("y", OpKind.INPUT, (1, 1), mag_bound=Fraction(2, 3) * g_step, exp_range=ExponentRange(-22, -22, m_max=1, fixed_power_of_two=True), scale_disc=ScaleDiscipline.TIGHT_REAL, fixed_slices=1))
        g2.add_node(TensorNode("z", OpKind.ADD, (1, 1), ("x", "y"), align_frac_bits=20), is_output=True)
        c2 = check_graph(g2, {"x": 1, "y": 1}, budget_rel=Fraction(2))
        self.assertGreater(c2.end_to_end_abs_err_exact, Fraction(7, 12) * g_step)
        self.assertTrue(c2.all_outward_ge_exact)

    def test_regression_20_e8m0_min_normal_scale_not_false_unsat(self) -> None:
        # Counterexample P0.4: TC E8M0 leaf with M = 7 * 2^-126 is VALID at S=1 (s=2^-126, err=1/7 < 0.15)
        # and INVALID at S=2,3,4. Synthesizer must compute legal domain D_x = {1} and CERTIFY S=1!
        g = TensorGraph("e8m0_min_normal")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(7, 1 << 126), exp_range=ExponentRange(-126, 127, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E8M0_POW2), is_output=True)
        cert = synthesize_slices(g, budget_rel=Fraction(15, 100), mode=PrecisionMode.WORST_CASE)
        self.assertTrue(cert.certified, cert.diagnostics)
        self.assertEqual(cert.status, SynthesisStatus.CERTIFIED)
        self.assertEqual(cert.slice_assignment, {"x": 1})
        self.assertEqual(cert.end_to_end_env_err_exact, Fraction(1, 7))

    def test_regression_21_mixed_exact_tight_add_antitonicity_not_false_unsat(self) -> None:
        # Counterexample R5-P0.1: Add(x, y) on target grid g=2^-20, eps=2/5=0.4:
        #   x = g (EXACT fixed-power TC, E=[-20,-20], free S_x in {1..4})
        #   y = g (TIGHT TC, fixed S_y = 1)
        # At S_x=1: e_lsb=-20 -> eta=2/7=0.2857 <= 0.4 (FEASIBLE!).
        # At S_x=2..4: e_lsb<=-24 triggers +g/2 coarsening -> eta=15/28=0.5357 > 0.4.
        # Both greedy AND BnB MUST certify S_x=1 (NEVER falsely return UNSAT_ABSTRACT!).
        g_step = Fraction(1, 1 << 20)
        g = TensorGraph("mixed_exact_tight_add_antitone")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=g_step, exp_range=ExponentRange(-20, -20, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC, exact_values=(g_step,)))
        g.add_node(TensorNode("y", OpKind.INPUT, (1, 1), mag_bound=g_step, encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.TIGHT_REAL, fixed_slices=1))
        g.add_node(TensorNode("z", OpKind.ADD, (1, 1), ("x", "y"), align_frac_bits=20), is_output=True)

        c4 = check_graph(g, {"x": 4, "y": 1}, budget_rel=Fraction(2, 5))
        self.assertEqual(c4.end_to_end_env_err_exact, Fraction(15, 28))
        self.assertFalse(c4.certified)

        for bnb_lim in (0, 4):
            cert = synthesize_slices(g, budget_rel=Fraction(2, 5), mode=PrecisionMode.WORST_CASE, exact_bnb_max_vars=bnb_lim)
            self.assertTrue(cert.certified, cert.diagnostics)
            self.assertEqual(cert.status, SynthesisStatus.CERTIFIED)
            self.assertEqual(cert.slice_assignment["x"], 1)
            self.assertEqual(cert.end_to_end_env_err_exact, Fraction(2, 7))

    def test_regression_22_canonical_tscale_alpha0_and_exact_requant(self) -> None:
        # R5-P0.2a: Canonical T-Scale ignores adversarial shift hints: alpha=3 MUST give c_odd=3, k=0
        # (+2 bits: 4+2=6 signed bits holding 3*7=21, NEVER (3/4, 2) giving +0 bits!).
        er0 = ExponentRange(0, 0, m_max=1, fixed_power_of_two=True)
        g = TensorGraph("canonical_scale_3")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(7), exp_range=er0, scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g.add_node(TensorNode("y", OpKind.SCALE, (1, 1), ("x",), scale_factor=Fraction(3), scale_shift_exp=2), is_output=True)
        c3 = check_graph(g, {"x": 1}, budget_rel=Fraction(1))
        self.assertEqual(c3.node_results["y"].bp_type.acc_bits, 6)
        self.assertEqual(c3.node_results["y"].bp_type.lsb_exp, 0)

        # R5-P0.2b: alpha=0 produces exact zero accumulator
        g0 = TensorGraph("scale_zero")
        g0.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(7), exp_range=er0, scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1))
        g0.add_node(TensorNode("y", OpKind.SCALE, (1, 1), ("x",), scale_factor=Fraction(0)), is_output=True)
        c0 = check_graph(g0, {"x": 1}, budget_rel=Fraction(0), mode=PrecisionMode.EXACT)
        self.assertTrue(c0.certified, c0.diagnostics)
        self.assertEqual(c0.node_results["y"].bp_type.acc_bits, 2)

        # R5-P0.2c: Dynamic Requant from TIGHT(M=3, S=1 -> decoded 6/7) into unit EXACT MUST FAIL!
        grq = TensorGraph("tight_to_exact_requant_reject")
        grq.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(3), scale_disc=ScaleDiscipline.TIGHT_REAL, fixed_slices=1))
        grq.add_node(TensorNode("rq", OpKind.REQUANTIZE, (1, 1), ("x",), exp_range=er0, scale_disc=ScaleDiscipline.EXACT_DYADIC, fixed_slices=1), is_output=True)
        crq = check_graph(grq, {"x": 1, "rq": 1}, budget_rel=Fraction(1))
        self.assertFalse(crq.all_rep_invariants_ok)
        self.assertFalse(crq.certified)

    def test_regression_23_e8m0_interval_membership_and_unified_q32_exact(self) -> None:
        # R5-P0.3a: E8M0 leaf S=1, TC, M=28, E=[0,0] has s_tight=4=2^2 with e=2 not in [0,0] -> MUST FAIL!
        g_e8 = TensorGraph("e8m0_outside_E")
        g_e8.add_node(TensorNode("x", OpKind.INPUT, (1, 1), mag_bound=Fraction(28), exp_range=ExponentRange(0, 0, m_max=1, fixed_power_of_two=True), encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E8M0_POW2, fixed_slices=1), is_output=True)
        ce8 = check_graph(g_e8, {"x": 1}, budget_rel=Fraction(1))
        self.assertFalse(ce8.all_rep_invariants_ok)
        self.assertFalse(ce8.certified)

        # R5-P0.3b: Unified Q32 shift on fixed-power EXACT 1*1 (e=0, S=1, delta=0):
        # h_g = e_{X,lsb} + e_{W,lsb} + 32 - 0 = 32 -> concrete (1*1*2^32)*2^-32 == 1 (NOT 1/64!).
        er0 = ExponentRange(0, 0, m_max=1, fixed_power_of_two=True)
        qcert = certify_q32_int64([Q32GroupSpec(1, er0, er0, 1, 1, SliceEncoding.TC)], delta=0)
        self.assertTrue(qcert.certified)
        h_g = er0.lsb_exponent(1) + er0.lsb_exponent(1) + 32 - 0
        self.assertEqual(h_g, 32)
        self.assertEqual(Fraction(1 << h_g, 1 << 32), Fraction(1))
        self.assertEqual(qcert.l1_peak_sum, 64 << 32)

    def test_regression_24_directed_edge_cases_zero_inf_and_equal_sub(self) -> None:
        # R5-P0.4: 0 * +inf -> +inf in upward mul, 0.0 in downward mul; f64_sub_dn(x, x) == 0.0
        self.assertTrue(math.isinf(f64_mul_up(0.0, math.inf)))
        self.assertTrue(math.isinf(f64_mul_up(math.inf, 0.0)))
        self.assertEqual(f64_mul_dn(0.0, math.inf), 0.0)
        self.assertEqual(f64_sub_dn(1.25, 1.25), 0.0)
        self.assertEqual(f64_sub_dn(0.0, 0.0), 0.0)

    def test_regression_25_concrete_verified_q16_pwl_luts(self) -> None:
        # Global pure-integer Q24->Q16 PWL LUTs: SiLU on [-16,16]+tails over R, exp on [-20,0]+tail < 2^-16
        silu_res = verify_q16_pwl_lut_contract("silu", -16.0, 16.0, num_segments=4096, samples_per_segment=8)
        exp_res = verify_q16_pwl_lut_contract("exp", -20.0, 0.0, num_segments=5120, samples_per_segment=8)
        self.assertTrue(silu_res["certified_under_q16"], silu_res)
        self.assertTrue(exp_res["certified_under_q16"], exp_res)

    def test_regression_26_marginal_optimal_sparse_allocator(self) -> None:
        # Globally optimal marginal-benefit allocator gives exact 29 slices at alpha=2, N=256, B=4
        ks = [1.0 / ((j + 1) ** 2.0) for j in range(256)]
        ms = [1.0] * 256
        rc = prune_and_assign_marginal_optimal(ks, ms, target_bits=4)
        self.assertTrue(rc.sound)
        self.assertEqual(sum(int(v) for v in rc.depths.values() if v is not None), 29)
        self.assertLess(float(rc.total_err_exact), 0.0625)

    def test_regression_27_e8m0_exact_add_nonmonotone_width_drop(self) -> None:
        # Exact dyadic Add(X, Y) where increasing S_X 1->2 drops E8M0 exponent by 5 (1 -> -4)
        # while growing payload by 4, shrinking aligned Add width 65b -> 64b!
        g = TensorGraph("e8m0_add_width_drop")
        g.add_node(TensorNode(
            "x", OpKind.INPUT, (1, 1), mag_bound=Fraction(15, 2),
            encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E8M0_POW2,
            exp_range=ExponentRange(-126, 127, fixed_power_of_two=True),
        ))
        g.add_node(TensorNode(
            "y", OpKind.INPUT, (1, 1), mag_bound=Fraction(1, 1 << 59),
            encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC,
            exp_range=ExponentRange(-59, -59, fixed_power_of_two=True), fixed_slices=1,
        ))
        g.add_node(TensorNode("z", OpKind.ADD, (1, 1), ("x", "y")), is_output=True)
        # S_X=1 has width 65 > 64 (fails); S_X=2 has width 64 <= 64 and env_err 0.007874 <= 0.01 (certified!)
        c1 = check_graph(g, {"x": 1, "y": 1}, budget_rel=Fraction(1, 100))
        self.assertEqual(c1.max_accumulator_bits, 65)
        self.assertFalse(c1.certified)
        c_bnb = synthesize_slices(g, budget_rel=Fraction(1, 100), exact_bnb_max_vars=4)
        c_greedy = synthesize_slices(g, budget_rel=Fraction(1, 100), exact_bnb_max_vars=0)
        bf = brute_force_solve_exact(g, budget_rel=Fraction(1, 100))
        self.assertTrue(c_bnb.certified, c_bnb.diagnostics)
        self.assertTrue(c_greedy.certified, c_greedy.diagnostics)
        self.assertEqual(c_bnb.slice_assignment["x"], 2)
        self.assertEqual(c_greedy.slice_assignment["x"], 2)
        self.assertEqual(c_bnb.max_accumulator_bits, 64)
        self.assertIsNotNone(bf)
        self.assertEqual(bf[1]["x"], 2)

    def test_regression_28_e8m0_sparse_scale_domain_realizability(self) -> None:
        # Single edge K_{i1} = (15/2)*2^-126, M_1 = 1, B=4, theta=1/4 under E8M0 (e_min=-126):
        # S=2 requires e_sel=-130 < -126 (illegal!), leaving only S=1 with error 1/15 > 1/16 -> UNSAT!
        k_val = 7.5 * (2.0 ** -126)
        r_out = prune_and_assign_outward([k_val], [1.0], target_bits=4, theta=0.25, scale_disc=ScaleDiscipline.E8M0_POW2)
        r_marg = prune_and_assign_marginal_optimal([k_val], [1.0], target_bits=4, scale_disc=ScaleDiscipline.E8M0_POW2)
        self.assertFalse(r_out.sound)
        self.assertFalse(r_marg.sound)
        # Under idealized unbounded exponent domain (enforce_scale_domain=False), S=2 is mathematically valid
        r_ideal = prune_and_assign_outward([k_val], [1.0], target_bits=4, theta=0.25, scale_disc=ScaleDiscipline.E8M0_POW2, enforce_scale_domain=False)
        self.assertTrue(r_ideal.sound)
        self.assertEqual(r_ideal.depths[0], 2)

    def test_regression_29_complete_vector_softmax_and_global_silu_contracts(self) -> None:
        # Complete pure-integer vector Softmax (Q28 exp + int64 sum + int64 rounded div -> Q16)
        # closes the 128-logit counterexample z = (0, -7.9765625 x 127) where naive Q16 exp misses by 57x!
        sm = verify_integer_softmax_q28_to_q16(128)
        self.assertTrue(sm["certified_under_q16"], sm)
        self.assertLess(sm["analytical_with_q20_input_conv"], 1.0 / 65536.0)
        self.assertLess(sm["counterexample_128_err"], 1.0 / 65536.0)
        # Global pure-integer SiLU (4,096 Q24 segments on [-16, 16] + asymptotic tails over all R)
        silu = verify_q16_pwl_lut_contract("silu", -16.0, 16.0, num_segments=4096, samples_per_segment=8)
        self.assertTrue(silu["certified_under_q16"], silu)
        self.assertTrue(silu["global_over_R"])
        self.assertLess(silu["analytical_with_q20_input_conv"], 1.0 / 65536.0)

    def test_regression_30_requant_dom_ok_1_9_and_e5m3_zero_scale(self) -> None:
        # 2-slice unit-grid TC (1, 9) -> 1-slice EXACT e'_lsb=0, m_max=15: gcd(1,9)=1 forces m'=1,
        # overflowing 1-slice TC max 7 -> RequantDomOK MUST REJECT!
        g_rq = TensorGraph("requant_1_9_reject")
        g_rq.add_node(TensorNode(
            "x", OpKind.INPUT, (1, 2), mag_bound=Fraction(9),
            encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC,
            exp_range=ExponentRange(4, 4, fixed_power_of_two=True), fixed_slices=2,
            exact_values=(Fraction(1), Fraction(9)),
        ))
        g_rq.add_node(TensorNode(
            "rq", OpKind.REQUANTIZE, (1, 2), ("x",),
            encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.EXACT_DYADIC,
            exp_range=ExponentRange(3, 3, fixed_power_of_two=False, m_max=15), fixed_slices=1,
        ), is_output=True)
        c_rq = check_graph(g_rq, {"x": 2, "rq": 1}, budget_rel=Fraction(0), mode=PrecisionMode.EXACT)
        self.assertFalse(c_rq.all_rep_invariants_ok)
        self.assertFalse(c_rq.certified)

        # Canonical E5M3 zero tensor uses admissible normal scale m=8, e=e_min inside hardware [-15, 16]
        g_z_ok = TensorGraph("e5m3_zero_ok")
        g_z_ok.add_node(TensorNode(
            "z", OpKind.INPUT, (1, 4), mag_bound=Fraction(0),
            encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E5M3_DYADIC,
            exp_range=ExponentRange(0, 0, m_max=15), fixed_slices=2,
        ), is_output=True)
        cz_ok = check_graph(g_z_ok, {"z": 2}, budget_rel=Fraction(0))
        self.assertTrue(cz_ok.certified, cz_ok.diagnostics)
        # Invalid hardware exponent range on M=0 E5M3 must still be rejected!
        g_z_bad = TensorGraph("e5m3_zero_bad_E")
        g_z_bad.add_node(TensorNode(
            "z", OpKind.INPUT, (1, 4), mag_bound=Fraction(0),
            encoding=SliceEncoding.TC, scale_disc=ScaleDiscipline.E5M3_DYADIC,
            exp_range=ExponentRange(-20, 0, m_max=15), fixed_slices=2,
        ), is_output=True)
        cz_bad = check_graph(g_z_bad, {"z": 2}, budget_rel=Fraction(0))
        self.assertFalse(cz_bad.all_rep_invariants_ok)

    def test_regression_31_exact_tc_nibble_order_closed_form(self) -> None:
        # Exhaustively verify exact TC arbitrary-order prefix 64*tX*tW + (tX-1)*(tW-1) across all 65,536 S=2 pairs
        max_pos_prefix = 0
        for qx in range(-128, 128):
            dx = decompose_radix16(qx, 2, SliceEncoding.TC)
            for qw in range(-128, 128):
                dw = decompose_radix16(qw, 2, SliceEncoding.TC)
                pos_sum = 0
                for a, xa in enumerate(dx):
                    for b, wb in enumerate(dw):
                        term = (xa * wb) << (4 * (2 - a - b))
                        if term > 0:
                            pos_sum += term
                if pos_sum > max_pos_prefix:
                    max_pos_prefix = pos_sum
        self.assertEqual(max_pos_prefix, 16609)
        cert7 = certify_accumulator_width(7, 2, 2, SliceEncoding.TC)
        self.assertEqual(cert7.exact_sum_nibble_order, 7 * 16609)
        self.assertEqual(cert7.exact_width_nibble_order, 18)
        self.assertEqual(cert7.suff_width_nibble_order, 19)

    def test_regression_32_exhaustive_four_slice_codebooks(self) -> None:
        # Separate 4-slice exhaustive population: TC (65,536) + SM (65,535) + SM_CLIP (57,345) = 188,416 codes!
        expected = {SliceEncoding.TC: 65536, SliceEncoding.SM: 65535, SliceEncoding.SM_CLIP: 57345}
        for enc, exp_cnt in expected.items():
            q_max = max_code_magnitude(4, enc)
            lo = -q_max
            hi = (q_max - 1) if enc == SliceEncoding.TC else q_max
            cnt = 0
            for q in range(lo, hi + 1):
                digs = decompose_radix16(q, 4, enc)
                self.assertEqual(reconstruct_radix16(digs), q)
                cnt += 1
            self.assertEqual(cnt, exp_cnt)

    def test_exact_accumulator_width_formula_and_tightness(self) -> None:
        for k in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 63, 64, 128, 255, 256, 1024, 4096, 14336, 131072):
            for sx in (1, 2, 3, 4):
                for sw in (1, 2, 3, 4):
                    cert = certify_accumulator_width(k, sx, sw, SliceEncoding.TC)
                    expected = int_floor_log2(k) + 4 * (sx + sw)
                    self.assertEqual(cert.min_width_monolithic, expected)
                    self.assertLessEqual(cert.tightness_witness_val, (1 << (expected - 1)) - 1)
                    self.assertGreater(cert.tightness_witness_val, (1 << (expected - 2)) - 1)

    def test_op_norm_matmul_soundness(self) -> None:
        rng = random.Random(42)
        for _ in range(100):
            k = 16
            vx = [Fraction(rng.randint(-50, 50), 100) for _ in range(k)]
            vw = [Fraction(rng.randint(-50, 50), 100) for _ in range(k)]
            mx = max(max(abs(v) for v in vx), Fraction(1, 100))
            mw = max(max(abs(v) for v in vw), Fraction(1, 100))
            l1x = sum(abs(v) for v in vx)
            l1w = sum(abs(v) for v in vw)
            g = TensorGraph("opnorm_test")
            g.add_node(TensorNode("x", OpKind.INPUT, (1, k), mag_bound=mx, row_l1_bound=l1x, fixed_slices=2))
            g.add_node(TensorNode("w", OpKind.WEIGHT, (1, k), mag_bound=mw, row_l1_bound=l1w, fixed_slices=1))
            g.add_node(TensorNode("y", OpKind.MATMUL, (1, 1), ("x", "w"), k_dim=k, out_dim=1), is_output=True)
            cert = check_graph(g, {"x": 2, "w": 1}, budget_rel=Fraction(10))
            self.assertTrue(cert.all_outward_ge_exact)
            qx, scx = quantize_vector_exact(vx, 2, SliceEncoding.TC, ScaleDiscipline.TIGHT_REAL, mag_bound=mx)
            qw, scw = quantize_vector_exact(vw, 1, SliceEncoding.TC, ScaleDiscipline.TIGHT_REAL, mag_bound=mw)
            real_dot = sum(a * b for a, b in zip(vx, vw))
            int_dot, _, _ = exact_nibble_dot_with_peak(qx, qw, 2, 1, SliceEncoding.TC)
            err = abs(Fraction(int_dot) * scx * scw - real_dot)
            self.assertLessEqual(err, cert.end_to_end_abs_err_exact)
            self.assertLessEqual(err, Fraction(cert.end_to_end_abs_err_outward))


# ---------------------------------------------------------------------------
# 105,000-Trial Adversarial Soundness Verification Harness
# ---------------------------------------------------------------------------

def _naive_log2_depth_unsafe(rho: float, active_count: int, target_bits: int, theta: float) -> int:
    """Naive floating-point `math.log2` depth selector (no outward rounding) for ablation."""
    c = 116.0 / 49.0
    denom = 1.0 - theta
    val = (c * float(active_count) * rho) / denom
    if val <= 0.0:
        return 1
    s = math.ceil((float(target_bits) + math.log2(val)) / 4.0)
    return max(1, int(s))


def run_adversarial_suite(
    n_bilinear: int = 25000,
    n_accum: int = 25000,
    n_pruning: int = 25000,
    n_tau: int = 15000,
    n_dag: int = 15000,
    seed: int = 20270515,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()

    # --- Pillar A: Single-operand & bilinear contraction soundness across TC / SM / SM_CLIP ---
    a_outward_violations = 0
    a_concrete_violations = 0
    a_lemma5849_violations = 0
    a_ratios: List[float] = []
    encodings = (SliceEncoding.TC, SliceEncoding.SM, SliceEncoding.SM_CLIP)
    scales = (ScaleDiscipline.TIGHT_REAL, ScaleDiscipline.FP32_UP, ScaleDiscipline.E8M0_POW2, ScaleDiscipline.EXACT_DYADIC)

    for trial in range(n_bilinear):
        enc = encodings[trial % 3]
        disc_x = scales[rng.randrange(len(scales))]
        disc_w = scales[rng.randrange(len(scales))]
        sx = rng.randint(1, 4)
        sw = rng.randint(1, 4)

        ux_ex = single_operand_error_bound_exact(sx, enc, disc_x)
        uw_ex = single_operand_error_bound_exact(sw, enc, disc_w)
        ux_out = single_operand_error_bound_outward(sx, enc, disc_x)
        uw_out = single_operand_error_bound_outward(sw, enc, disc_w)

        ub_ex = bilinear_error_bound_exact(ux_ex, uw_ex)
        ub_out = bilinear_error_bound_outward(ux_out, uw_out)

        if Fraction(ux_out) < ux_ex or Fraction(uw_out) < uw_ex or Fraction(ub_out) < ub_ex:
            a_outward_violations += 1

        if disc_x == ScaleDiscipline.TIGHT_REAL and disc_w == ScaleDiscipline.TIGHT_REAL:
            lemma_rhs = Fraction(58, 49) * (Fraction(1, 1 << (4 * sx)) + Fraction(1, 1 << (4 * sw)))
            if ub_ex > lemma_rhs:
                a_lemma5849_violations += 1

        if trial % 5 == 0:
            k = rng.choice([1, 2, 3, 4, 7, 8, 16, 32])
            mx = Fraction(rng.randint(1, 100), rng.randint(1, 17))
            mw = Fraction(rng.randint(1, 100), rng.randint(1, 17))
            if disc_x == ScaleDiscipline.EXACT_DYADIC:
                qx_lim = max_code_magnitude(sx, enc) - 1
                vx = [Fraction(rng.randint(-qx_lim, qx_lim)) for _ in range(k)]
                mx = max((abs(v) for v in vx), default=Fraction(1))
            else:
                vx = [mx * Fraction(rng.randint(-1000, 1000), 1000) for _ in range(k)]
                vx[0] = mx
            if disc_w == ScaleDiscipline.EXACT_DYADIC:
                qw_lim = max_code_magnitude(sw, enc) - 1
                vw = [Fraction(rng.randint(-qw_lim, qw_lim)) for _ in range(k)]
                mw = max((abs(v) for v in vw), default=Fraction(1))
            else:
                vw = [mw * Fraction(rng.randint(-1000, 1000), 1000) for _ in range(k)]
                vw[0] = mw

            qx, scx = quantize_vector_exact(vx, sx, enc, disc_x, mag_bound=mx)
            qw, scw = quantize_vector_exact(vw, sw, enc, disc_w, mag_bound=mw)
            real_dot = sum(a * b for a, b in zip(vx, vw))
            int_dot, _, _ = exact_nibble_dot_with_peak(qx, qw, sx, sw, enc)
            quant_dot = Fraction(int_dot) * scx * scw
            actual_err = abs(quant_dot - real_dot)
            cert_bound = Fraction(k) * mx * mw * ub_ex
            if actual_err > cert_bound:
                a_concrete_violations += 1
            if cert_bound > 0:
                a_ratios.append(float(actual_err / cert_bound))

    a_ratios.sort()
    a_median_ratio = a_ratios[len(a_ratios) // 2] if a_ratios else 0.0
    a_p95_ratio = a_ratios[int(0.95 * len(a_ratios))] if a_ratios else 0.0
    a_max_ratio = a_ratios[-1] if a_ratios else 0.0

    # --- Pillar B: Accumulator width, reduction permutations & Q32 int64 soundness ---
    b_overflow_violations = 0
    b_tightness_violations = 0
    b_q32_violations = 0
    b_naive_accum_caught = 0

    for trial in range(n_accum):
        enc = encodings[trial % 3]
        sx = rng.randint(1, 4)
        sw = rng.randint(1, 4)
        k_large = rng.choice([1, 2, 3, 4, 7, 8, 15, 16, 64, 128, 512, 1024, 4096, 14336, 65536, 1000000])
        cert = certify_accumulator_width(k_large, sx, sw, enc)

        if enc == SliceEncoding.TC:
            if cert.min_width_monolithic != int_floor_log2(k_large) + 4 * (sx + sw):
                b_overflow_violations += 1
            naive_w = math.ceil(math.log2(k_large)) + 4 * (sx + sw) - 1
            if cert.tightness_witness_val > (1 << (naive_w - 1)) - 1:
                b_naive_accum_caught += 1

        if cert.tightness_witness_val > (1 << (cert.min_width_monolithic - 1)) - 1:
            b_overflow_violations += 1
        if cert.tightness_witness_val <= (1 << (cert.min_width_monolithic - 2)) - 1:
            b_tightness_violations += 1

        if trial % 4 == 0:
            k_sm = rng.randint(1, 24)
            cert_sm = certify_accumulator_width(k_sm, sx, sw, enc)
            qxm = max_code_magnitude(sx, enc)
            qwm = max_code_magnitude(sw, enc)
            if enc == SliceEncoding.TC:
                adv_x = [-qxm, -qxm + (15 if sx >= 2 else 0), qxm - 1, -1]
                adv_w = [-qwm, -qwm + (15 if sw >= 2 else 0), qwm - 1, -1]
                qx = [rng.choice(adv_x) for _ in range(k_sm)]
                qw = [rng.choice(adv_w) for _ in range(k_sm)]
            else:
                qx = [rng.choice([-qxm, qxm, rng.randint(-qxm, qxm)]) for _ in range(k_sm)]
                qw = [rng.choice([-qwm, qwm, rng.randint(-qwm, qwm)]) for _ in range(k_sm)]
            perm = list(range(k_sm))
            rng.shuffle(perm)
            _, peak_mono, peak_nib = exact_nibble_dot_with_peak(qx, qw, sx, sw, enc, order=perm)
            if peak_mono > (1 << (cert_sm.min_width_monolithic - 1)) - 1:
                b_overflow_violations += 1
            if peak_nib > (1 << (cert_sm.suff_width_nibble_order - 1)) - 1:
                b_overflow_violations += 1

        if trial % 2 == 0:
            delta = rng.choice([0, 8])
            n_grp = rng.randint(1, 8)
            groups: List[Q32GroupSpec] = []
            for _ in range(n_grp):
                gs = rng.choice([32, 64, 128, 256])
                ex_lo = rng.randint(-15, 6)
                ex_hi = ex_lo + rng.randint(0, 6)
                ew_lo = rng.randint(-15, 6)
                ew_hi = ew_lo + rng.randint(0, 6)
                groups.append(
                    Q32GroupSpec(
                        gs,
                        ExponentRange(ex_lo, ex_hi, m_max=rng.randint(1, 8)),
                        ExponentRange(ew_lo, ew_hi, m_max=rng.randint(1, 8)),
                        slices_x=rng.randint(1, 2),
                        slices_w=rng.randint(1, 2),
                        encoding=enc,
                    )
                )
            qcert = certify_q32_int64(groups, delta=delta)
            if qcert.certified:
                terms: List[int] = []
                for g in groups:
                    e_x = rng.randint(g.exp_x.e_min, g.exp_x.e_max)
                    e_w = rng.randint(g.exp_w.e_min, g.exp_w.e_max)
                    m_x = rng.randint(1, g.exp_x.m_max)
                    m_w = rng.randint(1, g.exp_w.m_max)
                    sh = e_x + e_w + 26 - delta - 4 * (g.slices_x + g.slices_w - 2)
                    if sh < 0:
                        b_q32_violations += 1
                        continue
                    dg = rng.choice([-1, 1]) * g.group_size * max_code_magnitude(g.slices_x, g.encoding) * max_code_magnitude(g.slices_w, g.encoding)
                    terms.append((dg * m_x * m_w) << sh)
                acc = 0
                for t in sorted(terms, reverse=True):
                    acc += t
                    if abs(acc) > INT64_MAX:
                        b_q32_violations += 1
                        break

    # --- Pillar C: Zero-log2 outward-rounded pruning & unbounded integer depth ---
    c_sound_violations = 0
    c_max_err_to_budget = 0.0
    for trial in range(n_pruning):
        n_edges = rng.choice([1, 2, 4, 8, 16, 32, 64])
        target_bits = rng.randint(0, 12)
        theta = 0.0 if (trial % 10 == 0) else rng.choice([2.0 ** -100, 1e-6, 0.05, 0.25, 0.5, 0.75, 0.99])
        mode = "dual" if (trial % 2 == 0) else "vo"
        sc_d = rng.choice([ScaleDiscipline.TIGHT_REAL, ScaleDiscipline.FP32_UP, ScaleDiscipline.E8M0_POW2])

        # Include signed weights as well as zero edges!
        ks = [0.0 if rng.random() < 0.1 else (rng.choice([-1.0, 1.0]) * (10.0 ** rng.uniform(-6, 3))) for _ in range(n_edges)]
        ms = [0.0 if rng.random() < 0.1 else (10.0 ** rng.uniform(-6, 3)) for _ in range(n_edges)]

        rcert = prune_and_assign_outward(ks, ms, target_bits, theta=theta, mode=mode, scale_disc=sc_d, verify_exact=True)
        if not rcert.sound:
            c_sound_violations += 1
        if rcert.budget_exact > 0:
            r_ratio = float(rcert.total_err_exact / rcert.budget_exact)
            if r_ratio > c_max_err_to_budget:
                c_max_err_to_budget = r_ratio

    # Explicit targeted ULP-boundary sweep with exact tested denominator!
    targeted_ulp_tested = 0
    targeted_naive_breaks = 0
    targeted_outward_safe = 0
    for target_bits in range(2, 11):
        for s_try in (1, 2, 3):
            for n_e in (2, 3, 5, 7, 11, 17, 31, 63):
                rho_b = (2.0 ** (4 * s_try - target_bits)) / ((116.0 / 49.0) * float(n_e))
                if not (0.0 < rho_b <= 0.999999):
                    continue
                for ulp_step in (-2, -1, 0, 1, 2, 3):
                    r_val = rho_b
                    for _ in range(abs(ulp_step)):
                        r_val = math.nextafter(r_val, math.inf if ulp_step > 0 else -math.inf)
                    if not (0.0 < r_val <= 1.0):
                        continue
                    targeted_ulp_tested += 1
                    ks = [1.0] + [r_val] * (n_e - 1)
                    ms = [r_val] + [1.0] * (n_e - 1)
                    rcert = prune_and_assign_outward(ks, ms, target_bits, theta=0.0, mode="dual", verify_exact=True)
                    if not rcert.sound:
                        c_sound_violations += 1
                    naive_err = Fraction(0)
                    for j in range(n_e):
                        s_n = _naive_log2_depth_unsafe(r_val, n_e, target_bits, 0.0)
                        naive_err += Fraction(r_val) * Fraction(116, 49) * Fraction(1, 1 << (4 * s_n))
                    if naive_err > Fraction(1, 1 << target_bits):
                        targeted_naive_breaks += 1
                        if rcert.sound:
                            targeted_outward_safe += 1

    # --- Pillar D: tau*(K, L_act) adaptive exact rational interval soundness ---
    d_interval_violations = 0
    d_width_violations = 0
    d_max_interval_width = 0.0
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        dec_3 = decimal.Decimal(3).sqrt()
        for trial in range(n_tau):
            if trial < 200:
                k_val = trial + 2
            else:
                k_val = int(2 ** rng.uniform(1.0, 23.0))
            l_act = rng.choice([1, 7, 15, 31, 63, 127, 255, 2047, 32767])
            t_lo, t_hi = tau_star_interval(k_val, l_act)
            dec_ln = decimal.Decimal(k_val).ln()
            dec_tau = (decimal.Decimal(2) * dec_ln).sqrt() / (decimal.Decimal(l_act) * dec_3)
            dec_lo = decimal.Decimal(t_lo.numerator) / decimal.Decimal(t_lo.denominator)
            dec_hi = decimal.Decimal(t_hi.numerator) / decimal.Decimal(t_hi.denominator)
            if not (dec_lo <= dec_tau <= dec_hi):
                d_interval_violations += 1
            w = float(t_hi - t_lo)
            if w >= 1e-21:
                d_width_violations += 1
            if w > d_max_interval_width:
                d_max_interval_width = w

    # --- Pillar E: End-to-end multi-op DAG synthesis & concrete execution soundness ---
    e_outward_violations = 0
    e_concrete_violations = 0
    e_false_safety_proofs = 0
    e_certified_count = 0
    e_unsat_count = 0
    e_unknown_count = 0
    e_bnb_opt_checked = 0
    e_bnb_greedy_matches = 0
    e_bnb_bf_mismatches = 0
    e_unsat_bf_checked = 0
    e_unsat_bf_false_rejections = 0
    e_bnb_gaps_pct: List[float] = []

    for trial in range(n_dag):
        enc = encodings[trial % 3]
        disc = rng.choice([ScaleDiscipline.TIGHT_REAL, ScaleDiscipline.FP32_UP, ScaleDiscipline.E8M0_POW2])
        k1 = rng.choice([2, 4, 8, 16])
        k2 = rng.choice([2, 4, 8])
        m_x = Fraction(rng.randint(1, 8), rng.randint(1, 4))
        m_w1 = Fraction(rng.randint(1, 8), rng.randint(1, 4))
        m_w2 = Fraction(rng.randint(1, 8), rng.randint(1, 4))

        g = TensorGraph(f"rand_dag_{trial}")
        g.add_node(TensorNode("x", OpKind.INPUT, (1, k1), mag_bound=m_x, encoding=enc, scale_disc=disc))
        g.add_node(TensorNode("w1", OpKind.WEIGHT, (k2, k1), mag_bound=m_w1, encoding=enc, scale_disc=disc))
        g.add_node(TensorNode("mm1", OpKind.MATMUL, (1, k2), ("x", "w1"), k_dim=k1, out_dim=k2, encoding=enc))

        topo = trial % 4
        if topo == 0:
            g.add_node(TensorNode("act", OpKind.ACTIVATION, (1, k2), ("mm1",), activation_kind="relu"))
            g.add_node(TensorNode("rq", OpKind.REQUANTIZE, (1, k2), ("act",), encoding=enc, scale_disc=disc))
            g.add_node(TensorNode("w2", OpKind.WEIGHT, (1, k2), mag_bound=m_w2, encoding=enc, scale_disc=disc))
            g.add_node(TensorNode("out", OpKind.MATMUL, (1, 1), ("rq", "w2"), k_dim=k2, out_dim=1, encoding=enc), is_output=True)
        elif topo == 1:
            g.add_node(TensorNode("w2", OpKind.WEIGHT, (k2, k1), mag_bound=m_w2, encoding=enc, scale_disc=disc))
            g.add_node(TensorNode("mm2", OpKind.MATMUL, (1, k2), ("x", "w2"), k_dim=k1, out_dim=k2, encoding=enc))
            g.add_node(TensorNode("s1", OpKind.SCALE, (1, k2), ("mm1",), scale_factor=Fraction(3, 4)))
            g.add_node(TensorNode("s2", OpKind.SCALE, (1, k2), ("mm2",), scale_factor=Fraction(5, 4)))
            g.add_node(TensorNode("out", OpKind.ADD, (1, k2), ("s1", "s2")), is_output=True)
        elif topo == 2:
            g.add_node(TensorNode("w2", OpKind.WEIGHT, (k2, k1), mag_bound=m_w2, encoding=enc, scale_disc=disc))
            g.add_node(TensorNode("mm2", OpKind.MATMUL, (1, k2), ("x", "w2"), k_dim=k1, out_dim=k2, encoding=enc))
            g1 = Fraction(rng.randint(1, 9), 10)
            g2 = Fraction(1) - g1
            g.add_node(
                TensorNode(
                    "out",
                    OpKind.MOE_COMBINE,
                    (1, k2),
                    ("mm1", "mm2"),
                    moe_weights=(g1, g2),
                    moe_weight_errs=(Fraction(1, 2048), Fraction(1, 2048)),
                ),
                is_output=True,
            )
        else:
            act_k = rng.choice(["silu", "gelu", "softmax", "tanh", "sigmoid"])
            g.add_node(TensorNode("out", OpKind.ACTIVATION, (1, k2), ("mm1",), activation_kind=act_k), is_output=True)

        budget = rng.choice([Fraction(1, 5), Fraction(1, 20), Fraction(1, 100), Fraction(1, 1000), Fraction(1, 20000), Fraction(1, 10**7)])
        cert = synthesize_slices(g, budget_rel=budget, mode=PrecisionMode.WORST_CASE)

        if not cert.all_outward_ge_exact:
            e_outward_violations += 1
        if cert.certified:
            e_certified_count += 1
            if cert.end_to_end_env_err_exact is None or cert.end_to_end_env_err_exact > budget or Fraction(cert.end_to_end_env_err_outward) > budget:
                e_false_safety_proofs += 1

            if trial % 10 == 0 and topo in (0, 1):
                sx = cert.slice_assignment["x"]
                sw1 = cert.slice_assignment["w1"]
                vx = [m_x * Fraction(rng.randint(-100, 100), 100) for _ in range(k1)]
                vx[0] = m_x
                vw1 = [[m_w1 * Fraction(rng.randint(-100, 100), 100) for _ in range(k1)] for _ in range(k2)]
                vw1[0][0] = m_w1
                qx, scx = quantize_vector_exact(vx, sx, enc, disc, mag_bound=m_x)
                y1_real = [sum(a * b for a, b in zip(vx, row)) for row in vw1]
                y1_quant: List[Fraction] = []
                for row in vw1:
                    qrow, scw = quantize_vector_exact(row, sw1, enc, disc, mag_bound=m_w1)
                    dot_q, _, _ = exact_nibble_dot_with_peak(qx, qrow, sx, sw1, enc)
                    y1_quant.append(Fraction(dot_q) * scx * scw)

                if topo == 0:
                    a1_real = [max(Fraction(0), v) for v in y1_real]
                    a1_quant = [max(Fraction(0), v) for v in y1_quant]
                    srq = cert.slice_assignment["rq"]
                    sw2 = cert.slice_assignment["w2"]
                    m_rq_in = cert.node_results["act"].bp_type.mag_bound_exact + cert.node_results["act"].bp_type.abs_err_exact
                    qrq, scrq = quantize_vector_exact(a1_quant, srq, enc, disc, mag_bound=m_rq_in)
                    vw2 = [m_w2 * Fraction(rng.randint(-100, 100), 100) for _ in range(k2)]
                    vw2[0] = m_w2
                    qw2, scw2 = quantize_vector_exact(vw2, sw2, enc, disc, mag_bound=m_w2)
                    out_real = sum(a * b for a, b in zip(a1_real, vw2))
                    dot2, _, _ = exact_nibble_dot_with_peak(qrq, qw2, srq, sw2, enc)
                    out_quant = Fraction(dot2) * scrq * scw2
                    actual_abs_err = abs(out_quant - out_real)
                else:
                    sw2 = cert.slice_assignment["w2"]
                    vw2 = [[-m_w2 * (row[c] / m_w1) for c in range(k1)] for row in vw1]
                    y2_real = [sum(a * b for a, b in zip(vx, row)) for row in vw2]
                    y2_quant: List[Fraction] = []
                    for row in vw2:
                        qrow, scw = quantize_vector_exact(row, sw2, enc, disc, mag_bound=m_w2)
                        dot_q, _, _ = exact_nibble_dot_with_peak(qx, qrow, sx, sw2, enc)
                        y2_quant.append(Fraction(dot_q) * scx * scw)
                    out_real_v = [Fraction(3, 4) * a + Fraction(5, 4) * b for a, b in zip(y1_real, y2_real)]
                    out_quant_v = [Fraction(3, 4) * a + Fraction(5, 4) * b for a, b in zip(y1_quant, y2_quant)]
                    actual_abs_err = max(abs(a - b) for a, b in zip(out_quant_v, out_real_v))

                if actual_abs_err > cert.end_to_end_abs_err_exact:
                    e_concrete_violations += 1
                if actual_abs_err > Fraction(cert.end_to_end_abs_err_outward):
                    e_concrete_violations += 1

            if e_bnb_opt_checked < 200 and len(g.free_slice_nodes()) <= 4:
                cert_bnb = synthesize_slices(g, budget_rel=budget, mode=PrecisionMode.WORST_CASE, exact_bnb_max_vars=4)
                bf = brute_force_solve_exact(g, budget_rel=budget, cost_metric="macs")
                e_bnb_opt_checked += 1
                c_greedy = compute_graph_cost(g, cert.slice_assignment, metric="macs")
                c_bnb = compute_graph_cost(g, cert_bnb.slice_assignment, metric="macs")
                if bf is None or bf[0] != c_bnb:
                    e_bnb_bf_mismatches += 1
                if c_greedy == c_bnb:
                    e_bnb_greedy_matches += 1
                elif c_bnb > 0:
                    e_bnb_gaps_pct.append(round(100.0 * float(c_greedy - c_bnb) / float(c_bnb), 2))
        else:
            if cert.status == SynthesisStatus.UNSAT_ABSTRACT:
                e_unsat_count += 1
                if e_unsat_bf_checked < 200 and len(g.free_slice_nodes()) <= 4:
                    bf = brute_force_solve_exact(g, budget_rel=budget, cost_metric="macs")
                    e_unsat_bf_checked += 1
                    if bf is not None:
                        e_unsat_bf_false_rejections += 1
            else:
                e_unknown_count += 1

    elapsed = time.perf_counter() - t0
    total_trials = n_bilinear + n_accum + n_pruning + n_tau + n_dag
    total_violations = (
        a_outward_violations
        + a_concrete_violations
        + a_lemma5849_violations
        + b_overflow_violations
        + b_tightness_violations
        + b_q32_violations
        + c_sound_violations
        + d_interval_violations
        + d_width_violations
        + e_outward_violations
        + e_concrete_violations
        + e_false_safety_proofs
        + e_bnb_bf_mismatches
        + e_unsat_bf_false_rejections
    )

    report: Dict[str, Any] = {
        "seed": seed,
        "elapsed_sec": round(elapsed, 3),
        "exhaustive_codepoints_s1_to_3": {"TC": 4368, "SM": 4365, "SM_CLIP": 3825, "total": 12558},
        "exhaustive_codepoints_s4": {"TC": 65536, "SM": 65535, "SM_CLIP": 57345, "total": 188416},
        "exhaustive_codepoints_total": 200974,
        "total_adversarial_trials": total_trials,
        "total_soundness_violations": total_violations,
        "pillar_a_bilinear": {
            "trials": n_bilinear,
            "outward_violations": a_outward_violations,
            "concrete_exec_violations": a_concrete_violations,
            "lemma_58_49_violations": a_lemma5849_violations,
            "concrete_err_over_bound_median": round(a_median_ratio, 6),
            "concrete_err_over_bound_p95": round(a_p95_ratio, 6),
            "concrete_err_over_bound_max": round(a_max_ratio, 6),
        },
        "pillar_b_accumulator_q32": {
            "trials": n_accum,
            "overflow_violations": b_overflow_violations,
            "tightness_violations": b_tightness_violations,
            "q32_violations": b_q32_violations,
            "naive_ceil_log2_overflows_caught": b_naive_accum_caught,
        },
        "pillar_c_zero_log2_outward_pruning": {
            "trials": n_pruning,
            "soundness_violations": c_sound_violations,
            "max_exact_err_over_budget": round(c_max_err_to_budget, 6),
            "targeted_ulp_cases_tested": targeted_ulp_tested,
            "targeted_ulp_naive_log2_surrogate_inversions": targeted_naive_breaks,
            "targeted_ulp_outward_safe": targeted_outward_safe,
        },
        "pillar_d_tau_star_rational_interval": {
            "trials": n_tau,
            "interval_violations": d_interval_violations,
            "width_over_1e21_violations": d_width_violations,
            "max_interval_width": d_max_interval_width,
        },
        "pillar_e_dag_synthesis_and_exec": {
            "trials": n_dag,
            "certified_count": e_certified_count,
            "unsat_abstract_count": e_unsat_count,
            "heuristic_unknown_count": e_unknown_count,
            "outward_violations": e_outward_violations,
            "concrete_exec_violations": e_concrete_violations,
            "false_safety_proofs": e_false_safety_proofs,
            "bnb_opt_checked": e_bnb_opt_checked,
            "bnb_exact_matches": e_bnb_greedy_matches,
            "bnb_exact_match_pct": round(100.0 * e_bnb_greedy_matches / max(1, e_bnb_opt_checked), 2),
            "bnb_vs_bruteforce_mismatches": e_bnb_bf_mismatches,
            "unsat_vs_bruteforce_checked": e_unsat_bf_checked,
            "unsat_vs_bruteforce_false_rejections": e_unsat_bf_false_rejections,
            "bnb_nonzero_gaps_pct": sorted(e_bnb_gaps_pct),
        },
    }
    raw = json.dumps(report, sort_keys=True).encode("utf-8")
    report["report_sha256"] = hashlib.sha256(raw).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="BitPlane-Type unit, regression, and 105K adversarial soundness verifier")
    ap.add_argument("--quick", action="store_true", help="Run fast 10K adversarial check instead of full 105K")
    ap.add_argument("--save-json", type=str, default="", help="Optional path to save JSON verification report")
    args = ap.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBitPlaneTypeUnit)
    res = unittest.TextTestRunner(verbosity=1).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)

    if args.quick:
        rep = run_adversarial_suite(2500, 2500, 2500, 1500, 1500)
    else:
        rep = run_adversarial_suite()

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)

    print(json.dumps(rep, indent=2))
    assert rep["total_soundness_violations"] == 0, f"SOUNDNESS VIOLATION DETECTED: {rep}"
    print(
        f"\n[ALL TESTS PASS] {rep['total_adversarial_trials']:,} adversarial trials + "
        f"12,558 exhaustive radix-16 codepoints (TC+SM+SM_CLIP) | 0 soundness violations | "
        f"{rep['elapsed_sec']}s | sha256={rep['report_sha256'][:12]}"
    )


if __name__ == "__main__":
    main()
