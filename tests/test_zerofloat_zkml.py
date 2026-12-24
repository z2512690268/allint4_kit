#!/usr/bin/env python3
"""
Comprehensive zero-dependency unit test suite for zerofloat_zkml.py.
Verified on stock Python 3.9+ without third-party packages.
"""
from __future__ import annotations
import sys, pathlib
_SYS_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "allint4" / "systems")
if _SYS_DIR not in sys.path: sys.path.insert(0, _SYS_DIR)

import math
import random
import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from zerofloat_zkml import (
    BLS12_381_R,
    BLS12_381_TWO_ADICITY,
    BN254_P,
    BN254_TWO_ADICITY,
    LinearCombination,
    R1CSCircuit,
    UCMCOmegaV2Config,
    analyze_ckks_rescaling_depth,
    build_nonnegative_decay_kernel,
    certify_baseline_poly_errors,
    compile_standard_transformer_plonkish,
    compile_standard_transformer_r1cs,
    compile_ucmc_omega_v2_plonkish,
    compile_ucmc_omega_v2_r1cs,
    decompose_bijective_radix16,
    exact_analytical_r1cs_counts,
    exact_shift_round,
    fp_inv,
    fp_mod,
    fp_to_signed,
    init_ucmc_omega_v2_weights,
    native_fixed_point_transformer_block,
    native_ucmc_omega_v2_block,
    reconstruct_bijective_radix16,
    reference_fp64_transformer_block,
    run_spartan_outer_sumcheck,
    run_witness_commit_and_verify,
    run_witness_mutation_audit,
    stress_test_multiseed_stability,
    verify_bfv_shift_degree_obstruction,
    verify_rounded_operator_norm_recurrence,
    verify_zk_causal_prefix_invariance,
)


class TestZeroFloatZKML(unittest.TestCase):
    def test_fields_two_adicity_and_radix16_bijection(self):
        # Verify exact 2-adicity of BN254 (v_2=28) and BLS12-381 (v_2=32)
        self.assertEqual((BN254_P - 1) % (1 << BN254_TWO_ADICITY), 0)
        self.assertNotEqual((BN254_P - 1) % (1 << (BN254_TWO_ADICITY + 1)), 0)
        self.assertEqual((BLS12_381_R - 1) % (1 << BLS12_381_TWO_ADICITY), 0)
        self.assertNotEqual((BLS12_381_R - 1) % (1 << (BLS12_381_TWO_ADICITY + 1)), 0)
        self.assertAlmostEqual(math.log2(BN254_P), 253.596691, places=5)
        self.assertAlmostEqual(math.log2(BLS12_381_R), 254.85709, places=4)

        for v in (-1234567890123456789, -1, 1, 42, (1 << 120) - 7):
            f = fp_mod(v)
            self.assertEqual(fp_to_signed(f), v)
            self.assertEqual((f * fp_inv(f)) % BN254_P, 1)

        # Exhaustive bijective radix-16 check across S=1, 2, 3 (4,368 codepoints)
        checked = 0
        for s in (1, 2, 3):
            lo, hi = -(1 << (4 * s - 1)), (1 << (4 * s - 1)) - 1
            for q in range(lo, hi + 1):
                digs = decompose_bijective_radix16(q, s)
                self.assertEqual(len(digs), s)
                self.assertTrue(-8 <= digs[0] <= 7)
                for d in digs[1:]:
                    self.assertTrue(0 <= d <= 15)
                self.assertEqual(reconstruct_bijective_radix16(digs), q)
                checked += 1
        self.assertEqual(checked, 16 + 256 + 4096)

    def test_largest_remainder_nonnegative_decay_kernel_edge_cases(self):
        # Edge case 1: F_m=10, lambda=1e-6, T=2040 (where naive rounding forced diagonal = -1015)
        k1 = build_nonnegative_decay_kernel(1, 2040, decay_bits=10, rates=[1e-6])
        row_last = k1[0][-1]
        self.assertGreaterEqual(min(row_last), 0)
        self.assertEqual(sum(row_last), 1024)
        self.assertEqual(sum(abs(v) for v in row_last), 1024)

        # Edge case 2: F_m=2, lambda=0.01, T=6 (where naive rounding forced diagonal = -1)
        k2 = build_nonnegative_decay_kernel(1, 6, decay_bits=2, rates=[0.01])
        for i, row in enumerate(k2[0]):
            self.assertGreaterEqual(min(row), 0)
            self.assertEqual(sum(row), 4)
            self.assertEqual(sum(row[i + 1:]), 0)

        # Edge case 3: Binary64 overshoot counterexample (lambda=0.5, i=1, F_m=54 -> sum(floors) = 2^54 + 1)
        k3 = build_nonnegative_decay_kernel(1, 2, decay_bits=54, rates=[0.5])
        row_b64 = k3[0][1]
        self.assertGreaterEqual(min(row_b64), 0)
        self.assertEqual(sum(row_b64), 1 << 54)

        # Edge case 4: Binary64 undershoot counterexample (lambda=2.0, i=1, F_m=54 -> R_1 = +3 > 2 entries)
        k4 = build_nonnegative_decay_kernel(1, 2, decay_bits=54, rates=[2.0])
        row_b64_u = k4[0][1]
        self.assertGreaterEqual(min(row_b64_u), 0)
        self.assertEqual(sum(row_b64_u), 1 << 54)

        # Edge case 5: Binary64 multi-step overshoot counterexample (lambda=2.76575, i=2, F_m=54 -> R_2 = -4 on 3 entries)
        k5 = build_nonnegative_decay_kernel(1, 3, decay_bits=54, rates=[2.76575])
        row_b64_m = k5[0][2]
        self.assertGreaterEqual(min(row_b64_m), 0)
        self.assertEqual(sum(row_b64_m), 1 << 54)
        # Also verify Setting B private_inputs + private_freivalds compilation & exact wire partitioning
        cfg_sb = UCMCOmegaV2Config(d_model=16, n_heads=2, d_ff=32, seq_len=4, num_layers=4)
        w_sb = init_ucmc_omega_v2_weights(cfg_sb, seed=99)
        x_sb = [[((t + j) % 7) * 10 for j in range(16)] for t in range(4)]
        c_sb, _ = compile_ucmc_omega_v2_r1cs(x_sb, w_sb, cfg_sb, weight_mode="private_freivalds", use_attn_freivalds=True, private_inputs=True)
        self.assertTrue(c_sb.verify()[0])
        self.assertGreater(len(c_sb.weight_wires), 0)
        self.assertEqual(len(c_sb.private_input_wires), 4 * 16)
        self.assertGreater(len(c_sb.phase2_wires), 0)

    def test_r1cs_gadgets_and_inductive_residual_bound(self):
        circ = R1CSCircuit("gadgets")
        for z in (-513, -17, -5, -2, -1, 0, 1, 2, 5, 17, 513):
            for sh in (1, 2, 5, 10):
                zw = circ.alloc_wire(z)
                qw = circ.enforce_right_shift_round(LinearCombination.from_wire(zw), sh, 16)
                self.assertEqual(fp_to_signed(circ.witness[qw]), exact_shift_round(z, sh))

        # Test fused bounded residual shift
        bw = circ.alloc_wire(1000)
        zw = circ.alloc_wire(102400)  # shift 10 -> +100 -> out = 1100
        ow = circ.enforce_residual_shift_bounded(bw, LinearCombination.from_wire(zw), 10, 16)
        self.assertEqual(fp_to_signed(circ.witness[ow]), 1100)

        for a, b in ((-100, 50), (50, -100), (7, 7), (-1, 0), (-32768, 32767)):
            aw = circ.alloc_wire(a)
            bw2 = circ.alloc_wire(b)
            ltw = circ.enforce_less_than(LinearCombination.from_wire(aw), LinearCombination.from_wire(bw2), 16)
            self.assertEqual(circ.witness[ltw], int(a < b))
            mxw = circ.enforce_max(LinearCombination.from_wire(aw), LinearCombination.from_wire(bw2), 16)
            self.assertEqual(fp_to_signed(circ.witness[mxw]), max(a, b))

        num_w = circ.alloc_wire(123456)
        den_w = circ.alloc_wire(97)
        div_w = circ.enforce_euclid_div(LinearCombination.from_wire(num_w), LinearCombination.from_wire(den_w), 16, 10)
        self.assertEqual(circ.witness[div_w], 123456 // 97)

        msq_w = circ.alloc_wire(1 << 18)
        isq_w = circ.enforce_inv_sqrt_q(LinearCombination.from_wire(msq_w), frac_bits=10, out_bits=16, rad_bits=44)
        self.assertEqual(circ.witness[isq_w], 2048)

        ok, fail_idx = circ.verify()
        self.assertTrue(ok, f"Gadget circuit failed at {fail_idx}")

        # Verify overflowing X^(1) fails inductive residual range enforcement
        bad_circ = R1CSCircuit("overflow_test")
        b_hi = bad_circ.alloc_wire(32000)
        z_ov = bad_circ.alloc_wire(2000 << 10)  # 32000 + 2000 = 34000 > 32767
        with self.assertRaises(ValueError):
            bad_circ.enforce_residual_shift_bounded(b_hi, LinearCombination.from_wire(z_ov), 10, 16)

    def test_full_2x2_ablation_zero_gap_and_exact_analytical_match(self):
        rng = random.Random(31415)
        # Complete 2x2 factorial ablation + private_freivalds + private_direct + SSM variant
        for mixer_mode, shift_mode, weight_mode, use_fr in [
            ("quad", "eager", "public", False),
            ("quad", "eager", "public", True),
            ("quad", "collapsed", "public", False),
            ("quad", "collapsed", "public", True),
            ("quad", "collapsed", "private_freivalds", True),
            ("quad", "collapsed", "private_direct", False),
            ("ssm", "eager", "public", False),
        ]:
            cfg = UCMCOmegaV2Config(
                d_model=8, n_heads=2, d_ff=16, seq_len=4, num_layers=4,
                frac_bits=10, act_bits=16, decay_bits=10, weight_slices=2,
                mixer_mode=mixer_mode, shift_mode=shift_mode,
            )
            w = init_ucmc_omega_v2_weights(cfg, seed=77)
            x_int = [[rng.randint(-200, 200) for _ in range(cfg.d_model)] for _ in range(cfg.seq_len)]

            y_nat, telem = native_ucmc_omega_v2_block(x_int, w, cfg)
            self.assertEqual(telem["fits_bn254_safe"], 1)
            self.assertEqual(telem["residual_in_act_range"], 1)

            circ, out_w = compile_ucmc_omega_v2_r1cs(
                x_int, w, cfg, weight_mode=weight_mode, use_attn_freivalds=use_fr
            )
            ok, fail_idx = circ.verify()
            self.assertTrue(ok, f"Failed mode {(mixer_mode, shift_mode, weight_mode, use_fr)} at {fail_idx}")

            # 0-bit native-vs-ZK equality
            for t in range(cfg.seq_len):
                for j in range(cfg.d_model):
                    self.assertEqual(fp_to_signed(circ.witness[out_w[t][j]]), y_nat[t][j])

            # 0-constraint discrepancy against closed-form analytical formula
            w_shifts = {
                "q": w.q_ew, "k": w.k_ew, "v": w.v_ew, "o": w.o_ew,
                "upa": w.up_a_ew, "upb": w.up_b_ew, "down": w.down_ew,
            }
            ana = exact_analytical_r1cs_counts(
                cfg, w_shifts=w_shifts, weight_mode=weight_mode, use_attn_freivalds=use_fr
            )
            self.assertEqual(
                ana["ucmc_omega_v2"]["total"],
                circ.num_constraints,
                f"Analytical mismatch for {(mixer_mode, shift_mode, weight_mode, use_fr)}",
            )

    def test_standard_transformer_baselines_and_poly_error_certs(self):
        certs = certify_baseline_poly_errors(n_grid=200001)
        self.assertTrue(certs["exp_poly4_strictly_positive"])
        self.assertGreater(certs["exp_poly4_min_val"], 0.002)
        self.assertLess(certs["exp_poly4_linf_err"], 0.017)
        self.assertAlmostEqual(certs["silu_poly4_min_val"], -0.312375, places=5)
        self.assertLess(certs["silu_poly4_linf_err"], 0.050)
        self.assertEqual(certs["exp_q10_nonpos_count"], 0)
        self.assertGreaterEqual(certs["exp_q10_runtime_min_raw"], 2)
        self.assertLess(certs["exp_q10_runtime_linf_err"], 0.018)

        cfg = UCMCOmegaV2Config(
            d_model=16, n_heads=2, d_ff=32, seq_len=6, num_layers=4,
            frac_bits=10, act_bits=16, decay_bits=10, weight_slices=2,
            mixer_mode="quad", shift_mode="collapsed",
        )
        rng = random.Random(99)
        w = init_ucmc_omega_v2_weights(cfg, seed=99)
        x_int = [[rng.randint(-300, 300) for _ in range(cfg.d_model)] for _ in range(cfg.seq_len)]
        w_shifts = {
            "q": w.q_ew, "k": w.k_ew, "v": w.v_ew, "o": w.o_ew,
            "upa": w.up_a_ew, "upb": w.up_b_ew, "down": w.down_ew,
        }
        y_std_nat = native_fixed_point_transformer_block(x_int, w, cfg)
        for use_fr in (False, True):
            t_circ, t_out = compile_standard_transformer_r1cs(
                x_int, w, cfg, weight_mode="public", use_attn_freivalds=use_fr
            )
            ok, idx = t_circ.verify()
            self.assertTrue(ok, f"StdTransformer failed at {idx}")
            ana = exact_analytical_r1cs_counts(cfg, w_shifts=w_shifts, weight_mode="public", use_attn_freivalds=use_fr)
            self.assertEqual(ana["std_transformer_r1cs"]["total"], t_circ.num_constraints)
            # Confirm bit-exact match between native_fixed_point_transformer_block and R1CS witness!
            for t in range(cfg.seq_len):
                for j in range(cfg.d_model):
                    self.assertEqual(fp_to_signed(t_circ.witness[t_out[t][j]]), y_std_nat[t][j])

        y_fp64 = reference_fp64_transformer_block(x_int, w, cfg)
        inv_f = 2.0 ** (-cfg.frac_bits)
        max_std_err = max(
            abs(fp_to_signed(t_circ.witness[t_out[t][j]]) * inv_f - y_fp64[t][j])
            for t in range(cfg.seq_len) for j in range(cfg.d_model)
        )
        self.assertGreater(max_std_err, 0.0)

        u_plk, y_u_plk = compile_ucmc_omega_v2_plonkish(x_int, w, cfg)
        y_u_nat, _ = native_ucmc_omega_v2_block(x_int, w, cfg)
        self.assertTrue(u_plk.verify()[0])
        self.assertEqual(y_u_plk, y_u_nat)

        t_plk, _ = compile_standard_transformer_plonkish(x_int, w, cfg, lut_bits=12)
        self.assertTrue(t_plk.verify()[0])
        self.assertLess(u_plk.total_table_rows * 25, t_plk.total_table_rows)

    def test_batch_check_mutations_causality_ckks_and_multiseed_stability(self):
        cfg = UCMCOmegaV2Config(
            d_model=16, n_heads=2, d_ff=32, seq_len=8, num_layers=4,
            frac_bits=10, act_bits=16, decay_bits=10, weight_slices=2,
            mixer_mode="quad", shift_mode="collapsed",
        )
        rng = random.Random(55)
        w = init_ucmc_omega_v2_weights(cfg, seed=55)
        x_int = [[rng.randint(-256, 256) for _ in range(cfg.d_model)] for _ in range(cfg.seq_len)]

        u_circ, u_out = compile_ucmc_omega_v2_r1cs(x_int, w, cfg, weight_mode="private_freivalds", use_attn_freivalds=True)
        # Confirm witness-committed Freivalds commitments were generated
        self.assertGreater(len(u_circ.freivalds_commitments), 0)
        tr = run_witness_commit_and_verify(u_circ)
        self.assertEqual(tr.transcript_bytes, 192)
        self.assertGreater(tr.commit_and_batch_ms, 0.0)

        # Executable BN254 Spartan Outer-Sumcheck prover & O(log m) verifier
        sp = run_spartan_outer_sumcheck(u_circ, verify_oracle_claims=True)
        self.assertTrue(sp.verified)
        self.assertEqual(sp.proof_bytes, 32 + sp.num_vars_mu * 128 + 96)
        self.assertLess(sp.verifier_ms, 5.0)
        # Verify Spartan outer sumcheck rejects a tampered witness!
        orig_val = u_circ.witness[u_out[0][0]]
        u_circ.witness[u_out[0][0]] = (orig_val + 1) % BN254_P
        sp_bad = run_spartan_outer_sumcheck(u_circ, verify_oracle_claims=False)
        u_circ.witness[u_out[0][0]] = orig_val
        self.assertFalse(sp_bad.verified)

        mut = run_witness_mutation_audit(u_circ, u_out)
        self.assertTrue(mut["all_mutations_rejected"])
        self.assertEqual(mut["mutations_rejected"], 5)

        caus = verify_zk_causal_prefix_invariance(cfg, seed=19)
        self.assertTrue(caus["strictly_causal"])

        ckks = analyze_ckks_rescaling_depth(num_layers=12, levels_per_bootstrap=16)
        self.assertEqual(ckks["ucmc_omega_v2_ckks_analytical"]["ct_ct_depth_per_block"], 3)
        self.assertEqual(ckks["ucmc_omega_v2_ckks_analytical"]["total_levels_per_block"], 8)
        self.assertFalse(ckks["ucmc_omega_v2_ckks_analytical"]["exact_bfv_bgv_rounded_shift_supported"])
        bfv = verify_bfv_shift_degree_obstruction(shift_bits=22)
        self.assertEqual(bfv["f_at_127"], 127)
        self.assertEqual(bfv["f_at_128"], 129)
        self.assertEqual(bfv["delta9_at_x0"], 1)
        self.assertTrue(bfv["exceeds_degree_8"])

        # Corrected Proposition 1: test BOTH edge cases (D=3 head scaling & L=16 rounding drift)
        p_d3 = verify_rounded_operator_norm_recurrence(r0=1.0, beta=1.0, num_layers=1, head_dim=3)
        self.assertEqual(p_d3["head_factor_D_2msD"], 3.0)
        self.assertGreater(p_d3["trace"][0]["r1"], 2.5)  # Exceeds exact 2.5 by half-ULP 2^-11

        p_l16_edge = verify_rounded_operator_norm_recurrence(
            r0=32752.0 / 1024.0, beta=65.0 / 4096.0, num_layers=16, head_dim=1, frac_bits=10, act_bits=16
        )
        # With rounding error +2^-11 per residual update included, the recurrence flags the overflow!
        self.assertFalse(p_l16_edge["guaranteed_no_overflow"])

        p_l16_safe = verify_rounded_operator_norm_recurrence(
            r0=32700.0 / 1024.0, beta=65.0 / 4096.0, num_layers=16, head_dim=1, frac_bits=10, act_bits=16
        )
        self.assertTrue(p_l16_safe["guaranteed_no_overflow"])

        # Multi-seed empirical stability check
        stab = stress_test_multiseed_stability(
            num_layers=8, d_model=16, n_heads=2, d_ff=32, seq_len=4,
            n_trials=20, std_scale=0.70, use_conformal_gain=True,
        )
        self.assertEqual(stab["int16_overflow_count"], 0)
        self.assertEqual(len(stab["representative_max_coord_trace"]), 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
