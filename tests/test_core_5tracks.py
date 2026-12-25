"""Unit tests for core stdlib modules (HPC Super-FP64 IR, RTL INT4 Datapath, Q32 Deterministic)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("allint4/hpc", "allint4/core", "hardware/rtl_int4_datapath"):
    sys.path.insert(0, str(ROOT / _sub))
sys.path.insert(0, str(ROOT))

import q32_deterministic
import super_fp64_ir
import testbench_fraction_diff


class TestCoreTracks(unittest.TestCase):
    def test_01_super_fp64_ir(self):
        res = super_fp64_ir.self_test()
        self.assertEqual(res["status"], "PASS")
        self.assertLess(res["gemm_s14_rel_err"], 1e-15)
        self.assertEqual(res["ir_solve"]["converged"], 1.0)
        self.assertLess(res["two_band_lo_rel_err"], 1e-14)
        a_near = [1.3095804716391325e308, 7.429556717765948e307]
        b_near = [1.2790517222317004, 0.1651134541014286]
        self.assertEqual(super_fp64_ir.positional_int4_gemm([a_near], [b_near]), [[1.7976931348623157e308]])
        self.assertEqual(super_fp64_ir.positional_int4_gemm([[2.0 ** 1000]], [[2.0 ** 1000]]), [[float("inf")]])

    def test_02_rtl_int4_datapath(self):
        res = testbench_fraction_diff.self_test()
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["rtl_files"]["verilog_modules_verified"], 4)
        self.assertEqual(res["defcorr_65536_errs"], 0)
        self.assertEqual(res["composable_pe_2000_errs"], 0)
        self.assertEqual(res["q32_sh7_fraction_diff"]["mismatches"], 0)

    def test_03_q32_deterministic(self):
        res = q32_deterministic.self_test()
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["radix16_codes"]["errors"], 0)
        self.assertEqual(res["zero_drift_audit"]["batch_ieee754_bit_diffs"], 0.0)
        self.assertEqual(res["zero_drift_audit"]["cache_ieee754_bit_diffs"], 0.0)


if __name__ == "__main__":
    unittest.main()
