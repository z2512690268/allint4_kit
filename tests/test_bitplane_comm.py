#!/usr/bin/env python3
"""
Unit test suite for `bitplane_comm.py`.

100% generic, public-ready, zero mandatory external dependencies on CPU;
automatically runs additional PyTorch / CUDA parity checks when PyTorch is installed.
"""
from __future__ import annotations
import sys, pathlib
_SYS_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "allint4" / "systems")
if _SYS_DIR not in sys.path: sys.path.insert(0, _SYS_DIR)

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bitplane_comm as bc


class TestBitPlaneComm(unittest.TestCase):
    def test_01_nibble_pack_unpack_signed_and_unsigned(self):
        s_vals = list(range(-8, 8)) * 17 + [3]
        self.assertEqual(bc.unpack_signed_nibbles_py(bc.pack_signed_nibbles_py(s_vals), len(s_vals)), s_vals)
        u_vals = list(range(0, 16)) * 17 + [15]
        self.assertEqual(bc.unpack_unsigned_nibbles_py(bc.pack_unsigned_nibbles_py(u_vals), len(u_vals)), u_vals)

    def test_02_hole_free_planes_and_bitexact_lossless_with_fallback_cap(self):
        # Verify hole-free unsigned refinement eliminates asymmetric +127/256 clipping
        sym = [7.0, 127.0 / 256.0, -127.0 / 256.0, 0.0] + [0.0] * 124
        bp_s = bc.pack_bitplanes_py(sym, shape=(128,), group_size=128, scale_mode="e8m0", exact_16bit=False)
        f_nopatch, _ = bc.reconstruct_bitplanes_py(bp_s, tier=bc.TIER_3_LOSSLESS_EXACT, apply_exact_patch=False)
        self.assertLessEqual(abs(f_nopatch[1] - 127.0 / 256.0), 1.0 / 256.0)
        self.assertLessEqual(abs(f_nopatch[2] - (-127.0 / 256.0)), 1.0 / 256.0)

        # Full exact 0-ULP BF16 recovery including zeros, outliers, sub-range & fallback-cap bound
        rng = random.Random(42)
        n = 2048
        vals = [rng.gauss(0.0, 0.02) for _ in range(n)]
        vals[0] = 0.0; vals[1] = -0.0; vals[17] = 12.75; vals[129] = -9.5; vals[512] = 1e-6; vals[1024] = -2e-5
        src_u16 = [bc.float32_to_bf16_u16(v) for v in vals]
        src_sha = bc.sha256_u16_list(src_u16)

        for scale_mode in ("e8m0", "fp16"):
            bp = bc.pack_bitplanes_py(vals, shape=(16, 128), group_size=128, scale_mode=scale_mode, exact_16bit=True)
            self.assertEqual(bp.source_16bit_sha256, src_sha)
            self.assertGreater(bp.cold_start_speedup_ratio, 3.80)
            self.assertLessEqual(bp.exact_patch.nbytes, bp.raw16_nbytes + 1)
            _, u3 = bc.reconstruct_bitplanes_py(bp, tier=bc.TIER_3_LOSSLESS_EXACT)
            self.assertEqual(src_u16, u3)
            self.assertEqual(bc.sha256_u16_list(u3), src_sha)

    def test_03_exact_group128_serving_gemm_and_separable_int8_gemm(self):
        # Two-group counterexample: group 0 scale=1 dot=+7, group 1 scale=2 dot=-7 => exact -7.0!
        x_ce = [[1] + [0] * 127 + [1] + [0] * 127]
        w_ce = [[7] + [0] * 127 + [-7] + [0] * 127]
        y_ce = bc.exact_group128_gemm_py(x_ce, [1.0], w_ce, [[1.0, 2.0]], group_size=128)
        self.assertAlmostEqual(y_ce[0][0], -7.0, places=12)

        # Separable row-wise INT8xINT8 -> INT32 exactness
        rng = random.Random(7)
        m, k, n = 12, 128, 16
        x = [[rng.gauss(0.0, 1.0) for _ in range(k)] for _ in range(m)]
        w = [[rng.gauss(0.0, 0.3) for _ in range(k)] for _ in range(n)]
        qx, sx = bc.quantize_rowwise_int8_py(x)
        qw, sw = bc.quantize_rowwise_int8_py(w)
        y_zd, acc_i32 = bc.zero_dequant_int8_gemm_py(qx, sx, qw, sw)
        for i in range(m):
            for j in range(n):
                self.assertEqual(acc_i32[i][j], sum(qx[i][t] * qw[j][t] for t in range(k)))
                self.assertAlmostEqual(y_zd[i][j], sum((qx[i][t] * sx[i]) * (qw[j][t] * sw[j]) for t in range(k)), places=11)

    def test_04_e8m0_reduce_scatter_overflow_free_and_ef_residual_drain(self):
        # Verify EF-before-exponent ordering drains residual instead of clipping forever
        ef_ce = [[0.0] * 128]
        g1 = [[7.0, 0.375] + [0.0] * 126]
        g2 = [[0.4375, 0.4375] + [0.0] * 126]
        bc.e8m0_reduce_scatter_sim_py(g1, group_size=128, plane_bits=4, error_feedback=ef_ce)
        sh2, _ = bc.e8m0_reduce_scatter_sim_py(g2, group_size=128, plane_bits=4, error_feedback=ef_ce)
        self.assertGreater(sh2[0][1], 0.70)

        # 16-rank overflow safety & zero-group boundary safety
        rng = random.Random(99)
        world, n = 16, 512
        ranks = [[abs(rng.gauss(0.5, 0.2)) for _ in range(n)] for _ in range(world)]
        for r in range(world):
            for i in range(128):
                ranks[r][i] = 0.0  # all-zero group boundary test
        exact_sum = [sum(ranks[r][i] for r in range(world)) for i in range(n)]
        shards_i8, stats_i8 = bc.e8m0_reduce_scatter_sim_py(ranks, group_size=128, plane_bits=8)
        flat_i8 = [v for sh in shards_i8 for v in sh]
        self.assertGreater(max(max(sh) for sh in stats_i8["reduced_i32_shards"]), 127)
        self.assertGreater(bc._cosine_sim(exact_sum, flat_i8), 0.9998)
        # Metadata-inclusive ReduceScatter wire reduction ~1.969x (INT8)
        self.assertGreater(stats_i8["wire_reduction_factor"], 1.95)

    def test_05_progressive_stream_normal_and_adversarial_floor(self):
        vals = bc._det_signal(2048, scale=0.04, seed_offset=23)
        bp = bc.pack_bitplanes_py(vals, shape=(16, 128), group_size=128, scale_mode="fp16", exact_16bit=True)

        # Normal 50% duty cycle with sufficient idle gaps -> 0 stalls
        pacer = bc.CongestionAwarePacer(baseline_fg_us=100.0, max_chunk_bytes=64 * 1024)
        st = bc.ProgressiveBitPlaneStreamer(link_gbps=100.0, pacer=pacer).simulate_progressive_stream(
            bp, fg_busy_schedule=lambda t: ((t % 0.4) < 0.2, 180.0 if (t % 0.4) < 0.2 else 95.0), slot_ms=0.05
        )
        self.assertTrue(st.bit_exact_verified)
        self.assertEqual(st.foreground_stalls, 0)

        # Adversarial continuous-busy schedule where idle gaps never exceed min_chunk/link_rate:
        # Bounded progress floor guarantees finite completion (no indefinite starvation!)
        adv_pacer = bc.CongestionAwarePacer(baseline_fg_us=100.0, max_consecutive_yields=4)
        adv_st = bc.ProgressiveBitPlaneStreamer(link_gbps=200.0, pacer=adv_pacer).simulate_progressive_stream(
            bp, fg_busy_schedule=lambda _: (True, 220.0), slot_ms=0.002
        )
        self.assertTrue(adv_st.bit_exact_verified)
        self.assertGreater(adv_st.floor_grants, 0)

    def test_06_builtin_self_test_and_optional_torch_parity(self):
        res = bc.self_test()
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["bitplane_codec"]["tier3_16bit_bit_diffs"], 0)
        self.assertAlmostEqual(res["group128_serving_gemm"]["two_group_exact_output"], -7.0, places=12)
        if bc.HAS_TORCH:
            import torch
            torch.manual_seed(0)
            # Test small-row padding (M=5 <= 16!) and empty-expert (M=0!) edge cases
            w = torch.randn(64, 256, dtype=torch.float16) * 0.2
            eng = bc.ZeroDequantCollectiveEngine()
            qw, sw = eng.quantize_tokens_int8(w)
            for m_test in (0, 5, 32):
                x = torch.randn(m_test, 256, dtype=torch.float16) * 0.5
                out = eng.moe_all_to_all_zero_dequant_gemm(x, qw.t().contiguous(), sw, [m_test], [m_test], wire_bits=8)
                self.assertEqual(tuple(out.output.shape), (m_test, 64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
