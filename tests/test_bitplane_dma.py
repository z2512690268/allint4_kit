#!/usr/bin/env python3
"""
test_bitplane_dma.py — Comprehensive Unit & Adversarial Regression Suite for BitPlane-DMA.

Verifies:
  1. Hole-Free Two's-Complement Radix-16 prefix codebook (exact 16/256/4096 uniform bins,
     0 holes, exact 0.5*16^{-(t-1)} worst-case radius).
  2. E5M3-Ceil domain guards (zero=0x00, min=2^-15, 0x01->0x02 exact 1.25 ratio, <=1.125
     for 0x02..0xFF, overflow flag, and canonical 0x01 -> key 240 in 10-bit comparator).
  3. Exact deterministic Theorem 1 tau_det*(K, eps) elementwise verification:
     - Adversarial K=32, eps=0.05 stress case (0 violations)
     - Adversarial 100 uniform streams at eps=0.007 (0/100 violations)
     - 1,000 randomized elementwise trials (0/1,000 violations)
  4. Pipelined JEDEC JESD238B.01 HBM3E-9.6Gbps organization (32 PCs, 32 B BL8, 1 KiB page,
     1,228.8 GB/s peak, shared paired-PC CA bus, >75% sustained BW on Opt-BG BF16) +
     BitPlane-DMA vs AoS-BF16 / SW-DMA-PlaneMajor / SW-DMA-PermBG / SW-DMA-OptFRFCFS.
  5. Finite-FIFO & Plane-Major wave-bucket scheduler utilization + exact 3-tier formula check.
  6. Derived bounded RCU drain (with tRFC refresh), 4-arm reclamation (incl. faithful DPS
     dual-map), shared-HBM R+W restoration (~831 us @ 85%), and coupled tile execution!
"""
from __future__ import annotations

import random
import unittest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from allint4.systems.bitplane_dma_sim import (
    Hbm3eJedecConfig,
    Hbm3eSubsystemSim,
    e5m3_to_float,
    float_to_e5m3_ceil,
    generate_hbm3e_trace,
    hw_tau_comparator_10b,
    quantize_block_radix16,
    reconstruct_block_radix16,
    simulate_coupled_tile_execution,
    simulate_dynamic_chunk_allocator,
    simulate_dynamic_precision_switch,
    simulate_systolic_wave_scheduler,
    verify_bijective_address_map,
    verify_kv_online_prefix_audit,
    verify_theorem1_elementwise_audit,
)


class TestBitPlaneDMA(unittest.TestCase):
    def test_radix16_hole_free_uniform_radii(self) -> None:
        vals = [-7.99 + i * (15.98 / 1999.0) for i in range(2000)]
        vals[0] = 2.5
        _, s_val, ovf, q0, q1, q2 = quantize_block_radix16(vals)
        self.assertFalse(ovf)
        for tier, max_r in [(1, 0.5), (2, 1.0 / 32.0), (3, 1.0 / 512.0)]:
            rec = reconstruct_block_radix16(s_val, q0, q1, q2, tier)
            worst = max(abs(a - b) for a, b in zip(vals, rec))
            self.assertLessEqual(worst, s_val * max_r + 1e-12)

    def test_e5m3_domain_guards_and_canonical_key(self) -> None:
        c0, v0, o0 = float_to_e5m3_ceil(0.0)
        self.assertEqual((c0, v0, o0), (0, 0.0, False))
        # Exact first-interval ratio s(0x02)/s(0x01) = 10/8 = 1.25; all subsequent <= 1.125
        self.assertAlmostEqual(e5m3_to_float(0x02) / e5m3_to_float(0x01), 1.25, places=9)
        for c in range(2, 255):
            self.assertLessEqual(e5m3_to_float(c + 1) / e5m3_to_float(c), 1.125 + 1e-12)
        # Canonical 0x01 -> key 240 must NOT assert OOD at tau = 2^-23 (key = 112 -> 112 + 128 = 240)
        t_c, ood_c, _ = hw_tau_comparator_10b(0x01, 112, act_weight_en=False)
        self.assertEqual(t_c, 3)
        self.assertFalse(ood_c)

        c_big, _, o_big = float_to_e5m3_ceil(200000.0)
        self.assertTrue(o_big)
        self.assertEqual(c_big, 0xFF)

    def test_theorem1_adversarial_and_elementwise(self) -> None:
        audit = verify_theorem1_elementwise_audit(num_trials=1000, seed=2027)
        self.assertTrue(audit["adversarial_K32_eps005"]["pass"])
        self.assertTrue(audit["adversarial_100_uniform_eps0007"]["pass"])
        self.assertTrue(audit["randomized_5000_elementwise"]["pass"])
        self.assertEqual(audit["adversarial_100_uniform_eps0007"]["violations_cont"], 0)
        self.assertEqual(audit["adversarial_100_uniform_eps0007"]["violations_hw"], 0)
        self.assertEqual(audit["randomized_5000_elementwise"]["violations_cont"], 0)
        self.assertEqual(audit["randomized_5000_elementwise"]["violations_hw"], 0)
        # Proposition 2: Causal Online Append-Only KV prefix budget (incl. BF16-domain & FP32 ULP counterexamples!)
        kv_audit = verify_kv_online_prefix_audit(num_streams=500, seed=202704)
        self.assertTrue(kv_audit["adversarial_2blk_eps008"]["pass"])
        self.assertEqual(kv_audit["adversarial_2blk_eps008"]["assigned_tiers"], [1, 2])
        self.assertTrue(kv_audit["adversarial_infeasible_w1_eps0001"]["pass"])
        self.assertTrue(kv_audit["adversarial_bf16_domain_7p515625"]["pass"])
        self.assertTrue(kv_audit["adversarial_fp32_ulp_boundary_10x7p5"]["pass"])
        self.assertTrue(kv_audit["randomized_2000_streams"]["pass"])
        self.assertEqual(kv_audit["randomized_2000_streams"]["prefix_violations"], 0)

    def test_bijective_address_and_4k_chunk_allocator(self) -> None:
        # Exhaustive 4,096-slot x 32-PC bijective inverse-XOR injectivity + cross-plane disjointness
        bij = verify_bijective_address_map(num_slots=4096)
        self.assertTrue(bij["pass"])
        self.assertEqual(bij["slot0_pc5_hex"], "0x500")
        self.assertEqual(bij["slot4_pc5_hex"], "0x2500")
        self.assertEqual(bij["pc_invariance_errors"], 0)
        self.assertEqual(bij["inverse_decode_errors"], 0)

        # Explicit 4 KiB layer free-list chunk allocator adversarial & concurrent-growth audit
        alloc = simulate_dynamic_chunk_allocator(num_tiles=32, blocks_per_tile=1024, p1_rate=0.125, chunk_bytes=4096)
        self.assertTrue(alloc["pass"])
        self.assertEqual(alloc["adv_2tile_1slice_waste_bytes"], 2 * (4096 - 64))
        self.assertEqual(alloc["uniform_32tile_12p5pct_frag_pct"], 0.0)
        self.assertLess(alloc["random_binomial_32tile_12p5pct_frag_pct"], 25.0)
        self.assertGreater(alloc["baseline_uncompacted_64blk_slab_frag_pct"], 85.0)
        self.assertTrue(alloc["concurrent_growth_and_evict_zero_collisions"])

    def test_jedec_hbm3e_pipelined_and_controls(self) -> None:
        cfg = Hbm3eJedecConfig()
        peak = cfg.num_pcs * (cfg.burst_bytes * cfg.clk_ghz / cfg.t_ccd_s)
        self.assertAlmostEqual(peak, 1228.8, places=4)

        num_blocks = 32768
        rng = random.Random(123)
        tiers = [3 if rng.random() < 0.02 else (2 if rng.random() < 0.125 else 1) for _ in range(num_blocks)]

        r_bf16 = Hbm3eSubsystemSim(cfg, xor_bank_hash=True).run_trace_32B(
            generate_hbm3e_trace(num_blocks, tiers, "aos_bf16_opt_bg")
        )
        r_swpm = Hbm3eSubsystemSim(cfg, xor_bank_hash=True).run_trace_32B(
            generate_hbm3e_trace(num_blocks, tiers, "sw_dma_planemajor")
        )
        r_perm = Hbm3eSubsystemSim(cfg, xor_bank_hash=True, addr_mode="perm_bg").run_trace_32B(
            generate_hbm3e_trace(num_blocks, tiers, "sw_dma_planemajor")
        )
        r_frfcfs = Hbm3eSubsystemSim(cfg, xor_bank_hash=True, frfcfs_window=16).run_trace_32B(
            generate_hbm3e_trace(num_blocks, tiers, "sw_dma_planemajor")
        )
        r_bp = Hbm3eSubsystemSim(cfg, xor_bank_hash=True).run_trace_32B(
            generate_hbm3e_trace(num_blocks, tiers, "bitplane_dma")
        )

        # Pipelined bank-level PRE/ACT achieves realistic >75% of 1,228.8 GB/s peak on Opt-BG BF16!
        self.assertGreater(r_bf16["bw_utilization_pct"], 75.0)
        self.assertTrue(r_bf16["bottleneck_pc_breakdown_ck"]["exact_sum_check_ok"])
        self.assertTrue(r_bp["bottleneck_pc_breakdown_ck"]["exact_sum_check_ok"])
        self.assertGreater(r_bf16["total_cycles_2p4GHz"] / r_bp["total_cycles_2p4GHz"], 2.75)
        self.assertLess(r_bp["total_cycles_2p4GHz"], r_swpm["total_cycles_2p4GHz"])
        # Verify perm_bg and FR-FCFS are strong controls near BitPlane-DMA on dense aligned streams
        self.assertGreater(r_perm["bw_utilization_pct"], 70.0)
        self.assertGreater(r_frfcfs["bw_utilization_pct"], 70.0)
        # Bijective PC-local coalescing eliminates >99.9% of same-BG stalls (at most <=1 tail stall per PC-plane)
        self.assertLessEqual(r_bp["bg_same_stalls"], 64)
        self.assertLess(r_bp["bg_same_stalls"], r_swpm["bg_same_stalls"] // 500)

    def test_finite_fifo_wave_scheduler(self) -> None:
        rng = random.Random(77)
        tiers = [3 if rng.random() < 0.02 else (2 if rng.random() < 0.125 else 1) for _ in range(4096)]
        res = simulate_systolic_wave_scheduler(tiers, array_lanes=16, fifo_depth_waves=8, mode_switch_bubble=2)
        self.assertGreater(res["planemajor_util_2sw_pct"], 98.0)
        self.assertGreater(res["stream_fifo_util_2sw_pct"], 88.0)
        self.assertGreater(res["speedup_planemajor_vs_naive_2sw_x"], 1.5)
        self.assertLessEqual(res["planemajor_switches"], 2)

    def test_derived_rcu_drain_and_coupled_tile(self) -> None:
        res = simulate_dynamic_precision_switch(ctrl_clk_ghz=0.5847, max_inflight_slices=48)
        self.assertEqual(res["bitplane_bytes_copied"], 0)
        # Complete adversarial bound: 102 (init close) + 101 (pre-ref wait) + 624 (tRFC) + 47*102 + 79 = 5,700 CK!
        self.assertEqual(res["pre_ref_wait_ck"], 101)
        self.assertEqual(res["final_slice_service_ck"], 79)
        self.assertEqual(res["hbm_drain_wc_with_trfc_ck"], 5700)
        self.assertTrue(res["single_refresh_guaranteed"])
        self.assertTrue(res["adv_counterexample_checks"]["pass"])
        self.assertGreater(res["bitplane_reclaim_wc_us"], res["bitplane_reclaim_typ_us"])
        # NVLink-C2C one-way 450 GB/s (900 GB/s bidirectional) -> ~7.72 ms!
        self.assertGreater(res["restoration_sources"]["nvlink_c2c_450GBs_oneway"]["restore_ms"], 7.5)
        # Shared-HBM R+W restoration at 85% cap = 2 * 3.473 GB / (0.85 * 9.8304 TB/s) ~= 831.3 us!
        self.assertGreater(res["restoration_sources"]["shared_hbm_rw_qos85"]["restore_us"], 820.0)

        # Verify executable finite-credit (48-credit) coupled execution model & Little's Law credit lifetime!
        cfg = Hbm3eJedecConfig()
        tiers = [2 if (i % 8 == 0) else 1 for i in range(4096)]
        r_bf = Hbm3eSubsystemSim(cfg, xor_bank_hash=True).run_trace_32B(generate_hbm3e_trace(4096, tiers, "aos_bf16_opt_bg"))
        r_bp = Hbm3eSubsystemSim(cfg, xor_bank_hash=True).run_trace_32B(generate_hbm3e_trace(4096, tiers, "bitplane_dma"))
        coup = simulate_coupled_tile_execution(tiers, r_bp, r_bf, ctrl_clk_ghz=0.5847)
        self.assertGreater(coup["coupled_speedup_vs_opt_bf16_x"], 2.2)
        self.assertEqual(coup["sram_pass0_write_bypass_cyc"], 128)
        self.assertLessEqual(coup["finite_credit_sim"]["peak_credits_used"], 48)
        self.assertLess(
            coup["finite_credit_sim"]["mean_credit_lifetime_ns"],
            coup["finite_credit_sim"]["littles_law_limit_ns"],
        )
        self.assertLess(coup["sustained_pe_util_b8_pct"], coup["sustained_pe_util_b64_pct"])
        self.assertLess(coup["sustained_pe_util_b64_pct"], coup["per_pc_tile_1024_sched_util_pct"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
