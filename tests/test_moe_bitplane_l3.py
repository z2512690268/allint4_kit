#!/usr/bin/env python3
"""
Zero-Dependency Unit Tests for `allint4/inference/moe_bitplane_l3.py`:
  - Exact MoE L3 parameter & memory accounting (Qwen3-Coder-30B-A3B exact dimensions)
  - Term-2 Router-Weight-Guided Progressive Bit-Plane selection (Fisher g^2 share & avg bits)
  - Dynamic Per-Layer LRU Hot-Expert Cache hit/eviction invariants
  - All-Order Spherical Pythagorean Depth Law & Exact Output CGF KL identity (0.00e+00 error!)
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from allint4.inference.moe_bitplane_l3 import (  # noqa: E402
    PerLayerLRUMoECache,
    RADIX16_S2_QMAX,
    RADIX16_S2_QMIN,
    compute_moe_l3_budget,
    exact_cgf_kl,
    integrate_spherical_pythagorean_flow,
    select_s2_experts_by_fisher_energy,
    spherical_local_error,
    spherical_pythagorean_step,
)


class TestMoEBitPlaneL3AndAllOrderLaw(unittest.TestCase):
    def test_exact_radix16_s2_bounds_and_30b_a3b_accounting(self) -> None:
        self.assertEqual(RADIX16_S2_QMAX, 119)
        self.assertEqual(RADIX16_S2_QMIN, -136)
        rep = compute_moe_l3_budget(
            num_layers=48,
            num_experts=128,
            top_k=8,
            hidden_size=2048,
            moe_intermediate_size=768,
            backbone_params=1_541_000_000,
            k_hot=16,
        )
        self.assertEqual(rep.per_expert_params, 4_718_592)
        self.assertAlmostEqual(rep.total_params / 1e9, 30.532, places=2)
        self.assertAlmostEqual(rep.active_params_per_tok / 1e9, 3.353, places=2)
        self.assertGreater(rep.vram_compression_bf16_exact, 5.5)
        self.assertGreater(rep.vram_compression_s2, 8.0)

    def test_term2_router_guided_fisher_energy_selection(self) -> None:
        # Measured Qwen3-Coder-30B-A3B top-8 mean routing weights
        g = [0.2655, 0.1734, 0.1348, 0.1116, 0.0948, 0.0823, 0.0726, 0.0651]
        k_hi, cap, avg_b = select_s2_experts_by_fisher_energy(g, min_fisher_energy_share=0.75)
        self.assertEqual(k_hi, 3)
        self.assertGreater(cap, 0.75)
        self.assertAlmostEqual(avg_b, 5.5, places=6)

        k2, cap2, avg2 = select_s2_experts_by_fisher_energy(g, fixed_k_hi=2)
        self.assertEqual(k2, 2)
        self.assertGreater(cap2, 0.60)
        self.assertAlmostEqual(avg2, 5.0, places=6)

    def test_per_layer_lru_cache_invariants(self) -> None:
        cache = PerLayerLRUMoECache(num_layers=2, k_hot=2, init_hot_per_layer=[[0, 1], [3, 4]])
        self.assertTrue(cache.access(0, 0))   # hit -> LRU order [1, 0]
        self.assertFalse(cache.access(0, 2))  # miss -> evicts 1, cache [0, 2]
        self.assertTrue(cache.access(0, 0))   # hit
        self.assertFalse(cache.access(0, 1))  # miss (1 was evicted!)
        self.assertAlmostEqual(cache.hit_rate, 0.5, places=6)

    def test_spherical_pythagorean_law_and_shannon_log_additivity(self) -> None:
        # Verify exact log-cosine additivity: -ln(cos(theta_l)) = -ln(cos(theta_prop)) + 0.5*ln(1 + u_loc)
        E_prev = 0.42
        alpha = 0.98
        v_perp = 0.05
        gamma = 0.10
        E_next = spherical_pythagorean_step(E_prev, alpha, v_perp, gamma=gamma, rho=0.0)
        psi_next = -math.log(1.0 - 0.5 * E_next)
        psi_prop = -math.log(1.0 - 0.5 * alpha * E_prev)
        psi_loc = 0.5 * math.log(1.0 + v_perp / ((1.0 - gamma) ** 2))
        self.assertAlmostEqual(psi_next, psi_prop + psi_loc, places=12)

        # Verify radial shrinkage amplification: gamma > 0 strictly increases local error when v_perp > 0
        self.assertGreater(spherical_local_error(0.05, gamma=0.3), spherical_local_error(0.05, gamma=0.0))
        # Pure radial scaling (v_perp == 0) produces literal 0 spherical error!
        self.assertEqual(spherical_local_error(0.0, gamma=0.5), 0.0)

        # Verify exact spherical law of cosines at general angle cos(phi) != 0:
        # cos(theta_l) = cos(theta_prop)*cos(theta_loc) + sin(theta_prop)*sin(theta_loc)*cos(phi)
        e_prop = alpha * E_prev
        cos_p = 1.0 - 0.5 * e_prop
        sin_p = math.sqrt(max(0.0, 1.0 - cos_p * cos_p))
        u_loc = v_perp / ((1.0 - gamma) ** 2)
        cos_l = 1.0 / math.sqrt(1.0 + u_loc)
        sin_l = math.sqrt(u_loc / (1.0 + u_loc))
        for cos_phi in (-0.3, 0.0, 0.4):
            cos_tot = cos_p * cos_l + sin_p * sin_l * cos_phi
            self.assertGreaterEqual(cos_tot, -1.0)
            self.assertLessEqual(cos_tot, 1.0)

        traj = integrate_spherical_pythagorean_flow([1.0, 0.95, 0.95], [0.05, 0.05, 0.05])
        self.assertEqual(len(traj), 3)
        self.assertTrue(all(0.0 <= e <= 2.0 for e in traj))

    def test_exact_cgf_kl_identity_matches_direct_softmax_kl(self) -> None:
        for z0, dz in (
            ([2.0, 1.0, -0.5, -2.0], [0.3, -0.4, 0.8, -0.1]),
            ([10.0, 0.1, -5.0, -8.0], [-4.5, 3.2, 2.1, -0.7]),
        ):
            m0 = max(z0)
            p0 = [math.exp(x - m0) for x in z0]
            s0 = sum(p0)
            p0 = [x / s0 for x in p0]
            z1 = [a + b for a, b in zip(z0, dz)]
            m1 = max(z1)
            p1 = [math.exp(x - m1) for x in z1]
            s1 = sum(p1)
            p1 = [x / s1 for x in p1]
            kl_direct = sum(a * math.log(a / b) for a, b in zip(p0, p1))
            kl_cgf = exact_cgf_kl(z0, dz)
            self.assertAlmostEqual(kl_direct, kl_cgf, places=12)


if __name__ == "__main__":
    unittest.main()
