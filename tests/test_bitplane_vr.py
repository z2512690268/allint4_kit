#!/usr/bin/env python3
"""Comprehensive unittest suite for bitplane_vr.py (zero-dependency Python 3.9+)."""
from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "allint4", "systems"))

from bitplane_vr import (
    BLOCK_SIZE,
    Q24_SAFE_COORD_M,
    Q24_SAFE_DISP_M,
    Q24_SAFE_VEL_M_S,
    TIER_CULLED,
    TIER_PLANE0,
    TIER_PLANE01,
    TIER_PLANE012,
    AnytimeVRDeadlineScheduler,
    BitPlaneVRCodec,
    BitPlaneVREngine,
    DeterministicQ32VRPhysics,
    Float32VRPhysicsBaseline,
    FrameBudgetConfig,
    GF256CauchyMDS,
    GazeState,
    Q32HandGrabInput,
    StereoFoveatedRasterizer,
    StereoFoveatedSlicer,
    StereoHMDConfig,
    VRCamera,
    VRGaussianCloud,
    WiFiGilbertElliottChannel,
    WirelessPETConfig,
    WirelessVRPETStreamer,
    build_multiuser_vr_physics_world,
    check_q24_safe_domain,
    compute_foveated_psnr,
    decode_block_channel,
    eccentricity_to_plane_tier,
    fp16_round_up_positive,
    generate_vr_room_scene,
    pack_block_channel,
    pack_block_wireless_layers,
    q32_div,
    q32_from_float,
    q32_mul,
    q32_sqrt,
    q32_to_float,
    rht128_forward,
    rht128_inverse,
    self_test,
    sphere_min_eccentricity_deg,
    translate_block_spheres_conservative,
)


class TestBitPlaneVRCoreMath(unittest.TestCase):
    def test_rht128_orthogonality_and_spike_contraction(self) -> None:
        vec = [math.sin(0.31 * i) + (11.5 if i == 19 else 0.0) for i in range(BLOCK_SIZE)]
        y = rht128_forward(vec, block_idx=3, use_rht=True)
        rec = rht128_inverse(y, block_idx=3, use_rht=True)
        self.assertLess(max(abs(a - b) for a, b in zip(vec, rec)), 1e-12)

        e_in = sum(v * v for v in vec)
        e_out = sum(v * v for v in y)
        self.assertLess(abs(e_in - e_out) / max(1e-12, e_in), 1e-12)

        spike = [0.0] * BLOCK_SIZE
        spike[77] = 6.0
        y_sp = rht128_forward(spike, block_idx=0, use_rht=True)
        crest_out = math.sqrt(BLOCK_SIZE) * max(abs(v) for v in y_sp) / math.sqrt(sum(v * v for v in y_sp))
        self.assertAlmostEqual(crest_out, 1.0, places=9)

    def test_radix16_bitplane_monotonic_refinement(self) -> None:
        vals = [math.cos(0.23 * i) * 2.9 + (7.2 if i == 5 else 0.0) for i in range(BLOCK_SIZE)]
        amax = max(abs(v) for v in vals)
        for mode, mult in (("fp16", 16.0 / 15.0), ("e8m0", 32.0 / 15.0)):
            code, p0, p1, p2 = pack_block_channel(vals, scale_mode=mode)
            prev_bound = float("inf")
            for s in (1, 2, 3):
                rec = decode_block_channel(code, p0, p1, p2, num_planes=s, scale_mode=mode)
                max_err = max(abs(a - b) for a, b in zip(vals, rec))
                bound = mult * amax * (16.0 ** (-s)) * 1.01
                self.assertLessEqual(max_err, bound)
                mse = sum((a - b) ** 2 for a, b in zip(vals, rec)) / BLOCK_SIZE
                # Exact deterministic MSE bound: <= (Delta_S / 2)^2 = Delta_S^2 / 4
                self.assertLessEqual(mse, bound * bound + 1e-15)
                self.assertLess(bound, prev_bound * 0.1)
                prev_bound = bound

    def test_deterministic_quarter_mse_counterexample_and_fovea_sphere_coverage(self) -> None:
        # 1. Adversarial centered vector x = sqrt(128)*(3.75, -3.75, 0, ...) satisfies exact Delta_S^2 / 4 bound
        vec = [0.0] * BLOCK_SIZE
        vec[0] = math.sqrt(float(BLOCK_SIZE)) * 3.75
        vec[1] = -math.sqrt(float(BLOCK_SIZE)) * 3.75
        y = rht128_forward(vec, block_idx=0, use_rht=True)
        code, p0, p1, p2 = pack_block_channel(y, scale_mode="fp16")
        amax = max(abs(v) for v in y)
        s_scale = amax / 7.5
        for s_planes in (1, 2, 3):
            rec_y = decode_block_channel(code, p0, p1, p2, num_planes=s_planes, scale_mode="fp16")
            rec_x = rht128_inverse(rec_y, block_idx=0, use_rht=True)
            mse = sum((a - b) ** 2 for a, b in zip(vec, rec_x)) / BLOCK_SIZE
            delta_s = s_scale * (16.0 ** (-(s_planes - 1)))
            self.assertLessEqual(mse, (delta_s * delta_s) / 4.0 * 1.02)

        # 2. Conservative bounding-sphere fovea coverage: 1 primitive at 0 deg + 31 at 10 deg -> MUST be foveal!
        hmd = StereoHMDConfig(eye_width=64, eye_height=64)
        cam_l, cam_r = hmd.build_stereo_cameras(head_pos=(0.0, 0.0, 3.2), head_target=(0.0, 0.0, 0.0))
        rows = []
        # 1 primitive directly on gaze ray (0 deg), 127 primitives at 10 deg eccentricity
        for i in range(BLOCK_SIZE):
            row = [0.0] * 59
            if i == 0:
                row[0], row[1], row[2] = 0.0, 0.0, 0.2
            else:
                row[0], row[1], row[2] = 3.0 * math.tan(math.radians(10.0)), 0.0, 0.2
            row[3] = row[4] = row[5] = -3.0
            row[6] = 1.0
            row[10] = 1.0
            rows.append(row)
        codec = BitPlaneVRCodec(scale_mode="fp16", use_rht=True, morton_sort=False)
        scene = codec.encode(VRGaussianCloud(rows), initial_tier=TIER_PLANE012)
        slicer = StereoFoveatedSlicer(hmd)
        rep = slicer.slice_stereo_frame(scene, cam_l, cam_r, GazeState(yaw_deg=0.0, pitch_deg=0.0))
        self.assertEqual(rep.block_tiers_shared[0], TIER_PLANE012)

    def test_certified_sphere_eccentricity_against_angular_counterexamples(self) -> None:
        # Regression 1: Oblique gaze g=(0.8, 0.8, 1)/||g||, AABB [0.97,1.00]x[0.75,0.90]x[0.98,1.00]
        # containing interior point p=(0.971, 0.875, 0.999) at 4.68458 deg (independent xy-clamping fails at 5.149 deg!).
        gn = math.sqrt(0.8 * 0.8 + 0.8 * 0.8 + 1.0)
        gaze = (0.8 / gn, 0.8 / gn, 1.0 / gn)
        # Identity camera at origin looking along +Z
        cam = VRCamera(
            width=128, height=128, fx=64.0, fy=64.0, cx=64.0, cy=64.0,
            R_cw=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            t_cw=(0.0, 0.0, 0.0),
        )
        rows = []
        # Populate block with corners of [0.97,1.00]x[0.75,0.90]x[0.98,1.00] and interior point (0.971,0.875,0.999)
        pts = [
            (0.971, 0.875, 0.999),
            (0.97, 0.75, 0.98),
            (1.00, 0.90, 1.00),
            (0.97, 0.90, 0.98),
            (1.00, 0.75, 1.00),
        ]
        for i in range(BLOCK_SIZE):
            p = pts[i % len(pts)]
            r = [0.0] * 59
            r[0], r[1], r[2] = p
            r[3] = r[4] = r[5] = -9.0
            r[6] = 1.0
            r[10] = 1.0
            rows.append(r)
        codec = BitPlaneVRCodec(scale_mode="fp16", use_rht=True, morton_sort=False)
        scene = codec.encode(VRGaussianCloud(rows), initial_tier=TIER_PLANE012)
        slicer = StereoFoveatedSlicer(StereoHMDConfig(eye_width=128, eye_height=128))
        tier, eff_ecc, _ = slicer._eye_block_tier_and_ecc(scene, cam, gaze, 0)
        # True point eccentricity is 4.68458 deg -> certified lower bound MUST be <= 4.685 deg -> Tier 3!
        self.assertLessEqual(eff_ecc, 4.685)
        self.assertEqual(tier, TIER_PLANE012)

        # Regression 2: 20-deg parafovea boundary oblique counterexample
        # Under gaze g=(0.8,0.8,1)/||g|| and box [1.72,1.80]x[0.75,1.35]x[0.98,1.00]:
        # independent xy-clamping at z=1 yields (1.72, 0.80, 1.0) at 20.69 deg (>20 deg, false downgrade to Tier 1!),
        # whereas interior point p=(1.721, 1.349, 0.999) has true eccentricity 17.56 deg (<20 deg -> Tier 2+!).
        cam_wide = VRCamera(
            width=128, height=128, fx=32.0, fy=32.0, cx=64.0, cy=64.0,
            R_cw=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            t_cw=(0.0, 0.0, 0.0),
        )
        p_in = (1.721, 1.349, 0.999)
        pn = math.sqrt(p_in[0] ** 2 + p_in[1] ** 2 + p_in[2] ** 2)
        true_ang2 = math.degrees(math.acos(sum(a * b for a, b in zip(p_in, gaze)) / pn))
        clamped_c = (1.72, 0.80, 1.0)
        cn = math.sqrt(sum(v * v for v in clamped_c))
        clamped_ang2 = math.degrees(math.acos(sum(a * b for a, b in zip(clamped_c, gaze)) / cn))
        self.assertLess(true_ang2, 20.0)
        self.assertGreater(clamped_ang2, 20.0)
        rows2 = []
        pts2 = [p_in, (1.72, 0.75, 0.98), (1.80, 1.35, 1.00), (1.72, 1.35, 0.98), (1.80, 0.75, 1.00)]
        for i in range(BLOCK_SIZE):
            r = [0.0] * 59
            r[0], r[1], r[2] = pts2[i % len(pts2)]
            r[3] = r[4] = r[5] = -9.0
            r[6] = 1.0
            r[10] = 1.0
            rows2.append(r)
        scene2 = codec.encode(VRGaussianCloud(rows2), initial_tier=TIER_PLANE012)
        tier2, eff_ecc2, _ = slicer._eye_block_tier_and_ecc(scene2, cam_wide, gaze, 0)
        self.assertLessEqual(eff_ecc2, true_ang2 + 1e-6)
        self.assertGreaterEqual(tier2, TIER_PLANE01)

        # Regression 3: FP16 outward rounding boundary (x=0.43742, z=5.0 -> 4.999735 deg <= 5.0 deg!)
        rows3 = []
        for i in range(BLOCK_SIZE):
            r = [0.0] * 59
            r[0], r[1], r[2] = (0.43742, 0.0, 5.0) if i == 0 else (0.55, 0.0, 5.0)
            r[3] = r[4] = r[5] = -9.0
            r[6] = 1.0
            r[10] = 1.0
            rows3.append(r)
        scene3 = codec.encode(VRGaussianCloud(rows3), initial_tier=TIER_PLANE012)
        tier3, eff_ecc3, _ = slicer._eye_block_tier_and_ecc(scene3, cam, (0.0, 0.0, 1.0), 0)
        self.assertLessEqual(eff_ecc3, 5.0)
        self.assertEqual(tier3, TIER_PLANE012)

        # Regression 4: Exhaustive randomized spherical triangle inequality check (200 random off-axis cases)
        import random as _rnd
        rng = _rnd.Random(2027)
        for _ in range(200):
            cx, cy, cz = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(0.3, 5.0)
            rad = fp16_round_up_positive(rng.uniform(0.01, 0.8))
            gx, gy, gz = rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.3, 1.0)
            gn_r = math.sqrt(gx * gx + gy * gy + gz * gz)
            g_u = (gx / gn_r, gy / gn_r, gz / gn_r)
            lb = sphere_min_eccentricity_deg((cx, cy, cz), rad, g_u)
            for _ in range(10):
                vx, vy, vz = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
                vn = math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-12
                rr = rad * (rng.random() ** (1.0 / 3.0))
                px, py, pz = cx + rr * vx / vn, cy + rr * vy / vn, cz + rr * vz / vn
                pn_r = math.sqrt(px * px + py * py + pz * pz) + 1e-12
                c_a = max(-1.0, min(1.0, (px * g_u[0] + py * g_u[1] + pz * g_u[2]) / pn_r))
                ang_pt = math.degrees(math.acos(c_a))
                self.assertLessEqual(lb, ang_pt + 1e-7)

        # Regression 5 (Prop 1 D1): Decoded 8-bit Geo8 support crossing 5-deg boundary!
        # 64 pts at (90/1024, 0, 1) (~5.023 deg) + 64 pts at (1, 0, 1), isotropic log-scale -10, full RHT.
        # Quantized 8-bit RHT moves a member center to ~4.716 deg (<5 deg) -> decoded-support-enclosed
        # sphere MUST classify the block as TIER_PLANE012!
        rows_d1 = []
        for i in range(BLOCK_SIZE):
            r = [0.0] * 59
            r[0], r[1], r[2] = (90.0 / 1024.0, 0.0, 1.0) if i < 64 else (1.0, 0.0, 1.0)
            r[3] = r[4] = r[5] = -10.0
            r[6] = 1.0
            r[10] = 1.0
            rows_d1.append(r)
        scene_d1 = codec.encode(VRGaussianCloud(rows_d1), initial_tier=TIER_PLANE012)
        tier_d1, eff_d1, _ = slicer._eye_block_tier_and_ecc(scene_d1, cam, (0.0, 0.0, 1.0), 0)
        self.assertLessEqual(eff_d1, 5.0)
        self.assertEqual(tier_d1, TIER_PLANE012)

        # Regression 6 (Prop 1 D2): Dynamic FP16 center-rounding translation at 19.99948 deg (x=0.36396, z=1)!
        # Without mandatory radius inflation, FP16 rounds 0.36396 -> 0.36401367 (>20 deg -> Tier 1).
        # With translate_block_spheres_conservative, radius inflates by rounding error -> MUST stay Tier 2!
        rows_d2 = [[0.0] * 59 for _ in range(1)]
        rows_d2[0][2] = 1.0
        rows_d2[0][3] = rows_d2[0][4] = rows_d2[0][5] = -10.0
        rows_d2[0][6] = 1.0
        rows_d2[0][10] = 1.0
        scene_d2 = codec.encode(VRGaussianCloud(rows_d2), initial_tier=TIER_PLANE012)
        translate_block_spheres_conservative(scene_d2, 0, (0.36396, 0.0, 0.0))
        tier_d2, eff_d2, _ = slicer._eye_block_tier_and_ecc(scene_d2, cam, (0.0, 0.0, 1.0), 0)
        self.assertLessEqual(eff_d2, 20.0)
        self.assertGreaterEqual(tier_d2, TIER_PLANE01)

    def test_lexicographic_fovea_first_ordering(self) -> None:
        # Low-opacity foveal block (tier 3, prio 0.01) must strictly precede high-opacity parafoveal block (tier 2, prio 100)
        cfg = FrameBudgetConfig(refresh_hz=120.0)
        sched = AnytimeVRDeadlineScheduler(cfg)
        desired = [TIER_PLANE01, TIER_PLANE012]
        prios = [100.0, 0.01]
        # Budget enough for P0+Geo8 (2*0.378=0.756 ms) + Foveal P1 (0.502 ms) = 1.258 ms,
        # NOT enough for Foveal P2 (+0.680 = 1.938 ms), EVEN THOUGH Parafoveal P1 (+0.502 = 1.760 ms) WOULD fit!
        # Strict stage barrier MUST halt before Stage 2 so Parafoveal P1 NEVER runs while Foveal P2 is incomplete!
        # budget = 7.4833 - saccade_penalty -> set saccade_penalty = 5.65 -> budget = 1.8333 ms (1.760 <= 1.8333 < 1.938)
        res = sched.schedule_frame(desired, prios, load_multiplier=1.0, saccade_penalty_ms=5.65, block_scale_factor=1000.0)
        self.assertEqual(res.scheduled_tiers[1], TIER_PLANE01)
        self.assertEqual(res.scheduled_tiers[0], TIER_PLANE0)  # Strict barrier prevented Parafoveal P1!
        # Budget enough for P0+Geo8 (0.756) + Fov P1 (0.502) + Fov P2 (0.680) = 1.938 ms (< 2.0833),
        # NOT enough for Parafoveal P1 (+0.502 = 2.440 ms) -> Foveal P2 finishes, Parafoveal stays P0!
        res2 = sched.schedule_frame(desired, prios, load_multiplier=1.0, saccade_penalty_ms=5.40, block_scale_factor=1000.0)
        self.assertEqual(res2.scheduled_tiers[1], TIER_PLANE012)
        self.assertEqual(res2.scheduled_tiers[0], TIER_PLANE0)


class TestPillar1StereoFoveation(unittest.TestCase):
    def test_eccentricity_mapping(self) -> None:
        self.assertEqual(eccentricity_to_plane_tier(0.0), TIER_PLANE012)
        self.assertEqual(eccentricity_to_plane_tier(5.0), TIER_PLANE012)
        self.assertEqual(eccentricity_to_plane_tier(5.1), TIER_PLANE01)
        self.assertEqual(eccentricity_to_plane_tier(20.0), TIER_PLANE01)
        self.assertEqual(eccentricity_to_plane_tier(20.1), TIER_PLANE0)
        self.assertEqual(eccentricity_to_plane_tier(48.0), TIER_PLANE0)

    def test_stereo_foveated_slicing_bandwidth_and_fpsnr(self) -> None:
        hmd = StereoHMDConfig(eye_width=48, eye_height=48, fov_x_deg=100.0, fov_y_deg=96.0)
        cloud = generate_vr_room_scene(num_gaussians=2048, seed=42)
        codec = BitPlaneVRCodec(scale_mode="fp16", use_rht=True, morton_sort=True)
        scene = codec.encode(cloud, initial_tier=TIER_PLANE012)
        slicer = StereoFoveatedSlicer(hmd)
        cam_l, cam_r = hmd.build_stereo_cameras(head_pos=(0.0, 0.1, 3.2), head_target=(0.0, 0.0, 0.0))
        gaze = GazeState(yaw_deg=0.0, pitch_deg=0.0, vergence_depth_m=2.9)

        rep = slicer.slice_stereo_frame(scene, cam_l, cam_r, gaze, apply_zero_copy_update=True)
        # Zero LoD duplication & strong stereo bandwidth reduction
        self.assertEqual(rep.lod_memory_duplication_bytes, 0)
        self.assertEqual(scene.payload_copy_bytes, 0)
        self.assertGreater(rep.bw_reduction_vs_fp32, 4.0)
        self.assertGreater(rep.bw_reduction_vs_fp16, 2.0)

        # Rapid saccade sweep tests O(1) slot reuse without arena leak
        for yaw in (-28.0, 22.0, -15.0, 30.0, 0.0):
            slicer.slice_stereo_frame(
                scene, cam_l, cam_r, GazeState(yaw_deg=yaw, pitch_deg=5.0), apply_zero_copy_update=True
            )
        self.assertLessEqual(len(scene.plane1_arena), scene.num_blocks)
        self.assertLessEqual(len(scene.plane2_arena), scene.num_blocks)

        # Render stereo left eye and verify Foveated PSNR > Uniform Plane-0 PSNR and high foveal fidelity
        rast = StereoFoveatedRasterizer(tile_size=16)
        img_ref = rast.render_eye(cloud, cam_l)
        cloud_fov = codec.decode_with_tiers(scene, block_tiers=rep.block_tiers_left)
        cloud_p0 = codec.decode_with_tiers(scene, block_tiers=[TIER_PLANE0] * scene.num_blocks)
        img_fov = rast.render_eye(cloud_fov, cam_l)
        img_p0 = rast.render_eye(cloud_p0, cam_l)

        g_left = gaze.fixation_point_eye(-0.5 * hmd.ipd_m)
        m_fov = compute_foveated_psnr(img_ref, img_fov, cam_l, g_left)
        m_p0 = compute_foveated_psnr(img_ref, img_p0, cam_l, g_left)

        self.assertGreater(m_fov["foveated_psnr_db"], m_p0["foveated_psnr_db"] + 8.0)
        self.assertGreater(m_fov["fovea_psnr_db"], 40.0)


class TestPillar2AnytimeDeadlineScheduler(unittest.TestCase):
    def test_theorem1_zero_missed_deadlines_90hz_and_120hz(self) -> None:
        for hz in (90.0, 120.0):
            cfg = FrameBudgetConfig(refresh_hz=hz)
            sched = AnytimeVRDeadlineScheduler(cfg)
            # 1,200 visible blocks (153.6K primitives) with up to 5x primitive burst -> 6,000 blocks
            th1 = sched.theorem1_sufficient_condition(max_visible_blocks=1200, max_burst_mult=5.0)
            self.assertTrue(th1["holds"], f"Theorem 1 failed at {hz} Hz: {th1}")
            self.assertLess(th1["worst_case_p0_ms"], 2.5)

            # Build realistic 64-block scene scaled 18x (~1,152 visible blocks baseline)
            desired = [TIER_PLANE012] * 4 + [TIER_PLANE01] * 12 + [TIER_PLANE0] * 48
            prios = [100.0 - i for i in range(64)]

            bp_misses = 0
            fp16_misses = 0
            vq_misses = 0
            for frame_i in range(120):
                # Periodic 5x primitive bursts + sudden saccades
                is_burst = (frame_i % 10) in (3, 4)
                load = 5.0 if is_burst else (1.0 + 0.3 * math.sin(frame_i * 0.2))
                saccade_pen = 0.20 if (frame_i % 15 == 0) else 0.0
                res = sched.schedule_frame(
                    desired, prios, load_multiplier=load, saccade_penalty_ms=saccade_pen, block_scale_factor=18.0
                )
                if res.missed_deadline:
                    bp_misses += 1
                if res.monolithic_fp16_missed:
                    fp16_misses += 1
                if res.monolithic_vq_missed:
                    vq_misses += 1
                # Plane-0 must always complete 100%
                self.assertEqual(res.p0_completed_frac, 1.0)
                # Under 5x burst, fovea is prioritized before periphery
                if is_burst:
                    self.assertGreater(res.p1_completed_frac, 0.25)

            self.assertEqual(bp_misses, 0, f"BitPlane-VR missed {bp_misses} deadlines at {hz} Hz!")
            self.assertGreater(fp16_misses, 20, f"Expected monolithic FP16 drops at {hz} Hz")
            self.assertGreater(vq_misses, 20, f"Expected monolithic VQ drops at {hz} Hz")


class TestPillar3WirelessGF256PET(unittest.TestCase):
    def test_gf256_exact_mds_recovery_at_35pct_erasure(self) -> None:
        codec = GF256CauchyMDS()
        k = 32
        n = 54  # 22 parity symbols -> survives up to 40.7% erasure
        pkt_len = 96
        src = [bytes((i * 37 + j * 13) & 0xFF for j in range(pkt_len)) for i in range(k)]
        coded = codec.encode(src, n_total=n)

        # Contiguous 35% burst erasure (19 consecutive packets dropped starting at index 5)
        erased = set(range(5, 24))
        mask = [i not in erased for i in range(n)]
        rx = [coded[i] if mask[i] else bytes(pkt_len) for i in range(n)]
        ok, rec = codec.decode(rx, mask, k_src=k)
        self.assertTrue(ok)
        self.assertEqual(rec, src)

    def test_wireless_uep_no_frame_freeze_under_burst_loss(self) -> None:
        streamer = WirelessVRPETStreamer(WirelessPETConfig(packet_payload_bytes=64, max_k_per_stripe=64))
        p0 = bytes((i * 17) & 0xFF for i in range(4096))
        p1 = bytes((i * 29 + 3) & 0xFF for i in range(4096))
        p2 = bytes((i * 43 + 7) & 0xFF for i in range(2048))

        # At 25% Gilbert-Elliott burst loss: BitPlane-VR PET must have 0% frame freeze
        # while monolithic fixed-FEC (12%) freezes frequently.
        pet_freezes = 0
        mono_freezes = 0
        n_frames = 25
        for f in range(n_frames):
            ch = WiFiGilbertElliottChannel(loss_prob=0.25, mean_burst=4.0, seed=100 + f)
            out = streamer.transmit_frame(p0, p1, p2, ch, interleave_bursts=True)
            if out.frame_frozen:
                pet_freezes += 1
            if out.monolithic_frame_frozen:
                mono_freezes += 1
            if out.p0_recovered:
                self.assertEqual(out.p0_bit_errors, 0)
            if out.p1_recovered:
                self.assertEqual(out.p1_bit_errors, 0)
            if out.p2_recovered:
                self.assertEqual(out.p2_bit_errors, 0)

        # Verify BOTH Monolithic Matched-Byte EEP AND Layered Matched-Byte EEP freeze more than UEP PET at 36% loss
        pet_frz_36 = 0
        eep_frz_36 = 0
        lay_frz_36 = 0
        for f in range(30):
            ch = WiFiGilbertElliottChannel(loss_prob=0.36, mean_burst=4.0, seed=500 + f)
            out = streamer.transmit_frame(p0, p1, p2, ch, interleave_bursts=True, paired_baselines=True)
            pet_frz_36 += int(out.frame_frozen)
            eep_frz_36 += int(out.monolithic_matched_eep_frozen)
            lay_frz_36 += int(out.layered_matched_eep_frozen)
        self.assertLess(pet_frz_36, eep_frz_36, f"Expected UEP PET ({pet_frz_36}) < Monolithic EEP ({eep_frz_36}) at 36% loss")
        self.assertLess(pet_frz_36, lay_frz_36, f"Expected UEP PET ({pet_frz_36}) < Layered EEP ({lay_frz_36}) at 36% loss")

    def test_self_contained_wireless_base_layer_packing(self) -> None:
        cloud = generate_vr_room_scene(num_gaussians=2048, seed=42)
        codec = BitPlaneVRCodec(scale_mode="fp16", rht_mode="hybrid", morton_sort=True)
        scene = codec.encode(cloud, initial_tier=TIER_PLANE012)
        b0, b1, b2 = pack_block_wireless_layers(scene, list(range(16)), p2_block_indices=list(range(8)))
        # Self-contained Base P0+ = 302 (dir) + 3776 (P0) + 192 (Geo8) = 4270 B/blk
        self.assertEqual(len(b0), 16 * 4270)
        # Ref P1- = remaining 56 channels = 3584 B/blk
        self.assertEqual(len(b1), 16 * 3584)
        # Ref P2 = 3776 B/blk for 8 foveal blocks
        self.assertEqual(len(b2), 8 * 3776)


class TestPillar4DeterministicQ32Physics(unittest.TestCase):
    def test_q32_arithmetic_accuracy(self) -> None:
        a = q32_from_float(3.25)
        b = q32_from_float(-1.5)
        self.assertAlmostEqual(q32_to_float(q32_mul(a, b)), -4.875, places=8)
        self.assertAlmostEqual(q32_to_float(q32_div(a, q32_from_float(2.0))), 1.625, places=8)
        self.assertAlmostEqual(q32_to_float(q32_sqrt(q32_from_float(2.0))), math.sqrt(2.0), places=9)

    def test_q24_safe_domain_guard_catches_coordinate_counterexample(self) -> None:
        # Global coordinate |x_i| <= 52.25 m and velocity |v_i| <= 45.25 m/s pass
        safe = check_q24_safe_domain(
            [(-52.25, 0.0, 0.0), (52.25, 52.25, -52.25)],
            velocities=[(-45.25, 0.0, 0.0), (45.25, 0.0, 0.0)],
        )
        self.assertTrue(safe["coord_safe"])
        self.assertTrue(safe["disp_safe"])
        self.assertTrue(safe["vel_safe"])
        self.assertTrue(safe["rel_vel_safe"])
        # Adversarial coordinate counterexample (-100 vs +100 m) AND velocity counterexample (-100 vs +100 m/s)!
        unsafe = check_q24_safe_domain(
            [(-100.0, 0.0, 0.0), (100.0, 0.0, 0.0)],
            velocities=[(-100.0, 0.0, 0.0), (100.0, 0.0, 0.0)],
        )
        self.assertFalse(unsafe["coord_safe"])
        self.assertFalse(unsafe["disp_safe"])
        self.assertFalse(unsafe["vel_safe"])
        self.assertFalse(unsafe["rel_vel_safe"])
        self.assertAlmostEqual(Q24_SAFE_COORD_M, 52.25, places=4)
        self.assertAlmostEqual(Q24_SAFE_DISP_M, 104.51, places=4)
        self.assertAlmostEqual(Q24_SAFE_VEL_M_S, 45.25, places=4)

    def test_10000_tick_zero_bit_divergence_across_devices(self) -> None:
        w_arm = build_multiuser_vr_physics_world(num_bodies=6, seed=11)
        w_x86 = w_arm.clone()
        w_gpu = w_arm.clone()

        # FP32 baselines: ARM64 (forward, no FMA bias) vs x86/GPU (reverse/shuffled + 1-ULP FMA rounding difference)
        f_arm = Float32VRPhysicsBaseline(w_arm, fma_bias_ulp=0)
        f_x86 = Float32VRPhysicsBaseline(w_arm, fma_bias_ulp=1)

        k_pull = q32_from_float(24.0)
        k_damp = q32_from_float(1.4)
        for t in range(10000):
            # Two users grab and throw objects interactively every tick
            ang = 0.03 * t
            h0 = Q32HandGrabInput(
                user_id=0,
                target_body_id=t % 3,
                hx=q32_from_float(0.8 * math.sin(ang)),
                hy=q32_from_float(1.2 + 0.3 * math.cos(ang * 0.7)),
                hz=q32_from_float(0.5 * math.cos(ang)),
                pull_stiffness=k_pull,
                pull_damping=k_damp,
            )
            h1 = Q32HandGrabInput(
                user_id=1,
                target_body_id=3 + (t % 3),
                hx=q32_from_float(-0.7 * math.cos(ang * 1.1)),
                hy=q32_from_float(1.1 + 0.25 * math.sin(ang * 0.9)),
                hz=q32_from_float(-0.6 * math.sin(ang * 1.1)),
                pull_stiffness=k_pull,
                pull_damping=k_damp,
            )
            inputs = (h0, h1)
            w_arm.step(inputs, force_order="forward")
            w_x86.step(inputs, force_order="reverse")
            w_gpu.step(inputs, force_order="shuffled", rng_seed=2027)

            f_arm.step(inputs, force_order="forward")
            f_x86.step(inputs, force_order="reverse")

        # Q32 exact-integer physics: LITERAL 0-BIT divergence over 10,000 ticks!
        self.assertEqual(w_arm.bit_diffs_vs(w_x86), 0)
        self.assertEqual(w_arm.bit_diffs_vs(w_gpu), 0)
        self.assertEqual(w_arm.state_sha256(), w_x86.state_sha256())
        self.assertEqual(w_arm.state_sha256(), w_gpu.state_sha256())

        # Standard FP32 physics visibly diverges across heterogeneous devices
        fp32_drift = f_arm.max_pos_drift_m(f_x86)
        self.assertGreater(fp32_drift, 1e-2, f"Expected FP32 drift > 1cm over 10k ticks, got {fp32_drift}")


class TestUnifiedEngineSelfTest(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        res = self_test()
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["pillar4_cross_device_bit_diffs"], 0)
        self.assertFalse(res["pillar2_missed_deadline"])
        self.assertFalse(res["pillar3_frame_frozen"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
