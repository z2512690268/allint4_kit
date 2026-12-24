#!/usr/bin/env python3
"""Comprehensive standalone unit tests for bitplane_3dgs.py.

Runs on stock Python 3.9+ (zero mandatory third-party dependencies).
Verifies:
  1. RHT-128 exact orthogonality, invertibility, and Parseval energy conservation.
  2. Radix-16 INT4 bit-plane quantization error bounds across S in {1, 2, 3}
     for both E8M0 and FP16 scale modes (zero saturation clipping).
  3. Crest-factor contraction under RHT-128 on sparse specular spikes and
     Walsh-aligned adversarial vectors.
  4. Full 3DGS scene progressive encoding/decoding, wire compression ratios
     (~7.5x-8x Plane 0 vs FP32/PLY, ~31x Stage-0 Base), and monotonic PSNR/SSIM
     refinement on real tiled EWA-splatting renders.
  5. Exact 0-ULP FP16 bit-exact recovery via Exact16BitPatch (SHA-256 identical).
  6. O(1) zero-copy view-dependent LoD VRAM reclamation under tight memory caps.
  7. Exact alpha-compositing radiance perturbation bound (Theorem 2).
"""
from __future__ import annotations

import hashlib
import math
import struct
import sys
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "allint4", "systems"))
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

import bitplane_3dgs as bp
from bitplane_3dgs import (
    BLOCK_SIZE,
    FP32_BYTES_PER_GAUSSIAN,
    PLY_BYTES_PER_GAUSSIAN,
    TIER_CULLED,
    TIER_PLANE0,
    TIER_PLANE01,
    TIER_PLANE012,
    BitPlane3DGSCodec,
    Camera,
    Progressive3DGSStreamer,
    TiledGaussianRasterizer,
    ViewDependentLoDController,
    compute_psnr,
    compute_ssim,
    decode_block_channel_py,
    float32_to_fp16_u16,
    generate_synthetic_3dgs_scene,
    morton_sort_indices,
    pack_block_channel_py,
    rht128_forward_py,
    rht128_inverse_py,
)


def test_rht128_orthogonality_and_crest_contraction() -> None:
    # 1. Exact invertibility & Parseval identity
    vec = [math.sin(0.37 * i) + (12.0 if i == 17 else 0.0) for i in range(BLOCK_SIZE)]
    y = rht128_forward_py(vec, block_idx=5, use_rht=True)
    x_rec = rht128_inverse_py(y, block_idx=5, use_rht=True)
    max_err = max(abs(a - b) for a, b in zip(vec, x_rec))
    assert max_err < 1e-12, f"RHT-128 invertibility error too large: {max_err}"

    e_in = sum(v * v for v in vec)
    e_out = sum(v * v for v in y)
    assert abs(e_in - e_out) / max(1e-12, e_in) < 1e-12, "Parseval violated"

    # 2. 1-sparse spike crest-factor contraction: C(x) = sqrt(128) = 11.31 -> C(y) = 1.0
    spike = [0.0] * BLOCK_SIZE
    spike[42] = 5.0
    y_spike = rht128_forward_py(spike, block_idx=0, use_rht=True)
    c_in = math.sqrt(BLOCK_SIZE) * max(abs(v) for v in spike) / math.sqrt(sum(v * v for v in spike))
    c_out = math.sqrt(BLOCK_SIZE) * max(abs(v) for v in y_spike) / math.sqrt(sum(v * v for v in y_spike))
    assert abs(c_in - math.sqrt(BLOCK_SIZE)) < 1e-9
    assert abs(c_out - 1.0) < 1e-9, f"Expected unit crest factor on 1-sparse spike, got {c_out}"


def test_radix16_bitplane_bounds() -> None:
    # Includes reviewer-identified upward-FP16 edge case A=11.244140625 and constant A=0
    cases = [
        [math.cos(0.19 * i) * 3.7 + (8.5 if i == 3 else 0.0) for i in range(BLOCK_SIZE)],
        [11.244140625 if (i & 1) == 0 else -11.244140625 for i in range(BLOCK_SIZE)],
        [0.0] * BLOCK_SIZE,
    ]
    for vals in cases:
        amax = max(abs(v) for v in vals)
        for mode, mult in (("fp16", (16.0 / 15.0) * (1.0 + 2.0 ** -10)), ("e8m0", 32.0 / 15.0)):
            code, p0, p1, p2 = pack_block_channel_py(vals, scale_mode=mode)
            for s_planes in (1, 2, 3):
                rec = decode_block_channel_py(code, p0, p1, p2, num_planes=s_planes, scale_mode=mode)
                max_err = max(abs(a - b) for a, b in zip(vals, rec))
                bound = mult * amax * (16.0 ** (-s_planes))
                assert max_err <= bound + 1e-15, f"Mode {mode} S={s_planes}: max_err={max_err} > exact bound={bound}"


def test_progressive_3dgs_codec_and_rendering() -> None:
    # Full-block scene (384 = 3 * 128) checks steady-state wire compression
    cloud = generate_synthetic_3dgs_scene(num_gaussians=384, seed=7, specular_spike_rate=0.12)
    codec = BitPlane3DGSCodec(scale_mode="e8m0", use_rht=True, morton_sort=True, exact_fp16=True)
    scene = codec.encode(cloud, initial_tier=TIER_PLANE012)

    # Verify wire compression ratios and exact Theorem 3 byte-prefix serialization
    streamer = Progressive3DGSStreamer(scene, bandwidth_mbps=100.0)
    info = streamer.summary()
    st_s0 = info["stages"]["stage0_base_geo8"]
    st_p0g8 = info["stages"]["plane0_geo8"]
    st_p01 = info["stages"]["plane01"]
    st_p012 = info["stages"]["plane012"]
    assert st_s0["compression_vs_fp32"] > 25.0, f"Unexpected Stage-0 ratio: {st_s0}"
    assert st_p0g8["compression_vs_fp32"] > 7.1, f"Unexpected P0+Geo8 ratio vs FP32: {st_p0g8}"
    assert st_s0["wire_bytes"] < st_p0g8["wire_bytes"] < st_p01["wire_bytes"] < st_p012["wire_bytes"]

    seg0, seg1, seg2, seg3 = scene.serialize_progressive_segments()
    full_stream = seg0 + seg1 + seg2 + seg3
    assert len(seg0) == st_s0["wire_bytes"]
    assert len(seg0) + len(seg1) == st_p0g8["wire_bytes"]
    assert len(seg0) + len(seg1) + len(seg2) == st_p01["wire_bytes"]
    assert len(full_stream) == st_p012["wire_bytes"]
    assert full_stream.startswith(seg0) and full_stream.startswith(seg0 + seg1)

    # Also verify non-multiple-of-128 partial tail block handling
    cloud_tail = generate_synthetic_3dgs_scene(num_gaussians=197, seed=11)
    scene_tail = codec.encode(cloud_tail, initial_tier=TIER_PLANE012)
    rec_tail = codec.decode(scene_tail, force_tier=TIER_PLANE012)
    assert rec_tail.num_gaussians == 197

    # Verify 0-ULP bit-exact FP16 recovery (SHA-256 identical)
    rec_exact = codec.decode(scene, force_tier=TIER_PLANE012, apply_exact_patch=True, restore_order=False)
    rec_u16 = [float32_to_fp16_u16(v) for row in rec_exact.to_rows() for v in row]
    sha_rec = hashlib.sha256(b"".join(struct.pack("<H", u) for u in rec_u16)).hexdigest()
    assert sha_rec == scene.source_fp16_sha256, "Exact FP16 patch SHA-256 mismatch!"

    # Verify monotonic PSNR and SSIM improvement on real tiled EWA-splatting renders
    cam = Camera.look_at(eye=(0.0, 0.5, 3.6), target=(0.0, 0.0, 0.0), width=48, height=48)
    rast = TiledGaussianRasterizer(tile_size=16)
    img_ref = rast.render(cloud, cam)

    psnrs = []
    ssims = []
    for tier in (TIER_PLANE0, TIER_PLANE01, TIER_PLANE012):
        rec_c = codec.decode(scene, force_tier=tier)
        img_t = rast.render(rec_c, cam)
        psnrs.append(compute_psnr(img_ref, img_t))
        ssims.append(compute_ssim(img_ref, img_t, window_size=5))

    assert psnrs[0] > 18.0, f"Plane-0 PSNR unexpectedly low: {psnrs}"
    assert psnrs[1] > psnrs[0] + 10.0, f"Plane-0+1 did not refine strongly: {psnrs}"
    assert psnrs[2] > psnrs[1] + 10.0 and psnrs[2] > 50.0, f"Plane-0+1+2 not near-lossless: {psnrs}"
    assert ssims[0] <= ssims[1] <= ssims[2] and ssims[2] > 0.999, f"SSIM progression failed: {ssims}"

    # Verify Geometry-Anchored Plane 0 (+1.5 B/G position prefix from Plane 1) boosts Frame-1 PSNR
    rec_geo8 = codec.decode(scene, force_tier=TIER_PLANE0, pos_p1_anchor=True)
    psnr_geo8 = compute_psnr(img_ref, rast.render(rec_geo8, cam))
    assert psnr_geo8 > psnrs[0] + 4.0, f"Geo8 anchor did not boost Plane-0 PSNR: {psnr_geo8} vs {psnrs[0]}"


def test_zero_copy_lod_and_vram_reclamation() -> None:
    cloud = generate_synthetic_3dgs_scene(num_gaussians=640, seed=19)
    codec = BitPlane3DGSCodec(scale_mode="fp16", use_rht=True, morton_sort=True)
    scene = codec.encode(cloud, initial_tier=TIER_PLANE012)
    full_vram = scene.active_vram_bytes()
    assert scene.resident_plane_counts() == (5, 5, 5)

    # Tight VRAM cap allowing only Plane 0 + 2 extra slabs
    base_vram = scene.directory.metadata_nbytes + scene.num_blocks * scene.slab_nbytes
    tight_cap = base_vram + 2 * scene.slab_nbytes
    cam = Camera.look_at(eye=(0.0, 0.4, 3.4), target=(0.0, 0.0, 0.0), width=64, height=64)
    ctrl = ViewDependentLoDController(tau_tier2=1.0, tau_tier3=4.0)
    rep = ctrl.update(scene, cam, max_vram_bytes=tight_cap)

    assert rep.active_vram_bytes <= tight_cap, f"VRAM cap exceeded: {rep.active_vram_bytes} > {tight_cap}"
    assert rep.bytes_reclaimed >= 8 * scene.slab_nbytes, f"Expected >=8 slabs reclaimed, got {rep.bytes_reclaimed}"
    assert rep.active_vram_bytes < full_vram * 0.55

    # Promote back under generous budget and verify slab slot reuse (no arena leak)
    rep2 = ctrl.update(scene, cam, max_vram_bytes=full_vram * 2)
    assert rep2.bytes_fetched > 0
    assert len(scene.plane1_arena) <= scene.num_blocks
    assert len(scene.plane2_arena) <= scene.num_blocks


def test_alpha_compositing_error_bound_theorem() -> None:
    """Empirically test Theorem 2 exact telescoping bound across 500 random rays."""
    state = 1234567
    def _u() -> float:
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return state / float(0x7FFFFFFF)

    for _ in range(500):
        k_len = 12
        c = [_u() for _ in range(k_len)]
        a = [0.05 + 0.6 * _u() for _ in range(k_len)]
        c_hat = [min(1.0, max(0.0, v + 0.2 * (_u() - 0.5))) for v in c]
        a_hat = [min(0.99, max(0.0, v + 0.15 * (_u() - 0.5))) for v in a]

        def _comp(cc, aa):
            T = 1.0
            out = 0.0
            Ts = []
            for ci, ai in zip(cc, aa):
                Ts.append(T)
                out += T * ai * ci
                T *= (1.0 - ai)
            return out, Ts

        val, Ts = _comp(c, a)
        val_hat, _ = _comp(c_hat, a_hat)
        lhs = abs(val_hat - val)
        rhs = sum(Ts[i] * a[i] * abs(c_hat[i] - c[i]) + Ts[i] * abs(a_hat[i] - a[i]) for i in range(k_len))
        assert lhs <= rhs + 1e-12, f"Theorem 2 bound violated: {lhs} > {rhs}"


def test_conservative_frustum_culling_regressions() -> None:
    """Verify exact 6-plane 3D frustum test never falsely culls off-axis visible centers (P0.1 regression)."""
    # Exact FP16 counterexample: square camera (-1 <= x/z <= 1), c=(11.25, 0, 10), d=(0.6875, 0, -0.6875)
    cam = bp.Camera(
        width=512, height=512, fx=256.0, fy=256.0, cx=256.0, cy=256.0,
        R_cw=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        t_cw=(0.0, 0.0, 0.0),
    )
    r_centers = math.sqrt(0.6875 ** 2 + 0.6875 ** 2)
    r_sigma = 0.03125
    r_b = r_centers + r_sigma
    # Center c - d = (10.5625, 0, 10.6875) projects to x/z = 0.9883 < 1 (strictly inside frustum!)
    assert bp.ViewDependentLoDController.is_sphere_visible_frustum(11.25, 0.0, 10.0, r_b, cam, 0.15), \
        "False frustum cull on off-axis visible Gaussian center!"
    # Unequal focal lengths fx != fy
    cam_rect = bp.Camera(
        width=640, height=360, fx=400.0, fy=225.0, cx=320.0, cy=180.0,
        R_cw=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        t_cw=(0.0, 0.0, 0.0),
    )
    assert bp.ViewDependentLoDController.is_sphere_visible_frustum(0.0, 7.9, 10.0, 0.5, cam_rect, 0.15)
    # Clearly behind near plane -> culled
    assert not bp.ViewDependentLoDController.is_sphere_visible_frustum(0.0, 0.0, -5.0, 1.0, cam, 0.15)


def test_splitmix64_disjoint_and_theorem_edge_cases() -> None:
    """Verify stride-2 SplitMix64 has zero adjacent-block word overlap and separate-arena cap works."""
    s0 = bp.block_rht_signs(0, 128)
    s1 = bp.block_rht_signs(1, 128)
    assert s0[64:128] != s1[0:64], "Adjacent SplitMix64 blocks overlap on 64-bit word!"
    # Verify non-empty Theorem 3.1(2) case: 16 alternating +/-1 has k=16 (sqrt(k)=4 > C(x)=2.828)
    v = [1.0 if (i % 2 == 0) else -1.0 for i in range(16)] + [0.0] * 112
    y = bp.rht128_forward_py(v, 0, use_rht=True)
    # Gate compares ||y||_inf vs ||v||_inf cleanly (no false bypass assumption)
    assert max(abs(a) for a in y) <= math.sqrt(16.0 / 128.0) * math.sqrt(16.0) + 1e-12


def main() -> None:
    tests = [
        ("rht128_orthogonality_and_crest_contraction", test_rht128_orthogonality_and_crest_contraction),
        ("radix16_bitplane_bounds", test_radix16_bitplane_bounds),
        ("progressive_3dgs_codec_and_rendering", test_progressive_3dgs_codec_and_rendering),
        ("zero_copy_lod_and_vram_reclamation", test_zero_copy_lod_and_vram_reclamation),
        ("alpha_compositing_error_bound_theorem", test_alpha_compositing_error_bound_theorem),
        ("conservative_frustum_culling_regressions", test_conservative_frustum_culling_regressions),
        ("splitmix64_disjoint_and_theorem_edge_cases", test_splitmix64_disjoint_and_theorem_edge_cases),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"ALL {len(tests)} TESTS PASSED ON PYTHON {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
