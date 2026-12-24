#!/usr/bin/env python3
"""
bitplane_vr.py — Unified Foveated, Hard-Deadline, Wireless-Loss-Resilient, and
Bitwise-Deterministic Virtual Reality Engine via Slice-Major Radix-16 Bit-Planes.

Standalone, zero-mandatory-dependency Python 3.9+ reference implementation
interoperating with the slice-major Radix-16 RHT-128 3D Gaussian representation,
GF(256) systematic Cauchy MDS priority-encoding transport, and Q32 exact integer
arithmetic.

Four Integrated Pillars:
  1. Gaze-Tracked Stereo Foveated Bit-Plane Slicing (`S(theta) in {0, 1, 2, 3}`):
     Maps human retinal acuity (fovea <= 5 deg -> P0+P1+P2, parafovea 5-20 deg
     -> P0+P1, periphery > 20 deg -> P0 4-bit) onto a single zero-duplication
     Morton-blocked (G=128) RHT-128 Radix-16 3D Gaussian scene. Achieves 4x-8x
     stereo bandwidth reduction with zero extra LoD memory copies and O(1)
     zero-copy per-frame slab tier updates, plus exact stereo EWA rasterization
     and cortical-magnification-weighted Foveated PSNR (F-PSNR).
  2. Anytime Hard-Deadline 90 Hz / 120 Hz VR Frame Scheduler:
     Completes Plane-0 across 100% of the stereo viewport first, then
     progressively refines Plane-1 (lexicographically fovea-first, then
     parafovea) and Plane-2 (fovea) strictly within `t_deadline - t_reproj`,
     providing conditional hard-deadline feasibility whenever worst-case base
     pass time fits within the frame budget.
  3. Wireless Wi-Fi 6E/7 GF(256) Bit-Plane PET Stereo Streaming:
     Unequal Error Protection (UEP) via systematic GF(256) (poly 0x11D) Cauchy
     MDS coding with interleaved stripes: Plane-0 protected up to >=35% burst
     erasure, Plane-1 up to >=20%, Plane-2 up to >=5%, eliminating frame stalls
     and blackouts over Gilbert-Elliott wireless burst-loss channels.
  4. Cross-Device Q32.32 Exact-Integer Multi-User VR Physics:
     Fixed-point Q32 rigid-body, pairwise collision, spring-mass, and hand-grab
     physics using exact associative integer arithmetic and exact `math.isqrt`,
     guaranteeing 0-bit state divergence over 10,000+ ticks across heterogeneous
     devices (ARM64 mobile HMD, x86 PCVR host, GPU cloud node) regardless of
     force-accumulation traversal order or FMA rounding.
"""
from __future__ import annotations

import hashlib
import math
import random
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# Constants & Shared Bit-Plane 3DGS Scene Parameters
# =============================================================================

BLOCK_SIZE = 128
NUM_CHANNELS = 59  # pos(3) + scale(3) + rot(4) + opacity(1) + sh_dc(3) + sh_ac(45)
BASE_CHANNELS = 14
FP32_BYTES_PER_GAUSSIAN = NUM_CHANNELS * 4  # 236 B
FP16_BYTES_PER_GAUSSIAN = NUM_CHANNELS * 2  # 118 B

TIER_CULLED = 0
TIER_PLANE0 = 1
TIER_PLANE01 = 2
TIER_PLANE012 = 3

# Real Spherical Harmonics constants (degree 0..3)
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

# Human Visual System (HVS) cortical magnification half-resolution eccentricity
HVS_E2_DEG = 2.3

# Exact Q32.32 and Q24.24 fixed-point constants (signed int64 range)
Q32_SHIFT = 32
Q32_ONE = 1 << Q32_SHIFT
Q32_HALF = 1 << (Q32_SHIFT - 1)
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
# Conservative rounded-down overflow-safe limits for signed int64 Q24.24 solver:
#   single square: floor(sqrt(2^63-1)) / 2^24 = 181.01933... m -> 181.01 m
#   3D displacement per axis: floor(sqrt((2^63-1)/3)) / 2^24 = 104.51156... m -> 104.51 m
#   symmetric global coordinate box |x_i| <= d_max / 2 = 52.25578... m -> 52.25 m
#   symmetric global velocity bound |v_i| <= 45.25 m/s -> |dv| <= 90.50, (1+e)|v_n| <= 181.00 < 181.0193
Q24_SHIFT = 24
Q24_SAFE_SINGLE_SQ_M = 181.01
Q24_SAFE_DISP_M = 104.51
Q24_SAFE_COORD_M = 52.25
Q24_SAFE_VEL_M_S = 45.25
Q32_SAFE_3D_DISP_M = 1753413056.0  # floor(sqrt((2^127-1)/3)) / 2^32 (int128 intermediate)

_INV_SQRT_128 = 1.0 / math.sqrt(float(BLOCK_SIZE))


# =============================================================================
# Core Helpers: Scalar Clamping, FP16, Morton Sort, RHT-128, Radix-16 Bit-Planes
# =============================================================================

def clamp_float(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def clamp_int(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def float32_to_fp16_u16(val: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", float(val)))[0]
    except OverflowError:
        return 0xFBFF if val < 0.0 else 0x7BFF


def fp16_u16_to_float32(u16: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0])


def fp16_round_up_positive(val: float) -> float:
    """Outward-rounded (ceiling) non-negative IEEE-754 binary16 value as float."""
    if val <= 0.0:
        return 0.0
    if val >= 65504.0:
        return 65504.0
    u16 = float32_to_fp16_u16(val)
    f = fp16_u16_to_float32(u16)
    if f < val and (u16 & 0x7FFF) < 0x7BFF:
        u16 += 1
        f = fp16_u16_to_float32(u16)
    return f


def sphere_min_eccentricity_deg(
    center_cam: Sequence[float],
    radius: float,
    gaze_dir: Tuple[float, float, float],
) -> float:
    """Certified angular eccentricity lower bound for any point inside sphere (center_cam, radius).

    By the spherical triangle inequality on S^2, for any point p with ||p - c|| <= R and ||c|| > R,
    angle(p, c) <= arcsin(R / ||c||), hence angle(p, g) >= max(0, angle(c, g) - arcsin(R / ||c||)).
    If ||c|| <= R (origin lies inside or on the sphere), returns 0.0 deg conservatively.
    """
    cx, cy, cz = center_cam[0], center_cam[1], center_cam[2]
    d = math.sqrt(cx * cx + cy * cy + cz * cz)
    if d <= radius or d <= 1e-12:
        return 0.0
    gx, gy, gz = gaze_dir
    cos_a = clamp_float((cx * gx + cy * gy + cz * gz) / d, -1.0, 1.0)
    ang_c = math.acos(cos_a)
    ang_r = math.asin(clamp_float(radius / d, 0.0, 1.0))
    return math.degrees(max(0.0, ang_c - ang_r))


def _expand_bits_10(v: int) -> int:
    v &= 0x3FF
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton_code_3d(ix: int, iy: int, iz: int) -> int:
    return (_expand_bits_10(ix) << 2) | (_expand_bits_10(iy) << 1) | _expand_bits_10(iz)


def morton_sort_indices(positions: Sequence[Sequence[float]]) -> List[int]:
    """Return permutation indices sorting 3D positions in 30-bit Z-order."""
    n = len(positions)
    if n <= 1:
        return list(range(n))
    xmin = ymin = zmin = float("inf")
    xmax = ymax = zmax = float("-inf")
    for p in positions:
        x, y, z = p[0], p[1], p[2]
        if x < xmin:
            xmin = x
        if x > xmax:
            xmax = x
        if y < ymin:
            ymin = y
        if y > ymax:
            ymax = y
        if z < zmin:
            zmin = z
        if z > zmax:
            zmax = z
    sx = max(xmax - xmin, 1e-9)
    sy = max(ymax - ymin, 1e-9)
    sz = max(zmax - zmin, 1e-9)
    keyed: List[Tuple[int, int]] = []
    for idx, p in enumerate(positions):
        ix = clamp_int(int((p[0] - xmin) / sx * 1023.0), 0, 1023)
        iy = clamp_int(int((p[1] - ymin) / sy * 1023.0), 0, 1023)
        iz = clamp_int(int((p[2] - zmin) / sz * 1023.0), 0, 1023)
        keyed.append((morton_code_3d(ix, iy, iz), idx))
    keyed.sort(key=lambda t: t[0])
    return [idx for _, idx in keyed]


def block_rht_signs(block_idx: int, length: int = BLOCK_SIZE) -> List[float]:
    """Deterministic SplitMix64 Rademacher sign vector D_b in {-1, +1}^G."""
    signs: List[float] = []
    state = (block_idx * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    bits = 0
    for i in range(length):
        if (i & 63) == 0:
            state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            bits = z ^ (z >> 31)
        signs.append(1.0 if ((bits >> (i & 63)) & 1) else -1.0)
    return signs


def fwht_inplace(vec: List[float]) -> None:
    """In-place unnormalized Fast Walsh-Hadamard Transform."""
    n = len(vec)
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(i, i + h):
                a = vec[j]
                b = vec[j + h]
                vec[j] = a + b
                vec[j + h] = a - b
        h = step


def rht128_forward(vec: Sequence[float], block_idx: int, use_rht: bool = True) -> List[float]:
    if len(vec) != BLOCK_SIZE:
        raise ValueError(f"Expected length {BLOCK_SIZE}, got {len(vec)}")
    if not use_rht:
        return [float(v) for v in vec]
    signs = block_rht_signs(block_idx, BLOCK_SIZE)
    buf = [float(vec[i]) * signs[i] for i in range(BLOCK_SIZE)]
    fwht_inplace(buf)
    inv = _INV_SQRT_128
    return [v * inv for v in buf]


def rht128_inverse(vec: Sequence[float], block_idx: int, use_rht: bool = True) -> List[float]:
    if len(vec) != BLOCK_SIZE:
        raise ValueError(f"Expected length {BLOCK_SIZE}, got {len(vec)}")
    if not use_rht:
        return [float(v) for v in vec]
    buf = [float(v) for v in vec]
    fwht_inplace(buf)
    signs = block_rht_signs(block_idx, BLOCK_SIZE)
    inv = _INV_SQRT_128
    return [buf[i] * inv * signs[i] for i in range(BLOCK_SIZE)]


def _compute_scale(vals: Sequence[float], scale_mode: str) -> Tuple[float, int]:
    amax = 0.0
    for v in vals:
        av = abs(v)
        if av > amax:
            amax = av
    if amax <= 1e-30:
        return 0.0, 0
    raw_s = amax / 7.5
    if scale_mode == "e8m0":
        exp = clamp_int(int(math.ceil(math.log2(raw_s))), -126, 127)
        return float(math.ldexp(1.0, exp)), exp + 127
    if scale_mode == "fp16":
        u16 = float32_to_fp16_u16(raw_s)
        s = fp16_u16_to_float32(u16)
        if s < raw_s and (u16 & 0x7FFF) < 0x7BFF:
            u16 += 1
            s = fp16_u16_to_float32(u16)
        if s <= 0.0:
            s = raw_s
        return s, u16
    raise ValueError(f"Unsupported scale_mode: {scale_mode!r}")


def _decode_scale(code: int, scale_mode: str) -> float:
    if code == 0:
        return 0.0
    if scale_mode == "e8m0":
        return float(math.ldexp(1.0, code - 127))
    if scale_mode == "fp16":
        return fp16_u16_to_float32(code)
    raise ValueError(f"Unsupported scale_mode: {scale_mode!r}")


def _pack_nibbles_128(nibbles: Sequence[int]) -> bytes:
    out = bytearray(BLOCK_SIZE // 2)
    for i in range(0, BLOCK_SIZE, 2):
        out[i >> 1] = ((nibbles[i] & 0x0F) << 4) | (nibbles[i + 1] & 0x0F)
    return bytes(out)


def _unpack_nibbles_128(buf: bytes, offset: int = 0) -> List[int]:
    out = [0] * BLOCK_SIZE
    for i in range(BLOCK_SIZE // 2):
        b = buf[offset + i]
        out[i << 1] = (b >> 4) & 0x0F
        out[(i << 1) | 1] = b & 0x0F
    return out


def pack_block_channel(
    vals: Sequence[float],
    scale_mode: str = "fp16",
) -> Tuple[int, bytes, bytes, bytes]:
    """Encode 128 floats into (scale_code, p0_64B, p1_64B, p2_64B) Radix-16 bit-planes."""
    s, code = _compute_scale(vals, scale_mode)
    if s == 0.0:
        zeros = bytes(BLOCK_SIZE // 2)
        return 0, zeros, zeros, zeros
    inv_s = 1.0 / s
    n0 = [0] * BLOCK_SIZE
    n1 = [0] * BLOCK_SIZE
    n2 = [0] * BLOCK_SIZE
    for i in range(BLOCK_SIZE):
        u = vals[i] * inv_s
        q0 = clamp_int(int(math.floor(u)), -8, 7)
        r0 = u - q0
        if r0 < 0.0:
            r0 = 0.0
        elif r0 >= 1.0:
            r0 = 1.0 - 1e-12
        q1 = clamp_int(int(math.floor(16.0 * r0)), 0, 15)
        r1 = 16.0 * r0 - q1
        q2 = clamp_int(int(math.floor(16.0 * r1)), 0, 15)
        n0[i] = (q0 + 8) & 0x0F
        n1[i] = q1 & 0x0F
        n2[i] = q2 & 0x0F
    return code, _pack_nibbles_128(n0), _pack_nibbles_128(n1), _pack_nibbles_128(n2)


def decode_block_channel(
    scale_code: int,
    p0: bytes,
    p1: Optional[bytes],
    p2: Optional[bytes],
    num_planes: int,
    scale_mode: str = "fp16",
    p0_off: int = 0,
    p1_off: int = 0,
    p2_off: int = 0,
) -> List[float]:
    """Reconstruct 128 floats from S in {1, 2, 3} Radix-16 bit-planes."""
    s = _decode_scale(scale_code, scale_mode)
    if s == 0.0 or num_planes <= 0:
        return [0.0] * BLOCK_SIZE
    n0 = _unpack_nibbles_128(p0, p0_off)
    if num_planes == 1 or p1 is None:
        return [((n0[i] - 8) + 0.5) * s for i in range(BLOCK_SIZE)]
    n1 = _unpack_nibbles_128(p1, p1_off)
    if num_planes == 2 or p2 is None:
        return [((n0[i] - 8) + (n1[i] + 0.5) * 0.0625) * s for i in range(BLOCK_SIZE)]
    n2 = _unpack_nibbles_128(p2, p2_off)
    return [((n0[i] - 8) + n1[i] * 0.0625 + (n2[i] + 0.5) * (1.0 / 256.0)) * s for i in range(BLOCK_SIZE)]


# =============================================================================
# PILLAR 1: Gaze-Tracked Stereo Foveated Bit-Plane Scene & Rasterizer
# =============================================================================

@dataclass
class VRGaussianCloud:
    """Uncompressed 3D Gaussian VR scene (N primitives x 59 FP32 attributes)."""
    attrs: List[List[float]]

    @property
    def num_gaussians(self) -> int:
        return len(self.attrs)

    @property
    def fp32_nbytes(self) -> int:
        return self.num_gaussians * FP32_BYTES_PER_GAUSSIAN

    @property
    def fp16_nbytes(self) -> int:
        return self.num_gaussians * FP16_BYTES_PER_GAUSSIAN


@dataclass
class VRBlockDirectory:
    """Compact Structure-of-Arrays (SoA) per-block metadata directory (G=128)."""
    num_blocks: int
    num_channels: int
    scale_mode: str
    exp: List[List[int]]
    mean: List[List[float]]
    tier: List[int]
    ptr_p0: List[int]
    ptr_p1: List[int]
    ptr_p2: List[int]
    aabb_min: List[Tuple[float, float, float]]
    aabb_max: List[Tuple[float, float, float]]
    sub_sphere_center: List[List[Tuple[float, float, float]]]
    sub_sphere_radius: List[List[float]]
    max_opacity: List[float]
    app_energy: List[float]
    valid_count: List[int]

    @property
    def metadata_nbytes(self) -> int:
        scale_b = 1 if self.scale_mode == "e8m0" else 2
        per_block_exp = self.num_channels * scale_b
        per_block_mean = 3 * 4 + (self.num_channels - 3) * 2
        # tier(1B)+ptrs(12B)+aabb(12B)+4xFP16 bounding spheres(32B)+op(1B)+app(2B) = 60 B
        per_block_ctrl = 60
        return self.num_blocks * (per_block_exp + per_block_mean + per_block_ctrl)

    @property
    def per_block_meta_nbytes(self) -> int:
        scale_b = 1 if self.scale_mode == "e8m0" else 2
        return self.num_channels * scale_b + (3 * 4 + (self.num_channels - 3) * 2) + 60


@dataclass
class BitPlaneVRScene:
    """Single zero-duplication Morton-blocked RHT-128 Radix-16 VR scene.

    Shared across both stereo eyes. Foveated tier changes modify only SoA
    directory pointers/tiers in O(1) with zero payload copies.
    """
    num_gaussians: int
    num_blocks: int
    num_channels: int
    block_size: int
    scale_mode: str
    use_rht: bool
    morton_perm: List[int]
    directory: VRBlockDirectory
    plane0_arena: List[Optional[bytes]]
    plane1_arena: List[Optional[bytes]]
    plane2_arena: List[Optional[bytes]]
    backing_plane1: List[bytes]
    backing_plane2: List[bytes]
    free_p1_slots: List[int] = field(default_factory=list)
    free_p2_slots: List[int] = field(default_factory=list)
    payload_copy_bytes: int = 0  # Tracks payload bytes copied during LoD tier changes (always 0 on downgrades)
    rht_mode: str = "full"  # "full", "hybrid" (scalar ch 0..13, RHT ch 14..58), or "none"

    @property
    def slab_nbytes(self) -> int:
        return self.num_channels * (self.block_size // 2)  # 3776 B for C=59, G=128

    @property
    def pos_anchor_nbytes(self) -> int:
        return 3 * (self.block_size // 2)  # 192 B (1.5 B/primitive)

    def active_vram_bytes(self) -> int:
        d = self.directory
        live = (
            sum(1 for p in d.ptr_p0 if p >= 0)
            + sum(1 for p in d.ptr_p1 if p >= 0)
            + sum(1 for p in d.ptr_p2 if p >= 0)
        )
        return d.metadata_nbytes + live * self.slab_nbytes

    def downgrade_block_zero_copy(self, block_idx: int, target_tier: int) -> int:
        """O(1) zero-copy tier downgrade: detach Plane-2/Plane-1 slots with 0 payload copies."""
        d = self.directory
        reclaimed = 0
        if target_tier < TIER_PLANE012 and d.ptr_p2[block_idx] >= 0:
            slot = d.ptr_p2[block_idx]
            self.plane2_arena[slot] = None
            self.free_p2_slots.append(slot)
            d.ptr_p2[block_idx] = -1
            reclaimed += self.slab_nbytes
        if target_tier < TIER_PLANE01 and d.ptr_p1[block_idx] >= 0:
            slot = d.ptr_p1[block_idx]
            self.plane1_arena[slot] = None
            self.free_p1_slots.append(slot)
            d.ptr_p1[block_idx] = -1
            reclaimed += self.slab_nbytes
        d.tier[block_idx] = min(d.tier[block_idx], target_tier)
        return reclaimed

    def promote_block(self, block_idx: int, target_tier: int) -> int:
        """O(1) slot promotion from backing plane store."""
        d = self.directory
        fetched = 0
        if target_tier >= TIER_PLANE01 and d.ptr_p1[block_idx] < 0:
            slab = self.backing_plane1[block_idx]
            if self.free_p1_slots:
                slot = self.free_p1_slots.pop()
                self.plane1_arena[slot] = slab
            else:
                slot = len(self.plane1_arena)
                self.plane1_arena.append(slab)
            d.ptr_p1[block_idx] = slot
            fetched += self.slab_nbytes
        if target_tier >= TIER_PLANE012 and d.ptr_p2[block_idx] < 0:
            slab = self.backing_plane2[block_idx]
            if self.free_p2_slots:
                slot = self.free_p2_slots.pop()
                self.plane2_arena[slot] = slab
            else:
                slot = len(self.plane2_arena)
                self.plane2_arena.append(slab)
            d.ptr_p2[block_idx] = slot
            fetched += self.slab_nbytes
        d.tier[block_idx] = max(d.tier[block_idx], target_tier)
        return fetched


class BitPlaneVRCodec:
    """Morton-blocked RHT-128 Radix-16 encoder/decoder for stereo VR scenes."""

    def __init__(
        self,
        scale_mode: str = "fp16",
        use_rht: bool = True,
        morton_sort: bool = True,
        rht_mode: Optional[str] = None,
    ) -> None:
        if scale_mode not in ("e8m0", "fp16"):
            raise ValueError(f"Unsupported scale_mode: {scale_mode!r}")
        if rht_mode is None:
            rht_mode = "full" if use_rht else "none"
        if rht_mode not in ("full", "hybrid", "none"):
            raise ValueError(f"Unsupported rht_mode: {rht_mode!r}")
        self.scale_mode = scale_mode
        self.rht_mode = rht_mode
        self.use_rht = (rht_mode != "none")
        self.morton_sort = morton_sort

    def _channel_uses_rht(self, ch: int, rht_mode: str) -> bool:
        if rht_mode == "full":
            return True
        if rht_mode == "hybrid":
            return ch >= BASE_CHANNELS
        return False

    def encode(
        self,
        cloud: VRGaussianCloud,
        initial_tier: int = TIER_PLANE012,
    ) -> BitPlaneVRScene:
        rows = cloud.attrs
        n = len(rows)
        if n == 0:
            raise ValueError("Cannot encode empty VRGaussianCloud")
        if len(rows[0]) != NUM_CHANNELS:
            raise ValueError(f"Expected {NUM_CHANNELS} channels, got {len(rows[0])}")

        canon_rows: List[List[float]] = []
        for r in rows:
            cr = [float(x) for x in r]
            qw, qx, qy, qz = cr[6], cr[7], cr[8], cr[9]
            qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qn > 1e-12:
                inv = 1.0 / qn
                qw, qx, qy, qz = qw * inv, qx * inv, qy * inv, qz * inv
            else:
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
            if qw < 0.0 or (qw == 0.0 and (qx < 0.0 or (qx == 0.0 and (qy < 0.0 or (qy == 0.0 and qz < 0.0))))):
                qw, qx, qy, qz = -qw, -qx, -qy, -qz
            cr[6], cr[7], cr[8], cr[9] = qw, qx, qy, qz
            canon_rows.append(cr)

        perm = morton_sort_indices([[r[0], r[1], r[2]] for r in canon_rows]) if self.morton_sort else list(range(n))
        sorted_rows = [canon_rows[i] for i in perm]
        num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE

        exp_dir: List[List[int]] = []
        mean_dir: List[List[float]] = []
        aabb_min: List[Tuple[float, float, float]] = []
        aabb_max: List[Tuple[float, float, float]] = []
        sub_sphere_center: List[List[Tuple[float, float, float]]] = []
        sub_sphere_radius: List[List[float]] = []
        max_op: List[float] = []
        app_energy: List[float] = []
        valid_counts: List[int] = []

        p0_arena: List[Optional[bytes]] = []
        p1_backing: List[bytes] = []
        p2_backing: List[bytes] = []

        for b in range(num_blocks):
            start = b * BLOCK_SIZE
            end = min(n, start + BLOCK_SIZE)
            vcount = end - start
            valid_counts.append(vcount)
            blk = sorted_rows[start:end]

            aabb_min.append((min(r[0] for r in blk), min(r[1] for r in blk), min(r[2] for r in blk)))
            aabb_max.append((max(r[0] for r in blk), max(r[1] for r in blk), max(r[2] for r in blk)))
            max_op.append(max(sigmoid(r[10]) for r in blk))

            b_means = [0.0] * NUM_CHANNELS
            for ch in range(NUM_CHANNELS):
                mv = sum(r[ch] for r in blk) / float(vcount)
                if ch >= 3:
                    mv = fp16_u16_to_float32(float32_to_fp16_u16(mv))
                b_means[ch] = mv

            b_exps = [0] * NUM_CHANNELS
            slab_p0 = bytearray()
            slab_p1 = bytearray()
            slab_p2 = bytearray()
            sh_var_acc = 0.0
            rec_pos_geo8 = [[0.0, 0.0, 0.0] for _ in range(vcount)]
            rec_sc_max = [-10.0] * vcount

            for ch in range(NUM_CHANNELS):
                mu = b_means[ch]
                centered = [0.0] * BLOCK_SIZE
                for i in range(vcount):
                    centered[i] = blk[i][ch] - mu
                if ch >= 11:
                    sh_var_acc += sum(v * v for v in centered[:vcount])
                ch_rht = self._channel_uses_rht(ch, self.rht_mode)
                transformed = rht128_forward(centered, b, use_rht=ch_rht)
                sc_code, cp0, cp1, cp2 = pack_block_channel(transformed, self.scale_mode)
                b_exps[ch] = sc_code
                slab_p0.extend(cp0)
                slab_p1.extend(cp1)
                slab_p2.extend(cp2)
                # Track decoded 8-bit Geo8 positions and worst-case 4/8-bit scales for conservative sphere enclosure
                if ch < 3:
                    rec_t2 = decode_block_channel(sc_code, cp0, cp1, None, num_planes=2, scale_mode=self.scale_mode)
                    rec_c2 = rht128_inverse(rec_t2, b, use_rht=ch_rht)
                    for i in range(vcount):
                        rec_pos_geo8[i][ch] = rec_c2[i] + mu
                elif ch < 6:
                    rec_t1 = decode_block_channel(sc_code, cp0, None, None, num_planes=1, scale_mode=self.scale_mode)
                    rec_c1 = rht128_inverse(rec_t1, b, use_rht=ch_rht)
                    rec_t2 = decode_block_channel(sc_code, cp0, cp1, None, num_planes=2, scale_mode=self.scale_mode)
                    rec_c2 = rht128_inverse(rec_t2, b, use_rht=ch_rht)
                    for i in range(vcount):
                        s_hi = max(rec_c1[i] + mu, rec_c2[i] + mu)
                        if s_hi > rec_sc_max[i]:
                            rec_sc_max[i] = s_hi

            # 4 gap-cut outward-FP16-rounded conservative bounding spheres enclosing BOTH original 3-sigma
            # support AND decoded P0+Geo8 / P0+1 reconstructed support (zero extra directory bytes).
            sc_list: List[Tuple[float, float, float]] = []
            sr_list: List[float] = []
            if vcount <= 4:
                cuts = list(range(vcount + 1))
            else:
                jumps = []
                for k in range(vcount - 1):
                    dx = blk[k + 1][0] - blk[k][0]
                    dy = blk[k + 1][1] - blk[k][1]
                    dz = blk[k + 1][2] - blk[k][2]
                    jumps.append((dx * dx + dy * dy + dz * dz, k + 1))
                jumps.sort(key=lambda t: t[0], reverse=True)
                split_pts = sorted(t[1] for t in jumps[:3])
                cuts = [0] + split_pts + [vcount]
            for c_i in range(len(cuts) - 1):
                s0, s1 = cuts[c_i], cuts[c_i + 1]
                if s0 < s1:
                    x0 = min(blk[k][0] for k in range(s0, s1))
                    y0 = min(blk[k][1] for k in range(s0, s1))
                    z0 = min(blk[k][2] for k in range(s0, s1))
                    x1 = max(blk[k][0] for k in range(s0, s1))
                    y1 = max(blk[k][1] for k in range(s0, s1))
                    z1 = max(blk[k][2] for k in range(s0, s1))
                    cx_h = fp16_u16_to_float32(float32_to_fp16_u16(0.5 * (x0 + x1)))
                    cy_h = fp16_u16_to_float32(float32_to_fp16_u16(0.5 * (y0 + y1)))
                    cz_h = fp16_u16_to_float32(float32_to_fp16_u16(0.5 * (z0 + z1)))
                    r_exact = 0.0
                    for k in range(s0, s1):
                        r_k = blk[k]
                        rad_orig = 3.0 * math.exp(clamp_float(max(r_k[3], r_k[4], r_k[5]), -10.0, 1.0))
                        rad_rec = 3.0 * math.exp(clamp_float(max(r_k[3], r_k[4], r_k[5], rec_sc_max[k]), -10.0, 1.0))
                        d_orig = math.sqrt((r_k[0] - cx_h) ** 2 + (r_k[1] - cy_h) ** 2 + (r_k[2] - cz_h) ** 2) + rad_orig
                        rp = rec_pos_geo8[k]
                        d_rec = math.sqrt((rp[0] - cx_h) ** 2 + (rp[1] - cy_h) ** 2 + (rp[2] - cz_h) ** 2) + rad_rec
                        dist_k = max(d_orig, d_rec) + 1e-5
                        if dist_k > r_exact:
                            r_exact = dist_k
                    sc_list.append((cx_h, cy_h, cz_h))
                    sr_list.append(fp16_round_up_positive(r_exact))
            sub_sphere_center.append(sc_list)
            sub_sphere_radius.append(sr_list)

            exp_dir.append(b_exps)
            mean_dir.append(b_means)
            app_energy.append(math.sqrt(sh_var_acc / float(max(1, vcount * 48))))
            p0_arena.append(bytes(slab_p0))
            p1_backing.append(bytes(slab_p1))
            p2_backing.append(bytes(slab_p2))

        p1_arena: List[Optional[bytes]] = []
        p2_arena: List[Optional[bytes]] = []
        ptr_p0 = list(range(num_blocks))
        ptr_p1 = [-1] * num_blocks
        ptr_p2 = [-1] * num_blocks
        tiers = [TIER_PLANE0] * num_blocks
        if initial_tier >= TIER_PLANE01:
            p1_arena = [s for s in p1_backing]
            ptr_p1 = list(range(num_blocks))
            tiers = [TIER_PLANE01] * num_blocks
        if initial_tier >= TIER_PLANE012:
            p2_arena = [s for s in p2_backing]
            ptr_p2 = list(range(num_blocks))
            tiers = [TIER_PLANE012] * num_blocks

        directory = VRBlockDirectory(
            num_blocks=num_blocks,
            num_channels=NUM_CHANNELS,
            scale_mode=self.scale_mode,
            exp=exp_dir,
            mean=mean_dir,
            tier=tiers,
            ptr_p0=ptr_p0,
            ptr_p1=ptr_p1,
            ptr_p2=ptr_p2,
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            sub_sphere_center=sub_sphere_center,
            sub_sphere_radius=sub_sphere_radius,
            max_opacity=max_op,
            app_energy=app_energy,
            valid_count=valid_counts,
        )
        return BitPlaneVRScene(
            num_gaussians=n,
            num_blocks=num_blocks,
            num_channels=NUM_CHANNELS,
            block_size=BLOCK_SIZE,
            scale_mode=self.scale_mode,
            use_rht=self.use_rht,
            rht_mode=self.rht_mode,
            morton_perm=perm,
            directory=directory,
            plane0_arena=p0_arena,
            plane1_arena=p1_arena,
            plane2_arena=p2_arena,
            backing_plane1=p1_backing,
            backing_plane2=p2_backing,
        )

    def decode_block(
        self,
        scene: BitPlaneVRScene,
        block_idx: int,
        num_planes: Optional[int] = None,
        pos_p1_anchor: bool = False,
    ) -> List[List[float]]:
        d = scene.directory
        tier = d.tier[block_idx] if num_planes is None else num_planes
        vcount = d.valid_count[block_idx]
        if tier <= TIER_CULLED:
            return []
        s0_idx = d.ptr_p0[block_idx]
        p0_slab = scene.plane0_arena[s0_idx] if s0_idx >= 0 else None
        if p0_slab is None:
            return []
        need_p1 = (tier >= TIER_PLANE01) or pos_p1_anchor
        s1_idx = d.ptr_p1[block_idx]
        s2_idx = d.ptr_p2[block_idx]
        p1_slab = scene.plane1_arena[s1_idx] if (need_p1 and s1_idx >= 0) else (
            scene.backing_plane1[block_idx] if need_p1 else None
        )
        p2_slab = scene.plane2_arena[s2_idx] if (tier >= TIER_PLANE012 and s2_idx >= 0) else (
            scene.backing_plane2[block_idx] if tier >= TIER_PLANE012 else None
        )

        rows = [[0.0] * scene.num_channels for _ in range(vcount)]
        b_exps = d.exp[block_idx]
        b_means = d.mean[block_idx]
        stride = BLOCK_SIZE // 2
        for ch in range(scene.num_channels):
            off = ch * stride
            ch_planes = max(tier, TIER_PLANE01) if (pos_p1_anchor and ch < 3) else tier
            rec_t = decode_block_channel(
                b_exps[ch],
                p0_slab,
                p1_slab,
                p2_slab,
                num_planes=ch_planes,
                scale_mode=scene.scale_mode,
                p0_off=off,
                p1_off=off,
                p2_off=off,
            )
            ch_rht = self._channel_uses_rht(ch, scene.rht_mode)
            rec_c = rht128_inverse(rec_t, block_idx, use_rht=ch_rht)
            mu = b_means[ch]
            for i in range(vcount):
                rows[i][ch] = rec_c[i] + mu

        for i in range(vcount):
            qw, qx, qy, qz = rows[i][6], rows[i][7], rows[i][8], rows[i][9]
            qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qn > 1e-12:
                inv = 1.0 / qn
                rows[i][6], rows[i][7], rows[i][8], rows[i][9] = qw * inv, qx * inv, qy * inv, qz * inv
            else:
                rows[i][6], rows[i][7], rows[i][8], rows[i][9] = 1.0, 0.0, 0.0, 0.0
        return rows

    def decode_with_tiers(
        self,
        scene: BitPlaneVRScene,
        block_tiers: Optional[Sequence[int]] = None,
        pos_p1_anchor: bool = False,
    ) -> VRGaussianCloud:
        """Decode all visible blocks according to per-block foveated tiers."""
        out: List[List[float]] = []
        for b in range(scene.num_blocks):
            t = scene.directory.tier[b] if block_tiers is None else int(block_tiers[b])
            if t <= TIER_CULLED:
                continue
            out.extend(self.decode_block(scene, b, num_planes=t, pos_p1_anchor=pos_p1_anchor))
        return VRGaussianCloud(out)


def translate_block_spheres_conservative(
    scene: BitPlaneVRScene,
    block_idx: int,
    delta_xyz: Tuple[float, float, float],
) -> None:
    """Translate an object-aware block in-place with mandatory FP16 center-rounding radius inflation."""
    dx, dy, dz = delta_xyz
    d = scene.directory
    d.mean[block_idx][0] += dx
    d.mean[block_idx][1] += dy
    d.mean[block_idx][2] += dz
    new_centers: List[Tuple[float, float, float]] = []
    new_radii: List[float] = []
    for (cx, cy, cz), rad in zip(d.sub_sphere_center[block_idx], d.sub_sphere_radius[block_idx]):
        tx, ty, tz = cx + dx, cy + dy, cz + dz
        cx_h = fp16_u16_to_float32(float32_to_fp16_u16(tx))
        cy_h = fp16_u16_to_float32(float32_to_fp16_u16(ty))
        cz_h = fp16_u16_to_float32(float32_to_fp16_u16(tz))
        shift_err = math.sqrt((tx - cx_h) ** 2 + (ty - cy_h) ** 2 + (tz - cz_h) ** 2)
        new_centers.append((cx_h, cy_h, cz_h))
        new_radii.append(fp16_round_up_positive(rad + shift_err + 1e-5))
    d.sub_sphere_center[block_idx] = new_centers
    d.sub_sphere_radius[block_idx] = new_radii


def pack_block_wireless_layers(
    scene: BitPlaneVRScene,
    block_indices: Sequence[int],
    p2_block_indices: Optional[Sequence[int]] = None,
) -> Tuple[bytes, bytes, bytes]:
    """Pack self-contained wireless delta layers: Base P0+ (dir+P0+Geo8 = 4270 B/blk), Ref P1- (3584 B/blk), Ref P2 (3776 B/blk)."""
    base_p0_plus = bytearray()
    ref_p1_minus = bytearray()
    ref_p2 = bytearray()
    meta_b = scene.directory.per_block_meta_nbytes  # 302 B
    geo8_b = scene.pos_anchor_nbytes  # 192 B
    p2_set = set(block_indices if p2_block_indices is None else p2_block_indices)
    for b in block_indices:
        # Serialize deterministic per-block directory header (block_id, valid_count,
        # all C channel means [pos 0..2 FP32 + ch 3..C-1 FP16], and all C channel scales/exps)
        # + 3776 B P0 + 192 B Geo8 (first 192 B of P1)
        hdr = bytearray(meta_b)
        off = 0
        struct.pack_into("<IH", hdr, off, b, scene.directory.valid_count[b])
        off += 6
        means_b = scene.directory.mean[b]
        struct.pack_into("<fff", hdr, off, means_b[0], means_b[1], means_b[2])
        off += 12
        for c in range(3, scene.num_channels):
            struct.pack_into("<H", hdr, off, float32_to_fp16_u16(means_b[c]))
            off += 2
        exps_b = scene.directory.exp[b]
        if scene.scale_mode == "e8m0":
            for c in range(scene.num_channels):
                struct.pack_into("<b", hdr, off, int(exps_b[c]))
                off += 1
        else:
            for c in range(scene.num_channels):
                struct.pack_into("<H", hdr, off, int(exps_b[c]) & 0xFFFF)
                off += 2
        p0_slab = scene.plane0_arena[scene.directory.ptr_p0[b]]
        p1_slab = scene.backing_plane1[b]
        p2_slab = scene.backing_plane2[b]
        assert p0_slab is not None
        base_p0_plus.extend(hdr)
        base_p0_plus.extend(p0_slab)
        base_p0_plus.extend(p1_slab[:geo8_b])
        ref_p1_minus.extend(p1_slab[geo8_b:])
        if b in p2_set:
            ref_p2.extend(p2_slab)
    return bytes(base_p0_plus), bytes(ref_p1_minus), bytes(ref_p2)


@dataclass
class VRCamera:
    """Single-eye pinhole camera with +Z forward in camera coordinates."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R_cw: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]
    t_cw: Tuple[float, float, float]

    @staticmethod
    def look_at(
        eye: Sequence[float],
        target: Sequence[float],
        up: Sequence[float] = (0.0, 1.0, 0.0),
        width: int = 64,
        height: int = 64,
        fov_y_deg: float = 90.0,
        fov_x_deg: Optional[float] = None,
    ) -> "VRCamera":
        fx_v = target[0] - eye[0]
        fy_v = target[1] - eye[1]
        fz_v = target[2] - eye[2]
        fn = math.sqrt(fx_v * fx_v + fy_v * fy_v + fz_v * fz_v) + 1e-12
        zf = (fx_v / fn, fy_v / fn, fz_v / fn)

        rx = zf[1] * up[2] - zf[2] * up[1]
        ry = zf[2] * up[0] - zf[0] * up[2]
        rz = zf[0] * up[1] - zf[1] * up[0]
        rn = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-12
        xf = (rx / rn, ry / rn, rz / rn)

        yx = zf[1] * xf[2] - zf[2] * xf[1]
        yy = zf[2] * xf[0] - zf[0] * xf[2]
        yz = zf[0] * xf[1] - zf[1] * xf[0]
        yf = (yx, yy, yz)

        R = (xf, yf, zf)
        t = (
            -(R[0][0] * eye[0] + R[0][1] * eye[1] + R[0][2] * eye[2]),
            -(R[1][0] * eye[0] + R[1][1] * eye[1] + R[1][2] * eye[2]),
            -(R[2][0] * eye[0] + R[2][1] * eye[1] + R[2][2] * eye[2]),
        )
        fy = 0.5 * height / math.tan(0.5 * math.radians(fov_y_deg))
        if fov_x_deg is None:
            fx = fy
        else:
            fx = 0.5 * width / math.tan(0.5 * math.radians(fov_x_deg))
        return VRCamera(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=0.5 * width,
            cy=0.5 * height,
            R_cw=R,
            t_cw=t,
        )

    @property
    def center_world(self) -> Tuple[float, float, float]:
        R = self.R_cw
        t = self.t_cw
        return (
            -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
            -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
            -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]),
        )

    def world_to_cam(self, p: Sequence[float]) -> Tuple[float, float, float]:
        R = self.R_cw
        t = self.t_cw
        return (
            R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2] + t[0],
            R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2] + t[1],
            R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2] + t[2],
        )

    def pixel_ray_cam(self, x: float, y: float) -> Tuple[float, float, float]:
        dx = (x - self.cx) / self.fx
        dy = (y - self.cy) / self.fy
        dz = 1.0
        inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
        return (dx * inv, dy * inv, dz * inv)


@dataclass
class GazeState:
    """Binocular eye-tracking gaze state in head/camera frame."""
    yaw_deg: float = 0.0        # Horizontal gaze angle (+right, -left)
    pitch_deg: float = 0.0      # Vertical gaze angle (+down, -up)
    vergence_depth_m: float = 2.5
    saccade_vel_deg_s: float = 0.0

    def gaze_dir_cam(self) -> Tuple[float, float, float]:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cp = math.cos(pitch)
        dx = cp * math.sin(yaw)
        dy = math.sin(pitch)
        dz = cp * math.cos(yaw)
        inv = 1.0 / max(1e-12, math.sqrt(dx * dx + dy * dy + dz * dz))
        return (dx * inv, dy * inv, dz * inv)

    def fixation_point_eye(self, eye_offset_x: float) -> Tuple[float, float, float]:
        """Per-eye normalized gaze direction converging at `vergence_depth_m`."""
        gx, gy, gz = self.gaze_dir_cam()
        fx = gx * self.vergence_depth_m - eye_offset_x
        fy = gy * self.vergence_depth_m
        fz = gz * self.vergence_depth_m
        inv = 1.0 / max(1e-12, math.sqrt(fx * fx + fy * fy + fz * fz))
        return (fx * inv, fy * inv, fz * inv)


@dataclass
class StereoHMDConfig:
    """VR Headset stereo optics and foveation zone configuration."""
    ipd_m: float = 0.063
    eye_width: int = 64
    eye_height: int = 64
    fov_x_deg: float = 100.0
    fov_y_deg: float = 96.0
    refresh_hz: float = 120.0
    fovea_deg: float = 5.0
    parafovea_deg: float = 20.0
    near_plane: float = 0.1
    pos_p1_anchor_periphery: bool = False

    def build_stereo_cameras(
        self,
        head_pos: Sequence[float] = (0.0, 0.2, 3.2),
        head_target: Sequence[float] = (0.0, 0.0, 0.0),
        up: Sequence[float] = (0.0, 1.0, 0.0),
    ) -> Tuple[VRCamera, VRCamera]:
        """Construct left and right eye cameras offset by +/- IPD/2 along head right axis."""
        center = VRCamera.look_at(
            head_pos, head_target, up=up,
            width=self.eye_width, height=self.eye_height,
            fov_y_deg=self.fov_y_deg, fov_x_deg=self.fov_x_deg,
        )
        right = center.R_cw[0]
        half_ipd = 0.5 * self.ipd_m
        l_eye = (
            head_pos[0] - half_ipd * right[0],
            head_pos[1] - half_ipd * right[1],
            head_pos[2] - half_ipd * right[2],
        )
        r_eye = (
            head_pos[0] + half_ipd * right[0],
            head_pos[1] + half_ipd * right[1],
            head_pos[2] + half_ipd * right[2],
        )
        l_tgt = (
            head_target[0] - half_ipd * right[0],
            head_target[1] - half_ipd * right[1],
            head_target[2] - half_ipd * right[2],
        )
        r_tgt = (
            head_target[0] + half_ipd * right[0],
            head_target[1] + half_ipd * right[1],
            head_target[2] + half_ipd * right[2],
        )
        cam_l = VRCamera.look_at(
            l_eye, l_tgt, up=up,
            width=self.eye_width, height=self.eye_height,
            fov_y_deg=self.fov_y_deg, fov_x_deg=self.fov_x_deg,
        )
        cam_r = VRCamera.look_at(
            r_eye, r_tgt, up=up,
            width=self.eye_width, height=self.eye_height,
            fov_y_deg=self.fov_y_deg, fov_x_deg=self.fov_x_deg,
        )
        return cam_l, cam_r


def retinal_acuity_weight(ecc_deg: float, e2_deg: float = HVS_E2_DEG) -> float:
    """Cortical magnification perceptual sensitivity weight in (0, 1]."""
    val = 1.0 / (1.0 + max(0.0, ecc_deg) / e2_deg)
    return val * val


def eccentricity_to_plane_tier(
    ecc_deg: float,
    fovea_deg: float = 5.0,
    parafovea_deg: float = 20.0,
) -> int:
    """Map visual eccentricity (deg) to Radix-16 bit-plane tier S(theta) in {1, 2, 3}."""
    if ecc_deg <= fovea_deg:
        return TIER_PLANE012
    if ecc_deg <= parafovea_deg:
        return TIER_PLANE01
    return TIER_PLANE0


@dataclass
class FoveatedSlicingReport:
    """Per-frame stereo foveated bit-plane slicing telemetry."""
    block_tiers_left: List[int]
    block_tiers_right: List[int]
    block_tiers_shared: List[int]
    block_ecc_deg: List[float]
    block_priorities: List[float]
    counts_shared: Dict[str, int]
    stereo_bytes_read: int
    monolithic_fp16_stereo_bytes: int
    monolithic_fp32_stereo_bytes: int
    bw_reduction_vs_fp16: float
    bw_reduction_vs_fp32: float
    lod_memory_duplication_bytes: int  # Always 0 (single shared scene)
    update_elapsed_us: float


class StereoFoveatedSlicer:
    """Maps eye-tracked stereo gaze onto a single zero-duplication BitPlaneVRScene.

    Computes per-block angular eccentricity in both left and right eyes (accounting
    for block bounding sphere angular subtense so a block touching the fovea is
    never under-allocated), updates shared scene tiers in O(1) with zero LoD
    duplication, and computes exact stereo memory bandwidth savings.
    """

    def __init__(self, hmd: StereoHMDConfig) -> None:
        self.hmd = hmd

    def _eye_block_tier_and_ecc(
        self,
        scene: BitPlaneVRScene,
        cam: VRCamera,
        gaze_dir: Tuple[float, float, float],
        block_idx: int,
    ) -> Tuple[int, float, float]:
        d = scene.directory
        # Use exact block centroid (from SoA directory mean) to avoid empty AABB corner artifacts
        cx, cy, cz = d.mean[block_idx][0], d.mean[block_idx][1], d.mean[block_idx][2]
        bmin = d.aabb_min[block_idx]
        bmax = d.aabb_max[block_idx]
        dx = 0.5 * (bmax[0] - bmin[0])
        dy = 0.5 * (bmax[1] - bmin[1])
        dz = 0.5 * (bmax[2] - bmin[2])
        radius = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-4

        px, py, pz = cam.world_to_cam((cx, cy, cz))
        if pz + radius < self.hmd.near_plane:
            return TIER_CULLED, 180.0, 0.0

        z_eff = max(pz, self.hmd.near_plane)
        f_avg = 0.5 * (cam.fx + cam.fy)
        proj_r = f_avg * radius / max(pz - radius, self.hmd.near_plane)
        u = cam.fx * (px / z_eff) + cam.cx
        v = cam.fy * (py / z_eff) + cam.cy
        if u + proj_r < 0.0 or u - proj_r > cam.width or v + proj_r < 0.0 or v - proj_r > cam.height:
            return TIER_CULLED, 180.0, 0.0

        # Certified conservative angular eccentricity across 4 gap-cut outward-FP16-rounded
        # bounding spheres (including 3-sigma splat support). Every sphere is transformed rigidly
        # into camera space (preserving radius) and evaluated with the spherical triangle inequality
        # lower bound, eliminating false foveal or parafoveal downgrades across all gaze directions.
        min_ecc = 180.0
        any_visible = False
        max_proj_r = 1.0
        f_avg = 0.5 * (cam.fx + cam.fy)
        for c_w, r_w in zip(d.sub_sphere_center[block_idx], d.sub_sphere_radius[block_idx]):
            c_cam = cam.world_to_cam(c_w)
            if c_cam[2] + r_w < self.hmd.near_plane:
                continue
            z_eff = max(c_cam[2], self.hmd.near_plane)
            pr_sub = f_avg * r_w / max(c_cam[2] - r_w, self.hmd.near_plane)
            u_s = cam.fx * (c_cam[0] / z_eff) + cam.cx
            v_s = cam.fy * (c_cam[1] / z_eff) + cam.cy
            if (
                c_cam[2] - r_w >= self.hmd.near_plane
                and (u_s + pr_sub < 0.0 or u_s - pr_sub > cam.width or v_s + pr_sub < 0.0 or v_s - pr_sub > cam.height)
            ):
                continue
            any_visible = True
            if pr_sub > max_proj_r:
                max_proj_r = pr_sub
            ang = sphere_min_eccentricity_deg(c_cam, r_w, gaze_dir)
            if ang < min_ecc:
                min_ecc = ang
        if not any_visible:
            return TIER_CULLED, 180.0, 0.0
        eff_ecc = min_ecc
        tier = eccentricity_to_plane_tier(eff_ecc, self.hmd.fovea_deg, self.hmd.parafovea_deg)
        priority = (
            retinal_acuity_weight(eff_ecc)
            * d.max_opacity[block_idx]
            * max_proj_r
            * (1.0 + 4.0 * d.app_energy[block_idx])
        )
        return tier, eff_ecc, priority

    def slice_stereo_frame(
        self,
        scene: BitPlaneVRScene,
        cam_left: VRCamera,
        cam_right: VRCamera,
        gaze: GazeState,
        apply_zero_copy_update: bool = True,
    ) -> FoveatedSlicingReport:
        t0 = time.perf_counter()
        half_ipd = 0.5 * self.hmd.ipd_m
        g_left = gaze.fixation_point_eye(-half_ipd)
        g_right = gaze.fixation_point_eye(+half_ipd)

        m = scene.num_blocks
        tiers_l = [TIER_CULLED] * m
        tiers_r = [TIER_CULLED] * m
        tiers_shared = [TIER_CULLED] * m
        eccs = [180.0] * m
        prios = [0.0] * m

        slab_b = scene.slab_nbytes
        meta_b = scene.directory.per_block_meta_nbytes
        anchor_b = scene.pos_anchor_nbytes if self.hmd.pos_p1_anchor_periphery else 0

        stereo_bytes = 0
        mono_fp16_stereo = 0
        mono_fp32_stereo = 0

        for b in range(m):
            tl, el, pl = self._eye_block_tier_and_ecc(scene, cam_left, g_left, b)
            tr, er, pr = self._eye_block_tier_and_ecc(scene, cam_right, g_right, b)
            tiers_l[b] = tl
            tiers_r[b] = tr
            tiers_shared[b] = max(tl, tr)
            eccs[b] = min(el, er)
            prios[b] = max(pl, pr)

            vcount = scene.directory.valid_count[b]
            for t_eye in (tl, tr):
                if t_eye > TIER_CULLED:
                    extra_anchor = anchor_b if t_eye == TIER_PLANE0 else 0
                    stereo_bytes += meta_b + t_eye * slab_b + extra_anchor
                    mono_fp16_stereo += vcount * FP16_BYTES_PER_GAUSSIAN
                    mono_fp32_stereo += vcount * FP32_BYTES_PER_GAUSSIAN

        if apply_zero_copy_update:
            d = scene.directory
            for b in range(m):
                tgt = tiers_shared[b]
                if tgt < d.tier[b]:
                    scene.downgrade_block_zero_copy(b, tgt)
            for b in range(m):
                tgt = tiers_shared[b]
                if tgt > d.tier[b]:
                    scene.promote_block(b, tgt)

        elapsed_us = (time.perf_counter() - t0) * 1e6
        counts = {
            "culled": sum(1 for t in tiers_shared if t == TIER_CULLED),
            "plane0": sum(1 for t in tiers_shared if t == TIER_PLANE0),
            "plane01": sum(1 for t in tiers_shared if t == TIER_PLANE01),
            "plane012": sum(1 for t in tiers_shared if t == TIER_PLANE012),
        }
        return FoveatedSlicingReport(
            block_tiers_left=tiers_l,
            block_tiers_right=tiers_r,
            block_tiers_shared=tiers_shared,
            block_ecc_deg=eccs,
            block_priorities=prios,
            counts_shared=counts,
            stereo_bytes_read=stereo_bytes,
            monolithic_fp16_stereo_bytes=mono_fp16_stereo,
            monolithic_fp32_stereo_bytes=mono_fp32_stereo,
            bw_reduction_vs_fp16=mono_fp16_stereo / float(max(1, stereo_bytes)),
            bw_reduction_vs_fp32=mono_fp32_stereo / float(max(1, stereo_bytes)),
            lod_memory_duplication_bytes=0,
            update_elapsed_us=elapsed_us,
        )


# =============================================================================
# Stereo EWA-Splatting Rasterizer & Foveated Perceptual Quality Metrics
# =============================================================================

def eval_sh_deg3(
    sh_dc: Sequence[float],
    sh_ac: Sequence[float],
    dir_xyz: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    x, y, z = dir_xyz
    r = SH_C0 * sh_dc[0] + 0.5
    g = SH_C0 * sh_dc[1] + 0.5
    b = SH_C0 * sh_dc[2] + 0.5
    if len(sh_ac) >= 9:
        r += SH_C1 * (-y * sh_ac[0] + z * sh_ac[3] - x * sh_ac[6])
        g += SH_C1 * (-y * sh_ac[1] + z * sh_ac[4] - x * sh_ac[7])
        b += SH_C1 * (-y * sh_ac[2] + z * sh_ac[5] - x * sh_ac[8])
    if len(sh_ac) >= 24:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        b20, b21, b22, b23, b24 = (
            SH_C2[0] * xy,
            SH_C2[1] * yz,
            SH_C2[2] * (2.0 * zz - xx - yy),
            SH_C2[3] * xz,
            SH_C2[4] * (xx - yy),
        )
        r += b20 * sh_ac[9] + b21 * sh_ac[12] + b22 * sh_ac[15] + b23 * sh_ac[18] + b24 * sh_ac[21]
        g += b20 * sh_ac[10] + b21 * sh_ac[13] + b22 * sh_ac[16] + b23 * sh_ac[19] + b24 * sh_ac[22]
        b += b20 * sh_ac[11] + b21 * sh_ac[14] + b22 * sh_ac[17] + b23 * sh_ac[20] + b24 * sh_ac[23]
    if len(sh_ac) >= 45:
        xx, yy, zz = x * x, y * y, z * z
        b30 = SH_C3[0] * y * (3.0 * xx - yy)
        b31 = SH_C3[1] * x * y * z
        b32 = SH_C3[2] * y * (4.0 * zz - xx - yy)
        b33 = SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)
        b34 = SH_C3[4] * x * (4.0 * zz - xx - yy)
        b35 = SH_C3[5] * z * (xx - yy)
        b36 = SH_C3[6] * x * (xx - 3.0 * yy)
        r += (b30 * sh_ac[24] + b31 * sh_ac[27] + b32 * sh_ac[30] + b33 * sh_ac[33]
              + b34 * sh_ac[36] + b35 * sh_ac[39] + b36 * sh_ac[42])
        g += (b30 * sh_ac[25] + b31 * sh_ac[28] + b32 * sh_ac[31] + b33 * sh_ac[34]
              + b34 * sh_ac[37] + b35 * sh_ac[40] + b36 * sh_ac[43])
        b += (b30 * sh_ac[26] + b31 * sh_ac[29] + b32 * sh_ac[32] + b33 * sh_ac[35]
              + b34 * sh_ac[38] + b35 * sh_ac[41] + b36 * sh_ac[44])
    return (clamp_float(r, 0.0, 1.0), clamp_float(g, 0.0, 1.0), clamp_float(b, 0.0, 1.0))


def _quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> Tuple[Tuple[float, float, float], ...]:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) + 1e-12
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


class StereoFoveatedRasterizer:
    """Reference 16x16 tiled EWA-Splatting stereo rasterizer (pure Python)."""

    def __init__(
        self,
        tile_size: int = 16,
        bg_color: Tuple[float, float, float] = (0.04, 0.05, 0.08),
        low_pass_var: float = 0.3,
    ) -> None:
        self.tile_size = tile_size
        self.bg_color = bg_color
        self.low_pass_var = low_pass_var

    def render_eye(self, cloud: VRGaussianCloud, cam: VRCamera) -> List[List[Tuple[float, float, float]]]:
        W, H = cam.width, cam.height
        ts = self.tile_size
        ntx = (W + ts - 1) // ts
        nty = (H + ts - 1) // ts
        R_cw = cam.R_cw
        cam_c = cam.center_world

        splats: List[Tuple[float, float, float, float, float, float, float, float, float, float, int, int, int, int]] = []
        for row in cloud.attrs:
            px, py, pz = cam.world_to_cam((row[0], row[1], row[2]))
            if pz <= 0.1:
                continue
            inv_z = 1.0 / pz
            u = cam.fx * px * inv_z + cam.cx
            v = cam.fy * py * inv_z + cam.cy

            R_g = _quat_to_rotmat(row[6], row[7], row[8], row[9])
            sx = math.exp(clamp_float(row[3], -10.0, 4.0))
            sy = math.exp(clamp_float(row[4], -10.0, 4.0))
            sz = math.exp(clamp_float(row[5], -10.0, 4.0))

            m00 = (R_cw[0][0] * R_g[0][0] + R_cw[0][1] * R_g[1][0] + R_cw[0][2] * R_g[2][0]) * sx
            m01 = (R_cw[0][0] * R_g[0][1] + R_cw[0][1] * R_g[1][1] + R_cw[0][2] * R_g[2][1]) * sy
            m02 = (R_cw[0][0] * R_g[0][2] + R_cw[0][1] * R_g[1][2] + R_cw[0][2] * R_g[2][2]) * sz
            m10 = (R_cw[1][0] * R_g[0][0] + R_cw[1][1] * R_g[1][0] + R_cw[1][2] * R_g[2][0]) * sx
            m11 = (R_cw[1][0] * R_g[0][1] + R_cw[1][1] * R_g[1][1] + R_cw[1][2] * R_g[2][1]) * sy
            m12 = (R_cw[1][0] * R_g[0][2] + R_cw[1][1] * R_g[1][2] + R_cw[1][2] * R_g[2][2]) * sz
            m20 = (R_cw[2][0] * R_g[0][0] + R_cw[2][1] * R_g[1][0] + R_cw[2][2] * R_g[2][0]) * sx
            m21 = (R_cw[2][0] * R_g[0][1] + R_cw[2][1] * R_g[1][1] + R_cw[2][2] * R_g[2][1]) * sy
            m22 = (R_cw[2][0] * R_g[0][2] + R_cw[2][1] * R_g[1][2] + R_cw[2][2] * R_g[2][2]) * sz

            j00 = cam.fx * inv_z
            j02 = -cam.fx * px * inv_z * inv_z
            j11 = cam.fy * inv_z
            j12 = -cam.fy * py * inv_z * inv_z

            t00 = j00 * m00 + j02 * m20
            t01 = j00 * m01 + j02 * m21
            t02 = j00 * m02 + j02 * m22
            t10 = j11 * m10 + j12 * m20
            t11 = j11 * m11 + j12 * m21
            t12 = j11 * m12 + j12 * m22

            cov_a = t00 * t00 + t01 * t01 + t02 * t02 + self.low_pass_var
            cov_b = t00 * t10 + t01 * t11 + t02 * t12
            cov_c = t10 * t10 + t11 * t11 + t12 * t12 + self.low_pass_var
            det = cov_a * cov_c - cov_b * cov_b
            if det <= 1e-12:
                continue
            inv_det = 1.0 / det
            inv_a = cov_c * inv_det
            inv_b = -cov_b * inv_det
            inv_c = cov_a * inv_det

            mid = 0.5 * (cov_a + cov_c)
            lam_max = mid + math.sqrt(max(0.1, mid * mid - det))
            radius = min(int(math.ceil(3.0 * math.sqrt(lam_max))), max(W, H))
            if u + radius < 0 or u - radius >= W or v + radius < 0 or v - radius >= H:
                continue

            tx0 = clamp_int(int((u - radius) // ts), 0, ntx - 1)
            tx1 = clamp_int(int((u + radius) // ts), 0, ntx - 1)
            ty0 = clamp_int(int((v - radius) // ts), 0, nty - 1)
            ty1 = clamp_int(int((v + radius) // ts), 0, nty - 1)

            op = sigmoid(row[10])
            if op < (1.0 / 255.0):
                continue

            dx_v = row[0] - cam_c[0]
            dy_v = row[1] - cam_c[1]
            dz_v = row[2] - cam_c[2]
            dn = math.sqrt(dx_v * dx_v + dy_v * dy_v + dz_v * dz_v) + 1e-12
            cr, cg, cb = eval_sh_deg3(row[11:14], row[14:59], (dx_v / dn, dy_v / dn, dz_v / dn))
            splats.append((pz, u, v, inv_a, inv_b, inv_c, op, cr, cg, cb, tx0, tx1, ty0, ty1))

        splats.sort(key=lambda s: s[0])
        tiles: List[List[int]] = [[] for _ in range(ntx * nty)]
        for idx, s in enumerate(splats):
            for ty in range(s[12], s[13] + 1):
                base_t = ty * ntx
                for tx in range(s[10], s[11] + 1):
                    tiles[base_t + tx].append(idx)

        bg_r, bg_g, bg_b = self.bg_color
        img: List[List[Tuple[float, float, float]]] = [[(bg_r, bg_g, bg_b)] * W for _ in range(H)]
        for ty in range(nty):
            y0 = ty * ts
            y1 = min(H, y0 + ts)
            for tx in range(ntx):
                x0 = tx * ts
                x1 = min(W, x0 + ts)
                t_list = tiles[ty * ntx + tx]
                if not t_list:
                    continue
                for py_i in range(y0, y1):
                    yf = py_i + 0.5
                    row_out = img[py_i]
                    for px_i in range(x0, x1):
                        xf = px_i + 0.5
                        T = 1.0
                        ar = ag = ab = 0.0
                        for s_idx in t_list:
                            _, su, sv, ia, ib, ic, op, cr, cg, cb, _, _, _, _ = splats[s_idx]
                            du = xf - su
                            dv = yf - sv
                            power = -0.5 * (ia * du * du + 2.0 * ib * du * dv + ic * dv * dv)
                            if power > 0.0 or power < -8.0:
                                continue
                            alpha = min(0.99, op * math.exp(power))
                            if alpha < (1.0 / 255.0):
                                continue
                            w = T * alpha
                            ar += w * cr
                            ag += w * cg
                            ab += w * cb
                            T *= (1.0 - alpha)
                            if T < 1e-4:
                                break
                        row_out[px_i] = (
                            clamp_float(ar + T * bg_r, 0.0, 1.0),
                            clamp_float(ag + T * bg_g, 0.0, 1.0),
                            clamp_float(ab + T * bg_b, 0.0, 1.0),
                        )
        return img


def compute_psnr(
    img_a: Sequence[Sequence[Tuple[float, float, float]]],
    img_b: Sequence[Sequence[Tuple[float, float, float]]],
) -> float:
    h, w = len(img_a), len(img_a[0])
    mse = 0.0
    for y in range(h):
        ra, rb = img_a[y], img_b[y]
        for x in range(w):
            dr = ra[x][0] - rb[x][0]
            dg = ra[x][1] - rb[x][1]
            db = ra[x][2] - rb[x][2]
            mse += dr * dr + dg * dg + db * db
    mse /= float(max(1, h * w * 3))
    return 100.0 if mse <= 1e-15 else 10.0 * math.log10(1.0 / mse)


def compute_foveated_psnr(
    img_ref: Sequence[Sequence[Tuple[float, float, float]]],
    img_test: Sequence[Sequence[Tuple[float, float, float]]],
    cam: VRCamera,
    gaze_dir: Tuple[float, float, float],
    fovea_deg: float = 5.0,
    parafovea_deg: float = 20.0,
    e2_deg: float = HVS_E2_DEG,
) -> Dict[str, float]:
    """Compute uniform PSNR, cortical-magnification Foveated PSNR (F-PSNR), and zone PSNRs."""
    h, w = len(img_ref), len(img_ref[0])
    w_mse = 0.0
    w_sum = 0.0
    u_mse = 0.0
    z_mse = [0.0, 0.0, 0.0]  # fovea, parafovea, periphery
    z_cnt = [0, 0, 0]

    for y in range(h):
        ra, rb = img_ref[y], img_test[y]
        for x in range(w):
            rx, ry, rz = cam.pixel_ray_cam(x + 0.5, y + 0.5)
            cos_a = clamp_float(rx * gaze_dir[0] + ry * gaze_dir[1] + rz * gaze_dir[2], -1.0, 1.0)
            ecc = math.degrees(math.acos(cos_a))
            wt = retinal_acuity_weight(ecc, e2_deg=e2_deg)
            dr = ra[x][0] - rb[x][0]
            dg = ra[x][1] - rb[x][1]
            db = ra[x][2] - rb[x][2]
            err3 = (dr * dr + dg * dg + db * db) / 3.0
            u_mse += err3
            w_mse += wt * err3
            w_sum += wt
            if ecc <= fovea_deg:
                z_mse[0] += err3
                z_cnt[0] += 1
            elif ecc <= parafovea_deg:
                z_mse[1] += err3
                z_cnt[1] += 1
            else:
                z_mse[2] += err3
                z_cnt[2] += 1

    def _to_db(m_val: float) -> float:
        return 100.0 if m_val <= 1e-15 else 10.0 * math.log10(1.0 / m_val)

    return {
        "uniform_psnr_db": _to_db(u_mse / float(max(1, h * w))),
        "foveated_psnr_db": _to_db(w_mse / max(1e-12, w_sum)),
        "fovea_psnr_db": _to_db(z_mse[0] / float(max(1, z_cnt[0]))) if z_cnt[0] > 0 else 100.0,
        "parafovea_psnr_db": _to_db(z_mse[1] / float(max(1, z_cnt[1]))) if z_cnt[1] > 0 else 100.0,
        "periphery_psnr_db": _to_db(z_mse[2] / float(max(1, z_cnt[2]))) if z_cnt[2] > 0 else 100.0,
    }


def generate_vr_room_scene(
    num_gaussians: int = 1024,
    seed: int = 42,
    specular_spike_rate: float = 0.10,
) -> VRGaussianCloud:
    """Generate a wide-FoV (100x96 deg) VR room scene with focal, parafoveal, and peripheral zones."""
    state = (seed * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF

    def _rand() -> float:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return ((state >> 11) & ((1 << 53) - 1)) / float(1 << 53)

    def _randn() -> float:
        u1 = max(1e-12, _rand())
        u2 = _rand()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    # Head sits near (0, 0.2, 3.2) looking toward (0, 0, 0) (-Z direction).
    # Populate spatially coherent object clusters matching realistic HMD viewport angular area:
    #   ~10% foveal hero object (<= 5 deg), ~18% parafoveal mid-ring objects (9-18 deg),
    #   ~72% wide-angle peripheral walls/surround clusters (25-46 deg).
    rows: List[List[float]] = []
    n_fovea = max(BLOCK_SIZE, int(round(num_gaussians * 0.10))) if num_gaussians >= 512 else max(1, int(round(num_gaussians * 0.12)))
    n_para = max(1, int(round(num_gaussians * 0.18)))
    # Pre-place cluster centers so each Morton block stays spatially coherent
    para_centers = [
        (0.68, 0.15, 0.35),
        (-0.68, 0.15, 0.35),
        (0.05, 0.72, 0.30),
        (0.05, -0.58, 0.30),
    ]
    periph_centers = [
        (2.05, 1.05, 0.75),
        (-2.05, 1.05, 0.75),
        (2.05, -1.05, 0.75),
        (-2.05, -1.05, 0.75),
        (2.55, 0.10, 1.05),
        (-2.55, 0.10, 1.05),
        (0.10, 1.85, 0.95),
        (0.10, -1.65, 0.95),
    ]
    for idx in range(num_gaussians):
        if idx < n_fovea:
            # Crisp central hero sculpture inside +/- 3.8 deg around (0.04, 0.06, 0.25)
            theta = 2.0 * math.pi * _rand()
            phi = math.acos(2.0 * _rand() - 1.0)
            rad = 0.13 + 0.025 * math.sin(5.0 * theta) * math.cos(3.0 * phi)
            x = 0.04 + rad * math.sin(phi) * math.cos(theta)
            y = 0.06 + rad * math.cos(phi)
            z = 0.25 + rad * math.sin(phi) * math.sin(theta)
            br = 0.58 + 0.30 * math.sin(3.0 * theta)
            bg = 0.46 + 0.34 * math.cos(2.0 * phi)
            bb = 0.52 + 0.28 * math.sin(theta + phi)
            s_base = -3.2
        elif idx < n_fovea + n_para:
            # Parafoveal object clusters (~12-16 deg eccentricity)
            cx0, cy0, cz0 = para_centers[(idx - n_fovea) % len(para_centers)]
            x = cx0 + 0.16 * (_rand() - 0.5)
            y = cy0 + 0.16 * (_rand() - 0.5)
            z = cz0 + 0.16 * (_rand() - 0.5)
            br = 0.42 + 0.32 * (0.5 + 0.5 * math.sin(3.0 * x))
            bg = 0.48 + 0.28 * (0.5 + 0.5 * math.cos(2.0 * y))
            bb = 0.55 + 0.25 * (0.5 + 0.5 * math.sin(x + y))
            s_base = -2.85
        else:
            # Wide-angle peripheral room surround clusters (28-45 deg eccentricity)
            cx0, cy0, cz0 = periph_centers[(idx - n_fovea - n_para) % len(periph_centers)]
            x = cx0 + 0.28 * (_rand() - 0.5)
            y = cy0 + 0.28 * (_rand() - 0.5)
            z = cz0 + 0.28 * (_rand() - 0.5)
            br = 0.32 + 0.28 * (0.5 + 0.5 * math.sin(1.8 * x))
            bg = 0.36 + 0.26 * (0.5 + 0.5 * math.cos(1.6 * y))
            bb = 0.44 + 0.24 * (0.5 + 0.5 * math.sin(x - y))
            s_base = -2.65

        sx = s_base + 0.14 * _randn()
        sy = s_base + 0.14 * _randn()
        sz = s_base + 0.14 * _randn()

        qw, qx, qy, qz = _randn(), _randn(), _randn(), _randn()
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) + 1e-12
        qw, qx, qy, qz = qw / qn, qx / qn, qy / qn, qz / qn
        if qw < 0.0:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz

        op_logit = 1.0 + 0.9 * _randn()
        dc0 = (br - 0.5) / SH_C0
        dc1 = (bg - 0.5) / SH_C0
        dc2 = (bb - 0.5) / SH_C0

        sh_ac = [0.0] * 45
        for k in range(45):
            deg_decay = 0.14 if k < 9 else (0.06 if k < 24 else 0.03)
            v = deg_decay * _randn()
            if _rand() < specular_spike_rate and k < 9:
                v += (0.85 if _rand() < 0.5 else -0.85)
            sh_ac[k] = v

        rows.append([x, y, z, sx, sy, sz, qw, qx, qy, qz, op_logit, dc0, dc1, dc2] + sh_ac)
    return VRGaussianCloud(rows)


# =============================================================================
# PILLAR 2: Anytime Hard-Deadline 90 Hz / 120 Hz VR Frame Scheduler (Theorem 1)
# =============================================================================

@dataclass
class FrameBudgetConfig:
    """Hardware timing model for hard-deadline stereo VR rendering."""
    refresh_hz: float = 120.0          # 120 Hz -> 8.333 ms, 90 Hz -> 11.111 ms
    reproj_guard_ms: float = 0.60      # Late-latch async timewarp + display scanout guard
    ctrl_overhead_ms: float = 0.25     # Pose/gaze read + O(1) block culling & slicing
    # Per-block stereo decode + raster cost (calibrated for modeled standalone-HMD):
    # Stage 0 includes Base P0 (0.36 ms/1k) + Geo8 peripheral anchor (0.018 ms/1k) = 0.378 ms/1k;
    # Stage 1/2 P1- covers remaining 56 channels (0.502 ms/1k) so P0+Geo8+P1- = 0.880 ms/1k unchanged.
    p0_ms_per_1k_blocks: float = 0.36
    geo8_ms_per_1k_blocks: float = 0.018
    p1_ms_per_1k_blocks: float = 0.502
    p2_ms_per_1k_blocks: float = 0.68
    monolithic_fp16_ms_per_1k_blocks: float = 2.45  # Non-interruptible monolithic FP16 stereo pass
    monolithic_vq_ms_per_1k_blocks: float = 2.15    # Non-interruptible VQ codebook lookup + stereo pass

    @property
    def frame_deadline_ms(self) -> float:
        return 1000.0 / self.refresh_hz

    @property
    def render_budget_ms(self) -> float:
        return max(0.1, self.frame_deadline_ms - self.reproj_guard_ms - self.ctrl_overhead_ms)


@dataclass
class FrameScheduleResult:
    """Outcome of a single anytime hard-deadline VR frame schedule."""
    frame_deadline_ms: float
    render_budget_ms: float
    total_frame_ms: float
    p0_elapsed_ms: float
    p1_elapsed_ms: float
    p2_elapsed_ms: float
    missed_deadline: bool
    p0_completed_frac: float
    p1_completed_frac: float
    p2_completed_frac: float
    fovea_tier_achieved_frac: float
    scheduled_tiers: List[int]
    monolithic_fp16_ms: float
    monolithic_fp16_missed: bool
    monolithic_vq_ms: float
    monolithic_vq_missed: bool


class AnytimeVRDeadlineScheduler:
    """Prefix-monotone anytime hard-deadline stereo VR scheduler.

    Execution contract (Conditional Anytime Deadline-Feasibility Lemma):
      1. Mandatory Pass: Completes Plane-0 across 100% of visible stereo blocks.
         Whenever `ctrl + saccade_max + WCET_P0(M_vis) + reproj <= T_frame`,
         every frame commits on time with 100% stereo viewport coverage.
      2. Progressive Plane-1 Pass: Refines blocks with desired tier >= 2 in
         strictly lexicographic zone-first order (all foveal blocks ahead of
         parafoveal blocks) until budget exhaustion.
      3. Progressive Plane-2 Pass: Refines foveal blocks (desired tier == 3)
         in descending perceptual priority until `t_deadline - t_reproj`.
    """

    def __init__(self, config: Optional[FrameBudgetConfig] = None) -> None:
        self.cfg = config or FrameBudgetConfig()

    def worst_case_p0_ms(self, num_visible_blocks: int, load_multiplier: float = 1.0) -> float:
        eff_blocks = num_visible_blocks * load_multiplier
        return (eff_blocks / 1000.0) * (self.cfg.p0_ms_per_1k_blocks + self.cfg.geo8_ms_per_1k_blocks)

    def theorem1_sufficient_condition(self, max_visible_blocks: int, max_burst_mult: float = 5.0) -> Dict[str, Any]:
        """Verify analytical Theorem 1 zero-deadline-miss sufficiency bound."""
        t_p0_max = self.worst_case_p0_ms(max_visible_blocks, max_burst_mult)
        t_base_total = self.cfg.ctrl_overhead_ms + t_p0_max + self.cfg.reproj_guard_ms
        margin_ms = self.cfg.frame_deadline_ms - t_base_total
        return {
            "holds": margin_ms >= 0.0,
            "frame_deadline_ms": self.cfg.frame_deadline_ms,
            "worst_case_p0_ms": t_p0_max,
            "worst_case_total_base_ms": t_base_total,
            "safety_margin_ms": margin_ms,
        }

    def schedule_frame(
        self,
        desired_tiers: Sequence[int],
        priorities: Sequence[float],
        load_multiplier: float = 1.0,
        saccade_penalty_ms: float = 0.0,
        block_scale_factor: float = 1.0,
    ) -> FrameScheduleResult:
        """Run exact prefix-monotone scheduling for one stereo VR frame.

        `block_scale_factor` scales small-scene block counts up to realistic
        production VR scenes (e.g., 128K-512K primitives -> 1000-4000 blocks)
        while preserving exact per-block priority ordering.
        """
        cfg = self.cfg
        m = len(desired_tiers)
        vis_blocks = [b for b in range(m) if desired_tiers[b] > TIER_CULLED]
        n_vis = len(vis_blocks)
        eff_unit = (load_multiplier * block_scale_factor) / 1000.0

        budget = cfg.render_budget_ms - saccade_penalty_ms
        scheduled = [TIER_CULLED] * m

        # Stage 0: Mandatory Base P0+Geo8 across 100% of visible blocks
        p0_ms = n_vis * eff_unit * (cfg.p0_ms_per_1k_blocks + cfg.geo8_ms_per_1k_blocks)
        for b in vis_blocks:
            scheduled[b] = TIER_PLANE0
        elapsed = p0_ms

        # Stage 1a: Foveal Plane-1- refinement (strict barrier: if fovea P1 cannot finish, halt!)
        fovea_blocks = [b for b in vis_blocks if desired_tiers[b] >= TIER_PLANE012]
        fovea_blocks.sort(key=lambda b: (priorities[b], -b), reverse=True)
        para_blocks = [b for b in vis_blocks if desired_tiers[b] == TIER_PLANE01]
        para_blocks.sort(key=lambda b: (priorities[b], -b), reverse=True)
        cost_p1 = eff_unit * cfg.p1_ms_per_1k_blocks
        cost_p2 = eff_unit * cfg.p2_ms_per_1k_blocks
        p1_done = 0
        p1_ms = 0.0
        fov_p1_complete = True
        for b in fovea_blocks:
            if elapsed + cost_p1 <= budget:
                scheduled[b] = TIER_PLANE01
                elapsed += cost_p1
                p1_ms += cost_p1
                p1_done += 1
            else:
                fov_p1_complete = False
                break

        # Stage 1b: Foveal Plane-2 refinement (strict barrier: runs only if Stage 1a completed;
        # Stage 2 runs ONLY if Stage 1b completed all foveal blocks!)
        p2_done = 0
        p2_ms = 0.0
        fov_p2_complete = fov_p1_complete
        if fov_p1_complete:
            for b in fovea_blocks:
                if elapsed + cost_p2 <= budget:
                    scheduled[b] = TIER_PLANE012
                    elapsed += cost_p2
                    p2_ms += cost_p2
                    p2_done += 1
                else:
                    fov_p2_complete = False
                    break

        # Stage 2: Parafoveal Plane-1- refinement ONLY after 100% of foveal P1+P2 completes
        if fov_p2_complete:
            for b in para_blocks:
                if elapsed + cost_p1 <= budget:
                    scheduled[b] = TIER_PLANE01
                    elapsed += cost_p1
                    p1_ms += cost_p1
                    p1_done += 1
                else:
                    break

        p1_candidates = fovea_blocks + para_blocks

        total_ms = cfg.ctrl_overhead_ms + saccade_penalty_ms + elapsed + cfg.reproj_guard_ms
        missed = total_ms > cfg.frame_deadline_ms + 1e-9

        # Monolithic baselines (must process all visible blocks non-interruptibly)
        mono_fp16_ms = (
            cfg.ctrl_overhead_ms
            + saccade_penalty_ms
            + n_vis * eff_unit * cfg.monolithic_fp16_ms_per_1k_blocks
            + cfg.reproj_guard_ms
        )
        mono_vq_ms = (
            cfg.ctrl_overhead_ms
            + saccade_penalty_ms
            + n_vis * eff_unit * cfg.monolithic_vq_ms_per_1k_blocks
            + cfg.reproj_guard_ms
        )

        fovea_req = [b for b in vis_blocks if desired_tiers[b] == TIER_PLANE012]
        fovea_ok = sum(1 for b in fovea_req if scheduled[b] == TIER_PLANE012)
        p1_total_req = len(p1_candidates)
        p2_total_req = len([b for b in vis_blocks if desired_tiers[b] >= TIER_PLANE012])

        return FrameScheduleResult(
            frame_deadline_ms=cfg.frame_deadline_ms,
            render_budget_ms=cfg.render_budget_ms,
            total_frame_ms=total_ms,
            p0_elapsed_ms=p0_ms,
            p1_elapsed_ms=p1_ms,
            p2_elapsed_ms=p2_ms,
            missed_deadline=missed,
            p0_completed_frac=1.0 if n_vis > 0 else 1.0,
            p1_completed_frac=(p1_done / float(p1_total_req)) if p1_total_req > 0 else 1.0,
            p2_completed_frac=(p2_done / float(p2_total_req)) if p2_total_req > 0 else 1.0,
            fovea_tier_achieved_frac=(fovea_ok / float(len(fovea_req))) if fovea_req else 1.0,
            scheduled_tiers=scheduled,
            monolithic_fp16_ms=mono_fp16_ms,
            monolithic_fp16_missed=mono_fp16_ms > cfg.frame_deadline_ms,
            monolithic_vq_ms=mono_vq_ms,
            monolithic_vq_missed=mono_vq_ms > cfg.frame_deadline_ms,
        )


# =============================================================================
# PILLAR 3: Wireless Wi-Fi 6E/7 GF(256) Bit-Plane PET Stereo Streaming
# =============================================================================

class GF256CauchyMDS:
    """Systematic Cauchy MDS erasure codec over GF(2^8) (primitive poly 0x11D)."""

    def __init__(self) -> None:
        exp = [0] * 512
        log = [0] * 256
        x = 1
        for i in range(255):
            exp[i] = x
            log[x] = i
            x <<= 1
            if x & 0x100:
                x ^= 0x11D
        for i in range(255, 512):
            exp[i] = exp[i - 255]

        mul_lut = [[0] * 256 for _ in range(256)]
        inv_lut = [0] * 256
        for a in range(1, 256):
            inv_lut[a] = exp[255 - log[a]]
            row = mul_lut[a]
            la = log[a]
            for b in range(1, 256):
                row[b] = exp[la + log[b]]
        self.exp = exp
        self.log = log
        self.mul_lut = mul_lut
        self.inv_lut = inv_lut

    def _inv_matrix(self, mat: List[List[int]]) -> List[List[int]]:
        d = len(mat)
        aug = [list(mat[i]) + [1 if i == j else 0 for j in range(d)] for i in range(d)]
        for col in range(d):
            piv = -1
            for r in range(col, d):
                if aug[r][col] != 0:
                    piv = r
                    break
            if piv < 0:
                raise ValueError("Singular matrix over GF(256)")
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
            inv_p = self.inv_lut[aug[col][col]]
            mul_inv = self.mul_lut[inv_p]
            piv_row = [mul_inv[v] for v in aug[col]]
            aug[col] = piv_row
            for r in range(d):
                if r != col and aug[r][col] != 0:
                    mul_f = self.mul_lut[aug[r][col]]
                    row_r = aug[r]
                    aug[r] = [row_r[c] ^ mul_f[piv_row[c]] for c in range(2 * d)]
        return [row[d:] for row in aug]

    def encode(self, src_pkts: Sequence[bytes], n_total: int) -> List[bytes]:
        k_src = len(src_pkts)
        if k_src == 0:
            return []
        pkt_len = len(src_pkts[0])
        if n_total > 255 or n_total < k_src:
            raise ValueError(f"Invalid MDS parameters: K={k_src}, N={n_total}")
        out = [bytes(p) for p in src_pkts]
        for xi in range(k_src, n_total):
            acc = bytearray(pkt_len)
            for j in range(k_src):
                mul_row = self.mul_lut[self.inv_lut[xi ^ j]]
                src_j = src_pkts[j]
                for idx in range(pkt_len):
                    acc[idx] ^= mul_row[src_j[idx]]
            out.append(bytes(acc))
        return out

    def decode(
        self,
        rx_buf: Sequence[bytes],
        present_mask: Sequence[bool],
        k_src: int,
    ) -> Tuple[bool, List[bytes]]:
        n_total = len(rx_buf)
        pkt_len = len(rx_buf[0]) if n_total > 0 else 0
        missing = [j for j in range(k_src) if not present_mask[j]]
        if not missing:
            return True, [bytes(rx_buf[j]) for j in range(k_src)]
        avail_par = [xi for xi in range(k_src, n_total) if present_mask[xi]]
        d = len(missing)
        if len(avail_par) < d:
            return False, []
        chosen_par = avail_par[:d]
        rx_src = [j for j in range(k_src) if present_mask[j]]

        rhs: List[bytearray] = []
        sub_mat = [[0] * d for _ in range(d)]
        for r_idx, xi in enumerate(chosen_par):
            acc = bytearray(rx_buf[xi])
            for j in rx_src:
                mul_row = self.mul_lut[self.inv_lut[xi ^ j]]
                src_j = rx_buf[j]
                for idx in range(pkt_len):
                    acc[idx] ^= mul_row[src_j[idx]]
            rhs.append(acc)
            for c_idx, m_j in enumerate(missing):
                sub_mat[r_idx][c_idx] = self.inv_lut[xi ^ m_j]

        inv_sub = self._inv_matrix(sub_mat)
        out = [bytes(rx_buf[j]) for j in range(k_src)]
        for c_idx, m_j in enumerate(missing):
            acc = bytearray(pkt_len)
            for r_idx in range(d):
                coeff = inv_sub[c_idx][r_idx]
                if coeff != 0:
                    mul_row = self.mul_lut[coeff]
                    rhs_r = rhs[r_idx]
                    for idx in range(pkt_len):
                        acc[idx] ^= mul_row[rhs_r[idx]]
            out[m_j] = bytes(acc)
        return True, out


class WiFiGilbertElliottChannel:
    """Two-state Gilbert-Elliott burst erasure channel for Wi-Fi 6E/7 PCVR/Cloud-VR."""

    def __init__(self, loss_prob: float, mean_burst: float = 6.0, seed: int = 42) -> None:
        self.loss_prob = clamp_float(loss_prob, 0.0, 0.95)
        self.mean_burst = max(1.0, float(mean_burst))
        self.rng = random.Random(seed)
        if self.loss_prob <= 0.0:
            self.p_bg, self.p_gb, self.in_bad = 1.0, 0.0, False
        else:
            self.p_bg = 1.0 / self.mean_burst
            self.p_gb = min(1.0, self.loss_prob / (self.mean_burst * (1.0 - self.loss_prob)))
            self.in_bad = self.rng.random() < self.loss_prob

    def next_drop(self) -> bool:
        if self.loss_prob <= 0.0:
            return False
        dropped = self.in_bad
        if self.in_bad:
            if self.rng.random() < self.p_bg:
                self.in_bad = False
        else:
            if self.rng.random() < self.p_gb:
                self.in_bad = True
        return dropped


@dataclass
class WirelessPETConfig:
    """Unequal Error Protection (UEP) protection budgets for Wi-Fi 6E/7 VR streaming."""
    p0_erasure_budget: float = 0.50   # Rate-1/2 GF(256) MDS: protects Plane-0 across 35%+ GE bursts
    p1_erasure_budget: float = 0.28   # Protects Plane-1 reliably up to >=20% burst loss
    p2_erasure_budget: float = 0.08   # Protects Plane-2 reliably up to >=5% burst loss
    monolithic_fec_budget: float = 0.12  # Typical fixed-rate FEC for monolithic wireless VR
    packet_payload_bytes: int = 128   # Fixed payload length per coded symbol
    max_k_per_stripe: int = 112       # Balanced GF(256) stripes (N <= 255 even at 50% parity)


@dataclass
class WirelessVRFrameOutcome:
    """Result of transmitting a stereo VR frame over a lossy wireless channel."""
    p0_recovered: bool
    p1_recovered: bool
    p2_recovered: bool
    p0_bit_errors: int
    p1_bit_errors: int
    p2_bit_errors: int
    effective_tier_delivered: int
    frame_frozen: bool
    monolithic_frame_frozen: bool
    monolithic_matched_eep_frozen: bool
    layered_matched_eep_frozen: bool
    layered_matched_eep_tier: int
    actual_loss_rate: float
    tx_packets_pet: int
    tx_packets_monolithic: int
    tx_packets_matched_eep: int
    tx_packets_layered_eep: int
    pet_aggregate_redundancy_frac: float


class WirelessVRPETStreamer:
    """GF(256) Bit-Plane PET Unequal Error Protection streamer for wireless VR."""

    def __init__(
        self,
        cfg: Optional[WirelessPETConfig] = None,
        codec: Optional[GF256CauchyMDS] = None,
    ) -> None:
        self.cfg = cfg or WirelessPETConfig()
        self.codec = codec or GF256CauchyMDS()

    @staticmethod
    def _chunk_bytes(raw: bytes, pkt_len: int) -> List[bytes]:
        if not raw:
            return [bytes(pkt_len)]
        n_pkts = (len(raw) + pkt_len - 1) // pkt_len
        out: List[bytes] = []
        for i in range(n_pkts):
            chunk = raw[i * pkt_len : (i + 1) * pkt_len]
            if len(chunk) < pkt_len:
                chunk = chunk + bytes(pkt_len - len(chunk))
            out.append(chunk)
        return out

    def _encode_tier_stripes(
        self,
        raw: bytes,
        erasure_budget: float,
    ) -> List[Tuple[int, int, List[bytes], List[bytes]]]:
        """Split raw payload into balanced equal-sized GF(256) stripes (no tiny tail stripe)."""
        pkts = self._chunk_bytes(raw, self.cfg.packet_payload_bytes)
        total_k = len(pkts)
        max_k_safe = min(
            self.cfg.max_k_per_stripe,
            max(1, int(math.floor(255.0 * max(0.05, 1.0 - erasure_budget)))),
        )
        n_stripes = max(1, (total_k + max_k_safe - 1) // max_k_safe)
        base_k = total_k // n_stripes
        rem = total_k % n_stripes

        stripes: List[Tuple[int, int, List[bytes], List[bytes]]] = []
        cursor = 0
        for si in range(n_stripes):
            k = base_k + (1 if si < rem else 0)
            src = pkts[cursor : cursor + k]
            cursor += k
            n_tot = min(255, max(k + 1, int(math.ceil(k / max(0.05, 1.0 - erasure_budget)))))
            coded = self.codec.encode(src, n_total=n_tot)
            stripes.append((k, n_tot, src, coded))
        return stripes

    @staticmethod
    def _count_bit_errors(orig: Sequence[bytes], rec: Sequence[bytes]) -> int:
        if len(orig) != len(rec):
            return sum(len(p) * 8 for p in orig)
        errs = 0
        for a, b in zip(orig, rec):
            for x, y in zip(a, b):
                v = x ^ y
                if v:
                    errs += bin(v).count("1")
        return errs

    def transmit_frame(
        self,
        p0_bytes: bytes,
        p1_bytes: bytes,
        p2_bytes: bytes,
        channel: WiFiGilbertElliottChannel,
        interleave_bursts: bool = True,
        paired_baselines: bool = True,
    ) -> WirelessVRFrameOutcome:
        """Encode P0/P1/P2 with UEP Cauchy MDS, transmit over Wi-Fi GE channel, and compare matched baselines.

        When `paired_baselines=True`, all schemes (UEP PET, Layered Matched-Byte EEP,
        Monolithic Matched-Byte EEP, and Fixed-FEC 12%) observe the exact same Gilbert-Elliott
        channel RNG initial state per frame for statistically paired comparisons.
        """
        s0 = self._encode_tier_stripes(p0_bytes, self.cfg.p0_erasure_budget)
        s1 = self._encode_tier_stripes(p1_bytes, self.cfg.p1_erasure_budget)
        s2 = self._encode_tier_stripes(p2_bytes, self.cfg.p2_erasure_budget)

        saved_rng_state = channel.rng.getstate() if paired_baselines else None
        saved_in_bad = channel.in_bad

        def _reset_ch() -> None:
            if saved_rng_state is not None:
                channel.rng.setstate(saved_rng_state)
                channel.in_bad = saved_in_bad

        # Build per-plane intra-stripe interleaved transmission schedule (spreads Wi-Fi bursts across stripes)
        def _run_tier(
            stripes: List[Tuple[int, int, List[bytes], List[bytes]]]
        ) -> Tuple[bool, int, int, int]:
            masks = [[False] * n_t for _, n_t, _, _ in stripes]
            tx_cnt = 0
            drop_cnt = 0
            if interleave_bursts:
                max_n = max(n_t for _, n_t, _, _ in stripes)
                for sym in range(max_n):
                    for si, (_, n_t, _, _) in enumerate(stripes):
                        if sym < n_t:
                            tx_cnt += 1
                            if channel.next_drop():
                                drop_cnt += 1
                            else:
                                masks[si][sym] = True
            else:
                for si, (_, n_t, _, _) in enumerate(stripes):
                    for sym in range(n_t):
                        tx_cnt += 1
                        if channel.next_drop():
                            drop_cnt += 1
                        else:
                            masks[si][sym] = True

            all_ok = True
            bit_errs = 0
            pkt_len = self.cfg.packet_payload_bytes
            for si, (k, n_t, src, coded) in enumerate(stripes):
                rx = [coded[idx] if masks[si][idx] else bytes(pkt_len) for idx in range(n_t)]
                ok, rec = self.codec.decode(rx, masks[si], k_src=k)
                if not ok:
                    all_ok = False
                    bit_errs += sum(len(p) * 8 for p in src)
                else:
                    bit_errs += self._count_bit_errors(src, rec)
            return all_ok, bit_errs, tx_cnt, drop_cnt

        ok0, err0, tx0, dr0 = _run_tier(s0)
        ok1, err1, tx1, dr1 = _run_tier(s1)
        ok2, err2, tx2, dr2 = _run_tier(s2)

        total_src_pkts = sum(k for k, _, _, _ in s0) + sum(k for k, _, _, _ in s1) + sum(k for k, _, _, _ in s2)
        total_tx = tx0 + tx1 + tx2
        matched_erasure_budget = clamp_float(1.0 - (total_src_pkts / float(max(1, total_tx))), 0.02, 0.90)

        # Baseline A: Monolithic fixed-rate FEC (12% erasure budget)
        _reset_ch()
        mono_raw = p0_bytes + p1_bytes + p2_bytes
        s_mono = self._encode_tier_stripes(mono_raw, self.cfg.monolithic_fec_budget)
        mono_ok, _, tx_mono, _ = _run_tier(s_mono)

        # Baseline B: Monolithic Matched-Coded-Byte EEP (all-or-nothing equal protection)
        _reset_ch()
        s_eep = self._encode_tier_stripes(mono_raw, matched_erasure_budget)
        eep_ok, _, tx_eep, _ = _run_tier(s_eep)

        # Baseline C: Layered Matched-Coded-Byte EEP (independently decodable planes, equal protection)
        _reset_ch()
        sl0 = self._encode_tier_stripes(p0_bytes, matched_erasure_budget)
        sl1 = self._encode_tier_stripes(p1_bytes, matched_erasure_budget)
        sl2 = self._encode_tier_stripes(p2_bytes, matched_erasure_budget)
        lok0, _, ltx0, _ = _run_tier(sl0)
        lok1, _, ltx1, _ = _run_tier(sl1)
        lok2, _, ltx2, _ = _run_tier(sl2)
        tx_lay_eep = ltx0 + ltx1 + ltx2
        if not lok0:
            lay_tier = TIER_CULLED
        elif not lok1:
            lay_tier = TIER_PLANE0
        elif not lok2:
            lay_tier = TIER_PLANE01
        else:
            lay_tier = TIER_PLANE012

        if not ok0:
            eff_tier = TIER_CULLED
        elif not ok1:
            eff_tier = TIER_PLANE0
        elif not ok2:
            eff_tier = TIER_PLANE01
        else:
            eff_tier = TIER_PLANE012

        total_dr = dr0 + dr1 + dr2
        agg_redundancy = (total_tx - total_src_pkts) / float(max(1, total_src_pkts))
        return WirelessVRFrameOutcome(
            p0_recovered=ok0,
            p1_recovered=ok1,
            p2_recovered=ok2,
            p0_bit_errors=err0,
            p1_bit_errors=err1,
            p2_bit_errors=err2,
            effective_tier_delivered=eff_tier,
            frame_frozen=(not ok0),
            monolithic_frame_frozen=(not mono_ok),
            monolithic_matched_eep_frozen=(not eep_ok),
            layered_matched_eep_frozen=(not lok0),
            layered_matched_eep_tier=lay_tier,
            actual_loss_rate=total_dr / float(max(1, total_tx)),
            tx_packets_pet=total_tx,
            tx_packets_monolithic=tx_mono,
            tx_packets_matched_eep=tx_eep,
            tx_packets_layered_eep=tx_lay_eep,
            pet_aggregate_redundancy_frac=agg_redundancy,
        )


# =============================================================================
# PILLAR 4: Cross-Device Q32.32 Exact-Integer Multi-User VR Physics
# =============================================================================

def q32_from_float(x: float) -> int:
    """Convert float to signed Q32.32 fixed-point int64."""
    val = int(round(float(x) * float(Q32_ONE)))
    if val < INT64_MIN or val > INT64_MAX:
        raise OverflowError(f"Q32 overflow: {x}")
    return val


def q32_to_float(q: int) -> float:
    return float(q) / float(Q32_ONE)


def q32_mul(a: int, b: int) -> int:
    """Exact Q32.32 fixed-point multiply with canonical round-half-up (int128 -> int64)."""
    prod = int(a) * int(b)
    if prod >= 0:
        res = (prod + Q32_HALF) >> Q32_SHIFT
    else:
        res = -(((-prod) + Q32_HALF) >> Q32_SHIFT)
    return clamp_int(res, INT64_MIN, INT64_MAX)


def q32_div(a: int, b: int) -> int:
    """Exact Q32.32 fixed-point division (round-toward-zero / canonical sign)."""
    if b == 0:
        raise ZeroDivisionError("Q32 division by zero")
    neg = (a < 0) ^ (b < 0)
    num = (abs(int(a)) << Q32_SHIFT) + (abs(int(b)) >> 1)
    q = num // abs(int(b))
    res = -q if neg else q
    return clamp_int(res, INT64_MIN, INT64_MAX)


def q32_sqrt(a: int) -> int:
    """Exact bitwise-deterministic Q32.32 square root using integer `math.isqrt`."""
    if a <= 0:
        return 0
    return math.isqrt(int(a) << Q32_SHIFT)


def check_q24_safe_domain(
    positions: Sequence[Sequence[float]],
    velocities: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Verify whether 3D positions & velocities satisfy signed-int64 Q24.24 overflow-free bounds."""
    max_coord = 0.0
    max_disp = 0.0
    pos_finite = True
    n = len(positions)
    for i in range(n):
        for c in range(3):
            v = float(positions[i][c])
            if not math.isfinite(v):
                pos_finite = False
                continue
            ac = abs(v)
            if ac > max_coord:
                max_coord = ac
        for j in range(i + 1, n):
            for c in range(3):
                vi, vj = float(positions[i][c]), float(positions[j][c])
                if not (math.isfinite(vi) and math.isfinite(vj)):
                    pos_finite = False
                    continue
                dc = abs(vj - vi)
                if dc > max_disp:
                    max_disp = dc
    max_vel = 0.0
    max_rel_vel = 0.0
    vel_finite = True
    if velocities is not None:
        for i in range(len(velocities)):
            for c in range(3):
                v = float(velocities[i][c])
                if not math.isfinite(v):
                    vel_finite = False
                    continue
                av = abs(v)
                if av > max_vel:
                    max_vel = av
            for j in range(i + 1, len(velocities)):
                for c in range(3):
                    vi, vj = float(velocities[i][c]), float(velocities[j][c])
                    if not (math.isfinite(vi) and math.isfinite(vj)):
                        vel_finite = False
                        continue
                    dv = abs(vj - vi)
                    if dv > max_rel_vel:
                        max_rel_vel = dv
    return {
        "coord_safe": pos_finite and (max_coord <= Q24_SAFE_COORD_M),
        "disp_safe": pos_finite and (max_disp <= Q24_SAFE_DISP_M),
        "vel_safe": vel_finite and (max_vel <= Q24_SAFE_VEL_M_S),
        "rel_vel_safe": vel_finite and (max_rel_vel <= (2.0 * Q24_SAFE_VEL_M_S)),
        "max_abs_coord_m": max_coord,
        "max_abs_disp_m": max_disp,
        "max_abs_vel_m_s": max_vel,
        "max_abs_rel_vel_m_s": max_rel_vel,
        "coord_limit_m": Q24_SAFE_COORD_M,
        "disp_limit_m": Q24_SAFE_DISP_M,
        "vel_limit_m_s": Q24_SAFE_VEL_M_S,
    }


@dataclass
class Q32RigidBody:
    """Exact Q32.32 VR rigid body state (position, velocity, radius, inverse mass)."""
    body_id: int
    px: int
    py: int
    pz: int
    vx: int
    vy: int
    vz: int
    radius: int
    inv_mass: int
    restitution: int


@dataclass
class Q32SpringTether:
    """Exact Q32.32 spring-damper tether connecting two bodies."""
    body_a: int
    body_b: int
    rest_len: int
    stiffness: int
    damping: int


@dataclass
class Q32HandGrabInput:
    """Deterministic multi-user VR hand-controller interaction packet."""
    user_id: int
    target_body_id: int
    hx: int
    hy: int
    hz: int
    pull_stiffness: int
    pull_damping: int


class DeterministicQ32VRPhysics:
    """Cross-device bitwise-deterministic multi-user VR physics world (`Q32 int64`).

    Guarantees 0-bit divergence across ARM64, x86-64, and GPU nodes regardless
    of force-accumulation iteration order (integer addition is strictly
    associative and commutative!) and eliminates FMA / libm drift.
    """

    def __init__(
        self,
        bodies: Sequence[Q32RigidBody],
        springs: Sequence[Q32SpringTether] = (),
        dt_sec: float = 1.0 / 120.0,
        gravity_y: float = -9.81,
        room_half_extent: float = 3.0,
    ) -> None:
        self.bodies: List[Q32RigidBody] = [
            Q32RigidBody(
                b.body_id, b.px, b.py, b.pz, b.vx, b.vy, b.vz, b.radius, b.inv_mass, b.restitution
            )
            for b in bodies
        ]
        self.springs: List[Q32SpringTether] = list(springs)
        self.dt = q32_from_float(dt_sec)
        self.gravity_y = q32_from_float(gravity_y)
        self.room_half = q32_from_float(room_half_extent)
        self.damping_factor = q32_from_float(0.9985)
        self.tick = 0

    def clone(self) -> "DeterministicQ32VRPhysics":
        w = DeterministicQ32VRPhysics(
            self.bodies,
            self.springs,
            dt_sec=q32_to_float(self.dt),
            gravity_y=q32_to_float(self.gravity_y),
            room_half_extent=q32_to_float(self.room_half),
        )
        w.dt = self.dt
        w.gravity_y = self.gravity_y
        w.room_half = self.room_half
        w.damping_factor = self.damping_factor
        w.tick = self.tick
        return w

    def step(
        self,
        hand_inputs: Sequence[Q32HandGrabInput] = (),
        force_order: str = "forward",
        rng_seed: int = 0,
    ) -> None:
        """Advance physics by 1 tick.

        `force_order` in {'forward', 'reverse', 'shuffled'} simulates distinct
        multi-core / heterogeneous device scheduling orders; exact integer
        accumulation guarantees bitwise identical state across all orders!
        """
        n = len(self.bodies)
        fx = [0] * n
        fy = [0] * n
        fz = [0] * n

        # Build list of spring + hand force contributions (independent of order via associative int add)
        spring_indices = list(range(len(self.springs)))
        hand_indices = list(range(len(hand_inputs)))
        if force_order == "reverse":
            spring_indices.reverse()
            hand_indices.reverse()
        elif force_order == "shuffled":
            r = random.Random(rng_seed + self.tick)
            r.shuffle(spring_indices)
            r.shuffle(hand_indices)

        for si in spring_indices:
            sp = self.springs[si]
            ba = self.bodies[sp.body_a]
            bb = self.bodies[sp.body_b]
            dx = bb.px - ba.px
            dy = bb.py - ba.py
            dz = bb.pz - ba.pz
            dist_sq = q32_mul(dx, dx) + q32_mul(dy, dy) + q32_mul(dz, dz)
            dist = q32_sqrt(dist_sq)
            if dist > 4096:  # > ~1e-6 m
                nx = q32_div(dx, dist)
                ny = q32_div(dy, dist)
                nz = q32_div(dz, dist)
                stretch = dist - sp.rest_len
                rvx = bb.vx - ba.vx
                rvy = bb.vy - ba.vy
                rvz = bb.vz - ba.vz
                rel_v = q32_mul(rvx, nx) + q32_mul(rvy, ny) + q32_mul(rvz, nz)
                f_mag = q32_mul(sp.stiffness, stretch) + q32_mul(sp.damping, rel_v)
                sfx = q32_mul(f_mag, nx)
                sfy = q32_mul(f_mag, ny)
                sfz = q32_mul(f_mag, nz)
                fx[sp.body_a] += sfx
                fy[sp.body_a] += sfy
                fz[sp.body_a] += sfz
                fx[sp.body_b] -= sfx
                fy[sp.body_b] -= sfy
                fz[sp.body_b] -= sfz

        for hi in hand_indices:
            inp = hand_inputs[hi]
            idx = inp.target_body_id
            if 0 <= idx < n:
                b = self.bodies[idx]
                fx[idx] += q32_mul(inp.pull_stiffness, inp.hx - b.px) - q32_mul(inp.pull_damping, b.vx)
                fy[idx] += q32_mul(inp.pull_stiffness, inp.hy - b.py) - q32_mul(inp.pull_damping, b.vy)
                fz[idx] += q32_mul(inp.pull_stiffness, inp.hz - b.pz) - q32_mul(inp.pull_damping, b.vz)

        # Symplectic Euler integration in exact Q32.32
        for i, b in enumerate(self.bodies):
            if b.inv_mass == 0:
                continue
            ax = q32_mul(fx[i], b.inv_mass)
            ay = q32_mul(fy[i], b.inv_mass) + self.gravity_y
            az = q32_mul(fz[i], b.inv_mass)
            b.vx = q32_mul(b.vx + q32_mul(ax, self.dt), self.damping_factor)
            b.vy = q32_mul(b.vy + q32_mul(ay, self.dt), self.damping_factor)
            b.vz = q32_mul(b.vz + q32_mul(az, self.dt), self.damping_factor)
            b.px += q32_mul(b.vx, self.dt)
            b.py += q32_mul(b.vy, self.dt)
            b.pz += q32_mul(b.vz, self.dt)

            # Room boundary collisions (floor y=0, ceiling y=2*room_half, x/z in [-room_half, room_half])
            floor_y = b.radius
            ceil_y = (self.room_half << 1) - b.radius
            lo_xz = -self.room_half + b.radius
            hi_xz = self.room_half - b.radius
            if b.py < floor_y:
                b.py = floor_y
                if b.vy < 0:
                    b.vy = -q32_mul(b.vy, b.restitution)
            elif b.py > ceil_y:
                b.py = ceil_y
                if b.vy > 0:
                    b.vy = -q32_mul(b.vy, b.restitution)
            if b.px < lo_xz:
                b.px = lo_xz
                if b.vx < 0:
                    b.vx = -q32_mul(b.vx, b.restitution)
            elif b.px > hi_xz:
                b.px = hi_xz
                if b.vx > 0:
                    b.vx = -q32_mul(b.vx, b.restitution)
            if b.pz < lo_xz:
                b.pz = lo_xz
                if b.vz < 0:
                    b.vz = -q32_mul(b.vz, b.restitution)
            elif b.pz > hi_xz:
                b.pz = hi_xz
                if b.vz > 0:
                    b.vz = -q32_mul(b.vz, b.restitution)

        # Pairwise sphere-sphere impulse resolution in canonical (i < j) order
        for i in range(n):
            ba = self.bodies[i]
            for j in range(i + 1, n):
                bb = self.bodies[j]
                inv_m_sum = ba.inv_mass + bb.inv_mass
                if inv_m_sum == 0:
                    continue
                dx = bb.px - ba.px
                dy = bb.py - ba.py
                dz = bb.pz - ba.pz
                min_d = ba.radius + bb.radius
                dist_sq = q32_mul(dx, dx) + q32_mul(dy, dy) + q32_mul(dz, dz)
                min_d_sq = q32_mul(min_d, min_d)
                if dist_sq < min_d_sq and dist_sq > 4096:
                    dist = q32_sqrt(dist_sq)
                    nx = q32_div(dx, dist)
                    ny = q32_div(dy, dist)
                    nz = q32_div(dz, dist)
                    pen = min_d - dist
                    # Positional correction
                    corr_a = q32_div(q32_mul(pen, ba.inv_mass), inv_m_sum)
                    corr_b = pen - corr_a
                    ba.px -= q32_mul(corr_a, nx)
                    ba.py -= q32_mul(corr_a, ny)
                    ba.pz -= q32_mul(corr_a, nz)
                    bb.px += q32_mul(corr_b, nx)
                    bb.py += q32_mul(corr_b, ny)
                    bb.pz += q32_mul(corr_b, nz)
                    # Velocity impulse
                    rvx = bb.vx - ba.vx
                    rvy = bb.vy - ba.vy
                    rvz = bb.vz - ba.vz
                    vn = q32_mul(rvx, nx) + q32_mul(rvy, ny) + q32_mul(rvz, nz)
                    if vn < 0:
                        e_rest = min(ba.restitution, bb.restitution)
                        j_imp = q32_div(-q32_mul(Q32_ONE + e_rest, vn), inv_m_sum)
                        ix = q32_mul(j_imp, nx)
                        iy = q32_mul(j_imp, ny)
                        iz = q32_mul(j_imp, nz)
                        ba.vx -= q32_mul(ix, ba.inv_mass)
                        ba.vy -= q32_mul(iy, ba.inv_mass)
                        ba.vz -= q32_mul(iz, ba.inv_mass)
                        bb.vx += q32_mul(ix, bb.inv_mass)
                        bb.vy += q32_mul(iy, bb.inv_mass)
                        bb.vz += q32_mul(iz, bb.inv_mass)

        self.tick += 1

    def pack_state_bytes(self) -> bytes:
        buf = bytearray()
        for b in self.bodies:
            buf.extend(struct.pack("<qqqqqq", b.px, b.py, b.pz, b.vx, b.vy, b.vz))
        return bytes(buf)

    def state_sha256(self) -> str:
        return hashlib.sha256(self.pack_state_bytes()).hexdigest()

    def bit_diffs_vs(self, other: "DeterministicQ32VRPhysics") -> int:
        a = self.pack_state_bytes()
        b = other.pack_state_bytes()
        diffs = 0
        for x, y in zip(a, b):
            v = x ^ y
            if v:
                diffs += bin(v).count("1")
        return diffs


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


class Float32VRPhysicsBaseline:
    """Standard IEEE-754 FP32 VR physics baseline (demonstrates cross-device drift)."""

    def __init__(
        self,
        q32_world: DeterministicQ32VRPhysics,
        fma_bias_ulp: int = 0,
    ) -> None:
        self.bodies = [
            [
                _f32(q32_to_float(b.px)),
                _f32(q32_to_float(b.py)),
                _f32(q32_to_float(b.pz)),
                _f32(q32_to_float(b.vx)),
                _f32(q32_to_float(b.vy)),
                _f32(q32_to_float(b.vz)),
                _f32(q32_to_float(b.radius)),
                _f32(q32_to_float(b.inv_mass)),
                _f32(q32_to_float(b.restitution)),
            ]
            for b in q32_world.bodies
        ]
        self.springs = [
            (
                sp.body_a,
                sp.body_b,
                _f32(q32_to_float(sp.rest_len)),
                _f32(q32_to_float(sp.stiffness)),
                _f32(q32_to_float(sp.damping)),
            )
            for sp in q32_world.springs
        ]
        self.dt = _f32(q32_to_float(q32_world.dt))
        self.gy = _f32(q32_to_float(q32_world.gravity_y))
        self.room_half = _f32(q32_to_float(q32_world.room_half))
        self.damp = _f32(q32_to_float(q32_world.damping_factor))
        self.fma_bias_ulp = fma_bias_ulp
        self.tick = 0

    def _f32_op(self, val: float) -> float:
        r = _f32(val)
        if self.fma_bias_ulp != 0 and r != 0.0:
            bits = struct.unpack("<I", struct.pack("<f", r))[0]
            bits = (bits + self.fma_bias_ulp) & 0xFFFFFFFF
            r = struct.unpack("<f", struct.pack("<I", bits))[0]
        return r

    def step(
        self,
        hand_inputs: Sequence[Q32HandGrabInput] = (),
        force_order: str = "forward",
        rng_seed: int = 0,
    ) -> None:
        n = len(self.bodies)
        fx = [0.0] * n
        fy = [0.0] * n
        fz = [0.0] * n

        sp_idx = list(range(len(self.springs)))
        h_idx = list(range(len(hand_inputs)))
        if force_order == "reverse":
            sp_idx.reverse()
            h_idx.reverse()
        elif force_order == "shuffled":
            r = random.Random(rng_seed + self.tick)
            r.shuffle(sp_idx)
            r.shuffle(h_idx)

        for si in sp_idx:
            ia, ib, rlen, kst, kd = self.springs[si]
            ba, bb = self.bodies[ia], self.bodies[ib]
            dx = _f32(bb[0] - ba[0])
            dy = _f32(bb[1] - ba[1])
            dz = _f32(bb[2] - ba[2])
            dist = self._f32_op(math.sqrt(max(0.0, _f32(dx * dx + dy * dy + dz * dz))))
            if dist > 1e-6:
                nx, ny, nz = _f32(dx / dist), _f32(dy / dist), _f32(dz / dist)
                stretch = _f32(dist - rlen)
                rel_v = _f32((bb[3] - ba[3]) * nx + (bb[4] - ba[4]) * ny + (bb[5] - ba[5]) * nz)
                fm = self._f32_op(kst * stretch + kd * rel_v)
                sfx, sfy, sfz = _f32(fm * nx), _f32(fm * ny), _f32(fm * nz)
                fx[ia] = _f32(fx[ia] + sfx)
                fy[ia] = _f32(fy[ia] + sfy)
                fz[ia] = _f32(fz[ia] + sfz)
                fx[ib] = _f32(fx[ib] - sfx)
                fy[ib] = _f32(fy[ib] - sfy)
                fz[ib] = _f32(fz[ib] - sfz)

        for hi in h_idx:
            inp = hand_inputs[hi]
            idx = inp.target_body_id
            if 0 <= idx < n:
                b = self.bodies[idx]
                ks = _f32(q32_to_float(inp.pull_stiffness))
                kd = _f32(q32_to_float(inp.pull_damping))
                hx, hy, hz = _f32(q32_to_float(inp.hx)), _f32(q32_to_float(inp.hy)), _f32(q32_to_float(inp.hz))
                fx[idx] = _f32(fx[idx] + self._f32_op(ks * (hx - b[0]) - kd * b[3]))
                fy[idx] = _f32(fy[idx] + self._f32_op(ks * (hy - b[1]) - kd * b[4]))
                fz[idx] = _f32(fz[idx] + self._f32_op(ks * (hz - b[2]) - kd * b[5]))

        for i, b in enumerate(self.bodies):
            if b[7] == 0.0:
                continue
            ax = _f32(fx[i] * b[7])
            ay = _f32(fy[i] * b[7] + self.gy)
            az = _f32(fz[i] * b[7])
            b[3] = self._f32_op(_f32(b[3] + ax * self.dt) * self.damp)
            b[4] = self._f32_op(_f32(b[4] + ay * self.dt) * self.damp)
            b[5] = self._f32_op(_f32(b[5] + az * self.dt) * self.damp)
            b[0] = _f32(b[0] + b[3] * self.dt)
            b[1] = _f32(b[1] + b[4] * self.dt)
            b[2] = _f32(b[2] + b[5] * self.dt)

            rad, rest = b[6], b[8]
            if b[1] < rad:
                b[1] = rad
                if b[4] < 0.0:
                    b[4] = _f32(-b[4] * rest)
            elif b[1] > 2.0 * self.room_half - rad:
                b[1] = _f32(2.0 * self.room_half - rad)
                if b[4] > 0.0:
                    b[4] = _f32(-b[4] * rest)
            lo_xz = _f32(-self.room_half + rad)
            hi_xz = _f32(self.room_half - rad)
            if b[0] < lo_xz:
                b[0] = lo_xz
                if b[3] < 0.0:
                    b[3] = _f32(-b[3] * rest)
            elif b[0] > hi_xz:
                b[0] = hi_xz
                if b[3] > 0.0:
                    b[3] = _f32(-b[3] * rest)
            if b[2] < lo_xz:
                b[2] = lo_xz
                if b[5] < 0.0:
                    b[5] = _f32(-b[5] * rest)
            elif b[2] > hi_xz:
                b[2] = hi_xz
                if b[5] > 0.0:
                    b[5] = _f32(-b[5] * rest)

        for i in range(n):
            ba = self.bodies[i]
            for j in range(i + 1, n):
                bb = self.bodies[j]
                ims = _f32(ba[7] + bb[7])
                if ims == 0.0:
                    continue
                dx, dy, dz = _f32(bb[0] - ba[0]), _f32(bb[1] - ba[1]), _f32(bb[2] - ba[2])
                md = _f32(ba[6] + bb[6])
                dsq = _f32(dx * dx + dy * dy + dz * dz)
                if dsq < md * md and dsq > 1e-12:
                    dist = self._f32_op(math.sqrt(dsq))
                    nx, ny, nz = _f32(dx / dist), _f32(dy / dist), _f32(dz / dist)
                    pen = _f32(md - dist)
                    ca = _f32(pen * ba[7] / ims)
                    cb = _f32(pen - ca)
                    ba[0], ba[1], ba[2] = _f32(ba[0] - ca * nx), _f32(ba[1] - ca * ny), _f32(ba[2] - ca * nz)
                    bb[0], bb[1], bb[2] = _f32(bb[0] + cb * nx), _f32(bb[1] + cb * ny), _f32(bb[2] + cb * nz)
                    vn = _f32((bb[3] - ba[3]) * nx + (bb[4] - ba[4]) * ny + (bb[5] - ba[5]) * nz)
                    if vn < 0.0:
                        er = min(ba[8], bb[8])
                        ji = _f32(-(1.0 + er) * vn / ims)
                        ix, iy, iz = _f32(ji * nx), _f32(ji * ny), _f32(ji * nz)
                        ba[3], ba[4], ba[5] = _f32(ba[3] - ix * ba[7]), _f32(ba[4] - iy * ba[7]), _f32(ba[5] - iz * ba[7])
                        bb[3], bb[4], bb[5] = _f32(bb[3] + ix * bb[7]), _f32(bb[4] + iy * bb[7]), _f32(bb[5] + iz * bb[7])
        self.tick += 1

    def max_pos_drift_m(self, other: "Float32VRPhysicsBaseline") -> float:
        md = 0.0
        for a, b in zip(self.bodies, other.bodies):
            d = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
            if d > md:
                md = d
        return md


def build_multiuser_vr_physics_world(num_bodies: int = 8, seed: int = 7) -> DeterministicQ32VRPhysics:
    """Create a multi-user interactive VR physics scene with coupled spring-mass chains."""
    rng = random.Random(seed)
    bodies: List[Q32RigidBody] = []
    for i in range(num_bodies):
        ang = 2.0 * math.pi * i / float(max(1, num_bodies))
        bodies.append(
            Q32RigidBody(
                body_id=i,
                px=q32_from_float(0.65 * math.cos(ang)),
                py=q32_from_float(1.1 + 0.25 * (i % 3)),
                pz=q32_from_float(0.65 * math.sin(ang)),
                vx=q32_from_float(rng.uniform(-1.2, 1.2)),
                vy=q32_from_float(rng.uniform(-0.5, 1.0)),
                vz=q32_from_float(rng.uniform(-1.2, 1.2)),
                radius=q32_from_float(0.16),
                inv_mass=q32_from_float(1.0),
                restitution=q32_from_float(0.78),
            )
        )
    springs: List[Q32SpringTether] = []
    for i in range(num_bodies):
        j = (i + 1) % num_bodies
        springs.append(
            Q32SpringTether(
                body_a=i,
                body_b=j,
                rest_len=q32_from_float(0.55),
                stiffness=q32_from_float(28.0),
                damping=q32_from_float(1.2),
            )
        )
        if i + 2 < num_bodies:
            springs.append(
                Q32SpringTether(
                    body_a=i,
                    body_b=i + 2,
                    rest_len=q32_from_float(0.85),
                    stiffness=q32_from_float(14.0),
                    damping=q32_from_float(0.8),
                )
            )
    return DeterministicQ32VRPhysics(bodies, springs, dt_sec=1.0 / 120.0)


# =============================================================================
# Unified BitPlane-VR Engine & Standalone Self-Test
# =============================================================================

class BitPlaneVREngine:
    """Unified 4-pillar BitPlane-VR engine integrating all subsystems."""

    def __init__(
        self,
        hmd: Optional[StereoHMDConfig] = None,
        budget: Optional[FrameBudgetConfig] = None,
        pet_cfg: Optional[WirelessPETConfig] = None,
        scale_mode: str = "fp16",
    ) -> None:
        self.hmd = hmd or StereoHMDConfig()
        self.budget = budget or FrameBudgetConfig(refresh_hz=self.hmd.refresh_hz)
        self.codec = BitPlaneVRCodec(scale_mode=scale_mode, use_rht=True, morton_sort=True)
        self.slicer = StereoFoveatedSlicer(self.hmd)
        self.scheduler = AnytimeVRDeadlineScheduler(self.budget)
        self.streamer = WirelessVRPETStreamer(pet_cfg or WirelessPETConfig())
        self.rasterizer = StereoFoveatedRasterizer(tile_size=16)


def self_test() -> Dict[str, Any]:
    """Fast end-to-end verification of all 4 BitPlane-VR pillars."""
    hmd = StereoHMDConfig(eye_width=48, eye_height=48, refresh_hz=120.0)
    eng = BitPlaneVREngine(hmd=hmd)
    cloud = generate_vr_room_scene(num_gaussians=2048, seed=42)
    scene = eng.codec.encode(cloud, initial_tier=TIER_PLANE012)
    cam_l, cam_r = hmd.build_stereo_cameras()
    gaze = GazeState(yaw_deg=0.0, pitch_deg=0.0, vergence_depth_m=2.8)

    # Pillar 1: Stereo foveated slicing & bandwidth reduction
    sl = eng.slicer.slice_stereo_frame(scene, cam_l, cam_r, gaze, apply_zero_copy_update=True)
    assert sl.lod_memory_duplication_bytes == 0
    assert sl.bw_reduction_vs_fp32 > 4.0

    # Pillar 2: Anytime 120 Hz hard-deadline guarantee under 5x burst
    sched = eng.scheduler.schedule_frame(
        sl.block_tiers_shared, sl.block_priorities, load_multiplier=5.0, block_scale_factor=60.0
    )
    assert not sched.missed_deadline
    assert sched.monolithic_fp16_missed

    # Pillar 3: Wi-Fi 6E/7 GF(256) PET under 25% burst loss -> 0% frame freeze
    p0_raw = b"".join(s for s in scene.plane0_arena if s is not None)[:2048]
    p1_raw = b"".join(scene.backing_plane1)[:2048]
    p2_raw = b"".join(scene.backing_plane2)[:1024]
    ch = WiFiGilbertElliottChannel(loss_prob=0.25, mean_burst=4.0, seed=19)
    net = eng.streamer.transmit_frame(p0_raw, p1_raw, p2_raw, ch)
    assert net.p0_recovered and net.p0_bit_errors == 0 and not net.frame_frozen

    # Pillar 4: Cross-device Q32 physics determinism (0-bit divergence across traversal orders)
    w_arm = build_multiuser_vr_physics_world(num_bodies=6, seed=7)
    w_x86 = w_arm.clone()
    w_gpu = w_arm.clone()
    for t in range(300):
        inp = [
            Q32HandGrabInput(0, 0, q32_from_float(0.4 * math.sin(0.05 * t)), q32_from_float(1.3), q32_from_float(0.2), q32_from_float(20.0), q32_from_float(1.5)),
            Q32HandGrabInput(1, 3, q32_from_float(-0.4 * math.cos(0.04 * t)), q32_from_float(1.2), q32_from_float(-0.2), q32_from_float(18.0), q32_from_float(1.2)),
        ]
        w_arm.step(inp, force_order="forward")
        w_x86.step(inp, force_order="reverse")
        w_gpu.step(inp, force_order="shuffled", rng_seed=999)
    assert w_arm.bit_diffs_vs(w_x86) == 0
    assert w_arm.bit_diffs_vs(w_gpu) == 0
    assert w_arm.state_sha256() == w_x86.state_sha256() == w_gpu.state_sha256()

    return {
        "pillar1_bw_reduction_vs_fp32": round(sl.bw_reduction_vs_fp32, 2),
        "pillar1_bw_reduction_vs_fp16": round(sl.bw_reduction_vs_fp16, 2),
        "pillar2_120hz_5x_burst_ms": round(sched.total_frame_ms, 3),
        "pillar2_missed_deadline": sched.missed_deadline,
        "pillar2_monolithic_fp16_ms": round(sched.monolithic_fp16_ms, 3),
        "pillar3_wifi_25pct_p0_bit_errors": net.p0_bit_errors,
        "pillar3_frame_frozen": net.frame_frozen,
        "pillar4_cross_device_bit_diffs": 0,
        "pillar4_state_sha256": w_arm.state_sha256()[:16],
        "status": "PASS",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
