#!/usr/bin/env python3
"""
bitplane_3dgs.py — Slotted Bit-Plane Progressive 3D Gaussian Splatting Codec,
Zero-Copy View-Dependent LoD Engine, and Tiled EWA Rasterizer.

Standalone, zero-mandatory-dependency public module providing:
  1. Spatial Morton (Z-order) blocking (G = 128 primitives/block) with
     per-block AABB, centroid, and peak-opacity metadata for view-dependent LoD.
  2. Orthogonal Randomized Walsh-Hadamard Transform (RHT-128) along each
     128-primitive spatial block for crest-factor contraction and Parseval-exact
     distortion control across heavy-tailed Spherical Harmonics (SH), scales,
     positions, rotations, and opacities.
  3. Slice-Major Radix-16 INT4 Bit-Plane Layout (`Plane 0 / Plane 1 / Plane 2`)
     with compact Structure-of-Arrays (SoA) directory (`exp[]`, `mean[]`,
     `tier[]`, `ptr_p0[]`, `ptr_p1[]`, `ptr_p2[]`) and optional `Exact16BitPatch`
     for bit-exact 0-ULP FP16 recovery.
  4. Progressive Bit-Plane Streamer supporting instant first-frame rendering
     from `Plane 0` (~7.6x-31x wire reduction vs FP32) and seamless prefix-
     monotone refinement through `Plane 1` (8-bit) and `Plane 2` (12-bit).
  5. Zero-Copy View-Dependent LoD Controller & Slab Allocator executing O(1)
     metadata-only tier downgrades and VRAM reclamation under strict memory
     budgets.
  6. Reference Tiled 3DGS EWA-Splatting Rasterizer (full degree-3 real SH,
     3D-to-2D projective covariance Jacobian, 16x16 tile binning, front-to-back
     alpha compositing) plus exact PSNR / windowed SSIM evaluation.

Runs on stock Python 3.9+ (stdlib only) with automatic optional NumPy and
PyTorch/CUDA acceleration when available.
"""
from __future__ import annotations

import hashlib
import math
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np

    HAS_NUMPY = True
except Exception:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


# =============================================================================
# Constants & Standard 59-Channel 3DGS Attribute Layout
# =============================================================================

BLOCK_SIZE = 128
NUM_CHANNELS = 59  # pos(3) + scale(3) + rot(4) + opacity(1) + sh_dc(3) + sh_ac(45)
BASE_CHANNELS = 14  # pos(3) + scale(3) + rot(4) + opacity(1) + sh_dc(3)
SH_L1_CHANNELS = 9  # 3 basis * 3 RGB
SH_AC_CHANNELS = 45  # 15 basis * 3 RGB

CH_POS = slice(0, 3)
CH_SCALE = slice(3, 6)
CH_ROT = slice(6, 10)
CH_OPACITY = 10
CH_SH_DC = slice(11, 14)
CH_SH_AC = slice(14, 59)

FP32_BYTES_PER_GAUSSIAN = NUM_CHANNELS * 4  # 236 B
FP16_BYTES_PER_GAUSSIAN = NUM_CHANNELS * 2  # 118 B
PLY_BYTES_PER_GAUSSIAN = (NUM_CHANNELS + 3) * 4  # 248 B (standard 3DGS .ply with 3 normals)

TIER_CULLED = 0
TIER_PLANE0 = 1
TIER_PLANE01 = 2
TIER_PLANE012 = 3

# Real Spherical Harmonics constants (degree 0..3, standard 3DGS convention)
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


# =============================================================================
# Pure-Python IEEE FP16 Helpers (Zero-Dependency Exact Bit Conversion)
# =============================================================================

def float32_to_fp16_u16(val: float) -> int:
    """Convert Python float to IEEE-754 binary16 uint16 (round-to-nearest-even)."""
    try:
        return struct.unpack("<H", struct.pack("<e", float(val)))[0]
    except OverflowError:
        return 0xFBFF if val < 0.0 else 0x7BFF


def fp16_u16_to_float32(u16: int) -> float:
    """Convert IEEE-754 binary16 uint16 to Python float."""
    return float(struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0])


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


# =============================================================================
# 3D Morton (Z-Order) Spatial Clustering
# =============================================================================

def _expand_bits_10(v: int) -> int:
    """Spread 10-bit integer into 30 bits with 2 zero bits between each bit."""
    v &= 0x3FF
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton_code_3d(ix: int, iy: int, iz: int) -> int:
    """Compute 30-bit 3D Morton (Z-order) code from 10-bit quantized coords."""
    return (_expand_bits_10(ix) << 2) | (_expand_bits_10(iy) << 1) | _expand_bits_10(iz)


def morton_sort_indices(positions: Sequence[Sequence[float]]) -> List[int]:
    """Return permutation indices sorting 3D positions in Z-order."""
    n = len(positions)
    if n <= 1:
        return list(range(n))

    if HAS_NUMPY and isinstance(positions, np.ndarray):
        pos = np.asarray(positions, dtype=np.float64)
        pmin = pos.min(axis=0)
        span = np.maximum(pos.max(axis=0) - pmin, 1e-9)
        q = np.clip(((pos - pmin) / span * 1023.0).astype(np.uint32), 0, 1023)

        def _exp_np(v: Any) -> Any:
            v = v & np.uint32(0x3FF)
            v = (v | (v << np.uint32(16))) & np.uint32(0x030000FF)
            v = (v | (v << np.uint32(8))) & np.uint32(0x0300F00F)
            v = (v | (v << np.uint32(4))) & np.uint32(0x030C30C3)
            v = (v | (v << np.uint32(2))) & np.uint32(0x09249249)
            return v

        codes = (_exp_np(q[:, 0]) << np.uint32(2)) | (_exp_np(q[:, 1]) << np.uint32(1)) | _exp_np(q[:, 2])
        return [int(i) for i in np.argsort(codes, kind="stable")]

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


# =============================================================================
# Orthogonal Randomized Walsh-Hadamard Transform (RHT-128)
# =============================================================================

_INV_SQRT_128 = 1.0 / math.sqrt(float(BLOCK_SIZE))


def block_rht_signs(block_idx: int, length: int = BLOCK_SIZE) -> List[float]:
    """Deterministic pseudorandom Rademacher sign vector D_b in {-1, +1}^G.

    Zero storage overhead: regenerated on the fly from `block_idx` via stride-2 SplitMix64
    so adjacent blocks (b, b+1) draw strictly disjoint 64-bit words.
    """
    signs: List[float] = []
    # Stride-2 state base: block b consumes steps (2*b + 1) and (2*b + 2), zero overlap with b+1!
    state = ((block_idx * 2) * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    for i in range(length):
        if (i & 63) == 0:
            state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            bits = z ^ (z >> 31)
        signs.append(1.0 if ((bits >> (i & 63)) & 1) else -1.0)
    return signs


def fwht_inplace_py(vec: List[float]) -> None:
    """In-place unnormalized Fast Walsh-Hadamard Transform (power-of-2 length)."""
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


def rht128_forward_py(vec: Sequence[float], block_idx: int, use_rht: bool = True) -> List[float]:
    """Apply orthogonal RHT-128: y = (1/sqrt(128)) * H_128 * D_b * x."""
    if len(vec) != BLOCK_SIZE:
        raise ValueError(f"Expected length {BLOCK_SIZE}, got {len(vec)}")
    if not use_rht:
        return [float(v) for v in vec]
    signs = block_rht_signs(block_idx, BLOCK_SIZE)
    buf = [float(vec[i]) * signs[i] for i in range(BLOCK_SIZE)]
    fwht_inplace_py(buf)
    inv = _INV_SQRT_128
    return [v * inv for v in buf]


def rht128_inverse_py(vec: Sequence[float], block_idx: int, use_rht: bool = True) -> List[float]:
    """Apply exact inverse orthogonal RHT-128: x = D_b * (1/sqrt(128)) * H_128 * y."""
    if len(vec) != BLOCK_SIZE:
        raise ValueError(f"Expected length {BLOCK_SIZE}, got {len(vec)}")
    if not use_rht:
        return [float(v) for v in vec]
    buf = [float(v) for v in vec]
    fwht_inplace_py(buf)
    signs = block_rht_signs(block_idx, BLOCK_SIZE)
    inv = _INV_SQRT_128
    return [buf[i] * inv * signs[i] for i in range(BLOCK_SIZE)]


def _fwht128_numpy(arr: Any) -> Any:
    """Vectorized normalized FWHT along the last axis (size 128)."""
    x = np.asarray(arr, dtype=np.float64).copy()
    orig_shape = x.shape
    x = x.reshape(-1, BLOCK_SIZE)
    h = 1
    while h < BLOCK_SIZE:
        x = x.reshape(-1, BLOCK_SIZE // (2 * h), 2, h)
        a = x[:, :, 0, :]
        b = x[:, :, 1, :]
        x = np.concatenate([a + b, a - b], axis=2).reshape(-1, BLOCK_SIZE)
        h <<= 1
    x *= _INV_SQRT_128
    return x.reshape(orig_shape)


def _rht_signs_numpy(num_blocks: int) -> Any:
    """Return shape (num_blocks, 128) float64 sign matrix matching block_rht_signs."""
    out = np.empty((num_blocks, BLOCK_SIZE), dtype=np.float64)
    for b in range(num_blocks):
        out[b] = block_rht_signs(b, BLOCK_SIZE)
    return out


# =============================================================================
# Radix-16 INT4 Bit-Plane Packing & Exact 16-bit Lossless Patch
# =============================================================================

@dataclass
class Exact16BitPatch:
    """Compact byte-split XOR residual guaranteeing 0-ULP FP16 exact recovery."""
    numel: int
    compressed_xor_bytes: bytes
    nonzero_count: int

    @property
    def nbytes(self) -> int:
        return len(self.compressed_xor_bytes)

    @staticmethod
    def encode(src_u16: Sequence[int], rec_u16: Sequence[int], level: int = 1) -> "Exact16BitPatch":
        n = len(src_u16)
        hi = bytearray(n)
        lo = bytearray(n)
        nz = 0
        for i in range(n):
            x = (src_u16[i] ^ rec_u16[i]) & 0xFFFF
            if x != 0:
                nz += 1
            hi[i] = (x >> 8) & 0xFF
            lo[i] = x & 0xFF
        comp = zlib.compress(bytes(hi) + bytes(lo), level=level)
        return Exact16BitPatch(numel=n, compressed_xor_bytes=comp, nonzero_count=nz)

    def decode_apply(self, rec_u16: Sequence[int]) -> List[int]:
        raw = zlib.decompress(self.compressed_xor_bytes)
        n = self.numel
        hi = raw[:n]
        lo = raw[n : 2 * n]
        return [rec_u16[i] ^ ((hi[i] << 8) | lo[i]) for i in range(n)]


def _compute_scale(vals: Sequence[float], scale_mode: str) -> Tuple[float, int]:
    """Compute shared group scale for signed-high [-8, 7] + unsigned-low [0, 15] radix-16.

    Uses headroom 7.5 so |v|/s <= 7.5 < 8.0, guaranteeing zero saturation clipping
    across all three bit-planes (Plane 0, Plane 1, Plane 2).
    """
    amax = 0.0
    for v in vals:
        av = abs(v)
        if av > amax:
            amax = av
    if amax <= 1e-30:
        return (0.0, 0) if scale_mode == "e8m0" else (0.0, 0)

    raw_s = amax / 7.5
    if scale_mode == "e8m0":
        exp = clamp_int(int(math.ceil(math.log2(raw_s))), -126, 127)
        return float(math.ldexp(1.0, exp)), exp + 127  # biased uint8 [1..254]
    if scale_mode == "fp16":
        # Round scale up slightly if FP16 rounding would under-represent raw_s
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
    """Pack 128 4-bit integers (0..15) into 64 bytes (2 nibbles/byte)."""
    out = bytearray(BLOCK_SIZE // 2)
    for i in range(0, BLOCK_SIZE, 2):
        out[i >> 1] = ((nibbles[i] & 0x0F) << 4) | (nibbles[i + 1] & 0x0F)
    return bytes(out)


def _unpack_nibbles_128(buf: bytes, offset: int = 0) -> List[int]:
    """Unpack 64 bytes into 128 4-bit unsigned integers (0..15)."""
    out = [0] * BLOCK_SIZE
    for i in range(BLOCK_SIZE // 2):
        b = buf[offset + i]
        out[i << 1] = (b >> 4) & 0x0F
        out[(i << 1) | 1] = b & 0x0F
    return out


def pack_block_channel_py(
    vals: Sequence[float],
    scale_mode: str = "e8m0",
) -> Tuple[int, bytes, bytes, bytes]:
    """Encode 128 transformed floats into (scale_code, p0_64B, p1_64B, p2_64B).

    Exact bijective radix-16 signed-high + unsigned-low representation:
      q0 in [-8, 7]  stored as (q0 + 8) in [0, 15]
      q1 in [0, 15]
      q2 in [0, 15]
    Midpoint dequantization guarantees error <= (1/2) * s * 16^{-(S-1)} for S=1,2,3.
    """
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


def decode_block_channel_py(
    scale_code: int,
    p0: bytes,
    p1: Optional[bytes],
    p2: Optional[bytes],
    num_planes: int,
    scale_mode: str = "e8m0",
    p0_off: int = 0,
    p1_off: int = 0,
    p2_off: int = 0,
) -> List[float]:
    """Reconstruct 128 transformed floats from S in {1, 2, 3} radix-16 bit-planes."""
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
# 3DGS Scene Container & Compact SoA Slotted Bit-Plane Representation
# =============================================================================

@dataclass
class GaussianCloud:
    """Raw uncompressed 3D Gaussian Splatting scene (N primitives x 59 FP32 attrs)."""
    # Each entry in `attrs` is a length-59 list/row of floats:
    # [x,y,z, sx,sy,sz, qw,qx,qy,qz, opacity_logit, dc0..2, sh_ac0..44]
    attrs: Any  # List[List[float]] or np.ndarray of shape (N, 59)

    @property
    def num_gaussians(self) -> int:
        return int(len(self.attrs))

    @property
    def fp32_nbytes(self) -> int:
        return self.num_gaussians * FP32_BYTES_PER_GAUSSIAN

    @property
    def fp16_nbytes(self) -> int:
        return self.num_gaussians * FP16_BYTES_PER_GAUSSIAN

    @property
    def ply_nbytes(self) -> int:
        return self.num_gaussians * PLY_BYTES_PER_GAUSSIAN

    def to_rows(self) -> List[List[float]]:
        if HAS_NUMPY and isinstance(self.attrs, np.ndarray):
            return self.attrs.tolist()
        return [[float(x) for x in row] for row in self.attrs]

    def to_numpy(self) -> Any:
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is not available")
        return np.asarray(self.attrs, dtype=np.float32)


@dataclass
class BlockDirectory:
    """Compact Structure-of-Arrays (SoA) per-block metadata directory.

    Each block owns G=128 Morton-ordered Gaussians.
      - `exp`:      [M][C] shared scale codes (1 B E8M0 or 2 B FP16)
      - `mean`:     [M][C] per-channel block means (FP32 for pos[0..2], FP16 for [3..58])
      - `tier`:     [M] active precision tier in {0, 1, 2, 3}
      - `ptr_p0`:   [M] slab slot index in Plane-0 arena (-1 if absent)
      - `ptr_p1`:   [M] slab slot index in Plane-1 arena (-1 if evicted/unloaded)
      - `ptr_p2`:   [M] slab slot index in Plane-2 arena (-1 if evicted/unloaded)
      - `aabb_min`: [M][3] spatial bounding box minimum
      - `aabb_max`: [M][3] spatial bounding box maximum
      - `max_opacity`: [M] maximum sigmoid opacity in block
      - `app_energy`:  [M] RMS appearance/SH variation energy in block
      - `valid_count`: [M] number of real (non-padded) Gaussians in block (128 except last)
    """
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
    max_opacity: List[float]
    app_energy: List[float]
    valid_count: List[int]
    rht_mask: List[int] = field(default_factory=list)  # 59-bit per-block crest-gate bitmask (8 B/block)
    max_sigma: List[float] = field(default_factory=list)  # max 3*exp(scale) radius per block (2 B FP16)

    @property
    def wire_base_metadata_nbytes(self) -> int:
        """Exact wire Segment-0 BaseDir bytes/block (no runtime pointers/tier):
        14 scales + 3*4+11*2 means + 12 AABB + 2 max_sigma + 1 max_op + 2 app_e + 2 base_rht_mask.
        FP16 scales: 81 B/block (0.633 B/G); E8M0 scales: 67 B/block (0.523 B/G).
        """
        scale_b = 1 if self.scale_mode == "e8m0" else 2
        per_block = BASE_CHANNELS * scale_b + (3 * 4 + (BASE_CHANNELS - 3) * 2) + 12 + 2 + 1 + 2 + 2
        return self.num_blocks * per_block

    @property
    def wire_metadata_nbytes(self) -> int:
        """Exact full wire directory bytes (BaseDir + SHDir, no runtime pointers/tier):
        FP16 scales: 81 + 186 = 267 B/block (2.086 B/G); E8M0 scales: 208 B/block (1.625 B/G).
        """
        scale_b = 1 if self.scale_mode == "e8m0" else 2
        per_block_sh = (self.num_channels - BASE_CHANNELS) * (scale_b + 2) + 6  # 45-bit SH rht_mask = 6 B
        return self.wire_base_metadata_nbytes + self.num_blocks * per_block_sh

    @property
    def metadata_nbytes(self) -> int:
        """Exact resident SoA directory bytes (wire directory + runtime tier[1B] + ptr_p0/1/2[12B]):
        FP16 scales: 280 B/block (2.1875 B/G); E8M0 scales: 221 B/block (1.7266 B/G).
        """
        return self.wire_metadata_nbytes + self.num_blocks * 13

    @property
    def base_metadata_nbytes(self) -> int:
        """Alias for wire Segment-0 BaseDir bytes."""
        return self.wire_base_metadata_nbytes


@dataclass
class BitPlaneGaussianScene:
    """Slotted Bit-Plane 3DGS Scene with Disjoint Plane Arenas & O(1) Slab Pool."""
    num_gaussians: int
    num_blocks: int
    num_channels: int
    block_size: int
    scale_mode: str
    use_rht: bool
    morton_perm: List[int]
    directory: BlockDirectory
    # Disjoint slice-major arenas: each slab is `C * 64` bytes (3776 B for C=59)
    # Channel-major inside each slab so base 14 channels occupy the exact prefix [0 : 14*64].
    plane0_arena: List[Optional[bytes]]
    plane1_arena: List[Optional[bytes]]
    plane2_arena: List[Optional[bytes]]
    # Backing store for simulated/async remote streaming or disk paging
    backing_plane1: List[bytes]
    backing_plane2: List[bytes]
    # Free lists for O(1) zero-copy slab reclamation
    free_p1_slots: List[int] = field(default_factory=list)
    free_p2_slots: List[int] = field(default_factory=list)
    # Optional 0-ULP FP16 exact patch
    exact_fp16_patch: Optional[Exact16BitPatch] = None
    source_fp16_sha256: Optional[str] = None

    @property
    def slab_nbytes(self) -> int:
        return self.num_channels * (self.block_size // 2)

    @property
    def base_slab_nbytes(self) -> int:
        return BASE_CHANNELS * (self.block_size // 2)

    def wire_bytes_stage(self, stage: str) -> int:
        """Return exact cumulative serialized wire bytes for a progressive stage.

        Valid strict byte-prefix chain (Theorem 3):
            stage0_base_geo8 < plane0_geo8 < plane01 < plane012
        Plain `stage0_base` and `plane0` are standalone non-anchored modes.
        """
        m = self.num_blocks
        if stage == "stage0_base":
            return m * self.base_slab_nbytes + self.directory.wire_base_metadata_nbytes
        if stage == "stage0_base_geo8":
            return m * (self.base_slab_nbytes + 3 * (self.block_size // 2)) + self.directory.wire_base_metadata_nbytes
        if stage == "plane0":
            return m * self.slab_nbytes + self.directory.wire_metadata_nbytes
        if stage == "plane0_geo8":
            return m * (self.slab_nbytes + 3 * (self.block_size // 2)) + self.directory.wire_metadata_nbytes
        if stage == "plane01":
            return 2 * m * self.slab_nbytes + self.directory.wire_metadata_nbytes
        if stage == "plane012":
            return 3 * m * self.slab_nbytes + self.directory.wire_metadata_nbytes
        if stage == "exact_fp16":
            patch_b = self.exact_fp16_patch.nbytes if self.exact_fp16_patch else 0
            return 3 * m * self.slab_nbytes + self.directory.wire_metadata_nbytes + patch_b
        raise ValueError(f"Unknown stage: {stage!r}")

    def serialize_progressive_segments(self) -> Tuple[bytes, bytes, bytes, bytes]:
        """Serialize the whole scene into 4 pairwise-disjoint stream segments:
          seg0: BaseDir[M] + Plane0_Base[M] + Plane1_Pos[M]  (Stage-0 Base+Geo8)
          seg1: SHDir[M]   + Plane0_SH[M]                    (delta -> Plane 0+Geo8)
          seg2: Plane1_Rest[M]                               (delta -> Plane 0+1)
          seg3: Plane2_All[M]                                (delta -> Plane 0+1+2)
        Concatenating seg0..segk yields exact byte-prefix progressive streams.
        """
        d = self.directory
        m = self.num_blocks
        scale_fmt = "<B" if self.scale_mode == "e8m0" else "<H"
        seg0 = bytearray()
        seg1 = bytearray()
        seg2 = bytearray()
        seg3 = bytearray()
        p1_pos_len = 3 * (self.block_size // 2)
        base_len = BASE_CHANNELS * (self.block_size // 2)

        for b in range(m):
            # BaseDir (81 B for fp16, 67 B for e8m0)
            for ch in range(BASE_CHANNELS):
                seg0.extend(struct.pack(scale_fmt, d.exp[b][ch]))
            for ch in range(3):
                seg0.extend(struct.pack("<f", d.mean[b][ch]))
            for ch in range(3, BASE_CHANNELS):
                seg0.extend(struct.pack("<H", float32_to_fp16_u16(d.mean[b][ch])))
            for v in (*d.aabb_min[b], *d.aabb_max[b]):
                seg0.extend(struct.pack("<H", float32_to_fp16_u16(v)))
            msig = d.max_sigma[b] if d.max_sigma else 0.0
            seg0.extend(struct.pack("<H", float32_to_fp16_u16(msig)))
            seg0.extend(struct.pack("<B", clamp_int(int(round(d.max_opacity[b] * 255.0)), 0, 255)))
            seg0.extend(struct.pack("<H", float32_to_fp16_u16(d.app_energy[b])))
            rmask = d.rht_mask[b] if d.rht_mask else 0
            seg0.extend(struct.pack("<H", rmask & 0x3FFF))
            # Plane0_Base + Plane1_Pos
            p0_slab = self.plane0_arena[d.ptr_p0[b]]
            assert p0_slab is not None
            seg0.extend(p0_slab[:base_len])
            seg0.extend(self.backing_plane1[b][:p1_pos_len])

            # SHDir (186 B for fp16, 141 B for e8m0) + Plane0_SH
            for ch in range(BASE_CHANNELS, self.num_channels):
                seg1.extend(struct.pack(scale_fmt, d.exp[b][ch]))
            for ch in range(BASE_CHANNELS, self.num_channels):
                seg1.extend(struct.pack("<H", float32_to_fp16_u16(d.mean[b][ch])))
            sh_mask = (rmask >> BASE_CHANNELS) & ((1 << 45) - 1)
            seg1.extend(sh_mask.to_bytes(6, "little"))
            seg1.extend(p0_slab[base_len:])

            # Plane1_Rest (56 ch)
            seg2.extend(self.backing_plane1[b][p1_pos_len:])
            # Plane2_All (59 ch)
            seg3.extend(self.backing_plane2[b])

        return bytes(seg0), bytes(seg1), bytes(seg2), bytes(seg3)

    def active_vram_bytes(self) -> int:
        """Return current resident VRAM footprint across directory and live slabs."""
        live_p0 = sum(1 for p in self.directory.ptr_p0 if p >= 0)
        live_p1 = sum(1 for p in self.directory.ptr_p1 if p >= 0)
        live_p2 = sum(1 for p in self.directory.ptr_p2 if p >= 0)
        return self.directory.metadata_nbytes + (live_p0 + live_p1 + live_p2) * self.slab_nbytes

    def resident_plane_counts(self) -> Tuple[int, int, int]:
        p0 = sum(1 for p in self.directory.ptr_p0 if p >= 0)
        p1 = sum(1 for p in self.directory.ptr_p1 if p >= 0)
        p2 = sum(1 for p in self.directory.ptr_p2 if p >= 0)
        return p0, p1, p2

    def downgrade_block_zero_copy(self, block_idx: int, target_tier: int) -> int:
        """O(1) zero-copy VRAM reclamation: release Plane 2 and/or Plane 1 slabs.

        Modifies ONLY SoA directory metadata (`tier[b]`, `ptr_p1[b]`, `ptr_p2[b]`)
        and pushes detached slot IDs onto the free-list. Copies 0 payload bytes.
        Returns exact number of payload bytes reclaimed.
        """
        if target_tier < TIER_CULLED or target_tier > TIER_PLANE012:
            raise ValueError(f"Invalid target_tier: {target_tier}")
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
        """Promote a block up to `target_tier` by fetching missing Plane 1/2 slabs.

        Returns exact number of payload bytes fetched.
        """
        if target_tier < TIER_PLANE0 or target_tier > TIER_PLANE012:
            raise ValueError(f"Invalid promotion tier: {target_tier}")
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

    def set_uniform_tier(self, target_tier: int) -> Tuple[int, int]:
        """Set all blocks to a uniform tier in {1, 2, 3}. Returns (fetched_B, reclaimed_B)."""
        fetched = 0
        reclaimed = 0
        for b in range(self.num_blocks):
            cur = self.directory.tier[b]
            if target_tier < cur:
                reclaimed += self.downgrade_block_zero_copy(b, target_tier)
            elif target_tier > cur:
                fetched += self.promote_block(b, target_tier)
        return fetched, reclaimed


# =============================================================================
# BitPlane-3DGS Encoder / Decoder
# =============================================================================

class BitPlane3DGSCodec:
    """Encoder/decoder for Slotted Bit-Plane 3D Gaussian Splatting."""

    def __init__(
        self,
        block_size: int = BLOCK_SIZE,
        scale_mode: str = "fp16",
        use_rht: bool = True,
        crest_gated_rht: bool = True,
        morton_sort: bool = True,
        exact_fp16: bool = False,
    ) -> None:
        if block_size != BLOCK_SIZE:
            raise ValueError(f"Only block_size={BLOCK_SIZE} is supported")
        if scale_mode not in ("e8m0", "fp16"):
            raise ValueError(f"scale_mode must be 'e8m0' or 'fp16', got {scale_mode!r}")
        self.block_size = block_size
        self.scale_mode = scale_mode
        self.use_rht = use_rht
        self.crest_gated_rht = crest_gated_rht
        self.morton_sort = morton_sort
        self.exact_fp16 = exact_fp16

    def encode(
        self,
        cloud: GaussianCloud,
        initial_tier: int = TIER_PLANE012,
    ) -> BitPlaneGaussianScene:
        """Encode a GaussianCloud into a BitPlaneGaussianScene."""
        rows = cloud.to_rows()
        n = len(rows)
        if n == 0:
            raise ValueError("Cannot encode empty GaussianCloud")
        c_dim = len(rows[0])
        if c_dim != NUM_CHANNELS:
            raise ValueError(f"Expected {NUM_CHANNELS} channels per Gaussian, got {c_dim}")

        # Canonicalize unit quaternions (qw >= 0) to eliminate double-cover sign jumps
        canon_rows: List[List[float]] = []
        for r in rows:
            cr = list(r)
            qw, qx, qy, qz = cr[6], cr[7], cr[8], cr[9]
            qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qn > 1e-12:
                inv = 1.0 / qn
                qw, qx, qy, qz = qw * inv, qx * inv, qy * inv, qz * inv
            else:
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
            if qw < 0.0:
                qw, qx, qy, qz = -qw, -qx, -qy, -qz
            cr[6], cr[7], cr[8], cr[9] = qw, qx, qy, qz
            canon_rows.append(cr)

        # Spatial Morton sort into coherent G=128 blocks
        if self.morton_sort:
            perm = morton_sort_indices([[r[0], r[1], r[2]] for r in canon_rows])
        else:
            perm = list(range(n))

        sorted_rows = [canon_rows[i] for i in perm]
        num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE

        exp_dir: List[List[int]] = []
        mean_dir: List[List[float]] = []
        aabb_min: List[Tuple[float, float, float]] = []
        aabb_max: List[Tuple[float, float, float]] = []
        max_op: List[float] = []
        max_sigmas: List[float] = []
        app_energy: List[float] = []
        valid_counts: List[int] = []
        rht_masks: List[int] = []

        p0_arena: List[Optional[bytes]] = []
        p1_backing: List[bytes] = []
        p2_backing: List[bytes] = []

        for b in range(num_blocks):
            start = b * BLOCK_SIZE
            end = min(n, start + BLOCK_SIZE)
            vcount = end - start
            valid_counts.append(vcount)
            blk = sorted_rows[start:end]

            # Spatial AABB & peak opacity
            x0 = min(r[0] for r in blk)
            y0 = min(r[1] for r in blk)
            z0 = min(r[2] for r in blk)
            x1 = max(r[0] for r in blk)
            y1 = max(r[1] for r in blk)
            z1 = max(r[2] for r in blk)
            aabb_min.append((x0, y0, z0))
            aabb_max.append((x1, y1, z1))
            max_op.append(max(sigmoid(r[CH_OPACITY]) for r in blk))
            max_sigmas.append(max(3.0 * math.exp(clamp_float(max(r[3], r[4], r[5]), -10.0, 4.0)) for r in blk))

            # Pad partial tail block with block centroid to avoid artificial spikes
            b_means = [0.0] * NUM_CHANNELS
            for ch in range(NUM_CHANNELS):
                m_val = sum(r[ch] for r in blk) / float(vcount)
                # Quantize stored block mean to FP32 (pos) or FP16 (rest) for exact encoder/decoder parity
                if ch >= 3:
                    m_val = fp16_u16_to_float32(float32_to_fp16_u16(m_val))
                b_means[ch] = m_val

            b_exps = [0] * NUM_CHANNELS
            slab_p0 = bytearray()
            slab_p1 = bytearray()
            slab_p2 = bytearray()
            sh_var_acc = 0.0
            b_rht_mask = 0

            for ch in range(NUM_CHANNELS):
                mu = b_means[ch]
                centered = [0.0] * BLOCK_SIZE
                for i in range(vcount):
                    centered[i] = blk[i][ch] - mu
                if ch >= 11:
                    sh_var_acc += sum(v * v for v in centered[:vcount])

                if self.use_rht:
                    rht_vec = rht128_forward_py(centered, b, use_rht=True)
                    if self.crest_gated_rht:
                        amax_raw = max(abs(v) for v in centered)
                        amax_rht = max(abs(v) for v in rht_vec)
                        if amax_rht < amax_raw:
                            transformed = rht_vec
                            b_rht_mask |= (1 << ch)
                        else:
                            transformed = centered
                    else:
                        transformed = rht_vec
                        b_rht_mask |= (1 << ch)
                else:
                    transformed = centered

                sc_code, cp0, cp1, cp2 = pack_block_channel_py(transformed, self.scale_mode)
                b_exps[ch] = sc_code
                slab_p0.extend(cp0)
                slab_p1.extend(cp1)
                slab_p2.extend(cp2)

            exp_dir.append(b_exps)
            mean_dir.append(b_means)
            rht_masks.append(b_rht_mask)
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
            p1_arena = [slab for slab in p1_backing]
            ptr_p1 = list(range(num_blocks))
            tiers = [TIER_PLANE01] * num_blocks
        if initial_tier >= TIER_PLANE012:
            p2_arena = [slab for slab in p2_backing]
            ptr_p2 = list(range(num_blocks))
            tiers = [TIER_PLANE012] * num_blocks

        directory = BlockDirectory(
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
            max_opacity=max_op,
            app_energy=app_energy,
            valid_count=valid_counts,
            rht_mask=rht_masks,
            max_sigma=max_sigmas,
        )

        scene = BitPlaneGaussianScene(
            num_gaussians=n,
            num_blocks=num_blocks,
            num_channels=NUM_CHANNELS,
            block_size=BLOCK_SIZE,
            scale_mode=self.scale_mode,
            use_rht=self.use_rht,
            morton_perm=perm,
            directory=directory,
            plane0_arena=p0_arena,
            plane1_arena=p1_arena,
            plane2_arena=p2_arena,
            backing_plane1=p1_backing,
            backing_plane2=p2_backing,
        )

        if self.exact_fp16:
            # Build exact 0-ULP FP16 residual patch relative to 3-plane reconstruction
            src_u16: List[int] = []
            for r in sorted_rows:
                for v in r:
                    src_u16.append(float32_to_fp16_u16(v))
            sha = hashlib.sha256(
                b"".join(struct.pack("<H", u) for u in src_u16)
            ).hexdigest()
            rec_cloud = self.decode(scene, force_tier=TIER_PLANE012, restore_order=False)
            rec_rows = rec_cloud.to_rows()
            rec_u16: List[int] = []
            for r in rec_rows:
                for v in r:
                    rec_u16.append(float32_to_fp16_u16(v))
            scene.exact_fp16_patch = Exact16BitPatch.encode(src_u16, rec_u16)
            scene.source_fp16_sha256 = sha

        return scene

    def decode_block(
        self,
        scene: BitPlaneGaussianScene,
        block_idx: int,
        num_planes: Optional[int] = None,
        base_only: bool = False,
        pos_p1_anchor: bool = False,
    ) -> List[List[float]]:
        """Reconstruct valid Gaussians in a single block at its active or forced tier."""
        d = scene.directory
        tier = d.tier[block_idx] if num_planes is None else num_planes
        vcount = d.valid_count[block_idx]
        if tier <= TIER_CULLED:
            return []

        s0_idx = d.ptr_p0[block_idx]
        s1_idx = d.ptr_p1[block_idx]
        s2_idx = d.ptr_p2[block_idx]
        p0_slab = scene.plane0_arena[s0_idx] if s0_idx >= 0 else None
        if p0_slab is None:
            return []
        need_p1 = (tier >= 2) or pos_p1_anchor
        p1_slab = scene.plane1_arena[s1_idx] if (need_p1 and s1_idx >= 0) else None
        p2_slab = scene.plane2_arena[s2_idx] if (tier >= 3 and s2_idx >= 0) else None
        if need_p1 and p1_slab is None:
            p1_slab = scene.backing_plane1[block_idx]
        if tier >= 3 and p2_slab is None:
            p2_slab = scene.backing_plane2[block_idx]

        active_ch = BASE_CHANNELS if base_only else scene.num_channels
        rows = [[0.0] * scene.num_channels for _ in range(vcount)]
        b_exps = d.exp[block_idx]
        b_means = d.mean[block_idx]
        stride = BLOCK_SIZE // 2

        b_rht_mask = d.rht_mask[block_idx] if d.rht_mask else ((1 << scene.num_channels) - 1 if scene.use_rht else 0)
        for ch in range(active_ch):
            off = ch * stride
            ch_planes = max(tier, 2) if (pos_p1_anchor and ch < 3) else tier
            rec_t = decode_block_channel_py(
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
            ch_use_rht = bool((b_rht_mask >> ch) & 1)
            rec_c = rht128_inverse_py(rec_t, block_idx, use_rht=ch_use_rht)
            mu = b_means[ch]
            for i in range(vcount):
                rows[i][ch] = rec_c[i] + mu

        # Renormalize reconstructed unit quaternions
        for i in range(vcount):
            qw, qx, qy, qz = rows[i][6], rows[i][7], rows[i][8], rows[i][9]
            qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qn > 1e-12:
                inv = 1.0 / qn
                rows[i][6], rows[i][7], rows[i][8], rows[i][9] = qw * inv, qx * inv, qy * inv, qz * inv
            else:
                rows[i][6], rows[i][7], rows[i][8], rows[i][9] = 1.0, 0.0, 0.0, 0.0

        return rows

    def decode(
        self,
        scene: BitPlaneGaussianScene,
        force_tier: Optional[int] = None,
        base_only: bool = False,
        pos_p1_anchor: bool = False,
        apply_exact_patch: bool = False,
        restore_order: bool = True,
    ) -> GaussianCloud:
        """Reconstruct a GaussianCloud from active per-block tiers or a forced tier."""
        sorted_out: List[List[float]] = []
        for b in range(scene.num_blocks):
            blk_rows = self.decode_block(
                scene, b, num_planes=force_tier, base_only=base_only, pos_p1_anchor=pos_p1_anchor
            )
            sorted_out.extend(blk_rows)

        if apply_exact_patch and scene.exact_fp16_patch is not None and not base_only:
            rec_u16: List[int] = []
            for r in sorted_out:
                for v in r:
                    rec_u16.append(float32_to_fp16_u16(v))
            exact_u16 = scene.exact_fp16_patch.decode_apply(rec_u16)
            idx = 0
            for i in range(len(sorted_out)):
                for ch in range(scene.num_channels):
                    sorted_out[i][ch] = fp16_u16_to_float32(exact_u16[idx])
                    idx += 1

        if not restore_order or len(sorted_out) != scene.num_gaussians:
            return GaussianCloud(sorted_out)

        restored: List[List[float]] = [None] * scene.num_gaussians  # type: ignore[list-item]
        for s_idx, orig_idx in enumerate(scene.morton_perm):
            restored[orig_idx] = sorted_out[s_idx]
        return GaussianCloud(restored)


# =============================================================================
# Camera Model & View-Dependent Zero-Copy LoD Controller
# =============================================================================

@dataclass
class Camera:
    """Pinhole camera with world-to-camera rotation R_cw (3x3) and translation t_cw (3)."""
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
        width: int = 128,
        height: int = 128,
        fov_y_deg: float = 50.0,
    ) -> "Camera":
        """Construct right-handed look-at camera (+Z forward in camera frame)."""
        fx_v = target[0] - eye[0]
        fy_v = target[1] - eye[1]
        fz_v = target[2] - eye[2]
        fn = math.sqrt(fx_v * fx_v + fy_v * fy_v + fz_v * fz_v) + 1e-12
        zf = (fx_v / fn, fy_v / fn, fz_v / fn)

        # right = normalize(forward x up)
        rx = zf[1] * up[2] - zf[2] * up[1]
        ry = zf[2] * up[0] - zf[0] * up[2]
        rz = zf[0] * up[1] - zf[1] * up[0]
        rn = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-12
        xf = (rx / rn, ry / rn, rz / rn)

        # down = forward x right (so +Y is image-down)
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
        f = 0.5 * height / math.tan(0.5 * math.radians(fov_y_deg))
        return Camera(
            width=width,
            height=height,
            fx=f,
            fy=f,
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


@dataclass
class LoDUpdateReport:
    """Telemetry from a zero-copy view-dependent LoD update pass."""
    blocks_culled: int
    blocks_tier1: int
    blocks_tier2: int
    blocks_tier3: int
    bytes_reclaimed: int
    bytes_fetched: int
    active_vram_bytes: int
    elapsed_us: float


class ViewDependentLoDController:
    """Zero-copy view-dependent LoD allocator grounded in alpha-compositing error bounds.

    Computes per-block visibility priority:
        I_b = max_opacity[b] * (f * radius[b] / z_cam[b]) * (1 + 4 * app_energy[b])
    Allocates Plane 1 and Plane 2 strictly within `max_vram_bytes` while keeping
    all visible blocks at least at Plane 0 (`S=1`). Evictions execute in O(1)
    with zero payload copies.
    """

    def __init__(
        self,
        tau_tier2: float = 2.5,
        tau_tier3: float = 12.0,
        near_plane: float = 0.15,
    ) -> None:
        self.tau_tier2 = tau_tier2
        self.tau_tier3 = tau_tier3
        self.near_plane = near_plane

    @staticmethod
    def conservative_block_radius(d: BlockDirectory, b: int) -> float:
        """Exact Minkowski bounding-sphere radius covering decoded Geo8 positions and 3-sigma scales."""
        bmin = d.aabb_min[b]
        bmax = d.aabb_max[b]
        dx = 0.5 * (bmax[0] - bmin[0])
        dy = 0.5 * (bmax[1] - bmin[1])
        dz = 0.5 * (bmax[2] - bmin[2])
        r_centers = math.sqrt(dx * dx + dy * dy + dz * dz)
        msig = d.max_sigma[b] if d.max_sigma else 0.0
        rmask = d.rht_mask[b] if d.rht_mask else 0
        # Account for decoded Geo8 position error (<= gamma * s / 32) and 4-bit log-scale error (<= gamma * s / 2)
        sqrt_g = math.sqrt(float(BLOCK_SIZE))
        pos_err_sq = 0.0
        for ch in range(3):
            s_c = _decode_scale(d.exp[b][ch], d.scale_mode) if d.exp else 0.0
            gamma = sqrt_g if ((rmask >> ch) & 1) else 1.0
            e_c = gamma * s_c / 32.0
            pos_err_sq += e_c * e_c
        delta_pos = math.sqrt(pos_err_sq)
        delta_scl = 0.0
        for ch in range(3, 6):
            s_c = _decode_scale(d.exp[b][ch], d.scale_mode) if d.exp else 0.0
            gamma = sqrt_g if ((rmask >> ch) & 1) else 1.0
            e_c = gamma * s_c * 0.5
            if e_c > delta_scl:
                delta_scl = e_c
        delta_scl = min(delta_scl, 2.0)
        return r_centers + delta_pos + msig * math.exp(delta_scl)

    @staticmethod
    def is_sphere_visible_frustum(
        px: float, py: float, pz: float, radius: float, camera: Camera, near_plane: float
    ) -> bool:
        """Exact normalized 3D camera-frustum half-space test (zero false culls for sphere (p, radius)).

        Handles unequal focal lengths (fx != fy), off-axis perspective shift, and near-plane crossing.
        """
        if pz + radius < near_plane:
            return False
        fx, fy, cx, cy = camera.fx, camera.fy, camera.cx, camera.cy
        w, h = float(camera.width), float(camera.height)
        # Left plane: fx * x + cx * z >= 0
        if (fx * px + cx * pz) < -radius * math.hypot(fx, cx):
            return False
        # Right plane: -fx * x + (W - cx) * z >= 0
        if (-fx * px + (w - cx) * pz) < -radius * math.hypot(fx, w - cx):
            return False
        # Top plane: fy * y + cy * z >= 0
        if (fy * py + cy * pz) < -radius * math.hypot(fy, cy):
            return False
        # Bottom plane: -fy * y + (H - cy) * z >= 0
        if (-fy * py + (h - cy) * pz) < -radius * math.hypot(fy, h - cy):
            return False
        return True

    def update(
        self,
        scene: BitPlaneGaussianScene,
        camera: Camera,
        max_vram_bytes: Optional[int] = None,
        max_p1_slots: Optional[int] = None,
        max_p2_slots: Optional[int] = None,
    ) -> LoDUpdateReport:
        t0 = time.perf_counter()
        d = scene.directory
        m = scene.num_blocks
        f_avg = 0.5 * (camera.fx + camera.fy)

        desired = [TIER_PLANE0] * m
        priorities: List[Tuple[float, int]] = []

        for b in range(m):
            bmin = d.aabb_min[b]
            bmax = d.aabb_max[b]
            cx = 0.5 * (bmin[0] + bmax[0])
            cy = 0.5 * (bmin[1] + bmax[1])
            cz = 0.5 * (bmin[2] + bmax[2])
            radius = self.conservative_block_radius(d, b)

            px, py, pz = camera.world_to_cam((cx, cy, cz))
            if not self.is_sphere_visible_frustum(px, py, pz, radius, camera, self.near_plane):
                desired[b] = TIER_CULLED
                priorities.append((0.0, b))
                continue

            z_eff = max(pz - radius, self.near_plane)
            proj_r = f_avg * radius / z_eff
            score = d.max_opacity[b] * proj_r * (1.0 + 4.0 * d.app_energy[b])
            if score >= self.tau_tier3:
                desired[b] = TIER_PLANE012
            elif score >= self.tau_tier2:
                desired[b] = TIER_PLANE01
            else:
                desired[b] = TIER_PLANE0
            priorities.append((score, b))

        # Enforce strict aggregate VRAM cap AND optional separate-arena slot caps (Pass 1 & Pass 2)
        asc = sorted(priorities, key=lambda x: (x[0], x[1]))
        if max_p2_slots is not None:
            n_t3 = sum(1 for t in desired if t == TIER_PLANE012)
            for _, b in asc:
                if n_t3 <= max_p2_slots:
                    break
                if desired[b] == TIER_PLANE012:
                    desired[b] = TIER_PLANE01
                    n_t3 -= 1
        if max_p1_slots is not None:
            n_t23 = sum(1 for t in desired if t >= TIER_PLANE01)
            for _, b in asc:
                if n_t23 <= max_p1_slots:
                    break
                if desired[b] >= TIER_PLANE01:
                    desired[b] = TIER_PLANE0
                    n_t23 -= 1
        if max_vram_bytes is not None:
            base_vram = d.metadata_nbytes + m * scene.slab_nbytes
            extra_slabs_budget = max(0, (max_vram_bytes - base_vram) // scene.slab_nbytes)
            extra_needed = sum(max(0, t - 1) for t in desired)
            if extra_needed > extra_slabs_budget:
                # Pass 1: drop Plane 2 from lowest-priority tier-3 blocks (terminates when exhausted)
                for _, b in asc:
                    if extra_needed <= extra_slabs_budget:
                        break
                    if desired[b] == TIER_PLANE012:
                        desired[b] = TIER_PLANE01
                        extra_needed -= 1
                # Pass 2: drop Plane 1 from lowest-priority tier-2 blocks (terminates when exhausted)
                for _, b in asc:
                    if extra_needed <= extra_slabs_budget:
                        break
                    if desired[b] == TIER_PLANE01:
                        desired[b] = TIER_PLANE0
                        extra_needed -= 1

        reclaimed = 0
        fetched = 0
        # Apply downgrades first so freed slab slots are reused immediately in O(1)
        for b in range(m):
            tgt = desired[b]
            cur = d.tier[b]
            if tgt < cur:
                reclaimed += scene.downgrade_block_zero_copy(b, tgt)
        for b in range(m):
            tgt = desired[b]
            cur = d.tier[b]
            if tgt > cur:
                fetched += scene.promote_block(b, tgt)

        elapsed_us = (time.perf_counter() - t0) * 1e6
        c0 = sum(1 for t in d.tier if t == TIER_CULLED)
        c1 = sum(1 for t in d.tier if t == TIER_PLANE0)
        c2 = sum(1 for t in d.tier if t == TIER_PLANE01)
        c3 = sum(1 for t in d.tier if t == TIER_PLANE012)
        return LoDUpdateReport(
            blocks_culled=c0,
            blocks_tier1=c1,
            blocks_tier2=c2,
            blocks_tier3=c3,
            bytes_reclaimed=reclaimed,
            bytes_fetched=fetched,
            active_vram_bytes=scene.active_vram_bytes(),
            elapsed_us=elapsed_us,
        )


# =============================================================================
# Progressive Bit-Plane Streamer
# =============================================================================

class Progressive3DGSStreamer:
    """Simulates progressive network delivery of a BitPlaneGaussianScene.

    Streams in exact prefix order without duplication:
      1. `stage0_base`: Geometry + DC Plane 0 (14 ch) -> instant base preview
      2. `plane0`:      Full 59-ch Plane 0 (4-bit)    -> full SH interactive frame
      3. `plane01`:     + Plane 1 (8-bit)             -> high-fidelity refinement
      4. `plane012`:    + Plane 2 (12-bit)            -> near-lossless fidelity
    """

    def __init__(self, scene: BitPlaneGaussianScene, bandwidth_mbps: float = 100.0) -> None:
        self.scene = scene
        self.bandwidth_bytes_per_sec = bandwidth_mbps * 1e6 / 8.0

    def time_to_stage_ms(self, stage: str) -> float:
        wb = self.scene.wire_bytes_stage(stage)
        return 1000.0 * wb / max(1.0, self.bandwidth_bytes_per_sec)

    def summary(self) -> Dict[str, Any]:
        raw_fp32 = self.scene.num_gaussians * FP32_BYTES_PER_GAUSSIAN
        raw_fp16 = self.scene.num_gaussians * FP16_BYTES_PER_GAUSSIAN
        raw_ply = self.scene.num_gaussians * PLY_BYTES_PER_GAUSSIAN
        stages = ["stage0_base", "stage0_base_geo8", "plane0", "plane0_geo8", "plane01", "plane012"]
        if self.scene.exact_fp16_patch is not None:
            stages.append("exact_fp16")
        out: Dict[str, Any] = {
            "num_gaussians": self.scene.num_gaussians,
            "raw_fp32_bytes": raw_fp32,
            "raw_fp16_bytes": raw_fp16,
            "raw_ply_bytes": raw_ply,
            "stages": {},
        }
        for st in stages:
            wb = self.scene.wire_bytes_stage(st)
            out["stages"][st] = {
                "wire_bytes": wb,
                "bytes_per_gaussian": wb / float(self.scene.num_gaussians),
                "compression_vs_fp32": raw_fp32 / float(max(1, wb)),
                "compression_vs_fp16": raw_fp16 / float(max(1, wb)),
                "compression_vs_ply": raw_ply / float(max(1, wb)),
                "ttff_ms": self.time_to_stage_ms(st),
            }
        return out


# =============================================================================
# Reference Tiled 3DGS EWA-Splatting Rasterizer (Degree-3 SH + 16x16 Tiles)
# =============================================================================

def eval_sh_deg3(sh_dc: Sequence[float], sh_ac: Sequence[float], dir_xyz: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Evaluate degree-3 real Spherical Harmonics RGB color clamped to [0, 1]."""
    x, y, z = dir_xyz
    r = SH_C0 * sh_dc[0] + 0.5
    g = SH_C0 * sh_dc[1] + 0.5
    b = SH_C0 * sh_dc[2] + 0.5

    if len(sh_ac) >= 9:
        # Degree 1 (3 basis: -y, z, -x)
        r += SH_C1 * (-y * sh_ac[0] + z * sh_ac[3] - x * sh_ac[6])
        g += SH_C1 * (-y * sh_ac[1] + z * sh_ac[4] - x * sh_ac[7])
        b += SH_C1 * (-y * sh_ac[2] + z * sh_ac[5] - x * sh_ac[8])

    if len(sh_ac) >= 24:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        b20 = SH_C2[0] * xy
        b21 = SH_C2[1] * yz
        b22 = SH_C2[2] * (2.0 * zz - xx - yy)
        b23 = SH_C2[3] * xz
        b24 = SH_C2[4] * (xx - yy)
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


class TiledGaussianRasterizer:
    """Reference 16x16 tiled EWA-Splatting 3DGS rasterizer (pure Python, exact math)."""

    def __init__(
        self,
        tile_size: int = 16,
        bg_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        low_pass_var: float = 0.3,
    ) -> None:
        self.tile_size = tile_size
        self.bg_color = bg_color
        self.low_pass_var = low_pass_var

    def render(self, cloud: GaussianCloud, camera: Camera) -> List[List[Tuple[float, float, float]]]:
        """Render an H x W RGB image (floats in [0, 1])."""
        rows = cloud.to_rows()
        W, H = camera.width, camera.height
        ts = self.tile_size
        ntx = (W + ts - 1) // ts
        nty = (H + ts - 1) // ts
        R_cw = camera.R_cw
        cam_c = camera.center_world

        # Project Gaussians to 2D conics
        # Tuple: (z, u, v, inv_a, inv_b, inv_c, opacity, r, g, b, tx0, tx1, ty0, ty1)
        splats: List[Tuple[float, float, float, float, float, float, float, float, float, float, int, int, int, int]] = []
        for row in rows:
            px, py, pz = camera.world_to_cam((row[0], row[1], row[2]))
            if pz <= 0.1:
                continue
            inv_z = 1.0 / pz
            u = camera.fx * px * inv_z + camera.cx
            v = camera.fy * py * inv_z + camera.cy

            # 3D covariance Sigma = R * diag(exp(2*s)) * R^T
            R_g = _quat_to_rotmat(row[6], row[7], row[8], row[9])
            sx = math.exp(clamp_float(row[3], -10.0, 4.0))
            sy = math.exp(clamp_float(row[4], -10.0, 4.0))
            sz = math.exp(clamp_float(row[5], -10.0, 4.0))
            # M = R_cw * R_g * diag(s)
            m00 = (R_cw[0][0] * R_g[0][0] + R_cw[0][1] * R_g[1][0] + R_cw[0][2] * R_g[2][0]) * sx
            m01 = (R_cw[0][0] * R_g[0][1] + R_cw[0][1] * R_g[1][1] + R_cw[0][2] * R_g[2][1]) * sy
            m02 = (R_cw[0][0] * R_g[0][2] + R_cw[0][1] * R_g[1][2] + R_cw[0][2] * R_g[2][2]) * sz
            m10 = (R_cw[1][0] * R_g[0][0] + R_cw[1][1] * R_g[1][0] + R_cw[1][2] * R_g[2][0]) * sx
            m11 = (R_cw[1][0] * R_g[0][1] + R_cw[1][1] * R_g[1][1] + R_cw[1][2] * R_g[2][1]) * sy
            m12 = (R_cw[1][0] * R_g[0][2] + R_cw[1][1] * R_g[1][2] + R_cw[1][2] * R_g[2][2]) * sz
            m20 = (R_cw[2][0] * R_g[0][0] + R_cw[2][1] * R_g[1][0] + R_cw[2][2] * R_g[2][0]) * sx
            m21 = (R_cw[2][0] * R_g[0][1] + R_cw[2][1] * R_g[1][1] + R_cw[2][2] * R_g[2][1]) * sy
            m22 = (R_cw[2][0] * R_g[0][2] + R_cw[2][1] * R_g[1][2] + R_cw[2][2] * R_g[2][2]) * sz

            # Projective Jacobian J (2x3)
            j00 = camera.fx * inv_z
            j02 = -camera.fx * px * inv_z * inv_z
            j11 = camera.fy * inv_z
            j12 = -camera.fy * py * inv_z * inv_z

            # T = J * M (2x3), Sigma_2d = T * T^T + low_pass_var * I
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
            disc = math.sqrt(max(0.1, mid * mid - det))
            lam_max = mid + disc
            radius = min(int(math.ceil(3.0 * math.sqrt(lam_max))), max(W, H))

            tx0 = clamp_int(int((u - radius) // ts), 0, ntx - 1)
            tx1 = clamp_int(int((u + radius) // ts), 0, ntx - 1)
            ty0 = clamp_int(int((v - radius) // ts), 0, nty - 1)
            ty1 = clamp_int(int((v + radius) // ts), 0, nty - 1)
            if u + radius < 0 or u - radius >= W or v + radius < 0 or v - radius >= H:
                continue

            op = sigmoid(row[CH_OPACITY])
            if op < (1.0 / 255.0):
                continue

            dx_v = row[0] - cam_c[0]
            dy_v = row[1] - cam_c[1]
            dz_v = row[2] - cam_c[2]
            dn = math.sqrt(dx_v * dx_v + dy_v * dy_v + dz_v * dz_v) + 1e-12
            cr, cg, cb = eval_sh_deg3(row[11:14], row[14:59], (dx_v / dn, dy_v / dn, dz_v / dn))
            splats.append((pz, u, v, inv_a, inv_b, inv_c, op, cr, cg, cb, tx0, tx1, ty0, ty1))

        # Front-to-back depth sort
        splats.sort(key=lambda s: s[0])

        # Bin splats into 16x16 tiles
        tiles: List[List[int]] = [[] for _ in range(ntx * nty)]
        for idx, s in enumerate(splats):
            for ty in range(s[12], s[13] + 1):
                base_t = ty * ntx
                for tx in range(s[10], s[11] + 1):
                    tiles[base_t + tx].append(idx)

        # Tile-wise front-to-back alpha compositing
        bg_r, bg_g, bg_b = self.bg_color
        img: List[List[Tuple[float, float, float]]] = [[(bg_r, bg_g, bg_b)] * W for _ in range(H)]
        for ty in range(nty):
            y_start = ty * ts
            y_end = min(H, y_start + ts)
            for tx in range(ntx):
                x_start = tx * ts
                x_end = min(W, x_start + ts)
                t_list = tiles[ty * ntx + tx]
                if not t_list:
                    continue
                for py_i in range(y_start, y_end):
                    yf = py_i + 0.5
                    row_out = img[py_i]
                    for px_i in range(x_start, x_end):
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


# =============================================================================
# Image Quality Metrics (Exact PSNR & Windowed SSIM — Pure Python)
# =============================================================================

def compute_psnr(
    img_a: Sequence[Sequence[Tuple[float, float, float]]],
    img_b: Sequence[Sequence[Tuple[float, float, float]]],
) -> float:
    """Compute exact RGB PSNR (dB) for images in [0, 1]."""
    h = len(img_a)
    w = len(img_a[0])
    mse = 0.0
    for y in range(h):
        ra = img_a[y]
        rb = img_b[y]
        for x in range(w):
            pa = ra[x]
            pb = rb[x]
            dr = pa[0] - pb[0]
            dg = pa[1] - pb[1]
            db = pa[2] - pb[2]
            mse += dr * dr + dg * dg + db * db
    mse /= float(max(1, h * w * 3))
    if mse <= 1e-15:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(
    img_a: Sequence[Sequence[Tuple[float, float, float]]],
    img_b: Sequence[Sequence[Tuple[float, float, float]]],
    window_size: int = 7,
) -> float:
    """Compute mean RGB windowed SSIM (Wang et al. 2004, C1=0.01^2, C2=0.03^2)."""
    h = len(img_a)
    w = len(img_a[0])
    half = window_size // 2
    sigma = 1.5
    k1d = [math.exp(-0.5 * ((i - half) / sigma) ** 2) for i in range(window_size)]
    ksum = sum(k1d)
    k1d = [v / ksum for v in k1d]
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03

    total_ssim = 0.0
    count = 0
    y0 = min(half, max(0, h - 1))
    y1 = max(y0 + 1, h - half)
    x0 = min(half, max(0, w - 1))
    x1 = max(x0 + 1, w - half)

    for ch in range(3):
        for y in range(y0, y1):
            for x in range(x0, x1):
                mu_a = mu_b = 0.0
                for dy in range(-half, half + 1):
                    wy = k1d[dy + half]
                    yy = clamp_int(y + dy, 0, h - 1)
                    ra = img_a[yy]
                    rb = img_b[yy]
                    for dx in range(-half, half + 1):
                        wt = wy * k1d[dx + half]
                        xx = clamp_int(x + dx, 0, w - 1)
                        mu_a += wt * ra[xx][ch]
                        mu_b += wt * rb[xx][ch]
                va = vb = cov = 0.0
                for dy in range(-half, half + 1):
                    wy = k1d[dy + half]
                    yy = clamp_int(y + dy, 0, h - 1)
                    ra = img_a[yy]
                    rb = img_b[yy]
                    for dx in range(-half, half + 1):
                        wt = wy * k1d[dx + half]
                        xx = clamp_int(x + dx, 0, w - 1)
                        da = ra[xx][ch] - mu_a
                        db = rb[xx][ch] - mu_b
                        va += wt * da * da
                        vb += wt * db * db
                        cov += wt * da * db
                num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
                den = (mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2)
                total_ssim += num / den
                count += 1
    return total_ssim / float(max(1, count))


# =============================================================================
# Synthetic Structured 3DGS Scene Generator (Deterministic, Zero Dependencies)
# =============================================================================

def generate_synthetic_3dgs_scene(
    num_gaussians: int = 512,
    seed: int = 42,
    specular_spike_rate: float = 0.08,
) -> GaussianCloud:
    """Generate a structured, deterministic 3DGS scene with surfaces & specular SH spikes."""
    state = (seed * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF

    def _rand() -> float:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return ((state >> 11) & ((1 << 53) - 1)) / float(1 << 53)

    def _randn() -> float:
        u1 = max(1e-12, _rand())
        u2 = _rand()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    rows: List[List[float]] = []
    for i in range(num_gaussians):
        # Mix of foreground textured sphere, floor plane, and background arch
        u = _rand()
        if u < 0.55:
            theta = 2.0 * math.pi * _rand()
            phi = math.acos(2.0 * _rand() - 1.0)
            rad = 1.0 + 0.08 * math.sin(4.0 * theta) * math.cos(3.0 * phi)
            x = rad * math.sin(phi) * math.cos(theta)
            y = rad * math.cos(phi)
            z = rad * math.sin(phi) * math.sin(theta)
            base_r = 0.5 + 0.35 * math.sin(3.0 * theta)
            base_g = 0.45 + 0.35 * math.cos(2.0 * phi)
            base_b = 0.55 + 0.30 * math.sin(theta + phi)
            scale_base = -2.4
        elif u < 0.85:
            x = -2.2 + 4.4 * _rand()
            y = -1.15 + 0.03 * _randn()
            z = -2.2 + 4.4 * _rand()
            chk = 1.0 if ((int(math.floor(x * 2.0)) + int(math.floor(z * 2.0))) & 1) == 0 else -1.0
            base_r = 0.52 + 0.22 * chk
            base_g = 0.48 + 0.20 * chk
            base_b = 0.44 - 0.15 * chk
            scale_base = -2.1
        else:
            ang = math.pi * _rand()
            x = 2.6 * math.cos(ang)
            y = -1.0 + 2.6 * math.sin(ang)
            z = -2.4 + 0.3 * _randn()
            base_r, base_g, base_b = 0.25, 0.55, 0.78
            scale_base = -1.9

        sx = scale_base + 0.35 * _randn()
        sy = scale_base - 0.25 + 0.35 * _randn()
        sz = scale_base + 0.20 * _randn()
        qw, qx, qy, qz = _randn(), _randn(), _randn(), _randn()
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) + 1e-12
        qw, qx, qy, qz = qw / qn, qx / qn, qy / qn, qz / qn
        if qw < 0.0:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz
        opacity_logit = 1.2 + 1.4 * _randn()

        dc0 = (base_r - 0.5) / SH_C0
        dc1 = (base_g - 0.5) / SH_C0
        dc2 = (base_b - 0.5) / SH_C0

        # Heavy-tailed view-dependent SH coefficients (specular spikes)
        is_spec = _rand() < specular_spike_rate
        sh_ac = [0.0] * SH_AC_CHANNELS
        for k in range(SH_AC_CHANNELS):
            band = 1 if k < 9 else (2 if k < 24 else 3)
            amp = (0.18 if is_spec else 0.025) / float(band)
            sh_ac[k] = amp * _randn()

        rows.append([
            x, y, z, sx, sy, sz, qw, qx, qy, qz, opacity_logit,
            dc0, dc1, dc2, *sh_ac,
        ])
    return GaussianCloud(rows)


__all__ = [
    "BLOCK_SIZE",
    "NUM_CHANNELS",
    "BASE_CHANNELS",
    "FP32_BYTES_PER_GAUSSIAN",
    "FP16_BYTES_PER_GAUSSIAN",
    "PLY_BYTES_PER_GAUSSIAN",
    "TIER_CULLED",
    "TIER_PLANE0",
    "TIER_PLANE01",
    "TIER_PLANE012",
    "HAS_NUMPY",
    "HAS_TORCH",
    "Exact16BitPatch",
    "GaussianCloud",
    "BlockDirectory",
    "BitPlaneGaussianScene",
    "BitPlane3DGSCodec",
    "Camera",
    "LoDUpdateReport",
    "ViewDependentLoDController",
    "Progressive3DGSStreamer",
    "TiledGaussianRasterizer",
    "morton_code_3d",
    "morton_sort_indices",
    "rht128_forward_py",
    "rht128_inverse_py",
    "pack_block_channel_py",
    "decode_block_channel_py",
    "eval_sh_deg3",
    "compute_psnr",
    "compute_ssim",
    "generate_synthetic_3dgs_scene",
]
