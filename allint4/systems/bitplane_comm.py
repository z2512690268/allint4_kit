#!/usr/bin/env python3
"""
bitplane_comm.py — Zero-Dequant Integer Collectives & Progressive Bit-Plane Streaming.

Standalone, zero-mandatory-dependency public library unifying:
  1. Hole-Free Radix-16 Bit-Plane Codec (`BitPlaneTensor`, `pack_bitplanes_py`,
     `reconstruct_bitplanes_py`, plus vectorized PyTorch/CUDA `pack_bitplanes_torch`,
     `reconstruct_bitplanes_torch`):
     - Symmetric signed 4-bit Plane 0 in [-7, 7] + hole-free unsigned 4-bit
       refinement planes Plane 1 & Plane 2 in [0, 15] (eliminating asymmetric
       residual clipping: uniform 12-bit precision across [-7*s, +7*s]).
     - Compact byte-split XOR lossless residual (`Exact16BitPatch`) with an
       explicit fallback-cap flag guaranteeing 0-ULP bit-exact (SHA-256 identical)
       recovery with strictly bounded worst-case overhead.
  2. Zero-Dequant Integer Collective Engine (`ZeroDequantCollectiveEngine`):
     - MoE Expert-Parallelism All-to-All dispatch in fused single-call `INT8` or
       4-bit `Plane 0` rows followed by hardware `INT8` Tensor Core GEMM
       (`torch._int_mm`, padded to `max(32, ceil_8(M))` for small-row safety,
       returning `INT32` followed by outer-product scale epilogue) with zero
       intermediate 16-bit HBM activation materialization.
     - Exact Group-128 progressive serving GEMM (`exact_group128_gemm_py` /
       `exact_group128_gemm_torch`) computing per-group partial integer inner
       products scaled by `s_{j,g}` prior to cross-group summation.
     - Overflow-free E8M0 shared-exponent `ReduceScatter` & `AllReduce`
       (adding error-feedback residual BEFORE exponent extraction to avoid
       permanent clipping, explicit zero/subnormal/non-finite handling, local
       Abelian `INT32` register accumulation).
  3. Progressive Bit-Plane Streamer & Bounded-Floor Congestion-Aware Pacer
     (`ProgressiveBitPlaneStreamer`, `CongestionAwarePacer`):
     - Priority `Plane 0` cold-start prefix (~25.4% of 16-bit bytes -> ~3.94x
       linear prefix reduction) followed by background `Plane 1 / Plane 2 + XOR`
       refinement with explicit minimum-progress floor (`min_bg_floor_interval`)
       guaranteeing starvation-free bounded completion even under adversarial
       short idle gaps.
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.distributed as dist

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    HAS_TORCH = False


# =============================================================================
# Constants & Precision Tier State Machine
# =============================================================================

DEFAULT_GROUP_SIZE = 128

TIER_0_UNREADY = 0
TIER_1_INT4_READY = 1
TIER_2_INT8_READY = 2
TIER_3_LOSSLESS_EXACT = 3

TIER_NAMES = {
    TIER_0_UNREADY: "UNREADY",
    TIER_1_INT4_READY: "INT4_PLANE0",
    TIER_2_INT8_READY: "INT8_PLANE01",
    TIER_3_LOSSLESS_EXACT: "LOSSLESS_EXACT",
}

E8M0_MIN_EXP = -126
E8M0_MAX_EXP = 127
E8M0_FLOOR_VAL = 2.0 ** E8M0_MIN_EXP


# =============================================================================
# Pure-Python BF16 Helpers (Zero-Dependency Reference Parity)
# =============================================================================

def float32_to_bf16_u16(val: float) -> int:
    """Round-to-nearest-even conversion from Python float32 to BF16 uint16."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF:
        if (bits & 0x7FFFFF) != 0:
            return ((bits >> 16) | 0x0040) & 0xFFFF
        return (bits >> 16) & 0xFFFF
    lsb = (bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_float32(u16: int) -> float:
    """Exact widening from BF16 uint16 to Python float32."""
    bits = (u16 & 0xFFFF) << 16
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def sha256_u16_list(vals: Sequence[int]) -> str:
    """Deterministic SHA-256 digest of a sequence of uint16 values (little-endian)."""
    buf = struct.pack(f"<{len(vals)}H", *vals)
    return hashlib.sha256(buf).hexdigest()


# =============================================================================
# 1. Nibble Packing (Signed Plane 0 + Hole-Free Unsigned Planes 1 & 2)
# =============================================================================

def pack_signed_nibbles_py(q: Sequence[int]) -> bytes:
    """Pack signed 4-bit integers in [-8, 7] into bytes (2 nibbles/byte, low first)."""
    n = len(q)
    out = bytearray((n + 1) // 2)
    for i in range(0, n, 2):
        lo = int(q[i]) & 0xF
        hi = (int(q[i + 1]) & 0xF) if (i + 1 < n) else 0
        out[i // 2] = lo | (hi << 4)
    return bytes(out)


def unpack_signed_nibbles_py(buf: bytes, n: int) -> List[int]:
    """Unpack `n` signed 4-bit integers in [-8, 7] from packed bytes."""
    out = [0] * n
    for i in range(0, n, 2):
        b = buf[i // 2]
        lo = b & 0xF
        if lo >= 8:
            lo -= 16
        out[i] = lo
        if i + 1 < n:
            hi = (b >> 4) & 0xF
            if hi >= 8:
                hi -= 16
            out[i + 1] = hi
    return out


def pack_unsigned_nibbles_py(q: Sequence[int]) -> bytes:
    """Pack unsigned 4-bit integers in [0, 15] into bytes (2 nibbles/byte, low first)."""
    n = len(q)
    out = bytearray((n + 1) // 2)
    for i in range(0, n, 2):
        lo = int(q[i]) & 0xF
        hi = (int(q[i + 1]) & 0xF) if (i + 1 < n) else 0
        out[i // 2] = lo | (hi << 4)
    return bytes(out)


def unpack_unsigned_nibbles_py(buf: bytes, n: int) -> List[int]:
    """Unpack `n` unsigned 4-bit integers in [0, 15] from packed bytes."""
    out = [0] * n
    for i in range(0, n, 2):
        b = buf[i // 2]
        out[i] = b & 0xF
        if i + 1 < n:
            out[i + 1] = (b >> 4) & 0xF
    return out


def _clamp_int(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def _round_half_even(x: float) -> int:
    return int(round(x))


@dataclass
class Exact16BitPatch:
    """
    Compact byte-split XOR lossless residual guaranteeing 0-ULP 16-bit (BF16/FP16)
    exact recovery with an explicit fallback-cap (`is_raw_fallback`) so worst-case
    residual size never exceeds raw 16-bit payload bytes + 1-byte header.
    """
    numel: int
    payload_bytes: bytes
    is_raw_fallback: bool
    nonzero_count: int

    @property
    def nbytes(self) -> int:
        return len(self.payload_bytes) + 1  # +1 byte mode flag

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
        raw_split = bytes(hi) + bytes(lo)
        comp = zlib.compress(raw_split, level=level)
        if len(comp) < len(raw_split):
            return Exact16BitPatch(numel=n, payload_bytes=comp, is_raw_fallback=False, nonzero_count=nz)
        # Explicit expansion-cap fallback: store uncompressed XOR split (exact 2 B/elem ceiling)
        return Exact16BitPatch(numel=n, payload_bytes=raw_split, is_raw_fallback=True, nonzero_count=nz)

    def decode_apply(self, rec_u16: Sequence[int]) -> List[int]:
        raw = self.payload_bytes if self.is_raw_fallback else zlib.decompress(self.payload_bytes)
        n = self.numel
        hi = raw[:n]
        lo = raw[n : 2 * n]
        return [rec_u16[i] ^ ((hi[i] << 8) | lo[i]) for i in range(n)]


@dataclass
class BitPlaneTensor:
    """
    Hole-free Radix-16 3-plane tensor representation with shared group scales
    and optional exact 16-bit lossless residual patch.

    Representation:
      - Plane 0 (`p0_packed`): signed 4-bit in [-7, 7]
      - Plane 1 (`p1_packed`): hole-free unsigned 4-bit in [0, 15]
      - Plane 2 (`p2_packed`): hole-free unsigned 4-bit in [0, 15]
      - Tier 1: s_g * q0
      - Tier 2: s_g * (q0 - 0.5 + (q1_u + 0.5) / 16)
      - Tier 3: s_g * (q0 - 0.5 + q1_u / 16 + q2_u / 256) XOR exact_patch
    """
    shape: Tuple[int, ...]
    numel: int
    group_size: int
    scale_mode: str  # "e8m0" or "fp16"
    p0_packed: bytes
    p1_packed: bytes
    p2_packed: bytes
    scales: List[float]
    exponents: Optional[List[int]] = None
    exact_patch: Optional[Exact16BitPatch] = None
    source_16bit_sha256: Optional[str] = None

    @property
    def raw16_nbytes(self) -> int:
        return self.numel * 2

    @property
    def scale_nbytes(self) -> int:
        return len(self.scales) * (1 if self.scale_mode == "e8m0" else 2)

    @property
    def plane0_wire_bytes(self) -> int:
        return len(self.p0_packed) + self.scale_nbytes

    @property
    def plane1_wire_bytes(self) -> int:
        return len(self.p1_packed)

    @property
    def plane2_wire_bytes(self) -> int:
        patch_b = self.exact_patch.nbytes if self.exact_patch is not None else 0
        return len(self.p2_packed) + patch_b

    @property
    def total_wire_bytes(self) -> int:
        return self.plane0_wire_bytes + self.plane1_wire_bytes + self.plane2_wire_bytes

    @property
    def cold_start_speedup_ratio(self) -> float:
        """Wire-byte reduction factor for Plane-0 cold-start prefix vs raw 16-bit."""
        return self.raw16_nbytes / max(1, self.plane0_wire_bytes)


def _compute_group_scale(group_vals: Sequence[float], scale_mode: str) -> Tuple[float, Optional[int]]:
    amax = 0.0
    for v in group_vals:
        if not math.isfinite(v):
            raise ValueError("Non-finite input encountered in bit-plane quantization")
        av = abs(v)
        if av > amax:
            amax = av
    if amax == 0.0:
        if scale_mode == "e8m0":
            return E8M0_FLOOR_VAL, E8M0_MIN_EXP
        return 1e-12, None
    raw_s = amax / 7.0
    if scale_mode == "e8m0":
        if raw_s <= E8M0_FLOOR_VAL:
            return E8M0_FLOOR_VAL, E8M0_MIN_EXP
        exp = _clamp_int(math.ceil(math.log2(raw_s)), E8M0_MIN_EXP, E8M0_MAX_EXP)
        return float(2.0 ** exp), exp
    s_u16 = float32_to_bf16_u16(raw_s)
    s_q = bf16_u16_to_float32(s_u16)
    if s_q == 0.0:
        s_q = raw_s
    return s_q, None


def pack_bitplanes_py(
    values: Sequence[float],
    shape: Optional[Tuple[int, ...]] = None,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_mode: str = "e8m0",
    exact_16bit: bool = True,
) -> BitPlaneTensor:
    """
    Pack a flat sequence of finite floats into hole-free 3-plane Radix-16
    (signed Plane 0 in [-7,7], unsigned Planes 1 & 2 in [0,15]) + optional
    fallback-capped exact 16-bit XOR patch.
    """
    n = len(values)
    if shape is None:
        shape = (n,)
    src_u16 = [float32_to_bf16_u16(v) for v in values]
    src_vals = [bf16_u16_to_float32(u) for u in src_u16] if exact_16bit else [float(v) for v in values]

    n_groups = (n + group_size - 1) // group_size
    scales: List[float] = []
    exponents: Optional[List[int]] = [] if scale_mode == "e8m0" else None

    q0 = [0] * n
    q1_u = [0] * n
    q2_u = [0] * n
    rec_u16 = [0] * n

    for g in range(n_groups):
        start = g * group_size
        end = min(start + group_size, n)
        s, exp = _compute_group_scale(src_vals[start:end], scale_mode)
        scales.append(s)
        if exponents is not None and exp is not None:
            exponents.append(exp)
        inv_s = 1.0 / s
        for i in range(start, end):
            x = src_vals[i]
            v0 = _clamp_int(_round_half_even(x * inv_s), -7, 7)
            r1 = x - v0 * s
            # Hole-free unsigned [0..15] refinement eliminates asymmetric +127/256 clipping!
            u1 = (r1 * inv_s + 0.5) * 16.0
            v1 = _clamp_int(math.floor(u1), 0, 15)
            u2 = (u1 - v1) * 16.0
            v2 = _clamp_int(_round_half_even(u2), 0, 15)
            q0[i] = v0
            q1_u[i] = v1
            q2_u[i] = v2
            if exact_16bit:
                rec = s * (v0 - 0.5 + v1 / 16.0 + v2 / 256.0)
                rec_u16[i] = float32_to_bf16_u16(rec)

    patch = Exact16BitPatch.encode(src_u16, rec_u16) if exact_16bit else None
    digest = sha256_u16_list(src_u16) if exact_16bit else None

    return BitPlaneTensor(
        shape=shape,
        numel=n,
        group_size=group_size,
        scale_mode=scale_mode,
        p0_packed=pack_signed_nibbles_py(q0),
        p1_packed=pack_unsigned_nibbles_py(q1_u),
        p2_packed=pack_unsigned_nibbles_py(q2_u),
        scales=scales,
        exponents=exponents,
        exact_patch=patch,
        source_16bit_sha256=digest,
    )


def reconstruct_bitplanes_py(
    bp: BitPlaneTensor,
    tier: int = TIER_3_LOSSLESS_EXACT,
    apply_exact_patch: bool = True,
) -> Tuple[List[float], List[int]]:
    """
    Reconstruct floats & 16-bit uint16 words at the requested precision tier:
      - TIER_1_INT4_READY: Plane 0 only (symmetric 4-bit)
      - TIER_2_INT8_READY: Plane 0 + unsigned Plane 1 (midpoint-centered 8-bit)
      - TIER_3_LOSSLESS_EXACT: Plane 0 + Plane 1 + Plane 2 (+ exact XOR patch if enabled)
    """
    n = bp.numel
    gsize = bp.group_size
    q0 = unpack_signed_nibbles_py(bp.p0_packed, n)
    q1_u = unpack_unsigned_nibbles_py(bp.p1_packed, n) if tier >= TIER_2_INT8_READY else None
    q2_u = unpack_unsigned_nibbles_py(bp.p2_packed, n) if tier >= TIER_3_LOSSLESS_EXACT else None

    out_u16 = [0] * n
    for i in range(n):
        s = bp.scales[i // gsize]
        if tier == TIER_1_INT4_READY:
            acc = float(q0[i])
        elif tier == TIER_2_INT8_READY:
            acc = float(q0[i]) - 0.5 + (q1_u[i] + 0.5) / 16.0  # type: ignore[index]
        else:
            acc = float(q0[i]) - 0.5 + q1_u[i] / 16.0 + q2_u[i] / 256.0  # type: ignore[index]
        out_u16[i] = float32_to_bf16_u16(s * acc)

    if tier >= TIER_3_LOSSLESS_EXACT and apply_exact_patch and bp.exact_patch is not None:
        out_u16 = bp.exact_patch.decode_apply(out_u16)

    out_f = [bf16_u16_to_float32(u) for u in out_u16]
    return out_f, out_u16


# =============================================================================
# 2. Vectorized PyTorch / CUDA Bit-Plane Codec (Hole-Free FP16 & BF16)
# =============================================================================

if HAS_TORCH:

    def pack_nibbles_torch(q_i8: "torch.Tensor") -> "torch.Tensor":
        """Pack int8 tensor in [-8, 7] or uint8 in [0, 15] into uint8 (2 nibbles/byte)."""
        flat = q_i8.reshape(-1)
        pad = flat.numel() & 1
        if pad:
            flat = torch.cat([flat, flat.new_zeros(1)])
        pairs = flat.view(-1, 2)
        lo = pairs[:, 0].to(torch.uint8) & 0x0F
        hi = (pairs[:, 1].to(torch.uint8) & 0x0F) << 4
        return (lo | hi).contiguous()

    def unpack_nibbles_torch(packed_u8: "torch.Tensor", numel: int) -> "torch.Tensor":
        """Unpack uint8 nibble buffer back to signed int8 in [-8, 7]."""
        lo = (packed_u8 & 0x0F).to(torch.int8)
        hi = ((packed_u8 >> 4) & 0x0F).to(torch.int8)
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = torch.where(hi >= 8, hi - 16, hi)
        out = torch.stack([lo, hi], dim=-1).reshape(-1)
        return out[:numel].contiguous()

    def unpack_unsigned_nibbles_torch(packed_u8: "torch.Tensor", numel: int) -> "torch.Tensor":
        """Unpack uint8 nibble buffer back to unsigned uint8 in [0, 15]."""
        lo = packed_u8 & 0x0F
        hi = (packed_u8 >> 4) & 0x0F
        out = torch.stack([lo, hi], dim=-1).reshape(-1)
        return out[:numel].contiguous()

    @dataclass
    class TorchBitPlaneTensor:
        """GPU-resident hole-free Radix-16 3-plane tensor with exact 16-bit XOR residual."""
        shape: Tuple[int, ...]
        numel: int
        group_size: int
        dtype: "torch.dtype"
        p0_u8: "torch.Tensor"
        p1_u8: "torch.Tensor"
        p2_u8: "torch.Tensor"
        exp_i8: "torch.Tensor"
        xor_residual_i16: Optional["torch.Tensor"] = None

        @property
        def raw16_nbytes(self) -> int:
            return self.numel * 2

        @property
        def plane0_wire_bytes(self) -> int:
            return int(self.p0_u8.numel() + self.exp_i8.numel())

        @property
        def plane1_wire_bytes(self) -> int:
            return int(self.p1_u8.numel())

        @property
        def plane2_wire_bytes(self) -> int:
            pb = int(self.xor_residual_i16.numel() * 2) if self.xor_residual_i16 is not None else 0
            return int(self.p2_u8.numel() + pb)

    @torch.no_grad()
    def pack_bitplanes_torch(
        tensor: "torch.Tensor",
        group_size: int = DEFAULT_GROUP_SIZE,
        exact_16bit: bool = True,
    ) -> TorchBitPlaneTensor:
        """Vectorized hole-free 3-plane Radix-16 + E8M0 + exact 16-bit XOR packing."""
        orig_shape = tuple(tensor.shape)
        target_dtype = tensor.dtype if tensor.dtype in (torch.float16, torch.bfloat16) else torch.float16
        x16 = tensor.to(target_dtype).contiguous().reshape(-1)
        n = x16.numel()
        n_groups = (n + group_size - 1) // group_size
        pad = n_groups * group_size - n
        x_f32 = x16.float()
        if not torch.isfinite(x_f32).all():
            raise ValueError("Non-finite input encountered in pack_bitplanes_torch")
        if pad:
            x_f32 = torch.cat([x_f32, x_f32.new_zeros(pad)])
        xg = x_f32.view(n_groups, group_size)

        amax = xg.abs().amax(dim=1)
        floor_v = 2.0 ** (-24) if target_dtype == torch.float16 else E8M0_FLOOR_VAL
        raw_s = torch.clamp(amax / 7.0, min=floor_v)
        exp = torch.ceil(torch.log2(raw_s)).clamp(E8M0_MIN_EXP, E8M0_MAX_EXP).to(torch.int8)
        scale = torch.pow(2.0, exp.float()).unsqueeze(1)
        inv_s = 1.0 / scale

        q0 = torch.round(xg * inv_s).clamp(-7, 7).to(torch.int8)
        r1 = xg - q0.float() * scale
        u1 = (r1 * inv_s + 0.5) * 16.0
        q1_u = torch.floor(u1).clamp(0, 15).to(torch.uint8)
        u2 = (u1 - q1_u.float()) * 16.0
        q2_u = torch.round(u2).clamp(0, 15).to(torch.uint8)

        xor_dense = None
        if exact_16bit:
            rec_f32 = (scale * (q0.float() - 0.5 + q1_u.float() * (1.0 / 16.0) + q2_u.float() * (1.0 / 256.0))).reshape(-1)[:n]
            rec16 = rec_f32.to(target_dtype).contiguous()
            xor_dense = torch.bitwise_xor(x16.view(torch.int16), rec16.view(torch.int16)).contiguous()

        return TorchBitPlaneTensor(
            shape=orig_shape,
            numel=n,
            group_size=group_size,
            dtype=target_dtype,
            p0_u8=pack_nibbles_torch(q0.reshape(-1)[:n]),
            p1_u8=pack_nibbles_torch(q1_u.reshape(-1)[:n]),
            p2_u8=pack_nibbles_torch(q2_u.reshape(-1)[:n]),
            exp_i8=exp.contiguous(),
            xor_residual_i16=xor_dense,
        )

    @torch.no_grad()
    def reconstruct_bitplanes_torch(
        bp: TorchBitPlaneTensor,
        tier: int = TIER_3_LOSSLESS_EXACT,
    ) -> "torch.Tensor":
        """Reconstruct 16-bit tensor at Tier 1 (4b), Tier 2 (8b), or Tier 3 (0-ULP exact)."""
        n = bp.numel
        gsize = bp.group_size
        n_groups = bp.exp_i8.numel()
        pad = n_groups * gsize - n

        q0 = unpack_nibbles_torch(bp.p0_u8, n).float()
        if tier == TIER_1_INT4_READY:
            acc = q0
        elif tier == TIER_2_INT8_READY:
            q1_u = unpack_unsigned_nibbles_torch(bp.p1_u8, n).float()
            acc = q0 - 0.5 + (q1_u + 0.5) * (1.0 / 16.0)
        else:
            q1_u = unpack_unsigned_nibbles_torch(bp.p1_u8, n).float()
            q2_u = unpack_unsigned_nibbles_torch(bp.p2_u8, n).float()
            acc = q0 - 0.5 + q1_u * (1.0 / 16.0) + q2_u * (1.0 / 256.0)

        if pad:
            acc = torch.cat([acc, acc.new_zeros(pad)])
        scale = torch.pow(2.0, bp.exp_i8.float()).unsqueeze(1)
        out16 = (acc.view(n_groups, gsize) * scale).reshape(-1)[:n].to(bp.dtype).contiguous()

        if tier >= TIER_3_LOSSLESS_EXACT and bp.xor_residual_i16 is not None:
            out16 = torch.bitwise_xor(out16.view(torch.int16), bp.xor_residual_i16).view(bp.dtype)

        return out16.view(bp.shape)


# =============================================================================
# 3. Zero-Dequant GEMM, Exact Group-128 Serving GEMM, and E8M0 ReduceScatter
# =============================================================================

@dataclass
class ZeroDequantMatmulResult:
    """Output and accounting from Zero-Dequant integer collective + direct GEMM."""
    output: Any
    wire_bytes_sent: int
    baseline16_wire_bytes: int
    hbm_dequant_bytes_saved: int

    @property
    def wire_compression_ratio(self) -> float:
        return self.baseline16_wire_bytes / max(1, self.wire_bytes_sent)


def quantize_rowwise_int8_py(mat: Sequence[Sequence[float]]) -> Tuple[List[List[int]], List[float]]:
    """Row-wise symmetric INT8 quantization with zero-row guard (pure Python)."""
    q_mat: List[List[int]] = []
    scales: List[float] = []
    for row in mat:
        amax = max((abs(v) for v in row), default=0.0)
        s = (amax / 127.0) if amax > 0.0 else 1e-12
        inv_s = 1.0 / s
        q_mat.append([_clamp_int(_round_half_even(v * inv_s), -127, 127) for v in row])
        scales.append(s)
    return q_mat, scales


def zero_dequant_int8_gemm_py(
    x_i8: Sequence[Sequence[int]],
    sx: Sequence[float],
    w_i8: Sequence[Sequence[int]],
    sw: Sequence[float],
) -> Tuple[List[List[float]], List[List[int]]]:
    """
    Separable per-row INT8xINT8 -> INT32 accumulator -> outer-product scale epilogue.
    Valid when K <= floor((2^31-1)/127^2) = 133,144 (strictly overflow-free).
    """
    m = len(x_i8)
    n = len(w_i8)
    k = len(x_i8[0]) if m > 0 else 0
    acc_i32 = [[0] * n for _ in range(m)]
    out_f = [[0.0] * n for _ in range(m)]
    for i in range(m):
        xi = x_i8[i]
        sxi = sx[i]
        for j in range(n):
            wj = w_i8[j]
            s = 0
            for t in range(k):
                s += xi[t] * wj[t]
            acc_i32[i][j] = s
            out_f[i][j] = float(s) * (sxi * sw[j])
    return out_f, acc_i32


def exact_group128_gemm_py(
    x_i8: Sequence[Sequence[int]],
    sx: Sequence[float],
    w_q: Sequence[Sequence[int]],
    sw_groups: Sequence[Sequence[float]],
    group_size: int = DEFAULT_GROUP_SIZE,
) -> List[List[float]]:
    """
    Mathematically exact Group-G progressive serving GEMM:
      Y_{i,j} = sx[i] * sum_g sw_groups[j][g] * sum_{k in g} x_i8[i][k] * w_q[j][k].
    Preserves exact per-group weight scaling (never collapses distinct group scales into
    a single outer-product scalar).
    """
    m = len(x_i8)
    n = len(w_q)
    k = len(x_i8[0]) if m > 0 else 0
    n_groups = (k + group_size - 1) // group_size
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        xi = x_i8[i]
        sxi = sx[i]
        for j in range(n):
            wj = w_q[j]
            swj = sw_groups[j]
            acc = 0.0
            for g in range(n_groups):
                start = g * group_size
                end = min(start + group_size, k)
                dot_g = 0
                for t in range(start, end):
                    dot_g += xi[t] * wj[t]
                acc += float(dot_g) * swj[g]
            out[i][j] = sxi * acc
    return out


def e8m0_reduce_scatter_sim_py(
    rank_tensors: Sequence[Sequence[float]],
    group_size: int = DEFAULT_GROUP_SIZE,
    plane_bits: int = 8,
    error_feedback: Optional[List[List[float]]] = None,
) -> Tuple[List[List[float]], Dict[str, Any]]:
    """
    Overflow-free, metadata-accounted E8M0 Shared-Exponent Integer ReduceScatter.

    Crucial ordering for Error Feedback (EF-BitPlane):
      Step 1 adds the local error-feedback residual `g + eps` BEFORE extracting local
      E8M0 exponents `e_g`, ensuring accumulated residuals cannot remain permanently
      clipped beneath a smaller group scale.
    """
    world = len(rank_tensors)
    assert world >= 1
    n = len(rank_tensors[0])
    assert n % world == 0, "Tensor length must be divisible by world size"
    shard_n = n // world
    n_groups = (n + group_size - 1) // group_size
    qmax = 127 if plane_bits == 8 else 7

    # Step 1: Add local error-feedback residual BEFORE exponent extraction!
    eff_tensors: List[List[float]] = []
    for r in range(world):
        if error_feedback is not None:
            eff_tensors.append([rank_tensors[r][i] + error_feedback[r][i] for i in range(n)])
        else:
            eff_tensors.append([float(v) for v in rank_tensors[r]])

    # Step 2: Local E8M0 exponents -> Global MAX exponent (with zero/subnormal floor)
    exp_max = [E8M0_MIN_EXP] * n_groups
    for r in range(world):
        t = eff_tensors[r]
        for g in range(n_groups):
            s0 = g * group_size
            s1 = min(s0 + group_size, n)
            amax = max((abs(t[i]) for i in range(s0, s1)), default=0.0)
            raw_s = amax / float(qmax)
            if raw_s > E8M0_FLOOR_VAL:
                e = _clamp_int(math.ceil(math.log2(raw_s)), E8M0_MIN_EXP, E8M0_MAX_EXP)
                if e > exp_max[g]:
                    exp_max[g] = e

    # Step 3: Quantize onto common dyadic grid & update telescoping residual
    q_ranks: List[List[int]] = []
    for r in range(world):
        t = eff_tensors[r]
        qr = [0] * n
        for g in range(n_groups):
            s0 = g * group_size
            s1 = min(s0 + group_size, n)
            scale = float(2.0 ** exp_max[g])
            inv_s = 1.0 / scale
            for i in range(s0, s1):
                qv = _clamp_int(_round_half_even(t[i] * inv_s), -qmax, qmax)
                qr[i] = qv
                if error_feedback is not None:
                    error_feedback[r][i] = t[i] - qv * scale
        q_ranks.append(qr)

    # Step 4 & 5: All-to-All shard exchange + overflow-free local INT32 Abelian sum
    reduced_shards: List[List[float]] = []
    reduced_i32_shards: List[List[int]] = []
    for owner in range(world):
        start = owner * shard_n
        acc_i32 = [0] * shard_n
        for src in range(world):
            q_src = q_ranks[src]
            for j in range(shard_n):
                acc_i32[j] += q_src[start + j]
        reduced_i32_shards.append(acc_i32)
        out_f = [acc_i32[j] * float(2.0 ** exp_max[(start + j) // group_size]) for j in range(shard_n)]
        reduced_shards.append(out_f)

    # Exact metadata-inclusive wire byte accounting per rank
    payload_bytes_per_rank = int(((world - 1) / world) * n * (plane_bits / 8.0))
    exp_bytes_per_rank = int(2 * ((world - 1) / world) * n_groups)
    total_wire_per_rank = payload_bytes_per_rank + exp_bytes_per_rank
    raw16_wire_per_rank = int(((world - 1) / world) * n * 2)

    stats = {
        "world_size": world,
        "numel": n,
        "plane_bits": plane_bits,
        "wire_bytes_per_rank": total_wire_per_rank,
        "raw16_wire_bytes_per_rank": raw16_wire_per_rank,
        "wire_reduction_factor": raw16_wire_per_rank / max(1, total_wire_per_rank),
        "reduced_i32_shards": reduced_i32_shards,
        "exp_max": exp_max,
    }
    return reduced_shards, stats


if HAS_TORCH:

    class ZeroDequantCollectiveEngine:
        """
        Production PyTorch + NCCL Zero-Dequant Integer Collective Engine.

        Note on `torch._int_mm`:
          - Requires `M > 16`, `M % 8 == 0`, `K % 8 == 0`, `N % 8 == 0` on CUDA;
            rows with `1 <= M <= 16` are padded to `max(32, ceil_8(M))` and sliced back.
          - Returns `INT32` accumulator; outer-product scaling executes as a separate
            FP32 epilogue kernel in stock PyTorch 2.3+.
        """

        def __init__(self, group: Any = None, group_size: int = DEFAULT_GROUP_SIZE) -> None:
            self.group = group
            self.group_size = group_size

        @staticmethod
        @torch.no_grad()
        def quantize_tokens_int8(x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            amax = x.abs().amax(dim=-1, keepdim=True).float()
            scale = torch.clamp(amax / 127.0, min=1e-12)
            q_i8 = torch.round(x.float() / scale).clamp(-127, 127).to(torch.int8).contiguous()
            return q_i8, scale.squeeze(-1).to(torch.float32).contiguous()

        @staticmethod
        @torch.no_grad()
        def quantize_tokens_int4_plane0(x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            amax = x.abs().amax(dim=-1, keepdim=True).float()
            scale = torch.clamp(amax / 7.0, min=1e-12)
            q_i8 = torch.round(x.float() / scale).clamp(-7, 7).to(torch.int8)
            packed = pack_nibbles_torch(q_i8).view(x.shape[0], -1).contiguous()
            return packed, scale.squeeze(-1).to(torch.float32).contiguous()

        @staticmethod
        @torch.no_grad()
        def direct_int8_gemm(
            x_i8: "torch.Tensor",
            x_scale: "torch.Tensor",
            w_t_i8: "torch.Tensor",
            w_scale: "torch.Tensor",
            out_dtype: "torch.dtype" = torch.float16,
        ) -> "torch.Tensor":
            """Zero-dequant activation INT8xINT8 -> INT32 (`torch._int_mm`) + outer-product scale."""
            m, k = x_i8.shape
            n = w_t_i8.shape[1]
            if m == 0:
                return torch.empty((0, n), device=x_i8.device, dtype=out_dtype)
            if x_i8.is_cuda and hasattr(torch, "_int_mm") and (k % 8 == 0) and (n % 8 == 0):
                if m > 16 and (m % 8 == 0):
                    acc_i32 = torch._int_mm(x_i8, w_t_i8)
                else:
                    m_pad = max(32, ((m + 7) // 8) * 8)
                    x_pad = torch.zeros((m_pad, k), device=x_i8.device, dtype=torch.int8)
                    x_pad[:m] = x_i8
                    acc_i32 = torch._int_mm(x_pad, w_t_i8)[:m]
            else:
                acc_i32 = torch.matmul(x_i8.to(torch.int32), w_t_i8.to(torch.int32))
            out = acc_i32.float() * x_scale.unsqueeze(1) * w_scale.unsqueeze(0)
            return out.to(out_dtype)

        @torch.no_grad()
        def moe_all_to_all_zero_dequant_gemm(
            self,
            x_in: "torch.Tensor",
            w_expert_t_i8: "torch.Tensor",
            w_expert_scale: "torch.Tensor",
            send_splits: List[int],
            recv_splits: List[int],
            wire_bits: int = 8,
        ) -> ZeroDequantMatmulResult:
            m_send, k = x_in.shape
            m_recv = sum(recv_splits)
            use_dist = dist is not None and dist.is_available() and dist.is_initialized()
            out_dtype = x_in.dtype

            if wire_bits == 8:
                q_send, s_send = self.quantize_tokens_int8(x_in)
                row_b = k + 16
                send_fused = torch.zeros((m_send, row_b), device=x_in.device, dtype=torch.uint8)
                send_fused[:, :k].copy_(q_send.view(torch.uint8))
                send_fused[:, k : k + 4].copy_(s_send.view(torch.uint8).view(m_send, 4))
                recv_fused = torch.empty((m_recv, row_b), device=x_in.device, dtype=torch.uint8)
                if use_dist:
                    dist.all_to_all_single(recv_fused, send_fused, recv_splits, send_splits, group=self.group)
                else:
                    recv_fused.copy_(send_fused)
                q_recv = recv_fused[:, :k].contiguous().view(torch.int8)
                s_recv = recv_fused[:, k : k + 4].contiguous().view(torch.float32).reshape(m_recv)
                y = self.direct_int8_gemm(q_recv, s_recv, w_expert_t_i8, w_expert_scale, out_dtype=out_dtype)
                wire_bytes = int(send_fused.numel())
            elif wire_bits == 4:
                q_send_p0, s_send = self.quantize_tokens_int4_plane0(x_in)
                half_k = k // 2
                row_b = half_k + 16
                send_fused = torch.zeros((m_send, row_b), device=x_in.device, dtype=torch.uint8)
                send_fused[:, :half_k].copy_(q_send_p0)
                send_fused[:, half_k : half_k + 4].copy_(s_send.view(torch.uint8).view(m_send, 4))
                recv_fused = torch.empty((m_recv, row_b), device=x_in.device, dtype=torch.uint8)
                if use_dist:
                    dist.all_to_all_single(recv_fused, send_fused, recv_splits, send_splits, group=self.group)
                else:
                    recv_fused.copy_(send_fused)
                p_recv = recv_fused[:, :half_k].contiguous()
                s_recv = recv_fused[:, half_k : half_k + 4].contiguous().view(torch.float32).reshape(m_recv)
                q_recv_i8 = unpack_nibbles_torch(p_recv.reshape(-1), m_recv * k).view(m_recv, k)
                y = self.direct_int8_gemm(q_recv_i8, s_recv, w_expert_t_i8, w_expert_scale, out_dtype=out_dtype)
                wire_bytes = int(send_fused.numel())
            else:
                raise ValueError(f"Unsupported wire_bits={wire_bits}; expected 4 or 8")

            baseline16_wire = int(m_send * k * 2)
            hbm_saved = int(m_recv * k * 2 * 2)
            return ZeroDequantMatmulResult(
                output=y,
                wire_bytes_sent=wire_bytes,
                baseline16_wire_bytes=baseline16_wire,
                hbm_dequant_bytes_saved=hbm_saved,
            )

        @torch.no_grad()
        def reduce_scatter_e8m0_int(
            self,
            grad: "torch.Tensor",
            plane_bits: int = 8,
            ef_buffer: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            use_dist = dist is not None and dist.is_available() and dist.is_initialized()
            world = dist.get_world_size(self.group) if use_dist else 1
            rank = dist.get_rank(self.group) if use_dist else 0

            # Step 1: Add EF residual BEFORE exponent extraction!
            flat = grad.reshape(-1).float()
            if ef_buffer is not None:
                flat = flat + ef_buffer.reshape(-1).float()
            n = flat.numel()
            assert n % world == 0, f"numel {n} must be divisible by world_size {world}"
            shard_n = n // world
            gsize = self.group_size
            assert shard_n % gsize == 0, f"shard_n {shard_n} must be divisible by group_size {gsize}"
            n_groups = n // gsize
            qmax = 127 if plane_bits == 8 else 7

            xg = flat.view(n_groups, gsize)
            amax = xg.abs().amax(dim=1)
            raw_s = torch.clamp(amax / float(qmax), min=E8M0_FLOOR_VAL)
            exp_i32 = torch.ceil(torch.log2(raw_s)).clamp(E8M0_MIN_EXP, E8M0_MAX_EXP).to(torch.int32)
            if use_dist:
                dist.all_reduce(exp_i32, op=dist.ReduceOp.MAX, group=self.group)
            scale = torch.pow(2.0, exp_i32.float()).unsqueeze(1)

            q_i8 = torch.round(xg / scale).clamp(-qmax, qmax).to(torch.int8)
            if ef_buffer is not None:
                ef_buffer.reshape(-1).copy_((xg - q_i8.float() * scale).reshape(-1).to(ef_buffer.dtype))

            if plane_bits == 8:
                send_buf = q_i8.reshape(world, shard_n).contiguous()
                recv_buf = torch.empty_like(send_buf)
                if use_dist:
                    dist.all_to_all_single(recv_buf, send_buf, group=self.group)
                else:
                    recv_buf.copy_(send_buf)
                acc_i32 = recv_buf.to(torch.int32).sum(dim=0)
            elif plane_bits == 4:
                send_p0 = pack_nibbles_torch(q_i8.reshape(-1)).view(world, shard_n // 2).contiguous()
                recv_p0 = torch.empty_like(send_p0)
                if use_dist:
                    dist.all_to_all_single(recv_p0, send_p0, group=self.group)
                else:
                    recv_p0.copy_(send_p0)
                recv_i8 = unpack_nibbles_torch(recv_p0.reshape(-1), world * shard_n).view(world, shard_n)
                acc_i32 = recv_i8.to(torch.int32).sum(dim=0)
            else:
                raise ValueError(f"Unsupported plane_bits={plane_bits}")

            g_per_shard = shard_n // gsize
            shard_exp = exp_i32[rank * g_per_shard : (rank + 1) * g_per_shard].to(torch.int8)
            shard_scale = torch.pow(2.0, shard_exp.float()).unsqueeze(1)
            out_t = (acc_i32.view(g_per_shard, gsize).float() * shard_scale).reshape(-1).to(grad.dtype)
            return out_t, acc_i32, shard_exp

        @torch.no_grad()
        def all_reduce_e8m0_int(
            self,
            tensor_in: "torch.Tensor",
            plane_bits: int = 8,
            ef_buffer: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            """E8M0 AllReduce = ReduceScatter(INT8/INT4) + re-quantized AllGather(INT8/INT4)."""
            use_dist = dist is not None and dist.is_available() and dist.is_initialized()
            world = dist.get_world_size(self.group) if use_dist else 1
            shard_t, _, _ = self.reduce_scatter_e8m0_int(
                tensor_in, plane_bits=plane_bits, ef_buffer=ef_buffer
            )
            if not use_dist or world == 1:
                return shard_t.view(tensor_in.shape)

            gsize = self.group_size
            shard_n = shard_t.numel()
            g_per_shard = shard_n // gsize
            qmax = 127 if plane_bits == 8 else 7
            sg = shard_t.float().view(g_per_shard, gsize)
            amax = sg.abs().amax(dim=1)
            raw_s = torch.clamp(amax / float(qmax), min=E8M0_FLOOR_VAL)
            s_exp = torch.ceil(torch.log2(raw_s)).clamp(E8M0_MIN_EXP, E8M0_MAX_EXP).to(torch.int8)
            s_scale = torch.pow(2.0, s_exp.float()).unsqueeze(1)
            q_shard = torch.round(sg / s_scale).clamp(-qmax, qmax).to(torch.int8)

            all_exp = torch.empty((world, g_per_shard), device=tensor_in.device, dtype=torch.int8)
            dist.all_gather_into_tensor(all_exp, s_exp, group=self.group)

            if plane_bits == 8:
                all_q = torch.empty((world, shard_n), device=tensor_in.device, dtype=torch.int8)
                dist.all_gather_into_tensor(all_q, q_shard.reshape(-1), group=self.group)
                full_q = all_q.reshape(-1, gsize).float()
            else:
                p_shard = pack_nibbles_torch(q_shard.reshape(-1))
                all_p = torch.empty((world, shard_n // 2), device=tensor_in.device, dtype=torch.uint8)
                dist.all_gather_into_tensor(all_p, p_shard, group=self.group)
                full_q = unpack_nibbles_torch(all_p.reshape(-1), world * shard_n).view(-1, gsize).float()

            full_scale = torch.pow(2.0, all_exp.reshape(-1).float()).unsqueeze(1)
            return (full_q * full_scale).reshape(tensor_in.shape).to(tensor_in.dtype)


# =============================================================================
# 4. Progressive Bit-Plane Streamer & Bounded-Floor Congestion-Aware Pacer
# =============================================================================

@dataclass
class CongestionAwarePacer:
    """
    Adaptive scavenger pacer with explicit bounded-progress floor (`max_consecutive_yields`).

    Progress guarantee:
      - Under normal idle gaps (`tau_idle >= min_chunk_bytes / link_rate + tau_sync`),
        background chunks execute purely inside idle gaps.
      - Under adversarial ultra-short idle gaps (`tau_idle < min_chunk_bytes / link_rate`),
        the bounded progress floor (`max_consecutive_yields`, corresponding to a small
        reserved minimum background share) forces 1 `min_chunk_bytes` quantum so
        completion time remains strictly bounded (starvation-free by construction).
    """
    baseline_fg_us: float = 100.0
    stall_threshold_ratio: float = 1.15
    ewma_alpha: float = 0.25
    idle_recovery_alpha: float = 0.65
    min_chunk_bytes: int = 64 * 1024
    max_chunk_bytes: int = 4 * 1024 * 1024
    max_consecutive_yields: int = 20  # >= ~5% floor guarantee against adversarial short gaps
    ewma_fg_us: float = field(init=False)
    last_fg_us: float = field(init=False)
    current_chunk_bytes: int = field(init=False)
    consecutive_yields: int = 0
    yield_events: int = 0
    floor_grants: int = 0
    chunks_sent: int = 0

    def __post_init__(self) -> None:
        self.ewma_fg_us = self.baseline_fg_us
        self.last_fg_us = self.baseline_fg_us
        self.current_chunk_bytes = self.max_chunk_bytes // 4

    def observe_foreground(self, fg_lat_us: float) -> None:
        self.last_fg_us = fg_lat_us
        thresh = self.baseline_fg_us * self.stall_threshold_ratio
        alpha = self.idle_recovery_alpha if fg_lat_us <= thresh else self.ewma_alpha
        self.ewma_fg_us = alpha * fg_lat_us + (1.0 - alpha) * self.ewma_fg_us

    def should_yield(self, fg_active: bool) -> bool:
        thresh = self.baseline_fg_us * self.stall_threshold_ratio
        congested = (self.last_fg_us > thresh) and (self.ewma_fg_us > thresh)
        if fg_active or congested:
            if self.consecutive_yields >= self.max_consecutive_yields:
                # Bounded minimum-progress floor: grant 1 min_chunk_bytes quantum!
                self.consecutive_yields = 0
                self.floor_grants += 1
                self.current_chunk_bytes = self.min_chunk_bytes
                return False
            self.consecutive_yields += 1
            self.yield_events += 1
            self.current_chunk_bytes = max(self.min_chunk_bytes, self.current_chunk_bytes // 2)
            return True
        self.consecutive_yields = 0
        self.current_chunk_bytes = min(self.max_chunk_bytes, int(self.current_chunk_bytes * 1.25))
        return False


@dataclass
class ProgressiveStreamStats:
    """End-to-end telemetry for a progressive bit-plane model/checkpoint transfer."""
    tensor_raw16_bytes: int
    plane0_bytes: int
    plane1_bytes: int
    plane2_bytes: int
    total_wire_bytes: int
    ttfs_plane0_ms: float
    raw16_full_transfer_ms: float
    plane1_ready_ms: float
    lossless_ready_ms: float
    cold_start_speedup: float
    total_wire_ratio_vs_raw16: float
    foreground_stalls: int
    yield_events: int
    floor_grants: int
    bit_exact_verified: bool
    source_sha256: Optional[str]
    reconstructed_sha256: Optional[str]


class ProgressiveBitPlaneStreamer:
    """Progressive Bit-Plane Model, Checkpoint & Telemetry Streamer."""

    def __init__(
        self,
        link_gbps: float = 100.0,
        chunk_bytes: int = 256 * 1024,
        pacer: Optional[CongestionAwarePacer] = None,
    ) -> None:
        self.link_gbps = link_gbps
        self.link_bytes_per_ms = (link_gbps * 1e9 / 8.0) / 1000.0
        self.chunk_bytes = chunk_bytes
        self.pacer = pacer or CongestionAwarePacer()
        self.active_tier: int = TIER_0_UNREADY
        self.tier_history: List[Tuple[float, int]] = []

    def simulate_progressive_stream(
        self,
        bp: BitPlaneTensor,
        fg_busy_schedule: Optional[Callable[[float], Tuple[bool, float]]] = None,
        slot_ms: float = 0.05,
    ) -> ProgressiveStreamStats:
        t_ms = 0.0
        self.active_tier = TIER_0_UNREADY
        self.tier_history = [(0.0, TIER_0_UNREADY)]
        fg_stalls = 0

        ttfs_ms = bp.plane0_wire_bytes / self.link_bytes_per_ms
        t_ms += ttfs_ms
        self.active_tier = TIER_1_INT4_READY
        self.tier_history.append((t_ms, TIER_1_INT4_READY))

        def _stream_bg(rem_bytes: int) -> float:
            nonlocal t_ms, fg_stalls
            while rem_bytes > 0:
                if fg_busy_schedule is not None:
                    fg_busy, fg_lat_us = fg_busy_schedule(t_ms)
                    self.pacer.observe_foreground(fg_lat_us)
                    if self.pacer.should_yield(fg_busy):
                        t_ms += slot_ms
                        continue
                send_now = min(rem_bytes, self.pacer.current_chunk_bytes)
                tx_ms = send_now / self.link_bytes_per_ms
                if fg_busy_schedule is not None:
                    fg_busy_end, _ = fg_busy_schedule(t_ms + tx_ms * 0.5)
                    if fg_busy_end and tx_ms > slot_ms:
                        fg_stalls += 1
                t_ms += tx_ms
                rem_bytes -= send_now
                self.pacer.chunks_sent += 1
            return t_ms

        p1_done_ms = _stream_bg(bp.plane1_wire_bytes)
        self.active_tier = TIER_2_INT8_READY
        self.tier_history.append((p1_done_ms, TIER_2_INT8_READY))

        p2_done_ms = _stream_bg(bp.plane2_wire_bytes)
        self.active_tier = TIER_3_LOSSLESS_EXACT
        self.tier_history.append((p2_done_ms, TIER_3_LOSSLESS_EXACT))

        _, rec_u16 = reconstruct_bitplanes_py(bp, tier=TIER_3_LOSSLESS_EXACT)
        rec_sha = sha256_u16_list(rec_u16)
        exact_ok = (bp.source_16bit_sha256 is not None) and (rec_sha == bp.source_16bit_sha256)

        raw16_full_ms = bp.raw16_nbytes / self.link_bytes_per_ms
        return ProgressiveStreamStats(
            tensor_raw16_bytes=bp.raw16_nbytes,
            plane0_bytes=bp.plane0_wire_bytes,
            plane1_bytes=bp.plane1_wire_bytes,
            plane2_bytes=bp.plane2_wire_bytes,
            total_wire_bytes=bp.total_wire_bytes,
            ttfs_plane0_ms=ttfs_ms,
            raw16_full_transfer_ms=raw16_full_ms,
            plane1_ready_ms=p1_done_ms,
            lossless_ready_ms=p2_done_ms,
            cold_start_speedup=raw16_full_ms / max(1e-9, ttfs_ms),
            total_wire_ratio_vs_raw16=bp.total_wire_bytes / max(1, bp.raw16_nbytes),
            foreground_stalls=fg_stalls,
            yield_events=self.pacer.yield_events,
            floor_grants=self.pacer.floor_grants,
            bit_exact_verified=exact_ok,
            source_sha256=bp.source_16bit_sha256,
            reconstructed_sha256=rec_sha,
        )


# =============================================================================
# 5. Built-In Zero-Dependency Self-Test (`self_test()`)
# =============================================================================

def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(1e-12, na * nb)


def _det_signal(n: int, scale: float = 0.04, seed_offset: int = 0) -> List[float]:
    """Cross-Python-version bit-deterministic pseudo-Gaussian sequence."""
    out = [0.0] * n
    for i in range(n):
        t = float(i + 1 + seed_offset)
        v = (
            math.sin(t * 0.7131)
            + math.cos(t * 1.3729)
            + math.sin(t * 2.9173)
            + math.cos(t * 5.1297)
        ) * 0.5
        out[i] = v * scale
    return out


def self_test() -> Dict[str, Any]:
    """Comprehensive cross-Python-version deterministic CPU self-test."""
    # 1. Hole-Free 3-Plane Codec + Bit-Exact 0-ULP 16-bit Recovery + Symmetric +127/256 check!
    sym_vals = [7.0, 127.0 / 256.0, -127.0 / 256.0, 0.0] + [0.0] * 124
    bp_sym = pack_bitplanes_py(sym_vals, shape=(128,), group_size=128, scale_mode="e8m0", exact_16bit=False)
    f_sym_nopatch, _ = reconstruct_bitplanes_py(bp_sym, tier=TIER_3_LOSSLESS_EXACT, apply_exact_patch=False)
    assert abs(f_sym_nopatch[1] - (127.0 / 256.0)) <= (1.0 / 256.0), f"Asymmetric clip regression: {f_sym_nopatch[1]}"
    assert abs(f_sym_nopatch[2] - (-127.0 / 256.0)) <= (1.0 / 256.0), f"Negative sym regression: {f_sym_nopatch[2]}"

    n = 2048
    raw_vals = _det_signal(n, scale=0.04, seed_offset=17)
    for idx, amp in ((7, 0.22), (519, -0.25), (1025, 0.20), (1999, -0.24)):
        raw_vals[idx] = amp
    for idx in (12, 250, 777, 1500):
        raw_vals[idx] = 1e-5

    src_u16 = [float32_to_bf16_u16(v) for v in raw_vals]
    src_f = [bf16_u16_to_float32(u) for u in src_u16]
    bp = pack_bitplanes_py(raw_vals, shape=(16, 128), group_size=128, scale_mode="fp16", exact_16bit=True)

    f_t1, _ = reconstruct_bitplanes_py(bp, tier=TIER_1_INT4_READY)
    f_t2, _ = reconstruct_bitplanes_py(bp, tier=TIER_2_INT8_READY)
    f_t3, u16_t3 = reconstruct_bitplanes_py(bp, tier=TIER_3_LOSSLESS_EXACT)

    cos_t1 = _cosine_sim(src_f, f_t1)
    cos_t2 = _cosine_sim(src_f, f_t2)
    cos_t3 = _cosine_sim(src_f, f_t3)
    bit_diffs_t3 = sum(1 for a, b in zip(src_u16, u16_t3) if a != b)
    total_wire_ratio = bp.total_wire_bytes / bp.raw16_nbytes
    assert bit_diffs_t3 == 0, f"Expected 0-ULP exact recovery, got {bit_diffs_t3} diffs"
    assert cos_t1 > 0.98 and cos_t2 > 0.9995 and cos_t3 > 0.9999999

    # 2. Exact Group-128 Serving GEMM check (two-group {+7,-7} scale={1,2} -> exact -7.0!)
    x_ce = [[1] + [0] * 127 + [1] + [0] * 127]
    w_ce = [[7] + [0] * 127 + [-7] + [0] * 127]
    y_ce = exact_group128_gemm_py(x_ce, [1.0], w_ce, [[1.0, 2.0]], group_size=128)
    assert abs(y_ce[0][0] - (-7.0)) < 1e-12, f"Group-128 GEMM failed: {y_ce[0][0]}"

    # 3. Separable Zero-Dequant INT8xINT8 -> INT32 GEMM exactness
    m, k, n_out = 16, 64, 24
    x_flat = _det_signal(m * k, scale=0.5, seed_offset=101)
    w_flat = _det_signal(n_out * k, scale=0.2, seed_offset=303)
    x_mat = [x_flat[i * k : (i + 1) * k] for i in range(m)]
    w_mat = [w_flat[j * k : (j + 1) * k] for j in range(n_out)]
    qx, sx = quantize_rowwise_int8_py(x_mat)
    qw, sw = quantize_rowwise_int8_py(w_mat)
    y_zd, _ = zero_dequant_int8_gemm_py(qx, sx, qw, sw)
    max_zd_err = max(
        abs(y_zd[i][j] - sum((qx[i][t] * sx[i]) * (qw[j][t] * sw[j]) for t in range(k)))
        for i in range(m) for j in range(n_out)
    )
    assert max_zd_err < 1e-12

    # 4. E8M0 ReduceScatter + EF-before-exponent anti-clipping verification
    ef_ce = [[0.0] * 128]
    g1 = [[7.0, 0.375] + [0.0] * 126]
    g2 = [[0.4375, 0.4375] + [0.0] * 126]
    sh1, _ = e8m0_reduce_scatter_sim_py(g1, group_size=128, plane_bits=4, error_feedback=ef_ce)
    sh2, _ = e8m0_reduce_scatter_sim_py(g2, group_size=128, plane_bits=4, error_feedback=ef_ce)
    # Step 2 must transmit > 0.4375 on coordinate 1 because residual 0.375 raised the exponent!
    assert sh2[0][1] > 0.70, f"EF residual stayed clipped: sh2[0][1]={sh2[0][1]}"

    world = 8
    n_vec = 1024
    g_common = _det_signal(n_vec, scale=0.1, seed_offset=55)
    rank_grads = [
        [g_common[i] + 0.25 * n_i for i, n_i in enumerate(_det_signal(n_vec, scale=0.1, seed_offset=1000 * r + 7))]
        for r in range(world)
    ]
    shards_i8, stats_i8 = e8m0_reduce_scatter_sim_py(rank_grads, group_size=128, plane_bits=8)
    ef_state = [[0.0] * n_vec for _ in range(world)]
    shards_i4, stats_i4 = e8m0_reduce_scatter_sim_py(
        rank_grads, group_size=128, plane_bits=4, error_feedback=ef_state
    )
    exact_sum = [sum(rank_grads[r][i] for r in range(world)) for i in range(n_vec)]
    cos_rs_i8 = _cosine_sim(exact_sum, [v for sh in shards_i8 for v in sh])
    cos_rs_i4 = _cosine_sim(exact_sum, [v for sh in shards_i4 for v in sh])
    assert cos_rs_i8 > 0.9995 and cos_rs_i4 > 0.98

    # 5. Progressive Streamer + Bounded-Floor Starvation-Free Pacer (normal + adversarial short gaps!)
    def fg_sched(t_ms: float) -> Tuple[bool, float]:
        busy = (t_ms % 0.4) < 0.2
        return (busy, 180.0 if busy else 95.0)

    pacer = CongestionAwarePacer(baseline_fg_us=100.0, max_chunk_bytes=64 * 1024)
    streamer = ProgressiveBitPlaneStreamer(link_gbps=100.0, pacer=pacer)
    s_stats = streamer.simulate_progressive_stream(bp, fg_busy_schedule=fg_sched, slot_ms=0.05)
    assert s_stats.bit_exact_verified and s_stats.foreground_stalls == 0

    # Adversarial 100%-busy schedule: bounded progress floor guarantees finite completion!
    adv_pacer = CongestionAwarePacer(baseline_fg_us=100.0, max_consecutive_yields=5)
    adv_streamer = ProgressiveBitPlaneStreamer(link_gbps=200.0, pacer=adv_pacer)
    adv_stats = adv_streamer.simulate_progressive_stream(bp, fg_busy_schedule=lambda _: (True, 250.0), slot_ms=0.002)
    assert adv_stats.bit_exact_verified and adv_stats.floor_grants > 0

    result: Dict[str, Any] = {
        "status": "PASS",
        "bitplane_codec": {
            "hole_free_pos_127_256_err": abs(f_sym_nopatch[1] - 127.0 / 256.0),
            "cos_tier1_int4": round(cos_t1, 6),
            "cos_tier2_int8": round(cos_t2, 7),
            "cos_tier3_lossless": round(cos_t3, 9),
            "tier3_16bit_bit_diffs": bit_diffs_t3,
            "cold_start_wire_ratio": round(bp.cold_start_speedup_ratio, 3),
            "total_lossless_wire_ratio_vs_16bit": round(total_wire_ratio, 4),
        },
        "group128_serving_gemm": {"two_group_exact_output": y_ce[0][0]},
        "zero_dequant_gemm": {"max_abs_err_vs_fp64_dequant": max_zd_err},
        "e8m0_reduce_scatter": {
            "world_size": world,
            "ef_residual_drain_verified": round(sh2[0][1], 4),
            "int8_cos": round(cos_rs_i8, 6),
            "int8_wire_reduction_x": round(stats_i8["wire_reduction_factor"], 3),
            "int4_cos": round(cos_rs_i4, 6),
            "int4_wire_reduction_x": round(stats_i4["wire_reduction_factor"], 3),
        },
        "progressive_stream": {
            "cold_start_speedup_x": round(s_stats.cold_start_speedup, 3),
            "foreground_stalls_discrete": s_stats.foreground_stalls,
            "adversarial_floor_grants": adv_stats.floor_grants,
            "bit_exact_sha256_match": s_stats.bit_exact_verified,
        },
    }

    if HAS_TORCH:
        for dt in (torch.float16, torch.bfloat16):
            t_src = torch.tensor(src_f, dtype=dt).view(16, 128)
            t_bp = pack_bitplanes_torch(t_src, group_size=128, exact_16bit=True)
            t_rec = reconstruct_bitplanes_torch(t_bp, tier=TIER_3_LOSSLESS_EXACT)
            assert torch.equal(t_src.view(torch.int16), t_rec.view(torch.int16)), f"Torch {dt} bit-exact failed!"
        result["torch_parity"] = "PASS_FP16_AND_BF16_0_BIT_DIFF"

    return result


if __name__ == "__main__":
    import json

    print(json.dumps(self_test(), indent=2))
