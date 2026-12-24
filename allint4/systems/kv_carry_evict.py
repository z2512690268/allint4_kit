#!/usr/bin/env python3
"""
Carry-Propagating Multi-Slice Progressive KV-Cache & Outward-Rounded Pruning Engine.

Implements three clean, self-contained primitives for progressive multi-slice
INT4 KV-cache memory management:
  1. Bit-exact carry-propagating multi-slice downgrade (`downgrade_twos_complement`
     and `downgrade_sign_magnitude_slabs`), proving exact bitwise bijection between
     two's-complement codes and packed 4-bit sign-magnitude slab layouts across all
     57,345 initial codes and all 8 monotonic downgrade paths.
  2. Zero-`log2` outward-rounded pruning and depth assignment (`prune_outward`,
     `assign_slice_depth`, `unified_fallback_indicator`) operating purely in
     normal IEEE-754 binary64 arithmetic with explicit `theta == 0` handling and
     unified fallback accounting.
  3. Prefix-slice free slab pool (`ProgressiveKVSlabPool`) tracking per-token
     depth transitions `S in {4, 3, 2, 1, 0}`, freeing dropped LSB nibbles in
     O(1) without rewriting higher slices, and reporting exact transient/post-demotion
     bit footprints.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

# IEEE-754 binary64 constants for outward-rounded pruning & depth guards
U64: float = 2.0 ** -53
DELTA_NUM: float = 2.0 ** -10
EFF: float = 1.0 - DELTA_NUM
MIN_NORM_V: float = 28672.0 * (2.0 ** -126)
MAX_NORM_V: float = 2.0 ** 126
MIN_K_DUAL: float = 2.0 ** -120

_C_DUAL_REAL = Fraction(116, 49)
C_DUAL_HI: float = (
    math.nextafter(116.0 / 49.0, math.inf)
    if Fraction(116.0 / 49.0) < _C_DUAL_REAL
    else (116.0 / 49.0)
)
_C_VO_REAL = Fraction(23, 20)
C_VO_HI: float = (
    math.nextafter(1.15, math.inf)
    if Fraction(1.15) < _C_VO_REAL
    else 1.15
)

# All 8 monotonic downgrade trajectories starting from S=4 (16-bit signed code)
ALL_DOWNGRADE_PATHS: Tuple[Tuple[int, ...], ...] = (
    (4,),
    (4, 3),
    (4, 2),
    (4, 3, 2),
    (4, 1),
    (4, 3, 1),
    (4, 2, 1),
    (4, 3, 2, 1),
)


def to_f32(x: float) -> float:
    """Round Python float to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def nextafter_f32_up(x: float) -> float:
    """Return the next representable positive IEEE-754 binary32 float above x."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<f", struct.pack("<I", bits + 1))[0]


def fp32_scale_up(amax_f64: float) -> float:
    """Outward-upward FP32 scale `s0 >= amax_f64 / 7.0` guaranteeing no clipping overflow."""
    if amax_f64 <= 0.0:
        return 1.0
    s0 = to_f32(amax_f64 / 7.0)
    if 7.0 * s0 < amax_f64:
        s0 = nextafter_f32_up(s0)
    return s0


# ---------------------------------------------------------------------------
# 1. Bit-Exact Carry-Propagating Multi-Slice Downgrade
# ---------------------------------------------------------------------------

def pack_sign_magnitude_slabs(q_s4: int) -> Tuple[int, int, int, int]:
    """
    Pack a 4-slice signed integer `q_s4 in [-28672, +28672]` into 4 nibbles:
      p0 = (sign << 3) | ((|q| >> 12) & 0x7)   (MSB nibble + sign bit)
      p1 = (|q| >> 8) & 0xF
      p2 = (|q| >> 4) & 0xF
      p3 = |q| & 0xF                            (LSB nibble)
    """
    if not (-28672 <= q_s4 <= 28672):
        raise ValueError(f"q_s4 out of range [-28672, 28672]: {q_s4}")
    neg = 1 if q_s4 < 0 else 0
    mag = abs(q_s4)
    p0 = (neg << 3) | ((mag >> 12) & 0x7)
    p1 = (mag >> 8) & 0xF
    p2 = (mag >> 4) & 0xF
    p3 = mag & 0xF
    return p0, p1, p2, p3


def unpack_sign_magnitude_slabs(slabs: Sequence[int]) -> int:
    """Reconstruct signed compact integer from `S` packed sign-magnitude nibbles."""
    if not slabs:
        return 0
    neg = (slabs[0] >> 3) & 1
    mag = slabs[0] & 0x7
    for nib in slabs[1:]:
        mag = (mag << 4) | (nib & 0xF)
    return -mag if (neg and mag > 0) else mag


def downgrade_twos_complement(q_s4: int, path: Sequence[int]) -> int:
    """
    Reference carry-propagating downgrade in two's-complement arithmetic along a
    monotonic depth trajectory `path` (e.g., `(4, 3, 1)`).
    Returns the compact signed integer at final depth `s_final = path[-1]`.
    """
    if not path or path[0] != 4:
        raise ValueError("path must start at depth 4")
    cur_tc = q_s4
    for prev_k, k in zip(path[:-1], path[1:]):
        if not (1 <= k < prev_k <= 4):
            raise ValueError(f"path must be strictly decreasing in [1..4]: {path}")
        sh = 4 * (4 - k)
        half = 1 << (sh - 1)
        qmax = 7 << (4 * (k - 1))
        qt = min((abs(cur_tc) + half) >> sh, qmax)
        cur_tc = (-qt if cur_tc < 0 else qt) << sh
    s_final = path[-1]
    return cur_tc >> (4 * (4 - s_final))


def downgrade_sign_magnitude_slabs(slabs_s4: Sequence[int], path: Sequence[int]) -> Tuple[int, Tuple[int, ...]]:
    """
    Hardware-friendly packed sign-magnitude carry-propagating downgrade along `path`.
    Each step examines only the guard bit of the dropped nibble, propagates carry
    with saturation at `7 << 4*(k-1)`, and frees dropped lower nibbles.
    Returns `(compact_signed_int, remaining_slabs_tuple)`.
    """
    if len(slabs_s4) != 4 or not path or path[0] != 4:
        raise ValueError("slabs_s4 must have 4 nibbles and path must start at 4")
    neg = (slabs_s4[0] >> 3) & 1
    cur_mag = ((slabs_s4[0] & 0x7) << 12) | ((slabs_s4[1] & 0xF) << 8) | ((slabs_s4[2] & 0xF) << 4) | (slabs_s4[3] & 0xF)
    cur_s = 4
    for k in path[1:]:
        if not (1 <= k < cur_s):
            raise ValueError(f"path must be strictly decreasing in [1..4]: {path}")
        step_bits = 4 * (cur_s - k)
        guard = (cur_mag >> (step_bits - 1)) & 1
        qmax = 7 << (4 * (k - 1))
        cur_mag = min((cur_mag >> step_bits) + guard, qmax)
        cur_s = k

    # Re-pack remaining `cur_s` nibbles (dropping freed LSB slabs)
    out_slabs = [0] * cur_s
    rem = cur_mag
    for idx in range(cur_s - 1, 0, -1):
        out_slabs[idx] = rem & 0xF
        rem >>= 4
    out_slabs[0] = ((neg if cur_mag > 0 else 0) << 3) | (rem & 0x7)
    signed_val = -cur_mag if (neg and cur_mag > 0) else cur_mag
    return signed_val, tuple(out_slabs)


def verify_carry_bijection_exhaustive() -> Dict[str, int]:
    """
    Exhaustively verify two's-complement <-> sign-magnitude packed slab bijection
    across all 57,345 signed codes [-28672, +28672] x 8 downgrade paths (458,760 checks).
    """
    diffs = 0
    total_checks = 0
    for q in range(-28672, 28673):
        slabs = pack_sign_magnitude_slabs(q)
        for path in ALL_DOWNGRADE_PATHS:
            ref = downgrade_twos_complement(q, path)
            got, rem_slabs = downgrade_sign_magnitude_slabs(slabs, path)
            if got != ref or unpack_sign_magnitude_slabs(rem_slabs) != ref or len(rem_slabs) != path[-1]:
                diffs += 1
            total_checks += 1
    return {"codes": 57345, "paths": len(ALL_DOWNGRADE_PATHS), "total_checks": total_checks, "bit_diffs": diffs}


# ---------------------------------------------------------------------------
# 2. Zero-log2 Outward-Rounded Pruning & Depth Assignment
# ---------------------------------------------------------------------------

def prune_outward(
    weights_k: Sequence[float],
    magnitudes_m: Sequence[float],
    target_bits: int,
    theta: float,
) -> Tuple[List[int], List[int], float, float]:
    """
    Zero-`log2` outward-rounded pruning with guaranteed error budget `E_prune <= theta * T_eff`.

    Domain:
      - `target_bits` integer in `{0..12}`
      - `N = len(weights_k) <= 10_000`
      - `theta in {0.0} U [2^-1000, 1.0)` (avoids subnormal binary64 underflow)

    Explicitly separates zero-contribution edges (`K_j == 0` or `M_j == 0` -> exact 0 error).
    Returns `(pruned_indices, active_indices, k_max, m_max)`.
    """
    n = len(weights_k)
    if n != len(magnitudes_m):
        raise ValueError("weights_k and magnitudes_m must have identical length")
    if not (0 <= target_bits <= 12) or n > 10000:
        raise ValueError(f"Domain violation: target_bits={target_bits}, N={n}")
    if not (theta == 0.0 or (2.0 ** -1000 <= theta < 1.0)):
        raise ValueError(f"theta must be 0.0 or in [2^-1000, 1.0), got {theta}")
    if n == 0:
        return [], [], 0.0, 0.0

    k_max = max(weights_k)
    m_max = max(magnitudes_m)
    if k_max == 0.0 or m_max == 0.0:
        return list(range(n)), [], 0.0, 0.0

    zero_edges = [j for j in range(n) if weights_k[j] == 0.0 or magnitudes_m[j] == 0.0]
    pos_edges = [j for j in range(n) if weights_k[j] > 0.0 and magnitudes_m[j] > 0.0]
    if theta == 0.0:
        return zero_edges, pos_edges, k_max, m_max

    rhos = {j: (float(weights_k[j]) / k_max) * (float(magnitudes_m[j]) / m_max) for j in pos_edges}
    order = sorted(pos_edges, key=lambda idx: (rhos[idx], idx))
    # Normal-range outward-downward RHS (strictly >= 2^-1022 on domain)
    p_rhs = ((1.0 - 16.0 * U64) * (theta * EFF)) * (2.0 ** (-target_bits))

    pruned_pos: List[int] = []
    csum = 0.0
    for step, idx in enumerate(order, start=1):
        csum = csum + rhos[idx]
        if (1.0 + (step + 16) * U64) * csum <= p_rhs:
            pruned_pos.append(idx)
        else:
            break

    pruned = zero_edges + pruned_pos
    pruned_set = set(pruned)
    active = [j for j in range(n) if j not in pruned_set]
    return pruned, active, k_max, m_max


def assign_slice_depth(
    rho_hat: float,
    active_count: int,
    target_bits: int,
    theta: float,
    mode: str = "dual",
) -> int:
    """
    Zero-`log2` outward-rounded depth selector returning `S in {1, 2, 3, 4}` or `5` (fallback).
    Uses exact power-of-two scaling `2^(B - 4S)` rather than transcendental `log2`.
    """
    c_hi = C_DUAL_HI if mode == "dual" else C_VO_HI
    rhs = (1.0 - 16.0 * U64) * ((1.0 - theta) * EFF)
    base = (1.0 + 16.0 * U64) * (c_hi * (float(active_count) * rho_hat))
    for s in (1, 2, 3, 4):
        if base * (2.0 ** (target_bits - 4 * s)) <= rhs:
            return s
    return 5


def unified_fallback_indicator(s_req: int, amax_v: float, k_ij: float, mode: str = "dual") -> int:
    """
    Unified fallback indicator `I_fb in {0, 1}` consistent across error bound, storage, and traffic:
      `I_fb = 1` iff `s_req > 4` OR value scale outside normal range OR (`mode == 'dual'` and `k_ij < 2^-120`).
    """
    v_ok = MIN_NORM_V <= amax_v <= MAX_NORM_V
    k_ok = (mode == "vo") or (k_ij >= MIN_K_DUAL)
    return 0 if (s_req <= 4 and v_ok and k_ok) else 1


# ---------------------------------------------------------------------------
# 3. Prefix-Slice Free Progressive KV Slab Pool
# ---------------------------------------------------------------------------

@dataclass
class ProgressiveKVSlabPool:
    """
    In-memory simulation of a prefix-slice-free progressive KV slab pool.
    Each token slot owns 4 independently addressable 4-bit slab planes (S=4 -> 16b).
    Demoting a token from depth `s_old` to `s_new < s_old` propagates carry into the
    kept prefix `[0..s_new-1]` and immediately frees `[s_new..s_old-1]` back to the pool.
    """
    dim: int
    slots_slabs: Dict[int, List[Tuple[int, ...]]] = field(default_factory=dict)
    depths: Dict[int, int] = field(default_factory=dict)
    freed_nibbles: int = 0
    allocated_nibbles: int = 0

    def ingest_token(self, token_id: int, q_s4_vec: Sequence[int]) -> None:
        if len(q_s4_vec) != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {len(q_s4_vec)}")
        self.slots_slabs[token_id] = [pack_sign_magnitude_slabs(int(q)) for q in q_s4_vec]
        self.depths[token_id] = 4
        self.allocated_nibbles += 4 * self.dim

    def demote_token(self, token_id: int, target_depth: int) -> int:
        """
        Monotonically downgrade `token_id` to `target_depth in {0, 1, 2, 3}`.
        Returns number of nibbles freed immediately.
        """
        cur_d = self.depths[token_id]
        if target_depth >= cur_d:
            return 0
        if target_depth < 0:
            raise ValueError("target_depth must be >= 0")

        freed_now = (cur_d - target_depth) * self.dim
        if target_depth == 0:
            self.slots_slabs[token_id] = [() for _ in range(self.dim)]
        else:
            new_slabs: List[Tuple[int, ...]] = []
            for cur_nibbles in self.slots_slabs[token_id]:
                # Carry-propagate from current depth `cur_d` directly to `target_depth`
                neg = (cur_nibbles[0] >> 3) & 1
                cur_mag = cur_nibbles[0] & 0x7
                for nib in cur_nibbles[1:]:
                    cur_mag = (cur_mag << 4) | (nib & 0xF)
                step_bits = 4 * (cur_d - target_depth)
                guard = (cur_mag >> (step_bits - 1)) & 1
                qmax = 7 << (4 * (target_depth - 1))
                new_mag = min((cur_mag >> step_bits) + guard, qmax)
                out = [0] * target_depth
                rem = new_mag
                for idx in range(target_depth - 1, 0, -1):
                    out[idx] = rem & 0xF
                    rem >>= 4
                out[0] = ((neg if new_mag > 0 else 0) << 3) | (rem & 0x7)
                new_slabs.append(tuple(out))
            self.slots_slabs[token_id] = new_slabs

        self.depths[token_id] = target_depth
        self.freed_nibbles += freed_now
        return freed_now

    def live_nibbles(self) -> int:
        return sum(d * self.dim for d in self.depths.values())

    def read_token_compact(self, token_id: int) -> List[int]:
        return [unpack_sign_magnitude_slabs(s) for s in self.slots_slabs[token_id]]


def simulate_streaming_budget_footprint(
    seq_len: int = 8192,
    chunk_size: int = 128,
    target_avg_bits: float = 4.5,
    sink_tokens: int = 4,
    recent_window: int = 64,
) -> Dict[str, float]:
    """
    Simulate chunked streaming ingestion at S=4 followed by fixed-floor prefix-slice
    demotion (S in {4, 1, 0}) and measure post-warmup transient peak vs post-demotion mean bits.
    """
    c0_b, c1_b, c4_b = 0.03125, 4.53125, 16.53125
    depths = [4] * seq_len
    pre_peak = 0.0
    post_max = 0.0
    warmup = max(1092, sink_tokens + recent_window + chunk_size)

    for c0 in range(0, seq_len, chunk_size):
        c1 = min(seq_len, c0 + chunk_size)
        if c1 >= warmup:
            pre_b = sum(c4_b if s == 4 else (c1_b if s == 1 else c0_b) for s in depths[:c1]) / c1
            pre_peak = max(pre_peak, pre_b)
        arch_end = c1 - recent_window
        if arch_end > sink_tokens:
            n_arch = arch_end - sink_tokens
            b_arch = max(
                c0_b + 0.05,
                target_avg_bits - float(sink_tokens + recent_window) * (c4_b - target_avg_bits) / max(n_arch, 1024),
            )
            frac_keep = max(0.0, min(1.0, (b_arch - c0_b) / (c1_b - c0_b)))
            n_keep = int(math.floor(n_arch * frac_keep))
            for idx in range(sink_tokens, arch_end):
                s_ff = 1 if idx >= arch_end - n_keep else 0
                depths[idx] = min(depths[idx], s_ff)
        if c1 >= warmup:
            post_b = sum(c4_b if s == 4 else (c1_b if s == 1 else c0_b) for s in depths[:c1]) / c1
            post_max = max(post_max, post_b)

    return {
        "seq_len": float(seq_len),
        "chunk_size": float(chunk_size),
        "pre_demotion_peak_bits": round(pre_peak, 4),
        "post_demotion_max_bits": round(post_max, 4),
    }


def self_test() -> Dict[str, object]:
    """Run fast standalone verification of all KV carry-evict invariants."""
    bij = verify_carry_bijection_exhaustive()
    assert bij["bit_diffs"] == 0, f"Bijection failed: {bij}"

    # Zero-theta and outward-rounded boundary checks
    z0, a0, _, _ = prune_outward([1.0], [1.0], 4, 0.0)
    assert z0 == [] and a0 == [0]
    s_req = assign_slice_depth(1.0, 1, 4, 0.25, mode="dual")
    fb = unified_fallback_indicator(s_req, 2.0 ** -120, 1.0, mode="dual")
    assert s_req == 2 and fb == 1

    # Prefix-slice free pool roundtrip check
    pool = ProgressiveKVSlabPool(dim=4)
    vec = [-28672, -1234, 5678, 28672]
    pool.ingest_token(0, vec)
    assert pool.live_nibbles() == 16
    freed = pool.demote_token(0, 2)
    assert freed == 8 and pool.live_nibbles() == 8
    assert pool.read_token_compact(0) == [downgrade_twos_complement(v, (4, 2)) for v in vec]
    freed2 = pool.demote_token(0, 1)
    assert freed2 == 4 and pool.live_nibbles() == 4
    assert pool.read_token_compact(0) == [downgrade_twos_complement(v, (4, 2, 1)) for v in vec]

    stream = simulate_streaming_budget_footprint(seq_len=8192, chunk_size=128)
    assert stream["post_demotion_max_bits"] <= 4.65
    return {"bijection": bij, "streaming_8k": stream, "status": "PASS"}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
