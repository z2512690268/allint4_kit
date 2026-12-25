#!/usr/bin/env python3
"""
q32_runtime.py — BitPlane-OS v2 Bijective Gap-Free Radix-16 Bit-Plane Arithmetic,
Epoch-RCU Reader Pinning, and Deterministic Q32 int64 Runtime.

Hardened against all mathematical & systems edge cases (with explicit scope boundaries):
  1. Gap-Free Bijective 12-bit Two's-Complement Radix-16 (`q0 in [-8,7], q1,q2 in [0,15]`):
     4,096 exact uniform levels, 0.000% residual clipping across all 3 planes!
     Unbiased midpoint reconstruction at Tier 1 (+1/2) and Tier 2 (+1/32).
  2. Explicit E5M3-Ceil scale discipline (`s_max = 122,880`, max transformed magnitude `982,560`),
     with explicit validation against NaN/Inf/out-of-domain tensors.
     SCOPE NOTE: This runtime uses `E5M3-Ceil` dyadic scales (NOT pure power-of-two `E8M0`)
     and accelerates linear-layer scalar `__dp4a` GEMM/GEMV only; groups with `sh = ex + ew + 14 < 0`
     (i.e. `ex + ew < -14`) incur deterministic right-shift sub-Q32 truncation bounded by
     `|err| < G * 2^-32` (not lossless across negative shifts).
  3. Canonical ascending-stride 7-stage FP32 FWHT-128 (`step = 1, 2, 4, 8, 16, 32, 64`,
     IEEE-754 round-to-nearest-even) so CPU & GPU produce bit-identical quantized operands!
  4. Cumulative `int64` overflow auditing (checks BOTH per-group shift AND running sum!).
  5. Epoch-RCU Reader Pinning (`EpochRcuController`) protecting pointer load THROUGH
     CUDA kernel submission + stream event completion before VMM physical unmap!
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

GROUP_SIZE = 128
KERNEL_SCHEMA_VERSION = "bitplane_q32_bijective_v3"
E5M3_S_MIN = 9.0 * (2.0 ** -18)  # u8 = 1 (1.125 * 2^-15); u8 = 0 is reserved exact-zero sentinel (s_g = 0.0)!
E5M3_S_MAX = 15.0 * (2.0 ** 13)  # u8 = 255 (122,880.0)
BIJECTIVE_3PLANE_MAX_R = 2047.0 / 256.0  # 7.99609375 (reachable Q in [-2047, +2047] of [-2048, +2047])
BIJECTIVE_2PLANE_MAX_R = 127.0 / 16.0    # 7.9375 (reachable Q_x in [-127, +127] of [-128, +127])
MAX_SUPPORTED_GROUP_ABS = E5M3_S_MAX * BIJECTIVE_3PLANE_MAX_R  # 982,560.0


class OverflowCertificationError(RuntimeError):
    """Raised fail-closed when global pre-NCCL Theorem-1 certification or runtime overflow auditing fails."""


# ============================================================================
# 1. Exact Dyadic E5M3-Ceil (u8=0 Exact Zero), Canonical FWHT-128, Bijective Radix-16
# ============================================================================

def quant_scale_e5m3_ceil(s_raw: torch.Tensor) -> torch.Tensor:
    is_zero = s_raw == 0.0
    sf = s_raw.float().clamp(min=E5M3_S_MIN, max=E5M3_S_MAX)
    m, e = torch.frexp(sf)
    mant = torch.ceil((m * 2.0 - 1.0) * 8.0)
    carry = mant >= 8.0
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    e = torch.where(carry, e, e - 1)
    out = torch.ldexp(1.0 + mant / 8.0, e)
    return torch.where(is_zero, torch.zeros_like(out), out)


def encode_e5m3_u8(s_raw: torch.Tensor) -> torch.Tensor:
    is_zero = s_raw == 0.0
    sf = quant_scale_e5m3_ceil(torch.where(is_zero, torch.full_like(s_raw.float(), E5M3_S_MIN), s_raw.float()))
    m, e = torch.frexp(sf)
    exp = (e - 1).clamp(-15, 16)
    mant = torch.round((m * 2.0 - 1.0) * 8.0).clamp(0, 7)
    code = (((exp + 15).to(torch.uint8) << 3) | mant.to(torch.uint8)).clamp(min=1)
    return torch.where(is_zero, torch.zeros_like(code), code).contiguous()


def decode_e5m3_u8(u8: torch.Tensor) -> torch.Tensor:
    is_zero = u8 == 0
    exp = ((u8 >> 3).to(torch.int32) - 15)
    mant = (u8 & 0x07).float() * 0.125
    val = torch.ldexp(1.0 + mant, exp)
    return torch.where(is_zero, torch.zeros_like(val), val)


def fwht_128_canonical(x: torch.Tensor) -> torch.Tensor:
    """
    Canonical 7-stage ascending-stride orthonormal block-128 Walsh-Hadamard Transform:
      stage s in {0,1,2,3,4,5,6}, butterfly stride = 2^s, exact FP32 add/sub,
      final scaling by IEEE-754 float32(1/sqrt(128))!
    """
    orig = x.shape
    y = x.float().reshape(-1, orig[-1] // 128, 128)
    for stage in range(7):
        step = 1 << stage
        y = y.reshape(-1, 128 // (2 * step), 2, step)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
    inv_sqrt128 = float(torch.tensor(1.0 / math.sqrt(128.0), dtype=torch.float32).item())
    return y.reshape(orig) * inv_sqrt128


def pack_4bit_u32_transposed(q_nk: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit nibbles (signed [-8,7] or unsigned [0,15]) [N, K] -> transposed [K//8, N] int32."""
    N, K = q_nk.shape
    assert K % 8 == 0, f"K={K} must be divisible by 8"
    q_i64 = (q_nk.to(torch.int64) & 0xF).view(N, K // 8, 8)
    shifts = torch.arange(8, device=q_nk.device, dtype=torch.int64) * 4
    packed_nk = (q_i64 << shifts).sum(dim=-1).to(torch.int32)
    return packed_nk.transpose(0, 1).contiguous()


def unpack_4bit_u32_transposed(packed_kn: torch.Tensor, signed: bool = True) -> torch.Tensor:
    """Unpack transposed [K//8, N] int32 -> [N, K] int8 (signed [-8,7] or unsigned [0,15])."""
    K8, N = packed_kn.shape
    w = packed_kn.transpose(0, 1).contiguous().to(torch.int32).unsqueeze(-1)
    shifts = torch.arange(8, device=packed_kn.device, dtype=torch.int32) * 4
    nib = (w >> shifts) & 0xF
    if signed:
        out = torch.where(nib >= 8, nib - 16, nib).to(torch.int8)
    else:
        out = nib.to(torch.int8)
    return out.reshape(N, K8 * 8).contiguous()


def split_3planes_g128_e5m3(
    w_nk: torch.Tensor,
    use_fwht: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Gap-free bijective 12-bit two's-complement Radix-16 decomposition (0% residual clipping!):
      Q = clamp(round(256 * (w_tilde / s_w)), -2048, +2047)
      q0 = Q >> 8           in [-8, +7] (signed 4-bit, Plane 0)
      q1 = (Q >> 4) & 0xF   in [0, 15]  (unsigned 4-bit, Plane 1)
      q2 = Q & 0xF          in [0, 15]  (unsigned 4-bit, Plane 2)
    Satisfies (q0 << 8) + (q1 << 4) + q2 == Q identically for all Q in [-2048, +2047]!
    """
    if not torch.isfinite(w_nk).all():
        raise ValueError("Non-finite weights (NaN/Inf) are unsupported in BitPlane-FS encoding.")
    N, K = w_nk.shape
    K_pad = ((K + GROUP_SIZE - 1) // GROUP_SIZE) * GROUP_SIZE
    wf = w_nk.float()
    if K_pad > K:
        wf = torch.nn.functional.pad(wf, (0, K_pad - K))
    if use_fwht:
        wf = fwht_128_canonical(wf)
    if not torch.isfinite(wf).all():
        raise ValueError("Transformed weights overflowed to NaN/Inf (exceeds finite E5M3 domain).")
    G = K_pad // GROUP_SIZE
    tg = wf.view(N, G, GROUP_SIZE)
    amax = tg.abs().amax(dim=-1)
    if (not torch.isfinite(amax).all()) or float(amax.max().item()) > MAX_SUPPORTED_GROUP_ABS:
        raise ValueError(f"Transformed group magnitude {amax.max().item()} exceeds E5M3 domain limit {MAX_SUPPORTED_GROUP_ABS}.")

    sc_u8 = encode_e5m3_u8(amax / BIJECTIVE_3PLANE_MAX_R)
    sc = decode_e5m3_u8(sc_u8)
    # Exact 12-bit signed integer Q in [-2047, +2047] (0% clipping; exact-zero groups store sc_u8=0, Q=0!)
    safe_sc = torch.where(sc == 0.0, torch.full_like(sc, E5M3_S_MIN), sc)
    Q = torch.round((tg / safe_sc.unsqueeze(-1)) * 256.0).to(torch.int32).clamp(-2048, 2047)
    Q = torch.where((amax == 0.0).unsqueeze(-1), torch.zeros_like(Q), Q)
    q0 = (Q >> 8).to(torch.int8)         # arithmetic right shift -> [-8, +7]
    q1 = ((Q >> 4) & 0xF).to(torch.int8) # [0, 15]
    q2 = (Q & 0xF).to(torch.int8)        # [0, 15]

    W0_T = pack_4bit_u32_transposed(q0.view(N, K_pad))
    W1_T = pack_4bit_u32_transposed(q1.view(N, K_pad))
    W2_T = pack_4bit_u32_transposed(q2.view(N, K_pad))
    sw_u8_T = sc_u8.transpose(0, 1).contiguous()
    return W0_T, W1_T, W2_T, sw_u8_T, K_pad


def reconstruct_from_planes(
    W0_T: torch.Tensor,
    sw_u8_T: torch.Tensor,
    K_orig: int,
    W1_T: Optional[torch.Tensor] = None,
    W2_T: Optional[torch.Tensor] = None,
    use_fwht: bool = True,
) -> torch.Tensor:
    """Reconstruct [N, K_orig] float32 weights with exact unbiased tier midpoints."""
    q = unpack_4bit_u32_transposed(W0_T, signed=True).float()
    if W1_T is None:
        q = q + 0.5  # Tier 1 unbiased midpoint of [q0, q0 + 1)
    else:
        q = q + unpack_4bit_u32_transposed(W1_T, signed=False).float() * (1.0 / 16.0)
        if W2_T is None:
            q = q + (1.0 / 32.0)  # Tier 2 unbiased midpoint
        else:
            q = q + unpack_4bit_u32_transposed(W2_T, signed=False).float() * (1.0 / 256.0)
    N, K_pad = q.shape
    G = K_pad // GROUP_SIZE
    sc = decode_e5m3_u8(sw_u8_T.transpose(0, 1).contiguous())
    wf = (q.view(N, G, GROUP_SIZE) * sc.unsqueeze(-1)).view(N, K_pad)
    if use_fwht:
        wf = fwht_128_canonical(wf)
    return wf[:, :K_orig].contiguous()


def quantize_act_g128_e5m3(
    x_mk: torch.Tensor,
    n_slices: int = 2,
    use_fwht: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Gap-free bijective activation quantization: X0 in [-8,7], X1 in [0,15], SX E5M3-Ceil."""
    if not torch.isfinite(x_mk).all():
        raise ValueError("Non-finite activations (NaN/Inf) are unsupported in BitPlane-FS quantization.")
    M, K = x_mk.shape
    K_pad = ((K + GROUP_SIZE - 1) // GROUP_SIZE) * GROUP_SIZE
    xf = x_mk.float()
    if K_pad > K:
        xf = torch.nn.functional.pad(xf, (0, K_pad - K))
    if use_fwht:
        xf = fwht_128_canonical(xf)
    if not torch.isfinite(xf).all():
        raise ValueError("Transformed activations overflowed to NaN/Inf (exceeds finite E5M3 domain).")
    G = K_pad // GROUP_SIZE
    tg = xf.view(M, G, GROUP_SIZE)
    amax = tg.abs().amax(dim=-1)
    max_r = 7.5 if n_slices == 1 else BIJECTIVE_2PLANE_MAX_R
    max_supported_act = min(MAX_SUPPORTED_GROUP_ABS, E5M3_S_MAX * max_r)
    if amax.numel() > 0 and ((not torch.isfinite(amax).all()) or float(amax.max().item()) > max_supported_act):
        raise ValueError(
            f"Transformed activation group magnitude {amax.max().item()} exceeds E5M3 domain limit {max_supported_act}."
        )
    if n_slices == 1:
        sc = decode_e5m3_u8(encode_e5m3_u8(amax / 7.5))
        safe_sc = torch.where(sc == 0.0, torch.full_like(sc, E5M3_S_MIN), sc)
        q0 = torch.floor(tg / safe_sc.unsqueeze(-1)).to(torch.int32).clamp(-8, 7).to(torch.int8)
        q0 = torch.where((amax == 0.0).unsqueeze(-1), torch.zeros_like(q0), q0)
        return q0.view(M, K_pad).contiguous(), None, sc.contiguous()
    sc = decode_e5m3_u8(encode_e5m3_u8(amax / BIJECTIVE_2PLANE_MAX_R))
    safe_sc = torch.where(sc == 0.0, torch.full_like(sc, E5M3_S_MIN), sc)
    Q = torch.round((tg / safe_sc.unsqueeze(-1)) * 16.0).to(torch.int32).clamp(-128, 127)
    Q = torch.where((amax == 0.0).unsqueeze(-1), torch.zeros_like(Q), Q)
    q0 = (Q >> 4).to(torch.int8)         # [-8, +7]
    q1 = (Q & 0xF).to(torch.int8)        # [0, 15]
    return q0.view(M, K_pad).contiguous(), q1.view(M, K_pad).contiguous(), sc.contiguous()


def measure_max_theorem1_margin(SX: torch.Tensor, SW_T: torch.Tensor, G_global: Optional[int] = None) -> Dict[str, float]:
    """Measures exact max(e_x + e_w) + log2(G_global) vs Theorem 1 threshold 16 (handling exact-zero scales)."""
    G_loc = int(SX.shape[1])
    G_eff = int(G_global if G_global is not None else G_loc)
    nz_x = SX.float() > 0.0
    nz_w = SW_T.float() > 0.0
    if not (bool(nz_x.any()) and bool(nz_w.any())):
        return {"max_ex": -15, "max_ew": -15, "G": G_eff, "emax_plus_log2G": -30.0, "theorem1_headroom_bits": 46.0, "theorem1_certified": True}
    _, ex = torch.frexp(SX.float().clamp(min=E5M3_S_MIN))
    _, ew = torch.frexp(SW_T.float().clamp(min=E5M3_S_MIN))
    ex_i = torch.where(nz_x, ex - 1, torch.full_like(ex, -1000))
    ew_i = torch.where(nz_w, ew - 1, torch.full_like(ew, -1000))
    ex_max = int(ex_i.max().item())
    ew_max = int(ew_i.max().item())
    # Tight per-group max(ex + ew) across matching group indices
    ex_g = ex_i.amax(dim=0)  # [G_loc]
    ew_g = ew_i.amax(dim=1)  # [G_loc]
    valid_g = (ex_g > -500) & (ew_g > -500)
    emax = int((ex_g[valid_g] + ew_g[valid_g]).max().item()) if bool(valid_g.any()) else -30
    lhs = float(emax) + math.log2(max(G_eff, 1))
    return {
        "max_ex": ex_max,
        "max_ew": ew_max,
        "max_ex_plus_ew": emax,
        "G": G_eff,
        "emax_plus_log2G": round(lhs, 4),
        "theorem1_headroom_bits": round(16.0 - lhs, 4),
        "theorem1_certified": bool(lhs < 16.0),
    }


def certify_global_tp_no_overflow(
    SX_local: torch.Tensor,
    SW_local_T: torch.Tensor,
    G_global: int,
    *,
    process_group=None,
    simulated_peer_emax: Optional[List[int]] = None,
) -> Dict[str, float]:
    """
    Global pre-NCCL Theorem-1 certification across all TP ranks (closes distributed overflow blindspot!).
    Computes local max_g(e_x + e_w), reduces via global MAX across TP ranks, and fails closed
    (raises OverflowCertificationError) BEFORE NCCL_SUM(ncclInt64) if E_max + log2(G_global) >= 16.
    """
    info = measure_max_theorem1_margin(SX_local, SW_local_T, G_global=G_global)
    global_emax = int(info.get("max_ex_plus_ew", -30))
    if simulated_peer_emax is not None:
        global_emax = max([global_emax] + [int(v) for v in simulated_peer_emax])
    elif dist.is_initialized() and dist.get_world_size(process_group) > 1:
        t = torch.tensor([global_emax], dtype=torch.int64, device=SX_local.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=process_group)
        global_emax = int(t.item())
    lhs = float(global_emax) + math.log2(max(G_global, 1))
    info["global_max_ex_plus_ew"] = global_emax
    info["emax_plus_log2G"] = round(lhs, 4)
    info["theorem1_headroom_bits"] = round(16.0 - lhs, 4)
    info["theorem1_certified"] = bool(lhs < 16.0)
    if not info["theorem1_certified"]:
        raise OverflowCertificationError(
            f"Global pre-NCCL Theorem-1 certification failed: E_max={global_emax}, G={G_global}, "
            f"E_max+log2(G)={lhs:.4f} >= 16.0 (fail-closed before NCCL_SUM(ncclInt64))."
        )
    return info


def cpu_reference_q32_gemm(
    X0: torch.Tensor,
    X1: Optional[torch.Tensor],
    SX: torch.Tensor,
    W0_T: torch.Tensor,
    W1_T: Optional[torch.Tensor],
    W2_T: Optional[torch.Tensor],
    SW_T: torch.Tensor,
    w_tier: int = 1,
) -> Tuple[torch.Tensor, int]:
    """
    Bit-exact CPU reference of `cuda_bitplane_q32.cu` v2 (bijective Radix-16 +
    unbiased tier midpoints + cumulative int64 overflow detection!).
    Scope: uses `E5M3-Ceil` dyadic scales; when `sh = ex + ew + 14 < 0`, right-shifting
    truncates sub-Q32 LSBs deterministically (per-entry bound `|err| < G * 2^-32`).
    Returns `(out_i64, overflow_count)`.
    """
    M, K = X0.shape
    N = W0_T.shape[1]
    G = K // GROUP_SIZE

    w0 = unpack_4bit_u32_transposed(W0_T, signed=True).to(torch.int64).view(N, G, GROUP_SIZE)
    w1 = unpack_4bit_u32_transposed(W1_T, signed=False).to(torch.int64).view(N, G, GROUP_SIZE) if (w_tier >= 2 and W1_T is not None) else None
    w2 = unpack_4bit_u32_transposed(W2_T, signed=False).to(torch.int64).view(N, G, GROUP_SIZE) if (w_tier >= 3 and W2_T is not None) else None

    if w_tier == 1:
        W_scaled = (w0 << 8) + 128
    elif w_tier == 2:
        W_scaled = (w0 << 8) + (w1 << 4) + 8
    else:
        W_scaled = (w0 << 8) + (w1 << 4) + w2

    x0 = X0.to(torch.int64).view(M, G, GROUP_SIZE)
    if X1 is not None:
        X_scaled = (x0 << 4) + X1.to(torch.int64).view(M, G, GROUP_SIZE)
    else:
        X_scaled = (x0 << 4) + 8

    sx_u32 = SX.contiguous().view(torch.int32)
    sw_u32 = SW_T.transpose(0, 1).contiguous().view(torch.int32)

    out = torch.zeros((M, N), dtype=torch.int64)
    ovf_count = 0
    I64_MAX = (1 << 63) - 1
    I64_MIN = -(1 << 63)

    for g in range(G):
        d_comb = X_scaled[:, g, :] @ W_scaled[:, g, :].t()  # exact int64
        ux = sx_u32[:, g].unsqueeze(1)
        uw = sw_u32[:, g].unsqueeze(0)
        ax = ux & 0x7FFFFFFF
        aw = uw & 0x7FFFFFFF
        ex = ((ax >> 23) & 0xFF) - 127
        ew = ((aw >> 23) & 0xFF) - 127
        mx = (8 | ((ax >> 20) & 0x7)).to(torch.int64)
        mw = (8 | ((aw >> 20) & 0x7)).to(torch.int64)
        prod = d_comb * (mx * mw)
        neg = ((ux ^ uw) & -2147483648) != 0
        prod = torch.where(neg, -prod, prod)
        sh = (ex + ew + 14).to(torch.int64)
        nz = (d_comb != 0) & (ax != 0) & (aw != 0)

        mag = prod.abs()
        pos_sh = sh.clamp(min=0, max=62)
        neg_sh = (-sh).clamp(min=0, max=62)
        # Shift overflow check
        # Safe if mag == 0 or sh <= 62 - floor(log2(mag))
        # Using Python/float-free bit check via (I64_MAX >> pos_sh) >= mag
        max_mag_allowed = I64_MAX >> pos_sh
        shift_ovf = nz & (sh >= 0) & ((sh >= 63) | (mag > max_mag_allowed))
        ovf_count += int(shift_ovf.sum().item())

        left_val = torch.where(prod < 0, -(mag << pos_sh), mag << pos_sh)
        sat_val = torch.where(prod < 0, torch.full_like(prod, I64_MIN + 1), torch.full_like(prod, I64_MAX))
        left_safe = torch.where(shift_ovf, sat_val, left_val)
        right_val = torch.where(prod < 0, -(mag >> neg_sh), mag >> neg_sh)
        term = torch.where(sh >= 0, left_safe, torch.where((-sh) >= 63, torch.zeros_like(prod), right_val))
        term = torch.where(nz, term, torch.zeros_like(term))

        # Cumulative addition overflow check!
        add_ovf = ((term > 0) & (out > (I64_MAX - term))) | ((term < 0) & (out < (I64_MIN - term)))
        ovf_count += int(add_ovf.sum().item())
        out = torch.where(
            add_ovf,
            torch.where(term > 0, torch.full_like(out, I64_MAX), torch.full_like(out, I64_MIN)),
            out + term,
        )
    return out, ovf_count


# ============================================================================
# 2. Epoch-RCU Reader Pinning Protocol (Closes P0.5 Stale-Reader Race!)
# ============================================================================

class EpochRcuController:
    """
    Unified Epoch-RCU + Monotonic Generation Fencing lifetime controller coordinating:
      - Concurrent compute readers (pointer load -> GPU kernel enqueue -> compute stream completion),
      - Async background upgrade writer (DMA copy stream + monotonic tier-generation fencing), and
      - Memory reclaimer (serializes against upgrader, cancels/fences stale completions, drains
        in-flight upgrade DMA + compute readers + compute streams BEFORE cuMemUnmap!).

    State-Machine Invariant:
      1. Reader: `ep = enter_read()` -> read tier & ptrs -> enqueue kernel -> `exit_read(ep)`.
      2. Upgrade Writer: `gen = begin_upgrade(copy_stream)` -> async H2D DMA on copy_stream ->
         synchronize copy_stream -> `commit_upgrade(gen, publish_fn)`. If a reclamation occurred
         while DMA was in flight, `_tier_gen` advanced and `commit_upgrade` returns False
         (discarding stale completion without republishing unmapped planes!).
      3. Reclaimer: `quiesce_for_reclaim(demote_fn, reclaim_fn)` acquires `_transition_mu`, executes
         `demote_fn` (demoting tier[]), increments `_tier_gen` (invalidating any in-flight upgrade),
         drains in-flight upgrade writers & synchronizes all registered upgrade copy streams, advances
         RCU epoch & drains all active compute readers, synchronizes all compute streams, executes
         `reclaim_fn` (clearing plane references / unmapping physical pages), and ONLY THEN releases
         `_transition_mu` so no concurrent upgrade commit can interleave between demotion and release!
    """
    def __init__(self):
        self._mu = threading.Lock()
        self._cond = threading.Condition(self._mu)
        self._transition_mu = threading.RLock()
        self._epoch: int = 0
        self._tier_gen: int = 0
        self._active: Dict[int, int] = {0: 0}
        self._active_upgrades: int = 0
        self._streams: List[torch.cuda.Stream] = []
        self._upgrade_streams: List[torch.cuda.Stream] = []

    def register_stream(self, stream: torch.cuda.Stream) -> None:
        with self._mu:
            if stream not in self._streams:
                self._streams.append(stream)

    def register_upgrade_stream(self, stream: torch.cuda.Stream) -> None:
        with self._mu:
            if stream not in self._upgrade_streams:
                self._upgrade_streams.append(stream)

    def enter_read(self) -> int:
        with self._mu:
            ep = self._epoch
            self._active[ep] = self._active.get(ep, 0) + 1
            return ep

    def exit_read(self, ep: int) -> None:
        with self._mu:
            self._active[ep] -= 1
            if self._active[ep] == 0:
                self._cond.notify_all()

    def begin_upgrade(self, copy_stream: Optional[torch.cuda.Stream] = None) -> int:
        """Starts a generation-fenced background plane upgrade; returns generation token."""
        with self._transition_mu:
            with self._mu:
                if copy_stream is not None and copy_stream not in self._upgrade_streams:
                    self._upgrade_streams.append(copy_stream)
                self._active_upgrades += 1
                return self._tier_gen

    def finish_upgrade_dma(self) -> None:
        """Signals that host-side DMA submission for an upgrade chunk/plane has ended."""
        with self._mu:
            self._active_upgrades = max(0, self._active_upgrades - 1)
            if self._active_upgrades == 0:
                self._cond.notify_all()

    def commit_upgrade(self, gen_token: int, publish_fn) -> bool:
        """
        Atomically publishes upgraded plane pointers ONLY IF no reclamation invalidated `gen_token`.
        Call AFTER `finish_upgrade_dma()`. Returns True if committed, False if fenced as stale!
        """
        with self._transition_mu:
            with self._mu:
                if gen_token != self._tier_gen:
                    return False
            publish_fn()
            return True

    def quiesce_for_reclaim(self, demote_fn=None, reclaim_fn=None) -> float:
        """
        Serialized quiescence & reclamation across BOTH upgrade writers and compute readers:
          1. Acquires `_transition_mu`, runs optional `demote_fn()` to lower `tier[]`,
             and increments `_tier_gen` (fencing stale upgrade commits).
          2. Waits until all in-flight upgrade DMA submissions finish AND synchronizes upgrade streams.
          3. Advances RCU epoch, waits until all pre-demotion compute readers finish kernel enqueue,
             and synchronizes CUDA events across all registered compute streams.
          4. Runs optional `reclaim_fn()` STILL inside `_transition_mu` so plane pointer release /
             VMM unmap cannot race with a concurrent `commit_upgrade()`.
        Returns quiescence wait time in milliseconds.
        """
        t0 = time.perf_counter()
        with self._transition_mu:
            if demote_fn is not None:
                demote_fn()
            with self._mu:
                self._tier_gen += 1
                old_ep = self._epoch
                self._epoch += 1
                self._active[self._epoch] = 0
                while self._active_upgrades > 0 or any(cnt > 0 for e, cnt in self._active.items() if e <= old_ep):
                    self._cond.wait()
                for e in list(self._active.keys()):
                    if e <= old_ep and self._active[e] == 0:
                        del self._active[e]
                c_streams = list(self._streams)
                u_streams = list(self._upgrade_streams)

            if torch.cuda.is_available():
                for st in u_streams:
                    ev = torch.cuda.Event()
                    ev.record(st)
                    ev.synchronize()
                if c_streams:
                    for st in c_streams:
                        ev = torch.cuda.Event()
                        ev.record(st)
                        ev.synchronize()
                else:
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream())
                    ev.synchronize()

            if reclaim_fn is not None:
                reclaim_fn()
        return (time.perf_counter() - t0) * 1000.0


# ============================================================================
# 3. CUDA JIT Backend & Progressive Linear Layer
# ============================================================================

class BitPlaneCudaBackend:
    _instance = None

    def __init__(self):
        self.lib = None
        if torch.cuda.is_available():
            src = Path(__file__).resolve().parent / "cuda_bitplane_q32.cu"
            cap = torch.cuda.get_device_capability(0)
            arch = f"sm_{cap[0]}{cap[1]}"
            so = Path(__file__).resolve().parent / f"libbitplane_q32_v2_{arch}.so"
            if not so.exists():
                tmp_so = Path(__file__).resolve().parent / f"libbitplane_q32_v2_{arch}.{os.getpid()}.so"
                cmd = [
                    "nvcc", "-O3", "--fmad=false", "--shared", "-Xcompiler", "-fPIC",
                    f"-arch={arch}", str(src), "-o", str(tmp_so),
                ]
                subprocess.run(cmd, check=True)
                os.replace(tmp_so, so)
            lib = ctypes.CDLL(str(so))
            lib.launch_bitplane_g128_gemm.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_q32_to_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
            ]
            self.lib = lib

    @classmethod
    def get(cls) -> "BitPlaneCudaBackend":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def gemm(
        self,
        X0: torch.Tensor,
        X1: Optional[torch.Tensor],
        SX: torch.Tensor,
        W0_T: torch.Tensor,
        W1_T: Optional[torch.Tensor],
        W2_T: Optional[torch.Tensor],
        SW_T: torch.Tensor,
        *,
        w_tier: int = 1,
        audit_i64: bool = True,
        return_i64: bool = False,
        overflow_cnt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not X0.is_cuda:
            if audit_i64:
                out_i64, ovf = cpu_reference_q32_gemm(X0, X1, SX, W0_T, W1_T, W2_T, SW_T, w_tier=w_tier)
                if overflow_cnt is not None:
                    overflow_cnt.add_(ovf)
                elif ovf > 0:
                    raise OverflowError(f"Q32 int64 audit detected {ovf} cumulative accumulator overflow(s)!")
                return out_i64 if return_i64 else torch.ldexp(out_i64.float(), torch.tensor(-32))
            raise RuntimeError("Fast non-audit GEMM requires CUDA; use audit_i64=True on CPU.")

        assert self.lib is not None, "CUDA library not compiled"
        M, K = X0.shape
        N = W0_T.shape[1]
        stream = torch.cuda.current_stream(X0.device).cuda_stream
        has_x1 = 1 if X1 is not None else 0
        if audit_i64:
            out_i64 = torch.empty((M, N), dtype=torch.int64, device=X0.device)
            local_ovf = torch.zeros(1, dtype=torch.int32, device=X0.device) if overflow_cnt is None else None
            ovf_buf = overflow_cnt if overflow_cnt is not None else local_ovf
            ovf_ptr = ovf_buf.data_ptr() if ovf_buf is not None else 0
            self.lib.launch_bitplane_g128_gemm(
                X0.data_ptr(),
                X1.data_ptr() if X1 is not None else 0,
                SX.data_ptr(),
                W0_T.data_ptr(),
                W1_T.data_ptr() if (w_tier >= 2 and W1_T is not None) else 0,
                W2_T.data_ptr() if (w_tier >= 3 and W2_T is not None) else 0,
                SW_T.data_ptr(),
                out_i64.data_ptr(),
                0,
                ovf_ptr,
                M, N, K, has_x1, w_tier, 1, 0, stream,
            )
            if local_ovf is not None:
                ovf = int(local_ovf.item())
                if ovf > 0:
                    raise OverflowError(f"Q32 int64 audit detected {ovf} cumulative accumulator overflow(s)!")
            if return_i64:
                return out_i64
            out_f32 = torch.empty((M, N), dtype=torch.float32, device=X0.device)
            self.lib.launch_q32_to_f32(out_i64.data_ptr(), out_f32.data_ptr(), M * N, stream)
            return out_f32
        else:
            out_f32 = torch.empty((M, N), dtype=torch.float32, device=X0.device)
            self.lib.launch_bitplane_g128_gemm(
                X0.data_ptr(),
                X1.data_ptr() if X1 is not None else 0,
                SX.data_ptr(),
                W0_T.data_ptr(),
                W1_T.data_ptr() if (w_tier >= 2 and W1_T is not None) else 0,
                W2_T.data_ptr() if (w_tier >= 3 and W2_T is not None) else 0,
                SW_T.data_ptr(),
                0,
                out_f32.data_ptr(),
                0,
                M, N, K, has_x1, w_tier, 0, 0, stream,
            )
            return out_f32

    def q32_to_f32(self, t_i64: torch.Tensor) -> torch.Tensor:
        if not t_i64.is_cuda:
            return torch.ldexp(t_i64.float(), torch.tensor(-32))
        out = torch.empty(t_i64.shape, dtype=torch.float32, device=t_i64.device)
        stream = torch.cuda.current_stream(t_i64.device).cuda_stream
        self.lib.launch_q32_to_f32(t_i64.data_ptr(), out.data_ptr(), t_i64.numel(), stream)
        return out


class BitPlaneProgressiveLinear(nn.Module):
    """
    Epoch-RCU-safe progressive bit-plane linear layer supporting:
      - Lock-free tier upgrade (`attach_plane1` / `attach_plane2`)
      - Race-free eviction (`begin_demote` -> `rcu.quiesce_for_reclaim()` -> `release_evicted_planes`)
      - Fast `__dp4a -> fp32` OR Auditable `Q32 int64` execution with cumulative overflow auditing
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        k_pad: int,
        W0_T: torch.Tensor,
        sw_u8_T: torch.Tensor,
        use_fwht: bool = True,
        bias: Optional[torch.Tensor] = None,
        audit_i64: bool = False,
        act_slices: int = 2,
        rcu: Optional[EpochRcuController] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k_pad = k_pad
        self.use_fwht = use_fwht
        self.audit_i64 = audit_i64
        self.act_slices = act_slices
        self.rcu = rcu

        self.register_buffer("W0_T", W0_T, persistent=False)
        self.register_buffer("sw_u8_T", sw_u8_T, persistent=False)
        self.register_buffer("SW_T", decode_e5m3_u8(sw_u8_T).contiguous(), persistent=False)
        self.W1_T: Optional[torch.Tensor] = None
        self.W2_T: Optional[torch.Tensor] = None
        self.bias = bias
        self._tier: int = 1
        self._local_mu = threading.RLock()
        self.overflow_cnt: Optional[torch.Tensor] = None
        self.last_overflow_count: int = 0

    @property
    def tier(self) -> int:
        return self._tier

    def attach_plane1(self, W1_T: torch.Tensor) -> None:
        mu = self.rcu._transition_mu if self.rcu is not None else self._local_mu
        with mu:
            self.W1_T = W1_T
            if self._tier < 2:
                self._tier = 2

    def attach_plane2(self, W2_T: torch.Tensor) -> None:
        mu = self.rcu._transition_mu if self.rcu is not None else self._local_mu
        with mu:
            self.W2_T = W2_T
            if self.W1_T is not None:
                self._tier = 3

    def evict_to_tier(self, target_tier: int) -> int:
        """
        Race-free Epoch-RCU eviction serialized end-to-end with `commit_upgrade()` under `_transition_mu`:
          1. Inside `_transition_mu`: demotes `_tier` first so new readers stop accessing Plane 1/2
             and increments `_tier_gen` to fence stale upgrades.
          2. Drains in-flight upgrade DMA submissions, pre-demotion readers, & GPU streams.
          3. Still inside `_transition_mu`: releases Plane 2 (and Plane 1) references safely so no
             concurrent upgrade commit can interleave between demotion and pointer release.
        """
        if target_tier not in (1, 2, 3):
            raise ValueError(f"target_tier must be 1, 2, or 3; got {target_tier}")
        reclaimed = 0

        def _demote() -> None:
            self._tier = min(self._tier, target_tier)

        def _reclaim() -> None:
            nonlocal reclaimed
            if target_tier <= 2 and self.W2_T is not None:
                reclaimed += self.W2_T.numel() * self.W2_T.element_size()
                self.W2_T = None
            if target_tier <= 1 and self.W1_T is not None:
                reclaimed += self.W1_T.numel() * self.W1_T.element_size()
                self.W1_T = None

        if self.rcu is not None:
            self.rcu.quiesce_for_reclaim(demote_fn=_demote, reclaim_fn=_reclaim)
        else:
            with self._local_mu:
                _demote()
                _reclaim()
        return reclaimed

    def _record_and_check_overflow(self, ovf: int, *, raise_if_no_sink: bool) -> None:
        self.last_overflow_count = ovf
        if self.overflow_cnt is not None:
            self.overflow_cnt.add_(ovf)
        elif raise_if_no_sink and ovf > 0:
            raise OverflowError(f"Q32 int64 audit detected {ovf} cumulative accumulator overflow(s)!")

    def forward_i64(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        ep = self.rcu.enter_read() if self.rcu is not None else -1
        try:
            t = self._tier
            w1 = self.W1_T if t >= 2 else None
            w2 = self.W2_T if t >= 3 else None
            X0, X1, SX = quantize_act_g128_e5m3(x2d, n_slices=self.act_slices, use_fwht=self.use_fwht)
            be = BitPlaneCudaBackend.get()
            call_ovf = torch.zeros(1, dtype=torch.int32 if X0.is_cuda else torch.int64, device=X0.device)
            y_i64 = be.gemm(
                X0, X1, SX, self.W0_T, w1, w2, self.SW_T,
                w_tier=t, audit_i64=True, return_i64=True, overflow_cnt=call_ovf,
            )
            self._record_and_check_overflow(int(call_ovf.item()), raise_if_no_sink=True)
            return y_i64.reshape(*orig_shape[:-1], self.out_features)
        finally:
            if ep >= 0 and self.rcu is not None:
                self.rcu.exit_read(ep)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = x.reshape(-1, orig_shape[-1])
        ep = self.rcu.enter_read() if self.rcu is not None else -1
        try:
            t = self._tier
            w1 = self.W1_T if t >= 2 else None
            w2 = self.W2_T if t >= 3 else None
            if x2d.is_cuda or self.audit_i64:
                X0, X1, SX = quantize_act_g128_e5m3(x2d, n_slices=self.act_slices, use_fwht=self.use_fwht)
                be = BitPlaneCudaBackend.get()
                if self.audit_i64:
                    call_ovf = torch.zeros(1, dtype=torch.int32 if X0.is_cuda else torch.int64, device=X0.device)
                    y = be.gemm(
                        X0, X1, SX, self.W0_T, w1, w2, self.SW_T,
                        w_tier=t, audit_i64=True, return_i64=False, overflow_cnt=call_ovf,
                    )
                    self._record_and_check_overflow(int(call_ovf.item()), raise_if_no_sink=True)
                else:
                    self.last_overflow_count = 0
                    y = be.gemm(
                        X0, X1, SX, self.W0_T, w1, w2, self.SW_T,
                        w_tier=t, audit_i64=False, return_i64=False, overflow_cnt=None,
                    )
            else:
                self.last_overflow_count = 0
                w_rec = reconstruct_from_planes(self.W0_T, self.sw_u8_T, self.in_features, w1, w2, use_fwht=self.use_fwht)
                y = torch.matmul(x2d.float(), w_rec.t())
        finally:
            if ep >= 0 and self.rcu is not None:
                self.rcu.exit_read(ep)

        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(orig_dtype).reshape(*orig_shape[:-1], self.out_features)


def q32_allreduce_sum_i64(t_i64: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(t_i64, op=dist.ReduceOp.SUM)
    return t_i64
