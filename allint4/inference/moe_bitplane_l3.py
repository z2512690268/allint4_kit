#!/usr/bin/env python3
"""
Training-Free MoE Columnar Bit-Plane L3 Offload + Term-2 Router-Guided Progressive Fetch
(`allint4/inference/moe_bitplane_l3.py`).

Components for sparse-routed MoE models (e.g. Qwen3-Coder-30B-A3B: 30.53B total, 3.35B active):
  1. Columnar bit-plane cold-expert bank: `P0 (4b) + P1 (4b) + E8M0 (G=128)` per expert matrix
       (2.00x smaller than FP16/BF16). NOTE: this module uses a *signed balanced* second plane
       q1 in [-8, 7] (S=2 range [-136, 119]); this differs from the unsigned refinement plane
       q1 in [0, 15] of Axiom II in Paper 1. Both codes are bijective but they are distinct.
  2. Router-weight-guided precision: experts in a token's top-k_hi routing ranks use S=2, the rest
       use Plane 0 only (S=1). Mixed-precision expert loading by gating score is prior art
       (HOBBIT, arXiv:2411.01433; EdgeMoE, arXiv:2308.14352).
  3. Per-layer LRU cache *simulator* (hit rates quoted elsewhere come from trace simulation, not a
       running engine) and a fused Triton unpack kernel (0-ULP vs the PyTorch path; not yet
       integrated end-to-end; end-to-end bit-plane decode was measured slower than exact offload).

This module is a FLOAT path (FP16 outputs, fp32 power-of-two scale, float encoder). It is not part
of the zero-float core.

Also provides reference implementations of two exact identities (bookkeeping, not predictive laws):
  - `spherical_pythagorean_step`: spherical law of cosines for one block, with alpha, gamma, v_perp
      and rho measured on the perturbed trajectory. Domain: chord^2 E in [0, 2) (cos(theta) > 0)
      and gamma < 1. Note: in pre-norm Transformers the residual stream is not normalized, so a
      radial change is not harmless to later layers.
  - `exact_cgf_kl`: KL(P0 || softmax(z0 + dz)) = ln E_P0[exp(dz)] - E_P0[dz] (standard
      log-partition identity; dissipated-work form: Kawai, Parrondo, Van den Broeck, PRL 2007).
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 1. Exact Parameter-Free Balanced Radix-16 S=2 Constants & Accounting
# =============================================================================

RADIX16_S2_QMAX: int = (7 * ((1 << 8) - 1)) // 15   # 119  (= 7.4375 * 16)
RADIX16_S2_QMIN: int = -(8 * ((1 << 8) - 1)) // 15  # -136 (= -8.5000 * 16)
GROUP_SIZE: int = 128


@dataclass(frozen=True)
class MoEL3BudgetReport:
    total_params: int
    backbone_params: int
    per_expert_params: int
    active_params_per_tok: int
    hot_gpu_bytes_bf16: int
    hot_gpu_bytes_s2: int
    cold_l3_bytes_bf16: int
    cold_l3_bytes_s2: int
    vram_compression_bf16_exact: float
    vram_compression_s2: float


def compute_moe_l3_budget(
    num_layers: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    moe_intermediate_size: int,
    backbone_params: int,
    k_hot: int,
) -> MoEL3BudgetReport:
    """Exact deterministic parameter & memory accounting for MoE L3 columnar offload."""
    if not (0 <= k_hot <= num_experts):
        raise ValueError(f"k_hot={k_hot} must be in [0, {num_experts}]")
    per_expert = 3 * hidden_size * moe_intermediate_size
    all_experts = num_layers * num_experts * per_expert
    total_params = backbone_params + all_experts
    active_params = backbone_params + num_layers * top_k * per_expert

    hot_experts_params = num_layers * k_hot * per_expert
    cold_experts_params = all_experts - hot_experts_params

    # Exact S=2 + E8M0 bytes: 1 byte/param (P0 0.5B + P1 0.5B) + 1 byte / 128 params (E8M0)
    def _s2_bytes(n_elem: int) -> int:
        return n_elem + (n_elem + GROUP_SIZE - 1) // GROUP_SIZE

    full_bf16 = total_params * 2
    hot_bf16 = (backbone_params + hot_experts_params) * 2
    hot_s2 = backbone_params * 2 + _s2_bytes(hot_experts_params)
    cold_bf16 = cold_experts_params * 2
    cold_s2 = _s2_bytes(cold_experts_params)
    return MoEL3BudgetReport(
        total_params=total_params,
        backbone_params=backbone_params,
        per_expert_params=per_expert,
        active_params_per_tok=active_params,
        hot_gpu_bytes_bf16=hot_bf16,
        hot_gpu_bytes_s2=hot_s2,
        cold_l3_bytes_bf16=cold_bf16,
        cold_l3_bytes_s2=cold_s2,
        vram_compression_bf16_exact=float(full_bf16) / float(max(1, hot_bf16)),
        vram_compression_s2=float(full_bf16) / float(max(1, hot_s2)),
    )


# =============================================================================
# 2. Term-2 Router-Weight-Guided Progressive Bit-Plane Policy (Zero Training!)
# =============================================================================

def select_s2_experts_by_fisher_energy(
    routing_weights_desc: Sequence[float],
    min_fisher_energy_share: float = 0.70,
    fixed_k_hi: Optional[int] = None,
) -> Tuple[int, float, float]:
    """
    Term-2 KKT Router-Weight-Guided Bit-Plane Selector:
    Given descending top-K router weights g_(1) >= ... >= g_(K) (sum > 0), returns:
      (k_hi, captured_g2_share, avg_bits_per_active_expert)
    where the top `k_hi` experts fetch Plane 0 + Plane 1 (S=2, 8-bit) and the remaining
    `K - k_hi` tail experts fetch ONLY Plane 0 (S=1, 4-bit) from the same columnar L3 tensor!
    """
    K = len(routing_weights_desc)
    if K == 0:
        return 0, 0.0, 0.0
    g2 = [float(g) * float(g) for g in routing_weights_desc]
    tot_g2 = sum(g2)
    if tot_g2 <= 0.0:
        return 0, 0.0, 4.0

    if fixed_k_hi is not None:
        k_hi = max(0, min(K, int(fixed_k_hi)))
        cap = sum(g2[:k_hi]) / tot_g2
    else:
        acc = 0.0
        k_hi = 0
        for val in g2:
            acc += val
            k_hi += 1
            if acc / tot_g2 >= min_fisher_energy_share:
                break
        cap = acc / tot_g2

    avg_bits = (8.0 * k_hi + 4.0 * (K - k_hi)) / float(K)
    return k_hi, cap, avg_bits


# =============================================================================
# 3. Dynamic Per-Layer LRU Hot-Expert Cache (Stdlib Reference & Simulator)
# =============================================================================

class PerLayerLRUMoECache:
    """Exact per-layer LRU hot-expert GPU cache tracker (zero dependencies)."""

    def __init__(self, num_layers: int, k_hot: int, init_hot_per_layer: Optional[Sequence[Sequence[int]]] = None):
        self.num_layers = int(num_layers)
        self.k_hot = int(k_hot)
        self.caches: List[collections.OrderedDict] = [collections.OrderedDict() for _ in range(self.num_layers)]
        self.hits = 0
        self.misses = 0
        if init_hot_per_layer is not None:
            for li in range(min(self.num_layers, len(init_hot_per_layer))):
                for eidx in init_hot_per_layer[li][: self.k_hot]:
                    self.caches[li][int(eidx)] = True

    def access(self, layer_idx: int, expert_idx: int) -> bool:
        """Returns True on GPU hit, False on L3 miss (and promotes/evicts via LRU)."""
        if self.k_hot <= 0:
            self.misses += 1
            return False
        c = self.caches[layer_idx]
        if expert_idx in c:
            c.move_to_end(expert_idx)
            self.hits += 1
            return True
        self.misses += 1
        if len(c) >= self.k_hot:
            c.popitem(last=False)
        c[expert_idx] = True
        return False

    @property
    def hit_rate(self) -> float:
        tot = self.hits + self.misses
        return float(self.hits) / float(tot) if tot > 0 else 0.0


# =============================================================================
# 4. All-Order Spherical Pythagorean Depth Law & Exact Output CGF Identity
# =============================================================================

def spherical_local_error(v_perp: float, gamma: float = 0.0) -> float:
    """Exact chord squared error G(v_perp / (1 - gamma)^2) = 2*(1 - (1 + u)^(-1/2)) on S^{d-1}."""
    denom = max(1e-12, (1.0 - gamma) ** 2)
    u = max(0.0, v_perp / denom)
    return 2.0 * (1.0 - 1.0 / math.sqrt(1.0 + u))


def spherical_pythagorean_step(
    E_prev: float,
    alpha: float,
    v_perp: float,
    gamma: float = 0.0,
    rho: float = 0.0,
) -> float:
    """
    Exact All-Order Spherical Pythagorean Composition Law on the RMSNorm sphere S^{d-1}:
      When rho = 0:
        cos(theta_l) = cos(theta_prop) * cos(theta_local)
        <=> E_l = E_prop + (1 - E_prop / 2) * G(v_perp / (1 - gamma)^2),  E_prop = alpha * E_prev
      Equivalently in spherical log-fidelity coordinates Psi_l = -ln(cos(theta_l)):
        Psi_l = Psi_prop + 0.5 * ln(1 + v_perp / (1 - gamma)^2)  (Shannon Gaussian channel!).
      With cross-layer coherence rho in [-1, 1], adds 2 * rho * sqrt(E_prop * g_loc).
    """
    e_prop = max(0.0, min(2.0, alpha * E_prev))
    g_loc = spherical_local_error(v_perp, gamma)
    cross = 2.0 * rho * math.sqrt(max(0.0, e_prop * g_loc))
    return max(0.0, min(2.0, e_prop + (1.0 - 0.5 * e_prop) * g_loc + cross))


def integrate_spherical_pythagorean_flow(
    alphas: Sequence[float],
    v_perps: Sequence[float],
    gammas: Optional[Sequence[float]] = None,
    rhos: Optional[Sequence[float]] = None,
) -> List[float]:
    """Integrate the exact all-order spherical error trajectory E_0 .. E_{L-1}."""
    L = len(v_perps)
    gs = [0.0] * L if gammas is None else list(gammas)
    rs = [0.0] * L if rhos is None else list(rhos)
    out: List[float] = []
    E = 0.0
    for li in range(L):
        E = spherical_pythagorean_step(E, alphas[li], v_perps[li], gs[li], rs[li])
        out.append(E)
    return out


def exact_cgf_kl(z0: Sequence[float], dz: Sequence[float]) -> float:
    """
    Exact non-perturbative KL cumulant generating function identity (valid for ALL dz in R^V):
      KL(softmax(z0) || softmax(z0 + dz)) === ln E_{P0}[exp(dz - E_{P0}[dz])].
    """
    if len(z0) != len(dz) or not z0:
        raise ValueError("z0 and dz must be non-empty sequences of equal length")
    m0 = max(z0)
    ex0 = [math.exp(z - m0) for z in z0]
    s0 = sum(ex0)
    p0 = [e / s0 for e in ex0]
    mu = sum(p * d for p, d in zip(p0, dz))
    dzc = [d - mu for d in dz]
    md = max(dzc)
    log_mgf = md + math.log(sum(p * math.exp(d - md) for p, d in zip(p0, dzc)))
    return max(0.0, log_mgf)


# =============================================================================
# 5. Fused Triton Bit-Plane Unpack Kernel (P0 + optional P1 + E8M0 -> FP16/BF16)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _triton_unpack_radix16_bitplane_kernel(
        P0_ptr,      # [N, K // 2] uint8 (packed 2 nibbles/byte, offset +8)
        P1_ptr,      # [N, K // 2] uint8 (ignored when USE_S2 == 0)
        Ew_ptr,      # [N, K // 128] int8 (shared E8M0 exponent per 128 elements)
        Out_ptr,     # [N, K] fp16 or bf16
        N, K,
        USE_S2: tl.constexpr,
        BLOCK_N: tl.constexpr,      # 16 rows per CTA -> 2048 elements = 4 KB coalesced!
        BLOCK_PAIRS: tl.constexpr,  # 64 byte pairs = 128 elements = EXACTLY 1 E8M0 group!
    ):
        """
        Single-launch coalesced fused unpack of Axiom II Columnar Radix-16 Bit-Planes:
        1 program = BLOCK_N rows x 1 E8M0 group of 128 elements (64 packed bytes/row).
        """
        pid_nb = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_p = tl.arange(0, BLOCK_PAIRS)  # 0..63
        byte_ptrs = offs_n[:, None] * (K // 2) + pid_g * BLOCK_PAIRS + offs_p[None, :]

        b0 = tl.load(P0_ptr + byte_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
        lo0 = (b0 & 15) - 8
        hi0 = (b0 >> 4) - 8

        ew = tl.load(Ew_ptr + offs_n * (K // 128) + pid_g, mask=mask_n, other=0).to(tl.int32)
        # Exact IEEE-754 power of two 2^ew via bit-pattern construction ((ew + 127) << 23) -> fp32!
        scale = ((ew + 127) << 23).to(tl.float32, bitcast=True)[:, None]

        if USE_S2 == 1:
            b1 = tl.load(P1_ptr + byte_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
            lo1 = (b1 & 15) - 8
            hi1 = (b1 >> 4) - 8
            v_lo = (lo0.to(tl.float32) + lo1.to(tl.float32) * 0.0625) * scale
            v_hi = (hi0.to(tl.float32) + hi1.to(tl.float32) * 0.0625) * scale
        else:
            v_lo = lo0.to(tl.float32) * scale
            v_hi = hi0.to(tl.float32) * scale

        out_base = offs_n[:, None] * K + pid_g * (BLOCK_PAIRS * 2)
        tl.store(Out_ptr + out_base + offs_p[None, :] * 2, v_lo, mask=mask_n[:, None])
        tl.store(Out_ptr + out_base + offs_p[None, :] * 2 + 1, v_hi, mask=mask_n[:, None])

    @triton.jit
    def _triton_bitplane_gemv_kernel(
        X_ptr,       # [K] fp16/bf16/fp32 input vector (single token)
        P0_ptr,      # [N, K // 2] uint8
        P1_ptr,      # [N, K // 2] uint8 (ignored when USE_S2 == 0)
        Ew_ptr,      # [N, K // 128] int8
        Y_ptr,       # [N] fp16/bf16/fp32 output vector
        N, K,
        USE_S2: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_GROUPS: tl.constexpr,   # K // 128
        BLOCK_PAIRS: tl.constexpr,  # 64 byte pairs = 128 elements
    ):
        """
        Fused Register-Dequant Bit-Plane GEMV: y = W_bitplane @ x (zero FP16 weight writeback!).
        Each program computes BLOCK_N output channels across all K // 128 E8M0 groups.
        """
        pid_nb = tl.program_id(0)
        offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_p = tl.arange(0, BLOCK_PAIRS)  # 0..63
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for g in tl.static_range(0, NUM_GROUPS):
            x_base = g * (BLOCK_PAIRS * 2)
            x_lo = tl.load(X_ptr + x_base + offs_p * 2).to(tl.float32)
            x_hi = tl.load(X_ptr + x_base + offs_p * 2 + 1).to(tl.float32)

            b_ptrs = offs_n[:, None] * (K // 2) + g * BLOCK_PAIRS + offs_p[None, :]
            b0 = tl.load(P0_ptr + b_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
            lo0 = ((b0 & 15) - 8).to(tl.float32)
            hi0 = ((b0 >> 4) - 8).to(tl.float32)

            ew = tl.load(Ew_ptr + offs_n * NUM_GROUPS + g, mask=mask_n, other=0).to(tl.int32)
            scale = ((ew + 127) << 23).to(tl.float32, bitcast=True)

            if USE_S2 == 1:
                b1 = tl.load(P1_ptr + b_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
                lo1 = ((b1 & 15) - 8).to(tl.float32)
                hi1 = ((b1 >> 4) - 8).to(tl.float32)
                dot_g = tl.sum((lo0 + lo1 * 0.0625) * x_lo[None, :] + (hi0 + hi1 * 0.0625) * x_hi[None, :], axis=1)
            else:
                dot_g = tl.sum(lo0 * x_lo[None, :] + hi0 * x_hi[None, :], axis=1)
            acc += dot_g * scale

        tl.store(Y_ptr + offs_n, acc, mask=mask_n)


def encode_radix16_s2_e8m0(
    W: "torch.Tensor",
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Encode a 2D weight matrix `[N, K]` (K divisible by 128) into Axiom II Columnar
    Balanced Radix-16 S=2 Bit-Planes + E8M0 shared exponent (G=128):
      - Bijection onto all 256 contiguous integers [-136, +119] (Q_min=-136, Q_max=119):
          q_int = 16 * q0 + q1,   q0 in [-8, 7], q1 in [-8, 7],  0 <-> (0, 0).
      - Exact power-of-two E8M0 scale s = 2^ew chosen parameter-free from Q_max(2)/16 = 119/16 = 7.4375.
      - Returns (p0_pack [N, K//2] uint8, p1_pack [N, K//2] uint8, ew_i8 [N, K//128] int8).
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for encode_radix16_s2_e8m0.")
    N, K = int(W.shape[0]), int(W.shape[1])
    assert K % GROUP_SIZE == 0, f"K={K} must be divisible by {GROUP_SIZE}"
    Wg = W.detach().to(torch.float32).reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    # Parameter-free asymmetric balanced-radix E8M0 exponent:
    #   max(w_+) <= (Q_max(2)/16)*2^ew = 7.4375*2^ew  AND  max(-w_-) <= (|Q_min(2)|/16)*2^ew = 8.5*2^ew
    pos_ratio = Wg.clamp(min=0.0).amax(dim=-1) / (float(RADIX16_S2_QMAX) / 16.0)
    neg_ratio = (-Wg).clamp(min=0.0).amax(dim=-1) / (float(-RADIX16_S2_QMIN) / 16.0)
    req_scale = torch.maximum(pos_ratio, neg_ratio).clamp(min=1e-30)
    ew_i8 = torch.ceil(torch.log2(req_scale)).clamp(-126, 126).to(torch.int8)
    scale = torch.pow(2.0, ew_i8.to(torch.float32)).unsqueeze(-1)
    q_int = torch.round((Wg / scale) * 16.0).clamp(RADIX16_S2_QMIN, RADIX16_S2_QMAX).to(torch.int32)
    q0 = torch.div(q_int + 8, 16, rounding_mode="floor")
    q1 = q_int - 16 * q0
    u0 = (q0 + 8).to(torch.uint8).reshape(N, K)
    u1 = (q1 + 8).to(torch.uint8).reshape(N, K)
    p0_pack = (u0[:, 0::2] | (u0[:, 1::2] << 4)).contiguous()
    p1_pack = (u1[:, 0::2] | (u1[:, 1::2] << 4)).contiguous()
    return p0_pack, p1_pack, ew_i8.contiguous()


def triton_unpack_radix16_bitplane(
    p0_pack: "torch.Tensor",
    p1_pack: Optional["torch.Tensor"],
    ew_i8: "torch.Tensor",
    out: Optional["torch.Tensor"] = None,
    dtype: Optional["torch.dtype"] = None,
) -> "torch.Tensor":
    """
    Fast GPU unpack of Axiom II Columnar Radix-16 Bit-Plane (S=1 if p1_pack is None else S=2).
    Uses single-launch Fused Triton kernel on CUDA (1 block = 1 E8M0 group of 128 elements!).
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for triton_unpack_radix16_bitplane.")
    N, K2 = int(p0_pack.shape[0]), int(p0_pack.shape[1])
    K = K2 * 2
    assert K % GROUP_SIZE == 0, f"K={K} must be divisible by {GROUP_SIZE}"
    out_dtype = dtype if dtype is not None else torch.float16
    if out is None:
        out = torch.empty((N, K), dtype=out_dtype, device=p0_pack.device)
    if _HAS_TRITON and p0_pack.is_cuda:
        use_s2 = 1 if p1_pack is not None else 0
        p1_arg = p1_pack if p1_pack is not None else p0_pack
        block_n = 16
        grid = ((N + block_n - 1) // block_n, K // GROUP_SIZE)
        _triton_unpack_radix16_bitplane_kernel[grid](
            p0_pack, p1_arg, ew_i8, out, N, K, USE_S2=use_s2, BLOCK_N=block_n, BLOCK_PAIRS=64
        )
        return out
    # CPU / fallback path
    u0_lo = (p0_pack & 15).to(torch.int8) - 8
    u0_hi = (p0_pack >> 4).to(torch.int8) - 8
    w0 = torch.empty((N, K), dtype=torch.float32, device=p0_pack.device)
    w0[:, 0::2] = u0_lo
    w0[:, 1::2] = u0_hi
    scale = torch.pow(2.0, ew_i8.to(torch.float32)).unsqueeze(-1)
    if p1_pack is None:
        out.copy_((w0.view(N, K // GROUP_SIZE, GROUP_SIZE) * scale).reshape(N, K).to(out_dtype))
        return out
    u1_lo = (p1_pack & 15).to(torch.int8) - 8
    u1_hi = (p1_pack >> 4).to(torch.int8) - 8
    w1 = torch.empty((N, K), dtype=torch.float32, device=p0_pack.device)
    w1[:, 0::2] = u1_lo
    w1[:, 1::2] = u1_hi
    val = w0.view(N, K // GROUP_SIZE, GROUP_SIZE) + w1.view(N, K // GROUP_SIZE, GROUP_SIZE) * 0.0625
    out.copy_((val * scale).reshape(N, K).to(out_dtype))
    return out


def triton_bitplane_gemv(
    x: "torch.Tensor",
    p0_pack: "torch.Tensor",
    p1_pack: Optional["torch.Tensor"],
    ew_i8: "torch.Tensor",
    out: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """
    Fused Register-Dequant Bit-Plane GEMV for decode (`x` shape `[1, K]` or `[K]`).
    Unpacks P0 (+ optional P1) + E8M0 directly in registers without materializing an FP16 weight
    matrix to HBM. Falls back to `triton_unpack_radix16_bitplane` + `F.linear` for M > 1 or CPU.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for triton_bitplane_gemv.")
    N, K2 = int(p0_pack.shape[0]), int(p0_pack.shape[1])
    K = K2 * 2
    squeeze_1d = (x.ndim == 1)
    x2 = x.unsqueeze(0) if squeeze_1d else x
    M = int(x2.shape[0])
    if _HAS_TRITON and p0_pack.is_cuda and M == 1:
        y = out if out is not None else torch.empty((1, N), dtype=x.dtype, device=x.device)
        use_s2 = 1 if p1_pack is not None else 0
        p1_arg = p1_pack if p1_pack is not None else p0_pack
        block_n = 16
        grid = ((N + block_n - 1) // block_n,)
        _triton_bitplane_gemv_kernel[grid](
            x2.reshape(-1),
            p0_pack,
            p1_arg,
            ew_i8,
            y.reshape(-1),
            N,
            K,
            USE_S2=use_s2,
            BLOCK_N=block_n,
            NUM_GROUPS=K // GROUP_SIZE,
            BLOCK_PAIRS=64,
        )
        return y.squeeze(0) if squeeze_1d else y
    W = triton_unpack_radix16_bitplane(p0_pack, p1_pack, ew_i8, dtype=x.dtype)
    y = torch.nn.functional.linear(x2, W)
    return y.squeeze(0) if squeeze_1d else y
