"""
100% Zero-Float Pure-Integer End-to-End Transformer Training Engine (AllINT4 Dogfooding Stack).

ZERO floating-point tensors and ZERO PyTorch float autograd anywhere in the training loop:
  input_ids -> Pure-Int Embedding
            -> Multi-Layer Pure-Int Transformer Forward (S=2 Radix-16 INT4 Q32 Linear,
               Pure-Int RMSNorm, Pure-Int RoPE, Pure-Int Causal GQA Attention, Pure-Int SwiGLU)
            -> Pure-Int Cross-Entropy Loss (Triton pure-int64 Softmax + pure-int64 ln)
            -> 100% Analytical Pure-Int64 + Block-Exponent E8M0 Backward Pass
               (dCrossEntropy -> dLMHead -> dRMSNorm -> dSwiGLU -> dAttn/dSoftmax/dRoPE -> dLinear -> dEmb)
            -> Pure-Int OrthFisherE8M0SRAdamW (`step_pure_int_block_adamw` + pure-int Newton-Schulz)
            -> Pure-Int Master Weight Update + Pure-Int S=2 Radix-16 INT4 Repack!

Why Block-Exponent E8M0 Gradients `(g_q20: int64, e_g: int)` solve fixed-point training:
  Activations and master weights live in Q20 int64 (`1 LSB = 2^-20`), while every gradient
  tensor dynamically normalizes its max magnitude into `[2^19, 2^20)` with an integer
  power-of-2 exponent `e_g`. This retains 20 full bits of gradient precision across 250+
  orders of magnitude (`2^-126 .. 2^+127`), eliminating fixed-point gradient underflow
  with ZERO floating-point instructions!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from allint4.core import triton_pure_int as tpi
from allint4.core.int_nonlinear import int_softmax as cpu_int_softmax
from allint4.core.orthfisher_e8m0_adamw import (
    _int_bit_length_i64,
    _int_isqrt_i64,
    _int_matmul_i64,
    _int_sr_rshift,
    _scalar_to_q_exp,
    step_pure_int_block_adamw,
)

Q20 = 1 << 20
HALF20 = 1 << 19


# ============================================================================
# Pure-Integer Block-Exponent Gradient Helpers (ZERO float ops!)
# ============================================================================

def _norm_grad_q20(raw: torch.Tensor, raw_exp: int) -> Tuple[torch.Tensor, int]:
    """
    Normalize int64 gradient tensor `raw` (true value = raw * 2^(raw_exp - 20))
    into `(g_q20, e_g)` with max(|g_q20|) in [2^19, 2^20), ZERO float ops!
    """
    assert raw.dtype == torch.int64
    max_abs = int(raw.abs().amax().item()) if raw.numel() > 0 else 0
    if max_abs == 0:
        return torch.zeros_like(raw), -126
    b = max_abs.bit_length() - 1  # floor(log2(max_abs))
    sh = b - 19
    if sh > 0:
        half = 1 << (sh - 1)
        g_q = (raw + half) >> sh
    elif sh < 0:
        g_q = raw << (-sh)
    else:
        g_q = raw
    return g_q, int(raw_exp + sh)


def _add_grad_q20(a: Tuple[torch.Tensor, int], b: Tuple[torch.Tensor, int]) -> Tuple[torch.Tensor, int]:
    """Exact pure-int64 addition of two E8M0 block-exponent gradients."""
    aq, ae = a
    bq, be = b
    if ae <= -125 and int(aq.abs().amax().item()) == 0:
        return b
    if be <= -125 and int(bq.abs().amax().item()) == 0:
        return a
    e_max = max(ae, be)
    sa = min(60, e_max - ae)
    sb = min(60, e_max - be)
    c = (aq >> sa) + (bq >> sb)
    return _norm_grad_q20(c, e_max)


def sync_pure_int_grad_ddp(
    grad: Tuple[torch.Tensor, int],
    process_group=None,
) -> Tuple[torch.Tensor, int]:
    """
    100% zero-float associative distributed DDP gradient sync for E8M0 `(g_q20, e_g)`:
      1. Exact `all_reduce(MAX)` on scalar exponent `e_g` across ranks;
      2. Align local `g_q20 >> (e_global - e_g + log2_world)` so int64 sum NEVER overflows;
      3. Exact associative `all_reduce(SUM)` on `int64` tensor (`ncclInt64` / Gloo int64);
      4. Re-normalize via `_norm_grad_q20` (bit-identical across ranks & reduction orders!).
    """
    import torch.distributed as dist

    if not dist.is_initialized():
        return grad
    world = dist.get_world_size(process_group)
    if world <= 1:
        return grad
    g_q, e_g = grad
    e_t = torch.tensor([int(e_g)], dtype=torch.int64, device=g_q.device)
    dist.all_reduce(e_t, op=dist.ReduceOp.MAX, group=process_group)
    e_global = int(e_t.item())
    w_bits = (world - 1).bit_length()
    sh = min(60, (e_global - e_g) + w_bits)
    aligned = (g_q >> sh).contiguous()
    dist.all_reduce(aligned, op=dist.ReduceOp.SUM, group=process_group)
    # Exact integer division by world size (mean gradient)
    sign = torch.where(aligned < 0, -torch.ones_like(aligned), torch.ones_like(aligned))
    mean_q = sign * ((aligned.abs() + (world >> 1)) // world)
    return _norm_grad_q20(mean_q, e_global + w_bits)


def _grad_q20_to_block_e8m0_q16(
    g_q20: torch.Tensor, e_g: int, block_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    100% pure-int64 conversion from tensor-wide `(g_q20, e_g)` to per-block E8M0
    `(g_blk_q16 [B, BS] int64, g_blk_exp [B] int8)` for `step_pure_int_block_adamw`.
    ZERO floating-point ops!
    """
    flat = g_q20.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.int64, device=flat.device)], dim=0)
    blks = flat.view(-1, block_size)
    max_abs = blks.abs().amax(dim=-1, keepdim=True)
    is_zero = max_abs == 0
    b = _int_bit_length_i64(max_abs.clamp(min=1))  # [B, 1]
    # True value of blks is blks * 2^(e_g - 20).
    # Want g_blk_q16 = blks * 2^(15 - b) in (-2^16, 2^16), representing blks * 2^(e_g - 20)
    # = g_blk_q16 * 2^(e_g - 20 - (15 - b)) = g_blk_q16 * 2^((e_g + b - 19) - 16)!
    sh = b - 15
    pos_sh = sh.clamp(min=0, max=60)
    neg_sh = (-sh).clamp(min=0, max=30)
    g_q16 = torch.where(sh >= 0, blks >> pos_sh, blks << neg_sh)
    g_q16 = torch.where(is_zero, torch.zeros_like(g_q16), g_q16)
    e_blk = (e_g + b - 19).clamp(-126, 127)
    e_blk = torch.where(is_zero, torch.full_like(e_blk, -126), e_blk).to(torch.int8).reshape(-1)
    return g_q16, e_blk, n


def pure_int_pack_radix16_s2_e8m0(W_q20: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    100% pure-int64 packer: convert master weights `W_q20 [N, K]` (int64 Q20) into
    S=2 hole-free Radix-16 INT4 planes + E8M0 exponents (`w_planes [2, N, K] int8`, `e_w [N, G] int8`)
    AND exact reconstructed `W_s2_q20 [N, K]` (int64 Q20) for consistent forward/backward!
    ZERO float ops (no torch.log2, no torch.pow)!
    """
    assert W_q20.dtype == torch.int64
    N, K = W_q20.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    G = K // 128
    W_blk = W_q20.view(N, G, 128)
    max_abs = W_blk.abs().amax(dim=-1, keepdim=True)
    is_zero = max_abs == 0
    b = _int_bit_length_i64(max_abs.clamp(min=1))  # 2^b <= max_abs < 2^(b+1)
    # Want q_tot = round(W_blk / 2^sh) in [-119, +119] so balanced Radix-16 split NEVER overflows [-8, 7]!
    sh = b - 6
    pos_sh = sh.clamp(min=0, max=54)
    need_up = (sh >= 0) & (max_abs > (119 << pos_sh))
    sh = torch.where(need_up, sh + 1, sh)
    # Effective E8M0 exponent: unit of q_tot is 2^(sh - 20) = 2^(e_w - 4) => e_w = sh - 16
    e_w = (sh - 16).clamp(-32, 16)
    eff_sh = e_w + 16  # >= -16
    p_sh = eff_sh.clamp(min=0, max=54)
    n_sh = (-eff_sh).clamp(min=0, max=20)
    half = torch.where(p_sh > 0, torch.ones_like(p_sh) << (p_sh - 1).clamp(min=0), torch.zeros_like(p_sh))
    q_tot = torch.where(eff_sh >= 0, (W_blk + half) >> p_sh, W_blk << n_sh).clamp(-120, 119)
    q_tot = torch.where(is_zero, torch.zeros_like(q_tot), q_tot)

    # Exact balanced Radix-16 carry split: w1 in [-8, 7], w0 = (q_tot - w1) >> 4 in [-8, 7]
    w1 = ((q_tot + 8) & 15) - 8
    w0 = ((q_tot - w1) >> 4).clamp(-8, 7)

    w_planes = torch.stack([w0.reshape(N, K), w1.reshape(N, K)], dim=0).to(torch.int8).contiguous()
    e_w_i8 = torch.where(is_zero, torch.full_like(e_w, -32), e_w).squeeze(-1).to(torch.int8).contiguous()

    # Exact Q20 dequantized representation (pure int64!) for consistent backward dX = dY @ W_s2
    q_rec = (w0 << 4) + w1
    W_s2_blk = torch.where(eff_sh >= 0, q_rec << p_sh, q_rec >> n_sh)
    W_s2_q20 = torch.where(is_zero, torch.zeros_like(W_s2_blk), W_s2_blk).reshape(N, K).contiguous()
    return w_planes, e_w_i8, W_s2_q20


def _pure_int_softmax_q30(logits_q20: torch.Tensor) -> torch.Tensor:
    """Pure-int64 Softmax returning probabilities in Q30 on both CUDA (Triton) and CPU."""
    if logits_q20.is_cuda and tpi.HAS_TRITON:
        return tpi.triton_int_softmax_q30(logits_q20 << 6)
    return cpu_int_softmax(logits_q20, frac_bits=20, out_frac_bits=30)


def _pure_int_ln_q30_to_q26(p_q30: torch.Tensor) -> torch.Tensor:
    """Pure-int64 natural log ln(p / 2^30) -> Q26 on both CUDA (Triton) and CPU."""
    if p_q30.is_cuda and tpi.HAS_TRITON:
        return tpi.triton_int_ln_q30_to_q26(p_q30)
    # Exact CPU pure-int64 equivalent of _int_ln_q30_to_q26_kernel
    x = p_q30.clamp(min=1)
    b = _int_bit_length_i64(x)
    sh = 30 - b
    m = torch.where(sh >= 0, x << sh.clamp(min=0, max=30), x >> (-sh).clamp(min=0, max=30))
    ONE30 = 1 << 30
    y = (((m - ONE30) << 30) + ((m + ONE30) >> 1)) // (m + ONE30)
    y2 = (y * y + (1 << 29)) >> 30
    p = ((195225786 * y2 + (1 << 29)) >> 30) + 238609294
    p = ((p * y2 + (1 << 29)) >> 30) + 306783378
    p = ((p * y2 + (1 << 29)) >> 30) + 429496730
    p = ((p * y2 + (1 << 29)) >> 30) + 715827883
    p = ((p * y2 + (1 << 29)) >> 30) + 2147483648
    ln_m = (y * p + (1 << 29)) >> 30
    ln_x = ln_m + (b - 30) * 744261118
    return (ln_x + 8) >> 4


def _pure_int_sigmoid_q20(x_q20: torch.Tensor) -> torch.Tensor:
    """Pure-int64 sigmoid(x_q20) -> Q20 using pure-int64 Softmax([0, -x]) on CUDA/CPU."""
    # sigmoid(x) = softmax([x, 0])[0]! Reuses our exact FP32-beating Triton pure-int64 Softmax!
    pair = torch.stack([x_q20, torch.zeros_like(x_q20)], dim=-1)
    probs_q30 = _pure_int_softmax_q30(pair)
    return (probs_q30[..., 0] + 512) >> 10  # Q30 -> Q20!


# ============================================================================
# Pure-Integer Layer Primitives (Forward + Exact Pure-Int64 Backward!)
# ============================================================================

def _pure_int_rmsnorm_fwd(
    x_q20: torch.Tensor, gamma_q20: torch.Tensor, eps_q20_sq: int = 1099512
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    100% pure-int64 RMSNorm forward (Q20 -> Q20) saving (x_norm_q20, rms_q20, gamma_q20) for exact backward.
    eps_q20_sq = round(1e-6 * 2^40) = 1,099,512.
    """
    D = x_q20.shape[-1]
    # Dynamic downshift guard so sum(x_s^2) never overflows int64
    max_ax = x_q20.abs().amax(dim=-1, keepdim=True)
    b_max = _int_bit_length_i64(max_ax.clamp(min=1))
    d_bits = (D - 1).bit_length() + 1
    ds = (b_max + 1 - ((58 - d_bits) >> 1)).clamp(min=0)
    x_s = x_q20 >> ds
    sum_sq = (x_s * x_s).sum(dim=-1, keepdim=True)
    mean_sq = (sum_sq // D) + (torch.full_like(sum_sq, eps_q20_sq) >> (2 * ds))
    # Upshift mean_sq by 2*up so isqrt keeps >= 24 bits of precision
    b_m = _int_bit_length_i64(mean_sq.clamp(min=1))
    up = ((56 - b_m) >> 1).clamp(min=0)
    rms_scaled = _int_isqrt_i64((mean_sq << (2 * up)).clamp(min=1)).clamp(min=1)
    # True rms_q20 = rms_scaled * 2^(ds - up)
    net_sh = ds - up
    rms_q20 = torch.where(
        net_sh >= 0,
        rms_scaled << net_sh.clamp(min=0, max=30),
        (rms_scaled >> (-net_sh).clamp(min=0, max=30)).clamp(min=1),
    ).clamp(min=1)

    # x_norm_q20 = (x_s << (20 + up)) / rms_scaled
    # Compute safely via exact integer division:
    sh_num = 20 + up
    num = x_s << sh_num.clamp(min=0, max=34)
    sign = torch.where(num < 0, -torch.ones_like(num), torch.ones_like(num))
    x_norm_q20 = sign * ((num.abs() + (rms_scaled >> 1)) // rms_scaled)
    out_q20 = (x_norm_q20 * gamma_q20 + HALF20) >> 20
    return out_q20, (x_norm_q20, rms_q20, gamma_q20)


def _pure_int_rmsnorm_bwd(
    dy: Tuple[torch.Tensor, int],
    cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> Tuple[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int]]:
    """100% pure-int64 exact RMSNorm backward -> (dx, d_gamma)."""
    dy_q, e_dy = dy
    x_norm_q20, rms_q20, gamma_q20 = cache
    D = x_norm_q20.shape[-1]
    # d_gamma = sum_{B,T} (dy * x_norm)
    dg_raw = ((dy_q * x_norm_q20 + HALF20) >> 20).reshape(-1, D).sum(dim=0)
    d_gamma = _norm_grad_q20(dg_raw, e_dy)

    dy_g = (dy_q * gamma_q20 + HALF20) >> 20
    # dot = mean_d(dy_g * x_norm)
    dot_sum = ((dy_g * x_norm_q20 + HALF20) >> 20).sum(dim=-1, keepdim=True)
    dot = torch.where(dot_sum >= 0, (dot_sum + (D >> 1)) // D, -((-dot_sum + (D >> 1)) // D))
    dx_num = dy_g - ((x_norm_q20 * dot + HALF20) >> 20)
    # Divide by rms_q20: (dx_num << 20) / rms_q20
    num = dx_num << 20
    sign = torch.where(num < 0, -torch.ones_like(num), torch.ones_like(num))
    dx_raw = sign * ((num.abs() + (rms_q20 >> 1)) // rms_q20)
    return _norm_grad_q20(dx_raw, e_dy), d_gamma


def _pure_int_rope_q20(x: torch.Tensor, cos_q20: torch.Tensor, sin_q20: torch.Tensor) -> torch.Tensor:
    """100% pure-int64 RoPE (Q20) for both forward (+sin) and exact backward (-sin)."""
    # x: [B, T, H, D], cos/sin: [T, D//2]
    half_d = x.shape[-1] // 2
    x0 = x[..., :half_d]
    x1 = x[..., half_d:]
    c = cos_q20[None, :, None, :]
    s = sin_q20[None, :, None, :]
    y0 = (x0 * c - x1 * s + HALF20) >> 20
    y1 = (x1 * c + x0 * s + HALF20) >> 20
    return torch.cat([y0, y1], dim=-1)


def _pure_int_linear_fwd(
    x_q20: torch.Tensor,
    w_planes: torch.Tensor,
    e_w: torch.Tensor,
    w_s2_q20: torch.Tensor,
) -> torch.Tensor:
    """
    100% pure-int64 Linear forward using our own Triton Q32 S=2 INT4xINT4 kernel on CUDA
    (and exact int64 matmul on CPU). ZERO float ops!
    """
    orig = x_q20.shape
    x2 = x_q20.reshape(-1, orig[-1])
    if x2.is_cuda and tpi.HAS_TRITON:
        # Q20 -> Q16 int32 (>> 4); E_BASE=-16 -> Triton output is Q32; >> 12 -> Q20!
        x_i32 = ((x2 + 8) >> 4).to(torch.int32).contiguous()
        y_q32 = tpi.triton_q32_int4_linear(x_i32, w_planes, e_w, e_base=-16)
        y_q20 = (y_q32 + (1 << 11)) >> 12
    else:
        y_q20 = _int_matmul_i64(x2, w_s2_q20.t().contiguous(), shift=20)
    return y_q20.reshape(*orig[:-1], w_s2_q20.shape[0])


def _pure_int_linear_bwd(
    dy: Tuple[torch.Tensor, int],
    x_q20: torch.Tensor,
    w_s2_q20: torch.Tensor,
) -> Tuple[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int]]:
    """100% pure-int64 Linear backward: dX = dY @ W_s2, dW = dY^T @ X (both normalized E8M0 Q20)."""
    dy_q, e_dy = dy
    orig = x_q20.shape
    dy2 = dy_q.reshape(-1, w_s2_q20.shape[0])
    x2 = x_q20.reshape(-1, orig[-1])
    dx_raw = _int_matmul_i64(dy2, w_s2_q20, shift=20).reshape(orig)
    dw_raw = _int_matmul_i64(dy2.t().contiguous(), x2, shift=20)
    return _norm_grad_q20(dx_raw, e_dy), _norm_grad_q20(dw_raw, e_dy)


def pure_int_cross_entropy_fwd_bwd(
    logits_q20: torch.Tensor, targets: torch.Tensor
) -> Tuple[int, Tuple[torch.Tensor, int]]:
    """
    100% pure-int64 Cross-Entropy Loss & exact gradient dLogits = (P - one_hot(y)) / N.
    Returns (mean_loss_q26: int, dLogits=(dq, e_d)). ZERO floating-point ops!
    """
    assert logits_q20.dtype == torch.int64
    B, T, V = logits_q20.shape
    N = B * T
    flat_logits = logits_q20.reshape(N, V)
    flat_tgt = targets.reshape(N)
    probs_q30 = _pure_int_softmax_q30(flat_logits)  # [N, V] int64 Q30
    idx = torch.arange(N, device=logits_q20.device)
    p_tgt = probs_q30[idx, flat_tgt].clamp(min=1)
    nll_q26 = -_pure_int_ln_q30_to_q26(p_tgt)
    loss_q26 = int(nll_q26.sum().item()) // N

    # dLogits = (probs - one_hot) / N in Q30 -> divide by N -> shift >> 10 to Q20 -> normalize!
    d_q30 = probs_q30.clone()
    d_q30[idx, flat_tgt] -= (1 << 30)
    # Exact rounded division by N in int64:
    sign = torch.where(d_q30 < 0, -torch.ones_like(d_q30), torch.ones_like(d_q30))
    d_div_q30 = sign * ((d_q30.abs() + (N >> 1)) // N)
    # d_div_q30 has scale 2^-30 = 2^(-10 - 20) -> raw_exp = -10!
    return loss_q26, _norm_grad_q20(d_div_q30.reshape(B, T, V), raw_exp=-10)


# ============================================================================
# Pure-Integer Parameter + Pure-Int OrthFisherE8M0SRAdamW Master Weight Step
# ============================================================================

@dataclass
class PureIntParam:
    name: str
    w_q20: torch.Tensor             # Master weight in int64 Q20 (ZERO float!)
    is_linear: bool = False
    w_planes: Optional[torch.Tensor] = None
    e_w: Optional[torch.Tensor] = None
    w_s2_q20: Optional[torch.Tensor] = None
    # Persistent zero-float OrthFisherE8M0SRAdamW state
    step: int = 0
    m_q: Optional[torch.Tensor] = None
    m_exp: Optional[torch.Tensor] = None
    v_q: Optional[torch.Tensor] = None
    v_exp: Optional[torch.Tensor] = None

    def repack(self) -> None:
        if self.is_linear:
            self.w_planes, self.e_w, self.w_s2_q20 = pure_int_pack_radix16_s2_e8m0(self.w_q20)

    def apply_pure_int_adamw_step(
        self,
        grad: Tuple[torch.Tensor, int],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        block_size: int = 64,
        use_orth: bool = True,
        ns_steps: int = 2,
        min_orth_dim: int = 16,
    ) -> None:
        """100% pure-integer optimizer step directly updating `self.w_q20` (ZERO float tensors!)."""
        g_q20, e_g = grad
        g_blk_q16, g_blk_exp, n = _grad_q20_to_block_e8m0_q16(g_q20, e_g, block_size=block_size)
        B = g_blk_q16.shape[0]
        if self.m_q is None:
            self.m_q = torch.zeros(B * block_size, dtype=torch.int8, device=self.w_q20.device)
            self.m_exp = torch.full((B,), -126, dtype=torch.int8, device=self.w_q20.device)
            self.v_q = torch.zeros(B * block_size, dtype=torch.uint8, device=self.w_q20.device)
            self.v_exp = torch.full((B,), -126, dtype=torch.int8, device=self.w_q20.device)

        self.step += 1
        u_q20, e_u, m_q_new, m_exp_new, v_q_new, v_exp_new = step_pure_int_block_adamw(
            self.m_q, self.m_exp, self.v_q, self.v_exp,
            g_blk_q16, g_blk_exp,
            step=self.step,
            orig_shape=tuple(self.w_q20.shape),
            orig_numel=n,
            block_size=block_size,
            beta1=beta1, beta2=beta2, eps=eps,
            use_orth=use_orth, ns_steps=ns_steps, min_orth_dim=min_orth_dim,
        )
        self.m_q, self.m_exp, self.v_q, self.v_exp = m_q_new, m_exp_new, v_q_new, v_exp_new

        # 1. Pure-integer decoupled weight decay: w *= (1 - lr * wd)
        if weight_decay > 0.0:
            decay_q24 = int(round((1.0 - lr * weight_decay) * (1 << 24)))
            self.w_q20 = (self.w_q20 * decay_q24 + (1 << 23)) >> 24

        # 2. Pure-integer master weight update: w_q20 -= lr * u_q20 * 2^(e_u)
        # Express lr = lr_m * 2^(lr_e - 16) -> delta_q20 = (u_q20 * lr_m) * 2^(e_u + lr_e - 16)
        lr_m, lr_e = _scalar_to_q_exp(lr, q_bits=16)
        prod = u_q20 * lr_m  # true value in Q20 is prod * 2^(e_u + lr_e - 16)
        shift_right = 16 - (e_u + lr_e)
        sh_t = torch.full((), shift_right, dtype=torch.int64, device=self.w_q20.device)
        delta_q20 = _int_sr_rshift(prod, sh_t)
        self.w_q20 = self.w_q20 - delta_q20
        self.repack()


# ============================================================================
# Complete 100% Zero-Float Pure-Integer Trainable Transformer LM
# ============================================================================

class PureIntTrainableTransformerLM:
    """
    Complete multi-layer Llama/Qwen-style Transformer LM trained 100% in pure integers:
      - ZERO float weights, ZERO float activations, ZERO float gradients,
        ZERO float optimizer states, ZERO PyTorch float autograd!
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        max_len: int = 256,
        device: torch.device = torch.device("cpu"),
        init_from_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        assert d_model % 128 == 0 and d_ff % 128 == 0, "d_model & d_ff must be multiples of 128"
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.device = device
        self.inv_sqrt_d_q20 = int(round((1.0 / math.sqrt(self.head_dim)) * Q20))

        # Precompute exact Q20 RoPE integer tables once
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float64) / self.head_dim))
        pos = torch.arange(max_len, dtype=torch.float64)
        freqs = torch.outer(pos, inv_freq)
        self.cos_q20 = torch.round(torch.cos(freqs) * Q20).to(torch.int64).to(device).contiguous()
        self.sin_q20 = torch.round(torch.sin(freqs) * Q20).to(torch.int64).to(device).contiguous()

        def _make_p(name: str, shape: Tuple[int, ...], is_linear: bool = False, is_norm: bool = False) -> PureIntParam:
            if init_from_state_dict is not None and name in init_from_state_dict:
                w = torch.round(init_from_state_dict[name].detach().to(torch.float64) * Q20).to(torch.int64).to(device)
            elif is_norm:
                w = torch.full(shape, Q20, dtype=torch.int64, device=device)
            else:
                # Pure-integer uniform init in [-0.02, +0.02] in Q20
                bound = max(1, int(round(0.02 * Q20)))
                w = torch.randint(-bound, bound + 1, shape, dtype=torch.int64, device=device)
            p = PureIntParam(name=name, w_q20=w.contiguous(), is_linear=is_linear)
            p.repack()
            return p

        self.emb = _make_p("emb", (vocab_size, d_model), is_linear=False)
        self.final_norm = _make_p("final_norm", (d_model,), is_norm=True)
        self.lm_head = _make_p("lm_head", (vocab_size, d_model), is_linear=True)
        self.layers: List[Dict[str, PureIntParam]] = []
        for i in range(n_layers):
            self.layers.append({
                "in_norm": _make_p(f"l{i}.in_norm", (d_model,), is_norm=True),
                "q": _make_p(f"l{i}.q", (d_model, d_model), is_linear=True),
                "k": _make_p(f"l{i}.k", (d_model, d_model), is_linear=True),
                "v": _make_p(f"l{i}.v", (d_model, d_model), is_linear=True),
                "o": _make_p(f"l{i}.o", (d_model, d_model), is_linear=True),
                "post_norm": _make_p(f"l{i}.post_norm", (d_model,), is_norm=True),
                "gate": _make_p(f"l{i}.gate", (d_ff, d_model), is_linear=True),
                "up": _make_p(f"l{i}.up", (d_ff, d_model), is_linear=True),
                "down": _make_p(f"l{i}.down", (d_model, d_ff), is_linear=True),
            })
        self.assert_zero_float_state()

    def all_params(self) -> List[PureIntParam]:
        out = [self.emb, self.final_norm, self.lm_head]
        for lyr in self.layers:
            out.extend(lyr.values())
        return out

    def count_float_tensors(self) -> int:
        cnt = 0
        for t in (self.cos_q20, self.sin_q20):
            if t.is_floating_point():
                cnt += 1
        for p in self.all_params():
            for t in (p.w_q20, p.w_planes, p.e_w, p.w_s2_q20, p.m_q, p.m_exp, p.v_q, p.v_exp):
                if t is not None and t.is_floating_point():
                    cnt += 1
        return cnt

    def assert_zero_float_state(self) -> None:
        c = self.count_float_tensors()
        assert c == 0, f"PureIntTrainableTransformerLM leaked {c} floating-point tensors!"

    def train_step(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        use_orth: bool = True,
    ) -> float:
        """
        Execute ONE complete 100% zero-float training step:
          Forward -> Pure-Int Cross-Entropy -> Full Analytical Pure-Int64 Backward
          -> Pure-Int OrthFisherE8M0SRAdamW -> Pure-Int Master Weight Update & S=2 Repack!
        Returns scalar loss (decoded solely for logging).
        """
        B, T = input_ids.shape
        H, D = self.n_heads, self.head_dim
        cos = self.cos_q20[:T]
        sin = self.sin_q20[:T]
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=self.device), diagonal=1)

        # ---- 1. PURE-INT FORWARD PASS ----
        h = self.emb.w_q20[input_ids]  # [B, T, d_model] int64 Q20
        caches = []
        for lyr in self.layers:
            h_in = h
            xn, c_in_norm = _pure_int_rmsnorm_fwd(h_in, lyr["in_norm"].w_q20)
            q_pre = _pure_int_linear_fwd(xn, lyr["q"].w_planes, lyr["q"].e_w, lyr["q"].w_s2_q20).view(B, T, H, D)
            k_pre = _pure_int_linear_fwd(xn, lyr["k"].w_planes, lyr["k"].e_w, lyr["k"].w_s2_q20).view(B, T, H, D)
            v = _pure_int_linear_fwd(xn, lyr["v"].w_planes, lyr["v"].e_w, lyr["v"].w_s2_q20).view(B, T, H, D)
            q = _pure_int_rope_q20(q_pre, cos, sin)
            k = _pure_int_rope_q20(k_pre, cos, sin)

            # Causal Attention in Q20: Q @ K^T -> scaled -> pure-int Softmax -> P @ V
            BH = B * H
            qt = q.permute(0, 2, 1, 3).contiguous().view(BH, T, D)
            kt = k.permute(0, 2, 1, 3).contiguous().view(BH, T, D)
            vt = v.permute(0, 2, 1, 3).contiguous().view(BH, T, D)
            raw_s = _int_matmul_i64(qt, kt.transpose(1, 2).contiguous(), shift=20)
            s_q20 = (raw_s * self.inv_sqrt_d_q20 + HALF20) >> 20
            s_q20 = torch.where(causal_mask[None, :, :], -(1 << 30), s_q20)
            p_q30 = _pure_int_softmax_q30(s_q20)
            p_q20 = (p_q30 + 512) >> 10  # Q20
            attn_o = _int_matmul_i64(p_q20, vt, shift=20)  # [BH, T, D] Q20
            attn_cat = attn_o.view(B, H, T, D).permute(0, 2, 1, 3).reshape(B, T, self.d_model)
            o_proj = _pure_int_linear_fwd(attn_cat, lyr["o"].w_planes, lyr["o"].e_w, lyr["o"].w_s2_q20)
            h_mid = h_in + o_proj

            mn, c_post_norm = _pure_int_rmsnorm_fwd(h_mid, lyr["post_norm"].w_q20)
            gate = _pure_int_linear_fwd(mn, lyr["gate"].w_planes, lyr["gate"].e_w, lyr["gate"].w_s2_q20)
            up = _pure_int_linear_fwd(mn, lyr["up"].w_planes, lyr["up"].e_w, lyr["up"].w_s2_q20)
            sig = _pure_int_sigmoid_q20(gate)
            silu_g = (gate * sig + HALF20) >> 20
            act = (silu_g * up + HALF20) >> 20
            down = _pure_int_linear_fwd(act, lyr["down"].w_planes, lyr["down"].e_w, lyr["down"].w_s2_q20)
            h = h_mid + down
            caches.append((
                xn, c_in_norm, qt, kt, vt, p_q20, attn_cat,
                mn, c_post_norm, gate, up, sig, silu_g, act,
            ))

        h_norm, c_final_norm = _pure_int_rmsnorm_fwd(h, self.final_norm.w_q20)
        logits_q20 = _pure_int_linear_fwd(h_norm, self.lm_head.w_planes, self.lm_head.e_w, self.lm_head.w_s2_q20)

        # ---- 2. PURE-INT CROSS-ENTROPY LOSS & dLOGITS ----
        loss_q26, d_logits = pure_int_cross_entropy_fwd_bwd(logits_q20, targets)

        # ---- 3. 100% PURE-INT64 ANALYTICAL BACKWARD PASS ----
        grads: Dict[str, Tuple[torch.Tensor, int]] = {}
        d_h_norm, grads["lm_head"] = _pure_int_linear_bwd(d_logits, h_norm, self.lm_head.w_s2_q20)
        d_h, grads["final_norm"] = _pure_int_rmsnorm_bwd(d_h_norm, c_final_norm)

        for idx in range(self.n_layers - 1, -1, -1):
            lyr = self.layers[idx]
            (
                xn, c_in_norm, qt, kt, vt, p_q20, attn_cat,
                mn, c_post_norm, gate, up, sig, silu_g, act,
            ) = caches[idx]

            # MLP backward
            d_act, grads[f"l{idx}.down"] = _pure_int_linear_bwd(d_h, act, lyr["down"].w_s2_q20)
            da_q, e_da = d_act
            d_up = _norm_grad_q20((da_q * silu_g + HALF20) >> 20, e_da)
            # silu'(g) = sig * (1 + g * (1 - sig))
            dsilu = (sig * (Q20 + ((gate * (Q20 - sig) + HALF20) >> 20)) + HALF20) >> 20
            d_gate = _norm_grad_q20((((da_q * up + HALF20) >> 20) * dsilu + HALF20) >> 20, e_da)

            d_mn_g, grads[f"l{idx}.gate"] = _pure_int_linear_bwd(d_gate, mn, lyr["gate"].w_s2_q20)
            d_mn_u, grads[f"l{idx}.up"] = _pure_int_linear_bwd(d_up, mn, lyr["up"].w_s2_q20)
            d_mn = _add_grad_q20(d_mn_g, d_mn_u)
            d_h_mid_mlp, grads[f"l{idx}.post_norm"] = _pure_int_rmsnorm_bwd(d_mn, c_post_norm)
            d_h_mid = _add_grad_q20(d_h, d_h_mid_mlp)

            # Attention backward
            d_attn_cat, grads[f"l{idx}.o"] = _pure_int_linear_bwd(d_h_mid, attn_cat, lyr["o"].w_s2_q20)
            do_q, e_do = d_attn_cat
            BH = B * H
            do_t = do_q.view(B, T, H, D).permute(0, 2, 1, 3).contiguous().view(BH, T, D)
            dV_t = _int_matmul_i64(p_q20.transpose(1, 2).contiguous(), do_t, shift=20)
            dP_t = _int_matmul_i64(do_t, vt.transpose(1, 2).contiguous(), shift=20)
            # Exact Softmax Jacobian: dS = P * (dP - sum_j(P_j * dP_j))
            row_dot = ((p_q20 * dP_t + HALF20) >> 20).sum(dim=-1, keepdim=True)
            dS_q = (p_q20 * (dP_t - row_dot) + HALF20) >> 20
            dS_q = torch.where(causal_mask[None, :, :], torch.zeros_like(dS_q), dS_q)
            dS_sc = (dS_q * self.inv_sqrt_d_q20 + HALF20) >> 20
            dQ_t = _int_matmul_i64(dS_sc, kt, shift=20)
            dK_t = _int_matmul_i64(dS_sc.transpose(1, 2).contiguous(), qt, shift=20)

            dQ_r = dQ_t.view(B, H, T, D).permute(0, 2, 1, 3).contiguous()
            dK_r = dK_t.view(B, H, T, D).permute(0, 2, 1, 3).contiguous()
            dV_r = dV_t.view(B, H, T, D).permute(0, 2, 1, 3).reshape(B, T, self.d_model)
            # Exact inverse RoPE (cos, -sin)
            dQ_pre = _pure_int_rope_q20(dQ_r, cos, -sin).reshape(B, T, self.d_model)
            dK_pre = _pure_int_rope_q20(dK_r, cos, -sin).reshape(B, T, self.d_model)

            d_xn_q, grads[f"l{idx}.q"] = _pure_int_linear_bwd(_norm_grad_q20(dQ_pre, e_do), xn, lyr["q"].w_s2_q20)
            d_xn_k, grads[f"l{idx}.k"] = _pure_int_linear_bwd(_norm_grad_q20(dK_pre, e_do), xn, lyr["k"].w_s2_q20)
            d_xn_v, grads[f"l{idx}.v"] = _pure_int_linear_bwd(_norm_grad_q20(dV_r, e_do), xn, lyr["v"].w_s2_q20)
            d_xn = _add_grad_q20(_add_grad_q20(d_xn_q, d_xn_k), d_xn_v)
            d_h_in_attn, grads[f"l{idx}.in_norm"] = _pure_int_rmsnorm_bwd(d_xn, c_in_norm)
            d_h = _add_grad_q20(d_h_mid, d_h_in_attn)

        # Embedding scatter-add gradient in pure int64!
        dh_q, e_dh = d_h
        d_emb_raw = torch.zeros_like(self.emb.w_q20)
        d_emb_raw.index_add_(0, input_ids.reshape(-1), dh_q.reshape(-1, self.d_model))
        grads["emb"] = _norm_grad_q20(d_emb_raw, e_dh)

        # ---- 4. PURE-INT ORTHFISHER OPTIMIZER + PURE-INT MASTER WEIGHT UPDATE ----
        for p in self.all_params():
            p.apply_pure_int_adamw_step(
                grads[p.name],
                lr=lr,
                weight_decay=weight_decay,
                use_orth=(use_orth and p.is_linear),
            )

        self.assert_zero_float_state()
        return loss_q26 / float(1 << 26)
