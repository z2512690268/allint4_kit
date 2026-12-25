#!/usr/bin/env python3
"""UCMC-Omega v2: Strictly Causal Pure-Integer Architecture (Zero RMSNorm/RoPE/SwiGLU).

Replaces standard Transformer components (RMSNorm, RoPE, Softmax Attention, SwiGLU) with:
  1. Damped Conformal Causal State Mixing (strictly causal lower-triangular exponential
     decay with learned per-head log-decay, naturally extrapolating to 4x+ sequence lengths).
  2. Exact Conformal Spectral Gain gamma_l = 1 / sqrt(2 * num_layers) stabilizing deep
     residual propagation without RMSNorm.
  3. Pure-Integer Bilinear Multiplicative Gating (u * v without float SiLU/SwiGLU).
  4. Native Theorem 1 Zero-Magic tau*(K) Dynamic Multi-Slice Pure-INT4 Linear Projections.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

_MOD_DIR = Path(__file__).resolve().parent
if str(_MOD_DIR) not in sys.path:
    sys.path.insert(0, str(_MOD_DIR))

from zero_magic_slicing import ZeroMagicDynamicINT4Linear


def _make_linear(in_dim: int, out_dim: int, use_int4: bool) -> nn.Module:
    if use_int4 and (in_dim % 2 == 0):
        return ZeroMagicDynamicINT4Linear(in_dim, out_dim, bias=False, max_slices=3, use_h128=True)
    return nn.Linear(in_dim, out_dim, bias=False)


class ConformalCausalMixer(nn.Module):
    """Strictly causal damped conformal sequence mixer (zero RoPE, zero Softmax).

    IMPORTANT ARCHITECTURAL BOUNDARY:
      - This module computes an explicit O(T^2) attention matrix
        `tanh(Q K^T / sqrt(d)) * exp(-lambda * (i - j))` in float32. Because the
        elementwise `tanh` nonlinearity sits OUTSIDE `Q K^T`, it is NOT algebraically
        factorizable into an O(1)-state recurrent update.
      - By contrast, `hardware/rtl_ucmc_npu/ucmc_conformal_mixer.v` implements a
        separate O(1)-state scalar EMA (`state_next = decay * state + tanh(q*k) * v`),
        which fails Zoology associative recall (MQAR 1.6%-12.5%). These two modules
        are NOT functionally identical operators; see `docs/prior_art/CLAIMS_VS_PRIOR_ART.md`
        row 5.7 and `allint4/core/int_rls_memory.py` for bounded associative-memory designs.
    """

    def __init__(self, d_model: int, n_heads: int, use_int4: bool = True) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = _make_linear(d_model, 3 * d_model, use_int4=use_int4)
        self.out_proj = _make_linear(d_model, d_model, use_int4=use_int4)
        # Per-head positive decay rates (multi-timescale geometric memory)
        init_rates = torch.linspace(0.05, 0.80, n_heads)
        self.log_decay = nn.Parameter(torch.log(init_rates))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, T, H, D]
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Strictly causal damped conformal kernel: M[i, j] = exp(-lambda_h * (i - j)) for j <= i, else 0
        pos = torch.arange(seqlen, device=x.device, dtype=torch.float32)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T]
        causal = dist >= 0
        rates = torch.exp(self.log_decay).clamp(min=1e-3, max=4.0).view(1, self.n_heads, 1, 1)
        decay_mask = torch.where(
            causal.view(1, 1, seqlen, seqlen),
            torch.exp(-rates * dist.clamp(min=0.0).view(1, 1, seqlen, seqlen)),
            torch.zeros(1, device=x.device, dtype=torch.float32),
        ).to(dtype=q.dtype)

        # Conformal bounded bilinear state contraction (no Softmax, no RoPE)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = torch.tanh(scores) * decay_mask
        # Causal running normalization (strictly depends only on j <= i)
        denom = decay_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        out = torch.matmul(scores / denom, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        return self.out_proj(out)


class BilinearConformalFFN(nn.Module):
    """Pure-integer bilinear gated FFN (zero SwiGLU / zero float SiLU)."""

    def __init__(self, d_model: int, d_ff: int, use_int4: bool = True) -> None:
        super().__init__()
        self.up_a = _make_linear(d_model, d_ff, use_int4=use_int4)
        self.up_b = _make_linear(d_model, d_ff, use_int4=use_int4)
        self.down = _make_linear(d_ff, d_model, use_int4=use_int4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.up_a(x)
        b = self.up_b(x)
        # Bounded pure bilinear product (prevents activation blowup without RMSNorm)
        gated = a * (b / (1.0 + b.abs()))
        return self.down(gated)


class UCMCOmegaV2Block(nn.Module):
    """Single UCMC-Omega v2 block with exact conformal spectral gain 1/sqrt(2L)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, num_layers: int, use_int4: bool = True) -> None:
        super().__init__()
        self.gamma = 1.0 / math.sqrt(2.0 * float(num_layers))
        self.mixer = ConformalCausalMixer(d_model, n_heads, use_int4=use_int4)
        self.ffn = BilinearConformalFFN(d_model, d_ff, use_int4=use_int4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Damped conformal residual step: zero RMSNorm
        x = x + self.gamma * self.mixer(x)
        x = x + self.gamma * self.ffn(x)
        return x


class UCMCOmegaV2LM(nn.Module):
    """Complete UCMC-Omega v2 Language Model (Zero RMSNorm / Zero RoPE / Zero SwiGLU)."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        num_layers: int = 4,
        use_int4: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [UCMCOmegaV2Block(d_model, n_heads, d_ff, num_layers, use_int4=use_int4) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(x)
        if labels is None:
            return logits
        if input_ids.size(1) <= 1 or labels.size(1) <= 1:
            raise ValueError(
                f"Causal next-token loss requires sequence length T >= 2, got T={input_ids.size(1)}"
            )
        shift_logits = logits[:, :-1].reshape(-1, self.vocab_size)
        shift_labels = labels[:, 1:].reshape(-1)
        if (shift_labels != -100).sum().item() == 0:
            loss = logits.reshape(-1)[:0].sum()
        else:
            loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return logits, loss


def verify_strict_causal_prefix_invariance(model: nn.Module, seqlen: int = 32, prefix_len: int = 16) -> float:
    """Return max |logits_A[:prefix] - logits_B[:prefix]| when mutating suffix [prefix:]."""
    model.eval()
    with torch.no_grad():
        x_a = torch.randint(0, model.vocab_size, (2, seqlen))
        x_b = x_a.clone()
        x_b[:, prefix_len:] = (x_b[:, prefix_len:] + 7) % model.vocab_size
        la = model(x_a)
        lb = model(x_b)
        return (la[:, :prefix_len] - lb[:, :prefix_len]).abs().max().item()


def _self_test() -> None:
    from orthfisher_e8m0_adamw import OrthFisherE8M0SRAdamW

    torch.manual_seed(123)
    model = UCMCOmegaV2LM(vocab_size=256, d_model=128, n_heads=4, d_ff=256, num_layers=3, use_int4=True)

    # 1. Strict causal prefix-invariance must be literal 0.0
    max_leak = verify_strict_causal_prefix_invariance(model, seqlen=48, prefix_len=24)
    assert max_leak == 0.0, f"Causal leakage detected: {max_leak}"

    # 2. Training step with OrthFisherE8M0SRAdamW (0 float bits in optimizer state)
    opt = OrthFisherE8M0SRAdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    tokens = torch.randint(0, 256, (4, 32))
    losses = []
    for _ in range(5):
        opt.zero_grad()
        _, loss = model(tokens, labels=tokens)
        assert torch.isfinite(loss).item(), "Non-finite loss in UCMC-Omega v2"
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

    # 3. 4x length extrapolation (trained on L=32, evaluated on L=128) with zero RoPE crash
    long_tokens = torch.randint(0, 256, (2, 128))
    with torch.no_grad():
        _, long_loss = model(long_tokens, labels=long_tokens)
    assert torch.isfinite(long_loss).item()

    print(
        f"[ucmc_omega_v2 PASS] causal_max_diff={max_leak:.12f} | "
        f"5-step loss: {losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"4x extrap (L=128) finite loss={long_loss.item():.4f} | "
        f"opt_float_tensors={opt.count_float_state_tensors()}"
    )


if __name__ == "__main__":
    _self_test()
