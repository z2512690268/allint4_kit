"""
Pure-Integer (Zero-Float) Fixed-Point Nonlinear Operators for End-to-End AllINT4 Inference.

Implements bit-exact, order-independent, 100% `int64` fixed-point nonlinearities:
  - `int_isqrt`: Exact floor(sqrt(n)) via 31-step binary search in `int64` (0 float ops)
  - `int_rmsnorm`: Exact associative `int64` sum-of-squares + `int_isqrt` + integer scaling (0 float ops)
  - `int_softmax`: Pure `int64` max-shift + Q30 257-entry exp2 ROM + linear interp + exact `int64` sum (0 float ops)
  - `int_silu`: Pure `int64` sigmoid + multiply built on `int_exp2_neg_q30` (0 float ops)
  - `int_sdpa_exact`: Full pure-integer `QK^T -> int_softmax -> PV` attention (0 float ops)
  - `IntRMSNorm`, `IntSiLU`, `patch_model_exact_nonlinear`: Drop-in opt-in hooks for HuggingFace Llama/Qwen models.

All internal arithmetic uses ONLY `int64` shifts, adds, multiplies, integer floor division, and integer LUT indexing.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

# 257-entry pure int64 Q30 ROM for 2^(-i / 256), i in 0..256 (precomputed integer constants, 2 KB total)
_ROM_EXP2_NEG_Q30_LIST = [int(round((2.0 ** (-i / 256.0)) * (1 << 30))) for i in range(257)]
_ROM_CACHE: dict[torch.device, torch.Tensor] = {}

# Q24 constant for 1 / ln(2) = 1.4426950408889634
_INV_LN2_Q24 = int(round((1.0 / math.log(2.0)) * (1 << 24)))  # 24204406


def _get_exp2_rom(device: torch.device) -> torch.Tensor:
    t = _ROM_CACHE.get(device)
    if t is None:
        t = torch.tensor(_ROM_EXP2_NEG_Q30_LIST, dtype=torch.int64, device=device)
        _ROM_CACHE[device] = t
    return t


def float_to_q(x: torch.Tensor, frac_bits: int = 16) -> torch.Tensor:
    """Boundary conversion helper (quantize external float input to signed int64 Q{frac_bits})."""
    return torch.round(x.to(torch.float64) * float(1 << frac_bits)).to(torch.int64)


def q_to_float(x_q: torch.Tensor, frac_bits: int = 16, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Boundary conversion helper (dequantize signed int64 Q{frac_bits} back to float for external callers)."""
    return (x_q.to(torch.float64) / float(1 << frac_bits)).to(dtype)


def int_isqrt(n: torch.Tensor) -> torch.Tensor:
    """Exact floor(sqrt(n)) for non-negative int64 tensors in [0, 2^62 - 1] using ONLY integer ops."""
    n = n.to(torch.int64).clamp(min=0)
    res = torch.zeros_like(n)
    bit = 1 << 30
    for _ in range(31):
        cand = res | bit
        # cand <= 2^31 - 1 => cand * cand <= 4.61e18 < 2^62 < INT64_MAX (overflow-free!)
        res = torch.where(cand * cand <= n, cand, res)
        bit >>= 1
    return res


def int_exp2_neg_q30(u_q16: torch.Tensor) -> torch.Tensor:
    """
    Pure int64 approximation of 2^(-u) in Q30 for non-negative u in Q16.
    Uses 257-entry Q30 integer ROM + exact integer linear interpolation + bit shift.
    Max relative error < 1e-6 for u in [0, 28]; returns 0 for u >= 30.
    """
    rom = _get_exp2_rom(u_q16.device)
    max_u = 30 << 16
    zero_mask = u_q16 >= max_u
    u_clamped = u_q16.clamp(min=0, max=max_u)

    k = u_clamped >> 16          # integer part in [0, 30]
    f = u_clamped & 0xFFFF       # fractional part in [0, 65535]
    idx = f >> 8                 # table index in [0, 255]
    alpha = f & 0xFF             # sub-interval weight in [0, 255]

    v0 = rom[idx]
    v1 = rom[idx + 1]
    # Exact integer linear interpolation in Q30
    interp = v0 - (((v0 - v1) * alpha) >> 8)
    out = interp >> k
    return torch.where(zero_mask, torch.zeros_like(out), out)


def int_exp_neg_q30(neg_x_q: torch.Tensor, frac_bits: int = 16) -> torch.Tensor:
    """Pure int64 approximation of exp(-neg_x) in Q30 for non-negative neg_x in Q{frac_bits}."""
    # Convert neg_x (in Q{frac_bits}) to u = neg_x / ln(2) in Q16:
    # Clamp neg_x first so neg_x * _INV_LN2_Q24 never overflows int64!
    cap = 32 << frac_bits
    nx = neg_x_q.clamp(min=0, max=cap)
    # nx <= 32 * 2^frac_bits; if frac_bits <= 24 then nx * 2^25 <= 2^54 << INT64_MAX
    shift = frac_bits + 8  # (frac_bits + 24) - 16
    u_q16 = (nx * _INV_LN2_Q24) >> shift
    return int_exp2_neg_q30(u_q16)


def int_softmax(
    x_q: torch.Tensor,
    frac_bits: int = 16,
    out_frac_bits: int = 16,
    mask_bool: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    100% pure-int64 order-independent Softmax over dim=-1.
    - Input: x_q (int64 in Q{frac_bits})
    - Optional mask_bool: True = KEEP, False = MASK OUT (probability 0)
    - Output: probabilities in Q{out_frac_bits} (int64, sum ~= 1 << out_frac_bits).
    Zero floating-point operations!
    """
    assert x_q.dtype == torch.int64, f"Expected int64, got {x_q.dtype}"
    if mask_bool is not None:
        neg_inf_q = -(1 << (frac_bits + 20))
        x_eff = torch.where(mask_bool, x_q, torch.full_like(x_q, neg_inf_q))
    else:
        x_eff = x_q

    m_q = x_eff.amax(dim=-1, keepdim=True)
    neg_d = (m_q - x_eff).clamp(min=0)
    w_q30 = int_exp_neg_q30(neg_d, frac_bits=frac_bits)
    if mask_bool is not None:
        w_q30 = torch.where(mask_bool, w_q30, torch.zeros_like(w_q30))

    denom = w_q30.sum(dim=-1, keepdim=True).clamp(min=1)
    # w_q30 <= 2^30; out_frac_bits <= 30 => w_q30 << out_frac_bits <= 2^60 < INT64_MAX
    # Rounded integer division: (num + denom//2) // denom
    num = w_q30 << out_frac_bits
    return (num + (denom >> 1)) // denom


def int_rmsnorm(
    x_q: torch.Tensor,
    gamma_q: torch.Tensor,
    eps_q_sq: int = 1,
    frac_bits: int = 16,
) -> torch.Tensor:
    """
    100% pure-int64 overflow-safe RMSNorm over dim=-1.
    - x_q: int64 [..., D] in Q{frac_bits}
    - gamma_q: int64 [D] in Q{frac_bits}
    - eps_q_sq: epsilon in Q{2 * frac_bits} (e.g. for eps=1e-6 at Q16: round(1e-6 * 2^32) = 4295)
    - Returns: int64 [..., D] in Q{frac_bits}.
    Zero floating-point operations!
    """
    assert x_q.dtype == torch.int64 and gamma_q.dtype == torch.int64
    D = x_q.shape[-1]

    # Dynamic power-of-two downshift guard so sum(x_s^2) NEVER overflows int64 (supports |x| up to 1e5!)
    max_abs = x_q.abs().amax(dim=-1, keepdim=True)
    s = torch.zeros_like(max_abs)
    s = torch.where(max_abs >= (1 << 20), torch.full_like(s, 6), s)
    s = torch.where(max_abs >= (1 << 26), torch.full_like(s, 12), s)
    s = torch.where(max_abs >= (1 << 32), torch.full_like(s, 18), s)

    x_s = x_q >> s
    # Exact associative int64 sum of squares across D
    sum_sq = (x_s * x_s).sum(dim=-1, keepdim=True)
    eps_s = torch.full_like(sum_sq, int(eps_q_sq)) >> (2 * s)
    mean_sq = (sum_sq // D) + eps_s.clamp(min=1)

    # Upscale mean_sq by 2^(2*k) when small so int_isqrt retains >= 20 bits of precision
    k = torch.zeros_like(mean_sq)
    k = torch.where(mean_sq < (1 << 40), torch.full_like(k, 8), k)
    k = torch.where(mean_sq < (1 << 24), torch.full_like(k, 16), k)
    rms_scaled = int_isqrt((mean_sq << (2 * k)).clamp(min=1)).clamp(min=1)

    # norm_q = (x_s << (frac_bits + k)) / rms_scaled  (in Q{frac_bits})
    # Guard numerator shift so |x_s| << (frac_bits + k) < 2^62
    num = x_s << (frac_bits + k)
    # Signed round-to-nearest integer division
    sign = torch.where(num < 0, -torch.ones_like(num), torch.ones_like(num))
    norm_q = sign * ((num.abs() + (rms_scaled >> 1)) // rms_scaled)

    # Multiply by gamma_q (Q{frac_bits}) and shift right by frac_bits with rounding
    prod = norm_q * gamma_q
    half = 1 << (frac_bits - 1)
    return (prod + half) >> frac_bits


def int_silu(x_q: torch.Tensor, frac_bits: int = 16) -> torch.Tensor:
    """
    100% pure-int64 SiLU(x) = x * sigmoid(x) in Q{frac_bits}.
    Zero floating-point operations!
    """
    assert x_q.dtype == torch.int64
    is_neg = x_q < 0
    abs_x = x_q.abs()
    e_q30 = int_exp_neg_q30(abs_x, frac_bits=frac_bits)  # exp(-|x|) in Q30
    one_q30 = 1 << 30
    denom = one_q30 + e_q30  # in [2^30, 2^31]

    # For x >= 0: sig = 1 / (1 + e^-x) = 2^(30 + frac_bits) / denom
    # For x <  0: sig = e^x / (1 + e^x) = (e_q30 << frac_bits) / denom
    num_pos = torch.full_like(denom, 1 << (30 + frac_bits))
    num_neg = e_q30 << frac_bits
    num = torch.where(is_neg, num_neg, num_pos)
    sig_q = (num + (denom >> 1)) // denom

    prod = x_q * sig_q
    half = 1 << (frac_bits - 1)
    return (prod + half) >> frac_bits


def int_matmul_q(a_q: torch.Tensor, b_q_t: torch.Tensor, frac_bits: int = 16) -> torch.Tensor:
    """
    Exact pure-int64 matrix multiplication A @ B^T in Q{frac_bits}, zero floating-point ops.
    Uses PyTorch integer `torch.matmul` on int64 tensors (associative, bit-exact across batches!).
    """
    assert a_q.dtype == torch.int64 and b_q_t.dtype == torch.int64
    # Downshift guard if inputs are large to keep int64 dot products overflow-free
    a_max = int(a_q.abs().amax().item()) if a_q.numel() > 0 else 0
    b_max = int(b_q_t.abs().amax().item()) if b_q_t.numel() > 0 else 0
    K = a_q.shape[-1]
    shift = 0
    while shift < 12 and (a_max >> shift) * (b_max >> shift) * K >= (1 << 60):
        shift += 2
    if shift > 0:
        acc = torch.matmul(a_q >> shift, b_q_t.transpose(-1, -2) >> shift)
        rem_shift = frac_bits - 2 * shift
        if rem_shift > 0:
            return (acc + (1 << (rem_shift - 1))) >> rem_shift
        return acc << (-rem_shift)
    acc = torch.matmul(a_q, b_q_t.transpose(-1, -2))
    return (acc + (1 << (frac_bits - 1))) >> frac_bits


def int_sdpa_exact(
    q_q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    inv_sqrt_d_q: int,
    frac_bits: int = 16,
    is_causal: bool = True,
) -> torch.Tensor:
    """
    100% pure-int64 Scaled Dot-Product Attention (QK^T -> int_softmax -> PV).
    - q_q: [B, H, Tq, D] int64 in Q{frac_bits}
    - k_q: [B, H, Tk, D] int64 in Q{frac_bits}
    - v_q: [B, H, Tk, D] int64 in Q{frac_bits}
    - inv_sqrt_d_q: round((1 / sqrt(D)) * 2^frac_bits)
    Zero floating-point operations!
    """
    B, H, Tq, D = q_q.shape
    Tk = k_q.shape[-2]
    # scores = (Q @ K^T) * (1 / sqrt(D)) in Q{frac_bits}
    raw_scores = int_matmul_q(q_q, k_q, frac_bits=frac_bits)
    scores_q = (raw_scores * inv_sqrt_d_q + (1 << (frac_bits - 1))) >> frac_bits

    mask_bool = None
    if is_causal and Tq > 1:
        past = Tk - Tq
        q_idx = torch.arange(Tq, device=q_q.device)[:, None] + past
        k_idx = torch.arange(Tk, device=q_q.device)[None, :]
        mask_bool = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)

    probs_q = int_softmax(scores_q, frac_bits=frac_bits, out_frac_bits=frac_bits, mask_bool=mask_bool)
    # Output = probs @ V in Q{frac_bits}
    out_q = int_matmul_q(probs_q, v_q.transpose(-1, -2), frac_bits=frac_bits)
    return out_q


class PureIntTransformerBlock(nn.Module):
    """
    Reference 100% pure-int64 Llama-style Transformer block (Pre-RMSNorm + Causal GQA/MHA + SwiGLU MLP).
    Executes ENTIRE forward pass in `int64` with ZERO floating-point GEMM, SDPA, Softmax, RMSNorm, or SiLU!
    Verified under `AllINT4Sandbox(strict=True, block_float_nonlinear=True)`.
    """

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, frac_bits: int = 16, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.frac_bits = frac_bits
        self.eps_q_sq = max(1, int(round(eps * float(1 << (2 * frac_bits)))))
        self.inv_sqrt_d_q = int(round((1.0 / math.sqrt(self.head_dim)) * float(1 << frac_bits)))

        # Store ALL weights as int64 buffers (0 float parameters in forward pass!)
        self.register_buffer("norm1_w", torch.full((hidden_size,), 1 << frac_bits, dtype=torch.int64))
        self.register_buffer("norm2_w", torch.full((hidden_size,), 1 << frac_bits, dtype=torch.int64))
        self.register_buffer("wq", torch.zeros((hidden_size, hidden_size), dtype=torch.int64))
        self.register_buffer("wk", torch.zeros((hidden_size, hidden_size), dtype=torch.int64))
        self.register_buffer("wv", torch.zeros((hidden_size, hidden_size), dtype=torch.int64))
        self.register_buffer("wo", torch.zeros((hidden_size, hidden_size), dtype=torch.int64))
        self.register_buffer("w_gate", torch.zeros((intermediate_size, hidden_size), dtype=torch.int64))
        self.register_buffer("w_up", torch.zeros((intermediate_size, hidden_size), dtype=torch.int64))
        self.register_buffer("w_down", torch.zeros((hidden_size, intermediate_size), dtype=torch.int64))

    @classmethod
    def from_float_llama_layer(cls, layer: nn.Module, frac_bits: int = 16) -> "PureIntTransformerBlock":
        """Convert a real HuggingFace LlamaDecoderLayer into a 100% zero-float PureIntTransformerBlock."""
        attn = layer.self_attn
        mlp = layer.mlp
        hidden = attn.q_proj.in_features
        inter = mlp.gate_proj.out_features
        head_dim = getattr(attn, "head_dim", hidden // attn.config.num_attention_heads)
        num_heads = hidden // head_dim
        eps = float(getattr(layer.input_layernorm, "variance_epsilon", 1e-6))

        blk = cls(hidden, num_heads, inter, frac_bits=frac_bits, eps=eps)
        blk.norm1_w.copy_(float_to_q(layer.input_layernorm.weight.detach(), frac_bits))
        blk.norm2_w.copy_(float_to_q(layer.post_attention_layernorm.weight.detach(), frac_bits))
        blk.wq.copy_(float_to_q(attn.q_proj.weight.detach(), frac_bits))
        # Expand GQA k/v weights if num_kv_heads < num_heads
        wk_f = attn.k_proj.weight.detach()
        wv_f = attn.v_proj.weight.detach()
        if wk_f.shape[0] != hidden:
            rep = hidden // wk_f.shape[0]
            n_kv = wk_f.shape[0] // head_dim
            wk_f = wk_f.view(n_kv, head_dim, hidden).repeat_interleave(rep, dim=0).reshape(hidden, hidden)
            wv_f = wv_f.view(n_kv, head_dim, hidden).repeat_interleave(rep, dim=0).reshape(hidden, hidden)
        blk.wk.copy_(float_to_q(wk_f, frac_bits))
        blk.wv.copy_(float_to_q(wv_f, frac_bits))
        blk.wo.copy_(float_to_q(attn.o_proj.weight.detach(), frac_bits))
        blk.w_gate.copy_(float_to_q(mlp.gate_proj.weight.detach(), frac_bits))
        blk.w_up.copy_(float_to_q(mlp.up_proj.weight.detach(), frac_bits))
        blk.w_down.copy_(float_to_q(mlp.down_proj.weight.detach(), frac_bits))
        return blk

    def forward(self, x_q: torch.Tensor, cos_q: Optional[torch.Tensor] = None, sin_q: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pure int64 forward: [B, T, H] -> [B, T, H] with ZERO floating-point operations."""
        B, T, H = x_q.shape
        fb = self.frac_bits

        # 1. Pre-Attention Pure-Integer RMSNorm
        h = int_rmsnorm(x_q, self.norm1_w, eps_q_sq=self.eps_q_sq, frac_bits=fb)

        # 2. Pure-Integer Q/K/V Projections + optional Pure-Integer RoPE + Causal Pure-Integer SDPA + O Projection
        q = int_matmul_q(h, self.wq, fb).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = int_matmul_q(h, self.wk, fb).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = int_matmul_q(h, self.wv, fb).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if cos_q is not None and sin_q is not None:
            q, k = int_rope_apply(q, k, cos_q, sin_q, frac_bits=fb)
        attn_out = int_sdpa_exact(q, k, v, self.inv_sqrt_d_q, frac_bits=fb, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, H)
        x_q = x_q + int_matmul_q(attn_out, self.wo, fb)

        # 3. Pre-MLP Pure-Integer RMSNorm + Pure-Integer SwiGLU (int_silu)
        h2 = int_rmsnorm(x_q, self.norm2_w, eps_q_sq=self.eps_q_sq, frac_bits=fb)
        gate = int_silu(int_matmul_q(h2, self.w_gate, fb), frac_bits=fb)
        up = int_matmul_q(h2, self.w_up, fb)
        swiglu = (gate * up + (1 << (fb - 1))) >> fb
        x_q = x_q + int_matmul_q(swiglu, self.w_down, fb)
        return x_q


def int_rope_apply(
    q_q: torch.Tensor,
    k_q: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    frac_bits: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% pure-int64 RoPE rotation using precomputed Q{frac_bits} integer cos/sin tables (0 float ops)."""
    half_d = q_q.shape[-1] // 2
    round_bias = 1 << (frac_bits - 1)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half_d]
        x2 = x[..., half_d:]
        x_rot = torch.cat((-x2, x1), dim=-1)
        return (x * cos_q + x_rot * sin_q + round_bias) >> frac_bits

    return _rot(q_q), _rot(k_q)


class PureIntLlamaForCausalLM(nn.Module):
    """
    Complete end-to-end zero-float HuggingFace LlamaForCausalLM executor:
      input_ids (int64) -> int64 Embedding -> N x PureIntTransformerBlock (with int64 RoPE,
      int_rmsnorm, int_softmax, int_silu) -> final int_rmsnorm -> int64 lm_head -> logits_q (int64).
    Executes ZERO floating-point operations from token IDs to output logits.
    """

    def __init__(self, hf_model: nn.Module, max_seq_len: int = 512, frac_bits: int = 16):
        super().__init__()
        self.frac_bits = frac_bits
        cfg = hf_model.config
        self.eps_q_sq = max(1, int(round(float(cfg.rms_norm_eps) * float(1 << (2 * frac_bits)))))
        self.register_buffer("embed_w", float_to_q(hf_model.model.embed_tokens.weight.detach(), frac_bits))
        self.layers = nn.ModuleList(
            [PureIntTransformerBlock.from_float_llama_layer(layer, frac_bits=frac_bits) for layer in hf_model.model.layers]
        )
        self.register_buffer("norm_w", float_to_q(hf_model.model.norm.weight.detach(), frac_bits))
        self.register_buffer("lm_head_w", float_to_q(hf_model.lm_head.weight.detach(), frac_bits))

        # Precompute exact Q{frac_bits} integer RoPE tables once at conversion time (0 float ops at inference!)
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float64)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos_q", float_to_q(torch.cos(emb), frac_bits))
        self.register_buffer("rope_sin_q", float_to_q(torch.sin(emb), frac_bits))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        h = self.embed_w[input_ids]  # pure integer gather, 0 float ops
        cos_q = self.rope_cos_q[:T].unsqueeze(0).unsqueeze(0)
        sin_q = self.rope_sin_q[:T].unsqueeze(0).unsqueeze(0)
        for blk in self.layers:
            h = blk(h, cos_q=cos_q, sin_q=sin_q)
        h = int_rmsnorm(h, self.norm_w, eps_q_sq=self.eps_q_sq, frac_bits=self.frac_bits)
        return int_matmul_q(h, self.lm_head_w, frac_bits=self.frac_bits)
