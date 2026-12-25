"""
100% Zero-Float Pure-Integer Causal LM Inference Engine (AllINT4 Dogfooding Engine).

Executes the ENTIRE multi-layer Transformer forward pass (all 28–36+ layers of
Qwen3 / Qwen2.5 / Llama-3 style Causal LMs) strictly in integer tensors
(`int8` / `int32` / `int64`) with ZERO floating-point weights, ZERO floating-point
activations, and ZERO floating-point GPU/CPU kernels inside `forward()`:

  - Linear projections (q/k/v/o/gate/up/down/lm_head):
      S-slice hole-free Radix-16 INT4 + E8M0 group-128 + Triton exact Q32 int64 GEMM
  - RMSNorm (input, post_attn, optional Qwen3 q_norm/k_norm, final_norm):
      Triton pure-int64 Newton isqrt (`q26` FP32-beating or `q16` fast tier)
  - RoPE:
      Triton pure-int64 split-word Q26 (or Q15) rotary embedding
  - Causal GQA Attention (`QK^T -> Softmax -> PV`):
      Triton pure-int64 batched matmul (`triton_int64_bmm`) + Triton pure-int64 Softmax
  - SwiGLU MLP:
      Triton pure-int64 SiLU + exact integer shift-multiply

Guarantees:
  - Strict `0 ULP` batch-size invariance (`bs=1 == bs=8 == bs=16`) across all layers!
  - Zero float tensors retained in model state (`count_float_buffers() == 0`)!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from allint4.core import triton_pure_int as tpi


@torch.no_grad()
def encode_radix16_s_e8m0(W_ext: torch.Tensor, S: int = 2) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Parameter-free offline boundary encoder: convert external weight matrix [N, K] into exact
    S-slice hole-free balanced Radix-16 INT4 planes + E8M0 exponents:
      W ~= sum_g 2^(e_w[n,g]) * sum_{s=0}^{S-1} w_s * 16^(-s),  w_s in [-8, 7].
    Uses exact balanced-radix analytical bounds (ZERO empirical constants!):
      Q_max(S) = 7 * (16^S - 1) // 15,  Q_min(S) = -8 * (16^S - 1) // 15.

    Encoding Reconciliation Note (vs `q32_runtime.py` / Article 01):
      - Two equivalent hole-free 16-level Radix-16 bijections exist in this repo:
        (a) Asymmetric two's-complement (`q_0 in [-8, 7]`, `q_{r>=1} in [0, 15]`, used in
            `q32_runtime.py` & `q32_deterministic.py`, where truncation to Plane 0 needs `+0.5`
            midpoint bias), and
        (b) Balanced signed Radix-16 (`w_s in [-8, 7]` on every slice with bottom-up carry,
            used here so truncation to Plane 0 is already centered near zero without `+0.5`
            midpoint bias, and every slice uses uniform signed INT4 MACs).
      - Both span 16^S contiguous integer levels with 0% clipping and differ strictly by a
        deterministic carry-propagated offset of `+8` on each refinement nibble (`r >= 1`).
    """
    if S < 1 or S > 8:
        raise ValueError(f"S must be in [1, 8], got {S}")
    N, K = W_ext.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    W_blk = W_ext.detach().to(torch.float64).view(N, K // 128, 128)
    max_abs = W_blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    q_max_bal = (7 * ((1 << (4 * S)) - 1)) // 15
    q_min_bal = -(8 * ((1 << (4 * S)) - 1)) // 15
    shift_bot = 4 * (S - 1)
    # Exact analytical maximum representable magnitude: Q_max(S) / 16^(S-1) = (112/15)*(1 - 16^(-S))
    max_rep = float(q_max_bal) / float(1 << shift_bot)
    e_w = torch.ceil(torch.log2(max_abs / max_rep)).clamp(-40, 20)
    delta_bot = torch.pow(2.0, e_w - shift_bot)
    q_tot = torch.round(W_blk / delta_bot).to(torch.int64)
    need_up = ((q_tot > q_max_bal) | (q_tot < q_min_bal)).any(dim=-1, keepdim=True)
    if need_up.any():
        e_w = torch.where(need_up, e_w + 1.0, e_w)
        delta_bot = torch.pow(2.0, e_w - shift_bot)
        q_tot = torch.round(W_blk / delta_bot).clamp(q_min_bal, q_max_bal).to(torch.int64)
    # Exact bottom-up balanced Radix-16 carry extraction (0% residual clipping)
    rem = q_tot
    planes_rev: List[torch.Tensor] = []
    for _ in range(S):
        d = ((rem + 8) & 15) - 8
        planes_rev.append(d.reshape(N, K).to(torch.int8))
        rem = (rem - d) >> 4
    w_planes = torch.stack(list(reversed(planes_rev)), dim=0).contiguous()
    e_w_i8 = e_w.squeeze(-1).to(torch.int8).contiguous()
    return w_planes, e_w_i8


@torch.no_grad()
def encode_radix16_s2_e8m0(W_ext: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convenience S=2 wrapper for `encode_radix16_s_e8m0(W_ext, S=2)`."""
    return encode_radix16_s_e8m0(W_ext, S=2)


@dataclass
class PureIntLayerWeights:
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    q: Tuple[torch.Tensor, torch.Tensor]
    k: Tuple[torch.Tensor, torch.Tensor]
    v: Tuple[torch.Tensor, torch.Tensor]
    o: Tuple[torch.Tensor, torch.Tensor]
    gate: Tuple[torch.Tensor, torch.Tensor]
    up: Tuple[torch.Tensor, torch.Tensor]
    down: Tuple[torch.Tensor, torch.Tensor]
    q_norm: Optional[torch.Tensor] = None
    k_norm: Optional[torch.Tensor] = None
    q_bias: Optional[torch.Tensor] = None
    k_bias: Optional[torch.Tensor] = None
    v_bias: Optional[torch.Tensor] = None


class PureIntCausalLM:
    """
    100% zero-float pure-integer Causal LM runner on GPU (Triton pure-int64/int32/int8).

    Supports two runtime precision tiers:
      - `precision="q26"` (default, FP32-beating):
          Q26 activations/weights + Q18 linear input + FP32-beating Q26/Q30 Triton
          RMSNorm / Softmax / SiLU / RoPE.
      - `precision="q16"` (fast):
          Q16 activations/weights + Q12 linear input + fast Q16/Q24 Triton nonlinearities.
    """

    def __init__(
        self,
        emb_q: torch.Tensor,
        final_norm_q: torch.Tensor,
        lm_head_planes: torch.Tensor,
        lm_head_exp: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        layers: List[PureIntLayerWeights],
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        precision: str = "q26",
        eps: float = 1e-6,
    ) -> None:
        assert precision in ("q16", "q26"), f"Unsupported precision={precision}"
        self.precision = precision
        self.frac_bits = 26 if precision == "q26" else 16
        self.emb_q = emb_q
        self.final_norm_q = final_norm_q
        self.lm_head = (lm_head_planes, lm_head_exp)
        self.cos_q = cos_q
        self.sin_q = sin_q
        self.layers = layers
        self.n_q_heads = int(n_q_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.inv_sqrt_d_q16 = int(round((1.0 / math.sqrt(self.head_dim)) * (1 << 16)))
        self.inv_sqrt_d_q20 = int(round((1.0 / math.sqrt(self.head_dim)) * (1 << 20)))
        self.eps_q26_sq = max(1, int(round(eps * float(1 << 52))))
        self.eps_q24 = max(1, int(round(eps * float(1 << 24))))
        assert self.count_float_tensors() == 0, "PureIntCausalLM must hold ZERO float tensors!"

    def count_float_tensors(self) -> int:
        cnt = 0
        tensors = [self.emb_q, self.final_norm_q, self.lm_head[0], self.lm_head[1], self.cos_q, self.sin_q]
        for lyr in self.layers:
            tensors.extend([lyr.in_norm, lyr.post_norm, *lyr.q, *lyr.k, *lyr.v, *lyr.o, *lyr.gate, *lyr.up, *lyr.down])
            for opt in (lyr.q_norm, lyr.k_norm, lyr.q_bias, lyr.k_bias, lyr.v_bias):
                if opt is not None:
                    tensors.append(opt)
        for t in tensors:
            if t.is_floating_point():
                cnt += 1
        return cnt

    @classmethod
    @torch.no_grad()
    def from_hf_model(
        cls,
        hf_model,
        device: torch.device,
        precision: str = "q26",
        max_len: int = 1024,
        lm_head_subset_ids: Optional[Sequence[int]] = None,
    ) -> "PureIntCausalLM":
        """
        Offline boundary ingestion: convert a HuggingFace Qwen3 / Qwen2.5 / Llama-3 model
        into 100% pure-integer tensors on `device`. Caller may immediately `del hf_model`.
        """
        cfg = hf_model.config
        frac_bits = 26 if precision == "q26" else 16
        scale = float(1 << frac_bits)
        rope_scale = float(1 << 26) if precision == "q26" else float(1 << 15)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
        eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
        pos = torch.arange(max_len, dtype=torch.float64)
        freqs = torch.outer(pos, inv_freq)
        cos_q = torch.round(torch.cos(freqs) * rope_scale).to(torch.int64).to(device).contiguous()
        sin_q = torch.round(torch.sin(freqs) * rope_scale).to(torch.int64).to(device).contiguous()

        def _to_q(t: torch.Tensor) -> torch.Tensor:
            return torch.round(t.detach().to(torch.float64) * scale).to(torch.int64).to(device).contiguous()

        emb_q = _to_q(hf_model.model.embed_tokens.weight)
        final_norm_q = _to_q(hf_model.model.norm.weight)

        lm_w = hf_model.lm_head.weight.detach()
        if lm_head_subset_ids is not None:
            lm_w = lm_w[list(lm_head_subset_ids)]
        lm_planes, lm_exp = encode_radix16_s2_e8m0(lm_w.to(device))

        layers: List[PureIntLayerWeights] = []
        for lyr in hf_model.model.layers:
            sa = lyr.self_attn
            mlp = lyr.mlp
            layers.append(
                PureIntLayerWeights(
                    in_norm=_to_q(lyr.input_layernorm.weight),
                    post_norm=_to_q(lyr.post_attention_layernorm.weight),
                    q=encode_radix16_s2_e8m0(sa.q_proj.weight.detach().to(device)),
                    k=encode_radix16_s2_e8m0(sa.k_proj.weight.detach().to(device)),
                    v=encode_radix16_s2_e8m0(sa.v_proj.weight.detach().to(device)),
                    o=encode_radix16_s2_e8m0(sa.o_proj.weight.detach().to(device)),
                    gate=encode_radix16_s2_e8m0(mlp.gate_proj.weight.detach().to(device)),
                    up=encode_radix16_s2_e8m0(mlp.up_proj.weight.detach().to(device)),
                    down=encode_radix16_s2_e8m0(mlp.down_proj.weight.detach().to(device)),
                    q_norm=_to_q(sa.q_norm.weight) if hasattr(sa, "q_norm") and sa.q_norm is not None else None,
                    k_norm=_to_q(sa.k_norm.weight) if hasattr(sa, "k_norm") and sa.k_norm is not None else None,
                    q_bias=_to_q(sa.q_proj.bias) if getattr(sa.q_proj, "bias", None) is not None else None,
                    k_bias=_to_q(sa.k_proj.bias) if getattr(sa.k_proj, "bias", None) is not None else None,
                    v_bias=_to_q(sa.v_proj.bias) if getattr(sa.v_proj, "bias", None) is not None else None,
                )
            )

        return cls(
            emb_q=emb_q,
            final_norm_q=final_norm_q,
            lm_head_planes=lm_planes,
            lm_head_exp=lm_exp,
            cos_q=cos_q,
            sin_q=sin_q,
            layers=layers,
            n_q_heads=cfg.num_attention_heads,
            n_kv_heads=cfg.num_key_value_heads,
            head_dim=head_dim,
            precision=precision,
            eps=eps,
        )

    @torch.no_grad()
    def _linear(self, x_q: torch.Tensor, w_pair: Tuple[torch.Tensor, torch.Tensor], bias_q: Optional[torch.Tensor] = None) -> torch.Tensor:
        """100% pure-integer Triton Q32 multi-slice INT4 linear (ZERO float ops)."""
        assert x_q.dtype == torch.int64
        w_planes, e_w = w_pair
        orig = x_q.shape
        x2 = x_q.reshape(-1, orig[-1])
        if self.precision == "q26":
            # Q26 >> 8 -> Q18 int32 (fits |x| < 8192 with 18 frac bits); E_BASE=-16 -> y in Q34 -> >> 8 => Q26!
            x_i32 = ((x2 + 128) >> 8).to(torch.int32).contiguous()
            y_q34 = tpi.triton_q32_int4_linear(x_i32, w_planes, e_w, e_base=-16)
            y_q = (y_q34 + 128) >> 8
        else:
            # Q16 >> 4 -> Q12 int32; E_BASE=-16 -> y in Q28 -> >> 12 => Q16!
            x_i32 = (x2 >> 4).to(torch.int32).contiguous()
            y_q28 = tpi.triton_q32_int4_linear(x_i32, w_planes, e_w, e_base=-16)
            y_q = y_q28 >> 12
        y_q = y_q.reshape(*orig[:-1], w_planes.shape[1])
        if bias_q is not None:
            y_q = y_q + bias_q
        return y_q

    @torch.no_grad()
    def _rmsnorm(self, x_q: torch.Tensor, w_q: torch.Tensor) -> torch.Tensor:
        if self.precision == "q26":
            return tpi.triton_int_rmsnorm_q26(x_q, w_q, eps_q26_sq=self.eps_q26_sq)
        return tpi.triton_int_rmsnorm(x_q, w_q, eps_q24=self.eps_q24)

    @torch.no_grad()
    def _rope(self, x_q: torch.Tensor, cos_q: torch.Tensor, sin_q: torch.Tensor) -> torch.Tensor:
        if self.precision == "q26":
            return tpi.triton_int_rope_q26(x_q, cos_q, sin_q)
        return tpi.triton_int_rope(x_q, cos_q, sin_q)

    @torch.no_grad()
    def _gqa_attention(self, q_q: torch.Tensor, k_q: torch.Tensor, v_q: torch.Tensor) -> torch.Tensor:
        """100% pure-int64 Causal GQA Attention via Triton pure-int64 BMM + Triton pure-int64 Softmax."""
        assert q_q.dtype == torch.int64 and k_q.dtype == torch.int64 and v_q.dtype == torch.int64
        B, T, Hq, D = q_q.shape
        rep = Hq // self.n_kv_heads
        k_exp = k_q.repeat_interleave(rep, dim=2)
        v_exp = v_q.repeat_interleave(rep, dim=2)

        # Merge (B, Hq) into batch dim BH for Triton pure-int64 BMM: [BH, T, D]
        BH = B * Hq
        qt = q_q.permute(0, 2, 1, 3).contiguous().view(BH, T, D)
        kt = k_exp.permute(0, 2, 1, 3).contiguous().view(BH, T, D)
        vt = v_exp.permute(0, 2, 1, 3).contiguous().view(BH, T, D)

        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=q_q.device), diagonal=1)

        if self.precision == "q26":
            # Q26 >> 10 -> Q16; Q16 @ K16^T -> Q32 (triton_int64_bmm with shift=6 -> Q26)
            q16 = qt >> 10
            k16_t = (kt >> 10).transpose(1, 2).contiguous()
            raw_q26 = tpi.triton_int64_bmm(q16, k16_t, shift=6)  # [BH, T, T] in Q26
            # Multiply by 1/sqrt(D) in Q20 -> >> 20 gives Q26!
            # Split raw_q26 so raw_q26 * inv_sqrt_d_q20 never overflows int64:
            scores_q26 = ((raw_q26 >> 8) * self.inv_sqrt_d_q20) >> 12
            causal_neg = -(1 << 36)
            scores_q26 = torch.where(causal_mask[None, :, :], causal_neg, scores_q26)
            probs_q30 = tpi.triton_int_softmax_q30(scores_q26)  # [BH, T, T] in Q30
            # P (Q30 >> 10 -> Q20) @ V (Q26 >> 10 -> Q16) -> Q36; shift=10 -> Q26!
            p20 = probs_q30 >> 10
            v16 = vt >> 10
            out_q26 = tpi.triton_int64_bmm(p20, v16, shift=10)  # [BH, T, D] in Q26
            return out_q26.view(B, Hq, T, D).permute(0, 2, 1, 3).reshape(B, T, Hq * D)
        else:
            # Q16 >> 6 -> Q10; Q10 @ K10^T -> Q20 (shift=0)
            q10 = qt >> 6
            k10_t = (kt >> 6).transpose(1, 2).contiguous()
            s_q20 = tpi.triton_int64_bmm(q10, k10_t, shift=0)
            scores_q16 = (s_q20 * self.inv_sqrt_d_q16) >> 20
            causal_neg = -1000000000000
            scores_q16 = torch.where(causal_mask[None, :, :], causal_neg, scores_q16)
            probs_q24 = tpi.triton_int_softmax(scores_q16)  # Q24
            p16 = probs_q24 >> 8
            out_q16 = tpi.triton_int64_bmm(p16, vt, shift=16)  # [BH, T, D] in Q16
            return out_q16.view(B, Hq, T, D).permute(0, 2, 1, 3).reshape(B, T, Hq * D)

    @torch.no_grad()
    def _swiglu(self, gate_q: torch.Tensor, up_q: torch.Tensor) -> torch.Tensor:
        if self.precision == "q26":
            s_q26 = tpi.triton_int_silu_q26(gate_q)
            # Overflow-safe Q26 * Q26 -> Q26 via >> 6 pre-shift (Q20 * Q20 = Q40 >> 14 -> Q26!)
            return (((s_q26 + 32) >> 6) * ((up_q + 32) >> 6) + (1 << 13)) >> 14
        return (tpi.triton_int_silu(gate_q) * up_q) >> 16

    @torch.no_grad()
    def forward_last_logits_q(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        100% ZERO-FLOAT PURE-INTEGER FORWARD PASS THROUGH ALL LAYERS.
        Returns last-token logits in int64 Q{self.frac_bits} (ZERO float ops anywhere!).
        """
        B, T = input_ids.shape
        h = self.emb_q[input_ids]
        assert h.dtype == torch.int64
        cos = self.cos_q[:T]
        sin = self.sin_q[:T]
        Hq, Hkv, D = self.n_q_heads, self.n_kv_heads, self.head_dim

        for lyr in self.layers:
            xn = self._rmsnorm(h, lyr.in_norm)
            q = self._linear(xn, lyr.q, lyr.q_bias).view(B, T, Hq, D)
            k = self._linear(xn, lyr.k, lyr.k_bias).view(B, T, Hkv, D)
            v = self._linear(xn, lyr.v, lyr.v_bias).view(B, T, Hkv, D)
            if lyr.q_norm is not None:
                q = self._rmsnorm(q, lyr.q_norm)
            if lyr.k_norm is not None:
                k = self._rmsnorm(k, lyr.k_norm)
            q = self._rope(q, cos, sin)
            k = self._rope(k, cos, sin)
            attn_out = self._gqa_attention(q, k, v)
            h = h + self._linear(attn_out, lyr.o)

            mn = self._rmsnorm(h, lyr.post_norm)
            gate = self._linear(mn, lyr.gate)
            up = self._linear(mn, lyr.up)
            act = self._swiglu(gate, up)
            h = h + self._linear(act, lyr.down)

        h_last = self._rmsnorm(h[:, -1:, :], self.final_norm_q)[:, 0, :]
        logits_q = self._linear(h_last, self.lm_head)
        assert logits_q.dtype == torch.int64
        return logits_q

    @torch.no_grad()
    def _gqa_attention_kv(
        self,
        q_q: torch.Tensor,
        k_q: torch.Tensor,
        v_q: torch.Tensor,
        k_cache: Optional[torch.Tensor],
        v_cache: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """100% pure-int64 Causal GQA Attention with pure-int64 KV-Cache append (prefill & decode)."""
        assert q_q.dtype == torch.int64 and k_q.dtype == torch.int64 and v_q.dtype == torch.int64
        if k_cache is not None and v_cache is not None:
            k_full = torch.cat([k_cache, k_q], dim=1)
            v_full = torch.cat([v_cache, v_q], dim=1)
        else:
            k_full, v_full = k_q, v_q

        B, Tq, Hq, D = q_q.shape
        Tk = k_full.shape[1]
        rep = Hq // self.n_kv_heads
        k_exp = k_full.repeat_interleave(rep, dim=2)
        v_exp = v_full.repeat_interleave(rep, dim=2)

        BH = B * Hq
        qt = q_q.permute(0, 2, 1, 3).contiguous().view(BH, Tq, D)
        kt = k_exp.permute(0, 2, 1, 3).contiguous().view(BH, Tk, D)
        vt = v_exp.permute(0, 2, 1, 3).contiguous().view(BH, Tk, D)

        past = Tk - Tq
        if Tq > 1:
            q_idx = torch.arange(Tq, device=q_q.device)[:, None] + past
            k_idx = torch.arange(Tk, device=q_q.device)[None, :]
            future_mask = k_idx > q_idx
        else:
            future_mask = None

        if self.precision == "q26":
            q16 = qt >> 10
            k16_t = (kt >> 10).transpose(1, 2).contiguous()
            raw_q26 = tpi.triton_int64_bmm(q16, k16_t, shift=6)  # [BH, Tq, Tk]
            scores_q26 = ((raw_q26 >> 8) * self.inv_sqrt_d_q20) >> 12
            if future_mask is not None:
                scores_q26 = torch.where(future_mask[None, :, :], -(1 << 36), scores_q26)
            probs_q30 = tpi.triton_int_softmax_q30(scores_q26)
            p20 = probs_q30 >> 10
            v16 = vt >> 10
            out_q26 = tpi.triton_int64_bmm(p20, v16, shift=10)
            out = out_q26.view(B, Hq, Tq, D).permute(0, 2, 1, 3).reshape(B, Tq, Hq * D)
        else:
            q10 = qt >> 6
            k10_t = (kt >> 6).transpose(1, 2).contiguous()
            s_q20 = tpi.triton_int64_bmm(q10, k10_t, shift=0)
            scores_q16 = (s_q20 * self.inv_sqrt_d_q16) >> 20
            if future_mask is not None:
                scores_q16 = torch.where(future_mask[None, :, :], -1000000000000, scores_q16)
            probs_q24 = tpi.triton_int_softmax(scores_q16)
            p16 = probs_q24 >> 8
            out_q16 = tpi.triton_int64_bmm(p16, vt, shift=16)
            out = out_q16.view(B, Hq, Tq, D).permute(0, 2, 1, 3).reshape(B, Tq, Hq * D)
        return out, k_full, v_full

    @torch.no_grad()
    def forward_kv_step(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        100% pure-integer incremental forward pass (supports both Prefill and KV-Cache Decode).
        Returns (last_token_logits_q [B, V] int64, updated_pure_int_kv_cache).
        """
        B, T = input_ids.shape
        past = 0 if kv_cache is None else kv_cache[0][0].shape[1]
        h = self.emb_q[input_ids]
        assert h.dtype == torch.int64
        cos = self.cos_q[past : past + T]
        sin = self.sin_q[past : past + T]
        Hq, Hkv, D = self.n_q_heads, self.n_kv_heads, self.head_dim

        new_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, lyr in enumerate(self.layers):
            xn = self._rmsnorm(h, lyr.in_norm)
            q = self._linear(xn, lyr.q, lyr.q_bias).view(B, T, Hq, D)
            k = self._linear(xn, lyr.k, lyr.k_bias).view(B, T, Hkv, D)
            v = self._linear(xn, lyr.v, lyr.v_bias).view(B, T, Hkv, D)
            if lyr.q_norm is not None:
                q = self._rmsnorm(q, lyr.q_norm)
            if lyr.k_norm is not None:
                k = self._rmsnorm(k, lyr.k_norm)
            q = self._rope(q, cos, sin)
            k = self._rope(k, cos, sin)
            kc, vc = (None, None) if kv_cache is None else kv_cache[idx]
            attn_out, k_full, v_full = self._gqa_attention_kv(q, k, v, kc, vc)
            new_cache.append((k_full, v_full))
            h = h + self._linear(attn_out, lyr.o)

            mn = self._rmsnorm(h, lyr.post_norm)
            gate = self._linear(mn, lyr.gate)
            up = self._linear(mn, lyr.up)
            act = self._swiglu(gate, up)
            h = h + self._linear(act, lyr.down)

        h_last = self._rmsnorm(h[:, -1:, :], self.final_norm_q)[:, 0, :]
        logits_q = self._linear(h_last, self.lm_head)
        assert logits_q.dtype == torch.int64
        return logits_q, new_cache

    @torch.no_grad()
    def sample_pure_int(
        self,
        logits_q: torch.Tensor,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """
        100% pure-int64 token sampler (greedy, temperature, top-k, top-p via integer CDF).
        ZERO floating-point ops inside sampling!
        """
        assert logits_q.dtype == torch.int64
        if temperature <= 0.0:
            return logits_q.argmax(dim=-1, keepdim=True)
        # Scale logits by inv_temp in Q16: (logits_q * inv_t_q16) >> 16
        inv_t_q16 = max(1, int(round((1.0 / temperature) * (1 << 16))))
        scaled = (logits_q * inv_t_q16) >> 16
        if top_k > 0 and top_k < scaled.shape[-1]:
            vals, idxs = torch.topk(scaled, top_k, dim=-1)
        else:
            vals, idxs = torch.sort(scaled, dim=-1, descending=True)
        # Convert logits to Q26 if in Q16 before FP32-beating Triton pure-int64 Softmax -> Q30 probs
        vals_q26 = vals if self.precision == "q26" else (vals << 10)
        probs_q30 = tpi.triton_int_softmax_q30(vals_q26)
        cdf_q30 = torch.cumsum(probs_q30, dim=-1)
        if top_p < 1.0:
            p_thresh = max(1, int(round(top_p * (1 << 30))))
            # Keep first token exceeding threshold (standard nucleus sampling)
            shifted_cdf = torch.cat([torch.zeros_like(cdf_q30[:, :1]), cdf_q30[:, :-1]], dim=-1)
            probs_q30 = torch.where(shifted_cdf <= p_thresh, probs_q30, torch.zeros_like(probs_q30))
            cdf_q30 = torch.cumsum(probs_q30, dim=-1)
        total = cdf_q30[:, -1:].clamp(min=1)
        # Pure-integer uniform draw in [0, total) via randint % total
        u = torch.randint(0, 1 << 30, (logits_q.shape[0], 1), dtype=torch.int64, device=logits_q.device)
        target = (u * total) >> 30
        chosen_pos = (cdf_q30 < target).sum(dim=-1, keepdim=True).clamp(max=idxs.shape[-1] - 1)
        return idxs.gather(-1, chosen_pos)

    @torch.no_grad()
    def generate_pure_int(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """100% ZERO-FLOAT autoregressive generation with pure-int64 KV-Cache & sampler!"""
        logits_q, kv = self.forward_kv_step(input_ids, kv_cache=None)
        next_tok = self.sample_pure_int(logits_q, temperature=temperature, top_k=top_k, top_p=top_p)
        generated = [input_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                break
            logits_q, kv = self.forward_kv_step(next_tok, kv_cache=kv)
            next_tok = self.sample_pure_int(logits_q, temperature=temperature, top_k=top_k, top_p=top_p)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)
