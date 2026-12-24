#!/usr/bin/env python3
"""
[UCMC-CleanEngine v1.0 | Standalone Zero-Baggage AllINT4 + O(1) Surprise-Gated Cold-Archive Engine!]
Our own clean, standalone inference engine for ANY real HuggingFace LLM (Qwen3 / Llama-3 / etc.):
  1. Full-Body AllINT4 Weights:
       - `embed_tokens` -> INT4 (g=64)
       - `lm_head` -> INT8 (S=2)
       - Backbone -> Auto-MCKP boundary INT8 + AWQ + Hadamard H_128 + OptClip INT4
       - Execution -> Fused Triton W4A16 Register-Unpacking Kernel (ZERO HBM dequant materialization!)
  2. TRUE O(1) Surprise-Gated `Ctx -> Iso-AllINT4 Cold Archive` (REPLACES growing DynamicCache KV pool!):
       - Fixed short-term `Ctx` window (`W_ctx = 256` recent tokens + `4` sink anchors)
       - When tokens exit `W_ctx`, Surprise Gate scores Key novelty (orthogonal residual outside routine
         background subspace + key norm saliency); routine filler is DROPPED (0 bytes!), while high-surprise
         novel tokens are physically packed into `uint8` Iso-AllINT4 inside a strictly bounded
         `M_cold` Cold Archive (`O(1)` constant memory regardless of context length!).
       - Physical cache accounting (Qwen3-8B: 36 layers, 8 KV heads, head_dim=128, B=1, W_ctx=256, M_cold=256):
           * Current FP32-scale KV payload (`kv_payload_bytes()`): `1,343,488 B/layer` -> exact `46.125 MiB`
             (FP32 scales prevent Hadamard-amplified FP16 overflow on large finite inputs; archived
             `ucmc_clean_engine_qwen3_8b.json` recorded `45.84 MiB` under the earlier FP16/BF16-scale format).
           * Persistent auxiliary state (`aux_state_bytes()`): `cold_score` + `bg_mean` + `cold_k_center`
             + `cold_v_center` (`13,312 B/layer` = `0.457 MiB` across 36 layers) + shared Hadamard `H`
             (`65,536 B` = `0.0625 MiB`) -> `0.5195 MiB` total aux.
           * Total resident cache (`total_cache_bytes()`): `kv_payload_bytes() + aux_state_bytes()`
             = `46.6445 MiB` (`46.64 MiB`) across 36 layers, constant for any context length!
  3. Live 4-Axis + Long-Context `4K / 16K / 32K` NIAH Benchmark vs Original BF16 Full-KV on REAL `Qwen3-8B`!
"""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import Cache
except ImportError:
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

    class Cache:  # type: ignore[no-redef]
        """Minimal standalone fallback base class when `transformers` is not installed."""
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

# Reuse our verified Fused Triton W4A16 & Final V2 converter modules cleanly
_PROD_CODE = Path(__file__).resolve().parent
if _PROD_CODE.is_dir() and str(_PROD_CODE) not in sys.path:
    sys.path.insert(0, str(_PROD_CODE))
_LOCAL_CODE = Path(__file__).resolve().parent / "kernels"
if _LOCAL_CODE.is_dir() and str(_LOCAL_CODE) not in sys.path:
    sys.path.insert(0, str(_LOCAL_CODE))

def _default_make_hadamard(dim: int, device: torch.device) -> torch.Tensor:
    """Normalized Sylvester-Hadamard matrix H (H @ H^T == I) for power-of-2 dim."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a positive power of 2, got {dim}")
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < dim:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(dim))


try:
    from eval_full_zoo_h20_4axis import NvidiaSmiPoller, _format_prompt, load_jsonl
except ImportError:
    NvidiaSmiPoller = None  # type: ignore[assignment]
    _format_prompt = None  # type: ignore[assignment]

    def load_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
        return rows


_REPO_ROOT = Path(__file__).resolve().parents[2]
_KERNELS_DIR = _REPO_ROOT / "hardware" / "kernels"
if _KERNELS_DIR.is_dir() and str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

try:
    from fused_triton_w4a16_w8a16 import fused_w4a16_linear, fused_w8a16_linear
except ImportError:
    fused_w4a16_linear = None  # type: ignore[assignment]
    fused_w8a16_linear = None  # type: ignore[assignment]

from auto_mckp_layer_guard import select_boundary_prior_fallback
from ucmc_converter import (
    _FP32_MIN_SUBNORMAL,
    _ldexp_exact,
    _pack_sym_int4_groups,
    _pack_sym_int8_rows,
    _safe_group_scale,
    _tensor_storage_sig,
    _unpack_sym_int4_groups,
    classify_ucmc_weight_policy,
    is_ucmc_embed_name,
    is_ucmc_head_name,
    is_ucmc_word_embed_name,
    resolve_ucmc_group_size,
    resolve_ucmc_skip_layers,
)


def _infer_layer_idx(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _replace_submodule(root: nn.Module, qualname: str, new_mod: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


class UCMCInt4Embedding(nn.Module):
    """Physical uint8 INT4 embedding table (`g=64` default) unpacking only indexed token rows."""

    def __init__(self, weight: torch.Tensor, group_size: int = 64):
        super().__init__()
        wf = weight.detach().float()
        vocab, dim = int(wf.shape[0]), int(wf.shape[1])
        self.num_embeddings = vocab
        self.embedding_dim = dim
        self.out_dtype = weight.dtype
        qweight, scales, k_pad, g_eff = _pack_sym_int4_groups(wf, group_size=int(group_size), use_hadamard=False)
        self.gsize = g_eff
        self.k_pad = k_pad
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        pk = F.embedding(input_ids, self.qweight)
        sc = F.embedding(input_ids, self.scales)
        q_lo = (pk & 0x0F).to(torch.int8) - 8
        q_hi = ((pk >> 4) & 0x0F).to(torch.int8) - 8
        q = torch.stack((q_lo, q_hi), dim=-1).reshape(*input_ids.shape, self.k_pad // self.gsize, self.gsize).float()
        out = (q * sc.unsqueeze(-1)).reshape(*input_ids.shape, self.k_pad)[..., : self.embedding_dim]
        return out.to(self.out_dtype)


class UCMCInt8Embedding(nn.Module):
    """Physical int8 per-row embedding (`S=2`) matching converter tied-embedding protection."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        wf = weight.detach().float()
        self.num_embeddings = int(wf.shape[0])
        self.embedding_dim = int(wf.shape[1])
        self.out_dtype = weight.dtype
        qw, sc_1d = _pack_sym_int8_rows(wf)
        self.register_buffer("qweight", qw)
        self.register_buffer("scales", sc_1d)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        qw = F.embedding(input_ids, self.qweight).float()
        # R9-P1-04: `self.scales` is 1D [vocab]; unsqueeze(-1) to 2D [vocab, 1] for F.embedding
        # so arbitrary-shape integer `input_ids` (0D/1D/2D/3D) broadcast cleanly with `qw`!
        sc = F.embedding(input_ids, self.scales.unsqueeze(-1))
        return (qw * sc).to(self.out_dtype)


class UCMCFusedInt8Linear(nn.Module):
    """Physical int8 per-row quantized Linear (`S=2`) backed by `fused_w8a16_linear`."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        wf = linear.weight.detach().float()
        if not torch.isfinite(wf).all():
            raise ValueError("UCMCFusedInt8Linear received non-finite weight tensor")
        qw, sc_1d = _pack_sym_int8_rows(wf)
        self.register_buffer("qweight", qw)
        self.register_buffer("scales", sc_1d)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if fused_w8a16_linear is not None:
            return fused_w8a16_linear(x, self.qweight, self.scales, bias=self.bias)
        y = UCMCFusedInt4Linear._safe_w4a16_linear_fp32(
            x.float().unsqueeze(-2),
            self.qweight.unsqueeze(1),
            self.scales.float().unsqueeze(1),
            bias=self.bias,
            inv_awq=None,
            hadamard_H=None,
        )
        return y.to(x.dtype)


_HADAMARD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _get_cached_hadamard(dim: int, device: torch.device) -> torch.Tensor:
    key = (int(dim), str(device))
    H = _HADAMARD_CACHE.get(key)
    if H is None or H.device != device:
        H = _default_make_hadamard(dim, device)
        _HADAMARD_CACHE[key] = H
    return H


class UCMCFusedInt4Linear(nn.Module):
    """Physical uint8 INT4 Linear with optional AWQ + Sylvester-Hadamard rotation backed by `fused_w4a16_linear`."""

    def __init__(
        self,
        linear: nn.Linear,
        awq_scale: Optional[torch.Tensor] = None,
        group_size: int = 128,
        use_hadamard: bool = True,
    ):
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        wf = linear.weight.detach().float()
        if not torch.isfinite(wf).all():
            raise ValueError("UCMCFusedInt4Linear received non-finite weight tensor")
        s_vec = None
        inv_awq = None
        if awq_scale is not None:
            cand = awq_scale.detach().to(device=wf.device, dtype=torch.float32).reshape(-1)
            if cand.numel() == self.in_features:
                if not torch.isfinite(cand).all():
                    raise ValueError("UCMCFusedInt4Linear received non-finite AWQ scale vector")
                s_vec = cand.clamp(min=1e-4, max=1e4)
                inv_awq = (1.0 / s_vec).contiguous()

        self.use_hadamard = bool(use_hadamard and self.in_features >= 2)
        qweight, scales_fp32, k_pad, g_eff = _pack_sym_int4_groups(
            wf, group_size=int(group_size), use_hadamard=self.use_hadamard, awq_s=s_vec
        )
        self.gsize = g_eff
        self.k_pad = k_pad
        if inv_awq is not None:
            # R4-P1-05 & R9-P1-03: Enforce identical post-AWQ inverse-scale finiteness check as ucmc_converter
            # across direct UCMCFusedInt4Linear and _default_convert_to_final_v2!
            w_chk = _unpack_sym_int4_groups(
                qweight, scales_fp32, orig_k=self.in_features, group_size=g_eff, use_hadamard=self.use_hadamard
            )
            w_chk = w_chk * inv_awq.float().unsqueeze(0)
            if not torch.isfinite(w_chk).all():
                raise ValueError(
                    "UCMCFusedInt4Linear: AWQ inverse scaling on extreme finite weight exceeds finite FP32 domain"
                )
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales_fp32)
        if inv_awq is not None:
            self.register_buffer("inv_awq", inv_awq)
        else:
            self.inv_awq = None
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    @staticmethod
    def _f32_bits_to_exact_me(u: int):
        exp_bits = (u >> 23) & 0xFF
        frac = u & 0x7FFFFF
        if exp_bits == 0:
            if frac == 0:
                return 0, 0
            mant, exp = frac, -149
        elif exp_bits == 0xFF:
            return None, None
        else:
            mant, exp = (1 << 23) | frac, exp_bits - 150
        if (u >> 31) & 1:
            mant = -mant
        return mant, exp

    @staticmethod
    def _exact_me_to_f32(num: int, exp: int) -> float:
        import struct
        if num == 0:
            return 0.0
        neg = num < 0
        mag = -num if neg else num
        bl = mag.bit_length()
        e_unbiased = exp + bl - 1
        if e_unbiased > 127:
            return float("-inf") if neg else float("inf")
        if e_unbiased >= -126:
            shift = bl - 24
            if shift > 0:
                q = mag >> shift
                rem = mag & ((1 << shift) - 1)
                half = 1 << (shift - 1)
                if rem > half or (rem == half and (q & 1)):
                    q += 1
                    if q == (1 << 24):
                        q >>= 1
                        e_unbiased += 1
                        if e_unbiased > 127:
                            return float("-inf") if neg else float("inf")
            else:
                q = mag << (-shift)
            exp_bits = e_unbiased + 127
            frac = q & 0x7FFFFF
        else:
            shift = -149 - exp
            if shift <= 0:
                q = mag << (-shift)
            elif shift > bl + 1:
                q = 0
            else:
                q = mag >> shift
                rem = mag & ((1 << shift) - 1)
                half = 1 << (shift - 1)
                if rem > half or (rem == half and (q & 1)):
                    q += 1
            if q == 0:
                return -0.0 if neg else 0.0
            if q >= (1 << 23):
                exp_bits, frac = 1, 0
            else:
                exp_bits, frac = 0, q
        u = ((1 if neg else 0) << 31) | (exp_bits << 23) | frac
        return struct.unpack("<f", struct.pack("<I", u))[0]

    @classmethod
    def _safe_w4a16_linear_fp32(
        cls,
        x_blk: torch.Tensor,
        q_i8: torch.Tensor,
        scales_f: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        inv_awq: Optional[torch.Tensor] = None,
        hadamard_H: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Per-(sample, output_channel) independent W4A16 contraction with ZERO FP64 (R6-P1-02..05):
        vectorized O(M*N) fast path for well-conditioned cells + exact pure-integer Kulisch
        accumulator (single final IEEE-754 RNE rounding) for extreme exponents or cancellation!
        """
        orig_prefix = x_blk.shape[:-2]
        G, gsize = int(x_blk.shape[-2]), int(x_blk.shape[-1])
        N = int(q_i8.shape[0])
        K = G * gsize
        M = 1
        for d in orig_prefix:
            M *= int(d)
        dev = x_blk.device
        if M == 0 or N == 0:
            return torch.empty((*orig_prefix, N), dtype=torch.float32, device=dev)
        xf_2d = x_blk.float().reshape(M, K)
        sf_2d = scales_f.float().reshape(N, G)
        bf_1d = bias.float().reshape(N) if bias is not None else None
        af_1d = inv_awq.float().reshape(K) if inv_awq is not None else None

        row_x_bad = (~torch.isfinite(xf_2d)).any(dim=-1) | (
            (xf_2d != 0.0) & ((xf_2d.abs() > 1e12) | (xf_2d.abs() < 1e-12))
        ).any(dim=-1)
        awq_bad = False
        if af_1d is not None:
            awq_bad = bool(
                ((~torch.isfinite(af_1d)) | (af_1d.abs() > 1e6) | ((af_1d != 0.0) & (af_1d.abs() < 1e-6))).any().item()
            )
        col_s_bad = (~torch.isfinite(sf_2d)).any(dim=-1) | (
            (sf_2d != 0.0) & ((sf_2d.abs() > 1e12) | (sf_2d.abs() < 1e-12))
        ).any(dim=-1)
        if bf_1d is not None:
            col_bad = col_s_bad | (~torch.isfinite(bf_1d)) | (bf_1d.abs() > 1e12)
        else:
            col_bad = col_s_bad

        need_exact = (
            torch.ones((M, N), dtype=torch.bool, device=dev)
            if awq_bad
            else (row_x_bad[:, None] | col_bad[None, :])
        )
        if not bool(need_exact.all().item()):
            x_clean = torch.where(row_x_bad[:, None], torch.zeros_like(xf_2d), xf_2d)
            if af_1d is not None:
                x_clean = x_clean * af_1d.unsqueeze(0)
            s_clean = torch.where(col_bad[:, None], torch.zeros_like(sf_2d), sf_2d)
            w_clean = (q_i8.float() * s_clean.unsqueeze(-1)).reshape(N, K)
            if hadamard_H is not None:
                # R7-P1-02: Bound pre-Hadamard cancellation BEFORE rotating `x_clean @ H`!
                h_f = hadamard_H.float()
                h_abs = h_f[0, 0].abs()
                x_g_l1 = x_clean.abs().reshape(M, G, gsize).sum(dim=-1)
                w_g_l1 = w_clean.abs().reshape(N, G, gsize).sum(dim=-1)
                abs_bound = (x_g_l1 @ w_g_l1.t()) * h_abs
                x_rot = (x_clean.reshape(M, G, gsize) @ h_f).reshape(M, K)
                y_out = x_rot @ w_clean.t()
                abs_bound = torch.maximum(abs_bound, x_rot.abs() @ w_clean.abs().t())
            else:
                y_out = x_clean @ w_clean.t()
                abs_bound = x_clean.abs() @ w_clean.abs().t()
            if bf_1d is not None:
                b_clean = torch.where(col_bad, torch.zeros_like(bf_1d), bf_1d)
                y_out = y_out + b_clean.unsqueeze(0)
                abs_bound = abs_bound + b_clean.abs().unsqueeze(0)
            cell_cancel = (
                (~torch.isfinite(y_out))
                | (~torch.isfinite(abs_bound))
                | (abs_bound > 1e24)
                | ((abs_bound > 0.0) & (y_out.abs() < abs_bound * 1e-3))
            )
            need_exact = need_exact | cell_cancel
        else:
            y_out = torch.zeros((M, N), dtype=torch.float32, device=dev)

        if bool(need_exact.any().item()):
            nz_idx = need_exact.nonzero(as_tuple=False).cpu().tolist()
            rows_needed = sorted({r for r, _ in nz_idx})
            cols_needed = sorted({c for _, c in nz_idx})

            x_bits = xf_2d[rows_needed].detach().cpu().contiguous().view(torch.int32).tolist()
            x_me = {r: [cls._f32_bits_to_exact_me(u & 0xFFFFFFFF) for u in x_bits[i]] for i, r in enumerate(rows_needed)}

            if af_1d is not None:
                a_bits = af_1d.detach().cpu().contiguous().view(torch.int32).tolist()
                awq_me = [cls._f32_bits_to_exact_me(u & 0xFFFFFFFF) for u in a_bits]
            else:
                awq_me = None

            s_bits = sf_2d[cols_needed].detach().cpu().contiguous().view(torch.int32).tolist()
            s_me = {c: [cls._f32_bits_to_exact_me(u & 0xFFFFFFFF) for u in s_bits[i]] for i, c in enumerate(cols_needed)}

            if bf_1d is not None:
                b_bits = bf_1d[cols_needed].detach().cpu().contiguous().view(torch.int32).tolist()
                b_me = {c: cls._f32_bits_to_exact_me(b_bits[i] & 0xFFFFFFFF) for i, c in enumerate(cols_needed)}
            else:
                b_me = None

            q_sub = q_i8[cols_needed].detach().cpu().to(torch.int32)
            if hadamard_H is not None:
                h_cpu = hadamard_H.detach().float().cpu().contiguous()
                h_abs_bits = h_cpu[0, 0].abs().view(torch.int32).item() & 0xFFFFFFFF
                mh, eh = cls._f32_bits_to_exact_me(h_abs_bits)
                h_sign_t = torch.where(
                    h_cpu >= 0.0,
                    torch.ones_like(h_cpu, dtype=torch.int32),
                    -torch.ones_like(h_cpu, dtype=torch.int32),
                ).t().contiguous()
                q_eff_cpu = torch.matmul(q_sub, h_sign_t).tolist()
            else:
                mh, eh = 1, 0
                q_eff_cpu = q_sub.tolist()
            q_eff = {c: q_eff_cpu[i] for i, c in enumerate(cols_needed)}

            for r, c in nz_idx:
                xm = x_me[r]
                sm = s_me[c]
                qo = q_eff[c]
                terms = []
                non_finite_hit = False
                for g in range(G):
                    ms, es = sm[g]
                    if ms is None:
                        non_finite_hit = True
                        break
                    if ms == 0:
                        continue
                    qg = qo[g]
                    base_k = g * gsize
                    for k in range(gsize):
                        qv = qg[k]
                        if qv == 0:
                            continue
                        mx, ex = xm[base_k + k]
                        if mx is None:
                            non_finite_hit = True
                            break
                        if mx == 0:
                            continue
                        if awq_me is not None:
                            ma, ea = awq_me[base_k + k]
                            if ma is None:
                                non_finite_hit = True
                                break
                            if ma == 0:
                                continue
                            if mh != 1 or eh != 0:
                                terms.append((mx * ma * qv * mh * ms, ex + ea + eh + es))
                            else:
                                terms.append((mx * ma * qv * ms, ex + ea + es))
                        else:
                            if mh != 1 or eh != 0:
                                terms.append((mx * qv * mh * ms, ex + eh + es))
                            else:
                                terms.append((mx * qv * ms, ex + es))
                    if non_finite_hit:
                        break
                if (not non_finite_hit) and b_me is not None:
                    mb, eb = b_me[c]
                    if mb is None:
                        non_finite_hit = True
                    elif mb != 0:
                        terms.append((mb, eb))
                if non_finite_hit:
                    xr = xf_2d[r : r + 1]
                    if af_1d is not None:
                        xr = xr * af_1d.unsqueeze(0)
                    if hadamard_H is not None:
                        xr = (xr.reshape(1, G, gsize) @ hadamard_H.float()).reshape(1, K)
                    wc = (q_i8[c].float() * sf_2d[c].unsqueeze(-1)).reshape(K)
                    v = (xr.squeeze(0) * wc).sum()
                    if bf_1d is not None:
                        v = v + bf_1d[c]
                    y_out[r, c] = v
                elif not terms:
                    y_out[r, c] = 0.0
                else:
                    min_e = min(e for _, e in terms)
                    acc = 0
                    for num_i, e_i in terms:
                        acc += num_i << (e_i - min_e)
                    y_out[r, c] = cls._exact_me_to_f32(acc, min_e)

        return y_out.reshape(*orig_prefix, N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        n_grp = self.k_pad // self.gsize
        # R7-P1-03, R7-P1-04, R7-P1-05, R6-P1-06: Strict PER-ROW CUDA Triton guard covering
        # overflow, FP16 scale/AWQ/Hadamard underflow, and joint product cancellation!
        use_cuda_triton = (
            (fused_w4a16_linear is not None)
            and x.is_cuda
            and (self.gsize == 128)
            and (self.k_pad % 128 == 0)
        )
        if use_cuda_triton:
            orig_prefix = x.shape[:-1]
            M_tot = 1
            for _d in orig_prefix:
                M_tot *= int(_d)
            _fmax_x = float(torch.finfo(orig_dtype).max)
            _is_fp16 = (orig_dtype == torch.float16)
            _min_ok = 1e-3 if _is_fp16 else 1e-12
            _sf = self.scales.detach().float()
            _col_s_max = _sf.abs().amax(dim=-1) if _sf.numel() > 0 else torch.zeros((self.out_features,), device=x.device)
            _col_s_bad = (
                (~torch.isfinite(_sf)).any(dim=-1)
                | ((_sf != 0.0) & (_sf.abs() < _min_ok)).any(dim=-1)
                | (_col_s_max * 8.0 >= min(1e6, _fmax_x * 0.25))
            )
            _bf = self.bias.detach().float() if self.bias is not None else None
            if _bf is not None:
                _col_s_bad = _col_s_bad | (~torch.isfinite(_bf)) | (_bf.abs() >= min(1e12, _fmax_x * 0.25))
            col_ok = ~_col_s_bad  # [N] strictly per-column independent (R8-P1-03)!
            _af = self.inv_awq.detach().float() if self.inv_awq is not None else None
            _a_bad = False if _af is None else bool(((~torch.isfinite(_af)) | (_af.abs() > 1e6) | ((_af != 0.0) & (_af.abs() < 1e-6))).any().item())
            _h_gain = math.sqrt(float(self.gsize)) if self.use_hadamard else 1.0
            if M_tot > 0 and (not _a_bad) and bool(col_ok.any().item()):
                x2d_f = x.float().reshape(M_tot, self.in_features)
                row_nonfin = (~torch.isfinite(x2d_f)).any(dim=-1)
                row_sub = ((x2d_f != 0.0) & (x2d_f.abs() < _min_ok)).any(dim=-1)
                if _af is not None:
                    xa_f = x2d_f * _af.to(device=x2d_f.device).unsqueeze(0)
                    row_sub = row_sub | ((xa_f != 0.0) & (xa_f.abs() < _min_ok)).any(dim=-1)
                    row_eff_max = xa_f.abs().amax(dim=-1)
                else:
                    xa_f = x2d_f
                    row_eff_max = x2d_f.abs().amax(dim=-1)
                row_ok = (~row_nonfin) & (~row_sub) & ((row_eff_max * _h_gain) < min(1e6, _fmax_x * 0.25))
                if bool(row_ok.any().item()):
                    xh_pre = torch.where(row_ok[:, None], xa_f, torch.zeros_like(xa_f))
                    if self.k_pad > self.in_features:
                        xh_pre = F.pad(xh_pre, (0, self.k_pad - self.in_features))
                    if self.use_hadamard:
                        H = _get_cached_hadamard(self.gsize, xh_pre.device)
                        xh_f32 = (xh_pre.reshape(M_tot, n_grp, self.gsize) @ H).reshape(M_tot, self.k_pad)
                    else:
                        xh_f32 = xh_pre
                    xh_cast = xh_f32.to(orig_dtype)
                    row_post_bad = (
                        (~torch.isfinite(xh_f32)).any(dim=-1)
                        | (xh_f32.abs().amax(dim=-1) >= min(1e6, _fmax_x * 0.5))
                        | (~torch.isfinite(xh_cast)).any(dim=-1)
                        | ((xh_f32 != 0.0) & (xh_cast.float() == 0.0)).any(dim=-1)
                    )
                    if _is_fp16:
                        row_post_bad = row_post_bad | ((xh_f32 != 0.0) & (xh_f32.abs() < _min_ok)).any(dim=-1)
                    row_ok = row_ok & (~row_post_bad)
                    cell_prod_bound = row_eff_max[:, None] * (_h_gain * _col_s_max[None, :] * 8.0 * float(self.k_pad))
                    cell_ok = row_ok[:, None] & col_ok[None, :] & (cell_prod_bound < 1e12)
                    if bool(cell_ok.any().item()):
                        x_tr_in = torch.where(row_ok[:, None], xh_cast, torch.zeros_like(xh_cast))
                        sc_tr_in = torch.where(col_ok[:, None], self.scales, torch.zeros_like(self.scales))
                        b_tr_in = torch.where(col_ok, self.bias, torch.zeros_like(self.bias)) if self.bias is not None else None
                        y_tr = fused_w4a16_linear(
                            x_tr_in, self.qweight, sc_tr_in, bias=b_tr_in, gsize=self.gsize, inv_awq=None
                        )
                        # R8-P1-02 & R8-P1-03: Detect per-(row, col) narrowing loss OR cancellation
                        # using pre-rotation input L1 and post-rotation narrowing error, then recompute
                        # ONLY affected (row, col) cells from pre-rotation `x` via exact Kulisch fallback!
                        q_lo_c = (self.qweight & 0x0F).to(torch.int8) - 8
                        q_hi_c = ((self.qweight >> 4) & 0x0F).to(torch.int8) - 8
                        q_i8_c = torch.stack((q_lo_c, q_hi_c), dim=-1).reshape(self.out_features, n_grp, self.gsize)
                        w_g_l1 = q_i8_c.abs().float().sum(dim=-1) * torch.where(col_ok[:, None], _sf, torch.zeros_like(_sf))
                        x_pre_l1 = xh_pre.abs().reshape(M_tot, n_grp, self.gsize).sum(dim=-1)
                        abs_bound = (x_pre_l1 @ w_g_l1.t()) * (1.0 / math.sqrt(float(self.gsize)) if self.use_hadamard else 1.0)
                        if _bf is not None:
                            b_c = torch.where(col_ok, _bf, torch.zeros_like(_bf))
                            abs_bound = abs_bound + b_c.abs().unsqueeze(0)
                        y_tr_f = y_tr.float()
                        err_max_g = (xh_f32 - xh_cast.float()).abs().reshape(M_tot, n_grp, self.gsize).amax(dim=-1)
                        narrow_err = err_max_g @ w_g_l1.t()
                        narrow_tol = 1e-4 if _is_fp16 else 1e-3
                        cell_cancel = (
                            (~torch.isfinite(y_tr_f))
                            | (~torch.isfinite(abs_bound))
                            | ((abs_bound > 0.0) & (y_tr_f.abs() < abs_bound * 1e-3))
                            | (narrow_err > torch.maximum(y_tr_f.abs() * narrow_tol, torch.full_like(y_tr_f, 0.0)))
                        )
                        need_fb = (~cell_ok) | cell_cancel
                        if bool(need_fb.any().item()):
                            bad_rows = need_fb.any(dim=1).nonzero(as_tuple=False).squeeze(-1)
                            bad_cols = need_fb.any(dim=0).nonzero(as_tuple=False).squeeze(-1)
                            x_bad = x.float().reshape(M_tot, self.in_features)[bad_rows]
                            if self.k_pad > self.in_features:
                                x_bad = F.pad(x_bad, (0, self.k_pad - self.in_features))
                            x_bad_blk = x_bad.reshape(int(bad_rows.numel()), n_grp, self.gsize)
                            inv_a = None
                            if self.inv_awq is not None:
                                inv_a = self.inv_awq.to(device=x_bad_blk.device, dtype=torch.float32)
                                if self.k_pad > self.in_features:
                                    inv_a = F.pad(inv_a, (0, self.k_pad - self.in_features), value=1.0)
                            H_fb = _get_cached_hadamard(self.gsize, x_bad_blk.device) if self.use_hadamard else None
                            b_sub = self.bias[bad_cols] if self.bias is not None else None
                            y_sub = self._safe_w4a16_linear_fp32(
                                x_bad_blk, q_i8_c[bad_cols], self.scales.float()[bad_cols],
                                bias=b_sub, inv_awq=inv_a, hadamard_H=H_fb,
                            ).to(orig_dtype)
                            sub_mask = need_fb[bad_rows][:, bad_cols]
                            y_patch = y_tr[bad_rows][:, bad_cols]
                            y_patch = torch.where(sub_mask, y_sub, y_patch)
                            y_tr[bad_rows.unsqueeze(1), bad_cols.unsqueeze(0)] = y_patch
                        return y_tr.reshape(*orig_prefix, self.out_features)

        xf = x.float()
        if self.k_pad > self.in_features:
            xf = F.pad(xf, (0, self.k_pad - self.in_features))
        x_blk = xf.reshape(*xf.shape[:-1], n_grp, self.gsize)
        inv_a = None
        if self.inv_awq is not None:
            inv_a = self.inv_awq.to(device=x_blk.device, dtype=torch.float32)
            if self.k_pad > self.in_features:
                inv_a = F.pad(inv_a, (0, self.k_pad - self.in_features), value=1.0)
        H = _get_cached_hadamard(self.gsize, x_blk.device) if self.use_hadamard else None
        q_lo = (self.qweight & 0x0F).to(torch.int8) - 8
        q_hi = ((self.qweight >> 4) & 0x0F).to(torch.int8) - 8
        q_i8 = torch.stack((q_lo, q_hi), dim=-1).reshape(self.out_features, n_grp, self.gsize)
        y = self._safe_w4a16_linear_fp32(
            x_blk, q_i8, self.scales.float(), bias=self.bias, inv_awq=inv_a, hadamard_H=H
        )
        return y.to(orig_dtype)


@torch.no_grad()
def _default_collect_awq_scales(
    model: nn.Module,
    tokenizer: Any,
    cal_rows: List[Any],
    device: torch.device,
    alpha: float = 0.5,
    max_seq_len: int = 256,
) -> Dict[str, torch.Tensor]:
    """
    Collect per-input-channel AWQ activation magnitude scales `s_j = mean(|x_j|)^alpha`
    across all backbone `nn.Linear` modules (excluding `lm_head`).
    Supports dicts (`prompt`/`question`/`text`), raw strings, or pre-tokenized `torch.Tensor` rows.
    """
    act_sum: Dict[str, torch.Tensor] = {}
    act_cnt: Dict[str, int] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ("lm_head" not in name.lower()):
            def _make_hook(n_: str):
                def _pre_hook(_m: nn.Module, inp: Tuple[Any, ...]) -> None:
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if x.shape[0] == 0:
                        return
                    s = x.abs().sum(dim=0).cpu()
                    act_sum[n_] = s if n_ not in act_sum else (act_sum[n_] + s)
                    act_cnt[n_] = act_cnt.get(n_, 0) + int(x.shape[0])
                return _pre_hook
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        for row in cal_rows or []:
            if isinstance(row, torch.Tensor):
                inp_ids = row.to(device)
                if inp_ids.ndim == 1:
                    inp_ids = inp_ids.unsqueeze(0)
                if inp_ids.shape[1] > max_seq_len:
                    inp_ids = inp_ids[:, :max_seq_len]
                model(inp_ids)
            else:
                if isinstance(row, dict):
                    txt = str(row.get("prompt") or row.get("question") or row.get("text") or "")
                else:
                    txt = str(row)
                if not txt or tokenizer is None:
                    continue
                enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_seq_len)
                inp_ids = enc["input_ids"].to(device)
                try:
                    model(input_ids=inp_ids, use_cache=False)
                except TypeError:
                    model(inp_ids)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    scales: Dict[str, torch.Tensor] = {}
    for name, s_tot in act_sum.items():
        cnt = max(1, act_cnt.get(name, 1))
        mean_abs = (s_tot / float(cnt)).clamp_min(1e-6)
        scales[name] = mean_abs.pow(float(alpha)).clamp(min=1e-4, max=1e4).contiguous()
    return scales


@torch.no_grad()
def _default_convert_to_final_v2(
    model: nn.Module,
    awq_scales: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    use_hadamard: bool = True,
    model_id: str = "",
    max_vram_overhead_pct: float = 5.0,
    group_size: int = 128,
    embed_group_size: int = 64,
) -> Dict[str, Any]:
    """
    Self-contained in-place converter turning any PyTorch/HuggingFace LLM into the
    UCMC-CleanEngine physical INT4/INT8 layout:
      - `nn.Embedding` (`embed_tokens`) -> `UCMCInt4Embedding` (physical uint8 INT4)
      - `lm_head` & Auto-MCKP boundary layers -> `UCMCFusedInt8Linear` (physical int8 S=2)
      - Backbone `nn.Linear` -> `UCMCFusedInt4Linear` (AWQ + Hadamard + physical uint8 INT4)
    """
    orig_bytes = sum(int(p.numel() * p.element_size()) for p in model.parameters())
    orig_bytes += sum(int(b.numel() * b.element_size()) for b in model.buffers())

    num_layers = 0
    cfg = getattr(model, "config", None)
    hf_cfg_dict: Optional[Dict[str, Any]] = None
    if cfg is not None:
        if hasattr(cfg, "to_dict"):
            try:
                hf_cfg_dict = cfg.to_dict()
            except Exception:
                hf_cfg_dict = None
        if getattr(cfg, "num_hidden_layers", None):
            num_layers = int(cfg.num_hidden_layers)
    for name, _ in model.named_modules(remove_duplicate=False):
        li = _infer_layer_idx(name)
        if li is not None and (li + 1) > num_layers:
            num_layers = li + 1

    skip_layers = resolve_ucmc_skip_layers(
        num_layers=num_layers,
        hf_config=hf_cfg_dict,
        max_vram_overhead_pct=max_vram_overhead_pct,
    )
    skip_set = set(skip_layers)

    counts = {"int4_fused": 0, "int8_s2": 0, "embed_int4": 0, "passthrough": 0}
    # R10-P1-04: Walk ALL attribute paths including shared module aliases (`remove_duplicate=False`)
    # so aliases like `m.b = m.a` BOTH point to the exact same converted module instance, and
    # distinct modules with tied `.weight` storages (e.g. tied embed_tokens + lm_head) share quantized buffers!
    targets = list(model.named_modules(remove_duplicate=False))
    has_separate_lm_head = any(
        isinstance(mod, nn.Linear) and is_ucmc_head_name(name)
        for name, mod in targets
        if name
    )
    if cfg is not None and hasattr(cfg, "tie_word_embeddings"):
        tie_word_embeddings = bool(getattr(cfg, "tie_word_embeddings"))
    else:
        tie_word_embeddings = (not has_separate_lm_head) and (num_layers > 0)

    converted_by_mod_key: Dict[Tuple[Any, ...], nn.Module] = {}
    shared_bufs_by_weight_key: Dict[Tuple[Any, ...], Tuple[torch.Tensor, ...]] = {}
    for name, mod in targets:
        if not name:
            continue
        if isinstance(mod, nn.Embedding):
            policy = classify_ucmc_weight_policy(
                f"{name}.weight",
                tuple(int(d) for d in mod.weight.shape),
                module_type="embedding",
                skip_set=skip_set,
                tie_word_embeddings=tie_word_embeddings,
                has_separate_lm_head=has_separate_lm_head,
                inferred_layers=num_layers,
            )
            mod_key = (id(mod), policy, int(embed_group_size))
            if mod_key in converted_by_mod_key:
                _replace_submodule(model, name, converted_by_mod_key[mod_key])
                counts["int8_s2" if policy == "int8_s2" else "embed_int4"] += 1
                continue
            w_sig = _tensor_storage_sig(mod.weight)
            if policy == "int8_s2":
                q_emb: nn.Module = UCMCInt8Embedding(mod.weight).to(device)
                w_key = (w_sig, "int8_s2") if w_sig is not None else None
                if w_key is not None and w_key in shared_bufs_by_weight_key:
                    qw_s, sc_s = shared_bufs_by_weight_key[w_key]
                    q_emb.register_buffer("qweight", qw_s)
                    q_emb.register_buffer("scales", sc_s)
                elif w_key is not None:
                    shared_bufs_by_weight_key[w_key] = (q_emb.qweight, q_emb.scales)
                counts["int8_s2"] += 1
            else:
                q_emb = UCMCInt4Embedding(mod.weight, group_size=embed_group_size).to(device)
                w_key = (w_sig, "embed_int4", int(embed_group_size)) if w_sig is not None else None
                if w_key is not None and w_key in shared_bufs_by_weight_key:
                    qw_s, sc_s = shared_bufs_by_weight_key[w_key]
                    q_emb.register_buffer("qweight", qw_s)
                    q_emb.register_buffer("scales", sc_s)
                elif w_key is not None:
                    shared_bufs_by_weight_key[w_key] = (q_emb.qweight, q_emb.scales)
                counts["embed_int4"] += 1
            converted_by_mod_key[mod_key] = q_emb
            _replace_submodule(model, name, q_emb)
        elif isinstance(mod, nn.Linear):
            policy = classify_ucmc_weight_policy(
                f"{name}.weight",
                tuple(int(d) for d in mod.weight.shape),
                module_type="linear",
                skip_set=skip_set,
                tie_word_embeddings=tie_word_embeddings,
                has_separate_lm_head=has_separate_lm_head,
                inferred_layers=num_layers,
            )
            w_sig = _tensor_storage_sig(mod.weight)
            if policy == "int8_s2":
                mod_key = (id(mod), "int8_s2")
                if mod_key in converted_by_mod_key:
                    _replace_submodule(model, name, converted_by_mod_key[mod_key])
                    counts["int8_s2"] += 1
                    continue
                q_lin: nn.Module = UCMCFusedInt8Linear(mod).to(device)
                w_key = (w_sig, "int8_s2") if w_sig is not None else None
                if w_key is not None and w_key in shared_bufs_by_weight_key:
                    qw_s, sc_s = shared_bufs_by_weight_key[w_key]
                    q_lin.register_buffer("qweight", qw_s)
                    q_lin.register_buffer("scales", sc_s)
                elif w_key is not None:
                    shared_bufs_by_weight_key[w_key] = (q_lin.qweight, q_lin.scales)
                converted_by_mod_key[mod_key] = q_lin
                counts["int8_s2"] += 1
                _replace_submodule(model, name, q_lin)
            elif policy == "int4_fused":
                s_awq = awq_scales.get(name, awq_scales.get(f"{name}.weight")) if awq_scales else None
                awq_sig: Any = None
                if s_awq is not None and int(s_awq.numel()) == int(mod.in_features):
                    awq_sig = tuple(s_awq.detach().float().cpu().reshape(-1).tolist())
                mod_key = (id(mod), "int4_fused", int(group_size), bool(use_hadamard), awq_sig)
                if mod_key in converted_by_mod_key:
                    _replace_submodule(model, name, converted_by_mod_key[mod_key])
                    counts["int4_fused"] += 1
                    continue
                q_lin = UCMCFusedInt4Linear(
                    mod,
                    awq_scale=s_awq,
                    group_size=group_size,
                    use_hadamard=use_hadamard,
                ).to(device)
                w_key = (w_sig, "int4_fused", int(group_size), bool(use_hadamard), awq_sig) if w_sig is not None else None
                if w_key is not None and w_key in shared_bufs_by_weight_key:
                    shared = shared_bufs_by_weight_key[w_key]
                    q_lin.register_buffer("qweight", shared[0])
                    q_lin.register_buffer("scales", shared[1])
                    if len(shared) > 2 and q_lin.inv_awq is not None:
                        q_lin.register_buffer("inv_awq", shared[2])
                elif w_key is not None:
                    shared_bufs_by_weight_key[w_key] = (
                        (q_lin.qweight, q_lin.scales, q_lin.inv_awq)
                        if q_lin.inv_awq is not None
                        else (q_lin.qweight, q_lin.scales)
                    )
                converted_by_mod_key[mod_key] = q_lin
                counts["int4_fused"] += 1
                _replace_submodule(model, name, q_lin)
            else:
                # R9-P1-05: Narrow non-head/non-boundary Linear (in_features < 2) stays passthrough,
                # matching convert_state_dict_to_ucmc() payload bytes and exact numerical behavior!
                if not torch.isfinite(mod.weight).all():
                    raise ValueError(f"_default_convert_to_final_v2 received non-finite tensor: {name}.weight")
                mod.to(device)
                counts["passthrough"] += 1

    packed_bytes = sum(int(p.numel() * p.element_size()) for p in model.parameters())
    packed_bytes += sum(int(b.numel() * b.element_size()) for b in model.buffers())
    return {
        "model_id": model_id,
        "orig_bytes": orig_bytes,
        "packed_bytes": packed_bytes,
        "orig_gb": round(orig_bytes / (1024 ** 3), 3),
        "packed_gb": round(packed_bytes / (1024 ** 3), 3),
        "disk_gb": None,
        "compress_x": round(orig_bytes / max(packed_bytes, 1), 2),
        "counts": counts,
        "auto_mckp_s2_layers": skip_layers,
    }


try:
    from ucmc_final_v2_exporter_and_eval import collect_awq_scales, convert_to_final_v2, make_hadamard
except ImportError:
    collect_awq_scales = _default_collect_awq_scales
    convert_to_final_v2 = _default_convert_to_final_v2
    make_hadamard = _default_make_hadamard


def pack_kv_int4(x: torch.Tensor, H: torch.Tensor, center: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packs [B, H_kv, N, D] KV states into physical uint8 Iso-AllINT4 (mean-centered + H_128) + fp32 per-token scale!"""
    orig = x.shape  # [B, H_kv, N, D]
    D = orig[-1]
    # R10-P1-08: Compute `delta = x - center` and Hadamard rotation in FP64 so a huge canceled
    # coordinate in `center` (e.g. c_0 = x_0 = 2^120) NEVER wipes out tiny residual coordinates
    # (e.g. 2^-100), and opposing extreme `x=2^127, c=-2^127` NEVER overflows intermediate FP32!
    xf = x.to(torch.float64)
    if not torch.isfinite(xf).all():
        raise ValueError("pack_kv_int4 received non-finite input tensor")
    Hf = H.to(device=xf.device, dtype=torch.float64)
    xf_2 = xf.reshape(-1, D)
    if center is not None:
        cf = center.to(device=xf.device, dtype=torch.float64)
        if not torch.isfinite(cf).all():
            raise ValueError("pack_kv_int4 received non-finite center tensor")
        cf_2 = cf.expand_as(xf).reshape(-1, D)
        delta = xf_2 - cf_2
    else:
        delta = xf_2
    rot = delta @ Hf
    # Keep per-token scale in float32 (never float16, since H_128 can amplify large finite
    # inputs by sqrt(128)/7 > 1.61x, exceeding fp16 max 65504 and causing 0*inf -> NaN).
    rot_amax = rot.abs().amax(dim=-1, keepdim=True)
    has_nz = rot_amax > 0.0
    sc_64 = torch.where(has_nz, rot_amax / 7.0, torch.ones_like(rot_amax))
    sc_fp32_2d = sc_64.to(torch.float32)
    if bool((has_nz & (~torch.isfinite(sc_fp32_2d))).any().item()):
        raise ValueError("pack_kv_int4 input magnitude exceeds finite FP32 Hadamard scale domain")
    underflow = has_nz & (sc_fp32_2d == 0.0)
    if bool(underflow.any().item()):
        can_rep = underflow & (rot_amax >= 0.5 * _FP32_MIN_SUBNORMAL)
        if bool((underflow & (~can_rep)).any().item()):
            raise ValueError("pack_kv_int4 non-zero KV vector underflows finite non-zero FP32 scale domain")
        sc_fp32_2d = torch.where(can_rep, torch.full_like(sc_fp32_2d, _FP32_MIN_SUBNORMAL), sc_fp32_2d)
    q = torch.clamp(torch.round(rot / sc_fp32_2d.to(torch.float64)), -8, 7).to(torch.int8)
    qu = (q + 8).to(torch.uint8)
    pk = (qu[:, 0::2] & 0x0F) | ((qu[:, 1::2] & 0x0F) << 4)
    sc_fp32 = sc_fp32_2d.to(torch.float32).reshape(*orig[:-1], 1)
    return pk.reshape(*orig[:-1], D // 2), sc_fp32


def unpack_kv_int4(pk: torch.Tensor, sc: torch.Tensor, H: torch.Tensor, out_dtype: torch.dtype, center: Optional[torch.Tensor] = None) -> torch.Tensor:
    orig = pk.shape  # [B, H_kv, N, D//2]
    D = orig[-1] * 2
    scf = sc.reshape(-1, 1).to(device=pk.device, dtype=torch.float64)
    if not torch.isfinite(scf).all():
        raise ValueError("unpack_kv_int4 received non-finite scale tensor")
    Hf = H.to(device=pk.device, dtype=torch.float64)
    q_lo = (pk & 0x0F).to(torch.int8) - 8
    q_hi = ((pk >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack((q_lo, q_hi), dim=-1).reshape(-1, D).to(torch.float64)
    # R10-P1-08: Perform inverse Hadamard of delta using delta's OWN scale in FP64 (ZERO
    # contamination from huge coordinates in `center`), THEN add `center` per-element in FP64!
    deq = (q * scf) @ Hf.t()
    if center is not None:
        cf = center.to(device=pk.device, dtype=torch.float64)
        if not torch.isfinite(cf).all():
            raise ValueError("unpack_kv_int4 received non-finite center tensor")
        cf_2 = cf.expand(*orig[:-1], D).reshape(-1, D)
        deq = deq + cf_2
    deq = deq.reshape(*orig[:-1], D)
    if out_dtype.is_floating_point:
        finfo = torch.finfo(out_dtype)
        deq = deq.clamp(min=float(finfo.min), max=float(finfo.max))
    out = deq.to(out_dtype)
    assert torch.isfinite(out).all(), f"unpack_kv_int4 produced non-finite output for dtype={out_dtype}"
    return out


_COLDCACHE_MASK_HOOK_INSTALLED = False


def _install_coldcache_mask_hook() -> None:
    """
    Install idempotent Transformers 5.x hooks for `UCMCSurpriseColdCache`:
      1. Masking hook (`_preprocess_mask_arguments`): maps 2D logical padding masks onto exact
         retained physical slots `[Sinks | Selected Cold | Recent Ctx | Current]`.
      2. Model forward transaction hook (`PreTrainedModel.__call__`, R9-P1-11): ensures any
         exception escaping a model forward pass (including inter-layer hooks between Layer 0
         and Layer L-1) immediately rolls back all partial ColdCache mutations atomically!
    Non-ColdCache callers pass straight through untouched.
    """
    global _COLDCACHE_MASK_HOOK_INSTALLED
    if _COLDCACHE_MASK_HOOK_INSTALLED:
        return
    try:
        from transformers import masking_utils as _mu
    except Exception:
        return
    orig_fn = getattr(_mu, "_preprocess_mask_arguments", None)
    if orig_fn is not None and not getattr(orig_fn, "_allint4_coldcache_wrapped", False):
        def _wrapped_preprocess_mask_arguments(
            config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states=None
        ):
            if not isinstance(cache, UCMCSurpriseColdCache):
                return orig_fn(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states)
            # R9-P1-11 defense-in-depth: if a prior non-wrapped step aborted mid-layers, reconcile before reading sizes!
            if (not cache._tx_active) and cache._step_snapshot is not None:
                cache._restore_step_snapshot()
                cache.clear_step_state()
            li = 0 if layer_idx is None else int(layer_idx)
            q_length = int(inputs_embeds.shape[1])
            batch_size = int(inputs_embeds.shape[0])
            device = inputs_embeds.device
            dtype = inputs_embeds.dtype
            seen = cache.get_seq_length(li)
            kv_length, _ = cache.get_mask_sizes(q_length, li)
            cache.clear_step_state()
            if attention_mask is None:
                return orig_fn(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states)
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4:
                if int(attention_mask.shape[-1]) != kv_length:
                    raise ValueError(
                        f"UCMCSurpriseColdCache received 4D attention_mask with key width {int(attention_mask.shape[-1])} "
                        f"(physical kv_length={kv_length}, logical seen+q={seen + q_length}); "
                        "pass a 2D logical padding mask or a physical-aligned 4D mask."
                    )
                # R5-P1-11: Extract exact key-validity from 4D causal+padding masks BEFORE cache mutation,
                # and fail closed on general non-key-uniform 4D masks that cannot cleanly isolate evicted keys!
                m4 = attention_mask.to(device=device)
                if m4.dtype == torch.bool:
                    is_open = m4
                elif m4.is_floating_point():
                    is_open = (m4 == 0.0)
                else:
                    raise ValueError(f"UCMCSurpriseColdCache unsupported 4D attention_mask dtype {m4.dtype}")
                k_log = cache.get_physical_logical_indices(li, q_length, batch_size=batch_size, device=device)
                q_log = torch.arange(seen, seen + q_length, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, q_length)
                causal_ref = (k_log[:, None, :] <= q_log[:, :, None]).unsqueeze(1)  # [B, 1, q_len, kv_len]
                if int(is_open.shape[0]) == 1 and batch_size > 1:
                    is_open_b = is_open.expand(batch_size, -1, -1, -1)
                elif int(is_open.shape[0]) == batch_size:
                    is_open_b = is_open
                else:
                    raise ValueError(f"UCMCSurpriseColdCache incompatible 4D mask batch dim {int(is_open.shape[0])} != {batch_size}")
                if int(is_open_b.shape[2]) == 1 and q_length > 1:
                    is_open_b = is_open_b.expand(-1, -1, q_length, -1)
                elif int(is_open_b.shape[2]) != q_length:
                    raise ValueError(f"UCMCSurpriseColdCache incompatible 4D mask query dim {int(is_open_b.shape[2])} != {q_length}")
                # A key k is valid iff visible to causal queries; check uniformity across all heads & causal queries
                has_causal_q = causal_ref.any(dim=2)  # [B, 1, kv_len]
                any_open_causal = (is_open_b & causal_ref).any(dim=(1, 2))  # [B, kv_len]
                all_open_causal = (is_open_b | (~causal_ref)).all(dim=(1, 2))  # [B, kv_len]
                non_uniform = (any_open_causal != all_open_causal) & has_causal_q[:, 0, :]
                if bool(non_uniform.any().item()):
                    # Check if disagreement is ONLY from a padded query row's self-diagonal keep-alive
                    # (where key k is masked for all strictly-later causal queries q > k)
                    strict_causal = (k_log[:, None, :] < q_log[:, :, None]).unsqueeze(1)
                    has_strict = strict_causal.any(dim=2)[:, 0, :]
                    strict_any = (is_open_b & strict_causal).any(dim=(1, 2))
                    strict_all = (is_open_b | (~strict_causal)).all(dim=(1, 2))
                    strict_disagree = (strict_any != strict_all) & has_strict
                    if bool(strict_disagree.any().item()):
                        raise ValueError(
                            "UCMCSurpriseColdCache received a non-key-uniform 4D attention_mask whose per-query/per-head "
                            "key visibility cannot be represented consistently across cold-archive eviction."
                        )
                    valid_k = torch.where(has_strict, strict_any, any_open_causal)
                else:
                    valid_k = any_open_causal
                if not bool(valid_k.all().item()):
                    # Record compact Python bool list (zero retained GPU/CPU tensor storage after final layer!)
                    cache._step_valid_k_by_logical = [
                        {int(k_log[b, j].item()): bool(valid_k[b, j].item()) for j in range(kv_length)}
                        for b in range(batch_size)
                    ]
                    cache._step_has_padding_mask = True
                return True, attention_mask, None, None, None, None, None
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                m2d = attention_mask.to(device=device, dtype=torch.bool)
                # R6-P1-10: Normalize shared [1, T] 2D mask to true `batch_size` BEFORE any cache lookup/mutation,
                # and explicitly reject incompatible batch dims (never degrade `_lookup_step_valid` to None!).
                if int(m2d.shape[0]) == 1 and batch_size > 1:
                    m2d = m2d.expand(batch_size, -1).contiguous()
                elif int(m2d.shape[0]) != batch_size:
                    raise ValueError(
                        f"UCMCSurpriseColdCache incompatible 2D attention_mask batch dim {int(m2d.shape[0])} != {batch_size}"
                    )
                if bool(m2d.all().item()):
                    return orig_fn(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states)
                if int(m2d.shape[1]) < seen + q_length:
                    raise ValueError(
                        f"UCMCSurpriseColdCache 2D attention_mask width {int(m2d.shape[1])} < logical length {seen + q_length}"
                    )
                attn_impl = getattr(config, "_attn_implementation", "sdpa")
                mask_4d = cache.build_physical_attention_mask(
                    m2d, q_len=q_length, layer_idx=li, dtype=dtype, as_bool=(attn_impl == "sdpa")
                )
                # R5-P1-10: NEVER retain quadratic `[B, 1, T, T]` mask_4d on cache! Store only lightweight Python bool mask
                # and clear immediately when the last layer completes update().
                cache._step_mask_2d_py = m2d.tolist()
                cache._step_has_padding_mask = True
                return True, mask_4d, None, None, None, None, None
            raise ValueError(
                f"UCMCSurpriseColdCache does not support attention_mask of type {type(attention_mask).__name__} "
                f"and ndim={getattr(attention_mask, 'ndim', None)}."
            )

        _wrapped_preprocess_mask_arguments._allint4_coldcache_wrapped = True
        _mu._preprocess_mask_arguments = _wrapped_preprocess_mask_arguments

    try:
        from transformers.modeling_utils import PreTrainedModel as _PTM
        orig_ptm_call = _PTM.__call__
        if not getattr(orig_ptm_call, "_allint4_coldcache_tx_wrapped", False):
            def _wrapped_ptm_call(self, *args, **kwargs):
                cache = kwargs.get("cache")
                if not isinstance(cache, UCMCSurpriseColdCache):
                    cache = kwargs.get("past_key_values")
                if not isinstance(cache, UCMCSurpriseColdCache):
                    for a in args:
                        if isinstance(a, UCMCSurpriseColdCache):
                            cache = a
                            break
                if not isinstance(cache, UCMCSurpriseColdCache):
                    return orig_ptm_call(self, *args, **kwargs)
                with cache.step_transaction():
                    return orig_ptm_call(self, *args, **kwargs)

            _wrapped_ptm_call._allint4_coldcache_tx_wrapped = True
            _PTM.__call__ = _wrapped_ptm_call
    except Exception:
        pass
    _COLDCACHE_MASK_HOOK_INSTALLED = True


class UCMCSurpriseColdCache(Cache):
    """
    Drop-in replacement for HuggingFace's growing DynamicCache:
    Enforces STRICT O(1) constant memory per layer:
      - `n_sink = 4` anchor tokens (attention sinks)
      - `W_ctx = 256` active short-term sliding context window
      - `M_cold = 256` physically packed `uint8` Iso-AllINT4 Cold Archive slots (evicted by Surprise Gate!)
    Total active + archived slots per layer NEVER exceeds `4 + 256 + 256 = 516` tokens even at 128K+ context!
    """
    def __init__(self, num_layers: int, head_dim: int, device: torch.device, n_sink: int = 4, W_ctx: int = 256, M_cold: int = 256):
        try:
            super().__init__(layers=[])
        except TypeError:
            super().__init__()
        _install_coldcache_mask_hook()
        self.num_layers = num_layers
        self.head_dim = head_dim
        self.n_sink = n_sink
        self.W_ctx = W_ctx
        self.M_cold = M_cold
        self.H = make_hadamard(head_dim, device)
        self._seen_tokens = 0
        self._seen_tokens_per_layer: List[int] = [0] * num_layers
        # Per-layer storage
        self.sink_k: List[Optional[torch.Tensor]] = [None] * num_layers
        self.sink_v: List[Optional[torch.Tensor]] = [None] * num_layers
        self.ctx_k: List[Optional[torch.Tensor]] = [None] * num_layers
        self.ctx_v: List[Optional[torch.Tensor]] = [None] * num_layers
        # Physical uint8 Iso-AllINT4 Cold Archive per layer!
        self.cold_k_pk: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cold_k_sc: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cold_v_pk: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cold_v_sc: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cold_score: List[Optional[torch.Tensor]] = [None] * num_layers  # [B, N_cold] surprise score
        self.bg_mean: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cold_k_center: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cold_v_center: List[Optional[torch.Tensor]] = [None] * num_layers
        # R4-P1-10: Logical token indices retained in physical slots `[Sinks | Cold | Ctx]`
        # Stored as compact Python lists so GPU/CPU resident tensor accounting (`aux_state_bytes` /
        # `total_cache_bytes`) remains 100% unchanged (48,910,336 B on Qwen3-8B).
        self.sink_idx: List[Optional[List[List[int]]]] = [None] * num_layers
        self.cold_idx: List[Optional[List[List[int]]]] = [None] * num_layers
        self.ctx_idx: List[Optional[List[List[int]]]] = [None] * num_layers
        # R5-P1-10 & R5-P1-11: Transient per-step padding state (pure Python, zero retained tensors, cleared on last layer!)
        self._step_mask_2d_py: Optional[List[List[bool]]] = None
        self._step_valid_k_by_logical: Optional[List[Dict[int, bool]]] = None
        self._step_has_padding_mask: bool = False
        self._layer0_step_valid_py: Optional[List[List[bool]]] = None
        self._step_snapshot: Optional[Dict[int, Tuple[Any, ...]]] = None
        self._step_seen_tokens_prev: int = 0
        self._tx_active: bool = False

    def _snapshot_layer(self, li: int) -> Tuple[Any, ...]:
        return (
            self._seen_tokens_per_layer[li],
            self.sink_k[li],
            self.sink_v[li],
            [list(r) for r in self.sink_idx[li]] if self.sink_idx[li] is not None else None,
            self.ctx_k[li],
            self.ctx_v[li],
            [list(r) for r in self.ctx_idx[li]] if self.ctx_idx[li] is not None else None,
            self.bg_mean[li],
            self.cold_k_center[li],
            self.cold_v_center[li],
            self.cold_k_pk[li],
            self.cold_k_sc[li],
            self.cold_v_pk[li],
            self.cold_v_sc[li],
            self.cold_score[li],
            [list(r) for r in self.cold_idx[li]] if self.cold_idx[li] is not None else None,
        )

    def _restore_step_snapshot(self) -> None:
        if self._step_snapshot is None:
            return
        self._seen_tokens = self._step_seen_tokens_prev
        for li, snap in self._step_snapshot.items():
            (
                self._seen_tokens_per_layer[li],
                self.sink_k[li],
                self.sink_v[li],
                self.sink_idx[li],
                self.ctx_k[li],
                self.ctx_v[li],
                self.ctx_idx[li],
                self.bg_mean[li],
                self.cold_k_center[li],
                self.cold_v_center[li],
                self.cold_k_pk[li],
                self.cold_k_sc[li],
                self.cold_v_pk[li],
                self.cold_v_sc[li],
                self.cold_score[li],
                self.cold_idx[li],
            ) = snap
        self._step_snapshot = None

    def _begin_step_transaction(self) -> None:
        if self._step_snapshot is not None:
            self._restore_step_snapshot()
            self.clear_step_state()
        self._step_seen_tokens_prev = self._seen_tokens
        self._step_snapshot = {}
        self._tx_active = True

    def _commit_step_transaction(self) -> None:
        self._tx_active = False
        self._step_snapshot = None
        self.clear_step_state()

    def _rollback_step_transaction(self) -> None:
        self._tx_active = False
        self._restore_step_snapshot()
        self.clear_step_state()

    @contextlib.contextmanager
    def step_transaction(self):
        """Atomic multi-layer forward transaction guard (R9-P1-11); re-entrant across outer/inner HF models."""
        owns_tx = not self._tx_active
        if owns_tx:
            self._begin_step_transaction()
        try:
            yield self
        except BaseException:
            if owns_tx:
                self._rollback_step_transaction()
            raise
        if owns_tx:
            self._commit_step_transaction()

    def reset(self) -> None:
        """Reset ALL persistent physical KV, cold-archive, and index state (R8-P1-12)."""
        self._seen_tokens = 0
        self._seen_tokens_per_layer = [0] * self.num_layers
        self.sink_k = [None] * self.num_layers
        self.sink_v = [None] * self.num_layers
        self.ctx_k = [None] * self.num_layers
        self.ctx_v = [None] * self.num_layers
        self.cold_k_pk = [None] * self.num_layers
        self.cold_k_sc = [None] * self.num_layers
        self.cold_v_pk = [None] * self.num_layers
        self.cold_v_sc = [None] * self.num_layers
        self.cold_score = [None] * self.num_layers
        self.bg_mean = [None] * self.num_layers
        self.cold_k_center = [None] * self.num_layers
        self.cold_v_center = [None] * self.num_layers
        self.sink_idx = [None] * self.num_layers
        self.cold_idx = [None] * self.num_layers
        self.ctx_idx = [None] * self.num_layers
        self._step_snapshot = None
        self._step_seen_tokens_prev = 0
        self._tx_active = False
        self.clear_step_state()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorder ALL per-layer physical sink/ctx/cold tensors and logical indices by `beam_idx` (R8-P1-12)."""
        if not isinstance(beam_idx, torch.Tensor):
            beam_idx = torch.as_tensor(beam_idx, dtype=torch.long)
        if beam_idx.ndim != 1 or beam_idx.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
            raise ValueError(f"reorder_cache expects 1D integer index tensor, got shape={tuple(beam_idx.shape)} dtype={beam_idx.dtype}")
        idx_long = beam_idx.to(dtype=torch.long)
        idx_py = idx_long.detach().cpu().tolist()
        tensor_attrs = (
            self.sink_k, self.sink_v, self.ctx_k, self.ctx_v,
            self.cold_k_pk, self.cold_k_sc, self.cold_v_pk, self.cold_v_sc,
            self.cold_score, self.bg_mean, self.cold_k_center, self.cold_v_center,
        )
        list_attrs = (self.sink_idx, self.cold_idx, self.ctx_idx)
        for li in range(self.num_layers):
            cur_b = None
            for arr in tensor_attrs:
                if arr[li] is not None:
                    cur_b = int(arr[li].shape[0])
                    break
            if cur_b is not None:
                for v in idx_py:
                    if v < 0 or v >= cur_b:
                        raise IndexError(f"reorder_cache index {v} out of bounds for batch_size={cur_b}")
            for arr in tensor_attrs:
                t = arr[li]
                if t is not None:
                    arr[li] = t.index_select(0, idx_long.to(t.device)).contiguous()
            for larr in list_attrs:
                lst = larr[li]
                if lst is not None:
                    larr[li] = [list(lst[v]) for v in idx_py]
        self._step_snapshot = None
        self.clear_step_state()

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)

    def batch_repeat_interleave(self, repeats: int) -> None:
        rep = int(repeats)
        if rep <= 0:
            raise ValueError(f"batch_repeat_interleave requires repeats >= 1, got {repeats}")
        cur_b = None
        for li in range(self.num_layers):
            for arr in (self.sink_k, self.ctx_k, self.cold_k_pk):
                if arr[li] is not None:
                    cur_b = int(arr[li].shape[0])
                    break
            if cur_b is not None:
                break
        if cur_b is None:
            return
        idx = torch.arange(cur_b, dtype=torch.long).repeat_interleave(rep)
        self.reorder_cache(idx)

    def crop(self, max_length: int) -> None:
        raise NotImplementedError("UCMCSurpriseColdCache does not support crop() on evicted O(1) cold-archive state")

    def batch_split(self, full_batch_size: int, split_size: int, num_splits: int = 0):
        raise NotImplementedError("UCMCSurpriseColdCache does not support batch_split()")

    @classmethod
    def from_batch_splits(cls, splits, num_hidden_layers: int = 0):
        raise NotImplementedError("UCMCSurpriseColdCache does not support from_batch_splits()")

    def offload(self) -> None:
        raise NotImplementedError("UCMCSurpriseColdCache does not support offload()")

    def prefetch(self, layer_idx: int, only_non_sliding: bool = True) -> None:
        raise NotImplementedError("UCMCSurpriseColdCache does not support prefetch()")

    def clear_step_state(self) -> None:
        """Release all transient per-step mask metadata immediately."""
        self._step_mask_2d_py = None
        self._step_valid_k_by_logical = None
        self._step_has_padding_mask = False
        self._layer0_step_valid_py = None

    def _lookup_step_valid(self, indices: torch.Tensor) -> Optional[torch.Tensor]:
        """Look up per-token boolean validity `[B, L]` for logical `indices` from current step's 2D or 4D padding mask."""
        B, L = int(indices.shape[0]), int(indices.shape[1])
        if self._step_mask_2d_py is not None:
            m_b = len(self._step_mask_2d_py)
            if m_b != B and m_b != 1:
                self.clear_step_state()
                raise ValueError(
                    f"UCMCSurpriseColdCache 2D padding mask batch mismatch: mask has {m_b} rows, cache expects {B}"
                )
            idx_py = indices.tolist()
            out = [
                [
                    bool(self._step_mask_2d_py[0 if m_b == 1 else b][idx_py[b][j]])
                    if idx_py[b][j] < len(self._step_mask_2d_py[0 if m_b == 1 else b])
                    else True
                    for j in range(L)
                ]
                for b in range(B)
            ]
            return torch.tensor(out, dtype=torch.bool, device=indices.device)
        if self._step_valid_k_by_logical is not None:
            m_b = len(self._step_valid_k_by_logical)
            if m_b != B and m_b != 1:
                self.clear_step_state()
                raise ValueError(
                    f"UCMCSurpriseColdCache 4D padding mask batch mismatch: mask has {m_b} rows, cache expects {B}"
                )
            idx_py = indices.tolist()
            out = [
                [bool(self._step_valid_k_by_logical[0 if m_b == 1 else b].get(idx_py[b][j], True)) for j in range(L)]
                for b in range(B)
            ]
            return torch.tensor(out, dtype=torch.bool, device=indices.device)
        if self._step_has_padding_mask:
            self.clear_step_state()
            raise ValueError("UCMCSurpriseColdCache active padding step is missing normalized per-token validity state")
        return None

    def get_physical_logical_indices(
        self, layer_idx: int, q_len: int, batch_size: int = 1, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Return exact logical token indices `[B, stored + q_len]` for physical slots `[Sinks | Cold | Ctx | Current]`."""
        li = int(layer_idx)
        dev = device if device is not None else self.H.device
        seen = int(self._seen_tokens_per_layer[li])
        parts: List[torch.Tensor] = []
        if self.sink_idx[li] is not None:
            parts.append(torch.tensor(self.sink_idx[li], device=dev, dtype=torch.long))
        if self.cold_idx[li] is not None:
            parts.append(torch.tensor(self.cold_idx[li], device=dev, dtype=torch.long))
        if self.ctx_idx[li] is not None and len(self.ctx_idx[li]) > 0 and len(self.ctx_idx[li][0]) > 0:
            parts.append(torch.tensor(self.ctx_idx[li], device=dev, dtype=torch.long))
        cur = torch.arange(seen, seen + int(q_len), device=dev, dtype=torch.long).unsqueeze(0).expand(batch_size, int(q_len))
        parts.append(cur)
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    def build_physical_attention_mask(
        self,
        attention_mask_2d: torch.Tensor,
        q_len: int,
        layer_idx: int = 0,
        dtype: torch.dtype = torch.float32,
        as_bool: bool = True,
    ) -> torch.Tensor:
        """
        Gather a 2D logical padding mask `[B, S_logical]` onto exact physical slots
        `[Sinks | Selected Cold | Recent Ctx | Current]` and intersect with causal ordering.
        """
        m2d = attention_mask_2d.bool()
        dev = m2d.device
        li = int(layer_idx)
        stored_b = None
        for src in (self.sink_idx[li], self.cold_idx[li], self.ctx_idx[li]):
            if src is not None and len(src) > 0:
                stored_b = len(src)
                break
        if stored_b is not None and int(m2d.shape[0]) == 1 and stored_b > 1:
            m2d = m2d.expand(stored_b, -1).contiguous()
        elif stored_b is not None and int(m2d.shape[0]) != stored_b:
            raise ValueError(
                f"UCMCSurpriseColdCache build_physical_attention_mask batch mismatch: {int(m2d.shape[0])} != {stored_b}"
            )
        B = int(m2d.shape[0])
        seen = int(self._seen_tokens_per_layer[li])
        k_logical = self.get_physical_logical_indices(li, q_len, batch_size=B, device=dev)
        q_logical = torch.arange(seen, seen + int(q_len), device=dev, dtype=torch.long).unsqueeze(0).expand(B, int(q_len))
        valid_k = m2d.gather(1, k_logical)  # [B, kv_len]
        causal = k_logical[:, None, :] <= q_logical[:, :, None]  # [B, q_len, kv_len]
        mask_bool = causal & valid_k[:, None, :]
        # Guard fully-masked padded query rows against softmax(-inf) NaN without unmasking padded keys for valid queries:
        # unmask ONLY the self-position `k == q` on rows that would otherwise be all-False!
        empty_row = ~mask_bool.any(dim=-1, keepdim=True)
        if bool(empty_row.any().item()):
            self_diag = k_logical[:, None, :] == q_logical[:, :, None]
            mask_bool = torch.where(empty_row, self_diag, mask_bool)
        mask_4d = mask_bool.unsqueeze(1)
        if as_bool:
            return mask_4d
        neg_inf = torch.finfo(dtype).min
        return torch.where(mask_4d, torch.zeros((), device=dev, dtype=dtype), torch.full((), neg_inf, device=dev, dtype=dtype))

    def __len__(self) -> int:
        return self.num_layers

    # R9-P1-12: Full truthful HuggingFace Transformers 5.x Cache capability & state ABI!
    @property
    def batch_size(self) -> int:
        """Return active batch size across populated layers, or -1 if uninitialized."""
        values: List[int] = []
        for li in range(self.num_layers):
            for arr in (self.sink_k, self.ctx_k, self.cold_k_pk):
                t = arr[li]
                if t is not None:
                    values.append(int(t.shape[0]))
                    break
        if not values:
            return -1
        if len(set(values)) > 1:
            raise ValueError(f"The batch size is not consistent across layers: {values}")
        return values[0]

    @property
    def is_initialized(self) -> bool:
        """Return True iff the cache holds populated layer state."""
        return self.batch_size >= 0

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_croppable(self) -> bool:
        # Truthfully reflects that crop() raises NotImplementedError on evicted O(1) cold-archive state!
        return False

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * self.num_layers

    @property
    def is_linear(self) -> List[bool]:
        return [False] * self.num_layers

    @property
    def is_dummy(self) -> List[bool]:
        return [False] * self.num_layers

    @property
    def max_batch_size(self) -> Optional[int]:
        return None

    @property
    def max_cache_len(self) -> Optional[int]:
        return None

    def get_max_length(self, layer_idx: Optional[int] = None) -> int:
        return -1

    def get_max_cache_shape(self, layer_idx: Optional[int] = 0) -> int:
        return -1

    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    def get_recurrent_states_to_keep(self, layer_idx: Optional[int] = None) -> int:
        return 0

    def _stored_len(self, layer_idx: int = 0) -> int:
        n = 0
        if self.sink_k[layer_idx] is not None:
            n += self.sink_k[layer_idx].shape[2]
        if self.cold_k_pk[layer_idx] is not None:
            n += self.cold_k_pk[layer_idx].shape[2]
        if self.ctx_k[layer_idx] is not None:
            n += self.ctx_k[layer_idx].shape[2]
        return n

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        # F-P1-12: Return logical seen token count (so HuggingFace default RoPE position_ids
        # continue monotonically as 64, 65, ... after surprise eviction instead of repeating 52, 52!),
        # while get_mask_sizes() reports exact physical KV length + logical kv_offset.
        idx = 0 if layer_idx is None else int(layer_idx)
        return int(self._seen_tokens_per_layer[idx])

    def get_mask_sizes(self, cache_position: Any, layer_idx: int) -> Tuple[int, int]:
        q_len = cache_position.shape[0] if hasattr(cache_position, "shape") else int(cache_position)
        stored = self._stored_len(layer_idx)
        seen = int(self._seen_tokens_per_layer[layer_idx])
        kv_offset = max(0, seen - stored)
        return stored + q_len, kv_offset

    def get_usable_length(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int:
        return self.get_seq_length(layer_idx)

    def _dedup_storage_bytes(self, tensors: List[Optional[torch.Tensor]]) -> int:
        seen = set()
        tot = 0
        for t in tensors:
            if t is None:
                continue
            st = t.untyped_storage()
            key = (st.device, st.data_ptr())
            if key not in seen:
                seen.add(key)
                tot += int(st.nbytes())
        return int(tot)

    def kv_payload_bytes(self) -> int:
        """
        Physical bytes of KV cache tensors (`sink`, `ctx`, packed `cold` uint8 nibbles, and FP32 `cold` scales).
        For Qwen3-8B (36 layers, 8 KV heads, D=128, B=1, n_sink=4, W_ctx=256, M_cold=256):
            36 * 1,343,488 B = 48,365,568 B = exact 46.125 MiB
        (Archived `ucmc_clean_engine_qwen3_8b.json` used an earlier FP16/BF16-scale format = 45.84 MiB.)
        """
        ts: List[Optional[torch.Tensor]] = []
        for i in range(self.num_layers):
            ts.extend((self.sink_k[i], self.sink_v[i], self.ctx_k[i], self.ctx_v[i],
                       self.cold_k_pk[i], self.cold_k_sc[i], self.cold_v_pk[i], self.cold_v_sc[i]))
        return self._dedup_storage_bytes(ts)

    def aux_state_bytes(self) -> int:
        """
        Deduplicated physical bytes of persistent auxiliary cache state:
        per-layer (`cold_score`, `bg_mean`, `cold_k_center`, `cold_v_center`) + shared Hadamard `H`.
        """
        ts: List[Optional[torch.Tensor]] = [self.H]
        for i in range(self.num_layers):
            ts.extend((self.cold_score[i], self.bg_mean[i], self.cold_k_center[i], self.cold_v_center[i]))
        return self._dedup_storage_bytes(ts)

    def total_cache_bytes(self) -> int:
        """Total deduplicated physical resident cache bytes across KV payload and auxiliary state."""
        ts: List[Optional[torch.Tensor]] = [self.H]
        for i in range(self.num_layers):
            ts.extend((self.sink_k[i], self.sink_v[i], self.ctx_k[i], self.ctx_v[i],
                       self.cold_k_pk[i], self.cold_k_sc[i], self.cold_v_pk[i], self.cold_v_sc[i],
                       self.cold_score[i], self.bg_mean[i], self.cold_k_center[i], self.cold_v_center[i]))
        return self._dedup_storage_bytes(ts)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # R8-P1-11 & R9-P1-11: Begin/track multi-layer step transaction so a failure on ANY layer
        # (including inter-layer exceptions outside cache.update!) rolls back all previously-committed
        # layers in this forward pass (zero half-committed state!).
        if self._tx_active:
            if self._step_snapshot is None:
                self._step_seen_tokens_prev = self._seen_tokens
                self._step_snapshot = {}
            if layer_idx not in self._step_snapshot:
                self._step_snapshot[layer_idx] = self._snapshot_layer(layer_idx)
        elif layer_idx == 0:
            # Defense-in-depth for unwrapped non-HF callers: if a prior step started on layer 0
            # and never completed layer num_layers-1, automatically roll it back before retrying!
            if self._step_snapshot is not None:
                self._restore_step_snapshot()
                self.clear_step_state()
            self._step_seen_tokens_prev = self._seen_tokens
            self._step_snapshot = {0: self._snapshot_layer(0)}
        elif self._step_snapshot is not None and layer_idx not in self._step_snapshot:
            self._step_snapshot[layer_idx] = self._snapshot_layer(layer_idx)
        try:
            return self._update_inner(key_states, value_states, layer_idx, cache_kwargs=cache_kwargs, **kwargs)
        except Exception:
            self._restore_step_snapshot()
            self.clear_step_state()
            raise

    @staticmethod
    def _safe_mean_dim2(t: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Exact constant-preserving & cancellation-safe mean along dim=2 (R8-P1-11, R9-P1-09, R10-P1-07):
          - Bit-exact constant preservation (including 10x ±FLT_MAX, subnormals 2^-120..2^-149, 0.0)
          - FP64 summation with exact Shewchuk `math.fsum` fallback on catastrophic cancellation
            (permutation-invariant even on `[2^100, 1, -2^100]` vs `[2^100, -2^100, 1]`).
        """
        tf = t.float()
        B, H_kv, N, D = tf.shape
        if N == 0:
            return torch.zeros((B, H_kv, 1, D), dtype=torch.float32, device=tf.device)
        t64 = tf.to(torch.float64)
        if valid_mask is not None:
            vm4 = valid_mask[:, None, :, None]
            has_any_valid = vm4.any(dim=2, keepdim=True)
            first_idx = vm4.to(torch.int64).argmax(dim=2, keepdim=True)
            first = tf.gather(2, first_idx.expand(B, H_kv, 1, D))
            first = torch.where(has_any_valid, first, torch.zeros_like(first))
            is_const = has_any_valid & ((~vm4) | (tf == first)).all(dim=2, keepdim=True)
            t64_m = torch.where(vm4, t64, torch.zeros_like(t64))
            v_cnt64 = vm4.to(torch.float64).sum(dim=2, keepdim=True)
        else:
            has_any_valid = None
            first = tf[:, :, :1, :]
            is_const = (tf == first).all(dim=2, keepdim=True)
            t64_m = t64
            v_cnt64 = torch.full((1, 1, 1, 1), float(N), dtype=torch.float64, device=tf.device)

        sum64 = t64_m.sum(dim=2, keepdim=True)
        l1_64 = t64_m.abs().sum(dim=2, keepdim=True)
        need_exact = (~is_const) & (l1_64 > 0.0) & (sum64.abs() < l1_64 * (2.0 ** -20))
        if has_any_valid is not None:
            need_exact = need_exact & has_any_valid
        if bool(need_exact.any().item()):
            coords = need_exact.squeeze(2).nonzero(as_tuple=False).cpu().tolist()
            t64_cpu = t64_m.detach().cpu()
            exact_vals = [math.fsum(t64_cpu[b_i, h_i, :, d_i].tolist()) for b_i, h_i, d_i in coords]
            idx_t = torch.tensor(coords, device=sum64.device, dtype=torch.long)
            sum64 = sum64.clone()
            sum64[idx_t[:, 0], idx_t[:, 1], 0, idx_t[:, 2]] = torch.tensor(
                exact_vals, device=sum64.device, dtype=torch.float64
            )
        mean64 = torch.where(v_cnt64 > 0.0, sum64 / v_cnt64.clamp(min=1.0), torch.zeros_like(sum64))
        f32_max = float(torch.finfo(torch.float32).max)
        mean32 = mean64.clamp(min=-f32_max, max=f32_max).to(torch.float32)
        out = torch.where(is_const, first, mean32)
        if has_any_valid is not None:
            out = torch.where(has_any_valid, out, torch.zeros_like(out))
        return out

    def _update_inner(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # key_states / value_states: [B, H_kv, S_new, D]
        if key_states.ndim != 4 or value_states.ndim != 4 or tuple(key_states.shape) != tuple(value_states.shape):
            raise ValueError(
                f"UCMCSurpriseColdCache.update expects matching 4D K/V, got {tuple(key_states.shape)} vs {tuple(value_states.shape)}"
            )
        if (not torch.isfinite(key_states).all()) or (not torch.isfinite(value_states).all()):
            raise ValueError("UCMCSurpriseColdCache.update received non-finite key_states or value_states")
        B, H_kv, S_new, D = key_states.shape
        prev_seen = int(self._seen_tokens_per_layer[layer_idx])
        cur_idx = torch.arange(prev_seen, prev_seen + S_new, device=key_states.device, dtype=torch.long).unsqueeze(0).expand(B, S_new)
        # Verify per-layer physical key-validity matches layer 0 when a padding mask is active
        if self._step_has_padding_mask:
            k_log_cur = self.get_physical_logical_indices(layer_idx, S_new, batch_size=B, device=key_states.device)
            v_cur = self._lookup_step_valid(k_log_cur)
            if v_cur is not None:
                v_cur_py = v_cur.tolist()
                if layer_idx == 0:
                    self._layer0_step_valid_py = v_cur_py
                elif self._layer0_step_valid_py is not None and len(v_cur_py) == len(self._layer0_step_valid_py):
                    if v_cur_py != self._layer0_step_valid_py:
                        self.clear_step_state()
                        raise ValueError(
                            f"UCMCSurpriseColdCache layer {layer_idx} retained a padded cold token at a different "
                            "physical slot than layer 0; per-layer non-uniform batch padding is not supported by "
                            "Transformers' shared model-level mask ABI."
                        )

        # 1. Assemble unified causal attention view for THIS step (pure read; zero state mutation yet!):
        #    [Sinks (<=4)] U [Unpacked INT4 Cold (<=256)] U [Active Ctx (<=256)] U [Current Chunk (S_new)]
        #    Exact length == _stored_len(layer_idx) + S_new (100% aligned with get_mask_sizes!).
        ks, vs = [], []
        if self.sink_k[layer_idx] is not None:
            ks.append(self.sink_k[layer_idx])
            vs.append(self.sink_v[layer_idx])
        if self.cold_k_pk[layer_idx] is not None:
            ks.append(unpack_kv_int4(self.cold_k_pk[layer_idx], self.cold_k_sc[layer_idx], self.H, key_states.dtype, self.cold_k_center[layer_idx]))
            vs.append(unpack_kv_int4(self.cold_v_pk[layer_idx], self.cold_v_sc[layer_idx], self.H, value_states.dtype, self.cold_v_center[layer_idx]))
        if self.ctx_k[layer_idx] is not None and self.ctx_k[layer_idx].shape[2] > 0:
            ks.append(self.ctx_k[layer_idx])
            vs.append(self.ctx_v[layer_idx])
        ks.append(key_states)
        vs.append(value_states)
        out_k = torch.cat(ks, dim=2)
        out_v = torch.cat(vs, dim=2)

        # 2. Compute next O(1) persistent state into LOCAL variables first for 100% atomic commit (R7-P1-10)!
        if self.ctx_k[layer_idx] is None:
            all_k, all_v = key_states, value_states
            all_idx = cur_idx
        else:
            all_k = torch.cat([self.ctx_k[layer_idx], key_states], dim=2)
            all_v = torch.cat([self.ctx_v[layer_idx], value_states], dim=2)
            prev_ctx_idx = torch.tensor(self.ctx_idx[layer_idx], device=cur_idx.device, dtype=torch.long)
            all_idx = torch.cat([prev_ctx_idx, cur_idx], dim=1)

        new_sink_k, new_sink_v, new_sink_idx = self.sink_k[layer_idx], self.sink_v[layer_idx], self.sink_idx[layer_idx]
        if new_sink_k is None and all_k.shape[2] >= self.n_sink:
            new_sink_k = all_k[:, :, : self.n_sink, :].clone(memory_format=torch.contiguous_format)
            new_sink_v = all_v[:, :, : self.n_sink, :].clone(memory_format=torch.contiguous_format)
            new_sink_idx = all_idx[:, : self.n_sink].tolist()
            all_k = all_k[:, :, self.n_sink :, :]
            all_v = all_v[:, :, self.n_sink :, :]
            all_idx = all_idx[:, self.n_sink :]

        new_bg_mean = self.bg_mean[layer_idx]
        new_k_ctr = self.cold_k_center[layer_idx]
        new_v_ctr = self.cold_v_center[layer_idx]
        new_cold_k_pk, new_cold_k_sc = self.cold_k_pk[layer_idx], self.cold_k_sc[layer_idx]
        new_cold_v_pk, new_cold_v_sc = self.cold_v_pk[layer_idx], self.cold_v_sc[layer_idx]
        new_cold_score, new_cold_idx = self.cold_score[layer_idx], self.cold_idx[layer_idx]

        # 3. Surprise-Gated Eviction into Physical Iso-AllINT4 Cold Archive when exceeding W_ctx!
        if all_k.shape[2] > self.W_ctx:
            ev_n = all_k.shape[2] - self.W_ctx
            ev_k = all_k[:, :, :ev_n, :]
            ev_v = all_v[:, :, :ev_n, :]
            ev_idx = all_idx[:, :ev_n]
            new_ctx_k = all_k[:, :, ev_n:, :].clone(memory_format=torch.contiguous_format)
            new_ctx_v = all_v[:, :, ev_n:, :].clone(memory_format=torch.contiguous_format)
            new_ctx_idx = all_idx[:, ev_n:].tolist()

            ev_kf = ev_k.float()
            ev_vf = ev_v.float()
            # R8-P1-11: Scale-normalized per-sample independent masked/unmasked mean (overflow-free
            # even on 10+ identical finfo(fp32).max tokens!) + overflow-free EMA update.
            ev_valid: Optional[torch.Tensor] = self._lookup_step_valid(ev_idx)
            cur_mean = self._safe_mean_dim2(ev_kf, ev_valid)
            cur_v_mean = self._safe_mean_dim2(ev_vf, ev_valid)
            if new_bg_mean is None:
                new_bg_mean = cur_mean
            else:
                # R10-P1-07: Constant-preserving FP64 EMA update (bit-exact on ±FLT_MAX/subnormals,
                # overflow/underflow-free on all finite FP32 trajectories).
                f32_max_ema = float(torch.finfo(torch.float32).max)
                ema_64 = (0.9 * new_bg_mean.to(torch.float64) + 0.1 * cur_mean.to(torch.float64)).clamp(
                    min=-f32_max_ema, max=f32_max_ema
                )
                new_bg_mean = torch.where(new_bg_mean == cur_mean, cur_mean, ema_64.to(torch.float32))
            if new_k_ctr is None:
                new_k_ctr = cur_mean.to(torch.float32).detach().clone()
                new_v_ctr = cur_v_mean.to(torch.float32).detach().clone()
            f32_max = torch.finfo(torch.float32).max
            bg_k = new_bg_mean
            ev_kf_stat = torch.where(ev_valid[:, None, :, None], ev_kf, bg_k) if ev_valid is not None else ev_kf
            k_scale = torch.maximum(
                ev_kf_stat.abs().amax(dim=(-2, -1), keepdim=True),
                bg_k.abs().amax(dim=(-2, -1), keepdim=True),
            )
            k_nz = k_scale > 0.0
            _, k_exp = torch.frexp(k_scale)
            k_shift = torch.where(k_nz, k_exp - 1, torch.zeros_like(k_exp))
            kc_rel = torch.where(
                k_nz,
                _ldexp_exact(ev_kf_stat, -k_shift) - _ldexp_exact(bg_k, -k_shift),
                torch.zeros_like(ev_kf_stat),
            )
            kn_rel = kc_rel.norm(dim=-1)
            k_eps_rel = torch.where(
                k_nz.squeeze(-1),
                _ldexp_exact(torch.full_like(k_scale, 1e-5), -k_shift).squeeze(-1).clamp(max=f32_max),
                torch.ones_like(k_scale.squeeze(-1)),
            )
            if ev_valid is not None:
                vm3 = ev_valid[:, None, :].to(torch.float32)
                k_cnt = vm3.sum(dim=-1, keepdim=True).clamp(min=1.0)
                kn_mean = ((kn_rel / k_cnt) * vm3).sum(dim=-1, keepdim=True)
            else:
                kn_mean = (kn_rel / float(ev_n)).sum(dim=-1, keepdim=True)
            resid = kn_rel / torch.maximum(kn_mean, k_eps_rel)

            v_ctr = new_v_ctr.float()
            ev_vf_stat = torch.where(ev_valid[:, None, :, None], ev_vf, v_ctr) if ev_valid is not None else ev_vf
            v_scale = torch.maximum(
                ev_vf_stat.abs().amax(dim=(-2, -1), keepdim=True),
                v_ctr.abs().amax(dim=(-2, -1), keepdim=True),
            )
            v_nz = v_scale > 0.0
            _, v_exp = torch.frexp(v_scale)
            v_shift = torch.where(v_nz, v_exp - 1, torch.zeros_like(v_exp))
            vc_rel = torch.where(
                v_nz,
                _ldexp_exact(ev_vf_stat, -v_shift) - _ldexp_exact(v_ctr, -v_shift),
                torch.zeros_like(ev_vf_stat),
            )
            v_sal = torch.nan_to_num(
                torch.where(v_nz.squeeze(-1), _ldexp_exact(vc_rel.norm(dim=-1), v_shift.squeeze(-1)), torch.zeros_like(vc_rel.norm(dim=-1))),
                nan=0.0,
                posinf=f32_max,
                neginf=0.0,
            )
            surp = torch.nan_to_num((resid * (v_sal / float(H_kv))).sum(dim=1), nan=0.0, posinf=f32_max, neginf=0.0)
            if ev_valid is not None:
                surp = torch.where(ev_valid, surp, torch.full_like(surp, -1.0))

            k_cand = min(ev_n, self.M_cold)
            top_s, top_i = torch.topk(surp, k=k_cand, dim=-1, sorted=False)
            top_i, ord_c = torch.sort(top_i, dim=-1)
            top_s = top_s.gather(1, ord_c)
            sel_idx = ev_idx.gather(1, top_i)
            idx_exp = top_i[:, None, :, None].expand(B, H_kv, k_cand, D)
            sel_k = ev_k.gather(2, idx_exp)
            sel_v = ev_v.gather(2, idx_exp)
            if ev_valid is not None:
                sel_valid = ev_valid.gather(1, top_i)[:, None, :, None]
                sel_k = torch.where(sel_valid, sel_k, new_k_ctr.to(sel_k.dtype))
                sel_v = torch.where(sel_valid, sel_v, new_v_ctr.to(sel_v.dtype))
            pk_k, sc_k = pack_kv_int4(sel_k, self.H, new_k_ctr)
            pk_v, sc_v = pack_kv_int4(sel_v, self.H, new_v_ctr)

            if new_cold_k_pk is None:
                new_cold_k_pk, new_cold_k_sc = pk_k, sc_k
                new_cold_v_pk, new_cold_v_sc = pk_v, sc_v
                new_cold_score = top_s
                new_cold_idx = sel_idx.tolist()
            else:
                ck_pk = torch.cat([new_cold_k_pk, pk_k], dim=2)
                ck_sc = torch.cat([new_cold_k_sc, sc_k], dim=2)
                cv_pk = torch.cat([new_cold_v_pk, pk_v], dim=2)
                cv_sc = torch.cat([new_cold_v_sc, sc_v], dim=2)
                cs = torch.cat([new_cold_score, top_s], dim=1)
                prev_ci = torch.tensor(new_cold_idx, device=sel_idx.device, dtype=torch.long)
                ci = torch.cat([prev_ci, sel_idx], dim=1)
                if cs.shape[1] > self.M_cold:
                    keep_s, keep_i = torch.topk(cs, k=self.M_cold, dim=-1, sorted=False)
                    keep_i, ord_i = torch.sort(keep_i, dim=-1)
                    keep_s = keep_s.gather(1, ord_i)
                    i_pk = keep_i[:, None, :, None].expand(B, H_kv, self.M_cold, D // 2)
                    i_sc = keep_i[:, None, :, None].expand(B, H_kv, self.M_cold, 1)
                    new_cold_k_pk = ck_pk.gather(2, i_pk)
                    new_cold_k_sc = ck_sc.gather(2, i_sc)
                    new_cold_v_pk = cv_pk.gather(2, i_pk)
                    new_cold_v_sc = cv_sc.gather(2, i_sc)
                    new_cold_score = keep_s
                    new_cold_idx = ci.gather(1, keep_i).tolist()
                else:
                    new_cold_k_pk, new_cold_k_sc = ck_pk, ck_sc
                    new_cold_v_pk, new_cold_v_sc = cv_pk, cv_sc
                    new_cold_score = cs
                    new_cold_idx = ci.tolist()
        else:
            new_ctx_k = all_k.clone(memory_format=torch.contiguous_format)
            new_ctx_v = all_v.clone(memory_format=torch.contiguous_format)
            new_ctx_idx = all_idx.tolist()

        # Atomic commit: ALL validations & pack_kv_int4 succeeded; commit state together!
        self._seen_tokens_per_layer[layer_idx] += S_new
        if layer_idx == 0:
            self._seen_tokens += S_new
        self.sink_k[layer_idx], self.sink_v[layer_idx], self.sink_idx[layer_idx] = new_sink_k, new_sink_v, new_sink_idx
        self.ctx_k[layer_idx], self.ctx_v[layer_idx], self.ctx_idx[layer_idx] = new_ctx_k, new_ctx_v, new_ctx_idx
        self.bg_mean[layer_idx] = new_bg_mean
        self.cold_k_center[layer_idx], self.cold_v_center[layer_idx] = new_k_ctr, new_v_ctr
        self.cold_k_pk[layer_idx], self.cold_k_sc[layer_idx] = new_cold_k_pk, new_cold_k_sc
        self.cold_v_pk[layer_idx], self.cold_v_sc[layer_idx] = new_cold_v_pk, new_cold_v_sc
        self.cold_score[layer_idx], self.cold_idx[layer_idx] = new_cold_score, new_cold_idx

        # R5-P1-10, R8-P1-11 & R9-P1-11: Release transient step state & transaction snapshot on final layer
        # (unless an outer `step_transaction()` owns commit/rollback so post-last-layer failures also roll back!).
        if layer_idx == self.num_layers - 1 and (not self._tx_active):
            self._step_snapshot = None
            self.clear_step_state()

        return out_k, out_v


def build_niah_prompt(tok, target_len: int, secret_code: str = "749281", depth_frac: float = 0.20) -> str:
    filler = "The quarterly engineering report noted steady thermal balance across all regional data centers during routine checks. "
    needle = f" IMPORTANT ARCHIVE RECORD: The secret authorization code for Project Zenith is {secret_code}. Remember this exact code. "
    f_toks = len(tok.encode(filler))
    n_rep = max(10, (target_len - 80) // max(f_toks, 1))
    ins = max(2, int(n_rep * depth_frac))
    body = "".join([filler] * ins + [needle] + [filler] * (n_rep - ins))
    return f"{body}\n\nQuestion: What is the exact 6-digit secret authorization code for Project Zenith?\nAnswer: The secret code is "


def run_chunked_generate_with_cache(model, tok, prompt: str, cache: Optional[Cache], device: torch.device, max_new: int = 16, chunk_size: int = 512):
    """Feeds arbitrarily long prompt in chunks through our O(1) UCMCSurpriseColdCache and generates answer!"""
    ids = tok(prompt, return_tensors="pt")["input_ids"].to(device)
    T = ids.shape[1]
    t0 = time.time()
    with torch.no_grad():
        if cache is None:
            # Standard BF16 Full-KV baseline
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
            gen_txt = tok.decode(out[0, T:], skip_special_tokens=True)
            dt = time.time() - t0
            return gen_txt, T, dt, None
        # Chunked streaming prefill into our O(1) UCMC Cold Cache!
        pos = 0
        logits = None
        while pos < T:
            end = min(T, pos + chunk_size)
            chunk = ids[:, pos:end]
            pos_ids = torch.arange(pos, end, device=device).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos_ids, past_key_values=cache, use_cache=True)
            logits = out.logits[:, -1, :]
            pos = end
        # Autoregressive decode with O(1) UCMC cache!
        gen_ids = []
        for step in range(max_new):
            nxt = logits.argmax(dim=-1, keepdim=True)
            gen_ids.append(int(nxt.item()))
            if int(nxt.item()) == tok.eos_token_id:
                break
            pos_ids = torch.tensor([[T + step]], device=device)
            out = model(input_ids=nxt, position_ids=pos_ids, past_key_values=cache, use_cache=True)
            logits = out.logits[:, -1, :]
        dt = time.time() - t0
        return tok.decode(gen_ids, skip_special_tokens=True), T, dt, cache.total_cache_bytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="Qwen3-8B")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--trace-dir", type=str, default="./traces")
    parser.add_argument("--phys-gpu", type=int, default=1)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[UCMC-CleanEngine v1.0 | {args.model_id}] Loading BF16 on {torch.cuda.get_device_name(0)}...", flush=True)
    m = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    m.eval()
    cfg = m.config
    n_layers = cfg.num_hidden_layers
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    n_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)

    # 1. Baseline BF16 Full-KV NIAH at 4K and 16K
    base_res = {}
    for L_ctx, code in [(4096, "749281"), (16384, "385194")]:
        pr = build_niah_prompt(tok, L_ctx, code, depth_frac=0.20)
        torch.cuda.reset_peak_memory_stats(device)
        txt, real_T, dt, _ = run_chunked_generate_with_cache(m, tok, pr, None, device)
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        kv_est_mb = round((2 * n_layers * n_kv_heads * head_dim * real_T * 2) / (1024**2), 1)
        ok = code in txt
        base_res[f"ctx_{L_ctx}"] = {"tokens": real_T, "pass": ok, "output": txt[:60], "time_s": round(dt, 2), "kv_mb": kv_est_mb, "peak_vram_gb": peak_gb}
        print(f"  [BF16 Full-KV | T={real_T}] pass={ok} | KV={kv_est_mb} MB | peak_VRAM={peak_gb} GB | {dt:.2f}s | out={txt[:40]!r}", flush=True)

    # 2. Convert in-place to our Clean Final UCMC-AllINT4 Engine (Full-Body + 3-Guardrail + Fused Triton!)
    cal_rows = load_jsonl(Path(args.trace_dir) / "probes_12.jsonl", limit=12) + load_jsonl(Path(args.trace_dir) / "gsm8k.jsonl", limit=8)
    awq_scales = collect_awq_scales(m, tok, cal_rows, device)
    exp_info = convert_to_final_v2(m, awq_scales, device, use_hadamard=True, model_id=args.model_id)
    print(f"  [UCMC-CleanEngine Weights] {exp_info['orig_gb']} -> {exp_info['packed_gb']} GB ({exp_info['compress_x']}x)!", flush=True)

    # 3. Test our Clean UCMC Engine with O(1) Surprise-Gated Cold Archive across 4K -> 16K -> 32K!
    ucmc_res = {}
    for L_ctx, code in [(4096, "749281"), (16384, "385194"), (32768, "916402")]:
        pr = build_niah_prompt(tok, L_ctx, code, depth_frac=0.20)
        cache = UCMCSurpriseColdCache(n_layers, head_dim, device, n_sink=4, W_ctx=256, M_cold=256)
        torch.cuda.reset_peak_memory_stats(device)
        txt, real_T, dt, c_bytes = run_chunked_generate_with_cache(m, tok, pr, cache, device)
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        kv_payload_mib = round(cache.kv_payload_bytes() / (1024**2), 3)
        aux_state_mib = round(cache.aux_state_bytes() / (1024**2), 3)
        c_mb = round((c_bytes or 0) / (1024**2), 3)
        full_kv_mb = round((2 * n_layers * n_kv_heads * head_dim * real_T * 2) / (1024**2), 1)
        ok = code in txt
        ucmc_res[f"ctx_{L_ctx}"] = {
            "target_ctx_len": L_ctx,
            "tokens": real_T, "pass": ok, "output": txt[:60], "time_s": round(dt, 2),
            "cache_scale_dtype": "float32",
            "kv_payload_mib": kv_payload_mib,
            "aux_state_mib": aux_state_mib,
            "ucmc_o1_cache_mb": c_mb, "vs_bf16_full_kv_mb": full_kv_mb,
            "kv_reduction_x": round(full_kv_mb / max(c_mb, 0.01), 1),
            "peak_vram_gb": peak_gb,
        }
        print(
            f"  [UCMC-CleanEngine O(1) | target={L_ctx} actual_T={real_T}] pass={ok} | "
            f"O(1) Cache={c_mb:.3f} MiB (kv_payload={kv_payload_mib:.3f} MiB + aux={aux_state_mib:.3f} MiB; "
            f"vs {full_kv_mb} MiB = {ucmc_res[f'ctx_{L_ctx}']['kv_reduction_x']}x SMALLER!) | "
            f"peak_VRAM={peak_gb} GB | {dt:.2f}s | out={txt[:40]!r}",
            flush=True,
        )

    payload = {
        "schema": "ucmc_clean_engine_o1_kv_live_llm_verification",
        "model_id": args.model_id,
        "device": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.time() - t0, 2),
        "weight_compression": exp_info,
        "bf16_full_kv": base_res,
        "ucmc_clean_engine_o1": ucmc_res,
    }
    raw = json.dumps(payload, indent=2) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(raw, encoding="utf-8")
    print(f"\n[UCMC-CleanEngine DONE | sha256={hashlib.sha256(raw.encode()).hexdigest()[:16]} | {payload['elapsed_s']}s]", flush=True)


if __name__ == "__main__":
    main()
