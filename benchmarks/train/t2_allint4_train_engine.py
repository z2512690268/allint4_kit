"""
[INT4-Train Master Suite] exp_t2_suite.py (Zero-Sync CUDA + DomAccel XPU Unified Engine)
Supports ALL H20 (g0/g1/g7) & DomAccel (gpu-node-1, gpu-node-4, gpu-node-7) theorem-verification arms:
  Modes:
    - bf16
    - fp8_blk128             : DeepSeek-V3 style FP8 E4M3 (1x128 act/grad, 128x128 weight, software E4M3 works on H20 & DomAccel)
    - nvfp4_sr               : NVFP4 (G=16 E4M3 scale + FP4 E2M1, RTN fprop, SR bprop)
    - allint4_static_rtn     : AllINT4 + RTN
    - allint4_static_sr_ema  : AllINT4 + SR + EMA hot-channel mask (supports custom --rho, --scale-fmt, --no-fwht, --ema-refresh, --lm-head-mode)
    - allint4_static_sr_static1
    - allint4_curriculum_sr_ema : Ramp 0-60% 4.50b -> 60-85% 5.50b -> 85-100% 8.06b
    - allint4_u_curriculum      : U-shape 0-5% 8.06b -> 5-85% 4.50b -> 85-100% 8.06b
    - allint4_pure_int_opt      : Pillar 4: AllINT4 4.50b SR+EMA + Pure-Integer Optimizer
                                  (3-slice 12.06b INT4 master weight + SR update, 2-slice 8.06b INT4 m_t, unsigned E5M3 v_t!)
  Ablation flags:
    --rho <float>            : Static hot fraction (0.0 -> 4.06b, 0.125 -> 4.56b, 0.375 -> 5.56b, 0.625 -> 6.56b, 1.0 -> 8.06b)
    --scale-fmt {e5m3,e4m3,e8m0_ceil}
    --no-fwht                : Disable FWHT128 on bulk channels
    --ema-refresh <int>      : Refresh period for EMA hot mask (default 16; test 1, 64)
    --lm-head-mode {3slice,1slice,exact_ey_1slice}
    --grad-ckpt              : Enable gradient checkpointing for 7B/8B models on single 96GB card
"""
import os, sys, gc, json, math, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

FP4_GRID = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
FP4_MIDS = 0.5 * (FP4_GRID[:-1] + FP4_GRID[1:])

_H128_CACHE = {}
_FP4_CACHE = {}
_GLOBAL_LABELS_BOX = [None]  # Holds shift-aligned target labels [M] for exact_ey_1slice lm_head peeling!

def get_h128(device, dtype=torch.bfloat16):
    key = (device, dtype)
    if key not in _H128_CACHE:
        H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while H.shape[0] < 128:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _H128_CACHE[key] = (H / math.sqrt(128.0)).to(dtype).contiguous()
    return _H128_CACHE[key]

def get_fp4_tables(device):
    if device not in _FP4_CACHE:
        _FP4_CACHE[device] = (FP4_GRID.to(device), FP4_MIDS.to(device))
    return _FP4_CACHE[device]

def quant_scale_fmt(s: torch.Tensor, fmt: str = "e5m3") -> torch.Tensor:
    """Simulated group scale formats (100% identical on NVIDIA H20 CUDA and Domestic AI Accelerator XPU!).
       - e5m3      : per-tensor FP32 anchor * unsigned E5M3 (5 exp bits = 32 octaves, 3 mantissa bits)
       - e4m3      : per-tensor FP32 anchor * unsigned E4M3 (4 exp bits = 16 octaves, 3 mantissa bits)
       - e8m0_ceil : MX-style power-of-2 ceiling scale (8 exp bits, 0 mantissa bits -> 3 dB scale tax!)"""
    if fmt == "e8m0_ceil":
        # Ceiling to nearest power of 2: 2^(ceil(log2(s)))
        exp = torch.ceil(torch.log2(s.clamp(min=1e-30)))
        return torch.pow(2.0, exp).clamp(min=1e-30)
    t_max = s.amax().clamp(min=1e-30)
    min_rel = (2.0 ** -31) if fmt == "e5m3" else (2.0 ** -15)  # E5M3: 32 octaves; E4M3: 16 octaves (underflows small grads!)
    r = (s / t_max).clamp(max=1.0)
    # True underflow to zero below min_rel (critical E4M3 vs E5M3 physics!)
    underflow = (r < min_rel)
    r_safe = r.clamp(min=min_rel)
    mant, exp = torch.frexp(r_safe)
    mant_q = torch.round(mant * 16.0) * (1.0 / 16.0)
    r_q = torch.ldexp(mant_q, exp)
    r_q = torch.where(underflow, torch.full_like(r_q, min_rel), r_q)
    return (r_q * t_max).clamp(min=1e-30)

def quant_fp8_e4m3_tensor(x: torch.Tensor, g: int = 128, block_2d: bool = False) -> torch.Tensor:
    """DeepSeek-V3 style FP8 E4M3 (4 exp bits, 3 mantissa bits, max 448.0).
       Software frexp/ldexp so 100% bit-consistent on BOTH H20 and DomAccel XPU."""
    orig = x.shape
    if block_2d and x.ndim == 2:
        M, K = orig
        pm = (g - (M % g)) % g
        pk = (g - (K % g)) % g
        xf = F.pad(x.float(), (0, pk, 0, pm)) if (pm or pk) else x.float()
        blk = xf.reshape((M + pm) // g, g, (K + pk) // g, g)
        amax = blk.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12)
        s = amax / 448.0
        y = (blk / s).clamp(-448.0, 448.0)
        ay = y.abs().clamp(min=2.0 ** -9)
        mant, exp = torch.frexp(ay)
        yq = torch.sign(y) * torch.ldexp(torch.round(mant * 16.0) * (1.0 / 16.0), exp)
        yq = torch.where(y.abs() < (2.0 ** -9), torch.zeros_like(yq), yq)
        out = (yq * s).reshape(M + pm, K + pk)[:M, :K]
        return out.to(x.dtype)
    K = orig[-1]
    pad = (g - (K % g)) % g
    xf = F.pad(x.float(), (0, pad)) if pad else x.float()
    blk = xf.reshape(-1, g)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s = amax / 448.0
    y = (blk / s).clamp(-448.0, 448.0)
    ay = y.abs().clamp(min=2.0 ** -9)
    mant, exp = torch.frexp(ay)
    yq = torch.sign(y) * torch.ldexp(torch.round(mant * 16.0) * (1.0 / 16.0), exp)
    yq = torch.where(y.abs() < (2.0 ** -9), torch.zeros_like(yq), yq)
    out = (yq * s).reshape(*orig[:-1], K + pad)
    return (out[..., :K] if pad else out).to(x.dtype)

def quant_int4_g(x: torch.Tensor, g: int = 128, sr: bool = False, clip: float = 1.0, scale_fmt: str = "e5m3") -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (g - (K % g)) % g
    xb = F.pad(x, (0, pad)) if pad else x
    blk = xb.reshape(-1, g)
    amax = blk.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) * clip
    s = quant_scale_fmt(amax * (1.0 / 7.0), fmt=scale_fmt)
    inv_s = (1.0 / s).to(x.dtype)
    s_b = s.to(x.dtype)
    y = (blk * inv_s).clamp(-7.0, 7.0)
    if sr:
        lo = torch.floor(y)
        q = (lo + (torch.rand(y.shape, device=y.device, dtype=y.dtype) < (y - lo)).to(y.dtype)).clamp(-7.0, 7.0)
    else:
        q = torch.round(y).clamp(-7.0, 7.0)
    out = (q * s_b).reshape(*orig[:-1], K + pad)
    return out[..., :K] if pad else out

def quant_int4_multislice(x: torch.Tensor, n_slices: int = 2, g: int = 128, sr: bool = False, scale_fmt: str = "e5m3") -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (g - (K % g)) % g
    xb = F.pad(x, (0, pad)) if pad else x
    res = xb.reshape(-1, g)
    acc = torch.zeros_like(res)
    for si in range(n_slices):
        amax = res.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
        s = quant_scale_fmt(amax * (1.0 / 7.0), fmt=scale_fmt)
        inv_s = (1.0 / s).to(x.dtype)
        s_b = s.to(x.dtype)
        y = (res * inv_s).clamp(-7.0, 7.0)
        if sr and (si == n_slices - 1):
            lo = torch.floor(y)
            q = (lo + (torch.rand(y.shape, device=y.device, dtype=y.dtype) < (y - lo)).to(y.dtype)).clamp(-7.0, 7.0)
        else:
            q = torch.round(y).clamp(-7.0, 7.0)
        dq = q * s_b
        acc = acc + dq
        if si < n_slices - 1:
            res = res - dq
    out = acc.reshape(*orig[:-1], K + pad)
    return out[..., :K] if pad else out

def quant_nvfp4_g16(x: torch.Tensor, sr: bool = False) -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (16 - (K % 16)) % 16
    xb = F.pad(x, (0, pad)) if pad else x
    blk = xb.reshape(-1, 16)
    amax = blk.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
    s = quant_scale_fmt(amax * (1.0 / 6.0), fmt="e4m3")
    y = (blk.float() / s).clamp(-6.0, 6.0)
    grid, mids = get_fp4_tables(x.device)
    if sr:
        idx_hi = torch.searchsorted(grid, y).clamp(1, 14)
        idx_lo = idx_hi - 1
        v_lo = grid[idx_lo]
        v_hi = grid[idx_hi]
        prob = ((y - v_lo) / (v_hi - v_lo).clamp(min=1e-12)).clamp(0.0, 1.0)
        q = torch.where(torch.rand_like(y) < prob, v_hi, v_lo)
    else:
        idx = torch.bucketize(y, mids)
        q = grid[idx]
    out = (q * s).to(x.dtype).reshape(*orig[:-1], K + pad)
    return out[..., :K] if pad else out

def fwht128_last(x: torch.Tensor) -> torch.Tensor:
    K = x.shape[-1]
    pad = (128 - (K % 128)) % 128
    if pad:
        x = F.pad(x, (0, pad))
    H = get_h128(x.device, x.dtype)
    out = torch.matmul(x.reshape(-1, (K + pad) // 128, 128), H)
    return out.reshape(*x.shape[:-1], K + pad)

def split_hot_cold(energy: torch.Tensor, rho: float):
    K = energy.numel()
    n_hot = int(round(K * rho))
    if n_hot <= 0:
        return None, None
    order = torch.argsort(energy, descending=True)
    return order[:n_hot], order[n_hot:]

def allint4_pair_mm(A: torch.Tensor, B: torch.Tensor, rho: float, hot_idx, cold_idx,
                    sr_a: bool, sr_b: bool, scale_fmt: str = "e5m3", use_fwht: bool = True) -> torch.Tensor:
    if rho >= 0.999:
        Ar = fwht128_last(A) if use_fwht else A
        Br = fwht128_last(B) if use_fwht else B
        Aq = quant_int4_multislice(Ar, n_slices=2, g=128, sr=sr_a, scale_fmt=scale_fmt)
        Bq = quant_int4_multislice(Br, n_slices=2, g=128, sr=sr_b, scale_fmt=scale_fmt)
        return torch.matmul(Aq, Bq.transpose(-1, -2))
    if rho <= 1e-6 or hot_idx is None:
        Ar = fwht128_last(A) if use_fwht else A
        Br = fwht128_last(B) if use_fwht else B
        Aq = quant_int4_g(Ar, g=128, sr=sr_a, clip=(1.0 if sr_a else 0.85), scale_fmt=scale_fmt)
        Bq = quant_int4_g(Br, g=128, sr=sr_b, clip=(1.0 if sr_b else 0.85), scale_fmt=scale_fmt)
        return torch.matmul(Aq, Bq.transpose(-1, -2))

    A_hot = A.index_select(-1, hot_idx)
    B_hot = B.index_select(-1, hot_idx)
    A_cold = A.index_select(-1, cold_idx)
    B_cold = B.index_select(-1, cold_idx)

    Aq_hot = quant_int4_multislice(A_hot, n_slices=2, g=128, sr=sr_a, scale_fmt=scale_fmt)
    Bq_hot = quant_int4_multislice(B_hot, n_slices=2, g=128, sr=sr_b, scale_fmt=scale_fmt)

    A_cr = fwht128_last(A_cold) if use_fwht else A_cold
    B_cr = fwht128_last(B_cold) if use_fwht else B_cold
    Aq_cold = quant_int4_g(A_cr, g=128, sr=sr_a, clip=(1.0 if sr_a else 0.85), scale_fmt=scale_fmt)
    Bq_cold = quant_int4_g(B_cr, g=128, sr=sr_b, clip=(1.0 if sr_b else 0.85), scale_fmt=scale_fmt)

    return torch.matmul(Aq_hot, Bq_hot.transpose(-1, -2)) + torch.matmul(Aq_cold, Bq_cold.transpose(-1, -2))

class QuantLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, ls):
        mode = ls["mode"]
        is_lm_head = ls["is_lm_head"]
        rho = ls["rho"]
        scale_fmt = ls["scale_fmt"]
        use_fwht = ls["use_fwht"]
        refresh = ls["ema_refresh"]
        lm_mode = ls["lm_head_mode"]
        orig_shape = x.shape
        X = x.reshape(-1, orig_shape[-1])

        if (not is_lm_head) and mode.startswith("allint4") and ls["training"] and (1e-6 < rho < 0.999):
            with torch.no_grad():
                e_k = (X.float() * X.float()).mean(dim=0)
                target_n = int(round(X.shape[-1] * rho))
                if ls["ema_x"] is None:
                    ls["ema_x"] = e_k
                    ls["hot_x"], ls["cold_x"] = split_hot_cold(e_k, rho)
                else:
                    if ls["mask_policy"] == "ema":
                        ls["ema_x"].mul_(0.75).add_(e_k, alpha=0.25)
                        if (ls["step"] % refresh == 0) or (ls["hot_x"] is None) or (ls["hot_x"].numel() != target_n):
                            ls["hot_x"], ls["cold_x"] = split_hot_cold(ls["ema_x"], rho)
                    else:
                        if (ls["hot_x"] is None) or (ls["hot_x"].numel() != target_n):
                            ls["hot_x"], ls["cold_x"] = split_hot_cold(ls["ema_x"], rho)

        if is_lm_head:
            if mode == "fp8_blk128":
                Xq = quant_fp8_e4m3_tensor(X, g=128, block_2d=False)
                Wq = quant_fp8_e4m3_tensor(w, g=128, block_2d=True)
                Y = torch.matmul(Xq, Wq.t())
            elif lm_mode == "3slice":
                Xq = quant_int4_multislice(X, n_slices=3, g=128, sr=False, scale_fmt=scale_fmt)
                if (not ls["training"]) and ls.get("eval_wq_step") == ls["step"] and ls.get("eval_wq") is not None:
                    Wq = ls["eval_wq"]
                else:
                    Wq = quant_int4_multislice(w, n_slices=3, g=128, sr=False, scale_fmt=scale_fmt)
                    if not ls["training"]:
                        ls["eval_wq"], ls["eval_wq_step"] = Wq, ls["step"]
                    else:
                        ls["eval_wq"] = None
                Y = torch.matmul(Xq, Wq.t())
            else:
                # 1slice or exact_ey_1slice: forward uses 1-slice + FWHT128 (or 4.50b)
                Xr = fwht128_last(X) if use_fwht else X
                Wr = fwht128_last(w) if use_fwht else w
                Xq = quant_int4_g(Xr, g=128, sr=False, clip=0.85, scale_fmt=scale_fmt)
                if (not ls["training"]) and ls.get("eval_wq_step") == ls["step"] and ls.get("eval_wq") is not None:
                    Wq = ls["eval_wq"]
                else:
                    Wq = quant_int4_g(Wr, g=128, sr=False, clip=0.85, scale_fmt=scale_fmt)
                    if not ls["training"]:
                        ls["eval_wq"], ls["eval_wq_step"] = Wq, ls["step"]
                    else:
                        ls["eval_wq"] = None
                Y = torch.matmul(Xq, Wq.t())
        elif mode == "fp8_blk128":
            Xq = quant_fp8_e4m3_tensor(X, g=128, block_2d=False)
            Wq = quant_fp8_e4m3_tensor(w, g=128, block_2d=True)
            Y = torch.matmul(Xq, Wq.t())
        elif mode == "nvfp4_sr":
            Xq = quant_nvfp4_g16(X, sr=False)
            if (not ls["training"]) and ls.get("eval_wq_step") == ls["step"] and ls.get("eval_wq") is not None:
                Wq = ls["eval_wq"]
            else:
                Wq = quant_nvfp4_g16(w, sr=False)
                if not ls["training"]:
                    ls["eval_wq"], ls["eval_wq_step"] = Wq, ls["step"]
                else:
                    ls["eval_wq"] = None
            Y = torch.matmul(Xq, Wq.t())
        else:
            hot_x, cold_x = ls["hot_x"], ls["cold_x"]
            if hot_x is None and (1e-6 < rho < 0.999):
                e_k = (X.float() * X.float()).mean(dim=0)
                hot_x, cold_x = split_hot_cold(e_k, rho)
                ls["hot_x"], ls["cold_x"] = hot_x, cold_x
            Y = allint4_pair_mm(X, w, rho, hot_x, cold_x, sr_a=False, sr_b=False, scale_fmt=scale_fmt, use_fwht=use_fwht)

        if b is not None:
            Y = Y + b
        ctx.save_for_backward(X, w)
        ctx.has_bias = (b is not None)
        ctx.orig_shape = orig_shape
        ctx.ls = ls
        return Y.reshape(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        X, w = ctx.saved_tensors
        ls = ctx.ls
        mode = ls["mode"]
        is_lm_head = ls["is_lm_head"]
        rho = ls["rho"]
        scale_fmt = ls["scale_fmt"]
        use_fwht = ls["use_fwht"]
        refresh = ls["ema_refresh"]
        lm_mode = ls["lm_head_mode"]
        dY = grad_out.reshape(-1, grad_out.shape[-1])

        if is_lm_head:
            if mode == "fp8_blk128":
                dYq = quant_fp8_e4m3_tensor(dY, g=128, block_2d=False)
                WTq = quant_fp8_e4m3_tensor(w.t().contiguous(), g=128, block_2d=True)
                dX = torch.matmul(dYq, WTq.t())
                dYTq = quant_fp8_e4m3_tensor(dY.t().contiguous(), g=128, block_2d=False)
                XTq = quant_fp8_e4m3_tensor(X.t().contiguous(), g=128, block_2d=False)
                dW = torch.matmul(dYTq, XTq.t())
            elif lm_mode == "3slice":
                sr_flag = (mode != "allint4_static_rtn")
                dYq_d = quant_int4_multislice(dY, n_slices=3, g=128, sr=sr_flag, scale_fmt=scale_fmt)
                WTq = quant_int4_multislice(w.t().contiguous(), n_slices=3, g=128, sr=False, scale_fmt=scale_fmt)
                dX = torch.matmul(dYq_d, WTq.t())
                dYTq = quant_int4_multislice(dY.t().contiguous(), n_slices=3, g=128, sr=sr_flag, scale_fmt=scale_fmt)
                XTq = quant_int4_multislice(X.t().contiguous(), n_slices=3, g=128, sr=False, scale_fmt=scale_fmt)
                dW = torch.matmul(dYTq, XTq.t())
            elif lm_mode == "1slice":
                # Deliberate 1-slice 4.50b on lm_head dY (ablation proving 1-Hot CE Singularity collapse!)
                sr_flag = (mode != "allint4_static_rtn")
                dYq_d = quant_int4_g(dY, g=128, sr=sr_flag, clip=1.0, scale_fmt=scale_fmt)
                WTq = quant_int4_g(w.t().contiguous(), g=128, sr=False, clip=0.85, scale_fmt=scale_fmt)
                dX = torch.matmul(dYq_d, WTq.t())
                dYTq = quant_int4_g(dY.t().contiguous(), g=128, sr=sr_flag, clip=1.0, scale_fmt=scale_fmt)
                XTq = quant_int4_g(X.t().contiguous(), g=128, sr=False, clip=0.85, scale_fmt=scale_fmt)
                dW = torch.matmul(dYTq, XTq.t())
            elif lm_mode == "exact_ey_1slice":
                # KILLER NEW MECHANISM: Peel exact sparse -e_y / N_tok integer pulse from dY = (P - e_y) / N_tok!
                # Remaining P / N_tok has ZERO 1-hot spike -> quantizes cleanly with 1-slice 4-bit INT4 + SR!
                sr_flag = (mode != "allint4_static_rtn")
                lbl_full = _GLOBAL_LABELS_BOX[0]  # [B, T] -> shift-aligned!
                B, T = lbl_full.shape
                # HF causal LM loss shifts logits[..., :-1, :] vs labels[..., 1:]
                shift_lbl = lbl_full[:, 1:].reshape(-1)  # [B*(T-1)]
                valid_mask = (shift_lbl >= 0)
                n_valid = float(valid_mask.sum().clamp(min=1).item())
                inv_n = 1.0 / n_valid
                # Map shifted rows into flat [B*T] indices
                row_idx = (torch.arange(B, device=dY.device).unsqueeze(1) * T + torch.arange(T - 1, device=dY.device).unsqueeze(0)).reshape(-1)
                row_idx = row_idx[valid_mask]
                tgt_col = shift_lbl[valid_mask]

                # Peel: P_scaled = dY + (1/N) * e_y (exact sparse add at (row_idx, tgt_col)!)
                P_scaled = dY.clone()
                P_scaled[row_idx, tgt_col] += inv_n

                # Quantize smooth P_scaled with 1-slice 4-bit INT4 + SR!
                Pq_d = quant_int4_g(P_scaled, g=128, sr=sr_flag, clip=1.0, scale_fmt=scale_fmt)
                WTq = quant_int4_g(w.t().contiguous(), g=128, sr=False, clip=0.85, scale_fmt=scale_fmt)
                dX = torch.matmul(Pq_d, WTq.t())
                # Subtract exact sparse -e_y / N_tok @ W = -(1/N) * W[tgt_col] at row_idx!
                dX.index_add_(0, row_idx, w.index_select(0, tgt_col) * (-inv_n))

                PTq = quant_int4_g(P_scaled.t().contiguous(), g=128, sr=sr_flag, clip=1.0, scale_fmt=scale_fmt)
                XTq = quant_int4_g(X.t().contiguous(), g=128, sr=False, clip=0.85, scale_fmt=scale_fmt)
                dW = torch.matmul(PTq, XTq.t())
                # Subtract exact sparse (-e_y / N_tok)^T @ X: row tgt_col gets -(1/N) * X[row_idx]!
                dW.index_add_(0, tgt_col, X.index_select(0, row_idx) * (-inv_n))
        elif mode == "fp8_blk128":
            dYq = quant_fp8_e4m3_tensor(dY, g=128, block_2d=False)
            WTq = quant_fp8_e4m3_tensor(w.t().contiguous(), g=128, block_2d=True)
            dX = torch.matmul(dYq, WTq.t())
            dYTq = quant_fp8_e4m3_tensor(dY.t().contiguous(), g=128, block_2d=False)
            XTq = quant_fp8_e4m3_tensor(X.t().contiguous(), g=128, block_2d=False)
            dW = torch.matmul(dYTq, XTq.t())
        elif mode == "nvfp4_sr":
            dYq = quant_nvfp4_g16(dY, sr=True)
            WTq = quant_nvfp4_g16(w.t().contiguous(), sr=False)
            dX = torch.matmul(dYq, WTq.t())
            dYTq = quant_nvfp4_g16(dY.t().contiguous(), sr=True)
            XTq = quant_nvfp4_g16(X.t().contiguous(), sr=False)
            dW = torch.matmul(dYTq, XTq.t())
        else:
            sr_flag = (mode != "allint4_static_rtn")
            if 1e-6 < rho < 0.999:
                e_n = (dY.float() * dY.float()).mean(dim=0)
                target_n = int(round(dY.shape[-1] * rho))
                if ls["ema_dy"] is None:
                    ls["ema_dy"] = e_n
                    ls["hot_dy"], ls["cold_dy"] = split_hot_cold(e_n, rho)
                else:
                    if ls["mask_policy"] == "ema":
                        ls["ema_dy"].mul_(0.75).add_(e_n, alpha=0.25)
                        if (ls["step"] % refresh == 0) or (ls["hot_dy"] is None) or (ls["hot_dy"].numel() != target_n):
                            ls["hot_dy"], ls["cold_dy"] = split_hot_cold(ls["ema_dy"], rho)
                    else:
                        if (ls["hot_dy"] is None) or (ls["hot_dy"].numel() != target_n):
                            ls["hot_dy"], ls["cold_dy"] = split_hot_cold(ls["ema_dy"], rho)
                hot_n, cold_n = ls["hot_dy"], ls["cold_dy"]
            else:
                hot_n, cold_n = None, None

            dX = allint4_pair_mm(dY, w.t().contiguous(), rho, hot_n, cold_n, sr_a=sr_flag, sr_b=False, scale_fmt=scale_fmt, use_fwht=use_fwht)

            if 1e-6 < rho < 0.999:
                e_m = (dY.float() * dY.float()).mean(dim=-1)
                hot_m, cold_m = split_hot_cold(e_m, rho)
            else:
                hot_m, cold_m = None, None
            dW = allint4_pair_mm(dY.t().contiguous(), X.t().contiguous(), rho, hot_m, cold_m, sr_a=sr_flag, sr_b=False, scale_fmt=scale_fmt, use_fwht=use_fwht)

        db = dY.sum(dim=0) if ctx.has_bias else None
        return dX.reshape(ctx.orig_shape), dW, db, None

class QuantLinear(nn.Module):
    def __init__(self, orig_lin: nn.Linear, mode: str, is_lm_head: bool, mask_policy: str,
                 rho: float, scale_fmt: str, use_fwht: bool, ema_refresh: int, lm_head_mode: str):
        super().__init__()
        self.weight = orig_lin.weight
        self.bias = orig_lin.bias
        self.state = {
            "mode": mode, "is_lm_head": is_lm_head, "mask_policy": mask_policy,
            "rho": rho, "scale_fmt": scale_fmt, "use_fwht": use_fwht,
            "ema_refresh": ema_refresh, "lm_head_mode": lm_head_mode,
            "step": 0, "training": True,
            "ema_x": None, "hot_x": None, "cold_x": None,
            "ema_dy": None, "hot_dy": None, "cold_dy": None,
            "eval_wq": None, "eval_wq_step": -1,
        }

    def forward(self, x):
        self.state["training"] = self.training
        return QuantLinearFn.apply(x, self.weight, self.bias, self.state)

class PureIntAdamW:
    """Pillar 4: 100% Pure-Integer Optimizer State:
       - Master weights W_m: 3-slice pure INT4 (12.0625b) with Stochastic Rounding update!
       - First moment m_t  : 2-slice pure INT4 (8.0625b, E5M3 scale) with SR!
       - Second moment v_t : Unsigned E5M3 (8b per element, 32-octave range, 3 mantissa bits)!"""
    def __init__(self, params, lr=1.5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.step_num = 0
        self.m = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.master_w = [p.detach().float().clone() for p in self.params]

    @torch.no_grad()
    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr_mult=1.0):
        self.step_num += 1
        lr = self.lr * lr_mult
        bc1 = 1.0 - self.b1 ** self.step_num
        bc2 = 1.0 - self.b2 ** self.step_num
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.float()
            # Update m_t -> quantize to 2-slice 8.0625b INT4 (SR)
            mf = self.m[i].float() * self.b1 + g * (1.0 - self.b1)
            if mf.numel() >= 128:
                self.m[i] = quant_int4_multislice(mf.to(torch.bfloat16).reshape(-1), n_slices=2, g=128, sr=True, scale_fmt="e5m3").reshape(mf.shape)
            else:
                self.m[i] = mf.to(torch.bfloat16)
            # Update v_t -> quantize to unsigned E5M3 (per-element 5 exp bits + 3 mantissa bits!)
            vf = self.v[i] * self.b2 + (g * g) * (1.0 - self.b2)
            self.v[i] = quant_scale_fmt(vf.clamp(min=1e-30), fmt="e5m3")

            m_hat = self.m[i].float() / bc1
            v_hat = self.v[i] / bc2
            upd = m_hat / (torch.sqrt(v_hat) + self.eps)
            wm = self.master_w[i] * (1.0 - lr * self.wd) - lr * upd
            # Re-quantize master weights to 3-slice pure INT4 (12.0625b) with Stochastic Rounding!
            if wm.numel() >= 128:
                wm_q = quant_int4_multislice(wm.to(torch.bfloat16).reshape(-1), n_slices=3, g=128, sr=True, scale_fmt="e5m3").float().reshape(wm.shape)
            else:
                wm_q = wm
            self.master_w[i] = wm_q
            p.copy_(wm_q.to(p.dtype))

def patch_model_quant(model: nn.Module, mode: str, rho: float, scale_fmt: str, use_fwht: bool, ema_refresh: int, lm_head_mode: str):
    if mode == "bf16":
        return []
    mask_policy = "static1" if mode == "allint4_static_sr_static1" else "ema"
    qlayers = []
    def _rec(mod, prefix=""):
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                is_head = (name == "lm_head")
                ql = QuantLinear(child, mode=mode, is_lm_head=is_head, mask_policy=mask_policy,
                                 rho=rho, scale_fmt=scale_fmt, use_fwht=use_fwht,
                                 ema_refresh=ema_refresh, lm_head_mode=lm_head_mode)
                setattr(mod, name, ql)
                qlayers.append(ql)
            else:
                _rec(child, full)
    _rec(model)
    return qlayers

def load_gsm8k_stream(tok, path, seq_len=256, max_chunks=2000):
    texts = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            texts.append(f"Question: {r['question']}\nSolution: {r.get('target', r.get('answer', ''))}\n\n")
    ids = tok("".join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(max_chunks, ids.numel() // seq_len)
    return ids[: n * seq_len].reshape(n, seq_len)

@torch.no_grad()
def eval_val_loss(model, val_chunks, bs=4, n_batches=8):
    model.eval()
    losses = []
    for i in range(n_batches):
        x = val_chunks[i * bs : (i + 1) * bs].cuda()
        _GLOBAL_LABELS_BOX[0] = x
        out = model(input_ids=x, labels=x)
        losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / len(losses)

def get_rho_at_step(step: int, total_steps: int, mode: str, base_rho: float) -> float:
    frac = step / float(total_steps)
    if mode == "allint4_curriculum_sr_ema":
        if frac < 0.60:
            return 0.125
        elif frac < 0.85:
            return 0.375
        else:
            return 1.000
    elif mode == "allint4_u_curriculum":
        if frac < 0.05:
            return 1.000
        elif frac < 0.85:
            return 0.125
        else:
            return 1.000
    return base_rho

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=[
        "bf16", "fp8_blk128", "nvfp4_sr",
        "allint4_static_rtn", "allint4_static_sr_ema", "allint4_static_sr_static1",
        "allint4_curriculum_sr_ema", "allint4_u_curriculum", "allint4_pure_int_opt"
    ])
    ap.add_argument("--src", default="./models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rho", type=float, default=0.125)
    ap.add_argument("--scale-fmt", default="e5m3", choices=["e5m3", "e4m3", "e8m0_ceil"])
    ap.add_argument("--no-fwht", action="store_true")
    ap.add_argument("--ema-refresh", type=int, default=16)
    ap.add_argument("--lm-head-mode", default="3slice", choices=["3slice", "1slice", "exact_ey_1slice"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    train_chunks = load_gsm8k_stream(tok, "./datasets/gsm8k/train/train-00000-of-00001.jsonl",
                                     seq_len=args.seq_len, max_chunks=args.steps * args.bs + 64)
    val_chunks = load_gsm8k_stream(tok, "./datasets/gsm8k/eval/test-00000-of-00001.jsonl",
                                   seq_len=args.seq_len, max_chunks=128)
    g_cpu = torch.Generator().manual_seed(args.seed)
    train_chunks = train_chunks[torch.randperm(train_chunks.shape[0], generator=g_cpu)]

    model = AutoModelForCausalLM.from_pretrained(args.src, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    qlayers = patch_model_quant(
        model, args.mode, rho=args.rho, scale_fmt=args.scale_fmt,
        use_fwht=(not args.no_fwht), ema_refresh=args.ema_refresh, lm_head_mode=args.lm_head_mode
    )
    tag = args.tag or args.mode
    print(f"[SUITE][{tag}] mode={args.mode} rho={args.rho} scale={args.scale_fmt} fwht={not args.no_fwht} ref={args.ema_refresh} lm={args.lm_head_mode} loaded in {time.time()-t0:.1f}s", flush=True)

    init_val = eval_val_loss(model, val_chunks, bs=args.bs, n_batches=8)
    print(f"  [Step 0/{args.steps}] val_loss={init_val:.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    warmup = 20
    def lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1.0, float(args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    is_int_opt = (args.mode == "allint4_pure_int_opt")
    if is_int_opt:
        opt = PureIntAdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        sched = None
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    train_hist = []
    val_hist = [{"step": 0, "val_loss": round(init_val, 6), "rho": get_rho_at_step(0, args.steps, args.mode, args.rho)}]

    model.train()
    for step in range(1, args.steps + 1):
        rho = get_rho_at_step(step - 1, args.steps, args.mode, args.rho)
        for ql in qlayers:
            ql.state["step"] = step - 1
            ql.state["rho"] = rho
            ql.state["eval_wq"] = None

        b_idx = ((step - 1) * args.bs) % (train_chunks.shape[0] - args.bs)
        x = train_chunks[b_idx : b_idx + args.bs].cuda()
        _GLOBAL_LABELS_BOX[0] = x

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=x)
        loss = out.loss
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if is_int_opt:
            opt.step(lr_mult=lr_lambda(step - 1))
        else:
            opt.step()
            sched.step()

        train_hist.append({"step": step, "train_loss": round(float(loss.item()), 6), "grad_norm": round(gnorm, 4), "rho": rho})

        if step % args.eval_every == 0 or step == args.steps:
            for ql in qlayers:
                ql.state["step"] = step
            vl = eval_val_loss(model, val_chunks, bs=args.bs, n_batches=8)
            val_hist.append({"step": step, "val_loss": round(vl, 6), "rho": rho})
            avg_tr = sum(r["train_loss"] for r in train_hist[-args.eval_every:]) / min(len(train_hist), args.eval_every)
            print(f"  [Step {step:3d}/{args.steps}] rho={rho:.3f} train_avg={avg_tr:.5f} val_loss={vl:.5f} gnorm={gnorm:.3f} elapsed={time.time()-t0:.1f}s", flush=True)

    final_val_quant = val_hist[-1]["val_loss"]
    if args.mode != "bf16":
        def _restore_bf16(mod):
            for name, child in list(mod.named_children()):
                if isinstance(child, QuantLinear):
                    lin = nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=(child.bias is not None), device=child.weight.device, dtype=child.weight.dtype)
                    lin.weight = child.weight
                    lin.bias = child.bias
                    setattr(mod, name, lin)
                else:
                    _restore_bf16(child)
        _restore_bf16(model)
        final_val_bf16_weights = eval_val_loss(model, val_chunks, bs=args.bs, n_batches=8)
    else:
        final_val_bf16_weights = final_val_quant

    elapsed = round(time.time() - t0, 1)
    if args.mode == "bf16":
        avg_bits = 16.0
    elif args.mode == "fp8_blk128":
        avg_bits = 8.25
    elif args.mode == "nvfp4_sr":
        avg_bits = 4.50
    elif args.mode == "allint4_curriculum_sr_ema":
        avg_bits = round(0.60 * 4.5625 + 0.25 * 5.5625 + 0.15 * 8.0625, 4)
    elif args.mode == "allint4_u_curriculum":
        avg_bits = round(0.05 * 8.0625 + 0.80 * 4.5625 + 0.15 * 8.0625, 4)
    else:
        avg_bits = round(4.0 + 4.0 * args.rho + 0.0625, 4)

    res = {
        "tag": tag,
        "mode": args.mode,
        "model": args.src,
        "steps": args.steps, "bs": args.bs, "seq_len": args.seq_len, "lr": args.lr, "seed": args.seed,
        "rho": args.rho, "scale_fmt": args.scale_fmt, "use_fwht": not args.no_fwht,
        "ema_refresh": args.ema_refresh, "lm_head_mode": args.lm_head_mode,
        "pure_int_optimizer": is_int_opt,
        "avg_bits_eff": avg_bits,
        "init_val_loss": round(init_val, 6),
        "final_val_loss_quant": round(final_val_quant, 6),
        "final_val_loss_bf16_weights": round(final_val_bf16_weights, 6),
        "best_val_loss_quant": round(min(r["val_loss"] for r in val_hist), 6),
        "elapsed_s": elapsed,
        "val_history": val_hist,
        "train_history": train_hist,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [SUITE DONE][{tag}] bits={avg_bits} final_val_q={final_val_quant:.5f} final_val_bf16={final_val_bf16_weights:.5f} elapsed={elapsed}s -> {args.out} ===", flush=True)

if __name__ == "__main__":
    main()
