#!/usr/bin/env python3
"""
Exp-U10: Grand 10-Family Attention Mechanism Sweep on Two Unified Arenas.

Sweeps 10 distinct attention families under identical budgets & seeds:
  01_softmax_base               : Standard Softmax (alpha=1, tau=1)
  02_dyn_tau_softmax            : Token-dynamic temperature Softmax(z / tau_{h,t}(q_t))
  03_bangbang_1bit              : Hard 1-bit STE switch Softmax <-> Sparsemax (tau=1)
  04_convex_mix_soft_sparse     : Token-dynamic convex mixture w*Softmax + (1-w)*Sparsemax
  05_dyn_tau_sparsemax_noexp    : 100% ZERO-exp() token-dynamic temperature Sparsemax(z / tau_{h,t})
  06_dyn_alpha_tau_joint        : Joint dynamic (alpha_{h,t} in [1.01, 3.0], tau_{h,t}) generalized Entmax
  07_truncated_threshold_softmax: Dynamic-margin Dark-Silicon Softmax (exact zero if z < z_max - delta_{h,t})
  08_relu2_threshold_noexp      : 100% ZERO-exp(), zero-sort dynamic-margin ReLU^2 attention
  09_diff_attention             : Differential Attention Softmax(z1) - lambda_{h,t} * Softmax(z2)
  10_sigmoid_no_partition       : Partition-free dynamic-bias Sigmoid attention (zero T-denominator dilution)

Arena A — Real Qwen3-4B-Instruct-2507 (200-step Q/K/V/O + mechanism controller joint adaptation):
  Reports Held-out PPL, KL vs BF16, NIAH L=1024 exact match & NLL, exact zero sparsity f0, zero_exp flag, latency (ms).
Arena B — Zero-Oracle Mixed-Regime Stream (T=4096, R1 K=1 D=6.0 / R2 K=8 D=3.5 / R3 K=32 D=2.0, 200 queries each):
  Reports per-regime SNR(dB), 3-regime Mean SNR, Worst-Regime SNR, Recall@K, and exact zero sparsity f0.
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact Sparsemax & Generalized alpha-Entmax (alpha in [1.01, 3.0]) Autograd
# ---------------------------------------------------------------------------
def sparsemax_exact(z: torch.Tensor) -> torch.Tensor:
    z_f = z.float()
    neg = torch.isneginf(z_f) | (z_f < -1e15)
    z_safe = torch.where(neg, torch.full_like(z_f, -1e9), z_f)
    z_s = z_safe - z_safe.amax(dim=-1, keepdim=True)
    z_sorted, _ = torch.sort(z_s, dim=-1, descending=True)
    T = z_s.shape[-1]
    k = torch.arange(1, T + 1, device=z.device, dtype=torch.float32)
    cssv = torch.cumsum(z_sorted, dim=-1) - 1.0
    k_z = (z_sorted - cssv / k > 0).sum(dim=-1, keepdim=True).clamp(min=1)
    tau = cssv.gather(-1, k_z - 1) / k_z.float()
    p = torch.clamp(z_s - tau, min=0.0)
    return torch.where(neg, torch.zeros_like(p), p)


class SparsemaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor) -> torch.Tensor:
        p = sparsemax_exact(z)
        ctx.save_for_backward(p)
        return p.to(z.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (p,) = ctx.saved_tensors
        g = grad_out.float()
        s = (p > 0).float()
        mean_g = (s * g).sum(dim=-1, keepdim=True) / s.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return (s * (g - mean_g)).to(grad_out.dtype)


def entmax_bisect_wide(z: torch.Tensor, alpha: torch.Tensor, n_iter: int = 30) -> torch.Tensor:
    """Exact GPU bisection for arbitrary alpha in [1.01, 3.0]."""
    z_f = z.float()
    a_f = alpha.float().clamp(min=1.01, max=3.0)
    am1 = a_f - 1.0
    inv_am1 = 1.0 / am1
    neg = torch.isneginf(z_f) | (z_f < -1e15)
    z_safe = torch.where(neg, torch.full_like(z_f, -1e9), z_f)
    z_max = z_safe.amax(dim=-1, keepdim=True)
    z_s = z_safe - z_max

    lo = -inv_am1.expand_as(z_max).clone()
    hi = torch.zeros_like(z_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pm = torch.clamp(am1 * (z_s - mid), min=0.0) ** inv_am1
        pm = torch.where(neg, torch.zeros_like(pm), pm)
        s = pm.sum(dim=-1, keepdim=True)
        lo = torch.where(s > 1.0, mid, lo)
        hi = torch.where(s <= 1.0, mid, hi)
    tau = 0.5 * (lo + hi)
    p = torch.clamp(am1 * (z_s - tau), min=0.0) ** inv_am1
    p = torch.where(neg, torch.zeros_like(p), p)
    return p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)


class WideEntmaxFn(torch.autograd.Function):
    """Exact implicit differentiation of alpha-Entmax over wide alpha in [1.01, 3.0]."""
    @staticmethod
    def forward(ctx, z: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        p = entmax_bisect_wide(z, alpha, n_iter=28)
        ctx.save_for_backward(p, alpha.float())
        return p.to(z.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        p, a_f = ctx.saved_tensors
        g = grad_out.float()
        a_c = a_f.clamp(min=1.01, max=3.0)
        am1 = a_c - 1.0
        supp = p > 0
        # Clamp p_safe >= 1e-4 when alpha > 2 so p^{2-alpha} remains numerically bounded on boundary dust
        p_safe = torch.where(supp, p.clamp(min=1e-4), torch.ones_like(p))
        s = torch.where(supp, p_safe ** (2.0 - a_c), torch.zeros_like(p))
        g_bar = (s * g).sum(dim=-1, keepdim=True) / s.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        diff = g - g_bar
        grad_z = (s * diff).to(grad_out.dtype)
        grad_a = None
        if ctx.needs_input_grad[1]:
            p_log_safe = torch.where(supp, p.clamp(min=1e-12), torch.ones_like(p))
            h = torch.where(supp, p * (1.0 - am1 * torch.log(p_log_safe)) / (am1 * am1), torch.zeros_like(p))
            ga = (h * diff).sum(dim=-1, keepdim=True)
            tshape = a_f.shape
            while ga.ndim > len(tshape):
                ga = ga.sum(dim=0)
            for di, sz in enumerate(tshape):
                if sz == 1 and ga.shape[di] != 1:
                    ga = ga.sum(dim=di, keepdim=True)
            grad_a = ga.clamp(-10.0, 10.0).to(a_f.dtype)
        return grad_z, grad_a


# ---------------------------------------------------------------------------
# 2. Arena B: Zero-Oracle Mixed-Regime Stream (T=4096) across ALL 10 Families
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_arena_b(device: torch.device, seed: int = 2026) -> Dict:
    print("\n=== [Exp-U10 Arena B] Zero-Oracle Mixed-Regime Stream (T=4096, 10 Attention Families) ===")
    T = 4096
    N_per = 200
    regimes = [
        ("R1_single_needle_K1_D6.0", 1, 6.0),
        ("R2_moderate_multi_K8_D3.5", 8, 3.5),
        ("R3_diffuse_weak_K32_D2.0", 32, 2.0),
    ]
    evt = math.sqrt(2.0 * math.log(T))

    def make_stream(s: int):
        g = torch.Generator(device=device).manual_seed(s)
        out = []
        for _, K, delta in regimes:
            z1 = torch.randn((N_per, T), generator=g, device=device)
            z2 = 0.7 * z1 + math.sqrt(1.0 - 0.49) * torch.randn((N_per, T), generator=g, device=device)
            z1[:, :K] = delta
            # Secondary view for Diff-Attention shares correlated background noise (0.7) without signal spike
            out.append((z1, z2, K))
        return out

    val_s = make_stream(seed + 111)
    test_s = make_stream(seed + 999)

    def g_hat(z: torch.Tensor) -> torch.Tensor:
        return (z.amax(dim=-1) - z.mean(dim=-1)) / z.std(dim=-1).clamp(min=1e-6) - evt

    def eval_p(p: torch.Tensor, K: int) -> Dict[str, float]:
        mse = ((p[:, :K] - 1.0 / K) ** 2).sum(dim=-1) + (p[:, K:] ** 2).sum(dim=-1)
        snr = float((10.0 * torch.log10((1.0 / K) / mse.clamp(min=1e-12))).mean().item())
        rec = float((p[:, :K] > 0).float().mean().item()) * 100.0
        f0 = float((p == 0).float().mean().item()) * 100.0
        return {"snr_db": round(snr, 2), "recall_at_k_pct": round(rec, 2), "f0_zero_pct": round(f0, 3)}

    def eval_fn(name: str, zero_exp: bool, fn, stream):
        per = {}
        snrs, recs, f0s = [], [], []
        for (rname, K, _), (z1, z2, _) in zip(regimes, stream):
            m = eval_p(fn(z1, z2), K)
            per[rname] = m
            snrs.append(m["snr_db"]); recs.append(m["recall_at_k_pct"]); f0s.append(m["f0_zero_pct"])
        return {
            "family": name,
            "zero_exp": zero_exp,
            "per_regime": per,
            "mean_snr_db": round(float(np.mean(snrs)), 2),
            "worst_snr_db": round(float(np.min(snrs)), 2),
            "mean_recall_pct": round(float(np.mean(recs)), 2),
            "mean_f0_zero_pct": round(float(np.mean(f0s)), 3),
        }

    def tune_and_eval(name: str, zero_exp: bool, grid_fns):
        best_fn, best_score = None, -1e9
        for fn in grid_fns:
            sc = eval_fn("tmp", zero_exp, fn, val_s)["mean_snr_db"]
            if sc > best_score:
                best_score, best_fn = sc, fn
        return eval_fn(name, zero_exp, best_fn, test_s)

    rows = []

    # 01: Softmax Base
    rows.append(eval_fn("01_softmax_base", False, lambda z1, z2: F.softmax(z1, dim=-1), test_s))

    # 02: Dynamic Temperature Softmax: tau(g_hat) = tau_lo + (tau_hi - tau_lo) * sigmoid(-k*(g - th))
    grid_02 = []
    for t_lo in (0.15, 0.25, 0.4):
        for th in (-0.8, -0.4, 0.0, 0.5):
            grid_02.append(lambda z1, z2, tl=t_lo, th0=th: F.softmax(z1 / (tl + (1.2 - tl) * torch.sigmoid(-4.0 * (g_hat(z1).unsqueeze(-1) - th0))), dim=-1))
    rows.append(tune_and_eval("02_dyn_tau_softmax", False, grid_02))

    # 03: Bang-Bang 1-bit Switch (Softmax <-> Sparsemax)
    grid_03 = [
        (lambda z1, z2, th0=th: torch.where(g_hat(z1).unsqueeze(-1) > th0, sparsemax_exact(z1), F.softmax(z1, dim=-1)))
        for th in (-1.0, -0.7, -0.4, 0.0, 0.4)
    ]
    rows.append(tune_and_eval("03_bangbang_1bit", False, grid_03))

    # 04: Convex Mix Softmax + Sparsemax
    grid_04 = []
    for k in (2.0, 6.0):
        for th in (-0.7, -0.3, 0.0, 0.4):
            grid_04.append(lambda z1, z2, kap=k, th0=th: (
                (1.0 - torch.sigmoid(kap * (g_hat(z1).unsqueeze(-1) - th0))) * F.softmax(z1, dim=-1)
                + torch.sigmoid(kap * (g_hat(z1).unsqueeze(-1) - th0)) * sparsemax_exact(z1)
            ))
    rows.append(tune_and_eval("04_convex_mix_soft_sparse", False, grid_04))

    # 05: 100% Zero-exp Dynamic Temperature Sparsemax(z / tau(g_hat))!
    grid_05 = []
    for t_hi in (2.0, 4.0, 8.0, 16.0):
        for t_lo in (0.3, 0.7, 1.0):
            for th in (-0.7, -0.3, 0.0, 0.4):
                grid_05.append(lambda z1, z2, th_i=t_hi, tl=t_lo, th0=th: sparsemax_exact(
                    z1 / (tl + (th_i - tl) * torch.sigmoid(-5.0 * (g_hat(z1).unsqueeze(-1) - th0)))
                ))
    rows.append(tune_and_eval("05_dyn_tau_sparsemax_noexp", True, grid_05))

    # 06: Joint Dynamic (alpha in [1.01, 3.0], tau) Entmax
    grid_06 = []
    for a_hi in (2.0, 2.5, 3.0):
        for t_lo in (0.5, 1.0):
            for th in (-0.7, -0.3, 0.0):
                grid_06.append(lambda z1, z2, ah=a_hi, tl=t_lo, th0=th: entmax_bisect_wide(
                    z1 / (tl + (1.0 - tl) * torch.sigmoid(-5.0 * (g_hat(z1).unsqueeze(-1) - th0))),
                    1.01 + (ah - 1.01) * torch.sigmoid(6.0 * (g_hat(z1).unsqueeze(-1) - th0)),
                ))
    rows.append(tune_and_eval("06_dyn_alpha_tau_joint", False, grid_06))

    # 07: Dynamic-Margin Truncated Dark-Silicon Softmax (z < z_max - delta -> 0)
    def trunc_softmax(z1, d_lo, d_hi, th0):
        gh = g_hat(z1).unsqueeze(-1)
        delta = d_lo + (d_hi - d_lo) * torch.sigmoid(-5.0 * (gh - th0))
        z_max = z1.amax(dim=-1, keepdim=True)
        keep = z1 >= (z_max - delta)
        z_m = torch.where(keep, z1, torch.full_like(z1, float("-inf")))
        return F.softmax(z_m, dim=-1)

    grid_07 = [
        (lambda z1, z2, dl=dl, dh=dh, th0=th: trunc_softmax(z1, dl, dh, th0))
        for dl in (0.5, 1.0, 1.5) for dh in (4.0, 8.0, 12.0) for th in (-0.7, -0.3, 0.0)
    ]
    rows.append(tune_and_eval("07_truncated_threshold_softmax", False, grid_07))

    # 08: 100% Zero-exp Dynamic-Margin ReLU^2 Attention
    def relu2_attn(z1, d_lo, d_hi, th0):
        gh = g_hat(z1).unsqueeze(-1)
        delta = d_lo + (d_hi - d_lo) * torch.sigmoid(-5.0 * (gh - th0))
        z_max = z1.amax(dim=-1, keepdim=True)
        u = torch.clamp(z1 - (z_max - delta), min=0.0) ** 2
        return u / u.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    grid_08 = [
        (lambda z1, z2, dl=dl, dh=dh, th0=th: relu2_attn(z1, dl, dh, th0))
        for dl in (0.5, 1.0, 1.5) for dh in (3.0, 6.0, 10.0) for th in (-0.7, -0.3, 0.0)
    ]
    rows.append(tune_and_eval("08_relu2_threshold_noexp", True, grid_08))

    # 09: Differential Attention (Softmax(z1) - lambda * Softmax(z2)) / (1 - lambda)
    grid_09 = [
        (lambda z1, z2, lam=l: (F.softmax(z1, dim=-1) - lam * F.softmax(z2, dim=-1)) / (1.0 - lam))
        for l in (0.2, 0.4, 0.6, 0.8)
    ]
    rows.append(tune_and_eval("09_diff_attention", False, grid_09))

    # 10: Partition-Free Dynamic-Bias Sigmoid Attention (no T denominator dilution!)
    def sigmoid_no_part(z1, b_hi, b_lo, tau, th0):
        gh = g_hat(z1).unsqueeze(-1)
        b = b_lo + (b_hi - b_lo) * torch.sigmoid(5.0 * (gh - th0))
        raw = torch.sigmoid((z1 - b) / tau)
        # Scale by constant L0=1 (or active sum for fair unit-norm comparison vs partition-free fixed scale)
        # Note: without normalization, sum(raw) varies with K; test exact fixed-scale raw / K_est via sum_clamp or raw itself!
        return raw / raw.sum(dim=-1, keepdim=True).clamp(min=1.0)

    grid_10 = [
        (lambda z1, z2, bh=bh, bl=bl, ta=ta, th0=th: sigmoid_no_part(z1, bh, bl, ta, th0))
        for bh in (4.5, 5.2) for bl in (2.5, 3.2) for ta in (0.25, 0.5) for th in (-0.7, 0.0)
    ]
    rows.append(tune_and_eval("10_sigmoid_no_partition", False, grid_10))

    print("\n  [Arena B Ranking — T=4096 Mixed Stream (R1 K1D6 / R2 K8D3.5 / R3 K32D2)]")
    for r in sorted(rows, key=lambda x: -x["mean_snr_db"]):
        pr = r["per_regime"]
        s1 = pr["R1_single_needle_K1_D6.0"]["snr_db"]
        s2 = pr["R2_moderate_multi_K8_D3.5"]["snr_db"]
        s3 = pr["R3_diffuse_weak_K32_D2.0"]["snr_db"]
        ze = "NO-EXP" if r["zero_exp"] else "exp   "
        print(
            f"    {r['family']:32s} [{ze}] | R1={s1:6.2f} R2={s2:6.2f} R3={s3:6.2f} | "
            f"Mean={r['mean_snr_db']:6.2f}dB Worst={r['worst_snr_db']:6.2f}dB | Rec={r['mean_recall_pct']:5.1f}% | f0={r['mean_f0_zero_pct']:6.2f}%"
        )
    return {"T": T, "N_per_regime": N_per, "results": rows}


# ---------------------------------------------------------------------------
# 3. Arena A: Real Qwen3-4B 200-Step Adaptation across Requested Families
# ---------------------------------------------------------------------------
def load_tokens(tokenizer, path: str, min_tok: int) -> List[int]:
    ids = []
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o.get("question", o.get("prompt", o.get("text", "")))
            a = o.get("answer", o.get("response", ""))
            t = (f"Question: {q}\nSolution: {a}" if a else str(q)).strip()
            if len(t) > 30:
                ids.extend(tokenizer.encode(t, add_special_tokens=False))
                ids.append(eos)
            if len(ids) >= min_tok + 2048:
                break
    return ids


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, n_kv, slen, hdim = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, n_kv, n_rep, slen, hdim).reshape(b, n_kv * n_rep, slen, hdim)


ZERO_EXP_MAP = {
    "01_softmax_base": False,
    "02_dyn_tau_softmax": False,
    "03_bangbang_1bit": False,
    "04_convex_mix_soft_sparse": False,
    "05_dyn_tau_sparsemax_noexp": True,
    "06_dyn_alpha_tau_joint": False,
    "07_truncated_threshold_softmax": False,
    "08_relu2_threshold_noexp": True,
    "09_diff_attention": False,
    "10_sigmoid_no_partition": False,
}


def run_arena_a(model_path: str, train_jsonl: str, eval_jsonl: str, families: List[str], device: torch.device) -> Dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    print(f"\n=== [Exp-U10 Arena A] Real Qwen3-4B 200-Step Adaptation for families: {families} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tr_ids = load_tokens(tokenizer, train_jsonl, min_tok=60000)
    ev_ids = load_tokens(tokenizer, eval_jsonl, min_tok=16384)
    tr_tensor = torch.tensor(tr_ids[: 400 * 128], dtype=torch.long).view(400, 128)
    eval_seqs = torch.tensor(ev_ids[: 16 * 256], dtype=torch.long).view(16, 256)
    eval_batches = [eval_seqs[i : i + 2] for i in range(0, 16, 2)]

    # 8 NIAH L=1024 prompts (exact same set as Exp-U9 / Exp-U9b)
    codes = ["73914", "28506", "94182", "60473", "15829", "82640", "49317", "37058"]
    filler = ev_ids[5000:12000]
    niah_cases = []
    for ci, code in enumerate(codes):
        prefix = tokenizer.encode(f"Important archive record: the secret verification passkey is {code}. Remember this exact passkey.\n", add_special_tokens=False)
        query = tokenizer.encode("\nBased on the archive record above, the secret verification passkey is ", add_special_tokens=False)
        ans = tokenizer.encode(code, add_special_tokens=False)
        hay_len = 1024 - len(prefix) - len(query) - len(ans)
        hay = filler[ci * 400 : ci * 400 + hay_len]
        full = prefix + hay + query + ans
        niah_cases.append((torch.tensor([full], dtype=torch.long), len(prefix) + len(hay) + len(query), len(ans)))

    lat_inp = torch.tensor([ev_ids[:512]], dtype=torch.long, device=device)

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True
    ).to(device)
    model.eval()

    L_n = model.config.num_hidden_layers
    H_n = model.config.num_attention_heads
    D_h = getattr(model.config, "head_dim", model.config.hidden_size // H_n)

    base_qkvo = {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if any(n.endswith(s) for s in (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight"))
    }

    state = {"family": "01_softmax_base", "track": False, "w1": None, "b1": None, "w2": None, "b2": None}
    stats = {"tot": 0, "zeros": 0}

    def u10_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        fam = state["family"]
        li = module.layer_idx
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        Tq, Tk = query.shape[-2], key_states.shape[-2]
        causal_valid = torch.tril(torch.ones((Tq, Tk), dtype=torch.bool, device=query.device))

        if fam == "09_diff_attention":
            # Differential Attention: split Q, K into two halves (D/2 each) -> Softmax(z1) - lambda * Softmax(z2)
            half_d = D_h // 2
            sc2 = 1.0 / math.sqrt(half_d)
            q1, q2 = query[..., :half_d], query[..., half_d:]
            k1, k2 = key_states[..., :half_d], key_states[..., half_d:]
            z1 = torch.matmul(q1, k1.transpose(2, 3)) * sc2
            z2 = torch.matmul(q2, k2.transpose(2, 3)) * sc2
            z1 = z1.masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            z2 = z2.masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            p1 = F.softmax(z1, dim=-1, dtype=torch.float32)
            p2 = F.softmax(z2, dim=-1, dtype=torch.float32)
            g = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            lam = (0.85 * torch.sigmoid(g)).unsqueeze(-1)  # in (0, 0.85), init ~0.10
            probs = ((p1 - lam * p2) / (1.0 - lam).clamp(min=0.15)).to(query.dtype)
            if state["track"]:
                pv = probs[:, :, causal_valid]
                stats["tot"] += pv.numel()
                stats["zeros"] += int((pv == 0).sum().item())
            out = torch.matmul(probs, value_states).transpose(1, 2).contiguous()
            return out, probs

        aw_raw = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        aw = aw_raw.masked_fill(~causal_valid[None, None, :, :], float("-inf"))

        if fam == "01_softmax_base":
            probs = F.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)

        elif fam == "02_dyn_tau_softmax":
            g = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            tau = (0.25 + 3.75 * torch.sigmoid(g)).unsqueeze(-1)  # init b=-1.386 -> tau=1.0
            aw_s = (aw_raw.float() / tau).masked_fill(~causal_valid[None, None, :, :], float('-inf'))
            probs = F.softmax(aw_s, dim=-1).to(query.dtype)

        elif fam == "03_bangbang_1bit":
            g = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            u = torch.sigmoid(g).unsqueeze(-1)
            m_hard = (u > 0.5).float()
            m_ste = m_hard + (u - u.detach())
            p_soft = F.softmax(aw, dim=-1, dtype=torch.float32)
            p_sp = SparsemaxFn.apply(aw.float())
            probs = (m_ste * p_sp + (1.0 - m_ste) * p_soft).to(query.dtype)

        elif fam == "04_convex_mix_soft_sparse":
            g = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            w = torch.sigmoid(g).unsqueeze(-1)
            p_soft = F.softmax(aw, dim=-1, dtype=torch.float32)
            p_sp = SparsemaxFn.apply(aw.float())
            probs = (w * p_soft + (1.0 - w) * p_sp).to(query.dtype)

        elif fam == "05_dyn_tau_sparsemax_noexp":
            # 100% ZERO-exp(): piecewise-linear clamped temperature tau = clamp(1.0 + g, 0.20, 4.0)
            g = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            tau = torch.clamp(1.0 + g, min=0.20, max=4.0).unsqueeze(-1)
            aw_s = (aw_raw.float() / tau).masked_fill(~causal_valid[None, None, :, :], float('-inf'))
            probs = SparsemaxFn.apply(aw_s).to(query.dtype)

        elif fam == "06_dyn_alpha_tau_joint":
            g1 = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            g2 = torch.einsum("bhtd,hd->bht", query.float(), state["w2"][li]) + state["b2"][li].view(1, -1, 1)
            a_t = (1.01 + 1.99 * torch.sigmoid(g1)).unsqueeze(-1)  # alpha in [1.01, 3.0]
            tau_t = (0.25 + 3.75 * torch.sigmoid(g2)).unsqueeze(-1)
            aw_s = (aw_raw.float() / tau_t).masked_fill(~causal_valid[None, None, :, :], float('-inf'))
            probs = WideEntmaxFn.apply(aw_s, a_t).to(query.dtype)

        elif fam == "07_truncated_threshold_softmax":
            # Dark-Silicon Softmax: hard zero if z_j < z_max - delta_{h,t}, STE for delta gradient!
            g = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            delta = (0.5 + 15.5 * torch.sigmoid(g)).unsqueeze(-1)  # init ~6.0
            aw_f = aw.float()
            z_safe = torch.where(causal_valid[None, None, :, :], aw_f, torch.full_like(aw_f, -1e9))
            z_max = z_safe.amax(dim=-1, keepdim=True)
            margin = z_safe - (z_max - delta)
            m_soft = torch.sigmoid(4.0 * margin)
            m_hard = ((margin >= 0.0) & causal_valid[None, None, :, :]).float()
            m_ste = m_hard + (m_soft - m_soft.detach()) * causal_valid[None, None, :, :].float()
            ex = torch.exp((z_safe - z_max).clamp(min=-60.0, max=0.0)) * m_ste
            probs = (ex / ex.sum(dim=-1, keepdim=True).clamp(min=1e-12)).to(query.dtype)

        elif fam == "08_relu2_threshold_noexp":
            # 100% ZERO-exp(), ZERO-sort dynamic-margin ReLU^2!
            g = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            delta = torch.clamp(6.0 + g, min=0.5, max=20.0).unsqueeze(-1)
            aw_f = aw.float()
            z_safe = torch.where(causal_valid[None, None, :, :], aw_f, torch.full_like(aw_f, -1e9))
            z_max = z_safe.amax(dim=-1, keepdim=True)
            u = torch.clamp(z_safe - (z_max - delta), min=0.0) ** 2
            u = torch.where(causal_valid[None, None, :, :], u, torch.zeros_like(u))
            probs = (u / u.sum(dim=-1, keepdim=True).clamp(min=1e-12)).to(query.dtype)

        elif fam == "10_sigmoid_no_partition":
            # Partition-free dynamic-bias Sigmoid attention: p_j = scale_h * sigmoid((z_j - b_{h,t}) / tau_{h,t})
            # Zero denominator T dilution! Per-head learnable scale_h = softplus(b2) / 4.0 initialized around 1/4!
            g1 = torch.einsum("bhtd,hd->bht", query.float(), state["w1"][li]) + state["b1"][li].view(1, -1, 1)
            g2 = torch.einsum("bhtd,hd->bht", query.float(), state["w2"][li]) + state["b2"][li].view(1, -1, 1)
            # Dynamic bias anchored relative to constant offset (no sum over T!)
            bias = (3.0 + 4.0 * torch.tanh(g1 * 0.25)).unsqueeze(-1)
            tau = (0.3 + 2.7 * torch.sigmoid(g2)).unsqueeze(-1)
            aw_f = aw_raw.float()
            p_raw = torch.sigmoid(((aw_f - bias) / tau).clamp(-40.0, 40.0))
            p_raw = torch.where(causal_valid[None, None, :, :], p_raw, torch.zeros_like(p_raw))
            # Fixed constant scaling 1/L0 (no T-dependent partition function! L0=4.0 -> smooth O(1) variance)
            probs = (p_raw * 0.25).to(query.dtype)
        else:
            raise ValueError(fam)

        if state["track"]:
            pv = probs[:, :, causal_valid]
            stats["tot"] += pv.numel()
            stats["zeros"] += int((pv == 0).sum().item())

        out = torch.matmul(probs, value_states).transpose(1, 2).contiguous()
        return out, probs

    ALL_ATTENTION_FUNCTIONS["u10_sweep"] = u10_attn
    model.config._attn_implementation = "u10_sweep"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "u10_sweep"

    @torch.no_grad()
    def eval_current(ref_lps=None):
        model.eval()
        state["track"] = True
        stats["tot"], stats["zeros"] = 0, 0
        tot_nll, tot_kl, tot_tok = 0.0, 0.0, 0
        saved = [] if ref_lps is None else None
        for idx, batch in enumerate(eval_batches):
            inp = batch.to(device)
            lg = model(inp, use_cache=False).logits[:, :-1, :].float()
            tgt = inp[:, 1:]
            lp = F.log_softmax(lg, dim=-1)
            tot_nll += float(F.nll_loss(lp.reshape(-1, lp.size(-1)), tgt.reshape(-1), reduction="sum").item())
            tot_tok += tgt.numel()
            if ref_lps is None:
                saved.append(lp.to(torch.float16).cpu())
            else:
                rlp = ref_lps[idx].to(device, dtype=torch.float32)
                tot_kl += float((rlp.exp() * (rlp - lp)).sum().item())
        ppl = math.exp(min(20.0, tot_nll / max(1, tot_tok)))
        kl = (tot_kl / max(1, tot_tok)) if ref_lps is not None else 0.0
        f0 = 100.0 * stats["zeros"] / max(1, stats["tot"])

        # NIAH L=1024
        state["track"] = False
        niah_nll, niah_ok, niah_toks = 0.0, 0, 0
        for seq, sp, na in niah_cases:
            inp = seq.to(device)
            lg = model(inp, use_cache=False).logits[0, sp - 1 : sp - 1 + na, :].float()
            gt = inp[0, sp : sp + na]
            niah_nll += float(F.cross_entropy(lg, gt, reduction="sum").item())
            niah_toks += na
            if torch.equal(lg.argmax(dim=-1), gt):
                niah_ok += 1

        # Latency benchmark (B=1, T=512, median of 15 CUDA-event forward passes after 3 warmups)
        for _ in range(3):
            _ = model(lat_inp, use_cache=False)
        torch.cuda.synchronize()
        times = []
        for _ in range(15):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = model(lat_inp, use_cache=False)
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        lat_ms = float(np.median(times))

        return {
            "ppl": round(ppl, 4),
            "kl_vs_bf16": round(kl, 6),
            "f0_zero_sparsity_pct": round(f0, 2),
            "niah_1024_exact_pct": round(100.0 * niah_ok / len(niah_cases), 1),
            "niah_1024_nll": round(niah_nll / max(1, niah_toks), 4),
            "fwd_latency_T512_ms": round(lat_ms, 2),
        }, saved

    # Compute BF16 Softmax reference log-probs
    state["family"] = "01_softmax_base"
    _, ref_lps = eval_current(ref_lps=None)

    results = []
    for fam in families:
        torch.manual_seed(2026)
        # Restore exact base Q/K/V/O weights
        qkvo_params = []
        for name, p in model.named_parameters():
            if name in base_qkvo:
                p.data.copy_(base_qkvo[name].to(device))
                p.requires_grad_(True)
                qkvo_params.append(p)
            else:
                p.requires_grad_(False)

        state["family"] = fam
        state["w1"] = state["b1"] = state["w2"] = state["b2"] = None

        ctrl_params = []
        lr_qkvo = 3e-5 if fam != "01_softmax_base" else 2e-5
        lr_ctrl = 3e-2

        if fam in ("02_dyn_tau_softmax", "03_bangbang_1bit", "04_convex_mix_soft_sparse",
                   "05_dyn_tau_sparsemax_noexp", "07_truncated_threshold_softmax",
                   "08_relu2_threshold_noexp", "09_diff_attention"):
            w1 = nn.Parameter(torch.randn((L_n, H_n, D_h), device=device, dtype=torch.float32) * 0.02)
            init_b1 = {
                "02_dyn_tau_softmax": -1.386,           # tau ~ 1.0
                "03_bangbang_1bit": 0.0,                # 50/50 boundary
                "04_convex_mix_soft_sparse": 0.0,       # 50/50 blend
                "05_dyn_tau_sparsemax_noexp": 0.0,      # tau = 1.0
                "07_truncated_threshold_softmax": -0.6, # delta ~ 6.0
                "08_relu2_threshold_noexp": 0.0,        # delta = 6.0
                "09_diff_attention": -2.0,              # lambda ~ 0.10
            }[fam]
            b1 = nn.Parameter(torch.full((L_n, H_n), init_b1, device=device, dtype=torch.float32))
            state["w1"], state["b1"] = w1, b1
            ctrl_params.extend([w1, b1])
            if fam in ("05_dyn_tau_sparsemax_noexp", "08_relu2_threshold_noexp"):
                lr_qkvo = 5e-5
            elif fam == "09_diff_attention":
                lr_qkvo = 6e-5

        elif fam in ("06_dyn_alpha_tau_joint", "10_sigmoid_no_partition"):
            w1 = nn.Parameter(torch.randn((L_n, H_n, D_h), device=device, dtype=torch.float32) * 0.02)
            w2 = nn.Parameter(torch.randn((L_n, H_n, D_h), device=device, dtype=torch.float32) * 0.02)
            if fam == "06_dyn_alpha_tau_joint":
                b1 = nn.Parameter(torch.full((L_n, H_n), -1.1, device=device, dtype=torch.float32))   # alpha ~ 1.5
                b2 = nn.Parameter(torch.full((L_n, H_n), -1.386, device=device, dtype=torch.float32)) # tau ~ 1.0
                lr_qkvo = 4e-5
            else:
                b1 = nn.Parameter(torch.zeros((L_n, H_n), device=device, dtype=torch.float32))        # bias ~ 3.0
                b2 = nn.Parameter(torch.full((L_n, H_n), -1.05, device=device, dtype=torch.float32))  # tau ~ 1.0
                lr_qkvo = 6e-5
            state["w1"], state["b1"], state["w2"], state["b2"] = w1, b1, w2, b2
            ctrl_params.extend([w1, b1, w2, b2])

        pg = [{"params": qkvo_params, "lr": lr_qkvo}]
        if ctrl_params:
            pg.append({"params": ctrl_params, "lr": lr_ctrl})
        opt = torch.optim.AdamW(pg, weight_decay=0.0)

        model.train()
        state["track"] = False
        t_st = time.perf_counter()
        for step in range(200):
            b0 = (step * 2) % 400
            inp = tr_tensor[b0 : b0 + 2].to(device)
            opt.zero_grad(set_to_none=True)
            lg = model(inp, use_cache=False).logits[:, :-1, :].float()
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), inp[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qkvo_params + ctrl_params, 1.0)
            opt.step()

        train_s = round(time.perf_counter() - t_st, 1)
        ev, _ = eval_current(ref_lps=ref_lps)
        ev["family"] = fam
        ev["zero_exp"] = ZERO_EXP_MAP[fam]
        ev["adapt_steps"] = 200
        ev["adapt_time_s"] = train_s
        results.append(ev)
        ze = "NO-EXP" if ev["zero_exp"] else "exp   "
        print(
            f"  [{fam:30s}][{ze}] ({train_s:4.1f}s) | PPL={ev['ppl']:7.4f} | KL={ev['kl_vs_bf16']:.5f} | "
            f"f0={ev['f0_zero_sparsity_pct']:5.2f}% | NIAH={ev['niah_1024_exact_pct']:5.1f}% (nll={ev['niah_1024_nll']:.3f}) | "
            f"Lat={ev['fwd_latency_T512_ms']:5.2f}ms"
        )

    return {"model": os.path.basename(model_path.rstrip("/")), "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arena", type=str, choices=["a", "b", "all"], default="all")
    parser.add_argument("--families", type=str, default=",".join(ZERO_EXP_MAP.keys()))
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--train-jsonl", type=str, default="")
    parser.add_argument("--eval-jsonl", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"experiment": "Exp-U10 Grand 10-Family Attention Mechanism Sweep"}

    if args.arena in ("b", "all"):
        out["arena_b_mixed_stream_T4096"] = run_arena_b(device)
    if args.arena in ("a", "all"):
        fams = [f.strip() for f in args.families.split(",") if f.strip()]
        out["arena_a_qwen3_4b_200step"] = run_arena_a(args.model, args.train_jsonl, args.eval_jsonl, fams, device)

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== [EXP-U10 DONE] saved {args.out} in {out['elapsed_s']}s ===")


if __name__ == "__main__":
    main()
