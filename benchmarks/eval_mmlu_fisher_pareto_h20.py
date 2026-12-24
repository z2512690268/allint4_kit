#!/usr/bin/env python3
"""
H20 Exact Diagonal Fisher Calibration & End-to-End Fisher-Water-Filling T1/T2 Sweep
on Full MMLU (14,042 paired questions) across 6 Open LLMs.

Directly tests Term 2 + Term 3 of the Three-Term First-Principles Master Law:
  1. Computes exact per-sample 4-class ABCD diagonal Fisher F_l on N_cal stratified MMLU prompts
     (disjoint from the held-out N - N_cal evaluation split, while also reporting full 14,042
      for apples-to-apples comparison against Domain 15 act_weighted heuristic).
  2. Pre-registers zero-free-parameter KL(rho) and Flip(rho) predictions BEFORE running
     quantized evaluation, plus exact Jensen water-filling gain Delta_b_alloc = 0.5*log2(lam_a/lam_g).
  3. Promotes layers in exact KKT Fisher marginal order (Delta_KL_l / n_l) across the identical
     7-point rho grid {0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00} and identical Hadamard T1/T2
     quantizer as Domain 15.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_MODEL_ROOT = os.environ.get("ALLINT4_MODEL_ROOT", "./models")
DEFAULT_DATASET_PATH = os.environ.get("ALLINT4_MMLU_JSONL", "./mmlu_test_14042.jsonl.gz")
CHOICE_LETTERS = ("A", "B", "C", "D")
INT4_QMAX = 7  # Identical to Domain 15 eval_mmlu_bstar_pareto_h20.py for exact apples-to-apples A/B


def log_softmax_fp64(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def kl_abcd_fp64(logits_ref: np.ndarray, logits_q: np.ndarray) -> np.ndarray:
    log_p = log_softmax_fp64(logits_ref)
    log_q = log_softmax_fp64(logits_q)
    return np.maximum(np.sum(np.exp(log_p) * (log_p - log_q), axis=-1), 0.0)


def exact_mcnemar_two_sided_p(n10: int, n01: int) -> float:
    m = int(n10) + int(n01)
    if m == 0:
        return 1.0
    k = min(int(n10), int(n01))
    if 2 * k == m:
        return 1.0
    log_half = -math.log(2.0)
    log_m_fact = math.lgamma(m + 1)
    log_terms = [
        log_m_fact - math.lgamma(j + 1) - math.lgamma(m - j + 1) + m * log_half
        for j in range(k + 1)
    ]
    m_lt = max(log_terms)
    tail = math.exp(m_lt) * sum(math.exp(lt - m_lt) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    n11: int, n10: int, n01: int, n00_same: int, n00_diff: int,
    n_iters: int = 2000, seed: int = 42,
) -> Dict[str, List[float]]:
    counts = np.array([n11, n10, n01, n00_same, n00_diff], dtype=np.int64)
    n_tot = int(counts.sum())
    if n_tot == 0:
        return {k: [0.0, 0.0] for k in ("delta_acc_ci95", "retention_ci95", "flips_corr_ci95", "flips_pred_ci95")}
    draws = np.random.default_rng(seed).multinomial(n_tot, counts / float(n_tot), size=n_iters).astype(np.float64)
    d11, d10, d01, d00_diff = draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 4]
    delta_acc = (d01 - d10) / float(n_tot)
    ret = d11 / np.maximum(d11 + d10, 1.0)
    f_corr = (d10 + d01) / float(n_tot)
    f_pred = (d10 + d01 + d00_diff) / float(n_tot)
    return {
        "delta_acc_ci95": [float(np.percentile(delta_acc, 2.5)), float(np.percentile(delta_acc, 97.5))],
        "retention_ci95": [float(np.percentile(ret, 2.5)), float(np.percentile(ret, 97.5))],
        "flips_corr_ci95": [float(np.percentile(f_corr, 2.5)), float(np.percentile(f_corr, 97.5))],
        "flips_pred_ci95": [float(np.percentile(f_pred, 2.5)), float(np.percentile(f_pred, 97.5))],
    }


def analyze_bf16_margin_geometry(logits_bf16: np.ndarray, answers: np.ndarray) -> Dict[str, Any]:
    z = np.asarray(logits_bf16, dtype=np.float64)
    y = np.asarray(answers, dtype=np.int64)
    n = z.shape[0]
    p = np.exp(log_softmax_fp64(z))
    order = np.argsort(z, axis=1)
    top1, top2 = order[:, -1], order[:, -2]
    delta = np.maximum(z[np.arange(n), top1] - z[np.arange(n), top2], 0.0)
    g_bar = float(np.mean(1.0 - np.sum(p * p, axis=1)))

    iqr = float(np.percentile(delta, 75) - np.percentile(delta, 25))
    std_d = float(np.std(delta))
    scale_est = min(std_d, iqr / 1.349) if iqr > 1e-8 else max(std_d, 1e-3)
    h_kde = min(max(0.05, 0.9 * scale_est * (n ** -0.2)), 0.35)
    p_delta_0_kde = float(
        (2.0 / (n * h_kde)) * np.sum(np.exp(-0.5 * (delta / h_kde) ** 2) / math.sqrt(2.0 * math.pi))
    )

    h_tie = 0.25
    near_mask = delta < h_tie
    if int(np.sum(near_mask)) < 200:
        h_tie = float(np.quantile(delta, min(0.10, 200.0 / max(n, 1))))
        near_mask = delta <= h_tie
    y_in_top2 = (top1 == y) | (top2 == y)
    rho_tie = float(np.mean(y_in_top2[near_mask])) if np.any(near_mask) else 0.5

    kappa_pred_th = math.sqrt(2.0 / (math.pi * max(g_bar, 1e-12))) * p_delta_0_kde
    kappa_corr_th = rho_tie * kappa_pred_th
    return {
        "n_samples": int(n),
        "bf16_acc": float(np.mean(top1 == y)),
        "gini_mean": g_bar,
        "p_delta_0_reflected_kde": p_delta_0_kde,
        "kde_bandwidth": float(h_kde),
        "rho_tie": rho_tie,
        "kappa_pred_theory": float(kappa_pred_th),
        "kappa_corr_theory": float(kappa_corr_th),
    }


def compute_paired_metrics(
    logits_ref: np.ndarray, logits_q: np.ndarray, answers: np.ndarray,
    bootstrap_iters: int = 2000, seed: int = 42,
) -> Dict[str, Any]:
    y = np.asarray(answers, dtype=np.int64)
    n = int(y.shape[0])
    pred_ref, pred_q = np.argmax(logits_ref, axis=1), np.argmax(logits_q, axis=1)
    c_ref, c_q = (pred_ref == y), (pred_q == y)

    n11 = int(np.sum(c_ref & c_q))
    n10 = int(np.sum(c_ref & (~c_q)))
    n01 = int(np.sum((~c_ref) & c_q))
    n00 = (~c_ref) & (~c_q)
    n00_same = int(np.sum(n00 & (pred_q == pred_ref)))
    n00_diff = int(np.sum(n00 & (pred_q != pred_ref)))

    acc_ref, acc_q = float(n11 + n10) / n, float(n11 + n01) / n
    delta_acc = acc_q - acc_ref
    retention = float(n11) / max(n11 + n10, 1)
    flips_corr = float(n10 + n01) / n
    flips_pred = float(n10 + n01 + n00_diff) / n

    kl_vec = kl_abcd_fp64(logits_ref, logits_q)
    mcnemar_p = exact_mcnemar_two_sided_p(n10, n01)
    ci = paired_bootstrap_ci(n11, n10, n01, n00_same, n00_diff, n_iters=bootstrap_iters, seed=seed)

    return {
        "n_samples": n,
        "acc_bf16": acc_ref,
        "acc": acc_q,
        "delta_acc": delta_acc,
        "delta_acc_pp": delta_acc * 100.0,
        "delta_acc_ci95_pp": [ci["delta_acc_ci95"][0] * 100.0, ci["delta_acc_ci95"][1] * 100.0],
        "mcnemar_p": mcnemar_p,
        "retention": retention,
        "flips": flips_corr,
        "flips_corr": flips_corr,
        "flips_pred": flips_pred,
        "counts": {"n11": n11, "n10": n10, "n01": n01, "n00_same": n00_same, "n00_diff": n00_diff},
        "kl_abcd_fp64": {
            "mean": float(np.mean(kl_vec)),
            "median": float(np.median(kl_vec)),
            "p95": float(np.percentile(kl_vec, 95)),
            "p99": float(np.percentile(kl_vec, 99)),
        },
    }


def compute_r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt, yp = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return (1.0 if ss_res <= 1e-18 else 0.0) if ss_tot <= 1e-18 else (1.0 - ss_res / ss_tot)


def fit_loglog_power_law(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xv, yv = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mask = (xv > 0.0) & (yv > 0.0)
    if int(np.sum(mask)) < 2:
        return {"prefactor": float("nan"), "exponent": float("nan"), "r2_log": float("nan")}
    lx, ly = np.log(xv[mask]), np.log(yv[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    return {
        "prefactor": float(math.exp(float(intercept))),
        "exponent": float(slope),
        "r2_log": compute_r2(ly, intercept + slope * lx),
    }


def build_hadamard_matrix_np(n: int = 128) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(n))).astype(np.float32)


def quantize_weight_hadamard_slices(
    weight: torch.Tensor, hadamard_mat: torch.Tensor, num_slices: int, group_size: int = 128,
) -> torch.Tensor:
    assert num_slices in (1, 2)
    orig_dtype, orig_shape = weight.dtype, weight.shape
    w = weight.detach().to(dtype=torch.float32)
    if w.ndim != 2:
        w = w.reshape(-1, orig_shape[-1])
    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        w = F.pad(w, (0, pad), mode="constant", value=0.0)
    cols_pad = cols + pad
    w_rot = torch.matmul(w.view(rows, cols_pad // group_size, group_size), hadamard_mat)

    s1 = w_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / float(INT4_QMAX)
    w_hat_rot = torch.round(w_rot / s1).clamp(-INT4_QMAX, INT4_QMAX) * s1
    if num_slices == 2:
        res = w_rot - w_hat_rot
        s2 = res.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / float(INT4_QMAX)
        w_hat_rot = w_hat_rot + torch.round(res / s2).clamp(-INT4_QMAX, INT4_QMAX) * s2

    w_hat = torch.matmul(w_hat_rot, hadamard_mat).view(rows, cols_pad)
    if pad > 0:
        w_hat = w_hat[:, :cols]
    return w_hat.reshape(orig_shape).to(dtype=orig_dtype)


def load_mmlu_jsonl_gz(path: str, max_samples: int = 0) -> List[Dict[str, Any]]:
    opener = gzip.open if path.endswith(".gz") else open
    items: List[Dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_samples > 0 and idx >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ans = obj["answer"]
            ans_int = CHOICE_LETTERS.index(ans.strip().upper()) if isinstance(ans, str) else int(ans)
            items.append({
                "subject": str(obj.get("subject", "general")).replace("_", " "),
                "question": str(obj["question"]),
                "choices": [str(c) for c in obj["choices"]],
                "answer": ans_int,
            })
    return items


def resolve_choice_token_ids(tokenizer: Any) -> Tuple[List[int], str]:
    for suffix, tokens in (("Answer:", [" A", " B", " C", " D"]), ("Answer: ", ["A", "B", "C", "D"])):
        ids = [tokenizer.encode(t, add_special_tokens=False) for t in tokens]
        if all(len(x) == 1 for x in ids):
            flat = [x[0] for x in ids]
            if len(set(flat)) == 4:
                return flat, suffix
    return [tokenizer.encode(t, add_special_tokens=False)[-1] for t in ("A", "B", "C", "D")], "Answer: "


def format_mmlu_prompts(items: Sequence[Dict[str, Any]], suffix: str) -> List[str]:
    return [
        f"The following are multiple choice questions (with answers) about {it['subject']}.\n\n"
        f"{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\n"
        f"C. {it['choices'][2]}\nD. {it['choices'][3]}\n{suffix}"
        for it in items
    ]


@torch.no_grad()
def evaluate_abcd_logits(
    model: Any, tokenizer: Any, prompts: Sequence[str], choice_ids: Sequence[int],
    batch_size: int, device: torch.device, desc: str = "",
) -> np.ndarray:
    n = len(prompts)
    out = np.empty((n, 4), dtype=np.float64)
    choice_t = torch.tensor(choice_ids, dtype=torch.long, device=device)
    t0 = time.time()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc = tokenizer(list(prompts[start:end]), return_tensors="pt", padding=True, truncation=True, max_length=4096)
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)
        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        last_pos = attn_mask.sum(dim=1) - 1
        abcd = logits[torch.arange(logits.size(0), device=device), last_pos, :].index_select(-1, choice_t)
        out[start:end] = abcd.to(dtype=torch.float64).cpu().numpy()
        if (start // batch_size) % 100 == 0 or end == n:
            el = time.time() - t0
            print(f"  [{desc}] {end}/{n} ({100.0*end/n:5.1f}%) | {end/max(el,1e-6):6.1f} q/s | {el:5.1f}s", flush=True)
    return out


def discover_model_modules(
    model: Any,
) -> Tuple[List[Tuple[str, nn.Module]], List[Tuple[str, nn.Linear]], Dict[str, Any]]:
    in_emb, out_emb = model.get_input_embeddings(), model.get_output_embeddings()
    special_ptrs, special_modules = set(), []
    if in_emb is not None and getattr(in_emb, "weight", None) is not None:
        special_ptrs.add(in_emb.weight.data_ptr())
        special_modules.append(("embed_tokens", in_emb))
    if out_emb is not None and getattr(out_emb, "weight", None) is not None:
        if out_emb.weight.data_ptr() not in special_ptrs:
            special_ptrs.add(out_emb.weight.data_ptr())
            special_modules.append(("lm_head", out_emb))

    linear_layers, linear_ptrs = [], set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            ptr = mod.weight.data_ptr()
            if ptr not in special_ptrs and ptr not in linear_ptrs:
                linear_ptrs.add(ptr)
                linear_layers.append((name, mod))

    counted = set(special_ptrs) | set(linear_ptrs)
    other_params = 0
    for p in model.parameters():
        if p.data_ptr() not in counted:
            counted.add(p.data_ptr())
            other_params += int(p.numel())

    sp_n = sum(int(m.weight.numel()) for _, m in special_modules)
    lin_n = sum(int(m.weight.numel()) for _, m in linear_layers)
    accounting = {
        "n_special_modules": len(special_modules),
        "n_linear_layers": len(linear_layers),
        "special_params": sp_n,
        "linear_params": lin_n,
        "other_bf16_params": other_params,
        "total_unique_params": sp_n + lin_n + other_params,
    }
    return special_modules, linear_layers, accounting


def compute_exact_bitwidth(
    special_modules: Sequence[Tuple[str, nn.Module]],
    linear_layers: Sequence[Tuple[str, nn.Linear]],
    t2_layer_names: set, other_bf16_params: int, group_size: int = 128,
) -> Dict[str, float]:
    def n_groups(t: torch.Tensor) -> int:
        return int(t.numel() // t.shape[-1]) * ((int(t.shape[-1]) + group_size - 1) // group_size)

    tot_p = int(other_bf16_params)
    bits_fp16 = float(other_bf16_params * 16)
    bits_e8m0 = float(other_bf16_params * 16)
    lin_tot, lin_t2 = 0, 0

    for _, mod in special_modules:
        n, g = int(mod.weight.numel()), n_groups(mod.weight)
        tot_p += n
        bits_fp16 += 8.0 * n + 32.0 * g
        bits_e8m0 += 8.0 * n + 16.0 * g
    for name, mod in linear_layers:
        n, g = int(mod.weight.numel()), n_groups(mod.weight)
        tot_p += n
        lin_tot += n
        if name in t2_layer_names:
            lin_t2 += n
            bits_fp16 += 8.0 * n + 32.0 * g
            bits_e8m0 += 8.0 * n + 16.0 * g
        else:
            bits_fp16 += 4.0 * n + 16.0 * g
            bits_e8m0 += 4.0 * n + 8.0 * g

    b_fp16, b_e8m0 = bits_fp16 / float(tot_p), bits_e8m0 / float(tot_p)
    return {
        "b_eff": b_fp16,
        "b_eff_e8m0_scale": b_e8m0,
        "compression_ratio_vs_bf16": 16.0 / b_fp16,
        "param_fraction_t2_linear": float(lin_t2) / max(lin_tot, 1),
    }


def compute_exact_diagonal_fisher(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    choice_ids: Sequence[int],
    special_modules: Sequence[Tuple[str, nn.Module]],
    linear_layers: Sequence[Tuple[str, nn.Linear]],
    hadamard_gpu: torch.Tensor,
    group_size: int,
    calib_indices: Sequence[int],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, Any]], float]:
    """
    Exact per-sample 4-class ABCD diagonal Fisher calibration (GPU-accumulated, zero sync per layer):
      F_{l,ij} = (1 / N_cal) * sum_{n in Cal} sum_{k=0..3} P_0(k | x_n) * (d log P_0(k|x_n) / dW_{l,ij})^2
    """
    t0 = time.time()
    cpu_master: Dict[str, torch.Tensor] = {}
    diff_sq_t1: Dict[str, torch.Tensor] = {}
    diff_sq_t2: Dict[str, torch.Tensor] = {}
    amax_sq_grp: Dict[str, torch.Tensor] = {}
    diff_sq_sp_t2: Dict[str, torch.Tensor] = {}

    print(f"[Fisher] Precomputing T1/T2 residuals for {len(linear_layers)} linear + {len(special_modules)} special modules...", flush=True)
    with torch.no_grad():
        for sname, smod in special_modules:
            w_bf16 = smod.weight.data
            w_fp32 = w_bf16.detach().to(dtype=torch.float32)
            w_t2 = quantize_weight_hadamard_slices(w_bf16, hadamard_gpu, 2, group_size).to(dtype=torch.float32)
            diff_sq_sp_t2[sname] = (w_fp32 - w_t2).square().to(dtype=torch.bfloat16)
            del w_fp32, w_t2
        for name, mod in linear_layers:
            w_bf16 = mod.weight.data
            cpu_master[name] = w_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            w_fp32 = w_bf16.detach().to(dtype=torch.float32)
            w_t1 = quantize_weight_hadamard_slices(w_bf16, hadamard_gpu, 1, group_size).to(dtype=torch.float32)
            w_t2 = quantize_weight_hadamard_slices(w_bf16, hadamard_gpu, 2, group_size).to(dtype=torch.float32)
            diff_sq_t1[name] = (w_fp32 - w_t1).square().to(dtype=torch.bfloat16)
            diff_sq_t2[name] = (w_fp32 - w_t2).square().to(dtype=torch.bfloat16)
            rows, cols = w_fp32.shape
            pad = (group_size - (cols % group_size)) % group_size
            w_p = F.pad(w_fp32, (0, pad)) if pad > 0 else w_fp32
            w_rot = torch.matmul(w_p.view(rows, (cols + pad) // group_size, group_size), hadamard_gpu)
            amax_sq_grp[name] = w_rot.abs().amax(dim=-1).square().to(dtype=torch.float32)
            del w_fp32, w_t1, w_t2, w_p, w_rot
    torch.cuda.empty_cache()

    target_ptrs = {mod.weight.data_ptr() for _, mod in linear_layers} | {smod.weight.data_ptr() for _, smod in special_modules}
    for p in model.parameters():
        p.requires_grad_(p.data_ptr() in target_ptrs)

    kl_t1_acc = {name: torch.zeros((), dtype=torch.float64, device=device) for name, _ in linear_layers}
    kl_t2_acc = {name: torch.zeros((), dtype=torch.float64, device=device) for name, _ in linear_layers}
    f_trace_acc = {name: torch.zeros((), dtype=torch.float64, device=device) for name, _ in linear_layers}
    lam_th_acc = {name: torch.zeros((), dtype=torch.float64, device=device) for name, _ in linear_layers}
    kl_sp_t2_acc = torch.zeros((), dtype=torch.float64, device=device)

    n_cal = len(calib_indices)
    choice_t = torch.tensor(choice_ids, dtype=torch.long, device=device)
    print(f"[Fisher] Running exact per-sample 4-class ABCD Fisher over N_cal={n_cal} stratified prompts...", flush=True)

    for step_i, idx in enumerate(calib_indices):
        enc = tokenizer([prompts[idx]], return_tensors="pt", truncation=True, max_length=4096)
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)

        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        last_pos = int(attn_mask.sum().item()) - 1
        abcd = logits[0, last_pos, :].index_select(0, choice_t).float()
        log_p = F.log_softmax(abcd, dim=-1)
        p_probs = log_p.exp().detach().cpu().numpy()

        active_ks = [k for k in range(4) if p_probs[k] >= 1e-6]
        for j_pos, k in enumerate(active_ks):
            model.zero_grad(set_to_none=True)
            log_p[k].backward(retain_graph=(j_pos < len(active_ks) - 1))
            wk = float(p_probs[k]) / float(n_cal)
            with torch.no_grad():
                for sname, smod in special_modules:
                    gs = smod.weight.grad
                    if gs is not None:
                        kl_sp_t2_acc += (0.5 * wk) * torch.sum(gs.float().square() * diff_sq_sp_t2[sname].float(), dtype=torch.float64)
                        smod.weight.grad = None
                for name, mod in linear_layers:
                    g = mod.weight.grad
                    if g is None:
                        continue
                    g2 = g.float().square()
                    kl_t1_acc[name] += (0.5 * wk) * torch.sum(g2 * diff_sq_t1[name].float(), dtype=torch.float64)
                    kl_t2_acc[name] += (0.5 * wk) * torch.sum(g2 * diff_sq_t2[name].float(), dtype=torch.float64)
                    f_trace_acc[name] += wk * torch.sum(g2, dtype=torch.float64)
                    rows, cols = g2.shape
                    pad = (group_size - (cols % group_size)) % group_size
                    g2_p = F.pad(g2, (0, pad)) if pad > 0 else g2
                    g2_grp_sum = g2_p.view(rows, (cols + pad) // group_size, group_size).sum(dim=-1)
                    lam_th_acc[name] += (0.5 * wk / 3.0) * torch.sum(g2_grp_sum * amax_sq_grp[name], dtype=torch.float64)
                    mod.weight.grad = None
        del logits, abcd, log_p
        if (step_i + 1) % 32 == 0 or (step_i + 1) == n_cal:
            torch.cuda.synchronize(device)
            el = time.time() - t0
            print(f"  [Fisher] {step_i+1}/{n_cal} ({100.0*(step_i+1)/n_cal:5.1f}%) | {(step_i+1)/max(el,1e-6):.2f} q/s | {el:.1f}s", flush=True)

    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(False)
    kl_special_t2 = float(kl_sp_t2_acc.item())
    records: List[Dict[str, Any]] = []
    for idx, (name, mod) in enumerate(linear_layers):
        numel = int(mod.weight.numel())
        kl1 = float(kl_t1_acc[name].item())
        kl2 = float(kl_t2_acc[name].item())
        kl_gain = max(kl1 - kl2, 0.0)
        lam_v = float(lam_th_acc[name].item())
        records.append({
            "name": name,
            "index": idx,
            "shape": list(mod.weight.shape),
            "numel": numel,
            "fisher_trace": float(f_trace_acc[name].item()),
            "fisher_kl_t1": kl1,
            "fisher_kl_t2": kl2,
            "fisher_kl_gain": kl_gain,
            "fisher_kl_gain_per_param": kl_gain / float(numel),
            "lambda_th": lam_v,
            "lambda_th_per_param": lam_v / float(numel),
        })
    del diff_sq_t1, diff_sq_t2, amax_sq_grp, diff_sq_sp_t2, kl_t1_acc, kl_t2_acc, f_trace_acc, lam_th_acc
    torch.cuda.empty_cache()
    return cpu_master, records, kl_special_t2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="H20 Exact-Fisher 6-LLM MMLU 14,042 Sweep")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--rhos", type=str, default="0.0,0.10,0.20,0.35,0.50,0.70,1.00")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-calib", type=int, default=256)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--bootstrap-iters", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=0)
    return p.parse_args()


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    t0 = time.time()
    model_path = args.model if os.path.isdir(args.model) else os.path.join(DEFAULT_MODEL_ROOT, args.model)
    rhos = sorted({float(r.strip()) for r in args.rhos.split(",") if r.strip()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] model={model_path} | device={device} | rhos={rhos} | n_calib={args.n_calib}", flush=True)

    items = load_mmlu_jsonl_gz(args.dataset, max_samples=args.max_samples)
    answers = np.array([it["answer"] for it in items], dtype=np.int64)
    n_total = len(items)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    choice_ids, suffix = resolve_choice_token_ids(tokenizer)
    prompts = format_mmlu_prompts(items, suffix=suffix)

    # Stratified calibration indices evenly spaced across all 57 subjects
    n_cal = min(args.n_calib, max(1, n_total // 2))
    calib_indices = np.linspace(0, n_total - 1, n_cal, dtype=int).tolist()
    calib_set = set(calib_indices)
    heldout_mask = np.array([i not in calib_set for i in range(n_total)], dtype=bool)
    print(f"[Split] total={n_total} | calib={len(calib_indices)} | strictly_heldout={int(heldout_mask.sum())}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device)
    model.eval()
    special_modules, linear_layers, accounting = discover_model_modules(model)
    name_to_mod = dict(linear_layers)

    # 1. BF16 baseline logits
    logits_bf16 = evaluate_abcd_logits(model, tokenizer, prompts, choice_ids, args.batch_size, device, "BF16")
    bf16_geo_full = analyze_bf16_margin_geometry(logits_bf16, answers)
    bf16_geo_held = analyze_bf16_margin_geometry(logits_bf16[heldout_mask], answers[heldout_mask])
    print(f"[BF16] Full Acc={bf16_geo_full['bf16_acc']*100:.2f}% | kappa_corr_th={bf16_geo_full['kappa_corr_theory']:.4f}", flush=True)

    # 2. Exact Diagonal Fisher calibration (pure BF16 + N_cal prompts, ZERO quantized evals!)
    hadamard_gpu = torch.from_numpy(build_hadamard_matrix_np(args.group_size)).to(device=device, dtype=torch.float32)
    cpu_master, records, kl_special_t2 = compute_exact_diagonal_fisher(
        model, tokenizer, prompts, choice_ids, special_modules, linear_layers, hadamard_gpu, args.group_size, calib_indices, device,
    )

    # Compute exact Jensen water-filling gain Delta_b_alloc = 0.5*log2(lam_arith / lam_geom)
    lam_arr = np.array([max(r["lambda_th"], 1e-30) for r in records], dtype=np.float64)
    n_arr = np.array([r["numel"] for r in records], dtype=np.float64)
    n_lin_tot = float(n_arr.sum())
    lam_arith = float(lam_arr.sum() / n_lin_tot)
    lam_geom = float(np.exp(np.sum(n_arr * np.log(lam_arr / n_arr)) / n_lin_tot))
    jensen_gain_bits = 0.5 * math.log2(max(lam_arith / max(lam_geom, 1e-30), 1.0))

    kl1_arr = np.array([max(r["fisher_kl_t1"], 1e-30) for r in records], dtype=np.float64)
    kl1_arith = float(kl1_arr.sum() / n_lin_tot)
    kl1_geom = float(np.exp(np.sum(n_arr * np.log(kl1_arr / n_arr)) / n_lin_tot))
    jensen_gain_emp_bits = 0.5 * math.log2(max(kl1_arith / max(kl1_geom, 1e-30), 1.0))
    total_fisher_kl_t1 = float(sum(r["fisher_kl_t1"] for r in records)) + kl_special_t2
    total_fisher_kl_t2 = float(sum(r["fisher_kl_t2"] for r in records)) + kl_special_t2
    print(
        f"[Fisher Summary] total_kl_t1_pred={total_fisher_kl_t1:.5f} | total_kl_t2_pred={total_fisher_kl_t2:.6f} (sp_t2={kl_special_t2:.6f}) | "
        f"Jensen Delta_b_alloc={jensen_gain_bits:.3f}b (emp={jensen_gain_emp_bits:.3f}b) | "
        f"layer KL/param ratio={max(r['fisher_kl_gain_per_param'] for r in records)/max(min(r['fisher_kl_gain_per_param'] for r in records),1e-30):.1f}x",
        flush=True,
    )

    # 3. Quantize embed/lm_head to T2 and all linear layers to T1
    with torch.no_grad():
        for _, mod in special_modules:
            mod.weight.data.copy_(quantize_weight_hadamard_slices(mod.weight.data, hadamard_gpu, 2, args.group_size))
        for name, mod in linear_layers:
            mod.weight.data.copy_(quantize_weight_hadamard_slices(mod.weight.data, hadamard_gpu, 1, args.group_size))
    torch.cuda.empty_cache()

    # Exact KKT marginal Fisher ranking: KL saved per parameter (Delta_KL_l / n_l)
    ranked = sorted(records, key=lambda r: r["fisher_kl_gain_per_param"], reverse=True)
    n_lin = len(ranked)
    promoted: set = set()
    sweep: List[Dict[str, Any]] = []

    for rho in rhos:
        k_t2 = max(0, min(n_lin, int(round(rho * n_lin))))
        target = ranked[:k_t2]
        newly = {r["name"] for r in target} - promoted
        if newly:
            with torch.no_grad():
                for lname in newly:
                    w_gpu = cpu_master[lname].to(device=device, non_blocking=True)
                    name_to_mod[lname].weight.data.copy_(
                        quantize_weight_hadamard_slices(w_gpu, hadamard_gpu, 2, args.group_size)
                    )
                    del w_gpu
            promoted |= newly
            torch.cuda.empty_cache()

        # Pre-registered zero-parameter Fisher KL prediction for this exact subset:
        kl_pred_fisher = float(
            sum(r["fisher_kl_t2"] if r["name"] in promoted else r["fisher_kl_t1"] for r in records)
        ) + kl_special_t2
        e_top_fisher = float(sum(r["fisher_kl_gain"] for r in target) / max(total_fisher_kl_t1 - total_fisher_kl_t2, 1e-18))

        binfo = compute_exact_bitwidth(
            special_modules, linear_layers, promoted, accounting["other_bf16_params"], args.group_size,
        )
        logits_q = evaluate_abcd_logits(
            model, tokenizer, prompts, choice_ids, args.batch_size, device, f"Fisher rho={rho:.2f} ({binfo['b_eff']:.2f}b)",
        )
        m_full = compute_paired_metrics(logits_bf16, logits_q, answers, args.bootstrap_iters, args.seed)
        m_held = compute_paired_metrics(logits_bf16[heldout_mask], logits_q[heldout_mask], answers[heldout_mask], args.bootstrap_iters, args.seed)

        kl_m_full = m_full["kl_abcd_fp64"]["mean"]
        kl_m_held = m_held["kl_abcd_fp64"]["mean"]
        fl_pred_e2e_full = bf16_geo_full["kappa_corr_theory"] * math.sqrt(max(kl_pred_fisher, 0.0))
        fl_pred_e2e_held = bf16_geo_held["kappa_corr_theory"] * math.sqrt(max(kl_pred_fisher, 0.0))
        fl_pred_kl_full = bf16_geo_full["kappa_corr_theory"] * math.sqrt(max(kl_m_full, 0.0))

        sweep.append({
            "rho": float(rho),
            "n_t2_layers": k_t2,
            "n_t1_layers": n_lin - k_t2,
            "e_top_fisher": e_top_fisher,
            "kl_pred_fisher_0param": kl_pred_fisher,
            "flips_corr_pred_e2e_full": float(fl_pred_e2e_full),
            "flips_corr_pred_e2e_heldout": float(fl_pred_e2e_held),
            "flips_corr_pred_from_meas_kl_full": float(fl_pred_kl_full),
            "bitwidth": binfo,
            "metrics_full": m_full,
            "metrics_heldout": m_held,
        })
        print(
            f"[Fisher rho={rho:4.2f}] b={binfo['b_eff']:.3f}b | "
            f"Full: Acc={m_full['acc']*100:.2f}% ({m_full['delta_acc_pp']:+.2f}pp, p={m_full['mcnemar_p']:.3g}), "
            f"Flips={m_full['flips_corr']*100:.2f}% (e2e_th={fl_pred_e2e_full*100:.2f}%), "
            f"KL={kl_m_full:.5f} (fisher_pred={kl_pred_fisher:.5f}) | "
            f"HeldOut: Flips={m_held['flips_corr']*100:.2f}%, KL={kl_m_held:.5f}",
            flush=True,
        )

    kls_full = [e["metrics_full"]["kl_abcd_fp64"]["mean"] for e in sweep]
    kls_held = [e["metrics_heldout"]["kl_abcd_fp64"]["mean"] for e in sweep]
    kls_pred = [e["kl_pred_fisher_0param"] for e in sweep]
    fls_full = [e["metrics_full"]["flips_corr"] for e in sweep]
    fls_held = [e["metrics_heldout"]["flips_corr"] for e in sweep]
    fls_e2e_full = [e["flips_corr_pred_e2e_full"] for e in sweep]
    fls_e2e_held = [e["flips_corr_pred_e2e_heldout"] for e in sweep]
    fls_kl_full = [e["flips_corr_pred_from_meas_kl_full"] for e in sweep]

    # Normalized shape R^2 (using endpoints KL_lo/KL_hi scaled by e_top_fisher, directly comparable to Domain 15's r2_flips_corr_theory_end_to_end)
    kl_lo, kl_hi = kls_full[0], kls_full[-1]
    kls_e_shape = [kl_hi + (1.0 - e["e_top_fisher"]) * max(kl_lo - kl_hi, 0.0) for e in sweep]
    fls_e_shape = [bf16_geo_full["kappa_corr_theory"] * math.sqrt(max(kv, 0.0)) for kv in kls_e_shape]

    summary = {
        "n_calib": len(calib_indices),
        "n_heldout": int(heldout_mask.sum()),
        "jensen_waterfill_gain_bits_th": float(jensen_gain_bits),
        "jensen_waterfill_gain_bits_emp": float(jensen_gain_emp_bits),
        "total_fisher_kl_t1_pred": total_fisher_kl_t1,
        "total_fisher_kl_t2_pred": total_fisher_kl_t2,
        "r2_kl_zero_param_full": compute_r2(kls_full, kls_pred),
        "r2_kl_zero_param_heldout": compute_r2(kls_held, kls_pred),
        "r2_flips_e2e_zero_param_full": compute_r2(fls_full, fls_e2e_full),
        "r2_flips_e2e_zero_param_heldout": compute_r2(fls_held, fls_e2e_held),
        "r2_flips_e2e_endpoint_shape_full": compute_r2(fls_full, fls_e_shape),
        "r2_flips_given_meas_kl_full": compute_r2(fls_full, fls_kl_full),
        "power_law_full": fit_loglog_power_law(kls_full, fls_full),
        "power_law_heldout": fit_loglog_power_law(kls_held, fls_held),
        "total_wall_seconds": float(time.time() - t0),
    }

    payload = {
        "schema_version": "allint4_fisher_pareto_v1",
        "config": {**vars(args), "model_path": model_path, "rhos_parsed": rhos, "calib_indices": calib_indices},
        "model_accounting": accounting,
        "bf16_margin_geometry_full": bf16_geo_full,
        "bf16_margin_geometry_heldout": bf16_geo_held,
        "summary": summary,
        "pareto_sweep": sweep,
        "top20_fisher_layers": ranked[:20],
        "bottom10_fisher_layers": ranked[-10:],
    }
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print("\n=== FISHER SWEEP SUMMARY ===\n" + json.dumps(summary, indent=2), flush=True)
    print(f"[Done] Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
