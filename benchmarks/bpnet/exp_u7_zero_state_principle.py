#!/usr/bin/env python3
"""
Exp-U7: Theorem U7 (The Zero-State Principle, S in {0, 1, 2, ...}) Real-LLM Verification.

Verifies on real LLMs (e.g., Qwen3-4B-Instruct, Llama-3.1-8B-Instruct):
  Part A:
    1. Real activation-weighted channel energy spectrum alpha_i = E[x_i^2] * ||W_{:,i}||_2^2
       across all MLP down_proj (post-SwiGLU) and Attention o_proj layers:
       reports outlier ratios alpha_max / alpha_med (vs Gamma_2 = 84.58x - 169.16x),
       tail energy T(0.50) (vs 18.59% sub-4-bit threshold at b=2), and T(0.25) (vs 35.58% at b=1).
    2. Strict equal-average-bitwidth end-to-end real-LLM evaluation (layerwise rel-MSE + PPL + KL vs BF16):
       - b_bar = 2.0 bit: Dense_INT2_OptClip vs Zero(50%)+INT4(50%) (renorm=False & renorm=True ablation)
       - b_bar = 1.0 bit: Dense_1bit_Binary  vs Zero(75%)+INT4(25%) (renorm=False & renorm=True ablation)
  Part B:
    Equal thermal/energy budget e_bar / c(1) in {0.25, 0.50, 0.75, 1.00}
    with c(k) = e_mem * k + e_mac * k^2 (e_mem=1.0, e_mac=0.2; c(0)=0, c(1)=1.2, c(2)=2.8, c(3)=4.8;
    Gamma_2 = 112.77x in [84.58x, 169.16x]):
    Compares Theorem U7 multi-state Lagrangian optimal S_i*(mu) in {0,1,2,3}
    vs Pure {S=0, S=1} vs Dense Low-Bit Uniform (1b/2b/3b/4b),
    recording exact state fractions (f0, f1, f2, f3), dark silicon thermal conservation,
    layerwise rel-MSE, and end-to-end PPL / KL vs BF16.
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Data Loading (Separate Calibration vs Held-Out Evaluation Splits)
# ---------------------------------------------------------------------------
def load_token_batches(
    tokenizer,
    jsonl_path: str,
    n_calib: int = 16,
    calib_len: int = 128,
    n_eval: int = 16,
    eval_len: int = 256,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    texts = []
    if jsonl_path and os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                q = obj.get("question", obj.get("prompt", obj.get("text", "")))
                a = obj.get("answer", obj.get("response", ""))
                txt = (f"Question: {q}\nSolution: {a}" if a else str(q)).strip()
                if len(txt) > 40:
                    texts.append(txt)
                if len(texts) >= (n_calib + n_eval) * 4:
                    break
    if not texts:
        raise RuntimeError(f"No valid text samples found at {jsonl_path}")

    # Concatenate into continuous token stream so every batch has exact full length
    all_ids = []
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        all_ids.extend(ids)
        all_ids.append(eos)

    calib_need = n_calib * calib_len
    eval_need = n_eval * eval_len
    assert len(all_ids) >= calib_need + eval_need, f"Need {calib_need + eval_need} tokens, got {len(all_ids)}"

    calib_ids = torch.tensor(all_ids[:calib_need], dtype=torch.long).view(n_calib, calib_len)
    eval_ids = torch.tensor(all_ids[calib_need : calib_need + eval_need], dtype=torch.long).view(n_eval, eval_len)
    calib_batches = [calib_ids[i : i + 2] for i in range(0, n_calib, 2)]
    eval_batches = [eval_ids[i : i + 2] for i in range(0, n_eval, 2)]
    return calib_batches, eval_batches


# ---------------------------------------------------------------------------
# 2. Target Layer Discovery & Real Activation Variance E[x_i^2] Profiling
# ---------------------------------------------------------------------------
def get_target_linears(model: nn.Module) -> List[Tuple[str, str, nn.Linear]]:
    """Returns list of (full_name, kind in {'down_proj', 'o_proj'}, module)."""
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if name.endswith(".mlp.down_proj") or name.endswith("down_proj"):
                targets.append((name, "down_proj", mod))
            elif name.endswith(".self_attn.o_proj") or name.endswith("o_proj"):
                targets.append((name, "o_proj", mod))
    return targets


@torch.no_grad()
def profile_activation_x2(
    model: nn.Module,
    targets: List[Tuple[str, str, nn.Linear]],
    calib_batches: List[torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Collect exact E[x_i^2] (float64) for every target linear layer on calibration tokens."""
    sums = {}
    counts = {}
    hooks = []

    def make_hook(layer_name: str):
        def hook_fn(_mod, inp, _out):
            x = inp[0].detach()
            x2 = (x.float() ** 2).reshape(-1, x.shape[-1])
            s = x2.sum(dim=0, dtype=torch.float64).cpu()
            n = x2.shape[0]
            if layer_name not in sums:
                sums[layer_name] = s
                counts[layer_name] = n
            else:
                sums[layer_name] += s
                counts[layer_name] += n
        return hook_fn

    for name, _kind, mod in targets:
        hooks.append(mod.register_forward_hook(make_hook(name)))

    model.eval()
    for batch in calib_batches:
        _ = model(batch.to(device), use_cache=False)

    for h in hooks:
        h.remove()

    return {name: (sums[name] / max(1, counts[name])).to(torch.float32) for name in sums}


@torch.no_grad()
def evaluate_ppl_and_kl(
    model: nn.Module,
    eval_batches: List[torch.Tensor],
    device: torch.device,
    ref_log_probs: List[torch.Tensor] = None,
) -> Tuple[float, float, List[torch.Tensor]]:
    """Compute exact held-out PPL and KL(p_BF16 || p_quant)."""
    model.eval()
    total_nll = 0.0
    total_kl = 0.0
    total_toks = 0
    saved_log_probs = [] if ref_log_probs is None else None

    for idx, batch in enumerate(eval_batches):
        inp = batch.to(device)
        logits = model(inp, use_cache=False).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        log_p = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_p.reshape(-1, log_p.size(-1)), targets.reshape(-1), reduction="sum")
        n_tok = targets.numel()
        total_nll += float(nll.item())
        total_toks += n_tok
        if ref_log_probs is None:
            saved_log_probs.append(log_p.to(torch.float16).cpu())
        else:
            ref_lp = ref_log_probs[idx].to(device, dtype=torch.float32)
            ref_p = ref_lp.exp()
            kl = (ref_p * (ref_lp - log_p)).sum()
            total_kl += float(kl.item())

    ppl = math.exp(min(20.0, total_nll / max(1, total_toks)))
    kl_mean = (total_kl / max(1, total_toks)) if ref_log_probs is not None else 0.0
    return ppl, kl_mean, saved_log_probs


# ---------------------------------------------------------------------------
# 3. Fair Optimal-Clipping Quantizers & Multi-State Bit-Plane Quantizer
# ---------------------------------------------------------------------------
def quantize_uniform_optclip_rows(
    W: torch.Tensor,
    x2: torch.Tensor,
    bits: int,
    grid_ratios: Tuple[float, ...] = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 1.00),
) -> torch.Tensor:
    """
    Fair per-row optimal-clipping symmetric uniform quantizer (mid-rise for 1/2/3/4 bits).
    Optimizes clipping ratio gamma per row to minimize exact activation-weighted MSE sum_i x2_i (W_ri - Q_ri)^2.
    For bits=1: exact closed-form optimal weighted binary scale alpha* = (|W| @ x2) / sum(x2).
    """
    W_f = W.float()
    w_x2 = x2.to(W_f.device, dtype=torch.float32).clamp(min=1e-12)

    if bits == 1:
        denom = w_x2.sum().clamp(min=1e-12)
        alpha = (W_f.abs() @ w_x2) / denom  # (out,)
        signs = torch.where(W_f >= 0, 1.0, -1.0)
        return signs * alpha.unsqueeze(1)

    # Symmetric mid-rise levels: 2^bits levels at {-(2^{b-1}-0.5), ..., +(2^{b-1}-0.5)}
    half_levels = (1 << (bits - 1)) - 0.5  # b=2 -> 1.5 (4 levels), b=3 -> 3.5 (8 levels), b=4 -> 7.5 (16 levels)
    row_max = W_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)

    best_mse = torch.full((W_f.shape[0],), float("inf"), device=W_f.device, dtype=torch.float32)
    best_Q = torch.empty_like(W_f)

    for r in grid_ratios:
        clip = row_max * r
        step = clip / half_levels
        q = torch.clamp(torch.round(W_f / step - 0.5) + 0.5, -half_levels, half_levels)
        Q = q * step
        mse = ((W_f - Q) ** 2) @ w_x2
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_Q = torch.where(better.unsqueeze(1), Q, best_Q)
    return best_Q


def quantize_bitplanes_per_channel(
    W: torch.Tensor,
    states: torch.Tensor,
    renorm_scale: float = 1.0,
) -> torch.Tensor:
    """
    Quantize each input column i of W according to its integer bit-plane state S_i in {0, 1, 2, 3}:
      S_i = 0: strictly zero (dark silicon / skipped)
      S_i = 1: 4-bit symmetric mid-rise (16 levels, 1 INT4 plane)
      S_i = 2: 8-bit symmetric mid-rise (256 levels, 2 INT4 planes)
      S_i = 3: 12-bit symmetric mid-rise (4096 levels, 3 INT4 planes)
    Uses per-row max scale (uniform radix-16 bit-plane lattice).
    """
    W_f = W.float()
    row_max = W_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    Q = torch.zeros_like(W_f)
    st = states.to(W_f.device)

    for k in (1, 2, 3):
        mask = (st == k)
        if not mask.any():
            continue
        bits = 4 * k
        half_levels = (1 << (bits - 1)) - 0.5
        step = row_max / half_levels
        W_sub = W_f[:, mask]
        q_sub = torch.clamp(torch.round(W_sub / step - 0.5) + 0.5, -half_levels, half_levels)
        Q[:, mask] = (q_sub * step) * renorm_scale
    return Q


# ---------------------------------------------------------------------------
# 4. Theorem U7 Multi-State Lagrangian Solver S_i*(mu) in {0, 1, 2, 3}
# ---------------------------------------------------------------------------
def solve_theorem_u7_states(
    alpha: np.ndarray,
    budget_ratio: float,
    e_mem: float = 1.0,
    e_mac: float = 0.2,
    d1: float = 0.01173,
    max_k: int = 3,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Exact Theorem U7 Lagrangian solver for S_i*(mu) = argmin_{k in {0..max_k}} [alpha_i * d_k + mu * c(k)]
    subject to (1/C) sum_i c(S_i) <= budget_ratio * c(1).

    Cost model: c(0) = 0, c(k) = e_mem * k + e_mac * k^2 for k >= 1.
    Distortion model: d_0 = 1.0, d_k = d1 * (256 ** -(k - 1)) for k >= 1.
    """
    ks = np.arange(0, max_k + 1)
    c = np.array([0.0 if k == 0 else (e_mem * k + e_mac * (k ** 2)) for k in ks], dtype=np.float64)
    d = np.array([1.0 if k == 0 else d1 * (256.0 ** (-(k - 1))) for k in ks], dtype=np.float64)
    c1 = c[1]
    e_max = budget_ratio * c1

    # Exact transition thresholds: alpha_i / mu crosses (c[k] - c[k-1]) / (d[k-1] - d[k])
    # Verify strict convexity of (c(k), d(k)) so thresholds are strictly increasing
    thresh = np.array([(c[k] - c[k - 1]) / (d[k - 1] - d[k]) for k in range(1, max_k + 1)], dtype=np.float64)
    gamma2 = float(thresh[1] / thresh[0]) if max_k >= 2 else 0.0

    def assign_for_mu(mu: float) -> np.ndarray:
        # S_i = number of thresholds exceeded by alpha_i / mu
        # Equivalent to argmin_k (alpha_i * d[k] + mu * c[k])
        ratio = alpha / max(mu, 1e-300)
        s = np.zeros_like(alpha, dtype=np.int64)
        for k_idx, th in enumerate(thresh, start=1):
            s = np.where(ratio >= th, k_idx, s)
        return s

    # Bisection on log(mu) so mean cost <= e_max tightly
    alpha_pos = alpha[alpha > 0]
    a_min = float(alpha_pos.min()) if alpha_pos.size > 0 else 1e-12
    a_max = float(alpha.max()) if alpha.size > 0 else 1.0
    lo = a_min / (thresh[-1] * 100.0 + 1e-12)
    hi = a_max / (thresh[0] * 0.01 + 1e-12)

    # Ensure hi gives cost <= e_max
    while float(np.mean(c[assign_for_mu(hi)])) > e_max:
        hi *= 10.0
    # Ensure lo gives cost >= e_max (or max possible)
    while float(np.mean(c[assign_for_mu(lo)])) < min(e_max, c[-1] * 0.999) and lo > 1e-300:
        lo *= 0.1

    for _ in range(70):
        mid = math.sqrt(lo * hi)
        s_mid = assign_for_mu(mid)
        cost_mid = float(np.mean(c[s_mid]))
        if cost_mid > e_max:
            lo = mid
        else:
            hi = mid

    states = assign_for_mu(hi)
    # Fine-grained greedy top-up with any tiny remaining slack from discrete step boundary
    C = alpha.size
    total_budget = e_max * C
    used = float(np.sum(c[states]))
    slack = total_budget - used
    if slack >= c1 - 1e-9:
        # Upgrade highest marginal-gain channels without exceeding budget
        zero_idx = np.where(states == 0)[0]
        if zero_idx.size > 0:
            order = zero_idx[np.argsort(-alpha[zero_idx])]
            n_add = min(order.size, int(math.floor((slack + 1e-9) / c1)))
            states[order[:n_add]] = 1

    f = [float(np.mean(states == k)) for k in range(max_k + 1)]
    actual_e_ratio = float(np.mean(c[states])) / c1
    # Check Dark Silicon Thermal Conservation RHS: (1 - e_bar/c1) + sum_{k>=2} f_k * (c(k)-c(1))/c(1)
    rhs_f0 = (1.0 - actual_e_ratio) + sum(f[k] * (c[k] - c1) / c1 for k in range(2, max_k + 1))

    meta = {
        "gamma2_exact": round(gamma2, 2),
        "actual_e_over_c1": round(actual_e_ratio, 5),
        "f0": round(f[0], 5),
        "f1": round(f[1], 5),
        "f2": round(f[2], 5),
        "f3": round(f[3], 5) if max_k >= 3 else 0.0,
        "dark_silicon_conservation_rhs": round(rhs_f0, 5),
        "conservation_gap": round(f[0] - rhs_f0, 6),
    }
    return states, meta


# ---------------------------------------------------------------------------
# 5. Main Experiment Runner
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Local HF model directory")
    parser.add_argument("--eval-jsonl", type=str, required=True, help="JSONL text dataset (e.g., GSM8K)")
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    parser.add_argument("--n-calib", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=16)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = os.path.basename(args.model.rstrip("/"))
    print(f"=== [Exp-U7] Theorem U7 Zero-State Principle Verification on {model_name} ({device}) ===")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    calib_batches, eval_batches = load_token_batches(
        tokenizer, args.eval_jsonl, n_calib=args.n_calib, calib_len=128, n_eval=args.n_eval, eval_len=256
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()

    targets = get_target_linears(model)
    n_down = sum(1 for _, k, _ in targets if k == "down_proj")
    n_o = sum(1 for _, k, _ in targets if k == "o_proj")
    print(f"  Discovered {len(targets)} target layers ({n_down} down_proj + {n_o} o_proj)")

    # Backup original BF16 weights on CPU
    orig_weights_cpu = {name: mod.weight.detach().cpu().clone() for name, _, mod in targets}

    # Oracle BF16 PPL & reference log-probs
    bf16_ppl, _, ref_log_probs = evaluate_ppl_and_kl(model, eval_batches, device, ref_log_probs=None)
    print(f"  [Oracle BF16] Held-out PPL = {bf16_ppl:.4f}")

    # Collect exact calibration E[x_i^2]
    x2_map = profile_activation_x2(model, targets, calib_batches, device)

    # -----------------------------------------------------------------------
    # Part A.1: Real Channel Energy Spectrum alpha_i = E[x_i^2] * ||W_{:,i}||_2^2
    # -----------------------------------------------------------------------
    alpha_map = {}
    spec_stats = {"down_proj": [], "o_proj": []}
    for name, kind, mod in targets:
        W_f = orig_weights_cpu[name].float()
        col_norm2 = (W_f ** 2).sum(dim=0)
        alpha = (x2_map[name] * col_norm2).numpy().astype(np.float64)
        alpha_map[name] = alpha

        a_sorted = np.sort(alpha)[::-1]
        total_e = float(a_sorted.sum()) + 1e-30
        C = a_sorted.size
        a_max = float(a_sorted[0])
        a_med = float(np.median(a_sorted)) + 1e-30
        a_mean = float(np.mean(a_sorted)) + 1e-30
        a_p99 = float(np.percentile(a_sorted, 99))
        t_50 = float(a_sorted[C // 2 :].sum() / total_e)
        t_25 = float(a_sorted[C // 4 :].sum() / total_e)
        t_75 = float(a_sorted[(3 * C) // 4 :].sum() / total_e)

        spec_stats[kind].append(
            {
                "layer": name,
                "C": C,
                "alpha_max_over_median": a_max / a_med,
                "alpha_max_over_mean": a_max / a_mean,
                "alpha_p99_over_median": a_p99 / a_med,
                "T_0.50_pct": t_50 * 100.0,
                "T_0.25_pct": t_25 * 100.0,
                "T_0.75_pct": t_75 * 100.0,
            }
        )

    def summarize_spectrum(rows: List[Dict]) -> Dict:
        ratios = [r["alpha_max_over_median"] for r in rows]
        t50 = [r["T_0.50_pct"] for r in rows]
        t25 = [r["T_0.25_pct"] for r in rows]
        t75 = [r["T_0.75_pct"] for r in rows]
        return {
            "num_layers": len(rows),
            "channels_per_layer": rows[0]["C"],
            "alpha_max_over_median_median": round(float(np.median(ratios)), 2),
            "alpha_max_over_median_mean": round(float(np.mean(ratios)), 2),
            "alpha_max_over_median_min": round(float(np.min(ratios)), 2),
            "alpha_max_over_median_max": round(float(np.max(ratios)), 2),
            "frac_layers_exceeding_gamma2_84.58_pct": round(float(np.mean([r > 84.58 for r in ratios])) * 100.0, 1),
            "frac_layers_exceeding_gamma2_169.16_pct": round(float(np.mean([r > 169.16 for r in ratios])) * 100.0, 1),
            "T_0.50_mean_pct": round(float(np.mean(t50)), 2),
            "T_0.50_median_pct": round(float(np.median(t50)), 2),
            "T_0.50_below_18.59_pct_layers": round(float(np.mean([v < 18.59 for v in t50])) * 100.0, 1),
            "T_0.25_mean_pct": round(float(np.mean(t25)), 2),
            "T_0.25_median_pct": round(float(np.median(t25)), 2),
            "T_0.25_below_35.58_pct_layers": round(float(np.mean([v < 35.58 for v in t25])) * 100.0, 1),
            "T_0.75_mean_pct": round(float(np.mean(t75)), 2),
        }

    spectrum_summary = {
        "down_proj": summarize_spectrum(spec_stats["down_proj"]),
        "o_proj": summarize_spectrum(spec_stats["o_proj"]),
    }
    print("\n[Part A.1] Real Channel Energy Spectrum:")
    for k in ("down_proj", "o_proj"):
        s = spectrum_summary[k]
        print(
            f"  {k:9s} (L={s['num_layers']}, C={s['channels_per_layer']}): "
            f"alpha_max/med median={s['alpha_max_over_median_median']:7.1f}x (max={s['alpha_max_over_median_max']:8.1f}x, "
            f">84.6x: {s['frac_layers_exceeding_gamma2_84.58_pct']:.0f}%, >169.2x: {s['frac_layers_exceeding_gamma2_169.16_pct']:.0f}%) | "
            f"T(0.50)={s['T_0.50_mean_pct']:.2f}% (<18.59%: {s['T_0.50_below_18.59_pct_layers']:.0f}%) | "
            f"T(0.25)={s['T_0.25_mean_pct']:.2f}% (<35.58%: {s['T_0.25_below_35.58_pct_layers']:.0f}%)"
        )

    # Helper to apply a quantization policy across all target layers, measure exact layerwise rel-MSE & E2E PPL/KL
    def run_policy(policy_name: str, quant_fn) -> Dict:
        mse_by_kind = {"down_proj": [], "o_proj": []}
        meta_accum = []
        for name, kind, mod in targets:
            W_orig = orig_weights_cpu[name].to(device, dtype=torch.float32)
            x2_t = x2_map[name].to(device, dtype=torch.float32)
            Q_f, meta = quant_fn(name, kind, W_orig, x2_t, alpha_map[name])
            denom = float(((W_orig ** 2) @ x2_t).sum().item()) + 1e-30
            num = float((((W_orig - Q_f) ** 2) @ x2_t).sum().item())
            mse_by_kind[kind].append(num / denom)
            if meta is not None:
                meta_accum.append(meta)
            mod.weight.data.copy_(Q_f.to(torch.bfloat16))

        ppl, kl, _ = evaluate_ppl_and_kl(model, eval_batches, device, ref_log_probs=ref_log_probs)

        # Restore original BF16 weights
        for name, _, mod in targets:
            mod.weight.data.copy_(orig_weights_cpu[name].to(device))

        out = {
            "policy": policy_name,
            "ppl": round(ppl, 4),
            "kl_vs_bf16": round(kl, 6),
            "rel_mse_down_proj_mean": round(float(np.mean(mse_by_kind["down_proj"])), 6),
            "rel_mse_o_proj_mean": round(float(np.mean(mse_by_kind["o_proj"])), 6),
            "rel_mse_all_mean": round(float(np.mean(mse_by_kind["down_proj"] + mse_by_kind["o_proj"])), 6),
        }
        if meta_accum:
            for mk in meta_accum[0].keys():
                out[f"mean_{mk}"] = round(float(np.mean([m[mk] for m in meta_accum])), 5)
        return out

    # -----------------------------------------------------------------------
    # Part A.2: Sub-4-Bit Barrier Breaking (b_bar = 2.0 bit & b_bar = 1.0 bit)
    # -----------------------------------------------------------------------
    print("\n[Part A.2] Sub-4-Bit Equal-Average-Bitwidth End-to-End Evaluation (all down_proj + o_proj):")
    part_a_results = {}

    def make_zero_int4_fn(keep_frac: float, renorm: bool):
        def fn(name, kind, W_orig, x2_t, alpha_np):
            C = alpha_np.size
            k_keep = int(round(keep_frac * C))
            order = np.argsort(-alpha_np)
            states = np.zeros(C, dtype=np.int64)
            states[order[:k_keep]] = 1
            if renorm:
                kept_e = float(alpha_np[order[:k_keep]].sum())
                tot_e = float(alpha_np.sum()) + 1e-30
                scale = math.sqrt(tot_e / max(kept_e, 1e-30))
            else:
                scale = 1.0
            Q = quantize_bitplanes_per_channel(W_orig, torch.from_numpy(states), renorm_scale=scale)
            return Q, {"f0": 1.0 - k_keep / C, "f1": k_keep / C, "avg_bits": 4.0 * k_keep / C}
        return fn

    def make_dense_fn(bits: int):
        def fn(name, kind, W_orig, x2_t, alpha_np):
            Q = quantize_uniform_optclip_rows(W_orig, x2_t, bits=bits)
            return Q, {"f0": 0.0, "avg_bits": float(bits)}
        return fn

    for label, qfn in [
        ("b2_Dense_INT2_OptClip", make_dense_fn(2)),
        ("b2_Zero50_INT4_50_renormFalse", make_zero_int4_fn(0.50, renorm=False)),
        ("b2_Zero50_INT4_50_renormTrue", make_zero_int4_fn(0.50, renorm=True)),
        ("b1_Dense_1bit_Binary", make_dense_fn(1)),
        ("b1_Zero75_INT4_25_renormFalse", make_zero_int4_fn(0.25, renorm=False)),
        ("b1_Zero75_INT4_25_renormTrue", make_zero_int4_fn(0.25, renorm=True)),
    ]:
        r = run_policy(label, qfn)
        part_a_results[label] = r
        print(
            f"  {label:32s} | PPL={r['ppl']:9.4f} | KL={r['kl_vs_bf16']:8.5f} | "
            f"MSE_down={r['rel_mse_down_proj_mean']:.5f} | MSE_o={r['rel_mse_o_proj_mean']:.5f}"
        )

    # -----------------------------------------------------------------------
    # Part B: Equal Thermal Budget e_bar / c(1) in {0.25, 0.50, 0.75, 1.00}
    #         Theorem U7 {S=0,1,2,3} vs Pure {S=0,1} vs Dense Low-Bit Uniform
    # -----------------------------------------------------------------------
    print("\n[Part B] Equal Thermal Budget e_bar/c(1) in {0.25, 0.50, 0.75, 1.00} (e_mem=1.0, e_mac=0.2):")
    part_b_results = []
    budget_to_dense_bits = {0.25: 1, 0.50: 2, 0.75: 3, 1.00: 4}

    for b_ratio in (0.25, 0.50, 0.75, 1.00):
        # 1. Theorem U7 Multi-State {0, 1, 2, 3}
        def make_u7_fn(br: float):
            def fn(name, kind, W_orig, x2_t, alpha_np):
                states, meta = solve_theorem_u7_states(alpha_np, budget_ratio=br, e_mem=1.0, e_mac=0.2, d1=0.01173, max_k=3)
                Q = quantize_bitplanes_per_channel(W_orig, torch.from_numpy(states), renorm_scale=1.0)
                return Q, meta
            return fn

        # 2. Pure Binary {0, 1}
        r_u7 = run_policy(f"U7_MultiState_e{b_ratio:.2f}", make_u7_fn(b_ratio))
        r_s01 = run_policy(f"Pure_S01_e{b_ratio:.2f}", make_zero_int4_fn(b_ratio, renorm=False))
        d_bits = budget_to_dense_bits[b_ratio]
        r_dense = run_policy(f"Dense_INT{d_bits}_OptClip_e{b_ratio:.2f}", make_dense_fn(d_bits))

        part_b_results.append(
            {
                "e_over_c1_budget": b_ratio,
                "theorem_u7_multistate": r_u7,
                "pure_s0_s1": r_s01,
                "dense_lowbit_optclip": r_dense,
            }
        )
        print(
            f"  [e/c1={b_ratio:.2f}] "
            f"U7_Multi(f0={r_u7['mean_f0']:.3f},f1={r_u7['mean_f1']:.3f},f2={r_u7['mean_f2']:.3f},f3={r_u7['mean_f3']:.4f}): "
            f"PPL={r_u7['ppl']:.4f} KL={r_u7['kl_vs_bf16']:.5f} MSE={r_u7['rel_mse_all_mean']:.5f} | "
            f"Pure_S01: PPL={r_s01['ppl']:.4f} KL={r_s01['kl_vs_bf16']:.5f} MSE={r_s01['rel_mse_all_mean']:.5f} | "
            f"Dense_{d_bits}b: PPL={r_dense['ppl']:.4f} KL={r_dense['kl_vs_bf16']:.5f} MSE={r_dense['rel_mse_all_mean']:.5f}"
        )

    out_obj = {
        "experiment": "Exp-U7 Theorem U7 Zero-State Principle Real-LLM Verification",
        "model": model_name,
        "bf16_oracle_ppl": round(bf16_ppl, 4),
        "theory_constants": {
            "e_mem": 1.0,
            "e_mac": 0.2,
            "c_k": {"0": 0.0, "1": 1.2, "2": 2.8, "3": 4.8},
            "d1_gaussian_int4": 0.01173,
            "gamma2_exact_for_cost_model": 112.77,
            "gamma2_theory_range": [84.58, 169.16],
            "sub4bit_T_0.50_threshold_pct": 18.59,
            "sub4bit_T_0.25_threshold_pct": 35.58,
        },
        "part_a_spectrum": spectrum_summary,
        "part_a_sub4bit_eval": part_a_results,
        "part_b_thermal_budget_sweep": part_b_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n=== [EXP-U7 DONE] {model_name} saved to {args.out} in {out_obj['elapsed_s']}s ===")


if __name__ == "__main__":
    main()
