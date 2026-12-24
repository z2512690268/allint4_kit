#!/usr/bin/env python3
"""
Exp-U7b: Theorem U7 Corrected Verification — Global Empirical Fisher Sensitivity alpha_i^(F)
         + Per-Channel Empirical Single-Plane Distortion d_{1,i}.

Directly tests the two first-principles corrections to Theorem U7 on real LLMs:
  1. Replace local Euclidean energy alpha_i^(Euc) = E[x_i^2] * ||W_{:,i}||_2^2 with
     Global Empirical Fisher Sensitivity alpha_i^(F) = E[(dL/dx_i * x_i)^2] (Axiom 1).
  2. Replace constant Gaussian d_1 = 0.01173 with exact per-channel empirical single-plane
     normalized distortion d_{1,i} = ||W_{:,i} - Q^(1)_{:,i}||_2^2 / ||W_{:,i}||_2^2
     under the triangular Ozaki energy model c(k) = e_mem * k + e_mac * k*(k+1)/2
     (yielding exact per-channel transition ratio Gamma_{k,i}).

Compares across thermal budgets e_bar / c(1) in {0.25, 0.50, 0.75, 1.00}:
  - Pure_S01_Fisher      : S in {0, 1} ranked by Fisher sensitivity alpha_i^(F)
  - U7_Euclidean_Old     : Original Theorem U7 with Euclidean alpha_i^(Euc) + constant d_1=0.01173
  - U7_Fisher_Corrected  : Corrected Theorem U7 with Fisher alpha_i^(F) + empirical d_{1,i} (per-layer budget)
  - U7_Fisher_Global     : Corrected Theorem U7 with Fisher alpha_i^(F) + empirical d_{1,i} (global network budget)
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


def load_token_batches(
    tokenizer,
    jsonl_path: str,
    n_calib: int = 16,
    calib_len: int = 128,
    n_eval: int = 16,
    eval_len: int = 256,
):
    texts = []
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
    all_ids = []
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    for t in texts:
        all_ids.extend(tokenizer.encode(t, add_special_tokens=False))
        all_ids.append(eos)

    calib_need = n_calib * calib_len
    eval_need = n_eval * eval_len
    calib_ids = torch.tensor(all_ids[:calib_need], dtype=torch.long).view(n_calib, calib_len)
    eval_ids = torch.tensor(all_ids[calib_need : calib_need + eval_need], dtype=torch.long).view(n_eval, eval_len)
    calib_seqs = [calib_ids[i : i + 1] for i in range(n_calib)]
    eval_batches = [eval_ids[i : i + 2] for i in range(0, n_eval, 2)]
    return calib_seqs, eval_batches


def get_target_linears(model: nn.Module) -> List[Tuple[str, str, nn.Linear]]:
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if name.endswith(".mlp.down_proj") or name.endswith("down_proj"):
                targets.append((name, "down_proj", mod))
            elif name.endswith(".self_attn.o_proj") or name.endswith("o_proj"):
                targets.append((name, "o_proj", mod))
    return targets


def profile_euclidean_and_fisher(
    model: nn.Module,
    targets: List[Tuple[str, str, nn.Linear]],
    calib_seqs: List[torch.Tensor],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Collects on calibration sequences:
      - x2_map[name]     = E[x_i^2]
      - fisher_map[name] = E[(dL_tok/dx_i * x_i)^2] via exact autograd backward pass
    Zero weight-gradient memory overhead by enabling grad only on embedding output!
    """
    for p in model.parameters():
        p.requires_grad_(False)

    x2_sums = {}
    fisher_sums = {}
    counts = {}
    hooks = []

    embed_mod = model.get_input_embeddings()

    def embed_hook(_mod, _inp, out):
        return out.detach().requires_grad_(True)

    hooks.append(embed_mod.register_forward_hook(embed_hook))

    def make_linear_hook(layer_name: str):
        def fwd_hook(_mod, inp, _out):
            x = inp[0]
            x_det = x.detach()
            x2 = (x_det.float() ** 2).reshape(-1, x_det.shape[-1])
            s_x2 = x2.sum(dim=0, dtype=torch.float64).cpu()
            n_tok = x2.shape[0]
            if layer_name not in x2_sums:
                x2_sums[layer_name] = s_x2
                counts[layer_name] = n_tok
            else:
                x2_sums[layer_name] += s_x2
                counts[layer_name] += n_tok

            def bwd_hook(grad_x):
                prod = (grad_x.detach().float() * x_det.float()).reshape(-1, x_det.shape[-1])
                s_f = (prod ** 2).sum(dim=0, dtype=torch.float64).cpu()
                if layer_name not in fisher_sums:
                    fisher_sums[layer_name] = s_f
                else:
                    fisher_sums[layer_name] += s_f

            x.register_hook(bwd_hook)

        return fwd_hook

    for name, _kind, mod in targets:
        hooks.append(mod.register_forward_hook(make_linear_hook(name)))

    model.eval()
    for seq in calib_seqs:
        inp = seq.to(device)
        logits = model(inp, use_cache=False).logits[:, :-1, :].float()
        lbl = inp[:, 1:]
        # Sum NLL over tokens so dL/dx_t is exact per-token sensitivity
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lbl.reshape(-1), reduction="sum")
        loss.backward()

    for h in hooks:
        h.remove()

    x2_map = {k: (x2_sums[k] / max(1, counts[k])).to(torch.float32) for k in x2_sums}
    fisher_map = {k: (fisher_sums[k] / max(1, counts[k])).to(torch.float64) for k in fisher_sums}
    return x2_map, fisher_map


@torch.no_grad()
def evaluate_ppl_and_kl(
    model: nn.Module,
    eval_batches: List[torch.Tensor],
    device: torch.device,
    ref_log_probs: List[torch.Tensor] = None,
):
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
            kl = (ref_lp.exp() * (ref_lp - log_p)).sum()
            total_kl += float(kl.item())

    ppl = math.exp(min(20.0, total_nll / max(1, total_toks)))
    kl_mean = (total_kl / max(1, total_toks)) if ref_log_probs is not None else 0.0
    return ppl, kl_mean, saved_log_probs


def quantize_bitplanes_per_channel(W: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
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
        Q[:, mask] = q_sub * step
    return Q


def compute_empirical_d1_per_channel(W: torch.Tensor) -> np.ndarray:
    """Exact per-channel empirical single-plane normalized distortion d_{1,i} = ||W_{:,i} - Q^(1)_{:,i}||_2^2 / ||W_{:,i}||_2^2."""
    W_f = W.float()
    row_max = W_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    step = row_max / 7.5
    q = torch.clamp(torch.round(W_f / step - 0.5) + 0.5, -7.5, 7.5)
    Q1 = q * step
    num = ((W_f - Q1) ** 2).sum(dim=0)
    den = (W_f ** 2).sum(dim=0).clamp(min=1e-12)
    d1_i = (num / den).clamp(min=1e-6, max=0.95).cpu().numpy().astype(np.float64)
    return d1_i


def solve_u7_lagrangian_heterogeneous(
    alpha: np.ndarray,
    d1_vec: np.ndarray,
    budget_ratio: float,
    e_mem: float = 1.0,
    e_mac: float = 0.2,
    cost_mode: str = "triangular",
    max_k: int = 3,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Exact Lagrangian solver for heterogeneous per-channel d_{1,i}:
      S_i*(mu) = argmin_{k in {0..max_k}} [alpha_i * d_{k,i} + mu * c(k)]
    with d_{0,i} = 1.0, d_{k,i} = d_{1,i} * 256^{-(k-1)} for k >= 1.
    cost_mode='triangular': c(k) = e_mem*k + e_mac*k*(k+1)/2 (exact Gamma_{k,i} formula).
    cost_mode='quadratic':  c(k) = e_mem*k + e_mac*k^2 (original Exp-U7 model).
    """
    C = alpha.size
    ks = np.arange(0, max_k + 1)
    if cost_mode == "triangular":
        c = np.array([0.0 if k == 0 else (e_mem * k + e_mac * k * (k + 1) / 2.0) for k in ks], dtype=np.float64)
    else:
        c = np.array([0.0 if k == 0 else (e_mem * k + e_mac * (k ** 2)) for k in ks], dtype=np.float64)
    c1 = c[1]
    e_max = budget_ratio * c1

    # Distortion matrix D[k, i] of shape (max_k+1, C)
    D = np.empty((max_k + 1, C), dtype=np.float64)
    D[0] = 1.0
    for k in range(1, max_k + 1):
        D[k] = d1_vec * (256.0 ** (-(k - 1)))

    AD = D * alpha[None, :]  # (max_k+1, C)

    def assign_for_mu(mu: float) -> np.ndarray:
        obj = AD + mu * c[:, None]
        return np.argmin(obj, axis=0)

    # Bisection on mu
    alpha_pos = alpha[alpha > 0]
    a_min = float(alpha_pos.min()) if alpha_pos.size > 0 else 1e-12
    a_max = float(alpha.max()) if alpha.size > 0 else 1.0
    lo = a_min * 1e-8
    hi = a_max * 100.0 + 1e-12

    while float(np.mean(c[assign_for_mu(hi)])) > e_max:
        hi *= 10.0
    while float(np.mean(c[assign_for_mu(lo)])) < min(e_max, c[-1] * 0.999) and lo > 1e-300:
        lo *= 0.1

    for _ in range(70):
        mid = math.sqrt(lo * hi)
        if float(np.mean(c[assign_for_mu(mid)])) > e_max:
            lo = mid
        else:
            hi = mid

    states = assign_for_mu(hi)
    # Use tiny residual slack from discrete threshold boundary cleanly
    slack = e_max * C - float(np.sum(c[states]))
    if slack >= c1 - 1e-9:
        zero_idx = np.where(states == 0)[0]
        if zero_idx.size > 0:
            gain = alpha[zero_idx] * (1.0 - d1_vec[zero_idx])
            order = zero_idx[np.argsort(-gain)]
            n_add = min(order.size, int(math.floor((slack + 1e-9) / c1)))
            states[order[:n_add]] = 1

    f = [float(np.mean(states == k)) for k in range(max_k + 1)]
    actual_e_ratio = float(np.mean(c[states])) / c1
    meta = {
        "actual_e_over_c1": round(actual_e_ratio, 5),
        "f0": round(f[0], 5),
        "f1": round(f[1], 5),
        "f2": round(f[2], 5),
        "f3": round(f[3], 5) if max_k >= 3 else 0.0,
    }
    return states, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--eval-jsonl", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--n-calib", type=int, default=16)
    parser.add_argument("--n-eval", type=int, default=16)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = os.path.basename(args.model.rstrip("/"))
    print(f"=== [Exp-U7b] Fisher-Corrected Theorem U7 on {model_name} ({device}) ===")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    calib_seqs, eval_batches = load_token_batches(
        tokenizer, args.eval_jsonl, n_calib=args.n_calib, calib_len=128, n_eval=args.n_eval, eval_len=256
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()

    targets = get_target_linears(model)
    orig_weights_cpu = {name: mod.weight.detach().cpu().clone() for name, _, mod in targets}

    bf16_ppl, _, ref_log_probs = evaluate_ppl_and_kl(model, eval_batches, device, ref_log_probs=None)
    print(f"  [Oracle BF16] Held-out PPL = {bf16_ppl:.4f} ({len(targets)} target layers)")

    t_prof = time.perf_counter()
    x2_map, fisher_map = profile_euclidean_and_fisher(model, targets, calib_seqs, device)
    print(f"  Profiled Euclidean x2 + Exact Global Fisher in {time.perf_counter() - t_prof:.1f}s")

    # Compute per-channel alpha_euc, alpha_fisher, empirical d_{1,i}, and diagnostic statistics
    alpha_euc_map = {}
    alpha_fisher_map = {}
    d1_emp_map = {}
    diag = {"down_proj": [], "o_proj": []}

    for name, kind, _mod in targets:
        W_dev = orig_weights_cpu[name].to(device)
        W_f = W_dev.float()
        col_norm2 = (W_f ** 2).sum(dim=0).cpu()
        a_euc = (x2_map[name] * col_norm2).numpy().astype(np.float64)
        a_fis = fisher_map[name].numpy().astype(np.float64)
        d1_emp = compute_empirical_d1_per_channel(W_dev)

        alpha_euc_map[name] = a_euc
        alpha_fisher_map[name] = a_fis
        d1_emp_map[name] = d1_emp

        # Check correlation & empirical d1_i distribution (especially top-1% outlier channels!)
        top1_idx = np.argsort(-a_fis)[: max(1, a_fis.size // 100)]
        # Spearman rank correlation via rank transform
        r_euc = np.argsort(np.argsort(a_euc)).astype(np.float64)
        r_fis = np.argsort(np.argsort(a_fis)).astype(np.float64)
        spearman = float(np.corrcoef(r_euc, r_fis)[0, 1])

        # Exact Gamma_{2,i} = ((1 - d1_i) / ((255/256)*d1_i)) * (1.4 / 1.2)
        gamma2_i = ((1.0 - d1_emp) / ((255.0 / 256.0) * d1_emp)) * (1.4 / 1.2)
        diag[kind].append(
            {
                "d1_median": float(np.median(d1_emp)),
                "d1_mean": float(np.mean(d1_emp)),
                "d1_p95": float(np.percentile(d1_emp, 95)),
                "d1_top1pct_fisher_mean": float(np.mean(d1_emp[top1_idx])),
                "gamma2_median": float(np.median(gamma2_i)),
                "gamma2_top1pct_fisher_median": float(np.median(gamma2_i[top1_idx])),
                "spearman_euc_vs_fisher": spearman,
            }
        )

    diag_summary = {}
    for kind in ("down_proj", "o_proj"):
        rows = diag[kind]
        diag_summary[kind] = {k: round(float(np.mean([r[k] for r in rows])), 5) for k in rows[0].keys()}
        d = diag_summary[kind]
        print(
            f"  [Diag {kind:9s}] d1_emp med={d['d1_median']:.5f} (p95={d['d1_p95']:.5f}, top1%_Fisher={d['d1_top1pct_fisher_mean']:.5f} vs Gauss 0.01173) | "
            f"Gamma2_i med={d['gamma2_median']:.1f}x (top1%={d['gamma2_top1pct_fisher_median']:.1f}x) | "
            f"Spearman(Euc,Fisher)={d['spearman_euc_vs_fisher']:.4f}"
        )

    # Helper to evaluate a state map {layer_name: states_np}
    def eval_state_map(policy_name: str, state_map: Dict[str, np.ndarray], meta_list: List[Dict]) -> Dict:
        mse_euc_all = []
        mse_down = []
        mse_o = []
        for name, kind, mod in targets:
            W_orig = orig_weights_cpu[name].to(device, dtype=torch.float32)
            x2_t = x2_map[name].to(device, dtype=torch.float32)
            Q_f = quantize_bitplanes_per_channel(W_orig, torch.from_numpy(state_map[name]))
            denom = float(((W_orig ** 2) @ x2_t).sum().item()) + 1e-30
            num = float((((W_orig - Q_f) ** 2) @ x2_t).sum().item())
            rel_m = num / denom
            mse_euc_all.append(rel_m)
            (mse_down if kind == "down_proj" else mse_o).append(rel_m)
            mod.weight.data.copy_(Q_f.to(torch.bfloat16))

        ppl, kl, _ = evaluate_ppl_and_kl(model, eval_batches, device, ref_log_probs=ref_log_probs)

        for name, _, mod in targets:
            mod.weight.data.copy_(orig_weights_cpu[name].to(device))

        out = {
            "policy": policy_name,
            "ppl": round(ppl, 4),
            "kl_vs_bf16": round(kl, 6),
            "rel_mse_all": round(float(np.mean(mse_euc_all)), 6),
            "rel_mse_down": round(float(np.mean(mse_down)), 6),
            "rel_mse_o": round(float(np.mean(mse_o)), 6),
        }
        for mk in ("actual_e_over_c1", "f0", "f1", "f2", "f3"):
            if mk in meta_list[0]:
                out[f"mean_{mk}"] = round(float(np.mean([m[mk] for m in meta_list])), 5)
        return out

    # Pre-concatenate global Fisher & d1 vectors for the 4th arm (global network thermal budget)
    layer_names = [name for name, _, _ in targets]
    layer_sizes = [alpha_fisher_map[name].size for name in layer_names]
    global_fisher = np.concatenate([alpha_fisher_map[name] for name in layer_names])
    global_d1 = np.concatenate([d1_emp_map[name] for name in layer_names])

    print("\n[Sweep] Thermal Budgets e_bar / c(1) in {0.25, 0.50, 0.75, 1.00}:")
    sweep_results = []

    for b_ratio in (0.25, 0.50, 0.75, 1.00):
        # 1. Pure_S01_Fisher (S in {0, 1}, ranked by Fisher sensitivity * (1 - d_{1,i}) / alpha_fisher)
        sm_s01_f, m_s01_f = {}, []
        for name in layer_names:
            a_f = alpha_fisher_map[name]
            C = a_f.size
            k_keep = int(round(b_ratio * C))
            order = np.argsort(-a_f)
            st = np.zeros(C, dtype=np.int64)
            st[order[:k_keep]] = 1
            sm_s01_f[name] = st
            m_s01_f.append({"actual_e_over_c1": k_keep / C, "f0": 1.0 - k_keep / C, "f1": k_keep / C, "f2": 0.0, "f3": 0.0})
        r_s01_f = eval_state_map(f"Pure_S01_Fisher_e{b_ratio:.2f}", sm_s01_f, m_s01_f)

        # 2. U7_Euclidean_Old (Euclidean alpha + constant d1=0.01173, quadratic cost)
        sm_euc_old, m_euc_old = {}, []
        for name in layer_names:
            a_e = alpha_euc_map[name]
            st, meta = solve_u7_lagrangian_heterogeneous(
                a_e, np.full_like(a_e, 0.01173), budget_ratio=b_ratio, e_mem=1.0, e_mac=0.2, cost_mode="quadratic", max_k=3
            )
            sm_euc_old[name] = st
            m_euc_old.append(meta)
        r_euc_old = eval_state_map(f"U7_Euclidean_Old_e{b_ratio:.2f}", sm_euc_old, m_euc_old)

        # 3. U7_Fisher_Corrected (Per-layer budget: Fisher alpha_i^(F) + empirical d_{1,i}, exact triangular cost)
        sm_fis_corr, m_fis_corr = {}, []
        for name in layer_names:
            st, meta = solve_u7_lagrangian_heterogeneous(
                alpha_fisher_map[name], d1_emp_map[name], budget_ratio=b_ratio, e_mem=1.0, e_mac=0.2, cost_mode="triangular", max_k=3
            )
            sm_fis_corr[name] = st
            m_fis_corr.append(meta)
        r_fis_corr = eval_state_map(f"U7_Fisher_Corrected_e{b_ratio:.2f}", sm_fis_corr, m_fis_corr)

        # 4. U7_Fisher_Global (Global network budget across all target layers: Fisher alpha_i^(F) + empirical d_{1,i})
        g_states, g_meta = solve_u7_lagrangian_heterogeneous(
            global_fisher, global_d1, budget_ratio=b_ratio, e_mem=1.0, e_mac=0.2, cost_mode="triangular", max_k=3
        )
        sm_fis_glob = {}
        offset = 0
        for name, sz in zip(layer_names, layer_sizes):
            sm_fis_glob[name] = g_states[offset : offset + sz]
            offset += sz
        r_fis_glob = eval_state_map(f"U7_Fisher_Global_e{b_ratio:.2f}", sm_fis_glob, [g_meta])

        sweep_results.append(
            {
                "e_over_c1_budget": b_ratio,
                "pure_s01_fisher": r_s01_f,
                "u7_euclidean_old": r_euc_old,
                "u7_fisher_corrected": r_fis_corr,
                "u7_fisher_global": r_fis_glob,
            }
        )
        print(
            f"  [e/c1={b_ratio:.2f}] "
            f"Pure_S01_Fisher: PPL={r_s01_f['ppl']:8.4f} KL={r_s01_f['kl_vs_bf16']:.5f} MSE={r_s01_f['rel_mse_all']:.5f} | "
            f"U7_Euc_Old: PPL={r_euc_old['ppl']:8.4f} KL={r_euc_old['kl_vs_bf16']:.5f} MSE={r_euc_old['rel_mse_all']:.5f} | "
            f"U7_Fisher_Corr(f0={r_fis_corr['mean_f0']:.3f},f2={r_fis_corr['mean_f2']:.4f}): "
            f"PPL={r_fis_corr['ppl']:8.4f} KL={r_fis_corr['kl_vs_bf16']:.5f} MSE={r_fis_corr['rel_mse_all']:.5f} | "
            f"U7_Fisher_Glob(f0={r_fis_glob['mean_f0']:.3f},f2={r_fis_glob['mean_f2']:.4f}): "
            f"PPL={r_fis_glob['ppl']:8.4f} KL={r_fis_glob['kl_vs_bf16']:.5f}"
        )

    out_obj = {
        "experiment": "Exp-U7b Theorem U7 Fisher-Corrected + Empirical d_{1,i} Verification",
        "model": model_name,
        "bf16_oracle_ppl": round(bf16_ppl, 4),
        "diagnostics": diag_summary,
        "sweep": sweep_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n=== [EXP-U7B DONE] {model_name} saved to {args.out} in {out_obj['elapsed_s']}s ===")


if __name__ == "__main__":
    main()
