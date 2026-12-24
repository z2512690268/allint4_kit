#!/usr/bin/env python3
"""
P0-U7-CleanFactorial: Clean 2x2x2 Factorial Ablation of Theorem U7 + Everett vs Exact Integer Optimum Gap.

Decouples all 3 factors independently on Qwen3-4B and Llama-3.1-8B at budgets e/c(1) in {0.50, 1.00}:
  Factor 1 (Sensitivity): (Euclidean alpha_i^Euc)   vs (Global Fisher alpha_i^F)
  Factor 2 (Distortion):  (Gaussian const d1=0.01173) vs (Per-channel empirical d_{1,i})
  Factor 3 (Cost Model):  (Triangular c(k)=k+0.2*k(k+1)/2) vs (Quadratic c(k)=k+0.2*k^2)
Reports target-matrix actual mean bits, whole-model equivalent bits (100% transparent), Held-out PPL, KL vs BF16,
and exact Everett Lagrangian threshold vs exact integer-programming (DP) global optimum duality gap on M=16 slices.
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


def load_batches(tokenizer, jsonl_path: str, n_calib: int = 16, n_eval: int = 16):
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o.get("question", o.get("prompt", o.get("text", "")))
            a = o.get("answer", o.get("response", ""))
            t = (f"Question: {q}\nSolution: {a}" if a else str(q)).strip()
            if len(t) > 40:
                texts.append(t)
            if len(texts) >= (n_calib + n_eval) * 4:
                break
    ids = []
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    for t in texts:
        ids.extend(tokenizer.encode(t, add_special_tokens=False))
        ids.append(eos)
    c_need, e_need = n_calib * 128, n_eval * 256
    c_t = torch.tensor(ids[:c_need], dtype=torch.long).view(n_calib, 128)
    e_t = torch.tensor(ids[c_need : c_need + e_need], dtype=torch.long).view(n_eval, 256)
    return [c_t[i : i + 1] for i in range(n_calib)], [e_t[i : i + 2] for i in range(0, n_eval, 2)]


def get_targets(model: nn.Module):
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (name.endswith("down_proj") or name.endswith("o_proj")):
            out.append((name, mod))
    return out


def profile_x2_and_fisher(model, targets, calib_seqs, device):
    for p in model.parameters():
        p.requires_grad_(False)
    x2_s, fis_s, cnt = {}, {}, {}
    hooks = []
    hooks.append(model.get_input_embeddings().register_forward_hook(lambda _m, _i, o: o.detach().requires_grad_(True)))

    def mk(name):
        def fhook(_m, inp, _o):
            x = inp[0]
            xd = x.detach()
            x2 = (xd.float() ** 2).reshape(-1, xd.shape[-1])
            x2_s[name] = x2_s.get(name, 0) + x2.sum(dim=0, dtype=torch.float64).cpu()
            cnt[name] = cnt.get(name, 0) + x2.shape[0]
            def bhook(gx):
                prod = (gx.detach().float() * xd.float()).reshape(-1, xd.shape[-1])
                fis_s[name] = fis_s.get(name, 0) + (prod ** 2).sum(dim=0, dtype=torch.float64).cpu()
            x.register_hook(bhook)
        return fhook

    for name, mod in targets:
        hooks.append(mod.register_forward_hook(mk(name)))
    model.eval()
    for seq in calib_seqs:
        inp = seq.to(device)
        lg = model(inp, use_cache=False).logits[:, :-1, :].float()
        F.cross_entropy(lg.reshape(-1, lg.size(-1)), inp[:, 1:].reshape(-1), reduction="sum").backward()
    for h in hooks:
        h.remove()
    return (
        {k: (x2_s[k] / cnt[k]).float() for k in x2_s},
        {k: (fis_s[k] / cnt[k]).double() for k in fis_s},
    )


def compute_empirical_d1(W: torch.Tensor) -> np.ndarray:
    Wf = W.float()
    rm = Wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    step = rm / 7.5
    Q1 = torch.clamp(torch.round(Wf / step - 0.5) + 0.5, -7.5, 7.5) * step
    return (((Wf - Q1) ** 2).sum(dim=0) / (Wf ** 2).sum(dim=0).clamp(min=1e-12)).clamp(1e-6, 0.95).cpu().numpy().astype(np.float64)


def quantize_planes(W: torch.Tensor, states: np.ndarray) -> torch.Tensor:
    Wf = W.float()
    rm = Wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    Q = torch.zeros_like(Wf)
    st = torch.from_numpy(states).to(Wf.device)
    for k in (1, 2, 3):
        m = (st == k)
        if not m.any():
            continue
        hl = (1 << (4 * k - 1)) - 0.5
        step = rm / hl
        Q[:, m] = torch.clamp(torch.round(Wf[:, m] / step - 0.5) + 0.5, -hl, hl) * step
    return Q


def solve_everett(alpha: np.ndarray, d1_vec: np.ndarray, budget_ratio: float, cost_mode: str) -> Tuple[np.ndarray, float, float]:
    C = alpha.size
    ks = np.arange(4)
    if cost_mode == "triangular":
        c = np.array([0.0 if k == 0 else (1.0 * k + 0.2 * k * (k + 1) / 2.0) for k in ks], dtype=np.float64)
    else:
        c = np.array([0.0 if k == 0 else (1.0 * k + 0.2 * (k ** 2)) for k in ks], dtype=np.float64)
    c1 = c[1]
    e_max = budget_ratio * c1
    D = np.vstack([np.ones(C), d1_vec, d1_vec / 256.0, d1_vec / 65536.0])
    AD = D * alpha[None, :]

    def assign(mu):
        return np.argmin(AD + mu * c[:, None], axis=0)

    a_pos = alpha[alpha > 0]
    lo = (float(a_pos.min()) if a_pos.size else 1e-12) * 1e-8
    hi = float(alpha.max()) * 100.0 + 1e-12
    while float(np.mean(c[assign(hi)])) > e_max: hi *= 10.0
    while float(np.mean(c[assign(lo)])) < min(e_max, c[-1] * 0.999) and lo > 1e-300: lo *= 0.1
    for _ in range(70):
        mid = math.sqrt(lo * hi)
        if float(np.mean(c[assign(mid)])) > e_max: lo = mid
        else: hi = mid
    st = assign(hi)
    # Clean slack top-up
    slack = e_max * C - float(np.sum(c[st]))
    if slack >= c1 - 1e-9:
        z = np.where(st == 0)[0]
        if z.size > 0:
            order = z[np.argsort(-(alpha[z] * (1.0 - d1_vec[z])))]
            st[order[: min(z.size, int(math.floor((slack + 1e-9) / c1)))]] = 1
    actual_bits = float(np.mean(st) * 4.0)
    actual_e_ratio = float(np.mean(c[st])) / c1
    return st, actual_bits, actual_e_ratio


def audit_everett_vs_exact_dp_m16(alpha_full: np.ndarray, d1_full: np.ndarray, n_instances: int = 100, seed: int = 2026) -> Dict:
    """
    Exact Integer-Programming (DP) Global Optimum vs Everett Lagrangian Threshold on 100 real M=16 channel slices!
    Triangular integer tenths costs: c_int = [0, 12, 26, 42] (exact 10x of [0, 1.2, 2.6, 4.2]).
    Max budget for M=16 at e/c1=0.50 -> 16 * 6 = 96; at e/c1=1.00 -> 16 * 12 = 192.
    DP explores all 4^16 = 4,294,967,296 integer solutions EXACTLY!
    """
    rng = np.random.default_rng(seed)
    M = 16
    c_int = [0, 12, 26, 42]
    out = {}
    for br in (0.50, 1.00):
        B_int = int(round(M * br * 12))
        rel_gaps = []
        exact_matches = 0
        for _ in range(n_instances):
            idx = rng.choice(alpha_full.size, size=M, replace=False)
            a = alpha_full[idx]
            d1 = d1_full[idx]
            D = np.vstack([np.ones(M), d1, d1 / 256.0, d1 / 65536.0])  # (4, M)

            # 1) Exact DP global integer optimum
            dp = np.full(B_int + 1, float("inf"), dtype=np.float64)
            dp[0] = 0.0
            for j in range(M):
                new_dp = np.full(B_int + 1, float("inf"), dtype=np.float64)
                for k in range(4):
                    ck = c_int[k]
                    loss_jk = a[j] * D[k, j]
                    if ck <= B_int:
                        cand = dp[: B_int + 1 - ck] + loss_jk
                        new_dp[ck:] = np.minimum(new_dp[ck:], cand)
                dp = new_dp
            opt_loss = float(np.min(dp))

            # 2) Everett threshold solution
            st_ev, _, _ = solve_everett(a, d1, budget_ratio=br, cost_mode="triangular")
            ev_loss = float(sum(a[j] * D[st_ev[j], j] for j in range(M)))
            gap = max(0.0, (ev_loss - opt_loss) / max(opt_loss, 1e-30))
            rel_gaps.append(gap * 100.0)
            if gap < 1e-6:
                exact_matches += 1

        out[f"budget_{br:.2f}"] = {
            "M": M,
            "n_instances": n_instances,
            "search_space_size": 4 ** M,
            "exact_match_pct": round(100.0 * exact_matches / n_instances, 1),
            "median_duality_gap_pct": round(float(np.median(rel_gaps)), 4),
            "mean_duality_gap_pct": round(float(np.mean(rel_gaps)), 4),
            "p95_duality_gap_pct": round(float(np.percentile(rel_gaps, 95)), 4),
            "max_duality_gap_pct": round(float(np.max(rel_gaps)), 4),
        }
        print(
            f"  [Everett vs Exact IP DP (M=16, 4^16=4.29B) @ e/c1={br:.2f}] "
            f"ExactMatch={out[f'budget_{br:.2f}']['exact_match_pct']:.1f}% | "
            f"MedGap={out[f'budget_{br:.2f}']['median_duality_gap_pct']:.4f}% | "
            f"MeanGap={out[f'budget_{br:.2f}']['mean_duality_gap_pct']:.4f}% | "
            f"P95={out[f'budget_{br:.2f}']['p95_duality_gap_pct']:.4f}%"
        )
    return out


@torch.no_grad()
def eval_ppl_kl(model, eval_batches, device, ref_lps=None):
    model.eval()
    tot_nll = tot_kl = 0.0
    tot_tok = 0
    saved = [] if ref_lps is None else None
    for idx, b in enumerate(eval_batches):
        inp = b.to(device)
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
    return math.exp(min(20.0, tot_nll / max(1, tot_tok))), (tot_kl / max(1, tot_tok) if ref_lps else 0.0), saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--eval-jsonl", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mname = os.path.basename(args.model.rstrip("/"))
    print(f"=== [P0-U7-CleanFactorial] 2x2x2 Factorial on {mname} ({device}) ===")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    calib_seqs, eval_batches = load_batches(tok, args.eval_jsonl)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()

    targets = get_targets(model)
    total_model_params = sum(p.numel() for p in model.parameters())
    target_params = sum(mod.weight.numel() for _, mod in targets)
    target_frac = target_params / total_model_params
    print(f"  Total params: {total_model_params:,} | Target (down_proj+o_proj): {target_params:,} ({target_frac*100:.2f}% of model)")

    orig_w = {n: m.weight.detach().cpu().clone() for n, m in targets}
    bf16_ppl, _, ref_lps = eval_ppl_kl(model, eval_batches, device, ref_lps=None)
    print(f"  [Oracle BF16] PPL = {bf16_ppl:.4f}")

    x2_map, fis_map = profile_x2_and_fisher(model, targets, calib_seqs, device)
    a_euc_map, a_fis_map, d1_emp_map = {}, {}, {}
    for n, _m in targets:
        W_dev = orig_w[n].to(device)
        a_euc_map[n] = (x2_map[n] * (W_dev.float() ** 2).sum(dim=0).cpu()).numpy().astype(np.float64)
        a_fis_map[n] = fis_map[n].numpy().astype(np.float64)
        d1_emp_map[n] = compute_empirical_d1(W_dev)

    # Everett vs exact DP on M=16 real down_proj slices
    first_down = [n for n, _ in targets if n.endswith("down_proj")][len(targets) // 4]
    everett_gap = audit_everett_vs_exact_dp_m16(a_euc_map[first_down], d1_emp_map[first_down], n_instances=100)

    # Clean 2x2x2 Factorial across budgets {0.50, 1.00}
    factorial = []
    for br in (0.50, 1.00):
        print(f"\n  [Budget e/c(1) = {br:.2f}] 2x2x2 Clean Factorial:")
        for sens_name in ("Euclidean", "Fisher"):
            for d1_name in ("Gaussian_0.01173", "Empirical_d1_i"):
                for cost_name in ("triangular", "quadratic"):
                    tot_bits_weighted = 0.0
                    f0s, f1s, f2s = [], [], []
                    for n, mod in targets:
                        alpha = a_euc_map[n] if sens_name == "Euclidean" else a_fis_map[n]
                        d1_v = np.full_like(alpha, 0.01173) if d1_name == "Gaussian_0.01173" else d1_emp_map[n]
                        st, avg_b, _ = solve_everett(alpha, d1_v, budget_ratio=br, cost_mode=cost_name)
                        tot_bits_weighted += avg_b * mod.weight.numel()
                        f0s.append(float(np.mean(st == 0)))
                        f1s.append(float(np.mean(st == 1)))
                        f2s.append(float(np.mean(st >= 2)))
                        Q = quantize_planes(orig_w[n].to(device), st)
                        mod.weight.data.copy_(Q.to(torch.bfloat16))

                    ppl, kl, _ = eval_ppl_kl(model, eval_batches, device, ref_lps=ref_lps)
                    for n, mod in targets:
                        mod.weight.data.copy_(orig_w[n].to(device))

                    target_mean_bits = tot_bits_weighted / target_params
                    whole_model_bits = target_frac * target_mean_bits + (1.0 - target_frac) * 16.0
                    row = {
                        "budget_e_over_c1": br,
                        "sensitivity": sens_name,
                        "d1_model": d1_name,
                        "cost_model": cost_name,
                        "target_matrix_mean_bits": round(target_mean_bits, 4),
                        "whole_model_equiv_bits": round(whole_model_bits, 3),
                        "ppl": round(ppl, 4),
                        "kl_vs_bf16": round(kl, 6),
                        "mean_f0_pct": round(float(np.mean(f0s)) * 100.0, 2),
                        "mean_f1_pct": round(float(np.mean(f1s)) * 100.0, 2),
                        "mean_f2plus_pct": round(float(np.mean(f2s)) * 100.0, 2),
                    }
                    factorial.append(row)
                    print(
                        f"    ({sens_name:9s} | {d1_name:16s} | {cost_name:10s}) "
                        f"tgt={row['target_matrix_mean_bits']:4.2f}b (model={row['whole_model_equiv_bits']:5.2f}b) | "
                        f"PPL={row['ppl']:8.4f} KL={row['kl_vs_bf16']:.5f} | f0={row['mean_f0_pct']:5.2f}% f2+={row['mean_f2plus_pct']:5.2f}%"
                    )

    out = {
        "experiment": "P0-U7-CleanFactorial 2x2x2 Decoupled Ablation + Everett vs Exact IP DP Gap",
        "model": mname,
        "bf16_oracle_ppl": round(bf16_ppl, 4),
        "total_model_params": total_model_params,
        "target_params_down_o": target_params,
        "target_param_fraction_pct": round(target_frac * 100.0, 2),
        "everett_vs_exact_dp_m16": everett_gap,
        "factorial_2x2x2": factorial,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== [P0-U7-FACTORIAL DONE] {mname} saved to {args.out} in {out['elapsed_s']}s ===")


if __name__ == "__main__":
    main()
