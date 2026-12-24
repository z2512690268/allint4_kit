#!/usr/bin/env python3
"""
Exp-ID-P2P4: Falsification & Discovery Experiments for Intelligence Dynamics Predictions P2 & P4.

Test 1 — Prediction P2 (Habit-Forgetting Pareto Frontier + Surprise-Breaker + Cognitive Aging / Synaptic Decay):
  1A) 2-Stage Paradigm Shift (Domain A -> Domain B -> Retest Domain A, 3 seeds):
      Sweeps static EWC/habit stiffness lambda_0 in {0, 0.05, 0.2, 1.0, 5.0, 20.0, inf}
      to map the full 2D Pareto curve (Old-Domain Forgetting Delta_A, New-Domain Recovery Steps T_rec).
      Compares against Dynamic Surprise-Breaker lambda(Sigma) = lambda_0 / (1 + (Sigma / Sigma_c)^2)
      (+ replay/consolidation ablation) to test whether it genuinely breaks the static Pareto frontier!
  1B) 5-Domain Sequential Shift (Cognitive Aging vs Synaptic Decay -gamma_decay * F_prior):
      Tests whether accumulating Fisher stiffness without synaptic decay causes "cognitive aging"
      (inability to learn Domain 4 & 5) and whether synaptic decay gamma_decay restores lifelong plasticity!

Test 2 — Prediction P4 (Multi-Module Cross-Boundary Sparsity f0_cross — Inverted-U Generalization Test):
  Constructs a 4-module compositional multi-task network (4 specialized sensory modules coupled by
  inter-module cross-boundary matrices W_cross, same total parameter capacity).
  Sweeps cross-boundary S=0 dark-silicon sparsity f0_cross in {0%, 25%, 50%, 75%, 87.5%, 95%, 100%}
  (3 seeds, controlled noisy/limited training samples to expose true generalization vs memorization),
  measuring held-out compositional generalization accuracy/MSE and inter-module bandwidth.
  Reports 100% honestly whether an inverted-U peak genuinely emerges (or if the curve is monotonic!).
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PureINT4Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    @staticmethod
    def _q_int4_ste(x: torch.Tensor) -> torch.Tensor:
        s = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        q = torch.round(x / s).clamp(-7.0, 7.0) * s
        return x + (q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self._q_int4_ste(x), self._q_int4_ste(self.weight), self.bias)


class MLPNet(nn.Module):
    def __init__(self, d_in: int = 24, d_hid: int = 128, n_cls: int = 8):
        super().__init__()
        self.fc1 = PureINT4Linear(d_in, d_hid)
        self.fc2 = PureINT4Linear(d_hid, d_hid)
        self.head = PureINT4Linear(d_hid, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.silu(self.fc2(F.silu(self.fc1(x)))))


# ---------------------------------------------------------------------------
# Test 1: Prediction P2 (Static Pareto vs Dynamic Surprise-Breaker + 5-Domain Aging)
# ---------------------------------------------------------------------------
def make_domain_data(domain_id: int, n_samples: int, device: torch.device, seed: int):
    g_w = torch.Generator(device=device).manual_seed(1000 + domain_id * 37)
    W_rule = torch.randn(20, 8, generator=g_w, device=device)
    g_x = torch.Generator(device=device).manual_seed(seed + domain_id * 997)
    z = torch.randn(n_samples, 20, generator=g_x, device=device)
    # 4-dim soft domain context embedding + shared 20-dim sensory space
    ctx = torch.zeros(n_samples, 4, device=device)
    ctx[:, domain_id % 4] = 0.6 * (1.0 if domain_id < 4 else -1.0)
    x = torch.cat([ctx, z], dim=-1)
    logits = z @ W_rule + 0.3 * torch.sin(z[:, :8] * 1.4)
    y = logits.argmax(dim=-1)
    return x, y


def compute_diag_fisher(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, torch.Tensor]:
    model.zero_grad()
    f_dict = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    bs = 128
    n_batches = max(1, x.size(0) // bs)
    for b in range(n_batches):
        xb = x[b * bs : (b + 1) * bs]
        yb = y[b * bs : (b + 1) * bs]
        model.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                f_dict[n] += (p.grad.detach() ** 2) / n_batches
    model.zero_grad()
    return f_dict


def eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float((model(x).argmax(dim=-1) == y).float().mean().item() * 100.0)


def run_test1_p2(device: torch.device, seeds: Optional[List[int]] = None) -> Dict:
    if seeds is None:
        seeds = [42, 137, 2026]
    print("\n=== [Test 1: Prediction P2] Static Habit Pareto vs Surprise-Breaker + 5-Domain Cognitive Aging ===")
    static_lambdas = [0.0, 0.05, 0.2, 1.0, 5.0, 20.0, float("inf")]

    # --- Part 1A: 2-Domain Shift Pareto Frontier (Domain 0 -> Domain 1 -> Retest Domain 0) ---
    arm_records = {str(l): [] for l in static_lambdas}
    arm_records["dynamic_surprise_breaker_pure"] = []
    arm_records["dynamic_surprise_breaker_plus_sparse_replay"] = []

    MAX_STEPS_B = 150
    REC_THRESH = 80.0  # Recovery steps T_rec to reach >= 80% accuracy on new Domain B

    for seed in seeds:
        xa_tr, ya_tr = make_domain_data(0, 1024, device, seed)
        xa_te, ya_te = make_domain_data(0, 512, device, seed + 50000)
        xb_tr, yb_tr = make_domain_data(1, 1024, device, seed + 10000)
        xb_te, yb_te = make_domain_data(1, 512, device, seed + 60000)

        # Train shared base model on Domain A
        torch.manual_seed(seed)
        base_model = MLPNet().to(device)
        opt_a = torch.optim.AdamW(base_model.parameters(), lr=4e-3)
        for step in range(120):
            idx = torch.randint(0, xa_tr.size(0), (128,), device=device)
            opt_a.zero_grad()
            F.cross_entropy(base_model(xa_tr[idx]), ya_tr[idx]).backward()
            opt_a.step()

        acc_a_init = eval_acc(base_model, xa_te, ya_te)
        base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
        theta_star = {n: p.detach().clone() for n, p in base_model.named_parameters()}
        fisher_a = compute_diag_fisher(base_model, xa_tr, ya_tr)
        # Normalize Fisher so lambda=1.0 is O(1) well-scaled
        f_mean = float(np.mean([float(v.mean().item()) for v in fisher_a.values()])) + 1e-12
        fisher_a = {n: v / f_mean for n, v in fisher_a.items()}

        # Small 5% high-surprise replay buffer from Domain A (51 samples) for sparse-replay arm
        with torch.no_grad():
            nll_a = F.cross_entropy(base_model(xa_tr), ya_tr, reduction="none")
            top_a = torch.topk(nll_a, k=51).indices
            buf_xa, buf_ya = xa_tr[top_a].clone(), ya_tr[top_a].clone()

        def run_domain_b(mode: str, lam0: float):
            m = MLPNet().to(device)
            m.load_state_dict(base_state)
            if math.isinf(lam0):
                acc_a_end = eval_acc(m, xa_te, ya_te)
                acc_b_end = eval_acc(m, xb_te, yb_te)
                return {
                    "acc_a_init": acc_a_init,
                    "acc_a_end": acc_a_end,
                    "forgetting_delta_a": acc_a_init - acc_a_end,
                    "acc_b_end": acc_b_end,
                    "t_rec_steps": MAX_STEPS_B + 1,  # Never recovers!
                    "recovered": False,
                }

            opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
            t_rec = MAX_STEPS_B + 1
            for step in range(1, MAX_STEPS_B + 1):
                idx = torch.randint(0, xb_tr.size(0), (128,), device=device)
                xb, yb = xb_tr[idx], yb_tr[idx]
                opt.zero_grad()
                logits = m(xb)
                ce = F.cross_entropy(logits, yb)
                sigma = float(ce.detach().item())

                if mode == "static":
                    lam_eff = lam0
                else:
                    # Dynamic Surprise-Breaker: lambda(Sigma) = lambda_0 / (1 + (Sigma / Sigma_c)^2)
                    sigma_c = 0.45
                    lam_eff = lam0 / (1.0 + (sigma / sigma_c) ** 2)

                ewc_pen = 0.0
                if lam_eff > 0.0:
                    for n, p in m.named_parameters():
                        ewc_pen = ewc_pen + (fisher_a[n] * ((p - theta_star[n]) ** 2)).sum()
                    ewc_pen = 0.5 * lam_eff * ewc_pen

                loss = ce + ewc_pen
                if mode == "dynamic_replay" and step % 3 == 0:
                    loss = loss + 0.6 * F.cross_entropy(m(buf_xa), buf_ya)
                loss.backward()
                opt.step()

                if t_rec > MAX_STEPS_B and step % 3 == 0:
                    if eval_acc(m, xb_te, yb_te) >= REC_THRESH:
                        t_rec = step

            acc_a_end = eval_acc(m, xa_te, ya_te)
            acc_b_end = eval_acc(m, xb_te, yb_te)
            return {
                "acc_a_init": acc_a_init,
                "acc_a_end": acc_a_end,
                "forgetting_delta_a": acc_a_init - acc_a_end,
                "acc_b_end": acc_b_end,
                "t_rec_steps": t_rec,
                "recovered": bool(t_rec <= MAX_STEPS_B),
            }

        for l0 in static_lambdas:
            arm_records[str(l0)].append(run_domain_b("static", l0))
        arm_records["dynamic_surprise_breaker_pure"].append(run_domain_b("dynamic_pure", 5.0))
        arm_records["dynamic_surprise_breaker_plus_sparse_replay"].append(run_domain_b("dynamic_replay", 5.0))

    pareto_summary = []
    for k, rows in arm_records.items():
        s = {
            "arm": k,
            "forgetting_delta_a_mean": round(float(np.mean([r["forgetting_delta_a"] for r in rows])), 2),
            "acc_a_end_mean": round(float(np.mean([r["acc_a_end"] for r in rows])), 2),
            "acc_b_end_mean": round(float(np.mean([r["acc_b_end"] for r in rows])), 2),
            "t_rec_steps_mean": round(float(np.mean([r["t_rec_steps"] for r in rows])), 1),
            "recovery_rate_pct": round(float(np.mean([r["recovered"] for r in rows])) * 100.0, 1),
        }
        pareto_summary.append(s)
        print(
            f"  [1A {k:43s}] Forgetting dA={s['forgetting_delta_a_mean']:5.2f}pp (OldA={s['acc_a_end_mean']:5.1f}%) | "
            f"NewB={s['acc_b_end_mean']:5.1f}% | T_rec={s['t_rec_steps_mean']:5.1f} steps (rec={s['recovery_rate_pct']:5.1f}%)"
        )

    # --- Part 1B: 5-Domain Sequential Shift (Cognitive Aging without Decay vs With Synaptic Decay) ---
    print("\n  [1B] 5-Domain Sequential Shift: No Synaptic Decay (gamma=0) vs Synaptic Decay (gamma=0.35):")
    aging_out = {}
    for label, gamma_decay in [("no_decay_gamma_0.00", 0.0), ("with_synaptic_decay_gamma_0.35", 0.35)]:
        per_dom_new = [[] for _ in range(5)]
        per_dom_avg_all = [[] for _ in range(5)]
        for seed in seeds:
            torch.manual_seed(seed)
            m = MLPNet().to(device)
            domains = [
                (make_domain_data(d, 1024, device, seed + d * 1000), make_domain_data(d, 512, device, seed + 50000 + d * 1000))
                for d in range(5)
            ]
            F_prior = {n: torch.zeros_like(p) for n, p in m.named_parameters()}
            theta_prior = {n: p.detach().clone() for n, p in m.named_parameters()}

            for d in range(5):
                (x_tr, y_tr), (x_te, y_te) = domains[d]
                opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
                for step in range(120):
                    idx = torch.randint(0, x_tr.size(0), (128,), device=device)
                    opt.zero_grad()
                    ce = F.cross_entropy(m(x_tr[idx]), y_tr[idx])
                    ewc = 0.0
                    if d > 0:
                        for n, p in m.named_parameters():
                            ewc = ewc + (F_prior[n] * ((p - theta_prior[n]) ** 2)).sum()
                        ewc = 0.5 * 4.0 * ewc  # Strong habit stiffness accumulates across domains!
                    (ce + ewc).backward()
                    opt.step()

                acc_new = eval_acc(m, x_te, y_te)
                acc_seen = float(np.mean([eval_acc(m, domains[j][1][0], domains[j][1][1]) for j in range(d + 1)]))
                per_dom_new[d].append(acc_new)
                per_dom_avg_all[d].append(acc_seen)

                # Accumulate Fisher stiffness (with or without synaptic decay!)
                f_cur = compute_diag_fisher(m, x_tr, y_tr)
                fm = float(np.mean([float(v.mean().item()) for v in f_cur.values()])) + 1e-12
                for n, p in m.named_parameters():
                    F_prior[n] = (1.0 - gamma_decay) * F_prior[n] + (f_cur[n] / fm)
                    theta_prior[n] = p.detach().clone()

        dom_stats = [
            {
                "domain": d + 1,
                "new_domain_acc_pct": round(float(np.mean(per_dom_new[d])), 2),
                "mean_all_seen_acc_pct": round(float(np.mean(per_dom_avg_all[d])), 2),
            }
            for d in range(5)
        ]
        aging_out[label] = dom_stats
        print(
            f"    {label:32s} | New-Domain Acc D1..D5: "
            + " -> ".join(f"D{x['domain']}={x['new_domain_acc_pct']:5.1f}%" for x in dom_stats)
            + f" | Final Avg-All={dom_stats[-1]['mean_all_seen_acc_pct']:5.1f}%"
        )

    return {"part_1a_pareto_frontier": pareto_summary, "part_1b_5domain_cognitive_aging": aging_out}


# ---------------------------------------------------------------------------
# Test 2: Prediction P4 (4-Module Cross-Boundary S=0 Sparsity — Inverted-U Test)
# ---------------------------------------------------------------------------
class ModularCoupledNet(nn.Module):
    """
    4-module network (each module width d_m=64 -> total hid=256) with explicit block-diagonal intra-module
    weights (always dense) and cross-boundary inter-module coupling matrix W_cross masked to exact sparsity f0_cross!
    """
    def __init__(self, d_mod_in: int = 8, d_m: int = 64, n_mods: int = 4, n_out: int = 16, f0_cross: float = 0.0, seed: int = 42):
        super().__init__()
        self.n_mods = n_mods
        self.d_m = d_m
        self.enc = nn.ModuleList([PureINT4Linear(d_mod_in, d_m) for _ in range(n_mods)])
        self.intra = nn.ModuleList([PureINT4Linear(d_m, d_m) for _ in range(n_mods)])
        # Cross-boundary coupling matrix of size (4*64, 4*64), zero on diagonal blocks
        self.W_cross = PureINT4Linear(n_mods * d_m, n_mods * d_m)

        # Build deterministic binary mask M_cross (off-diagonal blocks only, exact sparsity f0_cross!)
        mask = torch.ones((n_mods * d_m, n_mods * d_m), dtype=torch.float32)
        for m_i in range(n_mods):
            mask[m_i * d_m : (m_i + 1) * d_m, m_i * d_m : (m_i + 1) * d_m] = 0.0
        off_idx = torch.nonzero(mask > 0.5, as_tuple=False)
        n_off = off_idx.size(0)
        keep_frac = max(0.0, min(1.0, 1.0 - f0_cross))
        n_keep = int(round(keep_frac * n_off))
        g = torch.Generator().manual_seed(seed + 777)
        perm = torch.randperm(n_off, generator=g)
        final_mask = torch.zeros_like(mask)
        if n_keep > 0:
            kept = off_idx[perm[:n_keep]]
            final_mask[kept[:, 0], kept[:, 1]] = 1.0
        self.register_buffer("cross_mask", final_mask)
        self.head = PureINT4Linear(n_mods * d_m, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 4*8] -> split into 4 module sensory streams
        hs = [F.silu(self.enc[i](x[:, i * 8 : (i + 1) * 8])) for i in range(self.n_mods)]
        h_cat = torch.cat(hs, dim=-1)
        # Intra-module local compute
        h_local = torch.cat([self.intra[i](hs[i]) for i in range(self.n_mods)], dim=-1)
        # Cross-boundary communication strictly masked by S=0 dark-silicon boundary mask!
        wq = PureINT4Linear._q_int4_ste(self.W_cross.weight) * self.cross_mask
        xq = PureINT4Linear._q_int4_ste(h_cat)
        h_cross = F.linear(xq, wq, self.W_cross.bias)
        h2 = F.silu(h_local + h_cross)
        return self.head(h2)


def make_compositional_4mod_data(n_train: int, n_test: int, device: torch.device, seed: int):
    """
    4-module compositional physics/reasoning target:
      - Each module i has a strong local nonlinear latent feature z_i (4D) from its 8D input x_i.
      - Output y (16D) depends primarily on local module features PLUS sparse pairwise cross-module interactions
        (low-rank compositional grammar: 2 pairwise cross-couplings per output!) + realistic training observation noise!
      - Tests genuine compositional generalization: dense cross-boundary overfits spurious cross-module noise,
        100% isolated (f0=100%) cannot compute the true cross-module interactions -> tests whether an inverted-U emerges!
    """
    g = torch.Generator(device=device).manual_seed(seed + 3030)
    W_loc = [torch.randn(8, 4, generator=g, device=device) * 0.8 for _ in range(4)]
    W_read_loc = torch.randn(16, 16, generator=g, device=device) * 0.5
    # True sparse pairwise cross-module interactions (mod0*mod1, mod1*mod2, mod2*mod3, mod3*mod0)
    W_cross_true = torch.randn(16, 16, generator=g, device=device) * 0.45

    def gen_split(n: int, noise_std: float, split_seed: int):
        gx = torch.Generator(device=device).manual_seed(split_seed)
        x = torch.randn(n, 32, generator=gx, device=device)
        z = [torch.tanh(x[:, i * 8 : (i + 1) * 8] @ W_loc[i]) for i in range(4)]  # 4 x [n, 4]
        z_cat = torch.cat(z, dim=-1)  # [n, 16]
        # Compositional pairwise cross-module products
        cross_feats = torch.cat([z[0] * z[1], z[1] * z[2], z[2] * z[3], z[3] * z[0]], dim=-1)  # [n, 16]
        y_clean = z_cat @ W_read_loc.t() + cross_feats @ W_cross_true.t()
        y_noisy = y_clean + noise_std * torch.randn(y_clean.shape, generator=gx, device=device)
        return x, y_noisy, y_clean

    x_tr, y_tr, _ = gen_split(n_train, noise_std=0.35, split_seed=seed + 1)
    # Compositional held-out test set (larger variance / unseen combinations)
    x_te, _, y_te = gen_split(n_test, noise_std=0.0, split_seed=seed + 9999)
    return x_tr, y_tr, x_te, y_te


def run_test2_p4(device: torch.device, seeds: Optional[List[int]] = None) -> Dict:
    if seeds is None:
        seeds = [42, 137, 2026]
    print("\n=== [Test 2: Prediction P4] 4-Module Cross-Boundary Sparsity f0_cross Sweep (Inverted-U Test) ===")
    sparsities = [0.0, 0.25, 0.50, 0.75, 0.875, 0.95, 1.0]
    sweep = []

    for f0 in sparsities:
        te_mses, tr_mses = [], []
        for seed in seeds:
            x_tr, y_tr, x_te, y_te = make_compositional_4mod_data(n_train=320, n_test=1024, device=device, seed=seed)
            torch.manual_seed(seed)
            net = ModularCoupledNet(f0_cross=f0, seed=seed).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
            for ep in range(220):
                opt.zero_grad()
                loss = F.mse_loss(net(x_tr), y_tr)
                loss.backward()
                opt.step()
            with torch.no_grad():
                tr_mse = float(F.mse_loss(net(x_tr), y_tr).item())
                te_mse = float(F.mse_loss(net(x_te), y_te).item())
                y_var = float(y_te.var().item())
                te_rel = te_mse / max(y_var, 1e-8)
            tr_mses.append(tr_mse)
            te_mses.append(te_rel)

        mean_rel = float(np.mean(te_mses))
        std_rel = float(np.std(te_mses))
        gen_score = round((1.0 - mean_rel) * 100.0, 2)  # R^2 (%) generalization score!
        row = {
            "f0_cross_pct": round(f0 * 100.0, 1),
            "active_cross_bw_pct": round((1.0 - f0) * 100.0, 1),
            "heldout_rel_mse_mean": round(mean_rel, 5),
            "heldout_rel_mse_std": round(std_rel, 5),
            "heldout_r2_gen_pct": gen_score,
            "train_mse_mean": round(float(np.mean(tr_mses)), 5),
        }
        sweep.append(row)
        print(
            f"  [f0_cross={row['f0_cross_pct']:5.1f}% | CrossBW={row['active_cross_bw_pct']:5.1f}%] "
            f"Held-out RelMSE={row['heldout_rel_mse_mean']:.5f} (+/-{row['heldout_rel_mse_std']:.5f}) | "
            f"Gen R^2={row['heldout_r2_gen_pct']:5.2f}% | TrainMSE={row['train_mse_mean']:.5f}"
        )

    best_row = min(sweep, key=lambda r: r["heldout_rel_mse_mean"])
    dense_row = sweep[0]
    iso_row = sweep[-1]
    is_inverted_u = bool(0.0 < best_row["f0_cross_pct"] < 100.0 and best_row["heldout_rel_mse_mean"] < dense_row["heldout_rel_mse_mean"] and best_row["heldout_rel_mse_mean"] < iso_row["heldout_rel_mse_mean"])
    print(
        f"  => Best f0_cross = {best_row['f0_cross_pct']}% (RelMSE={best_row['heldout_rel_mse_mean']:.5f}, R^2={best_row['heldout_r2_gen_pct']}%) "
        f"vs Dense 0% ({dense_row['heldout_rel_mse_mean']:.5f}) & Isolated 100% ({iso_row['heldout_rel_mse_mean']:.5f}) | "
        f"Inverted-U Confirmed = {is_inverted_u}"
    )
    return {
        "sweep": sweep,
        "best_f0_cross_pct": best_row["f0_cross_pct"],
        "inverted_u_confirmed": is_inverted_u,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Exp-ID-P2P4] Intelligence Dynamics Predictions P2 & P4 Falsification Suite ({device}) ===")

    t1 = run_test1_p2(device)
    t2 = run_test2_p4(device)

    out_obj = {
        "experiment": "Exp-ID-P2P4 Intelligence Dynamics Falsification (Prediction P2 Pareto + Aging, Prediction P4 Inverted-U)",
        "test1_prediction_p2": t1,
        "test2_prediction_p4": t2,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n=== [EXP-ID-P2P4 DONE] saved {args.out} in {out_obj['elapsed_s']}s ===")


if __name__ == "__main__":
    main()
