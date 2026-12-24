#!/usr/bin/env python3
"""
Standalone 1-File Reproducibility Script for:
  "How Many Bits Does Intelligence Need? A Three-Term First-Principles Law
   Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips"

Zero dependency on the full repository. Runs in ~6 seconds on ANY laptop CPU
(requires only `numpy` and `torch`) to verify all three terms of the master law:
  1. Term 1 (C_fmt): Head-to-head S=1 vs S=2 Hole-Free Radix-16 INT4 vs FP4_E2M1
     under E8M0 + H_128 (K=4096 dot products).
  2. Term 2 & Term 3 (Pre-Registered Prediction -> Blind Verification):
     Trains a 12-layer ResMLP, locks exact zero-free-parameter predictions of b*_unif, b*_WF,
     KL(b), and Flips(b) BEFORE running any quantization, then blind-tests on 80,000 samples.
  3. 7nm System Energy Breakeven rho* (Mixed T1/T2 vs Static INT8 across batch reuse R).

Usage:
  python3 benchmarks/reproduce_three_term_law.py
  python3 benchmarks/reproduce_three_term_law.py --skip-nn   # Term 1 + 7nm energy only (<1s)
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FP4_GRID = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def hadamard_128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(128.0)


def quant_e8m0_ceil(s_raw: np.ndarray) -> np.ndarray:
    out = np.zeros_like(s_raw, dtype=np.float64)
    nz = s_raw > 0
    out[nz] = np.exp2(np.ceil(np.log2(s_raw[nz])))
    return out


def q_holefree_int4(x: np.ndarray, slices: int) -> np.ndarray:
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    max_pos = 8.0 - (16.0 ** (-(slices - 1)))
    s = quant_e8m0_ceil(amax / max_pos)
    step = np.where(s > 0, s * (16.0 ** (-(slices - 1))), 1.0)
    qmin, qmax = -(1 << (4 * slices - 1)), (1 << (4 * slices - 1)) - 1
    return np.where(s > 0, np.clip(np.rint(x / step), qmin, qmax) * step, 0.0)


def q_fp4_e2m1(x: np.ndarray, slices: int, adaptive: bool = False) -> np.ndarray:
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    s0 = quant_e8m0_ceil(amax / 6.0)
    s0_safe = np.where(s0 > 0, s0, 1.0)
    q0 = FP4_GRID[np.abs((x / s0_safe)[..., None] - FP4_GRID).argmin(axis=-1)]
    rec0 = np.where(s0 > 0, q0 * s0_safe, 0.0)
    if slices == 1:
        return rec0
    rem = x - rec0
    if adaptive:
        s1 = quant_e8m0_ceil(np.max(np.abs(rem), axis=-1, keepdims=True) / 6.0)
        s1_safe = np.where(s1 > 0, s1, 1.0)
        q1 = FP4_GRID[np.abs((rem / s1_safe)[..., None] - FP4_GRID).argmin(axis=-1)]
        return rec0 + np.where(s1 > 0, q1 * s1_safe, 0.0)
    s1 = s0_safe / 4.0
    q1 = FP4_GRID[np.abs((rem / s1)[..., None] - FP4_GRID).argmin(axis=-1)]
    return rec0 + np.where(s0 > 0, q1 * s1, 0.0)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    return 10.0 * math.log10(float(np.mean(ref ** 2)) / max(float(np.mean((ref - approx) ** 2)), 1e-30))


def run_term1_format_verification():
    print("\n=== [1/3] TERM 1: S=1 vs S=2 HOLE-FREE INT4 vs FP4_E2M1 (G=128, E8M0 + H128, K=4096) ===")
    rng = np.random.default_rng(20261224)
    H = hadamard_128()
    N, K, G = 128, 4096, 128
    print(f"{'Distribution':<24} | {'S1 INT4':>8} {'S1 FP4':>8} | {'S2 INT4':>8} {'S2 FP4/4':>8} {'S2 FP4Ad':>8} {'INT4-FP4Ad':>10}")
    print("-" * 88)
    for name in ("Gaussian", "Laplace", "LLM-ChannelOutlier"):
        if name == "Gaussian":
            xr, yr = rng.standard_normal((N, K // G, G)), rng.standard_normal((N, K // G, G))
        elif name == "Laplace":
            xr = rng.laplace(0, 1 / math.sqrt(2), (N, K // G, G))
            yr = rng.laplace(0, 1 / math.sqrt(2), (N, K // G, G))
        else:
            xr, yr = rng.standard_normal((N, K // G, G)), rng.standard_normal((N, K // G, G))
            xr[..., 0] *= 50.0; yr[..., 0] *= 50.0
            xr /= np.std(xr); yr /= np.std(yr)
        dot_ref = np.sum(xr * yr, axis=(1, 2))
        x, y = xr @ H.T, yr @ H.T
        s1_i = sqnr_db(dot_ref, np.sum(q_holefree_int4(x, 1) * q_holefree_int4(y, 1), axis=(1, 2)))
        s1_f = sqnr_db(dot_ref, np.sum(q_fp4_e2m1(x, 1) * q_fp4_e2m1(y, 1), axis=(1, 2)))
        s2_i = sqnr_db(dot_ref, np.sum(q_holefree_int4(x, 2) * q_holefree_int4(y, 2), axis=(1, 2)))
        s2_ff = sqnr_db(dot_ref, np.sum(q_fp4_e2m1(x, 2, False) * q_fp4_e2m1(y, 2, False), axis=(1, 2)))
        s2_fa = sqnr_db(dot_ref, np.sum(q_fp4_e2m1(x, 2, True) * q_fp4_e2m1(y, 2, True), axis=(1, 2)))
        print(f"{name:<24} | {s1_i:8.2f} {s1_f:8.2f} | {s2_i:8.2f} {s2_ff:8.2f} {s2_fa:8.2f} {s2_i - s2_fa:+9.2f}dB")


def run_term2_term3_preregistered():
    print("\n=== [2/3] TERM 2 & 3: PRE-REGISTERED 3-TERM LAW PREDICTION -> BLIND TEST (N_test=80,000) ===")
    torch.manual_seed(2026)
    D, L, K = 64, 12, 4
    W_true = torch.randn(D, K) * 0.55
    X_tr = torch.randn(4000, D)
    y_tr = (X_tr @ W_true + 1.1 * torch.randn(4000, K)).argmax(-1)
    X_te = torch.randn(80000, D)
    y_te = (X_te @ W_true + 1.1 * torch.randn(80000, K)).argmax(-1)

    class ResMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(D, D, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(L)])
            self.register_buffer("s", torch.tensor([1.0, 0.7, 0.15, 0.12, 0.10, 0.08, 0.08, 0.10, 0.12, 0.15, 0.7, 1.0]))
            self.head = nn.Linear(D, K, bias=False)

        def forward(self, x):
            h = F.silu(self.in_proj(x))
            for i, lin in enumerate(self.blocks):
                h = h + self.s[i] * F.silu(lin(h))
            return self.head(h)

    model = ResMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    for _ in range(12):
        perm = torch.randperm(4000)
        for i in range(0, 4000, 128):
            idx = perm[i : i + 128]
            loss = F.cross_entropy(model(X_tr[idx]), y_tr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()

    with torch.no_grad():
        z0 = torch.cat([model(X_te[i : i + 4096]) for i in range(0, 80000, 4096)], dim=0)
        p0 = F.softmax(z0.double(), dim=-1)
        pred0 = z0.argmax(-1)
        G_bar = float((1.0 - (p0 ** 2).sum(-1)).mean().item())
        t2v, t2i = torch.topk(z0, 2, dim=-1)
        delta = (t2v[:, 0] - t2v[:, 1]).numpy()
        in_top2 = ((y_te == t2i[:, 0]) | (y_te == t2i[:, 1])).numpy()
        bw = 0.08
        near = delta < bw
        p_d0 = float(np.mean(near) / bw)
        rho_tie = float(np.mean(in_top2[near]))
        kappa = rho_tie * math.sqrt(2.0 / (math.pi * G_bar)) * p_d0

    from torch.func import vmap, grad, functional_call
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}
    fisher = [torch.zeros_like(lin.weight, dtype=torch.float64) for lin in model.blocks]

    def lp_k(p_dict, x_single, k_idx):
        return F.log_softmax(functional_call(model, (p_dict, buffers), (x_single.unsqueeze(0),)).squeeze(0), dim=-1)[k_idx]

    gfn = vmap(grad(lp_k), in_dims=(None, 0, None))
    for s in range(0, 2048, 256):
        xb = X_te[s : s + 256]
        with torch.no_grad():
            pb = F.softmax(model(xb).double(), dim=-1)
        for k in range(K):
            gd = gfn(params, xb, k)
            wk = pb[:, k].double() / 2048.0
            for l_i in range(L):
                gl = gd[f"blocks.{l_i}.weight"].double()
                fisher[l_i] += torch.einsum("b,bij->ij", wk, gl * gl)

    lam = np.array([
        float((0.5 * fisher[i] * (lin.weight.detach().double().abs().amax(-1, keepdim=True) ** 2) / 3.0).sum().item())
        for i, lin in enumerate(model.blocks)
    ])
    n_l = np.array([lin.weight.numel() for lin in model.blocks], dtype=np.float64)
    N_tot = float(n_l.sum())
    lam_a = float(lam.sum() / N_tot)
    lam_g = float(np.exp(np.sum(n_l * np.log(lam / n_l)) / N_tot))
    eps = 0.005
    b_unif = 0.5 * math.log2(N_tot * lam_a) + math.log2(kappa / eps)
    b_wf = 0.5 * math.log2(N_tot * lam_g) + math.log2(kappa / eps)
    print(f"Pre-registered predictions for target Flip={eps*100:.3f}% (ZERO quantization executed yet):")
    print(f"  b*_uniform = {b_unif:.3f} bits | b*_KKT_WF = {b_wf:.3f} bits | Jensen saving = {b_unif - b_wf:.3f} bits")

    orig_w = [lin.weight.detach().clone() for lin in model.blocks]
    def blind_test(bits, n_seeds=10):
        kls, fls = [], []
        with torch.no_grad():
            for sd in range(n_seeds):
                g = torch.Generator().manual_seed(1000 + sd)
                for i, lin in enumerate(model.blocks):
                    w = orig_w[i]
                    step = 2.0 * w.abs().amax(-1, keepdim=True).clamp(min=1e-12) * (2.0 ** (-bits[i]))
                    u = (torch.rand(w.shape, generator=g) - 0.5) * step
                    lin.weight.copy_(torch.round((w + u) / step) * step - u)
                zq = torch.cat([model(X_te[i : i + 4096]) for i in range(0, 80000, 4096)], dim=0)
                lp0, lpq = F.log_softmax(z0.double(), -1), F.log_softmax(zq.double(), -1)
                kls.append(float((lp0.exp() * (lp0 - lpq)).sum(-1).mean().item()))
                fls.append(float(((pred0 == y_te) != (zq.argmax(-1) == y_te)).float().mean().item()))
            for i, lin in enumerate(model.blocks):
                lin.weight.copy_(orig_w[i])
        return float(np.mean(kls)), float(np.mean(fls))

    kl_u, fl_u = blind_test([b_unif] * L)
    kl_w, fl_w = blind_test((b_wf + 0.5 * np.log2((lam / n_l) / lam_g)).tolist())
    print(f"Blind verification (10 seeds x 80,000 samples):")
    print(f"  Uniform @ {b_unif:.3f}b -> Measured Flip = {fl_u*100:.4f}% (err {(fl_u-eps)/eps*100:+.2f}%), KL = {kl_u:.3e}")
    print(f"  KKT-WF  @ {b_wf:.3f}b -> Measured Flip = {fl_w*100:.4f}% (err {(fl_w-eps)/eps*100:+.2f}%), KL = {kl_w:.3e}")


def run_energy_breakeven():
    print("\n=== [3/3] 7nm SYSTEM ENERGY BREAKEVEN rho* (Mixed T1/T2 vs Static INT8) ===")
    e_i8, e_t2, e_t1 = 60.60, 61.53, 27.05
    print(f"Pure arithmetic (R->inf): rho* = {(e_i8 - e_t1)/(e_t2 - e_t1)*100:.2f}%")
    for R in (1, 32, 512):
        ei, e1, e2 = e_i8 + 8.0 * 3500.0 / R, e_t1 + 4.0 * 3500.0 / R, e_t2 + 8.0 * 3500.0 / R
        rho_star = (ei - e1) / (e2 - e1)
        save35 = (1.0 - (0.65 * e1 + 0.35 * e2) / ei) * 100.0
        print(f"  HBM3e+MAC (R={R:3d}): rho* = {rho_star*100:5.2f}%, net energy saving @ rho=35% = {save35:+5.1f}%")


if __name__ == "__main__":
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-nn", action="store_true")
    args = parser.parse_args()
    run_term1_format_verification()
    if not args.skip_nn:
        run_term2_term3_preregistered()
    run_energy_breakeven()
    print(f"\nDone in {time.time() - t0:.1f}s.")
