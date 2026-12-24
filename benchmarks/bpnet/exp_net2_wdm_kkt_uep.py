"""
[Exp-Net2] Physical 4-bit ENOB / PAM-16 Noisy Cable & Optical WDM Channel -> Super-FP64 via Theorem U6 (KKT-UEP)
Strictly locks EQUAL Total Channel Uses (Total Physical Symbols / Total Bits) across all digital schemes!
Tests real H20 GPU matrix multiplication / scientific field vectors (N=1024, 2048) across physical channel SNR in
{18, 22, 26, 30, 34} dB, comparing 4 strictly fair schemes:
  1) Analog_Direct         : Direct continuous analog electrical/optical transmission -> hits physical ENOB wall (~10^-2)
  2) FP64_Uniform_FEC      : IEEE-754 64-bit uniform repetition/ECC coding -> exponent bit flips cause NaN/Inf/1e+300 catastrophes!
  3) BPNet_WDM_Uniform_FEC : S=14 Radix-16 Bit-Planes with uniform protection across all 14 planes (causal ablation!)
  4) BPNet_WDM_KKT_UEP     : Theorem U6 closed-form linear waterfilling r_a* = max(0, r_0* - (8*ln(2)/beta)*a)
                             allocating higher protection to MSB bit-planes (a=0,1,2...) and zero wasted repeats on LSB noise!
"""
import os, json, math, time, argparse
import torch

def pam16_channel_error_prob(snr_db: float, r_rep: int) -> float:
    """
    Physical PAM-16 (4-bit/symbol) AWGN symbol-error / bit-error physics with soft-combining / repetition coding r_rep >= 1.
    For PAM-M (M=16), average energy E_s = (M^2 - 1)/3 * d^2 = 85 * d^2 => d / sigma = sqrt(3 * SNR_lin / (M^2 - 1)) * sqrt(r_rep).
    Neighbor-symbol error probability: P_sym = 2 * (1 - 1/M) * Q(d / sigma) = (15/8) * erfc(sqrt(3 * r_rep * SNR_lin / 510)).
    Note: soft-combining r_rep physical channel uses multiplies effective SNR linearly by r_rep (exponential error decay exp(-beta * r_rep))!
    """
    if r_rep <= 0:
        return 0.5  # untransmitted plane -> zeroed/random
    snr_lin = 10.0 ** (snr_db / 10.0)
    # Effective argument for PAM-16 minimum-distance decision boundary (E_s = 85 * (d_min/2)^2 => d_min/(2*sigma) = sqrt(3*SNR/(M^2-1))?
    # Wait: levels {-15,-13,...,+15} have d_min=2, E_s = (M^2-1)/3 = 85 => SNR = E_s / (2*sigma^2) => (d_min/2)/(sqrt(2)*sigma) = sqrt(SNR / 85)!
    arg = math.sqrt((r_rep * snr_lin) / 85.0)
    p_sym = (15.0 / 8.0) * math.erfc(arg) * 0.5
    return min(0.9375, max(0.0, p_sym))

def solve_kkt_uep_theorem_u6(S: int, total_budget: int, snr_db: float):
    """
    Theorem U6 Closed-Form Waterfilling:
      r_a* = max(0, r_0* - (8 * ln(2) / beta) * a),  where beta = SNR_lin / 85 (PAM-16 exponential error exponent!)
      subject to sum_{a=0}^{S-1} r_a = total_budget (integer channel uses per scalar!).
    Returns exact integer allocation r_int[0..S-1] summing to total_budget AND continuous theoretical r_cont[0..S-1]!
    """
    snr_lin = 10.0 ** (snr_db / 10.0)
    beta = snr_lin / 85.0  # exact PAM-16 Chernoff error exponent: P_sym(r) ~ exp(-beta * r)
    slope = (8.0 * math.log(2.0)) / max(1e-6, beta)

    # Exact 1D bisection for water-level r_0* so sum_a max(0, r_0* - slope * a) == total_budget
    lo, hi = 0.0, float(total_budget + S * slope + 10.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = sum(max(0.0, mid - slope * a) for a in range(S))
        if s < total_budget:
            lo = mid
        else:
            hi = mid
    r0_star = 0.5 * (lo + hi)
    r_cont = [max(0.0, r0_star - slope * a) for a in range(S)]

    # Round to integer channel uses summing to EXACT total_budget (largest remainder method, MSB tie-break)
    r_int = [int(math.floor(v)) for v in r_cont]
    rem = total_budget - sum(r_int)
    fracs = sorted(range(S), key=lambda a: (r_cont[a] - r_int[a], -a), reverse=True)
    for idx in range(rem):
        r_int[fracs[idx]] += 1
    assert sum(r_int) == total_budget
    return r_int, [round(v, 3) for v in r_cont], round(beta, 4), round(slope, 4)

def decompose_r16_vec(x: torch.Tensor, S: int):
    """Exact balanced radix-16 [-8, 7] decomposition of FP64 vector/matrix x into S int8 slices."""
    amax = float(x.abs().max().item())
    E = math.ceil(math.log2(max(1e-30, amax) / 7.0))
    s_hi = math.ldexp(1.0, E - 4 * 7)
    Q_hi = torch.round(x / s_hi).to(torch.int64)
    rem_lo = x - Q_hi.to(torch.float64) * s_hi
    S_lo = max(0, S - 8)
    s_lo = math.ldexp(1.0, E - 4 * (S - 1))
    Q_lo = torch.round(rem_lo / s_lo).to(torch.int64) if S_lo > 0 else None

    slices = [None] * S
    carry = torch.zeros_like(Q_hi)
    if S_lo > 0:
        cur = Q_lo
        for s in range(S - 1, 7, -1):
            d = cur & 15
            d = torch.where(d >= 8, d - 16, d)
            slices[s] = d.to(torch.int8)
            cur = (cur - d) >> 4
        carry = cur
    cur = Q_hi + carry
    for s in range(min(7, S - 1), -1, -1):
        d = cur & 15
        d = torch.where(d >= 8, d - 16, d)
        slices[s] = d.to(torch.int8)
        cur = (cur - d) >> 4
    return slices, E

def transmit_pam16_int4_plane(sl: torch.Tensor, snr_db: float, r_rep: int, gen: torch.Generator) -> torch.Tensor:
    """Real physical PAM-16 AWGN channel transmission of 1 signed INT4 [-8, 7] plane with r_rep channel uses (soft MRC combining!)."""
    if r_rep <= 0:
        return torch.zeros_like(sl)
    # Map integer digit d in [-8, 7] to PAM-16 constellation level L = 2*d + 1 in {-15, -13, ..., +15}
    # Average symbol power E_s = 85.0. Soft MRC combining of r_rep uses yields effective noise std = sqrt(85 / (2 * r_rep * SNR_lin))!
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma_eff = math.sqrt(85.0 / (2.0 * r_rep * snr_lin))
    tx = (2.0 * sl.float() + 1.0)
    rx = tx + torch.randn(tx.shape, generator=gen, device=tx.device, dtype=torch.float32) * sigma_eff
    # Optimal ML slicer back to [-8, 7]
    d_hat = torch.round((rx - 1.0) * 0.5).clamp(-8.0, 7.0).to(torch.int8)
    return d_hat

def transmit_fp64_uniform_pam16(x_fp64: torch.Tensor, snr_db: float, total_channel_uses: int, gen: torch.Generator) -> torch.Tensor:
    """
    Transmit IEEE-754 64-bit floats (16 nibbles = 64 bits) over the EXACT SAME PAM-16 physical channel
    with EQUAL total channel uses = total_channel_uses (distributed uniformly across the 16 IEEE-754 nibbles!).
    """
    # View FP64 raw bits as uint64 -> 16 nibbles of 4 bits each
    raw_u64 = x_fp64.view(torch.int64)
    snr_lin = 10.0 ** (snr_db / 10.0)
    # Exact equal total channel uses distributed uniformly across 16 nibbles: r_eff = total_channel_uses / 16.0
    r_eff = float(total_channel_uses) / 16.0
    sigma_eff = math.sqrt(85.0 / (2.0 * r_eff * snr_lin))
    out_u64 = torch.zeros_like(raw_u64)
    for nib in range(16):
        val = ((raw_u64 >> (4 * nib)) & 0xF).to(torch.float32)  # [0..15]
        tx = 2.0 * val - 15.0  # PAM-16 levels {-15, ..., +15}
        rx = tx + torch.randn(tx.shape, generator=gen, device=tx.device, dtype=torch.float32) * sigma_eff
        v_hat = torch.round((rx + 15.0) * 0.5).clamp(0.0, 15.0).to(torch.int64)
        out_u64 = out_u64 | (v_hat << (4 * nib))
    return out_u64.view(torch.float64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./outputs/exp_net2_wdm_kkt_uep.json")
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--n-trials", type=int, default=40)
    ap.add_argument("--budget-uses", type=int, default=28, help="Total physical PAM-16 channel uses per FP64 scalar (equal across ALL schemes!)")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = 14  # 56-bit super-FP64 positional bit-planes!
    B_tot = args.budget_uses  # e.g., 28 PAM-16 channel uses per scalar (2x avg over 14 planes; 1.75x over 16 IEEE-754 nibbles -> EXACTLY EQUAL TOTAL CHANNEL USES!)

    gen = torch.Generator(device=dev).manual_seed(2026)
    # Scientific matrix-vector workload: C = A @ B (N x N) or scientific field vector (N*32 scalars across n_trials trials!)
    # Run n_trials independent 1024-dim field vectors (total 40,960 scalars per SNR point) so median, p95, max, and catastrophe rate are rock-solid!
    N = args.N
    snrs = [18.0, 22.0, 26.0, 30.0, 34.0]
    results = []

    print(f"=== [Exp-Net2] PAM-16 Noisy Channel -> Super-FP64 (N={N}, trials={args.n_trials}, Equal Budget={B_tot} channel uses/scalar) ===", flush=True)
    for snr_db in snrs:
        snr_lin = 10.0 ** (snr_db / 10.0)
        r_kkt, r_cont, beta, slope = solve_kkt_uep_theorem_u6(S, B_tot, snr_db)
        # Uniform WDM allocation over S=14 planes summing to EXACT B_tot:
        r_unif = [B_tot // S + (1 if a < (B_tot % S) else 0) for a in range(S)]

        # Theoretical Theorem U6 MSE prediction: sum_a (P_sym(r_a) * 16^(-2*a))
        theo_mse_kkt = sum((pam16_channel_error_prob(snr_db, r_kkt[a]) if r_kkt[a] > 0 else 1.0) * (16.0 ** (-2 * a)) for a in range(S))
        theo_mse_unif = sum(pam16_channel_error_prob(snr_db, r_unif[a]) * (16.0 ** (-2 * a)) for a in range(S))

        errs = {"analog_direct": [], "fp64_uniform_fec": [], "bpnet_wdm_uniform": [], "bpnet_wdm_kkt_uep": []}
        cats = {"analog_direct": 0, "fp64_uniform_fec": 0, "bpnet_wdm_uniform": 0, "bpnet_wdm_kkt_uep": 0}

        for tr in range(args.n_trials):
            x = torch.randn(N, generator=gen, device=dev, dtype=torch.float64)
            x_norm = float(x.norm().item())

            # 1) Analog Direct over B_tot combined analog uses (physical ENOB=4-bit ADC/DAC quantization floor + thermal AWGN!)
            # Even with B_tot averaging, physical 4-bit ENOB DAC/ADC quantization floor limits analog fidelity to ~2^-4 / sqrt(12) ~ 1.8e-2!
            sigma_an = math.sqrt(float(x.pow(2).mean().item()) / (B_tot * snr_lin))
            # Physical 4-bit ENOB transceiver nonlinearity / quantization floor
            x_q4 = torch.round(x / (x.abs().max() / 7.5)).clamp(-8, 7) * (x.abs().max() / 7.5)
            x_an = x_q4 + torch.randn(N, generator=gen, device=dev, dtype=torch.float64) * sigma_an
            e_an = float((x_an - x).norm().item() / x_norm)
            errs["analog_direct"].append(e_an)
            if not math.isfinite(e_an) or e_an > 1.0: cats["analog_direct"] += 1

            # 2) IEEE-754 FP64 Uniform FEC (exact same B_tot channel uses!)
            x_fp = transmit_fp64_uniform_pam16(x, snr_db, B_tot, gen)
            diff_fp = x_fp - x
            if torch.isnan(diff_fp).any() or torch.isinf(diff_fp).any():
                e_fp = float("inf")
            else:
                e_fp = float(diff_fp.norm().item() / x_norm)
            errs["fp64_uniform_fec"].append(e_fp)
            if not math.isfinite(e_fp) or e_fp > 1.0: cats["fp64_uniform_fec"] += 1

            # Decompose once for both BP-Net WDM schemes (S=14 Radix-16 slices)
            slices, E = decompose_r16_vec(x, S)

            # 3) BP-Net WDM Uniform FEC (r_unif summing to B_tot)
            x_u = torch.zeros_like(x)
            for a in range(S):
                d_hat = transmit_pam16_int4_plane(slices[a], snr_db, r_unif[a], gen)
                x_u.add_(d_hat.to(torch.float64), alpha=math.ldexp(1.0, E - 4 * a))
            e_u = float((x_u - x).norm().item() / x_norm)
            errs["bpnet_wdm_uniform"].append(e_u)
            if not math.isfinite(e_u) or e_u > 1.0: cats["bpnet_wdm_uniform"] += 1

            # 4) BP-Net WDM KKT-UEP (Theorem U6 closed-form r_kkt summing to EXACT B_tot!)
            x_k = torch.zeros_like(x)
            for a in range(S):
                d_hat = transmit_pam16_int4_plane(slices[a], snr_db, r_kkt[a], gen)
                x_k.add_(d_hat.to(torch.float64), alpha=math.ldexp(1.0, E - 4 * a))
            e_k = float((x_k - x).norm().item() / x_norm)
            errs["bpnet_wdm_kkt_uep"].append(e_k)
            if not math.isfinite(e_k) or e_k > 1.0: cats["bpnet_wdm_kkt_uep"] += 1

        def stat_err(es, n_cat):
            s_all = sorted(es)
            n = len(s_all)
            med = s_all[n // 2]
            p95 = s_all[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
            mx = s_all[-1]
            def fmt(v): return "inf" if not math.isfinite(v) else float(f"{v:.4e}")
            return {
                "median_rel_err": fmt(med), "p95_rel_err": fmt(p95), "max_rel_err": fmt(mx),
                "catastrophe_rate_pct": round(100.0 * n_cat / n, 1),
            }

        row = {
            "snr_db": snr_db,
            "total_channel_uses_per_scalar": B_tot,
            "theorem_u6_beta": beta,
            "theorem_u6_slope": slope,
            "kkt_uep_r_int": r_kkt,
            "kkt_uep_r_cont": r_cont,
            "uniform_r_int": r_unif,
            "theory_rmse_kkt": float(f"{math.sqrt(max(1e-34, theo_mse_kkt)):.3e}"),
            "theory_rmse_unif": float(f"{math.sqrt(max(1e-34, theo_mse_unif)):.3e}"),
            "analog_direct": stat_err(errs["analog_direct"], cats["analog_direct"]),
            "fp64_uniform_fec": stat_err(errs["fp64_uniform_fec"], cats["fp64_uniform_fec"]),
            "bpnet_wdm_uniform": stat_err(errs["bpnet_wdm_uniform"], cats["bpnet_wdm_uniform"]),
            "bpnet_wdm_kkt_uep": stat_err(errs["bpnet_wdm_kkt_uep"], cats["bpnet_wdm_kkt_uep"]),
        }
        results.append(row)
        print(f"  SNR={snr_db:4.1f}dB | r_KKT={r_kkt} | Analog={row['analog_direct']['median_rel_err']} | FP64_Unif={row['fp64_uniform_fec']['median_rel_err']} (cat={row['fp64_uniform_fec']['catastrophe_rate_pct']}%) | WDM_Unif={row['bpnet_wdm_uniform']['median_rel_err']} (cat={row['bpnet_wdm_uniform']['catastrophe_rate_pct']}%) | KKT_UEP={row['bpnet_wdm_kkt_uep']['median_rel_err']} (p95={row['bpnet_wdm_kkt_uep']['p95_rel_err']}, cat={row['bpnet_wdm_kkt_uep']['catastrophe_rate_pct']}%)", flush=True)

    # Also run a real N=2048 matrix multiply (C = A @ B) transmitted over 26 dB PAM-16 noisy channel!
    print("\n=== [Exp-Net2 Matrix Bonus] N=2048 DGEMM over 26 dB PAM-16 Noisy Channel ===", flush=True)
    A = torch.randn(2048, 2048, generator=gen, device=dev, dtype=torch.float64)
    B_m = torch.randn(2048, 2048, generator=gen, device=dev, dtype=torch.float64)
    C_true = torch.mm(A, B_m)
    r_kkt26, _, _, _ = solve_kkt_uep_theorem_u6(S, B_tot, 26.0)
    r_unif26 = [B_tot // S] * S
    # Transmit A & B over noisy channel (FP64 Uniform vs WDM Uniform vs WDM KKT-UEP)
    A_fp = transmit_fp64_uniform_pam16(A, 26.0, B_tot, gen)
    B_fp = transmit_fp64_uniform_pam16(B_m, 26.0, B_tot, gen)
    C_fp = torch.mm(A_fp, B_fp)
    e_mat_fp = "inf" if (torch.isnan(C_fp).any() or torch.isinf(C_fp).any()) else float(f"{((C_fp - C_true).norm() / C_true.norm()).item():.4e}")

    def tx_mat_wdm(M, r_alloc):
        sl, E_m = decompose_r16_vec(M, S)
        out_m = torch.zeros_like(M)
        for a in range(S):
            d_h = transmit_pam16_int4_plane(sl[a], 26.0, r_alloc[a], gen)
            out_m.add_(d_h.to(torch.float64), alpha=math.ldexp(1.0, E_m - 4 * a))
        return out_m
    C_unif = torch.mm(tx_mat_wdm(A, r_unif26), tx_mat_wdm(B_m, r_unif26))
    C_kkt  = torch.mm(tx_mat_wdm(A, r_kkt26),  tx_mat_wdm(B_m, r_kkt26))
    e_mat_unif = float(f"{((C_unif - C_true).norm() / C_true.norm()).item():.4e}")
    e_mat_kkt  = float(f"{((C_kkt - C_true).norm() / C_true.norm()).item():.4e}")
    print(f"  N=2048 DGEMM @ 26dB: FP64_Unif={e_mat_fp} | WDM_Unif={e_mat_unif} | KKT_UEP={e_mat_kkt}", flush=True)

    out_obj = {
        "experiment": "Exp-Net2 Physical 4-bit ENOB / PAM-16 Noisy Channel -> Super-FP64 via Theorem U6 KKT-UEP",
        "N_vec": N, "n_trials_per_snr": args.n_trials, "S_bitplanes": S,
        "equal_budget_channel_uses_per_scalar": B_tot,
        "snr_sweep": results,
        "matrix_N2048_26dB": {"snr_db": 26.0, "fp64_uniform_rel_err": e_mat_fp, "wdm_uniform_rel_err": e_mat_unif, "wdm_kkt_uep_rel_err": e_mat_kkt},
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"=== [EXP-NET2 DONE] saved {args.out} in {out_obj['elapsed_s']}s ===", flush=True)

if __name__ == "__main__":
    main()
