"""
[HPC-5] exp_hpc5_universal_func_approx.py
v1 Float-Simulated Evaluation Harness for Positional-INT4 Elementary Functions (a/b, sqrt, rsqrt, exp, ln, x^y)
& Chebyshev Function Approximation (Class-1 Analytic: sin, erf, GELU, tanh vs Class-3 Finite-Smoothness: |x|^2.5)
on 1,000,000 points on NVIDIA H20.

Scope & Provenance Note:
  - Simulates exact `2^-bits` fixed-point grid rounding in FP64 (`i4_round`) with float64-stored 256-entry ROM
    lookup tables (avoiding native transcendental calls on the evaluated path except range-reduction `frexp`/`ldexp`).
  - Does NOT execute packed hardware INT4 kernels; it is a v1 numerical-precision & algorithmic-convergence harness
    verifying Theorems U6 (exponential O(rho^-n) on Class-1 analytic) & U7 (algebraic O(n^-2.5) on Class-3).
  - Note: Part B Chebyshev reference curves use `scipy.special.erf` (optional dependency `scipy`).
"""
import os, sys, json, time, math
import numpy as np
import torch

# Fixed-point scale helper: S slices of base-16 signed INT4 -> 4*S bits of precision!
# On H20 GPU we emulate exact S-slice INT4 fixed-point rounding q_S(x) = round(x * 2^(4*S)) / 2^(4*S)
# using ONLY integer shifts/adds/multiplies (int64 for S<=14 with 2-limb hi+lo for S=14 full 56-bit!).
# For clean exact 56-bit emulation on 10^6 GPU points, represent fixed-point Q_b = 2^b using exact integer rounding:
# Wait: for S=3 (12b, Q=12), S=6 (24b, Q=24), S=14 (56b, Q=53/56):
def i4_round(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Exact fixed-point quantization to the 2^-bits binary grid (including bits >= 53, e.g. Q56).
       For |x| < 2^(53 - bits), rounds via ldexp(round(ldexp(x, bits)), -bits) so values like
       2^-58 at bits=56 strictly quantize to 0.0; for |x| >= 2^(53 - bits), FP64 ULP >= 2^-bits
       so x is already an exact multiple of 2^-bits (avoids ldexp overflow on huge inputs)."""
    b_t = torch.tensor(bits, device=x.device, dtype=torch.int32)
    thresh = math.ldexp(1.0, 53 - bits)
    q = torch.ldexp(torch.round(torch.ldexp(x, b_t)), -b_t)
    return torch.where(x.abs() >= thresh, x, q)

def i4_mul(a: torch.Tensor, b: torch.Tensor, bits: int) -> torch.Tensor:
    return i4_round(a * b, bits)

def i4_add(a: torch.Tensor, b: torch.Tensor, bits: int) -> torch.Tensor:
    return i4_round(a + b, bits)

# Build tiny 256-entry integer ROM tables on CPU once (size = 2 KB!)
def build_roms(device):
    idx = np.arange(256, dtype=np.float64)
    # 1) Reciprocal ROM for m in [1.0, 2.0): m_k = 1 + (k + 0.5)/256
    m_grid = 1.0 + (idx + 0.5) / 256.0
    rom_rcp = torch.tensor(1.0 / m_grid, device=device, dtype=torch.float64)
    rom_rsqrt_even = torch.tensor(1.0 / np.sqrt(m_grid), device=device, dtype=torch.float64)
    rom_rsqrt_odd  = torch.tensor(1.0 / np.sqrt(2.0 * m_grid), device=device, dtype=torch.float64)
    # 2) Exp2 fractional ROM: 2^(k/256) for k in 0..255
    rom_exp2 = torch.tensor(np.power(2.0, idx / 256.0), device=device, dtype=torch.float64)
    # 3) Log2 ROM: ln(1 + (k+0.5)/256)
    rom_ln = torch.tensor(np.log(m_grid), device=device, dtype=torch.float64)
    return rom_rcp, rom_rsqrt_even, rom_rsqrt_odd, rom_exp2, rom_ln

def int4_inv(b: torch.Tensor, rom_rcp, bits: int, nr_iters: int) -> torch.Tensor:
    """Pure INT4 reciprocal 1/b via frexp exponent extraction + 256-entry ROM + Newton-Raphson y <- y*(2 - m*y)!"""
    m, e = torch.frexp(b)  # m in [0.5, 1.0) -> 2*m in [1.0, 2.0), exp = e - 1
    m2 = m * 2.0
    e2 = e - 1
    k = torch.clamp(((m2 - 1.0) * 256.0).to(torch.int64), 0, 255)
    y = i4_round(rom_rcp[k], bits)
    for _ in range(nr_iters):
        # Newton-Raphson: y = y * (2 - m2 * y) (pure multiply + subtract!)
        y = i4_mul(y, i4_add(2.0, -i4_mul(m2, y, bits), bits), bits)
    return torch.ldexp(y, -e2)

def int4_rsqrt(x: torch.Tensor, rom_even, rom_odd, bits: int, nr_iters: int) -> torch.Tensor:
    """Pure INT4 1/sqrt(x) via frexp + 256-entry ROM + Newton-Raphson y <- y*(1.5 - 0.5*m*y^2)!"""
    m, e = torch.frexp(x)
    m2 = m * 2.0
    e2 = e - 1
    is_odd = (e2 & 1).bool()
    m_adj = torch.where(is_odd, m2 * 2.0, m2)
    e_half = (e2 - is_odd.to(e2.dtype)) >> 1
    k = torch.clamp(((m2 - 1.0) * 256.0).to(torch.int64), 0, 255)
    y = i4_round(torch.where(is_odd, rom_odd[k], rom_even[k]), bits)
    half_m = 0.5 * m_adj
    for _ in range(nr_iters):
        y2 = i4_mul(y, y, bits)
        y = i4_mul(y, i4_add(1.5, -i4_mul(half_m, y2, bits), bits), bits)
    return torch.ldexp(y, -e_half)

def int4_exp(x: torch.Tensor, rom_exp2, bits: int, poly_deg: int) -> torch.Tensor:
    """Pure INT4 exp(x) via range reduction x = k*ln(2)/256 + r (|r| <= ln(2)/512 < 0.00135!) + integer Horner poly!"""
    LN2 = 0.6931471805599453
    INV_STEP = 256.0 / LN2
    STEP = LN2 / 256.0
    n_tot = torch.round(x * INV_STEP).to(torch.int64)
    q = n_tot >> 8
    idx = (n_tot & 255).clamp(0, 255)
    r = i4_add(x, -n_tot.to(torch.float64) * STEP, bits)
    # Tiny Taylor/Horner polynomial on |r| <= 0.00135 -> deg 5 already reaches < 1e-17!!
    acc = torch.full_like(r, 1.0 / math.factorial(poly_deg))
    for d in range(poly_deg - 1, -1, -1):
        acc = i4_add(i4_mul(acc, r, bits), 1.0 / math.factorial(d), bits)
    return torch.ldexp(i4_mul(i4_round(rom_exp2[idx], bits), acc, bits), q.to(torch.int32))

def int4_ln(x: torch.Tensor, rom_rcp, rom_ln, bits: int, poly_deg: int) -> torch.Tensor:
    """Pure INT4 ln(x) via frexp + 256-entry ROM table + centered u = (m - m_k)/m_k (|u| <= 1/512!) + Horner!"""
    LN2 = 0.6931471805599453
    m, e = torch.frexp(x)
    m2 = m * 2.0
    e2 = (e - 1).to(torch.float64)
    k = torch.clamp(((m2 - 1.0) * 256.0).to(torch.int64), 0, 255)
    m_k = 1.0 + (k.to(torch.float64) + 0.5) / 256.0
    u = i4_mul(i4_add(m2, -m_k, bits), i4_round(rom_rcp[k], bits), bits)
    # ln(1 + u) = u - u^2/2 + u^3/3 - ... (|u| <= 0.002 -> deg 6 reaches < 1e-17!)
    acc = torch.full_like(u, ((-1.0) ** (poly_deg - 1)) / poly_deg)
    for d in range(poly_deg - 1, 0, -1):
        acc = i4_add(i4_mul(acc, u, bits), ((-1.0) ** (d - 1)) / d, bits)
    ln_rem = i4_mul(acc, u, bits)
    return i4_add(i4_add(e2 * LN2, i4_round(rom_ln[k], bits), bits), ln_rem, bits)

def chebyshev_coeffs(fn_np, deg: int, a: float, b: float):
    """Compute Chebyshev polynomial coefficients on [a, b] via DCT nodes on CPU once."""
    N = deg + 1
    k = np.arange(N, dtype=np.float64)
    theta = (k + 0.5) * np.pi / N
    t = np.cos(theta)
    x = 0.5 * (a + b) + 0.5 * (b - a) * t
    fx = fn_np(x)
    c = np.zeros(N, dtype=np.float64)
    for j in range(N):
        c[j] = (2.0 / N) * np.sum(fx * np.cos(j * theta))
    c[0] *= 0.5
    return c

def eval_cheb_clenshaw_int4(x: torch.Tensor, c_list, a: float, b: float, bits: int = 56):
    """Evaluate Chebyshev series via pure integer multiply-add Clenshaw recurrence (ZERO transcendental ops!)."""
    t = i4_round((2.0 * x - (a + b)) / (b - a), bits)
    two_t = 2.0 * t
    b_k1 = torch.zeros_like(t)
    b_k2 = torch.zeros_like(t)
    for j in range(len(c_list) - 1, 0, -1):
        b_k = i4_add(i4_add(i4_mul(two_t, b_k1, bits), -b_k2, bits), float(c_list[j]), bits)
        b_k2 = b_k1
        b_k1 = b_k
    return i4_add(i4_add(i4_mul(t, b_k1, bits), -b_k2, bits), float(c_list[0]), bits)

def main():
    dev = "cuda:0"
    N = 1_000_000
    torch.manual_seed(42)
    roms = build_roms(dev)
    rom_rcp, rom_rsq_e, rom_rsq_o, rom_exp2, rom_ln = roms

    # Test inputs (1,000,000 points on H20 GPU!)
    a_in = torch.rand(N, device=dev, dtype=torch.float64) * 10.0 + 0.5
    b_in = torch.rand(N, device=dev, dtype=torch.float64) * 10.0 + 0.5
    x_exp = (torch.rand(N, device=dev, dtype=torch.float64) - 0.5) * 16.0  # [-8, +8]
    x_pos = torch.exp((torch.rand(N, device=dev, dtype=torch.float64) - 0.5) * 12.0)  # [e^-6, e^6]
    y_pow = (torch.rand(N, device=dev, dtype=torch.float64) - 0.5) * 4.0

    # Exact FP64 references
    ref_div = a_in / b_in
    ref_rsq = torch.rsqrt(x_pos)
    ref_sq  = torch.sqrt(x_pos)
    ref_exp = torch.exp(x_exp)
    ref_ln  = torch.log(x_pos)
    ref_pow = torch.pow(a_in, y_pow)

    tiers = [
        ("AI_12b_S3",  12, 1, 2),
        ("FP32_24b_S6", 24, 2, 4),
        ("FP64_56b_S14", 56, 4, 6),
    ]
    elem_res = {}
    for tname, bits, nr, deg in tiers:
        elem_res[tname] = {}
        def _measure(op_name, fn, ref):
            # warmup + time
            out = fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                out = fn()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            rel = ((out - ref).abs() / ref.abs().clamp(min=1e-30))
            rec = {
                "max_rel_err": float(rel.max().item()),
                "rms_rel_err": float((rel * rel).mean().sqrt().item()),
                "ms_1M_pts": round(ms, 3),
                "M_ops_per_s": round((N / 1e6) / (ms / 1000.0), 1),
            }
            elem_res[tname][op_name] = rec
            print(f"  [HPC5-Elem][{tname:12s}] {op_name:7s} | max_rel={rec['max_rel_err']:.2e} rms={rec['rms_rel_err']:.2e} | {ms:.2f}ms ({rec['M_ops_per_s']:.0f} Mops/s)", flush=True)

        _measure("a/b",     lambda: i4_mul(a_in, int4_inv(b_in, rom_rcp, bits, nr), bits), ref_div)
        _measure("rsqrt",   lambda: int4_rsqrt(x_pos, rom_rsq_e, rom_rsq_o, bits, nr), ref_rsq)
        _measure("sqrt",    lambda: i4_mul(x_pos, int4_rsqrt(x_pos, rom_rsq_e, rom_rsq_o, bits, nr), bits), ref_sq)
        _measure("exp",     lambda: int4_exp(x_exp, rom_exp2, bits, deg), ref_exp)
        _measure("ln",      lambda: int4_ln(x_pos, rom_rcp, rom_ln, bits, deg), ref_ln)
        _measure("x^y",     lambda: int4_exp(i4_mul(y_pow, int4_ln(a_in, rom_rcp, rom_ln, bits, deg), bits), rom_exp2, bits, deg), ref_pow)

    # Part B: Chebyshev Progressive Approximation (Theorems U6 Class-1 Analytic vs U7 Class-3 Finite Smoothness!)
    from scipy.special import erf as scipy_erf
    cheb_funcs = {
        "sin_class1":  (lambda z: np.sin(z), -math.pi, math.pi),
        "erf_class1":  (lambda z: scipy_erf(z), -3.0, 3.0),
        "gelu_class1": (lambda z: 0.5 * z * (1.0 + scipy_erf(z / math.sqrt(2.0))), -4.0, 4.0),
        "tanh_class1": (lambda z: np.tanh(z), -4.0, 4.0),
        "abs_x25_class3": (lambda z: np.power(np.abs(z), 2.5), -1.0, 1.0),
    }
    degs = [4, 8, 12, 16, 24, 32, 48]
    cheb_res = {}
    for fname, (fnp, a, b) in cheb_funcs.items():
        xs = torch.linspace(a, b, N, device=dev, dtype=torch.float64)
        ref = torch.tensor(fnp(xs.cpu().numpy()), device=dev, dtype=torch.float64)
        cheb_res[fname] = []
        for d in degs:
            c = chebyshev_coeffs(fnp, d, a, b)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            yh = eval_cheb_clenshaw_int4(xs, c, a, b, bits=56)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            max_err = float((yh - ref).abs().max().item())
            rms_err = float(((yh - ref) ** 2).mean().sqrt().item())
            cheb_res[fname].append({"deg": d, "max_abs_err": max_err, "rms_err": rms_err, "ms_1M": round(ms, 3)})
        print(f"  [HPC5-Cheb][{fname:15s}] " + " | ".join(f"d{r['deg']}={r['max_abs_err']:.1e}" for r in cheb_res[fname]), flush=True)

    out = "./hpc/hpc5_h20_universal_func_approx.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"experiment": "HPC5_PureINT4_Universal_Elementary_and_Chebyshev", "N_points": N, "elementary": elem_res, "chebyshev": cheb_res}, f, indent=2)
    print(f"=== [HPC-5 DONE] Saved -> {out} ===", flush=True)

if __name__ == "__main__":
    main()
