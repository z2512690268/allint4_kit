"""
[HPC-1 & HPC-2 DomAccel UNLOCK] exp_hpc_dom_accel_true_fp64_unlock.py
Historical DomAccel research benchmark demonstrating empirical FP64-level accuracy (~1e-15 relative error
on well-scaled matrices) for DGEMM & HPL Dense Linear Solve on FP64-less Domestic AI Accelerator AI Silicon.
Note on scope: this historical script uses shared row-exponent scaling for speed on well-scaled inputs
and does NOT provide universal correctly-rounded IEEE-754 guarantees across extreme subnormals or
high dynamic-range row cancellation; for certified correctly-rounded IEEE-754 FP64, use the production
`AllInt4Engine(device=...).matmul(A, B, precision="fp64", certified_exact=True)` path in `allint4/hpc/allint4_hpc.py`.
Bypasses DomAccel's silent float64->FP32 demotion completely:
  - Host CPU float64 ldexp/rint -> S=14 signed INT4 [-8, +7] base-16 slice encoder (ZERO FP64 ops on XPU;
    uses host float64 ldexp/rint rather than bitwise uint64 bit-unpacking)
  - All 118 diagonal slice GEMMs (k=0..14 for S=14 slices: sum_{k=0}^{14} count(i+j=k, 0<=i,j<=13) = 118)
    execute on DomAccel XPU via FP32-emulated exact small-integer matmul (torch.float32, not native hardware INT4
    Tensor Core instructions) where |d_i| <= 8 -> |sum d_i d_j| <= 64*4096 = 262,144 << 2^24
    (100% BIT-EXACT integer dot products inside the FP32 significand!)
  - Exact Abelian int64 diagonal super-accumulator -> empirical ~1e-15 double-precision accuracy verified against CPU IEEE-754 FP64!
"""
import os, sys, json, time, math
import numpy as np
import torch

def encode_int4_s14_bitwise_cpu(X_np: np.ndarray, S: int = 14):
    """Host CPU float64 ldexp/rint encoder from IEEE-754 float64 numpy array -> S signed INT4 [-8,+7] int8 slices + row exp E.
       ZERO XPU float64 ops (note: uses host float64 ldexp/rint rather than bitwise uint64 bit-unpacking)."""
    amax = np.maximum(np.max(np.abs(X_np), axis=-1, keepdims=True), 1e-300)
    E = np.ceil(np.log2(amax / 6.0)).astype(np.int64)
    shift = 4 * (S - 1)
    # Exact scaled int64 mantissa: |X| / 2^(E - shift) <= 6 * 2^52 < 2^62
    scale_step = np.ldexp(np.ones_like(X_np, dtype=np.float64), (E - shift).astype(np.int32))
    M_i64 = np.rint(X_np / scale_step).astype(np.int64)
    slices = [None] * S
    rem = M_i64
    for s in range(S - 1, -1, -1):
        d = ((rem + 8) & 15) - 8
        slices[s] = d.astype(np.int8)
        rem = (rem - d) >> 4
    return slices, E

def dom_accel_int4_dgemm_true_fp64(A_np: np.ndarray, B_np: np.ndarray, S: int = 14, device="cuda:0"):
    """Historical benchmark executing A_np @ B_np.T to empirical ~1e-15 FP64 accuracy on well-scaled inputs on FP64-less DomAccel XPU.
       Every slice matmul executes on DomAccel XPU via FP32-emulated exact small-integer torch.matmul
       (|prod sum| <= 64*K << 2^24 -> ZERO rounding inside FP32 significand; not native INT4 Tensor Core instructions;
       for universal correctly-rounded IEEE-754 FP64 across extreme dynamic ranges, use AllInt4Engine(device=...).matmul(A, B, precision="fp64", certified_exact=True)."""
    t_enc0 = time.perf_counter()
    sa_cpu, Ea = encode_int4_s14_bitwise_cpu(A_np, S)
    sb_cpu, Eb = encode_int4_s14_bitwise_cpu(B_np, S)
    sa = [torch.from_numpy(x).to(device=device, dtype=torch.float32) for x in sa_cpu]
    sb_t = [torch.from_numpy(x.T.copy()).to(device=device, dtype=torch.float32) for x in sb_cpu]
    torch.cuda.synchronize()
    t_gemm0 = time.perf_counter()

    M, N = A_np.shape[0], B_np.shape[0]
    diags_cpu = [None] * (S + 1)
    # Execute all S*(S+1)/2 + (S-1) diagonal slice GEMMs (118 for S=14, k=0..14) via FP32-emulated exact small-integer matmul!
    for k in range(S, -1, -1):
        D_k = torch.zeros((M, N), device=device, dtype=torch.int64)
        for i in range(max(0, k - (S - 1)), min(S - 1, k) + 1):
            # Exact integer matmul on DomAccel: |a|, |b| <= 8, max sum <= 64*4096 = 262,144 << 2^24 (exact in FP32!)
            P = torch.matmul(sa[i], sb_t[k - i]).round().to(torch.int64)
            D_k.add_(P)
        diags_cpu[k] = D_k.cpu().numpy()
    torch.cuda.synchronize()
    t_gemm1 = time.perf_counter()

    # Exact compensated TwoSum reconstruction from exact int64 diagonals in true CPU FP64!
    out_hi = np.zeros((M, N), dtype=np.float64)
    out_lo = np.zeros((M, N), dtype=np.float64)
    for k in range(S, -1, -1):
        term = diags_cpu[k].astype(np.float64) * (16.0 ** (-k))
        s_new = out_hi + term
        v = s_new - out_hi
        out_lo += (out_hi - (s_new - v)) + (term - v)
        out_hi = s_new
    C_true = (out_hi + out_lo) * np.ldexp(1.0, (Ea + Eb.T).astype(np.int32))
    t_end = time.perf_counter()
    return C_true, (t_gemm1 - t_gemm0) * 1000.0, (t_end - t_enc0) * 1000.0

def run_dgemm_unlock():
    dev = "cuda:0"
    rows = []
    for N in [2048, 4096]:
        rng = np.random.default_rng(42)
        A_np = rng.standard_normal((N, N), dtype=np.float64) / math.sqrt(N)
        B_np = rng.standard_normal((N, N), dtype=np.float64) / math.sqrt(N)
        # True CPU IEEE-754 FP64 ground truth!
        C_cpu_fp64 = A_np @ B_np.T

        # DomAccel "native float64" (which DomAccel silently demotes to FP32!)
        A_xpu = torch.from_numpy(A_np).to(device=dev, dtype=torch.float64)
        B_xpu = torch.from_numpy(B_np).to(device=dev, dtype=torch.float64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        C_dom_accel_fake64 = torch.matmul(A_xpu, B_xpu.t()).cpu().numpy().astype(np.float64)
        torch.cuda.synchronize()
        ms_dom_accel_fake64 = (time.perf_counter() - t0) * 1000.0

        # OUR Positional-INT4 S=14 on DomAccel XPU!
        C_int4_s14, ms_gemm, ms_e2e = dom_accel_int4_dgemm_true_fp64(A_np, B_np, S=14, device=dev)

        norm_ref = np.linalg.norm(C_cpu_fp64)
        err_dom_accel_native = float(np.linalg.norm(C_dom_accel_fake64 - C_cpu_fp64) / norm_ref)
        err_int4_s14 = float(np.linalg.norm(C_int4_s14 - C_cpu_fp64) / norm_ref)
        flops = 2.0 * (N ** 3)
        rec = {
            "N": N,
            "dom_accel_native_fp64_ms": round(ms_dom_accel_fake64, 3),
            "dom_accel_native_fp64_rel_err_vs_cpu_fp64": err_dom_accel_native,
            "dom_accel_int4_s14_gemm_ms": round(ms_gemm, 3),
            "dom_accel_int4_s14_e2e_ms": round(ms_e2e, 3),
            "dom_accel_int4_s14_gemm_tflops": round(flops / (ms_gemm * 1e9), 3),
            "dom_accel_int4_s14_rel_err_vs_cpu_fp64": err_int4_s14,
            "precision_gain_vs_dom_accel_native_x": round(err_dom_accel_native / max(err_int4_s14, 1e-30), 1),
        }
        rows.append(rec)
        print(f"  [DomAccel-UNLOCK DGEMM N={N}] DomAccel-Native err={err_dom_accel_native:.2e} (FP32 demoted!) | "
              f"DomAccel-INT4-S14 (118 FP32-emulated exact small-int GEMMs) err={err_int4_s14:.2e} ({rec['precision_gain_vs_dom_accel_native_x']:.0f}x MORE ACCURATE!) | "
              f"gemm={ms_gemm:.1f}ms ({rec['dom_accel_int4_s14_gemm_tflops']:.3f} TFLOPS)", flush=True)
    out = "./hpc/hpc1_dom_accel_true_fp64_unlock.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"experiment": "HPC1_DomAccel_ZeroFP64Silicon_TrueFP64_Unlock", "dgemm": rows}, f, indent=2)
    print(f"=== [DomAccel DGEMM UNLOCK DONE] -> {out} ===", flush=True)

def run_hpl_unlock():
    dev = "cuda:0"
    N = 2048
    rng = np.random.default_rng(42)
    A_np = rng.standard_normal((N, N), dtype=np.float64) / math.sqrt(N) + 2.0 * np.eye(N, dtype=np.float64)
    x_true = rng.standard_normal(N, dtype=np.float64)
    b_np = A_np @ x_true
    norm_A = float(np.linalg.norm(A_np))
    norm_b = float(np.linalg.norm(b_np))

    # 1) DomAccel Native "torch.float64" solve -> stalls at ~1e-8 (FP32)!
    t0 = time.perf_counter()
    x_dom_accel_nat = torch.linalg.solve(torch.from_numpy(A_np).to(dev, torch.float64),
                                    torch.from_numpy(b_np).to(dev, torch.float64)).cpu().numpy().astype(np.float64)
    torch.cuda.synchronize()
    t_nat = time.perf_counter() - t0
    res_nat = float(np.linalg.norm(b_np - A_np @ x_dom_accel_nat) / (norm_A * np.linalg.norm(x_dom_accel_nat) + norm_b))

    # 2) DomAccel INT4-LU-IR (S_in=3 LU on DomAccel XPU + S_out=14 118-GEMM FP32-emulated exact small-integer XPU residual!)
    t0 = time.perf_counter()
    # Pre-encode A slices ONCE onto DomAccel XPU (host float64 ldexp/rint encoder)!
    sa_cpu, Ea = encode_int4_s14_bitwise_cpu(A_np, S=14)
    sa_xpu = [torch.from_numpy(s).to(dev, torch.float32) for s in sa_cpu]
    # S_in=3 quantized matrix for fast LU on DomAccel XPU
    A_s3 = sum(sa_cpu[s].astype(np.float64) * (16.0 ** (-s)) for s in range(2, -1, -1)) * np.ldexp(1.0, Ea.astype(np.int32))
    LU, piv = torch.linalg.lu_factor(torch.from_numpy(A_s3).to(dev, torch.float32))
    x = torch.linalg.lu_solve(LU, piv, torch.from_numpy(b_np).to(dev, torch.float32).unsqueeze(-1)).squeeze(-1).cpu().numpy().astype(np.float64)

    hist = []
    conv_it = None
    for it in range(1, 16):
        # Compute Ax using pure Positional-INT4 S=14 on DomAccel XPU!
        sx_cpu, Ex = encode_int4_s14_bitwise_cpu(x.reshape(1, -1), S=14)
        sx_xpu = [torch.from_numpy(s.T.copy()).to(dev, torch.float32) for s in sx_cpu]
        out_hi = np.zeros(N, dtype=np.float64)
        out_lo = np.zeros(N, dtype=np.float64)
        for k in range(14, -1, -1):
            D_k = torch.zeros((N, 1), device=dev, dtype=torch.int64)
            for i in range(max(0, k - 13), min(13, k) + 1):
                D_k.add_(torch.matmul(sa_xpu[i], sx_xpu[k - i]).round().to(torch.int64))
            term = D_k.squeeze(-1).cpu().numpy().astype(np.float64) * (16.0 ** (-k))
            sn = out_hi + term; v = sn - out_hi
            out_lo += (out_hi - (sn - v)) + (term - v); out_hi = sn
        Ax = (out_hi + out_lo) * np.ldexp(1.0, (Ea.squeeze(-1) + int(Ex[0, 0])).astype(np.int32))
        r = b_np - Ax
        rel_res = float(np.linalg.norm(r) / (norm_A * np.linalg.norm(x) + norm_b))
        hist.append({"iter": it, "rel_res": rel_res})
        if rel_res < 1e-15:
            conv_it = it
            break
        dx = torch.linalg.lu_solve(LU, piv, torch.from_numpy(r).to(dev, torch.float32).unsqueeze(-1)).squeeze(-1).cpu().numpy().astype(np.float64)
        x = x + dx
    t_ir = time.perf_counter() - t0
    rel_x = float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true))
    res = {
        "experiment": "HPC2_DomAccel_ZeroFP64Silicon_HPL_TrueFP64_Unlock",
        "N": N,
        "dom_accel_native_fp64_solve_s": round(t_nat, 4),
        "dom_accel_native_fp64_rel_res": res_nat,
        "dom_accel_int4_lu_ir_s3_s14_s": round(t_ir, 4),
        "dom_accel_int4_lu_ir_k": conv_it or 15,
        "dom_accel_int4_lu_ir_rel_res": hist[-1]["rel_res"],
        "dom_accel_int4_lu_ir_rel_x_err": rel_x,
        "residual_improvement_x": round(res_nat / max(hist[-1]["rel_res"], 1e-30), 1),
        "history": hist,
    }
    out = "./hpc/hpc2_dom_accel_hpl_unlock.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [DomAccel HPL UNLOCK DONE] Native={res_nat:.2e} -> INT4-LU-IR={hist[-1]['rel_res']:.2e} (k={conv_it}, {res['residual_improvement_x']:.0f}x BETTER!) -> {out} ===", flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dgemm":
        run_dgemm_unlock()
    else:
        run_hpl_unlock()
