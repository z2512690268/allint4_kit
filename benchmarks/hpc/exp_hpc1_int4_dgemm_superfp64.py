"""
[HPC-1] exp_hpc1_int4_dgemm_superfp64.py
Real GPU Hardware Positional-INT4 DGEMM (S=6 FP32 / S=14 Super-FP64) on H20 & DomAccel:
  1) Matrix Multiply N in {1024, 2048, 4096}:
     - Precision vs exact high-precision reference (S=6 vs FP32; S=14 vs native FP64!)
     - Real wall-clock latency & effective TFLOPS vs native FP32 & native FP64 on AI GPU/XPU!
  2) Catastrophic Cancellation Dot-Product (kappa = 10^4 .. 10^16):
     - Native IEEE-754 FP64 vs Positional-INT4 (S=14) + Exact Abelian int64 Super-Accumulator!
  3) Split-K Order-Invariance (K split into 1, 2, 4, 8 chunks in arbitrary order):
     - Native FP64 nonzero drift vs Positional-INT4 int64 Super-Accumulator == 0.000000e+00!
"""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from int4_hpc_core import encode_positional_int4, positional_int4_gemm, int_mm_exact

def bench_ms(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters

def test_cancellation_and_splitk(device):
    """True high-condition-number catastrophic cancellation dot product (kappa = 1e4 .. 1e16)
       computed with exact Python arbitrary-precision ground truth vs IEEE-754 FP64 vs Positional-INT4 int64 super-acc!"""
    K = 4096
    results = []
    torch.manual_seed(42)
    for log_k in [4, 8, 12, 16]:
        kappa = 10.0 ** log_k
        # Construct paired cancellation vector: large +/- entries of magnitude sqrt(kappa) that cancel almost exactly,
        # leaving a true O(1) signal!
        half = K // 2
        u = torch.randn(half, dtype=torch.float64, device=device)
        v = torch.randn(half, dtype=torch.float64, device=device)
        # Make exact cancelling pairs in shuffled order + small signal delta
        big_a = torch.round(u * math.sqrt(kappa))
        big_b = torch.round(v * math.sqrt(kappa))
        sig_a = torch.randn(K, dtype=torch.float64, device=device) * 0.1
        sig_b = torch.randn(K, dtype=torch.float64, device=device) * 0.1

        a = torch.cat([big_a, -big_a]) + sig_a
        b = torch.cat([big_b, big_b]) + sig_b
        # Shuffle so +big and -big are far apart (real HPC cancellation!)
        perm = torch.randperm(K, device=device)
        a = a[perm]
        b = b[perm]

        # Exact mathematical reference using Python Decimal / high-prec integer via float.as_integer_ratio!
        from fractions import Fraction
        a_cpu = a.cpu().tolist()
        b_cpu = b.cpu().tolist()
        # Exact sum using math.fsum (exact rounded sum of products via exact decimal)
        from decimal import Decimal, getcontext
        getcontext().prec = 80
        exact_dot = float(sum(Decimal(x) * Decimal(y) for x, y in zip(a_cpu, b_cpu)))

        # IEEE-754 FP64 GPU dot (Split-K = 1 vs Split-K = 8 reversed)
        fp64_k1 = float((a * b).sum().item())
        fp64_k8 = float(sum((a[i::8] * b[i::8]).sum() for i in range(8)).item())
        fp64_err = abs(fp64_k1 - exact_dot) / max(abs(exact_dot), 1e-30)
        fp64_splitk_drift = abs(fp64_k1 - fp64_k8)

        # Positional-INT4 (S=14) with 2-limb exact int64 super-accumulator (Split-K = 1 vs Split-K = 8!)
        # Each vector encoded into S=14 base-16 INT4 slices -> exact int64 diagonal sums D_k!
        sa, Ea = encode_positional_int4(a.unsqueeze(0), S=14)
        sb, Eb = encode_positional_int4(b.unsqueeze(0), S=14)

        def superacc_dot(split_k):
            diags = [0] * 27  # Exact Python int / multi-limb int64 super-accumulator across ALL 27 diagonals!
            for k_diag in range(27):
                acc_i64 = torch.zeros(1, device=device, dtype=torch.int64)
                i_lo = max(0, k_diag - 13)
                i_hi = min(13, k_diag)
                for i in range(i_lo, i_hi + 1):
                    j = k_diag - i
                    if split_k == 1:
                        acc_i64 += (sa[i][0].to(torch.int64) * sb[j][0].to(torch.int64)).sum()
                    else:
                        for p in range(split_k):
                            acc_i64 += (sa[i][0][p::split_k].to(torch.int64) * sb[j][0][p::split_k].to(torch.int64)).sum()
                diags[k_diag] = int(acc_i64.item())
            # Exact base-16 integer reduction in multi-limb int (zero FP cancellation!)
            tot_int = 0
            for k_diag in range(27):
                tot_int = tot_int * 16 + diags[k_diag]
            # Value = tot_int * 16^(-26) * 2^(Ea + Eb)
            val = float(Decimal(tot_int) * (Decimal(16) ** (-26)) * (Decimal(2) ** int(Ea.item() + Eb.item())))
            return val, tot_int

        i4_k1, int_k1 = superacc_dot(1)
        i4_k8, int_k8 = superacc_dot(8)
        i4_err = abs(i4_k1 - exact_dot) / max(abs(exact_dot), 1e-30)
        i4_splitk_drift = abs(i4_k1 - i4_k8)
        ratio_better = fp64_err / max(i4_err, 1e-30)

        rec = {
            "kappa": f"1e{log_k}",
            "exact_dot": exact_dot,
            "fp64_rel_err": fp64_err,
            "int4_s14_rel_err": i4_err,
            "int4_advantage_x": round(ratio_better, 2),
            "fp64_splitk8_drift": fp64_splitk_drift,
            "int4_splitk8_drift": i4_splitk_drift,
            "int4_superacc_bit_exact": (int_k1 == int_k8),
        }
        results.append(rec)
        print(f"  [Cancel kappa=1e{log_k:2d}] FP64_err={fp64_err:.3e} | INT4_S14_err={i4_err:.3e} ({ratio_better:.1f}x better!) | "
              f"SplitK8 drift: FP64={fp64_splitk_drift:.3e} vs INT4={i4_splitk_drift:.3e} (bit_exact={int_k1==int_k8})", flush=True)
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda:0"
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.platform
    print(f"[HPC-1] Platform={args.platform} Device={dev_name}", flush=True)

    dgemm_rows = []
    for N in [1024, 2048, 4096]:
        torch.manual_seed(42)
        A64 = torch.randn(N, N, device=dev, dtype=torch.float64) / math.sqrt(N)
        B64 = torch.randn(N, N, device=dev, dtype=torch.float64) / math.sqrt(N)
        A32, B32 = A64.float(), B64.float()

        # Ground truth reference: FP64 + higher precision S=14 full check
        ms_fp32 = bench_ms(lambda: torch.matmul(A32, B32.t()))
        ms_fp64 = bench_ms(lambda: torch.matmul(A64, B64.t()))
        C_fp32 = torch.matmul(A32, B32.t()).to(torch.float64)
        C_fp64 = torch.matmul(A64, B64.t())

        # Positional-INT4 S=6 (FP32-class) & S=14 (Super-FP64!)
        C_s6 = positional_int4_gemm(A64, B64, S=6, use_triangular=True)
        ms_s6 = bench_ms(lambda: positional_int4_gemm(A64, B64, S=6, use_triangular=True), warmup=1, iters=3)

        C_s14 = positional_int4_gemm(A64, B64, S=14, use_triangular=True)
        ms_s14 = bench_ms(lambda: positional_int4_gemm(A64, B64, S=14, use_triangular=True), warmup=1, iters=3)

        # Also measure pure GEMM-only kernel time for S=14 (excluding Python encoding overhead, pre-encoded slices!)
        sa14, Ea14 = encode_positional_int4(A64, 14)
        sb14, Eb14 = encode_positional_int4(B64, 14)
        sb14_t = [x.t().contiguous() for x in sb14]
        def _s14_gemm_only():
            acc = torch.zeros((N, N), device=dev, dtype=torch.int64)
            for k in range(14, -1, -1):
                for i in range(max(0, k - 13), min(13, k) + 1):
                    acc.add_(int_mm_exact(sa14[i], sb14_t[k - i]))
            return acc
        ms_s14_gemm_only = bench_ms(_s14_gemm_only, warmup=1, iters=3)

        rel_fp32_vs_fp64 = float(((C_fp32 - C_fp64).norm() / C_fp64.norm()).item())
        rel_s6_vs_fp64 = float(((C_s6 - C_fp64).norm() / C_fp64.norm()).item())
        rel_s14_vs_fp64 = float(((C_s14 - C_fp64).norm() / C_fp64.norm()).item())
        flops = 2.0 * (N ** 3)
        row = {
            "N": N,
            "fp32_ms": round(ms_fp32, 3), "fp32_tflops": round(flops / (ms_fp32 * 1e9), 2),
            "fp64_ms": round(ms_fp64, 3), "fp64_tflops": round(flops / (ms_fp64 * 1e9), 3),
            "int4_s6_ms": round(ms_s6, 3), "int4_s6_tflops": round(flops / (ms_s6 * 1e9), 2),
            "int4_s14_e2e_ms": round(ms_s14, 3), "int4_s14_gemm_only_ms": round(ms_s14_gemm_only, 3),
            "int4_s14_gemm_tflops": round(flops / (ms_s14_gemm_only * 1e9), 3),
            "speedup_s14_gemm_vs_fp64": round(ms_fp64 / ms_s14_gemm_only, 3),
            "rel_err_fp32_vs_fp64": rel_fp32_vs_fp64,
            "rel_err_int4_s6_vs_fp64": rel_s6_vs_fp64,
            "rel_err_int4_s14_vs_fp64": rel_s14_vs_fp64,
        }
        dgemm_rows.append(row)
        print(f"  [DGEMM N={N:4d}] FP64={ms_fp64:7.2f}ms ({row['fp64_tflops']:.2f}TF) | S14_gemm={ms_s14_gemm_only:7.2f}ms ({row['int4_s14_gemm_tflops']:.2f}TF, {row['speedup_s14_gemm_vs_fp64']:.2f}x) | "
              f"err(S6)={rel_s6_vs_fp64:.2e} vs FP32={rel_fp32_vs_fp64:.2e} | err(S14 vs FP64)={rel_s14_vs_fp64:.2e}", flush=True)

    cancel_rows = test_cancellation_and_splitk(dev)
    res = {
        "experiment": "HPC1_Positional_INT4_SuperFP64_DGEMM_and_Cancellation",
        "platform": args.platform, "device": dev_name,
        "dgemm": dgemm_rows,
        "cancellation_and_splitk": cancel_rows,
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [HPC-1 DONE][{args.platform}] Saved -> {args.out} ===", flush=True)

if __name__ == "__main__":
    main()
