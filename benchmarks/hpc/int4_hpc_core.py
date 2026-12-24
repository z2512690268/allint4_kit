"""
[Post-IEEE-754 Pure-INT4 Super-FP64 HPC Core] int4_hpc_core.py
Standalone v1 GPU benchmark harness for `exp_hpc1..3` (balanced signed Base-16 / Radix-2^4
Positional-INT4 slicing + `torch._int_mm` integer GEMM + Abelian `int64` diagonal accumulation).

Provenance Note:
  For the continuously audited v2/v3 production library — featuring pure-`int64` bitwise IEEE-754
  slice encoding (zero device float64 ops), overflow-free anti-diagonal super-limb folding,
  certified bit-exact FP64 (`S=12`) & DD106/FP128 solvers, and C++17 SIMD acceleration — see
  `allint4/hpc/allint4_hpc.py`.
"""
import math
import torch

def int_mm_exact(a_i8: torch.Tensor, b_i8_t: torch.Tensor) -> torch.Tensor:
    """Exact integer GEMM returning int64 on CUDA/XPU/CPU hardware.
       Uses hardware torch._int_mm when available (CUDA SM80+/SM90 INT8-TC),
       with an exact integer fallback (|a|, |b| <= 8 -> |dot| <= 64*K << 2^53)."""
    try:
        return torch._int_mm(a_i8, b_i8_t).to(torch.int64)
    except Exception:
        return torch.matmul(a_i8.to(torch.float64), b_i8_t.to(torch.float64)).round().to(torch.int64)

def encode_positional_int4(X: torch.Tensor, S: int):
    """Decompose FP64 tensor X [M, K] into shared row power-of-2 exponent E [M, 1]
       and S signed balanced base-16 INT4 digits d_s in [-8, +7] (stored in int8) such that:
         X_hat = 2^E * sum_{s=0}^{S-1} d_s * 16^(-s).

       Uses exact two's-complement balanced base-16 peeling on a 64-bit integer mantissa
       (valid for 1 <= S <= 16; at S=14 yields 56 bits > IEEE-754 FP64's 53-bit significand).
    """
    if not (1 <= S <= 16):
        raise ValueError(f"S must be in [1, 16] for int64 mantissa encoding, got S={S}")
    X64 = X.to(torch.float64)
    amax = X64.abs().amax(dim=-1, keepdim=True).clamp(min=1e-300)
    # Row power-of-2 exponent E such that amax / 2^E <= 6.0 -> |M_i64| <= 6 * 2^(4*(S-1)) < 2^63 for S <= 16
    shift = 4 * (S - 1)
    E = torch.ceil(torch.log2(amax / 6.0)).to(torch.int64)
    # Exponent-safe scaling X64 * 2^(shift - E) via two-step ldexp to avoid intermediate overflow/underflow
    enc_exp = shift - E
    enc_e1 = torch.div(enc_exp, 2, rounding_mode="trunc")
    enc_e2 = enc_exp - enc_e1
    M_i64 = torch.round(torch.ldexp(torch.ldexp(X64, enc_e1), enc_e2)).to(torch.int64)

    # Exact bitwise balanced base-16 decomposition into S slices of signed INT4 [-8, +7]
    slices = [None] * S
    rem = M_i64
    for s in range(S - 1, -1, -1):
        d = ((rem + 8) & 15) - 8  # strictly in [-8, +7]
        slices[s] = d.to(torch.int8)
        rem = (rem - d) >> 4
    return slices, E

def positional_int4_gemm(A: torch.Tensor, B: torch.Tensor, S: int, use_triangular: bool = True):
    """Compute A @ B^T using S-slice Positional-INT4 hardware integer GEMMs + Exact Abelian int64 diagonal accumulators!
       A: [M, K], B: [N, K] (returns FP64 [M, N] reconstructed from exact int64 diagonal limbs)."""
    sa, Ea = encode_positional_int4(A, S)
    sb, Eb = encode_positional_int4(B, S)
    # Compute diagonal sums D_k = sum_{i+j=k} (sa[i] @ sb[j]^T) in exact int64!
    max_k = S if use_triangular else (2 * S - 2)
    M, N = A.shape[0], B.shape[0]
    # Accumulate in exact int64 per diagonal k, then combine high-to-low with 2-limb compensated sum in FP64
    # (Wait: each diagonal D_k has exact integer entries <= 64*K*S ~ 3e6, multiplied by 16^(-k))
    # Combine diagonals k = max_k down to 0 so smallest terms sum first (or exact int64 multi-limb!)
    out_hi = torch.zeros((M, N), device=A.device, dtype=torch.float64)
    out_lo = torch.zeros((M, N), device=A.device, dtype=torch.float64)
    for k in range(max_k, -1, -1):
        D_k = torch.zeros((M, N), device=A.device, dtype=torch.int64)
        i_lo = max(0, k - (S - 1))
        i_hi = min(S - 1, k)
        for i in range(i_lo, i_hi + 1):
            j = k - i
            D_k.add_(int_mm_exact(sa[i], sb[j].t()))
        # TwoSum compensated accumulation of D_k * 16^(-k)
        term = D_k.to(torch.float64) * (16.0 ** (-k))
        s_new = out_hi + term
        v = s_new - out_hi
        err = (out_hi - (s_new - v)) + (term - v)
        out_hi = s_new
        out_lo = out_lo + err
    # Final exact power-of-2 row/col exponent scaling: 2^(Ea + Eb^T) via two-step ldexp
    # (prevents premature overflow when Ea+Eb >= 1024 e.g. 2^514 * 2^507 = 2^1021,
    #  and premature underflow when Ea+Eb <= -1023 e.g. 2^-537 * 2^-537 = 2^-1074!)
    exp_sum = (Ea + Eb.t()).to(torch.int64)
    e1 = torch.div(exp_sum, 2, rounding_mode="trunc")
    e2 = exp_sum - e1
    return torch.ldexp(torch.ldexp(out_hi + out_lo, e1), e2)
