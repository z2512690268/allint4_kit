"""
Zero-Dependency Smoke Test for All-INT4 Training & Post-IEEE-754 Super-FP64 HPC Kit.
Verifies in < 5 seconds on any CUDA GPU (or CPU):
  1) Exact FWHT-128 + E5M3 + 2-slice signed INT4 quantization SNR (> 38 dB)
  2) Overflow-free Abelian int64 Split-K=1 vs Split-K=4 exact associativity against
     independent Python arbitrary-precision int ground truth across 100 seeds (0..99)
  3) True Radix-16 Positional-INT4 S=15 GEMM with exact int64 diagonal sums (< 1e-15 vs FP64)
"""
import math, torch

def quant_scale_e5m3(s: torch.Tensor) -> torch.Tensor:
    t_max = s.amax().clamp(min=1e-30)
    r = (s / t_max).clamp(min=2.0 ** -31, max=1.0)
    mant, exp = torch.frexp(r)
    return (torch.ldexp(torch.round(mant * 16.0) * (1.0 / 16.0), exp) * t_max).clamp(min=1e-30)

def fwht128(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal block-128 Fast Walsh-Hadamard Transform along the last dimension."""
    assert x.shape[-1] == 128, f"Expected last dim 128, got {x.shape[-1]}"
    h = x.clone()
    step = 1
    while step < 128:
        h = h.view(*x.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        step <<= 1
    return h * (1.0 / math.sqrt(128.0))

def encode_radix16_int4(M: torch.Tensor, S: int = 15):
    """Exact balanced Radix-16 signed INT4 [-8, +7] decomposition using int64 mantissas."""
    amax = max(float(M.abs().max().item()), 1e-300)
    E = int(math.ceil(math.log2(amax / 6.0)))
    shift = 4 * (S - 1)  # S=15 -> shift=56; |M_i64| <= 6 * 2^56 < 2^59 < 2^62
    M_scaled = torch.ldexp(M, torch.tensor(shift - E, device=M.device, dtype=torch.int32))
    M_i64 = torch.round(M_scaled).to(torch.int64)
    slices = [None] * S
    rem = M_i64
    for s in range(S - 1, -1, -1):
        d = ((rem + 8) & 15) - 8  # strictly in [-8, +7]
        slices[s] = d.to(torch.int8)
        rem = (rem - d) >> 4
    assert int(rem.abs().max().item()) == 0, "Radix-16 top carry overflow!"
    return slices, E

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SmokeTest] Running on device: {dev}")
    torch.manual_seed(42)

    # 1) Block-128 FWHT + 2-slice signed INT4 + E5M3 SNR test
    x = torch.randn(64, 128, device=dev, dtype=torch.float32)
    x_rot = fwht128(x)
    s0 = quant_scale_e5m3(x_rot.abs().amax(dim=-1, keepdim=True) / 7.0)
    q0 = torch.round((x_rot / s0).clamp(-7, 7))
    s1 = s0 / 16.0
    q1 = torch.round(((x_rot - q0 * s0) / s1).clamp(-8, 7))
    xq_rot = q0 * s0 + q1 * s1
    xq = fwht128(xq_rot)  # FWHT-128 is orthonormal and self-inverse
    snr_db = 10.0 * math.log10((x.pow(2).sum() / (x - xq).pow(2).sum().clamp(min=1e-12)).item())
    assert snr_db > 38.0, f"Unexpected low FWHT-128 2-slice SNR: {snr_db}"
    print(f"  [PASS 1/3] FWHT-128 + 2-slice signed INT4 + E5M3 SNR = {snr_db:.2f} dB (> 38 dB)")

    # 2) Overflow-free Abelian int64 Split-K=1 vs Split-K=4 vs Python arbitrary-precision int (100 seeds)
    N_dot = 512
    bound = 1 << 24  # |a_i|, |b_i| <= 2^24 => N * max(|a_i||b_i|) <= 512 * 2^48 = 2^57 < 2^62 (zero int64 overflow!)
    max_observed_abs_sum = 0
    for seed in range(100):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        ai = torch.randint(-bound, bound + 1, (N_dot,), generator=gen, dtype=torch.int64).to(dev)
        bi = torch.randint(-bound, bound + 1, (N_dot,), generator=gen, dtype=torch.int64).to(dev)
        max_abs_sum = N_dot * int(ai.abs().max().item()) * int(bi.abs().max().item())
        assert max_abs_sum < (1 << 62), f"Seed {seed}: int64 overflow bound exceeded ({max_abs_sum})"
        max_observed_abs_sum = max(max_observed_abs_sum, max_abs_sum)

        # 1-chunk monolithic int64 sum vs 4-chunk reversed int64 sum (all reductions strictly in int64!)
        s_1 = int((ai * bi).sum(dtype=torch.int64).item())
        partials_i64 = torch.stack([
            (pa * pb).sum(dtype=torch.int64)
            for pa, pb in reversed(list(zip(ai.chunk(4), bi.chunk(4))))
        ])
        s_4 = int(partials_i64.sum(dtype=torch.int64).item())
        exact_py = sum(x_v * y_v for x_v, y_v in zip(ai.cpu().tolist(), bi.cpu().tolist()))
        assert s_1 == exact_py and s_4 == exact_py, (
            f"Seed {seed} mismatch: s_1={s_1}, s_4={s_4}, exact={exact_py}"
        )
    print(
        f"  [PASS 2/3] Overflow-free Abelian int64 Split-K=1 == Split-K=4 == Python int "
        f"(100/100 seeds, max_abs_sum={max_observed_abs_sum:.2e} < 2^62)"
    )

    # 3) True Radix-16 Positional-INT4 S=15 GEMM with exact int64 diagonal sums (< 1e-15 vs FP64)
    torch.manual_seed(42)
    N = 128
    S = 15
    A = torch.randn(N, N, device=dev, dtype=torch.float64)
    B = torch.randn(N, N, device=dev, dtype=torch.float64)
    C_ref = A @ B
    As, Ea = encode_radix16_int4(A, S=S)
    Bs, Eb = encode_radix16_int4(B, S=S)
    out_hi = torch.zeros_like(C_ref)
    out_lo = torch.zeros_like(C_ref)
    # Exact int64 diagonal accumulation across upper triangle k = 0..S (|entry| <= 64*128*(S+1) << 2^53)
    for k in range(S, -1, -1):
        D_k = torch.zeros((N, N), device=dev, dtype=torch.int64)
        for i in range(max(0, k - (S - 1)), min(S - 1, k) + 1):
            j = k - i
            P_ij = torch.matmul(As[i].to(torch.float64), Bs[j].to(torch.float64)).round().to(torch.int64)
            D_k.add_(P_ij)
        term = D_k.to(torch.float64) * (16.0 ** (-k))
        s_new = out_hi + term
        v = s_new - out_hi
        out_lo = out_lo + ((out_hi - (s_new - v)) + (term - v))
        out_hi = s_new
    C_int = torch.ldexp(out_hi + out_lo, torch.tensor(Ea + Eb, device=dev, dtype=torch.int32))
    rel_err = float((C_int - C_ref).norm() / C_ref.norm())
    assert rel_err < 1e-15, f"High Radix-16 Positional-INT4 error: {rel_err}"
    print(f"  [PASS 3/3] Radix-16 Positional-INT4 S={S} GEMM rel_err vs FP64 = {rel_err:.2e} (< 1e-15)")
    print("=== ALL 3 SMOKE TESTS PASSED ===")

if __name__ == "__main__":
    main()
