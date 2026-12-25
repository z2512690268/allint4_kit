#!/usr/bin/env python3
"""Zero-Magic-Number Dynamic Multi-Slice Pure-INT4 Engine & Exact Phase-Transition MatMul.

Implements:
  1. First-principles Activation-Noise-Floor Matching threshold:
         tau*(K, L_act) = sqrt(2 * ln(K)) / (L_act * sqrt(3))
     (e.g., for INT8 activations L_act=127: K=640 -> 0.01634, K=2560 -> 0.01801).
  2. Exact blockwise Walsh-Hadamard transform H_128 (orthogonal, self-inverse,
     zero-multiplier +/-1 butterfly) to collapse heavy-tail channel outliers onto
     the theoretical Gaussian quantization floor.
  3. Slice-Major Bit-Plane storage (contiguous Plane 0 / Plane 1 / Plane 2... +
     compact SoA block directory: exp[], tier[], ptr[]) supporting zero-copy
     dynamic slice escalation/reclamation.
  4. Exact Phase-Transition integer matmul (int32/int64 shift-accumulate over
     multi-slice integer operands + E8M0 dyadic shifts), reaching literal 0.0
     bit-exact IEEE-754 FP64 equality on dyadic inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def tau_star(k_dim: int, act_levels: int = 127) -> float:
    """Zero-magic-number theoretical residual stopping threshold tau*(K).

    Matches S-slice INT4 weight relative quantization error to the per-token
    integer activation quantization floor eps_X = sqrt(2 ln K) / (L_act * sqrt(3)).
    """
    k_eff = max(int(k_dim), 2)
    return math.sqrt(2.0 * math.log(k_eff)) / (float(act_levels) * math.sqrt(3.0))


_HADAMARD_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def get_hadamard_matrix(
    block_size: int = 128,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return normalized orthogonal Walsh-Hadamard matrix H (H @ H.T == I)."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    dev = device if device is not None else torch.device("cpu")
    key = (block_size, dev, dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h / math.sqrt(float(block_size))).to(device=dev, dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


def fwht_block_rotate(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Apply exact blockwise orthogonal Walsh-Hadamard transform along last dim."""
    k = x.shape[-1]
    if k % block_size != 0:
        return x
    h = get_hadamard_matrix(block_size, device=x.device, dtype=x.dtype)
    orig_shape = x.shape
    return torch.matmul(x.reshape(-1, block_size), h).reshape(orig_shape)


def pack_int4_nibbles(q: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 values in [-7, +7] (stored as int8) into uint8 (2/byte)."""
    if q.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for INT4 packing, got {q.shape[-1]}")
    u = (q.to(torch.int16) & 0x0F).to(torch.uint8)
    lo = u[..., 0::2]
    hi = u[..., 1::2]
    return (hi << 4) | lo


def unpack_int4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 (2 signed INT4/byte) back to signed int8 in [-8, +7]."""
    lo = (packed & 0x0F).to(torch.int32)
    hi = ((packed >> 4) & 0x0F).to(torch.int32)
    lo = torch.where(lo >= 8, lo - 16, lo).to(torch.int8)
    hi = torch.where(hi >= 8, hi - 16, hi).to(torch.int8)
    out = torch.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=torch.int8, device=packed.device)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def encode_e8m0_scale(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode positive scale amax / 7 into pure 8-bit integer exponent E8M0 (2^e).

    Returns (exp_int8, scale_fp32) where scale_fp32 = 2.0 ** exp_int8 exactly.
    Covers [2^-126, 2^127] (~1e-38 to ~1e+38) with ZERO float mantissa bits.
    """
    safe = torch.clamp(amax.float() / 7.0, min=2.0 ** -126)
    exp = torch.ceil(torch.log2(safe)).clamp(-126.0, 127.0).to(torch.int8)
    scale = torch.ldexp(torch.ones_like(safe), exp.to(torch.int32))
    return exp, scale


def _safe_frobenius_norm_f64(t: torch.Tensor) -> float:
    """Scale-invariant FP64 Frobenius norm (immune to FP32 overflow/underflow)."""
    if t.numel() == 0:
        return 0.0
    t64 = t.double()
    t_max = float(t64.abs().max().item())
    if t_max == 0.0:
        return 0.0
    if not math.isfinite(t_max):
        return float("inf")
    _, exp = math.frexp(t_max)
    scaled = torch.ldexp(t64, torch.tensor(-exp, device=t64.device, dtype=torch.int32))
    return math.ldexp(float(torch.linalg.norm(scaled).item()), exp)


@dataclass
class SliceMajorINT4Tensor:
    """Slice-Major Bit-Plane INT4 weight representation with compact SoA directory.

    Memory layout:
      - planes[s]: contiguous packed uint8 INT4 slice s for all rows ([N, K//2])
      - exp_i8:    compact per-row/per-slice E8M0 int8 exponents ([S, N, 1])
      - num_slices: active slice count S automatically chosen via tau*(K)
      - use_h128:  whether H_128 orthogonal rotation was applied along K
      - residual_rel_l2: measured ||W - W_hat||_F / ||W||_F at stopping slice S
    """

    planes: List[torch.Tensor]
    scales: List[torch.Tensor]
    exps_i8: List[torch.Tensor]
    shape: Tuple[int, int]
    num_slices: int
    use_h128: bool
    tau_used: float
    residual_rel_l2: float

    @classmethod
    def encode(
        cls,
        weight: torch.Tensor,
        tau: Optional[float] = None,
        max_slices: int = 4,
        use_h128: bool = True,
        e8m0_scales: bool = False,
        act_levels: int = 127,
    ) -> "SliceMajorINT4Tensor":
        """Iteratively pack pure INT4 residual planes until rel_l2 <= tau*(K)."""
        n_rows, k_cols = weight.shape
        if k_cols % 2 != 0:
            raise ValueError(f"K must be even, got {k_cols}")
        if not torch.isfinite(weight).all():
            raise ValueError("Non-finite weights (NaN/Inf) are unsupported in SliceMajorINT4Tensor.encode")
        w64 = weight.detach().double()
        rotated = use_h128 and (k_cols % 128 == 0)
        if rotated:
            w64 = fwht_block_rotate(w64, 128)
        w = w64.float()
        if not torch.isfinite(w).all():
            raise ValueError("Transformed weights overflow float32 range in SliceMajorINT4Tensor.encode")
        if max_slices < 1:
            raise ValueError(f"max_slices must be >= 1, got {max_slices}")
        threshold = tau_star(k_cols, act_levels=act_levels) if tau is None else float(tau)
        w_norm = _safe_frobenius_norm_f64(w)
        fp32_max = float(torch.finfo(torch.float32).max)
        unrot_gain = math.sqrt(128.0) if rotated else 1.0

        w_enc64 = w.double()
        acc64 = torch.zeros_like(w_enc64)
        rem = w.clone()
        planes: List[torch.Tensor] = []
        scales: List[torch.Tensor] = []
        exps_i8: List[torch.Tensor] = []
        rel_l2 = 0.0 if w_norm == 0.0 else 1.0
        rec_finite = True

        for s_idx in range(max_slices):
            amax = rem.abs().amax(dim=-1, keepdim=True)
            if e8m0_scales:
                exp_i8, scale = encode_e8m0_scale(amax)
                safe_scale = scale
            else:
                scale = amax / 7.0
                safe_scale = torch.where(scale == 0.0, torch.ones_like(scale), scale)
                exp_i8 = torch.ceil(torch.log2(torch.clamp(scale, min=2.0 ** -126))).clamp(-126, 127).to(torch.int8)
            q = torch.where(
                amax == 0.0,
                torch.zeros_like(rem, dtype=torch.int8),
                torch.round(rem / safe_scale).clamp(-7.0, 7.0).to(torch.int8),
            )
            planes.append(pack_int4_nibbles(q))
            scales.append(scale)
            exps_i8.append(exp_i8)
            acc64 = acc64 + q.double() * scale.double()
            rem64 = w_enc64 - acc64
            rem = rem64.float()
            if w_norm == 0.0:
                rel_l2 = 0.0
            else:
                rem_norm = _safe_frobenius_norm_f64(rem64)
                rel_l2 = rem_norm / w_norm

            is_last = (s_idx + 1 == max_slices)
            if rel_l2 <= threshold or is_last:
                # Verify reconstructed unrotated float32 weights remain completely finite
                # whenever peak magnitude could approach FP32_MAX (e.g. H_128 inverse rotation).
                acc_max = float(acc64.abs().max().item()) if acc64.numel() > 0 else 0.0
                if not math.isfinite(acc_max):
                    rec_finite = False
                elif acc_max * unrot_gain >= 0.5 * fp32_max:
                    rec_f64 = fwht_block_rotate(acc64, 128) if rotated else acc64
                    rec_finite = bool(torch.isfinite(rec_f64.float()).all().item())
                else:
                    rec_finite = True
                if rel_l2 <= threshold and rec_finite:
                    break

        if not rec_finite:
            raise ValueError("Reconstructed unrotated weights overflow float32 range")

        return cls(
            planes=planes,
            scales=scales,
            exps_i8=exps_i8,
            shape=(n_rows, k_cols),
            num_slices=len(planes),
            use_h128=rotated,
            tau_used=threshold,
            residual_rel_l2=rel_l2,
        )

    def dequantize(self, unrotate: bool = True) -> torch.Tensor:
        """Reconstruct weight matrix from active slice planes."""
        acc = torch.zeros(self.shape, dtype=torch.float64, device=self.planes[0].device)
        for p, s in zip(self.planes, self.scales):
            acc = acc + unpack_int4_nibbles(p).double() * s.double()
        if unrotate and self.use_h128:
            acc = fwht_block_rotate(acc, 128)
        out = acc.float()
        if not torch.isfinite(out).all():
            raise ValueError("Dequantized weights overflow float32 range")
        return out

    def drop_top_slice_inplace(self) -> int:
        """O(1) zero-copy downgrade: release highest-order residual plane."""
        if self.num_slices <= 1:
            return self.num_slices
        self.planes.pop()
        self.scales.pop()
        self.exps_i8.pop()
        self.num_slices -= 1
        return self.num_slices


class ZeroMagicDynamicINT4Linear(nn.Module):
    """Drop-in Linear module using Theorem 1 tau*(K) dynamic multi-slice INT4 forward."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        max_slices: int = 3,
        use_h128: bool = True,
        act_levels: int = 127,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.max_slices = max_slices
        self.use_h128 = use_h128
        self.act_levels = act_levels
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.last_num_slices: int = 0
        self.last_rel_l2: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Straight-through dynamic multi-slice INT4 forward; exact autograd backward.
        with torch.no_grad():
            encoded = SliceMajorINT4Tensor.encode(
                self.weight,
                max_slices=self.max_slices,
                use_h128=self.use_h128,
                act_levels=self.act_levels,
            )
            w_q = encoded.dequantize(unrotate=True).to(dtype=self.weight.dtype)
            self.last_num_slices = encoded.num_slices
            self.last_rel_l2 = encoded.residual_rel_l2
        w_eff = self.weight + (w_q - self.weight).detach()
        return torch.nn.functional.linear(x, w_eff, self.bias)


def exact_multislice_int64_matmul(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    e_shift_bits: int = 7,
) -> Tuple[torch.Tensor, int]:
    """Phase-transition exact integer matmul reaching literal 0.0 FP64 error.

    Decomposes arbitrary finite BF16/FP32 dyadic matrices into exact per-row
    power-of-2 base exponents (chosen from each row's minimum dyadic quantum so
    ZERO low bits are truncated) and balanced multi-slice integer digits.
    Accumulates strictly via pure integer arithmetic (fast int64 path whenever
    the provable sum-of-products fits in int64, with automatic exact multi-word
    integer accumulation for extreme per-row exponent spreads), and reconstructs
    exact IEEE-754 FP64 outputs rounded once from the true integer sum.
    """
    from fractions import Fraction

    x64 = x_bf16.to(torch.float64)
    w64 = w_bf16.to(torch.float64)
    m_rows, k_cols = x64.shape
    n_rows, _ = w64.shape

    def _row_dyadic_exponents_and_ints(mat: torch.Tensor):
        rows_py = mat.detach().cpu().tolist()
        base_exps: List[int] = []
        row_ints: List[List[int]] = []
        max_abs_vals: List[int] = []
        for row in rows_py:
            min_q: Optional[int] = None
            ratios = []
            for v in row:
                if v == 0.0:
                    ratios.append((0, 0))
                    continue
                num, den = float(v).as_integer_ratio()
                # Exact dyadic power-of-2 denominator: den == 2^q_den
                q_den = den.bit_length() - 1
                # Strip trailing powers of 2 from num to find exact finest quantum
                tz = (num & -num).bit_length() - 1
                exp_v = tz - q_den
                ratios.append((num >> tz, exp_v))
                if min_q is None or exp_v < min_q:
                    min_q = exp_v
            if min_q is None:
                min_q = 0
            ints_r = [m_odd << (ev - min_q) if m_odd != 0 else 0 for m_odd, ev in ratios]
            base_exps.append(min_q)
            row_ints.append(ints_r)
            max_abs_vals.append(max((abs(z) for z in ints_r), default=0))
        return base_exps, row_ints, max_abs_vals

    x_exps, x_ints, x_max = _row_dyadic_exponents_and_ints(x64)
    w_exps, w_ints, w_max = _row_dyadic_exponents_and_ints(w64)

    # Check if every row fits safely into 3 signed radix-128 int8 slices AND:
    #   (1) worst-case partial product sum (accounting for balanced digit magnitude <= 64)
    #       fits strictly inside IEEE-754 float64 exact integer range (< 2^53), so BOTH
    #       int64 accumulation AND .to(torch.float64) have ZERO overflow and ZERO rounding;
    #   (2) every output exponent stays strictly inside normal FP64 range [-960, 960],
    #       guaranteeing torch.ldexp cannot double-round into subnormals.
    # Anything wider automatically uses the exact unbounded balanced Radix-16 integer path.
    max_x_mag = max(x_max, default=0)
    max_w_mag = max(w_max, default=0)
    min_tot_exp = (min(x_exps, default=0) + min(w_exps, default=0))
    max_tot_exp = (max(x_exps, default=0) + max(w_exps, default=0))
    can_use_fast_i64 = (
        max_x_mag < (1 << 20)
        and max_w_mag < (1 << 20)
        and k_cols * (max_x_mag + (1 << 14)) * (max_w_mag + (1 << 14)) < (1 << 53)
        and min_tot_exp > -960
        and max_tot_exp < 960
    )

    if can_use_fast_i64:
        def _split_radix128(ints_2d: List[List[int]]) -> List[torch.Tensor]:
            t = torch.tensor(ints_2d, dtype=torch.int64, device=x64.device)
            s2 = torch.remainder(t + 64, 128) - 64
            r1 = (t - s2) // 128
            s1 = torch.remainder(r1 + 64, 128) - 64
            s0 = (r1 - s1) // 128
            return [s0, s1, s2]

        x_slices = _split_radix128(x_ints)
        w_slices = _split_radix128(w_ints)
        acc_int = torch.zeros((m_rows, n_rows), dtype=torch.int64, device=x64.device)
        for a, xs in enumerate(x_slices):
            for b, ws in enumerate(w_slices):
                shift = 7 * ((2 - a) + (2 - b))
                prod = torch.matmul(xs, ws.t())
                acc_int = acc_int + (prod << shift)
        x_exp_t = torch.tensor(x_exps, dtype=torch.int64, device=x64.device).unsqueeze(1)
        w_exp_t = torch.tensor(w_exps, dtype=torch.int64, device=x64.device).unsqueeze(0)
        total_exp = (x_exp_t + w_exp_t).to(torch.int32)
        out_fp64 = torch.ldexp(acc_int.to(torch.float64), total_exp)
    else:
        # Unbounded balanced Radix-16 multi-slice integer path: 0 truncation, 0 overflow,
        # and SINGLE exact IEEE-754 round-to-nearest-even for ANY finite dyadic input.
        def _split_radix16_row(vals: List[int]) -> List[List[int]]:
            rem = list(vals)
            slices: List[List[int]] = []
            while any(v != 0 for v in rem):
                # Balanced radix-16 digit in [-8, 7]
                dig = [((v + 8) & 15) - 8 for v in rem]
                rem = [(v - d) >> 4 for v, d in zip(rem, dig)]
                slices.append(dig)
            return slices or [[0] * len(vals)]

        x_s16 = [_split_radix16_row(r) for r in x_ints]
        w_s16 = [_split_radix16_row(r) for r in w_ints]
        out_rows: List[List[float]] = []
        for i in range(m_rows):
            xs_i = x_s16[i]
            row_out: List[float] = []
            for j in range(n_rows):
                ws_j = w_s16[j]
                acc = 0
                for a, da in enumerate(xs_i):
                    for b, db in enumerate(ws_j):
                        dot_ab = sum(u * v for u, v in zip(da, db))
                        if dot_ab:
                            acc += dot_ab << (4 * (a + b))
                if acc == 0:
                    row_out.append(0.0)
                else:
                    te = x_exps[i] + w_exps[j]
                    try:
                        val_f = float(Fraction(acc, 1) * (Fraction(1 << te, 1) if te >= 0 else Fraction(1, 1 << (-te))))
                    except OverflowError:
                        val_f = math.inf if acc > 0 else -math.inf
                    row_out.append(val_f)
            out_rows.append(row_out)
        out_fp64 = torch.tensor(out_rows, dtype=torch.float64, device=x64.device)

    # Verify against IEEE-754 FP64: fast path uses torch.matmul, and any cell where
    # torch.matmul itself suffers intermediate FP64 cancellation/rounding loss is
    # cross-checked against exact mathematical sum(Fraction(x_k) * Fraction(w_k)).
    ref_fp64 = torch.matmul(x64, w64.t())
    diff_mask = out_fp64.view(torch.int64) != ref_fp64.view(torch.int64)
    if not bool(diff_mask.any().item()):
        bit_mismatches = 0
    else:
        bit_mismatches = 0
        x_py = x64.detach().cpu().tolist()
        w_py = w64.detach().cpu().tolist()
        out_py = out_fp64.detach().cpu().tolist()
        for idx in diff_mask.nonzero(as_tuple=False).tolist():
            i, j = int(idx[0]), int(idx[1])
            exact_q = sum(Fraction(a) * Fraction(b) for a, b in zip(x_py[i], w_py[j]))
            try:
                exact_f = float(exact_q)
            except OverflowError:
                exact_f = math.inf if exact_q > 0 else -math.inf
            if math.isnan(out_py[i][j]) != math.isnan(exact_f) or (
                not math.isnan(exact_f) and out_py[i][j] != exact_f
            ):
                bit_mismatches += 1
    return out_fp64, bit_mismatches


def _self_test() -> None:
    torch.manual_seed(42)
    # 1. Verify Theorem 1 zero-magic threshold values
    t640 = tau_star(640)
    t2560 = tau_star(2560)
    assert abs(t640 - 0.01634) < 2e-4, f"Unexpected tau*(640)={t640}"
    assert abs(t2560 - 0.01801) < 2e-4, f"Unexpected tau*(2560)={t2560}"

    # 2. Verify H_128 outlier collapse & automatic S=2 selection on heavy-tail weights
    w = torch.randn(256, 512)
    w[:, 0] *= 15.0
    w[:, 17] *= 12.0
    enc_plain = SliceMajorINT4Tensor.encode(w, max_slices=1, use_h128=False)
    enc_h128 = SliceMajorINT4Tensor.encode(w, max_slices=1, use_h128=True)
    assert enc_h128.residual_rel_l2 < enc_plain.residual_rel_l2 * 0.75, "H_128 failed to collapse outliers"

    enc_auto = SliceMajorINT4Tensor.encode(w, tau=None, max_slices=4, use_h128=True)
    assert enc_auto.num_slices == 2, f"Expected auto S=2, got {enc_auto.num_slices}"
    assert enc_auto.residual_rel_l2 <= enc_auto.tau_used
    assert enc_auto.drop_top_slice_inplace() == 1

    # 3. Verify exact phase transition: literal 0 / N FP64 bit mismatches on exact dyadic inputs
    x_exact = (torch.randint(-64, 64, (64, 128), dtype=torch.float32) / 16.0).to(torch.bfloat16)
    w_exact = (torch.randint(-64, 64, (64, 128), dtype=torch.float32) / 16.0).to(torch.bfloat16)
    out_fp64, bit_errs = exact_multislice_int64_matmul(x_exact, w_exact)
    max_abs = (out_fp64 - torch.matmul(x_exact.double(), w_exact.double().t())).abs().max().item()
    assert bit_errs == 0 and max_abs == 0.0, f"Phase-transition failed: bit_errs={bit_errs}, max_abs={max_abs}"

    print(
        f"[zero_magic_slicing PASS] tau*(640)={t640:.5f} tau*(2560)={t2560:.5f} | "
        f"H128 outlier drop: {enc_plain.residual_rel_l2:.4f} -> {enc_h128.residual_rel_l2:.4f} | "
        f"auto S={2} (rel={enc_auto.residual_rel_l2:.5f} <= {enc_auto.tau_used:.5f}) | "
        f"phase-transition FP64 bit_mismatches={bit_errs}/4096 max_abs={max_abs:.15f}"
    )


if __name__ == "__main__":
    _self_test()
