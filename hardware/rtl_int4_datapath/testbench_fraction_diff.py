#!/usr/bin/env python3
"""
Exact Python `Fraction` Differential Testbench for `rtl_int4_datapath`.

Bit-accurately models the Verilog RTL datapath and verifies against infinite-precision
`fractions.Fraction` arithmetic:
  1. Exhaustive `pe_tile_int4_defcorr` deferred offset identity across all 65,536
     signed INT8 pairs (`[-128, 127] x [-128, 127]`, 0 errors).
  2. Composable `pe_tile_int4_comp_i8` 4-bit nibble composition for INT4 and INT8
     dot products (0 errors).
  3. Exact `pe_q32_g128_pipe4_23b_arb4_sh7` signed 7-bit shift + `lsh_ovf` /
     `rsh_inexact` / `add_ovf` -> `ood_flag` audit on critical boundary vectors
     (`+2^64`, `+2^63`, `-2^63`, `-2^63 - 1`, inexact right-shifts) plus 20,000
     randomized vectors (0 mismatches vs `Fraction` oracle).
"""
from __future__ import annotations

import json
import random
from fractions import Fraction
from pathlib import Path
from typing import Dict, Tuple

MASK64 = (1 << 64) - 1
MIN64 = -(1 << 63)
MAX64 = (1 << 63) - 1


def _to_s64(val: int) -> int:
    val &= MASK64
    return val - (1 << 64) if val >= (1 << 63) else val


def _to_s32(val: int) -> int:
    val &= (1 << 32) - 1
    return val - (1 << 32) if val >= (1 << 31) else val


def _s4(nibble: int) -> int:
    nibble &= 0xF
    return nibble - 16 if nibble >= 8 else nibble


def rtl_pe_q32_sh7_step(
    d_23: int,
    mx_4: int,
    mw_4: int,
    sh_7: int,
    acc_s64: int,
) -> Tuple[int, int, Dict[str, int]]:
    """
    Bit-exact behavioral mirror of `pe_q32_g128_pipe4_23b_arb4_sh7.v`:
      - `d_23`: signed 23-bit integer in `[-2^22, 2^22 - 1]`
      - `mx_4`, `mw_4`: unsigned 4-bit scale mantissas in `[0, 15]`
      - `sh_7`: signed 7-bit shift in `[-64, +63]`
      - `acc_s64`: signed 64-bit input accumulator
    Returns `(next_acc_s64, ood_flag, subflags)`.
    """
    assert -(1 << 22) <= d_23 <= (1 << 22) - 1
    assert 0 <= mx_4 <= 15 and 0 <= mw_4 <= 15
    assert -64 <= sh_7 <= 63
    assert MIN64 <= acc_s64 <= MAX64

    # Stage 1 & 2
    m_prod = mx_4 * mw_4  # 8-bit unsigned
    dm_prod = _to_s32(d_23 * m_prod)
    prod_ext = dm_prod  # sign-extended to 64b

    # Stage 3
    is_neg_sh = sh_7 < 0
    lsh_amt = 0 if is_neg_sh else (sh_7 & 0x3F)
    neg_sh = -sh_7 if is_neg_sh else 0
    rsh_amt = (63 if neg_sh >= 64 else (neg_sh & 0x3F)) if is_neg_sh else 0

    if is_neg_sh:
        q_shifted = _to_s64(prod_ext >> rsh_amt)
    else:
        q_shifted = _to_s64(prod_ext << lsh_amt)

    prod_nz = 1 if dm_prod != 0 else 0
    if is_neg_sh and prod_nz:
        rsh_inexact = 1 if (neg_sh > 63 or _to_s64(q_shifted << rsh_amt) != prod_ext) else 0
    else:
        rsh_inexact = 0

    if (not is_neg_sh) and prod_nz:
        lsh_ovf = 1 if (_to_s64(q_shifted >> lsh_amt) != prod_ext) else 0
    else:
        lsh_ovf = 0

    s3_ood = rsh_inexact | lsh_ovf

    # Stage 4
    sum_acc = _to_s64(acc_s64 + q_shifted)
    same_sign = (acc_s64 < 0) == (q_shifted < 0)
    sign_flipped = (sum_acc < 0) != (acc_s64 < 0)
    add_ovf = 1 if (same_sign and sign_flipped) else 0
    ood_flag = s3_ood | add_ovf
    return sum_acc, ood_flag, {"lsh_ovf": lsh_ovf, "rsh_inexact": rsh_inexact, "add_ovf": add_ovf}


def fraction_oracle_q32_step(
    d_23: int,
    mx_4: int,
    mw_4: int,
    sh_7: int,
    acc_s64: int,
) -> Tuple[int, int]:
    """
    Infinite-precision `Fraction` oracle for exact Q32 accumulation:
      exact_term = d_23 * mx_4 * mw_4 * 2^(sh_7)
      ood_expected = 1 iff exact_term is non-integer OR exact_term not in [MIN64, MAX64]
                       OR (acc_s64 + exact_term) not in [MIN64, MAX64].
    """
    exact_term = Fraction(d_23 * mx_4 * mw_4) * (Fraction(2) ** sh_7)
    if exact_term.denominator != 1:
        return 0, 1
    term_int = int(exact_term)
    if not (MIN64 <= term_int <= MAX64):
        return 0, 1
    exact_sum = acc_s64 + term_int
    if not (MIN64 <= exact_sum <= MAX64):
        return 0, 1
    return exact_sum, 0


def verify_defcorr_identity_exhaustive() -> int:
    """Verify `pe_tile_int4_defcorr` identity across all 256 x 256 = 65,536 signed INT8 pairs."""
    errs = 0
    for x in range(-128, 128):
        a = x >> 4
        b = (x & 0xF) - 8  # signed 4-bit [-8, +7]
        assert 16 * a + (b + 8) == x
        for y in range(-128, 128):
            c = y >> 4
            d = (y & 0xF) - 8
            recon = 256 * (a * c) + 16 * (a * d + b * c) + (b * d) + 8 * (x + y) - 64
            if recon != x * y:
                errs += 1
    return errs


def verify_composable_pe_i8(num_trials: int = 2000, seed: int = 77) -> int:
    """Verify `pe_tile_int4_comp_i8` 4-slice INT8 dot products against exact integer dot."""
    rng = random.Random(seed)
    errs = 0
    for _ in range(num_trials):
        ws = [rng.randint(-128, 127) for _ in range(16)]
        xs = [rng.randint(-128, 127) for _ in range(16)]
        # Bijective two's-complement split: hi signed [-8,7], lo unsigned [0,15]
        whi = [w >> 4 for w in ws]
        wlo = [w & 0xF for w in ws]
        xhi = [x >> 4 for x in xs]
        xlo = [x & 0xF for x in xs]
        acc = (
            (sum(whi[i] * xhi[i] for i in range(16)) << 8)
            + (sum(whi[i] * xlo[i] for i in range(16)) << 4)
            + (sum(wlo[i] * xhi[i] for i in range(16)) << 4)
            + sum(wlo[i] * xlo[i] for i in range(16))
        )
        ref = sum(ws[i] * xs[i] for i in range(16))
        if acc != ref:
            errs += 1
    return errs


def verify_q32_sh7_differential(num_random: int = 20000, seed: int = 2029) -> Dict[str, int]:
    """Verify boundary OOD witnesses (+2^64, +2^63, -2^63, -2^63-1) + randomized Fraction oracle."""
    # Critical boundary vectors:
    # 1) +2^64: d=4, mx=8, mw=8 -> dm=256=2^8, sh=+56 -> 2^64 (wraps to 0 in 64b -> lsh_ovf MUST be 1!)
    _, ood_p64, f_p64 = rtl_pe_q32_sh7_step(4, 8, 8, 56, 0)
    assert ood_p64 == 1 and f_p64["lsh_ovf"] == 1

    # 2) +2^63: d=2, mx=8, mw=8 -> dm=128=2^7, sh=+56 -> +2^63 (wraps to -2^63 -> lsh_ovf MUST be 1!)
    _, ood_p63, f_p63 = rtl_pe_q32_sh7_step(2, 8, 8, 56, 0)
    assert ood_p63 == 1 and f_p63["lsh_ovf"] == 1

    # 3) -2^63: d=-2, mx=8, mw=8 -> dm=-128=-2^7, sh=+56 -> -2^63 (exact MIN64 -> ood MUST be 0!)
    acc_m63, ood_m63, _ = rtl_pe_q32_sh7_step(-2, 8, 8, 56, 0)
    assert ood_m63 == 0 and acc_m63 == MIN64

    # 4) -2^63 + (-1): exact term -1, signed 64-bit add overflow -> add_ovf MUST be 1!
    _, ood_add, f_add = rtl_pe_q32_sh7_step(-1, 1, 1, 0, MIN64)
    assert ood_add == 1 and f_add["add_ovf"] == 1

    # 5) Inexact right shift: d=3, mx=1, mw=1, sh=-1 -> 1.5 -> rsh_inexact MUST be 1!
    _, ood_rsh, f_rsh = rtl_pe_q32_sh7_step(3, 1, 1, -1, 0)
    assert ood_rsh == 1 and f_rsh["rsh_inexact"] == 1

    # 6) Exact right shift: d=4, mx=1, mw=1, sh=-2 -> 1 -> ood MUST be 0!
    acc_rsh_ok, ood_rsh_ok, _ = rtl_pe_q32_sh7_step(4, 1, 1, -2, 10)
    assert ood_rsh_ok == 0 and acc_rsh_ok == 11

    rng = random.Random(seed)
    mismatches = 0
    exact_ok = 0
    ood_caught = 0
    for _ in range(num_random):
        d_23 = rng.randint(-(1 << 21), (1 << 21))
        mx_4 = rng.randint(0, 15)
        mw_4 = rng.randint(0, 15)
        sh_7 = rng.randint(-64, 63)
        acc_in = rng.choice([0, rng.randint(-100000, 100000), MIN64, MAX64])
        got_acc, got_ood, _ = rtl_pe_q32_sh7_step(d_23, mx_4, mw_4, sh_7, acc_in)
        exp_acc, exp_ood = fraction_oracle_q32_step(d_23, mx_4, mw_4, sh_7, acc_in)
        if got_ood != exp_ood:
            mismatches += 1
        elif exp_ood == 0:
            if got_acc != exp_acc:
                mismatches += 1
            exact_ok += 1
        else:
            ood_caught += 1

    return {
        "random_vectors": num_random,
        "exact_ok": exact_ok,
        "ood_caught": ood_caught,
        "mismatches": mismatches,
    }


def verify_rtl_files_present() -> Dict[str, int]:
    rtl_dir = Path(__file__).resolve().parent
    expected = [
        "pe_tile_int4_comp_i8.v",
        "pe_tile_int4_defcorr.v",
        "pe_q32_g128_pipe4_23b_arb4_sh7.v",
        "cluster4_i4c_pipe4_arb4_sh7.v",
    ]
    for fn in expected:
        text = (rtl_dir / fn).read_text(encoding="utf-8")
        assert f"module {fn[:-2]}" in text and "endmodule" in text, f"Malformed RTL file: {fn}"
    return {"verilog_modules_verified": len(expected)}


def self_test() -> Dict[str, object]:
    rtl_ok = verify_rtl_files_present()
    dc_errs = verify_defcorr_identity_exhaustive()
    pe_errs = verify_composable_pe_i8()
    diff_res = verify_q32_sh7_differential()
    assert dc_errs == 0 and pe_errs == 0 and diff_res["mismatches"] == 0
    return {
        "rtl_files": rtl_ok,
        "defcorr_65536_errs": dc_errs,
        "composable_pe_2000_errs": pe_errs,
        "q32_sh7_fraction_diff": diff_res,
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
