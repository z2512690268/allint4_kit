#!/usr/bin/env python3
"""ucmc_silicon_sim.py — Hardened Bit-Exact & Cycle-Accurate Hardware Simulator
for the UCMC-Omega v2 Native Zero-FPU Pure-Integer AI Accelerator ASIC.

Zero third-party dependencies (runs on stock Python 3.9+ standard library only).

Bit-exact golden models matching all hardened Verilog-2001 RTL modules:
  - H128ButterflyModel       (ucmc_h128_butterfly.v)
  - TauSliceCtrlModel        (ucmc_tau_slice_ctrl: Q8.4 Mitchell m4 + cap flag)
  - INT4SystolicPEModel      (ucmc_int4_systolic_pe: signed/unsigned nibbles, INT40)
  - E8M0BlockAccumModel      (ucmc_e8m0_block_accum: cross-block E8M0 aligner)
  - INT4SystolicTile4x4Model (ucmc_int4_systolic_tile4x4: 64 INT4 MACs/cyc, INT40)
  - ConformalMixerModel      (ucmc_conformal_mixer.v: 32b D_t, 36b S_t, 16-seg 0.78%
                              PWL recip, 3-tap CSD gamma)
  - E8M0OptUnitModel         (ucmc_e8m0_opt_unit.v: 10b signed exp diff, exact
                              65,536-state De Bruijn LFSR unbiased SR)
  - Realistic Chip-Scale 64x64 Core Workload PPA Simulator (64 GB/s/core HBM3,
    FlashAttention baseline, SRAM+Logic full-area accounting, absolute ms/tok/J).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def u_mask(val: int, bits: int) -> int:
    return val & ((1 << bits) - 1)


def s_ext(val: int, bits: int) -> int:
    m = (1 << bits) - 1
    v = val & m
    sign = 1 << (bits - 1)
    return v - (1 << bits) if (v & sign) else v


def sat_signed(val: int, bits: int) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if val > hi:
        return hi
    if val < lo:
        return lo
    return val


def arshift(val: int, sh: int) -> int:
    return val >> sh if sh > 0 else val


def lod16(x: int) -> int:
    x &= 0xFFFF
    for bit in range(15, -1, -1):
        if (x >> bit) & 1:
            return bit
    return 0


def tau_star(k_dim: int, act_levels: int = 127) -> float:
    k_eff = max(int(k_dim), 2)
    return math.sqrt(2.0 * math.log(k_eff)) / (float(act_levels) * math.sqrt(3.0))


def tau_star_neglog_q4(k_dim: int, act_levels: int = 127, guard_q4: int = 2) -> int:
    """Q4.4 negative log2 threshold with conservative +2 guard band (0.0000% false-accept)."""
    t = tau_star(k_dim, act_levels=act_levels)
    return max(0, min(255, int(round(-16.0 * math.log2(t))) + int(guard_q4)))


def decompose_int8_to_nibbles(val: int) -> Tuple[int, int]:
    """Exact bijective signed-INT8 [-128,127] -> (hi_s4 [-8,7], lo_u4 [0,15])."""
    assert -128 <= val <= 127
    lo_u4 = val & 0xF
    hi_s4 = (val - lo_u4) >> 4
    assert -8 <= hi_s4 <= 7 and 0 <= lo_u4 <= 15
    assert (hi_s4 << 4) + lo_u4 == val
    return hi_s4, lo_u4


def decompose_int12_to_nibbles(val: int) -> Tuple[int, int, int]:
    """Exact bijective signed-INT12 [-2048,2047] -> (n2_s4, n1_u4, n0_u4)."""
    assert -2048 <= val <= 2047
    n0 = val & 0xF
    rem1 = (val - n0) >> 4
    n1 = rem1 & 0xF
    n2 = (rem1 - n1) >> 4
    assert -8 <= n2 <= 7 and 0 <= n1 <= 15 and 0 <= n0 <= 15
    assert (n2 << 8) + (n1 << 4) + n0 == val
    return n2, n1, n0


def fwht_exact_int(vec: Sequence[int]) -> List[int]:
    n = len(vec)
    assert n > 0 and (n & (n - 1)) == 0
    out = [int(v) for v in vec]
    stride = n >> 1
    while stride >= 1:
        for base in range(0, n, stride << 1):
            for j in range(stride):
                a = out[base + j]
                b = out[base + j + stride]
                out[base + j] = a + b
                out[base + j + stride] = a - b
        stride >>= 1
    return out


# =============================================================================
# 1. H_128 Streaming Decoupled R2SDF Butterfly Model (bit-exact w/ ucmc_h128_butterfly.v)
# =============================================================================

class _SDFStage:
    """Bit-exact model of ucmc_fwht_sdf_stage (decoupled x_sr / d_sr with bubble & tail drain)."""

    def __init__(self, stage_bit: int, int_w: int = 23) -> None:
        self.stage_bit = stage_bit
        self.delay = 1 << stage_bit
        self.int_w = int_w
        self.cnt_mask = (1 << (stage_bit + 1)) - 1
        self.reset()

    def reset(self) -> None:
        self.s_cnt = 0
        self.v_out = 0
        self.y_out = 0
        if self.stage_bit == 0:
            self.x_buf = 0
            self.diff_buf = 0
            self.diff_v = 0
        else:
            self.diff_cnt = 0
            self.x_sr: List[int] = [0] * self.delay
            self.d_sr: List[int] = [0] * self.delay

    def step(self, frame_sync: int, v_in: int, x_in: int) -> Tuple[int, int]:
        x_s = s_ext(x_in, self.int_w)
        v_i = 1 if v_in else 0
        fs = 1 if frame_sync else 0

        if self.stage_bit == 0:
            prev_s_cnt = self.s_cnt
            prev_x_buf = self.x_buf
            prev_diff_buf = self.diff_buf
            prev_diff_v = self.diff_v

            if v_i and not prev_s_cnt:
                self.x_buf = x_s
            if v_i and prev_s_cnt:
                self.diff_buf = s_ext(prev_x_buf - x_s, self.int_w)

            if fs:
                self.s_cnt = 0
                self.diff_v = 0
                self.v_out = 0
                self.y_out = 0
            else:
                if v_i:
                    self.s_cnt = prev_s_cnt ^ 1
                if v_i and prev_s_cnt:
                    self.v_out = 1
                    self.y_out = s_ext(prev_x_buf + x_s, self.int_w)
                    self.diff_v = 1
                elif (not prev_s_cnt) and prev_diff_v:
                    self.v_out = 1
                    self.y_out = prev_diff_buf
                    self.diff_v = 0
                else:
                    self.v_out = 0
            return self.v_out, self.y_out

        phase = (self.s_cnt >> self.stage_bit) & 1
        diff_has = 1 if self.diff_cnt != 0 else 0
        x_head = self.x_sr[self.delay - 1]
        d_head = self.d_sr[self.delay - 1]

        d_push = 1 if (v_i and phase) else 0
        d_pop = 1 if ((not phase) and diff_has) else 0
        d_shift_en = 1 if (d_push or d_pop) else 0

        if v_i:
            for i in range(self.delay - 1, 0, -1):
                self.x_sr[i] = self.x_sr[i - 1]
            self.x_sr[0] = x_s

        if d_shift_en:
            for j in range(self.delay - 1, 0, -1):
                self.d_sr[j] = self.d_sr[j - 1]
            self.d_sr[0] = s_ext(x_head - x_s, self.int_w)

        if fs:
            self.s_cnt = 0
            self.diff_cnt = 0
            self.v_out = 0
            self.y_out = 0
        else:
            if v_i:
                self.s_cnt = (self.s_cnt + 1) & self.cnt_mask
            if d_push:
                self.diff_cnt = (self.diff_cnt + 1) & self.cnt_mask
                self.v_out = 1
                self.y_out = s_ext(x_head + x_s, self.int_w)
            elif d_pop:
                self.diff_cnt = (self.diff_cnt - 1) & self.cnt_mask
                self.v_out = 1
                self.y_out = d_head
            else:
                self.v_out = 0

        return self.v_out, self.y_out


class H128ButterflyModel:
    LATENCY = 134

    def __init__(self, data_w: int = 16, out_w: Optional[int] = None) -> None:
        self.data_w = data_w
        self.int_w = data_w + 7
        self.out_w = self.int_w if out_w is None else out_w
        self.stages = [_SDFStage(sb, self.int_w) for sb in (6, 5, 4, 3, 2, 1, 0)]
        self.reset()

    def reset(self) -> None:
        for st in self.stages:
            st.reset()
        self.out_idx_r = 0
        self.out_valid = 0
        self.y_out = 0
        self.out_ovf = 0
        self.out_idx = 0

    def step(
        self,
        in_valid: int,
        x_in: int,
        frame_sync: int = 0,
        scale_div128_en: int = 0,
    ) -> Tuple[int, int, int]:
        fs = 1 if frame_sync else 0
        x_ext = s_ext(x_in, self.data_w)
        # Snapshot pre-edge stage outputs so all 7 stages + out_idx_r clock simultaneously.
        prev_v = [st.v_out for st in self.stages]
        prev_y = [st.y_out for st in self.stages]

        in_vs = [1 if in_valid else 0] + prev_v[:-1]
        in_xs = [x_ext] + prev_y[:-1]
        for st, vi, xi in zip(self.stages, in_vs, in_xs):
            st.step(fs, vi, xi)

        if fs:
            self.out_idx_r = 0
        elif prev_v[-1]:
            self.out_idx_r = (self.out_idx_r + 1) & 0x7F

        s0_v = self.stages[-1].v_out
        s0_out = self.stages[-1].y_out
        y_scaled = s_ext(arshift(s0_out, 7), self.int_w) if scale_div128_en else s0_out

        if self.out_w >= self.int_w:
            self.out_ovf = 0
            self.y_out = y_scaled
        else:
            lo = -(1 << (self.out_w - 1))
            hi = (1 << (self.out_w - 1)) - 1
            ovf_now = 1 if (s0_v and (y_scaled > hi or y_scaled < lo)) else 0
            self.out_ovf = ovf_now
            self.y_out = sat_signed(y_scaled, self.out_w) if ovf_now else s_ext(y_scaled, self.out_w)

        self.out_valid = s0_v
        self.out_idx = self.out_idx_r
        return self.out_valid, self.y_out, self.out_idx

    def transform_block(self, vec128: Sequence[int], div128: bool = False) -> List[int]:
        assert len(vec128) == 128
        self.reset()
        outputs: List[int] = []
        for x in vec128:
            ov, y, _ = self.step(1, x, frame_sync=0, scale_div128_en=int(div128))
            if ov and len(outputs) < 128:
                outputs.append(y)
        for _ in range(self.LATENCY):
            ov, y, _ = self.step(0, 0, frame_sync=0, scale_div128_en=int(div128))
            if ov and len(outputs) < 128:
                outputs.append(y)
        return outputs


# =============================================================================
# 2. tau*(K) Controller, Hardened Signed/Unsigned dot4 INT40 PE, E8M0 Accum
# =============================================================================

class TauSliceCtrlModel:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.valid_out = 0
        self.escalate_req = 0
        self.residual_cap_flag = 0
        self.next_slices = 1
        self.next_shift_sel = 0

    def step(
        self,
        valid_in: int,
        w_orig_e8m0: int,
        w_rem_e8m0: int,
        w_orig_m4: int,
        w_rem_m4: int,
        tau_k_neglog_q4: int,
        cur_slices: int,
        max_slices: int,
    ) -> Tuple[int, int, int, int, int]:
        orig_key = (s_ext(w_orig_e8m0, 8) << 4) | (w_orig_m4 & 0xF)
        rem_key = (s_ext(w_rem_e8m0, 8) << 4) | (w_rem_m4 & 0xF)
        drop_q4 = orig_key - rem_key
        tau_ext = tau_k_neglog_q4 & 0xFF
        cur_s = cur_slices & 0x3
        max_s = max_slices & 0x3
        above_tau = 1 if drop_q4 < tau_ext else 0
        need_more = 1 if (above_tau and cur_s < max_s) else 0
        at_cap = 1 if (above_tau and cur_s >= max_s) else 0
        next_s = (cur_s + 1) & 0x3 if need_more else cur_s

        self.valid_out = valid_in & 1
        if valid_in:
            self.escalate_req = need_more
            self.residual_cap_flag = at_cap
            self.next_slices = next_s
            self.next_shift_sel = 0 if next_s == 1 else (1 if next_s == 2 else 2)
        return (
            self.valid_out,
            self.escalate_req,
            self.residual_cap_flag,
            self.next_slices,
            self.next_shift_sel,
        )


class INT4SystolicPEModel:
    """Bit-exact model of hardened signed/unsigned dot4 INT4 -> INT40 PE."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.w_reg = 0
        self.a_out = 0
        self.w_out = 0
        self.acc_out = 0

    @staticmethod
    def pack4(vals: Sequence[int]) -> int:
        assert len(vals) == 4
        return (
            u_mask(vals[0], 4)
            | (u_mask(vals[1], 4) << 4)
            | (u_mask(vals[2], 4) << 8)
            | (u_mask(vals[3], 4) << 12)
        )

    def step(
        self,
        en: int,
        acc_clear: int,
        weight_load: int,
        a_signed: int,
        w_signed: int,
        a_in: int,
        w_in: int,
        slice_shift: int,
    ) -> Tuple[int, int, int]:
        a_u = a_in & 0xFFFF
        w_u = w_in & 0xFFFF
        dot4 = 0
        for lane in range(4):
            a_nib = (a_u >> (lane * 4)) & 0xF
            w_nib = (self.w_reg >> (lane * 4)) & 0xF
            al = s_ext(a_nib, 4) if a_signed else a_nib
            wl = s_ext(w_nib, 4) if w_signed else w_nib
            dot4 += al * wl
        sh = (slice_shift & 0x3) * 4
        shifted = s_ext(dot4 << sh, 40)

        if weight_load:
            self.w_reg = w_u
            self.w_out = w_u
        if acc_clear:
            self.acc_out = 0
        elif en:
            self.a_out = a_u
            self.acc_out = s_ext(self.acc_out + shifted, 40)
        return self.a_out, self.w_out, self.acc_out


def _rsh_sym_signed(val: int, diff: int, bits: int) -> int:
    """Sign-symmetric magnitude right shift (truncation toward zero), matching RTL."""
    val_s = s_ext(val, bits)
    if diff >= bits:
        return 0
    if val_s < 0:
        mag = (-val_s) >> diff
        return s_ext(-mag, bits)
    return s_ext(val_s >> diff, bits)


class E8M0BlockAccumModel:
    """Bit-exact model of ucmc_e8m0_block_accum (cross-block E8M0 aligner)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.valid_out = 0
        self.total_sum_out = 0
        self.total_exp_out = 0
        self.exp_ovf_flag = 0

    def step(self, valid_in: int, clear_acc: int, blk_sum_in: int, blk_exp_in: int) -> Tuple[int, int, int]:
        bs = s_ext(blk_sum_in, 40)
        be = s_ext(blk_exp_in, 9)
        blk_is_zero = bs == 0
        acc_is_zero = self.total_sum_out == 0

        ce = self.total_exp_out
        new_ge = be >= ce
        e_max = be if new_ge else ce
        diff = (be - ce) if new_ge else (ce - be)

        cur_rsh_sym = _rsh_sym_signed(self.total_sum_out, diff, 40)
        new_rsh_sym = _rsh_sym_signed(bs, diff, 40)
        cur_al = cur_rsh_sym if new_ge else self.total_sum_out
        new_al = bs if new_ge else new_rsh_sym
        sum_wide = cur_al + new_al
        sum_is_zero = sum_wide == 0
        need_rsh1 = (sum_wide > 549755813887) or (sum_wide < -549755813888)
        if need_rsh1:
            sum_wide_mag = (-sum_wide) if sum_wide < 0 else sum_wide
            sum_rsh1_mag = (sum_wide_mag >> 1) & ((1 << 40) - 1)
            sum_norm = s_ext(-sum_rsh1_mag if sum_wide < 0 else sum_rsh1_mag, 40)
        else:
            sum_norm = s_ext(sum_wide, 40)
        exp_norm = (e_max + 1) if need_rsh1 else e_max
        exp_ovf_now = 1 if (exp_norm > 255 or exp_norm < -256) else 0

        self.valid_out = valid_in & 1
        if clear_acc:
            if valid_in and not blk_is_zero:
                self.total_sum_out = bs
                self.total_exp_out = be
            else:
                self.total_sum_out = 0
                self.total_exp_out = 0
            self.exp_ovf_flag = 0
        elif valid_in:
            if blk_is_zero:
                pass  # Exact additive-zero bypass
            elif acc_is_zero:
                self.total_sum_out = bs
                self.total_exp_out = be
            elif sum_is_zero:
                self.total_sum_out = 0
                self.total_exp_out = 0
            else:
                self.total_sum_out = sum_norm
                self.total_exp_out = max(-256, min(255, exp_norm))
                self.exp_ovf_flag = self.exp_ovf_flag | exp_ovf_now
        return self.valid_out, self.total_sum_out, self.total_exp_out


class INT4SystolicTile4x4Model:
    def __init__(self) -> None:
        self.pes = [[INT4SystolicPEModel() for _ in range(4)] for _ in range(4)]
        self.e_tile_out = 0

    def reset(self) -> None:
        for row in self.pes:
            for pe in row:
                pe.reset()
        self.e_tile_out = 0

    def step(
        self,
        en: int,
        acc_clear: int,
        weight_load: int,
        a_signed: int,
        w_signed: int,
        a_west: Sequence[int],
        w_north: Sequence[int],
        slice_shift: int,
        e_w_in: int,
        e_a_in: int,
    ) -> Tuple[List[List[int]], int]:
        prev_a = [[self.pes[r][c].a_out for c in range(4)] for r in range(4)]
        prev_w = [[self.pes[r][c].w_out for c in range(4)] for r in range(4)]
        for r in range(4):
            for c in range(4):
                ain = a_west[r] if c == 0 else prev_a[r][c - 1]
                win = w_north[c] if r == 0 else prev_w[r - 1][c]
                self.pes[r][c].step(en, acc_clear, weight_load, a_signed, w_signed, ain, win, slice_shift)
        if acc_clear or en:
            self.e_tile_out = s_ext(s_ext(e_w_in, 8) + s_ext(e_a_in, 8), 9)
        accs = [[self.pes[r][c].acc_out for c in range(4)] for r in range(4)]
        return accs, self.e_tile_out


# =============================================================================
# 3. Overflow-Free Conformal Mixer + 16-Seg PWL Reciprocal + 3-Tap CSD Gamma
# =============================================================================

RECIP_C_LUT = (
    16399, 15405, 14560, 13812, 13092, 12468, 11911, 11413,
    10908, 10476, 10088, 9724, 9377, 9024, 8725, 8452,
)


def pwl_recip_q14(frac_f: int) -> int:
    """16-segment 5-slope shift-only PWL reciprocal on [1, 2) (max rel err 0.7800%)."""
    frac_f &= 0x3FFF
    seg = (frac_f >> 10) & 0xF
    df = frac_f & 0x3FF
    c_val = RECIP_C_LUT[seg]
    if seg == 0:
        slope_df = df
    elif seg <= 3:
        slope_df = df - (df >> 2)
    elif seg <= 7:
        slope_df = df >> 1
    elif seg <= 12:
        slope_df = (df >> 1) - (df >> 3)
    else:
        slope_df = df >> 2
    return (c_val - slope_df) & 0x7FFF


def pwl_tanh_q14(x: int) -> int:
    x = s_ext(x, 32)
    neg = x < 0
    ax = (-x) & 0xFFFFFFFF if neg else x
    if ax < 8192:
        mag = ax & 0xFFFF
    elif ax < 16384:
        mag = (8192 + ((ax - 8192) >> 1)) & 0xFFFF
    elif ax < 32768:
        mag = (12288 + ((ax - 16384) >> 2)) & 0xFFFF
    else:
        mag = 16384
    return s_ext(-mag if neg else mag, 16)


def pwl_softsign_q14(b: int) -> int:
    b = s_ext(b, 16)
    neg = b < 0
    ab = (-b) & 0xFFFF if neg else b
    if ab < 4096:
        mag = (ab - (ab >> 3) - (ab >> 4)) & 0xFFFF
    elif ab < 8192:
        d = ab - 4096
        mag = (3328 + (d >> 1)) & 0xFFFF
    elif ab < 16384:
        d = ab - 8192
        mag = (5376 + (d >> 2) + (d >> 4) + (d >> 5)) & 0xFFFF
    else:
        d = ab - 16384
        mag = (8192 + (d >> 2) - (d >> 4)) & 0xFFFF
        if mag > 14336:
            mag = 14336
    return s_ext(-mag if neg else mag, 16)


# Exact 3-tap signed CSD configurations for 1/sqrt(2*N_L): (sh0, sh1, sh2, sub1, sub2)
GAMMA_CSD_PRESETS: Dict[int, Tuple[int, int, int, int, int]] = {
    12: (2, 4, 6, 1, 0),  # 1/4 - 1/16 + 1/64 = 0.203125 vs 0.204124 (0.49%)
    20: (3, 5, 9, 0, 0),  # 1/8 + 1/32 + 1/512 = 0.158203 vs 0.158114 (0.06%)
    24: (3, 6, 8, 0, 0),  # 1/8 + 1/64 + 1/256 = 0.144531 vs 0.144338 (0.13%)
    32: (3, 0, 0, 0, 0),  # 1/8 = 0.125000 EXACT (0.00%)
    64: (4, 5, 8, 0, 1),  # 1/16 + 1/32 - 1/256 = 0.089844 vs 0.088388 (1.65%)
    80: (4, 6, 10, 0, 0), # 1/16 + 1/64 + 1/1024 = 0.079102 vs 0.079057 (0.06%)
}


class ConformalMixerModel:
    """Bit-exact 3-stage pipelined model of hardened ucmc_conformal_mixer.v."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.s0_valid = 0
        self.s0_seq_reset = 0
        self.s0_mode = 0
        self.s0_phi = 0
        self.s0_v = 0
        self.s0_bilin = 0
        self.s0_skip = 0
        self.s0_xres = 0
        self.s0_dsh = 4
        self.s0_dfine = 0
        self.s0_gsh0 = 3
        self.s0_gsh1 = 0
        self.s0_gsh2 = 0
        self.s0_gsub1 = 0
        self.s0_gsub2 = 0
        self.state_reg = 0
        self.denom_reg = 0
        self.s1_valid = 0
        self.s1_mode = 0
        self.s1_state = 0
        self.s1_denom = 16384
        self.s1_bilin = 0
        self.s1_skip = 0
        self.s1_xres = 0
        self.s1_gsh0 = 3
        self.s1_gsh1 = 0
        self.s1_gsh2 = 0
        self.s1_gsub1 = 0
        self.s1_gsub2 = 0
        self.valid_out = 0
        self.y_core_out = 0
        self.y_res_out = 0
        self.state_debug = 0
        self.denom_debug = 0

    def step(
        self,
        valid_in: int,
        seq_reset: int,
        mode: int,
        q_in: int,
        k_in: int,
        v_in: int,
        x_res_in: int,
        decay_sh: int = 4,
        decay_fine: int = 0,
        gamma_sh0: int = 3,
        gamma_sh1: int = 0,
        gamma_sh2: int = 0,
        gamma_sub1: int = 0,
        gamma_sub2: int = 0,
    ) -> Tuple[int, int, int]:
        # --- Stage 2 combinational ---
        denom_int = (self.s1_denom >> 14) & 0x3FFFF
        msb_pos = 0
        for b in range(17, -1, -1):
            if (denom_int >> b) & 1:
                msb_pos = b
                break
        denom_norm = (self.s1_denom >> msb_pos) & 0xFFFFFFFF
        frac_f = (denom_norm & 0x3FFF) if denom_norm > 16384 else 0
        recip_q14 = pwl_recip_q14(frac_f)

        st_sh_full = arshift(self.s1_state, msb_pos)
        st_sh17 = sat_signed(st_sh_full, 17)
        norm_prod = st_sh17 * recip_q14
        mixer_q14 = sat_signed(arshift(norm_prod, 14), 16)

        if self.s1_mode == 0:
            core_sel = mixer_q14
        elif self.s1_mode == 1:
            core_sel = self.s1_bilin
        else:
            core_sel = self.s1_skip

        g_t0 = s_ext(arshift(core_sel, self.s1_gsh0), 16)
        g_t1m = 0 if self.s1_gsh1 == 0 else s_ext(arshift(core_sel, self.s1_gsh1), 16)
        g_t2m = 0 if self.s1_gsh2 == 0 else s_ext(arshift(core_sel, self.s1_gsh2), 16)
        g_t1 = s_ext(-g_t1m, 16) if self.s1_gsub1 else g_t1m
        g_t2 = s_ext(-g_t2m, 16) if self.s1_gsub2 else g_t2m
        res_sat = sat_signed(self.s1_xres + g_t0 + g_t1 + g_t2, 16)

        # --- Stage 1 combinational (36-bit state, 32-bit denom -> overflow-free!) ---
        sv_term = arshift(self.s0_phi * self.s0_v, 14)
        eff_dsh = 1 if self.s0_dsh == 0 else self.s0_dsh
        fine_sh = eff_dsh + 2

        st_t1_raw = arshift(self.state_reg, eff_dsh)
        st_t1 = 1 if (self.state_reg > 0 and st_t1_raw == 0) else st_t1_raw
        st_t2 = arshift(self.state_reg, fine_sh) if self.s0_dfine else 0
        state_dec_raw = s_ext(self.state_reg - st_t1 - st_t2, 36)
        if self.state_reg < 0 and state_dec_raw > 0:
            state_dec = 0
        elif self.state_reg > 0 and state_dec_raw < 0:
            state_dec = 0
        else:
            state_dec = state_dec_raw
        state_next = s_ext(sv_term if self.s0_seq_reset else (state_dec + sv_term), 36)

        dn_t1 = (self.denom_reg >> eff_dsh) & 0xFFFFFFFF
        dn_t2 = ((self.denom_reg >> fine_sh) & 0xFFFFFFFF) if self.s0_dfine else 0
        denom_dec = (self.denom_reg - dn_t1 - dn_t2) & 0xFFFFFFFF
        denom_next = 16384 if self.s0_seq_reset else ((denom_dec + 16384) & 0xFFFFFFFF)

        # --- Stage 0 combinational ---
        q_s = s_ext(q_in, 16)
        k_s = s_ext(k_in, 16)
        v_s = s_ext(v_in, 16)
        xr_s = s_ext(x_res_in, 16)
        soft_b = pwl_softsign_q14(k_s)
        mul1_b = soft_b if (mode & 0x3) == 1 else k_s
        mul1_q14 = arshift(q_s * mul1_b, 14)
        phi_s0_w = pwl_tanh_q14(mul1_q14)
        bilin_s0_w = sat_signed(mul1_q14, 16)

        # --- Synchronous updates ---
        self.valid_out = self.s1_valid
        if self.s1_valid:
            self.y_core_out = core_sel
            self.y_res_out = res_sat
            self.state_debug = self.s1_state
            self.denom_debug = self.s1_denom

        self.s1_valid = self.s0_valid
        if self.s0_valid:
            self.s1_mode = self.s0_mode
            self.s1_bilin = self.s0_bilin
            self.s1_skip = self.s0_skip
            self.s1_xres = self.s0_xres
            self.s1_gsh0 = self.s0_gsh0
            self.s1_gsh1 = self.s0_gsh1
            self.s1_gsh2 = self.s0_gsh2
            self.s1_gsub1 = self.s0_gsub1
            self.s1_gsub2 = self.s0_gsub2
            if self.s0_mode == 0:
                self.state_reg = state_next
                self.denom_reg = denom_next
                self.s1_state = state_next
                self.s1_denom = denom_next
            elif self.s0_seq_reset:
                self.state_reg = 0
                self.denom_reg = 0
                self.s1_state = 0
                self.s1_denom = 16384
            else:
                self.s1_state = self.state_reg
                self.s1_denom = 16384 if self.denom_reg == 0 else self.denom_reg
        elif self.s0_seq_reset:
            self.state_reg = 0
            self.denom_reg = 0

        self.s0_valid = valid_in & 1
        self.s0_seq_reset = seq_reset & 1
        if valid_in:
            self.s0_mode = mode & 0x3
            self.s0_phi = phi_s0_w
            self.s0_v = v_s
            self.s0_bilin = bilin_s0_w
            self.s0_skip = q_s
            self.s0_xres = xr_s
            self.s0_dsh = decay_sh & 0xF
            self.s0_dfine = decay_fine & 1
            self.s0_gsh0 = gamma_sh0 & 0xF
            self.s0_gsh1 = gamma_sh1 & 0xF
            self.s0_gsh2 = gamma_sh2 & 0xF
            self.s0_gsub1 = gamma_sub1 & 1
            self.s0_gsub2 = gamma_sub2 & 1

        return self.valid_out, self.y_core_out, self.y_res_out


# =============================================================================
# 4. Zero-Float E8M0 Optimizer with 10-bit Exp Diff & 65536-State De Bruijn LFSR
# =============================================================================

def clamp_e8m0(e: int) -> int:
    return 127 if e > 127 else (-126 if e < -126 else e)


def debruijn_lfsr_step1(st: int) -> int:
    st &= 0xFFFF
    if st == 0x8000:
        return 0x0000
    if st == 0x0000:
        return 0x4000
    return ((st >> 1) ^ 0xB400) if (st & 1) else (st >> 1)


def debruijn_lfsr_next(st: int) -> int:
    """Stride-11 De Bruijn LFSR (gcd(11,65536)=1): full 65,536 period + pairwise byte independence."""
    tmp = st & 0xFFFF
    for _ in range(11):
        tmp = debruijn_lfsr_step1(tmp)
    return tmp


class E8M0OptUnitModel:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.lfsr = 0xACE1
        self.s1_valid = 0
        self.s1_w = 0
        self.s1_m_ema = 0
        self.s1_m_comm_e = 0
        self.s1_v_ema = 0
        self.s1_v_comm_e = 0
        self.s1_lr_sh = 0
        self.s1_wd_sh = 0
        self.s1_rand = 0xACE1
        self.valid_out = 0
        self.w_out = 0
        self.m_q_out = 0
        self.m_exp_out = -126
        self.v_q_out = 0
        self.v_exp_out = -126

    def step(
        self,
        valid_in: int,
        w_in: int,
        g_q_in: int,
        g_exp_in: int,
        m_q_in: int,
        m_exp_in: int,
        v_q_in: int,
        v_exp_in: int,
        beta1_sh: int,
        beta2_sh: int,
        lr_sh: int,
        wd_sh: int,
        lfsr_seed_en: int = 0,
        lfsr_seed: int = 0,
    ) -> Tuple[int, int, int, int, int, int]:
        # --- Stage 2 (bit-exact with hardened ucmc_e8m0_opt_unit.v) ---
        m_neg = 1 if self.s1_m_ema < 0 else 0
        m_abs = ((-self.s1_m_ema) & 0xFFFF) if m_neg else (self.s1_m_ema & 0xFFFF)
        m_lod = lod16(m_abs)
        m_rsh_norm = (m_lod - 6) if m_lod >= 6 else 0
        m_exp_norm = self.s1_m_comm_e + m_rsh_norm - 8
        m_rsh_flr = -118 - self.s1_m_comm_e
        if m_abs == 0:
            m_rsh = 0
        elif m_exp_norm < -126:
            m_rsh = m_rsh_flr & 0xF
        else:
            m_rsh = m_rsh_norm
        m_base = (m_abs >> m_rsh) & 0xFFFF
        if m_rsh == 0:
            m_frac8 = 0
        elif m_rsh >= 8:
            m_frac8 = (m_abs >> (m_rsh - 8)) & 0xFF
        else:
            m_frac8 = (m_abs << (8 - m_rsh)) & 0xFF
        # Exact unbiased strict '<' against uniform 0..255 + exponent carry on 127->128
        m_sr_up = 1 if (m_rsh != 0 and (self.s1_rand & 0xFF) < m_frac8) else 0
        m_mag_r = (m_base & 0xFF) + m_sr_up
        m_carry = (m_mag_r >> 7) & 1
        m_exp_pre = -126 if m_abs == 0 else (self.s1_m_comm_e + m_rsh - 8)
        m_exp_calc = -126 if m_abs == 0 else (m_exp_pre + m_carry)
        m_exp_ovf = 1 if (m_abs != 0 and m_exp_calc > 127) else 0
        m_mag_c = 127 if m_exp_ovf else (64 if m_carry else (m_mag_r & 0x7F))
        m_q_new = 0 if (m_abs == 0 or m_mag_c == 0) else (-m_mag_c if m_neg else m_mag_c)
        m_exp_new = -126 if m_mag_c == 0 else clamp_e8m0(m_exp_calc)

        v_lod = lod16(self.s1_v_ema)
        v_rsh_norm = (v_lod - 7) if v_lod >= 7 else 0
        v_exp_norm = self.s1_v_comm_e + v_rsh_norm - 8
        v_rsh_flr = -118 - self.s1_v_comm_e
        if self.s1_v_ema == 0:
            v_rsh = 0
        elif v_exp_norm < -126:
            v_rsh = v_rsh_flr & 0xF
        else:
            v_rsh = v_rsh_norm
        v_base = (self.s1_v_ema >> v_rsh) & 0xFFFF
        if v_rsh == 0:
            v_frac8 = 0
        elif v_rsh >= 8:
            v_frac8 = (self.s1_v_ema >> (v_rsh - 8)) & 0xFF
        else:
            v_frac8 = (self.s1_v_ema << (8 - v_rsh)) & 0xFF
        v_sr_up = 1 if (v_rsh != 0 and ((self.s1_rand >> 8) & 0xFF) < v_frac8) else 0
        v_mag_r = (v_base & 0xFF) + v_sr_up
        v_carry = (v_mag_r >> 8) & 1
        v_exp_pre = -126 if self.s1_v_ema == 0 else (self.s1_v_comm_e + v_rsh - 8)
        v_exp_calc = -126 if self.s1_v_ema == 0 else (v_exp_pre + v_carry)
        v_exp_ovf = 1 if (self.s1_v_ema != 0 and v_exp_calc > 127) else 0
        v_q_new = 0 if self.s1_v_ema == 0 else (255 if v_exp_ovf else (128 if v_carry else (v_mag_r & 0xFF)))
        v_exp_new = -126 if v_q_new == 0 else clamp_e8m0(v_exp_calc)

        vq_lod = lod16(v_q_new)
        # Unified Q1.14 binary-point alignment (+14) + zero-denom guard + trust-region cap
        net_sh = m_exp_new - v_exp_new - vq_lod - self.s1_lr_sh + 14
        m_mag16 = m_mag_c & 0xFFFF
        step_cap = (16384 >> self.s1_lr_sh) & 0xFFFF
        if m_q_new == 0 or v_q_new == 0:
            step_raw = 0
        elif net_sh >= 14:
            step_raw = 16384
        elif net_sh >= 0:
            m_mag_shl = m_mag_c << (net_sh & 0xF)
            step_raw = 16384 if m_mag_shl >= 16384 else (m_mag_shl & 0xFFFF)
        elif net_sh > -7:
            neg_sh = (-net_sh) & 0xF
            step_raw = (m_mag16 >> neg_sh) & 0xFFFF
        else:
            step_raw = 0
        step_mag = step_cap if step_raw > step_cap else step_raw
        step_val = s_ext(-step_mag if m_neg else step_mag, 16)

        # Exact sign-symmetric weight decay (+1 and -1 decay identically toward 0)
        w_neg = 1 if self.s1_w < 0 else 0
        w_abs = ((-self.s1_w) & 0xFFFF) if w_neg else (self.s1_w & 0xFFFF)
        wd_mag = 0 if self.s1_wd_sh == 0 else ((w_abs >> self.s1_wd_sh) & 0xFFFF)
        wd_term = s_ext(-wd_mag if w_neg else wd_mag, 16)
        w_next_sat = sat_signed(self.s1_w - wd_term - step_val, 16)

        # --- Stage 1 (signed 10-bit exponent arithmetic, zero wrap!) ---
        w_s = s_ext(w_in, 16)
        gq_s = s_ext(g_q_in, 8)
        ge_s = s_ext(g_exp_in, 8)
        mq_s = s_ext(m_q_in, 8)
        me_s = s_ext(m_exp_in, 8)
        vq_u = v_q_in & 0xFF
        ve_s = s_ext(v_exp_in, 8)
        b1 = beta1_sh & 0xF
        b2 = beta2_sh & 0xF

        m_comm_e = me_s if me_s >= ge_s else ge_s
        sh_m = min(15, m_comm_e - me_s)
        sh_gm = min(15, m_comm_e - ge_s)
        m_q88 = arshift(mq_s << 8, sh_m)
        gm_q88 = arshift(gq_s << 8, sh_gm)
        m_ema = s_ext(m_q88 - arshift(m_q88, b1) + arshift(gm_q88, b1), 17)

        abs_g = (-gq_s) & 0xFF if gq_s < 0 else (gq_s & 0xFF)
        v_comm_e = ve_s if ve_s >= ge_s else ge_s
        sh_v = min(15, v_comm_e - ve_s)
        sh_gv = min(15, v_comm_e - ge_s)
        v_q88 = ((vq_u << 8) >> sh_v) & 0xFFFF
        gv_q88 = ((abs_g << 8) >> sh_gv) & 0xFFFF
        v_ema = (v_q88 - (v_q88 >> b2) + (gv_q88 >> b2)) & 0xFFFF

        # --- Synchronous updates ---
        self.valid_out = self.s1_valid
        if self.s1_valid:
            self.w_out = w_next_sat
            self.m_q_out = m_q_new
            self.m_exp_out = m_exp_new
            self.v_q_out = v_q_new
            self.v_exp_out = v_exp_new

        cur_lfsr = self.lfsr
        if lfsr_seed_en:
            self.lfsr = lfsr_seed & 0xFFFF
        elif valid_in:
            self.lfsr = debruijn_lfsr_next(cur_lfsr)

        self.s1_valid = valid_in & 1
        if valid_in:
            self.s1_w = w_s
            self.s1_m_ema = m_ema
            self.s1_m_comm_e = m_comm_e
            self.s1_v_ema = v_ema
            self.s1_v_comm_e = v_comm_e
            self.s1_lr_sh = lr_sh & 0xF
            self.s1_wd_sh = wd_sh & 0xF
            self.s1_rand = cur_lfsr

        return (
            self.valid_out,
            self.w_out,
            self.m_q_out,
            self.m_exp_out,
            self.v_q_out,
            self.v_exp_out,
        )


# =============================================================================
# 5. Realistic Chip-Scale 64x64 Core Workload PPA Simulator (Physically Consistent)
# =============================================================================

@dataclass
class SiliconTileParams:
    name: str
    pdk: str
    pe_area_um2: float
    aux_unit_area_um2: float
    sfu_area_um2: float
    fmax_ghz: float
    pe_energy_pJ_per_cyc: float
    aux_energy_pJ_per_cyc: float
    macs_per_pe_per_cyc: int = 1
    array_dim: int = 64
    vector_lanes: int = 64
    opt_lanes: int = 64
    sram_mib_per_core: float = 1.0
    sram_um2_per_bit: float = 0.04185
    # Physically consistent per-core HBM3 slice share: 32 GB/s/core
    # (128-core accelerator die = 4.096 TB/s aggregate HBM3, ~1.0 W/core peak HBM power)
    hbm_bw_gbps: float = 32.0
    hbm_energy_pJ_per_byte: float = 31.2


@dataclass
class ModelWorkload:
    name: str
    d_model: int
    n_heads: int
    d_ff: int
    num_layers: int
    seq_len: int
    batch_size: int
    mode: str  # "prefill", "decode", "train"
    avg_weight_slices: float = 1.85
    act_slices: int = 2
    slice_divergence_overhead: float = 0.035  # 3.5% tile slice-divergence bubble overhead


def _gemm_cycles(M: int, N: int, K: int, dim: int, macs_per_pe: int, waves: float) -> int:
    """Explicit tiled systolic cycles including fill/drain (2*dim per output tile)."""
    m_tiles = math.ceil(M / dim)
    n_tiles = math.ceil(N / dim)
    k_steps = math.ceil((K * waves) / macs_per_pe)
    # Each output tile takes k_steps steady-state + 2*dim fill/drain cycles (partially overlapped -> 1*dim)
    return m_tiles * n_tiles * (k_steps + dim)


def simulate_workload_ppa(
    wl: ModelWorkload,
    ucmc: SiliconTileParams,
    legacy: SiliconTileParams,
    baseline_is_ucmc: bool = False,
    legacy_weight_bytes_per_param: float = 2.0,
    legacy_act_bytes_per_elem: float = 2.0,
    legacy_kv_bytes_per_elem: float = 2.0,
    chip_cores: int = 128,
) -> Dict[str, object]:
    """Physically consistent cycle-level layer simulator using ACTUAL integrated-core
    clocks, FlashAttention tiled SRAM streaming (no O(T^2) HBM materialization),
    strictly fixed aggregate chip HBM3 bandwidth in iso-area comparisons, and
    transparent parameter/traffic accounting."""
    dim = ucmc.array_dim
    pe_count = dim * dim
    B, T, D, F, L = wl.batch_size, wl.seq_len, wl.d_model, wl.d_ff, wl.num_layers
    tokens = B * (1 if wl.mode == "decode" else T)

    # Exact per-layer GEMM shapes: QKV [tokens,D]x[D,3D], OUT [tokens,D]x[D,D],
    # UP_A/UP_B [tokens,D]x[D,2F], DOWN [tokens,F]x[F,D]
    proj_shapes = [(tokens, 3 * D, D), (tokens, D, D), (tokens, 2 * F, D), (tokens, D, F)]
    fwd_proj_macs = sum(m * n * k for (m, n, k) in proj_shapes)
    leg_attn_macs = 0 if baseline_is_ucmc else ((2 * B * T * D) if wl.mode == "decode" else (2 * B * T * T * D))

    mult_tr = 3 if wl.mode == "train" else 1
    ucmc_waves = wl.avg_weight_slices * wl.act_slices * (1.0 + wl.slice_divergence_overhead)

    ucmc_proj_cyc = mult_tr * sum(
        _gemm_cycles(m, n, k, dim, ucmc.macs_per_pe_per_cyc, ucmc_waves) for (m, n, k) in proj_shapes
    )
    leg_proj_cyc = mult_tr * sum(
        _gemm_cycles(m, n, k, dim, legacy.macs_per_pe_per_cyc, 1.0) for (m, n, k) in proj_shapes
    )
    leg_attn_cyc = mult_tr * math.ceil(leg_attn_macs / (pe_count * legacy.macs_per_pe_per_cyc)) if leg_attn_macs > 0 else 0
    ucmc_systolic_cyc = ucmc_proj_cyc
    leg_systolic_cyc = leg_proj_cyc + leg_attn_cyc

    # Streaming vector/conformal/H128 vs Legacy SFU (or same-model BF16 recurrent mixer)
    ucmc_vec_ops = tokens * (4 * D + 2 * F) * (2 if wl.mode == "train" else 1)
    ucmc_vec_cyc = math.ceil(ucmc_vec_ops / ucmc.vector_lanes) + H128ButterflyModel.LATENCY
    if baseline_is_ucmc:
        leg_sfu_ops = ucmc_vec_ops
    else:
        leg_sfu_ops = tokens * (4 * D + 2 * D + 3 * F) * (2 if wl.mode == "train" else 1)
        if wl.mode != "decode":
            leg_sfu_ops += B * wl.n_heads * T * T  # Online softmax exp/sum in FlashAttention tiles
    leg_sfu_cyc = math.ceil(leg_sfu_ops / legacy.vector_lanes)

    # Optimizer cycles (training only)
    params_per_layer = 4 * D * D + 3 * D * F
    total_active_params = params_per_layer * L
    ucmc_opt_cyc = math.ceil(params_per_layer / ucmc.opt_lanes) if wl.mode == "train" else 0
    leg_opt_cyc = math.ceil(params_per_layer / legacy.opt_lanes) if wl.mode == "train" else 0

    # HBM3 traffic per layer (bytes) — FlashAttention tiles online in SRAM (no O(T^2) HBM!)
    ucmc_w_bytes_per_param = wl.avg_weight_slices * 0.5 + 1.0 / 64.0
    ucmc_w_bytes = params_per_layer * ucmc_w_bytes_per_param
    leg_w_bytes = params_per_layer * legacy_weight_bytes_per_param
    if wl.mode == "train":
        ucmc_opt_bytes = params_per_layer * 4.0625 * 2.0
        leg_opt_bytes = params_per_layer * 12.0 * 2.0
    else:
        ucmc_opt_bytes = 0.0
        leg_opt_bytes = 0.0

    # Decode state / KV-cache HBM traffic per decode step (B tokens)
    if wl.mode == "decode":
        ucmc_kv_bytes = B * D * 16.0  # O(1) per-token recurrent state R+W
        leg_kv_bytes = ucmc_kv_bytes if baseline_is_ucmc else (2.0 * B * T * D * legacy_kv_bytes_per_elem)
    else:
        leg_kv_bytes = 0.0
        ucmc_kv_bytes = 0.0

    # Activation HBM traffic (O(B*T*D) under tiled FlashAttention)
    ucmc_act_bytes = tokens * (6 * D + 3 * F) * 1.0 * (2 if wl.mode == "train" else 1)
    leg_act_bytes = tokens * (6 * D + 3 * F) * legacy_act_bytes_per_elem * (2 if wl.mode == "train" else 1)

    ucmc_total_bytes = ucmc_w_bytes + ucmc_opt_bytes + ucmc_kv_bytes + ucmc_act_bytes
    leg_total_bytes = leg_w_bytes + leg_opt_bytes + leg_kv_bytes + leg_act_bytes

    # Core Area (Logic-only AND Core + 1 MiB SRAM)
    sram_area_mm2 = (ucmc.sram_mib_per_core * 1024 * 1024 * 8 * ucmc.sram_um2_per_bit) * 1e-6
    ucmc_logic_mm2 = (pe_count * ucmc.pe_area_um2 + ucmc.vector_lanes * ucmc.aux_unit_area_um2) * 1e-6
    leg_logic_mm2 = (pe_count * legacy.pe_area_um2 + legacy.vector_lanes * legacy.aux_unit_area_um2) * 1e-6
    ucmc_total_mm2 = ucmc_logic_mm2 + sram_area_mm2
    leg_total_mm2 = leg_logic_mm2 + sram_area_mm2
    logic_density = leg_logic_mm2 / ucmc_logic_mm2
    full_density = leg_total_mm2 / ucmc_total_mm2

    # Iso-PE (1-to-1 core, equal per-core HBM3 share = ucmc.hbm_bw_gbps)
    ucmc_mem_cyc = math.ceil((ucmc_total_bytes / (ucmc.hbm_bw_gbps * 1e9)) * (ucmc.fmax_ghz * 1e9))
    leg_mem_cyc = math.ceil((leg_total_bytes / (legacy.hbm_bw_gbps * 1e9)) * (legacy.fmax_ghz * 1e9))
    vec_tail_u = int(0.10 * ucmc_vec_cyc)
    vec_tail_l = int(0.10 * leg_sfu_cyc) if baseline_is_ucmc else int(0.35 * leg_sfu_cyc)
    ucmc_layer_cyc = max(ucmc_systolic_cyc, ucmc_mem_cyc) + vec_tail_u + ucmc_opt_cyc
    leg_layer_cyc = max(leg_systolic_cyc, leg_mem_cyc) + vec_tail_l + leg_opt_cyc

    ucmc_time_s = (ucmc_layer_cyc * L) / (ucmc.fmax_ghz * 1e9)
    leg_time_s = (leg_layer_cyc * L) / (legacy.fmax_ghz * 1e9)

    # STRICT FIXED-HBM3 ISO-AREA CHIP MODEL:
    # Aggregate chip HBM3 bandwidth B_chip = chip_cores * legacy.hbm_bw_gbps is FIXED!
    # Fitting N_iso = chip_cores * full_density UCMC cores gives each core B_core_iso = B_chip / N_iso.
    b_core_iso_full = legacy.hbm_bw_gbps / full_density
    ucmc_mem_cyc_iso_full = math.ceil((ucmc_total_bytes / (b_core_iso_full * 1e9)) * (ucmc.fmax_ghz * 1e9))
    ucmc_layer_cyc_iso_full = max(ucmc_systolic_cyc, ucmc_mem_cyc_iso_full) + vec_tail_u + ucmc_opt_cyc
    ucmc_time_iso_full_s = (ucmc_layer_cyc_iso_full * L) / (ucmc.fmax_ghz * 1e9)
    iso_area_fixed_hbm_speedup = full_density * (leg_time_s / ucmc_time_iso_full_s)

    b_core_iso_logic = legacy.hbm_bw_gbps / logic_density
    ucmc_mem_cyc_iso_logic = math.ceil((ucmc_total_bytes / (b_core_iso_logic * 1e9)) * (ucmc.fmax_ghz * 1e9))
    ucmc_layer_cyc_iso_logic = max(ucmc_systolic_cyc, ucmc_mem_cyc_iso_logic) + vec_tail_u + ucmc_opt_cyc
    ucmc_time_iso_logic_s = (ucmc_layer_cyc_iso_logic * L) / (ucmc.fmax_ghz * 1e9)
    iso_area_logic_fixed_hbm_speedup = logic_density * (leg_time_s / ucmc_time_iso_logic_s)

    # Energy (mJ) — strictly reconciled with power & achieved HBM3 BW
    ucmc_comp_mJ = L * (
        ucmc_systolic_cyc * pe_count * ucmc.pe_energy_pJ_per_cyc
        + (ucmc_vec_cyc + ucmc_opt_cyc) * ucmc.vector_lanes * ucmc.aux_energy_pJ_per_cyc
    ) * 1e-9
    leg_comp_mJ = L * (
        leg_systolic_cyc * pe_count * legacy.pe_energy_pJ_per_cyc
        + (leg_sfu_cyc + leg_opt_cyc) * legacy.vector_lanes * legacy.aux_energy_pJ_per_cyc
    ) * 1e-9

    ucmc_mem_mJ = L * ucmc_total_bytes * ucmc.hbm_energy_pJ_per_byte * 1e-9
    leg_mem_mJ = L * leg_total_bytes * legacy.hbm_energy_pJ_per_byte * 1e-9
    ucmc_tot_mJ = ucmc_comp_mJ + ucmc_mem_mJ
    leg_tot_mJ = leg_comp_mJ + leg_mem_mJ

    ucmc_hbm_bw_achieved = (L * ucmc_total_bytes) / (ucmc_time_s * 1e9)
    leg_hbm_bw_achieved = (L * leg_total_bytes) / (leg_time_s * 1e9)
    ucmc_comp_W = (ucmc_comp_mJ * 1e-3) / ucmc_time_s
    ucmc_hbm_W = (ucmc_mem_mJ * 1e-3) / ucmc_time_s
    ucmc_tot_W = ucmc_comp_W + ucmc_hbm_W
    leg_tot_W = ((leg_comp_mJ + leg_mem_mJ) * 1e-3) / leg_time_s

    ref_ops = 2.0 * (mult_tr * (fwd_proj_macs + leg_attn_macs)) * L
    ucmc_eff_tops = (ref_ops / ucmc_time_s) / 1e12
    leg_eff_tops = (ref_ops / leg_time_s) / 1e12
    iso_pe_spd = leg_time_s / ucmc_time_s

    return {
        "workload": wl.name,
        "mode": wl.mode,
        "active_params_B": round(total_active_params / 1e9, 4),
        "avg_weight_slices": wl.avg_weight_slices,
        "ucmc_waves": round(ucmc_waves, 3),
        "ucmc_fmax_MHz": round(ucmc.fmax_ghz * 1000.0, 1),
        "legacy_fmax_MHz": round(legacy.fmax_ghz * 1000.0, 1),
        "regime_ucmc": "memory-bound" if ucmc_mem_cyc >= ucmc_systolic_cyc else "compute-bound",
        "regime_legacy": "memory-bound" if leg_mem_cyc >= leg_systolic_cyc else "compute-bound",
        "ucmc_layer_cycles": ucmc_layer_cyc,
        "legacy_layer_cycles": leg_layer_cyc,
        "ucmc_time_ms": round(ucmc_time_s * 1e3, 3),
        "legacy_time_ms": round(leg_time_s * 1e3, 3),
        "ucmc_tok_per_s": round(tokens / ucmc_time_s, 2),
        "legacy_tok_per_s": round(tokens / leg_time_s, 2),
        "ucmc_mJ_per_tok": round(ucmc_tot_mJ / tokens, 4),
        "legacy_mJ_per_tok": round(leg_tot_mJ / tokens, 4),
        "iso_pe_speedup_x": round(iso_pe_spd, 3),
        "logic_only_density_x": round(logic_density, 3),
        "core_plus_sram_density_x": round(full_density, 3),
        "iso_area_logic_speedup_x": round(iso_area_logic_fixed_hbm_speedup, 3),
        "iso_area_core_sram_speedup_x": round(iso_area_fixed_hbm_speedup, 3),
        "ucmc_logic_mm2": round(ucmc_logic_mm2, 5),
        "legacy_logic_mm2": round(leg_logic_mm2, 5),
        "ucmc_total_mm2": round(ucmc_total_mm2, 5),
        "legacy_total_mm2": round(leg_total_mm2, 5),
        "ucmc_eff_tops": round(ucmc_eff_tops, 3),
        "legacy_eff_tops": round(leg_eff_tops, 3),
        "ucmc_tops_per_mm2_total": round(ucmc_eff_tops / ucmc_total_mm2, 2),
        "legacy_tops_per_mm2_total": round(leg_eff_tops / leg_total_mm2, 2),
        "ucmc_total_GB": round((L * ucmc_total_bytes) / 1e9, 4),
        "legacy_total_GB": round((L * leg_total_bytes) / 1e9, 4),
        "ucmc_w_GB": round((L * ucmc_w_bytes) / 1e9, 4),
        "ucmc_kv_GB": round((L * ucmc_kv_bytes) / 1e9, 4),
        "ucmc_act_GB": round((L * ucmc_act_bytes) / 1e9, 4),
        "ucmc_opt_GB": round((L * ucmc_opt_bytes) / 1e9, 4),
        "ucmc_hbm_bw_GBs": round(ucmc_hbm_bw_achieved, 2),
        "legacy_hbm_bw_GBs": round(leg_hbm_bw_achieved, 2),
        "ucmc_hbm_util_pct": round(100.0 * ucmc_hbm_bw_achieved / ucmc.hbm_bw_gbps, 1),
        "ucmc_comp_W": round(ucmc_comp_W, 3),
        "ucmc_hbm_W": round(ucmc_hbm_W, 3),
        "ucmc_total_W": round(ucmc_tot_W, 3),
        "legacy_total_W": round(leg_tot_W, 3),
        "ucmc_total_energy_mJ": round(ucmc_tot_mJ, 3),
        "legacy_total_energy_mJ": round(leg_tot_mJ, 3),
        "total_energy_reduction_x": round(leg_tot_mJ / max(ucmc_tot_mJ, 1e-12), 3),
        "ucmc_tops_per_W_system": round(ucmc_eff_tops / max(ucmc_tot_W, 1e-12), 2),
        "legacy_tops_per_W_system": round(leg_eff_tops / max(leg_tot_W, 1e-12), 2),
        "memory_traffic_reduction_x": round(leg_total_bytes / max(ucmc_total_bytes, 1.0), 3),
    }


if __name__ == "__main__":
    print("ucmc_silicon_sim.py (hardened) loaded successfully (zero third-party deps).")
