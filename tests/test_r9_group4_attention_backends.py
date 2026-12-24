#!/usr/bin/env python3
"""
Round 9 Group 4 Attention-Reduction & Backend Regression Suite:
  - R9-P1-14: Unified overflow-safe V scale formula ((vmax*0.5 - vmin*0.5)/7.5) matching KV cache bit-for-bit
  - R9-P1-15: Pure-FP32 exponent-scaled unnormalized Double-Float online softmax & Split-K (all 24 perms of [2^34,1,0,-2^34])
  - R9-P1-16: Near-FLT_MAX block reconstruction headroom guard (V = +-FLT_MAX on T=1,19,32,33,64,513 -> finite, zero Inf/NaN)
  - R9-P1-17: Power-of-2 scale-shift overflow guard (finite scale = +-1e38 / +-FLT_MAX never drops valid tokens)
  - R9-P1-18: Exact IEEE-754 FP32 division (__fdiv_rn / /) instead of reciprocal multiply in Q/K quantization
  - R9-P1-19: Removal of global mutable _DomAccel_BUF_CACHE scratch aliasing across concurrent/interleaved calls
  - H-Pending: DomAccel Triton BLOCK_D = next_power_of_2(D) masking for non-power-of-2 D=96
"""
import importlib.util
import itertools
import math
import pathlib
import sys
import types

import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import AllINT4KVLayer


def _load_dom_accel_module(mod_name: str = "dom_accel_triton_ops_r9_test"):
    """Load hardware/kernels/dom_accel_triton_ops.py with a minimal fake triton if triton is unavailable."""
    had_triton = "triton" in sys.modules
    had_tl = "triton.language" in sys.modules
    old_triton = sys.modules.get("triton")
    old_tl = sys.modules.get("triton.language")
    if not had_triton:
        fake_triton = types.ModuleType("triton")
        fake_triton.jit = lambda fn: fn
        fake_tl = types.ModuleType("triton.language")
        fake_tl.constexpr = int
        fake_triton.language = fake_tl
        sys.modules["triton"] = fake_triton
        sys.modules["triton.language"] = fake_tl
    try:
        spec = importlib.util.spec_from_file_location(
            mod_name,
            str(REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if not had_triton:
            sys.modules.pop("triton", None)
            sys.modules.pop("triton.language", None)
        else:
            sys.modules["triton"] = old_triton
            if had_tl:
                sys.modules["triton.language"] = old_tl


def _f32(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).item())


def _fma32(a: float, b: float, c: float) -> float:
    return _f32(math.fma(float(a), float(b), float(c))) if hasattr(math, "fma") else _f32(float(a) * float(b) + float(c))


def _cuda_two_sum(a: float, b: float):
    a, b = _f32(a), _f32(b)
    s = _f32(a + b)
    v = _f32(s - a)
    e = _f32(_f32(a - _f32(s - v)) + _f32(b - v))
    return s, e


def _cuda_two_prod(a: float, b: float):
    a, b = _f32(a), _f32(b)
    p = _f32(a * b)
    e = _fma32(a, b, -p)
    return p, e


def _cuda_df_add(a_hi: float, a_lo: float, b_hi: float, b_lo: float):
    s1, s2 = _cuda_two_sum(a_hi, b_hi)
    t1, t2 = _cuda_two_sum(a_lo, b_lo)
    v_hi, v_lo = _cuda_two_sum(s1, _f32(s2 + t1))
    return _cuda_two_sum(v_hi, _f32(t2 + v_lo))


def _cuda_df_mul_f32(a_hi: float, a_lo: float, b: float):
    p_hi, p_lo = _cuda_two_prod(a_hi, b)
    p_lo = _fma32(a_lo, b, p_lo)
    return _cuda_two_sum(p_hi, p_lo)


def _cuda_df_div_to_f32(a_hi: float, a_lo: float, b_hi: float, b_lo: float) -> float:
    q1 = _f32(a_hi / b_hi)
    p_hi, p_lo = _cuda_df_mul_f32(b_hi, b_lo, q1)
    rem_hi, _ = _cuda_df_add(a_hi, a_lo, -p_hi, -p_lo)
    q2 = _f32(rem_hi / b_hi)
    return _f32(q1 + q2)


def _cuda_exp6_compress(e: list):
    q = _f32(e[5])
    out = [0.0] * 6
    for i in range(4, -1, -1):
        s, err = _cuda_two_sum(e[i], q)
        out[i + 1] = err
        q = s
    out[0] = q
    tmp = [0.0] * 6
    k = 0
    cur = out[0]
    for i in range(1, 6):
        s, err = _cuda_two_sum(cur, out[i])
        if err != 0.0:
            tmp[k] = s
            k += 1
            cur = err
        else:
            cur = s
    if cur != 0.0 and k < 6:
        tmp[k] = cur
    return tmp


def _cuda_exp6_add_scalar(e: list, x: float):
    x = _f32(x)
    if x == 0.0:
        return list(e)
    out = list(e)
    for i in range(6):
        s, err = _cuda_two_sum(out[i], x)
        out[i] = s
        x = err
    return _cuda_exp6_compress(out)


def _cuda_exp6_scale(e: list, alpha: float):
    alpha = _f32(alpha)
    if alpha == 1.0:
        return list(e)
    if alpha == 0.0:
        return [0.0] * 6
    out = [0.0] * 6
    for i in range(6):
        if e[i] != 0.0:
            p, err = _cuda_two_prod(e[i], alpha)
            out = _cuda_exp6_add_scalar(out, p)
            if err != 0.0:
                out = _cuda_exp6_add_scalar(out, err)
    return out


def _cuda_df_convex_merge(num: list, o_exp: int, alpha: float, blk_val: float, l_blk_hi: float, l_blk_lo: float):
    """Exact Python replay of CUDA 6-limb Shewchuk df_convex_merge / df_convex_merge_p."""
    num = _cuda_exp6_scale(num, alpha)
    if num[0] == 0.0 and num[1] == 0.0:
        o_exp = 0
    need_b = 0
    if blk_val != 0.0 and l_blk_hi > 0.0:
        _, eb = math.frexp(abs(blk_val))
        _, el = math.frexp(abs(l_blk_hi))
        nb_e = (eb + el) - 70
        if nb_e > 0:
            need_b = nb_e
    need_n = o_exp
    if num[0] != 0.0:
        _, en = math.frexp(abs(num[0]))
        if en > 85:
            need_n = o_exp + (en - 70)
    new_exp = max(o_exp, need_b, need_n)
    if new_exp > o_exp:
        d_exp = o_exp - new_exp
        num = [_f32(math.ldexp(v, d_exp)) for v in num]
        o_exp = new_exp
    b_scaled = blk_val if o_exp == 0 else _f32(math.ldexp(blk_val, -o_exp))
    b_hi, b_lo = _cuda_df_mul_f32(l_blk_hi, l_blk_lo, b_scaled)
    num = _cuda_exp6_add_scalar(num, b_hi)
    if b_lo != 0.0:
        num = _cuda_exp6_add_scalar(num, b_lo)
    if num[0] == 0.0 and num[1] == 0.0:
        o_exp = 0
    else:
        _, e_out = math.frexp(abs(num[0]))
        if e_out > 90:
            bump = e_out - 70
            num = [_f32(math.ldexp(v, -bump)) for v in num]
            o_exp += bump
    return num, o_exp


def _cuda_df_add_weighted(acc: list, acc_exp: int, v_limbs: list, v_exp: int, w: float):
    """Exact Python replay of CUDA 6-limb Shewchuk df_add_weighted."""
    p = _cuda_exp6_scale(v_limbs, w)
    if p[0] == 0.0 and p[1] == 0.0:
        return acc, acc_exp
    if acc[0] == 0.0 and acc[1] == 0.0:
        return p, v_exp
    new_exp = max(acc_exp, v_exp)
    _, ea = math.frexp(abs(acc[0]))
    _, ep = math.frexp(abs(p[0]))
    if ea > 85:
        new_exp = max(new_exp, acc_exp + (ea - 70))
    if ep > 85:
        new_exp = max(new_exp, v_exp + (ep - 70))
    if new_exp > acc_exp:
        da = acc_exp - new_exp
        acc = [_f32(math.ldexp(v, da)) for v in acc]
        acc_exp = new_exp
    if new_exp > v_exp:
        dv = v_exp - new_exp
        p = [_f32(math.ldexp(v, dv)) for v in p]
    for i in range(6):
        if p[i] != 0.0:
            acc = _cuda_exp6_add_scalar(acc, p[i])
    if acc[0] == 0.0 and acc[1] == 0.0:
        acc_exp = 0
    else:
        _, eo = math.frexp(abs(acc[0]))
        if eo > 90:
            bump = eo - 70
            acc = [_f32(math.ldexp(v, -bump)) for v in acc]
            acc_exp += bump
    return acc, acc_exp


def _quantized_const_v_block_output(val: float, n_tok: int = 32) -> float:
    """Run the production single-block quantized V path to get exact block output pv_blk."""
    q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    k = torch.zeros(1, 1, n_tok, 32, dtype=torch.float32)
    v = torch.full((1, 1, n_tok, 32), val, dtype=torch.float32)
    return float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v)[0, 0, 0, 0].item())


# =============================================================================
# R9-P1-14: Dense vs physical KV cache canonical overflow-safe V scale (1.625!)
# =============================================================================
def test_r9_p1_14_v_scale_dense_proxy_parity_and_overflow_safety():
    for T in (1, 19, 32, 33):
        q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
        k = torch.zeros(1, 1, T, 32, dtype=torch.float32)
        v = torch.zeros(1, 1, T, 32, dtype=torch.float32)
        v[..., 1] = 24.375
        v[..., 2] = 8.0

        layer = AllINT4KVLayer()
        kp, vp = layer.update(k, v)
        _, _, _, vs_proxy, _ = layer.unpack_chunk(0, T)
        assert (vs_proxy == 1.625).all(), f"Expected exact 1.625 scale from proxy, got {vs_proxy.unique()}"

        o_dense = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v)
        o_proxy = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp)
        assert float((o_dense - o_proxy).abs().max().item()) == 0.0, (
            f"R9-P1-14 dense/proxy mismatch at T={T}: max diff={(o_dense - o_proxy).abs().max().item()}"
        )

    # Overflow safety on vmax - vmin > FLT_MAX ([-FLT_MAX, +FLT_MAX])
    flt_max = torch.finfo(torch.float32).max
    v_ext = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    v_ext[..., 0] = -flt_max
    v_ext[..., 1] = flt_max
    vmin, vmax = v_ext.amin(dim=-1, keepdim=True), v_ext.amax(dim=-1, keepdim=True)
    vspan = (vmax * 0.5 - vmin * 0.5) / 7.5
    assert torch.isfinite(vspan).all()
    assert float(bo.quant_scale_e5m3_ceil(vspan.clamp(min=1e-8)).item()) == 122880.0

    # Verify ZERO *(2.0/15.0) or *(2.0f/15.0f) remain in any backend source
    for rel in (
        "allint4/inference/backend_ops.py",
        "hardware/kernels/dom_accel_triton_ops.py",
        "hardware/kernels/cuda_flash_decode_u8_kv.cu",
        "hardware/kernels/cuda_flash_prefill_u8_kv.cu",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "2.0 / 15.0" not in src and "2.0f / 15.0f" not in src, f"{rel} still uses inaccurate *(2/15)!"


# =============================================================================
# R9-P1-15: Cross-block & Split-K catastrophic cancellation (all 24 perms + T=513)
# =============================================================================
def test_r9_p1_15_cross_block_and_splitk_cancellation_all_24_perms():
    # Compute exact FP64 oracle over production quantized block outputs
    blk_q_vals = {val: _quantized_const_v_block_output(val, 32) for val in (2.0**34, 1.0, 0.0, -(2.0**34))}
    oracle_128 = sum(blk_q_vals[v] * 32.0 for v in (2.0**34, 1.0, 0.0, -(2.0**34))) / 128.0
    oracle_513 = sum(blk_q_vals[v] * 32.0 for v in (2.0**34, 1.0, 0.0, -(2.0**34))) / 513.0
    assert abs(oracle_128 - 0.25) < 1e-4
    assert abs(oracle_513 - (32.0 / 513.0)) < 1e-4

    q129 = torch.zeros(1, 1, 129, 32, dtype=torch.float32)
    k129 = torch.zeros(1, 1, 129, 32, dtype=torch.float32)
    base_blocks = [2.0**34, 1.0, 0.0, -(2.0**34)]

    dom_accel = _load_dom_accel_module()

    # 1. ALL 24 permutations on portable (dense + proxy), DomAccel DF merge, and CUDA prefill/decode DF replay!
    for perm in itertools.permutations(base_blocks):
        v129 = torch.zeros(1, 1, 129, 32, dtype=torch.float32)
        for bi, val in enumerate(perm):
            v129[:, :, bi * 32 : (bi + 1) * 32] = val
        out_dense = bo.portable_blk32_e5m3_q2p2_sdpa(q129, k129, v129, is_causal=True)
        got_dense = float(out_dense[0, 0, 127, 0].item())
        assert abs(got_dense - oracle_128) < 1e-6, f"Portable dense failed perm={perm}: got={got_dense}, oracle={oracle_128}"

        # CUDA 6-limb Shewchuk source replay (4 sealed/raw blocks with equal m_b=0, l_b=32)
        num_c, nexp = [0.0] * 6, 0
        lh, ll = 0.0, 0.0
        for val in perm:
            b_o = _f32(blk_q_vals[val])
            lh, ll = _cuda_df_add(lh, ll, 32.0, 0.0)
            num_c, nexp = _cuda_df_convex_merge(num_c, nexp, 1.0, b_o, 32.0, 0.0)
        got_cuda = _f32(math.ldexp(_cuda_df_div_to_f32(num_c[0], num_c[1], lh, ll), nexp))
        assert abs(got_cuda - oracle_128) < 1e-6, f"CUDA 6-limb replay failed perm={perm}: got={got_cuda}, oracle={oracle_128}"

        # DomAccel 6-limb Shewchuk host helper replay
        p_limbs = [torch.zeros((1, 1), dtype=torch.float32) for _ in range(6)]
        p_ne = torch.zeros((1, 1), dtype=torch.int32)
        p_l1 = torch.zeros((1, 1), dtype=torch.float32)
        p_lh = torch.zeros((1, 1), dtype=torch.float32)
        p_ll = torch.zeros((1, 1), dtype=torch.float32)
        one_t = torch.ones((1, 1), dtype=torch.float32)
        l32_t = torch.full((1, 1), 32.0, dtype=torch.float32)
        z_t = torch.zeros((1, 1), dtype=torch.float32)
        for val in perm:
            b_t = torch.full((1, 1), blk_q_vals[val], dtype=torch.float32)
            p_lh, p_ll = dom_accel._dom_accel_df_add_f32(p_lh, p_ll, l32_t, z_t)
            p_limbs, p_ne, p_l1, _ = dom_accel._dom_accel_df_online_num_merge(p_limbs, p_ne, p_l1, one_t, b_t, l32_t, z_t)
        got_dom_accel = float(torch.ldexp(dom_accel._dom_accel_df_div_to_f32(p_limbs[0], p_limbs[1], p_lh, p_ll), p_ne).item())
        assert abs(got_dom_accel - oracle_128) < 1e-6, f"DomAccel 6-limb failed perm={perm}: got={got_dom_accel}, oracle={oracle_128}"

    # Physical KV proxy check on canonical counterexample [2^34, 1, 0, -2^34]
    v129_c = torch.zeros(1, 1, 129, 32, dtype=torch.float32)
    for bi, val in enumerate(base_blocks):
        v129_c[:, :, bi * 32 : (bi + 1) * 32] = val
    layer129 = AllINT4KVLayer()
    kp129, vp129 = layer129.update(k129, v129_c)
    out_proxy = bo.portable_blk32_e5m3_q2p2_sdpa(q129, kp129, vp129, is_causal=True)
    assert abs(float(out_proxy[0, 0, 127, 0].item()) - oracle_128) < 1e-6

    # 2. T=513 single token (16 blocks + 1 tail = 513), 4 splits: BOTH all-in-split-0 AND cross-split placement!
    q513 = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    k513 = torch.zeros(1, 1, 513, 32, dtype=torch.float32)
    v513 = torch.zeros(1, 1, 513, 32, dtype=torch.float32)
    for bi, val in enumerate(base_blocks):
        v513[:, :, bi * 32 : (bi + 1) * 32] = val
    layer513 = AllINT4KVLayer()
    kp513, vp513 = layer513.update(k513, v513)
    got513_d = float(bo.portable_blk32_e5m3_q2p2_sdpa(q513, k513, v513)[0, 0, 0, 0].item())
    got513_p = float(bo.portable_blk32_e5m3_q2p2_sdpa(q513, kp513, vp513)[0, 0, 0, 0].item())
    assert abs(got513_d - oracle_513) < 1e-6
    assert abs(got513_p - oracle_513) < 1e-6

    # CUDA 6-limb Split-K source replay for T=513 (4 splits: blks_per_split=4) AND uneven splits (nb=15,17,31)
    for nb, tail_len, n_splits, placement in [
        (16, 1, 4, [0, 1, 2, 3]),        # Exact R9-P1-15 counterexample: all 4 in split 0
        (16, 1, 4, [0, 4, 8, 12]),       # Spread across all 4 splits
        (15, 19, 5, [0, 3, 6, 9]),       # Uneven 3-blk splits + 19-tok tail
        (17, 1, 4, [0, 5, 10, 15]),      # Uneven split sizes (5, 5, 5, 2+1)
    ]:
        tot_t = nb * 32 + tail_len
        exp_oracle = sum(blk_q_vals[v] * 32.0 for v in base_blocks) / float(tot_t)
        bps = (nb + n_splits - 1) // n_splits
        blk_map = {b_idx: base_blocks[i] for i, b_idx in enumerate(placement)}
        parts = []
        for sid in range(n_splits):
            bs = sid * bps
            be = min(nb, bs + bps)
            num_c, nexp = [0.0] * 6, 0
            lh, ll = 0.0, 0.0
            for blk in range(bs, be):
                val = blk_map.get(blk, 0.0)
                b_o = _f32(blk_q_vals[val])
                lh, ll = _cuda_df_add(lh, ll, 32.0, 0.0)
                num_c, nexp = _cuda_df_convex_merge(num_c, nexp, 1.0, b_o, 32.0, 0.0)
            if sid == n_splits - 1 and tail_len > 0:
                lt = float(tail_len)
                lh, ll = _cuda_df_add(lh, ll, lt, 0.0)
                num_c, nexp = _cuda_df_convex_merge(num_c, nexp, 1.0, 0.0, lt, 0.0)
            parts.append((lh, ll, num_c, nexp))
        lt_hi, lt_lo = 0.0, 0.0
        acc_c, ae = [0.0] * 6, 0
        for plh, pll, pnum, pne in parts:
            if plh > 0.0:
                lt_hi, lt_lo = _cuda_df_add(lt_hi, lt_lo, plh, pll)
                acc_c, ae = _cuda_df_add_weighted(acc_c, ae, pnum, pne, 1.0)
        got_sk = _f32(math.ldexp(_cuda_df_div_to_f32(acc_c[0], acc_c[1], lt_hi, lt_lo), ae))
        assert abs(got_sk - exp_oracle) < 1e-6, (
            f"CUDA 6-limb Split-K replay failed nb={nb} tail={tail_len} splits={n_splits} placement={placement}: "
            f"got={got_sk}, expected={exp_oracle}"
        )


def test_r9_p1_15_extreme_exponents_2p50_2p100_2p120_and_multiscale():
    """Round 10 convergence: survive [2^50, 1, 0, -2^50], [2^100, 1, 0, -2^100], [2^120, 1, 0, -2^120],
    and multi-scale [2^100, 2^50, 1, -2^100, -2^50] across Portable, DomAccel, and CUDA 6-limb Shewchuk!"""
    q_one = _quantized_const_v_block_output(1.0, 32)
    dom_accel = _load_dom_accel_module("dom_accel_r10_extreme")

    for k_exp in (50, 100, 120):
        big = 2.0 ** k_exp
        q_big = _quantized_const_v_block_output(big, 32)
        q_neg = _quantized_const_v_block_output(-big, 32)
        assert q_big == -q_neg
        oracle_128 = (q_one * 32.0) / 128.0

        # Portable dense + physical KV proxy across representative & all-critical orderings
        q129 = torch.zeros(1, 1, 129, 32, dtype=torch.float32)
        k129 = torch.zeros(1, 1, 129, 32, dtype=torch.float32)
        for perm in (
            (big, 1.0, 0.0, -big),
            (big, 0.0, 1.0, -big),
            (1.0, big, 0.0, -big),
            (-big, 1.0, big, 0.0),
        ):
            v129 = torch.zeros(1, 1, 129, 32, dtype=torch.float32)
            for bi, val in enumerate(perm):
                v129[:, :, bi * 32 : (bi + 1) * 32] = val
            od = float(bo.portable_blk32_e5m3_q2p2_sdpa(q129, k129, v129, is_causal=True)[0, 0, 127, 0].item())
            assert abs(od - oracle_128) < 1e-6, f"Portable dense failed 2^{k_exp} perm={perm}: got={od}, oracle={oracle_128}"
            if perm == (big, 1.0, 0.0, -big):
                lay = AllINT4KVLayer()
                kp, vp = lay.update(k129, v129)
                op = float(bo.portable_blk32_e5m3_q2p2_sdpa(q129, kp, vp, is_causal=True)[0, 0, 127, 0].item())
                assert abs(op - oracle_128) < 1e-6, f"Portable proxy failed 2^{k_exp}: got={op}, oracle={oracle_128}"

            # CUDA 6-limb Shewchuk replay
            num_c, nexp = [0.0] * 6, 0
            lh, ll = 0.0, 0.0
            for val in perm:
                b_o = _f32(q_big if val == big else (q_neg if val == -big else (q_one if val == 1.0 else 0.0)))
                lh, ll = _cuda_df_add(lh, ll, 32.0, 0.0)
                num_c, nexp = _cuda_df_convex_merge(num_c, nexp, 1.0, b_o, 32.0, 0.0)
            got_cuda = _f32(math.ldexp(_cuda_df_div_to_f32(num_c[0], num_c[1], lh, ll), nexp))
            assert abs(got_cuda - oracle_128) < 1e-6, f"CUDA 6-limb failed 2^{k_exp} perm={perm}: got={got_cuda}"

            # DomAccel 6-limb Shewchuk replay
            p_limbs = [torch.zeros((1, 1), dtype=torch.float32) for _ in range(6)]
            p_ne = torch.zeros((1, 1), dtype=torch.int32)
            p_l1 = torch.zeros((1, 1), dtype=torch.float32)
            p_lh = torch.zeros((1, 1), dtype=torch.float32)
            p_ll = torch.zeros((1, 1), dtype=torch.float32)
            for val in perm:
                b_v = q_big if val == big else (q_neg if val == -big else (q_one if val == 1.0 else 0.0))
                p_lh, p_ll = dom_accel._dom_accel_df_add_f32(p_lh, p_ll, torch.full((1, 1), 32.0), torch.zeros((1, 1)))
                p_limbs, p_ne, p_l1, _ = dom_accel._dom_accel_df_online_num_merge(
                    p_limbs, p_ne, p_l1, torch.ones((1, 1)), torch.full((1, 1), b_v),
                    torch.full((1, 1), 32.0), torch.zeros((1, 1)),
                )
            got_p8 = float(torch.ldexp(dom_accel._dom_accel_df_div_to_f32(p_limbs[0], p_limbs[1], p_lh, p_ll), p_ne).item())
            assert abs(got_p8 - oracle_128) < 1e-6, f"DomAccel 6-limb failed 2^{k_exp} perm={perm}: got={got_p8}"

    # Multi-scale 3-tier cancellation [2^100, 2^50, 1, -2^100, -2^50] (defeats any 2-limb DF or FP64!)
    seq_multi = [2.0**100, 2.0**50, 1.0, -(2.0**100), -(2.0**50)]
    q_m = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    k_m = torch.zeros(1, 1, 160, 32, dtype=torch.float32)
    v_m = torch.zeros(1, 1, 160, 32, dtype=torch.float32)
    for bi, val in enumerate(seq_multi):
        v_m[:, :, bi * 32 : (bi + 1) * 32] = val
    oracle_m = (q_one * 32.0) / 160.0
    got_m = float(bo.portable_blk32_e5m3_q2p2_sdpa(q_m, k_m, v_m)[0, 0, 0, 0].item())
    assert abs(got_m - oracle_m) < 1e-6, f"Multi-scale 3-tier portable failed: got={got_m}, oracle={oracle_m}"

    # CUDA 6-limb Shewchuk replay on multi-scale 3-tier with non-power-of-2 block weights l=19!
    num_c, nexp = [0.0] * 6, 0
    lh, ll = 0.0, 0.0
    for val in seq_multi:
        b_o = _f32(_quantized_const_v_block_output(val, 19))
        lh, ll = _cuda_df_add(lh, ll, 19.0, 0.0)
        num_c, nexp = _cuda_df_convex_merge(num_c, nexp, 1.0, b_o, 19.0, 0.0)
    got_mc = _f32(math.ldexp(_cuda_df_div_to_f32(num_c[0], num_c[1], lh, ll), nexp))
    oracle_mc = _quantized_const_v_block_output(1.0, 19) / 5.0
    assert abs(got_mc - oracle_mc) < 1e-6, f"CUDA 6-limb multi-scale l=19 failed: got={got_mc}, oracle={oracle_mc}"


# =============================================================================
# R9-P1-16: Near-FLT_MAX block reconstruction (T=1, 19, 32, 33, 64, 513) -> finite!
# =============================================================================
def test_r9_p1_16_flt_max_block_reconstruction_no_inf_no_nan():
    flt_max = torch.finfo(torch.float32).max
    for T in (1, 19, 32, 33, 64, 513):
        for sgn in (1.0, -1.0):
            q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
            k = torch.zeros(1, 1, T, 32, dtype=torch.float32)
            v = torch.full((1, 1, T, 32), sgn * flt_max, dtype=torch.float32)
            layer = AllINT4KVLayer()
            kp, vp = layer.update(k, v)
            od = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v)
            op = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp)
            assert torch.isfinite(od).all() and torch.isfinite(op).all(), f"Non-finite at T={T}, sgn={sgn}"
            assert torch.equal(od, op), f"Dense != proxy at T={T}, sgn={sgn}"
            rel = abs(float(od[0, 0, 0, 0].item()) - sgn * flt_max) / flt_max
            assert rel < 1e-3, f"Unexpected relative error {rel} at T={T}, sgn={sgn}"

    # Symmetric +-FLT_MAX cancellation across blocks AND within a tail block -> exact 0.0 (never NaN!)
    q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    k64 = torch.zeros(1, 1, 64, 32, dtype=torch.float32)
    v64 = torch.full((1, 1, 64, 32), flt_max, dtype=torch.float32)
    v64[:, :, 32:] = -flt_max
    l64 = AllINT4KVLayer()
    kp64, vp64 = l64.update(k64, v64)
    o64_d = bo.portable_blk32_e5m3_q2p2_sdpa(q, k64, v64)
    o64_p = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp64, vp64)
    assert torch.isfinite(o64_d).all() and float(o64_d.abs().max().item()) == 0.0
    assert torch.isfinite(o64_p).all() and float(o64_p.abs().max().item()) == 0.0

    # CUDA 6-limb Shewchuk merge replay on 64 blocks of +FLT_MAX -> finite +FLT_MAX (never Inf!)
    num_c, nexp = [0.0] * 6, 0
    lh, ll = 0.0, 0.0
    for _ in range(64):
        lh, ll = _cuda_df_add(lh, ll, 32.0, 0.0)
        num_c, nexp = _cuda_df_convex_merge(num_c, nexp, 1.0, flt_max, 32.0, 0.0)
    q_fin = _cuda_df_div_to_f32(num_c[0], num_c[1], lh, ll)
    res_cuda = _f32(math.ldexp(q_fin, nexp))
    if math.isfinite(q_fin) and math.isinf(res_cuda):
        res_cuda = math.copysign(flt_max, res_cuda)
    assert math.isfinite(res_cuda) and abs(res_cuda - flt_max) / flt_max < 1e-6

    # Subnormal V = +-2^-140 and +-2^-149 across tail & full blocks -> finite, zero NaN/Inf, dense==proxy!
    for sub_val in (2.0**-140, -(2.0**-140), 2.0**-149, -(2.0**-149)):
        for T in (1, 19, 32, 33):
            q_s = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
            k_s = torch.zeros(1, 1, T, 32, dtype=torch.float32)
            v_s = torch.full((1, 1, T, 32), sub_val, dtype=torch.float32)
            ls = AllINT4KVLayer()
            kps, vps = ls.update(k_s, v_s)
            od_s = bo.portable_blk32_e5m3_q2p2_sdpa(q_s, k_s, v_s)
            op_s = bo.portable_blk32_e5m3_q2p2_sdpa(q_s, kps, vps)
            assert torch.isfinite(od_s).all() and torch.isfinite(op_s).all()
            assert torch.equal(od_s, op_s)

    # Subnormal p_blk * vzeff (2^-140) inside _pure_int_pv_chunk preserves subnormal magnitude cleanly!
    p_sub = torch.zeros((1, 1, 32), dtype=torch.float32)
    p_sub[0, 0, 0] = 2.0 ** -140
    vt_zero = torch.zeros((1, 32, 32), dtype=torch.int8)
    vs_zero = torch.zeros((1, 1, 32), dtype=torch.float32)
    vz_one = torch.ones((1, 1, 32), dtype=torch.float32)
    pv_sub = bo._pure_int_pv_chunk(p_sub, vt_zero, vs_zero, vz_one)
    assert torch.isfinite(pv_sub).all()
    assert abs(float(pv_sub[0, 0, 0].item()) - (2.0 ** -140)) <= (2.0 ** -142)

    # Static check: CUDA & DomAccel implement guard_shift + finite FLT_MAX clamp + full [-128, 149] range
    dec_cu = (REPO_ROOT / "hardware" / "kernels" / "cuda_flash_decode_u8_kv.cu").read_text(encoding="utf-8")
    pre_cu = (REPO_ROOT / "hardware" / "kernels" / "cuda_flash_prefill_u8_kv.cu").read_text(encoding="utf-8")
    dom_accel_src = (REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py").read_text(encoding="utf-8")
    assert "reconstruct_pv_blk_f32(" in dec_cu and "if (e > 149) e = 149;" in dec_cu
    assert "reconstruct_pv_blk_p(" in pre_cu and "if (e > 149) e = 149;" in pre_cu
    assert "g_shift = tl.where((-pvs_exp >= 100) | (-pz_exp >= 100), 16, 0)" in dom_accel_src
    assert "_ldexp_i32_t(" in dom_accel_src


# =============================================================================
# R9-P1-17: Extreme finite scale (+-1e38, +-FLT_MAX) never drops valid tokens
# =============================================================================
def test_r9_p1_17_extreme_finite_scale_overflow_guard():
    flt_max = torch.finfo(torch.float32).max
    q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    k = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    v = torch.ones(1, 1, 1, 32, dtype=torch.float32)
    q[..., 0] = 4.0
    k[..., 0] = 4.0

    layer = AllINT4KVLayer()
    kp, vp = layer.update(k, v)
    ref = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, scale=1.0)[0, 0, 0, 0].item())
    assert abs(ref - 0.999755859375) < 1e-6

    for sc in (1e38, -1e38, flt_max, -flt_max, 1e30, -1e30, 2.0**-149, -(2.0**-149), 0.0):
        od = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, scale=sc)[0, 0, 0, 0].item())
        op = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp, scale=sc)[0, 0, 0, 0].item())
        assert od == ref and op == ref, f"scale={sc}: got dense={od}, proxy={op}, expected={ref}"

    # Multi-block selection with scale=+1e38 vs -1e38
    q2 = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    q2[..., 0] = 1.0
    k2 = torch.zeros(1, 1, 64, 32, dtype=torch.float32)
    k2[:, :, 0:32, 0] = 2.0
    k2[:, :, 32:64, 0] = 4.0
    v2 = torch.zeros(1, 1, 64, 32, dtype=torch.float32)
    v2[:, :, 0:32, :] = 3.0
    v2[:, :, 32:64, :] = 7.0
    o_pos = float(bo.portable_blk32_e5m3_q2p2_sdpa(q2, k2, v2, scale=1e38)[0, 0, 0, 0].item())
    o_neg = float(bo.portable_blk32_e5m3_q2p2_sdpa(q2, k2, v2, scale=-1e38)[0, 0, 0, 0].item())
    assert abs(o_pos - 7.0) < 1e-2, f"scale=+1e38 should select block 1 (V=7), got {o_pos}"
    assert abs(o_neg - 3.0) < 1e-2, f"scale=-1e38 should select block 0 (V=3), got {o_neg}"

    # Additive floating-point attn_mask + extreme scale=1e38 preserves finite bias when raw_dot ties
    q3 = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    k3 = torch.zeros(1, 1, 2, 32, dtype=torch.float32)
    v3 = torch.zeros(1, 1, 2, 32, dtype=torch.float32)
    v3[:, :, 0, :] = 2.0
    v3[:, :, 1, :] = 6.0
    m_add = torch.tensor([[[[0.0, -100.0]]]], dtype=torch.float32)
    o_add = float(bo.portable_blk32_e5m3_q2p2_sdpa(q3, k3, v3, attn_mask=m_add, scale=1e38)[0, 0, 0, 0].item())
    assert abs(o_add - 2.0) < 1e-2

    # DomAccel & CUDA scale-shift checks + no -1e30 sentinel in DomAccel
    dom_accel = _load_dom_accel_module()
    eff_s, s_sh = dom_accel._dom_accel_compute_scale_shift(1e38)
    assert s_sh > 0 and 0.5 <= abs(eff_s) < 1.0
    assert float(dom_accel._dom_accel_apply_scale_shift_exp(torch.tensor([0.0, -1.0]), s_sh)[0].item()) == 1.0
    assert float(dom_accel._dom_accel_apply_scale_shift_exp(torch.tensor([0.0, -1.0]), s_sh)[1].item()) == 0.0

    dom_accel_src = (REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py").read_text(encoding="utf-8")
    assert "-1e30" not in dom_accel_src
    dec_cu = (REPO_ROOT / "hardware" / "kernels" / "cuda_flash_decode_u8_kv.cu").read_text(encoding="utf-8")
    pre_cu = (REPO_ROOT / "hardware" / "kernels" / "cuda_flash_prefill_u8_kv.cu").read_text(encoding="utf-8")
    assert "compute_scale_shift_f32(" in dec_cu
    assert "compute_scale_shift_p(" in pre_cu


# =============================================================================
# R9-P1-18: Exact IEEE-754 FP32 division vs reciprocal multiply in Q/K quant
# =============================================================================
def test_r9_p1_18_exact_fp32_division_vs_reciprocal_multiply():
    # Exact Codex Round 9 counterexample: D=32, rd=16, q=[0.66015625, 12, 0, ...]
    q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    q[0, 0, 0, 0] = 0.66015625
    q[0, 0, 0, 1] = 12.0
    k = torch.zeros(1, 1, 2, 32, dtype=torch.float32)
    k[0, 0, 0, 0] = 1.0
    v = torch.zeros(1, 1, 2, 32, dtype=torch.float32)
    v[0, 0, 0, :] = 1.0

    sub = bo._subspace_2slice_quant_pack(q.reshape(1, 1, 32), [(0, 16), (16, 32)])
    q0, q1, qs = sub[0]
    assert float(qs.item()) == 1.625
    val_2slice = float(q0[0, 0, 0].item()) + float(q1[0, 0, 0].item()) / 16.0
    assert val_2slice == 0.375, f"Expected exact division 2-slice 0.375, got {val_2slice}"

    out = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, rope_dims=16, scale=8.0)[0, 0, 0, 0].item())
    assert abs(out - 0.99261475) < 5e-4, f"Expected exact-div output ~0.9926 (not reciprocal ~0.9968), got {out}"

    # Mirror negative midpoint check
    q_neg = -q
    sub_n = bo._subspace_2slice_quant_pack(q_neg.reshape(1, 1, 32), [(0, 16), (16, 32)])
    qn0, qn1, qns = sub_n[0]
    assert float(qns.item()) == 1.625
    assert float(qn0[0, 0, 0].item()) + float(qn1[0, 0, 0].item()) / 16.0 == -0.375

    # Static audit: ZERO reciprocal multiplies (1.0f / or 1.0 /) in CUDA & DomAccel kernels; CUDA uses __fdiv_rn!
    for fn in ("cuda_flash_decode_u8_kv.cu", "cuda_flash_prefill_u8_kv.cu"):
        cu = (REPO_ROOT / "hardware" / "kernels" / fn).read_text(encoding="utf-8")
        cu_code = "\n".join(line.split("//", 1)[0] for line in cu.splitlines())
        assert "1.0f /" not in cu_code, f"{fn} still contains reciprocal multiply `1.0f /`!"
        assert "__fdiv_rn(" in cu_code, f"{fn} missing exact IEEE-754 __fdiv_rn!"

    dom_accel_src = (REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py").read_text(encoding="utf-8")
    dom_accel_code = "\n".join(line.split("#", 1)[0] for line in dom_accel_src.splitlines())
    assert "1.0 / sx" not in dom_accel_code, "dom_accel_triton_ops.py still contains `1.0 / sx` reciprocal multiply!"


# =============================================================================
# R9-P1-19: Zero global mutable scratch aliasing across interleaved DomAccel calls
# =============================================================================
def test_r9_p1_19_dom_accel_no_global_scratch_aliasing_interleaved():
    dom_accel = _load_dom_accel_module("dom_accel_r9_p1_19")
    assert not hasattr(dom_accel, "_DomAccel_BUF_CACHE"), "_DomAccel_BUF_CACHE must be removed!"

    # Two calls to _get_buf with identical (device, key, shape, dtype) MUST return disjoint storage!
    t1 = dom_accel._get_buf(torch.device("cpu"), "att_sc", (1, 2, 1, 64), torch.float32)
    t2 = dom_accel._get_buf(torch.device("cpu"), "att_sc", (1, 2, 1, 64), torch.float32)
    t1.fill_(1.25)
    t2.fill_(-9.5)
    assert t1.data_ptr() != t2.data_ptr()
    assert float(t1[0, 0, 0, 0].item()) == 1.25

    # Interleaved decode execution test: run decode call B completely between call A's
    # _dom_accel_prep_qr_k and _dom_accel_qkt_sealed_k, verifying call A produces 0.0 diff vs serial!
    torch.manual_seed(919)
    D, rd, T = 32, 16, 35
    qA = torch.randn(1, 2, 1, D)
    kA = torch.randn(1, 1, T, D)
    vA = torch.randn(1, 1, T, D)
    qB = torch.randn(1, 2, 1, D) * 5.0
    kB = torch.randn(1, 1, T, D) * 5.0
    vB = torch.randn(1, 1, T, D) * 5.0
    layerA = AllINT4KVLayer(rope_dims=rd)
    layerA.update(kA, vA)
    layerB = AllINT4KVLayer(rope_dims=rd)
    layerB.update(kB, vB)

    class _FakeKernel:
        def __init__(self, impl):
            self.impl = impl

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                return self.impl(grid, *args, **kwargs)
            return _launch

    def _run_with_fakes(interleave: bool):
        state = {"in_A": False, "did_B": False, "seen_ptrs": []}

        def prep_qr(_grid, Qf, qr0, qr1, sqr, D, RD, BLOCK_D):
            qr0.copy_(Qf.reshape(-1, D).clamp(-7, 7).round().to(torch.int8))
            qr1.zero_()
            sqr.fill_(1.0)
            state["seen_ptrs"].append(qr0.data_ptr())
            if interleave and state["in_A"] and not state["did_B"]:
                state["did_B"] = True
                state["in_A"] = False
                # Interleave full decode call B right between A's prep_qr and qkt_sealed!
                dom_accel._triton_dom_accel_u8_kv_decode_sdpa_impl(qB, layerB, 1.0 / math.sqrt(D))
                state["in_A"] = True

        def prep_qb(_grid, Qf, qb0, qb1, sqb, D, RD, D_BULK, BLOCK_D):
            qb0.copy_(Qf.reshape(-1, D).clamp(-7, 7).round().to(torch.int8))
            qb1.zero_()
            sqb.fill_(1.0)

        def qkt_sealed(_grid, qb0, qb1, sqb, qr0, qr1, sqr, kb_q0, kb_s, kb_min, kr_q0, kr_q1, kr_s, sc, Hq, Hk, Tq, nb, tk_tot, past, causal, scale, D, RD, D_BULK, BLOCK_D):
            # Score directly depends on qr0 & qb0 — any aliasing overwrite from B immediately corrupts sc!
            q_val = (qr0.float().sum(dim=-1) + qb0.float().sum(dim=-1)) * scale
            sc[:, :, 0, : nb * 32] = q_val.view(sc.shape[0], sc.shape[1], 1)

        def tail_qkt(_grid, Qf, kr_f, sc, Hq, Hk, t_raw_qkt, raw_k_start, tk_tot, scale, D, RD, BLOCK_D):
            sc[:, :, 0, raw_k_start : raw_k_start + t_raw_qkt] = Qf.sum(dim=-1) * scale

        def prep_p(_grid, p_flat, v_s, v_min, qp0, qp1, sp, pvs_exp, vb_sc, pz_exp, Hq, Hk, Tq, nb, tk_tot):
            qp0.fill_(1)
            qp1.zero_()
            sp.fill_(1.0)
            pvs_exp.zero_()
            vb_sc.copy_(p_flat[:, : nb * 32].view(p_flat.shape[0], nb, 32).sum(dim=-1))
            pz_exp.zero_()

        def pv_sealed(_grid, qp0, qp1, sp, pvs_exp, vb_sc, pz_exp, v_q0, part_o, Hq, Hk, Tq, nb, D, BLOCK_D):
            part_o.copy_(vb_sc.unsqueeze(-1).expand_as(part_o))

        def tail_pv(_grid, p_flat, vr_f, tail_o, Hq, Hk, t_raw, nb_tok, tk_tot, D, BLOCK_D):
            w = p_flat[:, nb_tok : nb_tok + t_raw]  # [qbh, t_raw]
            v_rep = vr_f.repeat_interleave(Hq // Hk, dim=1).reshape(w.shape[0], t_raw, D)
            tail_o.copy_((w.unsqueeze(-1) * v_rep).sum(dim=1))

        orig = (
            dom_accel._dom_accel_prep_qr_k,
            dom_accel._dom_accel_prep_qb_k,
            dom_accel._dom_accel_qkt_sealed_k,
            dom_accel._dom_accel_tail_qkt_k,
            dom_accel._dom_accel_prep_p_blk_k,
            dom_accel._dom_accel_pv_sealed_k,
            dom_accel._dom_accel_tail_pv_k,
        )
        try:
            dom_accel._dom_accel_prep_qr_k = _FakeKernel(prep_qr)
            dom_accel._dom_accel_prep_qb_k = _FakeKernel(prep_qb)
            dom_accel._dom_accel_qkt_sealed_k = _FakeKernel(qkt_sealed)
            dom_accel._dom_accel_tail_qkt_k = _FakeKernel(tail_qkt)
            dom_accel._dom_accel_prep_p_blk_k = _FakeKernel(prep_p)
            dom_accel._dom_accel_pv_sealed_k = _FakeKernel(pv_sealed)
            dom_accel._dom_accel_tail_pv_k = _FakeKernel(tail_pv)
            state["in_A"] = True
            out = dom_accel._triton_dom_accel_u8_kv_decode_sdpa_impl(qA, layerA, 1.0 / math.sqrt(D))
            return out, state["seen_ptrs"]
        finally:
            (
                dom_accel._dom_accel_prep_qr_k,
                dom_accel._dom_accel_prep_qb_k,
                dom_accel._dom_accel_qkt_sealed_k,
                dom_accel._dom_accel_tail_qkt_k,
                dom_accel._dom_accel_prep_p_blk_k,
                dom_accel._dom_accel_pv_sealed_k,
                dom_accel._dom_accel_tail_pv_k,
            ) = orig

    out_serial, _ = _run_with_fakes(interleave=False)
    out_interleaved, ptrs = _run_with_fakes(interleave=True)
    assert len(ptrs) == 2 and ptrs[0] != ptrs[1], f"qr0 buffers aliased across calls: {ptrs}"
    assert float((out_serial - out_interleaved).abs().max().item()) == 0.0


# =============================================================================
# H-Pending: DomAccel non-power-of-2 head_dim D=96 padded via BLOCK_D = next_pow2(D)
# =============================================================================
def test_h_pending_dom_accel_d96_non_pow2_support():
    dom_accel = _load_dom_accel_module("dom_accel_r9_d96")
    assert dom_accel._next_pow2(32) == 32
    assert dom_accel._next_pow2(64) == 64
    assert dom_accel._next_pow2(96) == 128
    assert dom_accel._next_pow2(128) == 128

    # Static check: NO Triton attention kernel uses non-power-of-2 tl.arange(0, D)
    dom_accel_src = (REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py").read_text(encoding="utf-8")
    assert "tl.arange(0, D)" not in dom_accel_src, "dom_accel_triton_ops.py still has non-pow2 tl.arange(0, D)!"
    assert "tl.arange(0, BLOCK_D)" in dom_accel_src
    assert 'tl.where(md, vv, float("inf"))' in dom_accel_src
    assert 'tl.where(md, vv, float("-inf"))' in dom_accel_src

    # Verify launcher passes BLOCK_D=128 for D=96 to EVERY attention kernel
    D, rd, T = 96, 16, 35
    q = torch.randn(1, 2, 1, D)
    k = torch.randn(1, 1, T, D)
    v = torch.randn(1, 1, T, D)
    layer = AllINT4KVLayer(rope_dims=rd)
    kp, vp = layer.update(k, v)

    # Portable dense vs physical KV proxy exact parity for D=96
    o_d = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, rope_dims=rd)
    o_p = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp, rope_dims=rd)
    assert float((o_d - o_p).abs().max().item()) == 0.0

    recorded_block_d = {}

    def _make_recorder(name):
        class _Rec:
            def __getitem__(self, _grid):
                def _call(*args, **kwargs):
                    recorded_block_d[name] = kwargs.get("BLOCK_D")
                    if name == "qkt_sealed":
                        args[12].zero_()
                    elif name == "pv_sealed":
                        args[7].zero_()
                return _call
        return _Rec()

    orig = (
        dom_accel._dom_accel_prep_qr_k,
        dom_accel._dom_accel_prep_qb_k,
        dom_accel._dom_accel_qkt_sealed_k,
        dom_accel._dom_accel_tail_qkt_k,
        dom_accel._dom_accel_prep_p_blk_k,
        dom_accel._dom_accel_pv_sealed_k,
        dom_accel._dom_accel_tail_pv_k,
    )
    try:
        dom_accel._dom_accel_prep_qr_k = _make_recorder("prep_qr")
        dom_accel._dom_accel_prep_qb_k = _make_recorder("prep_qb")
        dom_accel._dom_accel_qkt_sealed_k = _make_recorder("qkt_sealed")
        dom_accel._dom_accel_tail_qkt_k = _make_recorder("tail_qkt")
        dom_accel._dom_accel_prep_p_blk_k = _make_recorder("prep_p")
        dom_accel._dom_accel_pv_sealed_k = _make_recorder("pv_sealed")
        dom_accel._dom_accel_tail_pv_k = _make_recorder("tail_pv")
        out_p8 = dom_accel._triton_dom_accel_u8_kv_decode_sdpa_impl(q, layer, 1.0 / math.sqrt(D))
        assert out_p8.shape == (1, 2, 1, 96)
    finally:
        (
            dom_accel._dom_accel_prep_qr_k,
            dom_accel._dom_accel_prep_qb_k,
            dom_accel._dom_accel_qkt_sealed_k,
            dom_accel._dom_accel_tail_qkt_k,
            dom_accel._dom_accel_prep_p_blk_k,
            dom_accel._dom_accel_pv_sealed_k,
            dom_accel._dom_accel_tail_pv_k,
        ) = orig

    for kn in ("prep_qr", "prep_qb", "qkt_sealed", "tail_qkt", "pv_sealed", "tail_pv"):
        assert recorded_block_d.get(kn) == 128, f"Kernel {kn} got BLOCK_D={recorded_block_d.get(kn)}, expected 128"
