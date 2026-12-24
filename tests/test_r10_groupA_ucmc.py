#!/usr/bin/env python3
"""
Codex Round 10 Group A Regression Gate Suite (P1-01, P1-02, P1-03, P1-04, P1-07, P1-08).
Tests EVERY exact Codex R10 counterexample plus boundary invariants.
"""
import copy
import inspect
import math
import pathlib
import sys
import tempfile
import types
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "hardware" / "kernels") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "hardware" / "kernels"))

from allint4.ucmc import auto_kv_budget as kv
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.ucmc import ucmc_converter as co
import fused_triton_w4a16_w8a16 as ft


# =============================================================================
# P1-01: Auto-KV missing vs explicit zero + derived ledger field cross-validation
# =============================================================================
def test_r10_p1_01_missing_vs_zero_and_derived_ledger_consistency():
    ledger = kv.compute_deterministic_kv_budget(
        80, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB, max_running_reqs=192
    )
    base = kv.check_requested_kv_tokens(ledger, 10_250_000, num_requests=1)
    assert base["verdict"] == "OOM_RISK"
    assert abs(base["projected_peak_gib"] - 77.612) < 0.01

    # Exact Codex R10 counterexample: pop cuda_xpu_graphs & frag_and_128k_reserve from BOTH
    # memory_ledger_bytes and memory_ledger_gib while updating fixed_non_kv_bytes / fixed_non_kv_total
    # and leaving remaining derived fields untouched -> MUST raise ValueError (never flip to SAFE!).
    tampered = copy.deepcopy(ledger)
    dropped = (
        tampered["memory_ledger_bytes"].pop("cuda_xpu_graphs_bytes")
        + tampered["memory_ledger_bytes"].pop("frag_and_128k_reserve_bytes")
    )
    tampered["memory_ledger_bytes"]["fixed_non_kv_bytes"] -= dropped
    tampered["memory_ledger_gib"].pop("cuda_xpu_graphs")
    tampered["memory_ledger_gib"].pop("frag_and_128k_reserve")
    tampered["memory_ledger_gib"]["fixed_non_kv_total"] = round(
        tampered["memory_ledger_bytes"]["fixed_non_kv_bytes"] / kv.GIB, 3
    )
    with pytest.raises(ValueError, match="missing mandatory"):
        kv.check_requested_kv_tokens(tampered, 10_250_000, num_requests=1)

    # Even if zeroed explicitly instead of popped, stale derived fields (projected_peak_bytes /
    # projected_peak_total / headroom_to_physical_hbm) MUST still be rejected!
    tampered_zero = copy.deepcopy(ledger)
    tampered_zero["memory_ledger_bytes"]["cuda_xpu_graphs_bytes"] = 0.0
    tampered_zero["memory_ledger_bytes"]["frag_and_128k_reserve_bytes"] = 0.0
    tampered_zero["memory_ledger_bytes"]["fixed_non_kv_bytes"] -= dropped
    tampered_zero["memory_ledger_gib"]["cuda_xpu_graphs"] = 0.0
    tampered_zero["memory_ledger_gib"]["frag_and_128k_reserve"] = 0.0
    tampered_zero["memory_ledger_gib"]["fixed_non_kv_total"] = round(
        tampered_zero["memory_ledger_bytes"]["fixed_non_kv_bytes"] / kv.GIB, 3
    )
    with pytest.raises(ValueError, match="projected_peak_bytes"):
        kv.check_requested_kv_tokens(tampered_zero, 10_250_000, num_requests=1)

    # Genuine explicit-zero graph/frag ledger produced by compute_deterministic_kv_budget() stays valid!
    zero_gf = kv.compute_deterministic_kv_budget(
        80, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB,
        max_running_reqs=192, cuda_graph_gib=0.0, frag_reserve_gib=0.0,
    )
    res_zero_gf = kv.check_requested_kv_tokens(zero_gf, 10_250_000, num_requests=1)
    assert res_zero_gf["verdict"] == "SAFE"

    # Real legacy ledgers from 649dfac (partial memory_ledger_bytes, no static_cap_bytes/weights_bytes)
    # and d39ddf9 (GiB-only, no memory_ledger_bytes) across ALL 3 FLAGSHIP_KV_SPECS presets (6 real legacy ledgers)!
    for preset in ("mla_moe_600b", "hybrid_gdn_328b", "hybrid_gdn_360b"):
        full = kv.compute_deterministic_kv_budget(80, 1, kv.FLAGSHIP_KV_SPECS[preset], 20 * kv.GIB)
        # 649dfac shape
        leg_649 = copy.deepcopy(full)
        leg_649["memory_ledger_bytes"] = {
            k: full["memory_ledger_bytes"][k]
            for k in (
                "hbm_bytes",
                "safety_ceiling_bytes",
                "fixed_non_kv_bytes",
                "mamba_bytes",
                "swa_bytes",
                "raw_page_table_bytes",
                "kv_bytes_per_token_per_rank",
                "kv_pool_bytes",
                "projected_peak_bytes",
            )
        }
        r649 = kv.check_requested_kv_tokens(leg_649, 1024, num_requests=1)
        assert r649["verdict"] in ("SAFE", "OOM_RISK", "UNVERIFIED_LEGACY_LEDGER")
        # d39ddf9 shape
        leg_d39 = {k: copy.deepcopy(v) for k, v in full.items() if k != "memory_ledger_bytes"}
        rd39 = kv.check_requested_kv_tokens(leg_d39, 1024, num_requests=1)
        assert rd39["verdict"] in ("SAFE", "OOM_RISK", "UNVERIFIED_LEGACY_LEDGER")

        # Stripping cuda_xpu_graphs / frag_and_128k_reserve from a full legacy ledger MUST reject!
        leg_d39_bad = copy.deepcopy(leg_d39)
        leg_d39_bad["memory_ledger_gib"].pop("cuda_xpu_graphs")
        with pytest.raises(ValueError, match="cuda_xpu_graphs"):
            kv.check_requested_kv_tokens(leg_d39_bad, 1024, num_requests=1)


# =============================================================================
# P1-02: Fused Triton W4A16 GEMV/GEMM split-half parity + pre-bias cancellation guard
# =============================================================================
def test_r10_p1_02_gemv_gemm_split_half_and_pre_bias_cancellation():
    # 1. Verify actual Triton GEMV kernel source sums even & odd halves separately (matching GEMM!)
    if ft.HAS_TRITON:
        src = inspect.getsource(ft._w4a16_fused_gemv_kernel.fn)
    else:
        src = pathlib.Path(ft.__file__).read_text(encoding="utf-8")
    assert "tl.sum(q_lo * x_lo[None, :], axis=1) + tl.sum(q_hi * x_hi[None, :], axis=1)" in src
    assert "tl.sum(q_lo * x_lo[None, :] + q_hi * x_hi[None, :], axis=1)" not in src

    # 2. Exact Codex R10 counterexample: K=128, 1 col, all q nibbles +1 (0x99),
    #    scale=1, inv_awq=1, bias=4.015625, BF16 x[0:32:2]=1, x[32:64:2]=-1, x[1:64:2]=2^-26.
    qweight = torch.full((1, 64), 0x99, dtype=torch.uint8)
    scales = torch.ones((1, 1), dtype=torch.float32)
    inv_awq = torch.ones((128,), dtype=torch.float32)
    bias = torch.tensor([4.015625], dtype=torch.float32)

    row = torch.zeros((1, 128), dtype=torch.bfloat16)
    row[0, 0:32:2] = 1.0
    row[0, 32:64:2] = -1.0
    row[0, 1:64:2] = 2.0 ** -26
    x4 = row.repeat(4, 1)
    x5 = row.repeat(5, 1)

    # Expected exact value: dot = 16*(1) + 16*(-1) + 32*(2^-26) = 2^-21;
    # 4.015625 + 2^-21 > 4.015625 (BF16 tie midpoint) -> rounds strictly UP to 4.03125!
    expected_bf16 = 4.03125

    # 2a. CPU safe linear fallback (directly) must catch pre-bias cancellation and return 4.03125!
    y_cpu4 = ft.fused_w4a16_linear(x4, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq)
    y_cpu5 = ft.fused_w4a16_linear(x5, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq)
    assert float(y_cpu4[0, 0].item()) == expected_bf16
    assert float(y_cpu5[0, 0].item()) == expected_bf16
    assert torch.equal(y_cpu4[0], y_cpu5[0])

    # 2b. True source-order replay for BOTH split-half GEMV (matching fixed source) AND
    #     an adversarial pair-summing GEMV (proving the pre-bias cancellation guard catches it too!).
    for gemv_mode in ("split_half_source", "adversarial_pair_sum"):
        class _ReplayKernel:
            def __init__(self, kind: str):
                self.kind = kind

            def __getitem__(self, _grid):
                def _launch(x_tr, qw, sc_tr, b_ptr, a_ptr, y, M, N, K, *_strides, **meta):
                    q_lo = ((qw & 0x0F).to(torch.int32) - 8).float()
                    q_hi = (((qw >> 4) & 0x0F).to(torch.int32) - 8).float()
                    if self.kind == "gemv":
                        x_lo = x_tr[:, 0::2].float()
                        x_hi = x_tr[:, 1::2].float()
                        if meta["HAS_AWQ"]:
                            x_lo = x_lo * a_ptr[0::2].float().unsqueeze(0)
                            x_hi = x_hi * a_ptr[1::2].float().unsqueeze(0)
                        acc = torch.zeros((M, N), dtype=torch.float32)
                        g_bytes = meta["GSIZE"] // 2
                        for g in range((K // 2) // g_bytes):
                            sl = slice(g * g_bytes, (g + 1) * g_bytes)
                            if gemv_mode == "split_half_source":
                                partial = (
                                    (q_lo[:, sl].unsqueeze(0) * x_lo[:, sl].unsqueeze(1)).sum(dim=2)
                                    + (q_hi[:, sl].unsqueeze(0) * x_hi[:, sl].unsqueeze(1)).sum(dim=2)
                                )
                            else:
                                # Old buggy pair-sum order: 1.0 + 2^-26 loses 2^-26 in FP32!
                                partial = (
                                    q_lo[:, sl].unsqueeze(0) * x_lo[:, sl].unsqueeze(1)
                                    + q_hi[:, sl].unsqueeze(0) * x_hi[:, sl].unsqueeze(1)
                                ).sum(dim=2)
                            acc = acc + partial * sc_tr[:, g].float().unsqueeze(0)
                        if meta["HAS_BIAS"]:
                            acc = acc + b_ptr.float().unsqueeze(0)
                        y.copy_(acc.to(y.dtype))
                    else:
                        dot_dt = torch.bfloat16 if meta["USE_BF16"] else torch.float16
                        x_lo = x_tr[:, 0::2].to(dot_dt)
                        x_hi = x_tr[:, 1::2].to(dot_dt)
                        if meta["HAS_AWQ"]:
                            x_lo = x_lo * a_ptr[0::2].to(dot_dt).unsqueeze(0)
                            x_hi = x_hi * a_ptr[1::2].to(dot_dt).unsqueeze(0)
                        acc = torch.zeros((M, N), dtype=torch.float32)
                        g_bytes = meta["GSIZE"] // 2
                        for g in range((K // 2) // g_bytes):
                            sl = slice(g * g_bytes, (g + 1) * g_bytes)
                            partial = (
                                x_lo[:, sl].float() @ q_lo[:, sl].to(dot_dt).float().t()
                                + x_hi[:, sl].float() @ q_hi[:, sl].to(dot_dt).float().t()
                            )
                            acc = acc + partial * sc_tr[:, g].float().unsqueeze(0)
                        if meta["HAS_BIAS"]:
                            acc = acc + b_ptr.float().unsqueeze(0)
                        y.copy_(acc.to(y.dtype))
                return _launch

        fake_triton = types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
            patch.object(ft, "HAS_TRITON", True),
            patch.object(ft, "triton", fake_triton, create=True),
            patch.object(ft, "_w4a16_fused_gemv_kernel", _ReplayKernel("gemv"), create=True),
            patch.object(ft, "_w4a16_fused_gemm_kernel", _ReplayKernel("gemm"), create=True),
        ):
            y4 = ft.fused_w4a16_linear(x4, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq)
            y5 = ft.fused_w4a16_linear(x5, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq)
            assert float(y4[0, 0].item()) == expected_bf16, f"{gemv_mode} M=4 got {y4[0, 0].item()}"
            assert float(y5[0, 0].item()) == expected_bf16, f"{gemv_mode} M=5 got {y5[0, 0].item()}"
            assert torch.equal(y4[0], y5[0])


# =============================================================================
# P1-03: ±FLT_MAX and adjacent floats finite round-trip in W8 and W4 packing
# =============================================================================
def test_r10_p1_03_flt_max_round_trip_finite_w8_and_w4():
    flt_max = float(torch.finfo(torch.float32).max)
    # Build FLT_MAX and 4 adjacent smaller floats (both + and -)
    vals = []
    cur = torch.tensor(flt_max, dtype=torch.float32)
    z = torch.tensor(0.0, dtype=torch.float32)
    for _ in range(5):
        v = float(cur.item())
        vals.extend([v, -v])
        cur = torch.nextafter(cur, z)

    for v in vals:
        w = torch.full((1, 128), v, dtype=torch.float32)
        # 1. UCMCInt8Embedding lookup must be finite & close to v!
        emb8 = ce.UCMCInt8Embedding(w)
        out8 = emb8(torch.tensor([0]))
        assert torch.isfinite(out8).all(), f"UCMCInt8Embedding overflowed for {v}"
        assert torch.allclose(out8, w, rtol=1e-5, atol=0.0)

        # 2. convert_state_dict_to_ucmc -> dequantize_ucmc_state_dict must succeed and match!
        pkg8 = co.convert_state_dict_to_ucmc({"lm_head.weight": w})
        rec8 = co.dequantize_ucmc_state_dict(pkg8)["lm_head.weight"]
        assert torch.isfinite(rec8).all(), f"dequantize int8_s2 overflowed for {v}"
        assert torch.equal(out8, rec8)
        assert torch.equal(emb8.qweight, pkg8["packed_state_dict"]["lm_head.weight.qweight"])
        assert torch.equal(emb8.scales, pkg8["packed_state_dict"]["lm_head.weight.scales"])

        # 3. UCMCFusedInt8Linear also finite & identical!
        lin = nn.Linear(128, 1, bias=False, dtype=torch.float32)
        with torch.no_grad():
            lin.weight.copy_(w)
        flin8 = ce.UCMCFusedInt8Linear(lin)
        assert torch.isfinite(flin8.qweight.float() * flin8.scales.unsqueeze(-1)).all()
        assert torch.equal(flin8.scales, emb8.scales)

        # 4. W4 unrotated (embed_int4 & int4_fused without Hadamard) finite round-trip!
        emb4 = ce.UCMCInt4Embedding(w, group_size=64)
        out4 = emb4(torch.tensor([0]))
        assert torch.isfinite(out4).all(), f"UCMCInt4Embedding overflowed for {v}"
        pkg4 = co.convert_state_dict_to_ucmc({"fc.weight": w}, use_hadamard=False)
        rec4 = co.dequantize_ucmc_state_dict(pkg4)["fc.weight"]
        assert torch.isfinite(rec4).all(), f"dequantize int4_fused (no H) overflowed for {v}"

        # 5. W4 with Hadamard on single-spike ±FLT_MAX (finite rotated domain) also finite round-trip!
        w_spike = torch.zeros((1, 128), dtype=torch.float32)
        w_spike[0, 0] = v
        pkg4_h = co.convert_state_dict_to_ucmc({"fc.weight": w_spike}, use_hadamard=True)
        rec4_h = co.dequantize_ucmc_state_dict(pkg4_h)["fc.weight"]
        assert torch.isfinite(rec4_h).all(), f"dequantize int4_fused (with H) overflowed for {v}"


# =============================================================================
# P1-04: Conv1D passthrough parity & shared module alias / tied weight parity
# =============================================================================
def test_r10_p1_04_conv1d_and_shared_module_alias_parity():
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.pytorch_utils import Conv1D

    # Counterexample 1: Conv1D(8, 128) -> passthrough in BOTH converter (with module_types) and CleanEngine!
    torch.manual_seed(1041)
    m1 = nn.Module()
    m1.fc = Conv1D(8, 128)
    mtypes1 = co.extract_ucmc_module_types(m1)
    assert mtypes1["fc"] == "Conv1D"
    assert mtypes1["fc.weight"] == "Conv1D"
    pkg1 = co.convert_state_dict_to_ucmc(m1.state_dict(), use_hadamard=True, module_types=mtypes1)
    info1 = ce._default_convert_to_final_v2(m1, None, torch.device("cpu"), use_hadamard=True)
    assert pkg1["tensor_specs"]["fc.weight"]["format"] == "passthrough"
    assert isinstance(m1.fc, Conv1D)
    assert pkg1["packed_bytes"] == info1["packed_bytes"] == 4128
    assert pkg1["orig_bytes"] == info1["orig_bytes"] == 4128
    rec1 = co.dequantize_ucmc_state_dict(pkg1)
    x1 = torch.randn(2, 128)
    assert torch.allclose(m1.fc(x1), x1 @ rec1["fc.weight"] + rec1["fc.bias"], atol=1e-6)

    # Counterexample 2: Shared module alias `m.a = nn.Linear(128, 8, bias=False); m.b = m.a`!
    torch.manual_seed(1042)
    m2 = nn.Module()
    m2.a = nn.Linear(128, 8, bias=False)
    m2.b = m2.a
    mtypes2 = co.extract_ucmc_module_types(m2)
    assert mtypes2["a"] == "linear" and mtypes2["b"] == "linear"
    assert mtypes2["a.weight"] == "linear" and mtypes2["b.weight"] == "linear"
    pkg2 = co.convert_state_dict_to_ucmc(m2.state_dict(), use_hadamard=True, module_types=mtypes2)
    info2 = ce._default_convert_to_final_v2(m2, None, torch.device("cpu"), use_hadamard=True)

    # Both aliases MUST be converted and MUST point to the exact same converted module instance!
    assert isinstance(m2.a, ce.UCMCFusedInt4Linear)
    assert isinstance(m2.b, ce.UCMCFusedInt4Linear)
    assert m2.a is m2.b
    assert pkg2["tensor_specs"]["a.weight"]["format"] == "int4_fused"
    assert pkg2["tensor_specs"]["b.weight"]["format"] == "int4_fused"
    assert pkg2["tensor_specs"]["b.weight"]["alias_of"] == "a.weight"
    assert pkg2["orig_bytes"] == info2["orig_bytes"] == 4096
    assert pkg2["packed_bytes"] == info2["packed_bytes"] == 544

    # Forward outputs of m2.a and m2.b MUST be bit-identical and match dequantized converter weights!
    x2 = torch.randn(3, 128)
    ya = m2.a(x2)
    yb = m2.b(x2)
    assert torch.equal(ya, yb)
    rec2 = co.dequantize_ucmc_state_dict(pkg2)
    assert torch.equal(rec2["a.weight"], rec2["b.weight"])
    assert torch.allclose(ya, x2 @ rec2["a.weight"].t(), atol=1e-5)

    # Safetensors serialization of aliased package MUST succeed (no shared memory error)!
    with tempfile.TemporaryDirectory() as td:
        save_file(pkg2["packed_state_dict"], str(pathlib.Path(td) / "aliased.safetensors"))

    # Tied LlamaForCausalLM(tie_word_embeddings=True): exact byte parity between converter and CleanEngine!
    torch.manual_seed(1043)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=True,
    )
    lm = LlamaForCausalLM(cfg).eval()
    # Account for non-persistent buffers (e.g. LlamaRotaryEmbedding.inv_freq) excluded from state_dict()
    sd_lm = lm.state_dict()
    sd_ptrs = {t.untyped_storage().data_ptr() for t in sd_lm.values() if t.numel() > 0}
    non_persistent_bytes = sum(
        int(b.numel() * b.element_size())
        for b in lm.buffers()
        if b.numel() > 0 and b.untyped_storage().data_ptr() not in sd_ptrs
    )
    mtypes_lm = co.extract_ucmc_module_types(lm)
    pkg_lm = co.convert_state_dict_to_ucmc(
        sd_lm, hf_config=cfg.to_dict(), use_hadamard=True, module_types=mtypes_lm
    )
    info_lm = ce._default_convert_to_final_v2(lm, None, torch.device("cpu"), use_hadamard=True)
    assert pkg_lm["orig_bytes"] + non_persistent_bytes == info_lm["orig_bytes"]
    assert pkg_lm["packed_bytes"] + non_persistent_bytes == info_lm["packed_bytes"]
    assert lm.model.embed_tokens.qweight is lm.lm_head.qweight
    assert lm.model.embed_tokens.scales is lm.lm_head.scales


# =============================================================================
# P1-07: ColdCache cancellation-safe & bit-exact constant mean / EMA
# =============================================================================
def test_r10_p1_07_coldcache_cancellation_invariant_mean_and_exact_flt_max():
    # Counterexample 1: [2^100, 1, -2^100] vs [2^100, -2^100, 1] -> BOTH give exact 1/3 (0.33333334)!
    expected_third = float(torch.tensor(1.0 / 3.0, dtype=torch.float32).item())
    means = []
    for triple in (
        [2.0 ** 100, 1.0, -(2.0 ** 100)],
        [2.0 ** 100, -(2.0 ** 100), 1.0],
        [1.0, 2.0 ** 100, -(2.0 ** 100)],
        [-(2.0 ** 100), 1.0, 2.0 ** 100],
    ):
        cache = ce.UCMCSurpriseColdCache(1, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
        x = torch.zeros((1, 1, 39, 32), dtype=torch.float32)
        x[0, 0, 4:7, 0] = torch.tensor(triple, dtype=torch.float32)
        cache.update(x, x.clone(), 0)
        m0 = float(cache.bg_mean[0][0, 0, 0, 0].item())
        assert m0 == expected_third, f"Permutation {triple} gave {m0} != {expected_third}"
        means.append(m0)
    assert len(set(means)) == 1

    # Also test masked mean with cancellation
    x_m = torch.zeros((1, 1, 5, 4), dtype=torch.float32)
    x_m[0, 0, :, 0] = torch.tensor([2.0 ** 100, 999.0, 1.0, -(2.0 ** 100), -999.0])
    vm = torch.tensor([[True, False, True, True, False]])
    mm = ce.UCMCSurpriseColdCache._safe_mean_dim2(x_m, valid_mask=vm)
    assert float(mm[0, 0, 0, 0].item()) == expected_third

    # Counterexample 2: 10 identical ±FLT_MAX (and subnormals) must be BIT-EXACT (0 ULP error)!
    flt_max = float(torch.finfo(torch.float32).max)
    for val in (flt_max, -flt_max, 2.0 ** -149, -(2.0 ** -149), 0.0):
        xc = torch.full((1, 2, 10, 4), val, dtype=torch.float32)
        m_plain = ce.UCMCSurpriseColdCache._safe_mean_dim2(xc)
        assert torch.equal(m_plain, torch.full((1, 2, 1, 4), val, dtype=torch.float32)), f"Not bit-exact for {val}"
        # Masked constant with junk values in masked-out slots
        xc_junk = xc.clone()
        xc_junk[:, :, 1, :] = 0.0
        xc_junk[:, :, 4, :] = -val if val != 0.0 else 1.0
        mask = torch.tensor([[True, False, True, True, False, True, True, True, True, True]])
        m_masked = ce.UCMCSurpriseColdCache._safe_mean_dim2(xc_junk, valid_mask=mask)
        assert torch.equal(m_masked, torch.full((1, 2, 1, 4), val, dtype=torch.float32)), f"Masked not bit-exact for {val}"

    # Multi-eviction EMA on constant FLT_MAX stays bit-identical to FLT_MAX!
    c_max = ce.UCMCSurpriseColdCache(1, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
    x_flt = torch.full((1, 1, 46, 32), flt_max, dtype=torch.float32)
    c_max.update(x_flt, x_flt.clone(), 0)
    assert torch.equal(c_max.bg_mean[0], torch.full((1, 1, 1, 32), flt_max, dtype=torch.float32))
    x_flt2 = torch.full((1, 1, 10, 32), flt_max, dtype=torch.float32)
    c_max.update(x_flt2, x_flt2.clone(), 0)
    assert torch.equal(c_max.bg_mean[0], torch.full((1, 1, 1, 32), flt_max, dtype=torch.float32))


# =============================================================================
# P1-08: pack_kv_int4 / unpack_kv_int4 huge center + tiny residual dims
# =============================================================================
def test_r10_p1_08_pack_unpack_kv_int4_huge_center_tiny_residual():
    H = ce.make_hadamard(4, torch.device("cpu"))

    # Exact Codex R10 counterexample:
    # c = [2^120, 0, 0, 0], x = [2^120, 2^-100, 2^-100, 2^-100]
    c = torch.tensor([[[[2.0 ** 120, 0.0, 0.0, 0.0]]]], dtype=torch.float32)
    x = torch.tensor([[[[2.0 ** 120, 2.0 ** -100, 2.0 ** -100, 2.0 ** -100]]]], dtype=torch.float32)

    pk, sc = ce.pack_kv_int4(x, H, center=c)
    assert pk.flatten().tolist() == [111, 102]
    assert math.isclose(float(sc.item()), 1.69041624e-31, rel_tol=1e-6)

    # Must match packing (x - c) directly without center!
    pk_d, sc_d = ce.pack_kv_int4(x - c, H)
    assert torch.equal(pk, pk_d)
    assert torch.equal(sc, sc_d)

    # Unpacking with center=c must preserve exact dims 1..3 (~7.60687315e-31) AND dim 0 (2^120)!
    rec = ce.unpack_kv_int4(pk, sc, H, torch.float32, center=c)
    assert torch.isfinite(rec).all()
    assert float(rec[0, 0, 0, 0].item()) == 2.0 ** 120
    for d in (1, 2, 3):
        assert math.isclose(float(rec[0, 0, 0, d].item()), 7.60687315e-31, rel_tol=1e-6)

    # Opposing extreme case: D=4, x = 2^127, center = -x -> must recover x cleanly without overflow!
    x_ext = torch.full((1, 1, 1, 4), 2.0 ** 127, dtype=torch.float32)
    c_ext = -x_ext
    pk_e, sc_e = ce.pack_kv_int4(x_ext, H, center=c_ext)
    rec_e = ce.unpack_kv_int4(pk_e, sc_e, H, torch.float32, center=c_ext)
    assert torch.isfinite(rec_e).all()
    assert torch.allclose(rec_e, x_ext, rtol=1e-5)

    # No-center sanity (normal + subnormal)
    x_sub = torch.tensor([[[[2.0 ** -130, -(2.0 ** -130), 2.0 ** -130, 0.0]]]], dtype=torch.float32)
    pk_s, sc_s = ce.pack_kv_int4(x_sub, H)
    rec_s = ce.unpack_kv_int4(pk_s, sc_s, H, torch.float32)
    assert torch.isfinite(rec_s).all()
    assert float(rec_s.abs().max().item()) > 0.0
