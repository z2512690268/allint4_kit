#!/usr/bin/env python3
"""
Round 9 Group 2 Grand Audit Regression Gate Suite:
Covers ALL 9 P1 findings in Group 2:
  - R9-P1-01: Auto-KV modern & legacy ledger complete component sum consistency
  - R9-P1-02: Fused Triton W4A16 M=4/M=5 AWQ low-precision narrowing parity & per-cell bound
  - R9-P1-03: Subnormal W8 & W4+AWQ quantization never exports scale == 0 (accurate or ValueError)
  - R9-P1-04: UCMCInt8Embedding 1D scale indexing & tied-embedding 2-layer Llama end-to-end
  - R9-P1-05: Unified converter vs CleanEngine physical conversion policy (K<2 passthrough, wpe embedding)
  - R9-P1-09: ColdCache _safe_mean_dim2 & EMA exact on subnormals (2^-120..2^-149), 0, and FLT_MAX
  - R9-P1-10: pack_kv_int4 / unpack_kv_int4 opposing extreme x & center without intermediate overflow
  - R9-P1-11: ColdCache atomic multi-layer rollback on inter-layer hook exception (empty & non-empty history)
  - R9-P1-12: ColdCache truthful HF Transformers 5.x Cache capability & state properties
"""
import copy
import math
import pathlib
import sys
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
from allint4.inference.kv_cache import AllINT4DynamicCache
import fused_triton_w4a16_w8a16 as ft


# =============================================================================
# R9-P1-01: Auto-KV modern ledger complete component sum consistency
# =============================================================================
def test_r9_p1_01_auto_kv_budget_complete_component_consistency():
    ledger = kv.compute_deterministic_kv_budget(
        80, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB, max_running_reqs=192
    )
    base = kv.check_requested_kv_tokens(ledger, 10_250_000, num_requests=1)
    assert base["verdict"] == "OOM_RISK"
    assert base["projected_peak_gib"] > 76.8

    # Exact Codex R9 counterexample: subtract cuda_xpu_graphs + frag_and_128k_reserve (6.5 GiB)
    # from BOTH fixed_non_kv_bytes and fixed_non_kv_total while leaving component breakdowns intact.
    drop_bytes = 6.5 * kv.GIB
    tampered = copy.deepcopy(ledger)
    tampered["memory_ledger_bytes"]["fixed_non_kv_bytes"] -= drop_bytes
    tampered["memory_ledger_gib"]["fixed_non_kv_total"] = round(
        tampered["memory_ledger_bytes"]["fixed_non_kv_bytes"] / kv.GIB, 3
    )
    with pytest.raises(ValueError, match="fixed_non_kv_bytes"):
        kv.check_requested_kv_tokens(tampered, 10_250_000, num_requests=1)

    # Also test a modern ledger without the new *_bytes breakdown keys (only memory_ledger_gib breakdowns)
    tampered_old_modern = copy.deepcopy(tampered)
    for k in (
        "cuda_xpu_graphs_bytes",
        "frag_and_128k_reserve_bytes",
        "prefill_chunk_workspace_bytes",
        "page_table_and_splitk_bytes",
    ):
        tampered_old_modern["memory_ledger_bytes"].pop(k, None)
    with pytest.raises(ValueError, match="fixed_non_kv_bytes"):
        kv.check_requested_kv_tokens(tampered_old_modern, 10_250_000, num_requests=1)

    # Over-reported fixed_non_kv_bytes contradicting breakdown sum must also reject on modern ledger
    tampered_hi = copy.deepcopy(ledger)
    tampered_hi["memory_ledger_bytes"]["fixed_non_kv_bytes"] += 1.0 * kv.GIB
    tampered_hi["memory_ledger_gib"]["fixed_non_kv_total"] = round(
        tampered_hi["memory_ledger_bytes"]["fixed_non_kv_bytes"] / kv.GIB, 3
    )
    with pytest.raises(ValueError, match="fixed_non_kv_bytes"):
        kv.check_requested_kv_tokens(tampered_hi, 1_000_000, num_requests=1)

    # Contradictory cuda_xpu_graphs_bytes vs cuda_xpu_graphs GiB must reject
    tampered_graph = copy.deepcopy(ledger)
    tampered_graph["memory_ledger_bytes"]["cuda_xpu_graphs_bytes"] = 0.0
    with pytest.raises(ValueError, match="cuda_xpu_graphs"):
        kv.check_requested_kv_tokens(tampered_graph, 1_000_000, num_requests=1)

    # GiB-only legacy ledger with tampered fixed_non_kv_total contradicting breakdowns must reject
    gib_tampered = {k: copy.deepcopy(v) for k, v in ledger.items() if k != "memory_ledger_bytes"}
    gib_tampered["memory_ledger_gib"]["fixed_non_kv_total"] = round(
        gib_tampered["memory_ledger_gib"]["fixed_non_kv_total"] - 6.5, 3
    )
    with pytest.raises(ValueError, match="fixed_non_kv_total"):
        kv.check_requested_kv_tokens(gib_tampered, 10_250_000, num_requests=1)

    # Genuine zero graph/frag ledger must remain valid!
    zero_gf = kv.compute_deterministic_kv_budget(
        80, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB,
        max_running_reqs=192, cuda_graph_gib=0.0, frag_reserve_gib=0.0,
    )
    res_zero_gf = kv.check_requested_kv_tokens(zero_gf, 10_250_000, num_requests=1)
    assert res_zero_gf["verdict"] == "SAFE"


# =============================================================================
# R9-P1-02: Fused Triton W4A16 M=4/M=5 AWQ narrowing parity & cell error bound
# =============================================================================
def test_r9_p1_02_fused_triton_w4a16_m4_m5_awq_narrowing_parity():
    calls = {"gemv": 0, "gemm": 0}

    class _FakeKernel:
        def __init__(self, kind: str):
            self.kind = kind

        def __getitem__(self, _grid):
            def _launch(x_tr, qw, sc_tr, b_ptr, a_ptr, y, M, N, K, *_strides, **meta):
                calls[self.kind] += 1
                q_lo = ((qw & 0x0F).to(torch.int32) - 8)
                q_hi = (((qw >> 4) & 0x0F).to(torch.int32) - 8)
                if self.kind == "gemv":
                    # Exact replay of _w4a16_fused_gemv_kernel (lines 64-88): FP32 x * a
                    x_lo = x_tr[:, 0::2].float()
                    x_hi = x_tr[:, 1::2].float()
                    if meta["HAS_AWQ"]:
                        x_lo = x_lo * a_ptr[0::2].float().unsqueeze(0)
                        x_hi = x_hi * a_ptr[1::2].float().unsqueeze(0)
                    acc = torch.zeros((M, N), dtype=torch.float32)
                    g_bytes = meta["GSIZE"] // 2
                    for g in range((K // 2) // g_bytes):
                        sl = slice(g * g_bytes, (g + 1) * g_bytes)
                        partial = (
                            x_lo[:, sl] @ q_lo[:, sl].float().t()
                            + x_hi[:, sl] @ q_hi[:, sl].float().t()
                        )
                        acc = acc + partial * sc_tr[:, g].float().unsqueeze(0)
                    if meta["HAS_BIAS"]:
                        acc = acc + b_ptr.float().unsqueeze(0)
                    y.copy_(acc.to(y.dtype))
                else:
                    # Exact replay of _w4a16_fused_gemm_kernel (lines 130-159): dot_dtype x * a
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
    qweight = torch.full((1, 64), 0x99, dtype=torch.uint8)
    scales = torch.ones((1, 1), dtype=torch.float32)
    bias = torch.ones((1,), dtype=torch.float32)

    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
        patch.object(ft, "HAS_TRITON", True),
        patch.object(ft, "triton", fake_triton, create=True),
        patch.object(ft, "_w4a16_fused_gemv_kernel", _FakeKernel("gemv"), create=True),
        patch.object(ft, "_w4a16_fused_gemm_kernel", _FakeKernel("gemm"), create=True),
    ):
        # Exact Codex R9 BF16 & FP16 counterexamples
        for dt, a_val, exp_val in (
            (torch.bfloat16, 1.0038, 1.2421875),
            (torch.float16, 1.00047, 1.0302734375),
        ):
            inv_awq = torch.cat([torch.full((64,), a_val), torch.ones((64,))]).float()
            x4 = torch.cat([torch.ones((4, 64), dtype=dt), -torch.ones((4, 64), dtype=dt)], dim=1)
            x5 = torch.cat([torch.ones((5, 64), dtype=dt), -torch.ones((5, 64), dtype=dt)], dim=1)
            y4 = ft.fused_w4a16_linear(x4, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq)
            y5 = ft.fused_w4a16_linear(x5, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq)
            assert float(y4[0, 0].item()) == exp_val, f"{dt} M=4 got {y4[0, 0].item()} != {exp_val}"
            assert float(y5[0, 0].item()) == exp_val, f"{dt} M=5 got {y5[0, 0].item()} != {exp_val}"
            assert torch.equal(y4[0], y5[0])

        # Also test exact-in-BF16 inv_awq whose product with x rounds in BF16 (1.0078125 * 1.0078125)
        inv_awq_prod = torch.cat([torch.full((64,), 1.0078125), torch.ones((64,))]).float()
        x4_p = torch.cat(
            [torch.full((4, 64), 1.0078125, dtype=torch.bfloat16), torch.full((4, 64), -1.015625, dtype=torch.bfloat16)],
            dim=1,
        )
        x5_p = torch.cat([x4_p, x4_p[:1]], dim=0)
        y4_p = ft.fused_w4a16_linear(x4_p, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq_prod)
        y5_p = ft.fused_w4a16_linear(x5_p, qweight, scales, bias=bias, gsize=128, inv_awq=inv_awq_prod)
        ref_p = (x4_p[0].float() * inv_awq_prod).sum() + 1.0
        assert torch.equal(y4_p[0], ref_p.to(torch.bfloat16).unsqueeze(0))
        assert torch.equal(y4_p[0], y5_p[0])

        # Multi-column independence: col 0 has narrowing error, col 1 has scale=0 (eligible for GEMM)
        qw2 = torch.full((2, 64), 0x99, dtype=torch.uint8)
        sc2 = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
        b2 = torch.tensor([1.0, 0.0], dtype=torch.float32)
        inv_awq_bf = torch.cat([torch.full((64,), 1.0038), torch.ones((64,))]).float()
        x5_bf = torch.cat([torch.ones((5, 64), dtype=torch.bfloat16), -torch.ones((5, 64), dtype=torch.bfloat16)], dim=1)
        y5_2 = ft.fused_w4a16_linear(x5_bf, qw2, sc2, bias=b2, gsize=128, inv_awq=inv_awq_bf)
        assert float(y5_2[0, 0].item()) == 1.2421875
        assert float(y5_2[0, 1].item()) == 0.0

        # Exact power-of-2 inv_awq has zero narrowing error -> GEMM fast path runs directly and matches GEMV!
        calls["gemm"] = 0
        inv_awq_exact = torch.full((128,), 2.0, dtype=torch.float32)
        x5_ok = torch.ones((5, 128), dtype=torch.bfloat16)
        y4_ok = ft.fused_w4a16_linear(x5_ok[:4], qweight, scales, bias=bias * 2.0, gsize=128, inv_awq=inv_awq_exact)
        y5_ok = ft.fused_w4a16_linear(x5_ok, qweight, scales, bias=bias * 2.0, gsize=128, inv_awq=inv_awq_exact)
        assert calls["gemm"] >= 1
        assert torch.equal(y4_ok[0], y5_ok[0])
        assert float(y5_ok[0, 0].item()) == 258.0


# =============================================================================
# R9-P1-03: Subnormal W8 & W4+AWQ never export scale == 0
# =============================================================================
def test_r9_p1_03_subnormal_w8_and_w4_awq_never_zero_scale():
    # Counterexample 1: W8 weight all 2^-128, x has one dim 2^125 -> true product 0.125
    w8 = nn.Linear(128, 1, bias=False, dtype=torch.float32)
    w8.weight.data.fill_(2.0 ** -128)
    f8 = ce.UCMCFusedInt8Linear(w8)
    pkg8 = co.convert_state_dict_to_ucmc({"lm_head.weight": w8.weight.detach()})
    assert float(f8.scales.item()) > 0.0
    assert torch.equal(f8.qweight, pkg8["packed_state_dict"]["lm_head.weight.qweight"])
    assert torch.equal(f8.scales, pkg8["packed_state_dict"]["lm_head.weight.scales"])
    x8 = torch.zeros(1, 128, dtype=torch.float32)
    x8[0, 0] = 2.0 ** 125
    y8 = f8(x8)
    assert torch.isfinite(y8).all()
    assert abs(float(y8.item()) - 0.125) < 1e-4

    # Counterexample 2: W4 without Hadamard, K=128, weight all 2^-134, AWQ all 1e-4, x all 2^125 -> ~0.25 (NOT 0!)
    w4 = nn.Linear(128, 1, bias=False, dtype=torch.float32)
    w4.weight.data.fill_(2.0 ** -134)
    awq = torch.full((128,), 1e-4, dtype=torch.float32)
    f4 = ce.UCMCFusedInt4Linear(w4, awq_scale=awq, use_hadamard=False)
    pkg4 = co.convert_state_dict_to_ucmc({"fc.weight": w4.weight.detach()}, awq_scales={"fc": awq}, use_hadamard=False)
    assert float(f4.scales.item()) > 0.0
    assert not bool((f4.qweight == 0xFF).all().item())
    assert not bool((f4.qweight == 0x88).all().item())
    assert torch.equal(f4.qweight, pkg4["packed_state_dict"]["fc.weight.qweight"])
    assert torch.equal(f4.scales, pkg4["packed_state_dict"]["fc.weight.scales"])
    x4 = torch.full((1, 128), 2.0 ** 125, dtype=torch.float32)
    y4 = f4(x4)
    assert torch.isfinite(y4).all()
    assert abs(float(y4.item()) - 0.25) < 0.03
    deq4 = co.dequantize_ucmc_state_dict(pkg4)["fc.weight"]
    ref4 = (deq4 * (2.0 ** 125)).sum()
    assert abs(float(y4.item()) - float(ref4.item())) < 1e-5

    # Truly unrepresentable subnormal weight + AWQ (< 0.5 * 2^-149) MUST explicitly raise ValueError
    w4_tiny = nn.Linear(128, 1, bias=False, dtype=torch.float32)
    w4_tiny.weight.data.fill_(2.0 ** -142)
    with pytest.raises(ValueError, match="underflows"):
        ce.UCMCFusedInt4Linear(w4_tiny, awq_scale=awq, use_hadamard=False)
    with pytest.raises(ValueError, match="underflows"):
        co.convert_state_dict_to_ucmc({"fc.weight": w4_tiny.weight.detach()}, awq_scales={"fc": awq}, use_hadamard=False)


# =============================================================================
# R9-P1-04: UCMCInt8Embedding 1D scale indexing & tied 2-layer Llama end-to-end
# =============================================================================
def test_r9_p1_04_int8_embedding_and_tied_llama_end_to_end():
    from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

    # Exact Codex R9 counterexample
    emb = ce.UCMCInt8Embedding(torch.ones(4, 8))
    y_2d = emb(torch.tensor([[1]]))
    assert y_2d.shape == (1, 1, 8)
    assert torch.allclose(y_2d, torch.ones(1, 1, 8), atol=1e-5)

    # Arbitrary shapes (0D, 1D, 2D, 3D) match exact dequantized table
    torch.manual_seed(404)
    w_rand = torch.randn(16, 12, dtype=torch.float32)
    emb_r = ce.UCMCInt8Embedding(w_rand)
    deq_tbl = emb_r.qweight.float() * emb_r.scales.unsqueeze(-1)
    for ids in (
        torch.tensor(3),
        torch.tensor([0, 5, 15]),
        torch.tensor([[1, 2], [14, 7]]),
        torch.tensor([[[4, 9]]]),
    ):
        got = emb_r(ids)
        ref = torch.nn.functional.embedding(ids, deq_tbl)
        assert torch.allclose(got, ref, atol=1e-6)

    # Real 2-layer tie_word_embeddings=True Llama: prefill + next-token decode after CleanEngine conversion
    torch.manual_seed(405)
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
    m = LlamaForCausalLM(cfg).eval()
    # Reference model with exact dequantized weights for parity check
    m_ref = copy.deepcopy(m).eval()
    ce._default_convert_to_final_v2(m, None, torch.device("cpu"), use_hadamard=True)
    assert isinstance(m.model.embed_tokens, ce.UCMCInt8Embedding)
    assert isinstance(m.lm_head, ce.UCMCFusedInt8Linear)
    with torch.no_grad():
        deq_emb = m.model.embed_tokens.qweight.float() * m.model.embed_tokens.scales.unsqueeze(-1)
        m_ref.model.embed_tokens.weight.copy_(deq_emb)
        m_ref.lm_head.weight.copy_(deq_emb)
        assert torch.allclose(
            m.model.embed_tokens(torch.tensor([[1, 2, 3]])),
            m_ref.model.embed_tokens(torch.tensor([[1, 2, 3]])),
            atol=1e-6,
        )
        # Prefill + next-token decode with DynamicCache and UCMCSurpriseColdCache
        prompt = torch.tensor([[1, 5, 9, 12, 3]], dtype=torch.long)
        for cache in (DynamicCache(), ce.UCMCSurpriseColdCache(2, 16, torch.device("cpu"), W_ctx=32, M_cold=16)):
            out1 = m(input_ids=prompt, past_key_values=cache, use_cache=True)
            assert out1.logits.shape == (1, 5, 64)
            assert torch.isfinite(out1.logits).all()
            nxt = out1.logits[:, -1:, :].argmax(dim=-1)
            out2 = m(input_ids=nxt, past_key_values=cache, use_cache=True)
            assert out2.logits.shape == (1, 1, 64)
            assert torch.isfinite(out2.logits).all()


# =============================================================================
# R9-P1-05: Unified converter vs CleanEngine physical conversion policy
# =============================================================================
def test_r9_p1_05_converter_and_clean_engine_unified_policy():
    # Counterexample A: nn.Linear(1, 1, bias=False) -> passthrough (4 B) in BOTH converter and CleanEngine
    m1 = nn.Module()
    m1.fc = nn.Linear(1, 1, bias=False)
    m1.fc.weight.data.fill_(3.25)
    pkg1 = co.convert_state_dict_to_ucmc(m1.state_dict(), use_hadamard=True)
    info1 = ce._default_convert_to_final_v2(m1, None, torch.device("cpu"), use_hadamard=True)
    assert pkg1["tensor_specs"]["fc.weight"]["format"] == "passthrough"
    assert isinstance(m1.fc, nn.Linear)
    assert pkg1["packed_bytes"] == info1["packed_bytes"] == 4
    rec1 = co.dequantize_ucmc_state_dict(pkg1)["fc.weight"]
    x1 = torch.tensor([[2.0]])
    assert torch.allclose(m1.fc(x1), x1 @ rec1.t(), atol=0.0)

    # Counterexample B: nn.Embedding(4, 128) named `wpe` -> unrotated embed_int4 / g64 (288 B) in BOTH
    torch.manual_seed(505)
    m2 = nn.Module()
    m2.wpe = nn.Embedding(4, 128)
    pkg2 = co.convert_state_dict_to_ucmc(m2.state_dict(), use_hadamard=True)
    info2 = ce._default_convert_to_final_v2(m2, None, torch.device("cpu"), use_hadamard=True)
    assert pkg2["tensor_specs"]["wpe.weight"]["format"] == "embed_int4"
    assert pkg2["tensor_specs"]["wpe.weight"]["group_size"] == 64
    assert pkg2["tensor_specs"]["wpe.weight"]["use_hadamard"] is False
    assert isinstance(m2.wpe, ce.UCMCInt4Embedding)
    assert m2.wpe.gsize == 64
    assert pkg2["packed_bytes"] == info2["packed_bytes"] == 288
    assert torch.equal(pkg2["packed_state_dict"]["wpe.weight.qweight"], m2.wpe.qweight)
    assert torch.equal(pkg2["packed_state_dict"]["wpe.weight.scales"], m2.wpe.scales)
    rec2 = co.dequantize_ucmc_state_dict(pkg2)["wpe.weight"]
    idx = torch.tensor([[0, 2, 3]])
    assert torch.allclose(m2.wpe(idx), torch.nn.functional.embedding(idx, rec2), atol=1e-6)

    # Explicit module_types metadata also guarantees exact parity for arbitrarily named embeddings
    m3 = nn.Module()
    m3.custom_lut = nn.Embedding(4, 128)
    mtypes = co.extract_ucmc_module_types(m3)
    pkg3 = co.convert_state_dict_to_ucmc(m3.state_dict(), use_hadamard=True, module_types=mtypes)
    info3 = ce._default_convert_to_final_v2(m3, None, torch.device("cpu"), use_hadamard=True)
    assert pkg3["tensor_specs"]["custom_lut.weight"]["format"] == "embed_int4"
    assert pkg3["packed_bytes"] == info3["packed_bytes"] == 288
    assert torch.equal(pkg3["packed_state_dict"]["custom_lut.weight.qweight"], m3.custom_lut.qweight)


# =============================================================================
# R9-P1-09: ColdCache _safe_mean_dim2 & EMA exact on subnormals and FLT_MAX
# =============================================================================
def test_r9_p1_09_coldcache_safe_mean_and_ema_subnormals_and_flt_max():
    flt_max = float(torch.finfo(torch.float32).max)
    for val in (2.0 ** -120, 2.0 ** -130, 2.0 ** -140, 2.0 ** -149, -(2.0 ** -120), -(2.0 ** -130), flt_max, -flt_max):
        x = torch.full((1, 2, 10, 4), val, dtype=torch.float32)
        m_plain = ce.UCMCSurpriseColdCache._safe_mean_dim2(x)
        assert torch.isfinite(m_plain).all()
        assert torch.allclose(m_plain / val, torch.ones_like(m_plain), rtol=1e-6, atol=1e-6), f"plain mean failed for {val}"
        mask = torch.tensor([[True, False, True, True, False, True, True, False, True, True]])
        m_masked = ce.UCMCSurpriseColdCache._safe_mean_dim2(x, valid_mask=mask)
        assert torch.isfinite(m_masked).all()
        assert torch.allclose(m_masked / val, torch.ones_like(m_masked), rtol=1e-6, atol=1e-6), f"masked mean failed for {val}"

    # Zero stays exact zero
    z = torch.zeros((1, 2, 10, 4), dtype=torch.float32)
    assert float(ce.UCMCSurpriseColdCache._safe_mean_dim2(z).abs().max().item()) == 0.0

    # End-to-end eviction + EMA update on subnormal constants (2^-120, 2^-130) & FLT_MAX
    for val in (2.0 ** -120, 2.0 ** -130, -(2.0 ** -130), flt_max):
        c = ce.UCMCSurpriseColdCache(1, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
        x1 = torch.full((1, 1, 46, 32), val, dtype=torch.float32)
        x2 = torch.full((1, 1, 10, 32), val, dtype=torch.float32)
        c.update(x1, x1, 0)
        assert torch.isfinite(c.bg_mean[0]).all()
        assert torch.allclose(c.bg_mean[0] / val, torch.ones_like(c.bg_mean[0]), rtol=1e-5, atol=1e-5)
        c.update(x2, x2, 0)  # triggers EMA 0.9 * bg_mean + 0.1 * cur_mean
        assert torch.isfinite(c.bg_mean[0]).all()
        assert torch.allclose(c.bg_mean[0] / val, torch.ones_like(c.bg_mean[0]), rtol=1e-5, atol=1e-5)


# =============================================================================
# R9-P1-10: pack_kv_int4 / unpack_kv_int4 opposing extreme x & center
# =============================================================================
def test_r9_p1_10_pack_unpack_kv_int4_opposing_extreme_center():
    for D, exp_val in ((4, 127), (32, 127), (128, 126)):
        H = ce.make_hadamard(D, torch.device("cpu"))
        # Exact Codex R9 counterexample: D=4, x=2^127, center=-x -> output/x == 1.0 (NOT 1.9999998808!)
        x = torch.full((1, 1, 2, D), 2.0 ** exp_val, dtype=torch.float32)
        for center in (-x, x, torch.zeros_like(x), None):
            pk, sc = ce.pack_kv_int4(x, H, center=center)
            assert torch.isfinite(sc).all()
            out = ce.unpack_kv_int4(pk, sc, H, torch.float32, center=center)
            assert torch.isfinite(out).all()
            ratio = out / x
            assert torch.allclose(ratio, torch.ones_like(ratio), rtol=1e-4, atol=1e-4), (
                f"D={D} center={'None' if center is None else center[0,0,0,0].item()} got ratio={ratio[0,0,0,0].item()}"
            )
        # Subnormal x=2^-130 with opposing center
        xs = torch.full((1, 1, 2, D), 2.0 ** -130, dtype=torch.float32)
        pk_s, sc_s = ce.pack_kv_int4(xs, H, center=-xs)
        out_s = ce.unpack_kv_int4(pk_s, sc_s, H, torch.float32, center=-xs)
        assert torch.allclose(out_s / xs, torch.ones_like(xs), rtol=1e-2, atol=1e-2)

    # D=128 with x=2^127, center=-x has rotated scale sqrt(128)*2^128/7 > FLT_MAX -> must reject cleanly
    H128 = ce.make_hadamard(128, torch.device("cpu"))
    x128 = torch.full((1, 1, 2, 128), 2.0 ** 127, dtype=torch.float32)
    with pytest.raises(ValueError, match="exceeds finite FP32 Hadamard scale domain"):
        ce.pack_kv_int4(x128, H128, center=-x128)


# =============================================================================
# R9-P1-11: ColdCache atomic rollback on inter-layer forward_pre_hook exception
# =============================================================================
def test_r9_p1_11_coldcache_inter_layer_hook_exception_atomic_rollback():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(1111)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = LlamaForCausalLM(cfg).eval()
    ids1 = torch.randint(0, 64, (1, 46), dtype=torch.long)
    ids2 = torch.randint(0, 64, (1, 20), dtype=torch.long)

    def _boom(_mod, _args):
        raise RuntimeError("injected inter-layer boom")

    with torch.no_grad():
        # Clean reference run (step 1 + step 2)
        c_clean = ce.UCMCSurpriseColdCache(2, 16, torch.device("cpu"), W_ctx=32, M_cold=16)
        ref_out1 = model(input_ids=ids1, past_key_values=c_clean, use_cache=True).logits.clone()
        ref_out2 = model(input_ids=ids2, past_key_values=c_clean, use_cache=True).logits.clone()

        # Case A: Empty history -> fail in Layer 1 forward_pre_hook -> immediate rollback -> retry matches clean!
        c_a = ce.UCMCSurpriseColdCache(2, 16, torch.device("cpu"), W_ctx=32, M_cold=16)
        h = model.model.layers[1].register_forward_pre_hook(_boom)
        try:
            with pytest.raises(RuntimeError, match="injected inter-layer boom"):
                model(input_ids=ids1, past_key_values=c_a, use_cache=True)
        finally:
            h.remove()
        assert c_a._seen_tokens_per_layer == [0, 0]
        assert c_a.get_seq_length() == 0
        assert not c_a.is_initialized
        assert c_a.sink_k == [None, None] and c_a.ctx_k == [None, None] and c_a.cold_k_pk == [None, None]
        got_out1 = model(input_ids=ids1, past_key_values=c_a, use_cache=True).logits.clone()
        assert c_a._seen_tokens_per_layer == [46, 46]
        assert torch.equal(got_out1, ref_out1)

        # Case B: Non-empty history (46 tokens committed) -> fail in Layer 1 hook on step 2 -> rollback -> retry!
        h2 = model.model.layers[1].register_forward_pre_hook(_boom)
        try:
            with pytest.raises(RuntimeError, match="injected inter-layer boom"):
                model(input_ids=ids2, past_key_values=c_a, use_cache=True)
        finally:
            h2.remove()
        assert c_a._seen_tokens_per_layer == [46, 46]
        got_out2 = model(input_ids=ids2, past_key_values=c_a, use_cache=True).logits.clone()
        assert c_a._seen_tokens_per_layer == [66, 66]
        assert torch.equal(got_out2, ref_out2)
        for li in range(2):
            assert torch.equal(c_a.ctx_k[li], c_clean.ctx_k[li])
            assert torch.equal(c_a.cold_k_pk[li], c_clean.cold_k_pk[li])
            assert c_a.cold_idx[li] == c_clean.cold_idx[li]

        # Case C: Direct unwrapped caller aborts after layer 0 and retries from layer 0 -> auto-reconciles!
        c_dir = ce.UCMCSurpriseColdCache(2, 16, torch.device("cpu"), W_ctx=32, M_cold=16)
        k = torch.randn(1, 2, 46, 16)
        v = torch.randn(1, 2, 46, 16)
        c_dir.update(k, v, 0)  # layer 1 never called
        assert c_dir._seen_tokens_per_layer == [46, 0]
        c_dir.update(k, v, 0)  # retry from layer 0 rolls back uncommitted prior step first
        c_dir.update(k, v, 1)
        assert c_dir._seen_tokens_per_layer == [46, 46]


# =============================================================================
# R9-P1-12: ColdCache truthful HF Transformers 5.x Cache properties
# =============================================================================
def test_r9_p1_12_coldcache_hf_transformers5_cache_properties():
    c = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
    # Empty state
    assert len(c) == 2
    assert c.get_seq_length() == 0
    assert c.batch_size == -1
    assert c.is_initialized is False
    assert c.is_sliding == [False, False]
    assert c.is_linear == [False, False]
    assert c.is_dummy == [False, False]
    assert c.is_croppable is False
    assert c.is_compileable is False
    assert c.get_max_length() == -1
    assert c.get_max_cache_shape() == -1
    assert c.max_batch_size is None
    assert c.max_cache_len is None

    # Exact Codex R9 counterexample: 2-layer, B=2, write 46 tokens
    k = torch.randn(2, 2, 46, 32)
    v = torch.randn(2, 2, 46, 32)
    dc = AllINT4DynamicCache()
    for li in range(2):
        c.update(k, v, li)
        dc.update(k, v, li)

    assert c.get_seq_length() == dc.get_seq_length() == 46
    assert c.batch_size == dc.batch_size == 2
    assert c.is_initialized is True and dc.is_initialized is True
    assert c.is_sliding == dc.is_sliding == [False, False]
    assert c.is_croppable is False and dc.is_croppable is False
    assert c.is_compileable is False and dc.is_compileable is False
    assert c.is_linear == [False, False]
    assert c.is_dummy == [False, False]
    with pytest.raises(NotImplementedError):
        c.crop(31)

    # Batch operations keep batch_size and is_initialized truthful
    c.batch_repeat_interleave(2)
    assert c.batch_size == 4 and c.is_initialized is True
    c.reorder_cache(torch.tensor([0]))
    assert c.batch_size == 1 and c.is_initialized is True
    c.reset()
    assert c.batch_size == -1 and c.is_initialized is False and c.get_seq_length() == 0
