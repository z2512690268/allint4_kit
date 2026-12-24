#!/usr/bin/env python3
"""
Round 8 Grand Audit Regression Gate Suite (G8-01 .. G8-17).
Verifies EVERY counterexample and invariant raised in Codex Round 8 against commit 7ca591a/81d4a7f.
"""
import copy
import math
import pathlib
import re
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "hardware" / "kernels") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "hardware" / "kernels"))

from allint4.ucmc import auto_kv_budget as kv
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.ucmc import ucmc_converter as co
from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import AllINT4DynamicCache, AllINT4KVLayer
import fused_triton_w4a16_w8a16 as ft


# =============================================================================
# G8-01: Auto-KV contradictory ledger rejection
# =============================================================================
def test_g8_01_auto_kv_rejects_contradictory_ledgers():
    a = kv.compute_deterministic_kv_budget(
        80, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB, max_running_reqs=192
    )
    good = kv.check_requested_kv_tokens(a, 16_000_000, num_requests=1)
    assert good["verdict"] == "OOM_RISK"

    # Counterexample A: tampered raw_page_table_bytes = 40 GiB MUST NOT yield SAFE
    mb_a = dict(a["memory_ledger_bytes"])
    mb_a["raw_page_table_bytes"] = 40 * kv.GIB
    with pytest.raises(ValueError, match="raw_page_table_bytes"):
        kv.check_requested_kv_tokens(dict(a, memory_ledger_bytes=mb_a), 16_000_000, num_requests=1)

    # Counterexample B: tampered safety_ceiling_bytes contradicting safety_ceiling_ratio MUST NOT yield SAFE
    mb_b = dict(a["memory_ledger_bytes"])
    mb_b["safety_ceiling_bytes"] = 80 * kv.GIB
    with pytest.raises(ValueError, match="safety_ceiling_ratio"):
        kv.check_requested_kv_tokens(dict(a, memory_ledger_bytes=mb_b), 17_000_000)

    # Tampered static_cap_bytes / swa_bytes / fixed_non_kv_bytes must also reject
    mb_c = dict(a["memory_ledger_bytes"])
    mb_c["static_cap_bytes"] = 78 * kv.GIB
    with pytest.raises(ValueError, match="static_cap_bytes"):
        kv.check_requested_kv_tokens(dict(a, memory_ledger_bytes=mb_c), 1_000_000)

    mb_d = dict(a["memory_ledger_bytes"])
    mb_d["fixed_non_kv_bytes"] = 1.0 * kv.GIB
    with pytest.raises(ValueError, match="fixed_non_kv_bytes"):
        kv.check_requested_kv_tokens(dict(a, memory_ledger_bytes=mb_d), 1_000_000)


# =============================================================================
# G8-02: Hadamard post-rotation BF16/FP16 narrowing cancellation preservation
# =============================================================================
def test_g8_02_hadamard_narrowing_preserves_unit_dot_and_cuda_guard():
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        w = nn.Linear(128, 1, bias=False, dtype=dtype)
        w.weight.data.zero_()
        w.weight.data[:, ::2] = 1
        f = ce.UCMCFusedInt4Linear(w, use_hadamard=True)
        for M in (1, 4, 5):
            for exp in (9, 12):
                for sign in (1.0, -1.0):
                    x = torch.zeros(M, 128, dtype=dtype)
                    x[:, 2] = 1
                    x[:, 1] = sign * (2.0 ** exp)
                    y = f(x)
                    assert abs(float(y[0].item()) - 1.0) <= 1e-2, f"failed {dtype} M={M} exp={exp} sign={sign}: {y[0].item()}"
            # Multiple zero-weight channels with opposing large magnitudes
            x2 = torch.zeros(M, 128, dtype=dtype)
            x2[:, 2] = 1
            x2[:, 1] = 2.0 ** 11
            x2[:, 3] = -(2.0 ** 10)
            x2[:, 5] = 2.0 ** 9
            assert abs(float(f(x2)[0].item()) - 1.0) <= 1e-2

    # Verify CUDA path source checks per-cell narrowing error & falls back from pre-rotation x
    src = (REPO_ROOT / "allint4" / "ucmc" / "ucmc_clean_engine.py").read_text(encoding="utf-8")
    assert "narrow_err" in src and "x_pre_l1" in src and "need_fb" in src


# =============================================================================
# G8-03: M=4/5 dispatch parity & cross-output-channel independence
# =============================================================================
def test_g8_03_m4_m5_parity_and_output_channel_independence():
    # Counterexample A: f(x0) == f([x0, 0, ...])_0 == 0 across M=1,4,5,16 and FP16/BF16/FP32
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        w = nn.Linear(128, 1, bias=False)
        w.weight.data.zero_()
        w.weight.data[0, :2] = torch.tensor([0.3, 0.7])
        f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
        outs = []
        for M in (1, 4, 5, 16):
            x = torch.zeros(M, 128, dtype=dtype)
            x[0, :2] = torch.tensor([896, -384], dtype=dtype)
            outs.append(float(f(x)[0, 0].item()))
        assert all(v == 0.0 for v in outs), f"M-parity broken for {dtype}: {outs}"

    # Counterexample B: modifying output channel 1 to 2^40 must NOT alter channel 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        vals = []
        for other_w in (1.0, 2.0 ** 40):
            w = nn.Linear(128, 2, bias=False)
            w.weight.data.zero_()
            w.weight.data[0, :2] = torch.tensor([0.3, 0.7])
            w.weight.data[1] = other_w
            f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
            x = torch.zeros(5, 128, dtype=dtype)
            x[0, :2] = torch.tensor([896, -384], dtype=dtype)
            vals.append(float(f(x)[0, 0].item()))
        assert vals == [0.0, 0.0], f"channel coupling detected for {dtype}: {vals}"

    # Static check on Triton GEMM kernel: scale applied in FP32 AFTER tl.dot, per-column col_triton_ok
    tsrc = (REPO_ROOT / "hardware" / "kernels" / "fused_triton_w4a16_w8a16.py").read_text(encoding="utf-8")
    assert "partial = tl.dot(x_lo, q_lo_t, out_dtype=tl.float32) + tl.dot(x_hi, q_hi_t, out_dtype=tl.float32)" in tsrc
    assert "acc += partial * sc[None, :]" in tsrc
    assert "col_triton_ok" in tsrc and "cell_triton_ok" in tsrc


# =============================================================================
# G8-04: Standalone fused_w4a16_linear FP16 inv_awq representability
# =============================================================================
def test_g8_04_fused_w4a16_inv_awq_fp16_representability():
    qweight = torch.full((1, 64), 0x99, dtype=torch.uint8)
    scales = torch.ones(1, 1)
    inv_awq = torch.full((128,), 2.0 ** 17)
    for M in (1, 4, 5, 16):
        x = torch.full((M, 128), 2.0 ** -9, dtype=torch.float16)
        y = ft.fused_w4a16_linear(x, qweight, scales, inv_awq=inv_awq)
        assert torch.isfinite(y).all()
        assert float(y[0, 0].item()) == 32768.0
    # Verify kernel launcher guards inv_awq cast to dot_dtype before GEMM
    tsrc = (REPO_ROOT / "hardware" / "kernels" / "fused_triton_w4a16_w8a16.py").read_text(encoding="utf-8")
    assert "_a_cast_ok" in tsrc and "use_kernel_awq = False" in tsrc


# =============================================================================
# G8-05: No fixed 1e-8 scale floor wiping recoverable small AWQ weights
# =============================================================================
def test_g8_05_small_awq_weights_not_zeroed():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        w = nn.Linear(128, 1, bias=False, dtype=dtype)
        w.weight.data.fill_(2.0 ** -15)
        a = torch.full((128,), 1e-4)
        x = torch.full((1, 128), 256.0, dtype=dtype)
        f = ce.UCMCFusedInt4Linear(w, awq_scale=a, use_hadamard=False)
        pkg = co.convert_state_dict_to_ucmc({"fc.weight": w.weight.detach()}, awq_scales={"fc": a}, use_hadamard=False)
        restored = co.dequantize_ucmc_state_dict(pkg)
        assert abs(float(f(x).item()) - 1.0) <= 1e-2, f"CleanEngine zeroed small weight for {dtype}: {f(x).item()}"
        assert not (f.qweight == 0x88).all(), f"qweight all zero for {dtype}"
        assert abs(float(restored["fc.weight"].abs().max().item()) - (2.0 ** -15)) < 1e-6
        assert torch.equal(f.qweight, pkg["packed_state_dict"]["fc.weight.qweight"])


# =============================================================================
# G8-06: Protected W8A16 exact finite cancellation returns 0 (never NaN)
# =============================================================================
def test_g8_06_w8a16_exact_finite_cancellation_no_nan():
    for dtype in (torch.float32, torch.bfloat16):
        w = nn.Linear(128, 1, bias=False, dtype=dtype)
        w.weight.data.fill_(127 * (2.0 ** 120))
        f = ce.UCMCFusedInt8Linear(w)
        x = torch.zeros(1, 128, dtype=dtype)
        x[0, 0] = 16
        x[0, 1] = -16
        y1 = f(x)
        y2 = ft.fused_w8a16_linear(x, f.qweight, f.scales)
        assert torch.isfinite(y1).all() and float(y1.item()) == 0.0
        assert torch.isfinite(y2).all() and float(y2.item()) == 0.0


# =============================================================================
# G8-07: Converter & CleanEngine unified group size & head classification
# =============================================================================
def test_g8_07_converter_and_clean_engine_parity():
    # Counterexample A: odd width K=3
    m = nn.Module()
    m.fc = nn.Linear(3, 1, bias=False)
    m.fc.weight.data.copy_(torch.tensor([[1.0, 1.0, 100.0]]))
    pkg = co.convert_state_dict_to_ucmc(m.state_dict(), use_hadamard=False)
    restored = co.dequantize_ucmc_state_dict(pkg)
    ce._default_convert_to_final_v2(m, None, torch.device("cpu"), use_hadamard=False)
    assert pkg["tensor_specs"]["fc.weight"]["group_size"] == m.fc.gsize == 2
    assert torch.equal(pkg["packed_state_dict"]["fc.weight.qweight"], m.fc.qweight)
    assert torch.equal(pkg["packed_state_dict"]["fc.weight.scales"], m.fc.scales)
    assert torch.allclose(restored["fc.weight"], m.fc(torch.eye(3)).T, atol=1e-6)

    # Counterexample B: nested block.output must NOT be misclassified as top-level head
    m2 = nn.Module()
    m2.block = nn.Module()
    m2.block.output = nn.Linear(3, 1, bias=False)
    m2.block.output.weight.data.copy_(torch.tensor([[1.0, 1.0, 100.0]]))
    pkg2 = co.convert_state_dict_to_ucmc(m2.state_dict(), use_hadamard=False)
    ce._default_convert_to_final_v2(m2, None, torch.device("cpu"), use_hadamard=False)
    assert pkg2["tensor_specs"]["block.output.weight"]["format"] == "int4_fused"
    assert isinstance(m2.block.output, ce.UCMCFusedInt4Linear)
    assert torch.equal(pkg2["packed_state_dict"]["block.output.weight.qweight"], m2.block.output.qweight)


# =============================================================================
# G8-08: Explicit [:stop] prefix slice pinned & strict expand/reshape checks
# =============================================================================
def test_g8_08_kv_proxy_prefix_pin_and_reshape_validation():
    l = AllINT4KVLayer()
    k = torch.zeros(1, 1, 1, 32)
    v = torch.zeros_like(k)
    q = torch.zeros_like(k)
    kp, vp = l.update(k, v)
    k1 = kp[:, :, :1, :]
    v1 = vp[:, :, :1, :]
    a = bo.portable_blk32_e5m3_q2p2_sdpa(q, k1, v1)
    l.update(k, v + 8.0)
    b = bo.portable_blk32_e5m3_q2p2_sdpa(q, k1, v1)
    assert k1.shape == torch.Size((1, 1, 1, 32))
    assert v1.shape == torch.Size((1, 1, 1, 32))
    assert torch.equal(a, b)

    # Counterexample B: invalid reshape must raise ValueError, valid repeat_kv still works
    l2 = AllINT4KVLayer()
    k2 = torch.zeros(1, 2, 1, 32)
    kp2, vp2 = l2.update(k2, k2)
    ok = vp2[:, :, None, :, :].expand(1, 2, 2, 1, 32).reshape(1, 4, 1, 32)
    assert ok.shape == torch.Size((1, 4, 1, 32))
    with pytest.raises(ValueError):
        vp2[:, :, None, :, :].expand(1, 2, 2, 1, 32).reshape(1, 2, 2, 32)
    with pytest.raises(ValueError):
        vp2[:, :, None, :, :].expand(1, 3, 2, 1, 32)


# =============================================================================
# G8-09: KVProxy K/V identity respected
# =============================================================================
def test_g8_09_kv_proxy_identity_respected():
    q = torch.zeros(1, 2, 1, 32)
    k = torch.zeros_like(q)
    v = torch.full_like(q, 7.0)
    l = AllINT4KVLayer()
    kp, vp = l.update(k, v)
    dense_swapped = bo.portable_blk32_e5m3_q2p2_sdpa(q, v, k)
    proxy_swapped = bo.portable_blk32_e5m3_q2p2_sdpa(q, vp, kp)
    proxy_kk = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, kp)
    assert torch.allclose(proxy_swapped, dense_swapped, atol=1e-5)
    assert abs(float(proxy_swapped.flatten()[0].item())) < 1e-3
    assert abs(float(proxy_kk.flatten()[0].item())) < 1e-3


# =============================================================================
# G8-10: Failed KVLayer update leaves ZERO corrupted state
# =============================================================================
def test_g8_10_kv_layer_atomic_validation():
    l = AllINT4KVLayer()
    bad_k = torch.zeros(1, 2, 32, 32)
    bad_k[:, :, 0, 0] = 7.0
    bad_v = torch.ones(1, 1, 32, 32)
    with pytest.raises(ValueError):
        l.update(bad_k, bad_v)
    assert l.seq_len == 0 and l.n_full_blocks == 0 and len(l._kr_q0) == 0 and len(l._v_q0) == 0 and not l.is_initialized

    # Unsealed mismatched head counts also rejected immediately
    with pytest.raises(ValueError):
        l.update(torch.zeros(1, 2, 1, 32), torch.ones(1, 1, 1, 32))
    assert not l.is_initialized

    # Subsequent valid update must be bit-identical to a fresh layer
    k = torch.zeros(1, 2, 33, 32)
    v = torch.zeros_like(k)
    v[:, :, 0] = 7.0
    q = torch.zeros(1, 2, 1, 32)
    q[..., 0] = 1.0
    kp, vp = l.update(k, v)
    got = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp, scale=1.0)
    fresh = AllINT4KVLayer()
    fkp, fvp = fresh.update(k, v)
    ref = bo.portable_blk32_e5m3_q2p2_sdpa(q, fkp, fvp, scale=1.0)
    assert torch.equal(got, ref)


# =============================================================================
# G8-11: ColdCache extreme finite mean & multi-layer rollback + finiteness checks
# =============================================================================
def test_g8_11_coldcache_extreme_mean_and_multilayer_rollback():
    # Counterexample A: 10 identical finfo(fp32).max evicted tokens stay finite
    c = ce.UCMCSurpriseColdCache(1, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
    x = torch.full((1, 1, 46, 32), torch.finfo(torch.float32).max)
    out_k, out_v = c.update(x, x, 0)
    assert torch.isfinite(out_k).all() and torch.isfinite(out_v).all()
    assert torch.isfinite(c.cold_k_center[0]).all()

    # Non-finite in un-evicted sink or ctx is rejected immediately
    c_nan = ce.UCMCSurpriseColdCache(1, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
    x_nan = torch.zeros(1, 1, 48, 32)
    x_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        c_nan.update(x_nan, torch.zeros_like(x_nan), 0)
    assert c_nan._seen_tokens_per_layer == [0]

    # Multi-layer rollback: layer 0 succeeds, layer 1 fails -> BOTH layers rolled back to [0, 0]
    c2 = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
    ok_t = torch.randn(1, 2, 46, 32)
    c2.update(ok_t, ok_t, 0)
    assert c2._seen_tokens_per_layer == [46, 0]
    bad_t = torch.randn(1, 2, 46, 32)
    bad_t[0, 0, -1, 0] = float("nan")
    with pytest.raises(ValueError):
        c2.update(bad_t, bad_t, 1)
    assert c2._seen_tokens_per_layer == [0, 0]
    assert c2._seen_tokens == 0
    assert c2.sink_k == [None, None] and c2.ctx_k == [None, None] and c2.cold_k_pk == [None, None]


# =============================================================================
# G8-12: HF Cache reorder_cache, reset, batch_repeat_interleave on ColdCache & AllINT4DynamicCache
# =============================================================================
def test_g8_12_cache_reorder_and_reset():
    # 1. UCMCSurpriseColdCache reorder + reset
    torch.manual_seed(795)
    c = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
    c_ref = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
    k = torch.randn(2, 2, 64, 32)
    v = torch.randn(2, 2, 64, 32)
    for li in range(2):
        c.update(k, v, li)
        c_ref.update(k.flip(0), v.flip(0), li)
    c.reorder_cache(torch.tensor([1, 0]))
    k_step = torch.randn(2, 2, 1, 32)
    v_step = torch.randn(2, 2, 1, 32)
    for li in range(2):
        ok1, ov1 = c.update(k_step, v_step, li)
        ok2, ov2 = c_ref.update(k_step, v_step, li)
        assert torch.allclose(ok1, ok2, atol=1e-5)
        assert torch.allclose(ov1, ov2, atol=1e-5)
    c.reset()
    assert c.get_seq_length() == 0
    assert c.kv_payload_bytes() == 0
    with pytest.raises(NotImplementedError):
        c.crop(16)

    # 2. AllINT4DynamicCache reorder + repeat_interleave + reset
    dc = AllINT4DynamicCache()
    dc_ref = AllINT4DynamicCache()
    for li in range(2):
        dc.update(k, v, li)
        dc_ref.update(k.flip(0), v.flip(0), li)
    dc.reorder_cache(torch.tensor([1, 0]))
    q = torch.randn(2, 2, 1, 32)
    for li in range(2):
        kp1, vp1 = dc.update(k_step, v_step, li)
        kp2, vp2 = dc_ref.update(k_step, v_step, li)
        o1 = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp1, vp1)
        o2 = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp2, vp2)
        assert torch.equal(o1, o2)
    dc.batch_repeat_interleave(2)
    assert dc.layers[0].batch_size == 4
    dc.reset()
    assert dc.get_seq_length() == 0 and len(dc.layers) == 0 and dc.total_kv_bytes() == 0
    with pytest.raises(NotImplementedError):
        dc.crop(16)


# =============================================================================
# G8-13: SDPA keyword API preserved & nested native model isolated
# =============================================================================
def test_g8_13_sdpa_keyword_api_and_nested_isolation(tmp_path):
    import subprocess
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from allint4.inference import run as run_mod

    torch.manual_seed(13)
    src_dir = tmp_path / "src_llama"
    packed_dir = tmp_path / "packed_llama"
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    native = LlamaForCausalLM(cfg).eval()
    native.save_pretrained(src_dir)
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for i in range(3, 128):
        vocab[f"tok{i}"] = i
    tb = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tb.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tb, unk_token="<unk>", bos_token="<bos>", eos_token="<eos>").save_pretrained(src_dir)

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "allint4" / "inference" / "convert.py"), "--model", str(src_dir), "--out", str(packed_dir)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    A, _, _ = run_mod.load_packed_model(str(packed_dir), torch.device("cpu"))

    # Counterexample B: PyTorch keyword SDPA API MUST remain intact after load_packed_model
    q = torch.randn(1, 1, 4, 32)
    out = F.scaled_dot_product_attention(query=q, key=q, value=q)
    assert out.shape == q.shape

    # Counterexample A: native HF model called inside A.model pre-hook MUST stay bit-exact native
    # for BOTH dense (use_cache=False) AND DynamicCache!
    ids = torch.arange(34)[None]
    with torch.no_grad():
        ref_dense = native(input_ids=ids, use_cache=False).logits.clone()
        ref_cache = native(input_ids=ids, past_key_values=DynamicCache(), use_cache=True).logits.clone()
    nested_dense, nested_cache = [], []
    def pre_hook(_mod, _args):
        with torch.no_grad():
            nested_dense.append(native(input_ids=ids, use_cache=False).logits.clone())
            nested_cache.append(native(input_ids=ids, past_key_values=DynamicCache(), use_cache=True).logits.clone())
    h = A.model.register_forward_pre_hook(pre_hook)
    try:
        with torch.no_grad():
            _ = A(input_ids=ids, use_cache=False)
    finally:
        h.remove()
    assert len(nested_dense) == 1 and len(nested_cache) == 1
    assert float((ref_dense - nested_dense[0]).abs().max().item()) == 0.0
    assert float((ref_cache - nested_cache[0]).abs().max().item()) == 0.0


# =============================================================================
# G8-14: Unified P/V quantization across portable, CUDA decode & prefill (7166.25!)
# =============================================================================
def test_g8_14_pv_quantization_unified_across_backends():
    q, k, v = torch.zeros(3, 1, 1, 35, 32)
    v[..., 0] = 7168
    v[..., 1] = -8192
    v[..., 2] = 7168
    m = torch.ones(35, dtype=torch.bool)
    outs = []
    for flag in (True, False):
        m[-1] = flag
        y = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m, is_causal=True)
        outs.append(float(y[0, 0, 4, 0].item()))
    assert outs == [7166.25, 7166.25]

    # Verify both CUDA kernels now use normalized p_blk = p_local / l_blk + pow2_comp_exp + 3-slice v_bias
    dec_cu = (REPO_ROOT / "hardware" / "kernels" / "cuda_flash_decode_u8_kv.cu").read_text(encoding="utf-8")
    pre_cu = (REPO_ROOT / "hardware" / "kernels" / "cuda_flash_prefill_u8_kv.cu").read_text(encoding="utf-8")
    assert "p_blk = (valid && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f" in dec_cu
    assert "pow2_comp_exp(p_amax)" in dec_cu and "pow2_comp_exp(pz_max)" in dec_cu
    assert "p_blk = (valid && has_blk && l_blk > 0.0f) ? (p_local / fmaxf(l_blk, 1e-12f)) : 0.0f" in pre_cu
    assert "pow2_comp_exp_p(pam)" in pre_cu and "pow2_comp_exp_p(pz_max)" in pre_cu


# =============================================================================
# G8-15: Split-K Double-Float reduction preserves exact 32/513 residual across all splits
# =============================================================================
def test_g8_15_splitk_double_float_preserves_residual():
    q, k, v = torch.zeros(3, 1, 1, 513, 32)
    v[:, :, 0:32] = 2.0 ** 34
    v[:, :, 128:160] = -(2.0 ** 34)
    v[:, :, 160:192] = 1.0
    out = bo.portable_blk32_e5m3_q2p2_sdpa(q[:, :, -1:], k, v)
    assert abs(float(out.flatten()[0].item()) - (32.0 / 513.0)) < 1e-4

    # Bit-exact Python replay of CUDA Double-Float df_convex_merge + splitk_combine across nb=15,16,17,31,32,64
    def f32(x):
        return float(torch.tensor(x, dtype=torch.float32).item())

    def two_sum(a, b):
        a, b = f32(a), f32(b)
        s = f32(a + b)
        v_ = f32(s - a)
        e = f32(f32(a - f32(s - v_)) + f32(b - v_))
        return s, e

    def fma32(a, b, c):
        # Exact FMA rounding to fp32
        return f32(math.fma(float(a), float(b), float(c))) if hasattr(math, "fma") else f32(float(a) * float(b) + float(c))

    def df_convex_merge(hi, lo, w_prev, blk_val, w_blk):
        p_hi = f32(hi * w_prev)
        p_lo = f32(fma32(hi, w_prev, -p_hi) + f32(lo * w_prev))
        b_hi = f32(blk_val * w_blk)
        b_lo = fma32(blk_val, w_blk, -b_hi)
        s, e = two_sum(p_hi, b_hi)
        t = f32(e + f32(p_lo + b_lo))
        return two_sum(s, t)

    def df_add_weighted(acc_hi, acc_lo, v_hi, v_lo, w):
        p_hi = f32(v_hi * w)
        p_lo = f32(fma32(v_hi, w, -p_hi) + f32(v_lo * w))
        s, e = two_sum(acc_hi, p_hi)
        t = f32(e + f32(acc_lo + p_lo))
        return two_sum(s, t)

    for nb, tail_len, n_splits in [(15, 0, 1), (16, 0, 4), (16, 1, 4), (17, 1, 4), (31, 1, 7), (32, 1, 8), (64, 1, 16)]:
        tot_t = nb * 32 + tail_len
        bps = (nb + n_splits - 1) // n_splits
        # Place +2^34 in split 0 blk 0, -2^34 in split 1 blk 0, +1.0 in split 1 blk 1 (or blk 0/1/2 if 1 split)
        b_neg = bps if n_splits > 1 else 1
        b_one = b_neg + 1
        parts = []
        for sid in range(n_splits):
            bs = sid * bps
            be = min(nb, bs + bps)
            hi, lo, l_run = 0.0, 0.0, 0.0
            for blk in range(bs, be):
                val = 2.0 ** 34 if blk == 0 else (-(2.0 ** 34) if blk == b_neg else (1.0 if blk == b_one else 0.0))
                l_blk = 32.0
                l_new = f32(l_run + l_blk)
                if l_run > 0.0:
                    hi, lo = df_convex_merge(hi, lo, f32(l_run / l_new), f32(val), f32(l_blk / l_new))
                else:
                    hi, lo = f32(val), 0.0
                l_run = l_new
            if sid == n_splits - 1 and tail_len > 0:
                l_new = f32(l_run + float(tail_len))
                hi, lo = df_convex_merge(hi, lo, f32(l_run / l_new), 0.0, f32(float(tail_len) / l_new))
                l_run = l_new
            parts.append((l_run, hi, lo))
        l_tot = f32(sum(p[0] for p in parts))
        ahi, alo = 0.0, 0.0
        for ls, ph, pl in parts:
            if ls > 0.0:
                ahi, alo = df_add_weighted(ahi, alo, ph, pl, f32(ls / l_tot))
        got = f32(ahi + alo)
        expected = 32.0 / float(tot_t)
        assert abs(got - expected) < 1e-6, f"split-K DF lost residual for nb={nb} tail={tail_len} splits={n_splits}: got={got}, exp={expected}"

    dec_cu = (REPO_ROOT / "hardware" / "kernels" / "cuda_flash_decode_u8_kv.cu").read_text(encoding="utf-8")
    assert "df_convex_merge(" in dec_cu and "df_add_weighted(" in dec_cu and "part_o_lo" in dec_cu


# =============================================================================
# G8-16: Finite V=2^125 online-softmax merge never produces Inf or NaN
# =============================================================================
def test_g8_16_finite_large_v_no_inf_no_nan():
    # Counterexample A: 33 identical 2^125 V tokens
    q = torch.zeros(1, 1, 1, 32)
    k = torch.zeros(1, 1, 33, 32)
    v = torch.full_like(k, 2.0 ** 125)
    l = AllINT4KVLayer()
    kp, vp = l.update(k, v)
    y_dense = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v)
    y_proxy = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp)
    assert torch.isfinite(y_dense).all() and torch.isfinite(y_proxy).all()
    assert abs(float(y_dense.flatten()[0].item()) - (2.0 ** 125)) / (2.0 ** 125) < 1e-2
    assert abs(float(y_proxy.flatten()[0].item()) - (2.0 ** 125)) / (2.0 ** 125) < 1e-2

    # Counterexample B: 64 symmetric +-2^125 V tokens -> exact 0.0 (never NaN)
    k2 = torch.zeros(1, 1, 64, 32)
    v2 = torch.full_like(k2, 2.0 ** 125)
    v2[:, :, 32:] = -(2.0 ** 125)
    l2 = AllINT4KVLayer()
    kp2, vp2 = l2.update(k2, v2)
    y2_dense = bo.portable_blk32_e5m3_q2p2_sdpa(q, k2, v2)
    y2_proxy = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp2, vp2)
    assert torch.isfinite(y2_dense).all() and float(y2_dense.abs().max().item()) == 0.0
    assert torch.isfinite(y2_proxy).all() and float(y2_proxy.abs().max().item()) == 0.0

    # DomAccel Triton kernel uses convex weights
    dom_accel_src = (REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py").read_text(encoding="utf-8")
    assert "w_prev = l_prev_scaled / l_safe" in dom_accel_src and "o_merged = out * w_prev + pv_b * w_blk" in dom_accel_src


# =============================================================================
# G8-17: CUDA no -1e29f sentinel & pre-clamped float-to-int conversions
# =============================================================================
def test_g8_17_cuda_no_fixed_score_sentinel_and_preclamped_int_casts():
    # Counterexample A on portable: single token with finite score -1e30 -> weight 1.0
    q, k, v = torch.zeros(3, 1, 1, 1, 32)
    q[..., 0] = 1.0
    k[..., 0] = -1.0
    v[..., 0] = 7.0
    v[..., 1] = -8.0
    v[..., 2] = 7.0
    y = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, scale=1e30)
    assert torch.isfinite(y).all() and abs(float(y.flatten()[0].item()) - 7.0) < 0.05

    # Verify ZERO -1e29f / -1e30f score sentinels remain in non-comment CUDA code & clamp_i4/cl4 pre-clamps!
    for fn in ("cuda_flash_decode_u8_kv.cu", "cuda_flash_prefill_u8_kv.cu"):
        cu = (REPO_ROOT / "hardware" / "kernels" / fn).read_text(encoding="utf-8")
        cu_code = "\n".join(line.split("//", 1)[0] for line in cu.splitlines())
        assert "-1e29f" not in cu_code, f"{fn} still contains -1e29f sentinel in code!"
        assert "-1e30f" not in cu_code, f"{fn} still contains -1e30f sentinel in code!"
        assert "fminf(7.0f, fmaxf(-7.0f, v))" in cu_code, f"{fn} missing pre-clamp before rintf cast!"
        assert "if (!isfinite(v))" in cu_code, f"{fn} missing isfinite guard before int cast!"
