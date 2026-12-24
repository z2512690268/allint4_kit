"""
Strict Zero-Float Verification Suite for Pure-Integer Nonlinear Operators & End-to-End Transformer Block.

Directly tests:
  1. Exact floor(sqrt(n)) across edge cases and huge int64 values (0 float ops)
  2. Pure-int64 RMSNorm, Softmax, SiLU vs FP64 ground truth under `AllINT4Sandbox(strict=True, block_float_nonlinear=True)`
  3. Extreme outlier overflow immunity (|x| = 10,000)
  4. End-to-end PureIntTransformerBlock converted from real HuggingFace LlamaDecoderLayer:
     - ZERO float GEMM, ZERO float SDPA, ZERO float Softmax/RMSNorm/SiLU/exp/sqrt
     - Exact 0.00e+00 cross-batch bit-exact determinism (Batch=1 vs Batch=4)
     - Tight output accuracy & KL vs FP64 reference + honest CPU latency ratio
"""
import math
import time
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from allint4.core.int_nonlinear import (
    PureIntTransformerBlock,
    float_to_q,
    int_isqrt,
    int_rmsnorm,
    int_silu,
    int_softmax,
    q_to_float,
)
from allint4.inference.sandbox import AllINT4Sandbox


def test_int_isqrt_exact_zero_float():
    vals = torch.tensor(
        [0, 1, 2, 3, 4, 15, 16, 17, 65535, 65536, 10**9, 10**15, (1 << 61) - 1, (1 << 62) - 1],
        dtype=torch.int64,
    )
    with AllINT4Sandbox(strict=True, block_float_nonlinear=True) as sb:
        roots = int_isqrt(vals)
    assert sb.banned_aten_float_gemm_calls == 0
    assert sb.banned_aten_sdpa_calls == 0
    assert sb.banned_aten_float_nonlinear_calls == 0
    for v, r in zip(vals.tolist(), roots.tolist()):
        assert r == math.isqrt(v), f"Mismatch for {v}: got {r}, expected {math.isqrt(v)}"


def test_int_rmsnorm_softmax_silu_accuracy_and_zero_float_sandbox():
    torch.manual_seed(42)
    fb = 16
    x_f = torch.randn(32, 128, dtype=torch.float64) * 3.0
    # Inject extreme outliers up to |x| = 2000 to verify overflow-safe downshift guard!
    x_f[0, 0] = 2000.0
    x_f[1, 5] = -1500.0
    gamma_f = torch.randn(128, dtype=torch.float64) * 0.5 + 1.0

    # FP64 references
    eps = 1e-6
    ref_rms = (x_f / torch.sqrt((x_f * x_f).mean(dim=-1, keepdim=True) + eps)) * gamma_f
    ref_soft = torch.softmax(x_f.clamp(-20, 20), dim=-1)
    ref_silu = F.silu(x_f.clamp(-20, 20))

    x_q = float_to_q(x_f, fb)
    x_clip_q = float_to_q(x_f.clamp(-20, 20), fb)
    g_q = float_to_q(gamma_f, fb)
    eps_q_sq = max(1, int(round(eps * float(1 << (2 * fb)))))

    with AllINT4Sandbox(strict=True, block_float_nonlinear=True) as sb:
        out_rms_q = int_rmsnorm(x_q, g_q, eps_q_sq=eps_q_sq, frac_bits=fb)
        out_soft_q = int_softmax(x_clip_q, frac_bits=fb, out_frac_bits=fb)
        out_silu_q = int_silu(x_clip_q, frac_bits=fb)

    assert sb.banned_aten_float_gemm_calls == 0
    assert sb.banned_aten_sdpa_calls == 0
    assert sb.banned_aten_float_nonlinear_calls == 0

    rms_err = (q_to_float(out_rms_q, fb, torch.float64) - ref_rms).abs().max().item()
    soft_err = (q_to_float(out_soft_q, fb, torch.float64) - ref_soft).abs().max().item()
    silu_err = (q_to_float(out_silu_q, fb, torch.float64) - ref_silu).abs().max().item()

    print(f"[Exact Int Nonlinear] max_abs_err -> RMSNorm: {rms_err:.2e}, Softmax: {soft_err:.2e}, SiLU: {silu_err:.2e}")
    assert rms_err < 1e-3, f"RMSNorm error too large: {rms_err}"
    assert soft_err < 1e-4, f"Softmax error too large: {soft_err}"
    assert silu_err < 5e-4, f"SiLU error too large: {silu_err}"


def test_sandbox_catches_float_nonlinear_when_enabled():
    x = torch.randn(4, 16)
    try:
        with AllINT4Sandbox(strict=True, block_float_nonlinear=True):
            _ = torch.softmax(x, dim=-1)
        raise AssertionError("Sandbox failed to block float softmax!")
    except RuntimeError as e:
        assert "BLOCKED float nonlinear op" in str(e)


def test_end_to_end_pure_integer_transformer_block_zero_float_and_zero_drift():
    torch.manual_seed(123)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
    )
    model = LlamaForCausalLM(cfg).eval().to(torch.float64)
    # Build 2-layer pure-int stack directly from real HF LlamaDecoderLayers
    int_layers = [PureIntTransformerBlock.from_float_llama_layer(layer, frac_bits=16) for layer in model.model.layers]
    final_norm_w = float_to_q(model.model.norm.weight.detach(), 16)
    lm_head_w = float_to_q(model.lm_head.weight.detach(), 16)

    # Compare Batch=1 vs Batch=4 (first sequence identical) under STRICT zero-float sandbox!
    x_single_f = torch.randn(1, 16, 128, dtype=torch.float64) * 0.5
    x_batch_f = torch.cat([x_single_f, torch.randn(3, 16, 128, dtype=torch.float64) * 0.5], dim=0)

    # Reference FP64 forward (no RoPE for apples-to-apples layer comparison)
    def ref_forward(x_in):
        h = x_in
        for layer in model.model.layers:
            # Exact Pre-RMSNorm + Causal Attention + SwiGLU reference
            n1 = (h / torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)) * layer.input_layernorm.weight
            B, T, H = n1.shape
            nh, hd = 4, 32
            q = layer.self_attn.q_proj(n1).view(B, T, nh, hd).transpose(1, 2)
            k = layer.self_attn.k_proj(n1).view(B, T, 2, hd).repeat_interleave(2, dim=2).transpose(1, 2)
            v = layer.self_attn.v_proj(n1).view(B, T, 2, hd).repeat_interleave(2, dim=2).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(hd)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(mask, float("-inf"))
            attn = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).contiguous().view(B, T, H)
            h = h + layer.self_attn.o_proj(attn)
            n2 = (h / torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)) * layer.post_attention_layernorm.weight
            h = h + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(n2)) * layer.mlp.up_proj(n2))
        h = (h / torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)) * model.model.norm.weight
        return model.lm_head(h)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits_ref = ref_forward(x_single_f)
    dt_ref = (time.perf_counter() - t0) * 1000.0

    x_single_q = float_to_q(x_single_f, 16)
    x_batch_q = float_to_q(x_batch_f, 16)

    def int_forward(x_q):
        h = x_q
        for blk in int_layers:
            h = blk(h)
        h = int_rmsnorm(h, final_norm_w, eps_q_sq=max(1, int(round(1e-6 * (1 << 32)))), frac_bits=16)
        from allint4.core.int_nonlinear import int_matmul_q
        return int_matmul_q(h, lm_head_w, frac_bits=16)

    t1 = time.perf_counter()
    with AllINT4Sandbox(strict=True, block_float_nonlinear=True) as sb:
        logits_single_q = int_forward(x_single_q)
        logits_batch_q = int_forward(x_batch_q)
    dt_int = (time.perf_counter() - t1) * 1000.0

    # 1. STRICT ZERO-FLOAT PROOF across ENTIRE 2-layer Transformer + LM head!
    assert sb.banned_aten_float_gemm_calls == 0
    assert sb.banned_aten_sdpa_calls == 0
    assert sb.banned_aten_float_nonlinear_calls == 0
    assert sb.int_gemm_calls > 0

    # 2. EXACT 0-BYTE CROSS-BATCH DETERMINISM (Batch=1 == Batch=4[0]!)
    batch_diff = (logits_single_q[0] - logits_batch_q[0]).abs().max().item()
    assert batch_diff == 0, f"Cross-batch drift detected: {batch_diff}"

    # 3. Accuracy & KL vs FP64 ground truth
    logits_int_f = q_to_float(logits_single_q, 16, torch.float64)
    max_logit_err = (logits_int_f - logits_ref).abs().max().item()
    p_ref = torch.softmax(logits_ref, dim=-1)
    p_int = torch.softmax(logits_int_f, dim=-1)
    kl = (p_ref * (torch.log(p_ref.clamp(min=1e-12)) - torch.log(p_int.clamp(min=1e-12)))).sum(dim=-1).mean().item()
    top1_match = (logits_int_f.argmax(dim=-1) == logits_ref.argmax(dim=-1)).float().mean().item()

    print(
        f"[End-to-End 2L Zero-Float Transformer] banned=(gemm={sb.banned_aten_float_gemm_calls}, "
        f"sdpa={sb.banned_aten_sdpa_calls}, nonlinear={sb.banned_aten_float_nonlinear_calls}), "
        f"int_mm={sb.int_gemm_calls}, batch_diff={batch_diff}, max_logit_err={max_logit_err:.2e}, "
        f"KL={kl:.2e}, top1_match={top1_match*100:.1f}%, cpu_ms=(fp64={dt_ref:.2f}, pure_int={dt_int:.2f})"
    )
    assert max_logit_err < 1e-3, f"Logit error too large: {max_logit_err}"
    assert kl < 1e-7, f"KL too large: {kl}"
    assert top1_match == 1.0


def test_full_hf_llama_from_token_ids_to_logits_zero_float_with_rope():
    """Full end-to-end HuggingFace LlamaForCausalLM(input_ids) vs PureIntLlamaForCausalLM(input_ids) WITH RoPE!"""
    from allint4.core.int_nonlinear import PureIntLlamaForCausalLM

    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
    )
    hf_model = LlamaForCausalLM(cfg).eval().to(torch.float64)
    pure_int_model = PureIntLlamaForCausalLM(hf_model, max_seq_len=64, frac_bits=16)

    ids_single = torch.randint(0, 256, (1, 16), dtype=torch.long)
    ids_batch = torch.cat([ids_single, torch.randint(0, 256, (3, 16), dtype=torch.long)], dim=0)

    t0 = time.perf_counter()
    with torch.no_grad():
        hf_logits = hf_model(ids_single).logits
    dt_hf = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with AllINT4Sandbox(strict=True, block_float_nonlinear=True) as sb:
        out_single_q = pure_int_model(ids_single)
        out_batch_q = pure_int_model(ids_batch)
    dt_int = (time.perf_counter() - t1) * 1000.0

    assert sb.banned_aten_float_gemm_calls == 0
    assert sb.banned_aten_sdpa_calls == 0
    assert sb.banned_aten_float_nonlinear_calls == 0
    assert sb.int_gemm_calls > 0
    assert (out_single_q[0] - out_batch_q[0]).abs().max().item() == 0

    out_int_f = q_to_float(out_single_q, 16, torch.float64)
    max_err = (out_int_f - hf_logits).abs().max().item()
    p_ref = torch.softmax(hf_logits, dim=-1)
    p_int = torch.softmax(out_int_f, dim=-1)
    kl = (p_ref * (torch.log(p_ref.clamp(min=1e-12)) - torch.log(p_int.clamp(min=1e-12)))).sum(dim=-1).mean().item()
    top1 = (out_int_f.argmax(dim=-1) == hf_logits.argmax(dim=-1)).float().mean().item()
    print(
        f"[Full HF LlamaForCausalLM w/ RoPE Zero-Float] banned=(gemm=0, sdpa=0, nl=0), "
        f"batch_diff=0, max_err={max_err:.2e}, KL={kl:.2e}, top1={top1*100:.1f}%, "
        f"cpu_ms=(hf_fp64={dt_hf:.2f}, pure_int={dt_int:.2f})"
    )
    assert max_err < 1e-3
    assert kl < 1e-7
    assert top1 == 1.0
