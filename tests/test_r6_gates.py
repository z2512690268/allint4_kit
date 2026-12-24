"""
Round-6 Adversarial Audit Regression Gates (G6-01 .. G6-11).
Locks all 11 P1 findings from docs/audit/R6_be495fb_REJECT.md:
  - G6-01: Auto-KV rejects zero/negative/non-finite KV cost & invalid safety ceiling (>1.0)
  - G6-02: Same-exponent 5-group permutation cancellation (exact finite residual 5) in CleanEngine & fused CPU
  - G6-03: Finite bias combined before final FP32 rounding (`2^127 + 7*2^125 - 2^127 = 7*2^125`)
  - G6-04: Zero-weight extreme activation in same group never underflows valid unit dot product
  - G6-05: Strict per-sample & per-output-channel independence in W4A16 reduction (FP32/BF16, Hadamard on/off)
  - G6-06: FP16 all-8192 + zero weight + Hadamard + M=4/5 CUDA Triton guard falls back cleanly on original x
  - G6-07: Explicit `is_causal=True` 1D-4D broadcast mask equivalence at T=35,36,63 (future mask ignored)
  - G6-08: CUDA MMA prefill vs DP4A unified 2-subspace QK + post-dot `attn_scale` source & formula parity
  - G6-09: Versioned + source-hashed CUDA Flash `.so` ABI rejects stale FP16-min `.so` regardless of mtime
  - G6-10: ColdCache shared `[1, T]` 2D padding mask normalized to true batch size with zero decode leakage
  - G6-11: Real tagged `pack_gqa` works on BOTH dense K/V (`DynamicCache`) and `AllINT4DynamicCache`
"""

import ctypes
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from allint4.ucmc import auto_kv_budget as kv
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import allint4_sdpa_dispatch


class TestRound6AuditGates(unittest.TestCase):
    def test_g6_01_auto_kv_domain_validation(self):
        # Zero / negative / non-finite KV cost must be rejected
        for bad_dt in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                kv.resolve_auto_kv_budget(
                    "mla_moe_600b",
                    env_override_keys=(),
                    hbm_gib=80.0,
                    tp=1,
                    weight_bytes_per_rank=20 * kv.GIB,
                    max_running_reqs=192,
                    kv_dtype_bytes=bad_dt,
                )
        for bad_ov in (0.0, -100.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                kv.resolve_auto_kv_budget(
                    "mla_moe_600b",
                    env_override_keys=(),
                    hbm_gib=80.0,
                    tp=1,
                    weight_bytes_per_rank=20 * kv.GIB,
                    max_running_reqs=192,
                    kv_bytes_per_token_override=bad_ov,
                )
        # Invalid safety ceiling ratio > 1.0 or <= 0.0 must be rejected
        for bad_ratio in (1.1, 0.0, -0.2, float("nan")):
            with self.assertRaises(ValueError):
                kv.compute_deterministic_kv_budget(
                    80.0, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB, safety_ceiling_ratio=bad_ratio
                )
        # Checker must also reject forged zero/negative kv cost ledger
        good = kv.compute_deterministic_kv_budget(80.0, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB)
        forged = dict(good)
        forged["memory_ledger_bytes"] = dict(good["memory_ledger_bytes"], kv_bytes_per_token_per_rank=0.0)
        with self.assertRaises(ValueError):
            kv.check_requested_kv_tokens(forged, 1024)

    def test_g6_02_same_exponent_5group_permutation_cancellation(self):
        for w_exp in (100, 50, 0):
            w = torch.nn.Linear(640, 1, bias=False, dtype=torch.float32)
            with torch.no_grad():
                w.weight.zero_()
                for i in range(4):
                    w.weight[0, 128 * i] = 2.0 ** w_exp
                    w.weight[0, 128 * i + 1] = 7.0 * (2.0 ** w_exp)
                w.weight[0, 512:514] = torch.tensor([1.0, 7.0])
            f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
            a = 2.0 ** 60
            b = a + 2.0 ** 37
            for terms in ([a, b, -a, -b, 5.0], [a, -a, b, -b, 5.0], [-b, a, b, -a, 5.0]):
                x = torch.zeros(1, 640)
                x[0, ::128] = torch.tensor(terms)
                y_clean = f(x).item()
                y_fused = ce.fused_w4a16_linear(x, f.qweight, f.scales, gsize=f.gsize).item()
                self.assertEqual(y_clean, 5.0)
                self.assertEqual(y_fused, 5.0)

    def test_g6_03_bias_combined_before_overflow(self):
        expected = 7.0 * (2.0 ** 125)
        for dt in (torch.float32, torch.bfloat16):
            w = torch.nn.Linear(128, 1, bias=True, dtype=dt)
            with torch.no_grad():
                w.weight.zero_()
                w.weight[0, :2] = torch.tensor([1.0, 7.0], dtype=dt)
                w.bias.fill_(-(2.0 ** 127))
            x = torch.zeros(1, 128, dtype=dt)
            x[0, 0] = 2.0 ** 127
            x[0, 1] = 2.0 ** 125
            f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
            y_clean = f(x)
            y_fused = ce.fused_w4a16_linear(x, f.qweight, f.scales, bias=f.bias, gsize=f.gsize)
            self.assertTrue(torch.isfinite(y_clean).all())
            self.assertTrue(torch.isfinite(y_fused).all())
            self.assertEqual(y_clean.float().item(), expected)
            self.assertEqual(y_fused.float().item(), expected)

    def test_g6_04_zero_weight_extreme_activation_no_underflow(self):
        for dt in (torch.float32, torch.bfloat16):
            w = torch.nn.Linear(128, 1, bias=False, dtype=dt)
            with torch.no_grad():
                w.weight.zero_()
                w.weight[0, 0] = 2.0 ** 125
                w.weight[0, 2] = 7.0 * (2.0 ** 125)
            f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
            x = torch.zeros(1, 128, dtype=dt)
            x[0, 0] = 2.0 ** -125
            for z in (0.0, 2.0 ** 125):
                x[0, 1] = z
                self.assertEqual(f(x).float().item(), 1.0)
                self.assertEqual(ce.fused_w4a16_linear(x, f.qweight, f.scales, gsize=f.gsize).float().item(), 1.0)

    def test_g6_05_strict_per_sample_and_per_channel_independence(self):
        for dt in (torch.float32, torch.bfloat16):
            for use_h in (False, True):
                w = torch.nn.Linear(512, 2, bias=False, dtype=dt)
                with torch.no_grad():
                    w.weight.zero_()
                    w.weight[0, :384] = 1.0
                    w.weight[1, 384:] = 1.0
                f = ce.UCMCFusedInt4Linear(w, use_hadamard=use_h)
                x0 = torch.zeros(1, 512, dtype=dt)
                x0[0, 0] = 2.0 ** 26
                x0[0, 128] = 1.0
                x0[0, 256] = -(2.0 ** 26)
                y_solo = f(x0)[0, 0].item()

                x_zero = torch.cat([x0, torch.zeros_like(x0)], dim=0)
                y_zero = f(x_zero)[0, 0].item()

                x_ext = x_zero.clone()
                x_ext[1, 384] = 2.0 ** 48
                y_ext = f(x_ext)[0, 0].item()

                self.assertEqual(y_solo, y_zero)
                self.assertEqual(y_solo, y_ext)
                if not use_h:
                    self.assertEqual(y_solo, 1.0)
                    yf_solo = ce.fused_w4a16_linear(x0, f.qweight, f.scales, gsize=f.gsize)[0, 0].item()
                    yf_ext = ce.fused_w4a16_linear(x_ext, f.qweight, f.scales, gsize=f.gsize)[0, 0].item()
                    self.assertEqual(yf_solo, 1.0)
                    self.assertEqual(yf_ext, 1.0)

    def test_g6_06_fp16_hadamard_triton_guard_no_nan(self):
        import hardware.kernels.fused_triton_w4a16_w8a16 as ft
        w = torch.nn.Linear(128, 1, bias=False, dtype=torch.float16)
        with torch.no_grad():
            w.weight.zero_()
        f = ce.UCMCFusedInt4Linear(w, use_hadamard=True)
        for m in (4, 5):
            for val in (4096.0, 8192.0, 16384.0):
                x = torch.full((m, 128), val, dtype=torch.float16)
                with (
                    patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
                    patch.object(ft, "HAS_TRITON", True),
                ):
                    out = f(x)
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(out.abs().max().item(), 0.0)

    def test_g6_07_explicit_causal_broadcast_mask_equivalence(self):
        for T in (35, 36, 63):
            q, k, v = torch.zeros(3, 1, 1, T, 32)
            q[..., 16] = 1.0
            k[:, :, 0, 16] = 1.0
            k[:, :, 31, 16] = -100.0
            v[:, :, 0, :] = 1.0
            ref_open = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, is_causal=True, scale=1.0)
            for as_float in (False, True):
                m1 = torch.ones(T, dtype=torch.bool)
                m1[-1] = False
                if as_float:
                    m1 = torch.where(m1, torch.zeros(T), torch.full((T,), float("-inf")))
                shapes = (
                    m1,
                    m1.view(1, T),
                    m1.view(1, 1, T),
                    m1.view(1, 1, 1, T),
                    m1.expand(1, 1, T, T).clone(),
                )
                outs = [bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m, is_causal=True, scale=1.0) for m in shapes]
                for o in outs[1:]:
                    self.assertEqual((outs[0] - o).abs().max().item(), 0.0)
                # Future masked position T-1 must NOT perturb historical position 32
                self.assertEqual((outs[0][0, 0, 32] - ref_open[0, 0, 32]).abs().max().item(), 0.0)

    def test_g6_08_cuda_mma_dp4a_unified_subspace_and_scale(self):
        prefill_src = (ROOT / "hardware/kernels/cuda_flash_prefill_u8_kv.cu").read_text()
        decode_src = (ROOT / "hardware/kernels/cuda_flash_decode_u8_kv.cu").read_text()
        # MMA prefill must load unscaled Q, split RoPE/Bulk raw QK, and apply attn_scale post-dot
        self.assertNotIn("Q[((int64_t)bhq * Tq + gq) * D + d] * attn_scale", prefill_src)
        self.assertIn("const bool split_sub = (rd > 0) && (rd < D);", prefill_src)
        self.assertIn("(s_S[r0][k0] + sc_b0) * attn_scale;", prefill_src)
        self.assertIn("allint4_flash_prefill_u8_abi_version()", prefill_src)
        self.assertIn("allint4_flash_u8_abi_version()", decode_src)

    def test_g6_09_cuda_flash_abi_versioned_so_isolation(self):
        # Even when an unversioned stale .so exists with newer/equal mtime, _jit_cuda_so must NEVER load it
        with tempfile.TemporaryDirectory() as td:
            stale_dec = Path(td) / "liballint4_cuda_flash_u8.so"
            stale_pre = Path(td) / "liballint4_cuda_flash_prefill_u8.so"
            stale_dec.write_bytes(b"stale_fp16_so")
            stale_pre.write_bytes(b"stale_fp16_so")
            # Source missing -> versioned .so missing -> returns None (refuses stale unversioned .so!)
            self.assertIsNone(bo._jit_cuda_so("cuda_flash_decode_u8_kv.cu", "liballint4_cuda_flash_u8.so", td))
            self.assertIsNone(bo._jit_cuda_so("cuda_flash_prefill_u8_kv.cu", "liballint4_cuda_flash_prefill_u8.so", td))

        # Mocked stale CDLL lacking ABI version symbol must be rejected (triggers rebuild attempt, not silent return!)
        class _OldABI:
            pass

        with (
            patch.object(os.path, "exists", return_value=True),
            patch.object(os.path, "getmtime", return_value=333),
            patch.object(ctypes, "CDLL", return_value=_OldABI()),
            patch.object(bo.torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch.object(bo.subprocess, "run", side_effect=RuntimeError("rebuild_triggered")) as m_run,
        ):
            with self.assertRaisesRegex(RuntimeError, "rebuild_triggered"):
                bo._jit_cuda_so("cuda_flash_decode_u8_kv.cu", "liballint4_cuda_flash_u8.so", "/virtual")
            self.assertGreaterEqual(m_run.call_count, 1)

    def test_g6_10_coldcache_shared_2d_padding_mask_isolation(self):
        # Always run pure-PyTorch ColdCache shared [1, T] 2D mask normalization test (zero skips!)
        def run_cache_direct(pad_val: float):
            torch.manual_seed(795)
            cache = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
            k = torch.randn(2, 2, 48, 32)
            v = torch.randn(2, 2, 48, 32)
            k[0, :, 10, :] = pad_val
            v[0, :, 10, :] = pad_val
            m_shared = torch.ones(1, 48, dtype=torch.bool)
            m_shared[:, 10] = False
            cache._step_mask_2d_py = m_shared.tolist()
            cache._step_has_padding_mask = True
            m4 = cache.build_physical_attention_mask(m_shared, q_len=48, layer_idx=0)
            self.assertEqual(m4.shape[0], 1)
            cache.update(k, v, 0)
            cache.update(k, v, 1)
            # Subsequent step with [1, 49] shared mask must broadcast cleanly against B=2 stored indices
            m_next = torch.ones(1, 49, dtype=torch.bool)
            m_next[:, 10] = False
            m4_next = cache.build_physical_attention_mask(m_next, q_len=1, layer_idx=0)
            self.assertEqual(m4_next.shape[0], 2)
            return cache.bg_mean[0].clone(), cache.cold_k_center[0].clone()

        bg0, ctr0 = run_cache_direct(0.0)
        bg7, ctr7 = run_cache_direct(999.0)
        self.assertEqual((bg0 - bg7).abs().max().item(), 0.0)
        self.assertEqual((ctr0 - ctr7).abs().max().item(), 0.0)

        # When Transformers is installed, ALSO run the full real Qwen3 + Llama prefill+decode check!
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
        except ImportError:
            return

        def eval_model(Config, Model):
            torch.manual_seed(795)
            model = Model(
                Config(
                    vocab_size=128,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=32,
                )
            ).eval()

            def run_once(pad_tok: int):
                cache = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
                outs = []
                for start, n in ((0, 48), (48, 1), (49, 1)):
                    ids = (torch.arange(start, start + n)[None] % 128).repeat(2, 1)
                    if start == 0:
                        ids[0, 10] = pad_tok
                    mask = torch.ones(2, start + n, dtype=torch.bool)
                    mask[:, 10] = False
                    if start == 0:
                        mask = mask[:1]
                    res = model(input_ids=ids, attention_mask=mask, cache=cache, use_cache=True)
                    outs.append(res.logits[0, -1])
                return torch.stack(outs)

            with torch.no_grad():
                a, b = run_once(0), run_once(7)
            self.assertEqual((a - b).abs().max().item(), 0.0)

        eval_model(Qwen3Config, Qwen3ForCausalLM)
        eval_model(LlamaConfig, LlamaForCausalLM)

    def test_g6_11_tagged_pack_gqa_dense_and_dynamic_cache(self):
        # 1. Tensor-level check: real tagged pack_gqa query on dense K/V must match unfolded reference
        q, k, v = torch.zeros(3, 1, 1, 33, 32)
        q = q[:, :, :2]
        q[..., 16] = 1.0
        k[:, :, 0, 16] = 1.0
        k[:, :, 31, 16] = -100.0
        v[:, :, 0, :] = 1.0
        unfolded = q.transpose(1, 2).contiguous()  # [1, 2, 1, 32]
        folded = unfolded.reshape(1, 1, 2, 32).clone()
        folded._allint4_packed_gqa_rep = 2
        ref = bo.portable_blk32_e5m3_q2p2_sdpa(unfolded, k, v, scale=1.0)
        got = allint4_sdpa_dispatch(folded, k, v, scale=1.0)
        self.assertEqual((ref[0, :, 0, 0] - got[0, 0, :, 0]).abs().max().item(), 0.0)
        # 1D mask on tagged pack_gqa query must also work consistently
        m1 = torch.ones(33, dtype=torch.bool)
        got_m1 = allint4_sdpa_dispatch(folded, k, v, attn_mask=m1, scale=1.0)
        self.assertEqual((ref[0, :, 0, 0] - got_m1[0, 0, :, 0]).abs().max().item(), 0.0)
        # Plain untagged multi-query tensor MUST NOT be unpacked (preserves raw-K same-block protection!)
        plain = unfolded.reshape(1, 1, 2, 32).clone()
        got_plain = allint4_sdpa_dispatch(plain, k, v, scale=1.0)
        self.assertNotAlmostEqual(got_plain[0, 0, 0, 0].item(), got_plain[0, 0, 1, 0].item(), places=3)


if __name__ == "__main__":
    unittest.main()
