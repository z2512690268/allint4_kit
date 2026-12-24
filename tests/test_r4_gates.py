"""Regression tests locking all 11 Round-4 Independent Grand Audit gates (R4-P1-01 .. R4-P1-11)."""
import contextlib
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from allint4.ucmc import auto_kv_budget as kv
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import (
    AllINT4DynamicCache,
    AllINT4KVLayer,
    allint4_sdpa_dispatch,
    compute_kv_sealed_bits_per_scalar,
    compute_kv_sealed_block_bytes,
)


class TestR4AuditGates(unittest.TestCase):
    def test_r4_p1_01_legacy_ledger_static_cap(self):
        # Legacy ledger missing `static_cap_bytes` & `weights_bytes` in `memory_ledger_bytes`
        spec = kv.ModelKVSpec("audit", "gqa", 32, 32, 4096, 32, 128)
        ledger = kv.compute_deterministic_kv_budget(
            192, 1, spec, 3914072064.0, max_ctx_len=131072, max_running_reqs=5
        )
        legacy = {
            **ledger,
            "memory_ledger_bytes": {
                k: v for k, v in ledger["memory_ledger_bytes"].items()
                if k not in ("static_cap_bytes", "weights_bytes", "static_pad_bytes", "projected_static_bytes")
            },
        }
        res_new = kv.check_concurrent_kv_workload(ledger, 131072, 5)
        res_old = kv.check_concurrent_kv_workload(legacy, 131072, 5)
        self.assertEqual(res_new["verdict"], "OOM_RISK")
        self.assertEqual(res_old["verdict"], "OOM_RISK")
        # Minimal legacy ledger without weights_incl_skip_layers must fail closed (never SAFE)
        minimal = {
            "kv_bytes_per_token_per_rank": 100.0,
            "safety_ceiling_gib": 100.0,
            "hbm_gib": 120.0,
            "memory_ledger_gib": {"fixed_non_kv_total": 10.0},
        }
        self.assertEqual(kv.check_requested_kv_tokens(minimal, 1000)["verdict"], "UNVERIFIED_LEGACY_LEDGER")

    def test_r4_p1_02_swa_spec_consistency(self):
        spec = kv.ModelKVSpec(
            "mix", "gqa", 32, 16, 4096, 8, 128,
            sliding_window=4096, swa_bytes_per_token_per_rank=32768.0,
        )
        ledger = kv.compute_deterministic_kv_budget(
            80, 1, spec, 20 * kv.GIB, max_ctx_len=131072, max_running_reqs=32
        )
        self.assertEqual(ledger["memory_ledger_bytes"]["swa_bytes"], 32 * 4096 * 32768)
        n = 32 * 45632
        r1 = kv.check_requested_kv_tokens(ledger, n)
        r2 = kv.check_concurrent_kv_workload(ledger, 45632, 32)
        r3 = kv.check_requested_kv_tokens(ledger, request_lengths=[45632] * 32)
        self.assertEqual(r1["verdict"], r2["verdict"])
        self.assertEqual(r2["verdict"], r3["verdict"])
        self.assertEqual(r1["projected_static_gib"], r2["projected_static_gib"])
        self.assertEqual(r1["projected_peak_gib"], r2["projected_peak_gib"])

    def test_r4_p1_03_and_04_bidirectional_extreme_range(self):
        with torch.no_grad():
            for dtype in (torch.float32, torch.bfloat16):
                # Large activation x=2^122, small weight 1/128
                w = torch.nn.Linear(128, 1, bias=False, dtype=dtype)
                w.weight.fill_(1.0 / 128)
                f = ce.UCMCFusedInt4Linear(w)
                x = torch.full((1, 128), 2.0 ** 122, dtype=dtype)
                y = f(x)
                with patch.object(ce, "fused_w4a16_linear", None):
                    y_alt = f(x)
                self.assertTrue(torch.isfinite(y).all().item())
                self.assertTrue(torch.isfinite(y_alt).all().item())
                self.assertAlmostEqual(y.item() / (2.0 ** 122), 1.0, delta=0.05)
                self.assertAlmostEqual(y_alt.item() / (2.0 ** 122), 1.0, delta=0.05)
            # M=4 and M=5 zero-input finiteness for BF16 2^125 and FP16 8192
            for dtype, A in ((torch.bfloat16, 2.0 ** 125), (torch.float16, 8192.0)):
                w = torch.nn.Linear(128, 1, bias=False, dtype=dtype)
                w.weight.fill_(A)
                f = ce.UCMCFusedInt4Linear(w)
                for M in (4, 5):
                    y = f(torch.zeros(M, 128, dtype=dtype))
                    self.assertTrue(torch.isfinite(y).all().item())
                    self.assertTrue((y == 0).all().item())

    def test_r4_p1_05_direct_awq_finiteness_guard(self):
        A = 2.0 ** 125
        with torch.no_grad():
            for dtype in (torch.float32, torch.bfloat16):
                w = torch.nn.Linear(4, 1, bias=False, dtype=dtype)
                w.weight.copy_(torch.tensor([[0.0, A, A, A]]))
                s = torch.tensor([1e-4, 1.0, 1.0, 1.0])
                with self.assertRaises(ValueError):
                    ce.UCMCFusedInt4Linear(w, awq_scale=s)

    def test_r4_p1_06_3d_mask_canonical_broadcast(self):
        q, k, v = torch.zeros(3, 2, 2, 34, 32)
        q[..., 16] = 1
        k[:, :, 0, 16] = 1
        k[:, :, 31, 16] = -100
        v[:, :, 0, :] = 1
        m = torch.ones(2, 34, 34, dtype=torch.bool).tril()
        m[1, 32, 0] = True
        a1 = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m, scale=1)
        b1 = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m[None], scale=1)
        self.assertTrue(torch.equal(a1, b1))
        m[1, 32, 0] = False
        a2 = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m, scale=1)
        self.assertEqual(a1[1, 0, 32, 0].item(), a2[1, 0, 32, 0].item())

        m2 = torch.ones(2, 34, 34, dtype=torch.bool).tril()
        m2[1, 32, 31] = False
        k[:, :, 31, 16] = 0.0
        c1 = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m2, scale=1)
        k[:, :, 31, 16] = -100.0
        c2 = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m2, scale=1)
        self.assertEqual(c1[0, 1, 32, 0].item(), c2[0, 1, 32, 0].item())

    def test_r4_p1_07_cuda_flash_raw_tail_coverage(self):
        captured = []
        lib = types.SimpleNamespace(
            launch_flash_u8_kv_dp4a=lambda *args: captured.append(args[13:-1]),
            launch_flash_prefill_u8_kv_mma=lambda *args: captured.append(args[13:-1]),
        )
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(cuda_stream=0)),
            patch.object(torch.cuda, "device", contextlib.nullcontext),
            patch.object(bo.BACKEND, "flash_u8_lib", lib),
            patch.object(bo.BACKEND, "flash_prefill_u8_lib", lib),
        ):
            for tk_len in (31, 32, 33, 63, 64, 65):
                for tq_len in (1, tk_len):
                    captured.clear()
                    kk = torch.zeros(1, 1, tk_len, 32)
                    vv = torch.zeros_like(kk)
                    vv[:, :, -1] = float(tk_len)
                    qq = torch.zeros(1, 1, tq_len, 32)
                    bo.portable_blk32_e5m3_q2p2_sdpa(qq, kk, vv, scale=1.0, is_causal=True)
                    self.assertEqual(len(captured), 1)
                    _, _, _, _, nb, raw_start, t_raw, total_tk, _, _, _, _, _ = captured[0]
                    if nb * 32 < total_tk:
                        self.assertLessEqual(raw_start, nb * 32)
                        self.assertGreaterEqual(raw_start + t_raw, total_tk)

    def test_r4_p1_08_exact_kv_bits_across_head_dims(self):
        for d in (32, 64, 128, 256):
            for rd in (16, 64):
                layer = AllINT4KVLayer(rope_dims=rd)
                kk = torch.zeros(1, 1, 32, d, dtype=torch.bfloat16)
                layer.update(kk, kk.clone())
                layer.clear_recent_raw()
                nbytes = layer.physical_storage_bytes()
                bits = nbytes * 8 / (2 * 32 * d)
                self.assertEqual(nbytes, compute_kv_sealed_block_bytes(d, rd))
                self.assertEqual(bits, compute_kv_sealed_bits_per_scalar(d, rd))

    def test_r4_p1_10_coldcache_padding_mask_after_eviction(self):
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
        except Exception:
            self.skipTest("transformers not available")
        with torch.no_grad():
            for C, L in ((Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
                torch.manual_seed(795)
                model = L(C(
                    vocab_size=128, hidden_size=128, intermediate_size=256,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                )).eval()
                def eval_pad(pad_token, pad_idx):
                    cache = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
                    outs = []
                    for start, n in ((0, 64), (64, 1), (65, 1)):
                        ids = torch.arange(start, start + n)[None]
                        if start <= pad_idx < start + n:
                            ids[0, pad_idx - start] = pad_token
                        mask = torch.ones(1, start + n, dtype=torch.long)
                        mask[0, pad_idx] = 0
                        outs.append(model(input_ids=ids, attention_mask=mask, cache=cache, use_cache=True).logits[0, -1])
                    return torch.stack(outs)
                for pidx in (0, 10, 50):
                    diff = (eval_pad(0, pidx) - eval_pad(7, pidx)).abs().max().item()
                    self.assertEqual(diff, 0.0)

    def test_r4_p1_11_unified_sdpa_dispatch_gqa_and_dropout(self):
        with self.assertRaises(ValueError):
            allint4_sdpa_dispatch(
                torch.zeros(1, 2, 4, 32), torch.zeros(1, 2, 4, 32), torch.zeros(1, 2, 4, 32), dropout_p=0.5
            )
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
        except Exception:
            self.skipTest("transformers not available")
        orig = F.scaled_dot_product_attention
        try:
            F.scaled_dot_product_attention = lambda q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False: allint4_sdpa_dispatch(
                q, k, v, rope_dims=16, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
            )
            with torch.no_grad():
                for C, L in ((Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
                    torch.manual_seed(795)
                    model = L(C(
                        vocab_size=128, hidden_size=128, intermediate_size=256,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                    )).eval()
                    for n in (31, 32, 33, 63, 64):
                        cache = AllINT4DynamicCache()
                        model(input_ids=torch.arange(n)[None], cache=cache, use_cache=True)
                        mask = torch.ones(1, 1, 1, n + 1, dtype=torch.bool)
                        out = model(input_ids=torch.tensor([[91]]), cache=cache, use_cache=True, attention_mask=mask)
                        self.assertTrue(torch.isfinite(out.logits).all().item())
        finally:
            F.scaled_dot_product_attention = orig


if __name__ == "__main__":
    unittest.main()
