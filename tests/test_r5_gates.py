"""Regression tests locking all 12 Round-5 Independent Grand Audit gates (R5-P1-01 .. R5-P1-12)."""
import contextlib
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from allint4.ucmc import auto_kv_budget as kv
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import AllINT4KVLayer


def _resident_bytes(obj) -> int:
    def walk(x):
        if isinstance(x, torch.Tensor):
            yield x.untyped_storage()
        elif isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, (tuple, list)):
            for v in x:
                yield from walk(v)
    return sum({(s.device, s.data_ptr()): s.nbytes() for s in walk(vars(obj))}.values())


class TestR5AuditGates(unittest.TestCase):
    def test_r5_p1_01_legacy_hybrid_gdn_pool_reaccounting(self):
        spec = kv.FLAGSHIP_KV_SPECS["hybrid_gdn_328b"]
        # Simulate historical 649dfac ledger where mamba_bytes only reserved 160 slots (7.5 GiB) despite max_running_reqs=256
        ledger = kv.compute_deterministic_kv_budget(80, 1, spec, 20 * kv.GIB, max_running_reqs=256)
        mb = dict(ledger["memory_ledger_bytes"])
        delta_4p5 = (256 - 160) * spec.mamba_state_bytes_per_slot
        mb["mamba_bytes"] = float(160 * spec.mamba_state_bytes_per_slot)
        mb["fixed_non_kv_bytes"] -= delta_4p5
        mb.pop("static_cap_bytes", None)
        mb.pop("weights_bytes", None)
        legacy = {**ledger, "memory_ledger_bytes": mb}
        r_pool = kv.check_requested_kv_tokens(legacy, 256 * 6144)
        r_conc = kv.check_concurrent_kv_workload(legacy, 6144, 256)
        r_lens = kv.check_requested_kv_tokens(legacy, request_lengths=[6144] * 256)
        for r in (r_pool, r_conc, r_lens):
            self.assertNotEqual(r["verdict"], "SAFE")
            self.assertAlmostEqual(r["projected_peak_gib"], r_conc["projected_peak_gib"], places=3)

    def test_r5_p1_02_gib_only_legacy_peak_rounding(self):
        # Construct GiB-only legacy ledger (no memory_ledger_bytes) with 3-decimal GiB rounding
        spec = kv.FLAGSHIP_KV_SPECS["mla_moe_600b"]
        ledger = kv.compute_deterministic_kv_budget(80, 1, spec, 20 * kv.GIB, max_running_reqs=192)
        gib_only = {k: v for k, v in ledger.items() if k != "memory_ledger_bytes"}
        # Force the exact 40.262 GiB rounded-down fixed_non_kv_total scenario from d39ddf9
        gib_only["memory_ledger_gib"] = dict(gib_only["memory_ledger_gib"])
        gib_only["memory_ledger_gib"]["fixed_non_kv_total"] = round(
            ledger["memory_ledger_bytes"]["fixed_non_kv_bytes"] / kv.GIB - 0.00049, 3
        )
        n = ledger["safe_max_total_tokens"] + 64
        r_pool = kv.check_requested_kv_tokens(gib_only, n)
        lengths = [131072] * (n // 131072) + ([n % 131072] if (n % 131072) else [])
        r_lens = kv.check_requested_kv_tokens(gib_only, request_lengths=lengths)
        self.assertNotEqual(r_pool["verdict"], "SAFE")
        self.assertNotEqual(r_lens["verdict"], "SAFE")

    def test_r5_p1_03_multi_group_cancellation_no_nan(self):
        with torch.no_grad():
            for dtype in (torch.float32, torch.bfloat16):
                # 2-group exact cancellation [+2^129, -2^129] -> 0
                w = torch.nn.Linear(256, 1, bias=False, dtype=dtype)
                w.weight.fill_(1.0)
                x = torch.full((1, 256), 2.0 ** 122, dtype=dtype)
                x[:, 128:] *= -1
                for had in (True, False):
                    f = ce.UCMCFusedInt4Linear(w, use_hadamard=had)
                    y1 = f(x)
                    with patch.object(ce, "fused_w4a16_linear", None):
                        y2 = f(x)
                    self.assertTrue(torch.isfinite(y1).all().item())
                    self.assertTrue(torch.isfinite(y2).all().item())
                    self.assertEqual(y1.item(), 0.0)
                    self.assertEqual(y2.item(), 0.0)
                # 3-group non-adjacent cancellation with finite residual: [+2^129, +5.0, -2^129] -> +5.0
                w3 = torch.nn.Linear(384, 1, bias=False, dtype=dtype)
                w3.weight.fill_(1.0)
                x3 = torch.zeros(1, 384, dtype=dtype)
                x3[:, :128] = 2.0 ** 122
                x3[:, 128] = 5.0
                x3[:, 256:] = -(2.0 ** 122)
                f3 = ce.UCMCFusedInt4Linear(w3, use_hadamard=False)
                y3 = f3(x3)
                self.assertTrue(torch.isfinite(y3).all().item())
                self.assertAlmostEqual(y3.item(), 5.0, delta=0.1)

    def test_r5_p1_04_awq_prescaled_before_inv_awq(self):
        with torch.no_grad():
            for dtype in (torch.float32, torch.bfloat16):
                s = torch.full((128,), 1e-4)
                x = torch.full((1, 128), 2.0 ** 125, dtype=dtype)
                for w_val, expected in ((2.0 ** -12, 2.0 ** 120), (0.0, 0.0)):
                    w = torch.nn.Linear(128, 1, bias=False, dtype=dtype)
                    w.weight.fill_(w_val)
                    for had in (True, False):
                        f = ce.UCMCFusedInt4Linear(w, awq_scale=s, use_hadamard=had)
                        y1 = f(x)
                        with patch.object(ce, "fused_w4a16_linear", None):
                            y2 = f(x)
                        self.assertTrue(torch.isfinite(y1).all().item())
                        self.assertTrue(torch.isfinite(y2).all().item())
                        if expected == 0.0:
                            self.assertEqual(y1.item(), 0.0)
                            self.assertEqual(y2.item(), 0.0)
                        else:
                            self.assertAlmostEqual(y1.item() / expected, 1.0, delta=0.25)
                            self.assertAlmostEqual(y2.item() / expected, 1.0, delta=0.25)

    def test_r5_p1_05_bf16_sample_independence(self):
        with torch.no_grad():
            dt = torch.bfloat16
            w = torch.nn.Linear(256, 1, bias=False, dtype=dt)
            w.weight[:, :128] = 2.0 ** 125
            w.weight[:, 128:] = 0
            f = ce.UCMCFusedInt4Linear(w)
            x = torch.zeros(2, 256, dtype=dt)
            x[0, 0] = 2.0 ** -131
            y_a = f(x)
            x[1, 128] = 2.0 ** 115
            y_b = f(x)
            self.assertEqual(y_a[0, 0].item(), y_b[0, 0].item())
            self.assertAlmostEqual(y_a[0, 0].item(), w(x)[0, 0].item(), delta=0.002)

    def test_r5_p1_06_broadcast_mask_equivalence(self):
        q, k, v = torch.zeros(3, 2, 2, 34, 32)
        q[..., 16] = 1
        k[:, :, 0, 16] = 1
        k[:, :, 31, 16] = -100
        v[:, :, 0, :] = 1
        # Mk==1 batch independence
        m = torch.ones(2, 1, 1, 1, dtype=torch.bool)
        a = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m, scale=1)
        m[1, 0, 0, 0] = False
        b = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m, scale=1)
        self.assertEqual(a[0, 0, 32, 0].item(), b[0, 0, 32, 0].item())
        # Mk==1 head independence
        mh = torch.ones(1, 2, 1, 1, dtype=torch.bool)
        ah = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=mh, scale=1)
        mh[0, 1, 0, 0] = False
        bh = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=mh, scale=1)
        self.assertEqual(ah[0, 0, 32, 0].item(), bh[0, 0, 32, 0].item())
        # 1D..4D prefix mask broadcast equivalence (bool and float 0/-inf)
        m1 = torch.ones(34, dtype=torch.bool)
        m1[-1] = False
        ref_b = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m1.expand(2, 2, 34, 34), scale=1)
        for cand in (m1, m1[None], m1[None, None], m1[None, None, None]):
            out = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=cand, scale=1)
            self.assertTrue(torch.equal(out, ref_b))
        mf = torch.where(m1, torch.zeros(()), torch.full((), float("-inf")))
        ref_f = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=mf.expand(2, 2, 34, 34), scale=1)
        self.assertTrue(torch.equal(bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=mf, scale=1), ref_f))

    def test_r5_p1_07_and_09_cuda_dispatch_guards(self):
        captured = []
        lib = types.SimpleNamespace(
            launch_flash_u8_kv_dp4a=lambda *args: captured.append(args),
            launch_flash_prefill_u8_kv_mma=lambda *args: captured.append(args),
        )
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch.object(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(cuda_stream=0)),
            patch.object(torch.cuda, "device", contextlib.nullcontext),
            patch.object(bo.BACKEND, "flash_u8_lib", lib),
            patch.object(bo.BACKEND, "flash_prefill_u8_lib", lib),
        ):
            # R5-P1-07: Non-4-aligned valid even rd (2, 6, 14) must fall back to portable (never enter DP4A!)
            for rd in (2, 6, 10, 14):
                captured.clear()
                q = torch.zeros(1, 1, 1, 32)
                k = torch.zeros(1, 1, 33, 32)
                v = torch.zeros_like(k)
                bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, rope_dims=rd, scale=1.0, is_causal=True)
                self.assertEqual(len(captured), 0, f"rd={rd} entered CUDA Flash despite rd%4!=0")
            # R5-P1-09: Future V crossing 65504 (-8 vs -131072) must NOT flip CUDA Flash dispatch!
            dispatches = []
            for future in (-8.0, -131072.0):
                captured.clear()
                q = torch.zeros(1, 1, 2, 32)
                k, v = torch.zeros(2, 1, 1, 32, 32)
                v[:, :, 31, 1] = future
                bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, rope_dims=16, scale=1.0, is_causal=True)
                dispatches.append(len(captured))
            self.assertEqual(dispatches, [1, 1])

    def test_r5_p1_10_and_11_coldcache_storage_and_4d_mask(self):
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
                # R5-P1-10: Exact resident storage parity (zero retained quadratic mask!) across T=64, 512, 1024
                for n in (64, 512, 1024):
                    cache = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
                    ids = torch.arange(n)[None] % 128
                    mask = torch.ones(1, n, dtype=torch.bool)
                    mask[0, 0] = False
                    model(input_ids=ids, attention_mask=mask, cache=cache, use_cache=True)
                    self.assertEqual(cache.total_cache_bytes(), _resident_bytes(cache))
                    self.assertEqual(cache.total_cache_bytes(), 45184)
                # R5-P1-11: 4D padding mask isolation across prefill + decode steps
                def eval_4d(pad_tok):
                    cache = ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
                    outs = []
                    for start, length in ((0, 48), (48, 1), (49, 1)):
                        ids = torch.arange(start, start + length)[None] % 128
                        if start == 0:
                            ids[0, 10] = pad_tok
                        valid = torch.ones(1, start + length, dtype=torch.bool)
                        valid[0, 10] = False
                        causal = torch.ones(length, start + length, dtype=torch.bool).tril(start)
                        mask4 = valid[:, None, None, :] & causal
                        outs.append(model(input_ids=ids, attention_mask=mask4, cache=cache, use_cache=True).logits[0, -1])
                    return torch.stack(outs)
                diff = (eval_4d(0) - eval_4d(7)).abs().max().item()
                self.assertEqual(diff, 0.0)

    def test_r5_p1_12_plain_multiquery_not_misclassified_as_gqa(self):
        q, k, v = torch.zeros(3, 1, 1, 33, 32)
        q = q[:, :, :2]
        q[..., 16] = 1
        k[:, :, 0, 16] = 1
        k[:, :, 31, 16] = -100
        v[:, :, 0, :] = 1
        layer = AllINT4KVLayer()
        layer.update(k[:, :, :32], v[:, :, :32])
        pair = layer.update(k[:, :, 32:], v[:, :, 32:])
        for m in (None, torch.ones(33, dtype=torch.bool), torch.ones(1, 33, dtype=torch.bool),
                  torch.ones(1, 1, 33, dtype=torch.bool), torch.ones(1, 1, 1, 33, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                F.scaled_dot_product_attention(q, *pair, attn_mask=m, scale=1, is_causal=False)


if __name__ == "__main__":
    unittest.main()
