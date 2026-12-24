"""
Round-7 Adversarial Audit Regression Gates (G7-01 .. G7-15).
Locks all 15 P1 findings from docs/audit/R7_175d19c_REJECT.md.
"""

import contextlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from allint4.ucmc import auto_kv_budget as kv
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import AllINT4KVLayer, allint4_sdpa_dispatch
import hardware.kernels.fused_triton_w4a16_w8a16 as ft


class TestRound7AuditGates(unittest.TestCase):
    def test_g7_01_auto_kv_checker_strict_validation(self):
        a = kv.compute_deterministic_kv_budget(
            80, 1, kv.FLAGSHIP_KV_SPECS["mla_moe_600b"], 20 * kv.GIB, max_running_reqs=192
        )
        # Forged hbm_bytes=0 + ceiling=88 GiB must be rejected
        mb = dict(a["memory_ledger_bytes"])
        mb["hbm_bytes"] = 0
        mb["safety_ceiling_bytes"] = 88 * kv.GIB
        with self.assertRaises(ValueError):
            kv.check_requested_kv_tokens(dict(a, memory_ledger_bytes=mb), 18_000_000)
        # Contradictory num_requests=0 with positive tokens must be rejected
        with self.assertRaises(ValueError):
            kv.check_requested_kv_tokens(a, 16_000_000, num_requests=0)
        # Negative concurrency must be rejected
        with self.assertRaises(ValueError):
            kv.check_concurrent_kv_workload(a, 131072, -1)

    def test_g7_02_hadamard_pre_rotation_cancellation(self):
        for dt in (torch.float32, torch.bfloat16):
            w = torch.nn.Linear(128, 1, bias=False, dtype=dt)
            with torch.no_grad():
                w.weight.zero_()
                w.weight[:, ::2] = 1.0
            f = ce.UCMCFusedInt4Linear(w, use_hadamard=True)
            x = torch.zeros(1, 128, dtype=dt)
            x[0, 2] = 1.0
            base = f(x).item()
            for exp in (26, 30, 39, 40):
                x2 = x.clone()
                x2[0, 1] = 2.0 ** exp
                x2[0, 3] = -(2.0 ** exp)
                got = f(x2).item()
                self.assertEqual(got, base)

    def test_g7_03_standalone_fused_triton_guard_5group_and_bias(self):
        # Five-group finite cancellation & finite-bias overflow must route to exact fallback on CUDA M=4/5
        w = torch.nn.Linear(640, 1, bias=False, dtype=torch.float32)
        with torch.no_grad():
            w.weight.zero_()
            for i in range(5):
                sc = (2.0 ** 100) if i < 4 else 1.0
                w.weight[0, 128 * i : 128 * i + 2] = torch.tensor([1.0, 7.0]) * sc
        f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
        a, b = 2.0 ** 60, 2.0 ** 60 + 2.0 ** 37
        for dt in (torch.float32, torch.bfloat16):
            for M in (4, 5):
                x = torch.zeros(M, 640, dtype=dt)
                x[:, ::128] = torch.tensor([a, b, -a, -b, 5.0], dtype=dt)
                with (
                    patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
                    patch.object(ft, "HAS_TRITON", True),
                ):
                    y1 = f(x)[0].float().item()
                    y2 = ft.fused_w4a16_linear(x, f.qweight, f.scales)[0].float().item()
                self.assertEqual(y1, 5.0)
                self.assertEqual(y2, 5.0)
        # Finite bias recovery
        w2 = torch.nn.Linear(128, 1, bias=True, dtype=torch.bfloat16)
        with torch.no_grad():
            w2.weight.zero_()
            w2.weight[0, :2] = torch.tensor([1.0, 7.0], dtype=torch.bfloat16) * (2.0 ** 67)
            w2.bias.fill_(-(2.0 ** 127))
        f2 = ce.UCMCFusedInt4Linear(w2, use_hadamard=False)
        for M in (4, 5):
            x = torch.zeros(M, 128, dtype=torch.bfloat16)
            x[:, :2] = torch.tensor([2.0 ** 60, 2.0 ** 58], dtype=torch.bfloat16)
            with (
                patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
                patch.object(ft, "HAS_TRITON", True),
            ):
                y = ft.fused_w4a16_linear(x, f2.qweight, f2.scales, bias=f2.bias)[0].float().item()
            self.assertEqual(y, 7.0 * (2.0 ** 125))

    def test_g7_04_cuda_triton_per_row_independence(self):
        for dt in (torch.float32, torch.bfloat16):
            w = torch.nn.Linear(512, 1, bias=False, dtype=dt)
            with torch.no_grad():
                w.weight.fill_(1.0)
                w.weight[:, 384:] = 0.0
            f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
            for M in (4, 5):
                x = torch.zeros(M, 512, dtype=dt)
                x[0, :384:128] = torch.tensor([2.0 ** 26, 1.0, -(2.0 ** 26)], dtype=dt)
                x2 = x.clone()
                x2[-1, 384] = 2.0 ** 48
                with (
                    patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
                    patch.object(ft, "HAS_TRITON", True),
                ):
                    y1 = f(x)[0].float().item()
                    y2 = f(x2)[0].float().item()
                self.assertEqual(y1, 1.0)
                self.assertEqual(y2, 1.0)

    def test_g7_05_fp16_scale_and_awq_underflow_preserved(self):
        # Counterexample A: FP16 tiny scale
        w = torch.nn.Linear(128, 1, bias=False, dtype=torch.float16)
        with torch.no_grad():
            w.weight.fill_(2.0 ** -23)
        f = ce.UCMCFusedInt4Linear(w, use_hadamard=False)
        for M in (4, 5):
            x = torch.full((M, 128), 8192.0, dtype=torch.float16)
            with (
                patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
                patch.object(ft, "HAS_TRITON", True),
            ):
                y = f(x)[0].float().item()
                yf = ft.fused_w4a16_linear(x, f.qweight, f.scales)[0].float().item()
            self.assertAlmostEqual(y, 0.125, places=4)
            self.assertAlmostEqual(yf, 0.125, places=4)
        # Counterexample B: FP16 AWQ + Hadamard subnormal activation
        w2 = torch.nn.Linear(128, 1, bias=False, dtype=torch.float16)
        with torch.no_grad():
            w2.weight.fill_(1.0 / 16.0)
        for use_h in (True, False):
            f2 = ce.UCMCFusedInt4Linear(w2, awq_scale=torch.full((128,), 1e4), use_hadamard=use_h)
            for M in (4, 5):
                x = torch.full((M, 128), 2.0 ** -16, dtype=torch.float16)
                with (
                    patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
                    patch.object(ft, "HAS_TRITON", True),
                ):
                    y = f2(x)[0].float().item()
                self.assertAlmostEqual(y, 2.0 ** -13, places=6)

    def test_g7_06_negative_past_offset_causal_future_isolation(self):
        for T in (35, 36, 63):
            k, v = torch.zeros(2, 1, 1, T, 32)
            q = torch.zeros(1, 1, T + 1, 32)
            q[..., 16] = 1.0
            k[:, :, 0, 16] = 1.0
            k[:, :, 31, 16] = -100.0
            v[:, :, 0, :] = 1.0
            outs = []
            for flag in (True, False):
                m = torch.ones(T, dtype=torch.bool)
                m[-1] = flag
                y = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=m, is_causal=True, scale=1.0)
                outs.append(y[0, 0, 33, 0].item())
            self.assertEqual(outs[0], outs[1])

    def test_g7_07_custom_mask_proxy_idempotence_and_fail_closed(self):
        for T in (34, 35, 63, 64):
            q, k, v = torch.zeros(3, 1, 1, T, 32)
            q[..., 16] = 1.0
            k[:, :, 0, 16] = 1.0
            k[:, :, 31, 16] = -100.0
            v[:, :, 0, :] = 1.0
            m = torch.ones(T, dtype=torch.bool)
            m[32] = False
            L = AllINT4KVLayer(16)
            kp, vp = L.update(k, v)
            ref = bo.portable_blk32_e5m3_q2p2_sdpa(q[:, :, -1:], k, v, attn_mask=m, scale=1.0)[0, 0, 0, 0].item()
            first = bo.portable_blk32_e5m3_q2p2_sdpa(q[:, :, -1:], kp, vp, attn_mask=m, scale=1.0)[0, 0, 0, 0].item()
            again = bo.portable_blk32_e5m3_q2p2_sdpa(q[:, :, -1:], kp, vp, attn_mask=m, scale=1.0)[0, 0, 0, 0].item()
            self.assertEqual(first, ref)
            self.assertEqual(again, ref)
            L.clear_recent_raw()
            if T % 32 == 0:
                with self.assertRaises(ValueError):
                    bo.portable_blk32_e5m3_q2p2_sdpa(q[:, :, -1:], kp, vp, attn_mask=m, scale=1.0)
            else:
                after_clear = bo.portable_blk32_e5m3_q2p2_sdpa(q[:, :, -1:], kp, vp, attn_mask=m, scale=1.0)[0, 0, 0, 0].item()
                self.assertEqual(after_clear, ref)

    def test_g7_08_tagged_gqa_single_update_proxy(self):
        q, k, v = torch.zeros(3, 1, 1, 33, 32)
        q = q[:, :, :2]
        q[..., 16] = 1.0
        k[:, :, 0, 16] = 1.0
        k[:, :, 31, 16] = -100.0
        v[:, :, 0, :] = 1.0
        u = q.transpose(1, 2).contiguous()
        fold = u.reshape(1, 1, 2, 32).clone()
        fold._allint4_packed_gqa_rep = 2
        L = AllINT4KVLayer(16)
        kp, vp = L.update(k, v)
        ref = bo.portable_blk32_e5m3_q2p2_sdpa(u, k, v, scale=1.0)[0, :, 0, 0]
        got1 = allint4_sdpa_dispatch(fold, kp, vp, scale=1.0)[0, 0, :, 0]
        got2 = allint4_sdpa_dispatch(fold, kp, vp, scale=1.0)[0, 0, :, 0]
        self.assertEqual((ref - got1).abs().max().item(), 0.0)
        self.assertEqual((ref - got2).abs().max().item(), 0.0)

    def test_g7_09_kv_proxy_rejects_unsupported_slices(self):
        k = torch.zeros(1, 2, 1, 32)
        v = k.clone()
        L = AllINT4KVLayer(16)
        kp, vp = L.update(k, v)
        with self.assertRaises(NotImplementedError):
            _ = kp[:, :1, :, :]
        with self.assertRaises(NotImplementedError):
            _ = kp[:, :, :, :16]
        with self.assertRaises(NotImplementedError):
            _ = kp[0]

    def test_g7_10_coldcache_per_sample_independence_and_atomic_overflow_safe(self):
        for dt in (torch.float32, torch.bfloat16):
            for pad in (45, 10):
                c = ce.UCMCSurpriseColdCache(1, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
                x = torch.zeros(2, 2, 48, 32, dtype=dt)
                x[0] = 2.0 ** 125
                m = torch.ones(2, 48, dtype=torch.bool)
                m[1, pad] = False
                c._step_mask_2d_py = m.tolist()
                c._step_has_padding_mask = True
                c.update(x, x, 0)
                self.assertEqual(c.get_seq_length(), 48)
                self.assertEqual(c._stored_len(), 48)
                self.assertTrue(torch.isfinite(c.bg_mean[0]).all())
        # Atomic failure: NaN input must leave cache untouched
        c_err = ce.UCMCSurpriseColdCache(1, 32, torch.device("cpu"), W_ctx=32, M_cold=16)
        x_nan = torch.zeros(1, 2, 48, 32)
        x_nan[0, 0, 10, 0] = float("nan")
        with self.assertRaises(ValueError):
            c_err.update(x_nan, x_nan, 0)
        self.assertEqual(c_err.get_seq_length(), 0)
        self.assertEqual(c_err._stored_len(), 0)

    def test_g7_11_multi_packed_model_rope_dims_isolation(self):
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM
            from allint4.inference import run
        except ImportError:
            return
        vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
        for i in range(3, 128):
            vocab[f"tok{i}"] = i
        tb = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        tb.pre_tokenizer = Whitespace()
        ftok = PreTrainedTokenizerFast(tokenizer_object=tb, unk_token="<unk>", bos_token="<bos>", eos_token="<eos>")
        with tempfile.TemporaryDirectory() as td:
            src = f"{td}/src"
            pk_a = f"{td}/pk_a"
            pk_b = f"{td}/pk_b"
            torch.manual_seed(795)
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=128, hidden_size=256, intermediate_size=512,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
                )
            ).eval().save_pretrained(src)
            ftok.save_pretrained(src)
            subprocess.run([sys.executable, "allint4/inference/convert.py", "--model", src, "--out", pk_a], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([sys.executable, "allint4/inference/convert.py", "--model", src, "--out", pk_b, "--b-kv", "8"], check=True, stdout=subprocess.DEVNULL)
            with torch.no_grad():
                A, ma, _ = run.load_packed_model(pk_a, torch.device("cpu"))
                ids = torch.arange(34)[None]
                y = A(input_ids=ids, use_cache=False).logits.clone()
                B, mb, _ = run.load_packed_model(pk_b, torch.device("cpu"))
                z = A(input_ids=ids, use_cache=False).logits.clone()
                self.assertEqual(ma["auto_rope_dims"], 16)
                self.assertEqual(mb["auto_rope_dims"], 128)
                self.assertEqual((y - z).abs().max().item(), 0.0)

    def test_g7_12_native_launcher_geometry_guards(self):
        # Reject mismatched Hq%Hk!=0 and V head_dim!=D before any native call
        with self.assertRaises(ValueError):
            bo.portable_blk32_e5m3_q2p2_sdpa(torch.zeros(1, 3, 1, 32), torch.zeros(1, 2, 1, 32), torch.zeros(1, 2, 1, 32))
        with self.assertRaises(ValueError):
            bo.portable_blk32_e5m3_q2p2_sdpa(torch.zeros(1, 1, 1, 32), torch.zeros(1, 1, 1, 32), torch.zeros(1, 1, 1, 16))
        # Batch broadcast B_k=1 -> B_q=2 must physically expand K/V before passing to launcher!
        captured = []
        fake = SimpleNamespace(launch_flash_u8_kv_dp4a=lambda *a: captured.append(a))
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda _t: True)),
            patch.object(torch.cuda, "device", lambda *_a: contextlib.nullcontext()),
            patch.object(torch.cuda, "current_stream", lambda *_a: SimpleNamespace(cuda_stream=0)),
            patch.object(bo.BACKEND, "flash_u8_lib", fake),
        ):
            bo.portable_blk32_e5m3_q2p2_sdpa(torch.zeros(2, 1, 1, 32), torch.zeros(1, 1, 1, 32), torch.zeros(1, 1, 1, 32))
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][13], 2)  # B=2 with materialized B=2 k_raw/v_raw

    def test_g7_13_14_15_cuda_flash_abi3_unified_sealed_mblk_vspan(self):
        dec_src = (ROOT / "hardware/kernels/cuda_flash_decode_u8_kv.cu").read_text()
        pre_src = (ROOT / "hardware/kernels/cuda_flash_prefill_u8_kv.cu").read_text()
        # ABI v3 + block-local m_blk P-quantization + alpha/beta merge + vp[0] raw-V init
        self.assertEqual(bo._CUDA_FLASH_U8_ABI_VER, 3)
        self.assertEqual(bo._CUDA_FLASH_PREFILL_U8_ABI_VER, 3)
        self.assertIn("return 3;", dec_src)
        self.assertIn("return 3;", pre_src)
        self.assertNotIn("float mn = 1e30f, mx = -1e30f;", pre_src)
        self.assertIn("float mn = vp[0], mx = vp[0];", pre_src)
        self.assertIn("float p_local =", pre_src)
        self.assertIn("float p_local =", dec_src)


if __name__ == "__main__":
    unittest.main()
