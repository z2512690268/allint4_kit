#!/usr/bin/env python3
"""PyTorch unit tests for kept core & inference modules:
  - zero_magic_slicing.py (tau*(K), H_128, Slice-Major INT4, FP64 0-bit exact matmul)
  - orthfisher_e8m0_adamw.py (0-float-bit E8M0 states + 2-step Newton-Schulz)
  - allint4/inference/kv_cache.py & backend_ops.py (compact storage, mask isolation, prefill/decode parity)
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "allint4" / "core"))

import torch

from orthfisher_e8m0_adamw import OrthFisherE8M0SRAdamW, newton_schulz_orthogonalize
from zero_magic_slicing import (
    SliceMajorINT4Tensor,
    ZeroMagicDynamicINT4Linear,
    exact_multislice_int64_matmul,
    tau_star,
)


class TestCoreTorch(unittest.TestCase):
    def test_zero_magic_tau_star_and_slicing(self):
        self.assertAlmostEqual(tau_star(640), 0.01634, delta=2e-4)
        self.assertAlmostEqual(tau_star(2560), 0.01801, delta=2e-4)
        torch.manual_seed(0)
        w = torch.randn(128, 256)
        w[:, 0] *= 15.0
        plain = SliceMajorINT4Tensor.encode(w, max_slices=1, use_h128=False)
        rot = SliceMajorINT4Tensor.encode(w, max_slices=1, use_h128=True)
        self.assertLess(rot.residual_rel_l2, plain.residual_rel_l2 * 0.75)

        auto = SliceMajorINT4Tensor.encode(w, tau=None, max_slices=4, use_h128=True)
        self.assertEqual(auto.num_slices, 2)
        self.assertLessEqual(auto.residual_rel_l2, auto.tau_used)
        self.assertEqual(auto.drop_top_slice_inplace(), 1)

        w_near = torch.zeros(1, 128, dtype=torch.float32)
        w_near[0, 0] = torch.finfo(torch.float32).max * (255.0 / 256.0)
        w_near[0, 1] = w_near[0, 0] / 128.0
        enc_near = SliceMajorINT4Tensor.encode(w_near, max_slices=4, use_h128=True)
        rec_near = enc_near.dequantize()
        self.assertTrue(torch.isfinite(rec_near).all().item())
        self.assertLess((rec_near.double() - w_near.double()).norm().item() / w_near.double().norm().item(), 1e-2)

        with self.assertRaises(ValueError):
            SliceMajorINT4Tensor.encode(torch.full((1, 128), 2.0 ** 125, dtype=torch.float32), use_h128=True)
        enc_124 = SliceMajorINT4Tensor.encode(torch.full((1, 128), 2.0 ** 124, dtype=torch.float32), use_h128=True)
        self.assertTrue(torch.isfinite(enc_124.dequantize()).all().item())

    def test_exact_phase_transition_zero_fp64_bit_errors(self):
        torch.manual_seed(1)
        x = (torch.randint(-48, 48, (32, 128), dtype=torch.float32) / 16.0).to(torch.bfloat16)
        w = (torch.randint(-48, 48, (32, 128), dtype=torch.float32) / 16.0).to(torch.bfloat16)
        out, bit_errs = exact_multislice_int64_matmul(x, w)
        self.assertEqual(bit_errs, 0)
        self.assertEqual((out - torch.matmul(x.double(), w.double().t())).abs().max().item(), 0.0)

        for k in (2, 128):
            xw = torch.tensor([[1.0, 2.0 ** -16] + [0.0] * (k - 2)], dtype=torch.bfloat16)
            ww = torch.tensor([[0.0, 1.0] + [0.0] * (k - 2)], dtype=torch.bfloat16)
            out_w, errs_w = exact_multislice_int64_matmul(xw, ww)
            self.assertEqual(errs_w, 0)
            self.assertEqual(out_w.item(), 2.0 ** -16)

        torch.manual_seed(1)
        xn = torch.randn(32, 128, dtype=torch.float32).bfloat16()
        wn = torch.randn(32, 128, dtype=torch.float32).bfloat16()
        out_n, errs_n = exact_multislice_int64_matmul(xn, wn)
        self.assertEqual(errs_n, 0)
        self.assertTrue(torch.equal(out_n, torch.matmul(xn.double(), wn.double().t())))

        v_cancel = torch.tensor([[1.0, 2.0 ** -1000, -1.0]], dtype=torch.float64)
        w_ones = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)
        out_c, errs_c = exact_multislice_int64_matmul(v_cancel, w_ones)
        self.assertEqual(errs_c, 0)
        self.assertEqual(out_c.item(), 2.0 ** -1000)

        x55 = torch.tensor([[1536214.0, 7.552688388201177e-18, 2.6068747160934436e-10]], dtype=torch.float32)
        w55 = torch.tensor([[-372.220703125, -2174007218536448.0, -45408059392.0]], dtype=torch.float32)
        out_55, errs_55 = exact_multislice_int64_matmul(x55, w55)
        self.assertEqual(errs_55, 0)
        self.assertEqual(out_55.item().hex(), "-0x1.10a91b58ac715p+29")

        x_ov = torch.tensor([[2.0 ** 1023], [-(2.0 ** 1023)]], dtype=torch.float64)
        w_ov = torch.tensor([[2.0 ** 1023]], dtype=torch.float64)
        out_ov, errs_ov = exact_multislice_int64_matmul(x_ov, w_ov)
        self.assertEqual(errs_ov, 0)
        self.assertEqual(out_ov[0, 0].item(), float("inf"))
        self.assertEqual(out_ov[1, 0].item(), float("-inf"))

        from orthfisher_e8m0_adamw import _self_test as orth_self_test
        orth_self_test()

    def test_orthfisher_e8m0_zero_float_state_and_norm_preservation(self):
        torch.manual_seed(2)
        m2d = torch.randn(32, 64)
        o2d = newton_schulz_orthogonalize(m2d, steps=2)
        self.assertAlmostEqual(
            torch.linalg.norm(o2d).item() / torch.linalg.norm(m2d).item(), 1.0, delta=1e-5
        )
        lin = ZeroMagicDynamicINT4Linear(128, 64, use_h128=True)
        opt = OrthFisherE8M0SRAdamW(lin.parameters(), lr=1e-3, use_orth=True)
        x = torch.randn(8, 128)
        y = lin(x).pow(2).mean()
        y.backward()
        opt.step()
        self.assertEqual(opt.count_float_state_tensors(), 0)
        self.assertEqual(lin.last_num_slices, 2)

    def test_kv_tail_compact_storage_no_prefill_leak(self):
        from allint4.inference.kv_cache import AllINT4KVLayer

        layer = AllINT4KVLayer()
        x = torch.zeros(1, 1, 32769, 128, dtype=torch.bfloat16)
        layer.update(x, x.clone())
        layer.clear_recent_raw()
        del x

        self.assertEqual(layer.k_tail.numel() * layer.k_tail.element_size(), 256)
        self.assertEqual(layer.k_tail.untyped_storage().nbytes(), 256)
        self.assertEqual(layer.v_tail.untyped_storage().nbytes(), 256)
        self.assertEqual(layer.physical_storage_bytes(), layer.memory_bytes())

        layer2 = AllINT4KVLayer()
        big = torch.zeros(1, 1, 4096, 128, dtype=torch.bfloat16)
        layer2.update(big[:, :, :3, :], big[:, :, :3, :])
        layer2.clear_recent_raw()
        del big
        self.assertEqual(layer2.k_tail.untyped_storage().nbytes(), 3 * 128 * 2)
        self.assertEqual(layer2.physical_storage_bytes(), layer2.memory_bytes())

    def test_masked_keys_cannot_contaminate_visible_outputs(self):
        from allint4.inference.backend_ops import portable_blk32_e5m3_q2p2_sdpa as sd

        q, k, v = torch.zeros(3, 1, 1, 33, 32)
        q[..., 16] = 1.0
        k[:, :, 0, 16] = 1.0
        v[:, :, 0, :] = 1.0
        mask = torch.ones(33, dtype=torch.bool)
        mask[31] = False

        outs = []
        for z in (0.0, -100.0):
            k[:, :, 31, 16] = z
            out = sd(q, k, v, scale=1.0, attn_mask=mask, is_causal=True)
            outs.append(out.clone())
        self.assertEqual((outs[0] - outs[1]).abs().max().item(), 0.0)

        torch.manual_seed(11)
        qp = torch.randn(1, 1, 48, 32)
        kp = torch.randn(1, 1, 48, 32)
        vp = torch.randn(1, 1, 48, 32)
        packed_mask = torch.zeros((48, 48), dtype=torch.bool)
        for i in range(16):
            packed_mask[i, : i + 1] = True
        for i in range(16, 48):
            packed_mask[i, 16 : i + 1] = True
        out_a = sd(qp, kp, vp, scale=0.25, attn_mask=packed_mask, is_causal=False)
        kp2 = kp.clone()
        vp2 = vp.clone()
        kp2[:, :, 0, :] = -1000.0
        vp2[:, :, 0, :] = 500.0
        out_b = sd(qp, kp2, vp2, scale=0.25, attn_mask=packed_mask, is_causal=False)
        self.assertEqual((out_a[:, :, 16:, :] - out_b[:, :, 16:, :]).abs().max().item(), 0.0)

    def test_boundary_prefill_decode_parity_no_collision(self):
        from allint4.inference.backend_ops import portable_blk32_e5m3_q2p2_sdpa as sd
        from allint4.inference.kv_cache import AllINT4KVLayer

        decode_vals = {}
        for z in (0.0, 1.0):
            q, k, v = torch.zeros(3, 1, 1, 80, 32)
            q[..., 16] = 1.0
            k[:, :, 0, 16] = z
            k[:, :, 31, 16] = -100.0
            k[:, :, 32, 16] = z
            k[:, :, 63, 16] = -100.0
            v[:, :, 0, :] = 1.0
            v[:, :, 32, :] = 1.0

            prefill = sd(q, k, v, scale=1.0, is_causal=True)
            for pos in (31, 32, 63, 64):
                layer = AllINT4KVLayer()
                layer.update(k[:, :, :pos], v[:, :, :pos])
                layer.clear_recent_raw()
                proxy = layer.update(k[:, :, pos : pos + 1], v[:, :, pos : pos + 1])
                out_dec = sd(q[:, :, pos : pos + 1], *proxy, scale=1.0, is_causal=True)
                self.assertEqual((prefill[:, :, pos : pos + 1] - out_dec).abs().max().item(), 0.0)
                if pos == 31:
                    decode_vals[z] = out_dec.flatten()[0].item()

        self.assertAlmostEqual(decode_vals[0.0], 0.0322551727, delta=1e-6)
        self.assertAlmostEqual(decode_vals[1.0], 0.0833587646, delta=1e-6)

        fake_triton = None
        if "triton" not in sys.modules:
            fake_triton = types.ModuleType("triton")
            fake_triton.jit = lambda fn: fn
            fake_tl = types.ModuleType("triton.language")
            fake_tl.constexpr = int
            fake_triton.language = fake_tl
            sys.modules["triton"] = fake_triton
            sys.modules["triton.language"] = fake_tl
        try:
            spec = importlib.util.spec_from_file_location(
                "dom_accel_triton_ops_test",
                str(ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py"),
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            raw_blocks = {}
            for z in (0.0, 1.0):
                k = torch.zeros(1, 1, 65, 32)
                v = torch.zeros(1, 1, 65, 32)
                k[:, :, 0, 16] = z
                k[:, :, 31, 16] = -100.0
                k[:, :, 32, 16] = z
                k[:, :, 63, 16] = -100.0
                l31 = AllINT4KVLayer()
                l31.update(k[:, :, :31], v[:, :, :31])
                l31.clear_recent_raw()
                l31.update(k[:, :, 31:32], v[:, :, 31:32])
                nb_s, kr, rstart = mod.resolve_dom_accel_decode_k_plan(l31)
                self.assertEqual((nb_s, rstart, tuple(kr.shape)), (0, 0, (1, 1, 32, 32)))
                raw_blocks[z] = kr.clone()
                l31.clear_recent_raw()
                with self.assertRaises(ValueError):
                    mod.resolve_dom_accel_decode_k_plan(l31)
                l63 = AllINT4KVLayer()
                l63.update(k[:, :, :63], v[:, :, :63])
                l63.clear_recent_raw()
                l63.update(k[:, :, 63:64], v[:, :, 63:64])
                nb_s63, kr63, rstart63 = mod.resolve_dom_accel_decode_k_plan(l63)
                self.assertEqual((nb_s63, rstart63, tuple(kr63.shape)), (1, 32, (1, 1, 32, 32)))
            self.assertEqual(raw_blocks[0.0][0, 0, 0, 16].item(), 0.0)
            self.assertEqual(raw_blocks[1.0][0, 0, 0, 16].item(), 1.0)
        finally:
            if fake_triton is not None:
                sys.modules.pop("triton", None)
                sys.modules.pop("triton.language", None)


if __name__ == "__main__":
    unittest.main()
