#!/usr/bin/env python3
"""Unit tests for AllINT4 Kit v2.2 modules:
  - zero_magic_slicing.py (Theorem 1 tau*(K), H_128, Slice-Major INT4, FP64 0-bit phase transition)
  - orthfisher_e8m0_adamw.py (0-float-bit E8M0 states + 2-step Newton-Schulz orthogonalization)
  - ucmc_omega_v2.py (strictly causal zero-RMSNorm/RoPE/SwiGLU pure-INT4 architecture)
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "allint4" / "core"))

import torch

from orthfisher_e8m0_adamw import OrthFisherE8M0SRAdamW, newton_schulz_orthogonalize
from ucmc_omega_v2 import UCMCOmegaV2LM, verify_strict_causal_prefix_invariance
from zero_magic_slicing import (
    SliceMajorINT4Tensor,
    ZeroMagicDynamicINT4Linear,
    exact_multislice_int64_matmul,
    tau_star,
)


class TestV22Breakthroughs(unittest.TestCase):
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

        # Near-FP32_MAX finite decode guard: refines slices instead of returning silent inf
        w_near = torch.zeros(1, 128, dtype=torch.float32)
        w_near[0, 0] = torch.finfo(torch.float32).max * (255.0 / 256.0)
        w_near[0, 1] = w_near[0, 0] / 128.0
        enc_near = SliceMajorINT4Tensor.encode(w_near, max_slices=4, use_h128=True)
        rec_near = enc_near.dequantize()
        self.assertTrue(torch.isfinite(rec_near).all().item())
        self.assertLess((rec_near.double() - w_near.double()).norm().item() / w_near.double().norm().item(), 1e-2)

        # Unrepresentable rotated overflow (2^125 all-ones -> sqrt(128)*2^125 > FP32_MAX) raises ValueError
        with self.assertRaises(ValueError):
            SliceMajorINT4Tensor.encode(torch.full((1, 128), 2.0 ** 125, dtype=torch.float32), use_h128=True)
        # 2^124 passes cleanly with finite dequantization
        enc_124 = SliceMajorINT4Tensor.encode(torch.full((1, 128), 2.0 ** 124, dtype=torch.float32), use_h128=True)
        self.assertTrue(torch.isfinite(enc_124.dequantize()).all().item())

    def test_exact_phase_transition_zero_fp64_bit_errors(self):
        torch.manual_seed(1)
        x = (torch.randint(-48, 48, (32, 128), dtype=torch.float32) / 16.0).to(torch.bfloat16)
        w = (torch.randint(-48, 48, (32, 128), dtype=torch.float32) / 16.0).to(torch.bfloat16)
        out, bit_errs = exact_multislice_int64_matmul(x, w)
        self.assertEqual(bit_errs, 0)
        self.assertEqual((out - torch.matmul(x.double(), w.double().t())).abs().max().item(), 0.0)

        # Regression test 1: wide dynamic-range dyadic BF16 ([1, 2^-16] . [0, 1] == 2^-16)
        for k in (2, 128):
            xw = torch.tensor([[1.0, 2.0 ** -16] + [0.0] * (k - 2)], dtype=torch.bfloat16)
            ww = torch.tensor([[0.0, 1.0] + [0.0] * (k - 2)], dtype=torch.bfloat16)
            out_w, errs_w = exact_multislice_int64_matmul(xw, ww)
            self.assertEqual(errs_w, 0)
            self.assertEqual(out_w.item(), 2.0 ** -16)

        # Regression test 2: standard normal BF16 inputs (unbounded dyadic exponent spread)
        torch.manual_seed(1)
        xn = torch.randn(32, 128, dtype=torch.float32).bfloat16()
        wn = torch.randn(32, 128, dtype=torch.float32).bfloat16()
        out_n, errs_n = exact_multislice_int64_matmul(xn, wn)
        self.assertEqual(errs_n, 0)
        self.assertTrue(torch.equal(out_n, torch.matmul(xn.double(), wn.double().t())))

        # Regression test 3: extreme cancellation & wide-exponent FP32/FP64 (where torch.matmul loses precision)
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

        # Regression test 3b: finite inputs whose exact dot product overflows IEEE-754 FP64 to +/-inf
        x_ov = torch.tensor([[2.0 ** 1023], [-(2.0 ** 1023)]], dtype=torch.float64)
        w_ov = torch.tensor([[2.0 ** 1023]], dtype=torch.float64)
        out_ov, errs_ov = exact_multislice_int64_matmul(x_ov, w_ov)
        self.assertEqual(errs_ov, 0)
        self.assertEqual(out_ov[0, 0].item(), float("inf"))
        self.assertEqual(out_ov[1, 0].item(), float("-inf"))

        # Regression test 4: orthfisher_e8m0_adamw standalone _self_test() passes cleanly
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

    def test_ucmc_omega_v2_causal_and_extrapolation(self):
        torch.manual_seed(3)
        model = UCMCOmegaV2LM(vocab_size=128, d_model=128, n_heads=4, d_ff=256, num_layers=2, use_int4=True)
        self.assertEqual(verify_strict_causal_prefix_invariance(model, seqlen=32, prefix_len=16), 0.0)
        opt = OrthFisherE8M0SRAdamW(model.parameters(), lr=3e-3)
        toks = torch.randint(0, 128, (2, 24))
        _, l0 = model(toks, labels=toks)
        l0.backward()
        opt.step()
        opt.zero_grad()
        _, l1 = model(toks, labels=toks)
        self.assertTrue(torch.isfinite(l1).item())
        self.assertLess(l1.item(), l0.item())
        with torch.no_grad():
            _, l_long = model(torch.randint(0, 128, (1, 96)), labels=torch.randint(0, 128, (1, 96)))
        self.assertTrue(torch.isfinite(l_long).item())


class TestGrandAuditUCMCAndKVFixes(unittest.TestCase):
    def test_p1_06a_hybrid_gdn_mamba_slots_monotonic(self):
        from allint4.ucmc.auto_kv_budget import (
            FLAGSHIP_KV_SPECS,
            GIB,
            check_concurrent_kv_workload,
            compute_deterministic_kv_budget,
        )

        spec = FLAGSHIP_KV_SPECS["hybrid_gdn_328b"]
        ledger = compute_deterministic_kv_budget(
            96, 4, spec, 65 * GIB, max_running_reqs=512
        )
        self.assertAlmostEqual(ledger["memory_ledger_bytes"]["mamba_bytes"] / GIB, 24.0, places=6)
        self.assertEqual(ledger["effective_mamba_slots"], 512)

        r512 = check_concurrent_kv_workload(ledger, 1024, 512)
        r513 = check_concurrent_kv_workload(ledger, 1024, 513)
        self.assertEqual(r512["verdict"], "OOM_RISK")
        self.assertEqual(r513["verdict"], "OOM_RISK")
        self.assertAlmostEqual(r512["projected_peak_gib"], 102.255, delta=0.01)
        self.assertAlmostEqual(r513["projected_peak_gib"], 102.309, delta=0.01)
        # Monotonic without any cliff between 512 and 513
        self.assertGreater(r513["projected_peak_bytes"], r512["projected_peak_bytes"])
        self.assertLess(r513["projected_peak_gib"] - r512["projected_peak_gib"], 0.2)

    def test_p1_06b_worst_case_request_length_distribution(self):
        from allint4.ucmc.auto_kv_budget import (
            FLAGSHIP_KV_SPECS,
            GIB,
            check_requested_kv_tokens,
            compute_deterministic_kv_budget,
        )

        ledger = compute_deterministic_kv_budget(
            96,
            4,
            FLAGSHIP_KV_SPECS["mla_moe_600b"],
            81 * GIB,
            max_running_reqs=8,
            max_ctx_len=131072,
        )
        a = check_requested_kv_tokens(ledger, 252551, num_requests=8)
        b = check_requested_kv_tokens(ledger, 252551, request_lengths=[252544] + [1] * 7)
        c = check_requested_kv_tokens(ledger, 252551, request_lengths=[252551] + [0] * 7)

        self.assertEqual(a["verdict"], "OOM_RISK")
        self.assertEqual(b["verdict"], "OOM_RISK")
        self.assertGreaterEqual(a["projected_peak_bytes"], b["projected_peak_bytes"])
        self.assertGreaterEqual(a["projected_peak_bytes"], c["projected_peak_bytes"])
        self.assertGreater(a["overflow_bytes"], 7_600_000.0)

    def test_p1_06c_ucmc_converter_embed_and_untied_lm_head(self):
        from allint4.ucmc.ucmc_converter import build_ucmc_manifest

        cfg = dict(
            num_hidden_layers=32,
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            intermediate_size=11008,
            vocab_size=262144,
            tie_word_embeddings=False,
        )
        b = build_ucmc_manifest(
            "dense", cfg, hbm_gib=16, max_ctx_len=10240, max_running_reqs=1
        )["zero_tuning_bootstrap"]
        self.assertTrue(b["config_dimensions_verified"])
        self.assertEqual(b["kv_budget_verdict"], "OOM_RISK")
        self.assertEqual(b["full_concurrency_kv_verdict"], "OOM_RISK")
        self.assertGreaterEqual(b["full_concurrency_kv_check"]["projected_peak_gib"], 16.307)

        # Even under aggressive 4-bit embed/lm_head override, still exceeds 16 GiB
        cfg_4b = dict(cfg, embed_bits=4.0, lm_head_bits=4.0)
        b4 = build_ucmc_manifest(
            "dense_4b", cfg_4b, hbm_gib=16, max_ctx_len=10240, max_running_reqs=1
        )["zero_tuning_bootstrap"]
        self.assertEqual(b4["full_concurrency_kv_verdict"], "OOM_RISK")
        self.assertGreaterEqual(b4["full_concurrency_kv_check"]["projected_peak_gib"], 16.307)

        # Tied embeddings must budget strictly less weight than untied
        cfg_tied = dict(cfg, tie_word_embeddings=True)
        bt = build_ucmc_manifest(
            "dense_tied", cfg_tied, hbm_gib=16, max_ctx_len=10240, max_running_reqs=1
        )["zero_tuning_bootstrap"]
        self.assertEqual(bt["lm_head_bytes_per_rank"], 0.0)
        self.assertLess(
            bt["full_concurrency_kv_check"]["projected_peak_bytes"],
            b["full_concurrency_kv_check"]["projected_peak_bytes"],
        )

    def test_p1_07_kv_tail_compact_storage_no_prefill_leak(self):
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

        # Non-sealing slice from a large tensor must also not retain parent storage
        layer2 = AllINT4KVLayer()
        big = torch.zeros(1, 1, 4096, 128, dtype=torch.bfloat16)
        layer2.update(big[:, :, :3, :], big[:, :, :3, :])
        layer2.clear_recent_raw()
        del big
        self.assertEqual(layer2.k_tail.untyped_storage().nbytes(), 3 * 128 * 2)
        self.assertEqual(layer2.physical_storage_bytes(), layer2.memory_bytes())

    def test_p1_08_masked_keys_cannot_contaminate_visible_outputs(self):
        from allint4.inference.backend_ops import portable_blk32_e5m3_q2p2_sdpa as sd

        # 1. Exact Grand Auditor 1D padding-mask counterexample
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

        # 2. Packed-sequence block-diagonal mask isolation (Seq A [0..15] vs Seq B [16..47])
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

    def test_p1_09_dom_accel_boundary_prefill_decode_parity_no_collision(self):
        import importlib.util
        import types
        from allint4.inference.backend_ops import portable_blk32_e5m3_q2p2_sdpa as sd
        from allint4.inference.kv_cache import AllINT4KVLayer

        # 1. Exact Grand Auditor z=0 vs z=1 collision counterexample across pos=31, 32, 63, 64
        layers_by_z = {}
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
                if pos == 31:
                    layers_by_z[z] = layer
                out_dec = sd(q[:, :, pos : pos + 1], *proxy, scale=1.0, is_causal=True)
                self.assertEqual(
                    (prefill[:, :, pos : pos + 1] - out_dec).abs().max().item(),
                    0.0,
                    f"Prefill/decode mismatch at z={z}, pos={pos}",
                )
                if pos == 31:
                    decode_vals[z] = out_dec.flatten()[0].item()

        self.assertAlmostEqual(decode_vals[0.0], 0.0322551727, delta=1e-6)
        self.assertAlmostEqual(decode_vals[1.0], 0.0833587646, delta=1e-6)

        # 2. Verify DomAccel Triton decode boundary plan directly (using lightweight triton stub if absent)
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

            # Re-create fresh boundary layers before clear_recent_raw()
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

                # Boundary without _recent_raw_k must raise ValueError instead of silently colliding
                l31.clear_recent_raw()
                with self.assertRaises(ValueError):
                    mod.resolve_dom_accel_decode_k_plan(l31)

                # pos=63 (nb=2, t_raw=0) must use 1 sealed block + 32 raw tokens starting at 32
                l63 = AllINT4KVLayer()
                l63.update(k[:, :, :63], v[:, :, :63])
                l63.clear_recent_raw()
                l63.update(k[:, :, 63:64], v[:, :, 63:64])
                nb_s63, kr63, rstart63 = mod.resolve_dom_accel_decode_k_plan(l63)
                self.assertEqual((nb_s63, rstart63, tuple(kr63.shape)), (1, 32, (1, 1, 32, 32)))

                # pos=64 (nb=2, t_raw=1) must use 2 sealed blocks + 1 tail token starting at 64
                l63.clear_recent_raw()
                l63.update(k[:, :, 64:65], v[:, :, 64:65])
                nb_s64, kr64, rstart64 = mod.resolve_dom_accel_decode_k_plan(l63)
                self.assertEqual((nb_s64, rstart64, tuple(kr64.shape)), (2, 64, (1, 1, 1, 32)))

            # Verify z=0 and z=1 raw boundary K tensors are distinct (ZERO collision!)
            self.assertEqual(raw_blocks[0.0][0, 0, 0, 16].item(), 0.0)
            self.assertEqual(raw_blocks[1.0][0, 0, 0, 16].item(), 1.0)
        finally:
            if fake_triton is not None:
                sys.modules.pop("triton", None)
                sys.modules.pop("triton.language", None)

    def test_p1_12_ucmc_clean_engine_conversion_and_cache_accounting(self):
        import torch.nn as nn
        from allint4.ucmc import ucmc_clean_engine as ce
        from allint4.ucmc import ucmc_converter as cv

        self.assertTrue(callable(ce.collect_awq_scales))
        self.assertTrue(callable(ce.convert_to_final_v2))
        self.assertTrue(callable(getattr(cv, "convert_state_dict_to_ucmc", None)))

        # 1. Synthetic HF-style state_dict conversion + dequant round-trip
        torch.manual_seed(12)
        sd = {
            "model.embed_tokens.weight": torch.randn(64, 128, dtype=torch.bfloat16) * 0.1,
            "lm_head.weight": torch.randn(64, 128, dtype=torch.bfloat16) * 0.1,
            "model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        }
        for i in range(6):
            sd[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(256, 128, dtype=torch.bfloat16) * 0.05
            sd[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16) * 0.05
        pkg = cv.convert_state_dict_to_ucmc(sd, group_size=128, embed_group_size=64, use_hadamard=True)
        self.assertGreater(pkg["compress_x"], 2.0)
        self.assertEqual(pkg["counts"]["embed_int4"], 1)
        self.assertGreaterEqual(pkg["counts"]["int8_s2"], 1)
        self.assertGreater(pkg["counts"]["int4_fused"], 0)
        rec = cv.dequantize_ucmc_state_dict(pkg)
        self.assertEqual(set(rec.keys()), set(sd.keys()))
        for k, orig in sd.items():
            self.assertTrue(torch.isfinite(rec[k]).all().item())
            rel = (rec[k].float() - orig.float()).norm().item() / max(orig.float().norm().item(), 1e-6)
            self.assertLess(rel, 0.2)

        # 2. End-to-end collect_awq_scales + convert_to_final_v2 on a tiny synthetic LM
        class _TinyBlock(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.fc1 = nn.Linear(d, d * 2, bias=False)
                self.fc2 = nn.Linear(d * 2, d, bias=False)

            def forward(self, x):
                return x + self.fc2(torch.relu(self.fc1(x)))

        class _TinyLM(nn.Module):
            def __init__(self, vocab=64, d=128, n_layers=6):
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, d)
                self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
                self.lm_head = nn.Linear(d, vocab, bias=False)

            def forward(self, input_ids):
                h = self.embed_tokens(input_ids)
                for blk in self.layers:
                    h = blk(h)
                return self.lm_head(h)

        model = _TinyLM().to(torch.bfloat16)
        cal = [torch.randint(0, 64, (1, 16)) for _ in range(3)]
        with torch.no_grad():
            ref_logits = model(cal[0]).float()
        awq = ce.collect_awq_scales(model, None, cal, torch.device("cpu"))
        self.assertGreater(len(awq), 0)
        info = ce.convert_to_final_v2(model, awq, torch.device("cpu"), use_hadamard=True, model_id="tiny_lm")
        self.assertGreater(info["compress_x"], 2.0)
        self.assertEqual(info["counts"]["embed_int4"], 1)
        self.assertGreaterEqual(info["counts"]["int8_s2"], 1)
        self.assertGreater(info["counts"]["int4_fused"], 0)
        with torch.no_grad():
            q_logits = model(cal[0]).float()
        self.assertTrue(torch.isfinite(q_logits).all().item())
        self.assertEqual(q_logits.shape, ref_logits.shape)

        # 3. Exact UCMCSurpriseColdCache deduplicated physical storage parity (first eviction AND subsequent update)
        c1 = ce.UCMCSurpriseColdCache(1, 128, torch.device("cpu"))
        x = torch.zeros(1, 8, 2048, 128, dtype=torch.bfloat16)
        c1.update(x, x.clone(), 0)
        self.assertEqual(c1._stored_len(), 516)
        self.assertNotEqual(c1.bg_mean[0].data_ptr(), c1.cold_k_center[0].data_ptr())
        self.assertEqual(c1.kv_payload_bytes(), 1_343_488)
        self.assertAlmostEqual(c1.kv_payload_bytes() * 36 / (1024 ** 2), 46.125, places=6)
        expected_aux_1 = 256 * 4 + 3 * (8 * 128 * 4) + 128 * 128 * 4  # cold_score + bg_mean + 2 centers + H
        self.assertEqual(c1.aux_state_bytes(), expected_aux_1)
        ts = [c1.H] + [t for a in vars(c1).values() if isinstance(a, list) for t in a if torch.is_tensor(t)]
        phys1 = sum({(t.device, t.untyped_storage().data_ptr()): t.untyped_storage().nbytes() for t in ts}.values())
        self.assertEqual(c1.total_cache_bytes(), phys1)
        self.assertEqual(c1.total_cache_bytes(), c1.kv_payload_bytes() + c1.aux_state_bytes())
        # Second update must also preserve exact deduplicated physical storage parity
        c1.update(torch.zeros(1, 8, 32, 128, dtype=torch.bfloat16), torch.zeros(1, 8, 32, 128, dtype=torch.bfloat16), 0)
        ts2 = [c1.H] + [t for a in vars(c1).values() if isinstance(a, list) for t in a if torch.is_tensor(t)]
        phys2 = sum({(t.device, t.untyped_storage().data_ptr()): t.untyped_storage().nbytes() for t in ts2}.values())
        self.assertEqual(c1.total_cache_bytes(), phys2)

        # 4. R-P1-05 overflow-free large finite BF16 Hadamard conversion
        from allint4.ucmc import ucmc_converter as uc
        w_big = torch.full((1, 128), 2.0 ** 125, dtype=torch.bfloat16)
        p_big = uc.convert_state_dict_to_ucmc({"x.weight": w_big})
        dq_big = uc.dequantize_ucmc_state_dict(p_big)["x.weight"]
        self.assertTrue(torch.isfinite(p_big["packed_state_dict"]["x.weight.scales"]).all().item())
        self.assertTrue(torch.isfinite(dq_big).all().item())

        # 5. R-P1-09 real Transformers cache ABI compatibility (when transformers is installed)
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
            from allint4.inference.kv_cache import AllINT4DynamicCache
        except ImportError:
            return
        qm = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        )).eval()
        lm = LlamaForCausalLM(LlamaConfig(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        )).eval()
        with torch.no_grad():
            for mdl in (qm, lm):
                for cache in (ce.UCMCSurpriseColdCache(2, 32, torch.device("cpu")), AllINT4DynamicCache()):
                    out = mdl(input_ids=torch.ones((1, 4), dtype=torch.long), past_key_values=cache, use_cache=True)
                    self.assertTrue(torch.isfinite(out.logits).all().item())


if __name__ == "__main__":
    unittest.main()
