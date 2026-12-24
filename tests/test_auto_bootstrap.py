import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "allint4" / "ucmc"))

#!/usr/bin/env python3
"""
Self-contained unit test suite for Auto-MCKP Layer Guard (Theorem U7-MCKP + 1B),
Auto-Roofline Small-M Self-Calibrator (Theorem S2), and Unified Runtime Bootstrap.
"""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from auto_kv_budget import (
    FLAGSHIP_KV_SPECS,
    GIB,
    check_concurrent_kv_workload,
    check_requested_kv_tokens,
    compute_deterministic_kv_budget,
    resolve_auto_kv_budget,
)
from ucmc_converter import build_ucmc_manifest
from auto_mckp_layer_guard import (
    LayerSensitivityStat,
    compute_layer_alpha,
    resolve_skip_layers_for_loader,
    select_boundary_prior_fallback,
    solve_mckp_layer_guard,
    write_quantize_config,
)
from auto_roofline_calibrate import (
    BUILTIN_PROFILES,
    calibrate_small_m_threshold,
    resolve_small_m_threshold,
)
from allint4_runtime_bootstrap import initialize_allint4_runtime


class TestAutoMCKPLayerGuard(unittest.TestCase):
    def test_exact_knapsack_selects_high_sensitivity_boundary_layers_zero_budget_violation(self) -> None:
        """
        Build a 46-layer Hybrid-GDN-MoE-like model (L0..L2 dense non-MoE, L3..L45 MoE)
        where boundary MoE layers [3, 4, 42, 43, 44, 45] exhibit elevated crest factor
        & W4 quantization error. Verify Auto-MCKP selects exact top-alpha layers under
        strict <= 5.0% VRAM overhead with ZERO budget violations and writes valid config.
        """
        stats = []
        high_layers = {3: 18.0, 4: 11.0, 42: 9.0, 43: 12.0, 44: 16.0, 45: 22.0}
        for i in range(46):
            is_moe = i >= 3
            if i in high_layers:
                cf = high_layers[i]
                err = 0.045
                l2 = 120.0
            else:
                cf = 2.4
                err = 0.008
                l2 = 30.0
            db, alpha = compute_layer_alpha(l2, cf, err)
            # Each layer costs 100 MB in W4; keeping it W8 adds ~38 MB overhead
            # Total W4 = 4600 MB -> 5.0% budget = 230 MB -> at most floor(230/38) = 6 layers!
            stats.append(LayerSensitivityStat(
                layer_idx=i,
                mean_act_l2_sq=l2,
                crest_factor=cf,
                delta_b_crest=db,
                err_w4=err,
                alpha_sensitivity=alpha,
                w4_cost_mb=100.0,
                w8_overhead_mb=38.0,
                is_quantizable=is_moe,
            ))

        res = solve_mckp_layer_guard(stats, max_vram_overhead_pct=5.0)
        self.assertEqual(res["policy"], "calibration_mckp_exact")
        self.assertEqual(res["skip_layers"], [3, 4, 42, 43, 44, 45])
        self.assertLessEqual(res["used_overhead_mb"], res["budget_overhead_mb"] + 1e-9)
        self.assertLessEqual(res["used_overhead_pct"], 5.0)
        self.assertGreater(res["sensitivity_captured_pct"], 80.0)

        with tempfile.TemporaryDirectory() as td:
            qpath = write_quantize_config(Path(td), res)
            self.assertTrue(qpath.exists())
            qcfg = json.loads(qpath.read_text(encoding="utf-8"))
            self.assertEqual(qcfg["skip_layers"], [3, 4, 42, 43, 44, 45])
            self.assertEqual(qcfg["auto_mckp_audit"]["policy"], "calibration_mckp_exact")
            self.assertLessEqual(qcfg["auto_mckp_audit"]["used_overhead_pct"], 5.0)

    def test_zero_data_boundary_prior_fallback_large_and_small_models(self) -> None:
        # L >= 16 (e.g. 61-layer DeepSeek -> [0, 1, 59, 60] under 10% budget, or trimmed cleanly under 5%)
        res_ds = select_boundary_prior_fallback(num_layers=61, max_vram_overhead_pct=7.0, first_quantizable_layer=0)
        self.assertEqual(res_ds["policy"], "boundary_prior_fallback")
        self.assertEqual(res_ds["skip_layers"], [0, 1, 59, 60])
        self.assertLessEqual(res_ds["used_overhead_pct"], 7.0)

        # Tight 5.0% budget on 61 layers (each layer overhead = 1/61 = 1.639% -> fits 3 outermost layers: 0, 59, 60)
        res_ds_tight = select_boundary_prior_fallback(num_layers=61, max_vram_overhead_pct=5.0, first_quantizable_layer=0)
        self.assertEqual(res_ds_tight["skip_layers"], [0, 59, 60])
        self.assertLessEqual(res_ds_tight["used_overhead_pct"], 5.0)

        # Hybrid-GDN-MoE with first_quantizable_layer=3 (skips dense L0..L2 automatically!)
        res_glm = select_boundary_prior_fallback(num_layers=46, max_vram_overhead_pct=10.0, first_quantizable_layer=3)
        self.assertEqual(res_glm["skip_layers"], [3, 4, 44, 45])

        # Small L < 16 (e.g. 12-layer model -> [0, 11] capped at budget)
        res_small = select_boundary_prior_fallback(num_layers=12, max_vram_overhead_pct=20.0, first_quantizable_layer=0)
        self.assertEqual(res_small["skip_layers"], [0, 11])
        self.assertLessEqual(res_small["used_overhead_pct"], 20.0)


class TestAutoRooflineCalibrator(unittest.TestCase):
    def test_recovers_exact_m_star_across_dom_accel_h20_and_asic_curves(self) -> None:
        # 1. Simulated DomAccel dom_accel_i4 curve: W4A8 faster for M<=2, W4A4 faster for M>=4 -> exact M*=2
        dom_accel_w4a4 = {1: 42.0, 2: 43.0, 4: 44.5, 8: 48.0, 16: 56.0, 32: 74.0}
        dom_accel_w4a8 = {1: 35.0, 2: 39.0, 4: 46.0, 8: 55.0, 16: 72.0, 32: 112.0}
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "roofline_cache.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                r_dom_accel = calibrate_small_m_threshold(
                    shape_nk=(5120, 5120),
                    w4a4_runner=lambda m, n, k: dom_accel_w4a4[m],
                    w4a8_runner=lambda m, n, k: dom_accel_w4a8[m],
                    device_name="Domestic AI Accelerator-DomAccel-OAM",
                    cache_path=cpath,
                    use_cache=True,
                )
            self.assertEqual(r_dom_accel["m_star"], 2)
            self.assertEqual(r_dom_accel["source"], "benchmark")
            self.assertIn("[AllINT4 Auto-Roofline] device=Domestic AI Accelerator-DomAccel-OAM (N,K)=(5120,5120) -> calibrated SMALL_M_THRESHOLD=2", buf.getvalue())

            # Verify instant cache hit on second call
            r_cached = calibrate_small_m_threshold(
                shape_nk=(5120, 5120),
                device_name="Domestic AI Accelerator-DomAccel-OAM",
                cache_path=cpath,
                use_cache=True,
                emit_banner=False,
            )
            self.assertEqual(r_cached["m_star"], 2)
            self.assertEqual(r_cached["source"], "cache")

        # 2. Simulated H20 curve: W4A8 faster for M<=4, W4A4 faster for M>=8 -> exact M*=4
        h20_w4a4 = {1: 30.0, 2: 31.0, 4: 33.0, 8: 36.0, 16: 44.0, 32: 62.0}
        h20_w4a8 = {1: 22.0, 2: 24.0, 4: 31.5, 8: 41.0, 16: 60.0, 32: 98.0}
        r_h20 = calibrate_small_m_threshold(
            shape_nk=(8192, 5120),
            w4a4_runner=lambda m, n, k: h20_w4a4[m],
            w4a8_runner=lambda m, n, k: h20_w4a8[m],
            device_name="NVIDIA-H20-96GB",
            use_cache=False,
            emit_banner=False,
        )
        self.assertEqual(r_h20["m_star"], 4)

        # 3. Builtin analytical Roofline profiles recover exact M* across DomAccel (2), H20 (4), ASIC (0)
        for prof_name, expected_m in [("dom_accel_dom_accel_i4", 2), ("h20_tc", 4), ("asic_native_i4", 0)]:
            r_prof = calibrate_small_m_threshold(
                shape_nk=(5120, 5120),
                analytical_profile=BUILTIN_PROFILES[prof_name],
                use_cache=False,
                emit_banner=False,
            )
            self.assertEqual(r_prof["m_star"], expected_m, f"profile {prof_name} timings={r_prof['timings']}")
            self.assertEqual(r_prof["source"], "analytical")


class TestUnifiedRuntimeBootstrap(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.pop(k, None)
            for k in (
                "ALLINT4_SKIP_LAYERS",
                "ALLINT4_MOE_SKIP_LAYERS",
                "ALLINT4_SKIP_LAYERS",
                "ALLINT4_SMALL_M_THRESHOLD",
                "ALLINT4_SMALL_M_THRESHOLD_ALT",
            )
        }

    def tearDown(self) -> None:
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_zero_manual_env_honors_quantize_config_and_auto_roofline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            write_quantize_config(
                ckpt,
                {
                    "policy": "calibration_mckp_exact",
                    "skip_layers": [0, 1, 44, 45, 46, 47],
                    "max_vram_overhead_pct": 5.0,
                    "used_overhead_pct": 4.2,
                },
            )
            dom_accel_w4a4 = {1: 42.0, 2: 43.0, 4: 44.5, 8: 48.0, 16: 56.0, 32: 74.0}
            dom_accel_w4a8 = {1: 35.0, 2: 39.0, 4: 46.0, 8: 55.0, 16: 72.0, 32: 112.0}
            boot = initialize_allint4_runtime(
                model_path=str(ckpt),
                representative_shape_nk=(5120, 5120),
                w4a4_runner=lambda m, n, k: dom_accel_w4a4[m],
                w4a8_runner=lambda m, n, k: dom_accel_w4a8[m],
                device_name="Domestic AI Accelerator-DomAccel-OAM",
                cache_path=Path(td) / "cache.json",
                emit_banner=False,
            )
            self.assertEqual(boot["skip_layers"], [0, 1, 44, 45, 46, 47])
            self.assertEqual(boot["skip_layers_source"], "checkpoint:quantize_config.json")
            self.assertEqual(boot["small_m_threshold"], 2)
            # Confirm downstream env vars were populated automatically
            self.assertEqual(os.environ.get("ALLINT4_MOE_SKIP_LAYERS"), "0,1,44,45,46,47")
            self.assertEqual(os.environ.get("ALLINT4_SMALL_M_THRESHOLD_ALT"), "2")

    def test_explicit_env_override_takes_precedence(self) -> None:
        os.environ["ALLINT4_SKIP_LAYERS"] = "0,1,59,60"
        os.environ["ALLINT4_SMALL_M_THRESHOLD"] = "4"
        res_skip = resolve_skip_layers_for_loader(model_path=None, num_layers=61)
        res_m = resolve_small_m_threshold(shape_nk=(5120, 5120), emit_banner=False)
        self.assertEqual(res_skip["skip_layers"], [0, 1, 59, 60])
        self.assertEqual(res_skip["source"], "env_override:ALLINT4_SKIP_LAYERS")
        self.assertEqual(res_m["small_m_threshold"], 4)
        self.assertEqual(res_m["source"], "env_override:ALLINT4_SMALL_M_THRESHOLD")


class TestDeterministicAutoKVBudget(unittest.TestCase):
    def test_mla_600b_128k_predicts_2p4m_oom_and_recommends_safe_budget(self) -> None:
        """
        MLA-MoE-600B (96 GiB, MLA, 128K ctx, SKIP_LAYERS=4):
        Proves 2.4M violates the 0.96*96=92.16 GiB 128K safety ledger (predicting the
        exact ~1-2 GiB transient OOM seen on worker-3!) while deterministic solver
        recommends ~1.5M-1.8M (>= 3.0x baseline 512K, 0 OOM risk, 64-page aligned).
        """
        # Test TP4/DP2 production deployment (69.20 GiB AllINT4 base weights + 4 skip layers)
        ledger = compute_deterministic_kv_budget(
            hbm_gib=96.0,
            tp=4,
            model_spec=FLAGSHIP_KV_SPECS["mla_moe_600b"],
            weight_bytes_per_rank=69.20 * GIB,
            max_ctx_len=131072,
            max_running_reqs=160,
            chunked_prefill_size=4096,
            kv_dtype_bytes=1.0,
            cuda_graph_gib=2.5,
            frag_reserve_gib=4.0,
            skip_layers_count=4,
            per_skip_layer_overhead_bytes=0.15 * GIB,
            emit_banner=False,
        )
        safe_toks = ledger["safe_max_total_tokens"]
        self.assertTrue(ledger["feasible_zero_oom"])
        self.assertEqual(safe_toks % 64, 0)
        self.assertGreaterEqual(safe_toks, 1_500_000)  # >= 3.0x baseline 512K!
        self.assertLessEqual(safe_toks, 1_900_000)
        self.assertLessEqual(ledger["memory_ledger_gib"]["projected_peak_total"], 92.16 + 1e-6)

        chk_2400k = check_requested_kv_tokens(ledger, 2_400_000)
        self.assertEqual(chk_2400k["verdict"], "OOM_RISK")
        self.assertGreater(chk_2400k["overflow_gib"], 0.8)  # predicts the exact ~1-2 GiB OOM!

        chk_safe = check_requested_kv_tokens(ledger, safe_toks)
        self.assertEqual(chk_safe["verdict"], "SAFE")
        self.assertEqual(chk_safe["overflow_gib"], 0.0)

    def test_hybrid_gdn_328b_and_hybrid_gdn_360b_hybrid_gdn_mamba_budgets_safe(self) -> None:
        # Hybrid-GDN-MoE-328B: 43.04 GiB static INT4 weights + 6 skip layers + 160 Mamba slots
        glm = compute_deterministic_kv_budget(
            hbm_gib=96.0,
            tp=4,
            model_spec=FLAGSHIP_KV_SPECS["hybrid_gdn_328b"],
            weight_bytes_per_rank=43.04 * GIB,
            max_ctx_len=131072,
            max_running_reqs=64,
            chunked_prefill_size=8192,
            kv_dtype_bytes=1.0,
            cuda_graph_gib=2.5,
            frag_reserve_gib=4.0,
            skip_layers_count=6,
            per_skip_layer_overhead_bytes=0.45 * GIB,
            emit_banner=False,
        )
        self.assertTrue(glm["feasible_zero_oom"])
        self.assertGreaterEqual(glm["safe_max_total_tokens"], 1_048_576)
        self.assertEqual(check_requested_kv_tokens(glm, 1_048_576)["verdict"], "SAFE")

        # Hybrid-GDN-MoE-360B: ~36 GiB physical INT4 weights + 6 skip layers + 384 GDN slots (FP16 KV)
        qwen = compute_deterministic_kv_budget(
            hbm_gib=96.0,
            tp=4,
            model_spec=FLAGSHIP_KV_SPECS["hybrid_gdn_360b"],
            weight_bytes_per_rank=36.0 * GIB,
            max_ctx_len=131072,
            max_running_reqs=64,
            chunked_prefill_size=4096,
            kv_dtype_bytes=2.0,
            cuda_graph_gib=2.5,
            frag_reserve_gib=4.0,
            skip_layers_count=6,
            per_skip_layer_overhead_bytes=0.40 * GIB,
            emit_banner=False,
        )
        self.assertTrue(qwen["feasible_zero_oom"])
        self.assertGreaterEqual(qwen["safe_max_total_tokens"], 1_048_576)
        self.assertEqual(check_requested_kv_tokens(qwen, 1_048_576)["verdict"], "SAFE")

    def test_bootstrap_wires_all_three_pillars_and_honors_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ds_ckpt"
            write_quantize_config(
                ckpt,
                {"policy": "calibration_mckp_exact", "skip_layers": [0, 1, 59, 60], "max_vram_overhead_pct": 5.0, "used_overhead_pct": 3.8},
            )
            os.environ.pop("AUTO_KV_MAX_TOTAL_TOKENS", None)
            os.environ.pop("ALLINT4_SKIP_LAYERS", None)
            os.environ.pop("ALLINT4_SMALL_M_THRESHOLD_ALT", None)
            os.environ.pop("ALLINT4_SMALL_M_THRESHOLD", None)
            os.environ.pop("ALLINT4_MOE_SKIP_LAYERS", None)
            boot = initialize_allint4_runtime(
                model_path=str(ckpt),
                representative_shape_nk=(5120, 5120),
                analytical_profile=BUILTIN_PROFILES["dom_accel_dom_accel_i4"],
                use_cache=False,
                kv_budget_preset="mla_moe_600b",
                kv_budget_kwargs={
                    "hbm_gib": 96.0,
                    "tp": 4,
                    "weight_bytes_per_rank": 69.20 * GIB,
                    "max_ctx_len": 131072,
                    "max_running_reqs": 160,
                    "chunked_prefill_size": 4096,
                    "kv_dtype_bytes": 1.0,
                    "per_skip_layer_overhead_bytes": 0.15 * GIB,
                },
                emit_banner=False,
            )
            self.assertEqual(boot["skip_layers"], [0, 1, 59, 60])
            self.assertEqual(boot["small_m_threshold"], 2)
            self.assertGreaterEqual(boot["auto_kv_max_total_tokens"], 1_500_000)
            self.assertEqual(os.environ.get("AUTO_KV_MAX_TOTAL_TOKENS"), str(boot["auto_kv_max_total_tokens"]))

            # Verify explicit user override is honored while retaining safety check
            os.environ["AUTO_KV_MAX_TOTAL_TOKENS"] = "1200000"
            ov = resolve_auto_kv_budget(
                "mla_moe_600b", hbm_gib=96.0, tp=4, weight_bytes_per_rank=69.20 * GIB,
                max_ctx_len=131072, max_running_reqs=160, chunked_prefill_size=4096, kv_dtype_bytes=1.0,
            )
            self.assertEqual(ov["max_total_tokens"], 1200000)
            self.assertEqual(ov["source"], "env_override:AUTO_KV_MAX_TOTAL_TOKENS")
            self.assertEqual(ov["safety_check"]["verdict"], "SAFE")
            os.environ.pop("AUTO_KV_MAX_TOTAL_TOKENS", None)

    def test_text_config_encapsulation_invariance(self) -> None:
        """Same text backbone under top-level vs nested text_config/llm_config/language_config MUST yield identical budget."""
        base = dict(
            model_type="llama",
            num_hidden_layers=48,
            hidden_size=6144,
            num_attention_heads=48,
            num_key_value_heads=48,
            layer_types=["full_attention"] * 48,
        )
        ref = build_ucmc_manifest("vl", base, hbm_gib=96.0, max_ctx_len=32768, max_running_reqs=8)["zero_tuning_bootstrap"]
        self.assertEqual(ref["kv_budget_ledger"]["spec"]["num_layers"], 48)
        self.assertEqual(ref["kv_budget_ledger"]["spec"]["num_kv_heads"], 48)
        self.assertEqual(ref["full_concurrency_kv_verdict"], "OOM_RISK")
        self.assertGreater(ref["full_concurrency_kv_check"]["projected_peak_gib"], 170.0)

        for wrapper_key, top_type in (
            ("text_config", "llava"),
            ("llm_config", "internvl_chat"),
            ("language_config", "qwen2_vl"),
        ):
            wrapped = {"model_type": top_type, wrapper_key: base}
            got = build_ucmc_manifest("vl", wrapped, hbm_gib=96.0, max_ctx_len=32768, max_running_reqs=8)["zero_tuning_bootstrap"]
            self.assertEqual(got["kv_budget_ledger"]["spec"]["num_layers"], 48)
            self.assertEqual(got["kv_budget_ledger"]["spec"]["num_kv_heads"], 48)
            self.assertEqual(got["full_concurrency_kv_verdict"], ref["full_concurrency_kv_verdict"])
            self.assertEqual(
                got["full_concurrency_kv_check"]["projected_peak_gib"],
                ref["full_concurrency_kv_check"]["projected_peak_gib"],
            )

        # HF architecture field alias invariance (MPT / GPT-2 / Falcon) & unverified config guard
        mpt_cfg = dict(
            model_type="mpt",
            d_model=7168,
            n_heads=64,
            n_layers=48,
            max_seq_len=8192,
            attn_config={"attn_type": "multihead_attention"},
        )
        mpt_canonical = dict(
            model_type="llama",
            num_hidden_layers=48,
            hidden_size=7168,
            num_attention_heads=64,
            num_key_value_heads=64,
            max_position_embeddings=8192,
        )
        z_mpt = build_ucmc_manifest("mpt", mpt_cfg, hbm_gib=96.0, max_ctx_len=8192, max_running_reqs=32)["zero_tuning_bootstrap"]
        z_can = build_ucmc_manifest("mpt", mpt_canonical, hbm_gib=96.0, max_ctx_len=8192, max_running_reqs=32)["zero_tuning_bootstrap"]
        self.assertEqual(z_mpt["kv_budget_ledger"]["spec"]["num_layers"], 48)
        self.assertEqual(z_mpt["kv_budget_ledger"]["spec"]["hidden_size"], 7168)
        self.assertEqual(z_mpt["kv_budget_ledger"]["spec"]["num_kv_heads"], 64)
        self.assertEqual(z_mpt["kv_budget_ledger"]["spec"]["head_dim"], 112)
        self.assertGreaterEqual(z_mpt["full_concurrency_kv_check"]["projected_peak_gib"], 200.0)
        self.assertEqual(z_mpt["full_concurrency_kv_verdict"], "OOM_RISK")
        self.assertEqual(
            z_mpt["full_concurrency_kv_check"]["projected_peak_gib"],
            z_can["full_concurrency_kv_check"]["projected_peak_gib"],
        )

        gpt2_cfg = dict(model_type="gpt2", n_layer=48, n_embd=7168, n_head=64, n_positions=8192)
        z_gpt2 = build_ucmc_manifest("gpt2", gpt2_cfg, hbm_gib=96.0, max_ctx_len=8192, max_running_reqs=32)["zero_tuning_bootstrap"]
        self.assertEqual(
            z_gpt2["full_concurrency_kv_check"]["projected_peak_gib"],
            z_can["full_concurrency_kv_check"]["projected_peak_gib"],
        )

        falcon_mqa = dict(model_type="falcon", n_layer=32, hidden_size=4544, n_head=71, multi_query=True)
        z_falcon = build_ucmc_manifest("falcon", falcon_mqa, hbm_gib=96.0, max_ctx_len=2048, max_running_reqs=8)["zero_tuning_bootstrap"]
        self.assertEqual(z_falcon["kv_budget_ledger"]["spec"]["num_kv_heads"], 1)

        unknown_cfg = dict(model_type="unknown_custom_arch", weird_depth=80, weird_width=8192)
        z_unk = build_ucmc_manifest("unk", unknown_cfg, hbm_gib=96.0, max_ctx_len=128, max_running_reqs=1)["zero_tuning_bootstrap"]
        self.assertFalse(z_unk["config_dimensions_verified"])
        self.assertNotEqual(z_unk["kv_budget_verdict"], "SAFE")
        self.assertNotEqual(z_unk["full_concurrency_kv_verdict"], "SAFE")
        self.assertEqual(z_unk["full_concurrency_kv_verdict"], "UNVERIFIED_CONFIG")

    def test_per_request_page_aligned_concurrency_lower_bound(self) -> None:
        """Full-concurrency check MUST align pages per independent request: B * ceil(T / P) * P."""
        cfg = dict(model_type="llama", num_hidden_layers=32, hidden_size=4096, num_attention_heads=32)
        for reqs, ctx, exp_slots, min_gib in (
            (4096, 65, 4096 * 128, 148.0),
            (2304, 129, 2304 * 192, 127.0),
        ):
            z = build_ucmc_manifest("m", cfg, hbm_gib=96.0, max_ctx_len=ctx, max_running_reqs=reqs)["zero_tuning_bootstrap"]
            chk = z["full_concurrency_kv_check"]
            self.assertEqual(chk["allocated_tokens_page_aligned"], exp_slots)
            self.assertGreaterEqual(chk["projected_peak_gib"], min_gib)
            self.assertEqual(z["full_concurrency_kv_verdict"], "OOM_RISK")
            self.assertEqual(chk["verdict"], "OOM_RISK")
            # Direct helper agrees identically with pool check at exp_slots
            ledger = z["kv_budget_ledger"]
            direct = check_concurrent_kv_workload(ledger, max_ctx_len=ctx, max_running_reqs=reqs)
            pool_at_aligned = check_requested_kv_tokens(ledger, exp_slots)
            self.assertEqual(direct["allocated_tokens_page_aligned"], exp_slots)
            self.assertEqual(direct["projected_peak_gib"], pool_at_aligned["projected_peak_gib"])

    def test_bootstrap_dual_skip_env_consistency(self) -> None:
        """export_to_env=True MUST synchronize BOTH ALLINT4_SKIP_LAYERS and ALLINT4_MOE_SKIP_LAYERS."""
        saved = {k: os.environ.pop(k, None) for k in ("ALLINT4_SKIP_LAYERS", "ALLINT4_MOE_SKIP_LAYERS")}
        try:
            os.environ["ALLINT4_SKIP_LAYERS"] = "0"
            os.environ["ALLINT4_MOE_SKIP_LAYERS"] = "98,99"
            z = initialize_allint4_runtime(
                None, num_layers=5, device_name="test", use_cache=False, emit_banner=False,
            )
            self.assertEqual(z["skip_layers"], [0])
            self.assertEqual(os.environ.get("ALLINT4_SKIP_LAYERS"), "0")
            self.assertEqual(os.environ.get("ALLINT4_MOE_SKIP_LAYERS"), "0")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_mitm_scale_invariant_tiny_positive_rewards(self) -> None:
        """Exact MITM solver MUST be strictly positive-scale-invariant across full IEEE-754 range (1e-300 .. 2^1023)."""
        for val in (1e-15, 1e-100, 1e-300, 1e307):
            s = LayerSensitivityStat(0, 1.0, 1.0, 1.0, 1.0, val, 1.0, 0.0)
            r = solve_mckp_layer_guard([s], max_vram_overhead_pct=0.0)
            self.assertTrue(r["exact_solved"])
            self.assertEqual(r["skip_layers"], [0])
            self.assertEqual(r["sensitivity_captured_pct"], 100.0)

        for scale in (1.0, 2.0 ** 1023, 2.0 ** -1000):
            stats = [
                LayerSensitivityStat(i, 1.0, 1.0, 1.0, 1.0, scale * v, 1.0, 1.0)
                for i, v in enumerate((1.0, 1.0, 1.75))
            ]
            r = solve_mckp_layer_guard(stats, max_vram_overhead_pct=100.0, max_skip_layers=2)
            self.assertTrue(r["exact_solved"])
            self.assertEqual(r["skip_layers"], [0, 2])
            self.assertEqual(r["sensitivity_captured_pct"], 73.33)

        # Mixed-magnitude positive-reward full-set property (2^54 + 1 across MITM n=4 & Pareto DP n=23)
        for n_items in (4, 23):
            vals = [2.0 ** 54] + [1.0] * (n_items - 1)
            for cost, pct in ((0.0, 0.0), (1.0, 100.0)):
                st = [LayerSensitivityStat(i, 1.0, 1.0, 1.0, 1.0, v, 1.0, cost) for i, v in enumerate(vals)]
                res_mm = solve_mckp_layer_guard(st, max_vram_overhead_pct=pct)
                self.assertTrue(res_mm["exact_solved"])
                self.assertEqual(res_mm["skip_layers"], list(range(n_items)))
                self.assertEqual(res_mm["sensitivity_captured_pct"], 100.0)

        # Extreme exponent spread (2^1023 vs 2^-1074)
        st_ext = [
            LayerSensitivityStat(0, 1.0, 1.0, 1.0, 1.0, 2.0 ** 1023, 1.0, 0.0),
            LayerSensitivityStat(1, 1.0, 1.0, 1.0, 1.0, 2.0 ** -1074, 1.0, 0.0),
        ]
        res_ext = solve_mckp_layer_guard(st_ext, max_vram_overhead_pct=0.0)
        self.assertTrue(res_ext["exact_solved"])
        self.assertEqual(res_ext["skip_layers"], [0, 1])
        self.assertEqual(res_ext["sensitivity_captured_pct"], 100.0)

    def test_mla_requires_explicit_structural_evidence(self) -> None:
        """KV compression (MLA) MUST require explicit kv_lora_rank > 0 and NEVER be inferred from model/vendor name."""
        v1_cfg = dict(
            model_type="deepseek",
            architectures=["DeepseekForCausalLM"],
            num_hidden_layers=28,
            hidden_size=2048,
            num_attention_heads=16,
            num_key_value_heads=16,
            intermediate_size=10944,
            n_routed_experts=64,
            moe_intermediate_size=1408,
        )
        m_v1 = build_ucmc_manifest("v1", v1_cfg, hbm_gib=96.0, max_ctx_len=4096, max_running_reqs=256)
        z_v1 = m_v1["zero_tuning_bootstrap"]
        self.assertNotEqual(m_v1["source_species"], "mla_moe")
        self.assertEqual(m_v1["source_species"], "gqa_moe")
        self.assertEqual(m_v1["unified_fields"]["ctx_field"]["kv_type"], "gqa")
        self.assertGreaterEqual(z_v1["full_concurrency_kv_check"]["projected_peak_gib"], 135.0)
        self.assertEqual(z_v1["full_concurrency_kv_verdict"], "OOM_RISK")

        mla_cfg = dict(v1_cfg, model_type="deepseek_v3", kv_lora_rank=512, qk_rope_head_dim=64)
        m_mla = build_ucmc_manifest("v3", mla_cfg, hbm_gib=96.0, max_ctx_len=4096, max_running_reqs=256)
        self.assertEqual(m_mla["source_species"], "mla_moe")
        self.assertEqual(m_mla["unified_fields"]["ctx_field"]["kv_type"], "mla")

    def test_variable_length_concurrency_worst_case_and_exact_lengths(self) -> None:
        """Identical (total_tokens, num_requests) with variable lengths MUST NOT share an unproven equal-split SAFE verdict."""
        cfg = dict(model_type="llama", num_hidden_layers=32, hidden_size=4096, num_attention_heads=32)
        z = build_ucmc_manifest("m", cfg, hbm_gib=96.0, max_ctx_len=65, max_running_reqs=4096)["zero_tuning_bootstrap"]
        ledger = z["kv_budget_ledger"]
        lengths = [65] * 3072 + [61] * 1024

        wc = check_requested_kv_tokens(ledger, sum(lengths), num_requests=len(lengths))
        self.assertEqual(wc["allocated_tokens_page_aligned"], 520192)
        self.assertEqual(wc["verdict"], "OOM_RISK")

        exact_var = check_requested_kv_tokens(ledger, sum(lengths), request_lengths=lengths)
        self.assertEqual(exact_var["allocated_tokens_page_aligned"], 458752)
        self.assertEqual(exact_var["verdict"], "OOM_RISK")

        exact_eq = check_requested_kv_tokens(ledger, 262144, request_lengths=[64] * 4096)
        self.assertEqual(exact_eq["allocated_tokens_page_aligned"], 262144)
        self.assertEqual(exact_eq["verdict"], "SAFE")

        conc = check_concurrent_kv_workload(ledger, 65, 4096)
        self.assertEqual(conc["allocated_tokens_page_aligned"], 524288)
        self.assertEqual(conc["verdict"], "OOM_RISK")

        # Cross-concurrency SWA fixed-buffer re-accounting (b=1 vs b=128 ledger must agree)
        swa_cfg = dict(
            model_type="llama",
            num_hidden_layers=32,
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            sliding_window=16384,
            layer_types=["sliding_attention"] * 28 + ["full_attention"] * 4,
        )
        peaks = {}
        for b in (1, 128):
            zb = build_ucmc_manifest("m", swa_cfg, hbm_gib=96.0, max_ctx_len=16384, max_running_reqs=b)["zero_tuning_bootstrap"]
            q_len = check_requested_kv_tokens(zb["kv_budget_ledger"], request_lengths=[16384] * 128)
            q_con = check_concurrent_kv_workload(zb["kv_budget_ledger"], 16384, 128)
            self.assertEqual(q_len["verdict"], "OOM_RISK")
            self.assertGreaterEqual(q_len["projected_peak_gib"], 141.0)
            self.assertEqual(q_con["verdict"], "OOM_RISK")
            self.assertGreaterEqual(q_con["projected_peak_gib"], 141.0)
            peaks[b] = q_len["projected_peak_gib"]
        self.assertEqual(peaks[1], peaks[128])


if __name__ == "__main__":
    unittest.main(verbosity=2)
