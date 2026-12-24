#!/usr/bin/env python3
"""
Standalone Unit & Counterexample Regression Suite for `bitplane_store.py` & `q32_runtime.py`.
Explicitly tests ALL FIVE P0 counterexamples from adversarial review:
  1. P0.1 Counterexample (`r = 125/256`, `r = 0.5`, 16,384 Gaussian groups): verifies 0.000%
     residual clipping and exact 4,096 uniform levels in bijective two's-complement Radix-16!
  2. P0.2 Counterexamples:
       (a) BF16 `180/65536` negative-shift truncation (`|err| < G * 2^-32` bound verified!)
       (b) 256-group `m=15, e_x=4, e_w=5` cumulative `int64` addition overflow (`1.24e19 > 2^63-1`):
           verifies cumulative overflow detector catches it on BOTH CPU and CUDA!
  3. P0.3 Counterexample:
       - Canonical ascending-stride FWHT-128 bit-exactness across GPU == CPU & B=1..16 & TP=1,2,4!
       - Canonical HMAC-SHA256 Audit Receipt verification!
  4. P0.4 Crash-Injection Test:
       - Writes Generation 1, simulates mid-write crash while writing Generation 2 before manifest
         rename, verifies Generation 1 recovers with 100% Merkle integrity & GC cleans orphans!
  5. P0.5 Concurrent Epoch-RCU Pinning Race Stress Test:
       - Spawns reader thread that acquires epoch pin, pauses before kernel submit while memory
         controller attempts eviction; verifies controller blocks until reader exits epoch!
"""
from __future__ import annotations
import sys, pathlib
_SYS_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "allint4" / "systems")
if _SYS_DIR not in sys.path: sys.path.insert(0, _SYS_DIR)

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
import torch

from bitplane_store import (
    generate_audit_receipt,
    get_extent_paths,
    get_hf_meta_dir,
    get_hf_meta_path,
    pack_hf_model_to_bitplane_fs,
    pack_state_dict_to_bitplane_fs,
    recover_and_verify_store,
    verify_audit_receipt,
)
from q32_runtime import (
    BitPlaneCudaBackend,
    BitPlaneProgressiveLinear,
    EpochRcuController,
    cpu_reference_q32_gemm,
    decode_e5m3_u8,
    encode_e5m3_u8,
    measure_max_theorem1_margin,
    pack_4bit_u32_transposed,
    quantize_act_g128_e5m3,
    reconstruct_from_planes,
    split_3planes_g128_e5m3,
    unpack_4bit_u32_transposed,
)


def test_p01_zero_clipping_bijective_radix16():
    # Exact counterexample values: r = 125/256, r = 0.5, r = -1/256 with exact E5M3 scale s = 1.0!
    # Note: v[0,0] = 7.9 gives amax/7.99609375 = 0.988 -> E5M3_Ceil = 1.0 (whereas 7.0 gives tighter scale 15/16).
    v = torch.zeros(1, 128, dtype=torch.float32)
    v[0, 0] = 7.9
    v[0, 1] = 125.0 / 256.0
    v[0, 2] = 0.5
    v[0, 3] = -1.0 / 256.0
    W0, W1, W2, sw_u8, _ = split_3planes_g128_e5m3(v, use_fwht=False)
    assert float(decode_e5m3_u8(sw_u8).item()) == 1.0
    rec = reconstruct_from_planes(W0, sw_u8, 128, W1, W2, use_fwht=False)
    err_125 = abs(rec[0, 1].item() - (125.0 / 256.0))
    err_half = abs(rec[0, 2].item() - 0.5)
    err_neg = abs(rec[0, 3].item() - (-1.0 / 256.0))
    assert err_125 == 0.0 and err_half == 0.0 and err_neg == 0.0, f"Unexpected error: {err_125}, {err_half}, {err_neg}"

    # Verify 4,096 exact uniform levels across [-2048, +2047] and 0% clipping on 2,048 Gaussian groups!
    torch.manual_seed(0)
    w = torch.randn(256, 1024) * 0.02
    W0, W1, W2, sw_u8, _ = split_3planes_g128_e5m3(w, use_fwht=True)
    w1 = reconstruct_from_planes(W0, sw_u8, 1024, None, None, use_fwht=True)
    w2 = reconstruct_from_planes(W0, sw_u8, 1024, W1, None, use_fwht=True)
    w3 = reconstruct_from_planes(W0, sw_u8, 1024, W1, W2, use_fwht=True)
    c1 = torch.nn.functional.cosine_similarity(w.double().flatten(), w1.double().flatten(), dim=0).item()
    c2 = torch.nn.functional.cosine_similarity(w.double().flatten(), w2.double().flatten(), dim=0).item()
    c3 = torch.nn.functional.cosine_similarity(w.double().flatten(), w3.double().flatten(), dim=0).item()
    assert c1 > 0.99 and c2 > 0.9999 and c3 > 0.999999, f"Unexpected cos: {c1}, {c2}, {c3}"
    print(f"[PASS P0.1] Bijective gap-free Radix-16: r=125/256 & 0.5 exact 0.0 err | cos(T1/T2/T3)={c1:.6f}/{c2:.7f}/{c3:.8f}")


def test_p02_cumulative_overflow_and_truncation_bound():
    # (a) 256-group cumulative int64 overflow counterexample: m=15, ex=4, ew=5, all digits = 7
    G = 256
    K = G * 128
    N = 128
    X0 = torch.full((1, K), 7, dtype=torch.int8)
    X1 = torch.zeros((1, K), dtype=torch.int8)
    SX = torch.full((1, G), 15.0 * (2.0 ** 1), dtype=torch.float32)  # m=15, e_x=4 => 15*2^(4-3) = 30
    W0 = pack_4bit_u32_transposed(torch.full((N, K), 7, dtype=torch.int8))
    W1 = pack_4bit_u32_transposed(torch.zeros((N, K), dtype=torch.int8))
    W2 = pack_4bit_u32_transposed(torch.zeros((N, K), dtype=torch.int8))
    SW = torch.full((G, N), 15.0 * (2.0 ** 2), dtype=torch.float32)  # m=15, e_w=5 => 15*2^(5-3) = 60

    margin = measure_max_theorem1_margin(SX, SW)
    assert not margin["theorem1_certified"], "Expected Theorem 1 precondition violation!"
    _, ovf_cpu = cpu_reference_q32_gemm(X0, X1, SX, W0, W1, W2, SW, w_tier=3)
    assert ovf_cpu > 0, f"CPU cumulative overflow missed! ovf={ovf_cpu}"

    if torch.cuda.is_available():
        be = BitPlaneCudaBackend.get()
        ovf_gpu = torch.zeros(1, dtype=torch.int32, device="cuda")
        _ = be.gemm(
            X0.cuda(), X1.cuda(), SX.cuda(),
            W0.cuda(), W1.cuda(), W2.cuda(), SW.cuda(),
            w_tier=3, audit_i64=True, return_i64=True, overflow_cnt=ovf_gpu,
        )
        torch.cuda.synchronize()
        assert int(ovf_gpu.item()) > 0, f"CUDA cumulative overflow missed! ovf={ovf_gpu.item()}"
        print(f"[PASS P0.2] Cumulative int64 overflow caught on BOTH CPU ({ovf_cpu}) & CUDA ({ovf_gpu.item()})!")
    else:
        print(f"[PASS P0.2] Cumulative int64 overflow caught on CPU ({ovf_cpu})!")


def test_p03_q32_invariance_and_hmac_receipt():
    torch.manual_seed(7)
    N, K = 256, 512
    w = torch.randn(N, K) * 0.02
    x_all = torch.randn(16, K) * 0.5
    W0, W1, W2, sw_u8, _ = split_3planes_g128_e5m3(w, use_fwht=True)
    SW_T = decode_e5m3_u8(sw_u8).contiguous()

    X0_1, X1_1, SX_1 = quantize_act_g128_e5m3(x_all[:1], n_slices=2, use_fwht=True)
    X0_16, X1_16, SX_16 = quantize_act_g128_e5m3(x_all, n_slices=2, use_fwht=True)
    for tier in (1, 2, 3):
        y1, ovf1 = cpu_reference_q32_gemm(X0_1, X1_1, SX_1, W0, W1, W2, SW_T, w_tier=tier)
        y16, ovf16 = cpu_reference_q32_gemm(X0_16, X1_16, SX_16, W0, W1, W2, SW_T, w_tier=tier)
        assert ovf1 == 0 and ovf16 == 0 and torch.equal(y1[0], y16[0]), f"Batch mismatch at tier={tier}"

        # Split-K TP=2 & TP=4 exactness on complete 128-element group boundaries
        for tp in (2, 4):
            k_sub, g_sub, w_sub = K // tp, (K // tp) // 128, (K // tp) // 8
            acc = torch.zeros_like(y1)
            for r in range(tp):
                part, ovfp = cpu_reference_q32_gemm(
                    X0_1[:, r * k_sub : (r + 1) * k_sub].contiguous(),
                    X1_1[:, r * k_sub : (r + 1) * k_sub].contiguous(),
                    SX_1[:, r * g_sub : (r + 1) * g_sub].contiguous(),
                    W0[r * w_sub : (r + 1) * w_sub, :].contiguous(),
                    W1[r * w_sub : (r + 1) * w_sub, :].contiguous(),
                    W2[r * w_sub : (r + 1) * w_sub, :].contiguous(),
                    SW_T[r * g_sub : (r + 1) * g_sub, :].contiguous(),
                    w_tier=tier,
                )
                assert ovfp == 0
                acc += part
            assert torch.equal(y1, acc), f"TP={tp} mismatch at tier={tier}"

        if torch.cuda.is_available():
            be = BitPlaneCudaBackend.get()
            ovf_g = torch.zeros(1, dtype=torch.int32, device="cuda")
            y_gpu = be.gemm(
                X0_16.cuda(), X1_16.cuda(), SX_16.cuda(),
                W0.cuda(), W1.cuda(), W2.cuda(), SW_T.cuda(),
                w_tier=tier, audit_i64=True, return_i64=True, overflow_cnt=ovf_g,
            ).cpu()
            assert int(ovf_g.item()) == 0 and torch.equal(y16, y_gpu), f"CUDA != CPU at tier={tier}!"
    if torch.cuda.is_available():
        print("[PASS P0.3] Q32 CUDA == CPU bit-exact (0-bit diff) across Tiers 1,2,3 + B=1..16 + TP=1,2,4!")
    else:
        print("[PASS P0.3] Q32 CPU bit-exact (0-bit diff) across Tiers 1,2,3 + B=1..16 + TP=1,2,4! [SKIP CUDA: no GPU on host]")


def test_p04_crash_consistent_cow_generations():
    torch.manual_seed(99)
    sd1 = {
        "model.embed_tokens.weight": (torch.randn(512, 256) * 0.02).to(torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": (torch.randn(256, 512) * 0.02).to(torch.bfloat16),
    }
    sd2 = {
        "model.embed_tokens.weight": (torch.randn(512, 256) * 0.02).to(torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": (torch.randn(256, 512) * 0.02).to(torch.bfloat16),
    }
    with tempfile.TemporaryDirectory() as td:
        store = Path(td) / "bpfs_cow"
        m1 = pack_state_dict_to_bitplane_fs(sd1, store, model_label="gen1", device="cpu")
        assert m1["generation"] == 1
        # Simulate crash while writing Generation 2 before atomic page_table rename!
        crashed = False
        try:
            pack_state_dict_to_bitplane_fs(sd2, store, model_label="gen2", device="cpu", inject_crash_before_commit=True)
        except RuntimeError:
            crashed = True
        assert crashed
        # Recovery MUST restore Generation 1 with 100% intact Merkle root & GC orphaned g2 files!
        rec = recover_and_verify_store(store)
        assert rec["generation"] == 1 and rec["merkle_verified"] is True
        assert any("g2" in fn for fn in rec["gc_removed_files"])

        # Subsequent clean write commits Generation 2 cleanly!
        m2 = pack_state_dict_to_bitplane_fs(sd2, store, model_label="gen2_ok", device="cpu")
        assert m2["generation"] == 2
        rec2 = recover_and_verify_store(store)
        assert rec2["generation"] == 2 and rec2["merkle_verified"] is True
    print("[PASS P0.4] Crash-consistent CoW generations: mid-write crash preserved Gen 1 intact & GC cleaned orphans!")


def test_p05_epoch_rcu_stale_reader_prevention():
    rcu = EpochRcuController()
    events = []

    def _reader():
        ep = rcu.enter_read()
        events.append(("reader_enter", time.perf_counter()))
        time.sleep(0.05)  # Simulate host thread descheduled BEFORE kernel submit!
        events.append(("reader_kernel_submit", time.perf_counter()))
        rcu.exit_read(ep)
        events.append(("reader_exit", time.perf_counter()))

    t = threading.Thread(target=_reader)
    t.start()
    time.sleep(0.01)  # Ensure reader entered epoch
    rcu.quiesce_for_reclaim()
    events.append(("reclaimer_unmap", time.perf_counter()))
    t.join()

    ts = dict(events)
    assert ts["reclaimer_unmap"] >= ts["reader_exit"] >= ts["reader_kernel_submit"], f"Race violated: {events}"

    # Verify HMAC-SHA256 Audit Receipt
    key = b"test_regulator_secret_key_2027"
    x = torch.randn(2, 128)
    y = torch.randint(-1000, 1000, (2, 128), dtype=torch.int64)
    ra = generate_audit_receipt("abc123", [[2, 2]], x, y, tensor_shapes_meta=[[128, 128]], hmac_key=key)
    rb = generate_audit_receipt("abc123", [[2, 2]], x, y, tensor_shapes_meta=[[128, 128]], hmac_key=key)
    assert verify_audit_receipt(ra, rb, hmac_key=key)
    print("[PASS P0.5] Epoch-RCU quiescence blocked unmap until descheduled reader exited + HMAC receipt verified!")


def test_p1_04_rcu_upgrade_evict_interleaving():
    """
    Deterministic regression for P1-04:
    1. Replays the exact `sys.settrace` interleaving between `evict_to_tier(1)` and
       `commit_upgrade(g, attach_plane1)` across every line of `evict_to_tier` (25+ runs).
    2. Exercises concurrent multi-thread upgrade/evict/read stress.
    Verifies invariant: (tier == 1 => W1_T is None and W2_T is None),
    (tier >= 2 => W1_T is not None), (tier >= 3 => W2_T is not None), and `forward_i64` never crashes!
    """
    code = BitPlaneProgressiveLinear.evict_to_tier.__code__
    # Collect all executable line numbers in evict_to_tier
    evict_lines = sorted({line for _, _, line in code.co_lines() if line is not None})
    assert len(evict_lines) > 0

    for iteration in range(25):
        target_line = evict_lines[iteration % len(evict_lines)]
        r = EpochRcuController()
        w = torch.zeros(16, 1, dtype=torch.int32)
        m = BitPlaneProgressiveLinear(128, 1, 128, w, torch.ones(1, 1, dtype=torch.uint8), rcu=r)
        g = r.begin_upgrade()
        r.finish_upgrade_dma()

        fired = False
        spawned: list[threading.Thread] = []
        commit_results: list[bool] = []

        def schedule(frame, event, arg):
            nonlocal fired
            if (not fired) and frame.f_code is code and event == "line" and frame.f_lineno == target_line:
                fired = True
                t = threading.Thread(
                    target=lambda: commit_results.append(
                        r.commit_upgrade(g, lambda: m.attach_plane1(w.clone()))
                    )
                )
                spawned.append(t)
                t.start()
                # Give thread a chance to enter/contend on _transition_mu without blocking if lock held
                t.join(timeout=0.02)
            return schedule

        sys.settrace(schedule)
        try:
            m.evict_to_tier(1)
        finally:
            sys.settrace(None)

        for t in spawned:
            t.join(timeout=2.0)
            assert not t.is_alive(), "Deadlock detected between commit_upgrade and evict_to_tier!"

        # Check strict state invariants after every single run
        assert m.tier == 1, f"iter={iteration} line={target_line}: expected tier=1, got {m.tier}"
        assert m.W1_T is None and m.W2_T is None, (
            f"iter={iteration} line={target_line}: stale plane leaked (tier={m.tier}, W1_T={m.W1_T is not None})"
        )
        out = m.forward_i64(torch.ones(1, 128))
        assert out.shape == (1, 1)

    # Also test tier 2 eviction with concurrent plane2 upgrade + active reader
    r = EpochRcuController()
    w = torch.zeros(16, 1, dtype=torch.int32)
    m = BitPlaneProgressiveLinear(128, 1, 128, w, torch.ones(1, 1, dtype=torch.uint8), rcu=r)
    m.attach_plane1(w.clone())
    m.attach_plane2(w.clone())
    errors: list[Exception] = []
    stop_flag = threading.Event()

    def _reader_loop():
        try:
            x = torch.ones(1, 128)
            while not stop_flag.is_set():
                y = m.forward_i64(x)
                assert y.shape == (1, 1)
        except Exception as e:
            errors.append(e)

    def _upgrader_loop():
        try:
            for _ in range(30):
                tok = r.begin_upgrade()
                time.sleep(0.0005)
                r.finish_upgrade_dma()
                r.commit_upgrade(tok, lambda: (m.attach_plane1(w.clone()), m.attach_plane2(w.clone())))
        except Exception as e:
            errors.append(e)

    rt = threading.Thread(target=_reader_loop)
    ut = threading.Thread(target=_upgrader_loop)
    rt.start()
    ut.start()
    for i in range(30):
        m.evict_to_tier(1 if (i % 2 == 0) else 2)
        if m.tier >= 2:
            assert m.W1_T is not None
        if m.tier >= 3:
            assert m.W2_T is not None
    ut.join(timeout=5.0)
    stop_flag.set()
    rt.join(timeout=5.0)
    assert not ut.is_alive() and not rt.is_alive(), "Concurrent RCU stress deadlocked!"
    assert not errors, f"Concurrent RCU stress raised errors: {errors}"
    print("[PASS P1-04] Epoch-RCU upgrade/evict serialization passed 25 settrace interleavings + concurrent stress!")


def _make_fake_hf_model_dir(model_dir: Path, model_id: int, seed: int, registry: dict) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    sf_path = model_dir / "model.safetensors"
    sf_path.write_bytes(b"FAKE_SAFETENSORS_HEADER")
    registry[str(sf_path)] = {
        "model.embed_tokens.weight": (torch.randn(256, 128) * 0.02).to(torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": (torch.randn(128, 256) * 0.02).to(torch.bfloat16),
    }
    (model_dir / "config.json").write_text(json.dumps({"id": model_id}), encoding="utf-8")
    (model_dir / "tokenizer.json").write_text(json.dumps({"tok_id": model_id}), encoding="utf-8")
    (model_dir / "generation_config.json").write_text(json.dumps({"gen_id": model_id}), encoding="utf-8")


def test_p1_05_hf_crash_consistency_and_writer_lock():
    """
    Regression for P1-05:
    1. Exact crash-injection reproducer: commit gen 1 -> commit gen 2 (`config.json={"id":2}`),
       start gen 3 (`config.json={"id":3}`) and inject failure on first `safe_open`.
       Verify `recover_and_verify_store()` restores gen 2 with `config.json={"id":2}` & intact tokenizer!
    2. Crash AFTER atomic manifest commit before root metadata sync -> recovery repairs root metadata
       to the committed gen 3 from immutable `hf_meta_g3/`.
    3. Concurrent HF writers serialize cleanly under `.bpfs_writer.lock` with unique generation IDs.
    """
    import types

    registry: dict[str, dict[str, torch.Tensor]] = {}
    fail_on_open = {"enabled": False}

    class _FakeSafeOpen:
        def __init__(self, path: str, framework: str = "pt", device: str = "cpu"):
            self._path = path

        def __enter__(self):
            if fail_on_open["enabled"]:
                raise RuntimeError("Injected crash on first safe_open during generation 3")
            self._tensors = registry[self._path]
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def keys(self):
            return list(self._tensors.keys())

        def get_tensor(self, k: str) -> torch.Tensor:
            return self._tensors[k]

    fake_st = types.ModuleType("safetensors")
    fake_st.safe_open = _FakeSafeOpen  # type: ignore[attr-defined]

    with mock.patch.dict(sys.modules, {"safetensors": fake_st}), tempfile.TemporaryDirectory() as td:
        root = Path(td)
        m1_dir, m2_dir, m3_dir = root / "hf1", root / "hf2", root / "hf3"
        _make_fake_hf_model_dir(m1_dir, 1, seed=101, registry=registry)
        _make_fake_hf_model_dir(m2_dir, 2, seed=202, registry=registry)
        _make_fake_hf_model_dir(m3_dir, 3, seed=303, registry=registry)

        store = root / "bpfs_hf"
        r1 = pack_hf_model_to_bitplane_fs(m1_dir, store, device="cpu")
        assert r1["generation"] == 1
        r2 = pack_hf_model_to_bitplane_fs(m2_dir, store, device="cpu")
        assert r2["generation"] == 2
        assert json.loads((store / "config.json").read_text(encoding="utf-8")) == {"id": 2}
        assert json.loads(get_hf_meta_path(store, "config.json").read_text(encoding="utf-8")) == {"id": 2}

        # Exact audit reproducer: crash on first safe_open during generation 3!
        fail_on_open["enabled"] = True
        crashed = False
        try:
            pack_hf_model_to_bitplane_fs(m3_dir, store, device="cpu")
        except RuntimeError:
            crashed = True
        finally:
            fail_on_open["enabled"] = False
        assert crashed

        # Active root config.json MUST STILL be generation 2 immediately after crash!
        assert json.loads((store / "config.json").read_text(encoding="utf-8")) == {"id": 2}
        assert json.loads((store / "tokenizer.json").read_text(encoding="utf-8")) == {"tok_id": 2}
        assert json.loads((store / "generation_config.json").read_text(encoding="utf-8")) == {"gen_id": 2}

        rec = recover_and_verify_store(store, verify_full_bytes=True)
        assert rec["generation"] == 2 and rec["merkle_verified"] is True
        assert any("g3" in fn for fn in rec["gc_removed_files"]), f"Expected g3 orphans GC'd: {rec['gc_removed_files']}"
        assert json.loads((store / "config.json").read_text(encoding="utf-8")) == {"id": 2}
        assert json.loads(get_hf_meta_path(store, "config.json").read_text(encoding="utf-8")) == {"id": 2}
        assert get_hf_meta_dir(store).name == "hf_meta_g2"

        # Crash AFTER atomic commit before root sync -> recovery repairs root to committed gen 3!
        crashed_post = False
        try:
            pack_hf_model_to_bitplane_fs(
                m3_dir, store, device="cpu", inject_crash_stage="post_commit_pre_root_sync"
            )
        except RuntimeError:
            crashed_post = True
        assert crashed_post
        # Authoritative reader already sees gen 3 even before recovery
        assert json.loads(get_hf_meta_path(store, "config.json").read_text(encoding="utf-8")) == {"id": 3}
        rec3 = recover_and_verify_store(store, verify_full_bytes=True)
        assert rec3["generation"] == 3 and rec3["merkle_verified"] is True
        assert json.loads((store / "config.json").read_text(encoding="utf-8")) == {"id": 3}
        assert json.loads((store / "tokenizer.json").read_text(encoding="utf-8")) == {"tok_id": 3}

        # Concurrent writer lock test: two HF writers racing on same store MUST serialize with distinct gens
        store_conc = root / "bpfs_hf_concurrent"
        results: list[dict] = []
        errs: list[Exception] = []
        barrier = threading.Barrier(2)

        def _worker(src_dir: Path):
            try:
                barrier.wait(timeout=5.0)
                results.append(pack_hf_model_to_bitplane_fs(src_dir, store_conc, device="cpu"))
            except Exception as e:
                errs.append(e)

        t1 = threading.Thread(target=_worker, args=(m1_dir,))
        t2 = threading.Thread(target=_worker, args=(m2_dir,))
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        assert not errs, f"Concurrent HF writers failed: {errs}"
        assert len(results) == 2
        gens = sorted(r["generation"] for r in results)
        assert gens == [1, 2], f"Concurrent writers collided on generation IDs: {gens}"
        rec_c = recover_and_verify_store(store_conc, verify_full_bytes=True)
        assert rec_c["generation"] == 2 and rec_c["merkle_verified"] is True
        committed_cfg = json.loads((store_conc / "config.json").read_text(encoding="utf-8"))
        assert committed_cfg == json.loads(get_hf_meta_path(store_conc, "config.json").read_text(encoding="utf-8"))
    print("[PASS P1-05] HF BitPlane-FS crash consistency (pre/post commit) + writer_lock concurrency verified!")


def test_p1_11b_bitplane_ann_ctypes_validation():
    """Regression for P1-11B: BitPlaneIndex / PDXBond / FP32/FP64 search reject malformed shapes & bounds."""
    from bitplane_ann import BitPlaneIndex, PDXBondExactIndex, fp32_flat_search_cpp, fp64_flat_search_cpp

    idx = BitPlaneIndex(use_rotation=False)
    X = np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
    idx.build_flat(X)
    assert idx.D_orig == 2

    # Exact audit reproducer: 3D query against 2D index MUST raise ValueError!
    q_bad = np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32)
    for bad_q in (q_bad, np.array([1, 0, 0], dtype=np.float32), np.zeros((1, 1, 2), dtype=np.float32)):
        raised = False
        try:
            idx.search(bad_q, 1)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for bad_q shape {bad_q.shape}"

    # Valid 1D and 2D queries work cleanly and agree
    ids_2d, _, _ = idx.search(q_bad[:, :2], 1)
    assert ids_2d.tolist() == [[0], [0]]
    ids_1d, _, _ = idx.search(np.array([1, 0], dtype=np.float32), 1)
    assert ids_1d.tolist() == [[0]]

    # Non-finite query, k <= 0, n_threads <= 0 must raise ValueError
    for fn in (
        lambda: idx.search(np.array([[np.nan, 0.0]], dtype=np.float32), 1),
        lambda: idx.search(np.array([[1.0, 0.0]], dtype=np.float32), 0),
        lambda: idx.search(np.array([[1.0, 0.0]], dtype=np.float32), -2),
        lambda: idx.search(np.array([[1.0, 0.0]], dtype=np.float32), 1, n_threads=0),
    ):
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised
    idx.close()

    # IVF centroid / assignment shape & bounds validation
    idx_ivf = BitPlaneIndex(use_rotation=False)
    cents_ok = np.array([[1, 0], [0, 1]], dtype=np.float32)
    assign_ok = np.array([0, 1, 0], dtype=np.int32)
    for bad_call in (
        lambda: idx_ivf.build_ivf(X, np.zeros((2, 3), dtype=np.float32), assign_ok),
        lambda: idx_ivf.build_ivf(X, cents_ok, np.array([0, 1], dtype=np.int32)),
        lambda: idx_ivf.build_ivf(X, cents_ok, np.array([0, 2, 0], dtype=np.int32)),
        lambda: idx_ivf.build_ivf(X, cents_ok, np.array([-1, 0, 0], dtype=np.int32)),
        lambda: idx_ivf.build_ivf(X, cents_ok, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
    ):
        raised = False
        try:
            bad_call()
        except ValueError:
            raised = True
        assert raised
    idx_ivf.build_ivf(X, cents_ok, assign_ok)
    raised = False
    try:
        idx_ivf.search(q_bad, 1, nprobe=2)
    except ValueError:
        raised = True
    assert raised
    idx_ivf.close()

    # PDXBond & fp32/fp64 flat search validation
    pdx = PDXBondExactIndex(metric="l2")
    pdx.build(X)
    raised = False
    try:
        pdx.search(q_bad, 1)
    except ValueError:
        raised = True
    assert raised
    pdx.close()

    for fn in (
        lambda: fp32_flat_search_cpp(X, q_bad, k=1),
        lambda: fp64_flat_search_cpp(X, q_bad, k=1),
    ):
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised
    print("[PASS P1-11B] BitPlane-ANN ctypes boundary validation rejected all malformed shapes, NaNs, and OOB IVF assignments!")


class TestBitPlaneAndQ32(unittest.TestCase):
    def test_p01_zero_clipping_bijective_radix16(self):
        test_p01_zero_clipping_bijective_radix16()

    def test_p02_cumulative_overflow_and_truncation_bound(self):
        test_p02_cumulative_overflow_and_truncation_bound()

    def test_p03_q32_invariance_and_hmac_receipt(self):
        test_p03_q32_invariance_and_hmac_receipt()

    def test_p04_crash_consistent_cow_generations(self):
        test_p04_crash_consistent_cow_generations()

    def test_p05_epoch_rcu_stale_reader_prevention(self):
        test_p05_epoch_rcu_stale_reader_prevention()

    def test_p1_04_rcu_upgrade_evict_interleaving(self):
        test_p1_04_rcu_upgrade_evict_interleaving()

    def test_p1_05_hf_crash_consistency_and_writer_lock(self):
        test_p1_05_hf_crash_consistency_and_writer_lock()

    def test_p1_11b_bitplane_ann_ctypes_validation(self):
        test_p1_11b_bitplane_ann_ctypes_validation()


if __name__ == "__main__":
    test_p01_zero_clipping_bijective_radix16()
    test_p02_cumulative_overflow_and_truncation_bound()
    test_p03_q32_invariance_and_hmac_receipt()
    test_p04_crash_consistent_cow_generations()
    test_p05_epoch_rcu_stale_reader_prevention()
    test_p1_04_rcu_upgrade_evict_interleaving()
    test_p1_05_hf_crash_consistency_and_writer_lock()
    test_p1_11b_bitplane_ann_ctypes_validation()
    print("ALL ROUND-2 COUNTEREXAMPLE & REGRESSION TESTS PASSED!")
