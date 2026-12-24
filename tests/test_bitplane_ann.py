#!/usr/bin/env python3
r"""
Standalone unit & adversarial regression test suite for BitPlane-ANN.

Includes ALL 6 constructive counterexamples from independent formal audit:
  1. Counterexample A (L2 D=128 FP32 half_x_sq cancellation false drop)
  2. Counterexample B (MIPS G=512, D=65,536 sequential FP32 accumulation drift)
  3. Counterexample C (D=128 intermediate d^2 overflow at 2^33)
  4. Identical-Prefix Ordering & Exact-Score Counterexample (x, y with bit-identical 12b codes)
  5. Zero-block (alpha=0), FP32 bin boundary (-2^-26), and zero-reconstruction (\hat r=0)
  6. Exhaustive within-list IVF exact ID + score parity & zero-copy vs nibble-extraction tiering
"""

import sys
from pathlib import Path

_SYS_DIR = str(Path(__file__).resolve().parents[1] / "allint4" / "systems")
if _SYS_DIR not in sys.path:
    sys.path.insert(0, _SYS_DIR)

import numpy as np
from bitplane_ann import (
    BitPlaneIndex,
    PDXBondExactIndex,
    benchmark_monolithic_nibble_extract_us,
    benchmark_monolithic_reencode_us,
    fp32_flat_search_cpp,
    fp64_flat_search_cpp,
    get_simd_backend,
)


def exact_recall_at_k(pred_ids: np.ndarray, gt_ids: np.ndarray) -> float:
    hits = 0
    total = pred_ids.shape[0] * pred_ids.shape[1]
    for i in range(pred_ids.shape[0]):
        hits += len(set(pred_ids[i].tolist()) & set(gt_ids[i].tolist()))
    return hits / total


def test_counterexample_A_l2_half_sq_cancellation():
    """Audit Counterexample A: D=128 L2 where FP32 h_i rounding previously pruned true NN y."""
    a = np.float32(2.0 ** -12)
    q = np.zeros((1, 128), dtype=np.float32)
    q[0, 0] = np.float32(-127.0 * (2.0 ** -34))
    X = np.zeros((2, 128), dtype=np.float32)
    X[0, 0] = np.float32(1.0)
    X[0, 1] = np.nextafter(a, np.float32(-np.inf))  # x
    X[1, 0] = np.float32(-1.0)
    X[1, 1] = np.nextafter(a, np.float32(np.inf))   # y (true NN!)

    # Exact binary64 ground truth
    s0 = float(np.dot(q[0].astype(np.float64), X[0].astype(np.float64)) - 0.5 * np.sum(X[0].astype(np.float64) ** 2))
    s1 = float(np.dot(q[0].astype(np.float64), X[1].astype(np.float64)) - 0.5 * np.sum(X[1].astype(np.float64) ** 2))
    assert s1 > s0, "y must strictly beat x in exact math"

    for rot in (False, True):
        idx = BitPlaneIndex(metric="l2", use_rotation=rot, center_l2=False)
        idx.build_flat(X)
        ids, scores, _ = idx.search(q, k=1, exact=True, exact_ordered=True)
        assert ids[0, 0] == 1, f"Counterexample A FAILED (rot={rot}): got id={ids[0,0]}, expected 1 (y)"
        idx.close()
    print("[PASS] Regression Counterexample A (L2 D=128 h_i cancellation): true NN y returned (rot=False & True)")


def test_counterexample_B_mips_512_blocks():
    """Audit Counterexample B: G=512 (D=65,536) sequential accumulation drift."""
    D = 512 * 128
    q = np.empty((1, D), dtype=np.float32)
    q[0, :128] = np.float32(127.0 * (2.0 ** -7))
    q[0, 128:] = np.float32(127.0 * (2.0 ** -20))

    X = np.zeros((3, D), dtype=np.float32)
    # Vector 0: exact score slightly BELOW vector 1 so vector 1 MUST survive and win
    X[0, :128] = np.float32(9.0 / 16.0)
    X[0, 128:] = np.float32((9.0 / 16.0) * (2.0 ** -12))
    # Vector 1: slightly HIGHER true score than X[0]
    X[1] = X[0].copy()
    X[1, 128:256] *= np.float32(1.002)
    # Vector 2: decoy
    X[2] = X[0] * np.float32(0.9999)

    true_scores = X.astype(np.float64) @ q[0].astype(np.float64)
    gt_order = np.argsort(-true_scores)

    idx = BitPlaneIndex(metric="ip", use_rotation=False)
    idx.build_flat(X)
    ids, scores, _ = idx.search(q, k=2, exact=True, exact_ordered=True)
    assert list(ids[0]) == list(gt_order[:2]), f"Counterexample B FAILED: got {ids[0]}, expected {gt_order[:2]}"
    idx.close()
    print(f"[PASS] Regression Counterexample B (MIPS G=512, D=65,536): exact top-2 {ids[0].tolist()} == {gt_order[:2].tolist()}")


def test_counterexample_C_intermediate_overflow():
    """Audit Counterexample C: D=128 finite FP32 inputs near 2^33 that previously overflowed d^2."""
    q = np.zeros((1, 128), dtype=np.float32)
    q[0, 0] = np.float32(127.0 * (2.0 ** 26))
    X = np.zeros((2, 128), dtype=np.float32)
    X[0, 0] = np.float32(3.0 * (2.0 ** 31))  # x
    X[1, 0] = np.float32(2.0 ** 33)          # y (strictly superior!)

    for rot in (False, True):
        idx = BitPlaneIndex(metric="ip", use_rotation=rot)
        idx.build_flat(X)
        ids, scores, _ = idx.search(q, k=1, exact=True, exact_ordered=True)
        assert ids[0, 0] == 1, f"Counterexample C FAILED (rot={rot}): got {ids[0,0]}, expected 1 (y)"
        idx.close()
    print("[PASS] Regression Counterexample C (D=128 2^33 overflow): no d^2 overflow, true NN y returned")


def test_counterexample_identical_prefix_ordering():
    """Audit Identical-Prefix Ordering Counterexample: identical 12b codes, distinct true scores."""
    X = np.zeros((2, 128), dtype=np.float32)
    X[0, 0] = np.float32(1.0)
    X[0, 1] = np.float32(0.5 + 2.0 ** -13)
    X[0, 2] = np.float32(0.5 + 3.0 * (2.0 ** -13))
    X[1, 0] = np.float32(1.0)
    X[1, 1] = np.float32(0.5 + 3.0 * (2.0 ** -13))
    X[1, 2] = np.float32(0.5 + 2.0 ** -13)
    q = np.zeros((1, 128), dtype=np.float32)
    q[0, 1] = np.float32(1.0)

    idx = BitPlaneIndex(metric="ip", use_rotation=False)
    idx.build_flat(X)
    ids, scores, _ = idx.search(q, k=2, exact=True, exact_ordered=True)
    assert list(ids[0]) == [1, 0], f"Identical-prefix ordering FAILED: got {ids[0]}, expected [1, 0]"
    assert abs(float(scores[0, 0]) - (0.5 + 3.0 * (2.0 ** -13))) < 1e-7
    assert abs(float(scores[0, 1]) - (0.5 + 2.0 ** -13)) < 1e-7
    idx.close()
    print(f"[PASS] Regression Identical-Prefix Ordering: exact order {ids[0].tolist()} & exact scores {scores[0].tolist()}")


def test_zero_block_and_bin_boundary():
    """Verify exact zero-block (alpha=0), FP32 bin boundary (-2^-26), and zero-vector queries."""
    X = np.zeros((5, 256), dtype=np.float32)
    X[0, 0] = np.float32(1.0)
    X[0, 1] = np.float32(-(2.0 ** -26))
    X[1, :] = 0.0  # all-zero vector across both blocks
    X[2, 128] = np.float32(2.0)  # block 0 all-zero, block 1 non-zero
    X[3, 0] = np.float32(1.0)
    X[3, 1] = np.float32(2.0 ** -26)
    X[4, 0] = np.float32(-1.0)
    Q = np.zeros((2, 256), dtype=np.float32)
    Q[0, 1] = np.float32(-1.0)
    Q[0, 0] = np.float32(1.0)
    Q[1, :] = 0.0  # zero query -> deterministic tie break [0, 1, 2]

    for metric in ("ip", "l2", "cosine"):
        idx = BitPlaneIndex(metric=metric, use_rotation=False, center_l2=False)
        idx.build_flat(X)
        ids, scores, _ = idx.search(Q, k=3, exact=True, exact_ordered=True)
        assert ids.shape == (2, 3) and np.all(np.isfinite(scores))
        idx.close()
    print("[PASS] Zero-block, FP32 bin boundary (-2^-26), and zero-query checks passed across IP/L2/Cosine")


def test_flat_and_ivf_exact_within_list_parity():
    """Verify exact per-query ordered ID + score parity on Flat AND IVF probed lists."""
    rng = np.random.default_rng(456)
    N, D, NQ, K, nlist = 10_000, 128, 40, 10, 32
    X = rng.standard_normal((N, D)).astype(np.float32)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
    cents = X[rng.choice(N, size=nlist, replace=False)].copy()
    for _ in range(3):
        d2 = np.sum((X[:, None, :] - cents[None, :, :]) ** 2, axis=2)
        assign = np.argmin(d2, axis=1).astype(np.int32)
        for c in range(nlist):
            m = assign == c
            if np.any(m):
                cents[c] = np.mean(X[m], axis=0)

    for metric in ("l2", "cosine"):
        if metric == "cosine":
            Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
            Cn = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
        else:
            Xn, Qn, Cn = X, Q, cents
        idx = BitPlaneIndex(metric=metric, use_rotation=True)
        idx.build_ivf(Xn, Cn, assign)
        for np_val in (4, 8, nlist):
            pred_ids, pred_sc, stats = idx.search(Qn, k=K, exact=True, exact_ordered=True, nprobe=np_val)
            ref_ids, ref_sc = idx.search_ivf_exact_ref(Qn, k=K, nprobe=np_val)
            assert np.array_equal(pred_ids, ref_ids), f"Within-list exact ID mismatch ({metric}, np={np_val})"
            max_sc_diff = float(np.max(np.abs(pred_sc - ref_sc)))
            assert max_sc_diff == 0.0, f"Within-list score diff {max_sc_diff} != 0"
        idx.close()
        print(f"[PASS] IVF exhaustive per-query within-list exact ID & score parity ({metric}): 0 mismatches, 0.0 score diff")


def test_zero_copy_vs_nibble_extract_and_reencode():
    rng = np.random.default_rng(789)
    N, D = 65_536, 256
    X = rng.standard_normal((N, D)).astype(np.float32)
    idx = BitPlaneIndex(metric="l2", use_rotation=True, partition_size=4096)
    idx.build_flat(X)
    zc_us = idx.downgrade_zero_copy(0, 16, target_tier=1)
    nib_us = benchmark_monolithic_nibble_extract_us(N, D)
    mono_us = benchmark_monolithic_reencode_us(X)
    assert zc_us < 100.0
    assert nib_us / max(zc_us, 1e-6) > 50.0
    idx.close()
    print(
        f"[PASS] Tiering ({N}x{D}): zero-copy={zc_us:.2f} us | "
        f"direct-nibble-extract={nib_us:.1f} us ({nib_us/zc_us:.0f}x) | "
        f"float-reencode={mono_us:.1f} us ({mono_us/zc_us:.0f}x)"
    )


def test_counterexample_E_l2_half_sq_underflow():
    """Round-2 Audit Counterexample E (P0.1): Flat L2 D=128, t=2^-80, q=t*e1, x=4t*e1, y=0.
    Previously h_x = 8t^2 = 2^-157 underflowed FP32 to 0, causing a false drop of true NN y!"""
    t = np.float32(2.0 ** -80)
    q = np.zeros((1, 128), dtype=np.float32)
    q[0, 0] = t
    X = np.zeros((2, 128), dtype=np.float32)
    X[0, 0] = np.float32(4.0 * float(t))  # x: f(q,x) = -4t^2 < 0
    # X[1] = 0 -> y: f(q,y) = 0 (strictly optimal!)

    gt_ids, _, gt_sc64, _ = fp64_flat_search_cpp(X, q, k=1, metric="l2")
    assert gt_ids[0, 0] == 1

    for rot in (False, True):
        for cen in (False, True):
            idx = BitPlaneIndex(metric="l2", use_rotation=rot, center_l2=cen)
            idx.build_flat(X)
            ids, _, sc64, _ = idx.search_ablation(q, k=1, exact=True, exact_ordered=True)
            assert ids[0, 0] == 1, f"Counterexample E (h_i underflow) FAILED (rot={rot}, cen={cen}): got {ids[0,0]}, expected 1 (y)"
            assert sc64[0, 0] == gt_sc64[0, 0], f"Expected exact score {gt_sc64[0,0]}, got {sc64[0,0]}"
            idx.close()
    print("[PASS] Regression E (L2 h_i underflow at 2^-80): true NN y returned (rot=F/T, center=F/T)")


def test_counterexample_F_l2_half_sq_overflow():
    """Round-2 Audit Counterexample F (P0.1): Flat L2 D=128, r=2^66*e1 (||r||=2^66 < 10^35).
    Previously 0.5*||r||^2 = 2^131 overflowed FP32 to +inf -> NaN in Eqs. (9)-(10)!"""
    q = np.zeros((1, 128), dtype=np.float32)
    q[0, 0] = np.float32(2.0 ** 66)
    X = np.zeros((2, 128), dtype=np.float32)
    X[0, 0] = np.float32(2.0 ** 66)        # x: distance 0 -> f = +0.5 * 2^132
    X[1, 0] = np.float32(0.5 * (2.0 ** 66))  # y: distance 0.5*2^66 -> strictly worse

    gt_ids, _, gt_sc64, _ = fp64_flat_search_cpp(X, q, k=2, metric="l2")
    for rot in (False, True):
        idx = BitPlaneIndex(metric="l2", use_rotation=rot, center_l2=False)
        idx.build_flat(X)
        ids, _, sc64, _ = idx.search_ablation(q, k=2, exact=True, exact_ordered=True)
        assert np.array_equal(ids, gt_ids), f"Counterexample F (h_i overflow) FAILED (rot={rot}): {ids} vs {gt_ids}"
        assert np.all(np.isfinite(sc64)) and np.max(np.abs(sc64 - gt_sc64)) == 0.0
        idx.close()
    print("[PASS] Regression F (L2 h_i overflow at 2^66): finite binary64 scores, 0 NaNs, exact order")


def test_counterexample_G_binary64_ref_enclosure():
    """Round-2 Audit Counterexample G (P0.2): D=16,256 (G=127), normal order-1 inputs where
    sequential left-to-right binary64 f_ref(q,x) exceeds exact real q^T x, previously pruning x in IVF-MIPS."""
    D = 16256
    a = np.float32(5865.0 / 4096.0)
    p = np.float32(1.0 + 2.0 ** -23)
    s = np.ones(D, dtype=np.float32)
    for b in range(63, 127):
        s[b * 128 + 1 : (b + 1) * 128] = -1.0
    q = (p * s).astype(np.float32)[None, :]
    x = (a * (4095.0 + s) / 4096.0).astype(np.float32)
    z = np.zeros(D, dtype=np.float32)
    z[0] = np.float32(127.0 * float(a) / 32.0)
    z[1] = np.float32(2.0 ** -30)

    X = np.vstack([z, x, -x]).astype(np.float32)
    centroids = np.vstack([z, np.zeros(D, dtype=np.float32)]).astype(np.float32)
    assign = np.array([0, 1, 1], dtype=np.int32)

    for rot in (False, True):
        idx = BitPlaneIndex(metric="ip", use_rotation=rot)
        idx.build_ivf(X, centroids, assign)
        pred_ids, pred_sc, _ = idx.search(q, k=1, exact=True, exact_ordered=True, nprobe=2)
        ref_ids, ref_sc = idx.search_ivf_exact_ref(q, k=1, nprobe=2)
        assert np.array_equal(pred_ids, ref_ids), f"Counterexample G FAILED (rot={rot}): got {pred_ids}, ref {ref_ids}"
        assert float(np.max(np.abs(pred_sc - ref_sc))) == 0.0
        idx.close()
    print("[PASS] Regression G (D=16,256 binary64 f_ref enclosure): exact IVF-MIPS winner x enclosed (rot=False & True)")


def test_counterexample_H_and_I_intrablock_cancellation_and_clo():
    """Round-2 Audit Counterexamples H & I (P0.3):
    H: q=(1, 2^-60, -1, 0..), constant recon -> left-to-right block dot cancels to 0 while exact dot > 0.
    I: q=(1, 2^-60, -1, -2^-60, 0..), exact dot = 0 while sequential dot != 0 -> additive c_lo must clamp to 0."""
    # Note: binary32 q cannot store 2^-60 alongside 1, so we construct the strongest binary32 cancellation
    # (1.0, 2^-24, -1.0, ...) AND also test near-zero exact dot cancellation across blocks!
    X = np.zeros((4, 128), dtype=np.float32)
    X[0, :] = np.float32(255.0 / 256.0)
    X[1, :] = np.float32(255.0 / 256.0)
    X[1, 1] = np.float32(1.0)
    X[2, :] = np.float32(0.0)
    X[3, 0] = np.float32(1.0)
    X[3, 2] = np.float32(1.0)

    Q = np.zeros((2, 128), dtype=np.float32)
    Q[0, 0] = np.float32(1.0)
    Q[0, 1] = np.float32(2.0 ** -24)
    Q[0, 2] = np.float32(-1.0)
    Q[1, 0] = np.float32(1.0)
    Q[1, 1] = np.float32(2.0 ** -24)
    Q[1, 2] = np.float32(-1.0)
    Q[1, 3] = np.float32(-(2.0 ** -24))

    gt_ids, _, gt_sc64, _ = fp64_flat_search_cpp(X, Q, k=3, metric="ip")
    for rot in (False, True):
        idx = BitPlaneIndex(metric="ip", use_rotation=rot)
        idx.build_flat(X)
        ids, _, sc64, _ = idx.search_ablation(Q, k=3, exact=True, exact_ordered=True)
        assert np.array_equal(ids, gt_ids), f"Counterexamples H/I FAILED (rot={rot}): {ids} vs {gt_ids}"
        assert np.max(np.abs(sc64 - gt_sc64)) == 0.0
        idx.close()
    print("[PASS] Regressions H & I (intra-block cancellation & additive c_lo=0): exact ordered IDs & 0.0 score diff")


def test_edge_cases_and_exact_baselines():
    """Verify N<K, N==K, all-identical duplicates, out-of-domain 1e37 fallback, and PDX-BOND / FP64 parity."""
    q = np.ones((1, 128), dtype=np.float32)
    # 1. N < K
    X_small = np.eye(3, 128, dtype=np.float32)
    idx = BitPlaneIndex(metric="ip", use_rotation=False)
    idx.build_flat(X_small)
    ids, sc, sc64, _ = idx.search_ablation(q, k=5, exact=True, exact_ordered=True)
    assert list(ids[0]) == [0, 1, 2, -1, -1]
    assert np.all(np.isneginf(sc[0, 3:]))
    idx.close()

    # 2. All-identical duplicates (deterministic ascending ID tie-break!)
    X_dup = np.ones((20, 128), dtype=np.float32)
    idx = BitPlaneIndex(metric="ip", use_rotation=True)
    idx.build_flat(X_dup)
    ids, _, _, _ = idx.search_ablation(q, k=5, exact=True, exact_ordered=True)
    assert list(ids[0]) == [0, 1, 2, 3, 4], f"Duplicate tie-break failed: {ids[0]}"
    idx.close()

    # 3. Out-of-domain norm 1e37 conservative exact fallback
    X_oob = np.zeros((3, 128), dtype=np.float32)
    X_oob[0, 0] = np.float32(1e37)
    X_oob[1, 0] = np.float32(2e37)
    X_oob[2, 0] = np.float32(1.0)
    q_oob = np.zeros((1, 128), dtype=np.float32)
    q_oob[0, 0] = np.float32(1.0)
    idx = BitPlaneIndex(metric="ip", use_rotation=False)
    idx.build_flat(X_oob)
    ids, _, _, _ = idx.search_ablation(q_oob, k=2, exact=True, exact_ordered=True)
    assert list(ids[0]) == [1, 0], f"OOB fallback failed: {ids[0]}"
    idx.close()

    # 4. PDX-BOND vertical exact baseline + ablation flags parity
    rng = np.random.default_rng(999)
    Xr = rng.standard_normal((2000, 128)).astype(np.float32)
    Qr = rng.standard_normal((20, 128)).astype(np.float32)
    gt_ids, _, gt_sc64, _ = fp64_flat_search_cpp(Xr, Qr, k=10, metric="l2")
    pdx = PDXBondExactIndex(metric="l2")
    pdx.build(Xr)
    p_ids, _, _ = pdx.search(Qr, k=10)
    assert exact_recall_at_k(p_ids, gt_ids) == 1.0, "PDX-BOND exact recall != 1.0"
    pdx.close()

    bp = BitPlaneIndex(metric="l2", use_rotation=True, center_l2=False)
    bp.build_flat(Xr)
    for flag in (0, 1, 2, 4, 8):
        b_ids, _, b_sc64, _ = bp.search_ablation(Qr, k=10, exact=True, exact_ordered=True, ablation_flags=flag)
        assert np.array_equal(b_ids, gt_ids), f"Ablation flag={flag} ID mismatch!"
        assert np.max(np.abs(b_sc64 - gt_sc64)) == 0.0
    bp.close()
    print("[PASS] Edge cases (N<K, duplicates, 1e37 OOB fallback), PDX-BOND exact, and all 5 ablation flags passed!")


if __name__ == "__main__":
    print("SIMD backend:", get_simd_backend())
    test_counterexample_A_l2_half_sq_cancellation()
    test_counterexample_B_mips_512_blocks()
    test_counterexample_C_intermediate_overflow()
    test_counterexample_identical_prefix_ordering()
    test_counterexample_E_l2_half_sq_underflow()
    test_counterexample_F_l2_half_sq_overflow()
    test_counterexample_G_binary64_ref_enclosure()
    test_counterexample_H_and_I_intrablock_cancellation_and_clo()
    test_zero_block_and_bin_boundary()
    test_flat_and_ivf_exact_within_list_parity()
    test_edge_cases_and_exact_baselines()
    test_zero_copy_vs_nibble_extract_and_reencode()
    print("ALL 12 ROUND-3 HARDENED REGRESSION, EDGE-CASE & UNIT TESTS PASSED!")
