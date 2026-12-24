# 03 · Vector Databases & Zero-False-Drop Search (`BitPlane-ANN`)
### 向量数据库与零误杀精确/近似检索

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in Vector Search
Vector databases (FAISS, HNSW, DiskANN, RaBitQ) face a harsh triangle: **FP32 Flat** guarantees `100%` exact recall but is memory-bandwidth-bound; **Scalar/PQ/RaBitQ** accelerates scans but sacrifices exact recall and requires **full monolithic re-encoding** whenever memory pressure forces a precision tier downgrade.

## 2. How AllINT4 Changes the Frontier
- **Slice-Major Progressive Bit-Plane Index**: Stores rotated `G=128` vector blocks in contiguous `4-bit` bit-planes (`Plane 0` coarse -> `Plane 1` mid -> `Plane 2` fine) with certified outward-rounded upper/lower distance bounds.
- **Exact Branch-and-Bound Pruning with `0` False Drops**: Stage 1 scans ONLY `Plane 0` (`~1/8` of FP32 bytes) using AVX-512 / AVX2 / ARM64 NEON SIMD, mathematically pruning `>90%` of non-candidates with **exact IEEE-754 interval safety** (binary64 block accumulation, hypot-style overflow guard, exact tie-ordering fallback), fetching `Plane 1/2` ONLY for survivors.
- **`O(1)` Zero-Copy Elasticity**: Under RAM pressure, dropping `Plane 2` or `Plane 1` is an `O(1)` slab pointer release — zero re-encoding!

## 3. Verified Measurements & Honest Boundaries
- **Exactness (`0` False Drops)**: Verified across **`30,000,000` exact checks** (`100.00%` Recall@10 across L2, Cosine, and MIPS) AND hardened against **6/6 adversarial IEEE-754 formal-audit counterexamples** (L2 cancellation, `G=512` `D=65,536` accumulation drift, `2^33` intermediate `d^2` overflow, identical-12b-prefix tie ordering, zero-block/bin-boundary, and exhaustive IVF within-list parity).
- **Speedup & Tiering**:
  - **`7.35×` faster (R1 8-thread) / `5.355×` (R3 8-thread) / `3.449×` (R3 1-thread)** than `FP32_Flat_CPP` on GIST-1M (C++ SIMD), dominating IVF-RaBitQ & HNSW on 1M-scale datasets;
  - **`4.46×` speedup** on real `Qwen3-4B` embeddings;
  - **`O(1)` zero-copy tier downgrade**: **`10^4×–731,275×` faster** than monolithic re-encoding.
- **Honest Boundaries**: Pure isotropic uniform random synthetic data (zero manifold structure) yields lower Stage-1 pruning than real embeddings; current compiled kernel targets CPU SIMD (`AVX-512 / AVX2 / NEON`), with GPU warp kernels planned as future work.

## 4. Run It Now
```bash
python3 tests/test_bitplane_ann.py   # Auto-compiles C++ SIMD core & runs all 6 adversarial counterexamples (requires NumPy + g++/clang++)
```
- Code: [bitplane_ann.py](../../allint4/systems/bitplane_ann.py) · [bitplane_ann_core.cpp](../../allint4/systems/bitplane_ann_core.cpp) · [test_bitplane_ann.py](../../tests/test_bitplane_ann.py)
