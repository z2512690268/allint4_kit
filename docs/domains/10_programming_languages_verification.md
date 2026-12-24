# 10 · Programming Languages, Compilers & Formal Verification (`BitPlane-Type`)
### 编程语言、静态依赖精度类型系统与形式化无溢出验证

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in Mixed-Precision Compilers
Today's mixed-precision AI/HPC quantization is **empirical trial-and-error**: developers guess `INT4` vs `INT8` per layer, run a calibration set, and hope accumulators never overflow and numerical errors never blow up on unseen inputs — with zero compile-time soundness proof.

## 2. How AllINT4 Changes the Frontier
- **Precision-as-a-Type (`BP<shape, S, enc, scale, [e_min, e_max], eta, w>`)**: Elevates bit-plane slice count `S`, scale exponent range, error envelope `eta`, and exact accumulator bit-width `W_acc = floor(log2 K) + 2w` into a **static dependent type system**.
- **Exact `Fraction` + Zero-`log2` Outward-Rounded Dual Oracle**: Proves accumulator non-overflow (including `Q32 int64` integrality & permutation-invariant L1 bounds) and machine-checkable rational interval enclosures for Theorem 1 $`\tau^*(K, L_{\text{act}})`$ at compile time — rejecting unsafe programs with honest `UNSAT`!
- **Cost-Aware Minimal-Slice DAG Synthesizer**: Automatically synthesizes the minimum slice count `S` per operator across an entire neural/HPC graph under a formal accuracy budget.

## 3. Verified Measurements & Honest Boundaries
- **Adversarial Soundness Audit (`105,000` randomized trials + `4,368` exhaustive TC codepoints)**:
  - **`0` soundness violations**, **`0` missed overflows**, **`0` false safety proofs**;
  - Automatically caught **`5,788`** naive `ceil(log2 K) + 2w - 1` accumulator overflows and **`524/524`** targeted ULP-boundary naive-`log2` false safety proofs;
  - Greedy marginal-efficiency synthesis matches exact Branch-and-Bound global optimum on **`100%` (`200/200`)** of small DAGs.
- **Real-Architecture Graph Synthesis**:
  - `Llama-3.1-8B-Block` / `Qwen3-4B-Block`: **`1.78×–2.76×`** INT4 MAC reduction & **`33.3%–43.3%`** weight-bit savings across `eps ∈ [1e-1, 1e-3]` (honest `UNSAT` at `2e-4` in `0.98 ms`);
  - `Mixtral-8x7B` / `DeepSeek` MoE: **`1.14×–1.60×`** MAC reduction;
  - `HPC-IR-4096`: **`3.43×–5.33×`** MAC reduction (`50%–58.3%` bit savings); zero-`log2` SpMV row pruning cuts bit-traffic **`1.20×–60.24×`** with `0` violations.
- **Honest Boundaries**: Static worst-case envelope bounds can return `UNSAT` on ultra-tight tolerances where empirical stochastic errors stay smaller; current frontend analyzes Python/IR graphs (LLVM/MLIR pass lowering is future work); active hardening focuses on hole-free TC/SM encodings, explicit wide-accumulator vs requantized tensor typing, and subnormal directed-rounding corner cases.

## 4. Run It Now
```bash
python3 -m unittest tests/test_precision_type_checker.py -v   # 7/7 zero-dependency tests on stock Python 3.9+
```
- Code: [precision_type_checker.py](../../allint4/systems/precision_type_checker.py) · [test_precision_type_checker.py](../../tests/test_precision_type_checker.py)
