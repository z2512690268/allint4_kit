# 09 · Cryptography, Zero-Knowledge ML & Homomorphic Encryption (`ZeroFloat-ZKML`)
### 密码学、零知识机器学习证明（ZKML）与同态加密（FHE）

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in Verifiable & Private AI
Cryptographic circuits (Groth16 R1CS, Plonkish/Halo2 over prime field $`\mathbb{F}_p`$, and leveled FHE schemes BFV/BGV/CKKS) are natively built for **exact integer field arithmetic**. Standard Transformers (`RMSNorm`, `RoPE`, `Softmax`, `SwiGLU`) explode circuit size with massive bit-decomposition gadgets, `16K–262K`-row lookup tables, high multiplicative depth, AND still suffer a non-zero **approximation gap** between floating-point inference and the proved integer circuit!

## 2. How AllINT4 Changes the Frontier
- **Architecture-Circuit Co-Design (`UCMC-Ω v2 + Q32`)**: Because `UCMC-Ω v2` eliminates `RMSNorm`, `RoPE`, `Softmax`, and `SwiGLU` natively, its exact forward pass IS ALREADY finite-field integer arithmetic (`INT4/Q32` contractions + dyadic shift-collapse + bilinear gating) — delivering a **literal `0`-bit approximation gap** between native execution and the ZK witness!
- **Real BN254 $`\mathbb{F}_p`$ R1CS & Plonkish/Lookup Compiler (`zerofloat_zkml.py`)**: Compiles both `UCMC-Ω v2` and fair Freivalds-accelerated Standard Quantized Transformers into exact verifiable BN254 R1CS & Plonkish constraints, with adversarial witness forgery rejection and causal non-interference checks.

## 3. Verified Measurements & Honest Boundaries
- **R1CS Constraint Reduction (Fair Freivalds on BOTH models, `0` formula discrepancy, `5/5` forged witnesses rejected)**:
  - `5.67×–7.20×` fewer constraints at `T=4..16` (`4.95×–6.74×` measured CPU micro-prover speedup);
  - Scales to **`13.32×`** (`T=512`), **`21.46×`** (`T=1024`), and **`70.81×`** (`T=4096`); `10.20×–14.37×` across `10M–7B` private-weight blocks (`50.5k×–795k×` vs IEEE-754 soft-float).
- **Plonkish + Lookup**: **`3.66×–4.36×`** fewer lookups and **`43.5×–683×` smaller LUT tables** (`384–386` rows vs `16,790` LUT-12 / `262,400` LUT-16).
- **Approximation Gap**: Literal **`0`** between native execution and ZK witness (vs `0.0028–0.0089` $`L_\infty`$ FP64 drift on Standard Transformer).
- **Honest Boundaries**: Current implementation is a zero-dependency Python compiler & micro-prover (full GPU prover throughput requires wiring exported constraints into `arkworks`/`halo2`); BN254 `v_2(p-1)=28` caps single-FFT Groth16 at `268.44M` constraints (requiring chunked/folded proofs or `BLS12-381` for `T=4096`); exact BFV/BGV `floor` rounding is non-polynomial (so low-depth FHE claims apply to CKKS rescaling or explicitly priced rounding).

## 4. Run It Now
```bash
python3 -m unittest tests/test_zerofloat_zkml.py -v   # 5/5 zero-dependency BN254 tests in ~2s
```
- Code: [zerofloat_zkml.py](../../allint4/systems/zerofloat_zkml.py) · [test_zerofloat_zkml.py](../../tests/test_zerofloat_zkml.py)
