<div align="center">

# Core Mechanism Primer: From First Definitions

**Columnar Composable Radix-16 Integer Bit-Planes · Zero-Magic Closed-Form Threshold $`\tau^*(K)`$ · Exact Associative `int64` Accumulation**

[简体中文](README.md) | **English** | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

[← Back to Repository Home](../i18n/README.en.md) · [🧭 10 Domain Expert Guides](../domains/README.en.md) · [📊 Measured Results](../RESULTS.md)

</div>

---

This mechanism unifies **storage layout, precision scheduling, and numerical computation**—separated for four decades under IEEE-754 floating point—into a single pure-integer algebraic framework. Starting from every foundational definition, we explain the intuition, exact math, and how all three primitives interlock to power 13 domains of computer science.

---

## 1. Columnar Composable Radix-16 Integer Bit-Planes (Storage & Arithmetic)

### 1.1 Why Traditional Floating-Point Formats Are Rigid
Conventional floating-point numbers (BF16 / FP32 / FP64) are **row-major packed**: each scalar welds its `sign + exponent + mantissa` together.
- You cannot read a coarse approximation without moving all 16/32 bits across memory/disk;
- You cannot lower precision under VRAM pressure without halting to re-quantize and rewrite the entire tensor;
- Supporting INT4, INT8, FP16, and FP64 requires separate, mutually incompatible hardware datapaths.

We invert this design: **extract a shared pure-integer exponent per block → slice horizontally in Radix-16 (4-bit nibbles) → store vertically by bit-plane (columnar)**.

### 1.2 Three Exact Definitions

- **Definition 1 (Block-Shared Pure-Integer Exponent Scale `E8M0`)**  
  Group $G$ contiguous scalars (typically $G = 128$, analogous to a database page) into a block $`x = (x_1, \dots, x_G)`$ with peak magnitude $`M = \max_j |x_j|`$, and store **a single 8-bit integer exponent** $`e \in \mathbb{Z}`$:

  ```math
  e = \left\lceil \log_2 \frac{M}{7} \right\rceil, \qquad s = 2^e
  ```
  **Key property**: $`s = 2^e`$ is an exact power of two (**0 floating-point mantissa bits**), so scaling is a **pure bit-shift** requiring zero FP multipliers. (When tighter dynamic-range envelopes are desired, 8-bit `E5M3-Ceil` provides an exact dyadic rational alternative.)

- **Definition 2 (Hole-Free Bijective Radix-16 Bit-Plane Encoding)**  
  Map each normalized scalar to a $4S$-bit signed two's-complement integer $`Q_j \in [-2^{4S-1},\; 2^{4S-1}-1]`$, then partition it into $S$ 4-bit (Radix-16) planes:
  - **Top plane Plane 0 (signed 4-bit)**: $`q_j^{(0)} \in \{-8, -7, \dots, +7\}`$ (all 16 states used);
  - **Refinement planes Plane $r$ ( $`r = 1, \dots, S-1`$, unsigned 4-bit)**: $`q_j^{(r)} \in \{0, 1, \dots, 15\}`$ (all 16 states used).

  Exact reconstruction:

  ```math
  \hat{x}_j^{(S)} = s \cdot \sum_{r=0}^{S-1} q_j^{(r)} \cdot 16^{-r}
  ```

  > **Hole-Free Bijection Theorem**: Symmetric signed refinement digits `[-7, +7]` cover only 15 levels per plane, leaving unrepresentable "codebook holes." Using **signed two's-complement $[-8, 7]$ on Plane 0 and unsigned $[0, 15]$ on refinement planes** forms an exact **1-to-1 bijection** onto all $`16^S`$ contiguous integer grid points: 16 levels at $S=1$ (INT4), 256 at $S=2$ (exact INT8), 4,096 at $S=3$ (exact INT12), with **zero holes**.  
  > Truncating at runtime to the first $`k \le S`$ planes (with half-step midpoint bias) strictly bounds every element's error by:
  > $$|x_j - \hat{x}_j^{(k)}| \le \frac{s}{2} \cdot 16^{-(k-1)}$$
  > **Each additional 4-bit plane cuts worst-case error by an exact factor of $`16\times`$.**

- **Definition 3 (Columnar Page Layout & Bilinear Composable Multiplication)**
  - **Columnar layout**: Instead of storing $`(q_j^{(0)}, q_j^{(1)}, q_j^{(2)})`$ adjacently, all 128 top nibbles $`q^{(0)}`$ pack contiguously into **64 bytes (one cache line)** as Page 0, all 128 refinement nibbles $`q^{(1)}`$ pack into Page 1, and a compact Block Directory stores the shared exponent $e$ and plane pointers.  
    → **Precision scaling becomes $O(1)$ zero-copy**: dropping back to INT4 simply unmaps/releases the Plane-1 pointer—Plane 0 is already valid INT4 in place with zero bytes rewritten.
  - **Composable multiplication**: By bilinearity of matrix multiplication,

    ```math
    A \cdot B = (s_A s_B) \sum_{p=0}^{S_A-1} \sum_{q=0}^{S_B-1} 16^{-(p+q)} \Big(\underbrace{A^{(p)} \cdot B^{(q)}}_{\text{Pure } 4\text{-bit} \times 4\text{-bit} \text{ integer dot product}}\Big)
    ```
    Every partial product uses the **same minimal `INT4 × INT4` integer dot-product primitive**, and $`16^{-(p+q)}`$ is a pure **$4(p+q)$-bit shift**.  
    → **One `INT4` silicon primitive composes seamlessly across INT4, W4A8, INT8, INT12, and bit-exact FP64 / FP128.**

---

## 2. Zero-Magic Closed-Form Threshold $`\tau^*(K)`$ (Adaptive Precision Scheduling)

### 2.1 Physical Intuition: The Activation Noise Floor
In $Y = X W$, output error is bounded by both the weight slice residual and the **activation quantization floor** when activations $X$ execute on `INT8` (127 levels).
- Spending $`2\times`$ compute to push weight error from $`1.5\%`$ to $`0.1\%`$ when activations already carry a $`1.8\%`$ quantization floor yields virtually no net gain;
- Upgrading a block from $S=1$ to $S=2$ pays off **if and only if** its single-slice weight residual exceeds the activation noise floor.

### 2.2 Step-by-Step Derivation (Zero Hand-Tuned Hyperparameters)
First apply a deterministic orthogonal **block-128 Walsh-Hadamard transform $`H_{128}`$** ( $`\pm 1`$ add/sub only; preserves inner products $`X W = (X H_{128})(H_{128}^\top W)`$ while dispersing channel outliers into near-Gaussian blocks—collapsing 48-layer scale spread on a 125B model by **`125.5×`**).

For reduction dimension $K$ with rotated zero-mean sub-Gaussian activations of standard deviation $`\sigma_X`$:
1. **Extreme value amplitude**: The expected maximum magnitude across $K$ entries obeys

   ```math
   \max_{1 \le j \le K} |x_j| \approx \sigma_X \sqrt{2 \ln K}
   ```
2. **`INT8` quantization step**: Over symmetric range $[-127, +127]$,

   ```math
   \Delta_X = \frac{\max_j |x_j|}{127} \approx \frac{\sigma_X \sqrt{2 \ln K}}{127}
   ```
3. **Relative noise floor** ( $`\sqrt{3}`$ from the $1/3$ variance of uniform noise on $[-1, 1]$ ):

   ```math
   \tau^*(K) = \frac{\Delta_X / \sqrt{3}}{\sigma_X} = \frac{\sqrt{2 \ln K}}{127 \sqrt{3}}
   ```

Depends strictly on layer dimension $K$ and integer range $127$ —**zero magic constants**:
- $`K = 640 \implies \tau^*(640) \approx 0.01634`$;
- $`K = 2560 \implies \tau^*(2560) \approx 0.01801`$.

At runtime, blocks with single-slice residual $`r_1 \le \tau^*(K)`$ stay at ultra-fast $S=1$; blocks with $`r_1 > \tau^*(K)`$ automatically promote to $S=2$ pure INT4, slashing error $`16\times`$ below the activation floor.

---

## 3. Exact Associative `int64` Accumulation (Bitwise Determinism & Super-FP64)

### 3.1 The Floating-Point Flaw: Non-Associativity
IEEE-754 floating-point addition aligns exponents, truncates low bits, and rounds on every operation, so $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$. Changing batch size, tensor parallelism (`TP=1` vs `TP=4`), or hardware vendor alters reduction order—causing observable output drift even with **0 bit differences in weights**.

### 3.2 Exact Definition: Locking Reductions Inside the Integer Ring $`\mathbb{Z}_{64}`$
Overflow-free integer addition is strictly associative and commutative:

```math
(a + b) + c \equiv a + (b + c) \equiv c + (a + b)
```

Three steps (`Q32` & 106-bit HPC super-accumulator specification):
1. **Zero-rounding block dot product**: Each 128-element `INT4 × INT4` or `INT8 × INT8` dot product accumulates in `INT32` into an exact integer $`P_b = \sum_{j=1}^{128} a_j w_j \in \mathbb{Z}`$ with **0 intermediate rounding**.
2. **Common binary anchor alignment**: Align all blocks along a reduction axis (including cross-rank `TP`) to a shared fixed-point binary grid (e.g., `Q32` fractional width $F=32$, resolution $`2^{-32}`$ ). Because $`s_b = 2^{e_b}`$ is a pure power of two, alignment is a **deterministic integer shift** producing $`T_b \in \mathbb{Z}_{64}`$.
3. **Static overflow conservation & single final rounding**:
   - All reductions across blocks, layers, and ranks (`NCCL_SUM(int64)`) accumulate in signed **`int64`** ( $`\pm 9.22 \times 10^{18}`$ ): $`A_{\text{total}} = \sum_b T_b`$;
   - Static bit-width conservation guarantees **0% overflow probability**:

     ```math
     \left\lceil \log_2 \Big( K \cdot q_{\max}^A \cdot q_{\max}^W \Big) \right\rceil + 1 + \Delta e_{\text{shift}} \le 63
     ```
     (paired `int64` limbs form a 106-bit super-accumulator for FP64/FP128 scientific computing);
   - **A single final rounding occurs only after the entire reduction tree closes.**

Result: **100% bit-identical `SHA-256` execution (`0.000000e+00` drift)** across batch sizes, `TP=1/2/4`, and hardware vendors (NVIDIA GPU == Domestic AI Accelerator == x86 CPU), plus bit-exact FP64/FP128 on hardware with zero native FP64 units.

---

## 4. Grand Unification Across All 13 CS Domains

| Primitive | Fundamental Problem Solved | Reference Implementation | Powered CS Domains |
| :--- | :--- | :--- | :--- |
| **1. Columnar Radix-16 Bit-Planes** | Unified storage/compute atom; $O(1)$ zero-copy elasticity; one `INT4` core spans all precisions | `allint4/core/ucmc_dual_mode_codec.py`<br>`allint4/systems/bitplane_{ann,3dgs,vr,store,comm,dma_sim}.py` | LLM Inference, Vector DB, 3DGS, VR/XR, OS Storage, Networking, Zero-FPU NPU RTL |
| **2. Zero-Magic $`\tau^*(K)`$ + $`H_{128}`$** | Information-theoretic closed-form precision routing; $`125.5\times`$ outlier collapse; zero magic thresholds | `allint4/core/zero_magic_slicing.py`<br>`allint4/core/ucmc_omega_v2.py` | 125B Pure-INT4 Training, Native Pure-Integer `UCMC-Ω v2` (`309M → 64.77B`) |
| **3. Exact Associative `int64` Accum.** | Stays inside exact ring $`\mathbb{Z}`$; eliminates FP non-associativity; extends to Super-FP64/FP128 | `allint4/core/q32_deterministic.py`<br>`allint4/hpc/allint4_hpc.py`<br>`allint4/systems/{zerofloat_zkml,precision_type_checker}.py` | Super-FP64/FP128 HPC, Auditable Deterministic Serving, ZKML/FHE, Dependent Precision Types |
