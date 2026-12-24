# Bridge 2 (Layer 1 → Layer 2): How One Three-Term Equation Forces Four Engineering Branches

> **Reading level**: Plain-language engineering intuition (zero prior systems jargon required).  
> **Navigation**: [← Bridge 1 (L0 → L1)](01_L0_to_L1_arithmetic_to_master_law.md) · [English Tree Index](README.md) · [Next: Bridge 3 (L2 → L3) →](03_L2_to_L3_four_branches_to_cs_fields.md)

An equation sitting on paper is only theory. The moment you try to **build real computers** that obey the Three-Term Master Law, its four ingredients immediately force **four distinct engineering branches**:

---

## 1. Term 2 + Mode 2 → Branch A: Progressive Bandwidth & Zero-Copy Slicing

**What the equation demands**: Different layers, tokens, vectors, and pixels need **different bit-widths** ( $`b_\ell^*`$ ), and those needs can even change at runtime as bandwidth tightens or a query sits far from a decision boundary.

**Why traditional memory breaks**: Conventional row-major layouts glue all bits of a number together. Switching a tensor from 8-bit to 4-bit forces you to copy and repack memory—or store two separate copies.

**What columnar Radix-16 forces**: Store Plane 0 (the top 4 bits of all 128 elements = 64 bytes = 1 CPU cache line) in one contiguous block, and Plane 1 (the next 4 bits) in a separate block.
- Need 4-bit? Read only Plane 0.
- Need 8-bit? Stream Plane 1 right on top—**zero repacking, zero duplicate copies, $O(1)$ precision switching**.

That single physical layout gives birth to **Branch A (Progressive Bandwidth)**.

---

## 2. Mode 1 (`Q32`, $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ ) + 64B Alignment → Branch B: Deterministic & Formal Systems

**What the equation demands**: Calculation order must never change the result, and memory pages must align cleanly with hardware boundaries.

**What that unlocks automatically**:
- Because `128 × 4 bit = 64 bytes` (exact CPU cache line) and `64 × 64 bytes = 4 KB` (exact OS virtual-memory page), operating systems can page in Plane 0 for instant cold start and evict Plane 1 under memory pressure without touching Plane 0.
- Because `Q32` accumulation is pure integer arithmetic with an exact non-overflow rule (`Theorem 7-Exact`), compilers can **prove at compile time** that a kernel will never overflow, and cryptographic proof systems (ZKML/FHE) can run directly on native finite-field integers without simulating IEEE-754 floating point!

That gives birth to **Branch B (Exact Associativity & Formal Determinism)**.

---

## 3. Eq. 3 Bilinear Radix-16 Expansion → Branch C: One Primitive Synthesizing Every Precision

**What the math shows**: Because our bit-planes are pure base-16 digits, multiplying any two $4S$-bit numbers expands into a clean sum of **`INT4 × INT4` products shifted by $4(p+q)$ bits**:

```math
\left(\sum_{p=0}^{S-1} q_A^{(p)} 16^{-p}\right)\left(\sum_{q=0}^{S-1} q_B^{(q)} 16^{-q}\right) = \sum_{p,q} \big(q_A^{(p)} \cdot q_B^{(q)}\big)\,16^{-(p+q)}
```

**What that forces in hardware & HPC**:
- A chip no longer needs five separate arithmetic factories (FP4, INT4, INT8, FP16, FP64) sitting idle half the time—**one homogeneous `INT4 × INT4` array** synthesizes 4-bit, 8-bit, 16-bit, 64-bit, and even 128-bit arithmetic on demand!
- Even better, we explicitly check the critic's toughest question: yes, composing one 8-bit MAC from four 4-bit MACs costs `0.93 fJ` more than a native 8-bit unit at 7nm (`61.53 vs 60.60 fJ`). Yet because Term 2 keeps most operations at 4-bit, the system-level break-even point is **$`\rho^* = 97.3\%\text{--}99.99\%`$** (at typical $`\rho=35\%`$, total energy drops **`33%`**)!

That gives birth to **Branch C (Single-Primitive Multi-Precision)**.

---

## 4. Term 3 (Flip Law) → Branch D: Falsifiable Intelligence Bounds & Zero-Float Training

**What the equation exposes**: Aggregate accuracy hides per-example flips, so claims like "4-bit is lossless" fail immediately under full-dataset McNemar and generation-chain audits. Meanwhile, pushing pure integer + `E8M0` shift arithmetic into optimizer states (`OrthFisherE8M0`) eliminates floating-point optimizer bloat (`3.94×` smaller) and breaks long-context training OOM walls—while forcing us to disclose every negative result openly.

That gives birth to **Branch D (Intelligence Scaling, Zero-Float Training & Honest Boundaries)**.

**Next**: [Bridge 3 (Layer 2 → Layer 3): Why 10+ Independent CS Disciplines Share the Exact Same Trunk →](03_L2_to_L3_four_branches_to_cs_fields.md)
