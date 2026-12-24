# Bridge 3 (Layer 2 → Layer 3): Why 10+ Independent CS Disciplines Share the Same Trunk

> **Reading level**: Plain-language cross-disciplinary map grounded in a live 4-database prior-art audit (`334` unique papers across arXiv, OpenAlex, DBLP, and Crossref).  
> **Navigation**: [← Bridge 2 (L1 → L2)](02_L1_to_L2_master_law_to_four_branches.md) · [English Tree Index](README.md) · [English Homepage](../../i18n/README.en.md)

---

## First, Draw Clear Lines: Applicability Conditions, Mature Prior Art & Genuine Novelty

Many fields below already have decades-old mature solutions (Block Floating Point in DSP, JPEG 2000 EBCOT in imaging, cascade ranking in search/ads, fixed-point in finance, ExBLAS in HPC). To avoid over-claiming, the table below lists **each core mechanism's applicability condition, verified prior art (through Dec 2026), and what is genuinely new here** (note: one workload such as LLM serving can satisfy multiple conditions simultaneously):

| Core Mechanism | Applicability Condition | Verified Domains Here | Mature & 2026 Bleeding-Edge Prior Art | What Is Genuinely New Here |
| :--- | :--- | :--- | :--- | :--- |
| **M1. `Q32` Associative Accumulation** (`E8M0` + `Thm 7-Exact`) | Large linear reductions requiring invariance to batch size, TP split, and hardware | LLM linear replay, OS/VMM audit, HPC PDE/N-body, ZKML/FHE | Kulisch superaccumulators; ExBLAS (2015); Ozaki I/II (`2306.11975` / `2504.08009`); LLM-42 (SOSP'26); Deterministic TP (ICML'26); The Integer Alibi (`2608.13756`); SamePath (`2612.11575`) | Achieves exact linear associativity **inside a sub-8-bit compressible bit-plane format** (no $`1.5\times\text{--}3\times`$ memory bloat, no batch lock or speculative retry), with exact necessary-and-sufficient non-overflow (`Thm 7-Exact`). *(Boundary: float nonlinearities remain separate unless integerized.)* |
| **M2. Columnar Hole-Free Radix-16 Bit-Planes** (+ `E8M0` + $`H_{128}`$ ) | Bandwidth-bound continuous tensors needing runtime precision scaling | LLM weights & KV, RDMA/network UEP, 3DGS/VR, OS 4KB VMM paging | Block Floating Point (DSP); JPEG 2000 EBCOT/SPIHT; PET (1996); MXFP (ICLR'26 / ASPLOS'26); SpinQuant (ICLR'25); PM-KVQ; WakeKV (`2610.02713`); DynamicKV (ICLR'27 in review) | Does **not** claim to invent BFP or bit-planes; proves the exact $`S=1 \to S=2`$ `FP4` pigeonhole transition (`Prop 4-FP4`: $`15^2=225<256`$ , corroborated by `2608.06812` dropping to Base-13), paired with `+0.5s` midpoint bias recovery (`+20.9 dB`) and 64B/4KB zero-copy layout. |
| **M3. Single `INT4×INT4` Primitive for Multi-Precision** | Mixed 4-bit to 128-bit workloads sharing one silicon area/power budget | 7nm `rtl_ucmc_npu` synthesis; non-FP64 AI silicon FP64/FP128 | Bit Fusion (ISCA'18); Tender (ISCA'24); I-BERT (ICML'21); Harmonia (TCAD'26); Base-13 FP4 Ozaki (`2608.06812`); Full-Stack FP4 (`2607.04422`) | Replaces `FP4`'s Base-13 limb tax with exact Base-16 hole-free `INT4` limbs from 4b to FP128, and derives the 7nm mixed-precision break-even $`\rho^*\ge 97.3\%`$ . *(Boundary: $`O(S^2)`$ compute cost loses throughput on current commodity GPUs.)* |
| **M4. Fisher Curvature Water-Filling** | Smooth quadratic distortion with uneven layer/channel sensitivity | 6-LLM × 14,042 MMLU Fisher sweeps; 12-layer blind tests | HAWQ / HAWQ-V2; Q-BERT; k-bit Scaling Laws (ICML'23); RateQuant (`2605.06675`); GEMQ (ICML'26); Leech Lattice LLM (`2603.11021`) | Unifies format constant $`C_{\mathrm{fmt}}`$ , AM–GM Fisher geometric mean $`\widetilde{\lambda}`$ , and margin flip geometry into **one zero-fitted-parameter closed-form law** $`\bar{b}^*(M,\epsilon)`$ validated on 6 full LLMs. |
| **M5. Margin-Density Flip Law & Boundary Precision** | Continuous scoring followed by discrete `argmax` / Top-K boundaries | 6 LLMs × 674K MMLU flips; 2,638 GSM8K chains; ANN pruning (geometric analogy) | Multi-stage cascade ranking; RaBitQ (SIGMOD'24/'25); Dutta (NeurIPS'24); Boundary-Aware Quantization (`2607.01478`); Displacement Is Not Direction (EMNLP'26) | Derives the **zero-fitted-parameter analytical flip law** $`F_{\mathrm{corr}}=\kappa_{\mathrm{corr}}\overline{\mathrm{KL}}^{1/2}`$ directly from BF16 margin density $`p_\Delta(0^+)`$ and Gini impurity across 6 full LLMs. *(Note: ANN zero-false-drop pruning uses exact deterministic interval bounds—a geometric analogy, not an algebraic instance of $`\kappa_{\mathrm{corr}}`$ .)* |

> **Explicit Non-Applicability Boundaries (Task Nature vs. Current Hardware)**:
> - **Intrinsic task boundaries**: Pure discrete symbolic control flow & irregular pointer chasing `M[M[p]]` (INT4 is Turing-complete in theory, but holds no practical advantage over a small scalar sequencer); extreme un-blockable dynamic ranges; incompressible high-entropy ciphertexts/hashes (Shannon limit).
> - **Current commodity-hardware boundaries**: Dense compute-bound $`S \ge 2`$ matmuls on today's GPUs without native multi-slice INT4 arrays suffer $`O(S^2)`$ overhead compared to Marlin/FP8.

---

Why would an idea born from 4-bit integer arithmetic connect to **vector search, 3D graphics, wireless VR, OS cold start, zero-knowledge proofs, 7nm chip layout, and FP64 supercomputing**? Because across these verified prototypes, each domain hits one of three physical walls:

---

## Wall 1: The Bandwidth & Duplicate-Copy Wall (Solved by Branch A)

Five fields all suffer because moving full-precision numbers across wires or memory is slow, yet keeping two separate precisions wastes double space:

1. **LLM Inference Serving**: Weights stored in columnar `INT4` + `E8M0` unpack directly inside SIMD registers (`1,227–1,658 GB/s` on a domestic AI accelerator, saving `27.4 GiB` across 8 cards; `1.40×–1.96×` speedup and `-39% to -62%` VRAM on H20).
2. **Long-Context KV Cache**: Instead of dropping whole tokens when memory fills up, drop only Plane 1 (8b → 4b) on low-importance tokens with exact carry compensation (`89.1M` real attention rows with `0` violations).
3. **Networking & RDMA**: On congested links, send Plane 0 first so the receiver starts computing immediately, and put `GF(256)` error-correction budget only on high-sensitivity planes—packet loss becomes graceful precision softening instead of catastrophic NaN corruption (`1.68×` faster All-to-All, `3.88×` less ReduceScatter traffic, `0` error on protected planes at 35% packet loss).
4. **Vector Databases (ANN)**: Searching 1M vectors is a direct geometric analogy to Term 3's boundary band (using exact deterministic interval bounds rather than a probabilistic formula): scan only Plane 0 first to compute strict upper/lower distance bounds—95%+ of faraway vectors are eliminated mathematically with **`0` false drops across 30M checks**, and only borderline candidates ( $`\Delta \approx 0`$ ) fetch Plane 1 (`5.35×–7.35×` faster than `FP32` flat search on GIST-1M).
5. **3D Graphics (3DGS) & VR/XR**: Distant objects and peripheral vision only need Plane 0; close objects and the user's foveal gaze stream Plane 1 on top—zero duplicate 3D assets (`7.47×` less VRAM for 2.1M Gaussians on H20; `6.5×` less binocular VR bandwidth at `p99 = 7.15 ms`).

---

## Wall 2: The Floating-Point Non-Associativity Wall (Solved by Branch B)

Three fields all spend enormous complexity fighting floating-point unpredictability and memory-layout mismatch:

6. **OS, Storage, VMM & Deterministic Audit**: Because 128 × 4-bit elements fit in one 64B cache line and align to 4KB OS pages, cold start loads Plane 0 first (`5.91×–7.36×` faster cold TTFT on 4× H20), CUDA VMM evicts Plane 1 pages in milliseconds (`49.6%–66.3%` HBM reclaimed), and CPU == GPU replay matches to **`0` bytes** for regulatory/scientific audit.
7. **Programming Languages & Type Systems**: Lifting slice depth $S$ and `Theorem 7-Exact` into static types lets the compiler reject overflows (`5,788` caught statically, `105,000` adversarial checks with `0` escapes) and auto-pick minimum slice depths (`1.8×–5.33×` compute saved).
8. **Cryptography (ZKML & FHE)**: Proving neural networks in zero knowledge normally spends 80%+ of its circuit emulating IEEE-754 floating point inside finite fields. Pure-integer `INT4` + exact shifts map natively onto BN254 (`6.00×` fewer R1CS constraints, `52.2×` smaller Plonkish tables, `9.33×` shallower FHE depth).

---

## Wall 3: The Multi-Precision Silicon Silo Wall (Solved by Branch C)

Two fields pay massive area and hardware-availability taxes because every precision demands its own dedicated circuit:

9. **Computer Architecture & 7nm RTL**: Replacing separate FP4/INT8/FP16/FP32 pipelines with one homogeneous `INT4×INT4` array + `BitPlane-DMA` cuts ASAP7 7nm core area by **`-14.24%`** and raises clock **`1.685×`** (`7.86× TOPS/mm²`, `19/19` RTL + `29/29` Yosys SAT; note: gate-level synthesis, not yet taped out).
10. **High-Performance Computing (HPC)**: Stacking the exact same Radix-16 planes to $S=11..12$ (FP64) or $S=32$ (FP128) unlocks **`1.753 TFLOPS` Staged true FP64** (`0/262,144` bit-exact diff at $S=12$ ) on an AI accelerator with **no native FP64 hardware**, and produces `SHA-256`-identical million-cell PDE simulations across NVIDIA H20 and domestic AI silicon.

---

## Plus Honest Engineering Boundaries (Branch D)

None of this is magic—and every boundary is explicitly documented:
- Single-slice `T1` is **not** lossless (`0.86–6.72 pp` drop on MMLU; `1.74–1.90 pp` on GSM8K), and `FP4` wins smooth $S=1$ distributions.
- Commodity GPUs without native multi-slice INT4 Tensor Cores do not get net multi-slice training speedups yet (`196K` 125B proves memory feasibility, saving `699 GB` across 64 cards where BF16 OOMs at step 3).
- Full negative results and all `216` SHA-256-verified raw JSONs are open for independent inspection in [data/archive/](../../../data/archive/README.md) and on [Hugging Face](https://huggingface.co/datasets/GUNK123/allint4-archive).

**Back to**: [English Homepage](../../i18n/README.en.md) · [6-Second CPU Check (`reproduce_three_term_law.py`)](../../../benchmarks/reproduce_three_term_law.py)
