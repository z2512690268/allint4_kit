# AllINT4 Kit

[![8-Page Kernel PDF](https://img.shields.io/badge/Kernel_Paper-8_Pages_PDF-1f6feb)](../paper/AllINT4_Three_Term_Law_8Page.pdf)
[![4-Page Brief EN](https://img.shields.io/badge/Accessible_Brief-4_Pages_EN-0f766e)](../paper/AllINT4_First_Principles_Brief_EN.pdf)
[![4-Page Brief ZH](https://img.shields.io/badge/中文简报-4_Pages_ZH-0f766e)](../paper/AllINT4_First_Principles_Brief_ZH.pdf)
[![Monograph v3.0](https://img.shields.io/badge/Full_Monograph-v3.0_PDF-b31b1b)](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-216_JSONs-ffd21e)](https://huggingface.co/datasets/GUNK123/allint4-archive)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34098-b31b1b)](https://arxiv.org/abs/2612.34098)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25569629-blue)](https://doi.org/10.5281/zenodo.25569629)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[简体中文](../../README.md) | **English** | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

Starting from **two pure-integer arithmetic axioms**, we derive a zero-fitted-parameter **Three-Term First-Principles Master Law**, then grow four strict systems mechanisms across silicon RTL, LLM serving, HPC, networking, vector databases, operating systems, programming languages, cryptography, and 3D/XR—backed by executable code and `216` SHA-256-verified raw experimental JSONs (also hosted on [Hugging Face Datasets](https://huggingface.co/datasets/GUNK123/allint4-archive)).

![AllINT4 First-Principles Full-Stack Derivation Tree](../assets/AllINT4_First_Principles_Tree_Poster_EN.png)

> **Recommended reading path (verify the root first, then explore the tree):**
> 1. Read the 4-page accessible technical brief: [AllINT4_First_Principles_Brief_EN.pdf](../paper/AllINT4_First_Principles_Brief_EN.pdf) · or the 8-page kernel paper with full proofs: [AllINT4_Three_Term_Law_8Page.pdf](../paper/AllINT4_Three_Term_Law_8Page.pdf)
> 2. Run the 6-second standalone CPU check: `python3 benchmarks/reproduce_three_term_law.py` (requires only `numpy` + `torch`, zero GPU, zero external datasets)
> 3. Follow the plain-language bridge guides ([High-School-Readable Walkthroughs, 3 Parts](../tree/en/README.md)) and jump straight to your CS discipline and the [216-JSON Raw Archive](../../data/archive/README.md)

Other entry points: [Plain-Language Bridge Guides (EN, 3 Parts)](../tree/en/README.md) · [49-Page Monograph v3.0](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf) · [Master Data Ledger](../MASTER_DATA_LEDGER.md) · [Adversarial Audit Logs](../audit/README.md) · [Hugging Face Paper](https://huggingface.co/papers/2612.34098) · [Live Demo](https://z2512690268.github.io/allint4-live-demo/)

---

## 1. Plain-Language Map: Why Everything Grows From One Tree

This repository is not a bag of unrelated tricks. It is a single derivation tree where every layer follows logically from the layer beneath it—and every transition comes with a **plain-language, high-school-readable walkthrough**:

- **Bridge 1 (Layer 0 → Layer 1)**: [Why Two Integer Axioms Inevitably Produce the Three-Term Master Law (Base-16, Pigeonhole, AM–GM & Margin Flips)](../tree/en/01_L0_to_L1_arithmetic_to_master_law.md)
- **Bridge 2 (Layer 1 → Layer 2)**: [How One Three-Term Equation Forces Four Engineering Branches](../tree/en/02_L1_to_L2_master_law_to_four_branches.md)
- **Bridge 3 (Layer 2 → Layer 3)**: [Why Networking, Vector DBs, OS, Crypto, 3D Graphics, Silicon & HPC Share the Exact Same Trunk](../tree/en/03_L2_to_L3_four_branches_to_cs_fields.md)

---

## 2. Layer 0 (Root): Two Physical Arithmetic Axioms

Floating-point computing entangles two separate problems: IEEE-754 addition is non-associative $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$ (so batch size, tensor parallelism, or hardware changes alter outputs), and row-major packing locks memory bandwidth to a single bit-width. We separate **order-dependent compute drift (Mode 1)** from **representation bit-width error (Mode 2)**:

| Axiom | Mathematical Definition & Mechanism | Direct Evidence & Scope | Code & Docs |
| :--- | :--- | :--- | :--- |
| **Axiom I: Mode 1 (`Q32` Exact Associative Accumulation)** | Exact `int32` block dot products shift-aligned via pure power-of-two `E8M0` scales ( $`s=2^e`$ ) onto a unified `Q32` fixed-point grid in `int64`/`int128`, with one terminal rounding. `Theorem 7-Exact` gives the exact non-overflow condition $`\sum_{Q_g>0} Q_g \le 2^{63}-1 \land \sum_{Q_g<0} Q_g \ge -2^{63}`$ preventing `(u, -u, u)` prefix overflow. | 80-layer 70B replay across batch / `TP=1,2,4` / CPU–GPU achieves **`0.000000e+00`** (0-byte drift); `19/19` Verilog RTL modules and `29/29` Yosys SAT formal equivalence proofs pass. Ensures linear-accumulation drift $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ (nonlinear-layer scope in Section 5). | [q32_deterministic.py](../../allint4/core/q32_deterministic.py) · [Mechanism (7 Langs)](../mechanism/README.md) |
| **Axiom II: Mode 2 (Hole-Free Radix-16 Bit-Planes + $`H_{128}`$ )** | Each group of $G=128$ values is rotated by $`\pm 1`$-only Walsh-Hadamard $`H_{128}`$ to crush outlier spikes, shares one `E8M0` exponent, and splits into $S$ columnar 4-bit planes (Plane 0 signed `[-8,7]`, refinement Plane $`r \ge 1`$ unsigned `[0,15]`), forming a **hole-free bijection** with all $`16^S`$ integers. Every 128 values pack into 64 bytes (1 cache line) for $O(1)$ zero-copy slicing (`+0.5s` midpoint offset removes truncation bias). Multi-slice products expand bilinearly onto one `INT4×INT4` primitive plus $4(p+q)$ shifts. | **`Proposition 4-FP4`**: `FP4_E2M1` wastes `-0` leaving 15 unique values, so $`15^2=225<256`$ leaves $`\ge 77`$ unreachable INT8 integers at $S=2$; hole-free 2-slice `INT4` covers all 256. **`Theorem 1B`**: $`H_{128}`$ crushes 125B 48-layer crest by `125.5×`, removing `+1.94–1.99 bit` outlier tax. Midpoint `+0.5s` restores `+20.9 dB` (`2.65 → 23.58 dB`) at $K=8192$ . | [zero_magic_slicing.py](../../allint4/core/zero_magic_slicing.py) · [Article 01](../articles/01_columnar_int4_bitplanes.md) |

---

## 3. Layer 1 (Trunk): The Three-Term First-Principles Master Law

> **Plain-language derivation (L0 → L1)**: Want to see every algebraic step explained with high-school math (base-16, pigeonhole, AM–GM, and passing-line margins)? Read [Bridge 1: From Two Axioms to the Three-Term Law](../tree/en/01_L0_to_L1_arithmetic_to_master_law.md).

Once Mode 1 guarantees zero linear-accumulation drift $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ (nonlinear layers matched; see Section 5), asking *"what is the minimum average bit-width $`\bar{b}^*(M,\epsilon)`$ needed to keep per-example decision flips $`F_{\mathrm{corr}} \le \epsilon`$?"* combines micro quantization variance, meso Fisher-curvature water-filling (KKT), and macro margin-density geometry into **one closed-form law** (proofs in [AllINT4_Three_Term_Law_8Page.pdf](../paper/AllINT4_Three_Term_Law_8Page.pdf)):

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Term 1: Micro Format}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Term 2: Fisher Water-Filling}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Term 3: Decision Margin Geometry}}
```

where $`C_{\mathrm{fmt}}`$ is the format coding constant, $`\widetilde{\lambda}(M) = \big(\prod_\ell (\lambda_\ell/n_\ell)^{n_\ell}\big)^{1/N}`$ is the weighted geometric-mean Fisher sensitivity (saving the exact Jensen gap $`\Delta b_{\mathrm{alloc}} = \frac{1}{2}\log_2(\bar{\lambda}/\widetilde{\lambda})`$ over uniform allocation), and $`\kappa_{\mathrm{corr}}(M) = \rho_{\mathrm{tie}}(M)\sqrt{\frac{2}{\pi\overline{G}(M)}}\,p_\Delta^{(M)}(0^+)`$ captures BF16 margin density (aggregate accuracy drifts as $`O(\overline{\mathrm{KL}})`$ while per-example flips decay slowly as $`O(\overline{\mathrm{KL}}^{1/2})`$ ).

| Term | Prediction & Honest Boundary | Zero-Fitted-Parameter Evidence | Repro & Archive |
| :--- | :--- | :--- | :--- |
| **Term 1: Micro Format Phase Transition** ( $`C_{\mathrm{fmt}}`$ ) | Smooth $S=1$ distributions favor non-uniform `FP4_E2M1`; entering $S=2$ or rotated channel outliers hits `FP4`'s $`15^2<256`$ pigeonhole wall and flips decisively to hole-free `INT4`. | `1,048,576`-element dot products ( $G=128$ , `E8M0`+ $`H_{128}`$ ): at $S=1$ , `FP4` leads Gaussian/Laplace/Student- $t$ by **`0.8–3.3 dB`**, while `INT4` beats rotated channel outliers by **`+9.16 dB`**; at $S=2$ , hole-free `INT4` sweeps **`10/10`** regimes (`+8.4–10.1 dB` vs fixed 2-slice `FP4`, `+4.8–12.3 dB` vs adaptive `FP4Ad`, `+1.1–3.1 dB` vs symmetric `Sym7`). | `python3 benchmarks/reproduce_three_term_law.py` |
| **Term 2: Fisher Water-Filling & Jensen Gap** ( $`\widetilde{\lambda}`$ ) | Optimal per-layer bits follow $`b_\ell^* = \bar{b}^* + \frac{1}{2}\log_2\frac{\lambda_\ell/n_\ell}{\widetilde{\lambda}}`$ , strictly outperforming the falsified activation-energy heuristic $`E_{\mathrm{top}}^{\mathrm{act}}`$ . | (1) Pre-registered 12-layer blind test ( $`N_{\mathrm{test}}=80{,}000`$ ): `4.081b`/`2.888b` hit **`0.486%` / `0.483%`** (target `0.500%`, saving `1.193b`); (2) **6 Open LLMs × Full 14,042 MMLU (H20 exact diagonal Fisher)**: held-out (`13,914` Qs) zero-param $`R^2_{\mathrm{e2e}}`$ jumps from negative values (`-1.20 to +0.41`) to **`0.9862–0.9975`** (4/6 models; 0.8B `0.8489`; Qwen3-8B shape `0.9642`), cutting KL **`4.74×–21.96×`** at $`\rho=0.70`$ (`Llama-3.1-8B` **`21.96×`**), with zero significant drop already at **`5.93b`** (`Qwen2.5-7B`, $p=0.566$ ) and **`6.33b`** (`Qwen3-8B`, $p=0.242$ ). | [eval_mmlu_fisher_pareto_h20.py](../../benchmarks/eval_mmlu_fisher_pareto_h20.py) · [Domain 15](../../data/archive/15_mmlu_bstar_pareto_and_gsm8k/) |
| **Term 3: Macro Margin Flip Law** ( $`\kappa_{\mathrm{corr}}`$ ) | Explains why small aggregate accuracy drops hide `5%–15%` per-question flips, predicting flip rates directly from BF16 margin density with zero free parameters. | 6 Open LLMs × `14,042` MMLU × 7 $`\rho`$ levels (`674,016` evals): **`6/6` models obey**$`\overline{\mathrm{KL}}^{1/2}`$ ( $`R^2_{\log}=0.9971\text{--}0.9997`$ , mean exponent `0.5105±0.0251`), 4 sharp models hit zero-param $`R^2=0.937\text{--}0.995`$ ; geometric mean $`T_1 \to T_2`$ KL drops **`76.9×`** and flips drop **`8.77× = √76.9×`**. | [Domain 14](../../data/archive/14_mmlu_14042_intelligence_lossless/) · [Domain 15](../../data/archive/15_mmlu_bstar_pareto_and_gsm8k/) |

---

## 4. Layer 2 → Layer 3: Four Branches Across 10+ Independent CS Fields

> **Plain-language walkthroughs**: [Bridge 2: Master Law → Four Branches](../tree/en/02_L1_to_L2_master_law_to_four_branches.md) · [Bridge 3: Four Branches → 10+ CS Disciplines](../tree/en/03_L2_to_L3_four_branches_to_cs_fields.md)

Verification tiers follow [MASTER_DATA_LEDGER.md](../MASTER_DATA_LEDGER.md): `[Silicon]` = real hardware (NVIDIA H20 / domestic AI accelerator / CPU); `[Synth]` = ASAP7 7nm gate-level synthesis (pre-tapeout); `[Formal/Sim]` = SAT/R1CS/exhaustive proof or discrete-event simulation.

### Branch A: Progressive Bandwidth & Spatiotemporal Water-Filling (Mode 2 + Term 2)

| CS Discipline | Upstream Mechanism | Verifiable Evidence & Tier | Code & Archive |
| :--- | :--- | :--- | :--- |
| **LLM Inference & Serving** | In-register `W4→W8` unpack removes dual copies; mixed `T1/T2` matches bandwidth to flip bounds. | `[Silicon]` Domestic AI accel 512-bit SIMD unpack **`1,227–1,658 GB/s`** (8 cards save `27.4 GiB`), fused `W4A16` GEMV **`1.42×–2.07×`**, 8-card 125B 349-task `c=32` **`1.39×`**; H20 8 open models `c=32` **`1.40×–1.96×`**, peak VRAM **`-39.1% to -62.3%`**. | [allint4/inference/](../../allint4/inference/) · [Domain 06](../../data/archive/06_production_serving_and_dom_accel/) |
| **Long-Context KV Cache** | `U7-MCKP` convex-hull allocation + `U8-Row` $O(1)$ zero-copy carry-eviction by token sensitivity. | `[Silicon][Formal]` Real `Qwen3-4B` / `Llama-3.1-8B` **`89.1M` attention rows, `0` violations**; `458,760` carry-evictions `0` bit error; domestic accel KV codec `500.7 / 860.7 GB/s` (`3.76×` compression, `0` error). | [kv_carry_evict.py](../../allint4/systems/kv_carry_evict.py) · [Domain 01](../../data/archive/01_kv_cache_and_mckp/) |
| **Networking, RDMA & Collectives** | Send Plane 0 first for anytime compute; `GF(256)` UEP protects high-sensitivity planes under packet loss. | `[Silicon][Sim]` Zero-dequant `INT8` EP All-to-All **`1.68×`** (`2.933 vs 4.916 ms`); `E8M0` `ReduceScatter` cuts traffic **`1.97× / 3.88×`**; `10,000` burst drops `0` violations, 35% loss gives `0` error on protected planes. | [bitplane_comm.py](../../allint4/systems/bitplane_comm.py) · [Domain 02](../../data/archive/02_networking_and_rdma/) |
| **Vector Databases & ANN** | Spatial dual of Term 3 margins: Plane 0 computes exact distance bounds to prune; only $`\Delta \approx 0`$ pulls Plane 1. | `[Silicon]` **`30M` bound checks, `0` false drops** (100% Recall@10); C++ AVX/NEON on GIST-1M vs `FP32_Flat_CPP`: R1 8-thread **`7.35×`**, R3 **`5.355×`**, `Qwen3-4B` embeddings **`4.46×`**. | [bitplane_ann.py](../../allint4/systems/bitplane_ann.py) · [Domain 07](../../data/archive/07_vector_db_ann/) |
| **3D Graphics (3DGS) & VR/XR** | Single columnar bit-plane layout gives zero-copy continuous LoD and foveated rendering (Plane 0 periphery, 0+1 fovea). | `[Silicon][Sim]` `Crest-Gated RHT-128` beats near-equal-byte scalar INT4 by **`+20.3 to +24.0 dB`**; H20 2.1M splats VRAM **`7.47×`** smaller (`66.29 vs 494.93 MB`), LoD `253 µs` (`8.84×`); VR binocular BW **`6.48×–6.53×`** lower, `p99 = 7.15 ms`, 30% loss blackout `1.25%` (vs EEP `23.25%`). | [bitplane_3dgs.py](../../allint4/systems/bitplane_3dgs.py) · [bitplane_vr.py](../../allint4/systems/bitplane_vr.py) · [Domains 11–12](../../data/archive/11_3d_graphics_3dgs/) |

### Branch B: Exact Associativity & Formal Determinism (Mode 1 `Q32`, $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ )

| CS Discipline | Upstream Mechanism | Verifiable Evidence & Tier | Code & Archive |
| :--- | :--- | :--- | :--- |
| **OS, Storage, VMM & Audit Runtime** | 64B cache-line & 4KB OS page alignment: `O_DIRECT` cold start loads Plane 0 first; CUDA VMM evicts Plane 1 pages cleanly. | `[Silicon]` 4× H20 cold TTFT **`5.91×–7.36×`** (`2.01×–3.70×` within `O_DIRECT`); CUDA VMM reclaims **`49.6%–66.3%`** HBM in `0.78–16.38 ms`; CPU == GPU cross-hardware `Q32` audit **`0.00e+00`** drift (`+2.7%–10.4%` overhead). | [bitplane_store.py](../../allint4/systems/bitplane_store.py) · [q32_runtime.py](../../allint4/systems/q32_runtime.py) · [Domain 08](../../data/archive/08_os_storage_vmm_audit/) |
| **Programming Languages & Dependent Precision Types** | Lifts slice depth $S$ , `E8M0` range, and `Theorem 7-Exact` non-overflow into static type `BitPlane<S, E8M0>`. | `[Formal]` **`105,000` adversarial checks, `0` violations**; statically blocks **`5,788` overflows** and `524/524` bogus proofs; auto-synthesized minimal slices cut ops **`1.8×–5.33×`**. | [precision_type_checker.py](../../allint4/systems/precision_type_checker.py) · [Domain 10](../../data/archive/10_programming_languages_types/) |
| **Cryptography (ZKML & FHE)** | Pure integers + exact shifts map natively to BN254 finite field, removing floating-point emulation circuits. | `[Formal]` Exact BN254 field (`0` approx error); **`6.00×`** fewer R1CS constraints (`5.38×–6.91×` sweep), **`52.2×`** smaller Plonkish tables, **`9.33×`** shallower FHE CKKS depth; `5/5` forgery rejections. | [zerofloat_zkml.py](../../allint4/systems/zerofloat_zkml.py) · [Domain 09](../../data/archive/09_cryptography_zkml_fhe/) |

### Branch C: Single Primitive Synthesizing Arbitrary Precision (Eq. 3 Bilinear Radix-16)

| CS Discipline | Upstream Mechanism | Verifiable Evidence & Tier | Code & Archive |
| :--- | :--- | :--- | :--- |
| **Computer Architecture, Verilog RTL & 7nm Silicon** | Homogeneous `INT4×INT4` array + `BitPlane-DMA` replaces separate FP4/INT8/FP16 silos; Term 2 mixing yields system energy break-even $`\rho^* = 97.3\%\text{--}99.99\%`$ despite `+0.93 fJ` single-MAC tax. | `[Synth][Formal]` Zero-FPU/SFU `rtl_ucmc_npu` at ASAP7 7nm: core area **`-14.24%`**, clock **`1.685×`**, `7.859× TOPS/mm²` / `4.938× TOPS/W`; `rtl_bitplane_dma` `584.7 MHz`, `1.341×–4.067×` HBM3e sim BW; `19/19` RTL + `29/29` Yosys SAT pass. (Gate-level synthesis, not taped out.) | [hardware/rtl_ucmc_npu/](../../hardware/rtl_ucmc_npu/) · [Domain 04](../../data/archive/04_architecture_rtl_and_simplex/) |
| **High-Performance Computing (FP64 / FP128 / PDE)** | Stack Radix-16 slices to $S=11..32$ with bottom-slice stochastic rounding (`U3-RMT` saves `1.5` slices) + iterative refinement. | `[Silicon][Formal]` Domestic accel (no native FP64) hits **`1.753 TFLOPS` Staged / `0.025` E2E** true FP64 (`S=12` achieves `0/262,144` bit-exact FP64); `FP64-IR` `6.56e-17`, `FP128-IR` `3.91e-31`; million-cell PDE & chaos N-body **H20 == domestic accel `SHA-256` identical**. | [allint4/hpc/](../../allint4/hpc/) · [Domain 03](../../data/archive/03_hpc_super_fp64_fp128/) |

### Branch D: Decision Flip Bounds, Zero-Float Training & Honest Limits (Term 3 + Falsification)

| Area | Upstream Connection | Verifiable Evidence & Tier | Code & Archive |
| :--- | :--- | :--- | :--- |
| **MMLU & GSM8K Phase Transition** | Directly falsifies "T1 is lossless" and measures `T1 → mixed → T2` on both classification and 300-token reasoning chains. | `[Silicon]` 6 LLMs × 14,042 MMLU (`674,016` evals): `T1` drops `-0.86 to -6.72 pp`, `T2` all McNemar $p > 0.05$ ; 2 LLMs × 1,319 paired GSM8K: `T1` drops `-1.90 / -1.74 pp` ( $p<0.04$ , exact chain `0.0%`), `T2` recovers ( $p>0.24$ ) with exact chain jumping to **`34.1% / 27.9%`**. | [Domains 14–15](../../data/archive/14_mmlu_14042_intelligence_lossless/) |
| **Zero-Float Training & Intelligence Density** | `OrthFisherE8M0` keeps optimizer states in pure shift-scaled integers (`0` FP tensors, `3.94×` smaller) to break the 125B long-context VRAM wall. | `[Silicon]` 64-card domestic accel 125B target `196K` (`CP=16`) runs `25/25` steps saving **`699 GB`** (BF16 OOMs at step 3); 16-model empirical power law $`\gamma=0.8929, R^2=0.9831`$ ; `Lab J v2` cold facts `0.046–0.334` vs algo core `8.63–13.54 bit/bit`. | [orthfisher_e8m0_adamw.py](../../allint4/core/orthfisher_e8m0_adamw.py) · [Domains 05, 13](../../data/archive/05_unified_training_and_196k/) |

---

## 5. Comprehensive Self-Audit: Discovered Flaws, Unresolved Couplings & 430-Paper Prior-Art Audit

> **Why put our open flaws on the front page?** Every paradigm has strict applicability boundaries. Combining our automated 4-database live literature survey ([scripts/exhaustive_lit_survey.py](../../scripts/exhaustive_lit_survey.py), **430 unique primary papers** across arXiv, OpenAlex, DBLP, and Crossref including 2026 preprints) with targeted causal decoupling experiments, we list all **7 discovered flaws, unresolved couplings, and prior-art overlaps** upfront.

### 5.1 Seven Discovered Open Problems & Empirical Failure Boundaries

1. **Term 2 Diagonal-Fisher Breakdown & Weak-Perturbation Applicability Boundary (3× 7B–8B Silicon):** While 4/6 LLMs hit held-out zero-param $`R^2_{\mathrm{e2e}}=0.9862\text{--}0.9975`$, `Qwen3-8B` T1 overshoots by `~2×` (`R=0.503`) whereas `Llama-3.1-8B` (`1.42×`) and `Qwen3.5-0.8B` (`1.54×`) are super-additive. Decoupling on `Qwen3-8B`, `Llama-3.1-8B-Instruct`, and `Qwen2.5-7B-Instruct` isolated 3 opposite-sign couplings (within-layer off-diagonal Hessian `1.75×–2.95×`, `N_cal=128` variance + cross-layer `RMSNorm` compression, and Softmax 4th-cumulant $`\kappa_4`$ sign flip `1.82×–2.75×` vs `0.76×–0.94×`). Our zero-free-parameter **Exact Directional-Jacobian Softmax Law** ([allint4/core/layer1_jacobian_kl.py](../../allint4/core/layer1_jacobian_kl.py), `~2 MB` `[L, N_cal, 4]` storage) lifts `Qwen3-8B` calibration $R^2$ from `+0.0359` to **`+0.8888`** and reaches **`+0.9798`** on `Qwen2.5-7B (fp32)`, while exposing a sharp **Weak-Perturbation Applicability Boundary** ($`\max_\ell \mathrm{KL}_\ell < 0.03`$, i.e. $`\rho \ge 0.10`$): at uniform 4-bit `rho=0.0`, 2nd-order cross-layer propagation splits by architecture (`0.237×` damping on `Qwen3-8B` vs `1.321×` amplification on `Llama-3.1-8B`, dragging `Llama-3.1-8B` full-sweep $R^2$ to `0.694`).
2. **Term 3 Single-Token Law vs. Long-Horizon CoT & the 8-bit Coherence Ceiling:** On `2,638` paired GSM8K trajectories and a local `Qwen2.5-0.5B` causal "Single-Divergence Switchback to FP32" intervention, CoT answer flips split into direct post-divergence quantization damage (dominates T1; switchback removes `62.4%` of flips and restores Acc `16.7% → 66.7%`) vs. model-intrinsic path-branching self-consistency variance $`p_{\mathrm{path}}`$ (dominates T2; **`88.9%`** of flips already occur from the single first diverged token even under exact FP32 continuation). The remaining-horizon integral $`F_{\mathrm{ans}} = q_0 \Phi(hL)`$ yields $`\Delta\bar b^*_{\mathrm{CoT}} = \log_2(q_0 L/2)`$ (**`+1 bit` per `2×` CoT length**), predicting that **8-bit T2 will break on 4K-token o1/R1 reasoning traces and require 12-bit T3**.
3. **Scalar `INT4` `S=3` Asymmetric Overflow & Nested $`E_8`$ Lattice Tradeoffs:** Reusing asymmetric `[-8, 7]` on refinement slices $`s\ge 1`$ clips `3.1%` of residuals and loses `~11 dB` at $S=3$ ; naively switching to mid-rise `q+0.5` drops exact `0` and worsens `Qwen2.5-7B` T2 MMLU KL by **`1.68×`** (`0.0323 → 0.0542`). Carry-propagated nested $`E_8 / 16^S E_8`$ (`Carry_E8`, exact `4.000 S b/dim` + `E8M0` + `0-ULP Q32`) keeps exact `0` and slashes 7B/8B T1 MMLU KL by **`1.31×–1.99×`** (`+1.70 to +3.10 pp` Acc recovered) with zero extra bits—**but** requires offline bottom-up carry encoding (as $`\mathcal{V}(E_8)`$ is not a self-similar reptile) and lacks fused GPU/RTL kernels.
4. **Full-Stack Zero-Float GPU Inference, KV-Decode & End-to-End Training vs. Throughput/Legacy Limits:** Our zero-float GPU Triton suite ([allint4/core/triton_pure_int.py](../../allint4/core/triton_pure_int.py)) and LM engine ([allint4/inference/pure_int_llm.py](../../allint4/inference/pure_int_llm.py), `0` float buffers) verify: (i) 36-layer 8.2B `Qwen3-8B` MMLU (`98.44%` Top-1 agree, `KL=0.004807`, `0 ULP` batch invariance); (ii) full-vocab (`151,936`) pure-int KV-Cache decode + Top-k/Top-p sampling (`KV-Cache == Full-Prefill` at **`0 ULP`**, `2.01s / 20 toks`); (iii) `Q58/Q52` `Softmax`/`SiLU`/`RMSNorm` **beating hardware IEEE-754 `FP64`** vs 50-digit `Decimal` truth in `0.183 ms` (`1.41× / 10.22× / 2.51×–3.89×`), plus `Q26` `LayerNorm`/`GELU`/`ln` beating `FP32` (`13.29× / 2.75× / 4.16×`; applicability: `Q52` holds `|x|<2048` before block `E8M0` shift); and (iv) **100% zero-float end-to-end training** ([allint4/core/pure_int_train.py](../../allint4/core/pure_int_train.py) + [orthfisher_e8m0_adamw.py](../../allint4/core/orthfisher_e8m0_adamw.py): `0` float tensors, `0` PyTorch float autograd, block-`E8M0` analytical backward + `int64` DDP sync + pure-int Newton-Schulz `0 ULP` CPU == CUDA), converging over 40 H20 steps from `5.56280` to **`0.00626`** (FP32 AdamW `0.00631`) and **`0.00498`** with pure-int orthogonalization (`-21.1%` lower than FP32 AdamW). *Honest remaining gaps:* backward `dX/dW` uses a general `16×16` pure-`int64` Triton kernel rather than 7B-scale tiled INT4 TC backward kernels, and legacy compatibility runners (`run.py`, `backend_ops.py`, `ucmc_clean_engine.py`) still retain float wrappers.
5. **Unresolved Coupling Between `UCMC-Ω` and KV-Cache:** Keeping both "attention/KV-free `UCMC-Ω`" and Transformer KV bit-plane quantization in one repo exposes an unresolved memory-architecture coupling. `UCMC-CleanEngine` hits `3/3` NIAH on `Qwen3-8B`/`Llama-3.1-8B` but **`0/3`** on `Qwen2.5-7B-Instruct`; `ucmc_conformal_mixer.v` implements single-cycle gating, not Python's $`O(T^2)`$ operator.
6. **Hardware/Throughput Limits & Dropped Control-Flow Domain:** Smooth $S=1$ favors `FP4_E2M1` by `0.8–3.3 dB`; 7nm single `4×INT4` 8-bit MAC (`61.53 fJ`) costs `+0.93 fJ` over native `INT8` (`60.60 fJ`); without native multi-slice INT4 Tensor Cores, Hopper `27B c=32` throughput is `0.81×` and 125B training shows VRAM feasibility (`196K`) rather than throughput speedup; ASAP7 `7nm` is gate-level synthesis, not silicon tape-out; **Control Flow / FSM is explicitly dropped** (lacks rounding-drift / continuous-precision preconditions).
7. **Statistical Scope & Transparent v1 Retraction:** McNemar $p > 0.05$ is not strict TOST equivalence; only $`b^*_{\mathrm{acc}} \le b^*_{\mathrm{flip}}`$ holds unconditionally; early `v1` circular $B=4$ claim is permanently retracted ([docs/paper/archive/README.md](../paper/archive/README.md)).

### 5.2 430-Paper Live Prior-Art Audit (Prior Art vs. Genuine Increment)

- **Block FP (`E8M0`) & Multi-Limb Emulation:** Prior art: OCP MXFP (`2023`), Ozaki (`2012`), `arXiv:2608.06812` (*Base-13 FP4 Ozaki*, `2026`). *Increment:* `Prop 4-FP4` pigeonhole transition + unified zero-copy columnar Radix-16 + $`H_{128}`$ layout.
- **Exact Associativity & Integer-Only Nonlinearities:** Prior art: Kulisch (`1971`), ExBLAS (`2015`), I-BERT (`ICML 2021`), I-ViT (`ICCV 2023`), `arXiv:2608.13756` (*Integer Alibi*), `arXiv:2606.17781` (*MIVE*), `Zenodo 23986736` (`2026`). *Increment:* `Theorem 7-Exact` prefix non-overflow condition + static dependent precision typing + end-to-end zero-float `int64` prototype.
- **Three-Term Master Law & CoT Flips:** Prior art: BRECQ/SqueezeLLM, `arXiv:2607.01478` (*Boundary-Aware Quant*), `EMNLP 2026` (*Displacement Is Not Direction* & *Quantization Inflates Reasoning*), `arXiv:2606.00206`, `arXiv:2604.13440`, `arXiv:2609.25916`. *Increment:* zero-free-parameter closed-form 3-term unification + CoT remaining-horizon law $`\Phi(hL)`$ + causal switchback isolation of $`p_{\mathrm{path}}`$.
- **Nested $`E_8`$ Progressive Bit-Planes & Cross-Domain Systems:** Prior art: Conway–Sloane (`1982–83`), QuIP# (`ICML 2024`), `arXiv:2603.11021` (*Leech VQ*), `arXiv:2610.15384` (*E8 KV*), `arXiv:2610.27699` (*E8-QAT*), JPEG2000/ZFP, PET (`1996`), RaBitQ (`SIGMOD 2024`), `WakeKV` (`arXiv:2610.02713`), EZKL. *Increment:* carry-propagated equal-rate progressive $`E_8/16^S E_8`$ + `E8M0` + `Q32`, and unifying cross-domain systems under one columnar integer representation.

---

## 6. Quick Reproduction (Zero GPU Needed)

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit

# 1. 6-second check of the Three-Term First-Principles Law (numpy + torch only)
python3 benchmarks/reproduce_three_term_law.py

# 2. Full CPU test suite (289 pytest tests + 216-JSON SHA-256 archive verification)
./reproduce.sh stdlib-tests
./reproduce.sh all-cpu-tests
./reproduce.sh v22-tests
./reproduce.sh archive-query
```

Or explore the `216` verified JSON artifacts directly on Hugging Face:

```python
import json
from datasets import load_dataset

ds = load_dataset("GUNK123/allint4-archive", split="train")
print(len(ds), ds.column_names)
sample = json.loads(ds[0]["payload_json"])
```

---

## Authors & License

Authors: Keyao Zhang\*, Gemini Neon High\* (\*Co-first authors).  
Released under the [MIT License](../../LICENSE).
