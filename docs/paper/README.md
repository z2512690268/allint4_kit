# Papers

## 1. Concise First-Principles Kernel Papers (Recommended Starting Point)
- **[`AllINT4_Three_Term_Law_8Page.pdf`](./AllINT4_Three_Term_Law_8Page.pdf)** — **Paper 1, 8 pages (Dec 24, 2026, preserved intact)**: Self-contained formal derivation and verification of the first-order Three-Term Master Law ( $`\bar{b}^*(M,\epsilon) = \frac{1}{2}\log_2 C_{\mathrm{fmt}} + \frac{1}{2}\log_2(N\widetilde{\lambda}(M)) + \log_2(\kappa_{\mathrm{corr}}(M)/\epsilon)`$ ) under `Q32` Mode 1 decoupling and hole-free Radix-16 `INT4` bit-planes, with 6-second CPU reproduction ([`benchmarks/reproduce_three_term_law.py`](../../benchmarks/reproduce_three_term_law.py)).
- **[`AllINT4_All_Order_Spherical_Law_6Page.pdf`](./AllINT4_All_Order_Spherical_Law_6Page.pdf)** — **Paper 2 (Companion All-Order Proof Paper), 6 pages (Dec 25, 2026)**: Independent proof paper explicitly cataloguing the **4 weak-perturbation boundary conditions omitted in Paper 1** and the exact quantitative errors they cause under strong `S=1` (4-bit) quantization and structural pruning, then proving the exact **Spherical Law of Cosines / Pythagorean Depth Law** ($\Psi_\ell = \Psi_{\mathrm{prop},\ell} + \frac{1}{2}\ln(1 + v_{\perp,\ell}/(1-\gamma_\ell)^2)$), the **Exact KL Cumulant Generating Function (CGF) Identity** (with exact $\kappa_4$ sign reversal at $p_1^* = \frac{1}{2}+\frac{\sqrt{3}}{6} \approx 0.7887$), the **Bounded Margin-Flip Convolution**, and **Corollary 4** recovering Paper 1 identically in the weak limit—verified on H20 silicon across `Qwen3-8B` (36L), `Llama-3.1-8B-Instruct` (32L), and `Qwen3-Coder-30B-A3B-Instruct`. (High-school-readable companion series: [`docs/science/`](../science/README.md).)
- **[`AllINT4_First_Principles_Brief_ZH.pdf`](./AllINT4_First_Principles_Brief_ZH.pdf)** — **4-page Chinese Precision Technical Brief (Dec 24, 2026)**: Concise Chinese summary embedding the First-Principles Tree visual poster, formal law, all 15 verified domains, and explicit boundaries.

## 2. Full-Stack Monograph (v3.0, 49 Pages)
- **[`AllINT4_Grand_Unified_Monograph_v3.pdf`](./AllINT4_Grand_Unified_Monograph_v3.pdf)** — **v3.0 (49 pages, Dec 23, 2026)**: Co-first-author edition (*Keyao Zhang & Gemini Neon High*, companion to [`arXiv:2612.34098v3`](https://arxiv.org/abs/2612.34098) and Zenodo [`10.5281/zenodo.25429718`](https://doi.org/10.5281/zenodo.25429718)), covering the full 15-domain empirical ledger, 6-model × 14,042-question MMLU audit, GSM8K paired verification, and system/hardware implementations.

---

### Archival Audit Snapshot (For Historical Verification Only)
- [`archive/README.md`](./archive/README.md) — Historical v1 errata notice (v1 PDF removed from repo; immutable snapshot permanently archived at [arXiv:2612.34098v1](https://arxiv.org/abs/2612.34098v1)).
