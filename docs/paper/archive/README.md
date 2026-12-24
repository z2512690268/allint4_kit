# Historical v1 Errata & Archival Notice

The initial v1 PDF (`AllINT4_Grand_Unified_Monograph_v1.pdf`) has been removed from this repository so readers are not accidentally routed to superseded derivations. The immutable original v1 snapshot remains permanently archived on arXiv:

- **Immutable v1 record**: https://arxiv.org/abs/2612.34098v1
- **Current version (v3.0)**: [`../AllINT4_Grand_Unified_Monograph_v3.pdf`](../AllINT4_Grand_Unified_Monograph_v3.pdf) ([arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [Zenodo](https://doi.org/10.5281/zenodo.25569629))

## Errata on v1

1. **Circular `B=4` optimality argument (deprecated)**: The heuristic derivation in v1 claiming `B=4` as a universal optimum was circular and is formally withdrawn. Starting from v2/v3, the choice of `INT4` is grounded instead in non-circular results (`Proposition 4-FP4` pigeonhole bound $`15^2 = 225 < 256`$, `Theorem 1B` crest-factor bit tax under $`H_{128}`$, and gate-level 7nm/45nm synthesis comparisons that explicitly note 4×INT4 single-MAC arithmetic energy `61.53 fJ` exceeds native INT8 `60.60 fJ`).
2. **Single-slice 4-bit losslessness (refined)**: Single-slice INT4 (`T1`) is not lossless on full benchmarks (full MMLU drops `1.12–6.20 pp`; full GSM8K drops `1.74–1.90 pp`); see v3.0 and `docs/articles/27_margin_density_flip_law_and_bstar_phase_transition.md` for the full paired measurements and explicit limitations.
