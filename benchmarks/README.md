# Benchmarks (`benchmarks/`)

Retained benchmark scripts after the 2026-12-26 cleanup (all pure-simulation, synthetic-only, and retracted scripts removed):

- `reproduce_three_term_law.py` — Reproduces the Term 1 (`INT4` vs `FP4` SNR) / Term 2 (Fisher water-filling) / Term 3 (margin-density flip law) analysis from the retained `data/archive/14_*` and `15_*` JSONs.
- `eval_mmlu_fisher_pareto_h20.py` — Full 14,042-question MMLU Fisher Pareto evaluation script (simulated weight quantization on GPU).
- `kappa4_check.py` — Kurtosis / outlier-spread check helper.
- `smoke_test.py` — Lightweight CUDA smoke test.
- `train/` — Training, `Q32` integer DDP, and `OrthFisherE8M0SRAdamW` benchmark scripts (short-horizon experiments; see `README.md` for honest limitations).
- `hpc/` — Deterministic integer FP64/FP128 accuracy & reproducibility benchmarks (accuracy/determinism reference, not competitive in E2E TFLOPS).
