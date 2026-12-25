# Sanitized Experimental Archive (`data/archive/`)

This directory holds **118 sanitized raw JSON records across 10 retained domains** (`MANIFEST.json`, verified via `python3 data/archive/query_archive.py --verify`).

Pure-simulation, synthetic-only, or retracted domains (`01_kv_cache_and_mckp`, `02_networking_and_rdma`, `11_3d_graphics_3dgs`, `12_virtual_reality_xr`, `13_intelligence_density_and_zero_train`) were intentionally removed during the 2026-12-26 audit cleanup.

## Retained Domains

| Domain | Files | Notes & Honest Scope |
|---|---:|---|
| `03_hpc_super_fp64_fp128/` | 23 | Deterministic multi-slice integer FP64/FP128 accuracy & SHA-256 parity. E2E throughput is `0.018–0.025 TFLOPS` (far behind GPU FP4 Ozaki); accuracy/determinism reference only. |
| `04_architecture_rtl_and_simplex/` | 36 | Pre-layout Yosys/ABC gate-level synthesis (ASAP7 7nm / Sky130) and DMA simulations. Not post-P&R or taped out; pure 4-bit ties OCP MXFP4. |
| `05_unified_training_and_196k/` | 13 | 64-GPU 125B 196K SFT 25-step memory-wall run + short-horizon format diagnostics. Not long-horizon pretraining. |
| `06_production_serving_and_dom_accel/` | 3 | Raw serving & microbenchmark logs (includes negative results where unpacked W4→W8 is slower than W8A8 and `M≥2` is slower than BF16). |
| `07_vector_db_ann/` | 10 | 1.2M vector deterministic zero-false-negative search (faster than FP32 flat on low/mid-dim; degrades to `0.41×` FP32 on 4096D Llama embeddings). |
| `08_os_storage_vmm_audit/` | 7 | 4×H20 `O_DIRECT` progressive cold-start, CUDA VMM plane reclamation, and linear-layer `Q32` zero-drift logs. |
| `09_cryptography_zkml_fhe/` | 3 | Small-scale BN254 Spartan+Hyrax R1CS/Plonkish counts and 98K LM runs (high PPL drop; analytical FHE depth only, no ciphertext execution). |
| `10_programming_languages_types/` | 3 | 200,974 codepoint + 105,000 adversarial verification trials for `precision_type_checker.py` (static checker only; no hardware codegen). |
| `14_mmlu_14042_intelligence_lossless/` | 6 | Full 14,042-question MMLU across 6 models (`0.8B–8B`), comparing single-slice (`T1`, `-1.12` to `-6.20 pp`) and two-slice (`T2`). |
| `15_mmlu_bstar_pareto_and_gsm8k/` | 14 | 6-model MMLU Pareto sweeps (`674,016` evals, Term 3 flip law $R^2=0.9990\text{–}0.9996$) and 2-model full 1,319-question GSM8K runs. |

## Verification

```bash
python3 data/archive/query_archive.py --verify
python3 data/archive/query_archive.py --summary
```
