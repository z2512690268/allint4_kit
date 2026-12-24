# 02 · HPC & Post-IEEE-754 Scientific Computing (`AllINT4-HPC` / `Super-FP64`)
### 高性能计算与超 FP64 / FP128 科学计算

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in Scientific Computing
Modern AI accelerators (NPU/TPU/consumer & inference GPUs) strip out hardware `FP64` units to maximize `INT8`/`INT4` Tensor Core area — some chips even **silently downcast PyTorch `.double()` to FP32**! Meanwhile, even full-FP64 supercomputers suffer non-associative rounding drift across GPU vendors, thread schedules, and chaotic integrators, and hit the `1.11e-16` machine-epsilon wall on ill-conditioned PDEs.

## 2. How AllINT4 Changes the Frontier
- **Bit-Exact `INT → INT32 → INT64` Shift-Add Phase Transition**: Decomposes IEEE-754 FP64 or Double-Double FP128 matrices into exact integer limbs, executes on native high-TOPS integer Tensor Cores (`torch._int_mm` / `INT4` TC), and accumulates exact partial sums in associative `int64` (`106`-bit super-accumulator) with on-device super-limb folding (`8.0×` D2H traffic cut).
- **Adaptive `INT4-IR` + Power-of-2 Ruiz Equilibration**: Reaches **`FP128` (`~10^-31`)** accuracy on ill-conditioned linear systems and $`10^8`$-contrast PDEs using ONLY integer matrix units.

## 3. Verified Dual-Hardware Measurements (NVIDIA H20 + Domestic AI Accelerator) & Honest Boundaries
- **Zero-FP64 某国产芯片 Silicon (`raw_int_mm_peak = 436.94 TOPS @ N=4096` / `525.54 TOPS @ N=8192`; Staged Kernel vs E2E incl. Python/host encoding explicitly separated)**:
  - `N=8192` true-FP64 (`S=9`): **`1.753 TFLOPS` staged** (**`2.95×` vs NVIDIA H20 native `0.594` under the staged metric**; `block8x8_bit_mismatches = 5`) / **`0.025 TFLOPS` E2E**;
  - `N=8192, 7-bit, S=11` (`0 / 64` on 8×8 spot check): **`1.210 TFLOPS` staged** (`2.04×` H20 native under staged metric) / **`0.018 TFLOPS` E2E** (at `N=512`, `S=11` has `3 / 262,144` mismatches while full-matrix **`0 / 262,144` IEEE-754 bit-exact FP64 is achieved at `S=12`**);
  - `N=4096` FP128 (`136` slice GEMMs): **`0.415 TFLOPS` staged** / **`0.006 TFLOPS` E2E** (`0` block mismatches; full-matrix `0 / 524,288` Double-Double bit diffs vs CPU verified at `N=512`, `256` slice GEMMs, `2.11e-33` err).
- **NVIDIA H20 (`N=8192, S=9`)**: **`0.848 TFLOPS` staged** (`1.43×` its own native FP64 `0.594 TFLOPS` at `72×` lower error) / **`0.017 TFLOPS` E2E**.
- **End-to-End Scientific Workloads**:
  - Dense $N=4096$ HPL-scale IR on 某国产芯片: **`6.56e-17` residual** (`2.03e8×` better than 某国产芯片 native `1.33e-8`); FP128-IR hits **`3.91e-31`** ( $N=2048$ ).
  - **100% Cross-Vendor `H20 == 某国产芯片` `SHA-256` Bit-Identity** across:
    - **`1,048,576`-unknown** 2D Poisson PDE (`9.49e-11` vs 某国产芯片 native stall `3.94e-2`; FP128 breaks $`10^8`$-contrast wall by `2.43e6×`),
    - `N=2048` symmetric eigensolver (`6.49e-14` res / `1.97e-15` ortho),
    - Chaotic Yoshida-4 N-Body (`N=512`, 100 steps: **`0 / 1,536` permutation bit diffs**, `L2=0.0`, vs `1,536/1,536` diffs on both native H20 and 某国产芯片).
- **Honest Boundaries**: Current Python/host slice encoding leaves E2E TFLOPS (`0.006–0.025`) far below staged kernel throughput (`0.415–1.753`) until encoding is fused on-device; `2.95×` holds strictly under the staged metric; small matrices (`N < 256`) are kernel-launch-bound; ultra-ill-conditioned solves ( $`\kappa > 10^{14}`$ ) need extra refinement slices (`S=3..5`).

## 4. Run It Now
```bash
python3 allint4/hpc/super_fp64_ir.py
python3 allint4/hpc/allint4_hpc.py
python3 -m unittest tests/test_allint4_hpc.py -v   # 11 HPC unit tests (C++17 g++/clang++ accelerates C++ ext; set ALLINT4_DISABLE_CPP_EXT=1 for pure-NumPy)
```
- Code: [allint4_hpc.py](../../allint4/hpc/allint4_hpc.py) · [super_fp64_ir.py](../../allint4/hpc/super_fp64_ir.py) · [test_allint4_hpc.py](../../tests/test_allint4_hpc.py)
