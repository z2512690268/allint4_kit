# AllINT4 Cross-Platform & Silicon Porting Guide (`AllINT4 Kit v3.0`)

**English** | [简体中文](PORTING_GUIDE.zh-CN.md)

This guide defines the **unified Slice-Major Radix-16 Bit-Plane storage contract** and the **7 portable compute / systems / RTL primitives** needed to bring up `allint4_kit` on any CPU, GPU, NPU, distributed fabric, or custom ASIC/FPGA.

> **Repository Layout Reference:** All Python libraries live under [allint4/](../allint4/), and all synthesizable Verilog-2001 RTL and fused CUDA/Triton/C++ kernels live under [hardware/](../hardware/).

---

## 1. Universal Slice-Major Bit-Plane Storage Contract

Every domain in `allint4_kit` (LLM weights, KV cache, checkpoints, vector databases, 3D Gaussian scenes, and scientific tensors) shares ONE zero-duplication physical layout:

| Layer / Component | Physical Representation | Key Property |
| :--- | :--- | :--- |
| **Bit-Plane Slices (`Plane 0, 1, 2, ...`)** | **Slice-Major** contiguous `4-bit` nibble-packed `uint8` slabs (`2` nibbles/byte: `lo = q_even + 8`, `hi = q_odd + 8`, signed `[-7, +7]` on Plane 0, unsigned `[0, 15]` on refinement planes) | Dropping `Plane k` is an **`O(1)` zero-copy metadata/VMM unmap** — zero re-encoding, zero data movement |
| **Block Scales (`G = 128`)** | `1-byte` `uint8` **`E5M3-Ceil`** (`bits[7:3]=exp+15, bits[2:0]=mant`) for inference/storage, or **`E8M0`** (`int8` pure power-of-2 shift exponent) for zero-float training & optimizer state | Eliminates `FP16` subnormal underflow on `1e-8..1e-30` gradients (`4,185×` accuracy jump) |
| **Compact SoA Directory** | Flat `4 KiB`-aligned (storage) or `2 MiB`-aligned (CUDA VMM) Struct-of-Arrays (`exp[]`, `tier[]`, `ptr_p0..2[]`) | **`1.66%`** (`17/1024`, **`1.71%`** incl. page table) on-chip SRAM overhead (`BitPlane-DMA`), `<0.0013%` file overhead (`BitPlane-FS`) |
| **Input Source Adapters** | [allint4/inference/source_adapters.py](../allint4/inference/source_adapters.py) ingests **BF16 / FP16 / FP32 / FP8 E4M3 / NVFP4 / MXFP4** | Single unified output format + self-describing `allint4_manifest.json` |

---

## 2. The 7 Hardware & Systems Porting Primitives

### Primitive 1: `int4_gemm_g128` — Group-128 Native `INT4` GEMM (Inference & Training)
- **Math**: `Y[M, N] = sum_{g=0}^{K/128-1} (sx[m, g] * sw[n, g]) * dot_int4(X[m, g], W[n, g])`, where `max |acc_128| = 128 × 7 × 7 = 6,272` (guaranteed zero `int16` overflow).
- **Included References**:
  - CUDA Hopper/Ampere: [hardware/kernels/cuda_dp4a_g128_gemm.cu](../hardware/kernels/cuda_dp4a_g128_gemm.cu) + [hardware/kernels/fused_triton_w4a16_w8a16.py](../hardware/kernels/fused_triton_w4a16_w8a16.py)
  - Domestic AI Accelerator : [hardware/kernels/dom_accel_triton_ops.py](../hardware/kernels/dom_accel_triton_ops.py) (native `int4` Tensor Core GEMM + **`2M`-Batched-Slice Single-Weight-Fetch** stacking `[A_hi; A_lo]` so `W4` is read from HBM once: `1.81×` on 8B, `2.09×` on 70B)
  - x86_64 (`AVX-512 VNNI`/`AVX2`) & Apple Silicon (`NEON SDOT`): [hardware/kernels/cpu_simd_g128_gemm.cpp](../hardware/kernels/cpu_simd_g128_gemm.cpp)

### Primitive 2: `fused_fwht128_quant_u4` — Multiplier-Free `H_128` Outlier Collapse + Pack
- **Math**: Single-pass 7-stage `±1` butterfly (`a ± b`, **zero multiplications**) in registers/SRAM -> group `amax` -> `E5M3-Ceil` / `E8M0` scale -> packed `uint8` nibbles. Collapses 48-layer weight scale spread by **`125.5×`** on real 125B weights.
- **Included References**: [hardware/kernels/cuda_fused_fwht128_quant.cu](../hardware/kernels/cuda_fused_fwht128_quant.cu) (`103–112×` vs unfused PyTorch), [allint4/systems/bitplane_3dgs.py](../allint4/systems/bitplane_3dgs.py) (Crest-Gated `RHT-128`), and [hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v](../hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v) (`2.254 GHz` ASAP7 7nm).
- **Porting Tip**: Always use native register shuffles (`__shfl_xor_sync` on CUDA, `__shfl_xor` on ROCm, `VADD/VSUB` on Ascend C, 64-cluster SIMD on Domestic-Accel) — never scalar 1D loops.

### Primitive 3: `blk32_int4_sdpa` & Carry-Evict Progressive KV Cache
- **Math**: Asymmetric `4-bit` `Blk32` per-channel `K` (`E5M3`) with auto-detected `rope_dims ∈ {16, 64}` in 2-slice `8-bit`, per-token `4-bit` `V`, and bit-exact carry-propagating downgrade (`0` bit diffs across `458,760` paths).
- **Included References**: [hardware/kernels/cuda_dp4a_blk32_attn.cu](../hardware/kernels/cuda_dp4a_blk32_attn.cu), [allint4/inference/backend_ops.py](../allint4/inference/backend_ops.py), [allint4/systems/kv_carry_evict.py](../allint4/systems/kv_carry_evict.py).

### Primitive 4: Zero-Magic $`\tau^*(K)`$ Dynamic Multi-Slice Training & `0`-Float `E8M0` Optimizer
- **Math**: Automatically selects slice count `S ∈ {1, 2, ...}` via $`\tau^*(K) = \frac{\sqrt{2\ln K}}{127\sqrt{3}}`$ (zero magic numbers) paired with `0`-float-bit `OrthFisherE8M0SRAdamW` (`int8 m`, `uint8 sqrt(v)`, `int8 E8M0` shift exponent -> `3.94×` state compression, `12.02 GB/card` saved on 125B SFT) and 2-step norm-preserving Newton-Schulz.
- **Included References**: [allint4/core/zero_magic_slicing.py](../allint4/core/zero_magic_slicing.py), [allint4/core/orthfisher_e8m0_adamw.py](../allint4/core/orthfisher_e8m0_adamw.py), [allint4/core/ucmc_omega_v2.py](../allint4/core/ucmc_omega_v2.py).
- **Honest Training Porting Note**: Check whether your vendor BLAS exposes a native `TN` (`dW = dY^T @ X`) grouped `INT8`/`INT4` GEMM for MoE backward; if not, keep that `~11.5%` MoE `dW` path in BF16 until a custom kernel is added.

### Primitive 5: `Q32 int64` Bitwise-Deterministic Super-Accumulator & `NCCL_SUM(int64)`
- **Math**: Bijective Radix-16 nibble contractions accumulated into exact associative `int64` (`Q32`) with overflow guard (`__clzll` / 7-bit shift `ood_flag`) + integer `NCCL_SUM(ncclInt64)` collectives -> **`0.00e+00` bit drift** across `B=1..64`, `TP=1..4`, `DP=1..4`, and independent CPU audit replay (`GPU == CPU`).
- **Included References**: [allint4/core/q32_deterministic.py](../allint4/core/q32_deterministic.py), [allint4/systems/cuda_bitplane_q32.cu](../allint4/systems/cuda_bitplane_q32.cu), [allint4/systems/q32_runtime.py](../allint4/systems/q32_runtime.py).

### Primitive 6: Exact `INT8/INT4 → INT32 → INT64` Shift-Add Super-FP64 / FP128 GEMM
- **Math**: Decompose FP64/FP128 operands into Radix-16/base-128 integer slices, execute native `torch._int_mm` (`int8 × int8 → int32`, `raw_int_mm_peak = 436.94 TOPS @ N=4096` / `525.54 @ 8192`) or `INT4` Tensor Cores, and shift-add exact partial products in `int64` (`0 / 262,144` FP64 & `0 / 524,288` FP128 bit mismatches verified at `N=512` on real accelerator silicon; `1.753` staged / `0.025` E2E TFLOPS at `N=8192`).
- **Included References**: [allint4/hpc/super_fp64_ir.py](../allint4/hpc/super_fp64_ir.py), [allint4/hpc/allint4_hpc.py](../allint4/hpc/allint4_hpc.py).

### Primitive 7: Systems, Storage (`O_DIRECT` + CUDA VMM), SIMD Search & Synthesizable Silicon RTL
- **Storage & Elastic Memory**: [allint4/systems/bitplane_store.py](../allint4/systems/bitplane_store.py) (`4 KiB` `O_DIRECT` multi-thread reader + `2 MiB` CUDA Driver VMM `cuMemUnmap`/`cuMemRelease` for `0.78–16.38 ms` zero-copy HBM reclamation).
- **CPU SIMD Vector DB**: [allint4/systems/bitplane_ann_core.cpp](../allint4/systems/bitplane_ann_core.cpp) (auto-compiles with `-O3 -march=native` for AVX-512 / AVX2 / ARM64 NEON).
- **Synthesizable Verilog-2001 RTL (18 modules across 3 ASIC subsystems)**:
  - [hardware/rtl_int4_datapath/](../hardware/rtl_int4_datapath/) (4 modules: composable `INT4` PE + `Q32` arbiter)
  - [hardware/rtl_bitplane_dma/](../hardware/rtl_bitplane_dma/) (8 modules: slotted `BitPlane-DMA` HBM3e controller, `584.7 MHz` ASAP7)
  - [hardware/rtl_ucmc_npu/](../hardware/rtl_ucmc_npu/) (6 modules: **Zero-FPU / Zero-SFU `UCMC-Ω` AI Chip Core** + apples-to-apples BF16+SFU baseline; ASAP7 7nm `dual_pdk_synthesis.json`: `7.859×` raw TOPS/mm², `4.938×` raw TOPS/W, `364.3 MHz` [`1.685×`], `2.207×` 309M train / `1.221×–3.132×` 5-workload iso-area throughput).
  - Synthesize directly with standard open-source **Yosys 0.72 + ABC + OpenSTA** targeting ASAP7 7nm or SkyWater Sky130 130nm.

---

## 3. Accelerator Bring-Up Checklist

| Target Platform | Core GEMM (`Primitive 1/6`) | `H_128` (`Primitive 2`) | `Q32` / VMM / Comm (`Primitive 5/7`) | Current Status |
| :--- | :--- | :--- | :--- | :---: |
| **NVIDIA CUDA (Hopper / Ampere)** | `__dp4a` / `mma.sync` / Triton `W4A16+W8A16` / `torch._int_mm` | `cuda_fused_fwht128_quant.cu` (warp shuffle) | `cuda_bitplane_q32.cu` + CUDA Driver VMM + `NCCL_SUM(int64)` | **Included (Auto-JIT)** |
| **Domestic AI Accelerator ** | native `int4` TC GEMM + `2M`-Batched + `torch._int_mm` | Accelerator 64-cluster SIMD butterfly | `dom_per_token_quant_int8` + RDMA | **Included & Silicon-Verified** |
| **x86_64 (`AVX-512` / `AVX2`)** | `vpdpbusd` (`cpu_simd_g128_gemm.cpp` + `bitplane_ann_core.cpp`) | L1 SIMD 7-stage butterfly | Exact `int64` CPU audit replay | **Included (Single-file C++17)** |
| **Apple Silicon (`arm64` NEON)** | `vdotq_s32` (`clang++ -O3 -mcpu=native`) | NEON 128-lane butterfly | Exact `int64` CPU audit replay | **Included (Zero OpenMP)** |
| **AMD ROCm (`MI300X`)** | `__builtin_amdgcn_sdot8` / `mfma_i32_16x16x32_i8` | Wave64 `__shfl_xor` butterfly | HIP VMM + RCCL `int64` | ~150 LoC HIP port |
| **Huawei Ascend (`910B/C`)** | Ascend C `MMAD` INT4/INT8 cube + `Fixpipe` | Vector core `VADD/VSUB` 128-lane UB | HCCL `int64` + UB `Q32` | ~200 LoC Ascend C port |
| **Custom ASIC / FPGA (Zero-FPU)** | `rtl_ucmc_npu/ucmc_int4_systolic_pe.v` (`dot4` iso-16b) | `ucmc_h128_butterfly.v` (`0` mults, `2.25 GHz`) | `rtl_bitplane_dma/` (`584.7 MHz`, `1.66%` / `1.71%` SRAM) | **18 Verilog-2001 Modules Included** |

---

## 4. Measured Speed vs. Native Baselines & Hard Physical Boundaries

Our 100% zero-float Triton reference stack ([triton_pure_int.py](../allint4/core/triton_pure_int.py), [pure_int_llm.py](../allint4/inference/pure_int_llm.py), [pure_int_train.py](../allint4/core/pure_int_train.py), [orthfisher_e8m0_adamw.py](../allint4/core/orthfisher_e8m0_adamw.py)) establishes an honest baseline distinguishing **commercial floating-point GPU emulation** from **native `INT4×INT4` matrix silicon**:

### 4.1 Commercial FP GPU (NVIDIA H20, No Native `INT4×INT4` / `int64` Tensor Cores)

| Benchmark (Single NVIDIA H20 GPU) | Native PyTorch / cuBLAS | 100% Pure-`int64` Triton Stack | Ratio | Primary Cause |
| :--- | :---: | :---: | :---: | :--- |
| **`4096×4096` Linear (`M=1` Decode)** | `0.019 ms` (FP16) | `0.077 ms` (`Q32 S=2`) | **`4.12×` slower** | Scalar `int64` ALU accumulation (no Tensor Core) |
| **`4096×4096` Linear (`M=32` Prefill)** | `0.063 ms` (FP16) | `0.864 ms` (`Q32 S=2`) | **`13.81×` slower** | Same (using `INT8` TC intra-group + `int64` inter-group closes gap to `~1×`) |
| **3 Nonlinearities (RMSNorm+Softmax+SiLU)** | `0.056 ms` (FP16) / `0.066 ms` (FP64) | `0.144 ms` (`Q26` >FP32) / `0.220 ms` (`Q52` >FP64) | **`2.57×` / `3.33×` slower** | Beats hardware FP32/FP64; `< 2%` of LLM runtime (`< 5%` end-to-end tax) |
| **36-Layer 8.2B Full-Vocab KV Decode (20 toks)** | Typical eager `~35–60 tok/s` | **`10.0 tok/s`** (`2.01 s`, `KV == Prefill 0 ULP`) | **`~3.5×–6×` slower** | Dominated by scalar `int64` linear GEMM |
| **40-Step 2-Layer Zero-Float Training** | `3.94 ms/step` (FP32 AdamW) | `97.95 ms/step` (`0` float tensors, Loss `0.00498` < FP32 `0.00631`) | **`24.89×` slower** | Fine-grained Python launch overhead + unfused `16×16` backward kernel |

### 4.2 Native `INT4×INT4` Silicon Speed Boundaries & Winograd $2S-1$ Lower Bound

1. **Bandwidth-Bound Decode & Mixed Water-Filling Beat Native:** On hardware with native `INT4×INT4` matrix units, single-slice `gK` achieves **`2.6×–8.6×`** over BF16, **`1.4×–2.7×`** over FP16, and **`1.4×–2.1×`** over INT8; combining Fisher water-filling ($\rho \le 0.4$) with `2M`-batched single-weight-fetch preserves accuracy and speedup.
2. **Compute-Bound Dense `T2` ($S=2$) & Why Sub-Quadratic Karatsuba Cannot Rescue $S=2$:** By Winograd's bilinear rank theorem, any exact $S=2$ multiplication requires at least $2S - 1 = 3$ base multiplications (Karatsuba at $S=2$ still takes 3 products, AND its middle term $W_0 + W_1 \in [-16, 14]$ is 5-bit, overflowing 4-bit lanes; sub-quadratic Karatsuba yields net `2.29×–4.21×` speedups only at $S \ge 8$ HPC). Thus dense $S=2$ at large $M$ beats FP16 only when hardware `INT4 / FP16` peak TOPS ratio exceeds **`3×`**—otherwise use mixed water-filling or homogeneous zero-FPU `INT4` arrays (`rtl_ucmc_npu`, `7.86×` area density).
3. **Critical Porting Guards:** (i) Never call unfused slow-path vendor `g128` INT4 libraries (up to `14×` slower than `gK` on measured silicon)—fuse group-128 `E8M0` shifts in on-chip SRAM; (ii) keep `Q32` epilogues strictly integer (`int32 → shift → int64`) for `0 ULP` determinism; (iii) zero-clamp integer `exp2` at the causal mask floor so round-to-nearest cannot leak `e=1` from masked future tokens.
