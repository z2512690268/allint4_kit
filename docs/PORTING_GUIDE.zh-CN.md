# AllINT4 全平台硬件算子与芯片移植指南（`AllINT4 Kit v3.0`）

[English](PORTING_GUIDE.md) | **简体中文**

本指南定义了 `allint4_kit` 的**统一列式 Radix-16 比特平面存储契约**，以及将全栈纯整数能力移植到任意 CPU、GPU、NPU、分布式通信网或自研 ASIC/FPGA 芯片所需的 **7 个核心原语**。

> **目录定位：** 全部 Python 模块位于 [allint4/](../allint4/)；全部可综合 Verilog-2001 硬件 RTL 与融合 CUDA/Triton/C++ 算子位于 [hardware/](../hardware/)。

---

## 一、统一列式比特平面存储契约（全领域零冗余底座）

无论是大模型权重、KV Cache、Checkpoint、向量数据库索引、3D 高斯场景还是超算张量，全栈统一采用同一套物理布局：

| 层级 / 组件 | 物理格式 | 核心特性 |
| :--- | :--- | :--- |
| **比特平面切片（`Plane 0, 1, 2, ...`）** | **列式（Slice-Major）** 连续 `4-bit` 半字节打包 `uint8` 内存块（每字节 2 个半字节：`lo = q_even + 8`, `hi = q_odd + 8`；Plane 0 有符号 `[-7,+7]`，精修平面无符号 `[0,15]`） | 丢弃/回收 `Plane k` 仅为 **`O(1)` 零拷贝元数据/VMM 解除映射**——零重编码、零数据搬运 |
| **分组缩放因子（`G = 128`）** | 推理/存储采用 `1 字节` `uint8` **`E5M3-Ceil`**；纯整数训练与优化器状态采用 `1 字节` `int8` **`E8M0`**（纯 2 的幂次移位指数，0 浮点尾数） | 彻底根除 `FP16` 缩放因子在 `1e-8..1e-30` 小梯度上的次正规下溢（精度跃升 **`4,185×`**） |
| **紧凑 SoA 目录** | `4 KiB` 对齐（磁盘 `O_DIRECT`）或 `2 MiB` 对齐（CUDA VMM）结构体数组（`exp[]`、`tier[]`、`ptr_p0..2[]`） | 片上 SRAM 目录开销 **`1.66%`**（`17/1024`，计入页表 **`1.71%`**，`BitPlane-DMA`），文件元数据 **`<0.0013%`**（`BitPlane-FS`） |
| **多格式输入适配器** | [allint4/inference/source_adapters.py](../allint4/inference/source_adapters.py) 统一读取 **BF16 / FP16 / FP32 / FP8 E4M3 / NVFP4 / MXFP4** | 输出单一标准物理格式 + 自描述 `allint4_manifest.json` |

---

## 二、7 大硬件与系统移植原语

### 原语 1：`int4_gemm_g128` —— Group-128 原生 `INT4` 矩阵乘（推理与训练）
- **数学定义**：`Y[M, N] = sum_{g=0}^{K/128-1} (sx[m, g] * sw[n, g]) * dot_int4(X[m, g], W[n, g])`，单组累加峰值 `128 × 7 × 7 = 6,272`，绝对零 `int16` 溢出。
- **已内置参考实现**：
  - NVIDIA CUDA：[cuda_dp4a_g128_gemm.cu](../hardware/kernels/cuda_dp4a_g128_gemm.cu) + 融合 Triton [fused_triton_w4a16_w8a16.py](../hardware/kernels/fused_triton_w4a16_w8a16.py)
  - 某国产 AI 芯片：[dom_accel_triton_ops.py](../hardware/kernels/dom_accel_triton_ops.py)（原生 native `int4` Tensor Core GEMM + **`2M` 批切片单次读权技巧**：把 `[A_hi; A_lo]` 拼成 `[2M, K]` 只调一次 GEMM、权重只读一次 HBM，8B 达 `1.81×`、70B 达 `2.09×`）
  - x86_64（`AVX-512 VNNI`/`AVX2`）与 Apple Silicon（`NEON SDOT`）：[cpu_simd_g128_gemm.cpp](../hardware/kernels/cpu_simd_g128_gemm.cpp)

### 原语 2：`fused_fwht128_quant_u4` —— 无乘法器 `H_128` 离群坍缩与打包
- **数学定义**：单遍寄存器/SRAM 内完成 7 级 `±1` 蝶形加减（**0 次乘法**）→ 分组 `amax` → `E5M3-Ceil` / `E8M0` 缩放 → 直接写回打包半字节。在真实 125B 模型上把 48 层尺度离散度压低 **`125.5×`**。
- **已内置参考实现**：[cuda_fused_fwht128_quant.cu](../hardware/kernels/cuda_fused_fwht128_quant.cu)（比未融合 PyTorch 快 `103–112×`）、[bitplane_3dgs.py](../allint4/systems/bitplane_3dgs.py)（峰值门控 `Crest-Gated RHT-128`）以及硬件 RTL [ucmc_h128_butterfly.v](../hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v)（ASAP7 7nm `2.254 GHz`）。
- **移植要点**：务必采用底层寄存器洗牌指令（CUDA `__shfl_xor_sync`、ROCm `__shfl_xor`、昇腾 `VADD/VSUB`、某国产芯片 64-Cluster SIMD），切勿写标量 1D 循环。

### 原语 3：`blk32_int4_sdpa` 与进位无损渐进 KV Cache
- **数学定义**：非对称 `4-bit` `Blk32` 通道级 `K`（自动识别 `k_proj.bias` 保护前 `rope_dims ∈ {16, 64}` 为 2 切片 8-bit）+ 4-bit `V` + 逐比特无损进位降级（`458,760` 路径 `0` 误差）。
- **已内置参考实现**：[cuda_dp4a_blk32_attn.cu](../hardware/kernels/cuda_dp4a_blk32_attn.cu)、[backend_ops.py](../allint4/inference/backend_ops.py)、[kv_carry_evict.py](../allint4/systems/kv_carry_evict.py)。

### 原语 4：零魔数 $`\tau^*(K)`$ 动态多切片训练与零浮点 `E8M0` 优化器
- **数学定义**：闭式噪声地板阈值 $`\tau^*(K) = \frac{\sqrt{2\ln K}}{127\sqrt{3}}`$ 自动决定每层切片数（零人工超参）+ **0 比特浮点状态** `OrthFisherE8M0SRAdamW`（状态压缩 **`3.94×`**、单卡省 `12.02 GB`）+ 保范数 2 步 Newton-Schulz。
- **已内置参考实现**：[zero_magic_slicing.py](../allint4/core/zero_magic_slicing.py)、[orthfisher_e8m0_adamw.py](../allint4/core/orthfisher_e8m0_adamw.py)、[ucmc_omega_v2.py](../allint4/core/ucmc_omega_v2.py)。
- **诚实移植提示**：移植训练框架时，请先核查底层厂商 BLAS 是否导出原生 `TN`（`dW = dY^T @ X`）分组 `INT8/INT4` 算子；若未导出，可按实测边界将约 `11.5%` MoE 反向 `dW` 保留在 BF16。

### 原语 5：`Q32 int64` 逐比特确定性超级累加器与 `NCCL_SUM(int64)`
- **数学定义**：双射 Radix-16 半字节收缩直接累加进严格满足结合律的 `int64`（`Q32`）并附带溢出哨兵（`__clzll` / 7-bit 移位 `ood_flag`），分布式通信采用整数 `NCCL_SUM(ncclInt64)`，实现跨 Batch / TP / DP 四维 **`0.00e+00` 漂移**与**纯 CPU 监管复算 `GPU == CPU` 逐比特一致**。
- **已内置参考实现**：[q32_deterministic.py](../allint4/core/q32_deterministic.py)、[cuda_bitplane_q32.cu](../allint4/systems/cuda_bitplane_q32.cu)、[q32_runtime.py](../allint4/systems/q32_runtime.py)。

### 原语 6：精确 `INT8/INT4 → INT32 → INT64` 移位累加超 FP64 / FP128 矩阵乘
- **数学定义**：将 FP64/FP128 操作数拆分为多切片整数，走芯片原生 `torch._int_mm`（`int8×int8→int32`，某国产芯片 `raw_int_mm_peak = 436.94 TOPS @ N=4096` / `525.54 @ 8192`）或 `INT4` Tensor Core，再在 `int64` 空间逐比特无损移位求和（`N=512` 实测 `0/262,144` FP64 与 `0/524,288` FP128 误差；`N=8192` `1.753` Staged / `0.025` E2E TFLOPS）。
- **已内置参考实现**：[super_fp64_ir.py](../allint4/hpc/super_fp64_ir.py)、[allint4_hpc.py](../allint4/hpc/allint4_hpc.py)。

### 原语 7：系统存储（`O_DIRECT` + CUDA VMM）、SIMD 检索与可综合芯片 RTL
- **渐进存储与弹性显存**：[bitplane_store.py](../allint4/systems/bitplane_store.py)（`4 KiB` 对齐 8 线程 `O_DIRECT` + `2 MiB` CUDA Driver VMM `cuMemUnmap`/`cuMemRelease`，`0.78–16.38 ms` 零拷贝回收 HBM）。
- **CPU SIMD 向量检索**：[bitplane_ann_core.cpp](../allint4/systems/bitplane_ann_core.cpp)（`-O3 -march=native` 自动启用 AVX-512 / AVX2 / ARM64 NEON）。
- **18 个可综合 Verilog-2001 硬件 RTL 模块（三大芯片子系统）**：
  - [hardware/rtl_int4_datapath/](../hardware/rtl_int4_datapath/)（4 模块：可组合 `INT4` PE 与 `Q32` 仲裁器）
  - [hardware/rtl_bitplane_dma/](../hardware/rtl_bitplane_dma/)（8 模块：槽式 `BitPlane-DMA` HBM3e 控制器，ASAP7 `584.7 MHz`）
  - [hardware/rtl_ucmc_npu/](../hardware/rtl_ucmc_npu/)（6 模块：**零浮点/零 SFU 原生 `UCMC-Ω` AI 芯片核心** + 同规格 BF16+SFU 对照核心；ASAP7 7nm `dual_pdk_synthesis.json` 峰值 `7.859×` TOPS/mm²、`4.938×` TOPS/W、`364.3 MHz` [`1.685×`]，`309M` 训练端到端等面积吞吐 `2.207×` / 5 档负载 `1.221×–3.132×`）。
  - 可直接使用开源 **Yosys 0.72 + ABC + OpenSTA** 面向 ASAP7 7nm / SkyWater Sky130 130nm 完成标准单元综合。

---

## 三、全平台硬件适配速查表

| 目标硬件平台 | 核心矩阵乘（原语 1/6） | `H_128` 变换（原语 2） | `Q32` / VMM / 通信（原语 5/7） | 当前支持状态 |
| :--- | :--- | :--- | :--- | :---: |
| **NVIDIA CUDA（Hopper / Ampere）** | `__dp4a` / `mma.sync` / Triton `W4A16+W8A16` / `torch._int_mm` | `cuda_fused_fwht128_quant.cu`（Warp 洗牌） | `cuda_bitplane_q32.cu` + CUDA VMM + `NCCL_SUM(int64)` | **已内置（自动 JIT）** |
| **某国产 AI 芯片** | native `int4` TC GEMM + `2M` 批切片 + `torch._int_mm` | 加速器 64-Cluster SIMD 蝶形 | `dom_per_token_quant_int8` + RDMA | **已内置并真机验证** |
| **x86_64 CPU（`AVX-512` / `AVX2`）** | `vpdpbusd`（`cpu_simd_g128_gemm.cpp` + `bitplane_ann_core.cpp`） | L1 SIMD 7 级蝶形 | 精确 `int64` CPU 审计复算 | **已内置（单文件 C++17）** |
| **Apple Silicon（`arm64` NEON）** | `vdotq_s32`（`clang++ -O3 -mcpu=native`） | NEON 128-lane 蝶形 | 精确 `int64` CPU 审计复算 | **已内置（零 OpenMP）** |
| **AMD ROCm（`MI300X`）** | `__builtin_amdgcn_sdot8` / `mfma_i32_16x16x32_i8` | Wave64 `__shfl_xor` 蝶形 | HIP VMM + RCCL `int64` | 约 150 行 HIP 适配 |
| **华为昇腾（`910B/C`）** | Ascend C `MMAD` INT4/INT8 Cube + `Fixpipe` | Vector 核 `VADD/VSUB` 128-lane UB | HCCL `int64` + UB `Q32` | 约 200 行 Ascend C 适配 |
| **自研 ASIC / FPGA（零浮点芯片）** | `rtl_ucmc_npu/ucmc_int4_systolic_pe.v`（`dot4` 等位宽） | `ucmc_h128_butterfly.v`（0 乘法器、`2.25 GHz`） | `rtl_bitplane_dma/`（`584.7 MHz`、`1.66%`/`1.71%` SRAM） | **已内置 18 个 Verilog 模块** |
