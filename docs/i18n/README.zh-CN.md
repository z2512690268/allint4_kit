<div align="center">

# AllINT4 Kit

**全栈纯 `INT4` 大模型推理、训练、确定性执行、硬件 RTL 与超 FP64 科学计算开源工具包**

**简体中文** | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Online-brightgreen)](https://z2512690268.github.io/allint4-live-demo/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](../../requirements.txt)
[![Monograph PDF](https://img.shields.io/badge/Monograph-Latest_v3.0_PDF-red)](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf)

</div>

> **🌐 在线交互演示：** https://z2512690268.github.io/allint4-live-demo/  
> **🧭 10 大计算机领域专家直达索引（每领域独立说明）：** [全领域总索引](../domains/README.md)（[大模型/训练](../domains/01_llm_inference_and_training.md) · [超算 HPC](../domains/02_hpc_super_fp64.md) · [向量数据库](../domains/03_vector_databases.md) · [OS/存储/审计](../domains/04_os_storage_and_determinism.md) · [网络/集合通信](../domains/05_networking_and_collectives.md) · [芯片/RTL](../domains/06_hardware_rtl_and_asic.md) · [3D 图形学](../domains/07_3d_graphics_3dgs.md) · [虚拟现实 VR](../domains/08_virtual_reality_xr.md) · [密码学/ZKML](../domains/09_cryptography_zkml_fhe.md) · [编程语言/类型系统](../domains/10_programming_languages_verification.md)）  
> **🧠 核心机制精讲（七国语言 · 从每一个定义出发）：** [列式 Radix-16 比特平面 + 零魔数 τ*(K) + 精确 `int64` 累加](../mechanism/README.md)（[EN](../mechanism/README.en.md) · [JA](../mechanism/README.ja.md) · [KO](../mechanism/README.ko.md) · [ES](../mechanism/README.es.md) · [FR](../mechanism/README.fr.md) · [DE](../mechanism/README.de.md)）  
> **📄 完整理论与实证专著（最新版 v3.0 · 49 页，同步 arXiv:2612.34098v3）：** [docs/paper/AllINT4_Grand_Unified_Monograph_v3.pdf](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf)  
> **📊 实测与移植：** [全栈 13 领域实测结果与诚实边界](../RESULTS.zh-CN.md) · [全平台硬件算子与芯片移植指南](../PORTING_GUIDE.zh-CN.md)

---

## ⚡ 30 秒一键复现（任意笔记本零 GPU 即可跑通全部测试！）

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit

./reproduce.sh list           # 查看全部一键复现目标
./reproduce.sh all-cpu-tests  # 零依赖 CPU 一键跑通全部 68 项单元测试（<10 秒，无需 GPU！）
./reproduce.sh v22-tests      # 运行动态多切片纯 INT4 + 零浮点 E8M0 优化器 + UCMC-Ω v2 测试（需 PyTorch）
./reproduce.sh cpu-sim        # 零依赖 CPU 纯 INT4 芯片时空模拟器
./reproduce.sh web-demo       # 本地启动 100% 离线交互演示网页
```

---

## 📁 工业级 6 目录标准结构（根目录零散文件清零！）

```text
allint4_kit/
├── allint4/                       # 统一 Python 开源库（严格按领域分包）
│   ├── core/                      # 核心纯整数算法与原生架构
│   │   ├── zero_magic_slicing.py      # 零魔数闭式阈值 τ*(K) 动态多切片纯 INT4 + H_128 + FP64 0 比特误差相变矩阵乘
│   │   ├── orthfisher_e8m0_adamw.py   # 0 比特浮点状态 E8M0 优化器（3.94× 压缩）+ 2 步 Newton-Schulz 正交更新
│   │   ├── ucmc_omega_v2.py           # 严格因果（0.000000000000 零泄露）原生纯整数架构（零 RMSNorm / RoPE / SwiGLU）
│   │   └── q32_deterministic.py       # Radix-16 Q32 int64 逐比特确定性收缩与零漂移重放引擎
│   ├── inference/                 # 全栈纯 INT4 大模型转换、推理与验证命令行入口（CPU / CUDA / 某国产芯片）
│   ├── ucmc/                      # 双模无训练编解码器、O(1) 冷归档引擎与 3 柱零魔数运行时启动器
│   ├── systems/                   # 系统、向量数据库、3D 图形、网络传输与内存控制器模块
│   │   ├── kv_carry_evict.py          # 逐比特无损进位降级 KV Cache + 零 log2 认证剪枝 + O(1) 零拷贝释放
│   │   ├── bitplane_store.py          # 4KiB 对齐 O_DIRECT 渐进存储 + CUDA VMM 弹性显存回收 + 审计回执
│   │   ├── q32_runtime.py             # 渐进 1/2/3 平面 CUDA __dp4a + 零漂移 Q32 int64 NCCL 监管审计运行时
│   │   ├── bitplane_ann.py            # 零误杀精确/近似向量检索（含 AVX2/AVX-512/NEON C++ 内核 bitplane_ann_core.cpp）
│   │   ├── bitplane_3dgs.py           # 8× 渐进式 Radix-16 3D 高斯泼溅（3DGS）+ O(1) 零拷贝视点 LoD
│   │   ├── bitplane_vr.py             # 眼动注视点双目解包 p99=7.15ms + 120Hz 调度仿真 VR + Wi-Fi 抗丢包 + Q32 零漂移物理引擎
│   │   ├── zerofloat_zkml.py          # BN254 R1CS/Plonkish 零知识证明 + FHE 电路编译器（0 比特逼近误差，归档 R1CS 少 6.00×）
│   │   ├── precision_type_checker.py  # 依赖精度类型系统 BitPlane-Type 与静态零溢出/最小切片合成器（10.5 万次对抗 0 违规）
│   │   ├── bitplane_pet_comm.py       # GF(256) 比特平面 PET 封包 + 地板钳位因果超时 + DualQ 仿真
│   │   ├── bitplane_comm.py           # 零反量化 INT8 集合通信 + 拥塞感知渐进 Checkpoint 流（线性层线速流量降 3.88×）
│   │   └── bitplane_dma_sim.py        # 周期精确 HBM3e + BitPlane-DMA 硬件内存控制器仿真器（Qwen2.5 3.347× / 10 档 1.341×–4.067×）
│   ├── hpc/                       # 后 IEEE-754 超 FP64 / FP128 科学计算库
│   │   ├── super_fp64_ir.py           # 106-bit int64 超级累加器 + Ruiz 平衡 + 自适应 INT4-IR 求解器（残差 2.3e-17）
│   │   └── allint4_hpc.py             # 完整 FP64/FP128 线性求解、2D 泊松/热传导 PDE、特征值与确定性多体仿真库
│   └── experimental/              # 实验性零词表 Radix-16 多模态统一编解码原型
├── hardware/                      # 可综合 Verilog-2001 硬件 RTL 与融合 GPU/CPU 高性能算子
│   ├── rtl_int4_datapath/         # 可组合 INT4 PE + 流水 Q32 仲裁器（4 个 Verilog 模块 + Python Fraction 测试台）
│   ├── rtl_bitplane_dma/          # 硬件槽式 BitPlane-DMA 内存控制器（8 个 Verilog 模块，ASAP7 7nm / Sky130）
│   ├── rtl_ucmc_npu/              # 原生零浮点 UCMC-Ω v2 AI 芯片 RTL（6 个 Verilog 模块，0 FPU / 0 SFU，ASAP7 7nm 组合单元少 1.346× / Sky130 少 1.719×）
│   └── kernels/                   # CUDA / Triton / C++ 融合 W4A16、W8A16 与 Q32 int64 算子
├── benchmarks/                    # 全栈纯 INT4 训练、超算 HPC、零魔数 KKT 与惊奇度实验脚本
├── demo/                          # 本地 100% 离线交互演示与实机轨迹
├── docs/                          # 7 国语言 README、实测数据、移植指南与 42 页专著 PDF
└── tests/                         # 全套自动化单元测试
```

---

## 🧩 全模块功能与一行测试命令

| 领域 | 模块 | 文件路径 | 核心用途 | 一行自检命令 |
| :--- | :--- | :--- | :--- | :--- |
| **核心** | **零魔数动态多切片纯 INT4** | [allint4/core/zero_magic_slicing.py](../../allint4/core/zero_magic_slicing.py) | $`\tau^*(K)=\frac{\sqrt{2\ln K}}{127\sqrt{3}}`$ 、 $`H_{128}`$ 离群坍缩、列式切片平面存储与 `int64` 字面 `0` 比特误差相变矩阵乘。 | `python3 allint4/core/zero_magic_slicing.py` |
| **核心** | **零浮点 `OrthFisherE8M0SRAdamW`** | [allint4/core/orthfisher_e8m0_adamw.py](../../allint4/core/orthfisher_e8m0_adamw.py) | 持久态 **0 比特浮点** 优化器（`E8M0` 移位指数，`3.94×` 压缩、根除小梯度下溢）+ 保范数 2 步 Newton-Schulz。 | `python3 allint4/core/orthfisher_e8m0_adamw.py` |
| **核心** | **原生纯整数 `UCMC-Ω v2`** | [allint4/core/ucmc_omega_v2.py](../../allint4/core/ucmc_omega_v2.py) | 零 RMSNorm / RoPE / SwiGLU 的严格因果语言模型（阻尼共形混合 + 精确谱增益 + 双线性门控 + 动态纯 INT4）。 | `python3 allint4/core/ucmc_omega_v2.py` |
| **核心** | **Radix-16 `Q32` 确定性引擎** | [allint4/core/q32_deterministic.py](../../allint4/core/q32_deterministic.py) | 双射补码 Radix-16 `int64` 算子，保证跨 batch 与缓存重放严格 **`0` 比特漂移**。 | `python3 allint4/core/q32_deterministic.py` |
| **系统** | **渐进进位降级 KV Cache** | [allint4/systems/kv_carry_evict.py](../../allint4/systems/kv_carry_evict.py) | `458,760` 路径 `0` 误差多切片进位降级、零 `log2` 向外取整认证剪枝与 $O(1)$ 零拷贝释放。 | `python3 allint4/systems/kv_carry_evict.py` |
| **操作系统/存储** | **渐进存储与弹性显存 `BitPlane-Store`** | [bitplane_store.py](../../allint4/systems/bitplane_store.py) & [q32_runtime.py](../../allint4/systems/q32_runtime.py) | 8 线程 `O_DIRECT` 冷启快 **`5.91×–7.36×`**，CUDA VMM 零拷贝回收 **`49.6%–66.3%`** HBM（`0.78–16.38 ms`），4 维 `0`-bit 漂移 + GPU==CPU 监管审计回放。 | `python3 tests/test_bitplane_and_q32.py` |
| **数据库** | **比特平面向量检索 `BitPlane-ANN`** | [allint4/systems/bitplane_ann.py](../../allint4/systems/bitplane_ann.py) | 列式比特平面向量索引 + C++ SIMD 内核（`3,000 万`次精确检测 `0` 误杀，GIST-1M 对比 `FP32_Flat_CPP` 实测 R1 8T 快 `7.35×` / R3 8T `5.355×` / R3 1T `3.449×`，`O(1)` 零拷贝降级）。 | `python3 tests/test_bitplane_ann.py` |
| **图形学** | **渐进式 3DGS `BitPlane-3DGS`** | [allint4/systems/bitplane_3dgs.py](../../allint4/systems/bitplane_3dgs.py) | Morton 分块 `RHT-128` + Radix-16 二维渐进 3D 高斯泼溅（H20 210 万图元总显存 `66.29 MB` = `7.47×` / CUDA alloc `65.73 MB` = `7.53×`、`0`-ULP 无损 FP16、`O(1)` 零拷贝 LoD）。 | `python3 tests/test_bitplane_3dgs.py` |
| **虚拟现实** | **注视点 120 Hz VR `BitPlane-VR`** | [allint4/systems/bitplane_vr.py](../../allint4/systems/bitplane_vr.py) | 眼动双目注视点切片（H20 210 万图元解包 `p99=7.15 ms`、显存降 `6.48×–6.53×`；未融合 E2E `141.04 ms`）、`120 Hz` 5× 突发调度仿真 `0/500` 丢帧（降低错过帧截止时间引起的眩晕风险）、`GF(256)` 30% 丢包黑屏仅 `1.25%`（比近等冗余 EEP `23.25%` 点估计低 `18.6×`；35% 为 `3.5%`）、`Q32` 万帧零漂移多人物理。 | `python3 -m unittest tests/test_bitplane_vr.py -v` |
| **安全/ZKML** | **零浮点 ZKML/FHE 编译器** | [allint4/systems/zerofloat_zkml.py](../../allint4/systems/zerofloat_zkml.py) | 真实 BN254 R1CS & Plonkish 电路编译器（`0` 比特逼近误差、归档 R1CS 少 `6.00×` [`19,236 vs 115,348`] / 早期 `6.35×`、查表小 `52.2×` / 早期 `37.3×`、FHE 深度降 `9.33×`）。 | `python3 -m unittest tests/test_zerofloat_zkml.py -v` |
| **编程语言** | **精度即类型 `BitPlane-Type`** | [allint4/systems/precision_type_checker.py](../../allint4/systems/precision_type_checker.py) | 依赖比特平面类型检查与最小切片合成器（`105,000` 次对抗校验 `0` 违规、拦 `5,788` 次溢出、`100%` [`200/200`] 小图全局最优、降算力 `1.8×–5.3×`）。 | `python3 -m unittest tests/test_precision_type_checker.py -v` |
| **网络** | **比特平面 PET 与双队列** | [allint4/systems/bitplane_pet_comm.py](../../allint4/systems/bitplane_pet_comm.py) | `GF(256)` 柯西 MDS（35% 丢包 `0` 比特误差）、地板钳位因果超时与 DualQ 仿真。 | `python3 allint4/systems/bitplane_pet_comm.py` |
| **网络** | **零反量化集合通信 `BitPlane-Comm`** | [allint4/systems/bitplane_comm.py](../../allint4/systems/bitplane_comm.py) | 零反量化 `INT8` 集合通信、无溢出 `E8M0` `ReduceScatter` 与渐进 Checkpoint 流（线性层线速降 `3.879×` / 全模型 `3.034×`，`0.923×` 无损总流量；实测含重建 E2E TTFT 为 `0.943×` netregime / `0.266×` NVLink）。 | `python3 allint4/systems/bitplane_comm.py` |
| **硬件** | **槽式 `BitPlane-DMA` + RTL** | [hardware/rtl_bitplane_dma/](../../hardware/rtl_bitplane_dma/) | 8 个可综合 Verilog 模块（ASAP7 7nm `584.7 MHz`、SRAM 目录 `1.66%` [`17/1024`，计入页表 `1.71%`]）+ HBM3e 周期精确仿真器（`Qwen2.5_eps0.22` `3.347×` 提速、`96.02%` 行命中、`8` 次 BG 停顿；10 档 `1.341×–4.067×`）。 | `python3 -m unittest tests/test_bitplane_dma.py -v` |
| **硬件** | **可组合 `INT4` PE & `Q32` RTL** | [hardware/rtl_int4_datapath/](../../hardware/rtl_int4_datapath/) | 4 个可综合 Verilog 模块（7-bit 移位 `ood_flag`）+ Python `Fraction` 精确对照测试台。 | `python3 hardware/rtl_int4_datapath/testbench_fraction_diff.py` |
| **硬件** | **原生零浮点 `UCMC-Ω` 芯片 RTL** | [hardware/rtl_ucmc_npu/](../../hardware/rtl_ucmc_npu/) | 6 个可综合 Verilog 模块（**`0` FPU / `0` SFU**，无乘法器 `H_128` `2.254 GHz`， $`\tau^*(K)`$ 控制器 `14.01 µm²` / `3.1145 GHz`，相对同规格 BF16+SFU 核心 ASAP7 总标准单元少 `1.275×` / 组合单元少 `1.346×` [Sky130 组合单元少 `1.719×`]，`8/8` 门级网表 `0` 误差）。 | `python3 -m unittest tests/test_ucmc_silicon.py -v` |
| **超算** | **超 FP64/FP128 科学计算库** | [allint4/hpc/allint4_hpc.py](../../allint4/hpc/allint4_hpc.py) | 纯整数芯片跑逐比特精确 FP64/FP128：精确矩阵乘、病态 `INT4-IR`（`2.3e-17`）、 $`10^8`$ 对比度 2D PDE 与确定性多体仿真。 | `python3 allint4/hpc/allint4_hpc.py` |
