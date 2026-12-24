# 【INT4 统一计算系列 · 第 18 篇】硬件芯片 RTL、内存控制器与依赖精度类型系统（`rtl_ucmc_npu` + `BitPlane-DMA` + `BitPlane-Type`）

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · **第18篇(本篇)** · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 17 篇 · 操作系统、渐进存储、弹性显存与金融级确定性审计（...](17_os_storage_vmm_and_deterministic_audit.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 19 篇 · 世界模型（World Models）与 JEPA...](19_world_models_and_jepa.md)
<!-- SERIES_NAV_END -->

---

前面 17 篇我们在现有 GPU / 国产 AI 芯片上证明了列式 `INT4` 比特平面的软件威力。但如果你手握一张空白晶圆，可以**从底层硬件电路（Verilog RTL）和编译器类型系统（PL）重新设计下一代计算平台**，世界会变成什么样？

我们在开源仓里直接写出了**可综合 Verilog-2001 硬件 RTL（18 个模块）** 和**静态形式化精度类型检查器**，用物理感知综合与十万次对抗验证给出了精确答案！

---

## 一、硬件侧 #1：原生零浮点 `UCMC-Ω` NPU 芯片（`0` FPU / `0` SFU）

传统 AI 芯片硅片上，最吃面积、最耗电、最拖垮主频的往往不是乘加阵列本身，而是给 `RMSNorm / Softmax / SwiGLU / FP32` 服务的庞大 **FPU（浮点单元）和 SFU（超越函数单元）**——光 SFU 就吃掉 **28.7% – 33.7%** 的核心面积！

在 `hardware/rtl_ucmc_npu/` 中，我们用 6 个等位宽 `dot4` Verilog 模块实现了彻底删掉 FPU 与 SFU 的原生零浮点 NPU，并用 **Yosys 0.72 + ABC** 在 **ASAP7 7nm** 与 **Sky130 130nm** 双工艺下完成了物理感知标准单元综合（`8/8` 门级网表仿真 **`0` 误差**）：

| 芯片综合指标（ASAP7 7nm，Yosys + ABC，`dual_pdk_synthesis.json`） | 原生零浮点 `UCMC-Ω` NPU | 对比传统 BF16+SFU 训练核基线 |
|---|---|---|
| **FPU / SFU 面积** | **`0` FPU / `0` SFU** | 彻底砍掉 `28.73%`（Sky130 为 `33.73%`）传统 SFU 面积 |
| **核心面积 & 门数** | 核心面积 **`-14.24%`**（`4,716 vs 5,499 µm²`；单 MAC 面积小 **`4.664×`**，优化器单元小 **`3.853×`** [`4.296×` vs pipe4]） | 同样晶圆塞下更多算力 |
| **关键路径主频** | **`364.3 MHz`** vs `216.2 MHz` | 主频提升 **`1.685×`**！ |
| **峰值面积效率 / 能效（4×4）** | **`7.859×` TOPS/mm²**（`9.89 vs 1.26`）· **`4.938×` TOPS/W**（`22.09 vs 4.47`） | Sky130 达 **`9.172×` TOPS/mm²** / **`6.067×` TOPS/W**（面积 `-20.03%`，主频 `1.834×`） |
| **64×64 端到端 PPA（计入 `4.16–4.24` 波多切片 + HBM3 能耗）** | `309M` 训练等面积吞吐 **`2.207×`**（5 档负载 `309M/1.03B/7B/70B` 覆盖 **`1.221× – 3.132×`**） | `309M` 总能耗降 **`1.212×`**（5 档负载覆盖 **`1.164× – 2.899×`**） |

---

## 二、硬件侧 #2：硬件槽式内存控制器 `BitPlane-DMA`（ASAP7 `584.7 MHz`、HBM3e 周期精确仿真 `3.347×`）

如果显存控制器原生理解列式 `INT4` 比特平面，HBM3e 带宽能榨干到什么程度？  
在 `hardware/rtl_bitplane_dma/`（8 个可综合 Verilog 模块 + 周期精确 HBM3e 仿真器）中，我们把 `P0 / P1 / P2` 硬件级映射到低冲突 Bank 槽位：
* **ASAP7 7nm 集成顶层综合主频 `584.7 MHz`**（动态切换与耦合执行均采用此主频），额外片上目录 SRAM 开销 **`1.66%`（`17 KiB / 1024 KiB`，计入 `0.5 KiB` 块页表后为 `1.71%`，见 `bitplane_dma_experiments.json`）**；
* **HBM3e 周期精确仿真（非硬件流片实测）**：在 10 档 `precision_mix_sweep` 扫描中，相对 Opt-BG BF16 加速范围为 **`1.341× – 4.067×`**（其中 7/10 档存在少量非零 `bp_bg_stalls`）——代表负载 `Qwen2.5_eps0.22` 达到 **`3.347×`** 提速、**`96.02%`** 行缓冲区命中率与 **`8`** 次 Bank-group 停顿（`Heavy_6.22b` 为 **`11`** 次，较软件平面主序 DMA 的数万次停顿大幅削减）！

---

## 三、编译器与编程语言侧：静态依赖精度类型系统（`BitPlane-Type`）

有了按需变深的 `INT4` 比特平面硬件，程序员怎么敢放心写代码、不怕写错位宽导致累加器溢出或精度不足？

在 `allint4/systems/precision_type_checker.py` 中，我们把**比特平面深度与误差上界写进了静态类型系统**（内置精确有理数 `Fraction` 与零 `log2` 双预言机）：
* **编译期静态证明零溢出**：在 **`105,000` 次对抗校验中实现 `0` 违规**，精准抓出 **`5,788` 次朴素累加器静默溢出**与 **`524 / 524` 次朴素 `log2` 估算伪证明**；
* **自动最小切片合成**：编译器自动为计算图里的每一层算出“满足总误差容差 $`\varepsilon`$ 的最小 INT4 切片数”——Llama / Qwen 块自动降算力 **`1.8× – 2.76×`**（HPC-IR 降 **`3.43× – 5.33×`**），小图合成与全局分支定界最优解精确一致率达 **`100%`（`200 / 200`）**！

---

## 四、诚实边界与 30 秒本地验真

* **诚实边界**：
  1. 上述全部芯片面积、主频与功耗均为 **Yosys 0.72 + ABC 物理感知标准单元综合报告**（ASAP7 7nm / Sky130），尚未进入后端物理布局布线（P&R）与真实晶圆流片；
  2. `BitPlane-Type` 在极端苛刻的静态最坏误差容差下（如 Llama-8B 要求最坏界 `eps = 2e-4`）会诚实返回 `UNSAT` 拒绝放行，且当前前端直接分析 Python/IR 图，完整 LLVM/MLIR Pass 接入留作后续工作。
* **30 秒零依赖本地一键复现**：
```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 tests/test_bitplane_dma.py
python3 tests/test_precision_type_checker.py
```

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 17 篇 · 操作系统、渐进存储、弹性显存与金融级确定性审计（...](17_os_storage_vmm_and_deterministic_audit.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 19 篇 · 世界模型（World Models）与 JEPA...](19_world_models_and_jepa.md)
<!-- SERIES_FOOTER_END -->
