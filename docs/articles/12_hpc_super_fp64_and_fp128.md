# 【INT4 统一计算系列 · 第 12 篇】超算与科学计算：无原生 FP64 的 AI 芯片，如何用 INT4 跑出真 FP64（Staged `2.95×`）甚至 FP128？

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · **第12篇(本篇)** · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 11 篇 · 列式 INT4 比特平面如何重塑网络传输？全面硬...](11_bitplane_networking_vs_tcp_udp.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 13 篇 · 向量数据库（`BitPlane-ANN`）：3,...](13_vector_database_bitplane_ann.md)
<!-- SERIES_NAV_END -->

---

过去十年，超算（HPC）和 AI 芯片越来越走向彻底分裂：
* 科学计算（流体力学、气象模拟、分子动力学、有限元 PDE、混沌多体）死守 **FP64（双精度浮点）**，甚至需要 **FP128（四倍精度）**；
* 但现代 AI 芯片（如 NVIDIA H20、消费级 GPU、国产 AI 加速卡）为了把面积全让给大模型，往往把原生 FP64 砍到只剩 **1/32 甚至直接砍成 0**，却堆了高达 **500+ TOPS 的整数 `INT4 / INT8` Tensor Core**！

这导致一个巨大的资源浪费：**全球几百万张 AI 卡，遇到科学计算瞬间变成“瘸腿废铁”？**

不！靠我们的**列式平衡 `INT4` 比特平面 + `ldexp` 精确行均衡 + 106-bit `int64` 超级累加器 + 自适应混合精度迭代精修（`Super-FP64-IR`）**，我们直接在**没有原生满血 FP64 的 AI 芯片上，用纯整数矩阵核反杀了原生 FP64**！

---

## 一、核心原理：用整数矩阵核“竖式拼出”真 FP64 与 FP128

1. **列式切片**：把每一个 FP64 双精度矩阵按列切成若干层平衡 Radix-16（`INT4`）或 `INT8` 切片，前置零舍入误差的 `ldexp` 左行均衡（压住 `10^6×` 病态行幅差）；
2. **整数 Tensor Core 狂飙 + 106-bit `int64` 精确累加**：全部交叉切片乘积送进芯片最快的整数矩阵核，结果移位累加进 **`int64` 精确整数累加器**（完全满足加法结合律，彻底消灭 IEEE-754 浮点并行归约漂移！）；
3. **自适应 `INT4-IR` 迭代精修**：求解大型线性方程组 $Ax = b$ 或泊松 PDE 时，粗糙迭代用少量切片高速逼近，残差计算用满深度精确整数累加器守住 `1e-17` 乃至 `1e-31`（FP128）级精度！

---

## 二、某国产芯片 + H20 双厂商真机实测铁证（严格拆表：Staged 核吞吐 vs 含编解码 E2E 吞吐）

在开源模块 `allint4/hpc/super_fp64_ir.py` 与 `allint4_hpc.py` 上，我们同时在**无原生 FP64 的国产 某国产芯片**（`raw_int_mm_peak = 436.94 TOPS @ N=4096` / `525.54 TOPS @ N=8192`）和 **NVIDIA H20** 上跑出了硬核真机结果（归档：`ppopp27_dom_accel_full_benchmarks.json`、`ppopp27_h20_full_benchmarks.json`）。**我们严格把“预切片后纯内核计算（Staged TFLOPS）”与“包含 Python/主机侧切片编码的端到端（E2E TFLOPS）”拆列，且不混拼不同矩阵规模与精度模式**：

| 测试项目与规模 | 硬件平台 | Staged 核吞吐 | **含编码 E2E 吞吐** | 精度与对照说明 |
|---|---|---:|---:|---|
| **真 FP64 矩阵乘（`N=8192, S=9`）** | 某国产 AI 芯片（无原生 FP64） | **`1.753 TFLOPS`** | **`0.025 TFLOPS`** | **仅在 Staged 口径下**达到 H20 原生 FP64（`0.594`）的 **`2.95×`**；该档 `block8x8_bit_mismatches = 5`（`frob_rel = 3.78e-17`） |
| **高精度 FP64（`N=8192, 7-bit, S=11`）** | 某国产 AI 芯片 | **`1.210 TFLOPS`** | **`0.018 TFLOPS`** | `N=8192` 8×8 抽检 `block8x8_bit_mismatches = 0 / 64`（Staged 为 H20 原生 `2.04×`）；而在 **`N=512, 7-bit`** 下，`S=11` 仍有 **`3 / 262,144`** 处错位，**全矩阵 `0 / 262,144` 逐比特精确 FP64 达成于 `S=12`** |
| **四倍精度 FP128（`N=4096, S=16`, `136` 切片）** | 某国产 AI 芯片 | **`0.415 TFLOPS`** | **`0.006 TFLOPS`** | `block8x8_rel_vs_dec80 = 1.65e-32`（`0` 错位）；与 CPU double-double 对照 **`0 / 524,288`** 错位（`2.11e-33`）测于 **`N=512`（`256` 切片）** |
| **同卡 FP64 对比（`N=8192, S=9`）** | NVIDIA H20 | **`0.848 TFLOPS`** | **`0.017 TFLOPS`** | **Staged 口径**为 H20 自身原生 FP64（`0.594`）的 **`1.43×`**，且数值误差低 **`72×`**（`3.78e-17 vs 2.72e-15`） |
| **稠密迭代精修求解（`N=4096` / `N=2048`）** | 真机实测 | **`N=4096`** FP64-IR 残差 **`6.56e-17`** | **`N=2048`** FP128-IR 残差 **`3.91e-31`** | 达到并突破 IEEE-754 机器精度极限 |
| **百万未知数 2D 泊松 PDE & 混沌多体** | **H20 vs 某国产芯片 跨厂商** | **两款不同厂商芯片输出 `SHA-256` 100% 逐比特一致！** | — | 传统浮点哪怕同卡不同线程都会漂移 |

> **最震撼的科学价值——跨芯片逐比特确定性**：在气候模拟与混沌多体（如三体/分子动力学）里，传统浮点只要换一张显卡、换个并行数，微小舍入误差几百步后就会引发“蝴蝶效应”彻底分叉；而我们的精确 `int64` 整数归约让 **NVIDIA H20 与某国产 AI 芯片 算出来的百万网格 PDE 与多体轨迹连 `SHA-256` 哈希都逐比特完全一致！**

---

## 三、诚实边界与 30 秒复现

* **诚实边界**：
  1. **Staged vs E2E 差距**：上述 `1.753 / 0.848 / 0.415 TFLOPS`（以及 `2.95×` 倍数）均属于 **Staged 核吞吐口径**（操作数已完成整数切片驻留设备）；当前参考脚本在 Python/主机侧完成切片编码，因此端到端 E2E 吞吐仅为 `0.025 / 0.017 / 0.006 TFLOPS`。将切片编码融合进设备端 CUDA/XPU 算子，是把 Staged 算力转化为完整 E2E 加速的必经工程步骤；
  2. **规模与硬件边界**：对于极小矩阵（`N < 256`），核函数启动开销会盖过计算红利；如果硬件本身是自带满血 1:2 原生 FP64 Tensor Core 的顶级超算专用卡（如专门为双精度打造的 HPC 卡）且矩阵完全均匀无衰减，原生 FP64 依然更快；此外，极端病态稠密方程（条件数 $`\kappa > 10^{14}`$ ）需增加切片深度（`S = 3..5`），吞吐随切片数线性折衷。
* **30 秒零 GPU 本地复现**（含 **11 项** HPC 单元测试；C++ 加速扩展需 C++17 编译器 `g++`/`clang++`，无编译器环境可设 `ALLINT4_DISABLE_CPP_EXT=1` 走纯 NumPy 模式）：
```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 -m unittest tests/test_allint4_hpc.py -v
# 无 C++17 编译器时走纯 NumPy 模式：
# ALLINT4_DISABLE_CPP_EXT=1 python3 -m unittest tests/test_allint4_hpc.py -v
```

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 11 篇 · 列式 INT4 比特平面如何重塑网络传输？全面硬...](11_bitplane_networking_vs_tcp_udp.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 13 篇 · 向量数据库（`BitPlane-ANN`）：3,...](13_vector_database_bitplane_ann.md)
<!-- SERIES_FOOTER_END -->
