# 【INT4 统一计算系列 · 第 14 篇】3D 图形学（`BitPlane-3DGS`）：210 万高斯图元压 `7.47×`，不到一半字节击败 VQ-3DGS，`253 µs` 零拷贝视点 LoD！

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · **第14篇(本篇)** · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 13 篇 · 向量数据库（`BitPlane-ANN`）：3,...](13_vector_database_bitplane_ann.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 15 篇 · 虚拟现实与空间计算（`BitPlane-VR`）...](15_virtual_reality_bitplane_vr.md)
<!-- SERIES_NAV_END -->

---

3D Gaussian Splatting（3DGS）这两年彻底统治了三维重建与实时渲染，但它有一个令图形学工程师头疼欲裂的硬伤：**一个高清场景动辄 200 万～500 万个高斯图元，光显存就吃掉 500 MB～1.5 GB（全是 FP32 球谐系数 SH、缩放、旋转四元数与位置）**！

过去为了压缩 3DGS，主流做法是跑 **K-means 矢量量化（如 `VQ-3DGS`）**：
* 缺点 1：**离线聚类编码极慢**（一个场景压半小时）；
* 缺点 2：**压缩后画质锁死**，拉近镜头想看清晰细节、拉远镜头想省显存（LoD 多细节层次），传统方案只能存好几套不同大小的模型反复切换加载！

我们把列式平衡 `INT4` 比特平面搬进 3DGS（`BitPlane-3DGS`），直接把**压缩率、画质、编码速度和实时 LoD 切换**四个指标一次性全部打穿！

---

## 一、两大核心机制：为什么它比标量 INT4 高 `+24 dB`、还比 VQ-3DGS 快 `47×`？

### 1. 峰值门控旋转（`Crest-Gated RHT-128`）—— 仅用 `1-bit/通道` 智能识别重尾球谐！
3DGS 的属性里藏着完全不同的数值脾气：
* **高阶球谐光照系数（SH-AC）** 具有极强重尾尖刺（直接做标量 INT4 画质会糊成马赛克）；
* **单位旋转四元数（Quaternion）** 本身已经被归一化在 `[-1, 1]` 之间，根本不需要多余旋转！

我们的 **`Crest-Gated RHT-128`** 每通道仅花 **1 个比特门控开关**：自动检测到重尾 SH-AC 时 **约 `100%`（`99.91%–100.00%`）激活**正交哈达玛摊平，而对本就有界的四元数仅 **`0.2%`** 触发——绝不做多余的无效变换，同时把高阶球谐画质直接拉爆 **`+20.3 ~ +24.0 dB`**！

### 2. 二维渐进式 Radix-16（几何平面 + 色彩/球谐平面分离）→ `O(1)` 零拷贝视点 LoD！
把 210 万个高斯图元的几何位置与球谐色彩全部竖切成列式 `INT4` 比特平面：
* **远景 / 弱网秒开（`Stage-0 Base+Geo8`）**：只读基础骨架平面，体积暴压 **`25.60×`**，画质已达 `31.25–34.33 dB`；
* **中近景高清（`Plane 0+Geo8`）**：画质直冲 **`40.74–41.57 dB`**（几乎肉眼无损），显存仍压 **`7.11×–7.47×`**；
* **镜头推拉无缝切换 LoD**：**无需重新加载模型、无需拷贝显存**，直接按视距 `O(1)` 决定多读还是少读 `P1/P2` 平面！

---

## 二、两套独立实测：4 场景画质基准（ARM/Darwin，`65,536–1,048,576` 图元）vs H20 GPU `210 万`图元吞吐显存

> **口径严格区分**：下面明确拆分**两套归档基准**——多场景画质/PSNR 表来自 `multiscene_benchmarks.json`（**ARM/Darwin CPU，四场景覆盖 `65,536–1,048,576` 图元**：`IndoorSpecular` 65,536、`OutdoorGarden` 131,072、`GlossySculpture` 65,536、`UrbanScale1M` 1,048,576；其中 `31.25 dB` 与 `40.74 dB` 来自百万图元 `UrbanScale1M`；`Plane 0+Geo8` 为 `33.17 B/图元` vs 标量 INT4 `31.67 B/图元`，属于近等字节而非完全同字节）；真实 GPU 显存与编解码吞吐来自 `h20_gpu_benchmarks.json`（**NVIDIA H20 GPU，最高 `210 万`图元**）。

| 所属基准与平台 | 测试指标 | `BitPlane-3DGS` 实测结果 | 对比主流基线 |
|---|---|---|---|
| **4 场景画质基准（ARM/Darwin，`65,536–1,048,576` 图元）** | **极速压缩档（`Stage-0 Base+Geo8`）** | **`25.60×` 压缩** · **`31.25 – 34.33 dB`**（`31.25 dB` 测于 105 万图元 `UrbanScale1M`） | **不到一半字节击败 K-means `VQ-3DGS`**，且编码速度快 **`17.3× – 47.4×`** |
| **4 场景画质基准（ARM/Darwin，`65,536–1,048,576` 图元）** | **高清档（`Plane 0+Geo8`）** | **`7.11×` 压缩（`33.17 B/图元`）** · **`40.74 – 41.57 dB`**（`40.74 dB` 测于 105 万图元 `UrbanScale1M`） | 领先近等字节标量 INT4（`31.67 B/图元`）高达 **`+20.3 ~ +24.0 dB`** |
| **H20 真机扩展基准（NVIDIA H20，`210 万`图元）** | **210 万图元显存占用** | 总显存 **`66.29 MB`**（CUDA allocated **`65.73 MB`**）vs 原版 FP32 `494.93 MB` | 总显存压缩 **`7.47×`**（`494.93 / 66.29`）；按 CUDA allocated 计 **`7.53×`**（`494.93 / 65.73`） |
| **H20 真机扩展基准（NVIDIA H20，`210 万`图元）** | **实时编解码吞吐** | 编码 **`130.4M` 图元/秒** / 解码 **`314.6M` 图元/秒** | 210 万图元全量解码仅需 `6.67 ms` |
| **H20 真机扩展基准（NVIDIA H20，`210 万`图元）** | **视点 LoD 零拷贝切换** | **`253 µs`（0.25 毫秒）** | 比传统重载方案快 **`8.84×`** |

* **诚实边界**：仓库内置光栅化器为了保证任何普通笔记本 30 秒零依赖复现，提供了纯 Python 参考实现；210 万图元显存与编解码吞吐已在真实 H20 GPU 与 C++17 上实机验真，面向生产引擎（Unity/Unreal/WebGPU）的全定制 CUDA 瓦片光栅化着色器留作后续工程集成。

---

## 三、30 秒本地一键复现

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 tests/test_bitplane_3dgs.py
```

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 13 篇 · 向量数据库（`BitPlane-ANN`）：3,...](13_vector_database_bitplane_ann.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 15 篇 · 虚拟现实与空间计算（`BitPlane-VR`）...](15_virtual_reality_bitplane_vr.md)
<!-- SERIES_FOOTER_END -->
