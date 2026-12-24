# 【INT4 统一计算系列 · 第 7 篇】模型「结构」本身怎么被 INT4 化？消融完备了吗？最终形态是固定的吗？

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · **第7篇(本篇)** · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 6 篇 · “连续精度量化”究竟是怎么做到的？前人把重要 T...](06_continuous_precision_and_attention_order.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 8 篇 · `UCMC-Ω` 架构是如何被发现的？从“给浮点...](08_how_ucmc_omega_was_discovered.md)
<!-- SERIES_NAV_END -->

---

前面几篇讨论的都是**如何给现有 Transformer 做无损/连续精度 INT4 化**。但顺着第一性原理再往深处想一步，必然会冒出一个更终极的问题：

> “既然现有 Transformer 天生是为浮点芯片设计的，那我们能不能**直接把模型结构本身原生 INT4 化**？如果把浮点组件一个个拆掉消融，现在的消融完备了吗？拆完之后得到的最终架构，是固定唯一的吗？”

今天这篇不回避任何难题，把**架构改造逻辑**、**已经证死的消融**、**坦诚承认尚未完备的缺口**，以及**什么固定、什么不该焊死**一次性讲透。

---

## 一、模型「结构」本身怎么被 INT4 化？拆掉 Transformer 的 4 个“浮点依赖器官”

标准 Transformer（LLaMA / Qwen / DeepSeek）的每一层里，都藏着 **4 个极度依赖浮点的传统器官**。我们的原生纯整数架构原型 **`UCMC-Ω v2`**，做的就是把这 4 个器官逐一换成天然亲和整数硬件的原语：

| 传统浮点器官 | 为什么极度不适合 INT4？ | 原生纯整数替代方案（`UCMC-Ω v2`） | 大白话物理直觉 |
|---|---|---|---|
| **1. `RMSNorm`** | 每层都要做全局平方求和 + 浮点除法 + 倒数开根号 $`1/\sqrt{\text{mean}(x^2)}`$ | **共形谱增益 $`\gamma_\ell = \frac{1}{\sqrt{2L}}`$`**（或纯 2 的幂次移位缩放） | 与其放任每层数值发疯后再用浮点除法硬压回去，不如按网络总深度`$L$ 从源头锁死残差流增益，让方差天然守恒 |
| **2. `RoPE + Softmax`** | 强依赖三角函数 `sin/cos` 与指数 `exp()`，极小误差会被指数级放大 | **严格因果阻尼共形混合器（`ConformalCausalMixer`）** | 用多时间尺度几何衰减核替代位置旋转，用有界收缩替代易爆炸的 `exp()`，天然支持 **4× 以上长度外推** |
| **3. `SwiGLU (SiLU)`** | 依赖浮点超越函数 $`x / (1 + e^{-x})`$ | **纯整数双线性门控 `u ⊙ v`** | 两条 INT4 线性分支直接逐元素相乘，**0 超越函数、纯乘加** |
| **4. `Linear / MoE`** | 存在 20×–50× 通道尖刺离群值 | **零魔数 $`\tau^*(K)`$ 动态多切片纯 INT4 + $`H_{128}`$ 正交旋转** | 用纯加减法正交旋转把尖刺摊平，全喂给硬件 INT4 Tensor Core |

更进一步，在实验性原生多模态原型里，甚至连输入端的 **BPE 词表与 ViT 视觉编码器** 都可以拆掉——把文本字节与图像像素统一编码为 **Radix-16 平衡 INT4 序列**，在 64 卡 96 GB AI 芯片上已跑通 **64.77B（70B 级）全 240 层 100.0% 纯整数前向（0.0% BF16 回退）**。

---

## 二、坦诚回答：这套架构消融现在「完备」了吗？

做硬核底层研究最忌讳把“阶段性验证”吹成“历史终结”。把**已经证死的**和**还没补完的缺口**分开摊开，才是最负责任的科学态度：

### 已经做扎实的部分
1. **组件级逐项替换消融**（`309M` 1,000 步 6 臂对照、`1.03B` 600 步 3 臂对照）：逐一拆解验证了去 `RMSNorm`（共形谱增益 $`\gamma_\ell`$ ）、去 `RoPE/Softmax`（因果阻尼混合器）、去 `SwiGLU`（双线性门控 `u ⊙ v`）、加 $`H_{128}`$ 旋转与 0 比特浮点 `OrthFisherE8M0` 优化器的独立贡献，在训练长度 `256` 及 **4× 外推长度 `1024`** 上均击败了同条件 BF16 RoPE 基线（`1.1309 vs 1.3840`）；
2. **跨数量级缩放稳定性验真**（`309M → 1.03B → 6.48B → 64.77B`）：证明了这套无 `RMSNorm / RoPE / Softmax / SwiGLU` 的纯整数结构在几十 B 规模、240 层深度下不会发生梯度爆炸或数值坍塌。

### 坦诚承认“尚不完备”的 3 个关键缺口
1. **万亿 Token 级满训收敛缺口**：目前 `64.77B` 只跑了早期 warmup 稳定性验证（`309M / 1.03B` 跑了 600–1,000 步），**尚未经历 Chinchilla 级万亿 token 满收敛预训练**——训练到极后期（例如 Loss 压到 `1.5` 以下）时，完全去掉 `Softmax` 的架构在 128K 精确大海捞针与极限复杂代码推理上会不会触顶偏低，目前还没有万亿 token 级铁证；
2. **下游重推理评测缺口**：目前验证了语言/多模态 `val_bpb` 与 4× 长度外推，但尚未在满训模型上跑完 `MMLU / GSM8K / HumanEval` 等全套下游推理基准；
3. **PyTorch 原型里的过渡浮点**：在开源的 `ucmc_omega_v2.py` 教学原型中，为了在通用框架里快速验证数学机理，有界收缩 `tanh` 与几何衰减表暂用 PyTorch 浮点张量实现；真正部署到无 FPU/SFU 的纯整数芯片上时，需替换为第 2 篇讲的纯整数 LUT/移位核。

---

## 三、消融之后的最终架构形态，是「固定唯一」的吗？

**答案：绝对不是固定唯一的——也不应该被焊死！**

这里必须分清**“守恒的底层物理定律”** 和**“开放进化的上层积木形态”**：

### 1. 固定不变的，只有底层 3 条“纯整数建筑力学定律”
不管上层模型怎么变，想要跑在纯 INT4 底座上不崩，必须守住这 3 条不变量：
* **定律 ① · 抑峰稳幅**：必须通过正交旋转（ $`H_{128}`$ ）、精确 `ldexp` 行均衡或共形谱增益 $`\gamma_\ell`$ 锁死动态范围，绝不允许 50× 通道尖刺炸穿 4-bit；
* **定律 ② · 驯服指数爆炸**：要么改用无 `exp()` 的有界序列混合器，要么对 `Softmax` 的 `K` 施以同位列式 `P0 + P1` 精修保护；
* **定律 ③ · 硬件同构落盘**：所有权重、状态与 KV 统一落在规整定长的列式 `INT4` 比特平面 + 精确 `int64` 累加原语上。

### 2. 完全不固定、未来一定会长出更强形态的“上层结构实现”
* **序列混合器绝不固定**：今天原型是全无 `Softmax` 的 `ConformalCausalMixer`；但面对 196K 超长程强检索任务，未来极可能演化成 **“3 层纯整数线性状态（如 INT4-GDN / 阻尼状态）+ 1 层列式 INT4 精确 Attention（同位 `P0/P1` 弹性精修）”的混合架构**——同时吃下线性复杂度的速度和精确检索的上限；
* **归一化绝不固定**：今天用静态共形谱增益 $`\gamma_\ell = 1/\sqrt{2L}`$ ；如果未来芯片内置 1 周期硬件 **纯整数移位归一化（ShiftNorm / L1-IntNorm）**，动态稳幅会更强；
* **门控激活绝不固定**：今天是纯整数双线性 `u ⊙ v`，未来完全可以按任务切换成整数分段线性或硬件 LUT 门控。

---

## 一句话总结

**架构 INT4 化的真正意义，不是发明一个一成不变的僵化模板，而是证伪了一个统治 AI 行业十年的隐含假设——`RMSNorm`、`RoPE`、`Softmax`、`SwiGLU` 这些浮点器官全都不是智能涌现的必要条件。**

守住底层三条纯整数力学定律，上层建筑完全应该随着芯片算子与更大规模的实测消融不断进化——理论给出清晰边界，工程永远保持开放。

* **论文（arXiv:2612.34098）**：https://arxiv.org/abs/2612.34098
* **开源仓库（含 `ucmc_omega_v2.py` 完整源码与 30 秒复现）**：https://github.com/z2512690268/allint4_kit
* **浏览器在线演示**：https://z2512690268.github.io/allint4-live-demo/

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 6 篇 · “连续精度量化”究竟是怎么做到的？前人把重要 T...](06_continuous_precision_and_attention_order.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 8 篇 · `UCMC-Ω` 架构是如何被发现的？从“给浮点...](08_how_ucmc_omega_was_discovered.md)
<!-- SERIES_FOOTER_END -->
