# 【INT4 统一计算系列 · 第 8 篇】`UCMC-Ω` 架构是如何被发现的？从“给浮点打量化补丁”到彻底删掉 `RMSNorm`、`RoPE` 与 `SwiGLU`

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · **第8篇(本篇)** · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 7 篇 · 模型「结构」本身怎么被 INT4 化？消融完备了...](07_pure_integer_architecture_and_ablation.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 9 篇 · `UCMC-Ω` 到底有哪些反直觉性质？从 `3...](09_ucmc_omega_properties_and_scaling.md)
<!-- SERIES_NAV_END -->

---

很多读者好奇：既然你们的列式 INT4 比特平面已经能很好地加速现有大模型了，为什么还要从零“发明”一个连 `RMSNorm`、`RoPE`、`Softmax`、`SwiGLU` 全都不要的新架构 **`UCMC-Ω`**？

说实话，**`UCMC-Ω` 不是在白板上凭空画出来的，而是被传统 Transformer 里的“浮点补丁”一路逼出来的**。

---

## 一、起点：给“浮点马车”铺“纯整数高铁轨道”的憋屈感

做低比特大模型系统做到最深处，你一定会遇到一种极度拧巴的割裂感：

* 我们费尽九牛二虎之力，把 95% 的权重矩阵乘和 MoE 都推进了 `INT4` 比特平面，吞吐飙到几百 TOPS；
* 结果一抬头，每跑完一个线性层，数据就被强行拖回浮点世界过一遍 **`RMSNorm`**（全通道平方求和 + 浮点除法 + 开根号），再拖去过一遍 **`RoPE`**（三角函数 `sin/cos` 旋转），再塞进 **`Softmax`**（指数 `exp()` 随时准备溢出），最后还要过一遍 **`SwiGLU`**（超越函数 `SiLU`）……
* 哪怕你造出一块只保留 INT4 核的超级芯片，只要上层模型还是标准 Transformer，这些浮点“老器官”就像马车上的木轮子一样，死死拖住整列高铁跑不起来。

那一刻，一个极其朴素的第一性原理问题自然蹦了出来：

> **“等等——`RMSNorm`、`RoPE`、`Softmax`、`SwiGLU` 这些东西，到底是‘智能涌现的物理定律’，还是当年科学家们在浮点 GPU 上顺手打的工程补丁？”**

如果它们只是**浮点时代的工程补丁**，那把它们背后的真正物理功能剥出来，换上**纯整数时代最自然的数学原语**，会发生什么？

---

## 二、剥皮拆解：把 4 个浮点“老器官”还原成 4 条第一性原理

顺着这个问题，我们把 Transformer 里的每一个组件逐个“审问了一遍”：

### 1. 审问 `RMSNorm`：你到底在干什么？
* **真实物理功能**：防止深层残差网络 $`x_{\ell+1} = x_\ell + F_\ell(x_\ell)`$ 叠几十层后，特征方差指数级爆炸。
* **为什么传统做法笨重**：它允许每层先肆无忌惮地放大，然后每层再花大力气做一次全局平方和 + 浮点开根号倒数，强行把方差按回 `1`。
* **发现的新原语（共形谱增益 $`\gamma_\ell`$ ）**：  
  直接按网络总层数 $L$ 给每层残差分支乘一个精确的**共形谱增益 $`\gamma_\ell = \frac{1}{\sqrt{2L}}`$**（或硬件免费的 2 的幂次移位），让 $L$ 层累加后的总方差从源头就严格守恒！**`RMSNorm` 瞬间变成了多余部件，直接删除！**

### 2. 审问 `RoPE + Softmax`：你们到底在干什么？
* **真实物理功能**：
  1. `RoPE` 想让模型知道“第 $i$ 个词和第 $j$ 个词隔了多远”；
  2. `Softmax` 想把历史词按相关度加权混到当前词里，同时保持输出幅度有界。
* **为什么讨厌 INT4**：`RoPE` 依赖精密三角相位，超长外推就错乱；`Softmax` 里的 `exp()` 对输入误差是指数级敏感的，稍微多一点量化噪声就会翻转排序。
* **发现的新原语（严格因果阻尼共形混合器 `ConformalCausalMixer`）**：
  * 给每个注意力头配一个可学习的**多时间尺度几何衰减率 $`\lambda_h`$**（有的头管近处 3 个词，有的头管远处几百个词），直接构成严格因果的下三角阻尼核 $`M_{ij} = e^{-\lambda_h (i-j)}\ (j \le i)`$ ——**天然编码相对距离，不需要 `RoPE` 旋转，而且序列拉长 4 倍也不会相位错乱！**
  * 用有界收缩映射替代易爆炸的 `exp()`，加上严格因果的归一化分母，彻底消除 `Softmax` 指数溢出悬崖！

### 3. 审问 `SwiGLU`：你到底在干什么？
* **真实物理功能**：用两条线性分支做“乘法门控”（一条提供内容、一条决定放行多少），给网络注入非线性交互。
* **为什么讨厌 INT4**：它强行套了一层浮点超越函数 $`\text{SiLU}(b) = \frac{b}{1 + e^{-b}}`$ 。
* **发现的新原语（有界纯双线性门控 `BilinearConformalFFN`）**：  
  直接保留两条 INT4 分支的乘法交互，用极其简单平滑的有界门控 $`a \odot \frac{b}{1+|b|}`$ 替代 `SiLU`——**0 指数函数、0 浮点超越函数、天生防爆炸！**

### 4. 再往前推最后半步：审问 `BPE 分词器` 和 `ViT 视觉编码器`！
既然内部全成了列式平衡十六进制（Radix-16 `INT4`）流，那文本字节和图像像素为什么还要先经过两套割裂的预处理？
* 在原生多模态分支里，我们干脆把 **BPE 词表和 ViT 视觉塔也一并拆掉**，让文本原始字节流与图像像素块统一编码进同一套 **Radix-16 比特平面序列**——于是诞生了 **`UCMC-Ω`（Unified Columnar Multi-modal Computing — Omega）**！

---

## 三、最关键的转折点：从 `v1` 到 `v2` 的“严格因果 0 泄露”自查

科研最怕的是“看似漂亮、实则暗藏数据泄露”。早期原型探索序列混合器时，我们立刻给自己上了一把最狠的审计锁——**前缀严格不变性测试（`verify_strict_causal_prefix_invariance`）**：

> 随机生成两条序列 $A$ 和 $B$ ，前半段 `[0..prefix]` 完全一样，把后半段 `[prefix..L]` 彻底打乱篡改；要求模型输出的前半段 logits 差值必须**严格等于数学意义上的 `0.000000000000`**（不是 `1e-5`，是逐比特 `0` 差异）！

就是这把死锁，把早期任何可能偷偷混进未来统计量的操作全部揪出来砍掉，最终定型了今天开源仓里的 **`UCMC-Ω v2`**（`allint4/core/ucmc_omega_v2.py`）：
* **`causal_max_diff = 0.000000000000`（`0 / 256` 翻转）**；
* 全部线性投影直连零魔数 $`\tau^*(K)`$ 动态多切片纯 `INT4` + $`H_{128}`$ ；
* 直接匹配 0 比特浮点状态的 `OrthFisherE8M0SRAdamW` 优化器。

---

## 四、意想不到的双线副产物：零浮点芯片 RTL 与零知识证明（ZKML）

当 `UCMC-Ω v2` 彻底摆脱了 `RMSNorm / RoPE / Softmax / SwiGLU` 后，两个意想不到的领域瞬间被打通了：
1. **芯片设计（`rtl_ucmc_npu`）**：因为整个网络里不再需要庞大的浮点单元（0 FPU）和超越函数单元（0 SFU），我们在 Yosys 0.72 + ABC 物理感知综合下搭出的零浮点 NPU RTL 原型（`dual_pdk_synthesis.json`），相对同规格 BF16+SFU 核心在 ASAP7 7nm 下**总标准单元数减少 `1.275×`（`68,118 → 53,408`）、组合单元数减少 `1.346×`（`66,723 → 49,574`）**，在 Sky130 130nm 下**总标准单元数减少 `1.596×`（`67,427 → 42,252`）、组合单元数减少 `1.719×`（`66,032 → 38,418`）**，核心面积缩减 `-14.24%`（ASAP7）/ `-20.03%`（Sky130）且峰值面积算力密度高达 `7.859× TOPS/mm²`！
2. **密码学与可验证 AI（`ZeroFloat-ZKML`）**：过去给大模型做零知识证明（ZKML）或同态加密（FHE）之所以慢到不可用，罪魁祸首正是 `Softmax / RMSNorm / SiLU` 里的非线性浮点逼近；而 `UCMC-Ω v2` 天生只剩整数乘加，编译进 BN254 有限域电路时直接做到 **0 比特逼近误差、R1CS 约束少 `6.35×`、Plonkish 查表小 `37.3×`、FHE 乘法深度从 28 层暴降到 3 层（`9.33×`）**！

**下一篇（第 9 篇）**，我们就把 `UCMC-Ω v2` 到底测出了哪些反直觉性质，以及从 **`309M → 1.03B → 6.48B → 64.77B`（64 卡全纯整数）** 的完整真机缩放数据（附诚实边界）全部摊开！

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 7 篇 · 模型「结构」本身怎么被 INT4 化？消融完备了...](07_pure_integer_architecture_and_ablation.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 9 篇 · `UCMC-Ω` 到底有哪些反直觉性质？从 `3...](09_ucmc_omega_properties_and_scaling.md)
<!-- SERIES_FOOTER_END -->
