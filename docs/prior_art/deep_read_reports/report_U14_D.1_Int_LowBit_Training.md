# 深度精读审计报告：`U14_D.1_Int_LowBit_Training`

- **任务单元**：`U14_D.1_Int_LowBit_Training`
- **对应主张编号**：`D.1`（并联动审计 `D.2` 优化器与 `D.3` NeurIPS 统一评测/零漂移 RLVR 稿件）
- **核心对比主题**：纯整数全栈训练 vs Jetfire（INT8 数据流 + 2D 块量化）、NITI（纯整数 CNN 训练先驱）、INT8 全整数现代深度网络训练（Shalby et al., 2610.16298）、Full-Stack FP4（投影/AdamW/Root/Attention 四栈 NVFP4 预训练）、DUET（无主权重离散权重更新）
- **审计原则**：零幻觉、零吹捧、实事求是；全部定理编号、公式、页码、表格数字均直接摘自 `read_file(..., ContentLayers=["page_text"])` 逐页实读原文。

---

## 零、全文精读覆盖与我方基准核对清单

### 0.1 本单元 5 篇先驱论文精读状态（100% 全文通读）

| 论文编号 | 简称 / 作者与机构 / 发表状态 | 总页数 | 实际精读页码 | 状态 |
| :--- | :--- | :---: | :---: | :---: |
| `2403.12422` | **Jetfire**（Xi, Chen, Zhao, Teh, Chen, Zhu；清华大学；ICML 2024, PMLR 235） | 15 | 1–15（正文+附录 A–D） | `READ_FULL` |
| `2009.13108` | **NITI**（Wang, Rasoulinezhad, Leong, So；香港大学 / 悉尼大学；IEEE TPDS 2022） | 12 | 1–12（全文） | `READ_FULL` |
| `2610.16298` | **Memory-Efficient Integer-Only Training**（Shalby, Pittorino, Roveri；米兰理工大学；arXiv 2026-10-12） | 19 | 1–19（正文+附录 A–E） | `READ_FULL` |
| `2607.04422` | **Full-Stack FP4**（Ding, Ma, Tong, Xing, Wang, Li；中科院自动化所等；arXiv 2026-08-07 v2） | 16 | 1–16（正文+附录 A–F） | `READ_FULL` |
| `2612.18371` | **DUET**（Kim, Yun；汉阳大学；arXiv 2026-12-11） | 26 | 1–26（正文+附录 A–C 完整证明） | `READ_FULL` |

### 0.2 我方对照资产核对与内部口径自洽性审查

本单元核对了以下四份我方文件：
1. [`05_NeurIPS2027_UnifiedLearning/paper/main.tex`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/05_NeurIPS2027_UnifiedLearning/paper/main.tex)：正式顶会投稿（Qwen3-4B 27-run + 15-run 因果滞后掩码 SFT 统一 4 格式交叉评测；Theorem 1 Realized-Max SR/RTN MSE；Theorem 2 分裂条件阿贝尔确定性与 4-stage `torch.multinomial` GRPO 审计；201.44M/84.95M 非嵌入 Llama 从零预训练 2,000 步 / 4.10M tokens）。**关键事实**：该论文所有 SFT 训练均使用标准 **BF16 `AdamW`** 与 **PyTorch 软件假量化（step 延迟 5.35–6.02× 慢于 BF16，能量 4.08–5.15× 高于 BF16）**；RLVR 反向使用 BF16/FP32 STE 代理，仅验证 Theorem 2(b) 前向重放。
2. [`docs/articles/22_zero_float_optimizer_and_e8m0_underflow.md`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/22_zero_float_optimizer_and_e8m0_underflow.md)：科普/工程文档，报告在 64 卡 125B MoE 上用 `OrthFisherE8M0SRAdamW` 跑 20 步同学习率训练（Step 19 Loss `0.1421` vs BF16 `0.1494`，单卡优化器显存省 12.02 GB / 3.94× 压缩，全流程整数占比 88.5%，反向 MoE `dW` 留 11.5% BF16）。
3. [`allint4/core/orthfisher_e8m0_adamw.py`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/orthfisher_e8m0_adamw.py)：实核源码发现**与第 22 篇文档存在口径漂移**——第 22 篇第六节称开源参考类 `.step()` 内部临时计算走 `float32`，但当前代码实际已升级为 `step_pure_int_block_adamw`（`m_q: int8`, `m_exp: int8`, `v_q: uint8`, `v_exp: int8` 持久化零浮点，且内部 EMA、31 步二分整数开方 `_int_isqrt_i64`、纯整数随机舍入 `_int_sr_rshift`、纯 int64 两步 Newton-Schulz `newton_schulz_orthogonalize_pure_int` 均为零浮点算术；仅在对接标准 PyTorch 浮点 `nn.Parameter` 边界做入口/出口转换）。
4. [`docs/prior_art/CLAIMS_VS_PRIOR_ART.md`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)：当前给 `D.1` 判定 **`P / U`**（证据仅记“单层 8B 维度 0.98×、40 步合成”），给 `D.2` 判定 **`P / U`**（“40 步合成任务”），给 `D.3` 判定 **`P`**。可见我方三处材料在训练证据规模（40 步合成 vs 20 步 125B vs 400 步 Qwen3-4B SFT vs 4.10M-token 201M 预训练）与纯整数覆盖度上存在明显割裂，**目前尚无任何一份公开可复现的长程（$\ge 10\text{B}$ tokens）全栈纯整数真核训练实证**。

---

## 一、逐篇 9 维度硬核精读审计

---

### 论文 1：`2403.12422` — Jetfire（ICML 2024）

> *Haocheng Xi, Yuxiang Chen, Kang Zhao, Kai Jun Teh, Jianfei Chen, Jun Zhu. "Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization." ICML 2024 (PMLR 235), arXiv:2403.12422v2, pp. 1–15.*

#### (1) 核心问题与适用前提
- **核心问题**：打破现有全量化训练（FQT）的“Quantize–Compute–Dequantize（QCD）”范式瓶颈。QCD 虽把矩阵乘算力降到 INT8，但算子间仍以 FP16 读写，导致：(a) 频繁量化/反量化引入额外访存；(b) LayerNorm、GELU、Dropout、Add 等访存受限（memory-bounded）非线性算子完全无法加速；(c) 激活显存与张量/流水并行通信量未减半（p. 1, 3）。同时，Transformer 激活存在显著通道级离群值（channel-wise outliers），梯度存在 token 级离群值，导致 SwitchBack 等 per-token 量化在 LLM 预训练中明显掉点，且被迫把权重梯度 $\nabla W = \nabla Y^\top X$ 退回 FP16（p. 2, 4）。
- **适用前提**：面向具备原生 INT8 Tensor Core（`WMMA 16×16×16`）的通用商用 GPU（如 RTX 3090/4090，不依赖 Hopper FP8 硬件），假设维护 FP32 主权重、FP16 FlashAttention、标准浮点优化器（如 AdamW），量化目标为 Transformer 线性层（前向+反向 $\nabla X$ 与 $\nabla W$）及逐元素/归一化非线性算子的数据流。

#### (2) 数学原理、精确公式/定理与证明深度
- **无形式化定理/证明**，属纯数值算法与系统设计论文。
- 核心数学表述（Sec. 3–6, pp. 3–6）：
  - 线性层三项 GEMM：$Y = XW^\top,\ \nabla X = \nabla Y W,\ \nabla W = \nabla Y^\top X$（p. 4）。
  - 2D Per-Block 对称量化（Eq. 1, p. 4）：将 $X \in \mathbb{R}^{N\times C}$ 沿行（token）和列（channel）划分为 $B\times B$ 块 $X_{ij}$，每块配一个基于块内绝对最大值的 FP16 尺度因子 $s_{ij}$：
    $$Q(X_{ij}) = \left\lceil \frac{X_{ij}}{s_{ij}} \right\rfloor, \qquad Q^{-1}(X^{\mathrm{INT8}}_{ij}, s_{ij}) = X^{\mathrm{INT8}}_{ij} s_{ij}.$$
    通过沿内轴切块，将通道/token 离群值的影响严格限制在单个 $B\times B$ 块内（Fig. 3, p. 4），同时绕过 WMMA 只能在外轴缩放的硬件约束。
  - 块级反量化与 FP32 累加（Sec. 5.3, p. 5）：
    $$Y^{\mathrm{INT32}}_{ij,pq} = X_{ik,p} W^\top_{jk,q}, \qquad Y^{\mathrm{FP32}}_{ij,pq} = \sum_{k=1}^{T_C} s^{\mathrm{FP16}}_{X_{ik,p}}\, Y^{\mathrm{INT32}}_{ij,pq}\, s^{\mathrm{FP16}}_{W_{jk,q}}.$$
    累加完成后在片上再量化为 $(Y^{\mathrm{INT8}}_{ij,pq}, s^{\mathrm{FP16}}_{Y_{ij,pq}})$ 写回全局显存。
  - 非线性算子融合（Sec. 6.2 & App. A, pp. 6, 13）：片上读 INT8 $\to$ 反量化至 FP32 $\to$ 计算 $f(\cdot)$（GELU/Dropout/Add/LayerNorm）$\to$ 再量化回 INT8 写回。对于跨元素归约的 LayerNorm，利用 pre-norm/post-norm 中 LayerNorm 前必有 `Add` 算子的结构，在 `Add` 内顺带计算每个 $(B_N, B_C)$ 块的行均值和行平方和（输出尺寸缩减为 $N \times \frac{C}{B_C}$），再由 LayerNorm 汇总为 $N\times 1$ 均值/方差（App. A, p. 13）。

#### (3) 数值格式、编码、尺度与比特开销
- **数据载荷**：INT8 有符号整数（激活、量化权重、梯度、非线性输入输出）。
- **尺度因子**：2D $B\times B$ 块（默认 $B=32$）共享 **1 个 FP16 尺度因子**，尺度矩阵 $S_X \in \mathbb{R}^{(N/B)\times(C/B)}$。每个元素有效比特开销为：
  $$8 + \frac{16}{32 \times 32} = 8.015625\text{ bits/elem}.$$
- **非整数遗留**：主权重为 **FP32**，GEMM 跨 $K$ 块累加在 **FP32**，非线性的内部计算在 **FP32**，LayerNorm 权重/偏置在浮点，Multi-Head Attention（FlashAttention）保持 **FP16**，优化器状态未压缩（标准 FP32）。

#### (4) 核心算法、在线/离线开销与复杂度
- **三级分块（3-Level Tiling）线性核**（Sec. 5.2, Algorithm 1, pp. 5–6）：
  1. CUDA block 级：$B_N \times B_C \times B_D$（最优配置 `128×32×128`，p. 7–8）；
  2. 量化块级：$B\times B\times B$（$B=32$，令 $B_C=B$）；
  3. WMMA 级：$16\times 16\times 16$ INT8 $\to$ INT32（每 $32\times 32$ 块需 $2^3=8$ 条 WMMA）。
- **复杂度对比**（Table 3, p. 6）：对输出子块 $Y_{ij}$，MM 复杂度 $O(B_N B_D C)$；Jetfire 消除全部 16-bit 全局访存，8-bit 访存 $(B_N+B_D)C + B_N B_D$，反量化开销 $B_N B_D T_C$（比 SwitchBack 的 $B_N B_D$ 多 $T_C$ 倍，但因 $C/T_C = B_C = 32$ 且片上执行，随矩阵尺寸增大被掩盖），量化开销 $B_N B_D$。
- **额外开销实测占比**（Table 10, p. 15）：$B=4, L=1024$ 时量化/反量化/转置等开销占线性层总耗时 34.5%；扩至 $B=4, L=8192$ 时降至 7.9%；$B=16, L=8192$ 时前向仅 1.3%、反向 6.2%、总体 8.9%。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实现栈**：自定义 **CUDA** 线性核（`128×32×128`）+ 自定义 **Triton** 非线性融合核（`64×64`，涵盖 GELU、LayerNorm、Dropout、Add），代码已开源（`thu-ml/Jetfire-INT8Training`）。
- **实测性能（RTX 4090，Sec. 7.4 & Figs. 6–8, Tables 6–7, pp. 7–9）**：
  - GEMM CUDA 核：在 6144–8192 方阵达 ~270–310 TFLOPS（Fig. 6b）；单线性层前向+反向综合加速 **~1.4×**（纯 MM 快 ~60%）。
  - 非线性 Triton 核：INT8 GELU 前向/反向均提速 **1.8×**（+80%）；INT8 LayerNorm 在 hidden=8192 时前向提速 **1.4×**（+40%）、反向高达 **1.9×**（+90%），但在 hidden 较小时无加速（p. 9）。
  - 端到端单个 GPT2 Transformer Block（Table 6, p. 9）：hidden=4096 时前向 **1.32×**、反向 **1.46×**、总体 **1.42×**（SwitchBack 总体 1.27×）；hidden=2048 总体 **1.37×**；hidden=1024 总体 **1.07×**。
  - RTX 3090（Table 11, p. 15）：hidden=4096 端到端 **1.32×**（线性层 C=D=4096 达 1.60×）。
  - 端到端激活显存削减（Table 7, p. 9）：24 层 GPT2 在 BS=1/2/4 下削减 **1.49× / 1.47× / 1.45×**（对比 SwitchBack 的 1.24× / 1.18× / 1.14×）。

#### (6) 实验规模、模型、基准与精确量化结果
- 全部实验见 Table 4–5 & Table 8–9（pp. 7, 14）：
  - **机器翻译（WMT14 En-De, Transformer-Base 61M）**：FP 26.49 BLEU vs Jetfire **26.49**（SwitchBack 26.46, Per-tensor 26.04）。
  - **图像分类预训练（ImageNet-1K, 90 epochs）**：
    - DeiT-Tiny(5M)/Small(22M)/Base(86M)：FP 64.08 / 73.43 / 75.67% vs Jetfire **63.95 / 73.31 / 76.03%**（Per-tensor 不收敛；CNN 方法 GDA/DAQ 掉至 73.06/72.40%）。
    - Swin-Tiny/Small/Base：FP 77.55/80.39/80.45% vs Jetfire **77.51/80.39/80.37%**；ViT-Base/Large（MAE 100 ep 微调）：FP 83.45/85.72% vs Jetfire **83.48/85.67%**。
  - **生成式预训练（OpenWebText, NanoGPT）与 GLUE 微调（3 seeds）**：
    - GPT2-Base (124M, 300k steps)：Valid Loss FP 2.9074 vs Jetfire **2.8597**；GLUE FP 78.50±0.45 vs Jetfire **78.18±0.34**（SwitchBack 78.15）。
    - GPT2-Medium (350M, 200k steps)：Valid Loss FP 2.6612 vs Jetfire **2.4195**；GLUE FP 82.00±0.50 vs Jetfire **81.60±0.26**（SwitchBack 80.03）。
    - GPT2-Large (774M, 120k steps)：Valid Loss FP 2.5993 vs Jetfire **2.4696**；GLUE FP 83.01±0.24 vs Jetfire **82.94±0.70**（SwitchBack 78.74, Per-tensor 75.88）。

#### (7) 对方方案的已知局限与盲区
1. **绝非零浮点**：依赖 FP32 主权重、FP32 跨块累加、FP32 非线性内部算术、FP16 块尺度（面临大尺度微弱梯度次正规/下溢风险，无 E8M0 动态范围）、FP16 FlashAttention 与完整 FP32 优化器状态——无法跑在无 FPU 硬件上，也无法削减优化器显存瓶颈。
2. **仅做到 INT8（8.016 b/elem），未触及 4-bit 训练**，且未讨论精确结合律/零漂移（跨 $K$ 块在 FP32 累加，破坏整数精确结合律）。
3. **LLM 规模止步于 GPT2-Large（774M）**，未验证现代 GQA/SwiGLU/RMSNorm/MoE 十亿–千亿级架构；且每 32 通道块尺度为 FP16，若扩展至 4-bit 则缺少随机舍入与旋转机制。
4. **小隐藏维退化**：hidden=1024 时端到端仅 1.07×，前向甚至慢于 FP16（0.97×, Table 6）。

#### (8) 与我方对应方案的硬核逐维对照
- **Jetfire 碾压/领先我方的点**：
  - **真核端到端加速与开源完成度**：Jetfire 在商用 GPU 上写出完整 CUDA 线性核 + Triton 非线性融合核，实测单块 **1.42× 真实加速与 1.49× 激活显存削减**；反观我方 NeurIPS 稿（`main.tex`）全部 SFT 均是软件假量化（慢 **5.35–6.02×**），且 `CLAIMS_VS_PRIOR_ART.md` D.1 记录的单层 8B 维度真核仅 **0.98×**（仍未超过 BF16 基线）。
  - **从零预训练规模与下游验证**：Jetfire 完整从零预训练了 GPT2-Large（774M, 120k 步）+ ImageNet DeiT/Swin 并做 3-seed GLUE 评测；我方 NeurIPS 稿从零预训练仅 201M 模型 2,000 步（4.10M tokens）。
- **我方领先或具备真实窄增量的点**：
  - **位宽与显存覆盖面**：我方针对 **4-bit 载荷**（SFT 4.57b body）并构建了持久化状态 0 浮点且核心算术全 `int64` 的 `OrthFisherE8M0SRAdamW`（E8M0 避免 Jetfire 式 FP16 尺度在大模型微弱梯度下溢）；Jetfire 止步于 INT8 且未碰优化器与注意力。
  - **精确结合律与严格因果审计**：Jetfire 的 FP32 跨块累加无结合律保障，也不涉及 RLVR 训推零漂移；我方在 Qwen3-4B 实现了 4-stage `torch.multinomial` 0/4,096 逐比特零漂移与 0/512 未来 token 零泄漏。
- **本质重叠**：INT8 算子间保持低比特数据流以绕开 QCD 访存瓶颈、以及用块级量化隔离 Transformer 通道/token 离群值（2D/1D 块尺度），均由 Jetfire 率先系统性落地验证。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定影响**：强化 `D.1 = P / U`——在“INT8 端到端低比特数据流训练加速”这条线上，Jetfire 已占据绝对先发和真核优势。
- **方向 A（下一代原生整数芯片与理论发文）启示**：
  1. Jetfire 证明了 **“不打破数据流位宽（片内反量化/计算/再量化）”** 是非线性算子提速的关键；下一代原生整数芯片必须让片上 SRAM 到片外 HBM 全程走 INT4/BitPlane 数据流，并像 Jetfire 的 `Add+LayerNorm` 融合一样，把 `ResidualAdd + RMSNorm` 与 `FWHT + BitPlane Pack` 在寄存器/SRAM 内融合，消除我方当前 5–6× 软件模拟开销与 0.98× 单层瓶颈。
  2. 彻底摒弃 Jetfire 的 FP16 块尺度与 FP32 跨块累加，改为 **E8M0 共享指数 + INT32/Q32 整数归约树**，可在保持同级或更低面积的条件下同时解锁零下溢与硬件级精确结合律。

---

### 论文 2：`2009.13108` — NITI（IEEE TPDS 2022）

> *Maolin Wang, Seyedramin Rasoulinezhad, Philip H. W. Leong, Hayden K. H. So. "NITI: Training Integer Neural Networks Using Integer-only Arithmetic." IEEE TPDS, 2022 (doi:10.1109/TPDS.2022.3149787), arXiv:2009.13108v2, pp. 1–12.*

#### (1) 核心问题与适用前提
- **核心问题**：首次证明深度神经网络的**全流程训练**（前向、反向激活误差、权重梯度、权重更新乃至 Cross-Entropy 损失反向，含首层与末层，无任何浮点主权重或浮点尾层回退）可以**100% 仅使用整数算术和 8-bit 整数存储**完成（p. 1–2, Table 1）。
- **适用前提**：面向边缘端、忆阻器（memristor crossbar）及无 FPU 的专用整数训练加速器，仅适用于 **无动量、无自适应学习率（类似 RPROP 启发式）、无 BatchNorm/LayerNorm、无注意力** 的基础 CNN/MLP 分类网络（LeNet, VGG-small, AlexNet）。

#### (2) 数学原理、精确公式/定理与证明深度
- **无形式化收敛定理**，以硬件导向的整数数值近似和经验启发式为核心（Sec. 3, pp. 3–7）：
  - **每层块指数表示**（Sec. 3.1）：张量表示为 $a \cdot 2^{s_a}$，权重尺度 $s_w$ 在初始化后**全程静态固定**；矩阵乘尺度相加 $s_{a^{(l)}} = s_{a^{(l-1)}} + s_w$，再由 32-bit 累加器有效位宽 $b = B(a^{(l)}_{32})$ 动态右移 $\max(0, b-7)$ 并更新 $s_{a^{(l)}} \leftarrow s_{a^{(l)}} + bp$（Algorithm 1–2, pp. 3, 5）。
  - **类 RPROP 离散权重更新**（Sec. 3.3, p. 5）：摒弃常规学习率乘法（因 INT8 权重与期望更新量级不匹配易饱和为 $\pm 127$ 或 $0$），改将 32-bit 权重梯度 $g^{(l)}_{32}$ 按其有效位宽 $b = B(g^{(l)}_{32})$ 右移 $b - m_u$ 位（$m_u \in \{1,\dots,5\}$ bit，充当离散步长超参），直接执行 $w^{(l)} \leftarrow w^{(l)} - g^{(l)}$。由此 $s_g$ 与 $s_e$ 在实现中被彻底消去（Algorithm 1 lines 11–14）。
  - **伪随机舍入（Pseudo Stochastic Rounding, PSR）**（Sec. 3.4, Algorithm 3, Fig. 2, pp. 5–6）：无需外部随机数生成器（RNG），直接利用 32-bit 累加器舍弃的小数位 $f = |q_{32}|[bp-1, 0]$ 对半切分，若高半部分 $f[bp-1, bp/2] > f[bp/2-1, 0]$（低半部分作原位伪随机数），则向远离零方向进位 $q \leftarrow q + 1$。
  - **纯整数 Cross-Entropy 反向梯度近似**（Sec. 3.5, Eqs. 1–4, pp. 6–7）：由于 $e_i = \frac{1}{C}(e^{a_i 2^{s_a}} - y_i C)$ 中公共因子 $1/C$ 只影响被消去的 $s_e$，只需近似 $t_i = e^{a_i 2^{s_a}}$：
    - 当 $s_a \le -7$（$|a_i 2^{s_a}| < 1$）：二阶泰勒展开 $t_i \approx 1 + a_i 2^{s_a} + \frac{1}{2}a_i^2 2^{2s_a}$（Eq. 2），纯加与移位；
    - 当 $s_a > -7$：以底 2 近似 $t_i = 2^{(\log_2 e)a_i 2^{s_a}}$，并用定点常数 $\log_2 e \approx 47274 \cdot 2^{-15}$（`0xB8A8`，Eq. 4）右移截断得整数指数 $\hat x_i$，减去偏移 $p = \min\{\hat x_i > \max(\hat x) - 10\}$ 裁剪掉 $< 2^{-10}$ 的尾项，从而 $2^{\tilde x_i} = 1 \ll \tilde x_i$ 仅需 10-bit 移位；最后再随机舍入回 INT8。

#### (3) 数值格式、编码、尺度与比特开销
- **持久化/流转格式**（Table 1, p. 3）：权重（推理与累加均为同一份，无 FP32 主权重）**INT8**、激活 **INT8**、误差 $e$ **INT8**、权重更新梯度 $g$ **$\le 5$ bit**、Softmax/Loss **纯整数**；中间矩阵乘累加器为 **INT32**（FPGA 原型中 $g$ 累加器测试过 24-bit，Fig. 7b）。
- **尺度因子**：每层 1 个 `int8` 幂次指数 $s_a, s_w$（$s_e, s_g$ 被算法消去），存储开销可忽略不计（< 0.01%）。
- **额外发现（权重初始化）**：在 INT8 直接累加时，均匀（稠密）初始化显著优于正态（稀疏）初始化（CIFAR-10 VGG-small-7：90.8±0.2% vs 87.3±0.3%，Table 3, p. 7），因为低比特权重通过减少零权重来补偿精度受限（Fig. 4）。

#### (4) 核心算法、在线/离线开销与复杂度
- 无离线校准，训练全程在线执行 `INT8 GEMM → 有效位宽 CLZ 扫描 → ShiftAndRound (PSR) → 原位整数减法更新`。
- 算法极度精简，但需要手动对 $m_u$ 做阶梯衰减（如 CIFAR-10：`mu=5` $\to$ epoch 100 降为 `4` $\to$ epoch 150 降为 `3`，p. 7–8）。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **GPU 实现（PyTorch 1.8 + CUDA 11.1 扩展，利用 INT8 Tensor Core）**（Sec. 5.1, Table 7, pp. 9–10）：
  - 在 RTX 2080 Ti / RTX 3090 上对 $3\times 3$ 卷积（B=64, Cin=64, Cout=128）前向 $a$、反向误差 $e$、权重梯度 $g$ 对比 FP32：
    - 计算 $a$：2080 Ti 提速 **3.28–6.76×**，3090 提速 **3.19–4.30×**；
    - 计算 $e$：2080 Ti 提速 **4.35–8.75×**，3090 提速 **1.29–3.75×**；
    - 计算 $g$（大核尺寸卷积映射未优化）：2080 Ti **1.21–2.48×**，3090 在输入 224/112/56 提速 **3.78/4.76/4.64×**，但在 28/14 退化为 **0.43×/0.65×**（慢于 FP32）。
  - 端到端训练显存（RTX 3090, Table 6, p. 9）：相对 FP32 分别省 **1.31×**（MNIST: 1538 vs 2019 MiB）、**1.84×**（CIFAR-10 VGG-9: 3303 vs 6033 MiB）、**1.16×**（ImageNet AlexNet: 6369 vs 7389 MiB）。
- **ASIC & FPGA 综合（FreePDK45nm Yosys + Xilinx Alveo U280 Vitis HLS）**（Table 2, p. 4; Sec. 5.2, Tables 8–9, p. 10）：
  - 单 MAC 综合（Table 2）：`int8+int32` 仅占 **120 LUT / 32 Reg / 775 MHz / 455 $\mu\text{m}^2$**，而 FP8 需 362–886 LUT、980–1972 $\mu\text{m}^2$，BF16 需 419 LUT、1165 $\mu\text{m}^2$，FP16 需 506 LUT、1412 $\mu\text{m}^2$（ASIC 面积比浮点省 **2.2×–4.3×**）。
  - FPGA $32\times 32$ 输出驻留脉动阵列（Table 8）：`int8` vs `fp32` 延迟 **37 vs 448 cycles（12.1× 低）**、频率 **601.3 vs 411.0 MHz（+46%）**、LUT **18,531 vs 299,091（16.1× 少）**、DSP **1,024 vs 5,120（5× 少）**；权重更新模块 3 vs 10 cycles、LUT 少 1.79×、FF 少 2.86×。
  - 32 并行舍入单元（Table 9）：PSR 相比真随机舍入省 **63.0% FF（640 vs 1,728）** 和 **25.3% LUT（3,680 vs 4,928）**，均 3 cycles @ 520.3 MHz。

#### (6) 实验规模、模型、基准与精确量化结果
- 全部结果见 Tables 3–6（pp. 7–9）：
  - **MNIST（LeNet-5, 6.87K, 20 ep）**：FP32 99.2%（99.23%）vs NITI **99.1%**（99.12%）。
  - **CIFAR-10（VGG-small 7/8/9, 4.66M–5.39M, 200 ep, 5 runs）**：
    - VGG-7：FP32 91.0±0.1% vs NITI **90.7±0.1%**（其中 RTN 89.5%, SR 90.8%, PSR 90.7%, Table 4）。
    - VGG-8：FP32 91.3±0.2% vs NITI **91.5±0.2%**。
    - VGG-9：FP32 91.5±0.1% vs NITI **91.8±0.2%**。
  - **ImageNet（AlexNet, 62.38M, 70 ep, 无动量/无 WD/无 Dropout/无 BN 的朴素 SGD 对照）**：FP32 49.0% vs NITI **48.3%**（Banner et al. 48.9% 含 FP32 累加与损失；WAGE 48.4% 含 FP32 首尾层与 Softmax；DFP-16 含浮点动量/BN 达 56.9%）。

#### (7) 对方方案的已知局限与盲区
1. **单层共享指数导致通道次 LSB 湮灭**：全层共用一个 $s_a/s_g$，且 $s_w$ 终身冻结，无法应对 ResNet/Transformer 中跨通道数个量级的梯度与激活差异（该缺陷在论文 3 [2610.16298] 中被明确定位为 NITI 无法扩展至 ResNet/ViT 的核心死穴）。
2. **缺失动量、权重衰减、连续 LR 调度、归一化层（BN/LN/RMSNorm）及现代自适应优化器（AdamW）**；AlexNet 在 ImageNet 上仅 48.3%（因其基线也去掉了 BN/动量/WD）。
3. **仅验证到 62M AlexNet（CNN）**，完全未涉及 Transformer/LLM、4-bit 载荷或大规模分布式训练。
4. **PSR 统计无偏性无严格证明**：依赖累加器低位自然均匀性（仅通过 Fig. 3 直方图经验观察），在低位宽累加或稀疏梯度下易失效。

#### (8) 与我方对应方案的硬核逐维对照
- **NITI 领先我方的点**：
  - **“纯整数零浮点全流程训练”的绝对思想先驱**：早在 2020/2022 年就给出了无 FP32 主权重、无浮点首尾层、纯整数 Cross-Entropy 反向的端到端完整闭环，并同时交付了 **GPU INT8 Tensor Core 反向核 + Alveo U280 FPGA 脉动阵列综合 + FreePDK45nm MAC 综合**。
  - **无主权重原地整数更新**：NITI 直接原地更新 INT8 权重（无需 BF16/FP32 主权重），而我方 NeurIPS 稿 SFT 与第 22 篇默认 Megatron 兼容路径仍保留浮点主权重。
- **我方领先的点**：
  - **目标问题与精度/规模跨代**：我方直面现代 **4B–125B Transformer/MoE LLM**（含 RMSNorm、Softmax、SwiGLU、GQA、AdamW + Newton-Schulz、RLVR），采用细粒度块级 `E8M0`（$G=64/128$）+ 4-bit 位平面/残差切片 + Hadamard 旋转，而不是 NITI 的全层单指数 INT8 + 无动量 CNN。
  - **优化器完备性**：`OrthFisherE8M0SRAdamW` 在纯整数域实现了完整 AdamW（一/二阶矩 + 偏差修正 + 纯整数开方 + 2 步整数 NS 正交化），远超 NITI 的无动量类 RPROP 启发式。
- **本质重叠**：幂次指数共享（Block Exponentiation / E8M0）+ `int32` 累加后动态移位随机舍入压缩回低比特整数 + 消除 FPU 的硬件动机，在 Layer 0/D.1 概念层与 NITI 高度同源。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定影响**：NITI 确凿钉死了“首次提出纯整数无浮点全栈训练框架”的先驱归属，支持 `D.1 = P / U`。
- **方向 A 启示**：NITI 的 Table 2（FreePDK45nm 综合）与 Table 9（PSR 省 63% FF）对方向 A 芯片设计极有参考价值：在原生 INT4 芯片中，如果采用 NITI 式的“累加器低位自生 PSR”或极简硬件 LFSR，可大幅削减硬件随机舍入器的面积与功耗；但**必须先用真实大模型 4-bit 训练验证 PSR 在低位宽（非 INT32 累加长链）下的无偏性**，不可盲从。

---

### 论文 3：`2610.16298` — Memory-Efficient Integer-Only Training of Deep Neural Networks（Polimi, Oct 2026）

> *Hazem Hesham Yousef Shalby, Fabrizio Pittorino, Manuel Roveri. "Memory-Efficient Integer-Only Training of Deep Neural Networks." Politecnico di Milano, arXiv:2610.16298v1 (12 Oct 2026), pp. 1–19.*

#### (1) 核心问题与适用前提
- **核心问题**：打破“规模化现代网络（ResNet-101/ImageNet、MobileNetV2、ViT）低比特训练必须保留浮点主权重、浮点优化器状态或浮点非线性回退”的僵局，并同时攻克两个瓶颈：(a) GPU 端持久化 FP32 训练状态（12 bytes/param）及层间保存的 FP32/FP16 激活（占总训练显存 80–99%）导致的显存墙；(b) 无 FPU 端侧设备/存算一体硬件的零浮点在端训练门槛（p. 1–2, 7）。
- **适用前提**：面向现代视觉深度架构（ResNet、MobileNetV2、ViT），优化器限定为 **SGD with Momentum + 余弦/阶梯/Warmup LR + 权重衰减**（暂不支持 Adam/AdamW），所有持久化张量存为 INT8 尾数 + 共享 2 的幂次指数。

#### (2) 数学原理、精确公式/定理与证明深度
- **无收敛定理**，提供严谨的整数算术原语推导与累加器溢出安全上界分析（Sec. 3 & App. A–B, pp. 4–7, 12–16）：
  - **尾数-指数对表示**（Eq. 1, p. 4）：$(C, e)$ 表示 $C \cdot 2^e$，其中 $C \in [-q_{\max}, q_{\max}]^{\text{shape}}$（$q_{\max}=2^{B-1}-1=127$），$e \in \mathbb{Z}$。
  - **自适应移位压缩与无偏纯整数随机舍入**（Eqs. 2–4, 16–17, pp. 4, 12）：对 INT32 累加器 $A$，令 $m = \|A\|_\infty$，计算移位量 $S = \lceil \log_2(m/q_{\max}) \rceil$（以整数 CLZ 实现：$\hat S = \text{bit\_length}(m) - \text{bit\_length}(q_{\max}) + 1$），当 $S > 0$ 时采用纯整数无偏 SR：
    $$\mathrm{SHIFT\_ROUND}(x, S) = \left\lfloor \frac{x + U}{2^S} \right\rfloor, \qquad U \sim \mathrm{Unif}\{0, 1, \dots, 2^S - 1\},$$
    其中 $U$ 由 xorshift/PCG 纯整数 PRNG 生成（3–5 条整数移位/异或指令）。作者注脚 2（p. 4）给出关键消融：ResNet-18/CIFAR-10 去掉 SR 改确定性舍入精度从 **94.7% 骤降至 89.3%（-5.4%）**。
  - **累加器溢出安全上限**（Eq. 18, App. A, p. 12）：对于 $n$-bit 有符号累加器（$A_{\max} = 2^{n-1}-1$），$K$ 维内积与 $M$ 路对齐求和的最大合法左移扩展为：
    $$S_{\mathrm{cap}}^{\mathrm{prod}} = \left\lfloor \log_2\left(\frac{A_{\max}}{K q_{\max}^2}\right)\right\rfloor, \qquad S_{\mathrm{cap}}^{\mathrm{sum}} = \left\lfloor \log_2\left(\frac{A_{\max}}{M q_{\max}}\right)\right\rfloor.$$
  - **五大可组合纯整数原语**（Sec. 3.2 & App. B）：
    1. **Product**（Eq. 5）：INT32 累加 $y_{\mathrm{acc}} = \sum_{i=1}^K X_i W_i$，$e_{\mathrm{acc}} = e_X + e_W$，再压缩。
    2. **Sum / Merge**（Eq. 6）：对齐两个张量 $(C_1, e_1), (C_2, e_2)$（设 $e_1 \ge e_2, \Delta e = e_1 - e_2$），若 $\Delta e \le \Delta e_{\max}$ 则无损左移 $C_1$；否则对 $C_2$ 随机右移 $\Delta e$，在 INT32 相加后压缩。
    3. **Divide-by-constant**（Eqs. 7–8）：2 的幂直接 $e \leftarrow e - k$；一般常数 $D$ 预计算定点数倒数 $R[D] = \lfloor 2^{S_R}/D \rfloor$（$S_R=30$），转为整数乘+移位。
    4. **Nonlinear LUTs**（Sec. 3.2.4, App. B.1 & B.3, Tables 7–8, pp. 13–15）：利用 $(C, e)$ 在实际中仅覆盖约 $N_e \approx 30$ 个指数这一离散有界性，将 GELU 前/反向存为两张 `[30, 256]` INT8 查表（$B_G=6$），Softmax 指数存为 `LUT_exp[30, 256]`（~8 KB, $L=7$），对数存为 `LUT_log[256]`（256 B, $L_\ell=5$），行和归一化仅需每行 1 次 INT32 除法 `invZ = floor(2^30 / Z)`；交叉熵梯度精确套叠为 $\frac{1}{N}(p - \mathbf{1}_y)$，Softmax 反向雅可比直接用缓存的无符号 INT8 概率 $p$ 计算 $\partial x_i = p_i(\partial y_i - \sum_j p_j \partial y_j)$；注意力缩放 $1/\sqrt{d_h}$ 转为编译期有理移位 $r_d/2^{s_d}$（如 $d_h=64$ 时 $128/1024$ 精确无损）。BN/LN 通过 5 步纯整数流程实现，含牛顿法整数开方 $\sigma = \lfloor \sqrt{C_{\sigma^2} + \epsilon_{\mathrm{int}}} \rfloor$（App. B.2, p. 14）。
    5. **Per-Group Velocity + Reactive Rescaling 纯整数 SGD+Momentum**（Sec. 3.3, Eqs. 9–15, pp. 6–7）：将速度张量 $V$ 沿输出通道/神经元轴划分为 $N_g$ 组，每组独立维护 $(V_k, e_{V,k})$（防止大梯度通道碾压小通道导致 sub-LSB 归零，即 NITI 的失效机理）；标量超参编码为整数对 $\beta \approx \beta_{\mathrm{num}} 2^{-\beta_{\mathrm{shift}}}$（0.9 $\to$ 230/256）、$\eta^{(t)} \approx \eta^{(t)}_{\mathrm{num}} 2^{-\eta^{(t)}_{\mathrm{shift}}}$（按余弦/阶梯/warmup 预计算，Eq. 31）、$\lambda \approx \lambda_{\mathrm{num}} 2^{-\lambda_{\mathrm{shift}}}$；五步完成更新（Eqs. 11–14），最后执行 **Reactive Rescaling**（Eq. 15）：若 $\|W\|_\infty > q_{\max}$ 则随机右移防溢出，若 $0 < \|W\|_\infty < q_{\max}/4$ 则无损左移恢复动态范围利用。

#### (3) 数值格式、编码、尺度与比特开销
- **全张量持久化格式**（Table 2, p. 3）：Weights **INT8**、Gradients **INT8**、Velocity **INT8**、Saved Activations **INT8**（总持久化参数状态仅 **3 bytes/param**，相比 FP32 的 12 bytes/param 降 **4×**；激活同样降 **4×**）。
- **指数开销**：权重/激活每张量 1 个共享指数；速度张量每输出通道 1 个独立指数（Table 5, p. 9：ResNet-18 仅 4.7 KB，MobileNetV2 16.7 KB，ViT-Ti 20.5 KB，占比 $< 0.1\%$）。
- **LUT 开销**：全模型跨层共享，GELU + Softmax + Log 全部查表合计仅 **~24 KB**（Table 7–8）。
- **ViT-B 唯一特例**：激活压缩前需做 `99.99%` 分位数截断（`scale_percentile=0.9999`，App. D, p. 17）以防止单个极值离群点吃掉整张量动态范围。

#### (4) 核心算法、在线/离线开销与复杂度
- 离线预计算：常数倒数表 $R[D]$、GELU/exp/log INT8 LUT（初始化一次）、以及每个 iteration 的整数学习率表 $(\eta^{(t)}_{\mathrm{num}}, \eta^{(t)}_{\mathrm{shift}})$。
- 在线开销：每个张量压缩需扫描 $\|A\|_\infty$ + 逐元素整数 PRNG SR（作者估计 PRNG 对 $K \in [9, 4608]$ 内积开销 $<1\%$）；每行 BN/LN/Softmax 仅 1 次 INT32 除法 + 1 次整数开方（BN/LN）。
- **关键短板**：所有非线性与层边界均需重新压缩回 INT8，在深度倒残差（MobileNetV2）与 12 层 ViT-B（~72 个 INT8 压缩点，App. E, p. 19）中产生显著乘法误差累积。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **硬件/软件栈**（App. D, p. 17）：基于 **PyTorch 2.10 + CUDA 12.8 + cuDNN 9.1** 在单卡 NVIDIA A100-SXM4 (40 GB) 上实现整数流水线。
- **严重缺失——无真核速度评测！**：全文**未报告任何 wall-clock 训练时间、吞吐（samples/s）或自定义 CUDA/Triton/RTL 硬件内核评测**。Table 3 的 `Training mem. (GB)` 也并非 GPU 峰值实测，而是通过解析公式 $M_{\mathrm{train}} = b_{\mathrm{param}} P + b_{\mathrm{act}} A N$（Eq. 28, App. C, p. 17，其中激活元素数 $A$ 采自 PyTorch autograd profiling）计算得出。

#### (6) 实验规模、模型、基准与精确量化结果
- 全部结果见 Tables 3–5 & Table 11（pp. 8–9, 19）：
  - **CIFAR-10（INT8 vs FP32，括号为公式估算显存）**：
    - ResNet-18：94.7%（0.34 GB）vs FP32 95.3%（1.36 GB，**-0.6%**；Ghaffari'22 94.8% @ 1.33 GB）。
    - ResNet-34：95.1%（0.55 GB）vs FP32 95.5%（2.16 GB，**-0.4%**）。
    - MobileNetV2：91.5%（0.45 GB）vs FP32 94.7%（1.82 GB，**-3.2%**）。
    - ViT-Ti（从零训练 400 ep）：88.0%（1.90 GB）vs FP32 90.9%（7.60 GB，**-2.9%**）。
    - ViT-B（50 ep 微调）：96.1%（2.33 GB）vs FP32 99.1%（9.33 GB，**-3.0%**；Ghaffari'22 98.8% 但留 FP32 权重与浮点 Softmax）。
  - **CIFAR-100**：ResNet-18 75.5 vs 76.0%（-0.5%）；ResNet-34 76.5 vs 76.8%（-0.3%）；ResNet-50 77.1 vs 77.4%（-0.3%）。
  - **ImageNet（224×224）**：
    - ResNet-18：69.4%（1.15 GB）vs FP32 70.6%（4.61 GB，**-1.2%**）。
    - ResNet-50：76.4%（5.20 GB）vs FP32 76.7%（20.82 GB，**-0.3%**；比 FP32 ResNet-18 4.61 GB 仅多 13% 显存却高 **+5.8%** 精度）。
    - ResNet-101：**77.5%**（7.71 GB）vs FP32 77.4%（30.84 GB，**+0.1%**）。
  - **低比特扫描（ResNet-18 / CIFAR-10, 速度保持 INT8, Table 4, p. 9）**：INT8 **94.7%** $\to$ INT7 **94.1%** $\to$ INT6 **91.8%** $\to$ INT5 **83.3%** $\to$ **INT4 70.5%**（显存 0.17 GB；Ghaffari'22 在 INT4 直接发散，但本方案在 INT4 也大跌 **-24.2 pp**！）。
  - **逐组速度消融（Table 5, p. 9）**：关闭 per-group velocity 导致 ResNet-18 掉 0.9%、MobileNetV2 掉 2.2%、ViT-Ti 掉 2.7%。
  - **ViT-B 算子拆解消融（Table 11, p. 19）**：纯把 Linear 换 INT8 就造成全部 -3.2% 差距（99.1 $\to$ 95.9%），后续把 LayerNorm、GELU、Softmax 全换成整数 LUT 反而微升至 96.1%（说明误差源在每张量单指数的线性层压缩，而非非线性 LUT）。

#### (7) 对方方案的已知局限与盲区
1. **不支持自适应优化器（Adam/AdamW）**：作者在 Sec. 4 & Sec. 5 明确承认这是“最实质性的开放难题”，因为二阶矩开方、除法与偏差修正会大幅复杂化指数账本——这也是 ViT-Ti/B 掉 2.9–3.0% 的原因之一。
2. **完全未触及 LLM / 自回归语言建模**，最大模型仅 86M（ViT-B 微调）与 44.5M（ResNet-101 预训练）。
3. **INT4 崩溃**：由于采用**每张量单幂次指数**（无细粒度块尺度、无 Hadamard 旋转、无残差位平面），降到 INT4 时连 ResNet-18/CIFAR-10 都暴跌至 70.5%（-24.2%）。
4. **缺少真实系统加速与硬件实测**：无定制 CUDA/Triton 核，无训练墙钟时间，显存为理论公式估算；此外 LUT 方案在超宽动态范围或大模型高精要求下扩展性受限。

#### (8) 与我方对应方案的硬核逐维对照
- **2610.16298 碾压/领先我方的点**：
  - **真正的全流程零浮点端到端收敛基准**：在 **ImageNet ResNet-101（77.5% 反超 FP32）、ResNet-50（76.4%）及 ViT-Ti/B** 上完成了长程（90–400 epochs）零浮点、无 FP32 主权重、全部算子（含 Softmax/GELU/BN/LN/优化器）均为 INT8 的完整训练实证。相比之下，我方 `D.1` 在 `CLAIMS_VS_PRIOR_ART.md` 中仅有 40 步合成/单层测试，NeurIPS 稿的 4B SFT 仍依赖 BF16 AdamW 主优化器且未全栈去浮点。
  - **清晰的工程文档与消融规范**：无主权重 + 逐组速度指数 + 反应式重缩放（Reactive Rescaling）的设计极其干净，4× 结构性训练显存压降逻辑自洽。
- **我方领先或具备真实窄增量的点**：
  - **正好命中对方的“头号未解难题”**：我方 [`orthfisher_e8m0_adamw.py`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/orthfisher_e8m0_adamw.py) 已经写出了 **100% 纯整数持久化状态 + 纯 int64 核心步进的 AdamW + 2 步整数 Newton-Schulz**（含 31 步二分整数开方 `_int_isqrt_i64`、偏差修正、纯整数块对齐与 `E8M0` 逐块指数），直接攻克了 [2610.16298] 明确声称尚未解决的整数自适应优化器与指数账本问题！
  - **4-bit 抗崩溃与 LLM 适配**：我方采用细粒度 $G=64/128$ 块级 `E8M0` + `H128` 旋转 + 残差双片/多片 Radix-16，避免了 [2610.16298] 单张量指数在 INT4 下暴跌 24.2% 的惨剧，并直接在 Qwen3-4B（4B LLM）上完成了 SFT 与 0/4,096 零漂移 RLVR 验证。
- **本质重叠**：尾数 + 共享 2 的幂次指数 $(C, e)$（即 `E8M0`）、INT32 累加 + CLZ 自适应移位 + 纯整数无偏 SR（`SHIFT_ROUND`）以及用整数开方/定点倒数构建零浮点非线性层，与我方底层纯整数计算体系高度重叠。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定影响**：[2610.16298] 将 **“零浮点全整数现代深度网络训练（含 BN/LN/GELU/Softmax/动量）”** 彻底坐实为 `P`（已有强先驱）。我方 `D.1` 必须维持 `P / U`，但可明确提炼出与 [2610.16298] 互补的差异化切口：**（1）INT4 块级旋转/多片训练（避免其 INT4 崩溃）；（2）纯整数 AdamW + Newton-Schulz（直接解决其明确挂出的未解难题）**——前提是补齐长程 LLM 预训练实证，消除 `U` 标签。
- **方向 A 启示**：
  1. [2610.16298] 的 **Per-Group Velocity + Reactive Rescaling** 是极低开销（<0.1%）的无主权重整数更新原语，可与我方 `OrthFisherE8M0SRAdamW` 结合，测试是否能彻底砍掉主权重副本！
  2. 其 **Table 11 消融结论** 具有极高指导意义：ViT 精度损失几乎 100% 来自线性层粗粒度（每张量）压缩，而非整数非线性本身——这直接为方向 A 芯片的硬件预算分配指明重点：把芯片面积和精度冗余砸在**细粒度块级 `E8M0` + 旋转/位平面线性单元**上，非线性完全可以用极小面积（~24 KB LUT 或 Q20/Q30 整数算术）搞定。

---

### 论文 4：`2607.04422` — Full-Stack FP4（CASIA, Aug 2026）

> *Siyu Ding, Mingchuan Ma, Jiabo Tong, Xingrun Xing, Ziming Wang, Guoqi Li. "Full-Stack FP4: Stable LLM Pretraining with Quantized Projections, Optimizers, and Attention." CASIA et al., arXiv:2607.04422v2 (7 Aug 2026), pp. 1–16.*

#### (1) 核心问题与适用前提
- **核心问题**：现有 NVFP4 预训练（NVIDIA NVFP4、FP4-All-the-Way、Quartet、4/6、TetraJet-v2）几乎全部只量化 Transformer **线性投影层**，而将持久化优化器状态、优化器计算（如 Muon/Root 的 Newton-Schulz 迭代）以及训练期注意力前反向留在高精度（BF16/FP32）。论文针对四个模块迥异的数值结构，提出四套可独立启用、也可联合组合的 NVFP4 配方（p. 1–3, Table 1）。
- **适用前提**：强绑定 **NVIDIA Blackwell（SM120, 如 RTX 5090）原生 NVFP4（E2M1 + 1×16/16×16 FP8 E4M3 块尺度 + FP32 全局尺度）Tensor Core**；显式保留 **BF16 主权重**（无 FP32 主权重）、BF16 LoRA 主子空间分支及注意力中对 Softmax 敏感的 BF16 路径（`PV`, `P^T dO`, `dO V^T`）。

#### (2) 数学原理、精确公式/定理与证明深度
- **以算法推导与一阶微扰误差分析为主**（无收敛定理，含 App. A LoRA-SVD 子空间梯度推导与 App. C 注意力 $PV$/$dOV^\top$ 量化灵敏度分析，pp. 3–6, 13–14）：
  - **模块 1：LoRA-SVD 线性投影 + Cholesky-QR 子空间约束反向**（Sec. 3.2, Eqs. 1–4, App. A, pp. 3–4, 13）：
    将训练权重重参数化为可无损合并的 $W = W_{\mathrm{res}} + \beta L_2 L_1$，用 BF16 保护低秩主子空间（$r=128$ 用于 `down_proj`，$r=64$ 用于 `gate_up`/`qkv`/`out_proj`），全尺寸残差 $W_{\mathrm{res}}$ 走 NVFP4 + 4/6 缩放。反向复用已算好的 NVFP4 权重梯度 $dW = Q_{1\times 16}(dY^\top H_{16}^r) Q_{16\times 1}(H_{16}^{r\top} Q_{1\times 16}(X))$，避免额外大 GEMM，并用 Cholesky-QR 正交投影将 $dW$ 严格分离至低秩分支与残差分支：
    $$Q_{L_2} R_{L_2} = L_2,\quad Q_{L_1} R_{L_1} = L_1^\top,\qquad \Lambda = Q_{L_2}^\top dW Q_{L_1},\quad dW_{\mathrm{LoRA}} = Q_{L_2}\Lambda Q_{L_1}^\top,\quad dW_{\mathrm{res}} = dW - dW_{\mathrm{LoRA}}.$$
    每 2,048 步通过随机 SVD 重新对齐主子空间。
  - **模块 2：Quantized-State AdamW（三阶段有序预处理管道）**（Sec. 3.3, p. 5）：
    - 一阶矩 $m_t$：16 点 Hadamard 变换 $\to$ SR + 4/6 NVFP4 存储；
    - 二阶矩 $v_t$（非负重尾且在分母极度敏感）：必须严格按序执行 **(1) 开平方 $\sqrt{v_t}$ 压尾 $\to$ (2) 减去 per-256 BF16 块均值实现近似零均值中心化 $\to$ (3) 16 点 Hadamard 变换对称化能量 $\to$ NVFP4 存储**。文中解释了为何顺序不可颠倒：未中心化的非负向量做 Hadamard 会因同号项相长干涉产生更大变换域离群值；重构时逆序做逆 Hadamard、加回均值再平方。500M 单点重构消融显示完整管道将 $v_t$ 相对 L2 误差从 0.0116 降至 **0.0053（-54.3%）**，去掉任一步都会在 1B 原生状态训练中迅速发散（p. 5）。
  - **模块 3：NVFP4 Root 优化器（直接低比特 Newton-Schulz）**（Sec. 3.4, p. 6）：
    不同于 GRASP（混合精度 + 每步 SVD 子空间保护），直接使用 Root 的**长宽比自适应系数 $(a, b, c)$ + p99 离群裁剪**，以随机 Hadamard 变换 $H_{16}^r$ + RTN + 4/6 缩放直接在 NVFP4 下跑 5 步 NS 迭代：
    $$A_k = qX_k qX_k^\top,\quad B_k = b A_k + c qA_k qA_k^{16\times 1},\quad X_{k+1} = a X_k + qB_k qX_k^{16\times 1},$$
    将纯 FP4 NS 迭代相对 L2 误差从 ~10% 压降至 ~3%（Fig. 3b）。Embedding、`lm_head`、Norm、Bias、LoRA 因子与窄矩阵仍用 Q-AdamW。
  - **模块 4：混合精度可训练 FP4 注意力（Q-Attn）**（Sec. 3.5, Table 2, App. C–D, Algorithm 1, pp. 6–7, 13–15）：
    - 推导了 $PV$ 误差界 $\|\Delta O_i\| \le \|\Delta P_i\|_1 \max_j \|V_j\|$（概率尖峰下块量化易抹零尾项破坏行和=1）及 $dOV^\top$ 误差放大 $\widehat{dS}_{i,j} = dS_{i,j} + P_{i,j}\Delta dP_{i,j}$（Eq. 5, p. 14：当 $dP_{i,c}-D_i$ 很小时相对扰动极大）。
    - 因此仅将 $Q\hat K^\top$（前/反向）、$\widehat{dS}\hat K$、$\widehat{dS}^\top\hat Q$ 放在 NVFP4，将 $P\hat V$、$P^\top dO$、$dO \hat V^\top$ 保留在 BF16，同时在 HBM 中持久化复用量化视图 $(\hat Q, \hat K, \hat V)$ 以保证前反向一致并节省显存。

#### (3) 数值格式、编码、尺度与比特开销
- **线性/NS/注意力计算格式**：NVFP4（E2M1，1×16 或 16×16 块共享 FP8 E4M3 尺度 + FP32 全局尺度 + 自适应 4/6 缩放），线性层额外叠加 BF16 LoRA-SVD 参数（1B 增加 **+4.32%** 参数，3B 增加 **+3.12%** 参数，Table 9, p. 16）。
- **Q-AdamW 持久化比特开销**（Sec. 3.3 & App. E, pp. 5, 15）：
  - 主权重 + 梯度：**BF16 + BF16 = 32 bits/param**（无 FP32 主权重）；
  - 一阶矩 $m_t$：4b 载荷 + 1b（per-16 BF16 scale）= **5.0 bits/param**；
  - 二阶矩 $v_t$：4b 载荷 + 1b（per-16 BF16 scale）+ 0.0625b（per-256 BF16 mean）= **5.0625 bits/param**；
  - 总计 **42.0625 bits/param**（对比 BF16+FP32 AdamW 的 96 bits/param，省 56.2%）。

#### (4) 核心算法、在线/离线开销与复杂度
- 定期快速随机 SVD 重对齐（每 2,048 步）：$d=4096/6144$ 单次触发耗时 160.00 / 226.96 ms，均摊每步仅 **0.078 / 0.111 ms（占完整 step 0.026% / 0.018%）**，峰值额外显存仅 0.031 / 0.039 GiB（0.3%）（p. 4, 15）。
- Cholesky-QR 仅在 $r\times r$（$r\in\{64,128\}$）小矩阵上执行，且延迟到优化器步进时运行以避免梯度累积期重复计算。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实测平台**：单卡 **NVIDIA RTX 5090（Blackwell SM120）**，4 个解码器块（$d=4096/6144,\ d_{ff}=11008/13824,\ B=2,\ L=8192$，16,384 tokens），对比强基线 **full-graph `max-autotune torch.compile` + CODA 融合 BF16** 与 **NVIDIA TE 2.17（官方融合 NVFP4）**（注：SM120 此路径缺高效 SR 原语，实测时 TE 与本方法均关闭 SR，p. 8）。
- **完整单步端到端延迟与峰值显存（Table 5, p. 9）**：
  - **Root + AdamW（$d=4096$）**：BF16 760.16 ms / 12.35 GiB；TE 556.25 ms / 12.75 GiB；**Ours 303.84 ms / 9.70 GiB**（比 BF16 快 **2.50×**、比 TE 快 **1.83×**、省显存 **21.5%**）。
  - **Root + AdamW（$d=6144$）**：BF16 1750.27 ms / 18.55 GiB；TE 1343.33 ms / 19.11 GiB；**Ours 618.87 ms / 14.27 GiB**（比 BF16 快 **2.83×**、比 TE 快 **2.17×**、省显存 **23.1%**）。
  - **纯 AdamW（$d=4096 / 6144$）**：Ours **200.66 ms / 10.13 GiB** 与 **326.36 ms / 15.08 GiB**（比 BF16 快 **2.02× / 2.33×**、与 TE 持平 [-0.5% / +1.1%]、比 BF16 省显存 **37.9% / 42.5%**）。
- **单组件实测（Table 6, p. 14–15）**：
  - MLP（含未完全融合的 LoRA 反向）：比 BF16 快 **2.87× / 3.30×**（比 TE 慢 17.2% / 11.2%，预计全融合后开销 <5%）；
  - Attention：比 BF16 SDPA 快 **1.27×**，增量显存降 **51.1% / 52.9%**；
  - Root（5 步 NS）：比 BF16 快 **3.14× / 3.23×**，比 GRASP 快 **4.32× / 4.07×**，显存降 26.4% / 25.6%；
  - 独立 AdamW 更新：比 BF16 快 **1.40× / 1.41×**，显存降 **56.0% / 56.1%**。
- **跨配置等损时间估算**（Sec. 4.4, p. 9）：3B 曲线插值显示需多训练 ~7.8% tokens 达到 BF16 同等 loss，结合本地单步速度估算等损时间节省 **56.9% / 61.9%**（作者诚实声明此为跨配置推算而非实测分布式等损结果）。

#### (6) 实验规模、模型、基准与精确量化结果
- **1B / 20B tokens 模块消融（Table 3, p. 7）**（所有块全部量化，无保留 BF16 块）：
  - AdamW 基线：BF16 **2.6415**；NVFP4 4/6 **2.6785（+1.40%）**；4/6 + plain LoRA 2.6711（+1.12%）；**4/6 + LoRA-SVD 2.6575（+0.61%）**；4/6 + Q-AdamW 2.6674（+0.98%）；4/6 + Q-Attn 2.6539（+0.47%）；Full-Stack w/o Root **2.6563（+0.56%）**。
  - Root + AdamW 基线：BF16 + Root **2.4819** vs Full-Stack FP4 **2.4973（+0.62%）**。
- **3B / 64B tokens 完整预训练（Nemotron-CC v2, 1M batch, SwiGLU+GQA, 24 层 d=3072, Sec. 4.3, Fig. 5, Table 4, pp. 7–8, 16）**：
  - 最终训练 Loss：BF16 **2.267** vs Full-Stack FP4 **2.286**（相对差距仅 **+0.838%**）。
  - 零样本评测（Table 4, max_length=2048）：平均 PPL（Wiki + LAMBADA）BF16 26.675 vs Full-Stack FP4 **26.665**（略优）；5 项零样本准确率均值（ARC-E/ARC-C/HellaSwag/LAMBADA/PIQA）BF16 **49.864%** vs Full-Stack FP4 **49.764%**（仅差 **-0.10 pp**，各项波动在 0.03–0.16 pp）。

#### (7) 对方方案的已知局限与盲区
1. **严重依赖浮点生态与特定 GPU**：强绑定 Blackwell NVFP4，无法迁移至 MXFP4（作者在 Sec. 6 明确声明“do not establish transfer to MXFP4”）或无 FPU 整数硬件；仍保留 BF16 主权重、BF16 LoRA 分支、BF16 块尺度/块均值、FP32 累加与 BF16 `PV`/`dOV^T` 注意力路径。
2. **模拟训练与真核测试解耦**：3B/64B-token 预训练实际是在 A800 集群上用**假量化模拟**跑完的（4 节点 vs BF16 2 节点，Sec. 4.1, p. 6），而 RTX 5090 真核测试仅跑了 4 个解码器块且**关闭了 SR**——尚未在 Blackwell 真机上跑完带 SR 的端到端分布式大模型预训练。
3. **非确定性与结合律缺失**：浮点累加与混合精度路径完全不具备跨 batch/并行切分的逐比特确定性，未涉及 RLVR 训推漂移问题。
4. **规模上限 3B / 64B tokens**，LoRA 反向核与 Q-Attn（缺 FA-4 流水优化）尚未完全融合。

#### (8) 与我方对应方案的硬核逐维对照
- **Full-Stack FP4 碾压/领先我方的点**：
  - **预训练规模与实验说服力代差**：在现代 SwiGLU+GQA 3B LLM 上完整预训练 **64B tokens**（loss 差 0.838%，零样本准确率差 0.10 pp），并在 RTX 5090 真机拿到 **2.50–2.83× 真实全步提速**（包括 Root 5 步 NS 提速 3.14–3.23×）。对比之下，我方 NeurIPS 稿从零预训练仅 201M / 4.10M tokens（相差 **15,600× token 量**！），125B MoE 仅 20 步 SFT，`D.1/D.2` 在账本里仍挂着 40 步合成实验，**在“现代大模型全栈低比特预训练”这一维度被对方全面碾压**。
  - **覆盖完整度**：对方把 4-bit 扩展到了 AdamW 二阶矩（5.0625 b/param）与直接低比特 NS 迭代计算本身；我方 `OrthFisherE8M0SRAdamW` 的持久化状态仍为 8-bit 载荷（`m_q: int8`, `v_q: uint8`，共 2.03 B/param 状态 + 外部权重/梯度），且纯整数 2 步 NS 用的是 `int64` 矩阵乘（`triton_int64_bmm`），算力效率远低于对方 NVFP4 Tensor Core。
- **我方领先或具备真实窄增量的点**：
  - **真正的零浮点持久化与硬件普适性**：我方不绑定 Blackwell FP4 Tensor Core，用 `INT4/INT8 + E8M0` 通用整数原语即可运行，且 `OrthFisherE8M0SRAdamW` 在持久化状态和核心步进上均实现了 **0 浮点比特**（对比 Full-Stack FP4 依赖 BF16 主权重、BF16 scales/means、BF16 LoRA、BF16 `PV`/`dOV^T`）。
  - **精确结合律与严格因果评测方法论**：我方提供了 Full-Stack FP4 完全空白的 **4-stage post-softmax GRPO 零漂移（0/4,096）**、**精确 Realized-Max SR/RTN 理论解析（Theorem 1）** 以及 **Native vs Iso 评测混淆诊断 + 严格因果 per-token/滞后掩码审计（0/512 flips）**。
- **本质重叠**：
  - 对二阶矩先开平方再存储（我方 `sqrt_v_q` vs 对方 stage-1 square root）；
  - 将 Newton-Schulz 正交化与低比特优化器状态结合（我方 `OrthFisherE8M0SRAdamW` vs 对方 `Q-Root + Q-AdamW`）；
  - 4-bit 投影辅以高精度保护支路（我方 Hot 12.5% 2-slice 残差 INT4 vs 对方低秩 BF16 LoRA-SVD）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定影响**：
  - 必须将 `[2607.04422]` 同时增补进 **`D.2`（低比特正交优化器与 AdamW 压缩）** 的核心先驱栏！对方不仅做了 4-bit AdamW 状态（5.0625 b/param），还把 5 步 Newton-Schulz 本身压到了 NVFP4 并在 3B/64B tokens 跑通，使我方 `D.2` 在“低比特正交优化器”维度上的 `P / U` 处境更严峻。
  - `D.1` 维持 `P / U`，并明确标注：在通用商用 GPU（Blackwell）上，Full-Stack FP4 已是全栈 4-bit 训练的性能与规模基准，我方不能在 FP4 硬件赛道上与其拼速度，而必须紧扣**无 FPU 原生整数芯片 + 精确结合律 + E8M0 零下溢**的独特赛道。
- **方向 A 启示**：
  1. **直接借鉴 Q-AdamW 的“$\sqrt{v} \to \text{Tile-Mean 减均值} \to H_{16}$ 旋转”有序三步**：我方当前 `OrthFisherE8M0SRAdamW` 仅做了第 (1) 步（存 $\sqrt{v}$ 到 `uint8`），若引入整数块均值中心化 + `H16` 整数哈达玛变换，有望把持久化优化器状态从 `int8/uint8` 进一步压进 **纯 INT4 位平面（~4.5–5.0 b/param）** 且不丢精度！
  2. **借鉴 Q-Root 的长宽比自适应 NS 系数 + p99 裁剪**：我方 `newton_schulz_orthogonalize_pure_int` 目前仅做固定系数 $1.5 X - 0.5 X^3$ 2 步 `int64` 迭代；引入长宽比系数后可在纯整数 **INT4/INT8（或 2-slice Radix-16）** 矩阵乘上直接跑 NS，避免 `int64` 矩阵乘的算力瓶颈，直接对接方向 A 的单一 INT4 脉动阵列！
  3. **警惕注意力的 $PV$ 与 $dOV^\top$ 灵敏度**：App. C 严格证明了为何 1-slice 4-bit 无法直接用于 $PV$ 和 $dOV^\top$——在方向 A 原生 INT4 芯片中，应天然利用我们的 **渐进多片（2-slice / 3-slice Radix-16）** 能力动态给 $PV$ 与 $dOV^\top$ 分配 2–3 片（8–12 bit），既不退回 BF16 FPU，又彻底规避 1-slice 概率分布畸变。

---

### 论文 5：`2612.18371` — DUET（Hanyang Univ., Dec 2026）

> *Seung-gyeom Kim, Sukmin Yun. "Discrete Weight Updates for Extreme Low-Bit Training without Master Weights." Hanyang University, arXiv:2612.18371v1 (11 Dec 2026), pp. 1–26.*

#### (1) 核心问题与适用前提
- **核心问题**：极低比特（Binary 1-bit、Ternary 1.58-bit、2-bit）模型在推理时极省显存，但传统 QAT（STE）必须维护 FP32 主权重，导致训练显存与全精度相当；而现有无主权重随机舍入方案（如 DQT、ECO）在极低比特大网格间距 $\delta$ 下会产生极高的舍入方差 $\sum (\delta|\Delta w_i| - \Delta w_i^2)$，该二阶方差惩罚项甚至可能超过目标连续更新带来的损失下降，导致期望损失反升（Sec. 2.2, p. 5）。此外，ECO 依赖高精度动量累积误差补偿，一旦压缩优化器状态即剧烈掉点（-7.1 pp, Table 3）。
- **适用前提**：面向无全精度主权重的极低比特权重训练（1-bit、1.58-bit 三值、2-bit），支持从零预训练、QAT 与大规模 SFT；默认**激活与前反向计算仍在 BF16**（附录 B.1 Table 13 额外测试了 A8/A4），量化组尺度 $\alpha$（$N_g=128$）与嵌入/路由/输出头等连续参数仍用 AdamW 更新。

#### (2) 数学原理、精确公式/定理与证明深度
- **本单元理论最严密的一篇**：在 Appendix C（pp. 23–26）给出完整的 **Assumptions C.1–C.3 + Lemmas C.4–C.8** 严格数学证明：
  - **独立 SR 的期望平方误差与期望损失惩罚**（Lemmas C.4–C.5, Eqs. 4–5, 21–28）：对满足 $0 < |\Delta w_i| \le \delta$ 且不越界的合格坐标，独立 SR（$p_i^{\mathrm{SR}} = |\Delta w_i|/\delta$）满足无偏性 $\mathbb{E}_{\mathrm{SR}}[\Delta \hat w_i] = \Delta w_i$，但其方差惩罚为：
    $$\mathbb{E}_{\mathrm{SR}}\|\Delta \hat W - \Delta W\|_2^2 = \sum_{i=1}^n \left(\delta|\Delta w_i| - (\Delta w_i)^2\right), \qquad \mathbb{E}_{\mathrm{SR}}[\mathcal{L}(\hat W + \Delta \hat W)] - \mathcal{L}(\hat W + \Delta W) \approx \frac{1}{2}\sum_{i=1}^n H_{ii}|\Delta w_i|(\delta - |\Delta w_i|) \ge 0.$$
  - **DUET 最优跃迁分配（放松逐坐标无偏，保持 $\ell_1$ 总跃迁量无偏并最小化 MSE）**（Sec. 3.1, Eqs. 6–11, Lemma C.6）：
    1. 沿每个输出通道（权重矩阵一行）计算期望跃迁总数 $K = \sum_{i=1}^n s_i = \|\Delta W\|_1 / \delta$（$s_i = |\Delta w_i|/\delta$），对其做**单次标量随机舍入**得整数跃迁预算：
       $$\hat K = k + \mathrm{Bernoulli}(\rho), \qquad k = \lfloor K \rfloor,\ \rho = K - k,$$
       严格保证 $\mathbb{E}[\|\Delta \hat W\|_1] = \delta K = \|\Delta W\|_1$，且跃迁数方差 $\rho(1-\rho) \le 1/4$ 与通道宽度 $n$ 无关。
    2. 在预算约束 $\sum_{i=1}^n p_i = K,\ p_i \in [0, 1]$ 下，由 Lemma C.6（Eqs. 9, 29）：
       $$\mathbb{E}_{\mathrm{DUET}}\|\Delta \hat W - \Delta W\|_2^2 = \delta^2 K + \|\Delta W\|_2^2 - 2\delta \sum_{i=1}^n |\Delta w_i| p_i.$$
       最小化 MSE 等价于最大化 $\sum_i |\Delta w_i| p_i$，其**全局精确最优解**即按 $|\Delta w_i|$ 降序取 Top-$\hat K$：$I_i = \mathbf{1}\{i \in \mathrm{TopK}(s, \hat K)\}$，选中权重向目标方向移动一格 $\Delta \hat w_i = \delta \mathrm{sign}(\Delta w_i) I_i$。
  - **对 SR 的严格理论支配（Lemmas C.7 & C.8, Eqs. 14–15, 32–42）**：
    - **Lemma C.7（MSE 支配）**：
      $$\mathbb{E}_{\mathrm{DUET}}\|\Delta \hat W - \Delta W\|_2^2 - \mathbb{E}_{\mathrm{SR}}\|\Delta \hat W - \Delta W\|_2^2 = -2\delta \sum_{i=1}^n |\Delta w_i|(p_i^{\mathrm{DUET}} - p_i^{\mathrm{SR}}) \le 0.$$
    - **Lemma C.8（二阶泰勒期望损失支配）**：在 $H = \nabla^2\mathcal{L}(\hat W) = h I_n\ (h\ge 0)$、$\Delta W = -\eta \nabla\mathcal{L}(\hat W)$ 下，两者二阶项 $\frac{1}{2}h\delta^2 K$ 完全抵消，于是：
      $$\mathbb{E}_{\mathrm{DUET}}[\mathcal{L}(\hat W + \Delta \hat W)] - \mathbb{E}_{\mathrm{SR}}[\mathcal{L}(\hat W + \Delta \hat W)] = \frac{\mathbb{E}_{\mathrm{DUET}}\|\Delta \hat W - \Delta W\|_2^2 - \mathbb{E}_{\mathrm{SR}}\|\Delta \hat W - \Delta W\|_2^2}{2\eta} \le 0.$$
  - **跃迁后一阶动量清零**（Eq. 12, p. 6）：$m = (1 - I) \odot m^-$，防止跃迁前残留动量反复推挤权重堆积到 $\pm 1$（Fig. 6b：开启后 0 权重占比保持 29%，关闭则崩塌至 10%，且 30M loss 从 3.6191 降至 3.5176, Table 8）。
  - **大动量平滑与尺度 LR 均衡**（App. A.1, Eqs. 16–17, p. 18）：将 $1-\beta_i$ 缩小 100×（默认 $\beta_1=0.999, \beta_2=0.9998/0.9999$，Table 11 消融证实 div=100 最优），并与 LR 调度耦合；量化尺度 $\alpha$ 学习率按 $\eta_t^\alpha = \frac{\kappa}{\sqrt{N_g}}\eta_t^\theta,\ \lambda_\alpha = \frac{\sqrt{N_g}}{\kappa}\lambda_\theta$ 平衡相对更新速率。

#### (3) 数值格式、编码、尺度与比特开销
- **权重**：三值 $\{-1,0,+1\}$（1.58-bit）或二值 $\{-1/2, +1/2\}$（1-bit）或 2-bit，每 $N_g=128$ 输入通道 1 个可学习浮点尺度 $\alpha$。**彻底无 FP32/BF16 主权重**（235B 模型在 4×H200 上每卡权重仅占 **13.2 GiB**，对比 STE 的 218.5 GiB 省 **16.6×**，Table 14, p. 22）。
- **压缩优化器状态**（Sec. 3.2, p. 7）：
  - 一阶矩 $m$：block-32 **MXINT8** + SR，占 **8.25 bits/weight**（Table 7 消融表明 MXINT4 会使 30M loss 从 3.5366 暴涨至 4.0893，故停在 MXINT8）；
  - 二阶矩 $v$：Adafactor 风格的 **FP32 行/列统计量**，仅占 $32/O + 32/D$ bits/weight；
  - 梯度存储：**0.0 GiB** 独立权重梯度缓冲——沿用 AdamA/AdaGC 层级裁剪直接把梯度累加进优化器状态（Eq. 13，跨卡二阶矩近似忽略交叉项）。

#### (4) 核心算法、在线/离线开销与复杂度
- 每步更新：对每输出通道计算 $s = |\Delta W|/\delta$、求和得 $K$、标量 SR 得 $\hat K$、执行行级 `TopK`、原地更新离散码并清零选中位置的 $m$。
- **跃迁稀疏性惊人**（Fig. 6a, p. 21）：30M 模型前 11,400 步平均每权重仅发生 **2.5 次跃迁**，比 STE（43.1 次）少 **17×**、比 DQT（36.7 次）少 **15×**、比 ECO（138.0 次）少 **55×**，极大抑制了阈值震荡。
- 端到端单 epoch 训练速度（4×H200, Table 15, p. 22–23）：Qwen3-8B/14B/32B/30B-A3B 上 DUET 耗时 **31m / 50m / 1h48m / 1h05m**，仅比 STE（28m / 47m / 1h42m / 1h04m）慢 1–6 分钟，且**快于 ECO**（33m / 54m / 1h58m / 1h14m）；Qwen3-235B-A22B 在 4×H200 上 **4h43m** 跑完 1 epoch（STE 与 ECO FP32 均 OOM）。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- 基于 **4×NVIDIA H200 + ZeRO-3 + Activation Checkpointing + BF16 计算** 实现，未编写自定义极低比特 GEMM 计算核（核心贡献在显存压缩与离散更新算法）。
- **单卡峰值显存实测（4×H200, Tables 14 & 16, pp. 22–23）**：
  - Qwen3-8B：STE 36.0 GiB $\to$ DUET **11.1 GiB（3.2× ↓）**；
  - Qwen3-14B：STE 62.6 GiB $\to$ DUET **16.1 GiB（3.9× ↓）**；
  - Qwen3-30B-A3B：STE 119.7 GiB $\to$ DUET **23.4 GiB（5.1× ↓）**；
  - Qwen3-32B：STE 136.7 GiB $\to$ DUET **26.0 GiB（5.3× ↓）**；
  - **Qwen3-235B-A22B**：STE 估算 ~908 GiB / ECO FP32 估算 ~703 GiB $\to$ **DUET 实测 102.9 GiB（8.8× ↓）**（权重 13.2 + 优化器 59.5 + 梯度 0.0 + 激活 7.4 + 其他 22.8 GiB）。

#### (6) 实验规模、模型、基准与精确量化结果
- **大规模三值 SFT（Commonsense170K, 8 项零样本基准均值，Tables 1–2, pp. 8–9）**：
  - Qwen3-8B：STE 82.70% / ECO 82.69% vs **DUET 83.43%**；
  - Qwen3-14B：STE 86.31% / ECO 84.85% vs **DUET 86.84%**；
  - Qwen3-32B：STE 89.80% / ECO 88.70% vs **DUET 89.92%**；
  - Qwen3-30B-A3B：STE 86.16% / ECO 85.88% vs **DUET 86.03%**；
  - **Qwen3-235B-A22B（压缩优化器）**：ECO 89.87% vs **DUET 90.15%**（从 CAT-Q 64.55% 拉升 +25.60 pp）。
- **Llama-3.2-1B 三值 QAT（10B tokens Ultra-FineWeb, 5 基准均值，Table 3, p. 10）**：
  - 全精度优化器：BF16 55.8% / STE 52.7% / DQT 41.3% / ECO 49.7% vs **DUET 52.0%**；
  - **压缩优化器**：ECO 暴跌 -7.1 pp 至 42.6%，而 **DUET 稳稳保持 52.0%（0.0 pp 损失）**！
- **从零预训练缩放（C4, 100$N$ tokens，Tables 4–6 & Table 10, pp. 11–12, 20）**：
  - 30M/50M/100M/200M 三值 Llama Val Loss：**DUET 3.4939 / 3.3315 / 3.1391 / 2.9821**，全尺度击败 STE（3.5479 / 3.4022 / 3.2038 / 3.0401）、ECO（3.6129–3.0737）与 DQT（3.9986–3.7290）。
  - 30M–200M 二值（1-bit）Llama：DUET 200M **3.0646（PPL 21.43）** 击败 STE（3.1596 / 23.56）。
  - 30M 2-bit Llama（Table 10）：DUET **3.4617** 击败 STE 3.4857、ECO 3.5417。
  - **Gemma-1B 三值从零预训练（20B C4 tokens, Table 6, p. 12）**：DUET Val Loss **2.992（PPL 19.93）** 击败 STE（3.028 / 20.66）、ECO（3.105 / 22.32）与 DQT（3.640 / 38.11）。
- **低比特激活压力测试（30M 三值, Table 13, p. 21）**：A16（DUET 3.4939 vs STE 3.5479）与 A8（3.5231 vs 3.5558）DUET 占优，但 **A4 时 DUET 退化至 3.7328，略差于 STE 3.7197**。

#### (7) 对方方案的已知局限与盲区
1. **非纯整数计算，激活与梯度计算留在 BF16**：仅解决“权重无主副本 + 离散更新”，前反向 GEMM、注意力、Norm 与 Adafactor 行列 $v$ 均为 BF16/FP32，且在 **A4（4-bit 激活）下失去对 STE 的优势**（Table 13）——因为低比特激活噪声污染梯度排序，削弱了 TopK 选择的可靠性。
2. **偏置性与非各向同性 Hessian 边界**：Lemma C.8 假设 $H = h I_n$（各向同性 Hessian）且忽略跨步偏差累积；DUET 放弃了逐坐标无偏性（弱梯度小坐标长期被 TopK 截断为 0），作者通过大 $\beta_1=0.999$ 累积缓解，但在极细粒度 4-bit/8-bit 多级网格上的收益会随 $\delta$ 变小而衰减（Table 10 已显露：2-bit 相对 ECO 优势 0.080 < 1.58-bit 0.119 < 1-bit 0.173）。
3. **SFT 依赖冻结 Embedding/Output Head 及 PTQ 初始点（CAT-Q）**，且 1B 从零预训练（Table 6）使用的是**未压缩 FP32 优化器状态**（未在 1B 20B-token 预训练中同时开启压缩优化器）。
4. **硬件加速缺失**：没有加速前反向矩阵乘的自定义低比特核，单步速度仍略慢于 STE（主要赢在单机可训超大模型的显存门槛）。

#### (8) 与我方对应方案的硬核逐维对照
- **DUET 碾压/领先我方的点**：
  - **无主权重离散更新的理论与工程双重标杆**：DUET 的 Lemmas C.4–C.8 证明简洁有力，且把无主权重训练做到了 **Qwen3-235B-A22B（4×H200, 102.9 GiB/GPU）SFT** 与 **Gemma-1B（20B tokens）从零预训练**，并验证了对 MXINT8 一阶矩的极强鲁棒性。我方第 22 篇仅在文末一句话提及 `UCMC-Ω v2` 走通无主权重路径但无公开归档、无理论分析、无对比 STE/ECO 基准；NeurIPS 稿则完全依赖 BF16 主权重。
  - **极低比特（1/1.58/2-bit）显存压榨**：8.8× 总显存降幅与 16.6× 权重显存降幅，远超我方当前 3.94× 优化器压缩。
- **我方领先或具备真实窄增量的点**：
  - **激活与全栈低比特计算覆盖**：DUET 是“低比特权重 + BF16 计算”，在 A4 激活下已经出现相对 STE 反转（Table 13）；我方研究的是 **W4A4G4（全激活/权重/梯度 4-bit）+ 零浮点优化器算术 + 零漂移整数累加** 的全栈计算降比特，而非仅压缩权重存储。
  - **优化器纯整数化深度**：DUET 的二阶矩 $v$ 仍用 FP32 行列因子，且重建 $\Delta W$、TopK 排序与尺度更新全在浮点执行；我方 `OrthFisherE8M0SRAdamW` 已实现持久化与核心步进全 `int64` 零浮点。
- **本质重叠**：都在试图消除训练期 FP32 主权重与 FP32 优化器状态的显存墙，并均使用块级 INT8 + SR（MXINT8 vs E8M0 INT8）存储一阶动量。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定影响**：DUET 彻底封死了“无主权重离散更新仅靠独立 SR 即可解决低比特训练”的简单叙事，应继续保留在 `D.1` 先驱栏，并在说明中注明：**若我方未来在纯整数芯片上做无主权重 INT4 权重原地更新，必须直接对标 DUET（TopK 预算分配 + 动量清零）而非仅对标朴素 SR**。
- **方向 A 启示**：
  1. **把 DUET 的“$\ell_1$ 跃迁预算 + 行级 TopK + 动量清零”迁移到纯整数无主权重 INT4 更新！** 过去我们一直默认无主权重更新必须逐元素做 SR（会产生大方差，且在 4-bit 网格间距较大时同样会引发权重震荡）。DUET 证明了“预算标量 SR + TopK 分配”不仅 MSE 严格不高于 SR，而且对 **MXINT8/E8M0 量化动量误差极度不敏感**（因只看相对排序），并且每权重跃迁次数减少 17–55×（大幅降低片外权重写回带宽与存算一体器件擦写寿命损耗！）。
  2. **需攻克 DUET 在 A4 激活下退化的耦合问题**：结合我方的 `H128` 旋转 + 残差双片（改善 A4 梯度信噪比），有望让 “DUET 离散更新 + AllINT4 激活/梯度计算 + 纯整数 `E8M0` 优化器” 形成真正无主权重、零浮点的下一代原生整数训练闭环——这是一个极具发表价值的硬核理论与系统交叉课题！

---

## 二、对 `CLAIMS_VS_PRIOR_ART.md` 的判定修正清单

基于本单元 5 篇全文精读与我方 4 份代码/文档核对，提出以下 **4 条精确修正建议**：

| 条目 | 原判定 | 建议修正后判定 | 具体修正理由与边界补充（零吹捧、实事求是） |
| :--- | :---: | :---: | :--- |
| **D.1**（纯整数全栈训练） | `P / U` | **维持 `P / U`（大幅收紧边界并补齐对标）** | ① **INT8 全流程零浮点训练**已由 NITI [2009.13108] 与 Shalby et al. [2610.16298]（ResNet-101/ImageNet 77.5%、ViT-Ti/B）正面覆盖；② **INT8 数据流真核加速**由 Jetfire [2403.12422]（RTX 4090 1.42× 加速、GPT2-Large 774M）领先；③ **全栈 4-bit LLM 预训练**由 Full-Stack FP4 [2607.04422]（3B/64B tokens、RTX 5090 2.50–2.83× 加速）形成规模与速度代差；④ **无主权重离散更新**由 DUET [2612.18371]（Qwen3-235B 4×H200、Gemma-1B 20B tokens、TopK 理论支配 SR）树立标杆。我方文档（第 22 篇 20 步 125B vs 账本 40 步合成 vs NeurIPS 稿 4.10M tokens 201M 预训练）证据割裂且均缺长程（$\ge 10\text{B}$ tokens）纯整数真核闭环。 |
| **D.2**（`OrthFisherE8M0SRAdamW`） | `P / U` | **维持 `P / U`（增补 [2607.04422] & [2610.16298] 边界，修正文档与代码脱节）** | ① 必须将 **Full-Stack FP4 [2607.04422]** 增补至 D.2 先驱列（其 Q-AdamW 已达 5.0625 b/param，Q-Root 已把 5 步 NS 直接压至 NVFP4 并在 3B/64B tokens 验证、提速 3.14–3.23×）；② **明确标出我方真实窄增量**：[2610.16298] 将“纯整数自适应优化器（AdamW）”明确列为最大未解开放问题，而我方 `orthfisher_e8m0_adamw.py` 已实现**持久化状态零浮点 + 核心步进（EMA/isqrt/SR/2-step NS）全 `int64` 零浮点**（同时需同步更新第 22 篇文档中过时的“参考实现 `.step()` 走 float32”表述）；③ 撤除“40 步合成快 21.1% / 20 步 125B 低 4.9%”类超短程收敛宣称，待补齐 $\ge 10\text{B}$ tokens 长程预训练实证后再重评。 |
| **D.3**（NeurIPS 统一评测与零漂移 RLVR 稿） | `P` | **维持 `P`，补充两项细分实证窄增量注解** | 核心低比特训练与确定性 RL 范式虽属 `P`，但精读对照本单元 5 篇后确认：上述 5 篇均未覆盖 **(a) 同冻结权重跨 4 格式交叉评测揭示 Native-vs-Iso 策略混淆与严格因果 per-token/滞后 EMA 掩码（0/512 flips）**，以及 **(b) 4-stage `torch.multinomial` 全栈整数结合律 GRPO 审计（0/4,096 逐比特零漂移，对比 $B=1$ BF16 仍留 99.8% 缓存漂移）**；同时须诚实保留其 $5.35$–$6.02\times$ SFT 模拟慢速、$8.7\times/34.3\times$ RL 模拟慢速与 6.10% post-top-p 无限 KL 边界。 |
| **文档一致性审计项** | 未标注 | **新增内审预警** | 第 22 篇宣称的 64 卡 125B 20 步训练（含 11.5% 反向 `dW` BF16 遗留）与 `UCMC-Ω v2` 64.77B 零回退结果，在主仓公开可复现脚本与 `CLAIMS_VS_PRIOR_ART.md` 中缺乏对齐索引；在对外发文或融资/评审前必须统一单一事实口径。 |

---

## 三、全单元横向对比总表（我方方案 + 5 篇先驱 × 核心维度）

| 维度 | **我方方案（AllINT4 栈：`main.tex` + `orthfisher_e8m0_adamw.py`）** | **Jetfire** (`2403.12422`, ICML'24) | **NITI** (`2009.13108`, TPDS'22) | **Shalby et al.** (`2610.16298`, Oct'26) | **Full-Stack FP4** (`2607.04422`, Aug'26) | **DUET** (`2612.18371`, Dec'26) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心定位** | 4-bit 残差/位平面 SFT 统一评测 + 零漂移整数 RLVR + 纯整数 E8M0 AdamW/NS | INT8 数据流 + 2D 块量化通用 GPU Transformer 预训练加速 | 首个 100% 零浮点纯整数 CNN 端到端训练框架 | 首个扩展至 ImageNet ResNet-101 & ViT 的全 INT8 零浮点训练 | 投影/AdamW/Root/Attention 四栈模块化 NVFP4 LLM 预训练 | 无全精度主权重的极低比特（1/1.58/2-bit）离散权重更新 |
| **权重 / 激活 / 梯度格式** | SFT: 4.57b 残差 INT4（热 2 片+冷 FWHT128 1 片）; RLVR: 8b body/KV + 12b head Radix-16 | INT8 / INT8 / INT8（2D $32\times 32$ 块 FP16 尺度，8.016 b） | INT8 / INT8 / $\le 5$b（每层单 `int8` 指数，$s_w$ 固定） | INT8 / INT8 / INT8（每张量单幂次指数；INT4 时崩至 70.5%） | NVFP4 E2M1（4/6 自适应 E4M3 尺度）+ BF16 LoRA-SVD（+3.1% 参数） | 1/1.58/2-bit 权重（$N_g=128$ 浮点尺度）+ **BF16 激活与计算**（A4 退化） |
| **是否需要浮点主权重** | SFT/默认路径：**是（BF16）**；UCMC v2 称无但缺公开基准 | **是（FP32）** | **否**（原地更新 INT8 权重） | **否**（原地更新 INT8 + Reactive Rescaling） | **是（BF16 主权重，去 FP32）** | **否**（直接离散跃迁，权重显存省 16.6×） |
| **优化器与状态精度** | SFT 稿：BF16 AdamW；开源核：`OrthFisherE8M0SRAdamW`（`int8` $m$ + `uint8` $\sqrt{v}$ + `int8` E8M0，核心全 `int64` 零浮点 + 2 步整数 NS） | 标准浮点 AdamW（未压缩） | 无动量类 RPROP 移位启发式（纯整数，无 LR schedule） | 纯整数 SGD + Momentum（逐输出通道指数 `int8` $V_k$，余弦/阶梯 LR；**无 AdamW**） | Q-AdamW（NVFP4 $m$ 5b + $\sqrt{v}$/去均值/H16 5.0625b）+ Q-Root（直跑 5 步 NVFP4 NS） | MXINT8 $m$（8.25b）+ Adafactor FP32 行列 $v$ + 直接梯度累加（0 梯度缓冲） |
| **非线性 & 注意力精度** | SFT: BF16 Attn/Norm；RLVR: Q20 `int64` RMSNorm + Q30 Softmax + 8b KV（0 漂移） | 非线性 Triton 融合 INT8 I/O（内部 FP32）；FlashAttention 留 FP16 | 纯整数泰勒+移位近似 Cross-Entropy（无 BN/LN/Attn） | 全部纯整数：~24 KB INT8 LUT（GELU/exp/log）+ 整数牛顿开方 BN/LN + 整数 Softmax/Attn | Q-Attn 混合：$QK^\top, dSK, dS^\top Q$ 走 NVFP4；$PV, P^\top dO, dOV^\top$ 留 BF16 | 全留 BF16（无低比特注意力/非线性改动） |
| **零浮点严格度** | 核代码（优化器+RLVR 前向）高，但**完整大模型训练闭环仍含浮点反向/主权重** | 低（仅 GEMM 与数据流 INT8，累加/尺度/主权重/优化器/Attn 均浮点） | **极高（100% 零浮点，含首尾层与 Loss）** | **极高（100% 零浮点，含 BN/LN/GELU/Softmax/动量）** | 低（绑定 NVFP4 + 大量 BF16 路径与 FP32 累加） | 低（仅权重离散 + 一阶矩 MXINT8，计算与 $v$ 均为浮点） |
| **精确结合律 / 零漂移** | **强（Theorem 2 + 4-stage GRPO 0/4,096 逐比特零漂移）** | 无（FP32 跨块累加） | 有潜力（INT32 累加），未审计确定性 | 有潜力（INT32 累加），未审计确定性 | 无（浮点累加与混合精度） | 无（BF16 计算） |
| **理论深度** | Theorem 1（Realized-Max SR/RTN 精确积分）+ Prop 1（KKT）+ Theorem 2（分裂条件阿贝尔确定性） | 无形式化定理（算法复杂度分析 Table 3） | 无形式化定理（工程数值近似） | 累加器溢出安全上界 Eq. 18（无收敛定理） | App. A 子空间投影推导 + App. C $PV$/$dOV^\top$ 一阶微扰分析 | **强**：Assumptions C.1–C.3 + Lemmas C.4–C.8（严格证明 TopK 在 MSE 与二阶期望损失上支配 SR） |
| **硬件/核实现与真实速度** | SFT 假量化慢 **5.35–6.02×**；RLVR 慢 **8.7×/34.3×**；单层 8B 真核 0.98×（缺完整端到端加速闭环） | **强**：CUDA 线性 + Triton 非线性，RTX 4090 端到端 **1.42× 加速**、**1.49× 显存省** | **强**：GPU INT8 TC 反向核（最高 8.75×）+ Alveo U280 FPGA 12.1× 低延迟 + 45nm ASIC 省 2.2–4.3× 面积 | **弱**：仅 PyTorch 模拟，**无定制核、无训练时间**；显存为解析公式估算（结构性 4× ↓） | **强**：RTX 5090 4 块实测 **2.50–2.83× 提速**（vs `torch.compile` BF16）、AdamW 显存省 **37.9–42.5%** | 中：4×H200 ZeRO-3 实测显存降 **3.2–8.8×**（235B 仅 102.9 GiB/GPU），速度略慢 STE 1–6 min |
| **最大实验规模与代表精度** | Qwen3-4B 400 步 SFT（GSM8K/BBH/OOD）；201M 预训练仅 4.10M tokens；125B 仅 20 步内部实测 | GPT2-Large 774M（120k 步，GLUE 82.94 vs FP 83.01）；DeiT/Swin/ViT-L ImageNet | AlexNet 62.4M ImageNet（48.3% vs 49.0%）；VGG-9 CIFAR-10（91.8%） | ResNet-101 ImageNet（77.5% vs 77.4%）；ResNet-50（76.4% @ 5.2 GB）；ViT-B C10（96.1% vs 99.1%） | **3B LLM 64B tokens 预训练**（Loss 2.286 vs BF16 2.267, +0.838%；零样本 Acc -0.10 pp） | **Qwen3-235B-A22B SFT**（90.15%）；Llama-3.2-1B 10B QAT（52.0%）；**Gemma-1B 20B 从零预训练**（2.992 胜 STE 3.028） |

---

## 四、对方向 A（下一代原生整数芯片与理论发文）的 4 条硬核可执行建议

1. **锁定独一无二的交叉缺口——“零浮点全栈 4-bit 原生整数训练闭环”**：
   通过本单元 5 篇全景扫描可见，当前学术界存在一条清晰的**无人区**：
   - 做到 100% 零浮点的（NITI、[2610.16298]）**卡死在 INT8 + SGD + 视觉小模型**（降到 INT4 崩溃，缺 AdamW）；
   - 做到 4-bit 全栈大模型预训练的（Full-Stack FP4）**强绑定 Blackwell NVFP4 + 大量 BF16 路径**；
   - 做到 235B 无主权重离散更新的（DUET）**卡死在 BF16 激活计算（A4 退化）+ FP32 二阶矩**。
   因此，方向 A 下一篇理论/系统重磅论文的最强定位，绝不是再发“单点优化器”或“400 步 SFT 假量化”，而是把三项原语在**单一 INT4 位平面架构**下统一闭合：**（a）多片渐进 Radix-16（普通层 1 片旋转 INT4，敏感 $PV/dOV^\top$/`lm_head` 动态 2–3 片，彻底消灭 BF16 回退）+（b）吸收 Full-Stack FP4 预处理思想升级后的纯整数 4-bit/E8M0 AdamW + 自适应系数整数 NS +（c）吸收 DUET 思想的“行级 TopK 预算分配 + 动量清零”无主权重整数原地更新**。
2. **用长程预训练（$\ge 1\text{B}$ 模型 / $\ge 10\text{B}$–$20\text{B}$ tokens）彻底清零 `U` 标签**：
   在 Full-Stack FP4（3B / 64B tokens）与 DUET（Gemma-1B / 20B tokens）之后，任何“40 步合成”“20 步 125B”或“4.1M tokens 201M 预训练”在顶会审稿人眼中都毫无说服力。必须用真正端到端可复现的 1B+ 模型跑完 $\ge 10\text{B}$ tokens，并与 BF16、Full-Stack FP4（模拟/真机）和 DUET 做公平同预算对比。
3. **硬件架构微设计直接吸纳三篇硬件实证的精华**：
   - 从 **Jetfire** 吸纳片外全程低比特数据流与 `Add + Norm` 统计量融合，避免反复回写 HBM；
   - 从 **NITI** 吸纳 FreePDK45nm 面积基准与累加器低位自生 PSR 的思路（但需先验证 4-bit/短累加下的统计无偏性）；
   - 从 **Shalby et al. [2610.16298]** 吸纳 ~24 KB 共享整数 LUT 处理非线性（或与我方 Q20/Q30 整数算术对比面积/精度 Pareto），把硅片面积绝对优先倾斜给细粒度块级 `E8M0` + `H128` 旋转 + INT4 脉动阵列。
4. **立刻执行一次仓内“文档–代码–账本”三方一致性清理**：
   将 `22_zero_float_optimizer_and_e8m0_underflow.md` 中已过时的 `.step()` 浮点描述与 `orthfisher_e8m0_adamw.py` 当前的纯 `int64` 实现对齐；同时给 `CLAIMS_VS_PRIOR_ART.md` 的 D.1/D.2/D.3 补齐上述边界与 [2607.04422] 引用，确保对外零夸大、内部无割裂。
