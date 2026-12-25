# U21 深度精读审计报告：去归一化架构、序列召回下界、长上下文 Upcycling 与词表/知识融合（对应主张 5.7、5.8）

- **任务单元**：`U21_5.7_5.8_NoNorm_Upcycling_Fusion`
- **对应主张**：`CLAIMS_VS_PRIOR_ART.md` 第八节 `5.7`（UCMC 去 RMSNorm/RoPE/Softmax）与 `5.8`（零训练无损换壳 `Theorem S10` + 共享嵌套词表）
- **审计基准**：全 7 篇 PDF 原文逐页精读（零缺漏、零幻觉）+ 我方仓库源码与文档一手核验（[README.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/README.md)、[CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)、[24_zero_training_structural_absorption_and_shared_vocab.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/24_zero_training_structural_absorption_and_shared_vocab.md)、[07/08/09 篇](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/07_pure_integer_architecture_and_ablation.md)、[ucmc_omega_v2.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/ucmc_omega_v2.py)、[ucmc_converter.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/ucmc/ucmc_converter.py)）

## 零、文献精读覆盖总账与我方源码关键核验

| arXiv ID | 论文简称与题目 | 总页数 | 已读页码范围 | 状态 |
| :--- | :--- | ---: | :--- | :--- |
| `2503.10622` | **DyT**: *Transformers without Normalization* (Zhu et al., FAIR/NYU/MIT/Princeton, 2025) | 19 | `1-19`（全文 + App. A–D） | `READ_FULL` |
| `2512.10938` | **Derf**: *Stronger Normalization-Free Transformers* (Chen et al., Princeton/NYU/CMU, 2026) | 22 | `1-22`（全文 + App. A–F） | `READ_FULL` |
| `2612.18111` | **Gordian**: *Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids* (Bhatia et al., AMD, 2026) | 28 | `1-28`（全文 + App. A–H） | `READ_FULL` |
| `2312.04927` | **Zoology**: *Measuring and Improving Recall in Efficient Language Models* (Arora et al., Stanford/UB/Purdue, 2023) | 69 | `1-69`（全文 + App. A–H 全部证明与超参表） | `READ_FULL` |
| `2604.24715` | **HyLo**: *Long-Context Aware Upcycling: A New Frontier for Hybrid LLM Scaling* (Fashi et al., AMD, 2026) | 19 | `1-19`（全文 + App. A.1–A.5） | `READ_FULL` |
| `2506.06607` | **OMP Transplant**: *Training-Free Tokenizer Transplantation via Orthogonal Matching Pursuit* (Goddard & Neto, Arcee AI, 2025) | 17 | `1-17`（全文 + App. A.1–A.2） | `READ_FULL` |
| `2401.10491` | **FuseLLM**: *Knowledge Fusion of Large Language Models* (Wan et al., SYSU/Tencent AI Lab, ICLR 2024) | 20 | `1-20`（全文 + App. A–J） | `READ_FULL` |

### 我方对应实现的一手源码核验结论（先行定锚）
1. **主张 5.7（`UCMC-Ω v2`，`allint4/core/ucmc_omega_v2.py` L36–100）**：
   - 去 `RMSNorm` 方案为静态残差缩放 $\gamma_\ell = 1/\sqrt{2L}$（无任何动态缩放或逐元素非线性压缩），FFN 门控为 $a \odot \frac{b}{1+|b|}$（即 Derf 表 7 中的 `smoothsign`）。
   - **关键隐蔽事实**：`ConformalCausalMixer` 实际执行的是显式 $O(T^2)$ 矩阵乘 `scores = torch.matmul(q, k.transpose(-2, -1)) * scale`，随后计算 `torch.tanh(scores) * decay_mask` 并除以 `decay_mask.sum(-1)` 再乘 `v`。由于 $\tanh(q_i^\top k_j / \sqrt{d})$ **不可核分解（non-separable）**，该原型**既不是 $O(T)$ 线性注意力，也没有 $O(1)$ 固定状态内存**；同时 PyTorch 原型中显式使用了浮点 `torch.tanh`、`torch.exp` 与除法，且 `embed`/`lm_head` 为标准浮点 `nn.Embedding`/`nn.Linear`。
   - 而在 README §5.1.5 披露的旧版 $O(1)$ 状态 EMA `UCMC-Ω` 则在 4 阶联想记忆解耦中崩至 `1.6%–12.5%`，被迫转向 `IntRLS-Ω + BitPlane-INT4 L2` 双层混合记忆（对应 5.6）。
2. **主张 5.8（文章 24 与 `ucmc_converter.py`）**：
   - **5.8a（零训练结构等价吸收 `Theorem S10`）**：实际代数操作为 (1) 将 `RMSNorm` 的 $\gamma$ 乘入后继线性矩阵 $W'=W\mathrm{diag}(\gamma)$；(2) 合并 $W_O W_V \to M_{OV}$；(3) 对预训练 RoPE 模型事后乘极小阻尼 $e^{-\lambda \Delta t}$（$\lambda=0$ 或 $0.01$）。文章 24 自身已诚实披露：在 `Qwen3-8B` 抽检的 3 层（Layer 0/18/35）中，三层均有非零误差，顶层 Layer 35 `max_abs_diff = 0.01123 > 1e-4`，归档 JSON 明确输出 **`all_layers_bit_exact_pass = false`**；叠加 `UCMC-CleanEngine` 固定边界冷归档后在 `Qwen2.5-7B-Instruct` 上 4K–32K NIAH 为 **`0/3` 失败**。
   - **5.8b（共享嵌套词表）**：对已绑定权重（`tie_word_embeddings=True`）的词表矩阵按列式 Radix-16 竖切为 `Plane 0`（4-bit）与 `Plane 1`（4-bit），输入 `embed_tokens` 仅读 `P0`，输出 `lm_head` 读 `P0+P1`（8-bit）。目前仅在 `Qwen3-1.7B` 上测得显存 `593.5 → 301.4 MB (1.97×)` 与 `Step0 = 100% (4/4), KL0 = 0.0149`。

---

## 一、论文逐篇 9 维度深度精读与对比

---

### 论文 1：`2503.10622` — *Transformers without Normalization* (DyT)

#### (1) 核心问题与适用前提
- **核心问题**：挑战“归一化层（LayerNorm / RMSNorm）是现代 Transformer 可训练性与高性能不可或缺组件”的长期共识，提出无统计量、逐元素的即插即用替代算子 **Dynamic Tanh (DyT)**（p.1–2）。
- **适用前提**：面向从头训练（from scratch）的现代 LN/RMSNorm 架构（ViT、ConvNeXt、MAE、DINO、DiT、LLaMA 7B–70B、wav2vec 2.0、HyenaDNA、Caduceus）。明确不适用于直接替代经典 ConvNet（ResNet-50 / VGG19）中的 BatchNorm（Sec. 9, App. D p.12, 19），且在 LLM 中需按模型宽度调整 $\alpha_0$ 并在 embedding 后追加可学习缩放标量（初始化为 $\sqrt{d}$，App. A p.17）。

#### (2) 数学原理、精确公式/定理与证明深度
- **实证现象归纳（无正式定理证明）**：作者可视化已训练 ViT-B、wav2vec 2.0 Large、DiT-XL 的 LN 变换（affine 之前，Fig. 2 & Fig. 4, p.3–4），发现浅层接近线性、深层呈 S 型 $\tanh$ 曲线：单个 token 跨通道是直线，但不同 token 方差不同、斜率各异，叠加极少数极端通道（如 ViT 中 $|x|>50$）被非比例压缩，聚合呈现 S 型曲线（约 99% 点落在线性中心区）。
- **核心公式**：对比通用归一化（Eq. 1, p.2）：
  $$\mathrm{normalization}(x) = \gamma * \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta$$
  提出 DyT（Eq. 2, Algorithm 1, p.5）：
  $$\mathrm{DyT}(x) = \gamma * \tanh(\alpha x) + \beta$$
  其中 $\alpha\in\mathbb{R}$ 为可学习标量（默认 $\alpha_0=0.5$），$\gamma,\beta\in\mathbb{R}^C$ 为逐通道仿射参数（初始化为 $\mathbf{1}, \mathbf{0}$）。
- **机制分析（Sec. 6, p.8–9）**：消融证明去掉 $\tanh$ 改用 identity 会导致 ViT-S (`58.5% → failed`) 与 ViT-B (`61.0% → failed`) 发散（Table 7）；去掉可学习 $\alpha$ 则 ViT-B 准确率从 `82.5%` 降至 `81.1%`（Table 8）。追踪显示 $\alpha$ 在训练中和训练后均紧密正相关于输入激活的 $1/\mathrm{std}$（Fig. 8, p.9）。
- **证明深度**：纯经验归纳与系统消融，**无形式化收敛定理或信号传播理论证明**。

#### (3) 数值格式、编码、尺度与比特开销
- 全程使用标准浮点训练与推理（LLaMA 在 H100 上使用 **BF16** 精度，App. C p.18–19）。
- 额外参数开销极小：每层仅增加 **1 个标量 $\alpha$**（以及 LLM 词嵌入层后的 1 个标量），相对整网参数量可忽略；无低比特量化或纯整数编码。

#### (4) 核心算法、在线/离线开销与复杂度
- 前向/反向均为严格逐元素（element-wise）操作，复杂度 $O(BTC)$，**完全消除了 LN/RMSNorm 沿通道维 $C$ 的归约（reduction）求均值/方差步骤**（Sec. 4 p.5, App. C p.19）。
- 超参调优开销：非 LLM 任务几乎零调参（$\alpha_0=0.5$ 直接复用原超参，Table 12–13 p.18）；但 **LLM 必须按模型宽度 $d$ 搜索 $\alpha_0$（attention 与 FFN/final 分开设定）**（Table 10–11, Fig. 11, p.11–12）：width 1024→`1.0/1.0`，2048→`1.0/0.5`，4096（7B）→`0.8/0.2`，5120（13B）→`0.6/0.15`，8192（34B/70B）→`0.2/0.05`；宽度决定 $\alpha_0$，深度（8–64 层）几乎不影响。

#### (5) 硬件/内核/系统实现
- 算法本身 10 行 PyTorch（Algorithm 1, p.5），LLM 训练使用 `FMS-FSDP`（App. A p.17）。
- **极其诚实的实机延迟评测（App. C, Table 14–15, p.18–19，NVIDIA H100 BF16，LLaMA 7B，100 次 4096-token 前向/前反向）**：
  - 未优化 HuggingFace Eager 模式：单层推理从 `2.1s → 1.0s`（降 52.4%）、整模型 `14.1s → 13.0s`（降 7.8%）；单层训练 `8.3s → 4.8s`（降 42.2%）、整模型 `42.6s → 39.1s`（降 8.2%）。
  - **使用 `torch.compile` 编译该层后**：推理单层 `0.3s vs 0.3s`、整模型 `12.3s vs 12.3s`；训练单层 `3.9s vs 3.9s`、整模型 `38.9s vs 38.9s`——**在已编译商用 GPU 上延迟完全打平，无净加速**（Sec. 9 p.12 明确自承）。作者仅推测在归约受限硬件或与前序 GEMM 融合时可能有收益。

#### (6) 实验规模、模型、基准与精确量化结果
- **LLM（最大亮点，Table 4 & Fig. 6, p.7）**：The Pile **200B tokens**，batch size 4M tokens，评测 15 项 lm-eval 0-shot 平均分 / 训练 loss：
  - LLaMA 7B：RMSNorm `0.513 / 1.59` vs DyT `0.513 / 1.60`
  - LLaMA 13B：RMSNorm `0.529 / 1.53` vs DyT `0.529 / 1.54`
  - LLaMA 34B：RMSNorm `0.536 / 1.50` vs DyT `0.536 / 1.50`
  - LLaMA 70B：RMSNorm `0.549 / 1.45` vs DyT `0.549 / 1.45`
- **视觉监督（ImageNet-1K, Table 1, p.6）**：ViT-B `82.3% → 82.5%` (+0.2%)，ViT-L `83.1% → 83.6%` (+0.5%)，ConvNeXt-B `83.7% → 83.7%`，ConvNeXt-L `84.3% → 84.4%`。
- **视觉自监督（Table 2, p.6）**：MAE ViT-B `83.2% → 83.2%`，MAE ViT-L `85.5% → 85.4%` (-0.1%)，DINO ViT-B/16 `83.2% → 83.4%`，DINO ViT-B/8 `84.1% → 84.5%`。
- **扩散生成（ImageNet FID↓, Table 3, p.6）**：DiT-B `64.9 → 63.9`，DiT-L `45.9 → 45.7`，DiT-XL `19.9 → 20.8`（退化 +0.9）。
- **语音（LibriSpeech val loss↓, Table 5, p.7）**：wav2vec 2.0 Base `1.95 → 1.95`，Large `1.92 → 1.91`（保留首层 GroupNorm）。
- **DNA（GenomicBenchmarks, Table 6, p.7）**：HyenaDNA `85.2% → 85.2%`，Caduceus `86.9% → 86.9%`。
- **对比既有去归一化方法（ImageNet-1K, Table 9, p.9）**：ViT-B 上 LN `82.3%` / **Fixup `77.2%` / SkipInit `74.1%`** / $\sigma$Reparam `82.5%` / DyT `82.8%`；MAE ViT-L 上 LN `85.5%` / Fixup `74.1%` / SkipInit `74.0%` / $\sigma$Reparam `85.4%` / DyT `85.8%`。

#### (7) 已知局限与盲区
1. **无法替代 BN**：经典 ConvNet 上显著掉点（ResNet-50 `76.2% → 68.9%`，VGG19 `72.7% → 71.0%`，Table 16 p.19）。
2. **仅打平、未明显超越，且在 DiT-XL（19.9→20.8）与 LLM 7B/13B loss 上略逊**。
3. **LLM 依赖手工双套 $\alpha_0$（attention/other）与宽度敏感调参**，且需额外 embedding 缩放标量；DiT 需去掉 zero-init。
4. **编译后无 GPU 速度优势**，且仍完全依赖浮点超越函数 $\tanh$（以及保留了 RoPE、Softmax、SwiGLU），未考虑纯整数或低比特硬件。

#### (8) 与我方对应方案（5.7 `UCMC-Ω v2`）的硬核逐维对照
- **对方绝对碾压我方之处**：
  1. **实验规模与收敛可信度碾压 3 个数量级**：DyT 跑通了 **LLaMA 7B / 13B / 34B / 70B × 200B tokens** 完整预训练并给出 15 项 0-shot 基准打平 RMSNorm，加全跨模态（ViT/DiT/MAE/DINO/wav2vec/DNA）；我方 `UCMC-Ω v2` 仅在 `309M`（1,000 步）、`1.03B`（600 步）跑了验证 loss，64.77B 仅 15 步 warmup，**零下游满训基准**。
  2. **去归一化机制的实证反击**：DyT Table 7 & Table 9 直接敲响警钟——仅靠初始化/残差静态缩放（Fixup `77.2%` / SkipInit `74.1%`）在收敛后期显著掉点，去掉有界非线性压缩（identity）直接发散。我方 `UCMC-Ω v2` 去 `RMSNorm` 用的静态共形谱增益 $\gamma_\ell = 1/\sqrt{2L}$ 本质属于 Fixup/SkipInit 一脉（虽在 Mixer 用了 `tanh`、FFN 用了 `b/(1+|b|)` 隐式提供有界性），尚未经过长训练期是否掉点的严峻考验。
- **我方窄增量与差异点**：
  1. DyT **仅去掉归一化层**，保留了 RoPE、Softmax、SwiGLU 与 BF16 浮点算术；我方尝试在全纯整数（`INT4` + `E8M0` + `Q32`）约束下同步消除 RMSNorm/RoPE/Softmax/SwiGLU，并与零 FPU/SFU RTL 综合（`rtl_ucmc_npu`）和 ZKML/FHE 闭环联动。
  2. DyT 的 $\tanh(\alpha x)$ 在无 SFU 纯整数芯片上仍是超越函数（需 LUT 或定点多项式逼近）。
- **本质重叠**：都在证明“逐 token 归约统计量（RMSNorm/LN）并非 Transformer 训练的绝对必要条件”。

#### (9) 判定修正与方向 A 可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 5.7 的影响**：维持 **`P / U`**。DyT 在 70B×200B 规模彻底确立了“去 RMSNorm/LN”的先驱地位；我方不能宣称“首次证明 RMSNorm 非必要”。
- **对方向 A（下一代原生整数芯片与理论发文）的启示**：
  - 在原生纯整数架构中，不要迷信纯静态 $\gamma_\ell = 1/\sqrt{2L}$ 残差缩放（小心 Fixup/SkipInit 后期掉点坑）；更稳妥的路径是用**整数硬件友好的点态有界饱和算子**（例如纯整数移位缩放 + 分段线性/定点 LUT 逼近 $\tanh$ 或 $\mathrm{erf}$，甚至把 $\alpha$ 约束为 `E8M0` 纯移位 $2^{e_\alpha}$！）直接融入前序 `Q32` GEMM 写回阶段（epilogue fusion），消除 DyT 在商用 GPU 上“单算子编译不提速”的瓶颈并在无 SFU ASIC 上实现零归约、零浮点开方。

---

### 论文 2：`2512.10938` — *Stronger Normalization-Free Transformers* (Derf)

#### (1) 核心问题与适用前提
- **核心问题**：DyT 仅做到“匹配”归一化层性能，本文系统探索点态（point-wise）替代函数的完整设计空间，提炼决定训练稳定与性能的四大核心函数性质，并搜索出能**稳定超越** LayerNorm、RMSNorm 与 DyT 的最强点态算子 **Dynamic erf (Derf)**（p.1–2）。
- **适用前提**：同 DyT，适用于从头训练的 Transformer 及序列架构（ViT、DiT、wav2vec 2.0、HyenaDNA、Caduceus、GPT-2）；未涉及预训练权重零训练转换，亦未在大规模 LLM（>124M）上验证。

#### (2) 数学原理、精确公式/定理与证明深度
- **四大函数性质控制变量分析（Sec. 3, Fig. 2, Tables 1–6, p.3–6）**：在 $y = \gamma \cdot f(\alpha x) + \beta$ 框架下对 $\tanh, \mathrm{erf}, \arctan$ 逐一破坏四项性质（ViT-Base ImageNet-1K）：
  1. **零中心性（Zero-centeredness, Eq. 5, Table 1, p.4）**：水平偏移 $f(x+\lambda_{\text{horiz}})$ 与垂直偏移 $f(x)+\lambda_{\text{vert}}$ 在 $|\lambda|\ge 2$ 时全部训练发散（`×`）；小幅水平偏移 $|\lambda_{\text{horiz}}|\le 0.5$ 可容忍（$\mathrm{erf}$ 在 $+0.1$ 甚至达 `82.7%`）。
  2. **有界性（Boundedness, Eq. 6–7, Fig. 3, Tables 2–4, p.4–5）**：将无界函数 `arcsinh`/`logsign` 截断到 $[-\lambda_u,\lambda_u]$ 一致提点（`82.2% → 82.4%`）；将有界函数线性混合 $(1-\lambda_b)f_b(x)+\lambda_b x$ 在 $\lambda_b=0.5$ 全部发散；无界增长率存在收敛上界——**`logquad(x)=sign(x)ln(x^2+1)`（`82.1%`）是可稳定收敛的最快增长函数**，`power23` 和 `linear` 均在早期因梯度爆炸发散。
  3. **中心敏感度（Center Sensitivity, Table 5, p.6）**：在 $[-\lambda,\lambda]$ 强置 $f(x)=0$，平坦区越宽精度越差，$\lambda\ge 3.0$ 早期发散。
  4. **单调性（Monotonicity, Fig. 4, Table 6, p.6）**：单调增与单调减（$-f(x)$）均保持高分（`82.6% / 82.5%`），非单调振荡/驼峰函数（`sin` `81.6%`、`dampx` `80.7%`、`dampexp` `81.2%`）明显退化。
- **核心公式（Eq. 8–10, p.7–8）**：
  $$\mathrm{erf}(x) = \frac{2}{\sqrt{\pi}}\int_0^x e^{-t^2}\,dt, \qquad \mathrm{Derf}(x) = \gamma * \mathrm{erf}(\alpha x + s) + \beta$$
  其中 $\alpha$（初始化 `0.5`）和 $s$（初始化 `0`）为可学习**标量**（Table 15 p.11 证实向量 $s$ 不优于标量 $s$），$\gamma,\beta\in\mathbb{R}^C$ 为仿射向量。
- **反直觉泛化机理发现（Sec. 6.1, Table 13, p.10–11）**：在评测模式（关闭 drop-path/mixup/cutmix/数据增强）下计算全部 10 个模型的训练集 loss，严格服从 **`Norm < Derf < DyT`**（无一例外，如 ViT-B `0.2623 < 0.2681 < 0.2714`，GPT-2 `2.9478 < 2.9702 < 2.9822`）。说明点态函数并不比 Norm 拟合更强，而是因为**推理/训练不随激活分布自适应统计量，构成了天然隐式正则化从而显著提升泛化**；同时 Derf 的拟合力强于 DyT，取得了最佳泛化–拟合平衡。
- **近似不可替代性（Sec. 7.2, Eq. 11, Table 16, p.11–12）**：通过 $L_1$ 最优缩放求得 $\varepsilon\approx 1.205$ 使 $\tanh(\varepsilon x)$ 逼近 $\mathrm{erf}(x)$，但 `tanh(εx)` 在 ViT-B/L 与 DiT-B/L 上仍全面落后于 `erf(x)`（DiT-L FID `45.13 vs 43.94`）。
- **证明深度**：高度系统化的科学控制变量实验，但仍**无形式化理论定理或泛化界证明**。

#### (3) 数值格式、编码、尺度与比特开销
- ViT/DiT/DNA/GPT-2 采用标准浮点（GPT-2 124M 为 **BF16** 混合精度，Table 21 p.20；**注意 wav2vec 2.0 特意从默认 BF16 改用 FP32 跑完全部方法**，App. C p.19）。
- 每层仅比 DyT 多 1 个标量 $s$（总计 2 个标量 $\alpha, s$ + 仿射 $\gamma,\beta$），无量化/整数设计。

#### (4) 核心算法、在线/离线开销与复杂度
- 离线进行了 4 大类共 **16 个候选点态函数**的大规模搜索（自然函数 3 个、基本变换 6 个、截断无界 5 个、规范比值 2 个，Table 7 & App. B p.7, 17–19）。
- **特别关注 Table 7 中的 `smoothsign(x) = x/(1+|x|)`**：它正是我方 `ucmc_omega_v2.py` 中 `BilinearConformalFFN` 所用的门控函数！在 Derf 评测中，`smoothsign` 在 ViT-B 上得 `82.4%`（落后 `erf` `82.8%`），在 DiT-B/4 和 DiT-L/4 上 FID 退化至 `68.84` 和 `47.29`（远劣于 `erf` 的 `63.23 / 43.94` 和 `LayerNorm` 的 `64.93 / 45.91`）。
- 在线复杂度 $O(BTC)$，无通道归约；但 GPT-2 仍需网格搜索 attention 与 other 的 $\alpha_0 \in \{0.5,1,2,4\}\times\{0.1,0.3,0.5,1.0\}$（Table 21 p.20）。

#### (5) 硬件/内核/系统实现
- 在 Appendix F（Fig. 13, Table 27, p.22）实现了**自定义 Triton 融合核**对比 Derf、DyT、LN 的单层前向/反向 wall-clock 耗时：
  - 隐藏维 15,000 时：Forward 三者完全一致（`0.42 ms`）；Backward Derf/DyT 为 `0.73 ms`，LN 为 `0.74 ms`（仅微弱领先 1.3%，小维度下 Derf 反向甚至略慢于 LN）。再次印证在商用 GPU 上去归一化本身几乎不带来显著算子级加速。

#### (6) 实验规模、模型、基准与精确量化结果
- **ViT（ImageNet-1K, Table 8 & 22, p.9, 21）**：
  - ViT-B：LN `82.3%` / RMSNorm `82.4%` / GN `82.5%` / DyT `82.5%` / **Derf `82.8%`**（+0.5% vs LN, +0.3% vs DyT）
  - ViT-L：LN `83.1%` / RMSNorm `83.0%` / GN `83.1%` / DyT `83.6%` / **Derf `83.8%`**（+0.7% vs LN, +0.2% vs DyT）
- **DiT（ImageNet FID↓, Table 9 & 23, p.9, 21）**：
  - DiT-B/4：LN `64.93` / RMSNorm `65.08` / DyT `63.94` / **Derf `63.23`**
  - DiT-L/4：LN `45.91` / RMSNorm `45.02` / DyT `45.66` / **Derf `43.94`**
  - DiT-XL/2：LN `19.94` / RMSNorm `20.76` / DyT `20.83` / **Derf `18.92`**（修复了 DyT 在 XL 掉点的问题）
- **语音（wav2vec 2.0 LibriSpeech val loss↓, Table 10 & 24, p.9, 21）**：Base `1.95 → 1.93`，Large `1.92 → 1.90`（保留首层 GN 和卷积后 LN，FP32 训练）。
- **DNA（GenomicBenchmarks, Table 11 & 25, p.9, 22）**：Hyena `85.2% → 85.7%`，Caduceus `86.9% → 87.3%`。
- **语言模型（仅 GPT-2 124M, OpenWebText 300k steps, Table 12 & 26, p.10, 22）**：LN `2.94` / RMSNorm `2.95` / DyT `2.97` / **Derf `2.94`**（仅打平 LN，明显优于 DyT）。

#### (7) 已知局限与盲区
1. **LLM 验证规模严重缩水**：只跑了 **GPT-2 124M**（比 DyT 的 70B 小了 560×），且在 GPT-2 上并未超越 LN（仅打平 `2.94`），其“泛化增益”在单 epoch 万亿 token LLM 预训练（几乎不过拟合）上是否依然成立高度存疑！
2. **依赖超越函数 `erf(x)`**：`erf` 在纯整数硬件/ZKML/FHE 上比 `tanh` 更难直接算术化。
3. **同样保留了 RoPE、Softmax、SwiGLU 与浮点训练**；wav2vec 2.0 需退回 FP32 精度。

#### (8) 与我方对应方案（5.7 `UCMC-Ω v2`）的硬核逐维对照
- **对方领先我们之处**：
  1. 给出了去归一化点态替代算子的**四维完备设计法则**（零中心、有界、中心敏感、单调）和 16 函数严格消融，方法论远比我方拍脑袋选 $\gamma_\ell=1/\sqrt{2L}$ + `smoothsign` 系统。
  2. 揭示了 `Norm < Derf < DyT` 的训练–泛化分离机制，直接给出了评判去归一化架构的新审计维度。
  3. 对我方 `BilinearConformalFFN` 中采用的 `smoothsign` 提供了跨模态实证基准，暴露出其在生成类任务（DiT）上明显弱于 `erf/tanh`（可能与导数尾部衰减速度不同有关）。
- **我方窄增量与差异点**：
  1. Derf 在 LLM 仅测 124M 且只替换 Norm；我方目标直指零 FPU/SFU 纯整数芯片全算子闭环（无 `erf`/`exp`/`rsqrt`），且我方已具备纯 `int64` `Q52/Q58` 非线性 Triton 核体系。
  2. Derf 未讨论量化鲁棒性（无界通道尖刺被 `erf` 压平后是否能降低激活量化位宽，Derf 未测，这反而是我方三项主方程可以切入的交叉点）。
- **本质重叠**：与 DyT 一样，进一步夯实了“点态有界函数替代 RMSNorm/LN”的先驱壁垒。

#### (9) 判定修正与方向 A 可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 5.7 的影响**：维持 **`P / U`**，并在 5.7 备注中指出：Derf 已系统给出去 Norm 的四项必要函数性质并验证 16 个点态算子，我方仅用静态 $\gamma_\ell=1/\sqrt{2L}$ 缺乏点态有界饱和与大尺度收敛证据。
- **对方向 A 的可执行启示**：
  - **高价值方向 A 理论+硬件命题**：研究“**量化友好型整数 Derf（Int-Derf）**”——既然 `erf` / `tanh` 的核心物理作用是满足 Derf 四项性质并压塌极端通道离群值（相当于天然替代 $H_{128}$ 的部分抑峰功能！），可设计一款**纯整数分段二次/低阶有理或 16-entry LUT 逼近 `erf`**（满足零中心、有界、中心敏感、单调四性质，且无超越函数/零浮点），同时检验它是否能在**不加 RMSNorm** 的原生纯整数大模型上把激活 `S=1` INT4 量化误差压低到与 $H_{128}$+RMSNorm 相当的水平！

---

### 论文 3：`2612.18111` — *Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids*

#### (1) 核心问题与适用前提
- **核心问题**：将已预训练的 RoPE 稠密 Transformer 通过低成本 Upcycling（而非万亿 token 从零预训练）转化为**无位置编码（NoPE）的长上下文混合架构（MLA + GDN）**，既把 KV Cache 压缩至 ~3%，又突破 RoPE 在训练长度外的崩溃墙。此前 HyLo (`2604.24715`) 尝试 NoPE Upcycling 在 16K 崩至 4.8、64K 归零，本文定位根因并提出无架构修改、无预训练的完整解法 **Gordian**（p.1–2）。
- **适用前提**：适用于具备循环/线性衰减状态层（GDN、KDA、Mamba-2 等，且线性层具备数据相关衰减以携带隐式位置信号）的混合模型 Upcycling 或从零预训练；需要约 **11B–12B tokens（约原预训练量 0.04%–0.15%）的蒸馏算力**与一个教师模型（非零训练）。对纯固定衰减线性层（如 Lightning Attention）窗外无效（App. F p.22–23）。

#### (2) 数学原理、精确公式/定理与证明深度
- **RoPE 渐进/随机移除参数化（Eq. 1, p.4）**：MLA 每个头含 64 维内容 $(q^C, k^C)$ 与 64 维解耦旋转 $(q^R, k^R)$，为每组频率设步级因子 $\alpha_i(t)\in[0,1]$：
  $$\sqrt{d}\,\ell_{nm} = q_n^{C\top} k_m^C + \mu^2\, q_n^{R\top} R_{\alpha(t)(m-n)} k_m^R$$
  当 $\alpha=0$ 时**保留全部 64 维 decoupled key**（转为位置无关内容通道；App. D p.20–21 证实它承载 58%–72% 的 logit 方差，若强行删去或折叠进 latent，RULER 从 `67.5` 暴跌至 `2.0`）。
- **崩溃根因的因果诊断（Sec. 3.3 & App. C, Tables 8–10, p.4, 16–17）**：
  - 逐层隐藏态对比发现：超出训练长度 $T$ 时，8k NoPE 模型**首先在首个 MLA 之前的 GDN Layer 1 偏离**（64k 余弦相似度跌至 `0.69–0.87`，而 RoPE twin 保持 `0.99`），随后首层 MLA 丢失 attention sink（前 4 token 质量从 `0.81 → 0.03`），token loss 从 `2.75` 飙升至 `4.90–7.64`。
  - **因果干预**：仅用 8k 滑动窗口重算 GDN 0–1 两层，即可把 64k loss 从 `4.90` 拉回 `2.92`。
  - **机制测量**：精确重放 Gated Delta Rule 发现，早期某 GDN 头在 32k 把 **47%** 的注意力权重放在 $T$ 之外（该现象来自 Stage-0 初始化，RoPE twin 同样有 48%）；但只有 NoPE 依赖早期 GDN 写位置信息（岭回归探针读 log-position $R^2=0.89\text{--}0.95$，Table 10），超 $T$ 后位置信号 OOD，导致全网 GDN 状态平均有效秩从 `9.4` 塌缩至 `5.3`（Table 9）。
- **两项零训练窗外修复（$L\le T$ 严格为恒等映射，仅依赖训练长度 $T$）**：
  1. **Memory Floor（Eq. 2, p.5）**：对首层 MLA 前的 GDN 头 $h$，由当前 prompt 计算 $r_h = T \cdot \mathrm{mean}_t |g_{t,h}|$（窗内 e-fold 衰减数），强制下界 $r_{\min}=4$：
     $$g'_{t,h} = g_{t,h}\cdot \max\!\left(1,\; \frac{r_{\min}}{r_h}\right)$$
     将超 $T$ 权重从 `47%` 砍至 `1.6%`，全网有效秩恢复至 `9.3`，且不伤害已快速遗忘的局部头（优于 Stuffed Mamba 统一加速遗忘）。对于逐通道衰减的 KDA，则改为逐通道施加（App. F p.23）。
  2. **Per-Token Attention Temperature（Eq. 3, p.5）**：对位置 $n$ 的 query 乘温度因子（克服 softmax 随键数增多而平坦化）：
     $$t(n) = \begin{cases} 1, & n \le T, \\ \big(0.1\ln(n/T)+1\big)^2, & n > T. \end{cases}$$
- **CARVE 后向消除检索层选择（Eq. 4–5, Sec. 3.5, p.6）**：以 300 条 2k RULER multi-key 检索题的教师强制答案对数似然 $J(S)$ 为目标，从全 MLA 后向贪心消除 $S_{k-1} = S_k \setminus \{\arg\max_{\ell\in S_k} J(S_k\setminus\{\ell\})\}$，无均匀间距约束，自发把 Layer 0 留给 GDN 以写入位置信号（强行保留 Layer 0 MLA 令 RULER 降 3.9 分）。
- **从零预训练的反向失效对称性（Sec. 5 & App. H, p.9, 26–28）**：3B KDA+MLA 从零预训练（104.5B tokens）窗内 NoPE 全面胜过 RoPE，但窗外却因**慢通道遗忘太快**而失败（与 Upcycling“记太久”符号完全相反），需改用类 YaRN 频段插值的 **Decay Stretch**（p.27 公式）拉长慢通道记忆 + 温度修复，才能以平均 `+12.9` RULER 完胜 RoPE+YaRN。
- **证明深度**：无形式化数学定理，但**干预实验 + 状态有效秩/权重回放 + 位置探针 + 正反两向（Upcycling vs 从零预训练）对比**构成了极其硬核的机理实证闭环。

#### (3) 数值格式、编码、尺度与比特开销
- 全程 **BF16** 训练与推理（GDN 状态权重回放诊断用 FP32）；无低比特权重或整数计算。
- KV 缓存开销（Table 4, p.14）：以 3B 25% MLA 为例，每 token 仅存 128 维 MLA latent + 64 维共享 decoupled key（加上固定 GDN 状态），在 128k/256k 仅占稠密 GQA KV 缓存的 **3.0% / 2.7%**（8B 25% 为 **3.6% / 3.2%**）。

#### (4) 核心算法、在线/离线开销与复杂度
- **4 阶段离线管道（Table 1, p.3）**：Stage 0（2k 逐层初始化+Enhanced-ILD，$\le 2$B tokens）→ Stage 1（CARVE 前向搜索，28 层选 7 层需 378 次 300 样本 2k 前向）→ Stage 2（8k KL 蒸馏 10.2B–10.44B tokens，前 30% 步以线性递增概率 `min(u,1)` 随机置 $\alpha=0$）→ Stage 3（1.0B tokens 64k 延长；8B 加 Stage 3b +1.0B；Llama HELMET 附带 Stage 4 +1.0B 合成 KV 数据）。
- **在线复杂度与额外开销**：Memory Floor 在 prefill 一次性计算 $r_h$ 并在 decode 复用，温度 $t(n)$ 为逐 query 标量乘法，二者均为逐元素操作，32k–1M 长度下延迟波动在 **±2%** 内（App. H p.27）。

#### (5) 硬件/内核/系统实现
- 训练在 **8× AMD MI355X GPU**（BF16 + activation checkpointing）运行。
- 推理测速使用 HuggingFace `generate`（MI355X, BF16, Table 4 p.14）：
  - **NoLo 3B (25% MLA)** 相对稠密 Llama-3.2-3B：256k Prefill 快 **`2.8×`**，32k Decode 快 **`2.5×`**，256k Decode 快 **`3.0×`**，Batch=16 32k 吞吐快 **`1.6×`**，256k KV 占 **`2.7%`**。
  - **NoLo 8B (25% MLA)** 相对稠密 Llama-3.1-8B：256k Prefill 快 **`2.2×`**，32k Decode 快 **`2.1×`**，256k Decode 快 **`3.0×`**，Batch=16 32k 吞吐快 **`2.0×`**，256k KV 占 **`3.2%`**。

#### (6) 实验规模、模型、基准与精确量化结果
- **8 个 Upcycled 混合模型（Llama-3.2-1B/3B、Llama-3.1-8B、Qwen3-1.7B，Table 3 & 12, p.7, 19）**：
  - 256k RULER（4× 64k 训练长度）：**7/8 模型显著击败 RoPE+YaRN twin（+4.5 至 +27.8 分）**，第 8 个（8B 50%）打平（`60.9 vs 60.2`）。例如：
    - Llama-3.2-3B 25%：NoLo-NoPE `52.8` vs NoLo-RoPE `39.4` (+13.4) vs HyLo `36.0` vs Zebra-Llama `0.3`；
    - Qwen3-1.7B 25%：NoLo-NoPE `43.3` vs NoLo-RoPE `17.2` (+26.1) vs HyLo `9.2` vs HypeNet `23.1` vs Jet-Nemotron-2B `3.1`，甚至**反超稠密 Qwen3-1.7B（`23.5`）**；
    - Llama-3.1-8B 25%：NoLo-NoPE `62.0` vs NoLo-RoPE `57.5` (+4.5) vs Zebra-Llama `0.0`。
  - 窗内（8k–64k）：22/24 格领先或在 3 分内；短上下文 9 项任务均在 0.6 分内。
  - **8k 仅训即外推 32×（Table 2, p.5）**：Llama-3.2-3B 25% 全预算 8k NoPE 在 128k/256k 达 `54.6 / 51.8`，狂胜 RoPE+YaRN 的 `33.6 / 17.2`（+21.0 / +34.6 分）。
- **原生预训练混合模型转换（Qwen3.5-2B/4B, 3.7B tokens 蒸馏, Table 3 & 14, p.7, 21）**：2B 全长度胜过 RoPE twin（256k `51.4 vs 42.7`）；4B 打平（256k `55.9 vs 57.0`，但 floor 意外在 4B 掉分）。
- **其他长上下文基准（App. G, Tables 17–20, p.23–25）**：LongBench（多在 32k 内）与 RoPE twin 差 0.1–1.7 分；HELMET 32k–128k 全面击败 HyLo（+2.6 至 +14.1 分，但 Llama 含额外 Stage 4 KV 阶段）。
- **从零预训练 3B KDA+MLA（104.5B FineWeb-Edu, Tables 21–23, p.26–27）**：7 个课程阶段（4k→128k）窗内全 24 格 NoPE 胜 RoPE（训练长度处 `+6.0` 至 `+11.0` 分）；加 Decay Stretch+温度后在 2×T / 4×T 全 14 组胜 RoPE+YaRN（平均 `+12.9` 分）。

#### (7) 已知局限与盲区
1. **并非零训练**：需 11B–12B tokens 蒸馏与大教师，且仍落后稠密原模型 9–17 RULER 分（p.10）。
2. **数学推理稳定掉点**：所有配对中 NoPE 的 GSM8K 均比 RoPE twin 低 `0.3–5.7` 分（如 8B 25% `68.1 vs 70.7`，Qwen 50% `68.5 vs 74.1`）。
3. **未解反常**：Llama-3.1-8B 50% MLA（Table 12）与 Qwen3.5-4B（Table 14）上 NoPE 未领先，且 Qwen3.5-4B 上 memory floor 反而掉分，作者坦承未知原因。
4. **对纯固定衰减线性层失效**：Lightning Attention 在 App. F Table 16 上位置探针 $R^2$ 仅 `0.30`，超 $T$ 权重 `0.0%`，NoPE 落后 RoPE `-3.8` 分——**这对我方 `UCMC-Ω` 的固定衰减核具有直接警示意义**。
5. **未去 RMSNorm/Softmax，未做低比特/纯整数化**。

#### (8) 与我方对应方案（5.7 & 5.8）的硬核逐维对照
- **对方全面碾压我方之处**：
  1. **长上下文真实任务深度碾压**：Gordian 在真实 1B–8B 模型、RULER 256K、HELMET 128K、LongBench 上给出统计学置信区间与严格 twin 对照，并用 KV 仅占 2.7%–3.2% 实现 3× 解码加速；我方 5.7 仅在 309M/1.03B 跑 256→1024 外推 val loss，我方 5.8a 仅在 `Qwen3-8B` 3 层抽检 + 合成 32K NIAH（且 `Qwen2.5-7B` 0/3 失败）。
  2. **揭示固定衰减核的致命短板**：Gordian App. F 证明**固定衰减率（Lightning Attention）无法携带足够长程位置信息**（$R^2=0.30$），只有数据相关衰减 + Delta Rule（GDN/KDA）才能在 256K 胜出；我方 `ucmc_omega_v2.py` 正是按头固定的静态衰减 `exp(-rates * dist)`。
  3. **拆穿“零训练直接改 RoPE/去 RoPE”的幻想**：Gordian 证明哪怕在 8k 蒸馏晚期才去 RoPE 都会永久掉 7.3 分，稠密 DroPE 跑 20B tokens 16k 仍崩到 13.2；相比之下，我方 `Theorem S10` 宣称“零训练对预训练 RoPE 加阻尼 $\lambda$ 压制超长噪声”仅测了短序列余弦相似度 `0.9997`，完全未测 16K–256K 检索，实操中不训练根本不可能实现类似 Gordian 的 4× 长度外推。
- **我方窄增量与差异点**：
  1. **纯整数与位平面视角**：Gordian 仍在 BF16 浮点世界运行，且保留 64 维 decoupled key 与全量 RMSNorm/Softmax；我方探索的是全栈 `INT4+E8M0+Q32` 确定性纯整数与列式位平面存储（`IntRLS-Ω` + `BitPlane-INT4 L2`），两者在数值底座维度逻辑解耦。
  2. **真正零训练的窄场景**：我方 `UCMC-CleanEngine`（在适用模型如 Qwen3-8B / Llama-3.1-8B 上）无需 11B token 蒸馏即可做 32K 惊奇度冷归档（KV 压 ~90×），但仅能对付稀疏大海捞针而非 RULER 13 任务/HELMET 全能检索。
- **本质重叠**：都在研究“无 RoPE 下由衰减状态层承载位置并实现 4× 外推”与“存量 Transformer 向低 KV 架构的转换”。

#### (9) 判定修正与方向 A 可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 5.7 & 5.8 的影响**：
  - 5.7 维持 **`P / U`**，并在边界说明中补入 Gordian App. F 对固定衰减核的警示；
  - 5.8 拆出 5.8a（零训练无损换壳）修订为 **`P / F`**（Gordian/HyLo 证明真正低 KV 长上下文换壳必须经蒸馏且需处理早期线性层记忆过载；我方 `Theorem S10` 实为平凡代数重排且 `Qwen3-8B` L35 `all_layers_bit_exact_pass=false`、`Qwen2.5-7B` NIAH `0/3`）。
- **对方向 A 的可执行启示**：
  - **极具潜力的下一代原生整数架构路线**：放弃 `UCMC-Ω v2` 的纯 $O(T^2)$ 固定衰减 `tanh` 混合器，直接转向 **3:1 混合架构 = 75% 纯整数数据相关 GDN/IntRLS 状态层（Layer 0 必为线性层写位置）+ 25% 无 RoPE（NoPE）列式 INT4 精确注意力层（`P0+P1` 动态精修）**，再叠加 Gordian 的 `Memory Floor / Decay Stretch` 与我方的 `E8M0` 单遍移位在线 Softmax（或 `Quad-Inner`）——这才是真正打通 256K 强检索、3% KV 缓存与 0-FP 纯整数硬件的终极架构蓝图！

---

### 论文 4：`2312.04927` — *Zoology: Measuring and Improving Recall in Efficient Language Models*

#### (1) 核心问题与适用前提
- **核心问题**：系统诊断“门控卷积 / 次二次序列模型（Hyena、H3、RWKV、Long Conv、RetNet）与 Transformer 注意力在真实语言建模上的质量差距究竟源于何处”，提出更贴近真实语言的合成诊断基准 **MQAR（Multi-Query Associative Recall）**，并从算术电路与通信复杂度建立严格的理论分离，最后用极少量输入相关稀疏注意力闭环填补差距（p.1–3）。
- **适用前提**：面向自回归语言模型序列混合器（sequence mixer）的表达能力与参数/空间复杂度分析；理论下界（Corollary H.24）适用于一切具有固定大小隐状态的循环模型（RetNet、Linear Attention、经典 SSM、以及我方旧版固定状态 EMA `UCMC-Ω`）。

#### (2) 数学原理、精确公式/定理与证明深度
- **真实数据 AR 归因公式（Sec. 3.1 & App. C.1, p.5, 20）**：将验证集按上下文重复且训练出现 $\le 1250$ 次的 bigram 尾词切分为 **AR Hits（占 6.4% token）** 与其他 token（93.6%），AR 解释差距占比定义为 $\min\!\left(\frac{(l_H^m - l_H^M)p_H}{l^m - l^M},\, 1.0\right)$。
- **规范模型 BaseConv（Definition 4.1, Eq. 1, p.6; Algorithm 7, p.36）**：
  $$y := (u W_\ell + b_1^\ell) \odot (h^\ell * u + b_2^\ell)$$
  其中线性映射在理论上限制为 Kaleidoscope 矩阵（Definition H.3 & H.17, p.33, 45），单层需 $\tilde O(N'd')$ 参数与时间（Proposition H.6, p.36）。
- **五大核心定理与完整证明（全论文最硬核之处，App. H p.32–64）**：
  1. **Theorem 4.2 / Theorem H.21（算术电路普适等价，p.7, 46–48）**：任意 $(nd, s, \Delta, w)$-算术电路 $C$ 可被 $(n, O(\Delta\log w), d, O(w), d)$-`BaseConv` 模拟（通过构造 shift / add / remember 原语 Proposition H.8–H.10 与 Butterfly/Kaleidoscope 分解 Theorem H.19, Corollary H.20）。同时证明 BaseConv 与 Hyena 常数倍互模拟（Proposition H.12, p.42–43），并能模拟 RetNet（Corollary H.22, p.48–49）。
  2. **Proposition 4.3 / Proposition H.27（Attention 解 MQAR，p.7, 50–52）**：给定 one-hot 编码输入 $u\in\{0,1\}^{N\times 3c}$，**2 层 Attention（无需 Softmax！仅用 ALiBi 移位偏置）** 即可以 **$O(c^2)$ 参数（与序列长度 $N$ 无关）**、$O(Nc^2 + N^2c)$ 时间、$O(1)$ 层精确解决 MQAR。
  3. **Theorem 4.4 / Theorem H.37（数据无关卷积解 MQAR 的上界，p.7, 53–58）**：将串行平衡树算法（Algorithm 9）通过二进区间（dyadic intervals）+ 并行二分搜索（Algorithm 10–11, Proposition H.30）+ 排序网络（Ajtai-Komlós-Szemerédi, Lemma H.35）转为规模 $O(Nd\log^2 N)$、深度 $O(\log d\log^2 N)$ 的算术电路（Proposition H.36），再经 Theorem H.21 得到参数与时间均需 $\tilde O(N\log c)$（**随序列长度 $N$ 线性增长**）、层数 $\tilde O(1)$ 的 BaseConv 解。
  4. **Theorem 4.5 / Theorem H.38（数据相关卷积核，p.7–8, 58–64）**：若序列中不同键值交互距离数至多为 $t$，用自相关（autocorrelation）构造的输入相关卷积核可在 $O(1)$ 层、$O(t\cdot Nc)$ 参数内解 MQAR。
  5. **Corollary H.24（通信复杂度信息论下界，p.49）**：归约至单向随机通信复杂度 Index 问题（Theorem H.23, Jayram et al. 2008, $\Omega(n)$ 下界），严格证明 **RetNet 等固定状态循环模型当维度 $d \le \sqrt{N}$ 时，解决 AR 必须占用 $\Omega(N)$ 比特状态记忆**！
- **证明深度**：本单元 7 篇论文中**理论证明最严谨、最完整**的一篇（33 页纯代数/电路/通信复杂度完整证明）。

#### (3) 数值格式、编码、尺度与比特开销
- 全部语言模型预训练采用 **BFloat16**（Tables 6, 8, 10–13, 15, p.65–69）；理论分析在实数域/布尔编码 $\{0,1\}^d$ 上进行；无量化或低比特算术设计。
- Corollary H.24 给出状态存储的**信息论比特下界 $\Omega(N)$ bits**（任何低比特压缩都无法打破香农信息量墙，只能按常数因子缩放）。

#### (4) 核心算法、在线/离线开销与复杂度
- **MQAR 合成生成器（Algorithm 1, p.27）**：词表 $|C|=8192$（远超前人 $\le 40$），$D$ 个键值对前置，二次出现按幂律 $\alpha=0.1$（拟合 Pile 实测分布 Fig. 3 p.24）分布于 $[2D..N]$。
- **稀疏 BaseConv-Attention 混合器（Sec. 5, Eq. 2–3, p.9）**：仅在 6.3%–10%（3 层）插入选择性注意力 $y[i,:] = \mathrm{softmax}(q[i,:]k^\top/\sqrt{d})v \cdot f(u)[i]$：
  - Programmatic selection：重复 token id 处 $f=1$；
  - Learned selection：$f(u)[i]=\sigma(u[i,:]W)$ 取 top-$k$（$k=256$），复杂度降至次二次 $O(ndk)$，辅以稀疏惩罚 $\ell_f(u)=\frac{1}{N}\max(0,\sum f(u)[i]-k)$。

#### (5) 硬件/内核/系统实现
- 全实验基于 `EleutherAI/gpt-neox` 框架运行于 **NVIDIA A100 80GB GPU**（App. C p.20）；`BaseConv` 显式实现仅 19 行纯 PyTorch（利用 `torch.fft.rfft/irfft`），隐式实现 34 行（App. B p.18–20）。
- 未编写定制 CUDA/Triton 核，亦未报告真实推理吞吐/延迟（仅按 Appendix C 闭式公式统计理论 TFLOPs，Tables 7, 9, 14, 16 p.65–69）。

#### (6) 实验规模、模型、基准与精确量化结果
- **17 个 The Pile 预训练模型（10B tokens，70M–360M；50B tokens，1.4B；Table 1, 3, 4, 5, p.3, 17, 30）**：
  - 125M–169M（总体 PPL / AR Hits PPL / AR 解释差距%）：Attention `11.01 / 2.16 / —`，Hyena `11.60 / 5.00 / 100.0%`，RWKV `11.64 / 5.70 / 100.0%`，H3 `12.06 / 6.75 / 88.4%`，RetNet(128) `11.15 / 3.01 / 100%`，Long Conv `16.98 / 25.62 / 40.1%`；平均 **82%** 差距来自 AR Hits。
  - 351M–360M：Attention `9.44 / 1.98`，RWKV `9.79 / 3.82 (100%)`，Hyena `10.07 / 3.83 (98.2%)`，H3 `10.38 / 4.81 (65.8%)`。
  - **跨尺度震撼对比（Table 4 & 5, p.30）**：70M Attention 的 AR PPL（`2.41`）显著击败 20× 更大的 **1.4B Hyena（`3.43`）**（1.4B Attention 为 `1.91`，总体 `8.19 vs 9.65`）。
  - 7B 开源对比（Fig. 7, p.31）：1024 长度下 $P\in\{16,32,64,128,256\}$ 键值对测试，RWKV-7B 困惑度随 $P$ 急剧恶化，Llama-2-7B 保持平坦。
- **合成 MQAR 标度律（Fig. 2 & 6, p.8, 29）**：2 层模型，Attention 用恒定 $d=64$ 在 $N=64..512$ 全 100%；Hyena/H3/RWKV/BaseConv 必须 $d \ge N$ 才能突破 90%；RetNet 随键值对数 $D$ 超过 chunk 大小而要求更大维度。
- **BaseConv-Attention 混合器闭环（Table 2, p.10）**：354M BaseConv（3 层注意，6.3%）总体 PPL / AR PPL / TFLOPs：
  - 纯 Attention (360M)：`9.44 / 1.98 / 6.23`
  - 纯 BaseConv (354M)：`11.01 / 5.98 / 4.81`
  - + Random selection：`12.94 / 6.17 / 5.06`（更差）
  - + Programmatic selection：`9.54 / 2.35 / 5.06`（关闭 **85%** AR 差距）
  - + Learned selection ($k=256$)：`9.59 / 2.61 / 5.06`（关闭 **72%** AR 差距）
  - + Full attention (3 层)：**`8.59 / 1.95 / 5.10`**（反超纯 Transformer **0.85 PPL** 且 FLOPs 少 **18%**）。

#### (7) 已知局限与盲区
1. **未覆盖带 Delta Rule 的现代线性注意力（GDN / KDA）和 Mamba-1/2**（仅在附录简短提及同期匿名 Mamba/GateLoop 属于 RetNet 泛化）；不过 Corollary H.24 的 $\Omega(N)$ 信息论比特下界对任何固定状态模型仍然铁律般成立！
2. **仅评测语言建模困惑度（PPL）与合成 MQAR**，无 MMLU/GSM8K/RULER 下游任务，最大从零训练仅 1.4B。
3. **无实际 GPU 墙钟速度验证**：FFT 卷积与 sparse top-$k$ 注意力的实际硬件效率未测。
4. **Programmatic selection 仅匹配精确 bigram token id**，无法覆盖同义词/语义级模糊召回（App. C.1 p.20 自承）。

#### (8) 与我方对应方案（5.7 `UCMC-Ω v2` 及 5.6 `IntRLS-Ω + L2`）的硬核逐维对照
- **极其关键的源码级真相揭露（纠偏 `CLAIMS_VS_PRIOR_ART.md` 5.7 原有表述）**：
  - 原总表 5.7 写道“混合器按 Zoology [2312.04927] 预期召回失败”。经核查我方 `ucmc_omega_v2.py` 源码与 Zoology 原文后，必须做**精确二分**：
    1. **旧版 $O(1)$ 状态 EMA `UCMC-Ω`**（及一切纯固定状态线性循环层）：**确实直接撞死在 Zoology Corollary H.24 的 $\Omega(N)$ 通信复杂度下界上**（我方 README §5.1.5 已在 4 阶解耦实验自证其召回崩至 `1.6%–12.5%`）。
    2. **当前仓库 `ucmc_omega_v2.py` 的 `ConformalCausalMixer`**：它实际上在做显式的 $O(T^2)$ `tanh(Q K^T / sqrt(d)) * decay_mask` 矩阵乘！按 Zoology **Proposition 4.3 / H.27**（两两内积 $QK^\top$ **无需 Softmax** 即可 $O(1)$ 层解 MQAR），它并未撞上固定状态信息瓶颈，但付出了**双重隐藏代价**：(a) 因 `tanh(QK^T)` 不可核分解，彻底丧失了线性注意力的 $O(T)$ 推理速度与 $O(1)$ 状态显存；(b) 因强制乘以按头固定的指数衰减 `exp(-lambda_h (i-j))`，当查询距离超过 $1/\lambda_h$ 时匹配分数被指数压碎，在长程精确检索上依然受制于固定衰减窗口！
- **对方领先我方之处**：
  - 提供了算术电路 + 单向通信复杂度 $\Omega(N)$ 的铁律证明，以及 The Pile 17 模型真实 AR 归因与 1.4B/7B 实测；直接奠定了我方从纯 `UCMC-Ω` 转向“固定状态 L1 + 外置位平面 L2”或“混合少量精确注意力”的理论必然性。
- **我方窄增量**：
  - 我方在 5.6 路径上提出的 `IntRLS-Ω`（$O(1)$ 条件数守卫 L1）+ `BitPlane-INT4` L2（溢出外置精确键值对）并在纯 `int64` 零浮点下实现 16× MQAR 外推 100%（README §5.1.5），本质上是 Zoology 思想在**纯整数动态溢出记忆系统**中的工程化落地。

#### (9) 判定修正与方向 A 可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 5.7 的影响**：维持 **`P / U`**，**必须修正 5.7 对 Zoology 的引用措辞**——明确区分：(i) 固定状态 EMA 形态受 Zoology Corollary H.24 $\Omega(N)$ 信息论下界硬约束，必须配外置 KV 或稀疏精确注意力；(ii) `ucmc_omega_v2.py` 实际为不可核分解的 $O(T^2)$ 固定衰减 `tanh` 注意力，既非次二次复杂度又受固定衰减截断长程召回。
- **对方向 A 的可执行启示**：
  - Zoology Proposition H.27 揭示了一颗极其宝贵的宝石：**解 MQAR 根本不需要 Softmax 的 `exp()`！**两两内积 $QK^\top$ 配合简单线性/有限支集核（如我方 5.4 的 `Quad-Inner`）就足以完成精确检索。方向 A 论文可以直接把 Zoology Corollary H.24（为什么不能纯靠固定状态）与 Proposition H.27（为什么精确注意力层也不必用浮点 `exp()`）串成**第一性原理因果必然链**，自然推导出“75% 纯整数 GDN/IntRLS 线性层 + 25% 零 Softmax 纯整数 `Quad-Inner`（或单遍 `E8M0` 移位）稀疏检索层”的原生整数芯片架构！

---

### 论文 5：`2604.24715` — *Long-Context Aware Upcycling: A New Frontier for Hybrid LLM Scaling* (HyLo)

#### (1) 核心问题与适用前提
- **核心问题**：既有 Transformer→Hybrid Upcycling（MambaInLlama、Llamba、Zebra-Llama）仅保短上下文，在 16K–64K 长上下文基准（RULER）上近乎崩溃（0%–4%）。本文提出以长上下文保持为核心目标的混合架构 Upcycling 配方 **HyLo**（MLA + Mamba2 / GDN），并打通 **vLLM 2M token** 生产级推理部署（p.1–2）。
- **适用前提**：适用于具备预训练 Transformer 基座（Llama-3.2-1B/3B、Qwen3-1.7B）+ 更大规模教师模型（8B）+ ~10B tokens 长上下文 SFT 数据与多卡训练预算（8× MI300X）的离线转化场景；非零训练。

#### (2) 数学原理、精确公式/定理与证明深度
- **MLA SVD 初始化（App. A.2, Eq. 5–14, p.14–16）**：沿用 DeepSeek-V3 MLA 架构与 X-EcoMLA 初始化，对 $W_Q$ 及 GQA 展开后的拼接矩阵 $[W_K, W_V]$ 做截断 SVD（Eq. 8–12），共享旋转键投影 $W_{KR}$ 取多头均值末尾 $d_r$ 维（Eq. 13），每 token KV 缓存从 $2H_{kv}d_h$ 压缩至 $r_{kv} + d_{qk}^{\text{rope}}$（减少 >90%）。
- **GDN 初始化与递推（Sec. 3.1 Eq. 1–2 & App. A.3 Eq. 15–21, p.4, 16–17）**：GQA 展开后按重叠维度截断拷贝 $W_Q, W_K, W_V, W_O$（$d_k=\lfloor 0.75d\rfloor, d_v=2d_k$），门控/衰减/$\beta$/短卷积保持随机初始化，原样复制 MLP 与 RMSNorm。GDN 状态按门控 Delta Rule 更新（Eq. 16–18）：
  $$\tilde{S}_t = e^{g_t} S_{t-1},\quad v'_t = v_t - \tilde{S}_t^\top k_t,\quad S_t = \tilde{S}_t + k_t(\beta_t v'_t)^\top$$
- **两阶段蒸馏目标（Sec. 3.2, Eq. 3–4, p.4）**：
  - **Stage I（Enhanced-ILD, 2K 长度, 20% 数据）**：比 Zebra-Llama 新增 token-mixer 输出对齐项：
    $$\mathcal{L}_{\text{ILD}} = \sum_{\ell=1}^L \left(\|h_\ell^{(s)} - h_\ell^{(t)}\|^2 + \|a_\ell^{(s)} - a_\ell^{(t)}\|^2\right)$$
  - **Stage II（Long-Context SFT KD, 8K/64K 长度, 100% 数据）**：端到端前向 KL 蒸馏 $\mathcal{L}_{\text{SFT}} = D_{\text{KL}}(\mathrm{softmax}(z^{(s)}) \| \mathrm{softmax}(z^{(t)}))$，RoPE 配合 YaRN（×4 或 ×32）。
- **Fused Hidden-State KL（App. A.4, Eq. 22–24, p.18）**：利用 FLA Triton 分块在线 Softmax，直接从师生隐藏态 $(H^{(s)}, H^{(t)})$ 与 LM Head 权重计算 KL 而不物化 $(T,V)$ logit 矩阵，消除 64K×128K 词表下 `2 × 16 GB = 32 GB` 峰值显存墙。
- **证明深度**：纯系统与训练配方工程论文，无数学定理证明。

#### (3) 数值格式、编码、尺度与比特开销
- 全程 **BF16** 混合精度（App. A.1.2, A.4.5 p.14, 19），无权重量化或整数化。
- KV Cache 压缩完全靠**架构级低秩 MLA + 线性层无 KV Cache** 实现：Llama-1B 占原 KV **3.9% / 7.8%**，Llama-3B 占 **2.0% / 4.7%**，Qwen3-1.7B 占 **3.9% / 7.8%**（Tables 2–4, p.6–7）。
- 参数量因引入 GDN（每层约 $6d^2$ 参数）反而比原基座略微膨胀（如 Llama-3.2-1B → 1.5B–1.7B，Llama-3.2-3B → 3.7B–4.3B，Qwen3-1.7B → 2.1B–2.3B，Table 7 p.14）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线训练开销**：Stage I（20% 数据 2K）+ Stage II（10B tokens，64K 长度，8× AMD MI300X, FSDP FULL_SHARD）。64K 显存压至 **54.2 GiB**（8B 教师 + Fused KL Hidden + Act checkpoint，vs 朴素 KD / Fused KL-only 均 OOM，Table 1 p.5）。
- **在线复杂度**：线性层（Mamba2/GDN）$O(T)$ 预填充、$O(1)$ 固定状态解码；MLA 层保留 $O(T^2)$ 预填充与压缩潜空间 $O(T)$ KV 增长（因此 2M 长度下 6MLA22M2 仍比 14MLA14M2 快 2.2×）。

#### (5) 硬件/内核/系统实现
- **训练栈**：PyTorch FSDP + FLA (`flash-linear-attention`) Triton chunked GDN（chunk=64 WY 表示）+ `FusedKLDivLoss` + Liger Fused Linear CE。
- **推理栈（vLLM 集成，Sec. 3.4 & 4.4, Fig. 5, p.5, 9）**：扩展 vLLM 调度器以异构管理固定大小 Mamba/GDN 状态与分页 MLA 压缩 KV 缓存，在 **8× AMD MI300X（TP=8, bs=1）** 实测 8K–2M 长度：
  - 原版 Llama-3.2-3B 在 >64K 即 OOM；HyLo 成功跑通 **2M token**（30× 上下文扩展）；
  - 6MLA22M2 在 8K–64K 维持平坦 TPOT，2M 时 prefill 快 14MLA14M2 约 **2.2×**、decode 吞吐快约 **2×**；
  - 诚实披露工程缺口（Sec. 3.4 p.5）：因压缩 latent 维度不被现有 FlashAttention 支持，部分注意力路径不得不回退至 PyTorch kernel，且短上下文（8K–32K）TPOT 慢于稠密 Llama 3B。

#### (6) 实验规模、模型、基准与精确量化结果
- **Llama-3.2-1B（64K 训练，Table 2 p.6）**：
  - `HyLo-4MLA12GDN`（3.9% KV）：常识均分 `51.2`，RULER 8K/16K/32K/64K = `52.5 / 48.3 / 44.5 / 40.8`，GSM8K `37.5`（对比 Zebra-Llama `0.1`、Llamba `0.0`、MambaInLlama `0.0`）。
  - `HyLo-8MLA8GDN`（7.8% KV）：常识 `51.8`，RULER 64K `41.6`，GSM8K `39.4`。
- **Llama-3.2-3B（64K 训练，Table 3 p.6）**：
  - `HyLo-6MLA22GDN`（2.0% KV）：常识 `57.2`，RULER 8K–64K = `68.2 / 62.1 / 55.7 / 46.3`，GSM8K `56.0`（对比 Zebra-Llama `0.3`、M1 `17.4`）。
  - `HyLo-14MLA14GDN`（4.7% KV）：常识 `57.9`，RULER 64K `52.0`，GSM8K `58.9`。
- **Qwen3-1.7B（64K 训练，仅 10B tokens，Table 4 p.7）**：
  - `HyLo-7MLA21GDN`（3.9% KV）：常识 `55.4`，RULER 64K `30.5`，GSM8K `73.3`；
  - `HyLo-14MLA14M2`（7.8% KV）：常识 `55.7`，RULER 64K `33.1`，GSM8K `73.5`；
  - 显著击败 200B–400B 从零预训练的 Jet-Nemotron-2B（RULER 64K `14.1`, GSM8K `19.4`）和 HypeNet（RULER 64K `16.4`, GSM8K `1.1`）。
- **关键消融（Tables 5–6, Fig. 3–4, p.7–9）**：
  - Enhanced-ILD 令 GSM8K 大涨 `+5.4` 至 `+6.3` 分（如 8B `66.3 → 72.4`）；
  - 8B 教师较无教师提升 RULER-64K `+22` 分（`37.9 vs 15.4`）；
  - **NoPE 失败记录（Table 5 p.8）**：1B-4MLA12M2 w/ NoPE 在 8K 达 `51.1`（高于基线 44.1），但在 16K/32K/64K 暴跌至 `4.8 / 1.4 / 0.0`（后被 Gordian 破解）。

#### (7) 已知局限与盲区
1. **长上下文训练损伤短上下文与数学推理**：对比 8K vs 64K 训练，GSM8K 明显下滑（如 3B 6MLA22M2 `66.3 → 51.6`，14MLA14M2 `71.0 → 40.9`，Table 3）。
2. **仅评测至 64K（RULER），超 64K 依赖 YaRN 外推很快退化**（如 Gordian Table 3 实测 HyLo 3B 6/22 在 256K 跌至 36.0、Qwen 7/21 在 256K 跌至 9.2）。
3. **采用均匀/固定层选择（未优化检索层位置）**，且从步骤 0 即对 2K 初始化施加 32× YaRN，后续被同组 Gordian 证明次优（差 8–11 分）。
4. **参数膨胀 + 仍为全 BF16 + 需 10B tokens 大教师蒸馏**。

#### (8) 与我方对应方案（5.8 零训练换壳 + `UCMC-CleanEngine`）的硬核逐维对照
- **对方领先我们之处**：
  1. **真实架构级长上下文转换与 2M 推理闭环**：HyLo 给出完整 vLLM TP=8 生产级 2M-token 部署、64K RULER 13 任务系统评测和 64K logit-free 蒸馏显存优化；我方 5.8a 的 `UCMC-CleanEngine` 仅在 HF eager 上测了 32K 合成 NIAH（3 个数字检索题），且 `Qwen2.5-7B` 0/3 失败。
  2. **MLA+GDN 架构级 KV 压缩与我方 KV 位平面压缩本质解耦**：HyLo 靠结构砍掉 75% 注意力层 + 低秩 MLA 压掉 >90% KV 体积（仍为 BF16），不会像我方固定边界惊奇度驱逐那样在偏置敏感模型上直接丢失针信息。
- **我方窄增量与差异点**：
  1. **真正零训练开销**：HyLo 转换一个 3B 模型需 10B tokens + 8B 教师 + 8× MI300X 训练；我方 `ucmc_converter.py` / `UCMC-CleanEngine` 转换仅需数分钟离线量化/重打包，零梯度、零数据。
  2. **数值精度维度互补**：HyLo 全程 BF16，我方的列式 `INT4+E8M0` 权重与位平面 KV 压缩理论上可直接正交叠加在 HyLo/Gordian 产出的 MLA latent 与 GDN 线性投影之上，实现“结构压 97% × 量化再压 4×”。
- **本质重叠**：目标都是“复用已有预训练 Transformer 权重并大幅压缩长上下文 KV 显存”。

#### (9) 判定修正与方向 A 可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 5.8 的影响**：强化 5.8a 降级为 **`P / F`** 的依据——存量 Transformer 真正低 KV 长上下文“换壳”已被 HyLo / Gordian 用蒸馏走通至 64K–2M，而我方零训练换壳既在代数等价性上自审未过（`all_layers_bit_exact_pass=false`），又未实现架构级长上下文替换。
- **对方向 A 的可执行启示**：
  - HyLo 的 **Fused Hidden-State KL（不物化 $T\times V$ logits）** 非常值得引入我方纯整数训练/蒸馏管线（`pure_int_train.py`）：在 196K 长上下文纯整数训练中，同样存在 $T\times V$ logit 显存墙，将其与我方单遍 `E8M0` 移位在线 Softmax 结合，即可做到零浮点、零 logit 物化的长上下文纯整数交叉熵/KL 蒸馏！

---

### 论文 6：`2506.06607` — *Training-Free Tokenizer Transplantation via Orthogonal Matching Pursuit*

#### (1) 核心问题与适用前提
- **核心问题**：如何在**完全零训练（零梯度更新）**条件下，将供体模型 $M_{\text{donor}}$ 的 tokenizer 词表 $V_{\text{donor}}$ 移植到基础模型 $M_{\text{base}}$（原词表 $V_{\text{base}}$），从而解决跨词表知识蒸馏、投机解码、模型融合与领域词表扩展的词表不对齐障碍（p.1–2）。
- **适用前提**：需要两套词表存在非空共享子集 $V_\cap = V_{\text{base}} \cap V_{\text{donor}}$（字节级/Unicode 完备 BPE 天然满足，实验重叠率 54%–86%），且两模型存在可访问的输入（及输出）嵌入矩阵；**要求两模型数字分词策略一致才能保住数学推理能力**（Sec. 4.4 p.7–9）。

#### (2) 数学原理、精确公式/定理与证明深度
- **两步稀疏系数迁移公式（Sec. 3.1–3.2, Algorithm 1, p.3–4）**：
  - 共享词 $t \in V_\cap$ 直接复制 $e_t^{(\text{new})} = e_t^{(\text{base})}$；
  - 未见词 $t \notin V_{\text{base}}$，在供体空间以共享词为字典 $\Phi = \{e_j^{(\text{donor})}\}_{j\in V_\cap} \in \mathbb{R}^{d_{\text{donor}}\times |V_\cap|}$，用正交匹配追踪（OMP）求 $k$-稀疏逼近：
    $$\min_{x\in\mathbb{R}^{|V_\cap|}} \|e_t^{(\text{donor})} - \Phi x\|_2 \quad \text{s.t.}\quad \|x\|_0 \le k$$
  - 将无量纲带符号系数 $x_\Lambda$ 直接迁回基座空间（**无需 $d_{\text{donor}} = d_{\text{base}}$**）：
    $$e_t^{(\text{new})} = \sum_{j\in\Lambda} x_j\, e_j^{(\text{base})}$$
  - 相比 FOCUS / WECHSEL 等凸组合方法，OMP 允许**负系数**（App. A.1 Fig. 1 p.16 给出直观多语种分解示例），探索更大的线性子空间而非局限于锚点凸包。
- **几何辩护（Sec. 3.3, p.5）**：依赖两个经验/经典前提——(a) 独立训练词嵌入共享近似正交对齐 $U\in\mathbb{R}^{d_{\text{base}}\times d_{\text{donor}}}$（$U e_j^{(\text{donor})}\approx e_j^{(\text{base})}$）；(b) 字典满足低相干/RIP 时 OMP 具稀疏恢复稳定性 $\Rightarrow U e_t^{(\text{donor})} \approx \sum \alpha_j U e_j^{(\text{donor})} \approx \sum \alpha_j e_j^{(\text{base})}$。作者明确说明仅作概念解释，**未提供严格数学证明**。

#### (3) 数值格式、编码、尺度与比特开销
- 标准浮点嵌入矩阵操作；不压缩词表体积，不改变权重位宽，无量化或位平面编码。

#### (4) 核心算法、在线/离线开销与复杂度
- **增量 QR 分解优化（Sec. 3.2, p.4）**：维护已选原子的 $\Phi_{t-1}=Q_{t-1}R_{t-1}$，每步新增一列仅做正交投影 $\hat q = \phi_{\lambda_t} - Q_{t-1}Q_{t-1}^\top \phi_{\lambda_t}$、归一化与 $R$ 更新（定期重正交化保数值稳定），**将单次迭代最小二乘复杂度从 $O(td^2)$ 降至 $O(td)$**。
- **离线实测耗时（Sec. 4.6, p.9）**：Qwen→Llama (1B) 重构 ~41,000 个未见 token，**单张 NVIDIA H100 仅需 `38s`（$k=8$）和 `74s`（$k=32$）**；对比 CLPTransfer / FOCUS 在 CPU 需 **~9 小时**，ZeTT 需 **8×H100 39 小时元训练** + 2 分钟应用。
- **在线开销**：**0**（完全离线一次性替换嵌入矩阵，推理架构零变动）。

#### (5) 硬件/内核/系统实现
- 已开源集成至 **`mergekit-tokensurgeon`**（Arcee AI `mergekit`, App. A.2 Table 6 p.17），基于 PyTorch + HuggingFace `transformers==4.50.0` + `lm-eval-harness==0.4.8`。无定制 CUDA/Triton 内核。

#### (6) 实验规模、模型、基准与精确量化结果
- **任务 1：Llama3 → Mistral NeMo 12B**（重叠率 ~54%，71k/131k，Table 2 p.7）：
  - 基线 NeMo：MMLU `64.52%`, ARC-C `58.11%`, GSM8K `55.88%`, Lambada `78.19%`, WikiText `0.5296` bpb；
  - **OMP-K64**：MMLU **`62.22%` (-3.57%)**, ARC-C `52.73%` (-9.25%), GSM8K **`14.63%` (-73.81%)**, Lambada `68.95%`, WikiText `0.7417` (+40.05%)；
  - 对比：ZeroEmbed MMLU `58.52%` (-9.29%)，MeanEmbed `59.36%` (-8.00%)，FOCUS 崩至 `22.99%` (WikiText `5.8441`)。
- **任务 2：Qwen2.5 → Llama-3.2-1B**（重叠率 ~86%，110k/128k，Table 3 p.8）：
  - 基线 Llama：MMLU `36.73%`, ARC-C `36.26%`, GSM8K `6.75%`, Belebele `28.13%`, WikiText `0.6605`；
  - **OMP-K64**：MMLU **`36.40%` (-0.89%)**, ARC-C **`36.26%` (+0.00%)**, GSM8K **`1.44%` (-78.65%)**, Belebele `27.04%`, WikiText `0.7159` (+8.38%)；
  - 对比：CLPTransfer MMLU `22.95%` (WikiText `6791.6`)，FOCUS `26.95%`，WECHSEL `23.14%`，ZETT `26.34%`。
- **任务 3（数字分词归因对照）：Mistral NeMo → Qwen2.5-7B**（同为单数字分词！Table 4 p.9）：
  - 基线 Qwen：MMLU `71.96%`, GSM8K `82.64%`, WikiText `0.5847`；
  - **OMP-K64**：MMLU **`70.64%` (-1.83%)**, GSM8K **`78.01%` (-5.60%)**（对比失配时的 >73% 暴跌！）, WikiText `0.6781` (+15.97%)。
- **轻量继续预训练（DCLM 2B tokens, Table 5 p.10）**：OMP-K64（需小学习率 `4e-7` vs 基线 `5e-6`）在 Qwen→Llama 上将 MMLU 拉升至 `37.25%`（+1.4% 超原基线），WikiText 压至 `0.6730`，但跨语言 XNLI 从 `34.30%` 微降至 `33.88%`。

#### (7) 已知局限与盲区
1. **数字分词失配致命伤**：单数字 vs 三位分块数字分词间零训练移植导致 GSM8K 暴跌 74%–79%，无法通过增大 $k$ 修复。
2. **中等重叠率下（54%）仍有明显退化**：ARC-C 掉 9.25%、WikiText bpb 涨 40%、AGIEval 掉 15.83%，远非“无损”。
3. **仅处理嵌入层移植，未触及输出头 `lm_head` 的独立精度压缩、量化或跨架构权重整合**（注：论文对 untied `lm_head` 是否同样做 OMP 移植表述简略，核心公式仅写 $E^{(\text{new})}$）。
4. **完全依赖共享词锚点集 $V_\cap$ 与近似正交性假设**；若供体和基座预训练分布差异极大，正交假设变弱。

#### (8) 与我方对应方案（5.8b 共享嵌套词表）的硬核逐维对照
- **核心发现：这是一个严重的“先驱错配”！**
  - `2506.06607` 做的是**跨模型异构词表迁移（Tokenizer Transplantation）**——解决“把模型 A 的词表无训练换给模型 B，以便做跨词表蒸馏/投机解码/融合”；
  - 我方 `5.8b`（文章 24 第四节“共享嵌套词表”）做的是**单模型内部绑定权重 `embed_tokens` 与 `lm_head` 的列式位平面非对称精度共享**——解决“已绑定词表压缩时，`embed` 4-bit 够用而 `lm_head` 需 8-bit 的精度–显存两难”，把同一份物理 Radix-16 矩阵按 `P0`（4b）和 `P0+P1`（8b）复用。
  - **二者解决的问题、输入前提、数学工具与应用场景完全不同，不存在先驱覆盖关系！**
- **我方 5.8b 的真实对标与短板**：
  - 5.8b 的真正先驱是 **Any-Precision LLM (`2402.10517`)** 与 **MatQuant (`2502.06786`)** 等嵌套位平面存储（单副本多精度按需读片）+ 经典 **Tied Embeddings**；在 tied `embed`/`lm_head` 上按不同切片深度读取属于直接应用组合（**P**）。
  - 我方 5.8b 目前的实证极其单薄：仅在 `Qwen3-1.7B` 上报告了 `593.5 → 301.4 MB (1.97×)` 与 `Step0 = 100% (4/4), KL0 = 0.0149`，**完全没有**像 `2506.06607` 那样的 WikiText / MMLU / ARC / GSM8K / 多语言全套基准评测！

#### (9) 判定修正与方向 A 可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 5.8 的影响**：必须将 `5.8` 拆分为 `5.8a` 与 `5.8b`！
  - `5.8b`（共享嵌套词表）判定修订为 **`P / U`**，并将错配的最接近先驱从 `[2506.06607] / [2401.10491]` **更正为 `Any-Precision [2402.10517] / MatQuant [2502.06786]`**，同时标明当前仅 4 步/单小模型实证（`U`）。
- **对方向 A 的可执行启示**：
  - 若未来方向 A 做异构模型统一部署/投机解码（如 0.5B 纯整数草稿模型 + 70B 校验模型，或跨家族权重整合），`2506.06607` 的 OMP 零训练移植可以作为**无损词表前置对齐层**（仅需几十秒）与我方 `5.8b` 的 Radix-16 嵌套词表存储串行组合——但务必在原生整数模型设计时统一数字分词策略（优先单数字分词），彻底规避数字几何错位坑。

---

### 论文 7：`2401.10491` — *Knowledge Fusion of Large Language Models* (FuseLLM)

#### (1) 核心问题与适用前提
- **核心问题**：如何将多个**异构架构、不同词表、不同预训练语料**的源 LLM（如 Llama-2、OpenLLaMA、MPT）的集体知识和各自优势融合成**单个目标 LLM**，从而既避免多模型集成（Ensemble）推理时的 $K\times$ 显存与延迟灾难，又突破权重平均（Weight Merging）要求参数空间严格同构的局限（p.1–2）。
- **适用前提**：需要白盒访问全部 $K$ 个源模型的 next-token 概率分布、一个覆盖各领域的高质量继续训练语料（如 MiniPile 1.8B tokens），以及对目标模型进行单 epoch 轻量继续训练的计算资源（8× A100 33 小时）；**非零训练**。

#### (2) 数学原理、精确公式/定理与证明深度
- **序列分布矩阵视角（Sec. 3.1–3.2, Eq. 1–5, p.3–4）**：
  - 将标准 CLM 改写为预测分布矩阵 $P_t^\theta \in \mathbb{R}^{N\times V}$ 与 one-hot 标签矩阵 $O_t\in\{0,1\}^{N\times V}$ 的散度 $\mathcal{L}_{\text{CLM}} = -\mathbb{E}_{t\sim\mathcal{C}}[D(P_t^\theta, O_t)]$（Eq. 2，当 $D$ 为 KL 时等价于交叉熵）。
  - 提取 $K$ 个源模型的分布矩阵 $\{P_t^{\theta_j}\}_{j=1}^K$，对齐后融合为 $P_t = \mathrm{Fusion}(P_t^{\theta_1}, \dots, P_t^{\theta_K})$（Eq. 3），构造融合损失 $\mathcal{L}_{\text{Fusion}} = -\mathbb{E}_{t\sim\mathcal{C}}[D(Q_t, P_t)]$（Eq. 4），总目标（Eq. 5）：
    $$\mathcal{L} = \lambda \mathcal{L}_{\text{CLM}} + (1-\lambda)\mathcal{L}_{\text{Fusion}}$$
    经验固定 $\lambda = 0.9$（App. H Table 11 p.16–17 显示动态退火与静态 $\lambda=0.9$ 基本打平）。
- **两维 Token 对齐（Sec. 3.3 & App. A, Fig. 3, p.5, 14）**：
  - 序列维：动态规划最小编辑代价对齐不同分词器切出的 token 序列；
  - 词表维：将 Fu et al. (2023) 的精确匹配（EM，不匹配即退化为 one-hot）放宽为**最小编辑距离（MinED）**，如把 `gets` 映射至 `get`、`immediately` 映射至 `immediate`，显著减少分布信息损失（Table 5 p.8 证实 MinED 全面优于 EM）。
- **基于文本级交叉熵的融合函数（Sec. 3.3, p.5）**：以各源模型相对金标文本的交叉熵作为置信度度量，提出 **MinCE**（逐样本选 CE 最低的源分布矩阵）与 **AvgCE**（按 CE 加权平均）。Table 5 显示 MinCE 显著优于 AvgCE（BBH `41.75 vs 41.04`），因直接加权平均会模糊各源模型的独特长板。
- **证明深度**：纯方法论与实验研究，无形式化理论定理或收敛界证明。

#### (3) 数值格式、编码、尺度与比特开销
- 标准浮点训练与推理（7B 规模，未涉及低比特量化或纯整数表示）。
- **隐蔽离线存储开销极大**：离线需对 1.8B tokens 语料由 $K$ 个源 LLM 跑前向并保存/流式对齐每个 token 的词表分布矩阵（通常需截断 top-$k$ 稀疏存储，否则全词表分布将达数十 TB）。

#### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 1（p.5）**：(1) 用某源模型初始化目标模型 $M_t$；(2) 对语料中每段文本运行 $K$ 个源 LLM 得 $\{P_t^{\theta_j}\}$；(3) MinED 两维对齐；(4) MinCE/AvgCE 融合得 $P_t$；(5) 最小化 Eq. 5 更新 $M_t$。
- **离线成本**：在 MiniPile（1M 文档，1.8B tokens，<0.1% Llama-2 预训练量）单 epoch 继续训练，**8× NVIDIA A100 40GB 耗时约 33 小时**（bs=128, seq=2048, lr=1e-5, cosine, warmup 0.008, App. C p.15），另加 $K$ 个源模型前向推理与 DP-MinED 对齐耗时。
- **在线开销**：**0**（最终产物为单一标准 7B 目标模型，推理复杂度与原 Llama-2 7B 完全一致）。

#### (5) 硬件/内核/系统实现
- 基于 `HuggingFace Transformers` + `FlashAttention` + sequence packing 实现于 8× A100 40GB；无定制 CUDA/Triton/RTL 内核，无推理延迟/吞吐改进。

#### (6) 实验规模、模型、基准与精确量化结果
- **主实验：Llama-2 7B + OpenLLaMA 7B + MPT 7B → 目标 Llama-2 7B（42 项任务，Tables 1–3, p.7）**：
  - **BBH（27 任务 few-shot CoT EM, Table 1）**：OpenLLaMA `33.87`，MPT `33.38`，Llama-2 `39.70`，Llama-2 CLM `40.44 (+1.86%)`，**FuseLLM `41.75 (+5.16%)`**；且仅需 **0.52B tokens** 即达 CLM 1.57B tokens 峰值（**3.9× token 加速**，Fig. 2 p.8）。
  - **CommonSense（5 任务 0-shot, Table 2）**：Llama-2 `63.76`，CLM `63.86 (+0.16%)`，**FuseLLM `64.56 (+1.25%)`**（ARC-c +2.40%, OBQA +2.71%）。
  - **MultiPL-E（10 编程语言 pass@1, Table 3）**：Llama-2 `14.63`，CLM `14.83 (+1.37%)`，**FuseLLM `15.56 (+6.36%)`**（但仍明显低于源模型 OpenLLaMA `18.11` 与 MPT `17.26`）。
  - **额外 5 项生成任务（Table 8 p.15）**：TriviaQA `52.46 → 54.49 (+3.87%)`，DROP `27.25 → 28.97 (+6.31%)`，LAMBADA `73.28 → 73.72`，SciBench `0.14 → 1.65`。
- **对比单教师大尺寸 KD（Table 6 p.9）**：3×7B FuseLLM（BBH `41.75`, +5.16%）超过 Llama-2 13B→7B 蒸馏（`40.88`, +2.97%），印证异构多样性红利。
- **对比同构 Ensemble & Weight Merging（Pythia-1B 3 领域，0.1B 融合语料，Table 7 p.9）**：平均 BPB↓ FuseLLM **`0.7034`** < Weight Merging `0.7112` < Ensemble `0.7262` < 原 Pythia `0.7275`。
- **对比 LLM-Blender（Table 9 p.15）**：BBH `41.75` vs Rank `37.17` / Rank&Fuse `24.48`。
- **指令微调模型融合（Vicuna Bench GPT-4 打分, Table 10 p.16）**：Llama-2 Evol-Instruct `7.88` → CLM `8.03 (+1.90%)` → **FuseLLM `8.16 (+3.55%)`**。
- **反例/失效审计（Table 12 p.17）**：以最强的代码源模型 OpenLLaMA (`18.11`) 为目标时，因 MiniPile 代码占比仅 ~7.59%，CLM 跌至 `17.13`，FuseLLM 虽救回至 `17.75` 仍**低于原版 OpenLLaMA**。

#### (7) 已知局限与盲区
1. **强依赖继续训练语料分布**：语料某领域占比不足（如代码仅 7.59%）不仅学不到源模型上限，甚至令强目标模型倒退（Table 12）；BBH 上 Geometric Shapes (`34.4 → 22.8`) 和 Word Sorting (`12.8 → 7.6`) 出现剧烈退化。
2. **启发式 MinED 对齐有噪声**：纯字符串编辑距离对齐（如 `get`↔`gets`）无视词性/时态与跨语种语义差异，遇到更异构词表（如中文/代码/多模态）误差更大。
3. **仅 7B 规模、短上下文（2048）与全浮点**：未验证长上下文、架构转换（Transformer→Hybrid）或低比特量化。
4. **需要继续训练 + 昂贵的源模型分布提取与对齐存储**。

#### (8) 与我方对应方案（5.8 零训练换壳 / `ucmc_converter.py` 模型代数）的硬核逐维对照
- **清晰划界（纠正笼统对照）**：
  - FuseLLM 解决的是**多异构模型知识融合进单一稠密目标模型**（需 1.8B tokens 轻量训练，产出一个变强的 7B 模型）；
  - 我方 `5.8a`（文章 24 `Theorem S10`）解决的是**单个存量模型零训练重排进 UCMC 统一算子/容器**；而我方 `ucmc_converter.py` docstring 中提到的 `merge_ucmc_conformal_union` / `transplant_ucmc_skill_field` 才是功能上与 FuseLLM / 模型融合相邻的模块，但目前仓库中这部分“零训练模型代数”既缺乏跨 42 项真实 LLM 基准的硬实证，也无法做到像 FuseLLM 那样跨异构架构（Llama-2 + MPT + OpenLLaMA）提升真实 BBH/MultiPL-E 能力。
- **对方领先我方之处**：在 7B 异构三模型 × 42 项真实推理/常识/代码基准上验证了可复现的能力超越（包括打败 13B 单师 KD、同构 Weight Merging 和 LLM-Blender）。
- **我方窄增量**：提供统一的 `.ucmc.allint4` 容器规范与单模型零训练转换工具链（不需 33h 8×A100 训练），但只做格式/算子重封装与压缩，**并不创造或融合跨模型新智能**。

#### (9) 判定修正与方向 A 可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 5.8 的影响**：
  - 将 `FuseLLM [2401.10491]` 移出 `5.8b`（共享嵌套词表，完全无关），仅保留作为 `5.8a` / `5.9`（统一整合多模型与跨模型知识迁移）的先驱参照——明确我方零训练换壳/容器整合**只做到无重训格式封装与有损压缩，远未达到 FuseLLM 的异构能力融合高度**。
- **对方向 A 的可执行启示**：
  - 若方向 A 要落地“**原生纯整数架构的冷启动知识迁移**”（避免从零烧万亿 token 预训练纯整数大模型），最务实的路径是：**HyLo/Gordian 的架构级 Upcycling（Enhanced-ILD + 早期去 RoPE）+ FuseLLM 的多异构源模型 MinCE 分布融合（配合 HyLo 的 Fused Hidden-State KL 消除 logit 显存墙）+ 我方纯整数 QAT/位平面微调**。不要幻想靠“零训练代数换壳”绕过预训练/蒸馏——7 篇文献一致证明，凡涉及架构替换（去 RoPE / 换线性层）或跨模型融合，适量蒸馏（1.8B–11B tokens）是绕不过的物理成本！

---

## 二、对 `CLAIMS_VS_PRIOR_ART.md` 判定修正建议汇总

| 原条目 | 原判定 | 建议修正判定 | 核心修正理由（基于本次全文精读 + 源码核验） |
| :--- | :---: | :---: | :--- |
| **5.7** UCMC 去 RMSNorm/RoPE/Softmax | `P / U` | **维持 `P / U`（修订先驱归因与源码边界）** | (1) 去 RMSNorm 已被 DyT（70B×200B）与 Derf（16 函数四性质）强覆盖，且 DyT Table 9 已示警 Fixup/SkipInit 类静态缩放后期掉点；(2) 去 RoPE 已被 Gordian（3B×104.5B + 8 个 1B–8B 混合模型）强覆盖，且 Gordian App. F 证明固定衰减核（Lightning）窗外弱；(3) **关键纠偏**：`ucmc_omega_v2.py` 实为不可核分解的 $O(T^2)$ `tanh(QK^T)*decay` 注意力（按 Zoology Prop. 4.3 不撞状态瓶颈，但失掉线性复杂度且被固定衰减截断远端），真正撞死在 Zoology Corollary H.24 $\Omega(N)$ 通信下界的是旧版固定状态 EMA `UCMC-Ω`；(4) 原型仍含浮点 `tanh/exp/div`，最大满训仅 1.03B×600 步。 |
| **5.8** 零训练无损换壳 + 共享嵌套词表 | `P` | **拆分为 `5.8a` (`P / F`) 与 `5.8b` (`P / U`)** | **必须拆分并纠正先驱错配**：<br>• **5.8a（零训练无损换壳 `Theorem S10`）→ `P / F`（部分证伪）**：RMSNorm 吸收与 $W_OW_V$ 合并属平凡线性代数（P）；文章 24 自身已证伪“逐比特无损”（`Qwen3-8B` L35 `max_abs_diff=0.01123`，`all_layers_bit_exact_pass=false`）且 `UCMC-CleanEngine` 在 `Qwen2.5-7B` 上 NIAH `0/3`（F）；真正架构级低 KV 长上下文转换已被 HyLo/Gordian 用蒸馏走通。<br>• **5.8b（共享嵌套词表）→ `P / U`**：原表所列 `[2506.06607]`（跨模型 OMP 词表移植）与 `[2401.10491]`（FuseLLM 多师融合）与 5.8b **先驱错配**！5.8b 真正最近邻先驱为 **Any-Precision [2402.10517] / MatQuant [2502.06786]** 的单副本嵌套位平面存储（P），且当前仅 `Qwen3-1.7B` 4 步/Step0 实证，缺全量基准评测（U）。 |

---

## 三、全单元横向对比总表（我方方案 + 全部 7 篇论文 × 核心维度）

| 方案 / 论文 | 目标问题与范式 | 消除/改造的组件 | 核心数学机制 / 定理 | 训练 / 离线成本 | 数值格式与比特/KV 开销 | 硬件实现与真实速度 | 最大实验规模与代表性量化结果 | 核心局限 / 盲区 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **我方 5.7** (`UCMC-Ω v2`) | 原生纯整数无浮点架构 | 去 RMSNorm / RoPE / Softmax / SwiGLU | $\gamma_\ell=1/\sqrt{2L}$；$O(T^2)$ `tanh(QK^T)*exp(-λΔt)`；`a⊙(b/(1+|b|))`（无定理） | 从零训练（309M×1k步 / 1.03B×600步 / 64.77B×15步） | 线性层 INT4+E8M0；**原型混合器仍用 FP32 `tanh/exp/div`**；KV 非 $O(1)$ | 某国产芯片（1–64 卡）+ Yosys 7nm/130nm 综合（非流片） | 309M/1.03B 4× 外推 val loss 胜基线（0.9114/1.1392）；64.77B 15 步 0 NaN | **无满训、无下游基准**；混合器实为 $O(T^2)$ 不可核分解且固定衰减伤长程；静态 $\gamma_\ell$ 缺长训验证 |
| **我方 5.8a** (`Theorem S10` + CleanEngine) | 存量模型零训练换壳 + 32K 冷归档 | 吸收 RMSNorm $\gamma$、合并 $W_OW_V$、加轻阻尼 $\lambda$ | 线性代数重排 + $e^{(-\lambda+i\theta)\Delta t}$ + 惊奇度冷归档 | **零训练**（离线重打包 ~78s） | 权重 INT4（4.57 GB/8B）；归档 KV ~46 MiB（94.9× 压） | H20 PyTorch / 部分 Triton 核（兼容入口保留浮点包装） | Qwen3-8B 3 层 `cos=1.000000` 但 **L35 `max_abs=0.01123` FAIL**；Qwen3/Llama3.1 NIAH 3/3；**Qwen2.5-7B 0/3** | 非逐比特无损（已自证 `false`）；未改变 Attention 架构；偏置敏感模型 NIAH 崩溃 |
| **我方 5.8b** (共享嵌套词表) | 同模型 tied `embed`/`lm_head` 省显存 | 词表物理单副本按列竖切 | Radix-16 位平面：`embed` 读 `P0`(4b)，`lm_head` 读 `P0+P1`(8b) | **零训练**（离线切片） | 词表显存 `593.5 → 301.4 MB`（**1.97×**） | Python / CPU-GPU 原型 | Qwen3-1.7B：`Step0=100% (4/4)`，`KL0=0.0149` | 仅限绑定词表；仅 4 步/单 1.7B 模型玩具验证，缺 PPL/MMLU 全量评测 |
| **DyT** (`2503.10622`) | 去归一化 Transformer（从零训） | 仅替换 LN / RMSNorm | $\gamma\tanh(\alpha x)+\beta$（归纳 LN S 型曲线；$\alpha \propto 1/\mathrm{std}$；无定理） | 全量从零预训练（LLM 200B tokens） | BF16；每层 +1 标量 $\alpha$ | H100 BF16；`torch.compile` 后与 RMSNorm **延迟完全打平**（0.3s vs 0.3s） | **LLaMA 7B–70B × 200B**：15 任务均分全打平（70B `0.549/1.45`）；ViT-L +0.5% | 不能替 BN（ResNet50 掉 7.3%）；LLM 需按宽度调双套 $\alpha_0$；编译后无加速；保留 RoPE/Softmax/BF16 |
| **Derf** (`2512.10938`) | 超越归一化的点态替代（从零训） | 仅替换 LN / RMSNorm / GN | $\gamma\,\mathrm{erf}(\alpha x+s)+\beta$；四大性质控制变量 + 16 函数搜索 | 全量从零预训练（GPT-2 300k 步） | BF16（wav2vec 用 FP32）；每层 +2 标量 | 自定义 Triton 核（dim=15k：Fwd `0.42ms` 平，Bwd `0.73 vs 0.74ms`） | ViT-L **83.8%** (+0.7%)；DiT-XL FID **18.92** (-1.02)；wav2vec/DNA 全胜；GPT-2 124M `2.94` 打平 LN | LLM 仅测 124M 且未超 LN；依赖超越函数 `erf`；训练 loss 高于 Norm（增益靠隐式正则化） |
| **Gordian** (`2612.18111`) | RoPE→NoPE 长上下文混合 Upcycling + 预训练 | 75%/50% 注意力换 GDN/KDA，剩余换 **NoPE MLA** | 早期随机去 RoPE + CARVE 后向消除 + 零训练 Memory Floor & Temp（预训练用 Decay Stretch） | Upcycling 11B–12B tokens（0.04%–0.15%）；预训练 104.5B | BF16；256k KV 占稠密 **2.7%–3.2%**（保留 64 维 decoupled key） | 8× AMD MI355X；HF generate 256k Decode 快 **3.0×**，Prefill 快 **2.2–2.8×** | 8 个 1B–8B 混合模型 7/8 在 **256K RULER** 胜 RoPE+YaRN（+4.5~+27.8）；Qwen 1.7B 43.3 超稠密 23.5；3B 预训练全胜 | 非零训练；GSM8K 稳定低 0.3–5.7 分；8B 50%/Qwen3.5-4B 反常未解；对固定衰减线性层（Lightning）失效 |
| **Zoology** (`2312.04927`) | 诊断次二次模型召回瓶颈并混合修复 | 分析门控卷积/RNN，插 6.3% 稀疏注意力 | **Thm 4.2/H.21** 算术电路等价；**Prop 4.3** 无 Softmax 解 MQAR；**Thm 4.4/4.5**；**Cor H.24** $\Omega(N)$ 通信下界 | 10B–50B tokens 从零预训练（17 模型） | BF16；理论给出状态 $\Omega(N)$ 比特信息论下界 | A100 80GB GPT-NeoX；19 行 PyTorch FFT BaseConv（无定制核与实测耗时） | AR Hits (6.4% tok) 解释 **82%** 差距；70M Attn 胜 1.4B Hyena；354M+3 层 Attn PPL **8.59** 胜 360M Attn `9.44`（-18% FLOPs） | 仅测 PPL 与合成 MQAR，无下游推理与实机延迟；未覆盖现代 Delta Rule (GDN/KDA) |
| **HyLo** (`2604.24715`) | 长上下文混合 Upcycling + 2M 推理部署 | Attention 换 MLA + Mamba2/GDN（保留 RoPE+YaRN） | SVD MLA + GDN 截断初始化 + Enhanced-ILD + Logit-Free Triton Fused Hidden KL | 10B tokens 64K 蒸馏（8× MI300X，64K 仅 54.2 GiB） | BF16；KV 占原版 **2.0%–7.8%**（省 >90%）；参数微膨 | **vLLM TP=8**（8× MI300X）跑通 **2M token**（原 Llama-3B >64K OOM）；部分 MLA 回退 PyTorch 核 | 1B/3B/Qwen1.7B 64K RULER 30.5–52.0，完胜 Zebra-Llama (0.3) 与 400B JetNemotron (14.1) | 64K 训练伤 GSM8K（3B 掉 10–30 分）；超 64K 外推弱；NoPE 消融失败（16K=4.8, 64K=0.0）；需 8B 教师 |
| **OMP Transplant** (`2506.06607`) | 跨模型零训练词表移植 | 替换基座模型 tokenizer 与嵌入矩阵 | 供体共享锚点 $k$-稀疏 OMP + 近似正交对齐迁移系数；增量 QR（$O(td)$） | **零训练**（H100 仅需 **38s–74s** 重构 41k 词） | 标准浮点嵌入；不缩显存、不改位宽 | 开源 `mergekit-tokensurgeon`（PyTorch，无定制核） | Llama→NeMo 12B MMLU `64.5→62.2%` (-3.6%)；Qwen→Llama 1B `36.7→36.4%` (-0.9%)；同数字分词 NeMo→Qwen 7B GSM8K 仅 -5.6% | **数字分词失配时 GSM8K 暴跌 74%–79%**；54% 重叠率下 WikiText +40%；与我方 5.8b 问题域不同 |
| **FuseLLM** (`2401.10491`) | 异构多 LLM 知识融合进单一目标模型 | 保持目标架构，融合 $K$ 个异构源分布 | DP 序列对齐 + 词表 **MinED** 对齐 + **MinCE/AvgCE** 分布融合 + $\lambda\mathcal{L}_{\text{CLM}}+(1-\lambda)\mathcal{L}_{\text{Fusion}}$ | 1.8B tokens MiniPile 单 epoch（8× A100 ~33h + 离线源分布提取） | 标准浮点 7B；离线源概率分布存储开销大 | HF Transformers + FlashAttention（无新内核，推理零增量开销） | 3×7B（Llama2+OpenLLaMA+MPT）42 任务：BBH **+5.16%**（3.9× token 效率）、CS +1.25%、ME +6.36%，胜 13B KD（+2.97%）与 Weight Merging | 非零训练；高度受制于继续训练语料配比（代码不足令 OpenLLaMA 目标倒退）；仅短上下文 2048 |

---

*报告完成日期：2026-12-25。所有引用公式、定理编号、表格数字与页码均 100% 核对自 PDF 原文与仓库一手源码。*
