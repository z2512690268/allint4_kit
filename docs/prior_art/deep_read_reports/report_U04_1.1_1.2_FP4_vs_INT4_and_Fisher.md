# 深度精读审计报告：`U04_1.1_1.2_FP4_vs_INT4_and_Fisher`

> **任务单元**：`U04_1.1_1.2_FP4_vs_INT4_and_Fisher`  
> **对应主张**：`1.1`（Term 1：INT4 vs FP4 微观格式相变）、`1.2`（Term 2：Fisher 反向注水与混合精度分配）  
> **精读完成度**：本单元共 6 篇 PDF，全部 `exists=True` 且已逐页全文精读（零漏读、零摘要代读，合计 137 页）：
> - `2307.09782`（ZeroQuant-FP）：10 / 10 页（`1-10`，`READ_FULL`）
> - `2509.23202`（MR-GPTQ & QuTLASS / MXFP4 vs NVFP4 vs NVINT4/MXINT4，ICLR 2026）：35 / 35 页（`1-35`，`READ_FULL`）
> - `2606.20381`（UFP4：FP4 预训练 Shrinkage Bias 与 E1M2/INT4 均匀网格）：18 / 18 页（`1-18`，`READ_FULL`）
> - `2605.06675`（RATEQUANT：率失真反向注水 KV 混合精度与失真模型失配）：36 / 36 页（`1-36`，`READ_FULL`）
> - `2605.08317`（RDKV：率失真联合驱逐与量化及 TriZone 解码核）：28 / 28 页（`1-28`，`READ_FULL`）
> - `2604.13440`（KL Lens：混合 SSM–Transformer 前向 KL 敏感度与端侧实测）：10 / 10 页（`1-10`，`READ_FULL`）
>
> **我方同步核对文档**：[27_margin_density_flip_law_and_bstar_phase_transition.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/27_margin_density_flip_law_and_bstar_phase_transition.md)、[01_spherical_geometry_and_high_order_perturbation.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/science/01_spherical_geometry_and_high_order_perturbation.md)、[01_L0_to_L1_arithmetic_to_master_law.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/tree/01_L0_to_L1_arithmetic_to_master_law.md)、[AllINT4_Three_Term_Law_8Page.pdf](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/paper/AllINT4_Three_Term_Law_8Page.pdf)、[reproduce_three_term_law.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/benchmarks/reproduce_three_term_law.py)、[CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)。

---

## 核心审计结论速览（Executive Audit Verdict）

1. **主张 1.1（Term 1）维持 `P`，但必须纠正我方现有表述失实并明确尺度税边界**：
   - **自纠**：[CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md) 第 1.1 行写“S=1 平滑分布 FP4 胜、S=2/旋转后 INT4 胜”对我方自身实验**不严谨**——我方 [AllINT4_Three_Term_Law_8Page.pdf](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/paper/AllINT4_Three_Term_Law_8Page.pdf) Table 1（p.4）在 `S=1, G=128, E8M0` 下，即便施加 $H_{128}$ 旋转，Gaussian（`15.27 vs 13.08 dB`）、Laplace（`15.56 vs 14.10 dB`）、Student-t(3)（`15.79 vs 12.47 dB`）仍是 `FP4_E2M1` 领先；INT4 在 `S=1, G=128, E8M0` 下仅在极端离群通道压平后的平顶分布（`Ch-Out 1ch×50`: `38.26 vs 29.10 dB`）取胜。
   - **真正把“`S=1` 旋转后均匀 INT4/E1M2 全面反超 E2M1”做深做透的是先驱**：`2509.23202`（ICLR 2026，通过 `G=16 + E4M3` 的 **NVINT4 + HT** 夺得全部 4-bit 格式最高精度 `97.12%`，同时揭露 `E8M0` 尺度使权重相对 MSE 暴增 ~40%、导致 `MXINT4` 在 `G=32` 上大败）与 `2606.20381`（UFP4，从 RTNE 非对称桶几何推出 **Shrinkage Bias** 及其跨层乘性衰减，并在 `124B MoE / 800B token` 预训练上证明 `1×16 + FP32 scale + 全三路 RHT` 下均匀 E1M2/INT4 全面击败 E2M1）。
   - **我方 1.1 真正保留的窄增量**：仅限于 **单布局无洞 Radix-16 多片组合（`S=2` 双片 INT4 `[-8,7]+[0,15]/16` 对 2-slice FP4_E2M1 `+4.8–12.3 dB`、对有洞对称 `Sym7` `+1.1–3.1 dB`，以及 `O(1)` 丢弃 Plane 1 的 `+0.5s` 中点补偿 `+20.9 dB`）**。
2. **主张 1.2（Term 2）维持 `P`，但必须修正我方证据栏口径误差并吸收 `RateQuant` 的 $\beta$-校准警示**：
   - **口径自纠**：[CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md) 第 1.2 行写“6 模型 × 14,042 MMLU，留出集 $R^2=0.986\text{–}0.998$”，但据我方 [AllINT4_Three_Term_Law_8Page.pdf](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/paper/AllINT4_Three_Term_Law_8Page.pdf) Table 5（p.6），该区间仅对 **4/6 模型**成立（`0.9862–0.9975`），另 2 个模型 `Qwen3.5-0.8B` 为 `0.8489`，`Qwen3-8B` 原始 $R^2$ 为 `0.6807`（全 T1 偏离局部泰勒区高估 KL 约 `1.99×`，端点形状 $R^2=0.964$），必须如实改写为“4/6 模型 `0.986–0.9975`、0.8B `0.849`、Qwen3-8B 原始 `0.681`/形状 `0.964`”。
   - **先驱进展**：`RateQuant [2605.06675]` 在 KV Cache 侧给出与我方完全同构的梯度/对角 Fisher 反向注水与 AM/GM 增益，并进一步推广至可变衰减底数 $D(b)=\alpha\beta^{-b}$（发现不同量化器 $\beta\in[3.6,5.3]$，错配 $\beta$ 会反转排序使 PPL 恶化），还证明梯度代理显著碾压激活代理（与我方证伪 $E_{\text{top}}^{\text{act}}$ 高度平行）；`RDKV [2605.08317]` 将 `0-bit` 驱逐作为连续反向注水的零率相变边界并实现了 TriZone Triton 融合核（128K 解码加速 `4.5×`）；`KL Lens [2604.13440]` 理论/实证深度较弱且存在显著内部矛盾（理论证前向 KL、实证反而是反向 KL 正相关且 $\Delta\mathrm{CE}$ 对 PPL 呈负相关异常），但给出了无反向传播前向 KL 排序在混合 SSM（Hymba/Mamba）上的工程实测。
   - **我方 1.2 真正保留的窄增量**：不是注水公式本身，而是 **将精确逐样本 4-class ABCD 对角 Fisher 注水与 Term 3（BF16 边际密度零参数预测逐题翻转率）端到端闭环耦合，在 13,914 道严格留出 MMLU 题上验证无自由参数预测，并借助列式 $S\in\{1,2\}$ 零拷贝位平面实现无重编码的混合精度落地**。
3. **对方向 A（下一代原生整数芯片 + 理论发文）的战略意义**：`2509.23202`（推理侧 NVINT4 第一）与 `2606.20381`（训练侧 124B MoE UFP4 击败 E2M1，明确呼吁硬件把 E1M2/INT4 均匀网格作为一等训练原语）为“下一代原生均匀 INT4 芯片”提供了来自学术顶会与大厂百亿级预训练的双重强背书；但同时警示我们：**必须正面解决 `E8M0` 在 `S=1` 下 ~40% 的尺度税**，且理论发文绝不能以 1.1/1.2 作为主卖点，而应以 **Term 3（1.3）+ 三项联立零参数闭式预算方程 + 多片 $S=1\leftrightarrow 2$ 统一微架构** 为绝对主轴。

---

## 第一部分：Term 1 竞品论文逐篇 9 维精读审计

---

### 论文 1：`2307.09782` — ZeroQuant-FP: A Leap Forward in LLMs Post-Training W4A8 Quantization Using Floating-Point Formats

> **作者与单位**：Xiaoxia Wu*, Zhewei Yao*, Yuxiong He（Microsoft / DeepSpeed，arXiv:2307.09782v2，2023-07-20，全文共 10 页，已精读 pp.1–10）

#### (1) 核心问题与适用前提
- **核心问题**：在后训练量化（PTQ，明确不讨论 QAT，p.1 脚注 1）场景下，解决大语言模型激活量化（尤其 W8A8 与 W4A8）因严重激活离群值（outliers）导致均匀整数 INT8/INT4 精度崩塌的问题，评估低比特浮点格式（FP8、FP4）在 NVIDIA H100 等原生 FP8 硬件上的可行性。
- **适用前提**：面向**未施加正交旋转（无 Hadamard/SmoothQuant）**的原生 Transformer 权重与激活分布，尤其针对 ReLU 类激活（OPT 的 `fc2` 输入强右偏、极端离群）和深层 LayerNorm 后仍存在的偏态激活（p.3–4, Fig. 1）。

#### (2) 数学原理、精确公式/定理与证明深度
- **零正式定理/证明**：全文**没有任何定理、引理或收敛性分析**，属于纯经验与直觉驱动的实证论文。
- **唯一量化公式（Eq. 1，p.4）**：标准仿射均匀量化 $Q(x) = \mathrm{INT}((x - Z)/S) - Z$（注：原文 Eq. 1 末尾写成了 `− Z` 而非反量化乘以 `S` 后加回，属笔误）。
- **直觉演示（Fig. 2，p.4–5）**：用 1 个含离群值 `100` 的 15 元素玩具向量展示 INT8 非对称量化在小值聚簇区步长过粗，而 FP8（E4M3/E5M2）凭借浮动指数位保持小数精度。
- **权重尺度 2 的幂次约束（Section 3，p.5）**：提出两种幂次尺度映射以消除 FP4→FP8 重编码开销：
  - **(M1)** 逐组直接向上取最近 2 的幂次：$\hat{S} = 2^{\lceil \log_2(S) \rceil}$；
  - **(M2)** 组间共享最大尺度 $S_{\max}$（覆盖矩阵若干行），相对比值取 2 的幂次：$\hat{S}_i = S_{\max} / 2^{\lceil \log_2(S_{\max}/S_i) \rceil}$。

#### (3) 数值格式、编码、尺度与比特开销
- **激活格式**：Token-wise 动态量化为 FP8（主实验选 `E4M3`，优于 `E5M2`，p.6）或 INT8；采用 `qtorch` 软件包模拟（p.5 脚注 3 明确指出其与 H100 硬件 FP8 存在 NaN 码位差异）。
- **权重格式**：Fine-Grained Quantization（FGQ），组大小 `G=256`（LLaMA-3B 为 `G=320` 因隐维 `3200`，Appendix A p.10）。主实验对比 `INT4`、`FP4-E2M1`（Appendix A Table A.1 p.10 证明 `E2M1` 在全部 OPT 尺寸上优于 `E3M0`）、`INT8`、`FP8-E4M3`。FP4-E2M1 转为 FP8 时采用 `E5M2`（p.5 脚注 4）。
- **尺度与 LoRC 开销**：尺度默认实数浮点，M1 等价于 8-bit 纯指数（类似 E8M0）移位缩放，M2 需额外存每行/计算组一个 FP16/FP32 $S_{\max}$ + 组内相对指数移位。可选 **LoRC**（Low-Rank Compensation，引自 ZeroQuant-V2）为每层误差矩阵做 SVD 低秩补偿：LLaMA 秩 `r=8`，OPT 1.3B/6.7B/13B/30B 分别取 `r=16/32/40/56`（Appendix A p.10）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线量化算法**：直接复用 **GPTQ**（C4 随机采样 128 条 × 2048 tokens，在单卡 V100-32GB 上运行，Appendix A p.10）+ 可选 **LoRC**（对 $W - \hat{W}$ 做 SVD 截断，增加离线 SVD 开销与在线额外低秩乘加开销）。
- **在线开销**：激活做 per-token 动态量化；W4A8 下若无 M1/M2 约束，将 FP4 反量化再重编码为 FP8 会严重拖慢推理，M1/M2 将 FP4→FP8 转换化简为纯指数位加/移位。

#### (5) 硬件/内核/系统实现
- **无任何真实内核与延迟/吞吐实测**：尽管摘要与引言反复强调 NVIDIA H100 原生 FP8 硬件动机，但全文**没有编写任何 CUDA/Triton/CUTLASS 内核**，也没有 H100 实测吞吐或端到端延迟数据；全部实验均为 V100-32GB 上的 `qtorch` 伪量化仿真（p.5 脚注 3，p.10 Appendix A）。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与基准**：LLaMA-3B（OpenLLaMA）/7B/13B/30B 与 OPT-1.3B/6.7B/13B/30B（共 8 模型），仅评测 WikiText-2、PTB、C4 三个困惑度（PPL）基准（无任何下游推理/问答任务，如 MMLU/GSM8K）。
- **关键实测数字（Table 2, p.6；Table 3, p.7；Table A.1, p.10）**：
  - **FP8 vs INT8 激活（未旋转）**：OPT-30B W8A8 Mean PPL 从 INT-INT `25.76`（FP16 `10.70`）骤降至 INT-FP `10.69` / FP-FP `10.69`；LLaMA-7B W8A8 从 `13.58` 降至 `13.45`；W4A8 下 OPT-30B INT-INT `24.42` vs INT-FP `10.73`。
  - **FP4 vs INT4 权重（配合 FP8 激活，无 LoRC）**：LLaMA-7B FP-FP `15.14` 优于 INT-FP `16.09`（降 `0.95` PPL）；LLaMA-13B `11.08` 优于 `11.31`；LLaMA-30B `5.92` vs `5.94`；LLaMA-3B 反而 INT-FP `12.39` 略优于 FP-FP `12.45`。
  - **加入 LoRC 后（W4A8+LoRC）**：INT4-FP8 在 **3/4 LLaMA 模型上反超或打平 FP4-FP8**（LLaMA-3B `12.38 vs 12.42`、LLaMA-13B `10.56 vs 10.80`、LLaMA-30B `5.90 vs 5.91`，仅 LLaMA-7B FP-FP `13.95` 略优 `14.01`）——论文正文对此反超轻描淡写。
  - **幂次尺度约束（Table 3, p.7，W4A8 FP4-FP8）**：M1 在 LLaMA-7B 上恶化至 `16.33`（无约束 `15.14`），M2 反而意外降至 `14.49`（加 LoRC 后 M2 `13.68` 优于无约束 `13.95`）；在 OPT 上 M1/M2 均略微掉点（如 OPT-1.3B `16.29 → 16.66(M1) / 16.47(M2)`）。

#### (7) 对方方案的已知局限与盲区
1. **无旋转对照**：完全未考虑 Hadamard/平滑等离群值抑制预处理，所得“FP 全面碾压 INT”结论严格局限在**未旋转的强离群原始分布**（已被 2024–2026 的 QuaRot/NVINT4/UFP4 推翻）。
2. **仅测 PPL、无下游任务、无硬件内核**：无真实 GPU 延迟/吞吐，LoRC 的低秩额外访存与 GEMM 开销未经真实内核检验；`qtorch` 与真实硬件 FP8 不一致。
3. **无 W4A4 与多片精度伸缩**：激活停留在 8-bit（W4A8），未涉及 4-bit 激活与多切片可组合精度，也未分析累加非结合律漂移。

#### (8) 与我方对应方案的硬核逐维对照
- **对方领先我们之处**：早在 2023 年就在 30B 规模真实 LLM 上系统评测了 W4A8 下 `FP4-E2M1` vs `INT4` 的端到端 PPL，并率先提出 **M1（纯 2 的幂次向上取整尺度，本质即 `E8M0` ceil）** 与 **M2（组内相对 2 的幂次移位尺度）** 来消除低比特转高精度时的乘法器开销。
- **我方领先/窄增量之处**：① 我方解耦了 **Mode 1（Q32 精确结合律累加）** 与 **Mode 2（表示误差）**，并给出了 `S=1` vs `S=2` 的精确格式相变（ZeroQuant-FP 完全没有多切片视角）；② 我方有真实 `H128` 旋转、真实 GPU/国产芯片内核与 6 模型 14,042 题全集 MMLU + 2,638 题 GSM8K 下游配对评测，而非仅测 PPL；③ 我方坦诚区分了平滑分布下 `S=1` FP4 占优与 `S=2`/平顶离群分布下 INT4 占优的物理边界。
- **本质重叠**：二者都确认了“未旋转原始分布下单层 4-bit `FP4_E2M1` 对 `INT4` 具有动态范围优势”，且 ZeroQuant-FP 的 M1 约束与我方 `E8M0` 向上取整尺度（`quant_e8m0_ceil`）在数学形式上完全同构。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：支持主张 1.1 维持 **`P`**；同时建议在 `0.2`（`E8M0` 尺度）的先驱背景中知悉 ZeroQuant-FP 的 M1/M2（2023-07，早于 OCP MX 2023-09 两个月已给出组级 2 幂次移位尺度的 LLM 权重实测）。
- **方向 A 启示**：ZeroQuant-FP 的 **M2（行级共享实数 $S_{\max}$ + 块级相对 2 的幂次移位 $2^{-k_i}$）** 极具启发价值——如果在硬件上每行（或每 1024 元素超块）保留一个高精度 $S_{\max}$、子块内部用极短整数移位，可在不引入块内浮点乘法器的前提下大幅缓解 M1（纯 `E8M0`）的 2× 尺度量化税，且在行内点积中依然完全保持 `Q32` 精确整数结合律！

---

### 论文 2：`2509.23202` — Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization (MR-GPTQ & QuTLASS, ICLR 2026)

> **作者与单位**：Vage Egiazarian*, Andrei Panferov*, Denis Kuznedelev*, Shubhra Pandit, Alexandre Marques, Mark Kurtz, Saleh Ashkboos, Torsten Hoefler, Roberto L. Castro*, Eldar Kurtic, Dan Alistarh（ISTA / Yandex Research / Red Hat AI / ETH Zürich，ICLR 2026，arXiv:2509.23202v3，2026-03-03，全文共 35 页，已精读 pp.1–35）

#### (1) 核心问题与适用前提
- **核心问题**：工业界（NVIDIA Blackwell / AMD CDNA4）力推微缩放 FP4 格式（`MXFP4` 与 `NVFP4`）宣称优于 `INT4`，但缺乏系统评测与理论解释。论文揭示两大核心缺口：(1) `NVFP4` 的小块尺寸（`G=16`）与 `E4M3` 尺度天然保护了块内最大值，反而导致传统离群值旋转方法（QuaRot/SpinQuant/RTN+HT）在 RTN 下**适得其反**；(2) `MXFP4` 的 `E8M0` 纯幂次尺度量化引入极大误差导致精度骤降（相对掉点 ~10%）。
- **适用前提**：面向现代 LLM（Llama-3、Qwen-3）**W4A4**（主战场）与 **W4A16**（对照）后训练量化（含少量 QAT 对照），部署于支持原生微缩放 FP4 Tensor Core 的 Blackwell GPU（B200 SM100、RTX 5090 SM120）。

#### (2) 数学原理、精确公式/定理与证明深度
- **分布建模（Definition 1，p.4）**：实证拟合 Llama-3.1-8B-Instruct 权重（Kurtosis `1.47`）与激活（Kurtosis `8.75`）服从高峭度 **Laplace(0, $1/\sqrt{2}$)** 分布；经 Hadamard 旋转后峭度分别降至 `0.05` 与 `0.02`，精确逼近标准正态 **$\mathcal{N}(0,1)$**（Fig. 2, p.4）。
- **完整解析证明链（Section 3.1 & Appendix E，pp.4–6, 23–25）**：
  - **Lemma 1（Top-Element MSE，p.4–5，证明 p.23–24）**：对 i.i.d. $\mathcal{N}(0,1)$ 向量施加正交 Hadamard 旋转 $U = \frac{1}{\sqrt{G}}H$，在误差独立于信号假设下，原坐标最大元素的期望平方误差被均摊为全局均方误差：$\mathrm{MSE}_{\text{top}}(G) = \mathbb{E}[(\varepsilon_x)_{I^\star}^2] = \frac{1}{G}\mathbb{E}\|\varepsilon_y\|_2^2 = \mathrm{MSE}(G)$。对比 **Remark 2**：无旋转 absmax 量化时 $\mathrm{MSE}_{\text{top}}(G) = 0$（完美保离群值）。
  - **Lemma 2（死区保留质量渐近率，p.5）**：设网格最小正刻度诱导的死区半宽为 $\delta = q_{\min}/2 \in (0, 1/2)$，大 $G$ 下保留质量 $R(G) := 1 - \mathrm{MSE}(G) = \mathbb{E}[X_1^2 \mathbf{1}\{|U_1|\ge\delta\}]$ 满足：
    $$R_L(G) = \Theta\!\left((\log G)^2 G^{-\delta}\right), \qquad R_N(G) = \Theta\!\left(\sqrt{\log G}\,G^{-\delta^2}\right)$$
    由于 $0 < \delta^2 < \delta < 1$，**小 $G$ 时原生 Laplace 的 MSE 低于旋转后的 Normal，而大 $G$ 时 Normal 渐近反超 Laplace**——从第一性原理严格预测了组大小 $G$ 上的旋转效应交叉相变（Fig. 3, p.5 在合成 Laplace 及真实权重/激活上精准复现）！
  - **Lemma 3（离群值相对误差一致界，p.24–25）**：当离群值占比 $p$ 满足 $pG \ll \mathrm{MSE}_{\text{top}}^{\text{rel}}$（LLM 中 $p\approx 0.1\%$）时，离群值期望相对平方误差等于 $\mathrm{MSE}_{\text{top}}^{\text{rel}}(X) + O(pG)$。
  - **Lemma 4（二进尺度平移不变一致性，p.25）**：对满足 $Q(2^k x)=2^k Q(x)$ 且密度局部光滑（变化 $\le\alpha$）的尺度分布，$\mathbb{E}[(x-Q(x))^2/x^2] = \int_1^2 \frac{(x-Q(x))^2}{x^2}dx + O((2^b-2^a)\mathrm{MSE}_{\max}^{\text{rel}}\cdot\alpha)$。由此解释：**NVFP4 的 `E4M3` 精度高于 `E2M1`，故块内最大值被“晋升”为 `E4M3` 精度；而 MXFP4 的 `E8M0` 粗于 `E2M1`，最大值只能继承 `E2M1` 的粗糙相对误差**（p.6）。
  - **证明深度评价**：推导清晰严谨，但需注意 Lemma 2 仅给出了大 $G$ 渐近阶数而未在正文中给出闭合常数的完整证明附录，且 Lemma 1 依赖经典高率独立误差假设。

#### (3) 数值格式、编码、尺度与比特开销
- **四大微缩放格式全景对比（Section 2, p.2–3；Appendix C & D, p.22–23）**：
  - **MXFP4**：`(G=32, E=FP4 E2M1, S=E8M0)`，平均 `4.25 bit/elem`。
  - **NVFP4**：`(G=16, E=FP4 E2M1, S=E4M3 + per-tensor FP32)`，平均 `4.50 bit/elem`。
  - **MXINT4（假设）**：`(G=32, E=对称 INT4 [-7,7] 15 级, S=E8M0)`，`4.25 bit/elem`。
  - **NVINT4（假设）**：`(G=16, E=对称 INT4 [-7,7] 15 级, S=E4M3 + per-tensor FP32)`，`4.50 bit/elem`。
- **尺度格式扫描（Appendix C, Fig. 8–9, p.22–23）**：在 `G=16` 下扫描 `E1M6..E6M1`、`E8M0`（乘以 `4/3` 无偏修正）、`INT8`、`FP16` 尺度，发现 **`E4M3` 和 `E8M0` 分别使权重 $\mathrm{MSE}_{\text{rel}}$ 平均上升 `10%` 与 `40%`**，而更大尾数的 `E1M6–E3M4` 及 `INT8` 尺度几乎逼近无量化 FP16 尺度。
- **改良幂次尺度 `MXFP4†`（Appendix H, Eq. 1–4, p.27）**：利用真实张量尺度远窄于 `E8M0` 动态范围 $[2^{-127}, 2^{128}]$ 的事实，将指数重缩放为 $s = 2^{\alpha q + \beta}$（$\alpha\in(0,1)$ 映射 $[s_{\min}, s_{\max}]$ 到 `[0,255]`），保持 `4.25 bit/elem` 但使 MXFP4 RTN 精度暴涨（Llama-3-8B `87.8% → 94.3%`），且只要激活与权重共享同一 $\alpha$，尺度相乘仍退化为指数加法。

#### (4) 核心算法、在线/离线开销与复杂度
- **MR-GPTQ（Section 4.1, p.7）** 在经典 GPTQ（复杂度 $O(\max\{d_{\text{row}}d_{\text{col}}^2, d_{\text{col}}^3\})$）上引入三项面向微缩放格式的改进：
  1. **MSE 优化网格**：对 NVFP4 的全局尺度 $s_T$ 与块尺度 $s_{G_i}$ 做交替最小化 $\min \sum \|\hat{X}_i - X_i\|_2^2$；对旋转后 MXFP4 使用单一静态尺度系数。
  2. **静态激活重排序（Static Act-Order）**：先按原始列顺序固定每组网格和尺度，再按 Hessian 对角线降序重排执行 GPTQ 误差补偿，最后反置换回原列序——完全消除动态 act-order `10%–20%` 的在线推理减速！
  3. **块级融合在线旋转**：$Q(W H_k) Q(X H_k)^\top$，其中 $W H_k$ 离线融合进权重，激活 $X H_k$ 在线执行（$k\in\{16,32,64,128\}$，Appendix K 扫描 DCT/DST/Hadamard/GSR 证明块对齐 Hadamard 综合最佳）。
- **校准与 QAT 开销**：GPTQ/MR-GPTQ 用 1,024 条 FineWeb 序列，阻尼 $\lambda=10^{-2}$；QAT 用 92,995 条 Tülu 3 样本（10%）做广义 Jensen-Shannon 散度蒸馏（p.8–9）。

#### (5) 硬件/内核/系统实现
- **QuTLASS v1.0（Section 4.2, p.7–8；Section 5.4, p.10；Appendix F–G, p.26–27）**：基于 NVIDIA CUTLASS 与 FlashInfer 打造，深度适配 Blackwell SM100（B200）与 SM120（RTX 5090），并集成进 **vLLM**。
  - **在线旋转+量化融合核**：当 $k < 256$ 时稠密块变换仍为访存受限，将 Hadamard 变换、尺度计算与量化打包融合为单一 kernel epilogue，旋转开销近乎为零。
  - **尺度重排 Triton 核**：适配 Blackwell `tcgen05.mma` 硬件强制的块尺度布局重排。
- **真实吞吐与端到端加速实测（Fig. 5–6 p.10, Fig. 11–12 p.26）**：
  - **单层 GEMM 加速**：Llama-3.3-70B 线性层 `57344×8192` 在 B200 上最高达 **`3.6×`**（理论上限 `4×`）；Qwen3-32B `51200×5120` 在 RTX 5090 上最高达 **`6×`**（理论上限 `8×`）。**令人惊讶的是，B200 上 MXFP4 吞吐比 NVFP4 高出最高 `~15%`**（归因于 `E8M0` 尺度更高效及 `G=32` 尺度访存减半）。
  - **端到端 vLLM 加速（Llama-3.3-70B，单卡 B200）**：大 batch（prefill/高并发）下 MR-MXFP4 达 `~15,000 tok/s`，相对 BF16 提速 **`2.2×`**、相对 FP8 提速 **`1.3×`**；RTX 5090（Qwen3-8B）端到端接近 **`4×`**。
  - **小 batch 诚实披露（Appendix G, p.26–27）**：小 batch 访存受限区 W4A4 MR 核对 BF16/FP8 无明显优势，需切换至 Weight-Only（WO）NVFP4，比 FP8 延迟低 ~20%。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与基准**：Llama-3.2-1B/3B、Llama-3.1-8B、Llama-3.3-70B 与 Qwen-3-8B/14B/32B（共 7 款模型）；基准涵盖 MMLU-CoT、GSM8K、HellaSwag、WinoGrande（主表）、低噪声 **PlatinumBench** 14 项任务（Appendix I–J）及 5 项 LM-Eval 任务（Appendix K）。
- **核心量化数据（Llama-3.1-8B-Instruct W4A4，Table 1 p.9，FP16 均值 `78.93`）**：
  - **无一 4-bit 格式无损**：所有 W4A4 均有可见掉点；W4A16（Table 2, p.16）亦平均掉 ~2%（INT4/NVFP4 恢复 `97.7%–98.1%`，MXFP4 `93.5%–96.8%`）。
  - **NVFP4**：RTN `74.73`（`94.67%`），**加 HT 反而下降**至 `74.05`（`93.82%`），QuaRot `93.80%`、SpinQuant `93.40%` 均不如 RTN！GPTQ `95.92%`，MR-GPTQ `96.08%`（在 PlatinumBench Table 12 p.32 上 Had16+MSE+ActOrder 达 `96.57±0.75%`，显著优于未旋转 `94.20%`）。
  - **MXFP4**：RTN 暴跌至 `69.32`（`87.83%`），QuaRot 崩溃至 `62.90`（`79.70%`），MR-GPTQ 拉回至 `73.65`（`93.31%`；加 QAT+Had 达 `95.4%`，Table 5 p.19）。
  - **NVINT4 vs MXINT4（全表最震撼的发现，Table 1 p.9 & Table 10 p.21）**：
    - **NVINT4**（`G=16, E4M3`）：RTN `95.18%` → RTN+HT `95.96%` → **MR-GPTQ `97.12%`（`76.66`，击败包括 NVFP4 在内的所有格式！）**；在 Llama-3.2-1B（`87.42%`）、3B（`96.27%`）、Qwen3-14B RTN+HT（`99.2%` vs NVFP4 RTN `98.5%`）全面领跑！
    - **MXINT4**（`G=32, E8M0`）：RTN 仅 `79.87%`、RTN+HT `84.00%`、MR-GPTQ `91.86%`——全面落后于 NVINT4 甚至落后于 MXFP4（`93.31%`）！
  - **超大模型恢复率（Table 10, p.21）**：Llama-3.3-70B 上 NVFP4 GPTQ+Had128 达 `99.24%`、MXFP4 GPTQ+Had128 达 `98.48%`；Qwen3-32B NVFP4 RTN 达 `99.76%`。

#### (7) 对方方案的已知局限与盲区
1. **单层位宽锁死在 4-bit，无跨层混合精度与多片无洞升精度**：承认小模型（1B–8B）4-bit 仍掉 `3%–13%` 精度，但无位平面可组合方案，无法按需无拷贝升至 8-bit 跨越无损门槛。
2. **浮点累加非结合律漂移盲区**：依赖 Blackwell FP4/FP32 Tensor Core 累加，无确定性/结合律零漂移保障。
3. **NVINT4/MXINT4 仅为伪量化仿真**：因现有 Blackwell 硬件不支持微缩放 INT4，NVINT4 未能跑通 70B/32B 与真实内核测速；`MXFP4†` 亦需非标准指数硬件支持。
4. **仅看聚合准确率恢复率，未测逐题翻转率（Flips）与 KL 标度律**：如 Qwen3-32B NVFP4 虽达 `99.76%` 聚合恢复，却掩盖了潜在的逐题决策翻转。

#### (8) 与我方对应方案的硬核逐维对照
- **对方全面碾压/领先我们之处**：
  1. **微观格式理论深度**：Lemma 1–4 严格证明了 `G` 尺寸上的 Laplace/Normal 旋转交叉相变与 `E4M3` vs `E8M0` 尺度晋升机制，远超我方 Term 1 仅在合成点积上做 1M 元素 SQNR 实验的理论深度；
  2. **真实 W4A4 大模型实证与硬件核**：7 款真实 LLM（含 70B）、低噪声 PlatinumBench、B200/RTX5090 原生 Blackwell QuTLASS+vLLM 核（`3.6×/6×` 层加速、`2.2×/4×` 端到端加速），远远领先我方目前以 W4A16/W8A16 或合成点积为主的 Term 1 评测；
  3. **率先证明“微缩放 + 旋转后 INT4 胜 FP4”**：NVINT4+HT / MR-GPTQ（`97.12%`）已经在 ICLR 2026 明确给出了“高分辨率微缩放下旋转 INT4 优于旋转 FP4”的决定性证据。
- **我方领先/真实窄增量之处**：
  1. **多片无洞可组合性（`S=1 → S=2`）**：对方停留在固定 `S=1`（且用有洞对称 `[-7,7]` 15 级），无法在不重编码的前提下突破 4-bit 精度天花板；我方 `[-8,7] + [0,15]/16` 无洞双射在 `S=2` 上反杀 2-slice FP4（`+4.8–12.3 dB`）与 `Sym7`（`+1.1–3.1 dB`），并通过 Fisher 注水精准跨越 $b^*(M,\epsilon)$ 相变门槛；
  2. **Q32 精确结合律（Mode 1）与逐题翻转率指标（Term 3）**：对方完全未触及硬件累加漂移与逐题翻转；
  3. **关键物理互印（也是对我方的严厉警示）**：对方证明 `MXINT4`（`G=32, E8M0`）因 `E8M0` 40% 尺度税大败于 `NVINT4`（`G=16, E4M3`），直接解释了为何我方 `G=128, E8M0` 在 `S=1` 平滑分布（甚至 $H_{128}$ 旋转后）仍输给 `FP4_E2M1`——这是我们过去没有说透的底层物理原因！
- **本质重叠**：`S=1` 场景下“无旋转原生重尾分布 FP4 胜、旋转后微缩放 INT4 胜”的核心微观洞察已完全被 `2509.23202`（及其引用的 Chen et al. `2510.25602`）覆盖。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：主张 1.1 维持 **`P`**，且必须立刻修正原表 1.1 描述：
  - 将“S=1 平滑分布 FP4 胜、S=2/旋转后 INT4 胜”修订为：**“S=1 且 G=128/E8M0 下平滑分布（含 H128 旋转）仍为 FP4 胜，仅平顶旋转离群通道与 S=2 无洞双片由 INT4 全面胜出（+4.8–12.3 dB）；而小块高精尺度（G=16/E4M3）旋转后 S=1 INT4 胜 FP4 已被 NVINT4 [2509.23202] 与 UFP4 [2606.20381] 证立”**。
- **方向 A 启示**：
  1. **原生整数芯片的核心卖点已被 ICLR 2026 验证**：NVINT4（`G=16, E4M3` + Hadamard）在所有 4-bit 格式中精度夺冠，说明下一代芯片设计原生 INT4 阵列不仅面积/能效占优，**精度上限本身就高于 FP4_E2M1**！
  2. **必须攻克 `E8M0` 尺度税**：在设计自研整数芯片/格式时，切忌死守单一 `G=128 + E8M0` 跑 `S=1`；应系统评估两条路径：(a) 坚持 `E8M0` 纯移位换取硬件极简与 `Q32` 绝对结合律，但默认靠 **Fisher 注水混用 `S=1/S=2`** 绕开 `S=1` 掉点；(b) 采用 `2509.23202` 附录 H 的 **`2^{\alpha q+\beta}` 范围拟合指数** 或 ZeroQuant-FP M2 式 **两级共享尺度 + 块内 `E8M0` 移位**（如 `G=16/32`），在 `S=1` 逼近 NVINT4 精度同时保留 `S=2` 无洞可组合性。

---

### 论文 3：`2606.20381` — Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe

> **作者与单位**：Qian Zhao, Kunlong Chen, Changxin Tian, Zhonghui Jiang, Haitao Zhang, Chaofan Yu, Peijie Jiang, Mingliang Gong, Jia Liu, Ziqi Liu, Zhiqiang Zhang*, Jun Zhou（Ling Team, Ant Group，arXiv:2606.20381v1，2026-06-18，全文共 18 页，已精读 pp.1–18）

#### (1) 核心问题与适用前提
- **核心问题**：当前面向 Blackwell/Rubin 及 AMD MI350 的 FP4 预训练方案（MXFP4/NVFP4/Quartet II/TetraJet-v2）均默认采用 `E2M1` 元素格式，但发现在全三路训练 GEMM（FPROP `fwd_y`、DGRAD `bwd_dx`、WGRAD `bwd_dw`）上施加随机哈达玛变换（RHT）反而会导致 `E2M1` 训练不稳定与损失恶化，迫使现有方案仅能把 RHT 局限在 `bwd_dw`。论文追问其第一性原理根源，并验证均匀 4-bit 网格（`E1M2`/`INT4`）在大规模长程预训练中的优越性。
- **适用前提**：面向大规模 LLM **从零预训练（Pretraining）**（Dense 与 MoE 架构，百亿至千亿参数、数千亿至万亿 token），采用 `1×16` 细粒度块缩放 + 块级 RHT + 仅对上游梯度 `dY` 做随机舍入（SR），其余操作数用确定性 RTNE。

#### (2) 数学原理、精确公式/定理与证明深度
- **Shrinkage Bias（收缩偏差）的精确几何导出（Section 3.1，Eq. 1–2，p.4–5）**：
  - 对非负归一化码本 $G^+ = \{q_0 < q_1 < \dots < q_n\}$，内部码点 $q_i$ 的 RTNE 舍入区间为 $B_i = (\frac{q_{i-1}+q_i}{2}, \frac{q_i+q_{i+1}}{2})$，左右半宽 $\ell_i = (q_i - q_{i-1})/2$、$r_i = (q_{i+1} - q_i)/2$。在区间局部均匀密度下，条件期望舍入误差精确为：
    $$\mathbb{E}[\rho_G(t) - t \mid t \in B_i] = \frac{1}{\ell_i + r_i}\int_{-\ell_i}^{r_i}(-u)\,du = \frac{\ell_i - r_i}{2} = \frac{2q_i - q_{i-1} - q_{i+1}}{4}$$
  - 对 `E2M1`（$\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$），在间距跃变点 $q_i=2$ 处 $\ell_i=0.25, r_i=0.5 \Rightarrow \text{bias} = -0.125$；在 $q_i=4$ 处 $\text{bias} = -0.25$，必然产生系统性向零收缩！而均匀网格（`E1M2` / `INT4`）处处 $\ell_i = r_i$，**几何收缩偏差恒严格为零**。
- **跨层乘性衰减传播（Section 3.2，Eq. 3–5，p.5；Appendix C，Eq. 8–12，p.18）**：
  - 将量化张量正交投影到原始 BF16 张量：$\hat{A} = \alpha_A A + R_A$（$\alpha_A = \langle \hat{A}, A\rangle_F / \|A\|_F^2 < 1$，$\langle R_A, A\rangle_F=0$），代入 GEMM 得精确恒等式：
    $$Z_q = \hat{A}\hat{B}^\top = \alpha_A \alpha_B Z + \alpha_A A R_B^\top + \alpha_B R_A B^\top + R_A R_B^\top$$
  - 经过 $K$ 层串联 GEMM，主信号累积衰减 $\prod_{k=1}^K \eta_k = \prod_{k=1}^K (1-\delta_k) \approx \exp(-\sum_{k=1}^K \delta_k)$。`bwd_dw` 是叶节点直接进优化器不级联，而 `fwd_y` 与 `bwd_dx` 跨层传播，使微小正值 $\delta_k$ 指数累积！
- **桶熵利用率指标（Eq. 6–7，p.6）**：定义有效桶利用率 $B_{\text{eff}}(G,T) = \exp(-\sum p_i \log(p_i+\epsilon))/K \in [1/K, 1]$ 与 $\Delta\mathrm{SQNR} = 10\log_{10}(\mathrm{NMSE}_I / \mathrm{NMSE}_{H_{16}})$，揭示 RHT 把强离群张量从“动态范围受限区”推入“局部精度受限区”，恰把概率质量送入 `E2M1` 最不对称的高偏桶，导致 `E2M1` $\Delta\mathrm{SQNR} < 0$，而均匀 `E1M2` 转化为 $\Delta\mathrm{SQNR} > 0$。
- **证明深度评价**：简洁、直观且无懈可击的第一性原理几何推导；唯一局限是 Eq. (2) 假设桶内密度局部均匀（对陡峭分布还叠加分布偏斜项），且 Eq. (5) 忽略残差噪声的相干项。

#### (3) 数值格式、编码、尺度与比特开销
- **UFP4 格式（Table 1, p.8）**：`E1M2 / INT4` 风格均匀 4-bit 网格（1 符号 + 3 位均匀量级，与对称 INT4 等距），`1×16` 量化块，**FP32 单级块尺度**（注：论文刻意将尺度层级与网格解耦，固定双方同为 FP32 单级尺度以孤立数据格式效应；但也意味着实际比特开销未压至 NVFP4 的 `4.5 bit`，单级 FP32 块尺度折合 `4 + 32/16 = 6.0 bit/elem`，工业部署需叠加两级缩放如 E4M3/HiFloat4）。
- **RHT 块大小**：`16`（与 `1×16` 量化块严格对齐，利于融合）；不启用 2D 权重缩放；SR 仅用于 `dY`。

#### (4) 核心算法、在线/离线开销与复杂度
- **UFP4 训练配方（Section 4, Fig. 3, p.7–8）**：对全部三路训练 GEMM（`fwd_y: XW^T`, `bwd_dx: dY W`, `bwd_dw: dY^T X`）沿着各自共享归约维施加随机符号哈达玛变换 $H'_n = S_n H_n$（`n=16`）后量化到均匀 `E1M2/INT4` 网格；仅对上游梯度 `dY` 施加随机舍入（SR），主权重保持 FP32。
- **对比受控 E2M1 基线（Appendix B, Table 3, p.17–18）**：在 Dense 1.5B（200B tokens）上对 RHT 范围、RHT 块大小、SR 范围、2D 权重缩放、`max_fpx` 做完整单因素消融，选出最强 E2M1 配置（仅 `bwd_dw` 开 RHT、仅 `dY` 开 SR、`max_fpx=6`），确保对比高度公平。

#### (5) 硬件/内核/系统实现
- **融合 RHT+量化内核基准（Section 5.6, Fig. 11, p.12–13）**：在 NVIDIA SM90（Hopper）与 SM100（Blackwell）上测量块大小 `16` 的融合 RHT+量化核延迟（测试矩阵形状 `4096×4096` 至 `16384×8192` BF16 输入）：
  - 融合 `RHT+quant` 相对独立量化的平均延迟比仅为 **`1.06×`（SM90）** 与 **`1.07×`（SM100）**；
  - 相比之下，未融合版本高达 `1.73×`（U/F 比 `1.62×`）与 `1.50×`（U/F 比 `1.41×`）。
- **关键硬件现实**：当前 SM90/SM100 均**缺乏原生 `E1M2`/均匀 INT4 训练 GEMM 路径**，故论文中的大规模长程预训练实际为伪量化/模拟路径（未报告端到端墙钟训练吞吐）；论文在 Section 5.5（p.12）明确点名华为昇腾 960（HiFloat4 采用均匀 `S1P2` 元素）是未来原生实现 UFP4 的有望硬件平台。

#### (6) 实验规模、模型、基准与精确量化结果
- **局部张量与单 GEMM 诊断（Section 5.2, Figs 4–7, Appendix A Fig. 12, p.8–10, 17）**：
  - 良态张量 `linear_fc1/fwd_x`：RHT 近乎中性（E1M2 `-0.008 dB`、E2M1 `+0.007 dB`）。
  - 强离群 SwiGLU 下游张量 `linear_fc2/fwd_x`：**RHT 彻底反转格式排名**！旋转前 E2M1 `21.90 dB` > E1M2 `19.94 dB`；旋转后 **E1M2 `23.19 dB`（`+3.24 dB`，有效桶利用率 `0.56 → 0.97`）反超 E2M1 `20.00 dB`（`-1.90 dB`）**！
  - 单 GEMM 输出跨 23 层均值（Fig. 12b, p.17）：`linear_fc2/fwd_y` 中 E1M2 `+2.51 dB` vs E2M1 `-2.05 dB`；`linear_fc1/bwd_dx` 中 E1M2 `+2.24 dB` vs E2M1 `-1.24 dB`；`attn.linear_qkv/bwd_dx` 中 E1M2 `+1.38 dB` vs E2M1 `-0.46 dB`。
- **工业级长程预训练（Section 5.3, Fig. 8, p.10–11，末 1,000 步相对 BF16 LM loss 误差 $|L_r - L_{\text{BF16}}|/L_{\text{BF16}}$）**：
  - **Dense 1.5B（250B tokens）**：E2M1 `1.2570%` → UFP4 **`0.9673%`**；
  - **MoE 7.9B（1,000B / 1T tokens）**：E2M1 `2.3596%` → UFP4 **`1.8469%`**；
  - **MoE 124B（800B tokens）**：E2M1 `1.7308%` → UFP4 **`1.3863%`**。
- **Scaling Law 跨尺度验证（Section 5.4, Fig. 9, p.10–11）**：10M–324M MoE（6 档 IsoFLOPs 从 `6e17` 到 `2e20`），E1M2 在全部 6 个点及拟合外推曲线上稳定低于 E2M1（如 324M：BF16 `2.024`、E2M1 `2.062`、E1M2 `2.055`）。
- **组件消融（Table 2, p.12，Dense 1.5B >100B tok）**：无 RHT `1.89202` → 仅 `bwd_dw` `-0.00481` → 全三路 RHT+SR（UFP4）`1.88079`（`-0.01123`）；固定全三路 RHT 下，仅对 `dY` 开 SR 贡献 `-0.00456`。
- **证伪“截断范围 E2M1 仿真均匀网格”（Fig. 10, p.12）**：将 E2M1 上限截断到 `max_fpx ∈ {4, 3, 2}`（其中 `2` 仅留均匀 $\{0,0.5,1,1.5,2\}$）并开全三路 RHT，结果在 1.5B（`+0.39% / +0.94% / +1.99%`）和 MoE 7.9B（`+0.14% / +0.85% / +2.18%`）上**全线劣于原始 E2M1 基线**——证明无法靠软件截断 E2M1 替代原生均匀 `E1M2/INT4` 硬件！

#### (7) 对方方案的已知局限与盲区
1. **仍有可观的 BF16 损失缺口**：即使 UFP4 在 124B MoE 上优于 E2M1，仍保留 `1.3863%` 相对 BF16 loss 误差（未报告下游基准准确率与逐题翻转率），且无动态升位至 `S=2`（8-bit）的渐进机制。
2. **FP32 单级块尺度尚未下压到硬件级 8-bit 尺度**：未检验在 `E8M0` 或 `E4M3` 尺度量化下 UFP4 的表现（结合 `2509.23202` 可知，若换成 `E8M0` 尺度，均匀 INT4 可能遭遇严重尺度税！）。
3. **无端到端原生 4-bit 训练速度实测、无累加确定性保障**：主权重与优化器仍用 FP32/BF16，累加依赖浮点，未涉足确定性/无浮点全栈训练。

#### (8) 与我方对应方案的硬核逐维对照
- **对方全面碾压/领先我们之处**：
  1. **工业级预训练规模**：Dense 1.5B（250B tok）、MoE 7.9B（1T tok）、MoE 124B（800B tok）+ 6 档 MoE Scaling Law，全面碾压我方在 `D.1`/`D.3` 阶段的 40 步合成与小规模训练验证；
  2. **极其深刻的新机理发现（Shrinkage Bias）**：从 RTNE 桶几何不对称性严格解释了“为何 RHT 下 E2M1 在非叶 GEMM 崩坏、而均匀 E1M2/INT4 全面反超”，是我方 Term 1 此前未意识到的重要物理机制；
  3. **强力证伪“用现有 E2M1 硬件截断模拟均匀网格”**：用实测把硬件路线辩论钉死在“必须原生支持均匀 4-bit 网格”。
- **我方领先/真实窄增量之处**：
  1. **尺度与累加的硬件极简闭合**：UFP4 使用 `1×16 + FP32` 尺度（仅尺度就占 `2 bit/elem`）+ FP32 累加；我方 `G=128 + E8M0 + Q32` 尺度仅 `0.0625 bit/elem` 且实现了纯整数零漂移结合律（含 RTL/SAT 形式化验证）；
  2. **多片无洞组合（`S=1 → S=2`）**：UFP4 在 124B MoE 仍有 `1.39%` loss 缺口无法在同布局内消弭；我方无洞 Radix-16 可通过位平面升级与 Fisher 注水无拷贝消除 4-bit 残余损失。
- **本质重叠**：与我方 1.1（及 D.3 Signed-INT4 训练主张）在“经过 Hadamard 旋转后，均匀 4-bit 网格（INT4/E1M2）优于非均匀 FP4_E2M1，下一代硬件应原生支持均匀 4-bit”的顶层结论高度重合，且对方在 `S=1` 训练侧给出了压倒性的机理证明与百亿级实证。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：强化主张 1.1（及 D.3）的 **`P`** 判定；同时需注意 UFP4 已将 `S=1` 下 RHT 触发的“E2M1→均匀 INT4/E1M2 排名反转”推进至 124B MoE 预训练与几何收缩偏差定理层面。
- **方向 A 启示**：
  1. **对下一代原生整数芯片（方向 A）是绝佳的产业背书**：蚂蚁 Ling 团队在 124B MoE / 800B token 级别独立得出“未来加速器必须将 E1M2/INT4 均匀网格作为一等训练原语，且不能靠截断 E2M1 替代”的结论，与我方“纯整数原生芯片”大方向高度同频！
  2. **立刻检查我方 `S=1` 截断偏置与 Shrinkage Bias 的对应**：我方在 Radix-16 无洞位平面截断 Plane 1 时已发现需要 `+0.5s` 中点补偿消除 $O(K)$ 线性偏置（恢复 `+20.9 dB`），而 UFP4 进一步指出在非均匀格式中即便是 RTNE 也会因桶不对称产生乘性收缩偏差——在理论论文中将 **“无洞均匀网格零几何收缩偏差（$S=1$）+ 鸽笼原理无洞双射（$S=2$）”** 合写为均匀 INT4 优于 FP4_E2M1 的双重几何定理，会让方向 A 的架构叙事严密得多！

---

## 第二部分：Term 2 竞品论文逐篇 9 维精读审计

---

### 论文 4：`2605.06675` — RATEQUANT: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory

> **作者与单位**：Fei Zuo*, Zikang Zhou*, Hao Cong*, Xiaoyan Xi*, Ho Fai Leung†（BA TechWorks BMW Group / NUS / Tsinghua，arXiv:2605.06675v2，2026-06-26，全文共 36 页，已精读 pp.1–36）

#### (1) 核心问题与适用前提
- **核心问题**：现有 KV Cache 量化器（TurboQuant、KIVI、QuaRot 等）对所有注意力头采用均匀位宽，忽视头间显著异质性；而朴素套用率失真混合精度分配会遭遇隐藏陷阱——**失真模型失配（distortion model mismatch）**：不同量化器的率失真衰减底数 $\beta$ 在 `3.6` 到 `5.3` 间剧烈变化，把一个量化器的 $\beta$ 套到另一个量化器上会反转边际收益排序，导致混合精度**比均匀量化更差**。
- **适用前提**：面向采用 GQA 的现代自回归 LLM（Qwen3、Llama3）的**离线校准、静态逐头（per-head）KV Cache 混合精度量化**；假定同一注意力头在所有 token 位置上共享相同静态位宽，且头间量化误差一阶可加独立（Section O 明确承认静态性与独立性假设）。

#### (2) 数学原理、精确公式/定理与证明深度
- **指数率失真模型（Assumption 1，p.3）**：$D(b) = \alpha \cdot \beta^{-b}$（$\alpha > 0, \beta > 1$ 取决于量化器与头维度 $d$）。优化目标：
  $$\min_{b\in\mathbb{R}^N} J(b) \triangleq \sum_{i=1}^N w_i D(b_i) \quad \text{s.t.}\quad \sum_{i=1}^N b_i = B,\; b_{\min} \le b_i \le b_{\max}$$
- **Theorem 2（反向注水闭式解，p.3–4；证明 Appendix B.1, p.14）**：无约束激活边界时，KKT 条件给出：
  $$b_i^* = \bar{b} + \frac{\ln w_i - \ln \tilde{w}}{\ln \beta}, \qquad \ln \tilde{w} = \frac{1}{N}\sum_{j=1}^N \ln w_j$$
  边界激活时通过迭代截断固定并重分配（至多 $N$ 步收敛）。
- **Theorem 3 & Corollary 4（AM/GM 增益比定理，p.4；证明 Appendix B.2, p.14）**：最优失真相对均匀分配的缩减倍数为：
  $$\frac{J_u}{J^*} = \frac{\bar{w}}{\tilde{w}} \ge 1$$
  若 $\ln w_i \sim \mathcal{N}(\mu, \sigma^2)$，则 $J_u/J^* = \exp(\sigma^2/2)$。无需执行任何量化即可从敏感度直接预判混合精度收益上限！
- **Proposition 5（损失–失真连接，p.4；证明 Appendix B.4, p.14）**：对 KV 投影输出做二阶泰勒展开与对角 Fisher 近似，得 $\mathbb{E}[L(\hat{\theta}) - L(\theta)] \approx \sum_{l,h} [w_{l,h}^K D(b_{l,h}^K) + w_{l,h}^V D(b_{l,h}^V)]$，其中 $w_{l,h}^K = \mathbb{E}_{x\sim\mathcal{D}}[\frac{1}{T}\sum_{t=1}^T \|\partial L / \partial K_{l,h,t}\|^2]$。
- **Proposition 6（整数贪心最优性，p.5；证明 Appendix B.3, p.14）**：当 $D(b)$ 为凸函数（边际收益 $w_i[D_i(b)-D_i(b+1)]$ 严格递减）时，带前置约束的离散位宽选择构成多拟阵（polymatroid），最大堆贪心分配严格给出全局最优整数解。
- **精读发现的文本/数学内部硬伤（审计员独有检出）**：
  1. **指数记号自相矛盾**：正文（p.1, 3, 5）均定义为 $D(b) = \alpha \beta^{-b}$，而 Appendix F（p.15）与 Appendix W.7 Eq. (5)–(8)（p.26）却写成 $D(b) = \alpha e^{-\beta b}$（把 $\beta$ 与 $\ln\beta$ 混用）；
  2. **衰减快慢解释写反**：Appendix F（p.16）竟称“TurboQuant $\beta\approx 3.6$ 衰减更快，KIVI/QuaRot $\beta\approx 5.0\text{–}5.3$ 衰减更慢”，与 $D(b)=\alpha\beta^{-b}$ 数学事实及正文 Fig. 3（p.5）“$\beta=5.1$ 衰减更快”完全相反；
  3. **附录前后表格参数不一致**：Table 5（p.15，Qwen3-8B）报 KIVI $\alpha_K=17.87, \beta_K=5.09, \alpha_V=4.65, \beta_V=4.55$，而 Table 32（p.28，同为 Qwen3-8B）却报 KIVI $\alpha_K=0.142, \beta_K=5.28, \alpha_V=0.038, \beta_V=4.92$（尺度与 $\beta$ 均对不上）；
  4. **单处正文数字与表格不符**：Appendix Q（p.21）正文称 MMLU 提升 `+0.8%`，而同页 Table 18 实测为 `58.6 → 61.8`（`+3.2`）。

#### (3) 数值格式、编码、尺度与比特开销
- **量化器无关适配层**：适配 TurboQuant（旋转 Lloyd-Max 向量/标量量化）、KIVI（per-channel 对称 K + per-token 非对称 V）、QuaRot（Hadamard 旋转 + per-token 对称）及极端基线 RTN。
- **位宽上下界**：$\bar{b}=2.5$ 取 $[2,4]$，$\bar{b}=3.0$ 取 $[2,5]$，$\bar{b}\ge 3.5$ 取 $[3,6]$（Appendix P, p.21）；K/V 分离拓展至 $2N$ 个分量联合分配预算。
- **元数据开销**：仅存一张静态 `2 KB` 逐头位宽查表（Qwen3-8B 为 `2×2×288 = 1,152 bytes`，p.25），总 KV 显存与同均值均匀量化完全一致（Qwen3-8B `seq=4096` 从 FP16 `576 MB` 压至 4.0b `144 MB` / 3.5b `126 MB`，Table 12 p.18）。

#### (4) 核心算法、在线/离线开销与复杂度
- **三阶段离线流程（Algorithm 1 & 2，p.3, 23）**：
  1. **梯度敏感度估计**：16 条 512-token WikiText-2 序列（共 8K tokens，BF16 前向 + FP32 反向），单卡 H200 耗时：Qwen3-4B `1.4s`、Qwen3-8B `1.6s`、Qwen3-32B `4.2s`（Table 10, p.18）；4 条样本（`0.6s`）即可达到 16 条收益的 97%（Table 11）。
  2. **逐量化器失真校准**：在 $b\in\{2,3,4,5,6\}$ 实测 MSE 并线性回归 $\ln D$ vs $b$，拟合 $R^2=0.987\text{–}0.999$，耗时 `<0.1s`（Table 5, Table 31）。
  3. **最大堆贪心整数分配**：$O(R\log N)$，Qwen3-8B（$N=288, R=1152$）耗时 `<10 ms`。
- **在线开销**：宣称零运行时开销（kernel 通过 $O(1)$ 索引查表选取该头位宽）。

#### (5) 硬件/内核/系统实现
- **无定制异构位宽融合注意力内核的深度工程证据**：虽在 Appendix W.9（p.28）一句带过“all quantizers support fused quantize-dequantize kernels”，且在 Table 2（p.7，Qwen3-8B `37.7 / 38.1 / 38.0 tok/s`）与 Table 26（p.25，`batch=1, seq=4096` 延迟 `142.3 ms → 138.5 ms`，吞吐 `28.8 → 29.5 tok/s`）报出与均匀量化持平的速度，但**未展示任何 CUDA/Triton 内核设计、内存布局、长上下文（32K–128K）加速或显存峰值实测**，且两表吞吐口径不同，整体明显偏仿真/轻封装实验。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与基准**：5 款模型（Qwen3-4B/8B/32B、Llama3.2-3B、Llama3.1-8B）；主测 WikiText-2 PPL（seq 2048, stride 512）及 7 项短上下文下游任务（ARC-C/E、HellaSwag、PIQA、WinoGrande、MMLU-5shot、TruthfulQA），**完全未测 LongBench/RULER/InfiniteBench 等长上下文基准**（Section O 承认）。
- **核心量化数据**：
  - **TurboQuant 5 模型均值（Table 1, p.6）**：在 `2.5 / 3.0 / 3.5 / 4.0 bit` 分别恢复量化退化的 `50.6% / 61.7% / 59.8% / 75.7%`（Qwen3-8B 4.0b 恢复 **`85.4%`**：`9.94 → 9.59` vs FP16 `9.53`；3 种子均值 `78.5%`，Table 9 p.16）。
  - **下游 7 任务 4.0b（Table 2, p.7）**：4 模型平均恢复 **`82.0%`** 精度缺口（Qwen3-8B `60.9% → 63.2%` vs FP16 `63.8%`；MMLU-5shot `58.6% → 61.8%` vs `62.4%`）。
  - **失真模型失配与 K/V 分离（Table 3, p.7；Table 6, p.15；Table 25, p.25）**：Qwen3-8B KIVI 2.5b 上，Uniform `49.32` → 错用 TurboQuant $\beta=3.6$ 暴崩至 **`86.95`** → 校准 $\beta$ 回落至 `73.12` → 加上 K/V 分离（自动发现 $\bar{b}_K=2.85, \bar{b}_V=2.15$）骤降至 **`14.86`（降幅 `69.9%`）**！QuaRot 2.5b：Uniform `34.88` → 错用 $\beta=3.6$ 崩至 **`271.9`** → Cal+Sep 降至 `28.33`（`-18.8%`）。
  - **梯度 vs 激活代理消融（Table 17, p.20，Qwen3-8B 3.5b）**：Uniform `10.00`，梯度代理 `9.72`（`+0.28`），激活代理 `10.79`（`-0.79`），差距达 **`1.07 PPL`**（梯度呈 U 型：早层 1–6 与晚层 30–36 敏感；激活随深度单调虚高，Fig. 4 p.8）。
  - **对比其他混合精度策略（Table 7, p.15，KIVI 2.5b）**：KVmix `38.41`、KVTuner `35.73`、全局 K>V `31.06`、RATEQUANT **`14.86`**（校准仅 `1.7s` vs KVTuner `45 min`）。
  - **跨域迁移（Table 29, p.26）**：WikiText-2 校准直接迁移至 PTB/LM1B/RedPajama 均保持 `+3.1%–3.4%` PPL 改善。

#### (7) 对方方案的已知局限与盲区
1. **缺少长上下文验证**：作为 KV Cache 压缩论文，竟完全未跑任何长上下文基准（LongBench/RULER/NIAH），仅测 2048 长度 WikiText-2 与短上下文 QA。
2. **静态逐头分配，不支持逐 token 异质性与驱逐**：所有 token 共享同一头位宽，无法像 RDKV 一样在长上下文中丢弃无关 token（0-bit）。
3. **仅作用于 KV Cache，未联合权重/激活与硬件位平面**：分配出 `2/3/4/5/6` 五种不规整位宽（含 3-bit、5-bit、6-bit），在实际 GPU 张量核/内存对齐上落地困难，且无确定性累加机制。
4. **文档严谨性缺陷**：前文指出的 Table 5 vs Table 32 参数打架、$\beta^{-b}$ vs $e^{-\beta b}$ 笔误、衰减快慢写反，削弱了其工程可复现可信度。

#### (8) 与我方对应方案的硬核逐维对照
- **对方领先我们之处**：
  1. **推广了衰减底数 $\beta$ 并揭示“失真模型失配”**：我方 Term 2 始终硬编码高率均匀标量量化假定 $D(b) \propto 2^{-2b}$（即 $\beta \equiv 4$），而 RateQuant 实证揭示不同量化器实际 $\beta \in [3.6, 5.3]$，错用 $\beta$ 会导致反效果——这是对我方 Term 2 的直接理论补全；
  2. **多拟阵贪心最优整数分配与 K/V 联合解耦**：相比我方仅在连续注水后按 $\Delta \mathrm{KL}_\ell / n_\ell$ 排序将层推进至 $S\in\{1,2\}$，RateQuant 证明了任意凸 $D_i(b)$ 下的精确整数最优性（$O(R\log N)$）。
- **我方领先/真实窄增量之处**：
  1. **对象与闭环预测深度不同**：RateQuant 仅优化加权 MSE 代理并测最终 PPL，**无法在量化前零自由参数预测真实留出集上的精确 KL 与逐题翻转率**；我方在权重侧打通 `Term 1 + Term 2 + Term 3`，在预注册 80,000 样本测试上盲测命中 `0.483%` vs `0.500%` 目标，在 6 款 LLM × 14,042 题全集 MMLU 上实现 4/6 模型零参数端到端留出 $R^2_{\text{held}}=0.986\text{–}0.9975$；
  2. **硬件友好度压倒性占优**：RateQuant 的 `{2,3,4,5,6}` 奇偶混杂位宽在硬件上难以对齐；我方仅需列式 Radix-16 `S∈{1,2}`（4b/8b）零拷贝位平面即可吸收绝大部分 Fisher Jensen 增益，且支持 7nm 门级综合与真实国产芯片/H20 内核；
  3. **交叉互印**：双方独立证明了**“梯度/对角 Fisher 敏感度全面碾压激活能量代理”**（我方 $E_{\text{top}}^{\text{act}}$ 留出 $R^2\in[-1.20,+0.41]$，换 Exact Fisher 后 KL 骤降 `4.74×–21.96×`；RateQuant 梯度领先激活 `1.07 PPL`），且 U 型层敏感度分布（早层+晚层高敏感）高度一致！
- **本质重叠**：对角 Fisher 敏感度 + 反向注水闭式公式 + AM/GM 增益比在数学上完全同构（经典信息论结果）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：主张 1.2 维持 **`P`**；同时**必须把 1.2 证据栏的“6 模型…留出集 $R^2=0.986\text{–}0.998$”精确修订为“4/6 模型留出集 $R^2_{\text{held}}=0.986\text{–}0.9975$，0.8B `0.849`，Qwen3-8B 原始 `0.681`/形状 `0.964`”**，并补充边界：“公式本身与 AM/GM 增益已由经典文献及 RateQuant [2605.06675]（更进一步推广至可校准底数 $\beta$）覆盖；我方窄增量为端到端耦合 Term 3 的零参数翻转率预测与零拷贝列式位平面物理实现”。
- **方向 A 启示**：在后续论文修订中，应将我方 Term 2 推广为 $D_{\text{fmt}}(b) = C_{\text{fmt}} \beta_{\text{fmt}}^{-b}$（标明对无洞 Radix-16 INT4 在 4b–8b 区间实测隐含 $\beta \approx 4.0$，参见 Table 6 几何平均 `76.9×` 对应 $\Delta b = 3.13$ bit），既堵住审稿人拿 RateQuant 质疑“硬编码 $2^{-2b}$”的攻击点，又保持公式优雅。

---

### 论文 5：`2605.08317` — RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache

> **作者与单位**：Junkai Zhang¹, Hang Guo², Luca Benini¹, Yawei Li¹（¹ETH Zürich / ²Tsinghua University，arXiv:2605.08317v1，2026-05-08，全文共 28 页，已精读 pp.1–28）

#### (1) 核心问题与适用前提
- **核心问题**：长上下文（32K–2M tokens）LLM 解码受限于 KV Cache 显存与 HBM 带宽。现有预算驱动（budget-driven）方法把“驱逐（eviction）”和“量化（quantization）”割裂成独立阶段或预设比例，未能从单一目标函数同时推导出各单元的重要性权重与位宽分配（从 FP16 一直到 0-bit 驱逐）。
- **适用前提**：面向**长输入、短生成（prefill-dominated）**的长上下文推理场景；仅在 prefill 结束时基于 SnapKV 风格观察窗（$S_w=32$，1D 平均池化核 $w=5$）一次性完成静态分配，decode 阶段新生成 token 直接以 FP16 追加（Appendix K 明确承认 decode 阶段不重分配）。

#### (2) 数学原理、精确公式/定理与证明深度
- **闭式驱逐失真权重推导（Section 3.1 & Appendix A，p.3–4, 14）**：
  - **Proposition 3.1（V Cache 逐 token 权重）**：从 Softmax 分布 $a_\tau$ 驱逐 token $t$ 后，剩余概率重归一化为 $\hat{a}_{\tau,t'} = a_{\tau,t'}/(1-a_{\tau,t})$，总变差距离精确等于 $\|a_\tau - \hat{a}_\tau\|_{\text{TV}} = a_{\tau,t}$，对查询求和得 $w_t := \sum_\tau a_{\tau,t}$（从第一性原理重新导出 H2O/SnapKV 累积注意力得分）。
  - **Proposition 3.2 & Remark A.1（K Cache 逐通道权重）**：置零 Key 通道 $c$ 引发秩-1 logit 扰动 $\delta Z = -\frac{1}{\sqrt{d}} Q[:,c]K[:,c]^\top$，其谱范数（及任意酉不变范数如 Frobenius/核范数）精确等于 $w_c := \frac{1}{\sqrt{d}}\|Q[:,c]\|_2 \|K[:,c]\|_2$（统一了 ThinK 的 Frobenius 准则）。
- **连续率失真反向注水与零率相变（Lemma A.2 & Theorem 3.3，p.4, 14）**：
  - 采用 Bennett 高率近似下的逐坐标 **RMSE** $\sigma_u 2^{-b_u}$（$\sigma_u := R_u/(2\sqrt{3})$），最小化 $\Delta D(\{b_u\}) = \sum_u w_u \sigma_u 2^{-b_u}$ s.t. $\sum_u b_u \le B, b_u \ge 0$。KKT 充分必要条件给出：
    $$b_u^\star = \left[\log_2 \frac{\ln 2 \cdot w_u \sigma_u}{\lambda}\right]_+$$
    水位线 $\lambda/\ln 2$ 诱导**精确零率相变**：低于阈值的单元自然获得 $b_u^\star = 0$（驱逐），高于阈值的获得有限位宽（量化），将驱逐与量化统一于同一条率失真曲线！
- **离散多选背包与弱对偶证书（Eq. 6, p.4；Proposition A.3, p.15）**：针对硬件位宽集 $\mathcal{B}=\{0,2,4,8,16\}$，以经验校准失真表 $\varepsilon_u(b)$ 替代连续曲线求解 MCKP：
  $$\{b_u^\star\} = \arg\min_{b_u\in\mathcal{B}} \sum_u w_u \varepsilon_u(b_u) \quad \text{s.t.}\quad \sum_u b_u \le B$$
  通过拉格朗日对偶 $g(\lambda) = \sum_u \min_{b\in\mathcal{B}}[w_u\varepsilon_u(b)+\lambda b] - \lambda B \le \mathrm{OPT}$ 与 1D 二分查找在 $O(U|\mathcal{B}|)$ 时间内求解并提供弱对偶近优证书。
- **精读检出的理论–实现断层（审计员独有检出）**：
  - 连续理论 Eq. (5) 与 Theorem 3.3 最小化的是**线性 RMSE（$\propto 2^{-b_u}$）**，然而实际 MCKP 求解所用的校准失真表（Appendix J Table 14，p.28）却全部使用**平方误差 NMSE（$\propto 2^{-2b_u}$）**（例如 LLaMA-3.1-8B V-cache：`b=2: 0.313`, `b=4: 0.0140`, `b=8: 4.9e-5`，每增 2-bit 降约 $20\times\text{–}280\times$，是平方衰减而非 $4\times$ 线性衰减）！此外 $\varepsilon(0)=1$ 与量化 NMSE 量纲可加性仅是启发式设定，且论文未做 K/V 预算自适应分配（固定 $r_K=0.5$）。

#### (3) 数值格式、编码、尺度与比特开销
- **离散动作空间**：$\mathcal{B} = \{0, 2, 4, 8, 16\}$；V 按 token 分配位宽（per-token 非对称/均匀量化），K 按通道分配位宽（per-channel 尺度 $s_c$ 与零点 $z_c$，仅作用在 V 侧保留下来的 $T_{\text{kept}}$ 上）。
- **字节打包对齐（Appendix B, p.15–16）**：2-bit 四通道一字节（偏移 0,2,4,6，4 通道对齐补零）、4-bit 两通道一字节（偏移 0,4，2 通道对齐）、8-bit 一通道一字节、16-bit 原生 FP16；补零通道设 $s_c=z_c=0$ 保证计算无污染。
- **预算口径**：以每层 FP16 等效 token 数 $B_{\text{total}} = nL$（$n\in\{64,128,256,512,1024,2048\}$）作为唯一超参，每头总比特 $B_{\text{head}} = 2 B_{\text{tok}} d \cdot 16$ 对半平分给 K 和 V（Appendix H.2 Table 13 消融验证 $r_K=0.5$ 优于 `0.4`/`0.6`）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线校准**：在 32 条 LongBench prefill 前缀（截断至 4K tokens）上预估模型级/层头均值 NMSE 表 $\varepsilon^K(b), \varepsilon^V(b)$ 并落盘（Appendix B, J）。
- **在线三阶段（Prefill 末尾一次性执行，Algorithm 1–2, p.17–18）**：
  - Stage 1：由观察窗计算 $w_t$ 与 $w_c$；
  - Stage 2：V 侧 token MCKP 二分求解（至多 64 步，相对容差 $10^{-2}$，复杂度 $O(T|\mathcal{B}|)$），确定保留集 $T_{\text{kept}}$；
  - Stage 3：在 $T_{\text{kept}}$ 上做 K 侧通道 MCKP 二分求解（复用 Stage 1 的 $w_c$ 避免重算）；
  - Stage 4：按位宽排序并打包入 TriZone（对 query $q$ 一次性按排序后通道置换）。
- **实测 Prefill 开销（Table 12, p.23，LLaMA-3.1-8B 128K，A100 64GB）**：FA2 全量 prefill `28,843 ms`；RDKV 四步合计 `+2,331 ms`（$w_t$ `308 ms` + $w_c$ `550 ms` + MCKP `609 ms` + TriZone 打包 `863 ms`），扣除绕过 HF generate 封装省下的 `593 ms`，**净 TTFT 仅增 `+1,740 ms`（`+6.0%`）**，在 128K 解码中约 **50 个 token 即收回成本**！

#### (5) 硬件/内核/系统实现
- **TriZone 融合打包解码核（Section 3.3, Fig. 3, p.6；Appendix B, p.15–16）**：在 Triton 中实现三分区零分支解码注意力：
  - **Zone A**：打包的 2/4/8-bit 保留 K 通道段与 2/4/8-bit 保留 V 行段（按位宽分段连续存放，每段单一移位掩码反量化路径，无逐元素分支）；
  - **Zone B**：$b_t^V = 16$ 的原生 FP16 V 行（对应 K 仍在 Zone A）；
  - **Zone C**：新解码生成的 FP16 K/V。
  - **K 侧融合反量化技巧（p.16）**：重写点积 $q_\tau^\top \hat{k}_t = \sum_c (s_c q_{\tau,c})\tilde{k}_{t,c} - \sum_c s_c z_c q_{\tau,c}$，将尺度乘入 query 仅算一次，原始整数码 $\tilde{k}_{t,c} \le 255$ 精确转 FP16 进 Tensor Core，零点偏置在点积外一次性减除，免去物化 $|T_{\text{kept}}|\times d$ FP16 块。
- **真实 GPU 加速与显存实测（Fig. 5, Table 5, p.9，A100 64GB，LLaMA-3.1-8B）**：
  - **解码延迟**：128K 上下文下，FA2 FullKV `82 ms/tok`、AdaKV `~25 ms/tok`，**RDKV 恒定 `~18 ms/tok`（比 FA2 快 `4.5×`，比同预算 AdaKV 快 `1.4×`）**；TriZone 消融（Table 5）：开 TriZone `18.02 ms/tok` vs 不开 TriZone 解包再算 FA2 `36.47 ms/tok`（严格比特等价且快 `2.0×`）。
  - **峰值显存**：128K 下 FullKV `58.1 GB` → RDKV **`30.5 GB`（`1.9×` 降幅）**；256K 下 FullKV OOM，RDKV 仅 `44.5 GB` 稳定运行。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：5 款模型跨架构跨尺度——LLaMA-3.1-8B-Instruct、Mistral-7B-Instruct-v0.3、Qwen3-4B-Instruct-2507、LLaMA-2-13B-Chat、**Qwen2.5-72B-Instruct（2×GH200 TP）**。
- **基准与关键数值**：
  - **LongBench 16 任务（Table 1 p.7, Tables 6–8 p.19–21）**：所有 `(模型, 预算)` 组合全面第一！LLaMA-3.1-8B（FullKV `49.82`）：`64L` 达 `45.97`（领先最强基线 Snap+Zip `43.23` `+2.74`，AdaKV `39.59` `+6.38`）；`256L` 达 **`48.73`（仅 `2.48%` 缓存保留率恢复 `97.81%` FullKV 精度）**；`1024L` 达 `49.47`；Qwen2.5-72B 在 `512L` 达 `53.82`（FullKV `54.08`，恢复 `99.5%`）。
  - **NIAH 32K（`64L`，Fig. 4 p.8）**：FullKV `1.00`，RDKV **`0.99`** vs AdaKV `0.68`、SnapKV `0.64`（中段深度不再误杀针）。
  - **RULER 11 任务（4K–128K，Table 2 p.8, Table 9–10 p.22–23）**：`1024L` 下全长度领先最强基线 `4.1–14.2` 分（128K：`66.95` vs SnapKV `62.85`、AdaKV `58.43`）；头对头对比并发混合方案 HqeKV（Table 10），在 16k/32k/64k 分别领先 `+5.3 / +1.8 / +5.0` 分（CWE 任务领先高达 `+49.9` 分）。
  - **InfiniteBench 10 任务（均值 ~200K，最长 2M，Table 3 p.8, Table 11 p.23）**：RDKV `39.46` 第一（AdaKV `38.06`、FullKV `45.38`），KV Retrieval 达 `7.20`（全部基线 `≤2.20`，`3.3×` 提升）。
  - **动作空间消融（Table 4, p.9，128L）**：仅量化 `39.06`、仅驱逐 `42.53`、三态 `{0,4,16}` `46.91`、完整 RDKV `47.43`——证明“联合驱逐+量化”贡献了绝大部分收益，而细粒度位宽贡献仅 `+0.52`。

#### (7) 对方方案的已知局限与盲区
1. **无跨层/跨头全局输出敏感度（Fisher）**：预算按每头均匀划定、K/V 写死 `50/50`，权重 $w_t, w_c$ 仅反映单头局部前向注意力/范数，完全忽略不同层、不同头对最终语言模型损失与决策边界的差异化曲率（RateQuant 已证明各层敏感度呈剧烈 U 型）。
2. **Decode 阶段静态冻结**：不支持长 CoT 生成中对新生成 token 的在线重压缩（Appendix K 承认）。
3. **非渐进式打包布局**：TriZone 必须在 prefill 末按 2/4/8-bit 重新排序拷贝并置换 query；若后续需要在线升/降精度，无法零拷贝逐位平面增删。
4. **理论与实现量纲错配**：前文已检出连续理论按 RMSE（$2^{-b}$）推导、离散求解却喂入 NMSE（$2^{-2b}$）校准表。

#### (8) 与我方对应方案的硬核逐维对照
- **对方领先我们之处**：
  1. **将 `0-bit` 驱逐与量化统一于单一反向注水相变方程**：这是极漂亮的率失真思想；我方 Term 2 仅处理 $b_\ell > 0$ 的权重/位平面连续分配，未将剪枝/驱逐作为 $b=0$ 零率相变统一纳入；
  2. **真实长上下文（128K–2M）系统落地与加速**：TriZone Triton 核在 A100 64GB 上跑出 128K `4.5×` 真实加速与 256K 防 OOM，且覆盖 72B 规模与 LongBench/RULER/InfiniteBench 全家桶，系统工程成熟度远超我方 A.4 的 eager FP64 认证原型。
- **我方领先/真实窄增量之处**：
  1. **端到端二阶 Fisher 曲率 + 翻转率零参数闭式预测**：RDKV 的 $w_t, w_c$ 仅是单层单头局部前向指标（无跨层曲率传播，也无法预测下游准确率/翻转率）；我方 Term 2+3 完成了跨层 Exact Fisher 全局分配并给出零参数留出预测；
  2. **零拷贝列式位平面动态调精度**：RDKV 每次预算变化都必须重新排序重打包；我方 Radix-16 位平面允许按需 $O(1)$ 丢弃或追加低位平面而无需数据重排，且具备精确 `Q32` 结合律。
- **本质重叠**：均使用“率失真反向注水 + 离散 MCKP 拉格朗日松弛”作为混合精度分配核心（也与我方 A.4 ICML 稿的 MCKP 凸包直接重叠）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：支持主张 `1.2`（及 `A.4`）维持 **`P`**；在 `1.2` 备注中需明确 RDKV 已实现面向 KV Cache 的“反向注水（含 0-bit 驱逐相变）+ 离散 MCKP + 真实融合核”。
- **方向 A 启示**：
  1. **Table 4（p.9）的“三态 `{0,4,16}` 已拿走 90%+ 收益”对原生整数芯片极其利好！** 这说明硬件根本无需支持复杂的 `2/3/5/6/7`-bit 任意位宽解码器——只要支持 **`0`（稀疏跳过）+ `4-bit`（Plane 0）+ `8-bit`（Plane 0+1）** 三态（恰好对应我方 Radix-16 位平面天然原语！），就足以逼近连续率失真最优帕累托前沿！
  2. **理论扩展方向**：未来可将我方 Term 2 反向注水与 `[·]_+` 零率边界结合，统一描述“权重/KV 位平面降级 + 稀疏零位驱逐”的联合相变。

---

### 论文 6：`2604.13440` — A KL Lens on Quantization: Fast, Forward-Only Sensitivity for Mixed-Precision SSM–Transformer Models

> **作者与单位**：Jason Kong, Nilesh Prasad Pandey, Flavio Ponzina, Tajana Rosing（UC San Diego / San Diego State University，arXiv:2604.13440v1，2026-04-15，全文共 10 页，已精读 pp.1–10）

#### (1) 核心问题与适用前提
- **核心问题**：在边缘端（如 Intel Lunar Lake AI PC）部署混合状态空间–Transformer 模型（SSM–Transformer，如 Mamba、Mamba2、Hymba、Zamba）时，均匀 INT4 量化会因 SSM 内部状态转移与投影层的极端离群值导致模型彻底发散，而传统 Hessian/梯度法需要反向传播且 SQNR 在语言模型上与困惑度相关性不足。论文提出一种无需反向传播、纯前向 KL 散度驱动的逐层敏感度排序与混合精度分配流程。
- **适用前提**：面向内存受限、无法进行反向传播或隐私受限的边缘部署场景，依赖单层逐一量化前向推理（`O(L)` 次前向）构建静态层排序表，并按给定阈值把最敏感的 top-$k$ 层保留为 FP16/INT8，其余压至 INT4/INT8。

#### (2) 数学原理、精确公式/定理与证明深度
- **标准信息论恒等式包装为引理（Section 4.1，p.4）**：
  - **Lemma 1**：$\mathrm{CE}(q_\theta, p) = -\mathbb{E}_p[\log q_\theta(y|x)] = H(p) + D_{\mathrm{KL}}(p \| q_\theta)$。
  - **Lemma 2 & Corollary 1**：$\mathrm{PPL}(q_\theta) = \mathrm{PPL}(p)\exp(D_{\mathrm{KL}}(p\|q_\theta))$；若 $D_{\mathrm{KL}}(p\|q_\theta)\le\varepsilon$ 则 $\mathrm{PPL}(q_\theta)\le \mathrm{PPL}(p)e^\varepsilon$。
  - **Proposition 1（p.4）**：常数平移反例 $\hat{z} = z + c\mathbf{1}$ 证明 logit 级 SQNR 对 PPL 非单调（$|c|\to\infty$ 时 $\mathrm{SQNR}\to -\infty$ 而 Softmax 与 PPL 严格不变）。
- **精读检出的重大逻辑与实验矛盾（审计员严厉红旗！）**：
  1. **理论证明与实证结论南辕北辙**：Section 4.1 的 Lemma 1、Lemma 2、Corollary 1 及 Section 4.2 末尾（p.5）全部围绕**前向 KL（`KL_teacher→student` = $D_{\mathrm{KL}}(p\|q_\theta)$）**证明其严格界定 PPL；然而 **Table 2（p.6）的实证中，`KL_teacher→student` 竟与 PPL 呈负相关（6 模型均值 Kendall's $\tau = -0.1275$，Mamba-1.4B 低至 `-0.2607`）！** 论文随即在 Section 4.2 事后辩称**反向 KL（`KL_student→teacher`）**才是好指标（均值 $\tau = 0.7911$），导致全文数学证明部分与最终算法选用的指标彻底割裂！
  2. **$\Delta\mathrm{CE}$ 与 PPL 竟然几乎无相关且为负（Table 2, p.6）**：数学上在同一数据集上 $\mathrm{PPL} = \exp(\mathrm{CE})$ 是严格单调递增函数，**按理 $\Delta\mathrm{CE}$ 与 $\Delta\mathrm{PPL}$ 的 Kendall's $\tau$ 必须恒为 `+1.0000`！** 但在 Table 2 中，$\Delta\mathrm{CE}$ 的 6 模型 $\tau$ 竟分别为 `-0.1400, -0.1662, -0.0679, +0.2364, -0.1260, -0.1234`（均值 **`-0.0645`**）！这强烈暗示其代码在排序方向、PyTorch `F.kl_div` 参数顺序或评估集对齐上存在**严重实现 bug**（例如把 `teacher`/`student` 传反或用错 logit/CE 定义）！
  3. **正文均值算错**：Section 6.1（p.5）宣称 SQNR 平均 $\tau = 0.76$，而 Table 2（p.6）自身 6 个数平均实为 `(0.6967+0.7314+0.7941+0.4898+0.7124+0.8419)/6 = 0.7111`（Table 2 `Avg.` 列也写的是 `0.7111`），正文与表格自相矛盾。

#### (3) 数值格式、编码、尺度与比特开销
- **量化格式**：标准 OpenVINO NNCF 逐通道对称 `INT4_SYM` 与 `INT8_SYM` 仅权重量化（CPU 支持 FP16/INT8/INT4 三档，iGPU 因硬件/驱动限制仅支持 FP16/INT8 两档，Appendix A p.10）。
- **排除层**：所有脚本均跳过 SSM `conv1d` 层；Mamba-2 GPU 端额外跳过 `XAMBA CumBA MatMul` 节点（无 INT8/INT4 核，且在 `p09–p10` 处触发 oneDNN 原语描述符崩溃，故仅能测至 `point08`，p.10）。
- **无闭式比特预算建模**：将每层 4-bit 与 8-bit 敏感度混排后硬切 10 个等距分位点（`p01–p10`），不考虑各层参数量 $n_\ell$ 权重，也无率失真最优性。

#### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 1 & 混合精度脚本（p.3, 6, 10）**：对 $L$ 层逐一单层量化并跑一遍校准集前向评估 `KL_student→teacher`，按敏感度排序后用阈值 $\kappa_k$（Eq. 10, p.6）二值/三值切分。
- **复杂度**：离线需 **$O(L)$ 次（实为 $2L$ 次，分别测 4-bit 与 8-bit）完整前向推理**——无需反向传播显存（优势），但在深层大模型上 $2L$ 次前向的墙钟时间远高于 RateQuant 的 1 次前向+反向（1.6s）或我方的单遍梯度 Fisher！

#### (5) 硬件/内核/系统实现
- **端侧实机部署（Section 7 & Appendix A，p.5–8, 10）**：通过 XAMBA + OpenVINO IR + NNCF 部署于 **Intel Lunar Lake（Core Ultra 200V，集成 CPU+iGPU+NPU）**，以 `benchmark_app` 测延时/FPS（60s / 50–100 次迭代）。
- **实测端侧性能（Table 4, p.7）**：
  - **Mamba-130M（CPU）**：FP16 `493 MB, 22.6 FPS, 44 ms` → KL-MP `p05` `136 MB, 35.9 FPS, 28 ms`（优于 INT8 `35.5 FPS`，略慢于崩溃的 INT4 `39.7 FPS`）。
  - **Mamba-1.4B（CPU）**：FP16 `5.2 GB, 2.6 FPS, 384 ms` → INT8 `1.3 GB, 5.1 FPS, 196 ms` → INT4 `723 MB, 5.3 FPS, 190 ms` → **KL-MP `p05` `1.4 GB, 5.6 FPS, 178 ms`**（延迟竟低于全 INT4 `190 ms`，但未给出底层算子剖面解释为何更大模型 `1.4 GB` 反而比 `723 MB` 更快）。
  - **Mamba2-130M（iGPU）**：FP16 `81 MB, 0.02 FPS, 60,006 ms`（疑似 iGPU 显存搬运严重退化）→ KL-MP `p02` `45 MB, 0.29 FPS, 3,417 ms`（`17.6×` 延迟降幅，但绝对速度仍仅 `0.29 FPS`）。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型规模极小**：排序相关性覆盖 Mamba-130M/380M/1.4B、Mamba2-130M、Hymba（1.5B 级）、Zamba（7B）；**端到端混合精度实测仅做到 1.4B（CPU）与 130M（iGPU）**，且**仅评测 WikiText-2 PPL**（无任何下游推理基准，且 PPL 实测使用的是伪量化而非真机 OpenVINO 输出，见 Appendix A p.10 "Fake quantization is applied... during evaluation"！）。
- **核心数值**：
  - **Hymba INT4 逐层消融（Sec 5.1, Fig. 1–2, p.4–6）**：`mamba.x_proj` 平均 $\Delta\mathrm{PPL}=0.27$（高出其他投影类型 `≤0.014` 一个数量级以上），`mamba.dt_proj` 仅 `3.6×10⁻⁴`；Block 31 单层占总敏感度 >70%（$\Sigma\Delta = 6.9$）。
  - **相关性（Table 2, p.6）**：`KL_student→teacher` 平均 $\tau = 0.7911$（p 值 $10^{-16}$ 至 $10^{-66}$，Table 3），SQNR `0.7111`，`KL_teacher→student` `-0.1275`，$\Delta\mathrm{CE}$ `-0.0645`。
  - **WikiText-2 PPL（Table 4, p.7）**：Mamba-130M FP16 `21.59` / INT8 `25.32` / INT4 爆炸 `3e35` / KL-MP `p05` **`21.61`**；Mamba-1.4B FP16 `11.22` / INT8 `11.25` / INT4 `60.55` / KL-MP `p05` **`11.22`**；Mamba2-130M FP16 `46.45` / INT8 `53.03` / KL-MP `p02` **`46.46`**。

#### (7) 对方方案的已知局限与盲区
1. **严重的理论–实验自相矛盾与疑似代码 Bug**：如第 (2) 维所揭，证明前向 KL 却在实证中得负相关、$\Delta\mathrm{CE}$ 对 $\mathrm{PPL}$ 呈负相关 `-0.0645`、正文把 SQNR 均值 `0.7111` 误写为 `0.76`，严重削弱其学术可信度。
2. **启发式切分而非最优分配**：未按层参数量 $n_\ell$ 归一化（忽略大层 vs 小层比特成本差异），无闭式注水公式，也无法在任意目标比特预算下给出最优解。
3. **$O(L)$ 逐层前向扫表难以扩展至百层大模型**：且 PPL 评测用伪量化、测速用 OpenVINO IR，二者脱节；端侧最大仅测 1.4B CPU / 130M GPU，缺乏现代 7B–70B 主流模型与下游任务验证。

#### (8) 与我方对应方案的硬核逐维对照
- **对方领先我们之处**：
  1. **覆盖纯 SSM 与 SSM–Transformer 混合架构（Mamba/Hymba/Zamba）的实机端侧部署**（Intel Lunar Lake CPU/iGPU），揭示了 `mamba.x_proj` 与末层块 31 的极端敏感热点；
  2. **无反向传播（forward-only）显存门槛极低**：适合无法在端侧做反向传播的场景。
- **我方全面碾压/领先之处**：
  1. **数学严谨性与理论深度**：我方完整打通了参数加权 KKT 反向注水（Theorem 3）、前向 KL 的精确二阶 Fisher 展开、以及与翻转率 $\kappa_{\text{corr}}\sqrt{\mathrm{KL}}$ 的零参数闭式预测，无任何指标方向自相矛盾；
  2. **模型规模与评测含金量**：我方在 6 款现代大模型（含混合线性注意力架构 `Qwen3.5-0.8B` 与 `Qwen3.5-4B`！且我方精确 Fisher 注水**同样自动捕获了 `Qwen3.5` 的紧凑 GQA `v_proj/k_proj` 与混合 `linear_attn` 投影热点**，见 [AllINT4_Three_Term_Law_8Page.pdf](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/paper/AllINT4_Three_Term_Law_8Page.pdf) p.6！）上完成 **14,042 题全集 MMLU（1.26M 次臂评测）+ 2,638 题 GSM8K 自由生成**，远胜对方的 1.4B WikiText-2 伪量化 PPL；
  3. **计算效率与内存布局**：我方单次校准算完所有层对角 Fisher，并以零拷贝 Radix-16 位平面统一承载混合精度，而非导出 10 份独立 OpenVINO 静态混合精度模型文件。
- **本质重叠**：均认同 **KL 散度优于 logit/权重 SQNR** 来刻画语言模型量化敏感度（但这一点本身是信息几何与量化领域的共识，属 `P`）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：`2604.13440` 本身不足以动摇我方任何独特优势，仅作为“用 KL 替代 SQNR 做混合精度敏感度排序”的边缘/SSM 侧例证支持主张 `1.2` 的 **`P`** 判定；无需因该文降级我方任何窄增量。
- **方向 A 启示**：
  1. **混合 SSM / 线性注意力层（如 Mamba `x_proj`、Qwen3.5 `linear_attn`）对单切片 INT4 极端敏感且参数占比极小**——这恰恰是我方“列式 `S=1/S=2` 零拷贝位平面 + Fisher 注水”的最甜点场景：只需把占总参数 <5% 的 SSM 投影与末层自动升级至 `S=2`（8-bit），即可消除 70%+ 的量化悬崖（敏感度峰）而不损失 4-bit 带宽红利！
  2. 在与审稿人对话时，若遇“为什么不直接逐层前向算单层 KL？”的质疑，可一针见血反击：① $O(L)$ 逐层前向无法捕捉 $n_\ell$ 比特代价并自动求得精确连续最优分配（且深层模型校准慢）；② 在我方 `Exp 4C`（[01_spherical_geometry_and_high_order_perturbation.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/science/01_spherical_geometry_and_high_order_perturbation.md)）已证明强 `S=1` 下存在高达 `85.9×` 的跨组件非可加交互，单层前向消融在强扰动下同样失效。

---

## 第三部分：对 `CLAIMS_VS_PRIOR_ART.md` 的精确修订建议与方向 A 行动路线

### 1. 逐条修订建议（针对 [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)）

| 主张编号 | 原判定 | 审计后建议判定 | 必须修正的口径/边界（精准到字段） |
| :--- | :---: | :---: | :--- |
| **1.1** | `P` | **维持 `P`（修正主张表述 + 补充关键边界）** | ① **修正不准确表述**：原写“S=1 平滑分布 FP4 胜、S=2/旋转后 INT4 胜”对自身 `G=128, E8M0` 实验不准确（Table 1 中 $H_{128}$ 旋转后的高斯/拉普拉斯/Student-t 在 `S=1` 仍为 FP4 胜，仅旋转平顶离群通道及 `S=2` 为 INT4 胜）；② **明确先驱覆盖范围**：`S=1` 下“小块高精尺度（`G=16 + E4M3/FP32`）+ 旋转后均匀 INT4/E1M2 反超 E2M1”已被 `2509.23202`（NVINT4 推理 97.12% 第一 + Lemma 2 交叉定理）与 `2606.20381`（UFP4 几何 Shrinkage Bias + 124B MoE 预训练）全面覆盖并领先；③ **标注 `E8M0` 尺度税**：`2509.23202` 附录 C–D 证立 `E8M0` 致权重 MSE 增 ~40%（MXINT4 大败于 NVINT4）；④ **锁死我方真实窄增量**：仅限 **`S=2` 无洞 Radix-16 INT4 对比双片 FP4_E2M1（`+4.8–12.3 dB`）与有洞 `Sym7`（`+1.1–3.1 dB`），以及零拷贝截断 `+0.5s` 中点补偿（`+20.9 dB`）**。 |
| **1.2** | `P` | **维持 `P`（修正证据栏数字口径 + 补全理论边界）** | ① **修正证据栏以偏概全**：原写“6 模型 × 14,042 MMLU，留出集 $R^2=0.986\text{–}0.998$”须改写为**“6 模型全集验证：4/6 模型零参数留出 $R^2_{\text{held}}=0.986\text{–}0.9975$，Qwen3.5-0.8B `0.849`，Qwen3-8B 原始 `0.681`（全 T1 越出二阶泰勒区）/ 形状 `0.964`；相比 $E_{\text{top}}^{\text{act}}$ 降 KL `4.74×–21.96×`”**；② **补充 `RateQuant` 边界**：指出我方固定 $2^{-2b}$（$\beta=4$）假设仅在均匀标量高率区（如 Radix-16 4b–8b）成立，跨量化器须如 `2605.06675` 实证校准 $\beta\in[3.6,5.3]$ 以防失真模型失配；③ **补充 `RDKV` 边界**：`2605.08317` 已把 `0-bit` 驱逐纳入连续反向注水零率相变并做出 TriZone 128K `4.5×` 融合核；④ **锁死我方真实窄增量**：将权重精确对角 Fisher 注水与 Term 3 耦合为**无自由参数翻转率预测系统**，并以零拷贝列式 $S\in\{1,2\}$ 位平面物理落地。 |

### 2. 对方向 A（下一代原生整数芯片 + 理论顶会发文）的可执行启示

1. **硬件路线（原生整数芯片）获双重顶级背书，但必须正视并解耦“尺度税”**：
   - `2509.23202`（ICLR 2026，推理 NVINT4 第一）与 `2606.20381`（Ant Ling 124B MoE，训练 UFP4 全面击败 E2M1 且证明不能靠截断 E2M1 模拟均匀网格）共同确认：**未来的原生 4-bit 算术单元不应被 E2M1 垄断，均匀 INT4/E1M2 + 融合块级 Hadamard 才是更高精度上限的底层原语**。
   - **关键芯片架构权衡**：`2509.23202` 揭示 `E8M0` 单级尺度在 `S=1` 下代价高昂（+40% 权重 MSE）。下一代整数芯片设计应在两条洁净方案中做定量 Pareto 决策：① **极简无乘方案**：坚持 `E8M0` 移位 + `Q32` 结合律，把 `S=1` 的精度不足交给 **Fisher 注水驱动的少量 `S=2` 混合切片（配合 `0/4/8-bit` 三态，RDKV Table 4 证明三态即可拿走 90%+ 率失真收益）**；② **两级共享尺度方案**：在 `G=16/32` 上引入 ZeroQuant-FP M2 或 `MXFP4†`（$2^{\alpha q+\beta}$）式轻量共享尺度，或 `E5M3` 块尾移位乘法（我方 Table 2 已测出 `E5M3` 仅在归约端引入小代价即可回收 `+1.24/+2.29 dB`），使芯片在 `S=1` 即打平 NVINT4/UFP4、在 `S=2` 借无洞 Radix-16 彻底反杀 FP4！
2. **理论发文（规避被拒雷区，放大真实护城河）**：
   - **绝对禁忌**：切勿把“旋转后 INT4 胜 FP4”或“Fisher 反向注水”包装为独立首创贡献——前者撞车 `2509.23202`/`2606.20381`，后者撞车 HAWQ/Radio/BAQ/`2605.06675`/`2605.08317`。
   - **必补两项硬核实验以封死审稿人攻击**：
     1. 在 Term 1 中补做**真实 LLM 权重/激活的 `G∈{16,32,128} × S∈{E8M0,E4M3} × {INT4,FP4} × {S=1,S=2}` 正交解耦阶梯**，定量说明 `G` 增大与 `E8M0` 尺度税如何影响 `S=1` 交界点，同时展示 `S=2` 无洞 Radix-16 的压倒性优势及 UFP4 揭示的零几何 Shrinkage Bias；
     2. 在 Term 2 中将主方程泛化为可校准衰减底数 $\beta_{\text{fmt}}$（展示无洞 Radix-16 实测 $\beta\approx 4.0$），直接对话并吸收 `RateQuant [2605.06675]` 的失真模型失配发现。

---

## 第四部分：横向对比总表（我方方案 + 本单元全部 6 篇论文 × 核心维度）

| 维度 | **我方 AllINT4（Term 1 & Term 2 + Term 3）** | **ZeroQuant-FP** (`2307.09782`) | **MR-GPTQ / QuTLASS** (`2509.23202`, ICLR'26) | **UFP4** (`2606.20381`) | **RATEQUANT** (`2605.06675`) | **RDKV** (`2605.08317`) | **KL Lens** (`2604.13440`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **定位与对象** | 权重（+激活）纯整数多片量化理论与系统 | LLM W4A8/W8A8 PTQ（未旋转） | 微缩放 W4A4/W4A16 PTQ + Blackwell 核 | 大规模 LLM FP4 端到端预训练 | 逐头静态混合精度 KV Cache | Prefill 后联合驱逐+量化 KV Cache | 混合 SSM–Transformer 端侧前向混合精度 |
| **核心数学/定理深度** | 鸽笼阻塞（Prop.1）+ 精确翻盘下界（Thm.1）+ 边际密度翻转律（Thm.2）+ 3项 KKT 注水（Thm.3） | 无定理/证明；仅 Eq.1 量化式与 M1/M2 幂次尺度规则 | Lemma 1–4（HT 均摊、Laplace/Normal 死区渐近率交叉、离群一致界、二进尺度不变性） | Shrinkage Bias 几何公式（Eq.1–2）+ 跨层乘性衰减（Eq.3–5）+ 桶熵利用率 | 广义 $\alpha\beta^{-b}$ 反向注水（Thm.2）+ AM/GM 增益（Thm.3）+ 多拟阵贪心最优（Prop.6）；*附录记号/表值有矛盾* | TV/谱范数驱逐权重（Prop.3.1–3.2）+ 含 0-bit 相变反向注水（Thm.3.3）+ MCKP 弱对偶（Prop.A.3）；*RMSE vs NMSE 断层* | 教科书 KL-PPL 恒等式（Lem.1–2）+ SQNR 平移反例（Prop.1）；*理论前向 KL 与实证反向 KL/负 $\Delta\mathrm{CE}$ 严重矛盾* |
| **数值格式与尺度** | 无洞 Radix-16 INT4（`[-8,7]+[0,15]/16`），`G=128`，`E8M0`（`+0.0625b`），$H_{128}$ 旋转；`S∈{1,2,3}` 零拷贝 | W: FP4-E2M1/INT4（`G=256/320`，实数/M1/M2 尺度）；A: FP8-E4M3/INT8（per-token）；可选 LoRC | MXFP4 (`G=32, E8M0`, 4.25b)、NVFP4 (`G=16, E4M3`, 4.5b)、假设 NVINT4/MXINT4 (`[-7,7]`)、`MXFP4†` | 均匀 `E1M2/INT4`，`1×16` 块，FP32 单级尺度（6.0b 含尺度），全三路 `H16` RHT，仅 `dY` 用 SR | 量化器无关（TurboQuant/KIVI/QuaRot/RTN），位宽 `[2..6]`，静态 `2 KB` 查表 | 离散位宽 `{0,2,4,8,16}`；V per-token、K per-channel；TriZone 分区字节打包 | OpenVINO 逐通道对称 `INT4`/`INT8` + `FP16`（跳过 `conv1d` / `CumBA`） |
| **旋转 / 离群处理** | 块级 $H_{128}$ 正交旋转 | **无旋转**（靠 FP 指数吸收离群值） | 块级融合 $H_k$（`k∈{16,32,64,128}`）；证立小 $G$ 旋转伤 NVFP4 RTN、利 NVINT4/MXFP4 | 块级 $H_{16}$ RHT 覆盖 `fwd_y/bwd_dx/bwd_dw`；证立 RHT 诱发 E2M1 收缩偏差恶化 | 依赖底层量化器（如 QuaRot/TurboQuant） | 无旋转；靠高权重 token/通道保留 8/16-bit 吸收离群 | 无旋转；靠高敏感层保留 FP16 避开敏感悬崖 |
| **精度分配策略与复杂度** | 单遍精确对角 Fisher + KKT 注水排序升级 $S\in\{1,2\}$ | 均匀 W4A8/W8A8（LoRC SVD 低秩补偿） | 全模型均匀 4-bit + MR-GPTQ（MSE 网格+静态 act-order） | 全模型均匀 4-bit 训练 | 16 序列反向梯度（`1.4–4.2s`）+ $\beta$ 校准（`<0.1s`）+ 堆贪心（`<10ms`） | Prefill 末局部注意力/QK 范数 + MCKP 1D 二分（`O(U|B|)`，`+6.0%` TTFT） | $O(L)$ 逐层前向 KL 排序 + 10 档等距 top-$k$ 切分（无 $n_\ell$ 加权） |
| **累加确定性与结合律** | **Mode 1 `Q32` 精确整数结合律（0 字节漂移，19 RTL / 29 SAT）** | 无（浮点累加） | 无（Blackwell FP 累加） | 无（FP32/BF16 累加） | 无（浮点注意力） | 无（FP16 Tensor Core 累加） | 无（OpenVINO 浮点累加） |
| **真实硬件/内核与吞吐** | 国产芯片 SIMD `1,658 GB/s`（`1.42–2.07×`）；H20 `1.40–1.96×`；7nm 综合；无原生多片 INT4 Tensor Core | **无真实核**（V100 `qtorch` 仿真） | **QuTLASS v1.0 + vLLM**：B200 层 `3.6×`/端到端 `2.2×`（`15k tok/s`）；RTX5090 层 `6×`/端到端 `4×` | SM90/SM100 融合 `RHT+quant` 延迟 `1.06×/1.07×`；训练 GEMM 为模拟（无原生 E1M2 硬件） | 轻封装测速（`seq=4096` 与均匀持平 `29.5 tok/s`），无长上下文核实测 | **TriZone Triton 融合核**：A100 128K 解码 `18 vs 82 ms/tok`（**`4.5×`**），显存 `1.9×` 降幅，跑通 256K | **Intel Lunar Lake**：1.4B CPU `5.6 FPS / 178 ms`（快于全 INT4）；130M iGPU `3,417 vs 60,006 ms`（仅 `0.29 FPS`） |
| **最大实验规模与代表精度** | 6 款 0.8B–8B × 14,042 MMLU（1.26M 臂）+ 2,638 GSM8K；4/6 模型留出 $R^2_{\text{held}}=0.986\text{–}0.9975$；S=2 胜 FP4 `+4.8–12.3 dB` | LLaMA/OPT 至 30B（仅 PPL）；LLaMA-7B W4A8 FP4 `15.14` vs INT4 `16.09`（+LoRC 后 3/4 模型 INT4 略胜） | Llama3 至 70B、Qwen3 至 32B + PlatinumBench；Llama3-8B W4A4 **NVINT4 MR-GPTQ `97.12%` 第一** > NVFP4 `96.08%` > MXFP4 `93.31%` > MXINT4 `91.86%` | Dense 1.5B (250B)、MoE 7.9B (1T)、**MoE 124B (800B tok)** + Scaling Law；124B 相对 BF16 loss 误差 `1.73% → 1.39%` | 5 款 3B–32B（WikiText-2 + 7 短任务，无长上下文）；KIVI 2.5b PPL `49.3 → 14.9`（`-70%`）；4.0b 恢复 `75.7%` PPL / `82%` 精度 | 5 款 4B–**72B**；LongBench `256L`（2.48% 保留）恢复 `97.81%`；NIAH 32K `0.99`；RULER 128K + InfiniteBench 2M 全胜 | 相关性至 7B（Zamba）；端侧仅至 **1.4B CPU / 130M GPU**（伪量化 WikiText-2 PPL）；1.4B `11.22`（INT4 `60.55`） |
| **对 1.1 / 1.2 判定的直接影响** | 基准对照对象（1.1 与 1.2 均维持 **`P`**，须修正表述与 $R^2$ 覆盖口径） | 确认未旋转 `S=1` FP4 优与 M1/M2 幂次尺度先驱 | **核心竞品**：覆盖 `S=1` 旋转后 INT4 胜 FP4，并揭露 `E8M0` 40% 尺度税 | **核心竞品**：从 Shrinkage Bias 与 124B MoE 预训练坐实 `S=1` 均匀网格优势 | **核心竞品**：同构反向注水 + 推广 $\beta$ 校准，警示固定 $\beta=4$ 盲区 | 拓展反向注水至 `0-bit` 驱逐相变与融合核，证实三态已近帕累托最优 | 边缘前向 KL 排序例证（存在显著自相矛盾），不构成理论威胁 |
