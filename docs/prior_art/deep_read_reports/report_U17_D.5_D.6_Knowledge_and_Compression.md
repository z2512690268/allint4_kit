# 学术精读审计报告：`U17_D.5_D.6_Knowledge_and_Compression`

- **审计单元**：`U17_D.5_D.6_Knowledge_and_Compression`
- **对应主张编号**：`D.5`（冷事实香农上界 / 单位参数知识容量）、`D.6`（压缩即智能）
- **精读论文清单（全部全文逐页实读，0 漏读）**：
  1. `2404.05405` — *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws*（Allen-Zhu & Li, 2024；全 41 页，已读 1–41 页）
  2. `2604.24827` — *Incompressible Knowledge Probes: Estimating Black-Box LLM Parameter Counts via Factual Capacity*（Bojie Li, Pine AI, 2026；全 81 页，已读 1–81 页）
  3. `2404.09937` — *Compression Represents Intelligence Linearly*（Huang et al., COLM 2024；全 22 页，已读 1–22 页）
  4. `2505.11441` — *Is Compression Really Linear with Code Intelligence?*（Xuyang et al., Sci China Inf Sci Preprint, 2026；全 18 页，已读 1–18 页）
- **核对我方原始档案**：
  - [02_intelligence_density_and_honest_boundaries.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/science/02_intelligence_density_and_honest_boundaries.md)
  - [23_intelligence_density_and_shannon_fact_ceiling.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/23_intelligence_density_and_shannon_fact_ceiling.md)
  - [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)
  - [lab_j_theorem_s9_intelligence_density.json](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/data/archive/13_intelligence_density_and_zero_train/lab_j_theorem_s9_intelligence_density.json)
  - [theorem_s9_real_zoo_intelligence_density.json](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/data/archive/13_intelligence_density_and_zero_train/theorem_s9_real_zoo_intelligence_density.json)

---

## 零、我方现状核查（`D.5` 与 `D.6` 的真实原始证据审计）

在展开逐篇对照前，先按一阶事实核对我方在 `D.5` 与 `D.6` 上实际归档的证据底牌：

1. **我方 `D.5`（冷事实香农上界 / 单位参数知识容量）的实际证据（`Lab J v2`）**：
   - 来自 [lab_j_theorem_s9_intelligence_density.json](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/data/archive/13_intelligence_density_and_zero_train/lab_j_theorem_s9_intelligence_density.json)，在单卡 NVIDIA H20 上总耗时仅 **`8.04 s`** 的微型合成实验：
     - **冷事实臂（`cold_knowledge_arms`）**：固定约 `6.14 Kbits` 的随机事实，扫描 `d_mem ∈ {32, 64, 128, 256}`（INT4 物理比特 `16,640 / 33,280 / 66,560 / 133,120 bits`，对应 `4,096–32,768` 参数，每参数 `4.0625 bit`），召回 `5,552.7–6,138.7 bits`，得 `rho_know_bit_per_bit = 0.3337 → 0.1829 → 0.0921 → 0.0461 ≤ 1.0`（在 `d_mem=32` 处折合 `~1.356 bit/param`）。**注意关键缺陷**：其 `0.3337 → 0.0461` 的单调下降只是因为**待记忆事实总量固定（~6.1 Kbits）而记忆表容量放大 8 倍**，并未测量随事实规模 $N$ 变化的峰值容量标度律。
     - **算法核臂（`algorithmic_arms`）**：任务为单个模加法 `(a + b + c) mod 64`（全空间 `262,144`，训练 `6,553`，OOD 未见 `255,591`，总 OOD 熵 `1,533,546 bits`），参数规模 `12,288–327,680`。文章 23 宣传的 **`13.54 bit/bit`** 来自 `dense_d64_iso_allint4`（OOD 准确率反而从 BF16 的 `64.43%` 暴跌至 `44.90%`，$\Delta H_{\text{ood}}$ 从 `4.5411` 跌至 `2.6441`，只因物理比特缩 4× 且除以任意可扩大的 OOD 样本数 `255,591` 才得出 `13.538 bit/bit`）。宣传的 **`126.5×` UCMC 激活智能密度暴涨**（`verdicts.P4_4b = 126.54`）是用 `ucmc_sparse_core64_iso_allint4`（`rho_int_active_per_mbit = 7.3901`）去比严重过拟合/退化的 `dense_d256_bf16`（`0.0584`），而同组 `dense_d64_iso_allint4` 实测 `11.6612` 反而**高于** UCMC 的 `7.3901`；且同一 JSON 内 `P4_3_inverse_power_law_fit.pass = false`、`P4_4a_iso_int4_density_gain_vs_bf16_d256 = 0.0`。
   - **文章 23 的核心推论隐患**：文章 23 主张 *“不要拿 16-bit 存冷事实，应压进 INT4 单片”*。然而下文精读 `2404.05405`（Result 8）将直接证明：在容量饱和区，PTQ 压到 INT8 维持 `2.0 bit/param`（`0.25 bit/param-bit`），但 PTQ 压到 **INT4 容量骤降 >2× 至 `0.7 bit/param`（`0.175 bit/param-bit`）——每物理比特知识存储效率反而不如 INT8**！
2. **我方 `D.6`（压缩即智能）的实际证据**：
   - [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md) 第 87 行已如实标注证据为 **`—`**、判定 **`P`**；仓库内仅在概念层面讨论“压缩与智能”，无真实大模型的外部语料 BPC 与下游基准相关性实验。
3. **相关背景 `D.4`（已撤回）**：
   - [02_intelligence_density_and_honest_boundaries.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/science/02_intelligence_density_and_honest_boundaries.md) 已审计撤回 `Theorem S9` 的反幂律（16 模型 $\log S$ 对 $\log N$ 斜率仅 `+0.122, R²=0.52`，$\rho \propto N^{-0.893}$ 的 $R^2=0.983$ 几乎全来自分母 $1/N$）。

---

## 一、论文 1 精读：`2404.05405` — *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws*

> **元信息**：Zeyuan Allen-Zhu (Meta / FAIR Labs), Yuanzhi Li (MBZUAI)，arXiv:2404.05405v1，2024 年 4 月 7 日（后发表于 ICLR 2025），共 41 页（注：PDF 页码比正文印刷页码多 1，下文标注“正文 p.X / PDF p.Y”）。**已读页码：1–41（100% 全文含全部附录 A–G 与定理证明）**。

### (1) 核心问题与适用前提
- **核心问题**：传统标度律（Kaplan / Chinchilla）关注训练 FLOPs 与困惑度/损失的关系，未回答一个更底层的极限问题——**在充分训练下，一个拥有 $P$ 个参数的语言模型最多能存储多少比特的事实性知识（knowledge bits）？** 其存储容量与参数量是否为线性关系、精确常数是多少，以及训练时长（exposure）、架构、量化、MoE 稀疏性、预训练数据信噪比（junk data）如何改变该常数？
- **适用前提与理想化边界**：
  1. 知识被形式化为独立随机生成的三元组 `(name, attribute, value) = (n, a, v)`（正文 p.1, p.4），无事实间逻辑推理/组合冗余（即纯“不可压缩冷事实”）；
  2. 下界定理需满足数据集分布随机性（Remark 3.5，正文 p.7：固定数据集可被硬编码进架构，故必须对数据集分布取期望）以及样本量条件 $N \ge \Omega(D \log N)$（Theorem 3.2，正文 p.7）；
  3. 参数量 $P$ 的统计**剔除了词表中未使用的 embedding 参数**（Appendix A，正文 pp.19–20：例如 GPT2-small 的 124M 参数在 `bioS` 仅用 3,275 个 token 时按 88M 计）；
  4. 主规律聚焦层数 $\ell \ge 2$ 的 decoder-only Transformer（1 层 Transformer 在 100-exposure 下略低，见 Appendix A Fig. 9）。

### (2) 数学原理、精确公式/定理与证明深度
- **数据生成模型 `bioD(N, K, C, D, L, T)`（Definition 2.2，正文 p.5 / PDF p.6）**：从候选名集合 $\mathcal{N}_0$（$|\mathcal{N}_0| = N_0 \gg N$）无放回均匀抽取 $N$ 个名字 $\mathcal{N}$；对每个属性 $a \in \mathcal{A}$（$|\mathcal{A}|=K$），从 $\mathcal{T}^L$（词表大小 $T$，块长 $L$）无放回抽取 $D$ 个串组成多样性集 $D_a$；对每个 $(n,a)$，从 $(D_a)^C$ 均匀独立抽取 $C$ 个块作为值 $v^\star(n,a)$。
- **Proposition 2.3（平凡比特复杂度上界，正文 p.5 / PDF p.6）**：
  $$\log_2 \binom{|N_0|}{N} + NKC\log_2 D + K\log_2\binom{T^L}{D} \approx N\log_2\frac{|N_0|}{N} + NKC\log_2 D + KD\log_2\frac{T^L}{D}.$$
- **三个交叉熵损失定义（Section 3，正文 p.6 / PDF p.7）**：对训练权重 $W(Z) \in \mathcal{W}$，定义名称生成损失 $\text{loss}_{\text{name}}(Z)$、完整值生成损失 $\text{loss}_{\text{value}}(Z)$、首个块生成损失 $\text{loss}_{\text{value1}}(Z)$，均为对应知识 token 负对数似然的**求和**（非平均，Remark 3.1，对 tokenizer 与长度不变）。
- **Theorem 3.2（比特复杂度下界，正文 p.7 / PDF p.8；完整证明见 Appendix F，正文 pp.34–37 / PDF pp.35–38）**：当 $N \ge \Omega(D\log N)$ 时，
  $$\log_2 |\mathcal{W}| \ge N\log_2 \frac{N_0 - N}{e^{\mathbb{E}_Z \text{loss}_{\text{name}}(Z)}} + NK\log_2 \frac{D^C}{e^{\mathbb{E}_Z \text{loss}_{\text{value}}(Z)}} + KD\log_2 \frac{T^L - D}{D e^{(1+o(1))\mathbb{E}_Z \text{loss}_{\text{value1}}(Z)}} - o(KD).$$
- **Corollary 3.3（无误差极限，正文 p.7 / PDF p.8）**：当 $\text{loss}_{\text{name}} = \log N$ 且 $\text{loss}_{\text{value}} = \text{loss}_{\text{value1}} = 0$ 时，下界在 $1 - o(1)$ 因子内紧致匹配 Proposition 2.3 上界。
- **证明深度审计**：非常严谨且非平凡。核心工具是 **Lemma F.1**（正文 p.34 / PDF p.35）：对独立随机变量 $Q=(Q_1,\dots,Q_k)$ 和可依赖前缀 $Q_{1:i-1}$ 的随机预测器 $P_i = F_i(W(Q), Q_{1:i-1}, R)$，通过计数论证 + 递归合并域 $Q'=Q_1\times Q_2$ + Jensen 不等式，严格导出 $\log |\mathcal{W}| \ge \sum_i \log(\mathbb{E}_Q[p_i(Q)]|Q_i|) \ge \mathbb{E}_Q[\sum_i \log(p_i(Q)|Q_i|)]$。随后在 Section F.2 中用无放回秩编码将有依赖关系的 $(\mathcal{N}, D_a, v^\star)$ 映射为独立域 $Q_i$，并在多样性项 $\spadesuit_a$ 上结合对数单调性、对数凹性（Jensen）以及 Chernoff 界（$|N_{w,a}| \ge (1-o(1))N/D$）完成全部三项耦合求和的下界证明（Remark 3.4 & Fig. 13 验证缺一不可）。
- **容量比定义（Definition 4.1 & 4.3，正文 pp.7–8）**：$R(F)$ 为上述下界（以 $\log_2$ 计）除以模型参数量 $P$，$R^{\max}(F)$ 为理论最大容量比。对于 `bioS(N)`（$N_0 = 400\times 400\times 1000$，$S_0 = 2\times (12\cdot 28\cdot 200)\times 200\times 300\times 100\times 263$，$\log_2 S_0 \approx 47.6$ bits/人，Remark 4.4），采用略去多样性项的简化版 Definition 4.3。

### (3) 数值格式、编码、尺度与比特开销
- **训练精度**：默认混合精度 **FP16**（Remark A.1 指出 BF16 结果几乎一致）；但 LLaMA/Mistral 因 GatedMLP 在 `<100M` 模型上 FP16 训练不稳定甚至失败，改用混合精度 **BF16**（Remark B.1、Footnote 27，正文 pp.27–28）。
- **量化后编码与比特效率（Section 8 & Appendix C，正文 pp.14–15, 29–30）**：使用 `auto_gptq`（基于 GPTQ）对 FP16 训练好的模型做 **INT8** 与 **INT4** 离线训练后量化（PTQ，校准集 1,000 人传记）：
  - **INT8**：容量几乎**零损失**，依然维持 **`2.0 bit/param`**；由于 8-bit 权重的香农信息论硬上界是 $R(F) \le 8$，这相当于达到了理论绝对上限的 **`> 1/4`（`0.25 bit / param-bit`）**（Corollary 8.1，正文 p.15）。
  - **INT4**：容量骤降 **`> 2×`**，跌至约 **`0.7 bit/param`**（Abstract/Sec 1，正文 p.3；Fig. 14(c)(f) 与 Fig. 15(c)(f)(i)(l)），对应每物理比特仅 **`~0.175 bit / param-bit`**（反而不如 INT8！），且在 `bioD` 的大 $D$、大 $L$ 场景下退化更剧烈（Fig. 15(i) 多列直接跌穿无法显示）。

### (4) 核心算法、在线/离线开销与复杂度
- **训练算法**：随机初始化从头预训练，标准自回归交叉熵损失，AdamW 优化器 + 1K 步 warmup + cosine 学习率衰减（降至 $0.1\times$），窗口长度 512 token，无 dropout；`exposure` 定义为每条知识在训练中被展示的次数（1000-exposure vs 100-exposure）。
- **可提取性验证算法（Appendix A.2，正文 pp.21–22）**：为区分“逐字死记”与“下游可用”，用 LoRA（扫描 9 组 $(r', r)$ 秩组合，75K 步）在半数人名上微调 QA（如“Anya 的生日？”），在另半数人名上测生成准确率。
- **MoE 稀疏路由（Section 9 & Appendix D）**：使用微软 `tutel` 库实现 32 专家 GPT2-MoE（每专家 $d\to d\to d$，总参 $64d^2 + 4d^2$，激活参 $2d^2 + 4d^2$，激活占比仅 **`8.8%`**，总参/激活比 $\approx 11.3\times$），主实验采用最稀疏配置 `topk=1, cap_factor=2`（测试时 `cap_factor=8`），并消融 `(2,1)` 与 `(2,2)`。
- **数据混杂抗干扰技巧（Section 10）**：在每段高质量数据前拼接特殊域标记 token（模拟 `wikipedia.org`），零先验监督即可让模型自主识别并优先记忆高质量域。

### (5) 硬件/内核/系统实现
- 无自定义低精度 CUDA/Triton/RTL 内核；标准 PyTorch + 混合精度 FP16/BF16 + `tutel` MoE + `auto_gptq` PTQ。
- 真实算力开销（Fig. 1 注释，正文 p.8 / PDF p.9）：在 **64 张 A100** 上，`GPT2-20-16` 跑 `bioS(10M)` 1000-exposure 耗时 **`8.5 天`**；`GPT2-12-32` 跑 `bioS(20M)` 100-exposure 耗时 **`2.4 天`**；带 7/8 垃圾数据的 1000-exposure 耗时是无垃圾 100-exposure 的 `48×`（Appendix E，正文 p.32）。

### (6) 实验规模、模型、基准与精确量化结果
- **规模**：模型横跨 **`1M` 到 `0.5B`** 参数（多种深宽比，如浅宽 `2-20` 到深窄 `28-16`、`12-32`），涵盖 GPT2（RoPE 无 dropout）、LLaMA、Mistral、GPT2 1/4-MLP、GPT2 0-MLP、GPT2-MoE（32 专家）；数据集 `bioS(N)` 达 $N=20\text{M}$（~1B 比特知识），`bioR(N)` 达 $N=1\text{M}$（LLaMA2 重写 40 遍共 22GB 文本），以及 6 维参数化扫描的 `bioD`。
- **12 项精确量化结果**：
  - **Result 1**（Fig. 1(a)）：1000-exposure 下，GPT2 峰值容量比恒满足 **`R(F) ≥ 2` bit/param**；$R^{\max} \le 1.8$ 时近乎完美记忆；所有模型严格满足 **`R(F) ≤ 2.3`**。据此推算 7B 模型可存 14B bits，超过英文维基（4.5B 词）+ 估计英文教科书（<16B 词，Remark G.1）。
  - **Result 2**（Fig. 11）：`bioSsimple`（单模板 1000 pass）和 `bioR`（40 重写 × 25 pass）峰值均约 `2 bit/param`；多样化重写（`bioS`）反而略高于固定模板（`bioSsimple`），且经 Appendix A.2（Fig. 10）验证存储的知识可灵活提取（仅在容量边界处准确率有 `1.2×` 轻微下降）。
  - **Result 3**（Fig. 2, 12）：在 $K,C\in[1,50], D\in[10,10000], L\in[1,50], T\in[20,40000]$ 宽范围参数下，`bioD` 峰值稳定 **`≥ 2 bit/param`**。
  - **Result 4**（Fig. 1(b)）：100-exposure（训练不足/罕见知识）下，峰值降至 **`≥ 1 bit/param`**（损失不超过 2×）。
  - **Result 5–7**（Fig. 3–5）：1000-exposure 下，GPT2、LLaMA、Mistral、1/4-MLP、乃至**完全移除 MLP 的纯 Attention 模型**全都能达到 ~2 bit/param；但在 100-exposure 下，LLaMA/Mistral 因 **GatedMLP** 训得慢且不稳定而比 GPT2 低 **`1.3×`**，移除全部 MLP 下降 **`>1.5×`**，1/4-MLP 则几乎无损。
  - **Result 8**（Fig. 6, 14–15）：GPTQ 量化到 **INT8 几乎无损（仍 2 bit/param）**；量化到 **INT4 损失 `>2×`（跌至 ~0.7 bit/param）**。
  - **Section 8.1 机械定位**：在容量边界移除 $L$ 层模型的最后一层，剩余知识**远少于 $1 - 1/L$**（“密码锁式”跨层耦合存储）。
  - **Result 9**（Fig. 7, 16–17）：32 专家 MoE（仅激活 8.8% 参数）按总参数计，容量比仅比稠密模型低 **`1.3×`**（1000-exp）与 **`1.5×`**（100-exp）。
  - **Result 10–12**（Fig. 8）：混入 7/8 随机垃圾数据（`bioS(100M)`）使 100-exp 有用知识容量暴跌 **`20×`**（300/600/1000-exp 仍低 `3×/1.5×/1.3×`）；高重复垃圾（`bioS(1K)`）则无损；在有用数据前加域前缀 token，100-exp 损失从 `20×` 救回至 **`2×`**，300-exp 追平无垃圾基线。

### (7) 对方方案的已知局限与盲区
1. **未研究量化感知训练（QAT）与原生低比特训练**：Section 8 仅用离线 `auto_gptq`（W4A16/W8A16 PTQ），未测试 QAT / 原生 INT4 / FP4 训练能否突破 `0.7 bit/param`、以及是否能达到 `1.0–2.0 bit/param`（作者在正文 p.3 与 p.15 明确将其列为开放问题）。
2. **仅覆盖独立冷事实，不含可组合规则/推理**：所有 `(n,a,v)` 均为 i.i.d. 均匀随机生成，未刻画同一网络内“不可压缩事实”与“可压缩算法/语言结构”的容量竞争关系。
3. **最大模型仅 0.5B 且为合成受控语料**：未在真实互联网语料与 7B–1T 真实开源/闭源大模型上直接标定（这一步正由论文 2 `2604.24827` 补齐）。
4. **未分析 KV Cache / 激活量化及推理带宽**：只考察权重静态比特容量，未涉及推理系统与芯片微架构。

### (8) 与我方对应方案的硬核逐维对照
- **对方全面碾压/领先我们的方面**：
  - **理论严谨性**：Theorem 3.2 + Lemma F.1 给出了考虑不完美交叉熵损失、名字无放回抽取、多样性集耦合的紧致信息论下界（$1-o(1)$ 紧致匹配上界）；我方 `D.5` 仅援引平凡香农界 $\le 1\text{ bit/bit}$，无针对不完美语言模型交叉熵的新定理。
  - **实验规模与受控度**：`2404.05405` 投入 64×A100 跑了数周、覆盖 `1M–0.5B` 模型 × 12 个维度（架构/量化/MoE/垃圾数据/可提取性）；我方 `Lab J v2` 只是单卡 `8.04 s`、最大 `32K` 参数的极小合成表（且 `d_mem` 扫描因事实总数固定而产生伪衰减）。
- **直接冲击/纠偏我方叙事的关键冲突点**：
  - **INT4 存冷事实的效率反杀**：我方文章 23 宣称“冷事实应压进 INT4 单片”，但 `2404.05405` Result 8 证明在 PTQ 下 INT8 每物理比特存 `0.25 bit`（2 bit/param），而 **INT4 PTQ 仅存 `0.175 bit`（0.7 bit/param）——INT4 PTQ 比 INT8 更浪费物理比特！** 这说明我方若不经过 QAT 实测验证，直接宣称“冷事实放单片 INT4”是违背实证规律的；相反，我方列式 Radix-16 双片 `S=2`（8-bit）恰好命中了 `2404.05405` 验证的 **`0.25 bit/param-bit` 黄金甜点**！
- **我方具备真实窄增量/互补价值之处**：
  - 工程落地闭环：`2404.05405` Result 9 证明了 32 专家 MoE 能以总参 1.3× 极低代价存全量知识，却未造外存推理系统；我方 Route A（`<2 GiB` 显存 + 列式位平面 `S=2` 主机冷专家库 + 0-FP CUDA-Graph/Megakernel）正好将“MoE 总参存冷事实”转化为真实低显存推理引擎。
  - 但就 **`D.5` 科学主张本身**而言，我方目前没有任何超越 `2404.05405` 的理论或实证增量。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正建议**：将 `D.5` 由当前 `P` 修正为 **`P / U`**（核心香农容量律与 2 bit/param 常数已被 `2404.05405` 与 `2604.24827` 彻底覆盖；我方 `Lab J v2` 仅为 8 秒玩具实验且含多处内部基线漏洞；同时必须在文章 23 与总账中修正“PTQ INT4 适合存冷事实”的过宽表述）。
- **对方向 A（下一代原生整数芯片 + 理论发文）的可执行启示**：
  - **直接攻克 `2404.05405` Sec 8 明确留下的开放问题**：在 `bioS(N)` / `bioD` 受控基准上，对 **从头训练（QAT / 纯整数训练）的 Signed-INT4（`S=1`）vs 平衡 Radix-16（`S=2`, 8-bit）vs NVFP4 / MXFP4（E2M1+E8M0）vs BF16** 做同起点容量标度实验，测量 **每物理比特知识容量 $R_{\text{bit}} = R(F)/b$**。若能证明从头训练的均匀 INT4（配合 H128 + E8M0 + SR）将容量从 PTQ 的 `0.7 bit/param` 救回至 `≥1.2–1.5 bit/param`（即 `0.30–0.38 bit/param-bit`，反超 INT8 的 `0.25` 与 FP4 E2M1），这将构成方向 A 极具杀伤力的第一性原理论文主结果！

---

## 二、论文 2 精读：`2604.24827` — *Incompressible Knowledge Probes: Estimating Black-Box LLM Parameter Counts via Factual Capacity*

> **元信息**：Bojie Li (Pine AI)，arXiv:2604.24827v2，2026 年 7 月 5 日，共 81 页（正文 pp.1–33，参考文献 pp.34–38，附录 A–J pp.39–81）。**已读页码：1–81（100% 全文含全部 201 模型表、回归表、审计日志与指纹表）**。

### (1) 核心问题与适用前提
- **核心问题**：(a) 能否仅通过黑盒 API 测量大模型存储的“不可压缩事实知识量”，反向估算闭源前沿模型的有效参数规模（替代误差 2×+ 且依赖外部硬件假设的推理经济学）？(b) 广泛传言的“密度定律（Densing Law，每 ~3.5 个月单参能力翻倍）”是否意味着参数缩放已经终结？还是它只适用于可压缩的程序性推理能力，而对不可压缩事实容量完全失效？(c) 能否仅靠罕见事实幻觉相似度在黑盒下识别模型血缘/蒸馏/重训？
- **适用前提**：
  1. 目标模型未启用外部检索增强（RAG，Section 7.5 指出全模型 T7 均 $\le 28\%$ 表明未挂载此类检索）；
  2. 模型预训练数据覆盖与训练充分度大致可比（若模型经过极端安全拒答微调如 Claude Sonnet 4 / Opus 4.7–4.8，在无惩罚 $\lambda=0$ 下估计值仅为**下界**，Section 7.1）；
  3. 探针题库本身未泄露到预训练集中（故题库生成流水线本身是基准，必要时可从不交实体重新采样）；
  4. 大于 1T 参数的外推依赖极少开源锚点（当前仅 DeepSeek V4 Pro 1.6T 与 Kimi K2.5/K2.6 1T 两个锚点，Section 7.5）。

### (2) 数学原理、精确公式/定理与证明深度
- **参数三分模型（Section 3.3，p.6）**：将模型总参数量分解为
  $$N = N_{\text{fact}} + N_{\text{proc}} + N_{\text{ling}},$$
  分别对应事实关联存储、程序性技能（推理/解析/指令遵循）、语言能力（句法/词法）。Densing Law 可持续压缩 $N_{\text{proc}}$ 与 $N_{\text{ling}}$，但 $N_{\text{fact}}$ 受香农熵硬下界锁死（引用 Allen-Zhu & Li ~2 bit/param 与 Morris et al. 2025 ~3.6 bit/param）。
- **频率–容量对数线性模型（Section 3.4 & 4.4，pp.6, 9）**：网络事实频率服从 Zipf 幂律分布，更大参数量将记忆截断阈值沿长尾下推，每层难度 $i$ 的准确率服从移位逻辑 Sigmoid：
  $$T_i(N) = \frac{L_i}{1 + \exp(-k_i(\log N - m_i))}.$$
  7 层移位 Sigmoid 的等权均值在宽跨度 $\log_{10}(N)$ 上近似线性：
  $$A = \alpha \cdot \log_{10}(N) + \beta \quad \Longrightarrow \quad \hat{N} = 10^{(A - \beta)/\alpha}.$$
- **Densing Law 证伪回归方程（Section 6.7 & Appendix F，pp.17, 64）**：
  $$\text{acc} = \beta_0 + \beta_1 \log_{10}(N_B) + \beta_2 \cdot \text{months}.$$
  在每 `3.5` 个月有效参数翻倍的 Densing Law 假设下，理论时间斜率预测为：
  $$\beta_2^{\text{Densing}} = \frac{\beta_1 \log_{10}(2)}{3.5} \approx +0.01285 / \text{month} \quad (\approx +15.4\text{ pp/year}).$$
- **知识指纹三指标（Section 6.9 & Appendix H，pp.20–21, 67）**：在 400 道 T5–T6 罕见探针上定义正确集 Jaccard 相似度 $J$、独立零假设提升度 $\text{Lift} = \text{obs}/\text{exp}$，以及**幻觉相似度 $\text{HSS}$**（两模型均非拒答且答错的题中，给出相同标准化错误答案的比例）。
- **证明深度审计**：属于**现象学信息论建模 + 严密统计计量检验**（OLS、4000 次非参数 Bootstrap、留一交叉验证 LOO-CV、双侧 $t$ 检验、$\lambda \times \text{flooring}$ 敏感性全矩阵），无新的数学定理证明，其理论基石直接援引 `2404.05405` 与香农熵。

### (3) 数值格式、编码、尺度与比特开销
- **无量化/数值格式维度**：本文全程在黑盒 API 层评测（OpenRouter 与本地 Ollama），**未记录也未控制**各 API 背后的推理数值格式（BF16 vs FP8 vs INT8/INT4/FP4 量化服务）。事实上，Section 7.5（p.31）承认 API 端可能存在未知量化或投机解码导致的非确定性，但未隔离量化比特宽度 $b$ 对 IKP 容量的影响。
- **信息量尺度估计（Section 3.1，p.6）**：估算单条创立年份事实扣除先验时代分布（1500–2025 约 500 种可能）后仍含约 **`~9 bits`** 不可压缩信息。

### (4) 核心算法、在线/离线开销与复杂度
- **两阶段探针生成与 6 级地标校准（Section 4.1–4.2 & Appendix A，pp.7–8, 39–43）**：
  - Phase A（GPT-5 生成）：401 题（82% 落入 T1–T2，证明 LLM 无法可靠生成超越自身知识边界的难题）。
  - Phase B（外部语料落地）：557 道 Wikidata SPARQL 题（经 10 轮审计、~120 次人工核验、119 项修正后覆盖 16 类事实）+ 345 道 DBLP/OpenAlex 计算机学者题（两段式：子领域 + 可验证论文/系统/机构/合作者证据包，剔除 ML/AI 子领域防污染）+ 97 道手工题 = 1,400 题。
  - 五大质量过滤：可计算规则过滤、6 地标单调性过滤（剔除 ~15% 非单调题）、重名碰撞过滤、ML 污染过滤、Wikidata 模板限定词落地；后置自动化冲突审计再剔除 89/1400（6.4%），保留 **`1,311` 道洁净探针**。
- **评判与计分（Section 4.3 & Appendix B）**：
  - 使用 Gemini 3 Flash Preview（$T=0$，低推理力度，人工核验误判率 `0.1–0.2%`）；学者题采用 4 分类证据感知评判（`STRONG +1.0` / `WEAK +0.5` / `REFUSAL 0` / `WRONG λ`）。
  - **v2 关键修订（响应 LessWrong 外部审计 Sturb & LawrenceC 2026）**：采用无惩罚 **`λ = 0`** 作为默认点，从而彻底消除每层是否截断于 0（flooring）的自由度（Appendix B Table 11 显示 $\lambda=-1.0$ 时 floored 与 unfloored 会把 GPT-5.5 估值从 `1.5T` 拨到 `4.9T`！）。
- **开销**：单模型评测仅需 1,311 次短文本 API 推理 + 1,311 次 Flash 评判；全套 10 轮审计与重校准共耗时 ~10,000 次地标+评判调用。

### (5) 硬件/内核/系统实现
- 纯黑盒 Python 评测套件 + OpenRouter API / 本地 Ollama 调用 + 交互式 Web 看板（已开源 `19PINE-AI/ikp`）；无底层 GPU 内核、RTL 或训练系统实现。

### (6) 实验规模、模型、基准与精确量化结果
- **评测规模**：**`201` 个模型 × `27` 家厂商**，其中 **`93` 个开源权重模型**（19 家厂商，跨度 **`135M` `smollm2-135m` 至 `1,600B` `deepseek-v4-pro`**，超 4 个数量级）用于校准，**`97` 个闭源模型**用于估值，**`100` 个带发布日期开源模型**（2023-09-27 至 2026-06-12）用于 Densing Law 检验。
- **精确量化结果**：
  1. **主标定曲线（Table 1 & 12，pp.10, 46）**：全 93 开源模型斜率 **`0.159`**（参数每增 10× 准确率涨 15.9 pp）、截距 `0.242`、**`R² = 0.910`**；稠密模型（n=52）斜率 `0.151, R² = 0.875`；**MoE（n=41）总参数 `R² = 0.667`（斜率 `0.145`）远胜激活参数 `R² = 0.412`**（图 2，p.11）。
  2. **留一交叉验证 LOO-CV（Section 6.2, Fig. 3，pp.11–12）**：$R^2 = 0.907$，中位倍数误差 **`1.48×`**，**`72%`** 落在 2× 内，**`86%`** 落在 3× 内，90% 预测区间因子 **`3.20×`**。
  3. **Densing Law 强证伪（Section 6.7 & Appendix F Tables 17–18，pp.17, 64–65）**：
     - 基准 $\beta_1 = 0.1494$（$R^2 = 0.8148$），Densing 预测时间斜率 **`+0.01285 / month`**；
     - 实测时间斜率 **`+0.00131 / month`**（SE `0.00099`，95% Bootstrap CI `[-0.00037, +0.00326]`，$p = 0.19$ 不可区分于 0），以 **`t = -11.64, p < 10^{-15}`** 彻底拒绝 Densing 预测！控制 thinking 和 MoE 后为 `+0.00069 / month`（$p = 0.52$ vs 0，$t = -10.93, p < 10^{-15}$ vs Densing）。
  4. **对比常规基准（Table 3, Fig. 7，pp.18–19）**：固定 $\log_{10} N$ 下，推理重度基准随时间剧烈漂移——GPQA Diamond（$R^2=0.520$）时间斜率 **`+1.99 pp/month`**（一年涨 24 分），MMLU-Pro（$R^2=0.689$）`+0.82 pp/month`，MMLU（$R^2=0.705$）`+0.58 pp/month`；而纯事实基准 SimpleQA（$R^2=0.904$）仅 **`+0.03 pp/month`**，IKP（$R^2=0.910$）仅 **`+0.09 pp/month`**。
  5. **前沿闭源有效容量带（Table 2，p.13，90% PI ~3.2×）**：GPT-5.5 Pro（83.4%，~5.3T [1.7T–17.1T]）、GPT-5.5（82.6%，~4.7T）、Claude Fable 5（80.5%，~3.5T）、Gemini 2.5 Pro（79.5%，~3.0T）；GPT-4.1 / GPT-5 / o3 / Grok-3 / Grok-4 聚集在 ~2T 带（注：Gemini 3.x 因 3.1 Pro 是 T6 地标被排除）。
  6. **Thinking 模式效应（Section 6.5, Fig. 5，p.15）**：30 对基线/思考模型均值仅 **`+2.3 pp`**（范围 `-11.0` 至 `+17.3 pp`），增益集中在 T3–T4 而在 T7 归零，说明 CoT 仅辅助检索而非创造存储知识。
  7. **安全对齐“沉默税”（Section 7.1，p.29）**：Claude Sonnet 4（51.1%）比 3.7 Sonnet（72.6%）低 `21.5 pp`，主因 T5 拒答率从 `15%` 暴涨至 `85%`。
  8. **知识指纹（Section 6.9 & Appendix H Tables 19–21）**：同权重变体 $\text{HSS} \ge 0.30$（如 GPT-5/Pro `0.561`），血缘后训 $0.10 \le \text{HSS} < 0.30$（DeepSeek V3→V3.1 `0.227`），重训 $\text{HSS} < 0.10$（GPT-5→5.1→5.2→5.3→5.4 均 `<0.10`）；跨厂异常点中 ERNIE 4.5 对 4 家模型同时达 `HSS = 0.36–0.50`。
  9. **记忆决定因素（Section 6.10，pp.23–28）**：学者引用数仅解释约 35% 方差（Spearman $\rho = 0.575$），具名开源工件（$\ge 10\text{K}$ GitHub Stars 或维基页 $\implies \ge 86\%$ 识别率）与名字唯一性（2× 差异）主导；Wikidata 实体识别中英文维基浏览量（$r=0.774$）完全吸收多语言词条数（$r=0.502$）。

### (7) 对方方案的已知局限与盲区
1. **估算粗糙度高**：90% 预测区间宽达 **`3.20×`**（上下各 3.2×，即跨度约 10×），且 >1T 参数仅有 2 个开源锚点，存在外推风险。
2. **拒答与后训练混杂**：在 $\lambda=0$ 下无法区分“不知道”与“知道但拒答”，导致高安全对齐模型（如 Claude Opus 4.7/4.8、Llama 4 Scout ECR `0.17×`）被严重低估；反之若加惩罚 $\lambda < 0$，单个模型估值会随厂商漂移 2–3×。
3. **完全忽略权重位宽/量化维度**：没有研究“同等参数量 $N$ 下，BF16 vs FP8 vs INT8 vs INT4 服务”是否改变 IKP 长尾准确率，也没有把参数量 $N$ 换算为物理比特预算 $N \cdot b$。
4. **局部数据质量瑕疵**：仍有 9 道 T7 题正确率 >25% 属错分（Section 7.5），且地标模型（L1–L5）参与了校准拟合（尽管 LOO-CV 缓解了偏置）。

### (8) 与我方对应方案的硬核逐维对照
- **对方全面领先/碾压我们的方面**：
  - **真机大模型规模与统计铁证**：在 201 个真实前沿 LLM（135M–1.6T）上直接拆解“可压缩程序能力（Densing Law 成立）”与“不可压缩冷事实（Densing Law 被以 $p<10^{-15}$ 证伪）”，比我方 `Lab J v2` 的 8 秒 `mod 64` 玩具脚本和已撤回的 16 模型 `S/N` 回归强出数个数量级。
  - **方法论纠偏镜像**：我方 [02_intelligence_density_and_honest_boundaries.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/science/02_intelligence_density_and_honest_boundaries.md) 刚发现用 $S(N)/(bN)$ 回归会导致分母 $1/N$ 主导的伪高 $R^2$；而 `2604.24827` 展示了正确的计量范式——直接用得分对 $\log_{10}(N)$ 和时间做多元回归，并对比推理基准（GPQA `+1.99 pp/month`）与事实基准（IKP `+0.09 pp/month`）。
- **本质重叠与相互印证**：
  - **冷事实 vs 程序核二分法**：`2604.24827` 的 $N = N_{\text{fact}} + N_{\text{proc}} + N_{\text{ling}}$ 与我方文章 23 的“Cold Facts（受香农墙死锁）vs Algorithmic Core（可压缩杠杆）”概念完全同构；对方在 41 个真实 MoE 上证实总参预测知识远胜激活参（$R^2=0.67$ vs $0.41$），也与我方 Route A 冷专家外存的物理前提完全一致。
- **我方可能的窄增量切入点**：
  - `2604.24827` 完全未测**位宽/量化维度**！用 IKP 探针集去实测同一模型家族在 `BF16` vs `AllINT4 (S=2, 8-bit)` vs `AllINT4 (S=1, 4-bit)` vs `FP4` 下的 **T1–T7 分层长尾知识退化**，既能检验我方 AllINT4 的真实冷知识保真度（弥补我们目前只测 MMLU 的盲区），又能在量化精度维度补上 `2604.24827` 的空白！

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正建议**：确认并强化 `D.5` 降级为 **`P / U`**；同时在 `D.4`（已撤回 `F`）的注释中补充：`2604.24827` 已用多元回归（$A \sim \log_{10} N + \text{months}$）给出了不依赖分母 $1/N$ 伪相关的严格统计范式。
- **对方向 A 的可执行启示**：
  - **把 IKP 纳入 AllINT4 / 下一代原生整数芯片的必测“长尾事实压力计”**：常规基准（MMLU/GSM8K）受程序压缩与饱和效应掩盖，极易产生“INT4 无损”的假象；用开源的 IKP 评测（尤其 T3–T6）对比同模型的 `BF16` / `S=2 (8-bit)` / `S=1 (4-bit)` / `MXFP4`，可直接量化各数值格式对**不可压缩冷事实**的真实伤害，为芯片上 `S=1`（算法核快算）与 `S=2`（冷事实高保真）的位平面双档位提供无可辩驳的实测依据。

---

## 三、论文 3 精读：`2404.09937` — *Compression Represents Intelligence Linearly*

> **元信息**：Yuzhen Huang*, Jinghan Zhang* (HKUST), Zifei Shan (Tencent), Junxian He (HKUST)，发表于 **COLM 2024**（arXiv:2404.09937v2，2024 年 8 月 19 日），共 22 页（正文 pp.1–10，参考文献 pp.11–16，附录 A–E pp.17–22）。**已读页码：1–22（100% 全文含全部数据表与消融附录）**。

### (1) 核心问题与适用前提
- **核心问题**：长期以来学界流传“压缩即智能”（Hutter 2006；Legg & Hutter 2007；Delétang et al. 2024），但实证研究此前仅局限于**同一模型系列或同一训练轨迹的检查点**（共享架构、词表与数据分布）。本文检验：在**跨厂商、跨规模、跨词表、跨架构（含 MoE 与 Mamba 混合架构）的异构预训练 LLM** 之间，对外部未见语料的无损压缩率（BPC）是否与下游智能基准得分普遍呈线性相关？
- **适用前提与显式边界（Section 3.2 & Section 5，pp.4–5, 10）**：
  1. **仅限 Base 模型**：对齐/指令微调模型不再是通用文本分布压缩器，被显式排除；
  2. **仅限短/中上下文区间**：统一截断至 **1900 token** 上下文窗口以匹配下游基准长度（<2048 token）；
  3. **仅限已充分训练/能力已涌现的模型**：排除弱训练或未涌现区间（6B–72B 为主，唯一例外 DeepSeek-Coder-1.3B）；
  4. **域对齐前提**：压缩语料必须与目标能力域粗粒度对齐（Section 4.2 Fig. 6 证明跨域时相关性剧降）；
  5. **离线摊销压缩前提**：不计入模型自身参数编码比特数（假设待压缩语料无限大以摊销模型体积，Section 2 p.3）。

### (2) 数学原理、精确公式/定理与证明深度
- **信源编码与算术编码等价（Section 2，Eq. 1，p.3）**：给定数据分布 $p_{\text{data}}$ 与自回归模型 $p_{\text{model}}$，算术编码可达的最优期望码长为交叉熵：
  $$\text{Optimal \# Bits on Average} = \mathbb{E}_{x \sim p_{\text{data}}}\left[\sum_{i=1}^n -\log_2 p_{\text{model}}(x_i \mid x_{1:i-1})\right].$$
- **跨词表统一指标 BPC（Section 3.2，Eq. 2，p.4）**：为消除不同分词器每 token 字符数差异，定义每字符比特数：
  $$\text{BPC} = \frac{-\log_2 p_{\text{model}}(X)}{T} = \frac{\sum_{i=1}^N -\log_2 p_{\text{model}}(x_i \mid x_{1:i-1})}{T},$$
  其中 $N$ 为模型分词后的总 token 数，$T$ 为语料总字符数。
- **统计拟合**：用 Pearson 相关系数 $\rho$ 与线性回归均方根误差 RMSE $e$ 衡量 BPC 与基准均分的相关性；用 `MIN-K% PROB`（$k=20$，Shi et al. 2024）检测测试集/训练集污染离群点（Section 3.3，p.5）。
- **证明深度审计**：**纯经验相关性研究，无新数学定理或证明**。论文既未从第一性原理推导为什么下游准确率应是 BPC 的**线性函数**（而非对数/Sigmoid/幂律函数），也未纳入模型参数量 $P$ 或比特数 $P\cdot b$。

### (3) 数值格式、编码、尺度与比特开销
- **模型比特开销被刻意摊销省略**：正文 p.3 明确声明：*“Strictly speaking, one needs to access the language model parameters to recover the original data... However, such a cost can be amortized and becomes negligible”*。因此本文衡量的是**纯条件交叉熵压缩率（离线 BPC）**，而非包含模型体积的最小描述长度（MDL / 柯氏复杂度）。
- **无量化/低比特实验**：所有 31 款基座模型均按常规开源浮点精度评测，未涉及 INT8/INT4/FP4 量化对 BPC-智能线性关系的影响。

### (4) 核心算法、在线/离线开销与复杂度
- **滑动窗口 BPC 评测（Appendix A.1，p.17）**：固定上下文窗口 1900 token、步长 stride = 512，降低句首冷启动困惑度尖峰。
- **防泄露新鲜语料构建（Table 1 & Appendix A.2，pp.4, 17）**：
  - 知识与常识：Common Crawl `2023-40`（23/09–23/10，CCNet 清洗，文档级采样 **`131M` 字符**）；
  - 代码：GitHub Python 仓库（23/06–23/09，CodeParrot 清洗，分段采样保留文件间依赖，**`98M` 字符**）；
  - 数学推理：ArXiv 23/09–23/10 主标签 `math` 的 LaTeX 源码经 `pandoc` 转 Markdown，**`101M` 字符**。
- **抗 MCQ 过拟合协议（Appendix D，pp.20–22）**：MMLU 采用 **cloze-style**（仅给问题、不给选项，按选项似然排序）替代默认 MCQ 格式，防止模型靠多选题刷榜破坏线性规律。
- **采样规模收敛分析（Section 4.2, Fig. 7 & Appendix C Table 10）**：语料达 **`~3M` 字符**后 $\rho$ 与 RMSE 即趋于饱和；3 次独立重采样 `131M` 字符的 BPC 标准差仅 **`0.0021`**。

### (5) 硬件/内核/系统实现
- 标准开源推理评测框架（`lm-evaluation-harness`、DeepSeek-Coder、InCoder、OpenCompass、AGIEval），贪婪解码（generation-based）与长度归一化困惑度（perplexity-based）；无自定义硬件内核或吞吐优化报告。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模（Table 2，p.6）**：**`31` 款开源 Base LLM**，含 9 个通用系列共 19 款（`6B–72B`：DeepSeek-LLM、Falcon、Jamba-52B 混合 Transformer-Mamba MoE、Llama-1/2、Mistral-7B、Mixtral-8x7B、Qwen、Yi）+ 9 款代码模型（`1.3B–34B`）+ 3 款数学模型（`7B–34B`）。
- **核心量化结果（Fig. 1–4 & Tables 4–9，pp.1, 7–8, 18–20）**：
  1. **总览（19 款通用模型 × 12 基准均值 vs 3 语料 BPC 均值）**：**`ρ = -0.931`**，RMSE **`e = 0.031`**（3.1%）。
  2. **知识与常识（Common Crawl BPC）**：总体 **`ρ = -0.935, e = 0.019`**；单项：TriviaQA `-0.951 (e=0.022)`、NQ `-0.925 (e=0.023)`、ARC-C `-0.913 (e=0.023)`、MMLU-cloze `-0.890 (e=0.021)`、HellaSwag `-0.881 (e=0.016)`。若改用教科书语料，MMLU 升至 **`ρ = -0.930, e = 0.017`**（Appendix E Fig. 11）。
  3. **代码能力（GitHub Python BPC）**：总体 **`ρ = -0.937, e = 0.040`**；单项：DS-1000 `-0.946 (e=0.032)`、MBPP `-0.916 (e=0.055)`、HumanEval `-0.903 (e=0.050)`。
  4. **数学推理（ArXiv-Math BPC，经 MIN-K% PROB 剔除疑似含 GSM8K/MATH 数据的 Qwen 7B/14B/72B 离群点后）**：总体 **`ρ = -0.953, e = 0.031`**；单项：SAT-Math `-0.933 (e=0.044)`、GSM8K `-0.922 (e=0.068)`、MMLU-Math `-0.916 (e=0.022)`、MATH `-0.899 (e=0.033)`。
  5. **反例与边界消融**：
     - 跨域失配（Fig. 6，p.9）：数学基准 vs CC BPC 跌至 **`ρ = -0.623 (e=0.089)`**；常识基准 vs Python BPC 跌至 **`ρ = -0.826 (e=0.030)`**；
     - 跨能力任务 PAL-GSM8K（Fig. 8，p.10）：混合 Python + ArXiv-Math BPC 达 **`ρ = -0.929 (e=0.075)`**，远超单语料 `-0.731` / `-0.787`；
     - MMLU 默认 MCQ 格式（Appendix D Fig. 10 & Table 11，pp.21–22）：相关性崩至 **`ρ = -0.660 (e=0.098)`**（Yi/Qwen 暴涨 ~20 分）。

### (7) 对方方案的已知局限与盲区
1. **时代与能力区间过窄（高 BPC 尾区假象）**：所测模型均为 2023–2024 初的较老基座（Python BPC 集中在 `0.22–0.39`），论文 4（`2505.11441`）直接证明一旦进入现代强代码模型低 BPC 区间，线性关系崩溃！
2. **仅测离线 BPC，不计模型自身比特数**：完全无法区分“1B 小模型 BPC=0.50”与“70B 大模型 BPC=0.50”的压缩效率差异——严格信息论意义上的总压缩长度必须包含模型描述比特 $P\cdot b$。
3. **无对齐/RLVR/推理模型覆盖**：排除 SFT/RLHF/CoT 模型后，无法解释现代后训练/推理算力缩放带来的智能跃升。
4. **单语言/单任务偏差**：代码仅测 Python 补全，且对 DeepSeek-Coder 高出拟合线仅作“私有数据猜测”无法验证（p.9）。

### (8) 与我方对应方案的硬核逐维对照
- **对方领先我们的方面**：`2404.09937` 用 31 款跨架构真实大模型 × 12 个标准基准 × 3.3 亿字符新鲜外部语料，建立了跨家族压缩率与下游基准的首个系统实证基线；而我方 `D.6` 没有任何真实 LLM 的 BPC-智能实验证据（账本自承 `—`）。
- **本质重叠与核心分歧**：
  - 我方在文章 23 及 `D.6` 中笼统谈论“压缩即智能”，核心直觉完全落在该系列先驱覆盖之内；
  - 但我方关注的是**给定物理比特预算 $N\cdot b$ 下的参数压缩效率（即把模型自身也算进总比特，接近 MDL / 率失真视角）**，而 `2404.09937` 忽略了模型参数比特 $N\cdot b$，仅把模型当免费黑盒去测外部文本的交叉熵 BPC。这两者在信息论上分属“模型大小约束下的率失真”与“无限摊销下的交叉熵预测”，我方此前未在文档中清晰划界。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正建议**：`D.6` 维持 **`P`**，但建议在注释中明确写死两项边界：(1) 我方目前无自测证据；(2) `2404.09937` 的“线性”仅在早期 Base 模型高 BPC 区间成立（已被 `2505.11441` 修正为对数/非线性），且其离线 BPC 摊销了模型参数比特，不能直接等同于含模型体积的物理比特智能密度。
- **对方向 A 的可执行启示**：在 T1a（125M–350M 真语料多层纯整数 vs FP4 训练对比）中，采用**滑动窗口未见新鲜语料 BPC** 作为无污染、跨分词器、低方差的主评测指标（仅需 3M–10M 字符即收敛，std `0.002`），替代易过拟合或噪声明显的短步合成损失，并显式绘制 **总压缩比特（模型物理比特 $P\cdot b$ + 语料编码比特 $T\cdot \text{BPC}$）的 MDL Pareto 前沿**！

---

## 四、论文 4 精读：`2505.11441` — *Is Compression Really Linear with Code Intelligence?*

> **元信息**：Shijie Xuyang† (复旦/阶跃星辰), Xianzhen Luo† (哈工大), Zheng Chu, Houyi Li, Siming Huang, Qiufeng Wang, Wanxiang Che, Qingfu Zhu* (哈工大), Shuigeng Zhou* (复旦)，*Science China Information Sciences*（预印本在审），arXiv:2505.11441v5，2026 年 3 月 26 日，共 18 页（正文 pp.1–10，参考文献 pp.10–13，附录 A–D pp.13–18）。**已读页码：1–18（100% 全文含全部单基准拟合图与开源验证集明细表）**。

### (1) 核心问题与适用前提
- **核心问题**：直接质疑并检验论文 3（`2404.09937`）的“压缩率与代码智能呈线性关系”假说。指出前作存在三大缺陷：(a) 仅测老一代弱代码模型；(b) 仅测 Python 代码补全，忽略多语言与四类原子任务（生成、解释、推理、修复）；(c) 预训练 Base 模型在多任务评测中存在严重的格式不遵从（输出空串、`TODO`/`pass` 占位符）及部分模型预训练混入指令数据导致的不公平。由此追问：**在现代强 Code LLM、多语言多任务公平评测下，代码 BPC 与代码智能的真实函数形式是什么？**
- **适用前提**：
  1. 面向开源预训练 Base Code LLM（`1.5B–70B`）；
  2. 需要对每个待测 Base 模型执行轻量级 **Format Annealing**（4,995 条 GitHub 来源微调样本，1–4 epoch）以解耦格式错误与内在代码智能；
  3. 仍属于离线外部语料压缩评估（未计入模型参数存储比特）。

### (2) 数学原理、精确公式/定理与证明深度
- **BPC 双因子分解（Section 3.1.1，Eq. 1，p.3）**：
  $$\text{BPC} = \sum_{i=1}^N \log\left(\frac{1}{p_i}\right)\cdot\frac{1}{M} = \underbrace{\frac{1}{N}\sum_{i=1}^N (-\log p_i)}_{R_1\text{ (model compression / train loss)}} \cdot \underbrace{\frac{N}{M}}_{R_2\text{ (vocab compression)}}.$$
  *(精读审计勘误：正文 p.4 文字误将 $N$ 写为 "vocabulary size"，而 Eq. 1 中 $N$ 实际是语料分词后的 token 总数、$M$ 为字符总数；且 Eq. 1 未显式标注 $\log_2$，直到 Eq. 2 才写 $\log_2$。)*
- **滑动窗口调整 BPC（Section 3.1.2，Eq. 2，p.4）**：窗口 $W$、步长 $V = W/4$，首窗口全保留、后续窗口仅保留末尾非重叠的 $W/4$ 段，兼顾跨块上下文依赖与 `7/8` 上下文利用率：
  $$\text{BPC}_{\text{aj}} = \frac{1}{M}\sum_{k=0}^K \sum_{i=kW}^{(k+1)W} I_{\text{valid}}(i)\left(-\log_2 p_\theta(x_i \mid x_{1:i-1})\right).$$
- **两阶段分层加权综合得分（Section 4.1，Eq. 3，p.6）**：任务类间等权（$1/N$），类内按各基准样本量 $|D_{k,j}|$ 加权：
  $$C = \frac{\sum_{k=1}^N \sum_{j=1}^{M_k} w_{k,j} s_{k,j}}{\sum_{k=1}^N \sum_{j=1}^{M_k} w_{k,j}}, \qquad w_{k,j} = \frac{1}{N}\cdot\frac{|D_{k,j}|}{\sum_{i=1}^{M_k} |D_{k,i}|}.$$
- **核心实证发现（对数律，Section 4.2 & Appendix B）**：$\log C$ 与 BPC 呈线性关系（即 $C$ 随 BPC 呈**指数衰减**，或等价地 $\text{BPC}$ 与 $\log C$ 线性相关），论文称之为“logarithmic relationship”，并解释前作 `2404.09937` 的线性结果只是高 BPC 尾区的局部线性近似。
- **证明深度审计**：**纯经验拟合工作，无理论推导**，且 Appendix B 存在明显统计方法瑕疵——将变换后 $\log C$ 的 RMSE（`0.057`）直接与未变换 $C$ 的 RMSE（`0.115`）比大小（二者量纲不同，应将预测值反变换回 $C$ 空间再比 RMSE；真正有效的尺度不变指标是 Pearson 相关系数从 `-0.910` 提升至 `-0.956`）。

### (3) 数值格式、编码、尺度与比特开销
- **训练与评测精度**：Format Annealing 采用 **BF16** + DeepSpeed ZeRO-3；评测 BPC 与下游生成均未测试任何低比特量化格式（无 INT8/INT4/FP4 对比），也不计入模型参数自身比特成本。

### (4) 核心算法、在线/离线开销与复杂度
- **无泄露多语言验证集构建（Section 3.1.3 & Appendix D Table D1，pp.4–5, 18）**：
  - **开源验证集**：采集 2024 年 5 月–11 月（晚于参评模型截止期）GitHub 新建仓库，经 OpenCoder 规则清洗 + 编译语法检查 + MinHash-LSH 去重 + 类别加权采样，得 **`3,900` 条样本、`17,197,035` 字符**，覆盖 9 种语言（Python 41.21%、Java 11.75%、JS 10.85%、Go 9.30%、R 8.49%、HTML 5.19%、C++ 5.01%、C 4.16%、SQL 4.05%）；
  - **闭源内部验证集**：内部高质量代码库，去短于 128 token 文件、去合成代码、LLM 语法检查 + 3 位资深工程师人工审核。
- **Format Annealing 算法（Section 3.2.2 & Appendix A，pp.5–6, 13）**：
  - 整合 3 个源自 GitHub（假设已被预训练见过）的数据集：CommitPackFT（50K 筛至 3,855 条，经 GPT-4o 验证报错/修复并改写对齐 LiveCodeBench 格式）、LeetCode（3,077 题，经 GPT-4o 对齐格式）、CodeSearchNet（5-gram 去重 + GPT-4o 筛选得 8,699 条），最终抽样 **`4,995` 条**。
  - **早停策略**：每 epoch 在 MBPP+ 上统计预处理后空串输出比例，降至 **`≤ 1%`** 即停训（最多 4 epoch），以尽量减少对基础模型分布的扰动（Table 1：StarCoder2-3B 空串 `136 → 1`，CodeGemma-2B `55 → 2`，CodeLlama-7B `10 → 2`，Qwen2.5-Coder-7B `13 → 4`，Granite-8B-Code `12 → 3`）。
- **OmniCodeBench 评测开销**：温度 `0.2`、top-p `0.95`，每题采样 **`10` 次**取平均通过率，横跨 9 个基准（McEval、BIRD、Spider、LiveCodeBench-Fix、HumanEvalExplain、CRUXEval-I/O、HumanEval、MBPP、BigCodeBench）。

### (5) 硬件/内核/系统实现
- Format Annealing 在 **`8 × A100-80GB`** 上用 DeepSpeed ZeRO-3（BF16、BS=128、LR=1e-4、warmup 0.1）运行；无自定义 GPU 内核、量化算子或推理延迟/吞吐优化数据。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：**`21` 款现代开源 Code/通用 Base 模型**（`1.5B–70B`，涵盖 Qwen2.5-Coder 7B/14B/32B、DeepSeek-Coder-7B-v1.5、StarCoder / StarCoder2 3B/7B/15B、CodeGemma-7B、CodeLlama 7B/13B/70B、Llama3.1 8B/70B、Yi-Coder 1.5B/9B、Granite-Code 8B/20B/34B、OpenCoder 1.5B/8B）。
- **精确量化结果（Section 4.2, Fig. 3–6, Appendix B–C）**：
  1. **主结果（对数关系 $\log C$ vs BPC）**：
     - 开源验证集（Fig. 3，p.7）：**Pearson `ρ = -0.956`**，RMSE **`e = 0.057`（5.7%）**；
     - 闭源验证集（Fig. 4，p.7）：**Pearson `ρ = -0.956`**，RMSE **`e = 0.090`（9%）**；
     - 对比线性拟合 $C$ vs BPC（Appendix B Fig. B1，p.14）：相关性降至 **`|ρ| = 0.910`**，RMSE `0.115`（在 BPC `0.16–0.26` 的强模型区间，低 BPC 端斜率显著变陡）。
  2. **双向纠偏效应（Section 4.2，p.8）**：Format Annealing 一方面把格式出错严重的弱基座（如 CodeLlama-7B/13B）拉回拟合曲线，另一方面把预训练混入指令数据的强模型拉回曲线，双向收敛。
  3. **单基准相关性（Appendix C Fig. C1–C8，pp.14–18）**：HumanEval `|ρ|=0.910 (e=0.115)`、LiveCodeBench-Fix `0.889 (e=0.296)`、CRUXEval-O `0.885 (e=0.099)`、HumanEvalExplain `0.857 (e=0.125)`、CRUXEval-I `0.852 (e=0.110)`、BIRD `0.836 (e=0.300)`、Spider `0.814 (e=0.088)`、BigCodeBench-Full `0.799 (e=0.155)`。
  4. **单任务 / 单语言 / 异常基准分析（Section 5, Fig. 5–6，pp.8–9）**：单任务拟合均明显弱于多任务综合（Code Fix 因题少且难方差最大）；Python 拟合良好而 SQL 较差（预训练偏重 Python）；McEval 难以拟合对数律（Qwen 出现长重复/多语言噪声导致个位数得分，OpenCoder-1.5B 靠 C/C++ 异常反超 OpenCoder-8B）。

### (7) 对方方案的已知局限与盲区
1. **Format Annealing 引入的能力污染隐患**：4,995 条微调数据包含 LeetCode 算法题解与 GPT-4o 改写样本，尽管早停在 1% 空串率，仍无法严格排除“少量高质量算法 SFT 注入了额外程序性能力”的混杂效应（论文未做消融对比“仅纯格式映射模板 vs 含 LeetCode 题解”）。
2. **统计与文本瑕疵**：Appendix B 跨量纲比较 $\text{RMSE}(\log C)=0.057$ 与 $\text{RMSE}(C)=0.115$ 不规范；Eq. 1 正文把 token 数 $N$ 误述为词表大小；Appendix C 第 13 页存在未解析的 LaTeX 交叉引用 `??, ??`；图 B1–C8 标注 $\rho$ 漏写负号且纵轴实为 $-\log C$ 未标明。
3. **仅限代码域与全精度模型**：未检验非线性/对数关系是否同样存在于知识/数学域，也未测试任何低比特量化（INT4/FP4）或模型尺寸 $P\cdot b$ 对曲线的偏移。
4. **未解释非线性起源**：仅给出直观文字解释（中等难度基准下高 BPC 无法解题、低 BPC 边际增益暴涨），未建立与任务难度分布/Sigmoid 阈值或 $F \propto \sqrt{\text{KL}}$ 扰动敏感度的数学联系。

### (8) 与我方对应方案的硬核逐维对照
- **对方领先我们的方面**：用 21 款现代 1.5B–70B Code LLM + 1,720 万字符多语言无泄露验证集 + Format Annealing，实证修正了 `2404.09937` 的线性假说，揭示低 BPC 区间（强模型区间）下游代码得分对压缩率呈**非线性/指数敏感**；我方 `D.6` 无此类真实大模型实测数据。
- **与我方整体理论框架的深层联动（高价值洞察）**：
  - `2505.11441` 发现：**越强的模型（BPC 越低），单位 BPC 的微小变化引发的下游代码通过率波动越剧烈**（$dC/d\text{BPC} \propto -C$）。这与我方 `1.3 Term 3`（已认证窄新颖发现 $F_{\text{corr}} \propto \sqrt{\text{KL}}$，锐利强模型对小扰动/KL 极其敏感）以及 `1.4`（长程 CoT / 代码生成中单步微误差指数放大）在物理机制上高度呼应！
  - 在强模型低 BPC 区间，量化引起的微小 BPC/交叉熵增量（$\Delta \text{BPC}$）会被非线性放大为可观的代码 Pass@1 掉点——这也解释了为何我方 `theorem_s9_real_zoo_intelligence_density.json` 中部分中小模型 INT4 推理得分直接掉 8–10 分（如 Qwen3-1.7B `51.78 → 41.19`、Qwen3.5-9B `48.70 → 40.41`）。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正建议**：`D.6` 保持 **`P`**，并明确记录 `2505.11441` 对 `2404.09937` 的非线性修正——今后在我方一切论文与科普文章中，**禁止再把“压缩即智能”简写为线性等价**，而应区分：(a) 离线 BPC 与能力呈非线性（代码域近似对数/指数）且依赖域对齐与格式解耦；(b) 离线 BPC 不等于含模型自身比特数 $P\cdot b$ 的真实 MDL 压缩。
- **对方向 A 的可执行启示**：
  1. **给自研纯整数基座模型建立“Format Annealing + 滑动窗口未见 BPC”公平评测流水线**：在 T1a 或后续从头训练纯整数基座（125M–1B+）时，直接用 `BPC_aj`（stride $W/4$）作为训练全程的无饱和主指标，并在评测下游代码/推理能力前对所有对比基线（BF16 / NVFP4 / UFP4 / Pure-INT4）施加**完全同构的轻量 Format Annealing**，消除格式噪音导致的伪差距。
  2. **提出一个真正连接 `D.5 + D.6 + 1.3` 的可证伪新理论（方向 A 理论发文切入点）**：四篇先驱中没有任何一篇研究 **“量化位宽 $b$ 如何在 (不可压缩事实容量 $R_{\text{bit}}$, 离线压缩率 $\Delta\text{BPC}$, 下游非线性掉点 $\Delta C$) 三角中产生相变”**。若将我方已验证的局部翻转律（$F \propto \sqrt{\text{KL}}$）与 `2404.05405` 的 `bioS` 容量标度 + `2604.24827` 的 IKP 长尾探针 + `2505.11441` 的非线性 BPC 曲线打通，形成 **“有限位宽下的知识–推理双态率失真定律（Bit-Budgeted Fact vs Procedure Rate-Distortion）”**，才是能真正站上顶会的原创理论贡献！

---

## 五、对 `CLAIMS_VS_PRIOR_ART.md` 的精确修订清单

| 编号 | 当前主张 | 当前判定 | 建议修订判定 | 修订理由（基于本单元 4 篇全文精读 + 我方原始 JSON 审计） |
| :--- | :--- | :---: | :---: | :--- |
| **D.5** | 冷事实香农上界 / 单位参数知识容量 | `P` | **`P / U`** | 理论下界（Theorem 3.2）与规模实证已被 `2404.05405`（64×A100, 1M–0.5B, 2 bit/param 常数及 INT8/INT4/MoE/Junk 12 项结果）与 `2604.24827`（201 真实 LLM, 135M–1.6T, $p<10^{-15}$ 证伪事实域 Densing Law）彻底覆盖；我方 `Lab J v2` 仅为 `8.04 s`、`4K–32K` 参数玩具实验，且含固定事实量导致伪密度衰减、UCMC `7.39` 实测低于 `dense_d64_iso_allint4` `11.66`、`P4_3 pass=false` 等内部缺陷；此外文章 23“冷事实压入 INT4 单片”的断言与 `2404.05405` Result 8（PTQ INT4 每比特效率 `0.175` 劣于 INT8 `0.25`）直接冲突，必须在未完成 QAT 验证前收束为“推荐 `S=2`（8-bit）或待 QAT 检验”。 |
| **D.6** | 压缩即智能 | `P` | **`P`（补充边界）** | 维持 `P`（我方无真实 LLM BPC 自测证据），补充关键边界：(1) `2404.09937`（COLM 2024）仅覆盖老一代 Base 模型高 BPC 区间；(2) `2505.11441`（2026）在现代 Code LLM 多语言多任务 + Format Annealing 下将其修正为对数/非线性关系（$\log C \propto -\text{BPC}$）；(3) 两文均为摊销模型体积的离线 BPC，不等于包含模型权重比特 $P\cdot b$ 的 MDL 总压缩。 |

---

## 六、横向对比总表（我方方案 + 本单元 4 篇精读论文 × 核心维度）

| 对比维度 | 我方 `D.5 / D.6`（`Lab J v2` + 文章 23 + `02_honest`） | `2404.05405`（Allen-Zhu & Li, 2024 / ICLR 2025） | `2604.24827`（Bojie Li, Pine AI, Jul 2026） | `2404.09937`（Huang et al., COLM 2024） | `2505.11441`（Xuyang et al., SCIS Preprint 2026） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心问题** | 区分冷事实香农墙与算法核密度；冷专家外存/位平面架构动机 | 充分训练下 LLM 单位参数精确事实容量常数及 5 大影响因素 | 用不可压缩事实探针反推黑盒 LLM 参数量，检验 Densing Law 与血缘指纹 | 跨异构 LLM 检验外部语料无损压缩率（BPC）与通用智能的线性关系 | 挑战代码域线性假说，用多语言多任务+格式退火检验现代 Code LLM 真实规律 |
| **理论/数学深度** | 平凡香农界 $\le 1\text{ bit/bit}$；原反幂律因分母 $1/N$ 已撤回（`F`） | **极高**：Theorem 3.2 + Lemma F.1 严格证明含损失的紧致下界（$1-o(1)$ 紧） | **中等偏高**：$N=N_{\text{fact}}+N_{\text{proc}}+N_{\text{ling}}$、移位 Sigmoid 导出对数线性、Bootstrap/LOO 计量检验 | **偏浅**：引用香农信源编码与算术编码等价（Eq. 1–2），无线性机理推导 | **偏浅**：BPC 双因子分解与滑窗公式（Eq. 1–2）、两阶段加权（Eq. 3），无非线性机理推导（且 Appendix B RMSE 跨量纲对比有瑕疵） |
| **数值格式与位宽研究** | BF16 vs 平衡 Radix-16 `INT4 (4.0625 b/p)` 玩具对比；Route A 另有 H20 0-FP 推理核 | **核心实测**：FP16/BF16 训练 + **GPTQ INT8（无损，2.0 b/p = 0.25 b/bit）vs INT4（崩跌 >2× 至 0.7 b/p = 0.175 b/bit）**；未测 QAT | **无**：黑盒 API，未控制后端是否量化 | **无**：全精度开源 Base 模型；离线摊销忽略模型权重比特 | **无**：BF16 Format Annealing；离线摊销忽略模型权重比特 |
| **实验模型与规模** | `Lab J v2`: `4K–328K` 参数（8.04 s）；真实库 16 模型 `0.8B–358B`（跨家族混杂） | `1M–0.5B` 参数（GPT2/LLaMA/Mistral/0-MLP/32-MoE）；高达 `20M` 传记（~1B bits），`64×A100` 跑 8.5 天 | **`201` 真实 LLM × `27` 厂商**（93 开源 `135M–1.6T` 校准 + 97 闭源估值 + 100 定年检验） | **`31` 款开源 Base LLM**（19 通用 `6B–72B` 含 MoE/Mamba + 9 Code + 3 Math） | **`21` 款现代开源 Base Code LLM**（`1.5B–70B`，8 个家族），`8×A100-80GB` |
| **基准与核心量化结论** | 冷事实 `0.046–0.334 bit/bit`；mod-64 `8.63–13.54 bit/bit`（含设计缺陷，见 §零） | 1000-exp 恒 **`2 bit/param`**（`≤2.3`）；100-exp `1 bit/param`；GatedMLP 慢 `1.3×`；32-MoE 仅损 `1.3×`；7/8 垃圾损 `20×`、域前缀救回至 `2×` | IKP `1,311` 洁净探针：`R²=0.910`，LOO 中位误差 `1.48×`（90% PI `3.20×`）；MoE 总参 `R²=0.67` vs 激活 `0.41`；**以 `p<10^{-15}` 证伪事实域 Densing Law**（`+0.0013/mo` vs `+0.0129/mo`） | 12 基准 × 3.3 亿字符新鲜语料：总体 **`ρ=-0.931 (e=0.031)`**；常识 `-0.935`、代码 `-0.937`、数学 `-0.953`（去污染离群点后）；MCQ 格式崩至 `-0.660` | OmniCodeBench（9 基准 4 原子任务）+ `17.2M` 字符 9 语言验证集：**对数关系 `ρ=-0.956 (e=0.057)`** 优于线性 `|ρ|=0.910`；Format Annealing 使空串率降至 `≤1%` |
| **硬件/系统落地** | 另具 H20 `0-FP` CUDA-Graph/Megakernel 30.5B MoE `<2 GiB` 外存原型（Route A） | 标准 PyTorch + `tutel` + `auto_gptq`，无自定义硬件核 | 开源黑盒 API 评测套件 + Web 看板，无底层硬件核 | 标准评测框架，开源语料采集管线 | DeepSpeed ZeRO-3 退火微调，无底层硬件核 |
| **主要局限/盲区** | `Lab J v2` 玩具规模、固定事实量致伪衰减、UCMC 弱于同宽稠密；PTQ INT4 存冷事实与 `2404.05405` 冲突 | 仅合成独立三元组、未测 QAT/原生 INT4 训练、最大 0.5B | 90% PI 宽至 `3.2×`、>1T 仅 2 锚点、安全拒答混杂、未隔离量化位宽 | 仅老一代 Base 模型高 BPC 区间、无对齐/长上下文、忽略模型参数比特 | Format Annealing 含 LeetCode 题解潜在污染、RMSE 跨量纲对比瑕疵、仅限代码全精度 |
| **对我方判定与方向 A 影响** | **D.5 修订为 `P / U`，D.6 维持 `P`（补边界）** | 直接证伪“PTQ INT4 存冷事实”，指明 **QAT 原生 INT4 vs MXFP4 知识容量标度** 为方向 A 杀手级缺口 | 实证支持 MoE 总参外存；提供 **IKP 长尾探针** 作为检验 AllINT4 `S=1/S=2` 事实损毁的标准尺 | 提供无污染新鲜语料滑窗 BPC 范式；启发补全含 $P\cdot b$ 的真 MDL Pareto | 揭示低 BPC 强模型对压缩率非线性敏感，呼应我方 Term 3 翻转律；提供 Format Annealing 公平评测法 |
