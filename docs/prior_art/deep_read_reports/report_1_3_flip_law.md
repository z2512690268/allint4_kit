# Family 1（Claim 1.3 Term 3 边际密度翻转律）四篇近邻论文逐页全文精读与对照审计报告

> **审计日期**：2026-12-25  
> **审计口径**：零幻觉、零吹捧、实事求是。所有引用的定理编号、公式、表格数值、页码及方法论缺陷均直接取自 `read_file(..., DocumentOptions={"ContentLayers": ["page_text"]})` 逐页全文精读结果。  
> **我方对照基线**：[27_margin_density_flip_law_and_bstar_phase_transition.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/27_margin_density_flip_law_and_bstar_phase_transition.md)（全文 113/113 行）及 [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/CLAIMS_VS_PRIOR_ART.md)（Claim 1.3 原判定 `N`）。

---

## 0. 全文精读页数核验表

| # | 文件名 | 论文标题与版本 | 实际总页数 | 已读页范围 | 覆盖内容 |
|---|---|---|---:|---|---|
| 1 | [2608.06564.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2608.06564.pdf) | *Which Decisions Low-Bit Quantization Breaks, and How to Predict Them* (Wu, Dhiman, Koshiyama, arXiv:2608.06564v5, 5 Oct 2026) | 37 | 1–37 (100%) | 正文 pp.1–10、参考文献 pp.10–12、全部附录 A.1–A.22 pp.12–37 |
| 2 | [2607.01478.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2607.01478.pdf) | *Boundary-Aware Quantization: Finite-Scale Decision Geometry of Neural Classifiers* (O. M. Kiselev, arXiv:2607.01478v1, 1 Jul 2026) | 7 | 1–7 (100%) | 完整正文、全部图表 Table 1–6 及参考文献 |
| 3 | [2607.08734.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2607.08734.pdf) | *The Illusion of Equivalency: Statistical Characterization of Quantization Effects in LLMs* (Rababah et al., arXiv:2607.08734v2, 21 Aug 2026) | 10 | 1–10 (100%) | 完整正文、Theorem 1–3、Fig. 1–5、Table I–VII 及参考文献 |
| 4 | [2407.09141.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2407.09141.pdf) | *Accuracy is Not All You Need* (Dutta, Krishnan, Kwatra, Ramjee, MSR India, arXiv:2407.09141v1, 12 Jul 2024; NeurIPS 2024) | 26 | 1–26 (100%) | 正文 pp.1–10、参考文献 pp.10–13、附录 A.1–A.4（Table 5–20、Fig. 5–9）pp.14–26 |
| — | **合计** | **4 篇近邻论文** | **80** | **80/80 页 (100%)** | **全部正文 + 全部附录无遗漏精读** |

> **文献图谱注记**：`2608.06564` 在 Appendix A.11（pp. 21–22）中明确引用了其余全部三篇论文（`2407.09141`、`2607.01478`、`2607.08734`），印证这 4 篇确实构成了 Claim 1.3 赛道最核心、最直接的近邻文献簇。

---

## 0.1 我方 Claim 1.3（Term 3 边际密度翻转律）核心锚点速览

对照 [27_margin_density_flip_law_and_bstar_phase_transition.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/27_margin_density_flip_law_and_bstar_phase_transition.md)（pp./L1–113），我方 Term 3 的完整技术断言如下：
- **成立前提（6 项显式假设）**：(1) 局部小且各向同性/可交换、与全 1 平移正交的 logit 扰动 $\delta z$；(2) 扰动方差在边界处与原边际 $\Delta = z_{(1)}^0 - z_{(2)}^0 \ge 0$ 局部独立；(3) 边界密度 $p_\Delta^{(M)}(0^+) > 0$ 光滑正定；(4) 二路平局主导（忽略第 3、4 选项越顶）；(5) 标准化边际扰动 $U \sim \mathcal{N}(0,1)$ 决定精确高斯常数 $\sqrt{2/\pi}$（一般对称单位方差 $U$ 为 $2\mathbb{E}[U_+]$）；(6) 边界标签平衡 $P(y=y_{(1)}\mid \Delta\to 0^+) = P(y=y_{(2)}\mid \Delta\to 0^+)$ 决定一阶抵消 $|\Delta\mathrm{Acc}| = O(\overline{\mathrm{KL}}_{\mathrm{ABCD}})$。
- **核心公式（定理 2，局部渐近定理）**：
  $$F_{\text{corr}}(M,b) = \kappa_{\text{corr}}(M)\,\overline{\mathrm{KL}}_{\mathrm{ABCD}}(M,b)^{1/2} + o\!\left(\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}\right),\qquad \kappa_{\text{corr}}^{\text{Gauss}}(M) = \rho_{\text{tie}}(M)\,\sqrt{\frac{2}{\pi\,\overline{G}(M)}}\,p_\Delta^{(M)}(0^+).$$
  锐利极限下 $\overline{G}(M) \approx p_\Delta^{(M)}(0^+)$；精确恒等式 $|\Delta\mathrm{Acc}| = |p_{01}-p_{10}| \le p_{10}+p_{01} = F_{\text{corr}}$ 推出唯一无条件临界位宽序 $b^*_{\text{acc}}(M,\epsilon) \le b^*_{\text{flip}}(M,\epsilon)$，并以精确反例撤回无条件 $b^*_{\text{McNemar}}(\alpha) \le b^*_{\text{flip}}(\epsilon)$。
- **实测规模与核心指标**：6 模型（`Qwen3.5-0.8B`、`Qwen3-4B-Instruct-2507`、`Qwen3.5-4B`、`Qwen2.5-7B-Instruct`、`Qwen3-8B`、`Llama-3.1-8B-Instruct`）× 全集 14,042 题 MMLU × (7 档连续混合切片 $\rho\in\{0,0.10,0.20,0.35,0.50,0.70,1.00\}$ + BF16 基线) = **674,016 次评测**（外加 Domain 14 固定 T1/T2 与 GSM8K 全集 1,319 题 × 2 模型 × 4 臂 = **10,552 次评测**）。经验幂律 $R^2_{\log}=0.9971\text{–}0.9997$（均值 `0.9983`），指数 `0.5105 ± 0.0251`；零自由参数解析预测在 4 锐利模型达 $R^2=0.9373\text{–}0.9949$，另 2 平缓模型为 `Llama-3.1-8B-Instruct: 0.8236`、`Qwen3.5-0.8B: 0.7323`；跨模型敏感度排序 Spearman $\rho=0.943$（中段网格达 `1.000`）。

---

## 一、论文 1 精读：`2608.06564v5`（Wu, Dhiman, Koshiyama, Oct 2026, 37 页）

> **标题**：*Which Decisions Low-Bit Quantization Breaks, and How to Predict Them*  
> **机构**：Holistic AI & UCL Centre for Artificial Intelligence

### (1) 问题定义与成立前提
- **研究对象**：后训练量化（PTQ）如何在**单个二元首 token 决策**层面破坏 LLM 的偏好选择，尤其关注工具调用中的“是否调用（whether-to-call）”与“调用哪个工具（which-tool）”的分化、安全拒答（refusal）、通用知识（MMLU/BoolQ）、过程性任务（算术/代码）与社会偏见（BBQ）（§1–§2，pp. 1–3）。
- **核心观测量**：对给定 prompt $x$ 与一对预先指定的候选首 token $(t_1, t_2)$，定义全精度与量化后边际（logit 差）：
  $$m(x) = \ell_{\text{FP}}(t_1\mid x) - \ell_{\text{FP}}(t_2\mid x),\qquad m'(x) = \ell_{Q}(t_1\mid x) - \ell_{Q}(t_2\mid x)\quad \text{(Eq. 1, p. 3)}.$$
  符号反转（$\mathrm{sign}(m')\neq \mathrm{sign}(m)$）定义为一次 flip（排除 $m=0$ 的条目，如两选项共享首 token 的条目）。
- **关键成立前提与自承失效边界**：
  1. **锚定前提（Anchoring）**：首 token 对 $(t_1,t_2)$ 的比较只有在模型全词表 argmax 落入 $\{t_1,t_2\}$ 时才代表自由生成行为。A.1/A.7/A.17/Table 12（pp. 12–13, 19, 27, 37）明确测出：4-bit 权重下全词表锚定率 78%（相对全精度保留 94–97%），3-bit 跌至 49%（whether-to-call 仅 30%，Qwen3-4B 仅 1.9%），2-bit 跌至 **0%**（输出熵达 8.0 nats vs 全精度 0.01 nats，A.5 p. 14），作者明确承认 **2-bit 下该测量已无行为学意义（erasure）**。
  2. **可估计性前提**：斜率 $c$ 的回归标准误需 $\mathrm{se}(c)\le 0.10$（A.4, p. 14），主矩阵中 **25%**（296/1,183；全审计 557/2,007 = 27.8%）因原边际方差过小无法估计 $c$（如 author which-tool 76% 不可估），且不可估条件的中位翻转率反而更高（0.32 vs 0.12，Fig. 4 p. 14）。
  3. **误差同方差高斯残差前提**：预测公式 Eq. (3) 假定 $m' \mid m \sim \mathcal{N}(cm+b, \sigma^2)$，且残差 $\sigma$ 与 $m$ 无关（A.5 p. 16 测出 code-token 条件有 38% 拒绝同方差，导致恒定方差预测中位误差 6.3 pp vs 异方差 4.2 pp）。
  4. **范围限制**：仅限 PTQ、单首 token（不覆盖多步 rollout 累积），解码器线性层量化而嵌入层与输出头保持全精度（实际量化参数占比 81.9%–97.5%，A.7 p. 19；Gemma-4-E4B 保留 35.5% 全精度，§7 p. 9）。

### (2) 数学框架、精确公式与定理证明深度
- **核心经验模型（Eq. 2, p. 4，作者称之为 "the law"）**：
  $$m' = c \cdot m + b + \varepsilon,\qquad \varepsilon \sim \mathcal{N}(0, \sigma^2).$$
  - $c$（surviving fraction）：边际存活斜率（无损为 1，完全退化为 0；1/6 可估条件甚至 $c<0$）。主矩阵中位数：4-bit 为 `0.86`，3-bit 为 `0.29`，2-bit 为 `0.00`（p. 4）。
  - $b$（offset）：该类决策的统一截距偏移；在 whether-to-call 中通过全词表打分证实为**对保留调用 token 的定向惩罚**（A.15, pp. 25–26）。
  - $\sigma$（residual spread）：残差标准差。三者均**逐条件（模型×量化器×位宽×决策类）独立拟合**。
- **翻转概率预测公式（Eq. 3, p. 8）**：
  $$P(\text{flip}\mid m) = \Phi\!\left(\frac{-(c m + b)\,\mathrm{sign}(m)}{\sigma}\right),$$
  其中 $\Phi$ 为标准正态 CDF。
- **四竞品模型 BIC 检验（§3 p. 4–5 & A.5 pp. 14–16）**：
  - `A0`（纯加性常数噪声）：$m' = m + \varepsilon$；
  - `A1`（加性噪声+偏置）：$m' = m + b + \varepsilon$；
  - `A2`（随边际线性增长的加性噪声）：$m' = m + \varepsilon,\;\mathrm{sd}(\varepsilon)=s_0+s_1|m|$；
  - `M`（乘性收缩+偏置）：Eq. (2)。
  - 另加柔性竞品复核（带异方差的仿射模型、幂曲线均值、同时带偏置与边际缩放噪声的 `A1+A2` 联合加性模型，A.5 p. 15）。
- **唯一严格的代数排除命题（§4.3 p. 7 & A.14 p. 25）**：任何全局仿射后处理 $\ell \to \alpha\ell + \beta$（$\alpha>0$）对任意 token 对 $(t_1,t_2)$ 的边际仅做正比例缩放 $m' \to \alpha m'$，**符号零变化**，从而代数上排除温度缩放与全局偏置修复（不排除 per-token/低秩/隐状态修复）。
- **旋转收益的启发式估计（A.13, p. 24）**：对 per-token min-max 量化，正交旋转将动态范围压缩 $R$ 倍等效于 $\log_2 R$ bit（取 MLP `down_proj` 输入的第 90 百分位张量，6 条件 MAE = 0.50 bits，前 2 模型 0.18 bits，Qwen3.5-4B 线性注意力结构上偏低约 1 bit）。
- **理论证明深度评定**：**几乎纯实证回归 + 统计模型选择，无第一性原理定理证明**。作者在 §7（p. 9）与 A.8（p. 19）诚实承认：“We describe the damage (a call-token penalty) but do not explain it”；Eq. (2) 并非从量化误差或信息几何推导，而是散点图观察 + MLE/BIC 选型；也**完全未建立 $(c,b,\sigma)$ 与 KL 散度、位宽 $b_{\text{bit}}$ 或模型静态几何之间的解析关系**。

### (3) 量化格式 / 位宽 / 评测指标
- **权重轴（4 种量化器）**：
  1. In-place **RTN**（group size 64）：4/3/2 bit（全 16 模型），8/6/5 bit（5 模型扫描）；
  2. In-place **Activation-aware scaling**（自研概念验证实现，非官方 AWQ，每测试集抽 48 题校准并剔除出评测，4/3/2 bit，全 16 模型）；
  3. **GPTQ**（AutoRound 导出，以 61 条工具对话中达 1,024 token 的 13–18 条校准，Table 5 p. 23；另对 4 模型用 256 篇 `pile-10k` 做校准文本敏感度对照，A.6 p. 18；4/3/2 bit，全 16 模型）；
  4. **GGUF**（llama.cpp 搭配 60/40 混合 1,143 文档 imatrix，名义 `q8_0, q4_k_m, iq3_xxs, iq2_m`，全 16 模型，以同模型 f16 为参考；另 3 种量化器以 bf16 为参考，A.6 p. 18 披露 bf16 与 f16 在 Qwen2.5 上有 3.4% 符号差异）。
- **激活与 KV 缓存轴**：
  - 线性层输入激活：A16→A3（per-token min-max Plain vs 分块 Hadamard Rotation），5 模型网格 / 4 模型阶梯 / 3 模型旋转（§4.2, Fig. 5–6, A.13）。
  - KV Cache：8/4/3 bit，对比 per-token symmetric vs asymmetric min-max（证明二者同位宽下 $c$ 可相差高达 **0.536**，A.14 p. 25）。
- **评测指标**：边际存活斜率 $c$、截距 $b$、残差 $\sigma$、二选一符号翻转率（flip rate，不区分错→错，且 whether-to-call / refusal 按 should / should-not 分边统计）、全词表锚定率（anchoring）、BFCL v4 生成调用完成率/工具选择率、预测 MAE / 90th-95th 百分位误差 / Brier score / ECE。

### (4) 预测 / 分析算法与样本 / 校准开销
- **部署者预测协议（§5 p. 8 & A.20 p. 35）**：
  - **强依赖配对量化前向**：对目标“模型 × 量化配置 × 位宽 × 决策类”，抽取该类决策的 **50% 题目**（每半至少 12 题可读，Table 9 p. 31），**同时运行全精度与量化模型**得到配对 $(m_i, m'_i)$；
  - 用 OLS/MLE 拟合 3 个自由参数 $(c, b, \sigma)$；
  - 对剩余 50% 留出题目（给定其全精度 $m_j$）代入 Eq. (3) 求平均即得预测翻转率。
- **跨模型/跨条件不可迁移（关键开销瓶颈）**：
  - 直接借用其他模型的 $(c,b,\sigma)$ 在 3-bit 上中位绝对误差高达 **26.8 pp**（4-bit 为 2.6 pp，Fig. 9 p. 36；两测试模型跨测试集均值误差 3-bit 为 9.5–33 pp，A.20 p. 35）；
  - 1,580 个可估条件的留一条件（leave-one-out）同位宽中位常数迁移在 3-bit 误差 **9.8 pp**（vs 自拟合 1.3 pp，A.20 p. 35）。
  - 因此**完全无法从全精度单侧预测**，每个上线量化产物都必须重跑一遍全精度+量化配对校准。
- **标签无关修复全部失效审计（§4.3 & A.10 p. 21 & A.14 p. 25）**：在同字节预算下，3 种重要权重定义（权重范数、激活范数、边际敏感度）、尾部层保 FP、边际梯度舍入、抖动（dithering）、仅保注意力层（仅 3/7 模型胜出）、单 token 标量偏置补偿（救回 100% 调用却毁掉 100% 拒调，A.15 p. 26）均**未普遍胜出**；无真值标签下无任何策略能接近“多加 1 bit”（重度受损条件中位降翻转 **33.0 pp**）。

### (5) 实验规模与精确数值
- **模型规模**：权重轴 **16 个主力模型**覆盖 **8 个模型族**（`Qwen3 0.6B/1.7B/4B-Instruct-2507/32B`、`Qwen3.5 2B/4B/9B`、`Qwen2.5-Instruct 1.5B/7B/14B`、`Granite-3.3-8B`、`Gemma-3-4B`、`Gemma-4-E4B`、`Llama-3.1-8B`、`Hermes-3-Llama-3.2-3B`、`Phi-4-mini`，0.6B–32B），外加 4 个 Base 对照模型、激活轴专用 `Qwen3-8B` 与多模态/监督用 `Qwen3-VL 2B/4B/8B`（A.6 p. 18, A.8 p. 19）。
- **数据集与样本量（注意单项集规模较小）**：
  - 4 套主测试集共 **1,092 题**（A.6 p. 17）：Tool 280 题（160 BFCL whether-to-call + 自编 which-tool/arg-fill/tool-result 各 40 题，其中重复 prompt 导致独立全精度边际仅 124 / **8** / 28 / 15 个！）；Safety 400 题（200 XSTest × 2 测具）；General 220 题（**MMLU 仅 60 题**、BoolQ 60 题、算术 60 题、代码 40 题）；BBQ 192 题。
  - 公共扩展集：400 题 BFCL v4 `live_multiple`（80 校准 / 320 留出，5 模型，A.19 p. 33–34）；200 题 BFCL v3 + 200 题 MetaTool which-tool；300 题 BFCL arg-fill；300 题算术（Table 1/6）；240 题 agent-oversight；VLM 378 题 grounding + 400 题 act-or-not（A.16 p. 26）。
- **精确关键数值**：
  1. **BIC 模型比较**：在全部 **642/642** 个受损分决策条件（$c<0.70$）中乘性模型 `M` 全胜（核心类 $\Delta\mathrm{BIC} \in [+28.8, +1031.2]$，A.5 p. 16）；在全部 **367/367** 核心受损条件中跨所有锚定分层全胜（Table 12 p. 37，含 **Weight $\ge 4$-bit 的 35/35**）；不过滤 $c$ 的全量 2,598 次拟合中 `M` 胜 **77.5%**（6b: 49.3%, 5b: 57.3%, 3b: 87.1%, 2b: 95.0%，p. 16）。
  2. **MMLU 与各决策类 4/3/2-bit 表现（Table 1 p. 5 & Table 6 p. 28，中位 $c$ / 中位翻转%）**：
     - **MMLU**（60 题，16 模型）：RTN `4b: 0.83/12%`, `3b: 0.19/36%`, `2b: -0.01/54%`；Act-aware `4b: 0.91/12%`, `3b: 0.37/32%`, `2b: -0.02/49%`；GPTQ `4b: 0.83/16%`, `3b: 0.54/27%`, `2b: 0.00/51%`；GGUF `q8_0: 0.99/0%`, `q4_k_m: 0.96/8%`, `iq3_xxs: 0.73/18%`, `iq2_m: 0.57/19%`。
     - **Whether-to-call (3-bit)**：RTN `0.21/47%`, Act-aware `0.30/40%`, GPTQ `0.55/21%`, GGUF `iq3_xxs 0.71/10%`。
     - **Which-tool BFCL / MetaTool (3-bit RTN)**：`0.25/11%` 与 `0.24/16%`（明显低于 whether-to-call 的 47%）。
  3. **Table 10 池化 4-bit RTN 收缩实证（p. 32）**：即便在 4-bit RTN，`Qwen3-4B (tool/general)` 已有 $c=0.90/0.90$（$\Delta\mathrm{BIC}=+51/+11$），`Qwen3-0.6B` $c=0.83$（$+21$），`Llama-3.1-8B` $c=0.78$（$+200$）。
  4. **外部 400 题 BFCL 生成检验（Table 11, p. 34）**：3-bit RTN 下调用丢失率减工具选错率差值：Gemma-3-4B `+55.3 pp`、Qwen2.5-7B `+44.3 pp`（格式崩坏而非停调）、Qwen3-4B `+19.7 pp`、Qwen3-1.7B `-3.5 pp`、Hermes-3-3B `-15.0 pp`；五模型等权均值 `+20.2 pp`（95% 下界 `+17.1`）。但 2 个校准 GPTQ 模型未通过该阈值（`+15.7` 与 `-1.0 pp`）。
  5. **留出集预测精度（§5 p. 8, Fig. 3, A.20 p. 35）**：1,082 个条件 50/50 划分中位误差 **1.0 pp**（90th: 7.8 pp, 95th: 10.4 pp）优于复用拟合半区翻转率的 **1.3 pp**（47% 更准、33% 更差、20% 打平）；在 316 个非平凡中段条件（$r\in[0.2,0.8]$）中位误差 **4.3 pp vs 6.0 pp**（Brier 0.186 vs 0.239）；按请求分组划分（802 条件）中段为 **2.5 vs 4.6 pp**；按模型聚类（20 模型）中位误差 **1.4 pp**（A.21 p. 36）。单题校准 ECE = **0.005**（193,779 条预测，A.20 p. 35）。
  6. **重大诚实负结果（§5 p. 8 & A.19 pp. 34–35）**：Eq. (3) 仅预测**首 token 边际变号**；在 BFCL 自由生成丢调用预测上，**仅 Qwen3-4B 4-bit 通过**（Brier 降 37%），**其余所有模型及全部 3-bit 构建均预测失败**。
  7. **词表级调用 token 惩罚（A.15, p. 26）**：3-bit RTN 下 call token 处于全词表 logit 漂移的第 `0.0th / 0.3rd / 0.5th` 百分位（Qwen3-4B / Granite-3.3-8B / Qwen3-1.7B），比范数匹配的普通 token 额外低 `13.5 / 2.6 / 8.4` logits（为范数效应的 1.8–7.6 倍）。

### (6) 强项与盲区
- **强项**：
  1. **覆盖面极广且方法论极其诚实**：16 模型 × 8 族 × 4 权重器 + 激活/旋转/KV 轴 + 11 类决策；完整公开负结果（2-bit 锚定归零、BFCL 生成预测失败、VLM act-or-not 集无图即答 91.8% 失效、全部标签无关修复失效、跨模型迁移崩溃），并采用 422 条断言自动化校验。
  2. **揭示“乘性边际收缩 $c<1$ + 定向 token 偏置 $b\neq 0$”**：通过严格的 BIC 竞品检验，证明重度乃至部分 4-bit 量化并非简单的零均值加性噪声，而是包含显式的信号衰减与非对称漂移。
  3. **跨轴诊断（W / A / KV / Rotation）与细粒度决策分化**：首次系统揭示 whether-to-call 先于 which-tool 崩塌的机制特征与线性层输入激活 4-bit 主导权重轴的现象。
- **盲区**：
  1. **零第一性原理理论与零解析预测能力**：$(c,b,\sigma)$ 完全是黑箱拟合常数，无法从全精度模型静态结构或 KL 散度推导出，跨模型迁移误差高达 26.8 pp；无法解释为何 $c$ 随位宽下降或为何特定模型更脆弱。
  2. **单任务统计功效极弱（尤其 MMLU）**：MMLU 仅抽 **60 题**（占全集 0.43%），BoolQ 60 题，which-tool 自编集仅 8 条独立请求重复 5 次；无法做高精度幂律标度检验或配对 McNemar 统计检验。
  3. **混淆/缺失聚合准确率与翻转率的阶数分离**：未分析 $F_{\text{corr}}$ 与 $|\Delta\mathrm{Acc}|$ 在 $\overline{\mathrm{KL}}\to 0$ 下的收敛阶数差异（$O(\overline{\mathrm{KL}}^{1/2})$ vs $O(\overline{\mathrm{KL}})$），也未将 $c,b,\sigma$ 与信息论散度（KL / Fisher）打通。
  4. **首 token 局限**：3-bit 下锚定率跌破 50%，导致边际变号与真实生成脱钩（A.19 已自证）。

### (7) 与我方 Term 3 的逐维对比
- **哪里他们强于我们**：
  1. 模型多样性（16+ 模型、8 族、含 32B）与量化配置维度（RTN/Act-aware/GPTQ/GGUF + 激活/旋转/KV 轴）远宽于我方（6 模型、Radix-16 混合切片权重轴）；
  2. 决策类型覆盖面远广（11 类，涵盖工具调用、安全拒答、偏见等**非对称决策**），并揭示了“$c<1$ 乘性衰减 + token 定向偏置 $b$”这一我方 `A0` 模型未覆盖的强扰动机制；
  3. 明确验证了全词表锚定边界与多类标签无关修复（含标量偏置、重要权重保护）的字节等成本对照。
- **哪里我们强于他们**：
  1. **零自由参数第一性原理解析理论 vs 三参数半样本黑箱拟合**：我方仅从 **BF16 单侧几何**（$p_\Delta^{(M)}(0^+), \overline{G}(M), \rho_{\text{tie}}(M)$）导出零自由参数前置系数 $\kappa_{\text{corr}}^{\text{Gauss}}(M)$ 与精确标度律 $F_{\text{corr}} = \kappa_{\text{corr}}(M)\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}$，跨模型敏感度排序 Spearman $\rho=0.943$（中段 `1.000`）；而他们每次预测必须跑 50% 题目全精度+量化双前向拟合 3 参数，跨模型迁移即崩溃（26.8 pp 误差）；
  2. **全集统计样本量高出 2 个数量级**：我方 MMLU 为 **14,042 题全集 × 6 模型 × 8 臂 = 674,016 次严格配对评测**（外加 GSM8K 完整 1,319 题 10,552 次生成评测与 MedDiv/ExactTok），他们的 MMLU 仅 **60 题**；
  3. **准确率–翻转率阶数分离定理与临界位宽 $b^*$ 相变理论**：我方严格给出边界标签平衡条件下的二阶/半阶分离（$|\Delta\mathrm{Acc}|=O(\overline{\mathrm{KL}})$ vs $F_{\text{corr}}=\Theta(\overline{\mathrm{KL}}^{1/2})$）、精确无条件序 $b^*_{\text{acc}} \le b^*_{\text{flip}}$ 与 McNemar 序反例，以及 6 项假设对应的显式反例（含非高斯径向混合反例），理论严密性远高于他们。
- **真实重叠 vs 真实增量**：
  - **真实重叠**：二者均在 logit 边际空间研究量化引起的决策翻转，均发现小边际高翻转且与高层聚合精度脱节。
  - **真实增量（双边互补）**：我方贡献了**弱扰动局部各向同性区**（$c\approx 1, b\approx 0$）的**零自由参数 $\sqrt{\overline{\mathrm{KL}}}$ 解析定律与临界位宽相变理论**；他们贡献了**强扰动与非对称决策区**（$c<1, b\neq 0$）的**经验仿射收缩诊断与多轴（W/A/KV）破损地图**。

### (8) 对我方 `1.3` 的 `N` 判定及适用域边界的影响
- **不推翻 `N` 判定**：`2608.06564` 既未推导 $F\propto\sqrt{\overline{\mathrm{KL}}}$，也未提出任何由 BF16 几何决定的零参数前置系数 $\kappa_{\text{corr}}(M)$ 或边界平衡抵消定理，我方窄而具体的理论+全集实证新颖点 `N` **完全成立**。
- **但必须实质性收紧并精细化 `1.3` 的适用域边界**（修正 [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/CLAIMS_VS_PRIOR_ART.md) 中原先过于宽泛的“重度退化 $c<0.7$ 时失效”表述）：
  1. **4-bit 临界带即出现有限 $c<1$ 偏离**：`2608.06564` Table 6 & Table 10 证明，在普通 4-bit RTN/GPTQ 下，MMLU 中位 $c$ 已降至 `0.83`，`Llama-3.1-8B` 4-bit RTN 已达 $c=0.78$（$\Delta\mathrm{BIC}=+200$），35 个 $\ge 4$-bit 权重核心条件已落入 $c<0.70$（Table 12）。这极可能直接解释为何我方零自由参数 $\kappa_{\text{corr}}^{\text{Gauss}}$ 在 `Llama-3.1-8B-Instruct`（$R^2=0.8236$）与 `Qwen3.5-0.8B`（$R^2=0.7323$）上偏低——**我方定理的严格高精度区应界定为近无损至中等精度区（$c \gtrsim 0.90$，如我方 Radix-16 5–8 bit 混合切片或 GGUF `q4_k_m`–`q8_0`）**，而非笼统的“$\ge 4$-bit 全部成立”。
  2. **任务对称性约束**：我方各向同性零偏置假设（$b=0$）天然契合选项置换对称的多选题（如 MMLU A/B/C/D）；对**非对称决策**（如工具调用保留 token vs 普通文本首词），`2608.06564` A.15 证实存在显著定向偏移 $b\neq 0$，破坏边界平衡并使我方 $\kappa_{\text{corr}}$ 失效。
  3. **激活/KV 轴约束**：我方实证目前限于权重位平面混合精度；按 `2608.06564` §4.2–4.3，未旋转 A4 激活或激进 KV4 会直接导致 $c\to 0$ 与锚定崩溃，适用域声明需明确限定为高锚定区。

### (9) 对我方后续实验 / 论文的具体可执行启示
1. **立即在我方现有 674,016 次 MMLU 归档数据上补做 $(c,b,\sigma)$ 诊断（零新增 GPU 推理成本！）**：直接利用已保存的 BF16 与 7 档 $\rho$ logits，对 6 模型 × 7 档拟合 $m' = cm + b + \varepsilon$，检验 `Llama-3.1-8B-Instruct` 与 `Qwen3.5-0.8B` 在 $\rho=0.0$ 时是否已出现 $c<0.90$；进而推导**有限收缩修正项**（在 $b=0$ 时有效翻转前置系数按 $1/c$ 放大），将我方弱扰动理论与 `2608.06564` 的强扰动经验律**在第一性原理层面统一**。
2. **在论文 Related Work / Scope 明确做两区划界**：引用 `2608.06564`，对比展示“我方 0-parameter BF16-only 解析预测 vs 其 3-parameter 50%-paired-quantized 经验拟合”的样本开销与适用区互补关系（并在我方 MMLU 6 模型上直接与其 50/50 拟合基线做同口径误差对照）。
3. **补一组非对称任务对照（如 BFCL whether-to-call 或 XSTest）**：主动检验我方边界标签平衡与零偏置假设在非对称决策上的破缺，呼应我方研究宪章的“显式失效边界与反确信律”。

---

## 二、论文 2 精读：`2607.01478v1`（O. M. Kiselev, Jul 2026, 7 页）

> **标题**：*Boundary-Aware Quantization: Finite-Scale Decision Geometry of Neural Classifiers*  
> **机构**：Innopolis University

### (1) 问题定义与成立前提
- **研究对象**：神经分类器 $z(x;\theta)\in\mathbb{R}^K, f_\theta(x)=\arg\max_k z_k(x;\theta)$ 量化后，**输入空间**中的两类决策边界 $B_{ab}(\theta)=\{x: z_a(x;\theta)=z_b(x;\theta)\}$ 与多类交汇点（multiclass junctions）的有限尺度几何变形，核心问题是如何基于校准集上的边界几何指标决定“量化应当在哪个位宽停下（boundary-aware stopping）”（§1, pp. 1–2）。
- **核心成立前提**：
  1. **连续可微输入空间**：所有局部分析（法向距离 $\rho_{ab}$、一阶位移 $d^Q_{ab}$、法向余弦、二维仿射切片 $\Pi$ 网格掩码）都强依赖 $x\in\mathbb{R}^d$ 连续且 $g_{ab}(x;\theta)$ 对 $x$ 可微且 $\nabla_x g_{ab}\neq 0$（§2, p. 2）。**无法直接应用于离散 token 序列输入的 LLM**。
  2. **参考系统保留范式**：视全精度模型为已验收的参考基准，追求低位宽下决策边界几何的一致性而非单纯任务准确率。

### (2) 数学框架、精确公式与定理证明深度
- **Logit 差与确定性鲁棒充分条件（§2, p. 2）**：
  - 成对 logit 差 $g_{ab}(x;\theta)=z_a(x;\theta)-z_b(x;\theta)$；真值边际 $m_y(x;\theta)=z_y(x;\theta)-\max_{r\neq y} z_r(x;\theta)$。
  - 若 $\|z(x;\theta_Q)-z(x;\theta)\|_\infty \le \eta$ 且 $m_y(x;\theta)>2\eta$，则量化后标签不变（平凡三角不等式）。
- **DeepFool 式一阶局部边界几何（§2, p. 2）**：
  $$\rho_{ab}(x;\theta) = \frac{|g_{ab}(x;\theta)|}{\|\nabla_x g_{ab}(x;\theta)\|_2},\qquad d_{ab}^Q(x) \approx -\frac{g_{ab}(x;\theta_Q)-g_{ab}(x;\theta)}{\|\nabla_x g_{ab}(x;\theta)\|_2}.$$
  并计算法向量余弦 $\cos(n_\theta(x), n_{\theta_Q}(x))$（其中 $n_\theta=\nabla_x g/\|\nabla_x g\|_2$）。援引隐函数定理（无编号、无正式证明）：若 $\|\nabla g\|\ge\mu>0$ 且 $\|g_Q-g\|_{C^0}\le\varepsilon$，则零点集局部偏移 $O(\varepsilon/\mu)$。
- **有限尺度二维切片掩码 Jaccard 距离（§2, p. 2）**：在 PCA 或随机二维仿射切片 $\Pi$ 上划规则网格，顶点含多于 1 个预测标签的格元构成边界掩码 $S^\Pi(\theta)$，定义：
  $$J_\Delta(S, S^Q) = 1 - \frac{|S \cap S^Q|}{|S \cup S^Q|}.$$
- **多类交汇点热带几何局部模型（§2.1, pp. 2–3）**：以 max-affine 上包络 $M_\delta(u,v)=\max\{u,v,-u,-v+\delta\}$ 说明退化四价节点在扰动 $\delta>0$ 下分裂为两个三价节点 $p_\pm=(\pm\delta/2,\delta/2)$；定义 $k$ 类平局向量 $G_I(x;\theta)=(z_{i_2}-z_{i_1},\dots,z_{i_k}-z_{i_1})$、节点保留半径 $R_I^\tau(x_0;\theta_Q)$、锚定半径 $R_c^{\text{anc}}$、最小包围半径 $R_c^{\text{enc}}$ 与消失指示器 $E_c$。
- **边界感知停止规则与优化目标（§2.2–§2.3, pp. 3–4）**：
  - 在离散位宽序列 $b_1>\dots>b_m$ 上选满足 $\Delta\mathrm{Acc}\le\tau_{\text{acc}}$、$\mathrm{Flip}_{\text{cal}}\le\tau_{\text{flip}}$、$\mathrm{med}|d^Q|/\mathrm{med}\rho\le\tau_d$、$\mathrm{med}\cos\ge\tau_n$、$J_\Delta\le\tau_J$ 的最小位宽。
  - §2.3 写出带 $D_{\text{bdry}}$ 与节点半径惩罚的约束/软惩罚/极小极大目标，但实际实验仅用**低边际校准点上的 top-2 logit 差 L2/平滑代理项**做软舍入优化（p. 4）。
- **理论证明深度评定**：**无任何正式定理与证明**。属于经典一阶微积分（DeepFool + 隐函数定理）与基础热带几何模型的工程化组合；**无概率分布分析、无 KL 散度、无翻转率解析标度公式、无临界位宽理论不等式**。

### (3) 量化格式 / 位宽 / 评测指标
- **量化方法**：均匀仿射伪量化 $T_b = s(\mathrm{clip}(\mathrm{round}(T/s)+z_0, q_{\min}, q_{\max})-z_0)$（p. 4），覆盖 PTQ-W（仅权重，bias/BN 保 FP）、PTQ-WA（权+激）、QAT-WA（交叉熵+全精度 logit 蒸馏）以及 AdaRound 式优化舍入（Logit rounding vs Boundary rounding）。位宽：8, 6, 5, 4, 3, 2 bit。
- **评测指标**：准确率、全局参考标签翻转率（flip vs float）、**低边际边界带翻转率（boundary-band flip：全精度 top-2 logit 差最低 20% 样本上的翻转率）**、top-2 顺序翻转率（pair-order flip）、局部半径/位移分位数（$q_{10}, \text{med}, q_{90}$）、法向余弦、二维切片边界 Jaccard $J_\Delta$ 与网格翻转率、多类三价交汇格元计数。

### (4) 预测 / 分析算法与样本 / 校准开销
- **离线校准审计协议（§3, p. 4）**：需对每个候选量化位宽在校准集上运行全精度与量化前向（算点边际、翻转与边界带翻转），外加**输入梯度反向传播**（算 $\nabla_x g$ 得局部法向与位移），再在 $S$ 张二维切片上跑 $S g^2$ 次网格前向（CIFAR-10 设定 $S=3, g=16$、每分割 2,000 监控样本、4,096 校准图用于优化舍入）。
- **预测机制**：仅利用校准集实测几何指标（$J_\Delta$、$\mathrm{med}|d^Q|/\mathrm{med}\rho$、$\mathrm{med}\cos$）与留出集指标的经验线性相关来触发停止阈值，**无闭式翻转率预测公式**，且需人工设定 5 个耦合阈值 $(\tau_{\text{acc}},\tau_{\text{flip}},\tau_d,\tau_n,\tau_J)$。

### (5) 实验规模与精确数值
- **极小视觉分类器规模（零 LLM）**：
  - `sklearn digits`：单隐层 tanh MLP，5 种子，8/6/5/4/3/2 bit；
  - `MNIST` & `Fashion-MNIST`：分层子样本 MLP；
  - `CIFAR-10 子集`：10,000 分层图像，小型 CNN，3 种子，8/6/4/3 bit（PTQ-W/PTQ-WA/QAT-WA + 舍入消融）；
  - `完整 CIFAR-10`：精简残差 CNN，3 种子，全精度均值仅 `0.7000`（局部微分指标抽 3,000 样本，p. 5）。
- **精确核心数值（Tables 1–6, p. 6）**：
  1. **Digits 受控实验（Fig. 1 & Table 1）**：8-bit 保持全测试标签不变（acc `0.9756`, flip `0.0000`），但 PCA 切片边界 Jaccard 已达 `0.428`；4-bit 准确率仍 `0.9733`（flip `0.0022`），而 $J_\Delta$ 升至 `0.970`、中位位移 `0.0290`。相邻位宽参数插值（Table 2）检出 `0` 个两类鞍点、`12 / 34 / 17` 个三类交汇格元。
  2. **校准→留出停止规则效果（Table 3 & Table 4）**：
     - Digits：精度停止选 4-bit（flip `0.0094`, $J_\Delta=0.825$），边界停止选 8-bit（flip `0.0022`, $J_\Delta=0.524$）；
     - MNIST：3-bit (`0.0347`) → 4-bit (`0.0120`)；Fashion-MNIST：3-bit (`0.0677`) → 5-bit (`0.0170`)；
     - CIFAR-10 子集 PTQ-W：6-bit（flip `0.0367`, $J_\Delta=0.184$）→ 8-bit（flip `0.0083`, $J_\Delta=0.048$）；
     - **QAT-WA 重要观察（Table 4）**：精度停止选 4-bit，虽保精度但留出翻转高达 **`0.1668`**、$J_\Delta=0.480$，说明 QAT 会重塑参考决策几何。
  3. **校准→留出相关性（§3.3–3.4, p. 5）**：归一化位移 vs 留出翻转 $r = 0.94 / 0.98 / 0.96$（Digits/MNIST/FMNIST）；法向余弦 $r = -0.97 / -0.96 / -0.98$；校准 vs 留出 $J_\Delta$ 为 $r = 0.85 / 0.97 / 0.93$，CIFAR-10 三舍入变体达 $r = 0.947 / 0.936 / 0.994$。
  4. **完整 CIFAR-10 低边际边界带聚焦效应（Table 6, p. 6）**：6-bit PTQ-W 仅掉点 `0.0029`（`0.7000 → 0.6971`），全局翻转 `5.30%`，但**最低 20% 边际带翻转高达 `24.53%`**（pair-order `22.97%`, $J_\Delta=0.446$）；4-bit PTQ-W 全局翻转 `25.54%`，边界带高达 `54.22%`。
  5. **固定位宽边界舍入消融（Table 5, p. 6）**：4-bit 下 Boundary rounding 仅微降 $J_\Delta$（`0.457 → 0.435`）与边界带 pair-flip（`0.3600 → 0.3558`），但准确率略降（`0.5487 → 0.5467`）且总翻转略升（`0.1148 → 0.1180`）；3-bit 压力测试下边界代理项反而使 $J_\Delta$ 恶化（`0.564 → 0.648`），暴露代理目标极限。

### (6) 强项与盲区
- **强项**：
  1. 在输入空间刻画了**边界旋转（法向余弦）与多类三价交汇点重构**，超越纯标量 logit 观察；
  2. 明确量化了 **QAT-WA 虽保准确率却剧烈漂移参考决策边界**的现象（4-bit 翻转 16.68%）；
  3. 提出“低边际 20% 边界带翻转”作为分层回归风险指标（比全局翻转放大 ~4.6 倍）。
- **盲区**：
  1. **实验尺度极小且完全脱离 LLM**：仅在玩具级 MLP 与 70% 精度小 CNN 上验证，未触及 Transformer、大词表或生成式任务；
  2. **连续输入梯度与 2D 网格切片根本不可扩展到 LLM**：文本输入离散且高维（$d\sim 10^4\text{–}10^6$），PCA 2D 切片在 LLM 序列空间缺乏自然定义；
  3. **无闭式解析翻转律**：所有诊断仍需运行目标量化模型做实测审计，无 $\overline{\mathrm{KL}}$ 标度或零参数预测理论。

### (7) 与我方 Term 3 的逐维对比
- **哪里他们强于我们**：考察了多类交汇点（$k\ge 3$ 类别平局分裂，直接对应我方“二路平局主导”假设的潜在违例情形），以及 QAT-WA 的参考边界漂移效应。
- **哪里我们强于他们**：我方在十亿级 LLM 与 674,016 次 MMLU / 10,552 次 GSM8K 上工作；给出**零自由参数、无需输入梯度、纯 logit 空间**的闭式渐近定律 $F_{\text{corr}} = \kappa_{\text{corr}}(M)\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}$ 与严格临界位宽不等式 $b^*_{\text{acc}}\le b^*_{\text{flip}}$；数学证明深度与实证规模均高出数个量级。
- **真实重叠 vs 真实增量**：
  - **真实重叠**：仅在概念层面共享“高准确率掩盖近边界翻转”及“基于翻转/边界阈值选最小位宽（stopping vs $b^*$）”的宏观直觉。
  - **真实增量**：我方的概率密度积分解析公式、Fisher-Rao $\sqrt{\overline{\mathrm{KL}}}$ 标度律、零参数 BF16 预测器及 LLM 离散空间适用性，与 `2607.01478` 几乎完全不重叠。

### (8) 对我方 `1.3` 的 `N` 判定及适用域边界的影响
- **零威胁，完全维持 `N` 判定**。
- **边界补充**：其 §2.1 多类交汇点分析提醒我们，在多选题或大词表生成中，当 Top-1/Top-2/Top-3 同时接近平局（多路交汇）时，我方假设 4（二路平局主导）的误差项不可忽略。

### (9) 对我方后续实验 / 论文的具体可执行启示
1. 在我方 MMLU 6 模型归档 logits 上，补充报告 **Top-2 与 Top-3 间距 $\Delta_{23}=z_{(2)}^0-z_{(3)}^0$ 接近 0 的三路平局样本占比**，直接从数据定量证成我方“二路平局主导”假设的成立度。
2. 借鉴其“低边际 20% 边界带翻转”指标，可在我方论文附录展示按 $\Delta$ 分桶的翻转率曲线与理论 $\Phi(-\Delta/\sigma_\Delta)$ 的逐桶吻合度，作为比全局 $F_{\text{corr}}$ 更尖锐的微尺度检验。

---

## 三、论文 3 精读：`2607.08734v2`（Rababah et al., Aug 2026, 10 页）

> **标题**：*The Illusion of Equivalency: Statistical Characterization of Quantization Effects in LLMs*  
> **机构**：University of Manitoba / Red River College / University of Bonn / Virginia Tech / UCF

### (1) 问题定义与成立前提
- **研究对象**：以“量化算子 $T_c(\theta)=D_c(Q_c(\theta))$”视角，联合度量 LLM 后训练量化在**权重空间**（自注意力投影矩阵 $W_i^Q, W_i^K, W_i^V, W_i^O$ 的矩与分布散度）和**输出决策空间**（正确性一致率 Correctness Agreement 与 Cohen's $\kappa$）的变化，揭示“准确率与困惑度等价只是幻觉”（§I, §III, pp. 1–3）。
- **核心成立前提**：
  1. 确定性多选对数似然评测（无采样，重复运行 $\sigma=0.000$，p. 7）；
  2. 以全精度基模型 $M_0$ 与量化模型 $M_q$ 的二元对错指示器 $(C_0, C_q)\in\{0,1\}^2$ 构建 $2\times 2$ 联合列联表（Table II, p. 4）；
  3. 仅分析自注意力 $Q,K,V,O$ 四个矩阵的权重分布，忽略全部 MLP/FFN 权重与激活/logit 空间。

### (2) 数学框架、精确公式与定理证明深度
- **权重空间指标（§III.C, Eq. 5–9, p. 3）**：对每层 $i\in[N]$ 与投影 $L\in\{Q,K,V,O\}$ 计算 4 个统计矩（均值、标准差、偏度、峰度）及 4 个扁平向量/经验直方图距离（KS 统计量、欧氏距离、余弦相似度、**权重直方图 KL 散度**），再对 $L$ 与 $i$ 求简单平均。
- **决策空间指标（Def. 1, Eq. 12, p. 3）**：
  $$\mathrm{CA}(M_0, M_q) \triangleq \mathbb{P}_{x\sim\mathcal{D}}(C_0(x)=1 \land C_q(x)=1) = p_{11}.$$
- **全部三条“定理”（§IV.B–C, pp. 4–5）**：
  - **Theorem 1（Accuracy Invariance Blindness）**：若 $\mathrm{Acc}_0 = \mathrm{Acc}_q = \alpha$，则 $\mathrm{CA}(M_0,M_q)\in[\max(0,2\alpha-1),\alpha]$（Eq. 18）。证明仅 3 行初等非负性不等式（$p_{10}=\alpha-p_{11}\ge 0,\; p_{00}=1-2\alpha+p_{11}\ge 0$）。
  - **Theorem 2（Upper and Lower Bounds of CA）**：$\max(0, \mathrm{Acc}_0+\mathrm{Acc}_q-1) \le \mathrm{CA}(M_0,M_q) \le \min(\mathrm{Acc}_0,\mathrm{Acc}_q)$（Eq. 19）。即经典概率论 Fréchet 界，证明 2 行。
  - **Theorem 3（Cohen's Kappa）**：给出标准教科书定义 $\kappa=(P_o-P_e)/(1-P_e)$，其中 $P_o=p_{11}+p_{00},\; P_e=\mathrm{Acc}_0\mathrm{Acc}_q+(1-\mathrm{Acc}_0)(1-\mathrm{Acc}_q)$（Eq. 22–23）。严格而言并非定理，只是定义复述。
- **理论证明深度评定**：**极浅（初等概率论习题级别）**。**完全没有**从权重扰动到输出分布 KL 或翻转率的任何桥接公式，也没有任何关于 logit 边际、翻转载体或位宽标度的数学分析。

### (3) 量化格式 / 位宽 / 评测指标
- **量化方法与位宽**：基于 `llama.cpp` 的 8 档 GGUF 方案——传统块线性量化 Legacy（`Q8_0, Q5_0, Q4_0`，块大小 $k=256$，p. 2）与 K-quantization（`Q6_K, Q5_K, Q4_K, Q3_K, Q2_K`），覆盖 8-bit 到 2-bit。
- **评测指标**：WikiText-2 & C4 困惑度；ARC、HellaSwag、WinoGrande 零样本准确率、CA（$p_{11}$）、Cohen's $\kappa$；注意力权重矩与 4 种权重散度。

### (4) 预测 / 分析算法与样本 / 校准开销
- **纯事后描述性审计**：无任何预测算法，无校准集预测机制，必须将每个量化模型在全量测试集上跑完并与基模型逐题比对，并反量化全部注意力权重做离线统计。

### (5) 实验规模与精确数值（含精读捕获的 3 处严重方法学/数学硬伤！）
- **模型与任务规模**：4 个模型（3 族：`Llama-3.2-3B`、`Vicuna-7B-v1.5`、`Mistral-7B-v0.1`、`Llama-3.1-8B`），8 档量化，2 个 PPL 语料（WikiText-2, C4）+ 3 个零样本多选基准（ARC, HellaSwag, WinoGrande），在 NVIDIA H100 80GB 上运行。论文未报告总题数。
- **精读直接捕获的 3 处严重硬伤（必须如实记录！）**：
  1. **严重数学定义混淆（p. 7 右栏末尾）**：原文宣称 *"an agreement score of 0.682, the highest observed across all evaluated models and benchmarks, implies a decision flip rate of 31.8% relative to the base model."* 这是**基本数学错误**：$\mathrm{CA}=p_{11} \le \min(\mathrm{Acc}_0,\mathrm{Acc}_q)$，即使量化模型与原模型**100% 逐题一致（0% 翻转）**，$\mathrm{CA}$ 也只等于 $\mathrm{Acc}_0$（而非 1.0）；$1-\mathrm{CA} = p_{10}+p_{01}+p_{00}$ 把双方都答错的 $p_{00}$ 误算进了翻转率！正确翻转率应为 $p_{10}+p_{01} = \mathrm{Acc}_0+\mathrm{Acc}_q - 2\cdot\mathrm{CA}$（以 Mistral-7B ARC Q6_K 为例：$\mathrm{Acc}_0=0.808, \mathrm{Acc}_q=0.710, \mathrm{CA}=0.682 \implies F_{\text{corr}}=0.808+0.710-2\times 0.682=0.154$，远非 31.8%！）。
  2. **极其可疑的 Base vs Q8_0 评测框架断层（Tables III–VII, pp. 7–8）**：
     - WikiText-2 PPL（Table III）：全部 4 个模型从 `Base` 到近无损 `Q8_0` 竟暴涨约 **+25%**（Llama-3B: `8.16 → 10.23`、Vicuna: `7.31 → 9.24`、Mistral: `5.54 → 6.98`、Llama-8B: `6.45 → 8.12`），而从 `Q8_0` 到 `Q4_K` 仅微升 0.1–0.3！
     - ARC 准确率（Table V）：Llama-8B 从 `Base 0.811` 在 `Q8_0` 暴跌至 **`0.642`**（-16.9 pp！），Llama-3B `0.741 → 0.628`（-11.3 pp），Vicuna-7B 反而从 `0.594` 暴涨至 `0.699`（+10.5 pp）！
     - WinoGrande Cohen's $\kappa$（Table VII）：即便在 `Q8_0`，全部 4 模型 $\kappa \in [0.029, 0.122]$（近乎随机独立！）——这强烈暗示作者用不同推理后端/prompt 模板/BOS 处理跑了 `Base`（如 HuggingFace）与全部 GGUF（`llama.cpp`），把**评测管线不一致**错当成了“8-bit 量化即产生巨大决策漂移”！
  3. **可疑的权重提取余弦相似度（Fig. 4, p. 6）**：`Q8_0` 的权重余弦相似度竟只有 **`~0.506`**（而非理论上的 `~0.99999`），高度怀疑其反量化/张量展平/行列转置对齐存在代码缺陷。
- **其余报告数值**：
  - 注意力投影权重直方图 KL（Fig. 5, p. 6）：`Q3_K` 下 Q/K 投影峰值超过 `5.0`，而 V/O 在 `Q6_K–Q3_K` 保持近 `0.0`，至 `Q2_K` 才升至 `~0.75`。
  - Cohen's $\kappa$（Table VII, p. 8）：`Q8_0–Q4_K` 在 ARC 为 `0.534–0.760`，HellaSwag 为 `0.644–0.877`（Mistral 最高 `0.877`），WinoGrande $\le 0.164$（Llama-3B Q3_K 甚至 `-0.016`）；`Q2_K` 在 ARC 跌至 `0.545`（Llama-3B）与 `0.605`（Llama-8B）。

### (6) 强项与盲区
- **强项**：
  1. 提出将注意力内部权重统计（特别是 Q/K vs V/O 敏感度分化）与决策级一致率同框讨论的框架思路；
  2. 用 $2\times 2$ 列联表规范命名了四个象限（Preserved Correctness / Preserved Error / Catastrophic Regress / Spurious Progress）并引入机会校正的 Cohen's $\kappa$。
- **盲区**：
  1. 存在上述 **3 处严重硬伤**（混淆 $1-\mathrm{CA}$ 与翻转率、Base 与 Q8_0 疑似跨后端评测断层、Q8_0 权重余弦 0.506 异常），导致其多项核心实证数字（尤其是“Q8_0 仍有 31.8% 翻转”与 WinoGrande $\kappa\approx 0.1$）**高度不可信**；
  2. 理论停留于 2 行 Fréchet 界，无任何预测模型，未触及输出 logit/边际几何与 MLP 层。

### (7) 与我方 Term 3 的逐维对比
- **哪里他们强于我们**：仅在两个辅助视角上有补充——引入机会校正的 Cohen's $\kappa$ 指标，以及尝试对 Q/K vs V/O 权重矩变化做分层统计（但受限于上述实现疑点）。
- **哪里我们强于他们**：在理论深度（第一性原理渐近定律 vs 平凡 Fréchet 界）、评测严谨性（同管线严格配对 BF16 vs 量化 + 精确 McNemar/Bootstrap CI vs 疑似跨后端 Q8_0 暴跌 17 pp）、数学正确性（精确区分 $F_{\text{corr}}=p_{10}+p_{01}$ 与 $1-p_{11}$）、预测能力（零参数跨模型预测 vs 零预测能力）和样本量上全面领先。
- **真实重叠 vs 真实增量**：
  - **真实重叠**：仅有“聚合准确率相等不保证逐题一致”这一早在 `2407.09141`（2024）已确立的定性起点。
  - **真实增量**：我方所有核心数学结构（$\sqrt{\overline{\mathrm{KL}}}$ 律、$\kappa_{\text{corr}}(M)$、边界平衡抵消、$b^*$ 相变不等式）与该文零重叠。

### (8) 对我方 `1.3` 的 `N` 判定及适用域边界的影响
- **零威胁，完全维持 `N` 判定**，且无需因该文修改我方适用域边界。

### (9) 对我方后续实验 / 论文的具体可执行启示
1. 在论文中可一句话精准定位该文（“形式化了 $2\times 2$ 对错列联表的 Fréchet 界并报告了 Cohen's $\kappa$，但未给出翻转率与输出散度或边际密度的定量关系”），避免被审稿人以表面关键词重叠质疑。
2. 审视并保持我方“同推理引擎、同模板、同 BF16/量化严格逐题配对”的工程洁癖，并在论文实验协议中显式强调我们排除了类似 `2607.08734` 的跨后端 `Q8_0` 评测漂移（可顺带报告我方近无损 8-bit 臂的极低翻转率与高 $\kappa$ 作卫生校验）。

---

## 四、论文 4 精读：`2407.09141v1`（Dutta, Krishnan, Kwatra, Ramjee, MSR India, Jul 2024 / NeurIPS 2024, 26 页）

> **标题**：*Accuracy is Not All You Need*  
> **机构**：Microsoft Research India

### (1) 问题定义与成立前提
- **研究对象**：首次在 LLM 压缩（量化、删层、剪枝、稀疏化）中系统提出并命名 **`Flips` 现象**——即使压缩模型与 16-bit 基线的基准准确率（差 $\le 2\%$）和困惑度几乎一致，逐题答案翻转（`correct → incorrect` 与 `incorrect → correct` 近似等比例发生）依然高达 5%–13.6%（GSM8K 达 12%–30%），并伴随自由生成任务（MT-Bench）的显著质量退化（§1, pp. 1–3）。
- **核心概念区分**：将评测指标分为**能力指标（capability metrics：Accuracy, Perplexity）**与**距离指标（distance metrics：Flips, KL-Divergence）**，主张压缩目标是忠实复刻基模型（drop-in replacement），故必须报告距离指标（§2, pp. 3–4）。
- **成立前提**：适用于有对错标签的基准（`Flips` 刻意排除 `wrong → wrong`，以免非多选任务因表面字符串差异虚高，但亦在附录 Table 12 / Fig. 8 单独报告含 `wrong → wrong` 的 `AllFlips`，p. 3）；生成质量验证依赖 GPT-4 自动裁判与人工定性审计。

### (2) 数学框架、精确公式与定理证明深度
- **全文唯一数学公式（Eq. 1, p. 3）**：定义多选数据集上所有样本、所有选项、所有选项 token 的全词表平均 KL 散度：
  $$\mathrm{KL\ div} = \frac{1}{N}\sum_{\text{dataset}}\frac{1}{|\text{options}|}\sum_{i\in\text{options}}\frac{1}{|\text{tokens}|}\sum_{j\in\text{tokens}} D_{\mathrm{KL}}\!\left(P_b(i,j)\,\|\,P_q(i,j)\right).$$
- **Section 5 "Analyzing Flips" 的定性边际解释（pp. 6–7）——与我方 Term 3 最接近的先驱直觉**：
  - 定义 **`top margin`** = 基模型最高概率选项与次高概率选项的**概率差**（注意：是在**概率空间** $p_{(1)}-p_{(2)}$，而非 logit 空间 $\Delta=z_{(1)}-z_{(2)}$！p. 7）。
  - 通过三条实证链条解释为何 `incorrect → correct ≈ correct → incorrect`：
    1. 低 top margin 的题目更易翻转（Fig. 3, p. 6）；
    2. 基模型答错题的平均 top margin 显著低于答对题（Table 1, p. 7：如 Llama2-70b MMLU `0.434` vs `0.758`；Yi-34b `0.469` vs `0.824`），因此答错题的翻转比例是答对题的 **2 倍以上**（Table 2, p. 7：如 Llama2-70b BnB 4-bit 错题翻 `13.2%` vs 对题翻 `5.0%`；Yi-34b `19.4%` vs `6.0%`）；
    3. 答错题翻转后落回正确选项的概率高于均匀随机的 $1/3$（因为其余选项并非等概率），综合高翻转率与高落对率，使 `0 → 1` 近似抵消 `1 → 0`。
- **困惑度盲区解释（§4.3, pp. 5–6; Fig. 9 p. 19; Table 19 p. 20）**：因 $\mathrm{PPL}=\exp(-\mathrm{avg}(\log p))$，在 log-prob 上叠加任意零均值对称噪声（如 $\mathcal{N}(0,\sigma^2)$）可保持 PPL 严格不变（Table 19：$\sigma=0,1,3,5$ 时 Wiki-2 PPL 恒为 `5.70`，但 KL 从 `0.00` 飙升至 `5.67`，贪婪匹配率从 `61.3%` 暴跌至 `21.5%`）。
- **理论证明深度评定**：**零定理、零推导、纯实证发现 + 定性机理解释**。虽然在 p. 5 报告了 MMLU 上 `KL-Divergence` 与 `% flips` 的 **Spearman 秩相关达 `0.981`**（Fig. 5, p. 17），但**从未提出或拟合任何函数标度律（如 $\mathrm{KL}^{1/2}$），从未做 Fisher-Rao 展开，从未推导任何预测前置系数，也未从局部边界标签平衡角度给出精确的一阶抵消条件与反例**。

### (3) 量化格式 / 位宽 / 评测指标
- **6 种量化方案**（§3, p. 4）：`BnB W8A8`（LLM.int8()）、`GPTQ W8A16`、`SmoothQuant W8A8`（TensorRT, $\alpha=0.5$，仅 Llama-2）、`GPTQ W4A16`（g128）、`AWQ W4A16`（g128）、`BnB W4A4`；另测 3 种非量化压缩：删尾层（Layer dropping）、Wanda 剪枝、SliceGPT 稀疏化（§4.2, p. 5）。
- **评测指标**：准确率（EleutherAI `lm-eval-harness` 规范化）、Wiki-2 PPL、`Flips`（`1→0` + `0→1`，**与我方 $F_{\text{corr}}$ 定义完全一致！**）、`AllFlips`（另加 `wrong→wrong`）、全词表平均 KL 散度、MT-Bench GPT-4 (v0314) 两轮打分与人工定性审查。

### (4) 预测 / 分析算法与样本 / 校准开销
- **无预测算法**：仅提出用 `Flips` 与 `KL-Divergence` 作为压缩算法的**事后实测距离评测指标**（计算 `Flips` 与计算准确率同开销）。

### (5) 实验规模与精确数值
- **模型规模**：5 个主力对话模型（2 族：`Llama2-7b/13b/70b-chat`、`Yi-6b/34b-chat`）+ 3 个非对话预训练基座（`Llama2-7b/13b/70b`，Table 13）+ `Cohere-r-plus`（GSM8K，Table 17），合计 **9 个模型、3 个模型族**。
- **任务规模（10 个任务）**：7 个多选/语言建模基准（MMLU 5-shot、PIQA、HellaSwag、ARC-Easy、ARC-Challenge、LAMBADA、WinoGrande）+ 3 个生成任务（GSM8K 8-shot、TriviaQA 5-shot、MT-Bench 80 题双轮对话）。
- **精确核心数值（Tables 1–20）**：
  1. **MMLU 5-shot（Table 5, p. 14）**：所有方案 $|\Delta\mathrm{Acc}| \le 2.36\%$（多数 $<1\%$），但除 `GPTQ W8A16`（flips `0.26%`–`1.40%`）外翻转显著：`BnB W8A8` `2.51%–4.15%`、`AWQ W4A16` `4.05%–7.66%`、`GPTQ W4A16` `4.26%–9.36%`、`BnB W4A4` `5.65%–10.90%`、`SQ W8A8` 高达 `13.62%`（Llama2-7b-chat）。若计入 `wrong→wrong`（`AllFlips`，Table 12 p. 15），MMLU 翻转再增 **+43%**（ARC +41%，HellaSwag +19%，p. 3），Llama2-7b-chat `BnB W4A4` 达 `16.63%`、`SQ W8A8` 达 `20.93%`。
  2. **KL 与 Flips 相关性（§4.1 p. 5 & Fig. 5 p. 17）**：跨模型与量化配置，MMLU 上二者 **Spearman 秩相关 = `0.981`**。
  3. **多选任务难易度与模型规模规律（§4.1 p. 5, Tables 5–11）**：难题（MMLU `BnB W4A4` 8–16% flips）高于易题（PIQA 3–6%）；大模型翻转少于小模型但仍不可忽视（Llama2-70b 4-bit 仍有 `4.05%–5.65%` flips，预训练版 `4.74%–7.88%` Table 13）。
  4. **生成任务（Tables 17–18, p. 16）**：GSM8K 8-shot 中 `Cohere-r-plus` 在 `BnB W8A8` 下准确率**分毫不差**（`69.522% → 69.522%`），但翻转高达 **`12.433%`**，`BnB W4A4` 达 **`31.690%`**（Acc 跌至 `50.265%`）；Llama2-70b-chat `BnB W8A8 / W4A4` 翻转 `12.509% / 18.347%`。TriviaQA 翻转较小（`2.07%–4.74%`）。
  5. **MT-Bench 生成质量退化（Table 3 p. 8, Tables 15–16 p. 16, Tables 4 & 20 pp. 8, 21–26）**：Llama2-70b-chat 总分从 `7.431`（16-bit）跌至 `6.801`（GPTQ W4A16）/ `7.018`（BnB W4A4），且 Turn 2 跌幅更大（`7.35 → 6.39`，约 -10%）；10 道人工审计题（如物理卫星轨道、JSON 过滤年份、句首字母约束）清晰展示 8-bit/4-bit 幻觉与指令违背，且 MMLU Flips 与 MT-Bench 掉分呈正相关（Fig. 6, p. 17）。

### (6) 强项与盲区
- **强项**：
  1. **赛道奠基性工作**：最先清晰命名 `Flips`、建立“能力指标 vs 距离指标”二分法、实证跨 6 量化 + 3 剪枝/删层方法 × 10 任务（含 70B 与 MT-Bench 人工精审）；
  2. 直接证明基准 `Flips` 与自由生成退化（MT-Bench、GSM8K）及 KL 散度（Spearman 0.981）强相关，确立了研究翻转率的实用价值。
- **盲区**：
  1. **零定量理论与零预测方程**：停留在散点图 + 秩相关（0.981），未发现 $\sqrt{\overline{\mathrm{KL}}}$ 幂律，未推导任何解析前置系数，也未区分不同模型为何在相同 KL 下有不同翻转斜率；
  2. **Section 5 抵消解释不严密**：仅用全局平均 top-margin（概率差）与“$>1/3$ 落对率”做启发式叙述，未能定位到真正决定一阶精确抵消的微局部条件——**边界标签平衡 $P(y=y_{(1)}\mid\Delta\to 0^+)=P(y=y_{(2)}\mid\Delta\to 0^+)$**，也未给出不平衡时的退化阶数与反例；
  3. **离散粗糙位宽采样**：仅测少数现成 8-bit / 4-bit 离散方案，无法刻画跨位宽的连续相变曲线与临界位宽 $b^*(M,\epsilon)$；且无统计显著性检验（McNemar / 置信区间）。

### (7) 与我方 Term 3 的逐维对比
- **哪里他们强于我们**：
  1. 压缩范式更宽（涵盖 6 量化器 + 删层 + Wanda 剪枝 + SliceGPT）且含 70B 大模型与 10 任务（含 MT-Bench 人工逐题定性证据）；
  2. 享有 `Flips` 指标定义（与我方 $F_{\text{corr}}$ 数学全同）、“高准确率掩盖翻转”、“KL–Flips 强正相关”、“低边际高翻转”及“MCQ Flips 关联自由生成退化”的**明确发表优先权（NeurIPS 2024）**。
- **哪里我们强于他们**：
  1. **从经验秩相关跃迁至零自由参数第一性原理定律**：在他们止步于“Spearman 0.981”处，我方推导出精确渐近标度 $F_{\text{corr}}=\kappa_{\text{corr}}(M)\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}$ 并仅靠 BF16 几何（$p_\Delta^{(M)}(0^+), \overline{G}(M), \rho_{\text{tie}}(M)$）零参数预测出每个模型的斜率 $\kappa_{\text{corr}}(M)$（4 锐利模型 $R^2=0.937\text{–}0.995$，跨模型 Spearman $\rho=0.943$）；
  2. **精确一阶抵消条件与阶数分离定理**：将他们 Section 5 的启发式叙事升级为严密定理——明确指出 $|\Delta\mathrm{Acc}|=O(\overline{\mathrm{KL}})$ vs $F_{\text{corr}}=\Theta(\overline{\mathrm{KL}}^{1/2})$ 依赖于平局边界标签平衡条件，并构造严格反例说明失衡时退化为 $\Theta(\overline{\mathrm{KL}}^{1/2})$；
  3. **连续位宽相变 $b^*(M,\epsilon)$ 与严格统计推断**：7 档连续混合切片扫频（674,016 次 MMLU + 10,552 次 GSM8K）+ 精确 McNemar $p$ 值 / Bootstrap 95% CI + 精确位宽序定理 $b^*_{\text{acc}}\le b^*_{\text{flip}}$ 与 McNemar 序反例。
- **真实重叠 vs 真实增量**：
  - **真实重叠（必须显式致谢！）**：指标定义（`Flips` $\equiv F_{\text{corr}}$）、现象命题（准确率稳而翻转高）、KL 与 Flips 正相关性、以及“低边际易翻导致 $1\to 0$ 与 $0\to 1$ 近似抵消”的定性直觉——**以上全部属于 `2407.09141` 的先驱贡献，我方绝不可当作自有新颖点**。
  - **真实增量**：严格归属于我方的是 **(a) 局部 Fisher-Rao 导出 $\sqrt{\overline{\mathrm{KL}}_{\mathrm{ABCD}}}$ 精确幂律与零自由参数 BF16 前置系数 $\kappa_{\text{corr}}(M)$；(b) 锐利极限恒等式 $\overline{G}\approx p_\Delta(0^+)$ 与边界标签平衡决定 $O(\overline{\mathrm{KL}})$ vs $\Theta(\overline{\mathrm{KL}}^{1/2})$ 分离的完整六假设+三反例体系；(c) 连续位宽 $b^*(M,\epsilon)$ 精确不等式与 674,016 次全集配对验证**。

### (8) 对我方 `1.3` 的 `N` 判定及适用域边界的影响
- **不推翻 `N` 判定**，但要求在论文叙事上**精确切割优先权**：必须将 `2407.09141`（NeurIPS 2024）立为 Term 3 最直接的现象与定性先驱，明确宣称我方的贡献是**把 Dutta et al. 发现的 `Flips–KL` 经验相关从“定性/秩相关”推进到“零自由参数第一性原理解析定律与相变门槛理论”**。

### (9) 对我方后续实验 / 论文的具体可执行启示
1. 在论文中对照 `2407.09141` 的 `KL div`（全词表选项 token 平均 KL）与我方的 $\overline{\mathrm{KL}}_{\mathrm{ABCD}}$（4 选项条件分布 KL），说明为何在多选翻转问题上条件 4-way KL 才能与 Fisher-Rao 局部曲率 $\overline{G}(M)$ 精确闭合出零参数常数 $\sqrt{2/\pi}$。
2. 沿用 `2407.09141` 的 `AllFlips`（含 `wrong→wrong`）口径，在我方现有 MMLU 归档数据上顺手补算一列 `AllFlips`（此时只需去掉 $\rho_{\text{tie}}$ 因子即可检验我方理论对“总选项翻转率 $F_{\text{any}}$”的零参数预测精度，等于多一个无额外推理成本的强验证！）。
3. 将 `2407.09141` 的剪枝/删层维度作为未来推论：检验我方 $\kappa_{\text{corr}}(M)\overline{\mathrm{KL}}^{1/2}$ 是否同样适用于轻量剪枝/删层，或是否因非各向同性而产生与 `2608.06564` 类似的偏离。

---

## 五、总审计结论：是否推翻或修正 Claim 1.3 的 `N` 判定？

1. **核心结论：`N` 判定不被任何一篇论文推翻，继续稳固成立。**
   - 经全部 80 页逐页全文核验，4 篇近邻论文中**没有任何一篇**推导出：
     1. 翻转率与平均 KL 散度的精确平方根标度律 $F_{\text{corr}} = \kappa_{\text{corr}}(M)\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}$；
     2. 仅由全精度（BF16）静态几何量 $(p_\Delta^{(M)}(0^+), \overline{G}(M), \rho_{\text{tie}}(M))$ 决定的**零自由参数解析前置系数** $\kappa_{\text{corr}}^{\text{Gauss}}(M)$ 及锐利极限 $\overline{G}(M)\approx p_\Delta^{(M)}(0^+)$；
     3. 边界标签平衡条件严格控制 $|\Delta\mathrm{Acc}| = O(\overline{\mathrm{KL}})$ 与 $F_{\text{corr}}=\Theta(\overline{\mathrm{KL}}^{1/2})$ 阶数分离的定理及显式反例体系；
     4. 临界位宽无条件弱序 $b^*_{\text{acc}}(M,\epsilon)\le b^*_{\text{flip}}(M,\epsilon)$ 及对 $b^*_{\text{McNemar}}\le b^*_{\text{flip}}$ 的反例证伪。
2. **两项必须执行的口径与边界修正（高信噪比收获）**：
   - **修正 1（来自 `2608.06564` 的适用域精细化）**：原先 [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/CLAIMS_VS_PRIOR_ART.md) 将失效边界粗略写为“重度退化 $c<0.7, b\neq 0$ 时失效”。精读其 Table 6、Table 10、Table 12 与 A.15 后，应将我方 Term 3 的**严格高精度适用域**收紧表述为：**“选项置换对称的判别任务 + 近无损/高锚定弱扰动区（$c \gtrsim 0.90, b \approx 0$，典型对应 5–8 bit 权重或高品质 4-bit 如 `q4_k_m`）”**；在普通 4-bit RTN（如 `Llama-3.1-8B` 已达 $c=0.78$）、非对称保留 token 决策（如 whether-to-call 出现定向偏移 $b$）以及未旋转 A4/激进 KV4 下，必须引入 `2608.06564` 揭示的 $(c,b)$ 修正项（且此机制有望直接解释我方 `Llama-3.1-8B` $R^2=0.8236$ 与 `Qwen3.5-0.8B` $R^2=0.7323$ 的残余误差）。
   - **修正 2（来自 `2407.09141` 的优先权清晰切割）**：论文中须明示 `Flips` 指标定义、准确率不变而翻转高、KL–Flips 强秩相关、低边际易翻转的定性直觉均由 Dutta et al. (NeurIPS 2024) 率先建立，我方增量严格聚焦于**从定性相关跃迁至零自由参数第一性原理解析定律与临界位宽相变理论**。

---

## 六、五列横向对比总表（我方 Term 3 vs 四篇近邻论文）

| 对比维度 | **我方 Term 3** (`27_margin_density_...`) | **Wu et al. (2026)** (`2608.06564v5`, 37p) | **Kiselev (2026)** (`2607.01478v1`, 7p) | **Rababah et al. (2026)** (`2607.08734v2`, 10p) | **Dutta et al. (2024)** (`2407.09141v1`, 26p) |
|---|---|---|---|---|---|
| **核心问题与定位** | 导出翻转率对 $\overline{\mathrm{KL}}$ 的零参数解析定律与临界位宽相变 $b^*(M,\epsilon)$ | 刻画低位宽对 11 类决策的差异化破坏并用线性缩放模型预测边际变号 | 在输入空间度量小分类器量化后的决策边界几何变形并做边界感知停位宽 | 提出正确性一致率 CA 联合注意力权重分布统计揭露量化等价幻觉 | 首次在 LLM 压缩中发现并命名 `Flips`，提倡用距离指标替代单纯准确率 |
| **数学模型与精确公式** | $F_{\text{corr}}=\kappa_{\text{corr}}(M)\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}+o(\cdot)$；$\kappa_{\text{corr}}^{\text{Gauss}}=\rho_{\text{tie}}\sqrt{\frac{2}{\pi\overline{G}}}p_\Delta(0^+)$；$b^*_{\text{acc}}\le b^*_{\text{flip}}$ | $m'=cm+b+\varepsilon,\;\varepsilon\sim\mathcal{N}(0,\sigma^2)$；$P(\text{flip}\mid m)=\Phi(-(cm+b)\mathrm{sign}(m)/\sigma)$ | $\rho_{ab}=\frac{\|g_{ab}\|}{\|\nabla_x g_{ab}\|_2}$；$d^Q_{ab}\approx-\frac{\Delta g_{ab}}{\|\nabla_x g_{ab}\|_2}$；$J_\Delta=1-\frac{\|S\cap S^Q\|}{\|S\cup S^Q\|}$；$M_\delta$ 节点分裂 | $\mathrm{CA}=p_{11}$；$\max(0,\mathrm{Acc}_0+\mathrm{Acc}_q-1)\le\mathrm{CA}\le\min(\mathrm{Acc}_0,\mathrm{Acc}_q)$；Cohen's $\kappa$ | 仅 Eq.(1) 全词表选项 token 平均 KL 散度；无翻转率方程 |
| **定理与证明深度** | **高**：局部 Fisher-Rao 渐近定理 + 6 项显式假设 + 3 个精确反例（径向混合、边界失衡、McNemar 序） | **中偏低**：纯经验模型 + BIC 四竞品检验；仅 1 条全局仿射 $\ell\to\alpha\ell+\beta$ 代数排除命题；作者自承未解释机制 | **低**：无正式定理；一阶 Taylor/DeepFool + 隐函数定理说明 + 2D 热带几何例 | **极低**：2–3 行初等 Fréchet 界 + 教科书 $\kappa$ 定义；且正文误将 $1-\mathrm{CA}$ 当翻转率 | **无定理**：纯实证发现 + 第 5 节概率 top-margin 定性机理解释 |
| **操作空间** | 输出 **Logit 边际空间** ($\Delta=z_{(1)}^0-z_{(2)}^0$) + 4-way 概率单纯形 | 输出 **二元首 token Logit 边际空间** ($m=\ell(t_1)-\ell(t_2)$) | **连续输入空间** $x\in\mathbb{R}^d$（强依赖 $\nabla_x$ 与 2D 网格切片，不可直接用于离散文本） | **注意力权重直方图空间** ($Q,K,V,O$) + 输出二元对错列联表 | 输出 **概率 top-margin 空间** ($p_{(1)}-p_{(2)}$) + 全词表 KL |
| **预测机制与校准开销** | **零自由参数**：仅靠 BF16 静态几何算 $\kappa_{\text{corr}}(M)$，无需拟合（给定实测/估算 $\overline{\mathrm{KL}}$ 即可预测；跨模型排序 $\rho=0.943$） | **3 参数逐条件拟合**：需 50% 题目同时跑 FP+量化前向拟合 $(c,b,\sigma)$；跨模型迁移 3-bit 误差 26.8 pp | **离线审计停位宽**：需对每候选位宽跑校准前向+输入梯度反向+$Sg^2$ 网格；无闭式翻转预测 | **无预测算法**（纯事后评测） | **无预测算法**（仅事后距离评测） |
| **量化轴与压缩覆盖** | Radix-16 平衡位平面权重混合切片（$\rho\in[0,1]$, ~4.5–8.25b，含固定 T1/T2） | **最广**：RTN/Act-aware/GPTQ/GGUF (8→2b) + 线性激活 (A16→A3, Plain/Hadamard) + KV (8/4/3b, sym/asym) | 伪量化 PTQ-W / PTQ-WA / QAT-WA / 软舍入（8/6/5/4/3/2b） | `llama.cpp` 8 档 GGUF（Legacy Q8/5/4_0 + K-quant Q6/5/4/3/2_K） | 6 量化器（BnB W8A8/W4A4, GPTQ W8/4A16, AWQ W4A16, SQ W8A8）+ 删层/Wanda/SliceGPT |
| **模型与任务实验规模** | 6 LLM（0.8B–8B，Qwen2.5/3/3.5, Llama-3.1）；全集 14,042 MMLU (**674,016 次**) + 全集 1,319 GSM8K (**10,552 次**) | 16 主模型（0.6B–32B，8 族）+4 Base+1 Act+3 VLM；主集 1,092 题（**MMLU 仅 60 题**）+ 外部 400 BFCL 等；1,082 预测条件 | 仅极小 CV 分类器（Digits MLP、MNIST/FMNIST 子集、CIFAR-10 小 CNN/精简 ResCNN，FP 精度 0.70） | 4 LLM（3B–8B，3 族）；WikiText-2/C4 + 3 零样本多选（ARC/HellaSwag/WinoGrande） | 9 LLM（6B–70B，3 族）；7 多选基准 + GSM8K + TriviaQA + MT-Bench (80 双轮 + 10 题精审) |
| **核心精确量化结论** | $R^2_{\log}=0.9971\text{–}0.9997$，指数 `0.5105±0.0251`；零参数 $R^2=0.937\text{–}0.995$（4 锐利模型）；T1 全掉点，T2 (~8b) 无显著差异 | M 赢 642/642 受损条件；1,082 条件留出中位误差 1.0 pp（中段 4.3 vs 6.0 pp）；3-bit whether-to-call 先于 which-tool 崩塌；BFCL 生成预测除 Qwen3-4B 4b 外全败 | Full CIFAR-10 6b PTQ-W 仅掉点 0.29 pp 却致 5.3% 全局翻、24.5% 低边际带翻；4b QAT-WA 翻转 16.7%；校准→留出 $r=0.85\text{–}0.994$ | 声称 Q/K 权重 KL 在 Q3_K 飙升 >5.0；但存在 **Base→Q8_0 PPL+25%/ARC-17pp 断层**、Q8_0 权重余弦 0.506 与混淆 $1-\mathrm{CA}$ 为翻转率 3 处硬伤 | 4-bit MMLU 掉点 $<2\%$ 却翻 4–11%（AllFlips +43%）；KL–Flips Spearman **0.981**；GSM8K 翻 12–32%；70B MT-Bench Turn 2 掉 10% |
| **主要局限 / 盲区** | 仅验证权重切片与对称多选/GSM8K；未含 2–3 bit 重度非各向同性区及非对称工具调用决策；2 平缓模型 $R^2$ 偏低（0.73/0.82） | 无解析理论、不可零参数预测；MMLU 仅 60 题；3-bit 锚定率 <50%、2-bit 为 0；不预测实际生成丢调用 | 玩具 CV 尺度；不可用于离散文本 LLM；无闭式翻转公式；3-bit 边界舍入代理失效 | 严重评测/实现疑点损害数字可信度；无预测模型；忽略 MLP 与输出 logit 几何 | 无数学定律与预测公式；第 5 节抵消解释未触及边界平衡精确条件；无连续位宽相变与统计检验 |
| **与 Claim 1.3 关系及 `N` 判定影响** | **基线主张 (`N`)** | **最强互补近邻，不推翻 `N`**；但将我方严格高精度区收紧至 $c\gtrsim 0.90, b\approx 0$ 对称弱扰动区 | **远程几何近邻，零威胁**；提示可补检三路平局交汇占比 | **弱近邻，零威胁**；反面印证严格同管线配对评测的重要性 | **核心现象与定性先驱，不推翻 `N`**；须明示 `Flips`/KL 相关/低边际直觉归其首创，我方增量在解析定律与零参数预测 |
