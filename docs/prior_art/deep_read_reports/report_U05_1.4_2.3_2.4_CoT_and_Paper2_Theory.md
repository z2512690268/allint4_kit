# 单元 U05 全维度学术精读对比报告：长程 CoT 视界律与 Paper 2 几何理论

- **任务单元**：`U05_1.4_2.3_2.4_CoT_and_Paper2_Theory`
- **对应我方主张编号**：`1.4`（长程 CoT 视界律）、`2.3`（前缀 KV 承载单层 54% Fisher 能量）、`2.4`（$S=1$ 下 Attn+MLP 超可加与冻阀门消融）、`2.6`（$S=1$ `Comp-16` 泄漏 40–49%）
- **审计原则**：零幻觉、零吹捧、实事求是；所有引用的定理编号、公式、表格数字与页码均直接来自逐页全文精读的 PDF 原文与我方仓库原文。
- **本单元 7 篇文献逐篇精读范围清单**：
  1. `2606.00206`：全 22 页（pp. 1–22，正文 + 全部附录）
  2. `2610.06404`：全 37 页（pp. 1–37，正文 + Appendix A 全部证明 + Appendix B 全部实验与讨论）
  3. `2505.18610`：全 20 页（pp. 1–20，正文 + Appendix A–E 含 Theorem D.1 证明）
  4. `2605.17231`：全 22 页（pp. 1–22，正文 + Appendix A–K 全部证明、几何测量与消融）
  5. `2609.37717`：全 36 页（pp. 1–36，正文 + Appendix A–G 全部证明、算法、实验与局限）
  6. `2306.12929`：全 30 页（pp. 1–30，正文 + Appendix A–C 全部可视化与扩展实验）
  7. `2312.07950`：全 20 页（pp. 1–20，正文 + Appendix 全部实现、证明与消融）

---

## 第一部分：长程 CoT 误差放大与量化文献（对照主张 1.4）

### 论文 1：`2606.00206` — *Quantized Reasoning Models Think They Need to Think Longer, but They Do Not*

- **元信息**：Sanae Lotfi, Polina Kirichenko（FAIR at Meta）, Steven Li, Zechun Liu（Meta AI），arXiv:2606.00206v1（29 May 2026 / Date: June 2, 2026），共 22 页（已精读 pp. 1–22）。

#### (1) 核心问题与适用前提
- **核心问题**：系统解剖 Post-Training Quantization（PTQ）为何导致推理大模型（Reasoning LLMs）**准确率暴跌的同时 Chain-of-Thought（CoT）推理链反而大幅拉长**（最高 4.5×）。核心发现：在激进量化（3-bit AWQ）下，高达 **52%** 的错误并非模型算不出正确答案，而是模型**已在中间步骤得出正确答案却不提交**，反而陷入过度思考（overthinking）循环、不断自我怀疑并覆盖正确答案（“它们不是不会思考，而是停不下来思考”，p. 2）。
- **适用前提**：面向免训练 PTQ（权重 3/4-bit 或 W4A4KV4/W8A8KV8）的现代长 CoT 推理模型（蒸馏型 DeepSeek-R1-Distill 与 RLVR 型 QwQ-32B），默认随机采样解码（$T=0.6, \text{top-}p=0.95$）；干预手段依赖人工策展的英文“犹豫/分叉标记词表” $S$（50 个带前导空格的 token，Table 8 p. 21），尚未验证非英文或非显式 `<think>` 格式模型。

#### (2) 数学原理、精确公式/定理与证明深度
- **无严格数学定理，属实证机制诊断 + 信息论分解研究**：
  1. **相同前缀下的 Token 级 KL 分解（Section 4.3, p. 6）**：将 BF16 与量化模型运行在**完全相同的生成前缀**上以隔离量化效应，逐位置计算 $D_{\mathrm{KL}}(p_t\|q_t)=\sum_{v\in V}p_t(v)\log\frac{p_t(v)}{q_t(v)}$，并按量化模型实际采样的 token 汇总均值（过滤频次 $\ge 50$）。发现：
     - 位置级 KL 与 BF16 下一 token 熵呈极强正相关（**Spearman $\rho=0.92$**，Fig. 4c p. 6）；
     - 最高 KL 集合（Fig. 4a & Table 9 p. 21）集中于犹豫/分叉词（`_using, _if, _Since, _But, _That, _Wait, _maybe, Alternatively, _verify` 等，均值 KL 高达 `0.7–1.2`），最低 KL 集合（Fig. 4b & Table 10 p. 21）为数学符号、数字与格式符（`_Answer, </think>, sqrt, boxed, 0..9, +, -`，均值 KL `< 0.014`）；
     - 高 KL 犹豫词与低 KL 数学词的密度比从 BF16 的 **`0.57`** 翻转到 AWQ 3-bit 的 **`1.15`**（p. 6）。
  2. **高熵位置富集 + Logit Margin 机理解释（Section 6, p. 9 & Fig. 7 p. 15）**：将 BF16 熵位于前 20% 的位置定义为高熵位（$H_t>\tau_{80\%}$），发现思考/犹豫词在高熵位 top-20 预测中的出现频率是低熵位的 **2–4×**（Fig. 7：Qwen-1.5B `0.96–1.11` vs `0.34–0.37`；QwQ-32B `0.93–1.04` vs `0.28–0.30`）。作者在 Section 6（p. 9，引 Yayla & Kumar 2026）明确将此归因于**高熵位对应的 logit margin $m=z_{(1)}-z_{(2)}$ 极小**，微小量化噪声即可引发排名翻转，进而把采样推向分支犹豫词、打开冗余推理循环。
  3. **免训练 Logit 惩罚干预（Eq. 1, p. 7）**：
     $$z'_t(v)=\begin{cases} z_t(v)-\lambda & \text{if } v\in S,\\ z_t(v) & \text{otherwise}, \end{cases}$$
     仅单个标量超参 $\lambda>0$（扫描 $\lambda\in\{0.5, 0.7, 1.0, 1.5, 2.0, 2.6, 3.0, 4.0\}$，并做反向增强扫描 $\lambda\in[-4.0, 0)$ 验证双向因果性，Fig. 9 p. 16）。
- **证明深度评价**：无解析定理与闭合方程（未导出翻转率关于 KL 或 margin 密度的解析律），但**四组对照表（Overthinking / High-KL / Low-KL / Random）+ 正负 $\lambda$ 双向因果扫描 + GPT-5 裁判（>95% 人工一致性）**构成的实证因果链条极其扎实。

#### (3) 数值格式、编码、尺度与比特开销
- 评估标准既有 PTQ 方案（无自研数值格式）：
  - **权重量化**：GPTQ 与 AWQ 的 `W4A16KV16`、`W3A16KV16`，分组大小 $g=128$（Appendix A p. 13）；
  - **全量量化**：FlatQuant（旋转 + 逐通道缩放仿射变换）的 `W8A8KV8` 与 `W4A4KV4`。
- 校准集：128 条随机 WikiText-2 样本（长 2,048 tokens，p. 13）；AWQ 3-bit 在 Qwen-1.5B 上出现最剧烈的过思考崩盘。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线准备**：手工构造 50 个犹豫/回溯标记词集合 $S$（Table 8, p. 21），零训练、零梯度更新；离线仅需为目标配置在验证集上选 $\lambda$（且论文表明 $\lambda$ 很鲁棒，Qwen-1.5B 上所有正 $\lambda$ 均将 CoT 缩短至少 12%，p. 8）。
- **在线开销**：每解码步对词表 logit 向量中固定的 50 个索引做减法 $z_t(v)-\lambda$，**额外算力与显存开销几乎严格为零（$O(|S|)=O(50)$）**，同时因为 CoT 缩短 4.1%–28.0% 直接线性降低端到端推理延迟与 KV 显存占用。

#### (5) 硬件/内核/系统实现
- 使用标准 vLLM/PyTorch PTQ 推理管线执行采样评测，无定制 CUDA/Triton 核（logit bias 本就是所有推理引擎原生支持的标准解码算子）。未汇报具体 GPU 吞吐（tok/s），以平均生成 token 数作为推理成本代理。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型（5 款，1.5B–32B）**：DeepSeek-R1-Distill-Qwen-1.5B / 7B / 14B、DeepSeek-R1-Distill-Llama-8B、QwQ-32B（共 28 组模型-量化配置；QwQ-32B 未测 FlatQuant，Table 2 p. 18）。
- **基准（5 项）**：GSM8K、MATH-500、AIME-120（AIME-90 + AIME-2025）、LiveCodeBench、GPQA-Diamond（最大生成长达 **38.8K tokens**）。
- **核心量化结果**：
  - **量化导致“精度降 + CoT 暴涨”的强负相关（p. 4 & Table 2 p. 18）**：28 组配置上精度降幅与 CoT 增幅的 Spearman 相关 **$\rho = -0.73$**。典型案例：Qwen-1.5B 在 MATH-500 上，BF16 `85.6% / 5.2K` → AWQ 3-bit 跌至 **`47.0% / 23.4K`（长度暴涨 4.5×）**、FlatQuant W4A4KV4 `66.4% / 8.0K`、GPTQ 3-bit `71.6% / 6.8K`；LiveCodeBench 上 AWQ 3-bit 从 `17.5% / 19.1K` 恶化为 **`4.5% / 38.8K`**。
  - **模型规模放大效应（Table 2, p. 18）**：大模型抗压能力明显更强——Qwen-14B 在 FlatQuant W4A4KV4 上 5 基准均分 **`70.7% / 8.4K`**（与 BF16 `70.7% / 8.5K` 几乎无损！），AWQ 3-bit 仅掉 `4.0%`；QwQ-32B 在 GPTQ/AWQ W4 上仅掉 `0.9%–1.0%`，W3 掉 `6.1%–6.4%`。
  - **错误类型分解（Fig. 3 p. 5 & Fig. 10 p. 17）**：Qwen-1.5B MATH-500 上，BF16 共 72 错，过思考占 19 题（`26%`）；AWQ 3-bit 激增至 **139/265（`52%`，7.3× 增长）**，GPTQ 3-bit 翻倍至 39，FlatQuant W4A4KV4 增超 3 倍至 64。GSM8K（1,319 题）上 AWQ 3-bit 过思考错题达 197 题。
  - **Overthinking Penalty 效果（Table 1 p. 8 & Tables 3–7 pp. 19–20）**：
    - Qwen-1.5B 跨 6 量化 × 5 基准：CoT 平均缩短 **12%–23%**（最优 $\lambda$ 下 AWQ 3-bit 缩短 **28.0%** 且均分 **+6.2%**；MATH-500 上 AWQ 3-bit 过思考错误降 **58%**（139→58）、准确率暴涨 **+14.2%**（47.0%→61.2%）、长度砍半 `23.4K→12.9K`；GSM8K 过思考降 35%、准确率 +6.1%）；
    - 跨全尺寸模型：Qwen-7B（`-5.0%` 至 `-13.1%` 长度，GPTQ W3 `+2.2%` 精度）、Qwen-14B（`-4.5%` 至 `-8.5%`，BF16 `+3.4%`）、Llama-8B（`-4.1%` 至 `-12.2%`，GPTQ W3 `+3.2%`）、QwQ-32B（`-4.8%` 至 `-9.6%`，所有配置精度 `+0.7%` 至 `+1.8%`）；
    - **反向与对照消融（Fig. 5 p. 7 & Fig. 9 p. 16）**：负惩罚增强犹豫词（$\lambda=-3.0$）令 CoT 爆炸 **+395%–+445%**、精度狂掉 **-31%–-34%**；惩罚随机词几乎零效果；惩罚低 KL 数学词令 CoT 反增 **+41%**、精度掉 **-9.5%**。

#### (7) 对方方案的已知局限与盲区
1. **缺少定量预测理论**：虽发现 KL 与熵相关 $\rho=0.92$ 并定性援引 margin 解释，但没有给出从量化噪声 $\sigma$ / $\overline{\mathrm{KL}}$ 预测“高熵分叉翻转率”或“CoT 膨胀倍数”的闭合公式。
2. **固定词表 + 静态全局 $\lambda$ 的局限**：50 个英文词表依赖语言和 tokenizer（且 Appendix B.7 表显示个别单元格如 Qwen-7B GPTQ W4 在最优 $\lambda$ 下均值反降 `-1.4%`），无法在“真正需要纠错的合理回溯”与“无意义自疑”之间动态区分（作者在 Section 6 p. 9 承认存在“压制合理纠错”的权衡）。
3. **未能完全恢复极限量化的准确率**：即便加了最优惩罚，Qwen-1.5B AWQ 3-bit MATH-500 仅从 47.0% 恢复到 61.2%，仍远低于 BF16 的 85.6%（说明除了过思考外，3-bit 仍引入了大量逻辑/格式错误）。

#### (8) 与我方对应方案（主张 1.4 及交叉关联 1.3）的硬核逐维对照
- **对方直接冲击并颠覆我方主张 1.4 的核心前提**：
  1. **CoT 链长 $L$ 在量化下并非外生自变量，而是内生膨胀的因变量！** 我方主张 1.4 假定固定链长 $L$ 下的静态视界律 $F_{\mathrm{ans}}\approx q_0\Phi(hL)$（“链长翻倍需 +1 bit”），但 `2606.00206` 在 5 个 1.5B–32B 真实推理模型（高达 38.8K tokens）上证明：激进量化会通过高熵位犹豫词触发过思考循环，使 CoT 长度自身膨胀高达 **4.5×**，并且高达 52% 的失败来自“算出正确答案后被自己推翻”，而非“均匀每步累积算错”。
  2. **步骤间存在极端非均匀异质性**：我方 1.4 把链上每一步近似为均匀出错概率；`2606.00206` 实测证明数学执行 token 的 KL `<0.014`（几乎免疫 3-bit 量化！），误差几乎全部集中在少数高熵分叉决策点（KL 与熵相关 $\rho=0.92$）。
  3. **规模鲁棒性挑战“统一 +1 bit”**：Table 2 显示 Qwen-14B 在 8.4K 平均链长下用 FlatQuant `W4A4KV4` 竟与 BF16 完全无损（70.7% vs 70.7%），这与我方仅在 300-token GSM8K 上外推的悲观静态公式相矛盾。
- **我方仍有真实理论抓手（联动主张 1.3 Term 3！）**：
  - `2606.00206` 在 Section 6（p. 9）定性地用 logit margin $m=z_{(1)}-z_{(2)}$ 解释高熵位翻转，但**没有我方 Term 3（主张 1.3）的定量解析律 $F_{\mathrm{corr}}\approx \kappa_{\mathrm{corr}}(M)\sqrt{\overline{\mathrm{KL}}}$ 与零参数 BF16 边际密度公式**！若把“我方 Term 3 单步零参数翻转律”定向应用到“高熵分叉位置子集”（而非均匀应用到整条链的每个数字/格式 token），恰恰能补上 `2606.00206` 缺失的定量预测数学内核！

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：
  - 强烈建议将主张 `1.4` 从 **`U`** 降级/修正为 **`U / F（旧静均匀假设已失效，须重构）`**！三篇长 CoT 文献（`2606.00206` + `2610.06404` + `2505.18610`）从三个独立方向共同说明我方原 1.4 的静态均匀公式 $F_{\mathrm{ans}}\approx q_0\Phi(hL)$ 物理图像过于粗糙：（a）CoT 链长在量化下会内生膨胀 4.5× 且误差集中在高熵分叉点（`2606.00206`）；（b）跨步误差传播受输入雅可比谱范数 $\rho_t^{(T)}$ 支配，可收缩也可爆炸，且 QAT 下低比特甚至降放大（`2610.06404`）；（c）早期高精度 KV 渐进降位宽显著改变长链累积误差曲线（`2505.18610`）。
- **对方向 A 的启示**：
  - **绝佳的理论升级路径**：抛弃旧的均匀步长视界律 1.4，改建 **“高熵分叉点 Term 3 翻转 + 输入雅可比传播 + 渐进位平面 KV”** 三元长程 CoT 理论；并在我们的渐进位平面芯片/运行时中引入 **“熵触发动态升片（Entropy-Gated Bit-Plane Escalation）”**——在低熵数学执行步只读 `S=1`（4-bit）省 2× 带宽，仅在高熵分叉步（约占 10–20% 位置！）零拷贝拉入 `S=2`（8-bit）Plane 1，从而用 ~4.4 bit 等效带宽根除量化过思考！这比 `2606.00206` 的硬词表惩罚更通用（跨语言、不误伤合理纠错），也是我方 Radix-16 位平面独有的系统杀手锏。

---

### 论文 2：`2610.06404` — *Quantifying the Stability of Multi-Step Reasoning via Error Amplification*

- **元信息**：Dongyue Li, Ziniu Zhang, Minxuan Duan, Hongyang R. Zhang（Northeastern University），NeurIPS 2026（arXiv:2610.06404v1, 5 Oct 2026），共 37 页（已精读 pp. 1–37）。

#### (1) 核心问题与适用前提
- **核心问题**：研究自回归多步推理（Chain-of-Thought 与算法推理）的**稳定性（stability）**——训练期模型在 teacher-forcing 正确前缀 $z^{(t)}=[x,y^{(1)},\dots,y^{(t)}]$ 上最小化步级损失（Eq. 1, p. 3），但推理期模型只能条件于自身生成的带错前缀 $\hat z^{(t)}=[x,\hat y^{(1)},\dots,\hat y^{(t)}]$，导致最终推理损失 $L(f_W;\mathcal D)=\mathbb E_{x\sim\mathcal D}[\ell(f_W(\hat z^{(T(x)-1)}),y^{(T(x))})]$（Eq. 2, p. 3）随步数 $T$ 发生超线性乃至指数级放大。
- **适用前提**：
  - 理论主界（Lemma 3.1, p. 4）要求特征空间为连续向量空间 $\mathcal X$（文本模型下取输入 embedding 空间，输出取 softmax 概率加权期望 embedding，p. 5），$f_W$ 对输入二次可微、损失 $\ell$ 对第一参量 $C_1$-Lipschitz、输入雅可比 $C_2$-Lipschitz。
  - 收敛动力学（Theorem A.5 & Theorem 3.4, pp. 6–7, 15–33）限定于单层线性/三头非线性自注意力 Transformer、合成高斯数据 $x_j\sim\mathcal N(0,I_d)$、特定块稀疏对称共享初始化（Assumption A.1 / A.8）及连续时间梯度流（gradient flow），且二次任务需初始化在收敛盆内 $\theta_0=\alpha_0\theta^\star, \alpha_0\in[3/4,1)$。
  - 算法实验限定于有中间步骤真值监督的 SFT 场景（RL rollout 仅在 Appendix B.3 pp. 36–37 做展望）。

#### (2) 数学原理、精确公式/定理与证明深度
- **Lemma 3.1（误差放大主界，p. 4，完整证明见 Appendix A.1 pp. 13–15）**：
  定义步 $t$ 在正确前缀与自回归前缀下的预测误差 $e^{(t)}(x)=f_W(z^{(t-1)})-y^{(t)}$、$\hat e^{(t)}(x)=f_W(\hat z^{(t-1)})-y^{(t)}$，及其上界 $\varepsilon_t=\sup_x\|e^{(t)}(x)\|$、$r_t=\sup_x\|\hat e^{(t)}(x)\|$（Eq. 3）。对步间输入雅可比 $J_i^{(t)}(x)=\partial f_W(z^{(t-1)})/\partial y^{(i)}$ 递归定义路径累加放大因子：
  $$\rho_i^{(t)} = \sup_{x\in\mathcal X^*}\|J_i^{(t)}(x)\| + \sum_{k=i+1}^{t-1}\left(\sup_{x\in\mathcal X^*}\|J_k^{(t)}(x)\|\cdot \rho_i^{(k)}\right), \qquad \rho_t^{(t)}=1.$$
  由一阶泰勒展开 + $C_2$-Lipschitz 二阶余项界（Eq. 8）与归纳法（Eqs. 10–12），得到推理损失与 teacher-forced 期望损失 $L^\star(f_W;\mathcal D)$ 之差的上界（Eq. 4, p. 4）：
  $$\big|L(f_W;\mathcal D)-L^\star(f_W;\mathcal D)\big| \le C_1\sum_{t=1}^{T-1}\rho_t^{(T)}\varepsilon_t + \frac{C_1 C_2}{2}\sum_{t=2}^T \rho_t^{(T)}\left(\sum_{i=1}^{t-1} r_i\right)^2.$$
  核心洞察：总放大因子 $\sum_{i=1}^{T-1}\rho_i^{(T)}$ 决定稳定性；若步间雅可比谱范数 $>1$ 则误差随 $T$ 指数爆炸，若 $<1$ 则呈几何级数收敛。
- **线性情形（Theorem A.5, p. 17，改编自 Huang et al. [12]，证明 pp. 17–19）**：单层单头线性注意力在线性回归 $y=\theta^{\star\top}X$（$n=\Theta(d\log^5 d)$，$T=\lceil c\log d\rceil$）上，收敛后 $J=I+W_{31}^{PV}SW_{13}^{KQ}\approx I-\eta S$，在高概率事件 $\mathcal G$ 上 $\|J\|_2\le 1-\eta/2 < 1$（Eq. 23），故推理损失 $L(f_W;\mathcal D)\le O(d^{2-a}\log d)$（Eq. 25）。
- **二次情形（Lemma 3.3 & Theorem 3.4, pp. 6–7，完整证明见 Appendix A.3 pp. 19–33）**：
  - **Lemma 3.3**：构造三头非线性注意力（$\phi_1(t)=t^{\odot 3}, \phi_2(t)=\phi_3(t)=t^{\odot 2}$，Eqs. 28–29），利用 $(X^\top\theta_i+y^\top)^{\odot 2}-(X^\top\theta_i-y^\top)^{\odot 2}=4(X^\top\theta_i)\odot y^\top$ 精确实现二次损失一步梯度下降 $\theta_{i+1}=\theta_i-\frac{2\eta}{n}X\mathrm{diag}(e(\theta_i))X^\top\theta_i$。
  - **Theorem 3.4**：在 $n=\Theta(d^2\log^5 d)$、$\eta=\kappa/d$（$\kappa\in(0,1/24]$）、$\theta_0=\alpha_0\theta^\star$、$T=\lceil C\log d\rceil$ 及块稀疏权重共享初始化（Assumption A.8）下，通过符号翻转对称性证明无关块梯度期望恒为零（Lemma A.9, pp. 25–28），把动力学化约为特征值二维 ODE（Eqs. 36–37, p. 32），分两阶段（离 $(1,1)$ 远处的下界梯度 + 局部 PL 条件，pp. 32–33）证明在 $t=O(\log d+\log(1/\epsilon_0))$ 后收敛至 $J_{i-1}^{(i)}\approx I-\frac{2\eta}{n}XD(\theta_i)X^\top$（$D(\theta_i)=\mathrm{diag}(3(X^\top\theta_i)^{\odot 2}-(X^\top\theta^\star)^{\odot 2})$），满足收缩条件，从而 $L(f_W;\mathcal D)\le \epsilon_1\in(\Theta(d^{-2aC+1}\log d), 1)$。
- **证明深度评价**：Lemma 3.1 为标准递归一阶泰勒+三角不等式（严密但属最坏情况松界，见 Table 2）；Theorem 3.4 的三头二次 GD 构造与二维 ODE 收敛证明是扎实的理论扩展，但强依赖手工块稀疏初始化与三头权重绑定（Assumption A.8），离真实预训练多头 softmax Transformer 较远。

#### (3) 数值格式、编码、尺度与比特开销
- 采用标准伪量化均匀仿射 QAT（Section 4, p. 7）：
  $$Q(W^{(t)}) = \Delta \cdot \mathrm{Round}\!\left(\mathrm{Clamp}(W^{(t)}-b, W_{\min}, W_{\max})/\Delta\right)+b$$
  反向采用直通估计器（STE），复用作者前作 WinQ [19] 的量化实现。
- 考察位宽 $b\in\{1, 2, 3, 4, 32\}$ bit（无定制位平面/共享指数编码，不涉及 KV Cache 量化或硬件比特打包）。Table 5（p. 36）显示各任务最优位宽不同：Dijkstra/BFS/Cyclic/Symmetry 选 **1-bit**，DFS 选 **3-bit**，Bellman-Ford/Prim 选 **4-bit**。

#### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 1（p. 8）**：联合两项离线微调正则化手段：
  1. **CoT 长度压缩**：以采样率 $\lambda\in\{0.1, 0.2, 0.5, 1\}$ 随机均匀下采样 $T'=\lfloor \lambda T\rfloor$ 个中间步骤（消融验证随机采样略优于去首/去尾/等距采样，p. 10）；在 Dijkstra/Prim 上将 $\sum\rho_i^{(T)}$ 降低 $92\times / 181\times$（p. 7）。
  2. **QAT 隐式雅可比正则**：基于 Pseudo-Quantization Noise 模型，认为低位宽量化噪声等价于惩罚损失 Hessian 迹，从而隐式压低输入雅可比谱范数（Dijkstra/Prim 1-bit 下 $\sum\rho_i^{(T)}$ 较 FP32 分别降 $3.6\times\text{--}3.7\times$ 与 $5.8\times\text{--}5.9\times$，p. 7 & Table 3 p. 34）。
- **开销**：微调采用 LoRA（rank 16–64，AdamW lr $1\text{--}4\times 10^{-5}$，p. 9 & Table 5 p. 36）；验证期估计上界需用 JVP + 幂迭代计算输入雅可比谱范数 $\sup_x \|J_k^{(t)}(x)\|$，仅用于离线分析而非在线推理。

#### (5) 硬件/内核/系统实现
- **无定制硬件/CUDA/Triton 核**：仅基于 PyTorch + LoRA + 伪量化 QAT 训练，未报告推理延迟、吞吐或显存加速，也未做真整数内核部署。代码公开于 GitHub（p. 3）。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：Qwen-1.5B（主表）、Llama-1B、Gemma-2B（均属 1B–2B 小模型，LoRA 微调）。
- **基准**：CLRS-Text 5 个图算法（Dijkstra, Bellman-Ford, Prim, BFS, DFS；10 节点图，2000 train / 200 val / 200 test）+ LEGO 2 个符号状态追踪任务（Cyclic, Symmetry；$k=8$ 变量，2000/200/200）。
- **核心量化结果**：
  - **Table 1（p. 9，Qwen-1.5B，3 种子均值）**：7 任务平均准确率比所有基线（No CoT, SFT-CoT, Implicit CoT, Coconut, NSO）高 **+3.5%**（如 Bellman-Ford 80.3% vs Coconut 75.6% / SFT-CoT 75.3%；Cyclic 94.1% vs SFT-CoT 89.2%）；**10% 更长输入的长度外推**平均提升 **+8.2%**（如 Symmetry 59.1% vs Implicit CoT 53.6% / SFT-CoT 48.8%）。注：在 20% 更长输入上所有方法均跌破 25%（p. 9）。
  - **Table 2（p. 34，Bellman-Ford 上界紧致度）**：$T=5$ 时 Qwen-1.5B loss gap `0.83`、上界 `6.9`（ratio `8.3×`，$C_2=5.83$）；但 Llama-1B loss gap `1.84`、上界 `4.3×10^6`（ratio **`2.3×10^6×`**，$C_2=3.21\times 10^3$）；Gemma-2B loss gap `2.11`、上界 `3.2×10^5`（ratio **`1.5×10^5×`**，$C_2=1.37\times 10^3$）。
  - **Table 3（p. 34，Qwen-1.5B $T=5$ 位宽分解）**：降低 QAT 位宽单调降低 $\sum\rho_t^{(T)}$、同时升高单步误差 $\sum\varepsilon_t$：
    - Dijkstra：32-bit→1-bit，$\sum\rho: 34.4\to 9.3$（降 $3.7\times$），$\sum\varepsilon: 1.8\to 2.9$，准确率反而从 **73.1% 升至 76.2%**；
    - Prim：32-bit→1-bit，$\sum\rho: 69.8\to 11.9$（降 $5.9\times$），$\sum\varepsilon: 2.3\to 3.0$，准确率从 **62.3% 升至 66.3%**；
    - Bellman-Ford：32-bit→4-bit 准确率 **75.3%→80.3%**，但继续降到 1-bit 时 $\sum\varepsilon$ 翻倍（$1.8\to 3.6$）而 $\sum\rho$ 降幅有限（$166.7\to 143.6$），准确率跌至 **69.6%**。
  - **Table 4（p. 35，跨模型一致性）**：Llama-1B 与 Gemma-2B 上 Algorithm 1 相对 Coconut 平均降低 loss gap 58%、降低上界 77–78%，相对 SFT-CoT 降低上界 $330\times / 65\times$，方法排序与真实 loss gap 严格一致。
  - **消融（p. 10）**：去掉长度压缩掉 4.3%，去掉 QAT 掉 3.2%；QAT 噪声比随机高斯噪声（NSO）高 9%。

#### (7) 对方方案的已知局限与盲区
1. **上界跨架构极度松弛**：在 Llama-1B/Gemma-2B 上 bound-to-gap 比高达 $10^5\text{--}10^6\times$（Table 2），无法用于定量预测真实误差绝对值，仅具单调排序相关性。
2. **模型与任务规模偏小、长度极短**：全在 1B–2B 模型的短合成图/符号任务（$T\le 6$ 步验证上界，20% 长度外推即全线崩盘 $<25\%$），未在真实数学/代码长程 CoT（如 AIME/GSM8K 4K–32K tokens）与 7B–70B 模型上验证。
3. **只管 QAT 微调，不管 PTQ 与 KV Cache 量化**：其“量化反而降低误差放大”结论依赖**重新训练（QAT）改变权重使输入雅可比变平坦**；对于冻结权重直接 PTQ（我方 1.4 的核心场景），并没有改变基础模型的雅可比平坦度，反而直接增大单步误差 $\varepsilon_t$。
4. **未区分离散 token 翻转与连续期望 embedding 误差**：用 softmax 期望 embedding 近似离散自回归采样，忽略了离散 argmax/sampling 跃迁的非线性阶跃效应。

#### (8) 与我方对应方案（主张 1.4）的硬核逐维对照
- **对方领先/碾压我方之处**：
  1. **动力学机制远比我方深刻**：我方主张 1.4 提出的 $F_{\mathrm{ans}}\approx q_0\Phi(hL)$ 与“链长翻倍 +1 bit”把长程 CoT 简化成均匀/独立单步翻转的静态累积（目前标为 **U**，仅测了 GSM8K ~300-token）；而 `2610.06404` 严格证明自回归误差传播由**跨步输入雅可比谱范数乘积 $\rho_t^{(T)}$** 支配——当 $\|J\|<1$（收缩动力学）时，误差几何收敛而非必然随 $L$ 爆炸；当 $\|J\|>1$ 时，误差是指数级而非温和的高斯累积。
  2. **揭示了 QAT 与 PTQ 的方向分叉**：`2610.06404` 实测表明，在 QAT 下低比特量化通过压低输入雅可比谱范数反而能将多步准确率提高 +3.1%–+4.0%（Table 3），直接反驳了“低比特必然导致长程 CoT 视界收缩”的无条件表述。
- **我方仍有差异/潜在空间之处**：
  - 我方关注的是**已训练大模型在固定权重 PTQ + 真实离散 token 生成（GSM8K/数学题）**下的答案级翻转率与位宽换算（`2610.06404` 完全未涉足 PTQ 推理位宽缩放律，也未测真实 7B–70B 数学 CoT）。
- **本质重叠**：都在试图刻画多步 CoT 长度 $L/T$ 与量化精度/误差累积之间的定量关系。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：主张 `1.4` 维持 **`U`**，但**必须补充关键理论边界**：必须在 1.4 备注中明确区分 **PTQ 冻结权重推理** 与 **QAT 训练**，并承认我方当前静态视界律 $F_{\mathrm{ans}}\approx q_0\Phi(hL)$ 遗漏了自回归步间输入雅可比收缩/发散因子 $\rho_t^{(T)}$（`2610.06404` Lemma 3.1），在未补做 4K–32K 真实 CoT 实测及雅可比谱分析前，绝不可将其包装为普适定律。
- **对方向 A（下一代原生整数芯片与理论发文）的启示**：
  - 在下一代纯整数训练/微调（主枝 D）中，可以把“均匀整数 QAT 隐式压低输入雅可比谱范数 $\sum\rho_t^{(T)}$”作为长程推理稳定性优势的理论切入点，而非只谈内存带宽；
  - 若要挽救或重写我方长程 CoT 理论，应把 Term 3 的单步边际翻转率与 `2610.06404` 的步间雅可比传播结合（例如在真实长 CoT 上测量 token-level 输入雅可比增益 + KV 误差累积）。

---

### 论文 3：`2505.18610` — *PM-KVQ: Progressive Mixed-Precision KV Cache Quantization for Long-CoT LLMs*

- **元信息**：Tengxuan Liu, Shiyao Li, Jiayi Yang, Tianchen Zhao, Feng Zhou, Xiaohui Song, Guohao Dai, Shengen Yan, Huazhong Yang, Yu Wang（清华大学、无问芯穹 Infinigence-AI、哥伦比亚大学、OPPO、上海交大），ICLR 2026（arXiv:2505.18610v2, 11 Jul 2026），共 20 页（已精读 pp. 1–20）。

#### (1) 核心问题与适用前提
- **核心问题**：长程 CoT 推理模型（DeepSeek-R1-Distill 7B–70B、QwQ-32B，生成长达 32K–128K tokens，Table 1 显示 BS=16/32K 时 KV Cache 占 64–160 GB 远超权重）在直接套用短上下文 KV 量化方法（KIVI/MiKV/RotateKV）时精度暴跌（甚至归零），根源在于两点：（1）**大累积误差**：每解码一步即直接量化到 2-bit，浪费了生成前期的空闲显存预算，导致早期 CoT 步骤就产生累积误差；（2）**短校准分布失配**：RoPE 低频通道周期长达 54,410 tokens（DeepSeek-R1-Distill-Qwen-7B, p. 6），用 512–2K 短文本校准通道均衡因子 $\lambda_i$ 无法覆盖长上下文峰谷。
- **适用前提**：面向 Post-Training KV Cache 量化（权重维持 BF16，p. 7）、GQA/MHA + RoPE 架构（Appendix E p. 20 明确声明尚未覆盖 DeepSeek MLA 及 vLLM/SGLang 级系统集成）；要求已知目标 GPU 的 KV 显存预算 $M$ 与最大输出长度。

#### (2) 数学原理、精确公式/定理与证明深度
- **非对称均匀分组量化（Eqs. 1–2, p. 3）**：group size = 128，$X_{\mathrm{asym}} = \lfloor (X_{\mathrm{BF16}}-Z)/S_{\mathrm{asym}}\rceil$，$S_{\mathrm{asym}}=(\max(X_{\mathrm{BF16}})-Z)/(2^b-1)$，$Z=\min(X_{\mathrm{BF16}})$；保留首 128 与最近 128 tokens 为 INT16（p. 7）。
- **渐进降位宽与“等价右移”定理（Eq. 3, p. 4；Theorem D.1 完整证明见 Appendix D pp. 18–20）**：
  当内存预算填满时，将现有 KV Cache 从 $2b$-bit 逐级压缩到 $b$-bit（$16\to 8\to 4\to 2$），保持零点 $Z_b=Z_{2b}$、尺度扩大 $S_b=(2^b+1)S_{2b}$，纯整数算术公式：
  $$X_b = \Big((2^{2b}-2^b+1)(X_{2b}+2^{b-1})\Big) \gg 3b.$$
  **Theorem D.1 严格证明**（利用欧几里得除法 $X_{2b}=q(2^b+1)+r$ 分 $0\le r\le 2^{b-1}$ 与 $2^{b-1}+1\le r\le 2^b$ 两类讨论，pp. 19–20）：该纯整数乘加移位与“先反量化到 BF16 再四舍五入量化到 $b$-bit”在整数区间 $[0, 2^{2b}-1]$ 上**逐点严格等价**！
  - 对比消融（Table 4 & Fig. 2, p. 9）：Direct Right Shift（直接截断右移 $b$ 位）在 DeepSeek-LLaMA-8B AIME-2024 4-bit 上 pass@1 崩至 `12.08%`，Modified Right Shift（调尺度 $2^b S_{2b}$ 与零点偏移）为 `28.75%`，Equivalent Right Shift 达 **`38.33%`**（Voting `66.67%` 追平 16-bit 基线）。
- **基于一阶泰勒敏感度的块级整数规划显存分配（Eqs. 4–8, p. 5）**：
  定义块 $i$ 在 $b$-bit 下的敏感度 $s_{i,b} = \|G_{K_i}\odot(K_i-Q_b(K_i))\|_1 + \|G_{V_i}\odot(V_i-Q_b(V_i))\|_1$（Eq. 5），在总显存约束 $\sum_{i,b} x_{i,b}(\mathrm{Mem}(Q_b(K_i))+\mathrm{Mem}(Q_b(V_i)))\le M$ 下用整数规划（CVXPY 几秒求解）为各 Transformer 块分配最终位宽 `Fbit` $\in B$（$\{2,4\}$ 或 $\{4,8\}$）。
- **基于位置插值（Positional Interpolation）的短序列长上下文校准（Eqs. 9–12, pp. 5–6）**：
  沿用 QServe 的 K→Q 通道均衡 $P=(Q\Lambda)\cdot Q((K\Lambda^{-1})^T)$，$\lambda_i=(\max_m K_{m,i})^\alpha$（Eqs. 9–10），但在校准期将 RoPE 位置索引缩放 $m\mapsto s\cdot m$（Eq. 12，取 $s=4$ 把 2,048 tokens 映射到 8,192 有效长度），免去 $O(N^2)$ 长序列校准开销。
- **证明深度评价**：Theorem D.1 的整数等价右移证明简洁完整且极具工程价值；敏感度分配仅用一阶梯度-误差 $\ell_1$ 积启发式（无理论泛化界）；位置插值校准属工程启发（且 Table 5 显示 $s=16$ 会过冲掉点）。

#### (3) 数值格式、编码、尺度与比特开销
- **格式**：非对称无符号均匀整数 `INT16 → INT8 → INT4 → INT2`，group size = 128，每组存 FP16/BF16 的 scale $S$ 与 zero-point $Z$；首/尾各 128 residual tokens 保持 `INT16`。
- **比特开销**：最终稳态（满长度）下均匀模式为 `2-2`（7B/14B/32B/70B）或 `4-4`（LLaMA-8B），块级混合精度模式在显存有余量时为 `2/4-2/4` 或 `4/8-4/8`（Fbit 标记）。注意在序列尚未写满预算前，早期 token 以 16-bit / 8-bit 存在，等效占用的是本就闲置的预留显存槽。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线开销（Table 11, p. 18）**：512 条 RedPajama-arXiv（长 2,048 tokens）样本 + $s=4$ PI 校准 + 20 点 $\alpha\in[0,1]$ 网格搜索 + CVXPY 整数规划。较 QServe 8K 校准提速高达 **77.21%**：DeepSeek-Qwen-7B 需 13–17 min（vs QServe 52 min），32B 需 44–57 min（vs 187 min），70B 需 93–120 min（vs 408 min）；其中块敏感度+IP 占总准备时间的 22.5%–23.5%。
- **在线开销**：渐进缩位（`Equivalent Right Shift`）仅在显存达到预算上限时触发（如 4K/8K/16K 节点，最多 3 次全缓存原地乘加移位），均摊开销极低；主要速度差异来自早期步数读取更高位宽（16/8/4-bit）的带宽消耗。

#### (5) 硬件/内核/系统实现
- 基于 KIVI 官方推理引擎的 4/2-bit CUDA 核，自研补充 **16/8-bit CUDA 核**与 **bit-width shrinking CUDA 核**（Section 4.3, p. 8）。
- **A100-80G 真实吞吐（Table 3, p. 8，Fbit=2）**：
  - DeepSeek-Qwen-7B（16K/24K/32K）：16-bit（BS=18）`101.40 / 65.69 / 52.06 tok/s` → PM-KVQ（BS=110）**`424.72 / 323.48 / 269.51 tok/s`**（**`4.19×–5.18×`** 提速，比 KIVI `506.72 / 352.44 / 284.10` 仅慢 `5.1%–16.2%`）。
  - DeepSeek-Qwen-32B（16K/24K/32K）：16-bit（BS=1）`12.34 / 10.35 / 8.92 tok/s` → PM-KVQ（BS=4）**`33.74 / 32.15 / 30.81 tok/s`**（**`2.73×–3.45×`** 提速，比 KIVI `35.65 / 33.28 / 31.59` 仅慢 `2.45%–5.36%`）。
  - 总体以 `2.45%–16.18%` 的吞吐让步换取了 `10.57%–23.48%` 的相对准确率提升。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型**：DeepSeek-R1-Distill-Qwen-7B / 14B / 32B、DeepSeek-R1-Distill-LLaMA-8B / 70B、QwQ-32B（共 6 个 7B–70B 真长程 CoT 模型；精度测试用 8×A100-80G 伪量化，最大生成 **32,768 tokens**，温度 0.6，top-p 0.95）。
- **基准**：AIME-2024/2025（16 samples）、CMIMC-2024（16 samples）、LiveCodeBench 2025.01–04（4 samples）、IFEval（短输出 ~1.2K tokens，Table 6）。
- **核心量化结果（Table 2, p. 8 & 正文 p. 8）**：
  - **DeepSeek-Qwen-7B（2-bit，1×4090-24G）**：RotateKV 与 MiKV(BS=40) 全线 **0.00%** 崩溃；KIVI pass@1 跌至 `32.08 / 24.58 / 20.83 / 19.00`；PM-KVQ(BS=32, 2/4-bit) 达 **`40.21 / 28.96 / 25.83 / 24.71`**（接近 16-bit `41.04 / 30.00 / 27.29 / 26.29`，超 KIVI 高达 +8.13% pass@1、+23.34% Voting）。
  - **DeepSeek-Qwen-14B（2-bit，1×A100-40G）**：CMIMC-2024 上 16-bit `49.58%`，KIVI 暴跌至 `27.71%`（-21.87%），PM-KVQ(BS=12) 达 **`47.71%`**（仅降 1.87%，超 KIVI **+20.00%**）；AIME-2024 `67.71%` vs KIVI `48.13%`（+19.58%）。
  - **DeepSeek-Qwen-32B（2-bit，1×A100-80G）**：CMIMC-2024 `51.25%` vs KIVI `40.63%`（+10.62%）；AIME-2024 `69.17%` vs KIVI `63.96%`。
  - **QwQ-32B（2-bit，1×A100-80G）**：AIME-2024 `66.46%/67.29%` vs KIVI `61.25%`（16-bit `78.54%`，仍有 ~11% 落差）；AIME-2025 PM-KVQ `49.58%/49.79%` 反而略低于 KIVI `51.67%`（16-bit `67.71%`）。
  - **DeepSeek-LLaMA-70B（2-bit，AIME-2024）**：16-bit `69.14%`，KIVI `51.88%`，PM-KVQ **`64.79%`**（超 KIVI **+12.91%**）。
  - **对照 KVTuner（Table 8, p. 17）**：DeepSeek-Qwen-7B BS=32 下 PM-KVQ 超 KVTuner `2.71%–6.04%` pass@1（AIME-2024 `40.21%` vs `34.17%`）。
  - **响应长度分布解释（Table 12, p. 18）**：AIME-2024 上 480 条采样中 277 条（57.7%）在 16K 以内，整个解码期均处于高于 Fbit 的精度；即便超过 16K，前 16K 的早期关键推理步骤也享受到高精度保护。

#### (7) 对方方案的已知局限与盲区
1. **精度评测为伪量化、且未量化权重**：Table 2 全部基于 BF16 权重 + 伪量化 KV（p. 7）；未研究权重与 KV 同时 4-bit 量化时的交互累积误差。
2. **动态/多请求异构长度下的显存碎片与批调度未解**：其渐进缩位假设固定静态 batch 与统一显存水位；在 continuous batching / PagedAttention（vLLM）场景下，不同请求处于不同长度和位宽阶段会带来严重块管理复杂性（Appendix E 承认未接主流推理引擎）。
3. **重型模型在极限 2-bit 下仍有明显掉点**：QwQ-32B 在 AIME-2024/2025 上 2-bit PM-KVQ 仍比 16-bit 低 11–18 个百分点，且 AIME-2025 甚至略输 KIVI（49.8% vs 51.7%）。
4. **纯经验工程，无长程误差累积的解析标度律**：虽然诊断了“长 CoT 早期高精度可显著降低累积误差”，但未建立累积误差随链长 $L$ 与位宽 $b(t)$ 的数学方程。

#### (8) 与我方对应方案（主张 1.4 及交叉关联 A.4/0.2）的硬核逐维对照
- **对方碾压我方之处**：
  1. **真长程 CoT 实证规模碾压**：`2505.18610` 在 6 个 7B–70B 真长程 CoT 模型、32K 上下文、AIME/CMIMC/LiveCodeBench 上给出了完整数据与 A100-80G 真 CUDA 核 2.73–5.18× 吞吐；而我方主张 1.4 仅在 GSM8K ~300-token 上测试，4K+ 长程 CoT 至今为空白（**U**）。
  2. **揭示“非均匀时序精度”打破了均匀位宽假设**：PM-KVQ 证明在相同 KV 显存预算下，**前缀/早期步数保持高位宽再渐进缩位**远优于全程统一低位宽，这直接意味着若把长程 CoT 误差仅仅建模为“固定位宽 $b$ × 长度 $L$”，就错过了时间维度的最优精度分配。
  3. **交叉撞车我方主张 A.4（位平面进位降级）**：PM-KVQ 的 **Theorem D.1（Equivalent Right Shift）** 用纯整数乘加移位实现了 $16\to 8\to 4\to 2$ 无反量化、等价于“反量化再四舍五入重定量化”的原位降级（且 Table 4 证明直接截断右移会暴跌 26%！），与我方主张 A.4 标榜的“进位舍入而非截断的位平面降级”在核心思想与效果上高度同构（区别仅在于 PM-KVQ 是非对称无符号整字打包乘移位，我方是有符号 Radix-16 分平面进位双射）。
- **我方仍有差异/窄空间之处**：
  - 我方采用分离位平面存储（丢弃低位平面零重写高位平面，无需全缓存重打包，且支持权重+KV 统一格式）；PM-KVQ 的 `Equivalent Right Shift` 触发时需读写改写整块已存 KV 张量。
  - 我方尝试给出显式解析定律（尽管尚未在 4K+ 上验证），PM-KVQ 无解析缩放律。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：
  1. 主张 `1.4` 维持 **`U`**，且必须补充说明：`2505.18610` 已在 7B–70B / 32K 真长程 CoT 上验证 KV 累积误差并证明“前高后低渐进降位宽”可大幅缓解；我方 1.4 仅测 300-token GSM8K 且未覆盖 KV 累积误差，在未补做 4K–32K 真 CoT 实测前不具备立论基础。
  2. **联动建议修正主张 `A.4` 的窄增量描述**：当前总表把 A.4 的窄增量之一写为“进位舍入而非截断的位平面降级双射”，**必须补充引用 `2505.18610`（Theorem D.1, Equivalent Right Shift）**——因为“纯整数等价四舍五入降位宽以替代灾难性直接截断右移”已在 ICLR 2026 被完整证明并实现 CUDA 核；我方差异仅剩“平衡有符号分离位平面原位丢片 vs 非对称整字乘移位重打包”。
- **对方向 A 的启示**：
  - 长程推理芯片/系统（如 UCMC + 外置位平面 KV）应直接采纳 **“早期前缀高精度 + 满预算按位平面进位降级 + 块级敏感度混合精度”** 策略，且校准必须采用位置插值（PI）覆盖 RoPE 低频通道，否则 32K+ 长程推理必然失真。

---

## 第二部分：拉回 Fisher 几何文献（对照主张 2.3 与 2.6）

### 论文 4：`2605.17231` — *FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers*

- **元信息**：Sihan Wang, Jiayi Zhao, Qingyan Cao, Hongbo Yao, Lin Shu（华南理工大学未来技术学院），arXiv:2605.17231v3（7 Dec 2026），共 22 页（已精读 pp. 1–22）。

#### (1) 核心问题与适用前提
- **核心问题**：分析为何现有中间层激活引导方法（CAA, ActAdd, ITI, ReFT, Representation Surgery）跨层极不稳定且会严重破坏非目标语义——指出它们的隐含错误假设是**把中间层残差流当成平坦欧氏空间（$M=I$）**，而真正决定中间层微扰 $\delta h$ 对输出分布代价的度量是输出层 Softmax Fisher 度量经后续网络雅可比拉回后的**拉回 Fisher 度量（Pullback Fisher Metric）** $G = J^\top H J$。
- **适用前提**：
  - **关键作用域限制（Section 3, p. 3）**：明确限定在**用于预测下一个 token 的单一上下文位置（即末尾 token）的残差流激活** $h\in\mathbb R^d$ 上施加干预（不涉及前缀 token 或 KV Cache 路径！）；
  - 理论最优性基于二阶局部泰勒近似（Theorem 1）与反事实二元概念可分离性（Definition A.3 / Theorem 3）；
  - 实证仅覆盖 3 个动词屈折形态二元概念（第三人称单数、进行时、过去式）的单步 next-token 概率操控。

#### (2) 数学原理、精确公式/定理与证明深度
- **Theorem 1 & Proposition 1（p. 3，证明 Appendix A.2–A.3 p. 10）**：
  设层 $\ell$ 隐状态 $h\in\mathbb R^d$ 经后续层映射至末层表示 $\lambda=f(h)$，雅可比 $J=\partial\lambda/\partial h$，输出 $p_\lambda=\mathrm{softmax}(W_U\lambda)$，Softmax Fisher $H=\mathrm{Cov}_{p_\lambda}(w)=\nabla^2 A(\lambda)$。由 KL 的 Bregman 散度恒等式（Lemma A.1–A.2）：
  $$D_{\mathrm{KL}}(p_{\lambda_0}\|p_{\lambda}) = \frac{1}{2}\delta h^\top G \delta h + O(\|\delta h\|^3), \qquad G = J^\top H J \succeq 0 \quad \text{(Eq. 5 / A.8)}.$$
  $G$ 同时等于负对数似然关于激活 $h$ 的广义 Gauss–Newton 矩阵（Proposition 1）。
- **Theorem 2（局部最优引导方向，p. 4，证明 A.4 p. 10）**：
  在给定一阶概念变化约束 $q^\top\delta h=\rho$（其中拉回概念余向量 $q=J^\top\beta_W$）下，最小化 $\frac{1}{2}\delta h^\top G\delta h$ 的最小范数解为：
  $$\delta h^\star = \frac{\rho}{q^\top G^\dagger q} G^\dagger q \quad \text{(Eq. 6)}.$$
  当 $G=I$ 时退化为欧氏加法引导 $\delta h^\star=(\rho/\|q\|^2)q$。
- **Theorem 3 / Theorem A.5（非目标失真二阶最优性，pp. 4, 11）**：若概念满足可分解条件（Lemma A.4：所有反事实对共享相同配对对数几率 $(d_i-d_j)^\top\lambda=0$），则 $D_{\mathrm{KL}}(p_{\lambda_0}\|p_\lambda)=m_0 D_{\mathrm{KL}}(P_{\lambda_0}^W\|P_\lambda^W)+D_{\mathrm{KL}}^{\mathrm{off}}$（Eq. A.21），故固定一阶概念变化后最小化总 KL 即最小化非目标 KL。
- **Appendix B 层间递推与频谱结构（pp. 11–12）**：
  - **Theorem B.1**：$G^{(\ell)} = A_\ell^\top G^{(\ell+1)} A_\ell$（$A_\ell=\partial h^{(\ell+1)}/\partial h^{(\ell)}$）。
  - **Theorem B.2**：$\kappa(G^{(\ell)})\le \kappa(G^{(L)})\prod_{k=\ell}^{L-1}(\frac{1+\rho_k}{1-\rho_k})^2$（各向异性可随回拉层数几何增长）。
  - **Corollary B.5**：迹有效秩下界 $r_{\mathrm{tr}}(G^{(\ell)})\ge r_{\mathrm{tr}}(G^{(L)})\prod_{k=\ell}^{L-1}\kappa(A_k)^{-2}$。
  - **Theorem B.6 & Remark B.7**：精确核递推 $\ker G^{(\ell)}=\{v:A_\ell v\in\ker G^{(\ell+1)}\}$；**且特别指出 Pre-Norm 残差块 $A_k=I+B_k J_{\mathrm{LN}}$ 不会把 LN 核中的向量湮灭（$A_k v=v$），因此低秩集中是“数值近零空间”（Theorem B.8）而非精确核膨胀**。
- **Appendix C 欧氏偏离恒等式（Theorem C.2, p. 12）**：$\min_{c\in\mathbb R}\|G-cI\|_F/\|G\|_F = \sqrt{1-\mathrm{PR}(G)/d}$。
- **Appendix D 正则化与局部有效半径（pp. 13–14）**：
  - **Theorem D.1**（Tikhonov 偏差界）、**Proposition D.2**（尺度等变正则 $\alpha=c\lambda_{\mathrm{med}}(G)$）、**Theorem D.4**（不精确度量扰动界）；
  - **Theorem D.3（二阶临界有效半径，p. 14）**：$r_{\mathrm{KL}}=\min\{r_0, \frac{\eta_{\mathrm{KL}}m}{2C_{\mathrm{KL}}}\}$。值得注意的是，合成模型实验（Table 4, p. 14）发现实际步长超出 $r_{\mathrm{KL}}$ 高达 **82×–1183×**，但 Fisher 方向余弦仍达 `0.997–1.000`（说明 KL 数值精度半径远小于方向有效半径）。
- **Appendix I 代理度量代价比理论（pp. 18–19）**：
  - **Theorem I.1（Fisher-勾股恒等式）** 与 **Corollary I.2（平坦方向误差不可见）**：若误差 $e$ 与 $G$ 的前 $k$ 特征方向正交，则超额二阶代价 $\Delta C_G(\tilde\delta)\le \frac{1}{2}\lambda_{k+1}\|e\|^2$（Eq. I.4）。
  - **Theorem I.3–I.4 & Corollary I.5**：代理度量 $M$ 的代价比 $R_G(M;q)=1+\mathrm{Var}_w(b)/(\mathbb E_w b)^2\le (a+b)^2/(4ab)$（其中 $B=G^{1/2}M^{-1}G^{1/2}$），精准预言何时几何校正有效（各向异性强且概念分散在多个特征方向上）及何时失效（深层谱展平）。
- **证明深度评价**：数学体系非常完整自洽，从局部二阶代价、拉格朗日闭式解、层间合同递推、正则化尺度等变性、局部有效半径到代理度量代价比全部给出严格证明，且诚实报告失败边界（如深层优势收敛、GPT-2 L11 可达性低于欧氏消融、L11 相关性反号等）。

#### (3) 数值格式、编码、尺度与比特开销
- **纯浮点研究，完全不涉及低比特量化**：使用标准 PyTorch 浮点精度做激活引导、JVP/VJP 和随机化低秩分解；无整数格式或比特压缩。

#### (4) 核心算法、在线/离线开销与复杂度
- **GPT-2 Small（$d=768$）**：每步显式构造完整雅可比与 $G$（Softmax Fisher 截断 top-$K=5000$ tokens）。
- **8B 模型（$d=4096$，Appendix E pp. 14–15）**：无矩阵（matrix-free）随机化 rank-50 分解（过采样 20，共 70 维草图 $\Omega$：1 个初始目标梯度 + 20 个 $H_{K,0}$ 主特征向量拉回 + 49 个高斯列），$K=1000$ 截断 Softmax Fisher；初始构建耗 **140 次 metric-vector products**（每次 = 1 次 `torch.func.jvp` + $H_K$ 乘 + 1 次 VJP）+ 20 次 VJP；迭代引导期（$T=30$ 步）**冻结初始特征系统 $\hat G_0$**，仅每步重算 $q_t=\nabla_h P^W(h_t)$ 并用固定概念效率重构 $\delta = c_{\min}\hat q + \sqrt{1-c_{\min}^2}\delta_\perp/\|\delta_\perp\|$（Eq. E.6，$c_{\min}=0.5$）。
- **全矩阵近似误差校验（Appendix E.6, p. 15）**：20 条 Qwen3-8B L18 样本上，初始逆方向余弦中位数 `0.989`，轨迹中段（$t\le 10$）相对当前精确全度量的局部二次代价中位比为 `1.41×`。

#### (5) 硬件/内核/系统实现
- PyTorch 2.7.1 + Transformers 4.52.4，运行于 NVIDIA RTX PRO 6000 / H200（GPT-2 需 16 GB 显存，8B 需 48–80 GB 显存，Appendix E.7 p. 16）。
- **耗时**：Qwen3-8B L18 单 case（含建度量、校准、30 步轨迹与 4 目标二分定位）中位耗时约 **44 秒**；全实验总算力：GPT-2 Small 31.4 GPU-h（600 cases）、Llama-3-8B 10.8 GPU-h（450 cases）、Qwen3-8B 30.8 GPU-h（900 cases）。无定制 CUDA/Triton 内核。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与层**：GPT-2 Small（L3/6/9/11）、Llama-3-8B（L8/16/24）、Qwen3-8B（L6/18/27）。注意：**包含与我方完全相同的两个 8B 模型家族（Llama-3-8B 与 Qwen3-8B）！**
- **几何谱实测（Tables 2–3, p. 13）**：
  - GPT-2 Small（精确全谱）：相对最近标量欧氏度量偏离 `Dev.` 达 `0.978–0.996`（$>97\%$），$\kappa(G)\sim 4.9\text{--}9.5\times 10^7$，熵有效秩 $r_{\mathrm{eff}}$ 从 L11 的 `131.0 (17.1%)` 收缩到 L3 的 `18.2 (2.4%)`。
  - **Llama-3-8B（rank-50 子空间）**：L8/L16/L24 的 $\kappa(G)=1.2\times 10^4 / 4.0\times 10^3 / 3.9\times 10^3$，$r_{\mathrm{eff}}=4.25 / 5.63 / 4.45$（仅占 $d=4096$ 的 **`0.10%–0.14%`**）。
  - **Qwen3-8B（rank-50 子空间）**：L6/L18/L27 的 $\kappa(G)=1.2\times 10^5 / 1.8\times 10^4 / 2.9\times 10^3$，$r_{\mathrm{eff}}=3.15 / 4.54 / 6.07$（仅占 $d=4096$ 的 **`0.08%–0.15%`**）。
- **非目标 KL 降低（Table 1, p. 5）**：
  - GPT-2 Small（L3–L11）：相对 5 种基线中位 KL 降低 `1.42×`（CAA）至 `6.52×`（ActAdd），胜率 68.7%–93.9%；对欧氏消融 `1.30×`（胜率 80.1%）；对 Best-per-case oracle `1.25×`（63.5%）。
  - Llama-3-8B（L8, L16）：相对各基线 `2.20×–3.50×`，对欧氏消融 `1.79×`（70.3%），对 oracle `1.64×`（64.3%）。
  - Qwen3-8B（L6, L18）：相对各基线 `1.77×–3.61×`，对欧氏消融 `2.45×`（86.7%），对 oracle `1.49×`（66.9%）；目标可达率（Table 10, p. 18）达 `67.9%–75.2%` vs 欧氏消融 `22.7%–36.3%`。
- **深层边界与未拉回对照**：
  - 8B 深层（Llama L24 / Qwen L27，~75% 深度）$\kappa(G)$ 分别降 3× 与 40×，对欧氏消融的显著优势收窄至几乎消失（Table 8 p. 17：仅 1/18 与 2/18 单元格显著），但单 case 收益与谱对齐度 Spearman 相关跃升至 `0.50` / `0.62`（Table 11 p. 20）。
  - Appendix K（Tables 12–14, pp. 20–22）证明把末层 Fisher $H$ 直接不拉回地用于中间层会严重失效（8B 上目标可达率跌至 13%–37%），证明了雅可比拉回 $J^\top HJ$ 的必要性。

#### (7) 对方方案的已知局限与盲区
1. **严格单 token 视角，完全忽略前缀位置与 KV Cache**：Section 3（p. 3）只在末尾 next-token 位置做干预与拉回，对多 token 自回归中“权重扰动经前缀 KV Cache 传播到末尾 logits”的贡献完全未涉及。
2. **明确限定于局部二阶理论 + 单步小概念干预**：虽然合成实验显示方向在 $82\text{--}1183\times r_{\mathrm{KL}}$ 外仍有效，但在真实 LLM 上只测了单步动词形态概率引导，未涉足全网络/单层权重 4-bit 非局部量化扰动（$\delta h$ 同时遍布所有通道与全部前缀位置）。
3. **计算极重**：单 case 44 秒，无法直接用于在线推理或全模型逐层量化分配。

#### (8) 与我方对应方案（主张 2.3 & 2.6）的硬核逐维对照
- **对方领先我方之处**：
  - 拉回 Fisher 度量 $G^{(\ell)}=J_\ell^\top H J_\ell$、层间合同递推 $G^{(\ell)}=A_\ell^\top G^{(\ell+1)}A_\ell$、极低有效秩实测（Llama-3-8B $r_{\mathrm{eff}}\approx 4.25\text{--}5.63$、Qwen3-8B $r_{\mathrm{eff}}\approx 3.15\text{--}6.07$，与我方测得的 $r_{\mathrm{eff}}\approx 2.3\text{--}2.9$ 在完全同一量级且模型一致）、Pre-Norm 精确核分析（Remark B.7）以及正交补误差界（Corollary I.2）均已由 `2605.17231` 系统且严密地建立。
- **我方仍有真实窄增量之处（对照主张 2.3）**：
  - `2605.17231` 的拉回严格局限于**单位置（last-token）激活扰动**；我方 Exp 4 & 4B 研究的是**单层权重扰动 $\Delta W_\ell$**，发现仅算 last-token 雅可比会漏掉 `35.6%–61.9%` 的单层语义 KL，必须补齐前缀 `0..seq_len-2` 的 KV-Cache 雅可比，且前缀 KV 实测承载 `54.3%`（Qwen3-8B）/ `54.0%`（Llama-3.1-8B）的单层 Fisher 能量。这一物理机制与定量比例在 `2605.17231` 中完全不存在。
- **关于主张 2.6（`Comp-16` 泄漏 40–49%）**：
  - `2605.17231` 的 Corollary I.2（Eq. I.4）明确是在局部二阶模型 $\Delta C_G(\tilde\delta)=\frac{1}{2}e^\top Ge$ 下成立，且 Theorem D.3 明确给出了二阶 KL 数值有效半径 $r_{\mathrm{KL}}$。我方 $S=1$（4-bit）全模型量化扰动处于强非局部区，因此 `Comp-16` 泄漏 40.2%–49.2% **完全不构成对 FishBack 的证伪**，反而量化了“真实 4-bit 量化何时击穿局部低秩 Fisher 管壁”。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：
  - 主张 `2.3` 维持 **`N`**（窄诊断），并明确标注与 `2605.17231` 的边界：`2605.17231` 仅考虑 last-token 激活拉回，不涉及多位置权重扰动经前缀 KV 传播。
  - 主张 `2.6` 维持“测量成立、不构成对先驱证伪”，并补充注明 `2605.17231` 的 Corollary I.2 与 Theorem D.3 已预先界定了局部有效半径。
- **对方向 A 的启示**：在为 4-bit 量化或低秩压缩设计保护子空间时，仅靠局部一阶拉回 Fisher 的 top-$k$ 特征空间（如 rank-16）在非局部 4-bit 噪声下会漏掉近一半 KL；若要在芯片/运行时侧做“重要子空间保护”，必须验证其在真实非局部扰动半径（而非仅一阶局部切空间）下的泄漏率。

---

### 论文 5：`2609.37717` — *Predictive Geometry of Hidden Trajectories in Transformers*

- **元信息**：Timur Mudarisov, Mikhail Burtsev, Tatiana Petrova, Radu State（University of Luxembourg & London Institute for Mathematical Sciences），arXiv:2609.37717v1（29 Sep 2026），共 36 页（已精读 pp. 1–36）。

#### (1) 核心问题与适用前提
- **核心问题**：从终端 next-token 预测损失 $\phi(X_L)=D_{\mathrm{KL}}(q\|p_t(\cdot|X_L))$ 出发，通过定义逐层 loss-to-go 函数 $J_\ell(X)=\phi(\Phi_{\ell\to L}(X))$ 与低损失管 $\mathcal A_\varepsilon^\ell=\{X\in\mathcal X_t:J_\ell(X)\le\varepsilon\}$，刻画已训练 Decoder-only Pre-Norm Transformer 在**全前缀隐状态空间 $\mathcal X_t=\mathbb R^{t\times d}$** 上的局部二阶拉回 Fisher 几何，并将其转化为可测量的可观测子空间、token 级因果曲率显著性得分 $\kappa_{\ell,s}$，应用于逐层非均匀秩分配、结构化 token 更新剪枝与低秩学生蒸馏。
- **适用前提**：
  - 固定已训练 Pre-Norm Causal Decoder-only Transformer，光滑激活、LayerNorm 分母远离零；
  - 严格限定在**成功验证轨迹 $X_\ell^\star$ 附近的局部邻域**与**低损失区 $\varepsilon^\star$ 较小**（Theorem 1 & Appendix G p. 32 明确声明其局部性，非全局压缩保证）；
  - 特别注意：为让前缀隐状态扰动穿过下游注意力块，**刻意禁用 KV Cache**（Appendix B p. 16 & C.2 p. 18）。

#### (2) 数学原理、精确公式/定理与证明深度
- **Theorem 1（低损失集的局部输出几何，pp. 3–4，证明 Appendix A.2 pp. 12–14）**：
  设 $\bar\Psi_\ell = P\Psi_\ell$（$P=I-\frac{1}{|V|}\mathbf 1\mathbf 1^\top$ 去中心化），$\bar J_\ell=D\bar\Psi_\ell(X_\ell^\star)$，$F^\star=\mathrm{diag}(p^\star)-p^\star p^{\star\top}$，并假设二阶导数范数有界 $(\sum_a\|\nabla^2\Psi_{\ell,a}\|_{\mathrm{op}}^2)^{1/2}\le M_\ell$。则：
  1. **Hessian 分解（Eq. 3–4）**：$\nabla^2 J_\ell(X_\ell^\star) = \bar J_\ell^\top F^\star\bar J_\ell + R_\ell$，其中由 Pinsker 不等式得 $\|R_\ell\|_{\mathrm{op}} \le M_\ell\|p^\star-q\|_2 \le M_\ell\sqrt{2\varepsilon^\star}$。
  2. **拉回 Fisher 椭球管（Eq. 5–6）**：定义 $K_\ell = \bar J_\ell^\top F^\star \bar J_\ell$，有
     $$J_\ell(X_\ell^\star+\delta X)=J_\ell(X_\ell^\star)+\langle\nabla J_\ell(X_\ell^\star),\delta X\rangle + \frac{1}{2}\langle\delta X, K_\ell\delta X\rangle + O(\sqrt{\varepsilon^\star}\|\delta X\|^2) + O(\|\delta X\|^3).$$
     在 teacher-KL 情形 $q=p^\star$ 下（Corollary 1, p. 14），一阶梯度 $\nabla J_\ell(X_\ell^\star)=0$ 且 $\varepsilon^\star=0$，二次项精确主导。
  3. **一阶预测零空间（Eq. 7）**：$\mathcal N_\ell=\ker\bar J_\ell$ 形成局部零叶层，商空间 $\mathcal O_\ell=\mathcal X_t/\ker\bar J_\ell$ 为局部可观测空间。
- **Proposition 1（Token 级拉回显著性与因果支撑，p. 5，证明 Appendix A.3 pp. 14–15）**：
  对任意前缀 token $s\le t$，设 $P_s:\mathcal X_t\to\mathbb R^d$ 为第 $s$ 个 token 纤维的投影，$H_{\ell,s}=\bar J_\ell P_s^\top \in\mathbb R^{|V|\times d}$，定义 token 级曲率得分（Eqs. 8–9）：
  $$\kappa_{\ell,s} := \mathrm{tr}(P_s K_\ell P_s^\top) = \mathrm{tr}(H_{\ell,s}^\top F^\star H_{\ell,s}) = \|F^{\star 1/2} H_{\ell,s}\|_F^2.$$
  证明三条性质：（1）Fisher-Jacobian 恒等式；（2）因果支撑：若 $s\notin \mathrm{Anc}_{\ell:L-1}(t)$ 则 $\kappa_{\ell,s}=0$；（3）路径耦合上界（Eq. 10）：
  $$\kappa_{\ell,s}\le d\|F^\star\|_{\mathrm{op}}\|DZ_t(X_L^\star)\|_{\mathrm{op}}^2 \left(\sum_{\pi\in\Pi_{\ell:s\to t}}\prod_{(m,u\to r)\in\pi}\|G_m^{(r\leftarrow u)}\|_{\mathrm{op}}\right)^2.$$
- **Proposition 2（几何引导降维的局部损失界，p. 6，证明 Appendix A.4 p. 15）**：
  设 $\Pi_\ell^{(k)}$ 为 $K_\ell$ 前 $k$ 特征向量的正交投影，在 Theorem 1 适用邻域内，丢弃尾部分量 $\delta X_{\mathrm{tail}}=(I-\Pi_\ell^{(k)})\delta X$ 的局部二次损失界为：
  $$\frac{1}{2}\langle \delta X_{\mathrm{tail}}, K_\ell \delta X_{\mathrm{tail}}\rangle \le \frac{1}{2}\lambda_{k+1}(K_\ell)\|\delta X_{\mathrm{tail}}\|^2 \quad \text{(Eq. 11)}.$$
- **Appendix E.7（蒸馏正则的精确路径积分恒等式，pp. 25–26）**：
  沿直线 $z(t)=z_T+t\Delta z$，精确 logit KL 为 $D_{\mathrm{KL}}(p_T\|p_S)=\int_0^1 (1-t)\Delta z^\top F(p(t))\Delta z\,dt$（Eq. 43），局部拉回至隐空间即 $\frac{1}{2}\delta h_\ell^\top K_\ell^T \delta h_\ell + O(\|\delta h_\ell\|^3)$（Eq. 44）。
- **证明深度评价**：Theorem 1 与 Proposition 1–2 推导清晰严谨，且把拉回 Fisher 从单 token 推广到了**全前缀 $\mathbb R^{t\times d}$ 与因果路径图**（非常关键！）；但实验 4（蒸馏）因计算稳定性妥协，实际退化成了**无下游雅可比拉回的 readout-Fisher 代理** $g_T(h)=\mathrm{LMHead}_T(\mathrm{FinalNorm}_T(h))$（Appendix E.3 Eq. 30–32, p. 24），理论与实现脱节。

#### (3) 数值格式、编码、尺度与比特开销
- **完全不涉及低比特量化**：前向使用 BF16，曲率统计/Hutchinson/Lanczos/Rayleigh 商以 FP32 累加（Appendix B p. 16 & C.4 p. 19）；压缩形式是低秩矩阵分解（SVD/ASVD，rank 16/32/64）和 token 更新剪枝，无整数/位平面设计。

#### (4) 核心算法、在线/离线开销与复杂度
- **无矩阵曲率乘积（Algorithm 1, p. 17）**：`JVP → F*u = p*⊙u - p*⟨p*,u⟩ → VJP`（不物化 $|V|\times |V|$ 矩阵），前向禁用 FlashAttention 改用 eager/math attention 以兼容高阶自动微分（Appendix B p. 16）。
- **迹与有效秩估计（Algorithm 2, pp. 18–19）**：Hutchinson Rademacher 探针同时估计 $\mathrm{tr}(K_\ell)$ 与 $\mathrm{tr}(K_\ell^2)=\mathbb E[\|K_\ell\xi\|^2]$，算参与比有效秩 $r_{\mathrm{eff}}(K_\ell)=\mathrm{tr}(K_\ell)^2/\mathrm{tr}(K_\ell^2)$（Eq. 12, p. 7）；主特征子空间用 Lanczos 迭代。
- **离线开销极大（Table 6, p. 32）**：仅用 **32 条长度 512 的样本**，单数据集估计几何统计就需：LLaMA-3.2-1B `~0.8 GPU-h`、Qwen2.5-3B `~2.0 GPU-h`、LLaMA-2-7B / Mistral-7B `~4.0 GPU-h`、Gemma-2-9B `~6.0 GPU-h`。完全无法用于在线推理。

#### (5) 硬件/内核/系统实现
- 纯 PyTorch `torch.func.jvp`/`vjp` 原型（附示意代码 pp. 17–18），强制关闭 FlashAttention 与 KV Cache；无定制 CUDA/Triton 核，无端到端推理延迟/吞吐加速报告。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型（Table 2, p. 16）**：10 款 1B–9B 模型（SmolLM2-1.7B, LLaMA-3.2-1B, Qwen2.5-3B, Phi-3-Mini 3.8B, Mistral-7B, LLaMA-2-7B, Gemma-2B/7B, OLMo-3-7B, Gemma-2-9B）；蒸馏实验另用 3 款 sub-1B 小模型（SmolLM2-135M/360M, Qwen2.5-0.5B）。数据集：WikiText, OpenWebText, FineWeb。
- **5 组核心实验结果**：
  1. **Exp 0（局部 Taylor 验证，Fig. 4 p. 21 & Fig. 7 p. 31）**：监督 CE 由一阶项主导；Teacher-KL 二次预测在中等微扰半径有高 $R^2$，且 **Fig. 7 明确展示随着微扰半径 $\rho$ 增大，观测 KL 与二次预测 $\frac{1}{2}\alpha^2 v^\top K_\ell v$ 的 Spearman 相关度单调下降**——直接印证其理论仅在局部区有效。
  2. **Exp 1（各向异性与有效秩，Fig. 2 p. 7）**：等范数可观测方向扰动引发的 KL 比零空间方向高数个数量级；$r_{\mathrm{eff}}(K_\ell)$ 随层深递增但远小于环境维度 $d$。
  3. **Exp 2（非均匀秩分配，Fig. 3 p. 8）**：在谱尾阈值 $\tau\in\{0.05, 0.1\}$ 下，Gemma-2B、Qwen2.5-3B、SmolLM2-1.7B、OLMo-3-7B 获得正向 $\Delta\mathrm{PPL}_{\mathrm{adv}}$，但更匀质的 LLaMA/Gemma 系列收益很小。
  4. **Exp 3（Token 更新剪枝，Fig. 5 p. 23 & Fig. 6 p. 30）**：在丢弃率 $\rho\in\{0.05, 0.10, 0.20, 0.30\}$ 下，$\kappa_{\ell,s}$ 大幅优于随机剪枝，与注意力得分 / $J^\top J$ / 对角 Fisher / 梯度×激活大体打平或略有小幅优势（正文 p. 22 诚实表述预期排序为 `Fisher ≈ J^T J ≈ Attention`）。
  5. **Exp 4（低秩蒸馏，Table 1 p. 9 & Tables 3–5 pp. 27–29）**：加 readout-Fisher 几何正则后，**FKL 反而变差**（14 对胜 8，均值 $\Delta\mathrm{Geo}=-38.4$、中位 $-12.6$）；RKL 胜 9/14（均值 $+21.3$、中位 $+12.3$，但 ASVD 均值 $-1.9$）；SkewKL 胜 10/14（均值 $+59.3$、中位 $+8.6$）。且最终 PPL 高达 `324–2276`（属于严重损毁模型上的微弱修复，且未用真拉回 $K_\ell^T$）。

#### (7) 对方方案的已知局限与盲区
1. **严格局部小微扰理论**：Proposition 2 显式以“$X$ 与 $\tilde X$ 位于 Theorem 1 局部邻域”为前提，Fig. 7 亲自验证大微扰半径下相关性衰减；未研究 4-bit 权重整网量化这种非局部强扰动下的正交补泄漏。
2. **未拆分“权重扰动”中的前缀 KV 占比**：尽管定义了 token 级曲率得分 $\kappa_{\ell,s}$ 并覆盖了全部前缀 $s\le t$，但论文只把它用于 token 排序剪枝（不量化权重、也不量化 KV Cache），**既未计算 $\sum_{s<t}\kappa_{\ell,s}/\sum_{s\le t}\kappa_{\ell,s}$ 这样的前缀/末位能量占比，更未推导单层权重扰动 $\Delta W_\ell$ 经由前缀 KV Cache 与末位 token 两条路径分别贡献的 Fisher KL 比例**。
3. **计算代价高昂且蒸馏实验妥协严重**：32 条样本耗时 1–6 GPU-h；蒸馏时退回无拉回的 readout-Fisher 代理且只在 0.135B–0.5B 模型上跑出几百至上千的 PPL。

#### (8) 与我方对应方案（主张 2.3 & 2.6）的硬核逐维对照
- **极其关键的新发现（修正我方既有认知！）**：
  - 在我方之前写的 `CLAIMS_VS_PRIOR_ART.md` 中，对 2.3 只笼统写了“拉回 Fisher 几何 [2605.17231][2609.37717] 未报告此量”。**逐页精读后必须精确区分两篇先驱**：
    - `2605.17231`（FishBack）**确实只做单 token（末位）拉回**，完全没有前缀 token 维度；
    - 但 **`2609.37717`（Predictive Geometry）已经完整建立了全前缀 $\mathcal X_t=\mathbb R^{t\times d}$ 上的拉回 Fisher 算子 $K_\ell$、因果祖先支持与逐 token 曲率得分 $\kappa_{\ell,s}=\mathrm{tr}(P_s K_\ell P_s^\top)$（Proposition 1, Eqs. 8–10），并专门关闭 KV Cache 以让前缀扰动传播到目标位置！**
- **我方主张 2.3 真正站得住脚的窄增量边界**：
  - `2609.37717` 研究的是“对隐状态 $X_{\ell,s}$ 施加独立微扰时的 token 排序剪枝”，**从未研究权重量化 $\Delta W_\ell$ 的单层 Fisher 预测偏差**，也从未测量/报告“若在权重混合精度敏感度估计中只算 last-token 雅可比会遗漏 35.6%–61.9%、而前缀 token 经 KV-Cache 路径实测承载 54.0%–54.3% 的单层语义 Fisher 能量”这一现象。因此我方 2.3 依然是真实窄增量，但**绝不能把“把拉回 Fisher 推广到前缀 token”据为己有**，必须精确收敛到“**单层权重量化敏感度估计中前缀 KV 路径的 54% 能量占比诊断**”。
- **我方主张 2.6（`Comp-16` 泄漏 40–49%）对照**：
  - `2609.37717` 的 Proposition 2（Eq. 11）、Fig. 7（p. 31）和 Appendix G（p. 32）白纸黑字地声明了其“低秩正交补尾误差界”仅在局部 Taylor 邻域成立、大半径下退化。因此我方在非局部 $S=1$（4-bit）下测到 `Comp-16` 泄漏 40.2%–49.2%，**完全不证伪 `2609.37717`**，而是在量化语境下给出了其局部邻域边界之外的定量失效读数（且我方尚未在局部 $S=2$ 上补测 `Comp-16` 闭环验证）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：
  - 主张 `2.3` 维持 **`N`**，但必须把总表备注收窄修正为：“`2609.37717` 已建立全前缀 $\mathbb R^{t\times d}$ 拉回 Fisher 与 token 曲率 $\kappa_{\ell,s}$（Prop. 1），但仅用于隐状态 token 剪枝；我方窄增量为**单层权重量化 Fisher 估计中，前缀 KV 路径实测承载 54.0%–54.3% 语义能量（仅算末位漏掉 35.6%–61.9%）**，需扩模型验证。”
  - 主张 `2.6` 维持“测量成立；不构成对先驱的证伪”，建议补齐在局部 $S=2$ 下的 `Comp-16` 实测（预期泄漏极小），从而把局部（$S=2$）与非局部（$S=1$）拼成完整相变图。
- **对方向 A 的启示**：
  - 在为纯整数混合精度位宽分配（Term 2 的升级版）计算层敏感度 $\lambda_\ell$ 时，绝不能只对单个末位 token 做激活/雅可比采样——必须包含完整前缀上下文的 KV 传播路径，否则单层 $\lambda_\ell$ 会系统性低估超过一半。

---

## 第三部分：Softmax 离群、块内非线性耦合与量化文献（对照主张 2.4）

### 论文 6：`2306.12929` — *Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing*

- **元信息**：Yelysei Bondarenko, Markus Nagel, Tijmen Blankevoort（Qualcomm AI Research, Amsterdam），NeurIPS 2023（arXiv:2306.12929v2, 9 Nov 2023），共 30 页（已精读 pp. 1–30）。

#### (1) 核心问题与适用前提
- **核心问题**：追问 Transformer 为何会在固定少数通道中长出极端激活离群值（$\|x\|_\infty$ 达 `340–735`，峰度高达 `1018–3076`），导致标准逐张量静态 INT8 PTQ（W8A8）彻底崩溃（如 BERT-base PPL 从 `4.49` 炸至 `1294`，OPT-1.3B 从 `12.13` 炸至 `989.6`）。提出并验证根因假说：**离群值是注意力头在 Softmax 约束下试图执行“无操作（no-op）”或“部分更新”时的副产物**。
- **适用前提**：
  - 核心方法要求**修改注意力架构并从头预训练**（BERT 1M 步、OPT 125K 步、ViT 300 epoch；仅在 Appendix B.6 p. 19 对 OPT-1.3B 做了 4,000 步微调验证），**不能零训练直接用于现有冻结权重 LLM 的 PTQ**；
  - 评估架构均为经典 ReLU/GELU Transformer（BERT-base 109M, OPT 125M/350M/1.3B, ViT-S/16 22M），**未涉及现代 SwiGLU 门控 MLP、RMSNorm 或 7B+ 规模模型**。

#### (2) 数学原理、精确公式/定理与证明深度
- **四步离群值生成因果链（Section 3, pp. 4–5 & Fig. 4）**：
  1. 在 BERT（MNLI）中 >97% 的 FFN 输出离群值出现在 `[SEP]`、`.`、`,` 等分隔符 token（集中于 7 个隐维，主集中于 #180/#720 对应 head #3/#12，p. 3 & A.1 p. 16）；在 ViT 中 >99% 集中于 10 个维度（主为 #48/#43 对应 head #1）且对应背景无信息 patch（p. 4 & A.2 p. 16）。这些注意力头把绝大部分概率质量倾泻在低值 $V$ 的分隔符/背景 token 上，以近似实现残差流的“无更新（no-op）”。
  2. **Softmax 精确零不可达性（Eq. 2, p. 5）**：
     $$\mathrm{softmax}(x)_i = 0 \iff \exists j\ne i,\; x_j - x_i = +\infty.$$
     且对任意有限输入总有非零梯度 $\partial y_i/\partial x_j \ne 0$（footnote 5, p. 5），驱动训练期持续推大 logits 动态范围。
  3. **LayerNorm 与前层 FFN 的耦合放大（Fig. 4, p. 5）**：因为 LayerNorm 会归一化输入（无论 Post-Norm 还是 Pre-Norm），为了在 LayerNorm 之后仍保持足够大的 Softmax 输入动态范围，**前一层 FFN 输出被迫长出极大幅值的离群值**；训练越久离群值越大。
- **两项独立架构改造（Section 4, pp. 5–6）**：
  1. **Clipped Softmax（Eq. 4, p. 5）**：
     $$\mathrm{clipped\_softmax}(x;\zeta,\gamma) := \mathrm{clip}\!\big((\zeta-\gamma)\cdot\mathrm{softmax}(x)+\gamma,\,0,\,1\big), \qquad \zeta\ge 1,\;\gamma\le 0.$$
     消融证实只有下界截断 $\gamma<0$（允许有限输入输出**精确零**并截断梯度）起决定性作用，$\zeta>1$ 无效（Table 1 p. 7 & Table 8 p. 19）；推荐随序列长度缩放 $\gamma=-\alpha/T, \alpha\in[2,4]$（Section 5.2, p. 8）。
  2. **Gated Attention（Eqs. 5–7, p. 6）**：
     $$\mathrm{Gated\_attention}(x) := \mathrm{sigmoid}(G(x)) \odot \mathrm{softmax}\!\left(\frac{Q(x)K(x)^\top}{\sqrt{d_{\mathrm{head}}}}\right)V(x),$$
     每个头独立配一个轻量线性门控 $G_i:\mathbb R^{d_{\mathrm{head}}}\to\mathbb R$（每层仅增 $n_{\mathrm{heads}}(d_{\mathrm{head}}+1)\sim d_{\mathrm{model}}$ 参数，BERT-base 仅占 `<0.009%`，Table 4 p. 17），使头无需借道极端 Softmax 即可直接关闭残差更新。
- **证明深度评价**：无形式化数学定理或微扰展开证明；机制洞察犀利、可视化证据充分（Figs. 1–3, 8, 10–17），但对“为什么 Clipped Softmax 在 OPT 上完全失效甚至让峰度暴增至 `19,728`”（Section 5.4, p. 9）坦言**目前无解释**。

#### (3) 数值格式、编码、尺度与比特开销
- 均匀仿射模拟量化（Eq. 1, p. 2）：权重对称量化（min-max 或 OPT 用 MSE），激活非对称静态范围（16 batch 动量 0.9 running min-max，OPT 用 99.999% 百分位，Appendix C.4 p. 21）；全部权重与输入/输出激活（除 BERT/OPT 末层线性层）量化至 **W8A8**（Appendix B.7 Table 10 p. 20 在 BERT 上额外测了 W6A8 / W4A8 / W6A6 MSE）。不涉及 4-bit 激活、KV Cache 或位平面/共享指数编码。

#### (4) 核心算法、在线/离线开销与复杂度
- **训练期时间开销（Table 11, p. 22，A100 GPU 小时）**：
  - BERT：Vanilla `92.8h` → Clipped Softmax `93.6h`（+0.9%），Linear Gated Attention `97.7h`（+5.3%），MLP Gated `119.1h`（+28.3%）；
  - OPT-125M：Vanilla `53.6h` → CS `54.4h`（+1.5%），Linear GA `55.7h`（+3.9%）；
  - ViT-S/16：Vanilla `101.8h` → CS `104.0h`（+2.2%），Linear GA `110.8h`（+8.8%）。
  - 全研究总计消耗 ~1,400 A100 GPU 天（主结果 ~320 GPU 天，p. 22）。
- **推理期额外开销**：Clipped Softmax 仅增线性缩放截断；Linear Gated Attention 每层仅增 $O(T\cdot d_{\mathrm{model}})$ 标量门控乘。

#### (5) 硬件/内核/系统实现
- 全程在 PyTorch + HuggingFace Accelerate / timm 中做 **FP16/FP32 伪量化模拟**（Section 2 p. 2 & C.1–C.4 pp. 20–21）；**无任何真 INT8/INT4 CUDA/Triton 内核、无实机延迟或吞吐测试**。代码开源于 Qualcomm GitHub（p. 1）。

#### (6) 实验规模、模型、基准与精确量化结果
- **主表结果（Table 2 p. 9；扩展表 Tables 5–7 pp. 17–18）**：
  - **BERT-base（109M，Wiki MLM PPL↓）**：Vanilla FP16 `4.49` / $\|x\|_\infty=735$ / Kurt `3076` / W8A8 **`1294±1046`** → Clipped Softmax（$\gamma=-0.025$）FP16 `4.39` / $\|x\|_\infty=21.5$ / Kurt `80` / W8A8 **`4.52±0.01`**；Gated Attention（MLP $n_{\mathrm{hid}}=4$）FP16 `4.45` / $\|x\|_\infty=39.2$ / Kurt `201` / W8A8 **`4.65±0.04`**。
  - **OPT-125M（Wiki CLM PPL↓）**：Vanilla FP16 `15.84` / $\|x\|_\infty=340$ / Kurt `1778` / W8A8 `21.18` → **Gated Attention（+LN $\gamma$ wd）** FP16 `15.55` / $\|x\|_\infty=8.7$ / Kurt `18.9` / W8A8 **`16.02±0.07`**；但 **Clipped Softmax 失败**：FP16 `16.29` / Kurt 飙升至 **`19,728±7480`** / W8A8 恶化至 **`37.20±2.40`**（$\gamma=-1/512$ 甚至炸至 `185.23`，Table 6 p. 18）。
  - **ViT-S/16（22M，ImageNet-1K Top-1 Acc↑）**：Vanilla FP32 `80.75%` / $\|x\|_\infty=359$ / Kurt `1018` / W8A8 `69.24%` → 加 Patch-Emb LN + CS/GA 后 W8A8 达 **`79.77%` / `79.82%`**（距 FP32 `<1.2%`）。
- **较大 OPT 缩放（Table 3, p. 9）**：
  - OPT-350M：Vanilla W8A8 `37.52` → GA **`14.42`**（FP16 `13.01`，$\|x\|_\infty: 253\to 65.4$）；
  - OPT-1.3B：Vanilla W8A8 **`989.6`** → GA **`29.95`**（FP16 `12.21`，$\|x\|_\infty: 428\to 67.2$，仍有较大掉点）。
- **微调验证（Table 9, p. 19，OPT-1.3B 4,000 步）**：Gated Attention + FFN 激活正则将 $\|x\|_\infty$ 从 `79.3` 压至 `50.9`、Kurt 从 `2086` 压至 `665`，但**未汇报微调后的 W8A8 PPL**。
- **更低位宽（Table 10, p. 20，BERT-base）**：W4A8 MSE Vanilla `6.52` → CS `4.90` / GA `5.02`；W6A6 MSE Vanilla `42.8` → CS `6.64` / GA `5.90`（未测 W4A4 或 4-bit LLM）。

#### (7) 对方方案的已知局限与盲区
1. **模型规模止步 1.3B 且 OPT-1.3B 的 W8A8 仍严重掉点**：OPT-1.3B 加 GA 后 W8A8 PPL 仍高达 `29.95`（FP16 为 `12.21`），远未实现无损；且完全未测现代 7B–70B SwiGLU + RoPE + RMSNorm 架构。
2. **Clipped Softmax 在自回归因果语言模型（OPT）上神秘失效**：作者无法解释为何在双向 BERT/ViT 上大获全胜的 Clipped Softmax 在因果 OPT 上导致峰度暴涨 10×。
3. **只管“预训练期激活离群值的静态成因”，不管“推理期 4-bit 权重量化下 Attention 与 SwiGLU 的非线性交互放大”**：论文甚至不包含 SwiGLU 门控层，也从未在固定权重 4-bit 量化下做“单独量化 Attn vs 单独量化 MLP vs 全模型量化”的超可加拆解或冻阀门因果消融。

#### (8) 与我方对应方案（主张 2.4）的硬核逐维对照
- **对方领先我方之处**：
  - `2306.12929` 给出了从第一性原理（Softmax 精确零不可达 + LayerNorm 归一化 + 残差 no-op 需求）解释**预训练期 FFN→Attention 离群值涌现**的经典机制，并提出了两种可直接改写架构预训练的解决方案（Clipped Softmax 与 Gated Attention），经 1,400 GPU-day 预训练实证。
- **我方仍有真实窄增量之处（对照主张 2.4）**：
  - **机制层面完全不同**：`2306.12929` 解释的是**FP16 预训练动态中** Softmax 催生静态激活离群值（进而拖垮 W8A8 激活量化）；我方主张 2.4（Exp 4C）测的是**已训练 8B 现代 SwiGLU 模型（Qwen3-8B / Llama-3.1-8B）在统一 4-bit 权重量化（$S=1$，激活仍高精度）下**：（a）`Attn-Only` 与 `MLP-Only` 拆分可加性剧烈崩塌（Qwen3 最高差 `85.9×`、Llama 最大 `3.29×`）；（b）冻结 Attention Softmax 权重 $A_{ij}$ 消掉 `88.8% / 77.5%` 的 KL，冻结 SwiGLU 门控消掉 `94.4% / 90.4%` 的 KL。两者一是“预训练期离群值形成”，一是“推理期 4-bit 权重扰动的双非线性阀门超可加放大”，**并无实质重叠**。
- **我方明显短板**：我方 Exp 4C 仅在 **2 个模型 × 8 道题**上测得（样本量极小！），且尚未完成交叉中介检验（冻 $A_{ij}$ 后 SwiGLU 门控偏移是否下降及反向检验），因此还不能宣称证成双向正反馈闭环。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：主张 `2.4` 维持 **`N`**（窄测量；“正反馈环”未证），但可在备注中更精准地界定：`2306.12929` 研究的是预训练期 Softmax no-op 催生 FFN 激活离群值（非 SwiGLU，非 4-bit 权重超可加），与我方推理期双阀门（$A_{ij}$ + SwiGLU gate）超可加消融机制不同；我方当前最迫切缺口是把 8 题扩充至 128–512 题并补做双向交叉中介实验。
- **对方向 A 的启示**：
  - **直接赋能 UCMC（下一代原生整数架构，主张 5.4/5.7）**：`2306.12929` 证明了传统 Softmax 无法输出精确零是 Transformer 离群值的结构性病灶——而我方的有限支集核（Quad-Inner / sparsemax 类）天然支持精确零，配合轻量整数 Gated Attention（`sigmoid` 可由整数 PWL 替代）正好构成面向原生整数芯片的“从根部无离群值架构（outlier-free native integer Transformer）”理论依据！

---

### 论文 7：`2312.07950` — *CBQ: Cross-Block Quantization for Large Language Models*

- **元信息**：Xin Ding, Xiaoyu Liu, Zhijun Tu, Yun Zhang, Wei Li, Jie Hu, Hanting Chen, Yehui Tang, Zhiwei Xiong, Baoqun Yin, Yunhe Wang（中国科学技术大学、华为诺亚方舟实验室、香港科技大学（广州）），ICLR 2025（arXiv:2312.07950v5, 25 Feb 2025），共 20 页（已精读 pp. 1–20）。

#### (1) 核心问题与适用前提
- **核心问题**：解释并解决超低比特 PTQ（W2A16、W4A4、W4A8）在大型 LLM 上精度剧烈退化的问题。指出核心瓶颈在于传统 PTQ 仅按单层（GPTQ）或单块（BRECQ/OmniQuant/QLLM）独立优化，忽略了**随着位宽降低与模型规模扩大而急剧增强的层内（intra-layer）与跨块（inter-layer / cross-block）二阶 Hessian 依赖**，以及同时存在于权重与激活中的非高斯离群值。
- **适用前提**：面向离线梯度重建类 PTQ（需 128 条 2048-token C4 校准样本、单卡 21–39 GB 显存及数小时优化时间，如 LLaMA-65B W4A16 需 4.3 GPU-h）；采用逐通道权重量化 + 逐 token 激活量化；实验覆盖 OPT（1.3B–66B）与 LLaMA1/2（7B–65B）的稠密架构，未涉及 MoE、KV Cache 量化或真硬件低比特内核加速。

#### (2) 数学原理、精确公式/定理与证明深度
- **二阶 Taylor 展开与非对角 Hessian 耦合诊断（Section 2, Eqs. 1–3, pp. 2–3 & Fig. 1）**：
  $$\mathbb E[L(M+\varepsilon)-L(M)] \approx \varepsilon^\top g^{(M)} + \frac{1}{2}\varepsilon^\top H^{(M)}\varepsilon, \qquad H^{(M)}_{ij}=\frac{\partial^2 L}{\partial M_i\partial M_j}.$$
  当位宽降低时 $\|\varepsilon\|^2$ 增大，非对角项（$i\ne j$）不可忽略：在单层内体现为权重间层内依赖，跨全模型体现为层间/跨块依赖（尤其相邻块最强）。Fig. 1（p. 3）在 LLaMA-7B 上对比 4-bit 与 2-bit 可视化证实：（a）单层权重 Hessian 非对角元在 2-bit 显著增强；（b）32 层 scale Hessian 沿对角带状出现强烈跨层耦合；（c）前两个 Transformer 块平均 scale 的二维联合损失面在 2-bit 下呈强烈非可分耦合谷底。
- **Cross-Block Dependency（CBD）重叠滑动窗口重建（Section 3.1, Eqs. 4–7, pp. 3–4）**：
  在含 $k-i+1$ 个相邻块（默认 2 块，窗口重叠 `overlap = 1`，消融扩展至 4 块/8 块）的滑动窗口内联合优化权重/激活步长 $S_W, S_X$ 与补偿矩阵 $\Delta_W$，重建目标融合隐藏态 $L_2$ 与 softmax 后 KL 散度（Eq. 7, p. 4）：
  $$E(h_1, h_2) = \|h_1 - h_2\|_2 + D_{\mathrm{KL}}\big(\sigma(h_1), \sigma(h_2)\big).$$
  Table 5（p. 15）验证 $L_2$+KLD 组合（C4 `13.29` / Wiki `10.63`）优于单独 $L_2$（`13.82 / 11.13`）或单独 KLD（`13.84 / 11.12`）。
- **LoRA-Rounding 层内自适应舍入补偿（Section 3.2, Eqs. 8–12, p. 5）**：
  为解决 AdaRound 在十亿级 LLM 上优化全尺寸矩阵 $V\in\mathbb R^{d\times k}$ 难以收敛且爆显存的问题，将整流 sigmoid 舍入变量低秩分解为 $V=A_1A_2$（$A_1\in\mathbb R^{d\times r}, A_2\in\mathbb R^{r\times k}$，默认秩 **$r=5$**，参数量从 $dk$ 降至 $(d+k)r$），仅对窗口重叠尾块 $j=k+1-\text{overlap}$ 优化并加退火二值化正则 $L_{\mathrm{com}}=\sum_{i,j}(1-|2\Delta W(i,j)-1|^\beta)$，后期硬舍入 $\Delta W=\lfloor\Delta W\rceil\in\{0,1\}$ 从而**推理期零额外开销**（直接折叠进整数权重）。Table 12（p. 18）显示 $r=5$ 最优，$r\ge 6$ 因过参数化反降。
- **Coarse-to-Fine Pre-processing（CFP）非参数离群值检测（Section 3.4 & Algorithm 1, pp. 5–6, 17, 20）**：
  放弃高斯 $3\sigma$ 假设，第一阶段用箱线图四分位距 $T=Q_3+\lambda_1\mathrm{IQR}$（$\lambda_1=1.5$）粗筛候选集 $O$；第二阶段遍历切分点最大化类间距离减类内方差 $M=(\min(O_{\mathrm{outlier}})-\max(O_{\mathrm{reserved}}))^2 - \lambda_2\mathrm{Var}(O_{\mathrm{reserved}})$（$\lambda_2=1.0$）。**权重离群值直接截断，激活离群值按通道等价缩放** $s_i=\sqrt{\max(|X_i|)/\max(O^*)}$（Eq. 14, p. 6）。
- **证明深度评价**：无新数学定理（Eqs. 1–3 为标准二阶 Taylor 动机陈述，Appendix F 仅引用 Massart 2005 箱线图统计原则）；核心贡献是面向超低比特 LLM PTQ 的系统级启发式优化框架（CBD + LoRA-Rounding + CFP），但需注意 Algorithm 1 第 8 行初始化 `M* = INF` 而第 15 行写 `if M > M*` 存在明显排版笔误（应为 `-INF`）。

#### (3) 数值格式、编码、尺度与比特开销
- 标准均匀量化：per-channel 权重量化 + per-token 激活量化（Section 5.1, p. 7），覆盖 `W4A16`, `W3A16`, `W2A16`, `W4A8`, `W6A6`, `W4A4`。
- **注意 `CBQ*` 混合精度标注（Table 1 p. 8）**：表中大幅领先的 `CBQ*`（2-bit 接近无损）**并非纯 W2A16**，而是将首、尾两个 Transformer 块的 `FC2` 层保留在 **4-bit**。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线开销（Tables 3b/3c/9/11, pp. 9, 17–18）**：128 条 2048-token C4 样本，默认 2 块窗口、重叠 1、每窗口 3 epoch、batch=1 单卡优化；LoRA-Rounding（$r=5$）将 LLaMA-7B 显存从全量 AdaRound 的 `27.73 GB` 降至 `21.01 GB`（Table 3b）；W4A16 量化总耗时比 OmniQuant 快约 2×（Table 11 p. 18：LLaMA-7B `0.9h` vs `1.1h`，13B `1.45h` vs `2.2h`，30B `2.1h` vs `4.5h`，65B `4.3h` vs `8.9h`）；W2A16 扩展至 4 块重叠 3 需 `39 GB` 显存、`2.60h`（Table 9 p. 17）。
- **在线开销**：所有缩放因子折叠入相邻层、LoRA-Rounding 二值化为 `{0,1}` 折叠入量化整数权重，因此推理期相比标准 per-channel/per-token 量化无额外算子。

#### (5) 硬件/内核/系统实现
- 致谢提及 MindSpore / CANN / 昇腾 Ascend AI Processor（p. 10），但全文**未汇报任何真实硬件推理延迟、吞吐（tok/s）或定制 INT4/INT2 CUDA/Ascend 内核实现**，全部精度结果基于伪量化评估。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型**：OPT-1.3B / 2.7B / 6.7B / 13B / 30B / 66B、LLaMA1-7B / 13B / 30B / 65B、LLaMA2-7B。
- **基准**：WikiText-2 & C4 困惑度（Table 2 p. 9, Table 6 p. 16, Table 13 p. 19）+ 6 项零样本任务（PIQA, HellaSwag, ARC-C, ARC-E, Mutual, Ethics，Table 1 p. 8）。
- **核心量化结果**：
  - **W4A4（Table 1–2, pp. 8–9）**：
    - LLaMA1-30B：C4/Wiki FP `5.98/4.10` → OmniQuant `12.49/10.33`、QLLM `11.51/8.37` → CBQ **`9.73/7.96`**；零样本 PIQA/HellaSwag/ARC-C 从 OmniQuant `71.21/64.65/34.47` 升至 **`76.33/72.74/42.92`**；
    - LLaMA1-65B：C4/Wiki FP `5.62/3.53` → OmniQuant `11.28/9.17`、QLLM `8.89/6.87` → CBQ **`7.52/5.89`**；HellaSwag 从 `66.81` 升至 **`76.65`**（+9.84%）；
    - LLaMA2-7B（Table 6 p. 16）：W4A4 C4/Wiki FP `6.97/5.47` → OmniQuant `18.39/14.61`、QLLM `13.26/11.75` → CBQ **`12.56/11.32`**（仍距 FP 很远！）。
  - **W2A16（Table 1–2）**：纯 2-bit LLaMA1-65B C4/Wiki `7.42/5.25`（vs OmniQuant `7.78/6.01`，GPTQ 彻底崩溃 `8.8e3/1.1e4`）；首尾 FC2 留 4-bit 的 `CBQ*` 逼近无损（`5.73/3.73` vs FP `5.62/3.53`）。
  - **CBD 窗口缩放消融（Table 7 p. 16，LLaMA-7B W4A4）**：单块（1, 0）`14.57/11.98` → 2 块无重叠 `14.23/11.35` → 2 块重叠 1 `13.29/10.63` → 4 块重叠 3 `12.32/9.45` → **8 块重叠 7 `11.86/8.96`**（C4 降 2.71、Wiki 降 3.02！清晰量化了跨块依赖的持续收益）。
  - **CFP 消融（Table 3a p. 9，LLaMA-7B W4A4）**：无离群值预处理 PPL 崩溃至 `1082.68/1128.33`，SmoothQuant `33.21/25.26`，CFP-Weight+Act 单独压到 `21.98/17.95`，叠加 CBQ 重建达 `13.29/10.63`。

#### (7) 对方方案的已知局限与盲区
1. **未与 2024 旋转类 SOTA（QuaRot / SpinQuant / FlatQuant）对比，且 W4A4 绝对质量落后**：在 LLaMA2-7B W4A4 上 CBQ 的 WikiText-2 PPL 仍高达 `11.32`（FP 为 `5.47`），即使开到 8 块重叠 7 在 LLaMA-7B 上也仅 `8.96`（远远落后于基于 Hadamard 旋转的 QuaRot/FlatQuant）。
2. **未解耦 Transformer 块内的 Attention Softmax 与 SwiGLU 门控交互**：CBQ 仅在“块与块之间（inter-block）”及“单层权重矩阵内部（intra-layer）”两个粒度上泛泛谈论 Hessian 非对角元，**完全没有拆分同一模型内 `Attn-Only` vs `MLP-Only` 的超可加倍率，也没有做冻结 Softmax 权重 $A_{ij}$ 或 SwiGLU 门控的因果阀门消融**。
3. **仅测旧一代架构（OPT / LLaMA1 / LLaMA2-7B）且无真推理核**：未测 Llama-3/Qwen3 及长 CoT 推理任务，且完全没有硬件速度验证。

#### (8) 与我方对应方案（主张 2.4）的硬核逐维对照
- **对方领先/碾压我方之处**：
  1. **实验模型规模与下游基准完整度碾压**：CBQ 实测至 65B/66B 参数、覆盖 6 项零样本任务与 2 项 PPL 基准、并提供完整的 1→2→4→8 块跨块依赖消融曲线（Table 7）及可落地的 PTQ 补偿算法（4.3h 量化 65B）；我方主张 2.4 目前仅停留在 2 个 8B 模型 × 8 道题的纯现象诊断，既无大规模基准验证，也无配套消除超可加耦合的算法。
- **我方仍有真实窄增量之处（对照主张 2.4）**：
  - CBQ 诊断的是“块间 scale/输出依赖”与“层内权重舍入依赖”；我方 Exp 4C 直接把强 4-bit（$S=1$）扰动下的超可加崩溃定位到**块内两大非线性门控阀门——Attention Softmax 权重 $A_{ij}$ 与 SwiGLU 门控**，测得单独量化 `Attn-Only` 与 `MLP-Only` 之和严重低估全模型 KL（Qwen3 最高差 `85.9×`、Llama 最大 `3.29×`），且在全模型量化时冻结 $A_{ij}$ 消掉 `88.8% / 77.5%` KL、冻结 SwiGLU 门控消掉 `94.4% / 90.4%` KL。这种**子模块因果阀门消融**在 CBQ（及 BRECQ）中均不存在。
- **本质重叠**：两者共同指认了“进入 4-bit/2-bit 强扰动区后，单层/单块可加线性近似彻底失效，必须正视跨模块二阶/高阶非线性耦合”。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：主张 `2.4` 维持 **`N`**（窄测量；“正反馈环”未证），且在总表备注中明确标注**样本量极窄（2 模型 × 8 题）**及与 `2312.07950` 的分界（CBQ 刻画相邻块间 scale/输出耦合与层内舍入耦合；我方刻画同网内 Attention Softmax 与 SwiGLU 门控双阀门的超可加消融）。
- **对方向 A 的启示**：
  - **直接补齐我方 Paper 2 与位平面算法的短板**：Exp 4C 暴露了 $S=1$（4-bit）下 SwiGLU 门控与 Attention Softmax 承受了 77%–94% 的 KL——这提示我们在纯整数渐进位平面（Radix-16 + `E8M0`）混合精度策略中，不仅要按整层分配位宽，更应该**优先为控制 Attention Softmax 权重的 `Q/K` 投影与控制 SwiGLU 门控的 `gate_proj` 保留 `S=2`（8-bit）或采用 CBQ 式的跨块联合校准**，以最小带宽代价切断双阀门非线性放大！

---

## 第四部分：全单元横向对比总表（我方方案 + 7 篇先驱文献 × 核心维度）

| 方案 / 文献 | 对应我方主张 | 核心问题与机制焦点 | 数学定理与证明深度 | 数值格式 / 量化设置 | 在线/离线算法与开销 | 硬件内核与真实加速 | 实验规模与关键量化结果 | 已知局限与盲区 | 对我方判定的最终影响 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **我方 1.4（旧版 CoT 视界律）** | `1.4` | 静态长程 CoT 翻转 $F_{\mathrm{ans}}\approx q_0\Phi(hL)$，“链长翻倍 +1 bit” | 启发式均匀步累积外推（无跨步雅可比与高熵异质性） | 平衡 Radix-16 位平面 + `E8M0` + `H128`（PTQ） | 离线 Fisher 分配；零拷贝动态增减片 | 有 CUDA-Graph / MK 0-FP 核，但未在长 CoT 上测 | 仅 GSM8K ~300-token；**4K+ 长 CoT 未测** | 假定链长外生、步骤均匀，缺 KV 累积与高熵机制 | **建议修正为 `U / F`（旧假设失效，须结合 Term 3 + 高熵分叉重构）** |
| **我方 2.3 / 2.4 / 2.6（Paper 2 诊断）** | `2.3`, `2.4`, `2.6` | Exp 4–4D：单层权重前缀 KV 54% Fisher 能量；$S=1$ Attn+MLP 超可加与冻阀门；$S=1$ `Comp-16` 泄漏 40–49% | 记账恒等式 + 实测因果消融（三阶 $\mathbf B_{AM}$ 实用性弱已标 **F**） | 平衡 Radix-16 $S=1$（4-bit）/$S=2$（8-bit）权重 + FP32 诊断 | 离线 JVP/VJP（Exp 4–4F）；无配套低比特补偿算法 | 诊断在 H20 FP32 上跑（非推理加速核） | 仅 Qwen3-8B & Llama-3.1-8B（Exp 4C 仅 8 题）；54.3%/54.0% KV 能量；85.9×/3.29× 超可加；冻阀门消 77–94% KL | 2.3 仅 2 模型；2.4 仅 8 题且未证双向闭环；2.6 未补局部 $S=2$ 对照 | `2.3` 维持 **`N`**（收窄口径避开 `2609.37717`）；`2.4` 维持 **`N`**（注明样本小）；`2.6` 维持“不证伪先驱” |
| **`2606.00206`**（Meta, 2026） | `1.4`（联动 `1.3`） | PTQ 放大推理模型**过思考**（高达 52% 失败已算对答案却推翻），CoT 暴涨 4.5×；高熵位 KL 相关 $\rho=0.92$ | 无闭合定理；强实证因果链（4 词表 + 正负 $\lambda$ + GPT-5 裁判） | GPTQ/AWQ W3/W4 ($g=128$)；FlatQuant W4A4KV4 / W8A8KV8 | 推理期 50 词固定 logit 减法 $\lambda$，**零算力开销** | 标准引擎原生支持，无自研内核，报 token 长度 | 5 模型（1.5B–32B）× 5 基准（高达 38.8K tok）；CoT 降 12–23%，过思考错降 58%，AWQ 3-bit MATH +14.2% | 静态英文词表可能压制合理纠错；3-bit 仍难恢复至 BF16；缺定量公式 | **直接颠覆我方 1.4 的静态均匀假设**；可用我方 1.3 Term 3 补其定量缺口 |
| **`2610.06404`**（NEU, NeurIPS 2026） | `1.4` | 自回归多步推理误差放大由跨步输入雅可比谱乘积 $\rho_t^{(T)}$ 支配；长度压缩 + QAT 压低 $\sum\rho$ | **严密**：Lemma 3.1 递归主界、Thm A.5（线性）、Lemma 3.3 & Thm 3.4（三头二次 GD ODE 收敛） | 伪量化均匀仿射 QAT（1/2/3/4/32-bit + STE + LoRA） | 离线 CoT 随机下采样 + QAT 微调（Algorithm 1） | 纯 PyTorch 伪量化，无定制核/延迟报告 | Qwen-1.5B, Llama-1B, Gemma-2B × 7 图/符号任务；均值 +3.5%，10% 长度外推 +8.2%；1-bit QAT 在 Dijkstra/Prim 反超 FP32 +3–4% | Llama/Gemma 上界松弛 $10^5\text{--}10^6\times$；仅 1–2B 短合成任务（20% 外推 <25%）；仅 QAT 非 PTQ | **揭示我方 1.4 缺失步间雅可比动力学与 PTQ/QAT 方向分叉** |
| **`2505.18610`**（PM-KVQ, Tsinghua, ICLR 2026） | `1.4`（联动 `A.4`） | 长 CoT（32K）KV 量化失败源于早期累积误差与 RoPE 低频短校准失配；渐进缩位 + 块 IP + PI 校准 | **Thm D.1** 严格证明纯整数 `Equivalent Right Shift` 与反量化再四舍五入等价；一阶敏感度 IP | 非对称均匀 KV `16→8→4→2`（$g=128$），首尾 128 tok INT16，权重 BF16 | 离线 PI ($s=4$) 校准快 77%（13–120 min）；在线满预算触发纯整数缩位 | KIVI 引擎 + 自研 16/8-bit & 缩位 CUDA 核；A100-80G 吞吐 **2.73–5.18×** | 6 模型（7B–70B，32K）× AIME/CMIMC/LCB；2-bit 超 KIVI 10.6–20.0%，70B AIME 64.8% vs 51.9% | 精度评测为伪量化且权重未量化；未接入 PagedAttention/vLLM 动态批；QwQ-32B 2-bit 仍掉 11–18% | 确认 `1.4` 严重缺 32K 实证；**联动收窄 `A.4`（Thm D.1 已覆盖纯整数等价舍入降位宽）** |
| **`2605.17231`**（FishBack, SCUT, 2026） | `2.3`, `2.6` | 中间层激活引导须用拉回 Fisher $G=J^\top HJ$ 替代欧氏度量；**严格限定末尾单 token 位置** | **极严密**：Thm 1–3, B.1–B.8（含 Pre-Norm 核）, C.2, D.1–D.4（有效半径 $r_{\mathrm{KL}}$）, I.1–I.5（正交补界与代价比） | 纯浮点研究，不涉及量化 | 8B 无矩阵 rank-50 随机 SVD（140 次 JVP/VJP），冻结 $\hat G_0$ | PyTorch `torch.func`，无自研核；Qwen3-8B 单 case ~44s（48–80 GB） | GPT-2, Llama-3-8B, Qwen3-8B；8B $r_{\mathrm{eff}}\approx 3.15\text{--}6.07$；非目标 KL 降 `1.30×–6.52×` | 仅单 token 激活引导，无前缀 KV 路径；仅 3 个动词形态任务；极慢 | 支撑 `2.3` 为真窄增量（无前缀 KV）；确认 `2.6` 不构成证伪（Thm D.3 / Cor I.2 已界定局部域） |
| **`2609.37717`**（Predictive Geometry, Lux/LIMS, 2026） | `2.3`, `2.6` | **全前缀 $\mathbb R^{t\times d}$** 拉回 Fisher $K_\ell$、因果祖先与 token 曲率 $\kappa_{\ell,s}$（禁用 KV Cache），用于秩分配/token 剪枝/蒸馏 | **严密**：Thm 1（Pinsker 余项）, Prop 1（$\kappa_{\ell,s}$ 因果路径界）, Prop 2（局部尾特征界） | BF16 前向 + FP32 曲率估计；低秩 SVD/ASVD 与 token 剪枝，不涉及量化 | Hutchinson/Lanczos 无矩阵 JVP/VJP；32 样本需 **0.8–6.0 GPU-h** | 纯 PyTorch（禁 FlashAttn 与 KV Cache），无加速报告 | 10 模型（1B–9B）+ 3 sub-1B 蒸馏；Fig. 7 证实大半径下局部预测失效；蒸馏退回 readout-Fisher 且 FKL 均值 `-38.4` | 严格局部 Taylor 域；未研究权重量化 $\Delta W_\ell$ 与前缀 KV 能量占比；极慢且蒸馏妥协 | **关键修正 `2.3` 边界**：对方已建全前缀拉回 Fisher，我方增量须严格收窄至“单层权重量化中前缀 KV 占 54% 能量”；确认 `2.6` 不证伪 |
| **`2306.12929`**（Qualcomm, NeurIPS 2023） | `2.4` | 揭示预训练期 Softmax 无法出精确零 → no-op 迫使前层 FFN 长出激活离群值；提 Clipped Softmax & Gated Attention | 机制分析 + Eq. 2 渐近逻辑（无形式化定理） | 均匀仿射 W8A8 PTQ（BERT 附 W4A8/W6A6 MSE） | 需**从头预训练**（+1%–8.8% 训练时间，总 1,400 GPU-day） | 全程 PyTorch 伪量化模拟，无真整数内核 | BERT-109M, OPT-125M/350M/1.3B, ViT-S/16；BERT W8A8 `1294→4.52`，OPT-125M `21.18→16.02` | OPT-1.3B W8A8 仍 `29.95`；CS 在 OPT 神秘失效（Kurt `19,728`）；无 SwiGLU / 无 4-bit LLM | 与我方 `2.4`（推理期 4-bit 权重双阀门超可加）机制不同，`2.4` 维持 **`N`**；启发 UCMC 有限支集无离群架构 |
| **`2312.07950`**（CBQ, USTC/Huawei, ICLR 2025） | `2.4` | 低比特下层内/跨块非对角 Hessian 增强；提 CBD 重叠滑窗 + LoRA-Rounding ($r=5$) + CFP 非参数离群预处理 | 二阶 Taylor 动机（Eqs. 1–3）+ LLaMA-7B Hessian 可视化（无新定理） | 均匀 per-channel W + per-token A（W4A16/W2A16/W4A8/W4A4/W6A6） | 离线 128 样本 2 块滑窗梯度重建（LLaMA-65B W4A16 `4.3h`）；推理零额外算子 | 伪量化评估（致谢昇腾），无真实推理加速核报告 | OPT-1.3B–66B, LLaMA1-7B–65B, LLaMA2-7B；LLaMA-65B W4A4 C4 `7.52` vs OmniQ `11.28`；CBD 8 块重叠 7 持续降 PPL | LLaMA2-7B W4A4 Wiki 仍 `11.32`（弱于旋转 SOTA）；未测现代 SwiGLU 子模块阀门消融；无真核 | 与我方 `2.4` 聚焦粒度不同，`2.4` 维持 **`N`**（须补样本量）；启发对 `Q/K` 与 `gate_proj` 联合保护 |

---

## 第五部分：核心判定修正清单与方向 A 可执行路线图

### 一、对 `CLAIMS_VS_PRIOR_ART.md` 的 4 项具体修正建议
1. **主张 `1.4`（长程 CoT 视界律）**：由 **`U`** 修正为 **`U / F（原静态均匀假设已被 `2606.00206` 与 `2610.06404` 实质性击穿，须重构）`**。必须明确放弃“外生固定链长 $L$ + 均匀单步出错 $\Rightarrow$ 链长翻倍 +1 bit”的简化表述，改为面向“高熵分叉位 + 步间雅可比传播 + 渐进 KV 误差”的新假说并在 4K–32K 真长 CoT 基准上实测。
2. **主张 `2.3`（前缀 KV 承载单层 54% Fisher 能量）**：维持 **`N`**，但**必须精准收窄备注边界**——明确写出 `2605.17231` 仅做末尾单 token 拉回，而 **`2609.37717`（Prop. 1, Eqs. 8–10）已经建立了全前缀 $\mathbb R^{t\times d}$ 拉回 Fisher 与逐 token 曲率 $\kappa_{\ell,s}$**（但仅用于隐状态 token 剪枝）；我方真正独占的窄增量是**单层权重量化敏感度 $\Delta W_\ell$ 中，忽略前缀 KV 路径会漏掉 35.6%–61.9%、前缀 KV 实测承载 54.0%–54.3% 语义 Fisher 能量**，且需从 2 个 8B 模型扩展至更多架构与上下文长度验证。
3. **主张 `2.4`（$S=1$ Attn+MLP 超可加与冻阀门消融）**：维持 **`N`**（窄测量；“正反馈环”未证），补充与 `2306.12929`（预训练期 Softmax 催生 FFN 激活离群值）及 `2312.07950`（低比特相邻块间与层内 Hessian 耦合）的精准区隔，并直承“仅 2 模型 × 8 题”为当前最大短板。
4. **联动修正主张 `A.4`（KV 位平面进位降级）**：在总表 A.4 备注中**补入 `2505.18610`（PM-KVQ Theorem D.1, Equivalent Right Shift）**——纯整数乘加移位等价四舍五入降位宽以规避直接截断右移崩盘（12.08%→38.33%）已由 ICLR 2026 完整证明并实现 CUDA 核；我方窄增量应精确收窄为“**分离位平面存储下的原位丢片零重写 + 平衡有符号进位双射**”。（注：主张 `2.6` 维持“测量成立、不构成对先驱证伪”，`2605.17231` Cor. I.2/Thm. D.3 与 `2609.37717` Prop. 2/Fig. 7 均已显式界定其局部 Taylor 适用域。）

### 二、对方向 A（下一代原生整数芯片与理论发文）的 4 条可执行启示
1. **熵触发动态位平面升片（Entropy-Gated Bit-Plane Escalation）**：结合 `2606.00206`（高熵分叉位 KL 与熵相关 $\rho=0.92$，数学执行 token KL `<0.014`）与我方主张 1.3（Term 3 边际密度翻转律）及 Radix-16 零拷贝列式位平面——在推理芯片/运行时中，低熵数学计算步只取 `S=1`（4-bit）Plane 0，仅在检测到高熵/低 margin 步时零拷贝追加 `S=2`（8-bit）Plane 1，预期以 ~4.4–4.8 bit 平均带宽彻底消除量化过思考且不依赖英文硬编码词表。
2. **时间渐进 + 阀门优先的统一位平面策略**：融合 `2505.18610`（早期前缀 KV 高精度 + 满预算纯整数进位降级 + RoPE PI 校准）与我方 `2.3/2.4` 发现（前缀 KV 占 54% 单层 Fisher 能量、Attention Softmax 与 SwiGLU 门控占 77%–94% KL），在统一 Radix-16 位平面内存池中优先保护前缀 KV 以及控制双阀门的 `Q/K` 与 `gate_proj` 权重。
3. **为纯整数 QAT/训练（主枝 D）引入“雅可比平坦化”理论叙事**：借 `2610.06404` 发现，在 125M–350M 真语料预训练/微调检验（T1a）中同步测量输入雅可比谱范数 $\sum\rho_t^{(T)}$，检验均匀整数 + 整数 SR 训练是否在长程多步推理稳定性上具备相对浮点基线的隐式正则优势。
4. **下一代原生整数架构（UCMC）的“零离群值根治”设计**：吸收 `2306.12929` 的核心教训——在 UCMC 中用有限支集注意力核（天然可输出精确零）或轻量整数 PWL 门控注意力替代标准 Softmax，从预训练源头消除残差 no-op 催生的激活离群值，降低芯片对旋转/动态缩放的硬件面积开销。

