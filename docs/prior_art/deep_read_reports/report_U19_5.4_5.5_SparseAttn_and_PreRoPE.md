# 深度精读对比审计报告：`U19_5.4_5.5_SparseAttn_and_PreRoPE`

- **任务单元**：`U19_5.4_5.5_SparseAttn_and_PreRoPE`
- **对应我方主张**：`5.4`（`Quad-Inner` 有限支集纯整数注意力核）、`5.5`（反 RoPE / Pre-RoPE 恢复 `IntRLS-Ω` 子空间新颖性门控）
- **精读文献范围（5 篇全本逐页精读，无漏页）**：
  1. `1905.05702` — *Sparse Sequence-to-Sequence Models*（Peters, Niculae, Martins; ACL 2019; 17/17 页）
  2. `1909.00015` — *Adaptively Sparse Transformers*（Correia, Niculae, Martins; EMNLP-IJCNLP 2019; 20/20 页）
  3. `2006.07214` — *Sparse and Continuous Attention Mechanisms*（Martins, Farinhas, Treviso, Niculae, Aguiar, Figueiredo; NeurIPS 2020; 27/27 页）
  4. `2401.18079` — *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*（Hooper, Kim, Mohammadzadeh, Mahoney, Shao, Keutzer, Gholami; NeurIPS 2024; 27/27 页）
  5. `2503.01586` — *EliteKV: Scalable KV Cache Compression via RoPE Frequency Selection and Joint Low-Rank Projection*（Zhou, Song, Liu, Xi, Jin, Fan, Zhang, Li, Huang; arXiv 2025; 13/13 页）
- **核对我方一手代码与文档**：
  - `allint4/core/zero_exp_attention.py`（L1–931）
  - `allint4/core/int_rls_memory.py`（L1–666）
  - `README.md`（§5.1 第 5 条）与 `docs/prior_art/CLAIMS_VS_PRIOR_ART.md`（第八节 5.4、5.5）

---

## 执行摘要：核心审计发现与判定结论

1. **主张 5.4（`Quad-Inner` 有限支集核）维持判定 `P`，但需补充“边界跳变不连续性”与“零训练免排序纯整数近似”的双向边界**：
   - 在“有限支集稀疏注意力”范式上，`1905.05702`、`1909.00015`、`2006.07214`（及 Martins & Astudillo 2016 的 sparsemax）已建立极其严密的 Tsallis 熵变分优化、Fenchel–Young 损失、隐函数解析雅可比（含 $\partial/\partial\alpha$）与连续域推广，且均支持端到端训练。
   - **一线代码审计暴露的我方数学硬伤**：在 `allint4/core/zero_exp_attention.py`（L135–143, L221–243, L331–336）中，`Quad-Inner` 定义为 $u(t) = 1 + t + t^2/2$（$t = x/p \in (-1, 0]$）并在 $x \le -p$ 处硬截断为 $0$。然而在边界 $t \to -1^+$ 处，$u(-1^+) = 1 - 1 + 1/2 = 1/2$，从而未归一化权重 $w(-p^+) = (1/2)^p = 2^{-p} > 0$（$p=4$ 时高达 $0.0625$，$p=8$ 时为 $1/256 \approx 0.0039$，$p=16$ 时为 $1/65536$），因此在 $x = -p$ 处存在**高度为 $2^{-p}$ 的跳跃不连续点**，与 $\alpha$-entmax 在支集边界处连续（$1<\alpha<2$ 时 $C^1$ 可微）的优良优化性质形成鲜明对比；且我方目前无反传与训练理论。
   - **我方真实的窄工程增量**：`1905.05702` 等三篇均为“需从头/继续训练、用内部阈值 $\tau^*$ 归一化（需 $O(N \log N)$ 排序或迭代二分）”的变分稀疏映射，不能零训练直接替代存量预训练 Softmax LLM；我方 `Quad-Inner` 则借助经典二次内项在 $O(1/p^2)$ 阶精确消去 $(1+x/p)^p$ 的 $O(1/p)$ 过锐化偏差，以 $O(N)$ **免排序、免二分、免 $\exp/\log/\sqrt{\cdot}$、零浮点 `int64` 融合 Triton 核**实现存量 7B 模型免校准免训练替换（`Qwen2.5-7B-Instruct` MMLU-128 KL `0.00445`，`0 ULP` 跨后端一致）。但这本质上是经典数值分析（指数极限二阶修正）+ 已知有限支集截断思想在纯整数系统上的组合增量，不构成范式首创，**维持 `P`**（并诚实标注边界跳变与仅测单模型 MMLU-128 的薄弱验证面）。

2. **主张 5.5（反 RoPE 恢复 `IntRLS-Ω` 门控）维持判定 `P / U`，且需指出 `score_prerope_subspace_novelty_int64` 的 $O(T D^2)$ 串行延迟硬伤与先驱定位修正**：
   - **诊断层面完全属 `P`**：`2401.18079`（KVQuant）早在 2024 年 1 月即系统揭示了 RoPE 逐位置 2D 旋转混合不同量级通道、破坏跨 token 结构一致性的物理机制，实现了 Pre-RoPE Key 缓存 + 融合实时 RoPE CUDA 核；同时 `2503.01586`（EliteKV）及其引用的 Palu（ICLR 2025）、ShadowKV（2024）、LoRC（2024）均已利用 Pre-RoPE Key 的低秩子空间结构进行 KV 压缩。
   - **方法学区隔与 `U` 级硬缺口**：KVQuant 用 Pre-RoPE 做逐通道标量非均匀量化（保留全部 token，不做驱逐）；EliteKV 用 `RoPElite` 贪心删去大部分维度的 RoPE 并用 `0.6%` 预训练数据 uptraining 做联合低秩压缩 `J-LRD`（彻底规避解码期重算 RoPE）；我方 5.5 则是免训练地把反 RoPE $R(-t)$ 接到纯 `int64` 递归最小二乘（RLS）杠杆分数 $\gamma_t = k_t^\top Q_{t-1} k_t$ 上做新颖性驱逐门控。但代码审计显示 `score_prerope_subspace_novelty_int64`（`int_rls_memory.py` L629–666）目前仅为 **Python 逐 token `for t in range(T_len)` 循环**（无 Triton 核、无分块 Woodbury 并行），28 层单条 4K 序列门控耗时高达 **`3.65 s`**（对比 KVQuant 16K 序列 Key MatVec 仅 `126.3 µs`，差距超 4 个数量级！），且仅有单模型合成重复干草堆 4K NIAH 实验（零 LongBench / RULER / PPL），在真实非重复长文档上存在 $D=128$ 子空间饱和退化风险，因此 **`P / U` 极其准确且不可升级**。

---

## 第一篇：`1905.05702` — *Sparse Sequence-to-Sequence Models*（Peters, Niculae, Martins; ACL 2019）

**已读页码**：`1–17 / 17`（正文 §1–§6 第 1–10 页 + 附录 A/B/C 第 11–17 页全文精读）

### (1) 核心问题与适用前提
- **核心问题**：传统序列到序列（seq2seq）模型在**注意力权重**（Eq. 1）与**输出词表概率分布**（Eq. 2）两处均采用 Softmax，因 $\exp(\cdot)>0$ 永远输出稠密严格正概率，导致注意力对齐缺乏可解释性、大词表下大量概率质量浪费在不合理候选词上，且束搜索（beam search）永远无法给出全局最优性证书（p. 1–3）。
- **适用前提**：面向离散有限域上的概率单纯形映射 $\mathbb{R}^d \to \Delta^d$（RNN/LSTM seq2seq 的全局注意力与大词表输出层，亦可替换一般神经网络中的 Softmax）；要求**端到端重新训练**（配套 Fenchel–Young 损失函数 $L_\alpha$ 替代交叉熵），不适用于无训练的存量 Softmax 模型即插即用替换。

### (2) 数学原理、精确公式/定理与证明深度
- **变分统一框架与 Tsallis $\alpha$-熵（§3.1–3.2, Eq. 5–10; App. A.1, Eq. 14–15）**：
  - 将 Softmax（Shannon 熵 $H^S(p)=-\sum_j p_j \log p_j$）与 sparsemax（Gini 熵 $H^G(p)=\frac{1}{2}\sum_j p_j(1-p_j)$）统一为 Tsallis $\alpha$-熵正则化变分问题：
    $$H_\alpha^T(p) := \begin{cases} \frac{1}{\alpha(\alpha-1)} \sum_j (p_j - p_j^\alpha), & \alpha \ne 1 \\ H^S(p), & \alpha = 1 \end{cases}, \quad \alpha\text{-entmax}(z) := \arg\max_{p \in \Delta^d} p^\top z + H_\alpha^T(p)$$
  - App. A.1（p. 11）用洛必达法则严格证明 $\lim_{\alpha\to 1} H_\alpha^T(p) = H^S(p)$ 且 $H_2^T \equiv H^G$；$\alpha\to\infty$ 时 $H_\infty^T \equiv 0$。
- **Fenchel–Young 损失与间隔性质（§3.2, Eq. 11–12; App. A.2, Def. 1–2, Eq. 16–23）**：
  - 定义 $L_\alpha(y, z) := (p^* - e_y)^\top z + H_\alpha^T(p^*)$（$p^*=\alpha\text{-entmax}(z)$），满足非负性、凸性、光滑性、温度缩放等 6 条性质（p. 12），梯度极其简洁：$\nabla_z L_\alpha(y, z) = -e_y + p^*$（Eq. 12），且具有合页式间隔性质：当正确类得分领先其余类至少 $\frac{1}{\alpha-1}$ 时，$L_\alpha=0$ 且 $p^* = e_y$（p. 4）。
- **唯一阈值表示（§3.3, Eq. 13; App. C.1, Lemma 2 & Corollary 2.1, p. 14）**：
  - **Lemma 2**：对任意 $z$，存在唯一 $\tau^*$ 使 $\alpha\text{-entmax}(z) = [(\alpha-1)z - \tau^*\mathbf{1}]_+^{1/(\alpha-1)}$；特别地，**Corollary 2.1**：$1.5\text{-entmax}(z) = [z/2 - \tau^*\mathbf{1}]_+^2$。证明借助 $\pi_{-H_\alpha^T}(z) = \pi_\Omega((\alpha-1)z)$（$\Omega(p)=\sum_j p_j^\alpha/\alpha$）及强凸唯一性。
- **解析稀疏雅可比（§3.4, Proposition 1, p. 5; App. B, Lemma 1 & Proposition 2, pp. 13–14）**：
  - **Lemma 1**（借助 Danskin 定理与 KKT 单侧扰动严格证明）：强凸 $\Omega$ 诱导的 $\pi_\Omega$ 几乎处处可微，雅可比对称，且只要 $(\pi_\Omega(z))_i=0$ 或 $(\pi_\Omega(z))_j=0$ 则 $\partial(\pi_\Omega(z))_i/\partial z_j = 0$。
  - **Proposition 2**（经支集 $S=\{j: p_j>0\}$ 上的 KKT 系统 Eq. 24–25 与 Schur 补块消元证明）：对可分 $\Omega(p)=\sum_j g(p_j)$（仅需在 $(0,1]$ 上二阶可微，无需在 $t=0$ 处存在，从而突破 Niculae & Blondel 2017 的限制），$\frac{\partial \pi_\Omega}{\partial z} = \mathrm{diag}(s) - \frac{1}{\|s\|_1} s s^\top$，$s_i = (g''(p_i^*))^{-1}$ ($i\in S$)。
  - **Proposition 1**：代回 $g''(t)=t^{\alpha-2}$ 得 $s_i = (p_i^*)^{2-\alpha}$（$p_i^*>0$），统一恢复 $\alpha=1$（Softmax）与 $\alpha=2$（sparsemax）的雅可比，并揭示 sparsemax 雅可比对支集内概率值不敏感（如 $[.99,.01,0]$ 与 $[.5,.5,0]$ 雅可比相同）而 $1<\alpha<2$ 保留梯度信息量。
- **`1.5-entmax` 精确求解定理（App. C.2, Proposition 3 & Lemma 3, pp. 15–17）**：
  - **Proposition 3**：对降序排列坐标 $z_{[1]} \ge \dots \ge z_{[d]}$，定义前 $\rho$ 项均值 $M(\rho)$ 与未归一化方差 $S(\rho) = \sum_{j=1}^\rho (z_{[j]}-M(\rho))^2$，则由 $\sum_{j=1}^\rho (z_j - \tau)^2 = 1$（Eq. 35）化为二次方程（Eq. 36）$\frac{1}{2}\tau^2 - M(\rho)\tau + \frac{\sum z_j^2 - 1}{2\rho}=0$，判别式 $\Delta(\rho)=(1-S(\rho))/\rho$（Eq. 37），唯一可行根为 $\tau(\rho)=M(\rho)-\sqrt{(1-S(\rho))/\rho}$（反证排除了 $\tau_+$ 分支）；**Lemma 3**（pp. 16–17）通过单步增量更新 Eq. 40–46 严格证明 $\tau(\rho)$ 单调不减，从而任何满足 $\tau(\rho)\in[z_{[\rho+1]}, z_{[\rho]}]$ 的 $\rho$ 均给出唯一精确解 $\tau^*$。
- **证明深度评价**：极高。全部关键结论（连续性、支集零梯度、Schur 补雅可比、二次根唯一性与阈值单调性）均给出完整严格的凸分析证明。

### (3) 数值格式、编码、尺度与比特开销
- 全程使用标准 IEEE-754 **FP32** 浮点算术（PyTorch 默认浮点张量），不涉及低比特量化、位平面或定点数编码。
- 唯一额外超参为固定标量 $\alpha$（0 额外学习参数）。算法 2 需计算前缀和、前缀平方和与 `sqrt`，算法 1 需在浮点区间 $[\max(z)-1, \max(z)-d^{1-\alpha}]$ 内做 $T$ 步二分并计算分数次幂 $u^{1/(\alpha-1)}$。

### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 1（通用 $\alpha$-entmax 二分法，p. 4）**：缩放到 $z\leftarrow (\alpha-1)z$，在 $[\max(z)-1, \max(z)-d^{1-\alpha}]$ 上做 $T$ 步二分（每步 $O(d)$ 求和 $Z=\sum_j [z_j-\tau]_+^{1/(\alpha-1)}$），末尾重归一化 $p(\tau)/Z$ 保证落入 $\Delta^d$。复杂度 **$O(Td)$**，为近似算法（如 Condat 2016 指出，要求精确解时可构造需任意多步的输入）。
- **Algorithm 2（`1.5-entmax` 精确算法，p. 5）**：排序 $z$（实践上当非零支持数 $\le k$ 时只需部分排序找 top-$k$），扫描 $\rho=1,\dots,d$ 维护 $M(\rho), S(\rho), \tau(\rho)$，检验 $z_{[\rho+1]} \le \tau(\rho) \le z_{[\rho]}$。最坏复杂度 **$O(d \log d)$**，部分排序下约 $O(d + k\log k)$。
- **反传复杂度**：基于 Proposition 1，已知 $p^*$ 时矩阵-向量积 $J^\top v = s \odot v - \frac{s^\top v}{\|s\|_1} s$ 仅需 **$O(|S|) \le O(d)$**，无需显式构造 $d \times d$ 雅可比矩阵。

### (5) 硬件/内核/系统实现
- 开源 PyTorch 独立包（`github.com/deep-spin/entmax`）及 `OpenNMT-entmax`（基于 OpenNMT-py），利用 PyTorch GPU 原生原语（`sort` / `topk` / 向量化运算）实现，无手写 CUDA/Triton/RTL 内核。
- **实测训练吞吐（§4.2, p. 7 & Fig. 6, p. 8，单张 NVIDIA GeForce GTX 1080，IWSLT17 DE→EN 大词表 32K BPE）**：
  - `softmax`：`14,500` target words/s（基线 100%）
  - `1.5-entmax`（Algorithm 2 精确算法 + 部分排序）：`13,000` target words/s（约 **89.7%** Softmax 速度）
  - 通用 $\alpha$ 二分法（Algorithm 1）：`10,500` target words/s（约 **72.4%** Softmax 速度）

### (6) 实验规模、模型、基准与精确量化结果
- **模型架构**：2 层双向 LSTM 编码器 + 2 层 LSTM 解码器（Luong 全局注意力 + input-feeding），dropout 0.3，Adam lr=0.001（验证集损失上升时减半），batch size=64，beam size=5（§4, p. 5）。
- **任务 1：形态曲折变化（CoNLL–SIGMORPHON 2018 Task 1，多语言联合训练，hidden=300，86 语言 high ≈10K/语、102 语言 medium ≈1K/语，Table 1 p. 6）**：
  - `softmax (1, 1)`：high avg **`93.15`** / ens **`94.20`**；medium avg **`82.55`** / ens **`85.68`**。
  - `sparsemax output + softmax attn (2, 1)`：high avg **`94.59`** / ens **`95.10`**（+1.44 / +0.90 pp）。
  - `sparsemax output + 1.5-entmax attn (2, 1.5)`：high avg **`94.47`** / ens **`95.01`**；medium avg **`85.03`** / ens **`86.61`**（+2.48 / +0.93 pp，逼近模仿学习 SOTA UZH `86.64`）。
  - **稀疏性与精确束搜索证书（§4.1, p. 6）**：最佳模型在 high / medium 验证集上分别有 **`81%` / `66%`** 的样本把 100% 概率集中在单一输出序列上，并在 **`87%` / `79%`** 的序列上由 beam-5 穷尽全部非零概率假设，首次为神经 seq2seq 提供**全局最优解码数学证书**。
- **任务 2：机器翻译（3 语对 6 方向：IWSLT17 DE↔EN 206,112 句、KFTT JA↔EN 329,882 句、WMT16 RO↔EN 612,422 句；hidden=500；BPE 32k/25k；100k–120k 步；3 次运行均值，Table 2 p. 7）**：
  - `1.5-entmax`（注意力与输出同用）**6/6 全胜** Softmax 与 sparsemax：
    - DE→EN：`26.17±0.13` vs Softmax `25.70±0.15` vs sparsemax `24.69±0.22`
    - EN→DE：`22.42±0.08` vs `21.86±0.09` vs `20.82±0.19`
    - JA→EN：`20.55±0.30` vs `20.22±0.08` vs `18.54±0.11`
    - EN→JA：`26.00±0.31` vs `25.21±0.29` vs `23.84±0.37`
    - RO→EN：`30.15±0.06` vs `29.12±0.18` vs `29.20±0.16`
    - EN→RO：`28.84±0.10` vs `28.12±0.18` vs `28.03±0.16`
  - **非零支持数（DE→EN 验证集，Table 3 p. 7）**：Softmax 注意力 `24.25` / 词表 `17,993`；`1.5-entmax` 降至 **`5.55`** / **`16.13`**；sparsemax 降至 **`3.75`** / **`7.55`**。
  - **细粒度 $\alpha$ 扫描（Fig. 4, p. 8）**：注意力 $\alpha$ 对准确率影响微小，输出层 $\alpha$ 存在明确最优点 $\alpha \approx 1.33$，$\alpha > 2$ 性能下降。

### (7) 对方方案的已知局限与盲区
1. **仅验证于小型 RNN/LSTM seq2seq**（未测试 Transformer 自注意力及现代 LLM，作者在 §6 明确列为未来工作）。
2. **必须端到端重新训练**：无法零训练替代预训练 Softmax 模型；且 $\alpha$ 为全局固定超参，无法跨层/跨头自适应。
3. **仅限 $\alpha \in \{1.5, 2\}$ 存在精确解析排序算法**：一般 $\alpha$ 需用近似二分法（~72% Softmax 速度），且排序/二分天然与 FlashAttention 类单遍分块流式核、纯整数无浮点硬件不兼容。
4. **数值实现全浮点**：依赖 `sqrt`、分数次幂 `pow(u, 1/(α-1))` 及浮点除法，无低比特/纯整数分析。

### (8) 与我方对应方案（主张 5.4 `Quad-Inner`）的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **数学完备性与可训练性**：`1905.05702` 具有完整的 Tsallis 变分起源、Fenchel–Young 凸损失、支集边界连续/可微性及稀疏雅可比定理（Prop 1–2），支持端到端训练并提升 BLEU/准确率，还能用于输出层给出束搜索最优性证书。反观我方 `Quad-Inner`（`zero_exp_attention.py` L135–143）在 $x = -p$ 处存在高度 $2^{-p}$ 的**跳跃不连续点**（$u(-1^+)=1/2 \Rightarrow w(-p^+)=2^{-p} \neq 0$），无变分起源、无反传/训练验证。
  2. **数据自适应支集阈值**：$\alpha$-entmax 的阈值 $\tau^*$ 随得分分布自适应决定非零个数；我方 `Quad-Inner` 为相对 $s_{\max}$ 的硬间距截断 $x > -p$，当所有 token 得分接近 $s_{\max}$ 时仍可能完全稠密。
- **我方领先或具备真实窄增量之处**：
  1. **存量预训练 Softmax LLM 零训练/零校准即插即用**：$\alpha$-entmax 不能直接替换预训练 Softmax 权重而不重训；我方 `Quad-Inner` 利用 $\ln(1+t+t^2/2)^p = x - x^3/(6p^2) + O(x^4/p^3)$ 在 $O(1/p^2)$ 阶解析抵消一次偏差，在 `Qwen2.5-7B-Instruct` 全 28 层 MMLU-128 上零训练达到 KL `0.00445`、Top-1 `95.31%`，并在 4K NIAH 上以 `97.49% / 83.41%` 精确零稀疏还原答案。
  2. **$O(N)$ 免排序/免二分 + 纯 `int64` 零浮点硬件友好性**：无需排序 $O(N\log N)$、无需二分迭代、无需 `sqrt`/`pow`/`exp`，仅需 1 次最大值归约 + 1 次移位 + 1 次乘法 + $k$ 次平方 + 1 次整数除法，且融合 Triton 核实现动态 `Q8..Q52` 下 Stdlib == CPU == CUDA == Triton 严格 `0 ULP`（`[512×512]` 耗时 `84–87 µs`）；硬间距条件 $s_{\mathrm{ub}} \le s_{\max,\mathrm{lb}} - p$ 还可直接配合我方 Plane-0 区间上下界提前剪枝。
- **本质重叠**：二者均旨在打破 Softmax 因 $\exp>0$ 导致的全局稠密与稀释壁垒，在离散注意力上实现精确零权重（有限支集）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及对方向 A 的启示
- **判定建议**：主张 `5.4` **维持 `P`**，但建议在备注中补充两条关键事实：① 明确 `Quad-Inner` 与 `1905.05702` 的技术分野是“**免训练 $O(1/p^2)$ 零浮点 Softmax 近似 + $O(N)$ 免排序硬截断**” vs “**变分可训练自适应阈值稀疏映射**”；② 诚实登记 `Quad-Inner` 在 $x=-p$ 存在 $2^{-p}$ 跳变不连续缺陷及仅测单 7B 模型 MMLU-128 的薄弱验证面。
- **方向 A 启示**：
  - **芯片侧**：切勿把排序型 `1.5-entmax` 或迭代二分法做成原生整数芯片的通用注意力原语（破坏流式归约与确定性延迟）；应采用 $O(N)$ 纯整数移位-平方多项式有限支集核，并把 $s_{\mathrm{ub}} \le s_{\max,\mathrm{lb}} - p$ 写入 BitPlane 硬件早退比较器。
  - **理论发文侧**：若要把 5.4 从工程技巧升格为顶会理论，必须**消除 $x=-p$ 处的 $2^{-p}$ 跳变**（构造在 $t=-1$ 处满足 $u(-1)=u'(-1)=0$ 的纯整数 $C^1$ 有限支集多项式核，并导出相对 Softmax 的解析 KL/输出误差上界），或与 `1.5-entmax` 在同架构预训练下正面对比。

---

## 第二篇：`1909.00015` — *Adaptively Sparse Transformers*（Correia, Niculae, Martins; EMNLP-IJCNLP 2019）

**已读页码**：`1–20 / 20`（正文 §1–§7 第 1–11 页 + 附录 A/B/C 第 12–20 页全文精读）

### (1) 核心问题与适用前提
- **核心问题**：将稀疏注意力 $\alpha$-entmax 引入**多头 Transformer**（编码器自注意力、跨注意力、解码器自注意力）时，不同层和不同头捕获的语言学角色迥异（部分头需极度聚焦单个位置，部分头需跨短语平铺），固定全局 $\alpha$ 次优且逐头网格搜索不可行（p. 1–3）。
- **适用前提**：标准多头 Transformer 端到端训练；每个注意力头配备独立可微标量参数 $\alpha_{i,j}^t \in (1, 2)$，通过随机梯度下降与网络权重联合学习。

### (2) 数学原理、精确公式/定理与证明深度
- **逐头可学习参数化（§4, Eq. 10, p. 4）**：
  - 为每层 $i \in \{1,\dots,L\}$、每头 $j \in \{1,\dots,H\}$、每类注意力 $t \in \{\mathrm{enc}, \mathrm{ctx}, \mathrm{dec}\}$ 引入无约束实参数 $a_{i,j}^t \in \mathbb{R}$，映射为 $\alpha_{i,j}^t = 1 + \mathrm{sigmoid}(a_{i,j}^t) \in (1, 2)$。
- **关于形状参数 $\alpha$ 的闭式隐函数雅可比（§3, Proposition 1, Eq. 9, p. 4; App. C 完整证明, pp. 17–20, Eqs. 23–39）**：
  - 针对隐式约束 $\sum_i [(\alpha-1)(z_i - \tau^*)]_+^{1/(\alpha-1)} = 1$（Eq. 24），在支集 $S=\{i: p_i^* > 0\}$ 上对 $\alpha$ 做隐函数微分，先解得阈值导数（Eq. 28）：
    $$\frac{\partial \tau^*}{\partial \alpha} = \frac{\frac{1}{(\alpha-1)^2} + \frac{H^S(p^*)}{\alpha-1}}{\sum_i (p_i^*)^{2-\alpha}}$$
  - 回代得到 **Proposition 1（Eq. 9 / Eq. 39）** 的精确闭式梯度（记倾斜分布 $\tilde{p}_i := (p_i^*)^{2-\alpha} / \sum_j (p_j^*)^{2-\alpha}$，$h_i := -p_i^* \log p_i^*$）：
    $$g_i = \frac{\partial \alpha\text{-entmax}(z)_i}{\partial \alpha} = \begin{cases} \frac{p_i^* - \tilde{p}_i}{(\alpha-1)^2} + \frac{h_i - \tilde{p}_i \sum_j h_j}{\alpha-1}, & \alpha > 1 \\ \frac{h_i \log p_i^* - p_i^* \sum_j h_j \log p_j^*}{2}, & \alpha = 1 \end{cases}$$
  - **$\alpha \to 1^+$ 奇点处理（App. C.2, Eqs. 31–38, pp. 19–20）**：因 $\alpha\to 1^+$ 时 $\tilde{p}(\alpha)\to p^*$ 出现 $0/0$ 不定式，作者极其严谨地连续应用**两次洛必达法则**（拆为 $A+B$ 两项，Eq. 34–37）化简消去交叉项，得到光滑极限 $\frac{-p_i^*\log^2 p_i^* + p_i^* \sum_j p_j^* \log^2 p_j^*}{2}$（Eq. 38）。
- **多头多样性指标（§5.1, Eq. 11, p. 6）**：用基数归一化的广义 Jensen–Shannon 散度 $\mathrm{JS} = H^S(\frac{1}{H}\sum_{j=1}^H p_j) - \frac{1}{H}\sum_{j=1}^H H^S(p_j) \le 1$ 量化同层多头分工差异。
- **证明深度评价**：很高。属于 argmin 隐函数微分领域的经典闭式推导，连边界 $\alpha=1$ 的二阶洛必达极限都完整给出，无跳跃。

### (3) 数值格式、编码、尺度与比特开销
- 全程标准 IEEE-754 **FP32** 浮点实现；无低比特量化。
- 参数开销极小：对 Transformer-Base（$L=6, H=8$，三类注意力），仅增加 $3 \times 6 \times 8 = 144$ 个标量浮点参数 $a_{i,j}^t$。
- 数值隐患：当 $\alpha \to 1^+$ 时公式分母出现 $(\alpha-1)^2$，浮点计算需在接近 1 时切换极限式或防数值抵消；同时反传依赖 $\log p_i^*$ 与 $(p_i^*)^{2-\alpha}$。

### (4) 核心算法、在线/离线开销与复杂度
- **前向**：
  - `1.5-entmax` 变体使用 Peters et al. (`1905.05702`) Algorithm 2 精确排序法（$O(m \log m)$）。
  - 自适应 `α-entmax` 变体因各头 $\alpha \in (1,2)$ 为任意连续实数，必须退回通用二分法（Algorithm 1，$O(Tm)$，每行迭代求阈值）。
- **反向**：利用 Proposition 1 与 Eq. 7，对 $z$ 与 $\alpha$ 的梯度均可在已算出的 $p^*$ 上以 $O(|S|) \le O(m)$ 线性时间完成，无需额外求解优化问题。
- **速度开销（§4, p. 4）**：端到端训练 tokens/s 吞吐：`1.5-entmax` 为 Softmax 基线的 **`90%`**，自适应 `α-entmax` 为 Softmax 基线的 **`75%`**。

### (5) 硬件/内核/系统实现
- 集成于 PyTorch `deep-spin/entmax` pip 包，基于 OpenNMT-py 运行在 GPU 上；无定制 CUDA/Triton 融合核（作者在 §7 明确指出二分法并行度未充分挖掘，留待未来优化）。
- 仅报告相对训练吞吐比例（90% / 75%），未报告推理端延迟、显存节省或利用稀疏权重跳过 $P V$ 乘法的真实稀疏加速（实际上仍做稠密矩阵乘！）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型**：Transformer-Base（$L=6, H=8$），mini-batch 8,192 tokens，20k 步线性 warmup + 逆平方根衰减，32k 联合 BPE（§4, p. 4）。
- **4 个 NMT 基准测试集 tokenized BLEU（Table 1, p. 5）**：
  - IWSLT 2017 DE→EN（200K）：Softmax `29.79` | `1.5-entmax` `29.83` | `α-entmax` **`29.90`**
  - KFTT JA→EN（300K）：Softmax `21.57` | `1.5-entmax` **`22.13`** | `α-entmax` `21.74`
  - WMT 2016 RO→EN（600K）：Softmax `32.70` | `1.5-entmax` **`33.10`** | `α-entmax` `32.89`
  - WMT 2014 EN→DE（4.5M）：Softmax `26.02` | `1.5-entmax` `25.89` | `α-entmax` **`26.93`**（**+0.91 BLEU**）
- **核心机理发现（§5.1–5.2, Figs. 2–10 & App. A Figs. 11–14）**：
  1. **训练轨迹先稠密后稀疏（Fig. 2, p. 5）**：随机初始化的 $\alpha$ 在前 ~1000 步普遍先下降趋近 Softmax（不确定期偏好稠密），之后再分化，如 Encoder L2H8 先跌至 $\alpha\approx 1.3$ 后冲向 $\alpha\approx 2$。
  2. **编码器双峰 vs 解码器单峰（Fig. 3–4, p. 6; App. A Fig. 11–12）**：编码器自注意力学会双峰分布（极稀疏 $\alpha\to 2$ 与较稠密 $1\text{--}1.5$ 并存），而解码器自注意力与跨注意力偏单峰更稠密——暗示**“全稀疏 Transformer 是次优的”**。
  3. **更高头多样性与头特化（Fig. 6–9, pp. 6–8）**：JS 散度全面高于 Softmax；位置头（-1 偏移）中位置信度从 Softmax `93.5%` 升至 `1.5-entmax` `94.4%` 与 `α-entmax` `95.9%`（$\alpha=1.91$），+1 偏移头置信度约 `95%`（自适应 $\alpha=1.96$）；发现 **BPE 合并头**（`α-entmax` 得分 `88.5%/89.8%` 且 Fig. 8 将 `99.09%` 质量落在同 BPE 簇内，Softmax 无任何头超过 `80%`）；发现 **疑问词检测头**（主动学得极稠密 $\alpha=1.05$，在疑问词处给 `?` 分配 `99.5%` 权重，对比 Softmax `98.5%`、`1.5-entmax` `97.0%`）。

### (7) 对方方案的已知局限与盲区
1. **无真实稀疏计算加速**：尽管产生大量精确零权重，但受限于稠密 GEMM 实现与二分开销，实际训练比 Softmax 慢 `10%–25%`，未实现基于稀疏支集的算力/访存削减。
2. **仅验证于 6 层中小规模机器翻译 Transformer**：未测试现代 Decoder-only 长上下文 LLM（数万 token 下每行跑二分法的开销和显存读写瓶颈会急剧放大）。
3. **仅允许 $\alpha \in (1, 2)$ 且只能端到端训练**：无免训练迁移方案；且正如 Fig. 4 所示，自回归解码器反而倾向更稠密的注意力，对 Decoder-only LLM 的稀疏收益构成结构性警示。

### (8) 与我方对应方案（主张 5.4 `Quad-Inner`）的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **逐头自适应稀疏曲率学习**：Proposition 1 使每个头自动在“稠密 Softmax”和“稀疏 sparsemax”间连续选择，且实验证明全统一稀疏配置在解码器上并非最优；我方 `Quad-Inner` 目前采用全局固定幂次 $p \in \{4,8,16\}$（虽然 `zero_exp_attention.py` 留了 `calibrated_1d` 每头 1 字节 `k_u8` 接口，但 README 已实测证明其比零校准 `Quad-Inner` 差 `10.7×` KL，且无法在线学习）。
  2. **严谨的大规模训练与多头机理分析**：在 WMT14 4.5M 语料上取得 +0.91 BLEU 实测提升，并揭示层间/头间稀疏分工；我方 5.4 尚未在任何自研预训练模型上验证 `Quad-Inner` 端到端训练效果。
- **我方领先或具备真实窄增量之处**：
  1. **免训练存量 LLM 适配 + 纯整数融合内核**：`1909.00015` 无法零训练替换存量 7B LLM，且依赖浮点二分法与 $\log p_i^*$；我方 `Quad-Inner` 已在 `Qwen2.5-7B-Instruct` 全 28 层免训练验证，并有 0-ULP 纯 `int64` 融合 Triton 核（`84–87 µs` @ `[512×512]`），无任何浮点 PTX 指令。
  2. **无需逐行迭代搜索**：相比 `α-entmax` 的 $O(Tm)$ 二分开销，`Quad-Inner` 是严格 $O(m)$ 单次前向确定性算子。
- **本质重叠**：将有限支集稀疏归一化引入 Transformer 多头注意力机制以消除无关 token 的非零干扰。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及对方向 A 的启示
- **判定建议**：主张 `5.4` **维持 `P`**；在证据对照中应补记 `1909.00015` 已经揭示了“自回归解码器偏好混合稠密/稀疏头、一刀切全稀疏次优”的经验规律，对我方固定 $p$ 的 `Quad-Inner` 构成重要适用边界提醒。
- **方向 A 启示**：
  - **下一代原生整数架构设计**：借鉴 `1909.00015` 的发现，在自研纯整数大模型（如 UCMC 后续演进）中，**不应强制所有头共用单一稀疏度 $p$**，而可以让每个头从离散硬件友好集合 $p \in \{4, 8, 16, 32, \infty(\text{E8M0})\}$ 中按层/头静态或渐进选择（只需 2–3 bit 头级配置，零浮点二分开销！），从而兼顾“极稀疏位置/检索头”与“需全局聚合的稠密头”。

---

## 第三篇：`2006.07214` — *Sparse and Continuous Attention Mechanisms*（Martins et al.; NeurIPS 2020）

**已读页码**：`1–27 / 27`（正文 §1–§6 第 1–13 页 + 附录 A–H 第 14–27 页全文精读）

### (1) 核心问题与适用前提
- **核心问题**：将 $\alpha$-entmax / sparsemax 从有限离散集 $S=\{1,\dots,L\}$ 推广到**任意连续测度空间** $(S, \mathcal{A}, \nu)$（如 1D 连续时间 $[0,1]$ 或 2D 连续图像 $[0,1]^2$），构建具有**紧支集（compact/varying support）**的连续概率密度（如截断抛物线/抛物面）及对应的连续域端到端可微注意力机制（p. 1–2）。
- **适用前提**：输入信号可嵌入连续时空域并用有限个基函数 $\psi(t) \in \mathbb{R}^N$（如高斯 RBF）经岭回归插值表示 $V_B(t) = B \psi(t)$；当前仅限于**单峰（unimodal）**二次得分函数 $f_\theta(t) = -\frac{1}{2}(t-\mu)^\top \Sigma^{-1}(t-\mu)$（且数值推导仅落地于 $\alpha \in \{1, 2\}$、$D \in \{1, 2\}$）。

### (2) 数学原理、精确公式/定理与证明深度
- **任意测度空间上的 $\Omega$-RPM 与 $\alpha$-稀疏族（§2.1–2.3, Def. 1, Eq. 1–8; App. A–D, pp. 14–17）**：
  - **Definition 1**：$\hat{p}_\Omega[f] = \arg\max_{p \in \mathcal{M}_+^1(S)} \mathbb{E}_p[f(t)] - \Omega(p)$。
  - 引入 $\beta$-对数 $\log_\beta(u)=\frac{u^{1-\beta}-1}{1-\beta}$、$\beta$-指数 $\exp_\beta(u)=[1+(1-\beta)u]_+^{1/(1-\beta)}$ 与 $\beta$-护送分布（escort distribution）$\tilde{p}_\beta(t) = p(t)^\beta / \|p\|_\beta^\beta$（Eq. 4–5）。
  - **Proposition 1（p. 4, Eq. 7; App. B.2 经泛函 Bregman 散度 $B_{\Omega_\alpha}(p,q)\ge 0$ 严格证明, pp. 14–15）**：$\hat{p}_{\Omega_\alpha}[f](t) = \exp_{2-\alpha}(f(t) - A_\alpha(f))$，并给出 Fenchel 共轭 $\Omega_\alpha^*(f) = (\alpha-1)\Omega_\alpha(q)+A_\alpha(f)$（Eq. 25）。
  - **Proposition 2（p. 4, Eq. 8; App. D 适配 Amari & Ohara 2011 定理 5 证明, pp. 16–17）**：$A_\alpha(\theta)$ 对 $\alpha \le 2$ 凸（Hessian Eq. 36 半正定）且 $\nabla_\theta A_\alpha(\theta) = \mathbb{E}_{\tilde{p}_\theta^{2-\alpha}}[\phi(t)]$。
  - **极其关键的附录 C 辨析（pp. 15–16）**：明确区分了变形指数族的两种归一化路径——**内部平移归一化** $p^*(t) = \exp_{2-\alpha}(\theta^\top \phi(t) - A_\alpha(\theta))$（Eq. 28，对应普通期望最大熵与 $\alpha$-entmax）与**外部乘法归一化** $p^*(t) = B_\alpha(\theta)\exp_\alpha(\theta^\top(\phi(t)-b))$（Eq. 30，对应护送期望最大熵）；指出 $\beta \neq 1$ 时 $\exp_\beta(u+v) \ne \exp_\beta(u)\exp_\beta(v)$，两者不再等价（这恰好从信息几何高度解释了我方外部归一化 `Quad-Inner` 与内部平移 `α-entmax` 的本质数学差别！）。
- **连续 sparsemax（$\alpha=2$）的精确闭式新分布（§2.4, Eqs. 9–13; App. E, pp. 17–18）**：
  - $\hat{p}_{\Omega_2}[f](t) = [f(t)-\lambda]_+$：
    - 1D **截断抛物线**（Eq. 10，即 Epanechnikov 核推广）：$\mathrm{TP}(t;\mu,\sigma^2)=[-\frac{(t-\mu)^2}{2\sigma^2}-\lambda]_+$，$\lambda = -\frac{1}{2}(3/(2\sigma))^{2/3}$；
    - $N$D **截断抛物面**（Eq. 11，App. E.2 用 Cavalieri 原理证明）：$\lambda = -(\Gamma(\frac{N}{2}+2)/\sqrt{\det(2\pi\Sigma)})^{2/(2+N)}$；
    - 1D **三角分布**（Eq. 12）：$\lambda = -1/\sqrt{b}$；以及一般强凸位置-尺度族（Eq. 13，App. E.4 介值定理证明存在性）。
- **连续注意力与广义 $\beta$-协方差反传定理（§3.1–3.2, Def. 2, Eq. 15–18; App. F, p. 18）**：
  - 定义 $\rho_\alpha(\theta) = \mathbb{E}_{\hat{p}_{\Omega_\alpha}[\theta^\top\phi]}[\psi(t)]$，离散值矩阵 $H\in\mathbb{R}^{D\times L}$ 经多变量岭回归（Eq. 16）插值为 $B^* = H G$（$G = F^\top(FF^\top+\lambda I_N)^{-1}$ 可按长度 $L$ 离线预计算）。
  - **Proposition 3（p. 7, Eq. 18）**：$J_{\rho_\alpha}(\theta) = \frac{\partial \rho_\alpha(\theta)}{\partial \theta} = \mathrm{cov}_{p, 2-\alpha}(\phi(t), \psi(t))$，其中广义 $\beta$-协方差为 $\|p\|_\beta^\beta (\mathbb{E}_{\tilde{p}_\beta}[\phi\psi^\top] - \mathbb{E}_{\tilde{p}_\beta}[\phi]\mathbb{E}_{\tilde{p}_\beta}[\psi]^\top)$（Eq. 17）。有限域上精确退化为 Softmax/sparsemax 雅可比（Eq. 14）。
- **高斯 RBF 闭式与降维积分推导（App. G, pp. 18–24, Eqs. 43–81）**：
  - $\alpha=1$（任意维 $D$）：高斯乘积仍是缩放高斯，前反向完全闭式（Algorithm 1, p. 6）。
  - $\alpha=2, D=1$：前反向均化为含 `erf` 和标准正态密度 $N(\cdot;0,1)$ 的闭式解析解（Eqs. 49–52）。
  - $\alpha=2, D=2$：通过仿射变换（Lemma 1, p. 21）将椭圆支集映到单位圆盘，再转极坐标并用 Fubini 定理先对半径 $r\in[0,1]$ 解析积分（含 `erf`），将 2D 积分降为 $\theta\in[0,2\pi]$ 上的 1D 数值积分（Eqs. 59–81）。
- **证明深度评价**：极高。融合了测度论、泛函 Bregman 散度、信息几何（Amari/Naudts 变形指数族）与高维微积分，理论厚度远超常规深度学习论文。

### (3) 数值格式、编码、尺度与比特开销
- 全程 IEEE-754 **FP32** 浮点实现，重度依赖超越函数 `exp`、`erf`、矩阵求逆/行列式 $\det(\Sigma)$、$\Sigma^{1/2}$ 及极坐标数值求积。
- 压缩维度在**基函数个数 $N \ll L$**（如 IMDB $\bar{L}\approx 280$ 用 $N=32\text{--}128$ 个高斯 RBF，$\tilde{\sigma}\in\{0.1, 0.5\}$；NMT 用 $N=30$ 个 RBF，$\tilde{\sigma}\in\{0.03,0.1,0.3\}$；VQA $14\times 14=196$ 网格用 $N=100$ 个 2D RBF，$\tilde{\Sigma}=0.001 I$），而非比特宽度压缩；且组合注意力模式下**不增加神经网络参数量**（p. 7–8）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线预计算**：岭回归插值矩阵 $G = F^\top(FF^\top+\lambda I_N)^{-1} \in \mathbb{R}^{L\times N}$ 仅依赖离散采样位置与基函数，可按长度 $L$ 离线算好。
- **在线前反向**：
  - 编码插值 $B^* = H G$ 耗时 $O(D L N)$；
  - 连续注意力求 $r_j = \mathbb{E}_p[\psi_j(t)]$ 与 $c = B r$：1D $\alpha\in\{1,2\}$ 为 $O(N)$ 次 `erf`/`exp` 计算；2D $\alpha=2$ 需对每个基函数在 $\theta\in[0,2\pi]$ 上做 1D 数值积分（计算复杂度 $O(N \cdot Q_\theta)$，$Q_\theta$ 为求积节点数）；
  - 注意实际实现中（§4, p. 7–8），NMT 与 VQA 仍先跑了一遍离散注意力再用矩匹配得到 $(\mu, \Sigma)$，因此**并未消除离散注意力的 $O(L)$ 打分开销**！

### (5) 硬件/内核/系统实现
- 开源 PyTorch 代码（`deep-spin/mcan-vqa-continuous-attention`），基于 Joey-NMT 与 MCAN 框架；无 CUDA/Triton/RTL 定制核。
- 论文**未报告任何墙钟延迟、吞吐或显存实测对比数字**，仅在 Broader Impact（p. 10）口头声称训练计算/显存需求“似乎不会显著高于离散注意力”。

### (6) 实验规模、模型、基准与精确量化结果
- **任务 1：IMDB 情感分类（25K 训练 / 25K 测试，平均 280 词，BiLSTM+冻结 GloVe 840B，Table 1 p. 8 & App. H.1 Table 3）**：
  - Discrete softmax：`90.78%`；Discrete sparsemax：`90.58%`
  - Continuous softmax（$N=32/64/128$）：`90.20% / 90.68% / 90.52%`
  - Continuous sparsemax（$N=32/64/128$）：`90.52% / 89.63% / 90.90%`（超过离散基线）
  - Disc. + Cont. sparsemax（$N=32/64/128$）：`91.10%` / **`91.18%`** / `90.98%`（全场最佳，0 额外参数）
- **任务 2：IWSLT 2017 De→En 机器翻译（206K 训练，1 层 GRU+JoeyNMT，$N=30$ RBF，Fig. 2 caption p. 8 & App. H.2 Table 4）**：
  - Discrete softmax：`23.92` BLEU；Continuous softmax（组合）：`24.00` BLEU；Continuous sparsemax（组合）：**`24.25`** BLEU。
- **任务 3：VQA-v2 视觉问答（MCAN 6 层 8 头 + ResNet $14\times 14$ 网格，$N=100$ 2D RBF，Table 2 p. 9 & App. H.3 Table 5）**：
  - Test-Dev（Yes/No / Number / Other / Overall）：Discrete softmax `83.40 / 43.59 / 55.91 / 65.83` | 2D cont. softmax `83.40 / 44.80 / 55.88 / 65.96` | 2D cont. sparsemax `83.10 / 44.12 / 55.95 / 65.79`。
  - Test-Standard（Yes/No / Number / Other / Overall）：Discrete softmax `83.47 / 42.99 / 56.33 / 66.13` | 2D cont. softmax **`83.79 / 44.33 / 56.04 / 66.27`** | 2D cont. sparsemax `83.38 / 43.91 / 56.14 / 66.10`。

### (7) 对方方案的已知局限与盲区
1. **单峰假设导致多目标/远距多段任务失效**：作者在 §6 与 App. H Fig. 4（p. 25–26）诚实展示了失败案例——当问题需要同时关注图像中相距较远的两个目标（如数人头“How many men”）时，单个椭圆/抛物面无法覆盖多模态非连续区域。
2. **仅能处理低维连续空间（$D=1, 2$）与 $\alpha\in\{1,2\}$**：高维语义空间无法用极坐标求积或简单单峰抛物面刻画；且对一般 $\alpha\in(1,2)$ 无闭式积分。
3. **重度依赖超越函数与浮点数值求积**：`erf`、`exp`、矩阵平方根、极坐标数值积分完全无法直接落地低比特纯整数计算。
4. **实验规模陈旧且未脱离离散前端**：NMT 与 VQA 均先跑离散注意力做矩匹配提取 $(\mu, \Sigma)$，未在现代自回归 Transformer / LLM 上验证。

### (8) 与我方对应方案（主张 5.4 `Quad-Inner`）的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **数学深度与统一信息几何视野**：将有限支集稀疏映射推广至测度空间与变形指数族，并证明广义 $\beta$-协方差反传定理（Prop. 3），特别是 App. C 对“内部平移归一化 vs 外部乘法归一化”的严格区分，在理论高度上全面领先我方。
  2. **跨模态连续几何能力**：可直接输出 1D 连续时间段或 2D 连续椭圆支撑域，无需位置编码即可表达空间邻域连续性；我方 `Quad-Inner` 仅作用于离散 token 得分向量。
- **我方领先或具备真实窄增量之处**：
  1. **支持任意非连续多峰 token 稀疏选择**：`Quad-Inner` 在离散 logit 空间按 $s_j > s_{\max} - p$ 筛选，天然支持在数千 token 中任意挑选分散的远距关键点（如 4K NIAH 跨千 token 精准命中），不受单峰连续区间限制。
  2. **零超越函数、零积分、零浮点 + 真实 7B LLM 核级实测**：`2006.07214` 重度依赖 `erf`/`exp`/极坐标积分且无速度报告；我方 `Quad-Inner` 全纯整数移位与平方，零训练落地 7B LLM 并有微秒级融合 Triton 核实测。
- **本质重叠**：在“有限支集 / 零尾概率（light-tailed compact support）替代全支集指数核”的哲学层面重叠；在“连续域单峰密度 vs 离散域免训练纯整数 Softmax 近似”的具体数学与系统形态上高度独立/互补。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及对方向 A 的启示
- **判定建议**：主张 `5.4` **维持 `P`**，但建议在 `CLAIMS_VS_PRIOR_ART.md` 中指明：`2006.07214` 的主体是连续时空域（1D/2D）单峰紧支集密度（截断抛物线/抛物面），与我方 5.4 的直接近邻度低于 `1905.05702`/`1909.00015`，但其 **Appendix C 对变形指数族“外部乘法归一化 vs 内部平移归一化”的理论框架**正好为 `Quad-Inner` 提供了信息几何定位。
- **方向 A 启示**：
  - **理论发文侧**：可借用 `2006.07214` Appendix C 的分类框架，清晰界定“外部归一化有限支集核（$O(N)$、硬件免排序、可精确逼近存量 Softmax）”与“内部平移归一化 $\Omega$-RPM 核（$O(N\log N)$ 或迭代二分、严格变分最优）”的**计算复杂度–变分性质权衡边界**，避免审稿人把 `Quad-Inner` 误判为“简陋版 sparsemax”。

---

## 第四篇：`2401.18079` — *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*（Hooper et al.; NeurIPS 2024）

**已读页码**：`1–27 / 27`（正文 §1–§5 第 1–13 页 + 附录 A–S 第 14–27 页全文精读）

### (1) 核心问题与适用前提
- **核心问题**：长上下文（128K–10M）及批量生成推理中，KV Cache 取代权重成为绝对显存容量与显存带宽瓶颈（生成阶段因各请求上下文独立，KV 加载**在任何 batch size 下都受限于显存带宽**，§2.1 p. 3 & Fig. 1 p. 2）。既有量化方法在 4-bit 以下（3-bit / 2-bit）因 Key/Value 离群结构及 RoPE 通道混合而崩塌。
- **适用前提**：面向**存量预训练 RoPE Decoder-only LLM** 的训练后量化（PTQ，无需重训），需要少量校准数据（如 16 条 2K Wikitext-2 样本）离线计算对角 Fisher 敏感度、逐层非均匀查找表（LUT）及 Key 逐通道缩放因子/零点/离群阈值。

### (2) 数学原理、精确公式/定理与证明深度
- **Pre-RoPE 逐通道 Key 分布机理（§3.1–3.2, Fig. 2 p. 4; App. C Eqs. 2–3, pp. 15–16）**：
  - 实证揭示 Key 激活在施加 RoPE 之前（$K_n = W_k x_n$）沿固定通道存在跨 token 一致的大幅离群通道；施加位置相关 2D 旋转 $R_{\theta,n}^d$ 后，不同量级的通道对 $(x_i, x_{i+d/2})$ 按位置角度 $n\theta_i$ 动态混合，破坏跨 token 的通道量级一致性，导致低比特逐通道量化恶化。
  - 利用与 HuggingFace LLaMA 等价的逐元素 RoPE 展开式（App. C Eq. 3）：$x \odot \cos(\theta n) + \mathrm{rotate\_half}(x) \odot \sin(\theta n)$，在反量化后实时融合计算 RoPE。
  - **关键反证边界（App. P, Table 20, p. 25）**：明确证明若采用 **per-token** 量化 Key，则 **Post-RoPE 反而优于 Pre-RoPE**（LLaMA-7B int3: `10.87` vs `14.68`），因为旋转把单个超大通道能量分散到小通道上缓解了 token 内动态范围畸变！Pre-RoPE 仅在利用**跨 token 通道结构**（per-channel 量化或跨 token 子空间结构）时成立。
- **带缩放因子的对角 Fisher 加权非均匀量化目标（§3.3, Eq. 1; App. D–E, Eqs. 4–7, pp. 16–17）**：
  - 由一阶泰勒展开与零均值独立扰动假设（App. D）得损失微扰期望 $\mathbb{E}[|\Delta L|^2] \approx \sum_i J_i^2 \mathbb{E}[\Delta A_i^2] = \sum_i F_{ii} (A_i - Q(A_i))^2$；
  - 结合逐向量仿射归一化 $A_{i,\mathrm{norm}} = (A_i - z_i)/s_i$（Eq. 4–5），因误差被 $s_i$ 放大（$\Delta A_i = s_i \Delta A_{i,\mathrm{norm}}$），导出**缩放修正后的 Fisher 加权 1D k-means 目标（Eq. 7）**：
    $$Q(A)^* \simeq \arg\min_Q \sum_{i=1}^N F_{ii} s_i^2 \left(A_{i,\mathrm{norm}} - Q(A_{i,\mathrm{norm}})\right)^2$$
  - 消融证明计入 $s_i^2$ 项稳定优于仅 Fisher 加权与无权 k-means（App. I Table 11, p. 19）。
- **逐向量稠密+稀疏分解与 Attention Sink 保护（§3.4–3.5, App. F/J/K）**：
  - 99% 元素落在极窄动态范围内（App. F Fig. 4），对每个通道（Key）/ 每个 token（Value）独立设上下截断阈值剥离 1% 离群值（per-vector 显著优于 per-matrix）；同时保持第 0 个 Attention Sink token 为 FP16 并在校准阶段排除它。
- **证明深度评价**：中等偏实用系统向（一阶对角 Fisher 近似属标准 PTQ 推导，非严密定理证明；但物理机理诊断、正反消融与边界揭示极为扎实彻底）。

### (3) 数值格式、编码、尺度与比特开销
- **密集分量**：2 / 3 / 4-bit 索引，查**每层共享 1 份**的非均匀 FP16 LUT（`nuq2/3/4`，仅 $2^b$ 个表项，支持广播复用）。
- **缩放因子与零点**：Key 逐通道离线校准 FP16 `scale` + FP16 `zero-point`（App. G 指出部分 Key 通道全正或全负，不能舍入到低比特整数零点）；Value 逐 token 在线计算 FP16 `scale` + `zero-point`。均摊开销仅 `0.00–0.02` bit/elem（@128K）。
- **稀疏离群分量（1% 稀疏度）**：Key 采用 **CSC**（按列/token 追加，无需搬移中间元素），Value 采用 **CSR**（按行/token 追加，App. R pp. 25–26）；外层指针 32-bit（支持超长序列），内层索引 16-bit，数值 FP16 16-bit。1% 离群值使平均比特增加约 **`+0.32–0.35 bit`**（`nuq4-1%` = `4.32–4.35b`，`3.7×` 压缩；`nuq3-1%` = `3.32–3.35b`，`4.8×` 压缩；`nuq2-1%` = `2.32–2.35b`，`6.9×` 压缩）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线校准（App. L, Table 16, p. 21，LLaMA-65B，16×2K 样本）**：
  - 计算对角 Fisher 信息：8×A100-80GB 上仅 **`2.8 min`**；
  - 逐层 k-means 校准（CPU Xeon Gold 6442Y，各层独立可并行）：4-bit `4.5 min/层`、3-bit `2.7 min/层`、2-bit `1.9 min/层`（串行最慢 < 6 小时，并行几分钟）。
- **在线生成步（每新增 1 token）**：
  - **Key**：直接使用离线校准的 per-channel 缩放与离群阈值（Table 14 证明加入 1% 离群隔离后离线校准与在线校准 PPL 完全持平：`5.75 vs 5.75`），避免在线重算历史通道尺度（Fig. 5）。
  - **Value**：在线对长度 4096 向量做 1% `topk` 找阈值；Table 15（p. 21）发现 **CPU 做 `topk` 仅 `0.026 ms`**（比 GPU `0.088 ms` 快 3.4×），通过先算 V 投影再把 V `topk` 卸载到 CPU 与 GPU 侧 Q/K 投影并行，总耗时 `0.173 ms` vs 原投影 `0.172 ms`（几乎零额外开销！）。
- **解码复杂度**：每步 Key/Value 仍是全序列 $O(l \cdot d)$ 线性扫描（不做 token 驱逐），但访存带宽降为 `3.7×–6.9×` 分之一。

### (5) 硬件/内核/系统实现
- **定制 4-bit LUT CUDA 核 + 融合实时 RoPE + 负载均衡 SpMV（§3.7, §4.4 Table 6 p. 10, App. R Table 22 p. 26）**：
  - 密集核与稀疏核（按 Flegar & Quintana-Ortí 2017 / SqueezeLLM 策略每线程分配 10 个非零元以解决线程负载不均）单次启动融合累加；全算术在 **FP16** 中执行；因共享逐层 LUT + 逐向量缩放广播，完美化解了“量化维度与 MatVec 归约维度正交”的查表冲突（App. R p. 26）。
- **真机微秒级延迟（NVIDIA A6000，LLaMA-2-7B-32K，bs=1，Table 6 & Table 22）**：
  - **Key MatVec（含新 token RoPE）**：
    - `l=2K`：FP16 `33.3 µs` vs `nuq4-1%` **`25.6 µs`**（`1.30×`；Pack `4.5` + Dense `13.0` + Sparse `8.1`）
    - `l=4K`：FP16 `59.1 µs` vs `nuq4-1%` **`39.9 µs`**（`1.48×`；Pack `4.5` + Dense `24.1` + Sparse `11.2`）
    - `l=16K`：FP16 `219.4 µs` vs `nuq4-1%` **`126.3 µs`**（**`1.74×`**；Pack `4.5` + Dense `87.6` + Sparse `34.2`）
  - **Value MatVec**：
    - `l=2K`：FP16 `26.0 µs` vs `nuq4-1%` **`22.1 µs`**（`1.18×`；Pack `4.1` + Dense `10.0` + Sparse `7.9`）
    - `l=4K`：FP16 `50.2 µs` vs `nuq4-1%` **`37.9 µs`**（`1.32×`；Pack `4.1` + Dense `17.8` + Sparse `15.9`）
    - `l=16K`：FP16 `203.7 µs` vs `nuq4-1%` **`124.5 µs`**（**`1.64×`**；Pack `4.1` + Dense `62.0` + Sparse `58.2`）

### (6) 实验规模、模型、基准与精确量化结果
- **10 款主流大模型（7B–70B）**：LLaMA-7B/13B/30B/65B、Llama-2-7B/13B/70B、Llama-3-8B/70B、Mistral-7B。
- **Wikitext-2 & C4 全量 PPL（Table 1 p. 7; App. O Tables 18–19 pp. 23–24）**：
  - `KVQuant-4bit-1%`（`4.32–4.35b`）：全 10 模型 Wikitext-2 退化 **`< 0.02`**（LLaMA-7B `5.68→5.69`，Llama-3-8B `5.54→5.56`，Llama-3-70B `2.59→2.60`）。
  - `KVQuant-3bit-1%`（`3.32–3.35b`，`4.8×` 压缩）：全 10 模型 Wikitext-2 & C4 退化 **`< 0.1`**（LLaMA-7B `5.68→5.75`，Llama-3-8B `5.54→5.64`，Llama-3-70B `2.59→2.63`；完胜 int3 `125/158`、FlexGen-3bit `6.38/3.23`）。
  - `KVQuant-2bit-1%`（`2.32–2.35b`，`6.9×` 压缩）：全 10 模型 Wikitext-2 退化 **`< 0.5`**（LLaMA-7B `6.01`，Llama-3-8B `6.04`，Llama-3-70B `2.82`；完胜 FlexGen-2bit `57.82/43.69`）。
- **逐项累加消融（Fig. 1 p. 2, Tables 9–13, LLaMA-7B 3-bit Wikitext-2）**：`int3 PT` `10.87` $\xrightarrow{\text{PC-Key}}$ `7.05`（`-3.82`）$\xrightarrow{\text{Pre-RoPE}}$ `6.23`（`-0.82`）$\xrightarrow{\text{nuq3}}$ `5.94`（`-0.29`）$\xrightarrow{\text{1\% PV 离群}}$ `5.75`（`-0.19`，仅差 FP16 `5.68` `0.07`）。同时表 13 揭示 Attention Sink 在 2-bit 无稀疏时极为关键（Llama-3-8B `nuq2` 从 `16.63` 降至 `7.04`）。
- **长上下文实战（32K，LLaMA-2-7B-32K & Llama-2-70B-32K，Tables 2–4 pp. 8–9）**：
  - **Passkey（Table 2, 50 样本）**：7B-32K `nuq3-1%`（`3.33b`）在 4K–32K **`100%`**（2K `98%`），`nuq2-1%`（`2.33b`）在 32K 仍 **`100%`**（KIVI-2 `3.05b` 仅 `70%`）；70B-32K `nuq3-1%` 全程 **`100%`**。
  - **LongBench 16 项均值（Table 3, 31.5K）**：FP16 `31.96` | `KVQuant-3bit-1%`（`3.33b`）**`31.21`** | KIVI-2（`3.17b`）`30.04`。
  - **RULER 13 项均值（Table 4, 32K）**：FP16 `56.40` | `KVQuant-3bit-1%`（`3.33b`）**`53.65`** | KIVI-2（`3.05b`）`39.78`（高出近 14 个百分点！）。
- **联合权重 SqueezeLLM 量化（Table 5 p. 10）**：`w4-s45 + nuq4-1%` 仅额外增 `+0.02 / +0.01` PPL（7B/13B）。
- **极限显存容量推算（App. A Table 8 p. 15）**：`nuq2` 可让 LLaMA-7B 在单张 A100-80GB 上承载 **1M** 上下文（KV 占 `64.1 GB`），8 卡承载 **10M** 上下文（`611.5 GB`）。
- **跨域校准鲁棒性（App. Q Table 21 p. 25）**：Wikitext-2 与 C4 交叉校准 PPL 几乎完全一致（`5.75 vs 5.75`，`7.13 vs 7.13`）。

### (7) 对方方案的已知局限与盲区
1. **Prefill 阶段未优化与稀疏矩阵动态重分配开销（App. S, p. 27）**：作者承认当前仅测了生成阶段 MatVec，未测 Prefill 批量压缩开销；且端到端实现中每次追加新 token 需拷贝重分配整个 CSC/CSR 稀疏矩阵（需改为分块分配）。
2. **引入复杂的非规则硬件负担**：非均匀 LUT 查表 + 均衡 CSR/CSC SpMV + CPU 异构卸载 `topk` + 全 FP16 算术，在纯整数确定性芯片上极难映射，且 **1% 稀疏核在 16K 下吃掉了 Value 总延迟的 46.7%（`58.2 / 124.5 µs`）**！
3. **仅靠量化压缩，未消除 $O(l)$ 序列长度增长**：KV 仍随上下文长度线性膨胀，无法像驱逐/状态压缩那样压缩重复冗余语义。
4. **不做端到端确定性/零漂移保证**：全部计算仍在不可结合的 FP16 中完成。

### (8) 与我方对应方案（主张 5.5 反 RoPE `IntRLS-Ω` 门控）的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **Pre-RoPE 物理诊断优先权与广度**：KVQuant 早在 2024 年即系统诊断并量化验证了 RoPE 破坏跨 token Key 通道结构的问题，并给出正反消融（Table 10 vs Table 20），且在 10 款 7B–70B 模型 + Wikitext-2/C4/Passkey/LongBench/RULER 32K 上全面验证；我方 5.5 仅有单模型（`Qwen2.5-7B-Instruct`）合成重复干草堆 4K NIAH 实验。
  2. **数量级碾压的内核工程成熟度**：KVQuant 拥有融合实时 RoPE 的真机 CUDA 核（16K Key 总延迟 `126.3 µs`，单 token 打包 `4.5 µs`）；我方 `score_prerope_subspace_novelty_int64`（`int_rls_memory.py` L629–666）目前仍是纯 Python `for t in range(T_len)` 串行循环，单条 4K 序列耗时 **`3.65 s`**，差距逾 4 个数量级！
  3. **真实长文档无损普适性**：KVQuant 在信息高度非重复的 LongBench / RULER 上稳定保分；我方 `IntRLS-Ω` 门控在真实非重复长文档（语义有效秩接近 $D=128$）下尚未验证，预期面临子空间饱和退化。
- **我方领先或具备真实窄增量之处**：
  1. **问题定位差异（子空间新颖性驱逐 vs 逐通道标量量化）**：KVQuant 保留全部 $T$ 个 token 仅靠降比特压缩；我方利用 Pre-RoPE / 反 RoPE 恢复低维语义子空间坍缩，驱动纯 `int64` RLS 正交新颖性传感器 $\gamma_t = k_t^\top Q_{t-1} k_t$ 实现**免训练 token 级驱逐/L2 路由**（在重复干草堆场景下无需校准即可实现 `9.0×` token 数压缩且完胜欧氏距离 `‖k-m‖`）。
  2. **100% 零浮点纯整数确定性与规则访存**：我方 `IntRLS-Ω` + `BitPlane-INT4` L2 完全摒弃了非均匀 LUT、不规则 CSR/CSC SpMV 与 CPU `topk` 卸载，全链路零浮点且支持 $O(1)$ 零拷贝丢弃 Plane 1。
- **本质重叠**：核心物理洞见——**“RoPE 旋转破坏了跨 token 的 Key 结构不变性，必须回到 Pre-RoPE 空间才能提取/利用原始通道或子空间结构”**——已被 KVQuant（及后续 Pre-RoPE 低秩 KV 文献）完全覆盖。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及对方向 A 的启示
- **判定建议**：主张 `5.5` **维持 `P / U`**，并在表注中强化两点：① 明确 `2401.18079`（KVQuant）在“Pre-RoPE 恢复 Key 跨 token 结构”这一物理前提上构成直接先驱，我方仅在“将 Pre-RoPE 接到免训练 RLS 杠杆分数门控”上有窄应用增量；② 补记我方 `score_prerope_subspace_novelty_int64` 存在 **$O(T D^2)$ Python 串行循环（3.65s @ 4K）**与 **真实非重复长文档（LongBench/RULER）未测**的双重 `U` 级硬缺口。
- **方向 A 启示**：
  - **硬件/系统协同启发（高价值消融机会！）**：KVQuant 为了对付离群值不得不养一套昂贵的 1% CSR/CSC SpMV 引擎（占 Value 16K 延迟的 **46.7%**！）。将 KVQuant 的 **Pre-RoPE 逐通道 + Attention-Sink 保留** 与我方的 **`H128` 哈达玛旋转 + 无洞 Radix-16 位平面** 组合，有望在**完全砍掉 CSR/CSC 稀疏引擎和 LUT** 的前提下逼近 KVQuant-3bit-1% 精度——这正是纯整数硬件最干净的 KV 路线！
  - **理论/算法补课**：必须把 `score_prerope_subspace_novelty_int64` 从逐 token 循环升级为**分块 Woodbury 矩阵恒等式融合 Triton 纯整数核**，并在 RULER 32K + LongBench 上直接对标 KVQuant（Table 3–4），同时用有效秩 $\mathrm{erank}(K_{\mathrm{pre}})$ 刻画 $D=128$ 子空间饱和的定量失效边界。

---

## 第五篇：`2503.01586` — *EliteKV: Scalable KV Cache Compression via RoPE Frequency Selection and Joint Low-Rank Projection*（Zhou et al.; Fudan Univ., Mar 2025）

**已读页码**：`1–13 / 13`（正文 §1–§6 + Limitations 第 1–12 页 + 附录 A/B/C 第 12–13 页全文精读）

### (1) 核心问题与适用前提
- **核心问题**：主流基于 SVD 的低秩 KV 压缩方法（Palu、ShadowKV、LoRC）受困于 RoPE 的位置相关性（文中称为“非线性”），无法把上投影矩阵 $B^k$ 静态吸收进查询/键权重来直接缓存低维旋转后状态，被迫缓存旋转前隐状态 $x A_k$ 并在每次解码时对所有历史 KV 重新执行 RoPE，引入额外解码算力开销（§1 p. 1 & §5 p. 8）。
- **适用前提**：面向**已预训练的 RoPE Transformer 模型**进行**结构剪枝改造 + 持续预训练（uptraining）**——需要访问与原模型同质量的大规模预训练语料（如 RefinedWeb），并耗费约 `0.6%` 原始预训练 token 量（对 LLaMA2 的 2T 语料即约 `12B` tokens）在 H100 集群上 uptraining 恢复精度。

### (2) 数学原理、精确公式/定理与证明深度
- **RoPE 频率拆分与 `RoPElite`（§2.2, Eq. 1a–1b; §3.1, Algorithm 1, pp. 2–4）**：
  - 将每头 $d_h$ 维的 $d_h/2$ 个 2D RoPE 频率对记为集合 $I$，用贪心搜索为每个注意力头挑出对注意力得分影响最大的前 $r$ 个“精英频率对” $I_r^e \subset I$，**彻底移除其余 $I \setminus I_r^e$ 维度上的 RoPE 旋转**，使注意力得分变为：
    $$s_m[n] = \sum_{i \in I_r^e} q_{m,i} R((m-n)\theta_i) k_{n,i}^\top + \sum_{i \in I \setminus I_r^e} q_{m,i} k_{n,i}^\top$$
  - 从而对非旋转部分 $I \setminus I_r^e$ 恢复跨 token 线性性，允许将低秩上投影矩阵像 DeepSeek MLA 一样吸收进投影计算，**解码期零重算 RoPE**。
- **跨头跨 K/V 的联合低秩分解 `J-LRD`（§3.2, Eq. 2 & Fig. 4, pp. 4–5）**：
  - 将同层全部 $n_h$ 个头的无 RoPE 键权重与全部值权重横向拼接：
    $$W_{kv} = \left[W_{\hat{e}, 0:n_h-1}^k,\; W_{0:n_h-1}^v\right] \approx A_{kv} B^{kv} = A_{kv} \left[B_J^k,\; B_J^v\right]$$
    其中 $A_{kv} \in \mathbb{R}^{d \times d_{c_{kv}}}$，$B_J^k \in \mathbb{R}^{d_{c_{kv}} \times (d_h n_h - 2 r n_h)}$，$B_J^v \in \mathbb{R}^{d_{c_{kv}} \times (d_h n_h)}$。
  - 推理期每 token 每层仅缓存共享隐向量 $c_{kv} = x A_{kv} \in \mathbb{R}^{d_{c_{kv}}}$ 与已旋转精英键 $k_e \in \mathbb{R}^{2 r n_h}$。
  - **精确存储/参数代数式（§3.2, p. 5，MHA 假设 $d = d_h n_h$）**：
    - `S-LRD`（K/V 分离 SVD）：KV 缓存 = $2 r n_h + d_{c_k} + d_{c_v}$；参数量 = $(2 d_{c_k} + 2 d_{c_v} + 2 r n_h)d - 2 d_{c_k} r n_h$。
    - `J-LRD`（K/V 联合 SVD）：KV 缓存 = **$2 r n_h + d_{c_{kv}}$**；参数量 = **$2 r n_h d + 3 d_{c_{kv}} d - 2 d_{c_{kv}} r n_h$**。
- **证明深度评价**：低（纯启发式贪心算法 + 标准 SVD 矩阵分解 + 代数维度核算，无任何定理或误差上界证明；另外文中反复将 RoPE 这类线性正交算子称作“nonlinear”在数学术语上不够严谨——本质障碍是**位置依赖的不可交换性** $R(t) B^\top \neq B^\top R'(t)$，而非算子本身的非线性）。

### (3) 数值格式、编码、尺度与比特开销
- 全程标准高精度浮点训练/推理（未涉及任何低比特量化；作者在 §4.3.3 p. 7 明确表示当目标 KV 低于 25% 时建议与 KVQuant/KIVI/Atom 等量化正交叠加）。
- 压缩手段完全是**维度缩减**（每 token 缓存元素数从 $2 d_h n_h$ 压缩至 $2 r n_h + d_{c_{kv}}$，如 50% / 34.4% / 28.1% / 25% / 21.9% / 12.5%）。
- 硬件对齐约束（App. C, pp. 12–13）：强制 $d_{c_{kv}}$ 为 128 的整数倍（适配 Tensor Core），且强制总参数量不增加。

### (4) 核心算法、在线/离线开销与复杂度
- **离线 `RoPElite` 贪心搜索（Algorithm 1 p. 3 & App. B p. 12）**：
  - 迭代 $i=1,\dots,r$，每轮枚举剩余频率对 $j \in I_{\hat{e}, i-1}$，计算叠加该频率对后的注意力得分与原始全 RoPE 得分的 $L_1$ 距离 $\|s - s'\|_1$，贪心选距离最小者加入精英集。
  - 利用跨层（仍传原 RoPE 得分以解耦层间依赖）和跨头并行，时间复杂度为 **$O(r h_d)$ 次前向传播**，与层数 $l$ 和头数 $n_h$ 无关。
- **离线 SVD + 维度配比筛选 + Uptraining**：对 $W_{kv}$ 做一次 SVD 初始化，按 App. C 规则在验证集上挑低 PPL 配置，再在 H100 集群上用 AdamW（$\beta=[0.9,0.95]$，wd=0.1，恒定最小 LR）+ ZeRO-2（512×4096 ≈ 2.1M tokens/步）持续预训练 `< 0.6%` 原始 token（对 LLaMA2 约 12B tokens，算力成本高昂）。
- **在线解码**：无运行时 RoPE 重算开销（精英 $2r$ 维旋转后直接入 cache，其余 $c_{kv}$ 无需 RoPE），且可通过矩阵吸收像 MLA 一样减少访存。

### (5) 硬件/内核/系统实现
- 开源训练与改造代码（`CiaranZhou/EliteKV`），基于 H100 + DeepSpeed ZeRO-2 训练与 `lm-evaluation-harness` 评测。
- **零推理系统/内核实测**：论文**完全没有实现自定义推理 CUDA/Triton 内核，也没有报告任何端到端吞吐、TTFT、TPOT 延迟或真实显存峰值实测数据**（仅给出了理论 KV cache 元素比例）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型**：LLaMA2-7B（主实验）与 LLaMA2-13B（缩放实验），uptraining 数据为 RefinedWeb。
- **8 项下游任务评测（Table 1, p. 7，Arc-C/Arc-E/BoolQ/HS/OB/WG 0-shot + GSM8K 8-shot + TriviaQA 5-shot）**：
  - **LLaMA2-7B 原始（100% KV）**：Avg.(6) `64.50` | Avg.(8) **`58.14`**（GSM8K `14.18`，TriviaQA `63.99`）。
  - **50.0% KV**：GQA Avg.(8) `55.33`（GSM `8.04`）vs EliteKV **`57.72`**（GSM `11.22`）。
  - **28.1% KV**：EliteKV Avg.(6) `64.47` | Avg.(8) **`57.71`**（仅降 `-0.43`）。
  - **25.0% KV（4× 压缩）**：GQA Avg.(8) `52.59`（GSM 崩至 `3.11`）vs EliteKV Avg.(6) `63.89` | Avg.(8) **`57.30`**（GSM `12.51`，仅降 `-0.84`）。
  - **12.5% KV（8× 压缩）**：GQA Avg.(8) `50.31`（GSM `2.05`）vs EliteKV Avg.(8) **`55.67`**（GSM `9.40`，**反超 50% KV 的 GQA `55.33`**！）。
- **`RoPElite` 频率选择消融（Table 2, p. 7，`<0.1%` uptraining，原模型 `58.14`）**：
  - $r=32$：Uniform `58.33` | Contribution（L2 范数）`58.24` | RoPElite **`58.54`**
  - $r=16$：Uniform `58.11` | Contribution `58.30` | RoPElite **`58.62`**
  - $r=8$：Uniform `57.69` | Contribution `58.00` | RoPElite **`58.45`**
  - $r=4$：Uniform `57.49` | Contribution `57.84` | RoPElite **`58.16`**（每头仅留 4 个频率对 = 8 维 RoPE 即恢复并略超原模型！）。
- **关键机理发现（Fig. 2 p. 4 & App. A Fig. 8 p. 13）**：揭示 4 类头级频率偏好——高频集中在浅层（如 L0H22/L0H31），深层绝大多数头偏中低频，移除非关键频率维度甚至像去掉高斯噪声一样略微提升得分。
- **`J-LRD` vs `S-LRD`（Fig. 5, p. 7）**：同等 KV 比例与零新增参数约束下，`J-LRD` 在全部 $r\in\{4,8,16,32\}$ 上 PPL 全面碾压 `S-LRD`。
- **模型缩放（Fig. 7, p. 8）**：LLaMA2-13B 比 7B 收敛更快，不同规模下相对掉点收敛上界基本一致。

### (7) 对方方案的已知局限与盲区
1. **高昂的持续预训练门槛（Limitations, p. 9）**：必须用同分布高质量预训练语料 uptraining；对 15T token 充分训练的现代闭源语料模型（如 Llama-3、Qwen2.5），需消耗海量 token 且往往无法获取匹配语料。
2. **完全缺失长上下文评测（重大盲区！）**：论文删掉了每头高达 75%–93.75% 的 RoPE 位置频率维度，却**一项长上下文基准（Passkey / NIAH / LongBench / RULER / 长文本 PPL）都没跑**！在 4K 以下短题（Arc/BoolQ/HS）上保分不能证明长距离位置检索未受损。
3. **未验证 GQA 模型与零推理延迟数据**：仅测试了老旧的 MHA 模型（LLaMA2-7B/13B），未在已高度压缩 KV 的现代 GQA 模型（Llama-3 / Qwen2.5）上检验还剩多少低秩冗余；也无任何推理内核速度报告。
4. **头级异构频率索引带来内核访存复杂性**：每个头选出的 $r$ 个精英频率对位置不同（Fig. 2/8），推理期需对 $W_q, W_k$ 行重排或动态 gather 才能保持高 Tensor Core 效率。

### (8) 与我方对应方案（主张 5.5 反 RoPE `IntRLS-Ω` 门控）的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **通用下游基准验证规模与零解码重算优势**：EliteKV 在 7B & 13B 模型的 8 项标准通用能力基准（含 GSM8K 推理与 TriviaQA 知识）上系统验证了 `4×–8×` 真实 KV 压缩；且通过永久剥离非精英维度 RoPE，**彻底消除了推理期重算或反算 RoPE 的计算开销**。
  2. **揭示了可操作的 RoPE 频谱稀疏规律**：证明每头只需保留 4–8 个精英频率对即可维持常规语义/推理能力，大幅缩小了“受 RoPE 旋转污染”的维度比例。
- **我方领先或具备真实窄增量之处**：
  1. **100% 免训练（Zero-Uptraining）且不破坏完整长程 RoPE 频谱**：我方 5.5 直接对任意存量 GQA/MHA 模型（如 `Qwen2.5-7B-Instruct`）做精确可逆双射反 RoPE $R(-t)$ 提取子空间新颖性，无需 12B token 的 H100 集群 uptraining，也无需永久阉割任何 RoPE 频率通道。
  2. **原生纯整数 + 端到端 4K NIAH 检索验证**：我方至少在 4K NIAH 上实测了精确数字召回（EliteKV 连 4K NIAH 都没测），且门控全程纯 `int64` 零浮点。
- **本质重叠与核心分歧**：
  - **重叠**：均直面“RoPE 位置旋转破坏了 Key 的跨 token 线性/低秩子空间结构”这一同一核心瓶颈（该瓶颈在 EliteKV 引用的 Palu/ShadowKV/LoRC 中已属领域共识）。
  - **分歧**：EliteKV 选择**“改架构 + uptraining 永久去 RoPE”**换取解码零重算与静态低秩投影（类似后改造版 MLA）；我方 5.5 选择**“免训练逆旋转 $R(-t)$ + 动态在线子空间新颖性驱逐”**。二者技术路线并不重合，甚至可正交组合（在 EliteKV 的无 RoPE 共享隐空间 $c_{kv}$ 上直接运行免反 RoPE 的 `IntRLS-Ω` 门控！）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及对方向 A 的启示
- **判定建议**：主张 `5.5` **维持 `P / U`**，但建议修正表中的先驱表述精度：明确 **KVQuant (`2401.18079`) + Palu/ShadowKV/LoRC** 是“Pre-RoPE 恢复 Key 通道/低秩结构”的直接先驱，而 **EliteKV (`2503.01586`)** 则是“频率选择去 RoPE + uptraining 联合低秩”的结构改造路线（并非做反 RoPE），其与我方 5.5 是竞争/互补关系而非简单重复。
- **方向 A 启示**：
  - **下一代原生整数芯片与自研大模型（极强启示！）**：我方目前在存量 RoPE 模型上做反 RoPE 属于“被迫给旧范式打补丁”（既有逆旋转开销又有 Softmax 耦合）。EliteKV 的 `RoPElite`（每头仅需 4–8 个频率对）+ DeepSeek MLA 的解耦位置通道指向了**下一代纯整数原生模型的最优架构解**：从预训练伊始就将 Key 拆为极窄的整数 RoPE 位置切片（如 8–16 维）+ 主体**无 RoPE 语义隐向量** $c_{kv}$——这样主体缓存天然位于低维语义子空间，既能直接跑 `BitPlane-INT4` 压缩，又能零逆旋转地直接接入硬件化 `IntRLS-Ω` 子空间门控，实现真正的**无耦合自洽架构**！

---

## 横向全维度对比总表（我方 5.4 / 5.5 vs 5 篇先驱文献）

| 维度 | 我方 5.4 (`Quad-Inner`) | `1905.05702` ($\alpha$-entmax) | `1909.00015` (Adapt. Sparse Trans.) | `2006.07214` (Cont. Sparse Attn) | 我方 5.5 (反 RoPE `IntRLS-Ω`) | `2401.18079` (KVQuant) | `2503.01586` (EliteKV) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心任务与定位** | 存量 Softmax LLM 免训练纯整数有限支集注意力核 | seq2seq 稀疏注意力与稀疏输出层（可训练） | 多头 Transformer 逐头可学习稀疏度 $\alpha_{i,j}^t$ | 1D/2D 连续域紧支集稀疏注意力 | 存量 RoPE LLM 免训练反 RoPE 子空间新颖性驱逐门控 | 存量 RoPE LLM 2–4bit KV Cache 训练后量化 | RoPE 频率剪枝 + 联合低秩 KV 压缩 + Uptraining |
| **核心数学机制** | $\mathbf{1}_{x>-p}(1+\frac{x}{p}+\frac{x^2}{2p^2})^p / \sum$；$O(1/p^2)$ 消偏；**$x=-p$ 处跳变 $2^{-p}$** | Tsallis $\alpha$-熵变分 + Fenchel-Young 损失 $L_\alpha$ + Prop 1–3 解析雅可比/精确根 | Prop 1 隐函数微分 $\partial p^*/\partial\alpha$（$\alpha=1$ 双洛必达） | 测度空间 $\Omega$-RPM、截断抛物线/面、Prop 3 广义 $\beta$-协方差 | $k^{\mathrm{raw}}=R(-t)k^{\mathrm{RoPE}}$ + Sherman-Morrison 杠杆分数 $\gamma_t = k_t^\top Q_{t-1}k_t$ | Pre-RoPE 逐通道 Key + 缩放 Fisher 加权 `nuqX` + 1% 逐向量离群 + Sink FP16 | `RoPElite` 贪心保 top-$r$ 频率 + `J-LRD` $W_{kv}\approx A_{kv}[B_J^k, B_J^v]$ |
| **是否需要训练 / 校准** | **零训练、零校准** | 需端到端训练 | 需端到端训练 | 需端到端训练 | **零训练、零校准** | 免训练，需少量离线校准（16×2K 样本，数分钟） | **需 uptraining**（`<0.6%` 预训练 token，~12B） |
| **数值格式与比特开销** | 动态 `Q8..Q52` 纯 `int64`（AST 0 浮点） | FP32 浮点 | FP32 浮点（+144 标量） | FP32 浮点（$N\ll L$ RBF） | 动态 `Q8..Q52` 纯 `int64`（状态 $Q_t \in \mathbb{Z}^{D\times D}$） | 2/3/4b LUT + FP16 尺度/零点 + 1% CSR/CSC（+0.33b，总 `2.33–4.35b`） | FP16/BF16 浮点，维度压缩至 `12.5%–50%` KV |
| **核心计算复杂度** | **$O(N)$** 免排序（1 乘 + $k$ 平方 + 1 除） | `1.5-entmax`: $O(d\log d)$ 排序；通用 $\alpha$: $O(Td)$ 二分 | `1.5`: $O(m\log m)$；自适应 $\alpha$: $O(Tm)$ 二分 | 1D 闭式 `erf` $O(N)$；2D 极坐标 1D 求积 $O(NQ_\theta)$ | **$O(T D^2)$ 串行**（当前 Python 循环无分块并行） | 生成每步 $O(l d)$（访存降 `3.7×–6.9×`）；离线数分钟 | 离线 `RoPElite` $O(r h_d)$ 前向；解码零 RoPE 重算 |
| **硬件/内核实测** | 融合 Triton 纯 `int64` 核，`0 ULP`，`[512×512]` `84–87 µs` | PyTorch 原生 GPU（GTX 1080）：`1.5` 达 89.7%、二分达 72.4% Softmax 速度 | PyTorch GPU：`1.5` 达 90%、自适应达 75% Softmax 速度 | PyTorch 原生，**无延迟/吞吐实测** | 无融合 Triton 核，28 层 4K 门控耗时 **`3.65 s`** | 定制 4b LUT+融合 RoPE+均衡 SpMV CUDA 核（A6000 16K Key `126.3 µs`, **`1.74×`**; Val `124.5 µs`, **`1.64×`**） | 无定制推理核，**无延迟/吞吐实测** |
| **实验规模与代表指标** | `Qwen2.5-7B` 1 模型：MMLU-128 KL `0.00445` (Top-1 `95.31%`)，4K NIAH 稀疏 `97.5%` | BiLSTM：SIGMORPHON 86/102 语 +2.48pp（87% 精确束证书）；NMT 6 方向全胜 | Transformer-Base 6L8H：4 NMT 基准，WMT14 EN→DE **`+0.91` BLEU** | BiLSTM IMDB `91.18%`；GRU NMT `24.25`；MCAN VQA-v2 `66.10/66.27` | `Qwen2.5-7B` 1 模型：合成重复干草堆 4K NIAH 48/48 命中、`9.0×` 压缩还原 | **10 款 7B–70B 模型**：3b-1% 全量 PPL `<0.1`、LongBench `31.21`、RULER 32K `53.65`（超 KIVI +14%）、1M/10M 容量 | LLaMA2-7B/13B：8 项短文本基准，25% KV 仅掉 `-0.84`（`57.30` vs GQA `52.59`），12.5% 超 GQA@50% |
| **最大已知局限** | $x=-p$ 处跳变 $2^{-p}$ 不连续；无反传训练；仅单模型小集测试 | 仅 RNN；需重训；排序/二分难流式化 | 无真稀疏加速；仅 6L NMT；解码器偏稠密 | 仅单峰（多目标计数失效）；重度依赖 `erf`/求积；依赖离散前端 | 串行 `3.65s` 太慢；无真实非重复长文档评测；$D=128$ 子空间饱和风险 | 1% SpMV 占 Value 延迟 47%；稀疏矩阵追加拷贝；全 FP16 算术；未压 token 数 | 需 12B 级高质量语料 uptraining；**零长上下文评测**；未测 GQA；无推理延迟 |
| **对 `CLAIMS_VS_PRIOR_ART.md` 判定** | **维持 `P`**（补记边界跳变缺陷与免训练纯整数 $O(N)$ 窄增量） | 直接先驱（有限支集稀疏注意力） | 直接先驱（Transformer 稀疏注意力） | 理论先驱（连续紧支集 & App. C 归一化分类） | **维持 `P / U`**（补记 3.65s 串行硬伤与 KVQuant/Palu 直接先驱定位） | 直接先驱（Pre-RoPE Key 结构诊断与 CUDA 融合实现） | 竞争/互补路线（去 RoPE 剪枝 + uptraining，非反 RoPE） |
