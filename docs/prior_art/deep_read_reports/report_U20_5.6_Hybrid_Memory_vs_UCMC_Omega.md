# U20 学术精读与先驱对标审计报告：`UCMC-Ω + 外置 KV (IntRLS L1 + 位平面 L2)` vs 混合记忆先驱体系

- **任务单元**：`U20_5.6_Hybrid_Memory_vs_UCMC_Omega`
- **对应主张编号**：`5.6`（关联 `5.5` 反 RoPE 门控、`5.7` 去 RMSNorm/RoPE/Softmax）
- **精读日期**：2026-12-25
- **精读覆盖**：本单元 5 篇目标 PDF **全部逐页全文精读，零漏读**（总计 91 页），并交叉核对我方源码与文档：
  - [README.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/README.md)（§5.1 第 5 条、§5.2）
  - [int_rls_memory.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/int_rls_memory.py)（全 666 行）
  - [ucmc_conformal_mixer.v](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/hardware/rtl_ucmc_npu/ucmc_conformal_mixer.v)（全 370 行）
  - [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)（条目 5.5–5.7）

---

## 0. 我方对应方案的源码级事实基线（先验自查）

在逐篇对标前，必须严格区分我方代码库中**两套处于不同演进阶段的物理实现**，杜绝将二者成果混挂：

1. **旧版 RTL（[ucmc_conformal_mixer.v](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/hardware/rtl_ucmc_npu/ucmc_conformal_mixer.v)）**：
   - 实质是**标量/通道级几何移位 EMA 混合器**（无矩阵状态、无 Delta/RLS 规则、无 L2 外置 KV）：$S_t = (1 - 2^{-k_h} - c_h 2^{-(k_h+2)}) S_{t-1} + \phi(q_t k_t) v_t$，状态寄存器 `state_reg` 为有符号 36-bit `Q21.14`，分母寄存器 `denom_reg` 为无符号 32-bit `Q18.14`；含 4 段纯移位 PWL `tanh`/`softsign`、16 段 5 斜率纯移位倒数表（穷举最大相对误差 `0.7800%`）、3-tap CSD 残差增益；零 FPU/SFU/RMSNorm/RoPE/Softmax。
   - **已在我方实测中暴露的硬伤**：README §5.1 第 5 条自承，在 4 阶解耦联想记忆（$d=64, T=4096$）上，该旧 EMA `UCMC-Ω` 崩溃至 **`1.6%–12.5%`**；309M（1000 步）与 1.03B（600 步）仅记录了极短步数 val loss，无任何召回基准。
2. **新版软件原型（[int_rls_memory.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/int_rls_memory.py)）**：
   - **L1（`IntRLS-Ω`）**：纯 `int64` 动态定点 `Q{q_shift}`（$q_{\text{shift}} \in [8, 52]$）维护 $d \times d$ 正则化递归最小二乘（RLS）状态 $(S_t, Q_t)$，初始 $S_0=0, Q_0=I$（默认 $\lambda = 1/20, \gamma_{\min}=1/4$）。写入 $(k_t, v_t)$ 时计算 $u_t = Q_{t-1} k_t$ 与新颖度/条件数守卫 $\gamma_t = k_t^\top u_t$；当且仅当 $\gamma_t \ge \gamma_{\min}$ 且 `l1_count < d` 时执行精确 Sherman-Morrison 秩-1 更新：
     $$e_t = v_t - S_{t-1} k_t,\quad g_t = \frac{u_t}{\lambda + \gamma_t},\quad S_t = S_{t-1} + e_t g_t^\top,\quad Q_t = Q_{t-1} - u_t g_t^\top.$$
   - **L2（物理 `S=2` 无洞 Radix-16 位平面外溢）**：凡未入 L1 的写入（$\gamma_t < \gamma_{\min}$ 或 `l1_count >= d`）均按 `Q7` 打包为 `uint8` 位平面（`1.0 B/elem`），支持 `drop_l2_plane1()` $O(1)$ 零重排丢弃 Plane 1 减半至 `0.5 B/elem`。读出时先对 L2 全表线性扫描内积，再用**无除法/无开方纯 `int64` 留一法 Z-score**（$m_2 \ge 6$ 时要求 `diff_n > 0`、`diff_n >= n * 0.10` 且 `diff_n^2 > 16 * var_n2`，即 $z > 4.0$；$m_2 < 6$ 时要求 $s_{\max} \ge 0.75$）做**硬切换**：命中 L2 直接返回单个 `argmax` 的 `v_q7 << sh`，否则返回 L1 的 $S_t q_t$。
   - **存量 RoPE 模型门控（`score_prerope_subspace_novelty_int64`，L629–L666）**：对反 RoPE 后的 Pre-RoPE Key 逐 token 串行循环计算 $\gamma_t = k_{\text{raw},t}^\top Q_{t-1} k_{\text{raw},t}$ 作为子空间新颖度分数筛选 KV。
   - **源码暴露的 4 个硬边界**：(i) **L1 无遗忘门**，读满 `l1_count == d` 后 L1 永久冻结，之后全部溢出至**无容量上限、$O(T)$ 线性增长且线性扫描的 L2**；(ii) **无分块并行训练算法**，Triton 写入核 `_triton_int_rls_write_kernel` 与 Pre-RoPE 传感器均为逐 token 串行；(iii) **硬 `argmax` 读出**不可微且无法聚合多条记忆；(iv) **零端到端 LLM 预训练验证**，且尚未升级到 Verilog RTL。

---

## 一、论文 1：`2607.02303` — HOLA (*A Hippocampus for Linear Attention*)

- **文献信息**：Wanyun Cui (Shanghai University of Finance and Economics), *A Hippocampus for Linear Attention: An Exact Memory for What the Recurrent State Forgets*, `arXiv:2607.02303v1 [cs.AI]`, 2 Jul 2026（全文 12 页，**已读 pp. 1–12**）。

### (1) 核心问题与适用前提
- **问题**：线性注意力与状态空间模型（DeltaNet、GDN、GLA、GSA、KDA）将历史压缩进固定大小循环状态 $S \in \mathbb{R}^{d_k \times d_v}$，获得 $O(1)$ 内存，但本质是**有损压缩记忆**（类似新皮层）：当不同 key-value 关联数量超过秩上限 $d_k$ 时，新写入沿共享键方向覆盖旧记录，导致多键联想召回、大海捞针（NIAH）与远距精确拷贝崩溃。
- **既有混合方案的痛点**：层间混合（Jamba、Samba、Griffin）或层内滑窗混合（NHA、RAttention、AHN）的精确部分以**近因滑窗（recency）**为主，远距重要信息一旦滑出窗口同样丢失；最接近的 LTE（He & Garner, 2025, `arXiv:2510.20787`）虽给 GDN 加了可驱逐 KV Cache，但需额外训练 CNN 驱逐器且仅交替插入稀疏注意力层。
- **适用前提**：适用于任意基于 **Delta Rule（预测-残差写入）** 的线性注意力主干（本文实例化在 Gated DeltaNet / GDN 上），并在每层内嵌一个有界精确 KV 缓存（“海马体”），无需外部学习型驱逐模块。

### (2) 数学原理、精确公式/定理与证明深度
- **Delta Rule 与 GDN 背景（Eq. 1, p. 4；§3.5, p. 6）**：
  $$S_t = S_{t-1} + \beta_t k_t e_t^\top,\quad e_t = v_t - k_t^\top S_{t-1},\quad o_t^{\text{state}} = q_t^\top S_t,$$
  其中 $\|q_t\|_2 = \|k_t\|_2 = 1$，$\beta_t \in [0, 1]$。在 GDN 中引入数据相关遗忘门 $\alpha_t \in (0, 1]$，残差变为 $e_t = v_t - \alpha_t k_t^\top S_{t-1}$。
- **半参数测试时回归框架（Definition 1–2, Eq. 2–4, pp. 4–5）**：
  - 将记忆读出形式化为前缀观测 $D_t = \{(k_i, v_i)\}_{i \le t}$ 上的测试时回归（TMR）：纯 GDN 是参数线性估计器 $\hat{f}_{\text{state}, t}(q_t) = q_t^\top S_t$（Eq. 2）；全 Softmax 注意力是无界非参数 Nadaraya–Watson 核估计器（Eq. 4，$A_t = D_t$）；HOLA 是有界半参数实例 $M_t = (S_t, A_t)$，读出（Eq. 3）：
    $$o_t = q_t^\top S_t + \lambda_t g_t(q_t).$$
- **无参惊奇驱逐分数（Eq. 5–6, p. 5）**：
  - 单 token 对状态的秩-1 改变量为 $\Delta_t = \beta_t k_t e_t^\top$，在 $\|k_t\|_2 = 1$ 下其 Frobenius 范数严格退化为标量：
    $$m_t = \|\Delta_t\|_F = \beta_t \|k_t\| \|e_t\| = \beta_t \|e_t\|.$$
  - 物理含义：同时要求“状态预测误差大（Kalman/Widrow–Hoff 新息 $\|e_t\|$）”且“模型确实决定高强度写入（$\beta_t$）”。每层持久化保留迄今 $m_t$ 最大的 **top-$w$** 个精确 $(k, v)$ 对（默认 $w=64$）。
- **解耦 $\mathrm{RMSNorm}_\gamma$ 锐化读出（Eq. 7, p. 6）**：
  - 揭示了一个关键机理：直接复用 DeltaNet/GDN 的单位 $L_2$ 归一化 $q, k$ 会使缓存 logit 仅在 $\tau(1/\sqrt{d})\cos \approx 0.83\cos$（学得 $\tau \approx 6.6$）范围内，导致 $w=64$ 中完美匹配键仅分得 $\sim 3.5\%$ Softmax 质量，缓存退化为软平均！
  - 修复：仅在缓存路径施加 Qwen3 风格可学习 $\mathrm{RMSNorm}_\gamma$（保持范数 $\approx \sqrt{d} \approx 11$，冻结 $\tau = 1$），使 logit 恢复至 $\approx \sqrt{d}\cos \approx 11\cos$ 实现近 `argmax` 检索，同时保持状态更新路径仍用 $\|k\|_2 = 1$（避免算子 $I - \beta k k^\top$ 特征值变成 $1 - \beta d$ 而发散）：
    $$o_t^{\text{cache}} = \sum_{j \in V_t} \mathrm{softmax}_j\!\left(\tilde{q}_t^\top \tilde{k}_j / \sqrt{d}\right) v_j,\quad \tilde{q} = \mathrm{RMSNorm}_\gamma(q),\;\tilde{k} = \mathrm{RMSNorm}_\gamma(k).$$
- **证明深度**：属于**概念形式化与初等线性代数推导**（Definition 1–2、秩-1 Frobenius 范数分解、特征值稳定界）；**无任何严格定理、收敛证明或信息论容量上下界证明**。

### (3) 数值格式、编码、尺度与比特开销
- 全程标准 **BF16** 浮点训练与解码（§3.5, p. 6）；无低比特量化、无整数算术、无位平面编码。
- **参数开销（几乎等参）**：340M 模型（$L=24, H=4, d=256$）仅增加 $L(2d+2H) = 24(512+8) = 12{,}480$ 个可训练标量（$<0.004\%$ 总参数）+ $LH = 96$ 个冻结 $\tau$ 标量。
- **推理缓存开销**：每层最多存 $w+C$（$64+256=320$）+ 1 个 null sink $\approx 321$ 对 BF16 KV，总计 $24 \times 320 \times 4 \times 256 \times 2 \times 2 \approx \mathbf{31\text{ MB}}$。实测 `bs=1` 解码峰值显存（含权重）在 32k 与 128k 长度下均恒定为 **0.75 GB（HOLA）vs 0.72 GB（GDN）**（仅 $+5\%$ 峰值内存）。

### (4) 核心算法、在线/离线开销与复杂度
- **写入/驱逐**：因为 $m_t = \beta_t \|e_t\|$ 在 token 写入瞬间即固定不变，top-$w$ 集合维护**不依赖处理顺序**，可在线增量维护或块级（chunk $C=256$）选择，保证训练与推理语义完全一致。
- **读出可见集 $V_t$**：持久化 top-$w$（64）+ 当前块内因果 token（$\le 256$）+ 1 null sink。
- **复杂度**：时间 $O(T d^2 + T(w+C)d) = O(T)$；显存 $O(L H (d^2 + (w+C)d)) = \mathbf{O(1)}$（严格与序列长度 $T$ 无关）。

### (5) 硬件/内核/系统实现
- 在 GDN 官方主干上使用 PyTorch `sdpa` 作为缓存注意力核（App. A, p. 12，`cache_kernel=sdpa`）；训练在 8×A800 GPU 上完成。
- **缺口**：未提供定制融合 CUDA/Triton top-$w$ 驱逐核，**未报告任何端到端吞吐（tok/s）或延迟（ms/tok）实测数据**，仅给出峰值显存（0.75 vs 0.72 GB）。

### (6) 实验规模、模型、基准与精确量化结果
- **规模配置（Table 6, p. 12）**：46M（$L=12, d=512$, FineWeb-Edu 0.5B tok, ctx 4096）、170M（$L=12, d=1024$, SlimPajama 6.22B, ctx 2048）、**340M**（$L=24, d=1024, H=4, d_h=256$, SlimPajama 15.0B tok, Mistral 32K vocab, ctx 2048, AdamW lr $4\times 10^{-4}$, batch 0.5M）。
- **主表 340M（Table 1, p. 7）**：
  - **WikiText PPL ↓**：HOLA **22.92** vs 同主干 GDN **27.32**（**$-16.1\%$**）、HOLA+recency **25.04**、KDA **26.18**、全注意力 Transformer++ **26.88**、DeltaNet **29.04**、GLA **28.78**、GSA **28.17**。
  - **LAMBADA PPL ↓**：HOLA **30.26** vs GDN **30.95** vs T++ **42.15**。
  - **6 任务常识均值 ↑**：HOLA **42.85** vs HOLA+recency **43.17** vs KDA **42.75** vs GDN **42.54** vs T++ **42.34**（单种子噪声内基本持平；9 任务均值 HOLA 0.446 vs GDN 0.440，BoolQ 0.548→0.584）。
  - **上下文检索 ↑**：FDA **20.1** vs GDN **11.7**（$+72\%$）、HOLA+recency **16.9**、KDA **13.9**（但仍落后 T++ **46.1**）；SWDE **35.9** vs GDN **29.0**（$+24\%$）、KDA **34.1**、T++ **25.9**；SQuAD 32.5→33.8。
- **跨规模一致性（Table 2, p. 8）**：WikiText PPL 在 46M（71.0→59.5）、170M（35.98→30.51）、340M（27.32→22.92）均稳定下降 15%–16%。
- **长上下文 RULER 2k–32k（Fig. 1b & Table 3, pp. 1, 8–9）**：
  - S-NIAH-1 在 32k（训练长度 $16\times$）：HOLA **0.58** vs HOLA+recency **0.24** vs GDN **0.14**（RoPE Transformer++ 在 4k+ 全部崩至 0.00）；16k 领先 GDN `+0.64`。
  - 8k 多任务：S-NIAH-1 **0.98** vs GDN 0.83；S-NIAH-2 **0.35** vs GDN 0.09 / recency 0.04；MK1 **0.11** vs 0.03；MV **0.16** vs 0.07；MQ **0.08** vs 0.02。
- **关键消融（46M，Table 4–5, pp. 9–10）**：
  - **驱逐信号（Table 4）**：纯残差 $\|e\|$ 远针仅 0.22（不如无缓存 GDN 0.55），H2O 仅 0.43，$\beta\|v\|$ 为 0.42，仅乘积 $\beta\|e\|$ 全面最优（far 0.67 / 4-key 0.56 / Wiki 70.10）。
  - **锐化读出（Table 5）**：单位 $L_2$ 读出（Wiki 70.10, 4-key 0.56, 8-key 0.41）→ 解耦 $\mathrm{RMSNorm}_\gamma$（Wiki **59.5**, far **0.75**, 4-key **0.77**, 8-key **0.67**, 16-key **0.41**），为最大单项杠杆。

### (7) 对方方案的已知局限与盲区
1. **容量硬上限导致长距/多针衰减**：每层持久化缓存仅 $w=64$（总可见 $\approx 321$），S-NIAH-1 到 32k 已跌至 0.58，8k 下 S-NIAH-3（0.05）、MK1（0.11）、MQ（0.08）几乎触底。
2. **写入时刻静态打分不可修正**：$m_t = \beta_t \|e_t\|$ 一次性写死，无法淘汰已过时但当初惊奇度高的噪声 token；且底层 GDN 仍为一阶 Delta 规则，面对强相关 Key 存在一阶收敛慢与互相干扰。
3. **纯抽出任务仍大幅落后全注意力**：FDA 仅 20.1 vs Transformer++ 46.1。
4. **规模与系统盲区**：最大仅 340M / 15B tokens、单种子；未与 LTE 学习型驱逐做同内存对照；无真实延迟/吞吐评测；完全依赖 BF16 浮点、标准 Softmax 与 RMSNorm。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方的维度**：
  1. **端到端语言模型预训练与真实基准**：HOLA 在 46M/170M/340M（15B tokens）完成了完整语言建模、常识、FDA/SWDE 与 RULER 2k–32k 验证，并把 WikiText PPL 压到低于全注意力 Transformer++；我方 `IntRLS-Ω + L2` **尚未训练过任何端到端 LLM**，仅在合成 MQAR 与冻结 7B 合成重复干草堆上测试。
  2. **严格 $O(1)$ 有界 L2 驱逐 + 自适应遗忘 L1**：HOLA 的 L1（GDN）有遗忘门 $\alpha_t$，L2 严格锁定 top-$w=64$，峰值显存在 32k→128k 恒定 0.75 GB；我方 `int_rls_memory.py` 的 L1 无遗忘门、填满 $d=64$ 个 token 后永久停写，L2 **无驱逐机制而线性 $O(T)$ 膨胀**。
  3. **可微锐化 Softmax 读出与分块并行训练**：HOLA 训练推理语义统一且可微可并；我方 L2 硬 `argmax` 留一法 Z-score 不可微且单次仅取回 1 条记录，L1 逐 token 串行无法并行长序列训练。
- **我方领先或具备真实窄增量的维度**：
  1. **二阶白化 L1 状态（`IntRLS-Ω`）vs 一阶 Delta 状态（GDN）**：我方用 Sherman-Morrison 维护逆协方差 $Q_t = (\lambda I + K^\top K)^{-1}$，在强相关 Key（$\rho=0.75$）上单遍召回 `99–100%`（MSE 降 `44.7×`），而一阶单遍 DeltaNet 在 $M=128$ 跌至 `53.1%`（注：HOLA 引用的 `2604.21100` Preconditioned DeltaNet 正是沿此方向推进，需后续交叉审计）。
  2. **纯 `int64` 动态定点（`Q8..Q52`）四端 `0 ULP` 确定性 + 无洞位平面 L2**：我方 L2 物理压缩至 `1.0 B/elem`（BF16 的 $1/2$），并可 $O(1)$ 零重排丢弃 Plane 1 压至 `0.5 B/elem`（BF16 的 $1/4$），且全程 0 浮点；HOLA 为纯 BF16 浮点无压缩。
- **本质重叠**：二者共享“**固定容量关联压缩状态 L1 + 精确 KV 外存 L2 + 基于状态自身新颖度/预测残差路由（而非近因滑窗）**”的核心范式。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的判定修正与方向 A 启示
- **判定建议**：维持 **`P / U`**，并在 5.6 备注中明确写明：**HOLA (`2607.02303`) 已在同构“线性关联状态 L1 + 惊奇路由精确 KV L2”架构上完成了 340M 端到端预训练与 32k RULER 验证，直接覆盖我方双层混合记忆范式**；我方真实窄增量应精确收窄为“二阶 RLS 白化 + 纯整数 0-ULP + 位平面可截断 L2”，同时标注我方缺失 L1 遗忘门、L2 有界驱逐与分块并行训练。
- **方向 A 启示**：HOLA 的 340M / 15B SlimPajama 配方计算成本极低（8×A800 即可复现），正是我方检验下一代**纯整数有遗忘块级 GDN/RLS + 有界位平面 L2 + `E8M0`/Quad-Inner 锐化读出**的最佳公平竞技场；同时硬件设计应吸收 HOLA 的“解耦读出尺度”结论，避免把 L1 稳态归一化直接套用到 L2 检索。

---

## 二、论文 2：`2404.07143` — Infini-attention (*Leave No Context Behind*)

- **文献信息**：Tsendsuren Munkhdalai, Manaal Faruqui, Siddharth Gopal (Google), *Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention*, `arXiv:2404.07143v2 [cs.CL]`, 9 Aug 2024（全文 14 页，**已读 pp. 1–14**）。

### (1) 核心问题与适用前提
- **问题**：标准 Transformer 的 $O(T^2)$ 计算与 $O(T)$ KV Cache 难以扩展至百万上下文（例如 500B 模型 bs=512、ctx=2048 的 KV Cache 即达 3 TB）。Transformer-XL 和 Compressive Transformer 仍会丢弃更早段；Memorizing Transformers 需存全量 KV 导致仅敢在单层启用；RMT/AutoCompressors 依赖软提示向量，容量受限且扩展开销陡增。
- **适用前提**：面向**存量预训练 Transformer LLM 的即插即用（plug-and-play）持续预训练与微调**，在不改动骨干结构、完全复用原有 $Q, K, V$ 投影的前提下，把局部段内因果注意力与跨段压缩线性记忆融合进同一个注意力层。

### (2) 数学原理、精确公式/定理与证明深度
- **段级局部因果注意力 + 复用 QKV（Eq. 4–6, p. 4）**：将长序列切成固定长度 $N$ 的段 $X_s \in \mathbb{R}^{N \times d_{\text{model}}}$，段内做标准因果点积注意力 $A_{\text{dot}} = \mathrm{softmax}(Q K^\top / \sqrt{d_{\text{model}}}) V$。
- **压缩记忆检索（Eq. 7, p. 4）**：采用 Katharopoulos et al. (2020) 线性注意力形式，每头维护状态矩阵 $M_{s-1} \in \mathbb{R}^{d_k \times d_v}$ 与归一化向量 $z_{s-1} \in \mathbb{R}^{d_k}$，特征映射 $\sigma(\cdot) = \mathrm{ELU}(\cdot) + 1$：
  $$A_{\text{mem}} = \frac{\sigma(Q) M_{s-1}}{\sigma(Q) z_{s-1}}.$$
- **两种段级增量更新（Eq. 8–9, p. 5）**：
  - **Linear（Hebbian 叠加，Eq. 8）**：$M_s \leftarrow M_{s-1} + \sigma(K)^\top V,\; z_s \leftarrow z_{s-1} + \sum_{t=1}^N \sigma(K_t)$。
  - **Linear + Delta（段级并行 Delta，Eq. 9）**：
    $$M_s \leftarrow M_{s-1} + \sigma(K)^\top \left(V - \frac{\sigma(K) M_{s-1}}{\sigma(K) z_{s-1}}\right),$$
    并沿用同样的累计分母 $z_s$。
- **标量门控融合（Eq. 10–11, p. 5）**：每头仅引入 1 个可学习标量 $\beta$，按 $A = \mathrm{sigmoid}(\beta) \odot A_{\text{mem}} + (1 - \mathrm{sigmoid}(\beta)) \odot A_{\text{dot}}$ 聚合，拼接经 $W_O$ 输出。
- **关键位置编码处理（§4.1, p. 7）**：**压缩记忆的读写严格在施加位置编码（PE）之前进行（Pre-PE）**，仅在压缩记忆读写完成后才将 PE 加到 $Q, K$ 上用于局部点积注意力！
- **证明深度**：**零形式化定理与数学证明**，完全为架构设计与实验验证论文。

### (3) 数值格式、编码、尺度与比特开销
- 标准浮点（JAX 实现，未涉及低比特量化、整数化或位平面编码）。
- **记忆状态常量开销（Table 1, p. 5）**：每序列总状态量为 $d_k \times (d_v + 1) \times H \times l$。在 12 层、$H=8, d=128$ 小模型上仅占 **1.6M 参数**，相比 Memorizing Transformers（65K 长度单层 KV 183M）实现 **114× 压缩比**。
- **新增模型权重**：全模型仅新增 $H \times l$ 个标量门控 $\beta$。

### (4) 核心算法、在线/离线开销与复杂度
- 按段长 $N=2048$ 流式切块；训练采用段级 BPTT + 每段后梯度检查点（gradient checkpointing）节省激活显存（§4.1, p. 6; App. A, p. 13）。
- **复杂度**：总长 $T = S \cdot N$ 时，时间 $O(T(N + d)d)$（$N$ 固定时为 $O(T)$），跨段记忆占用 $O(l H d^2) = O(1)$，段内临时 KV $O(l H N d)$。

### (5) 硬件/内核/系统实现
- 在 JAX 中通过 `jax.lax.scan` 实现跨段展开（Acknowledgments, p. 10）。
- **缺口**：无定制 CUDA/Triton/RTL 核，**全篇未提供任何实际推理吞吐（tok/s）、延迟或显存带宽实测曲线**，仅有理论状态字节/参数量对比（Table 1–2）。

### (6) 实验规模、模型、基准与精确量化结果
- **长上下文语言建模（Table 2, p. 7）**：12 层（$H=8, d_h=128$, FFN 4096）从头训练，$N=2048$，训练序列长 32768（展开 16 段），Adafactor lr=0.01，bs=64：
  - **PG19 PPL ↓**：Transformer-XL (50M) 11.88、Memorizing Transformers (183M, 65K) 11.37、RMT (2.5M) 13.27、**Infini (Linear, 1.6M) 9.65**、**Infini (Linear+Delta, 1.6M) 9.67**。
  - **Arxiv-math PPL ↓**：TXL 2.42、MemTrans 2.26、RMT 2.55、**Infini (Linear) 2.24**、**Infini (Linear+Delta) 2.23**；训练序列增至 100K 后进一步降至 **2.21 / 2.20**。
  - **头分化现象（Fig. 3, p. 6）**：训练后 $\mathrm{sigmoid}(\beta)$ 自发分化为专用头（近 0 局部或近 1 长期记忆）与混合头（近 0.5），且每层至少保留 1 个短程头。
- **1M Passkey 检索（Table 3, p. 7）**：1B LLM 替换 MHA 后在 4K 长度持续预训练 30K 步（bs=64, lr=$10^{-4}$），再用 5K 长度 Passkey 微调 400 步：
  - **Zero-shot（首/中/尾）**：远距几乎失效——Linear+Delta 在 32K 为 `13/11/99`，1M 为 `7/6/97`（仅尾部命中局部 2K 段）。
  - **400 步 5K 微调后**：Linear+Delta 在 32K/128K/512K/**1M** 全达 **`100/100/100`**（256K 为 `100/100/99`）；Linear 在 1M 为 `96/94/100`。
- **500K 书籍摘要 BookSum（Table 4 & Fig. 4, pp. 8–9）**：8B LLM 在 8K 持续预训练 30K 步、32K 微调、最高 500K 评测（temp=0.5, top-p=0.95, 1024 解码步）：
  - Overall Rouge：BART+Unlimiformer 16.9、PRIMERA+Unlimiformer 17.2、**Infini (Linear) 18.0**（R1 37.9 / R2 8.7 / RL 17.6）、**Infini (Linear+Delta) 18.5**（R1 40.0 / R2 8.8 / RL 17.9），且从 16K 到 500K 随输入文本增加单调提升。

### (7) 对方方案的已知局限与盲区
1. **无遗忘机制导致累加饱和与分母漂移**：$M_s$ 和 $z_s$ 单调累加、无衰减门 $\alpha_t$；跨多段无关内容后信噪比持续恶化。
2. **段级批量 Delta 近似粗糙**：Eq. (9) 用上一段旧状态 $M_{s-1}$ 对本段全部 $N=2048$ 个 token 并行求残差，忽略段内键冲突；且 $\mathrm{ELU}+1$ 非正交非单位化。
3. **零样本长距召回崩溃**：Table 3 暴露其零样本首/中段 Passkey 仅 `6–14%`，必须靠针对性任务微调才能激活记忆读写；且 App. B 显示其 Passkey 干草堆是高度重复句子（"The grass is green..."）。
4. **实验与透明度缺口**：未测标准常识/MMLU 或多针 RULER；1B/8B 底座模型未命名、代码权重未开源；无实测速度/延迟数据。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方的维度**：
  1. **大模型实证规模**：在 1B（1M Passkey）与 8B（500K BookSum 新 SOTA）上跑通了存量 LLM 持续预训练与超长文档摘要；我方仅在合成 MQAR 与冻结 7B 合成 4K NIAH 上测试。
  2. **即插即用无缝改造存量 LLM**：仅每头加 1 个标量 $\beta$，通过段级 BPTT 即可把全注意力 LLM 转为流式长上下文模型；我方 `IntRLS-Ω` 在存量 7B 上不能替代 Softmax 读出，仅能作为外挂门控传感器。
- **我方领先或具备真实窄增量的维度**：
  1. **精确二阶 RLS 白化 vs 无归一化一阶段级 Delta**：我方 L1 精确维护 $Q_t = (\lambda I + K^\top K)^{-1}$ 且逐 token 消除干扰，在强相关 Key 上避免 Infini-attention 的分母稀释与段内冲突。
  2. **零样本精确召回 + 纯整数 0-ULP + 位平面外存**：我方合成 MQAR 零微调 100%，且具备跨平台 `0 ULP` 纯 `int64` 实现与位平面渐进压缩。
- **本质重叠（重要发现！）**：
  - **Pre-PE / Pre-RoPE 记忆空间早已被 Infini-attention 提出！** Infini-attention §4.1（2024 年 4 月）已明确规定：压缩记忆的读写不施加位置编码，只在局部注意力前才施加 PE——与我方 5.5/5.6“反 RoPE 恢复 Pre-RoPE 语义空间以供线性记忆门控”在物理机制上高度同源（不过 Infini-attention 是训练期原生绕过 PE，我方是在冻结预训练权重上利用 $R(-t)$ 正交逆变换事后还原）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的判定修正与方向 A 启示
- **判定建议**：5.6 维持 **`P / U`**；同时建议在 **条目 5.5（反 RoPE 恢复 IntRLS 门控）** 的先驱栏中**补录 Infini-attention [2404.07143] (§4.1 Pre-PE 压缩记忆)**，使先驱覆盖更完整。
- **方向 A 启示**：Infini-attention 的最大教训是“**没有遗忘门、又靠段级无正交 Delta 更新的压缩记忆，零样本精确召回会彻底失效**”，这从反面印证了 HOLA（惊奇精确 L2）与 Titans（动量+权重衰减遗忘）的必要性；同时其 `sigmoid(β)` 头自发分化现象（Fig. 3）提示原生整数芯片可在架构上静态或半静态划分“纯压缩头”与“精确位平面头”，不必所有头都养同一套重硬件。

---

## 三、论文 3：`2501.00663` — Titans (*Learning to Memorize at Test Time*)

- **文献信息**：Ali Behrouz, Peilin Zhong, Vahab Mirrokni (Google Research), *Titans: Learning to Memorize at Test Time*, `arXiv:2501.00663v1 [cs.LG]`, 31 Dec 2024（全文 27 页，**已读 pp. 1–27**）。

### (1) 核心问题与适用前提
- **问题**：Transformer 精确依赖建模伴随 $O(T^2)$ 开销；现有线性 RNN/SSM 与一阶 Fast Weight（DeltaNet、TTT、Longhorn）将历史压缩进向量或线性矩阵（等价于在线线性回归），存在三大缺陷：(1) 仅依赖**瞬时惊奇**（momentary surprise），忽略连续事件流；(2) 多数缺乏**自适应遗忘门**，长序列快速溢出；(3) 线性矩阵表达能力不足，难以抽象复杂长期历史。
- **适用前提**：面向从头预训练的通用长序列架构（语言建模、DNA、时序、超长推理），将“测试时在线学习一个深层 MLP 权重”作为长期记忆（LMM），与局部精确注意力（短期记忆）和数据无关持久记忆（任务知识）三路协同。

### (2) 数学原理、精确公式/定理与证明深度
- **测试时关联记忆损失（Eq. 11–12, p. 6）**：$k_t = x_t W_K, v_t = x_t W_V$，内循环在线优化深层 MLP（$L_{\mathcal{M}} \ge 1$，主实验取 $L_{\mathcal{M}} \ge 2$）权重：
  $$\ell(\mathcal{M}_{t-1}; x_t) = \|\mathcal{M}_{t-1}(k_t) - v_t\|_2^2,$$
  外循环优化 $W_Q, W_K, W_V$ 及门控投影。
- **动量惊奇 + 自适应权重衰减遗忘（Eq. 13–14, p. 6）**：
  $$\mathcal{M}_t = (1 - \alpha_t)\mathcal{M}_{t-1} + S_t,\qquad S_t = \eta_t S_{t-1} - \theta_t \nabla \ell(\mathcal{M}_{t-1}; x_t),$$
  其中 $\alpha_t \in [0,1]$ 为数据相关遗忘门（权重衰减），$\eta_t$ 为惊奇衰减率（过去惊奇动量），$\theta_t$ 为瞬时惊奇步长。读出仅做不改权前向 $y_t = \mathcal{M}^*(q_t)$（Eq. 15）。
- **分块并行化训练算法（Eq. 16–18, p. 7）**：
  - 将序列分为大小 $b$ 的块，块内梯度统一对块首权重 $\mathcal{M}_{t'}$（$t' = t - \bmod(t,b)$）求导；令 $\beta_i = \prod_{j=1}^i (1-\alpha_j)$，块内梯度加权和可张量化为矩阵乘（Eq. 17，原文线性示例写成 $\Theta_b B_b (W_0 X - X) X^\top$，存在符号笔误应为 $(W_0 K - V) K^\top$）；动量项 $S_t = \eta_t S_{t-1} - \theta_t u_t$ 转为线性递推并用 **parallel associative scan** 并行求解（Eq. 18）。
- **持久记忆（Eq. 19–20, p. 8）**：序列前拼接 $N_p$ 个可学习、输入无关参数 $P = [p_1, \dots, p_{N_p}]$，兼具任务知识存储与缓解 Attention Sink 作用。
- **三种集成架构（§4, Eq. 21–31, pp. 9–11）**：
  - **MAC（Memory as a Context）**：段 $S^{(t)}$ 先查 $h_t = \mathcal{M}_{t-1}^*(q_t)$，拼接 $[P \| h_t \| S^{(t)}]$ 做段内全因果注意力得 $y_t$，再用 $y_t$ 更新 $\mathcal{M}_t = \mathcal{M}_{t-1}(y_t)$，输出 $o_t = y_t \otimes \mathcal{M}_t^*(y_t)$。
  - **MAG（Memory as a Gate）**：带前缀滑窗注意力 $\mathrm{SW\text{-}Attn}^*(\tilde{x})$ 与神经记忆 $\mathcal{M}(\tilde{x})$ 双分支并行，归一化后门控相乘 $o = y \otimes \mathcal{M}(\tilde{x})$。
  - **MAL（Memory as a Layer）**：先过 $\mathcal{M}(\tilde{x})$ 再过 $\mathrm{SW\text{-}Attn}$ 串行堆叠（以及无注意力的纯 **LMM** 变体）。
- **统一先驱（App. C, Eq. 32–35, pp. 26–27）**：证明线性 $L_{\mathcal{M}}=1$ 且 $\eta_t=0$ 时 LMM 退化为 Gated DeltaNet，从而在动量、深层非线性、块间非线性递推与遗忘门四个维度泛化了 GDN、Longhorn 与 TTT。
- **证明深度（硬核审计发现！）**：正文 p. 11 给出 **Theorem 4.1**，宣称不同于受限于 $\mathsf{TC}^0$ 的 Transformer、对角线性 RNN 与 DeltaNet，Titans 能够解决超越 $\mathsf{TC}^0$ 的状态追踪问题——但**通读全文 27 页（含全部附录 A–C），Theorem 4.1 没有任何一行数学证明！** 仅有一段 3 行陈述句，且 Eq. (17)、Eq. (32) 均存在明显笔误。

### (3) 数值格式、编码、尺度与比特开销
- 标准浮点 PyTorch/JAX；$Q, K, V$ 后接 SiLU 激活、$Q, K$ 做 $\ell_2$ 归一化，并加 1D 深度可分离卷积（§4.4, p. 11）。无量化、无整数实现。
- **记忆状态字节开销**：每层/头需同时常驻 $L_{\mathcal{M}}$ 层 MLP 的**全套测试时快权重 $\mathcal{M}_t$** 以及同等维度的**动量张量 $S_t$**（存储至少为同维度线性矩阵的 $2 L_{\mathcal{M}}\times$），外加 SWA/段内精确 KV 缓存与 $N_p$ 持久 token。

### (4) 核心算法、在线/离线开销与复杂度
- 块内线性化矩阵乘 + 并行结合扫描，训练复杂度随序列长度 $T$ 呈 $O(T)$ 线性扩展（MAC 另有段内 $O(C^2)$ 注意力）；推理时每 token 必须对 $L_{\mathcal{M}}$ 层 MLP 执行一次前向 + **反向传播求梯度** + 动量/衰减更新 + 一次只读前向查询。
- 深度权衡（Fig. 8, p. 15）：$L_{\mathcal{M}}$ 从 1 增至 4，训练吞吐线性下降。

### (5) 硬件/内核/系统实现
- PyTorch 与 JAX 实现（v1 承诺开源但尚未发布），SWA/注意力使用 FlashAttention-2。
- **实测训练吞吐（Fig. 9, p. 16）**：纯 LMM 训练吞吐略慢于 Mamba2 与 GDN（因深层 MLP 更新及缺少定制融合核）；Titans (MAL) 得益于 FlashAttention 加速 SWA 而快于部分基线。**未报告任何推理/解码延迟（ms/tok）与显存实测值**，无定制 CUDA/Triton/RTL 核。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：170M、340M、400M（FineWeb-Edu 15B tok，ctx 4K，Llama-2 32K 词表，AdamW lr $4\times 10^{-4}$，bs 0.5M）与 **760M**（30B tok）。
- **语言建模与 8 项常识推理（Table 1, p. 13）**：
  - **340M (15B tok)**：Wiki PPL / LMB PPL / Avg Acc：Transformer++ 31.52 / 41.08 / 42.92；GDN 27.01 / 30.94 / 45.42；Titans-LMM 26.18 / 29.97 / 46.17；MAC 25.43 / **28.13** / 47.36；MAG 25.07 / 28.72 / **47.54**；MAL **24.69** / 28.80 / 46.55。
  - **400M (15B tok)**：GDN-H2 24.19 / 28.09 / 47.69；MAC 25.61 / **27.73** / **48.65**；MAG **23.59** / 27.81 / 48.60；MAL 23.93 / 27.89 / 47.87。
  - **760M (30B tok)**：Transformer++ 25.21 / 27.64 / 48.69；GDN 21.18 / 22.09 / 49.69；Samba 20.63 / 22.71 / 51.08；GDN-H2 19.88 / 20.83 / 51.49；Titans-LMM 20.04 / 21.96 / 51.56；MAC 19.93 / 20.12 / **52.51**；MAG **18.61** / **19.86** / 52.50；MAL 19.07 / 20.33 / 50.97。
- **RULER S-NIAH（Table 2, p. 14，2K–16K）**：16K 准确率（PK / N / W）：TTT `88.4 / 4.4 / 0.0`、Mamba2 `5.4 / 0.0 / 0.0`、DeltaNet `71.4 / 5.4 / 0.0`、Titans-LMM `96.2 / 80.2 / 80.6`、**MAC `98.4 / 97.4 / 95.2`**、MAG `97.4 / 98.6 / 88.2`、MAL `97.8 / 96.4 / 90.4`。
- **BABILong（Fig. 6, p. 14，超 2M 上下文）**：few-shot 与微调设置下 MAC 均超越 Mamba-2.8B、RWKV-6-7B、RecurrentGemma-9B、Llama3.1-8B+RAG 及 GPT-4 / Qwen2.5-72B（需注意微调小模型对比零样本/RAG 大模型的口径差异）。
- **跨模态（Table 3–4, pp. 15–16）**：7 项时序预测全面领先 Simba/iTransformer/PatchTST（如 ETTm1 MSE 0.358 vs 0.383）；5 项 DNA 基准持平或略胜 Based/HyenaDNA（Enhancer Cohn 75.2 vs 74.6）。
- **消融（Table 5, p. 17）**：LMM 基线（PPL 27.01 / Reason 47.83 / Long-Ctx 92.68）去掉权重衰减恶化最大（29.04 / 45.11 / 85.60），其次动量（28.98 / 45.49 / 87.12）、线性记忆替代深层（28.49 / 46.97 / 85.34）、去卷积（28.73 / 45.82 / 90.28）、去持久记忆（27.63 / 46.35 / 92.49）。

### (7) 对方方案的已知局限与盲区
1. **理论声明缺证明**：Theorem 4.1（超越 $\mathsf{TC}^0$）全篇无证明，且关键并行公式含符号笔误。
2. **模型规模与评测缺口**：v1 仅做到 760M / 30B tokens（未到 1.5B–7B）；RULER 仅测最简单的单针 S-NIAH（最高 16K），**未测多键 MK / 多值 MV / 多查询 MQ 与 FDA/SWDE**。
3. **测试时推理硬件极不友好**：每生成一个 token 都需对深层 MLP 做测试时反传、维护快权重+动量双份浮点状态，显存带宽与硅片控制复杂度远高于线性状态或纯整数位平面。
4. **块内冻结近似与纯浮点依赖**：训练时块内以 $\mathcal{M}_{t'}$ 冻结梯度近似逐 token SGD；全栈浮点，无确定性保障。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方的维度**：
  1. **系统化的长期记忆更新律**：明确分离“权重衰减遗忘 $\alpha_t$ + 惊奇动量 $\eta_t$ + 深层非线性记忆 $L_{\mathcal{M}} \ge 2$”，并给出 MAC/MAG/MAL 三种集成架构与块级矩阵乘 + parallel scan 并行训练算法；我方 L1 为单层线性矩阵、无遗忘门、无动量、无并行训练算法。
  2. **跨模态端到端实证**：340M–760M 语言建模 + 常识 + 16K S-NIAH + 2M BABILong + 时序 + DNA 全线跑通，且 Table 5 量化了每个组件（尤其是权重衰减与深层记忆）的真实增益。
- **我方领先或具备真实窄增量的维度**：
  1. **二阶精确求解 vs 一阶梯度下降**：Titans 内循环使用一阶 SGD+Momentum（对相关键收敛慢，需多步迭代才能消干扰）；我方 `IntRLS-Ω` 在 $L_{\mathcal{M}}=1$ 线性空间内一步求出精确正则化最小二乘解（Sherman-Morrison），单遍即可消除相关键干扰。
  2. **极简整数硬件友好性与零浮点确定性**：Titans 测试时反传极难映射到零 FPU 边缘芯片；我方具备动态 `Q8..Q52` 纯 `int64` `0 ULP` 确定性内核以及位平面可截断 L2 存储。
- **本质重叠**：二者都将精确注意力/KV 定位为短期/精确补充，将在线更新的关联状态定位为长期压缩记忆，并采用“残差/梯度惊奇度”驱动记忆写入。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的判定修正与方向 A 启示
- **判定建议**：维持 **`P / U`**。Titans 进一步凸显了我方 L1 缺少**遗忘门（weight decay）**与**分块并行化**是致命工程短板。
- **方向 A 启示**：(1) **理论切入点**：Titans 留下“Theorem 4.1 无证明”和“一阶动量 SGD vs 二阶精确 RLS 容量界”的理论空档；(2) **芯片路线**：Titans 的 MAG（并行滑窗注意力 + 长期记忆门控融合）在 Table 1 中 PPL 与常识几乎全面持平甚至优于 MAC，且无段间边界割裂、推理硬件最规整——对原生整数芯片而言，**MAG 并行双支架构 + 移位遗忘门 + 整数位平面 L2** 远比在片上实现测试时 MLP 反传可行。

---

## 四、论文 4：`2411.13676` — Hymba (*A Hybrid-head Architecture for Small Language Models*)

- **文献信息**：Xin Dong*, Yonggan Fu*, Shizhe Diao, ..., Jan Kautz, Pavlo Molchanov (NVIDIA, Georgia Tech, HKUST), *Hymba: A Hybrid-head Architecture for Small Language Models*, `arXiv:2411.13676v1 [cs.CL]`, 20 Nov 2024（全文 21 页，**已读 pp. 1–21**）。

### (1) 核心问题与适用前提
- **问题**：纯 Transformer KV Cache 大、吞吐低；纯 SSM（Mamba/Mamba-2）召回弱；既有串行层间混合（Jamba、Zamba、Samba）在单层遇到不擅长的任务模式时会形成信息瓶颈，迫使后续层补偿。
- **适用前提**：面向 **$\le 1.5\text{B}$ 端侧/小语言模型（SLM）**，在**同一层内并行融合** Attention 头（“快照记忆 / snapshot memory”）与 SSM 头（“衰减记忆 / fading memory”），并结合 Meta Tokens（“元记忆”）、局域/全局混合注意力与跨层 KV 共享，实现高精度、极小 KV 与高吞吐的帕累托最优。

### (2) 数学原理、精确公式/定理与证明深度
- **同层并行混合头公式（Eq. 1–3, p. 3）**：
  - 输入拼接 $m=128$ 个可学习 Meta Tokens：$\tilde{X} = [R, X]$（Eq. 4, p. 5）。共享输入投影 $W_{\text{in\_proj}} = [W_Q, W_K, W_V, W_{\text{SSM}}, W_G]$。
  - 注意力分支（Eq. 1）：$Y_{\text{attn}} = \mathrm{softmax}(Q K^\top) W_V \tilde{X} = M_{\text{attn}}\tilde{X}$。
  - Mamba SSM 分支（Eq. 2）：$\alpha^{i,j} = C_i \left(\prod_{k=j+1}^i \exp(A \Delta_k)\right) B_j \Delta_j,\; Y_{\text{ssm}} = G \odot \alpha(A,B,C,\Delta) W_{\text{SSM}} \tilde{X} = M_{\text{ssm}}\tilde{X}$。
  - **归一化均值对称融合（Eq. 3）**：针对 SSM 输出幅值显著高于注意力头的问题（Fig. 12, p. 18），归一化后按通道可学习向量 $\beta_1, \beta_2$ 重缩放并平均：
    $$Y = W_{\text{out\_proj}}\big(\beta_1 \mathrm{norm}(M_{\text{attn}}\tilde{X}) + \beta_2 \mathrm{norm}(M_{\text{ssm}}\tilde{X})\big).$$
- **激进 KV 优化（§2.2, p. 4；Table 11, p. 21）**：借助同层 SSM 头已总结全局上下文，将 32 层中的 **29 层**替换为滑窗注意力（SWA, $W=1024$），**仅在首、中、尾 3 层保留全局 Full Attention**，再叠加 **每 2 层跨层 KV 共享** 与 GQA（1.5B 为 25 注意力头 / 5 Query Groups），最终 Attention:Mamba 参数比压缩至 **`1 : 5.23`**（Table 10）。
- **Meta Tokens 机理（§2.3–2.4, pp. 4–7；App. D, pp. 19–20）**：推理时离线预计算 KV Cache 与 SSM 初态；把 Llama-3.2-3B 上超过 50% 集中于 `BOS` 的注意力卸载到 Meta Tokens 上，降低全部注意力头与 10/12 层 SSM 头的注意力熵（Fig. 15），使 SWA 专注跨 token 关系（`Cross`），SSM 专注局部与全局总结（`Self`）（Fig. 7）。
- **有效感受野度量（ERF, Eq. 5, p. 16）**：实证并行混合头在同等缓存下 ERF 比串行 Samba 大近一个数量级（Fig. 11）。
- **证明深度**：**零形式化定理与证明**，属于高度严谨的架构工程与可解释性消融研究。

### (3) 数值格式、编码、尺度与比特开销
- 标准 **FP16/BF16** 浮点（缓存统一按 FP16 计算）；无量化、无整数实现。
- **8K 上下文 FP16 缓存大小（Table 2, p. 6）**：Hymba-1.5B 仅 **79 MB**（Table 1 精确值 78.6 MB），相比 Llama-3.2-3B（918 MB）缩小 **11.67×**，相比 SmolLM2-1.7B（1573 MB）缩小 **19.91×**，相比 Qwen2.5-1.5B（229 MB）缩小 **2.9×**。

### (4) 核心算法、在线/离线开销与复杂度
- **离线**：128 个 Meta Tokens 的 KV 与 SSM 初态一次性预计算。
- **在线**：3 层全局注意力仍为 $O(T^2)$ Prefill / $O(T)$ KV Cache；其余 29 层 SWA 为 $O(TW)$（$W=1024$）且两两共享 KV，Mamba 头（状态维 16）为 $O(T)$。因此渐近复杂度仍为 $O(T)$ KV、但常数项压低 12×–20×。

### (5) 硬件/内核/系统实现
- PyTorch 完整开源（HuggingFace 已发布 `Hymba-1.5B-Base` / `Instruct`），在 128× NVIDIA A100 上完成预训练（App. E, p. 20）。
- **真实 A100 吞吐实测（8K 序列长，batch=128，遇 OOM 折半 bs，Table 2 & Fig. 2, pp. 2, 6）**：
  - Hymba-1.5B：**664 tok/s**，是 Llama-3.2-3B（191 tok/s）的 **3.49×**、SmolLM2-1.7B（238 tok/s）的 **2.79×**、Qwen2.5-1.5B（469 tok/s）的 **1.42×**、Llama-3.2-1B（535 tok/s）的 **1.24×**。
  - 300M 消融（Table 1 & Table 10）：Llama 721.1 tok/s（414.7 MB）→ 串行 776.3 → 并行 876.7 → 加局域/全局 2399.7 → 加跨层 KV 共享 2756.5 → 加 Meta Tokens 终版 **2695.8 tok/s（40.0 MB）**。

### (6) 实验规模、模型、基准与精确量化结果
- **模型家族**：125M、350M、1.5B（1.52B，32 块，hidden 1600，Table 11），训练语料 DCLM + SmolLM-Corpus + 内部高质量数据，WSD 学习率（3e-3→1e-5），2K→8K 扩展（注：正文 §2.5/App. E 写分项合计 1.3T 而 Fig. 8/Table 2 标 1.5T，存在轻微口径不一致）。
- **SOTA 小模型对标（Table 2, p. 6）**：Hymba-1.5B（1.5T tok）7 任务均值 **61.06%**（MMLU 51.19、ARC-E 76.94、ARC-C 45.90、PIQA 77.31、Wino 66.61、Hella 53.55、SQuAD-C 55.93），超越 11T 训练的 SmolLM2-1.7B（60.04%）、18T 训练的 Qwen2.5-1.5B（59.51%，但 Qwen MMLU 60.92 显著领先）以及 3B 的 Llama-3.2-3B（59.74%，高 `+1.32%`）。纯公开数据版（Table 8）均值仍达 **60.81%**（MMLU 降为 44.31）。125M/350M（Table 6–7）同尺寸均第一（49.35% / 55.34%）。
- **严格同配方 1B 架构对照（Table 3, p. 9，100B SmolLM-Corpus）**：Hymba 全面领先 Mamba2、Mamba2+FFN、Llama3 与 Samba——Wiki PPL **18.62**（Llama3 19.28、Mamba2 19.17、Samba 19.91），LMB PPL **10.38**，Recall 均值 **49.50%**（但 SWDE 54.29 仍显著低于纯 Llama3 75.95，SQuAD-C 44.71 远胜 Llama3 18.70），常识均值 **54.57%**（领先次优 Samba `+1.74%`）。300M 同配方（Table 9）同理领先 `+1.45%`。
- **NIAH 16K 外推（Fig. 10, p. 9，1B 1K 预训→4K 微调→16K 测）**：显著优于 Mamba2（丢首/中）和 Llama3（4K 后崩）。
- **指令微调与 DoRA（Table 4–5, p. 10）**：Hymba-1.5B-Instruct 5 项均值 **49.22%**（GSM8K 58.76、GPQA 31.03、BFCLv2 46.40），超 Qwen2.5-1.5B-Instruct（47.30%）；RoleBench 上 Hymba-DoRA 1.5B（40.0 / 37.9）击败 RoleLlama-7B（35.5 / 33.5）。
- **关键消融（Table 10, p. 19）**：纯 Mamba 召回仅 19.23% → 并行加注意力 49.90% → 全换 SWA 暴跌至 29.78% → 保留 3 层全局恢复至 48.79%（提速 2.74×）；相同 KV 压缩套在纯 Transformer 上召回会崩至 28.18%（证明 SSM 全局总结是激进压缩 KV 的前提！）。均值融合优于拼接融合（45.16% vs 44.56%，且快 1.95×）。

### (7) 对方方案的已知局限与盲区
1. **非真正 $O(1)$ 内存且未验证超长上下文**：保留 3 层全局 Full Attention 导致 KV 仍随 $T$ 线性增长，实验最高仅测到 8K–16K（远不及 Infini-attention 1M、Titans 2M、Jamba 256K）。
2. **结构化精确提取仍有差距**：1B 同配方 SWDE 仅 54.29%，落后纯 Transformer Llama3（75.95%）超 21 个百分点。
3. **未探索大模型扩展与更强线性主干**：最大仅 1.5B；SSM 仍用 Mamba-1（状态维 16）而非 Mamba-2/GDN；完全依赖 FP16 浮点、RoPE 与标准 Softmax。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方的维度**：
  1. **工业级全栈交付与同配方消融**：从 125M→1.5B、1.5T tokens、SFT/DPO/DoRA 到公开权重与 A100 真实 664 tok/s 吞吐，全面击败 3B Transformer；我方尚停留在单模块原型阶段。
  2. **同层并行混合头 + 跨层 KV 共享 + Meta Tokens 系统组合**：把 FP16 KV Cache 压低 11.67×–19.91× 且同时提升精度，对端侧内存受限场景有直接杀伤力。
- **我方领先或具备真实窄增量的维度**：
  1. **存储位宽维度正交可叠加**：Hymba 的 KV 仍为 FP16（2.0 B/elem），我方的无洞 Radix-16 位平面（`1.0 B/elem` 且可 $O(1)$ 丢 Plane 1 至 `0.5 B/elem`）以及纯整数 `E8M0`/Quad-Inner 算子可**直接叠加在 Hymba 的 3 层全局 + 29 层 SWA KV 之上**，再叠一层 2×–4× 带宽压缩与 0-ULP 确定性。
  2. **二阶关联 L1（`IntRLS-Ω`）vs 16 维对角 SSM（Mamba-1）**：我方 L1 具备显式键值关联白化，理论上召回容量高于 16 维对角 SSM。
- **本质重叠**：两者都在做“层内衰减/压缩记忆 + 精确 KV 快照记忆”并行互补，且均针对内存带宽受限的推理硬件。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的判定修正与方向 A 启示
- **判定建议**：维持 **`P / U`**。
- **方向 A 启示**：**Hymba 是下一代纯整数端侧芯片最值得直接借鉴的架构模板！** 将 Hymba 的“同层并行混合头（1:5 精确头:压缩头）+ 仅 3 层全局 + 跨层 KV 共享 + 离线预计算 Meta Tokens”与我方的“无洞 Radix-16 位平面 KV + `Q32` 结合律 + 纯整数线性/非线性核”结合，可以在芯片级把端侧 1.5B–7B 的 KV 显存再压 2×–4×（等效相对标准 Transformer 达 **40×–80×**），同时 Meta Tokens 还能天然压低注意力熵、大幅提升我方 `Quad-Inner` 稀疏有限支集核的零稀疏率！

---

## 五、论文 5：`2403.19887` — Jamba (*A Hybrid Transformer-Mamba Language Model*)

- **文献信息**：Opher Lieber*, Barak Lenz*, ..., Yoav Shoham (AI21 Labs), *Jamba: A Hybrid Transformer-Mamba Language Model*, `arXiv:2403.19887v2 [cs.CL]`, 3 Jul 2024（全文 17 页，**已读 pp. 1–17**）。

### (1) 核心问题与适用前提
- **问题**：生产级大模型（几十 B 参数）在长上下文（128K–256K）下受困于 Transformer 的巨型 KV Cache 与推理低吞吐；而纯 Mamba 虽高效，却在大规模下落后于 Transformer 且缺乏自发上下文学习（ICL）与诱导头（induction heads）涌现能力。
- **适用前提**：面向**单张 80GB GPU 可部署的生产级超大规模 MoE 底座模型（52B 总参 / 12B 激活，256K 上下文）**，通过串行交错 Transformer 与 Mamba 层并隔层引入 MoE，在质量、显存与长上下文吞吐间取工程最优。

### (2) 数学原理、精确公式/定理与证明深度
- **参数化架构设计空间（§2, pp. 3–5）**：由 5 个结构超参定义 Jamba Block——块内层数 $l$、Attention:Mamba 比例 $a:m$、MoE 间隔 $e$、总专家数 $n$、Top-$K$ 激活数 $K$。
  - 发布版 Jamba-v0.1：4 个 Jamba Block × $l=8$ = **32 层**，$a:m = \mathbf{1:7}$（仅 **4 层 Attention** + 28 层 Mamba），$e=2$（16 层 MoE），$n=16$，$K=2$；采用 GQA、SwiGLU、64K BPE 词表（单数字分词）。
- **三项关键大规模工程机理发现**：
  1. **无需显式位置编码（去 RoPE，§2 p. 5; §6.5 pp. 12–13, Table 8）**：前置 Mamba 层天然提供隐式位置信息，完全去掉 RoPE 后在 1.3B/250B 消融中与 Jamba+RoPE 持平甚至略优（NarrativeQA 50.5 vs 46.2，BoolQ 68.9 vs 67.9，C4/Books/Code log-prob 完全一致 `-0.516/-0.623/-0.299`）。
  2. **Mamba 大规模训练失稳与内部 RMSNorm（§6.4 pp. 12–13, Fig. 9）**：1.3B 时平稳，但扩至 12B/52B 时 Mamba 内部激活爆炸引发严重 loss spikes，必须在 Mamba 层内部加入 RMSNorm 才能稳定。
  3. **诱导头涌现解释混合必要性（§6.2 pp. 11–12, Table 6 & Fig. 8）**：纯 Mamba 在需严格遵循输出格式的 ICL 任务上暴跌（IMDB 48.8 vs Attention 84.1，NarrativeQA 27.7 vs 45.8）；仅需 1/8 的注意力层即可在全部注意力层涌现 12 个诱导头，使 IMDB 跃升至 90.9、NarrativeQA 恢复至 43.7。
- **证明深度**：**零公式、零定理、零证明**；纯粹的大规模架构系统工程与实证消融论文。

### (3) 数值格式、编码、尺度与比特开销
- 训练与 4 卡推理采用标准 FP16/BF16；单 80GB A100 部署采用 **INT8 权重量化**（52B 权重 + 140K 上下文装入单张 80GB GPU）。
- **256K 上下文 FP16 KV Cache（Table 1, p. 4）**：Jamba 仅 **4 GB**，对比 Mixtral-8x7B（32 GB）缩小 **8×**，对比 Llama-2-6.7B（128 GB）缩小 **32×**。

### (4) 核心算法、在线/离线开销与复杂度
- 28/32 层为 $O(T)$ Mamba，4/32 层为 $O(T^2)$ 全局 GQA 注意力；故渐近复杂度仍为 $O(T^2)$ Prefill / $O(T)$ KV Cache，但注意力占比压至 $1/8$。MoE 隔层部署（$e=2$）减少了一半的专家并行 All-to-All 通信依赖。

### (5) 硬件/内核/系统实现
- 在 NVIDIA H100 集群上使用自研训练框架（FSDP + TP + SP + EP）训练（§4, p. 6）；权重以 Apache 2.0 协议开源（`ai21labs/Jamba-v0.1`）。
- **实测 A100 80GB 吞吐与容量（Fig. 2–3, pp. 5–6）**：
  - 单卡 A100 80GB（INT8 权重）：最大支持 **140K 上下文**（Mixtral 的 2×、Llama-2-70B 的 7×）；8K 上下文生成 512 token、大 batch=16 下吞吐达 Mixtral 的 **3×**（Mixtral 在 bs=16 直接 OOM）。
  - 4×A100（无量化，bs=1，生成 512 token）：**128K 上下文吞吐达 Mixtral 的 3×**（Llama-2-70B OOM）。

### (6) 实验规模、模型、基准与精确量化结果
- **主模型**：52B 总参 / 12B 激活，训练支持至 1M 上下文，发布版支持 256K；消融含 1.3B（250B tokens）与 7B（50B tokens）。
- **标准基准（Table 2, p. 7）**：Jamba（52B/12B）vs Mixtral-8x7B（46.7B/12.9B）vs Llama-2-70B：
  - 领先/持平项：HellaSwag **87.1**（86.7 / 85.3）、WinoGrande **82.5**（81.2 / 80.2）、PIQA **83.2**（83 / 82.8）、BoolQ 88.2（88.4 / 85）、QuAC 40.9（40.9 / 42.4）、GSM8K 59.9（60.4 / 55.3）、NQ 45.9（44.8 / 46.9）。
  - 略落后项：MMLU 67.4（Mixtral 70.6 / L2-70B 69.8）、HumanEval 29.3（34.8 / 29.9）、BBH 45.4（50.3 / 51.2）、ARC-E 73.5（77.6 / 80.2）、ARC-C 64.4（66 / 67.3）。
- **长上下文评测（Fig. 4–5 & Table 3, pp. 8–9）**：
  - **256K NIAH（Fig. 4）**：仅靠 4 层注意力在 2K–256K 几乎全深度保持近满分召回。
  - **128K 多样本 ICL（Fig. 5）**：在 TREC-Fine（50 类）与 Banking77（77 类）上大样本区显著超越 Mixtral，NLU Intent（68 类）与 CLINC150（150 类）持平。
  - **L-Eval 3-shot 长文档 QA（Table 3, 6K–62K+）**：均值 F1 **0.44** vs Mixtral 0.43（LongFQA 0.44 vs 0.42、NQ 0.60 vs 0.58、NarrativeQA 0.30 vs 0.29）。
- **比例与 MoE 消融（Tables 4, 5, 7, pp. 9–12）**：1.3B/250B 下 `1:3` 与 `1:7` 几乎无差（OLLM 37.2, C4 `-0.533`），均优于纯 Attention（36.4, `-0.543`）与纯 Mamba（36.1, `-0.543`）；7B/50B 下 `1:7` 亦胜纯 Attention/Mamba；加 MoE 使 7B OLLM 从 36.6 升至 38.1、NQ 从 15.4 升至 18.9。

### (7) 对方方案的已知局限与盲区
1. **仍未消除二次复杂度与线性 KV 增长**：4 层全局注意力在 256K 仍占 4 GB，扩展到 1M 仍需 16 GB KV 与 $O(T^2)$ Prefill。
2. **层间串行混合并非最优**：后续 Hymba（Fig. 11/Table 1）与 Titans（Table 1）均证明串行堆叠（MAL/Jamba/Samba 式）在感受野与召回/缓存比上弱于层内并行融合。
3. **复杂推理与代码能力偏弱**：MMLU、HumanEval、BBH 均落后同级别 Mixtral 3–5.5 分；训练数据与训练框架完全闭源；内部仍重度依赖浮点 RMSNorm、SwiGLU 与 Softmax。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方的维度**：
  1. **绝对生产规模与真实长上下文能力**：52B MoE、1M 训练 / 256K 发布、单卡 80GB 跑 140K、128K 吞吐 3× Mixtral，且有 1.3B/7B/52B 完整扩展曲线与失稳诊断（Mamba 内部 RMSNorm）；我方在规模上完全不在同一量级。
  2. **去 RoPE 的 1.3B/250B 严格消融（Table 8）**：Jamba 用 250B tokens 实证了 SSM+Attention 混合架构无需 RoPE（这直接覆盖了我方 5.7“去 RoPE”主张的大规模可行性证明）。
- **我方领先或具备真实窄增量的维度**：
  1. **全栈纯整数 0-FP + 位平面存储**：Jamba 仅在推理期做传统 INT8 权重量化，KV Cache 仍为 FP16、算子全浮点；我方具备纯 `int64` 动态定点算子、无洞 Radix-16 位平面（权重与 KV 均可渐进降级）及零 FPU 硬件通路。
  2. **二阶关联 L1 与按需路由**：Jamba 的 4 层注意力是对全序列所有 token 无差别存全量 KV；我方尝试通过新颖度 $\gamma_t$ 仅将高新颖度 token 写入 L2，减少冗余 KV 存储。
- **本质重叠**：二者共享“用少量精确注意力/KV 弥补大部分循环状态层的长距召回与诱导头缺陷”以及“借助循环层隐式位置信息省去 RoPE”的设计思想。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的判定修正与方向 A 启示
- **判定建议**：5.6 维持 **`P / U`**；同时建议在 **条目 5.7（UCMC 去 RMSNorm/RoPE/Softmax）** 中补充引用 **Jamba [2403.19887] (§6.4 揭示大规模 SSM 去掉 RMSNorm 会触发激活爆炸失稳；§6.5 早已实现无 RoPE 混合大模型)**——这对我方 5.7“完全去 RMSNorm”提出了极高风险预警！
- **方向 A 启示**：Jamba §6.4 的 52B 失稳经验对方向 A 至关重要：**小模型（309M/1.03B 几百步）上看似能去掉 RMSNorm，不代表 7B–52B 长期训练不会激活爆炸**。我方已验证纯 `int64` `Q52` `RMSNorm` 精度超越 FP64 且延迟极低，因此在下一代原生整数芯片上**保留纯整数移位/查表 RMSNorm（或块级 `E8M0` 指数归一化）比硬砍 RMSNorm 稳健得多**；而“去 RoPE”则已被 Jamba 验证在大规模可行，可放心在原生混合整数架构中采用以彻底规避旋转位置编码的三角函数开销。

---

## 六、本单元对 `CLAIMS_VS_PRIOR_ART.md` 的总审计与方向 A 可执行路线图

### 6.1 判定修正总表

| 条目 | 原判定 | 审计后判定 | 关键修正与边界补充 |
| :--- | :--- | :--- | :--- |
| **5.6**（UCMC-Ω + 外置 KV：IntRLS L1 + 位平面 L2） | `P / U` | **维持 `P / U`（收窄增量、补齐 4 条硬边界）** | 1. 5 篇全文均在 340M–52B 端到端预训练上全面覆盖“压缩循环状态 L1 + 精确 KV L2”范式（尤以 **HOLA [2607.02303]** 的“Delta 状态 + 无参惊奇驱逐精确 KV”重叠度最高）。<br>2. 将原备注“增量：整数精确实现”精准修正为：**唯一窄增量 = 二阶 Sherman-Morrison RLS 白化（待与 `2604.21100` 对标） + 动态 `Q8..Q52` 纯整数 0-ULP + `S=2` 可截断位平面 L2**。<br>3. 显式登记 4 条源码级硬伤：(a) L1 无遗忘门、满 $d$ 即永久冻结，L2 无驱逐退化为 $O(T)$ 线性扫描；(b) 无分块并行训练算法；(c) 硬 `argmax` Z-score 读出不可微且不支持多键聚合；(d) `ucmc_conformal_mixer.v` 仍为已证伪的旧版 EMA（MQAR 1.6–12.5%），非 `IntRLS-Ω` RTL。 |
| **5.5**（反 RoPE 恢复 IntRLS 门控） | `P / U` | **维持 `P / U`（补录先驱）** | 补录 **Infini-attention [2404.07143] §4.1**（2024 年已明确在压缩记忆侧去除 PE、仅对局部注意力加 PE）。 |
| **5.7**（UCMC 去 RMSNorm/RoPE/Softmax） | `P / U` | **维持 `P / U`（补录先驱与风险预警）** | 补录 **Jamba [2403.19887] §6.5**（1.3B/250B 实证 SSM+Attn 混合无需 RoPE）与 **§6.4**（预警：12B/52B 规模下 SSM 去掉 RMSNorm 会触发严重激活爆炸失稳）。 |

### 6.2 对方向 A（下一代原生整数芯片与理论发文）的可执行启示

1. **架构收敛（面向下一代原生整数芯片的 `Int-Hybrid-Head NPU`）**：
   - **放弃旧 EMA 路线与无遗忘/无界 L2 的当前原型**；直接融合 5 篇先驱的共识最优结构与我方独有的纯整数/位平面底座：
     - **宏观拓扑**：采用 **Hymba + Titans-MAG 的同层并行混合头**（无需 RoPE，参考 Jamba §6.5），配离线预计算 Meta Tokens（压低注意力熵，直接放大我方 `Quad-Inner` 有限支集核的精确零稀疏率）。
     - **L1 压缩分支**：给 `IntRLS-Ω` / GDN 补上**纯移位数据相关遗忘门**（$\alpha_t = 1 - 2^{-k_t}$），并推导**分块 Woodbury 并行更新（Chunked Block-RLS）**以解锁 GPU/NPU 张量核并行训练；硬件上需严格评估 $d \times d$ 逆协方差 $Q_t$ 的 SRAM 翻倍代价，与对角/低秩预处理 GDN 做面积-召回 Pareto 对比。
     - **L2 精确外存分支**：改为**严格有界容量 $w$ 的无洞 Radix-16 位平面 Cache**，采用 **HOLA 式值残差写入幅值 $\beta_t \|e_t\|$（纯整数 $L_1$ 或 $L_2^2$）联合 Key 新颖度 $\gamma_t$** 驱逐；读出改用**解耦尺度 + 纯整数单遍 `E8M0` 在线 Softmax 或 `Quad-Inner` 稀疏核**替代硬 `argmax`；在显存/带宽受限时执行 $O(1)$ 零重排丢弃 Plane 1（叠加 Hymba 跨层 KV 共享后可达相对 FP16 Transformer 的 **40×–80×** KV 压缩）。
     - **RTL 诚实闭环**：升级 `hardware/rtl_ucmc_npu/` 至新版混合头 RTL，并以 **MXFP4+FP32 累加的 Hymba/HOLA**（而非 BF16+SFU）作为公平 7nm 门级综合对标基线。
2. **理论与顶会发文切入点**：
   - **理论主攻（补足 HOLA 无定理、Titans 定理 4.1 无证明的空白）**：建立 **有限定点精度 $Q_b$ 下，相关键分布（相关系数 $\rho$）的一阶 Delta/SGD vs 二阶正则化 RLS 关联记忆容量与条件数误差严格上下界**，并将三项主方程推广为“L1 固定秩状态 + L2 有界位平面深度 $S \in \{1,2\}$”的**联合率失真记忆分配定理**。
   - **最小高信噪比实证实验**：直接对齐 **HOLA 的 340M / SlimPajama-15B / ctx-2048 公开配方**（单机 8 卡可复现），同口径对比 GDN、HOLA、Titans-MAG 与我方“纯整数分块有遗忘混合记忆 + 有界位平面 L2”在 WikiText、FDA/SWDE 与 RULER 2k–32k（含多针 MK/MV/MQ）上的精度与字节带宽——这是将 5.6 彻底摘掉 `U` 帽子的唯一硬路径。

---

## 七、全维度横向对比总表

| 维度 | 我方：`IntRLS-Ω + BitPlane L2`（及旧 RTL `ucmc_conformal_mixer.v`） | HOLA (`2607.02303`) | Infini-attention (`2404.07143`) | Titans (`2501.00663`) | Hymba (`2411.13676`) | Jamba (`2403.19887`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **混合范式与记忆层级** | 同模块 L1 关联状态 + L2 溢出精确 KV（硬切换） | 同层并行：GDN L1 + 有界惊奇精确 KV L2（加法融合） | 同层并行：段内局部因果 Attn + 跨段压缩线性记忆（标量门控） | 3 变体：MAC（上下文）/ MAG（并行门控）/ MAL（串行）+ 持久记忆 | 同层并行混合头（Attn 快照 + Mamba 衰减）+ Meta Tokens | 层间串行交错（1:7 Attn:Mamba）+ 隔层 MoE |
| **L1 压缩状态与更新律** | **二阶精确 RLS** $(S_t, Q_t)$ Sherman-Morrison（**无遗忘门**，满 $d$ 冻结）；旧 RTL 为标量 EMA | 一阶 Gated DeltaNet（数据相关遗忘 $\alpha_t$ + 残差写入 $\beta_t k_t e_t^\top$） | 一阶线性累加 / 段级批量 Delta（`ELU+1`，**无遗忘门**） | **深层 MLP**（$L_{\mathcal{M}}\ge 2$）测试时 SGD + **动量惊奇 $\eta_t$ + 权重衰减 $\alpha_t$** | Mamba-1 对角 SSM（状态维 16，选择性遗忘） | Mamba-1 对角 SSM（内部加 RMSNorm 防大规模爆炸） |
| **L2 / 精确 KV 策略与容量** | **无容量上限**（满 $d$ 后全溢出 $O(T)$）；支持 $O(1)$ 丢 Plane 1 减半字节 | **严格有界** $w=64$ + 块 $C=256$ + 1 sink（$O(1)$），按无参 $\beta_t\|e_t\|$ 驱逐 | 仅当前段 $N=2048$ 局部 KV（$O(1)$ 跨段丢弃） | MAC 段内 $C$ / MAG&MAL 滑窗 SWA（$O(1)$） | 3 层全局 Full Attn（$O(T)$）+ 29 层 SWA（$W=1024$）+ 跨层 KV 共享 | 4 层全局 Full GQA（$O(T)$，256K 仅 4GB） |
| **L2 读出与位置编码** | 无除法纯 `int64` 留一法 Z-score **硬 `argmax`**；存量 7B 用反 RoPE 恢复 Pre-RoPE 门控 | 解耦 $\mathrm{RMSNorm}_\gamma$ 锐化 Softmax；GDN 无 RoPE | 压缩记忆严格 **Pre-PE**；局部注意力加 PE | 局部/段内标准 Softmax + 持久记忆前缀 | 标准 Softmax + RoPE（2K→8K 调基频）+ Meta Tokens 降熵 | 标准 Softmax，**完全无 RoPE**（Mamba 提供隐式位置） |
| **并行训练能力** | **无**（逐 token 串行循环，尚未预训练 LLM） | 块级并行（$C=256$），训练推理 top-$w$ 语义一致 | 段级 BPTT + `jax.lax.scan` + 梯度检查点 | 块内矩阵乘近似 + 动量并行结合扫描（Parallel Scan） | Mamba 并行扫描 + FlashAttention 标准训练 | Mamba + FlashAttention + FSDP/TP/SP/EP |
| **数值格式与确定性** | **100% 纯 `int64` 动态 `Q8..Q52`** + `S=2` `uint8` 位平面；四端严格 **`0 ULP`** | BF16 浮点（无量化、非确定性） | 标准浮点 FP32/BF16（无量化） | 标准浮点 PyTorch/JAX（无量化） | FP16/BF16 浮点（无量化） | 训练 BF16/FP16；单卡推理用 **INT8 权重** + FP16 KV |
| **理论证明深度** | 合成解耦与条件数守卫，无容量定理（待补） | 概念形式化（Def 1–2）+ 秩-1 范数分解，无定理 | 零定理/零证明 | 宣称 **Thm 4.1 超越 $\mathsf{TC}^0$ 但全文无证明** | 零定理（有 ERF/熵/头重要性实证诊断） | 零公式/零定理（大规模工程消融与诱导头诊断） |
| **硬件/内核与真实吞吐** | 融合单 token Triton `int64` 核（写 0.169 / 读 0.074 ms）；旧 EMA RTL 7nm 综合（非 IntRLS） | PyTorch `sdpa`；无吞吐延迟数据；32k/128k 峰值显存 0.75 vs 0.72 GB | JAX `scan`；无吞吐延迟数据；状态压缩 114× | FlashAttention 加速 MAL 略快；纯 LMM 略慢于 Mamba2/GDN；无推理延迟 | A100 8K bs=128 实测 **664 tok/s**（3.49× Llama-3.2-3B），KV **79 MB**（11.67× 缩小） | 单 A100 INT8 跑 140K，bs=16 **3× Mixtral**；4×A100 128K **3× Mixtral** |
| **实测模型规模与代表成绩** | **无端到端预训练**；合成 MQAR $d=64, T=4096$ 100%；冻结 Qwen2.5-7B 合成 4K NIAH 9× 压缩 PASS | 340M / 15B tok：Wiki **22.92**（胜 T++ 26.88）、FDA 20.1、SWDE 35.9、32k S-NIAH-1 **0.58** | 1B（1M Passkey 微调 **100%**，零样本 6–14%）；8B（500K BookSum **18.5** SOTA） | 760M / 30B tok：Wiki **18.61**、Avg **52.51**；16K S-NIAH **95–98%**；>2M BABILong 领先 | 1.5B / 1.5T tok：Avg **61.06%**（胜 Llama-3.2-3B 59.74%）；1B 16K NIAH 领先 | **52B/12B MoE**：Hella 87.1、MMLU 67.4、**256K NIAH 近满分**、L-Eval 0.44 胜 Mixtral |
| **对 5.6 判定的影响** | 基线判定：**`P / U`**（需收窄增量并补齐 4 条源码边界） | **最直接先驱**：完整端到端验证“Delta L1 + 惊奇精确 KV L2” | 覆盖同层混合 + **Pre-PE 记忆**（同步补录至 5.5） | 覆盖深层测试时记忆 + 遗忘/动量 + 并行训练 | 覆盖同层并行混合头 + KV 极简压缩（端侧最优参考） | 覆盖生产级 52B 混合 + **无 RoPE** + 去 RMSNorm 失稳预警（补录至 5.7） |
