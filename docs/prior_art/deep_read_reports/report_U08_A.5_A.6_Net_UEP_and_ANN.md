# 任务单元 U08 学术精读对比审计报告：`A.5`（BP-Net/PET 位平面分层传输）与 `A.6`（BitPlane-ANN 认证零误杀检索）

- **任务单元**：`U08_A.5_A.6_Net_UEP_and_ANN`
- **对应主张编号**：`A.5`（SIGCOMM 2027 稿件 `02_SIGCOMM2027_BPNet/paper/main.tex`）、`A.6`（VLDB/SIGMOD 2027 稿件 `07_VLDB2027_BitPlaneANN/paper/main.tex`）
- **精读对象（5 篇，全部全文通读含附录，无漏读）**：
  1. `1204.3391` — *Rateless Codes with Progressive Recovery for Layered Multimedia Delivery*（5/5 页，状态：`READ_FULL`）
  2. `2603.02470` — *Video TokenCom: Textual Intent-guided Multi-Rate Video Token Communications with UEP-based Adaptive Source–Channel Coding*（12/12 页，状态：`READ_FULL`）
  3. `2405.12497` — *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*（22/22 页，含 Appendix A–F，状态：`READ_FULL`）
  4. `2409.09913` — *Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search*（Extended RaBitQ，16/16 页，含 Appendix A–C，状态：`READ_FULL`）
  5. `2610.02652` — *RaBitQ-SSD: Split Codes and Pipelined I/O for SSD-Resident Vector Search*（18/18 页，含 Appendix A–C，状态：`READ_FULL`）
- **核对的我方文档**：
  - [BP-Net `main.tex`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/02_SIGCOMM2027_BPNet/paper/main.tex)（876 行全文）
  - [BitPlane-ANN `main.tex`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/07_VLDB2027_BitPlaneANN/paper/main.tex)（749 行全文）
  - [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)（126 行全文）

---

## 执行摘要（核心审计结论）

1. **`A.5`（BP-Net / PET-BP-Net）**：维持 **`P / U`** 判定，但**必须修正先驱锚点与适用域边界**。精读显示，`1204.3391`（广播无率码横向拼包 PRC）和 `2603.02470`（窄带无线语义视频 Token 分类 UEP）与我方数据中心标量位平面双队列传输存在显著场景代差，真正压迫我方新颖性的先驱是经典 **PET (1996) / ULP (2000)** 及我方论文 §5 自引的数据中心/KV 近邻（**HotNets 2024 Gradient Bit-Trimming、MLT、PriorityFEC `2610.21390`、Lynx `2607.01831`、CacheGen**）。更关键的是，我方自身审计实验（Table 3 & Table 4）已证实：在常规数据中心低丢包/低 RTT 区间（$p \le 5\%$–$10\%, \text{RTT} \le 50\,\mu\text{s}$），可靠压缩 IRN（4b/6b/8b）与混合 `IRN-4b+OppQ1` 严格压制开环 PET-BP-Net；PET-BP-Net 仅在突发丢包 $p \ge 10\%$–$20\%$ 或高 RTT（$\ge 100$–$200\,\mu\text{s}$）+ 对称反馈丢包区间胜出，且网络侧仍缺真实交换机/NIC 实测（`U`）。
2. **`A.6`（BitPlane-ANN）**：维持 **`P`** 判定，但**必须精准剥离“本质重叠”与“真实窄增量”**。精读 RaBitQ 三部曲证实：**“旋转 + 位平面拆分存储（MSB 粗码先行剪枝，残差位按需增量读取并复用内积）”这一核心范式已在 Extended RaBitQ（`2409.09913` §4.2 Eq. (13)–(14)）中明确提出**，并被 RaBitQ-SSD（`2610.02652`）用 Split-RaBitQ + 异步 NVMe 调度流水线推到了**单机单盘 10B 向量 3,210 QPS**（领先我方实测最大规模 1.2M 约 4 个数量级）。但另一方面，RaBitQ 全家均为**概率界 + `-Ofast` 非确定性近似检索**（RaBitQ-SSD `Full` 模式在 $k=100$ 下 64.15% 查询返回结果随 I/O 完成顺序变化），且 $D_m$ 为静态构建期切分；我方在 **(i) 可执行无 FMA binary64 IEEE-754 确定性零误杀认证（Theorem 2）**、**(ii) 分区级 $O(1)$ 微秒零拷贝冷热降级（Slab-Pool Tiering）**、**(iii) $O(D\log D)$ 能量加权自适应 $H_{128}D_s$ 门控** 三点上存在真实、窄而具体的差异化增量，但同时也暴露出确定性最坏界在低对比度高维语料（Llama-3.1-8B 4096D）下崩塌的数学天花板。

---

## 一、对应主张 `A.5` 的先驱精读审计

### 论文 1：`1204.3391` — Progressive Rateless Codes (PRC)
> **全称**：*Rateless Codes with Progressive Recovery for Layered Multimedia Delivery*（Zhao Chen, Liuguo Yin, Mai Xu, Jianhua Lu，清华大学，arXiv:1204.3391v2，2012 年 6 月，共 5 页，已全文精读 p.1–5）

#### (1) 核心问题与适用前提
- **核心问题**：在二进制删除信道（BEC）的多播/广播分层多媒体传输（如 JPEG2000、H.264/SVC、MPEG-TS 基底层 + 增强层）中，传统等保护（EEP）喷泉码在接收包不足时全盘失效；而现有非均匀纠错保护（UEP）无率码存在两类缺陷：分立编码（SP-FEC）无视层间依赖且有限码长下采样方差大，扩展窗/层感知编码（LA-FEC）破坏高层规则度分布导致全恢复开销恶化（p.1–2）。
- **适用前提**：
  1. 无反馈或弱反馈广播/多播 BEC 信道（随机均匀独立丢包，接收性能仅由总接收包数 $R$ 决定，**不建模突发相关丢包**）；
  2. 多媒体流具备严格层级依赖（Layer 1 最重要，Layer 2 依赖 Layer 1，层占比 $k_i/K$ 为常数，p.3）；
  3. 允许跨整个源块 $N$ 个符号缓存等待译码（无严格单流微秒级 FCT 约束，Table I 显示其 Layer 1 缓存时延是 SP-FEC 的 2 倍）。

#### (2) 数学原理、精确公式/定理与证明深度
- **并行重塑构造（§III-A, p.3）**：设 $m$ 层源块共 $K = \sum_{i=1}^m k_i$ 个符号，每符号 $T$ 字节，总输出 $N$ 个符号（总码率 $\gamma = K/N$）。将第 $i$ 层符号字节长度重塑为 $T_i$（满足 $\sum_{i=1}^m T_i = T$），则重塑后第 $i$ 层源符号数变为 $k_i^* = k_i T / T_i$。若对各层分配与 SP-FEC 相等字节数的冗余 $p_i T = (N - k_i^*) T_i$（输出数 $n_i = k_i + p_i$，码率 $r_i = k_i / n_i$），则 **Eq. (1)（p.3）** 给出：
  $$k_i^* = \frac{k_i T}{T_i} = \frac{k_i T}{n_i T / N} = N \cdot \frac{k_i}{n_i} = N r_i$$
  每个输出包打包每层各 1 个重塑编码符号（实质是 Albanese 1996 PET 思想的 Raptor 无率码化）。
- **理想恢复概率对比（§III-B, p.3–4）**：
  - PRC 在理想无率码下呈阶跃函数（**Eq. (2)**）：$\mathrm{Pr}_i(R) = 1$ 当且仅当 $R \ge k_i^* = N r_i$，否则为 $0$。令 $r_1 \le r_2 \le \dots \le r_m$ 即可保证按层序渐进恢复。
  - SP-FEC 在接收 $R$ 个包时，属于第 $i$ 层的接收包数服从超几何分布 $X \sim H(n_i, R, N)$，其恢复概率为超几何尾概率（**Eq. (3)–(4)**）：
    $$\mathrm{Pr}'_i(R) = \sum_{x=k_i}^{\min\{R, n_i\}} \frac{\binom{n_i}{x}\binom{N-n_i}{R-x}}{\binom{N}{R}} = P(X \ge k_i \mid n_i, R, N)$$
- **三条引理与证明深度（p.3–4）**：
  - **Lemma 1（p.3–4）**：$\mathrm{Pr}'_i(R)$ 关于 $R$ 单调非减（用组合恒等式严格证明 $\mathrm{Pr}'_i(R+1) = \mathrm{Pr}'_i(R) + \binom{R}{k_i-1}\binom{N-R-1}{n_i-k_i}/\binom{N}{n_i}$）。
  - **Lemma 2（p.4）**：固定接收率 $r = R/N > r_i$ 且 $\eta_i = n_i/N$ 固定时，通过正态近似 $\mathrm{Pr}'_i(Nr) \approx \Phi\!\left(\frac{(r-r_i)\sqrt{N}}{\sqrt{r(1-r)(1-\eta_i)}}\right)$（**Eq. (7)**）说明其随 $N$ 递增（**注：Eq. (5) 均值 $\mu=R n_i/N$、方差 $\sigma^2 = N r(1-r)\eta_i(1-\eta_i)$，但 Eq. (7) 分子代入 $k_i - \mu = N\eta_i(r_i - r)$ 后除以 $\sigma$ 实际应含因子 $\sqrt{\eta_i}$，论文 Eq. (7) 漏写了 $\sqrt{\eta_i}$，虽不影响单调性与极限结论，属轻微推导疏漏**）。
  - **Lemma 3（p.4）**：当 $r > r_i$ 且 $N \to \infty$ 时，$\lim_{N\to\infty} \mathrm{Pr}'_i(Nr) = \mathrm{Pr}_i(Nr) = 1$（**Eq. (8)**），说明 SP-FEC 仅在渐近意义下追平 PRC，有限码长 $N$ 下 PRC 严格占优。
- **证明深度评价**：中等偏浅（基于理想 MDS/无率假设与超几何正态近似，未分析实际 Raptor 有限块长开销分布或突发信道相关删失）。

#### (3) 数值格式、编码、尺度与比特开销
- **对象格式**：通用字节流（仿真以 MPEG-TS 为例，包长 $T = 188$ 字节，p.4），无任何张量数值表示、浮点尺度或量化设计。
- **编码与开销**：采用 3GPP TS 26.346 标准 Raptor 码（LDPC 预编码 + LT 码）。仿真配置两层：$k_1/K = 5/13$，$k_2/K = 8/13$，分配 $r_1 = 0.5$、$r_2 = 0.8$，总码率 $\gamma = K/N = 650/1000 = 0.65$（即 35% 总冗余，无额外信令开销分析）。实际 Raptor 译码在 $N=1000$ 时开销约 2%，$N=500$ 时约 4%（p.4）。

#### (4) 核心算法、在线/离线开销与复杂度
- **编码/译码流程**：将 $m$ 层切分重塑为 $T_i$ 字节的子符号 $\to$ 并行运行 $m$ 个独立 Raptor 编码器生成 $N$ 个子符号 $\to$ 按序号拼装成 $N$ 个输出包；接收端拆包后并行送入 $m$ 个 Raptor 译码器（BP 或 ML 译码，Raptor 为线性时间 $O(k_i^*)$）。
- **关键隐性时延代价（Table I, p.5）**：因为 Layer 1 被均匀打散到全部 $N$ 个输出包中，接收端必须等到收到约 $N r_1$ 个总包才能恢复 Layer 1，而在 SP-FEC 中 Layer 1 集中在前 $n_1$ 个包发出。**Table I** 实测平均缓存时延（以单符号发送时间为单位）：
  - $N=1000$：PRC Layer 1 = **501.60**（vs SP-FEC **251.62**，LA-FEC **252.52**，慢 2×）；PRC Layer 2 = **801.59**（vs SP-FEC 901.62，快 11%）。
  - $N=500$：PRC Layer 1 = **251.63**（vs SP-FEC **127.01**，LA-FEC **127.80**）；PRC Layer 2 = **401.62**（vs SP-FEC 451.49）。

#### (5) 硬件/内核/系统实现
- **无任何硬件/GPU/NIC/内核/系统实现**。全篇仅为数值仿真（3GPP TS 26.346 Raptor 码软件仿真），未报告吞吐量、CPU/GPU 耗时、报文头格式、协议状态机或网络排队行为。

#### (6) 实验规模、模型、基准与精确量化结果
- **规模与基准**：两层抽象字节流（$T=188$ B），仅测两个块长 $(N=1000, K=650)$ 和 $(N=500, K=325)$，对比 SP-FEC 与 Hellge et al. LA-FEC [13]。
- **精确量化结果（p.4–5, Fig. 4–5, Table I）**：
  - 在目标丢包率 $\text{PLR} \le 10^{-4}$（成功接收比 SRR）下，Layer 1 恢复所需接收包比例：PRC 约 52%（$N=1000$）/ 54%（$N=500$），比 SP-FEC 与 LA-FEC **降低超过 5%（$N=1000$）至 7%（$N=500$）的接收符号开销**（Fig. 4）。
  - Layer 2 恢复（Fig. 5）：PRC 在接收约 80%–84% 时降至 $\text{PLR} < 10^{-4}$，同样优于 SP-FEC / LA-FEC（需 ~86%–90%）。
  - SP-FEC 与 LA-FEC 曲线几乎重合（因 Raptor 码高效恢复使 Layer 1 在 Layer 2 译码前几乎已独立恢复）。

#### (7) 对方方案的已知局限与盲区
1. **将所有层拼入同一数据包，彻底丧失交换机队列级差异化调度能力**：在数据中心拥塞场景下，ToR 交换机无法只丢弃低优先级层（Layer 2）而保住基底层（Layer 1），一丢全丢。
2. **基底层时延翻倍（Table I）**：由于基底层被摊薄至全块 $N$ 个包，无法像先发基底层那样实现快速流完成或早期消费。
3. **无突发相关性与拥塞建模**：仅假设无记忆随机删除（超几何采样），面对 Gilbert-Elliott 突发丢包或 incast 队列溢出未作任何分析。
4. **纯字节流视角，无数值误差界与系统实现**：未对接 AI 张量量化、零点偏置、GPU 编解码或 RDMA/ToR 协议栈。

#### (8) 与我方对应方案（BP-Net / PET-BP-Net）的硬核逐维对照
- **对方领先/碾压我方之处**：
  1. **消除分立编码的随机采样方差**：在**纯随机丢包且无队列优先级隔离**的广播/单队列信道中，PRC 的“每包跨层打包”能严格避免 SP-FEC 的超几何尾风险（Eq. (3)），同等冗余下在有限块长 $N=500$–$1000$ 比分立编码（SP-FEC）省 5%–7% 接收比；而我方 PET-BP-Net 实质采用的是 **SP-FEC（$Q_0$ 独立 $(94,47)/(92,46)$、$Q_1$ 独立 $(83,75)/(82,74)$）**。
  2. **无率特性（Rateless）**：Raptor 码可按需无限产生编码符号，适应未知或慢变信道丢包率；我方 Cauchy MDS 受限于 $\mathrm{GF}(2^8)$ 固定码率与头字段 $N_a \le 255$（虽支持可选反馈修复 Eq. (6)，但需额外 RTT 且 $N_1 + m^* \le 255$）。
- **我方领先/真实窄增量之处**：
  1. **架构反其道而行之的物理合理性**：在数据中心 shallow-buffer ToR 拥塞场景下，**不能**把 Plane 0 与 Plane 1 拼入同包，必须按队列物理分离（$Q_0$ 限速/ECN 严格优先 + $Q_1$ 拾荒队列尾丢弃），才能让拥塞优先吞噬 Plane 1 而不触碰 Plane 0。
  2. **数值语义与零点保真**：平衡 Radix-16（Eq. (8)）避免偏移二进制 INT8 在 Plane 1 丢弃时的零点偏置崩溃（Qwen3-4B PPL 3.23–3.29 vs 102–170），并建立有限精度 BF16 尺度舍入 $\ell_\infty$ 界与相关突发耦合 SE 界（Theorem 1–3）及精确 $O(N^2)$ Markov-Binomial DP。
  3. **真实 GPU-native 编解码与协议栈工程**：H20 实测 Triton Schechter $O(d^2)$ $\mathrm{GF}(256)$ 批量 8 流译码仅 $182.0\,\mu\text{s}$（166.6× 快于单线程 `-O3` C，89.72 GB/s 逻辑译码带宽）、RFC-894 22-block 无跨包依赖帧格式、因果定时器（Eq. (7)）。
- **本质重叠之处**：分层重要性不等保护（UEP）与“接收端按剩余可用层渐进恢复”的顶层信息论范式本身已是经典（始于 Albanese 1996 PET、Mohr 2000 ULP、`1204.3391` PRC）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及方向 A 启示
- **判定修正**：`A.5` 维持 **`P / U`**。但应修正总表注释：`1204.3391` 仅证明了“分层不等冗余保护”本身是经典先驱，其横向跨层拼包路线与我方数据中心双队列分离路线存在结构分歧；真正需要在总表中置顶对标的近邻是 **PET (1996) / ULP (2000) + HotNets'24 Gradient Bit-Trimming + PriorityFEC (`2610.21390`) + Lynx (`2607.01831`) + MLT (NSDI'24)**。
- **对方向 A 的启示**：在无队列隔离（如跨广域网 WAN 或单优先级光学链路故障）场景下，我方应思考能否引入 **PRC 式跨平面交织/单包混合编码** 以对抗 $Q_0$ 条带内的超几何/突发集中失血（我方 Theorem 3 已坦承单条带 48 包突发即可击穿 50% MDS 尽管全流仅损 6.43%）；而在原生整数芯片/NIC 卸载方向，将 Schechter $O(d^2)$ $\mathrm{GF}(256)$ MDS 与 Radix-16 位平面打包下沉至 SmartNIC/DPU 硬件流水线，才能打破当前 223.2 Gbps 的软件编解码交叉点（Fig. 3），触达 400G/800G 物理上限。

---

### 论文 2：`2603.02470` — Video TokenCom UEP
> **全称**：*Video TokenCom: Textual Intent-guided Multi-Rate Video Token Communications with UEP-based Adaptive Source–Channel Coding*（Jingxuan Men, Mahdi Boloursaz Mashhadi, Ning Wang, Yi Ma, Mike Nilsson, Rahim Tafazolli，萨里大学/布里斯托大学/BT，arXiv:2603.02470v1，2026 年 3 月，共 12 页，已全文精读 p.1–12）

#### (1) 核心问题与适用前提
- **核心问题**：面向 6G 极低码率无线语义视频通信，解决现有基于连续潜变量或端到端 DJSCC 方案泛化性差、与 OSI 分层不兼容、以及未利用离散视频 Token 语义重要度进行差异化信源/信道码率分配的问题（p.1–2）。
- **适用前提**：
  1. 带宽极度受限的无线物理层信道（实验带宽 330 kHz–1060 kHz，SNR $-2$ dB 至 $+8$ dB，码率 165–691 kbps）；
  2. 发送端具备强大的 GPU 算力运行大视觉-语言模型（CLIP）、光流估计和 NVIDIA Cosmos 离散视频 Tokenizer（247.8M 参数、5,424 GFLOPs/帧、65–122 ms/帧 on A6000，p.11）；
  3. 存在显式的用户文本意图（textual intent）输入，且接收端共享同一预训练离散码本解码器 $D(\cdot)$。

#### (2) 数学原理、精确公式/定理与证明深度
- **无任何正式定理或数学证明**，全篇为系统建模与混合整数线性规划（MILP）优化公式：
  1. **文本意图热图与光流掩码映射（§II-B, Eq. (1)–(8), p.3–4）**：首帧 $I_0$ 按 patch 尺寸 $p$（如 ViT-B/32 的 $p=32$）计算 CLIP 余弦相似度热图 $\hat{H}_{i,j} = \cos(f_{\text{img}}(I_0^{(i,j)}), f_{\text{text}}(p))$（Eq. (1)），归一化后阈值化 $M_0^{\text{patch}} = \mathbb{I}[\tilde{H}_{i,j} > \ell]$（Eq. (3)，$\ell=0.6$），最近邻上采样后通过前向光流双线性采样逐帧传播 $M_{k+1} = \mathcal{W}(M_k, F_{k\to k+1})$（Eq. (6)），再经时空平均池化 $\bar{M}_\tau$ 与阈值 $\theta=0.3$ 映射到 3D Token 网格 $S_\tau = \mathbb{I}[\bar{M}_\tau > \theta]$（Eq. (7)–(8)），将 Token 分为意图集合 $\mathcal{S}$ 与非意图集合 $\mathcal{N}$。
  2. **多速率差分 Token 编码（§II-C, Eq. (9)–(15), p.4–5）**：意图 Token 用满精度 $B_{\text{full}} = \lceil\log_2 N\rceil = 16$ bit；非意图 Token 计算与首帧参考 Token 索引之差 $x = Z_\tau^{\text{non}}[i,j] - Z_{\text{ref}}[i,j]$（Eq. (9)），对称截断至 $[-Q, Q]$（$Q = 2^{B_\Delta - 1} - 1$，Eq. (10)–(11)）并平移为无符号整数 $\tilde{\Delta}_\tau = \Delta_\tau + Q \in \{0,\dots,2Q\}$（Eq. (12)），用 $B_\Delta \in \{10,\dots,16\}$ bit 传输。总比特与 BPP 由 Eq. (14)–(15) 给出：$\text{BPP} = \frac{1}{3 d_t d_s^2}(\rho_s B_{\text{full}} + (1-\rho_s) B_\Delta)$。
  3. **UEP 联合失真-时延 MILP（§II-D, Eq. (16)–(29e), p.5–6）**：
     - 意图类候选集 $K_s = \{\text{QPSK}_{1/3}, \text{QPSK}_{1/2}\}$（固定 $B_{\text{full}}$）；非意图类候选集 $K_n = B_n \times M_n$，$B_n=\{10..16\}$，$M_n = \{\text{QPSK}_{1/3}, \text{QPSK}_{1/2}, \text{16QAM}_{1/2}, \text{16QAM}_{3/4}\}$。
     - 频谱效率 $g_{k,\text{raw}}^{(c)} = \rho_{\text{oh}} m_k^{(c)} r_k^{(c)}$（Eq. (16)，$\rho_{\text{oh}}=0.85$），由 3GPP NR 查表得块误码率 $p_k^{(c)} = \text{BLER}(m_k^{(c)}, r_k^{(c)} \mid \gamma)$（Eq. (17)），丢弃的 PDU 直接用首帧参考 Token $Z_{\text{ref}}$ 替换（p.6）。
     - 量化失真用经验指数代理建模 $d_k^{(c)} = \alpha_c e^{-\beta_c B_k^{(c)}}$（Eq. (20)，实验固定 $\alpha_c=1.0, \beta_c=0.2$）。
     - 目标函数（Eq. (29a)–(29e)）：$\min_{\{z_k^{(c)}\}} w_D D_{\text{norm}} + w_T T_{\text{norm}}$（$w_D=w_T=0.5$），满足总时频资源 $\le R_{\max} = \eta W_B T_{\text{RB}}$、每类单选 $\sum_k z_k^{(c)}=1$ 及每类 BLER 上界约束 $p^{(s)} \le p_{\max}^{(s)}, p^{(n)} \le p_{\max}^{(n)}(\text{SNR})$。

#### (3) 数值格式、编码、尺度与比特开销
- **数值格式**：预训练离散码本整数索引（Cosmos 码本 $N=64{,}000 \implies B_{\text{full}} = 16$ bit/token），非意图 Token 为索引空间中的 $B_\Delta \in [10, 16]$ bit 有符号截断差分（**注意：码本索引本身并无保证的线性几何序，直接做整数索引差 $Z_\tau - Z_{\text{ref}}$ 截断实际上依赖 Cosmos 码本邻近索引局部性或静止背景 $x=0$**）。
- **边信息与开销**：首帧语义掩码 + 粗块运动矢量传播（$g \times g$ 块，Eq. (33)），在 1024×640、17 帧、$4\times 4$ 块、$\rho_s=0.7$ 时掩码信令开销约 **1.7%**（p.11）。PDU 大小 1024–1280 字节（Table II）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线**：依赖预训练 NVIDIA Cosmos `DV-8x16x16` / `DV-4x8x8` + CLIP + 光流模型（无需端到端联合重训）。
- **在线**：
  - Algorithm 1（语义提取与光流传播）：逐帧光流 + 首帧 CLIP；
  - Algorithm 2（多速率差分编码与重建）：线性遍历 Token 网格；
  - Algorithm 3（MILP 求解）：二元变量数仅 $N_{\text{bin}} = |K_s| + |K_n| = 2 + 7\times 4 = 30$ 个，虽最坏为 NP-hard，但因候选集极小且每调度窗求解一次，实际开销可忽略。
  - **计算瓶颈在神经编解码本身**：5,424 GFLOPs/帧，247.806M 参数，单张 NVIDIA A6000 上全精度 **65 ms/帧**，多速率差分路径 **122 ms/帧**（p.11）。

#### (5) 硬件/内核/系统实现
- **实现层**：PyTorch 级预训练模型推理 + 无线 PDU 独立随机丢包（按 3GPP NR BLER 查表）离散仿真，H.265 基线调用 `libx265`（FFmpeg CBR 模式）。**无定制 CUDA/Triton 内核、无真实无线 USRP/空口测试床、无真实网络队列或拥塞控制实现**。

#### (6) 实验规模、模型、基准与精确量化结果
- **数据集与模型**：MCL-JCV（裁剪 1024×640）、UVG（1920×1080 及 128×128×30 帧对齐 VC-DM）、Pexels 400 帧 1080p 视频；Cosmos `DV-8x16x16` / `DV-4x8x8` + CLIP ViT-B/32。
- **精确量化结果**：
  1. **超低码率信源对比（Table I, p.8，UVG 128×128×30）**：Video TokenCom 在 **0.013 BPP** 下全面击败 0.02 BPP 的扩散生成基线 VC-DM [25] 和 H.265 [24]：平均 PSNR **26.36** vs 24.47 / 23.28；LPIPS **0.095** vs 0.104 / 0.184；FVD **1289** vs 2087 / 4010。
  2. **长视频码率伸缩（Fig. 4, p.9，400 帧 1080p）**：`DV-4x8x8` 4608 kbps $\to$ `DV-8x16x16` 691 kbps $\to$ 文本意图多速率降到 590 kbps 同时保持意图区画质。
  3. **无线信道 UEP 自适应对比（Table III, p.11，340 kHz BW，MCL-JCV）**：
     - SNR = $-2, 0, 2$ dB 时：TokenCom 自动选 $\text{QPSK}_{1/3}$ 保护意图 Token、$\text{QPSK}_{1/2} + B_\Delta=12$ 传非意图 Token（165 kbps），PSNR 维持 **26.69–27.40 dB**；H.265 在 $-2$ 至 $4$ dB 全部 **Failed**（帧重建率 $<85\%$）。
     - SNR = $6$ dB 时：TokenCom 选 $\text{QPSK}_{1/2}$ / $\text{16QAM}_{1/2}, B_\Delta=16$（173 kbps），PSNR **28.82** vs H.265 **11.24**，并在 6 dB 将 FVD 降低近 **1500**（p.2, 11）。
     - SNR = $8$ dB 时：PSNR **28.82** vs H.265 **27.77**（CBR = $2.2 \times 10^{-3}$）。
  4. **消融实验（Fig. 7, p.11）**：去除 CLIP+光流改为随机选非意图 Token 后，低 $B_\Delta$（10–12 bit）下 CLIP 语义相似度、LPIPS 与 FVD 均显著退化。

#### (7) 对方方案的已知局限与盲区
1. **严重算力与时延开销**：122 ms/帧（A6000，5,424 GFLOPs/帧）完全无法用于微秒级数据中心 AI 通信（KV 迁移或梯度集合通信）。
2. **索引空间直接做差缺乏数学保真度**：对离散 VQ 码本索引直接减法并截断（Eq. (9)–(11)）没有量化误差上界——只要码本不是按距离有序排列，索引差超出 $[-Q, Q]$ 被截断后会跳变到语义毫不相关的码字。
3. **信道与丢包模型过于理想化**：假设 PDU 独立按查表 BLER 丢包，无多流拥塞、无突发相关丢包、无排队动力学；失真模型 $d=\alpha e^{-\beta B}$ 为纯经验拟合。
4. **对比 H.265 时仅给单一 MCS 且无应用层 FEC/重传**：H.265 比特流天然对单包丢失极度脆弱，不加任何 FEC/HARQ 直接与双 MCS UEP 对比放大了低 SNR 下的“Failed”差距。

#### (8) 与我方对应方案（BP-Net / PET-BP-Net）的硬核逐维对照
- **对方领先我方之处**：
  1. **语义级内容感知（Semantic-Aware）**：通过 CLIP + 光流实现任务/意图相关的空间区域差异化保护，能在 0.013 BPP 极端低码率下实现高感知画质（但这是视频语义压缩赛道，与我方无语义先验的通用张量传输目标不同）。
  2. **信源比特精度与物理层 MCS 联合自适应**：根据实时 SNR 动态在 $\{10..16\}$ 比特与 4 种 MCS 间求解 MILP；而我方目前 PET-BP-Net 码率（$50\%/9.7\%$ 或 $50\%/0\%$）为预设固定档位，尚未实现基于在线丢包率估计的动态 $(K_0, K_1)$ 重配。
- **我方领先/真实窄增量之处**：
  1. **数量级更快的编解码与零模型依赖**：我方 GPU Triton 编解码无需 248M 神经网络，H20 单流 pack 仅 $24.2\,\mu\text{s}$（238.1 GB/s）、8 流批量完整译码 $182.0\,\mu\text{s}$（比对方单帧 122 ms 快 ~670×），且对任意 BF16 张量（KV/梯度/权重）零训练通用。
  2. **严格的标量内位平面分层与有限精度误差界**：我方在**每个标量内部**拆出 Plane 0/Plane 1，拥有严格的 BF16 尺度舍入 $\ell_\infty$ 界（Theorem 1）、相关突发 Bernoulli 上界（Theorem 2）与精确 $O(N^2)$ Markov-Binomial 突发尺寸推导（Theorem 3），而非无界的索引差分与经验拟合。
  3. **真实数据中心多流拥塞/队列动力学建模**：我方显式对比了 RoCEv2+PFC、两定时器 IRN（4b/6b/8b 及混合 OppQ1）、DCTCP 与 Uniform-RS，完整审计了 512 KiB 交换机缓存、受害者 RPC 延迟和跨 36 层连续队列携带。
- **本质重叠之处**：两者都体现了“按重要性不等分配保护资源（UEP）以在受限/劣化信道下换取优雅降级”的大原则，但具体技术栈（无线语义视频 Token 分类 vs 数据中心 RDMA 标量位平面双队列 MDS）几乎**没有底层机制重叠**。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及方向 A 启示
- **判定修正**：`A.5` 维持 **`P / U`**，但需在总表中指出：`2603.02470` 属于无线语义视频通信（空间 Token 级 UEP），对我方数据中心张量位平面传输不构成直接机制覆盖；我方 `A.5` 的真正风险来自于 **(a) 我方自己已测出的低 RTT/低丢包区间被 IRN-6b/8b 和 IRN-4b+OppQ1 全面压制**，以及 **(b) 缺乏真实交换机+NIC 硬件测试床验证（`U`）**，还有 **(c) 真正的数据中心近邻 PriorityFEC (`2610.21390`) / HotNets'24 Bit-Trimming / Lynx (`2607.01831`)**。
- **对方向 A 的启示**：借鉴 `2603.02470` 的“信道状态感知自适应码率/精度联合决策”思想——我方 BP-Net 若想在 SIGCOMM/NSDI 突围，不应只做固定 $(50\%, 9.7\%)$ 的静态开环编码，而应利用我方精确的 $O(N^2)$ Markov-Binomial DP 与在线丢包/RTT 观测，做成**自动切换传输模式（低丢包自动走可靠压缩 IRN / 混合 OppQ1，突发劣化或高 RTT 无缝切入开环 PET-BP-Net 并自适应调 $K_0, K_1$）的统一协议栈**；同时用我方 Paper 2 发现的“前缀 KV 承载 54% Fisher 能量（主张 2.3）”做 **Token 位置 × 标量位平面二维 UEP**，形成与 TokenCom 互补但零额外神经网络开销的 AI 原生语义传输。

---

## 二、对应主张 `A.6` 的先驱精读审计（RaBitQ 三部曲）

### 论文 3：`2405.12497` — RaBitQ (SIGMOD 2024)
> **全称**：*RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*（Jianyang Gao, Cheng Long，南洋理工大学，SIGMOD 2024，arXiv:2405.12497v1，2024 年 5 月，共 22 页，已全文精读 p.1–22 含 Appendix A–F）

#### (1) 核心问题与适用前提
- **核心问题**：高维欧氏空间内存内 ANN 检索中，PQ/OPQ/LSQ 等主流乘积/加性量化方法因采用启发式码本训练且直接以量化向量替代原向量估距，存在**有偏估计**与**无理论误差界**两大缺陷，在真实数据集（如 MSong）上会出现 >50% 平均相对误差与 <60% 召回率的灾难性失效（p.1–2）。RaBitQ 旨在以 $D$ bit（1 bit/维）实现无偏、渐近最优理论误差界且 SIMD 高效的距离估计。
- **适用前提**：
  1. **全量原始 FP32 向量常驻主存（RAM）用于精确重排（re-ranking）**（§2 p.2, §4 p.8, App. F.3 Fig. 10 证实无重排召回率较差）；
  2. 追求**概率意义下高召回近似检索（ANN）**，非确定性 100% 精确检索；
  3. 数据维度 $D$ 较高（误差界 $O(1/\sqrt{D})$ 在高维下紧致；文中测 $D \in [128, 960]$）。

#### (2) 数学原理、精确公式/定理与证明深度
- **质心残差球面归一化（§3.1.1, Eq. (1)–(2), p.3–4）**：对每个簇质心 $c$，令单位残差 $o = (o_r - c)/\|o_r - c\|$、$q = (q_r - c)/\|q_r - c\|$，则 $\|o_r - q_r\|^2 = \|o_r - c\|^2 + \|q_r - c\|^2 - 2\|o_r - c\|\|q_r - c\|\langle q, o\rangle$，将 $L_2$（及脚注 8 的内积/余弦）归约为单位球面内积 $\langle q, o\rangle$ 估计。
- **随机旋转双值超立方体码本（§3.1.2–3.1.3, Eq. (3)–(8), p.4）**：令 $\mathcal{C} = \{\pm 1/\sqrt{D}\}^D$，采样 Haar 随机正交矩阵 $P$（高斯矩阵 Gram-Schmidt 正交化），构造 $\mathcal{C}_{\text{rand}} = \{Px : x \in \mathcal{C}\}$。最近码字 $\bar{o} = P\bar{x}$ 只需取 $P^{-1}o$ 的符号即得 $D$-bit 码 $\bar{x}_b \in \{0,1\}^D$，$\bar{x} = (2\bar{x}_b - 1_D)/\sqrt{D}$。
- **核心引理与定理（证明极为严密，完整载于 Appendix A–E, p.17–21）**：
  - **Lemma 3.1（p.5，证明 App. A p.17）**：精确二维子空间投影恒等式 $\langle \bar{o}, q\rangle = \langle \bar{o}, o\rangle\langle o, q\rangle + \langle \bar{o}, e_1\rangle\sqrt{1-\langle o, q\rangle^2}$（$e_1 \perp o, \|e_1\|=1$）。
  - **Lemma B.1–B.3（App. B, p.17–19）**：利用 $\langle \bar{o}, o\rangle = \frac{1}{\sqrt{D}}\|P^{-1}o\|_1$（Eq. (30)）的 1-Lipschitz 球面集中性（Eq. (41)–(43)）与 Gram-Schmidt 延迟决策（Principle of Deferred Decision, Eq. (46)–(51)），严格证明：
    1. 精确期望 $\mathbb{E}[\langle \bar{o}, o\rangle] = \sqrt{\frac{D}{\pi}}\frac{2\Gamma(D/2)}{(D-1)\Gamma((D-1)/2)} \in [0.798, 0.800]$（$D \in [10^2, 10^6]$，Eq. (53)）；
    2. 联合分布精确解耦：$(\langle \bar{o}, o\rangle, \langle \bar{o}, e_1\rangle) \stackrel{d}{=} (\langle \bar{o}, o\rangle, \sqrt{1-\langle \bar{o}, o\rangle^2}\cdot X_1)$，其中 $X_1 \sim p_{D-1}$ 与 $\langle \bar{o}, o\rangle$ 严格独立（Eq. (52)）。
  - **Theorem 3.2（p.5–6，证明 App. C p.19）**：构造无偏估计量 $\mathbb{E}[\langle \bar{o}, q\rangle/\langle \bar{o}, o\rangle] = \langle o, q\rangle$（Eq. (13)），且满足**数据分布无关**的尖锐概率界（Eq. (14)）：
    $$\Pr\!\left(\left|\frac{\langle \bar{o}, q\rangle}{\langle \bar{o}, o\rangle} - \langle o, q\rangle\right| > \sqrt{\frac{1-\langle \bar{o}, o\rangle^2}{\langle \bar{o}, o\rangle^2}}\cdot\frac{\epsilon_0}{\sqrt{D-1}}\right) \le 2e^{-c_0\epsilon_0^2}$$
    达到 Alon–Klartag (FOCS 2017) 对 $D$-bit 码的 $O(1/\sqrt{D})$ 渐近下界最优性。
  - **Theorem 3.3（p.7，证明 App. D p.20）**：对旋转查询 $q' = P^{-1}q$ 做 $B_q$ 位随机均匀标量量化（Eq. (18)），由 Hoeffding 不等式（Lemma D.1）+ 球面坐标最大值并界 $\Delta = O(\sqrt{\log D/D}/2^{B_q})$，证明 **$B_q = \Theta(\log\log D)$（实际取 $B_q=4$）** 即可使查询量化误差远小于估计器自身误差 $O(1/\sqrt{D})$（相比平凡界 $\Theta(\log D)$ 指数级缩减，Table 5）。
  - **Corollary E.1（App. E p.21）**：在归一化残差球面均匀假设下导出乘法相对误差 $O(1/\sqrt{D})$。

#### (3) 数值格式、编码、尺度与比特开销
- **数据编码**：每维 **1 bit**（补零至 64 的倍数），另每向量预存标量 $\|o_r - c\|$、$\langle \bar{o}, o\rangle$、$\sum_i \bar{x}_b[i]$（共几个 FP32/整数因子），加全量 **32 bit/维原始 FP32 向量**用于重排。
- **查询编码**：每维 **$B_q = 4$ bit** 无符号整数（随机舍入，加全局标量 $\Delta, v_l, \sum \bar{q}_u[i]$）。
- **超参免调**：置信参数固定 $\epsilon_0 = 1.9$（p.6, 9, Fig. 5 验证在 SIFT/GIST 均达近 100% 召回）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线构建（Algorithm 1, p.8）**：K-means（`nlist=4096`）$\to$ 采样 $D\times D$ 随机正交矩阵 $P$ $\to$ 对每向量算 $P^{-1}o$（$O(ND^2)$）取符号并预存因子。GIST-1M（$D=960$，32 线程）建库 **117 s**（vs PQ 105 s、OPQ 291 s、LSQ >24 h，Table 4 p.10）。
- **在线查询（Algorithm 2 + §4, p.8）**：查询先乘 $P^{-1}$（$O(D^2)$）并量化为 4-bit $\bar{q}_u$；随后扫描 `nprobe` 个簇，对所有候选算下界，凡下界小于当前第 $K$ 近精确距离者送入原始 FP32 精确重排（无需像 PQ 那样手调固定 `rerank=500/1000/2500`）。

#### (5) 硬件/内核/系统实现
- **实现平台**：C++（`g++ 9.4.0 -Ofast -march=core-avx2`，Ubuntu 20.04），AMD Threadripper PRO 3955WX（3.9 GHz Zen2，AVX2，64 GB RAM），搜索严格单线程，建库 32 线程（p.10）。
- **双算子实现（§3.3.2, p.7）**：
  1. **单向量位运算版（`RaBitQ-single`）**：将 4-bit $\bar{q}_u$ 按位平面拆为 4 条 $D$-bit 串，用 $B_q=4$ 次 `bitwise-AND + popcount` 加权求和 $\sum_{j=0}^{B_q-1} 2^j \langle \bar{x}_b, \bar{q}_u^{(j)}\rangle$（Eq. (22)），比 RAM 查表的 PQ/OPQ-single 快平均 **3×**（p.2, 7）；
  2. **32 向量批处理 SIMD 版（`RaBitQ-batch`）**：每 4 维切一段查 16 项 8-bit 寄存器 LUT，直接复用 AVX2 `FastScan`（`pshufb`），码长仅为 PQ 默认（$2D$ bit）的一半（$D$ bit）。

#### (6) 实验规模、模型、基准与精确量化结果
- **数据集（Table 3, p.9）**：6 个百万级公开集 — MSong (992K×420)、SIFT (1M×128)、DEEP (1M×256)、Word2Vec (1M×300)、GIST (1M×960)、Image (2.34M×150)，$K=100$，IVF `nlist=4096`。
- **精确量化结果（§5.2, Fig. 3–7, App. F Table 6–7）**：
  - **估距精度（Fig. 3, Table 6–7）**：在 GIST 上平均相对误差 **1.675%**、最大相对误差 **13.043%**（vs 换成学习码本 3.049%/34.375%，vs 去掉无偏分母 $\langle\bar{o},o\rangle$ 退化至 2.196%/52.400%）；全 6 数据集最大相对误差 $\le 40\%$，而 PQx4fs/OPQx4fs 在 4 个集上达 100%–>200%。
  - **端到端 ANN（Fig. 4, p.11）**：在全部 6 个数据集上 `IVF-RaBitQ` 的 QPS–Recall 与 QPS–平均距离比曲线**全面压制** `IVF-OPQx4fs`（`rerank=500/1000/2500`）与 `HNSW`（$M=16, \text{efC}=500$）。在 MSong 上 OPQ 即使加 2500 重排仍跌至 <60% 召回（随 `nprobe` 增大甚至倒退），而 RaBitQ 稳定逼近 100%。

#### (7) 对方方案的已知局限与盲区
1. **概率界而非确定性零误杀**：存在 $2e^{-c_0\epsilon_0^2}$ 失效概率，且使用 `-Ofast` 编译，完全不处理 IEEE-754 浮点舍入、溢出/下溢、相消或同分排序契约。
2. **必须常驻全量 FP32 向量**：1-bit 码本身精度不足（App. F.3 Fig. 10 显示无重排召回率低），导致总内存仍被 32-bit 原向量主导，无法省下主存。
3. **无渐进多精度层级与动态降级**：仅有 1-bit + 32-bit 两端，无法按热度以 $O(1)$ 释放冷精度层。
4. **稠密 $O(D^2)$ 正交旋转**：高维（如 $D=3072, 4096$）单查询旋转开销显著，且未针对低峰态数据设自适应关闭门控。

#### (8) 与我方对应方案（BitPlane-ANN）的硬核逐维对照
- **对方领先/碾压我方之处**：
  1. **极致的 1-bit/维带宽压缩与渐近最优概率界**：1 bit/维配合 `FastScan` 吞吐极高，且 $O(1/\sqrt{D})$ 误差界**随维度升高反而收紧**（天然免疫 4096-D 低对比度维度灾难，而我方确定性 $\ell_2$ 最坏界在 Llama-3.1-8B 4096-D 上仅剪枝 44.3%）。
  2. **无需按块存尺度**：全局单位球面仅存每向量几个标量，几乎无额外尺度元数据开销（我方每 128 维存 4 B `alpha` + 16–24 B HotMeta）。
- **我方领先/真实窄增量之处**：
  1. **确定性可执行 IEEE-754 binary64 零误杀认证（Theorem 2）**：100.000% 精确有序 ID 一致 + 0.0 binary64 分数误差（通过 9 组构造性 IEEE-754 反例与 52,500 IVF 槽位审计）；而 RaBitQ 仅提供概率保证且 `-Ofast` 不可认证。
  2. **精确检索性能反超近似基线**：在 M3 Pro 平扫中，我方 `BitPlane-Flat (Exact)`（100% 精确）在 GloVe-1.2M 上 QPS（42.03）甚至超过 FAISS 近似 `RR+RaBitQ-4b`（40.19，R@10 仅 0.8663），且我方 `Plane-0 Approx` 在全部 4 个基准上 QPS 领先 `RR+RaBitQ-4b` 1.27×–2.14×（Table 3 of BitPlane-ANN）。
  3. **$O(D\log D)$ 自适应 $H_{128}D_s$ 门控 + $O(1)$ 微秒冷热 Slab 降级**。
- **本质重叠之处**：质心残差分解、随机正交预条件化（降低坐标离群值/各向异性）、基于低比特内积下界剪枝 + 高精度重排的两阶段框架，以及利用位平面/低比特整数 SIMD 加速内积。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及方向 A 启示
- **判定修正**：见本节末 A.6 汇总（维持 **`P`**，但必须把“可执行 IEEE-754 binary64 确定性认证 + $O(1)$ Slab 降级”从近似 ANN 范式中单独标明为真实窄增量，并指出规模差距）。
- **对方向 A 的启示**：RaBitQ 将查询 4-bit 按位平面拆分做 `AND + popcount`（Eq. (22)）的做法，本质上与我方纯整数位平面乘加在比特级同构；如果下一代原生整数芯片内置高速 1-bit/4-bit 位平面矩阵单元，可同时原生支持 **概率 RaBitQ 模式（海量召回）** 与 **确定性 Radix-16 认证模式（金融/审计/法务精确检索）** 双合同切换。

---

### 论文 4：`2409.09913` — Extended RaBitQ (arXiv 2024 / SIGMOD 2025)
> **全称**：*Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search*（Jianyang Gao, Yutong Gou, Yuexuan Xu, Yongyi Yang, Cheng Long, Raymond Chi-Wing Wong，NTU / 密歇根大学 / HKUST，arXiv:2409.09913v1，2024 年 9 月，共 16 页，已全文精读 p.1–16 含 Appendix A–C）

#### (1) 核心问题与适用前提
- **核心问题**：原始 RaBitQ 仅支持 1 bit/维（32× 压缩），必须常驻原始 FP32 向量做重排才能达高召回，无法节省主存；而简单补零扩展 RaBitQ（`RaBitQ(pad)`）的误差仅以 $O(1/\sqrt{BD})$ 缓慢下降（需 $\Theta(\epsilon^{-2}\log(1/\delta))$ 比特，远逊于 Alon–Klartag 的 $\Theta(D\log(\frac{1}{D\epsilon^2}\log\frac{1}{\delta}))$ 下界）。论文旨在将 RaBitQ 推广至任意中等压缩率 $B$ bit/维（3×–32×），实现**无原始 FP32 向量重排**下的 >95% / >99% 召回，并支持渐进位拆分剪枝（p.1–4）。
- **适用前提**：主存受限的内存内 ANN（**RAM 中不存原始 FP32 向量**，仅存压缩码与因子，§2.1 p.3），允许近似召回（90%/95%/99%），数据与查询同在欧氏空间（可扩展至内积/余弦，§7）。

#### (2) 数学原理、精确公式/定理与证明深度
- **$B$-bit 偏移二进制网格球面码本（§3.2.1, Eq. (7)–(8), p.4）**：
  $$\mathcal{G} := \left\{-\frac{2^B-1}{2} + u \;\Big|\; u \in \{0,1,\dots,2^B-1\}\right\}^D, \qquad \mathcal{G}_r := \left\{P\frac{y}{\|y\|} \;\Big|\; y \in \mathcal{G}\right\}$$
  所有码字仍为随机旋转单位向量，从而直接继承 RaBitQ Lemma 2.1 的无偏估计量 $\langle \bar{o}, q\rangle/\langle \bar{o}, o\rangle$ 与概率界（只需替换新的更接近 1 的 $\langle \bar{o}, o\rangle$）。
- **最优码字搜索引理与 $O(2^B D\log D)$ 精确算法（§3.2.2, Lemma 3.1, p.5，证明 App. A p.15）**：
  - **Lemma 3.1**：令 $\bar{y} = \arg\max_{y\in\mathcal{G}} \langle y/\|y\|, o'\rangle$，则必存在缩放因子 $t > 0$（具体取 $t = \|\bar{y}\|^2 / \langle o', \bar{y}\rangle$，Eq. (18)–(23) 严格证出 $\|y - t o'\|^2 - \|\bar{y} - t o'\|^2 \ge (\|\bar{y}\| - \|y\|)^2 \ge 0$）使 $\bar{y}$ 为 $t o'$ 在网格 $\mathcal{G}$ 上的欧氏最近点。
  - 因为只需枚举导致某一维四舍五入发生跳变的临界值 $t = (x+0.5)/o'[i]$（同卦限共至多 $D \cdot 2^{B-1}$ 个），用最小堆按 $t$ 升序枚举并 $O(1)$ 增量维护 $\langle y_{\text{cur}}, o'\rangle$ 与 $\|y_{\text{cur}}\|$，总复杂度仅 **$O(2^B D\log D)$**（Algorithm 1, p.5）。
- **渐近最优比特复杂度定理（§3.4, Theorem 3.2, p.6，证明 App. B p.15–16）**：
  - **Lemma B.2（p.15）**：精确等式 $\sqrt{1-\langle o, \bar{o}\rangle^2} = \min_{t>0, y\in\mathcal{G}} \|o' - ty\|$（Eq. (25)）。
  - **Lemma B.3（p.15–16）**：引入截断函数 $f(x) = \operatorname{sgn}(x)\min(|x|, L/\sqrt{D})$ 与特定步长 $t_0 = \frac{L}{2^{B-1}\sqrt{D}}$，把误差拆为尾截断误差 $\|o'-f(o')\|$（利用球面坐标尾界 + Markov 不等式控制，Eq. (38)–(47)）与网格舍入误差 $\le L/2^B$（Eq. (48)），证得 $\Pr(\sqrt{1-\langle o,\bar{o}\rangle^2} > \frac{L}{2^B} + \frac{c_1}{\sqrt{\delta}}e^{-\frac{c_0}{2}L^2}) < \delta$（Eq. (32)）。
  - **Theorem 3.2（p.6 & p.16）**：联合事件 $E_A$（Lemma 2.1）与 $E_B$（Lemma B.3），在 $\frac{1}{\epsilon^2}\log\frac{1}{\delta} > D$ 区间内仅需 $B = \Theta\left(\log\left(\frac{1}{D}\frac{1}{\epsilon^2}\log\frac{1}{\delta}\right)\right)$ 比特/维即可保证误差 $\le \epsilon$（概率 $\ge 1-\delta$），**首次以系统实用、等长对齐的算法严格达到 Alon–Klartag (FOCS 2017) 理论下界**。
  - 经验 99.9% 分位数公式（§3.4, §5.2.6 Fig. 7）：$\epsilon < 2^{-B}\cdot 5.75/\sqrt{D}$。
- **关键的位平面拆分与增量精化恒等式（§4.2, Fig. 2, Eq. (13)–(14), p.7）**：
  观察到 $B$-bit 无符号码 $\bar{y}_u$ 每维最高有效位（MSB）拼接而成的 $\bar{y}_0$ **精确等于原始 1-bit RaBitQ 码 $\bar{x}_b$**，因此将其物理拆分为 $\bar{y}_0$（1-bit MSB）与 $\bar{y}_{\text{last}}$（余下 $B-1$ bit）分开存储：
  $$\bar{y}_u = 2^{B-1}\bar{y}_0 + \bar{y}_{\text{last}}, \qquad \langle \bar{y}_u, q'\rangle = 2^{B-1}\langle \bar{y}_0, q'\rangle + \langle \bar{y}_{\text{last}}, q'\rangle$$
  查询时先仅读 $\bar{y}_0$ 用 `FastScan` + RaBitQ 下界剪枝，**仅对未剪掉的候选读取 $\bar{y}_{\text{last}}$ 并复用已算的 $\langle \bar{y}_0, q'\rangle$** 增量精化！

#### (3) 数值格式、编码、尺度与比特开销
- **编码格式**：每维 $B \in \{3,4,5,7,8,9\}$ bit 无符号偏移二进制整数（实际物理存储拆为 1-bit MSB 打包区 + $(B-1)$-bit 残差码区，如 $B=5 \to 1\text{b}+4\text{b}$，$B=9 \to 1\text{b}+8\text{b}$），维度补零至 64 倍数；每向量额外仅存 2 个浮点因子 $\|o_r - c\|$ 与 $1/(\|\bar{y}_u\|\cdot\langle o, \bar{o}\rangle)$（外加 1-bit 剪枝所需因子，p.8）。
- **压缩率**：$B=5$（约 6.4× 压缩）稳达 >95% 召回；$B=7$（约 4.5× 压缩）稳达 >99% 召回；在 1.135 亿条 1024D MSMARCO 上，$B=4$ 仅占 **56.94 GB**（原数据 **433.47 GB**，7.6× 压缩，Table 2 p.11）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线编码**：每向量 $O(D^2 + 2^B D\log D)$。在 OpenAI-3072（~1M×3072，96 线程，Table 3 p.11）：$B=1$ 需 43.8 s，$B=5$ 需 **64.6 s**，$B=7$ 需 **98.3 s**，$B=9$ 需 **233.2 s**；MSMARCO（113.5M×1024）$B=9$ 量化约 2 小时（远小于 IVF 建库 >1 天，p.10）。
- **在线查询**：旋转 $q' = P^{-1}q$ $\to$ 扫描 `nprobe` 簇的 1-bit $\bar{y}_0$（FastScan 批处理剪枝）$\to$ 仅对存活候选增量读 $\bar{y}_{\text{last}}$（4-bit/8-bit SIMD 点积）返回无重排 Top-$K$。

#### (5) 硬件/内核/系统实现
- **实现平台**：C++（`GCC 11.4.0 -Ofast -march=native`，**AVX-512**），双路 Intel Xeon Gold 6418H @ 4.0 GHz（48 核 / 96 线程，Sapphire Rapids），1 TB RAM（p.7–8）。
- **内核优化**：第一阶段复用 1-bit `FastScan`（32 向量批处理），第二阶段复用 4-bit/8-bit 无符号整数与浮点内积 SIMD 内核（及 $B=3,4,7,8$ 紧凑位打包内核）。

#### (6) 实验规模、模型、基准与精确量化结果
- **数据集（Table 1, p.8）**：7 个真实集，覆盖经典与现代大模型嵌入 — MSong (992K×420)、Youtube (999K×1024)、OpenAI-1536 (999K×1536)、OpenAI-3072 (999K×3072)、Word2Vec (1M×300)、GIST (1M×960)、**MSMARCO (113,520,750 × 1024，433.47 GB)**。IVF `nlist=4096`（MSMARCO `262,144`），$K=100$。
- **精确量化结果（§5.2, Fig. 3–7, Table 2–3）**：
  1. **估距空间-精度曲线（Fig. 3, p.9）**：$B>6$ 时平均相对误差比 LVQ 低 **1.3×–3.1×**（比 SQ 更优），$B=1,2$ 时领先几个数量级；PQ/OPQ（$k=8$）在 $B \ge 4$ 时全面落败；`RaBitQ(pad)` 随 $B$ 衰减极慢。
  2. **端到端无重排 ANN（Fig. 4–5, p.10）**：同等比特（4-bit、8-bit）下在全部 7 个数据集上显著击败 `LVQ-4` 与 `LVQ-8`；$B=4/5/7$ 分别在全部百万集上无重排稳过 **90%/95%/99%** 召回（OpenAI 嵌入上甚至 $B=3$ 即超 95%！）；在 1.135 亿 MSMARCO 上 $B=4$（56.94 GB）即超 95% 召回且大幅快于 LVQ。

#### (7) 对方方案的已知局限与盲区
1. **依然是概率剪枝 + 近似结果**：无法提供确定性零误杀，无 raw FP32 兜底时连 100.000% 精确 Top-$K$ 都无法达到，且 `-Ofast` 编译完全不具 IEEE-754 数值稳健性保证。
2. **仅做两级（1b + $(B-1)$b）静态位拆分**：未设计 3 级嵌套（4b→8b→12b）与运行时按分区 $O(1)$ 动态释放/回收冷平面内存池（虽然 §7 提到了“1-bit 留 RAM、其余放 SSD”的展望）。
3. **编码复杂度随 $2^B$ 指数增长**：$B=10$ 在 1M×3072 上已升至 418.1 s（Table 3），若推广至 12-bit 编码成本将是 $B=8$ 的 16 倍；且仍用稠密 $O(D^2)$ 旋转。
4. **未对比现代精确剪枝基线（如 PDX-BOND）或图索引（HNSW）**：ANN 实验仅以 IVF-LVQ 为唯一对手（§5.1 p.8）。

#### (8) 与我方对应方案（BitPlane-ANN）的硬核逐维对照
- **本质重叠（必须高度警觉的直接先驱覆盖！）**：
  1. **偏移二进制中点网格码本完全同构**：Extended RaBitQ Eq. (7) 的 $u - (2^B-1)/2$ 与我方 Definition 1 Eq. (3) 的 $U_j^{(S)} - (16^S-1)/2$ 是同一套无洞偏移二进制中点映射（我方采用每 128 维分块 `alpha_g` + Radix-16 3×4-bit 槽位，对方采用全向量单位球面最优缩放 $t$ + 1b + $(B-1)$b 拆分）。
  2. **“高位位平面物理分离存储 + 先扫高位下界剪枝 + 仅对存活者读低位并复用高位内积”的检索流水线已被 `2409.09913` §4.2 Eq. (13)–(14) 明确抢先发表（2024 年 9 月）！**
- **对方领先/碾压我方之处**：
  1. **理论比特复杂度达信息论下界**：Theorem 3.2 严格证明达到 Alon–Klartag 最优下界，无重排仅需 5–7 bit/维即可过 95%–99% 召回（而我方 3 平面共 12 bit/维 + 元数据，精确模式还需外接 FP32 参考库）。
  2. **亿级实测规模**：在 **1.135 亿 × 1024D（433 GB）MSMARCO** 上实测跑通并完胜 LVQ；我方最大实测集仅为 1.18M×200（GloVe）与 1M×960（GIST），1B 仅为解析估算。
  3. **高维低对比度免疫**：$O(2^{-B}/\sqrt{D})$ 概率界在高维（3072D OpenAI）下 3-bit 即可超 95% 召回，不会像我方确定性界那样在 4096D Llama 词表上剪枝崩塌。
- **我方领先/真实窄增量之处**：
  1. **确定性可执行 IEEE-754 binary64 零误杀合同（Theorem 2）**：针对需要 100.000% 精确有序 Top-$K$ 的场景（如法律/审计/精确过滤回退），给出包含无 FMA `f_ref` 闭环、binary64 `h_i`、构建期验证 `beta_i`、加法 `c_lo` 正交 Cauchy-Schwarz 的完整浮点外扩舍入证明与 9 组反例回归。
  2. **在线 $O(1)$ 微秒动态冷热降级（Slab-Pool Tiering）**：4096 向量分区的三平面 + 独立 `ColdMeta23` 槽式布局，2.0–21.5 $\mu$s 释放冷内存（19–54,076× 快于直接半字节提取）。
  3. **极速建库与 $O(D\log D)$ 自适应旋转**：无需 $O(2^B D\log D)$ 堆搜索和 $O(D^2)$ 矩阵乘，GIST-1M 含 K-means 建库仅 13.42 s，且 `rho_E` 门控在平峰分布（Fashion-MNIST）上自动跳过旋转。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及方向 A 启示
- **判定修正**：强化 **`P`** 判定依据——必须在总表中明确注明 **Extended RaBitQ (`2409.09913` §4.2) 已先于我方提出“旋转 + 位平面分离存储 + 下界剪枝 + 增量内积复用”范式**，我方绝不能将该架构思想宣称为首创；同时在括号中精准保留我方的窄增量（可执行 IEEE-754 binary64 确定性零误杀 + 分区 $O(1)$ 动态 Slab 释放 + 自适应 $H_{128}D_s$ 门控）。
- **对方向 A 的启示**：对比 Extended RaBitQ 的“全向量单缩放 $t$ + 概率 $1/\sqrt{D}$ 界”与我方的“128 维分块 `alpha_g` + 确定性最坏 $\ell_2$ 界”，可以看到一条极其深刻的理论融合路线：**能否在同一套 Radix-16 三平面槽式布局上，通过一个编译/查询期开关同时提供 `Mode-Exact`（我方确定性 binary64 认证）与 `Mode-Prob`（RaBitQ 级高维无偏概率下界，绕过 Llama-4096D 低对比度崩塌）？** 这将直接补齐我方论文最痛的负例短板！

---

### 论文 5：`2610.02652` — RaBitQ-SSD
> **全称**：*RaBitQ-SSD: Split Codes and Pipelined I/O for SSD-Resident Vector Search*（Yuexuan Xu, Jianyang Gao, Michael Norris, Alibek Zhakubayev, Pankaj Singh, Junjie Qi, Matthijs Douze, Cheng Long，NTU / ETH Zurich / Meta，arXiv:2610.02652v1，2026 年 10 月，共 18 页，已全文精读 p.1–18 含 Appendix A–C）

#### (1) 核心问题与适用前提
- **核心问题**：当向量库规模达十亿至百亿级（如 10B × 1024D FP32 = 40 TB，连 1-bit RaBitQ 码也需 1.28 TB > 单机 768 GB DRAM）时，现有磁盘 ANN 面临两大困局：(a) 磁盘图索引（DiskANN/Starling/PipeANN）因邻居发现的因果依赖难以提前规划批量 I/O，且 64-bit 邻接表占盘巨大（10B 需 >20 TB）；(b) 现有磁盘 IVF（SPANN/HELMSMAN）整条读取倒排链，I/O 浪费巨大；(c) 直接把 IVF-RaBitQ 搬到 SSD 则受制于刚性 1 bit/维内存占用与阻塞式单次 I/O 停顿（p.1–3）。
- **适用前提**：单机单盘 NVMe SSD（PCIe 4.0，高随机 4 KB IOPS 能力，如 1.63M IOPS）+ 中大容量 DRAM，面向百万至百亿级向量近似检索（R@10 = 0.90–0.98），允许 SSD 重排用 8-bit ex-code（或 uint8 原向量）而非严格 FP32 精确重排。

#### (2) 数学原理、精确公式/定理与证明深度
- **Split-RaBitQ 维度前缀切分（§3.1–3.2, Eq. (2)–(3), p.3–4）**：仅将 1-bit RaBitQ 码 $\bar{x}_b$ 的前 $D_m \le D$ 个坐标前缀保留在 DRAM，其余 $D_s = D - D_m$ 个后缀位 + $(B-1)$-bit ex-code + 2 个重排因子按簇连续存入 SSD 4 KB 页。令 $\bar{x}_{D_m}$ 为后缀置零后的码字，$\bar{o}_{D_m} = P\bar{x}_{D_m}$（$\|\bar{o}_{D_m}\|^2 = D_m/D$），构造前缀无偏估计量（**Eq. (2)**）：
  $$\hat{\beta}_{D_m} = \frac{D}{D_m} \cdot \frac{\langle \bar{o}_{D_m}, q\rangle}{\langle o, \bar{o}\rangle}$$
  误差分解（**Eq. (3)**）显式暴露前缀 $\ell_1$ 质量份额偏差与正交分量误差两项：
  $$\hat{\beta}_{D_m} - \beta = \beta\!\left(\frac{D}{D_m}\frac{\langle \bar{o}_{D_m}, o\rangle}{\langle o, \bar{o}\rangle} - 1\right) + \sqrt{1-\beta^2}\frac{D}{D_m}\frac{\langle \bar{o}_{D_m}, e_1\rangle}{\langle o, \bar{o}\rangle}$$
- **核心定理与完整证明（Appendix A, p.14–16）**：
  - **Lemma A.1（p.15）**：沿用 Gram-Schmidt 延迟决策，证明三元联合分布 $(\langle o,\bar{o}\rangle, \langle \bar{o}_{D_m}, o\rangle, \langle \bar{o}_{D_m}, e_1\rangle) \stackrel{d}{=} (\langle o,\bar{o}\rangle, \langle \bar{o}_{D_m}, o\rangle, \sqrt{D_m/D - \langle \bar{o}_{D_m}, o\rangle^2}\cdot X_1)$，其中 $X_1 \sim p_{D-1}$ 独立于 $P^{-1}o$。
  - **Lemma A.2（p.15）**：证明前缀函数 $f(x) = \frac{1}{\sqrt{D}}\sum_{i=1}^{D_m}|x[i]|$ 为 $\sqrt{D_m/D}$-Lipschitz，代入球面集中不等式得 $\Pr(|\langle \bar{o}_{D_m}, o\rangle - \frac{D_m}{D}\mathbb{E}\langle o,\bar{o}\rangle| \ge u\sqrt{D_m}/D) \le 2e^{-cu^2}$。
  - **Theorem 3.1（p.4，证明 App. A.3 p.16）**：$\hat{\beta}_{D_m}$ 无偏，且对任意 $0 < \epsilon \le \sqrt{D_m}/3$，联合三个高概率事件 $E_1, E_2, E_3$ 证得：
    $$\Pr\!\left(|\hat{\beta}_{D_m} - \langle o, q\rangle| > \frac{\epsilon}{\sqrt{D_m}}\right) \le 2e^{-c_1\epsilon^2}$$
    即前缀越短，下界宽度按 $O(1/\sqrt{D_m})$ 平滑放宽，实现内存占用与 SSD 读放大的连续帕累托权衡！
  - **$\alpha$-分位数排空阈值保证（§4.4, p.6）**：扫描完所有簇进入 drain 阶段后，仅下发页下界低于当前 Top-$k$ 第 $\alpha k$ 小距离（默认 $\alpha=0.4$）的待读页；在精确重排与有效下界下保证探测簇内召回率 $\ge \alpha$（实测 YFCC-100M 上真 Top-$k$ 中约 84.2%–85.1% 仍满足 $\alpha=0.4$ 阈值）。

#### (3) 数值格式、编码、尺度与比特开销
- **DRAM 驻留部分**：$D_m$ bit（可低于 1 bit/维，如 $D_m = D/2$ 或 $D/4$）+ 3 个 FP32 因子 = **$D_m/8 + 12$ B/向量**（按 32 向量批打包供 FastScan）；另含紧凑的 IRQ 粗量化器（质心以 9-bit 压缩为小型内存 IVF-RaBitQ）。在 DINO-10B（$D=1024, D_m=256$）下，含 8-byte ID 与粗量化器全部驻留内存仅 **545 GB**（对比 $D_m=D$ 需 1.48 TB）。
- **SSD 驻留部分**：每条固定长度记录含 $(D-D_m)$ bit 后缀 + $(B-1)$-bit ex-code（默认 $B=9$ 即 8-bit ex-code，DINO-10B 直接存 1024 B 原始 uint8）+ 2 个重排因子，按簇内到质心距离升序打包进连续 4 KB 页（不跨页），使内存与 SSD 顺序完全一致，直接算页号定位（§4.1 p.4）。DataComp-1B 磁盘索引仅 **587 GB**（vs DiskANN/PipeANN **4,096 GB**，小 **7.0×**，Table 6 p.12）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线构建（§5.7, Table 6 p.12）**：两级 K-means 聚类 + HNSW 辅助质心分配 + RaBitQ 编码。全 CPU 64 线程：**比最快图基线快 5.0×–10.0×**——OpenAI-5M 仅 0.05 h（vs 0.4–0.9 h），YFCC-100M 1.5 h（vs 9.1–18.7 h），**DataComp-1B 仅 9.2 h**（1.8 h 训练 + 5.2 h 分配 + 2.2 h 编码，vs DiskANN 45.6 h、PipeANN 45.9 h）。
- **在线异步 I/O 调度流水线（§4.2–4.4, Fig. 2 & Table 1 p.5–6）**：
  1. **IRQ 粗检索**：将 YFCC-100M（96,422 质心）单查询延迟从平扫 65.6 ms / HNSW 3.9 ms 降至 **2.8 ms**（Fig. 3）；
  2. **五级流水线演进（Table 1, YFCC-100M, R@10=0.90, $T=64$）**：
     - `Naive`（阻塞单点读）：102 页/查询（$k=10$），I/O 等待占 93%–99%；
     - `Coalesced`（同页合并）：81 页，1.30×–1.41× QPS；
     - `Overlapped`（无界异步发射）：$T=1$ 提速 6.67×–15.62×，但 **$T=64$ 饱和 SSD 时崩塌至 0.58×（慢于阻塞版！）**——因为队列积压导致 `dist_k` 更新滞后，触发 483 页/查询（83% 为完全浪费的读），峰值在途 I/O 达 677（Fig. 4b）；
     - `Scheduled`（按页下界排序优先集 + 限制单线程在途预算 $Q=8/16$ + 发射前按最新 `dist_k` 二次筛选）：发射页从 483 骤降至 **40**，浪费读从 400 降至 **1**，**12× 快于 Overlapped**；
     - `Full`（叠加 $\alpha=0.4$ drain 阈值）：$k=100, T=64$ 下排空占比从 73% 降至 **19%**，页读 236→**131**，吞吐达 Naive 的 **12.35×**！

#### (5) 硬件/内核/系统实现
- **真实生产级单机系统（§5.1, p.7）**：AMD Ryzen Threadripper PRO 9975WX（32 核 / 64 线程），768 GB DDR5，单块 Samsung PM9D3a 15.36 TB PCIe 4.0×4 NVMe SSD（实测 $r_{\max} = 1.63\text{M}$ 随机 4 KB 读/秒），Ubuntu 24.04（Linux 6.17），GCC 13.3 `-O3 -march=native`，全盘通过 `libaio + O_DIRECT` 绕过 OS 页缓存。代码开源（`github.com/VectorDB-NTU/RaBitQ-SSD`）。

#### (6) 实验规模、模型、基准与精确量化结果
- **7 大真实数据集（Table 2, p.7）**：OpenAI-5M (1536D)、Wiki-10M (768D)、DPR-100M (768D IP)、LAION-100M (768D)、YFCC-100M (1280D)、**DataComp-1B (512D)**、**DINO-10B (1024D uint8)**。基线：DiskANN、PipeANN、Starling、SPANN、AlayaLaser（全部在同等每向量内存预算 $D_m/8 + 12$ B 下对齐对比）。
- **精确量化结果（§5.2–5.6, Table 3–8, Fig. 5–10）**：
  - **主流 5M–100M 吞吐（Table 8, p.18, $T=64, k=10$）**：
    - $D_m = D$, R@10=0.90：OpenAI-5M **43,418 QPS**（vs PipeANN 26,484）、Wiki-10M **42,279**（vs DiskANN 36,847）、DPR-100M **6,690**（vs PipeANN 3,834，1.74×）、LAION-100M **50,509**（vs PipeANN 40,233）、YFCC-100M **42,057**（vs PipeANN 26,701，1.58×）；页读少 **1.1×–3.8×**（Table 3）。
    - $D_m = D/2$, R@10=0.95：全面领先最快基线 **1.64×–2.52×**，在 DPR-100M 上高达 **16.18×**（3,814 vs 236 QPS）！
    - P99 尾延迟（$T=1, D_m=D$, Table 4）：OpenAI/Wiki/LAION/YFCC 仅 **0.76–0.87 ms**（低于 DiskANN 1.22–1.42 ms、PipeANN 0.96–1.15 ms）。
  - **大 $k$ 放大优势（§5.3, Fig. 6）**：R@k=0.90 时领先倍数随 $k$ 扩大至 **1.31–3.31×（$k=100$）** 与 **1.65–4.01×（$k=1000$）**。
  - **十亿与百亿规模（§5.4, Fig. 8–9）**：DataComp-1B 在 R=0.90 领先最快基线 **1.48× ($k=10$)、2.96× ($k=100$)、3.9× ($k=1000$)**；**DINO-10B** 单机单盘 545 GB DRAM + 10.24 TB SSD 跑出 **3,210 QPS（R@10=0.90，509.4 页/查询）** 与 **2,226 QPS（R@10=0.95，734.8 页/查询）**，数据量放大 100,000×（100K→10B）吞吐仅降 4.21×–4.93×！
  - **对比 SPANN 与 AlayaLaser（§5.6, Fig. 10, Wiki-10M）**：21.3× 快于 SPANN（38 vs 870 页/查询，内存仅 1.1 GB vs 6.6 GB）；同内存下 3.33× 快于 AlayaLaser（28,571 vs 8,592 QPS）。

#### (7) 对方方案的已知局限与盲区
1. **概率下界违约与高并发非确定性（App. A.4 & App. B Table 7）**：$\epsilon=1.9, D=768$ 下，$\beta=0.5$ 时下界违约率从 $D_m=D$ 的 **0.18%** 增至 $D_m=D/2$ 的 **2.17%**；`Full`（$\alpha=0.4$）在 $k=100, T=64$ 下仅 **35.85%** 查询跨 8 次运行返回完全一致的 Top-100 集合（其余 64.15% 在第 $(40,100]$ 排名受 I/O 完成顺序扰动，Table 7 p.17）。完全无法支持审计级确定性精确检索。
2. **超高召回（0.98）与大 $D_m$ 下的计算瓶颈（§5.2 p.8, App. C.2 p.17）**：在 $D_m=D$、Recall=0.98 时，图基线在 5 个集中的 4 个上反超 RaBitQ-SSD，因为增大 `nprobe` 使内存 FastScan 成为 CPU 瓶颈（同理在 YFCC-100M R=0.95 下 `DiskANN(disk-PQ)` 反超 RaBitQ-SSD）。
3. **内存前缀长度 $D_m$ 构建期静态锁死**：不支持按分区热度的运行时 $O(1)$ 动态弹性升降级（若需改变热/冷内存比例，必须重建或搬迁记录）。
4. **仅聚焦静态只读检索**：不支持在线插入/删除/动态更新与混合属性过滤。

#### (8) 与我方对应方案（BitPlane-ANN）的硬核逐维对照
- **对方碾压/全面领先我方之处**：
  1. **系统工程成熟度与实测规模碾压 4 个数量级**：RaBitQ-SSD 真实跑通了 **DataComp-1B** 与 **DINO-10B（100 亿向量，10.24 TB NVMe，3,210 QPS）**，拥有完整的 `libaio + O_DIRECT` 异步页合并、在途 I/O 限流优先调度与 $\alpha$-drain 工程闭环；而我方 BitPlane-ANN 实测仅停留在 **1.2M 内存级**，十亿规模（1.04 TiB）仅为解析纸面推演（§6.6），尚未实现任何真实 `io_uring`/NVMe 异步冷平面读取！
  2. **极低内存弹性下界（$<1$ bit/维）**：Split-RaBitQ 可压缩至 0.25–0.5 bit/维驻留 DRAM（DINO-10B 仅 36–44 B/点）；我方 Plane 0 驻留固定为 $\ge 4$ bit/维（$D'/2 + 4G + 16\text{–}24$ B/点），在百亿规模下驻留内存开销是 Split-RaBitQ 的 ~10×–16×。
  3. **多核高并发吞吐与工业背书**：Meta + NTU + ETH 联合打磨 64 线程 42K–50K QPS，对比 DiskANN/PipeANN/Starling/SPANN/AlayaLaser 几乎全部磁盘 SOTA。
- **我方领先/真实窄增量之处**：
  1. **确定性可执行 IEEE-754 binary64 零误杀与 100% 跨运行确定性**：我方保证 100.000% 精确有序 Top-$K$ 与 0.0 binary64 分数误差（跨 ARM64/EPYC/Xeon 三平台一致），而 RaBitQ-SSD 连自身多次运行的输出集合都只有 35.85% 一致性（$k=100$）。
  2. **在线 $O(1)$ 微秒级分区冷热降级**：针对工作负载倾斜（Zipf 热冷分区），我方可 2.0–21.5 $\mu$s 释放冷分区 Plane 1/2 + ColdMeta23，无需像 Split-RaBitQ 那样在构建期把全局 $D_m$ 锁死。
  3. **精确平扫与高维高召回内存加速**：在需要精确检索或 0.996+ 极高召回的 $D=960$–$2560$ 高对比度语料上，我方 4-bit Plane 0 确定性下界比 1-bit 码紧得多，直接剪掉 96%–99.9% 向量（每查询仅读 ~10.3 个原 FP32）。
- **本质重叠之处**：将向量码字拆分为“常驻高速层（DRAM）粗前缀 + 外存/冷层细残差”，用粗前缀下界在 IVF 倒排链内做细粒度候选剪枝，仅对存活候选读取精细位平面。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议及方向 A 启示
- **判定修正**：`A.6` 维持 **`P`**，但建议在 `CLAIMS_VS_PRIOR_ART.md` 中将原简略条目升级为**精确分层评估**：
  - **证据更新**：从过时的 `GIST-1M 实测` 更新为 `3 平台（M3 Pro / EPYC / Xeon）× 7 数据集（最高 1.2M）实测 + 9 组 IEEE-754 反例 / 52,500 IVF 槽位 0 误差 + 2.0–21.5 μs 分区降级；1B 仅为解析估算，缺真实 NVMe 异步流水线`。
  - **先驱定位补充**：除 RaBitQ 三部曲外，补充同级精确剪枝与位平面先驱（`VA+-file`、`PDX-BOND`、`Tribase`、`ClickHouse QBit`、`CertEx`、`Zarc`）。
  - **窄增量与硬边界显式标注**：(1) “旋转 + 位拆分粗细两段剪枝”核心范式已被 Extended RaBitQ (`2409.09913` §4.2) 覆盖，磁盘分层已被 RaBitQ-SSD (`2610.02652`) 推至 10B 规模；(2) 我方真实窄增量限于 **可执行无 FMA binary64 确定性零误杀认证（Theorem 2）+ $O(1)$ 分区 Slab-Pool 动态冷热降级 + 自适应 $H_{128}D_s$ 门控**；(3) 明确记录负例短板（Llama-3.1-8B 4096D 低对比度仅剪枝 44.3%，1T 慢至 0.41× FP32）。
- **对方向 A 的启示**：
  1. **系统闭环（借壳 RaBitQ-SSD 补齐我方最大短板）**：BitPlane-ANN 若要真正打入 VLDB/SIGMOD 并走向工业落地，**必须引入 RaBitQ-SSD 的“页合并 + 下界排序优先集 + 限流在途 $Q$ + `io_uring` 异步读”机制**，将 Plane 1/2 与 FP32 参考库真实下沉至 NVMe，并在 100M–1B 规模上证明：**在“要求 100% 确定性零误杀”的磁盘检索赛道中，BitPlane-SSD 能以极少的冷平面/原向量页读碾压传统 exact scan 与 DiskANN**！
  2. **原生整数芯片与理论发文**：将我方“128 维块内无 FMA 整数点积（NEON SDOT / AVX2）”与 RaBitQ 的“无偏随机旋转球面理论”结合——研究**在低对比度高维下如何用“多阶段随机投影 + 确定性/高置信双合同证书”统一 Exact 与 ANN**，并在原生 INT4/INT8 整数芯片上实现单周期 4-bit 位平面乘加 + 硬件级外扩舍入界累加器（零 FPU 认证检索引擎）。

---

## 三、全单元横向对比总表（我方 2 篇 + 先驱 5 篇 × 核心维度）

| 系统 / 论文 | 目标赛道与核心前提 | 理论基础与保证强度 | 数值/编码格式与比特开销 | 剪枝/保护与分层粒度 | 硬件/内核实现与实测性能 | 实验最大规模与基准 | 相对我方的核心优势 / 我方真实窄增量 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BP-Net / PET-BP-Net（我方 A.5, SIGCOMM'27 稿）** | 数据中心 RDMA 分布式 AI（KV 迁移/集合通信）；shallow-buffer ToR 拥塞与突发丢包 | BF16 尺度 $\ell_\infty$ 界（Thm 1）、Bernoulli 相关突发上界 & KKT 注水（Thm 2）、精确 $O(N^2)$ Markov-Binomial DP（Thm 3） | 平衡 Radix-16 INT4 位平面 + BF16 尺度；无编码 **8.13 b/elem**，PET 编码 **12.26–12.69 b/elem**；RFC-894 22 blks/pkt | **标量内位平面 × 双队列隔离**（$Q_0$ 限速/ECN + 50% Cauchy MDS；$Q_1$ 拾荒队列 + 15% 尾护栏） | **H20 GPU-native Triton** Schechter $O(d^2)$ $\mathrm{GF}(256)$（238 GB/s pack，89.7 GB/s dec，**182 $\mu$s/8-flow**，166.6× vs 1T C）；网络为离散事件仿真 | Qwen3-4B 36 层连续 75.5 MB KV 迁移（10 seeds）；4×H20 NCCL（256M）+ 50 步训练探索；对比 RoCEv2/IRN(4-8b+OppQ1)/DCTCP/URS | **弱点**：低丢包/低 RTT 输给 IRN-6b/8b 与 IRN-4b+OppQ1；无真实交换机测试床。<br>**窄增量**：平衡 Radix-16 除零点偏置 + 批量 GPU Schechter Triton 核 + 200 $\mu$s SymFB 胜出 |
| **PRC (`1204.3391`, 2012)** | 广播/多播分层多媒体（BEC 独立随机删失，无反馈） | 理想无率码阶跃恢复（Eq. 2）+ 超几何尾概率对比（Lemmas 1–3，Eq. 7 略漏 $\sqrt{\eta_i}$） | 抽象字节流（$T=188$ B MPEG-TS），3GPP Raptor 码；总码率 0.65（$r_1=0.5, r_2=0.8$），开销 2%–4% | **跨层重塑横向拼包**（每包混装全部层子符号，无队列优先级隔离；L1 缓存时延 2×） | 纯软件数值仿真（无硬件/内核/协议栈） | 2 层抽象流，$N \in \{500, 1000\}$；比 SP-FEC/LA-FEC 降 5%–7% SRR 开销 | **对方强项**：单队列随机丢包下消除分立编码采样方差 + 无率自适应。<br>**我方增量**：双队列拥塞隔离 + 突发 Markov DP + GPU 核 + 张量数值语义 |
| **Video TokenCom (`2603.02470`, 2026)** | 6G 超低码率无线语义视频（窄带 330–1060 kHz，SNR $-2$–$8$ dB） | 无正式定理；CLIP+光流掩码映射 + 经验指数失真代理 $d=\alpha e^{-\beta B}$ + 小规模 MILP（30 变量） | Cosmos 离散码本索引（意图 16 b，非意图 10–16 b 截断差分）；0.013 BPP，掩码边信息 1.7% | **空间语义 Token 分类 UEP**（意图 Token 强 MCS；非意图 Token 弱 MCS + 降精差分） | PyTorch 推理（A6000，247.8M 参数，5,424 GFLOPs/帧，**65–122 ms/帧**）+ 3GPP BLER 查表仿真 | UVG / MCL-JCV / Pexels 400 帧；0.013 BPP 胜 0.02 BPP VC-DM & H.265（FVD 降近 1500 @ 6 dB） | **对方强项**：文本意图感知语义压缩 + SNR 自适应信源-信道联合决策。<br>**我方增量**：零模型通用微秒级 GPU 编解码（快 ~670×）+ 标量位平面严谨数学界 |
| **BitPlane-ANN（我方 A.6, VLDB/SIGMOD'27 稿）** | 内存/分层高维向量检索；**确定性零误杀精确有序 Top-$K$** + $O(1)$ 冷热弹性 | 4 条严格定理：偏移中点无洞伸缩（Thm 1）、**无 FMA binary64 IEEE-754 外扩舍入认证**（Thm 2）、$H_{128}D_s$ 峰态二阶矩与存活律（Thm 3）、I/O 上限 $128/17$ 与 $O(1)$ 降级（Thm 4） | 分块 128 维 Radix-16 三平面 UINT4（4b→8b→12b）+ `alpha` + 16–24 B HotMeta + 可释放 24 B ColdMeta23；精确模式外接 FP32 | **分区槽式三平面（4b/8b/12b）** + Stage 1 INT8 SIMD 剪枝 + Stage 2/3 增量精化 + **2.0–21.5 $\mu$s $O(1)$ 释放** | 独立 C++17 SIMD（**ARM64 NEON SDOT + x86-64 AVX2**，严格 `-ffp-contract=off`），M3 Pro / EPYC 9K84 / Xeon 8476C 三平台实测 | 6 真实集 + 1 合成集，最大 **1.18M×200 (GloVe) / 1M×960 (GIST)** + 4096D Llama；精确平扫 1.46–3.45× (1T) / 2.84–5.36× (8/16T) vs FP32；1B 仅纸面推演 | **弱点**：规模仅百万级；无真实 SSD 异步流水线；4096D 低对比度仅剪枝 44.3%（0.41× FP32）。<br>**窄增量**：可执行 binary64 零误杀认证 + $O(1)$ 分区降级 + 自适应 $H_{128}D_s$ |
| **RaBitQ (`2405.12497`, SIGMOD'24)** | 内存内 ANN（全量 FP32 常驻 RAM 重排）；替代无理论界的 PQ/OPQ | 球面几何投影（Lemma 3.1）、Lipschitz 集中 + 延迟决策（Lemmas B.1–B.3）、无偏估计与 $O(1/\sqrt{D})$ **渐近最优概率界**（Thm 3.2）、查询 $B_q=\Theta(\log\log D)$（Thm 3.3） | **1 bit/维**数据码 + 每向量标量因子 + 32-bit 原向量重排；查询 4-bit 随机标量量化；$\epsilon_0=1.9$ 免调参 | 单级 1-bit 粗码下界剪枝 $\to$ 原 FP32 精确重排（无多平面分层） | C++ AVX2（`-Ofast`，Threadripper 3955WX）；单向量 4×(`AND+popcount`)（3× 快于 PQ-single）+ 批 32 `FastScan` | 6 百万级集（最大 Image 2.34M×150、GIST 1M×960）；GIST avg err 1.675% / max 13.04%；全 6 集胜 IVF-OPQx4fs & HNSW | **对方强项**：1-bit 极低扫描带宽 + 维度越高越紧的 $O(1/\sqrt{D})$ 概率界。<br>**我方增量**：确定性 binary64 零误杀认证 + 多平面渐进 + $O(1)$ 降级 + 无需 $O(D^2)$ 旋转 |
| **Extended RaBitQ (`2409.09913`, SIGMOD'25)** | 内存受限 ANN（**无原始 FP32 向量重排**），中等压缩率 3×–32× 稳达 >95%/99% 召回 | 网格最优缩放引理（Lemma 3.1，$O(2^B D\log D)$ 堆搜索）+ 匹配 Alon–Klartag 下界的 $B=\Theta(\log(\frac{1}{D\epsilon^2}\log\frac{1}{\delta}))$ **渐近最优定理**（Thm 3.2） | $B \in [1,10]$ bit 偏移二进制球面归一化网格码 + 每向量少量浮点因子；$B=5$（6.4×）>95%、$B=7$（4.5×）>99% 召回 | **两级位平面拆分**（1-bit MSB `y_0` 独立存储 + FastScan 剪枝 $\to$ 增量读 $(B-1)$-bit `y_last` 复用内积，Eq. 13–14） | C++ AVX-512（`-Ofast`，双路 Xeon 6418H 96T，1 TB RAM）；FastScan + 4b/8b SIMD 点积 | 7 真实集含 OpenAI-3072 与 **MSMARCO 113.5M×1024（433 GB→56.9 GB @ 4b）**；误差低 LVQ 1.3–3.1×，全集胜 LVQ | **本质重叠**：位拆分先剪枝再增量复用内积已被其抢先发表！<br>**对方强项**：亿级实测 + 无重排高召回 + 信息论最优。<br>**我方增量**：确定性 IEEE-754 认证 + 3 平面 $O(1)$ 动态降级 |
| **RaBitQ-SSD (`2610.02652`, 2026)** | 单机单盘十亿至百亿级 SSD-resident ANN（DRAM 不足以存全量 1-bit 码） | Split-RaBitQ 维度前缀联合分布与集中（Lemmas A.1–A.2）+ 无偏 $O(1/\sqrt{D_m})$ 概率界（Thm 3.1）+ $\alpha$-分位数排空保证 | DRAM 存可配 **$D_m \le D$ bit 前缀**（$D_m/8+12$ B/点）+ IRQ 9-bit 质心；SSD 存后缀 + 8-bit ex-code（簇内连续 4 KB 页） | 维度前缀内存剪枝 + 页合并 + 下界优先集限流异步读（$Q=8/16$）+ $\alpha=0.4$ drain | 生产级 C++ (`libaio + O_DIRECT`，Threadripper 9975WX 64T，15.36 TB PCIe4 NVMe 1.63M IOPS)，开源 | 7 真实集 **5M 至 DataComp-1B 及 DINO-10B（100 亿）**；10B 单机 **3,210 QPS @ R=0.90**；快于 DiskANN/PipeANN/Starling 1.74×–16.2×，建库快 5–10× | **对方碾压**：10B 实测 + 真实 NVMe 异步调度 + <1 bit/维内存弹性。<br>**我方增量**：100% 确定性零误杀（对方 `Full` 在 $k=100$ 下 64.15% 查询非确定）+ 在线 $O(1)$ 分区动态降级 |

---

## 四、`CLAIMS_VS_PRIOR_ART.md` 判定修正清单（汇总）

1. **`A.5`（BP-Net / PET-BP-Net）**：**维持 `P / U`（不升级，不降级），修正先驱锚点与边界说明**：
   - 将过泛的先驱锚点从 `1204.3391` / `2603.02470`（分别属广播无率码与无线语义视频，与我方底层机制距离较远）细化补充为 **PET (1996)、ULP (2000)、HotNets 2024 Gradient Bit-Trimming、MLT (NSDI 2024)、PriorityFEC (`2610.21390`)、Lynx (`2607.01831`)、CacheGen (SIGCOMM 2024)**；
   - 显式补充我方最新 SIGCOMM 稿件暴露的**硬适用域边界**：在常规低丢包/低 RTT（$p \le 5\%$–$10\%, \text{RTT} \le 50\,\mu\text{s}$）下，可靠压缩 IRN（4b/6b/8b）及混合 `IRN-4b+OppQ1` 严格占优；开环 PET-BP-Net 仅在突发丢包 $p \ge 10\%$–$20\%$ 或高 RTT（$\ge 100$–$200\,\mu\text{s}$）对称反馈丢包场景胜出；且网络侧仍缺物理交换机 + NIC 真机闭环（保留 `U`）；
   - 记录已验证的窄工程/数值增量：平衡 Radix-16 消除偏移二进制零点漂移（PPL 3.23 vs 102–170）+ H20 批量 GPU-native Triton Schechter $O(d^2)$ $\mathrm{GF}(256)$ MDS 译码核（182 $\mu$s/8-flow，89.7 GB/s）。

2. **`A.6`（BitPlane-ANN）**：**维持 `P`（核心位拆分剪枝范式已被 Extended RaBitQ `2409.09913` §4.2 覆盖），补充三项真实窄增量与两项硬短板**：
   - 明确写清重叠边界：Extended RaBitQ（`2409.09913` §4.2 Eq. (13)–(14)）已先于我方提出“旋转 + 位平面分离存储 + MSB 下界剪枝 + 增量复用内积”，RaBitQ-SSD（`2610.02652`）已实现百亿级 SSD 分层异步检索；
   - 补充三项 RaBitQ 三部曲均未覆盖的真实窄增量：(a) 面向无 FMA binary64 可执行预言机的 IEEE-754 确定性零误杀认证（Theorem 2，9 组构造性反例 + 52,500 IVF 槽位 0 误差）；(b) 分区级 $O(1)$ 微秒零拷贝 Slab-Pool 冷热降级（2.0–21.5 $\mu$s）；(c) $O(D\log D)$ 能量加权自适应 $H_{128}D_s$ 门控；
   - 显式标注两项硬短板：(a) 实测最大规模仅 1.2M（vs Extended RaBitQ 113.5M、RaBitQ-SSD 10B），1B 仅解析估算且缺真实 `io_uring`/NVMe 异步流水线；(b) 确定性最坏界在低对比度高维（Llama-3.1-8B 4096D）下退化至 44.3% 剪枝率（1T 0.41× FP32）。
