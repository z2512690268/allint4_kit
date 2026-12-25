# Family 4b 深度精读与硬核对照审计报告
**主题**：Claim B.2 依赖精度类型系统（`BitPlane-Type`）vs. 神经网络定点验证综合、累加器无溢出界与张量量化编译器近邻线（5 篇全文逐页审计）

---

## 0. 文献覆盖与核验元数据（100% 原文逐页核验）

所有定理编号、公式、表格数值、页码及代码行号均直接来自本轮 `read_file` 原文读取，零二手转述、零补全编造。

| 序号 | 文件名 | 论文标题与出处 | 实际总页数 | 已读页范围 | 覆盖完整性 |
|---|---|---|---|---|---|
| 1 | `aster_2023.pdf` | Lohar, Jeangoudoux, Volkova, Darulova, *Sound Mixed Fixed-Point Quantization of Neural Networks*, ACM TECS 22(5s), Art. 136 (EMSOFT 2023) | **26 页** | p.1–26 | 全文+参考文献 100% |
| 2 | `2212.02781.pdf` | Zhang, Song, Sun, *QEBVerif: Quantization Error Bound Verification of Neural Networks*, CAV 2023 (arXiv:2212.02781v2) | **34 页** | p.1–34 | 正文+全部附录 A–G 100% |
| 3 | `2308.13504.pdf` | Colbert, Pappalardo, Petri-Koenig (AMD), *A2Q: Accumulator-Aware Quantization with Guaranteed Overflow Avoidance*, ICCV 2023 (arXiv:2308.13504v1) | **13 页** | p.1–13 | 正文+全部附录 A–C 100% |
| 4 | `2401.10432.pdf` | Colbert, Pappalardo, Petri-Koenig, Umuroglu (AMD), *A2Q+: Improving Accumulator-Aware Weight Quantization* (arXiv:2401.10432v1) | **17 页** | p.1–17 | 正文+全部附录 A–B 100% |
| 5 | `2611.17526.pdf` | Alex Reinking (Adobe Research), *User-Schedulable Approximations for Quantized Tensor Programs* (arXiv:2611.17526v1, Nov 2026) | **52 页** | p.1–52 | 正文+全部附录 A–M 100% |
| 我方稿 | `main.tex` | *BitPlane-Type: Static Error-Bound Synthesis and Machine-Checkable Zero-Overflow Certification for Multi-Slice Pure-Integer Tensor Programs* (PLDI 2027 匿名稿) | 763 行 (109,833 B) | L1–763 | 全文 100% |
| 我方码 | `precision_type_checker.py` | `allint4/systems/precision_type_checker.py` | 3,506 行 | L1–3506 | 全文 100% |

> **编号核正注记**：任务提示中提及的“我方 Thm 5.1/Prop 5.2/Thm 5.3”对应现行 `main.tex` 第 4 节（`sec:metatheory`）中的 **Theorem 4.1**（`thm:acc_width`，单块有符号补码累加器紧界）、**Proposition 4.2**（`prop:nibble_order`，任意半字节序与对角线局域宽度）、**Theorem 4.3**（`thm:q32`，多片组排列 Q32 `int64` 精确性）、**Theorem 4.4**（`thm:soundness`，无 `log2` 有向舍入单调性与端到端类型可靠性）和 **Theorem 4.5**（`thm:tau_star`，$\tau^*$ 自适应有理区间包络）。下文一律以现行 `main.tex` 真实编号为准。

### 我方代码自审顺带捕获的实锤隐患（Dogfooding Audit）
在逐行核对 `precision_type_checker.py` 时发现两处与 `main.tex` 声称不完全闭合的实现缺陷，必须在后续迭代中修复：
1. **实锤 Bug（高危）**：`prune_and_assign_outward`（L1144–1154）与 `prune_and_assign_marginal_optimal`（L1261–1270）中对 `scale_disc` 的分支只列举了 `TIGHT_REAL`、`FP32_UP`、`E8M0_POW2`，其余落入 `else: c_exact = Fraction(0)`。若调用方传入 `ScaleDiscipline.E5M3_DYADIC`，会**被静默当作误差为 0 的 `EXACT_DYADIC`**，导致声称 `sound=True` 的错误剪枝/片深分配！必须显式加入 `E5M3_DYADIC` 常数分支并仅对 `EXACT_DYADIC` 置 0，其余抛 `ValueError`。
2. **轻微文档/验证精度瑕疵**：`precision_type_checker.py` 顶部 docstring（L18–20）仍写“four scale disciplines”，漏写了后来加入的 `E5M3_DYADIC`；此外 `verify_q16_pwl_lut_contract`（L3282–3294）与 `verify_integer_softmax_q28_to_q16`（L3390–3401）用普通 Python `float`（非有向 `f64_add_up`/`Fraction`）计算解析上界（尽管相对 $2^{-16}=1.526\times 10^{-5}$ 有充裕裕度 $1.203\times 10^{-5}$ / $9.30\times 10^{-6}$）。

---

## 1. 论文一：Aster（Lohar et al., ACM TECS / EMSOFT 2023, `aster_2023.pdf`, 26 页）

### (1) 问题定义与目标硬件/框架
- **问题定义**（§3, p.5）：给定一个已训练的实值全连接前馈神经网络（权重矩阵 $W_i$、偏置向量 $b_i$、ReLU/Linear 激活）、输入变量的实值区间规范 $R_{x_0}$、输入初始精度及用户指定的输出绝对舍入误差界 $\epsilon_{\mathrm{target}}$，自动综合一套**混合定点精度分配**，在保证对所有输入 $x \in R_{x_0}$ 均无溢出且最终输出误差 $\epsilon_n \le \epsilon_{\mathrm{target}}$ 的前提下，最小化总位宽代价函数 $\gamma$。
- **目标场景与硬件**：安全关键闭环嵌入式控制系统中的**回归型**神经网络控制器（非分类器），目标硬件为 **FPGA**（生成 C 语言 `ap_fixed` 代码并交给商业综合器 **Xilinx Vivado HLS v2020.1** 编译，p.14, p.16, p.19）。

### (2) 核心数学定理与精确公式（与我方对照）
- **核心定理**（§3.4 Soundness Theorem, p.13）：若三步法（区间分析 $\to$ MILP $\to$ SOPC）成功终止，则返回的混合定点分配对所有输入 $i \in R$ 保证无溢出且 $\epsilon_n \le \epsilon_{\mathrm{target}}$（仅给出 3 段 Proof Sketch，无形式化操作语义或机械化证明）。
- **核心公式**（§3.2–3.3, Fig. 2–3, p.9–13）：
  - **代价函数**（Fig. 2, p.9–10）：每层 3 项，总代价 $\gamma = \sum_{i=1}^n (\gamma_i^{\mathrm{dot}} + \gamma_i^{\mathrm{bias}} + \gamma_i^{\alpha})$，其中
    $$\gamma_i^{\mathrm{dot}} = k_{i-1} k_i Q_{W_i} \pi_i^{\mathrm{dot}}, \quad \gamma_i^{\mathrm{bias}} = \max(\pi_i^{\mathrm{dot}}, \pi_i^{\mathrm{bias}}), \quad \gamma_i^{\alpha} = \pi_i^{\mathrm{bias}}$$
    注意 $Q_{W_i}$ 并非优化变量，而是用户预先猜测的常数（实验中固定为 32，p.16），以保线性。
  - **误差传播约束 C1**（§3.2.3, p.10–11）：
    $$\epsilon_1^{\mathrm{prop}} = 2^{-\pi_0}\;(\text{或 }0),\quad \epsilon_i^{\mathrm{prop}} = \epsilon_{i-1} \cdot \max_{j \in [k_i]} \sum_{l=1}^{k_{i-1}} |W_{i,jl}| \quad (i > 1)$$
    $$\epsilon_i^{\mathrm{new}} = 2^{-\pi_i^{\mathrm{dot}}} + 2^{-\pi_i^{\mathrm{bias}}},\quad \epsilon_i = \epsilon_i^{\mathrm{prop}} + \epsilon_i^{\mathrm{new}},\quad \epsilon_n \le \epsilon_{\mathrm{target}}$$
    这里采用**截断舍入（truncation）**，误差上界 $2^{-\pi}$（p.4）。
  - **精确线性化**（Fig. 3, §3.2.5, p.12）：对用户给定整数范围 $\pi \in [\mathrm{lo}, \mathrm{hi}]$（共 $m$ 个取值），构造离散表 $T = [2^{-\mathrm{hi}}, \dots, 2^{-\mathrm{lo}}]$，为每层引入二进制指示变量 $b_j^{\mathrm{dot}}, b_j^{\mathrm{bias}} \in \{0,1\}$，令 $\sum_j b_j = 1$ 且 $\mathrm{opt}_i = \sum_j 2^{-j} b_j$，将 $2^{-\pi}$ 无损线性化。
  - **无溢出范围约束 C2**（§3.2.4, p.11）：先由区间算术算实值范围 $R_i^{\mathrm{op}}$ 得整数位 $I_i^{\mathrm{op}} = \mathrm{intBits}(R_i^{\mathrm{op}})$ 及最大可表示范围 $A_i^{\mathrm{op}}$，在 MILP 中强制 $A_i^{\mathrm{dot}} \ge R_i^{\mathrm{dot}} + \epsilon_i^{\mathrm{prop}} + \epsilon_i^{\mathrm{dot}}$ 与 $A_i^{\mathrm{bias}} \ge R_i^{\mathrm{bias}} + \epsilon_i$。
  - **点积内部精度 SOPC（Step 3）**（§3.3, p.12–13，引自 de Dinechin et al. ASAP 2014 & Boldo et al. ARITH 2020）：对长度 $p$ 的常系数点积 $y = \sum_{i=1}^p c_i x_i$，输出格式 $(I_y, \pi_y)$，中间求和扩展小数位
    $$\pi_{\mathrm{ext}} = \pi_y + \lfloor \log_2 p \rfloor + 1, \qquad \pi_{w_i} \ge \pi_{\mathrm{ext}} + I_{x_i}$$
    （注：Aster p.13 原文写 $\pi_{w_i} + I_{x_i} \le \pi_{\mathrm{ext}}$ 推出 $\pi_{w_i} \ge \pi_{\mathrm{ext}} + I_{x_i}$ 有一处不等号笔误，实质含义是权重舍入误差 $2^{-\pi_{w_i}}$ 乘以输入幅度 $2^{I_{x_i}}$ 不超过 $2^{-\pi_{\mathrm{ext}}}$。）
- **与我方公式对照**：
  - Aster 的误差传播 $\epsilon_i^{\mathrm{prop}} = \epsilon_{i-1} \|W_i\|_\infty$（行 $\ell_1$ 算子范数）对应我方 `T-MatMul-OpNorm`（Fig. 2）中的 $L_{1,W}^{\mathrm{eff}} \Delta_X$；区别在于 Aster 的权重是**已知实常量**，通过 Step 3 SOPC 吸收权重误差进单个忠实舍入项 $2^{-\pi_i^{\mathrm{dot}}}$，因此没有我方的双线性交叉项 $L_{1,X}^{\mathrm{eff}} \Delta_W + K \Delta_X \Delta_W$（因为 Aster 不支持两个动态张量相乘，如 Attention 的 $QK^T$ 和 $PV$）。
  - **关键累加器哲学分歧**：Aster 的 SOPC 明确允许点积**中间部分和溢出回绕**（p.13：“which might lead to overflows in partial sums... because of the properties of 2's complement, these overflows do not influence the result accuracy as long as the output is representable with $I_y$”）。这仅对纯同位宽无移位模 $2^W$ 加法成立，一旦引入多片移位累加、饱和裁剪或组间 Q32 缩放即失效；而我方 Thm 4.1 / Prop 4.2 / Thm 4.3 强制要求**每一中间部分和在任意排列下均零溢出**。

### (3) 数值格式与非线性算子处理
- **数值格式**：标准二补码定点数 $\langle Q, \pi \rangle$（总位宽 $Q$ 含符号位，整数位 $I = Q - \pi - 1$，小数位 $\pi$，无共享块缩放因子），舍入模式为截断（truncation，误差 $2^{-\pi}$）。层内统一位宽、层间混合位宽（p.6）。
- **非线性算子**：**仅支持 `ReLU` 和 `Linear`**（两者在区间传播与误差传播中均无新增误差且 1-Lipschitz，p.5, p.10–11）。明确不支持 Sigmoid/Tanh/SiLU/GELU/Softmax（仅在 p.6, p.14, p.22 提及“未来可先分段线性化再编码”）。

### (4) 验证/综合/代码生成算法与复杂度
- **三步法**：(1) 前向区间分析（实际实现为了可扩展性，将每层所有输入/权重/偏置**折叠为单一全局区间**，仅算一次标量点积+加法，p.14）；(2) 用 **SCIP 7.0.3 + SoPlex 扩展精度求解器**（零/可行容差设至 `1e-15`，因 Gurobi/CPLEX 容差 `1e-6` 太粗无法分辨 32-bit 定点误差 `1e-9`，p.14, p.16）解 MILP；(3) SOPC 回填权重和中间累加器格式，输出带循环或全展开的 C `ap_fixed` 代码。
- **复杂度**：MILP 变量数与网络层数 $n$ 和搜索范围宽度 $m = \mathrm{hi}-\mathrm{lo}+1$ 呈**线性关系**（每层 2 个决策变量 + $2m$ 个二进制指示变量），因此纯 MILP 求解极快（所有可行算例均 **$\le 0.15$ 秒**，p.21–22）；真正耗时瓶颈在于前端解析、区间分析与 C 代码生成（最大模型 AC8 端到端耗时达 13,771–13,795 秒 ≈ 3.8 小时，Table 7 p.22）。

### (5) 是否产出可运行硬件代码/真实推理加速 vs 仅建模分析
- **产出真实可综合硬件代码**：生成 C++ `ap_fixed` 代码（支持全展开与保留 `for` 循环两种模式，最大基准 AC7/Airplane/ControllerTora/AC8 用循环版仅 54–58 LOC，全展开达 36K–134K LOC，p.20），并实际跑通 **Xilinx Vivado HLS v2020.1** 综合得到精确硬件周期延迟（machine cycles，Table 5 p.19；未在真实物理 FPGA 板卡上测墙钟时间，因 HLS 报告的周期数是确定性的，p.19）。

### (6) 实验规模与精确数字
- **基准规模**（Table 2, p.15）：18 个嵌入式控制器 MLP（15 个 ARCH 2019/2020 + 3 个 VNN-LIB），参数量 **60（InvPendulum）到 44,545（AC8: $12\times 256\times 128\times 64\times 1$）**，深度 1–10 隐藏层，目标绝对误差 $\epsilon \in \{10^{-3}, 10^{-5}\}$。
- **可行性**（Table 4, p.17）：18 个基准中 **3 个全部不可行（VCAS, ACC7, ACC10）**，因中间范围膨胀到 $10^9$ 级别导致定点无解；在 $\epsilon=10^{-3}$ 下 15/18 可行（Daisy 仅 9/15 可行、4 个 5h 超时、2 个不可行）；在 $\epsilon=10^{-5}$ 下 14/18 可行（Airplane 不可行；Daisy 仅 6/15 可行）。
- **FPGA HLS 周期延迟**（Table 5, p.19）：
  - Unicycle（3,500 参数，$\epsilon=10^{-3}$）：Aster **27 cycles** vs. Daisy（uniform/mixed 均）**178 cycles**（延迟下降 **84.8%**，p.5, p.20）；优化耗时 **49.92s** vs. Daisy mixed **9,980.65s**（2.77 小时，加速 ~200×，Table 7 p.22）。
  - 两工具均成功编译的 9 个基准中（$\epsilon=10^{-3}$）：Aster 5 个更低（MountainCar 25 vs 27, DoublePendV2 27 vs 36, ACC3 44 vs 49, AC6 48 vs 62, Unicycle 27 vs 178）、2 个持平（InvPendulum 12, DoublePendV1 28）、2 个略高（Acrobot 25 vs 24, SinglePend 25 vs 22/23）。
  - 大模型循环版（$\epsilon=10^{-3}$）：AC7 8,310 cycles、Airplane 9,001 cycles、ControllerTora 13,158 cycles；AC8 即使循环版也在 Vivado HLS 5h 内编译失败（`×`）。
- **优化耗时**（Table 7, p.22）：1.62s（InvPendulum）到 2,875.95s（ControllerTora）到 13,794.66s（AC8）；摘要称相对 Daisy 平均优化时间缩短 ~67%。
- **代价函数对比**（Table 6, p.21）：按 Aster 自身层统一代价，Aster 多数优于 Daisy（最高省 48.15%）；但按 Daisy 的全展开逐变量代价，Daisy 反超 Aster（如 ACC3 -65.50%，AC6 -66.95%），说明层统一 + SOPC 保守赋值牺牲了逐元素精细度。

### (7) 他们与我方各自的硬短板
- **Aster 的硬短板**：
  1. **架构与算子极窄**：仅支持 ReLU/Linear 全连接 MLP，不支持双动态张量乘法（$QK^T, PV$）、残差 DAG 分叉汇合、Softmax/SiLU/GELU、MoE、或块浮点/多片格式。
  2. **无动态块缩放导致动态范围灾难**：纯全局定点无块尺度，在 3/18 基准（VCAS/ACC7/ACC10）上因范围达 $10^9$ 直接崩溃 `inf`，根本无法扩展到 LLM/Transformer。
  3. **粗粒度区间折叠 + SOPC 过度保守 + 权重猜测解耦**：Step 1 把整层折叠成单一区间、Step 2 用猜测的 $Q_{W_i}=32$ 替代真实权重位宽、Step 3 再事后拉高权重小数位 $\pi_{w_i}=\pi_{\mathrm{ext}}+I_{x_i}$，作者自己承认点积位宽“sometimes overly and unnecessarily conservative”（p.20）。
  4. **信任基未闭合**：依赖 SCIP `1e-15` 数值容差（作者坦言超 `1e-15` 即放弃，p.14–15），无独立精确有理数回放与防篡改证书。
- **我方 `BitPlane-Type` 相对 Aster 的硬短板**：
  1. **无真实硬件代码生成与 HLS/实机延迟验证**：我方仅报告模型估算的 INT4 slice-MAC 与权重比特数，而 Aster 直接吐出可综合的 `ap_fixed` C 代码并在 Vivado HLS 上跑出精确机器周期。
  2. **未在真实已训练权重基准（如 ARCH/VNN-LIB 或真实 LLM 权重）上做端到端实测对比**：我方 `main.tex` §7 坦言 “head-to-head comparison against Aster remains future work”，5 个架构 DAG 均为人工设定的抽象包络模型。
  3. **大自由变量图无全局最优求解器**：当 $|V_{\mathrm{free}}| > 8$（如 15 变量的 Q32 Transformer）时，我方退化为贪心启发式并在 8 个 Q32 紧预算算例上返回 `HEURISTIC_UNKNOWN`（Table 4 p.10），而 Aster 用 MILP 线性化在 0.15s 内全局求解。

### (8) 逐维硬核对照
- **Aster 直接领先之处**：(a) 真实已训练控制器权重端到端验证（18 个实测模型）；(b) 自动生成可综合 C/`ap_fixed` FPGA 代码并给出 Vivado HLS 周期实测；(c) 精确指示变量线性化 MILP 在 0.15s 内求全局最优（无贪心卡死）。
- **我方真实差异化增量**：(a) **表达力跨代**：支持多片 radix-16 块缩放（`E5M3`/`E8M0`/`FP32_UP`/`TIGHT_REAL`/`EXACT_DYADIC`）、双动态张量 `MatMul`、显式 `STORED/ACCUM` 状态机、全局无域限制纯整数 `SiLU` 与向量 `Softmax`（$<2^{-16}$）、`MoE` 门控扰动、残差尺度对齐 `Add`；(b) **强无溢出保证**：不仅保最终和，还保任意排列/任意半字节序（Prop 4.2）与组间 Q32 `int64` 零溢出（Thm 4.3）；(c) **最小信任基（TCB）**：零 `log2` 有向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ 双预言机 + SHA-256 防篡改证书，消除对求解器 `1e-15` 浮点容差的信任；(d) **编译速度**：我方 30 节点 LLM DAG 仅 2.9–855 ms（对比 Aster 44k 参数 AC8 耗时 3.8 小时）。

### (9) 对我方 PLDI 稿与方向 A 编译栈的具体启示
1. **PLDI 稿强烈建议借鉴 Aster 的指示变量 MILP 线性化**！我方每个自由变量 $S_v \in \{1,2,3,4\}$ 只有 4 个离散值（比 Aster 的 $m=28$ 小 7 倍！），对于 `MatMul` 双线性误差 $u_X u_W$ 也只有 $4\times 4=16$ 种乘积组合，用标准 McCormick/指示变量即可无损线性化为微小规模 MILP/ILP，**有望彻底消灭 Table 4 中 15 变量 Q32 Transformer 上的 `HEURISTIC_UNKNOWN`**！
2. **PLDI 稿可补做一个小型 Head-to-Head 交叉实验**：取 Aster 公开 Zenodo 仓库中的 3–5 个 ARCH 控制器（尤其是 Aster 报 `inf` 的 VCAS/ACC7 之一 + Unicycle），展示我方块缩放多片编码在动态范围大时不会像全局定点一样崩溃。

---

## 2. 论文二：QEBVerif（Zhang, Song, Sun, CAV 2023, `2212.02781.pdf`, 34 页）

### (1) 问题定义与目标硬件/框架
- **问题定义**（Def. 3, §2.2, p.6–7）：给定一个已训练的实值 ReLU 全连接分类 DNN $N: \mathbb{R}^n \to \mathbb{R}^s$、其**全量化**（权重、偏置、输入、所有隐藏层激活均量化）定点版本 QNN $\widehat{N}: \mathbb{Z}^n \to \mathbb{R}^s$、一个局部离散输入区域 $R(\hat{x}, r) = \{\hat{x}' \in \mathbb{Z}^n \mid \|\hat{x}' - \hat{x}\|_\infty \le r\}$（其中 $\hat{x}$ 被 $N$ 分类为 $g$）以及误差阈值 $\epsilon \in \mathbb{R}$，判定以下性质是否成立：
  $$\forall \hat{x}' \in R(\hat{x}, r),\quad \bigl|2^{-F_h}\widehat{N}(\hat{x}')_g - N(x')_g\bigr| < \epsilon, \qquad x' = \hat{x}' / (C_{\mathrm{in}}^{\mathrm{ub}} - C_{\mathrm{in}}^{\mathrm{lb}})$$
- **目标场景与框架**：神经网络形式化验证（不针对特定硬件，也不生成代码），定位是填补 ReluDiff/NeuroDiff 仅能验证“仅权重量化（partially QNN）”而不能处理“激活也离散量化+截断（fully QNN）”的空白（p.2）。实现为 Python 工具，后端调用 **Gurobi**（24 线程，单任务超时 1 小时，p.15）。

### (2) 核心数学定理与精确公式（与我方对照）
- **QNN 递归语义**（Def. 2, p.5–6）：对称均匀定点配置 $C = \langle \tau, Q, F \rangle$（$\tau \in \{+, \pm\}$），$\hat{x} = \mathrm{clamp}(\lfloor 2^F x \rceil, C^{\mathrm{lb}}, C^{\mathrm{ub}})$。隐藏层计算：
  $$\hat{x}_j^i = \mathrm{clamp}\!\left(\left\lfloor 2^{F_i} \widehat{W}_{j,:}^i \cdot \hat{x}^{i-1} + 2^{F_h - F_b} \hat{b}_j^i \right\rceil,\, 0,\, C_h^{\mathrm{ub}}\right)$$
  其中 $F_2 = F_h - F_w - F_{\mathrm{in}}$，对 $i > 2$ 有 $F_i = -F_w$。
- **阶段一：差分可达性分析 DRA**（§3.2 & §4）：
  - **区间版 `QEBVerif (Int)`**（Alg. 1–3, p.10–11）：
    - 仿射差分变换（Alg. 2, p.10）：设 $\widetilde{W} = 2^{-F_w}\widehat{W}$，$\Delta W = \widetilde{W} - W$，$\xi = 2^{-F_h - 1}$（最近舍入半步），则
      $$\delta_{i,j}^{\mathrm{in}} \subseteq \widetilde{W}_{j,:}^i \delta_{i-1} + \Delta W_{j,:}^i S(x^{i-1}) + \Delta b_j^i + [-\xi, +\xi]$$
    - 激活差分变换（Alg. 3, p.11）：对 DNN 的 `ReLU`（3 种激活态：恒关/恒开/跨越）与 QNN 的 `clamp(·, 0, t)`（6 种态，含上界 $t = 2^{-F_h} C_h^{\mathrm{ub}}$ 饱和）做 **$3 \times 6 = 18$ 种情况精确分情形收紧**，并最后与区间直减 $(S^{\mathrm{in}}(\tilde{x}_{j}^i)\cap[0,t]) - (S^{\mathrm{in}}(x_j^i)\cap[0,+\infty))$ 取交。
    - **Theorem 1**（p.11，证明见 Appendix B p.26–28）：当 $\tau_h = +$（无符号隐藏激活）时，Alg. 1 可靠（sound）。
  - **符号版 `QEBVerif (Sym)`**（§4.1–4.2, p.13–15）：
    - 为 QNN 构造仿 DeepPoly 的 3 节点抽象域 $\widehat{A}_{j,p}^i = \langle \hat{a}_{j,p}^{i,\le}, \hat{a}_{j,p}^{i,\ge}, \hat{l}_{j,p}^i, \hat{u}_{j,p}^i \rangle$（$p\in\{0,1,2\}$ 分别对应带 $\pm 0.5$ 舍入的仿射、ReLU、`min(·, C_h^{ub})`）。
    - 对 `min` 节点跨越 $C_h^{\mathrm{ub}}$ 时构造最小面积凸包松弛（Fig. 3, p.14）：上界取 $\lambda \hat{x}_{j,1}^i + \mu$（$(\lambda,\mu)\in\{(0, C_h^{\mathrm{ub}}), (1,0)\}$），下界取连接 $(\hat{l}, \hat{l})$ 与 $(\hat{u}, C_h^{\mathrm{ub}})$ 的割线。
    - **Theorem 2**（p.14，证明见 Appendix C p.28）：`min` 抽象变换保持不变量 $\Gamma(\widehat{A}_{j,2}^i) \subseteq [\hat{l}_{j,2}^i, \hat{u}_{j,2}^i]$。
    - 符号差分回代（§4.2, p.14–15）：将 DNN 与 QNN 的多面体上下界全部回代到输入变量 $x^1$ 后再相减（$\Delta l_{j,s}^{i,*} = 2^{-F_h} \hat{a}_{j,p}^{i,\le,*} - a_{j,s}^{i,\ge,*}$），利用线性相关性抵消大部分过近似。
- **阶段二：完备 MILP 编码**（§3.3, p.12–13）：若 DRA 返回 Unknown，将 DNN 编码 $\Theta_N$（Lomuscio & Maganti 2017）、QNN 编码 $\Theta_{\widehat{N}}$（Mistry et al. 2022）、输入区域 $\Theta_R$、绝对值反例约束 $\Theta_\epsilon$（Big-$M$ 编码 $\eta = \max(2^{-F_h}\hat{x}_g^d - x_g^d, 0)$ 与 $2\eta - (2^{-F_h}\hat{x}_g^d - x_g^d) \ge \epsilon$）及 DRA 隐藏层差分边界（`+Diff`）联合送入 Gurobi 求解；**可靠且完备（sound & complete）**。
- **与我方公式对照**：
  - QEBVerif 的 Alg. 2 仿射误差公式 $\widetilde{W} \delta + \Delta W S(x) + \xi$ 与我方 `T-MatMul-OpNorm` 的 $L_{1,W}^{\mathrm{eff}} \Delta_X + L_{1,X}^{\mathrm{eff}} \Delta_W + K \Delta_X \Delta_W$ 相比：QEBVerif 利用了**已知具体权重符号与输入区间的相关性**（特别是符号回代 $\Delta l^*$ 保留输入变量线性耦合），因此对给定具体网络+局部球 $R(\hat{x}, r)$ 紧度远高于我方的全局非关系范数上界；
  - 但 QEBVerif **完全不建模累加器位宽与整数溢出**（假设点积 $\widehat{W}\hat{x}$ 在实数/无限精度整数中完成再舍入截断），与我方 Thm 4.1 / Prop 4.2 / Thm 4.3 关注的核心维度正交。

### (3) 数值格式与非线性算子处理
- **数值格式**：固定小数点 $2^{-F}$ 的均匀对称定点量化（无动态块尺度、无多片分解）；所有隐藏层强制无符号 $\tau_h = +$（因 ReLU 输出非负）。
- **非线性算子**：**仅支持 `ReLU` + 量化 `clamp(0, C_h^{ub})`**；明确不支持 Softmax、SiLU、GELU、Tanh、Sigmoid 或残差/注意力双输入乘法（p.8, p.21）。

### (4) 验证/综合/代码生成算法与复杂度
- **仅验证，不做精度综合，也不做代码生成**。
- **复杂度**：DRA 为多项式级（但符号回代随层数/神经元数呈二次至三次增长：P5 3.96M 参数单次 Sym-DRA 需 271–580 秒，Table 2 p.17 & Table 3 p.31）；MILP 为 **NP-hard**（最坏指数级，单个验证查询限时 1 小时仍有 11.41% 超时未解，p.18）。

### (5) 是否产出可运行硬件代码/真实推理加速 vs 仅建模分析
- **纯验证分析工具**：不产出任何硬件/推理内核，无任何运行期推理加速测量。

### (6) 实验规模与精确数字
- **实验平台**（p.15）：96 核 Intel Xeon Gold 6342 @ 2.80 GHz，1 TB RAM，Gurobi 24 线程，单任务 1 小时超时，**全工具使用 32-bit 浮点数实现**。
- **基准与精度**（Table 1, p.16）：
  - ACAS Xu：45 个 DNN（每个 310 神经元，6 隐藏层×50），量化 $Q \in \{4,6,8,10\}$（$C_{\mathrm{in}}=\langle\pm,8,8\rangle$）。
  - MNIST：5 个 MLP——P1 (`1blk_100`, 79.5k params, FP 96.92%, Q4 96.38%)、P2 (`2blk_100`, 89.6k, FP 97.07%, Q4 96.01%)、P3 (`3blk_100`, 99.7k, FP 96.71%, Q4 95.53%)、P4 (`2blk_512`, 669.7k, FP 97.36%, Q4 96.69%)、P5 (`4blk_1024`, 3,963k params / 4,890 神经元, FP 97.97%, Q4 97.71%)。
- **DRA 紧度与速度**（Table 2, p.17；Appendix E Table 3, p.31）：
  - MNIST $r=3$（每配置 150 任务）：在 P4 $Q=8$ 上，`Naive` 仅证出 1/150（`O_Diff`=32.43，11.29s），`QEBVerif (Int)` 证出 50/150（`O_Diff`=8.99，11.24s），`QEBVerif (Sym)` 证出 **128/150**（`O_Diff`=2.39，21.45s）。
  - 在最大模型 P5（3.96M 参数，$r=3, Q=10$）上：`Sym` 耗时 **271.5s** 证出 31/150（`O_Diff`=5.68 vs Naive 226.9）；但半径放大到 $r=6$ 或 $r=10$ 时 P5 全部 0/150（`O_Diff` 飙升到 249.7–2,716，耗时 373–580s，Table 3 p.31）。
  - ACAS Xu 16 个大输入区域（Appendix F Table 4, p.32）：除 Region 4（仅 $Q=4$ 证出 2 个）外，其余 15 个大区域全部 **0 证出**（Region 1 的 `O_Diff` 达 30,942–31,985），暴露了抽象解释在全局/大区域上的严重爆炸。
- **完整 QEBVerif（DRA + MILP + Diff）**（§5.2 Fig. 4 p.18；Appendix G Table 6–7, p.33–34）：
  - 总计跨 ACAS Xu（$r\in\{3,6,13\}$）和 MNIST（P1–P4，不含 P5）：仅 DRA 证出 **60.19%**，DRA+MILP 证出 **85.67%**，DRA+MILP+Diff 证出 **88.59%**（多证出 79 个任务）。
  - MILP 耗时跨度大：MNIST P4 $Q=8$ 上 DRA+MILP 均耗时 **2,356s**（130/150），加 `+Diff` 降到 **412.2s** 且增至 145/150（Table 7 p.34）；ACAS Xu $r=13, Q=6$ 均耗时 **1,793–2,994s**（Table 6 p.33）。
- **鲁棒性与量化误差相关性**（§5.3 Fig. 5, p.18–19）：在 P1 上，P1-8 在 $r\in\{3,5,7\}$ 鲁棒样本数几乎不变且量化误差小，P1-4 随半径增大误差剧增、鲁棒性急剧退化。

### (7) 他们与我方各自的硬短板
- **QEBVerif 的硬短板**：
  1. **验证器自身不具备数值可靠性（Soundness Gap）**：第 5 节明确写到“All floating-point numbers used in our tool are 32-bit”（p.15），且直接信任 Gurobi 浮点 MILP 求解器与 Big-$M$（"extremely large number $M$"，p.13），**完全没有有向舍入或精确有理数核验**——按形式化验证标准，其“sound & complete”在计算机实现层面存在 FP32 舍入/Big-$M$ 数值伪证风险。
  2. **零累加器溢出检查**：假定内部点积无溢出，未建模整数累加器位宽、半字节序或硬件 Q32。
  3. **仅限单点局部球 + 纯 ReLU MLP + 只验证不综合**：一旦输入区域变大（ACAS Xu 16 区域中 15 个区域 `O_Diff` 达数百至三万）或网络加深（P5 4 层无法跑 MILP），紧度瞬间崩塌；不支持 Transformer/MoE/非线性超越激活，也不能自动综合混合精度。
- **我方 `BitPlane-Type` 相对 QEBVerif 的硬短板**：
  1. **非完备 & 非关系抽象**：我方是纯非关系型（non-relational）包络/范数传播（$\|T\|_\infty \le M, L_1$），不追踪神经元间符号相关性，因此在**具体已训练权重 + 局部小输入球**上的误差界必然远松于 QEBVerif 的 Sym-DRA/MILP，且无法给出反例（`UNSAT_ABSTRACT` 仅代表抽象界不可行，不代表存在真实反例）。
  2. **未接入真实已训练分类模型的准确率/鲁棒性验证**：QEBVerif 直接验证了真实 MNIST/ACAS Xu 权重上的精确 logit 偏差与对抗鲁棒性。

### (8) 逐维硬核对照
- **QEBVerif 直接领先之处**：(a) 对给定真实权重+局部球可做到**完备验证（含反例）**；(b) DeepPoly+QNN 符号多面体差分传播能捕捉输入线性抵消，在局部小半径上紧度远胜非关系范数界；(c) 显式处理了量化 `clamp` 饱和误差并与对抗鲁棒性建立实证联系。
- **我方真实差异化增量**：(a) **综合器 + 类型系统**：从验证走向混合片深自动综合与 `STORED`/`ACCUM` 类型安全；(b) **全局无界域 + 硬件累加器零溢出全闭环**：不依赖局部小半径，支持 Transformer/MoE/HPC 完整 DAG 与精确累加器/半字节/Q32 认证；(c) **实现级严格可靠（零 FP32/Big-$M$ 漏洞）**：零 `log2` 有向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ 双预言机 + SHA-256 证书，彻底堵住 QEBVerif 的实现层数值可靠性漏洞。

### (9) 对我方 PLDI 稿与方向 A 编译栈的具体启示
1. **在 PLDI 稿 Related Work 中精准区分**：明确指出 QEBVerif 是*单点局部球、纯 ReLU MLP、无累加器溢出建模、且以 FP32+Gurobi 实现的验证器*，而 `BitPlane-Type` 面向*全局包络、多片块缩放 Transformer/MoE DAG、累加器/Q32 零溢出与精确 $\mathbb{Q}/\mathbb{Z}$ 可复现综合*。
2. **未来紧度升级方向**：若未来在方向 A 对具体已训练权重做更紧的静态界，可借鉴 QEBVerif 的**单层符号差分回代**（无需全网 MILP，仅在连续线性层或局部块内保留符号差）来消除我方在多层叠加上的范数放大保守性。

---

## 3. 论文三：A2Q（Colbert, Pappalardo, Petri-Koenig, ICCV 2023, `2308.13504.pdf`, 13 页）

### (1) 问题定义与目标硬件/框架
- **问题定义**（§1, §3–4, p.1–5）：解决低比特累加器（如 12–16 bit，代替传统 32-bit 累加器以省面积/功耗/带宽）在量化神经网络推理中的**补码回绕溢出（wraparound overflow）**问题。与试图“降低溢出概率”或“对溢出鲁棒训练（WrapNet）”的启发式方法不同，A2Q 提出一种**量化感知训练（QAT）权重重参数化方法**，将每个输出通道的量化权重 $\ell_1$-范数硬约束在理论推导的安全上界内，从而**保证推理时对任意合法输入零溢出**。
- **目标硬件与框架**：主要面向 **AMD-Xilinx FPGA** 自定义数据流加速器（因 FPGA 支持任意定制累加器位宽），端到端集成到开源 **Brevitas v0.10**（QAT 训练）与 **FINN v0.8.1**（硬件数据流综合编译器，p.1, p.5, Appendix C p.10–11）；同时指出对 ARM CPU 16-bit 累加和同态加密（FHE）有价值。

### (2) 核心数学定理与精确公式（与我方 Thm 4.1 / Prop 4.2 / Thm 4.3 逐公式严核！）
- **累加器无溢出条件**（§3, Eq. (3)–(5), p.3）：对长度 $K$ 的整数点积 $y = \sum_{i=1}^K x_i w_i$ 存入有符号 $P$-bit 补码累加器 $[-2^{P-1}, 2^{P-1}-1]$，为保证最终和及**所有中间部分和**零溢出，充分条件为：
  $$\left|\sum_{i=1}^K x_i w_i\right| \le \sum_{i=1}^K |x_i||w_i| \le 2^{P-1} - 1 \tag{A2Q Eq. 5}$$
- **数据类型下界（Data Type Bound）**（§3.1, Eq. (6)–(10), p.3）：设权重有符号 $M$-bit（$|w_i| \le 2^{M-1}$），输入 $x_i$ 为 $N$-bit（有符号 $|x_i|\le 2^{N-1}$，无符号放宽为 $|x_i|\le 2^N$，统一写作 $|x_i|\le 2^{N - \mathbb{1}_{\mathrm{signed}}(x)}$），得：
  $$\sum_{i=1}^K |x_i||w_i| \le K \cdot 2^{N + M - 1 - \mathbb{1}_{\mathrm{signed}}(x)} \le 2^{P-1} - 1 \tag{A2Q Eq. 6}$$
  $$P \ge \alpha + \phi(\alpha) + 1,\quad \alpha = \log_2(K) + N + M - 1 - \mathbb{1}_{\mathrm{signed}}(x),\quad \phi(\alpha) = \log_2(1 + 2^{-\alpha}) \tag{A2Q Eq. 8–10}$$
- **【极关键逐公式严核】A2Q Eq. (8)–(10) vs. 我方 Theorem 4.1 (`thm:acc_width`)**：
  - 当输入有符号（$\mathbb{1}_{\mathrm{signed}}(x)=1$）时，令 $A = K \cdot 2^{N+M-2} \in \mathbb{Z}_+$，则 A2Q 的 $P \ge \log_2(A + 1) + 1$。因为对任意正整数 $A$，恒有 $\lceil \log_2(A+1) \rceil = \lfloor \log_2 A \rfloor + 1$，故整数最小位宽
    $$P^\star = \lceil \alpha + \phi(\alpha) + 1 \rceil = \lfloor \log_2(K \cdot 2^{N+M-2}) \rfloor + 2 = \lfloor \log_2 K \rfloor + N + M$$
  - **结论**：对于单块有符号整数点积，**我方 Theorem 4.1 的 $W_{\mathrm{acc}}^\star(K, w_X, w_W) = \lfloor \log_2 K \rfloor + w_X + w_W$ 在数学上与 A2Q Eq. (8)–(10) 的上取整精确等价！** 我方 `main.tex` 在 §4（L282）与 §6（L729）均已诚实标注“Consistent with the partial-sum inequality of A2Q / supplying the signed inequality behind Theorem 4.1”。
  - **我方在累加器公式上的真实增量在哪里**？
    1. **去 `log2` 精确整数形式**：A2Q 用浮点 $\log_2(K) + \log_2(1 + 2^{-\alpha})$ 计算（p.3 Eq. 8–10；A2Q+ p.5 Eq. 20），在极端 $K$ 或低精度浮点下存在 `log2` 舍入风险；我方化简为纯整数 $\lfloor \log_2 K \rfloor + w_X + w_W = \mathrm{bit\_length}(K) - 1 + w_X + w_W$ 且给出 $W^\star - 1$ 的构造性溢出见证（$-2^{w_X-1}, -2^{w_W-1}$）。
    2. **多片 Radix-16 任意半字节序（Prop 4.2）与 Q32 `int64` 组排列精确性（Thm 4.3）**：A2Q 完全没有多片位平面分解，不知道二补码多片在任意 $(a,b)$ 半字节序下会产生 $1.0137\times$–$1.0156\times$ 的中间部分和超峰（如 $-113 = (-8)\cdot 16 + 15$），也没有多组带移位尾数的 Q32 整除性与全局 $\ell_1$ 充要条件。
- **权重 $\ell_1$-范数收紧界与 A2Q 量化器**（§3.2–4.1, Eq. (11)–(23), p.3–5）：
  - 冻结推理权重后收紧：
    $$\sum_{i=1}^K |x_i||w_i| \le 2^{N - \mathbb{1}_{\mathrm{signed}}(x)} \|w\|_1 \le 2^{P-1}-1 \;\Longleftrightarrow\; \|w\|_1 \le (2^{P-1}-1)\cdot 2^{\mathbb{1}_{\mathrm{signed}}(x) - N} \tag{A2Q Eq. 11, 15}$$
  - 逐通道 $\ell_1$-权重归一化重参数化 + **向零舍入（round-to-zero $\lfloor \cdot \rfloor$）**：
    $$q(w; s) := \mathrm{clip}\!\left(\left\lfloor \frac{g}{s}\frac{v}{\|v\|_1} \right\rfloor; n, p\right) \cdot s,\quad s = 2^d,\; g = 2^{\min(T, t)},\; T = \mathbb{1}_{\mathrm{signed}}(x) + \log_2(2^{P-1}-1) + d - N \tag{A2Q Eq. 20–23}$$
    向零舍入保证量化后整数范数不增；另加惩罚正则项 $R_l = \sum_i \max\{t_i - T_i, 0\}$（$\lambda = 10^{-3}$，p.5, p.10）防 $t > T$ 梯度卡死。

### (3) 数值格式与非线性算子处理
- **数值格式**：权重为对称均匀 $M$-bit 有符号整数（$z=0$），逐通道浮点尺度 $s = 2^d$（训练时 log 域学习）；激活为逐张量 $N$-bit 整数（ReLU 后无符号，否则有符号）。
- **非线性算子与尺度吸收**：**完全依赖 FINN 的阈值比较器机制**（Appendix C, p.10）：在 FINN 编译期，所有单调激活函数（如 ReLU）、BatchNorm、浮点偏置甚至浮点缩放因子全部被数学吸收进整数阈值表（threshold comparisons），因此不需处理 Softmax/SiLU/GELU，也不处理残差跨尺度对齐的误差证明。

### (4) 验证/综合/代码生成算法与复杂度
- **训练算法**：基于 PyTorch/Brevitas 的 QAT（STE 梯度 $\nabla_x \lfloor x \rfloor = 1$），训练开销几乎与标准 QAT 相同（仅增加逐通道 $\ell_1$ 归一化与正则项，p.8）。
- **设计空间探索**：网格搜索统一位宽 $(M, N, P)$（$M, N \in \{5..8\}$，累加器最多降 10 bit，每模型 160 配置，p.5），再送入 FINN 估算 FPGA LUT 资源（compute + memory，p.6–7）。

### (5) 是否产出可运行硬件代码/真实推理加速 vs 仅建模分析
- **接入真实硬件编译器（FINN）并产出 FPGA 流式加速器架构估算**：集成入开源 Brevitas v0.10 与 FINN v0.8.1，能编译生成 AMD-Xilinx FPGA 数据流架构（MVAU + AXI-Stream）；**但注意实验 §5.3 报告的是 FINN 编译器的 LUT 资源估算值（配置为全 LUT 实现、忽略控制流，p.6–7），未给出物理 FPGA 实测延迟/吞吐（FPS）或功耗数字**。

### (6) 实验规模与精确数字
- **动机实验**（Fig. 2 & Fig. 8, p.2, p.9）：Binary MNIST 1 层线性分类器（$K=784, N=1, M=8$，数据类型界 $P=19$，32-bit 基准 91.5%）：累加器降到 10–14 bit 时，Wraparound 和 Clip 的 logit MAE 飙升至 400–1000、准确率暴跌，且饱和裁剪（Clip）破坏加法结合律导致随机重排产生非确定性精度波动（Fig. 8）；A2Q 全程 0 溢出并保持高准确率。
- **主实验基准**（§5.1, Appendix B, p.5, p.10）：
  - 图像分类（CIFAR-10）：MobileNetV1、ResNet18（微调 100 epochs，首尾层固定 8-bit）。
  - 单图超分（BSD300, 3×）：ESPCN（NNRC 替换 sub-pixel conv）、U-Net（3 encoder/decoder，拼接改加法）。
- **关键实测数字**（Abstract p.1, §5.2–5.3 p.5–7）：
  - **资源节省**：相对 32-bit 累加器基线，平均最高实现 **2.3× FPGA LUT 资源缩减**，同时保持 **99.2%** 的浮点模型精度（多数模型在 16-bit 累加器下精度损失 $<1\%$）。
  - **涌现非结构化稀疏**：$\ell_1$ 约束在低于 32-bit 累加器时自然诱导出最高 **92% 非结构化权重稀疏率**（同时维持 99.2% 浮点精度，Fig. 5 p.6）。
  - **Pareto 前沿**：在全部 4 个模型（MobileNetV1, ResNet18, ESPCN, UNet）的 Accuracy/PSNR vs. 累加器位宽 $P$（Fig. 4）和 Accuracy/PSNR vs. LUT 利用率（Fig. 6）上，A2Q 均严格支配固定 32-bit、逐层数据类型界和训练后权重 $\ell_1$ 最小化（Base+PTM）。

### (7) 他们与我方各自的硬短板
- **A2Q 的硬短板**：
  1. **必须 QAT 重训，PTQ 失效**：§6 Limitations（p.8）明确承认向零舍入在 PTQ 上表现极差，无法用于已有大模型的免训练编译。
  2. **仅做单层统一精度 + 仅保累加器零溢出，无任何端到端数值误差界**：A2Q 不提供输出相对/绝对误差证明，仅靠测试集 Top-1/PSNR 经验评估；而且全网隐藏层统一 $(M, N, P)$（p.5, p.8），无混合精度搜索。
  3. **过度保守的 $\ell_1$ 界 + 依赖 FINN 阈值吸收**：不居中权重导致无符号激活下浪费近 4× 预算（被后续 A2Q+ 揭示）；依赖 FINN 把浮点尺度/BN 吸进阈值表，无法处理无阈值吸收的通用整数张量 DAG（如 Attention/MoE/LLM）。
  4. **无机器可核查证书**：约束通过 FP32 PyTorch 训练实现（$T = \mathbb{1}_{\mathrm{signed}} + \log_2(2^{P-1}-1) + d - N$），缺乏精确整数/有理数静态核查。
- **我方 `BitPlane-Type` 相对 A2Q 的硬短板**：
  1. **无权重 $\ell_1$ 驱动的累加器宽度压缩**：我方 `certify_accumulator_width`（Thm 4.1）目前只用最坏码值 $Q_{\max}$ 算累加器宽度（相当于 A2Q 的 Data Type Bound Eq. 8，甚至在 `T-MatMul-OpNorm` 里虽然接收了 $L_{1,W}$ 来收紧*数值误差* $\Delta_Y$，却**没有把权重行 $\ell_1$-范数用于收紧累加器位宽 $\omega$**！）。在已知编译期冻结权重时，这是白白多分配的累加器比特！
  2. **无真实 CNN/CV 任务精度实测与 FPGA LUT 实测**：A2Q 跑通了 4 个真实 CV 模型 × 160 配置并接入 Brevitas+FINN 开源生态。

### (8) 逐维硬核对照
- **A2Q 直接领先之处**：(a) 权重 $\ell_1$-范数级紧累加器界 + 主动 QAT 塑形，可将累加器压缩至 12–16 bit 并顺带产出 92% 稀疏率；(b) 集成进开源工业框架 Brevitas/FINN 并完成真实视觉模型 Accuracy/PSNR 与 FPGA LUT 资源 Pareto 评估。
- **我方真实差异化增量**：(a) **免训练（PTQ/静态编译期）全 DAG 端到端误差认证 + 混合片深综合**；(b) **多片位平面半字节序（Prop 4.2）与组间 Q32 `int64` 充要条件（Thm 4.3）**，突破 A2Q 的单层标量 MAC 边界；(c) **显式类型系统（`STORED`/`ACCUM`）与双预言机 $\mathbb{Q}/\mathbb{Z}$ 证书**，覆盖 Transformer/MoE/HPC 而非仅限 FINN 阈值吸收 CNN。

### (9) 对我方 PLDI 稿与方向 A 编译栈的具体启示
1. **PLDI 稿可直接升级一个小定理/推论**：在 `T-MatMul-OpNorm` 中，既然我方 IR 已经追踪了可选的编译期权重行 $\ell_1$ 界 $L_{1,W}$（目前仅用于收紧误差 $\Delta_Y$），不妨顺带指出或增加**权重 $\ell_1$-感知的整数累加器收紧选项**（若提供整数码 $\ell_1$ 上界 $\bar{L}_{1,q}(W)$，则 $\omega_{\mathrm{tight}} = \mathrm{MinBits}(Q_{\max}(S_X) \cdot \bar{L}_{1,q}(W))$），把 A2Q Eq. (11) 优雅统一进我方类型系统！
2. **明确划清 Theorem 4.1 归属**：在 PLDI 稿中坚持诚实声明 Thm 4.1 的单块符号不等式与 A2Q Eq. (8) 一致，将我方核心数学原创性锚定在**无 `log2` 精确化、Prop 4.2 任意半字节序超峰紧界、Thm 4.3 多片 Q32 充要条件、Thm 4.4 端到端操作语义可靠性和 Thm 4.5 有理 $\tau^*$ 包络**上，避免审稿人质疑“重新发明 A2Q 公式”。

---

## 4. 论文四：A2Q+（Colbert, Pappalardo, Petri-Koenig, Umuroglu, 2024, `2401.10432.pdf`, 17 页）

### (1) 问题定义与目标硬件/框架
- **问题定义**（§1, §3, p.1–5）：针对 A2Q 的两大瓶颈——(1) $\ell_1$-范数界过于保守（未用满补码正负全量程，且对无符号激活额外收紧 2×）；(2) 从预训练浮点权重初始化 $(g, v)$ 时因裁剪 $g \le T$ 引起巨大初始权重误差——提出改进版 QAT 权重累加器感知量化 **A2Q+**，在零溢出保证不变的前提下大幅提升极低比特累加器（10–14 bit）下的模型准确率，首次将零溢出 12-bit 累加推进到 **ImageNet ResNet50**。
- **目标硬件与框架**：与 A2Q 相同，PyTorch + Brevitas v0.10，面向 FINN FPGA 加速器、ARM 16-bit 累加处理器及同态加密（p.5, Appendix B.1 p.13）。

### (2) 核心数学定理与精确公式（与我方对照）
- **Proposition 3.1（零居中改进 $\ell_1$-范数界）**（§3.1, Eq. (7)–(8), p.3；完整证明见 Appendix A.1 p.12）：
  设 $x \in \mathbb{Z}_N^K$ 每元素位于闭区间 $[c, d]$ 且区间宽 $d - c = 2^N - 1$（覆盖有符号 $[-2^{N-1}, 2^{N-1}-1]$ 与无符号 $[0, 2^N-1]$ 两种情形！），设权重 $q$ **零居中**（$\sum_{i=1}^K q_i = 0$，即正权重和 $\alpha$ 与负权重和 $\beta$ 满足 $\alpha = -\beta = \frac{1}{2}\|q\|_1$）。为使 $x^T q$ 存入有符号 $P$-bit 补码寄存器 $[-2^{P-1}, 2^{P-1}-1]$ 不溢出，充分条件为：
  $$\|q\|_1 \le \frac{2^P - 2}{2^N - 1} \tag{A2Q+ Eq. 7}$$
  相对原 A2Q 界（Eq. 5: $\frac{2^{P-1}-1}{2^{N - \mathbb{1}_{\mathrm{signed}}(x)}}$），$\ell_1$ 预算放大倍数为：
  $$\frac{2^{N + 1 - \mathbb{1}_{\mathrm{signed}}(x)}}{2^N - 1} \tag{A2Q+ Eq. 8}$$
  即**对无符号激活最高放大 4×（$N=1$ 时 4×，$N\to\infty$ 时 2×），对有符号激活最高放大 2×**，且该界**与输入是否有符号无关**（Fig. 1, p.3）。
  - *独立数学核验*：经本审计员逐项验证，不仅最终点积 $x^T q \in [-(2^{P-1}-1), 2^{P-1}-1]$，且对**任意子集（任意部分和/任意求和排列）**，最大正部分和 $\le \max(d, -c)\cdot\text{单号和}$ 实际上 $\le d\alpha + (-c)(-\beta) = (d-c)\alpha = 2^{P-1}-1$，最小负部分和 $\ge -(2^{P-1}-1)$，故在任意重排下确实无中间部分和溢出！
- **Proposition 3.2（浮点零居中 + 向零舍入保无溢出）**（§3.3, p.4；完整证明见 Appendix A.2 p.12–13）：
  直接强制整数向量 $\sum q_i = 0$ 极难；A2Q+ 证明只需让实值重参数化权重 $w$ 零居中（$\sum w_i = 0$）且 $w/s$ 满足 Eq. (7) 与 Eq. (23)–(25)，配合对称向零舍入（$\mathrm{sign}(s q_i) = \mathrm{sign}(w_i)$ 且 $|s q_i| \le |w_i|$），则即便整数 $q$ 本身不再精确满足 $\sum q_i = 0$，由 Lemma A.1 仍可保证 $x^T q$ 存入 $P$-bit 补码累加器零溢出！由此构造 A2Q+ 量化器（Eq. 16–19, p.4）：
  $$Q(w) := s \cdot \mathrm{clip}\!\left(\left\lfloor \frac{w}{s} \right\rfloor; n, p\right),\quad w = \frac{v - \mu_v}{\|v - \mu_v\|_1}\cdot \min(g, T_+),\quad \mu_v = \frac{1}{K}\sum_{i=1}^K v_i,\quad T_+ = s\cdot \frac{2^P - 2}{2^N - 1}$$
- **欧几里得投影初始化（EP-init）**（§3.2, Eq. (10)–(15), p.4）：求解 $\min_{\|v\|_1 \le T} \frac{1}{2}\|v - w_{\mathrm{float}}\|_2^2$，调用 Duchi et al. (ICML 2008) 的闭式 $\ell_1$-球投影 $v^* = \mathrm{sign}(w_{\mathrm{float}})(|w_{\mathrm{float}}| - \theta)_+$ 最小化初始权重误差（对 A2Q+ 因零居中约束破坏同号假设，文中近似使用 A2Q 的 $\ell_1$-球投影初始化，p.5）。
- **与我方公式对照**：
  - A2Q+ 的 Prop 3.1/3.2 揭示了一个极深刻的数学技巧：**零均值权重可将无溢出所需累加器位宽凭空削减 1–2 bit（等价于 2×–4× $\ell_1$ 预算）**。我方 Thm 4.1 面向任意无约束权重（最坏全同号满幅），未利用零居中结构；另一方面，A2Q+ 依然完全局限于单层标量整数点积，未触及多片位平面分解（Prop 4.2）、Q32 组间移位整除性（Thm 4.3）、DAG 误差传递（Thm 4.4）或精确有理/无 `log2` 核验。

### (3) 数值格式与非线性算子处理
- **数值格式**：与 A2Q 相同，权重对称 $M$-bit（$z=0$），逐通道浮点尺度 $s=2^d$，激活 $N$-bit（3–8 bit，可非对称），首尾层固定 8-bit；残差加法量化至 8-bit（ImageNet）或 $N$-bit（CIFAR-10/BSD300）（Appendix B.1, p.14）。
- **非线性算子**：无专门整数超越函数近似（延续 FINN 阈值吸收路线，仅测试 ReLU CNN/超分模型）。
- **隐式降维陷阱**（§5 p.8, Appendix B.2 p.14–15）：作者诚实揭示零居中把 $K$ 维权重投影到 $K-1$ 维超平面，当 $K$ 很小时（如 MobileNetV1 的 $3\times 3$ depthwise 卷积，$K=9$）严重伤害精度！因此 MobileNetV1 必须打补丁采用**混合策略**：depthwise 层回退 A2Q，其余层用 A2Q+（Fig. 4, p.15）。

### (4) 验证/综合/代码生成算法与复杂度
- **训练算法**：预训练权重 $\to$ 跨层均衡（Nagel et al. 2019，1000–3000 校准图）$\to$ EP-init 欧氏 $\ell_1$-球投影（$O(K \log K)$ 排序或 $O(K)$ 期望时间）$\to$ 偏置校正 $\to$ QAT 微调（ImageNet 60 epochs，CIFAR-10 100 epochs，BSD300 从头 300 epochs；正则项 $R = \max\{g - T_+, 0\}, \lambda = 10^{-3}$）。
- **搜索规模**：CIFAR-10/BSD300 上扩展至 $M, N \in \{3..8\}$ 共 64 组合 × 10 个累加器降幅 = **640 配置/模型 × 3 随机种子**（p.5）。

### (5) 是否产出可运行硬件代码/真实推理加速 vs 仅建模分析
- **纯 PyTorch/Brevitas 模拟 QAT 训练评估**：与 A2Q 不同，A2Q+ **全文甚至没有跑 FINN LUT 综合或任何硬件延迟/面积实验**，全部结果均为 PyTorch 测试集 Top-1 Accuracy、PSNR、权重稀疏率与初始量化误差（仅在引言复述 A2Q 的 1.6× FPGA 与 ARM 2× 文献数据）。

### (6) 实验规模与精确数字
- **CIFAR-10（Table 1, p.6）**：
  - MobileNetV1（Float 92.43%）：$P=11$ 时 A2Q 71.8% vs. **A2Q+ 78.5%**；$P=12$ 时 76.9% vs. **83.5%**；$P=13$ 时 83.4% vs. **89.7%**；$P=16$ 时 91.9% vs. **92.1%**（Base 在 $P\le 16$ 全部不可行，$P=17$ 仅 62.2%）。
  - ResNet18（Float 95.00%）：$P=11$ 时 A2Q 81.0% vs. **A2Q+ 89.9%**（+8.9%）；$P=12$ 时 89.1% vs. **92.8%**；$P=16$ 时 94.4% vs. **94.5%**（Base 在 $P\le 18$ 不可行）。
- **BSD300 3× 超分 PSNR（Table 2, p.6）**：
  - ESPCN（Float 24.91 dB）：$P=9$ 时 A2Q 17.0 vs. **A2Q+ 21.9 dB**；$P=10$ 时 21.1 vs. **24.1 dB**；$P=16$ 时 25.0 vs. **25.1 dB**。
  - U-Net（Float 25.37 dB）：$P=9$ 时 A2Q 18.2 vs. **A2Q+ 23.9 dB**；$P=12$ 时 24.7 vs. **25.0 dB**。
- **ImageNet-1K W4A4 ResNet（Table 3, p.8）**：
  - ResNet18（Float 69.76%）：$P=16$ A2Q+ **69.8%**（50.4% 稀疏）；$P=14$ A2Q 60.3% $\to$ A2Q+EP 62.5% $\to$ **A2Q+ 67.1%**（85.0% 稀疏）；$P=12$ A2Q 35.5% $\to$ A2Q+EP 42.7% $\to$ **A2Q+ 56.4%**（93.4% 稀疏）。
  - ResNet34（Float 73.31%）：$P=14$ A2Q 65.8% $\to$ **A2Q+ 71.4%**；$P=12$ A2Q 43.4% $\to$ **A2Q+ 62.1%**。
  - ResNet50（Float 76.13%）：$P=16$ 全部 **76.0%**；$P=14$ A2Q 73.8% $\to$ **A2Q+ 75.7%**（保持 99.4% 浮点精度）；$P=12$ A2Q 55.0% $\to$ A2Q+EP 66.7%（+11.7%）$\to$ **A2Q+ 72.0%**（**+17.0% over A2Q**，保持 94.6% 浮点精度，稀疏率 84.4%）。
- **EP-init 消融（Appendix B.3, Fig. 6–8, p.15–17）**：预训练 ResNet18/34 仅约 52%/47% 通道天然满足 16-bit 约束，仅 23%/14% 满足 14-bit；在 CIFAR-10 W4A4 ResNet18 上，$P=9,10$ 时 EP-init 带来最高 **+50% Top-1 提升**。
- **关键权衡发现**（Fig. 3, p.7）：在固定累加器 $P$ 下，Pareto 最优激活位宽 $N$ 随 $P$ 降低而单调下降（因 $N$ 越大对 $\|q\|_1$ 挤压越狠）。

### (7) 他们与我方各自的硬短板
- **A2Q+ 的硬短板**：
  1. **仍为 QAT 专属，PTQ 依然无效**（§5 p.8 明确承认“we do not observe increased post-training quantization performance”），无法免训练编译已有权重。
  2. **无硬件部署实测 & 无端到端误差认证**：比 A2Q 更偏 ML 算法论文，无 FPGA/CPU 内核或延迟实测，无端到端误差界，无 DAG 级混合精度综合。
  3. **小 $K$ 隐式降维缺陷**：对 depthwise 卷积需手工混用 A2Q/A2Q+（Appendix B.2）；且零居中约束下的精确 $\ell_1$-球投影未解决，只用近似 A2Q 初始化（§3.3 p.5）。
  4. **实现仍基于 FP32 模拟**：未对 $T_+ = s(2^P-2)/(2^N-1)$ 做精确有理/定点守卫，也未建模多片半字节序或残差跨尺度对齐溢出。
- **我方 `BitPlane-Type` 相对 A2Q+ 的硬短板**：
  1. **缺少真实大规模数据集（如 ImageNet-1K）上的端到端模型精度验证**：A2Q+ 证明了 ImageNet ResNet50 在 12-bit 零溢出累加器上仍达 72.0% Top-1，而我方尚未在真实 LLM（如 Llama-3.1-8B WikiText-2 PPL）或 ImageNet 模型上展示“由 `BitPlane-Type` 综合出的混合片深配置在真实权重上的精度表现”。
  2. **未纳入零居中权重或 $\ell_1$ 感知的累加器精化规则**：当前 Thm 4.1 仅做数据位宽最坏界。

### (8) 逐维硬核对照
- **A2Q+ 直接领先之处**：(a) 零居中+向零舍入理论（Prop 3.1/3.2）将无溢出权重 $\ell_1$ 预算最高提升 4×，且跨所有输入符号统一；(b) 在 ImageNet ResNet50 上首次达成零溢出 12-bit 累加 72.0% Top-1 的真实大规模 ML 实证。
- **我方真实差异化增量**：(a) **静态编译期零重训（PTQ）全 DAG 误差认证与混合精度综合**；(b) **多片 radix-16 半字节序与 Q32 `int64` 精确性**（覆盖 LLM/MoE/HPC 完整算子图含 SiLU/Softmax/MoE/Requant）；(c) **机器可核查双预言机防篡改证书**。

### (9) 对我方 PLDI 稿与方向 A 编译栈的具体启示
1. **方向 A / 训练侧协同机会**：A2Q+ 的 Prop 3.1/3.2 说明，若方向 A 未来做 AllINT4 量化感知微调或针对超低比特累加器（如 16-bit 累加）的纯整数推理，**通道零居中 + 向零舍入**可直接省 1–2 bit 累加位宽；同时注意跳过小 $K$ 算子（如 depthwise/小头维）。
2. **PLDI 稿实验短板警醒**：A2Q/A2Q+ 均以真实模型（CIFAR-10/ImageNet）作为核心说服力；我方 PLDI 稿虽定位 PL/编译验证而非 ML 论文，但若能补上一张**真实小型预训练权重（或 Llama-3.1-8B 单层真实权重切片）上 `BitPlane-Type` 综合结果 vs. 真实实测误差与 PPL/MSE 的对照表**，将极大抵消审稿人对“纯抽象合成包络”的质疑。

---

## 5. 论文五：Reinking 2026（*User-Schedulable Approximations for Quantized Tensor Programs*, Adobe Research, `2611.17526.pdf`, 52 页）

> **战略警示**：这篇 52 页的 PL/编译器论文（arXiv:2611.17526v1）是本组 5 篇论文中**与我方 PLDI 稿及方向 A 编译栈最近、冲击力最强、工程与理论结合最紧密的对手/近邻**。必须以最高精度吃透其每一个设计边界。

### (1) 问题定义与目标硬件/框架
- **问题定义**（§1, §3, p.1–6）：量化引发了张量内核的组合爆炸——每种权重格式 × 每种激活格式 × 每种硬件布局/ISA（Arm Neon `sdot`/`smmla`, Apple Metal `simdgroup_matrix`, x86 AVX-512 VNNI/AMX）都要手写一套同步的编码器、解码器与矩阵乘内核（GGML+KleidiAI 在其评估子集上就高达 16,111 SLOC，却只有 8/54 的 CPU 权重-激活对拥有 tiled GEMM 内核，其余退化为逐块 `vec_dot` 循环）。
- **核心解法**：将 Halide 经典的**“算法（Algorithm）与调度（Schedule）分离”扩展为三层分离**：
  1. **算法（Algorithm）**：纯实数/FP32 规范（如普通块矩阵乘 `dot(n,m) += W(r.x,r.y,n) * X(r.x,r.y,m)`）；
  2. **近似表示（Approximation / Codec）**：独立于算法编写的可组合 `codec = (enc, dec)`，由复用小单元（量化器、整数表示 `twos(4)`、位打包 `PlanarFieldPack`、布局 `Interleave`/`StructLayout`、迷你浮点 `MiniFloat`、派生分量 `Derive`）经 `Compose`/`Parallel` 组合而成；通过新原语 `approximate_by` 插入，将编码器和解码器都暴露为普通 Halide `Func`；
  3. **调度（Schedule）**：用 `sever` 切分离线权重编码与在线推理内核，用 `eager_inline`、`hoist_invariants`、`change_type(Int(32))` 将解码器融进寄存器瓦片并自动下降为整数点积指令（不依赖具体格式名，仅按组件 tag 调度）。
- **目标硬件与框架**：扩展 **Halide + LLVM 22**，实测覆盖 **Apple M3 Max（Armv8.6-A Neon dotprod+i8mm CPU 与 Apple Metal GPU）** 及 **Intel Xeon w5-2455X（Sapphire Rapids AVX-512 VNNI + Intel AMX）**，全面对标 **GGML v0.26.0（llama.cpp）+ Arm KleidiAI v1.24.0**。

### (2) 核心数学定理与精确公式（与我方对照）
- **往返律（Round-Trip Law）**（Def. 3.1, p.6；Prop. 3.2, p.7；证明见 Appendix M p.48–50）：
  $$\mathrm{enc} \circ \mathrm{dec} \circ \mathrm{enc} = \mathrm{enc} \quad (\text{on } D \subseteq V,\; \text{up to numerical equality } \approx)$$
  要求 $\mathrm{dec}$ 尊重 $\approx$（浮点值相等则解码相同，忽略 $\pm 0$ 符号位差异）。
  - **Prop. 3.2 四推论**：(a) 幂等性 $\rho^n = \rho$；(b) $\mathrm{enc}\circ\mathrm{dec} = \mathrm{id}_{\mathrm{enc}(D)}$；(c) 任何双射布局/打包变换 $(\varphi, \psi)$ 保持 $\rho$ 与往返律（C1）；(d) 编码中所有存储字段（含预计算的派生块和 $s$）必为解码值的函数 $s(x) = s(\rho(x))$——**此性质直接抓出 GGML `q8_1` 块和的真实一致性 Bug**（GGML 用未舍入 FP32 scale 算块和，导致 25–27% 正态块违反往返律，§6.3 p.14, Appendix H p.38–39）！
- **组合误差界（Composed Bounds）**（Prop. M.1, Cor. M.2, Lemma M.3, Table M.1, p.48–49）：
  对 `Compose(c1, c2)`，若外层解码器 $\mathrm{dec}_1$ 对分量 $p$ 的灵敏度为 $S_1^p$，则
  $$|x_i - \rho(x)_i| \le \beta_1(x)_i + \sum_p S_{1,i}^p \max_j \beta_{2,p}(e)_j \tag{Prop. M.1(a)}$$
  例：`q4_0` 由 `Type0Quant`（$|x - dq| \le |d|(1 + 10^{-4})$）与 `fp16()`（$|d - \hat{d}| \le 2^{-11}|d|$，$S^d = |q| \le 8$）组合，得 $|x - \hat{d}q| \le |d|(1 + 10^{-4} + 2^{-8})$（§4.2 p.9, Appendix H p.39）。
- **单内核矩阵乘误差界（Lemma M.4, p.50；核验容差 Appendix H p.35）**：
  $$|\tilde{y} - y| \le \sum_k \bigl(|x_k|(\beta_k^A + \beta_k^R) + |a_k|\beta_k^W\bigr) + \sum_p |c_p|\beta_p + \frac{g S + K \eta}{1 - g}$$
  其中 $g = \gamma_{c+4}(u) + \gamma_{\lceil\log_2(K/c)\rceil+1}(2^{-24}) + 2u_o + u_o^2$（$\gamma_n(u) = \frac{nu}{1-nu}$），$u$ 为最窄浮点累加器单位舍入（FP16 $2^{-11}$ / FP32 $2^{-24}$），$\eta$ 为最小次正规数之半。
- **编译器静态重写的区间无溢出证明（Fig. L.1, Table L.1, p.45–47）**：
  - `Hoist`：分配律提取循环不变尺度因子（支持 `(+,×), (min,+), (max,+), (∨,∧), (∧,∨)`，含空域守卫）；
  - `Field`：位域原位读取+移位外提 $\sum_R t((x \gg s)\&m) \to \sum_R t((x \gg (s-\delta))\&(m\ll\delta)) \gg \delta$，要求 $[0,|R|]\cdot\mathcal{I}(t[\cdots]) \subseteq L_{\mathrm{type}(t)}$；
  - `Widen` + `Retype`（`change_type(Int(32))`）：将浮点规约改写为精确整数规约，**由 Halide 区间分析静态证明所有初始值、中间项及全部分和无回绕溢出**：
    $$\mathcal{I}(i) \pm [0, |R|]\cdot \mathcal{I}(x) \subseteq L_t \tag{Fig. L.1 Retype}$$
    （例如 `q4_0 × q8_0` 块内 $|R|=32$，每项 $\le 128\times 128$，总和 $\le 2^{19} < 2^{24}$ 既不溢出 `i32` 转回 `f32` 也零舍入，§5.2 p.12；若区间证明失败则直接报编译错误，绝不静默误编译。）
- **与我方公式对照**：
  - Reinking 的 `Retype` 区间无溢出条件 $\mathcal{I}(i) \pm [0,|R|]\cdot \mathcal{I}(x) \subseteq L_t$ 本质上是对单个块内整数点积的 $\ell_1$ 部分和界，与我方 Thm 4.1 理念一致，但 Reinking 仅停留在块内 `int32`（块间乘 FP16/FP32 scale 回到 FP32 树累加！），未涉及我方的多片二补码任意半字节序超峰（Prop 4.2）和全归约纯整数 Q32 `int64` 整除+全局 $\ell_1$ 精确性（Thm 4.3）。
  - **关键区别**：Reinking 的误差界（Prop. M.1 / Lemma M.4）**全部是手工推导 + 随机采样测试，编译器既不推导也不静态核查误差界**（§3.4 p.6 原话：“The compiler neither infers nor checks bounds; ours are derived by hand and tested.”）；而我方 `BitPlane-Type` 在编译期将误差界编入依赖类型系统，并用有向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ 双预言机静态自动核查与综合整个多算子 DAG。

### (3) 数值格式与非线性算子处理
- **数值格式（覆盖极其惊人）**（Table B.1 & Table C.1, p.25–28）：由 16 个量化器 + 24 个无损单元组合成 **31 种工业级格式（含布局共 53 种存储格式）**：
  - Legacy 块大小 32：`q4_0, q4_1, q5_0, q5_1, q8_0, q8_1`
  - K-quants 超块 256：`q2_K, q3_K, q4_K, q5_K, q6_K, q8_K`（两级缩放、`SplitBits`、6-bit 打包子块尺度）
  - 码本与微缩放：`iq4_nl, iq4_xs, mxfp4`（E2M1 + E8M0）、`nvfp4`（E2M1 + UE4M3）
  - 极低比特：`tq1_0`（三进制 `TritPack` 1.6875 bpw）、`tq2_0`、`q1_0`（1.125 bpw）、`q2_0`
  - Grid IQ（超块 256，7 种：`iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s`，用 `TrustedInverse` 调 GGML 离线搜索编码器 + 原生组合解码器）
  - KleidiAI 逐行：`qsi8cx`（带派生行和）、`qai8dx`
  - 浮点：`f16, bf16`（通用 `MiniFloat` 单元）
- **非线性算子**：**完全不涉及**！全篇仅针对单一线性代数内核（`vec_dot` / `GEMV` / `GEMM`），明确声明不包含 Attention、RMSNorm、RoPE、SiLU、Softmax、Embedding 或残差连接（Appendix G p.34：“Attention itself, norms, RoPE, the embedding and the output head are not included.”）。

### (4) 验证/综合/代码生成算法与复杂度
- **不提供精度自动综合**（§7.7 p.18：“codecs are chosen by hand”；§8 p.18：“We propose neither quantization methods, nor formats, nor a scheduler”）。
- **编译期检查（Build-time）**（Table 1 p.14, Table M.2 p.51）：组件类型/维度/命名检查、`check_ranges` 声明值域链静态检查（C2）、多项式范式符号匹配检查派生分量 `Derive`（Appendix M p.51–52）、`change_type` 区间分析无溢出证明、`hoist_invariants` 不变性与空域守卫。
- **测试期验证（Test-time）**（Table H.2–H.4, p.36–41）：1,161 SLOC 属性测试库，568 项属性检查（3,846 trials）+ 41 次穷举扫描（其中利用归约引理对 **11 种闭式格式**在编译后二进制上对全部 65,536 个 f16 scale 或全部 20.15 亿个 `(d, m)` 对做往返律穷举核验，Table H.4 p.40）+ 5,080 万非网格块 + 408 万网格块与 GGML 逐比特对比 + 601/601 变异体（mutants）全杀灭测试（Table H.1 p.36）。
- **代码生成规模与编译耗时**（Appendix D, p.29）：87 行格式表实例化出 **347 个内核**（265 CPU + 82 Metal），总机器码 4.8 MiB + Metal 库 14 MiB，总编译时间 CPU 356s / Metal 421s（单内核 $\le 17$s）。

### (5) 是否产出可运行硬件代码/真实推理加速 vs 仅建模分析
- **全组最强的真实硬件代码生成与实测加速**：产出直接可运行的 Armv8.6-A Neon（`sdot`/`smmla`）、Apple Metal（`simdgroup_matrix`）和 x86-64（AVX-512 VNNI + Intel AMX）原生二进制内核，并在真实硬件上与业界最快的 C/汇编手写推理引擎 GGML/llama.cpp 与 Arm KleidiAI 逐用例实测墙钟时间。

### (6) 实验规模与精确数字
- **代码量缩减**（Table 3 p.16, Table 2 p.16, §7.6 p.17–18）：
  - 应用层总代码 **4,304 SLOC**（格式定义 1,880 + 算法 216 + 生成器 69 + 调度库 1,879 + 格式表 260）vs. GGML+KleidiAI **16,111 SLOC**（**缩减 3.7×**；若计入 4,083 SLOC 近似专用 Halide 改动共 8,387 SLOC，仍小 1.9×；计入全部 11,120 SLOC Halide 通用改动共 15,424 SLOC，仍略小于 GGML）。
  - 扩展边际成本极低：加 `q5_1` 仅 **5 行**（GGML 264 行）；加 `q4_0 4×8` 布局仅 **1 行**（GGML 616 行）；移植整个 x86 AMX+VNNI 目标仅 **793 SLOC**（261 调度 + 518 Halide 指令选择 + 14 旋钮行）vs. GGML x86 **11,107 SLOC**（**缩减 14×**）。
- **实测形状**（§7.1 p.14）：Llama-3-8B 真实投影矩阵 $\{4096\times 4096, 4096\times 1024, 4096\times 14336, 14336\times 4096\}$，$M \in \{1, 8, 32, 512\}$，单线程与多线程（M3 Max T1/T10；Xeon T1/T12）。
- **Apple M3 Max 实测加速比 $G/H = t_{\mathrm{GGML}}/t_{\mathrm{ours}}$（留一形状固定布局，Table 4 p.17）**：
  - **Format-specific（对标 GGML repacked / KleidiAI / Metal / `vec_dot`）**：Neon+Metal 合计 703 用例，**91.0%** 达到 $\ge 0.95\times$，中位加速 **1.13×**（其中 Neon 311 用例 **96.8%** 达标、中位 **1.10×**；Metal 392 用例 **86.5%** 达标、中位 **1.13×**）。
  - **Blocked-dot 回退（GGML 无 tiled 内核，我方全 tiled）**：1,338 用例，**99.3%** 达标，中位加速 **1.94×**（GEMM 中位 **2.36×**，GEMV 中位 **1.17×**）。
  - **M3 Max 全部 2,041 用例**：**96.5%** 达标，中位 **1.53×**（93.1% 用例严格快于 GGML）。
  - **计入 Apple Accelerate BLAS（AMX 协处理器，f32 $M\ge 32$ 反量化调 `sgemm`）**：CPU 1,649 用例 **86.9%** 达标，中位 **1.49×**（但 $M=512$ 仅在 Accelerate 适用子集内中位 0.79×，因 Halide 无法访问 Apple 未公开的 AMX 指令，Appendix F p.32）。
  - **完整 Llama-3-8B 单块投影总耗时比**（Appendix G p.34）：CPU T10 decode 中位 **1.15×**（28/28 格式达标），CPU T10 prefill 中位 **1.88×**（28/28 达标；计入 Accelerate 时在 format-specific 格式上仍 1.06× 7/9，但 blocked-dot 降至 0.53×），Metal decode **1.03×**（11/16），Metal prefill **1.08×**（15/16）。
  - **实测内存带宽利用率**（Appendix G p.34）：大矩阵 GEMV 在 CPU 10 线程达 **177 GB/s（87% 峰值流读）** vs. GGML 150 GB/s（72%）；Metal 达 **368 GB/s（89%）** vs. GGML 364 GB/s（89%）。
- **Intel Xeon Sapphire Rapids x86 实测（Table 4 p.17, Table K.1–K.2 p.44）**：
  - 全部 1,620 用例：**83.5%** 达标，中位 **1.23×**（T12 86.1% 中位 **1.32×**；T1 81.1% 中位 **1.20×**）。
  - 多线程小 batch GEMM（$M=8, 32$）：对 format-specific 达标 **93.0%**（中位 1.28×），对 tiled VNNI 达标 **98.3%**（中位 1.31×）。
  - 多线程 prefill（$M \ge 32$）：相对 GGML 手写 Intel AMX 内核中位快 **1.27×**（超 L3 形状达 1.39×）。
- **正确性核验**（§7.3 p.15, Appendix H p.34–41）：3,118 项检查 0 失败；除刻意修正的 `q8_1` 块和与 `mxfp4` 非有限值外，所有编解码器与 GGML/KleidiAI **逐比特一致**。

### (7) 他们与我方各自的硬短板
- **Reinking 2026 的硬短板**：
  1. **无自动精度综合，格式全靠手工指定**：无法回答“给定端到端误差预算 $\varepsilon$，各层该选 4/8/12/16 bit 中哪一种以最小化计算/存储”，甚至不提供跨层 DAG 的组合误差分析。
  2. **误差界完全不在编译器类型/证明体系内**：Prop. M.1 和 Lemma M.4 全为手推公式+测试断言，无静态验证器、无精确有理数回放、无机器可核查证书；且测试容差忽略了次正规数下溢项 $K\eta$（Appendix H p.36, Appendix M p.50）。
  3. **仍非纯整数端到端执行，存在跨设备/跨顺序非确定性**：仅在单个块内用 `int32` 点积，块间一律退回 **FP16/FP32 浮点缩放与浮点树累加**；在 Metal 上甚至被迫把解码后的权重二次有损舍入到 `f16`（`q4_0:f16`，§5.3 p.12–13），导致 CPU 与 GPU 计算结果语义不一致！
  4. **仅限单矩阵乘（GEMM/GEMV），不含完整网络算子**：无残差 `Add`、无 `Softmax`/`SiLU`/`GELU`、无 `MoE`、无 `Requant` 跨层误差闭合，且依赖 38 行按硬件手工 A/B 调优的调度旋钮（Appendix I p.41）。
- **我方 `BitPlane-Type` 相对 Reinking 2026 的硬短板**：
  1. **零真实硬件代码生成与零实机加速数据（最大死穴！）**：Reinking 2026 实打实编译出 347 个 CPU/GPU 原生内核、在 Llama-3-8B 真实投影形状上追平甚至超越 llama.cpp/GGML 与 KleidiAI，而我方 PLDI 稿**完全停留在 Python 建模与参考解释器层面**，没有把综合出的混合片深计划降级（lower）到真实 C++/CUDA/Triton/MLIR/Halide 硬件内核并跑出实机延迟。
  2. **存储格式与布局生态极窄**：Reinking 用可组合 codec 优雅覆盖 31 种真实工业格式（含 MXFP4/NVFP4/K-quants/三进制/打包交错布局 `4x4`/`4x8`/`16x4`），而我方只支持 3 种多片 radix-16 编码（`TC/SM/SM_CLIP`）+ 5 种尺度纪律，且缺乏显式内存布局/位打包抽象。
  3. **无“编解码一致性（往返律）”与寄存器瓦片融合重写机制**：我方没有将编码器/解码器暴露为可调度 IR 与 `sever` 离线/在线切分。

### (8) 逐维硬核对照
- **Reinking 2026 直接领先之处**：(a) 真实跨架构原生代码生成（Arm Neon + Apple Metal + x86 AVX-512 VNNI/AMX，347 个真实内核）；(b) 压倒性的工业格式覆盖（31 格式，16 量化器 + 24 无损单元）与 3.7×–14× 代码量缩减；(c) 实机墙钟性能追平/超越 llama.cpp/GGML 与 KleidiAI；(d) 往返律抓住 GGML `q8_1` 真实生产 Bug。
- **我方真实差异化增量**：(a) **上游“精度综合 + 静态依赖类型认证”层**：Reinking 回答“给定手工选好的格式，如何生成高速单 GEMM 内核”，而我方回答“给定整张多算子 DAG（Transformer/MoE/HPC）和端到端误差预算 $\varepsilon$，**自动综合每张量的最优片深 $S_v$** 并静态证明无溢出与端到端误差界”；(b) **真·纯整数跨块确定性**：全链路无 FP 尺度/累加器（Q32 `int64` 组排列无关精确累加 Thm 4.3 + 纯整数全局 $2^{-16}$ `SiLU`/`Softmax` + 精确 dyadic `Add`/`MoE`），彻底消除 Reinking 中 CPU vs Metal 语义漂移与浮点树重排误差；(c) **编译器内置双预言机机器可核查证书**（零 `log2` 有向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ + SHA-256），而非手推公式+采样测试。

### (9) 对我方 PLDI 稿与方向 A 编译栈的具体启示
1. **极度互补的“上下游双层架构”定位（PLDI 稿必引用、必精准定界！）**：Reinking 2026 实质上是**底层格式编解码与单核调度后端**（representation + schedule layer），而 `BitPlane-Type` 是**上层全图依赖精度类型、误差综合与纯整数零溢出认证前端**（precision-type + synthesis + certification layer）。在 PLDI 2027 稿的 Related Work 中必须把 Reinking 2026 作为最重要的 PL 近邻正面引用并清晰划界：Reinking 显式声明“不做精度选择、不做误差界静态检查、不做全图、保留浮点块间累加”，而这四点恰恰是 `BitPlane-Type` 的核心贡献。
2. **对方向 A 纯整数编译栈的直接工程蓝图**：方向 A 的多片 INT4 内核（1–4 slice × `TC/SM/SM_CLIP` × `E5M3/E8M0` × Q32 `int64` × CUDA/Triton/Arm/x86 布局）极易重蹈 GGML 组合爆炸覆辙！方向 A 编译器后端完全可以吸收 Reinking 2026 的三大核心原语：
   - **可组合 BitPlane Codec**（将多片分解、位平面打包、行交错布局写成单源 `Compose`，保证离线打包器与在线核内解包器天生一致）；
   - **`hoist_invariants` + `Field` 位域外提 + `change_type` 区间守卫**（把我方 `BitPlane-Type` 认证的 $W_{\mathrm{acc}}^\star$ / $\omega_{\mathrm{nib}}$ / Q32 宽度直接作为后端 `change_type` 的强类型前提，免去后端二次区间猜解，直接生成真·纯整数无回绕机器码！）；
   - **往返律（Def. 3.1）属性测试**：直接用来自动审计我方所有多片打包/解包与 Q32 重排内核的 bit-exact 一致性。
3. **对 PLDI 稿自身的最大警醒**：2026–2027 的 PLDI 评审胃口会被 Reinking 2026 这种“347 个实机高速内核”的标杆大幅拉高！若我方 `BitPlane-Type` 投稿时依然**完全没有代码生成后端**（0 个可运行 C++/CUDA/Triton 发射内核、0 组实机时间对比），极易被 Systems/PL 审稿人以“toy Python model without real backend lowering”拒稿。即便只补一个**轻量但真实可编译运行的后端发射器**（例如由 `SoundnessCertificate` 自动发射 C++/CUDA 或调用我方 `allint4` 既有纯整数内核跑出真实墙钟对比），论文档次将质变！

---

## 6. 全维度横向对比总表（6 列：我方 `BitPlane-Type` vs. 5 篇近邻论文）

| 对比维度 | **我方 `BitPlane-Type`** (PLDI 2027 稿 + 代码) | **Aster** (Lohar et al., TECS/EMSOFT 2023) | **QEBVerif** (Zhang et al., CAV 2023) | **A2Q** (Colbert et al., ICCV 2023) | **A2Q+** (Colbert et al., arXiv 2024) | **User-Schedulable Approx.** (Reinking, arXiv 2026) |
|---|---|---|---|---|---|---|
| **核心任务定位** | 静态依赖类型检查 + 混合片深误差综合 + 零溢出认证 | 混合定点精度综合 + FPGA HLS 代码生成 | 全量化 NN 相对 FP DNN 的局部误差界验证 | 零溢出低比特累加器 QAT 训练 | 改进零溢出低比特累加器 QAT（零居中+EP-init） | 可组合量化编解码器 + 用户可调度多靶内核代码生成 |
| **目标计算范围** | 多算子静态形状 DAG（Transformer / MoE / HPC 抽象图） | 全连接前馈 MLP 回归控制器 | 全连接前馈 ReLU 分类 MLP（局部 $\ell_\infty$ 球） | 单层 Conv/Linear（全网统一位宽 CNN/超分） | 单层 Conv/Linear（全网统一位宽 CNN/超分） | 单线性代数算子（`vec_dot` / GEMV / GEMM） |
| **数值格式与尺度** | Radix-16 多片 $S\in\{1..4\}$；3 无孔码本（`TC/SM/SM_CLIP`）× 5 尺度（`EXACT/TIGHT/FP32_UP/E5M3/E8M0`） | 传统全局定点 $\langle Q, \pi \rangle$（截断舍入，无块尺度） | 均匀对称定点 $\langle \tau, Q, F \rangle$（最近舍入+clamp，隐藏层强制无符号） | 对称权重 $M$-bit（逐通道浮点尺度 $2^d$）+ 激活 $N$-bit（FINN 阈值吸收尺度） | 同 A2Q，增加通道权重零居中与向零舍入 | **31 种工业格式**（27 GGML 含 K-quants/IQ/MXFP4/NVFP4/三进制 + 2 KleidiAI + f16/bf16） |
| **非线性算子支持** | `ReLU`/`id` 精确；全局纯整数 `SiLU`（Q24→Q16, $\le 1.20\times 10^{-5}$）与向量 `Softmax`（$N\le 128$, Q28→Q16, $\le 9.30\times 10^{-6}$）；`GELU/tanh/sigmoid` 契约 | 仅 `ReLU` & `Linear` | 仅 `ReLU`（vs QNN `clamp(0, C_h^{ub})`） | 依赖 FINN 单调激活阈值表（仅 ReLU 类） | 同 A2Q（仅 ReLU 类 CNN/超分） | **无**（明确不含 Attention/Norm/RoPE/激活） |
| **端到端误差界** | **有（编译期自动推断+双预言机核验）**：包络归一化 $\|\hat{Y}-Y\|_\infty \le \varepsilon M_{\mathrm{out}}$（非关系范数传播） | **有（MILP 约束）**：绝对最坏误差 $\epsilon_n \le \epsilon_{\mathrm{target}}$（行 $\ell_1$ 放大） | **有（可靠且完备验证）**：局部球内预测类 logit 绝对差 $<\epsilon$（DeepPoly 符号差分 + MILP） | **无**（仅测试集经验 Accuracy / PSNR） | **无**（仅测试集经验 Accuracy / PSNR） | **仅手推单核界 + 采样测试**（Prop. M.1 / Lemma M.4，**编译器不检查**） |
| **累加器零溢出建模** | **极强**：单块紧界 $W^\star=\lfloor\log_2 K\rfloor+w_X+w_W$（Thm 4.1）+ 任意半字节序精/充界（Prop 4.2）+ 组排列 Q32 `int64` 充要界（Thm 4.3）+ 尺度对齐 Add/MoE | **较弱**：MILP 范围约束保最终输出无溢出，SOPC **允许中间部分和补码回绕** | **无**（假定内部点积无溢出） | **强（单层）**：数据类型界 Eq. (8)（等价我方 Thm 4.1）+ **权重 $\ell_1$ 界 Eq. (11,15)** 保任意部分和无溢出 | **极强（单层）**：零居中 Prop. 3.1/3.2 界 $\|q\|_1 \le (2^P-2)/(2^N-1)$，较 A2Q 扩 2×–4× 预算 | **中等（块内）**：`change_type` 由 Halide 区间分析静态证明块内 `int32` 无溢出；**块间退回 FP32/FP16** |
| **混合精度自动综合** | **有**：合法域 + 反单调松弛下界 + 小图精确 BnB（$|V|\le 6$）+ 大图贪心（15 变量 Q32 紧预算可出 `HEURISTIC_UNKNOWN`）+ 稀疏边际最优剪枝 | **有**：层统一位宽 + 二进制指示变量精确线性化 MILP（SCIP 求解 $\le 0.15$s）+ SOPC 回填 | **无**（纯验证器） | **无**（全网统一位宽网格搜索 160 配置） | **无**（全网统一位宽网格搜索 640 配置） | **无**（格式与计算精度全靠用户手工指定） |
| **实现可靠性 / 信任基（TCB）** | **全组最强**：零 `log2` 有向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ 双预言机复核 + SHA-256 防篡改 JSON 证书（独立验证器） | 信任 SCIP 7.0.3 扩展精度（容差 `1e-15`），无独立证书复核 | **最弱之一**：工具本身用 **FP32** 实现 + 信任 Gurobi 浮点 MILP 与 Big-$M$，无证书 | PyTorch FP32 QAT 模拟，无独立整数静态核查器 | PyTorch FP32 QAT 模拟，无独立整数静态核查器 | 编译期信任 Halide 简化器/区间分析；往返律对 11 格式穷举 + 3,118 项测试 + 601/601 变异测试 |
| **是否生成可运行硬件代码 / 实测加速** | **否（最大短板）**：仅 Python 参考解释器与 slice-MAC/bit 建模估算，**0 真实硬件代码/实机延迟** | **是**：生成 C++ `ap_fixed` 代码并跑通 Xilinx Vivado HLS 综合（实测机器周期） | **否**：纯 Python 验证器 | **部分**：集成 Brevitas+FINN 生成 FPGA 架构，报告 FINN LUT 估算（无实机延迟） | **否**：仅 PyTorch 模拟训练精度与稀疏率评估 | **是（全组最强）**：生成 **347 个原生 CPU/GPU 内核**（Arm Neon, Apple Metal, x86 AVX-512 VNNI/AMX），实机墙钟对标 GGML/KleidiAI |
| **代表性实验规模与硬数字** | 200,974 码点穷举 + 105,918 随机/ULP 测试 **0 违例**（抓 5,788 溢出、524/918 ULP 反转）；5 抽象 DAG 编译 2.9–855 ms，建模 MAC 降 1.00–5.33×，W-Bit 省至 58.3%；稀疏行省 1.31–1.97× vs 最优均匀 | 18 真实控制器（60–44.5k 参数）；15/18 可行（3 个因范围 $10^9$ 失败）；Unicycle 27 vs 178 cycles（-84.8%），49.9s vs Daisy 2.77h；AC8 端到端 3.8h 且 HLS 超时 | ACAS Xu（45 网）+ MNIST（P1–P5 至 3.96M 参数）；DRA 证 60.19%，DRA+MILP+Diff 证 **88.59%**（1h/任务上限）；P5 Sym-DRA 271–580s，大区域 0 证出 | CIFAR-10（MobileNetV1, ResNet18）+ BSD300（ESPCN, U-Net）；相对 32b 累加器平均省最高 **2.3× FPGA LUT**，保 **99.2%** 浮点精度，诱导 **92%** 非结构化稀疏 | 同 A2Q + **ImageNet-1K ResNet18/34/50**（W4A4）；ResNet50 在 **12-bit 零溢出累加器**达 **72.0% Top-1**（较 A2Q +17.0%，84.4% 稀疏），14-bit 达 75.7% | Llama-3-8B 投影（4096/14336）；代码少 **3.7×**（x86 移植少 **14×**）；M3 Max 91.0% 追平 format-specific（中位 **1.13×**），99.3% 胜 blocked-dot（GEMM **2.36×**）；x86 83.5% 达标（AMX prefill **1.27×**）；抓出 GGML `q8_1` 块和 Bug |
| **相对我方的不可替代优势** | — | 真实权重 + Vivado HLS 周期实测 + 0.15s 全局 MILP | 局部球符号差分紧度 + 完备反例 + 鲁棒性验证 | 权重 $\ell_1$ 压缩累加器 + 开源 Brevitas/FINN 集成 | 零居中 4× $\ell_1$ 放大 + ImageNet ResNet50 12b 实证 | 31 工业格式 + 347 真实跨平台高速内核 + 编解码往返律 |
| **我方相对其的不可替代增量** | — | 多片块缩放不惧大范围 + Transformer/MoE/纯整数激活 + 无回绕 Q32 + $\mathbb{Q}/\mathbb{Z}$ 证书 | 混合精度自动综合 + 全局包络 + 累加器零溢出 + 堵住 FP32 验证器漏洞 | 免重训 PTQ 综合 + 端到端误差证明 + 多片半字节/Q32 + 全 DAG | 免重训 PTQ 综合 + 端到端误差证明 + 多片半字节/Q32 + 全 DAG | 全图混合精度自动综合 + 编译期静态误差证明 + 全链路纯整数 Q32 确定性 + $\mathbb{Q}/\mathbb{Z}$ 证书 |

---

## 7. 总结：对 PLDI 2027 稿与方向 A 编译栈的行动优先级建议

按影响力从高到低排序，5 篇近邻精读直接导出 4 条高信噪比行动项：
1. **【P0 — 修代码自审 Bug】** 立刻修复 `precision_type_checker.py` 中 `prune_and_assign_outward` 与 `prune_and_assign_marginal_optimal` 对 `ScaleDiscipline.E5M3_DYADIC` 静默落入 `c_exact = 0` 的可靠性漏洞，并补充回归测试 + 更新顶部 docstring。
2. **【P0 — PLDI 稿 Related Work 与核心定位】** 必须正面引用并精准对标 **Reinking 2026 (`2611.17526`)**，把全栈清晰切分为**“上层 `BitPlane-Type`（DAG 依赖精度类型 + 自动混合片深综合 + 纯整数 Q32/半字节零溢出 + 双预言机 $\mathbb{Q}/\mathbb{Z}$ 证书）”**与**“下层 Reinking/Halide（单核编解码器 + 寄存器瓦片调度）”**；同时在 Theorem 4.1 处持续诚实锚定 A2Q Eq. (8)，避免原创性归属争议。
3. **【P1 — 补齐我方两大核心短板（MILP 综合 + 真实权重/真实内核桥接）】**
   - **借 Aster 的指示变量线性化**：为 `BitPlane-Type` 增加轻量 exact ILP/MILP 后端（4 片深离散空间极小），消除 Table 4 中 15 变量 Q32 Transformer 上的 `HEURISTIC_UNKNOWN`；
   - **借 Reinking 2026 / Aster 的实机闭合思路**：从 `SoundnessCertificate` 实际下发可执行纯整数内核（哪怕先接通我方 `allint4` 已有 CUDA/C++ 多片 Q32 内核在 1–2 个真实权重层或小型真实模型上实测误差与延迟），打破“纯抽象建模、零代码生成”的评审靶心。
4. **【P2 — 吸收 A2Q/A2Q+ 的 $\ell_1$ 与零居中收紧到方向 A】** 在类型检查器中允许已知编译期整数权重行 $\ell_1$ 范数收紧累加器位宽（统一 A2Q Eq. 11），并在方向 A 训练侧探索针对大 $K$ 层的通道零居中（A2Q+ Prop 3.1/3.2）以压低累加器位宽需求。
