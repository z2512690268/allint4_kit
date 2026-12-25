# Family 4a 深度精读与硬核对照审计报告（PL 舍入误差类型系统与实数编译器线）

> **审计对象**：Claim B.2（依赖精度类型系统 — `BitPlane-Type`）与 PL 舍入误差类型系统 / 实数编译器线 5 篇核心近邻文献。  
> **审计原则**：零幻觉、零吹捧、实事求是。报告中所有定理编号、公式、表格数值、页码及代码行号均直接核验自 `read_file(..., ContentLayers=["page_text"])` 读到的原文与我方源码。

---

## 0. 已读材料与页数核验清单

### 0.1 五篇近邻文献 PDF 精读覆盖核验

| # | 文件名 | 标题 / 作者 / 版本 | 实际总页数 | 已读页范围 | 覆盖状态 |
|---|---|---|---|---|---|
| 1 | [2405.04612.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2405.04612.pdf) | *Numerical Fuzz: A Type System for Rounding Error Analysis* ($\Lambda_{\mathrm{num}}$), Ariel E. Kellison & Justin Hsu (PLDI 2024; arXiv:2405.04612v2, 8 Apr 2025) | **40 页** | **pp. 1–40** | **100% 全文逐页精读** |
| 2 | [2501.14550.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2501.14550.pdf) | *Bean: A Language for Backward Error Analysis*, Ariel E. Kellison, Laura Zielinski, David Bindel & Justin Hsu (arXiv:2501.14550v2, 24 Oct 2025) | **59 页**（正文+文献 pp. 1–25，附录 A–G pp. 25–59） | **pp. 1–59** | **100% 全文逐页精读** |
| 3 | [2501.14598.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2501.14598.pdf) | *Type-Based Approaches to Rounding Error Analysis*（博士论文）, Ariel Eileen Kellison (Cornell PhD Thesis; arXiv:2501.14598v2, 27 Jan 2025) | **150 页**（前页+Ch.1–5+参考文献+附录 A–B） | **PDF pp. 1–26, 45–63, 93–101**（覆盖摘要、致谢、完整目录、Ch.1 导论、Ch.2 背景、Ch.3.1/3.6–3.9、Ch.4.6–4.8、Ch.5 全文总结） | **目录+导论+增量章节+综合对比/结论精读**（重合章节精确映射见 §3） |
| 4 | [1410.0198.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/1410.0198.pdf) | *Towards a Compiler for Reals*（Rosa）, Eva Darulova & Viktor Kuncak (ACM TOPLAS 2017; arXiv:1410.0198v3, 11 Mar 2016) | **24 页** | **pp. 1–24** | **100% 全文逐页精读** |
| 5 | [1707.02118.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/1707.02118.pdf) | *Sound Mixed-Precision Optimization with Rewriting*（工具名为 **Anton**，系 Daisy 混合精度与重写后端的前身论文）, Eva Darulova, Einar Horn & Saksham Sharma (arXiv:1707.02118v1, 7 Jul 2017) | **11 页** | **pp. 1–11** | **100% 全文逐页精读** |

> **注（版本/命名核验）**：文件 `1707.02118.pdf` 在此 arXiv v1 预印本中将工具命名为 **Anton**（后续整合进 Daisy 工具框架，Darulova et al., TACAS 2018 / EMSOFT 2018），报告中均按原文精确标注为 **Anton（Daisy 前身）**，避免张冠李戴。

### 0.2 我方基线文稿与代码核验

- **PLDI 稿件**：[main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/13_PLDI2027_PrecisionTypes/paper/main.tex)（全文 763 行，109,833 字节，**100% 读完**）。
  - 核心形式化：7 条静态类型规则（Fig. 2：`T-Leaf`, `T-MatMul-OpNorm`, `T-Add`, `T-Scale`, `T-Act`, `T-Requant`, `T-MoE`）、5 种缩放纪律（Table 1：$\ScExact, \ScPow, \ScEF, \ScFP, \ScTight$）、3 种无空洞 Radix-16 编码（$\EncTC, \EncSM, \EncSMC$）、`BP<...>` vs `Acc<...>` 互斥状态、4 个主要理论结果（Lemma 3.2 双线性常数 $58/49$、Theorem 4.1 单片累加器精确位宽 $W_{\mathrm{acc}}^\star=\lfloor\log_2 K\rfloor+w_X+w_W$、Proposition 4.2 nibble 顺序/对角线位宽、Theorem 4.3 多片组排列 Q32 `int64` 精确性、Theorem 4.4 零-`log2` 定向舍入单调性与端到端类型可靠性、Theorem 4.5 $\tau^*$ 有理区间 $<10^{-21}$）。
- **核心实现代码**：[precision_type_checker.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/precision_type_checker.py)（全文 3,506 行，**100% 读完**）。
  - **高信噪比代码自审 Bug（Dogfooding 发现，必须在修稿前修复）**：
    1. **严重实现漏分支**：在 `prune_and_assign_outward`（[precision_type_checker.py#L1188-L1197](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/precision_type_checker.py#L1188-L1197)）和 `prune_and_assign_marginal_optimal`（[precision_type_checker.py#L1295-L1304](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/precision_type_checker.py#L1295-L1304)）中，`if/elif` 仅处理了 `TIGHT_REAL`、`FP32_UP`、`E8M0_POW2`，未处理 `ScaleDiscipline.E5M3_DYADIC`，导致其落入 `else: c_exact = Fraction(0)`，静默把 E5M3 当成零量化误差！
    2. **模块文档与枚举不一致**：文件顶部 docstring（L18）仍写“four scale disciplines”，而枚举 `ScaleDiscipline`（L382–388）实际包含 5 种（多了 `E5M3_DYADIC`）。

---

## 1. 论文 1：`2405.04612.pdf` — Numerical Fuzz ($\Lambda_{\mathrm{num}}$, PLDI 2024)

**元信息**：Ariel E. Kellison & Justin Hsu (Cornell), *Numerical Fuzz: A Type System for Rounding Error Analysis*, PLDI 2024 / arXiv:2405.04612v2 (40 页，全文已读)。

### (1) 语言/类型系统/IR 设计
- **核心语言**：基于 Fuzz（Reed & Pierce 2010）的高阶、按值调用（CBV）线性 $\lambda$-演算 $\Lambda_{\mathrm{num}}$，无递归类型、无一般递归（Fig. 1, p. 7）。采用细粒度的 A-normal/显式 `let` 序列化风格（term 构造与消去均限制在 value 上）。
- **类型构造子**：$\sigma, \tau ::= \text{unit} \mid \text{num} \mid \sigma \times \tau \mid \sigma \otimes \tau \mid \sigma + \tau \mid \sigma \multimap \tau \mid {!}_s \sigma \mid M_u \sigma$（p. 7）。
  - **敏感度（分级余效应）**：上下文绑定 $x :_s \sigma$ 与类型 ${!}_s \sigma$，等级 $s \in \mathbb{R}_{\ge 0} \cup \{\infty\}$（预序半环 $S$），表示函数对变量 $x$ 的 $s$-Lipschitz 敏感度。
  - **舍入误差（分级单子效应）**：$M_u \sigma$（$u \in \mathbb{R}_{\ge 0} \cup \{\infty\}$，预序幺半群 $R$）表示最多产生 $u$ 舍入误差的计算。
  - **核心交互规则（Fig. 2, p. 8）**：
    - `(Ret)`：$\Gamma \vdash v : \sigma \implies \Gamma \vdash \text{ret } v : M_0 \sigma$；
    - `(Rnd)`：$\Gamma \vdash v : \text{num} \implies \Gamma \vdash \text{rnd } v : M_\varepsilon \text{num}$；
    - `(M E)`（核心误差组合律）：若 $\Gamma \vdash v : M_u \sigma$ 且 $\Theta, x :_s \sigma \vdash e : M_v \tau$，则 $s * \Gamma + \Theta \vdash \text{let-bind}(v, x.e) : M_{s \cdot u + v} \tau$。这用类型规则形式化了“下游敏感度 $s$ 放大上游舍入误差 $u$，再叠加下游自身局部误差 $v$”。
    - `(+ E)` 要求条件分支保护变量敏感度 $s > 0$（不能为 0），以在和类型距离为 $\infty$ 的度量语义下保持可靠（p. 9, p. 36）。
- **参数化签名**：语言对数字集合 $R$、度量 $d_R$、单步误差常数 $\varepsilon$ 及基础原语签名 $\Sigma$ 参数化；第 5 节实例化为 $\mathbb{R}_{>0}$ + 相对精度度量（RP），给出 `add : (num × num) ⊸ num`（使用 max 度量的笛卡尔积 $\times$）、`mul, div : (num ⊗ num) ⊸ num`（使用和度量的张量积 $\otimes$）、`sqrt : ![0.5]num ⊸ num`（Fig. 5, p. 22）。

### (2) 语义与可靠性证明
- **三层语义架构（§3.3 & §4, pp. 10–22）**：
  1. **强规范化 / 终止性（Theorem 3.5, p. 10）**：用归纳定义在单子嵌套深度 $k$ 上的逻辑关系 $\mathcal{R}_\tau / \mathcal{VR}^k_{M_u\tau}$（Fig. 4, p. 11）证明良类型闭项必终止（Lemma 3.9–3.10）。
  2. **范畴指称语义（§4.1–4.3, pp. 12–20）**：在扩展伪度量空间与非扩张映射构成的对称幺半闭范畴 $\mathbf{Met}$ 中解释类型与推导：
     - $!_s$ 解释为 $\mathbf{Met}$ 上的 $S$-分级指数余单子 $D_s(A, d_A) = (A, s \cdot d_A)$（Def. 4.2）；
     - $M_u$ 解释为本文首创的 **邻域单子（Neighborhood Monad）** $T_u(A, d_A)$：载体为 $\{(a, b) \in A \times A \mid d_A(a, b) \le u\}$，度量只取第一分量（理想值）$d_{T_u A}((a, b), (a', b')) = d_A(a, a')$（Def. 4.3, p. 14），满足分级强单子（Lemma 4.5, Def. 4.6）与分级分配律 $\lambda_{s,u}: D_s(T_u A) \to T_{s\cdot u}(D_s A)$（Lemma 4.7, p. 15–16）。
  3. **操作语义配对与误差可靠性（§4.4, pp. 20–22）**：定义理想操作语义 $\mapsto_{\mathrm{id}}$（`rnd v ↦ ret v`）和浮点操作语义 $\mapsto_{\mathrm{fp}}$（`rnd v ↦ ret ρ(v)`），在 $\mathbf{Set}$ 中构造对应的指称语义（Def. 4.17），证明保存性（Lemma 4.15, 4.18）与配对引理 $U\llbracket e \rrbracket = \langle \llparenthesis e \rrparenthesis_{\mathrm{id}}, \llparenthesis e \rrparenthesis_{\mathrm{fp}} \rangle$（Lemma 4.19），最终推得 **Corollary 4.20 (Error Soundness)**：$\cdot \vdash e : M_u \text{num}$ 则 $e \mapsto^*_{\mathrm{id}} \text{ret } v$ 且 $e \mapsto^*_{\mathrm{fp}} \text{ret } v_{\mathrm{fp}}$ 满足 $d_{\llbracket\text{num}\rrbracket}(\llbracket v \rrbracket, \llbracket v_{\mathrm{fp}} \rrbracket) \le u$。
- **是否机械化**：**否，全为手写（pen-and-paper）证明**（Kellison 博士论文 §3.9 p. 57 明确确认尚无 Coq 机械化）。
- **算法可靠性**：§6.1 给出自底向上的敏感度/误差推断算法（Fig. 10, p. 26）与子类型容许性（Theorem 6.2），并证明 **Theorem 6.3 (Algorithmic Soundness)**（p. 27），但**未证明算法完备性**。

### (3) 支持的算术模型
- **算术目标**：仅 **IEEE-754 浮点**（原型实例化为 `binary64`）。无定点、无整数累加器、无位平面切片、无缩放因子模型。
- **前向 vs 后向误差**：仅**前向误差**。核心实例化使用 Olver (1978) 相对精度度量 $\mathrm{RP}(x, \tilde{x}) = |\ln(x/\tilde{x})|$（Def. 2.2, p. 5），通过 $\delta = e^\alpha - 1 \le \alpha/(1-\alpha)$ 转换为相对误差（Eq. 8）。
- **苛刻的模型限制（§6.2.1, p. 28）**：
  - 仅支持 `+`, `*`, `/`, `sqrt`；**不支持减法 `-` 与超越函数**；
  - 所有常量和变量必须**严格为正实数 $\mathbb{R}_{>0}$**；
  - 舍入模式在 RP 实例中固定为**向 $+\infty$ 舍入（round towards $+\infty$）**（才能使 $\mathrm{RP}(x, \rho(x)) \le u = 2^{-52}$）。
- **溢出/下溢与扩展舍入处理（§7, pp. 31–35）**：
  - 第 5–6 节基础模型假设**无溢出、无下溢**。
  - §7.1 引入**异常邻域单子 $T_u^*$**（结合 `Maybe` 单子加入异常值 $\diamond$ 与语法 `err`），证明 **Corollary 7.5**（p. 32）：程序要么无异常且满足距离 $\le u$，要么在 FP 语义下求值到 `err`。**注意：这是部分正确性（conditional soundness），而非静态证明零溢出！**
  - §7.2 仅在语义层（无语法/实现）探讨了幂集单子（非确定舍入，Theorem 7.6）、状态单子（寄存器状态相关舍入，Theorem 7.7）和分布单子（随机舍入期望误差，Theorem 7.8）。

### (4) 自动综合/推断/优化机制
- **仅做误差上界推断，不做精度综合或优化**：基于 DFuzz/Azevedo de Amorim et al. (2014) 的自底向上敏感度与单子等级推断算法（Fig. 10, p. 26），在单次遍历 AST 中完成类型检查与等级推断，无需 SMT 或全局优化器。
- **不支持自动选择混合精度或代码重写**（博士论文 §3.9 明确将混合精度作为未来工作）。

### (5) 证书与可信计算基 TCB
- **无独立可验证证书输出**：仅由 OCaml 类型检查器输出推断的敏感度与误差等级。
- **TCB 构成**：OCaml 实现的推断算法 + 类型规则手写证明 + 基础原语非扩张性与舍入公理 + **未作定向舍入防护的浮点数运算**（沿用 OCaml 标准浮点，论文未对类型检查器内部的等级浮点计算做定向舍入或有理数防护）。

### (6) 实验规模与实测结果（§6.2, pp. 28–30）
- **硬件**：1.4 GHz MacBook, 8 GB RAM。
- **覆盖率限制**：FPBench 共 129 个唯一基准中，因不支持减法、超越函数、负数与循环，仅能评估 **13 个**（p. 28）。
- **小基准（Table 3, p. 29，17 个基准，2–40 ops）**：与 FPTaylor、Gappa（输入区间 `[0.1, 1000]`）对比相对误差（`binary64`, 向 $+\infty$ 舍入，$u=2^{-52}$）：
  - 紧度：$\Lambda_{\mathrm{num}}$ 相对紧度比（相对 FPTaylor/Gappa 较紧者）为 **1.0×–2.0×**（例如 `test02_sum8`, `i4`, `Horner2/5/10/20` 为 1.0× 匹配 Gappa；`x_by_xy` FPTaylor 失败而 $\Lambda_{\mathrm{num}}$ 给出 $4.44{\times}10^{-16}$；`Horner20` FPTaylor 爆炸至 $2.53{\times}10^{43}$，$\Lambda_{\mathrm{num}}$ 为 $4.44{\times}10^{-15}$）。
  - 耗时：$\Lambda_{\mathrm{num}}$ **2–8 ms**，比 Gappa（34 ms–2.25 s）和 FPTaylor（3.24–109.42 s）快 1–4 个数量级。
- **大基准（Table 4, p. 30，100–4,177,920 ops，与 Satire 及 Higham 理论界对比）**：
  - `Horner100` (200 ops): $2.22{\times}10^{-14}$（匹配 Std），0.04 s；
  - `SerialSum` (1,023 ops): $2.27{\times}10^{-13}$（匹配 Std），5 s（Satire 5,407 s）；
  - `MatrixMultiply64` (520,192 ops): $2.82{\times}10^{-14}$（Std $1.42{\times}10^{-14}$，仅松 2×），**10 s**（Satire 65 s）；
  - `MatrixMultiply128` (4,177,920 ops): $5.66{\times}10^{-14}$（Std $2.84{\times}10^{-14}$），**1,080 s（18 分钟）**（Satire 763 s）。
- **条件分支基准（Table 5, p. 30，4 个基准）**：`PythagoreanSum`, `HammarlingDistance`, `squareRoot3`, `squareRoot3Invalid`，均耗时 **2 ms**，但**仅当理想与浮点走同一分支时可靠**（§5.1, p. 25）。

### (7) 双方各自的硬短板
- **Numerical Fuzz 的硬短板**：
  1. 无法处理负数与减法（致命限制，连标准矩阵乘法含负权重或残差相减都无法进入 RP 实例）；
  2. 不证明零溢出/零下溢（仅 `Maybe` 条件可靠）；
  3. 仅支持固定单一浮点精度与向 $+\infty$ 舍入，不做混合精度综合；
  4. 标量级展开导致 $128\times 128$ 矩阵乘耗时 18 分钟，无法扩展至 LLM/MoE 维度（$K=4096\text{--}14336$）；
  5. 无 Coq 机械化、无证书输出、无检查器自身的定向舍入/有理数防护。
- **我方 `BitPlane-Type` 相比 Numerical Fuzz 的硬短板**：
  1. **语言表达力弱得多**：我方不是通用高阶函数式语言，没有 $\lambda$-抽象、高阶组合子（如 `fold`）、代数数据类型（和/积类型）、条件分支或模块级抽象，仅是静态形状的无环张量 DAG IR；
  2. **无范畴指称语义与通用元理论框架**：我方的可靠性证明是针对 7 个固定张量算子的结构归纳，而非抽象到任意度量空间与非扩张原语的范畴语义（`Met` + 邻域单子）；
  3. **相对误差语义更弱**：$\Lambda_{\mathrm{num}}$ 证明的是对所有 $\mathbb{R}_{>0}$ 输入成立的真正逐点相对误差界（无需用户提供输入范围）；我方证明的是依赖用户静态包络 $M$ 的**包络归一化误差（envelope-normalized error）** $\|\hat{Y}-Y\|_\infty \le \varepsilon M_{\mathrm{out}}$，发生相消时不是逐点相对误差。

### (8) 逐维硬核对照（真正重叠 vs 真正增量）
- **真正重叠**：两者都以“静态类型系统记录并组合定量舍入误差界”为核心范式，均采用组合式前向误差传播、均提供手写操作语义对应与可靠性定理，均未使用 Coq 机械化。
- **我方真正增量**：
  1. **纯整数多片位平面硬件模型**：从抽象单精度 IEEE-754 实数转向多片 Radix-16 整数编码（$\EncTC/\EncSM/\EncSMC$）、`BP` 存储态 vs `Acc` 累加器态类型隔离、5 种块共享缩放纪律（含 E5M3/E8M0/EXACT 共享可表示性 `RepExact` 与 `RequantDomOK`）；
  2. **真正的静态零溢出与归约顺序认证**：不仅追踪误差，还静态证明单片累加器紧位宽（$W_{\mathrm{acc}}^\star$）、任意 nibble-pair 顺序、对角线位宽、缩放对齐加法位宽以及组排列不变的 Q32 `int64` 零溢出；
  3. **自动混合精度综合与张量级扩展**：从“只检查固定精度的标量 AST”跨越到“Q32 感知、反单调松弛分支定界 + 边际最优稀疏剪枝”的自动位宽综合，并在 3–855 ms 内处理 LLM/MoE 张量级 DAG；
  4. **双预言机检查器与防篡改证书**：以零-`log2` 定向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ 双重放消除检查器自身的浮点 ULP 反转风险，并导出 SHA-256 证书。

### (9) 对我方 PLDI 稿定位与修稿的具体建议
- 在 Related Work 中，必须精准刻画与 $\Lambda_{\mathrm{num}}$ 的根本差异：**不要泛泛地说“NumFuzz 只做 FP”**，而应精准指出三点互补定位：(a) $\Lambda_{\mathrm{num}}$ 是高阶、范围无关的浮点前向相对精度类型系统（$\mathbb{R}_{>0}$、无减法、仅做类型检查、溢出为 `Maybe` 异常）；(b) `BitPlane-Type` 是针对有符号整数张量 DAG 的位平面精度综合与静态零溢出认证器（含减法/负数、包络归一化误差、硬件存储/累加态与 Q32 约束）；(c) 明确承认我方缺乏高阶函数与通用范畴语义，将其列为未来将 `BitPlane-Type` 嵌入带范围依赖类型（如 DFuzz / $\Lambda_{\mathrm{num}}$ 扩展）的方向。

---

## 2. 论文 2：`2501.14550.pdf` — Bean: A Language for Backward Error Analysis

**元信息**：Ariel E. Kellison, Laura Zielinski, David Bindel & Justin Hsu (Cornell / Imperial), *Bean: A Language for Backward Error Analysis*, arXiv:2501.14550v2, 24 Oct 2025 (59 页，含附录 A–G，全文已读)。

### (1) 语言/类型系统/IR 设计
- **核心语言**：一阶双向风格函数式语言 **Bean**（无高阶函数、无循环/递归、无变长数组/矩阵原语，矩阵用嵌套二元组表示，§3 & §4, pp. 7–14）。
- **双上下文严格线性 + 分级余效应类型系统（Fig. 2–3, pp. 8–9）**：
  - 判断形式：$\Phi \mid \Gamma \vdash e : \tau$，其中 $\Phi$ 为**离散（不可扰动、可任意复制）**上下文（类型 $\alpha ::= m(\sigma)$），$\Gamma$ 为**严格线性（可分配后向误差、禁止复制）**上下文（绑定 $x :_r \sigma$，等级 $r \in (\mathbb{R}_{\ge 0}, +, 0)$）。
  - **关键机制（严格线性，禁止收缩 contraction）**：$\Gamma, \Delta$ 必须定义域不相交（p. 8），因为同一变量若在两个子表达式中被赋予不同后向扰动 $\delta_2 \ne \delta_3$，无法合并成单个一致的扰动输入 $\tilde{x}$（§2.2.3, p. 7）。仅离散类型 $m(\sigma)$ 可通过 `!e`（`Disc` 规则）提升并在 `dlet` 中复制。
  - **上下文平移算子 $r + \Gamma$**：`(Let)`、`(⊗ E_σ)`、`(+ E)` 将下游消费变量 $x$ 的后向误差 $r$ 通过平移 $r + \Gamma$ 推回上游线性变量（Fig. 3, p. 9）。
  - **算术原语规则（参数化于 $\varepsilon = u/(1-u)$）**：
    - `(Add, Sub)`：双线性操作数各分摊 $\varepsilon$；
    - `(Mul)`：双线性操作数各分摊 $\varepsilon/2$；
    - `(Div)`：返回 `num + unit`（显式捕获除零），双操作数各分摊 $\varepsilon/2$；
    - `(DMul)`：第一操作数为离散 $z:m(\text{num})$（零误差，可复用），将全部 $\varepsilon$ 推到第二线性操作数 $x$，从而支持矩阵-向量乘和 Horner 方案中复用向量/变量 $z$！
  - **已知不完备性（Remark 1, p. 7）**：例如后向稳定的 $f(x,y) = x\cdot y + y$ 因 $y$ 被复用且无法仅把误差推给 $x$ 而被 Bean 拒绝。

### (2) 语义与可靠性证明
- **核心语义创新：后向误差透镜范畴 $\mathbf{Bel}$（§6.1 & Appendix A–C, pp. 19–43）**：
  - **对象**：松弛距离空间（slack distance space）$(X, d_X, r_X)$，要求自距离 $d_X(x,x) \le r_X$（不要求 $d_X$ 满足三角不等式或对称性，Def. 6.1 & A.1）。
  - **态射（Backward Error Lens）**：三元组 $(f, \tilde{f}, b)$，包含理想前向映射 $f$、近似浮点映射 $\tilde{f}$ 和**构造性后向见证映射** $b: X \times Y \to X$，对所有 $d_Y(\tilde{f}(x), y) < \infty$ 满足：
    - Property 1：$d_X(x, b(x, y)) - r_X \le d_Y(\tilde{f}(x), y) - r_Y$；
    - Property 2：$f(b(x, y)) = y$。
  - **范畴结构**：$\mathbf{Bel}$ 是对称幺半范畴（无笛卡尔积、无一般对角映射，见 Appendix B.2 p. 27），带余积（B.4）、**平移型分级余单子** $D_r(X, d_X, r_X) = (X, d_X, r_X + r)$（B.5，注意无分级收缩态射）以及离散子范畴 $\mathbf{Del}$ 与离散单子 $M$（B.6，允许离散收缩 Lemma B.2）。
  - **原语透镜构造（Appendix C, pp. 38–43）**：为 `add`, `sub`, `mul`, `div`, `dmul` 显式构造解析后向函数 $b$（如 $b_{\mathrm{add}}((x_1, x_2), x_3) = (x_3 x_1/(x_1+x_2), x_3 x_2/(x_1+x_2))$；$b_{\mathrm{mul}}$ 用 $\sqrt{x_3/(x_1 x_2)}$）并逐一验证 Property 1 & 2。
- **操作语义与可靠性证明（§6.2 & Appendix D–F, pp. 20–21, 43–54）**：
  - 通过擦除等级和离散标记投影到中间语言 $\Lambda_S$，给出理想/近似大步操作语义 $\Downarrow_{\mathrm{id}}, \Downarrow_{\mathrm{ap}}$（Fig. 6, p. 45），证明强规范化（Theorem D.4）、语义可靠性（Theorem D.5）、计算充分性（Theorem D.6）和遗忘函子配对引理（Lemma D.7），最终证得 **Theorem 3.1 / 6.1 (Backward Error Soundness)**：若近似求值到 $v$，则存在扰动线性输入 $\tilde{k}_j$ 使理想求值亦得 $v$，离散输入不变（$\tilde{p}_i = p_i$），且 $d(\tilde{k}_j, k_j) \le r_j$。
- **类型检查算法正确性（§5.1 & Appendix G, pp. 15, 54–59）**：证明了自底向上推断算法的 **Algorithmic Soundness (Theorem 5.1)** 与 **Algorithmic Completeness (Theorem 5.2)**（强于 NumFuzz）。
- **是否机械化**：**否，全为手写证明**。

### (3) 支持的算术模型
- **算术目标**：仅 **IEEE-754 浮点**（实验用 `binary64`，RN 模式 $u=2^{-53}$，代理对比时用 $u=2^{-52}$）。
- **误差模型**：Olver 指数模型 $\mathrm{fl}(x \circ y) = (x \circ y)e^\delta, |\delta| \le \varepsilon = u/(1-u)$（Eq. 4, p. 4）配合相对精度度量 RP（Eq. 5），支持 `+`, `-`, `*`, `/`（**比 NumFuzz 多了减法 `-` 与除零捕获**，因为后向误差分析对减法天然友好——即便发生灾难性相消，后向误差仍仅 $\varepsilon$！）。
- **前向 vs 后向**：纯**组件级相对后向误差（componentwise relative backward error）**。对条件分支也能给后向误差界（Remark 2, p. 15），因为条件分支的不稳定性属于条件数问题。
- **溢出/下溢**：**完全假设无溢出、无下溢**（p. 4 Eq. 3–4），无异常单子、无位宽/范围检查。

### (4) 自动综合/推断/优化机制
- **仅做最紧后向误差等级推断**：OCaml 自底向上算法（Fig. 7, p. 55），给定无等级骨架 $\Phi \mid \Gamma^\bullet$ 自动推导出最紧每变量后向误差界 $\Gamma$。
- **不做精度综合、位宽分配或程序优化**。

### (5) 证书与可信计算基 TCB
- **无独立证书**：仅输出 OCaml 推断结果。
- **TCB 隐忧**：p. 15 明确说明：“The implementation computes rounding error bounds using OCaml's `Float` module, which follows the IEEE 754 standard with double-precision (64-bit) numbers; the default rounding mode is **round-to-nearest, ties-to-even**.” 即检查器内部的等级加法本身**未用定向舍入或精确有理数**，存在极小但理论非零的舍入方向漏洞。

### (6) 实验规模与实测结果（§5.2, pp. 15–18）
- **硬件**：Apple M3 MacBook Pro, 16 GB RAM。
- **与理论最坏后向界对比（Table 1, p. 16，`binary64` RN $u=2^{-53}$）**：
  - `DotProd` (N=20..500, 39..999 ops): 推断界 $2.22{\times}10^{-15}\text{--}5.55{\times}10^{-14}$，**精确匹配 Higham 文献界**，耗时 **0.004–30 s**；
  - `Horner` (N=20..500, 40..1000 ops): $4.44{\times}10^{-15}\text{--}1.11{\times}10^{-13}$（精确匹配），耗时 **0.002–10 s**；
  - `PolyVal` (N=10..100, 65..5150 ops): $1.22{\times}10^{-15}\text{--}1.12{\times}10^{-14}$（精确匹配），耗时 **0.004–200 s**；
  - `MatVecMul` ($5\times 5$ 至 $50\times 50$, 45..4950 ops): $5.55{\times}10^{-16}\text{--}5.55{\times}10^{-15}$（精确匹配），耗时 **0.003–1,000 s（16.7 分钟！）**；
  - `Sum` (N=50..1000, 49..999 ops): $5.44{\times}10^{-15}\text{--}1.11{\times}10^{-13}$（精确匹配），耗时 **0.008–30 s**。
- **与动态优化工具 Fu et al. (OOPSLA 2015) 对比（Table 2, p. 16）**：`cos`/`sin` 泰勒展开（`[0.0001, 0.01]`），Bean 耗时 **1 ms**（Fu et al. 1280–1310 ms），`cos` 界 $1.33{\times}10^{-15}$ 远紧于动态估计 $5.43{\times}10^{-9}$，`sin` 为 $1.44{\times}10^{-15}$ vs $1.10{\times}10^{-16}$。
- **通过条件数 $\kappa_{\mathrm{rel}}=1$ 代理对比前向工具（Table 3, p. 17，$u=2^{-52}$）**：在 `Sum(500)`, `DotProd(500)`, `Horner(500)`, `PolyVal(100)` 上与 NumFuzz、Gappa **精确一致到前两位有效数字**。

### (7) 双方各自的硬短板
- **Bean 的硬短板**：
  1. 严格线性过于严苛，连简单后向稳定程序（如 $xy+y$）和需要多处复用同一激活/权重的神经网络残差图（residual skip connection + attention）都难以表达；
  2. 一阶且无向量/矩阵/循环语言结构，导致 $50\times 50$ 矩阵-向量乘即需 1,000 秒，且正文宣称“scales linearly”与 Table 1 数据矛盾（`DotProd` 100→500 ops 增 5×，耗时 0.3s→30s 增 **100×**，实为二次方级开销！）；
  3. 仅覆盖单精度浮点后向误差，**完全无溢出检查、无整数位宽/定点模型、无混合精度综合、无检查器定向舍入防护**；
  4. 后向误差不能直接回答部署硬需求：“输出张量相对参考结果的误差是否在 $\varepsilon$ 内、int64 累加器是否溢出？”。
- **我方 `BitPlane-Type` 相比 Bean 的硬短板**：
  1. **只分析前向误差，无法区分病态问题（条件数大）与不稳定算法**；
  2. **无条件分支与除零和类型**，且缺少像 $\mathbf{Bel}$ 透镜范畴那样深刻、普适的 PL 语义抽象；
  3. 我方合成算法在大图（15 自由变量 + 耦合 Q32 约束）上不完备（会返回 `HEURISTIC_UNKNOWN`），而 Bean 的类型推断算法证明了完整的 Soundness & Completeness。

### (8) 逐维硬核对照（真正重叠 vs 真正增量）
- **真正重叠**：极少——仅共享“用静态类型规则形式化数值误差传播并自动检查”的宏观 PL 路线。
- **真正差异与我方增量**：
  - 误差方向正交（Bean = 浮点后向稳定性；我方 = 整数位平面前向精度 + 零溢出）；
  - 语言层面 Bean 解决“线性资源禁止复制以组合后向误差”，我方解决“打包位平面 `BP` 与宽累加器 `Acc` 状态分离、缩放对齐与 Q32 整数溢出”；
  - 工程扩展性上我方采用张量算子级包络，在 <1 秒内编译 $4096\times 14336$ 级 Transformer/MoE 图，而非标量级 1,000 秒跑 $50\times 50$ 矩阵乘。

### (9) 对我方 PLDI 稿定位与修稿的具体建议
- **必补引用！** 我方当前 [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/13_PLDI2027_PrecisionTypes/paper/main.tex) 完全未引用 Bean（2025），而 PLDI 审稿人极大概率来自 Kellison/Hsu/Darulova 圈子。务必在 Related Work 中将 Bean 与 NumFuzz 并列讨论，说明：NumFuzz 解决浮点高阶前向相对精度、Bean 解决浮点严格线性后向稳定性，二者均假设无溢出且面向标量级浮点；`BitPlane-Type` 互补地解决多片纯整数张量程序的前向包络误差综合与静态零溢出认证。

---

## 3. 论文 3：`2501.14598.pdf` — Kellison 博士论文 (*Type-Based Approaches to Rounding Error Analysis*)

**元信息**：Ariel Eileen Kellison (Cornell University), PhD Dissertation, arXiv:2501.14598v2, 27 Jan 2025 (**150 页**)。  
**已读范围**：PDF pp. 1–26（摘要、致谢、目录、Ch.1 导论、Ch.2 背景、Ch.3.1）、PDF pp. 45–63（Ch.3.6–3.9）、PDF pp. 93–101（Ch.4.6–4.8、Ch.5 全文总结）。

### 3.0 与 `2405.04612.pdf`（NumFuzz）及 `2501.14550.pdf`（Bean）的精确重合与增量映射
- **高度重合部分**：
  - **Ch.3（论文 pp. 20–57, PDF pp. 26–63）+ Appendix A（pp. 107–114）** $\approx$ `2405.04612.pdf` §1–6, §8–9。注意：`2405.04612v2` 新增的 **§7（邻域单子的异常/非确定/状态/随机舍入扩展）并不在本博士论文 Ch.3 中**。
  - **Ch.4（论文 pp. 58–92, PDF pp. 64–98）+ Appendix B（pp. 115–144）** $\approx$ `2501.14550.pdf` 全文（致谢明确说明 Laura Zielinski 负责 Appendix B.7 算法实现）。
- **超出前两篇论文的独特增量内容**：
  1. **Ch.1 统一视角与高阶精度契约动机（PDF pp. 7–14）**：以 `exp2 : f64 ⊸ M[1.11e-16]f64` 传入高阶函数 `foo(accurate_exp2 : f64 → M[2.17e-19]f64)` 报类型错误为例，系统阐述“误差即类型（effects = forward error, coeffects = sensitivity / backward error）”的统一设计哲学。
  2. **Ch.2 统一数学基础（PDF pp. 15–25）**：统一呈现 IEEE-754（含 binary16/32/64/128）、标准模型与 Olver 替代模型、预序幺半群/半环、分级单子（Katsumata 2014）与分级余单子（6 个自然变换与 20+ 公理）的完整范畴论前置。
  3. **Ch.3.6 额外教学与高阶示例（PDF pp. 46–51）**：详尽对比 `add : (num & num) ⊸ num` 与 `add' : (num ⊗ num) ⊸ num` 的完整类型推导树差异（`fun1 : M[2u]num` vs `fun2 : M[3u]num`），并新增高阶折叠函数 `fold3` 实现 Horner 方案（p. 45）。
  4. **Ch.3.9 明确列出的五大未解开放问题（PDF pp. 62–63）**：(i) 轻量级依赖类型（parametric in input length $N$，如 DFuzz）+ 有界循环；(ii) 概率舍入；(iii) **混合精度计算**（明确指出 `letM x = rnd32 3.0 in rnd64 x` 在当前 `MLet` 规则下会错误地重复计入无损升精度误差，需要分级单子变换器）；(iv) ULP / Ziv / Pryce 矩阵误差度量与矩阵类型；(v) **Coq 机械化**（明确指出“据我们所知，目前尚无任何像 NumFuzz 这样的敏感度类型系统在证明辅助器中实现机械化”）。
  5. **Ch.4.7 对 NumFuzz 与 Bean 的显式深层语义对比（PDF pp. 96–97）**：明确驳斥“Bean 只是 NumFuzz 的后向变体”，指出三大本质不同：(a) NumFuzz 靠邻域单子追踪前向误差，Bean 不用任何单子；(b) NumFuzz 的分级余单子**缩放**度量（敏感度），Bean 的分级余单子**平移**度量（后向误差松弛）；(c) $\mathbf{Met}$ 无法承载后向误差，必须构建全新范畴 $\mathbf{Bel}$。

### (1)–(9) 针对博士论文综合视角的 9 维审计摘要
- **(1) 语言/类型系统**：统一了“分级单子（前向局部误差）+ 缩放型分级余单子（前向敏感度）”（NumFuzz）与“平移型分级余单子 + 严格线性双上下文”（Bean）两大类型范式，但两者仍是两个分离语言，**未统一进单一语言**，且均无矩阵/张量一等类型、无混合精度类型、无依赖长度类型。
- **(2) 语义与可靠性证明**：手写范畴指称语义（$\mathbf{Met}$ 与 $\mathbf{Bel}$）+ 操作语义配对引理，**零 Coq/HOL 机械化**（Ch.3.9 p. 57 亲口确认）。
- **(3) 算术模型**：全论文均围绕 IEEE-754 浮点（无溢出/下溢假设）+ Olver RP 度量；无定点、无整数位平面、无缩放因子。
- **(4) 综合/推断/优化**：仅做最紧等级推断（OCaml），无任何精度综合、位宽搜索、剪枝或重写优化。
- **(5) 证书与 TCB**：无证书；TCB 为 OCaml 检查器（普通浮点运算）+ 手写证明。
- **(6) 实验规模与实测结果**：综合 NumFuzz（17 小 + 9 大至 4.18M ops + 4 条件）与 Bean（5 类 NLA 至 5,150 ops + 2 超越函数）；标量展开导致大矩阵耗时达 1,000–1,080 秒。
- **(7) 双方硬短板**：Kellison 博士论文在 Ch.3.9 亲自列出的三大盲区——**矩阵/张量类型、混合精度精度综合、无损/有损精度转换建模**——恰好是 `BitPlane-Type` 的核心主战场！反之，我方在**高阶类型理论、范畴指称语义、前向/后向双视角统一**上远逊于该博士论文。
- **(8) 逐维硬核对照**：真正重叠仅在“类型驱动的静态误差分析”理念；真正增量在于我方将误差类型推进到了**纯整数多片硬件模型、静态零溢出、混合精度自动综合与张量级扩展**，同时直接回应了论文 Ch.3.9 提出的混合精度与矩阵/向量级分析缺口。
- **(9) 修稿定位建议**：引用 Kellison (2025) 博士论文（或同时引用 NumFuzz + Bean）特别有利：可以直接援引 Ch.3.9 中作者自己指出的开放问题（混合精度精度转换、向量/矩阵级误差度量、参数化维度），说明 `BitPlane-Type` 正是在纯整数多片张量域迈出“混合精度综合 + 静态溢出认证 + 张量级扩展”的关键一步；同时诚实回应 Ch.3.9 对机械化的共识——现阶段整个数值类型系统线都尚未完成 Coq 机械化，但我们通过双预言机（定向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$）和独立可重放证书把检查器自身的数值 TCB 压到了比 OCaml `Float` 更低的水平。

---

## 4. 论文 4：`1410.0198.pdf` — Rosa (*Towards a Compiler for Reals*, TOPLAS 2017)

**元信息**：Eva Darulova & Viktor Kuncak (EPFL), *Towards a Compiler for Reals*, ACM TOPLAS 2017 / arXiv:1410.0198v3, 11 Mar 2016 (24 页，全文已读)。

### (1) 语言/类型系统/IR 设计
- **实数规约语言（§2 & Fig. 6, pp. 2–7）**：基于 Scala 函数式子集的非可执行实数规约语言，程序员面向理想类型 `Real` 编程，并用 `require(...)`（输入区间、初始不确定度 `x +/- λ`、任意非线性约束如 `x*x + y*y <= 20.0`）与 `ensuring(res => res +/- ε)` 显式声明误差契约。
- **支持的控制结构**：直线非线性算术（`+, -, *, /, √`）、`val` 不可变绑定、方法调用（内联方法体或后置条件）、条件分支 `if (C) D else D`（支持不连续分段函数）、以及带静态归纳范围的简单尾递归循环 `if (n < const) mName(B, n+1) else args`（Fig. 6, p. 7）。
- **类型定位**：**不是精度类型系统**，而是“实数规约 $\to$ 静态误差分析 $\to$ 单一有限精度数据类型的源码到源码验证编译器（Scala $\to$ Scala）”。

### (2) 语义与可靠性证明
- **核心分离误差框架（§5.2–5.3, pp. 11–13）**：将总绝对误差分解为输入误差传播 + 局部舍入误差：
  $$|f(x) - \tilde{f}(\tilde{x})| \le |f(x) - f(\tilde{x})| + |f(\tilde{x}) - \tilde{f}(\tilde{x})| \le g(|x - \tilde{x}|) + \sigma(\tilde{x})$$
  - 传播系数 $K_i = \sup_{x,\tilde{x}} |\partial f / \partial w_i|$ 由多元中值定理（一阶泰勒展开 / Jacobian 界）严格推导（§5.3, pp. 12–13），用 Z3 辅助范围分析求上界；
  - 局部舍入误差 $\sigma(\tilde{x})$ 用仿射算术（Affine Arithmetic）沿 AST 传播。
- **循环封闭形式定理（§6.1–6.2, pp. 17–19）**：对变量范围归纳有界（由用户同时提供实数范围 `[a,b]` 与实际有限精度范围 `[c,d]`，**Rosa 不证明范围的归纳保持性**，p. 17 & 19！）的循环，用数学归纳法证明 $k$ 步总误差满足 $|f^k(x) - \tilde{f}^k(\tilde{x})| \le K^k \lambda + \sum_{i=0}^{k-1} K^i \sigma$，并在 $(I-K)^{-1}$ 存在时用精确有理数 Gauss-Jordan 求闭式界（计算时间与迭代次数 $k$ 无关）。
- **不连续条件分支定理（§7.1–7.2, pp. 20–21）**：对每对可行路径 $(f_1, f_2)$，用三角不等式分离出 $|f_1(x) - \tilde{f}_2(\tilde{x})| \le |f_1(x)-f_1(\tilde{x})| + |f_1(\tilde{x})-f_2(\tilde{x})| + |f_2(\tilde{x})-\tilde{f}_2(\tilde{x})|$，并构造边界邻域约束 $e_1+\delta_1 < e_2+\delta_2 \land e_1 \ge e_2$ 交由 Z3 收紧范围。
- **是否机械化**：**否**（纸面数学推导，无 Coq/HOL 机械化，无机器可检证书）。

### (3) 支持的算术模型
- **浮点与定点统一支持（§3.1, p. 8）**：
  - **IEEE-754 浮点**：单精度（Float）、双精度（Double）、软件双倍双精度（DoubleDouble）与四倍双精度（QuadDouble）；仅支持 RN 模式；**将溢出、次正规数（subnormal/underflow）、除零、负开方全部作为静态错误报告**（p. 8 & 11）。
  - **定点算术**：8/16/32 位统一位宽有符号定点（遵循 Anta et al. 2010 语义，自动在编译期确定每个中间节点的隐式小数点位置并生成 `<<`/`>>` 位移代码，使用 Scala 64 位 `Long` 模拟中间乘法，Fig. 3, p. 4；不支持开方）。
- **误差指标**：核心计算**最坏绝对误差**；仅当输出范围不包含 0 时顺带派生相对误差（p. 8）。
- **无张量/位平面/块缩放**：每个方法仅选一种**统一标量精度**，不支持混合精度、多片 Radix-16 位平面或共享指数块缩放。

### (4) 自动综合/推断/优化机制
- **范围分析（§4.2, Fig. 7, pp. 9–10）**：区间算术初值 + Z3 `nlsat` 非线性实数 SMT 求解器二分收紧上下界（启发式优化：默认每 10 个算术操作调用一次 Z3，p. 10）。
- **统一精度选择（§2, pp. 2–3）**：按用户给定偏好顺序（默认 8b/16b/32b fixed $\to$ Float $\to$ Double $\to$ DD $\to$ QD）线性遍历，返回第一个满足 `ensuring` 后置条件的统一数据类型并生成可执行 Scala 代码（含运行时 `require` 范围检查）。
- **不支持混合精度分配或代数重写**。

### (5) 证书与可信计算基 TCB
- **内部算术可靠**：Scala 实现内部全部采用基于 Java `BigInteger` 的**精确有理数**（§5.5, p. 14），避免分析器自身舍入误差。
- **无独立证书输出**；**TCB 较大**：必须信任 **Z3 非线性 `nlsat` 求解器**、仿射/符号求导/代码生成实现以及用户声明的循环归纳范围假设。

### (6) 实验规模与实测结果（§5.7, §6.4, §7.3, pp. 15–22）
- **硬件**：3.5 GHz Intel i7, 16 GB RAM, Z3 (Dec 2014 unstable)。
- **直线非线性基准（Table I, p. 16，双精度浮点，7 个核心内核含重构/输入误差/非线性约束三组）**：
  - 仅舍入误差（15 个变体）：总耗时 **209 s**（去掉最难的 `jet` 95s/77s 后为 **37 s**），对比 Fluctuat 15 s / Fluctuat(subdiv) 27 s / FPTaylor 109 s；精度与 FPTaylor 接近（`jet` 除外：Rosa $4.91{\times}10^{-9}$ vs FPTaylor $1.17{\times}10^{-11}$）。
  - 含输入误差 $10^{-11}$（7 个变体）：总耗时 **98 s**（去 `jet` 22 s），与 FPTaylor 精度几乎一致（如 `turbine1` 均 $4.61{\times}10^{-10}$，`sine` 均 $1.00{\times}10^{-11}$）。
  - 含非线性输入约束 $x^2+y^2+z^2<c$（12 个变体）：总耗时 **229 s**，远快于 FPTaylor（2,577 s，且 `jet(re)` 超时/失败）。
- **循环基准（Table II, p. 20，`pendulum` 50–1000 步、`mean` 100–4000 步、`nbody` 50–100 步）**：`pendulum` 耗时恒定 **8 s**（与 $k$ 无关！Fluctuat 在 $k\ge 100$ 发散至 $\infty$）；`nbody` 耗时 **776–794 s**（约 13 分钟）。
- **不连续条件分支基准（Table III, p. 22，20 个基准）**：耗时 **1–46 s**，误差界比 Fluctuat 紧 1–16 个数量级（如 `cubicSpline`: $1.25{\times}10^{-15}$ vs $12.00$；`styblinski`: $4.81{\times}10^{-8}$ vs $121.16$）。

### (7) 双方各自的硬短板
- **Rosa 的硬短板**：
  1. 仅支持**统一标量精度**，不支持混合精度；
  2. 依赖重型非线性 SMT 求解器（Z3 `nlsat`），10–30 个标量操作即可耗时 1–95 秒（`nbody` 近 800 秒），完全无法直接用于数百万至数十亿 MAC 的张量收缩程序；
  3. 循环范围归纳性由用户假设而不静态验证；无独立证书；不支持多片位平面、块共享缩放（E5M3/E8M0）或归约顺序敏感的累加器位宽认证。
- **我方 `BitPlane-Type` 相比 Rosa 的硬短板**：
  1. **不支持任意非线性表达式相关性追踪**（我方采用无相关性的算子范数包络 $(M, L_1)$，无仿射噪声符号与 SMT 约束收紧，无法利用如 $x^2+y^2 < c$ 的非线性前置条件）；
  2. **不支持一般循环（闭式归纳界）与不连续条件分支（路径分叉误差）**；
  3. **不生成可执行目标代码（Scala/C/CUDA）**，仅输出精度计划与 JSON 证书（而 Rosa 生成完整带位对齐移位的定点 Scala 代码！）。

### (8) 逐维硬核对照（真正重叠 vs 真正增量）
- **真正重叠**：两者都接受用户给定的静态输入范围/包络与误差预算，内部均使用精确有理数消除分析器舍入误差，均静态检查溢出（Rosa 报定点/浮点溢出错误，我方静态认证累加器/Q32 位宽），均面向定/整数移位对齐代码。
- **我方真正增量**：
  1. **混合多片位平面自动综合**（逐张量分配 $S \in \{1..4\}$ 而非全局统一位宽）+ 稀疏行边际最优剪枝；
  2. **多片 Radix-16 与块共享缩放硬件语义**：精确建模 3 种无空洞码本、5 种块缩放纪律、nibble 顺序放大与 Q32 组排列不变 `int64` 精确性；
  3. **零 SMT、毫秒级张量扩展 + 独立防篡改证书**：不信任 Z3，双预言机自检并导出可独立重放的 SHA-256 证书。

### (9) 对我方 PLDI 稿定位与修稿的具体建议
- 在与 Rosa 对比时，应坦诚指出“Rosa 通过 Z3 + 仿射算术在标量非线性控制核（含循环与不连续分支）上获得极紧界并生成可执行定点代码，但 SMT 范围求解限制其仅适用于小规模标量统一精度；`BitPlane-Type` 面向大规模线性代数/神经网络张量 DAG，用可组合的算子范数包络与类型化 `BP`/`Acc` 规则换取了毫秒级混合精度综合与无 SMT 证书。”

---

## 5. 论文 5：`1707.02118.pdf` — Anton / Daisy 前身 (*Sound Mixed-Precision Optimization with Rewriting*)

**元信息**：Eva Darulova (MPI-SWS), Einar Horn (UIUC) & Saksham Sharma (IIT Kanpur), *Sound Mixed-Precision Optimization with Rewriting*, arXiv:1707.02118v1, 7 Jul 2017 (11 页，全文已读；工具名为 **Anton**，后续整合进 Daisy 框架)。

### (1) 语言/类型系统/IR 设计
- **输入前端**：沿用 Rosa 风格的实数规约语言（`require` 给出输入区间，`ensuring` 给出最坏绝对舍入误差界；无额外输入噪声，无条件分支，无循环，§2–3, pp. 2–4）。
- **中间表示（IR）与变换（§2 Step 2, p. 3）**：将重写后的算术表达式做两步规范化——常量绑定到新变量、整体转为**三地址码（three-address form）**——使每个常量和每次算术运算对应唯一可调优精度的标量变量。
- **无静态类型系统**：与 Rosa 一样，属于“静态数据流误差分析 + 搜索驱动的混合精度编译优化器”，支持输出带显式类型转换（cast）和定点移位的 Scala / C 代码。

### (2) 语义与可靠性证明
- **误差分析基础（§3.3 & §5.2.1, pp. 4, 6）**：将 Rosa 的统一精度数据流误差分析扩展到混合精度：
  - 实数值范围在重写后只需计算一次并缓存（Step 3），因为不同有限精度不影响理想实数值范围；
  - 混合精度运算采用“按操作数与结果中最高精度执行”的语义（如 `x:f32, y:f32, z:f64` 的 `z = x+y` 解释为 `x.toDouble + y.toDouble`，§5.2.2 p. 6）；
  - 用仿射算术追踪舍入误差并显式计入向下类型转换（down-casting）引入的舍入误差；
  - 静态检测 NaN、无穷大与纯次正规数区间并报错（§3.1, p. 4）。
- **是否机械化 / 正式证明**：**本文无形式化定理与机械化证明**，可靠性直接诉诸 Rosa 的抽象误差边界与实数恒等重写保语义性。

### (3) 支持的算术模型
- **浮点与定点**：
  - **IEEE-754 浮点**：单精度（32b, $\epsilon_m=2^{-24}$）、双精度（64b, $2^{-53}$）、软件四倍精度（128b, $2^{-113}$），RN 模式；
  - **定点算术**：16 位、32 位有符号定点数（遵循 Anta et al. 2010，**采用截断 truncation 舍入**，§3.2 p. 4）。注意：第 6 节实验**仅评估了浮点**，未评估定点（称定点依赖专用硬件留作未来工作，p. 7）。
- **误差指标**：仅**最坏绝对误差**（明确批评相对误差在范围跨零时无定义，p. 4）。
- **不支持多片位平面、块共享缩放、累加器归约顺序或 Q32 约束**。

### (4) 自动综合/推断/优化机制（本文核心技术贡献！）
- **两阶段解耦优化（§2, §4, §5, pp. 3–7）**：
  1. **阶段 1：遗传算法表达式重写（§4, pp. 4–5）**：
     - 种群大小 30，迭代 30 轮，锦标赛选择（无交叉操作），突变规则结合 Darulova et al. (2013) 与 Herbie 的实数恒等式；
     - 适应度函数用“区间算术范围 + 仿射算术误差”（为求快不用 Z3）在统一双精度下评估（经验验证统一双精度在 ~80% 浮点 / 69% 定点混合配置下是好代理，§4.2.2 p. 5）；
     - 性能约束：返回算术操作数**不增加**且最坏误差最小的重写表达式（§4.2.1）。
  2. **阶段 2：基于 Delta-Debugging 的可靠混合精度调优（§5, pp. 5–7）**：
     - 范围分析阶段仅运行一次（用 IA + Z3 精确求所有中间实数范围并缓存）；
     - 借鉴 Precimonious 的 **Delta-Debugging** 算法，按程序出现顺序排列变量（减少相邻变量间的类型转换 cast），从最高精度开始二分尝试降精度，逐层从（Quad, Double）再到（Double, Single）；
     - **静态启发式代价模型（§5.2.3, pp. 6–7）**：对比了 4 种静态代价函数（Simple 1/2/4、Benchmarked 单算子实测延迟、OpCount 字典序、AbsErrors），在 42 组随机分配的成对排序准确率实验上：含 Quad（32–128b）时 Simple 最高（82.04%），不含 Quad（32–64b）时 Benchmarked 最高（64.16%），故采用双阶段代价策略。

### (5) 证书与可信计算基 TCB
- **内部算术**：Scala 精确有理数实现（p. 7），避免分析器自身舍入误差。
- **无独立机器可检证书**（§7 p. 10 提到可作为正交后处理接 Coq/HOL Light，即后来的 FloVer）。
- **TCB**：信任重写规则集合的实数等价性 + Z3 SMT 求解器（可选但默认用于 Step 3）+ 仿射误差分析器 + 代码生成器。

### (6) 实验规模与实测结果（§6, Tables 1–2, pp. 7–9）
- **硬件**：Intel Xeon 3.30 GHz, 32 GB RAM；Scala 2.11.6 + `@strictfp` + Scalameter 实测（每变体 100,000 次随机输入执行，取 5 次均值）。
- **基准规模（Table 1, p. 8）**：15 个标准控制/科学标量核（**7–36 ops, 1–14 vars**）+ 4 个展开基准（**44–73 ops, 3–28 vars**）。每个基准设 9 档误差预算（`F, F0.5, F0.1, F0.01, D, D0.5, D0.1, D0.01, Q`）。
- **编译/优化耗时（Table 1, p. 8，9 档汇总端到端时间）**：
  - `Anton-mixed`（仅混合精度）：**28 s – 8 m 20 s**（对比 FPTuner **3 m 47 s – 15 h 36 m 59 s**，快 6×–118×）；
  - `Anton-full`（重写 + 混合精度）：**36 s – 13 m 57 s**（如 `kepler2 (2x)` 73 ops 需 9m 40s，FPTuner 需 15h 36m 59s）。
- **实测运行加速（Table 2, p. 9，对比满足预算的最小统一精度，JVM 实测执行时间比值，越小越好）**：
  - 仅混合精度：最高提速 **45%**（`bspline2 F0.5` = 0.55；整体均值 0.89–1.01）；
  - 仅重写：最高提速 **17%**（常规），在重写使双精度足以替代四倍精度时高达 **93%**（`traincar D0.5` = 0.07）；
  - 联合优化（`Anton-full`）：最高提速 **54%**（`sine (3x) D0.5` = 0.46，不含降级到统一双精度时的 93%），且在更多基准上优于单一技术，但也存在个别变体变慢（如 `sine D0.5` = 1.26，因静态代价函数与 JVM 实际 cast 开销存在偏差）。

### (7) 双方各自的硬短板
- **Anton（Daisy 前身）的硬短板**：
  1. 仅支持直线标量表达式（最大仅 73 ops），且仅调优耗时已达数十秒至 14 分钟，**无法扩展到张量/神经网络图**；
  2. 虽宣称支持定点，但**无任何定点实验**，且定点仅限隐式固定小数点的单字长截断算术，不支持多片位平面、块共享缩放（E5M3/E8M0）或累加器零溢出/归约顺序认证；
  3. 仅做启发式 Delta-Debugging（无最优性保证，小图也不做精确全局分支定界），且静态代价模型在 32–64b 区间对真实性能的排序准确率仅 64.16%；
  4. 无形式化类型系统、无可靠性证明、无独立证书。
- **我方 `BitPlane-Type` 相比 Anton/Daisy 的硬短板**：
  1. **缺乏真实代码生成与端到端实机延迟评测**！Anton 生成真正的 Scala/C 代码并用 `@strictfp` + Scalameter 测真实加速（甚至诚实暴露了 cast 开销导致的个别 1.16×–1.26× 减速）；我方目前只报告抽象建模的 INT4 slice-MAC 缩减与权重 bit 节省，未计入 `Requant`、缩放因子与稀疏元数据在真实硬件上的延迟开销；
  2. **无等价代数重写阶段**（无法像 Anton 那样通过重排求和/乘加顺序来降低中间误差界，进而解锁更低精度）。

### (8) 逐维硬核对照（真正重叠 vs 真正增量）
- **真正重叠**：两者都解决“给定最坏误差预算，自动搜索可靠混合精度分配以最小化计算代价”这一核心编译综合问题，且内部均采用精确有理数消除分析器自身误差。
- **我方真正增量**：
  1. **问题域与硬件契约质变**：从标量浮点（32/64/128b）转向多片 Radix-16 纯整数张量 DAG，显式求解 4 种非单调约束（缩放域下界、激活 Q16 位宽、混合网格对齐粗化、E8M0 指数跳变）以及耦合的 Q32 `int64` 完整性约束；
  2. **小图可证明全局最优（Admissible BnB）+ 稀疏行边际最优（Federgruen-Groenevelt）**：在 Anton 的启发式 Delta-Debugging 之外，我方利用反单调松弛下界 $\eta_{\mathbb{Q}}^{\mathrm{rel}}$ 在小图提供精确分支定界最优解（400/400 零剪枝穷举 100% 吻合），且明确区分 `UNSAT_ABSTRACT` 与 `HEURISTIC_UNKNOWN`；
  3. **张量级吞吐与独立证书**：编译时间快 2–3 个数量级（2.9–855 ms vs 28s–14m），并输出无 SMT 依赖的 SHA-256 独立可重放证书。

### (9) 对我方 PLDI 稿定位与修稿的具体建议
- **必补引用并精准区分**：我方当前只引用了 Daisy 工具论文（TACAS 2018），未引用这份首创“重写+可靠混合精度调优”的核心论文 `1707.02118`（后发表于 EMSOFT/TCAD）。
- **警惕“仅建模 MAC 无实机延迟”的致命审稿攻击**：对比 Anton 的 `@strictfp` + Scalameter 实测，PLDI 审稿人一定会问“你的 slice-MAC 节省是否像 Anton 的混合浮点那样被 `Requant` / 缩放对齐 cast 吞噬？”——修稿时必须至少给出一个**真实纯整数后端/微基准成本校准**（或对 `Worked-MLP-Q32` / 稀疏 SpMV 测出含 `Requant` 与缩放元数据的端到端执行/访存代价），否则只能将论文定位为“静态验证与综合框架”并把硬件延迟明确限缩在范围边界内。

---

## 6. 跨文献综合审计：我方 PLDI 稿的定位风险与修稿行动清单

综合精读全部 5 篇文献（总计 134 页全文 + 博士论文关键 54 页）与我方 `main.tex`（763 行）及 `precision_type_checker.py`（3,506 行），得出 6 条硬核判断与可执行修稿建议：

1. **【最高优先级 — 标题与术语校准】避免被 PLDI PC 攻击“伪依赖类型系统”**：
   - 在 PLDI/POPL 语境中，Numerical Fuzz（$\Lambda_{\mathrm{num}}$）与 Bean 拥有真正的 $\lambda$-演算、高阶函数、线性/分级上下文、子类型与范畴指称语义。
   - 我方目前的 IR 是**静态形状无环 SSA 张量 DAG**，规则中的 $\Gamma$ 仅是拓扑序已检节点的映射表，并无真正的值依赖函数类型 $\Pi(x:\tau_1).\tau_2$ 或变量绑定多态。若仍高调宣称“a static dependent type system”，熟悉 DFuzz / NumFuzz / Bean 的审稿人会直接以“这是带精化属性标注的静态数据流/抽象解释检查器，而非 PL 意义下的依赖类型系统”提出强反对。
   - **建议**：更准确、防弹的定位应是 **“Refinement / Indexed Precision Type System for Multi-Slice Tensor IRs”**（精化/索引精度类型系统），坦率界定目标语言是**一阶无环张量编译器 IR**（类似 MLIR/TVM/XLA 的静态图 IR），而非通用高阶函数式语言——这在 PLDI 编译器赛道反而极其自然且无懈可击。

2. **【最高优先级 — 立刻修复代码真 Bug】修补 `E5M3_DYADIC` 静默零误差漏洞**：
   - 立即修复 [precision_type_checker.py#L1188-L1197](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/precision_type_checker.py#L1188-L1197) 和 [L1295-L1304](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/precision_type_checker.py#L1295-L1304) 中 `E5M3_DYADIC` 落入 `else: c_exact = Fraction(0)` 的严重漏洞（应显式加入 `E5M3_DYADIC` 的精确双线性常数，并对未知枚举 `raise ValueError` 而非静默返回 0！），同时更新顶部 docstring（L18）补齐 5 种缩放纪律，并增加 E5M3 剪枝回归测试。

3. **【高优先级 — 补齐文献引用与精准差异叙事】**：
   - 补充引用 **Bean**（Kellison et al., 2025）、**Kellison 博士论文**（2025）和 **Anton/Daisy 混合精度与重写**（Darulova, Horn & Sharma, 2017/2018）。
   - 用 Kellison 博士论文 §3.9 的自述开放问题作为我方极佳的动机背书：该线作者自己承认现有数值类型系统尚缺**混合精度综合与无损/有损转换建模、向量/矩阵一等类型与大规模可扩展性**，且连检查器内部都只用普通 OCaml `Float`。

4. **【高优先级 — 正确叙事“无 Coq 机械化”的短板与 TCB 优势】**：
   - 精读核验了一个关键事实：**全部 5 篇 PL 顶会/期刊文献本身也全都没有 Coq/HOL4 机械化！**（NumFuzz、Bean、Kellison Thesis、Rosa、Anton 均未机械化主定理；FloVer 是独立后置检查器）。
   - 我方不必过度自卑于暂无 Coq 机械化，而应精确对比 TCB：(a) 相比 NumFuzz/Bean 在 OCaml 中使用无保护 RN `Float` 做等级运算，我方实现了零-`log2` 定向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ 双预言机；(b) 相比 Rosa/Anton 依赖外部 Z3 `nlsat`（且无独立证书），我方零外部依赖并导出可独立重放、抗篡改的 SHA-256 严格 JSON 证书；(c) 诚实承认“证明本身尚未在 Coq/Lean 4 中机械化”是与上述 5 篇共同的未来方向。

5. **【中优先级 — 补强“为何包络归一化误差在量化张量场景下合理”的对比辩护】**：
   - 对比 NumFuzz（只支持 $\mathbb{R}_{>0}$ 逐点相对误差、禁减法）、Bean（只测后向误差、禁变量复制）与 Rosa/Anton（绝对误差、无法处理大维度），我方应显式说明：神经网络与科学计算矩阵收缩普遍包含正负权重与残差相消，逐点相对误差无定义（如 Anton p. 4 与我方 `Worked-MLP-Q32` 所证），而无归一化的绝对误差难跨层设预算；**同时追踪精确绝对误差 $\Delta$ 与包络归一化误差 $\eta = \Delta/M$** 是唯一在含任意符号与相消时仍全局可靠的组合式张量度量。

6. **【中优先级 — 补足代码生成或真实整数执行代价闭环】**：
   - 相比 Rosa/Anton 生成可执行 Scala/C 代码并跑通真实延迟测试，我方目前只有 Python 参考解释器（用于 soundness 抽检）和抽象 MAC/bit 计数。若能补充一个轻量级的 **C/Triton/BitPlane 核代码生成原型或真实 `Requant`+缩放开销微基准**，将彻底堵死 PLDI 系统/编译器审稿人对“仅建模 MAC、未评估 cast/requant 开销”的质疑。

---

## 7. 六列全维度横向对比总表（BitPlane-Type vs 5 篇核心近邻文献）

| 对比维度 | **我方 BitPlane-Type** (PLDI 草稿) | **1. Numerical Fuzz** ($\Lambda_{\mathrm{num}}$, PLDI 2024) | **2. Bean** (arXiv 2025) | **3. Kellison PhD Thesis** (2025) | **4. Rosa** (TOPLAS 2017) | **5. Anton / Daisy 前身** (arXiv 2017) |
|---|---|---|---|---|---|---|
| **定位与前端语言** | 多片纯整数张量 SSA DAG 精化类型检查、综合与认证器（Python 3.9+） | 高阶 CBV 线性 $\lambda$-演算（无循环/递归），错误即类型（OCaml） | 一阶严格线性+双上下文语言，组件级后向误差分析（OCaml） | 统一整合 NumFuzz（Ch.3）与 Bean（Ch.4）的类型化误差分析框架 | 实数规约语言（Scala 子集）$\to$ 统一有限精度验证源码编译器 | 实数规约语言 $\to$ 三地址码重写 + 混合精度优化编译器（Scala/C 输出） |
| **核心类型 / IR 机制** | 互斥态 `BP<...>` vs `Acc<...>`；静态形状、编码、缩放纪律、$E, b_m, \mathrm{dyad}, M, L_1, \Delta, \eta, \omega$；7 条规则（无函数/分支/循环） | 分级指数余单子 $!_s$（敏感度）+ 分级邻域单子 $M_u$（前向局部误差）；支持高阶、和/积类型、`case` | 离散上下文 $\Phi$ + 严格线性上下文 $\Gamma$（禁复制）；平移型分级余单子 $D_r$；支持和/张量积、`case`、`dmul` | 对比统一 graded monad（前向）与 graded comonad（缩放 vs 平移）；Ch.3.9 指明混合精度/依赖长度/矩阵类型缺口 | 非类型系统；`Real` 规约 + `require`/`ensuring`；支持非线性表达式、条件分支、固定范围尾递归循环 | 非类型系统；实数前端 $\to$ 三地址码标量 IR；仅直线算术核（无分支、无循环） |
| **语义与可靠性证明** | 操作解码语义 $\sem{\cdot}$ + 结构归纳端到端可靠性（Thm 4.4）+ 累加器/Q32/$\tau^*$ 证明（Thm 4.1–4.5） | 范畴指称语义（$\mathbf{Met}$ + 邻域单子）+ 逻辑关系终止性 + 理想/FP 操作配对 $\to$ Cor. 4.20 | 范畴指称语义（自创透镜范畴 $\mathbf{Bel}$）+ 中间语言 $\Lambda_S$ 充分性/配对 $\to$ Thm 3.1/6.1 + 算法可靠完备（Thm 5.1–5.2） | 完整呈现 $\mathbf{Met}$ 与 $\mathbf{Bel}$ 两套范畴语义及可靠/终止性证明 | 误差分离（一阶泰勒 Jacobian + 仿射算术）+ 循环闭式归纳定理 + 不连续路径三角分解 | 沿用 Rosa 混合精度仿射误差传播 + 实数恒等重写（无独立形式化证明） |
| **证明机械化** | **否**（手写证明 + 200,974 码点穷举 + 105,918 对抗测试） | **否**（手写证明） | **否**（手写证明） | **否**（Ch.3.9 明确指出该领域尚无机械化） | **否**（手写推导） | **否**（论文称可正交后接 Coq/HOL，即后续 FloVer） |
| **算术模型与符号支持** | **多片 Radix-16 整数**（$S{\in}\{1..4\}$；$\EncTC/\EncSM/\EncSMC$）+ 5 种块缩放（$\ScExact/\ScPow/\ScEF/\ScFP/\ScTight$）+ 全符号/相消 + 全局整数 `SiLU`/`Softmax` | **IEEE-754 浮点**（`binary64`）；**仅 $\mathbb{R}_{>0}$、无减法、仅向 $+\infty$ 舍入**；仅 `+ * / sqrt` | **IEEE-754 浮点**（`binary64` RN）；Olver 指数模型；支持 `+ - * /`（含减法与除零） | 同 NumFuzz & Bean（纯 IEEE-754 浮点 + Olver RP 度量） | **IEEE-754 浮点**（f32/f64/DD/QD, RN）+ **统一字长定点**（8/16/32b，自动移位） | **IEEE-754 浮点**（f32/f64/Quad, RN）+ **混合字长定点**（16/32b 截断；实验仅测浮点） |
| **误差方向与度量** | **前向**；精确绝对误差 $\Delta$ + **包络归一化误差** $\eta=\Delta/M$（相消时仍可靠，非逐点相对误差） | **前向**；Olver 相对精度度量 RP $\to$ **范围无关逐点相对误差** | **后向**；组件级相对后向误差（RP 度量），天然解耦条件数与稳定性 | 分别覆盖前向 RP（Ch.3）与后向 RP（Ch.4） | **前向**；**最坏绝对误差**（范围不含 0 时派生相对误差） | **前向**；**最坏绝对误差**（含 down-cast 误差） |
| **溢出与归约顺序处理** | **静态强制零溢出**：单片紧位宽 $W^\star$、任意 nibble-pair 顺序、对角线位宽、缩放对齐加法、**Q32 组排列不变 `int64`** | 基础假设无溢出；§7.1 `Maybe` 异常单子仅提供**条件可靠**（不静态证零溢出） | **假设无溢出/无下溢**（无范围或溢出检查） | 同 NumFuzz & Bean（未静态证零溢出） | **静态报错**溢出、次正规下溢、除零与负开方；自动算定点位对齐 | **静态报错** NaN、无穷大与纯次正规区间；无归约顺序/累加器位宽理论 |
| **自动综合 / 推断 / 优化** | **混合精度自动综合**：反单调松弛精确下界 $\eta_{\mathbb{Q}}^{\mathrm{rel}}$ + 精确 BnB（小图）+ 贪心升级/降级 + **边际最优稀疏剪枝**；区分 `UNSAT_ABSTRACT` / `HEURISTIC_UNKNOWN` | 仅做**误差上界推断**（自底向上单遍算法）；**无精度综合/重写** | 仅做**最紧后向误差推断**（自底向上，可靠且完备）；**无精度综合/重写** | 同 NumFuzz & Bean（无精度综合或优化） | Z3 `nlsat` 二分范围收紧 + 线性遍历选择**统一精度** + 生成 Scala 代码 | **遗传算法重写**（30×30）+ **Delta-Debugging 混合精度调优** + 静态代价模型 + 生成 Scala/C 代码 |
| **证书与 TCB** | **独立可重放 SHA-256 严格 JSON 证书**；零外部依赖；**零-`log2` 定向 `binary64` + 精确 $\mathbb{Q}/\mathbb{Z}$ 双预言机**（但需修 `E5M3` 剪枝漏分支） | 无证书；TCB 含 OCaml 推断器（普通浮点运算）+ 手写证明 | 无证书；TCB 含 OCaml 推断器（明确使用 RN `Float`，无定向舍入防护）+ 手写证明 | 同 NumFuzz & Bean | 无证书；内部用 `BigInteger` 精确有理数，但 **TCB 依赖 Z3 `nlsat`** + 循环归纳范围假设 | 无证书；内部用精确有理数，**TCB 依赖 Z3** + 重写规则库 + 仿射分析器 |
| **代表性实验规模与耗时** | 5 个抽象 LLM/MoE/HPC 张量 DAG（15–33 节点，表征 $K{\le}14336$ 级收缩）：**2.9–855 ms**（CPU）；建模 MAC 降 1.00×–5.33×，稀疏降 1.31×–1.97×；**无真实硬件延迟实测** | FPBench 仅 13/129 可测；小基准 2–8 ms（1–2× Gappa）；`MatMul64` (520K ops) 10 s；`MatMul128` (4.18M ops) **1,080 s** | 5 类 NLA（至 5,150 ops）精确匹配 Higham 界；`DotProd(500)` 30 s；`MatVecMul(50×50)` **1,000 s**；`sin/cos` 1 ms | 汇总 NumFuzz 与 Bean 实验结果 | 标量核 1–95 s（去 `jet` 22–64 s）；循环 `pendulum` 8 s（与 $k$ 无关）、`nbody` 776–794 s；不连续分支 1–46 s | 19 个标量核（7–73 ops）；调优耗时 **28 s – 13 m 57 s**（快于 FPTuner 6–118×）；JVM 实测提速最高 **54%**（降级均匀双精度达 **93%**） |
| **核心不可替代优势** | 唯一覆盖多片 Radix-16 位平面 + 块共享缩放 + 静态零溢出/Q32 顺序认证 + 毫秒级张量混合精度综合 + 双预言机防篡改证书 | 唯一提供高阶函数、范围无关相对精度前向类型系统与通用范畴语义（含随机/状态/非确定单子扩展） | 唯一提供组合式静态后向误差分析类型系统与 $\mathbf{Bel}$ 透镜语义 | 最完整呈现“效应/余效应类型化误差分析”理论谱系与开放问题地图 | 唯一同时给出非线性约束、循环闭式界、不连续分支界与可执行定点代码生成 | 唯一实现可靠代数重写 + 混合精度联合优化并验证真实运行加速 |
| **核心硬短板** | 仅限无环抽象张量 DAG（无函数/分支/循环）；无真实代码生成与硬件延迟评测；无 Coq 机械化；“依赖类型”命名对 PLDI 偏激进；`E5M3` 剪枝有漏分支 Bug | 禁负数/减法、仅向 $+\infty$ 舍入、不证零溢出、不做混合精度、标量展开慢、无证书 | 严格线性禁复用（拒 $xy+y$）、一阶无矩阵、不证零溢出、实际耗时超线性（$50\times 50$ 需 1000 s）、无定向舍入防护 | 同左两列，且未统一前/后向与混合精度 | 仅统一标量精度、依赖慢速 Z3、不证循环范围归纳性、无证书 | 仅限 $\le 73$ ops 直线标量核、优化耗分钟级、无定点实测、无形式化证明与证书 |
