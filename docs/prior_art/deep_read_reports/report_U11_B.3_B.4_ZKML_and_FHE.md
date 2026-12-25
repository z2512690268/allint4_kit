# 任务单元 U11（B.3 / B.4：Zero-Float ZKML 与 FHE 深度压缩）全维度精读审计报告

- **任务单元**：`U11_B.3_B.4_ZKML_and_FHE`
- **对应主张**：`B.3`（Zero-Float ZKML：R1CS 少 5.38×–6.91×、查表缩 43.5×–820×，对应 S&P 稿 `12_SP2027_ZeroFloatZKML/paper/main.tex`）、`B.4`（FHE 乘法深度 `ct-ct` 28→3 / 总深度 36→8，对应同稿 §5.5）
- **审计基准文档核对**：
  - 我方 S&P 论文原稿：`/Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/12_SP2027_ZeroFloatZKML/paper/main.tex`（已全量通读 667 行 / 91,261 字节）
  - 我方文章文档：`/Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/15_zkml_and_fhe_zero_float.md`（**文件不存在**，如实记录）
  - 总表上下文：`/Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md`（已全量通读 126 行）
- **本单元精读文献清单（7/7 全文精读，0 漏读）**：
  1. `2212.05428`（ezDPS，PETS 2023，36/36 页）
  2. `2402.02675`（Verifiable Evaluations / EZKL，2024，21/21 页）
  3. `2510.21024`（JSTprove，2025，13/13 页）
  4. `2510.06784`（Bionetta，v2 Dec 2025，41/41 页）
  5. `2607.23478`（ATLAS，v2 Aug 2026，19/19 页）
  6. `2607.04819`（Layer-Parallel Inference / SNLP-FHE，v2 Jul 2026，11/11 页）
  7. `2609.12378`（THEMIS：Open-Source End-to-End FHE Llama-3-8B，v3 Oct 2026，13/13 页）

---

## 0. 执行摘要与总表判定修正总览

### 0.1 我方 `main.tex` 真实状态 vs `CLAIMS_VS_PRIOR_ART.md` 现行条目纠偏

通读我方 `12_SP2027_ZeroFloatZKML/paper/main.tex` 后，发现 `CLAIMS_VS_PRIOR_ART.md` 对 B.3 的两条现状描述已经过时/失实，但同时精读 7 篇先驱后又暴露出更尖锐的新问题：

1. **纠偏（旧描述失实之处）**：
   - `CLAIMS_VS_PRIOR_ART.md` 记 B.3 证据为“形式”，且批注 `V` 的理由是“对比浮点模拟电路基线偏弱”。但现版 `main.tex` **并非**拿浮点模拟电路作主力基线，而是构建了经穷举审计的 **Q10 / 固定 Q16 定点 R1CS/Plonkish Transformer + 同等 Tensor-Freivalds 基线**（IEEE-754 软浮点仅作为 Fig. 2a 的参考线），且已实装 **ARM64 C++17 端到端全零知识两阶段 BN254 $\mathbb{G}_1$ Spartan-NIZK + 隐藏 Hyrax 证明器/验证器**（Setting A 测至 $d=64, T=16$，Setting B 含私有 $C_W, C_X$ 及一次性离线权重范围证明，另附 3 种子 98K 2 层语言模型实测）。
2. **新发现的致命碰撞与保留 `P / V`（B.3）、`P / U`（B.4）的硬核理由**：
   - **对 B.3（保持 `P / V`，但全面改写判定理由）**：
     - **核心思想已有密集先驱（`P`）**：4 篇 ZKML 文献全部采用素数域定点算术化；ezDPS（`2212.05428`）已用 Spartan+Hyrax 做 Commit-and-Prove 与随机线性组合（RLC）压缩线性层；JSTprove（`2510.21024`）已用二进尺度 $\alpha=2^s$ 平移商余范围检查；最关键的是 **Bionetta（`2510.06784` §4.2）已明确提出在 BN254 素数域内跨越多次乘法延迟执行二进右移截断（"precision cut" `>> \ell\rho`，只要累积位宽 $k\rho < b-1$）**，其底层算术原理与我方 Shift-Collapse 本质重合。
     - **基线/评测仍存在真实偏弱（新 `V` + `U`）**：(a) 我方端到端密码学计时仅对比自研的、无查表纯比特分解 R1CS 基线，**未与任何外部真实 SOTA zkML 证明器（Bionetta/UltraGroth、EZKL、JSTprove/Expander、zkLLM、zkGPT、DeepProve）同台实测**；更致命的是，我方 UCMC 自身在 $(32,4,64,16)$ 上有 **98.5% 的 R1CS 约束（76,288 / 77,416）消耗在比特分解的残差移位上**，而 Bionetta 的 UltraGroth 已证明用 LogUp 分块查表（$w$-bit limb）可将范围检查约束压到 $O(bL/w + 2^{w+1})$ 并在手机上 13.6 s 跑通 ResNet18；(b) 在 98K 参数 2 层语言模型实测中，UCMC 换取 5.78×–7.41× R1CS 缩减的代价是 **+17.23% 至 +39.90% 的困惑度（PPL）恶化**（仅在 2D 空间 Pareto 支配缩小到 9.3K 的小 Transformer），并非无损压缩。
     - **我方真实窄增量**：面向**因果序列模型**的零非线性 LUT 架构-电路协同设计（带双向 binary64 守护的精确最大余数非负衰减核 Lemma 1 + 块级归纳 Shift-Collapse 与含 $s=0$ 的完整融合残差移位证明 Theorems 2–3 + $O(H(D+T))$ 因果 Tensor-Freivalds Theorem 4 + 零明文求值/零可信设置的透明两阶段 Setting B 协议 Theorem 1）。
   - **对 B.4（维持 `P / U`，并加注严重物理瓶颈警报）**：
     - **纯解析纸面深度，无任何真实密文实测（严重 `U`）**：`main.tex` §5.5 只有纸面乘法深度计数（`ct-ct` 28→3、总层数 36→8、理想自举 71→15）与 1D $\Delta^9 f(119)=1$ BFV/BGV 障碍定理，**零 SEAL/OpenFHE/Phantom-FHE/Desilo-FHE/EasyFHE 密文执行，零打包/旋转/布局转换建模，零密文精度**。
     - **真实 GPU FHE 系统的阿姆达尔定律证伪（直接打脸“深度降 9.3×/自举降 4.7× 即近似端到端提速”的隐含叙事）**：THEMIS（`2609.12378` 表 1/2/9，单卡 H100 366.4 s 跑通全 32 层 Llama-3-8B）和 ATLAS（`2607.23478` 图 2，RTX 4090 跑通 BERT-Base）的实测剖析一致表明，在 GPU CKKS Transformer 中，**线性层（PCMM/CCMM 权重编码、旋转、乘法）与布局转换占总延迟的 59%–76%**；在 THEMIS 的 Llama-3-8B 第 16 层（11.12 s）中，**所有非线性多项式求值加起来不到 1 s（<8%），自举仅占 2.30 s（20.7%）**。而 UCMC 完整保留了全部 7 个线性投影与 $QK^\top, (M\odot S)V, a\odot b$，却要从头重训新架构并承受大幅 PPL 损失，相比之下 ATLAS 与 THEMIS 在**冻结预训练权重的原版 Llama-3-8B**上即实现了近零精度损失（Poly-only $\Delta\text{PPL}=+0.119$）。
     - **同时暴露文献自身硬伤**：精读发现 `2609.12378v3`（THEMIS）竟是**未完稿草稿**（§4.1–§4.6 与 §5.3–§5.4 全文留空，表 10 的真实 FHE 困惑度栏为 `XXX XXX XXX`）；`2607.04819`（SNLP-FHE）同样仅在 PyTorch 下仿真未跑真实 CKKS。

---

## 1. 逐篇九维深度精读与硬核对照

---

### 文献 1：`2212.05428` — ezDPS: An Efficient and Zero-Knowledge Machine Learning Inference Pipeline
- **作者 / 出处 / 精读范围**：Haodi Wang, Thang Hoang（北京师范大学 / Virginia Tech），PETS 2023，全文 36 页（已精读 **1–36 页**，含全部附录 A–F）。

#### (1) 核心问题与适用前提
- 针对 MLaaS 中的**多阶段经典机器学习推理流水线（MLIP）**：数据预处理（离散小波变换 DWT）→ 特征提取（主成分分析 PCA）→ 分类（多类 RBF 核支持向量机 SVM），提供计算完整性证明与**服务端模型参数隐私**（同时支持公开测试集上的零知识准确率证明 **zkPoA**，§4.2.5）。
- **明确前提与边界**：客户端输入 $x$ 为**明文发送**给服务端（不保护客户端数据隐私，§1 Remark）；服务端可为恶意（malicious），客户端为半诚实（semi-honest，§3）；不防御基于预测结果的模型窃取攻击（仅在 Appendix E 讨论正交缓解）和模型投毒/后门攻击（§3）。

#### (2) 数学原理、精确公式/定理与证明深度
- **形式化定义与主定理**：Definition 1（p.6）给出 `zkMLIP` 的完备性、可靠性与零知识性（基于真实/理想模拟器 $\mathcal{S}=(\mathcal{S}_1, \mathcal{S}_2)$ 不可区分）；Theorem 1（p.4）引用 Spartan [61]；Theorem 2（p.17，证明在 Appendix B pp.32–33）在后端 CP-ZKP 安全假设下用两步混合论证（Hybrid 0→1→2）与 Schwartz-Zippel 引理证明 ezDPS 的安全性。
- **核心新 Gadget（§4.1.2, pp.8–10）**：
  - `Exp(y, b, x)`：给定公开底数 $b$ 与秘密指数 $x$，利用二值分解 `Bin(c, x, l)` 与乘法树 $y = \prod_{i=1}^l (b^{2^{i-1}} c[i] + (1-c[i]))$ 证明 $y = b^x$。
  - `GT(a, b)`：构造 $c = 2^l + a - b$，对 $a, b$ 做 $l$-bit 分解、对 $c$ 做 $(l+1)$-bit 分解并约束最高位 $d[l+1]=1$。
  - `Max(y, a)`：利用特征多项式置换检验 `Perm(a, a')`（$\prod (a[i]-r) = \prod (a'[i]-r)$，错误率 $\le C/|\mathbb{F}|$）加 $C-1$ 次 `GT(a'[1], a'[i])`，将传统 $O(C^2)$ 两两比较降至 $O(C)$。
  - `Abs(y', y)`：构造 $c = y + 2^l$，用最高位约束 $(1-d[l+1])(y+y') + d[l+1](y-y') = 0$。
- **核心代数化简**：
  - **DWT 奇偶拆分（Split Technique）+ 随机线性组合（RLC）**（Eq. 4–8, pp.11–12，Appendix A 玩具例与向 zkCNN 步长 $s\ge 2$ 卷积的推广 pp.29–32）：将步长 2 的滑动卷积按奇偶下标拆成两组积之和，并附加边界修正项，把单层 DWT 分解/重构约束从 $O(n)$（精确为 $8n-4$）压缩到 $O(\log n)$（精确为 $8\log_2(2n/k)$，固定递归层数 $m$ 时为 $O(1)$）。
  - **PCA 随机线性组合**（Eq. 11, p.13）：利用验证者随机挑战 $\beta$ 的幂次 $\beta^j$ 合并 $d$ 个内积，$\sum_{j=1}^d \beta^j \tilde{x}[j] = \sum_{i=1}^n (\sum_{j=1}^d \beta^j V'[j][i])(\hat{x}[i]-\bar{x}[i])$，将变量间乘法转为变量与随机线性组合的乘积，约束数从 $n\cdot d$ 降至 $n$。
  - **多类 RBF-SVM**（Eq. 13–14, p.14）：以随机挑战 $\alpha$ 绑定值-索引对 $v^{(\hat{c})} = f^{(\hat{c})} + \alpha \hat{c}$，结合 `Exp`、`Max`、`Perm` 证明分类结果。
  - **zkPoA**（§4.2.5, pp.15–16）：仅证明至少 $A\cdot N$ 个样本预测正确（避免高昂的不等式电路），通过双置换把正确样本排到前面并隐藏正确样本下标。

#### (3) 数值格式、编码、尺度与比特开销
- 采用 **64-bit 有符号定点表示（Q31.32）**：1 位符号、31 位整数、32 位小数（§6, p.17）。
- RBF 核指数 $\|\tilde{x} - s_j\|_2^2$ 中（$\gamma = 10^{-3}$），指数小数部分截断到 **20 bits**，预计算 $b^{2^{i-1}}$（$b=e^{-\gamma}$）；超 20 bits 的少数样本直接截断，带来 **1%–2% 准确率下降**（§6, §7.4 Table 4）。
- 底层曲线为 Curve25519 Ristretto 素数阶群（128-bit 安全，§6–§7.1），无显式乘法后缩放溢出形式化界（论文未像我方或 JSTprove 那样分析定点乘法截断/重缩放的约束细节，实际上把 DWT/PCA 的重缩放简化或隐含在定点实现里）。

#### (4) 核心算法、在线/离线开销与复杂度
- 精确约束复杂度对比（Table 2, p.17；$n$ 原始维度，$d$ PCA 维度，$C$ 类别数，$S$ 总支持向量数，$l$ 比特宽，$k$ 滤波器长）：
  - **DWT 分解 / 重构**：$8\log_2(2n/k)$ vs 通用电路 $8n-4$；**阈值化**：$(3l+9)(n-n/2^m)$ vs $(5l+12)(n-n/2^m)$。
  - **PCA**：$n$ vs 通用 $nd$。
  - **多类 RBF-SVM**：$(2l+d)S + 4C + (3l+6)(C-1)$ vs 通用 $(2l+d+2)S + C + (C^2-C)(2l+5) + 2C - 2$。
  - **zkPoA**：$N(M+4)$ 约束（$N$ 样本数，$M$ 单样本约束数）。
- 离线阶段：服务端调用 `zkp.Com` 对全部模型参数 $w$ 做一次性 Hyrax 承诺 `cm_hat`；在线阶段：先对辅助见证 `aux` 做承诺 `cm'`，收到验证者随机挑战 $\vec{r}$ 后调用 Spartan 生成证明（Protocol 1, p.15）。

#### (5) 硬件/内核/系统实现
- Python + Rust 约 2,500 LOC（开源 `vt-asaplab/ezDPS`），基于 `libspartan` 的 `SpartanDL`（Hyrax PCS + `curve25519-dalek` Ristretto + 每轮 sumcheck 的点积零知识证明 + `merlin` Fiat-Shamir）。
- 运行平台：2020 MacBook Pro（2.0 GHz 4-core Intel Core i5，16 GB DDR4 RAM），**纯单线程 CPU 执行**（未做多线程并行，§7.1）。

#### (6) 实验规模、模型、基准与精确量化结果
- 三个数据集（Table 3, p.19）：UCR-ECG（$n=750, C\le 42, S\le 1061$）、缩减 CIFAR-100（$n=3072, C\le 100, S\le 6623$）、缩减 LFW（$n=5655, C\le 2048, S\le 4895$）。
- **端到端性能（§7.2, Fig. 4）**：
  - UCR-ECG（$C=4\to 42$）：证明 $321\to 518\,\text{s}$（基线 $1,429\to 2,807\,\text{s}$）。
  - LFW（$C=8$）：证明 $1,702\,\text{s}$ vs 基线 $11,491\,\text{s}$（$6.75\times$）。
  - LFW（$C=2048$）：证明 **$6,977\,\text{s}$** vs 基线 $2,439,811\,\text{s}$（**$1,842\times$**）；验证 **$9\,\text{s}$** vs $123.6\,\text{s}$（$12\times$）；证明大小 **$4,411\,\text{KB}$** vs $56,856\,\text{KB}$（$14\times$）。
  - 成分占比（§7.3）：大类别数下 SVM 占证明时间 >73%，PCA 几乎可忽略（UCR-ECG 仅 17 s）。
  - zkPoA（LFW 64 样本，Fig. 6）：证明快 $6\times$–$9\times$，验证快 $3\times$，证明大小 $171.4$–$226.4\,\text{MB}$。
  - 全量数据集估算（§7.3）：全量 CIFAR-100 证明需 $8,189$–$108,698\,\text{s}$（单线程）；定点精度损失 1%–2%（Table 4，如 CIFAR-100 100 类准确率为 0.24，远低于现代 DNN 的 96.08%）。
  - 附带实验（Appendix A, Fig. 9）：将 Split Technique 移植到 zkCNN，步长 $s=2..4$ 时 IFFT 证明延迟降 $2\times$–$4\times$。

#### (7) 对方方案的已知局限与盲区
1. **模型表达力极弱**：仅限经典浅层流水线（DWT+PCA+SVM），在 CIFAR-100 上 100 类准确率仅 24%、LFW 128 类仅 20%，无法处理现代深度网络与 Transformer（Appendix D 仅给出纸面激活/卷积 gadget 公式，无实验）。
2. **输入不保密**：客户端样本明文发给服务器，不具备我方 Setting B 的私有输入承诺 $C_X$ 能力。
3. **无定点重缩放溢出形式化证明**：64-bit Q31.32 乘法截断与指数 20-bit 截断无完备健全性定理；单线程证明极其缓慢（单张图像数千秒）。
4. **对比基线为朴素硬编码电路**：无与现代 zkML（Plonkish/Lookup/GKR DNN）的实测对照。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我们之处**：
  - 使用成熟的 Curve25519 Ristretto 128-bit 安全曲线（我方 BN254 仅 ~100-bit 具体 DLOG 安全，BLS12-381 仅支持编译器前端未入 C++ 证明器）；
  - 实现了完整的公开测试集零知识准确率证明（zkPoA），以及对步长卷积 zkCNN 的跨框架实证移植（IFFT 提速 2–4×）。
- **本质重叠之处**：
  - **后端架构与协议范式高度重叠**：同样基于 **Spartan + Hyrax** 透明 Commit-and-Prove R1CS，同样采用**两阶段先承诺辅助见证再引入验证者随机挑战**的范式（Protocol 1 vs 我方 Protocol 1），同样用**随机线性组合（RLC）把线性层从 $O(nd)$ 压到 $O(n)$**，同样采用素数域有符号定点表示与比特分解范围检查。
- **我方领先 / 真实窄增量之处**：
  - **目标架构维度完全不同**：我方面向**多层自回归因果序列模型（Transformer/UCMC 替代块）**，解决了深度块内三次/二次多项式累积尺度膨胀问题（Shift-Collapse 定理 2–3）与因果注意力 $O(H(D+T))$ Tensor-Freivalds（定理 4），且支持**Setting B 私有输入 + 私有权重双向隐私**与**零明文求值 Libra $\Fp^*$ 掩码 sumcheck**（ezDPS 直接调用 `libspartan` 原版逐轮点积证明，不隐藏客户端输入，也不处理多层深网络累积溢出）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **对 B.3 判定的影响**：ezDPS 确证了 **Spartan+Hyrax 两阶段 Commit-and-Prove + RLC 降维 + 素数域定点**在 2022/2023 年已是公开成熟范式（强化 `P` 判定），但 ezDPS 仅针对浅层经典 ML（DWT/PCA/SVM），并不能覆盖我方面向深度序列模型的 Shift-Collapse 与因果混合器。
- **对方向 A 的启示**：ezDPS 的 **zkPoA**（对测试集整体指标生成零知识证明且隐藏逐样本对错）与我方 Zero-Float ZKML 高度互补；若未来做原生整数模型的“可验证评测基准”，可借鉴其双置换隐藏正确样本的构造。

---

### 文献 2：`2402.02675` — Verifiable Evaluations of Machine Learning Models Using zkSNARKs
- **作者 / 出处 / 精读范围**：Tobin South, Alexander Camuto, Shrey Jain, Shayla Nguyen, Robert Mahari, Christian Paquin, Jason Morton, Alex 'Sandy' Pentland（MIT / EZKL / Microsoft Research / Univ. of Adelaide），arXiv 2024 v2（22 May 2024），全文 21 页（已精读 **1–21 页**，含附录 A–C）。

#### (1) 核心问题与适用前提
- 解决闭源商业 ML 模型评测不可信（Threat Model #1：虚报基准分数）与线上偷偷换模型（Threat Model #2：“大众排放门式”推理掉包）问题，提出基于 zkSNARKs（**EZKL / Halo2**）的**通用可验证评测认证框架（Verifiable Evaluation Attestation）**。
- 适用前提：模型权重 $W$ 私有但已哈希承诺 $H(W)$，模型结构图（ONNX）公开（会隐式泄露网络结构 §3.1），输入数据公开（或作为私有基准仅公布数据集哈希 §6.3）；需信任 Powers of Tau 可信设置（Appendix A.3）；支持离线“先预测后证明（predict, then prove）”和随机/事后抽查挑战（Appendix A.5）。

#### (2) 数学原理、精确公式/定理与证明深度
- **系统化工程框架论文，无形式化密码学定理证明**（安全性直接归约至 Halo2 + KZG + Perpetual Powers of Tau，Appendix A.2–A.3）。
- **ONNX 通用算术化归约（Appendix C.1–C.2, pp.19–20）**：将任意 ONNX 计算图规约为爱因斯坦求和（Einstein summation）与 4 类核心 Halo2 参数/论证（Arguments）：
  1. 累积点积：$x_i y_i + m_i = m_{i+1}$（Eq. 2）；
  2. 累积和/积：$x_i \circ m_i = m_{i+1}$（Eq. 1）；
  3. 逐元素加/减/乘：$x_i \circ y_i = m_i$（Eq. 3）；
  4. **LogUp 查表论证**（Haböck 2022 [84]，取代 Halo2 原版 lookup）表示全部非线性函数。
- **复合算子构造示例（Appendix C.2.4）**：`max(x)` 用 ReLU 查表对 $w = x - (m-1)$ 截断得 $y$，约束 $y_i(y_i-1)=0$ 证明 $m \ge x_i$，再用 $\text{ReLU}(1-\sum y_i)=0$ 证明至少存在一个 $x_i = m$。
- **权重绑定与证明聚合（§4.1, Appendix C.1）**：在电路中利用 ZKG 哈希将模型权重承诺 $H(W)$ 绑定到证明中；支持三种聚合方式：朴素打包（公开单样本输出）、通用聚合电路、定制 Halo2 仅汇总准确率/混淆矩阵电路（隐藏单样本输出防蒸馏窃取）。

#### (3) 数值格式、编码、尺度与比特开销
- 采用 **Halo2 Plonkish 固定点算术 + 固定列查表**，在编译器配置中通过校准（calibration）权衡精度与资源（大模型优先资源校准，允许输入-输出量化误差在“几个百分点”内，Appendix C.1, C.3）。
- 底层承诺为 **KZG 多项式承诺** + **Perpetual Powers of Tau SRS**，电路行数向上取整到最近的 2 的幂 $2^{\lceil\log_2 n_{\text{con}}\rceil}$（§6.1）。

#### (4) 核心算法、在线/离线开销与复杂度
- 离线阶段：`Setup(1^\lambda, W, f) -> (pk, vk)` 将 ONNX 编译为 Halo2 表并生成极大证明密钥 `pk`；验证密钥 `vk` 极小（1.7–4.2 KB）。
- 在线阶段：先普通推理生成低成本见证 $(\tilde{x}_i, \tilde{y}_i, H(W))$，再由 `Prove(pk, W, x, y) -> \pi` 异步或并行生成证明；证明时间与约束数近似线性 $O(n_{\text{con}})$（向上取整到 SRS 2 次幂），而约束数随模型 MACs/FLOPs 线性增长（§5.2, §6.1）。
- 提出**挑战激励经济模型**（Appendix A.5）：以概率 $p$ 随机抽查、单次证明成本 $c$，失败罚金 $c/p$ 即可覆盖审计期望成本。

#### (5) 硬件/内核/系统实现
- 基于开源 Rust 框架 **EZKL**（底层修改版 Halo2 + LogUp），前端支持任意 PyTorch/TensorFlow → ONNX 及 scikit-learn（经 Hummingbird / `sk2torch` 转张量 ONNX）。
- 硬件平台（Appendix C.3.2）：10 核 Intel Xeon E5-2687W CPU + **1 TB RAM**（纯 CPU，无 GPU），终版部分跑在 EZKL 云集群（比 Xeon 快 ~20%）。**最大硬件瓶颈是存放 `pk` 所需的超大内存**。

#### (6) 实验规模、模型、基准与精确量化结果
- 覆盖 8 类真实模型（Table 1, p.7）：

| 模型 | 参数量 ($\times 10^3$) | FLOPs ($\times 10^3$) | 约束数 ($\times 10^3$) | 证明时间 (s) | 验证时间 (s) | 证明大小 | PK 大小 | VK 大小 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regression | 0.03 | – | 0.062 | 0.1 | 0.01 | 13 KB | 715 KB | 1.7 KB |
| SVM | 0.03 | – | 0.626 | 0.3 | 0.02 | 23 KB | 16 MB | 2.5 KB |
| Random Forest | 0.08 | – | 3.627 | 2.9 | 0.02 | 26 KB | 276 MB | 2.7 KB |
| MLP (MNIST) | 3.6 | 3.5 | 1.920 | 0.3 | 0.02 | 21 KB | 14 MB | 2.3 KB |
| Small CNN | 19.8 | 68.6 | 35.84 | 3.1 | 0.03 | 15 KB | 390 MB | 1.8 KB |
| LSTM | 29 | 950 | 495.7 | 35 | 0.10 | 41 KB | 4.1 GB | 2.5 KB |
| VAE (decoder, CelebA) | 1,065 | 12,582 | 2,016.6 | 142 | 0.42 | 1.9 MB | 16 GB | 2.5 KB |
| **nanoGPT (HumanEval)** | **250** | **51,396** | **9,398.9** | **2,781** | **2.69** | **0.7 MB** | **219 GB** | **4.2 KB** |

- MNIST 全测试集朴素证明包 + VK 总计 <100 MB（§5.1）。

#### (7) 对方方案的已知局限与盲区
1. **极端内存与时间瓶颈**：仅 25 万参数的 `nanoGPT` 单 token 就需 **940 万约束、219 GB 证明密钥（PK）、2,781 秒（46.4 分钟）证明时间**，完全无法扩展到百万/十亿参数 LLM。
2. **依赖可信设置（SRS）**：KZG + Powers of Tau 引入 toxic waste 信任假设。
3. **仅适合事后异步证明**：“predict, then prove” 弱化了实时安全性（仅证明存在 $H(W)$ 能产出 $y$，不能在交付前实时拦截恶意输出，Appendix A.1, A.4）。
4. **未做密码学-架构协同设计**：在 Plonkish 电路中逐 MAC 展开全部矩阵乘法（未使用 Freivalds 或 GKR 矩阵检验），导致线性层与非线性查表共同撑爆电路。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我们之处**：
  - **生态通用性与工程成熟度碾压**：支持任意标准 ONNX 模型（回归、SVM、随机森林、MLP、CNN、VAE、LSTM、nanoGPT）直接开箱即用，且已落地真实评测审计流水线（MNIST/CelebA/HumanEval），验证密钥极小（4.2 KB）、验证快（2.69 s 即可验 940 万约束的 nanoGPT）。
- **本质重叠之处**：
  - 同属**私有模型权重承诺 + 定点算术化 zkSNARK 推理证明**范畴；同样直面 Transformer 非线性算子与大规模查表导致 Plonkish/Halo2 膨胀的痛点（我方 Table 5 直接给出了 Plonkish+LUT 对比）。
- **我方领先 / 真实窄增量之处**：
  - **完全透明无 SRS、无百 GB 级 PK**：我方 Spartan+Hyrax 无可信设置、无巨型证明密钥（对比 nanoGPT 250K 参数就需要 219 GB PK，我方 98K 2 层 UCMC 在笔记本上仅需百 MB 级 RSS，单块 $d=64, T=16$ 仅 194 MiB RSS / 412.8 ms）。
  - **算法与架构级降维**：对方在 Plonkish 里逐 MAC 展开且依赖大规模 LogUp 查表，而我方用 Tensor-Freivalds + UCMC 零非线性 LUT + Shift-Collapse 消除 $O(HT^2\log T)$ Softmax 与巨型查表。
  - **需诚实指出的反差**：我方虽在单块速度与内存上远胜 EZKL 跑 nanoGPT，但我方**从未在真实 EZKL 上同模型跑对比实验**，且 EZKL 跑的是**无损原版 Transformer 架构**，而我方 UCMC 付出了 +17%–40% PPL 代价。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **对 B.3 判定的影响**：`2402.02675`（EZKL）坐实了现役通用 zkML 已全面采用**定点算术 + LogUp 查表**（支撑 `P`），同时也反衬出我方在 S&P 稿中若不直接拿同维度 Transformer 与 EZKL 实测对比，评审人必然质疑基线覆盖度（支撑更新后的 `V/U`）。
- **对方向 A 的启示**：EZKL 在 250K 参数就撞上 **219 GB PK 内存墙**，说明通用 Plonkish/KZG 路线对大模型存在硬物理天花板；方向 A 若推进大参数可验证推理，应坚持**无巨型 PK 的透明多项式承诺/折叠路线（Spartan/Hyrax/HyperNova/WHIR）+ 原生整数无非线性算子**。

---

### 文献 3：`2510.21024` — JSTprove: Pioneering Verifiable AI for a Trustless Future
- **作者 / 出处 / 精读范围**：Jonathan Gold, Tristan Freiberg, Haruna Isah, Shirin Shahabi（Inference Labs Inc.），arXiv 23 Oct 2025，全文 13 页（已精读 **1–13 页**，含附录 A 代码）。

#### (1) 核心问题与适用前提
- 面向普通 ML 工程师推出开源端到端 CLI zkML 工具链（`jst compile / witness / prove / verify`），将 ONNX 模型编译到 Polyhedra Network 的 **Expander Compiler Collection（ECC）** 与 **Expander（GKR + sumcheck + PCS）** 后端，并发布公开可审计的 `zkML Blueprints` 数学规范与 Rust 代码。
- **适用前提**：作者明确声明（§2.1 p.2）“**我们的贡献不是新密码学协议，而是面向开发者的工程流水线**”；当前仅支持 **GEMM、Conv2D、ReLU、MaxPool2D** 四类基础 CNN/MLP 算子，**不支持 Transformer/注意力/Softmax/RMSNorm**；默认场景侧重输入隐私与推理正确性。

#### (2) 数学原理、精确公式/定理与证明深度
- **无新密码学定理**，聚焦基础算术电路 Blueprints（§4–§5, pp.4–5；附录 A Listing 2, pp.12–13）：
  - **有符号范围检查（§4）**：欲证 $x \in [-2^{\kappa-1}, 2^{\kappa-1}-1]$，令平移值 $x^\sharp = \bar{x} + 2^{\kappa-1} \in [0, 2^\kappa-1]$；利用 ECC 无约束按位操作 `unconstrained_bit_and` / `unconstrained_shift_r` 提取 $\kappa$ 个小端比特 $d_0,\dots,d_{\kappa-1}$，再强制布尔约束 $d_i(d_i-1) \equiv 0 \pmod p$ 与重构约束 $x^\sharp \equiv \sum_{i=0}^{\kappa-1} 2^i d_i \pmod p$。
  - **比较与 ReLU（§4）**：$\max(a,b)$ 通过 $x-a \ge 0$、$x-b \ge 0$ 与选择约束 $(x-a)(x-b)\equiv 0 \pmod p$ 实现；ReLU 为 $b=0$ 特例。
  - **定点乘法商余缩放与 MatMul+ReLU 融合（§5）**：尺度 $\alpha = 2^s$ 下，$ab$ 具有尺度 $\alpha^2$，通过平移处理负数：
    $$ab + \alpha 2^{\nu-1} = \alpha q^\sharp + r, \quad 0 \le r \le \alpha - 1, \quad q^\sharp \in [0, 2^\nu - 1], \quad q = q^\sharp - 2^{\nu-1}$$
    并用比特分解同时检查 $r$ 与 $q^\sharp$ 的范围。**关键融合优化**：当 MatMul 后接 ReLU 时，直接复用 $q^\sharp$ 比特分解的最高有效位（MSB）作为符号位，免去额外一次比特分解！
- **ECC 电路总代价代理公式（Eq. 6.1, p.6）**：$\text{totalCost} = n_{\text{inputs}} C_{\text{input}} + n_{\text{gates}} C_{\text{var}} + n_{\text{mul}} C_{\text{mul}} + n_{\text{add}} C_{\text{add}} + n_{\text{cst}} C_{\text{const}}$，用作预测编译/见证/证明/验证时间与内存的统一控制轴。

#### (3) 数值格式、编码、尺度与比特开销
- 全局统一二进定点缩放 $\hat{z} = \lfloor \alpha z \rfloor$，$\alpha = 2^s$（负值向下取整）；每层、每次标量乘加均做逐元素商余范围检查（未使用查表、未使用逐通道尺度、未做 Freivalds 矩阵压缩），导致约束开销极大。
- 素数域 $\mathbb{Z}/p\mathbb{Z}$ 上采用平衡余数 $[-(p-1)/2, (p-1)/2]$ 译码，要求 $2^\kappa \le p$ 且防止平移后模 $p$ 回绕（§4–§5）。

#### (4) 核心算法、在线/离线开销与复杂度
- 四阶段：ONNX 解析与定点化 → ECC 逐层编译为 `circuit.txt`（最耗内存与时间）→ 见证生成 `witness.bin` → Expander GKR/sumcheck 证明与验证。
- 复杂度：当前直接展开全部标量乘法并做逐元素比特分解，复杂度远超最优（作者在 §5、§8 明确承认是“朴素基线”，将查表范围检查、Freivalds 矩阵检验与 zkCUDA GPU 加速留作未来工作）。

#### (5) 硬件/内核/系统实现
- Rust（ECC `RootAPI`）+ Python 编排器 + Polyhedra **Expander** GKR 后端。
- 硬件平台（§6, p.5）：MacBook Pro（Apple M3 Max，14 核 CPU，36 GB 统一内存，macOS Sonoma 14.7.2），通过 `psutil` 测峰值 RSS，每组取 3 次独立运行均值（并用 MAD $z>3.5$ 剔除 2 个系统热节流异常点）。

#### (6) 实验规模、模型、基准与精确量化结果
- **深度扫描（Depth Sweep，Table 1, 2, 4, pp.6–7, 10；输入 $1\times 4\times 56\times 56$ LeNet 风格 CNN，$d=1..16$）**：
  - $d=1$（1.61M 参数，4.34M 约束，totalCost 9.33B）：编译 $179.93\,\text{s}$（23.19 GB）、见证 $5.79\,\text{s}$、**证明 $13.90\,\text{s}$（6.70 GB）**、**验证 $8.80\,\text{s}$（4.87 GB）**、电路文件 871.8 MB、见证 256.4 MB、证明 **218.3 KB**。
  - $d=16$（438K 参数，7.74M 约束，32.98M 加法，7.56M 乘法，totalCost 9.44B）：编译 **$603.39\,\text{s}$（26.46 GB）**、见证 $10.51\,\text{s}$（7.45 GB）、**证明 $16.77\,\text{s}$（8.22 GB）**、**验证 $11.08\,\text{s}$（6.60 GB）**、电路文件 1,725.3 MB、证明 **218.7 KB**。
  - ECC `totalCost` 与各阶段时间/内存线性相关（去异常点后 $R^2$：编译 0.883、见证 0.983、证明 0.957、验证 0.966）。
- **宽度扫描（Breadth Sweep，Table 3–4, p.10；$d=5$，$h=w\in\{28,56,84,112\}$）**：
  - $h=28$（213K 参数）：编译 61.33 s（11.67 GB）、证明 5.20 s（3.75 GB）、验证 3.84 s、证明 115.4 KB。
  - $h=84$（1.82M 参数，totalCost 18.78B）：编译 **2,657.29 s（27.76 GB）**、见证 16.87 s、证明 **26.77 s（13.66 GB）**、验证 **15.96 s（10.71 GB）**、证明 **297.3 KB**。
  - **$h=112$（3.22M 参数）：在 36 GB 机器上编译阶段直接 OOM 失败！**

#### (7) 对方方案的已知局限与盲区
1. **无任何算法/电路创新**：仅是最朴素的逐标量乘法商余比特分解，无 Freivalds、无查表、无 Shift-Collapse，编译阶段在仅 3.22M 参数 CNN 上即耗尽 36 GB 内存 OOM。
2. **验证极慢且吃内存**：验证一个 CNN 需 **8.8–16.0 秒**及 **4.9–10.7 GB RAM**，远差于 SNARK（如 Bionetta 10–20 ms、我方 22–149 ms）。
3. **无准确率评测**：全文完全没有汇报量化后模型的分类精度/任务指标。
4. **不支持序列模型/Transformer**：无注意力、Softmax、归一化或门控算子。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我们之处**：
  - 依托 Polyhedra **Expander** 工业级 GKR 引擎，能够在 **7.74M 约束**（16 层 CNN，1.6M–1.8M 参数量级）下于 **16.8–26.8 秒**内完成证明（比我方当前原生 C++17 单块实测规模大一个数量级，我方 C++ 实测上限为 912K 约束的 Std / 162K 约束的 UCMC），且提供完整 ONNX CLI 工程封装。
- **本质重叠之处**：
  - **有符号平移 + 二进尺度商余检查 + 比特分解范围约束**（§4–§5）与我方 Theorem 3（`thm:shift_sound`）的底层算术检查机制基本同源（只是我方采用 round-half-toward-$+\infty$ 加 $2^{s-1}$ 并融合残差加 $b$，而 JSTprove 采用 floor 向下取整并融合后续 ReLU 符号位）。
- **我方领先 / 真实窄增量之处**：
  - **在同等硬件（Apple M3 系列）上验证速度与内存碾压**：JSTprove 验证 4.3M–7.7M 约束耗时 8.8–11.1 s、占 4.9–6.6 GB RAM；我方采用 Shift-Collapse（消除全部中间标量商余移位）+ Tensor-Freivalds（消除矩阵展开），不仅避免逐标量范围检查爆炸，而且我方有完整形式化安全证明（Theorem 1）、无溢出上界证明（Theorem 2）和真实 LM 困惑度评测，而 JSTprove 仍停留在逐标量 CNN 原型。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **对 B.3 判定的影响**：JSTprove（`2510.21024`）进一步印证“素数域二进尺度定点 + 平移商余比特分解”已是 zkML 基础教科书级组件（支撑 `P`）；但同时也说明**即使在 2025 年底的开源 zkML 工程工具中，未经 Shift-Collapse 和 Freivalds 优化的朴素定点电路依然会迅速撞上编译内存墙（3.2M 参数即 OOM）**。
- **对方向 A 的启示**：我方不应只停留在自研小型 Spartan 引擎上；将 UCMC 的 Shift-Collapse + Tensor-Freivalds 编译输出直接对接 **Expander / zkCUDA** 或 **UltraGroth** 等工业级后端，才是证明我方架构级优势能转化为千万级约束真机加速的必经之路。

---

### 文献 4：`2510.06784` — Bionetta: Efficient Client-Side Zero-Knowledge Machine Learning Proving
- **作者 / 出处 / 精读范围**：Rarimo & Distributed Lab（Dmytro Zakharov, Oleksandr Kurbatov 等 13 位作者），arXiv v2（8 Dec 2025），全文 41 页（已精读 **1–41 页**，含附录 A–C 全部安全证明、R1CS 友好架构与量化误差证明）。

#### (1) 核心问题与适用前提
- 面向**移动端客户端生成证明 + 以太坊 EVM 链上原生低成本验证**的隐私身份/活体检测场景，打造基于 **R1CS + UltraGroth（多轮 Groth16 + LogUp 查表）** 的超高效 zkML 框架。
- **核心前提（极为明确，§1 p.4）**：
  1. **模型权重与结构必须完全公开**（不保护模型权重隐私，不支持我方 Setting B）；客户端输入为私有。
  2. **需针对每个特定权重电路做一次性可信设置（Per-Circuit Trusted Setup）**（重训练改权重必须重跑 Setup）。
  3. 仅支持精选模块（MLP、LeNet5、VGG11-mini、ResNet18、MobileNetV2 及自定义 R1CS 友好层），不支持任意 ONNX，也不支持 Transformer/LLM。

#### (2) 数学原理、精确公式/定理与证明深度
- **四大核心数学与协议支柱（全篇证明最扎实）**：
  1. **电路内嵌常量权重（Circuit-Embedded Weights, §3.2, pp.10–12）**：将关系从 $\mathcal{R}_{\text{ZKML}}^{(f)}$（把 $\theta$ 当输入信号）改写为以常量权重参数化的 $\mathcal{R}_{\text{Bionetta}}^{(f)}(\theta)$。因为 R1CS 中常量加乘免费，**任意固定权重的矩阵乘向量/矩阵乘矩阵严格消耗 0 条 R1CS 约束**（线性回归见证从 $3n+3$ 缩至 $n+2$，约束从 $n+1$ 缩至 $1$）。
  2. **二进量化与延迟精度截断（Precision Cut, §4 & Appendix C, pp.12–17, 40–41）**：定义 $Q_\rho(x) = \Fp(\lfloor 2^\rho x \rceil)$、$D_\rho(\hat{x}) = 2^{-\rho}\Z(\hat{x})$，符号阈值设为 $2^{b-1}$（非 $(p-1)/2$）。证明了加法误差 $|D_\rho(\hat{x}+\hat{y})-(x+y)| \le 2\cdot 2^{-\rho}$ 与乘法误差 $|D_{2\rho}(\hat{x}\hat{y})-xy| \le 2^{-\rho}\beta + 2^{-2\rho}$（$\beta = 2\max\{|x|,|y|\}$）。**极其关键的 §4.2–§4.3 洞察**：允许多次乘法累积尺度直到 $k\rho < b-1$ 才做一次右移 `>> \ell\rho`（Precision Cut）；并证明在 ReLU/LeakyReLU 做 $b$-bit 符号分解时，直接丢弃低 $\ell\rho$ 位即可**零额外约束免费完成精度截断**（总计 $b+1$ 约束）；进而指出**单纯用 $d$ 次多项式替代 ReLU 会使精度膨胀 $d\rho$ 位，一旦被迫插回 Precision Cut（每次约 $b$ 约束），多项式激活的优势就会被截断开销吃掉**（p.15）！
  3. **UltraGroth：将 LogUp 查表嵌入多轮 Groth16（§5 & Appendix A, pp.17–22, 32–35）**：利用 Haböck LogUp 定理 $\sum_{i\in[n]} \frac{1}{X+z_i} = \sum_{i\in[d]} \frac{\mu_i}{X+t_i}$（错误率 $\le (n+d)/|\Fp|$），把私有见证划分为 $d+1$ 轮 $\mathcal{I}_W^{\langle 0\rangle},\dots,\mathcal{I}_W^{\langle d\rangle}$，在 SRS 中引入独立陷门 $\delta_0,\dots,\delta_d$。证明者先输出带盲化项的承诺 $\pi_C^{\langle i\rangle} = g_1^{c_i(\tau)}$，通过随机预言机 $\mathcal{H}$ 派生查表随机挑战 $\alpha_i$ 填入扩展见证，最后用 $c_d(X)$ 抵消前 $d$ 轮盲化因子。验证方程仅增 1 次配对：
     $$e(\pi_A, \pi_B) = e(g_1^\alpha, g_2^\beta) \cdot e(\pi_{\text{IC}}, g_2^\gamma) \cdot \prod_{i=0}^{d} e(\pi_C^{\langle i\rangle}, g_2^{\delta_i})$$
     （$d=1$ 时总计 **4 次配对**）。Appendix A 在 **GGM + ROM** 下完整证明了完备性、完美零知识性（构造模拟器）与计算知识可靠性（仿射策略 + Laurent 多项式系数比对）。
  4. **最优分块复杂度定理（§5.4.1, p.22）**：将 $b$-bit 范围检查拆为 $w$-bit 分块查表，总约束成本 $c(w; L) = 2^{w+1} + \frac{bL}{w} + 4L$；求导证得最优分块宽度满足 $2^w w^2 = \frac{Lb}{2\ln 2}$（对 $L=2^{17..21}$ 约 $w\approx 18$），渐近复杂度从 $O(N)$ 降至 **$O(N/\log N)$**（$N=bL$）。
  5. **R1CS 友好架构设计（Appendix B, pp.36–40）**：Encoder-Decoder 瓶颈层 $W_D \phi(W_E x)$（因线性层免费，将激活约束从 $mb$ 压至 $kb$，压缩比 $1/\gamma = m/k$）、Squeeze-and-Excitation 块（成本 $(1+1/r)Cb + HWC$）、块状 ED-Conv 层（将 $W'H'C'b$ 压至 $P^2 Kb$）。

#### (3) 数值格式、编码、尺度与比特开销
- BN254 素数域（$b=254$），可调定点精度 $\rho \in \{15, 30, 45, 60\}$。
- 实测相对输出误差 $\varepsilon_\rho = \|y - y_\rho\|/\|y\|$（$10^5$ 随机高斯输入，§6.2 pp.24–27）：$\varepsilon_{15}\approx 5.2\times 10^{-3}$，$\varepsilon_{30}\approx 3.7\times 10^{-5}$，$\varepsilon_{45}\approx 2.0\times 10^{-6}$，$\varepsilon_{60}\approx 9.4\times 10^{-7}$。
- 仅支持分段线性激活（Table 3, p.16）：ReLU/LeakyReLU（$\approx b$ 约束，UltraGroth 下降至 $\approx b/w$）、ReLU6 / HardSigmoid / HardSwish（$\approx 2b$，UltraGroth 下按比例压缩），显式规避指数激活。

#### (4) 核心算法、在线/离线开销与复杂度
- 复杂度对照（Table 2, p.7）：UltraGroth 证明者 $G_1, G_2: O(\ell\lambda/\log(\ell\lambda))$、$\mathbb{F}: O(\ell\lambda)$；验证者 **$4E + O(|x|)G_1 + 1H$**（常数配对）；证明大小 **$3G_1 + 1G_2$**（**0.88 KB**，原报告摘要称 320 B 对应裸群元，实测序列化 0.88 KB）；VK 仅 **4 KB**。
- 离线代价高：需编译 R1CS + 运行每电路专用 Trusted Setup，生成 0.20–2.41 GB 的 PK。

#### (5) 硬件/内核/系统实现
- TensorFlow 2.12 前端 + Circom R1CS 生成 + 自研支持 1QAP UltraGroth 的 **Rapidsnark** C++/ASM 证明器分支；移动端同时测试 Rapidsnark 与 Ingonyama 的 `imp1`。
- 实测硬件：服务端 Intel Xeon E5-2665（16 线程 @ 3.10 GHz，350 GB RAM）；移动端 **iPhone 14 Pro**（A16 Bionic，6 核 CPU，6 GB RAM）。

#### (6) 实验规模、模型、基准与精确量化结果
- **桌面/服务端全框架硬核横评（Table 4, p.25；5 个视觉/全连接模型）**：

| 模型 | Bionetta+UltraGroth (Prove / Verify / Proof / RAM / PK) | EZKL (Prove / Verify / Proof / RAM / PK) | ddkang/zkml (Prove / Verify / Proof / RAM) | zkCNN (Prove / Verify / Proof / RAM) |
| :--- | :--- | :--- | :--- | :--- |
| MNIST (2M, 6K act) | **3.05 s / 10 ms / 0.88 KB / 0.27 GB / 0.20 GB** | 1,310 s / 5.40 s / 127 KB / 21.15 GB / 8.3 GB | 1,100 s / 12 ms / 5.05 KB / 39.95 GB | 3.45 s / 1.00 s / 23.25 KB / 1.00 GB |
| LeNet5 | **3.75 s / 10 ms / 0.88 KB / 0.28 GB / 0.22 GB** | 535 s / 2.00 s / 127 KB / 5.45 GB / 2.1 GB | 185 s / 13 ms / 6.70 KB / 6.85 GB | 1.05 s / 0.30 s / 38.10 KB / 0.15 GB |
| VGG11-mini | **7.70 s / 20 ms / 0.88 KB / 0.48 GB / 0.63 GB** | 2,650 s / 9.70 s / 478 KB / 41.85 GB / 17.0 GB | 1,580 s / 22 ms / 6.70 KB / 51.95 GB | 4.10 s / 1.45 s / 42.60 KB / 0.80 GB |
| **ResNet18** | **14.10 s / 15 ms / 0.88 KB / 0.75 GB / 1.00 GB** | 6,840 s / 25.3 s / 180 KB / 103.5 GB / 34.0 GB | 1,660 s / 23 ms / 6.70 KB / 52.30 GB | 不支持 |
| **MobileNetV2** | **24.50 s / 18 ms / 0.88 KB / 1.80 GB / 2.41 GB** | 14,320 s / 40.6 s / 175 KB / 203.95 GB / 76.0 GB | 1,135 s / 20 ms / 5.10 KB / 44.05 GB | 不支持 |

- **客户端（内嵌权重）vs 服务端（非内嵌权重）对比（Table 5, p.27）**：在 ResNet18 上，内嵌权重将 1QAP 约束从 37.85M 压至 **1.16M（32.6×）**，证明时间从估算 270 s 降至 **14.10 s**；UltraGroth 1QAP 相对普通 Groth16 QAP 在 MobileNetV2 上约束从 31.8M 压至 **2.78M（11.4×）**，证明从 230 s 降至 **24.5 s**。
- **iPhone 14 Pro 真机实测（Table 6, p.28）**：MNIST **2.80 s (230 MB)**、LeNet5 **3.55 s (145 MB)**、VGG11-mini **7.65 s (465 MB)**、**ResNet18 13.60 s (700 MB)**、**MobileNetV2 22.96 s (1.70 GB)**（原版 Groth16 在 ResNet18/MobileNetV2 上直接 OOM 失败）。

#### (7) 对方方案的已知局限与盲区
1. **彻底不支持私有模型权重（无 Setting B）**：其 0-约束线性层完全依赖将 $W$ 硬编码为 R1CS 常量；若权重私密，Table 5 自身显示 ResNet18 约束暴涨 32.6×（至 37.85M）且仍无法避免为每个模型做昂贵的电路级可信设置。
2. **每电路可信设置（Per-Circuit Trusted Setup）**：每次微调或更新权重都必须重做多方 MPC 仪式生成新 SRS，商业部署僵化；安全证明依赖较强的 GGM（泛型群模型）。
3. **不覆盖 Transformer / 自注意力 / 序列模型**：注意力的 $QK^\top$ 和 $PV$ 是**双输入变量相乘**，无法用“常量内嵌权重”消除为 0 约束；且其未处理 Softmax/RMSNorm/长上下文问题。
4. **R1CS 友好架构（Appendix B）缺乏精度实证**：EDLayer/ED-Conv 仅给出理论约束缩减公式，未在 ImageNet/CIFAR 上汇报精度损失。

#### (8) 与我方方案的硬核逐维对照（本单元最尖锐的对撞！）
- **对方碾压/领先我们之处**：
  1. **范围检查/移位电路效率碾压**：在我方 $(32,4,64,16)$ 编译结果中，UCMC 的 77,416 条 R1CS 约束里有 **76,288 条（98.5%！）** 是用逐比特分解验证两个约 70-bit/41-bit 残差移位的余数与输出范围！而 Bionetta 的 **UltraGroth** 通过 LogUp $w$-bit 分块查表，将范围检查约束从 $b$ 压至 $b/w$（实测比普通 QAP 降 10×+），使其能在手机上 13.6 s 证明 11M 参数 ResNet18，而我方 M3 Pro 仅能跑到 $d=64, T=16$ 单块（412.8 ms）。
  2. **证明大小与验证延迟碾压**：0.88 KB 证明 + 10–20 ms 常数验证（4 配对）vs 我方 14–40 KiB 证明 + 22–149 ms $O(\text{nnz})$ 非预处理 Spartan 验证。
  3. **公开权重线性层处理**：在 Setting A（公开权重）下，Bionetta 直接常量内嵌做到 **0 约束**；我方 Setting A 同样将线性投影内联进稀疏线性组合，但仍把 $S^{(h)}, O^{(h)}, G$ 与残差比特展开并走非预处理 Spartan。
  4. **横评诚意与说服力**：Bionetta 直接拉来 EZKL、ddkang/zkml、zkCNN、deep-prove、keras2circom 5 个真实开源对手同机实测；我方未与任何外部真实证明器实测对比。
- **本质重叠之处（极为关键！）**：
  - **延迟二进重缩放（Deferred Dyadic Shift / Precision Cut）的思想本质重叠**：Bionetta §4.2 已经清晰给出“在 BN254 素数域内允许连续多次乘法累积精度 $k\rho < b-1$，再集中执行一次二进右移 `>> \ell\rho`”的机制，并剖析了多项式激活与精确移位的耦合代价（§4.3 p.15）。我方的 **Shift-Collapse（Theorem 2）** 在算术本质上是该思想向**完整因果序列块（3 次混合器 + 2 次双线性 FFN + 残差融合）**的系统化与归纳形式化推进，不能宣称“延迟右移本身首创”。
- **我方领先 / 真实窄增量之处**：
  1. **透明零可信设置 + 完整 Setting B 私有权重/输入闭环**：我方协议（Spartan-NIZK + 隐藏 Hyrax + Libra $\Fp^*$ 掩码 + 5 不相交子域槽位）零 SRS、零 toxic waste，且在线直接复用离线权重范围证明的同一承诺 $C_W$；Bionetta 对此完全无能为力。
  2. **面向双变量非线性序列交互（Attention/Mixer）**：Transformer 的 $QK^\top$ 与 $PV$ 无法靠权重常量内嵌解决；我方通过 UCMC 因果衰减核 $M$ + Tensor-Freivalds 把双变量混合器压至 $O(H(D+T))$ 约束，并给出精确的 Llama-7B 138-bit 累积上界与 114.6-bit BN254 余量证明。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **对 B.3 判定的修正**：**维持 `P / V`，但必须重写括号说明！**
  - 原说明 `"现役 zkML 本就用定点，'对比浮点模拟电路'基线偏弱"` 已过时且失焦；应修正为：**“核心范式已有密集先驱（ezDPS 的 Spartan+Hyrax+RLC、JSTprove 的二进商余移位、以及 Bionetta §4.2 的 BN254 延迟二进 Precision Cut）；现版论文虽已改为对比定点 Q10/Q16 基线并实装 C++17 全 ZK 证明器，但仍缺与外部 SOTA 证明器（UltraGroth/EZKL/zkLLM/DeepProve）的同台实测，自身 98.5% 约束浪费在逐比特移位分解（未用 LogUp 分块查表），且 98K LM 存在 +17%–40% PPL 损失”**。
- **对方向 A 的高价值可执行启示**：
  - **立即可行的突破性组合（Zero-Float ZKML v2）**：我方 UCMC 已经消除所有非线性 LUT，但剩余 98.5% 的 R1CS 约束全卡在 70-bit 残差余数的逐比特范围检查上！将 **Bionetta 的分块 LogUp 思想（或透明版 Lasso/LogUp-GKR）** 引入我方两阶段 Spartan 协议，仅用一个极小的 8-bit/12-bit 通用字节查表（256–4096 行，无任何非线性表！）替代 70-bit 逐比特分解，可直接把我方 UCMC 的在线约束再砍 **5×–8×**，同时保持透明无 SRS 与 Setting B 私有权重优势！

---

### 文献 5：`2607.23478` — ATLAS: Automated Approximation of Transformers for Efficient Homomorphic Inference in One Hour
- **作者 / 出处 / 精读范围**：Jianhang Xie, Sicheng Tan, Vishnu Naresh Boddeti, Zhichao Lu（香港城市大学 / 山东大学 / 密歇根州立大学），arXiv v2（27 Aug 2026），全文 19 页（已精读 **1–19 页**，含附录 A–D）。

#### (1) 核心问题与适用前提
- 针对非交互式 CKKS 同态加密 Transformer 推理中“手工全局统一配置非线性多项式近似超参（迭代次数、多项式阶数）导致过度保守、乘法深度与自举开销巨大”的痛点，提出**免重训练（training-free）、框架无关、1 小时内完成搜索**的**逐层异构近似自动配置框架 ATLAS**。
- **适用前提**：标准诚实但好奇（honest-but-curious）云服务模型（客户端加密输入，服务端明文持有公开/冻结预训练权重，§2.4）；不改模型权重、不改架构、不改 CKKS 加密参数与打包策略；依赖少量无重叠校准样本确定各层非线性输入区间及 Softmax 固定上界常数（Appendix B.1–B.2）。

#### (2) 数学原理、精确公式/定理与证明深度
- **问题形式化（Eq. 4–6, pp.4–5）**：将原本带硬阈值 $\varepsilon_{\text{acc}}$ 的单目标延迟最小化松弛为**无须手调阈值的双目标组合优化问题**：
  $$\min_{\lambda} \big(\text{Mul\_Depth}(\tilde{f}_\lambda),\; \text{MAE}(f, \tilde{f}_\lambda)\big), \quad \text{MAE}(f,\tilde{f}_\lambda) = \frac{1}{|\mathcal{D}|}\sum_{x\in\mathcal{D}} |f(x) - \tilde{f}_\lambda(x)|$$
- **决策空间与编码（§3.2–§3.3, Eq. 7–11, pp.5–6）**：每层 8 个整数变量，共 $8L$ 维（BERT/ViT 96 维，LLaMA3-8B 256 维）：
  - Softmax（$5L$ 维，基于 Cho et al. [16] 迭代平方归一化 + 15 次 Chebyshev $\exp$，Algorithm 1）：每层 $(p_1,\dots,p_5)$，$p_1\in[1,7], p_{2..5}\in[0,7]$（$p_j=0$ 截断后续迭代，逆平方根多项式阶数 $2^{p_j}-1$）；单层 $19,607$ 种。
  - Normalization（$2L$ 维）：注意力与 MLP 两个 invsqrt 的 Chebyshev 阶数 $2^{p_{\text{attn}}}-1, 2^{p_{\text{mlp}}}-1$，$p\in[1,9]$；单层 $81$ 种。
  - Activation（$L$ 维）：GELU/SiLU 的 Chebyshev 阶数 $2^{p_{\text{act}}}-1$，$p\in[1,9]$；单层 $9$ 种。
  - 总空间规模：单层 $1.43\times 10^7$；全网 $7.3\times 10^{85}$（$L=12$）与 $9.2\times 10^{228}$（$L=32$），且 **85%–90% 随机配置因超出有效域返回 NaN/$\infty$**（Fig. 3b）。
- **两阶段联合进化搜索（Two-Stage NSGA-II, §3.4）**：Stage 1 在层统一子空间 `LAYERPROBLEM`（8 维，48 种群 × 50 代 = 2,448 FEs）快速获得高 Hypervolume 热启动 Pareto 前沿；Stage 2 以此注入 `NETWORKPROBLEM`（$8L$ 维，96 种群 × 225 代 = 21,696 FEs，总计 24,144 FEs）做逐层异构精调。采用二元锦标赛选择、两点交叉（$p=0.9$）、整数 $\pm 1$ 步长变异（$p=0.9$，每变量 $1/n_{\text{var}}$）。
- **三大搜索加速代理（§3.5, Fig. 5, Appendix C）**：
  1. **数据子集代理**：仅用 10 条样本算 MAE，Spearman 秩相关 $\rho = 0.9987$（BERT，加速 ~70×）、$0.9977$（ViT，~7,000×）、$0.9960$（LLaMA3-8B，~28×）。
  2. **早层代理（仅 Stage 1）**：截断至第 3 层（BERT $\rho=0.97$，~4×；LLaMA $\rho=0.727$，~10.7×）或第 7 层（ViT $\rho=0.96$，~1.7×）。
  3. **8-GPU 分布式种群评估**：将 BERT 总搜索从 14.7 天压至 **22.3 分钟（~950×）**（Fig. 8b），LLaMA3-8B 压至 **<1 小时**。

#### (3) 数值格式、编码、尺度与比特开销
- **RNS-CKKS 参数（§4.1, p.9）**：多项式度 $N=2^{16}$（32,768 槽），总层数预算 $D=28$，自举耗 $K=14$ 层，可用 $D-K=14$ 层；基/特殊/自举模数 51-bit，默认模数 46-bit，满足 **128-bit 安全**。
- 多项式生成与求值（Appendix B.2, p.18）：Sollya 8.0 `chebyshevform` 以 1024–2048 bit 中间精度生成，保留 40 位有效数字；采用 **Paterson–Stockmeyer** 求值，Chebyshev 多项式乘法深度为 $\lceil\log_2(\deg(p)+1)\rceil + 1$。
- Softmax 每层使用单样本校准的固定整数上界常数（Eq. 13–15, p.17，如 LLaMA 第 32 层达 89），其余非线性按观测范围外扩 1%–5% 裕度。

#### (4) 核心算法、在线/离线开销与复杂度
- 离线搜索：22.3 分钟（BERT，其中 Stage 1 仅 2 分钟即贡献约 75% 延迟削减，Stage 2 贡献剩余 25%–35%，§4.3.1–4.3.2）至 <1 小时（LLaMA3-8B）；支持预打包权重（BERT 约需 200 GB RAM）或运行时动态打包。
- 在线 PCMM/CCMM（Appendix B.3）：采用行打包 + BSGS，单块 `ct.(128,128)×pt.(128,128)` 耗 256 次明密乘 + 32 次旋转 + 1 层深度；`ct×ct` 耗 3 层深度。自举采用贪心按需放置（类似 THOR，算子前余量不足即触发）。

#### (5) 硬件/内核/系统实现
- 搜索基于 PyMOO 0.6.1.6 + PyTorch 2.6.0 + CUDA 12.4 + Transformers 4.57.1。
- 实测接入**两个异构 FHE 后端**验证后端无关性：(1) 自研 CUDA/C++ 系统（基于 **Phantom-FHE** + `NEXUS-EndtoEnd` + LibTorch）；(2) 商用/开源 **Desilo-FHE**（同时测 GPU 与 CPU）。
- 硬件：魔改 **NVIDIA RTX 4090 48 GB** + AMD EPYC 7343（16 核 32 线程，256 GB RAM）；可使 BERT/ViT/LLaMA 均控制在 40 GB 显存内运行（Appendix B）。

#### (6) 实验规模、模型、基准与精确量化结果
- **BERT-Base（$L=12$, 128 tokens，GLUE SST-2 / QNLI / RTE；Table 1 & Appendix D Table 3, pp.10, 19）**：
  - **IS 基线**（深度 1,212，自举 600–603）：Phantom GPU $1,054\,\text{s}$，Desilo GPU $489\,\text{s}$（SST-2）/ $504\,\text{s}$（QNLI/RTE），Desilo CPU $12,067\,\text{s}$。
  - **ATLAS-S6（无损匹配明文 SST-2 93.23%）**：深度 $845$（$-30.3\%$），自举 $379$，Phantom GPU $809\,\text{s}$（$-23.2\%$），**Desilo GPU $315\,\text{s}$（$-35.6\%$）**，Desilo CPU $7,413\,\text{s}$（$-38.6\%$）。
  - **ATLAS-S1（最速点，$-0.80$ pp）**：深度 $771$（$-36.4\%$），自举 $371$，Phantom GPU $779\,\text{s}$（$-26.1\%$），**Desilo GPU $288\,\text{s}$（$-41.1\%$）**，Desilo CPU $6,814\,\text{s}$（$-43.5\%$）。
  - QNLI（Q4 91.21% vs 明文 91.25%）：深度 $827$，Desilo GPU $323\,\text{s}$（$-35.9\%$）；RTE（R5 68.95% 匹配明文）：深度 $848$，Desilo GPU $319\,\text{s}$（$-36.7\%$）。
  - 对比同环境复现的 NEXUS 配方（深度 948，912 自举，1,134 s）与 THOR 配方（深度 1,070，732 自举，1,023 s）：ATLAS 全部 6 个配置均在深度、自举与延迟上严格占优。
  - **关键开销分解（Fig. 2, p.2，Phantom RTX 4090）**：IS 基线总 1,054 s 中非线+自举占 578 s（55%），MatrixMul 占 ~460 s；ATLAS-S1 将非线+自举砍掉 48% 至 300 s，但 **MatrixMul 纹丝不动仍占 ~460 s（占总时间 779 s 的 59%！）**。
- **ViT-Base（$L=12$, 256 slots，ImageNet-1K 全验证集；Table 4, p.19）**：深度 $1,212 \to 1,073$（$-11.5\%$），自举 $1,728 \to 1,362$，Phantom GPU 延迟 $2,654 \to 2,259\,\text{s}$（$-14.9\%$），Top-1 准确率 **80.29% vs 明文 80.32%**。
- **LLaMA3-8B（$L=32$, 128 tokens，3 个 MMLU 子集各 64 题；Fig. 7b–d, p.11）**：深度从基线 $3,104$ 降至 ~$2,260$–$2,330$（**$-25\%$ 至 $-27\%$**）且准确率持平，但**因单卡预算限制未测端到端密文延迟**。

#### (7) 对方方案的已知局限与盲区
1. **乘法深度绝对值仍极高**：即使经 ATLAS 优化，12 层 BERT 仍需 771–845 级非线深度与 371–399 次自举，32 层 LLaMA3-8B 仍需 ~2,300 级深度（每层 ~72 级！），受限于保留原版 Softmax/RMSNorm 的根本天花板。
2. **LLaMA3-8B 未跑端到端 FHE 实测**，且评估仅截断至 128 tokens、每子集 64 样本。
3. **深度 Pareto $\neq$ 真实延迟 Pareto**：Appendix D Fig. 11 明确发现多个深度非支配点（S2、R1、R2）在实测延迟上被支配，因为贪心自举放置与运行波动使深度与延迟非严格单调。
4. **单样本校准的固定 Softmax 上界脆弱性**：遇到分布外（OOD）极大注意力分数时，固定常数 $c$ 会导致输入越界多项式发散。

#### (8) 与我方方案的硬核逐维对照
- **对方碾压/领先我们之处**：
  1. **真实多后端 GPU 密文端到端执行 + 几乎零精度损失**：ATLAS 在 Phantom-FHE 和 Desilo-FHE 上跑通了真实 128-bit 安全 CKKS 密文推理，保持 BERT 93.23%、ViT ImageNet-1K 80.29% 无损精度，免重训、1 小时自动化完成；而我方 B.4 **零真实 CKKS 密文执行**，且 UCMC 必须从头训练并损失大量 PPL。
  2. **跨模态大模型覆盖**：覆盖 BERT-Base、ViT-Base、LLaMA3-8B 三大主流架构；我方训练实验仅 98K 参数。
- **本质重叠之处**：
  - 共同目标都是压缩 FHE Transformer 的非线性乘法深度与自举次数。
- **我方领先 / 真实窄增量之处**：
  - **绝对深度天花板的数量级差异**：ATLAS 在原版架构上把单层非线深度从 ~101 压到 ~64–72（LLaMA3-8B 全网仍 ~2,300 级），而我方从架构根源移除 Softmax/RMSNorm/SiLU 后，全块总深度仅 **8 级（3 `ct-ct`）**，32 层全网仅 256 级、理想自举 15 次（vs ATLAS 的数百上千次）。
  - **关键警示**：ATLAS Fig. 2 直接戳破了纯深度叙事的泡沫——当非线性被压缩后，**~460 s 的矩阵乘法（59%）立刻成为主导瓶颈**，这意味着我方 B.4 若不配套高效打包/PCMM/CCMM 实现，绝不可能把 4.73× 自举缩减线性换算成端到端加速。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **对 B.4 判定的影响**：维持 **`P / U`**，明确补充：ATLAS 在不改权重、零重训下已能在真实 GPU CKKS 上做到 BERT/ViT 无损 35%–41% 提速；我方 B.4 虽在单块理论深度（8 vs 64+）上有数量级优势，但缺乏真实 CKKS 密文实现与精度对等模型，仍属严重 `U`。
- **对方向 A 的启示**：ATLAS 证明不同层的非线性近似敏感度差异极大。若方向 A 未来探索**混合架构（例如仅在极少数关键层保留低阶多项式 Softmax/Norm，其余层用 UCMC 无非线性块）**以弥补 UCMC 的 +17%–40% PPL 损失，可用 ATLAS 的两阶段 NSGA-II + 10 样本 MAE 代理在 1 小时内自动搜索最优混合层配比！

---

### 文献 6：`2607.04819` — Layer-Parallel Inference Reduces Encrypted Nonlinear Depth in Transformers
- **作者 / 出处 / 精读范围**：Ligong Han, Kai Xu, Hao Wang, Ruijiang Gao, Han Gao, Akash Srivastava（MBZUAI / Red Hat AI / MIT-IBM / IBM / UT Dallas / Iowa State），arXiv v2（13 Jul 2026），全文 11 页（已精读 **1–11 页**）。

#### (1) 核心问题与适用前提
- 聚焦 FHE Transformer 中 **$L$ 层顺序串行组合导致的层间非线性深度线性累积（$O(L)$）**，将作者前作 **结构化牛顿层并行（SNLP, Han et al. `2605.17842`）** 引入加密 Transformer 推理评估：不改变单块内部算子，而是把后 $N$ 层改为 $K$ 轮并行不动点/结构化牛顿迭代，将顺序非线性深度从 $L$ 降至 $\text{NFE} = (L-N)+K$。
- **适用前提**：需要 **SNLP 感知预训练（SNLP-aware training）** 引入辅助损失使有限 $K$ 轮迭代逼近顺序轨迹（未经训练的基线模型几乎无法降深，仅得 1.14×，§5 Table 5）；本文采用 **PyTorch 多项式仿真 + 符号 CKKS 代价模型**，**未运行真实 CKKS 密文加密**（§4.2, §6 Limitations）。

#### (2) 数学原理、精确公式/定理与证明深度
- **层间方程与结构化牛顿更新（Eq. 1–3, p.3）**：将隐状态轨迹视为非线性残差方程组 $G_l(h) = h_l - f^l(h_{l-1}) = 0$（$l=1,\dots,L$）。前 $S = L-N$ 层串行计算，后 $N$ 层在第 $k$ 轮并行求值 $\tilde{h}_l^{(k)} = f^l(h_{l-1}^{(k)})$，再施加结构化牛顿修正：
  $$h_l^{(k+1)} = \tilde{h}_l^{(k)} + A_l^{(k)}\big(h_{l-1}^{(k+1)} - h_{l-1}^{(k)}\big), \quad h_S^{(k+1)} = h_S$$
  - **IDN（Identity Newton）**：取 $A_l = I$，退化为纯加法前缀和，**FHE 乘法深度严格为 0**！
  - **HCN（Hyper-Connection Newton）**：面向 mHC 4-流架构，取 $A_l = H_{\text{mlp},l}^{\text{res}} H_{\text{attn},l}^{\text{res}}$（极小 $4\times 4$ 线性流混合），仅增极小线性操作，无非线性深度。
- **核心代价指标 NFE（Eq. 4, p.3）**：$\text{NFE}_{\text{seq}} = L$，$\text{NFE}_{\text{SNLP}} = (L-N)+K$。在每自举 15 个可用 CKKS 层的符号模型中，NFE 与自举次数比值稳定在 **0.99–1.02×**（Table 1）。
- **误差放大指标（§4.2, p.5）**：定义 $\text{Amp} = \text{PPL}_{\text{HE}} / \text{PPL}_{\text{exact}}$（各自以自身精确运算的 PPL 为分母），严格解耦“多项式近似累积误差”与“有限 $K$ 轮牛顿求解误差”。

#### (3) 数值格式、编码、尺度与比特开销
- 仿真设置（§4.2, p.4）：
  - Softmax：精确减最大值（未计 FHE 比较电路）后在 $[-20, 0]$（覆盖 99% 分位）做 $d\in\{8,10,12,14\}$ 阶 Chebyshev `exp` 近似 + 精确归一化（未计 FHE 求逆开销）。
  - RMSNorm：按 Goldschmidt 迭代次数 $n$ 建模为 $10^{-(n+1)}$ 乘性噪声。
  - Sigmoid / Tanh：分别在 $[-8,8]$、$[-3,3]$ 做 Chebyshev 近似。
  - $\text{ReLU}^2$：仿真中保持精确（仅在符号深度模型中计入深度）。
  - CKKS 算术噪声：可选叠加 $\sigma = \text{scale}\cdot 2^{-b}$ 高斯噪声（$b\in\{20,25,30,40\}$ bit）。
- 符号 CKKS 模型假设每次自举提供 **15 个可用乘法层**，单块非线性深度在 32 层总计 768（即每层 24 级，Table 1）。

#### (4) 核心算法、在线/离线开销与复杂度
- 离线阶段：需从头或在预训练期间加入 SNLP 辅助损失训练模型（并可选用 mHC 残差架构）。
- 在线阶段：每轮并行评估 $N$ 个后缀层 + 零深度 IDN 加法前缀和（或 HCN 线性混流）；总顺序深度从 $L$ 压至 $(L-N)+K$，但总计算量（吞吐/FLOPs）反而因 $K$ 轮重复评估后缀层而**放大**（从 $L$ 块次变为 $(L-N) + KN$ 块次！）。论文 §6 敏锐指出 **FHE 最优运行点 $\neq$ GPU 墙钟时间最优运行点**：例如 `n24-K8` 总计算量达 $8 + 24\times 8 = 200$ 块次（GPU 上远慢于 32 层串行），但在 FHE 中因顺序深度减半（NFE 16 vs 32），自举次数减半且精度几乎无损（$+0.1\%$）。

#### (5) 硬件/内核/系统实现
- 纯 PyTorch 仿真实现（`forward_sequential_he` 与 `forward_snlp_he` 共享同一 Chebyshev 代码；关闭近似时二者与标准前向逐比特一致，最大差 `0.0`），**无任何真实 FHE 库（SEAL/OpenFHE/Phantom/Desilo）或 GPU 密文内核实现**。

#### (6) 实验规模、模型、基准与精确量化结果
- 评测 **8 个从头训练在 ClimbMix 上的 32 层 Nanochat 模型**（4 个架构族：3B 标准/IDN、0.5B 标准/IDN、0.5B 去 x0/VE、0.5B mHC/HCN），在 **seq_len = 2048**、200k tokens（验证 1M tokens 偏差 <0.3%）上评测：
  - **符号代价（Table 1, p.5）**：顺序 NFE=32 / 53 自举 / 768 非线深度 → `n24-K4` NFE=12 / **20 自举（2.65× 缩减）** / 288 深度；`n24-K8` NFE=16 / **26 自举（2.0×）**。
  - **逐算子消融（Table 2, p.6，0.5B IDN）**：精确 PPL=13.08；仅近似 RMSNorm（1 iter）13.10（+0.2%）；仅 Sigmoid（deg 4）13.11（+0.2%）；仅 Tanh softcap（deg 4）14.76（+12.8%）；**仅 Softmax**：deg-4 崩至 480.60（+36.7×）、deg-8 168.70（+12.9×）、**deg-12 18.80（+43.7%）**；全近似 deg-12 为 18.75（+43.4%）——**证伪了“RMSNorm/Sigmoid 是主误差源”，确立 Softmax 独占误差预算**。
  - **阶数相变与 CKKS 噪声（Table 3–4, pp.6–7）**：Softmax 在 deg 8→10 发生相变，deg 12 为实用下限；CKKS 噪声从 $\infty$ 降到 20-bit（6 位十进制）对放大率**零影响**（1.419× / 1.355× 完全不变，因多项式近似误差比算术噪声大 ~10,000×）。
  - **跨模型误差放大（Table 5, p.7，deg-12）**：**全部 8 个模型上 SNLP 误差放大均低于串行**！
    - 头条 `m4`（0.5B IDN, `n24-K4`）：精确 PPL 14.07（Seq）vs 14.89（SNLP）；放大率 **1.419×（Seq）vs 1.356×（SNLP，低 6.3 pp）**；密文 PPL 19.96 vs 20.19（仅差 1.2%），自举降 **2.65×（53→20）**。
    - `m8`（0.5B mHC, `n20-K4`）：顺序放大率仅 **1.238×**（全 0.5B 最低，媲美 3B 的 1.246×），SNLP 进一步降至 **1.217×**，自举降 **2.0×（53→26）**。
    - 3B 模型比 0.5B 抗误差更强（1.246× vs 1.472×），归因于更宽隐层（2048 vs 640）稀释逐元素误差。

#### (7) 对方方案的已知局限与盲区
1. **非真实 FHE 执行，严重低估真实开销**：仿真中把 Softmax 的 max 减法、求逆归一化以及 $\text{ReLU}^2$ 均按精确处理，未计入比较/求逆电路成本与真实 CKKS 密文数/打包代价。
2. **吞吐代价未计入代价模型**：NFE 只衡量“关键路径深度（串行自举次数）”，但 `n24-K4` 使后缀 24 层的总计算量膨胀为 $4\times$（总块评估次数从 32 升至 $8+96=104$ 次，**3.25× 算力与自举总吞吐量！**）！在单 GPU/有限硬件资源下，**同时对 24 个层执行并行自举依然需要串行排队执行 $4\times 24$ 次自举**，论文将“关键路径自举次数（20）”混同为“总自举次数（未明确区分关键路径深度 vs 总并行自举工作量）”，这是一个极其隐蔽的代价模型盲区！
3. **绝对加密精度仍差**：即便采用 deg-12 Softmax，密文 PPL 依然比精确 PPL 恶化了 +36%–+44%（14.07→19.96/20.19）。
4. **必须重训模型**：不支持零训练迁移到现成开源权重（如 Llama-3-8B）。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我们之处**：
  1. **真实大尺度语言模型训练与验证**：从头训练了 8 个 **0.5B–3B 参数、32 层、seq_len=2048** 的真实语言模型（ClimbMix），而我方训练实验仅停留在 98K 参数、2 层、seq_len=32 的极小玩具规模。
  2. **极其清晰的解耦消融与洞察**：明确证明了 Softmax 独占 FHE 近似误差预算、CKKS 20–40 bit 算术噪声可忽略、大宽度（3B）与线性残差混流（mHC）天然抗误差。
- **本质重叠之处**：
  - 两者都停留在**符号 CKKS 深度模型 + 明文仿真/解析**层面（均无真实 CKKS 密文执行）；两者都接受修改/重训模型以换取加密深度缩减。
- **我方领先 / 真实窄增量之处**：
  1. **解决真正的工作量瓶颈而非仅压关键路径**：SNLP 以 $3.25\times$ 总计算量换取 $2.65\times$ 关键路径深度压缩（需要大规模多卡并行才能兑现延迟，单机下总自举工作量反而暴增），而我方 UCMC 是**单块内部原生将 `ct-ct` 深度从 28 压到 3、总深度从 36 压到 8**，**总计算工作量与关键路径深度同步严格下降**，无需用多倍冗余计算换深度！
  2. **与对方高度正交（解耦可叠加）**：论文自己在 Abstract 与 §6 明确呼吁“SNLP 是块级 FHE 友好算子设计的互补而非替代，未来应结合去掉 Softmax 的架构”。若把 UCMC 块与 SNLP 叠加，块内深度（36→8）与层间深度（$L \to (L-N)+K$）可相乘压缩。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **对 B.4 判定的影响**：`2607.04819` 并非我方 B.4 的“覆盖性先驱”，而是**层间轴（Inter-layer）上的正交补充路线**（真正覆盖块内低阶多项式替代的是我方论文已引用的 Powerformer/Zimerman/PowerSoftmax/ULD-Net）。但该文对 0.5B–3B 模型的实证进一步凸显我方 B.4 的 `U` 缺陷（我方连 0.5B 级模型的密文仿真 PPL 都没有）。
- **对方向 A 的启示**：
  1. **表 2 消融给 UCMC 路线提供了极强的间接理论背书**：Softmax 是加密 Transformer 的绝对误差黑洞（deg-12 仍恶化 +43.7% PPL），而 RMSNorm 1 次迭代仅 +0.2% PPL！这意味着在加密/原生整数芯片设计中，**优先重构 Softmax（而非死磕 RMSNorm）的 ROI 最高**。
  2. **mHC 线性残差混流**（纯线性矩阵、零非线性深度、使 0.5B 误差放大从 1.42× 降至 1.24×）可直接引入 UCMC 架构，在不增加任何 ZKML/FHE 非线性约束的前提下提升 UCMC 的语言建模质量与深度稳定性！

---

### 文献 7：`2609.12378` — THEMIS: An Open-Source End-to-End FHE Implementation for Privacy-Preserving Llama 3 8B Inference
- **作者 / 出处 / 精读范围**：Yuhang Fan, Yusi Chen, Kanyu Ye, Zhuoran Ji（山东大学网络空间安全学院），arXiv v3（14 Oct 2026），全文 13 页（已精读 **1–13 页**）。
- **⚠️ 严正精读审计告警**：本 PDF（`2609.12378v3`）存在严重的**未完稿残留**——**第 7 页 §4.1–§4.6（Themis 核心打包算法全文）与第 10 页 §5.3–§5.4（运行时与自举调度）仅有空标题、零正文**；**第 12 页 Table 10 与 §6.5 的真实端到端 FHE 困惑度被直接印为占位符 `FHE XXX XXX XXX`**！所有下文引用均严格忠于该 PDF 实际印出的章节与表格数字，绝不凭空脑补缺失的 §4 细节。

#### (1) 核心问题与适用前提
- 打造首个**开源、单张 NVIDIA H100 80 GB GPU 可运行的端到端非交互式 CKKS Llama-3-8B（全部 32 层、128-token prefill）**私密推理系统 THEMIS，重点攻克将 BERT 级 THOR 打包扩展到 Llama-3-8B 时暴露出的**宽投影明文权重在线编码爆炸瓶颈**。
- **适用前提（§3.1, p.3）**：诚实但好奇服务端；客户端本地完成分词、Embedding 查表与加密（不计入服务端 FHE 延迟）；服务端明文持有公开 Llama-3-8B 权重（不保护模型权重）；不防御恶意服务端、侧信道或访问模式泄露；当前仅评测 128-token prefill（未做自回归 decode / KV cache）。

#### (2) 数学原理、精确公式/定理与证明深度
- **逼近理论指导（§3.2.1, Eq. 1–4, pp.3–4）**：基于一致绝对误差 $E_d(f; I)$ 与 Jackson 界 $E_d(f; I) \le C_f h^s d^{-s}$（$h=(b-a)/2$）推导充分阶数 $d \ge h(C_f/\tau)^{1/s}$，指出缩小区间半宽 $h$ 与合理放松误差容限 $\tau$ 是压缩多项式阶数的双杠杆。
- **离线异常值抑制（§3.2.2, §5.1）**：复用 Park et al. [12] 的双轴治理——沿 token 轴前置公开静态 Attention-Sink 前缀缓存，沿特征轴融合 **QuaRot** [1] 正交 Hadamard 旋转进入公开权重（线上 0 额外同态开销），并在校准极值上乘以 $1.2\times$ 安全外扩因子。
- **解耦 Softmax 近似（§5.2.1, Algorithm 1, Eq. 7–8, pp.7–8）**：沿用 Cho et al. 倍增恒等式 $\text{Softmax}(2x)_i = \text{Softmax}(x)_i^2 / \sum_j \text{Softmax}(x)_j^2$，$k = \lceil\log_2 M - \log_2 \ln n\rceil$，采用宽主轨（全分数槽位算 $\exp$ 与平方）+ 窄辅轨（仅规约每行标量和 $s^{(j)}$，把高阶 invsqrt 与自举限制在极少密文上）；层间按分布动态设定 $k \in \{2,3,4,5\}$（大多数中间层 $k=2$，Layer 0–1 $k=4$，Layer 2/14 $k=3$，Layer 31 按头取上界且 $k=5$，§6.4）。
- **代价感知联合误差分配（§5.2.2–§5.2.4, Algorithm 2, Eq. 9–11, pp.8–10）**：
  - 为避免 $32\times 4$ 维连续搜索，按算子类型共享 4 个误差容限变量；先以均匀随机扰动 $e\sim U[-\tau,\tau]$ 注入模型替代反复跑 Remez，测得 $\delta_{\text{PPL}}=0.001$ 下公共容限 $\tau_c = 2.258\times 10^{-3}$（为 Park et al. 12-bit 基准 $2^{-12}$ 的 **9.25×**，Table 3）。
  - 再按代价优先级 $\pi = [\text{SiLU}, \text{RMSNorm2}, \text{RMSNorm1}, \text{Softmax}]$ 逐坐标二分搜索条件上界 $\hat{\tau}_i(\tau_{-i})$（Algorithm 2），将 SiLU 容限放松至 **$1.993\times 10^{-2}$（$2^{-12}$ 的 81.65×！）**、RMSNorm1/2 放松至 $9.881\times 10^{-3}$（40.47×）、Softmax-$e^x$ 放松至 $3.093\times 10^{-3}$（12.67×）（Table 4；Softmax-rsqrt 固定 12-bit）。
  - 最终对每层调用 Remez 搜索最小阶数 $d^*_{i,l}$。
- **Themis 打包（摘要/§1.2/§3.4/§6.2 披露轮廓，§4 正文缺失）**：跨层固定**特征优先（Feature-Major, FM）**隐状态接口消除层间重排；宽投影按物理权重页与逻辑对角线组织，使编码后的权重对角线在多 token 分片密文间复用（静态权重编码数 QKV/gate/up 降至无复用对角打包的 $1/16$，$W_O$/down 降至 $1/8$）；注意力采用 **C–$\Delta$ 布局**，$QK^\top$ 直接输出 $S_\Delta$ 供 Softmax 原位消费，Softmax 输出 $P_\Delta$ 直接供 $PV$ 消费，消除 Softmax 与 $PV$ 间重打包。

#### (3) 数值格式、编码、尺度与比特开销
- **CKKS 参数（§6.1, p.10）**：环维 $N = 2^{16}$，模链深度 37，首模数 60-bit、其余模数 59-bit，密钥切换分解数 $dnum = 5$。
- **非线性总阶数与总深度（Table 7, p.11，全 32 层合计）**：
  - 统一 12-bit：总阶数 24,448，总深度 **1,376**（平均 43.0/层：RMSNorm1 269、RMSNorm2 269、SiLU 199、Softmax-$e^x$ 160、Softmax-rsqrt 479）。
  - 联合分配后：总阶数 22,694，总深度 **1,290**（平均 **40.3/层**），其中 SiLU 32 层总阶数从 2,048 骤降至 **736**、总深度从 199 降至 **155**。
- 常规自举点单次 CKKS 算术误差约 $10^{-4}$（高配可至 $10^{-6}$），低于 $10^{-3}$–$2\times 10^{-2}$ 的多项式误差预算（§5.2.5）。

#### (4) 核心算法、在线/离线开销与复杂度
- **THOR 基线扩展到 Llama-3-8B 的瓶颈解剖（§3.4, Table 1–2, p.6，Layer 16）**：
  - 单层总时间 $59.24\,\text{s}$ 中：**线性计算占 $44.80\,\text{s}$（75.6%！）**，非线性算子仅 $5.32\,\text{s}$（9.0%），自举+RoPE+布局转换等占 $9.12\,\text{s}$（15.4%）。
  - 细拆线性层 $44.10\,\text{s}$：**明文权重打包与编码独占 $28.02\,\text{s}$（63.5%！）**（打包 10.99 s + 编码 17.03 s），原因是 THOR 页对角表示绑定太多物理属性，单层产生 **425,984 个明文权重对象**无法复用！
- **THEMIS 优化后单层瓶颈（§6.2, §6.4, Tables 5, 6, 9, pp.10–12）**：
  - Layer 0 PCMM：$41.37\,\text{s} \to \mathbf{5.32\,\text{s}}$（**7.8×**），其中 Pack/Encode 从 $30.33\,\text{s} \to 1.07\,\text{s}$（**28.3×**），占比从 73% 降至 20%。
  - Layer 0 CCMM：$12.30\,\text{s} \to \mathbf{0.82\,\text{s}}$（**15.0×**）：$QK^\top$ $9.88\to 0.34\,\text{s}$（29.1×），$PV$ $2.38\to 0.46\,\text{s}$（5.2×），SwiGLU 乘 $0.04\to 0.02\,\text{s}$。
  - **Layer 16 完整分解（Table 9，总时间 $60.87\,\text{s} \to \mathbf{11.12\,\text{s}}$，5.5×）**：
    - `gate/up-SiLU-down`：**4.32 s**（38.8%，其中 SiLU 仅 0.15 s！）
    - `Bootstrap`：**2.30 s**（20.7%）
    - `QK-Softmax-PV`：**1.40 s**（12.6%，其中 Softmax 多项式仅 ~0.13 s！）
    - `Layout conversion`：**1.27 s**（11.4%）
    - `QKV projection`：**1.09 s**（9.8%）
    - `RMSNorm`：**0.49 s**（4.4%）
    - `$W_O$ projection`：**0.24 s**（2.2%）
    - **震撼结论**：经优化后，**线性计算 + 布局转换合计仍占 >70%，自举占 20.7%，全部非线性多项式求值合计不到 8%！**

#### (5) 硬件/内核/系统实现
- 底层基于开源 GPU CKKS 库 **EasyFHE** + Python 模型转换驱动 + PyTorch + Themis 专用 GPU 打包内核。
- 实测硬件：AMD Ryzen 9 9950X CPU，128 GB 主机内存，**单张 NVIDIA H100 80 GB GPU**。

#### (6) 实验规模、模型、基准与精确量化结果
- **端到端全模型（Meta-Llama-3-8B 全 32 层，128-token prefill，单卡 H100 80 GB）**：
  - THOR 基线：**1,651.9 s**
  - **THEMIS**：**366.4 s（4.51× 提速）**，峰值显存 **58.9 GiB**（Table 11 还横向列出了参考上下文：THOR BERT-base 1×A100 602.26 s；MOAI BERT-base 1×H200 141.3 s；Park et al. Scaling Llama-2-7B 4096 含 128 加密 8×RTX 4090 85 s）。
- **模型质量（Table 10, p.12，WikiText-2 8 样本共 1,016 tokens）**：
  - Exact PPL：**12.67**（NLL 2.539）
  - Poly-only 12-bit PPL：**12.79**（$\Delta\text{PPL} = +0.122$）
  - Poly-only joint allocation PPL：**12.79**（$\Delta\text{PPL} = +0.119$）
  - **FHE 端到端 PPL**：论文印为 **`XXX`**（未完成填数；另称 1 个 128-token prefill 回归用例 3/3 次解码出预期下一 token）。

#### (7) 对方方案的已知局限与盲区
1. **严重草稿缺陷（可复现性与真实密文精度存疑）**：arXiv v3 中核心算法章节 §4.1–4.6、§5.3–5.4 全部留白，最关键的端到端密文 PPL（Table 10）为 `XXX`，无法验证 32 层累积 CKKS 自举噪声下的真实全模型困惑度！
2. **仅做 128-token Prefill**：不支持长上下文（$T=4096$）与自回归多步 token 解码。
3. **未用系数编码 PCMM（Bae et al. CRYPTO 2024）**：受限于 EasyFHE 不支持 SlotToCoeffs/CoeffsToSlots，仍全在槽域计算。
4. **静态校准区间风险**：1.2× 安全外扩系数在 OOD 输入下仍可能越界。

#### (8) 与我方方案的硬核逐维对照
- **对方碾压/领先我们之处**：
  1. **真机全尺度碾压**：在真实单卡 H100 上跑通 **80 亿参数、全 32 层原版 Llama-3-8B** 密文推理（366.4 s，58.9 GiB），Poly-only 精度损失仅 +0.119 PPL，完全免重训；我方 B.4 仅停留在纸面 1 页深度公式计数（0 行 FHE 实测代码）。
  2. **系统层瓶颈洞察降维打击**：THEMIS Table 1/2/9 揭示了真实 8B FHE 推理的物理真相——**明文权重编码、旋转与线性层才是第一大头（占 >60%–75%），自举仅占 20.7%，非线性求值不到 8%**。
- **本质重叠之处**：
  - 共同目标均为非交互式 CKKS 下降低 Transformer 密文推理代价；另外 THEMIS 引入的 **QuaRot 离线 Hadamard 旋转压离群值**与我方 Layer 0.3（`H128` 旋转）同源。
- **我方领先 / 真实窄增量之处**：
  - **单层理论深度对比**：THEMIS 全 32 层总非线性深度为 1,290（平均 40.3/层，且每层残差后均需层间自举，高 $k$ 层还需层内自举）；我方 UCMC 将单层总深度压至 **8 级（3 `ct-ct`）**，理论上在模链深度 37 的 H100 EasyFHE 参数下，可**每 2–3 层才做一次自举**，将表 9 中的 2.30 s/层自举压至 <0.6 s/层、0.49 s RMSNorm 与 0.15 s SiLU 归零，但**按阿姆达尔定律，即使全部线性层维持 THEMIS 的最速内核（~7.0 s/层），单层下限也仅能从 11.12 s 降到 ~7.5–8.0 s（最多 ~1.4×–1.5× 端到端提速，绝非深度比暗示的 4.5×–9.3×！）**。
  - **无 OOD 区间越界崩溃风险**：THEMIS 依赖静态 1.2× 校准区间拟合 Remez 多项式，OOD 输入可能导致高阶多项式爆炸；UCMC 是全局精确低次多项式（无分段、无区间拟合），不存在区间越界发散问题。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **对 B.4 判定的影响**：**坚决维持 `P / U`，并补充“阿姆达尔定律现实约束”**——THEMIS 的实测数据证明，在真实 GPU CKKS LLM（8B）中，单靠“把非线性乘法深度从 28 降到 3”在最优线性打包下最多只能砍掉 ~28% 的端到端延迟（自举 20.7% + 非线 <8%），绝不等于 4.7×–9.3× 加速；且在未实现真实 GPU CKKS 端到端执行与未缩小 UCMC 的 PPL 鸿沟前，B.4 不具备作为独立顶会核心卖点的成熟度。
- **对方向 A 的启示**：
  1. **ZKML 才是 Zero-Float / UCMC 的真正主场，而非 CKKS FHE**：在 ZKML（R1CS/Spartan）中，Freivalds 把线性层压到可忽略（0.21%），非线性与移位占 99.79%，因此 UCMC 的架构简化能直接转化为数倍乃至数十倍端到端收益；而在 CKKS FHE 中，线性层 PCMM/CCMM 无法用 Freivalds 消除，依然占 60%–75% 的总延迟！这是极具价值的**范式边界界定**（完全契合第一性原理宪章第 2 条：区分物理瓶颈适用域，不强行硬套）。
  2. **若仍要推进 FHE 方向**：必须把重心从“单点减深度”转向**“无重打包 + 系数编码/权重复用 + 低深度整数/低阶块”联合优化**，并在 Phantom-FHE 或 EasyFHE 上实测端到端延迟与密文 PPL。

---

## 2. 对 `CLAIMS_VS_PRIOR_ART.md` 的精确修正建议

基于以上 7 篇全文精读与我方 `main.tex` 核对，建议对总表 B.3、B.4 做如下精确修订：

| 编号 | 原判定 | 建议修正判定 | 原说明存在的问题 | 修正后的精确事实口径与边界 |
| :--- | :--- | :--- | :--- | :--- |
| **B.3** | `P / V`（“证据：形式；对比浮点模拟电路基线偏弱”） | **`P / V`（保留级别，全面改写证据与理由）** | (1) 现版 `main.tex` 已实装原生 ARM64 C++17 全 ZK 两阶段 BN254 $\mathbb{G}_1$ Spartan+Hyrax（Setting A 至 $d=64,T=16$，Setting B + 离线权重范围证明）及 3 种子 98K LM，不再仅是“形式”；(2) 主力基线已改为经审计的 Q10/Q16 定点 Freivalds Transformer，并非浮点模拟电路。 | **为何仍为 `P`**：素数域定点算术化（4 篇全覆盖）、Spartan+Hyrax 两阶段 CP-ZKP + RLC（ezDPS `2212.05428`）、二进平移商余检查（JSTprove `2510.21024`）、以及 **BN254 素数域跨多乘延迟右移 Precision Cut**（Bionetta `2510.06784` §4.2）均有直接先驱。<br>**为何仍为 `V`（兼 `U`）**：(1) **未与外部真实 SOTA 证明器（UltraGroth/EZKL/JSTprove/zkLLM/DeepProve）同台实测**，仅对比自研逐比特分解基线；(2) UCMC 自身 98.5% R1CS 约束耗在逐比特移位分解上，未吸收 Bionetta LogUp 分块查表（$O(b/w)$）；(3) 98K 2 层 LM 上付出 **+17.2%–39.9% PPL 代价**（非无损）。<br>**真实窄增量**：面向**因果序列模型**的零非线性 LUT 块级归纳 Shift-Collapse（含精确 Largest-Remainder 非负核与 $s=0$ 融合残差移位证明）+ 透明无 SRS 的 Setting B 双向私有两阶段 Spartan+Hyrax（Libra $\Fp^*$ 掩码、零明文求值、不相交子域绑定）。 |
| **B.4** | `P / U` | **`P / U`（维持，加注阿姆达尔定律现实约束与 `V` 风险）** | 原表未点明真实 GPU FHE 系统的线性层主导瓶颈，容易高估“深度 28→3”的端到端价值。 | **为何为 `P`**：块内低阶多项式替代已有 Powerformer/Zimerman/PowerSoftmax/ULD-Net；冻结权重自动降深与端到端 8B 已有 ATLAS（`2607.23478`）与 THEMIS（`2609.12378`）；层间降深已有 SNLP-FHE（`2607.04819`，与我方正交）。<br>**为何严重 `U`**：我方 §5.5 仅为纸面深度计数 + 1D BFV/BGV $\Delta^9$ 障碍，**零真实 CKKS 密文执行、零打包/旋转建模、零密文精度**。<br>**关键物理现实约束**：THEMIS（H100 366.4 s 跑通 32 层 Llama-3-8B）与 ATLAS（RTX 4090 跑通 BERT）实测表明，线性层+打包/编码+布局转换占 59%–75%，自举仅占 ~21%，非线求值 <8%；在 CKKS 中无法用 Freivalds 消除线性层，单靠删非线性即使零损耗端到端也受阿姆达尔定律上限约束（~1.4×–1.5×），且须承担重训与 PPL 损失。 |

---

## 3. 方向 A（下一代原生整数芯片与理论发文）可执行启示

1. **ZKML 论文（S&P / CCS / USENIX Security 冲刺）的三项最高 ROI 动作**：
   - **动作 1（消灭自身 98.5% 瓶颈）**：直接吸收 Bionetta（`2510.06784`）的 $w$-bit 分块 LogUp 思想（或透明 Lasso/LogUp），用单一 8-bit/12-bit 通用字节查表替代我方两处残差移位的 70-bit 逐比特布尔分解——**保持 0 非线性表、透明无 SRS、完整 Setting B 私有权重**，同时把 UCMC R1CS/查表成本再降一个量级。
   - **动作 2（补齐真实外部对手对照）**：至少在相同 $(d=64, T=16)$ 或 nanoGPT（250K）尺度上与开源 **EZKL**（`2402.02675`）和 **JSTprove/Expander**（`2510.21024`）跑通同机实测，以真实壁钟时间/内存/PK 大小替代仅对自研基线的比较。
   - **动作 3（缩小 UCMC 质量鸿沟）**：引入 `2607.04819` 证实对加密/低深度极友好的 **mHC 线性残差流混合**（纯线性、零非线性约束、显著降低误差放大）以及蒸馏训练，把 98K/10M 级 PPL 差距从 +17%–40% 压到可接受区间；并将 `2607.23478`（ATLAS）的分层搜索用于探索“极少数层保留近似 Softmax + 主体层用 UCMC”的 Pareto 混合架构。
2. **FHE 定位果断降权与精准聚焦**：
   - 在 S&P 稿中将 B.4 诚实降格为“架构兼容性与 BFV 精确移位不可能定理（$\Delta^9 f(119)=1$）的辅助观察”，**切忌将“28→3 深度”包装为 9× 端到端 FHE 加速**；明确指出 ZKML（Freivalds 消除线性层）与 CKKS FHE（线性 PCMM/CCMM 主导）在阿姆达尔瓶颈上的根本物理差异。
3. **芯片微架构启发**：
   - 对比 7 篇论文可见，密码学验证（ZKML）与同态加密（FHE）的算术瓶颈高度分裂：ZKML 依赖**大素数域 MSM/sumcheck + 极低非线性/范围检查位宽**，FHE 依赖**高吞吐 NTT/RNS 模乘 + 权重编码复用 + 旋转带宽**。下一代原生整数芯片若要兼顾可验证推理，应优先把 **Radix-16 精确结合律累加 + 无溢出残差二进移位（Shift-Collapse）** 确立为推理与 ZKML 共享的统一 ISA 语义（确保硬件执行与 ZK 见证逐比特等价、0 漂移），而不必为了迎合 CKKS 近似浮点语义去妥协纯整数 ISA。

---

## 4. 横向对比总表（我方方案 + 本单元全部 7 篇论文 × 核心维度）

| 系统 / 文献 | 领域 & 目标模型 | 隐私与威胁模型 | 核心算术化 / 密码学后端 | 数值格式与非线性处理 | 关键深度 / 约束 / 复杂度指标 | 硬件与真实端到端吞吐/延迟 | 模型精度 / 质量结果 | 核心局限与对我方启发 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **我方 `Zero-Float ZKML` (`main.tex`)** | ZKML + FHE 解析；自研纯整数因果序列块 `UCMC-Ω v2` | Setting A（公开 $W,X$）& Setting B（私有 $C_W, C_X$）；恶意证明者；透明无 SRS | 两阶段全 ZK **Spartan-NIZK + 隐藏 Hyrax**（BN254 $\mathbb{G}_1$，Libra $\Fp^*$ 掩码，不相交子域）；FHE 仅纸面 CKKS 解析 | Radix-16 `E8M0` + `int16` Q10；**0 非线性 LUT**；双线性混合/门控 + 2 处融合残差移位（Shift-Collapse，BN254 余量 114.6 b） | 编译 R1CS 少 $5.38\times$–$6.91\times$；解析 $T=4096$ 少 $69\times$–$70.4\times$；Plonkish LUT 行少 $43.5\times$–$820\times$；纸面 CKKS `ct-ct` 28→3（总 36→8） | Apple M3 Pro C++17：Setting A $(64,4,128,16)$ 证 **412.8 ms** / 验 **148.6 ms** / 证 39.7 KiB；Setting B $(32,4,64,16)$ 证 **268.2 ms**（离线权重范围证 233.5 ms）；**FHE 0 实测** | 98K 2 层 LM（3 种子）：PPL 逊于同参定点 Transformer **+17.2%–39.9%**；2D Pareto 支配 9.3K Transformer | 98.5% 约束耗在逐比特移位分解；缺外部 SOTA 证明器实测；FHE 纯纸面未计线性层瓶颈 |
| **1. ezDPS (`2212.05428`)** | ZKML 经典多阶段流水线（DWT + PCA + 多类 RBF-SVM）+ zkPoA | 服务端私有模型 $W$，客户端**明文**输入 $x$；恶意服务端 / 半诚实客户端；透明无 SRS | `libspartan` (`SpartanDL`：Hyrax PCS + Curve25519 Ristretto + 逐轮点积 ZK) | 64-bit 有符号定点（Q31.32），RBF 指数小数截断 20 bit；自研 `Exp`/`GT`/`Max`/`Abs` R1CS gadget | DWT $O(\log n)$（Split+RLC）、PCA $O(n)$（RLC）、SVM $O((l+d)S+lC)$；比朴素电路快 $6.75\times$–$1,842\times$ | Intel i5 4 核 16 GB 单线程：LFW 2048 类证 **6,977 s** / 验 **9 s** / 证 **4.41 MB**；UCR-ECG 证 321–518 s；zkPoA 64 样本证 171–226 MB | 定点较浮点掉点 1%–2%；但模型本身极弱（CIFAR-100 100 类仅 24%） | 仅限浅层经典 ML；Spartan+Hyrax+RLC 两阶段范式是我方直接先驱 |
| **2. Verifiable Eval / EZKL (`2402.02675`)** | 通用 ZKML 可验证模型评测（任意 ONNX：回归/SVM/RF/MLP/CNN/VAE/LSTM/nanoGPT） | 私有模型权重 $H(W)$，公开输入与 ONNX 结构；需 Powers of Tau SRS | **EZKL**（修改版 **Halo2 Plonkish + LogUp 查表 + KZG**） | 校准定点算术 + LogUp 固定列查表；支持朴素打包 / 通用聚合 / 隐私准确率聚合 | 约束随 MACs 线性增长；nanoGPT (250K) 达 **9.40M 约束**，PK 膨胀至 **219 GB** | 10 核 Xeon + **1 TB RAM** CPU：Small CNN 证 3.1 s；VAE (1.07M) 证 142 s (16 GB PK)；**nanoGPT (250K) 证 2,781 s** / 验 2.69 s / 证 0.7 MB / VK 4.2 KB | 量化误差“数个百分点”可校准；主打评测真实性与“先预测后证明”抽查 | 250K 参数即撞 219 GB PK 内存墙；反证无巨型 PK 透明路线必要性 |
| **3. JSTprove (`2510.21024`)** | 开发者友好 ONNX→GKR CLI 流水线（Conv2D / GEMM / ReLU / MaxPool CNN） | 输入隐私 + 计算完整性；透明 GKR + PCS | Polyhedra **Expander**（GKR + sumcheck）+ ECC Rust 前端 | 全局二进定点 $\alpha=2^s$；平移商余检查 + 逐标量比特分解；MatMul+ReLU 复用 MSB 符号位 | 未用 Freivalds、未用查表；4.34M–7.74M 约束（depth 1–16）；ECC `totalCost` 线性预测耗时 ($R^2>0.88$) | Apple M3 Max (14 核 36 GB)：$d=16$ CNN 编译 **603 s (26.5 GB)** / 证 **16.77 s (8.2 GB)** / 验 **11.08 s (6.6 GB)** / 证 218 KB；$h=112$ (3.22M) **编译 OOM** | **未评测模型任务精度** | 朴素逐标量电路极易 OOM，验证极慢；但证明后端 Expander 本身吞吐高 |
| **4. Bionetta (`2510.06784`)** | 移动端客户端 zkML + 原生 EVM 链上验证（MNIST/LeNet5/VGG11/ResNet18/MobileNetV2） | **模型权重必须公开**，客户端输入私有；每电路专用 Trusted Setup（GGM+ROM） | **UltraGroth**（多轮 1QAP Groth16 + **LogUp** 查表）+ Rapidsnark / `imp1` | BN254 二进定点 $Q_\rho$ + **§4.2 跨多乘延迟右移 Precision Cut**；仅分段线性激活（ReLU 免费截断）；$w$-bit 分块查表 | 固定权重矩阵乘 **0 约束**；$L$ 次范围检查压至 **$O(2^{w+1}+bL/w) = O(N/\log N)$**；ResNet18 仅 1.16M 约束 | Xeon 16 核：**ResNet18 证 14.1 s / 验 15 ms / 证 0.88 KB / RAM 0.75 GB**；**iPhone 14 Pro：ResNet18 13.6 s (700 MB)，MobileNetV2 22.96 s (1.7 GB)** | $10^5$ 随机输入相对误差 $\varepsilon_{15}=5.2\times 10^{-3}$, $\varepsilon_{60}=9.4\times 10^{-7}$ | **不支持私有权重与 Transformer**；但其 §4.2 延迟移位与我方重叠，UltraGroth LogUp 分块对冲我方 98.5% 移位瓶颈 |
| **5. ATLAS (`2607.23478`)** | 非交互式 CKKS FHE Transformer 逐层多项式近似自动搜索（BERT-Base / ViT-Base / LLaMA3-8B） | 诚实但好奇服务端；客户端加密输入，服务端明文冻结预训练权重；128-bit CKKS | **Phantom-FHE (GPU)** & **Desilo-FHE (GPU/CPU)**；两阶段 NSGA-II + 10 样本/早层代理 + 8 GPU 搜索 | $N=2^{16}, D=28, K=14$；逐层异构 Chebyshev 多项式（Paterson-Stockmeyer）+ 迭代 Softmax；免重训 | 搜索空间 $10^{85}$–$10^{228}$，1 小时内完成；BERT 深度 $1,212\to 771$–$845$（$-30\%$–$-36\%$）；LLaMA3-8B 深度 $3,104\to\sim 2,300$（$-25\%$–$-27\%$） | RTX 4090 48 GB：BERT Desilo GPU **288–315 s**（$-35.6\%$–$-41.1\%$，Phantom 779 s 中 **MM 占 460 s**）；ViT **2,259 s**（$-14.9\%$）；LLaMA3-8B 未测密文延迟 | BERT SST-2 **93.23% 无损**；ViT ImageNet-1K **80.29% vs 80.32%**；LLaMA3-8B 3 MMLU 子集持平 | 绝对深度仍高达 771–2,300 级；固定单样本 Softmax 常数有 OOD 风险；证实 MM 占 59% 主导瓶颈 |
| **6. Layer-Parallel / SNLP-FHE (`2607.04819`)** | FHE Transformer 层间顺序深度压缩（8 个 32 层 0.5B–3B Nanochat，seq_len=2048） | 诚实但好奇服务端（仅符号 CKKS 模型 + PyTorch 仿真，**0 真实密文执行**） | 结构化牛顿层并行（IDN $A_l=I$ 零乘法深度 / HCN mHC 4 流线性修正） | Chebyshev Softmax（deg 8–14，$[-20,0]$）、噪声模拟 RMSNorm、精确 $\text{ReLU}^2$；需 SNLP 感知训练 | $\text{NFE} = (L-N)+K$：32→12，符号自举 **53→20（2.65×）**，非线深度 768→288；但总计算量膨胀至 $3.25\times$ | **纯 PyTorch 仿真，无真实 FHE 实测时间** | 0.5B IDN `n24-K4` 密文 PPL 差串行 1.2%，误差放大 **1.356× vs 1.419×**（mHC 最低 1.217×）；deg-12 Softmax 仍致 +36%–44% PPL 退化 | 忽略 Softmax 比较/求逆与总自举工作量膨胀；证实 Softmax 独占误差预算且 mHC 天然抗误差；与我方块内压缩正交 |
| **7. THEMIS (`2609.12378`)** | 首个开源单卡 GPU 端到端 CKKS **Llama-3-8B（全 32 层，128-token prefill）** | 诚实但好奇服务端；客户端明文预处理后加密，服务端明文公开权重 | **EasyFHE (GPU)** + Feature-Major / C–$\Delta$ 打包 + QuaRot 离线旋转 + 联合误差分配 | $N=2^{16}$, 模链深度 37 (60/59-bit)；Remez 极小极大 + 宽/窄轨倍增 Softmax；SiLU 容限放宽 81.65× | 全 32 层非线总深度 **1,290**（平均 40.3/层）；PCMM 提速 7.8×（编码快 28.3×），CCMM 提速 15.0× | **1× NVIDIA H100 80 GB**：全 32 层 **366.4 s**（vs THOR 1,651.9 s，**4.51×**），峰值显存 **58.9 GiB**；Layer 16 11.12 s（**线性+布局 >70%，自举 20.7%，非线 <8%**） | WikiText-2 Poly-only PPL **12.79 vs Exact 12.67 (+0.119)**；**端到端 FHE PPL 栏在 v3 PDF 中为占位符 `XXX`！** | **v3 PDF §4 与 §5.3–5.4 留空且 FHE PPL 缺失**；但其真实剖面数据直接用阿姆达尔定律封顶了我方 B.4 仅删非线性的端到端收益 |
