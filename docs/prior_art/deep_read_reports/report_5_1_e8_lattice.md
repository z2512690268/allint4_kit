# Family 3（Claim 5.1：`Carry_E8` 进位嵌套格量化）全文献逐页精读与硬核对照审计报告

> **审计口径声明**：本报告严格遵守零幻觉、零吹捧、实事求是原则。所有引用的论文定理/引理/定义编号、公式、表格数字、模型规模、吞吐实测与页码均直接来自逐页 `read_file(page_text)` 实读原文；对我方 `Carry_E8` 的所有代码、边界与宣称核验均直接来自仓库与实验脚本实读源码。

---

## 0. 文献与源码覆盖核验 + 我方 `Carry_E8` 现状基线审计

### 0.1 已读页数与文件核验表

| # | 文件 / 论文简称 | 完整标题与作者/机构 | 总页数 | 已读页范围 | 核验状态 |
| :-: | :--- | :--- | :-: | :-: | :-: |
| 1 | `2502.09720.pdf` (**NestQuant**) | *NestQuant: Nested Lattice Quantization for Matrix Products and LLMs* (Savkin, Porat, Ordentlich, Polyanskiy; MIT / HUJI; arXiv:2502.09720v3 / ICML 2025) | **23 页** | 1–23（含 App. A–J，含 App. C/D/E CUDA 核） | 100% 读完 |
| 2 | `2402.04396.pdf` (**QuIP#**) | *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* (Tseng, Chee, Sun, Kuleshov, De Sa; Cornell; ICML 2024 / arXiv:2402.04396v2) | **27 页** | 1–27（含 App. A–G，含 App. C.2 CUDA 核） | 100% 读完 |
| 3 | `2603.11021.pdf` (**LLVQ / Leech**) | *Leech Lattice Vector Quantization for Efficient LLM Compression* (van der Ouderaa, van Baalen, Whatmough, Nagel; Qualcomm AI Research; arXiv:2603.11021v2) | **26 页** | 1–26（含 App. A–J，含 App. C CUDA 核与 App. I Spherical GPTQ） | 100% 读完 |
| 4 | `2610.15384.pdf` (**E8 KV**) | *E8 Lattice Key Quantization for Low-Bit KV-Cache Compression* (Nedelkoski, Acker, Becker, Scheinert, Kao; TU Berlin / logsight.ai; NeurIPS 2026 Workshop / arXiv:2610.15384v1) | **12 页** | 1–12（全文） | 100% 读完 |
| 5 | `2610.27699.pdf` (**E8-QAT**) | *E8-QAT: Efficient 2-Bit Quantization-Aware Training with Implicit Lattice Codebooks* (Lei, Huang, Zhang, Li, Song, Wu, Yu, Zhu, Li; PKU / CityU / Tencent; arXiv:2610.27699v1) | **17 页** | 1–17（含 App. A–D） | 100% 读完 |
| — | **合计 PDF** | **5 篇近邻核心论文** | **105 页** | **105 / 105 页** | **全文覆盖** |
| A | `h20_p2_e8_mmlu.py` | 我方 `Carry_E8` 真实 LLM MMLU-1000 对照验证脚本 | 233 行 | 1–233 行 | 全文核验 |
| B | `exp_p2_nested_e8_d4.py` | 我方 CPU 端 `Z1/D4/E8` 单元整形、32-bit 商群双射与 Q32 合成验证脚本 | 352 行 | 1–352 行 | 全文核验 |
| C | `allint4-kit-repo/README.md` | 仓库首页 §5.1 第 3 条与 §5.2 文献对标表 | 251 行 | 相关段落全读 | 全文核验 |

### 0.2 我方 `Carry_E8` 真实实现基线审计（去水分还原）

核查 [`h20_p2_e8_mmlu.py`](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/h20_p2_e8_mmlu.py)、[`exp_p2_nested_e8_d4.py`](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/exp_p2_nested_e8_d4.py) 与 [`README.md`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/README.md#L141-L169) 源码后，必须先明确我方当前真实交付水位（避免在对照中自欺欺人）：

1. **数学构造与编码算法**：
   - 使用 $E_8 / 16^S E_8$ 多层嵌套 Voronoi 商群，平移破平局偏移 `A_E8_TIE = [0.0011, 0.0023, 0.0037, 0.0053, 0.0071, 0.0113, 0.0137, 0.0173]`（保证 $0 \in 16\mathcal{V}(E_8) + a_{\text{tie}}$ 且所有 $E_8$ 格点不落边界平局）。
   - 每组 $G=128$ 权重先乘以固定 $H_{128}$ Walsh-Hadamard 矩阵，再切分为 16 个 8 维向量共享 **1 个 `E8M0` 纯 2 次幂指数** `exp0`（初始由 `max_norm / (8*sqrt(2))` 定界，再向下试探收紧 3 次确保 16 个 8D 向量全部无溢出落入 $16\mathcal{V}(E_8)+a_{\text{tie}}$）。
   - **自底向上进位编码**（`h20_p2_e8_mmlu.py` L94–L118）：令 `max_s = max(slices, 2)`，先在最细粒度 $\delta_{\text{fine}} = 2^{\text{exp}_0}/16^{\text{max\_s}-1}$ 上执行一次 $Q_{E_8}$，随后从 $s=\text{max\_s}-1$ 到 $1$ 逐层做 `carry = Q_E8((cur - a_tie)/16)`、`digits[s] = cur - 16*carry`，若顶层溢出则 `exp0 += 1` 重算。由此保证**离线编一次 $S=2$，推理时丢弃 `digits[1]` 即为精确前缀 $S=1$**，且严格保留精确零点 `0`。
2. **必须揭露的 4 项代码/宣称真实缺口**：
   - **缺口 1（`README.md` 严重遗漏直接先驱 NestQuant）**：`README.md §5.2`（L169）“嵌套渐进晶格位平面 (`E8`)”一行列举了 Conway–Sloane、QuIP#、Leech VQ、E8 KV、E8-QAT，**完全漏掉了 `NestQuant (arXiv:2502.09720, ICML 2025)`**——而 NestQuant 恰恰是把 Conway–Sloane Voronoi 码 $E_8/qE_8$（含 $q=16$、$2E_8 \subset \mathbb{Z}^8$ 整数化、`uint32` 打包与 `__dp4a` CUDA 解码核）做到 W4A4KV4 LLM 的最直接先驱！
   - **缺口 2（真实 LLM 验证仅为“假量化”模拟）**：`h20_p2_e8_mmlu.py` 仅将权重反量化回 `BF16`（L124：`W_rec.to(dtype=orig_dtype)`）跑标准 BF16 前向，**从未在 LLM 上运行过 32-bit 商群编码打包、解码核或 `Q32` 累加**；32-bit nibble 双射与 `0-ULP Q32` 仅在 CPU 脚本 `exp_p2_nested_e8_d4.py` 的 1024 维随机合成向量上验证过（L236–L259）。
   - **缺口 3（无 Hessian/LDLQ、无激活/KV、无 2-bit、无融合内核、仅 MMLU-1000）**：`Carry_E8` 仅做了 **Weight-only RTN**（4.0625 b/dim 的 $S=1$ 与 8.0625 b/dim 的 $S=2$，含每 128 元素 8 bit `E8M0` 开销），在 1,000 题 MMLU 子集上对比同为 RTN+`E8M0` 的标量 `Classic_Z1` / `Centered_Z1`，无任何 PPL、全量 MMLU-14042、低比特（2–3b）或吞吐实测。
   - **缺口 4（硬件位宽硬冲突——与方向 A `INT4×INT4` 阵列不兼容）**：这是最致命的第一性原理发现。虽然 `Carry_E8` 压缩索引是 `4.000 b/dim`（每个 8D 向量 8 个 4-bit nibble），但 $E_8$ 含半整数且 $16\mathcal{V}(E_8)$ 的外接半径为 $16$，整数化后 $2\cdot\text{digits}[s] \in 2E_8 \subset \mathbb{Z}^8$ 的单维坐标范围高达 **`[-30, +30]`（需要 6–7 bit 有符号整数，落入 `INT8` 通道，绝非 4-bit `INT4`！）**。它**无法**像标量无洞 Radix-16 位平面那样直接喂入 `rtl_ucmc_npu` 的均质 `INT4×INT4` MAC 阵列。

---

## 1. 论文 1：`2502.09720.pdf` — NestQuant（ICML 2025 / arXiv:2502.09720v3）

**作者**：Semyon Savkin, Eitan Porat, Or Ordentlich, Yury Polyanskiy（MIT / Hebrew University of Jerusalem）  
**页数核验**：23/23 页全文精读（正文 pp. 1–11，参考文献 pp. 12–13，附录 A–J pp. 14–23）。

### 九维逐项审计

1. **晶格选择与数学构造**
   - 基于 Conway & Sloane (1983) **自相似嵌套 Voronoi 码**（Definition 4.1, p. 7）：选 8 维 Gosset 格 $\Lambda = E_8 = D_8 \cup (D_8 + \tfrac{1}{2})$，嵌套比 $q \in \mathbb{N}$，码本 $\mathcal{C} = E_8 \cap (q\mathcal{V}_{E_8}) \cong E_8 / qE_8 \cong (\mathbb{Z}/q\mathbb{Z})^8$，码本大小 $q^8$，率 $R = \log_2 q$。
   - 理论根基直接挂靠 Ordentlich & Polyanskiy (2024) 矩阵乘法信息论下界 Eq. (1)–(2)（p. 3）：$\mathbb{E}(X^\top Y - \widehat{X^\top Y})^2 \ge n\Gamma(R)$（$R^* \approx 0.906$），Remark 2.1（p. 3）指出最优晶格量化器同时最小化误差协方差矩阵的迹与 Frobenius 范数。
   - $E_8$ 归一化二阶矩 $G(E_8) \approx 0.0716821 \approx 1.2243/(2\pi e)$，相对 $\mathbb{Z}$（$G(\mathbb{Z})=1/12$）具 $1.16\times$（$+0.654\text{ dB}$）颗粒增益，且在高维下 $\mu(r\mathcal{V}_{E_8})$ 远超超立方体整形（SpinQuant 存在 $O(\ln d)$ 乘性间隙，p. 6，Fig. 5 p. 14）。
   - 为在硬件中避免半整数，Appendix E（p. 17）直接采用 **$2E_8 \subset \mathbb{Z}^8$ 的整数生成矩阵 $G$**（将 $G$ 分解为 4 个稀疏/常列矩阵之和，p. 18），使编解码与点积全部在整数域完成。

2. **旋转/去相关与尺度管理**
   - 旋转（§4.3, p. 7）：若 $n=2^k$ 用 Sylvester Hadamard；否则分解 $n=2^k m$ 用 $H_1 \otimes H_2$（附录 H Table 7 p. 22 消融证明 $H_1\otimes H$ `6.663` 优于 Fourier `6.773` 与 $S\otimes H$ `6.770`）。与权重合并且在线作用于激活、Query 和 Key（Fig. 4, p. 9）。
   - 尺度与防过载（§3 p. 6，§4.2–4.4，App. F pp. 19–21）：行级 $L_2$ 归一化 $s = \|A_i\|_2$ 后，对每个 8D 块使用 **$k$ 个不同尺度 Voronoi 码本的并集** $\mathcal{C} = \bigcup_{t=1}^k \beta_t (E_8 \cap q\mathcal{V}_{E_8})$（主实验 $k=4$，由 App. H.1 Fig. 8 p. 22 确定）。用**动态规划**（Algorithm 6, p. 21）基于 First-$\beta$ 策略在离线校准集上精确求最优 $\{\beta_t\}$（Table 5 p. 20 验证 $K=4$ 时 First-$\beta$ RMSE `0.0798` 与 Opt-$\beta$ `0.0795` 几乎无差），并加 $3.0/q$（权重）与 $4.0/q$（激活/KV）防过载余量（App. G, p. 21）。
   - 精确零点：$\mathbf{0} \in q\mathcal{V}_{E_8}$ 自然保留精确零点。但 $\beta_t$ 与 $s$ 为任意浮点/校准常数，**非 `E8M0` 2 的幂次**。

3. **有效比特率与多精度/逐次精化支持**
   - 有效比特率 $R_{\text{eff}} = \log_2 q + \frac{1}{8}H(\beta)$（压缩后）或 $\log_2 q + \frac{1}{8}\log_2 k$（无压缩）。Table 1 & 3（pp. 2, 10）：$q=14, k=4$ 为 **`3.99` bits**（zstd 压缩 $\beta$ 索引）/ **`4.06` bits**（无压缩）；硬件核 `NestQuantM` 取 $q=16, k=4$ 为 **`4.25` bits**（Table 4, p. 19）。同时支持连续调节 $q \in \{7, 8, 10, 12, 14, 16\}$ 覆盖 `2.98`–`4.25` bits（Table 3 p. 10，App. J p. 23）。
   - **不支持多切片渐进位平面截断**：改变精度必须换 $q$ 重新编码，无法从单份物理布局 $O(1)$ 零拷贝丢弃精修切片。

4. **编解码算法复杂度与硬件内核**
   - 编解码复杂度与 $q$ 无关（$O(d)=O(8)$）。标准编码（Algorithm 1 & 5, pp. 7, 15–16）需 `argmin`/`argmax` 修偶校验；为消除 GPU 上的 `argmin`/`argmax` 瓶颈，**Appendix D（pp. 16–17）提出 `NestQuantM`**：编码仍用精确 $Q_{E_8}$，但**解码端强制翻转第 1 维（`pos = 1`）**，并用 **Lemma D.1** 严格证明平移等变性 $f(x+v)=f(x)+v\ (\forall v\in E_8)$，从而零颗粒误差损失地完成商群解码！
   - **Appendix E（pp. 17–19）给出完整 CUDA 核**：将 8 个 4-bit 索引压进 1 个 `uint32_t`，`G_q_fast` 用 `__vadd4` + `__dp4a` 算 $Gc$，`decode_nestquant` 用位掩码（`0x1F1F1F1F`/`0xE0E0E0E0`）、`__vsub4`、`__vadd4`、`__vabsdiffs4`（无 `round`、无分支循环）直接解出 8 个 8-bit 整数坐标（编码为两个 `uint32_t`），再乘以 2-bit 字典查出的 $\beta$ 做点积（Algorithm 4, p. 8）。
   - **A100 `8192×8192` GEMV 实测（Table 4, p. 19）**：FP16 `97 µs`，`NestQuantM (4.25b)` **`60 µs`**（快 FP16 `1.62×`，快 QuIP# 4b `~75 µs`），但仍比 `int4 uniform`（**`31 µs`**）慢 **`1.94×`**！

5. **覆盖对象**
   - **全栈 PTQ：W-only、W+KV、W+A+KV（全 4-bit `W4A4KV4`）**，并专门提出 **QA-LDLQ（Lemma 4.2, Eq. 6–9, pp. 9, 14–15）** 解决激活量化噪声被权重放大导致的崩塌（Llama-3-70B Layer 0 `v_proj` 噪声放大比达 $\sim 157$，原版 LDLQ 直接给出 $\text{PPL} \sim 10^4/\infty$，QA-LDLQ 令 $\tilde{W}=WH(H+J)^{-1}$ 并用 $H+J$ 跑 LDLQ 彻底修复）。不做 QAT/微调（§4.6 明确声明不微调以凸显基础原语）。

6. **实验规模与精确数据**
   - 覆盖 Llama-2（7B / 13B / 70B）、Llama-3（8B / 70B）、Llama-3.2（1B）。
   - **Llama-3-8B（Table 1 & 2, pp. 2, 10，WikiText-2 ctx=2048，FP16=`6.14` / Zero-shot Avg=`0.73`）**：
     - W4A16KV16：NestQuant `6.31` / `0.72`（NestQuantM `6.35`；无 LDLQ `6.528`，Table 6 p. 21；SpinQuant `6.5` / `0.72`；OstQuant `6.53`）。
     - W4A16KV4：NestQuant `6.37` / `0.72`（NestQuantM `6.49`；SpinQuant `6.6` / `0.70`）。
     - **W4A4KV4**：NestQuant **`6.63`** / **`0.71`**（NestQuantM `6.82`；无 LDLQ `6.849`；SpinQuant `7.3` / `0.68`；OstQuant `7.29`；QuaRot `8.16`/`8.4` / `0.67`）——把与 FP16 的 PPL 差距压掉 $>55\%$！
   - **Llama-3-70B（Table 2, p. 10，FP16=`2.86`）**：W4 `3.14`，W4KV4 `3.19`，**W4A4KV4 `3.61`**（vs OstQuant `4.01`，QuaRot `6.66`）。
   - **Llama-2-7B/13B/70B W4A4KV4（Table 2）**：`5.67 / 5.03 / 3.49`（FP16 `5.47 / 4.88 / 3.32`），超越此前 `W4A4KV16` SOTA。
   - **Llama-3.2-1B（Table 8, p. 22，FP16=`9.749`）**：`q=14` W `10.061`、W+KV `10.529`、W+KV+A `11.197`。
   - **3-bit `q=7, k=4`（`2.98b`, App. J p. 23）**：W3A3KV16 报告 Llama-2-7B `8.25`、Llama-3-8B `6.33`（注：原文表两列数值疑似左右写反，审计照实记录并标疑）。

7. **双方各自的物理硬限制**
   - **NestQuant 的硬限制**：(a) 在线激活/KV 编码必须尝试 $k=4$ 个 $\beta$ 并跑 $Q_{E_8}$ 编码，编码开销远高于标量；(b) 解码端即便砍掉 `argmin/argmax`（NestQuantM），`8192×8192` GEMV 仍需 `60 µs`（标量 INT4 的 `1.94×`），成为计算/解包瓶颈；(c) 依赖浮点 $s$ 与非 2 次幂 $\beta$，无 `Q32` 结合律确定性；(d) 单层码本无多切片渐进截断能力；(e) $q=14$ 非 2 次幂，非对齐位流在硬件上需 zstd/熵编码或退化到 $q=16$（`4.25b`）。
   - **我方 `Carry_E8` 的硬限制**：(a) 因 $\mathcal{V}(E_8)$ 非自相似 reptile，只能离线自底向上进位编码，**彻底丧失在线流式追加与在线激活/KV 编码能力**；(b) 每 128 维（16 个 8D 块）仅共享 1 个 2 次幂 `E8M0`，任一离群 8D 子块即可把整块尺度抬高 $2\times$（白亏 6 dB），防过载效率远逊 NestQuant 的每 8D 块 4-$\beta$ 并集；(c) 解码输出 $2\cdot\text{digits}[s]$ 占 6–7 bit，无法直驱 `INT4×INT4` 硬件阵列；(d) 目前无 CUDA/Triton/RTL 核、无 QA-LDLQ。

8. **逐维硬核对照（NestQuant vs 我方 `Carry_E8`）**
   - **他们远超我们的维度**：几乎全维度碾压！他们同样使用 $E_8/qE_8$ Voronoi 码与 $2E_8 \subset \mathbb{Z}^8$ 整数化，但已做到 **W4A4KV4 全栈 + QA-LDLQ + 70B 验证 + `NestQuantM` Lemma D.1 数学降维 + 完整 `__dp4a` CUDA 核 + A100 实测**；在更低比特率（`3.99b` vs 我方 `4.0625b`）下 Llama-3-8B W4 PPL 仅掉 `+0.17`，且全 W4A4KV4 仍优于 SpinQuant W4A4KV16。
   - **我方的窄增量**：仅限于两点极窄的差异化：(1) **多切片进位嵌套前缀截断**（$E_8 / 16^S E_8$ 单份物理布局支持 $S=2 \to S=1$ 零拷贝截断，且保证 $+24.08\text{ dB/片}$ 无洞增精）；(2) **全 2 次幂 `E8M0` + `0-ULP Q32` 严格结合律累加**（但目前仅在 1024 维合成 CPU 脚本验证，未接入真实模型）。

9. **对方向 A（原生整数 NPU/ASIC）的启示**
   - NestQuantM 已经在 GPU 上替我们把“$E_8/16E_8$ 整数解码的工程天花板”探明了：**即便把 `argmin/argmax` 全砍掉（Lemma D.1），单切片解码 + 点积仍比标量 INT4 慢 `1.94×`**，且其 `G_q_fast` + `decode_nestquant` 输出的是 `int8` 通道（6–7 bit 有效值），不是 `int4`。若方向 A 坚持均质 `INT4×INT4` 阵列，采用 `Carry_E8` 会直接破坏“单一 INT4 原语”的核心硬件优势。

---

## 2. 论文 2：`2402.04396.pdf` — QuIP#（ICML 2024 / arXiv:2402.04396v2）

**作者**：Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa（Cornell University）  
**页数核验**：27/27 页全文精读（正文 pp. 1–9，参考文献 pp. 10–11，附录 A–G pp. 12–27）。

### 九维逐项审计

1. **晶格选择与数学构造**
   - 选用 8 维 $E_8$ 格（8 维最优球填充，Viazovska 2017），但不采用 Voronoi 商群，而是构造 **球形截断对称码本 `E8P`（E8 Padded, §4.2 pp. 5–6, App. C.1 p. 17）**：利用 $E_8 = \hat{D}_8 \cup (\hat{D}_8 + \tfrac{1}{2})$ 平移为 $E_8 + \tfrac{1}{4} = (\hat{D}_8 - \tfrac{1}{4}) \cup (\hat{D}_8 + \tfrac{1}{4})$。
   - 利用 $\hat{D}_8$ 的偶符号翻转对称性：从 $|\hat{D}_8|$ 选取 `256` 个源绝对值原型 $S$（全部 `227` 个范数 $\le\sqrt{10}$ 的元素 + `29` 个范数 $\sqrt{12}$ 填充元素，App. C.1 完整列出），将 $2^{16}=65{,}536$ 码本压缩 `256×` 为仅 **1 KiB** 的 `256×8`（4-bit 整数）查表！16-bit 码字 = `8 bit` 原型索引 + `7 bit` 符号位（第 8 位由偶校验唯一推导）+ `1 bit` 控制 $\pm\tfrac{1}{4}$ 偏移（App. C.2 p. 18 给完整解码样例）。
   - **不含精确零点 `0`**（所有码字位于 $E_8 + \tfrac{1}{4}$）。

2. **旋转/去相关与尺度管理**
   - **双侧随机 Hadamard 变换（IP-RHT, §3, Algorithm 3 p. 4）**：$\hat{W} = H_U \operatorname{diag}(S_U) W \operatorname{diag}(S_V) H_V^\top$，**Lemma 3.1**（pp. 4, 15；依托 Lemmas A.1–A.4 pp. 12–15）严格证明不相干度从 QuIP Kronecker 的 $\log^2$ 降至 $\mu_H = \sqrt{2\log(2n^2/\delta)}$、$\mu_W = 2\log(4mn/\delta)$，复杂度从 $\Theta(n\sqrt{n})$ 降至 $O(n\log n)$。对非 2 的幂次维度支持分解 $H_p \otimes H_q$ 及 **RFFT 备选**（Algorithm 4 p. 15；Table 1 p. 5 实测 2-7B/13B/70B 2b 无微调 Hadamard `8.22/6.06/4.16` vs RFFT `8.30/6.08/4.17`）。
   - 尺度管理（App. F.5 p. 25）：**全矩阵级标量缩放** $\rho\|W\|_F$（无块级 `E8M0`，2b 用 $\rho=0.9$，3b RVQ 用 $\rho \approx 0.98, 2.04$，4b RVQ 用 $\rho \approx 1.03, 3.45$），附加可微调 FP16 符号/缩放向量 $S_U, S_V$（总开销 `< 0.01 b/wt`, App. F.1 p. 24）。

3. **有效比特率与多精度/逐次精化支持**
   - 主打 **2 bits/wt**（`E8P`），通过 **残差向量量化（RVQ, §4.3 p. 6）** 扩展至 **3 bits**（2b `E8P` + 1b `E8` 码本）与 **4 bits**（两级 2b `E8P`）。
   - RVQ 是自顶向下的残差叠加，因此 **4-bit RVQ 天然支持截断为 2-bit**（丢弃第二级残差码字），但每级是不同浮点缩放 $\rho_1, \rho_2$ 下的球形码本，而非无洞基数进位位平面，且不支持超过 4-bit 的等比高精度延展（因每级均引入球形截断过载边界）。

4. **编解码算法复杂度与硬件内核**
   - 离线编码采用 **BlockLDLQ**（§4.1 p. 5，App. B Lemma B.1 & **Theorem 4.1** pp. 16–17）：基于 $g$-块 LDL 分解的自适应线性反馈舍入，误差界 $\mathbb{E}[\operatorname{tr}((\hat{W}-W)H(\hat{W}-W)^\top)] \le \frac{gm\mu^2\sigma^2}{n}\operatorname{tr}(H^{1/2})^2$。
   - **Appendix C.2（pp. 18–20）开源完整 Ampere+ CUDA 融合 GEMV 核** `decode_matvec_e8p_kernel`：1 KiB `codebook_abs` 即使 32× 复制消 bank conflict 也仅占 32 KiB，常驻 GPU L1 Cache；每权重仅需 **`< 5` 条指令**（查表 + XOR 符号 + `mask_lop3` + `add_as_half2`），直接喂入 FP16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`！
   - **RTX 4090 生成吞吐实测（Table 5 & 6, p. 9）**：
     - FlashAttention Llama 2-bit：Llama-2-7B `170.50 tok/s`（29.6% 峰带宽）、2-13B `104.83`（33.8%）、1-30B `51.60`（38.4%）、2-70B **`32.74 tok/s`（56.84% 1TB/s 峰带宽）**；4-bit：2-7B `117.73`（40.9%）、2-13B `71.09`（45.8%）、1-30B `32.50`（48.4%）。
     - HuggingFace Llama（Table 6）：2-7B QuIP# 2b `106.3 tok/s` vs FP16 `33.1`（`3.21×`）vs AQLM 2b `20.6`（因 AQLM 1 MiB 码本爆 L1 反而慢于 FP16）。

5. **覆盖对象**
   - **Weight-only PTQ + 块内/端到端微调（FT）**（§5, Algorithm 5 p. 21, App. F.6 p. 25）：激活与 KV 均保持 FP16；70B 模型无微调 `< 10` A100 GPU-hours，含微调 `~50–100` A100 GPU-hours（App. F.7 p. 25）。

6. **实验规模与精确数据**
   - 覆盖 Llama-1（7B/13B/30B/65B）、Llama-2（7B/13B/70B）、Mixtral-8x7B、Falcon-180B。
   - **Llama-2-7B / 13B / 70B WikiText-2（Table 4 p. 9, ctx=4096）**：FP16 `5.12 / 4.57 / 3.12`；
     - 4-bit QuIP#：`5.19 / 4.63 / 3.18`（No FT `5.22 / 4.65 / 3.18`；No E8 `5.29 / 4.68 / 3.22`）；
     - 3-bit QuIP#：`5.41 / 4.78 / 3.35`（首次实现 3-bit 缩放曲线优于理论无损 4-bit，Fig. 1 p. 1）；
     - 2-bit QuIP#：`6.19 / 5.35 / 3.91`（No FT `8.22 / 6.06 / 4.16`；No E8 `11.2 / 7.04 / 4.58`；AQLM 2b `6.93 / 5.70 / 3.94`）。
   - **码本消融（Llama-2-70B No-FT ctx=4096, Table 7 p. 21）**：E8P 2b `4.156`、E8 lattice 2.37b `3.702`、D4 2b `4.408`、K-Means 2b `4.452`（说明结构化均匀格优于 K-Means，见 App. C.3 p. 20）。
   - **跨架构（Table 9 p. 22, 2b No-FT）**：Mixtral-8x7B `3.45 -> 4.69`，Falcon-180B `3.30 -> 4.18`（Winogrande `0.81 -> 0.81`）。

7. **双方各自的物理硬限制**
   - **QuIP# 的硬限制**：(a) 仅覆盖 Weight-only（在线激活/KV 无法套用 E8P 查表编码与 BlockLDLQ）；(b) 码本受限于 `2^16` 球形截断（无精确 `0`），高比特只能靠多级 RVQ 叠加（4-bit 需调用两次 2-bit 核，NestQuant Table 4 估测 A100 耗时 `~75 µs` 慢于 NestQuantM `60 µs`）；(c) 解码输出为 FP16 喂入 FP16 Tensor Core，无整数结合律；(d) 推理每层需在线执行两侧 RHT（`Had(S_V ⊙ x)` 与 `Had(S_U ⊙ y)`）。
   - **我方 `Carry_E8` 的硬限制**：(a) 4-bit 起步（无 2b/3b 能力），带宽压缩比仅为 QuIP# 2b 的一半；(b) 无 BlockLDLQ 与微调，同样 4-bit 下精度远不如 QuIP# 4b（差距几乎可忽略）；(c) 无 CUDA 核、无实测带宽利用率。

8. **逐维硬核对照（QuIP# vs 我方 `Carry_E8`）**
   - **他们远超我们的维度**：2-bit/3-bit 极限压缩统治力、BlockLDLQ 理论与误差界（Theorem 4.1）、1 KiB L1 常驻对称压缩 LUT 设计、完整 Ampere CUDA 融合核与 56.8% 峰值带宽实测、涵盖 180B 与 MoE 的实验规模。
   - **我方的窄增量**：(1) 保留精确零点 `0`；(2) 用代数 Voronoi 商群 $E_8/16^S E_8$ 摆脱 LUT 随位宽指数爆炸（支持任意 $S=1,2,3,\dots$ 无洞 4b/片延展，无需 RVQ 浮点尺度）；(3) `E8M0` + `Q32` 纯整数确定性（但尚未在真实核落地）。

9. **对方向 A（原生整数 NPU/ASIC）的启示**
   - QuIP# 的成功证明：**在 2-bit 内存带宽受限的 Weight-only 解码中，1 KiB 对称查表 + 符号异或解包到计算格式是极具工程可行性的**（甚至比 NestQuant 的算术 Voronoi 解码更快：`38 µs` vs `60 µs`，且硬件只需 1 KiB ROM + XOR + 移位，远比 `Q_{E_8}` 算术解码电路简单！）。如果方向 A 未来真要做 2-bit 权重极致压缩，**QuIP# 式对称 ROM 查表（或直接转成整数）比 `Carry_E8` 的 4-bit 算术 Voronoi 解码更有面积/延迟优势**。

---

## 3. 论文 3：`2603.11021.pdf` — LLVQ（Leech Lattice Vector Quantization, Qualcomm AI Research）

**作者**：Tycho F. A. van der Ouderaa, Mart van Baalen, Paul Whatmough, Markus Nagel（Qualcomm AI Research）  
**页数核验**：26/26 页全文精读（正文 pp. 1–9，参考文献 pp. 10–11，空白页 p. 12，附录 A–J pp. 13–26）。

### 九维逐项审计

1. **晶格选择与数学构造**
   - 选用 24 维 **Leech 格 $\Lambda_{24}$**——人类已知达到最优球填充与接吻数（`196,560`）的最高维晶格，自同构群大小约 $8.3\times 10^{18}$（§2.1 p. 3）。
   - 采用基于扩展二元 Golay 码 $\mathcal{G}_{24} \subset \mathbb{F}_2^{24}$（4,096 码字，汉明重 $\in \{8, 12, 16, 24\}$）的整数坐标嵌入（Eq. 4–5, p. 4）：$\Lambda_{24} = \tfrac{1}{\sqrt{8}}(L^{\text{even}} \cup L^{\text{odd}})$，由奇偶约束、Golay 模 2 约束与全局和模 8 约束定义。
   - 按等平方范数壳层分解 $\text{Shell}(m) = \{v \in \Lambda_{24} \mid \|v\|_2^2 = 2m\}$（$m \ge 2$, Eq. 1–3, Table 1 p. 3），壳层内按绝对值多重集分为等价类（leader, Table 2 p. 4, §2.4–2.5 p. 5）。
   - 构造两类有限码本（§2.2, App. D/E/G/H）：
     1. **球形整形（Spherical shaping）**：球截断 $\Lambda_{24}(M) = \bigcup_{m=2}^M \text{Shell}(m)$，$M=13$ 含 $280{,}974{,}212{,}784{,}720$ 点，精确对应 **`2.000 b/dim`**；
     2. **形状-增益（Shape–gain，主力方案）**：将多壳层并集归一化到单位超球面 $S^{23}$ 构成高均匀球面码（App. G Fig. 6 p. 21 证明多壳层并集角畸变低于单壳层和 `E8P12`），方向与增益分离量化（App. H Table 8 p. 22 证明在 2 b/dim 高斯源上 `norm(Λ24(12)) + 1 bit χ-gain` 达到 **MSE `0.078`、SQNR `1.843 bits`、香农留存率 `92.14%`**，显著超越 `E8 cubic` 的 `0.103 / 1.64b / 82.0%` 与 Uniform 的 `0.15 / 1.37b / 69%`）。

2. **旋转/去相关与尺度管理**
   - **最大算法创新——Spherical GPTQ 与免 Hadamard PTQ（§3.3 Eq. 8 p. 6, §5.2 Table 5 p. 8, App. I Alg. 3 & Table 9 pp. 23–25）**：在 GPTQ 块级误差反馈循环中，将形状-增益的范数重置解释为向恒定范数超球面乘积的黎曼收缩（retraction）：$\hat{w} = \Pi_{\|w\|}(\tilde{w}) = \frac{\|w\|_2}{\|\tilde{w}\|_2}\tilde{w}$，随后全部块方向固定后再按行求解闭式 Hessian 加权最优组尺度 $M_i s_i = r_i$（App. F.1 Eq. 13–14 p. 19，App. I Alg. 3 p. 24）。
   - 结果令人震撼：在低角畸变 $\Lambda_{24}$ + Spherical GPTQ 下，**完全取消 Hadamard 旋转（No Rotation）也能跑出极强 2-bit PTQ**（Llama-2-7B 无微调：Integer GPTQ 无旋转崩至 `3411.6`、E8P 无旋转崩至 `105.98`，而 **LLVQ Spherical GPTQ 无旋转仅 `6.90`、MMLU `37.4`**，甚至超过带双侧旋转的 E8P `7.96` / `30.5`！Table 9 p. 25），且最优增益比特数退化为 **0-bit gain**（把全部 48 bit/24D 预算都用来编码方向，尺度交由后置闭式/轻量行尺度处理）。
   - 无 `E8M0`（使用高精度浮点尺度 + 可选轻量行/列输入尺度微调，开销 `< 0.001 b/wt`, §5.3 p. 9）。

3. **有效比特率与多精度/逐次精化支持**
   - 通过调节最大壳层 $M$（Table 1 p. 3：`0.75` 到 `2.292+` b/dim）及增益位宽，天然支持多种任意比特率而无需 RVQ（§1 p. 2）。
   - **不支持多切片渐进位平面截断**：48-bit 全局索引是壳层→类→Golay→符号→排列的混合进制组合编码（Eq. 11 p. 13），无法按位平面截断为低精度子码。

4. **编解码算法复杂度与硬件内核**
   - **无码本（Codebook-free）双射编解码（§3.2 p. 6, App. A Eq. 10–11 p. 13）**：扩展 Adoul & Barth (1988) 基于 Golay 码的精确最近邻搜索至多壳层欧氏/角搜索；全局整数索引按 `Shell -> Class -> Golay refinement (mod A) -> Sign (mod 2^B) -> Permutation rank (div)` 层次展平与反展平，仅需小型静态表 + 整数除法/取模 + 组合重建，无需物化 $2.8\times 10^{14}$ 规模码本。
   - **CUDA 融合内核实测（App. C.1 Table 7 p. 15）**：仅实现了最简**单壳层 $M=3$**（注：$M=3$ 仅对应 `1.042 b/dim`，并非论文主力 2-bit 多壳层 $M=13$！）的融合解量化+GEMV 核 `LLVQ-FP16`：`(4096×4104)·(4104×1)` 耗时 **`11.94 µs`** vs FP16 `17.69 µs`（`1.48×` 提速，相对 `4096×4096` `16.3 µs` 为 `1.36×`）。作者坦承目前**略慢于 QTIP**，且 App. G Key finding 2（p. 21）坦言多壳层变范数会引入硬件重缩放复杂度。

5. **覆盖对象**
   - **Weight-only PTQ**（可选轻量输入尺度微调：仅训练行/列共享缩放因子，约 52M tokens from DCLM-edu，开销 `< 0.001 b/wt`）。不涉及激活或 KV 量化。

6. **实验规模与精确数据**
   - 统一管线覆盖 **7 款现代 LLM**：Llama-2-7B、Llama-3-8B、Ministral-3-8B-instruct、Qwen-3-4B、Qwen-3-8B（Table 6 p. 9）以及 Llama-3.2-1B、Llama-3.2-3B（Table 10 p. 26），全部在 **2.0 BPW** 下评测 WikiText-2（ctx=4096）、MMLU 与 CSR。
   - **2-bit 统一管线结果（Table 6 p. 9, 含轻量尺度 FT vs No-FT）**：
     - **Llama-2-7B**（FP16 `5.11` / MMLU `45.7` / CSR `70.4`）：LLVQ 0b-gain No-FT `6.48 / 35.4 / 66.5`；FT **`5.33 / 38.0 / 68.1`**（vs QTIP FT `5.50 / 36.9 / 66.5`，QuIP# FT `5.73 / 30.6 / 64.9`）。
     - **Llama-3-8B**（FP16 `5.75 / 65.5 / 74.6`）：LLVQ 0b-gain No-FT `8.50 / 52.6 / 69.3`；FT **`6.99 / 55.7 / 70.7`**（vs QTIP FT `7.28 / 53.5 / 69.1`，QuIP# FT `7.92 / 48.1 / 66.7`）。
     - **Qwen-3-8B**（FP16 `8.99 / 74.9 / 74.0`）：LLVQ 0b-gain No-FT `10.19 / 69.3 / 70.2`；FT **`7.59 / 69.6 / 72.3`**（vs QTIP FT `7.82 / 68.0 / 72.8`，QuIP# FT `8.31 / 63.7 / 70.1`）。
     - **Llama-3.2-1B / 3B（Table 10 p. 26, FT）**：1B `13.66` / MMLU `34.5`（FP16 `12.14 / 46.2`，QuIP# `16.67 / 26.5`）；3B `9.73` / MMLU `51.3`（FP16 `10.48 / 59.8`，QuIP# `11.13 / 42.1`）。

7. **双方各自的物理硬限制**
   - **LLVQ 的硬限制**：(a) **解码计算极度复杂**：24D 多壳层（$M=13$）的组合解码需要 48-bit 整数除法、取模、排列反排（Lehmer/multinomial unranking）与 Golay 码查表，论文自己仅敢实现单壳层 $M=3$ 的 CUDA 核，且仍慢于 QTIP；(b) Weight-only 离线编码慢（24D 多壳层最近邻搜索）；(c) 无法流式激活/KV 量化、无渐进位平面截断、无纯整数结合律。
   - **我方 `Carry_E8` 的硬限制**：(a) 仅停留在 8D $E_8$ 且在 4-bit 起步，信息论效率（高斯 2b 留存率仅 ~82%）远逊 24D $\Lambda_{24}$（92.14%）；(b) 强依赖 $H_{128}$ 旋转，而 LLVQ+Spherical GPTQ 甚至展示了免旋转 2-bit 的可能性；(c) 缺少 Hessian/Spherical GPTQ。

8. **逐维硬核对照（LLVQ vs 我方 `Carry_E8`）**
   - **他们远超我们的维度**：高维晶格几何上限（$\Lambda_{24}$ 24D `92.14%` 香农留存率）、Spherical GPTQ 黎曼几何洞察与免 Hadamard 突破、跨 7 款现代 LLM（含 Qwen-3-4B/8B、Ministral-3-8B）的 2-bit SOTA 实证、无码本双射组合索引。
   - **我方的窄增量**：(1) 8D 算术解码远比 24D Golay+排列反排简单（虽然仍慢于标量 INT4）；(2) 支持 $S=1,2,3,\dots$ 多切片渐进截断与精确零点；(3) 纯 2 次幂 `E8M0` + `Q32` 设计。

9. **对方向 A（原生整数 NPU/ASIC）的启示**
   - LLVQ 反向印证了一个重要硬件铁律：**晶格维度越高（$1 \to 8 \to 24$），率失真增益递减（$69\% \to 82\% \to 92.1\%$），但硬件解码电路复杂度呈组合爆炸**（从 0 逻辑 → $E_8$ 奇偶+模运算 → $\Lambda_{24}$ 48-bit 除法+Golay+排列反排，连 Qualcomm AI Research 自己也只写了单壳层 $M=3$ 的原型核）。这强化了方向 A 芯片在计算数据通路侧应坚持**标量极简原语**的判断。

---

## 4. 论文 4：`2610.15384.pdf` — E8 Lattice Key Quantization for Low-Bit KV-Cache Compression（NeurIPS 2026 Workshop）

**作者**：Sasho Nedelkoski, Alexander Acker, Soeren Becker, Dominik Scheinert, Odej Kao（TU Berlin / logsight.ai）  
**页数核验**：12/12 页全文精读（正文 pp. 1–10，参考文献 pp. 10–12）。

### 九维逐项审计

1. **晶格选择与数学构造**
   - 选用 8 维 $E_8$ 格，直接复用 **QuIP# 风格固定非学习 `E8P12` 2-bit 码本**（$|\mathcal{C}|=2^{16}=65{,}536$，§3.2 p. 4）：8-bit 绝对值原型 + 8-bit 符号/奇偶模式 + 双分支 $\pm 0.25$ 偏移择优，**不含精确零点 `0`**。
   - 创新定位在于将此固定码本**在线应用于 KV Cache 的 Key 向量**（按头维度 $d=128$ 拆为 $M=16$ 个独立 8D 块）。

2. **旋转/去相关与尺度管理**
   - 旋转（§3.2 & §3.4 pp. 4–5）：每层固定一个随机正交**稠密矩阵** $R \in \mathbb{R}^{d\times d}$（$d=128$ 占 64 KB FP32 / 32 KB FP16），在线作用于每个 Key（$\tilde{k}=Rk$）与 Query（$\tilde{q}=Rq$）。注意：不是 $O(d\log d)$ Hadamard，而是 $d\times d$ 稠密矩阵向量乘（因 $d=128$ 较小）。
   - 尺度管理（Eq. 4 p. 4，Table 5a p. 9）：每个 Key 向量存储 **1 个 FP32 $L_2$ 范数** $\|\tilde{k}\|_2$（32 bits），配合 300 个随机高斯单位向量离线校准的全局尺度常数 $\alpha \approx 12$（在 $\alpha \in [8, 15]$ 呈宽稳定平台）。无 `E8M0`、无稀疏离群值保留路径，但保留了 TurboQuant 的 **128-token FP16 最近残差窗口**（§4.1 p. 5；Fig. 2 p. 9 显示去掉窗口 $W=0$ 后各方法精度差异立刻拉大）。

3. **有效比特率与多精度/逐次精化支持**
   - 严格端到端字节账本（§3.2 p. 4，Table 2 p. 7）：每个 128D Key 占 `16×16 = 256` 索引 bit + `32` bit 范数 = `288` bits = **`2.25 bits/dim`**；搭配 2-bit Value（保留 TurboQuant 的标量 2b 值编码 + scale/zero 元数据），构成 `E8 k2v2`，实现端到端 **`6.0×`（Falcon3-7B `6.2×`）KV 压缩**（vs 标量 TurboQuant `k3v2` `4.8×`，省 ~20% 显存）。
   - **固定单比特率（`k2v2`）**：不支持多切片渐进精化（Table 5b p. 9 尝试对前几层做 E8 3-bit 实际只是叠 QJL 残差符号，反而略降平均余弦 `0.954 -> 0.950`）。

4. **编解码算法复杂度与硬件内核**
   - **核心系统亮点——基于查表的非对称打分（Table-based Asymmetric Scoring, §3.3 Eq. 5 pp. 4–5）**：借鉴乘积量化（PQ）的 ADC 思想，在单步解码拿到 Query $q$ 后：
     1. 旋转分块 $\tilde{q} = Rq \to \{\tilde{q}^{(j)}\}_{j=1}^{16}$；
     2. **一次性预计算 $M=16$ 张查表** $T_j[i] = \langle \tilde{q}^{(j)}, g_i\rangle$（$i=0,\dots,65535$，每张 256 KB，共 **4 MB / query head**，由 batched GEMM 完成）；
     3. 对缓存中所有 $N$ 个 Key，**完全无需反量化 Key**，直接做 $M=16$ 次标量查表累加：$\text{score} = \frac{n}{\alpha}\sum_{j=1}^{16} T_j[z_j]$！
   - **A100 80GB 单序列解码吞吐实测（Table 3 p. 8）**：在 5 款模型、1K/4K 上下文下，与 FP16、KIVI k2v2、Scalar k3v2 达到 **$\pm 0.2\text{ tok/s}$ 严格打平**（如 Llama-3.1-8B 4K：`86.9 / 87.0 / 87.0 / 87.0 tok/s`；Qwen2.5-14B 4K：全员 `48.4 tok/s`）。

5. **覆盖对象**
   - **KV Cache 专用（仅 Key 用 E8 晶格 VQ，Value 仍用 2-bit 标量，权重与激活均为 FP16）**。在线实时编码 Key。

6. **实验规模与精确数据**
   - 128D 高斯率失真（§4.2 Fig. 1 p. 6）：E8 2b **`10.47 dB`**（cos `0.954`）介于标量 3b（`7.37 dB`, `0.920`）与 4b（`12.69 dB`, `0.974`）之间，远超标量 2b（`2.43 dB`）。
   - 5 款 7B–14B 指令模型（`Qwen2.5-14B`, `Llama-3.1-8B`, `Mistral-7B`, `Falcon3-7B`, `Granite-3.1-8B`）× WikiText-2 & C4 × 512/2K/4K（Table 1 p. 6）：**24/30（80%）配置击败更高比特的标量 `k3v2`**（4 款非 Falcon 模型全胜；如 4K C4 上 Qwen2.5-14B `+0.29` vs Scalar `+1.41` vs KIVI `+5.20`，Llama-3.1-8B 4K Wiki2 `+0.23` vs Scalar `+0.60` vs KIVI `+15.17`；仅 Falcon3-7B 6/6 略输 Scalar 最多 `0.22`）。
   - 注意力分布保真度（§4.7 Fig. 3 pp. 8–9）：平均注意力 KL 散度 **`0.045`**，较标量 `k3v2`（`0.091`）减半，远胜 KIVI `k2v2`（`0.224`）。
   - 下游任务（Table 4 p. 8：HellaSwag 10-shot / ARC-C 25-shot / WinoGrande 5-shot）全线与 FP16 打平；4K/8K/16K 单针 NIAH 全员 100% 召回（§4.8 pp. 8–9）。

7. **双方各自的物理硬限制**
   - **E8 KV 的硬限制**：(a) **查表内存与批处理/Prefill 墙**：每个 Query Head 需构建 4 MB 查表（$16\times 65536\times 4\text{ B}$），32 个 Query Head 即 128 MB/token，仅适合单序列/极小 batch 解码，在大 batch 或 Prefill 阶段彻底失效（论文 §3.3 p. 5 坦承批量 PPL 评测退回了稠密重建，§5 p. 10 明确列为未解系统挑战）；(b) 仍依赖 128-token FP16 最近窗口掩盖无窗口时的精度跌落（Fig. 2 p. 9）；(c) 仅覆盖 Key，未解决 Value、权重和激活，无纯整数确定性。
   - **我方 `Carry_E8` 的硬限制**：(a) 因非自相似进位机制，**完全无法用于在线 KV Cache**（既不能流式追加精度位平面，也无法像 ADC 那样在 2-bit 码本上建查表——$16^8=2^{32}$ 码字根本不可能建查表！）；(b) 我方 KV Cache 主线用的是标量 `BitPlane-INT4` + `Theorem U7-MCKP` 进位降级，尚未与 E8 打通。

8. **逐维硬核对照（E8 KV vs 我方 `Carry_E8`）**
   - **他们远超我们的维度**：真实的在线 KV Key 编码、极具巧思的解码期 ADC 查表免反量化打分（实现吞吐零损失）、2.25 b/dim 实现 6× 端到端 KV 压缩、5 大模型家族全套长上下文 PPL/注意力 KL/NIAH/A100 吞吐实测。
   - **我方的窄增量**：我方针对的是高动态范围多切片（4b/8b/12b 渐进）+ `E8M0` + `Q32` 确定性，与该论文 2-bit KV 专用场景几乎完全错位；但值得注意的是，他们 **4 MB/head 的 LUT 恰恰暴露了显式 $2^{16}$ 码本在大 batch / Prefill 下的死穴**。

9. **对方向 A（原生整数 NPU/ASIC）的启示**
   - 方向 A 的长上下文 KV 场景若考虑引入晶格，E8 KV 的 ADC 查表在 batch=1 很美，但在多并发/Prefill（4 MB/head × B × H）会爆片上 SRAM。反过来，我方 `Carry_E8` 又不能在线流式追加且解码宽 6-bit——因此 **KV Cache 在方向 A 芯片上仍应坚持标量列式 `BitPlane-INT4` + `MCKP` 渐进位平面**，不要往 KV 里硬塞 `Carry_E8`。

---

## 5. 论文 5：`2610.27699.pdf` — E8-QAT（PKU / CityU / Tencent）

**作者**：Xinyu Lei, Hong Huang, Jiebin Zhang, Hongyu Li, Jinlong Song, Decheng Wu, Guanghua Yu, Jianchen Zhu, Sujian Li  
**页数核验**：17/17 页全文精读（正文 pp. 1–9，AI 声明与参考文献 pp. 10–12，附录 A–D pp. 12–17）。

### 九维逐项审计

1. **晶格选择与数学构造**
   - **“训练无界隐式格 + 导出有限核加稀疏逃逸”双阶段架构（§4, Fig. 1–2 pp. 3–6）**：
     - **训练期前向**：将每 8 维潜在权重组 $\ell_g \in \mathbb{R}^8$ 缩放后直接用 Conway–Sloane $O(8)$ 算术投影到**无限 $E_8$ 晶格** $q_g = Q_{E_8}(w_s \ell_g)$，**无需存储、搜索或学习任何显式码本**（把每次前向复杂度从 $O(v 2^{kv})$ 降至 $O(v)=O(8)$），反向采用恒等直通估计器（Identity STE: $(\partial q_g / \partial x_g)_{\text{STE}} = I_8$, Eq. 7 p. 6）。
     - **导出期有限核 $C_{\text{core}}$（§4.1 p. 5）**：按平方范数升序（字典序破平局）取 $E_8$ 最小 $2^{16}$ 个格点 = 全部 `56,881` 个 $\|q\|^2 \le 10$ 点 + `8,655` 个 $\|q\|^2 = 12$ 点（**严格包含精确零点 `0`**）。
     - **零导出误差稀疏扩展（§4.2 Eq. 8–10 p. 6, App. B Eq. 12–15 p. 13）**：训练结束后，落在 $C_{\text{core}}$ 外的逃逸组 $g \in \mathcal{E}$ 额外存 20 字节记录（32-bit 张量内位置 + 8 个 `int16` 翻倍坐标 $v_g = 2q_g^\star \in \mathbb{Z}^8$），解码时直接覆盖 fallback，实现**零额外导出量化误差**！App. B 还证明可选 4 字节单根压缩（$E_8$ 有 240 个根 $\|r\|^2=2$，375 步产物的全部 `26,435` 个逃逸组 100% 距 fallback 仅差 1 个根，Table 3 p. 13）。

2. **旋转/去相关与尺度管理**
   - 旋转（§3.1 Eq. 1 p. 3，§4.1 Eq. 5 p. 5）：固定块大小 `128` 的双侧正交块 Hadamard 变换 $H_{\text{in}}, H_{\text{out}}$（实测变换后边缘峰度 `3.02` 极近高斯 `3`）。
   - 尺度与初始化（§4.1 Eq. 4–6 pp. 4–5，App. A Eq. 11 pp. 12–13）：固定张量级编码尺度 $w_s$、解码尺度 $c_s$ 与零点 $c_z$，叠加**可训练的输入/输出通道级缩放向量** $s_U \in \mathbb{R}^n, s_V \in \mathbb{R}^m$：$W_c = \operatorname{diag}(s_V) H_{\text{out}} W H_{\text{in}} \operatorname{diag}(s_U)$。从 E8-PTQ（Hadamard + LDLQ）初始化至格点中心 $\ell_g^{(0)} = c_{i_g^{(0)}}/w_s$，App. A Eq. (11) 证明局部稳定半径为 $1/\sqrt{2}$。
   - **非纯整数/非 `E8M0`**：潜在权重 BF16、投影距离 FP32、$s_U, s_V, c_s, c_z$ 为浮点。

3. **有效比特率与多精度/逐次精化支持**
   - 索引与逃逸有效负载 $b_{\text{payload}} = 2 + 20\rho$（Eq. 10 p. 6）。750 步终点逃逸率仅 $\rho = 8.556\times 10^{-5}$，增加 `0.001711 b/wt`（`0.086%` 负载开销，Table 9–10 p. 16）；含尺度与码本后总有效位宽 **`2.03 bits/wt`**（Table 4 p. 14）。
   - 固定 **2-bit** 导出，不支持多切片渐进位平面截断。

4. **编解码算法复杂度与硬件内核**
   - 训练期前向无需查表，375 步配对训练耗时比标量仿射 LC-QAT **快 `4.5%`**（§5.1 p. 8）。
   - 推理期支持**共享解码表 + 稀疏残差融合核**（App. B Eq. 15 p. 13）：$\langle h_g, q_g^\star\rangle = \langle h_g, c_{i_g}\rangle + \langle h_g, r_{j_g}\rangle$，在输出侧 Hadamard 之前叠加稀疏修正，永不物化完整权重矩阵。
   - **单卡部署吞吐与显存实测（Qwen3.6-35B-A3B, Fig. 3 p. 7）**：batch=1 峰值显存从 BF16 `70.75 GB` 压至 **`14.17 GB`（`-80%`）**；最大可行 batch 从 `32` 增至 **`128`（`4×`）**；各自最大可行 batch 下解码吞吐从 `77.62 tok/s` 提至 **`153.27 tok/s`（`1.97×`）**。

5. **覆盖对象**
   - **Weight-only 2-bit QAT**（App. D p. 16 明确标注限制：激活与 KV 保持高精度；且在 Qwen3.6-35B-A3B MoE 上仅量化了 `32.34B / 35.11B = 92.1%` 的专家 FFN 权重，注意力投影、路由器、嵌入与归一化层保持 BF16，Table 4 p. 14）。

6. **实验规模与精确数据**
   - **Qwen3.6-35B-A3B（MoE, 750 步 QAT, 50.8M tokens/pass, Table 1 p. 7, Table 6–7 p. 15, Fig. 5 p. 9）**：
     - 4 任务零样本均值：**`73.93`**（严格追平 BF16 `73.93`，高于 LC-QAT `73.12`、PV-Tuning `73.27`、AQLM `72.34`、QuIP# `71.72`、QTIP `71.22`）；
     - 6 任务均值（加 ARC-E, BoolQ）：**`76.95`**（超过 BF16 `75.49`、LC-QAT `75.97` 及 7.36-bit 逐矩阵 AQLM `76.42`）；
     - 长程推理与 Agentic 基准：**LiveCodeBench `80.09`**（BF16 `81.42`，超 LC-QAT `+1.51 pp`，超 E8-PTQ `55.73` 达 `+24.36 pp`）、**IFEval `82.99`**（BF16 `85.40`，超 LC-QAT `+2.03 pp`）、**GPQA `77.27`**（Fig. 5）、**AIME25 pass@3 `90.00`**（追平 BF16 `90.00`）、BFCL `74.16`（BF16 `75.99`，略低于 E8-PTQ `76.14` 与 LC-QAT `75.22`）；
     - Stage-1 层级重构失真（Fig. 4 p. 8, Table 5 p. 15）：E8-PTQ 在 `39/40` 层最低，均值 `0.0482`（较 UniSVQ `0.0605` 降 `20.4%`，较 AQLM `0.0598` 降 `19.4%`）。
   - **Llama-3.1-8B（稠密模型, 375 步, Table 2 p. 7, Table 8 p. 16）**：4 任务均值 **`65.11`**（BF16 `72.54`，LC-QAT `62.12`，E8-PTQ `63.44`），6 任务均值 `67.89`，WikiText PPL **`13.77`**（BF16 `9.01`，LC-QAT `16.73`）。**关键脆弱性暴露（App. C.4 p. 15, Table 8 p. 16）**：因 Llama 的 $w_s$ 比 Qwen 大 $2.68\times$，若直接沿用 $10^{-4}$ 学习率而不按 $1/w_s$ 缩放到 $3.73\times 10^{-5}$，逃逸率暴涨至 `0.607%`（`2.12 b/wt`），PPL 崩至 `19.46`、Avg6 跌至 `57.90`。

7. **双方各自的物理硬限制**
   - **E8-QAT 的硬限制**：(a) Weight-only（不处理激活/KV），且 MoE 仅量化 92.1% 专家 FFN、保留注意力层 BF16；(b) 依赖昂贵的两阶段流程（1,680×16K 序列 LDLQ 校准 + 8 卡 750 步长序列 QAT）；(c) 学习率对格尺度 $w_s$ 高度敏感（换模型需精细调参防逃逸爆炸）；(d) 推理依赖 16-bit 码本查表 + 稀疏分支，无渐进位平面与纯整数训练/推理确定性。
   - **我方 `Carry_E8` 的硬限制**：(a) 未接入我方 `pure_int_train.py` 纯整数训练闭环（纯整数训练目前只用标量 `S=2` INT4）；(b) 在 2-bit 下毫无竞争力，在 4-bit 下也未做 QAT/LDLQ 或长程代码/Agent 评测；(c) 无融合服务核。

8. **逐维硬核对照（E8-QAT vs 我方 `Carry_E8`）**
   - **他们远超我们的维度**：把 Conway–Sloane $O(8)$ 算术投影直接无缝嵌入 QAT 前向 + 稀疏逃逸实现零导出误差，在 35B MoE 的硬核代码/数学/Agent 基准（LCB/GPQA/AIME25/IFEval）上把 2.03-bit 做到近乎无损并给出 `1.97×` 服务吞吐实测。
   - **我方的窄增量**：(1) 无需稀疏逃逸记录与 QAT 训练（纯 PTQ、规则化等比特位平面）；(2) 支持 $S=1,2,3,\dots$ 多精度前缀截断与 `E8M0`+`Q32` 确定性。

9. **对方向 A（原生整数 NPU/ASIC）的启示**
   - E8-QAT 最值得我方吸收的不是它的 `2^16` 查表导出，而是它的核心训练洞察：**在低比特训练期，算术投影本身只需 $O(8)$ 运算且支持无限格不截断**。但注意：E8-QAT 的推理加速来自 2-bit 显存减 80% 换 `4×` batch 吞吐，且推理端**放弃了算术投影而退回查表解码**——这再次侧面印证：**推理端实时算术解码 $E_8$ 对硬件吞吐并不划算**。

---

## 6. 六方全维度横向对比总表（我方 `Carry_E8` vs 5 篇近邻论文）

| 对比维度 | 我方 `Carry_E8` (`h20_p2_e8_mmlu.py`) | **NestQuant** (`2502.09720`) | **QuIP#** (`2402.04396`) | **LLVQ / Leech** (`2603.11021`) | **E8 KV** (`2610.15384`) | **E8-QAT** (`2610.27699`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **(1) 晶格与数学构造** | $E_8 / 16^S E_8$ 多层进位嵌套 Voronoi 商群（偏移 $a_{\text{tie}}$ 破平局） | $E_8 / qE_8$ 单层 Voronoi 商群（CUDA 用 $2E_8 \subset \mathbb{Z}^8$ 整数基 $G$） | $E_8 + \tfrac{1}{4}$ 球形截断对称码本 `E8P`（`256` 原型 + 7 符号 + $\pm\tfrac{1}{4}$） | 24D Leech 格 $\Lambda_{24}$（Golay $\mathcal{G}_{24}$ 整数嵌入），多壳层归一化球面码（形状-增益） | 固定 `E8P12` 风格 $2^{16}$ 码本（8b 原型 + 8b 符号/奇偶 + $\pm 0.25$ 双分支） | 训练期无限 $E_8$ 算术投影；导出期 $2^{16}$ 有限核 $C_{\text{core}}$ + 稀疏逃逸记录 |
| **(2) 精确零点 `0`** | **有**（严格保零） | **有**（$0 \in q\mathcal{V}_{E_8}$） | **无**（平移至 $E_8+\tfrac{1}{4}$） | 球形截断可含；形状-增益无零方向 | **无**（$\pm 0.25$ 分支） | **有**（$0 \in C_{\text{core}}$） |
| **(3) 旋转与尺度管理** | 块-128 $H_{128}$；每 128 维（16×8D）共享 1 个 2 次幂 `E8M0` | Sylvester/$H_1\otimes H_2$ Hadamard；行 $L_2$ 归一 + 每 8D 块 $k=4$ DP 最优 $\beta$ 并集 | 双侧 RHT（或 RFFT）；全矩阵 $\rho\|W\|_F$ + FP16 符号/缩放向量 $S_U,S_V$ | **可免 Hadamard**（Spherical GPTQ 黎曼收缩 + 闭式 Hessian 组尺度，0-bit gain） | 每层固定稠密正交矩阵 $R \in \mathbb{R}^{128\times 128}$；每 Key 1 个 FP32 $L_2$ 范数 + 全局 $\alpha\approx 12$ | 块-128 双侧 Hadamard；固定 $w_s,c_s,c_z$ + 可训练通道缩放 $s_U,s_V$ |
| **(4) 有效比特率与多精度渐进** | `4.0625b` ($S=1$) / `8.0625b` ($S=2$)；**支持单份离线进位编码的 $S=2\to 1$ 零拷贝前缀截断** | `2.98`–`4.25b`（主 `3.99b` zstd / `4.06b` 无压 / `4.25b` 核）；**不支持**位平面渐进截断 | `2b` 主打；RVQ 扩 `3b`/`4b`（4b 可自顶向下截断至 2b，但非等比无洞位平面） | `2.00b` 主打（换壳层 $M$ 调 `0.75`–`2.29+b`）；**不支持**位平面截断 | Key `2.25b` + Val `2b`（端到端 `6.0×` KV 压缩）；**固定单率** | `2.03b`（逃逸仅 `+0.00171b` = `0.086%`）；**固定 2-bit** |
| **(5) 编解码复杂度与硬件内核** | 离线自底向上 $O(8)$ 进位；**无 CUDA/Triton/RTL 核**（LLM 脚本纯 BF16 假量化） | 编码需试 $k=4$ $\beta$；解码 **NestQuantM** 砍 `argmin/argmax`（Lemma D.1）+ 完整 `__dp4a` CUDA 核；A100 GEMV **`60 µs`**（vs FP16 `97`, INT4 `31`） | BlockLDLQ 编码；1 KiB L1 LUT + `<5` 指令解码喂 FP16 Tensor Core；4090 2-70B 2b **`32.74 tok/s`**（56.8% 峰带宽） | 24D Golay 搜索 + 48b 整数除/模/排列反排无码本解码；仅实现单壳层 $M=3$ CUDA 核（`11.94 µs` vs FP16 `17.69 µs`） | 在线 8D 编码；解码用 **4 MB/head ADC 查表免反量化**；A100 单序列 1K/4K 与 FP16 **严格同速** | 训练 $O(8)$ 算术投影+STE（比 LC-QAT 快 4.5%）；推理共享表+稀疏融合核，最大 batch 吞吐 **`1.97×` BF16**（显存 `-80%`） |
| **(6) 覆盖对象** | **仅 Weight-only RTN**（无 LDLQ、无激活/KV、无微调） | **全栈 W+A+KV**（`W4A4KV4` PTQ + **QA-LDLQ**） | **Weight-only PTQ + FT**（BlockLDLQ + 块内/端到端微调） | **Weight-only PTQ**（Spherical GPTQ + 可选 `<0.001b` 尺度微调） | **KV Cache Key-only**（在线压缩，Value 标量 2b，128-tok FP16 窗口） | **Weight-only 2-bit QAT**（MoE 量化 92.1% 专家 FFN，注意力等留 BF16） |
| **(7) 实验规模与代表数据** | 7B/8B MMLU-1000（无 PPL/吞吐）：4.06b T1 KL 较同配 RTN 标量降 `1.31×–1.99×`，Acc 挽回 `+1.70~+3.10 pp` | Llama-2 7B–70B, Llama-3 1B/8B/70B：L3-8B W4 `6.31`、**W4A4KV4 `6.63`**（FP16 `6.14`）；L3-70B W4A4KV4 `3.61`（FP16 `2.86`） | Llama-1/2 7B–70B, Mixtral-8x7B, Falcon-180B：L2-7B 4b `5.19` / 3b `5.41` / 2b `6.19`（FP16 `5.12`） | 7 款模型（L2-7B, L3-8B, L3.2-1B/3B, Ministral-3-8B, Qwen3-4B/8B）2b：L3-8B `6.99`/MMLU `55.7`；Qwen3-8B `7.59`/MMLU `69.6` | 5 家族 7B–14B（Qwen2.5-14B, L3.1-8B 等）：24/30 长文 PPL 胜标量 `k3v2`；注意力 KL `0.045` vs `0.091`；16K NIAH 100% | Qwen3.6-35B-A3B & L3.1-8B 2.03b：35B 4-task `73.93` (=BF16), LCB `80.09`, IFEval `82.99`, AIME25 `90.00`; L3.1-8B PPL `13.77` |
| **(8) 整数确定性 (`Q32`)** | 设计兼容 `0-ULP Q32`（仅 1024D 合成验证，未上 LLM） | 核内整数解包但乘浮点 $\beta, s$（无 `Q32`） | 否（解码至 FP16） | 否（浮点增益与尺度） | 否（FP32 查表与范数） | 否（BF16/FP32 训练，FP 通道尺度） |
| **(9) 核心物理硬限制** | 非 reptile 只能离线进位；单 `E8M0`/128 易被单块离群值拉高；**解码值 6–7 bit 冲毁 `INT4×INT4` MAC** | `NestQuantM` 仍比标量 INT4 慢 `1.94×`；在线编码需试 4×$\beta$；无多切片渐进 | 仅 Weight-only；高比特 RVQ 需多次查表（4b `~75 µs`）；需两侧在线 RHT | 24D 多壳层组合解码极重（只敢写单壳层 $M=3$ 核）；离线搜索慢 | 4 MB/head 查表在大 batch/Prefill 爆 SRAM；无 128-tok 窗口精度降 | 需昂贵 2-stage QAT；LR 对 $w_s$ 极敏感；仅 Weight-only |

---

## 7. 坦诚战略裁决：方向 A（原生整数 NPU/ASIC）是否值得继续投入 `Carry_E8`？

按第一性原理 Charter（**无耦合自洽判据 + 范式有界与反确信律**），给出**直接、不和稀泥的结论**：

### 7.1 核心结论：**对方向 A（原生 `INT4×INT4` NPU/ASIC）——不值得继续把 `Carry_E8` 作为主线硬件路线投入，建议明确降级为“离线理论注记 / 可选外挂研究项”，果断止损！**

理由来自 **4 条不可绕过的物理与工程铁律**（均由上述 5 篇论文与源码交叉证伪）：

1. **硬件算术原语的根本性内部冲突（最致命的隐藏耦合）**：
   - 方向 A（`rtl_ucmc_npu`）的立身之本是**均质单一 `INT4×INT4` 乘加阵列 + 零解码直连位平面**。
   - `Carry_E8` 虽然存储索引是 `4.000 b/dim`，但 $E_8$ 含半整数且 $16\mathcal{V}(E_8)$ 覆盖半径达 $16$，整数化后每片解码坐标 $2\cdot d_s \in [-30, +30]$ 是 **6–7 bit 有符号整数（需 `INT8` 数据通路）**！
   - 若要跑在 `rtl_ucmc_npu` 上，只有两条死路：(a) 在每条数据通路前硬塞一套 $E_8$ Voronoi 解码器并把 MAC 阵列从 `INT4×INT4` 扩宽到 `INT6/INT8`（直接炸掉我方 `7.859× TOPS/mm²` 与 `-14.24%` 面积优势）；(b) 把解码出的 6-bit 数再拆成两个 4-bit 切片送进 `INT4` 阵列——那单切片算力直接暴增 **`2×`（W-only）或 `4×`（W×A）**，彻底失去意义。
2. **NestQuant 已经提前替我们实测了算术解码的硅片税天花板**：
   - NestQuant（`2502.09720` App. D–E）已经把 $E_8/16E_8$（`2E_8` 整数化）优化到了极致——甚至通过 Lemma D.1 把硬件最痛的 `argmin/argmax` 全砍掉了——实测 A100 GEMV 仍然 **`60 µs` vs 标量 INT4 `31 µs`（慢 `1.94×`）**。我方 `Carry_E8` 若保精确 `argmin/argmax` + $a_{\text{tie}}$ 偏移，硬件税只会比 `1.94×` 更高。
3. **非自相似（non-reptile）破坏了 AllINT4 全栈统一性**：
   - AllINT4 跨 KV Cache、RDMA、ANN、3DGS、VMM、纯整数训练的真正护城河是**单份列式无洞标量位平面的 $O(1)$ 在线追加、任意切片截断与零拷贝流式读写**。
   - `Carry_E8` 只能离线自底向上进位编码，天然排斥在线激活量化、流式 KV 追加和纯整数训练；且每 128 元素共享单个 2 次幂 `E8M0` 的防过载能力远不如 NestQuant 每 8D 块 $k=4$ 多 $\beta$ 并集——结果在 4-bit 权重上，连“不加复杂格、直接用标量 INT4 + Fisher/KKT 层间注水（Term 2）”或者“直接切 $S=2$ 关键层”都能轻松超越 `Carry_E8 S=1`，且零解码税、全栈兼容！
4. **学术创新窗口已被 5 篇论文全面封死（仅剩极窄缝隙）**：
   - 4-bit $E_8/qE_8$ Voronoi 码 + $2E_8$ 整数化 + CUDA 核 + W4A4KV4：已被 **NestQuant (ICML 2025)** 完整占领；
   - 2-bit 权重 $E_8$ 对称 LUT + CUDA 核：已被 **QuIP# (ICML 2024)** 占领；
   - 更高维 24D 无码本 + 免 Hadamard：已被 **LLVQ (2026)** 占领；
   - 2-bit KV Cache 在线 $E_8$ + ADC 查表：已被 **E8 KV (2026)** 占领；
   - 无限 $E_8$ 算术投影 QAT + 稀疏逃逸：已被 **E8-QAT (2026)** 占领。
   - 我方 `Carry_E8` 仅剩“离线自底向上进位多层 $E_8/16^S E_8$ 前缀截断 + `E8M0`”这一道极窄缝隙——它不足以支撑独立顶会论文，更不配动摇方向 A 的均质 `INT4` 硬件架构。

### 7.2 唯一例外场景（若未来真需要 2-bit 极限权重压缩）

如果方向 A 芯片在极低显存端侧确实需要 **2-bit Weight-only** 模式：
- **不要做 4-bit 算术解码的 `Carry_E8`**；
- 而应直接参考 **QuIP# `E8P`（1 KiB 对称 ROM 查表 + XOR 符号，仅 4-bit 绝对值原型，可直接对齐 `INT4` 路径！）** 或 **E8-QAT 风格训练 + 共享查表**，因为 1 KiB ROM 查表电路在 ASIC 上面积几乎为零，延迟远低于 `Q_{E_8}` 算术解码，且 `2 b/wt` 才能换来值得付出解码面积的 `2×` HBM 带宽压缩。

### 7.3 必须立即修正的仓库/文档口径（消除审稿地雷）

1. **立刻在 [`README.md` §5.2](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/README.md#L169) 补全 `NestQuant (Savkin et al., ICML 2025, arXiv:2502.09720)`**：绝不可漏引最直接的 $E_8/qE_8$ Voronoi 码 + $2E_8$ CUDA 核先驱，否则盲审一秒致命。
2. **收窄 `README.md` §5.1 第 3 条与 §5.2 对 `Carry_E8` 的表述**：
   - 明确标注 `Carry_E8` 当前仅完成 **Weight-only RTN 假量化（BF16 模拟）的 MMLU-1000 验证**，而 `0-ULP Q32` 仅在 CPU 合成向量验证；
   - 明确标注有效比特率为 `4.0625 / 8.0625 b/dim`（含每 128 维 1 字节 `E8M0`），且**补充第 3 条物理硬限制**：解码整数坐标 $2d_s \in [-30, 30]$ 占 6–7 bit，与均质 `INT4×INT4` 阵列存在位宽不匹配，因此不作为 `rtl_ucmc_npu` 主线方案。
