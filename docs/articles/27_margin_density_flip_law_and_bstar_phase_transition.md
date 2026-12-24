# 第 27 篇：维持大模型的智能，究竟需要多少 bit？——边际密度翻转定律、临界位宽 $`b^*(M,\epsilon)`$ 与 674,016 次全集盲测

> **发布日期**：2026-12-23 · **对应论文**：[AllINT4_Grand_Unified_Monograph_v3.pdf](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf)（同步 [`arXiv:2612.34098v3`](https://arxiv.org/abs/2612.34098) · Zenodo [`10.5281/zenodo.25569629`](https://doi.org/10.5281/zenodo.25569629)）  
> **原始归档数据**：[`data/archive/14_mmlu_14042_intelligence_lossless/`](../../data/archive/14_mmlu_14042_intelligence_lossless/) · [`data/archive/15_mmlu_bstar_pareto_and_gsm8k/`](../../data/archive/15_mmlu_bstar_pareto_and_gsm8k/)

---

## 一、把长期混为一谈的两件事彻底拆开

过去业界讨论“4-bit 量化到底无不无损”，几乎总是把两件性质完全不同的事情混成一团：

1. **Mode 1（计算误差 / 数值漂移）**：浮点累加不满足结合律导致跨 TP、跨 batch、跨硬件结果漂移。AllINT4 通过 **Q32 精确整数累加**把这一项在无溢出线性层内严格归零（ $`\Delta C_{\text{compute}} \equiv 0`$ ）。
2. **Mode 2（表示误差 / 智力保留边界）**：即使计算过程逐比特精确，单切片 INT4 压缩权重本身是否损失模型能力？如果会损失，**到底需要多少 bit 才能跨过精度/翻转率门槛**？

在把 Mode 1 当作“零计算漂移标尺”之后，我们就可以干净地研究最本质的第一性原理问题：**维持一个大模型的智能，究竟需要多少 bit？**

---

## 二、边际密度翻转定律（Margin-Density Flip Law）与零自由参数理论

对于任意 4 选 1 评测集（ $`N=14{,}042`$ 题全集 MMLU），设 BF16 原模型输出 logits 的 Top-1 与 Top-2 边际间距为 $`\Delta = z_{(1)}^0 - z_{(2)}^0 \ge 0`$ ，Gini 不纯度均值为 $`\overline{G}(M) = \mathbb{E}_x[1 - \sum_k P_0(k)^2]`$ ，平局边界处的边际密度为 $`p_\Delta^{(M)}(0^+)`$ ，真值落入 Top-2 的条件概率为 $`\rho_{\text{tie}}(M)`$ 。

### 1. 成立前提、局部渐近定理与经验拟合的区分

本节的解析公式（定理 2）是在以下**完整且明确的六项假设**下成立的**局部渐近定理（asymptotic theorem）**，而非对任意扰动无条件成立的恒等式：
- **局部小且各向同性 / 可交换的 logit 扰动**：量化引入的 4 选项 logit 误差向量 $`\delta z`$ 在小扰动极限（ $`\|\delta z\| \to 0`$ ）下满足局部各向同性或分量可交换，且与全 1 常数平移正交（orthogonal to constant logit shift）；
- **扰动与原边际 $`\Delta`$ 局部独立**：在近决策边界处，扰动方差不随 $`\Delta`$ 剧烈变化；
- **光滑正边界密度**：Top-1 / Top-2 边际分布 $`p_\Delta^{(M)}(\Delta)`$ 在 $`\Delta \to 0^+`$ 处光滑连续且严格为正（ $`p_\Delta^{(M)}(0^+) > 0`$ ）；
- **二路平局主导（two-way tie dominance）**：小扰动触发的翻转主要由 Top-1 与 Top-2 竞争主导，被抑制的第 3、第 4 选项越顶概率高阶可忽略；
- **标准化边际扰动的分布形态（决定精确常数 $`\sqrt{2/\pi}`$ 的高斯假设）**：设标准化 Top-1/Top-2 边际扰动为对称单位方差随机变量 $U$（ $`\mathbb{E}[U]=0,\mathrm{Var}(U)=1`$ ，正部记作 $`U_+ = \max(U, 0)`$ ）。仅凭前四项假设只能确定一般渐近形式，其精确前置系数依赖于 $`\mathbb{E}[U_+]`$ ；具体常数 $`\sqrt{2/\pi}`$**仅在进一步满足高斯扰动假设 $`U \sim \mathcal{N}(0, 1)`$（此时 $`\mathbb{E}[U_+] = 1/\sqrt{2\pi}`$ ）时成立**；
- **边界校准 / 标签平衡条件（决定准确率一阶抵消的条件）**：聚合准确率净掉点满足二次收敛 $`|\Delta\mathrm{Acc}| = O(\overline{\mathrm{KL}}_{\mathrm{ABCD}})`$ ，需要额外满足平局边界处的**标签平衡条件** $`P(y = y_{(1)} \mid \Delta \to 0^+) = P(y = y_{(2)} \mid \Delta \to 0^+)`$ ，使边界上的 $`1\to 0`$ 与 $`0\to 1`$ 翻转在一阶精确抵消。

> **失效边界与反例提醒**：
> 1. 若扰动是对抗性的、强非各向同性的，或专门作用于非 Top-2 选项（例如仅扰动被大幅抑制的第 3 个 logit 而不扰动 Top-1/Top-2），上述前置系数与 $`\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}`$ 关系将被破坏。
> 2. **非高斯径向混合反例**：比较 $`\sigma U`$ 与 $`\sigma R U`$（其中 $`R \in \{0, \sqrt{2}\}`$ 等概率取值且与 $U$ 独立），二者均满足 $`\mathbb{E}[R^2]=1`$ 与完全相同的二阶平均 $`\overline{\mathrm{KL}}_{\mathrm{ABCD}}`$ ，但 $`\mathbb{E}[(RU)_+] = \mathbb{E}[R]\,\mathbb{E}[U_+] = \frac{1}{\sqrt{2}}\,\mathbb{E}[U_+]`$ ，翻转率被缩放为原来的 $`1/\sqrt{2}`$ 倍。可见前四项假设本身并不足以锁定 $`\sqrt{2/\pi}`$ 。
> 3. **缺少边界标签平衡的反例**：若在 $`\Delta \to 0^+`$ 边界上真值恒为 $`y = y_{(1)}`$（ $`P(y = y_{(1)} \mid \Delta \to 0^+) = 1`$ ），则每一次边界翻转都是单向的 $`1 \to 0`$ ，不存在一阶抵消，最坏情况下退化为 $`|\Delta\mathrm{Acc}| = \Theta(\sigma) = \Theta(\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2})`$ 。
> 4. 下文在有限位宽区间（7 档 $`\rho`$ ）上对 $`\log F_{\text{corr}}`$ 与 $`\log \overline{\mathrm{KL}}_{\mathrm{ABCD}}`$ 做的线性回归属于**经验幂律拟合（empirical power-law fit）**，应与上述 $`\sigma \to 0`$ 局部渐近定理严格区分。

在前述前四项结构假设下，对于一般对称单位方差标准化边际扰动 $U$（ $`\mathbb{E}[U]=0,\mathrm{Var}(U)=1`$ ），从局部 Fisher-Rao 展开与光滑边界出发，可导出**一般无自由参数**的正误翻转率渐近定律：

```math
F_{\text{corr}}(M, b) = \kappa_{\text{corr}}(M)\,\overline{\mathrm{KL}}_{\mathrm{ABCD}}(M, b)^{1/2} + o\!\left(\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}\right), \qquad \kappa_{\text{corr}}(M) = \rho_{\text{tie}}(M)\,\frac{2\,\mathbb{E}[U_+]}{\sqrt{\overline{G}(M)}}\,p_\Delta^{(M)}(0^+).
```

特别地，在**高斯扰动假设 $`U \sim \mathcal{N}(0, 1)`$** 下，代入 $`\mathbb{E}[U_+] = 1/\sqrt{2\pi}`$（即 $`2\,\mathbb{E}[U_+] = \sqrt{2/\pi}`$ ），即得到正文数值验证所用的高斯解析前置系数：

```math
\kappa_{\text{corr}}^{\text{Gauss}}(M) = \rho_{\text{tie}}(M)\,\sqrt{\frac{2}{\pi\,\overline{G}(M)}}\,p_\Delta^{(M)}(0^+).
```

在高置信度（锐利）模型极限下，积分恒等式给出 $`\overline{G}(M) \approx p_\Delta^{(M)}(0^+)`$ ，由此揭示了三重压制机制（解释了为何前置系数远小于 Pinsker 界 $0.7071$ ）：
- 仅有靠近决策边界（ $`\Delta \sim \sigma_\Delta`$ ）的样本会翻转；
- 只有当真值恰好位于 Top-1/Top-2 之中（比例 $`\rho_{\text{tie}}`$ ）才会产生正误翻转；
- 在满足上述**边界标签平衡条件** $`P(y = y_{(1)} \mid \Delta \to 0^+) = P(y = y_{(2)} \mid \Delta \to 0^+)`$ 时， $`1\to 0`$ 与 $`0\to 1`$ 翻转一阶精确抵消，使得聚合准确率净掉点满足二次收敛 $`|\Delta\mathrm{Acc}| = O(\overline{\mathrm{KL}}_{\mathrm{ABCD}})`$ ，而逐题翻转率仅按 $`O(\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2})`$ 慢收敛（若不满足边界平衡，最坏情况退化为 $`|\Delta\mathrm{Acc}| = \Theta(\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2})`$ ）。

### 2. 临界位宽相变门槛 $`b^*(M, \epsilon)`$ 的精确不等式与边界澄清

设 $`p_{10} = n_{10}/N`$ 与 $`p_{01} = n_{01}/N`$ 分别为 $`1\to 0`$ 与 $`0\to 1`$ 的逐题翻转比例。由精确恒等式

```math
|\Delta\mathrm{Acc}| = |p_{01} - p_{10}| \;\le\; p_{10} + p_{01} = F_{\text{corr}}
```

可知，在**同一容差 $`\epsilon`$** 下，**唯一无条件成立**的临界位宽弱序关系为：

```math
b^*_{\text{acc}}(M,\epsilon) \;\le\; b^*_{\text{flip}}(M,\epsilon).
```

**明确撤回任何无条件的 $`b^*_{\text{McNemar}}(M,\alpha) \le b^*_{\text{flip}}(M,\epsilon)`$ 断言**： $`b^*_{\text{McNemar}}(M,\alpha)`$ 与 $`b^*_{\text{flip}}(M,\epsilon)`$ 之间并**不存在**仅由阈值定义无条件决定的单调顺序，其相对大小取决于翻转的方向不对称性（ $`n_{10}`$ vs $`n_{01}`$ ）、样本量 $N$ 以及人为选定的 $`(\alpha, \epsilon)`$ 。
- **精确反例**：取 $`N = 14{,}042`$ 、 $`\epsilon = 0.005`$ 、 $`\alpha = 0.05`$ ，若 $`n_{10} = 10, n_{01} = 0`$ ，则逐题翻转率 $`F_{\text{corr}} = 10 / 14{,}042 \approx 0.000712 < 0.005 = \epsilon`$（已通过翻转率门槛），但精确双侧 McNemar 检验 $`p = 2 / 2^{10} \approx 0.001953 < 0.05 = \alpha`$（未通过 McNemar 门槛），从而出现 $`b^*_{\text{McNemar}}(\alpha) > b^*_{\text{flip}}(\epsilon)`$ 。
- **本文 6 模型 MMLU 经验网格观察与归档字段精确口径**：在本文归档的 6 模型全集 MMLU Pareto 网格上（在近似对称翻转与 $`\epsilon_{\text{acc}}=0.005, \alpha=0.05`$ 设定下），**经验上观察到** $`b^*_{\text{acc}} \le b^*_{\text{acc\_and\_mcnemar}} \le b^*_{\text{flip}}`$ 。同时需要精确说明：归档数据 `Llama-3.1-8B-Instruct_pareto_act.json`（ $`\epsilon_{\text{acc}}=0.005, \alpha=0.05`$ ）中记录的 `8.250256948 bit` 是**联合门槛字段 `bstar_discrete_acc_and_mcnemar`**（与单指标 `bstar_discrete_acc_only` 在离散 7 档网格上重合为 `8.250256948 bit`，而仅在 `Qwen2.5-7B-Instruct` 上二者于离散网格分离为 `7.0745` vs `8.2503 bit`），并非独立的纯 McNemar 门槛。即便如此，上述恒等式与（在边界平衡下的）收敛阶数分离仍从第一性原理说明了量化社区的常见现象：**为什么聚合准确率已经几乎打平（ $`|\Delta\mathrm{Acc}| < 0.2\text{ pp}`$ ），逐题翻转率（Flips）却仍可达 $`1\%\text{--}3\%`$（而在单切片 4-bit 下更高达 $`8\%\text{--}33\%`$ ）？**

---

## 三、674,016 次全集 MMLU 盲测实证（6 模型 × 7 档量化臂 + BF16 基线 × 14,042 题）

我们在 **Domain 14 与 Domain 15 完全一致的 6 个主流开源大模型**（`Qwen3.5-0.8B`、`Qwen3-4B-Instruct-2507`、`Qwen3.5-4B`、`Qwen2.5-7B-Instruct`、`Qwen3-8B`、`Llama-3.1-8B-Instruct`）上，于 **全集 14,042 题 MMLU** 与 **7 档连续混合切片比例 $`\rho \in \{0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00\}`$** 上完成严格配对盲测（原始 JSON 归档于 `data/archive/15_mmlu_bstar_pareto_and_gsm8k/`）：
- **量化臂评测数**：`6 × 7 × 14,042 = 589,764` 次；
- **BF16 基线臂评测数**：`6 × 14,042 = 84,252` 次；
- **总评测数**：`589,764 + 84,252 = 674,016` 次。

此外，Domain 14（`data/archive/14_mmlu_14042_intelligence_lossless/`）归档了同 6 个模型在全集 14,042 题 MMLU 上固定单切片 `T1` 与全双切片 `T2`（~8.01b）的独立配对基准结果。

| 核心检验项目 | 实测检验结果（6 模型 × 14,042 题全集 MMLU，直接取自归档 JSON） | 结论 |
|---|---|---|
| 经验幂律拟合（ $`F_{\text{corr}} \propto \overline{\mathrm{KL}}^{\beta}`$ ） | **6/6 模型对数拟合 $`R^2_{\log} = 0.9971\text{--}0.9997`$**（均值 `0.9983`），实测指数均值 **`0.5105 ± 0.0251`**（样本标准差，6 模型范围 `0.4631–0.5307`，渐近理论指数 `0.5000`） | ✅ 与渐近标度一致 |
| 零自由参数解析预测 $`\kappa_{\text{corr}}(M)`$（给定实测 $`\overline{\mathrm{KL}}`$ ） | 4 个锐利模型 **零自由参数 $`R^2 = 0.937\text{--}0.995`$**（`Qwen3-4B-Instruct-2507: 0.9949`、`Qwen3-8B: 0.9861`、`Qwen3.5-4B: 0.9503`、`Qwen2.5-7B-Instruct: 0.9373`）；另 2 个较低置信/平缓边界模型为 `Llama-3.1-8B-Instruct: 0.8236`、`Qwen3.5-0.8B: 0.7323` | ✅ 锐利区高精度吻合 |
| 跨模型敏感度排序预测 | 6/6 模型理论 $`\kappa_{\text{corr}}(M)`$ 与实测跨网格均值/OLS 斜率 **Spearman $`\rho = 0.943`$**（在中段网格 $`\rho \in \{0.35, 0.50\}`$ 达 **`1.000`**；仅理论值几乎并列的 `Llama-3.1-8B-Instruct` `0.4107` 与 `Qwen3.5-4B` `0.4019` 在极端点位存在微小换序） | ✅ 强单调相关 |
| 诚实负结果：单切片 T1 是否掉点？双切片 T2 如何？ | **Domain 14（固定 T1/T2）**：6/6 模型单切片 T1 均出现显著掉点（`-1.12` 至 `-6.20 pp`，McNemar $`p \le 2.34\times 10^{-6}`$ ）；双切片 T2（~8.01b）**6/6 模型 McNemar 检验未检出显著差异**（ $`\lvert \Delta\mathrm{Acc}\rvert  \le 0.19\text{ pp}, p \in [0.224, 1.000]`$ ），且配对 95% Bootstrap 置信区间紧凑（如 `Llama-3.1-8B-Instruct` T2 为 `[-0.292, +0.157] pp`， $p=0.581$ ）。<br>**Domain 15（Pareto 7 档扫描）**： $`\rho=0.0`$（~4.52–5.53b）掉点 `-0.86` 至 `-6.72 pp`（ $`p \le 3.73\times 10^{-4}`$ ）； $`\rho=1.0`$（~8.25b）6/6 模型均满足 $`\lvert \Delta\mathrm{Acc}\rvert  \le 0.18\text{ pp}`$ 且 McNemar 未检出显著差异（ $`p \in [0.052, 1.000]`$ ，如 `Llama-3.1-8B-Instruct` 95% CI `[-0.214, +0.207] pp`， $p=1.000$ ）。 | ✅ 证伪“纯 4-bit 零掉点” |
| 诚实证伪：仅靠输入激活能量 $`E_{\text{top}}^{\text{act}}`$ 代理分配切片？ | 端到端 $`R^2_{\text{e2e}} \in [-1.20, +0.41]`$（精确 `-1.1981` 至 `+0.4142`），**明确证伪**，证明必须结合输出 Fisher / KKT 敏感度 | ✅ 诚实证伪 |

> **统计推断严谨性说明**：McNemar 检验未检出显著差异（ $p > 0.05$ ）且配对 95% Bootstrap 置信区间落在 $`\pm 0.3\text{ pp}`$ 量级内（如 `Llama-3.1-8B-Instruct` Domain 14 T2 为 `[-0.292, +0.157] pp`），仅说明在该样本量下未观察到统计显著退化；**未拒绝零假设本身不等价于证明严格统计等价**，若需证明严格统计等价，必须预先给定等价界 $`\delta`$ 并执行 TOST（双单侧检验）或置信区间等价检验。

---

## 四、全集 1,319 题 GSM8K 生成式配对评测（2 模型 × 1,319 题 = 2,638 题配对样本，10,552 次臂评测）

为避免仅靠判别式 MMLU 下结论，我们同时在完整 1,319 题 GSM8K 自由生成推理上完成 2 个模型（`Qwen2.5-7B-Instruct`、`Qwen3-4B-Instruct-2507`）的 4 臂配对实测（每模型 1 组 BF16 基线 + 3 档量化臂 $`\rho \in \{0.0, 0.35, 1.0\}`$ ，共 `2 × 3 × 1,319 = 7,914` 次量化臂 + `2 × 1,319 = 2,638` 次 BF16 基线 = `10,552` 次评测，归档于 `data/archive/15_mmlu_bstar_pareto_and_gsm8k/`）：

| 模型 | BF16 原版 | T1 单切片 ( $`\rho=0.0`$, ~4.52–4.72b) | 混合 $`\rho=0.35`$ (~6.77–7.25b) | T2 双切片 ( $`\rho=1.0`$, ~8.25b) |
|---|---:|---:|---:|---:|
| **Qwen2.5-7B-Instruct** | `90.98%` | `89.08%` (`-1.90 pp`, 95% CI `[-3.49, -0.38]`, $p=0.021$, Flips `8.26%`, MedDiv `8`) | `90.22%` (`-0.76 pp`, 95% CI `[-2.20, +0.61]`, $p=0.358$, Flips `7.28%`, MedDiv `10`) | **`90.37%`** (`-0.61 pp`, 95% CI `[-1.59, +0.30]`, $p=0.243$, Ret `98.17%`, Flips `2.73%`, ExactTok `34.1%`, MedDiv `51`) |
| **Qwen3-4B-Instruct-2507** | `88.93%` | `87.19%` (`-1.74 pp`, 95% CI `[-3.41, -0.23]`, $p=0.038$, Flips `8.57%`, MedDiv `10`) | `88.10%` (`-0.83 pp`, 95% CI `[-2.43, +0.68]`, $p=0.329$, Flips `7.96%`, MedDiv `11`) | **`89.16%`** (`+0.23 pp`, 95% CI `[-0.83, +1.29]`, $p=0.780$, Ret `97.95%`, Flips `3.87%`, ExactTok `27.9%`, MedDiv `78`) |

结果高度一致：单切片 4-bit 在完整长链推理上会于第 8–10 个 token 处提前分叉并导致统计显著掉点（ $`-1.74\text{--}-1.90\text{ pp}, p < 0.04`$ ），而通过 Radix-16 位平面无缝追加第二切片（T2）即可把中位分叉点推后 5–8 倍（`51–78` tokens），使 McNemar 检验不再检出显著差异（ $p = 0.243$ / $0.780$ ；同样需注意 $p > 0.05$ 且受限于 $`N=1{,}319`$ 的置信区间宽度，仅代表未检出显著差异，严格等价仍需预设等价界 $`\delta`$ 做 TOST/区间检验）。

---

## 五、总结：AllINT4 的真正护城河

- **不是“吹嘘纯 4-bit 永不掉点”**，而是用同一套列式 Radix-16 INT4 物理基座，把 **Mode 1（Q32 零漂移精确累加）** 与 **Mode 2（从 ~4.5-bit 到 ~8.25-bit 按需连续跨越 $`b^*(M,\epsilon)`$ 相变边界）** 统一起来。
- 所有原始 JSON 数据与评测脚本均已公开，欢迎任何同行拿更难的基准（MATH-500 / HumanEval+ / SWE-bench Verified）与更尖锐的反例继续检验。
