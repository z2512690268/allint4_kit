# U18 深度精读审计报告：纯整数非线性（5.2）与单遍 E8M0 移位在线 Softmax（5.3）vs 先驱文献全维度对照

- **任务单元**：`U18_5.2_5.3_Int_Nonlin_and_Softmax`
- **对应主张**：
  - **5.2**：`Q52/Q58` 纯整数非线性（`Softmax / SiLU / RMSNorm` 及 `Q26/Q30` 档 `LayerNorm / GELU / ln / RoPE`）击穿硬件 IEEE-754 `FP64`（及 `FP32`），零浮点张量、零校准、零查找表（LUT）、0-ULP 批不变（实现见 `allint4/core/triton_pure_int.py`、`allint4/inference/pure_int_llm.py`）。
  - **5.3**：单遍 `E8M0` 移位在线 Softmax（`e8m0_online_attention_int64`，实现见 `allint4/core/zero_exp_attention.py`）——将 $\tilde{s}_j = s_j / \ln 2$ 对称拆分为整数指数 $e_j = \mathrm{round}(\tilde{s}_j)$ 与余项 $u_j \in [-\tfrac{1}{2}, \tfrac{1}{2}]$，以拉格朗日余项闭式阶数 $m^*(b)$ 泰勒多项式算 $2^{u_j}$，块合并以纯整数右移 `>> (E_new - E_old)` 替代浮点 `exp(m_old - m_new)`，在 `Qwen2.5-7B-Instruct` 全 28 层（线性层仍为 FP16 cuBLAS）实现 `19,464,192 / 19,464,192 = 100.00%` FP16 逐比特一致。
- **精读覆盖核验（6/6 全文精读，零漏读）**：
  1. `2101.01321`（**I-BERT**, ICML 2021）：总页数 `15`，已读 `1–15`（含附录 A/B/C），`COMPLETE`
  2. `2606.17781`（**MIVE**, arXiv Jun 2026）：总页数 `4`，已读 `1–4`，`COMPLETE`
  3. `2511.21513`（**IntAttention**, MLSys 2026）：总页数 `14`，已读 `1–14`，`COMPLETE`
  4. `2604.02292`（**Taming the Exponential / HCCS**, arXiv Apr 2026）：总页数 `9`，已读 `1–9`，`COMPLETE`
  5. `2609.09721`（**EFQ-Softmax**, arXiv Sep 2026）：总页数 `12`，已读 `1–12`，`COMPLETE`
  6. `2505.14201`（**FLASH-D**, arXiv May 2025）：总页数 `7`，已读 `1–7`，`COMPLETE`

---

## 0. 我方主张 5.2 / 5.3 核心实现与物理边界核查（对照仓库源码）

在逐篇对标前，先严格核实我方仓库源码中 **5.2** 与 **5.3** 的真实实现细节与诚实边界，避免任何“纸面夸大”：

1. **主张 5.2（`triton_pure_int.py` + `pure_int_llm.py`）**：
   - **三档纯 `int64` 非线性**：
     - `Q16/Q24` 快速档（5 次 Horner `exp2` + 8 步 Newton `isqrt`）；
     - `Q26/Q30` 击穿 `FP32` 档（8 次居中 Horner `exp2` + 10 步 Newton `isqrt` + `tanh-GELU` + `(m-1)/(m+1)` 奇次级数 `ln`，`pure_int_llm.py` 用此档在 H20 跑通 `Qwen3-8B` 全 36 层 0 浮点推理与 KV-Cache 增量解码/采样，`bs=1 == bs=8` 严格 `0 ULP`）；
     - `Q52/Q58` 击穿 `FP64` 档（29-bit 分词 `_mul_q58`/`_mul_q52` + 2 步 Newton 倒数 `_div_q58_unit` + 60 位 `Decimal` 预计算常数的 13 次居中 Horner `_int_exp2_neg_q58` + 6 步无除法 Newton `isqrt` 的 `_int_rmsnorm_q52_kernel`）。对照 50 位 `Decimal` 真值：`Softmax` 领先 FP64 `1.41×`（`4.21e-17` vs `5.95e-17`）、`SiLU` 领先 `10.22×`（`1.66e-16` vs `1.70e-15`）、`RMSNorm` 领先 `2.51×`（常态）/ `3.89×`（1000×离群值），三者合计 `0.183 ms`。
   - **第一性原理物理本质与硬边界**：`Q58` 之所以能击穿 IEEE-754 `FP64`，数学本质是以牺牲 `FP64` 的 11-bit 指数动态范围（$10^{\pm 308}$）为代价，在有界区间（`Q52` 严格要求 $|x| < 2048$，且 `triton_int_rmsnorm_q52` 断言 `D <= 4096`）内把定点有效尾数扩展到 **58 bit（比 FP64 的 53 bit 多出 5 bit）**，并叠加经典 Cody–Waite 缩域 + 高阶 Horner + Newton–Raphson。这是一笔清晰的**精度–动态范围–算力税**权衡：在无专用 ASIC 硬件、仅靠 GPU 标量/分词 `int64` ALU 运行时，吞吐远低于 FP16/BF16 Tensor Core / SFU，且缺乏 28nm/7nm 门级综合面积功耗对标。
2. **主张 5.3（`zero_exp_attention.py` 中的 `e8m0_online_attention_int64`）**：
   - **算法机制**：输入 $\tilde{s}_j = s_j/\ln 2$（`Q{q_out}` `int64`）与 $V$（`Q{q_out}` `int64`），每 token 对称拆分 $e_j = \mathrm{round}(\tilde{s}_j) \in \mathbb{Z}$ 与 $u_j \in [-\tfrac{1}{2}, \tfrac{1}{2}]$，以闭式拉格朗日余项阶数 $m^*(b) = \min\{m : \sqrt{2}(\ln 2)^{m+1}/((m+1)!\,2^{m+1}) < 2^{-(b+1)}\}$（如 $b=16 \to 5, b=32 \to 9, b=48 \to 12, b=52 \to 13$）在 `Q52` 算 $2^{u_j}$；按 `chunk_size=32` 流式分块求局部最大整数指数 $E_c = \max e_j$，右移对齐至 `w40` 做 2×2-limb 精确 `O_c = sum(w40 * v)` 与 `Z_c = sum(w40)`；跨块合并 `(O_run, Z_run, E_run)` 仅用**纯整数右移 `>> (E_new - E_run)` 与 `>> (E_new - E_c)`**（彻底省去 FlashAttention 的浮点 `exp(m_old - m_new)` 重缩放与两阶段全局 $s_{\max}$ 预扫）；末端以 6-bit 分步无溢出整数长除输出 `Q{q_out}`。
   - **诚实边界**：① 跨块右移 `>>` 截断低位，**不具备 `Q32` 固定网格的严格 Kulisch 结合律**（靠 12-bit 保护位在 `Q16/Q26/Q32` 下 `chunk=16/32/64/full` 为 `0 ULP`，在 `Q48` 下存在 **`52 ULP`** 块尺寸差异）；② `Qwen2.5-7B-Instruct` 全 28 层 `100.00%` FP16 逐比特一致实验（`19,464,192 / 19,464,192` logits，`KL = 0.0`）中，**所有线性层仍运行在 FP16 cuBLAS**，而非全栈 `Q32` 线性层联跑；③ 核内按 1 row / Triton program 顺序扫描 `T`，用 `int64` 2×2-limb 标量乘加完成 `PV`，无法利用 GPU Tensor Core 矩阵引擎，吞吐无优势。

---

## 1. 论文精读一：`2101.01321` — I-BERT: Integer-only BERT Quantization (ICML 2021)

- **作者/机构/出处**：Sehoon Kim, Amir Gholami, Zhewei Yao, Michael W. Mahoney, Kurt Keutzer (UC Berkeley)，ICML 2021 (PMLR 139)，15 页（全文已读 p.1–15）。

### (1) 核心问题与适用前提
- **核心问题**：早期 Transformer 量化（Q-BERT、Q8BERT、Bhandare et al.）均属模拟/伪量化，将 `GELU / Softmax / LayerNorm` 留在 FP32，导致必须反复反量化/重量化，且无法部署到无浮点单元（FPU）的边缘整数处理器（如 ARM Cortex-M）或充分榨干 Turing INT8 Tensor Core（p.1–3, Fig. 1）。
- **适用前提**：① 依赖**均匀对称静态量化**（所有激活尺度 $S$ 在推理期固定，离线预计算，p.4 & Appendix A.2 p.14）；② 必须进行下游任务级 **量化感知微调（QAT）**（大任务 6 epochs、小任务 12 epochs，含学习率与 dropout 网格搜索，Appendix C.2 p.14）；③ 仅针对编码器型小/中模型（BERT/RoBERTa-Base/Large，短序列 `SL=128/256`）。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化定理证明；仅引用经典插值多项式理论（Waring 1779, Stewart 1996）给出拉格朗日插值公式（Eq. 3, p.4）及余项公式 $|f(x)-L(x)| = \left|\frac{f^{(n+1)}(\xi)}{(n+1)!}\prod_{i=0}^n(x-x_i)\right|$（Appendix B Eq. 16, p.14），指出高阶多项式在低比特整数下易乘法溢出（每次乘法需双倍位宽，§3.3 p.4–5），故一律压至 **2 阶多项式**。
- **二阶整数多项式原语 `I-POLY`（Alg. 1, p.4）**：对 $a(x+b)^2+c$（$x=qS$），预计算 $q_b = \lfloor b/S\rfloor$、$q_c = \lfloor c/(aS^2)\rfloor$、$S_{\mathrm{out}} = aS^2$（注：Alg. 1 第 4 行原文误印为 $\lfloor aS^2\rfloor$，Footnote 1 指出均为静态预计算），在线仅算 $q_{\mathrm{out}} = (q+q_b)^2 + q_c$。
- **整数 `i-GELU`（§3.4, Eq. 4–9, Alg. 2, p.5–6）**：利用 $\mathrm{erf}$ 奇对称性与大值饱和特性，在 $[0, -b]$ 上拟合二阶多项式：
  $$L(x) = \mathrm{sgn}(x)\left[a\big(\mathrm{clip}(|x|, \max=-b) + b\big)^2 + 1\right], \quad a = -0.2888,\ b = -1.769 \quad (\text{Eq. 8})$$
  $$\mathrm{i\text{-}GELU}(x) = \frac{x}{2}\left(1 + L\!\left(\frac{x}{\sqrt{2}}\right)\right) \quad (\text{Eq. 9})$$
  在 $[-4, 4]$ 上误差（Table 1, p.6）：$L_2 = 0.0082$，$L_\infty = 0.018$（优于 `h-GELU` 的 $0.031 / 0.068$，甚至略优于浮点近似 $x\sigma(1.702x)$ 的 $0.012 / 0.020$）。
- **整数 `i-exp` / `i-Softmax`（§3.5, Eq. 10–14, Alg. 3, p.6–7）**：先减去最大值 $\tilde{x}_i = x_i - x_{\max} \le 0$，做**以 2 为底的缩域分解** $\tilde{x} = (-\ln 2)z + p$，其中 $z = \lfloor -\tilde{x}/\ln 2\rfloor \in \mathbb{Z}_{\ge 0}$、$p \in (-\ln 2, 0]$，于是 $\exp(\tilde{x}) = 2^{-z}\exp(p) = \exp(p) \gg z$（Eq. 12，作者明确引注该思路源自 HP Itanium 2 的 Detrey & de Dinechin 2005 / Thomas et al. 2004）。在 $(-\ln 2, 0]$ 上以 $L_2$ 拟合二次多项式：
  $$L(p) = 0.3585(p + 1.353)^2 + 0.344 \approx \exp(p), \quad \mathrm{i\text{-}exp}(\tilde{x}) = L(p) \gg z \quad (\text{Eq. 13–14})$$
  最大绝对误差仅 $1.9 \times 10^{-3}$（小于 8-bit 单位间隔步长 $1/256 = 3.9 \times 10^{-3}$）。Softmax 在 INT32 中算 $q_{\mathrm{exp}} / \sum q_{\mathrm{exp}}$。
- **整数 `LayerNorm`（§3.6, Eq. 15, Alg. 4, p.6–7）**：动态计算通道均值 $\mu$ 与方差 $\sigma^2$ 后，用 Crandall & Pomerance (2006) 整数牛顿开方 `I-SQRT(n)`：初值 $x_0 = 2^{\lceil\mathrm{Bits}(n)/2\rceil}$，迭代 $x_{i+1} = \lfloor(x_i + \lfloor n/x_i\rfloor)/2\rfloor$ 至 $x_{i+1}\ge x_i$，对任意 INT32 输入至多 4 次迭代即得精确 $\lfloor\sqrt{n}\rfloor$。

### (3) 数值格式、编码、尺度与比特开销
- **MatMul & Embedding**：对称静态 INT8 权重与激活（`[-128, 127]`），INT8×INT8 乘法 + INT32 累加。
- **非线性算子**：直接消费 MatMul 输出的 **INT32** 累加值，计算后经 HAWQV3 二进分数（dyadic）重缩放量化回 **INT8**（Appendix C.1, p.14）。全程无 LUT、无块浮点 `E8M0`，尺度均为静态标量。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：需在每个 GLUE 任务上做 QAT 微调（6–12 epochs + 超参网格搜索），并静态校准冻结各层激活尺度 $S$。
- **在线开销**：所有非线性均为 $O(1)$ 整数乘加/移位/除法；`i-Softmax` 仍为传统**两遍物化**算法（需先求整行 `max(q)`，再求 `i-exp` 与整行求和与除法，复杂度 $O(L^2)$ 内存与计算），非在线分块（FlashAttention）结构。

### (5) 硬件/内核/系统实现
- **软件栈**：PyTorch 开源实现（`github.com/kssteven418/i-bert`），并在 **TensorRT 7.2.1 + CUDA 11.1 + cuDNN 8.0** 中手写自定义纯整数非线性插件内核，部署于单卡 **NVIDIA Tesla T4 GPU**（Turing INT8 Tensor Core，Appendix C.4 p.15）。
- **实测延迟加速（Table 3, p.8）**：相对朴素 FP32 TensorRT，INT8 I-BERT 在 `BERT-Base` 上平均提速 **`3.08×`**（`2.42×–3.39×`，`SL=128/256, BS=1..8`），在 `BERT-Large` 上平均提速 **`3.56×`**（`3.19×–4.00×`，峰值 `4.00×` 见于 `SL=128, BS=2`）。但作者在 Appendix C.4 坦承未接入闭源 NVIDIA TensorRT Transformer 融合插件，且基线是 **FP32 而非 FP16**，也未在真正的无 FPU 边缘 MCU（Cortex-M）上实测（p.8 §4.2）。

### (6) 实验规模、模型、基准与精确量化结果
- **精度评估（Table 2, p.8，GLUE 9 项开发集，剔除 WNLI）**：
  - `RoBERTa-Base`：FP32 均分 `86.0` vs I-BERT INT8 `86.3`（**`+0.3`**；RTE `+1.4`、CoLA `+1.3`、SST-2 `+0.6`、MNLI-m `-0.3`、STS-B `-0.3`、QQP `-0.2`）。
  - `RoBERTa-Large`：FP32 均分 `89.0` vs I-BERT INT8 `89.5`（**`+0.5`**；MRPC `+1.2`、CoLA `+1.0`、RTE `+0.7`、MNLI-m/mm/QNLI 均 `+0.4`）。
- **GELU 消融（Table 4, p.8，RoBERTa-Large 4 任务均值）**：FP32 GELU `92.3`，`h-GELU` `92.0`（RTE 掉 `1.1`），`i-GELU` `92.7`（超 `h-GELU` `+0.7`）。

### (7) 已知局限与盲区
1. **强依赖 QAT 微调与静态尺度**：面对现代自回归 LLM（Llama/Qwen 7B+）的严重动态通道离群值（$100\times\text{--}1000\times$）和零样本 PTQ 场景，静态 INT8 尺度与二阶多项式（误差 $1.8\times 10^{-2} / 1.9\times 10^{-3}$）无法无损保真。
2. **算子覆盖停留在 2021 编码器架构**：无 `RMSNorm`、`SiLU/SwiGLU`、`RoPE`、KV-Cache 增量解码、长上下文在线 Softmax。
3. **INT32 位宽瓶颈限制多项式阶数**：作者受限于 INT32 溢出（§3.3），止步于 2 阶多项式，未探索 `int64` 分词算术突破 FP32/FP64 精度天花板。
4. **对比基线偏旧**：T4 延迟仅对比 FP32（未比 FP16 Tensor Core），且未做跨 batch/设备逐比特确定性验证。

### (8) 与我方方案（5.2 / 5.3）的硬核逐维对照
- **对方领先/碾压我方之处**：① **先驱地位**：2021 年即开创“全图纯整数 Transformer 推理 + 以 2 为底缩域移位 `exp(p)>>z` + 整数 Newton `isqrt`”范式；② **真实 GPU 端到端提速**：借助 INT8 Tensor Core（TensorRT）达成 `3.08×–3.56×` 实测加速，而我方 `pure_int_llm.py` / `triton_pure_int.py` 基于 `int64` 标量/分词 Triton 核在商用 GPU 上反而慢于 FP16 cuBLAS。
- **本质重叠**：① 纯整数非线性免 FPU 推理思想；② `exp` 以 2 为底缩域分解 + 多项式逼近 + 右移（I-BERT Eq. 12–14 vs 我方 `_int_exp2_neg_q24/q30/q58` 与 `e8m0_online_attention_int64`）；③ 整数 Newton 开方（I-BERT Alg. 4 vs 我方 `triton_int_rmsnorm` / `_q26`）。
- **我方真实窄增量**：① 零 QAT、零静态校准、零 LUT，覆盖现代自回归 LLM 全算子（`RMSNorm / SiLU / RoPE / GQA / KV-Cache / Top-p 采样`，跑通 8.2B 36 层 Qwen3-8B）；② 引入 64-bit 分词定点（`Q26/Q30` 与 `Q52/Q58`）+ 高阶居中 Horner + 无除法 Newton `isqrt`，将纯整数非线性精度推进至击穿硬件 FP32/FP64；③ 将 Softmax 从两遍物化推进至单遍 `E8M0` 移位在线分块（5.3）并证明 0-ULP 批不变性。

### (9) 判定修正与方向 A 启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 判定影响**：**5.2 维持 `P`**，但需在对照说明中明确 I-BERT 已经确立了 `exp(x)=poly(p)>>z` 与整数 Newton `isqrt` 的全部底层算法原型；我方 5.2 是高阶高精度 `int64` 扩展而非范式发明。
- **对方向 A 启示**：I-BERT 证明只有在硬件层面把线性层跑在原生低比特整数矩阵阵列（INT8/INT4 Tensor Core）上、同时把非线性压缩为低成本整数原语，端到端才有真实加速。下一代原生整数芯片设计中，应为非线性提供**硬件级可变精度整数 Horner/移位单元**（如 16b/32b/64b 分档），而非强迫所有推理都背负 `Q58` 13 阶多项式开销。

---

## 2. 论文精读二：`2606.17781` — MIVE: A Minimalist Integer Vector Engine for Softmax, LayerNorm and RMSNorm Acceleration (Jun 2026)

- **作者/机构/出处**：Kosmas Alexandridis, Giorgos Dimitrakopoulos (Democritus University of Thrace, Greece)，arXiv:2606.17781v1 (16 Jun 2026)，4 页（全文已读 p.1–4）。

### (1) 核心问题与适用前提
- **核心问题**：现有 LLM 硬件加速器通常为 `LayerNorm`、`RMSNorm` 和 `Softmax` 分别例化独立专用硬件块，导致硅片面积浪费和利用率低下（p.1）。MIVE 旨在用单一极简可编程整数向量引擎复用同一条数据通路执行全部三种归一化算子。
- **适用前提**：面向 INT8 量化 LLM（配合 SmoothQuant [15]），输入输出固定为 **INT8**；允许采用离线拟合的**分段线性（PWL）近似**（参考 Dong et al. DAC 2024 [11] 的遗传算法量化感知近似）；硬件向量长度固定 $L=8$，按长度 $L$ 的子向量分块迭代处理长度 $N$ 的向量。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无任何定理或误差上界证明，纯工程化算法分解。
- **在线迭代统计更新（§II-B, p.2）**：
  - **Softmax 块校正（Eq. 5 & Alg. 2 SMC）**：$\mathrm{Sum}_i = \mathrm{Sum}_{i-1}\cdot e^{\max_{i-1}-\max_i} + \sum_j e^{x_{ij}-\max_i}$，其中 $e^x$ 由 PWL $a_k x + b_k$ 近似，末端 $1/S$ 由 PWL $a''_k S + b''_k$ 近似。
  - **LayerNorm 并行方差更新（Eq. 6–7 & Alg. 1 LNC，引自 Pébay 2008 [10]）**：
    $$\mathrm{Sum}_i = \mathrm{Sum}_{i-1} + \sum_j (x_{ij}-\mu_{x_i})^2 + \frac{i-1}{i}L\cdot \Delta\mu^2, \qquad \mu_i = \mu_{x_i} + \frac{i-1}{i}\Delta\mu$$
    其中 $\frac{i-1}{i}$ 用 PWL $a'''_k \cdot i + b'''_k$ 近似，$1/\sqrt{S}$ 用 PWL $a'_k S + b'_k$ 近似。（**精读勘误发现**：Alg. 1 第 6–9 行伪代码存在明显笔误——第 6 行算了 `Mold <- Mold^2`，第 8 行却写成 `Mold <- Snew * L` 直接覆写掉了 `Mold^2`，漏乘了 $\Delta\mu^2$！）
  - **RMSNorm（Fig. 1 中栏, p.2）**：逐块累加 $x^2$，末端做 PWL $1/\sqrt{S}$ 与乘 $N^{-1}$。
- **统一原语分解（§II-C, p.2–3）**：将三种算子全部映射为两大硬件原语——元素级 `muladd`（支持加/减/平方/乘加/PWL 仿射）与向量归约树 `vecsum`（支持求和、均值、及利用减法符号位做两两取最大值）。

### (3) 数值格式、编码、尺度与比特开销
- **I/O 格式**：输入与输出均为 **INT8**；中间值存放在“足够宽的整数/定点格式以防溢出”，但全文**未公开**内部累加器精确位宽、PWL 分段数量与 ROM 容量。
- **系数开销**：每个向量 `muladd` 通道内置本地 ROM 存 $e^x$ 的 PWL 系数；独立标量 `muladd` 内置本地 ROM 存 $e^x$、$1/\Sigma$、$1/\sqrt{\Sigma}$、$(i-1)/i$ 的 PWL 系数，并配 4 个标量寄存器 `M_old, M_new, S_old, S_new`（p.3）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：需离线拟合 4 类函数的整数 PWL 系数并烧录至 ROM。
- **在线复杂度（Fig. 1, p.2）**：虽然采用了子向量流式迭代以避免整行同时进 ALU，但 **LayerNorm、RMSNorm、Softmax 全部仍需对本地缓冲做两遍扫描**（Pass 1 读 `X_i`、推回缓冲 `push X`、更新全局 `M_old/S_old`；Pass 2 再次 `pop X_i` 执行归一化，且 Softmax 在 Pass 2 中还要**重算一遍 PWL $e^X$**！），并非融合单遍在线注意力。

### (5) 硬件/内核/系统实现
- **RTL 与物理版图实现（§IV-A, Fig. 2–3, p.3）**：使用 SystemVerilog 编写 RTL，采用 **Cadence 数字实现全流程**在 **28nm 标准单元工艺**下完成物理综合与版图（布局图见 Fig. 3），目标主频 **2 GHz**，并行度 $L=8$，功耗基于 `lm-evaluation-harness` 真实负载激励评估。
- **实测物理 ASIC 指标（Table I, p.4）**：
  - 面积：**`4,811 µm²`**（`0.004811 mm²`）；功耗：**`9.50 mW`**；名义吞吐（按 $L \times f$ 计）：**`16 GOPS`**。
  - 面积效率：**`332.6 GOPS/mm²`**（超 SOLE [8] `2.1×`、超 Kim et al. [14] `4.1×`、超 Softme^x [4] `3.4×`、超 Shao et al. [9] `12.3×`；低于仅支持 Softmax 的 Spagnolo et al. [13] `695.4 GOPS/mm²`）。
  - 能效：**`1.7 GOPS/mW`**（超 SOLE `2.8×`、超 Shao `3.4×`；低于 Spagnolo `10.4`）。
  - **Table I 中唯一同时支持 LayerNorm + RMSNorm + Softmax 的单引擎设计**。

### (6) 实验规模、模型、基准与精确量化结果
- **LLM 端到端精度（Table II, p.4，SmoothQuant INT8 + MIVE [表内写作 INT8+VNU]）**：
  - `OPT-30B`（Softmax + LayerNorm）在 LAMBADA 上：FP16 `81%` vs INT8+MIVE `80%`（`-1.0 pp`）。
  - `Llama2-7B`（Softmax + RMSNorm）在 WikiText 上：FP16 PPL `5.8` vs INT8+MIVE `6.0`（`+0.2 PPL`）。

### (7) 已知局限与盲区
1. **精度评测极其薄弱**：仅给出 2 个保留到个位/小数点后 1 位的粗颗粒数字（`81→80%`、`5.8→6.0`），无 MMLU/GSM8K/长上下文评测，无逐算子误差/KL 测量，也未剥离 SmoothQuant 线性层量化误差与 MIVE PWL 误差。
2. **吞吐口径过于乐观**：Table I 的 `16 GOPS` 仅按峰值 $L \times f = 8 \times 2\text{ GHz}$ 计算，完全忽略了两遍扫描缓冲开销、每块标量 LNC/SMC 校正周期（LNC 有 10 步串行标量指令！）以及 Softmax Pass 2 重算 $e^x$ 的有效吞吐折损。
3. **关键硬件微架构参数缺失**：未披露 PWL 段数、中间定点位宽、ROM 面积占比与实际有效周期数（cycles/token）。
4. **算子覆盖不全**：不支持 `SiLU / GELU / RoPE`，且 Softmax 仍为两遍缓冲、未与 `PV` 矩阵乘融合为单遍在线注意力。

### (8) 与我方方案（5.2 / 5.3）的硬核逐维对照
- **对方领先/碾压我方之处**：① **真实 28nm 物理版图级 ASIC 综合数据**（`4,811 µm²`、`9.50 mW`、`2 GHz`），以极简可编程 `muladd + vecsum` 架构高度复用硅片面积；我方 `rtl_ucmc_npu` 虽有 ASAP7 7nm 综合，但主打的是去 Softmax/RMSNorm 的 UCMC 核，**`triton_pure_int.py` 的 `Q26/Q52/Q58` 非线性与 `e8m0_online_attention_int64` 均尚无对应 Verilog RTL 综合面积/功耗数据**！
- **本质重叠**：均属于纯整数非线性硬件/算子路线，且均利用子向量分块在线更新最大值与归约统计量。
- **我方真实窄增量**：① **精度维度数量级碾压**：MIVE 是 INT8 粗粒度 PWL（导致 Llama2-7B PPL +0.2、OPT-30B 掉 1 pp），我方 5.2 零 PWL/零 ROM 查表、精度击穿 FP32/FP64；② **单遍移位在线 Softmax（5.3）**：MIVE 的 Softmax 仍需两遍读写缓冲区并用 PWL 乘以 $e^{\max_{i-1}-\max_i}$，我方 5.3 以单遍 `E8M0` 纯右移直接融合 `PV` 累加，零缓冲重读、零重算 $e^x$；③ 算子覆盖更完整（含 `SiLU / GELU / RoPE / ln`）。

### (9) 判定修正与方向 A 启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 判定影响**：**5.2 维持 `P`**，但需明确 MIVE 是 **INT8 低精度 PWL 硬件面积复用**路线，与我方 5.2 的“高阶定点精度击穿 FP64”处于完全相反的 Pareto 端点，两者并非精度替代关系。
- **对方向 A 启示（高价值可执行建议）**：MIVE 的 `muladd + vecsum` 极简统一微架构思想**非常值得吸收到我方下一代原生整数芯片（Direction A）中**！我方现有的 `Q26/Q52` 多项式 Horner 迭代、Newton `isqrt`、以及单遍 `E8M0` 移位 Softmax 同样完全由 `muladd + shift + max/sum tree` 构成；若在 7nm/28nm RTL 中把 MIVE 的可编程向量引擎升级为“支持可变位宽 `int16/int32/int64` + 纯移位 `E8M0` 块合并 + 覆盖 `SiLU/GELU/RMSNorm/LayerNorm/Online-Softmax`”的统一整数向量核，就能正面压制 MIVE 与 SOLE。

---

## 3. 论文精读三：`2511.21513` — IntAttention: A Fully Integer Attention Pipeline for Efficient Edge Inference (MLSys 2026)

- **作者/机构/出处**：Wanli Zhong, Haibo Feng, Zirui Zhou, Hanyang Peng, Shiqi Yu (南方科技大学 & 鹏城实验室)，MLSys 2026 (arXiv:2511.21513v2, 29 May 2026)，14 页（全文已读 p.1–14）。

### (1) 核心问题与适用前提
- **核心问题**：在通用边缘 CPU（ARMv8）上把 `QK^T` 与 `PV` 量化到 INT8 后，中间的 `反量化(INT32→FP32) → FP32 Softmax → 重量化(FP32→INT8)` 绕路暴涨为总注意力延迟的 **`57.5%–65.2%`**（Fig. 2, p.3），严重抵消整数 GEMM 收益。论文提出 **IntAttention**（核心为 **IndexSoftmax**），实现无需训练、即插即用的端到端整数注意力管线。
- **适用前提**：① 动态 per-tensor 对称 INT8 量化 `Q, K, V`（$s_X = \max(|X|)/127$，Eq. 2–3 p.2；§3.3 给出 per-channel/block 扩展形式 Eq. 16–18，但主实验仅用 per-tensor）；② 面向中短上下文与小模型边缘推理（语言模型仅测 `1B–1.7B`）；③ 离线固定两个超参 $(b, c) = (5, 6.6)$；④ **物化完整 $L \times L$ 注意力矩阵**（非 FlashAttention 在线分块）。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化定理或误差界推导，依靠经验热力图扫参确定超参平台（Fig. 9, p.9）。
- **核心公式链（§3.1–3.2, Eq. 7–15, p.5–6）**：
  1. 整数点积与尺度：$\hat{A} = \hat{Q}\hat{K}^\top \in \mathbb{Z}^{L\times L}$，$\alpha = \frac{s_Q s_K}{\sqrt{d}}$（Eq. 4）。
  2. 非负最大距离与稀疏感知整数截断：
     $$\hat{\Delta} = \mathrm{rowMax}(\hat{A}) - \hat{A} \ge 0 \quad (\text{Eq. 7}), \qquad c_{\mathrm{int}} = \mathrm{round}\!\left(\frac{c\sqrt{d}}{s_Q s_K}\right) \quad (\text{Eq. 8}), \qquad \hat{\Delta}' = \min(\hat{\Delta}, c_{\mathrm{int}}) \quad (\text{Eq. 9})$$
  3. 32 项预计算 UINT8 查找表（$b=5$，共 32 字节，Eq. 10 & 13）：
     $$\mathrm{LUT}[i] = \begin{cases}\exp\!\left(-\frac{c\cdot i}{2^b-1}\right), & 0 \le i < 2^b - 1 \\ 0, & i = 2^b - 1\end{cases}, \qquad \widehat{\mathrm{LUT}} = \mathrm{round}(255 \times \mathrm{LUT})$$
  4. 线性索引映射与查表：$\mathrm{idx} = \mathrm{round}\!\left(\frac{\hat{\Delta}'(2^b-1)}{c_{\mathrm{int}}}\right)$（Eq. 11），$\hat{E} = \widehat{\mathrm{LUT}}[\mathrm{idx}]$（Eq. 14）。
  5. 无符号 UINT8 整数归一化：$\hat{P} = \mathrm{round}\!\left(\frac{255\cdot \hat{E}}{\mathrm{rowSum}(\hat{E})}\right) \in [0, 255]^{L\times L}$（Eq. 15），直接送入整数 $\hat{O} = \hat{P}\hat{V}$。

### (3) 数值格式、编码、尺度与比特开销
- `Q, K, V` 为对称 `INT8`（`[-127, 127]`），`A_hat` 为 `INT32`，LUT 为 **32 字节 `UINT8`**（在同等 32B 内存预算下，分辨率是 EXAQ INT3 FP32 LUT 的 `4×`，Fig. 5 p.6），行和累加器为 `INT32`，概率矩阵 $\hat{P}$ 采用 **无符号 `UINT8`（`[0, 255]`）** 而非有符号 `INT8`（Table 9, p.11：相对 FP16，UINT8 的 CosSim `0.999081`、相对 L1 `0.0410`、RMSE `0.00124`，全面优于有符号 INT8 的 `0.996612 / 0.0774 / 0.00239`）。
- **需诚实指出的浮点边界**：如图 3（p.4）所示，外围量化尺度 $s_Q, s_K, s_V$、$c_{\mathrm{int}}$ 计算以及最终输出缩放 $s_V/255$ 仍保留标量浮点运算，并非全网络 0 浮点。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：真正 **training-free / zero-calibration**（固定 32B 查表，$b=5, c=6.6$）。
- **在线复杂度**：$O(L^2)$ 算力与 **$O(L^2)$ 内存物化**（传统多遍 Softmax：先扫整行 `rowMax`，再截断+除 $c_{\mathrm{int}}$ 算索引+查表+扫整行 `rowSum`，最后逐元素乘 255 除 `rowSum`），**不具备 FlashAttention 单遍在线分块特性**。

### (5) 硬件/内核/系统实现
- **实现栈**：基于 **Arm Compute Library (ACL) v52.4.0** 编写 ARMv8 NEON / DotProd / I8MM 内核并开源（`github.com/WanliZhong/IntAttention`）。
- **真机实测吞吐/延迟/能耗（8 线程，$d_{\mathrm{head}}=128$，$L \in \{1\text{K}..16\text{K}\}$）**：
  - **Rockchip RK3588S2**（Table 8 p.11, Fig. 6 p.7）：1K 延迟 `2.95 ms`（FP16 `10.96 ms`，**`3.72×`**；Quant-Only `5.96 ms`，`2.02×`）；16K 延迟 `794.36 ms`（FP16 `1677.49 ms`，**`2.11×`**；Quant-Only `1279.94 ms`，`1.61×`）；吞吐 `171–190 GFLOP/s`（vs FP16 `49–82`）。能耗降至 FP16 的 **`39.18%`**（省电 **`61%`**，比 Quant-Only 的 `62.35%` 低 `37%`，Fig. 8 p.7）。
  - **Apple M2**（Table 8 p.11, Fig. 7 p.7）：1K 延迟 `0.87 ms`（FP16 `2.08 ms`，`2.39×`）；16K 延迟 `142.50 ms`（FP16 `398.39 ms`，**`2.80×`**；Quant-Only `341.70 ms`，`2.40×`）；吞吐 `618–964 GFLOP/s`（vs FP16 `260–342`）。
  - Softmax 阶段耗时占比从 `57.5%–65.2%` 骤降至 **`14.1%–21.8%`**（Fig. 2, p.3）。

### (6) 实验规模、模型、基准与精确量化结果
- **标准语言基准（Table 1, p.8，7 项任务）**：
  - `Llama-3.2-1B`：FP16 WikiText `12.663` / 6 项均分 `59.76%` vs IntAttention `13.070` / `59.92%`（Quant-Only `13.701` / `59.56%`）。
  - `OPT-1.3B`：FP16 `16.413` / `54.00%` vs IntAttention `16.802` / `54.00%`。
  - **`Qwen3-1.7B`**：FP16 `23.013` / `59.49%` vs **IntAttention `27.751` / `55.02%`（暴跌 `-4.47 pp`）**（注：Table 5 单独测 IndexSoftmax 在 Qwen3-1.7B 上得 `22.356 / 59.45%`，证实掉点主因是 per-tensor INT8 `Q/K/V` 量化，而非 IndexSoftmax 本身）。
- **鲁棒性与长上下文（Table 3 & 7, p.8, 11，`Llama-3.2-1B / Instruct`）**：C4 `29.935 → 31.190`、OWT-10k `11.502 → 12.318`、RedPajama `26.756 → 28.496`；4 项推理均分 `35.80 → 35.02`（其中 **IFEval `43.44 → 39.74`（`-3.70 pp`）**、HumanEval `32.93 → 31.10`（`-1.83 pp`），即便单独换 IndexSoftmax 也是 `39.74` / `31.10`！），显著优于 EXAQ INT3（`29.67`）和 INT2（`17.47`）。
- **视觉 ImageNet-1K（Table 2 & 4, p.8, 10）**：DeiT-B / ViT-L / CaiT-L 均分 FP16 `84.507%` vs IntAttention `84.383%`（`-0.124%`），单独 IndexSoftmax `84.511%`。
- **8K 稳定性压测（Table 10, p.11，OpenWebText）**：最大 token loss `26.50` vs FP16 `26.61`，`0` NaN/Inf。

### (7) 已知局限与盲区
1. **非在线分块（非 FlashAttention）**：完整物化 $O(L^2)$ 矩阵，长上下文（32K–128K）显存/内存带宽会爆炸。
2. **仅替代 Attention，未闭环全模型**：FFN、`RMSNorm / LayerNorm`、`SiLU / GELU`、`RoPE` 仍为浮点；且 Attention 边界的 $s_Q, s_K, s_V, c_{\mathrm{int}}$ 仍用标量浮点。
3. **精度上限受限于 32 项 UINT8 LUT**：`P` 矩阵相对 L1 误差高达 **`4.10%`**（Table 9），在指令遵循（IFEval `-3.70 pp`）和代码（HumanEval `-1.83 pp`）上即使仅替换 Softmax 也有明显掉点；模型规模仅测到 `1.7B`，在 `Qwen3-1.7B` 上全管线暴跌 `-4.47 pp`。
4. **未处理硬件/批确定性**：没有跨设备/跨 batch `0 ULP` 保证。

### (8) 与我方方案（5.2 / 5.3）的硬核逐维对照
- **对方领先/碾压我方之处**：① **真实商用边缘 CPU（RK3588S2 / Apple M2）实测大提速与省电**：`2.1×–3.7×` 超 FP16、`-61%` 能耗，工程落地完成度极高；② 真正 **training-free** 且覆盖语言（含长上下文与代码/推理）+ 视觉多模态评测；③ 32 字节 UINT8 LUT + 无符号 UINT8 概率编码在边缘 SIMD 上极度轻量。
- **本质重叠**：均聚焦于**免训练、纯整数域 Softmax 消除反量化-重量化绕路**。
- **我方真实窄增量**：① **非物化单遍在线分块（5.3）**：IntAttention 是两遍物化 $O(L^2)$ 查表，我方 `e8m0_online_attention_int64` 是真正的单遍流式分块（无 $L\times L$ 物化、无全局 $s_{\max}$ 预扫），纯右移合并；② **精度量级本质不同**：IntAttention 相对 L1 误差 `4.10%` 且在 IFEval 掉 `3.7 pp`，我方 5.2/5.3 零 LUT、精度击穿 FP32/FP64 并在 7B 模型上达成 `100.00%` FP16 逐比特一致（`KL = 0.0`）；③ 我方覆盖全 Transformer（`RMSNorm/LayerNorm/SiLU/GELU/RoPE/线性层/采样`）而非仅 Attention。

### (9) 判定修正与方向 A 启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 判定影响**：**5.2 与 5.3 均维持 `P`**，但**必须修正 5.3 对照表中的技术定位误差**：`IntAttention` 并非在线/单遍 Softmax（它是两遍物化 LUT Softmax），将其列为 5.3 的核心先驱容易误导读者以为在线移位合并已被它覆盖。
- **对方向 A 启示**：IntAttention 在边缘 CPU 上证实“当 GEMM 降到 INT8 后，Softmax 绕路吞噬 65% 延迟”——这对方向 A 芯片论证极具引用价值；同时其 **UINT8 无符号概率表示**（相比有符号 INT8 将概率 RMSE 砍半）可在我方低比特快速档（`T1/Q8` 模式）直接借鉴。

---

## 4. 论文精读四：`2604.02292` — Taming the Exponential: A Fast Softmax Surrogate for Integer-Native Edge Inference (Apr 2026)

- **作者/机构/出处**：Dimitrios Danopoulos, Enrico Lupi, Michael Kagan, Maurizio Pierini (CERN & SLAC National Accelerator Laboratory)，arXiv:2604.02292v1 (2 Apr 2026)，9 页（全文已读 p.1–9）。

### (1) 核心问题与适用前提
- **核心问题**：在 AMD Versal AI Engine（AIE-ML / AIE-MLv2）边缘加速器上，参考 BF16 Softmax 依赖高成本指数运算或受限吞吐的 16-bit LUT 查表（AIE-ML 每周期最多 4 路并行 LUT 访问），且 `int8 ↔ BF16` 转换开销大，无法利用 AIE 极高速的原生 `int8` 向量 MAC 阵列（p.1）。提出 **HCCS（Head-Calibrated Clipped-Linear Softmax）**，彻底抛弃指数函数与 LUT，用每头校准的截断线性函数映射至原生 `int8` MAC。
- **适用前提**：① 极小编码器 Transformer（边缘/高能物理触发场景，仅测 `BERT-tiny`/`BERT-small`）；② **极短序列长度 $n \le 128$**（受限于硬溢出不等式 $n \cdot B_h \le 32767$）；③ **必须先做离线逐头 KL 网格校准，再做 QAT 重训练**（不重训精度雪崩 `-12.7 ~ -20.6 pp`）。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无理论收敛/误差定理，但给出完整的**整数定点防溢出充要约束带推导**（§IV-A & §IV-C, Eq. 1–11, p.3–6）：
  1. 无符号最大距离与截断：$\delta_i = \min(\max_j x_j - x_i, D_{\max,h}) \in [0, D_{\max,h}]$（Eq. 2），避免有符号负数。
  2. 单次 `int8` MAC 线性代理：$s_i = B_h - S_h \delta_i$（Eq. 3），施加约束 $B_h - S_h D_{\max,h} \ge 0$（Eq. 4）以**在构造上消除显式 `max(0, ·)` 指令**。
  3. 定点归一化：$Z = \sum_i s_i$（32-bit 累加）；`int16` 路径用 Q0 倒数 $\rho = \lfloor 32767 / Z\rfloor$、$\hat{p}_i = s_i \cdot \rho$（Eq. 6–7）；`uint8` 路径用移位倒数 $\rho_{u8} = \lfloor 255 \cdot 2^{15}/Z\rfloor$（Eq. 8）；可选免除法 **CLB（前导位检测）移位倒数** $\rho \approx T / 2^{\lfloor\log_2 Z\rfloor}$（Eq. 9，至多高估 $2\times$）。
  4. 离线逐头网格搜索校准（Eq. 10, p.4）：在 64 批样本的 `int16` 概率空间最小化平均 $\mathrm{KL}(\mathrm{softmax}(x)\|\hat{p}_{\mathrm{HCCS}})$，搜得固定整数三元组 $(B_h, S_h, D_{\max,h})$。
  5. **合法整数参数带（Eq. 11, p.5）**：
     $$D_{\max,h} \le 127, \qquad S_h D_{\max,h} + \left\lceil\frac{256}{n}\right\rceil \le B_h \le \left\lfloor\frac{32767}{n}\right\rfloor$$
     （注：该不等式直接暴露了硬性长度天花板——当 $n \ge 1024$ 时 $\lfloor 32767/n\rfloor \le 31$，动态范围几乎坍塌！）

### (3) 数值格式、编码、尺度与比特开销
- 输入 logits：`int8`；距离 $\delta_i$：`uint8` 位重解释为 `int8`（$\le 127$）；MAC 累加器：32-bit；得分缓冲 $s_i$：`int16`；行和 $Z$：`int32`；倒数 $\rho$：`int16` 广播；输出概率：`uint16/int16`（`i16+div`）或 `uint8`（`i8+CLB`）。每头仅存 3 个离线整数标量 $(B_h, S_h, D_{\max,h})$，零 LUT。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：64 批样本逐头三维网格搜索 + **全模型 QAT 重训练**。
- **在线复杂度（Alg. 1 p.4, Fig. 1 p.5）**：5 阶段向量管线（`VecMax → VecSub+Clamp → VecMAC → ReduceSum → Reciprocal+VecMul`），仅含 1 次每行标量除法（CLB 模式下退化为 1 条前导位检测+移位指令）。但仍为**传统两遍物化行归约**（需先完整扫行求 `m`，中间把 $s_i$ 写入 `int16` Score Buffer，再扫行求 `Z` 并归一化），非单遍在线分块。

### (5) 硬件/内核/系统实现
- **平台与评测工具**：编写 AMD AIE 向量内核（向量宽度 $V=32$），在 **AMD Vitis 2025.2 周期精确 AIE 仿真器**上评估 **VEK280 (AIE-ML)** 与 **VEK385 (AIE-MLv2)**（PLIO 直接流式喂数，**不含 DDR/PS 搬运开销**，§V-A p.6）。
- **单 Tile 吞吐实测（Table III, p.8，相对 AMD IRON BF16 参考内核）**：
  - **VEK280 (AIE-ML)**：`n=32` 时 BF16 `0.09 G/s` vs `i16+div` `0.41 G/s`（`4.6×`）vs `i8+CLB` `1.36 G/s`（**`15.1×`**）；`n=64` 时 `0.16` vs `0.78`（`4.9×`）vs `2.19`（`13.7×`）；`n=128` 时 `0.25` vs `1.37`（`5.5×`）vs `2.18 G/s`（`8.72×`）。稳态延迟：`i8+CLB` 在 `n=32` 仅 `29 cycles/row`，`n=128` 仅 `69 cycles/row`。
  - **VEK385 (AIE-MLv2，含原生 BF16 指数指令)**：`n=32` 时 `0.24` vs `0.41`（`1.7×`）vs `1.46`（**`6.1×`**）；`n=64` 时 `0.46` vs `0.78`（`1.7×`）vs `2.46`（`5.4×`）；`n=128` 时 `0.77` vs `1.41`（`1.8×`）vs `2.21 G/s`（`2.9×`）。
  - 多 Tile 理论线性外推（VEK385 184 tiles，Fig. 3 p.8）：`i16+div` 达 `259 G elems/s`，`i8+CLB` 达 `407 G elems/s`。

### (6) 实验规模、模型、基准与精确量化结果
- 仅测 2 个极小编码器模型（`BERT-tiny` 2L/2H/128、`BERT-small` 4L/8H/512）× 2 个短文本分类集（`SST-2` $n=64$、`MNLI` $n=128$）（Table I–II, p.6）：
  - `SST-2 / BERT-tiny`：FP32 `0.825` → **无重训 `0.619`（`-20.6 pp`）** → QAT 重训 `0.822`（`-0.3 pp`）。
  - `SST-2 / BERT-small`：FP32 `0.893` → **无重训 `0.766`（`-12.7 pp`）** → QAT 重训 `0.878`（`-1.5 pp`）。
  - `MNLI / BERT-tiny`：FP32 `0.653` → 无重训 `0.480` → QAT 重训 `0.639`（表印 `-0.013`，实为 `-1.4 pp`）。
  - `MNLI / BERT-small`：FP32 `0.742` → 无重训 `0.602` → QAT 重训 `0.723`（`-1.9 pp`）。
  - 校准粒度消融（Table II）：MNLI BERT-small 全局共享参数掉至 `0.545`，逐层 `0.602`，逐头 `0.723`。未重训前对 FP32 Softmax 的 KL 散度高达 `0.1–0.3`（§V-C p.7）。

### (7) 已知局限与盲区
1. **离开 QAT 重训完全不可用**（直接替换暴跌 12.7–20.6 pp），无法用于大语言模型免训练部署。
2. **序列长度硬死限**：Eq. (11) 的 $n\cdot B_h \le 32767$ 使其根本无法扩展到现代 LLM 的 2K–128K 上下文。
3. **验证规模极小**：仅 2–4 层小 BERT（短于 128 tokens），无自回归 LLM、无生成任务、无其他非线性算子；且 CLB 近似以至多 $2\times$ 破坏概率单纯形单位和约束。
4. **仿真器口径**：硬件数据来自 Vitis 仿真器且排除 DDR/PS 内存搬运，非真实整网硅片端到端测速。

### (8) 与我方方案（5.2 / 5.3）的硬核逐维对照
- **对方领先/碾压我方之处**：在特定专用 NPU（AMD Versal AIE）上把 Softmax 彻底化简为单条 `int8` MAC 向量指令 + 1 条 CLB 移位，吞吐高达 `2.18–2.46 G elems/s/tile`（`29–69 cycles/row`），实现真正的 `int8` MAC 管线零断流。
- **本质重叠**：与我方 **5.2/5.3** 几乎**没有数学机制重叠**（HCCS 是线性截断代理+QAT；我方 5.2/5.3 是精确 `exp` 缩域泰勒+单遍移位在线 Softmax）；唯一有交集的是我方 `zero_exp_attention.py` 中的 `Quad-Inner`（主张 **5.4**，但 `Quad-Inner` 保持二阶精确且零 QAT/零校准即可在 Qwen2.5-7B 上达 KL `0.00445`，远强于 HCCS 未重训的 KL `0.1–0.3`！）。
- **我方真实窄增量**：① 零 QAT、零校准，支持 7B/8B 自回归 LLM 与 4K+ 长上下文（无 $n\cdot B_h \le 32767$ 长度天花板）；② 真正单遍在线移位分块（5.3）与 FP16 逐比特一致（`KL=0.0` vs HCCS `0.1–0.3`）。

### (9) 判定修正与方向 A 启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 判定影响**：`2604.02292 (HCCS)` **误放到了 5.3 的先驱列**——它既非单遍在线 Softmax，也非精确 `exp` 移位，本质上是 **5.4（非 `exp` 有限支集/线性代理核）**的弱先驱（需 QAT、限短序列）。建议在总表中将其从 5.3 移至 **5.4** 关联对照。
- **对方向 A 启示**：HCCS 的构造性无溢出不等式（Eq. 11）与“用单条约束消除每通道 `max(0,·)` 指令”是极佳的硬件微架构技巧；对我方 5.4（`Quad-Inner`）而言，若面向超低延迟边缘 NPU，也可将 `Quad-Inner` 直接映射到原生 `INT4/INT8` MAC 阵列以冲击与 HCCS 同级的单 tile 吞吐，同时保持零 QAT 优势。

---

## 5. 论文精读五：`2609.09721` — EFQ-Softmax: Exp-Free Quantization for Softmax (Sep 2026)

- **作者/机构/出处**：Haohui Han, Yuming Wan, Hongni Wang, Pengcheng Xie, Xiaodong Yan, Runqi You, Wencong Zhang (西安交通大学、华为技术有限公司、山东财经大学)，arXiv:2609.09721v2 (18 Sep 2026)，12 页（全文已读 p.1–12）。

### (1) 核心问题与适用前提
- **核心问题**：在 FP4（MXFP4）低比特 FlashAttention（如 SageAttention3）中，`QK^T` 与 `PV` 已进入 FP4 矩阵引擎，但概率路径仍停留在三步 `exp-then-quantize`（高精度 FP16/FP32 算 $\exp(x)$ → 物化临时高精概率块 → 量化为 `E2M1 + E8M0`），形成“高精度生产者 vs 低比特消费者”失配（p.1–2）。EFQ-Softmax 将当前块的元素级 `exp` 与 MXFP4 量化融合为单步对数残差仿射编码。
- **适用前提**：① 下游 `PV` 矩阵引擎原生消费 **MXFP4（非负 `E2M1` + `E8M0` 块尺度）**；② **仅消除当前块的元素级 `exp(x)`**，**显式保留浮点行级历史重缩放 $\alpha_i^j = \exp(m_i^{j-1}-m_i^j)$、FP16/FP32 在线累加器 $(\tilde{A}, \tilde{l})$ 及最终浮点除法**（p.2, p.6 §III-A(c), Alg. 2 line 11）；③ 需针对不同模型/任务离线校准全局阈值参数 $(\tau, h)$（Alg. 3 p.7, §IV-A(d) p.8）。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化误差上界定理，主打精确的对数残差域分解与融合编码设计（§II-B–D, Eq. 8–14, p.4–6）：
  1. 非负 `E2M1` 码字集：$C_8 = \{0, \tfrac{1}{2}, 1, \tfrac{3}{2}, 2, 3, 4, 6\}$（索引 `0..7`）。
  2. 微缩放块 $b$ 的纯指数 `E8M0` 尺度选择（令 $M_b = \max_{t\in b} x_t$，Eq. 8–9）：
     $$k_b = \left\lfloor\frac{M_b + \log(2/9)}{\log 2}\right\rfloor, \qquad s_b = 2^{k_b} \iff 2^{k_b} \le \frac{2e^{M_b}}{9} < 2^{k_b+1}$$
     使最大码字 $6s_b$ 落在 $e^{M_b}$ 附近。
  3. 对数残差归一化（Eq. 10）：$z_t = x_t - \log(6s_b) = x_t - k_b\log 2 - \log 6$，满足 $e^{x_t} = s_b \cdot 6 e^{z_t}$，将动态范围从全局剥离到局部有界区间。
  4. 单步仿射编码直接生成 4-bit `E2M1`（Eq. 11）：
     $$c_t = \mathrm{clip}_{[0,7]}\big(\lfloor(z_t - \tau)h\rfloor + 1\big), \qquad Q_{P,t}^{E2M1} \leftarrow \mathrm{reinterpret}_{E2M1}(c_t)$$
     放弃标量最近舍入的非均匀对数边界，换取无 `exp`、无 LUT 的单步仿射编码；并保证分子 $\Delta A_i^j = \tilde{P}_i^j V_j$ 与分母 $\Delta l_i^j = \tilde{P}_i^j \mathbf{1}$ 共享同一低比特操作数 $\tilde{P}_i^j = s_{P,i}^j Q_{P,i}^{j,E2M1}$（Eq. 12–14）。
  5. 消融变体 `EFQ-Softmax-LUT`（§II-D, p.5）：先映射到 16 级均匀索引 $j_{16}(z_t)$（$\tau_{16}=\log(1/24), h_{16}=14/\log 24$），再经单调折叠表 $C_{16}=[0,1,1,1,1,1,2,2,3,3,4,5,5,6,7,7]$ 映至 8 码字。

### (3) 数值格式、编码、尺度与比特开销
- 概率块为 **MXFP4**：每元素 4-bit 非负 `E2M1` + 每微缩放块 1 个 `E8M0` 指数 $k_b$（注：全文未明示实验所用的具体块大小 $B$）。
- **核心区分**：注意力分数 $S_i^j, x_i^j$、残差 $z_t$、行级重缩放 $\alpha_i^j = \exp(m^{j-1}-m^j)$、在线累加器 $\tilde{A}_i^j, \tilde{l}_i^j$ 及最终归一化 $\tilde{O}_i = \tilde{A}_i/\tilde{l}_i$ **全部运行在 FP16/FP32 浮点域**，**不是纯整数方案**！

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：需在代表性注意力激活块上网格搜索 $(\tau, h)$ 最小化输出相对 Frobenius 误差 $\|\tilde{O}(\tau,h)-O_{\mathrm{ref}}\|_F/\|O_{\mathrm{ref}}\|_F$（Alg. 3, p.7）。实操中作者对不同模型/目标选择了**不同的校准点**：Qwen3-8B 用 `(-2.90, 2.00)`（MMLU）和 `(-3.06, 2.30)`（Mean），Qwen3-VL 用 `(-2.10, 2.70)`（§IV-A(d), p.8）。
- **在线复杂度**：完整继承 FlashAttention-2 分块在线框架（$O(N)$ 显存，无 $O(L^2)$ 物化），将密集 $O(L^2)$ 元素级 `exp + quant` 压为“减法+乘 $h$+取整+截断+打包”，仅留 $O(L \cdot \#\text{tiles})$ 次行级浮点 `exp`。

### (5) 硬件/内核/系统实现
- **平台**：在 **Ascend 950PR 向量单元（vector unit）**上实测融合 P-quant 内核（`16K–128K` 序列长度，Table VIII p.11, Fig. 2 p.3）：
  - `mmad` 矩阵阶段与 MXFP4 相同（未计入 Table VIII）。
  - `fixpipe` 阶段：均值 `1741.9 → 1725.0 µs`（降 `0.77%`，区间 `0.32%–1.03%`）。
  - **`vector` 阶段**：均值 `1768.1 → 1052.8 µs`（**平均降延迟 `40.33%`**，从 `16K` 的 `112.6 → 67.4 µs` [`40.10%`] 极稳保持至 `128K` 的 `7043.8 → 4192.3 µs` [`40.48%`]）。

### (6) 实验规模、模型、基准与精确量化结果
- **大语言模型 `Qwen3-8B`（7 项零样本任务，Tables I–III, p.8–9）**：
  - `BS=8` 7 任务均分：FP16 `0.6803`，MXFP4 `0.6749`，`EFQ-MMLU` `0.6754`（`+0.0005`），`EFQ-Mean` `0.6773`（`+0.0024`），`EFQ-LUT` `0.6784`（`+0.0036`）。但看单项 MMLU：FP16 `.7300`、MXFP4 `.7264`、`EFQ-MMLU` `.7223`、**`EFQ-Mean` `.7119`（比 FP16 掉 `-1.81 pp`）**。`BS=16/24` 趋势稳定（Table III）。
- **多模态 `Qwen3-VL-8B-Instruct`（3 项 VQA + 6 项 RefCOCO/RefCOCO+ grounding，Tables IV–VI, p.9）**：
  - 9 任务均分：MXFP4 `0.78260` vs `EFQ-Softmax-Balance` `0.80000`（**`+0.01740`**；6 个 grounding split 全胜，RefCOCO testA 最高 `+0.04304`；3 个 VQA 最差仅 `-0.00324`）。（注：Tables IV–V **未报告 FP16 基线**！）
- **文生视频 `WAN2.2-TI2V-5B`（14 条 1280×704 121 帧视频，VBench 10 维度，Table VII p.10）**：主体一致性 `0.9493`（FP16 `0.9509`）、背景 `0.9564`（`0.9559`）、画质 `0.7178`（超 FP16 `0.7098` 与 MXFP4 `0.7004`）、美学 `0.6355`（FP16 `0.6488`）、动态度 `0.5000`（FP16 `0.5714`）。

### (7) 已知局限与盲区
1. **不是纯整数方案**：保留浮点分块分数、浮点行级 `exp(m_old - m_new)` 重缩放、FP16/FP32 累加器与最终浮点除法；本质是 **FP4 混合精度浮点注意力优化**，不能跑在无 FPU 整数硬件上。
2. **参数 $(\tau, h)$ 跨模型/跨任务敏感且有过拟合评测集嫌疑**：不同模型甚至同一模型不同评价指标（MMLU vs 7 任务均分）用了不同 $(\tau, h)$，且 §IV-A(d) 明确提到是在参数扫描中按“最高 MMLU / 最高 7 任务均分”选取工作点，Qwen3-VL 在每任务最多 16 样本上筛选；`EFQ-Mean` 在 MMLU 上掉 `-1.81 pp`。
3. **端到端系统加速与部分基线不透明**：Table VIII 仅列 `fixpipe` 和 `vector` 耗时而隐藏了占比最大的 `mmad`，无法得知端到端总注意力加速比；Qwen3-VL 未报 FP16 基线；未明确给出实验用微缩放块大小 $B$。
4. **低精度近似不可保真**：无法实现与 FP16 逐比特一致或确定性审计。

### (8) 与我方方案（5.2 / 5.3）的硬核逐维对照
- **对方领先/碾压我方之处**：① **工业级真实 NPU 超长上下文（16K–128K）融合算子性能**：直接对接 Ascend 950PR 的 MXFP4 矩阵引擎与向量单元，向量阶段砍掉 `40.33%` 延迟；② **多模态大规模评测覆盖**：横跨 8B LLM + 8B VLM + 5B 121 帧文生视频，远超我方 5.3 仅在 Qwen2.5-7B 做的单模型验证。
- **本质重叠**：① 均嵌入 FlashAttention 在线分块框架，且均在块级使用 **`E8M0` 纯 2 的幂次指数尺度**消除每元素尺度生成（EFQ Eq. 8 的 $k_b = \lfloor(M_b+\log(2/9))/\log 2\rfloor$ vs 我方 5.3 的 $E_c = \max_j \mathrm{round}(s_j/\ln 2)$）。
- **我方真实窄增量**：① **彻底消除跨块浮点 `exp(m_old - m_new)` 与一切浮点运算**：EFQ 仍保留浮点 `exp(m_old - m_new)` 与 FP16/32 累加，我方 5.3 全程 `int64` 零浮点，跨块合并退化为纯整数右移 `>> (E_new - E_old)`；② **零经验参数、零校准、精确 FP16 逐比特保真**：EFQ 需调 $(\tau, h)$ 且 MMLU 掉至 `-1.81 pp`，我方 5.3 闭式拉格朗日阶数 $m^*(b)$ 零校准达成 `100.00%` FP16 逐比特一致（`KL=0.0`）。

### (9) 判定修正与方向 A 启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 判定影响**：**5.3 维持 `P`**，但需在对照表中**精确刻画 EFQ-Softmax 的真实边界**：它是在线块级 `E8M0` + 免块内 `exp` 的强近邻，但**并未消除跨块浮点 `exp(m_old - m_new)`，也非纯整数**；因此我方 5.3 在“跨块纯移位合并 + 全链路零浮点 + 零校准精确 FP16 保真”上存在清晰、可验证的机制差集。
- **对方向 A 启示**：EFQ-Softmax 与我方 5.3 恰好构成**“高低精度双档互补”**——若方向 A 芯片同时支持原生 `INT4/MXINT4`（对应 `T1` 档）和 `S=2` 双切片高精度（`T2` 档），在 `T1` 极速路径上可借鉴 EFQ-Softmax 的“对数残差直接仿射映射到 4-bit 无符号整数码 + `E8M0` 块尺度”，而在 `T2` 无损/审计路径上切换到我方 5.3 的纯移位精确在线 Softmax！

---

## 6. 论文精读六：`2505.14201` — FLASH-D: FlashAttention with Hidden Softmax Division (May 2025)

- **作者/机构/出处**：Kosmas Alexandridis, Vasileios Titopoulos, Giorgos Dimitrakopoulos (Democritus University of Thrace, Greece，与 MIVE 同一团队)，arXiv:2505.14201v1 (20 May 2025)，7 页（全文已读 p.1–7）。

### (1) 核心问题与适用前提
- **核心问题**：即便在采用延迟除法的 FlashAttention-2 硬件加速器中，仍需维护运行最大值 $m_i$、指数和 $\ell_i$、末端显式向量除法单元 $\vec{o}_N/\ell_N$ 以及输出更新中的 2 个向量乘法器（p.1–3）。FLASH-D 通过代数等价重写，将 Softmax 除法隐藏进 sigmoid 递推中，消去 $m_i$、$\ell_i$、显式除法与 1 个向量乘法器。
- **适用前提**：① **仅针对推理前向传播**的专用脉动硬件加速器（按 Query 外循环展开并行，**沿 Key/Value 维度严格逐 token 串行 $i=1..N$**）；② 采用低精度**浮点格式**（`BFloat16` 与 `FP8-E4M3`），**非整数算术**；③ 硬件中用 8 段 PWL 近似 $\sigma(x)$ 与 $\ln(w)$。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：精确的初等代数等价推导（无误差界分析，§III-A–C, Eq. 1–12, p.3–5）：
  1. 定义增量权重 $w_i = e^{s_i - m_i}/\ell_i \in (0, 1]$（Eq. 3），由 $\ell_{i-1}e^{m_{i-1}-m_i} = \ell_i - e^{s_i - m_i}$ 得精确加权平均递推（Eq. 4 & 12）：
     $$\vec{o}_i = \vec{o}_{i-1}(1 - w_i) + \vec{v}_i w_i = \vec{o}_{i-1} + (\vec{v}_i - \vec{o}_{i-1})w_i$$
     将 FlashAttention-2 的 2 次向量乘法降为 1 次减法 + 1 次乘法。
  2. 将 $\ell_i = e^{s_i-m_i}/w_i$ 代入 $\ell_i = \ell_{i-1}e^{m_{i-1}-m_i} + e^{s_i-m_i}$，同时消去 $m_{i-1}$ 与 $m_i$（Eq. 5–8），解得精确递推（Eq. 9–11，初始 $w_1 = 1$）：
     $$w_i = \frac{w_{i-1}}{w_{i-1} + e^{s_{i-1}-s_i}} = \frac{1}{1 + e^{-(s_i - s_{i-1} + \ln w_{i-1})}} = \sigma\big(s_i - s_{i-1} + \ln w_{i-1}\big)$$
- **本次精读揪出的两处重大缺陷（原文未披露）**：
  1. **伪代码符号笔误**：正文 Eq. (10)–(11) 正确推导出 $+ \ln w_{i-1}$，但 **Alg. 3 第 5 行（p.4）误印为 `w_i <- sigma(s_i - s_{i-1} - ln w_{i-1})`**（符号反了！）。
  2. **隐蔽但致命的数值稳定性漏洞（反证 §III-C 的 `[-6, 11]` 截断宣称）**：作者在 p.4–5 宣称 $s_i - s_{i-1} \notin [-6, 11]$ 时可安全跳过指数并将 $w_i$ 直接置为接近 $0$ 或 $1$（`>= 11` 时置 $w_i = 1$ 丢弃全部历史 $\vec{o}_{i-1}$！）。**这在长序列或稀疏尖峰注意力下完全不成立！** 因为递推自变量为 $s_i - s_{i-1} + \ln w_{i-1}$，而 $\ln w_{i-1} = s_{i-1} - \ln Z_{i-1}$ 随历史最大分差任意趋向 $-\infty$：
     - 反例：设 $s_1 = 10$，$s_2 = -10$（无关/弱相关 token），$s_3 = 10$。真实 $w_2 = e^{-20}/(1+e^{-20}) \approx 2\times 10^{-9}$，真实 $w_3 = \mathbf{0.5}$。但在 FLASH-D 的 `FP8-E4M3`（最小非正规数仅 $2^{-9}\approx 0.00195$）或 `[-6, 11]` 截断规则下：第 2 步因 $s_2 - s_1 = -20 \le -6$ 触发截断，将 $w_2$ 钳位为最小正数（如 $2^{-9}$，$\ln w_2 = -6.24$），**永久丢失了真实 $\ln Z_2 = 10$ 信息**；第 3 步因 $s_3 - s_2 = +20 \ge 11$，直接置 **$w_3 = 1$**，**瞬间清零历史向量 $\vec{v}_1$**（正确权重应为 `0.5`，误差 100%！）。即便不做截断，只要低分 token 使 $w_{i-1}$ 下溢为 `0`，$\ln(0) = -\infty$ 就会永久毁掉后续整条序列的递推！

### (3) 数值格式、编码、尺度与比特开销
- **纯浮点设计**：`BFloat16` 与 `FP8-E4M3`（无任何整数或 `E8M0` 编码）；$\sigma(x)$（区间 `[-6, 11]`）与 $\ln(w)$（区间 `(0, 1)`）均采用 `pwlf` 拟合的 **8 段分段线性（PWL）**硬件查表/仿射单元（§IV-B, p.5）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：`pwlf` 离线拟合 8 段 PWL 系数（无模型重训练）。
- **在线复杂度**：**沿序列维 $N$ 严格逐 token 串行递推**（`K/V` 块大小被迫锁死为 `1`，因为 $w_i$ 强依赖 $s_{i-1}$ 与 $w_{i-1}$），**完全丧失 GPU Tensor Core / NPU 矩阵引擎所需的 `B_c=32..128` 分块矩阵乘（GEMM）并行度**，仅能沿 Query 维度做外循环硬件展开。静态区间跳过率在 4 款模型 × 6 个基准上仅 **`0.5%–2.8%`**（Table I, p.6），节能边际很小。

### (5) 硬件/内核/系统实现
- **实现流**：C++（开源于 `github.com/ic-lab-duth/FLASH-D.git`）→ **Catapult HLS** 生成 Verilog → **Cadence 28nm 标准单元综合** + **PowerPro**（基于 PromptBench 激励）功耗评估，主频 **`500 MHz`**，流水线延迟为 $8/10/12$ 周期（对应 $d \in \{16, 64, 256\}$，**不含存储与 IO 功耗**，§V-A p.6）。
- **实测面积与功耗收益（对比同配置 FlashAttention-2 脉动阵列，Figs. 4–5 & Abstract p.1, 6）**：
  - 面积平均降 **`22.8%`**（区间 `20%–28%`）；
  - 计算核平均功耗降 **`20.3%`**（区间 `16%–27%`），在相同吞吐/周期延迟下实现。

### (6) 实验规模、模型、基准与精确量化结果
- **功能验证极其薄弱**：仅口头声称 C++ 代码接入 `llama2.c` 获得“完全相同的回复”（p.6），**全文零量化精度表**（无 PPL、无 MMLU/GSM8K 精度掉点、无 8 段 PWL + FP8-E4M3 + `[-6, 11]` 截断后的任何真实精度评测！）。
- **仅有的多模型数据为跳过率统计（Table I, p.6）**：`Phi-3-mini-4k-instruct`（`0.8%–2.2%`）、`Qwen-1.5B`（`2.0%–2.8%`）、`Llama-3.1-1B`（`1.6%–2.6%`）、`Gemma2-2B`（`0.5%–1.4%`）横跨 CSQA / GSM8K / QASC / MMLU / Date / Object Tracking。

### (7) 已知局限与盲区
1. **严重数值稳定缺陷（见第 2 节反证）**：将历史分母隐式编码在单步权重 $w_{i-1}$ 中，导致低分 token 处 $w_{i-1}$ 下溢/钳位会永久破坏 $\ln Z_{i-1}$，且静态 `s_i - s_{i-1} >= 11` 置 $w_i=1$ 在真实长序列/掩码注意力下会错误清零历史上下文。
2. **完全放弃块级 GEMM 并行度**：逐 token 串行递推无法适配现代 GPU Tensor Core 与分块矩阵引擎。
3. **非整数方案**：依赖 BF16/FP8-E4M3 浮点运算与 8 段 PWL。
4. **缺少任何端到端精度评测**：未在 BF16/FP8 + PWL + 截断下测过任何一条 PPL 或准确率曲线。
5. **跳过率过低**：仅 `0.5%–2.8%`。

### (8) 与我方方案（5.2 / 5.3）的硬核逐维对照
- **对方领先/碾压我方之处**：① **巧妙的代数无除法重写**（单步隐藏除法并省去 1 个向量乘法器）；② 完整的 **28nm Catapult HLS → Cadence 综合与 PowerPro 功耗评估**（面积 `-22.8%`、功耗 `-20.3%`），我方 5.3 尚无对应 ASIC RTL 综合对比。
- **本质重叠**：均属于**单遍在线 Softmax 的硬件友好化重写**（省去两遍扫描与运行最大值显式重缩放 `exp(m_old-m_new)`）。
- **我方真实窄增量**：① **天然保持分块并行（`chunk_size=32..256`）与数值绝对稳定**：我方 5.3 显式维护整数指数 $E_{\mathrm{run}}$ 与累积和 $Z_{\mathrm{run}}$，绝不会因某 token 极低分导致下溢清零历史，且天然支持块级矩阵乘；② **100% 纯整数零浮点**（FLASH-D 是 BF16/FP8 浮点）；③ **经过真实 7B 全模型 4K NIAH 与全词表 `19.46M` logits 逐比特精度验证**（FLASH-D 零精度评测）。

### (9) 判定修正与方向 A 启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 判定影响**：**5.3 维持 `P`**，但需在总表注释中明确 FLASH-D 是 **BF16/FP8 浮点逐 token 串行重写**且存在低分 token 下溢破坏 $\ln Z_{i-1}$ 的严重数值盲区，不构成对我方块级纯整数 `E8M0` 移位合并的替代。
- **对方向 A 启示**：FLASH-D 提供了一个极具价值的**反面教材**：在原生整数芯片中设计单遍在线注意力时，**绝不可为了省掉 `E_run/Z_run` 寄存器而把全局尺度折叠进单步概率 $w_{i-1}$**；显式维护块级整数指数 `E_run`（仅 8–16 bit 标量）+ 纯移位对齐，才是同时保住块级 GEMM 并行度与绝对数值稳定的第一性原理正确解。

---

## 7. 对 `CLAIMS_VS_PRIOR_ART.md` 的判定审计结论与修正建议

| 主张 | 原判定 | 审计后判定 | 具体修正/补充说明（基于 6 篇全文精读事实） |
| :--- | :---: | :---: | :--- |
| **5.2** `Q52/Q58` 纯整数非线性击穿 `FP64` | **P** | **维持 P（修正先驱归因与 Pareto 边界）** | ① 真正覆盖“定点击穿 FP64”的数学先驱是**经典计算机算术**（Cody–Waite 1980 缩域 + 高阶 Horner + Newton–Raphson，以牺牲 FP64 11-bit 指数范围换取有界域 `\|x\|<2048` 内 58-bit 尾数 > FP64 的 53-bit）+ **I-BERT (ICML 2021)** 的纯整数非线性范式（`exp(p)>>z` 与整数 Newton `isqrt`）。<br>② 原表并列的 `MIVE [2606.17781]` 与 `IntAttention [2511.21513]` 实际上位于**完全相反的 Pareto 端点**（超低比特 INT8/UINT8 PWL/LUT 换取 28nm ASIC 面积或 ARMv8 CPU 3.7× 提速，牺牲精度/需 QAT 或 Qwen3-1.7B 掉 4.5 pp）；我方 5.2 是“牺牲 GPU 吞吐换取零 QAT、零 LUT、FP32/FP64 级精度与 0-ULP 确定性”的工程闭环增量。 |
| **5.3** 单遍 `E8M0` 移位在线 Softmax（7B 全词表 FP16 逐比特一致） | **P** | **维持 P（修正误归先驱并补全双硬边界）** | ① **修正先驱错配**：原表 4 篇中，**无一篇**真正实现“纯整数单遍分块精确 Softmax 移位合并”——`IntAttention [2511.21513]` 是两遍物化 32B LUT；`Taming the Exponential / HCCS [2604.02292]` 是两遍截断线性代理 + QAT（应移至 **5.4** 对照）；`EFQ-Softmax [2609.09721]` 仅替换块内 `exp` 到 MXFP4，**保留浮点跨块 `exp(m_old-m_new)` 与 FP16/32 累加器**；`FLASH-D [2505.14201]` 是 BF16/FP8 逐 token 串行 `sigma+ln` 重写且有低分 token 下溢漏洞。<br>② **补齐真实最近先驱**：应明确标为 `FlashAttention [2205.14135] / Milakov-Gimelshein (2018) + Softermax (DAC 2021, base-2 移位在线重缩放) + Cody-Waite (1980) / I-BERT [2101.01321]` 的高精度零校准组合，故仍判 **P**。<br>③ **补全我方两条诚实硬边界**：(a) Qwen2.5-7B `100.00%` FP16 逐比特一致实验的线性层仍跑在 FP16 cuBLAS，尚未与 `Q32` 线性核端到端联跑；(b) 跨块 `>>` 截断低位，在 `Q48` 下仍有 `52 ULP` 块尺寸依赖（不具备 Kulisch 严格结合律），且 `int64` 2×2-limb 核吞吐远低于 Tensor Core FlashAttention。 |

### 对方向 A（下一代原生整数芯片与理论发文）的 3 条可执行启示
1. **统一极简整数向量引擎（吸收 MIVE + 修正 FLASH-D + 覆盖我方 5.2/5.3）**：在下一代原生整数芯片 RTL 中，用类似 MIVE 的共享 `muladd + barrel-shifter + max/sum tree` 极简微架构，**向上支持可变精度档位**——`Fast 档`（借鉴 IntAttention 的 UINT8 概率编码与 EFQ-Softmax 的残差直接编码到 4-bit/8-bit，冲刺低延迟高能效）与 `Exact 档`（采用我方 5.3 的块级整数指数 `E_run` 纯移位在线合并 + `Q26/Q52` 多项式/Newton，保证零校准无损与确定性审计），并用 7nm/28nm 物理综合补齐我方目前最大的硬件短板（面积/功耗/有效周期吞吐，直面 MIVE `332.6 GOPS/mm²` 与 FLASH-D `-22.8%` 面积）。
2. **明确切分硬件论文与算法论文的战场**：在商用 GPU 上靠标量/分词 `int64` 跑非线性与在线 Softmax 永远赢不了 Tensor Core + SFU；若要发顶会系统/体系结构论文，必须要么（a）在 **ASIC RTL（7nm/28nm 门级综合）** 上证明去除 FPU/SFU 后由共享整数向量引擎承担全部非线性+单遍 `E8M0` 在线注意力的全核面积/功耗 Pareto 压制（对比基线应设为 `MXFP4 + FP32 累加 + EFQ-Softmax/MIVE`），要么（b）在 **ARMv8 边缘 CPU / 专用整数 NPU** 上把 5.3 改写为低比特 `Q16/UINT8` 融合分块核，与 IntAttention 在 4K–32K 长上下文上打真实延迟与内存占用的硬仗。
3. **补做全栈纯整数 7B 端到端闭环（消除 5.3 的 cuBLAS 混跑漏洞）**：将 `e8m0_online_attention_int64` 直接接入 `pure_int_llm.py` 替代其中的两遍 `triton_int_softmax_q30` 与 `L×L` 物化，完成真正 0 浮点张量、0 物化、全 28–36 层端到端推理验证。

---

## 8. 本单元横向对比总表（我方 5.2 / 5.3 + 全部 6 篇精读论文）

| 方案 / 论文 | 目标算子覆盖 | 核心数学机制 | 数值格式与是否纯整数 | 在线/分块能力 | 训练/校准需求 | 精度表现（实测原文口径） | 硬件实现与真实性能 | 主要局限 / 盲区 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **我方 5.2**（`triton_pure_int.py` / `pure_int_llm.py`） | Softmax, SiLU, RMSNorm, LayerNorm, GELU, RoPE, ln + Q32 Linear | Cody–Waite 缩域 + 5/8/13 阶居中 Horner + 无除法 Newton `isqrt`/倒数 | `int64` 定点（`Q16 / Q26-Q30 / Q52-Q58`）；**100% 纯整数零浮点** | Softmax 为两遍（行内全载）；全模型 0 浮点 | **零训练、零校准、零 LUT** | `Q52/Q58` 击穿 **FP64** `1.41×–10.22×`（vs 50 位 Decimal）；Qwen3-8B 全 36 层 `Q26` Top-1 `98.44%`, KL `0.0048`, **0-ULP 批不变** | H20 GPU Triton 核（三非线性合计 `0.183 ms`）；全词表解码 `2.01s/20 tok`；**无 ASIC RTL 综合** | `Q52` 硬界 `\|x\|<2048, D<=4096`；商用 GPU 吞吐远慢于 FP16 cuBLAS/FlashAttention |
| **我方 5.3**（`zero_exp_attention.py` `e8m0_online_attention_int64`） | 在线 Attention（Softmax + PV 融合） | $\tilde{s}=e_j+u_j$ 闭式阶数 $m^*(b)$ 泰勒算 $2^{u_j}$ + 跨块**纯右移 `>>(E_new-E_old)`** | `int64` 动态 `Q8..Q52` + 块整数指数 `E8M0`；**100% 纯整数零浮点** | **单遍分块在线**（`chunk=32`，无 $L^2$ 物化、无 $s_{\max}$ 预扫） | **零训练、零校准、零 LUT** | `Qwen2.5-7B` 全 28 层（线性层 FP16）全词表 **`100.00%` FP16 逐比特一致**（`19.46M/19.46M`, `KL=0.0`），4K NIAH 精确还原 | H20 GPU 融合 Triton 核；Stdlib==CPU==CUDA==Triton 固定块 `0 ULP`；**无 ASIC RTL** | 跨块 `>>` 在 `Q48` 有 `52 ULP` 块依赖（非 Kulisch 结合律）；7B 测试未联跑 Q32 线性层；`int64` 2×2-limb 吞吐低 |
| **I-BERT** (`2101.01321`, ICML 2021) | GELU, Softmax, LayerNorm + INT8 MatMul | 二阶插值多项式 + `exp(p)>>z` 缩域 + Crandall 4 步整数 Newton `isqrt` | INT8 权重激活 + INT32 累加/非线性；**端到端纯整数** | 两遍物化 Softmax（非在线） | **需 QAT 微调（6–12 epochs）+ 静态校准** | RoBERTa-Base/Large GLUE 均分 **`+0.3 / +0.5`** vs FP32；`i-GELU` $L_\infty=1.8\times 10^{-2}$，`i-exp` $1.9\times 10^{-3}$ | Tesla T4 GPU TensorRT 7.2.1：BERT-Base **`3.08×`**、Large **`3.56×`**（峰值 `4.00×` vs 朴素 FP32） | 强依赖 QAT 与静态尺度；不适配现代生成式 LLM 动态离群值与 RMSNorm/SiLU/RoPE；未比 FP16 |
| **MIVE** (`2606.17781`, Jun 2026) | LayerNorm, RMSNorm, Softmax（三合一复用） | 子向量迭代（Pébay 方差更新 + Softmax 校正）+ 分段线性（PWL）ROM | 输入输出 **INT8**，内部宽整数；**纯整数**（内部位宽/段数未披露） | 子向量迭代，但仍需**两遍读写本地缓冲**（Softmax 重算 $e^x$） | 需离线 PWL 系数拟合 + SmoothQuant | OPT-30B LAMBADA `81% → 80%`；Llama2-7B WikiText `5.8 → 6.0` | **28nm Cadence ASIC 物理版图**（`L=8, 2 GHz`）：`4,811 µm²`, `9.50 mW`, **`332.6 GOPS/mm²`**, `1.7 GOPS/mW` | 精度评测极薄弱；峰值 `16 GOPS` 忽略两遍与标量 LNC/SMC 周期；无 SiLU/GELU；Alg. 1 伪代码漏乘 $\Delta\mu^2$ |
| **IntAttention** (`2511.21513`, MLSys 2026) | 完整 Attention（`QK^T → IndexSoftmax → PV`） | 整数最大距离截断 $c_{\mathrm{int}}$ + **32 项 UINT8 LUT** + 直接 UINT8 整数归一化 | INT8 Q/K/V + INT32 `QK^T` + **UINT8** 概率/LUT（边界尺度仍为标量浮点） | 两遍物化 $O(L^2)$（非在线分块） | **零训练、零校准**（固定 $b=5, c=6.6$） | Llama-3.2-1B `59.76→59.92%`；OPT-1.3B `54.00%`；**Qwen3-1.7B `59.49→55.02%`（`-4.47 pp`）**；IFEval `-3.70 pp`；Vision `-0.12%` | **ARMv8 真机（ACL 52.4）**：RK3588S2 **`2.1–3.7×`** 超 FP16、**省电 `61%`**；Apple M2 **`2.4–2.8×`**（16K `142.5 ms`） | 物化 $O(L^2)$ 内存不适配超长上下文；未覆盖 FFN/Norm/Act；仅测 `<=1.7B`；`P` 相对 L1 误差 `4.10%` |
| **HCCS** (`2604.02292`, Apr 2026) | 仅 Softmax | 每头校准截断线性代理 $s_i=B_h-S_h\delta_i$ + Q0 除法或 CLB 移位倒数 | `int8` 输入 + `int16` 缓冲 + `int16/uint8` 输出；**原生 `int8` MAC 整数** | 两遍物化行归约（非在线分块） | **必须离线逐头 KL 网格校准 + QAT 重训练** | 无重训暴跌 `-12.7~-20.6 pp`；QAT 后 BERT-tiny/small SST-2/MNLI 仍掉 **`-0.3 ~ -1.9 pp`**（KL `0.1–0.3`） | **AMD Vitis 2025.2 仿真器**：VEK280 单 Tile 最高 **`15.1×`**（`2.19 G/s`）、VEK385 最高 **`6.1×`**（`2.46 G/s` vs BF16） | 硬长度死限 $n B_h \le 32767$（$n\ge 1024$ 崩溃）；不可免训用于 LLM；仅测极小 BERT（$n\le 128$）；仿真不含 DDR |
| **EFQ-Softmax** (`2609.09721`, Sep 2026) | FlashAttention 概率生成路径 | 块级 `E8M0` 尺度 + 对数残差 $z_t$ 单步仿射编码直接产出非负 `E2M1` | 概率块 **MXFP4 (`E2M1+E8M0`)**；分数/重缩放/累加器/除法为 **FP16/FP32（非纯整数）** | **单遍分块在线**（保留 FlashAttention-2 浮点 `exp(m_old-m_new)`） | 需离线校准全局 $(\tau, h)$（跨模型/指标不同） | Qwen3-8B 7 任务 `0.6773`（MXFP4 `0.6749`, FP16 `0.6803`；但 MMLU `-1.81 pp`）；Qwen3-VL `0.7826→0.8000`；WAN2.2 VBench 持平 | **Ascend 950PR 向量单元（16K–128K）**：`vector` 阶段稳定降延迟 **`40.33%`**（`fixpipe` `-0.77%`） | 非纯整数（留浮点 `exp` 与累加）；$(\tau, h)$ 跨任务敏感；未报端到端含 `mmad` 加速比与 Qwen3-VL FP16 基线 |
| **FLASH-D** (`2505.14201`, May 2025) | 在线 Attention 硬件前向核 | 代数重写隐藏除法：$w_i = \sigma(s_i-s_{i-1}+\ln w_{i-1})$，$\vec{o}_i = \vec{o}_{i-1}+(\vec{v}_i-\vec{o}_{i-1})w_i$ | **BFloat16 / FP8-E4M3（纯浮点，非整数）** + 8 段 PWL（`sigma, ln`） | 单遍，但沿 `K/V` **严格逐 token 串行**（破坏块 GEMM） | 离线 `pwlf` 拟合 8 段 PWL（免模型重训） | **无任何量化精度/PPL/准确率表**；仅测 4 模型静态跳过率 **`0.5%–2.8%`** | **28nm Catapult HLS + Cadence（500 MHz）**：对比 FlashAttention-2 面积 **`-22.8%`**、功耗 **`-20.3%`**（不含存储/IO） | **严重数值稳定性漏洞**（低分 token 令 $w_{i-1}$ 下溢/钳位永久破坏 $\ln Z_{i-1}$，`>=11` 会错误清零历史）；Alg. 3 符号笔误；无法适配矩阵引擎 |
